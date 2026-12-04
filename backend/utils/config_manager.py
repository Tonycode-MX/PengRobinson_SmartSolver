import json
import os
import re
import sys
import tempfile
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple

import httpx

PROVIDER_METADATA: Dict[str, Dict[str, str]] = {
    "groq": {
        "id": "groq",
        "name": "Groq",
        "placeholder": "gsk_...",
        "docs_url": "https://console.groq.com/keys",
    },
    "gemini": {
        "id": "gemini",
        "name": "Google Gemini",
        "placeholder": "AIza...",
        "docs_url": "https://aistudio.google.com/apikey",
    },
    "openai": {
        "id": "openai",
        "name": "ChatGPT (OpenAI)",
        "placeholder": "sk-...",
        "docs_url": "https://platform.openai.com/api-keys",
    },
    "anthropic": {
        "id": "anthropic",
        "name": "Claude (Anthropic)",
        "placeholder": "sk-ant-...",
        "docs_url": "https://console.anthropic.com/settings/keys",
    },
}

DEFAULT_PROVIDER_ORDER: List[str] = ["groq", "gemini", "openai", "anthropic"]
_CONFIG_LOCK = RLock()


class ProviderVerificationError(Exception):
    """Raised when an API key fails verification or model discovery."""


def get_config_path() -> str:
    """
    Returns the persistent local config file path outside any PyInstaller bundle.
    Supports PR_SMARTSOLVER_CONFIG_PATH override for isolated testing.
    """
    override = os.getenv("PR_SMARTSOLVER_CONFIG_PATH")
    if override:
        return os.path.abspath(override)

    if os.name == "nt":
        base_dir = os.getenv("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
        return os.path.join(base_dir, "PR-SmartSolver", "config.json")
    if sys.platform == "darwin":
        return os.path.join(
            os.path.expanduser("~"),
            "Library",
            "Application Support",
            "PR-SmartSolver",
            "config.json",
        )
    xdg_config = os.getenv("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(xdg_config, "pr-smartsolver", "config.json")


def mask_api_key(api_key: str) -> str:
    """Returns a safe masked representation of an API key for UI display."""
    key = (api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    prefix = key[:4]
    suffix = key[-4:]
    return f"{prefix}••••{suffix}"


def _empty_provider_entry() -> Dict[str, Any]:
    return {
        "api_key": "",
        "selected_model": "",
        "available_models": [],
    }


def _default_config() -> Dict[str, Any]:
    return {
        "priority_order": list(DEFAULT_PROVIDER_ORDER),
        "providers": {pid: _empty_provider_entry() for pid in DEFAULT_PROVIDER_ORDER},
    }


def _normalize_config(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Ensures config integrity:
    - All 4 providers exist with required fields.
    - Configured providers (with non-empty api_key) always sit at the top in their saved order.
    - Unconfigured providers are always locked at the bottom in default order.
    """
    base = _default_config()
    if not isinstance(raw, dict):
        return base

    raw_providers = raw.get("providers") if isinstance(raw.get("providers"), dict) else {}
    for pid in DEFAULT_PROVIDER_ORDER:
        entry = raw_providers.get(pid)
        if isinstance(entry, dict):
            api_key = str(entry.get("api_key") or "").strip()
            models = [str(m) for m in (entry.get("available_models") or []) if str(m).strip()]
            selected = str(entry.get("selected_model") or "").strip()
            if api_key and models and selected not in models:
                selected = models[0]
            if not api_key:
                selected = ""
                models = []
            base["providers"][pid] = {
                "api_key": api_key,
                "selected_model": selected,
                "available_models": models,
            }

    raw_order = raw.get("priority_order") if isinstance(raw.get("priority_order"), list) else []
    seen = set()
    cleaned_order: List[str] = []
    for pid in raw_order:
        if pid in PROVIDER_METADATA and pid not in seen:
            cleaned_order.append(pid)
            seen.add(pid)
    for pid in DEFAULT_PROVIDER_ORDER:
        if pid not in seen:
            cleaned_order.append(pid)
            seen.add(pid)

    configured = [pid for pid in cleaned_order if base["providers"][pid]["api_key"]]
    unconfigured = [pid for pid in DEFAULT_PROVIDER_ORDER if not base["providers"][pid]["api_key"]]
    base["priority_order"] = configured + unconfigured
    return base


def load_config() -> Dict[str, Any]:
    """Loads and normalizes the local configuration file."""
    with _CONFIG_LOCK:
        path = get_config_path()
        if not os.path.exists(path):
            return _default_config()
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return _normalize_config(raw)
        except Exception:
            return _default_config()


def save_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Atomically saves normalized config to disk with user-only permissions on POSIX."""
    with _CONFIG_LOCK:
        normalized = _normalize_config(config)
        path = get_config_path()
        parent = os.path.dirname(path)
        os.makedirs(parent, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(prefix=".pr_cfg_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(normalized, f, indent=2, ensure_ascii=False)
            if os.name != "nt":
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
        return normalized


# =====================================================================
# MODEL FILTERING & BASIC-FIRST RANKING (TOOL-CALLING COMPATIBLE)
# =====================================================================

_GROQ_EXCLUDE_SUBSTRINGS = (
    "whisper",
    "tts",
    "playai",
    "orpheus",
    "guard",
    "safeguard",
    "speech",
    "audio",
    "allam",
    "compound",
)

_GROQ_PREFERRED_BASIC_ORDER = [
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "gemma2-9b-it",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
]

_GEMINI_EXCLUDE_SUBSTRINGS = (
    "embedding",
    "aqa",
    "imagen",
    "veo",
    "tts",
    "audio",
    "image",
    "robotics",
    "computer-use",
    "deep-research",
    "bisociative",
)

_GEMINI_PREFERRED_BASIC_ORDER = [
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash-8b",
    "gemini-1.5-flash",
    "gemini-2.5-pro",
    "gemini-1.5-pro",
]

_OPENAI_EXCLUDE_SUBSTRINGS = (
    "audio",
    "realtime",
    "transcribe",
    "tts",
    "whisper",
    "dall-e",
    "embedding",
    "moderation",
    "instruct",
    "search",
    "image",
    "codex",
    "deep-research",
    "babbage",
    "davinci",
    "omni",
    "sora",
)

_OPENAI_ALLOWED_PREFIXES = (
    "gpt-4",
    "gpt-5",
    "gpt-3.5-turbo",
    "chatgpt-4o",
    "o1",
    "o3",
    "o4",
)

_OPENAI_PREFERRED_BASIC_ORDER = [
    "gpt-4.1-nano",
    "gpt-5-nano",
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-5-mini",
    "gpt-3.5-turbo",
    "o4-mini",
    "o3-mini",
    "gpt-4.1",
    "gpt-4o",
    "gpt-5",
    "o3",
    "o1",
]


def _extract_param_size_billions(model_id: str) -> float:
    """Extracts approximate parameter count in billions (e.g., '8b' -> 8.0) for heuristic sorting."""
    match = re.search(r"(\d+(?:\.\d+)?)b\b", model_id.lower())
    if match:
        return float(match.group(1))
    return 50.0


def _is_dated_or_preview(model_id: str) -> int:
    """Returns 1 if model looks like a dated/preview snapshot, 0 if canonical alias."""
    low = model_id.lower()
    if any(tag in low for tag in ("preview", "exp", "latest", "beta")) or re.search(r"-\d{4}(-\d{2}-\d{2})?$", low):
        return 1
    return 0


def sort_models_basic_first(provider: str, models: List[str]) -> List[str]:
    """
    Sorts available models from most basic/lightweight (index 0 = automatic default)
    to flagship/heavy models.
    """
    unique_models = sorted(set(models))
    if not unique_models:
        return []

    if provider == "groq":
        pref_map = {m: i for i, m in enumerate(_GROQ_PREFERRED_BASIC_ORDER)}

        def groq_key(m: str) -> Tuple[int, int, float, str]:
            low = m.lower()
            if m in pref_map:
                return (0, pref_map[m], 0.0, low)
            size = _extract_param_size_billions(low)
            is_instant = 0 if any(k in low for k in ("instant", "mini", "lite", "8b", "9b")) else 1
            return (1, is_instant, size, low)

        return sorted(unique_models, key=groq_key)

    if provider == "gemini":
        pref_map = {m: i for i, m in enumerate(_GEMINI_PREFERRED_BASIC_ORDER)}

        def gemini_key(m: str) -> Tuple[int, int, int, str]:
            low = m.lower()
            if m in pref_map:
                return (0, pref_map[m], 0, low)
            if "flash-lite" in low:
                tier = 0
            elif "flash-8b" in low:
                tier = 1
            elif "flash" in low:
                tier = 2
            elif "pro" in low:
                tier = 3
            else:
                tier = 4
            return (1, tier, _is_dated_or_preview(low), low)

        return sorted(unique_models, key=gemini_key)

    if provider == "openai":
        pref_map = {m: i for i, m in enumerate(_OPENAI_PREFERRED_BASIC_ORDER)}

        def openai_key(m: str) -> Tuple[int, int, int, str]:
            low = m.lower()
            if m in pref_map:
                return (0, pref_map[m], 0, low)
            if "nano" in low:
                tier = 0
            elif "mini" in low:
                tier = 1
            elif "3.5" in low:
                tier = 2
            elif "pro" in low:
                tier = 4
            else:
                tier = 3
            return (1, tier, _is_dated_or_preview(low), low)

        return sorted(unique_models, key=openai_key)

    if provider == "anthropic":
        def anthropic_key(m: str) -> Tuple[int, int, str]:
            low = m.lower()
            if "haiku" in low:
                tier = 0
            elif "sonnet" in low:
                tier = 1
            elif "opus" in low:
                tier = 2
            else:
                tier = 3
            # Within the same tier, prefer newer versions/dates (reverse lexicographic)
            return (tier, 0, low)

        # Sort by tier ascending, and newest version first within each tier
        tiered: Dict[int, List[str]] = {}
        for m in unique_models:
            t = anthropic_key(m)[0]
            tiered.setdefault(t, []).append(m)
        ordered: List[str] = []
        for t in sorted(tiered.keys()):
            ordered.extend(sorted(tiered[t], reverse=True))
        return ordered

    return unique_models


def _handle_http_error(provider_name: str, response: httpx.Response) -> None:
    if response.status_code in (401, 403):
        raise ProviderVerificationError(
            f"La llave de {provider_name} es inválida o no tiene permisos (HTTP {response.status_code})."
        )
    if response.status_code == 429:
        raise ProviderVerificationError(
            f"{provider_name} respondió con límite de solicitudes (HTTP 429). Intenta de nuevo en unos segundos."
        )
    if response.status_code >= 400:
        detail = ""
        try:
            body = response.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict):
                    detail = err.get("message") or ""
                elif isinstance(err, str):
                    detail = err
        except Exception:
            detail = response.text[:160]
        suffix = f": {detail}" if detail else ""
        raise ProviderVerificationError(
            f"Error al verificar {provider_name} (HTTP {response.status_code}){suffix}"
        )


def fetch_available_models(provider: str, api_key: str) -> List[str]:
    """
    Calls the provider's official models endpoint to validate the API key and
    return tool-calling-ready models sorted from most basic to advanced.
    """
    if provider not in PROVIDER_METADATA:
        raise ProviderVerificationError(f"Proveedor no soportado: '{provider}'.")

    key = (api_key or "").strip()
    if not key:
        raise ProviderVerificationError("La llave API no puede estar vacía.")

    provider_name = PROVIDER_METADATA[provider]["name"]

    try:
        with httpx.Client(timeout=15.0) as client:
            if provider == "groq":
                resp = client.get(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                )
                _handle_http_error(provider_name, resp)
                payload = resp.json()
                all_ids = [
                    str(item.get("id"))
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and item.get("id") and item.get("active", True) is not False
                ]
                filtered = [
                    mid
                    for mid in all_ids
                    if not any(ex in mid.lower() for ex in _GROQ_EXCLUDE_SUBSTRINGS)
                ]
                models = filtered or all_ids

            elif provider == "gemini":
                all_models: List[str] = []
                page_token: Optional[str] = None
                for _ in range(5):
                    params: Dict[str, Any] = {"key": key, "pageSize": 100}
                    if page_token:
                        params["pageToken"] = page_token
                    resp = client.get(
                        "https://generativelanguage.googleapis.com/v1beta/models",
                        params=params,
                    )
                    _handle_http_error(provider_name, resp)
                    payload = resp.json()
                    for item in payload.get("models", []):
                        if not isinstance(item, dict):
                            continue
                        methods = item.get("supportedGenerationMethods") or []
                        if "generateContent" not in methods:
                            continue
                        raw_name = str(item.get("name") or "")
                        clean_name = raw_name.removeprefix("models/")
                        low = clean_name.lower()
                        if not low.startswith("gemini-"):
                            continue
                        if any(ex in low for ex in _GEMINI_EXCLUDE_SUBSTRINGS):
                            continue
                        all_models.append(clean_name)
                    page_token = payload.get("nextPageToken")
                    if not page_token:
                        break
                models = all_models

            elif provider == "openai":
                resp = client.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                )
                _handle_http_error(provider_name, resp)
                payload = resp.json()
                all_ids = [
                    str(item.get("id"))
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and item.get("id")
                ]
                filtered = [
                    mid
                    for mid in all_ids
                    if mid.lower().startswith(_OPENAI_ALLOWED_PREFIXES)
                    and not any(ex in mid.lower() for ex in _OPENAI_EXCLUDE_SUBSTRINGS)
                ]
                models = filtered or [
                    mid
                    for mid in all_ids
                    if not any(ex in mid.lower() for ex in _OPENAI_EXCLUDE_SUBSTRINGS)
                ]

            elif provider == "anthropic":
                resp = client.get(
                    "https://api.anthropic.com/v1/models",
                    headers={
                        "x-api-key": key,
                        "anthropic-version": "2023-06-01",
                    },
                    params={"limit": 100},
                )
                _handle_http_error(provider_name, resp)
                payload = resp.json()
                models = [
                    str(item.get("id"))
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and item.get("id")
                ]
            else:
                models = []

    except ProviderVerificationError:
        raise
    except httpx.TimeoutException:
        raise ProviderVerificationError(
            f"Tiempo de espera agotado al conectar con {provider_name}. Verifica tu conexión a internet."
        )
    except httpx.RequestError as exc:
        raise ProviderVerificationError(
            f"No se pudo conectar con {provider_name}: {exc}"
        )

    sorted_models = sort_models_basic_first(provider, models)
    if not sorted_models:
        raise ProviderVerificationError(
            f"La llave de {provider_name} se autenticó, pero no devolvió modelos de chat compatibles disponibles."
        )
    return sorted_models


# =====================================================================
# HIGH-LEVEL SETTINGS MUTATIONS
# =====================================================================

def set_provider_key(provider: str, api_key: str) -> Dict[str, Any]:
    """
    Verifies an API key against the provider, discovers available models,
    auto-selects the most basic model (unless previous selection is still valid),
    unlocks the provider into the active priority section, and saves locally.
    """
    if provider not in PROVIDER_METADATA:
        raise ValueError(f"Proveedor no válido: '{provider}'.")

    cleaned_key = (api_key or "").strip()
    available_models = fetch_available_models(provider, cleaned_key)

    with _CONFIG_LOCK:
        cfg = load_config()
        had_key = bool(cfg["providers"][provider]["api_key"])
        prev_model = cfg["providers"][provider].get("selected_model", "")

        selected_model = prev_model if (had_key and prev_model in available_models) else available_models[0]

        cfg["providers"][provider] = {
            "api_key": cleaned_key,
            "selected_model": selected_model,
            "available_models": available_models,
        }

        if not had_key:
            # Place newly unlocked provider at the end of currently configured providers
            configured = [
                pid for pid in cfg["priority_order"]
                if pid != provider and cfg["providers"][pid]["api_key"]
            ]
            unconfigured = [
                pid for pid in DEFAULT_PROVIDER_ORDER
                if pid != provider and not cfg["providers"][pid]["api_key"]
            ]
            cfg["priority_order"] = configured + [provider] + unconfigured

        save_config(cfg)
    return get_public_settings()


def delete_provider_key(provider: str) -> Dict[str, Any]:
    """Removes a provider's API key, moving it back to the locked bottom section."""
    if provider not in PROVIDER_METADATA:
        raise ValueError(f"Proveedor no válido: '{provider}'.")

    with _CONFIG_LOCK:
        cfg = load_config()
        cfg["providers"][provider] = _empty_provider_entry()
        save_config(cfg)
    return get_public_settings()


def set_provider_model(provider: str, model: str) -> Dict[str, Any]:
    """Updates the user-chosen model for a configured provider."""
    if provider not in PROVIDER_METADATA:
        raise ValueError(f"Proveedor no válido: '{provider}'.")

    with _CONFIG_LOCK:
        cfg = load_config()
        entry = cfg["providers"][provider]
        if not entry["api_key"]:
            raise ValueError(f"Primero debes configurar una llave API para {PROVIDER_METADATA[provider]['name']}.")
        if model not in entry["available_models"]:
            raise ValueError(f"El modelo '{model}' no está en la lista de modelos disponibles para {provider}.")
        entry["selected_model"] = model
        save_config(cfg)
    return get_public_settings()


def refresh_provider_models(provider: str) -> Dict[str, Any]:
    """Re-queries the provider's API using its saved key to update available models."""
    if provider not in PROVIDER_METADATA:
        raise ValueError(f"Proveedor no válido: '{provider}'.")

    with _CONFIG_LOCK:
        cfg = load_config()
        entry = cfg["providers"][provider]
        if not entry["api_key"]:
            raise ValueError(f"No hay llave API guardada para {PROVIDER_METADATA[provider]['name']}.")
        saved_key = entry["api_key"]
        prev_model = entry.get("selected_model", "")

    available_models = fetch_available_models(provider, saved_key)

    with _CONFIG_LOCK:
        cfg = load_config()
        if cfg["providers"][provider]["api_key"] != saved_key:
            return get_public_settings()
        cfg["providers"][provider]["available_models"] = available_models
        cfg["providers"][provider]["selected_model"] = (
            prev_model if prev_model in available_models else available_models[0]
        )
        save_config(cfg)
    return get_public_settings()


def update_priority_order(new_order: List[str]) -> Dict[str, Any]:
    """
    Saves the user's preferred priority order among configured providers.
    Unconfigured providers are always kept locked at the bottom.
    """
    with _CONFIG_LOCK:
        cfg = load_config()
        configured_set = {pid for pid, data in cfg["providers"].items() if data["api_key"]}

        ordered_configured: List[str] = []
        for pid in new_order:
            if pid in configured_set and pid not in ordered_configured:
                ordered_configured.append(pid)
        for pid in cfg["priority_order"]:
            if pid in configured_set and pid not in ordered_configured:
                ordered_configured.append(pid)

        locked_unconfigured = [
            pid for pid in DEFAULT_PROVIDER_ORDER if pid not in configured_set
        ]
        cfg["priority_order"] = ordered_configured + locked_unconfigured
        save_config(cfg)
    return get_public_settings()


def get_active_provider_chain() -> List[Dict[str, str]]:
    """
    Returns ordered list of configured providers with full credentials for backend execution:
    [{"provider": "groq", "name": "Groq", "api_key": "...", "model": "..."}, ...]
    """
    cfg = load_config()
    chain: List[Dict[str, str]] = []
    for pid in cfg["priority_order"]:
        entry = cfg["providers"][pid]
        if entry["api_key"] and entry["selected_model"]:
            chain.append(
                {
                    "provider": pid,
                    "name": PROVIDER_METADATA[pid]["name"],
                    "api_key": entry["api_key"],
                    "model": entry["selected_model"],
                }
            )
    return chain


def get_public_settings() -> Dict[str, Any]:
    """
    Returns safe frontend-ready settings (keys are strictly masked).
    """
    cfg = load_config()
    providers_list: List[Dict[str, Any]] = []
    active_count = 0

    for idx, pid in enumerate(cfg["priority_order"]):
        meta = PROVIDER_METADATA[pid]
        entry = cfg["providers"][pid]
        has_key = bool(entry["api_key"])
        if has_key:
            active_count += 1
        providers_list.append(
            {
                "id": pid,
                "name": meta["name"],
                "placeholder": meta["placeholder"],
                "docs_url": meta["docs_url"],
                "has_key": has_key,
                "masked_key": mask_api_key(entry["api_key"]),
                "selected_model": entry["selected_model"],
                "default_basic_model": entry["available_models"][0] if entry["available_models"] else "",
                "available_models": entry["available_models"],
                "priority_rank": active_count if has_key else None,
                "locked": not has_key,
                "order_index": idx,
            }
        )

    return {
        "has_any_key": active_count > 0,
        "active_count": active_count,
        "total_providers": len(DEFAULT_PROVIDER_ORDER),
        "priority_order": cfg["priority_order"],
        "providers": providers_list,
        "config_path": get_config_path(),
    }

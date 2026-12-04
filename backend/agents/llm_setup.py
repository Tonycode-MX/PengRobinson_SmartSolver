from typing import Any, Tuple


def _openai_supports_temperature(model: str) -> bool:
    """Reasoning/o-series and gpt-5 models on OpenAI may reject explicit temperature=0."""
    low = (model or "").lower()
    if low.startswith(("o1", "o3", "o4", "gpt-5")):
        return False
    return True


def create_llm(provider: str, api_key: str, model: str) -> Any:
    """
    Dynamically instantiates a LangChain chat model for the given provider,
    user-supplied API key, and selected model.

    Uses max_retries=1 so token/quota exhaustion triggers fast automatic failover
    to the next configured provider in priority order.
    """
    key = (api_key or "").strip()
    if not key:
        raise ValueError(f"No se proporcionó llave API para el proveedor '{provider}'.")

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model_name=model,
            temperature=0,
            groq_api_key=key,
            max_retries=1,
            verbose=False,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            temperature=0,
            google_api_key=key,
            max_retries=1,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": model,
            "api_key": key,
            "max_retries": 1,
        }
        if _openai_supports_temperature(model):
            kwargs["temperature"] = 0
        return ChatOpenAI(**kwargs)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            temperature=0,
            api_key=key,
            max_retries=1,
        )

    raise ValueError(f"Proveedor LLM no soportado: '{provider}'.")


def classify_failover_error(exc: BaseException) -> Tuple[bool, str]:
    """
    Determines whether an exception from an LLM provider should trigger automatic
    failover to the next configured provider in priority order.

    Returns:
        Tuple[bool, str]: (should_failover, human_readable_reason)
    """
    # Collect full exception chain details (class names, HTTP status codes, messages)
    status_codes = set()
    class_names = []
    messages = []

    current: Any = exc
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        class_names.append(type(current).__name__.lower())
        messages.append(str(current).lower())

        for attr in ("status_code", "code"):
            val = getattr(current, attr, None)
            if isinstance(val, int):
                status_codes.add(val)

        resp = getattr(current, "response", None)
        if resp is not None:
            sc = getattr(resp, "status_code", None)
            if isinstance(sc, int):
                status_codes.add(sc)

        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)

    combined_classes = " ".join(class_names)
    combined_msg = " ".join(messages)

    # 1. Rate limit / token exhaustion / billing quota
    token_keywords = (
        "rate limit",
        "rate_limit",
        "ratelimit",
        "quota",
        "resource_exhausted",
        "resourceexhausted",
        "too many requests",
        "tokens per minute",
        "tokens per day",
        "requests per minute",
        "requests per day",
        "insufficient_quota",
        "credit balance",
        "billing",
        "limit exceeded",
        "tokens",
        "tpm",
        "tpd",
        "rpm",
        "rpd",
    )
    if (
        429 in status_codes
        or 402 in status_codes
        or "ratelimit" in combined_classes
        or "resourceexhausted" in combined_classes
        or any(kw in combined_msg for kw in token_keywords)
    ):
        return True, "límite de tokens o cuota agotada"

    # 2. Context length / request too large
    if any(
        kw in combined_msg
        for kw in ("context_length_exceeded", "maximum context length", "request too large", "payload too large")
    ) or 413 in status_codes:
        return True, "límite de tokens por solicitud excedido"

    # 3. Overloaded / transient provider outage
    if (
        any(code in status_codes for code in (500, 502, 503, 504, 529))
        or any(cls in combined_classes for cls in ("overloaded", "serviceunavailable", "internalservererror", "apiconnectionerror", "apitimeout"))
        or any(kw in combined_msg for kw in ("overloaded", "service unavailable", "bad gateway", "timed out", "connection error"))
    ):
        return True, "servicio del proveedor saturado o no disponible"

    # 4. Auth / permissions / deprecated model on this provider
    if (
        any(code in status_codes for code in (401, 403, 404))
        or any(cls in combined_classes for cls in ("authentication", "permissiondenied", "notfound"))
        or any(kw in combined_msg for kw in ("invalid api key", "incorrect api key", "decommissioned", "model_not_found", "does not exist"))
    ):
        return True, "llave inválida o modelo no disponible en esta cuenta"

    # 5. Tool calling format errors from a basic model — failover to next provider can recover
    if any(kw in combined_msg for kw in ("tool_use_failed", "failed to call a function", "tool call validation failed")):
        return True, "el modelo falló al invocar la herramienta"

    return False, str(exc)

import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from typing import List

# 1. BLINDAJE DE LA CONSOLA (Para modo --windowed en PyInstaller)
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Evita pantallas en blanco en WebKitGTK bajo Wayland/NVIDIA/VMs en Linux (Debian 13)
if sys.platform.startswith("linux"):
    os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")

# Asegurar que el directorio backend/ esté en sys.path (soporta ejecución desde raíz o backend/)
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Importaciones ligeras para arranque instantáneo (los módulos pesados de IA/física se cargan bajo demanda)
from utils.config_manager import (
    PROVIDER_METADATA,
    ProviderVerificationError,
    delete_provider_key,
    get_active_provider_chain,
    get_public_settings,
    refresh_provider_models,
    set_provider_key,
    set_provider_model,
    update_priority_order,
)
from utils.path import obtener_ruta


def _get_orchestrator_executor(provider: str, api_key: str, model: str):
    """Carga perezosa del orquestador (expuesto a nivel módulo para pruebas y caching)."""
    from agents.orchestrator import get_orchestrator_executor

    return get_orchestrator_executor(provider, api_key, model)


def _clear_executor_cache_if_loaded() -> None:
    if "agents.orchestrator" in sys.modules:
        sys.modules["agents.orchestrator"].clear_executor_cache()


def _prewarm_simulation_engine() -> None:
    """Precalienta en segundo plano CoolProp/SciPy/Plotly después de abrir la ventana."""
    try:
        time.sleep(0.4)
        import agents.orchestrator  # noqa: F401
        import grapher.processes_plot  # noqa: F401
    except Exception:
        pass


APP_VERSION = "2.1.0"
APP_TITLE = "PR-SmartSolver"

app = FastAPI(title=f"{APP_TITLE} API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# INTERFAZ GRÁFICA, ÍCONOS Y SALUD DEL SERVIDOR
# =====================================================================
@app.get("/")
async def servir_interfaz():
    """Sirve el archivo index.html desde la raíz del proyecto o sys._MEIPASS."""
    ruta_html = obtener_ruta("index.html")
    if os.path.exists(ruta_html):
        return FileResponse(ruta_html)
    return {"error": f"No se encontró el archivo HTML en: {ruta_html}"}


@app.get("/favicon.ico")
async def servir_favicon():
    ruta_ico = obtener_ruta(os.path.join("assets", "icon.ico"))
    if os.path.exists(ruta_ico):
        return FileResponse(ruta_ico, media_type="image/x-icon")
    raise HTTPException(status_code=404, detail="Favicon not found")


@app.get("/icon.png")
async def servir_icono_png():
    ruta_png = obtener_ruta(os.path.join("assets", "icon.png"))
    if os.path.exists(ruta_png):
        return FileResponse(ruta_png, media_type="image/png")
    raise HTTPException(status_code=404, detail="Icon not found")


@app.get("/api/v1/health")
def health_endpoint():
    """Endpoint ligero para verificar que el servidor está listo antes de abrir la ventana."""
    return {"status": "ok", "version": APP_VERSION}


class ExternalUrlPayload(BaseModel):
    url: str


_ALLOWED_EXTERNAL_URLS = {meta["docs_url"] for meta in PROVIDER_METADATA.values()}


@app.post("/api/v1/open-external")
def open_external_url_endpoint(payload: ExternalUrlPayload):
    """Abre enlaces oficiales de obtención de llaves API en el navegador del sistema."""
    if payload.url not in _ALLOWED_EXTERNAL_URLS:
        raise HTTPException(status_code=400, detail="URL externa no permitida.")
    webbrowser.open(payload.url)
    return {"status": "ok"}


# =====================================================================
# ENDPOINTS DE CONFIGURACIÓN BYOK (LLAVES LOCALES, MODELOS Y PRIORIDAD)
# =====================================================================
class ApiKeyPayload(BaseModel):
    api_key: str


class ModelSelectionPayload(BaseModel):
    model: str


class PriorityOrderPayload(BaseModel):
    order: List[str]


@app.get("/api/v1/settings")
def get_settings_endpoint():
    """Devuelve el estado de los 4 proveedores (con llaves enmascaradas), modelos y prioridad."""
    return get_public_settings()


@app.post("/api/v1/settings/provider/{provider}/key")
def save_provider_key_endpoint(provider: str, payload: ApiKeyPayload):
    """Verifica la API key contra el proveedor, lista modelos, auto-selecciona el más básico y guarda localmente."""
    try:
        settings = set_provider_key(provider, payload.api_key)
        _clear_executor_cache_if_loaded()
        return {"status": "success", "settings": settings}
    except (ProviderVerificationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/v1/settings/provider/{provider}/key")
def delete_provider_key_endpoint(provider: str):
    """Elimina la API key de un proveedor y lo devuelve bloqueado al fondo de la lista."""
    try:
        settings = delete_provider_key(provider)
        _clear_executor_cache_if_loaded()
        return {"status": "success", "settings": settings}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/v1/settings/provider/{provider}/model")
def select_provider_model_endpoint(provider: str, payload: ModelSelectionPayload):
    """Actualiza el modelo seleccionado para un proveedor configurado."""
    try:
        settings = set_provider_model(provider, payload.model)
        return {"status": "success", "settings": settings}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v1/settings/provider/{provider}/refresh-models")
def refresh_provider_models_endpoint(provider: str):
    """Re-consulta la API del proveedor para actualizar la lista de modelos disponibles."""
    try:
        settings = refresh_provider_models(provider)
        return {"status": "success", "settings": settings}
    except (ProviderVerificationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/v1/settings/order")
def update_order_endpoint(payload: PriorityOrderPayload):
    """Guarda el orden de prioridad arrastrado por el usuario (solo entre proveedores con llave)."""
    settings = update_priority_order(payload.order)
    return {"status": "success", "settings": settings}


# =====================================================================
# ENDPOINT PRINCIPAL DE SIMULACIÓN CON FAILOVER AUTOMÁTICO POR PRIORIDAD
# =====================================================================
class QueryRequest(BaseModel):
    prompt: str


@app.post("/api/v1/solve")
def solve_thermo_endpoint(request: QueryRequest):
    """
    Ejecuta la simulación siguiendo el orden de prioridad de proveedores configurados.
    Si el proveedor activo alcanza límite de tokens/cuota o falla de forma recuperable,
    cambia automáticamente al siguiente proveedor con llave sin lanzar error al usuario.
    """
    chain = get_active_provider_chain()

    if not chain:
        return {
            "status": "error",
            "error_code": "NO_API_KEY",
            "message": "No hay ninguna API key configurada.",
            "agent_text_response": (
                "Debes configurar al menos una API key (Groq, Gemini, ChatGPT o Claude) "
                "en el menú **API Keys & Modelos** de la parte superior antes de iniciar una simulación."
            ),
            "terminal_logs": ["[CONFIG] Sin API keys configuradas. Configura al menos un proveedor."],
            "plotly_data": {},
        }

    # Importación perezosa para mantener el arranque de la ventana en < 1 segundo
    from agents.llm_setup import classify_failover_error
    from agents.orchestrator import extract_text_output
    from grapher.processes_plot import reset_plot_context
    from utils.callbacks import WebTerminalLogger

    logger = WebTerminalLogger()
    failover_events: List[str] = []
    failure_summaries: List[str] = []

    for index, target in enumerate(chain):
        rank = index + 1
        provider = target["provider"]
        provider_name = target["name"]
        model = target["model"]
        api_key = target["api_key"]

        logger.logs.append(f"[ENGINE] Ejecutando con #{rank} {provider_name} ({model})...")
        plot_holder = reset_plot_context()

        try:
            executor = _get_orchestrator_executor(provider, api_key, model)
            response = executor.invoke(
                {"input": request.prompt},
                config={"callbacks": [logger]},
            )
            agent_text = extract_text_output(response.get("output", ""))
            plotly_dict = plot_holder.get("plot") or {}

            return {
                "status": "success",
                "agent_text_response": agent_text,
                "terminal_logs": logger.logs,
                "plotly_data": plotly_dict,
                "used_provider": provider,
                "used_provider_name": provider_name,
                "used_model": model,
                "priority_rank": rank,
                "failover_occurred": index > 0,
                "failover_events": failover_events,
            }

        except Exception as exc:
            should_failover, reason = classify_failover_error(exc)
            failure_summaries.append(f"#{rank} {provider_name} ({model}): {reason}")

            has_next = index + 1 < len(chain)
            if should_failover and has_next:
                next_target = chain[index + 1]
                event_msg = (
                    f"#{rank} {provider_name} ({model}) falló ({reason}) -> "
                    f"cambiando automáticamente a #{rank + 1} {next_target['name']} ({next_target['model']})"
                )
                failover_events.append(event_msg)
                logger.logs.append(f"[FAILOVER] {event_msg}")
                continue

            if not should_failover:
                logger.logs.append(f"!! ERROR EN SIMULACIÓN ({provider_name}): {exc}")
                return {
                    "status": "error",
                    "message": str(exc),
                    "agent_text_response": f"Hubo un fallo durante la simulación con {provider_name}: {exc}",
                    "terminal_logs": logger.logs,
                    "plotly_data": {},
                }

            logger.logs.append(f"[ERROR] #{rank} {provider_name} ({model}) falló: {reason}")

    summary_text = "\n".join(f"• {item}" for item in failure_summaries)
    return {
        "status": "error",
        "error_code": "ALL_PROVIDERS_FAILED",
        "message": "Todos los proveedores configurados fallaron.",
        "agent_text_response": (
            "No fue posible completar la solicitud con ninguno de tus proveedores configurados:\n\n"
            f"{summary_text}\n\n"
            "Puedes verificar tus llaves, cambiar de modelo o agregar otro proveedor en **API Keys & Modelos**."
        ),
        "terminal_logs": logger.logs + ["!! ERROR: Se agotaron todos los proveedores disponibles en la lista de prioridad."],
        "plotly_data": {},
    }


# =====================================================================
# ARRANQUE DE APLICACIÓN DE ESCRITORIO (PYWEBVIEW + FALLBACK NAVEGADOR)
# =====================================================================
def _find_free_port(preferred_port: int = 8000) -> int:
    """Usa el puerto preferido si está libre; si no, asigna un puerto local disponible."""
    for candidate in (preferred_port, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("No se encontró un puerto local disponible en 127.0.0.1.")


def _wait_for_server(port: int, timeout_s: float = 12.0) -> bool:
    """Espera activamente hasta que /api/v1/health responda 200 OK."""
    deadline = time.monotonic() + timeout_s
    health_url = f"http://127.0.0.1:{port}/api/v1/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.05)
    return False


def launch_desktop_app() -> None:
    import uvicorn

    preferred_port = int(os.getenv("PR_SMARTSOLVER_PORT", "8000"))
    port = _find_free_port(preferred_port)
    url = f"http://127.0.0.1:{port}"
    force_browser = os.getenv("PR_SMARTSOLVER_MODE", "").strip().lower() == "browser"
    is_frozen = bool(getattr(sys, "frozen", False))

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None if is_frozen else uvicorn.config.LOGGING_CONFIG,
        log_level="warning" if is_frozen else "info",
    )
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, name="uvicorn-server", daemon=True)
    server_thread.start()

    _wait_for_server(port)
    print(f"🤖 {APP_TITLE} v{APP_VERSION} corriendo en {url}")

    # Precalentar módulos de IA y termodinámica en segundo plano sin bloquear la ventana
    threading.Thread(target=_prewarm_simulation_engine, name="engine-prewarm", daemon=True).start()

    if not force_browser:
        try:
            import webview

            icon_path = obtener_ruta(os.path.join("assets", "icon.png"))
            webview.create_window(
                title=f"{APP_TITLE} — Peng-Robinson EOS Simulator",
                url=url,
                width=1360,
                height=860,
                min_size=(960, 640),
                background_color="#09090b",
            )
            start_kwargs = {}
            if sys.platform.startswith("linux") and os.path.exists(icon_path):
                start_kwargs["icon"] = icon_path

            # Bloquea hasta que el usuario cierre la ventana nativa
            webview.start(**start_kwargs)

            # Apagado limpio del servidor al cerrar la ventana
            server.should_exit = True
            server_thread.join(timeout=2.5)
            return
        except Exception as exc:
            print(f"⚠️ Ventana nativa no disponible ({exc}). Abriendo en el navegador del sistema...")

    # Fallback automático al navegador del sistema
    if os.getenv("PR_SMARTSOLVER_NO_BROWSER") != "1":
        webbrowser.open(url)
    try:
        while server_thread.is_alive():
            server_thread.join(timeout=0.5)
    except KeyboardInterrupt:
        server.should_exit = True
        server_thread.join(timeout=2.0)


if __name__ == "__main__":
    launch_desktop_app()

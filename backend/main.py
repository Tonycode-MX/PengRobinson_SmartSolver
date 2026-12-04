import os
import sys
import threading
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

# Asegurar que el directorio backend/ esté en sys.path (soporta ejecución desde raíz o backend/)
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Importaciones del proyecto
from agents.llm_setup import classify_failover_error
from agents.orchestrator import (
    clear_executor_cache,
    extract_text_output,
    get_orchestrator_executor,
)
from grapher.processes_plot import reset_plot_context
from utils.callbacks import WebTerminalLogger
from utils.config_manager import (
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


app = FastAPI(title="PR-SmartSolver API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# INTERFAZ GRÁFICA
# =====================================================================
@app.get("/")
async def servir_interfaz():
    """Sirve el archivo index.html desde la raíz del proyecto o sys._MEIPASS."""
    ruta_html = obtener_ruta("index.html")
    if os.path.exists(ruta_html):
        return FileResponse(ruta_html)
    return {"error": f"No se encontró el archivo HTML en: {ruta_html}"}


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
        clear_executor_cache()
        return {"status": "success", "settings": settings}
    except (ProviderVerificationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/v1/settings/provider/{provider}/key")
def delete_provider_key_endpoint(provider: str):
    """Elimina la API key de un proveedor y lo devuelve bloqueado al fondo de la lista."""
    try:
        settings = delete_provider_key(provider)
        clear_executor_cache()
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
    logger = WebTerminalLogger()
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
            executor = get_orchestrator_executor(provider, api_key, model)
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


def abrir_navegador():
    webbrowser.open("http://127.0.0.1:8000")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PR_SMARTSOLVER_PORT", "8000"))
    if os.getenv("PR_SMARTSOLVER_NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()

    print(f"🤖 Iniciando Servidor PR-SmartSolver en http://127.0.0.1:{port} ...")
    uvicorn.run(app, host="127.0.0.1", port=port)

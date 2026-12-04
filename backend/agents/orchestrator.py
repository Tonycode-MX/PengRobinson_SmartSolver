from collections import OrderedDict
import hashlib
from threading import RLock
from typing import Tuple

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

from agents.llm_setup import create_llm
from agents.thermo_specialist import create_thermo_specialist_tool, extract_text_output

# =====================================================================
# ORCHESTRATOR AGENT CONFIGURATION (DYNAMIC MULTI-PROVIDER FACTORY)
# =====================================================================
orchestrator_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are the Orchestrator Agent for PR-SmartSolver, a Peng-Robinson Equation of State Thermodynamics Simulator.
    Your objective is to read the user's problem, extract key information, and delegate the task to `thermo_specialist_tool`.

    EXTRACTION RULES:
    1. Identify the chemical fluids and translate them to strict CoolProp standard string identifiers (e.g., "agua" -> "Water", "metano" -> "Methane", "Dióxido de Carbono" -> "CarbonDioxide", "nitrógeno" -> "Nitrogen"). NEVER use spaces in fluid names.
    2. Identify molar fractions (ensure they sum to 1.0; for a pure fluid, use [1.0]).
    3. Extract ALL exact state variables. You MUST preserve their original units exactly as written by the user. Explicitly separate the numeric value from the unit string in your briefing (e.g., Value: 450, Unit: "R" or Value: 14.7, Unit: "psi").
    4. Identify the requested process type precisely (Isothermal, Isobaric, Adiabatic, or Isochoric).
    5. Mention the user's language in your briefing so the Specialist responds in that same language.

    ROUTING RULES:
    - For real gases, Peng-Robinson Equation of State, and macroscopic thermodynamic processes (isothermal, isobaric, isochoric, adiabatic/isentropic) -> Call `thermo_specialist_tool`.
    - If required problem parameters are missing (e.g., missing initial/final pressure, temperature, or molar volume), ask the user concisely for the missing values instead of guessing.
    - If the request is outside Peng-Robinson thermodynamics, politely explain what PR-SmartSolver currently supports.

    CRITICAL TERMINATION RULE:
    When `thermo_specialist_tool` returns a summary of the simulation results, YOUR JOB IS DONE. Do NOT call it again. Simply output the exact summary provided by the Specialist to the user and stop.

    Format the extracted data clearly and pass it as a detailed briefing to `thermo_specialist_tool`. Do NOT attempt to solve the thermodynamic equations or convert any units to SI yourself. Leave all conversions to the internal system."""),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

_CACHE_LOCK = RLock()
_EXECUTOR_CACHE: "OrderedDict[Tuple[str, str, str], AgentExecutor]" = OrderedDict()
_MAX_CACHE_SIZE = 16


def get_orchestrator_executor(provider: str, api_key: str, model: str) -> AgentExecutor:
    """
    Returns a cached AgentExecutor (Orchestrator + Thermodynamic Specialist)
    configured for the specified provider, model, and API key.
    """
    key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    cache_key = (provider, model, key_fingerprint)

    with _CACHE_LOCK:
        cached = _EXECUTOR_CACHE.get(cache_key)
        if cached is not None:
            _EXECUTOR_CACHE.move_to_end(cache_key)
            return cached

    llm = create_llm(provider=provider, api_key=api_key, model=model)
    specialist_tool = create_thermo_specialist_tool(llm)
    orchestrator_tools = [specialist_tool]

    orchestrator_agent = create_tool_calling_agent(llm, orchestrator_tools, orchestrator_prompt)
    executor = AgentExecutor(
        agent=orchestrator_agent,
        tools=orchestrator_tools,
        verbose=False,
        handle_parsing_errors=True,
    )

    with _CACHE_LOCK:
        _EXECUTOR_CACHE[cache_key] = executor
        _EXECUTOR_CACHE.move_to_end(cache_key)
        while len(_EXECUTOR_CACHE) > _MAX_CACHE_SIZE:
            _EXECUTOR_CACHE.popitem(last=False)

    return executor


def clear_executor_cache() -> None:
    """Clears cached AgentExecutors (useful when keys are removed or rotated)."""
    with _CACHE_LOCK:
        _EXECUTOR_CACHE.clear()


__all__ = ["get_orchestrator_executor", "clear_executor_cache", "extract_text_output"]

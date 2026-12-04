from typing import Any, Dict, List
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.agents import AgentAction


class WebTerminalLogger(BaseCallbackHandler):
    """
    Custom callback handler that captures Orchestrator and Specialist
    tool invocations, parameters, completions, and errors for display
    in the frontend web terminal.
    """

    def __init__(self):
        self.logs: List[str] = []

    def on_chain_start(self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs: Any) -> Any:
        pass

    def on_agent_action(self, action: AgentAction, **kwargs: Any) -> Any:
        self.logs.append(f"[TOOL CALL] Agent invoking: [{action.tool}]")
        self.logs.append(f"[PARAMS] {action.tool_input}")

    def on_tool_end(self, output: Any, **kwargs: Any) -> Any:
        self.logs.append("[OK] Tool execution completed successfully.")

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> Any:
        self.logs.append(f"[TOOL ERROR] {type(error).__name__}: {error}")

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> Any:
        pass

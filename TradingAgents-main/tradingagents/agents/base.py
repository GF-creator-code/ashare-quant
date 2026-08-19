"""Base agent contract for the TradingAgents framework.

All analyst, researcher, risk-debater, manager, and trader agents share a
common shape: they receive a LangGraph state dict, produce a state update
dict, and are created from an LLM instance plus optional keyword arguments.

New agents should subclass ``BaseAgent`` and implement ``__call__``.
Existing factory-function agents continue to work unchanged — this module
provides the *future* contract, not a retroactive requirement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional


class BaseAgent(ABC):
    """Abstract base for all graph-node agents.

    Subclasses must implement:

    * ``__call__(state) -> dict`` — the LangGraph node function.
    * ``create(llm, **kwargs) -> BaseAgent`` — factory classmethod.

    Optional overrides:

    * ``tools`` — list of callable tool functions the agent may invoke.
    * ``system_prompt`` — the core system message (without tool/message
      template wrapping performed by the agent's node function).
    """

    tools: List[Callable[..., Any]] = []
    system_prompt: str = ""

    @abstractmethod
    def __call__(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the agent against a LangGraph state.

        Args:
            state: The current ``AgentState`` dict.

        Returns:
            A partial state update dict (e.g. ``{"messages": [...], "market_report": "..."}``).
        """
        ...

    @classmethod
    @abstractmethod
    def create(cls, llm: Any, **kwargs: Any) -> "BaseAgent":
        """Factory: instantiate the agent from an LLM and optional overrides.

        Args:
            llm: A LangChain chat model instance.
            **kwargs: Agent-specific configuration.

        Returns:
            A ready-to-use agent callable.
        """
        ...

    def __repr__(self) -> str:
        cls_name = type(self).__name__
        tools_n = len(self.tools)
        return f"<{cls_name} tools={tools_n}>"

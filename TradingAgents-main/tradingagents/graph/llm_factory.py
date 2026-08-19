"""LLM client creation for the TradingAgents graph.

Extracted from ``TradingAgentsGraph.__init__`` so the orchestration class
stays focused on coordination rather than infrastructure wiring.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from tradingagents.llm_clients import create_llm_client


def _get_provider_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """Build provider-specific kwargs for LLM client creation."""
    kwargs = {}
    provider = config.get("llm_provider", "").lower()

    if provider == "google":
        thinking_level = config.get("google_thinking_level")
        if thinking_level:
            kwargs["thinking_level"] = thinking_level
    elif provider == "openai":
        reasoning_effort = config.get("openai_reasoning_effort")
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
    elif provider == "anthropic":
        effort = config.get("anthropic_effort")
        if effort:
            kwargs["effort"] = effort

    return kwargs


def create_llm_pair(
    config: Dict[str, Any],
    callbacks: list = None,
) -> Tuple[Any, Any]:
    """Create the (deep_thinking_llm, quick_thinking_llm) pair from config.

    Args:
        config: Full runtime configuration dict.
        callbacks: Optional list of LangChain callback handlers.

    Returns:
        Tuple of (deep_llm, quick_llm) LangChain chat model instances.
    """
    llm_kwargs = _get_provider_kwargs(config)
    if callbacks:
        llm_kwargs["callbacks"] = callbacks

    deep_client = create_llm_client(
        provider=config["llm_provider"],
        model=config["deep_think_llm"],
        base_url=config.get("backend_url"),
        **llm_kwargs,
    )
    quick_client = create_llm_client(
        provider=config["llm_provider"],
        model=config["quick_think_llm"],
        base_url=config.get("backend_url"),
        **llm_kwargs,
    )

    return deep_client.get_llm(), quick_client.get_llm()

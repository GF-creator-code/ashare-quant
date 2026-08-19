"""Tool-node creation for the TradingAgents graph.

Extracted from ``TradingAgentsGraph._create_tool_nodes`` so the tool
configuration lives independently of the orchestration class.
"""

from __future__ import annotations

from typing import Dict

from langgraph.prebuilt import ToolNode

from tradingagents.agents.utils.agent_utils import (
    get_stock_data,
    get_indicators,
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_news,
    get_insider_transactions,
    get_global_news,
)


def create_tool_nodes() -> Dict[str, ToolNode]:
    """Create the per-analyst tool-node dictionary.

    Each key corresponds to an analyst type (``"market"``, ``"social"``,
    ``"news"``, ``"fundamentals"``) and maps to a ``ToolNode`` with the
    tools that analyst is authorised to invoke.
    """
    return {
        "market": ToolNode(
            [
                get_stock_data,
                get_indicators,
            ]
        ),
        "social": ToolNode(
            [
                get_news,
            ]
        ),
        "news": ToolNode(
            [
                get_news,
                get_global_news,
                get_insider_transactions,
            ]
        ),
        "fundamentals": ToolNode(
            [
                get_fundamentals,
                get_balance_sheet,
                get_cashflow,
                get_income_statement,
            ]
        ),
    }

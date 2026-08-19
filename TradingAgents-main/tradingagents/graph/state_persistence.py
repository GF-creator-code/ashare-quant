"""State persistence: JSON logging and SQLite checkpoint/resume.

Extracted from ``TradingAgentsGraph`` so the persistence concern lives in
one place and can be tested / swapped independently.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

from tradingagents.agents.utils.agent_states import AgentState
from tradingagents.dataflows.utils import safe_ticker_component

from .checkpointer import (
    checkpoint_step,
    clear_checkpoint,
    get_checkpointer,
    thread_id,
)

logger = logging.getLogger(__name__)


class StatePersistence:
    """Persists graph run state to disk and manages checkpoint/resume."""

    def __init__(self, config: Dict[str, Any]):
        self._config = config
        self._checkpointer_ctx = None

    # -- JSON log ----------------------------------------------------------

    def log_state(
        self,
        ticker: str,
        trade_date: str,
        final_state: AgentState,
    ) -> dict:
        """Build a loggable dict and write it to the results directory.

        Returns the logged dict for callers that want to keep it in memory.
        """
        log_entry = {
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "market_report": final_state["market_report"],
            "sentiment_report": final_state["sentiment_report"],
            "news_report": final_state["news_report"],
            "fundamentals_report": final_state["fundamentals_report"],
            "investment_debate_state": {
                "bull_history": final_state["investment_debate_state"]["bull_history"],
                "bear_history": final_state["investment_debate_state"]["bear_history"],
                "history": final_state["investment_debate_state"]["history"],
                "current_response": final_state["investment_debate_state"]["current_response"],
                "judge_decision": final_state["investment_debate_state"]["judge_decision"],
            },
            "trader_investment_decision": final_state["trader_investment_plan"],
            "risk_debate_state": {
                "aggressive_history": final_state["risk_debate_state"]["aggressive_history"],
                "conservative_history": final_state["risk_debate_state"]["conservative_history"],
                "neutral_history": final_state["risk_debate_state"]["neutral_history"],
                "history": final_state["risk_debate_state"]["history"],
                "judge_decision": final_state["risk_debate_state"]["judge_decision"],
            },
            "investment_plan": final_state["investment_plan"],
            "final_trade_decision": final_state["final_trade_decision"],
        }

        safe_ticker = safe_ticker_component(ticker)
        directory = (
            Path(self._config["results_dir"])
            / safe_ticker
            / "TradingAgentsStrategy_logs"
        )
        directory.mkdir(parents=True, exist_ok=True)

        log_path = directory / f"full_states_log_{trade_date}.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_entry, f, indent=4)

        return log_entry

    # -- Checkpoint / resume -----------------------------------------------

    def begin_checkpoint(self, ticker: str) -> None:
        """Activate the per-ticker SQLite checkpointer (context-managed)."""
        if not self._config.get("checkpoint_enabled"):
            return
        self._checkpointer_ctx = get_checkpointer(
            self._config["data_cache_dir"], ticker,
        )
        self._checkpointer_ctx.__enter__()

    def end_checkpoint(self) -> None:
        """Deactivate the checkpointer and restore the default graph."""
        if self._checkpointer_ctx is not None:
            self._checkpointer_ctx.__exit__(None, None, None)
            self._checkpointer_ctx = None

    def get_saver(self):
        """Return the active SqliteSaver, or None if checkpoints are off."""
        if self._checkpointer_ctx is not None:
            # The context manager returns the saver on __enter__
            return getattr(self._checkpointer_ctx, '_saver', None)
        return None

    def resume_step(self, ticker: str, trade_date: str) -> int | None:
        """Return the last completed step number, or None for a fresh run."""
        if not self._config.get("checkpoint_enabled"):
            return None
        return checkpoint_step(
            self._config["data_cache_dir"], ticker, str(trade_date),
        )

    def clear_checkpoint(self, ticker: str, trade_date: str) -> None:
        """Remove checkpoint state after a successful run."""
        if self._config.get("checkpoint_enabled"):
            clear_checkpoint(
                self._config["data_cache_dir"], ticker, str(trade_date),
            )

    @staticmethod
    def thread_id(ticker: str, trade_date: str) -> str:
        """Build a LangGraph thread_id for this ticker + date."""
        return thread_id(ticker, str(trade_date))

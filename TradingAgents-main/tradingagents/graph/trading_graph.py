# TradingAgents/graph/trading_graph.py

import logging
import os
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

from tradingagents.agents import *
from tradingagents.config import load_config
from tradingagents.agents.utils.memory import TradingMemoryLog
from tradingagents.agents.utils.agent_states import (
    AgentState,
    InvestDebateState,
    RiskDebateState,
)
from tradingagents.dataflows.config import set_config

from .llm_factory import create_llm_pair
from .tool_factory import create_tool_nodes
from .benchmark import resolve_benchmark, fetch_returns
from .state_persistence import StatePersistence
from .conditional_logic import ConditionalLogic
from .setup import GraphSetup
from .propagation import Propagator
from .reflection import Reflector
from .signal_processing import SignalProcessor


class TradingAgentsGraph:
    """Main class that orchestrates the trading agents framework.

    Coordinates the LLM pair, tool nodes, memory log, persistence layer,
    and LangGraph workflow — each of which has been extracted into its own
    module for testability and independent evolution.
    """

    def __init__(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=False,
        config: Dict[str, Any] = None,
        callbacks: Optional[List] = None,
    ):
        """Initialize the trading agents graph and components.

        Args:
            selected_analysts: List of analyst types to include.
            debug: Whether to emit per-node streaming output.
            config: Configuration dictionary. If None, loads from env + defaults.
            callbacks: Optional list of LangChain callback handlers.
        """
        self.debug = debug
        self.config = config if config is not None else load_config()
        self.callbacks = callbacks or []

        # Update the dataflows layer's config (backward-compatible global).
        set_config(self.config)

        # Create necessary directories
        os.makedirs(self.config["data_cache_dir"], exist_ok=True)
        os.makedirs(self.config["results_dir"], exist_ok=True)

        # --- Infrastructure (extracted to dedicated modules) ---

        # LLMs
        self.deep_thinking_llm, self.quick_thinking_llm = create_llm_pair(
            self.config, callbacks=self.callbacks,
        )

        # Tool nodes
        self.tool_nodes = create_tool_nodes()

        # Persistence
        self.persistence = StatePersistence(self.config)

        # Memory log
        self.memory_log = TradingMemoryLog(self.config)

        # --- Core graph components ---

        self.conditional_logic = ConditionalLogic(
            max_debate_rounds=self.config["max_debate_rounds"],
            max_risk_discuss_rounds=self.config["max_risk_discuss_rounds"],
        )
        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.tool_nodes,
            self.conditional_logic,
            analyst_concurrency_limit=self.config.get("analyst_concurrency_limit", 1),
        )

        self.propagator = Propagator(
            max_recur_limit=self.config.get("max_recur_limit", 100),
        )
        self.reflector = Reflector(self.quick_thinking_llm)
        self.signal_processor = SignalProcessor(self.quick_thinking_llm)

        # --- State ---

        self.curr_state = None
        self.ticker = None
        self.log_states_dict = {}  # date → full state dict

        # Graph workflow (may be recompiled with a checkpointer later)
        self.workflow = self.graph_setup.setup_graph(selected_analysts)
        self.graph = self.workflow.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def propagate(self, company_name, trade_date, asset_type: str = "stock",
                  quantitative_context: str = ""):
        """Run the trading agents graph for a ticker on a specific date.

        ``asset_type`` selects between the stock pipeline (default) and the
        crypto pipeline (``"crypto"``).  When ``checkpoint_enabled`` is set
        in config, the graph is recompiled with a per-ticker SqliteSaver so a
        crashed run can resume from the last successful node on a subsequent
        invocation with the same ticker+date.

        ``quantitative_context`` is injected into the initial agent state so
        that factor data (P1 anchoring) is available to all analyst agents.
        """
        self.ticker = company_name

        # Resolve any pending memory-log entries for this ticker.
        self._resolve_pending_entries(company_name)

        # Activate checkpoint/resume if opted in.
        if self.config.get("checkpoint_enabled"):
            self.persistence.begin_checkpoint(company_name)
            saver = self.persistence.get_saver()
            if saver is not None:
                self.graph = self.workflow.compile(checkpointer=saver)

            step = self.persistence.resume_step(company_name, str(trade_date))
            if step is not None:
                logger.info(
                    "Resuming from step %d for %s on %s",
                    step, company_name, trade_date,
                )
            else:
                logger.info("Starting fresh for %s on %s", company_name, trade_date)

        try:
            return self._run_graph(company_name, trade_date, asset_type=asset_type,
                                   quantitative_context=quantitative_context)
        finally:
            self.persistence.end_checkpoint()
            if self.config.get("checkpoint_enabled"):
                self.graph = self.workflow.compile()

    def process_signal(self, full_signal):
        """Extract the core decision rating from a PM decision string."""
        return self.signal_processor.process_signal(full_signal)

    # ------------------------------------------------------------------
    # Internal helpers (delegate to extracted modules)
    # ------------------------------------------------------------------

    def _resolve_benchmark(self, ticker: str) -> str:
        """Pick the benchmark ticker for alpha calculation."""
        return resolve_benchmark(ticker, self.config)

    def _fetch_returns(self, ticker, trade_date, holding_days=5, benchmark="SPY"):
        """Fetch raw and alpha returns (delegates to benchmark module)."""
        return fetch_returns(ticker, trade_date, holding_days, benchmark)

    def _resolve_pending_entries(self, ticker: str) -> None:
        """Resolve pending log entries for *ticker* at the start of a new run."""
        pending = [
            e for e in self.memory_log.get_pending_entries()
            if e["ticker"] == ticker
        ]
        if not pending:
            return

        benchmark = self._resolve_benchmark(ticker)
        updates = []
        for entry in pending:
            raw, alpha, days = self._fetch_returns(
                ticker, entry["date"], benchmark=benchmark,
            )
            if raw is None:
                continue
            reflection = self.reflector.reflect_on_final_decision(
                final_decision=entry.get("decision", ""),
                raw_return=raw,
                alpha_return=alpha,
                benchmark_name=benchmark,
            )
            updates.append({
                "ticker": ticker,
                "trade_date": entry["date"],
                "raw_return": raw,
                "alpha_return": alpha,
                "holding_days": days,
                "reflection": reflection,
            })

        if updates:
            self.memory_log.batch_update_with_outcomes(updates)

    def _run_graph(self, company_name, trade_date, asset_type: str = "stock",
                   quantitative_context: str = ""):
        """Execute the graph and persist the resulting state."""
        past_context = self.memory_log.get_past_context(company_name)
        init_agent_state = self.propagator.create_initial_state(
            company_name, trade_date,
            asset_type=asset_type, past_context=past_context,
            quantitative_context=quantitative_context,
        )
        args = self.propagator.get_graph_args()

        # Inject thread_id for checkpoint resume.
        if self.config.get("checkpoint_enabled"):
            tid = StatePersistence.thread_id(company_name, str(trade_date))
            args.setdefault("config", {}).setdefault("configurable", {})["thread_id"] = tid

        if self.debug:
            trace = []
            for chunk in self.graph.stream(init_agent_state, **args):
                if len(chunk["messages"]) > 0:
                    chunk["messages"][-1].pretty_print()
                    trace.append(chunk)
            final_state = {}
            for chunk in trace:
                final_state.update(chunk)
        else:
            final_state = self.graph.invoke(init_agent_state, **args)

        self.curr_state = final_state

        # Persist state log to disk.
        log_entry = self.persistence.log_state(
            self.ticker, trade_date, final_state,
        )
        self.log_states_dict[str(trade_date)] = log_entry

        # Store decision for deferred reflection.
        self.memory_log.store_decision(
            ticker=company_name,
            trade_date=trade_date,
            final_trade_decision=final_state["final_trade_decision"],
        )

        # Clear checkpoint on success.
        self.persistence.clear_checkpoint(company_name, str(trade_date))

        return final_state, self.process_signal(final_state["final_trade_decision"])

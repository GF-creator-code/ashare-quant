"""Backtesting module for TradingAgents.

Validates trading decisions by replaying them against historical data
using the backtrader framework.
"""

from .engine import BacktestEngine, BacktestResult
from .data_manager import download_stock_data, download_benchmark_data, to_backtrader_feed
from .strategies import DecisionReplayStrategy, BuyAndHoldStrategy, BenchmarkStrategy
from .metrics import compute_all_metrics
from .reporter import console_summary, markdown_report, save_report
from .runner import run_backtest_from_memory, run_backtest_single

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "download_stock_data",
    "download_benchmark_data",
    "to_backtrader_feed",
    "DecisionReplayStrategy",
    "BuyAndHoldStrategy",
    "BenchmarkStrategy",
    "compute_all_metrics",
    "console_summary",
    "markdown_report",
    "save_report",
    "run_backtest_from_memory",
    "run_backtest_single",
]

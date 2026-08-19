"""
Quant Risk — 风控层 v4.0
=========================
持仓管理、仓位优化、回测引擎。

模块:
    backtest.py — 事件驱动回测引擎 (A股规则)
"""

from quant.risk.backtest import (
    AShareRules,
    BacktestEngine,
    ModelScoreStrategy,
    OrderRejection,
    PortfolioSnapshot,
    Position,
    Strategy,
    TopNRebalanceStrategy,
    Trade,
)

__all__ = [
    "AShareRules",
    "BacktestEngine",
    "ModelScoreStrategy",
    "OrderRejection",
    "PortfolioSnapshot",
    "Position",
    "Strategy",
    "TopNRebalanceStrategy",
    "Trade",
]

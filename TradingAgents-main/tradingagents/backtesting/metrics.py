"""Standalone performance metrics calculator.

Works with a list of trades (dicts) or a daily equity curve.
No dependency on backtrader — can be used with any trade data.
"""

from __future__ import annotations

import math
from typing import Optional
from datetime import datetime


def total_return(initial: float, final: float) -> float:
    """Simple return: (final - initial) / initial."""
    return (final - initial) / initial if initial != 0 else 0.0


def cagr(begin_value: float, end_value: float, days: int) -> float:
    """Compound Annual Growth Rate."""
    if days <= 0 or begin_value <= 0:
        return 0.0
    years = days / 365.25
    return (end_value / begin_value) ** (1.0 / years) - 1.0


def annualized_volatility(daily_returns: list[float]) -> float:
    """Annualized volatility from daily returns."""
    if len(daily_returns) < 2:
        return 0.0
    mean_r = sum(daily_returns) / len(daily_returns)
    variance = sum((r - mean_r) ** 2 for r in daily_returns) / (len(daily_returns) - 1)
    return math.sqrt(variance) * math.sqrt(252)


def sharpe_ratio(
    daily_returns: list[float],
    risk_free_rate: float = 0.02,
) -> Optional[float]:
    """Annualized Sharpe ratio."""
    vol = annualized_volatility(daily_returns)
    if vol == 0:
        return None
    mean_r = sum(daily_returns) / len(daily_returns)
    annual_return = (1 + mean_r) ** 252 - 1
    return (annual_return - risk_free_rate) / vol


def max_drawdown(equity_curve: list[float]) -> tuple[float, int]:
    """Maximum drawdown and its duration in days.

    Returns:
        (max_drawdown_pct, max_drawdown_duration_days)
    """
    if not equity_curve:
        return 0.0, 0

    peak = equity_curve[0]
    max_dd = 0.0
    max_dd_days = 0
    current_dd_start = 0
    in_drawdown = False

    for i, value in enumerate(equity_curve):
        if value > peak:
            peak = value
            in_drawdown = False
        else:
            if not in_drawdown:
                current_dd_start = i
                in_drawdown = True
            dd = (peak - value) / peak
            if dd > max_dd:
                max_dd = dd
                max_dd_days = i - current_dd_start

    return max_dd, max_dd_days


def calmar_ratio(cagr_value: float, max_dd: float) -> Optional[float]:
    """Calmar ratio = CAGR / max drawdown."""
    if max_dd == 0:
        return None
    return cagr_value / abs(max_dd)


def win_rate(trades: list[dict]) -> float:
    """Fraction of winning trades."""
    if not trades:
        return 0.0
    won = sum(1 for t in trades if t.get("pnl", 0) > 0)
    return won / len(trades)


def profit_factor(trades: list[dict]) -> Optional[float]:
    """Gross profit / gross loss."""
    gross_win = sum(t["pnl"] for t in trades if t.get("pnl", 0) > 0)
    gross_loss = abs(sum(t["pnl"] for t in trades if t.get("pnl", 0) < 0))
    return gross_win / gross_loss if gross_loss > 0 else None


def _daily_returns_from_curve(curve: list[float]) -> list[float]:
    """Convert equity curve to daily returns."""
    if len(curve) < 2:
        return []
    returns = []
    for i in range(1, len(curve)):
        if curve[i - 1] != 0:
            returns.append((curve[i] - curve[i - 1]) / curve[i - 1])
    return returns


def compute_all_metrics(
    trades: list[dict],
    equity_curve: list[float],
    initial_cash: float = 100_000,
    benchmark_curve: Optional[list[float]] = None,
    risk_free_rate: float = 0.02,
) -> dict:
    """Compute comprehensive performance metrics from trade list and equity curve.

    Args:
        trades: List of dicts with keys [date, pnl, ticker, action]
        equity_curve: Daily portfolio values
        initial_cash: Starting capital
        benchmark_curve: Optional benchmark daily values
        risk_free_rate: Annual risk-free rate

    Returns:
        Dict of metrics
    """
    days = len(equity_curve)
    final_value = equity_curve[-1] if equity_curve else initial_cash
    daily_r = _daily_returns_from_curve(equity_curve)

    metrics = {
        "initial_cash": initial_cash,
        "final_value": final_value,
        "total_return_pct": total_return(initial_cash, final_value) * 100,
        "cagr_pct": cagr(initial_cash, final_value, days) * 100,
        "annual_volatility_pct": annualized_volatility(daily_r) * 100,
        "sharpe_ratio": sharpe_ratio(daily_r, risk_free_rate),
        "max_drawdown_pct": max_drawdown(equity_curve)[0] * 100,
        "max_drawdown_days": max_drawdown(equity_curve)[1],
        "calmar_ratio": calmar_ratio(cagr(initial_cash, final_value, days), max_drawdown(equity_curve)[0]),
        "total_trades": len(trades),
        "win_rate_pct": win_rate(trades) * 100,
        "profit_factor": profit_factor(trades),
    }

    # Trade-level averages
    if trades:
        wins = [t["pnl"] for t in trades if t.get("pnl", 0) > 0]
        losses = [t["pnl"] for t in trades if t.get("pnl", 0) < 0]
        metrics["avg_win_pct"] = (sum(wins) / len(wins) / initial_cash * 100) if wins else 0.0
        metrics["avg_loss_pct"] = (sum(losses) / len(losses) / initial_cash * 100) if losses else 0.0

    # Benchmark alpha
    if benchmark_curve and len(benchmark_curve) == len(equity_curve):
        bench_return = total_return(benchmark_curve[0], benchmark_curve[-1]) * 100
        metrics["benchmark_return_pct"] = bench_return
        metrics["alpha_pct"] = metrics["total_return_pct"] - bench_return

    return metrics

"""Benchmark resolution and return-fetching logic.

Extracted from ``TradingAgentsGraph`` so the benchmark helpers can be
used independently (e.g. backtesting, standalone alpha calculation).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple, Optional

import yfinance as yf

from tradingagents.dataflows.eastmoney import fetch_close_prices, is_a_share_symbol

logger = logging.getLogger(__name__)


def resolve_benchmark(ticker: str, config: Dict[str, Any]) -> str:
    """Pick the benchmark ticker for alpha calculation against ``ticker``.

    ``config["benchmark_ticker"]`` overrides everything when set; otherwise
    the suffix map matches the ticker's exchange suffix (e.g. ``.T`` for
    Tokyo). US-listed tickers without a dotted suffix fall through to the
    empty-suffix entry (SPY by default).
    """
    explicit = config.get("benchmark_ticker")
    if explicit:
        return explicit
    if is_a_share_symbol(ticker):
        return "000300.SH"
    benchmark_map = config.get("benchmark_map", {})
    ticker_upper = ticker.upper()
    for suffix, benchmark in benchmark_map.items():
        if suffix and ticker_upper.endswith(suffix.upper()):
            return benchmark
    return benchmark_map.get("", "SPY")


def fetch_returns(
    ticker: str,
    trade_date: str,
    holding_days: int = 5,
    benchmark: str = "SPY",
) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    """Fetch raw and alpha return for ticker over holding_days from trade_date.

    Returns ``(raw_return, alpha_return, actual_holding_days)`` or
    ``(None, None, None)`` if price data is unavailable.
    """
    try:
        start = datetime.strptime(trade_date, "%Y-%m-%d")
        end = start + timedelta(days=holding_days + 7)
        end_str = end.strftime("%Y-%m-%d")

        if is_a_share_symbol(ticker) or is_a_share_symbol(benchmark):
            stock = fetch_close_prices(ticker, trade_date, end_str).set_index("Date")
            bench = fetch_close_prices(benchmark, trade_date, end_str).set_index("Date")
        else:
            stock = yf.Ticker(ticker).history(start=trade_date, end=end_str)
            bench = yf.Ticker(benchmark).history(start=trade_date, end=end_str)

        if len(stock) < 2 or len(bench) < 2:
            return None, None, None

        actual_days = min(holding_days, len(stock) - 1, len(bench) - 1)
        raw = float(
            (stock["Close"].iloc[actual_days] - stock["Close"].iloc[0])
            / stock["Close"].iloc[0]
        )
        bench_ret = float(
            (bench["Close"].iloc[actual_days] - bench["Close"].iloc[0])
            / bench["Close"].iloc[0]
        )
        alpha = raw - bench_ret
        return raw, alpha, actual_days
    except Exception as e:
        logger.warning(
            "Could not resolve outcome for %s on %s vs %s (will retry next run): %s",
            ticker, trade_date, benchmark, e,
        )
        return None, None, None

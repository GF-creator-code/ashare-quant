"""Historical data download and cache for backtesting.

Uses the public ``download_ohlcv`` helper from the dataflows layer so
backtesting shares the same vendor/failover chain as the agent tools.
Data is cached to ``~/.tradingagents/cache/`` as parquet files.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

from tradingagents.dataflows.interface import download_ohlcv


CACHE_DIR = Path.home() / ".tradingagents" / "cache"
CACHE_TTL = timedelta(days=1)


def _normalize_ticker(ticker: str) -> str:
    """Strip exchange suffix: '600519.SH' → '600519'."""
    return ticker.split(".")[0].upper()


def download_stock_data(
    ticker: str,
    start: str,
    end: str,
    adjust: str = "qfq",
) -> pd.DataFrame:
    """Download A-share daily OHLCV data.

    Uses the dataflows interface layer which provides vendor routing
    with automatic fallback.

    Args:
        ticker: Stock code like '600519.SH' or '600519'.
        start: Start date 'YYYYMMDD'.
        end: End date 'YYYYMMDD'.
        adjust: 'qfq' (前复权), 'hfq' (后复权), or '' (不复权).

    Returns:
        DataFrame with columns [date, open, high, low, close, volume].
    """
    code = _normalize_ticker(ticker)

    # Check cache
    cache_path = CACHE_DIR / f"stock_{code}_{start}_{end}.parquet"
    if cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        if datetime.now() - mtime < CACHE_TTL:
            df = pd.read_parquet(cache_path)
            if not df.empty:
                return df

    # Delegate to the shared dataflows download helper
    df = download_ohlcv(ticker, start, end)

    df = df.dropna(subset=["open", "close"])
    df = df.sort_values("date").reset_index(drop=True)

    # Save cache
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)

    return df


def download_benchmark_data(
    benchmark: str = "sh000300",
    start: str = "20200101",
    end: str = "20500101",
) -> pd.DataFrame:
    """Download benchmark index daily data.

    Uses the dataflows interface layer for vendor routing and fallback.

    Args:
        benchmark: Index code like 'sh000300' (CSI 300),
                   'sh000001' (SSE Composite).
        start: Start date 'YYYYMMDD'.
        end: End date 'YYYYMMDD'.

    Returns:
        DataFrame with columns [date, open, high, low, close, volume].
    """
    cache_path = CACHE_DIR / f"bench_{benchmark}_{start}_{end}.parquet"
    if cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        if datetime.now() - mtime < CACHE_TTL:
            df = pd.read_parquet(cache_path)
            if not df.empty:
                return df

    # Map benchmark codes to eastmoney format
    bench_map = {
        "sh000300": "000300.SH",
        "sh000001": "000001.SH",
        "sz399001": "399001.SZ",
        "sz399006": "399006.SZ",
    }
    symbol = bench_map.get(benchmark, "000300.SH")

    df = download_ohlcv(symbol, start, end)

    df = df.dropna(subset=["close"])
    df = df.sort_values("date").reset_index(drop=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)

    return df


def to_backtrader_feed(df: pd.DataFrame):
    """Convert a DataFrame to a backtrader PandasData feed.

    Expects columns: date, open, high, low, close, volume.
    """
    import backtrader as bt

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return bt.feeds.PandasData(dataname=df)

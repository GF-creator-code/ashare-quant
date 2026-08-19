from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from io import StringIO
import os
import time
from typing import Annotated

from dateutil.relativedelta import relativedelta
import pandas as pd
from stockstats import wrap

from .errors import DataVendorError


@contextmanager
def _no_proxy_env():
    old_upper = os.environ.get("NO_PROXY")
    old_lower = os.environ.get("no_proxy")
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    try:
        yield
    finally:
        if old_upper is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = old_upper
        if old_lower is None:
            os.environ.pop("no_proxy", None)
        else:
            os.environ["no_proxy"] = old_lower


def _stock_code(symbol: str) -> str:
    raw = symbol.strip().upper()
    if raw.startswith(("SH", "SZ", "BJ")):
        raw = raw[2:]
    if "." in raw:
        raw = raw.split(".", 1)[0]
    if not raw.isdigit() or len(raw) != 6:
        raise DataVendorError(f"efinance only supports 6-digit A-share symbols, got {symbol}")
    return raw


def _compact_date(value: str) -> str:
    return datetime.strptime(value, "%Y-%m-%d").strftime("%Y%m%d")


def _retry(callable_):
    last_exc = None
    for attempt in range(3):
        try:
            with _no_proxy_env():
                return callable_()
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise last_exc


def _fetch_daily(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    import efinance as ef

    code = _stock_code(symbol)
    df = _retry(lambda: ef.stock.get_quote_history(
        code,
        beg=_compact_date(start_date),
        end=_compact_date(end_date),
        klt=101,
        fqt=1,
    ))
    if df is None or df.empty:
        raise DataVendorError(f"efinance returned no daily data for {symbol}")

    rename = {
        "日期": "Date",
        "开盘": "Open",
        "收盘": "Close",
        "最高": "High",
        "最低": "Low",
        "成交量": "Volume",
        "成交额": "Amount",
        "振幅": "AmplitudePct",
        "涨跌幅": "ChangePct",
        "涨跌额": "Change",
        "换手率": "TurnoverPct",
    }
    df = df.rename(columns=rename)
    keep = [col for col in rename.values() if col in df.columns]
    df = df[keep].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for column in [col for col in df.columns if col != "Date"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=["Date", "Close"])


def get_stock(
    symbol: Annotated[str, "A-share ticker, for example 600519.SH or 000001.SZ"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    try:
        df = _fetch_daily(symbol, start_date, end_date)
    except Exception as exc:
        raise DataVendorError(f"efinance stock data unavailable for {symbol}: {exc}") from exc

    output = StringIO()
    df.to_csv(output, index=False, date_format="%Y-%m-%d")
    return (
        f"# efinance A-share daily data for {symbol.upper()} from {start_date} to {end_date}\n"
        f"# Total records: {len(df)}\n"
        f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        + output.getvalue()
    )


def get_indicator(
    symbol: Annotated[str, "A-share ticker, for example 600519.SH or 000001.SZ"],
    indicator: Annotated[str, "technical indicator to calculate"],
    curr_date: Annotated[str, "current trading date in YYYY-mm-dd format"],
    look_back_days: Annotated[int, "how many calendar days to report"],
) -> str:
    descriptions = {
        "close_50_sma": "50 SMA: medium-term trend and dynamic support/resistance.",
        "close_200_sma": "200 SMA: long-term trend benchmark.",
        "close_10_ema": "10 EMA: short-term responsive trend signal.",
        "macd": "MACD: momentum based on moving-average differences.",
        "macds": "MACD Signal: smoothed MACD signal line.",
        "macdh": "MACD Histogram: gap between MACD and signal.",
        "rsi": "RSI: momentum oscillator for overbought/oversold conditions.",
        "boll": "Bollinger Middle Band: 20-day moving average baseline.",
        "boll_ub": "Bollinger Upper Band: upper volatility band.",
        "boll_lb": "Bollinger Lower Band: lower volatility band.",
        "atr": "ATR: average true range volatility measure.",
        "vwma": "VWMA: volume-weighted moving average.",
        "mfi": "MFI: money flow momentum indicator using price and volume.",
    }
    if indicator not in descriptions:
        raise ValueError(f"Indicator {indicator} is not supported.")

    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    report_start = curr_dt - relativedelta(days=look_back_days)
    fetch_start = curr_dt - relativedelta(days=max(look_back_days + 320, 420))
    try:
        data = _fetch_daily(symbol, fetch_start.strftime("%Y-%m-%d"), curr_date)
        stock_df = data[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        df = wrap(stock_df)
        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        df[indicator]
    except Exception as exc:
        raise DataVendorError(f"efinance indicator data unavailable for {symbol}: {exc}") from exc

    lines = []
    current = curr_dt
    values = dict(zip(df["Date"], df[indicator]))
    while current >= report_start:
        key = current.strftime("%Y-%m-%d")
        value = values.get(key)
        rendered = "N/A: not a trading day or insufficient history" if value is None or pd.isna(value) else str(round(float(value), 4))
        lines.append(f"{key}: {rendered}")
        current -= relativedelta(days=1)

    return (
        f"## efinance {indicator} values for {symbol.upper()} from {report_start.strftime('%Y-%m-%d')} to {curr_date}\n\n"
        + "\n".join(lines)
        + "\n\n"
        + descriptions[indicator]
    )


def get_fundamentals(
    ticker: Annotated[str, "A-share ticker"],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
) -> str:
    import efinance as ef

    code = _stock_code(ticker)
    try:
        base = _retry(lambda: ef.stock.get_base_info(code))
        quote = _retry(lambda: ef.stock.get_quote_snapshot(code))
    except Exception as exc:
        raise DataVendorError(f"efinance fundamentals unavailable for {ticker}: {exc}") from exc

    lines = [f"# efinance fundamentals for {ticker.upper()} as of {curr_date}"]
    for label, series in [("Base info", base), ("Quote snapshot", quote)]:
        lines.append(f"\n## {label}")
        if hasattr(series, "items"):
            for key, value in series.items():
                if pd.notna(value):
                    lines.append(f"- {key}: {value}")
    return "\n".join(lines)

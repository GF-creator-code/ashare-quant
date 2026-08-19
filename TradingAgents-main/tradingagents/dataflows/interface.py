from typing import Annotated

# Import from vendor-specific modules
from .y_finance import (
    get_YFin_data_online,
    get_stock_stats_indicators_window,
    get_fundamentals as get_yfinance_fundamentals,
    get_balance_sheet as get_yfinance_balance_sheet,
    get_cashflow as get_yfinance_cashflow,
    get_income_statement as get_yfinance_income_statement,
    get_insider_transactions as get_yfinance_insider_transactions,
)
from .yfinance_news import get_news_yfinance, get_global_news_yfinance
from .alpha_vantage import (
    get_stock as get_alpha_vantage_stock,
    get_indicator as get_alpha_vantage_indicator,
    get_fundamentals as get_alpha_vantage_fundamentals,
    get_balance_sheet as get_alpha_vantage_balance_sheet,
    get_cashflow as get_alpha_vantage_cashflow,
    get_income_statement as get_alpha_vantage_income_statement,
    get_insider_transactions as get_alpha_vantage_insider_transactions,
    get_news as get_alpha_vantage_news,
    get_global_news as get_alpha_vantage_global_news,
)
from .eastmoney import (
    get_stock as get_eastmoney_stock,
    get_indicator as get_eastmoney_indicator,
    get_fundamentals as get_eastmoney_fundamentals,
    get_balance_sheet as get_eastmoney_balance_sheet,
    get_cashflow as get_eastmoney_cashflow,
    get_income_statement as get_eastmoney_income_statement,
    get_insider_transactions as get_eastmoney_insider_transactions,
    get_news as get_eastmoney_news,
    get_global_news as get_eastmoney_global_news,
)
from .efinance_provider import (
    get_stock as get_efinance_stock,
    get_indicator as get_efinance_indicator,
    get_fundamentals as get_efinance_fundamentals,
)
from .sina import (
    get_stock as get_sina_stock,
    get_indicator as get_sina_indicator,
    get_fundamentals as get_sina_fundamentals,
    get_balance_sheet as get_sina_balance_sheet,
    get_cashflow as get_sina_cashflow,
    get_income_statement as get_sina_income_statement,
    get_news as get_sina_news,
    get_global_news as get_sina_global_news,
)
from .akshare_provider import (
    get_stock as get_akshare_stock,
    get_indicator as get_akshare_indicator,
    get_fundamentals as get_akshare_fundamentals,
    get_balance_sheet as get_akshare_balance_sheet,
    get_cashflow as get_akshare_cashflow,
    get_income_statement as get_akshare_income_statement,
    get_news as get_akshare_news,
    get_global_news as get_akshare_global_news,
)
from .sixty_api import (
    get_news as get_sixty_news,
    get_global_news as get_sixty_global_news,
)
from .alpha_vantage_common import AlphaVantageRateLimitError
from .errors import DataVendorError

# Configuration and routing logic
from .config import get_config

# Tools organized by category
TOOLS_CATEGORIES = {
    "core_stock_apis": {
        "description": "OHLCV stock price data",
        "tools": [
            "get_stock_data"
        ]
    },
    "technical_indicators": {
        "description": "Technical analysis indicators",
        "tools": [
            "get_indicators"
        ]
    },
    "fundamental_data": {
        "description": "Company fundamentals",
        "tools": [
            "get_fundamentals",
            "get_balance_sheet",
            "get_cashflow",
            "get_income_statement"
        ]
    },
    "news_data": {
        "description": "News and insider data",
        "tools": [
            "get_news",
            "get_global_news",
            "get_insider_transactions",
        ]
    }
}

VENDOR_LIST = [
    "yfinance",
    "alpha_vantage",
    "eastmoney",
    "efinance",
    "sina",
    "akshare",
    "60s",
    "sixty",
]

# Mapping of methods to their vendor-specific implementations
VENDOR_METHODS = {
    # core_stock_apis
    "get_stock_data": {
        "eastmoney": get_eastmoney_stock,
        "efinance": get_efinance_stock,
        "sina": get_sina_stock,
        "akshare": get_akshare_stock,
        "yfinance": get_YFin_data_online,
        "alpha_vantage": get_alpha_vantage_stock,
    },
    # technical_indicators
    "get_indicators": {
        "eastmoney": get_eastmoney_indicator,
        "efinance": get_efinance_indicator,
        "sina": get_sina_indicator,
        "akshare": get_akshare_indicator,
        "yfinance": get_stock_stats_indicators_window,
        "alpha_vantage": get_alpha_vantage_indicator,
    },
    # fundamental_data
    "get_fundamentals": {
        "eastmoney": get_eastmoney_fundamentals,
        "efinance": get_efinance_fundamentals,
        "sina": get_sina_fundamentals,
        "akshare": get_akshare_fundamentals,
        "yfinance": get_yfinance_fundamentals,
        "alpha_vantage": get_alpha_vantage_fundamentals,
    },
    "get_balance_sheet": {
        "eastmoney": get_eastmoney_balance_sheet,
        "sina": get_sina_balance_sheet,
        "akshare": get_akshare_balance_sheet,
        "yfinance": get_yfinance_balance_sheet,
        "alpha_vantage": get_alpha_vantage_balance_sheet,
    },
    "get_cashflow": {
        "eastmoney": get_eastmoney_cashflow,
        "sina": get_sina_cashflow,
        "akshare": get_akshare_cashflow,
        "yfinance": get_yfinance_cashflow,
        "alpha_vantage": get_alpha_vantage_cashflow,
    },
    "get_income_statement": {
        "eastmoney": get_eastmoney_income_statement,
        "sina": get_sina_income_statement,
        "akshare": get_akshare_income_statement,
        "yfinance": get_yfinance_income_statement,
        "alpha_vantage": get_alpha_vantage_income_statement,
    },
    # news_data
    "get_news": {
        "eastmoney": get_eastmoney_news,
        "sina": get_sina_news,
        "akshare": get_akshare_news,
        "60s": get_sixty_news,
        "sixty": get_sixty_news,
        "yfinance": get_news_yfinance,
        "alpha_vantage": get_alpha_vantage_news,
    },
    "get_global_news": {
        "eastmoney": get_eastmoney_global_news,
        "sina": get_sina_global_news,
        "akshare": get_akshare_global_news,
        "60s": get_sixty_global_news,
        "sixty": get_sixty_global_news,
        "yfinance": get_global_news_yfinance,
        "alpha_vantage": get_alpha_vantage_global_news,
    },
    "get_insider_transactions": {
        "alpha_vantage": get_alpha_vantage_insider_transactions,
        "yfinance": get_yfinance_insider_transactions,
        "eastmoney": get_eastmoney_insider_transactions,
    },
}

def get_category_for_method(method: str) -> str:
    """Get the category that contains the specified method."""
    for category, info in TOOLS_CATEGORIES.items():
        if method in info["tools"]:
            return category
    raise ValueError(f"Method '{method}' not found in any category")

def get_vendor(category: str, method: str = None, config: dict = None) -> str:
    """Get the configured vendor for a data category or specific tool method.

    Tool-level configuration takes precedence over category-level.

    Args:
        category: Data category (e.g. ``"core_stock_apis"``).
        method: Optional tool method name for per-tool override lookup.
        config: Optional config dict. When None, reads from the global config
                (backward-compatible behaviour).
    """
    if config is None:
        config = get_config()

    # Check tool-level configuration first (if method provided)
    if method:
        tool_vendors = config.get("tool_vendors", {})
        if method in tool_vendors:
            return tool_vendors[method]

    # Fall back to category-level configuration
    return config.get("data_vendors", {}).get(category, "default")

def route_to_vendor(method: str, *args, **kwargs):
    """Route method calls to appropriate vendor implementation with fallback support."""
    category = get_category_for_method(method)
    vendor_config = get_vendor(category, method)
    primary_vendors = [v.strip() for v in vendor_config.split(',')]

    if method not in VENDOR_METHODS:
        raise ValueError(f"Method '{method}' not supported")

    # Build fallback chain: primary vendors first, then remaining available vendors
    all_available_vendors = list(VENDOR_METHODS[method].keys())
    fallback_vendors = primary_vendors.copy()
    for vendor in all_available_vendors:
        if vendor not in fallback_vendors:
            fallback_vendors.append(vendor)

    last_error = None
    for vendor in fallback_vendors:
        if vendor not in VENDOR_METHODS[method]:
            continue

        vendor_impl = VENDOR_METHODS[method][vendor]
        impl_func = vendor_impl[0] if isinstance(vendor_impl, list) else vendor_impl

        try:
            return impl_func(*args, **kwargs)
        except (AlphaVantageRateLimitError, DataVendorError) as exc:
            last_error = f"{vendor}: {exc}"
            continue

    detail = f" Last error: {last_error}" if last_error else ""
    raise RuntimeError(f"No available vendor for '{method}'.{detail}")


def download_ohlcv(
    ticker: str,
    start: str,
    end: str,
) -> "pd.DataFrame":
    """Download daily OHLCV data as a raw DataFrame for backtesting / analysis.

    Uses the eastmoney provider with akshare fallback, the same chain that
    backs the agent-facing ``get_stock_data`` tool.  Unlike the tool
    function this returns the raw DataFrame rather than a text summary.

    Args:
        ticker: Stock / index code in eastmoney format (e.g. ``"600519.SH"``,
                ``"000300.SH"``) or plain 6-digit code.
        start: Start date ``"YYYYMMDD"`` or ``"YYYY-MM-DD"``.
        end: End date ``"YYYYMMDD"`` or ``"YYYY-MM-DD"``.

    Returns:
        DataFrame with columns ``[date, open, high, low, close, volume]``.
    """
    import pandas as pd

    start_fmt = start if "-" in start else f"{start[:4]}-{start[4:6]}-{start[6:8]}"
    end_fmt = end if "-" in end else f"{end[:4]}-{end[4:6]}-{end[6:8]}"

    df = None

    # 1) Primary: built-in eastmoney provider
    try:
        from .eastmoney import _fetch_daily
        df = _fetch_daily(ticker, start_fmt, end_fmt)
        if df is not None and not df.empty:
            df = _normalize_ohlcv_df(df)
    except Exception:
        df = None

    # 2) Fallback: akshare
    if df is None or df.empty:
        try:
            import akshare as ak
            code = ticker.split(".")[0].upper()
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start,
                end_date=end,
                adjust="qfq",
            )
            col_map = {
                "日期": "date", "开盘": "open", "收盘": "close",
                "最高": "high", "最低": "low", "成交量": "volume",
            }
            df = df.rename(columns=col_map)
            df = df[["date", "open", "high", "low", "close", "volume"]]
            df["date"] = pd.to_datetime(df["date"])
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            pass

    if df is None or df.empty:
        raise RuntimeError(f"Failed to download OHLCV data for {ticker}")

    return df


def _normalize_ohlcv_df(df: "pd.DataFrame") -> "pd.DataFrame":
    """Convert eastmoney dataframe columns to the canonical schema."""
    col_map = {
        "Date": "date", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
    }
    df = df.rename(columns=col_map)
    keep = ["date", "open", "high", "low", "close", "volume"]
    df = df[[c for c in keep if c in df.columns]]
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

"""Configuration schema: TypedDict definition, defaults, and env-var mappings.

This is the single source of truth for every config key in the framework.
Default values live here alongside their corresponding environment variable
names so there is never ambiguity about which env var controls which key.
"""

from __future__ import annotations

import os
from typing import TypedDict, Optional, Dict, List


# ---------------------------------------------------------------------------
# Env-var → config-key mapping
# ---------------------------------------------------------------------------

_ENV_OVERRIDES: Dict[str, str] = {
    "TRADINGAGENTS_LLM_PROVIDER":         "llm_provider",
    "TRADINGAGENTS_DEEP_THINK_LLM":       "deep_think_llm",
    "TRADINGAGENTS_QUICK_THINK_LLM":      "quick_think_llm",
    "TRADINGAGENTS_LLM_BACKEND_URL":      "backend_url",
    "TRADINGAGENTS_OUTPUT_LANGUAGE":      "output_language",
    "TRADINGAGENTS_MAX_DEBATE_ROUNDS":    "max_debate_rounds",
    "TRADINGAGENTS_MAX_RISK_ROUNDS":      "max_risk_discuss_rounds",
    "TRADINGAGENTS_CHECKPOINT_ENABLED":   "checkpoint_enabled",
    "TRADINGAGENTS_BENCHMARK_TICKER":     "benchmark_ticker",
}

_VENDOR_CATEGORY_ENVS: Dict[str, str] = {
    "TRADINGAGENTS_CORE_STOCK_VENDOR":          "core_stock_apis",
    "TRADINGAGENTS_TECHNICAL_INDICATORS_VENDOR": "technical_indicators",
    "TRADINGAGENTS_FUNDAMENTAL_DATA_VENDOR":     "fundamental_data",
    "TRADINGAGENTS_NEWS_DATA_VENDOR":            "news_data",
}


# ---------------------------------------------------------------------------
# TypedDict definitions
# ---------------------------------------------------------------------------

class VendorConfig(TypedDict, total=False):
    core_stock_apis: str
    technical_indicators: str
    fundamental_data: str
    news_data: str


class Config(TypedDict, total=False):
    """Full configuration shape consumed by the framework."""

    # Paths
    project_dir: str
    results_dir: str
    data_cache_dir: str
    memory_log_path: str
    memory_log_max_entries: Optional[int]

    # LLM
    llm_provider: str
    deep_think_llm: str
    quick_think_llm: str
    backend_url: Optional[str]

    # Provider-specific thinking knobs
    google_thinking_level: Optional[str]
    openai_reasoning_effort: Optional[str]
    anthropic_effort: Optional[str]

    # Checkpoint
    checkpoint_enabled: bool

    # Output
    output_language: str

    # Debate / concurrency
    max_debate_rounds: int
    max_risk_discuss_rounds: int
    max_recur_limit: int
    analyst_concurrency_limit: int

    # News fetching
    news_article_limit: int
    global_news_article_limit: int
    global_news_lookback_days: int
    global_news_queries: List[str]

    # Data vendors
    data_vendors: VendorConfig
    tool_vendors: Dict[str, str]

    # Benchmark
    benchmark_ticker: Optional[str]
    benchmark_map: Dict[str, str]


# ---------------------------------------------------------------------------
# Home directory for logs / cache / memory
# ---------------------------------------------------------------------------

_TRADINGAGENTS_HOME = os.path.join(os.path.expanduser("~"), ".tradingagents")


# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------

def _default_config() -> Config:
    """Return the canonical default configuration dict.

    Callers should pass the return value through :func:`apply_env_overrides`
    to layer environment variables on top.
    """
    return Config(
        project_dir=os.path.abspath(
            os.path.join(os.path.dirname(__file__), os.pardir),
        ),
        results_dir=os.getenv(
            "TRADINGAGENTS_RESULTS_DIR",
            os.path.join(_TRADINGAGENTS_HOME, "logs"),
        ),
        data_cache_dir=os.getenv(
            "TRADINGAGENTS_CACHE_DIR",
            os.path.join(_TRADINGAGENTS_HOME, "cache"),
        ),
        memory_log_path=os.getenv(
            "TRADINGAGENTS_MEMORY_LOG_PATH",
            os.path.join(_TRADINGAGENTS_HOME, "memory", "trading_memory.md"),
        ),
        memory_log_max_entries=None,

        # LLM
        llm_provider="openai",
        deep_think_llm="gpt-5.4",
        quick_think_llm="gpt-5.4-mini",
        backend_url=None,

        # Provider-specific thinking
        google_thinking_level=None,
        openai_reasoning_effort=None,
        anthropic_effort=None,

        # Checkpoint
        checkpoint_enabled=False,

        # Output
        output_language="English",

        # Debate / concurrency
        max_debate_rounds=1,
        max_risk_discuss_rounds=1,
        max_recur_limit=100,
        analyst_concurrency_limit=1,

        # News
        news_article_limit=20,
        global_news_article_limit=10,
        global_news_lookback_days=7,
        global_news_queries=[
            "A股 沪深300 宏观经济",
            "央行 货币政策 利率 汇率",
            "中国 GDP PMI 通胀 社融",
            "房地产 消费 出口 产业政策",
            "地缘风险 大宗商品 能源",
        ],

        # Data vendors
        data_vendors=VendorConfig(
            core_stock_apis="yfinance",
            technical_indicators="yfinance",
            fundamental_data="yfinance",
            news_data="yfinance",
        ),
        tool_vendors={},

        # Benchmark
        benchmark_ticker=None,
        benchmark_map={
            ".NS":  "^NSEI",    # NSE India (Nifty 50)
            ".BO":  "^BSESN",   # BSE India (Sensex)
            ".T":   "^N225",    # Tokyo (Nikkei 225)
            ".HK":  "^HSI",     # Hong Kong (Hang Seng)
            ".L":   "^FTSE",    # London (FTSE 100)
            ".TO":  "^GSPTSE",  # Toronto (TSX Composite)
            ".AX":  "^AXJO",    # Australia (ASX 200)
            ".SH":  "000300.SH", # China A-shares (CSI 300)
            ".SZ":  "000300.SH", # China A-shares (CSI 300)
            ".BJ":  "000300.SH", # Beijing Stock Exchange fallback
            "":     "SPY",       # default for US-listed tickers
        },
    )


# ---------------------------------------------------------------------------
# Helpers exposed to the loader
# ---------------------------------------------------------------------------

def _coerce(value: str, reference):
    """Coerce an env-var string to the type of the existing default value."""
    if isinstance(reference, bool):
        return value.strip().lower() in ("true", "1", "yes", "on")
    if isinstance(reference, int) and not isinstance(reference, bool):
        return int(value)
    if isinstance(reference, float):
        return float(value)
    return value


def get_env_overrides() -> Dict[str, str]:
    """Return the env-var → config-key mapping (read-only)."""
    return dict(_ENV_OVERRIDES)


def get_vendor_category_envs() -> Dict[str, str]:
    """Return the vendor-category env-var → config-key mapping (read-only)."""
    return dict(_VENDOR_CATEGORY_ENVS)

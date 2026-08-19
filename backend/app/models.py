"""
Pydantic 模型 — 请求/响应 Schema
=================================
所有 API 端点共享的数据模型。
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ═══════════════════════════════════════════════════════════════
#  通用
# ═══════════════════════════════════════════════════════════════

# A股代码: 可选 sh/sz/bj 前缀 + 6 位数字（如 600519 / sh600519 / SZ000001）
STOCK_CODE_PATTERN = re.compile(r"^(?:sh|sz|bj)?\d{6}$", re.IGNORECASE)


def validate_stock_code(value: str) -> str:
    """校验并规范化为不带交易所前缀的六位代码。"""
    if not isinstance(value, str):
        raise ValueError("股票代码必须是字符串")
    value = value.strip()
    if not STOCK_CODE_PATTERN.fullmatch(value):
        raise ValueError("股票代码格式无效（应为 6 位数字，可选 sh/sz/bj 前缀）")
    return value[2:] if value[:2].lower() in {"sh", "sz", "bj"} else value


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "quant-trading-ui"


class TaskSubmitResponse(BaseModel):
    message: str = ""
    task_id: str = ""


class TaskStatusResponse(BaseModel):
    task_id: str
    task_type: str
    status: str  # pending | running | done | error | cancelled | timed_out
    progress_pct: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    created_at: str = ""
    updated_at: str = ""


class TaskListResponse(BaseModel):
    tasks: list[TaskStatusResponse]


# ═══════════════════════════════════════════════════════════════
#  Dashboard
# ═══════════════════════════════════════════════════════════════

class DashboardSummary(BaseModel):
    portfolio_total_cash: float = 0.0
    portfolio_net_value: float = 0.0
    portfolio_positions_count: int = 0
    portfolio_drawdown_pct: float = 0.0  # 小数分数（-0.15 = 回撤15%）
    portfolio_circuit_breaker: bool = False
    model_ic: float | None = None
    model_ic_health: str = "unknown"
    model_last_trained: str = ""
    regime: str = "unknown"
    regime_label: str = "未知"
    alerts_critical: int = 0
    alerts_warning: int = 0
    alerts_ok: int = 0
    last_update: str = ""
    # 组合净值历史：无真实历史时为空列表（不伪造数据）
    equity_history: list["EquityPoint"] = []
    equity_source: str = "empty"  # "empty" | "portfolio"


class EquityPoint(BaseModel):
    date: str = ""
    value: float = 0.0


# ═══════════════════════════════════════════════════════════════
#  Screener (P0)
# ═══════════════════════════════════════════════════════════════

class StockItem(BaseModel):
    rank: int
    code: str
    name: str
    score: float
    mom_5d: float | None = None
    rsi_14: float | None = None
    trend_10d: float | None = None
    volr_5d: float | None = None


class ScreenerResponse(BaseModel):
    stocks: list[StockItem]
    elapsed_s: float = 0.0
    source: str = ""  # "cache" | "realtime"
    n_total: int = 0


class ICRecord(BaseModel):
    window: str = ""
    rank_ic: float = 0.0
    top_return: float = 0.0
    bot_return: float = 0.0


class ICMonitorResponse(BaseModel):
    mean_ic: float = 0.0
    std_ic: float = 0.0
    p_positive: float = 0.0
    ci_5: float = 0.0
    ci_95: float = 0.0
    health_status: str = "HEALTHY"
    trend: str = "stable"
    window: int = 60
    n: int = 0


class ModelInfoResponse(BaseModel):
    available: bool = False
    model_path: str = ""
    last_trained: str = ""
    feature_count: int = 0
    n_features_v1: int = 24


# ═══════════════════════════════════════════════════════════════
#  Factor Analysis (P1)
# ═══════════════════════════════════════════════════════════════

class FactorItem(BaseModel):
    key: str
    name: str
    value: float
    interpretation: str = ""
    percentile: float | None = None


class FactorReportResponse(BaseModel):
    code: str
    name: str = ""
    signal_score: float = 0.0
    signal_direction: str = "neutral"  # bullish | bearish | neutral
    signal_summary: str = ""
    price: float = 0.0
    change_5d_pct: float = 0.0
    rsi_14: float = 0.0
    factors: list[FactorItem] = []
    bullish_factors: list[FactorItem] = []
    bearish_factors: list[FactorItem] = []
    neutral_factors: list[FactorItem] = []


class FactorInjectResponse(BaseModel):
    code: str
    context: str = ""


# ═══════════════════════════════════════════════════════════════
#  Risk Manager (P2)
# ═══════════════════════════════════════════════════════════════

class PositionItem(BaseModel):
    code: str
    name: str = ""
    entry_price: float = 0.0
    current_price: float = 0.0
    shares: int = 0
    entry_date: str = ""
    pnl_pct: float = 0.0
    unrealized_pnl: float = 0.0
    market_value: float = 0.0
    pct_of_portfolio: float = 0.0
    hard_stop: float = 0.0
    trailing_stop: float = 0.0
    peak_price: float = 0.0
    atr: float = 0.0
    risk_signals: list[str] = []


class TradeLogItem(BaseModel):
    date: str = ""
    event: str = ""
    code: str = ""
    price: float = 0.0
    shares: int = 0
    cost: float = 0.0
    hard_stop: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0


class PortfolioStatusResponse(BaseModel):
    total_cash: float = 0.0
    total_market_value: float = 0.0
    unrealized_pnl: float = 0.0
    net_value: float = 0.0
    peak_value: float = 0.0
    drawdown_pct: float = 0.0
    circuit_breaker: bool = False
    circuit_breaker_until: str = ""
    positions: list[PositionItem] = []
    trade_log: list[TradeLogItem] = []
    sector_exposure: dict[str, float] = {}


class AddPositionRequest(BaseModel):
    code: str = Field(description="股票代码，6 位数字，可选 sh/sz/bj 前缀")
    name: str = Field(default="", max_length=64)
    entry_price: float = Field(gt=0, description="买入价格，必须为正数")
    shares: int = Field(default=100, ge=1, strict=True, description="成交股数")

    _validate_code = field_validator("code")(validate_stock_code)


class SellPositionRequest(BaseModel):
    price: float = Field(gt=0, description="卖出价格，必须为正数")
    shares: int = Field(ge=1, strict=True, description="实际成交股数")


class SuggestSizeResponse(BaseModel):
    code: str
    entry_price: float = 0.0
    suggested_pct: float = 0.0
    suggested_value: float = 0.0
    suggested_shares: int = 0
    kelly_fraction: float = 0.0
    regime_multiplier: float = 1.0
    score_bonus: float = 1.0
    win_prob_est: float = 0.5
    reasoning: str = ""
    blocked: bool = False
    block_reason: str = ""


class MarketRegimeResponse(BaseModel):
    regime: str = "unknown"
    label: str = "未知"


# ═══════════════════════════════════════════════════════════════
#  Validation (P3)
# ═══════════════════════════════════════════════════════════════

class ValidationWindow(BaseModel):
    window: str = ""
    train_period: str = ""
    test_period: str = ""
    n_train: int = 0
    n_test: int = 0
    rank_ic: float = 0.0
    top_return: float = 0.0
    bot_return: float = 0.0
    spread: float = 0.0
    top_win_rate: float = 0.0


class ValidationResponse(BaseModel):
    windows: list[ValidationWindow] = []
    mean_ic: float = 0.0
    ic_std: float = 0.0
    mean_spread: float = 0.0
    n_windows: int = 0
    bootstrap_mean: float = 0.0
    bootstrap_std: float = 0.0
    bootstrap_ci_5: float = 0.0
    bootstrap_ci_95: float = 0.0
    bootstrap_p_positive: float = 0.0
    regime_bull_ic: float | None = None
    regime_bear_ic: float | None = None
    regime_sideways_ic: float | None = None


# ═══════════════════════════════════════════════════════════════
#  Pipeline (P4)
# ═══════════════════════════════════════════════════════════════

class PipelineCostEstimate(BaseModel):
    per_stock_tokens: int = 0
    per_stock_cost_usd: float = 0.0
    deep_count: int = 0
    quick_count: int = 0
    deep_batch_cost_usd: float = 0.0
    no_batch_cost_usd: float = 0.0
    savings_pct: float = 0.0


# ═══════════════════════════════════════════════════════════════
#  Monitor (P5)
# ═══════════════════════════════════════════════════════════════

class PriceItem(BaseModel):
    code: str
    price: float = 0.0
    change_pct: float = 0.0
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    volume: float = 0.0
    time: str = ""


class AlertItem(BaseModel):
    code: str
    name: str = ""
    price: float = 0.0
    pnl_pct: float = 0.0
    level: str = "ok"  # critical | warning | ok
    messages: list[str] = []


class MonitorAlertsResponse(BaseModel):
    alerts: list[AlertItem] = []
    critical: int = 0
    warning: int = 0
    ok: int = 0
    total_mv: float = 0.0
    total_pnl: float = 0.0


class PriceResponse(BaseModel):
    prices: dict[str, Any] = {}


# ═══════════════════════════════════════════════════════════════
#  TradingAgents (LLM 多智能体)
# ═══════════════════════════════════════════════════════════════

class AnalyzeRequest(BaseModel):
    code: str = Field(description="股票代码，6 位数字，可选 sh/sz/bj 前缀")
    name: str = Field(default="", max_length=64)
    analysis_type: Literal["full", "quick", "fundamental", "technical"] = "full"
    trade_date: str | None = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="分析交易日（YYYY-MM-DD），缺省为当前日期",
    )

    _validate_code = field_validator("code")(validate_stock_code)


class AnalyzeSubmitResponse(BaseModel):
    message: str = ""
    task_id: str = ""


class AgentResultResponse(BaseModel):
    status: str = ""  # pending | running | done | error | cancelled | timed_out
    task_id: str = ""
    result: Any = None
    error: str | None = None
    progress_pct: float = 0.0
    message: str = ""


# ═══════════════════════════════════════════════════════════════
#  Pipeline (P4)
# ═══════════════════════════════════════════════════════════════

class PipelineRunResponse(BaseModel):
    message: str = ""
    task_id: str = ""


class CacheClearResponse(BaseModel):
    cleared: bool = False
    error: str | None = None


# ═══════════════════════════════════════════════════════════════
#  Decision Journal (P6)
# ═══════════════════════════════════════════════════════════════

class DecisionItem(BaseModel):
    id: str = ""
    code: str = ""
    name: str = ""
    date: str = ""
    price_at_analysis: float = 0.0
    signal: str = ""  # BUY | HOLD | SELL
    confidence: int = 0
    target_price: float = 0.0
    time_horizon_days: int = 0
    verdict: str = ""
    bull_case: str = ""
    bear_case: str = ""
    key_risks: list[str] = []
    action_taken: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    exit_date: str = ""
    pnl_pct: float = 0.0
    was_correct: bool | None = None
    review_date: str = ""
    review_notes: str = ""


class DecisionListResponse(BaseModel):
    decisions: list[DecisionItem] = []
    total: int = 0
    reviewed: int = 0
    pending: int = 0


class JournalStatsResponse(BaseModel):
    total_decisions: int = 0
    reviewed: int = 0
    pending: int = 0
    overall_accuracy: float = 0.0
    by_signal: dict[str, float] = {}
    high_confidence_accuracy: float = 0.0
    low_confidence_accuracy: float = 0.0


class InjectPromptResponse(BaseModel):
    code: str
    prompt: str = ""


# ═══════════════════════════════════════════════════════════════
#  Data Management
# ═══════════════════════════════════════════════════════════════

class DataCacheStats(BaseModel):
    stock_count: int = 0
    date_range_start: str = ""
    date_range_end: str = ""
    last_build: str = ""
    last_update: str = ""
    row_count: int = 0
    file_size_mb: float = 0.0

"""Structured service-layer dataclasses.

Every service in :mod:`quant.services` returns one of these objects (or a list
of them).  Dataclasses never render terminal formatting and never parse stdout
or Markdown — they are plain structured values that CLI and API layers format.

The ``to_dict`` methods produce JSON-safe mappings used by the backend API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


def _clean_dict(value: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe copy (NaN -> None, sets -> lists)."""
    import math

    result: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, dict):
            result[key] = _clean_dict(item)
        elif isinstance(item, (list, tuple)):
            cleaned = []
            for sub in item:
                if isinstance(sub, dict):
                    cleaned.append(_clean_dict(sub))
                elif isinstance(sub, float) and not math.isfinite(sub):
                    cleaned.append(None)
                else:
                    cleaned.append(sub)
            result[key] = cleaned
        elif isinstance(item, float) and not math.isfinite(item):
            result[key] = None
        elif isinstance(item, set):
            result[key] = list(item)
        else:
            result[key] = item
    return result


# ═══════════════════════════════════════════════════════════════
#  选股 (P0)
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ScreeningResult:
    """One ranked stock from the screening pipeline.

    ``code`` is always the canonical six-digit code taken from the factor
    DataFrame index; ``name`` is always a string (empty when metadata is
    unavailable).
    """

    rank: int
    code: str
    name: str = ""
    score: float = 0.0
    factors: dict[str, float] = field(default_factory=dict)

    # ── 便捷因子访问 ──
    @property
    def mom_5d(self) -> Optional[float]:
        return self.factors.get("mom_5d")

    @property
    def rsi_14(self) -> Optional[float]:
        return self.factors.get("rsi_14")

    @property
    def trend_10d(self) -> Optional[float]:
        return self.factors.get("trend_10d")

    @property
    def volr_5d(self) -> Optional[float]:
        return self.factors.get("volr_5d")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "rank": self.rank,
            "code": self.code,
            "name": self.name,
            "score": self.score,
            "mom_5d": self.mom_5d,
            "rsi_14": self.rsi_14,
            "trend_10d": self.trend_10d,
            "volr_5d": self.volr_5d,
        }
        payload["factors"] = _clean_dict(self.factors)
        return payload


# ═══════════════════════════════════════════════════════════════
#  因子分析 (P1)
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class FactorValue:
    """One interpreted factor value."""

    key: str
    name: str = ""
    value: float = 0.0
    interpretation: str = ""
    percentile: Optional[float] = None
    sentiment: str = ""  # "bullish" | "bearish" | "neutral"

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(asdict(self))


@dataclass(frozen=True)
class FactorReport:
    """Structured single-stock factor analysis report."""

    code: str
    name: str = ""
    price: float = 0.0
    data_date: str = ""
    data_rows: int = 0
    signal_score: float = 0.0
    signal_direction: str = "neutral"  # bullish | bearish | neutral
    signal_summary: str = ""
    factors: list[FactorValue] = field(default_factory=list)
    bullish_factors: list[FactorValue] = field(default_factory=list)
    bearish_factors: list[FactorValue] = field(default_factory=list)
    neutral_factors: list[FactorValue] = field(default_factory=list)
    change_5d_pct: Optional[float] = None
    rsi_14: Optional[float] = None
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "price": self.price,
            "data_date": self.data_date,
            "data_rows": self.data_rows,
            "signal_score": self.signal_score,
            "signal_direction": self.signal_direction,
            "signal_summary": self.signal_summary,
            "change_5d_pct": self.change_5d_pct,
            "rsi_14": self.rsi_14,
            "updated_at": self.updated_at,
            "factors": [f.to_dict() for f in self.factors],
            "bullish_factors": [f.to_dict() for f in self.bullish_factors],
            "bearish_factors": [f.to_dict() for f in self.bearish_factors],
            "neutral_factors": [f.to_dict() for f in self.neutral_factors],
        }


# ═══════════════════════════════════════════════════════════════
#  决策记录 (P6 / P7)
# ═══════════════════════════════════════════════════════════════

@dataclass
class DecisionRecord:
    """One structured daily decision, persisted to the journal.

    Built once during the analysis phase and shared with the execution phase
    so that the same prices, zones and factor snapshot drive both stages.
    """

    code: str
    date: str
    signal: str = "HOLD"
    confidence: int = 5
    current_price: float = 0.0
    buy_zone_low: float = 0.0
    buy_zone_high: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    take_profit_1: float = 0.0
    take_profit_2: float = 0.0
    buy_point: float = 0.0
    rebound_trigger: float = 0.0
    model_version: str = ""
    factor_snapshot: dict[str, float] = field(default_factory=dict)
    data_as_of: str = ""
    # ── 扩展字段 (journal 兼容) ──
    id: str = ""
    name: str = ""
    trend: str = ""
    strategy: str = ""
    rationale: str = ""
    verdict: str = ""
    ta_decision: str = ""
    time_horizon_days: int = 0
    target_price: float = 0.0
    bull_case: str = ""
    bear_case: str = ""
    key_risks: list[str] = field(default_factory=list)
    quant_factors_used: list[str] = field(default_factory=list)
    action_taken: str = ""
    entry_price: float = 0.0
    shares: int = 0
    exit_price: float = 0.0
    exit_date: str = ""
    pnl_pct: float = 0.0
    was_correct: Optional[bool] = None
    review_date: str = ""
    review_notes: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    created_at: str = ""
    # ── 旧 schema 兼容字段 ──
    price_at_analysis: float = 0.0
    analysts_used: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Normalize core fields so consumers never see garbage types.
        self.code = str(self.code).strip()
        self.date = str(self.date or "")
        self.signal = str(self.signal or "HOLD").upper()
        if self.signal not in ("BUY", "HOLD", "SELL"):
            self.signal = "HOLD"
        try:
            self.confidence = int(self.confidence)
        except (TypeError, ValueError):
            self.confidence = 5
        self.confidence = max(1, min(10, self.confidence))
        if not self.price_at_analysis and self.current_price > 0:
            self.price_at_analysis = self.current_price

    def has_valid_price(self) -> bool:
        """True when the decision carries at least one usable positive price."""
        return any(
            isinstance(value, (int, float)) and value > 0
            for value in (self.buy_point, self.current_price)
        )

    def suggested_entry_price(self) -> float:
        """Best entry price: buy point, else current price, else 0."""
        for candidate in (self.buy_point, self.current_price):
            try:
                value = float(candidate)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(asdict(self))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DecisionRecord":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in dict(payload).items() if key in allowed})


# ═══════════════════════════════════════════════════════════════
#  投资组合快照 (P2)
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class PositionView:
    """Read-only view of one held position."""

    code: str
    name: str = ""
    entry_price: float = 0.0
    current_price: float = 0.0
    shares: int = 0
    market_value: float = 0.0
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    hard_stop: float = 0.0
    trailing_stop: float = 0.0
    peak_price: float = 0.0
    atr: float = 0.0
    risk_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(asdict(self))


@dataclass(frozen=True)
class PortfolioSnapshot:
    """Full portfolio + risk state snapshot."""

    total_cash: float = 0.0
    total_market_value: float = 0.0
    unrealized_pnl: float = 0.0
    net_value: float = 0.0
    peak_value: float = 0.0
    drawdown_pct: float = 0.0
    circuit_breaker: bool = False
    circuit_breaker_until: str = ""
    positions: list[PositionView] = field(default_factory=list)
    trade_log: list[dict[str, Any]] = field(default_factory=list)
    sector_exposure: dict[str, float] = field(default_factory=dict)
    last_update: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cash": self.total_cash,
            "total_market_value": self.total_market_value,
            "unrealized_pnl": self.unrealized_pnl,
            "net_value": self.net_value,
            "peak_value": self.peak_value,
            "drawdown_pct": self.drawdown_pct,
            "circuit_breaker": self.circuit_breaker,
            "circuit_breaker_until": self.circuit_breaker_until,
            "positions": [position.to_dict() for position in self.positions],
            "trade_log": _clean_dict({"items": self.trade_log})["items"],
            "sector_exposure": self.sector_exposure,
            "last_update": self.last_update,
        }


# ═══════════════════════════════════════════════════════════════
#  前向验证 (P3)
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ValidationWindow:
    """One forward-window validation result."""

    window: int = 0
    train_period: str = ""
    test_period: str = ""
    n_train: int = 0
    n_test: int = 0
    rank_ic: float = 0.0
    top_return: float = 0.0
    bot_return: float = 0.0
    spread: float = 0.0
    top_win_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(asdict(self))


@dataclass(frozen=True)
class ValidationSummary:
    """Aggregated forward-validation summary."""

    windows: list[ValidationWindow] = field(default_factory=list)
    mean_ic: float = 0.0
    ic_std: float = 0.0
    mean_spread: float = 0.0
    n_windows: int = 0
    bootstrap_mean: float = 0.0
    bootstrap_std: float = 0.0
    bootstrap_ci_5: float = 0.0
    bootstrap_ci_95: float = 0.0
    bootstrap_p_positive: float = 0.0
    regime_bull_ic: Optional[float] = None
    regime_bear_ic: Optional[float] = None
    regime_sideways_ic: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "windows": [window.to_dict() for window in self.windows],
            "mean_ic": self.mean_ic,
            "ic_std": self.ic_std,
            "mean_spread": self.mean_spread,
            "n_windows": self.n_windows,
            "bootstrap_mean": self.bootstrap_mean,
            "bootstrap_std": self.bootstrap_std,
            "bootstrap_ci_5": self.bootstrap_ci_5,
            "bootstrap_ci_95": self.bootstrap_ci_95,
            "bootstrap_p_positive": self.bootstrap_p_positive,
            "regime_bull_ic": self.regime_bull_ic,
            "regime_bear_ic": self.regime_bear_ic,
            "regime_sideways_ic": self.regime_sideways_ic,
            "error": self.error,
        }


# ═══════════════════════════════════════════════════════════════
#  回测 (quant.risk.backtest)
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BacktestSummary:
    """Summary of one backtest run."""

    start: str = ""
    end: str = ""
    initial_capital: float = 0.0
    total_return: float = 0.0
    annual_return: float = 0.0
    final_equity: float = 0.0
    sharpe_ratio: Optional[float] = None
    max_drawdown: float = 0.0
    max_drawdown_date: str = ""
    total_fills: int = 0
    total_roundtrips: int = 0
    win_rate: float = 0.0
    profit_factor: Optional[float] = None
    total_transaction_costs: float = 0.0
    rejected_orders: int = 0
    benchmark_return: Optional[float] = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "start": self.start,
            "end": self.end,
            "initial_capital": self.initial_capital,
            "total_return": self.total_return,
            "annual_return": self.annual_return,
            "final_equity": self.final_equity,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_date": self.max_drawdown_date,
            "total_fills": self.total_fills,
            "total_roundtrips": self.total_roundtrips,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "total_transaction_costs": self.total_transaction_costs,
            "rejected_orders": self.rejected_orders,
            "benchmark_return": self.benchmark_return,
        }
        payload["metrics"] = _clean_dict(self.metrics)
        return payload


# ═══════════════════════════════════════════════════════════════
#  决策日志统计 (P6)
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class JournalStats:
    """Aggregate accuracy statistics over journal decisions."""

    total_decisions: int = 0
    reviewed: int = 0
    pending: int = 0
    overall_accuracy: float = 0.0
    by_signal: dict[str, dict[str, Any]] = field(default_factory=dict)
    high_confidence_accuracy: Optional[float] = None
    low_confidence_accuracy: Optional[float] = None
    calibration_corr: float = 0.0
    last_updated: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_decisions": self.total_decisions,
            "reviewed": self.reviewed,
            "pending": self.pending,
            "overall_accuracy": self.overall_accuracy,
            "by_signal": _clean_dict(self.by_signal),
            "high_confidence_accuracy": self.high_confidence_accuracy,
            "low_confidence_accuracy": self.low_confidence_accuracy,
            "calibration_corr": self.calibration_corr,
            "last_updated": self.last_updated,
        }


# ═══════════════════════════════════════════════════════════════
#  训练 (ModelTrainer 面板路径)
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class TrainingSummary:
    """Outcome of a ModelTrainer run."""

    version: str = ""
    best_params: dict[str, Any] = field(default_factory=dict)
    cv_mean_ic: float = 0.0
    cv_std_ic: float = 0.0
    n_rows: int = 0
    n_features: int = 0
    artifact_path: str = ""
    promoted_path: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(asdict(self))

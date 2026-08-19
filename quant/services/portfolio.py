"""Portfolio & risk service (P2) — structured snapshots and suggestions.

Reuses :class:`p2_risk_manager.RiskManager` and :class:`PositionSizer`
in-process; returns :class:`~quant.services.models.PortfolioSnapshot` and
sizing dicts.  No stdout parsing, no subprocesses.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from quant.core.config import get_config
from quant.core.logging import get_logger

from .models import PortfolioSnapshot, PositionView

logger = get_logger(__name__)
cfg = get_config()


class PortfolioServiceError(RuntimeError):
    """Portfolio/risk operation failed."""


class PortfolioService:
    """Portfolio snapshots and Kelly position sizing."""

    def __init__(
        self,
        *,
        state_path: Optional[str] = None,
        risk_manager: Any = None,
    ) -> None:
        self._state_path = state_path
        self._rm = risk_manager

    def _get_rm(self) -> Any:
        # Explicitly injected managers are stable test/application fixtures.
        # Production managers must be reloaded for every operation so API
        # writes performed by another request/process are immediately visible.
        if self._rm is not None:
            return self._rm
        try:
            from p2_risk_manager import RiskManager
        except ImportError as exc:  # pragma: no cover
            raise PortfolioServiceError(f"p2_risk_manager 不可用: {exc}") from exc
        try:
            return RiskManager(state_path=self._state_path)
        except Exception as exc:
            raise PortfolioServiceError(f"风控状态加载失败: {exc}") from exc

    # ── 快照 ──

    def snapshot(self) -> PortfolioSnapshot:
        """Read-only portfolio snapshot (no network access)."""
        rm = self._get_rm()
        state = rm.state
        positions: list[PositionView] = []
        total_mv = 0.0
        total_pnl = 0.0
        for code, pos in state.positions.items():
            market_value = float(pos.market_value or 0.0)
            pnl = float(
                (pos.current_price - pos.entry_price) * pos.shares
            )
            total_mv += market_value
            total_pnl += pnl
            positions.append(
                PositionView(
                    code=str(code),
                    name=str(getattr(pos, "name", "") or ""),
                    entry_price=float(pos.entry_price or 0.0),
                    current_price=float(pos.current_price or 0.0),
                    shares=int(pos.shares or 0),
                    market_value=round(market_value, 2),
                    unrealized_pnl=round(pnl, 2),
                    unrealized_pnl_pct=round(float(pos.unrealized_pnl_pct or 0.0), 4),
                    hard_stop=float(pos.hard_stop or 0.0),
                    trailing_stop=float(pos.trailing_stop or 0.0),
                    peak_price=float(pos.peak_price or 0.0),
                    atr=float(pos.atr or 0.0),
                    risk_signals=list(pos.risk_signals or []),
                )
            )

        sector_exposure = {}
        try:
            sector_exposure = dict(rm._sector_exposure())
        except Exception:
            sector_exposure = {}

        net_value = float(getattr(state, "net_value", 0.0) or 0.0)
        peak_value = float(getattr(state, "peak_value", 0.0) or net_value)
        return PortfolioSnapshot(
            total_cash=float(state.total_cash or 0.0),
            total_market_value=round(total_mv, 2),
            unrealized_pnl=round(total_pnl, 2),
            net_value=round(net_value, 2),
            peak_value=round(peak_value, 2),
            drawdown_pct=round(float(state.drawdown_pct or 0.0), 4),
            circuit_breaker=bool(state.circuit_breaker),
            circuit_breaker_until=str(state.circuit_breaker_until or ""),
            positions=positions,
            trade_log=list(getattr(state, "trade_log", []) or []),
            sector_exposure={
                key: round(float(value), 2) for key, value in sector_exposure.items()
            },
            last_update=str(getattr(state, "last_update", "") or ""),
        )

    def update_prices(self) -> PortfolioSnapshot:
        """Refresh market prices for held positions (network) and re-snapshot."""
        rm = self._get_rm()
        try:
            rm.update_all()
        except Exception as exc:
            raise PortfolioServiceError(f"行情更新失败: {exc}") from exc
        return self.snapshot()

    # ── 仓位建议 ──

    def suggest_size(
        self,
        code: str,
        entry_price: float,
        model_score_percentile: float = 50.0,
        market_regime: str = "sideways",
    ) -> dict[str, Any]:
        """Kelly position-size suggestion for one stock.

        Zero/negative/NaN prices are rejected before reaching the sizer.
        """
        try:
            price = float(entry_price)
        except (TypeError, ValueError):
            price = 0.0
        if not math.isfinite(price) or price <= 0:
            return {
                "code": str(code),
                "entry_price": 0.0,
                "suggested_pct": 0.0,
                "suggested_value": 0.0,
                "suggested_shares": 0,
                "kelly_fraction": 0.0,
                "regime_multiplier": 1.0,
                "score_bonus": 1.0,
                "win_prob_est": 0.0,
                "reasoning": "价格必须为正数",
                "blocked": True,
                "block_reason": "价格必须为正数",
            }

        rm = self._get_rm()
        try:
            from p2_risk_manager import PositionSizer, detect_regime_from_cache
        except ImportError as exc:  # pragma: no cover
            raise PortfolioServiceError(f"p2_risk_manager 不可用: {exc}") from exc

        if market_regime == "auto" or market_regime not in ("bull", "bear", "sideways"):
            try:
                market_regime = detect_regime_from_cache(str(code))
            except Exception:
                market_regime = "sideways"

        sizer = PositionSizer(
            total_cash=rm.state.total_cash,
            positions=rm.state.positions,
        )
        try:
            result = sizer.suggest_size(
                code=str(code),
                entry_price=price,
                model_score_percentile=float(model_score_percentile),
                market_regime=market_regime,
            )
        except Exception as exc:
            raise PortfolioServiceError(f"仓位建议计算失败: {exc}") from exc
        result["market_regime"] = market_regime
        return result

    def detect_regime(self, code: str = "") -> dict[str, Any]:
        """Detect market regime from cached data (offline)."""
        try:
            from p2_risk_manager import detect_regime_from_cache
        except ImportError as exc:  # pragma: no cover
            raise PortfolioServiceError(f"p2_risk_manager 不可用: {exc}") from exc
        try:
            regime = detect_regime_from_cache(code or "000300")
        except Exception:
            regime = "sideways"
        labels = {"bull": "牛市", "bear": "熊市", "sideways": "震荡"}
        return {"regime": regime, "label": labels.get(regime, "未知")}

"""Validation service (P3) — structured forward-validation summaries.

Reads the canonical ``p3_validation_results.json`` and returns
:class:`~quant.services.models.ValidationSummary`.  Regime splits are stored
as ``{regime: {"mean_ic": ..., "n": ...}}`` and are flattened to floats here
(never rounded directly — dicts cannot be rounded).
"""

from __future__ import annotations

import math
from typing import Any, Optional

from quant.core.config import get_config
from quant.core.logging import get_logger

from .models import ValidationSummary, ValidationWindow
from .persist import read_json

logger = get_logger(__name__)
cfg = get_config()


class ValidationServiceError(RuntimeError):
    """Validation pipeline failed."""


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _regime_ic(regime_split: Any, key: str) -> Optional[float]:
    """Extract the IC for one regime from the canonical split payload."""
    if not isinstance(regime_split, dict):
        return None
    entry = regime_split.get(key)
    if entry is None and key == "bull":
        entry = regime_split.get("牛市")
    elif entry is None and key == "bear":
        entry = regime_split.get("熊市")
    elif entry is None and key == "sideways":
        entry = regime_split.get("震荡")
    if isinstance(entry, dict):
        entry = entry.get("mean_ic", entry.get("mean", None))
    return _finite(entry, 0.0) if entry is not None else None


class ValidationService:
    """Read (and optionally run) P3 forward validation."""

    def __init__(
        self,
        *,
        results_path: Optional[str] = None,
    ) -> None:
        self._results_path = results_path

    @property
    def results_path(self) -> str:
        if self._results_path is not None:
            return self._results_path
        return str(cfg.p3_validation_path)

    def summary(self) -> ValidationSummary:
        """Parse ``p3_validation_results.json`` into a typed summary."""
        if not __import__("os").path.exists(self.results_path):
            return ValidationSummary(error="验证结果不存在")

        data = read_json(self.results_path, default=None)
        if not isinstance(data, dict):
            return ValidationSummary(error="验证结果格式无效")

        raw_windows = data.get("windows", data.get("results", []))
        windows: list[ValidationWindow] = []
        if isinstance(raw_windows, list):
            for raw in raw_windows:
                if not isinstance(raw, dict):
                    continue
                windows.append(
                    ValidationWindow(
                        window=_finite(raw.get("window", raw.get("window_idx", 0)), 0),
                        train_period=str(raw.get("train_period", "")),
                        test_period=str(raw.get("test_period", "")),
                        n_train=int(_finite(raw.get("n_train", 0))),
                        n_test=int(_finite(raw.get("n_test", 0))),
                        rank_ic=_finite(raw.get("rank_ic", raw.get("ic", 0))),
                        top_return=_finite(raw.get("top_return", 0)),
                        bot_return=_finite(raw.get("bot_return", 0)),
                        spread=_finite(raw.get("spread", 0)),
                        top_win_rate=_finite(raw.get("top_win_rate", 0)),
                    )
                )

        ic_values = [window.rank_ic for window in windows]
        mean_ic = float(np_mean(ic_values)) if ic_values else 0.0
        ic_std = _std(ic_values) if ic_values else 0.0
        mean_spread = (
            sum(window.spread for window in windows) / len(windows) if windows else 0.0
        )

        bootstrap = data.get("bootstrap", {})
        if not isinstance(bootstrap, dict):
            bootstrap = {}
        regime_split = data.get("regime_split", {})
        return ValidationSummary(
            windows=windows,
            mean_ic=round(mean_ic, 4),
            ic_std=round(ic_std, 4),
            mean_spread=round(mean_spread, 2),
            n_windows=len(windows),
            bootstrap_mean=_finite(bootstrap.get("mean", 0)),
            bootstrap_std=_finite(bootstrap.get("std", 0)),
            bootstrap_ci_5=_finite(bootstrap.get("ci_5", 0)),
            bootstrap_ci_95=_finite(bootstrap.get("ci_95", 0)),
            bootstrap_p_positive=_finite(bootstrap.get("p_positive", 0)),
            regime_bull_ic=_regime_ic(regime_split, "bull"),
            regime_bear_ic=_regime_ic(regime_split, "bear"),
            regime_sideways_ic=_regime_ic(regime_split, "sideways"),
        )

    def run(
        self,
        windows: int = 12,
        horizon: int = 20,
    ) -> ValidationSummary:
        """Run P3 forward validation (requires qlib data; network/disk heavy)."""
        try:
            import p3_forward_validator as p3
        except ImportError as exc:  # pragma: no cover
            raise ValidationServiceError(f"p3_forward_validator 不可用: {exc}") from exc
        result = p3.run_forward_validation(n_windows=windows, horizon=horizon)
        if result is None:
            raise ValidationServiceError("前向验证未产生结果 (qlib 数据缺失?)")
        return self.summary()


def np_mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return variance ** 0.5

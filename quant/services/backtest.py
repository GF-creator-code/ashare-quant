"""Backtest service — structured summary of a canonical engine run.

Runs :class:`quant.risk.backtest.BacktestEngine` in-process over cached
K-lines with a model-score strategy and returns
:class:`~quant.services.models.BacktestSummary`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from quant.core.config import get_config
from quant.core.logging import get_logger

from .models import BacktestSummary

logger = get_logger(__name__)
cfg = get_config()


class BacktestServiceError(RuntimeError):
    """Backtest failed."""


class BacktestService:
    """Run a Top-N model-score backtest over the local cache.

    分数按调仓日逐日 out-of-time 计算: 每个调仓日 t 只使用 ``<= t``
    的行情计算因子, 不存在用未来数据给过去调仓打分的静态前视。
    """

    def __init__(
        self,
        *,
        klines_provider=None,
        score_provider=None,
        model_loader=None,
        initial_capital: float = 100_000.0,
    ) -> None:
        self._klines_provider = klines_provider
        self._score_provider = score_provider
        self._model_loader = model_loader
        self.initial_capital = float(initial_capital)

    def _load_klines(self) -> dict[str, pd.DataFrame]:
        if self._klines_provider is not None:
            klines = self._klines_provider()
            if not klines:
                raise BacktestServiceError("无K线数据")
            return klines
        try:
            from data_engine import load_cached_data

            klines = load_cached_data(min_days=60)
        except FileNotFoundError as exc:
            raise BacktestServiceError(str(exc)) from exc
        if not klines:
            raise BacktestServiceError("缓存为空")
        return klines

    def _compute_scores(self, klines: dict[str, pd.DataFrame]) -> dict[str, float]:
        """One score per code from the trained model (offline, no stdout)."""
        if self._score_provider is not None:
            return dict(self._score_provider(klines))
        try:
            from quant.services.screening import ScreenService

            # 复用已加载的 K 线, 避免二次读取整个 parquet (检查点 C 性能修复)
            service = ScreenService(
                klines_provider=lambda _min_days: klines,
                names_provider=lambda: self._load_names(),
            )
            results = service.screen(top_n=len(klines))
        except Exception as exc:
            raise BacktestServiceError(f"模型评分失败: {exc}") from exc
        return {result.code: result.score for result in results}

    def _load_model(self) -> Any:
        """Load ``(model, imputer, feature_columns, kind)`` for scoring."""
        if self._model_loader is not None:
            return self._model_loader()
        from quant.services.screening import ScreenService

        return ScreenService()._load_model()

    def _scores_by_date(
        self,
        klines: dict[str, pd.DataFrame],
        dates_in_range: list[str],
        rebalance_freq: int,
    ) -> dict[str, dict[str, float]]:
        """逐调仓日 out-of-time 分数: ``{date: {code: score}}``.

        - 注入的 ``score_provider`` 返回逐日 dict 时直接使用 (walk-forward
          验证脚本); 返回旧的扁平 ``{code: score}`` 时按静态兼容包装。
        - 默认路径: 对每个调仓日 t, 用 ``<= t`` 的行情截断计算因子并预测,
          与 ModelScoreStrategy 的 bar 计数对齐
          (第 freq, 2*freq, ... 个 bar 调仓)。
        """
        if self._score_provider is not None:
            provided = self._score_provider(klines)
            if provided and all(isinstance(value, Mapping) for value in provided.values()):
                return {str(day): dict(values) for day, values in provided.items()}
            flat = {str(code): float(score) for code, score in (provided or {}).items()}
            return {date: dict(flat) for date in dates_in_range}

        model, imputer, feature_cols, _kind = self._load_model()
        freq = max(1, int(rebalance_freq))
        rebalance_dates = dates_in_range[freq - 1::freq]

        from common_features import compute_features

        result: dict[str, dict[str, float]] = {}
        for date in rebalance_dates:
            cutoff = pd.Timestamp(date)
            truncated = {
                code: frame[frame["date"] <= cutoff]
                for code, frame in klines.items()
            }
            features = compute_features(truncated, min_days=60)
            if len(features) == 0:
                continue
            available = [c for c in feature_cols if c in features.columns]
            X = features[available]
            if imputer is not None and not hasattr(imputer, "statistics_"):
                imputer.fit(X)
            X_imp = np.clip(imputer.transform(X), -10, 10) if imputer is not None else X
            scores = model.predict(X_imp)
            result[date] = {
                str(code): float(score) for code, score in zip(X.index, scores)
            }
        return result

    def _load_names(self) -> dict[str, str]:
        """股票名称: 优先缓存元数据, 网络仅作最终回退。"""
        try:
            from data_engine import get_historical_store

            metadata_names = get_historical_store().read_metadata().get("names")
            if isinstance(metadata_names, dict) and metadata_names:
                return {str(k): str(v) for k, v in metadata_names.items()}
        except Exception:
            pass
        try:
            from data_engine import get_csi300_stocks

            _, network_names = get_csi300_stocks()
            return {str(k): str(v) for k, v in network_names.items()}
        except Exception:
            return {}

    def run(
        self,
        start: str | None = None,
        end: str | None = None,
        top_n: int = 10,
        rebalance_freq: int = 5,
        *,
        benchmark_code: str = "000300",
    ) -> BacktestSummary:
        """Run the engine and return a typed summary."""
        klines = self._load_klines()

        # 日期范围默认: 缓存最后 180 个交易日
        all_dates = sorted(
            {
                pd.Timestamp(date).normalize()
                for frame in klines.values()
                for date in frame["date"]
            }
        )
        if not all_dates:
            raise BacktestServiceError("缓存无日期数据")
        if end is None:
            end = all_dates[-1].strftime("%Y-%m-%d")
        if start is None:
            start = all_dates[-min(180, len(all_dates))].strftime("%Y-%m-%d")

        # 逐调仓日 out-of-time 分数 (t 日只用 ≤t 的数据)
        dates_in_range = [
            pd.Timestamp(date).strftime("%Y-%m-%d")
            for date in all_dates
            if pd.Timestamp(start) <= date <= pd.Timestamp(end)
        ]
        scores_by_date = self._scores_by_date(
            klines, dates_in_range, int(rebalance_freq)
        )
        if not scores_by_date:
            raise BacktestServiceError("无可用评分 (调仓日分数为空)")

        # 全市场参与回测: 不基于期末分数预筛宇宙, 避免样本选择偏差
        selected_klines = klines

        from quant.risk.backtest import BacktestEngine, ModelScoreStrategy

        engine = BacktestEngine(
            start=start,
            end=end,
            initial_capital=self.initial_capital,
            slippage=0.001,
            enable_t1=True,
        )
        strategy = ModelScoreStrategy(
            scores_by_date,
            top_n=int(top_n),
            rebalance_freq=int(rebalance_freq),
        )
        try:
            metrics = engine.run(
                strategy,
                selected_klines,
                benchmark_code=benchmark_code,
            )
        except Exception as exc:
            raise BacktestServiceError(f"回测执行失败: {exc}") from exc

        if metrics.get("error"):
            raise BacktestServiceError(str(metrics["error"]))

        return BacktestSummary(
            start=start,
            end=end,
            initial_capital=self.initial_capital,
            total_return=_finite(metrics.get("total_return")),
            annual_return=_finite(metrics.get("annual_return")),
            final_equity=_finite(metrics.get("final_equity")),
            sharpe_ratio=_optional(metrics.get("sharpe_ratio")),
            max_drawdown=_finite(metrics.get("max_drawdown")),
            max_drawdown_date=str(metrics.get("max_drawdown_date", "")),
            total_fills=int(metrics.get("total_fills", metrics.get("total_trades", 0))),
            total_roundtrips=int(metrics.get("total_roundtrips", 0)),
            win_rate=_finite(metrics.get("win_rate")),
            profit_factor=_optional(metrics.get("profit_factor")),
            total_transaction_costs=_finite(metrics.get("total_transaction_costs")),
            rejected_orders=int(metrics.get("rejected_orders", 0)),
            benchmark_return=_optional(metrics.get("benchmark_return")),
            metrics=dict(metrics),
        )


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _optional(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None

"""Screening service (P0) — structured, offline-capable ranking.

Reuses the canonical factor computation (:mod:`common_features` /
:mod:`quant.factors`) and the trained LightGBM artifacts for prediction.
Never prints and never parses terminal output; callers format the returned
:class:`~quant.services.models.ScreeningResult` objects.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Mapping, Optional

import joblib
import numpy as np
import pandas as pd

from quant.core.config import get_config
from quant.core.logging import get_logger

from .models import ScreeningResult

logger = get_logger(__name__)
cfg = get_config()

# 进程内股票名称缓存: 网络名称只拉取一次, 避免每次 screen 触发 akshare 请求
_NAME_CACHE: dict[str, str] = {}


class ScreeningError(RuntimeError):
    """Screening pipeline failed."""


def _is_finite_number(value: Any) -> bool:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(result)


class ScreenService:
    """Rank stocks with the trained model over cached (or live) K-lines.

    Dependencies are injectable so tests can substitute synthetic K-lines,
    a fake model and a static name map without touching the network.
    """

    def __init__(
        self,
        *,
        klines_provider: Optional[Callable[[int], dict[str, pd.DataFrame]]] = None,
        names_provider: Optional[Callable[[], dict[str, str]]] = None,
        model_loader: Optional[Callable[[], Any]] = None,
        min_days: int = 60,
    ) -> None:
        self._klines_provider = klines_provider
        self._names_provider = names_provider
        self._model_loader = model_loader
        self.min_days = min_days

    # ── 依赖注入点 ──

    def _load_klines(self, min_days: int) -> dict[str, pd.DataFrame]:
        if self._klines_provider is not None:
            return self._klines_provider(min_days)
        from data_engine import load_cached_data

        try:
            return load_cached_data(min_days=min_days)
        except FileNotFoundError as exc:
            raise ScreeningError(str(exc)) from exc

    def _load_names(self) -> dict[str, str]:
        if self._names_provider is not None:
            return dict(self._names_provider())
        if _NAME_CACHE:  # 非空缓存直接返回 (空缓存仍需加载, 不能提前短路)
            return dict(_NAME_CACHE)
        names: dict[str, str] = {}
        # 1) metadata names from the canonical store
        try:
            from data_engine import get_historical_store

            metadata_names = get_historical_store().read_metadata().get("names")
            if isinstance(metadata_names, dict):
                names.update(
                    {str(code): str(name) for code, name in metadata_names.items()}
                )
        except Exception:
            pass
        # 2) network names (optional; never fatal offline), 进程内仅拉取一次
        if not names:
            try:
                from data_engine import get_csi300_stocks

                _, network_names = get_csi300_stocks()
                names.update({str(code): str(name) for code, name in network_names.items()})
            except Exception:
                pass
        _NAME_CACHE.update(names)
        return dict(names)

    def _load_model(self) -> Any:
        """Return ``(model, imputer, feature_columns, kind)``."""
        if self._model_loader is not None:
            return self._model_loader()

        from common_features import FEATURE_COLUMNS, N_TECH

        tech_cols = list(FEATURE_COLUMNS[:N_TECH])
        if cfg.ensemble_path.exists():
            try:
                pkg = joblib.load(cfg.ensemble_path)
                # 特征 schema 以 artifact 自带的 feature_columns 为准
                # (晋升时已校验与因子全集一致); 不能过滤到 tech_cols,
                # 否则 47 列模型 (含横截面因子) 会被砍成 42 列而形状不匹配。
                feature_cols = list(pkg.get("feature_columns") or tech_cols)
                if pkg.get("stacker") is not None:
                    return (pkg, pkg["imputer"], feature_cols, "ensemble")
                # 回归: feature_cols 必须在 stacker 分支外计算,
                # 否则 stacker=None (晋升模型) 时 UnboundLocalError
                # 被静默吞掉并错误回退到 P0 旧模型。
                return (pkg["lgbm"], pkg["imputer"], feature_cols, "lgbm")
            except Exception as exc:  # pragma: no cover - corrupt artifact
                logger.warning("ensemble artifact unreadable, falling back to P0: %s", exc)
        if cfg.model_path.exists() and cfg.imputer_path.exists():
            model = joblib.load(cfg.model_path)
            imputer = joblib.load(cfg.imputer_path)
            return (model, imputer, tech_cols, "lgbm")
        raise ScreeningError(
            "模型未训练: 未找到 p0_model.pkl / p0_imputer.pkl，"
            "请先运行: python -m quant.cli.main train"
        )

    # ── 主入口 ──

    def screen(
        self,
        top_n: int = 20,
        mode: str = "cache",
        *,
        live_fetcher: Optional[Callable[[int], dict[str, pd.DataFrame]]] = None,
    ) -> list[ScreeningResult]:
        """Rank stocks and return the top ``top_n`` results.

        ``mode`` is ``"cache"`` (parquet cache, offline) or ``"realtime"``
        (fresh quotes; requires network).
        """
        if top_n <= 0:
            raise ScreeningError("top_n 必须为正整数")

        if mode == "realtime":
            klines = self._fetch_live(live_fetcher)
        else:
            klines = self._load_klines(self.min_days)
        if not klines:
            raise ScreeningError("无可用K线数据 (缓存为空)")

        names = self._load_names()

        # ── 因子计算 (canonical P0 pipeline, 无 stdout) ──
        from common_features import compute_features

        try:
            features = compute_features(klines, min_days=self.min_days)
        except Exception as exc:
            raise ScreeningError(f"因子计算失败: {exc}") from exc
        if len(features) == 0:
            raise ScreeningError("因子计算无有效股票 (数据不足)")

        model, imputer, feature_cols, _kind = self._load_model()
        available = [c for c in feature_cols if c in features.columns]
        if not available:
            raise ScreeningError("模型特征与因子数据不匹配")
        X = features[available]

        try:
            if imputer is not None:
                # 未拟合的 imputer (注入的假模型等) 先拟合
                if not hasattr(imputer, "statistics_") and hasattr(imputer, "fit"):
                    imputer.fit(X)
                X_imp = np.clip(imputer.transform(X), -10, 10)
            else:
                # 晋升模型无 imputer: LightGBM 原生消费含 NaN 特征
                X_imp = X
            scores = model.predict(X_imp)
        except Exception as exc:
            raise ScreeningError(f"模型预测失败: {exc}") from exc

        if len(scores) != len(X):
            raise ScreeningError("模型输出长度与输入不匹配")

        result = X.copy()
        result["score"] = scores
        result = result.sort_values("score", ascending=False)
        result["rank"] = range(1, len(result) + 1)

        top = result.head(top_n)
        ranked: list[ScreeningResult] = []
        for index, row in top.iterrows():
            code = str(index)
            factor_row = {
                str(column): (
                    float(row[column]) if _is_finite_number(row[column]) else None
                )
                for column in row.index
                if column != "score"
            }
            ranked.append(
                ScreeningResult(
                    rank=int(row["rank"]),
                    code=code,
                    name=str(names.get(code, "")),
                    score=float(row["score"]),
                    factors={k: v for k, v in factor_row.items() if v is not None},
                )
            )
        return ranked

    # ── 实时模式 ──

    def _fetch_live(
        self, live_fetcher: Optional[Callable[[int], dict[str, pd.DataFrame]]] = None
    ) -> dict[str, pd.DataFrame]:
        if live_fetcher is not None:
            klines = live_fetcher(self.min_days)
            if klines:
                return klines
            raise ScreeningError("实时数据拉取失败")
        try:
            from p0_realtime_screener import fetch_csi300_realtime
            from data_engine import get_csi300_stocks
        except ImportError as exc:  # pragma: no cover
            raise ScreeningError(f"实时模式依赖缺失: {exc}") from exc

        try:
            codes, _names = get_csi300_stocks()
        except Exception:
            codes = []
        if not codes:
            try:
                klines = self._load_klines(self.min_days)
                codes = list(klines)[:50]
            except Exception:
                codes = ["000001", "600519", "000858", "601398", "000063"]
        klines, _names = _fetch_without_stdout(fetch_csi300_realtime, days=120)
        del codes
        if not klines:
            raise ScreeningError("实时数据拉取失败 (网络不可用?)")
        return klines


def _fetch_without_stdout(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """调用 P 模块的拉取函数并吞掉其 stdout 进度输出。

    服务层保持无终端输出: 复用 P 模块仅用于计算, 其 print 进度不进入
    服务层的输出契约。
    """
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return fn(*args, **kwargs)

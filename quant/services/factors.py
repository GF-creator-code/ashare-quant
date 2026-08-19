"""Factor analysis service (P1) — structured factor reports.

Computes the canonical technical factors with :mod:`common_features` and
returns a :class:`~quant.services.models.FactorReport`.  K-lines are fetched
live when the network is available and fall back to the local parquet cache
so the service remains usable offline.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from quant.core.logging import get_logger

from .models import FactorReport, FactorValue

logger = get_logger(__name__)


class FactorServiceError(RuntimeError):
    """Factor analysis failed."""


def _finite(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _call_with_timeout(fn: Callable[[], Any], timeout: float, default: Any = None) -> Any:
    """Run ``fn`` in a worker thread, returning ``default`` on timeout."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn)
        try:
            return future.result(timeout=timeout)
        except FutureTimeout:
            logger.warning("调用超时 (%.0fs), 使用降级路径", timeout)
            future.cancel()
            return default
        except Exception:
            future.cancel()
            raise


def _without_stdout(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """调用 P 模块函数并吞掉其 stdout 输出 (服务层保持无终端输出)。"""
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return fn(*args, **kwargs)


class FactorService:
    """Single-stock factor analysis with offline cache fallback."""

    def __init__(
        self,
        *,
        klines_provider: Optional[Callable[[str, int], Optional[pd.DataFrame]]] = None,
        names_provider: Optional[Callable[[], dict[str, str]]] = None,
        min_days: int = 60,
    ) -> None:
        self._klines_provider = klines_provider
        self._names_provider = names_provider
        self.min_days = min_days

    def _load_klines(self, code: str, days: int) -> Optional[pd.DataFrame]:
        if self._klines_provider is not None:
            return self._klines_provider(code, days)
        # 1) live fetch via P1 (network, time-boxed)
        try:
            from p1_factor_anchor import fetch_stock_data

            df = _call_with_timeout(
                lambda: fetch_stock_data(code, days=days), timeout=25.0
            )
            if df is not None and len(df) >= self.min_days:
                return df
        except Exception as exc:
            logger.debug("live factor data failed for %s: %s", code, exc)
        # 2) offline fallback: local parquet cache
        try:
            from data_engine import load_cached_data

            klines = load_cached_data(codes=[code], min_days=self.min_days)
            return klines.get(code)
        except Exception as exc:
            logger.debug("cached factor data failed for %s: %s", code, exc)
        return None

    def _load_name(self, code: str) -> str:
        if self._names_provider is not None:
            return str(self._names_provider().get(code, ""))
        try:
            from data_engine import get_historical_store

            names = get_historical_store().read_metadata().get("names")
            if isinstance(names, dict):
                return str(names.get(code, ""))
        except Exception:
            pass
        return ""

    def analyze(
        self,
        code: str,
        name: str = "",
        *,
        no_percentile: bool = True,
    ) -> FactorReport:
        """Build a structured factor report for one stock."""
        code = str(code).strip()
        df = self._load_klines(code, days=150)
        if df is None or len(df) < self.min_days:
            raise FactorServiceError(f"无法获取 {code} 的足够数据 ({self.min_days} 个交易日)")

        from common_features import (
            DISPLAY_KEYS,
            FACTOR_META,
            compute_features,
            compute_signal_strength,
            interpret_factor,
        )

        klines = {code: df}
        try:
            features = compute_features(klines, min_days=self.min_days)
        except Exception as exc:
            raise FactorServiceError(f"因子计算失败: {exc}") from exc
        if len(features) == 0:
            raise FactorServiceError(f"无法计算 {code} 的因子 (数据不足)")

        factors = features.iloc[0].to_dict()
        factors["code"] = code
        signal = compute_signal_strength(factors)

        score = _finite(signal.get("score")) or 0.0
        if score > 0.25:
            direction = "bullish"
        elif score < -0.25:
            direction = "bearish"
        else:
            direction = "neutral"

        price = _finite(df["close"].iloc[-1]) or 0.0
        data_date = str(df["date"].iloc[-1])[:10] if "date" in df.columns else ""
        rows = len(df)
        change_5d = _finite(factors.get("mom_5d"))
        rsi_14 = _finite(factors.get("rsi_14"))

        # 分位数 (网络; 失败/超时时静默降级)
        percentiles: dict[str, float] = {}
        if not no_percentile:
            try:
                from p1_factor_anchor import compute_csi300_percentiles

                raw = _call_with_timeout(
                    lambda: _without_stdout(
                        compute_csi300_percentiles, factors, use_cache=True
                    ),
                    timeout=45.0,
                    default={},
                ) or {}
                percentiles = {
                    key: _finite(pair[1]) or 0.0 for key, pair in raw.items()
                }
            except Exception:
                pass

        value_list: list[FactorValue] = []
        for key in DISPLAY_KEYS:
            meta = FACTOR_META.get(key)
            value = _finite(factors.get(key))
            if meta is None or value is None:
                continue
            value_list.append(
                FactorValue(
                    key=key,
                    name=str(meta[0]),
                    value=value,
                    interpretation=interpret_factor(key, value),
                    percentile=percentiles.get(key),
                    sentiment="neutral",
                )
            )

        bullish_set = {entry[0] for entry in signal["bullish"]}
        bearish_set = {entry[0] for entry in signal["bearish"]}
        value_list = [
            _with_sentiment(item, "bullish") if item.key in bullish_set
            else _with_sentiment(item, "bearish") if item.key in bearish_set
            else item
            for item in value_list
        ]

        bullish = [v for v in value_list if v.sentiment == "bullish"]
        bearish = [v for v in value_list if v.sentiment == "bearish"]
        neutral = [v for v in value_list if v.sentiment == "neutral"]

        return FactorReport(
            code=code,
            name=name or self._load_name(code),
            price=price,
            data_date=data_date,
            data_rows=rows,
            signal_score=score,
            signal_direction=direction,
            signal_summary=str(signal.get("summary", "")),
            factors=value_list,
            bullish_factors=bullish,
            bearish_factors=bearish,
            neutral_factors=neutral,
            change_5d_pct=change_5d,
            rsi_14=rsi_14,
            updated_at=datetime.now().isoformat(timespec="seconds"),
        )


def _with_sentiment(item: FactorValue, sentiment: str) -> FactorValue:
    """Return a copy of ``item`` with an explicit sentiment."""
    return FactorValue(
        key=item.key,
        name=item.name,
        value=item.value,
        interpretation=item.interpretation,
        percentile=item.percentile,
        sentiment=sentiment,
    )

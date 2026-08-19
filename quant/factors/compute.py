"""
Quant Factors Compute — 因子计算与标准化
=========================================
统一因子计算、标准化、异常值处理。

v4.0 改进:
    - 交叉截面 z-score 标准化 (rank-based 备选)
    - MAD 异常值处理 (替代 [-10,10] 硬截断)
    - 行业中性化 (可选)
    - 并行化股票循环

用法:
    from quant.factors.compute import FactorComputer
    computer = FactorComputer()
    features = computer.compute(klines)  # 返回标准化后的 DataFrame
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from quant.core.logging import get_logger
from quant.factors.definitions import ACTIVE_TECHNICAL, FEATURE_COLUMNS

logger = get_logger(__name__)

# ═══════════════════════════════════════════════════════════════
#  单股票因子计算 (纯 OHLCV → V1+V2)
# ═══════════════════════════════════════════════════════════════


class FactorComputationError(RuntimeError):
    """Factor computation failed for a specific stock."""


def _compute_single_stock_unchecked(code: str, df: pd.DataFrame,
                                    min_days: int = 60) -> Optional[dict]:
    """计算单只股票的 V1+V2 技术因子。

    Args:
        code: 股票代码
        df: OHLCV DataFrame (date, open, high, low, close, volume)
        min_days: 最小数据天数要求

    Returns:
        dict with factor values and "code" key, or None if insufficient data
    """
    if df is None or len(df) < min_days:
        return None

    df = df.sort_values("date").reset_index(drop=True)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    n = len(c)
    f = {"code": code}

    # ── V1: 动量 (4) ──
    for w in [5, 10, 20, 60]:
        if n > w:
            f[f"mom_{w}d"] = float(c.iloc[-1] / c.iloc[-(w + 1)] - 1)
        else:
            f[f"mom_{w}d"] = np.nan

    # ── V1: 波动率 (3) ──
    ret = c.pct_change().dropna()
    for w in [5, 10, 20]:
        f[f"vol_{w}d"] = float(ret.iloc[-w:].std()) if len(ret) >= w else np.nan

    # ── V1: 均线偏离 (4) ──
    for w in [5, 10, 20, 60]:
        if n >= w:
            ma = c.iloc[-w:].mean()
            f[f"dma_{w}d"] = float((c.iloc[-1] - ma) / (ma + 1e-10))
        else:
            f[f"dma_{w}d"] = np.nan

    # ── V1: RSI(14) ──
    if n >= 15:
        delta = c.diff()
        gain = delta.clip(lower=0).iloc[-14:].mean()
        loss = (-delta.clip(upper=0)).iloc[-14:].mean()
        rs = gain / (loss + 1e-10)
        f["rsi_14"] = float(100 - 100 / (1 + rs))
    else:
        f["rsi_14"] = np.nan

    # ── V1: ATR(14) normalized ──
    if n >= 15:
        tr = pd.concat([h - l, (h - c.shift()).abs(),
                        (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.iloc[-14:].mean()
        f["atr_n"] = float(atr / (c.iloc[-1] + 1e-10))
    else:
        f["atr_n"] = np.nan

    # ── V1: 量比 (3) ──
    for w in [5, 10, 20]:
        if n >= 2 * w:
            current_mean = v.iloc[-w:].mean()
            previous_mean = v.iloc[-(2 * w):-w].mean()
            f[f"volr_{w}d"] = float(current_mean / (previous_mean + 1e-10))
        else:
            f[f"volr_{w}d"] = np.nan

    # ── V1: 趋势 (trend_10d) ──
    if n >= 10:
        x = np.arange(10)
        y = c.iloc[-10:].values
        slope = np.polyfit(x, y, 1)[0]
        f["trend_10d"] = float(slope / (c.iloc[-1] + 1e-10))
    else:
        f["trend_10d"] = np.nan

    # ── V1: MDD(20) ──
    if n >= 20:
        rolling_max = c.iloc[-20:].cummax()
        drawdown = (c.iloc[-20:] - rolling_max) / (rolling_max + 1e-10)
        f["mdd_20d"] = float(drawdown.min())
    else:
        f["mdd_20d"] = np.nan

    # ── V1: turnover (vs 60-day avg) ──
    if n >= 60:
        avg_vol = v.iloc[-60:].mean()
        f["turnover"] = float(v.iloc[-1] / (avg_vol + 1e-10))
    else:
        f["turnover"] = np.nan if n < 10 else float(v.iloc[-1] / (v.iloc[-n:].mean() + 1e-10))

    # ── V1: 极值收益 (2) ──
    if n >= 5:
        ret5 = ret.iloc[-5:]
        f["max_ret_5d"] = float(ret5.max()) if len(ret5) > 0 else np.nan
        f["min_ret_5d"] = float(ret5.min()) if len(ret5) > 0 else np.nan
    else:
        f["max_ret_5d"] = f["min_ret_5d"] = np.nan

    # ── V2: 价格形态 (3) ──
    if n >= 1:
        avg_range = (h - l).iloc[-10:].mean() if n >= 10 else (h.iloc[-1] - l.iloc[-1])
        body = abs(c.iloc[-1] - o.iloc[-1])
        upper = h.iloc[-1] - max(c.iloc[-1], o.iloc[-1])
        lower = min(c.iloc[-1], o.iloc[-1]) - l.iloc[-1]
        denom = avg_range + 1e-10
        f["body_ratio"] = float(body / denom)
        f["upper_shadow"] = float(upper / denom)
        f["lower_shadow"] = float(lower / denom)
    else:
        f["body_ratio"] = f["upper_shadow"] = f["lower_shadow"] = np.nan

    # ── V2: VWAP偏离 ──
    if n >= 1:
        typical = (h + l + c) / 3
        vwap = (typical * v).sum() / (v.sum() + 1e-10)
        f["vwap_dev"] = float((c.iloc[-1] - vwap) / (vwap + 1e-10))
    else:
        f["vwap_dev"] = np.nan

    # ── V2: MFI(14) ──
    if n >= 15:
        typical = (h + l + c) / 3
        mf = typical * v
        pos_flow = mf.where(typical > typical.shift(), 0).iloc[-14:].sum()
        neg_flow = mf.where(typical < typical.shift(), 0).iloc[-14:].sum()
        mfr = pos_flow / (neg_flow + 1e-10)
        f["mfi_14"] = float(100 - 100 / (1 + mfr))
    else:
        f["mfi_14"] = np.nan

    # ── V2: Force Index ──
    if n >= 2:
        force = (c.diff() * v).iloc[-1]
        f["force_idx"] = float(force / (c.iloc[-1] * v.iloc[-1] + 1e-10))
    else:
        f["force_idx"] = np.nan

    # ── V2: OBV ratio ──
    if n >= 11:
        obv_dir = np.sign(c.diff())
        obv = (obv_dir * v).cumsum()
        f["obv_ratio"] = float((obv.iloc[-1] - obv.iloc[-11]) / (abs(obv.iloc[-11]) + 1e-10))
    else:
        f["obv_ratio"] = np.nan

    # ── V2: 布林带 ──
    if n >= 20:
        ma20 = c.iloc[-20:].mean()
        std20 = c.iloc[-20:].std()
        f["bb_width"] = float(2 * std20 / (ma20 + 1e-10))
        f["bb_pct_b"] = float((c.iloc[-1] - (ma20 - 2*std20)) / (4*std20 + 1e-10))
    else:
        f["bb_width"] = f["bb_pct_b"] = np.nan

    # ── V2: 历史波动率 ──
    if n >= 20:
        f["hist_vol_20"] = float(ret.iloc[-20:].std() * np.sqrt(252))
    else:
        f["hist_vol_20"] = np.nan

    # ── V2: ADX(14) ──
    if n >= 28:
        tr = pd.concat([h - l, (h - c.shift()).abs(),
                        (l - c.shift()).abs()], axis=1).max(axis=1)
        atr14 = tr.iloc[-28:].ewm(span=14, adjust=False).mean()
        up = h - h.shift()
        down = l.shift() - l
        plus_dm = up.where((up > down) & (up > 0), 0)
        minus_dm = down.where((down > up) & (down > 0), 0)
        plus_di = 100 * plus_dm.iloc[-28:].ewm(span=14, adjust=False).mean() / (atr14 + 1e-10)
        minus_di = 100 * minus_dm.iloc[-28:].ewm(span=14, adjust=False).mean() / (atr14 + 1e-10)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        f["adx_14"] = float(dx.iloc[-1])
    else:
        f["adx_14"] = np.nan

    # ── V2: MACD ──
    if n >= 35:
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        dea = dif.ewm(span=9, adjust=False).mean()
        macd_bar = 2 * (dif - dea)
        f["macd_hist"] = float(macd_bar.iloc[-1] / (c.iloc[-1] + 1e-10))
    else:
        f["macd_hist"] = np.nan

    # ── V2: KDJ-K ──
    if n >= 14:
        low9 = l.iloc[-14:].min()
        high9 = h.iloc[-14:].max()
        rsv = (c.iloc[-1] - low9) / (high9 - low9 + 1e-10) * 100
        f["kdj_k"] = float(rsv)
    else:
        f["kdj_k"] = np.nan

    # ── V2: 流动性 ──
    if n >= 20:
        ret_abs = ret.abs().iloc[-20:]
        vol_20 = v.iloc[-20:]
        f["illiq_20d"] = float((ret_abs / (vol_20 + 1e-10)).mean())
        f["turn_std_20"] = float(vol_20.std() / (vol_20.mean() + 1e-10))
        f["vol_skew"] = float(stats.skew(vol_20)) if len(vol_20) > 0 else np.nan
    else:
        f["illiq_20d"] = f["turn_std_20"] = f["vol_skew"] = np.nan

    return f


def compute_single_stock(code: str, df: pd.DataFrame,
                         min_days: int = 60) -> Optional[dict]:
    """Compute active technical factors with stock context on failures."""
    try:
        result = _compute_single_stock_unchecked(code, df, min_days)
    except FactorComputationError:
        raise
    except Exception as exc:
        raise FactorComputationError(
            f"factor computation failed for stock {code}: {exc}"
        ) from exc

    if result is None:
        return None
    missing = [column for column in ACTIVE_TECHNICAL if column not in result]
    extras = set(result) - {"code", *ACTIVE_TECHNICAL}
    if missing or extras:
        raise FactorComputationError(
            f"factor computation schema mismatch for stock {code}: "
            f"missing={missing}, extra={sorted(extras)}"
        )
    return {"code": result["code"], **{column: result[column] for column in ACTIVE_TECHNICAL}}


# ═══════════════════════════════════════════════════════════════
#  因子标准化
# ═══════════════════════════════════════════════════════════════


def winsorize_mad(series: pd.Series, n_mad: float = 5.0) -> pd.Series:
    """MAD (Median Absolute Deviation) 法缩尾处理。

    比硬截断 [-10, 10] 更合理，自适应数据分布。

    Args:
        series: 原始因子值
        n_mad: MAD 倍数阈值，默认 5

    Returns:
        缩尾后的 Series
    """
    median = series.median()
    mad = (series - median).abs().median()
    if mad == 0:
        return series
    upper = median + n_mad * mad
    lower = median - n_mad * mad
    return series.clip(lower, upper)


def cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """交叉截面 z-score 标准化。

    对每列 (因子) 减去均值除以标准差。

    Args:
        df: 因子 DataFrame (index=code, columns=factors)

    Returns:
        标准化后的 DataFrame
    """
    result = df.copy()
    for col in result.columns:
        if col == "code":
            continue
        col_data = result[col].astype(float)
        mean = col_data.mean()
        std = col_data.std()
        if std and std > 0:
            result[col] = (col_data - mean) / std
        else:
            result[col] = 0.0
    return result


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """交叉截面排名归一化 (0~1)。

    更鲁棒的标准化方式，对异常值不敏感。

    Args:
        df: 因子 DataFrame (index=code, columns=factors)

    Returns:
        排名归一化后的 DataFrame (值在 0~1 之间)
    """
    result = df.copy()
    for col in result.columns:
        if col == "code":
            continue
        result[col] = result[col].rank(pct=True)
    return result


# ═══════════════════════════════════════════════════════════════
#  FactorComputer — 主计算器
# ═══════════════════════════════════════════════════════════════


class FactorComputer:
    """因子计算器 — 单股票技术因子 + 交叉截面标准化。

    Example:
        computer = FactorComputer(normalize="zscore")
        features = computer.compute(klines_dict, parallel=True)
    """

    def __init__(
        self,
        normalize: str = "zscore",    # "zscore" | "rank" | "none"
        winsorize: bool = True,        # MAD 缩尾
        n_mad: float = 5.0,            # MAD 倍数
        min_days: int = 60,            # 最小数据天数
        max_workers: int = 8,          # 并行线程数
    ):
        self.normalize = normalize
        self.winsorize = winsorize
        self.n_mad = n_mad
        self.min_days = min_days
        self.max_workers = max_workers

    def compute(
        self,
        klines: dict[str, pd.DataFrame],
        parallel: bool = True,
    ) -> pd.DataFrame:
        """计算所有股票的技术因子 (V1+V2)。

        Args:
            klines: {code: OHLCV DataFrame}
            parallel: 是否并行计算

        Returns:
            DataFrame indexed by code, columns in FEATURE_COLUMNS order
        """
        if parallel and len(klines) > 10:
            return self._compute_parallel(klines)
        return self._compute_serial(klines)

    def _compute_serial(self, klines: dict) -> pd.DataFrame:
        """串行计算。"""
        rows = []
        for code, df in klines.items():
            result = compute_single_stock(code, df, self.min_days)
            if result is not None:
                rows.append(result)

        if not rows:
            return pd.DataFrame(columns=ACTIVE_TECHNICAL).rename_axis("code")

        df = pd.DataFrame(rows).set_index("code")
        return self._postprocess(df)

    def _compute_parallel(self, klines: dict) -> pd.DataFrame:
        """并行计算 (ThreadPoolExecutor)。"""
        rows = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(compute_single_stock, code, df, self.min_days): code
                for code, df in klines.items()
            }
            for future in as_completed(futures):
                code = futures[future]
                try:
                    result = future.result()
                except FactorComputationError:
                    raise
                except Exception as exc:
                    raise FactorComputationError(
                        f"factor computation failed for stock {code}: {exc}"
                    ) from exc
                if result is not None:
                    rows.append(result)

        if not rows:
            return pd.DataFrame(columns=ACTIVE_TECHNICAL).rename_axis("code")

        df = pd.DataFrame(rows).set_index("code")
        return self._postprocess(df)

    def _postprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """后处理: 缺失值填充 → 缩尾 → 标准化。"""
        # 确保列顺序正确
        tech_cols = ACTIVE_TECHNICAL
        for col in tech_cols:
            if col not in df.columns:
                df[col] = np.nan
        df = df[tech_cols]

        # 缺失值填充 (行业均值备选，目前用中位数)
        for col in df.columns:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

        # 无限值处理
        df = df.replace([np.inf, -np.inf], np.nan)
        for col in df.columns:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

        # MAD 缩尾
        if self.winsorize:
            for col in df.columns:
                df[col] = winsorize_mad(df[col], self.n_mad)

        # 标准化
        if self.normalize == "zscore":
            df = cross_sectional_zscore(df)
        elif self.normalize == "rank":
            df = cross_sectional_rank(df)

        return df


# ═══════════════════════════════════════════════════════════════
#  便捷函数 (向后兼容 common_features.compute_features)
# ═══════════════════════════════════════════════════════════════

_default_computer = FactorComputer(normalize="zscore")


def compute_features(
    klines: dict[str, pd.DataFrame],
    min_days: int = 60,
    normalize: str = "zscore",
) -> pd.DataFrame:
    """便捷函数: 计算标准化技术因子 (兼容旧 API)。

    Args:
        klines: {code: OHLCV DataFrame}
        min_days: 最小数据天数
        normalize: 标准化方式

    Returns:
        DataFrame indexed by code
    """
    computer = FactorComputer(normalize=normalize, min_days=min_days)
    return computer.compute(klines, parallel=(len(klines) > 20))

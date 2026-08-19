"""
Quant Factors Validation — 因子验证与 IC 分析
==============================================
因子质量评估: IC、IR、bootstrap、rolling IC 监控。

v4.0 改进:
    - 统一 Spearman Rank IC (替代 Pearson/Spearman 混用)
    - 因子衰减检测 (rolling IC 趋势)
    - 因子相关性矩阵
    - 因子淘汰建议 (P(IC>0) < threshold)

用法:
    from quant.factors.validation import FactorValidator
    validator = FactorValidator()
    ic_report = validator.compute_ic(features, forward_returns)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional

from quant.core.logging import get_logger
from quant.factors.definitions import FACTOR_META, FACTOR_CATEGORIES

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
#  IC 计算
# ═══════════════════════════════════════════════════════════════


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 Spearman Rank IC。

    Args:
        y_true: 真实值 (前向收益)
        y_pred: 预测值 (模型分数或因子值)

    Returns:
        Spearman 相关系数 (范围为 [-1, 1])
    """
    # 移除 NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() < 10:
        return np.nan
    ic, _ = stats.spearmanr(y_true[mask], y_pred[mask])
    return float(ic)


def pearson_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 Pearson IC (仅用于对比)。"""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() < 10:
        return np.nan
    return float(np.corrcoef(y_true[mask], y_pred[mask])[0, 1])


def bootstrap_ic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.90,
    seed: int = 42,
) -> dict:
    """Bootstrap IC 估计。

    Args:
        y_true: 真实值
        y_pred: 预测值
        n_boot: bootstrap 迭代次数
        ci: 置信区间 (如 0.90 表示 90% CI)
        seed: 随机种子

    Returns:
        dict with keys: mean, std, ci_low, ci_high, p_positive, ic_values
    """
    rng = np.random.RandomState(seed)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt = y_true[mask]
    yp = y_pred[mask]
    n = len(yt)

    if n < 20:
        return {"mean": np.nan, "std": np.nan, "ci_low": np.nan,
                "ci_high": np.nan, "p_positive": np.nan, "ic_values": []}

    ic_values = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        ic = rank_ic(yt[idx], yp[idx])
        if not np.isnan(ic):
            ic_values.append(ic)

    ic_values = np.array(ic_values)
    alpha = (1 - ci) / 2
    return {
        "mean": float(np.mean(ic_values)),
        "std": float(np.std(ic_values)),
        "ci_low": float(np.percentile(ic_values, alpha * 100)),
        "ci_high": float(np.percentile(ic_values, (1 - alpha) * 100)),
        "p_positive": float(np.mean(ic_values > 0)),
        "ic_values": ic_values.tolist(),
    }


def rolling_ic_monitor(
    y_true_ts: np.ndarray,
    y_pred_ts: np.ndarray,
    window: int = 60,
    min_periods: int = 30,
) -> dict:
    """滚动 IC 监控 — 检测因子衰减。

    Args:
        y_true_ts: 真实值时间序列
        y_pred_ts: 预测值时间序列
        window: 滚动窗口大小
        min_periods: 最小样本数

    Returns:
        dict with keys: rolling_ic, recent_mean, slope, status
    """
    n = len(y_true_ts)
    if n < window:
        return {"rolling_ic": [], "recent_mean": np.nan,
                "slope": np.nan, "status": "INSUFFICIENT_DATA"}

    rolling_ic = []
    for i in range(window, n + 1):
        ic = rank_ic(y_true_ts[i - window:i], y_pred_ts[i - window:i])
        rolling_ic.append(ic if not np.isnan(ic) else 0.0)

    rolling_ic = np.array(rolling_ic)

    # 最近的表现
    recent = rolling_ic[-min(20, len(rolling_ic)):]
    recent_mean = np.mean(recent) if len(recent) > 0 else np.nan

    # 趋势 (最近 40 个窗口的线性回归)
    if len(rolling_ic) >= 40:
        x = np.arange(len(rolling_ic[-40:]))
        slope, _, _, _, _ = stats.linregress(x, rolling_ic[-40:])
    elif len(rolling_ic) >= 10:
        x = np.arange(len(rolling_ic))
        slope, _, _, _, _ = stats.linregress(x, rolling_ic)
    else:
        slope = 0.0

    # 状态判定
    if not np.isnan(recent_mean):
        if recent_mean < -0.03:
            status = "BREAKDOWN"
        elif recent_mean < 0:
            status = "WEAKENING"
        elif slope < -0.001:
            status = "DECLINING"
        else:
            status = "HEALTHY"
    else:
        status = "UNKNOWN"

    return {
        "rolling_ic": rolling_ic.tolist(),
        "recent_mean": float(recent_mean) if not np.isnan(recent_mean) else None,
        "slope": float(slope) if not np.isnan(slope) else 0.0,
        "status": status,
    }


# ═══════════════════════════════════════════════════════════════
#  因子质量评估
# ═══════════════════════════════════════════════════════════════


def factor_correlation_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """因子相关性矩阵 (Spearman)。

    Args:
        features: 因子 DataFrame (columns=factor_names)

    Returns:
        相关性矩阵 DataFrame
    """
    return features.corr(method="spearman")


def find_redundant_factors(
    features: pd.DataFrame,
    threshold: float = 0.85,
) -> list[tuple[str, str, float]]:
    """发现高度相关的冗余因子对。

    Args:
        features: 因子 DataFrame
        threshold: 相关性阈值

    Returns:
        [(factor_a, factor_b, correlation), ...] 降序排列
    """
    corr = factor_correlation_matrix(features)
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if abs(corr.iloc[i, j]) >= threshold:
                pairs.append((cols[i], cols[j], corr.iloc[i, j]))
    return sorted(pairs, key=lambda x: -abs(x[2]))


def factor_ic_summary(
    features: pd.DataFrame,
    forward_returns: pd.Series,
) -> pd.DataFrame:
    """计算每个因子对前向收益的 IC。

    Args:
        features: 因子 DataFrame (index=code, columns=factor_names)
        forward_returns: 前向收益 Series (index=code)

    Returns:
        DataFrame with columns: factor, category, ic, p_positive, status
    """
    results = []
    common_idx = features.index.intersection(forward_returns.index)

    for factor in features.columns:
        if factor == "code":
            continue

        x = features.loc[common_idx, factor].values
        y = forward_returns.loc[common_idx].values
        ic = rank_ic(y, x)

        if np.isnan(ic):
            results.append({"factor": factor, "category": "", "ic": np.nan,
                           "p_positive": np.nan, "status": "NO_DATA"})
            continue

        boot = bootstrap_ic(y, x, n_boot=500)
        meta = FACTOR_META.get(factor)
        cat = ""
        if meta is None:
            for cname, cdata in FACTOR_CATEGORIES.items():
                if factor in cdata.get("factors", []):
                    cat = cdata["label"]
                    break

        status = "HEALTHY"
        if ic < -0.02:
            status = "NEGATIVE"
        elif abs(ic) < 0.01:
            status = "WEAK"

        results.append({
            "factor": factor,
            "category": cat,
            "ic": round(ic, 4),
            "p_positive": round(boot["p_positive"], 3),
            "status": status,
        })

    df = pd.DataFrame(results).sort_values("ic", ascending=False)
    return df


class FactorValidator:
    """因子验证器 — IC 分析 + 质量报告。

    Example:
        validator = FactorValidator()
        report = validator.full_report(features, forward_returns, predictions)
        validator.print_summary(report)
    """

    def __init__(self, n_boot: int = 1000, decay_window: int = 60):
        self.n_boot = n_boot
        self.decay_window = decay_window

    def full_report(
        self,
        features: pd.DataFrame,
        forward_returns: pd.Series,
        predictions: Optional[np.ndarray] = None,
    ) -> dict:
        """完整的因子/模型质量报告。

        Returns:
            dict with: model_ic, factor_ic_summary, redundant_pairs, decay
        """
        report = {}

        # 因子 IC 汇总
        report["factor_ic"] = factor_ic_summary(features, forward_returns)

        # 冗余因子对
        redundant = find_redundant_factors(features)
        report["redundant_pairs"] = redundant

        # 模型 IC (如果有预测值)
        if predictions is not None:
            common_idx = features.index.intersection(forward_returns.index)
            if len(common_idx) > 20:
                y_true = forward_returns.loc[common_idx].values
                y_pred = predictions[:len(common_idx)] if len(predictions) >= len(common_idx) else predictions

                boot = bootstrap_ic(y_true, y_pred, n_boot=self.n_boot)
                report["model_ic"] = {
                    "mean": boot["mean"],
                    "std": boot["std"],
                    "ci_low": boot["ci_low"],
                    "ci_high": boot["ci_high"],
                    "p_positive": boot["p_positive"],
                }

                # 衰减检测
                decay = rolling_ic_monitor(y_true, y_pred, window=self.decay_window)
                report["decay"] = decay

        return report

    def print_summary(self, report: dict) -> None:
        """打印验证报告摘要。"""
        print("\n" + "=" * 60)
        print("因子/模型质量报告")
        print("=" * 60)

        if "model_ic" in report:
            mic = report["model_ic"]
            print(f"\n模型 IC:")
            print(f"  均值: {mic['mean']:.4f} ± {mic['std']:.4f}")
            print(f"  90%CI: [{mic['ci_low']:.4f}, {mic['ci_high']:.4f}]")
            print(f"  P(IC>0): {mic['p_positive']:.1%}")

        if "decay" in report:
            d = report["decay"]
            print(f"\n因子衰减:")
            print(f"  状态: {d['status']}")
            if d["recent_mean"] is not None:
                print(f"  近期均值: {d['recent_mean']:.4f}")
            print(f"  趋势斜率: {d['slope']:.6f}")

        if "factor_ic" in report:
            fic = report["factor_ic"]
            healthy = (fic["status"] == "HEALTHY").sum()
            weak = (fic["status"] == "WEAK").sum()
            negative = (fic["status"] == "NEGATIVE").sum()
            print(f"\n因子 IC 统计:")
            print(f"  健康: {healthy}  弱效: {weak}  反向: {negative}")

            if negative > 0:
                print("\n  反向因子 (建议淘汰):")
                for _, row in fic[fic["status"] == "NEGATIVE"].iterrows():
                    print(f"    {row['factor']}: IC={row['ic']:.4f}")

        if "redundant_pairs" in report:
            rp = report["redundant_pairs"]
            if rp:
                print(f"\n冗余因子对 (相关性>{0.85}):")
                for a, b, corr in rp[:5]:
                    print(f"  {a} ↔ {b}: {corr:.3f}")

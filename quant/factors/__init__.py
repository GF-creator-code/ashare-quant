"""
Quant Factors — 因子体系 v4.0
=============================
统一的因子计算、元数据、验证模块。

模块:
    definitions.py  — 因子定义、分类、元数据
    compute.py      — 因子计算与标准化
    validation.py   — IC 分析、因子衰减、质量评估

用法:
    from quant.factors import FactorComputer, FactorValidator
    from quant.factors.definitions import FEATURE_COLUMNS, FACTOR_CATEGORIES
"""

from quant.factors.definitions import (
    FEATURES_V1, FEATURES_V2, FEATURES_V3, FEATURES_V4,
    FEATURES_V5, FEATURES_V6, FEATURES_V7,
    ACTIVE_TECHNICAL, EXPERIMENTAL_FEATURES, UNAVAILABLE_FEATURES,
    LEGACY_42_FEATURES, FEATURE_COLUMNS, FACTOR_META, FACTOR_CATEGORIES,
    DISPLAY_KEYS,
    N_TECH, N_FUNDAMENTAL, N_SENTIMENT, N_MACRO_INDUSTRY, N_MICROSTRUCTURE,
    N_TOTAL, get_factors_by_category, get_category_label, get_factor_meta,
)
from quant.factors.compute import (
    FactorComputationError, FactorComputer, compute_features, compute_single_stock,
    winsorize_mad, cross_sectional_zscore, cross_sectional_rank,
)
from quant.factors.validation import (
    FactorValidator, rank_ic, bootstrap_ic, rolling_ic_monitor,
    factor_ic_summary, factor_correlation_matrix, find_redundant_factors,
)

__all__ = [
    # definitions
    "FEATURES_V1", "FEATURES_V2", "FEATURES_V3", "FEATURES_V4",
    "FEATURES_V5", "FEATURES_V6", "FEATURES_V7",
    "ACTIVE_TECHNICAL", "EXPERIMENTAL_FEATURES", "UNAVAILABLE_FEATURES",
    "LEGACY_42_FEATURES", "FEATURE_COLUMNS", "FACTOR_META",
    "FACTOR_CATEGORIES", "DISPLAY_KEYS",
    "N_TECH", "N_FUNDAMENTAL", "N_SENTIMENT", "N_MACRO_INDUSTRY",
    "N_MICROSTRUCTURE", "N_TOTAL",
    "get_factors_by_category", "get_category_label", "get_factor_meta",
    # compute
    "FactorComputationError", "FactorComputer", "compute_features",
    "compute_single_stock",
    "winsorize_mad", "cross_sectional_zscore", "cross_sectional_rank",
    # validation
    "FactorValidator", "rank_ic", "bootstrap_ic", "rolling_ic_monitor",
    "factor_ic_summary", "factor_correlation_matrix", "find_redundant_factors",
]

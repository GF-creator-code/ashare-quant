from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors import FactorComputationError, FactorComputer, compute_single_stock
from quant.factors.definitions import (
    ACTIVE_TECHNICAL,
    EXPERIMENTAL_FEATURES,
    FEATURE_COLUMNS,
    LEGACY_42_FEATURES,
    N_TOTAL,
    UNAVAILABLE_FEATURES,
)


def sample_ohlcv(days: int = 80) -> pd.DataFrame:
    index = np.arange(days, dtype=float)
    close = 10.0 + index * 0.05 + np.sin(index / 4.0) * 0.2
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=days, freq="D"),
            "open": close - 0.05,
            "high": close + 0.15,
            "low": close - 0.15,
            "close": close,
            "volume": 1_000_000 + index * 1_000,
        }
    )


def test_active_schema_equals_real_computed_output() -> None:
    frame = sample_ohlcv()
    single = compute_single_stock("600000", frame)
    computed = FactorComputer(normalize="none", winsorize=False).compute(
        {"600000": frame}, parallel=False
    )

    assert single is not None
    assert list(single) == ["code", *ACTIVE_TECHNICAL]
    assert list(computed.columns) == ACTIVE_TECHNICAL
    assert FEATURE_COLUMNS == ACTIVE_TECHNICAL
    assert N_TOTAL == len(ACTIVE_TECHNICAL) == 37


def test_experimental_columns_are_excluded_from_active_output() -> None:
    computed = FactorComputer(normalize="none", winsorize=False).compute(
        {"600000": sample_ohlcv()}, parallel=False
    )

    assert EXPERIMENTAL_FEATURES == UNAVAILABLE_FEATURES
    assert set(EXPERIMENTAL_FEATURES).isdisjoint(FEATURE_COLUMNS)
    assert set(EXPERIMENTAL_FEATURES).isdisjoint(computed.columns)
    assert len(LEGACY_42_FEATURES) == 42
    assert LEGACY_42_FEATURES != FEATURE_COLUMNS


def test_factor_errors_include_stock_code_context() -> None:
    broken = sample_ohlcv().drop(columns="close")

    with pytest.raises(FactorComputationError, match="600000"):
        FactorComputer().compute({"600000": broken}, parallel=False)

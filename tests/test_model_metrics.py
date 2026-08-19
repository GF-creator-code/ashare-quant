from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.models.metrics import (
    daily_quantile_metrics,
    daily_spearman_ic,
    daily_top_bottom_metrics,
    evaluate_panel_predictions,
    icir,
)


def metric_data() -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    dates = pd.DatetimeIndex(
        np.repeat(pd.date_range("2024-01-01", periods=3), 4)
    )
    y_true = np.tile(np.array([-2.0, -1.0, 1.0, 2.0]), 3)
    y_pred = np.concatenate(
        [
            [-2.0, -1.0, 1.0, 2.0],
            [2.0, 1.0, -1.0, -2.0],
            [-1.0, -2.0, 2.0, 1.0],
        ]
    )
    return y_true, y_pred, dates


def test_daily_spearman_is_cross_sectional_not_pooled() -> None:
    y_true, y_pred, dates = metric_data()

    result = daily_spearman_ic(y_true, y_pred, dates)

    np.testing.assert_allclose(result.to_numpy(), [1.0, -1.0, 0.6])
    assert result.index.name == "signal_date"


def test_icir_uses_daily_series() -> None:
    daily = pd.Series([0.1, 0.2, 0.3])

    assert icir(daily) == pytest.approx(daily.mean() / daily.std(ddof=1))
    assert icir([0.2, 0.2, 0.2]) != np.inf


def test_top_bottom_and_quantiles_are_computed_each_day() -> None:
    y_true, y_pred, dates = metric_data()

    top_bottom = daily_top_bottom_metrics(y_true, y_pred, dates, top_n=1)
    quantiles = daily_quantile_metrics(y_true, y_pred, dates, n_quantiles=2)

    assert top_bottom.iloc[0]["top_return"] == 2.0
    assert top_bottom.iloc[0]["bottom_return"] == -2.0
    assert top_bottom.iloc[1]["spread"] == -4.0
    assert quantiles.iloc[0]["q1"] == pytest.approx(1.5)
    assert quantiles.iloc[0]["q2"] == pytest.approx(-1.5)


def test_panel_evaluation_summarizes_daily_metrics() -> None:
    y_true, y_pred, dates = metric_data()

    result = evaluate_panel_predictions(
        y_true, y_pred, dates, top_n=1, n_quantiles=2
    )

    assert result["mean_daily_ic"] == pytest.approx((1.0 - 1.0 + 0.6) / 3)
    assert result["n_days"] == 3
    assert list(result["daily_quantile_returns"].columns) == ["q1", "q2"]

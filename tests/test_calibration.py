from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest

from quant.models.calibration import (
    ConformalPredictor,
    ModelCalibrator,
    PlattScaler,
)


def test_platt_scaler_returns_positive_class_probability_in_score_direction() -> None:
    scores = np.linspace(-4.0, 4.0, 200)
    labels = (scores > 0).astype(float)

    scaler = PlattScaler().fit(labels, scores)
    probabilities = scaler.predict_proba(np.array([-2.0, 0.0, 2.0]))

    assert scaler.is_fitted
    assert scaler.A > 0
    assert probabilities[0] < probabilities[1] < probabilities[2]
    assert probabilities[0] < 0.1
    assert probabilities[2] > 0.9


def test_conformal_quantile_uses_correct_zero_based_finite_sample_index() -> None:
    predictor = ConformalPredictor().fit(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.zeros(4),
    )

    # ceil((4 + 1) * (1 - .4)) - 1 == 2, so the radius is residual 3.
    assert predictor.radius(alpha=0.4) == 3.0
    assert predictor.prediction_interval_width(alpha=0.4) == 6.0


def test_combined_calibrator_uses_later_block_errors_around_isotonic_centres() -> None:
    raw_isotonic = np.linspace(-1.0, 1.0, 80)
    y_isotonic = 3.0 * raw_isotonic + 0.5
    raw_conformal = np.linspace(-0.95, 0.95, 40)
    conformal_noise = np.tile(np.array([-0.2, 0.2]), 20)
    y_conformal = 3.0 * raw_conformal + 0.5 + conformal_noise

    calibrator = ModelCalibrator().fit_blocks(
        y_isotonic,
        raw_isotonic,
        y_conformal,
        raw_conformal,
    )

    calibrated_centres = calibrator.calibrate(raw_conformal)
    expected = np.sort(np.abs(y_conformal - calibrated_centres))
    raw_residuals = np.sort(np.abs(y_conformal - raw_conformal))

    np.testing.assert_allclose(calibrator.conformal.residuals, expected)
    assert not np.allclose(calibrator.conformal.residuals, raw_residuals)

    lower, upper = calibrator.interval(raw_conformal, alpha=0.2)
    assert np.mean((y_conformal >= lower) & (y_conformal <= upper)) >= 0.8


def test_time_ordered_block_api_rejects_overlapping_dates() -> None:
    calibrator = ModelCalibrator()

    with pytest.raises(ValueError, match="strictly time ordered"):
        calibrator.fit_blocks(
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            isotonic_dates=["2025-01-01", "2025-01-03"],
            conformal_dates=["2025-01-03", "2025-01-04"],
        )


def test_date_block_residual_aggregation_uses_one_score_per_date() -> None:
    predictor = ConformalPredictor().fit(
        y_true=np.array([1.0, 4.0, 2.0, 3.0]),
        y_pred=np.zeros(4),
        dates=np.array(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"]),
        residual_aggregation="date_max",
    )

    np.testing.assert_array_equal(predictor.residuals, np.array([3.0, 4.0]))
    assert predictor.residual_aggregation == "date_max"


def test_calibrator_json_roundtrip_restores_isotonic_knots_and_intervals() -> None:
    raw_isotonic = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    y_isotonic = np.array([0.0, 0.2, 0.1, 0.5, 0.45, 0.9, 0.8, 1.2])
    raw_conformal = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65])
    y_conformal = np.array([0.05, 0.25, 0.30, 0.48, 0.75, 0.82, 1.05])
    query = np.array([-0.2, 0.0, 0.17, 0.42, 0.7, 1.0])

    original = ModelCalibrator().fit_blocks(
        y_isotonic,
        raw_isotonic,
        y_conformal,
        raw_conformal,
    )
    serialized = json.loads(json.dumps(original.to_dict()))
    restored = ModelCalibrator.from_dict(serialized)

    assert serialized["isotonic"]["X_thresholds_"]
    assert serialized["isotonic"]["y_thresholds_"]
    assert serialized["conformal"]["residuals"]
    np.testing.assert_array_equal(original.calibrate(query), restored.calibrate(query))
    original_interval = original.interval(query, alpha=0.25)
    restored_interval = restored.interval(query, alpha=0.25)
    np.testing.assert_array_equal(original_interval[0], restored_interval[0])
    np.testing.assert_array_equal(original_interval[1], restored_interval[1])


def test_coverage_evaluated_only_on_later_untouched_block() -> None:
    rng = np.random.RandomState(7)
    n = 300
    # Feature values must span the same range in every time block, otherwise
    # the isotonic mapping fitted on block A (X range [-1, 1]) would clip all
    # of block C's out-of-range scores to the boundary knot.
    raw = rng.uniform(-1.0, 1.0, n)
    y = 2.0 * raw + rng.normal(0.0, 0.1, n)
    base_date = date(2025, 1, 1)
    dates = [(base_date + timedelta(days=i)).isoformat() for i in range(n)]

    blocks = ModelCalibrator.split_blocks(
        y, raw, dates=dates, fractions=(0.4, 0.3, 0.3)
    )
    assert len(blocks["isotonic"]["y_true"]) > 0
    assert len(blocks["conformal"]["y_true"]) > 0
    assert len(blocks["coverage"]["y_true"]) > 0
    assert (
        blocks["isotonic"]["dates"][-1] < blocks["conformal"]["dates"][0]
        <= blocks["conformal"]["dates"][-1] < blocks["coverage"]["dates"][0]
    )

    calibrator = ModelCalibrator().fit_blocks(
        blocks["isotonic"]["y_true"],
        blocks["isotonic"]["y_pred"],
        blocks["conformal"]["y_true"],
        blocks["conformal"]["y_pred"],
        isotonic_dates=blocks["isotonic"]["dates"],
        conformal_dates=blocks["conformal"]["dates"],
    )

    coverage = calibrator.evaluate_coverage(
        blocks["coverage"]["y_true"],
        blocks["coverage"]["y_pred"],
        alpha=0.2,
        dates=blocks["coverage"]["dates"],
    )
    assert coverage >= 0.75  # nominal 0.80; allowance for binomial noise

    # The isotonic/conformal blocks must not be reused for coverage: they were
    # touched by the fit.
    with pytest.raises(ValueError, match="strictly later"):
        calibrator.evaluate_coverage(
            blocks["conformal"]["y_true"],
            blocks["conformal"]["y_pred"],
            alpha=0.2,
            dates=blocks["conformal"]["dates"],
        )
    with pytest.raises(ValueError, match="strictly later"):
        calibrator.evaluate_coverage(
            blocks["isotonic"]["y_true"],
            blocks["isotonic"]["y_pred"],
            alpha=0.2,
            dates=blocks["isotonic"]["dates"],
        )

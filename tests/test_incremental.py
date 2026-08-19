from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from quant.models.incremental import IncrementalTrainer, SlidingWindowManager


class LinearRegressor:
    def __init__(self, direction: float = 1.0):
        self.direction = direction
        self.coef_ = None
        self.intercept_ = 0.0

    def get_params(self, deep: bool = True) -> dict:
        return {"direction": self.direction}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X, y, sample_weight=None):
        values = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=float)
        design = np.column_stack([values, np.ones(len(values))])
        if sample_weight is not None:
            root_weight = np.sqrt(np.asarray(sample_weight, dtype=float))
            design = design * root_weight[:, None]
            labels = labels * root_weight
        coefficients, *_ = np.linalg.lstsq(design, labels, rcond=None)
        self.coef_ = coefficients[:-1] * self.direction
        self.intercept_ = float(coefficients[-1]) * self.direction
        self.n_features_in_ = values.shape[1]
        self.feature_importances_ = np.abs(self.coef_)
        return self

    def predict(self, X):
        values = np.asarray(X, dtype=float)
        return values @ self.coef_ + self.intercept_


class IdentityRegressor:
    n_features_in_ = 1
    feature_importances_ = np.array([1.0])

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, 0]


def _trainer(tmp_path: Path, **kwargs) -> IncrementalTrainer:
    return IncrementalTrainer(
        model_path=tmp_path / "active.pkl",
        backup_dir=tmp_path / "versions",
        model_factory=LinearRegressor,
        min_train_samples=2,
        **kwargs,
    )


def test_incremental_update_backs_up_pre_update_artifact(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    X_initial = pd.DataFrame({"signal": np.arange(6.0), "size": np.ones(6)})
    y_initial = 2.0 * X_initial["signal"].to_numpy()
    assert trainer.full_retrain(X_initial, y_initial, force=True)["status"] == "success"
    active_before = (tmp_path / "active.pkl").read_bytes()

    X_update = pd.DataFrame({"signal": np.arange(6.0), "size": np.ones(6)})
    y_update = -3.0 * X_update["signal"].to_numpy()
    result = trainer.incremental_update(X_update, y_update, force=True)

    assert result["status"] == "success"
    backup = Path(result["backup"])
    assert backup.read_bytes() == active_before
    package = joblib.load(backup)
    assert package["metadata"]["version"] == 1
    assert package["model"].predict([[2.0, 1.0]])[0] == pytest.approx(4.0)
    assert trainer.predict(pd.DataFrame({"signal": [2.0], "size": [1.0]}))[0] == pytest.approx(-6.0)


def test_feature_schema_rejects_changed_columns_before_update(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    X = pd.DataFrame({"signal": np.arange(4.0), "size": np.ones(4)})
    trainer.full_retrain(X, np.arange(4.0), force=True)

    with pytest.raises(ValueError, match="Feature schema mismatch"):
        trainer.incremental_update(
            X[["size", "signal"]],
            np.arange(4.0),
            force=True,
        )


def test_sliding_window_honours_calendar_dates_before_sample_cap() -> None:
    manager = SlidingWindowManager(max_samples=10, window_days=4, decay_half_life=2)
    X = np.arange(8).reshape(4, 2)
    y = np.arange(4)
    dates = ["2025-01-01", "2025-01-08", "2025-01-10", "2025-01-11"]

    window_X, window_y, weights = manager.filter_window(X, y, dates)

    np.testing.assert_array_equal(window_X, X[1:])
    np.testing.assert_array_equal(window_y, y[1:])
    assert weights is not None
    assert weights[0] < weights[1] < weights[2]
    assert weights.sum() == pytest.approx(3.0)


def test_drift_uses_per_date_cross_sectional_ic_and_persists_history(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "active.pkl"
    metadata = {
        "version": 1,
        "feature_count": 1,
        "feature_schema": ["signal"],
        "drift_history": [],
        "drift_history_records": [],
    }
    joblib.dump({"model": IdentityRegressor(), "metadata": metadata}, model_path)
    trainer = IncrementalTrainer(
        model_path=model_path,
        backup_dir=tmp_path / "versions",
        drift_window=2,
    )
    X = pd.DataFrame({"signal": [1, 2, 3, 1, 2, 3]})
    y = np.array([1, 2, 3, 3, 2, 1], dtype=float)
    dates = ["2025-01-01"] * 3 + ["2025-01-02"] * 3
    codes = ["A", "B", "C"] * 2

    result = trainer.check_drift(X, y, dates=dates, codes=codes)

    assert result["observations_added"] == 2
    assert [entry["ic"] for entry in result["date_ics"]] == [1.0, -1.0]
    assert trainer.drift_detector.ic_history == pytest.approx([1.0, -1.0])

    restored = IncrementalTrainer(
        model_path=model_path,
        backup_dir=tmp_path / "versions",
        drift_window=2,
    )
    assert restored.drift_detector.ic_history == pytest.approx([1.0, -1.0])
    assert [record["date"] for record in restored.drift_detector.history_records] == [
        "2025-01-01",
        "2025-01-02",
    ]


def test_shadow_threshold_rejects_candidate_without_changing_active_artifact(
    tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    X = pd.DataFrame({"signal": np.arange(8.0)})
    y = np.arange(8.0)
    trainer.full_retrain(X, y, force=True)
    active_before = (tmp_path / "active.pkl").read_bytes()
    version_before = trainer.metadata["version"]

    result = trainer.candidate_update(
        X,
        y,
        X,
        y,
        params={"direction": -1.0},
        thresholds={"min_ic": 0.5},
        force=True,
    )

    assert result["status"] == "rejected"
    assert result["candidate_metrics"]["ic"] == pytest.approx(-1.0)
    assert trainer.metadata["version"] == version_before
    assert (tmp_path / "active.pkl").read_bytes() == active_before
    np.testing.assert_allclose(trainer.predict(X), y, atol=1e-12)


def test_rollback_restores_previous_promoted_model(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    X = pd.DataFrame({"signal": np.arange(6.0)})
    trainer.full_retrain(X, 2.0 * X["signal"].to_numpy(), force=True)
    trainer.incremental_update(
        X,
        -4.0 * X["signal"].to_numpy(),
        force=True,
    )
    assert trainer.predict(pd.DataFrame({"signal": [2.0]}))[0] == pytest.approx(-8.0)

    assert trainer.rollback() is True
    assert trainer.predict(pd.DataFrame({"signal": [2.0]}))[0] == pytest.approx(4.0)


def test_failed_atomic_promotion_restores_memory_and_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quant.models.incremental as incremental_module

    trainer = _trainer(tmp_path)
    X = pd.DataFrame({"signal": np.arange(5.0)})
    trainer.full_retrain(X, X["signal"].to_numpy(), force=True)
    active_before = (tmp_path / "active.pkl").read_bytes()
    predictions_before = trainer.predict(X).copy()

    def fail_replace(_source, _target):
        raise OSError("simulated promotion failure")

    monkeypatch.setattr(incremental_module.os, "replace", fail_replace)
    result = trainer.incremental_update(
        X,
        -X["signal"].to_numpy(),
        force=True,
    )

    assert result["status"] == "error"
    assert (tmp_path / "active.pkl").read_bytes() == active_before
    np.testing.assert_array_equal(trainer.predict(X), predictions_before)

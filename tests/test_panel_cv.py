from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.models.panel import PanelDataset, PurgedGroupWalkForward
from quant.models.trainer import ModelTrainer, train_with_cv


class RecordingRegressor:
    fit_weights: list[np.ndarray | None] = []

    def __init__(self, **_params):
        self.mean_ = 0.0

    def fit(self, X, y, sample_weight=None):
        type(self).fit_weights.append(
            None if sample_weight is None else np.asarray(sample_weight).copy()
        )
        self.mean_ = float(np.average(y, weights=sample_weight))
        return self

    def predict(self, X):
        # Non-constant predictions keep daily rank IC defined.
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, 0].to_numpy(dtype=float)
        return np.asarray(X)[:, 0].astype(float)


def make_panel(n_dates: int = 14, n_codes: int = 5, horizon: int = 2) -> PanelDataset:
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    codes = [f"C{i:02d}" for i in range(n_codes)]
    index = pd.MultiIndex.from_product(
        [dates, codes], names=["signal_date", "code"]
    )
    date_number = np.repeat(np.arange(n_dates), n_codes)
    code_number = np.tile(np.arange(n_codes), n_dates)
    features = pd.DataFrame(
        {
            "score": code_number.astype(float),
            "level": date_number.astype(float),
        },
        index=index,
    )
    labels = pd.Series(code_number + date_number * 0.001, index=index, name="label")
    starts = pd.Series(index.get_level_values("signal_date"), index=index)
    horizon_positions = np.minimum(date_number + horizon, n_dates - 1)
    ends = pd.Series(dates.take(horizon_positions), index=index)
    return PanelDataset(features, labels, starts, ends)


def test_panel_dataset_is_canonical_and_preserves_feature_order() -> None:
    panel = make_panel()

    assert panel.index.names == ["signal_date", "code"]
    assert panel.feature_names == ("score", "level")
    assert list(panel.features.columns) == ["score", "level"]
    assert panel.index.is_unique


def test_panel_dataset_validates_uniqueness_and_label_interval() -> None:
    panel = make_panel()
    duplicate_features = pd.concat([panel.features, panel.features.iloc[[0]]])
    duplicate_labels = pd.concat([panel.labels, panel.labels.iloc[[0]]])
    duplicate_starts = pd.concat([panel.label_start_date, panel.label_start_date.iloc[[0]]])
    duplicate_ends = pd.concat([panel.label_end_date, panel.label_end_date.iloc[[0]]])

    with pytest.raises(ValueError, match="unique"):
        PanelDataset(
            duplicate_features, duplicate_labels, duplicate_starts, duplicate_ends
        )

    invalid_ends = panel.label_end_date.copy()
    invalid_ends.iloc[0] = panel.label_start_date.iloc[0] - pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="label_end_date"):
        PanelDataset(
            panel.features, panel.labels, panel.label_start_date, invalid_ends
        )


def test_purged_walk_forward_has_disjoint_date_groups_and_purges_horizon() -> None:
    panel = make_panel(horizon=2)
    splitter = PurgedGroupWalkForward(n_splits=3, validation_size=2)

    previous_training_dates: set[pd.Timestamp] = set()
    training_date_counts: list[int] = []
    for train_idx, validation_idx in splitter.split(panel):
        train_dates = set(panel.signal_dates[train_idx])
        validation_dates = set(panel.signal_dates[validation_idx])
        validation_start = min(validation_dates)

        assert train_dates.isdisjoint(validation_dates)
        assert panel.label_end_date.iloc[train_idx].max() < validation_start
        # Every row for every included date belongs to its respective fold side.
        assert len(validation_idx) == 2 * 5
        assert all((panel.signal_dates[train_idx] == date).sum() == 5 for date in train_dates)
        assert previous_training_dates.issubset(train_dates)
        previous_training_dates = train_dates
        training_date_counts.append(len(train_dates))

    assert training_date_counts == sorted(training_date_counts)


def test_execution_embargo_removes_signal_date_before_validation() -> None:
    panel = make_panel(horizon=0)
    splitter = PurgedGroupWalkForward(
        n_splits=2, validation_size=2, execution_embargo=1
    )

    for train_idx, validation_idx in splitter.split(panel):
        validation_start_position = panel.unique_dates.get_loc(
            panel.signal_dates[validation_idx].min()
        )
        embargoed_date = panel.unique_dates[validation_start_position - 1]
        assert embargoed_date not in set(panel.signal_dates[train_idx])


def test_oof_starts_nan_and_exposes_only_scored_rows() -> None:
    panel = make_panel()
    result = train_with_cv(
        panel,
        params={},
        n_splits=3,
        splitter=PurgedGroupWalkForward(n_splits=3, validation_size=2),
        model_factory=RecordingRegressor,
    )

    assert result["oof_predictions"].shape == (len(panel),)
    assert result["valid_mask"].dtype == bool
    assert np.isnan(result["oof_predictions"][~result["valid_mask"]]).all()
    assert np.isfinite(result["oof_predictions"][result["valid_mask"]]).all()
    assert 0 < result["valid_mask"].sum() < len(panel)


def test_sample_weights_are_forwarded_to_each_fold_and_final_fit(tmp_path) -> None:
    panel = make_panel()
    weights = pd.Series(np.linspace(1.0, 2.0, len(panel)), index=panel.index)
    RecordingRegressor.fit_weights = []
    trainer = ModelTrainer(
        use_optuna=False,
        n_cv_splits=3,
        validation_size=2,
        model_dir=tmp_path,
        model_factory=RecordingRegressor,
    )

    trainer.train(panel, sample_weights=weights, params={})

    assert trainer.cv_result is not None
    fold_indices = trainer.cv_result["fold_indices"]
    assert len(RecordingRegressor.fit_weights) == len(fold_indices) + 1
    for actual, (train_idx, _validation_idx) in zip(
        RecordingRegressor.fit_weights[:-1], fold_indices
    ):
        np.testing.assert_array_equal(actual, weights.to_numpy()[train_idx])
    np.testing.assert_array_equal(RecordingRegressor.fit_weights[-1], weights.to_numpy())

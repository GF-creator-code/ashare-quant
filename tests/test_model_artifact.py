from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.models.trainer import ModelArtifact


class SumModel:
    def predict(self, X):
        return X.sum(axis=1).to_numpy()


def make_artifact() -> ModelArtifact:
    return ModelArtifact(
        model=SumModel(),
        feature_names=["alpha", "beta"],
        dtypes={"alpha": "float64", "beta": "int64"},
        factor_schema={"version": "factor-v2"},
        horizon=5,
        execution_convention="signal_close_to_next_open",
        date_boundaries={
            "signal_date_start": pd.Timestamp("2020-01-01"),
            "signal_date_end": pd.Timestamp("2024-12-31"),
        },
        metrics={"cv_mean_daily_ic": 0.05},
        metadata={"run_id": "synthetic"},
    )


def feature_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "alpha": pd.Series([1.0, 2.0], dtype="float64"),
            "beta": pd.Series([3, 4], dtype="int64"),
        }
    )


def test_artifact_roundtrip_and_atomic_temp_cleanup(tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    artifact = make_artifact()

    returned = artifact.save(path)
    loaded = ModelArtifact.load(path)

    assert returned == path
    assert loaded.schema_version == ModelArtifact.CURRENT_SCHEMA_VERSION
    assert loaded.feature_names == ("alpha", "beta")
    assert loaded.factor_schema == {"version": "factor-v2"}
    assert loaded.horizon == 5
    assert loaded.execution_convention == "signal_close_to_next_open"
    np.testing.assert_array_equal(loaded.predict(feature_frame()), [4.0, 6.0])
    assert list(tmp_path.glob("*.tmp")) == []


def test_artifact_reorders_only_exact_same_feature_names() -> None:
    artifact = make_artifact()
    reordered = feature_frame().loc[:, ["beta", "alpha"]]

    canonical = artifact.validate_features(reordered)

    assert list(canonical.columns) == ["alpha", "beta"]


@pytest.mark.parametrize(
    "features, message",
    [
        (feature_frame().drop(columns=["beta"]), "missing"),
        (feature_frame().assign(extra=1.0), "extra"),
    ],
)
def test_artifact_rejects_missing_or_extra_features(
    features: pd.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make_artifact().predict(features)


def test_artifact_rejects_dtype_drift() -> None:
    features = feature_frame().astype({"beta": "float64"})

    with pytest.raises(TypeError, match="dtype"):
        make_artifact().predict(features)

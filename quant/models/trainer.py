"""Leakage-safe panel model training with explicitly supported legacy arrays."""

from __future__ import annotations

import os
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from quant.core.config import get_config
from quant.core.logging import get_logger
from quant.models.metrics import (
    daily_spearman_ic,
    evaluate_panel_predictions,
    evaluate_predictions,
    rank_ic,
)
from quant.models.panel import PanelDataset, PurgedGroupWalkForward

logger = get_logger(__name__)
cfg = get_config()

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:  # pragma: no cover - dependency is part of the project install
    LGBMRegressor = None  # type: ignore[assignment]
    HAS_LGBM = False
    logger.warning("LightGBM is not installed")

try:
    import optuna

    HAS_OPTUNA = True
except ImportError:  # pragma: no cover - optional dependency
    optuna = None  # type: ignore[assignment]
    HAS_OPTUNA = False


class LegacyArrayTrainingWarning(FutureWarning):
    """Array training lacks panel label intervals and is retained for compatibility."""


def _default_lgbm_params() -> dict[str, Any]:
    return {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "min_child_samples": 20,
        "random_state": 42,
        "n_jobs": 4,
        "verbosity": -1,
    }


def _new_model(params: Mapping[str, Any], model_factory: Callable[..., Any] | None) -> Any:
    if model_factory is not None:
        try:
            return model_factory(**dict(params))
        except TypeError:
            return model_factory(dict(params))
    if not HAS_LGBM:
        raise RuntimeError("LightGBM is required unless model_factory is provided")
    return LGBMRegressor(**dict(params))


def _sample_weights(
    values: Sequence[float] | np.ndarray | pd.Series | None,
    index: pd.Index,
) -> np.ndarray | None:
    if values is None:
        return None
    if isinstance(values, pd.Series):
        if not values.index.is_unique:
            raise ValueError("sample_weights index must be unique")
        missing = index.difference(values.index)
        extra = values.index.difference(index)
        if len(missing) or len(extra):
            raise ValueError("sample_weights index must exactly match the training data")
        array = values.reindex(index).to_numpy(dtype=float)
    else:
        array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) != len(index):
        raise ValueError(f"sample_weights must be one-dimensional with {len(index)} rows")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("sample_weights must be finite and non-negative")
    if not np.any(array > 0):
        raise ValueError("sample_weights must contain a positive value")
    return array


def _fit(model: Any, X: Any, y: np.ndarray, weights: np.ndarray | None) -> Any:
    if weights is None:
        return model.fit(X, y)
    return model.fit(X, y, sample_weight=weights)


def _as_legacy_arrays(X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    if y is None:
        raise TypeError("legacy array training requires y; prefer PanelDataset")
    features = np.asarray(X)
    labels = np.asarray(y, dtype=float)
    if features.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if labels.ndim != 1 or len(labels) != len(features):
        raise ValueError("y must be one-dimensional and match X")
    return features, labels


def _panel_score(panel: PanelDataset, positions: np.ndarray, predictions: np.ndarray) -> float:
    daily = daily_spearman_ic(
        panel.labels.iloc[positions].to_numpy(dtype=float),
        predictions,
        panel.signal_dates[positions],
    )
    valid = daily.dropna()
    return float(valid.mean()) if len(valid) else float("nan")


def prepare_data(
    features: pd.DataFrame,
    labels: pd.Series,
    train_start: str = "20180101",
    train_end: str = "20231231",
    test_start: str = "20240101",
    test_end: str = "20251231",
    horizon: int = 5,
) -> dict[str, Any]:
    """Legacy array preparation helper.

    This function remains for existing callers. New code should construct a
    :class:`PanelDataset` with explicit label intervals instead of relying on a
    positional 80/20 split.
    """
    del train_start, train_end, test_start, test_end, horizon
    warnings.warn(
        "prepare_data is a legacy array API; construct PanelDataset instead",
        LegacyArrayTrainingWarning,
        stacklevel=2,
    )
    common_index = features.index.intersection(labels.index, sort=False)
    split = int(len(common_index) * 0.8)
    train_index = common_index[:split]
    test_index = common_index[split:]
    X_train = features.loc[train_index].to_numpy()
    y_train = labels.loc[train_index].to_numpy()
    n_train = len(y_train)
    weights = np.power(0.5, np.arange(n_train)[::-1] / 504.0)
    if n_train:
        weights = weights / weights.sum() * n_train
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": features.loc[test_index].to_numpy(),
        "y_test": labels.loc[test_index].to_numpy(),
        "sample_weights": weights,
        "train_idx": train_index,
        "test_idx": test_index,
    }


def train_with_cv(
    data: PanelDataset | np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series | None = None,
    params: Mapping[str, Any] | None = None,
    n_splits: int = 5,
    sample_weights: Sequence[float] | np.ndarray | pd.Series | None = None,
    *,
    splitter: PurgedGroupWalkForward | None = None,
    execution_embargo: int = 0,
    validation_size: int | None = None,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Generate OOF predictions using leakage-safe panel folds.

    Passing arrays invokes the old ``TimeSeriesSplit`` behavior and emits a
    warning. Array OOF storage nevertheless follows the new contract: values
    start as NaN and ``valid_mask`` identifies rows that were actually scored.
    """
    model_params = dict(params or _default_lgbm_params())
    if isinstance(data, PanelDataset):
        panel = data
        weights = _sample_weights(sample_weights, panel.index)
        cv = splitter or PurgedGroupWalkForward(
            n_splits=n_splits,
            validation_size=validation_size,
            execution_embargo=execution_embargo,
        )
        split_iterator = cv.split(panel)
        X_values: Any = panel.features
        y_values = panel.labels.to_numpy(dtype=float)
        eligible = panel.training_mask & np.isfinite(y_values)
        is_panel = True
    else:
        warnings.warn(
            "array train_with_cv is legacy and cannot purge label overlap; prefer PanelDataset",
            LegacyArrayTrainingWarning,
            stacklevel=2,
        )
        X_values, y_values = _as_legacy_arrays(data, y)
        weights = _sample_weights(sample_weights, pd.RangeIndex(len(y_values)))
        eligible = np.isfinite(y_values)
        split_iterator = TimeSeriesSplit(n_splits=n_splits).split(X_values)
        is_panel = False

    oof_predictions = np.full(len(y_values), np.nan, dtype=float)
    valid_mask = np.zeros(len(y_values), dtype=bool)
    models: list[Any] = []
    scores: list[float] = []
    fold_indices: list[tuple[np.ndarray, np.ndarray]] = []

    for fold, (raw_train_idx, raw_validation_idx) in enumerate(split_iterator):
        train_idx = np.asarray(raw_train_idx, dtype=int)
        validation_idx = np.asarray(raw_validation_idx, dtype=int)
        train_idx = train_idx[eligible[train_idx]]
        validation_idx = validation_idx[eligible[validation_idx]]
        if not len(train_idx):
            raise ValueError(f"fold {fold} has no eligible training rows")
        if not len(validation_idx):
            logger.warning("Fold %s has no eligible validation rows", fold + 1)
            continue

        if isinstance(X_values, pd.DataFrame):
            X_train = X_values.iloc[train_idx]
            X_validation = X_values.iloc[validation_idx]
        else:
            X_train = X_values[train_idx]
            X_validation = X_values[validation_idx]
        model = _new_model(model_params, model_factory)
        fold_weights = None if weights is None else weights[train_idx]
        _fit(model, X_train, y_values[train_idx], fold_weights)
        predictions = np.asarray(model.predict(X_validation), dtype=float)
        if predictions.ndim != 1 or len(predictions) != len(validation_idx):
            raise ValueError("model.predict must return one value per validation row")

        finite_predictions = np.isfinite(predictions)
        scored_idx = validation_idx[finite_predictions]
        oof_predictions[scored_idx] = predictions[finite_predictions]
        valid_mask[scored_idx] = True
        models.append(model)
        fold_indices.append((train_idx, validation_idx))

        if is_panel:
            score = _panel_score(panel, scored_idx, predictions[finite_predictions])
        else:
            score = rank_ic(y_values[scored_idx], predictions[finite_predictions])
        scores.append(score)
        logger.debug("Fold %s/%s: IC=%s", fold + 1, n_splits, score)

    valid_scores = np.asarray([score for score in scores if np.isfinite(score)], dtype=float)
    mean_score = float(valid_scores.mean()) if len(valid_scores) else float("nan")
    std_score = float(valid_scores.std(ddof=0)) if len(valid_scores) else float("nan")
    logger.info("CV mean daily IC: %.4f ± %.4f", mean_score, std_score)
    return {
        "cv_scores": scores,
        "fold_scores": scores,
        "oof_predictions": oof_predictions,
        "valid_mask": valid_mask,
        "oof_valid_mask": valid_mask,
        "models": models,
        "fold_indices": fold_indices,
        "mean_score": mean_score,
        "std_score": std_score,
        "mean_daily_ic": mean_score,
    }


def _trial_params(trial: Any) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "subsample": trial.suggest_float("subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
        "random_state": 42,
        "n_jobs": 4,
        "verbosity": -1,
    }


def _optuna_objective(
    trial: Any,
    data: PanelDataset | np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series | None = None,
    cv: PurgedGroupWalkForward | TimeSeriesSplit | None = None,
    sample_weights: Sequence[float] | np.ndarray | pd.Series | None = None,
    *,
    model_factory: Callable[..., Any] | None = None,
) -> float:
    """Optuna objective based only on training-panel OOF daily IC."""
    params = _trial_params(trial)
    if isinstance(data, PanelDataset):
        result = train_with_cv(
            data,
            params=params,
            sample_weights=sample_weights,
            splitter=cv if isinstance(cv, PurgedGroupWalkForward) else None,
            model_factory=model_factory,
        )
    else:
        warnings.warn(
            "array Optuna is legacy; it has no panel leakage metadata",
            LegacyArrayTrainingWarning,
            stacklevel=2,
        )
        X_array, y_array = _as_legacy_arrays(data, y)
        weights = _sample_weights(sample_weights, pd.RangeIndex(len(y_array)))
        splitter = cv or TimeSeriesSplit(n_splits=5)
        scores: list[float] = []
        for train_idx, validation_idx in splitter.split(X_array):
            valid_train = np.isfinite(y_array[train_idx])
            valid_validation = np.isfinite(y_array[validation_idx])
            train_idx = train_idx[valid_train]
            validation_idx = validation_idx[valid_validation]
            model = _new_model(params, model_factory)
            _fit(
                model,
                X_array[train_idx],
                y_array[train_idx],
                None if weights is None else weights[train_idx],
            )
            prediction = model.predict(X_array[validation_idx])
            score = rank_ic(y_array[validation_idx], prediction)
            if np.isfinite(score):
                scores.append(score)
        return float(np.mean(scores)) if scores else -1.0
    score = result["mean_score"]
    return float(score) if np.isfinite(score) else -1.0


def optimize_lgbm(
    data: PanelDataset | np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series | None = None,
    sample_weights: Sequence[float] | np.ndarray | pd.Series | None = None,
    n_trials: int = 50,
    n_splits: int = 5,
    *,
    splitter: PurgedGroupWalkForward | None = None,
    execution_embargo: int = 0,
    validation_size: int | None = None,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Tune LightGBM using only purged OOF mean daily IC for panel data."""
    if not HAS_OPTUNA or (not HAS_LGBM and model_factory is None):
        logger.warning("Optuna or LightGBM unavailable; using default parameters")
        return {"best_params": _default_lgbm_params(), "best_score": float("nan")}

    if isinstance(data, PanelDataset):
        cv: Any = splitter or PurgedGroupWalkForward(
            n_splits=n_splits,
            validation_size=validation_size,
            execution_embargo=execution_embargo,
        )
    else:
        warnings.warn(
            "array optimize_lgbm is legacy; prefer PanelDataset",
            LegacyArrayTrainingWarning,
            stacklevel=2,
        )
        cv = TimeSeriesSplit(n_splits=n_splits)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        lambda trial: _optuna_objective(
            trial,
            data,
            y,
            cv,
            sample_weights,
            model_factory=model_factory,
        ),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    best_params = {**_default_lgbm_params(), **study.best_params}
    return {"best_params": best_params, "best_score": study.best_value, "study": study}


@dataclass
class ModelArtifact:
    """Portable, schema-versioned fitted model and its training contract."""

    CURRENT_SCHEMA_VERSION: ClassVar[int] = 1

    model: Any
    feature_names: Sequence[str]
    dtypes: Mapping[str, str]
    factor_schema: Any
    horizon: Any
    execution_convention: str
    date_boundaries: Mapping[str, Any]
    metrics: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = CURRENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.feature_names = tuple(self.feature_names)
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be a non-empty ordered set")
        if set(self.dtypes) != set(self.feature_names):
            raise ValueError("dtypes must contain exactly the artifact feature names")
        self.dtypes = {name: str(self.dtypes[name]) for name in self.feature_names}
        self.date_boundaries = dict(self.date_boundaries)
        self.metrics = dict(self.metrics)
        self.metadata = dict(self.metadata)
        if self.schema_version != self.CURRENT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported model artifact schema {self.schema_version}; "
                f"expected {self.CURRENT_SCHEMA_VERSION}"
            )

    def validate_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Validate exact names and dtypes, then return canonical column order."""
        if not isinstance(features, pd.DataFrame):
            raise TypeError("artifact prediction requires a pandas DataFrame")
        if features.columns.has_duplicates:
            raise ValueError("prediction feature columns must be unique")
        actual = set(features.columns)
        expected = set(self.feature_names)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            raise ValueError(f"feature schema mismatch: missing={missing}, extra={extra}")
        ordered = features.loc[:, list(self.feature_names)]
        mismatched = {
            name: (self.dtypes[name], str(ordered[name].dtype))
            for name in self.feature_names
            if str(ordered[name].dtype) != self.dtypes[name]
        }
        if mismatched:
            raise TypeError(f"feature dtype mismatch: {mismatched}")
        return ordered

    # Concise aliases make the schema contract discoverable to serving code.
    align_features = validate_features
    validate_schema = validate_features

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        ordered = self.validate_features(features)
        return np.asarray(self.model.predict(ordered))

    def save(self, path: str | Path) -> Path:
        """Atomically write the complete artifact with joblib."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            joblib.dump(self, temporary)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "ModelArtifact":
        artifact = joblib.load(Path(path))
        if not isinstance(artifact, cls):
            raise TypeError("file does not contain a ModelArtifact")
        if artifact.schema_version != cls.CURRENT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported model artifact schema {artifact.schema_version}; "
                f"expected {cls.CURRENT_SCHEMA_VERSION}"
            )
        return artifact


class ModelTrainer:
    """Train a final model after purged panel CV and optional panel-only tuning."""

    def __init__(
        self,
        model_type: str = "lgbm",
        use_optuna: bool = True,
        use_mlflow: bool = False,
        n_cv_splits: int = 5,
        n_optuna_trials: int = 50,
        model_dir: Path | None = None,
        *,
        execution_embargo: int = 0,
        validation_size: int | None = None,
        splitter: PurgedGroupWalkForward | None = None,
        model_factory: Callable[..., Any] | None = None,
        factor_schema: Any = None,
        horizon: Any = None,
        execution_convention: str = "unspecified",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if model_type != "lgbm" and model_factory is None:
            raise ValueError("only model_type='lgbm' is supported without model_factory")
        self.model_type = model_type
        self.use_optuna = use_optuna and HAS_OPTUNA
        self.use_mlflow = use_mlflow
        self.n_cv_splits = n_cv_splits
        self.n_optuna_trials = n_optuna_trials
        self.model_dir = Path(model_dir or cfg.models_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.execution_embargo = execution_embargo
        self.validation_size = validation_size
        self.splitter = splitter
        self.model_factory = model_factory
        self.factor_schema = factor_schema
        self.horizon = horizon
        self.execution_convention = execution_convention
        self.metadata = dict(metadata or {})

        self.best_params: dict[str, Any] | None = None
        self.cv_result: dict[str, Any] | None = None
        self.final_model: Any = None
        self.eval_result: dict[str, Any] | None = None
        self.artifact: ModelArtifact | None = None
        self.version = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._feature_names: tuple[str, ...] | None = None
        self._dtypes: dict[str, str] | None = None
        self._date_boundaries: dict[str, Any] = {}

    def _cv_splitter(self) -> PurgedGroupWalkForward:
        return self.splitter or PurgedGroupWalkForward(
            n_splits=self.n_cv_splits,
            validation_size=self.validation_size,
            execution_embargo=self.execution_embargo,
        )

    def train(
        self,
        data: PanelDataset | np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | None = None,
        sample_weights: Sequence[float] | np.ndarray | pd.Series | None = None,
        test_X: np.ndarray | pd.DataFrame | None = None,
        test_y: np.ndarray | pd.Series | None = None,
        *,
        params: Mapping[str, Any] | None = None,
        test_panel: PanelDataset | None = None,
    ) -> dict[str, Any]:
        """Run tuning/CV/final fit. Tuning never receives the final test set."""
        is_panel = isinstance(data, PanelDataset)
        if is_panel:
            panel = data
            X_values: Any = panel.features
            y_values = panel.labels.to_numpy(dtype=float)
            eligible = panel.training_mask & np.isfinite(y_values)
            weights = _sample_weights(sample_weights, panel.index)
            splitter = self._cv_splitter()
            self._feature_names = panel.feature_names
            self._dtypes = panel.dtypes
            self._date_boundaries = {
                "signal_date_start": panel.unique_dates.min(),
                "signal_date_end": panel.unique_dates.max(),
                "label_start_date_min": panel.label_start_date.min(),
                "label_end_date_max": panel.label_end_date.max(),
            }
        else:
            warnings.warn(
                "array ModelTrainer.train is legacy; prefer PanelDataset",
                LegacyArrayTrainingWarning,
                stacklevel=2,
            )
            X_values, y_values = _as_legacy_arrays(data, y)
            eligible = np.isfinite(y_values)
            weights = _sample_weights(sample_weights, pd.RangeIndex(len(y_values)))
            splitter = None
            if isinstance(data, pd.DataFrame):
                self._feature_names = tuple(data.columns.astype(str))
                self._dtypes = {str(name): str(dtype) for name, dtype in data.dtypes.items()}
            else:
                self._feature_names = tuple(f"f{i}" for i in range(X_values.shape[1]))
                self._dtypes = {
                    name: str(X_values.dtype) for name in self._feature_names
                }
            self._date_boundaries = {}

        logger.info("Starting %s training with %s rows", self.model_type, int(eligible.sum()))
        if params is not None:
            self.best_params = dict(params)
        elif self.use_optuna:
            optimization = optimize_lgbm(
                data,
                y,
                sample_weights,
                n_trials=self.n_optuna_trials,
                n_splits=self.n_cv_splits,
                splitter=splitter,
                execution_embargo=self.execution_embargo,
                validation_size=self.validation_size,
                model_factory=self.model_factory,
            )
            self.best_params = optimization["best_params"]
        else:
            self.best_params = _default_lgbm_params()

        self.cv_result = train_with_cv(
            data,
            y,
            self.best_params,
            self.n_cv_splits,
            sample_weights,
            splitter=splitter,
            execution_embargo=self.execution_embargo,
            validation_size=self.validation_size,
            model_factory=self.model_factory,
        )

        self.final_model = _new_model(self.best_params, self.model_factory)
        if isinstance(X_values, pd.DataFrame):
            final_X = X_values.iloc[np.flatnonzero(eligible)]
        else:
            final_X = X_values[eligible]
        final_weights = None if weights is None else weights[eligible]
        _fit(self.final_model, final_X, y_values[eligible], final_weights)

        if test_panel is not None:
            test_mask = test_panel.training_mask
            positions = np.flatnonzero(test_mask)
            prediction = self.final_model.predict(test_panel.features.iloc[positions])
            self.eval_result = evaluate_panel_predictions(
                test_panel.labels.iloc[positions].to_numpy(dtype=float),
                prediction,
                test_panel.signal_dates[positions],
            )
        elif test_X is not None and test_y is not None:
            prediction = self.final_model.predict(test_X)
            self.eval_result = evaluate_predictions(test_y, prediction)

        artifact_metrics = {
            "cv_mean_daily_ic": self.cv_result["mean_score"],
            "cv_std_daily_ic": self.cv_result["std_score"],
            "fold_daily_ic": list(self.cv_result["cv_scores"]),
            "test": self.eval_result,
        }
        self.artifact = ModelArtifact(
            model=self.final_model,
            feature_names=self._feature_names,
            dtypes=self._dtypes,
            factor_schema=self.factor_schema,
            horizon=self.horizon,
            execution_convention=self.execution_convention,
            date_boundaries=self._date_boundaries,
            metrics=artifact_metrics,
            metadata={
                **self.metadata,
                "version": self.version,
                "trained_at": datetime.now().isoformat(),
                "model_type": self.model_type,
                "best_params": self.best_params,
            },
        )
        return {
            "best_params": self.best_params,
            "cv_mean_ic": self.cv_result["mean_score"],
            "cv_mean_daily_ic": self.cv_result["mean_score"],
            "cv_std_ic": self.cv_result["std_score"],
            "oof_predictions": self.cv_result["oof_predictions"],
            "valid_mask": self.cv_result["valid_mask"],
            "test_eval": self.eval_result,
            "artifact": self.artifact,
            "version": self.version,
        }

    def save(self, name: str | None = None) -> Path:
        if self.artifact is None:
            raise RuntimeError("call train() before save()")
        path = self.model_dir / f"{name or f'lgbm_{self.version}'}.pkl"
        saved = self.artifact.save(path)
        logger.info("Model artifact saved: %s", saved)
        return saved

    @staticmethod
    def load(model_path: str | Path) -> ModelArtifact:
        return ModelArtifact.load(model_path)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.final_model is None:
            raise RuntimeError("call train() or use ModelArtifact.load() before prediction")
        if isinstance(X, pd.DataFrame) and self.artifact is not None:
            return self.artifact.predict(X)
        return np.asarray(self.final_model.predict(X))

    def feature_importance(self, feature_names: list[str] | None = None) -> pd.DataFrame:
        if self.final_model is None:
            raise RuntimeError("call train() first")
        importance = np.asarray(self.final_model.feature_importances_)
        names = feature_names or list(self._feature_names or ())
        if not names:
            names = [f"f{i}" for i in range(len(importance))]
        result = pd.DataFrame(
            {"feature": names[: len(importance)], "importance": importance}
        ).sort_values("importance", ascending=False)
        total = result["importance"].sum()
        result["pct"] = result["importance"] / total * 100 if total else 0.0
        return result

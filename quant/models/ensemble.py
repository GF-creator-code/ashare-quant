"""Stacked ensembles whose meta-features use leakage-safe date folds."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from quant.core.logging import get_logger
from quant.models.metrics import evaluate_panel_predictions, evaluate_predictions
from quant.models.panel import PanelDataset, PurgedGroupWalkForward
from quant.models.trainer import LegacyArrayTrainingWarning

logger = get_logger(__name__)

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:  # pragma: no cover - project dependency
    HAS_LGBM = False

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_CATBOOST = False


def _get_base_models() -> list[tuple[str, Any]]:
    models: list[tuple[str, Any]] = []
    if HAS_LGBM:
        models.append(
            (
                "lgbm",
                LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=31,
                    subsample=0.7,
                    colsample_bytree=0.7,
                    reg_alpha=0.1,
                    reg_lambda=0.1,
                    random_state=42,
                    n_jobs=4,
                    verbosity=-1,
                ),
            )
        )
    if HAS_XGB:
        models.append(
            (
                "xgb",
                XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.03,
                    max_depth=6,
                    subsample=0.7,
                    colsample_bytree=0.7,
                    reg_alpha=0.1,
                    reg_lambda=0.1,
                    random_state=42,
                    n_jobs=4,
                    verbosity=0,
                ),
            )
        )
    if HAS_CATBOOST:
        models.append(
            (
                "catboost",
                CatBoostRegressor(
                    iterations=300,
                    learning_rate=0.03,
                    depth=6,
                    random_seed=42,
                    verbose=0,
                ),
            )
        )
    return models


def _clone_model(model: Any) -> Any:
    try:
        return clone(model)
    except (TypeError, AttributeError):
        return copy.deepcopy(model)


def _fit(model: Any, X: Any, y: np.ndarray, weights: np.ndarray | None) -> Any:
    if weights is None:
        return model.fit(X, y)
    return model.fit(X, y, sample_weight=weights)


def _weights(
    sample_weights: Sequence[float] | np.ndarray | pd.Series | None,
    index: pd.Index,
) -> np.ndarray | None:
    if sample_weights is None:
        return None
    if isinstance(sample_weights, pd.Series):
        if not sample_weights.index.is_unique:
            raise ValueError("sample_weights index must be unique")
        missing = index.difference(sample_weights.index)
        extra = sample_weights.index.difference(index)
        if len(missing) or len(extra):
            raise ValueError("sample_weights index must exactly match the panel")
        result = sample_weights.reindex(index).to_numpy(dtype=float)
    else:
        result = np.asarray(sample_weights, dtype=float)
    if result.ndim != 1 or len(result) != len(index):
        raise ValueError("sample_weights must have one value per panel row")
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("sample_weights must be finite and non-negative")
    return result


class StackedEnsemble:
    """Stack base regressors using purged panel OOF meta-features.

    Array input is explicitly legacy and uses an ordered ``TimeSeriesSplit``;
    the primary panel API groups all assets for a date and purges label overlap.
    """

    def __init__(
        self,
        n_folds: int = 5,
        meta_model: Any = None,
        random_state: int = 42,
        *,
        execution_embargo: int = 0,
        validation_size: int | None = None,
        splitter: PurgedGroupWalkForward | None = None,
    ) -> None:
        self.n_folds = n_folds
        self.meta_model = meta_model or Ridge(alpha=1.0, fit_intercept=True)
        self.random_state = random_state
        self.execution_embargo = execution_embargo
        self.validation_size = validation_size
        self.splitter = splitter

        self.base_models: list[tuple[str, Any]] = []
        self.trained_base_models: list[Any] = []
        self.meta_oof_: np.ndarray | None = None
        self.valid_mask_: np.ndarray | None = None
        self.fold_indices_: list[tuple[np.ndarray, np.ndarray]] = []
        self.feature_names_: tuple[str, ...] | None = None
        self.is_fitted = False

    def fit(
        self,
        data: PanelDataset | np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | None = None,
        base_models: list[tuple[str, Any]] | None = None,
        *,
        sample_weights: Sequence[float] | np.ndarray | pd.Series | None = None,
    ) -> "StackedEnsemble":
        self.base_models = base_models if base_models is not None else _get_base_models()
        if not self.base_models:
            raise RuntimeError("at least one base model is required")

        is_panel = isinstance(data, PanelDataset)
        if is_panel:
            panel = data
            X: Any = panel.features
            labels = panel.labels.to_numpy(dtype=float)
            eligible = panel.training_mask & np.isfinite(labels)
            weights = _weights(sample_weights, panel.index)
            cv = self.splitter or PurgedGroupWalkForward(
                n_splits=self.n_folds,
                validation_size=self.validation_size,
                execution_embargo=self.execution_embargo,
            )
            split_iterator = list(cv.split(panel))
            self.feature_names_ = panel.feature_names
        else:
            warnings.warn(
                "array StackedEnsemble.fit is legacy; prefer PanelDataset",
                LegacyArrayTrainingWarning,
                stacklevel=2,
            )
            X = data if isinstance(data, pd.DataFrame) else np.asarray(data)
            labels = np.asarray(y, dtype=float) if y is not None else np.asarray([])
            if np.ndim(X) != 2 or labels.ndim != 1 or len(labels) != len(X):
                raise ValueError("legacy X/y must be a 2-D matrix and matching 1-D labels")
            eligible = np.isfinite(labels)
            weights = _weights(sample_weights, pd.RangeIndex(len(labels)))
            split_iterator = list(TimeSeriesSplit(n_splits=self.n_folds).split(X))
            if isinstance(data, pd.DataFrame):
                self.feature_names_ = tuple(data.columns.astype(str))

        self.fold_indices_ = []
        meta_train = np.full((len(labels), len(self.base_models)), np.nan, dtype=float)
        for model_position, (name, prototype) in enumerate(self.base_models):
            for raw_train_idx, raw_validation_idx in split_iterator:
                train_idx = np.asarray(raw_train_idx, dtype=int)
                validation_idx = np.asarray(raw_validation_idx, dtype=int)
                train_idx = train_idx[eligible[train_idx]]
                validation_idx = validation_idx[eligible[validation_idx]]
                if not len(train_idx) or not len(validation_idx):
                    continue
                model = _clone_model(prototype)
                if isinstance(X, pd.DataFrame):
                    X_train = X.iloc[train_idx]
                    X_validation = X.iloc[validation_idx]
                else:
                    X_train = X[train_idx]
                    X_validation = X[validation_idx]
                _fit(
                    model,
                    X_train,
                    labels[train_idx],
                    None if weights is None else weights[train_idx],
                )
                predictions = np.asarray(model.predict(X_validation), dtype=float)
                if predictions.ndim != 1 or len(predictions) != len(validation_idx):
                    raise ValueError("base model must return one prediction per validation row")
                meta_train[validation_idx, model_position] = predictions
                if model_position == 0:
                    self.fold_indices_.append((train_idx, validation_idx))
            logger.debug("Generated purged OOF meta-feature: %s", name)

        valid_meta = eligible & np.isfinite(meta_train).all(axis=1)
        if not np.any(valid_meta):
            raise ValueError("no rows have complete OOF meta-features")
        meta_weights = None if weights is None else weights[valid_meta]
        _fit(self.meta_model, meta_train[valid_meta], labels[valid_meta], meta_weights)

        self.trained_base_models = []
        final_positions = np.flatnonzero(eligible)
        for _name, prototype in self.base_models:
            model = _clone_model(prototype)
            final_X = X.iloc[final_positions] if isinstance(X, pd.DataFrame) else X[final_positions]
            _fit(
                model,
                final_X,
                labels[final_positions],
                None if weights is None else weights[final_positions],
            )
            self.trained_base_models.append(model)

        self.meta_oof_ = meta_train
        self.valid_mask_ = valid_meta
        self.is_fitted = True
        logger.info("Ensemble trained with %s purged base models", len(self.base_models))
        return self

    def _prediction_features(self, X: np.ndarray | pd.DataFrame) -> Any:
        if isinstance(X, pd.DataFrame) and self.feature_names_ is not None:
            actual = set(X.columns)
            expected = set(self.feature_names_)
            if actual != expected:
                raise ValueError(
                    f"feature schema mismatch: missing={sorted(expected - actual)}, "
                    f"extra={sorted(actual - expected)}"
                )
            return X.loc[:, list(self.feature_names_)]
        return X

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("call fit() before predict()")
        features = self._prediction_features(X)
        meta_X = np.column_stack(
            [model.predict(features) for model in self.trained_base_models]
        )
        return np.asarray(self.meta_model.predict(meta_X))

    def evaluate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        dates: Sequence[Any] | pd.Index | None = None,
    ) -> dict[str, Any]:
        predictions = self.predict(X)
        if dates is not None:
            return evaluate_panel_predictions(y, predictions, dates)
        return evaluate_predictions(y, predictions)

    def feature_importance(self, feature_names: list[str] | None = None) -> pd.DataFrame:
        del feature_names
        if not self.is_fitted:
            raise RuntimeError("call fit() first")
        names = [name for name, _ in self.base_models]
        weights = (
            np.asarray(self.meta_model.coef_)
            if hasattr(self.meta_model, "coef_")
            else np.ones(len(names))
        )
        return pd.DataFrame(
            {"model": names[: len(weights)], "weight": weights}
        ).sort_values("weight", ascending=False)

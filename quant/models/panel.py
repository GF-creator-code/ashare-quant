"""Canonical panel data and leakage-safe date cross-validation utilities."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd


_INDEX_NAMES = ("signal_date", "code")


def _aligned_series(
    values: pd.Series | Sequence[Any] | np.ndarray,
    index: pd.MultiIndex,
    name: str,
) -> pd.Series:
    """Return values aligned to *index* without silently dropping/reordering rows."""
    if isinstance(values, pd.Series):
        if not values.index.is_unique:
            raise ValueError(f"{name} index must be unique")
        missing = index.difference(values.index)
        extra = values.index.difference(index)
        if len(missing) or len(extra):
            raise ValueError(f"{name} index must exactly match the feature index")
        result = values.reindex(index).copy()
    else:
        array = np.asarray(values)
        if array.ndim != 1 or len(array) != len(index):
            raise ValueError(f"{name} must be one-dimensional with {len(index)} rows")
        result = pd.Series(array, index=index)
    result.name = name
    return result


def _datetime_series(
    values: pd.Series | Sequence[Any] | np.ndarray,
    index: pd.MultiIndex,
    name: str,
) -> pd.Series:
    result = _aligned_series(values, index, name)
    try:
        result = pd.Series(pd.to_datetime(result, errors="raise"), index=index, name=name)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain valid dates") from exc
    if result.isna().any():
        raise ValueError(f"{name} must not contain missing dates")
    return result


def _optional_bool_series(
    values: pd.Series | Sequence[Any] | np.ndarray | None,
    index: pd.MultiIndex,
    name: str,
) -> pd.Series | None:
    if values is None:
        return None
    result = _aligned_series(values, index, name)
    if result.isna().any():
        raise ValueError(f"{name} must not contain missing values")
    if not pd.api.types.is_bool_dtype(result.dtype):
        unique = set(result.unique().tolist())
        if not unique.issubset({True, False, 0, 1}):
            raise ValueError(f"{name} must be boolean")
    return result.astype(bool)


class PanelDataset:
    """A canonical cross-sectional training panel.

    Rows are uniquely identified by ``(signal_date, code)``. Feature order is
    preserved exactly as supplied because that order is part of the model
    schema. Labels may be missing (for example at the live edge); such rows are
    retained in the panel but excluded by :attr:`training_mask`.
    """

    def __init__(
        self,
        features: pd.DataFrame,
        labels: pd.Series | Sequence[float] | np.ndarray,
        label_start_date: pd.Series | Sequence[Any] | np.ndarray,
        label_end_date: pd.Series | Sequence[Any] | np.ndarray,
        tradable: pd.Series | Sequence[Any] | np.ndarray | None = None,
        universe: pd.Series | Sequence[Any] | np.ndarray | None = None,
        *,
        feature_columns: Sequence[str] | None = None,
    ) -> None:
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame")
        if not isinstance(features.index, pd.MultiIndex) or features.index.nlevels != 2:
            raise ValueError("features must use a two-level MultiIndex (signal_date, code)")
        if not features.index.is_unique:
            raise ValueError("each (signal_date, code) row must be unique")
        if features.columns.has_duplicates:
            raise ValueError("feature column names must be unique")
        if any(not isinstance(column, str) or not column for column in features.columns):
            raise ValueError("feature column names must be non-empty strings")

        if feature_columns is None:
            ordered_features = tuple(features.columns)
        else:
            ordered_features = tuple(feature_columns)
            if len(set(ordered_features)) != len(ordered_features):
                raise ValueError("feature_columns must be unique")
            missing = set(ordered_features).difference(features.columns)
            extra = set(features.columns).difference(ordered_features)
            if missing or extra:
                raise ValueError(
                    f"feature_columns must exactly match features; missing={sorted(missing)}, "
                    f"extra={sorted(extra)}"
                )

        if not ordered_features:
            raise ValueError("at least one feature column is required")

        signal_dates = pd.to_datetime(features.index.get_level_values(0), errors="coerce")
        codes = features.index.get_level_values(1)
        if signal_dates.isna().any():
            raise ValueError("signal_date must contain valid, non-missing dates")
        if pd.isna(codes).any():
            raise ValueError("code must not contain missing values")

        canonical_index = pd.MultiIndex.from_arrays(
            [signal_dates, codes], names=list(_INDEX_NAMES)
        )
        if not canonical_index.is_unique:
            raise ValueError("each normalized (signal_date, code) row must be unique")

        canonical_features = features.loc[:, list(ordered_features)].copy()
        canonical_features.index = canonical_index

        # Align Series against the caller's original index first, then install
        # the normalized index so timezone/date normalization cannot misalign it.
        original_index = features.index
        label_series = _aligned_series(labels, original_index, "label")
        start_series = _datetime_series(label_start_date, original_index, "label_start_date")
        end_series = _datetime_series(label_end_date, original_index, "label_end_date")
        tradable_series = _optional_bool_series(tradable, original_index, "tradable")
        universe_series = _optional_bool_series(universe, original_index, "universe")

        for series in (label_series, start_series, end_series, tradable_series, universe_series):
            if series is not None:
                series.index = canonical_index

        invalid_horizon = end_series < start_series
        if invalid_horizon.any():
            count = int(invalid_horizon.sum())
            raise ValueError(f"label_end_date must be >= label_start_date ({count} invalid rows)")

        self._features = canonical_features
        self._labels = label_series
        self._label_start_date = start_series
        self._label_end_date = end_series
        self._tradable = tradable_series
        self._universe = universe_series
        self._feature_names = ordered_features

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        feature_columns: Sequence[str],
        *,
        label_column: str = "label",
        label_start_column: str = "label_start_date",
        label_end_column: str = "label_end_date",
        tradable_column: str | None = "tradable",
        universe_column: str | None = "universe",
    ) -> "PanelDataset":
        """Build a panel from one DataFrame with explicit feature columns."""
        required = {label_column, label_start_column, label_end_column, *feature_columns}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"panel frame is missing columns: {sorted(missing)}")
        tradable = frame[tradable_column] if tradable_column in frame.columns else None
        universe = frame[universe_column] if universe_column in frame.columns else None
        return cls(
            frame.loc[:, list(feature_columns)],
            frame[label_column],
            frame[label_start_column],
            frame[label_end_column],
            tradable=tradable,
            universe=universe,
            feature_columns=feature_columns,
        )

    @property
    def index(self) -> pd.MultiIndex:
        return self._features.index

    @property
    def features(self) -> pd.DataFrame:
        return self._features

    @property
    def labels(self) -> pd.Series:
        return self._labels

    @property
    def label_start_date(self) -> pd.Series:
        return self._label_start_date

    @property
    def label_end_date(self) -> pd.Series:
        return self._label_end_date

    @property
    def tradable(self) -> pd.Series | None:
        return self._tradable

    @property
    def universe(self) -> pd.Series | None:
        return self._universe

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def dtypes(self) -> dict[str, str]:
        return {name: str(dtype) for name, dtype in self._features.dtypes.items()}

    @property
    def signal_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.index.get_level_values("signal_date"))

    @property
    def codes(self) -> pd.Index:
        return self.index.get_level_values("code")

    @property
    def unique_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.signal_dates.unique()).sort_values()

    @property
    def X(self) -> np.ndarray:
        return self._features.to_numpy()

    @property
    def y(self) -> np.ndarray:
        return self._labels.to_numpy()

    @property
    def training_mask(self) -> np.ndarray:
        mask = self._labels.notna().to_numpy()
        if self._tradable is not None:
            mask &= self._tradable.to_numpy(dtype=bool)
        if self._universe is not None:
            mask &= self._universe.to_numpy(dtype=bool)
        return mask

    def __len__(self) -> int:
        return len(self._features)

    def take(self, positions: Sequence[int] | np.ndarray) -> "PanelDataset":
        positions = np.asarray(positions, dtype=int)
        return PanelDataset(
            self._features.iloc[positions],
            self._labels.iloc[positions],
            self._label_start_date.iloc[positions],
            self._label_end_date.iloc[positions],
            tradable=None if self._tradable is None else self._tradable.iloc[positions],
            universe=None if self._universe is None else self._universe.iloc[positions],
            feature_columns=self._feature_names,
        )

    def to_frame(self) -> pd.DataFrame:
        frame = self._features.copy()
        frame["label"] = self._labels
        frame["label_start_date"] = self._label_start_date
        frame["label_end_date"] = self._label_end_date
        if self._tradable is not None:
            frame["tradable"] = self._tradable
        if self._universe is not None:
            frame["universe"] = self._universe
        return frame


class PurgedGroupWalkForward:
    """Expanding walk-forward CV over date groups with label purging.

    ``execution_embargo`` is the number of observed signal-date groups between
    the end of the candidate training window and validation. Purging is then
    applied conservatively by date: if any row on a training signal date has a
    label ending on or after validation starts, that whole signal-date group is
    omitted.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        validation_size: int | None = None,
        min_train_dates: int | None = None,
        execution_embargo: int = 0,
        embargo: int | None = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError("n_splits must be at least 1")
        if validation_size is not None and validation_size < 1:
            raise ValueError("validation_size must be at least 1")
        if min_train_dates is not None and min_train_dates < 1:
            raise ValueError("min_train_dates must be at least 1")
        if embargo is not None:
            if execution_embargo != 0 and execution_embargo != embargo:
                raise ValueError("specify only one of execution_embargo and embargo")
            execution_embargo = embargo
        if not isinstance(execution_embargo, (int, np.integer)) or execution_embargo < 0:
            raise ValueError("execution_embargo must be a non-negative integer")
        self.n_splits = int(n_splits)
        self.validation_size = validation_size
        self.min_train_dates = min_train_dates
        self.execution_embargo = int(execution_embargo)

    def get_n_splits(self, *_args: Any, **_kwargs: Any) -> int:
        return self.n_splits

    def _validation_windows(self, n_dates: int) -> list[tuple[int, int]]:
        validation_size = self.validation_size or n_dates // (self.n_splits + 1)
        if validation_size < 1:
            raise ValueError("not enough unique dates for the requested folds")

        first_validation = n_dates - self.n_splits * validation_size
        if self.min_train_dates is not None:
            first_validation = max(first_validation, self.min_train_dates + self.execution_embargo)

        windows = [
            (first_validation + fold * validation_size,
             first_validation + (fold + 1) * validation_size)
            for fold in range(self.n_splits)
        ]
        if first_validation <= self.execution_embargo or windows[-1][1] > n_dates:
            raise ValueError("not enough unique dates for training, embargo, and validation folds")
        return windows

    def split(
        self,
        panel: PanelDataset | pd.DataFrame | np.ndarray,
        y: Any = None,
        *,
        dates: Sequence[Any] | pd.Index | None = None,
        label_end_dates: Sequence[Any] | pd.Series | None = None,
        groups: Sequence[Any] | pd.Index | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield positional train/validation indices.

        A :class:`PanelDataset` carries all required grouping and label interval
        data. The explicit ``dates``/``label_end_dates`` form exists for
        adapters; unlike ordinary array CV, it still requires leakage metadata.
        """
        if isinstance(panel, PanelDataset):
            row_dates = panel.signal_dates
            row_label_ends = pd.DatetimeIndex(panel.label_end_date.to_numpy())
            n_rows = len(panel)
        else:
            if dates is None:
                dates = groups
            if dates is None or label_end_dates is None:
                raise TypeError(
                    "array/DataFrame splitting requires dates and label_end_dates; "
                    "prefer PanelDataset"
                )
            n_rows = len(panel)
            if len(dates) != n_rows or len(label_end_dates) != n_rows:
                raise ValueError("dates and label_end_dates must match the number of rows")
            row_dates = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise"))
            row_label_ends = pd.DatetimeIndex(pd.to_datetime(label_end_dates, errors="raise"))

        if row_dates.hasnans or row_label_ends.hasnans:
            raise ValueError("dates and label_end_dates must not contain missing values")
        unique_dates = pd.DatetimeIndex(row_dates.unique()).sort_values()
        positions = np.arange(n_rows)

        for val_start_pos, val_end_pos in self._validation_windows(len(unique_dates)):
            validation_dates = unique_dates[val_start_pos:val_end_pos]
            validation_start = validation_dates[0]
            candidate_end = val_start_pos - self.execution_embargo
            candidate_dates = unique_dates[:candidate_end]

            candidate_mask = row_dates.isin(candidate_dates)
            leaking_dates = pd.DatetimeIndex(
                row_dates[candidate_mask & (row_label_ends >= validation_start)].unique()
            )
            train_mask = candidate_mask & ~row_dates.isin(leaking_dates)
            validation_mask = row_dates.isin(validation_dates)

            train_idx = positions[train_mask]
            validation_idx = positions[validation_mask]
            if not len(train_idx):
                raise ValueError(
                    f"purging removed all training rows before validation {validation_start}"
                )
            yield train_idx, validation_idx

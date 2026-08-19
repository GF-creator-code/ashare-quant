"""Safe rolling model updates, drift monitoring, and data-window management.

Updates deliberately use a newly fitted candidate instead of calling
``LGBMRegressor.refit`` (which the sklearn wrapper does not provide).  The
active artifact is backed up before training, the candidate can be evaluated
on a shadow block, and promotion uses an atomic file replacement.
"""

from __future__ import annotations

import copy
import inspect
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from quant.core.config import get_config
from quant.core.logging import get_logger

logger = get_logger(__name__)
cfg = get_config()

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:  # pragma: no cover - optional dependency
    LGBMRegressor = Any  # type: ignore[misc,assignment]
    HAS_LGBM = False


def _rank_ic(y_true: np.ndarray, y_pred: np.ndarray, min_samples: int = 2) -> float:
    from scipy.stats import spearmanr

    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if mask.sum() < min_samples:
        return float("nan")
    ic, _ = spearmanr(yt[mask], yp[mask])
    return float(ic) if np.isfinite(ic) else float("nan")


class DriftDetector:
    """Monitor rank IC, using per-date cross-sectional IC when dates exist."""

    def __init__(
        self,
        window: int = 20,
        ic_warning: float = 0.01,
        ic_drift: float = 0.0,
        slope_threshold: float = -0.0005,
        min_cross_section: int = 2,
    ):
        if window < 1:
            raise ValueError("window must be positive")
        self.window = window
        self.ic_warning = ic_warning
        self.ic_drift = ic_drift
        self.slope_threshold = slope_threshold
        self.min_cross_section = min_cross_section
        self.ic_history: list[float] = []
        self.history_records: list[dict] = []

    def _append(self, ic: float, date: Optional[Any] = None) -> None:
        self.ic_history.append(float(ic))
        self.history_records.append(
            {
                "date": None if date is None else str(date),
                "ic": float(ic),
            }
        )

    def update(
        self,
        y_true: np.ndarray | Sequence[float],
        y_pred: np.ndarray | Sequence[float],
        *,
        dates: Optional[Sequence[Any]] = None,
        codes: Optional[Sequence[Any]] = None,
    ) -> dict:
        """Append one aggregate IC or one cross-sectional IC per supplied date."""
        yt = np.asarray(y_true, dtype=float).reshape(-1)
        yp = np.asarray(y_pred, dtype=float).reshape(-1)
        if yt.shape != yp.shape:
            raise ValueError("y_true and y_pred must have the same shape")

        date_ics: list[dict] = []
        if dates is not None:
            date_values = np.asarray(dates).reshape(-1)
            if date_values.shape != yt.shape:
                raise ValueError("dates must have the same length as y_true")
            code_values = None
            if codes is not None:
                code_values = np.asarray(codes).reshape(-1)
                if code_values.shape != yt.shape:
                    raise ValueError("codes must have the same length as y_true")

            frame = pd.DataFrame(
                {
                    "date": date_values,
                    "y_true": yt,
                    "y_pred": yp,
                    "_order": np.arange(len(yt)),
                }
            )
            if code_values is not None:
                frame["code"] = code_values
            frame = frame.dropna(subset=["date", "y_true", "y_pred"])
            for date, group in frame.groupby("date", sort=True):
                if code_values is not None:
                    # A date/code pair is one cross-sectional observation.  Keep
                    # the last occurrence if a feed contains duplicates.
                    group = group.sort_values("_order").drop_duplicates("code", keep="last")
                ic = _rank_ic(
                    group["y_true"].to_numpy(),
                    group["y_pred"].to_numpy(),
                    min_samples=self.min_cross_section,
                )
                if np.isfinite(ic):
                    self._append(ic, date)
                    date_ics.append({"date": str(date), "ic": round(ic, 6)})
        else:
            if codes is not None:
                raise ValueError("codes can only be used together with dates")
            ic = _rank_ic(yt, yp, min_samples=max(2, self.min_cross_section))
            if np.isfinite(ic):
                self._append(ic)
                date_ics.append({"date": None, "ic": round(ic, 6)})

        if not date_ics:
            return {
                "status": "INSUFFICIENT_DATA",
                "current_ic": np.nan,
                "history_len": len(self.ic_history),
                "date_ics": [],
            }

        current_ic = float(date_ics[-1]["ic"])
        result: dict[str, Any] = {
            "current_ic": round(current_ic, 4),
            "history_len": len(self.ic_history),
            "observations_added": len(date_ics),
            "date_ics": date_ics,
            "status": "HEALTHY",
            "recommendation": "none",
        }
        if len(self.ic_history) < self.window:
            return result

        recent = np.asarray(self.ic_history[-self.window :], dtype=float)
        rolling_mean = float(np.mean(recent))
        result["rolling_mean"] = round(rolling_mean, 4)
        result["rolling_std"] = round(float(np.std(recent)), 4)
        if len(recent) >= 2:
            slope = float(np.polyfit(np.arange(len(recent)), recent, 1)[0])
        else:
            slope = 0.0
        result["slope"] = round(slope, 6)

        if rolling_mean < self.ic_drift:
            result["status"] = "DRIFT"
            result["recommendation"] = "full_retrain"
        elif rolling_mean < self.ic_warning:
            result["status"] = "WARNING"
            result["recommendation"] = "rolling_retrain"
        elif slope < self.slope_threshold:
            result["status"] = "DECLINING"
            result["recommendation"] = "full_retrain_soon"
        return result

    def to_dict(self) -> dict:
        return {
            "window": self.window,
            "ic_warning": self.ic_warning,
            "ic_drift": self.ic_drift,
            "slope_threshold": self.slope_threshold,
            "min_cross_section": self.min_cross_section,
            "ic_history": list(self.ic_history),
            "history_records": copy.deepcopy(self.history_records),
        }

    def restore_history(
        self,
        ic_history: Optional[Sequence[float]],
        history_records: Optional[Sequence[dict]] = None,
    ) -> None:
        self.ic_history = [float(value) for value in (ic_history or [])]
        if history_records is None:
            self.history_records = [
                {"date": None, "ic": value} for value in self.ic_history
            ]
        else:
            self.history_records = [dict(record) for record in history_records]

    def plot_history(self) -> None:
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(self.ic_history, color="blue", alpha=0.7, label="IC")
            ax.axhline(self.ic_warning, color="orange", linestyle="--", label="Warning")
            ax.axhline(self.ic_drift, color="red", linestyle="--", label="Drift")
            ax.axhline(0, color="gray", alpha=0.5)
            ax.set(xlabel="Period", ylabel="Rank IC", title="Model IC Drift Monitor")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
        except ImportError:  # pragma: no cover - optional dependency
            logger.warning("matplotlib is not installed")


class SlidingWindowManager:
    """Filter observations by calendar age, sample count, and decay weight."""

    def __init__(
        self,
        max_samples: int = 10000,
        window_days: int = 504,
        decay_half_life: int = 252,
    ):
        if max_samples < 1 or window_days < 1 or decay_half_life <= 0:
            raise ValueError("window parameters must be positive")
        self.max_samples = max_samples
        self.window_days = window_days
        self.decay_half_life = decay_half_life

    @staticmethod
    def _take_rows(values: Any, indices: np.ndarray) -> Any:
        if hasattr(values, "iloc"):
            return values.iloc[indices]
        return np.asarray(values)[indices]

    def filter_window(
        self,
        X: Any,
        y: Any,
        dates: Optional[Sequence[Any]] = None,
    ) -> tuple[Any, Any, Optional[np.ndarray]]:
        """Return rows within the latest calendar window and sample cap.

        With dates, the latest ``window_days`` calendar days are retained even
        when the input has fewer than ``max_samples`` rows.  Rows are returned in
        chronological order and weights decay according to actual calendar age.
        """
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        n = len(y)
        if n == 0:
            return X, y, np.asarray([], dtype=float) if dates is not None else None

        if dates is None:
            start = max(0, n - self.max_samples)
            indices = np.arange(start, n)
            X_out = self._take_rows(X, indices)
            y_out = self._take_rows(y, indices)
            if start == 0:
                return X_out, y_out, None
            ages = np.arange(len(indices) - 1, -1, -1, dtype=float)
        else:
            raw_dates = np.asarray(dates).reshape(-1)
            if len(raw_dates) != n:
                raise ValueError("dates must have the same number of rows as y")
            parsed = pd.to_datetime(raw_dates, errors="coerce")
            if pd.isna(parsed).any():
                raise ValueError("dates contain invalid values")
            latest = parsed.max()
            cutoff = latest - pd.Timedelta(days=self.window_days - 1)
            eligible = np.flatnonzero(parsed >= cutoff)
            # Stable chronological ordering ensures the sample cap retains the
            # newest rows even if the caller's input is not sorted.
            order = np.argsort(parsed[eligible], kind="stable")
            indices = eligible[order]
            if len(indices) > self.max_samples:
                indices = indices[-self.max_samples :]
            X_out = self._take_rows(X, indices)
            y_out = self._take_rows(y, indices)
            ages = np.asarray((latest - parsed[indices]).days, dtype=float)

        weights = np.power(0.5, ages / self.decay_half_life)
        if len(weights):
            weights = weights / weights.sum() * len(weights)
        return X_out, y_out, weights

    def resample_balanced(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_bins: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        bins = np.percentile(y, np.linspace(0, 100, n_bins + 1))
        bin_indices = np.clip(np.digitize(y, bins) - 1, 0, n_bins - 1)
        min_bin_size = min(np.sum(bin_indices == i) for i in range(n_bins))
        if min_bin_size < 10:
            return X, y
        indices: list[int] = []
        for i in range(n_bins):
            candidates = np.where(bin_indices == i)[0]
            indices.extend(np.random.choice(candidates, min_bin_size, replace=False))
        selected = np.asarray(sorted(indices))
        return X[selected], y[selected]


class IncrementalTrainer:
    """Manage generic sklearn-style models with safe rolling full retraining."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        backup_dir: Optional[str | Path] = None,
        max_versions: int = 10,
        refit_window_days: int = 252,
        full_retrain_days: int = 1260,
        drift_window: int = 20,
        *,
        model_factory: Optional[Callable[..., Any]] = None,
        min_train_samples: int = 20,
        feature_schema: Optional[Sequence[str]] = None,
    ):
        self.model_path = Path(model_path) if model_path else cfg.models_dir / "lgbm_latest.pkl"
        self.backup_dir = Path(backup_dir) if backup_dir else cfg.models_dir / "versions"
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        self.max_versions = max_versions
        self.refit_window_days = refit_window_days
        self.full_retrain_days = full_retrain_days
        self.model_factory = model_factory
        self.min_train_samples = min_train_samples
        self.model: Optional[Any] = None
        self.drift_detector = DriftDetector(window=drift_window)
        self.metadata: dict[str, Any] = {
            "version": 0,
            "last_refit": None,
            "last_full_train": None,
            "refit_count": 0,
            "full_train_count": 0,
            "drift_events": [],
            "drift_history": [],
            "drift_history_records": [],
            "feature_schema": list(feature_schema) if feature_schema is not None else None,
            "feature_count": len(feature_schema) if feature_schema is not None else None,
            "update_strategy": "rolling_full_retrain",
        }
        self._load_model()

    def _load_model(self) -> None:
        import joblib

        if not self.model_path.exists():
            logger.info("No existing model; call full_retrain() first")
            return
        data = joblib.load(str(self.model_path))
        if isinstance(data, dict) and "model" in data:
            self.model = data.get("model")
            loaded_metadata = data.get("metadata") or {}
            self.metadata.update(loaded_metadata)
        else:
            self.model = data
        if self.metadata.get("feature_count") is None and self.model is not None:
            count = getattr(self.model, "n_features_in_", None)
            if count is not None:
                self.metadata["feature_count"] = int(count)
        self.drift_detector.restore_history(
            self.metadata.get("drift_history"),
            self.metadata.get("drift_history_records"),
        )
        logger.info("Loaded model v%s", self.metadata.get("version", 0))

    def _sync_drift_metadata(self) -> None:
        self.metadata["drift_history"] = list(self.drift_detector.ic_history)
        self.metadata["drift_history_records"] = copy.deepcopy(
            self.drift_detector.history_records
        )

    def _package(self) -> dict:
        self._sync_drift_metadata()
        return {"model": self.model, "metadata": self.metadata}

    def _save_model(self) -> None:
        """Atomically replace the active artifact with model and metadata."""
        import joblib

        temp_path = self.model_path.with_name(
            f".{self.model_path.name}.{os.getpid()}.tmp"
        )
        try:
            joblib.dump(self._package(), str(temp_path))
            os.replace(temp_path, self.model_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
        logger.info("Saved model v%s", self.metadata.get("version", 0))

    def _backup_pre_update(self) -> Optional[Path]:
        """Back up the current on-disk artifact before any candidate is fitted."""
        import joblib

        if not self.model_path.exists() and self.model is None:
            return None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        version = int(self.metadata.get("version", 0))
        backup_path = self.backup_dir / f"lgbm_v{version:04d}_{timestamp}.pkl"
        if self.model_path.exists():
            shutil.copy2(self.model_path, backup_path)
        else:
            joblib.dump(self._package(), str(backup_path))
        self._prune_backups()
        return backup_path

    # Backward-compatible private name, now with correct pre-update semantics.
    def _backup(self) -> Optional[Path]:
        return self._backup_pre_update()

    def _prune_backups(self) -> None:
        backups = sorted(self.backup_dir.glob("lgbm_v*.pkl"))
        for old in backups[: max(0, len(backups) - self.max_versions)]:
            old.unlink()

    @staticmethod
    def _feature_names(X: Any, feature_names: Optional[Sequence[str]]) -> Optional[list[str]]:
        if isinstance(X, pd.DataFrame):
            actual = [str(column) for column in X.columns]
            if feature_names is not None and actual != [str(name) for name in feature_names]:
                raise ValueError("feature_names do not match DataFrame column order")
            return actual
        return [str(name) for name in feature_names] if feature_names is not None else None

    @staticmethod
    def _feature_count(X: Any) -> int:
        shape = np.shape(X)
        if len(shape) != 2:
            raise ValueError("X must be a two-dimensional feature matrix")
        return int(shape[1])

    def validate_feature_schema(
        self,
        X: Any,
        feature_names: Optional[Sequence[str]] = None,
        *,
        establish: bool = False,
    ) -> bool:
        """Reject changed feature counts, names, or column order."""
        count = self._feature_count(X)
        names = self._feature_names(X, feature_names)
        expected_count = self.metadata.get("feature_count")
        expected_names = self.metadata.get("feature_schema")

        if expected_count is None:
            if establish:
                self.metadata["feature_count"] = count
            elif self.model is not None:
                inferred = getattr(self.model, "n_features_in_", None)
                if inferred is not None and int(inferred) != count:
                    raise ValueError(
                        f"Feature count mismatch: expected {int(inferred)}, got {count}"
                    )
        elif int(expected_count) != count:
            raise ValueError(f"Feature count mismatch: expected {expected_count}, got {count}")

        if expected_names is None:
            if establish and names is not None:
                self.metadata["feature_schema"] = names
        elif names is None:
            if feature_names is None and not isinstance(X, pd.DataFrame):
                # Count validation is the strongest possible check for unnamed arrays.
                return True
        elif list(expected_names) != names:
            raise ValueError(
                f"Feature schema mismatch: expected {list(expected_names)}, got {names}"
            )
        return True

    @staticmethod
    def _row_subset(X: Any, mask: np.ndarray) -> Any:
        if hasattr(X, "iloc"):
            return X.iloc[np.flatnonzero(mask)]
        return np.asarray(X)[mask]

    def _clean_training_data(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[np.ndarray] = None,
    ) -> tuple[Any, np.ndarray, Optional[np.ndarray]]:
        labels = np.asarray(y, dtype=float).reshape(-1)
        if len(X) != len(labels):
            raise ValueError("X and y must have the same number of rows")
        mask = np.isfinite(labels)
        clean_X = self._row_subset(X, mask)
        clean_y = labels[mask]
        clean_weight = None
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=float).reshape(-1)
            if len(weights) != len(labels):
                raise ValueError("sample_weight must have the same length as y")
            clean_weight = weights[mask]
        return clean_X, clean_y, clean_weight

    def _make_candidate(self, params: Optional[dict] = None) -> Any:
        params = dict(params or {})
        if self.model_factory is not None:
            try:
                return self.model_factory(**params)
            except TypeError:
                candidate = self.model_factory()
                if params and hasattr(candidate, "set_params"):
                    candidate.set_params(**params)
                return candidate

        if self.model is not None:
            try:
                from sklearn.base import clone

                candidate = clone(self.model)
            except Exception:
                candidate = copy.deepcopy(self.model)
            if params:
                if not hasattr(candidate, "set_params"):
                    raise TypeError("Candidate model does not support parameter updates")
                candidate.set_params(**params)
            return candidate

        if HAS_LGBM:
            defaults = {
                "n_estimators": 300,
                "learning_rate": 0.03,
                "num_leaves": 31,
                "subsample": 0.7,
                "colsample_bytree": 0.7,
                "reg_alpha": 0.1,
                "reg_lambda": 0.1,
                "random_state": 42,
                "n_jobs": 4,
                "verbosity": -1,
            }
            defaults.update(params)
            return LGBMRegressor(**defaults)
        raise RuntimeError("No model or model_factory is available for retraining")

    @staticmethod
    def _fit_candidate(
        candidate: Any,
        X: Any,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray],
    ) -> Any:
        if not callable(getattr(candidate, "fit", None)):
            raise TypeError("Candidate model must implement fit(X, y)")
        fit_kwargs: dict[str, Any] = {}
        if sample_weight is not None:
            try:
                signature = inspect.signature(candidate.fit)
                accepts_weight = "sample_weight" in signature.parameters or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in signature.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_weight = False
            if accepts_weight:
                fit_kwargs["sample_weight"] = sample_weight
        candidate.fit(X, y, **fit_kwargs)
        return candidate

    @staticmethod
    def _validation_metrics(model: Any, X: Any, y: Any) -> dict[str, float]:
        labels = np.asarray(y, dtype=float).reshape(-1)
        predictions = np.asarray(model.predict(X), dtype=float).reshape(-1)
        if predictions.shape != labels.shape:
            raise ValueError("Model predictions do not match shadow labels")
        mask = np.isfinite(labels) & np.isfinite(predictions)
        if not mask.any():
            return {"ic": float("nan"), "rmse": float("nan"), "mae": float("nan")}
        errors = labels[mask] - predictions[mask]
        return {
            "ic": _rank_ic(labels[mask], predictions[mask]),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "mae": float(np.mean(np.abs(errors))),
        }

    @staticmethod
    def _check_shadow_thresholds(
        candidate: dict[str, float],
        incumbent: Optional[dict[str, float]],
        thresholds: Optional[dict[str, float]],
    ) -> list[str]:
        if not thresholds:
            return []
        failures: list[str] = []

        def finite(metric: str) -> bool:
            return np.isfinite(candidate.get(metric, float("nan")))

        min_ic = thresholds.get("min_ic", thresholds.get("min_candidate_ic"))
        if min_ic is not None and (not finite("ic") or candidate["ic"] < min_ic):
            failures.append(f"candidate ic {candidate['ic']:.6g} < {min_ic}")
        max_rmse = thresholds.get("max_rmse", thresholds.get("max_candidate_rmse"))
        if max_rmse is not None and (not finite("rmse") or candidate["rmse"] > max_rmse):
            failures.append(f"candidate rmse {candidate['rmse']:.6g} > {max_rmse}")
        max_mae = thresholds.get("max_mae", thresholds.get("max_candidate_mae"))
        if max_mae is not None and (not finite("mae") or candidate["mae"] > max_mae):
            failures.append(f"candidate mae {candidate['mae']:.6g} > {max_mae}")

        if incumbent is not None:
            min_improvement = thresholds.get("min_ic_improvement")
            if min_improvement is not None and (
                not finite("ic")
                or not np.isfinite(incumbent["ic"])
                or candidate["ic"] - incumbent["ic"] < min_improvement
            ):
                failures.append("candidate IC improvement is below threshold")
            max_ic_drop = thresholds.get("max_ic_drop")
            if max_ic_drop is not None and (
                not finite("ic")
                or not np.isfinite(incumbent["ic"])
                or incumbent["ic"] - candidate["ic"] > max_ic_drop
            ):
                failures.append("candidate IC drop exceeds threshold")
            max_rmse_increase = thresholds.get("max_rmse_increase")
            if max_rmse_increase is not None and (
                not finite("rmse")
                or not np.isfinite(incumbent["rmse"])
                or candidate["rmse"] - incumbent["rmse"] > max_rmse_increase
            ):
                failures.append("candidate RMSE increase exceeds threshold")
            max_rmse_ratio = thresholds.get("max_rmse_ratio")
            if max_rmse_ratio is not None and (
                not finite("rmse")
                or not np.isfinite(incumbent["rmse"])
                or incumbent["rmse"] <= 0
                or candidate["rmse"] / incumbent["rmse"] > max_rmse_ratio
            ):
                failures.append("candidate RMSE ratio exceeds threshold")
        return failures

    def _restore_artifact(self, backup_path: Optional[Path], existed: bool) -> None:
        if backup_path is not None and backup_path.exists():
            shutil.copy2(backup_path, self.model_path)
        elif not existed and self.model_path.exists():
            self.model_path.unlink()

    def _promote_candidate(
        self,
        candidate: Any,
        backup_path: Optional[Path],
        *,
        operation: str,
        feature_count: int,
        feature_schema: Optional[Sequence[str]],
    ) -> None:
        old_model = self.model
        old_metadata = copy.deepcopy(self.metadata)
        artifact_existed = backup_path is not None or self.model_path.exists()
        self.model = candidate
        self.metadata["feature_count"] = feature_count
        if feature_schema is not None:
            self.metadata["feature_schema"] = list(feature_schema)
        self.metadata["version"] = int(self.metadata.get("version", 0)) + 1
        now = datetime.now().isoformat()
        if operation == "full_train":
            self.metadata["last_full_train"] = now
            self.metadata["full_train_count"] = int(
                self.metadata.get("full_train_count", 0)
            ) + 1
        else:
            self.metadata["last_refit"] = now
            self.metadata["refit_count"] = int(self.metadata.get("refit_count", 0)) + 1
        try:
            self._save_model()
        except Exception:
            self.model = old_model
            self.metadata = old_metadata
            self._restore_artifact(backup_path, artifact_existed)
            raise

    def candidate_update(
        self,
        X_train: Any,
        y_train: Any,
        X_shadow: Optional[Any] = None,
        y_shadow: Optional[Any] = None,
        *,
        params: Optional[dict] = None,
        thresholds: Optional[dict[str, float]] = None,
        shadow_thresholds: Optional[dict[str, float]] = None,
        sample_weight: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        force: bool = False,
        operation: str = "refit",
    ) -> dict:
        """Fit a shadow candidate and atomically promote it if thresholds pass."""
        if shadow_thresholds is not None:
            if thresholds is not None:
                raise ValueError("Use thresholds or shadow_thresholds, not both")
            thresholds = shadow_thresholds
        if (X_shadow is None) != (y_shadow is None):
            raise ValueError("X_shadow and y_shadow must be supplied together")
        if thresholds and X_shadow is None:
            raise ValueError("Shadow data are required when thresholds are configured")

        training_feature_count = self._feature_count(X_train)
        training_feature_schema = self._feature_names(X_train, feature_names)
        self.validate_feature_schema(X_train, feature_names, establish=False)
        clean_X, clean_y, clean_weights = self._clean_training_data(
            X_train, y_train, sample_weight
        )
        if len(clean_y) < self.min_train_samples and not force:
            return {
                "status": "skipped",
                "reason": f"insufficient data ({len(clean_y)} < {self.min_train_samples})",
                "samples": len(clean_y),
            }
        if len(clean_y) < 2:
            return {"status": "error", "reason": "at least two valid samples are required"}

        if X_shadow is not None:
            self.validate_feature_schema(X_shadow, feature_names)
            if len(X_shadow) != len(y_shadow):
                raise ValueError("X_shadow and y_shadow must have the same number of rows")

        # This occurs before candidate construction/fit: even estimators with
        # surprising mutation behaviour cannot destroy the only active artifact.
        backup_path = self._backup_pre_update()
        try:
            candidate = self._make_candidate(params)
            candidate = self._fit_candidate(candidate, clean_X, clean_y, clean_weights)
            candidate_metrics = None
            incumbent_metrics = None
            failures: list[str] = []
            if X_shadow is not None:
                candidate_metrics = self._validation_metrics(candidate, X_shadow, y_shadow)
                if self.model is not None:
                    incumbent_metrics = self._validation_metrics(self.model, X_shadow, y_shadow)
                failures = self._check_shadow_thresholds(
                    candidate_metrics, incumbent_metrics, thresholds
                )
            if failures:
                return {
                    "status": "rejected",
                    "reason": "; ".join(failures),
                    "samples": len(clean_y),
                    "candidate_metrics": candidate_metrics,
                    "incumbent_metrics": incumbent_metrics,
                    "backup": str(backup_path) if backup_path else None,
                }

            self._promote_candidate(
                candidate,
                backup_path,
                operation=operation,
                feature_count=training_feature_count,
                feature_schema=training_feature_schema,
            )
            return {
                "status": "success",
                "version": self.metadata["version"],
                "samples": len(clean_y),
                "strategy": "rolling_full_retrain",
                "candidate_metrics": candidate_metrics,
                "incumbent_metrics": incumbent_metrics,
                "backup": str(backup_path) if backup_path else None,
            }
        except Exception as exc:
            logger.exception("Candidate update failed")
            return {
                "status": "error",
                "reason": str(exc),
                "backup": str(backup_path) if backup_path else None,
            }

    def incremental_update(
        self,
        X_new: Any,
        y_new: Any,
        force: bool = False,
        *,
        dates: Optional[Sequence[Any]] = None,
        feature_names: Optional[Sequence[str]] = None,
        X_shadow: Optional[Any] = None,
        y_shadow: Optional[Any] = None,
        thresholds: Optional[dict[str, float]] = None,
        shadow_thresholds: Optional[dict[str, float]] = None,
        params: Optional[dict] = None,
    ) -> dict:
        """Retrain a fresh candidate on the supplied recent rolling window."""
        if self.model is None:
            return {"status": "error", "reason": "no existing model; call full_retrain()"}
        manager = SlidingWindowManager(
            max_samples=max(len(y_new), 1),
            window_days=self.refit_window_days,
            decay_half_life=max(1, self.refit_window_days // 2),
        )
        window_X, window_y, weights = manager.filter_window(X_new, y_new, dates)
        return self.candidate_update(
            window_X,
            window_y,
            X_shadow,
            y_shadow,
            params=params,
            thresholds=thresholds,
            shadow_thresholds=shadow_thresholds,
            sample_weight=weights,
            feature_names=feature_names,
            force=force,
            operation="refit",
        )

    def full_retrain(
        self,
        X: Any,
        y: Any,
        params: Optional[dict] = None,
        *,
        dates: Optional[Sequence[Any]] = None,
        feature_names: Optional[Sequence[str]] = None,
        X_shadow: Optional[Any] = None,
        y_shadow: Optional[Any] = None,
        thresholds: Optional[dict[str, float]] = None,
        force: bool = False,
    ) -> dict:
        manager = SlidingWindowManager(
            max_samples=max(len(y), 1),
            window_days=self.full_retrain_days,
            decay_half_life=max(1, self.full_retrain_days // 2),
        )
        window_X, window_y, weights = manager.filter_window(X, y, dates)
        start = datetime.now()
        result = self.candidate_update(
            window_X,
            window_y,
            X_shadow,
            y_shadow,
            params=params,
            thresholds=thresholds,
            sample_weight=weights,
            feature_names=feature_names,
            force=force,
            operation="full_train",
        )
        if result.get("status") == "success":
            result["training_time_seconds"] = round(
                (datetime.now() - start).total_seconds(), 3
            )
            result["last_full_train"] = self.metadata["last_full_train"]
        return result

    def check_drift(
        self,
        X: Any,
        y: Any,
        *,
        dates: Optional[Sequence[Any]] = None,
        codes: Optional[Sequence[Any]] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> dict:
        if self.model is None:
            return {"status": "NO_MODEL", "recommendation": "full_retrain"}
        self.validate_feature_schema(X, feature_names)
        predictions = self.model.predict(X)
        result = self.drift_detector.update(
            y, predictions, dates=dates, codes=codes
        )
        self._sync_drift_metadata()
        if result["status"] in ("DRIFT", "WARNING", "DECLINING"):
            self.metadata.setdefault("drift_events", []).append(
                {
                    "date": datetime.now().isoformat(),
                    "status": result["status"],
                    "ic": result.get("current_ic"),
                }
            )
        # Persist every valid IC, not only alerts, so process restarts preserve
        # enough history to calculate the next rolling status.
        if result["status"] != "INSUFFICIENT_DATA":
            self._save_model()
        return result

    def predict(
        self,
        X: Any,
        feature_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not initialized; call full_retrain()")
        self.validate_feature_schema(X, feature_names)
        return np.asarray(self.model.predict(X))

    def rollback(self, version: int = -1) -> bool:
        """Atomically restore a backup, preserving the current artifact first."""
        import joblib

        backups = sorted(self.backup_dir.glob("lgbm_v*.pkl"))
        if not backups:
            return False
        if version < 0:
            index = max(0, len(backups) + version)
            target = backups[index]
        else:
            matching = [path for path in backups if f"lgbm_v{version:04d}_" in path.name]
            if not matching:
                return False
            target = matching[-1]

        try:
            data = joblib.load(str(target))
            candidate_model = data.get("model") if isinstance(data, dict) else data
            candidate_metadata = (
                data.get("metadata", {}) if isinstance(data, dict) else copy.deepcopy(self.metadata)
            )
        except Exception:
            logger.exception("Could not load rollback target %s", target)
            return False

        old_model = self.model
        old_metadata = copy.deepcopy(self.metadata)
        current_backup = self._backup_pre_update()
        self.model = candidate_model
        merged = copy.deepcopy(old_metadata)
        merged.update(candidate_metadata)
        self.metadata = merged
        self.drift_detector.restore_history(
            self.metadata.get("drift_history"),
            self.metadata.get("drift_history_records"),
        )
        try:
            self._save_model()
            return True
        except Exception:
            self.model = old_model
            self.metadata = old_metadata
            self.drift_detector.restore_history(
                self.metadata.get("drift_history"),
                self.metadata.get("drift_history_records"),
            )
            self._restore_artifact(current_backup, current_backup is not None)
            logger.exception("Rollback promotion failed")
            return False

    def get_version_history(self) -> list[dict]:
        history: list[dict] = []
        for path in sorted(self.backup_dir.glob("lgbm_v*.pkl")):
            stat = path.stat()
            history.append(
                {
                    "file": path.name,
                    "size_kb": round(stat.st_size / 1024, 1),
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                }
            )
        return history

    def feature_importance(
        self,
        feature_names: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model is not initialized")
        importance = np.asarray(self.model.feature_importances_)
        if feature_names is None:
            feature_names = self.metadata.get("feature_schema") or [
                f"f{i}" for i in range(len(importance))
            ]
        frame = pd.DataFrame(
            {"feature": feature_names[: len(importance)], "importance": importance}
        ).sort_values("importance", ascending=False)
        total = frame["importance"].sum()
        frame["pct"] = (
            frame["importance"] / total * 100 if total else np.zeros(len(frame))
        ).round(1)
        return frame

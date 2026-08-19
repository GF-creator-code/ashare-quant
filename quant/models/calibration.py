"""
Prediction calibration and conformal uncertainty intervals.

The combined calibrator uses two time-ordered calibration blocks.  Isotonic
regression is fitted on the first block, then conformal residuals are measured
on a later block around the isotonic-calibrated prediction centres.  Keeping
those operations on separate observations avoids using in-sample isotonic
errors as conformal scores.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from quant.core.logging import get_logger

logger = get_logger(__name__)

try:
    from sklearn.isotonic import IsotonicRegression

    HAS_ISOTONIC = True
except ImportError:  # pragma: no cover - exercised only in minimal installs
    IsotonicRegression = Any  # type: ignore[misc,assignment]
    HAS_ISOTONIC = False


def _paired_finite(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return flattened finite pairs and their mask in the original arrays."""
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask], mask


class IsotonicCalibrator:
    """Monotonically map raw model scores to expected targets."""

    def __init__(
        self,
        y_min: Optional[float] = None,
        y_max: Optional[float] = None,
        *,
        increasing: bool | str = True,
        min_samples: int = 2,
    ):
        self.calibrator: Optional[IsotonicRegression] = None
        self.y_min = y_min
        self.y_max = y_max
        self.increasing = increasing
        self.min_samples = min_samples
        self.is_fitted = False

    def fit(
        self,
        y_true: np.ndarray | Sequence[float],
        y_pred: np.ndarray | Sequence[float],
    ) -> "IsotonicCalibrator":
        self.calibrator = None
        self.is_fitted = False
        if not HAS_ISOTONIC:
            logger.warning("sklearn.isotonic is unavailable; skipping isotonic calibration")
            return self

        yt, yp, _ = _paired_finite(y_true, y_pred)
        if len(yt) < self.min_samples or np.unique(yp).size < 2:
            logger.warning("Insufficient non-constant isotonic data (%d samples)", len(yt))
            return self

        self.calibrator = IsotonicRegression(
            y_min=self.y_min,
            y_max=self.y_max,
            increasing=self.increasing,
            out_of_bounds="clip",
        )
        self.calibrator.fit(yp, yt)
        self.is_fitted = True
        logger.info(
            "Isotonic calibration fitted on %d samples, range=[%.4f, %.4f]",
            len(yt),
            self.calibrator.X_min_,
            self.calibrator.X_max_,
        )
        return self

    def calibrate(self, y_pred: np.ndarray | Sequence[float]) -> np.ndarray:
        values = np.asarray(y_pred, dtype=float)
        if not self.is_fitted or self.calibrator is None:
            return values.copy()
        shape = values.shape
        return self.calibrator.predict(values.reshape(-1)).reshape(shape)

    def calibration_curve(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_bins: int = 20,
    ) -> dict:
        yt, yp, _ = _paired_finite(y_true, y_pred)
        if len(yt) == 0:
            return {"bin_centers": [], "bin_means": [], "bin_counts": []}

        bins = np.percentile(yp, np.linspace(0, 100, n_bins + 1))
        bin_centers: list[float] = []
        bin_means: list[float] = []
        bin_counts: list[int] = []
        for i in range(n_bins):
            if i == n_bins - 1:
                in_bin = (yp >= bins[i]) & (yp <= bins[i + 1])
            else:
                in_bin = (yp >= bins[i]) & (yp < bins[i + 1])
            if in_bin.any():
                bin_centers.append(float(np.mean(yp[in_bin])))
                bin_means.append(float(np.mean(yt[in_bin])))
                bin_counts.append(int(in_bin.sum()))
        return {
            "bin_centers": bin_centers,
            "bin_means": bin_means,
            "bin_counts": bin_counts,
        }

    def to_dict(self) -> dict:
        state: dict[str, Any] = {
            "is_fitted": self.is_fitted,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "increasing": self.increasing,
            "min_samples": self.min_samples,
            "out_of_bounds": "clip",
        }
        if self.is_fitted and self.calibrator is not None:
            state.update(
                {
                    "increasing_": bool(self.calibrator.increasing_),
                    "X_min_": float(self.calibrator.X_min_),
                    "X_max_": float(self.calibrator.X_max_),
                    "X_thresholds_": self.calibrator.X_thresholds_.tolist(),
                    "y_thresholds_": self.calibrator.y_thresholds_.tolist(),
                }
            )
        return state

    @classmethod
    def from_dict(cls, data: dict) -> "IsotonicCalibrator":
        result = cls(
            y_min=data.get("y_min"),
            y_max=data.get("y_max"),
            increasing=data.get("increasing", True),
            min_samples=int(data.get("min_samples", 2)),
        )
        if not data.get("is_fitted"):
            return result
        if not HAS_ISOTONIC:
            logger.warning("Cannot restore isotonic state without scikit-learn")
            return result

        x_thresholds = np.asarray(data.get("X_thresholds_", []), dtype=float)
        y_thresholds = np.asarray(data.get("y_thresholds_", []), dtype=float)
        if len(x_thresholds) == 0 or len(x_thresholds) != len(y_thresholds):
            raise ValueError("Serialized isotonic state has invalid threshold knots")

        estimator = IsotonicRegression(
            y_min=result.y_min,
            y_max=result.y_max,
            increasing=result.increasing,
            out_of_bounds=data.get("out_of_bounds", "clip"),
        )
        # These are the complete fitted prediction state used by sklearn.  Building
        # the interpolation function from the serialized knots avoids re-fitting or
        # approximating the original calibrator.
        estimator.increasing_ = bool(data.get("increasing_", True))
        estimator.X_min_ = float(data.get("X_min_", x_thresholds[0]))
        estimator.X_max_ = float(data.get("X_max_", x_thresholds[-1]))
        estimator.X_thresholds_ = x_thresholds.copy()
        estimator.y_thresholds_ = y_thresholds.copy()
        estimator._build_f(estimator.X_thresholds_, estimator.y_thresholds_)

        result.calibrator = estimator
        result.is_fitted = True
        return result


class ConformalPredictor:
    """Symmetric split-conformal intervals based on absolute residuals.

    ``residual_aggregation`` may be ``"sample"`` (the default), ``"date_max"``,
    ``"date_mean"``, or ``"date_median"``.  Date aggregation makes each date a
    calibration unit; ``date_max`` is useful when the desired event is joint
    coverage of a date's cross-section.
    """

    _AGGREGATIONS = {"sample", "date_max", "date_mean", "date_median"}

    def __init__(self, *, min_samples: int = 1):
        self.residuals: Optional[np.ndarray] = None
        self.is_fitted = False
        self.min_samples = min_samples
        self.residual_aggregation = "sample"

    @staticmethod
    def _normalise_aggregation(
        residual_aggregation: str,
        aggregate_by_date: Optional[bool | str],
    ) -> str:
        if aggregate_by_date is True:
            return "date_max"
        if isinstance(aggregate_by_date, str):
            residual_aggregation = aggregate_by_date
        aliases = {
            "none": "sample",
            "date": "date_max",
            "max": "date_max",
            "mean": "date_mean",
            "median": "date_median",
        }
        return aliases.get(residual_aggregation, residual_aggregation)

    def fit(
        self,
        y_true: np.ndarray | Sequence[float],
        y_pred: np.ndarray | Sequence[float],
        *,
        dates: Optional[Sequence[Any]] = None,
        residual_aggregation: str = "sample",
        aggregate_by_date: Optional[bool | str] = None,
    ) -> "ConformalPredictor":
        self.residuals = None
        self.is_fitted = False
        self.residual_aggregation = "sample"
        yt, yp, mask = _paired_finite(y_true, y_pred)
        aggregation = self._normalise_aggregation(
            residual_aggregation, aggregate_by_date
        )
        if aggregation not in self._AGGREGATIONS:
            raise ValueError(
                "residual_aggregation must be one of "
                f"{sorted(self._AGGREGATIONS)}"
            )

        residuals = np.abs(yt - yp)
        if aggregation != "sample":
            if dates is None:
                raise ValueError("dates are required for date-block residual aggregation")
            date_values = np.asarray(dates)
            if date_values.reshape(-1).shape != mask.shape:
                raise ValueError("dates must have the same length as y_true")
            date_values = date_values.reshape(-1)[mask]
            grouped: list[float] = []
            reducer = {
                "date_max": np.max,
                "date_mean": np.mean,
                "date_median": np.median,
            }[aggregation]
            # np.unique gives deterministic date ordering; only the score multiset
            # matters to the conformal quantile.
            for date in np.unique(date_values):
                grouped.append(float(reducer(residuals[date_values == date])))
            residuals = np.asarray(grouped, dtype=float)

        if len(residuals) < self.min_samples:
            logger.warning("Insufficient conformal data (%d scores)", len(residuals))
            return self

        self.residuals = np.sort(residuals)
        self.residual_aggregation = aggregation
        self.is_fitted = True
        logger.info(
            "Conformal predictor fitted with %d %s scores",
            len(self.residuals),
            aggregation,
        )
        return self

    def radius(self, alpha: float = 0.10) -> float:
        """Return the finite-sample split-conformal radius.

        Sorted arrays use zero-based indexing, hence the required ``-1`` after
        ``ceil((n + 1) * (1 - alpha))``.
        """
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between 0 and 1")
        if not self.is_fitted or self.residuals is None:
            return 0.0
        n = len(self.residuals)
        index = int(np.ceil((n + 1) * (1 - alpha))) - 1
        index = min(max(index, 0), n - 1)
        return float(self.residuals[index])

    def predict(
        self,
        y_pred: np.ndarray | Sequence[float],
        alpha: float = 0.10,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(y_pred, dtype=float)
        if not self.is_fitted or self.residuals is None:
            return values.copy(), values.copy()
        radius = self.radius(alpha)
        return values - radius, values + radius

    def prediction_interval_width(self, alpha: float = 0.10) -> float:
        return 2.0 * self.radius(alpha)

    def coverage_score(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        alpha: float = 0.10,
    ) -> float:
        yt, yp, _ = _paired_finite(y_true, y_pred)
        if len(yt) == 0:
            return float("nan")
        lower, upper = self.predict(yp, alpha)
        return float(np.mean((yt >= lower) & (yt <= upper)))

    def to_dict(self) -> dict:
        return {
            "is_fitted": self.is_fitted,
            "residuals": self.residuals.tolist() if self.residuals is not None else None,
            "residual_aggregation": self.residual_aggregation,
            "min_samples": self.min_samples,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConformalPredictor":
        result = cls(min_samples=int(data.get("min_samples", 1)))
        residuals = data.get("residuals")
        if residuals is not None:
            result.residuals = np.sort(np.asarray(residuals, dtype=float))
            result.is_fitted = bool(data.get("is_fitted", True))
        result.residual_aggregation = data.get("residual_aggregation", "sample")
        return result


class PlattScaler:
    """Map binary decision scores to positive-class probabilities."""

    def __init__(self, *, min_samples: int = 2):
        self.A = 0.0
        self.B = 0.0
        self.min_samples = min_samples
        self.is_fitted = False

    def fit(
        self,
        y_true: np.ndarray | Sequence[float],
        y_pred: np.ndarray | Sequence[float],
    ) -> "PlattScaler":
        from scipy.optimize import minimize

        self.A = 0.0
        self.B = 0.0
        self.is_fitted = False
        yt = np.asarray(y_true, dtype=float).reshape(-1)
        yp = np.asarray(y_pred, dtype=float).reshape(-1)
        if yt.shape != yp.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        if np.any(yt < 0):
            yt = (yt > 0).astype(float)
        mask = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[mask], yp[mask]
        if len(yt) < self.min_samples or np.unique(yt).size != 2:
            logger.warning("Insufficient two-class Platt data (%d samples)", len(yt))
            return self
        if not np.all(np.isin(yt, [0.0, 1.0])):
            raise ValueError("Platt labels must be 0/1 or -1/+1")

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = params
            logits = a * yp + b
            # log(1 + exp(logit)) - y*logit is stable binary cross entropy.
            loss = np.mean(np.logaddexp(0.0, logits) - yt * logits)
            probabilities = np.exp(-np.logaddexp(0.0, -logits))
            errors = probabilities - yt
            gradient = np.array([np.mean(errors * yp), np.mean(errors)])
            return float(loss), gradient

        positive_rate = np.clip(np.mean(yt), 1e-6, 1 - 1e-6)
        initial = np.array([0.0, np.log(positive_rate / (1 - positive_rate))])
        result = minimize(
            lambda params: objective(params)[0],
            initial,
            jac=lambda params: objective(params)[1],
            method="BFGS",
        )
        if not result.success and not np.all(np.isfinite(result.x)):
            raise RuntimeError(f"Platt scaling optimization failed: {result.message}")

        self.A, self.B = (float(result.x[0]), float(result.x[1]))
        self.is_fitted = True
        logger.info("Platt scaling fitted: A=%.4f, B=%.4f", self.A, self.B)
        return self

    def predict_proba(self, y_pred: np.ndarray | Sequence[float]) -> np.ndarray:
        values = np.asarray(y_pred, dtype=float)
        logits = self.A * values + self.B if self.is_fitted else values
        return np.exp(-np.logaddexp(0.0, -logits))

    def to_dict(self) -> dict:
        return {
            "A": self.A,
            "B": self.B,
            "is_fitted": self.is_fitted,
            "min_samples": self.min_samples,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PlattScaler":
        result = cls(min_samples=int(data.get("min_samples", 2)))
        result.A = float(data.get("A", 0.0))
        result.B = float(data.get("B", 0.0))
        result.is_fitted = bool(data.get("is_fitted", False))
        return result


class ModelCalibrator:
    """Combined isotonic and split-conformal calibrator.

    Preferred usage is :meth:`fit_blocks`, with an earlier isotonic block and a
    later conformal block.  For backward compatibility, ``fit(y, pred)`` splits
    the supplied time-ordered observations in half.  Four positional arguments
    to ``fit`` are interpreted as explicit isotonic and conformal blocks.
    """

    def __init__(self):
        self.isotonic = IsotonicCalibrator()
        self.conformal = ConformalPredictor()
        self.platt = PlattScaler()
        self.is_fitted = False
        # Dates of the conformal calibration block (block B), retained so that
        # coverage evaluation can be restricted to a strictly later block C.
        self.conformal_block_dates: Optional[list] = None

    @staticmethod
    def _validate_block_order(
        isotonic_dates: Optional[Sequence[Any]],
        conformal_dates: Optional[Sequence[Any]],
    ) -> None:
        if isotonic_dates is None and conformal_dates is None:
            return
        if isotonic_dates is None or conformal_dates is None:
            raise ValueError("Both isotonic_dates and conformal_dates are required")
        iso_dates = np.asarray(isotonic_dates).reshape(-1)
        conf_dates = np.asarray(conformal_dates).reshape(-1)
        if len(iso_dates) == 0 or len(conf_dates) == 0:
            raise ValueError("Calibration date blocks cannot be empty")
        try:
            iso_latest = max(iso_dates.tolist())
            conf_earliest = min(conf_dates.tolist())
            overlaps = iso_latest >= conf_earliest
        except TypeError as exc:
            raise ValueError("Calibration block dates must be mutually comparable") from exc
        if overlaps:
            raise ValueError(
                "Calibration blocks must be strictly time ordered and non-overlapping"
            )

    def fit_blocks(
        self,
        isotonic_y_true: np.ndarray | Sequence[float],
        isotonic_y_pred: np.ndarray | Sequence[float],
        conformal_y_true: np.ndarray | Sequence[float],
        conformal_y_pred: np.ndarray | Sequence[float],
        *,
        isotonic_dates: Optional[Sequence[Any]] = None,
        conformal_dates: Optional[Sequence[Any]] = None,
        calibrate_isotonic: bool = True,
        calibrate_conformal: bool = True,
        residual_aggregation: str = "sample",
        aggregate_by_date: Optional[bool | str] = None,
    ) -> "ModelCalibrator":
        self._validate_block_order(isotonic_dates, conformal_dates)
        self.isotonic = IsotonicCalibrator()
        self.conformal = ConformalPredictor()
        self.is_fitted = False
        self.conformal_block_dates = (
            list(np.asarray(conformal_dates).reshape(-1))
            if conformal_dates is not None
            else None
        )

        if calibrate_isotonic:
            self.isotonic.fit(isotonic_y_true, isotonic_y_pred)

        if calibrate_conformal:
            if calibrate_isotonic and not self.isotonic.is_fitted:
                raise ValueError(
                    "Isotonic calibration could not be fitted; conformal centres are unavailable"
                )
            # Conformal scores must be errors around the calibrated centre, not
            # errors around the raw model score and not isotonic in-sample errors.
            conformal_centres = self.isotonic.calibrate(conformal_y_pred)
            self.conformal.fit(
                conformal_y_true,
                conformal_centres,
                dates=conformal_dates,
                residual_aggregation=residual_aggregation,
                aggregate_by_date=aggregate_by_date,
            )

        self.is_fitted = self.isotonic.is_fitted or self.conformal.is_fitted
        return self

    @staticmethod
    def split_blocks(
        y_true: np.ndarray | Sequence[float],
        y_pred: np.ndarray | Sequence[float],
        *,
        dates: Optional[Sequence[Any]] = None,
        fractions: Sequence[float] = (0.5, 0.25, 0.25),
    ) -> dict[str, dict[str, Any]]:
        """Split a time-ordered stream into three disjoint chronological blocks.

        Block A (``"isotonic"``) is fitted by isotonic regression, block B
        (``"conformal"``) provides the conformal residuals around isotonic
        centres, and block C (``"coverage"``) is held out untouched for
        coverage evaluation.  Returns a dict whose keys are ``"isotonic"``,
        ``"conformal"`` and ``"coverage"``, each mapping to a dict with
        ``y_true``/``y_pred`` arrays plus ``dates`` when supplied.
        """
        yt = np.asarray(y_true, dtype=float).reshape(-1)
        yp = np.asarray(y_pred, dtype=float).reshape(-1)
        if yt.shape != yp.shape or yt.ndim != 1:
            raise ValueError("y_true and y_pred must be equal-length one-dimensional arrays")
        n = len(yt)
        if n < 3:
            raise ValueError("At least three ordered observations are required for block splitting")
        parts = np.asarray(fractions, dtype=float)
        if (
            parts.ndim != 1
            or len(parts) != 3
            or np.any(parts <= 0)
            or not np.all(np.isfinite(parts))
        ):
            raise ValueError("fractions must be three positive finite numbers")

        cumulative = np.cumsum(parts) / parts.sum()
        # Guarantee each block receives at least one observation.
        boundary_1 = int(max(1, min(n - 2, np.floor(cumulative[0] * n))))
        boundary_2 = int(max(boundary_1 + 1, min(n - 1, np.floor(cumulative[1] * n))))
        boundaries = {
            "isotonic": slice(0, boundary_1),
            "conformal": slice(boundary_1, boundary_2),
            "coverage": slice(boundary_2, n),
        }

        date_array: Optional[np.ndarray] = None
        if dates is not None:
            date_array = np.asarray(dates).reshape(-1)
            if len(date_array) != n:
                raise ValueError("dates must have the same length as y_true")

        blocks: dict[str, dict[str, Any]] = {}
        for name, block_slice in boundaries.items():
            block: dict[str, Any] = {
                "y_true": yt[block_slice],
                "y_pred": yp[block_slice],
            }
            if date_array is not None:
                block["dates"] = date_array[block_slice]
            blocks[name] = block
        return blocks

    def evaluate_coverage(
        self,
        y_true: np.ndarray | Sequence[float],
        y_pred: np.ndarray | Sequence[float],
        alpha: float = 0.10,
        *,
        dates: Optional[Sequence[Any]] = None,
    ) -> float:
        """Coverage of the calibrated interval on a later untouched block C.

        When the calibrator was fitted with explicit conformal block dates,
        supplying ``dates`` here is mandatory in spirit: any block that is not
        strictly later than the conformal calibration block is rejected so
        coverage can never be measured on observations that contributed to the
        fit.  The isotonic mapping and the conformal radius are reused as-is;
        nothing is refitted on block C.
        """
        yt, yp, mask = _paired_finite(y_true, y_pred)
        if len(yt) == 0:
            return float("nan")
        if dates is not None and self.conformal_block_dates is not None:
            block_dates = np.asarray(dates).reshape(-1)
            if len(block_dates) != len(mask):
                raise ValueError("dates must have the same length as y_true")
            try:
                block_earliest = min(block_dates.tolist())
                conformal_latest = max(self.conformal_block_dates)
                overlaps = block_earliest <= conformal_latest
            except TypeError as exc:
                raise ValueError(
                    "Coverage block dates must be comparable with the calibration dates"
                ) from exc
            if overlaps:
                raise ValueError(
                    "Coverage must be evaluated on a block strictly later than the "
                    "conformal calibration block"
                )
        lower, upper = self.interval(yp, alpha)
        return float(np.mean((yt >= lower) & (yt <= upper)))

    def fit(
        self,
        y_true: Optional[np.ndarray | Sequence[float]] = None,
        y_pred: Optional[np.ndarray | Sequence[float]] = None,
        conformal_y_true: Optional[np.ndarray | Sequence[float]] = None,
        conformal_y_pred: Optional[np.ndarray | Sequence[float]] = None,
        *,
        isotonic_y_true: Optional[np.ndarray | Sequence[float]] = None,
        isotonic_y_pred: Optional[np.ndarray | Sequence[float]] = None,
        isotonic_cal_y: Optional[np.ndarray | Sequence[float]] = None,
        isotonic_cal_pred: Optional[np.ndarray | Sequence[float]] = None,
        conformal_cal_y: Optional[np.ndarray | Sequence[float]] = None,
        conformal_cal_pred: Optional[np.ndarray | Sequence[float]] = None,
        isotonic_dates: Optional[Sequence[Any]] = None,
        conformal_dates: Optional[Sequence[Any]] = None,
        calibrate_isotonic: bool = True,
        calibrate_conformal: bool = True,
        residual_aggregation: str = "sample",
        aggregate_by_date: Optional[bool | str] = None,
    ) -> "ModelCalibrator":
        # Accept descriptive ``*_cal_*`` aliases used by callers while keeping a
        # compact fit_blocks API.
        iso_y = isotonic_y_true if isotonic_y_true is not None else isotonic_cal_y
        iso_pred = isotonic_y_pred if isotonic_y_pred is not None else isotonic_cal_pred
        conf_y = conformal_y_true if conformal_y_true is not None else conformal_cal_y
        conf_pred = conformal_y_pred if conformal_y_pred is not None else conformal_cal_pred

        if iso_y is not None or iso_pred is not None:
            if iso_y is None or iso_pred is None or conf_y is None or conf_pred is None:
                raise ValueError("Both explicit isotonic and conformal y/pred blocks are required")
        elif conf_y is not None or conf_pred is not None:
            # Four positional arguments: y_true/y_pred are the isotonic block.
            if y_true is None or y_pred is None or conf_y is None or conf_pred is None:
                raise ValueError("Both explicit isotonic and conformal y/pred blocks are required")
            iso_y, iso_pred = y_true, y_pred
        else:
            # Legacy two-array API.  Inputs are explicitly treated as one
            # time-ordered stream and split into disjoint calibration blocks.
            if y_true is None or y_pred is None:
                raise ValueError("Calibration y_true and y_pred are required")
            yt = np.asarray(y_true)
            yp = np.asarray(y_pred)
            if yt.shape != yp.shape or yt.ndim != 1:
                raise ValueError("y_true and y_pred must be equal-length one-dimensional arrays")
            if len(yt) < 4:
                raise ValueError("At least four ordered observations are required for block splitting")
            split = len(yt) // 2
            iso_y, iso_pred = yt[:split], yp[:split]
            conf_y, conf_pred = yt[split:], yp[split:]
            if isotonic_dates is not None or conformal_dates is not None:
                if isotonic_dates is None or conformal_dates is not None:
                    raise ValueError(
                        "For automatic splitting, pass all dates as isotonic_dates only"
                    )
                all_dates = np.asarray(isotonic_dates)
                isotonic_dates = all_dates[:split]
                conformal_dates = all_dates[split:]

        return self.fit_blocks(
            iso_y,
            iso_pred,
            conf_y,
            conf_pred,
            isotonic_dates=isotonic_dates,
            conformal_dates=conformal_dates,
            calibrate_isotonic=calibrate_isotonic,
            calibrate_conformal=calibrate_conformal,
            residual_aggregation=residual_aggregation,
            aggregate_by_date=aggregate_by_date,
        )

    def calibrate(self, y_pred: np.ndarray | Sequence[float]) -> np.ndarray:
        return self.isotonic.calibrate(y_pred)

    def interval(
        self,
        y_pred: np.ndarray | Sequence[float],
        alpha: float = 0.10,
    ) -> tuple[np.ndarray, np.ndarray]:
        calibrated = self.calibrate(y_pred)
        if not self.conformal.is_fitted:
            return calibrated.copy(), calibrated.copy()
        return self.conformal.predict(calibrated, alpha)

    def to_dict(self) -> dict:
        residuals = (
            self.conformal.residuals.tolist()
            if self.conformal.residuals is not None
            else None
        )
        return {
            "format_version": 2,
            "is_fitted": self.is_fitted,
            "isotonic": self.isotonic.to_dict(),
            "conformal": self.conformal.to_dict(),
            "platt": self.platt.to_dict(),
            # Retain the original summary keys for readers that have not yet
            # migrated to the complete nested estimator state.
            "isotonic_fitted": self.isotonic.is_fitted,
            "conformal_residuals": residuals,
            "conformal_n": len(residuals) if residuals is not None else 0,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelCalibrator":
        result = cls()
        if "isotonic" in data or "conformal" in data:
            result.isotonic = IsotonicCalibrator.from_dict(data.get("isotonic", {}))
            result.conformal = ConformalPredictor.from_dict(data.get("conformal", {}))
            result.platt = PlattScaler.from_dict(data.get("platt", {}))
        else:
            # Restore the old residual-only format without pretending an absent
            # isotonic estimator is fitted.
            residuals = data.get("conformal_residuals")
            if residuals is not None:
                result.conformal = ConformalPredictor.from_dict(
                    {"is_fitted": True, "residuals": residuals}
                )
        result.is_fitted = result.isotonic.is_fitted or result.conformal.is_fitted
        return result

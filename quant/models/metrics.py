"""Panel-aware model metrics calculated cross-sectionally by signal date."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _metric_frame(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    dates: Sequence[Any] | pd.Index | None,
) -> pd.DataFrame:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.ndim != 1 or pred.ndim != 1 or len(true) != len(pred):
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length")

    if dates is None:
        if isinstance(y_true, pd.Series) and isinstance(y_true.index, pd.MultiIndex):
            level = "signal_date" if "signal_date" in y_true.index.names else 0
            dates = y_true.index.get_level_values(level)
        elif isinstance(y_pred, pd.Series) and isinstance(y_pred.index, pd.MultiIndex):
            level = "signal_date" if "signal_date" in y_pred.index.names else 0
            dates = y_pred.index.get_level_values(level)
        else:
            raise ValueError("dates are required for daily cross-sectional metrics")

    if len(dates) != len(true):
        raise ValueError("dates must have the same length as y_true")
    parsed_dates = pd.to_datetime(dates, errors="raise")
    if pd.isna(parsed_dates).any():
        raise ValueError("dates must not contain missing values")

    frame = pd.DataFrame({"date": parsed_dates, "y_true": true, "y_pred": pred})
    return frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["y_true", "y_pred"])


def rank_ic(y_true: Sequence[float], y_pred: Sequence[float], min_samples: int = 2) -> float:
    """Return a single-sample Spearman rank information coefficient."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.ndim != 1 or pred.ndim != 1 or len(true) != len(pred):
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length")
    mask = np.isfinite(true) & np.isfinite(pred)
    if int(mask.sum()) < min_samples:
        return float("nan")
    true = true[mask]
    pred = pred[mask]
    if np.unique(true).size < 2 or np.unique(pred).size < 2:
        return float("nan")
    coefficient, _ = spearmanr(true, pred)
    return float(coefficient)


def daily_spearman_ic(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    dates: Sequence[Any] | pd.Index | None = None,
    *,
    min_samples: int = 2,
) -> pd.Series:
    """Return one cross-sectional Spearman IC per signal date."""
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2")
    frame = _metric_frame(y_true, y_pred, dates)
    values = {
        date: rank_ic(group["y_true"], group["y_pred"], min_samples=min_samples)
        for date, group in frame.groupby("date", sort=True)
    }
    return pd.Series(values, dtype=float, name="ic").rename_axis("signal_date")


def daily_ic(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    dates: Sequence[Any] | pd.Index | None = None,
    *,
    min_samples: int = 2,
) -> pd.Series:
    """Alias for :func:`daily_spearman_ic`."""
    return daily_spearman_ic(y_true, y_pred, dates, min_samples=min_samples)


def icir(
    daily_ics: Sequence[float] | np.ndarray | pd.Series,
    *,
    annualization: float | None = None,
    ddof: int = 1,
) -> float:
    """Return mean daily IC divided by its standard deviation.

    No annualization is applied by default. Pass (for example) ``252`` to
    multiply the result by ``sqrt(252)``.
    """
    values = np.asarray(daily_ics, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) <= ddof:
        return float("nan")
    deviation = float(np.std(values, ddof=ddof))
    if deviation == 0.0:
        return float("nan")
    result = float(np.mean(values) / deviation)
    if annualization is not None:
        if annualization <= 0:
            raise ValueError("annualization must be positive")
        result *= float(np.sqrt(annualization))
    return result


def daily_top_bottom_metrics(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    dates: Sequence[Any] | pd.Index | None = None,
    *,
    top_n: int = 20,
) -> pd.DataFrame:
    """Return daily realized returns for highest/lowest predicted names."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    frame = _metric_frame(y_true, y_pred, dates)
    rows: list[dict[str, Any]] = []
    for date, group in frame.groupby("date", sort=True):
        ordered = group.sort_values("y_pred", ascending=False, kind="mergesort")
        n = min(top_n, len(ordered))
        top = ordered.iloc[:n]["y_true"]
        bottom = ordered.iloc[-n:]["y_true"]
        top_return = float(top.mean())
        bottom_return = float(bottom.mean())
        rows.append(
            {
                "signal_date": date,
                "top_return": top_return,
                "bottom_return": bottom_return,
                "spread": top_return - bottom_return,
                "top_win_rate": float((top > 0).mean()),
                "n_assets": int(len(ordered)),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["top_return", "bottom_return", "spread", "top_win_rate", "n_assets"],
            index=pd.DatetimeIndex([], name="signal_date"),
        )
    return pd.DataFrame(rows).set_index("signal_date")


def daily_quantile_metrics(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    dates: Sequence[Any] | pd.Index | None = None,
    *,
    n_quantiles: int = 5,
) -> pd.DataFrame:
    """Return daily realized returns by predicted-score quantile.

    ``q1`` is always the highest predicted-score bucket. Empty buckets are NaN,
    so days with small universes remain explicit rather than disappearing.
    """
    if n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2")
    frame = _metric_frame(y_true, y_pred, dates)
    columns = [f"q{i}" for i in range(1, n_quantiles + 1)]
    rows: list[dict[str, Any]] = []
    for date, group in frame.groupby("date", sort=True):
        ordered = group.sort_values("y_pred", ascending=False, kind="mergesort")
        buckets = np.array_split(np.arange(len(ordered)), n_quantiles)
        row: dict[str, Any] = {"signal_date": date}
        for column, positions in zip(columns, buckets):
            row[column] = (
                float(ordered.iloc[positions]["y_true"].mean()) if len(positions) else np.nan
            )
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="signal_date"))
    return pd.DataFrame(rows).set_index("signal_date").loc[:, columns]


def evaluate_panel_predictions(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    dates: Sequence[Any] | pd.Index | None = None,
    *,
    top_n: int = 20,
    n_quantiles: int = 5,
    min_samples: int = 2,
) -> dict[str, Any]:
    """Summarize daily IC, Top/Bottom-N, and score-quantile performance."""
    daily_ics = daily_spearman_ic(
        y_true, y_pred, dates, min_samples=min_samples
    )
    top_bottom = daily_top_bottom_metrics(y_true, y_pred, dates, top_n=top_n)
    quantiles = daily_quantile_metrics(
        y_true, y_pred, dates, n_quantiles=n_quantiles
    )
    valid_ics = daily_ics.dropna()
    mean_quantiles = {
        column: float(value) if pd.notna(value) else float("nan")
        for column, value in quantiles.mean(axis=0).items()
    }
    return {
        "mean_daily_ic": float(valid_ics.mean()) if len(valid_ics) else float("nan"),
        "ic": float(valid_ics.mean()) if len(valid_ics) else float("nan"),
        "icir": icir(valid_ics),
        "n_days": int(len(daily_ics)),
        "n_valid_ic_days": int(len(valid_ics)),
        "top_return": float(top_bottom["top_return"].mean()) if len(top_bottom) else float("nan"),
        "bottom_return": (
            float(top_bottom["bottom_return"].mean()) if len(top_bottom) else float("nan")
        ),
        "spread": float(top_bottom["spread"].mean()) if len(top_bottom) else float("nan"),
        "top_win_rate": (
            float(top_bottom["top_win_rate"].mean()) if len(top_bottom) else float("nan")
        ),
        "quantile_returns": mean_quantiles,
        "daily_ic": daily_ics,
        "daily_top_bottom": top_bottom,
        "daily_quantile_returns": quantiles,
    }


def evaluate_predictions(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    dates: Sequence[Any] | pd.Index | int | None = None,
    *,
    n_top: int = 20,
    n_quantiles: int = 5,
) -> dict[str, Any]:
    """Evaluate predictions, using daily metrics whenever dates are supplied.

    The date-free branch is explicitly retained for legacy array callers and
    must not be used to select panel models. A scalar integer third positional
    argument is interpreted as the legacy ``n_top`` argument.
    """
    if isinstance(dates, (int, np.integer)):
        n_top = int(dates)
        dates = None
    if dates is not None or (
        isinstance(y_true, pd.Series) and isinstance(y_true.index, pd.MultiIndex)
    ):
        return evaluate_panel_predictions(
            y_true, y_pred, dates, top_n=n_top, n_quantiles=n_quantiles
        )

    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.ndim != 1 or pred.ndim != 1 or len(true) != len(pred):
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length")
    mask = np.isfinite(true) & np.isfinite(pred)
    true = true[mask]
    pred = pred[mask]
    if not len(true):
        return {"ic": float("nan"), "top_return": float("nan"), "spread": float("nan")}
    order = np.argsort(pred, kind="stable")[::-1]
    n = min(n_top, len(true))
    top_return = float(np.mean(true[order[:n]]))
    bottom_return = float(np.mean(true[order[-n:]]))
    return {
        "ic": rank_ic(true, pred),
        "top_return": top_return,
        "bottom_return": bottom_return,
        "spread": top_return - bottom_return,
        "top_win_rate": float(np.mean(true[order[:n]] > 0)),
    }

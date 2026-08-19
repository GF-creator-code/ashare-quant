"""Quant model training, evaluation, artifacts, and serving utilities."""

from quant.models.panel import PanelDataset, PurgedGroupWalkForward
from quant.models.metrics import (
    daily_ic,
    daily_quantile_metrics,
    daily_spearman_ic,
    daily_top_bottom_metrics,
    evaluate_panel_predictions,
    evaluate_predictions,
    icir,
    rank_ic,
)
from quant.models.trainer import (
    LegacyArrayTrainingWarning,
    ModelArtifact,
    ModelTrainer,
    optimize_lgbm,
    prepare_data,
    train_with_cv,
)
from quant.models.ensemble import StackedEnsemble
from quant.models.calibration import (
    ModelCalibrator,
    IsotonicCalibrator,
    ConformalPredictor,
    PlattScaler,
)
from quant.models.incremental import (
    IncrementalTrainer,
    DriftDetector,
    SlidingWindowManager,
)

__all__ = [
    "PanelDataset",
    "PurgedGroupWalkForward",
    "daily_ic",
    "daily_quantile_metrics",
    "daily_spearman_ic",
    "daily_top_bottom_metrics",
    "evaluate_panel_predictions",
    "evaluate_predictions",
    "icir",
    "rank_ic",
    "LegacyArrayTrainingWarning",
    "ModelArtifact",
    "ModelTrainer",
    "train_with_cv",
    "optimize_lgbm",
    "prepare_data",
    "StackedEnsemble",
    "ModelCalibrator",
    "IsotonicCalibrator",
    "ConformalPredictor",
    "PlattScaler",
    "IncrementalTrainer",
    "DriftDetector",
    "SlidingWindowManager",
]

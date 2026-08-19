"""Quant Services — structured, offline-capable unified service layer.

Every service returns typed dataclasses (see :mod:`quant.services.models`)
and reuses the canonical quant packages and existing P modules for
computation.  Services never print to the terminal, never spawn
subprocesses and never parse stdout or Markdown — formatting belongs to the
CLI/API layers.
"""

from __future__ import annotations

from .backtest import BacktestService, BacktestServiceError
from .factors import FactorService, FactorServiceError
from .journal import JournalService, JournalServiceError
from .models import (
    BacktestSummary,
    DecisionRecord,
    FactorReport,
    FactorValue,
    JournalStats,
    PortfolioSnapshot,
    PositionView,
    ScreeningResult,
    TrainingSummary,
    ValidationSummary,
    ValidationWindow,
)
from .persist import FileLock, FileLockTimeout, atomic_write_json, read_json
from .portfolio import PortfolioService, PortfolioServiceError
from .screening import ScreenService, ScreeningError
from .training import TrainService, TrainingServiceError
from .validation import ValidationService, ValidationServiceError

__all__ = [
    "BacktestService",
    "BacktestServiceError",
    "BacktestSummary",
    "DecisionRecord",
    "FactorReport",
    "FactorService",
    "FactorServiceError",
    "FactorValue",
    "FileLock",
    "FileLockTimeout",
    "JournalService",
    "JournalServiceError",
    "JournalStats",
    "PortfolioService",
    "PortfolioServiceError",
    "PortfolioSnapshot",
    "PositionView",
    "ScreenService",
    "ScreeningError",
    "ScreeningResult",
    "TrainService",
    "TrainingServiceError",
    "TrainingSummary",
    "ValidationService",
    "ValidationServiceError",
    "ValidationSummary",
    "ValidationWindow",
    "atomic_write_json",
    "read_json",
]

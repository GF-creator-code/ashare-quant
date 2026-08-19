"""Training service — ModelTrainer panel path.

Builds a leakage-safe :class:`quant.models.panel.PanelDataset` from the local
K-line cache (trailing-window technical features, forward-return labels) and
trains with :class:`quant.models.trainer.ModelTrainer`.  Artifacts are saved
atomically to the models directory.  Offline; no stdout parsing.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from quant.core.config import get_config
from quant.core.logging import get_logger

from .models import TrainingSummary

logger = get_logger(__name__)
cfg = get_config()


class TrainingServiceError(RuntimeError):
    """Training pipeline failed."""


class TrainService:
    """Train a LightGBM panel model with ModelTrainer."""

    def __init__(
        self,
        *,
        klines_provider=None,
        models_dir: Optional[str] = None,
        horizon: int = 5,
    ) -> None:
        self._klines_provider = klines_provider
        self._models_dir = models_dir
        self.horizon = int(horizon)

    @property
    def models_dir(self) -> str:
        return self._models_dir or str(cfg.models_dir)

    def _load_klines(self, max_stocks: int) -> dict[str, pd.DataFrame]:
        if self._klines_provider is not None:
            klines = dict(self._klines_provider())
            if not klines:
                raise TrainingServiceError("无K线数据")
            return dict(list(klines.items())[:max_stocks])
        try:
            from data_engine import load_cached_data

            klines = load_cached_data(min_days=60)
        except FileNotFoundError as exc:
            raise TrainingServiceError(str(exc)) from exc
        if not klines:
            raise TrainingServiceError("缓存为空, 无法训练")
        return dict(list(klines.items())[:max_stocks])

    def build_panel(
        self,
        max_stocks: int = 40,
        max_dates: int = 250,
        train_end_date: str | None = None,
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Build (features, labels, label_start, label_end) aligned frames.

        特征: 每只股票一次向量化滚动计算 (compute_features_panel), 再按
        交易日做横截面聚合 (排名/相对强度/市场状态), 与服务端定义一致。
        标签: 未来 ``horizon`` 日超额收益 (个股前向收益 - 当日市场均值),
        剔除市场系统性波动, 聚焦选股 alpha。

        ``train_end_date`` 用于无泄漏 walk-forward 训练: 只保留
        ``label_end_date <= train_end_date`` 的样本, 禁止标签跨入验证期。
        """
        from common_features import (
            FEATURE_COLUMNS,
            XS_FEATURES,
            compute_features_panel,
        )

        klines = self._load_klines(max_stocks)
        horizon = self.horizon
        cutoff = (
            pd.Timestamp(train_end_date).normalize() if train_end_date else None
        )

        features = compute_features_panel(klines, min_days=60)
        if features.empty:
            raise TrainingServiceError("特征面板为空, 请先构建数据缓存")
        feature_cols = [
            c for c in FEATURE_COLUMNS + XS_FEATURES if c in features.columns
        ]
        features = features.loc[:, feature_cols]

        # 收盘价面板 (union 日历) → 前向收益; 交易日面板 → 标签窗口
        close_panel = pd.DataFrame(
            {
                code: frame.set_index(pd.to_datetime(frame["date"]))["close"].astype(float)
                for code, frame in klines.items()
            }
        ).sort_index()
        date_panel = pd.DataFrame(
            {
                code: frame.set_index(pd.to_datetime(frame["date"]))["date"]
                for code, frame in klines.items()
            }
        ).sort_index()
        fwd = close_panel.shift(-horizon) / close_panel - 1.0   # 前向收益
        start_panel = date_panel.shift(-1)                      # 执行日 (t+1)
        end_panel = date_panel.shift(-horizon)                  # 标签结束日

        # 信号日采样: 最多 max_dates 个交易日, 均匀覆盖全历史
        dates = sorted(features.index.get_level_values(0).unique())
        step = max(1, len(dates) // max(1, max_dates))
        sampled = set(dates[::step])
        feats = features.loc[
            features.index.get_level_values(0).isin(sampled)
        ].copy()

        labels_raw = fwd.stack()
        starts_raw = start_panel.stack()
        ends_raw = end_panel.stack()
        index = feats.index
        labels = labels_raw.reindex(index)
        label_start = starts_raw.reindex(index)
        label_end = ends_raw.reindex(index)

        # 超额收益: 减当日横截面平均前向收益
        market_mean = fwd.mean(axis=1)
        labels = labels - market_mean.reindex(
            index.get_level_values(0)
        ).to_numpy()

        mask = (
            labels.notna()
            & label_start.notna()
            & label_end.notna()
            & np.isfinite(feats.replace([np.inf, -np.inf], np.nan)).all(axis=1)
        )
        if cutoff is not None:
            mask &= label_end <= cutoff  # 标签跨入验证期剔除 (无泄漏)

        feats = feats[mask]
        labels = labels[mask]
        label_start = label_start[mask]
        label_end = label_end[mask]

        if len(feats) < 50:
            raise TrainingServiceError(
                f"训练样本不足 ({len(feats)}), 请先构建数据缓存: python data_engine.py --build"
            )

        features_out = feats.replace([np.inf, -np.inf], np.nan).fillna(
            feats.median()
        )
        return (
            features_out,
            labels.astype(float),
            label_start,
            label_end,
        )

    def train(
        self,
        optimize: bool = False,
        *,
        max_stocks: int = 40,
        max_dates: int = 250,
        n_splits: int = 3,
        n_trials: int = 10,
        quick: bool = False,
        promote: bool = True,
        train_end_date: str | None = None,
    ) -> TrainingSummary:
        """Run ModelTrainer over a panel built from the cache.

        ``promote`` 为真时, 通过校验的候选模型会晋升为选股/回测
        生效模型 (models/ensemble.pkl, ScreenService 消费格式)。
        ``train_end_date`` 限定训练样本的标签截止日 (walk-forward 验证用)。
        """
        try:
            from quant.models.panel import PanelDataset
            from quant.models.trainer import ModelTrainer
        except ImportError as exc:  # pragma: no cover
            raise TrainingServiceError(f"ModelTrainer 不可用: {exc}") from exc

        if quick:
            max_stocks = min(max_stocks, 20)
            max_dates = min(max_dates, 20)
            n_splits = min(n_splits, 2)
            n_trials = min(n_trials, 5)

        features, labels, label_start, label_end = self.build_panel(
            max_stocks=max_stocks, max_dates=max_dates,
            train_end_date=train_end_date,
        )
        panel = PanelDataset(
            features,
            labels,
            label_start,
            label_end,
            feature_columns=list(features.columns),
        )

        params = {
            "n_estimators": 100 if not quick else 40,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "min_child_samples": 10,
            "random_state": 42,
            "n_jobs": 2,
            "verbosity": -1,
        }
        trainer = ModelTrainer(
            model_type="lgbm",
            use_optuna=bool(optimize),
            n_cv_splits=n_splits,
            n_optuna_trials=n_trials,
            model_dir=self.models_dir,
            execution_convention="next_open",
            factor_schema=list(features.columns),
            horizon=self.horizon,
            metadata={"trained_by": "quant.services.training"},
        )
        try:
            result = trainer.train(
                panel,
                params=params if not optimize else None,
            )
        except Exception as exc:
            raise TrainingServiceError(f"训练失败: {exc}") from exc

        artifact = result.get("artifact")
        artifact_path = ""
        promoted = None
        if artifact is not None:
            try:
                artifact_path = str(trainer.save())
            except Exception as exc:  # pragma: no cover
                logger.warning("artifact save failed: %s", exc)
            if promote:
                try:
                    promoted = self._promote_active(artifact)
                except Exception as exc:  # pragma: no cover
                    logger.warning("模型晋升失败: %s", exc)

        return TrainingSummary(
            version=result.get("version", ""),
            best_params=dict(result.get("best_params") or {}),
            cv_mean_ic=_finite(result.get("cv_mean_ic", result.get("cv_mean_daily_ic"))),
            cv_std_ic=_finite(result.get("cv_std_ic")),
            n_rows=len(panel),
            n_features=len(features.columns),
            artifact_path=artifact_path,
            promoted_path=str(promoted) if promoted else "",
        )

    # ── 候选模型晋升 ──

    def _promote_active(self, artifact: Any) -> Path | None:
        """把通过校验的候选模型晋升为选股生效模型 (models/ensemble.pkl)。

        ScreenService 消费格式: ``{"stacker": None, "lgbm": model,
        "imputer": imputer|None, "feature_columns": [...]}``。

        校验:
          - 特征 schema 必须与选股端技术因子集合完全一致;
          - CV 日均 IC 必须为正 (无预测力不晋升), 缺失 IC 时不阻断。
        覆盖前将旧生效模型备份到 ``models/backups/``, 原子写入。
        """
        import os

        import joblib

        from common_features import FEATURE_COLUMNS, N_TECH, XS_FEATURES

        # 技术因子 + 横截面因子 (47 列), 与训练/服务端特征全集一致
        expected = set(FEATURE_COLUMNS[:N_TECH]) | set(XS_FEATURES)
        actual = set(artifact.feature_names)
        if actual != expected:
            diff = sorted(actual ^ expected)[:8]
            logger.warning("晋升跳过: 特征 schema 不匹配 (%s)", diff)
            return None

        metrics = dict(artifact.metrics or {})
        cv_ic = metrics.get("cv_mean_ic", metrics.get("cv_mean_daily_ic"))
        try:
            ic_value = float(cv_ic) if cv_ic is not None else None
        except (TypeError, ValueError):
            ic_value = None
        if ic_value is not None and ic_value <= 0:
            logger.warning("晋升跳过: CV 日均 IC=%.4f <= 0", ic_value)
            return None

        dest = Path(self.models_dir) / "ensemble.pkl"
        # 覆盖前备份旧生效模型 (保留最近 5 份)
        if dest.exists():
            backup_dir = dest.parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = backup_dir / f"ensemble_{timestamp}.pkl"
            try:
                joblib.dump(joblib.load(dest), backup)
            except Exception:  # pragma: no cover - 备份失败不阻断晋升
                logger.warning("旧生效模型备份失败: %s", dest)
            for old in sorted(backup_dir.glob("ensemble_*.pkl"))[:-5]:
                try:
                    old.unlink()
                except OSError:
                    pass

        payload = {
            "stacker": None,
            "lgbm": artifact.model,
            "imputer": None,
            "feature_columns": list(artifact.feature_names),
            "artifact": artifact,
            "promoted_at": datetime.now().isoformat(),
        }
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        joblib.dump(payload, temporary)
        os.replace(temporary, dest)
        logger.info("已晋升生效模型: %s (CV IC=%s)", dest, ic_value)
        return dest


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default

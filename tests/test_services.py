"""Service-layer tests — offline, deterministic, no network.

Covers: screening, factor reports, portfolio snapshots, journal stats +
atomic persistence, validation summaries (incl. regime-dict flattening),
decision records, and the backtest service.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _proxy_bypass  # noqa: E402

from quant.services import (  # noqa: E402
    BacktestService,
    DecisionRecord,
    FactorService,
    FactorServiceError,
    JournalService,
    PortfolioService,
    ScreenService,
    ScreeningError,
    ValidationService,
)


# ═══════════════════════════════════════════════════════════════
#  Fixtures: 合成 K 线 (90 个交易日)
# ═══════════════════════════════════════════════════════════════

def _synthetic_klines(days: int = 90, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=days)
    frames: dict[str, pd.DataFrame] = {}
    for code, drift in (("000001", 0.003), ("000002", -0.002), ("600519", 0.001)):
        base = 10.0 + rng.uniform(0, 5)
        close = base * np.cumprod(1 + drift + rng.normal(0, 0.01, days))
        open_ = close * (1 + rng.normal(0, 0.003, days))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, days))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, days))
        volume = rng.uniform(1e6, 5e6, days)
        frames[code] = pd.DataFrame(
            {
                "date": dates,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )
    return frames


class _FakeModel:
    """Scores by the value of the first feature column (deterministic)."""

    def __init__(self, n_features: int):
        self.n_features_in_ = n_features

    def predict(self, X):
        X = np.asarray(X)
        return X[:, 0].astype(float)


def _model_loader():
    from sklearn.impute import SimpleImputer

    imputer = SimpleImputer(strategy="median")
    return _FakeModel(4), imputer, ["mom_5d", "rsi_14", "trend_10d", "volr_5d"], "fake"


def _names_provider():
    return {"000001": "平安银行", "000002": "万科A", "600519": "贵州茅台"}


# ═══════════════════════════════════════════════════════════════
#  Screening service
# ═══════════════════════════════════════════════════════════════

class TestScreenService:
    def test_ranks_and_populates_code_name(self):
        klines = _synthetic_klines()
        service = ScreenService(
            klines_provider=lambda min_days: klines,
            names_provider=_names_provider,
            model_loader=_model_loader,
        )
        results = service.screen(top_n=5)

        assert len(results) == 3
        scores = [result.score for result in results]
        assert scores == sorted(scores, reverse=True)
        for result in results:
            # code 来自因子行索引, name 始终填充
            assert isinstance(result.code, str) and len(result.code) == 6
            assert isinstance(result.name, str)
            assert result.name != ""  # names_provider 提供了全部名称
            assert result.rank >= 1
            assert "mom_5d" in result.factors
            assert isinstance(result.to_dict()["factors"], dict)

    def test_top_n_limits(self):
        klines = _synthetic_klines()
        service = ScreenService(
            klines_provider=lambda min_days: klines,
            names_provider=_names_provider,
            model_loader=_model_loader,
        )
        assert len(service.screen(top_n=2)) == 2

    def test_load_names_from_store_metadata_and_cache(self, monkeypatch):
        """空缓存时必须从 store 元数据加载名称并填充进程缓存。

        回归: 缓存曾初始化为 {} 且判断为 `is not None`, 导致加载分支
        永远不执行, 实时选股列表名称列恒为空。
        """
        import quant.services.screening as screening_mod

        monkeypatch.setattr(screening_mod, "_NAME_CACHE", {})

        class _FakeStore:
            def read_metadata(self):
                return {"names": {"600000": "浦发银行", "000001": "平安银行"}}

        monkeypatch.setattr("data_engine.get_historical_store", lambda: _FakeStore())

        service = ScreenService(
            klines_provider=lambda min_days: {},
            model_loader=_model_loader,
        )
        names = service._load_names()
        assert names["600000"] == "浦发银行"
        assert names["000001"] == "平安银行"
        # 第二次调用命中缓存, 结果一致
        assert service._load_names() == names
        assert screening_mod._NAME_CACHE["600000"] == "浦发银行"

    def test_missing_model_raises(self):
        klines = _synthetic_klines()

        def broken_loader():
            raise ScreeningError("模型未训练: 未找到 p0_model.pkl")

        service = ScreenService(
            klines_provider=lambda min_days: klines,
            names_provider=_names_provider,
            model_loader=broken_loader,
        )
        with pytest.raises(ScreeningError, match="模型未训练"):
            service.screen(top_n=3)

    def test_empty_klines_raises(self):
        service = ScreenService(
            klines_provider=lambda min_days: {},
            names_provider=_names_provider,
            model_loader=_model_loader,
        )
        with pytest.raises(ScreeningError):
            service.screen(top_n=3)


# ═══════════════════════════════════════════════════════════════
#  Factor service
# ═══════════════════════════════════════════════════════════════

class TestFactorService:
    def test_report_structure(self):
        klines = _synthetic_klines()
        service = FactorService(
            klines_provider=lambda code, days: klines.get(code),
            names_provider=_names_provider,
        )
        report = service.analyze("000001", no_percentile=True)

        assert report.code == "000001"
        assert report.name == "平安银行"
        assert report.price > 0
        assert report.data_rows == 90
        assert report.signal_direction in ("bullish", "bearish", "neutral")
        assert report.factors, "因子列表不能为空"
        # 三向分解与总列表一致
        assert len(report.bullish_factors) + len(report.bearish_factors) + len(
            report.neutral_factors
        ) == len(report.factors)
        # to_dict 可 JSON 序列化
        payload = report.to_dict()
        assert payload["code"] == "000001"
        json.dumps(payload, ensure_ascii=False)

    def test_insufficient_data_raises(self):
        short = {"000001": _synthetic_klines(days=90)["000001"].iloc[:30]}
        service = FactorService(
            klines_provider=lambda code, days: short.get(code),
            names_provider=_names_provider,
            min_days=60,
        )
        with pytest.raises(FactorServiceError, match="无法获取"):
            service.analyze("000001")

    def test_no_data_raises(self):
        service = FactorService(
            klines_provider=lambda code, days: None,
            names_provider=_names_provider,
        )
        with pytest.raises(FactorServiceError):
            service.analyze("000001")


# ═══════════════════════════════════════════════════════════════
#  Portfolio service
# ═══════════════════════════════════════════════════════════════

class TestPortfolioService:
    def _rm_with_position(self, tmp_path: Path):
        from p2_risk_manager import RiskManager

        state_file = str(tmp_path / "p2_portfolio_state.json")
        rm = RiskManager(total_cash=100000, state_path=state_file)
        assert rm.add_position("000001", 10.0, 1000, "平安银行") is True
        return rm, state_file

    def test_snapshot(self, tmp_path):
        rm, state_file = self._rm_with_position(tmp_path)
        service = PortfolioService(state_path=state_file, risk_manager=rm)
        snapshot = service.snapshot()

        assert snapshot.total_cash == pytest.approx(100000 - (10.0 * 1000 + 5.0))
        assert len(snapshot.positions) == 1
        pos = snapshot.positions[0]
        assert pos.code == "000001"
        assert pos.shares == 1000
        assert pos.name == "平安银行"
        assert pos.entry_price == pytest.approx(10.0)
        assert snapshot.net_value > 0
        assert snapshot.circuit_breaker is False
        payload = snapshot.to_dict()
        assert payload["total_cash"] > 0
        assert payload["positions"][0]["code"] == "000001"

    def test_empty_snapshot(self, tmp_path):
        state_file = str(tmp_path / "missing_state.json")
        service = PortfolioService(state_path=state_file)
        snapshot = service.snapshot()
        assert snapshot.total_cash == 100000
        assert snapshot.positions == []

    def test_snapshot_reloads_state_when_manager_is_not_injected(self, tmp_path):
        from p2_risk_manager import RiskManager

        state_file = tmp_path / "portfolio.json"
        first = RiskManager(total_cash=100_000, state_path=state_file)
        assert first.add_position("000001", 10.0, 100, "平安银行")
        service = PortfolioService(state_path=state_file)
        assert service.snapshot().positions[0].shares == 100

        second = RiskManager(state_path=state_file)
        assert second.add_position("600000", 10.0, 100, "浦发银行")

        assert {position.code for position in service.snapshot().positions} == {
            "000001",
            "600000",
        }

    def test_suggest_size_rejects_nonpositive_price(self, tmp_path):
        rm, state_file = self._rm_with_position(tmp_path)
        service = PortfolioService(state_path=state_file, risk_manager=rm)
        result = service.suggest_size("000002", entry_price=0)
        assert result["blocked"] is True
        assert result["block_reason"] == "价格必须为正数"
        assert result["suggested_shares"] == 0

        result = service.suggest_size("000002", entry_price=-5)
        assert result["blocked"] is True

    def test_suggest_size_positive_price(self, tmp_path):
        rm, state_file = self._rm_with_position(tmp_path)
        service = PortfolioService(state_path=state_file, risk_manager=rm)
        result = service.suggest_size(
            "000002", entry_price=11.5, model_score_percentile=90,
            market_regime="sideways",
        )
        assert result["suggested_shares"] >= 0
        assert result["entry_price"] == 11.5
        assert isinstance(result["reasoning"], str) or isinstance(result["reasoning"], list)


# ═══════════════════════════════════════════════════════════════
#  Journal service
# ═══════════════════════════════════════════════════════════════

class TestJournalService:
    def _make_record(self, code="000001", signal="BUY", confidence=8,
                     was_correct=None, price=11.5):
        return DecisionRecord(
            code=code,
            date="2026-07-30",
            signal=signal,
            confidence=confidence,
            current_price=price,
            buy_zone_low=11.0,
            buy_zone_high=11.5,
            stop_loss=10.5,
            take_profit=13.0,
            model_version="test-1",
            factor_snapshot={"mom_5d": 0.01, "rsi_14": 60.0},
            data_as_of="2026-07-29",
            was_correct=was_correct,
        )

    def test_record_and_reload_atomic(self, tmp_path):
        path = str(tmp_path / "decisions.json")
        service = JournalService(decisions_path=path)

        record = self._make_record()
        service.record(record)
        # 原子持久化: 文件存在, 无 .lock 残留, JSON 合法
        assert os.path.exists(path)
        assert not [f for f in os.listdir(tmp_path) if f.endswith(".lock")]
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        assert data[0]["code"] == "000001"
        assert data[0]["signal"] == "BUY"
        assert data[0]["factor_snapshot"]["mom_5d"] == 0.01
        assert data[0]["id"]

        # 同 id 覆盖 (upsert)
        record.id = data[0]["id"]
        record.signal = "HOLD"
        service.record(record)
        reloaded = service.load_decisions()
        assert len(reloaded) == 1
        assert reloaded[0]["signal"] == "HOLD"

    def test_stats(self, tmp_path):
        path = str(tmp_path / "decisions.json")
        service = JournalService(decisions_path=path)

        buy_ok = self._make_record(signal="BUY", was_correct=True)
        buy_bad = self._make_record(code="000002", signal="BUY", was_correct=False)
        hold_ok = self._make_record(code="600519", signal="HOLD", was_correct=True,
                                    confidence=3)
        for record in (buy_ok, buy_bad, hold_ok):
            service.record(record)

        stats = service.stats()
        assert stats.total_decisions == 3
        assert stats.reviewed == 3
        assert stats.pending == 0
        assert stats.overall_accuracy == pytest.approx(2 / 3, abs=1e-3)
        assert stats.by_signal["BUY"]["n"] == 2
        assert stats.by_signal["BUY"]["accuracy"] == pytest.approx(0.5, abs=1e-3)
        assert stats.by_signal["HOLD"]["n"] == 1
        # confidence=8 (买入成功/买入失败各1) → 高置信度准确率 0.5
        assert stats.high_confidence_accuracy == 0.5
        # confidence=3 (HOLD 正确) → 低置信度准确率 1.0
        assert stats.low_confidence_accuracy == 1.0
        json.dumps(stats.to_dict())

    def test_empty_stats(self, tmp_path):
        service = JournalService(decisions_path=str(tmp_path / "missing.json"))
        stats = service.stats()
        assert stats.total_decisions == 0
        assert stats.overall_accuracy == 0.0
        assert stats.by_signal == {}

    def test_list_decisions_filters(self, tmp_path):
        path = str(tmp_path / "decisions.json")
        service = JournalService(decisions_path=path)
        service.record(self._make_record())
        service.record(self._make_record(code="000002", signal="SELL"))

        payload = service.list_decisions(signal="BUY")
        assert payload["total"] == 1
        payload = service.list_decisions(code="000002")
        assert payload["total"] == 1
        payload = service.list_decisions(limit=1)
        assert len(payload["decisions"]) == 1

    def test_review_without_network_leaves_record_untouched(self, tmp_path):
        """回看失败时不得标记 was_correct (不依赖网络: 用不存在的 id)。"""
        path = str(tmp_path / "decisions.json")
        service = JournalService(decisions_path=path)
        record = self._make_record()
        service.record(record)
        before = service.load_decisions()[0]
        assert before["was_correct"] is None

        result = service.review("000001", decision_id="missing-id")
        assert result is None
        after = service.load_decisions()[0]
        assert after["was_correct"] is None  # 关键: 失败不标记


# ═══════════════════════════════════════════════════════════════
#  Validation service
# ═══════════════════════════════════════════════════════════════

class TestValidationService:
    def test_summary_parse_regime_dicts(self, tmp_path):
        """regime_split 条目为 dict 时也必须展平为 float (修复 round(dict) 崩溃)。"""
        path = tmp_path / "p3_validation_results.json"
        payload = {
            "results": [
                {"window": 0, "train_period": "2015", "test_period": "2016",
                 "n_train": 300, "n_test": 100, "rank_ic": 0.12, "spread": 0.03,
                 "top_return": 0.02, "bot_return": -0.01, "top_win_rate": 0.6},
                {"window": 1, "train_period": "2016", "test_period": "2017",
                 "n_train": 400, "n_test": 120, "rank_ic": -0.02, "spread": 0.01,
                 "top_return": 0.01, "bot_return": 0.0, "top_win_rate": 0.5},
            ],
            "mean_ic": 0.05,
            "bootstrap": {"mean": 0.06, "std": 0.03, "ci_5": 0.01,
                          "ci_95": 0.11, "p_positive": 0.92},
            "regime_split": {
                "bull": {"mean_ic": 0.15, "n": 3},
                "bear": {"mean_ic": -0.05, "n": 2},
                "sideways": {"mean_ic": 0.02, "n": 5},
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        summary = ValidationService(results_path=str(path)).summary()
        assert summary.n_windows == 2
        assert summary.mean_ic == pytest.approx(0.05, abs=1e-6)
        assert summary.bootstrap_mean == pytest.approx(0.06, abs=1e-6)
        assert summary.regime_bull_ic == pytest.approx(0.15, abs=1e-6)
        assert summary.regime_bear_ic == pytest.approx(-0.05, abs=1e-6)
        assert summary.regime_sideways_ic == pytest.approx(0.02, abs=1e-6)
        assert summary.windows[0].rank_ic == pytest.approx(0.12, abs=1e-6)
        # dict 化输出
        payload_out = summary.to_dict()
        assert isinstance(payload_out["regime_bull_ic"], float)

    def test_missing_file(self, tmp_path):
        summary = ValidationService(results_path=str(tmp_path / "nope.json")).summary()
        assert summary.error is not None
        assert summary.n_windows == 0


# ═══════════════════════════════════════════════════════════════
#  DecisionRecord normalization
# ═══════════════════════════════════════════════════════════════

class TestDecisionRecord:
    def test_normalization(self):
        record = DecisionRecord(
            code=" 000001 ", date="2026-07-30", signal="hold", confidence=99,
            current_price=0,
        )
        assert record.code == "000001"
        assert record.signal == "HOLD"
        assert record.confidence == 10  # 截断到上限

        record = DecisionRecord(code="000001", date="x", signal="garbage",
                                confidence=0)
        assert record.signal == "HOLD"
        assert record.confidence == 1

    def test_from_dict_roundtrip(self):
        raw = {
            "code": "000001", "date": "2026-07-30", "signal": "BUY",
            "confidence": 8, "current_price": 11.5, "buy_zone_low": 11.0,
            "buy_zone_high": 11.6, "stop_loss": 10.4, "take_profit": 13.2,
            "model_version": "v1", "factor_snapshot": {"mom_5d": 0.01},
            "data_as_of": "2026-07-29", "unknown_field": "dropped",
        }
        record = DecisionRecord.from_dict(raw)
        assert record.signal == "BUY"
        assert record.factor_snapshot == {"mom_5d": 0.01}
        assert not hasattr(record, "unknown_field")
        assert record.to_dict()["current_price"] == 11.5

    def test_price_guards(self):
        record = DecisionRecord(code="000001", date="d", signal="BUY",
                                current_price=0, buy_point=0)
        assert record.has_valid_price() is False
        assert record.suggested_entry_price() == 0.0

        record = DecisionRecord(code="000001", date="d", signal="BUY",
                                current_price=10.0, buy_point=9.5)
        assert record.has_valid_price() is True
        assert record.suggested_entry_price() == 9.5  # 优先低吸点

        record = DecisionRecord(code="000001", date="d", signal="BUY",
                                current_price=10.0, buy_point=0)
        assert record.has_valid_price() is True
        assert record.suggested_entry_price() == 10.0


# ═══════════════════════════════════════════════════════════════
#  Backtest service
# ═══════════════════════════════════════════════════════════════

class TestBacktestService:
    def test_run_summary(self):
        klines = _synthetic_klines(days=120)
        scores = {"000001": 1.0, "000002": -0.5, "600519": 0.2}

        service = BacktestService(
            klines_provider=lambda: klines,
            score_provider=lambda k: scores,
            initial_capital=100_000.0,
        )
        summary = service.run(top_n=2, rebalance_freq=10)

        assert summary.initial_capital == 100_000.0
        assert summary.start < summary.end
        assert summary.final_equity > 0
        assert summary.total_fills >= 0
        # 引擎返回的 total_return 为百分比
        assert summary.total_return == pytest.approx(
            (summary.final_equity / 100_000 - 1) * 100, abs=0.5
        )
        assert summary.metrics, "原始指标 dict 应保留"
        payload = summary.to_dict()
        assert "total_return" in payload

    def test_no_klines_raises(self):
        service = BacktestService(
            klines_provider=lambda: {},
            score_provider=lambda k: {},
        )
        with pytest.raises(Exception):
            service.run(top_n=2)


# ═══════════════════════════════════════════════════════════════
#  Model promotion (TrainService._promote_active)
# ═══════════════════════════════════════════════════════════════

class _DummyPicklableModel:
    """Minimal picklable model for promotion tests."""

    def predict(self, X):
        return np.zeros(len(X))


class TestTrainServicePromotion:
    def _fake_artifact(self, feature_names=None, ic=0.02):
        from types import SimpleNamespace

        from common_features import FEATURE_COLUMNS, N_TECH, XS_FEATURES

        return SimpleNamespace(
            model=_DummyPicklableModel(),
            feature_names=list(
                feature_names or (FEATURE_COLUMNS[:N_TECH] + XS_FEATURES)
            ),
            metrics={"cv_mean_ic": ic},
        )

    def test_promote_writes_screen_consumable_ensemble(self, tmp_path):
        from quant.services.training import TrainService

        service = TrainService(models_dir=str(tmp_path))
        result = service._promote_active(self._fake_artifact())

        import joblib

        assert result is not None
        dest = tmp_path / "ensemble.pkl"
        assert dest.exists()
        payload = joblib.load(dest)
        assert payload["stacker"] is None
        assert payload["imputer"] is None
        assert hasattr(payload["lgbm"], "predict")
        assert payload["feature_columns"] == list(self._fake_artifact().feature_names)

    def test_promote_backs_up_previous_active(self, tmp_path):
        import joblib

        from quant.services.training import TrainService

        dest = tmp_path / "ensemble.pkl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"old": True}, dest)

        service = TrainService(models_dir=str(tmp_path))
        service._promote_active(self._fake_artifact())

        backups = list((tmp_path / "backups").glob("ensemble_*.pkl"))
        assert len(backups) == 1
        assert joblib.load(backups[0]) == {"old": True}

    def test_promote_skips_schema_mismatch(self, tmp_path):
        from quant.services.training import TrainService

        service = TrainService(models_dir=str(tmp_path))
        result = service._promote_active(self._fake_artifact(feature_names=["a", "b"]))

        assert result is None
        assert not (tmp_path / "ensemble.pkl").exists()

    def test_promote_skips_nonpositive_ic(self, tmp_path):
        from quant.services.training import TrainService

        service = TrainService(models_dir=str(tmp_path))
        result = service._promote_active(self._fake_artifact(ic=-0.01))

        assert result is None
        assert not (tmp_path / "ensemble.pkl").exists()


class TestScreenModelLoading:
    def test_load_model_uses_promoted_ensemble_when_stacker_none(
        self, monkeypatch, tmp_path
    ):
        """回归: ensemble.pkl (stacker=None) 必须被选股端加载。

        曾因 stacker 分支内才计算 feature_cols, stacker=None 时
        UnboundLocalError 被吞掉并静默回退到 P0 旧模型。
        """
        import joblib

        from common_features import FEATURE_COLUMNS, N_TECH
        from quant.core.config import get_config as _get_config

        cfg = _get_config()
        ensemble_file = tmp_path / "ensemble.pkl"
        joblib.dump(
            {
                "stacker": None,
                "lgbm": _DummyPicklableModel(),
                "imputer": None,
                "feature_columns": list(FEATURE_COLUMNS[:N_TECH]),
            },
            ensemble_file,
        )
        monkeypatch.setattr(
            type(cfg), "ensemble_path", property(lambda self: ensemble_file)
        )
        # P0 旧模型路径指向不存在文件, 确保不会回退
        monkeypatch.setattr(
            type(cfg), "model_path", property(lambda self: tmp_path / "missing.pkl")
        )
        monkeypatch.setattr(
            type(cfg), "imputer_path", property(lambda self: tmp_path / "missing_i.pkl")
        )

        model, imputer, cols, kind = ScreenService()._load_model()
        assert imputer is None  # 晋升模型路径 (无 imputer)
        assert kind in ("lgbm", "ensemble")
        assert len(cols) == N_TECH
        assert hasattr(model, "predict")

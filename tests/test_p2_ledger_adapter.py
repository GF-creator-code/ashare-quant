from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

import p2_risk_manager as p2


@pytest.fixture
def state_path(tmp_path, monkeypatch):
    path = tmp_path / "p2_state.json"
    monkeypatch.setattr(p2, "STATE_FILE", str(path))
    return path


def test_buy_deducts_cash_and_commission_and_saves_schema_v2(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)

    assert manager.add_position(
        "000001", 10.0, 1_000, trade_date=date.today() - timedelta(days=2)
    )

    assert manager.state.total_cash == pytest.approx(89_995.0)
    assert manager.ledger.commission_total == pytest.approx(5.0)
    assert manager.state.total_market_value == pytest.approx(10_000.0)
    assert manager.state.net_value == pytest.approx(
        manager.state.total_cash + manager.state.total_market_value
    )
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["cash_available"] == pytest.approx(89_995.0)
    assert list(state_path.parent.glob(".p2_state.json.*.tmp")) == []


def test_repeated_add_preserves_lots_and_exposes_one_merged_position(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)
    first_date = date.today() - timedelta(days=3)

    assert manager.add_position("000001", 10.0, 1_000, "平安银行", trade_date=first_date)
    assert manager.add_position(
        "000001", 12.0, 500, trade_date=first_date + timedelta(days=1)
    )

    assert len(manager.ledger.lots["000001"]) == 2
    assert [lot.shares for lot in manager.ledger.lots["000001"]] == [1_000, 500]
    position = manager.state.positions["000001"]
    assert position.name == "平安银行"
    assert position.shares == 1_500
    assert position.entry_price == pytest.approx(16_000 / 1_500)
    assert position.current_price == pytest.approx(12.0)
    assert position.cost_basis == pytest.approx(16_010.0)
    assert manager.state.total_cash == pytest.approx(83_990.0)


def test_partial_then_full_sell_credits_net_proceeds(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)
    buy_date = date.today() - timedelta(days=3)
    sell_date = buy_date + timedelta(days=1)
    assert manager.add_position("000001", 10.0, 1_000, trade_date=buy_date)

    assert manager.sell_partial("000001", 14.0, 500, trade_date=sell_date)
    # Gross 7,000 less minimum commission 5 and 0.05% stamp tax 3.5.
    assert manager.state.total_cash == pytest.approx(89_995 + 6_991.5)
    assert manager.state.positions["000001"].shares == 500
    assert manager.ledger.realized_pnl == pytest.approx(1_989.0)

    assert manager.remove_position(
        "000001",
        11.0,
        trade_date=sell_date + timedelta(days=1),
        confirmed_shares=500,
    )
    # Gross 5,500 less commission 5 and stamp tax 2.75.
    assert manager.state.total_cash == pytest.approx(102_478.75)
    assert manager.state.positions == {}
    assert manager.state.total_market_value == 0.0
    assert manager.state.net_value == pytest.approx(manager.state.total_cash)


def test_equity_invariant_and_drawdown_use_cash_plus_market_value(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)
    assert manager.add_position(
        "000001", 10.0, 1_000, trade_date=date.today() - timedelta(days=2)
    )

    manager.ledger.set_mark("000001", 11.0)
    manager.state.sync_positions()
    manager.state.update_drawdown()
    assert manager.state.net_value == pytest.approx(100_995.0)
    assert manager.state.net_value == pytest.approx(
        manager.state.total_cash + manager.state.total_market_value
    )
    assert manager.state.peak_value == pytest.approx(100_995.0)

    manager.ledger.set_mark("000001", 1.0)
    manager.state.sync_positions()
    manager.state.update_drawdown()
    assert manager.state.net_value == pytest.approx(90_995.0)
    assert manager.state.drawdown_pct == pytest.approx(
        (90_995.0 - 100_995.0) / 100_995.0
    )


def test_invalid_zero_price_and_non_lot_buy_are_rejected(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)

    assert not manager.add_position("000001", 0.0, 100)
    assert not manager.add_position("000001", 10.0, 50)
    assert not manager.add_position("000001", 10.0, 0)
    assert manager.state.positions == {}
    assert manager.state.total_cash == pytest.approx(100_000.0)
    assert not state_path.exists()


def test_star_market_buy_requires_at_least_200_shares(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)

    assert not manager.add_position("688001", 10.0, 100)
    assert manager.add_position(
        "688001", 10.0, 200, trade_date=date.today() - timedelta(days=2)
    )
    assert manager.state.positions["688001"].shares == 200


def test_partial_sell_rejects_non_lot_quantity(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)
    buy_date = date.today() - timedelta(days=3)
    assert manager.add_position("000001", 10.0, 1_000, trade_date=buy_date)

    cash_before = manager.state.total_cash
    assert not manager.sell_partial(
        "000001", 11.0, 50, trade_date=buy_date + timedelta(days=1)
    )
    assert manager.state.positions["000001"].shares == 1_000
    assert manager.state.total_cash == pytest.approx(cash_before)


def test_full_sell_requires_explicit_price_and_confirmed_shares(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)
    buy_date = date.today() - timedelta(days=3)
    assert manager.add_position("000001", 10.0, 100, trade_date=buy_date)

    assert not manager.remove_position("000001", None, confirmed_shares=100)
    assert not manager.remove_position("000001", 11.0, confirmed_shares=None)
    assert not manager.remove_position("000001", 11.0, confirmed_shares=200)
    assert manager.state.positions["000001"].shares == 100


def test_set_portfolio_rejected_after_trading_started(state_path) -> None:
    manager = p2.RiskManager(total_cash=100_000)
    assert manager.add_position(
        "000001", 10.0, 100, trade_date=date.today() - timedelta(days=2)
    )
    cash_before = manager.state.total_cash

    assert not manager.set_portfolio(50_000)
    assert manager.state.total_cash == pytest.approx(cash_before)


def test_legacy_state_migrates_with_helper_and_is_resaved_atomically(
    state_path,
) -> None:
    entry_date = (date.today() - timedelta(days=3)).isoformat()
    legacy = {
        "total_cash": 100_000.0,
        "peak_value": 101_000.0,
        "positions": {
            "000001": {
                "code": "000001",
                "name": "平安银行",
                "entry_price": 10.0,
                "current_price": 12.0,
                "shares": 1_000,
                "entry_date": entry_date,
                "atr": 0.3,
                "hard_stop": 9.2,
                "trailing_stop": 10.5,
                "peak_price": 12.5,
            }
        },
        "trade_log": [{"date": entry_date, "event": "OPEN", "code": "000001"}],
    }
    state_path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")

    manager = p2.RiskManager()

    assert manager.state.total_cash == pytest.approx(90_000.0)
    assert manager.state.total_market_value == pytest.approx(12_000.0)
    assert manager.state.net_value == pytest.approx(102_000.0)
    assert manager.state.positions["000001"].name == "平安银行"
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert "total_cash" not in payload
    assert payload["p2_state"]["positions"]["000001"]["name"] == "平安银行"

    reloaded = p2.RiskManager()
    assert reloaded.state.total_cash == pytest.approx(90_000.0)
    assert reloaded.state.positions["000001"].shares == 1_000
    assert reloaded.state.positions["000001"].name == "平安银行"


def test_kelly_suggestion_is_nonzero_and_respects_one_lot() -> None:
    sizer = p2.PositionSizer(total_cash=100_000, positions={})

    suggestion = sizer.suggest_size(
        "600519",
        10.0,
        model_score_percentile=50,
        market_regime="sideways",
    )

    assert suggestion["kelly_fraction"] > 0
    assert suggestion["suggested_shares"] >= 100
    assert suggestion["suggested_shares"] % 100 == 0
    assert suggestion["suggested_value"] <= 30_000
    assert suggestion["suggested_pct"] > 0
    assert not suggestion["blocked"]

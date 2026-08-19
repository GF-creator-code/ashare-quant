from __future__ import annotations

import copy
import json
import math
from datetime import date

import pytest

from quant.portfolio import (
    IneligibleSharesError,
    InsufficientCashError,
    InsufficientSharesError,
    PortfolioLedger,
    PortfolioLedgerError,
    PortfolioLedgerRepository,
    PositionLot,
    TradeFees,
    TradeFill,
    migrate_legacy_p2_state,
)


def assert_equity_invariant(ledger: PortfolioLedger) -> None:
    assert ledger.equity == pytest.approx(
        ledger.cash_available + ledger.market_value()
    )


def test_buy_changes_nav_only_by_fee_and_owns_t1_lot_immediately() -> None:
    ledger = PortfolioLedger(100_000)

    fill = ledger.buy("000001", 10.0, 1_000, "2026-07-30", commission=5.0)

    assert isinstance(fill, TradeFill)
    assert ledger.cash_available == pytest.approx(89_995.0)
    assert ledger.shares_owned("000001") == 1_000
    assert ledger.market_value("000001") == pytest.approx(10_000.0)
    assert ledger.equity == pytest.approx(99_995.0)
    assert ledger.fees_total == pytest.approx(5.0)
    assert ledger.remaining_cost_basis("000001") == pytest.approx(10_005.0)
    assert ledger.unrealized_pnl("000001") == pytest.approx(-5.0)
    assert ledger.eligible_shares("000001", "2026-07-30") == 0
    assert ledger.eligible_shares("000001", "2026-07-31") == 1_000
    assert ledger.lots["000001"][0].eligible_sell_date == date(2026, 7, 31)
    assert_equity_invariant(ledger)


def test_t1_restricts_sell_eligibility_not_ownership_or_nav() -> None:
    ledger = PortfolioLedger(20_000)
    ledger.buy("600000", 10.0, 1_000, "2026-07-30")

    with pytest.raises(IneligibleSharesError):
        ledger.sell("600000", 10.0, 100, "2026-07-30")

    assert ledger.shares_owned("600000") == 1_000
    assert ledger.market_value("600000") == pytest.approx(10_000.0)
    ledger.sell("600000", 10.0, 100, "2026-07-31")
    assert ledger.shares_owned("600000") == 900


def test_repeated_buys_preserve_distinct_lots_and_summaries() -> None:
    ledger = PortfolioLedger(50_000)
    ledger.buy("000001", 10.0, 1_000, "2026-07-29", commission=5.0)
    ledger.buy("000001", 12.0, 500, "2026-07-30", commission=5.0)

    assert [lot.shares for lot in ledger.lots["000001"]] == [1_000, 500]
    assert [lot.price for lot in ledger.lots["000001"]] == [10.0, 12.0]
    summary = ledger.position_summary("000001", "2026-07-30")
    assert summary["shares"] == 1_500
    assert summary["eligible_shares"] == 1_000
    assert summary["lot_count"] == 2
    assert summary["market_value"] == pytest.approx(18_000.0)
    assert summary["remaining_cost_basis"] == pytest.approx(16_010.0)
    assert ledger.positions_summary("2026-07-30")["000001"] == summary

    target = ledger.target_summary(
        {"000001": 1_000, "600000": 500}, as_of="2026-07-30"
    )
    assert target["000001"]["action"] == "SELL"
    assert target["000001"]["delta_shares"] == -500
    assert target["600000"]["action"] == "BUY"
    assert target["600000"]["target_market_value"] is None


def test_fifo_partial_sell_allocates_buy_fees_then_full_close() -> None:
    ledger = PortfolioLedger(100_000)
    ledger.buy("000001", 10.0, 1_000, "2026-07-28", commission=10.0)
    ledger.buy("000001", 12.0, 1_000, "2026-07-29", commission=20.0)

    partial = ledger.sell(
        "000001",
        15.0,
        1_500,
        "2026-07-30",
        commission=15.0,
        stamp_tax=22.5,
    )

    # FIFO cost: first lot 10,010 + half second lot 6,010.
    assert partial.realized_pnl == pytest.approx(22_500 - 37.5 - 16_020)
    assert ledger.realized_pnl == pytest.approx(6_442.5)
    assert len(ledger.lots["000001"]) == 1
    assert ledger.lots["000001"][0].shares == 500
    assert ledger.lots["000001"][0].price == 12.0
    assert ledger.lots["000001"][0].buy_fees_remaining == pytest.approx(10.0)
    assert ledger.remaining_cost_basis("000001") == pytest.approx(6_010.0)
    assert ledger.fee_totals == TradeFees(commission=45.0, stamp_tax=22.5)
    assert_equity_invariant(ledger)

    close = ledger.sell(
        "000001",
        11.0,
        500,
        "2026-07-31",
        commission=5.0,
        stamp_tax=5.5,
    )
    assert close.realized_pnl == pytest.approx(5_500 - 10.5 - 6_010)
    assert ledger.realized_pnl == pytest.approx(5_922.0)
    assert ledger.lots == {}
    assert ledger.mark_prices == {}
    assert ledger.remaining_cost_basis() == 0.0
    assert ledger.unrealized_pnl() == 0.0
    assert_equity_invariant(ledger)


def test_mark_to_market_and_equity_invariant_through_trades() -> None:
    ledger = PortfolioLedger(25_000)
    ledger.buy("000001", 10.0, 1_000, "2026-07-28", commission=5.0)
    ledger.set_mark("000001", 11.0)

    assert ledger.equity == pytest.approx(25_995.0)
    assert ledger.unrealized_pnl() == pytest.approx(995.0)
    assert_equity_invariant(ledger)

    ledger.sell(
        "000001", 11.0, 400, "2026-07-30", commission=4.0, stamp_tax=4.4
    )
    assert ledger.remaining_cost_basis() == pytest.approx(6_003.0)
    assert ledger.unrealized_pnl() == pytest.approx(597.0)
    assert_equity_invariant(ledger)


@pytest.mark.parametrize(
    ("price", "shares"),
    [(0, 100), (-1, 100), (math.inf, 100), (10, 0), (10, -100), (10, 50)],
)
def test_buy_rejects_invalid_price_shares_and_lot_size(price: float, shares: int) -> None:
    ledger = PortfolioLedger(10_000)
    with pytest.raises(PortfolioLedgerError):
        ledger.buy("000001", price, shares, "2026-07-30")


def test_ledger_enforces_star_market_minimum_and_whole_lot_sells() -> None:
    ledger = PortfolioLedger(100_000)
    with pytest.raises(PortfolioLedgerError):
        ledger.buy("688001", 10.0, 100, "2026-07-28")
    ledger.buy("688001", 10.0, 200, "2026-07-28")
    with pytest.raises(PortfolioLedgerError):
        ledger.sell("688001", 11.0, 50, "2026-07-29")


def test_rejects_insufficient_cash_excess_shares_and_invalid_fees() -> None:
    ledger = PortfolioLedger(1_000)
    with pytest.raises(InsufficientCashError):
        ledger.buy("000001", 10.0, 100, "2026-07-30", commission=5.0)

    funded = PortfolioLedger(10_000)
    funded.buy("000001", 10.0, 100, "2026-07-29")
    with pytest.raises(InsufficientSharesError):
        funded.sell("000001", 10.0, 200, "2026-07-30")
    with pytest.raises(PortfolioLedgerError):
        funded.sell("000001", 10.0, 100, "2026-07-30", commission=-1)
    before = funded.to_dict()
    with pytest.raises(PortfolioLedgerError, match="fees cannot exceed"):
        funded.sell("000001", 10.0, 100, "2026-07-30", commission=1_001)
    assert funded.to_dict() == before
    with pytest.raises(PortfolioLedgerError):
        funded.buy("", 10.0, 100, "2026-07-30")


def test_schema_v2_serialization_round_trip_and_repository(tmp_path) -> None:
    ledger = PortfolioLedger(100_000)
    ledger.buy("000001", 10.0, 1_000, "2026-07-28", commission=5.0)
    ledger.buy("600000", 20.0, 500, "2026-07-29", commission=5.0)
    ledger.set_marks({"000001": 11.0, "600000": 19.0})
    ledger.sell(
        "000001", 11.0, 200, "2026-07-30", commission=2.0, stamp_tax=2.2
    )

    payload = ledger.to_dict()
    assert payload["schema_version"] == 2
    assert PortfolioLedger.from_dict(payload).to_dict() == payload
    with pytest.raises(PortfolioLedgerError):
        PortfolioLedger.from_dict({**payload, "schema_version": 1})

    state_path = tmp_path / "nested" / "portfolio.json"
    repository = PortfolioLedgerRepository(state_path)
    repository.save(ledger)
    loaded = repository.load()

    assert loaded.to_dict() == ledger.to_dict()
    assert json.loads(state_path.read_text(encoding="utf-8"))["schema_version"] == 2
    assert list(state_path.parent.glob(".portfolio.json.*.tmp")) == []


def test_legacy_migration_treats_total_cash_as_initial_capital_without_mutation() -> None:
    legacy = {
        "total_cash": 100_000.0,
        "positions": {
            "000001": {
                "code": "000001",
                "entry_price": 10.0,
                "current_price": 12.0,
                "shares": 1_000,
                "entry_date": "2026-07-28",
            },
            "600000": {
                "code": "600000",
                "entry_price": 20.0,
                "current_price": 19.0,
                "shares": 500,
                "entry_date": "2026-07-29",
            },
        },
        "trade_log": [{"event": "OPEN"}],
    }
    before = copy.deepcopy(legacy)

    migrated = migrate_legacy_p2_state(legacy, as_of="2026-07-30")

    # total_cash means initial capital; 20,000 of entry cost is no longer cash.
    assert migrated.cash_available == pytest.approx(80_000.0)
    assert migrated.market_value() == pytest.approx(21_500.0)
    assert migrated.equity == pytest.approx(101_500.0)
    assert migrated.realized_pnl == 0.0
    assert migrated.fees_total == 0.0
    assert migrated.eligible_shares("000001", "2026-07-28") == 0
    assert migrated.eligible_shares("000001", "2026-07-29") == 1_000
    assert legacy == before


def test_position_lot_and_fee_dataclasses_are_serializable() -> None:
    lot = PositionLot(
        code="000001",
        price=10,
        shares=100,
        acquired_date=date(2026, 7, 30),
        eligible_sell_date=date(2026, 7, 31),
        buy_fees_remaining=5,
    )
    fees = TradeFees(commission=5, stamp_tax=1)
    fill = TradeFill("SELL", "000001", 11, 100, date(2026, 7, 31), fees, 94)

    assert PositionLot.from_dict(lot.to_dict()) == lot
    assert TradeFill.from_dict(fill.to_dict()) == fill


def test_repository_rejects_stale_overwrite(tmp_path) -> None:
    from quant.portfolio import ConcurrentLedgerUpdateError

    path = tmp_path / "portfolio.json"
    repository = PortfolioLedgerRepository(path)
    initial_revision = repository.revision()
    first_revision = repository.save(
        PortfolioLedger(10_000), expected_revision=initial_revision
    )
    repository.save(PortfolioLedger(9_000), expected_revision=first_revision)

    with pytest.raises(ConcurrentLedgerUpdateError):
        repository.save(PortfolioLedger(8_000), expected_revision=first_revision)

    assert repository.load().cash_available == pytest.approx(9_000)

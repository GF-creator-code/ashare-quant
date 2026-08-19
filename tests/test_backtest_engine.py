from __future__ import annotations

import time

import pandas as pd
import pytest

from quant.portfolio import PortfolioLedger
from quant.risk.backtest import (
    AShareRules,
    BacktestEngine,
    ModelScoreStrategy,
    Strategy,
)


def bars(
    dates: list[str],
    *,
    opens: list[float] | None = None,
    closes: list[float] | None = None,
    volumes: list[int] | None = None,
    **metadata,
) -> pd.DataFrame:
    closes = closes or [10.0] * len(dates)
    opens = opens or list(closes)
    volumes = volumes or [10_000] * len(dates)
    data = {
        "date": dates,
        "open": opens,
        "high": [max(open_, close) + 0.2 for open_, close in zip(opens, closes)],
        "low": [min(open_, close) - 0.2 for open_, close in zip(opens, closes)],
        "close": closes,
        "volume": volumes,
    }
    data.update(metadata)
    return pd.DataFrame(data)


class SignalByDate(Strategy):
    def __init__(self, signals):
        super().__init__("signal-by-date")
        self.signals = signals

    def on_bar(self, date, prices, features):
        return self.signals.get(date, {})


def engine(**kwargs) -> BacktestEngine:
    options = {
        "initial_capital": 100_000,
        "commission": 0.0,
        "min_commission": 0.0,
        "slippage": 0.0,
    }
    options.update(kwargs)
    return BacktestEngine("2026-07-01", "2026-07-31", **options)


def test_after_close_buy_waits_for_next_open_and_nav_includes_owned_t1_shares() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03"]
    market = {"000001": bars(dates, opens=[10, 11, 12], closes=[10, 11, 12])}
    strategy = SignalByDate({dates[0]: {"000001": ("BUY", 100)}})
    bt = engine(commission=0.001, min_commission=0.0, slippage=0.01)

    bt.run(strategy, market)

    assert bt.trades[0].signal_date == dates[0]
    assert bt.trades[0].date == dates[1]
    assert bt.trades[0].reference_price == 11
    assert bt.trades[0].price == pytest.approx(11.11)
    assert bt.ledger.shares_owned("000001") == 100
    assert bt.equity_curve[0]["equity"] == 100_000
    # With open == close, buying changes NAV only by commission and slippage.
    expected_cost = bt.trades[0].commission + bt.trades[0].slippage
    assert bt.equity_curve[1]["equity"] == pytest.approx(100_000 - expected_cost)
    assert bt.ledger.eligible_shares("000001", dates[1]) == 0


def test_t1_blocks_same_day_sell_but_allows_next_session() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03"]

    class BuyThenSell(Strategy):
        def on_bar(self, date, prices, features):
            if date == dates[0]:
                return {"000001": ("BUY", 100)}
            if date == dates[1]:
                # This is queued after the buy fill, so it executes next day.
                return {"000001": ("SELL", 100)}
            return {}

    bt = engine()
    bt.run(BuyThenSell(), {"000001": bars(dates)})

    assert [trade.action for trade in bt.trades] == ["BUY", "SELL"]
    assert [trade.date for trade in bt.trades] == dates[1:]
    assert bt.trades[1].hold_days == 1

    # Direct same-session liquidation still delegates eligibility to the ledger.
    direct = engine()
    direct._strategy = Strategy()
    direct._current_date = dates[1]
    direct._session_index = {date: index for index, date in enumerate(dates)}
    direct._buy(dates[1], "000001", 10.0, 100)
    assert direct._sell(dates[1], "000001", 10.0, 100) is None
    assert direct.rejected_orders[-1].reason == "t1_ineligible"


def test_repeated_buys_preserve_ledger_lots_and_expose_merged_position() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-06"]
    signals = {
        dates[0]: {"000001": ("BUY", 100)},
        dates[1]: {"000001": ("BUY", 200)},
    }
    bt = engine()
    bt.run(SignalByDate(signals), {"000001": bars(dates, opens=[10, 10, 12, 12])})

    assert isinstance(bt.ledger, PortfolioLedger)
    assert len(bt.ledger.lots["000001"]) == 2
    assert bt.positions["000001"].shares == 300
    assert bt.positions["000001"].entry_price == pytest.approx(11.333333333333334)


def test_sells_run_before_buys_and_fees_slippage_reconcile_to_final_cash() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-06"]
    market = {
        "000001": bars(dates, opens=[10, 10, 10, 10]),
        "600000": bars(dates, opens=[10, 10, 10, 10]),
    }
    signals = {
        dates[0]: {"000001": ("BUY", 10_000)},
        dates[1]: {
            "600000": ("BUY", 10_000),  # Listed first deliberately.
            "000001": ("SELL", 10_000),
        },
    }
    bt = engine(commission=0.00025, min_commission=5, slippage=0.001)
    result = bt.run(SignalByDate(signals), market)

    assert [(trade.date, trade.action) for trade in bt.trades][-2:] == [
        (dates[2], "SELL"),
        (dates[2], "BUY"),
    ]
    assert bt.ledger.fees_total == pytest.approx(
        result["total_commission"] + result["total_stamp_tax"]
    )
    assert result["total_transaction_costs"] == pytest.approx(
        result["total_commission"]
        + result["total_stamp_tax"]
        + result["total_slippage"]
    )
    assert result["total_fills"] == result["total_trades"]
    assert result["total_roundtrips"] == 1


def test_unaffordable_one_lot_is_rejected_with_reason() -> None:
    dates = ["2026-07-01", "2026-07-02"]
    bt = BacktestEngine(
        dates[0], dates[-1], initial_capital=999, commission=0, min_commission=0, slippage=0
    )
    result = bt.run(
        SignalByDate({dates[0]: {"000001": 1.0}}),
        {"000001": bars(dates)},
    )

    assert bt.trades == []
    assert bt.rejected_orders[0].reason == "unaffordable_one_lot"
    assert result["rejected_orders"] == 1


def test_explicit_zero_target_exits_old_holding() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03"]
    signals = {
        dates[0]: {"000001": 0.5},
        dates[1]: {"000001": 0.0},
    }
    bt = engine()
    bt.run(SignalByDate(signals), {"000001": bars(dates)})

    assert [trade.action for trade in bt.trades] == ["BUY", "SELL"]
    assert bt.ledger.shares_owned("000001") == 0


def test_engine_reuse_resets_ledger_orders_trades_curve_and_strategy_state() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03"]
    market = {"000001": bars(dates)}
    strategy = SignalByDate({dates[0]: {"000001": ("BUY", 100)}})
    bt = engine()

    first = bt.run(strategy, market)
    second = bt.run(strategy, market)

    assert first["total_fills"] == second["total_fills"] == 1
    assert len(bt.trades) == 1
    assert len(bt.equity_curve) == len(dates)
    assert bt.ledger.shares_owned("000001") == 100


def test_flat_curve_has_none_sharpe_and_is_unrounded() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03"]
    bt = engine()
    result = bt.run(SignalByDate({}), {"000001": bars(dates)})

    assert result["sharpe_ratio"] is None
    assert all(point["equity"] == 100_000.0 for point in bt.equity_curve)

    fee_bt = engine(commission=0.000123456789, min_commission=0, slippage=0)
    fee_bt.run(
        SignalByDate({dates[0]: {"000001": ("BUY", 100)}}),
        {"000001": bars(dates)},
    )
    assert fee_bt.equity_curve[1]["cash"] != round(fee_bt.equity_curve[1]["cash"], 2)


def test_suspension_missing_open_and_directional_locked_limits_are_recorded() -> None:
    dates = ["2026-07-01", "2026-07-02"]
    suspended = bars(dates, volumes=[1000, 0])
    missing = bars(dates)
    missing.loc[1, "open"] = float("nan")
    locked = bars(dates, opens=[10, 11], closes=[10, 11])
    locked.loc[1, ["high", "low"]] = [11, 11]
    signals = {
        dates[0]: {
            "000001": ("BUY", 100),
            "600000": ("BUY", 100),
            "000002": ("BUY", 100),
        }
    }
    bt = engine()
    bt.run(
        SignalByDate(signals),
        {"000001": suspended, "600000": missing, "000002": locked},
    )

    assert {reject.reason for reject in bt.rejected_orders} == {
        "suspended",
        "missing_open_price",
        "limit_up_locked",
    }


def test_board_limits_and_default_stamp_tax() -> None:
    assert AShareRules.limit_rate("600000") == pytest.approx(0.10)
    assert AShareRules.limit_rate("600000", {"is_st": True}) == pytest.approx(0.05)
    assert AShareRules.limit_rate("688001") == pytest.approx(0.20)
    assert AShareRules.limit_rate("300001") == pytest.approx(0.20)
    assert AShareRules.limit_rate("830001") == pytest.approx(0.30)
    assert BacktestEngine("2026-07-01", "2026-07-02").stamp_tax == pytest.approx(0.0005)


def test_star_market_buy_rejects_100_and_accepts_200_shares() -> None:
    dates = ["2026-07-01", "2026-07-02"]
    market = {"688001": bars(dates, closes=[10, 10])}

    rejected = engine().run(
        SignalByDate({dates[0]: {"688001": ("BUY", 100)}}), market
    )
    assert rejected["total_fills"] == 0

    bt = engine()
    accepted = bt.run(
        SignalByDate({dates[0]: {"688001": ("BUY", 200)}}), market
    )
    assert accepted["total_fills"] == 1
    assert bt.ledger.shares_owned("688001") == 200


def test_model_score_strategy_zeros_exits_and_redistributes_affordable_names() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-06"]
    scores = {
        dates[0]: {"000001": 3, "600000": 2},
        dates[1]: {"688001": 5, "600000": 4},
    }
    market = {
        "000001": bars(dates, closes=[10, 10, 10, 10]),
        "600000": bars(dates, closes=[10, 10, 10, 10]),
        # One lot costs more than the entire account.
        "688001": bars(dates, opens=[2000] * 4, closes=[2000] * 4),
    }
    strategy = ModelScoreStrategy(scores, top_n=2, rebalance_freq=1)
    bt = engine()
    bt.run(strategy, market)

    assert bt.ledger.shares_owned("000001") == 0
    assert bt.ledger.shares_owned("688001") == 0
    assert bt.ledger.shares_owned("600000") > 0
    assert any(trade.code == "000001" and trade.action == "SELL" for trade in bt.trades)


def test_model_score_strategy_rebalances_on_score_dates_not_bar_counts() -> None:
    """Regression: 调仓日由分数表驱动, 而非 bar_count % rebalance_freq。

    分数采样日与 bar 计数天然错位一个交易日 (采样从索引 0 起, bar 计数从 1 起)。
    旧实现 ``bar_count % freq`` 在分数存在的日子永远不调仓, 导致回测 0 交易。
    """
    dates = ["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-06", "2026-07-07"]
    # 分数只在第 2 个交易日 (bar_count=2), 2 % 3 != 0 — 旧逻辑永不调仓
    scores = {dates[1]: {"000001": 5, "600000": 4}}
    market = {
        "000001": bars(dates, closes=[10] * 5),
        "600000": bars(dates, closes=[20] * 5),
    }
    strategy = ModelScoreStrategy(scores, top_n=1, rebalance_freq=3)
    bt = engine()
    result = bt.run(strategy, market)

    assert result["total_fills"] >= 1
    assert bt.ledger.shares_owned("000001") > 0


def test_model_score_strategy_no_trades_without_matching_score_dates() -> None:
    """分数表为空或日期不匹配时, 策略不得产生任何交易。"""
    dates = ["2026-07-01", "2026-07-02", "2026-07-03"]
    market = {
        "000001": bars(dates, closes=[10] * 3),
        "600000": bars(dates, closes=[20] * 3),
    }
    strategy = ModelScoreStrategy({}, top_n=2, rebalance_freq=1)
    bt = engine()
    result = bt.run(strategy, market)

    assert result["total_fills"] == 0
    assert bt.ledger.equity == bt.ledger.cash_available


def test_benchmark_metrics_and_optional_end_liquidation() -> None:
    dates = ["2026-07-01", "2026-07-02", "2026-07-03"]
    benchmark = pd.Series([100, 101, 102], index=pd.to_datetime(dates))
    bt = engine(liquidate_at_end=True)
    result = bt.run(
        SignalByDate({dates[0]: {"000001": ("BUY", 100)}}),
        {"000001": bars(dates, closes=[10, 11, 12])},
        benchmark=benchmark,
    )

    assert "benchmark_return" in result
    assert "excess_return" in result
    assert result["benchmark_return"] == pytest.approx(2.0)
    assert bt.ledger.shares_owned("000001") == 0
    assert bt.trades[-1].action == "SELL"


def test_preindexed_simple_run_speed_sanity() -> None:
    dates = pd.bdate_range("2026-01-01", periods=120).strftime("%Y-%m-%d").tolist()
    market = {
        f"{index:06d}": bars(dates, closes=[10 + index / 1000] * len(dates))
        for index in range(100)
    }
    bt = BacktestEngine(dates[0], dates[-1], commission=0, min_commission=0, slippage=0)

    started = time.perf_counter()
    bt.run(SignalByDate({}), market)
    elapsed = time.perf_counter() - started

    assert bt._indexed_bar_count == 12_000
    assert elapsed < 3.0

"""Trusted A-share backtesting built on the canonical portfolio ledger.

``Strategy.on_bar`` is called after the close of session *t*.  Its returned
orders are queued and, by default, attempted at the raw open of session
*t + 1*.  Target-weight signals are mappings of ``code -> weight``; an
explicit zero target exits an existing holding while omitted codes are left
unchanged.  Explicit share orders remain supported as
``code -> ("BUY" | "SELL", shares)``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from quant.core.logging import get_logger
from quant.portfolio import (
    LOT_SIZE,
    IneligibleSharesError,
    InsufficientCashError,
    PortfolioLedger,
    PortfolioLedgerError,
    TradeFees,
    minimum_buy_shares,
)

logger = get_logger(__name__)


@dataclass
class Trade:
    """One executed fill.

    ``price`` is the actual fill price after slippage.  ``reference_price``
    is the unadjusted OHLC execution price, so slippage can be reconciled
    independently from ledger fees.
    """

    date: str
    code: str
    action: str
    price: float
    shares: int
    cost: float
    commission: float
    stamp_tax: float
    slippage: float
    pnl: float = 0.0
    pnl_pct: float = 0.0
    hold_days: int = 0
    signal_date: str = ""
    reference_price: float = 0.0
    gross_amount: float = 0.0

    @property
    def side(self) -> str:
        return self.action

    @property
    def hold_sessions(self) -> int:
        return self.hold_days


@dataclass
class Position:
    """Merged read-only view of the canonical ledger lots for one code."""

    code: str
    entry_price: float
    entry_date: str
    shares: int
    current_price: float = 0.0
    eligible_shares: int = 0

    @property
    def market_value(self) -> float:
        return self.current_price * self.shares

    @property
    def cost_basis(self) -> float:
        return self.entry_price * self.shares

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis

    @property
    def unrealized_pnl_pct(self) -> float:
        return self.unrealized_pnl / self.cost_basis if self.cost_basis > 0 else 0.0


@dataclass
class PortfolioSnapshot:
    date: str
    cash: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    total_value: float = 0.0

    @property
    def equity(self) -> float:
        return self.cash + sum(position.market_value for position in self.positions.values())


@dataclass(frozen=True)
class PendingOrder:
    signal_date: str
    code: str
    signal: Any


@dataclass(frozen=True)
class OrderRejection:
    date: str
    signal_date: str
    code: str
    action: str
    reason: str
    shares: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "signal_date": self.signal_date,
            "code": self.code,
            "action": self.action,
            "reason": self.reason,
            "shares": self.shares,
            "detail": self.detail,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass(frozen=True)
class _Bar:
    date: str
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None
    prev_close: float | None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _ExecutionPlan:
    order: PendingOrder
    side: str
    shares: int
    reference_price: float
    bar: _Bar


class Strategy:
    """Strategy interface compatible with the original ``on_bar`` contract.

    ``on_bar(date, prices, features)`` runs after the close.  Signals returned
    from it do not trade on that bar: they are queued for the next trading
    session's raw open.  A numeric signal is a target portfolio weight, not a
    buy/sell amount.  Return an explicit ``0.0`` target to exit a holding.
    """

    def __init__(self, name: str = "BaseStrategy") -> None:
        self.name = name
        self.engine: Optional["BacktestEngine"] = None

    def on_start(self) -> None:
        pass

    def on_bar(
        self,
        date: str,
        prices: dict[str, float],
        features: Optional[pd.DataFrame],
    ) -> dict:
        return {}

    def on_order_filled(self, trade: Trade) -> None:
        pass

    def on_end(self) -> None:
        pass


class AShareRules:
    """Board-aware A-share lots and daily price limits."""

    LOT_SIZE = LOT_SIZE
    T_PLUS_1 = True
    LIMIT_UP_DOWN = 0.10
    STAMP_TAX_SELL = 0.0005
    STAMP_TAX_BUY = 0.0

    @staticmethod
    def round_shares(shares: float) -> int:
        if not isinstance(shares, Real) or not math.isfinite(float(shares)):
            return 0
        return max(0, int(float(shares) // LOT_SIZE) * LOT_SIZE)

    @staticmethod
    def limit_rate(code: str = "", metadata: Mapping[str, Any] | None = None) -> float:
        metadata = metadata or {}
        override = _finite_or_none(metadata.get("limit_pct"))
        if override is not None and override > 0:
            return override / 100.0 if override > 1 else override

        name = str(metadata.get("name", metadata.get("security_name", ""))).upper()
        if _truthy(metadata.get("is_st")) or _truthy(metadata.get("st")) or "ST" in name:
            return 0.05

        raw_code = str(code).upper()
        digits_match = re.search(r"\d{6}", raw_code)
        digits = digits_match.group(0) if digits_match else raw_code
        exchange = str(metadata.get("exchange", metadata.get("market", ""))).upper()
        if ".BJ" in raw_code or exchange in {"BJ", "BSE", "BEIJING"}:
            return 0.30
        if digits.startswith(("4", "8", "92")):
            return 0.30
        if digits.startswith(("688", "300", "301")):
            return 0.20
        return 0.10

    @classmethod
    def limit_price(
        cls,
        prev_close: float,
        is_up: bool = True,
        code: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> float:
        rate = cls.limit_rate(code, metadata)
        return round(float(prev_close) * (1 + rate if is_up else 1 - rate), 2)

    @classmethod
    def can_trade(
        cls,
        price: float,
        prev_close: float,
        code: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        lower = cls.limit_price(prev_close, False, code, metadata)
        upper = cls.limit_price(prev_close, True, code, metadata)
        return lower <= price <= upper

    @classmethod
    def locked_limit_reason(cls, code: str, side: str, bar: _Bar) -> str | None:
        if bar.prev_close is None or bar.prev_close <= 0:
            return None
        upper = cls.limit_price(bar.prev_close, True, code, bar.metadata)
        lower = cls.limit_price(bar.prev_close, False, code, bar.metadata)
        tolerance = 0.005000001

        if side == "BUY" and bar.open is not None and bar.open >= upper - tolerance:
            if bar.low is not None and bar.low >= upper - tolerance:
                return "limit_up_locked"
        if side == "SELL" and bar.open is not None and bar.open <= lower + tolerance:
            if bar.high is not None and bar.high <= lower + tolerance:
                return "limit_down_locked"
        return None


class BacktestEngine:
    """Event-driven A-share backtest with next-open execution.

    State is recreated for every :meth:`run`, so an engine instance can be
    safely reused.  OHLCV is indexed once by date and code before simulation.
    Portfolio accounting, owned shares, marks, fees, FIFO PnL and T+1 lots are
    all sourced from :class:`quant.portfolio.PortfolioLedger`.
    """

    def __init__(
        self,
        start: str,
        end: str,
        initial_capital: float = 100_000.0,
        commission: float = 0.00025,
        min_commission: float = 5.0,
        stamp_tax: float = 0.0005,
        slippage: float = 0.001,
        enable_t1: bool = True,
        enable_limit_check: bool = True,
        liquidate_at_end: bool = False,
        benchmark: Any = None,
        risk_free_rate: float = 0.02,
    ) -> None:
        self.start_date = pd.Timestamp(start).normalize()
        self.end_date = pd.Timestamp(end).normalize()
        if self.end_date < self.start_date:
            raise ValueError("end must be on or after start")
        if initial_capital < 0 or not math.isfinite(float(initial_capital)):
            raise ValueError("initial_capital must be a finite non-negative number")
        for name, value in {
            "commission": commission,
            "min_commission": min_commission,
            "stamp_tax": stamp_tax,
            "slippage": slippage,
        }.items():
            if value < 0 or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite non-negative number")

        self.initial_capital = float(initial_capital)
        self.commission = float(commission)
        self.min_commission = float(min_commission)
        self.stamp_tax = float(stamp_tax)
        self.slippage = float(slippage)
        self.enable_t1 = bool(enable_t1)
        self.enable_limit_check = bool(enable_limit_check)
        self.liquidate_at_end = bool(liquidate_at_end)
        self.benchmark = benchmark
        self.risk_free_rate = float(risk_free_rate)
        self._reset_state()

    def _reset_state(self) -> None:
        self.ledger = PortfolioLedger(self.initial_capital)
        self.trades: list[Trade] = []
        self.equity_curve: list[dict[str, Any]] = []
        self.pending_orders: list[PendingOrder] = []
        self.rejected_orders: list[OrderRejection] = []
        self._bars_by_date: dict[str, dict[str, _Bar]] = {}
        self._trading_dates: list[str] = []
        self._session_index: dict[str, int] = {}
        self._benchmark_prices: dict[str, float] = {}
        self._benchmark_curve: list[dict[str, Any]] = []
        self._benchmark_base: float | None = None
        self._last_benchmark_price: float | None = None
        self._strategy: Any = None
        self._current_date: str | None = None
        self._indexed_bar_count = 0

    @property
    def cash(self) -> float:
        return self.ledger.cash_available

    @property
    def positions(self) -> dict[str, Position]:
        as_of = self._current_date or self.start_date.strftime("%Y-%m-%d")
        result: dict[str, Position] = {}
        for code, lots in self.ledger.lots.items():
            shares = self.ledger.shares_owned(code)
            if not shares:
                continue
            gross_basis = sum(lot.price * lot.shares for lot in lots)
            result[code] = Position(
                code=code,
                entry_price=gross_basis / shares,
                entry_date=min(lot.acquired_date for lot in lots).isoformat(),
                shares=shares,
                current_price=self.ledger.mark_prices[code],
                eligible_shares=(
                    self.ledger.eligible_shares(code, as_of) if self.enable_t1 else shares
                ),
            )
        return result

    @property
    def order_rejections(self) -> list[OrderRejection]:
        return self.rejected_orders

    @property
    def rejections(self) -> list[OrderRejection]:
        return self.rejected_orders

    def estimate_one_lot_cost(self, code: str, reference_price: float) -> float:
        del code
        fill_price = float(reference_price) * (1 + self.slippage)
        gross = fill_price * LOT_SIZE
        return gross + max(gross * self.commission, self.min_commission)

    def run(
        self,
        strategy: Strategy,
        klines: dict[str, pd.DataFrame],
        features: Optional[pd.DataFrame] = None,
        benchmark_code: str = "000300",
        *,
        benchmark: Any = None,
        liquidate_at_end: bool | None = None,
    ) -> dict[str, Any]:
        """Run one isolated simulation.

        ``klines`` maps code to raw OHLCV frames.  Orders emitted after close
        on a date are attempted at the following global trading session's raw
        open.  ``benchmark`` may be a date-indexed Series/mapping, an OHLCV
        DataFrame, or a code present in ``klines``.
        """

        self._reset_state()
        self._strategy = strategy
        try:
            strategy.engine = self
        except (AttributeError, TypeError):
            pass

        self._bars_by_date = self._preindex_klines(klines)
        self._trading_dates = sorted(self._bars_by_date)
        self._session_index = {date: index for index, date in enumerate(self._trading_dates)}
        selected_benchmark = self.benchmark if benchmark is None else benchmark
        self._benchmark_prices = self._prepare_benchmark(
            selected_benchmark, benchmark_code, klines
        )

        logger.info(
            "回测: %s ~ %s, %d 个交易日, %d 只股票",
            self.start_date.date(),
            self.end_date.date(),
            len(self._trading_dates),
            len(klines),
        )

        on_start = getattr(strategy, "on_start", None)
        if callable(on_start):
            on_start()

        for date in self._trading_dates:
            self._current_date = date
            bars = self._bars_by_date[date]

            # Previous-close marks are replaced by today's raw open before
            # target orders are sized and filled.
            self._mark_owned_at_open(bars)
            self._execute_pending(date, bars)

            # Closing marks include every owned lot, including shares bought
            # this morning but not yet eligible to sell.
            self._mark_owned_at_close(bars)
            close_prices = {
                code: bar.close
                for code, bar in bars.items()
                if bar.close is not None and bar.close > 0
            }

            on_bar = getattr(strategy, "on_bar", None)
            signals = on_bar(date, close_prices, features) if callable(on_bar) else {}
            self._queue_signals(date, signals)
            self._record_snapshot(date)

        do_liquidate = self.liquidate_at_end if liquidate_at_end is None else liquidate_at_end
        if do_liquidate and self._trading_dates:
            self._liquidate(self._trading_dates[-1])
            self._record_snapshot(self._trading_dates[-1], replace=True)

        on_end = getattr(strategy, "on_end", None)
        if callable(on_end):
            on_end()
        return self._calculate_metrics()

    def _preindex_klines(self, klines: Mapping[str, pd.DataFrame]) -> dict[str, dict[str, _Bar]]:
        if not isinstance(klines, Mapping):
            raise TypeError("klines must map code to a DataFrame")
        indexed: dict[str, dict[str, _Bar]] = {}
        metadata_names = (
            "is_st",
            "st",
            "name",
            "security_name",
            "exchange",
            "market",
            "limit_pct",
            "suspended",
            "is_suspended",
            "trade_status",
            "trading_status",
        )

        for raw_code, source in klines.items():
            code = str(raw_code)
            if not isinstance(source, pd.DataFrame) or source.empty:
                continue
            frame = source
            columns = {str(column).lower(): column for column in frame.columns}
            if "date" in columns:
                dates = pd.to_datetime(frame[columns["date"]], errors="coerce")
            else:
                dates = pd.to_datetime(frame.index, errors="coerce")
            order = np.argsort(dates.to_numpy(), kind="stable")

            def values(name: str) -> np.ndarray | None:
                column = columns.get(name)
                return frame[column].to_numpy() if column is not None else None

            opens = values("open")
            highs = values("high")
            lows = values("low")
            closes = values("close")
            volumes = values("volume")
            if volumes is None:
                volumes = values("vol")
            supplied_prev = values("prev_close")
            if supplied_prev is None:
                supplied_prev = values("pre_close")
            metadata_values = {
                name: values(name) for name in metadata_names if name in columns
            }
            previous_close: float | None = None

            for raw_index in order:
                index = int(raw_index)
                timestamp = dates.iloc[index] if hasattr(dates, "iloc") else dates[index]
                if pd.isna(timestamp):
                    continue
                date = pd.Timestamp(timestamp).normalize()
                close = _array_float(closes, index)
                explicit_prev = _array_float(supplied_prev, index)
                bar_prev = explicit_prev if explicit_prev is not None else previous_close
                if close is not None and close > 0:
                    previous_close = close
                if date < self.start_date or date > self.end_date:
                    continue
                date_string = date.strftime("%Y-%m-%d")
                metadata = {
                    name: array[index]
                    for name, array in metadata_values.items()
                    if array is not None and not _missing(array[index])
                }
                bar = _Bar(
                    date=date_string,
                    open=_array_float(opens, index),
                    high=_array_float(highs, index),
                    low=_array_float(lows, index),
                    close=close,
                    volume=_array_float(volumes, index),
                    prev_close=bar_prev,
                    metadata=metadata,
                )
                indexed.setdefault(date_string, {})[code] = bar
                self._indexed_bar_count += 1
        return indexed

    def _prepare_benchmark(
        self,
        benchmark: Any,
        benchmark_code: str,
        klines: Mapping[str, pd.DataFrame],
    ) -> dict[str, float]:
        source = benchmark
        if source is None and benchmark_code in klines:
            source = benchmark_code
        if isinstance(source, str):
            if source in self._bars_by_date.get(self._trading_dates[0], {}) if self._trading_dates else False:
                pass
            if source in klines:
                return {
                    date: bars[source].close
                    for date, bars in self._bars_by_date.items()
                    if source in bars and bars[source].close is not None
                }
            return {}
        if isinstance(source, pd.DataFrame):
            return _frame_close_prices(source, self.start_date, self.end_date)
        if isinstance(source, pd.Series):
            return _mapping_prices(source.to_dict(), self.start_date, self.end_date)
        if isinstance(source, Mapping):
            if benchmark_code in source and isinstance(source[benchmark_code], pd.DataFrame):
                return _frame_close_prices(source[benchmark_code], self.start_date, self.end_date)
            return _mapping_prices(source, self.start_date, self.end_date)
        return {}

    def _mark_owned_at_open(self, bars: Mapping[str, _Bar]) -> None:
        for code in list(self.ledger.lots):
            bar = bars.get(code)
            if bar is not None and bar.open is not None and bar.open > 0:
                self.ledger.set_mark(code, bar.open)

    def _mark_owned_at_close(self, bars: Mapping[str, _Bar]) -> None:
        for code in list(self.ledger.lots):
            bar = bars.get(code)
            if bar is not None and bar.close is not None and bar.close > 0:
                self.ledger.set_mark(code, bar.close)

    def _queue_signals(self, date: str, signals: Any) -> None:
        if signals is None:
            return
        if not isinstance(signals, Mapping):
            raise TypeError("Strategy.on_bar must return a mapping or None")
        for code, signal in signals.items():
            self.pending_orders.append(PendingOrder(date, str(code), signal))

    def _execute_pending(self, date: str, bars: Mapping[str, _Bar]) -> None:
        if not self.pending_orders:
            return
        orders = self.pending_orders
        self.pending_orders = []
        sizing_equity = self.ledger.equity
        plans: list[_ExecutionPlan] = []
        for order in orders:
            plan = self._plan_order(date, order, bars.get(order.code), sizing_equity)
            if plan is not None:
                plans.append(plan)

        # Cash from exits is available to buys at the same next-open event.
        for plan in plans:
            if plan.side == "SELL":
                self._execute_sell(date, plan)
        for plan in plans:
            if plan.side == "BUY":
                self._execute_buy(date, plan)

    def _plan_order(
        self,
        date: str,
        order: PendingOrder,
        bar: _Bar | None,
        sizing_equity: float,
    ) -> _ExecutionPlan | None:
        action_hint = "TARGET" if isinstance(order.signal, Real) else "ORDER"
        issue = self._bar_issue(bar)
        if issue is not None:
            self._reject(date, order, action_hint, issue)
            return None
        assert bar is not None and bar.open is not None
        price = bar.open
        signal = order.signal

        if isinstance(signal, Real) and not isinstance(signal, bool):
            target_weight = float(signal)
            if not math.isfinite(target_weight) or target_weight < 0:
                self._reject(date, order, "TARGET", "invalid_target_weight")
                return None
            owned = self.ledger.shares_owned(order.code)
            target_shares = AShareRules.round_shares(target_weight * sizing_equity / price)
            minimum = minimum_buy_shares(order.code)
            if target_weight > 0 and target_shares < minimum:
                reason = (
                    "unaffordable_one_lot"
                    if minimum == LOT_SIZE
                    else "unaffordable_minimum_lot"
                )
                self._reject(date, order, "BUY", reason, minimum)
                return None
            difference = target_shares - owned
            if difference == 0:
                return None
            side = "BUY" if difference > 0 else "SELL"
            return _ExecutionPlan(order, side, abs(difference), price, bar)

        if isinstance(signal, (tuple, list)) and len(signal) >= 2:
            side = str(signal[0]).upper()
            raw_shares = signal[1]
            if side not in {"BUY", "SELL"}:
                self._reject(date, order, side or "ORDER", "invalid_action")
                return None
            if isinstance(raw_shares, bool) or not isinstance(raw_shares, Real):
                self._reject(date, order, side, "invalid_shares")
                return None
            numeric_shares = float(raw_shares)
            if not math.isfinite(numeric_shares) or numeric_shares <= 0 or not numeric_shares.is_integer():
                self._reject(date, order, side, "invalid_shares")
                return None
            shares = int(numeric_shares)
            if side == "BUY":
                shares = AShareRules.round_shares(shares)
                if shares < minimum_buy_shares(order.code):
                    self._reject(date, order, side, "invalid_lot_size", int(numeric_shares))
                    return None
            return _ExecutionPlan(order, side, shares, price, bar)

        self._reject(date, order, action_hint, "invalid_signal")
        return None

    @staticmethod
    def _bar_issue(bar: _Bar | None) -> str | None:
        if bar is None:
            return "missing_price"
        metadata = bar.metadata
        status = str(metadata.get("trade_status", metadata.get("trading_status", ""))).lower()
        if (
            _truthy(metadata.get("suspended"))
            or _truthy(metadata.get("is_suspended"))
            or status in {"suspended", "停牌", "halted"}
            or (bar.volume is not None and bar.volume <= 0)
        ):
            return "suspended"
        if bar.open is None or bar.open <= 0:
            return "missing_open_price"
        return None

    def _execute_buy(self, date: str, plan: _ExecutionPlan) -> Trade | None:
        locked = (
            AShareRules.locked_limit_reason(plan.order.code, "BUY", plan.bar)
            if self.enable_limit_check
            else None
        )
        if locked:
            self._reject(date, plan.order, "BUY", locked, plan.shares)
            return None

        fill_price = plan.reference_price * (1 + self.slippage)
        max_shares = self._max_affordable_shares(fill_price)
        minimum = minimum_buy_shares(plan.order.code)
        if max_shares < minimum:
            reason = (
                "unaffordable_one_lot"
                if minimum == LOT_SIZE
                else "unaffordable_minimum_lot"
            )
            self._reject(
                date,
                plan.order,
                "BUY",
                reason,
                plan.shares,
                f"cash={self.ledger.cash_available:.12g}",
            )
            return None
        shares = min(AShareRules.round_shares(plan.shares), max_shares)
        if shares < minimum:
            reason = (
                "unaffordable_one_lot"
                if minimum == LOT_SIZE
                else "unaffordable_minimum_lot"
            )
            self._reject(date, plan.order, "BUY", reason, plan.shares)
            return None

        gross = fill_price * shares
        commission = max(gross * self.commission, self.min_commission)
        try:
            fill = self.ledger.buy(
                plan.order.code,
                fill_price,
                shares,
                date,
                fees=TradeFees(commission=commission),
            )
        except InsufficientCashError as exc:
            self._reject(date, plan.order, "BUY", "insufficient_cash", shares, str(exc))
            return None
        if not self.enable_t1:
            self.ledger.lots[plan.order.code][-1].eligible_sell_date = fill.trade_date

        slippage_cost = (fill_price - plan.reference_price) * shares
        trade = Trade(
            date=date,
            signal_date=plan.order.signal_date,
            code=plan.order.code,
            action="BUY",
            price=fill_price,
            reference_price=plan.reference_price,
            shares=shares,
            gross_amount=gross,
            cost=gross + commission,
            commission=commission,
            stamp_tax=0.0,
            slippage=slippage_cost,
        )
        self._record_trade(trade)
        return trade

    def _execute_sell(self, date: str, plan: _ExecutionPlan) -> Trade | None:
        code = plan.order.code
        owned = self.ledger.shares_owned(code)
        if owned <= 0:
            self._reject(date, plan.order, "SELL", "no_position", plan.shares)
            return None

        locked = (
            AShareRules.locked_limit_reason(code, "SELL", plan.bar)
            if self.enable_limit_check
            else None
        )
        if locked:
            self._reject(date, plan.order, "SELL", locked, plan.shares)
            return None

        requested = min(plan.shares, owned)
        eligible = self.ledger.eligible_shares(code, date) if self.enable_t1 else owned
        shares = min(requested, eligible)
        if shares <= 0:
            self._reject(date, plan.order, "SELL", "t1_ineligible", requested)
            return None
        blocked = requested - shares
        if blocked:
            self._reject(date, plan.order, "SELL", "t1_ineligible", blocked, "eligible portion filled")
        if plan.shares > owned:
            self._reject(
                date,
                plan.order,
                "SELL",
                "insufficient_shares",
                plan.shares - owned,
                "owned portion filled",
            )

        fill_price = plan.reference_price * (1 - self.slippage)
        gross = fill_price * shares
        commission = max(gross * self.commission, self.min_commission)
        stamp_tax = gross * self.stamp_tax
        hold_sessions = self._holding_sessions(code, shares, date)
        try:
            fill = self.ledger.sell(
                code,
                fill_price,
                shares,
                date,
                fees=TradeFees(commission=commission, stamp_tax=stamp_tax),
            )
        except IneligibleSharesError as exc:
            self._reject(date, plan.order, "SELL", "t1_ineligible", shares, str(exc))
            return None
        except PortfolioLedgerError as exc:
            self._reject(date, plan.order, "SELL", "ledger_rejected", shares, str(exc))
            return None

        net = gross - commission - stamp_tax
        consumed_basis = net - fill.realized_pnl
        slippage_cost = (plan.reference_price - fill_price) * shares
        trade = Trade(
            date=date,
            signal_date=plan.order.signal_date,
            code=code,
            action="SELL",
            price=fill_price,
            reference_price=plan.reference_price,
            shares=shares,
            gross_amount=gross,
            cost=net,
            commission=commission,
            stamp_tax=stamp_tax,
            slippage=slippage_cost,
            pnl=fill.realized_pnl,
            pnl_pct=fill.realized_pnl / consumed_basis if consumed_basis > 0 else 0.0,
            hold_days=hold_sessions,
        )
        self._record_trade(trade)
        return trade

    def _max_affordable_shares(self, fill_price: float) -> int:
        """O(1) 最大可买股数 (100股整数倍), 覆盖最低佣金与比例佣金两档。"""
        cash = self.ledger.cash_available
        if cash <= 0 or fill_price <= 0:
            return 0
        # 候选1: 按最低佣金计费时可买的最大手数
        candidate_min_comm = AShareRules.round_shares((cash - self.min_commission) / fill_price)
        # 候选2: 按比例佣金计费时可买的最大手数
        candidate_rate = AShareRules.round_shares(
            cash / (fill_price * (1 + self.commission))
        )
        for candidate in (candidate_rate, candidate_min_comm):
            if candidate < LOT_SIZE:
                continue
            gross = fill_price * candidate
            commission = max(gross * self.commission, self.min_commission)
            if gross + commission <= cash or math.isclose(gross + commission, cash, abs_tol=1e-9):
                return candidate
        return 0

    def _holding_sessions(self, code: str, shares: int, sell_date: str) -> int:
        remaining = shares
        weighted_sessions = 0
        sold_session = self._session_index.get(sell_date, 0)
        for lot in self.ledger.lots.get(code, []):
            if self.enable_t1 and lot.eligible_sell_date > pd.Timestamp(sell_date).date():
                continue
            consumed = min(remaining, lot.shares)
            acquired = lot.acquired_date.isoformat()
            acquired_session = self._session_index.get(acquired, sold_session)
            weighted_sessions += consumed * max(0, sold_session - acquired_session)
            remaining -= consumed
            if remaining == 0:
                break
        return int(round(weighted_sessions / shares)) if shares else 0

    def _record_trade(self, trade: Trade) -> None:
        self.trades.append(trade)
        callback = getattr(self._strategy, "on_order_filled", None)
        if callable(callback):
            callback(trade)

    def _reject(
        self,
        date: str,
        order: PendingOrder,
        action: str,
        reason: str,
        shares: int = 0,
        detail: str = "",
    ) -> None:
        self.rejected_orders.append(
            OrderRejection(
                date=date,
                signal_date=order.signal_date,
                code=order.code,
                action=action,
                reason=reason,
                shares=int(shares),
                detail=detail,
            )
        )

    def _record_snapshot(self, date: str, *, replace: bool = False) -> None:
        benchmark_price = self._benchmark_prices.get(date, self._last_benchmark_price)
        benchmark_equity: float | None = None
        if benchmark_price is not None and benchmark_price > 0:
            self._last_benchmark_price = benchmark_price
            if self._benchmark_base is None:
                self._benchmark_base = benchmark_price
            benchmark_equity = self.initial_capital * benchmark_price / self._benchmark_base

        snapshot = {
            "date": date,
            "cash": self.ledger.cash_available,
            "equity": self.ledger.equity,
            "positions": len(self.ledger.lots),
        }
        if benchmark_equity is not None:
            snapshot["benchmark"] = benchmark_equity

        benchmark_point = {
            "date": date,
            "price": benchmark_price,
            "equity": benchmark_equity,
        }
        if replace and self.equity_curve and self.equity_curve[-1]["date"] == date:
            self.equity_curve[-1] = snapshot
            if self._benchmark_curve:
                self._benchmark_curve[-1] = benchmark_point
        else:
            self.equity_curve.append(snapshot)
            self._benchmark_curve.append(benchmark_point)

    def _liquidate(self, date: str) -> None:
        bars = self._bars_by_date[date]
        for code in list(self.ledger.lots):
            bar = bars.get(code)
            if bar is None or bar.close is None or bar.close <= 0:
                order = PendingOrder(date, code, ("SELL", self.ledger.shares_owned(code)))
                self._reject(date, order, "SELL", "missing_close_price", order.signal[1])
                continue
            close_bar = _Bar(
                date=bar.date,
                open=bar.close,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                prev_close=bar.prev_close,
                metadata=bar.metadata,
            )
            order = PendingOrder(date, code, ("SELL", self.ledger.shares_owned(code)))
            issue = self._bar_issue(close_bar)
            if issue:
                self._reject(date, order, "SELL", issue, order.signal[1])
                continue
            self._execute_sell(
                date,
                _ExecutionPlan(order, "SELL", order.signal[1], bar.close, close_bar),
            )

    # Compatibility helpers for callers that used the old private fill methods.
    def _buy(self, date: str, code: str, price: float, shares: int) -> Trade | None:
        bar = _Bar(date, price, price, price, price, None, None, {})
        return self._execute_buy(
            date,
            _ExecutionPlan(PendingOrder(date, code, ("BUY", shares)), "BUY", shares, price, bar),
        )

    def _sell(self, date: str, code: str, price: float, shares: int) -> Trade | None:
        bar = _Bar(date, price, price, price, price, None, None, {})
        return self._execute_sell(
            date,
            _ExecutionPlan(PendingOrder(date, code, ("SELL", shares)), "SELL", shares, price, bar),
        )

    def _calculate_metrics(self) -> dict[str, Any]:
        if not self.equity_curve:
            return {
                "error": "无交易数据",
                "total_trades": 0,
                "total_fills": 0,
                "total_roundtrips": 0,
                "rejected_orders": len(self.rejected_orders),
            }

        equity_values = np.asarray([point["equity"] for point in self.equity_curve], dtype=float)
        dates = [point["date"] for point in self.equity_curve]
        previous = np.concatenate(([self.initial_capital], equity_values[:-1]))
        returns = np.divide(
            equity_values - previous,
            previous,
            out=np.zeros_like(equity_values),
            where=previous != 0,
        )
        total_return = equity_values[-1] / self.initial_capital - 1 if self.initial_capital else 0.0
        n_sessions = len(equity_values)
        annual_return = _annualize_return(total_return, n_sessions)
        daily_std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
        annual_volatility = daily_std * math.sqrt(252)
        sharpe: float | None = None
        if daily_std > 0 and math.isfinite(daily_std):
            sharpe = float((np.mean(returns) - self.risk_free_rate / 252) / daily_std * math.sqrt(252))

        downside = returns[returns < 0]
        downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
        sortino: float | None = None
        if downside_std > 0 and math.isfinite(downside_std):
            sortino = float(
                (np.mean(returns) - self.risk_free_rate / 252)
                / downside_std
                * math.sqrt(252)
            )

        curve_with_initial = np.concatenate(([self.initial_capital], equity_values))
        peaks = np.maximum.accumulate(curve_with_initial)
        drawdowns = np.divide(
            curve_with_initial - peaks,
            peaks,
            out=np.zeros_like(curve_with_initial),
            where=peaks != 0,
        )
        drawdown_index = int(np.argmin(drawdowns))
        max_drawdown = float(drawdowns[drawdown_index])
        max_drawdown_date = dates[drawdown_index - 1] if drawdown_index > 0 else dates[0]
        calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else None

        sells = [trade for trade in self.trades if trade.action == "SELL"]
        wins = [trade for trade in sells if trade.pnl > 0]
        losses = [trade for trade in sells if trade.pnl <= 0]
        win_rate = len(wins) / len(sells) if sells else 0.0
        avg_win = float(np.mean([trade.pnl for trade in wins])) if wins else 0.0
        avg_loss = abs(float(np.mean([trade.pnl for trade in losses]))) if losses else 0.0
        loss_sum = sum(trade.pnl for trade in losses)
        profit_factor = sum(trade.pnl for trade in wins) / abs(loss_sum) if loss_sum < 0 else None

        total_commission = sum(trade.commission for trade in self.trades)
        total_stamp_tax = sum(trade.stamp_tax for trade in self.trades)
        total_slippage = sum(trade.slippage for trade in self.trades)
        hold_values = [trade.hold_days for trade in sells]
        metrics: dict[str, Any] = {
            "total_return": total_return * 100,
            "annual_return": annual_return * 100,
            "final_equity": float(equity_values[-1]),
            "annual_volatility": annual_volatility * 100,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_drawdown * 100,
            "max_drawdown_date": max_drawdown_date,
            "calmar_ratio": calmar,
            # Backward-compatible total_trades is fill count; the explicit
            # fields remove ambiguity between fills and closing roundtrips.
            "total_trades": len(self.trades),
            "total_fills": len(self.trades),
            "total_roundtrips": len(sells),
            "round_trip_trades": len(sells),
            "win_rate": win_rate * 100,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "total_commission": total_commission,
            "total_stamp_tax": total_stamp_tax,
            "total_slippage": total_slippage,
            "total_transaction_costs": total_commission + total_stamp_tax + total_slippage,
            "avg_hold_days": float(np.mean(hold_values)) if hold_values else 0.0,
            "avg_hold_sessions": float(np.mean(hold_values)) if hold_values else 0.0,
            "rejected_orders": len(self.rejected_orders),
            "pending_orders": len(self.pending_orders),
        }
        self._add_benchmark_metrics(metrics, returns, total_return, n_sessions)
        return metrics

    def _add_benchmark_metrics(
        self,
        metrics: dict[str, Any],
        portfolio_returns: np.ndarray,
        portfolio_total_return: float,
        n_sessions: int,
    ) -> None:
        values = np.asarray(
            [
                point["equity"] if point["equity"] is not None else np.nan
                for point in self._benchmark_curve
            ],
            dtype=float,
        )
        valid = np.isfinite(values)
        if valid.sum() < 1:
            return
        valid_values = values[valid]
        benchmark_total = (
            valid_values[-1] / valid_values[0] - 1 if valid_values[0] != 0 else 0.0
        )
        benchmark_annual = _annualize_return(benchmark_total, int(valid.sum()))
        benchmark_returns = np.full_like(values, np.nan)
        valid_indices = np.flatnonzero(valid)
        previous_value: float | None = None
        for index in valid_indices:
            value = values[index]
            benchmark_returns[index] = 0.0 if previous_value is None else value / previous_value - 1
            previous_value = value
        active_mask = np.isfinite(benchmark_returns)
        active_returns = portfolio_returns[active_mask] - benchmark_returns[active_mask]
        tracking_std = (
            float(np.std(active_returns, ddof=1)) if len(active_returns) > 1 else 0.0
        )
        information_ratio = (
            float(np.mean(active_returns) / tracking_std * math.sqrt(252))
            if tracking_std > 0
            else None
        )
        metrics.update(
            {
                "benchmark_return": benchmark_total * 100,
                "benchmark_total_return": benchmark_total * 100,
                "benchmark_annual_return": benchmark_annual * 100,
                "excess_return": (portfolio_total_return - benchmark_total) * 100,
                "excess_annual_return": (metrics["annual_return"] / 100 - benchmark_annual) * 100,
                "tracking_error": tracking_std * math.sqrt(252) * 100,
                "information_ratio": information_ratio,
            }
        )

    def report(self, metrics: Mapping[str, Any]) -> None:
        def ratio(value: Any) -> str:
            return "N/A" if value is None else f"{value:.2f}"

        print("\n" + "=" * 60)
        print("  回 测 报 告")
        print("=" * 60)
        print(f"  总收益率:     {metrics['total_return']:>8.2f}%")
        print(f"  年化收益率:   {metrics['annual_return']:>8.2f}%")
        print(f"  最终权益:     ¥{metrics['final_equity']:>12,.2f}")
        print(f"  夏普比率:     {ratio(metrics.get('sharpe_ratio')):>8}")
        print(f"  最大回撤:     {metrics['max_drawdown']:>8.2f}%")
        print(f"  成交笔数:     {metrics['total_fills']:>8d}")
        print(f"  平仓笔数:     {metrics['total_roundtrips']:>8d}")
        print(f"  拒单笔数:     {metrics['rejected_orders']:>8d}")
        print(f"  总交易成本:   ¥{metrics['total_transaction_costs']:>10,.2f}")

    def plot_equity(self, metrics: dict | None = None) -> None:
        del metrics
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib 未安装，无法绘图")
            return
        equity = pd.DataFrame(self.equity_curve)
        if equity.empty:
            return
        equity["date"] = pd.to_datetime(equity["date"])
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        axes[0].plot(equity["date"], equity["equity"], label="Portfolio")
        if "benchmark" in equity:
            axes[0].plot(equity["date"], equity["benchmark"], label="Benchmark")
        axes[0].axhline(self.initial_capital, color="gray", linestyle="--", alpha=0.5)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        peaks = equity["equity"].cummax()
        drawdown = (equity["equity"] - peaks) / peaks * 100
        axes[1].fill_between(equity["date"], 0, drawdown, color="red", alpha=0.3)
        axes[1].set_ylabel("Drawdown (%)")
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


class TopNRebalanceStrategy(Strategy):
    """Top-N periodic target-weight rebalance strategy."""

    def __init__(
        self,
        top_n: int = 10,
        rebalance_freq: int = 5,
        score_func: Optional[Callable] = None,
    ) -> None:
        super().__init__(name=f"Top{top_n}Rebalance")
        if top_n <= 0 or rebalance_freq <= 0:
            raise ValueError("top_n and rebalance_freq must be positive")
        self.top_n = top_n
        self.rebalance_freq = rebalance_freq
        self.score_func = score_func
        self._bar_count = 0

    def on_start(self) -> None:
        self._bar_count = 0

    def on_bar(self, date: str, prices: dict[str, float], features: Any) -> dict[str, float]:
        self._bar_count += 1
        if self._bar_count % self.rebalance_freq:
            return {}
        scores: dict[str, float] = {}
        if features is not None and hasattr(features, "index"):
            candidate_dates = (date, pd.Timestamp(date))
            row = next((features.loc[item] for item in candidate_dates if item in features.index), None)
            if row is not None:
                for code in prices:
                    if code in getattr(row, "index", []):
                        value = _finite_or_none(row.loc[code])
                        if value is not None:
                            scores[code] = value
        if not scores and self.score_func:
            for code in prices:
                value = _finite_or_none(self.score_func(code))
                if value is not None:
                    scores[code] = value
        if not scores:
            return {}
        top_codes = sorted(scores, key=scores.get, reverse=True)[: self.top_n]
        selected = set(top_codes)
        signals = {
            code: 0.0 for code in self.engine.positions if code not in selected
        }
        weight = 1.0 / len(top_codes)
        signals.update({code: weight for code in top_codes})
        return signals


class ModelScoreStrategy(Strategy):
    """Rebalance into affordable Top-N names from precomputed model scores.

    ``scores`` maps ``date -> {code: score}``.  Expensive names for which one
    board lot cannot fit the redistributed equal-weight budget are omitted;
    weights are then redistributed equally over the remaining names.  Old
    holdings receive explicit zero targets.
    """

    def __init__(
        self,
        scores: Mapping[Any, Mapping[str, Real]],
        top_n: int = 10,
        rebalance_freq: int = 5,
        *,
        rebalance_days: int | None = None,
    ) -> None:
        super().__init__(name=f"ModelScoreTop{top_n}")
        if rebalance_days is not None:
            rebalance_freq = rebalance_days
        if top_n <= 0 or rebalance_freq <= 0:
            raise ValueError("top_n and rebalance_freq must be positive")
        self.scores = {_date_key(date): dict(values) for date, values in scores.items()}
        self.top_n = top_n
        self.rebalance_freq = rebalance_freq
        self._bar_count = 0

    def on_start(self) -> None:
        self._bar_count = 0

    def on_bar(self, date: str, prices: dict[str, float], features: Any) -> dict[str, float]:
        del features
        self._bar_count += 1
        # 调仓日由分数表驱动: 分数只在采样日存在, 采样日即调仓日。
        # 不能用 bar_count % rebalance_freq — bar_count 从 1 起而采样从 0 起,
        # 两者天然错位一个交易日, 会导致分数永远匹配不上调仓日。
        day_scores = self.scores.get(_date_key(date))
        if not day_scores:
            return {}
        ranked = [
            code
            for code, score in sorted(
                day_scores.items(),
                key=lambda item: _finite_or_none(item[1])
                if _finite_or_none(item[1]) is not None
                else -math.inf,
                reverse=True,
            )
            if code in prices and _finite_or_none(score) is not None
        ]
        equity = self.engine.ledger.equity
        selected: list[str] = []
        for count in range(min(self.top_n, len(ranked)), 0, -1):
            budget = equity / count if count else 0.0
            affordable = [
                code
                for code in ranked
                if self.engine.estimate_one_lot_cost(code, prices[code]) <= budget
            ]
            if len(affordable) >= count:
                selected = affordable[:count]
                break

        selected_set = set(selected)
        targets = {
            code: 0.0 for code in self.engine.positions if code not in selected_set
        }
        if selected:
            weight = 1.0 / len(selected)
            targets.update({code: weight for code in selected})
        return targets


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _array_float(values: np.ndarray | None, index: int) -> float | None:
    if values is None:
        return None
    return _finite_or_none(values[index])


def _missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "是", "st"}
    return bool(value) if not _missing(value) else False


def _date_key(value: Any) -> str:
    try:
        return pd.Timestamp(value).normalize().strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return str(value)


def _mapping_prices(
    source: Mapping[Any, Any], start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, float]:
    prices: dict[str, float] = {}
    for raw_date, raw_price in source.items():
        try:
            date = pd.Timestamp(raw_date).normalize()
        except (TypeError, ValueError):
            continue
        price = _finite_or_none(raw_price)
        if start <= date <= end and price is not None and price > 0:
            prices[date.strftime("%Y-%m-%d")] = price
    return prices


def _frame_close_prices(
    frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, float]:
    if frame.empty:
        return {}
    columns = {str(column).lower(): column for column in frame.columns}
    close_column = columns.get("close")
    if close_column is None:
        return {}
    dates = frame[columns["date"]] if "date" in columns else frame.index
    return _mapping_prices(dict(zip(dates, frame[close_column])), start, end)


def _annualize_return(total_return: float, sessions: int) -> float:
    if sessions <= 0:
        return 0.0
    if total_return <= -1:
        return -1.0
    return (1 + total_return) ** (252 / sessions) - 1

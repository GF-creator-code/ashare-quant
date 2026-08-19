"""Canonical, dependency-free portfolio accounting ledger."""

from __future__ import annotations

import json
import hashlib
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 2
LOT_SIZE = 100


def minimum_buy_shares(code: str) -> int:
    """Return the enforced minimum buy quantity for an A-share code."""
    return 200 if _code(code).startswith("688") else LOT_SIZE


class PortfolioLedgerError(ValueError):
    """Base class for rejected ledger operations."""


class ConcurrentLedgerUpdateError(PortfolioLedgerError):
    """Raised when a stale manager attempts to overwrite a newer ledger."""


class InsufficientCashError(PortfolioLedgerError):
    """Raised when a buy cannot be funded from available cash."""


class InsufficientSharesError(PortfolioLedgerError):
    """Raised when a sell exceeds total owned shares."""


class IneligibleSharesError(PortfolioLedgerError):
    """Raised when T+1 rules leave too few shares eligible to sell."""


def _finite_number(value: Any, field_name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PortfolioLedgerError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise PortfolioLedgerError(f"{field_name} must be a finite number")
    if minimum is not None and result < minimum:
        raise PortfolioLedgerError(f"{field_name} must be at least {minimum}")
    return result


def _positive_price(value: Any) -> float:
    result = _finite_number(value, "price")
    if result <= 0:
        raise PortfolioLedgerError("price must be positive")
    return result


def _positive_shares(value: Any, *, require_lot_size: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PortfolioLedgerError("shares must be a positive integer")
    if value <= 0:
        raise PortfolioLedgerError("shares must be a positive integer")
    if require_lot_size and value % LOT_SIZE:
        raise PortfolioLedgerError(f"buy shares must be a multiple of {LOT_SIZE}")
    return value


def _code(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PortfolioLedgerError("code must be a non-empty string")
    return value.strip()


def _date(value: date | datetime | str | None, field_name: str = "trade_date") -> date:
    if value is None:
        return date.today()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise PortfolioLedgerError(f"{field_name} must be an ISO date") from exc
    raise PortfolioLedgerError(f"{field_name} must be a date or ISO date string")


@dataclass(frozen=True)
class TradeFees:
    """Fees charged on a fill."""

    commission: float = 0.0
    stamp_tax: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "commission",
            _finite_number(self.commission, "commission", minimum=0.0),
        )
        object.__setattr__(
            self,
            "stamp_tax",
            _finite_number(self.stamp_tax, "stamp_tax", minimum=0.0),
        )

    @property
    def total(self) -> float:
        return self.commission + self.stamp_tax

    def to_dict(self) -> dict[str, float]:
        return {"commission": self.commission, "stamp_tax": self.stamp_tax}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TradeFees":
        return cls(
            commission=data.get("commission", 0.0),
            stamp_tax=data.get("stamp_tax", 0.0),
        )


@dataclass(frozen=True)
class TradeFill:
    """Immutable record of one completed buy or sell."""

    side: str
    code: str
    price: float
    shares: int
    trade_date: date
    fees: TradeFees = field(default_factory=TradeFees)
    realized_pnl: float = 0.0

    def __post_init__(self) -> None:
        side = str(self.side).upper()
        if side not in {"BUY", "SELL"}:
            raise PortfolioLedgerError("side must be BUY or SELL")
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "code", _code(self.code))
        object.__setattr__(self, "price", _positive_price(self.price))
        object.__setattr__(
            self,
            "shares",
            _positive_shares(self.shares, require_lot_size=False),
        )
        object.__setattr__(self, "trade_date", _date(self.trade_date))
        if not isinstance(self.fees, TradeFees):
            raise PortfolioLedgerError("fees must be TradeFees")
        object.__setattr__(
            self,
            "realized_pnl",
            _finite_number(self.realized_pnl, "realized_pnl"),
        )

    @property
    def gross_amount(self) -> float:
        return self.price * self.shares

    @property
    def net_amount(self) -> float:
        if self.side == "BUY":
            return -(self.gross_amount + self.fees.total)
        return self.gross_amount - self.fees.total

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "code": self.code,
            "price": self.price,
            "shares": self.shares,
            "trade_date": self.trade_date.isoformat(),
            "fees": self.fees.to_dict(),
            "realized_pnl": self.realized_pnl,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TradeFill":
        return cls(
            side=data["side"],
            code=data["code"],
            price=data["price"],
            shares=data["shares"],
            trade_date=_date(data["trade_date"]),
            fees=TradeFees.from_dict(data.get("fees", {})),
            realized_pnl=data.get("realized_pnl", 0.0),
        )


@dataclass
class PositionLot:
    """One FIFO acquisition lot and its unallocated buy fee."""

    code: str
    price: float
    shares: int
    acquired_date: date
    eligible_sell_date: date
    buy_fees_remaining: float = 0.0

    def __post_init__(self) -> None:
        self.code = _code(self.code)
        self.price = _positive_price(self.price)
        self.shares = _positive_shares(self.shares, require_lot_size=False)
        self.acquired_date = _date(self.acquired_date, "acquired_date")
        self.eligible_sell_date = _date(
            self.eligible_sell_date, "eligible_sell_date"
        )
        if self.eligible_sell_date < self.acquired_date:
            raise PortfolioLedgerError(
                "eligible_sell_date cannot precede acquired_date"
            )
        self.buy_fees_remaining = _finite_number(
            self.buy_fees_remaining, "buy_fees_remaining", minimum=0.0
        )

    @property
    def gross_cost_basis(self) -> float:
        return self.price * self.shares

    @property
    def cost_basis(self) -> float:
        return self.gross_cost_basis + self.buy_fees_remaining

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "price": self.price,
            "shares": self.shares,
            "acquired_date": self.acquired_date.isoformat(),
            "eligible_sell_date": self.eligible_sell_date.isoformat(),
            "buy_fees_remaining": self.buy_fees_remaining,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PositionLot":
        return cls(
            code=data["code"],
            price=data["price"],
            shares=data["shares"],
            acquired_date=_date(data["acquired_date"], "acquired_date"),
            eligible_sell_date=_date(
                data["eligible_sell_date"], "eligible_sell_date"
            ),
            buy_fees_remaining=data.get("buy_fees_remaining", 0.0),
        )


class PortfolioLedger:
    """Source of truth for available cash, owned lots, marks, and PnL."""

    schema_version = SCHEMA_VERSION

    def __init__(
        self,
        cash_available: float,
        *,
        lots: Mapping[str, list[PositionLot]] | None = None,
        realized_pnl: float = 0.0,
        fee_totals: TradeFees | None = None,
        mark_prices: Mapping[str, float] | None = None,
        fills: list[TradeFill] | None = None,
    ) -> None:
        self.cash_available = _finite_number(
            cash_available, "cash_available", minimum=0.0
        )
        self.realized_pnl = _finite_number(realized_pnl, "realized_pnl")
        self.fee_totals = fee_totals or TradeFees()
        if not isinstance(self.fee_totals, TradeFees):
            raise PortfolioLedgerError("fee_totals must be TradeFees")

        self.lots: dict[str, list[PositionLot]] = {}
        for map_code, code_lots in (lots or {}).items():
            normalized_code = _code(map_code)
            copied_lots = [PositionLot.from_dict(lot.to_dict()) for lot in code_lots]
            if any(lot.code != normalized_code for lot in copied_lots):
                raise PortfolioLedgerError("lot code does not match its lots mapping key")
            if copied_lots:
                self.lots[normalized_code] = copied_lots

        self.mark_prices: dict[str, float] = {
            _code(code): _positive_price(price)
            for code, price in (mark_prices or {}).items()
        }
        unknown_marks = set(self.mark_prices) - set(self.lots)
        if unknown_marks:
            raise PortfolioLedgerError(
                f"mark prices have no owned position: {sorted(unknown_marks)}"
            )

        self.fills = list(fills or [])
        if any(not isinstance(fill, TradeFill) for fill in self.fills):
            raise PortfolioLedgerError("fills must contain TradeFill values")

        for code, code_lots in self.lots.items():
            self.mark_prices.setdefault(code, code_lots[-1].price)

    @property
    def commission_total(self) -> float:
        return self.fee_totals.commission

    @property
    def stamp_tax_total(self) -> float:
        return self.fee_totals.stamp_tax

    @property
    def fees_total(self) -> float:
        return self.fee_totals.total

    @property
    def total_market_value(self) -> float:
        return self.market_value()

    @property
    def total_unrealized_pnl(self) -> float:
        return self.unrealized_pnl()

    @property
    def equity(self) -> float:
        """Account equity invariant: available cash plus marked market value."""
        return self.cash_available + self.market_value()

    def shares_owned(self, code: str | None = None) -> int:
        if code is not None:
            return sum(lot.shares for lot in self.lots.get(_code(code), []))
        return sum(
            lot.shares for code_lots in self.lots.values() for lot in code_lots
        )

    def eligible_shares(
        self, code: str, as_of: date | datetime | str | None = None
    ) -> int:
        sell_date = _date(as_of, "as_of")
        return sum(
            lot.shares
            for lot in self.lots.get(_code(code), [])
            if lot.eligible_sell_date <= sell_date
        )

    def set_mark(self, code: str, price: float) -> None:
        normalized_code = _code(code)
        if normalized_code not in self.lots:
            raise PortfolioLedgerError(f"cannot mark unowned code {normalized_code}")
        self.mark_prices[normalized_code] = _positive_price(price)

    def set_marks(self, prices: Mapping[str, float]) -> None:
        validated = {code: _positive_price(price) for code, price in prices.items()}
        unknown = {_code(code) for code in validated} - set(self.lots)
        if unknown:
            raise PortfolioLedgerError(f"cannot mark unowned codes: {sorted(unknown)}")
        for code, price in validated.items():
            self.mark_prices[_code(code)] = price

    def market_value(self, code: str | None = None) -> float:
        codes = [_code(code)] if code is not None else list(self.lots)
        return sum(
            self.shares_owned(item) * self.mark_prices.get(item, 0.0)
            for item in codes
        )

    def remaining_cost_basis(self, code: str | None = None) -> float:
        codes = [_code(code)] if code is not None else list(self.lots)
        return sum(lot.cost_basis for item in codes for lot in self.lots.get(item, []))

    def unrealized_pnl(self, code: str | None = None) -> float:
        return self.market_value(code) - self.remaining_cost_basis(code)

    def buy(
        self,
        code: str,
        price: float,
        shares: int,
        trade_date: date | datetime | str | None = None,
        commission: float = 0.0,
        *,
        fees: TradeFees | None = None,
    ) -> TradeFill:
        normalized_code = _code(code)
        fill_price = _positive_price(price)
        fill_shares = _positive_shares(shares, require_lot_size=True)
        minimum = minimum_buy_shares(normalized_code)
        if fill_shares < minimum:
            raise PortfolioLedgerError(
                f"buy shares for {normalized_code} must be at least {minimum}"
            )
        fill_date = _date(trade_date)
        fill_fees = self._resolve_fees(fees, commission, 0.0)
        if fill_fees.stamp_tax:
            raise PortfolioLedgerError("stamp tax cannot be charged on a buy")

        gross = _finite_number(
            fill_price * fill_shares, "gross cost", minimum=0.0
        )
        cash_required = _finite_number(
            gross + fill_fees.total, "cash required", minimum=0.0
        )
        if cash_required > self.cash_available and not math.isclose(
            cash_required, self.cash_available, abs_tol=1e-9
        ):
            raise InsufficientCashError(
                f"buy requires {cash_required}, only {self.cash_available} available"
            )

        lot = PositionLot(
            code=normalized_code,
            price=fill_price,
            shares=fill_shares,
            acquired_date=fill_date,
            eligible_sell_date=fill_date + timedelta(days=1),
            buy_fees_remaining=fill_fees.total,
        )
        fill = TradeFill(
            side="BUY",
            code=normalized_code,
            price=fill_price,
            shares=fill_shares,
            trade_date=fill_date,
            fees=fill_fees,
        )

        self.cash_available = max(0.0, self.cash_available - cash_required)
        self.lots.setdefault(normalized_code, []).append(lot)
        self.mark_prices[normalized_code] = fill_price
        self._add_fees(fill_fees)
        self.fills.append(fill)
        return fill

    def sell(
        self,
        code: str,
        price: float,
        shares: int,
        trade_date: date | datetime | str | None = None,
        commission: float = 0.0,
        stamp_tax: float = 0.0,
        *,
        fees: TradeFees | None = None,
    ) -> TradeFill:
        normalized_code = _code(code)
        fill_price = _positive_price(price)
        fill_shares = _positive_shares(shares, require_lot_size=True)
        fill_date = _date(trade_date)
        fill_fees = self._resolve_fees(fees, commission, stamp_tax)

        owned = self.shares_owned(normalized_code)
        if fill_shares > owned:
            raise InsufficientSharesError(
                f"sell requests {fill_shares} shares but only {owned} are owned"
            )
        eligible = self.eligible_shares(normalized_code, fill_date)
        if fill_shares > eligible:
            raise IneligibleSharesError(
                f"sell requests {fill_shares} shares but only {eligible} are T+1 eligible"
            )
        gross_proceeds = _finite_number(
            fill_price * fill_shares, "gross proceeds", minimum=0.0
        )
        net_proceeds = gross_proceeds - fill_fees.total
        if net_proceeds < 0:
            raise PortfolioLedgerError("sell fees cannot exceed gross proceeds")

        remaining = fill_shares
        consumed_cost = 0.0
        retained: list[PositionLot] = []
        for lot in self.lots[normalized_code]:
            if remaining and lot.eligible_sell_date <= fill_date:
                consumed = min(remaining, lot.shares)
                old_shares = lot.shares
                if consumed == old_shares:
                    allocated_buy_fees = lot.buy_fees_remaining
                else:
                    allocated_buy_fees = (
                        lot.buy_fees_remaining * consumed / old_shares
                    )
                consumed_cost += consumed * lot.price + allocated_buy_fees
                lot.shares -= consumed
                lot.buy_fees_remaining -= allocated_buy_fees
                remaining -= consumed
            if lot.shares:
                retained.append(lot)

        realized = net_proceeds - consumed_cost
        fill = TradeFill(
            side="SELL",
            code=normalized_code,
            price=fill_price,
            shares=fill_shares,
            trade_date=fill_date,
            fees=fill_fees,
            realized_pnl=realized,
        )

        self.cash_available += net_proceeds
        self.realized_pnl += realized
        self._add_fees(fill_fees)
        self.fills.append(fill)
        if retained:
            self.lots[normalized_code] = retained
            self.mark_prices[normalized_code] = fill_price
        else:
            del self.lots[normalized_code]
            self.mark_prices.pop(normalized_code, None)
        return fill

    def position_summary(
        self, code: str, as_of: date | datetime | str | None = None
    ) -> dict[str, Any]:
        normalized_code = _code(code)
        shares = self.shares_owned(normalized_code)
        if not shares:
            raise PortfolioLedgerError(f"no position for {normalized_code}")
        basis = self.remaining_cost_basis(normalized_code)
        value = self.market_value(normalized_code)
        return {
            "code": normalized_code,
            "shares": shares,
            "eligible_shares": self.eligible_shares(normalized_code, as_of),
            "lot_count": len(self.lots[normalized_code]),
            "mark_price": self.mark_prices[normalized_code],
            "market_value": value,
            "remaining_cost_basis": basis,
            "average_cost": basis / shares,
            "unrealized_pnl": value - basis,
        }

    def positions_summary(
        self, as_of: date | datetime | str | None = None
    ) -> dict[str, dict[str, Any]]:
        return {code: self.position_summary(code, as_of) for code in sorted(self.lots)}

    def target_summary(
        self,
        target_shares: Mapping[str, int],
        *,
        as_of: date | datetime | str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Compare desired share counts with current and T+1-eligible positions."""
        normalized_targets: dict[str, int] = {}
        for code, shares in target_shares.items():
            normalized_code = _code(code)
            if isinstance(shares, bool) or not isinstance(shares, int) or shares < 0:
                raise PortfolioLedgerError("target shares must be non-negative integers")
            normalized_targets[normalized_code] = shares

        result: dict[str, dict[str, Any]] = {}
        for code in sorted(set(self.lots) | set(normalized_targets)):
            current = self.shares_owned(code)
            target = normalized_targets.get(code, 0)
            mark = self.mark_prices.get(code)
            delta = target - current
            result[code] = {
                "code": code,
                "current_shares": current,
                "eligible_shares": self.eligible_shares(code, as_of),
                "target_shares": target,
                "delta_shares": delta,
                "action": "BUY" if delta > 0 else "SELL" if delta < 0 else "HOLD",
                "mark_price": mark,
                "current_market_value": current * mark if mark is not None else 0.0,
                "target_market_value": target * mark if mark is not None else None,
            }
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "cash_available": self.cash_available,
            "lots": {
                code: [lot.to_dict() for lot in code_lots]
                for code, code_lots in sorted(self.lots.items())
            },
            "realized_pnl": self.realized_pnl,
            "fee_totals": self.fee_totals.to_dict(),
            "mark_prices": dict(sorted(self.mark_prices.items())),
            "fills": [fill.to_dict() for fill in self.fills],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PortfolioLedger":
        if data.get("schema_version") != SCHEMA_VERSION:
            raise PortfolioLedgerError(
                f"expected schema_version {SCHEMA_VERSION}, got {data.get('schema_version')!r}"
            )
        lots = {
            _code(code): [PositionLot.from_dict(lot) for lot in code_lots]
            for code, code_lots in data.get("lots", {}).items()
        }
        return cls(
            cash_available=data["cash_available"],
            lots=lots,
            realized_pnl=data.get("realized_pnl", 0.0),
            fee_totals=TradeFees.from_dict(data.get("fee_totals", {})),
            mark_prices=data.get("mark_prices", {}),
            fills=[TradeFill.from_dict(fill) for fill in data.get("fills", [])],
        )

    @classmethod
    def from_legacy_p2_state(
        cls,
        legacy_state: Mapping[str, Any],
        *,
        as_of: date | datetime | str | None = None,
    ) -> "PortfolioLedger":
        return migrate_legacy_p2_state(legacy_state, as_of=as_of)

    @staticmethod
    def _resolve_fees(
        fees: TradeFees | None, commission: float, stamp_tax: float
    ) -> TradeFees:
        if fees is not None:
            if not isinstance(fees, TradeFees):
                raise PortfolioLedgerError("fees must be TradeFees")
            if commission or stamp_tax:
                raise PortfolioLedgerError(
                    "pass either fees or commission/stamp_tax, not both"
                )
            return fees
        return TradeFees(commission=commission, stamp_tax=stamp_tax)

    def _add_fees(self, fees: TradeFees) -> None:
        self.fee_totals = TradeFees(
            commission=self.fee_totals.commission + fees.commission,
            stamp_tax=self.fee_totals.stamp_tax + fees.stamp_tax,
        )


def migrate_legacy_p2_state(
    legacy_state: Mapping[str, Any],
    *,
    as_of: date | datetime | str | None = None,
) -> PortfolioLedger:
    """Convert P2 state without touching disk.

    Legacy ``total_cash`` is intentionally interpreted as initial account
    capital, not spendable cash. Available cash is therefore initial capital
    minus the gross entry cost of every open position. Legacy state has no
    reliable fee allocation or realized-PnL fields, so both start at zero.
    """
    if not isinstance(legacy_state, Mapping):
        raise PortfolioLedgerError("legacy_state must be a mapping")
    initial_capital = _finite_number(
        legacy_state.get("total_cash", 100_000.0),
        "legacy total_cash",
        minimum=0.0,
    )
    fallback_date = _date(as_of, "as_of")
    lots: dict[str, list[PositionLot]] = {}
    marks: dict[str, float] = {}
    invested = 0.0

    positions = legacy_state.get("positions", {})
    if not isinstance(positions, Mapping):
        raise PortfolioLedgerError("legacy positions must be a mapping")
    for map_code, raw_position in positions.items():
        if not isinstance(raw_position, Mapping):
            raise PortfolioLedgerError("legacy position must be a mapping")
        code = _code(raw_position.get("code", map_code))
        price = _positive_price(raw_position.get("entry_price"))
        shares = _positive_shares(
            raw_position.get("shares"), require_lot_size=False
        )
        raw_entry_date = raw_position.get("entry_date") or fallback_date
        acquired = _date(raw_entry_date, "legacy entry_date")
        lot = PositionLot(
            code=code,
            price=price,
            shares=shares,
            acquired_date=acquired,
            eligible_sell_date=acquired + timedelta(days=1),
        )
        lots.setdefault(code, []).append(lot)
        invested += lot.gross_cost_basis
        current_price = raw_position.get("current_price") or price
        marks[code] = _positive_price(current_price)

    cash_available = initial_capital - invested
    if cash_available < 0 and not math.isclose(cash_available, 0.0, abs_tol=1e-9):
        raise PortfolioLedgerError(
            "legacy position cost exceeds legacy initial capital total_cash"
        )
    return PortfolioLedger(
        cash_available=max(0.0, cash_available),
        lots=lots,
        mark_prices=marks,
    )


_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}


def _lock_for(path: Path) -> threading.RLock:
    key = os.path.normcase(str(path.resolve()))
    with _LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(key, threading.RLock())


class PortfolioLedgerRepository:
    """Atomic JSON persistence with stale-write and cross-process protection."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).resolve()
        self._lock = _lock_for(self.path)
        self._lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    def revision(self) -> str | None:
        """Return a content revision suitable for optimistic concurrency."""
        try:
            return hashlib.sha256(self.path.read_bytes()).hexdigest()
        except FileNotFoundError:
            return None

    def _acquire_file_lock(self, timeout: float = 15.0) -> int:
        deadline = time.monotonic() + timeout
        while True:
            try:
                return os.open(
                    self._lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o644,
                )
            except FileExistsError:
                try:
                    stale = time.time() - self._lock_path.stat().st_mtime > 60.0
                    if stale:
                        self._lock_path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise PortfolioLedgerError(
                        f"timed out waiting for ledger lock {self._lock_path}"
                    )
                time.sleep(0.05)

    def save(
        self,
        ledger: PortfolioLedger,
        *,
        expected_revision: str | None | object = ...,
    ) -> str:
        if not isinstance(ledger, PortfolioLedger):
            raise TypeError("ledger must be a PortfolioLedger")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_fd = self._acquire_file_lock()
            temporary_path: Path | None = None
            try:
                if expected_revision is not ...:
                    current_revision = self.revision()
                    if current_revision != expected_revision:
                        raise ConcurrentLedgerUpdateError(
                            "portfolio state changed since it was loaded; reload before saving"
                        )
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.path.parent,
                    prefix=f".{self.path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as temporary:
                    temporary_path = Path(temporary.name)
                    json.dump(
                        ledger.to_dict(),
                        temporary,
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    )
                    temporary.write("\n")
                    temporary.flush()
                    os.fsync(temporary.fileno())
                os.replace(temporary_path, self.path)
                return self.revision() or ""
            except BaseException:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                raise
            finally:
                os.close(lock_fd)
                self._lock_path.unlink(missing_ok=True)

    def load(self) -> PortfolioLedger:
        with self._lock:
            with self.path.open("r", encoding="utf-8") as source:
                return PortfolioLedger.from_dict(json.load(source))

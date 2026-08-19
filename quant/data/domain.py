"""Core data-domain types used by the local market-data store."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any


_STOCK_CODE_PATTERN = re.compile(r"^[0-9]{6}$")
_EXCHANGE_PREFIXES = ("sh", "sz", "bj")


class StockCode(str):
    """Canonical six-digit A-share stock code.

    Exchange prefixes accepted by data providers (``sh``, ``sz`` and ``bj``)
    are removed before validation.  The class subclasses :class:`str` so it can
    be passed directly to pandas and existing provider APIs.
    """

    def __new__(cls, value: str) -> "StockCode":
        return str.__new__(cls, cls.normalize(value))

    @classmethod
    def normalize(cls, value: str) -> str:
        if not isinstance(value, str):
            raise TypeError("stock code must be a string")
        normalized = value.strip()
        if normalized[:2].lower() in _EXCHANGE_PREFIXES:
            normalized = normalized[2:]
        if not _STOCK_CODE_PATTERN.fullmatch(normalized):
            raise ValueError(
                f"invalid stock code {value!r}: expected six digits, "
                "optionally prefixed by sh/sz/bj"
            )
        return normalized

    @property
    def value(self) -> str:
        """Return the canonical string value."""
        return str(self)

    @property
    def code(self) -> str:
        """Compatibility alias for the canonical string value."""
        return str(self)


@dataclass(frozen=True)
class RealtimeSnapshot:
    """Minimal normalized real-time quote snapshot."""

    code: StockCode
    price: float
    as_of: datetime
    source: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", StockCode(str(self.code)))
        object.__setattr__(self, "price", float(self.price))


@dataclass(frozen=True)
class HistoricalRange:
    """Available local history for one stock."""

    start_date: str
    end_date: str
    rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "rows": self.rows,
        }

"""Validated market-data domain types and local storage."""

# 数据客户端网络配置: 按行情数据主机名单绕过系统代理 (幂等, 无全局补丁)
from quant.data.network import apply_no_proxy

apply_no_proxy()

from quant.data.domain import HistoricalRange, RealtimeSnapshot, StockCode
from quant.data.store import (
    SCHEMA_VERSION,
    DuplicateHistoricalDataError,
    HistoricalDataError,
    HistoricalDataStore,
)


def normalize_stock_code(value: str) -> str:
    """Return a canonical six-digit stock code."""
    return str(StockCode(value))


__all__ = [
    "SCHEMA_VERSION",
    "DuplicateHistoricalDataError",
    "HistoricalDataError",
    "HistoricalDataStore",
    "HistoricalRange",
    "RealtimeSnapshot",
    "StockCode",
    "normalize_stock_code",
]

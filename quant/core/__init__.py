"""
Quant Core — 基础设施层
======================
提供统一的配置管理、日志、交易日历和数据接口。
"""

from quant.core.config import (
    ProjectConfig,
    get_config,
    MarketConfig,
)
from quant.core.calendar import (
    is_market_hours,
    next_trading_day,
    trading_days_between,
    MarketCalendar,
)
from quant.core.logging import get_logger, setup_logging

_DATA_PROVIDER_EXPORTS = {"DataProvider", "AkshareProvider", "get_provider"}


def __getattr__(name: str):
    """延迟加载数据接口，避免导入 quant.core 时加载数据依赖。"""
    if name in _DATA_PROVIDER_EXPORTS:
        from importlib import import_module

        data_provider = import_module("quant.core.data_provider")
        value = getattr(data_provider, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # config
    "ProjectConfig", "get_config", "MarketConfig",
    # calendar
    "is_market_hours", "next_trading_day", "trading_days_between", "MarketCalendar",
    # logging
    "get_logger", "setup_logging",
    # data
    "DataProvider", "AkshareProvider", "get_provider",
]

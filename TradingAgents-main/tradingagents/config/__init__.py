"""Unified configuration layer for TradingAgents.

Usage::

    from tradingagents.config import load_config

    config = load_config()
    config = load_config({"max_debate_rounds": 2})  # programmatic overrides
"""

from .loader import load_config
from .schema import Config, VendorConfig

__all__ = ["load_config", "Config", "VendorConfig"]

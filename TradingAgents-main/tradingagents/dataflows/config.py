"""Backward-compatibility shim for the dataflows config module.

.. deprecated::
    Import :func:`tradingagents.config.load_config` instead.  The global
    mutable ``_config`` and the ``set_config()`` / ``get_config()`` /
    ``initialize_config()`` helpers are kept for existing callers but new
    code should use the unified loader.

    Migration::

        # Old
        from tradingagents.dataflows.config import get_config, set_config
        set_config(my_overrides)
        cfg = get_config()

        # New
        from tradingagents.config import load_config
        cfg = load_config(my_overrides)
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Optional

from tradingagents.config import load_config

# Internal global — kept for callers that mutate config after startup.
# Initialised lazily so tests can control when dotenv loads.
_config: Optional[Dict] = None


def initialize_config() -> None:
    """Initialize (or re-initialize) the global config from defaults + env."""
    global _config
    _config = load_config()


def set_config(config: Dict) -> None:
    """Update the global config with custom values (deep-merged).

    Dict-valued keys are merged one level deep; scalar keys are replaced.
    """
    global _config
    if _config is None:
        initialize_config()
    incoming = deepcopy(config)
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(_config.get(key), dict):
            _config[key].update(value)
        else:
            _config[key] = value


def get_config() -> Dict:
    """Return a deep copy of the current global configuration."""
    global _config
    if _config is None:
        initialize_config()
    return deepcopy(_config)


# Initialize on first import (backward-compatible behaviour).
initialize_config()

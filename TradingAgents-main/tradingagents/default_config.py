"""Backward-compatibility shim for default_config.

.. deprecated::
    Use :func:`tradingagents.config.load_config` instead.  This module is
    kept so existing code that does ``from tradingagents.default_config
    import DEFAULT_CONFIG`` keeps working, but new code should call the
    unified loader.

    Migration::

        # Old
        from tradingagents.default_config import DEFAULT_CONFIG
        config = DEFAULT_CONFIG.copy()
        config["max_debate_rounds"] = 2

        # New
        from tradingagents.config import load_config
        config = load_config({"max_debate_rounds": 2})
"""

from tradingagents.config import load_config
from tradingagents.config.schema import get_env_overrides

# Re-exported for test compatibility (tests that use importlib.reload
# on this module to test env-var overrides).
_ENV_OVERRIDES = get_env_overrides()

# Import-time side effect preserved for backward compatibility:
# load_config() loads .env files and applies env-var overrides.
DEFAULT_CONFIG = load_config()

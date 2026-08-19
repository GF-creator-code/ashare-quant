"""Configuration loader — single entry point for building a runtime Config.

Replaces the dual-system of ``default_config.py`` (module-level dict) and
``dataflows/config.py`` (global mutable state).
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Optional

from .schema import (
    Config,
    _coerce,
    _default_config,
    get_env_overrides,
    get_vendor_category_envs,
)


_dotenv_loaded = False


def _ensure_dotenv() -> None:
    """Load .env files so env vars are visible to config loading.

    Truly idempotent — the guard flag prevents re-loading so that code
    which mutates os.environ after startup (e.g. tests using monkeypatch)
    is not silently clobbered by a subsequent ``load_config()`` call.

    Searches for .env in multiple locations to handle path dependency:
    1. Current working directory (find_dotenv with usecwd=True)
    2. The tradingagents package root directory (tradingagents/../)
    3. The parent of the package root (for when scripts run from a parent dir)
    """
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    _dotenv_loaded = True
    try:
        from dotenv import find_dotenv, load_dotenv

        # Try standard find_dotenv first
        env_path = find_dotenv(usecwd=True)
        if env_path:
            load_dotenv(env_path)
        else:
            # Fallback: look in the tradingagents package directory
            pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate = os.path.join(pkg_dir, ".env")
            if os.path.isfile(candidate):
                load_dotenv(candidate)
            else:
                # One more level up (for when running from parent directory)
                parent_candidate = os.path.join(os.path.dirname(pkg_dir), ".env")
                if os.path.isfile(parent_candidate):
                    load_dotenv(parent_candidate)

        # Also load enterprise .env if present
        ent_path = find_dotenv(".env.enterprise", usecwd=True)
        if ent_path:
            load_dotenv(ent_path, override=False)
    except ImportError:
        pass


def _apply_env_overrides(config: Config) -> Config:
    """Apply TRADINGAGENTS_* env-var overrides to the config dict (mutates in-place)."""
    for env_var, key in get_env_overrides().items():
        raw = os.environ.get(env_var)
        if raw is None or raw == "":
            continue
        config[key] = _coerce(raw, config.get(key))  # type: ignore[literal-required]
    return config


def _apply_vendor_overrides(config: Config) -> Config:
    """Apply data-vendor env vars to the nested vendor routing config."""
    all_vendor = os.environ.get("TRADINGAGENTS_DATA_VENDOR")
    if all_vendor:
        for category in config["data_vendors"]:
            config["data_vendors"][category] = all_vendor  # type: ignore[index]

    for env_var, category in get_vendor_category_envs().items():
        raw = os.environ.get(env_var)
        if raw:
            config["data_vendors"][category] = raw  # type: ignore[index]

    return config


def load_config(overrides: Optional[dict] = None) -> Config:
    """Build the runtime configuration.

    1. Start from canonical defaults.
    2. Layer TRADINGAGENTS_* env vars on top.
    3. Layer the optional ``overrides`` dict (caller-supplied programmatic values).

    The returned dict is a deep copy so callers are free to mutate it without
    affecting other holders of a config loaded from the same source.

    Dotenv files are loaded on the first call if they haven't been yet.
    """
    _ensure_dotenv()

    config = _apply_vendor_overrides(_apply_env_overrides(_default_config()))

    if overrides:
        _deep_merge(config, overrides)

    return config


def _deep_merge(base: dict, incoming: dict) -> None:
    """Merge *incoming* into *base* (mutates base).

    Dict-valued keys are merged one level deep so partial updates like
    ``{"data_vendors": {"core_stock_apis": "eastmoney"}}`` keep the other
    nested keys from the default.  Scalar keys are replaced.
    """
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key].update(value)  # type: ignore[union-attr]
        else:
            base[key] = value

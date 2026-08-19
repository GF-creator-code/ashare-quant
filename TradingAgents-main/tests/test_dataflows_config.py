"""Config isolation: get/set must not leak nested-dict references."""

import unittest

import pytest

from tradingagents.dataflows.config import get_config, set_config


@pytest.mark.unit
class DataflowsConfigIsolationTests(unittest.TestCase):
    def setUp(self):
        # Reset to defaults WITHOUT env-var overrides so tests are
        # reproducible regardless of the user's .env file.
        from tradingagents.config.schema import _default_config
        set_config(_default_config())

    def test_get_config_returns_deep_copy(self):
        cfg = get_config()
        default_vendor = get_config()["data_vendors"]["core_stock_apis"]
        cfg["data_vendors"]["core_stock_apis"] = "alpha_vantage"
        cfg["tool_vendors"]["get_stock_data"] = "alpha_vantage"

        fresh = get_config()
        self.assertEqual(fresh["data_vendors"]["core_stock_apis"], default_vendor)
        self.assertNotIn("get_stock_data", fresh["tool_vendors"])

    def test_set_config_does_not_alias_caller_nested_dicts(self):
        from tradingagents.config.schema import _default_config
        custom = _default_config()
        custom["data_vendors"]["core_stock_apis"] = "alpha_vantage"
        custom["tool_vendors"]["get_stock_data"] = "alpha_vantage"

        set_config(custom)

        custom["data_vendors"]["core_stock_apis"] = "yfinance"
        custom["tool_vendors"]["get_stock_data"] = "yfinance"

        fresh = get_config()
        self.assertEqual(fresh["data_vendors"]["core_stock_apis"], "alpha_vantage")
        self.assertEqual(fresh["tool_vendors"]["get_stock_data"], "alpha_vantage")

    def test_partial_nested_update_preserves_existing_defaults(self):
        set_config(
            {
                "data_vendors": {
                    "core_stock_apis": "alpha_vantage",
                }
            }
        )

        fresh = get_config()
        self.assertEqual(fresh["data_vendors"]["core_stock_apis"], "alpha_vantage")
        # Default values from _default_config (not env-overridden)
        default_vendor = get_config()["data_vendors"]["technical_indicators"]
        self.assertEqual(fresh["data_vendors"]["technical_indicators"], default_vendor)
        self.assertEqual(fresh["data_vendors"]["fundamental_data"], default_vendor)
        self.assertEqual(fresh["data_vendors"]["news_data"], default_vendor)

    def test_nested_dict_updates_merge_one_level_deep(self):
        set_config({"tool_vendors": {"get_stock_data": "alpha_vantage"}})
        set_config({"tool_vendors": {"get_news": "alpha_vantage"}})

        fresh = get_config()
        self.assertEqual(fresh["tool_vendors"]["get_stock_data"], "alpha_vantage")
        self.assertEqual(fresh["tool_vendors"]["get_news"], "alpha_vantage")

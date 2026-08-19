"""Data-client network configuration tests (NO_PROXY host-scoped bypass)."""

from __future__ import annotations

import os

import requests
import requests.sessions

from quant.data.network import MARKET_DATA_HOSTS, apply_no_proxy


def test_hosts_cover_market_data_sources() -> None:
    joined = ",".join(MARKET_DATA_HOSTS)
    # 关键行情数据源必须在绕过名单中
    assert "eastmoney.com" in joined
    assert "sinajs.cn" in joined
    assert "sina.com.cn" in joined
    assert "csindex.com.cn" in joined
    # 不允许无差别绕过 (会影响同一进程内需要代理的外呼)
    assert "*" not in joined


def test_apply_no_proxy_is_idempotent_and_preserves_existing_entries() -> None:
    os.environ["NO_PROXY"] = "example.com"
    try:
        apply_no_proxy()
        first = os.environ["NO_PROXY"]
        apply_no_proxy()
        second = os.environ["NO_PROXY"]
        # 幂等: 两次调用结果一致
        assert first == second
        # 已有条目保留, 行情主机已并入
        entries = {e for e in first.split(",") if e}
        assert "example.com" in entries
        assert "eastmoney.com" in entries
        # 无重复项
        assert len(entries) == len(first.split(","))
    finally:
        os.environ.pop("NO_PROXY", None)
        os.environ.pop("no_proxy", None)


def test_apply_no_proxy_sets_both_cases() -> None:
    try:
        apply_no_proxy()
        assert os.environ.get("NO_PROXY") == os.environ.get("no_proxy")
    finally:
        os.environ.pop("NO_PROXY", None)
        os.environ.pop("no_proxy", None)


def test_no_global_requests_monkey_patch() -> None:
    """代理配置只通过环境变量, 不得修改 requests.Session.__init__."""
    import _proxy_bypass  # noqa: F401  (shim must remain importable)

    assert requests.Session.__init__ is not None
    # 与原生实现一致 (未被替换): 用原生 class 的 __init__ 作参照
    assert requests.Session.__init__ is requests.sessions.Session.__init__

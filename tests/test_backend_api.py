"""后端 API 契约测试（离线，无网络）。

覆盖:
    - 类型化请求体约束（股票代码 / 正价格 / 正股数 / 日期 / 枚举）→ 422
    - 响应模型字段与状态码（happy path + error path）
    - 任务队列满 → 429
    - 任务不存在 → 404
    - 百分比以小数分数传输、不做传输前舍入
    - dashboard 无伪造净值历史（显式空状态 / 真实历史）
"""

from __future__ import annotations

import json
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.tasks import TaskQueueFullError, reset_task_manager
from backend.app.ws.manager import reset_ws_manager


@pytest.fixture
def client():
    reset_task_manager()
    reset_ws_manager()
    with TestClient(app) as c:
        yield c
    reset_task_manager()
    reset_ws_manager()


def _wait_task_done(client: TestClient, task_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/tasks/{task_id}")
        assert resp.status_code == 200, resp.text
        data = resp.json()
        if data["status"] in ("done", "error", "cancelled", "timed_out"):
            return data
        time.sleep(0.02)
    raise AssertionError(f"任务 {task_id} 未在 {timeout}s 内终止")


# ════════════════════════════════════════════════════════════════
#  健康检查
# ════════════════════════════════════════════════════════════════

def test_health(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ════════════════════════════════════════════════════════════════
#  Dashboard
# ════════════════════════════════════════════════════════════════

@pytest.fixture
def fake_regime(monkeypatch):
    """用假 p2_risk_manager 替代（离线、快速）。"""
    fake = types.ModuleType("p2_risk_manager")
    fake.detect_regime_from_cache = lambda code: "sideways"
    monkeypatch.setitem(sys.modules, "p2_risk_manager", fake)


def _patch_dashboard_paths(monkeypatch, tmp_path):
    import backend.app.api.dashboard as dash
    monkeypatch.setattr(dash, "PORTFOLIO_STATE_PATH", tmp_path / "p2.json")
    monkeypatch.setattr(dash, "P3_VALIDATION_PATH", tmp_path / "p3.json")
    monkeypatch.setattr(dash, "MODEL_PATH", tmp_path / "no_model.pkl")
    return dash


def test_dashboard_summary_shape_with_real_state(client, tmp_path, fake_regime, monkeypatch) -> None:
    dash = _patch_dashboard_paths(monkeypatch, tmp_path)
    (tmp_path / "p2.json").write_text(json.dumps({
        "total_cash": 50000.0,
        "peak_value": 100000.0,
        "drawdown_pct": -0.12,          # 小数分数
        "circuit_breaker": False,
        "positions": {"600519": {"current_price": 1500.0, "shares": 100}},
        "trade_log": [],
    }, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "p3.json").write_text(json.dumps({
        "bootstrap": {"mean": 0.031, "p_positive": 0.8},
    }), encoding="utf-8")

    resp = client.get("/api/v1/dashboard/summary")
    assert resp.status_code == 200
    body = resp.json()
    # 响应模型字段（response_model=DashboardSummary）
    assert body["portfolio_total_cash"] == 50000.0
    assert body["portfolio_positions_count"] == 1
    # 净值为真实状态计算值，不做传输前舍入
    assert body["portfolio_net_value"] == 50000.0 + 1500.0 * 100
    # drawdown 原样传输小数分数
    assert body["portfolio_drawdown_pct"] == -0.12
    assert body["model_ic"] == 0.031
    assert body["model_ic_health"] == "HEALTHY"
    assert body["regime"] == "sideways"
    # 无伪造净值历史：状态文件中无 equity_history → 显式空状态
    assert body["equity_history"] == []
    assert body["equity_source"] == "empty"


def test_dashboard_summary_returns_real_equity_history(client, tmp_path, fake_regime, monkeypatch) -> None:
    dash = _patch_dashboard_paths(monkeypatch, tmp_path)
    (tmp_path / "p2.json").write_text(json.dumps({
        "total_cash": 100000.0,
        "positions": {},
        "equity_history": [
            {"date": "2026-07-01", "value": 100000.0},
            {"date": "2026-07-02", "value": 100500.0},
        ],
    }), encoding="utf-8")

    resp = client.get("/api/v1/dashboard/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["equity_source"] == "portfolio"
    assert len(body["equity_history"]) == 2
    assert body["equity_history"][1]["value"] == 100500.0


def test_dashboard_summary_empty_when_no_state(client, tmp_path, fake_regime, monkeypatch) -> None:
    _patch_dashboard_paths(monkeypatch, tmp_path)  # 文件均不存在
    resp = client.get("/api/v1/dashboard/summary")
    assert resp.status_code == 200
    body = resp.json()
    # 无状态文件时不编造默认资金
    assert body["portfolio_total_cash"] == 0.0
    assert body["equity_history"] == []
    assert body["equity_source"] == "empty"


# ════════════════════════════════════════════════════════════════
#  Monitor
# ════════════════════════════════════════════════════════════════

def test_monitor_prices_empty_codes_ok(client: TestClient) -> None:
    resp = client.get("/api/v1/monitor/prices", params={"codes": ""})
    assert resp.status_code == 200
    assert resp.json() == {"prices": {}}


def test_monitor_prices_ok(client: TestClient, monkeypatch) -> None:
    import backend.app.api.monitor as mon
    fake_p5 = types.SimpleNamespace(
        fetch_realtime_prices=lambda codes: {c: {"price": 10.0 + i} for i, c in enumerate(codes)},
    )
    monkeypatch.setattr(mon, "_get_p5", lambda: fake_p5)
    resp = client.get("/api/v1/monitor/prices", params={"codes": "600519,000858"})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["prices"].keys()) == {"600519", "000858"}


def test_monitor_prices_error_is_502(client: TestClient, monkeypatch) -> None:
    import backend.app.api.monitor as mon

    def bad_fetch(codes):
        raise RuntimeError("akshare network error")

    monkeypatch.setattr(mon, "_get_p5", lambda: types.SimpleNamespace(fetch_realtime_prices=bad_fetch))
    resp = client.get("/api/v1/monitor/prices", params={"codes": "600519"})
    # 不泄露内部异常文本，返回 502
    assert resp.status_code == 502
    assert "akshare" not in resp.text and "network" not in resp.text


def test_monitor_alerts_ok_with_fraction_pnl(client: TestClient, monkeypatch) -> None:
    import backend.app.api.monitor as mon
    positions = {
        "600519": {"name": "贵州茅台", "entry_price": 100.0, "current_price": 110.123, "shares": 100},
        "000858": {"name": "五粮液", "entry_price": 50.0, "current_price": 45.0, "shares": 200},
    }
    fake_p5 = types.SimpleNamespace(
        fetch_realtime_prices=lambda codes: {c: positions[c]["current_price"] for c in codes},
        check_p2_alerts=lambda positions_, prices, state: [
            {"code": "600519", "name": "贵州茅台", "price": 110.123, "pnl_pct": 0.10123, "level": "ok", "messages": []},
            {"code": "000858", "name": "五粮液", "price": 45.0, "pnl_pct": -0.1, "level": "warning", "messages": ["浮亏"]},
        ],
    )
    monkeypatch.setattr(mon, "_get_p5", lambda: fake_p5)
    monkeypatch.setattr(mon, "load_portfolio_state", lambda: {"positions": positions})
    resp = client.get("/api/v1/monitor/alerts")
    assert resp.status_code == 200
    body = resp.json()
    assert body["warning"] == 1
    assert body["ok"] == 1
    # pnl_pct 为小数分数，不做传输前舍入
    assert body["alerts"][0]["pnl_pct"] == pytest.approx(0.10123)
    # total_pnl 不四舍五入
    assert body["total_pnl"] == pytest.approx((110.123 - 100.0) * 100 + (45.0 - 50.0) * 200)
    # 响应模型字段
    assert set(body.keys()) == {"alerts", "critical", "warning", "ok", "total_mv", "total_pnl"}


def test_monitor_alerts_empty_positions(client: TestClient, monkeypatch) -> None:
    import backend.app.api.monitor as mon
    monkeypatch.setattr(mon, "load_portfolio_state", lambda: {"positions": {}})
    resp = client.get("/api/v1/monitor/alerts")
    assert resp.status_code == 200
    assert resp.json()["alerts"] == []


# ════════════════════════════════════════════════════════════════
#  Data
# ════════════════════════════════════════════════════════════════

def test_data_cache_stats(client: TestClient, tmp_path, monkeypatch) -> None:
    import backend.app.api.data as data
    (tmp_path / "csi300_meta.json").write_text(json.dumps({
        "n_stocks": 300,
        "date_range": ["2020-01-02", "2026-07-29"],
        "build_date": "2026-07-01",
        "n_rows": 500000,
    }), encoding="utf-8")
    (tmp_path / "csi300_daily.parquet").write_bytes(b"x" * 1024)
    monkeypatch.setattr(data, "DATA_CACHE_DIR", tmp_path)

    resp = client.get("/api/v1/data/cache/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["stock_count"] == 300
    assert body["date_range_start"] == "2020-01-02"
    assert body["file_size_mb"] == pytest.approx(1 / 1024)  # 不预先舍入


def test_data_update_ok_and_task_done(client: TestClient, monkeypatch) -> None:
    import backend.app.api.data as data
    monkeypatch.setattr(data, "_run_data_command", lambda task_type: {"output": "updated", "error": ""})
    resp = client.post("/api/v1/data/update")
    assert resp.status_code == 200
    body = resp.json()
    assert body["task_id"].startswith("task_")
    final = _wait_task_done(client, body["task_id"])
    assert final["status"] == "done"


def test_data_submit_queue_full_429(client: TestClient, monkeypatch) -> None:
    import backend.app.api.data as data

    class FullManager:
        def create_task(self, *args, **kwargs):
            raise TaskQueueFullError(50)

    monkeypatch.setattr(data, "get_task_manager", lambda: FullManager())
    for url in ("/api/v1/data/update", "/api/v1/data/build"):
        resp = client.post(url)
        assert resp.status_code == 429
        assert "任务队列已满" in resp.json()["detail"]


# ════════════════════════════════════════════════════════════════
#  Pipeline
# ════════════════════════════════════════════════════════════════

def test_pipeline_run_ok(client: TestClient, monkeypatch) -> None:
    import backend.app.api.pipeline as pl
    monkeypatch.setattr(pl, "_run_pipeline_task", lambda top, deep, use_cache: {
        "ranked_count": 3, "deep_stocks": [], "quick_stocks": [],
    })
    resp = client.post("/api/v1/pipeline/run", params={"top": 20, "top_deep": 5})
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]
    assert task_id.startswith("task_")
    final = _wait_task_done(client, task_id)
    assert final["status"] == "done"


def test_pipeline_run_queue_full_429(client: TestClient, monkeypatch) -> None:
    import backend.app.api.pipeline as pl

    class FullManager:
        def create_task(self, *args, **kwargs):
            raise TaskQueueFullError(50)

    monkeypatch.setattr(pl, "get_task_manager", lambda: FullManager())
    resp = client.post("/api/v1/pipeline/run", params={"top": 20, "top_deep": 5})
    assert resp.status_code == 429


def test_pipeline_cost_estimate_returns_fraction(client: TestClient, monkeypatch) -> None:
    import backend.app.api.pipeline as pl
    fake_p4 = types.SimpleNamespace(
        estimate_tradingagents_cost=lambda n_stocks: {
            "per_stock_tokens": 12000,
            "per_stock_cost_usd": 0.1,
            "batch_cost_usd": 0.3,
            "no_batch_cost_usd": 0.5,
            "savings_pct": 40.0,  # p4 返回百分数 → API 层转小数分数
        },
    )
    monkeypatch.setattr(pl, "_get_p4", lambda: fake_p4)
    resp = client.get("/api/v1/pipeline/cost-estimate", params={"n_stocks": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["savings_pct"] == pytest.approx(0.4)
    assert body["per_stock_tokens"] == 12000


def test_pipeline_cost_estimate_error_500(client: TestClient, monkeypatch) -> None:
    import backend.app.api.pipeline as pl

    def bad_estimate(n_stocks):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(pl, "_get_p4", lambda: types.SimpleNamespace(estimate_tradingagents_cost=bad_estimate))
    resp = client.get("/api/v1/pipeline/cost-estimate", params={"n_stocks": 5})
    assert resp.status_code == 500
    assert "secret internal detail" not in resp.text


# ════════════════════════════════════════════════════════════════
#  Agents (TradingAgents)
# ════════════════════════════════════════════════════════════════

def test_agents_analyze_ok_and_result(client: TestClient, monkeypatch) -> None:
    import backend.app.api.agents as ag
    monkeypatch.setattr(ag, "_run_analysis", lambda code, name, atype, trade_date=None: {
        "code": code, "signal": "BUY", "analysis_type": atype,
    })
    resp = client.post("/api/v1/agents/analyze", json={
        "code": "600519", "name": "贵州茅台", "analysis_type": "full", "trade_date": "2026-07-29",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["task_id"].startswith("task_")
    final = _wait_task_done(client, body["task_id"])
    assert final["status"] == "done"
    assert final["result"]["signal"] == "BUY"

    # 结果端点
    resp = client.get(f"/api/v1/agents/result/{body['task_id']}")
    assert resp.status_code == 200
    assert resp.json()["result"]["signal"] == "BUY"


@pytest.mark.parametrize("payload", [
    {"code": "abc"},                                  # 非法代码
    {"code": "600519", "analysis_type": "mega"},      # 非法枚举
    {"code": "600519", "trade_date": "2026/07/29"},   # 非法日期格式
    {"code": "600519", "name": "x" * 100},            # name 超长
    {"code": "sh600519"},                             # 合法：前缀代码
])
def test_agents_analyze_typed_constraints(client: TestClient, monkeypatch, payload) -> None:
    import backend.app.api.agents as ag
    monkeypatch.setattr(ag, "_run_analysis", lambda *a, **k: {})
    if payload.get("code") == "sh600519":
        resp = client.post("/api/v1/agents/analyze", json=payload)
        assert resp.status_code == 200
        return
    resp = client.post("/api/v1/agents/analyze", json=payload)
    assert resp.status_code == 422


def test_agents_analyze_queue_full_429(client: TestClient, monkeypatch) -> None:
    import backend.app.api.agents as ag

    class FullManager:
        def create_task(self, *args, **kwargs):
            raise TaskQueueFullError(50)

    monkeypatch.setattr(ag, "get_task_manager", lambda: FullManager())
    resp = client.post("/api/v1/agents/analyze", json={"code": "600519"})
    assert resp.status_code == 429


def test_agents_result_not_found_404(client: TestClient) -> None:
    resp = client.get("/api/v1/agents/result/task_nonexistent")
    assert resp.status_code == 404


# ════════════════════════════════════════════════════════════════
#  任务端点（通用）
# ════════════════════════════════════════════════════════════════

def test_task_not_found_404(client: TestClient) -> None:
    resp = client.get("/api/v1/tasks/task_nonexistent")
    assert resp.status_code == 404


def test_tasks_list_ok(client: TestClient) -> None:
    resp = client.get("/api/v1/tasks")
    assert resp.status_code == 200
    assert "tasks" in resp.json()


def test_risk_add_request_rejects_fractional_shares(client: TestClient) -> None:
    response = client.post(
        "/api/v1/risk/position",
        json={"code": "600519", "entry_price": 10.0, "shares": 100.5},
    )
    assert response.status_code == 422


def test_risk_close_requires_explicit_fill_price_and_shares(
    client: TestClient,
) -> None:
    response = client.delete("/api/v1/risk/position/600519")
    assert response.status_code == 422


def test_close_all_without_fill_details_is_rejected(client: TestClient) -> None:
    response = client.post("/api/v1/risk/close-all")
    assert response.status_code == 409

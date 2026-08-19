"""WebSocket 管理器可靠性测试（离线，无网络）。

- 订阅/取消/上限
- 缓存回放（订阅与重连）
- 全局唯一共享行情轮询（多客户端单次拉取）
- 告警广播助手
- Origin 校验（通过 TestClient 全栈测试）
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.main import app
from backend.app.tasks import reset_task_manager
from backend.app.ws.manager import ConnectionManager, reset_ws_manager


@pytest.fixture
def client():
    """TestClient（含 lifespan）：前后重置单例，保证测试隔离。"""
    reset_task_manager()
    reset_ws_manager()
    with TestClient(app) as c:
        yield c
    reset_task_manager()
    reset_ws_manager()


@pytest.fixture
def ws_test_manager():
    """带假行情拉取与预置缓存的测试管理器。"""
    mgr = ConnectionManager(
        fetch_prices=lambda codes: {c: {"price": 100.0} for c in codes},
        poll_interval_market=0.05,
        poll_interval_closed=0.05,
    )
    asyncio.run(mgr.broadcast_prices({
        "600519": {"price": 1500.0},
        "000858": {"price": 120.0},
    }))
    mgr.add_alert({"code": "000001", "level": "warning", "pnl_pct": -0.05})
    yield mgr
    mgr.stop_polling()


class FakeWS:
    """最小 WebSocket 替身：记录发送的消息。"""

    def __init__(self, name: str = "ws") -> None:
        self.name = name
        self.sent: list[dict] = []
        self.accepted = False
        self.closed: tuple[int | None, str | None] | None = None

    async def accept(self) -> None:
        self.accepted = True

    async def send_text(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def close(self, code: int | None = None, reason: str | None = None) -> None:
        self.closed = (code, reason)

    def messages_of_type(self, msg_type: str) -> list[dict]:
        return [m for m in self.sent if m.get("type") == msg_type]


def run(coro):
    return asyncio.run(coro)


def make_manager(**kwargs) -> ConnectionManager:
    kwargs.setdefault("poll_interval_market", 0.05)
    kwargs.setdefault("poll_interval_closed", 0.05)
    return ConnectionManager(**kwargs)


# ────────────────────────────────────────────────────────────────
#  订阅 / 取消 / 上限
# ────────────────────────────────────────────────────────────────

def test_subscribe_and_unsubscribe() -> None:
    async def main() -> None:
        mgr = make_manager()
        ws = FakeWS()
        await mgr.connect(ws)
        res = mgr.subscribe(ws, ["prices", "alerts"], ["600519", "000858"])
        assert res["channels"] == ["prices", "alerts"]
        assert res["codes"] == ["600519", "000858"]
        assert mgr.get_subscribed_codes(ws) == {"600519", "000858"}
        assert mgr.total_subscriptions["prices"] == 1

        removed = mgr.unsubscribe(ws, ["alerts"])
        assert removed == ["alerts"]
        assert mgr.get_subscribed_channels(ws) == {"prices"}
        mgr.disconnect(ws)
        assert mgr.active_connections == 0

    run(main())


def test_per_client_subscription_cap() -> None:
    async def main() -> None:
        mgr = make_manager(max_channels=1, max_codes=2)
        ws = FakeWS()
        await mgr.connect(ws)
        res = mgr.subscribe(ws, ["prices", "alerts", "system"], ["600519", "000858", "000001", "600000"])
        # 频道超限：只生效 1 个；代码超限：只生效 2 个；其余拒绝
        assert len(res["channels"]) == 1
        assert len(res["codes"]) == 2
        assert res["rejected"], "应当产生拒绝原因"
        assert len(mgr.get_subscribed_channels(ws)) <= 1
        assert len(mgr.get_subscribed_codes(ws)) <= 2

        # 重复订阅不增加计数
        res2 = mgr.subscribe(ws, ["prices"], ["600519"])
        assert res2["channels"] == ["prices"]
        assert res2["codes"] == ["600519"]
        assert len(mgr.get_subscribed_codes(ws)) == 2

    run(main())


def test_subscribe_unconnected_ws_rejected() -> None:
    def main() -> None:
        mgr = make_manager()
        ws = FakeWS()
        res = mgr.subscribe(ws, ["prices"], ["600519"])
        assert res["rejected"]

    main()


# ────────────────────────────────────────────────────────────────
#  缓存回放（订阅 / 重连）
# ────────────────────────────────────────────────────────────────

def test_replay_cached_prices_on_subscribe() -> None:
    async def main() -> None:
        mgr = make_manager()
        ws = FakeWS()
        await mgr.connect(ws)
        await mgr.broadcast_prices({"600519": {"price": 1500.0}, "000858": {"price": 120.0}})

        # 订阅前已有缓存 → 订阅后回放
        res = mgr.subscribe(ws, ["prices"], ["600519"])
        snapshot = mgr.replay_snapshot(ws)
        assert snapshot["prices"] == {"600519": {"price": 1500.0}}  # 仅订阅代码
        assert res["rejected"] == []

    run(main())


def test_reconnect_replays_alert_snapshot() -> None:
    async def main() -> None:
        mgr = make_manager()
        alert = {"code": "600519", "level": "critical", "pnl_pct": -0.12}

        # 第一次连接：订阅 alerts 并收到广播
        ws1 = FakeWS("ws1")
        await mgr.connect(ws1)
        mgr.subscribe(ws1, ["alerts"], [])
        await mgr.broadcast_alert(alert)
        assert ws1.messages_of_type("alert")

        # 断开后重连 → 订阅时回放缓存告警
        mgr.disconnect(ws1)
        ws2 = FakeWS("ws2")
        await mgr.connect(ws2)
        mgr.subscribe(ws2, ["alerts"], [])
        snapshot = mgr.replay_snapshot(ws2)
        assert snapshot["alerts"] == [alert]

    run(main())


# ────────────────────────────────────────────────────────────────
#  共享行情轮询（全局唯一循环）
# ────────────────────────────────────────────────────────────────

def test_shared_poll_loop_single_fetch_broadcasts_cached_subsets() -> None:
    async def main() -> None:
        fetched: list[list[str]] = []
        calls = {"n": 0}

        def fake_fetch(codes: list[str]) -> dict:
            calls["n"] += 1
            fetched.append(list(codes))
            return {c: {"price": float(i + 1) * 10.0} for i, c in enumerate(codes)}

        mgr = make_manager(fetch_prices=fake_fetch)
        ws_a = FakeWS("a")
        ws_b = FakeWS("b")
        await mgr.connect(ws_a)
        await mgr.connect(ws_b)
        mgr.subscribe(ws_a, ["prices"], ["600519"])
        mgr.subscribe(ws_b, ["prices"], ["000858"])
        assert mgr._poll_task is not None

        # 等待轮询循环跑几个周期
        await asyncio.sleep(0.25)
        mgr.maybe_stop_polling()
        await asyncio.sleep(0.05)

        assert calls["n"] >= 1, "共享循环应当执行拉取"
        # 每次拉取合并了两个客户端的所有订阅代码
        assert any(set(f) == {"600519", "000858"} for f in fetched)

        # 每个客户端只收到自己订阅代码的行情
        updates_a = ws_a.messages_of_type("price_update")
        updates_b = ws_b.messages_of_type("price_update")
        assert updates_a and updates_b
        assert set(updates_a[-1]["data"].keys()) == {"600519"}
        assert set(updates_b[-1]["data"].keys()) == {"000858"}

    run(main())


def test_poll_loop_stops_when_no_connections() -> None:
    async def main() -> None:
        mgr = make_manager(fetch_prices=lambda codes: {})
        ws = FakeWS()
        await mgr.connect(ws)
        mgr.subscribe(ws, ["prices"], ["600519"])
        assert mgr._poll_task is not None and not mgr._poll_task.done()
        mgr.disconnect(ws)
        await asyncio.sleep(0.05)
        assert mgr._poll_task is None or mgr._poll_task.done()

    run(main())


def test_alert_broadcast_helper_wired_to_subscribers() -> None:
    async def main() -> None:
        mgr = make_manager()
        ws = FakeWS()
        await mgr.connect(ws)
        mgr.subscribe(ws, ["alerts"], [])
        alert = {"code": "000001", "level": "warning", "pnl_pct": -0.05}
        await mgr.broadcast_alert(alert)
        sent = ws.messages_of_type("alert")
        assert sent and sent[-1]["data"] == alert
        # 未订阅 alerts 的客户端收不到
        ws2 = FakeWS("unsub")
        await mgr.connect(ws2)
        mgr.subscribe(ws2, ["prices"], ["600519"])
        await mgr.broadcast_alert(alert)
        assert not ws2.messages_of_type("alert")

    run(main())


def test_heartbeat_and_ping_via_manager() -> None:
    async def main() -> None:
        mgr = make_manager()
        ws = FakeWS()
        await mgr.connect(ws)
        mgr.subscribe(ws, ["system"], [])
        await mgr.send_to(ws, {"type": "pong"})
        assert ws.sent[-1] == {"type": "pong"}
        await mgr.send_heartbeat()
        assert ws.messages_of_type("heartbeat")

    run(main())


# ────────────────────────────────────────────────────────────────
#  Origin 校验（全栈 TestClient）
# ────────────────────────────────────────────────────────────────

def test_origin_rejected_with_1008(client):
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            "/api/v1/ws/monitor",
            headers={"origin": "http://evil.example.com"},
        ):
            pass
    assert exc_info.value.code == 1008


def test_origin_allowed_connect_and_subscribe(client, ws_test_manager, monkeypatch):
    import backend.app.ws.handlers as handlers_mod
    monkeypatch.setattr(handlers_mod, "get_ws_manager", lambda: ws_test_manager)

    with client.websocket_connect(
        "/api/v1/ws/monitor",
        headers={"origin": "http://localhost:5173"},
    ) as ws:
        ws.send_json({"type": "subscribe", "channels": ["prices"], "codes": ["600519"]})
        msg = ws.receive_json()
        assert msg["type"] == "subscribed"
        assert "600519" in msg["codes"]

        # 收到缓存回放（价格为订阅前缓存）
        replay = ws.receive_json()
        assert replay["type"] == "replay"
        assert "600519" in (replay["prices"] or {})

        # 收到共享轮询推送
        deadline = time.monotonic() + 3.0
        got_update = False
        while time.monotonic() < deadline:
            msg = ws.receive_json()
            if msg["type"] == "price_update":
                assert set(msg["data"].keys()) == {"600519"}
                got_update = True
                break
        assert got_update, "未收到行情推送"

        # 无效 JSON → error
        ws.send_text("{not-json")
        err = ws.receive_json()
        assert err["type"] == "error"

        # ping → pong
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_push_alert_helper_notifies_subscribers(client, ws_test_manager, monkeypatch):
    import backend.app.ws.handlers as handlers_mod
    monkeypatch.setattr(handlers_mod, "get_ws_manager", lambda: ws_test_manager)

    with client.websocket_connect(
        "/api/v1/ws/monitor",
        headers={"origin": "http://localhost:5173"},
    ) as ws:
        ws.send_json({"type": "subscribe", "channels": ["alerts"], "codes": []})
        assert ws.receive_json()["type"] == "subscribed"
        ws.receive_json()  # replay（空）

        asyncio.run(handlers_mod.push_alert({"code": "600519", "level": "critical", "pnl_pct": -0.2}))
        msg = ws.receive_json()
        assert msg["type"] == "alert"
        assert msg["data"]["pnl_pct"] == -0.2

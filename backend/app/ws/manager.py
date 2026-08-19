"""
WebSocket 连接管理器
====================
管理客户端连接、频道订阅、共享行情轮询与消息广播。

可靠性保证:
    - 每个客户端订阅上限（频道数 / 股票代码数）在 subscribe 时强制
    - 全局共享一个行情轮询循环：合并所有客户端的订阅代码，单次拉取后
      向各客户端广播其订阅代码的缓存行情（不再每个客户端一个循环）
    - 缓存最近一次行情与告警快照，客户端订阅/重连时回放（replay）
    - broadcast_alert 供风控等其他模块推送告警（自动缓存 + 广播）
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from typing import Callable, Optional

from fastapi import WebSocket

from ..config import (
    POLL_INTERVAL_CLOSED,
    POLL_INTERVAL_MARKET,
    WS_MAX_CHANNELS,
    WS_MAX_CODES,
    WS_POLL_IDLE_SLEEP,
    is_market_hours,
)

# 默认同步价格拉取函数（在共享轮询循环中通过线程池调用，避免阻塞事件循环）
def _default_fetch_prices(codes: list[str]) -> dict:
    try:
        from p5_live_monitor import fetch_realtime_prices
        return fetch_realtime_prices(codes)
    except Exception:
        return {}


class ConnectionManager:
    """管理 WebSocket 连接和频道订阅。"""

    def __init__(
        self,
        fetch_prices: Optional[Callable[[list[str]], dict]] = None,
        max_channels: int = WS_MAX_CHANNELS,
        max_codes: int = WS_MAX_CODES,
        poll_interval_market: float = POLL_INTERVAL_MARKET,
        poll_interval_closed: float = POLL_INTERVAL_CLOSED,
        idle_sleep: float = WS_POLL_IDLE_SLEEP,
    ) -> None:
        # WebSocket -> 订阅的频道集合
        self._connections: dict[WebSocket, set[str]] = {}
        # WebSocket -> 订阅的股票代码集合
        self._subscriptions: dict[WebSocket, set[str]] = {}
        # 活跃度追踪
        self._last_activity: dict[WebSocket, float] = {}
        # 缓存快照（供回放）
        self._latest_prices: dict[str, dict] = {}
        self._latest_alerts: dict[str, dict] = {}
        # 共享轮询循环
        self._poll_task: Optional[asyncio.Task] = None
        self._fetch_prices = fetch_prices or _default_fetch_prices
        self._max_channels = max_channels
        self._max_codes = max_codes
        self._poll_interval_market = poll_interval_market
        self._poll_interval_closed = poll_interval_closed
        self._idle_sleep = idle_sleep
        self._poll_started = False

    # ────────────────────────────────────────────────────────────
    #  连接生命周期
    # ────────────────────────────────────────────────────────────

    async def connect(self, websocket: WebSocket) -> None:
        """接受新的 WebSocket 连接。"""
        await websocket.accept()
        self._connections[websocket] = set()
        self._subscriptions[websocket] = set()
        self._last_activity[websocket] = time.monotonic()
        self.ensure_polling()

    def disconnect(self, websocket: WebSocket) -> None:
        """移除断开的连接；无连接时停止共享轮询循环。"""
        self._connections.pop(websocket, None)
        self._subscriptions.pop(websocket, None)
        self._last_activity.pop(websocket, None)
        self.maybe_stop_polling()

    # ────────────────────────────────────────────────────────────
    #  订阅管理（含上限与回放）
    # ────────────────────────────────────────────────────────────

    def subscribe(
        self,
        websocket: WebSocket,
        channels: list[str],
        codes: list[str] | None = None,
    ) -> dict:
        """订阅频道和股票代码。返回实际生效的订阅与拒绝原因。

        返回值: {"channels": [...], "codes": [...], "rejected": [原因...]}
        超过上限的频道/代码被拒绝（不生效）。
        """
        result: dict = {"channels": [], "codes": [], "rejected": []}
        if websocket not in self._connections:
            result["rejected"].append("连接未建立")
            return result

        # 频道上限
        current_channels = set(self._connections[websocket])
        for ch in channels:
            if ch in current_channels:
                continue
            if len(current_channels) >= self._max_channels:
                result["rejected"].append(f"频道订阅数超过上限 {self._max_channels}")
                continue
            current_channels.add(ch)
        self._connections[websocket] = current_channels

        # 股票代码上限
        if codes:
            current_codes = set(self._subscriptions[websocket])
            for code in codes:
                code = str(code).strip()
                if not code or code in current_codes:
                    continue
                if len(current_codes) >= self._max_codes:
                    result["rejected"].append(f"股票代码订阅数超过上限 {self._max_codes}")
                    continue
                current_codes.add(code)
            self._subscriptions[websocket] = current_codes

        result["channels"] = [c for c in channels if c in current_channels]
        result["codes"] = [c for c in codes or [] if c in self._subscriptions[websocket]]
        self._last_activity[websocket] = time.monotonic()
        return result

    def unsubscribe(self, websocket: WebSocket, channels: list[str]) -> list[str]:
        """取消订阅频道。返回实际生效的频道。"""
        if websocket not in self._connections:
            return []
        current = set(self._connections[websocket])
        removed = [ch for ch in channels if ch in current]
        current.difference_update(channels)
        self._connections[websocket] = current
        self._last_activity[websocket] = time.monotonic()
        return removed

    def get_subscribed_codes(self, websocket: WebSocket) -> set[str]:
        """获取指定连接订阅的股票代码。"""
        return self._subscriptions.get(websocket, set())

    def get_subscribed_channels(self, websocket: WebSocket) -> set[str]:
        """获取指定连接订阅的频道。"""
        return self._connections.get(websocket, set())

    def replay_snapshot(self, websocket: WebSocket) -> dict:
        """返回订阅频道的缓存快照（连接/订阅时回放）。"""
        channels = self.get_subscribed_channels(websocket)
        snapshot: dict = {"prices": None, "alerts": None}
        if "prices" in channels:
            codes = self.get_subscribed_codes(websocket)
            snapshot["prices"] = {c: self._latest_prices.get(c) for c in codes if c in self._latest_prices}
        if "alerts" in channels:
            snapshot["alerts"] = list(self._latest_alerts.values())
        return snapshot

    # ────────────────────────────────────────────────────────────
    #  广播 / 发送
    # ────────────────────────────────────────────────────────────

    async def broadcast(self, channel: str, data: dict) -> None:
        """向所有订阅了指定频道的客户端广播消息。"""
        message = json.dumps(data, ensure_ascii=False)
        stale = []
        for ws, channels in list(self._connections.items()):
            if channel in channels:
                try:
                    await ws.send_text(message)
                except Exception:
                    stale.append(ws)
        for ws in stale:
            self.disconnect(ws)

    async def send_to(self, websocket: WebSocket, data: dict) -> None:
        """向单个客户端发送消息。"""
        try:
            message = json.dumps(data, ensure_ascii=False)
            await websocket.send_text(message)
        except Exception:
            self.disconnect(websocket)

    async def broadcast_prices(self, prices: dict) -> None:
        """广播实时价格更新（先更新缓存快照，再向所有订阅者推送）。"""
        for code, price in prices.items():
            if isinstance(price, dict):
                self._latest_prices[code] = price
            else:
                self._latest_prices[code] = {"price": price}
        await self.broadcast("prices", {
            "type": "price_update",
            "timestamp": datetime.now().isoformat(),
            "data": prices,
        })

    async def _publish_prices(self, prices: dict) -> None:
        """共享轮询循环专用：更新缓存快照，并按客户端订阅代码过滤后推送。"""
        for code, price in prices.items():
            if isinstance(price, dict):
                self._latest_prices[code] = price
            else:
                self._latest_prices[code] = {"price": price}
        message = json.dumps({
            "type": "price_update",
            "timestamp": datetime.now().isoformat(),
            "data": prices,
        }, ensure_ascii=False)
        stale = []
        for ws, channels in list(self._connections.items()):
            if "prices" in channels:
                codes = self._subscriptions.get(ws, set())
                subset = {c: prices[c] for c in codes if c in prices}
                if not subset:
                    continue
                try:
                    await ws.send_text(json.dumps({
                        "type": "price_update",
                        "timestamp": datetime.now().isoformat(),
                        "data": subset,
                    }, ensure_ascii=False))
                except Exception:
                    stale.append(ws)
        for ws in stale:
            self.disconnect(ws)

    async def broadcast_alert(self, alert: dict) -> None:
        """广播风控告警（先更新缓存快照，供订阅者回放）。"""
        key = str(alert.get("code", alert.get("id", "alert")))
        self._latest_alerts[key] = alert
        await self.broadcast("alerts", {
            "type": "alert",
            "timestamp": datetime.now().isoformat(),
            "data": alert,
        })

    def add_alert(self, alert: dict) -> None:
        """将告警加入缓存快照（不广播）。供外部模块预置告警。"""
        key = str(alert.get("code", alert.get("id", "alert")))
        self._latest_alerts[key] = alert

    async def send_heartbeat(self) -> None:
        """发送心跳到所有连接。"""
        await self.broadcast("system", {
            "type": "heartbeat",
            "timestamp": datetime.now().isoformat(),
        })

    # ────────────────────────────────────────────────────────────
    #  共享行情轮询循环（全局唯一）
    # ────────────────────────────────────────────────────────────

    def ensure_polling(self) -> None:
        """确保共享行情轮询循环已启动（全局仅一个）。"""
        if self._poll_task is not None and not self._poll_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._poll_task = loop.create_task(self._poll_loop())

    def maybe_stop_polling(self) -> None:
        """无任何连接时停止共享轮询循环。"""
        if self._poll_task is None or self._poll_task.done():
            return
        if self._connections:
            return
        self._poll_task.cancel()
        self._poll_task = None

    def stop_polling(self) -> None:
        """强制停止共享轮询循环（服务器关闭时调用）。"""
        if self._poll_task is not None and not self._poll_task.done():
            self._poll_task.cancel()
            self._poll_task = None

    def _poll_interval(self) -> float:
        try:
            return self._poll_interval_market if is_market_hours() else self._poll_interval_closed
        except Exception:
            return self._poll_interval_market

    def _all_subscribed_codes(self) -> list[str]:
        codes: set[str] = set()
        for ws, subs in list(self._subscriptions.items()):
            if ws in self._connections and subs:
                codes.update(subs)
        return sorted(codes)

    async def _poll_loop(self) -> None:
        """全局唯一的行情轮询循环：合并订阅代码、单次拉取、按客户端推送缓存。"""
        while True:
            try:
                codes = self._all_subscribed_codes()
                if not codes:
                    await asyncio.sleep(self._idle_sleep)
                    continue
                try:
                    loop = asyncio.get_running_loop()
                    fetched = await loop.run_in_executor(None, self._fetch_prices, codes)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    fetched = {}
                if fetched:
                    await self._publish_prices(fetched)
                await asyncio.sleep(self._poll_interval())
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(self._poll_interval())

    # ────────────────────────────────────────────────────────────
    #  统计
    # ────────────────────────────────────────────────────────────

    @property
    def active_connections(self) -> int:
        """活跃连接数。"""
        return len(self._connections)

    @property
    def total_subscriptions(self) -> dict[str, int]:
        """各频道订阅数统计。"""
        counts: dict[str, int] = {}
        for channels in self._connections.values():
            for ch in channels:
                counts[ch] = counts.get(ch, 0) + 1
        return counts


# 全局单例
_manager: ConnectionManager | None = None


def get_ws_manager() -> ConnectionManager:
    """获取全局 WebSocket 连接管理器。"""
    global _manager
    if _manager is None:
        _manager = ConnectionManager()
    return _manager


def reset_ws_manager() -> None:
    """重置全局单例（测试用）。旧管理器停止轮询。"""
    global _manager
    old, _manager = _manager, None
    if old is not None:
        old.stop_polling()

"""
WebSocket 事件处理器
====================
处理客户端消息（订阅/取消订阅/心跳）、连接来源校验、共享行情推送。

连接流程:
    1. 校验 Origin 头是否在允许列表内（否则以 1008 拒绝）
    2. 建立连接，启动共享行情轮询（全局唯一，见 ConnectionManager）
    3. 订阅成功/重连时回放缓存的行情与告警快照
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..config import HEARTBEAT_INTERVAL, WS_ALLOWED_ORIGINS
from .manager import get_ws_manager

ws_router = APIRouter()

# 支持的可订阅频道
KNOWN_CHANNELS = frozenset({"prices", "alerts", "system"})


def _origin_allowed(origin: str | None) -> bool:
    """校验 Origin 头。无 Origin 头（非浏览器客户端/测试）视为允许。"""
    if not origin:
        return True
    return origin in WS_ALLOWED_ORIGINS


@ws_router.websocket("/monitor")
async def ws_monitor(websocket: WebSocket):
    """实时监控 WebSocket 端点。

    客户端消息格式:
        { type: "subscribe", channels: ["prices","alerts"], codes: ["600519","000858"] }
        { type: "unsubscribe", channels: ["alerts"] }
        { type: "ping" }

    服务端消息格式:
        { type: "subscribed", channels, codes, rejected }
        { type: "replay", prices, alerts }        # 订阅/重连时回放缓存快照
        { type: "price_update", timestamp, data }
        { type: "alert", timestamp, data }
        { type: "heartbeat", timestamp }
        { type: "pong" }
        { type: "error", code, message }
    """
    if not _origin_allowed(websocket.headers.get("origin")):
        await websocket.close(code=1008, reason="origin not allowed")
        return

    manager = get_ws_manager()
    await manager.connect(websocket)

    # 启动心跳任务（每个客户端独立心跳）
    heartbeat_task = asyncio.create_task(_heartbeat_loop(websocket, manager))

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await manager.send_to(websocket, {
                    "type": "error",
                    "code": "invalid_json",
                    "message": "无效的 JSON 消息",
                })
                continue

            if not isinstance(msg, dict):
                await manager.send_to(websocket, {
                    "type": "error",
                    "code": "invalid_message",
                    "message": "消息必须是 JSON 对象",
                })
                continue

            msg_type = msg.get("type", "")

            if msg_type == "subscribe":
                channels = [c for c in msg.get("channels", []) if isinstance(c, str) and c in KNOWN_CHANNELS]
                codes = [c for c in msg.get("codes", []) if isinstance(c, str) and c.strip()]
                applied = manager.subscribe(websocket, channels, codes)
                await manager.send_to(websocket, {
                    "type": "subscribed",
                    "channels": applied["channels"],
                    "codes": applied["codes"],
                    "rejected": applied["rejected"],
                })
                # 回放缓存快照（重连/订阅补发）
                snapshot = manager.replay_snapshot(websocket)
                if snapshot["prices"] or snapshot["alerts"]:
                    await manager.send_to(websocket, {
                        "type": "replay",
                        "prices": snapshot["prices"] or {},
                        "alerts": snapshot["alerts"] or [],
                    })

            elif msg_type == "unsubscribe":
                channels = [c for c in msg.get("channels", []) if isinstance(c, str)]
                removed = manager.unsubscribe(websocket, channels)
                await manager.send_to(websocket, {
                    "type": "unsubscribed",
                    "channels": removed,
                })

            elif msg_type == "ping":
                await manager.send_to(websocket, {"type": "pong"})

            else:
                await manager.send_to(websocket, {
                    "type": "error",
                    "code": "unknown_type",
                    "message": f"未知消息类型: {msg_type}",
                })

    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        heartbeat_task.cancel()
        manager.disconnect(websocket)


async def _heartbeat_loop(websocket: WebSocket, manager) -> None:
    """定期发送心跳。"""
    while True:
        try:
            await asyncio.sleep(HEARTBEAT_INTERVAL)
            await manager.send_to(websocket, {
                "type": "heartbeat",
                "timestamp": "",
            })
        except asyncio.CancelledError:
            break
        except Exception:
            break


async def push_alert(alert: dict) -> None:
    """外部模块（风控等）推送告警：更新缓存快照并广播给 alerts 订阅者。"""
    manager = get_ws_manager()
    await manager.broadcast_alert(alert)

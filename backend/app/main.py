"""
FastAPI 主入口 — 量化交易系统 Web UI
=====================================
启动时必须导入 _proxy_bypass 并设置 sys.path，
确保后续所有 P 模块导入正确工作。
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
#  关键: 在导入任何量化模块之前设置 sys.path 和代理绕过
# ═══════════════════════════════════════════════════════════════

_BACKEND_DIR = Path(__file__).parent.parent.resolve()
_PROJECT_ROOT = _BACKEND_DIR.parent

# 将项目根目录加入 sys.path（P 模块使用相对导入需要）
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 导入代理绕过模块（必须在任何 akshare 导入之前）
try:
    import _proxy_bypass  # noqa: F401
except ImportError:
    pass  # 在非 Windows 或无代理环境下可能不存在

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import APP_HOST, APP_PORT, DEBUG
from .tasks import BackgroundTaskManager, get_task_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理。"""
    # 启动时
    from .config import ensure_dirs
    ensure_dirs()
    get_task_manager()  # 初始化全局任务管理器
    import sys as _sys
    try: _sys.stdout.reconfigure(encoding='utf-8')
    except: pass
    print("Quant Trading System Web UI starting...")
    print(f"   Project: {_PROJECT_ROOT}")
    print(f"   API: http://{APP_HOST}:{APP_PORT}")
    print(f"   Docs: http://{APP_HOST}:{APP_PORT}/docs")
    yield
    # 关闭时（有界关闭：不阻塞服务器退出）
    tm = get_task_manager()
    tm.shutdown()
    from .ws.manager import get_ws_manager
    get_ws_manager().stop_polling()
    print("Quant Trading System Web UI shut down")


app = FastAPI(
    title="量化交易系统 Web UI",
    version="0.1.0",
    description="A股量化选股 + AI深度分析 — Web Dashboard",
    lifespan=lifespan,
)

# CORS — 允许前端开发服务器
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════
#  路由注册
# ═══════════════════════════════════════════════════════════════

from .api.router import api_router
from .ws.handlers import ws_router

app.include_router(api_router, prefix="/api/v1")
app.include_router(ws_router, prefix="/api/v1/ws")


@app.get("/api/health")
async def health():
    """健康检查端点。"""
    return {"status": "ok", "service": "quant-trading-ui"}

"""
FastAPI 依赖注入
================
全局单例和常用依赖项。
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import PORTFOLIO_STATE_PATH
from .tasks import BackgroundTaskManager, get_task_manager


def get_project_root() -> Path:
    """返回项目根目录。"""
    from .config import PROJECT_ROOT
    return PROJECT_ROOT


def load_portfolio_state() -> dict:
    """加载持仓状态（只读，不缓存）。"""
    if not PORTFOLIO_STATE_PATH.exists():
        return {
            "total_cash": 100000.0,
            "peak_value": 100000.0,
            "drawdown_pct": 0.0,
            "circuit_breaker": False,
            "circuit_breaker_until": "",
            "last_update": "",
            "trade_log": [],
            "positions": {},
        }
    import json
    return json.loads(PORTFOLIO_STATE_PATH.read_text(encoding="utf-8"))


def load_decisions() -> list[dict]:
    """加载决策日志。"""
    from .config import DECISIONS_PATH
    if not DECISIONS_PATH.exists():
        return []
    import json
    return json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))

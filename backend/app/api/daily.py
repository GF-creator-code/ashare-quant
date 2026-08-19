"""P7 日度决策流水线 API — 集成 p7_daily_decision 模块。"""

from __future__ import annotations

import sys

from fastapi import APIRouter

from ..config import PROJECT_ROOT
from ..tasks import get_task_manager

router = APIRouter()

# ─── 懒加载 P7 ───

_p7_module = None


def _get_p7():
    global _p7_module
    if _p7_module is not None:
        return _p7_module
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import p7_daily_decision
    _p7_module = p7_daily_decision
    return _p7_module


# ─── REST 端点 ───

@router.get("/stage/{stage}")
async def get_stage(stage: int):
    """获取指定阶段的状态数据。stage: 0=预检, 1=选股, 2=挑票, 3=分析, 4=执行, 5=风控"""
    stage_names = {
        0: "预检 — 模型健康检查",
        1: "阶段1 — 量化选股",
        2: "阶段2 — 选择目标",
        3: "阶段3 — 因子注入 + LLM决策",
        4: "阶段4 — 开仓/调仓",
        5: "阶段5 — 风控更新",
    }

    if stage < 0 or stage > 5:
        return {"error": "无效的阶段编号 (0-5)"}

    try:
        p7 = _get_p7()

        if stage == 0:
            result = p7.model_health_check()
            return {"stage": 0, "title": stage_names[0], "data": result, "available_actions": ["next"]}
        elif stage == 1:
            # 检测市场状态
            regime, label, multiplier = p7.detect_regime()
            return {
                "stage": 1, "title": stage_names[1],
                "data": {"regime": regime, "label": label, "multiplier": multiplier},
                "available_actions": ["next", "back"],
            }
        elif stage == 3:
            return {"stage": 3, "title": stage_names[3], "data": {"message": "需要指定股票代码进行因子注入"},
                    "available_actions": ["run", "back"]}
        elif stage == 4:
            return {"stage": 4, "title": stage_names[4], "data": {"message": "准备开仓"},
                    "available_actions": ["execute", "back"]}
        elif stage == 5:
            return {"stage": 5, "title": stage_names[5], "data": {"message": "最终风控检查"},
                    "available_actions": ["finish", "back"]}
        else:
            return {"stage": stage, "title": stage_names.get(stage, ""), "data": {},
                    "available_actions": ["next", "back"]}
    except Exception as e:
        return {"stage": stage, "title": stage_names.get(stage, ""), "data": {"error": str(e)},
                "available_actions": ["retry"]}


@router.post("/start")
async def start_daily():
    """启动完整日度决策流程（后台任务）。"""
    tm = get_task_manager()
    task_id = tm.create_task("daily_decision", _run_daily_workflow)
    return {"message": "日度决策已启动", "task_id": task_id}


def _run_daily_workflow() -> dict:
    """在线程池中运行完整日度决策流程。"""
    try:
        p7 = _get_p7()
        # P7 是交互式的 CLI 程序，后端调用时需要模拟输入
        # 这里返回可用命令，让前端驱动
        return {"message": "P7 日度决策需在终端交互运行。后端已就绪。", "status": "ready"}
    except Exception as e:
        return {"message": f"启动失败: {e}", "status": "error"}

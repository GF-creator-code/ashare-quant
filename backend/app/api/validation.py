"""P3 前向验证 API — 统一服务层集成。

返回与 :class:`quant.services.models.ValidationSummary` 对齐的类型化 dict。
regime_split 的条目是 dict (``{"mean_ic": ..., "n": ...}``), 在这里被展平为
float — 不再对 dict 直接 round。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..tasks import TaskQueueFullError, get_task_manager

router = APIRouter()

_validation_service = None


def _get_validation_service():
    global _validation_service
    if _validation_service is None:
        from quant.services import ValidationService

        _validation_service = ValidationService()
    return _validation_service


# ─── REST 端点 ───

@router.get("/results")
async def validation_results():
    """读取已有的回测验证结果 (类型化 dict)。"""
    try:
        summary = _get_validation_service().summary()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取验证结果失败: {exc}") from exc

    payload = summary.to_dict()
    if summary.error:
        if "不存在" in summary.error:
            raise HTTPException(status_code=404, detail=summary.error)
        raise HTTPException(status_code=500, detail=summary.error)
    return payload


@router.post("/run")
async def run_validation(windows: int = 12, horizon: int = 20):
    """运行前向窗口回测（后台任务, 轮询契约同 screener）。"""
    tm = get_task_manager()
    try:
        task_id = tm.create_task("validation", _run_validation_task, windows, horizon)
    except TaskQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {
        "task_id": task_id,
        "task_type": "validation",
        "status": "running",
        "message": "回测任务已提交",
    }


def _run_validation_task(windows: int, horizon: int) -> dict:
    """后台任务: 运行 P3 前向验证。"""
    try:
        summary = _get_validation_service().run(windows=windows, horizon=horizon)
    except Exception as exc:
        return {"error": f"回测失败: {exc}"}
    payload = summary.to_dict()
    payload["message"] = "回测完成"
    return payload

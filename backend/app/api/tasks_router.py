"""后台任务查询 API — 通用任务轮询端点。"""

from fastapi import APIRouter, HTTPException

from ..tasks import get_task_manager

router = APIRouter()


@router.get("/{task_id}")
async def get_task(task_id: str):
    """查询后台任务状态。"""
    tm = get_task_manager()
    task = tm.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
    return {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "status": task.status,
        "progress_pct": task.progress_pct,
        "message": task.message,
        "result": task.result,
        "error": task.error,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
    }


@router.get("")
async def list_tasks():
    """列出所有后台任务。"""
    tm = get_task_manager()
    tasks = tm.list_tasks()
    return {
        "tasks": [
            {
                "task_id": t.task_id,
                "task_type": t.task_type,
                "status": t.status,
                "progress_pct": t.progress_pct,
                "message": t.message,
                "result": t.result,
                "error": t.error,
                "created_at": t.created_at,
                "updated_at": t.updated_at,
            }
            for t in tasks
        ]
    }

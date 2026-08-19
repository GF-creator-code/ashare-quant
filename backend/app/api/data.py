"""数据管理 API — 集成 data_engine 模块。"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from fastapi import APIRouter, HTTPException

from ..config import DATA_CACHE_DIR, PROJECT_ROOT, get_python
from ..models import DataCacheStats, TaskSubmitResponse
from ..tasks import TaskQueueFullError, get_task_manager

router = APIRouter()

# ─── 懒加载 data_engine ───

_data_engine = None


def _get_de():
    global _data_engine
    if _data_engine is not None:
        return _data_engine
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import data_engine
    _data_engine = data_engine
    return _data_engine


def _submit_data_task(task_type: str, message: str) -> dict:
    """提交数据任务（后台线程池），队列满时返回 429。"""
    tm = get_task_manager()
    try:
        task_id = tm.create_task(task_type, _run_data_command, task_type)
    except TaskQueueFullError as e:
        raise HTTPException(status_code=429, detail=str(e)) from e
    return {"message": message, "task_id": task_id}


# ─── REST 端点 ───

@router.get("/cache/stats", response_model=DataCacheStats)
def cache_stats() -> dict:
    """查看数据缓存统计。"""
    parquet_path = DATA_CACHE_DIR / "csi300_daily.parquet"
    meta_path = DATA_CACHE_DIR / "csi300_meta.json"

    stats: dict = {
        "stock_count": 0,
        "date_range_start": "",
        "date_range_end": "",
        "last_build": "",
        "last_update": "",
        "row_count": 0,
        "file_size_mb": 0.0,
    }

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            stats["stock_count"] = meta.get("n_stocks", 0)
            dates = meta.get("date_range", [])
            if len(dates) >= 2:
                stats["date_range_start"] = dates[0]
                stats["date_range_end"] = dates[1]
            stats["last_build"] = meta.get("build_date", "")
            stats["row_count"] = meta.get("n_rows", 0)
        except (json.JSONDecodeError, OSError):
            pass

    if parquet_path.exists():
        try:
            stats["file_size_mb"] = os.path.getsize(str(parquet_path)) / (1024 * 1024)
        except OSError:
            pass

    return stats


@router.post("/update", response_model=TaskSubmitResponse)
def update_data() -> dict:
    """增量更新数据缓存（后台任务）。"""
    return _submit_data_task("data_update", "数据更新任务已提交")


@router.post("/build", response_model=TaskSubmitResponse)
def build_cache() -> dict:
    """首次构建数据缓存（后台任务，耗时约20-30分钟）。"""
    return _submit_data_task("data_build", "数据构建任务已提交（预计20-30分钟）")


def _run_data_command(task_type: str) -> dict:
    """在线程池中执行 data_engine 子进程（--update / --build）。

    使用中央配置提供的 Python 解释器（不硬编码 Scripts/python.exe），
    检查子进程返回码，非零退出视为任务失败。
    """
    try:
        py = get_python()
    except RuntimeError as e:
        raise RuntimeError(f"未找到可用 Python 解释器: {e}") from e

    flag = "--update" if task_type == "data_update" else "--build"
    timeout = 300 if task_type == "data_update" else 1800
    script = str(PROJECT_ROOT / "data_engine.py")

    result = subprocess.run(
        [py, script, flag],
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        stderr_tail = (result.stderr or "").strip()[-2000:]
        raise RuntimeError(
            f"data_engine 子进程退出码 {result.returncode}: {stderr_tail or '无错误输出'}"
        )
    return {"output": result.stdout, "error": result.stderr}

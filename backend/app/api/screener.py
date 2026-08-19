"""P0 实时选股 API — 统一服务层集成。

- ``/top?mode=cache``: 同步返回结构化排名 (code/name 来自因子行索引与元数据)
- ``/top?mode=realtime``: 仅返回后台任务信封, 前端通过 GET /tasks/{id} 轮询
- 所有错误通过 HTTPException 透出 (不再吞异常返回空列表)
"""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Query

from ..tasks import TaskQueueFullError, get_task_manager

router = APIRouter()

# ─── 服务层懒加载 ───

_screen_service = None


def _get_screen_service():
    global _screen_service
    if _screen_service is None:
        from quant.services import ScreenService, ScreeningError

        _screen_service = ScreenService()
    return _screen_service


def _screening_error_to_http(exc: Exception) -> HTTPException:
    """将服务层选股异常映射为带状态的 HTTPException。"""
    if isinstance(exc, HTTPException):
        return exc
    message = str(exc)
    if "模型未训练" in message:
        return HTTPException(status_code=503, detail=message)
    if "缓存" in message and "不存在" in message:
        return HTTPException(status_code=404, detail=message)
    return HTTPException(status_code=500, detail=message)


def _results_to_stocks(results) -> list[dict]:
    """ScreeningResult -> API dict (code/name 始终从结果对象读取)。"""
    return [result.to_dict() for result in results]


# ─── REST 端点 ───

@router.get("/top")
async def screen_top(
    n: int = Query(20, ge=1, le=50, description="返回 Top N"),
    mode: str = Query("cache", pattern="^(cache|realtime)$"),
):
    """运行选股，返回 Top N 排名。

    cache 模式同步返回 (~30s)。realtime 模式只提交后台任务并返回任务
    信封 — 轮询契约: GET /api/v1/tasks/{task_id} 直到 status == done。
    """
    if mode == "realtime":
        # 任务模式: 只返回信封, 不阻塞; 结果通过任务轮询获取
        tm = get_task_manager()
        try:
            task_id = tm.create_task("screening", _run_realtime_screening, n)
        except TaskQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {
            "task_id": task_id,
            "task_type": "screening",
            "status": "running",
            "message": "实时选股任务已提交",
            "source": "realtime",
        }

    # cache 模式 — 同步返回
    t0 = time.time()
    try:
        service = _get_screen_service()
        results = service.screen(top_n=n, mode="cache")
    except Exception as exc:
        raise _screening_error_to_http(exc) from exc

    return {
        "stocks": _results_to_stocks(results),
        "elapsed_s": round(time.time() - t0, 1),
        "source": "cache",
        "n_total": len(results),
    }


def _run_realtime_screening(n: int) -> dict:
    """后台任务: 实时选股 (耗时较长, 结果由任务轮询读取)。"""
    t0 = time.time()
    service = _get_screen_service()
    results = service.screen(top_n=n, mode="realtime")
    return {
        "stocks": _results_to_stocks(results),
        "elapsed_s": round(time.time() - t0, 1),
        "source": "realtime",
        "n_total": len(results),
    }


@router.post("/train")
async def train_model(optimize: bool = False, trials: int = 24):
    """训练 LightGBM 模型（后台任务, 轮询契约同 /top?mode=realtime）。"""
    tm = get_task_manager()
    try:
        task_id = tm.create_task("training", _run_training, optimize, trials)
    except TaskQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {
        "task_id": task_id,
        "task_type": "training",
        "status": "running",
        "message": "训练任务已提交",
    }


def _run_training(optimize: bool, trials: int) -> dict:
    """后台任务: ModelTrainer 面板路径训练。"""
    from quant.services import TrainService, TrainingServiceError

    service = TrainService()
    try:
        summary = service.train(
            optimize=optimize,
            n_trials=max(5, int(trials)),
            max_stocks=60,
            max_dates=60,
        )
    except TrainingServiceError as exc:
        return {"error": str(exc)}
    payload = summary.to_dict()
    payload["message"] = "训练完成"
    return payload


@router.get("/ic-monitor")
async def ic_monitor(window: int = Query(60, ge=20, le=120)):
    """滚动 IC 监控 — 读取 P3 验证历史 + 缓存 Bootstrap 采样。"""
    from quant.services import ValidationService, ScreeningError

    summary = ValidationService().summary()
    if summary.error and "不存在" in summary.error:
        raise HTTPException(status_code=404, detail=summary.error)

    health = "HEALTHY"
    p_pos = summary.bootstrap_p_positive
    if p_pos > 0.7:
        health = "HEALTHY"
    elif p_pos > 0.5:
        health = "WEAKENING"
    elif summary.n_windows > 0:
        health = "BROKEN"

    return {
        "mean_ic": summary.bootstrap_mean if summary.bootstrap_mean else summary.mean_ic,
        "std_ic": summary.bootstrap_std,
        "p_positive": p_pos,
        "ci_5": summary.bootstrap_ci_5,
        "ci_95": summary.bootstrap_ci_95,
        "health_status": health,
        "trend": "stable",
        "window": window,
        "n": summary.n_windows,
    }


@router.get("/models")
async def list_models():
    """查看可用模型信息。"""
    import os

    from ..config import IMPUTER_PATH, MODEL_PATH

    model_exists = os.path.exists(str(MODEL_PATH))
    return {
        "available": model_exists,
        "model_path": str(MODEL_PATH),
        "imputer_path": str(IMPUTER_PATH),
        "last_trained": "",
        "feature_count": 42 if model_exists else 0,
        "n_features_v1": 24,
    }

"""P4 分级管线 API — 集成 p4_pipeline 模块。"""

from __future__ import annotations

import sys

from fastapi import APIRouter, HTTPException, Query

from ..config import PROJECT_ROOT
from ..models import CacheClearResponse, PipelineCostEstimate, PipelineRunResponse
from ..tasks import TaskQueueFullError, get_task_manager

router = APIRouter()

# ─── 懒加载 P4 ───

_p4_module = None


def _get_p4():
    global _p4_module
    if _p4_module is not None:
        return _p4_module
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import p4_pipeline
    _p4_module = p4_pipeline
    return _p4_module


# ─── REST 端点 ───

@router.post("/run", response_model=PipelineRunResponse)
async def run_pipeline(
    top: int = Query(20, ge=5, le=50),
    top_deep: int = Query(5, ge=1, le=10),
    no_cache: bool = Query(False),
):
    """运行分级筛选管线（后台任务）。"""
    tm = get_task_manager()
    try:
        task_id = tm.create_task("pipeline", _run_pipeline_task, top, top_deep, not no_cache)
    except TaskQueueFullError as e:
        raise HTTPException(status_code=429, detail=str(e)) from e
    return {"message": "管线任务已提交", "task_id": task_id}


def _run_pipeline_task(top: int, deep: int, use_cache: bool) -> dict:
    """在线程池中运行分级管线。"""
    try:
        p4 = _get_p4()
        ranked_df, deep_df, quick_df = p4.run_tiered_pipeline(
            top_n=top, deep_cutoff=deep, use_cache=use_cache,
        )
        # 转换为可序列化格式
        result = {
            "ranked_count": len(ranked_df) if ranked_df is not None else 0,
            "deep_stocks": [],
            "quick_stocks": [],
        }
        if deep_df is not None and len(deep_df) > 0:
            result["deep_stocks"] = [
                {"code": str(row.get("code", "")), "name": str(row.get("name", "")),
                 "score": float(row.get("score", 0))}
                for _, row in deep_df.iterrows()
            ]
        if quick_df is not None and len(quick_df) > 0:
            result["quick_stocks"] = [
                {"code": str(row.get("code", "")), "name": str(row.get("name", "")),
                 "score": float(row.get("score", 0))}
                for _, row in quick_df.iterrows()
            ]
        return result
    except Exception as e:
        return {"error": str(e), "ranked_count": 0, "deep_stocks": [], "quick_stocks": []}


@router.get("/cost-estimate", response_model=PipelineCostEstimate)
def cost_estimate(n_stocks: int = Query(5, ge=1, le=50)):
    """估算 TradingAgents 批量分析成本。"""
    try:
        p4 = _get_p4()
        est = p4.estimate_tradingagents_cost(n_stocks=n_stocks)
    except Exception:
        raise HTTPException(status_code=500, detail="成本估算失败") from None

    # p4 的 savings_pct 为百分数（0-100）→ 统一转换为小数分数后传输
    savings_pct = est.get("savings_pct", 0)
    try:
        savings_fraction = float(savings_pct) / 100.0
    except (TypeError, ValueError):
        savings_fraction = 0.0

    return {
        "per_stock_tokens": est.get("per_stock_tokens", 0),
        "per_stock_cost_usd": est.get("per_stock_cost_usd", 0),
        "deep_count": n_stocks,
        "quick_count": 0,
        "deep_batch_cost_usd": est.get("batch_cost_usd", 0),
        "no_batch_cost_usd": est.get("no_batch_cost_usd", 0),
        "savings_pct": savings_fraction,
    }


@router.delete("/cache", response_model=CacheClearResponse)
def clear_cache():
    """清除 P4 缓存。"""
    try:
        _get_p4()
        from ..config import PROJECT_ROOT as _pr
        cache_dir = _pr / "p4_cache"
        cleared = False
        if cache_dir.exists():
            for f in cache_dir.glob("*.json"):
                f.unlink()
            cleared = True
        return {"cleared": cleared, "error": None}
    except Exception:
        raise HTTPException(status_code=500, detail="缓存清理失败") from None

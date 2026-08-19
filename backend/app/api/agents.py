"""TradingAgents LLM 多智能体分析 API。"""

from __future__ import annotations

import sys
import threading
from datetime import datetime

from fastapi import APIRouter, HTTPException

from ..config import PROJECT_ROOT
from ..models import AgentResultResponse, AnalyzeRequest, AnalyzeSubmitResponse
from ..tasks import TaskQueueFullError, get_task_manager

router = APIRouter()

# 构建 TradingAgentsGraph 的模块锁：TradingAgentsGraph 内部持有可变状态，
# 不可在并发任务间共享同一实例。每个任务创建独立 graph，构建过程加锁串行化。
_ta_build_lock = threading.Lock()


def _build_ta_graph():
    """构建一个全新的 TradingAgentsGraph 实例（每次调用独立，无共享状态）。

    构建过程在 _ta_build_lock 保护下串行化，避免并发构建共享内部模块状态。
    """
    with _ta_build_lock:
        # 确保 sys.path 正确
        ta_dir = str(PROJECT_ROOT / "TradingAgents-main")
        if ta_dir not in sys.path:
            sys.path.insert(0, ta_dir)

        from tradingagents.config import load_config
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        config = load_config({
            "max_debate_rounds": 1,
            "max_risk_discuss_rounds": 1,
            "output_language": "Chinese",
        })
        return TradingAgentsGraph(config=config)


# ─── REST 端点 ───

@router.post("/analyze", response_model=AnalyzeSubmitResponse)
async def analyze_stock(body: AnalyzeRequest):
    """启动 LLM 多智能体深度分析（后台任务）。"""
    code = body.code.strip()
    tm = get_task_manager()
    try:
        task_id = tm.create_task(
            "llm_analysis",
            _run_analysis,
            code, body.name, body.analysis_type, body.trade_date,
        )
    except TaskQueueFullError as e:
        raise HTTPException(status_code=429, detail=str(e)) from e
    return {"message": f"TradingAgents 分析任务已提交: {code}", "task_id": task_id}


def _run_analysis(code: str, name: str, analysis_type: str, trade_date: str | None = None) -> dict:
    """在线程池中运行 TradingAgents 多智能体分析（每任务独立 graph）。"""
    try:
        # 1. 获取因子注入上下文
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        import p1_factor_anchor
        ctx = p1_factor_anchor.inject_to_tradingagents(code)

        # 2. 每任务新建 graph 实例（不共享单例，避免并发状态串扰）
        ta = _build_ta_graph()
        trade_date = trade_date or datetime.now().strftime("%Y-%m-%d")

        final_state, signal = ta.propagate(
            code, trade_date,
            quantitative_context=ctx,
        )

        # 3. 提取关键结果
        result = {
            "code": code,
            "name": name,
            "trade_date": trade_date,
            "signal": signal,
            "analysis_type": analysis_type,
            "state_keys": list(final_state.keys()) if final_state else [],
        }

        # 尝试提取更详细的结果
        if final_state:
            result["verdict"] = str(final_state.get("final_trade_decision", ""))[:500]
            if "investment_debate_state" in final_state:
                debate = final_state["investment_debate_state"]
                if isinstance(debate, dict):
                    result["bull_case"] = str(debate.get("bull", ""))[:200]
                    result["bear_case"] = str(debate.get("bear", ""))[:200]

        return result

    except Exception as e:
        return {
            "code": code,
            "name": name,
            "signal": "ERROR",
            "error": str(e),
        }


@router.get("/result/{task_id}", response_model=AgentResultResponse)
async def get_result(task_id: str):
    """获取分析任务结果。"""
    tm = get_task_manager()
    task = tm.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")

    return {
        "status": task.status,
        "task_id": task_id,
        "result": task.result if task.status == "done" else None,
        "error": task.error,
        "progress_pct": task.progress_pct,
        "message": task.message,
    }

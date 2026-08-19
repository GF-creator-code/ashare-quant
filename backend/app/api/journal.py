"""P6 决策日志 API — 统一服务层集成。

- 列表/记录/统计返回与 :class:`quant.services.models.DecisionRecord` /
  :class:`quant.services.models.JournalStats` 对齐的类型化 dict
- 回看失败时绝不将 ``was_correct`` 标记为 True — 记录保持不变, 错误通过
  HTTPException 透出
- 写入走原子持久化 (temp + os.replace + 跨进程锁)
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from quant.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()

_journal_service = None


def _get_journal_service():
    global _journal_service
    if _journal_service is None:
        from quant.services import JournalService

        _journal_service = JournalService()
    return _journal_service


def _normalize(entry: dict) -> dict:
    """将原始日志条目规范化为 DecisionRecord 类型化 dict。"""
    from quant.services import DecisionRecord

    return DecisionRecord.from_dict(entry).to_dict()


# ─── REST 端点 ───

@router.get("/decisions")
async def list_decisions(
    code: str = Query("", description="按代码筛选"),
    signal: str = Query("", description="按信号筛选 BUY|HOLD|SELL"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """查询决策记录列表 (类型化 dict)。"""
    payload = _get_journal_service().list_decisions(
        code=code, signal=signal, limit=limit, offset=offset
    )
    payload["decisions"] = [_normalize(d) for d in payload["decisions"]]
    return payload


@router.get("/decisions/{decision_id}")
async def get_decision(decision_id: str):
    """获取单条决策详情。"""
    service = _get_journal_service()
    for entry in service.load_decisions():
        if entry.get("id") == decision_id:
            return {"decision": _normalize(entry)}
    raise HTTPException(status_code=404, detail=f"决策 {decision_id} 不存在")


@router.post("/record")
async def record_decision(body: dict):
    """记录一条新的决策 (服务层原子写入)。"""
    try:
        service = _get_journal_service()
        from quant.services import DecisionRecord

        record = DecisionRecord.from_dict(body)
        record.created_at = record.created_at or __import__(
            "datetime"
        ).datetime.now().isoformat(timespec="seconds")
        saved = service.record(record)
    except Exception as exc:
        logger.error("记录决策失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"记录决策失败: {exc}") from exc
    return {"decision": saved.to_dict()}


@router.post("/review/{decision_id}")
async def review_decision(decision_id: str):
    """回看验证已有决策 — 获取当前价格并标记。

    失败时 (无法获取价格 / 决策缺失) 返回错误状态, 决策记录保持不变,
    绝不会在失败路径上把 ``was_correct`` 标记为 True。
    """
    try:
        service = _get_journal_service()
        target = next(
            (d for d in service.load_decisions() if d.get("id") == decision_id), None
        )
        if target is None:
            raise HTTPException(status_code=404, detail=f"决策 {decision_id} 不存在")
        code = str(target.get("code", ""))
        if not code:
            raise HTTPException(status_code=422, detail="决策缺少 code, 无法回看")

        reviewed = service.review(code=code, decision_id=decision_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("回看失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"回看失败: {exc}") from exc

    if reviewed is None:
        # 关键: 不标记 was_correct; 返回明确错误让前端知道结果未定
        raise HTTPException(
            status_code=502,
            detail="无法获取当前价格, 未标记回看结果 (决策记录保持不变)",
        )
    return {"decision": _normalize(reviewed)}


@router.get("/stats")
async def journal_stats():
    """决策日志统计 — 与 JournalStats 对齐的类型化 dict。"""
    try:
        stats = _get_journal_service().stats()
    except Exception as exc:
        logger.error("统计失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"统计失败: {exc}") from exc
    return stats.to_dict()


@router.get("/inject/{code}")
async def inject_prompt(code: str):
    """生成 TradingAgents 结构化注入 prompt (纯文本 prompt)。"""
    try:
        from p6_decision_journal import generate_inject_prompt

        prompt = generate_inject_prompt(code, "")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"生成注入 prompt 失败: {exc}") from exc
    return {"code": code, "prompt": prompt}

"""P1 因子锚定 API — 统一服务层集成。

返回与 :class:`quant.services.models.FactorReport` 对齐的类型化 dict,
不再解析 Markdown 报告文本。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

router = APIRouter()

_factor_service = None


def _get_factor_service():
    global _factor_service
    if _factor_service is None:
        from quant.services import FactorService

        _factor_service = FactorService()
    return _factor_service


# ─── REST 端点 ───

@router.get("/{code}")
async def factor_report(
    code: str,
    no_percentile: bool = Query(False, description="跳过 CSI300 分位数计算以加速"),
):
    """获取单只股票的完整因子报告 (类型化结构, 非 Markdown)。"""
    try:
        service = _get_factor_service()
        report = service.analyze(code, no_percentile=no_percentile)
    except Exception as exc:
        message = str(exc)
        if "数据不足" in message or "无法获取" in message:
            raise HTTPException(status_code=404, detail=message) from exc
        raise HTTPException(status_code=500, detail=f"因子计算失败: {message}") from exc
    return report.to_dict()


@router.get("/{code}/inject")
async def factor_inject(code: str):
    """生成 TradingAgents 因子注入上下文（纯文本 prompt, 非解析用途）。"""
    try:
        from p1_factor_anchor import inject_to_tradingagents

        context = inject_to_tradingagents(code)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"注入上下文生成失败: {exc}") from exc
    return {"code": code, "context": context}

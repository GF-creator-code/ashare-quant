"""P2 风控管理 API — 统一服务层集成。

- ``/status`` / ``/update`` 返回与 :class:`quant.services.models.PortfolioSnapshot`
  对齐的类型化 dict
- ``/suggest-size`` 走服务层 Kelly 仓位建议 (零/负价格直接拒绝)
- 错误通过 HTTPException 透出
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from quant.core.logging import get_logger
from ..models import AddPositionRequest, SellPositionRequest, validate_stock_code

logger = get_logger(__name__)
router = APIRouter()

_portfolio_service = None


def _get_portfolio_service():
    global _portfolio_service
    if _portfolio_service is None:
        from quant.services import PortfolioService

        _portfolio_service = PortfolioService()
    return _portfolio_service


def _portfolio_error(exc: Exception) -> HTTPException:
    message = str(exc)
    if "无法获取价格" in message or "不存在" in message:
        return HTTPException(status_code=404, detail=message)
    return HTTPException(status_code=500, detail=message)


# ─── REST 端点 ───

@router.get("/status")
async def risk_status():
    """查看完整持仓和风控状态 (类型化快照)。"""
    try:
        snapshot = _get_portfolio_service().snapshot()
    except Exception as exc:
        logger.error("获取风控状态失败: %s", exc, exc_info=True)
        raise _portfolio_error(exc) from exc
    return snapshot.to_dict()


@router.post("/position")
async def add_position(body: AddPositionRequest):
    """新增持仓 (RiskManager.add_position, 内部校验正价格/整手)。"""
    try:
        from p2_risk_manager import RiskManager

        rm = RiskManager()
        code = body.code
        name = body.name
        price = body.entry_price
        shares = body.shares
        success = rm.add_position(code=code, entry_price=price, shares=shares, name=name)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"参数无效: {exc}") from exc
    except Exception as exc:
        logger.error("新增持仓失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"新增持仓失败: {exc}") from exc
    if not success:
        raise HTTPException(status_code=409, detail=f"风控拒绝开仓 {code}")
    return {"success": True, "message": f"已添加 {code} {shares}股 @ ¥{price}"}


@router.delete("/position/{code}")
async def remove_position(
    code: str,
    price: float = Query(..., gt=0),
    shares: int = Query(..., gt=0),
):
    """按用户报告的实际成交价格和股数平仓。"""
    try:
        from p2_risk_manager import RiskManager

        code = validate_stock_code(code)
        rm = RiskManager()
        pos = rm.state.positions.get(code)
        if pos is None:
            raise HTTPException(status_code=404, detail=f"持仓不存在 {code}")
        if shares != pos.shares:
            raise HTTPException(
                status_code=409,
                detail=f"平仓股数必须等于当前持仓 {pos.shares} 股",
            )
        result = rm.sell_partial(code=code, sell_price=price, sell_shares=shares)
    except HTTPException:
        raise
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"参数无效: {exc}") from exc
    except Exception as exc:
        logger.error("平仓失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"平仓失败: {exc}") from exc
    if not result:
        raise HTTPException(status_code=409, detail=f"平仓失败 {code}")
    pnl_pct = (
        (price - pos.entry_price) / pos.entry_price
        if pos and pos.entry_price
        else 0
    )
    pnl = (price - pos.entry_price) * pos.shares if pos else 0
    return {"success": True, "pnl": round(pnl, 2), "pnl_pct": round(pnl_pct, 4)}


@router.patch("/position/{code}")
async def update_position(code: str, body: SellPositionRequest):
    """按用户报告的实际成交价格和股数部分卖出。"""
    try:
        from p2_risk_manager import RiskManager

        rm = RiskManager()
        code = validate_stock_code(code)
        price = body.price
        shares = body.shares
        result = rm.sell_partial(code=code, sell_price=price, sell_shares=shares)
    except Exception as exc:
        logger.error("部分卖出失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"部分卖出失败: {exc}") from exc
    if not result:
        raise HTTPException(status_code=409, detail=f"部分卖出被拒绝 {code}")
    return {"success": True, "message": f"部分卖出 {code}"}


@router.post("/close-all")
async def close_all():
    """禁止用未知成交价批量记账；应逐笔提交实际成交。"""
    raise HTTPException(
        status_code=409,
        detail="清仓必须逐只提交实际成交价格和股数",
    )


@router.post("/update")
async def update_prices():
    """更新市价并执行风控检查 (类型化快照)。"""
    try:
        snapshot = _get_portfolio_service().update_prices()
    except Exception as exc:
        logger.error("更新市价失败: %s", exc, exc_info=True)
        raise _portfolio_error(exc) from exc

    alerts = []
    for pos in snapshot.positions:
        pnl_pct = pos.unrealized_pnl_pct
        if pnl_pct <= -0.08:
            alerts.append({"code": pos.code, "level": "critical", "message": "触发硬止损 (-8%)"})
        elif pnl_pct <= -0.05:
            alerts.append({"code": pos.code, "level": "warning", "message": "接近止损线 (-5%)"})

    payload = snapshot.to_dict()
    payload["alerts"] = alerts
    return payload


@router.get("/suggest-size")
async def suggest_size(
    code: str,
    score_pct: float = Query(50, ge=0, le=100),
    price: float = Query(0, ge=0),
    regime: str = Query("auto", pattern="^(auto|bull|bear|sideways)$"),
):
    """Kelly 仓位建议 (服务层, 零/负价格直接拒绝)。"""
    try:
        result = _get_portfolio_service().suggest_size(
            code=code,
            entry_price=price,
            model_score_percentile=score_pct,
            market_regime=regime,
        )
    except Exception as exc:
        logger.error("仓位建议失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"仓位建议失败: {exc}") from exc

    if isinstance(result.get("reasoning"), list):
        result["reasoning"] = "; ".join(result["reasoning"])
    return result


@router.get("/regime")
async def detect_regime(code: str = ""):
    """检测市场状态 (缓存数据, 离线可用)。"""
    try:
        return _get_portfolio_service().detect_regime(code)
    except Exception as exc:
        logger.error("市场状态检测失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"市场状态检测失败: {exc}") from exc


@router.post("/portfolio")
async def set_portfolio(body: dict):
    """设置总资本。"""
    try:
        from p2_risk_manager import RiskManager

        rm = RiskManager()
        total_cash = float(body.get("total_cash", 100000))
        if not rm.set_portfolio(total_cash):
            raise HTTPException(
                status_code=409,
                detail="已有交易或持仓时不能直接重设可用现金",
            )
    except HTTPException:
        raise
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"参数无效: {exc}") from exc
    except Exception as exc:
        logger.error("设置总资本失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"设置总资本失败: {exc}") from exc
    return {"total_cash": total_cash}

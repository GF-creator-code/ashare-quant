"""P5 实时监控 API — 集成 p5_live_monitor 模块。"""

from __future__ import annotations

import sys

from fastapi import APIRouter, HTTPException, Query

from ..config import PROJECT_ROOT
from ..dependencies import load_portfolio_state
from ..models import MonitorAlertsResponse, PriceResponse

router = APIRouter()

# ─── 懒加载 P5 ───

_p5_module = None


def _get_p5():
    global _p5_module
    if _p5_module is not None:
        return _p5_module
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import p5_live_monitor
    _p5_module = p5_live_monitor
    return _p5_module


# ─── REST 端点（同步 def → FastAPI 线程池，避免阻塞事件循环）───

@router.get("/prices", response_model=PriceResponse)
def get_prices(codes: str = Query("", description="逗号分隔的股票代码")):
    """获取实时价格（akshare 网络 IO，在 FastAPI 线程池中执行）。"""
    code_list = [c.strip() for c in codes.split(",") if c.strip()]
    if not code_list:
        return {"prices": {}}
    try:
        p5 = _get_p5()
        prices = p5.fetch_realtime_prices(code_list)
    except Exception:
        raise HTTPException(status_code=502, detail="实时价格获取失败") from None
    return {"prices": prices}


@router.get("/alerts", response_model=MonitorAlertsResponse)
def get_alerts():
    """获取当前风控告警（基于 P2 持仓状态和 P5 实时价格）。"""
    try:
        state = load_portfolio_state()
        positions = state.get("positions", {})
        if not positions:
            return {"alerts": [], "critical": 0, "warning": 0, "ok": 0, "total_mv": 0.0, "total_pnl": 0.0}

        codes = list(positions.keys())
        p5 = _get_p5()
        try:
            prices = p5.fetch_realtime_prices(codes)
        except Exception:
            raise HTTPException(status_code=502, detail="实时价格获取失败") from None

        # 检查 P2 告警
        alerts = p5.check_p2_alerts(positions, prices, state)

        critical = sum(1 for a in alerts if a.get("level") == "critical")
        warning = sum(1 for a in alerts if a.get("level") == "warning")
        ok_count = sum(1 for a in alerts if a.get("level") == "ok")

        total_mv = sum(
            float(p.get("current_price", 0)) * int(p.get("shares", 0))
            for p in positions.values()
        )
        total_pnl = sum(
            (float(p.get("current_price", 0)) - float(p.get("entry_price", 0)))
            * int(p.get("shares", 0))
            for p in positions.values()
        )

        # 百分比一律以小数分数传输（p5 的 pnl_pct 为分数），不做传输前舍入
        return {
            "alerts": [
                {
                    "code": a.get("code", ""),
                    "name": a.get("name", ""),
                    "price": a.get("price", 0),
                    "pnl_pct": a.get("pnl_pct", 0),
                    "level": a.get("level", "ok"),
                    "messages": a.get("messages", [a.get("message", "")]),
                }
                for a in alerts
            ],
            "critical": critical,
            "warning": warning,
            "ok": ok_count,
            "total_mv": total_mv,
            "total_pnl": total_pnl,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="告警查询失败") from None

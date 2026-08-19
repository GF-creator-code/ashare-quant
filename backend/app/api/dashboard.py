"""Dashboard 聚合 API — 汇总持仓、模型、市场状态等首页数据。"""

from __future__ import annotations

import json
import sys
from datetime import datetime

from fastapi import APIRouter

from ..config import (
    MODEL_PATH,
    P3_VALIDATION_PATH,
    PORTFOLIO_STATE_PATH,
    PROJECT_ROOT,
)
from ..models import DashboardSummary

router = APIRouter()


def _load_equity_history(state: dict) -> tuple[list[dict], str]:
    """返回真实组合净值历史；无真实历史时显式返回空列表（不伪造数据）。

    仅信任状态文件中真实持久化的历史字段（equity_history / equity_curve /
    net_value_history），不进行任何随机或插值生成。
    """
    for key in ("equity_history", "equity_curve", "net_value_history"):
        raw = state.get(key)
        if isinstance(raw, list) and raw:
            history = []
            for point in raw:
                if not isinstance(point, dict):
                    continue
                date = str(point.get("date") or point.get("ts") or point.get("time") or "")
                value = point.get("value")
                if value is None:
                    value = point.get("net_value")
                try:
                    history.append({"date": date, "value": float(value)})
                except (TypeError, ValueError):
                    continue
            if history:
                return history, "portfolio"
    return [], "empty"


@router.get("/summary", response_model=DashboardSummary)
def dashboard_summary() -> dict:
    """返回首页仪表盘聚合数据（持仓 + 模型 + 市场状态 + 告警）。"""
    result: dict = {
        "portfolio_total_cash": 0.0,
        "portfolio_net_value": 0.0,
        "portfolio_positions_count": 0,
        "portfolio_drawdown_pct": 0.0,
        "portfolio_circuit_breaker": False,
        "model_ic": None,
        "model_ic_health": "unknown",
        "model_last_trained": "",
        "regime": "unknown",
        "regime_label": "未知",
        "alerts_critical": 0,
        "alerts_warning": 0,
        "alerts_ok": 0,
        "last_update": datetime.now().isoformat(),
        "equity_history": [],
        "equity_source": "empty",
    }

    # ─── 持仓数据（真实状态文件；缺失时显式 0 值，不编造默认资金）───
    if PORTFOLIO_STATE_PATH.exists():
        try:
            state = json.loads(PORTFOLIO_STATE_PATH.read_text(encoding="utf-8"))
            total_cash = float(state.get("total_cash", 0))
            positions = state.get("positions", {})
            total_mv = sum(
                float(p.get("current_price", 0)) * int(p.get("shares", 0))
                for p in positions.values()
            )
            result["portfolio_total_cash"] = total_cash
            result["portfolio_net_value"] = total_cash + total_mv
            result["portfolio_positions_count"] = len(positions)
            # drawdown 为小数分数（p2 约定，如 -0.15），不转百分数、不传输前舍入
            result["portfolio_drawdown_pct"] = float(state.get("drawdown_pct", 0))
            result["portfolio_circuit_breaker"] = bool(state.get("circuit_breaker", False))
            result["equity_history"], result["equity_source"] = _load_equity_history(state)
        except Exception:
            pass

    # ─── 模型数据 ───
    try:
        if P3_VALIDATION_PATH.exists():
            val = json.loads(P3_VALIDATION_PATH.read_text(encoding="utf-8"))
            bootstrap = val.get("bootstrap", {})
            if isinstance(bootstrap, dict):
                result["model_ic"] = bootstrap.get("mean")
                p_pos = bootstrap.get("p_positive", 0)
                if p_pos > 0.7:
                    result["model_ic_health"] = "HEALTHY"
                elif p_pos > 0.5:
                    result["model_ic_health"] = "WEAKENING"
                else:
                    result["model_ic_health"] = "BROKEN"
    except Exception:
        pass

    # ─── 模型训练时间 ───
    try:
        if MODEL_PATH.exists():
            import os
            mtime = os.path.getmtime(str(MODEL_PATH))
            result["model_last_trained"] = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
    except Exception:
        pass

    # ─── 市场状态 ───
    try:
        import sys as _sys
        if str(PROJECT_ROOT) not in _sys.path:
            _sys.path.insert(0, str(PROJECT_ROOT))
        from p2_risk_manager import detect_regime_from_cache
        regime = detect_regime_from_cache("000300")
        labels = {"bull": "牛市", "bear": "熊市", "sideways": "震荡"}
        result["regime"] = regime
        result["regime_label"] = labels.get(regime, "未知")
    except Exception:
        pass

    return result

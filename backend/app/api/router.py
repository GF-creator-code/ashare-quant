"""
API 路由聚合器
==============
将所有模块的子路由挂载到主路由器。
"""

from fastapi import APIRouter

api_router = APIRouter()


# ─── 导入各模块子路由 ───

from .dashboard import router as dashboard_router
from .screener import router as screener_router
from .factors import router as factors_router
from .risk import router as risk_router
from .validation import router as validation_router
from .pipeline import router as pipeline_router
from .monitor import router as monitor_router
from .journal import router as journal_router
from .daily import router as daily_router
from .agents import router as agents_router
from .data import router as data_router
from .tasks_router import router as tasks_router

api_router.include_router(dashboard_router, prefix="/dashboard", tags=["Dashboard"])
api_router.include_router(screener_router, prefix="/screener", tags=["Screener"])
api_router.include_router(factors_router, prefix="/factors", tags=["Factors"])
api_router.include_router(risk_router, prefix="/risk", tags=["Risk"])
api_router.include_router(validation_router, prefix="/validation", tags=["Validation"])
api_router.include_router(pipeline_router, prefix="/pipeline", tags=["Pipeline"])
api_router.include_router(monitor_router, prefix="/monitor", tags=["Monitor"])
api_router.include_router(journal_router, prefix="/journal", tags=["Journal"])
api_router.include_router(daily_router, prefix="/daily", tags=["Daily"])
api_router.include_router(agents_router, prefix="/agents", tags=["Agents"])
api_router.include_router(data_router, prefix="/data", tags=["Data"])
api_router.include_router(tasks_router, prefix="/tasks", tags=["Tasks"])

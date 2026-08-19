"""
后端应用配置 — 向后兼容层
==========================
委托到 quant.core.config.ProjectConfig，保持现有 API 接口不变。

新代码请使用:
    from quant.core.config import get_config
"""

from __future__ import annotations

import os

from quant.core.config import get_config, ProjectConfig, MarketConfig

_cfg = get_config()

# ═══════════════════════════════════════════════════════════════
#  应用设置
# ═══════════════════════════════════════════════════════════════

APP_HOST = _cfg.app_host
APP_PORT = _cfg.app_port
DEBUG = _cfg.debug

# ═══════════════════════════════════════════════════════════════
#  项目路径
# ═══════════════════════════════════════════════════════════════

PROJECT_ROOT = _cfg.project_root
ROOT_VENV = _cfg.root_venv
TRADINGAGENTS_DIR = _cfg.tradingagents_dir
TRADINGAGENTS_VENV = _cfg.tradingagents_venv
DATA_CACHE_DIR = _cfg.data_cache_dir
MODELS_DIR = _cfg.models_dir
P6_JOURNAL_DIR = _cfg.p6_journal_dir

PORTFOLIO_STATE_PATH = _cfg.portfolio_state_path
P3_VALIDATION_PATH = _cfg.p3_validation_path
DECISIONS_PATH = _cfg.decisions_path
TA_ENV_FILE = _cfg.ta_env_file

MODEL_PATH = _cfg.model_path
IMPUTER_PATH = _cfg.imputer_path
ENSEMBLE_PATH = _cfg.ensemble_path

# ═══════════════════════════════════════════════════════════════
#  市场时段 — 委托到 quant.core.calendar
# ═══════════════════════════════════════════════════════════════

from quant.core.calendar import (
    MORNING_OPEN, MORNING_CLOSE,
    AFTERNOON_OPEN, AFTERNOON_CLOSE,
    is_market_hours,
)

MARKET_OPEN_MORNING = MORNING_OPEN
MARKET_CLOSE_MORNING = MORNING_CLOSE
MARKET_OPEN_AFTERNOON = AFTERNOON_OPEN
MARKET_CLOSE_AFTERNOON = AFTERNOON_CLOSE

# 轮询间隔
POLL_INTERVAL_MARKET = _cfg.market.poll_interval_market
POLL_INTERVAL_CLOSED = _cfg.market.poll_interval_closed
HEARTBEAT_INTERVAL = _cfg.market.heartbeat_interval

# 后台任务超时
TASK_TIMEOUT_SCREENING = _cfg.market.task_timeout_screening
TASK_TIMEOUT_TRAINING = _cfg.market.task_timeout_training
TASK_TIMEOUT_LLM_ANALYSIS = _cfg.market.task_timeout_llm_analysis
TASK_TIMEOUT_VALIDATION = _cfg.market.task_timeout_validation
TASK_TIMEOUT_DATA_BUILD = _cfg.market.task_timeout_data_build
TASK_TIMEOUT_DATA_UPDATE = _cfg.market.task_timeout_data_update
TASK_TIMEOUT_DEFAULT = _cfg.market.task_timeout_default
TASK_CLEANUP_AGE = _cfg.market.task_cleanup_age

# 后台任务队列上限：状态为 pending（排队未开始）的任务数达到该值时拒绝新任务
TASK_MAX_PENDING = int(os.getenv("QUANT_TASK_MAX_PENDING", "50"))
# 后台任务超时检测扫描间隔（秒）
TASK_WATCHDOG_INTERVAL = float(os.getenv("QUANT_TASK_WATCHDOG_INTERVAL", "2.0"))
# 关闭时等待运行中任务的最大秒数（有界关闭，防止服务器退出被阻塞）
TASK_SHUTDOWN_TIMEOUT = float(os.getenv("QUANT_TASK_SHUTDOWN_TIMEOUT", "30.0"))
# 任务结果保留上限（字节）；超大结果截断为摘要，仅保留最新一份
TASK_RESULT_MAX_BYTES = int(os.getenv("QUANT_TASK_RESULT_MAX_BYTES", "200000"))

# WebSocket: 允许的来源（Origin 头）；未配置时拒绝跨源连接
WS_ALLOWED_ORIGINS = [o for o in os.getenv("QUANT_WS_ALLOWED_ORIGINS", "").split(",") if o]
if not WS_ALLOWED_ORIGINS:
    WS_ALLOWED_ORIGINS = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ]
# 每个客户端可订阅的频道数上限
WS_MAX_CHANNELS = int(os.getenv("QUANT_WS_MAX_CHANNELS", "10"))
# 每个客户端可订阅的股票代码数上限
WS_MAX_CODES = int(os.getenv("QUANT_WS_MAX_CODES", "30"))
# 共享行情轮询循环对无订阅连接的空转等待（秒）
WS_POLL_IDLE_SLEEP = float(os.getenv("QUANT_WS_POLL_IDLE_SLEEP", "5.0"))

# TradingAgents 配置
TA_DEFAULT_DEBATE_ROUNDS = _cfg.ta_default_debate_rounds
TA_DEFAULT_RISK_ROUNDS = _cfg.ta_default_risk_rounds

# 兼容函数
get_python = _cfg.get_python
ensure_dirs = _cfg.ensure_dirs

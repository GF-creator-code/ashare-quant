"""
项目路径配置 — 向后兼容层
=========================
此文件保留向后兼容性，实际逻辑已迁移至 quant.core.config。
旧脚本无需修改即可继续工作。

新代码请使用:
    from quant.core.config import get_config
"""

from __future__ import annotations

import sys
from pathlib import Path

# 委托到新配置系统
from quant.core.config import get_config, ProjectConfig

_cfg = get_config()

# ═══════════════════════════════════════════════════════════════
#  向后兼容导出
# ═══════════════════════════════════════════════════════════════

PROJECT_ROOT = _cfg.project_root
SCRIPT_DIR = str(PROJECT_ROOT)

TRADINGAGENTS_DIR = _cfg.tradingagents_dir
ROOT_VENV = _cfg.root_venv
TRADINGAGENTS_VENV = _cfg.tradingagents_venv

DATA_CACHE_DIR = _cfg.data_cache_dir
MODELS_DIR = _cfg.models_dir
P4_CACHE_DIR = _cfg.p4_cache_dir
P6_JOURNAL_DIR = _cfg.p6_journal_dir

MODEL_PATH = _cfg.model_path
IMPUTER_PATH = _cfg.imputer_path
ENSEMBLE_PATH = _cfg.ensemble_path
PORTFOLIO_STATE_PATH = _cfg.portfolio_state_path
P3_VALIDATION_PATH = _cfg.p3_validation_path

TA_ENV_FILE = _cfg.ta_env_file
TA_DOTENV_FILE = _cfg.ta_env_file

# Python 解释器
PYTHON = _cfg.get_python()

# 兼容函数
get_python = _cfg.get_python
get_python_version = lambda: sys.version
get_data_dir = lambda: _cfg.data_cache_dir
get_models_dir = lambda: _cfg.models_dir
get_journal_dir = lambda: _cfg.p6_journal_dir
ensure_dirs = _cfg.ensure_dirs

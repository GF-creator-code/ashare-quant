"""
Quant Core Config — 统一配置管理
================================
合并 project_config.py 和 backend/app/config.py，提供单一配置来源。

设计原则:
    1. 路径基于本文件所在位置 (quant/core/) 推导项目根目录
    2. 所有路径/常量由此导出，消除硬编码
    3. 环境变量可覆盖关键配置
    4. 线程安全（immutable pattern）

用法:
    from quant.core.config import get_config
    cfg = get_config()
    print(cfg.project_root)
    print(cfg.data_cache_dir)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Optional

# ═══════════════════════════════════════════════════════════════
#  项目根目录 (基于 quant/core/config.py → 向上三级 → 项目根)
# ═══════════════════════════════════════════════════════════════

_CORE_DIR = Path(__file__).parent.resolve()          # quant/core/
_QUANT_DIR = _CORE_DIR.parent                        # quant/
_PROJECT_ROOT = _QUANT_DIR.parent                    # 项目根目录 (repo root)

# 当前解释器只有具备这些核心运行时依赖时才能作为安全回退。
CORE_DEPENDENCIES = (
    "akshare",
    "dateutil",
    "dotenv",
    "joblib",
    "lightgbm",
    "numpy",
    "pandas",
    "pyarrow",
    "pytz",
    "requests",
    "scipy",
    "sklearn",
)


def _find_venv_python(venv_dir: Path) -> Optional[Path]:
    """查找 Windows 或 POSIX 虚拟环境中的 Python。"""
    candidates = (
        venv_dir / "Scripts" / "python.exe",
        venv_dir / "bin" / "python",
        venv_dir / "bin" / "python3",
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _missing_core_dependencies() -> tuple[str, ...]:
    """返回当前解释器缺失的核心依赖。"""
    missing = []
    for package in CORE_DEPENDENCIES:
        try:
            import_module(package)
        except Exception:
            missing.append(package)
    return tuple(missing)


@dataclass(frozen=True)
class MarketConfig:
    """A股市场时段与轮询配置 (不可变)。"""
    # 交易时段 (北京时间)
    morning_open: tuple = (9, 30)
    morning_close: tuple = (11, 30)
    afternoon_open: tuple = (13, 0)
    afternoon_close: tuple = (15, 0)

    # 轮询间隔 (秒)
    poll_interval_market: int = 10
    poll_interval_closed: int = 60
    heartbeat_interval: int = 30

    # 后台任务超时 (秒)
    task_timeout_screening: int = 1800
    task_timeout_training: int = 600
    task_timeout_llm_analysis: int = 300
    task_timeout_validation: int = 900
    task_timeout_data_build: int = 1800
    task_timeout_data_update: int = 300
    task_timeout_default: int = 600
    task_cleanup_age: int = 3600


@dataclass(frozen=True)
class ProjectConfig:
    """项目全局配置 (不可变，从环境变量初始化)。

    设计为不可变以保证线程安全。需要切换配置时创建新实例。
    """
    # ── 项目根目录 ──
    project_root: Path = field(default=_PROJECT_ROOT)

    # ── 子项目路径 ──
    @property
    def root_venv(self) -> Path:
        return self.project_root / ".venv"

    @property
    def tradingagents_dir(self) -> Path:
        return self.project_root / "TradingAgents-main"

    @property
    def tradingagents_venv(self) -> Path:
        return self.tradingagents_dir / ".venv"

    # ── 数据 / 模型 / 状态目录 ──
    @property
    def data_cache_dir(self) -> Path:
        return self.project_root / "data_cache"

    @property
    def models_dir(self) -> Path:
        # 环境变量可覆盖 (测试隔离 / 自定义产物目录)
        override = os.environ.get("QUANT_MODELS_DIR")
        if override:
            return Path(override)
        return self.project_root / "models"

    @property
    def p4_cache_dir(self) -> Path:
        return self.project_root / "p4_cache"

    @property
    def p6_journal_dir(self) -> Path:
        return self.project_root / "p6_journal"

    # ── 关键文件路径 ──
    @property
    def model_path(self) -> Path:
        return self.project_root / "p0_model.pkl"

    @property
    def imputer_path(self) -> Path:
        return self.project_root / "p0_imputer.pkl"

    @property
    def ensemble_path(self) -> Path:
        return self.models_dir / "ensemble.pkl"

    @property
    def portfolio_state_path(self) -> Path:
        return self.project_root / "p2_portfolio_state.json"

    @property
    def p3_validation_path(self) -> Path:
        return self.project_root / "p3_validation_results.json"

    @property
    def decisions_path(self) -> Path:
        return self.p6_journal_dir / "decisions.json"

    @property
    def ta_env_file(self) -> Path:
        return self.tradingagents_dir / ".env"

    # ── Web UI 配置 ──
    app_host: str = field(default_factory=lambda: os.getenv("QUANT_UI_HOST", "127.0.0.1"))
    app_port: int = field(default_factory=lambda: int(os.getenv("QUANT_UI_PORT", "8000")))
    debug: bool = field(default_factory=lambda: os.getenv("QUANT_UI_DEBUG", "true").lower() == "true")

    # ── LLM 默认配置 ──
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "deepseek"))
    ta_default_debate_rounds: int = 1
    ta_default_risk_rounds: int = 1

    # ── 市场配置 ──
    market: MarketConfig = field(default_factory=MarketConfig)

    # ── 便捷方法 ──
    def ensure_dirs(self) -> None:
        """创建所有必要的目录。"""
        for d in [
            self.data_cache_dir, self.models_dir,
            self.p4_cache_dir, self.p6_journal_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def get_python(self) -> str:
        """按优先级查找可用的 Python 解释器。

        优先级:
            1. 项目根目录的 .venv
            2. TradingAgents-main/.venv
            3. 当前 Python（仅当核心依赖全部可导入）
        """
        for venv_dir in (self.root_venv, self.tradingagents_venv):
            candidate = _find_venv_python(venv_dir)
            if candidate is not None:
                return str(candidate)

        missing = _missing_core_dependencies()
        if sys.executable and not missing:
            return sys.executable

        searched = f"{self.root_venv} and {self.tradingagents_venv}"
        if missing:
            detail = f"current interpreter is missing: {', '.join(missing)}"
        else:
            detail = "sys.executable is unavailable"
        raise RuntimeError(
            "No suitable Python interpreter found. "
            f"No virtual environment Python exists under {searched}; {detail}."
        )


# ═══════════════════════════════════════════════════════════════
#  全局单例 (模块加载时缓存)
# ═══════════════════════════════════════════════════════════════

_config: Optional[ProjectConfig] = None


def get_config() -> ProjectConfig:
    """获取全局配置单例 (缓存，线程安全因 immutable)。"""
    global _config
    if _config is None:
        _config = ProjectConfig()
        os.environ.setdefault("PROJECT_ROOT", str(_config.project_root))
    return _config


def reset_config() -> None:
    """重置配置 (测试用)。"""
    global _config
    _config = None


# ═══════════════════════════════════════════════════════════════
#  向后兼容别名 (让旧脚本渐进迁移)
# ═══════════════════════════════════════════════════════════════

def _get_compat_config():
    """延迟初始化兼容别名。"""
    cfg = get_config()
    return cfg


# 模块级兼容变量 (通过 property-like 模块 __getattr__)
# Python 3.7+ 支持，旧脚本可继续 `from project_config import PROJECT_ROOT`

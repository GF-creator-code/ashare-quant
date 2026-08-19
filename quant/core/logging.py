"""
Quant Core Logging — 统一日志系统
==================================
替代全项目裸 print() + emoji，支持日志级别、格式化、文件轮转。

特性:
    - 基于标准库 logging，无外部依赖
    - 控制台彩色输出 (Rich 可选)
    - 文件日志自动轮转
    - 与 print() 兼容的向后过渡接口

用法:
    from quant.core.logging import get_logger
    logger = get_logger(__name__)
    logger.info("模型训练完成")
    logger.warning("IC 低于阈值")
    logger.error("数据获取失败", exc_info=True)
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

# ═══════════════════════════════════════════════════════════════
#  默认配置
# ═══════════════════════════════════════════════════════════════

DEFAULT_LOG_LEVEL = os.getenv("QUANT_LOG_LEVEL", "INFO").upper()
DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_DIR = "logs"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_BACKUP_COUNT = 5

# ═══════════════════════════════════════════════════════════════
#  彩色控制台格式化 (无外部依赖)
# ═══════════════════════════════════════════════════════════════

# ANSI 颜色代码
_COLORS = {
    "DEBUG": "\033[36m",      # Cyan
    "INFO": "\033[32m",       # Green
    "WARNING": "\033[33m",    # Yellow
    "ERROR": "\033[31m",      # Red
    "CRITICAL": "\033[35m",   # Magenta
    "RESET": "\033[0m",
}


class ColorFormatter(logging.Formatter):
    """控制台彩色日志格式化器。"""

    def format(self, record: logging.LogRecord) -> str:
        # 保存原始 levelname
        original_levelname = record.levelname
        color = _COLORS.get(record.levelname, "")
        if color and sys.stdout.isatty():
            record.levelname = f"{color}{record.levelname}{_COLORS['RESET']}"

        result = super().format(record)
        record.levelname = original_levelname
        return result


class PlainFormatter(logging.Formatter):
    """纯文本格式化器 (用于文件输出)。"""
    pass


# ═══════════════════════════════════════════════════════════════
#  日志系统初始化
# ═══════════════════════════════════════════════════════════════

_root_logger: Optional[logging.Logger] = None
_log_dir: Optional[Path] = None


def setup_logging(
    level: str = DEFAULT_LOG_LEVEL,
    log_dir: Optional[str | Path] = None,
    console: bool = True,
    file_output: bool = True,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
) -> None:
    """初始化全局日志系统。

    Args:
        level: 日志级别 (DEBUG/INFO/WARNING/ERROR/CRITICAL)
        log_dir: 日志文件目录，None 则使用项目根/logs/
        console: 是否输出到控制台
        file_output: 是否输出到文件
        max_bytes: 单个日志文件最大字节 (RollingFileHandler)
        backup_count: 保留的历史日志文件数
    """
    global _root_logger, _log_dir

    if log_dir is not None:
        _log_dir = Path(log_dir)
    else:
        # 从 quant/core/ 推导项目根
        core_dir = Path(__file__).parent.resolve()
        project_root = core_dir.parent.parent
        _log_dir = project_root / DEFAULT_LOG_DIR

    root = logging.getLogger("quant")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False

    # removeHandler() does not release file descriptors held by handlers.
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        console_formatter = ColorFormatter(DEFAULT_LOG_FORMAT, DEFAULT_DATE_FORMAT)
        console_handler.setFormatter(console_formatter)
        root.addHandler(console_handler)

    if file_output:
        _log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d")
        log_file = _log_dir / f"quant_{timestamp}.log"
        file_handler = RotatingFileHandler(
            str(log_file),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)  # 文件记录所有级别
        file_formatter = PlainFormatter(DEFAULT_LOG_FORMAT, DEFAULT_DATE_FORMAT)
        file_handler.setFormatter(file_formatter)
        root.addHandler(file_handler)

    _root_logger = root
    root.info(f"日志系统初始化完成 (level={level}, dir={_log_dir})")


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的 logger。

    自动继承 quant logger 的配置。日志系统需由应用入口显式初始化，
    因此导入模块或获取 logger 不会创建目录、文件或 handler。

    Args:
        name: logger 名称，通常用 __name__。

    Returns:
        logging.Logger 实例。

    Example:
        logger = get_logger(__name__)
        logger.info("因子计算开始")
    """
    if name == "quant" or name.startswith("quant."):
        return logging.getLogger(name)
    return logging.getLogger(f"quant.{name}")


# ═══════════════════════════════════════════════════════════════
#  向后兼容: print() 替代包装
# ═══════════════════════════════════════════════════════════════

def info(msg: str, *args, **kwargs) -> None:
    """全局快捷 info 日志。"""
    logger = get_logger("global")
    logger.info(msg, *args, **kwargs)


def warning(msg: str, *args, **kwargs) -> None:
    """全局快捷 warning 日志。"""
    logger = get_logger("global")
    logger.warning(msg, *args, **kwargs)


def error(msg: str, *args, **kwargs) -> None:
    """全局快捷 error 日志。"""
    logger = get_logger("global")
    logger.error(msg, *args, **kwargs)

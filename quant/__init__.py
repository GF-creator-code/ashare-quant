"""
Quant v4.0 — A-Share Quantitative Trading System
=================================================
结构化量化交易框架，涵盖因子计算、模型训练、风控管理、Web UI。

包结构:
    quant/core/       — 基础设施 (配置、日志、交易日历、数据接口)
    quant/factors/    — 因子体系 (因子定义、计算、验证、元数据)
    quant/models/     — 模型层 (训练、推理、集成、实验追踪)
    quant/risk/       — 风控层 (仓位管理、Kelly、熔断、止损)
    quant/web/        — Web API (FastAPI 后端)
    quant/cli/        — 命令行界面 (统一入口、终端显示)
"""

__version__ = "4.0.0"

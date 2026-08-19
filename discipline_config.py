# -*- coding: utf-8 -*-
"""策略/纪律参数配置 — 可选文件覆盖内置默认。

读取项目根目录 ``discipline.json`` (个人定制, 已 gitignore);
缺失时使用内置 DEFAULTS (与 discipline.example.json 相同)。
键的含义见 discipline.example.json。
"""
import json
import os
from copy import deepcopy

DEFAULTS = {
    "common": {
        "lot_size": 100,              # A股整手股数
        "lot_size_688": 200,          # 科创板最低整手股数
        "hard_stop_pct": 0.08,        # 硬止损幅度 (8%)
        "position_pct": [0.10, 0.15], # 单笔仓位区间 (占总资金)
    },
    "daily": {
        "z_min": 0.2,          # 综合 z-score 下限
        "rsi_z_max": 2.0,      # RSI z-score 上限 (不追超买)
        "mom20_z_min": -2.0,   # 20日动量 z-score 下限
        "dist_min": 3.0,       # 距20日前高最小距离 (%)
        "volr10_z_min": -2.0,  # 10日量比 z-score 下限
        "buy_lo": -0.03,       # 买入区间下限 (相对现价)
        "buy_hi": -0.01,       # 买入区间上限
        "target_pct": 0.12,    # 目标涨幅
    },
    "intraday": {
        "z_min": 0.15,
        "rsi_z_max": 2.0,
        "mom20_z_min": -2.0,
        "dist_min": 2.0,
        "volr10_z_min": -2.0,
        "chg_max": 5.0,        # 当日涨幅上限 (不追高)
        "buy_pct": -0.015,     # 建议买入价 (相对现价)
        "target_pct": 0.10,
    },
}

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "discipline.json")


def load_discipline() -> dict:
    """合并 discipline.json 覆盖项到 DEFAULTS (深拷贝, 不污染默认)。"""
    cfg = deepcopy(DEFAULTS)
    if os.path.exists(_PATH):
        with open(_PATH, encoding="utf-8") as f:
            user = json.load(f)
        for section, values in user.items():
            if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
    return cfg

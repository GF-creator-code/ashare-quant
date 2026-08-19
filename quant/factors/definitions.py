"""
Quant Factors Definitions — 因子定义、分类、元数据
================================================
统一的因子注册中心。所有因子在此定义，保证单一数据源。

v4.0 改进:
    - 因子分类 (FACTOR_CATEGORIES): 动量/波动/估值/质量/情绪/宏观/流动/行业
    - 完整元数据: 全部 80+ 因子有 FACTOR_META
    - 清理死因子: ps_ttm, div_yield, ln_cap, cap_flow_medium_net
    - 去冗余: kdj_k/kdj_d → kdj_k, doji → body_ratio, mom_1d/mom_3d 移除
    - 新增 20+ 因子 (情绪/宏观/质量/行业/微观结构)

用法:
    from quant.factors.definitions import (
        FEATURE_COLUMNS, FACTOR_META, FACTOR_CATEGORIES,
        N_TECH, N_FUNDAMENTAL, N_SENTIMENT, N_MACRO,
    )
"""

from __future__ import annotations

import numpy as np

# ═══════════════════════════════════════════════════════════════
#  V1: 技术因子 — 动量/波动/均线/震荡/量价 (20 个)
# ═══════════════════════════════════════════════════════════════

FEATURES_V1 = [
    # ── 动量 (4) ── 移除 mom_1d, mom_3d (噪声+冗余)
    "mom_5d", "mom_10d", "mom_20d", "mom_60d",
    # ── 波动率 (3) ──
    "vol_5d", "vol_10d", "vol_20d",
    # ── 均线偏离 (4) ──
    "dma_5d", "dma_10d", "dma_20d", "dma_60d",
    # ── 震荡指标 (2) ──
    "rsi_14", "atr_n",
    # ── 成交量 (3) ──
    "volr_5d", "volr_10d", "volr_20d",
    # ── 趋势/回撤 (2) ──
    "trend_10d", "mdd_20d",
    # ── 价格极值 (2) ── 移除 ln_price (价格偏差)
    "max_ret_5d", "min_ret_5d",
]
N_V1 = len(FEATURES_V1)  # 20

# ═══════════════════════════════════════════════════════════════
#  V2: 技术因子增强 — 价格形态/量价/波动/趋势/流动 (17 个)
# ═══════════════════════════════════════════════════════════════

FEATURES_V2 = [
    # ── 价格形态 (3) ── 移除 doji (body_ratio 已包含信息)
    "upper_shadow", "lower_shadow", "body_ratio",
    # ── 量价关系 (4) ──
    "vwap_dev", "mfi_14", "force_idx", "obv_ratio",
    # ── 波动率高级 (3) ──
    "bb_width", "bb_pct_b", "hist_vol_20",
    # ── 趋势高级 (3) ── 合并 kdj_k/kdj_d → 仅 kdj_k
    "adx_14", "macd_hist", "kdj_k",
    # ── 流动性 (3) ──
    "illiq_20d", "turn_std_20", "vol_skew",
    # ── 换手率增强 (1) ──
    "turnover",
]
N_V2 = len(FEATURES_V2)  # 17

# ═══════════════════════════════════════════════════════════════
#  V3: 基本面因子 (7 个) — 移除 ps_ttm/div_yield/ln_cap (死因子)
# ═══════════════════════════════════════════════════════════════

FEATURES_V3 = [
    "pe_ttm", "pb", "roe", "debt_ratio",
    # ── 新增质量因子 (3) ──
    "gross_margin",      # 毛利率
    "asset_turnover",    # 资产周转率
    "accrual_ratio",     # 应计利润比率 (盈利质量)
]
N_FUNDAMENTAL = len(FEATURES_V3)  # 7

# ═══════════════════════════════════════════════════════════════
#  V4: 资金流向因子 (6 个) — 移除 cap_flow_medium_net / cap_flow_5d_main
# ═══════════════════════════════════════════════════════════════

FEATURES_V4 = [
    "cap_flow_main_net",    # 主力净流入额
    "cap_flow_main_ratio",  # 主力净流入占比
    "cap_flow_huge_net",    # 超大单净流入额
    "cap_flow_big_net",     # 大单净流入额
    "cap_flow_small_net",   # 小单净流入额
    "cap_flow_main_5d_avg", # 5日主力净流入均值 (重命名自 cap_flow_5d_main)
]
N_CAPITAL_FLOW = len(FEATURES_V4)  # 6

# ═══════════════════════════════════════════════════════════════
#  V5: 情绪因子 (6 个) — 新增
# ═══════════════════════════════════════════════════════════════

FEATURES_V5 = [
    "margin_balance_change",    # 融资余额变化率
    "short_balance_change",     # 融券余额变化率
    "northbound_flow_ratio",    # 北向资金净流入占比
    "northbound_hold_pct",      # 北向资金持股占比
    "institutional_hold_chg",   # 机构持仓变化
    "turnover_divergence",      # 换手率与价格背离度
]
N_SENTIMENT = len(FEATURES_V5)  # 6

# ═══════════════════════════════════════════════════════════════
#  V6: 宏观/行业因子 (8 个) — 新增
# ═══════════════════════════════════════════════════════════════

FEATURES_V6 = [
    "sector_relative_strength",  # 行业相对强度
    "sector_momentum",            # 行业动量
    "sector_rotation_score",      # 行业轮动得分
    "beta_to_csi300",             # 沪深300 Beta
    "rate_sensitivity",           # 利率敏感性
    "pmi_exposure",               # PMI暴露度
    "credit_spread_beta",         # 信用利差Beta
    "inflation_beta",             # 通胀Beta
]
N_MACRO_INDUSTRY = len(FEATURES_V6)  # 8

# ═══════════════════════════════════════════════════════════════
#  V7: 微观结构因子 (4 个) — 新增
# ═══════════════════════════════════════════════════════════════

FEATURES_V7 = [
    "amihud_illiq",         # Amihud 非流动性测度
    "spread_pct",           # 买卖价差百分比
    "order_flow_imbalance", # 订单流不平衡
    "realized_spread",      # 已实现价差
]
N_MICROSTRUCTURE = len(FEATURES_V7)  # 4

# ═══════════════════════════════════════════════════════════════
#  Schema contracts
# ═══════════════════════════════════════════════════════════════

# FactorComputer currently computes these 37 OHLCV-derived columns.  This is
# the production model schema and its order is part of the public contract.
ACTIVE_TECHNICAL = FEATURES_V1 + FEATURES_V2
FEATURE_COLUMNS = ACTIVE_TECHNICAL.copy()

# The former common_features schema is retained explicitly for loading and
# migrating old 42-column model artifacts.  It is not an active output schema.
LEGACY_42_FEATURES = [
    "mom_1d", "mom_3d", "mom_5d", "mom_10d", "mom_20d", "mom_60d",
    "vol_5d", "vol_10d", "vol_20d",
    "dma_5d", "dma_10d", "dma_20d", "dma_60d",
    "rsi_14", "atr_n",
    "volr_5d", "volr_10d", "volr_20d",
    "trend_10d", "mdd_20d", "turnover", "ln_price",
    "max_ret_5d", "min_ret_5d",
    "upper_shadow", "lower_shadow", "body_ratio", "doji",
    "vwap_dev", "mfi_14", "force_idx", "obv_ratio",
    "bb_width", "bb_pct_b", "hist_vol_20",
    "adx_14", "macd_hist", "kdj_k", "kdj_d",
    "illiq_20d", "turn_std_20", "vol_skew",
]

# V3-V7 are registry proposals only: there is no production computation path
# for them yet, so they must never leak into FEATURE_COLUMNS/model matrices.
EXPERIMENTAL_FEATURES = (
    FEATURES_V3 + FEATURES_V4 + FEATURES_V5 + FEATURES_V6 + FEATURES_V7
)
UNAVAILABLE_FEATURES = EXPERIMENTAL_FEATURES.copy()

# Active schema counts.
N_TECH = len(ACTIVE_TECHNICAL)
N_TOTAL = len(FEATURE_COLUMNS)

# Registry ranges.  V3-V7 identify the experimental catalog, not slices of
# FEATURE_COLUMNS; retained for callers that inspect registry group boundaries.
V1_RANGE = (0, N_V1)
V2_RANGE = (V1_RANGE[1], V1_RANGE[1] + N_V2)
V3_RANGE = (V2_RANGE[1], V2_RANGE[1] + N_FUNDAMENTAL)
V4_RANGE = (V3_RANGE[1], V3_RANGE[1] + N_CAPITAL_FLOW)
V5_RANGE = (V4_RANGE[1], V4_RANGE[1] + N_SENTIMENT)
V6_RANGE = (V5_RANGE[1], V5_RANGE[1] + N_MACRO_INDUSTRY)
V7_RANGE = (V6_RANGE[1], V6_RANGE[1] + N_MICROSTRUCTURE)

# ═══════════════════════════════════════════════════════════════
#  因子分类 (FACTOR_CATEGORIES)
# ═══════════════════════════════════════════════════════════════

FACTOR_CATEGORIES = {
    # ── 技术类 ──
    "momentum": {
        "label": "动量",
        "factors": ["mom_5d", "mom_10d", "mom_20d", "mom_60d",
                     "max_ret_5d", "min_ret_5d"],
    },
    "volatility": {
        "label": "波动率",
        "factors": ["vol_5d", "vol_10d", "vol_20d", "hist_vol_20",
                     "bb_width", "bb_pct_b", "atr_n"],
    },
    "ma_deviation": {
        "label": "均线偏离",
        "factors": ["dma_5d", "dma_10d", "dma_20d", "dma_60d"],
    },
    "oscillator": {
        "label": "震荡指标",
        "factors": ["rsi_14", "kdj_k", "macd_hist", "mfi_14", "adx_14"],
    },
    "volume": {
        "label": "成交量",
        "factors": ["volr_5d", "volr_10d", "volr_20d", "turnover",
                     "turn_std_20", "vol_skew"],
    },
    "trend": {
        "label": "趋势",
        "factors": ["trend_10d", "mdd_20d"],
    },
    "price_pattern": {
        "label": "价格形态",
        "factors": ["upper_shadow", "lower_shadow", "body_ratio"],
    },
    "volume_price": {
        "label": "量价关系",
        "factors": ["vwap_dev", "force_idx", "obv_ratio"],
    },
    "liquidity": {
        "label": "流动性",
        "factors": ["illiq_20d", "amihud_illiq", "spread_pct",
                     "order_flow_imbalance", "realized_spread"],
    },

    # ── 基本面类 ──
    "valuation": {
        "label": "估值",
        "factors": ["pe_ttm", "pb"],
    },
    "quality": {
        "label": "质量",
        "factors": ["roe", "debt_ratio", "gross_margin",
                     "asset_turnover", "accrual_ratio"],
    },

    # ── 资金/情绪类 ──
    "capital_flow": {
        "label": "资金流向",
        "factors": ["cap_flow_main_net", "cap_flow_main_ratio",
                     "cap_flow_huge_net", "cap_flow_big_net",
                     "cap_flow_small_net", "cap_flow_main_5d_avg"],
    },
    "sentiment": {
        "label": "市场情绪",
        "factors": ["margin_balance_change", "short_balance_change",
                     "northbound_flow_ratio", "northbound_hold_pct",
                     "institutional_hold_chg", "turnover_divergence"],
    },

    # ── 宏观/行业类 ──
    "sector": {
        "label": "行业因子",
        "factors": ["sector_relative_strength", "sector_momentum",
                     "sector_rotation_score"],
    },
    "macro": {
        "label": "宏观敏感性",
        "factors": ["beta_to_csi300", "rate_sensitivity",
                     "pmi_exposure", "credit_spread_beta", "inflation_beta"],
    },
}

# ═══════════════════════════════════════════════════════════════
#  因子元数据 (FACTOR_META)
#  format: {factor_name: (display_name, description, direction_type, [(lo, lo_label), (hi, hi_label)])}
#  direction_type: "directional"|"centered"|"intensity"|"rsi"|"negative_only"
# ═══════════════════════════════════════════════════════════════

FACTOR_META = {
    # ── V1: 动量 ──
    "mom_5d":   ("5日动量",    "一周涨跌幅", "directional",
                 [(-0.05, "显著下跌"), (0.05, "显著上涨")]),
    "mom_10d":  ("10日动量",   "两周涨跌幅", "directional",
                 [(-0.08, "明显下跌"), (0.08, "明显上涨")]),
    "mom_20d":  ("20日动量",   "月度涨跌幅", "directional",
                 [(-0.10, "月度深跌"), (0.10, "月度大涨")]),
    "mom_60d":  ("60日动量",   "季度涨跌幅", "directional",
                 [(-0.20, "季度深跌"), (0.20, "季度大涨")]),
    "max_ret_5d": ("5日最大涨幅", "近5日最大单日涨幅", "intensity",
                   [(0.02, "温和"), (0.08, "异动")]),
    "min_ret_5d": ("5日最大跌幅", "近5日最大单日跌幅", "negative_only",
                   [(-0.08, "异动下跌"), (-0.03, "小幅回撤")]),

    # ── V1: 波动率 ──
    "vol_5d":   ("5日波动",    "一周波动率", "intensity",
                 [(0.01, "极低波"), (0.04, "高波")]),
    "vol_10d":  ("10日波动",   "两周波动幅度", "intensity",
                 [(0.015, "低波"), (0.035, "高波")]),
    "vol_20d":  ("20日波动",   "月度波动率", "intensity",
                 [(0.02, "低波"), (0.04, "高波")]),
    "atr_n":    ("归一化ATR",  "日内波动/现价", "intensity",
                 [(0.02, "低波"), (0.05, "高波")]),

    # ── V1: 均线偏离 ──
    "dma_5d":   ("距5日均线",  "现价与周线偏离", "centered",
                 [(-0.03, "短期跌破"), (0.03, "短期突破")]),
    "dma_10d":  ("距10日均线", "现价与双周线偏离", "centered",
                 [(-0.05, "跌破双周线"), (0.05, "突破双周线")]),
    "dma_20d":  ("距20日均线", "现价与月线偏离", "centered",
                 [(-0.05, "短期超跌"), (0.05, "短期超涨")]),
    "dma_60d":  ("距60日均线", "现价与季线偏离", "centered",
                 [(-0.10, "中期超跌"), (0.10, "中期超涨")]),

    # ── V1: 震荡指标 ──
    "rsi_14":   ("RSI(14)",    "相对强弱指标", "rsi",
                 [(30, "超卖"), (70, "超买")]),

    # ── V1: 成交量 ──
    "volr_5d":  ("5日量比",    "近5日均量/前5日", "intensity",
                 [(0.5, "缩量"), (1.5, "放量")]),
    "volr_10d": ("10日量比",   "近10日均量/前10日", "intensity",
                 [(0.5, "缩量"), (1.5, "放量")]),
    "volr_20d": ("20日量比",   "近20日均量/前20日", "intensity",
                 [(0.5, "缩量"), (1.5, "放量")]),
    "turnover": ("换手率(60日)","当日量/60日均量", "intensity",
                 [(0.5, "低关注"), (1.5, "高关注")]),

    # ── V1: 趋势 ──
    "trend_10d": ("10日趋势",  "线性回归斜率", "directional",
                  [(-0.005, "下行趋势"), (0.005, "上行趋势")]),
    "mdd_20d":   ("20日回撤",  "近20日最大跌幅", "negative_only",
                  [(-0.20, "深跌风险"), (-0.10, "小幅回撤")]),

    # ── V2: 价格形态 ──
    "upper_shadow": ("上影线比",  "上影线/波幅", "intensity",
                     [(0.3, "短上影"), (0.7, "长上影-压力")]),
    "lower_shadow": ("下影线比",  "下影线/波幅", "intensity",
                     [(0.3, "短下影"), (0.7, "长下影-支撑")]),
    "body_ratio":   ("实体比率",  "实体/波幅均值", "intensity",
                     [(0.3, "小实体"), (0.7, "大实体")]),

    # ── V2: 量价关系 ──
    "vwap_dev":  ("VWAP偏离",   "现价相对VWAP", "centered",
                  [(-0.02, "低于均价"), (0.02, "高于均价")]),
    "mfi_14":    ("MFI(14)",    "资金流向指标", "rsi",
                  [(20, "资金流出"), (80, "资金流入")]),
    "force_idx": ("力量指数",   "价格×成交量方向", "directional",
                  [(-0.3, "空方主导"), (0.3, "多方主导")]),
    "obv_ratio": ("OBV比率",    "能量潮10日变化", "directional",
                  [(-1.5, "资金流出"), (1.5, "资金流入")]),

    # ── V2: 波动率高级 ──
    "bb_width":   ("布林带宽",  "2σ/MA20", "intensity",
                   [(0.02, "窄幅整理"), (0.08, "宽幅震荡")]),
    "bb_pct_b":   ("布林%B",    "现价在布林带位置", "centered",
                   [(-0.1, "下轨附近"), (1.1, "上轨附近")]),
    "hist_vol_20":("历史波动",  "20日年化波动", "intensity",
                  [(0.2, "低波动"), (0.5, "高波动")]),

    # ── V2: 趋势高级 ──
    "adx_14":    ("ADX(14)",    "趋势强度", "intensity",
                  [(15, "无趋势"), (30, "强趋势")]),
    "macd_hist": ("MACD柱",     "MACD信号差/现价", "directional",
                  [(-0.002, "空头信号"), (0.002, "多头信号")]),
    "kdj_k":     ("KDJ-K",      "快速随机指标", "rsi",
                  [(20, "超卖区"), (80, "超买区")]),

    # ── V2: 流动性 ──
    "illiq_20d":   ("Amihud非流动", "20日非流动性", "intensity",
                    [(1e-9, "高流动"), (1e-7, "低流动")]),
    "turn_std_20": ("换手率波动", "20日换手率标准差", "intensity",
                    [(0.005, "稳定"), (0.03, "异动")]),
    "vol_skew":    ("成交量偏度", "成交量分布偏度", "centered",
                    [(-1.0, "左偏"), (1.0, "右偏")]),

    # ── V3: 基本面 ──
    "pe_ttm":    ("市盈率TTM",  "估值水平", "centered",
                  [(15, "低估"), (50, "高估")]),
    "pb":        ("市净率",     "资产定价", "centered",
                  [(1.0, "破净"), (5.0, "高PB")]),
    "roe":       ("ROE",        "盈利能力", "directional",
                  [(0.05, "低ROE"), (0.15, "高ROE")]),
    "debt_ratio":("资产负债率", "杠杆水平", "negative_only",
                  [(0.60, "高杠杆"), (0.40, "适中")]),
    "gross_margin":  ("毛利率",   "盈利质量", "directional",
                      [(0.15, "低毛利"), (0.50, "高毛利")]),
    "asset_turnover":("资产周转率","运营效率", "directional",
                      [(0.3, "低效"), (1.0, "高效")]),
    "accrual_ratio": ("应计比率",  "盈利质量-应计", "negative_only",
                      [(-0.15, "激进会计"), (-0.05, "保守")]),

    # ── V4: 资金流向 ──
    "cap_flow_main_net":   ("主力净流入",  "主力资金净流向", "directional",
                            [(-1e7, "主力流出"), (1e7, "主力流入")]),
    "cap_flow_main_ratio": ("主力净占比",  "主力净额/成交额", "directional",
                            [(-0.05, "主力偏空"), (0.05, "主力偏多")]),
    "cap_flow_huge_net":   ("超大单净额",  "超大单资金流向", "directional",
                            [(-5e6, "超大单流出"), (5e6, "超大单流入")]),
    "cap_flow_big_net":    ("大单净额",    "大单资金流向", "directional",
                            [(-5e6, "大单流出"), (5e6, "大单流入")]),
    "cap_flow_small_net":  ("小单净额",    "散户资金流向", "directional",
                            [(-3e6, "散户流出"), (3e6, "散户流入")]),
    "cap_flow_main_5d_avg":("5日主力均值", "主力持续性", "directional",
                            [(-5e6, "持续流出"), (5e6, "持续流入")]),

    # ── V5: 情绪 ──
    "margin_balance_change": ("融资变化率", "融资余额日变化%", "directional",
                              [(-0.03, "去杠杆"), (0.03, "加杠杆")]),
    "short_balance_change":  ("融券变化率", "融券余额日变化%", "directional",
                              [(-0.05, "空头减仓"), (0.05, "空头加仓")]),
    "northbound_flow_ratio": ("北向占比",   "北向净买/成交额", "directional",
                              [(-0.03, "外资流出"), (0.03, "外资流入")]),
    "northbound_hold_pct":   ("北向持股比", "北向持股/流通股", "intensity",
                              [(0.01, "低配"), (0.05, "重仓")]),
    "institutional_hold_chg":("机构持仓变化","机构持股比例变化", "directional",
                              [(-0.02, "减仓"), (0.02, "增仓")]),
    "turnover_divergence":   ("量价背离",   "换手vs价格相关性", "negative_only",
                              [(-0.7, "量价背离"), (-0.3, "弱背离")]),

    # ── V6: 行业/宏观 ──
    "sector_relative_strength": ("行业相对强度", "板块/大盘收益比", "directional",
                                 [(-0.05, "弱于大盘"), (0.05, "强于大盘")]),
    "sector_momentum":          ("行业动量",     "行业指数20日收益", "directional",
                                 [(-0.05, "板块走弱"), (0.05, "板块走强")]),
    "sector_rotation_score":    ("行业轮动分",   "行业轮动模型得分", "centered",
                                 [(-0.5, "弱势板块"), (0.5, "强势板块")]),
    "beta_to_csi300":           ("沪深300Beta",  "对沪深300敏感度", "intensity",
                                 [(0.5, "低Beta"), (1.5, "高Beta")]),
    "rate_sensitivity":         ("利率敏感",     "对国债收益率敏感度", "negative_only",
                                 [(-1.5, "高敏感"), (-0.5, "低敏感")]),
    "pmi_exposure":             ("PMI暴露",      "对PMI变化敏感度", "directional",
                                 [(-0.5, "逆周期"), (0.5, "顺周期")]),
    "credit_spread_beta":       ("信用利差Beta", "对信用利差敏感度", "negative_only",
                                 [(-1.5, "高敏感"), (-0.5, "低敏感")]),
    "inflation_beta":           ("通胀Beta",     "对CPI变化敏感度", "centered",
                                 [(-1.0, "通缩利好"), (1.0, "通胀利好")]),

    # ── V7: 微观结构 ──
    "amihud_illiq":         ("Amihud非流动",  "|return|/volume均值", "intensity",
                             [(1e-9, "高流动"), (1e-7, "低流动")]),
    "spread_pct":           ("买卖价差%",     "相对价差/中间价", "intensity",
                             [(0.001, "窄价差"), (0.01, "宽价差")]),
    "order_flow_imbalance": ("订单流不平衡",  "买卖订单量之差占比", "directional",
                             [(-0.2, "卖压"), (0.2, "买压")]),
    "realized_spread":      ("已实现价差",    "有效价差-已实现价差", "negative_only",
                             [(-0.005, "逆向选择高"), (-0.001, "正常")]),
}

# ═══════════════════════════════════════════════════════════════
#  显示用因子列表 (自动从 FACTOR_META 生成)
# ═══════════════════════════════════════════════════════════════

DISPLAY_KEYS = list(FACTOR_META.keys())


def get_factors_by_category(category: str) -> list[str]:
    """获取指定分类下的所有因子名。

    Args:
        category: 分类名 (如 'momentum', 'valuation', 'sentiment')

    Returns:
        因子名列表
    """
    cat = FACTOR_CATEGORIES.get(category, {})
    return cat.get("factors", [])


def get_category_label(category: str) -> str:
    """获取分类的中文标签。"""
    cat = FACTOR_CATEGORIES.get(category, {})
    return cat.get("label", category)


def get_factor_meta(factor_name: str) -> tuple | None:
    """获取因子的元数据。

    Returns:
        (display_name, description, direction_type, thresholds) or None
    """
    return FACTOR_META.get(factor_name)

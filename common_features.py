"""
共享特征模块 — P0/P1/P3 共用
=============================
统一特征定义、因子元数据、解读逻辑、信号强度计算。
"""

import os, sys, numpy as np, pandas as pd, time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ═══════════════════════════════════════════════════════════════
#  24 个统一特征（列顺序 = 模型训练顺序，不可改动）
# ═══════════════════════════════════════════════════════════════

# Phase 1 (original 24) — 必须保持顺序不变，模型向后兼容
_FEATURES_V1 = [
    "mom_1d", "mom_3d", "mom_5d", "mom_10d", "mom_20d", "mom_60d",
    "vol_5d", "vol_10d", "vol_20d",
    "dma_5d", "dma_10d", "dma_20d", "dma_60d",
    "rsi_14", "atr_n",
    "volr_5d", "volr_10d", "volr_20d",
    "trend_10d", "mdd_20d", "turnover", "ln_price",
    "max_ret_5d", "min_ret_5d",
]

# Phase 2 (new factors v3) — 追加在 v1 之后
_FEATURES_V2 = [
    # 价格形态 (4)
    "upper_shadow", "lower_shadow", "body_ratio", "doji",
    # 量价关系 (4)
    "vwap_dev", "mfi_14", "force_idx", "obv_ratio",
    # 波动率 (3)
    "bb_width", "bb_pct_b", "hist_vol_20",
    # 趋势 (4)
    "adx_14", "macd_hist", "kdj_k", "kdj_d",
    # 流动性 (3)
    "illiq_20d", "turn_std_20", "vol_skew",
]

# Phase 3 (fundamental factors) — fetched separately from akshare
_FEATURES_V3 = [
    "pe_ttm", "pb", "ps_ttm", "roe", "debt_ratio",
    "div_yield", "ln_cap",
]

# Phase 3.5 (capital flow factors) — fetched separately from akshare
_FEATURES_V4 = [
    "cap_flow_main_net",    # 主力净流入额
    "cap_flow_main_ratio",  # 主力净流入占比
    "cap_flow_huge_net",    # 超大单净流入额
    "cap_flow_big_net",     # 大单净流入额
    "cap_flow_medium_net",  # 中单净流入额
    "cap_flow_small_net",   # 小单净流入额
    "cap_flow_5d_main",     # 5日主力净流入均值
]

FEATURE_COLUMNS = _FEATURES_V1 + _FEATURES_V2 + _FEATURES_V3 + _FEATURES_V4
N_V1 = len(_FEATURES_V1)
N_TECH = len(_FEATURES_V1) + len(_FEATURES_V2)
N_V4 = len(_FEATURES_V4)

# Phase 3.6 (cross-sectional factors) — 横截面排名/相对强度/市场状态
# 训练 (compute_features_panel) 与服务 (compute_features) 使用同一组定义,
# 保证训练/服务无偏差。
_FEATURES_XS = [
    "xs_rank_mom_5d",    # mom_5d 横截面百分位排名 [0,1]
    "xs_rank_mom_20d",   # mom_20d 横截面百分位排名
    "xs_rank_rsi_14",    # rsi_14 横截面百分位排名
    "rel_str_20d",       # mom_20d - 当日市场平均 mom_20d (相对强度)
    "mkt_mom_20d",       # 当日市场平均 20 日动量 (市场状态, 同日所有股票相同)
]
XS_FEATURES = list(_FEATURES_XS)
# 横截面特征所需的最小股票数; 不足时 rank 列返回 NaN
MIN_XS_STOCKS = 20


def _compute_ts_features(code: str, df: pd.DataFrame, min_days: int = 60) -> pd.DataFrame:
    """向量化滚动技术因子: 每行一个交易日, 42 列与 compute_features 逐值一致。

    所有窗口/EWM 计算只使用 <= 当前行的数据 (因果), 无前视。
    返回 DataFrame, 含 ``date``/``code`` 列, 行序与原 df 一致。
    """
    df = df.sort_values("date").reset_index(drop=True)
    date = pd.to_datetime(df["date"]).reset_index(drop=True)
    o = df["open"].astype(float); h = df["high"].astype(float)
    l = df["low"].astype(float); c = df["close"].astype(float)
    v = df["volume"].astype(float)
    ret = c.pct_change()
    out = pd.DataFrame(index=df.index)

    # Momentum (6)
    for w in [1, 3, 5, 10, 20, 60]:
        out[f"mom_{w}d"] = c / c.shift(w) - 1.0

    # Volatility (3)
    for w in [5, 10, 20]:
        out[f"vol_{w}d"] = ret.rolling(w).std()

    # Distance from MA (4)
    for w in [5, 10, 20, 60]:
        ma = c.rolling(w).mean()
        out[f"dma_{w}d"] = (c - ma) / (ma + 1e-10)

    # RSI(14)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    out["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-10))

    # Normalized ATR(14)
    tr = pd.concat(
        [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1
    ).max(axis=1)
    out["atr_n"] = tr.rolling(14).mean() / (c + 1e-10)

    # Volume ratio (3): 近 w 日均量 / 前 w 日均量
    for w in [5, 10, 20]:
        cur = v.rolling(w).mean()
        prev = v.shift(w).rolling(w).mean()
        out[f"volr_{w}d"] = cur / (prev + 1e-10)

    # Trend strength (10-day linear slope, normalized)
    def _slope10(window: np.ndarray) -> float:
        if len(window) < 2:
            return np.nan
        x = np.arange(len(window))
        return float(np.polyfit(x, window, 1)[0] / (window.mean() + 1e-10))

    out["trend_10d"] = c.rolling(10).apply(_slope10, raw=True)

    # Max drawdown (20-day): 窗口内最深回撤 (与旧版逐窗口语义一致)
    def _mdd20(window: np.ndarray) -> float:
        peak = np.maximum.accumulate(window)
        dd = (window - peak) / (peak + 1e-10)
        return float(dd.min())

    out["mdd_20d"] = c.rolling(20).apply(_mdd20, raw=True)

    # Turnover proxy
    out["turnover"] = v / (v.rolling(60).mean() + 1e-10)

    # Log price
    out["ln_price"] = np.log(c + 1.0)

    # Extreme returns (5-day)
    out["max_ret_5d"] = ret.rolling(5).max()
    out["min_ret_5d"] = ret.rolling(5).min()

    # -- Phase 2 (v3) 因子 --
    body = c - o
    rng = h - l
    rng5 = rng.rolling(5).mean() + 1e-10
    out["upper_shadow"] = (h - np.maximum(o, c)).rolling(5).mean() / rng5
    out["lower_shadow"] = (np.minimum(o, c) - l).rolling(5).mean() / rng5
    out["body_ratio"] = body.abs().rolling(5).mean() / rng5
    out["doji"] = (body.abs().rolling(5).mean() / rng5 < 0.2).astype(float)

    # VWAP deviation (5d)
    typical = (h + l + c) / 3
    vwap = (typical * v).rolling(5).sum() / (v.rolling(5).sum() + 1e-10)
    out["vwap_dev"] = (c - vwap) / (vwap + 1e-10)

    # MFI(14)
    tp = (h + l + c) / 3
    mf = tp * v
    pos = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
    neg = mf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
    out["mfi_14"] = 100 - 100 / (1 + pos / (neg + 1e-10))

    # Force Index (5d normalized)
    fi = ret * v
    out["force_idx"] = fi.rolling(5).mean() / (fi.abs().rolling(5).mean() + 1e-10)

    # OBV ratio: 与旧版一致的 9 步差 (iloc[-1]-iloc[-10] 跨度) / 20日 std
    obv = (np.sign(c.diff()).fillna(0.0) * v).cumsum()
    obv_chg = obv - obv.shift(9)
    obv_std = obv.diff().rolling(20).std()
    out["obv_ratio"] = np.where(
        obv_std > 0, obv_chg / (obv_std + 1e-10), 0.0
    )

    # Bollinger Bands (20)
    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    out["bb_width"] = 2 * std20 / (ma20 + 1e-10)
    out["bb_pct_b"] = (c - (ma20 - 2 * std20)) / (4 * std20 + 1e-10)

    # Historical volatility (20d annualized)
    out["hist_vol_20"] = ret.rolling(20).std() * np.sqrt(252)

    # ADX(14)
    atr14 = tr.ewm(span=14, adjust=False).mean()
    up_move = h - h.shift()
    dn_move = l.shift() - l
    plus_dm = up_move.where((up_move > 0) & (up_move > dn_move), 0)
    minus_dm = dn_move.where((dn_move > 0) & (dn_move > up_move), 0)
    plus_di = 100 * plus_dm.ewm(span=14, adjust=False).mean() / (atr14 + 1e-10)
    minus_di = 100 * minus_dm.ewm(span=14, adjust=False).mean() / (atr14 + 1e-10)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    out["adx_14"] = dx.ewm(span=14, adjust=False).mean()

    # MACD histogram (12/26/9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (macd - signal) / (c + 1e-10)

    # KDJ (9,3,3)
    low9 = l.rolling(9).min()
    high9 = h.rolling(9).max()
    rsv = (c - low9) / (high9 - low9 + 1e-10) * 100
    out["kdj_k"] = rsv.ewm(com=2, adjust=False).mean()
    out["kdj_d"] = out["kdj_k"].ewm(com=2, adjust=False).mean()

    # Amihud illiquidity (20d)
    daily_illiq = ret.abs() / (v * 1_000_000 + 1e-10)
    out["illiq_20d"] = daily_illiq.rolling(20).mean() * 1e6

    # Turnover std (20d)
    out["turn_std_20"] = v.rolling(20).std() / (v.rolling(20).mean() + 1e-10)

    # Volume skew (5d vs 30d)
    out["vol_skew"] = (
        v.rolling(5).mean() - v.rolling(30).mean()
    ) / (v.rolling(30).mean() + 1e-10)

    out["date"] = date
    out["code"] = code
    return out


def _attach_cross_sectional(frame: pd.DataFrame) -> pd.DataFrame:
    """附加横截面特征 (当前截面内排名/相对强度/市场状态)。

    服务端 (compute_features) 与训练面板 (compute_features_panel) 共用,
    保证特征定义一致。股票数不足 ``MIN_XS_STOCKS`` 时返回 NaN。
    """
    if len(frame) < MIN_XS_STOCKS:
        for col in XS_FEATURES:
            frame[col] = np.nan
        return frame
    frame["xs_rank_mom_5d"] = frame["mom_5d"].rank(pct=True)
    frame["xs_rank_mom_20d"] = frame["mom_20d"].rank(pct=True)
    frame["xs_rank_rsi_14"] = frame["rsi_14"].rank(pct=True)
    mkt_20 = frame["mom_20d"].mean()
    frame["rel_str_20d"] = frame["mom_20d"] - mkt_20
    frame["mkt_mom_20d"] = mkt_20
    return frame


def compute_features(klines: dict, min_days: int = 60) -> pd.DataFrame:
    """
    从 OHLCV 字典计算 V1+V2 技术因子 (42个) + 横截面因子 (5个)。
    基本面因子(V3)需通过 merge_fundamentals() 单独合并。
    输入: {code: DataFrame[date, open, high, low, close, volume]}
    输出: DataFrame indexed by code, 47 columns (FEATURE_COLUMNS + XS_FEATURES)
    """
    rows = []
    for code, df in klines.items():
        if df is None or len(df) < min_days:
            continue
        ts = _compute_ts_features(code, df, min_days)
        if ts.empty:
            continue
        row = ts.iloc[-1].drop(labels=["date", "code"])
        row["code"] = code
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=FEATURE_COLUMNS + XS_FEATURES)
    result = pd.DataFrame(rows).set_index("code")
    result = result[[c for c in FEATURE_COLUMNS if c in result.columns]]
    result = _attach_cross_sectional(result)
    return result


def compute_features_panel(klines: dict, min_days: int = 60) -> pd.DataFrame:
    """逐交易日横截面特征面板: MultiIndex ``(date, code)``, 47 列。

    每只股票一次性向量化计算完整技术因子序列, 再按交易日做横截面
    聚合 (排名/相对强度/市场状态), 训练/验证与服务端定义完全一致。
    跳过前 ``min_days`` 个暖机行 (滚动因子尚未完备)。
    """
    frames = []
    for code, df in klines.items():
        if df is None or len(df) < min_days:
            continue
        ts = _compute_ts_features(code, df, min_days)
        if len(ts) <= min_days:
            continue
        frames.append(ts.iloc[min_days:].copy())
    if not frames:
        return pd.DataFrame(columns=FEATURE_COLUMNS + XS_FEATURES)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[
        [c for c in FEATURE_COLUMNS if c in panel.columns] + ["date", "code"]
    ]
    grouped = []
    for date, group in panel.groupby("date", sort=True):
        xs = _attach_cross_sectional(
            group.drop(columns=["date", "code"]).reset_index(drop=True)
        )
        xs["date"] = date
        xs["code"] = group["code"].values
        grouped.append(xs)
    out = pd.concat(grouped, ignore_index=True)
    return out.set_index(["date", "code"]).sort_index()


#  因子元数据（名称 + 描述 + 方向 + 阈值）
# ═══════════════════════════════════════════════════════════════

FACTOR_META = {
    # Phase 1 因子
    "mom_5d":  ("5日动量",   "一周涨跌幅", "directional",
                [(-0.05, "显著下跌"), (0.05, "显著上涨")]),
    "mom_20d": ("20日动量",  "月度涨跌幅", "directional",
                [(-0.10, "月度深跌"), (0.10, "月度大涨")]),
    "vol_10d": ("10日波动",  "两周波动幅度", "intensity",
                [(0.015, "低波"), (0.035, "高波")]),
    "dma_20d": ("距20日均线","现价与月线偏离", "centered",
                [(-0.05, "短期超跌"), (0.05, "短期超涨")]),
    "dma_60d": ("距60日均线","现价与季线偏离", "centered",
                [(-0.10, "中期超跌"), (0.10, "中期超涨")]),
    "rsi_14":  ("RSI(14)",   "相对强弱指标", "rsi",
                [(30, "超卖"), (70, "超买")]),
    "atr_n":   ("归一化ATR","日内波动/现价", "intensity",
                [(0.02, "低波"), (0.05, "高波")]),
    "volr_5d": ("5日量比",   "近5日均量/前5日", "intensity",
                [(0.5, "缩量"), (1.5, "放量")]),
    "trend_10d":("10日趋势", "线性回归斜率", "directional",
                [(-0.005, "下行趋势"), (0.005, "上行趋势")]),
    "mdd_20d": ("20日回撤",  "近20日最大跌幅", "negative_only",
                [(-0.20, "深跌风险"), (-0.10, "小幅回撤")]),
    "turnover":("量比(60日)","当日量/60日均量", "intensity",
                [(0.5, "低关注"), (1.5, "高关注")]),
    # Phase 2 因子
    "body_ratio":("实体比率", "实体/波幅均值", "intensity",
                  [(0.3, "小实体"), (0.7, "大实体")]),
    "mfi_14":   ("MFI(14)",  "资金流向指标", "rsi",
                  [(20, "资金流出"), (80, "资金流入")]),
    "bb_width": ("布林带宽",  "2σ/MA20", "intensity",
                  [(0.02, "窄幅整理"), (0.08, "宽幅震荡")]),
    "bb_pct_b": ("布林%B",   "现价在布林带位置", "centered",
                  [(-0.1, "下轨附近"), (1.1, "上轨附近")]),
    "adx_14":   ("ADX(14)",  "趋势强度", "intensity",
                  [(15, "无趋势"), (30, "强趋势")]),
    "macd_hist":("MACD柱",   "MACD信号差/现价", "directional",
                  [(-0.002, "空头信号"), (0.002, "多头信号")]),
    "kdj_k":    ("KDJ-K",    "快速随机指标", "rsi",
                  [(20, "超卖区"), (80, "超买区")]),
    "vwap_dev": ("VWAP偏离", "现价相对VWAP", "centered",
                  [(-0.02, "低于均价"), (0.02, "高于均价")]),
    "force_idx":("力量指数", "价格×成交量方向", "directional",
                  [(-0.3, "空方主导"), (0.3, "多方主导")]),
    "obv_ratio":("OBV比率",  "能量潮10日变化", "directional",
                  [(-1.5, "资金流出"), (1.5, "资金流入")]),
    "hist_vol_20":("历史波动","20日年化波动", "intensity",
                   [(0.2, "低波动"), (0.5, "高波动")]),
}

DISPLAY_KEYS = ["mom_5d", "mom_20d", "vol_10d", "dma_20d", "dma_60d",
                "rsi_14", "atr_n", "volr_5d", "trend_10d", "mdd_20d",
                "turnover", "max_ret_5d", "min_ret_5d",
                # Phase 2
                "body_ratio", "mfi_14", "bb_width", "bb_pct_b",
                "adx_14", "macd_hist", "kdj_k", "vwap_dev",
                "force_idx", "hist_vol_20"]


def interpret_factor(key: str, val: float) -> str:
    """根据阈值将因子值翻译为人类可读标签。"""
    meta = FACTOR_META.get(key)
    if meta is None:
        return "-"
    _, _, atype, thresholds = meta
    if thresholds is None:
        return "-"
    lo_thr, hi_thr = thresholds[0][0], thresholds[1][0]
    lo_label, hi_label = thresholds[0][1], thresholds[1][1]

    if atype in ("directional", "centered", "intensity"):
        if val < lo_thr:   return lo_label
        elif val > hi_thr: return hi_label
        else:              return "正常"
    elif atype == "rsi":
        if val < lo_thr:   return lo_label
        elif val > hi_thr: return hi_label
        else:              return "中性"
    elif atype == "negative_only":
        if val < lo_thr:   return lo_label
        elif val < hi_thr: return hi_label
        else:              return "正常"
    return "-"


def compute_signal_strength(factors: dict) -> dict:
    """
    综合信号强度：统计偏多/偏空因子数，生成 -1 到 +1 分数。
    """
    checks = {
        "mom_5d":    ("positive", 0.02, "短期动量偏多"),
        "mom_20d":   ("positive", 0.03, "月度趋势偏多"),
        "dma_20d":   ("positive", 0.03, "站上月线"),
        "dma_60d":   ("positive", 0.05, "站上季线"),
        "rsi_14":    ("range", (35, 65), "RSI健康区间"),
        "trend_10d": ("positive", 0.003, "短期上升趋势"),
        "volr_5d":   ("range", (0.6, 1.8), "量能正常"),
        "mdd_20d":   ("negative", -0.10, "回撤可控"),
        "atr_n":     ("negative", 0.05, "波动可控"),
        # Phase 2 信号
        "adx_14":    ("positive", 20, "趋势明确"),
        "macd_hist": ("positive", 0.001, "MACD偏多"),
        "mfi_14":    ("range", (30, 70), "MFI健康"),
        "force_idx": ("positive", 0.2, "买方力量"),
        "bb_pct_b":  ("negative", 0.95, "未触上轨"),  # avoid overbought
        # V4: 资金流向信号
        "cap_flow_main_ratio": ("positive", 0.03, "主力偏多"),
        "cap_flow_5d_main":    ("positive", 0, "主力持续流入"),
    }

    bullish, bearish, neutral = [], [], []

    for key, (direction, threshold, label) in checks.items():
        val = factors.get(key)
        if val is None or np.isnan(val):
            continue

        if direction == "positive":
            if val > threshold:
                bullish.append((key, label, val))
            elif val < -threshold:
                bearish.append((key, label.replace("偏多","偏空").replace("上升","下降").replace("站上","跌破").replace("健康","恶化"), val))
            else:
                neutral.append((key, "中性", val))
        elif direction == "negative":
            if val > threshold:
                bullish.append((key, label, val))
            elif val < threshold * 2:
                bearish.append((key, label.replace("可控","风险"), val))
            else:
                neutral.append((key, "中性", val))
        elif direction == "range":
            lo, hi = threshold
            if lo <= val <= hi:
                bullish.append((key, label, val))
            elif val > hi * 1.5 or val < lo * 0.5:
                bearish.append((key, label.replace("正常","异常").replace("健康","极端"), val))
            else:
                neutral.append((key, "偏中性", val))

    total = len(bullish) + len(bearish) + len(neutral)
    if total == 0:
        return {"score": 0, "bullish": [], "bearish": [], "neutral": [], "summary": "无数据"}

    raw_score = (len(bullish) - len(bearish)) / total

    if raw_score > 0.3:
        summary = f"偏多信号 ({len(bullish)}多/{len(bearish)}空/{len(neutral)}中)"
    elif raw_score < -0.3:
        summary = f"偏空信号 ({len(bullish)}多/{len(bearish)}空/{len(neutral)}中)"
    else:
        summary = f"信号均衡 ({len(bullish)}多/{len(bearish)}空/{len(neutral)}中)"

    return {"score": round(raw_score, 2), "bullish": bullish, "bearish": bearish,
            "neutral": neutral, "summary": summary}


# ═══════════════════════════════════════════════════════════════
#  基本面因子 (Phase 3.2)
# ═══════════════════════════════════════════════════════════════

FUNDAMENTAL_CACHE = {}  # in-memory cache loaded from JSON
_FUND_CACHE_LOADED = False


def _load_fundamental_cache():
    """Load fundamental data from JSON file."""
    global FUNDAMENTAL_CACHE, _FUND_CACHE_LOADED
    if _FUND_CACHE_LOADED:
        return
    import json as _json
    fund_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data_cache", "fundamentals.json")
    if os.path.exists(fund_file):
        with open(fund_file, "r", encoding="utf-8") as f:
            data = _json.load(f)
        for code, vals in data.items():
            if not code.startswith("_"):
                FUNDAMENTAL_CACHE[code] = {k: v for k, v in vals.items()
                                           if isinstance(v, (int, float))}
    _FUND_CACHE_LOADED = True

FACTOR_META.update({
    "pe_ttm":   ("市盈率TTM","估值水平","centered",
                 [(15, "低估"), (50, "高估")]),
    "pb":       ("市净率",   "资产定价","centered",
                 [(1.0, "破净"), (5.0, "高PB")]),
    "ps_ttm":   ("市销率TTM","营收估值","centered",
                 [(2, "低PS"), (10, "高PS")]),
    "roe":      ("ROE",     "盈利能力","directional",
                 [(0.05, "低ROE"), (0.15, "高ROE")]),
    "debt_ratio":("负债率",  "杠杆水平","negative_only",
                 [(-0.60, "高杠杆"), (-0.40, "适中")]),
    "div_yield":("股息率",   "现金回报","directional",
                 [(0.01, "低股息"), (0.04, "高股息")]),
    "ln_cap":   ("对数市值", "规模因子","intensity",
                 [(22, "小盘"), (25, "大盘")]),
    # V4: 资金流向因子
    "cap_flow_main_net":   ("主力净流入",  "主力资金净流向", "directional",
                             [(-1e7, "主力流出"), (1e7, "主力流入")]),
    "cap_flow_main_ratio": ("主力净占比",  "主力净额/成交额", "directional",
                             [(-0.05, "主力偏空"), (0.05, "主力偏多")]),
    "cap_flow_huge_net":   ("超大单净额",  "超大单资金流向", "directional",
                             [(-5e6, "超大单流出"), (5e6, "超大单流入")]),
    "cap_flow_big_net":    ("大单净额",    "大单资金流向", "directional",
                             [(-5e6, "大单流出"), (5e6, "大单流入")]),
    "cap_flow_medium_net": ("中单净额",    "中单资金流向", "directional",
                             [(-3e6, "中单流出"), (3e6, "中单流入")]),
    "cap_flow_small_net":  ("小单净额",    "散户资金流向", "directional",
                             [(-3e6, "散户流出"), (3e6, "散户流入")]),
    "cap_flow_5d_main":    ("5日主力均值", "主力持续性", "directional",
                             [(-5e6, "持续流出"), (5e6, "持续流入")]),
})

DISPLAY_KEYS.append("pe_ttm")
DISPLAY_KEYS.append("pb")
DISPLAY_KEYS.append("roe")
DISPLAY_KEYS.append("cap_flow_main_ratio")
DISPLAY_KEYS.append("cap_flow_5d_main")


def _code_to_market_suffix(code: str) -> str:
    """Convert 6-digit A-share code to market-suffixed symbol for akshare API."""
    if code.startswith(("6", "5")):
        return f"{code}.SH"
    elif code.startswith(("8", "4")):
        return f"{code}.BJ"
    else:
        return f"{code}.SZ"


def _extract_financial_fv(df) -> dict:
    """Extract fundamental values from stock_financial_analysis_indicator_em DataFrame."""
    fv = {}
    if df is None or len(df) == 0:
        return fv
    # Use the latest row with non-null REPORT_DATE
    valid = df[df["REPORT_DATE"].notna()] if "REPORT_DATE" in df.columns else df
    if len(valid) == 0:
        return fv
    latest = valid.iloc[-1]

    # PE ratio (PER_TOI = PE based on total operating income)
    col_map = {
        "PER_TOI": "pe_ttm",
        "BPS": "bps_raw",        # Book value per share (raw, will compute PB later)
        "ROEJQ": "roe",           # Quarterly ROE (as percentage, will /100)
        "ZCFZL": "debt_ratio",    # Debt-to-asset ratio (as percentage, will /100)
    }
    for col, key in col_map.items():
        if col in df.columns:
            val = latest[col]
            try:
                fv[key] = float(val) if pd.notna(val) and val != "" else np.nan
            except (ValueError, TypeError):
                fv[key] = np.nan

    # Convert percentage fields
    if "roe" in fv and not np.isnan(fv["roe"]):
        fv["roe"] = fv["roe"] / 100.0
    if "debt_ratio" in fv and not np.isnan(fv["debt_ratio"]):
        fv["debt_ratio"] = fv["debt_ratio"] / 100.0

    return fv


def _extract_abstract_fv(df) -> dict:
    """Extract ROE and debt_ratio from stock_financial_abstract_ths DataFrame."""
    fv = {}
    if df is None or len(df) == 0:
        return fv
    latest = df.iloc[-1]
    if "净资产收益率" in df.columns:
        try:
            fv["roe"] = float(latest["净资产收益率"]) / 100.0
        except (ValueError, TypeError):
            pass
    if "资产负债率" in df.columns:
        try:
            fv["debt_ratio"] = float(latest["资产负债率"]) / 100.0
        except (ValueError, TypeError):
            pass
    return fv


def fetch_fundamentals_batch(codes: list[str],
                             use_cache: bool = True,
                             fetch_missing: bool = True,
                             prices: dict[str, float] = None) -> dict:
    """
    Fetch PE/PB/ROE etc. for a list of stocks.
    Uses akshare APIs: stock_financial_analysis_indicator_em (+ stock_financial_abstract_ths fallback).
    Primary: JSON cache file. Fallback: akshare API (if network allows).
    Returns {code: {pe_ttm, pb, ps_ttm, roe, debt_ratio, div_yield, ln_cap}}.

    Args:
        fetch_missing: If False, only use cached data (no network).
                       Set False in screening path to avoid 300-stock API calls.
        prices: Optional {code: latest_price} dict. If provided, PB/PS/ln_cap
                are computed from financial raw data + price.
    """
    global FUNDAMENTAL_CACHE
    _load_fundamental_cache()

    result = {}
    missing = []

    # 1. Load from JSON cache
    for code in codes:
        if code in FUNDAMENTAL_CACHE:
            result[code] = dict(FUNDAMENTAL_CACHE[code])
        else:
            missing.append(code)

    # 2. Try akshare for missing (with retry) — skip if fetch_missing=False
    if missing and not fetch_missing:
        for code in missing:
            result[code] = {}
        return result

    if missing:
        import akshare as ak
        if prices is None:
            prices = {}

        still_missing = []
        for code in missing:
            sym = _code_to_market_suffix(code)
            fv = {}

            # ── Primary API: stock_financial_analysis_indicator_em ──
            for attempt in range(2):
                try:
                    df = ak.stock_financial_analysis_indicator_em(
                        symbol=sym, indicator="按报告期")
                    if df is not None and len(df) > 0:
                        fv = _extract_financial_fv(df)
                        if fv:
                            break
                except Exception as e:
                    if attempt == 1:
                        print(f"  [!] {code} 财务指标获取失败: {e}")
                    time.sleep(0.5)

            # ── Fallback/Supplement: stock_financial_abstract_ths for ROE/debt_ratio ──
            roe_missing = not fv.get("roe") or np.isnan(fv.get("roe", np.nan))
            debt_missing = not fv.get("debt_ratio") or np.isnan(fv.get("debt_ratio", np.nan))
            if roe_missing or debt_missing:
                try:
                    df2 = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
                    if df2 is not None and len(df2) > 0:
                        fv2 = _extract_abstract_fv(df2)
                        for k in ("roe", "debt_ratio"):
                            if k in fv2 and (k not in fv or np.isnan(fv.get(k, np.nan))):
                                fv[k] = fv2[k]
                except Exception:
                    pass  # abstract_ths may hang; primary API already has ROE/debt_ratio

            # ── Compute derived fields from raw data + price ──
            price = prices.get(code)
            if price and price > 0:
                # PB = price / BPS
                bps = fv.pop("bps_raw", np.nan)
                if not np.isnan(bps) and bps > 0:
                    fv["pb"] = round(price / bps, 4)

            # Set NaN for fields we can't compute without additional data
            fv.setdefault("ps_ttm", np.nan)
            fv.setdefault("div_yield", np.nan)
            fv.setdefault("ln_cap", np.nan)

            if fv:
                # Clean NaN values before caching
                clean_fv = {k: v for k, v in fv.items() if not (isinstance(v, float) and np.isnan(v))}
                result[code] = clean_fv
                FUNDAMENTAL_CACHE[code] = clean_fv
            else:
                still_missing.append(code)
            time.sleep(0.03)

        # 3. Fill empty for still-missing
        for code in still_missing:
            result[code] = {}

    return result


def merge_fundamentals(factor_df: pd.DataFrame,
                       codes: list[str] = None,
                       fetch_missing: bool = True) -> pd.DataFrame:
    """
    Merge fundamental factors into technical factor DataFrame.
    factor_df: indexed by code, columns = technical factors (must include ln_price).
    Returns: DataFrame with fundamental columns (pe_ttm, pb, ps_ttm, roe, debt_ratio,
             div_yield, ln_cap) appended.

    PB/PS/ln_cap are computed here from raw financial data + price (from ln_price column).

    Args:
        fetch_missing: If False, only use cached fundamentals (no network).
    """
    if codes is None:
        codes = list(factor_df.index)

    # Build prices dict from ln_price column if available
    prices = {}
    if "ln_price" in factor_df.columns:
        for code in codes:
            px_val = factor_df.loc[code, "ln_price"]
            if pd.notna(px_val):
                prices[code] = float(np.exp(px_val))

    fund = fetch_fundamentals_batch(codes, fetch_missing=fetch_missing, prices=prices)

    for col in _FEATURES_V3:
        factor_df[col] = np.nan
        for code in factor_df.index:
            factor_df.loc[code, col] = fund.get(code, {}).get(col, np.nan)

    # Compute derived fields from price + financial raw data
    px_col_present = "ln_price" in factor_df.columns
    for code in factor_df.index:
        if px_col_present and pd.notna(factor_df.loc[code, "ln_price"]):
            price = float(np.exp(factor_df.loc[code, "ln_price"]))
        else:
            price = prices.get(code, 0)

        if price and price > 0:
            fdata = fund.get(code, {})
            # ln_cap: we can't compute without total shares — keep NaN
            # Set pb only if not already computed in fetch
            if "pb" not in fdata or pd.isna(factor_df.loc[code, "pb"]):
                # PB can only be computed in fetch_fundamentals with BPS data
                pass

    return factor_df


# ═══════════════════════════════════════════════════════════════
#  V4: 资金流向因子 (Phase 3.5)
# ═══════════════════════════════════════════════════════════════

CAPITAL_FLOW_CACHE = {}
_CF_CACHE_LOADED = False


def _load_capital_flow_cache():
    """Load capital flow data from JSON file."""
    global CAPITAL_FLOW_CACHE, _CF_CACHE_LOADED
    if _CF_CACHE_LOADED:
        return
    import json as _json
    cf_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data_cache", "capital_flow.json")
    if os.path.exists(cf_file):
        with open(cf_file, "r", encoding="utf-8") as f:
            data = _json.load(f)
        for code, vals in data.items():
            if not code.startswith("_"):
                CAPITAL_FLOW_CACHE[code] = {k: v for k, v in vals.items()
                                            if isinstance(v, (int, float))}
    _CF_CACHE_LOADED = True


def fetch_capital_flow_batch(codes: list[str],
                              use_cache: bool = True,
                              fetch_missing: bool = True) -> dict:
    """
    Fetch capital flow data for a list of stocks.
    Uses akshare API: stock_individual_fund_flow(stock, market).
    Returns {code: {cap_flow_main_net, cap_flow_main_ratio, cap_flow_huge_net,
                    cap_flow_big_net, cap_flow_medium_net, cap_flow_small_net,
                    cap_flow_5d_main}}.

    Args:
        fetch_missing: If False, only use cached data (no network).
    """
    global CAPITAL_FLOW_CACHE
    _load_capital_flow_cache()

    result = {}
    missing = []

    for code in codes:
        if code in CAPITAL_FLOW_CACHE:
            result[code] = dict(CAPITAL_FLOW_CACHE[code])
        else:
            missing.append(code)

    if missing and not fetch_missing:
        for code in missing:
            result[code] = {}
        return result

    if missing:
        import akshare as ak
        for code in missing[:]:
            # Determine market for akshare API
            if code.startswith(("6", "5")):
                market = "sh"
            elif code.startswith(("8", "4")):
                market = "bj"
            else:
                market = "sz"

            for attempt in range(2):
                try:
                    df = ak.stock_individual_fund_flow(stock=code, market=market)
                    if df is not None and len(df) >= 5:
                        latest = df.iloc[-1]
                        fv = {
                            "cap_flow_main_net":   float(latest.get("主力净流入-净额", 0)),
                            "cap_flow_main_ratio": float(latest.get("主力净流入-净占比", 0)) / 100.0,
                            "cap_flow_huge_net":   float(latest.get("超大单净流入-净额", 0)),
                            "cap_flow_big_net":    float(latest.get("大单净流入-净额", 0)),
                            "cap_flow_medium_net": float(latest.get("中单净流入-净额", 0)),
                            "cap_flow_small_net":  float(latest.get("小单净流入-净额", 0)),
                            "cap_flow_5d_main":    float(df["主力净流入-净额"].iloc[-5:].mean()),
                        }
                        result[code] = fv
                        CAPITAL_FLOW_CACHE[code] = fv
                        missing.remove(code)
                        break
                except Exception as e:
                    if attempt == 1:
                        print(f"  [!] {code} 资金流向获取失败: {e}")
                    time.sleep(0.5)
            time.sleep(0.04)

        for code in missing:
            result[code] = {}

    return result


def merge_capital_flow(factor_df: pd.DataFrame,
                        codes: list[str] = None,
                        fetch_missing: bool = True) -> pd.DataFrame:
    """
    Merge V4 capital flow factors into factor DataFrame.
    factor_df: indexed by code, columns = technical + fundamental factors.
    Returns: DataFrame with V4 capital flow columns appended.

    Args:
        fetch_missing: If False, only use cached data (no network).
    """
    if codes is None:
        codes = list(factor_df.index)

    cf = fetch_capital_flow_batch(codes, fetch_missing=fetch_missing)

    for col in _FEATURES_V4:
        factor_df[col] = np.nan
        for code in factor_df.index:
            factor_df.loc[code, col] = cf.get(code, {}).get(col, np.nan)

    return factor_df


# ═══════════════════════════════════════════════════════════════
#  时间衰减权重 & 市场状态 & 滚动IC监控 (Phase 3.1)
# ═══════════════════════════════════════════════════════════════

def compute_sample_weights(dates, half_life: int = 504) -> np.ndarray:
    """
    指数衰减加权：近期数据权重更高。

    half_life 参数建议:
      504 = 2年 (252×2) — 快速适应市场变化
      756 = 3年 (252×3) — 平衡稳定性和适应性
      1008 = 4年 (252×4) — 更稳定但反应慢

    Args:
        dates: pd.Series of datetime
        half_life: 半衰期，单位交易日
    Returns:
        weights: np.ndarray, sum=1
    """
    days_ago = (dates.max() - dates).dt.days.values.astype(float)
    # Convert calendar days to trading days (~252/365 ratio)
    trading_days_ago = days_ago * (252.0 / 365.0)
    weights = np.power(0.5, trading_days_ago / half_life)
    return weights / weights.sum()


def detect_market_regime(df, window: int = 60) -> str:
    """
    检测市场状态：牛市/熊市/震荡。

    用于 P3 验证时按状态拆分 IC，理解因子在不同环境下的表现。

    Args:
        df: DataFrame with at least 'close' column, or a dict/Series of prices
        window: 回溯窗口（交易日）
    Returns:
        'bull' | 'bear' | 'sideways' | 'unknown'
    """
    if isinstance(df, dict):
        close_vals = np.array(list(df.values())) if df else np.array([])
    elif hasattr(df, "values"):
        if isinstance(df, pd.DataFrame) and "close" in df.columns:
            close_vals = df["close"].values
        else:
            close_vals = df.values.flatten() if hasattr(df, "values") else np.array(df)
    else:
        close_vals = np.array(df)

    n = len(close_vals)
    if n < window:
        return "unknown"

    segment = close_vals[-window:]

    # 窗口收益率
    ret_window = segment[-1] / segment[0] - 1

    # 日收益率序列
    daily_ret = np.diff(np.log(segment + 1e-10))

    # 年化波动率
    vol = np.std(daily_ret) * np.sqrt(252) if len(daily_ret) > 0 else 0

    # 上涨天数占比
    up_days = np.sum(daily_ret > 0)
    up_ratio = up_days / len(daily_ret) if len(daily_ret) > 0 else 0

    if ret_window > 0.10 and up_ratio > 0.55:
        return "bull"
    elif ret_window < -0.10 and up_ratio < 0.45:
        return "bear"
    else:
        return "sideways"


def bootstrap_ic(y_true, y_pred, n_boot: int = 1000) -> dict:
    """
    Bootstrap IC 置信区间 — 从分布看因子稳定性，而非单一点估计。

    Args:
        y_true: actual returns
        y_pred: predicted returns/scores
        n_boot: bootstrap iterations
    Returns:
        {mean, std, ci_5, ci_95, p_positive, ic_values}
    """
    from scipy.stats import spearmanr

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = len(y_true)

    if n < 10:
        return {"mean": 0, "std": 0, "ci_5": 0, "ci_95": 0, "p_positive": 0.5, "ic_values": []}

    ics = np.zeros(n_boot)
    for i in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        ic, _ = spearmanr(y_true[idx], y_pred[idx])
        ics[i] = ic if not np.isnan(ic) else 0

    return {
        "mean": round(float(np.mean(ics)), 4),
        "std": round(float(np.std(ics)), 4),
        "ci_5": round(float(np.percentile(ics, 5)), 4),
        "ci_95": round(float(np.percentile(ics, 95)), 4),
        "p_positive": round(float(np.mean(ics > 0)), 4),
        "ic_values": ics.tolist(),
    }


def rolling_ic_monitor(y_true, y_pred, window: int = 60) -> dict:
    """
    滚动 IC 监控 — 实时检测因子失效。

    当近期 IC 持续为负或显著下滑时发出预警。

    Args:
        y_true: actual returns (chronological order)
        y_pred: predicted scores (chronological order)
        window: rolling window size (trading days)
    Returns:
        {status, recent_mean_ic, rolling_ics, trend, warning}
    """
    from scipy.stats import spearmanr

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    if n < window:
        return {"status": "INSUFFICIENT_DATA", "recent_mean_ic": 0,
                "rolling_ics": [], "trend": "flat", "warning": "数据不足"}

    rolling_ics = []
    for i in range(window, n + 1):
        yt = y_true[i-window:i]
        yp = y_pred[i-window:i]
        mask = ~(np.isnan(yt) | np.isnan(yp))
        if mask.sum() >= 10:
            ic, _ = spearmanr(yt[mask], yp[mask])
            rolling_ics.append(float(ic) if not np.isnan(ic) else 0.0)
        else:
            rolling_ics.append(0.0)

    recent = rolling_ics[-20:] if len(rolling_ics) >= 20 else rolling_ics
    recent_mean = np.mean(recent)

    # Trend: slope of last 40 points
    if len(rolling_ics) >= 40:
        x = np.arange(40)
        slope = np.polyfit(x, rolling_ics[-40:], 1)[0]
    else:
        slope = 0

    if recent_mean < -0.03:
        status, warning = "BREAKDOWN", "因子失效: 近期IC显著为负，模型选股能力反转"
    elif recent_mean < 0:
        status, warning = "WEAKENING", "因子弱化: 近期IC偏负，需关注"
    elif slope < -0.001:
        status, warning = "DECLINING", "因子衰退中: IC趋势下行，建议重训"
    else:
        status, warning = "HEALTHY", "因子正常"

    return {
        "status": status,
        "recent_mean_ic": round(recent_mean, 4),
        "rolling_ics": [round(x, 4) for x in rolling_ics],
        "trend_slope": round(float(slope), 6),
        "warning": warning,
    }

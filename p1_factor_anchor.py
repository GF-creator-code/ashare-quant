"""
P1: 量化因子锚定模块 v3
=======================
基于共享特征模块 common_features，为 TradingAgents 生成量化因子报告。

用法：
  python p1_factor_anchor.py 601698                    # 完整因子报告
  python p1_factor_anchor.py 601698 --inject           # TradingAgents 注入格式
  python p1_factor_anchor.py 601698 --no-percentile    # 跳过分位数(加速)
"""

import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import _proxy_bypass  # noqa — must be first, before akshare
import json, argparse, time, numpy as np, pandas as pd
from datetime import datetime, timedelta

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from common_features import (FACTOR_META, DISPLAY_KEYS,
                              interpret_factor, compute_signal_strength, compute_features)
from quant.core.calendar import is_market_hours  # v4.0: 统一交易日历
from quant.core.logging import get_logger

logger = get_logger(__name__)


def fetch_stock_data(code: str, days: int = 150) -> pd.DataFrame:
    import akshare as ak
    ed = datetime.now().strftime("%Y%m%d")
    sd = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    # 盘中优先用 stock_zh_a_hist (含当日 partial bar)
    if is_market_hours():
        try:
            df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                     start_date=sd, end_date=ed, adjust="qfq")
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "日期": "date", "开盘": "open", "收盘": "close",
                    "最高": "high", "最低": "low", "成交量": "volume"})
                df["date"] = pd.to_datetime(df["date"])
                return df
        except Exception:
            pass

    # 盘后 / 备用: stock_zh_a_daily (完整日线)
    prefix = ("sh" if (code.startswith("6") or code.startswith("5"))
              else ("bj" if (code.startswith("8") or code.startswith("4")) else "sz"))
    df = ak.stock_zh_a_daily(symbol=f"{prefix}{code}", start_date=sd, end_date=ed, adjust="qfq")
    if df is None or df.empty:
        return None
    df = df.rename(columns={"date": "date", "open": "open", "high": "high",
                             "low": "low", "close": "close", "volume": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    return df


def compute_csi300_percentiles(target_factors: dict, use_cache: bool = True) -> dict:
    import akshare as ak, json as _json, hashlib

    percentiles = {}
    cache_dir = os.path.join(SCRIPT_DIR, "p4_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = hashlib.md5("csi300_percentiles".encode()).hexdigest()[:12]
    cache_path = os.path.join(cache_dir, f"{cache_key}.json")

    all_factors = None
    if use_cache and os.path.exists(cache_path):
        age = time.time() - os.path.getmtime(cache_path)
        if age < 3600:
            with open(cache_path, "r", encoding="utf-8") as cf:
                all_factors = _json.load(cf)

    if all_factors is None:
        try:
            df_csi = ak.index_stock_cons_weight_csindex("000300")
            all_codes = df_csi["成分券代码"].tolist()
        except Exception:
            return percentiles

        sample_codes = all_codes[:50]
        all_factors = {}
        print(f"  [分位数] 采样 {len(sample_codes)} 只CSI300成分股...", flush=True)

        for i, code in enumerate(sample_codes):
            if (i + 1) % 10 == 0:
                print(f"    {i+1}/{len(sample_codes)} ...", flush=True)
            try:
                df = fetch_stock_data(code, days=120)
                if df is not None and len(df) >= 60:
                    klines = {code: df}
                    X = compute_features(klines, min_days=60)
                    if len(X) > 0:
                        all_factors[code] = X.iloc[0].to_dict()
            except Exception:
                continue

        print(f"    完成: {len(all_factors)} 只有效", flush=True)
        with open(cache_path, "w", encoding="utf-8") as cf:
            _json.dump(all_factors, cf, ensure_ascii=False)

    if len(all_factors) < 10:
        return percentiles

    factor_keys = [k for k in target_factors if k in FACTOR_META and k != "ln_price"]
    for key in factor_keys:
        values = []
        for code, fdict in all_factors.items():
            v = fdict.get(key)
            if v is not None and not np.isnan(v):
                values.append(v)
        if len(values) >= 10 and key in target_factors:
            target_val = target_factors[key]
            if target_val is not None and not np.isnan(target_val):
                pct = sum(1 for v in values if v < target_val) / len(values) * 100
                percentiles[key] = (target_val, round(pct, 1))

    return percentiles


# ═══════════════════════════════════════════════════════════════
#  Report generation
# ═══════════════════════════════════════════════════════════════

def generate_factor_report(code: str, name: str = "", no_percentile: bool = False) -> str:
    df = fetch_stock_data(code)
    if df is None or len(df) < 60:
        return f"[!] 无法获取 {code} 的足够数据"

    klines = {code: df}
    X = compute_features(klines, min_days=60)
    if len(X) == 0:
        return f"[!] 无法计算 {code} 的因子"
    factors = X.iloc[0].to_dict()
    factors["code"] = code

    percentiles = {} if no_percentile else compute_csi300_percentiles(factors)
    signal = compute_signal_strength(factors)

    lines = []
    lines.append(f"## 量化因子报告: {name or code} ({code})")
    lines.append(f"数据日期: {datetime.now().strftime('%Y-%m-%d')}  |  数据: {len(df)} 个交易日")
    lines.append("")

    # Signal strength bar
    score = signal["score"]
    bar_len = 20
    pos_len = max(0, min(bar_len, int((score + 1) / 2 * bar_len)))
    bar = "█" * pos_len + "░" * (bar_len - pos_len)
    direction = "🟢 偏多" if score > 0.25 else ("🔴 偏空" if score < -0.25 else "🟡 中性")

    lines.append(f"### 综合信号: {direction}  |  强度: {score:+.2f}  |  {signal['summary']}")
    lines.append(f"```")
    lines.append(f"  -1.0  [{bar}]  +1.0")
    lines.append(f"```")
    lines.append("")

    last_close = df["close"].iloc[-1]
    chg_5d = factors.get("mom_5d", 0)
    rsi = factors.get("rsi_14", 50)
    lines.append(f"**现价**: {last_close:.2f}  |  **5日涨跌**: {chg_5d:+.2%}  |  **RSI(14)**: {rsi:.1f}")
    lines.append("")

    lines.append("| 因子 | 名称 | 数值 | 全市场分位 | 解读 |")
    lines.append("|------|------|------|------------|------|")

    for key in DISPLAY_KEYS:
        meta = FACTOR_META.get(key)
        if meta is None:
            continue
        val = factors.get(key)
        if val is None or np.isnan(val):
            continue
        name_disp = meta[0]
        interp = interpret_factor(key, val)
        pct_info = percentiles.get(key)
        if pct_info:
            pct_val = pct_info[1]
            pct_str = f"前{pct_val:.0f}%" if pct_val > 80 else (f"后{100-pct_val:.0f}%" if pct_val < 20 else f"{pct_val:.0f}%")
        else:
            pct_str = "-"
        lines.append(f"| {key} | {name_disp} | {val:+.4f} | {pct_str} | {interp} |")

    lines.append("")
    lines.append("### 因子多空分解")

    if signal["bullish"]:
        lines.append("")
        lines.append("**🟢 偏多因子**:")
        for key, label, val in signal["bullish"]:
            name_disp = FACTOR_META.get(key, (key,))[0]
            lines.append(f"  - {name_disp}: {label} (值={val:+.4f})")

    if signal["bearish"]:
        lines.append("")
        lines.append("**🔴 偏空因子**:")
        for key, label, val in signal["bearish"]:
            name_disp = FACTOR_META.get(key, (key,))[0]
            lines.append(f"  - {name_disp}: {label} (值={val:+.4f})")

    if signal["neutral"]:
        lines.append("")
        lines.append("**🟡 中性因子**:")
        for key, label, val in signal["neutral"]:
            name_disp = FACTOR_META.get(key, (key,))[0]
            lines.append(f"  - {name_disp}: {label} (值={val:+.4f})")

    lines.append("")
    lines.append("*分位数基于 CSI300 成分股(前50权重)实时计算。供 TradingAgents 参考。*")
    return "\n".join(lines)


def inject_to_tradingagents(code: str) -> str:
    df = fetch_stock_data(code)
    if df is None or len(df) < 60:
        return "[!] 数据不足"

    klines = {code: df}
    X = compute_features(klines, min_days=60)
    if len(X) == 0:
        return "[!] 无法计算因子"
    factors = X.iloc[0].to_dict()

    signal = compute_signal_strength(factors)

    ctx = ["[量化因子数据 - 实时行情计算]", ""]
    ctx.append(f"**综合信号**: {signal['summary']} (强度: {signal['score']:+.2f})")
    ctx.append("")
    ctx.append("**核心因子数值**:")

    for key in ["mom_5d", "mom_20d", "vol_10d", "dma_20d", "dma_60d",
                "rsi_14", "atr_n", "volr_5d", "trend_10d", "mdd_20d"]:
        meta = FACTOR_META.get(key)
        if meta and key in factors and factors[key] is not None:
            ctx.append(f"  {meta[0]}({key}) = {factors[key]:+.4f}")

    ctx.append("")
    ctx.append("**多空分解**:")
    for key, label, val in signal["bullish"]:
        ctx.append(f"  🟢 {FACTOR_META[key][0]}: {label} ({val:+.4f})")
    for key, label, val in signal["bearish"]:
        ctx.append(f"  🔴 {FACTOR_META[key][0]}: {label} ({val:+.4f})")

    ctx.append("")
    ctx.append("**因子解读指引**:")
    ctx.append("- 请基于以上量化数据进行分析, 引用具体数值支撑判断")
    ctx.append("- 当因子信号矛盾时, 请明确解释你优先考虑哪些信号")
    ctx.append("- 不要编造数据, 只使用上面提供的因子数值")

    return "\n".join(ctx)


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P1 量化因子锚定 v3")
    parser.add_argument("code", help="股票代码")
    parser.add_argument("--name", default="", help="股票名称")
    parser.add_argument("--inject", action="store_true", help="TradingAgents注入格式")
    parser.add_argument("--output", "-o", help="保存到文件")
    parser.add_argument("--no-percentile", action="store_true", help="跳过分位数计算(加速)")
    args = parser.parse_args()

    if args.inject:
        result = inject_to_tradingagents(args.code)
    else:
        result = generate_factor_report(args.code, args.name, no_percentile=args.no_percentile)

    print(result)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"\n已保存: {args.output}")

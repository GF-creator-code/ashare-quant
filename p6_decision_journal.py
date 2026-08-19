"""
P6: LLM 决策日志 & 可重复性追踪
===============================
解决 LLM 分析"每次不同"的问题：
1. 标准化决策模板 — 强制结构化输出
2. 历史记录 — 每次分析归档
3. 回看验证 — N 天后对比实际结果
4. 准确率统计 — 按模型/分析师/市场状态拆分

用法：
  python p6_decision_journal.py --template <CODE> <NAME>    # 生成标准模板
  python p6_decision_journal.py --record <CODE> <FILE>       # 记录 LLM 决策
  python p6_decision_journal.py --review <CODE>              # 回看验证 (需要已收盘)
  python p6_decision_journal.py --stats                      # 全局准确率
  python p6_decision_journal.py --inject <CODE>              # 生成注入 TradingAgents 的结构化 prompt
"""

import os, sys, json, argparse, time, hashlib
import numpy as np, pandas as pd
from datetime import datetime, timedelta

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

JOURNAL_DIR = os.path.join(SCRIPT_DIR, "p6_journal")
DECISIONS_FILE = os.path.join(JOURNAL_DIR, "decisions.json")
STATS_FILE = os.path.join(JOURNAL_DIR, "stats.json")
os.makedirs(JOURNAL_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  Decision schema
# ═══════════════════════════════════════════════════════════════

DECISION_SCHEMA = {
    "id": "",               # auto-generated
    "code": "",             # stock code
    "name": "",             # stock name
    "date": "",             # analysis date
    "price_at_analysis": 0.0,
    "analysts_used": [],    # e.g. ["market", "sentiment"]
    "llm_provider": "",     # deepseek / claude / etc
    "llm_model": "",        # deepseek-v4-pro / etc

    # Structured output (LLM must fill these)
    "signal": "",           # BUY / HOLD / SELL
    "confidence": 0,        # 1-10
    "target_price": 0.0,
    "time_horizon_days": 0,
    "bull_case": "",        # 3-5 bullet points
    "bear_case": "",
    "key_risks": [],
    "quant_factors_used": [],  # which P1 factors were referenced
    "verdict": "",          # full LLM reasoning summary

    # Outcome tracking (filled later)
    "action_taken": "",     # BOUGHT / SKIPPED / SOLD
    "entry_price": 0.0,
    "shares": 0,
    "exit_price": 0.0,
    "exit_date": "",
    "pnl_pct": 0.0,
    "was_correct": None,    # True/False/None (pending)
    "review_date": "",
    "review_notes": "",
}

# ═══════════════════════════════════════════════════════════════
#  Structured prompt template
# ═══════════════════════════════════════════════════════════════

INJECT_PROMPT = """
[量化因子数据 - 实时行情计算]

**综合信号**: {signal_summary}

**核心因子数值**:
{factor_table}

**多空分解**:
{bullish_factors}
{bearish_factors}

---
[LLM 分析要求 — 请严格按此结构化格式输出]

分析完成后，请在回复末尾附加以下结构化 JSON：

```json
{{
  "signal": "BUY/HOLD/SELL",
  "confidence": 1-10,
  "target_price": 数字,
  "time_horizon_days": 5-20,
  "bull_case": "3-5个看涨理由，每条一句",
  "bear_case": "3-5个看跌风险，每条一句",
  "key_risks": ["风险1", "风险2", "风险3"],
  "quant_factors_used": ["mom_5d", "rsi_14", ...],
  "verdict": "1-3句话总结你的核心判断和主要逻辑"
}}
```

要求:
- signal 只能是 BUY/HOLD/SELL 三个值之一
- confidence 1-10: 1=极不确定, 5=中性, 10=高度确定
- 如果你的分析中引用了上面的因子数据，请列出 quant_factors_used
- 不要编造数据
"""


def generate_template(code: str, name: str = "") -> dict:
    """Create a new decision entry template."""
    entry = dict(DECISION_SCHEMA)
    entry["id"] = f"{code}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    entry["code"] = code
    entry["name"] = name
    entry["date"] = datetime.now().strftime("%Y-%m-%d")
    try:
        from llm_config import get_llm_config
        llm = get_llm_config()
        entry["llm_provider"] = llm.provider
        entry["llm_model"] = llm.deep_think_llm
    except ImportError:
        entry["llm_provider"] = os.environ.get("TRADINGAGENTS_LLM_PROVIDER", "deepseek")
        entry["llm_model"] = os.environ.get("TRADINGAGENTS_DEEP_THINK_LLM", "deepseek-v4-pro")
    return entry


def generate_inject_prompt(code: str, name: str = "") -> str:
    """Generate TradingAgents injection prompt with structured output requirement."""
    from common_features import compute_features, compute_signal_strength, FACTOR_META

    # Fetch data
    p1_path = os.path.join(SCRIPT_DIR, f"p1_ctx_{code}.txt")
    if os.path.exists(p1_path):
        with open(p1_path, "r", encoding="utf-8") as f:
            p1_content = f.read()
        # Append structured output requirement
        return p1_content + "\n" + INJECT_PROMPT.split("---")[1]

    # Generate inline
    from p1_factor_anchor import fetch_stock_data

    df = fetch_stock_data(code)
    if df is None or len(df) < 60:
        return f"[!] 无法获取 {code} 数据"

    klines = {code: df}
    X = compute_features(klines, min_days=60)
    factors = X.iloc[0].to_dict() if len(X) > 0 else {}
    signal = compute_signal_strength(factors)

    # Build factor table
    factor_lines = []
    for key in ["mom_5d", "mom_20d", "vol_10d", "dma_20d", "dma_60d",
                "rsi_14", "atr_n", "volr_5d", "trend_10d", "mdd_20d",
                "mfi_14", "adx_14", "macd_hist", "kdj_k", "bb_pct_b"]:
        if key in factors and factors[key] is not None:
            meta = FACTOR_META.get(key, (key,))
            factor_lines.append(f"  {meta[0]}({key}) = {factors[key]:+.4f}")

    bullish_lines = [f"  🟢 {FACTOR_META[k][0]}: {l} ({v:+.4f})"
                     for k, l, v in signal["bullish"]]
    bearish_lines = [f"  🔴 {FACTOR_META[k][0]}: {l} ({v:+.4f})"
                     for k, l, v in signal["bearish"]]

    return INJECT_PROMPT.format(
        signal_summary=signal["summary"],
        factor_table="\n".join(factor_lines),
        bullish_factors="\n".join(bullish_lines) if bullish_lines else "  (无)",
        bearish_factors="\n".join(bearish_lines) if bearish_lines else "  (无)",
    )


# ═══════════════════════════════════════════════════════════════
#  Journal management
# ═══════════════════════════════════════════════════════════════

def load_decisions() -> list:
    """Load all decisions from journal."""
    if os.path.exists(DECISIONS_FILE):
        with open(DECISIONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_decisions(decisions: list):
    """Save decisions to journal."""
    with open(DECISIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(decisions, f, ensure_ascii=False, indent=2)


def record_decision(code: str, file_path: str = None, **overrides) -> dict:
    """
    Record an LLM decision. Parses structured JSON from LLM output file,
    or creates entry from keyword arguments.
    """
    entry = generate_template(code)

    if file_path and os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Try to extract JSON block from LLM output
        import re
        json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                for key in ["signal", "confidence", "target_price",
                           "time_horizon_days", "bull_case", "bear_case",
                           "key_risks", "quant_factors_used", "verdict"]:
                    if key in parsed:
                        entry[key] = parsed[key]
            except json.JSONDecodeError:
                print("[!] JSON 解析失败，使用手动输入")

    # Apply overrides
    for key, val in overrides.items():
        if key in entry:
            entry[key] = val

    # Save
    decisions = load_decisions()
    # Update if same ID exists
    existing_idx = next((i for i, d in enumerate(decisions) if d["id"] == entry["id"]), None)
    if existing_idx is not None:
        decisions[existing_idx] = entry
    else:
        decisions.append(entry)

    save_decisions(decisions)
    print(f"[记录] {entry['id']} — {entry.get('signal','?')} "
          f"(confidence={entry.get('confidence','?')})")
    return entry


def review_decision(code: str, decision_id: str = None) -> dict | None:
    """
    Review a past decision: fetch current price and compute what happened.
    Mark was_correct based on signal vs actual outcome.
    """
    decisions = load_decisions()
    if not decisions:
        print("[!] 无决策记录")
        return None

    # Find the decision
    if decision_id:
        entry = next((d for d in decisions if d["id"] == decision_id), None)
    else:
        # Latest decision for this code
        entries = [d for d in decisions if d["code"] == code]
        if not entries:
            print(f"[!] {code} 无历史决策")
            return None
        # Pick most recent unreviewed
        unreviewed = [d for d in entries if d.get("was_correct") is None]
        entry = unreviewed[-1] if unreviewed else entries[-1]

    if entry is None:
        print(f"[!] 未找到决策")
        return None

    # Fetch current price
    try:
        import akshare as ak
        ed = datetime.now().strftime("%Y%m%d")
        sd = (datetime.now() - timedelta(days=5)).strftime("%Y%m%d")
        df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                start_date=sd, end_date=ed, adjust="qfq")
        current_price = float(df.iloc[-1]["收盘"]) if df is not None and len(df) > 0 else None
    except Exception:
        try:
            import akshare as ak
            prefix = ("sh" if code.startswith(("6","5")) else
                      "bj" if code.startswith(("8","4")) else "sz")
            ed = datetime.now().strftime("%Y%m%d")
            sd = (datetime.now() - timedelta(days=5)).strftime("%Y%m%d")
            df = ak.stock_zh_a_daily(symbol=f"{prefix}{code}",
                                     start_date=sd, end_date=ed, adjust="qfq")
            current_price = float(df.iloc[-1]["close"])
        except Exception:
            current_price = None

    if current_price is None:
        print("[!] 无法获取当前价格")
        return None

    analysis_price = entry.get("price_at_analysis", 0)
    signal = entry.get("signal", "HOLD")
    actual_return = (current_price - analysis_price) / analysis_price if analysis_price > 0 else 0

    # Determine correctness
    if signal == "BUY":
        entry["was_correct"] = actual_return > 0
    elif signal == "SELL":
        entry["was_correct"] = actual_return < 0
    else:  # HOLD
        entry["was_correct"] = abs(actual_return) < 0.05  # within ±5% is correct HOLD

    entry["exit_price"] = current_price
    entry["exit_date"] = datetime.now().strftime("%Y-%m-%d")
    entry["review_date"] = datetime.now().isoformat()
    entry["pnl_pct"] = round(actual_return * 100, 2)

    signal_icon = {"BUY": "📈", "SELL": "📉", "HOLD": "⏸️"}.get(signal, "❓")
    correct_icon = "✅" if entry["was_correct"] else "❌"

    print(f"\n{'='*50}")
    print(f"决策回看 — {entry['id']}")
    print(f"{'='*50}")
    print(f"  {signal_icon} {signal} (confidence: {entry.get('confidence','?')}/10)")
    print(f"  分析时价: ¥{analysis_price:.2f}")
    print(f"  当前价:   ¥{current_price:.2f}  ({actual_return:+.2%})")
    print(f"  结果:     {correct_icon} {'正确' if entry['was_correct'] else '错误'}")
    print(f"  经过天数: {(datetime.now() - datetime.strptime(entry['date'], '%Y-%m-%d')).days}")

    # Save updated entry
    existing_idx = next((i for i, d in enumerate(decisions) if d["id"] == entry["id"]), None)
    if existing_idx is not None:
        decisions[existing_idx] = entry
        save_decisions(decisions)

    return entry


def compute_stats() -> dict:
    """Compute aggregate statistics across all decisions."""
    decisions = load_decisions()
    if not decisions:
        return {"error": "无决策记录"}

    reviewed = [d for d in decisions if d.get("was_correct") is not None]
    total = len(decisions)
    reviewed_n = len(reviewed)

    # Overall accuracy
    correct = sum(1 for d in reviewed if d["was_correct"])
    accuracy = correct / reviewed_n if reviewed_n > 0 else 0

    # By signal
    by_signal = {}
    for signal in ["BUY", "SELL", "HOLD"]:
        subset = [d for d in reviewed if d.get("signal") == signal]
        if subset:
            correct_n = sum(1 for d in subset if d["was_correct"])
            avg_pnl = np.mean([d.get("pnl_pct", 0) for d in subset])
            by_signal[signal] = {
                "n": len(subset),
                "accuracy": round(correct_n / len(subset), 3),
                "avg_pnl_pct": round(float(avg_pnl), 2),
                "avg_confidence": round(np.mean([d.get("confidence", 5) for d in subset]), 1),
            }

    # By confidence level
    high_conf = [d for d in reviewed if d.get("confidence", 0) >= 7]
    low_conf = [d for d in reviewed if d.get("confidence", 0) <= 4]
    high_acc = sum(1 for d in high_conf if d["was_correct"]) / len(high_conf) if high_conf else 0
    low_acc = sum(1 for d in low_conf if d["was_correct"]) / len(low_conf) if low_conf else 0

    # Calibration: does confidence correlate with correctness?
    calib_data = [(d.get("confidence", 5), 1 if d["was_correct"] else 0)
                  for d in reviewed]
    if len(calib_data) >= 5:
        conf_vals = np.array([c[0] for c in calib_data])
        correct_vals = np.array([c[1] for c in calib_data])
        calib_corr = float(np.corrcoef(conf_vals, correct_vals)[0, 1])
    else:
        calib_corr = 0

    stats = {
        "total_decisions": total,
        "reviewed": reviewed_n,
        "pending": total - reviewed_n,
        "overall_accuracy": round(accuracy, 3),
        "by_signal": by_signal,
        "high_confidence_accuracy": round(high_acc, 3) if high_conf else None,
        "low_confidence_accuracy": round(low_acc, 3) if low_conf else None,
        "calibration_corr": round(calib_corr, 3),
        "last_updated": datetime.now().isoformat(),
    }

    # Save stats
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return stats


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P6 LLM 决策日志 & 可重复性追踪")
    parser.add_argument("--template", "-t", nargs="+", metavar=("CODE", "NAME"),
                        help="生成决策模板")
    parser.add_argument("--record", "-r", nargs=2, metavar=("CODE", "FILE"),
                        help="记录 LLM 决策: CODE LLM输出文件")
    parser.add_argument("--review", metavar="CODE", help="回看验证历史决策")
    parser.add_argument("--review-id", metavar="ID", help="回看指定决策ID")
    parser.add_argument("--stats", action="store_true", help="全局准确率统计")
    parser.add_argument("--inject", metavar="CODE", help="生成注入 TradingAgents 的结构化 prompt")
    parser.add_argument("--signal", choices=["BUY","HOLD","SELL"], help="手动填入信号")
    parser.add_argument("--confidence", type=int, choices=range(1,11), help="手动填入置信度")
    parser.add_argument("--target", type=float, help="手动填入目标价")
    args = parser.parse_args()

    if args.template:
        code, name = (args.template + [""])[:2]
        entry = generate_template(code, name)
        template_file = os.path.join(JOURNAL_DIR, f"template_{code}.json")
        with open(template_file, "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)
        print(f"模板 → {template_file}")

    elif args.record:
        code, file_path = args.record
        overrides = {}
        if args.signal:
            overrides["signal"] = args.signal
        if args.confidence:
            overrides["confidence"] = args.confidence
        if args.target:
            overrides["target_price"] = args.target
        record_decision(code, file_path, **overrides)

    elif args.review:
        review_decision(args.review, args.review_id)

    elif args.stats:
        stats = compute_stats()
        if "error" in stats:
            print(stats["error"])
        else:
            print(f"\n{'='*50}")
            print(f"P6 决策统计")
            print(f"{'='*50}")
            print(f"总决策: {stats['total_decisions']}  |  已回看: {stats['reviewed']}  |  待回看: {stats['pending']}")
            print(f"整体准确率: {stats['overall_accuracy']:.1%}")

            if stats["by_signal"]:
                print(f"\n按信号类型:")
                for sig, s in stats["by_signal"].items():
                    icon = {"BUY":"📈","SELL":"📉","HOLD":"⏸️"}.get(sig,"")
                    print(f"  {icon} {sig}: {s['n']}次, 准确率{s['accuracy']:.0%}, "
                          f"均PnL{s['avg_pnl_pct']:+.1f}%, 平均信心{s['avg_confidence']:.0f}/10")

            if stats["high_confidence_accuracy"] is not None:
                print(f"\n信心≥7 准确率: {stats['high_confidence_accuracy']:.1%}")
                print(f"信心≤4 准确率: {stats['low_confidence_accuracy']:.1%}")
                print(f"校准相关性: {stats['calibration_corr']:+.2f} "
                      f"({'✓LLM自我认知准确' if stats['calibration_corr']>0.3 else '⚠LLM信心与实际脱节'})")

    elif args.inject:
        print(generate_inject_prompt(args.inject))

    else:
        parser.print_help()
        # Quick status
        decisions = load_decisions()
        if decisions:
            reviewed = [d for d in decisions if d.get("was_correct") is not None]
            print(f"\n日志: {len(decisions)} 条决策, {len(reviewed)} 已回看")

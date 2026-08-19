"""
P4: 成本优化 & 分级筛选管线
============================
1. 因子缓存: 同一天不同股票复用计算
2. 信号分级: Top 5 → TradingAgents深度, 6-20 → 快速扫描
3. 批量分析: 一次 session 分析多只

用法：
  python p4_pipeline.py                    # 完整管线
  python p4_pipeline.py --top-deep 5       # 深度分析前5只
  python p4_pipeline.py --no-cache         # 跳过缓存
"""

import os, sys, json, argparse, time, hashlib, subprocess
import numpy as np, pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SCRIPT_DIR, "p4_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
#  Cache layer
# ═══════════════════════════════════════════════════════════════

def cache_key(prefix: str, *args) -> str:
    """Generate deterministic cache key."""
    raw = prefix + "|".join(str(a) for a in args)
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def cache_get(key: str) -> dict | None:
    path = os.path.join(CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        age = time.time() - os.path.getmtime(path)
        if age < 3600:  # 1 hour TTL
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def cache_set(key: str, data):
    path = os.path.join(CACHE_DIR, f"{key}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)


# ═══════════════════════════════════════════════════════════════
#  Cost estimation
# ═══════════════════════════════════════════════════════════════

def estimate_tradingagents_cost(n_stocks: int, debate_rounds: int = 1, risk_rounds: int = 1) -> dict:
    """
    Estimate API cost for TradingAgents analysis.
    Based on DeepSeek pricing and typical token usage per agent.
    """
    # Approximate tokens per agent per stock
    TOKENS = {
        "market_analyst": (1500, 800),      # (prompt, completion)
        "sentiment_analyst": (1200, 600),
        "bull_researcher": (1000, 500),
        "bear_researcher": (1000, 500),
        "research_manager": (800, 400),
        "trader": (600, 300),
        "risk_aggressive": (800, 400),
        "risk_conservative": (800, 400),
        "risk_neutral": (800, 400),
        "portfolio_manager": (600, 300),
    }

    # LLM pricing per 1M tokens — from provider registry
    try:
        from llm_config import get_llm_config
        llm = get_llm_config()
        PRICE_PROMPT, PRICE_COMPLETION = llm.get_pricing("deep_think")
    except ImportError:
        PRICE_PROMPT, PRICE_COMPLETION = 0.14, 0.28  # DeepSeek defaults

    total_prompt = 0
    total_completion = 0

    # Analysts: 2 per stock
    for agent in ["market_analyst", "sentiment_analyst"]:
        total_prompt += TOKENS[agent][0]
        total_completion += TOKENS[agent][1]

    # Research debate: bull + bear + manager (debate_rounds iterations)
    for agent in ["bull_researcher", "bear_researcher", "research_manager"]:
        total_prompt += TOKENS[agent][0] * debate_rounds
        total_completion += TOKENS[agent][1] * debate_rounds

    # Trader
    total_prompt += TOKENS["trader"][0]
    total_completion += TOKENS["trader"][1]

    # Risk debate: 3 analysts + manager (risk_rounds iterations)
    for agent in ["risk_aggressive", "risk_conservative", "risk_neutral", "portfolio_manager"]:
        total_prompt += TOKENS[agent][0] * risk_rounds
        total_completion += TOKENS[agent][1] * risk_rounds

    per_stock_prompt = total_prompt
    per_stock_completion = total_completion

    # Batch efficiency: 20% reduction for stocks 2+ (shared market context)
    batch_prompt = per_stock_prompt + per_stock_prompt * 0.8 * (n_stocks - 1)
    batch_completion = per_stock_completion + per_stock_completion * 0.8 * (n_stocks - 1)

    cost_per_stock = (per_stock_prompt / 1e6) * PRICE_PROMPT + (per_stock_completion / 1e6) * PRICE_COMPLETION
    batch_cost = (batch_prompt / 1e6) * PRICE_PROMPT + (batch_completion / 1e6) * PRICE_COMPLETION
    no_batch_cost = cost_per_stock * n_stocks

    return {
        "per_stock_tokens": per_stock_prompt + per_stock_completion,
        "per_stock_cost_usd": round(cost_per_stock, 4),
        "batch_cost_usd": round(batch_cost, 4),
        "no_batch_cost_usd": round(no_batch_cost, 4),
        "savings_pct": round((1 - batch_cost / no_batch_cost) * 100, 1) if n_stocks > 1 else 0,
    }


# ═══════════════════════════════════════════════════════════════
#  Signal tiering
# ═══════════════════════════════════════════════════════════════

def run_tiered_pipeline(top_n: int = 20, deep_cutoff: int = 5, use_cache: bool = True):
    """Run the full P4 pipeline with caching and signal tiering."""
    t0 = time.time()

    print("=" * 70)
    print("P4 分级筛选管线")
    print("=" * 70)

    # ── Step 1: Screen with P0 (realtime or cached) ──
    cache_k = cache_key("screener", datetime.now().strftime("%Y%m%d"), top_n)
    ranked = cache_get(cache_k) if use_cache else None

    if ranked is None:
        print("\n[Step 1] 运行 P0 实时筛选...", flush=True)
        t1 = time.time()

        # Import and run P0 screener
        sys.path.insert(0, SCRIPT_DIR)
        from p0_realtime_screener import fetch_csi300_realtime
        from common_features import compute_features
        import joblib

        klines, names = fetch_csi300_realtime()
        X = compute_features(klines, min_days=60)

        model_path = os.path.join(SCRIPT_DIR, "p0_model.pkl")
        imp_path = os.path.join(SCRIPT_DIR, "p0_imputer.pkl")

        if os.path.exists(model_path):
            model = joblib.load(model_path)
            imp = joblib.load(imp_path)
            X_imp = np.clip(imp.transform(X), -10, 10)
            scores = model.predict(X_imp)
            X["score"] = scores
        else:
            # Fallback: simple equal-weight
            score_cols = [c for c in X.columns if c in ("mom_5d", "mom_20d", "volr_5d", "rsi_14", "trend")]
            X["score"] = X[score_cols].fillna(0).mean(axis=1)

        ranked = X.sort_values("score", ascending=False)
        ranked["rank"] = range(1, len(ranked) + 1)
        ranked["name"] = [names.get(c, "") for c in ranked.index]

        # Cache for 1 hour
        if use_cache:
            cache_set(cache_k, {
                "ranked": ranked.to_dict(),
                "timestamp": datetime.now().isoformat(),
            })
        screen_time = time.time() - t1
    else:
        cached_timestamp = ranked["timestamp"]
        ranked = pd.DataFrame.from_dict(ranked["ranked"])
        screen_time = 0
        print(f"\n[Step 1] 使用缓存 ({cached_timestamp})", flush=True)

    total_stocks = len(ranked)
    print(f"  共 {total_stocks} 只股票排名完成  ({screen_time:.0f}s)", flush=True)

    # ── Step 2: Tiered filtering ──
    print(f"\n[Step 2] 信号分级...", flush=True)
    top = ranked.head(top_n)

    deep_analysis = top.head(deep_cutoff)
    quick_scan = top.iloc[deep_cutoff:]

    # Add factor context for deep analysis stocks
    print(f"\n{'─'*60}")
    print(f"🔬 深度分析 (TradingAgents) — Top {deep_cutoff}")
    print(f"{'─'*60}")
    for _, r in deep_analysis.iterrows():
        code = r.name if hasattr(r, 'name') else r.get("code", "")
        name = r.get("name", "")
        score = r.get("score", 0)
        mom5 = r.get("mom_5d", 0)
        rsi = r.get("rsi_14", 50)
        print(f"  #{r['rank']:.0f}  {code} {name:<10s}  score={score:+.4f}  "
              f"5d={mom5:+.1%}  RSI={rsi:.0f}")

    print(f"\n{'─'*60}")
    print(f"📋 快速扫描 (因子报告) — Rank {deep_cutoff+1}~{top_n}")
    print(f"{'─'*60}")
    for _, r in quick_scan.iterrows():
        code = r.name if hasattr(r, 'name') else r.get("code", "")
        name = r.get("name", "")
        mom5 = r.get("mom_5d", 0)
        rsi = r.get("rsi_14", 50)
        print(f"  #{r['rank']:.0f}  {code} {name:<10s}  5d={mom5:+.1%}  RSI={rsi:.0f}")

    # ── Step 3: Cost estimation ──
    print(f"\n{'─'*60}")
    print(f"💰 成本估算")
    print(f"{'─'*60}")

    cost = estimate_tradingagents_cost(deep_cutoff)
    print(f"  深度分析: {deep_cutoff} 只")
    print(f"  每只token: ~{cost['per_stock_tokens']:,}")
    print(f"  每只成本: ${cost['per_stock_cost_usd']:.4f}")
    print(f"  批量成本: ${cost['batch_cost_usd']:.4f}")
    print(f"  节省: {cost['savings_pct']:.0f}% (vs 逐个分析)")

    # Compare with running full analysis on all top_n
    cost_all = estimate_tradingagents_cost(top_n)
    tiered_savings = (cost_all['batch_cost_usd'] - cost['batch_cost_usd'])
    print(f"\n  分级筛选节省: ${tiered_savings:.4f} (vs 全部{top_n}只深度分析)")
    print(f"  分级策略: 深度{deep_cutoff}只 + 快速{top_n-deep_cutoff}只")

    # ── Step 4: TradingAgents integration hint ──
    print(f"\n{'─'*60}")
    print(f"▶ 下一步:")
    print(f"{'─'*60}")
    print(f"  对于深度分析池, 运行:")
    for _, r in deep_analysis.iterrows():
        code = r.name if hasattr(r, 'name') else r.get("code", "")
        ctx_file = os.path.join(SCRIPT_DIR, f"p1_ctx_{code}.txt")
        print(f"    python p1_factor_anchor.py {code} --inject -o {ctx_file}")
    print(f"  然后运行 TradingAgents 并注入量化上下文。")

    total_time = time.time() - t0
    print(f"\n管线总耗时: {total_time:.0f}s")
    if use_cache and screen_time == 0:
        print("  (筛选结果来自缓存, 跳过数据拉取)")

    return ranked, deep_analysis, quick_scan


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P4 成本优化分级管线")
    parser.add_argument("--top", "-n", type=int, default=20, help="总候选数")
    parser.add_argument("--top-deep", type=int, default=5, help="深度分析数")
    parser.add_argument("--no-cache", action="store_true", help="跳过缓存")
    parser.add_argument("--cost-only", action="store_true", help="仅估算成本")
    args = parser.parse_args()

    if args.cost_only:
        try:
            from llm_config import get_llm_config
            llm = get_llm_config()
            label = f"{llm.provider_name} {llm.deep_think_llm}"
        except ImportError:
            label = "DeepSeek v4-pro"
        print(f"TradingAgents API 成本估算 ({label}):")
        print()
        for n in [1, 3, 5, 10]:
            c = estimate_tradingagents_cost(n)
            print(f"  {n}只股票:  ${c['batch_cost_usd']:.4f} (节省{c['savings_pct']:.0f}% vs 逐个)")
    else:
        try:
            run_tiered_pipeline(top_n=args.top, deep_cutoff=args.top_deep,
                               use_cache=not args.no_cache)
        except KeyboardInterrupt:
            print("\n中断")

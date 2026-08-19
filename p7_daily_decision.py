"""
P7: 交互式日度决策流水线 (完整版)
=================================
5 阶段完整流程 + 缺口补齐:

  预检 → 模型健康检查 (P3 IC + rolling IC 监控)
  阶段1 → 量化选股 (P0 Top5 + 深度因子展示)
  阶段2 → 人工挑票
  阶段3 → 因子注入 + 成本估算 + LLM 决策 (P1+P6+P4)
  阶段4 → 开仓 & 仓位管理 (P2 Kelly + 行业风控)
  阶段5 → 持仓更新 & 风险评估
  终章 → 三条建议 (行情/个股/系统改进)

用法:
  python p7_daily_decision.py              # 完整交互模式
  python p7_daily_decision.py --code CODE   # 指定单票分析
"""

import os, sys, json, subprocess, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _proxy_bypass  # noqa — bypass Windows proxy
from datetime import datetime, timedelta
import numpy as np

# ─── 统一路径配置 (v4.0 · 委托到 quant.core) ───
from project_config import (
    PROJECT_ROOT, get_python, MODEL_PATH, IMPUTER_PATH,
    PORTFOLIO_STATE_PATH, P3_VALIDATION_PATH, P6_JOURNAL_DIR,
    TA_ENV_FILE, DATA_CACHE_DIR, ENSEMBLE_PATH,
)
from quant.core.calendar import is_market_hours  # v4.0: 统一交易日历
from quant.core.logging import get_logger
from quant.services import DecisionRecord, JournalService, PortfolioService  # v5.0: 统一服务层

logger = get_logger(__name__)

SCRIPT_DIR = str(PROJECT_ROOT)   # 向后兼容
PYTHON = get_python()            # 自动发现 venv Python


def data_mode_label(live: bool) -> str:
    return "🔴 盘中实时" if live else "🟢 缓存模式"

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass



def run(script_name: str, timeout: int = 300) -> str:
    """Run a Python script from the project root. `script_name` can be bare name or relative.

    Examples: run("data_engine.py --update"), run("p0_realtime_screener.py --top 5")

    v4.0: 移除 shell=True，使用 list 参数避免命令注入风险。
    """
    # Split script name from args
    parts = script_name.split(maxsplit=1)
    script_file = parts[0]
    script_args = parts[1].split() if len(parts) > 1 else []

    # Resolve script path: try project root first, then as-is
    script_path = os.path.join(SCRIPT_DIR, script_file)
    if not os.path.exists(script_path):
        script_path = script_file  # fallback: use as provided

    # v4.0: 安全子进程调用 (无 shell=True)
    cmd = [PYTHON, script_path] + script_args
    try:
        result = subprocess.run(
            cmd,
            cwd=SCRIPT_DIR,
            capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=timeout,
        )
        # v5.0: 检查返回码, 显式透出 stderr
        output = result.stdout
        if result.returncode != 0:
            output += f"\n[stderr] {result.stderr}" if result.stderr.strip() else ""
            logger.error("脚本失败: %s (rc=%s)\n%s", script_name, result.returncode, result.stderr[-2000:])
        return f"{output}\n[P7 subprocess rc={result.returncode}]"
    except subprocess.TimeoutExpired:
        logger.warning(f"脚本超时: {script_name} ({timeout}s)")
        return "[超时] [P7 subprocess rc=124]"
    except FileNotFoundError:
        logger.error(f"找不到 Python 解释器: {PYTHON}")
        return f"[错误: 找不到 Python: {PYTHON}] [P7 subprocess rc=127]"
    except Exception as e:
        logger.error(f"脚本执行失败: {script_name} — {e}")
        return f"[错误: {e}] [P7 subprocess rc=1]"


def parse_top_n(output: str, n: int = 5) -> list[dict]:
    """Parse P0 output to extract ranked stocks."""
    lines = output.split("\n")
    stocks = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if "实时排名" in stripped:
            in_table = True
            continue
        if in_table and stripped.startswith("---"):
            continue
        if in_table and stripped:
            parts = stripped.split()
            if len(parts) >= 4 and parts[0].replace(".", "").isdigit():
                try:
                    rank = int(float(parts[0]))
                    code = parts[1]
                    name = parts[2]
                    score = float(parts[3])
                    stocks.append({"rank": rank, "code": code, "name": name, "score": score})
                    if len(stocks) >= n:
                        break
                except (ValueError, IndexError):
                    pass
        if in_table and ("耗时" in stripped or ">>" in stripped):
            break
    return stocks


def stage_header(step: int, title: str):
    bar = "━" * 60
    print(f"\n{bar}\n  阶段 {step}: {title}\n{bar}")


def user_select(question: str, options: list[str] = None) -> str:
    """Ask user for input."""
    if options:
        print(f"\n{question}")
        for i, opt in enumerate(options, 1):
            print(f"  [{i}] {opt}")
        print(f"  [0] 跳过")
        while True:
            choice = input("  → 选择 (数字): ").strip()
            if choice == "0":
                return ""
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(options):
                    return options[idx]
            except ValueError:
                pass
            print("    无效，重试")
    else:
        return input(f"\n{question}\n  → ").strip()


def detect_regime() -> tuple:
    """Detect market regime. Returns (regime_str, label, multiplier)."""
    try:
        sys.path.insert(0, SCRIPT_DIR)
        from p2_risk_manager import detect_regime_from_cache
        r = detect_regime_from_cache()
    except Exception:
        r = "sideways"
    labels = {"bull": "🟢 牛市", "bear": "🔴 熊市", "sideways": "🟡 震荡"}
    mults = {"bull": 1.5, "sideways": 1.0, "bear": 0.40}
    return r, labels.get(r, r), mults.get(r, 0.75)


# ──────────────────────────────────────────────
#  缺口1: 模型健康检查
# ──────────────────────────────────────────────

def model_health_check() -> dict:
    """Quick model health check — reads P3 history + real-time 20-stock bootstrap."""
    result = {"warning": False, "messages": []}

    # 1. P3 history
    p3_file = str(P3_VALIDATION_PATH)
    if os.path.exists(p3_file):
        try:
            with open(p3_file, "r", encoding="utf-8") as f:
                p3 = json.load(f)
            mean_ic = p3.get("mean_ic", 0)
            n_windows = p3.get("n_windows", 0)
            results = p3.get("results", [])
            if len(results) >= 3:
                recent = [r["rank_ic"] for r in results[-3:]]
                trend = "↑" if recent[-1] > recent[0] else "↓" if recent[-1] < recent[0] else "→"
                result["messages"].append(
                    f"P3历史: mean_IC={mean_ic:+.3f} ({n_windows}窗) 最近3窗{recent} {trend}")
            else:
                result["messages"].append(f"P3历史: mean_IC={mean_ic:+.3f} ({n_windows}窗)")
        except Exception:
            pass

    # 2. Real-time 20-stock bootstrap
    try:
        from common_features import bootstrap_ic, compute_features
        from data_engine import load_cached_data
        import joblib

        model_path = str(MODEL_PATH)
        imp_path = str(IMPUTER_PATH)
        if os.path.exists(model_path) and os.path.exists(imp_path):
            model = joblib.load(model_path)
            imp = joblib.load(imp_path)
            klines = load_cached_data(min_days=80)
            sample = dict(list(klines.items())[:20])

            preds, actuals = [], []
            for code, df in sample.items():
                if len(df) < 66:
                    continue
                df = df.sort_values("date").reset_index(drop=True)
                window_df = df.iloc[-65:-5]
                future_ret = df.iloc[-1]["close"] / df.iloc[-6]["close"] - 1
                feats = compute_features({code: window_df}, min_days=60)
                if len(feats) == 0:
                    continue
                from common_features import FEATURE_COLUMNS
                avail = [c for c in FEATURE_COLUMNS if c in feats.columns]
                try:
                    X = np.clip(imp.transform(feats[avail].values), -10, 10)
                    preds.append(float(model.predict(X)[0]))
                    actuals.append(float(future_ret))
                except Exception:
                    pass

            if len(preds) >= 10:
                boot = bootstrap_ic(actuals, preds, n_boot=500)
                p_pos = boot["p_positive"]
                if p_pos > 0.90:
                    emoji, label = "🟢", "HEALTHY"
                elif p_pos > 0.70:
                    emoji, label = "🟡", "OK"
                elif p_pos > 0.50:
                    emoji, label = "🟠", "WEAK"
                else:
                    emoji, label = "🔴", "BROKEN"
                    result["warning"] = True

                result["messages"].append(
                    f"{emoji} 实时采样: IC={boot['mean']:+.3f} "
                    f"90%CI=[{boot['ci_5']:+.3f},{boot['ci_95']:+.3f}] "
                    f"P(IC>0)={p_pos:.0%} ({label}, n={len(preds)})")
                if label in ("WEAK", "BROKEN"):
                    result["messages"].append(
                        "⚠️ 建议: python p0_realtime_screener.py --train --optimize")
    except Exception:
        pass

    return result


# ──────────────────────────────────────────────
#  缺口2: 深度因子展示
# ──────────────────────────────────────────────

def deep_factor_snapshot(code: str, name: str = "") -> str:
    """Show condensed but deep factor report."""
    try:
        sys.path.insert(0, SCRIPT_DIR)
        from p1_factor_anchor import fetch_stock_data
        from common_features import (compute_features, compute_signal_strength,
                                      FACTOR_META, interpret_factor)

        df = fetch_stock_data(code, days=120)
        if df is None or len(df) < 60:
            return f"  {code}: 数据不足"

        klines = {code: df}
        X = compute_features(klines, min_days=60)
        if len(X) == 0:
            return f"  {code}: 无法计算因子"

        factors = X.iloc[0].to_dict()
        signal = compute_signal_strength(factors)
        price = float(df["close"].iloc[-1])

        lines = []
        lines.append(f"  {'─'*50}")
        box = "🟢" if signal["score"] > 0.25 else ("🔴" if signal["score"] < -0.25 else "🟡")
        lines.append(f"  {box} {code} {name}  ¥{price:.2f}  |  "
                      f"{signal['summary']}  (强度: {signal['score']:+.2f})")
        lines.append(f"  {'─'*50}")

        # Core factors with interpretation
        core_keys = ["mom_5d", "mom_20d", "rsi_14", "dma_20d", "dma_60d",
                     "volr_5d", "trend_10d", "mdd_20d", "atr_n",
                     "adx_14", "macd_hist", "mfi_14", "bb_pct_b"]
        for key in core_keys:
            if key not in factors or factors[key] is None or np.isnan(factors[key]):
                continue
            val = factors[key]
            name_disp = FACTOR_META.get(key, (key,))[0]
            interp = interpret_factor(key, val)
            lines.append(f"  {key:<14s} {name_disp:<8s} {val:>+8.4f}  → {interp}")

        # Bullish factors
        if signal["bullish"]:
            lines.append(f"\n  🟢 做多信号:")
            for k, label, v in signal["bullish"][:5]:
                lines.append(f"     {FACTOR_META.get(k,(k,))[0]}: {label}")

        # Bearish factors
        if signal["bearish"]:
            lines.append(f"  🔴 风险信号:")
            for k, label, v in signal["bearish"][:5]:
                lines.append(f"     {FACTOR_META.get(k,(k,))[0]}: {label}")

        return "\n".join(lines)
    except Exception as e:
        return f"  {code}: 因子计算异常 ({e})"


# ──────────────────────────────────────────────
#  缺口3: 成本估算
# ──────────────────────────────────────────────

def estimate_cost(n_stocks: int, debate_rounds: int = 1) -> str:
    """Quick API cost estimation — reads pricing from llm_config."""
    TOKENS_PER_STOCK = 13700  # market + sentiment + debate
    try:
        from llm_config import get_llm_config
        llm = get_llm_config()
        PRICE_PROMPT, PRICE_COMPLETION = llm.get_pricing("deep_think")
        provider_label = f"{llm.provider_name} {llm.deep_think_llm}"
    except ImportError:
        PRICE_PROMPT, PRICE_COMPLETION = 0.14, 0.28
        provider_label = "DeepSeek v4-pro"
    prompt_tokens = TOKENS_PER_STOCK * 0.6
    comp_tokens = TOKENS_PER_STOCK * 0.4
    per_stock_cost = (prompt_tokens / 1e6) * PRICE_PROMPT + (comp_tokens / 1e6) * PRICE_COMPLETION

    if n_stocks <= 1:
        return f"预计 API 费用: ~${per_stock_cost:.4f}/只 ({provider_label})"

    # Batch discount: 20% reduction for stocks 2+
    batch_total_prompt = prompt_tokens * (1 + 0.8 * (n_stocks - 1))
    batch_total_comp = comp_tokens * (1 + 0.8 * (n_stocks - 1))
    batch_total_cost = (batch_total_prompt / 1e6) * PRICE_PROMPT + (batch_total_comp / 1e6) * PRICE_COMPLETION
    batch_per_stock = batch_total_cost / n_stocks
    no_batch_total = per_stock_cost * n_stocks
    savings_pct = round((1 - batch_total_cost / no_batch_total) * 100)

    return (f"预计 API 费用: ~${batch_per_stock:.4f}/只, 共${batch_total_cost:.4f} "
            f"({provider_label}, vs 逐个分析节省~{savings_pct}%)")


def _model_version() -> str:
    """当前模型版本标识 (p0_model.pkl 的修改时间)。"""
    try:
        if os.path.exists(str(MODEL_PATH)):
            stamp = datetime.fromtimestamp(os.path.getmtime(str(MODEL_PATH)))
            return f"p0-{stamp.strftime('%Y%m%d')}"
    except Exception:
        pass
    return "unknown"


def build_decision_record(code: str, decision: dict, factor_context: str,
                          name: str = "") -> DecisionRecord:
    """分析阶段构建完整的 DecisionRecord 对象。

    同一对象在阶段 3 持久化, 并直接传给阶段 4 执行, 不再回读日志取价格。
    """
    today = datetime.now().strftime("%Y-%m-%d")
    record = DecisionRecord(
        code=code,
        date=today,
        signal=str(decision.get("signal", "HOLD")),
        confidence=int(decision.get("confidence", 5) or 5),
        current_price=float(decision.get("current_price", 0) or 0),
        buy_zone_low=float(decision.get("buy_zone_low", 0) or 0),
        buy_zone_high=float(decision.get("buy_zone_high", 0) or 0),
        stop_loss=float(decision.get("stop_loss", 0) or 0),
        take_profit=float(decision.get("take_profit", 0) or 0),
        take_profit_1=float(decision.get("take_profit_1", 0) or 0),
        take_profit_2=float(decision.get("take_profit_2", 0) or 0),
        buy_point=float(decision.get("buy_point", 0) or 0),
        rebound_trigger=float(decision.get("rebound_trigger", 0) or 0),
        model_version=_model_version(),
        data_as_of=today,
        id=f"{code}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        name=name,
        trend=str(decision.get("trend", "") or ""),
        strategy=str(decision.get("strategy", "") or ""),
        rationale=str(decision.get("rationale", "") or ""),
        verdict=str(decision.get("verdict", "") or ""),
        ta_decision=str(decision.get("ta_decision", "") or ""),
        was_correct=None,
        created_at=datetime.now().isoformat(timespec="seconds"),
    )
    # 因子快照: 结构化因子值 (服务层, 离线降级)
    try:
        from quant.services import FactorService
        report = FactorService().analyze(code, name=name)
        record.factor_snapshot = {
            factor.key: factor.value for factor in report.factors
        }
    except Exception as exc:
        logger.debug("factor snapshot unavailable for %s: %s", code, exc)
        record.factor_snapshot = {}
    return record


def generate_three_suggestions(regime: str, target_codes: list[str],
                                regime_label: str) -> list[str]:
    """Generate three post-run suggestions."""
    suggestions = []

    # Suggestion 1: Today's market conditions
    if regime == "bear":
        s1 = (
            f"📉 行情建议 (市场: {regime_label})：当前处于下跌趋势，核心策略是控制仓位、保护本金。"
            f"单票仓位建议不超过 10%，总仓位不超过 30%。"
            f"关注是否有护盘资金入场（银行/保险板块放量），以及成交量是否萎缩至地量水平——这可能预示底部。"
        )
    elif regime == "bull":
        s1 = (
            f"📈 行情建议 (市场: {regime_label})：上升趋势确认，可以适当增加仓位。"
            f"单票仓位可放宽至 20%，总仓位可到 60-70%。"
            f"注意跟踪领涨板块是否切换，以及成交量是否持续放大——缩量上涨是危险信号。"
        )
    else:
        s1 = (
            f"📊 行情建议 (市场: {regime_label})：震荡市是最容易出现假突破的阶段。"
            f"建议总仓位控制在 40-50%，买入后设紧止损（5%而非8%）。"
            f"关注布林带收窄后放量突破的方向，那往往是下一轮趋势的起点。"
        )

    # Suggestion 2: Stock-specific movement
    if target_codes:
        codes_str = "、".join(target_codes[:3])
        s2 = (
            f"🔍 个股建议 ({codes_str})：以上标的来自模型 Top 排名，"
            f"但模型只看技术面。建议额外关注：① 最近一周有无解禁/减持公告；"
            f"② 所属板块今日资金净流入/流出方向；"
            f"③ 财报披露日期（避免在财报前重仓）。"
        )
    else:
        s2 = (
            f"🔍 个股建议：今日未选出标的。可以关注现有持仓 002461 珠江啤酒（食品饮料，"
            f"消费复苏弹性）和 601838 成都银行（银行板块，低估值防御）。"
            f"如有破位信号应及时止损。"
        )

    # Suggestion 3: System improvement
    s3 = (
        f"🔧 系统改进方向："
        f"① 当前最短板是【交易执行】——没有券商API对接，下单靠手动，建议优先接入华泰/中信 API；"
        f"② 因子体系已完善——56因子（42技术+7基本面+7资金流向），后续可纳入【另类数据】（舆情/北向/两融）；"
        f"③ P6 决策日志已开始积累 LLM 准确率数据，持续 3-6 个月后可以做【LLM 质量审计】——"
        f"识别哪些市场状态下 AI 判断最准、最差。"
    )

    return [s1, s2, s3]


# ═══════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════

def auto_llm_decision(code: str, factor_context: str) -> dict | None:
    """
    TradingAgents 多智能体决策 + 技术面买卖点计算。
    1. build_trade_plan_snapshot: 基于 MA/ATR/支撑阻力算真实价位
    2. TradingAgentsGraph: 多头/空头辩论 + 风险评估
    3. 合并为结构化决策输出
    """
    import datetime as _dt

    # v5.0: 提前绑定分析日期, 避免技术面快照失败时 analysis_date 未绑定
    analysis_date = _dt.date.today().isoformat()

    # ── Step 1: 技术面买卖点 (确定性计算，不用 LLM) ──
    print(f"    [技术面] 计算买卖点 (MA/ATR/支撑阻力)...")
    snapshot = None
    ticker = code  # fallback: use raw code if conversion fails
    try:
        from tradingagents.dataflows.eastmoney import build_trade_plan_snapshot, is_a_share_symbol
        # Convert code to TradingAgents format: 601988 → 601988.SH
        if is_a_share_symbol(code):
            ticker = code
        else:
            if code.startswith("6") or code.startswith("5"):
                ticker = f"{code}.SH"
            elif code.startswith("8") or code.startswith("4"):
                ticker = f"{code}.BJ"
            else:
                ticker = f"{code}.SZ"
        snapshot = build_trade_plan_snapshot(ticker, analysis_date)
        quote = snapshot.get("quote", {})
        print(f"    [技术面] ✓ {snapshot.get('name','')} 最新价: ¥{snapshot['close']:.2f}")
    except Exception as e:
        print(f"    [技术面] ✗ 计算失败: {e}")

    # ── Step 2: TradingAgents 多智能体分析 ──
    print(f"    [TradingAgents] 启动 4 分析师辩论 (约3-5分钟)...")
    ta_decision = None
    ta_state = None
    try:
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        config = DEFAULT_CONFIG.copy()
        ta_results = str(PROJECT_ROOT / "TradingAgents-main" / "reports")
        ta_cache = str(DATA_CACHE_DIR)
        os.makedirs(ta_results, exist_ok=True)

        # Load LLM config from llm_config (multi-provider support)
        llm_config_available = False
        try:
            from llm_config import get_llm_config
            llm = get_llm_config()
            llm_config_available = True
            config.update({
                "llm_provider": llm.provider,
                "deep_think_llm": llm.deep_think_llm,
                "quick_think_llm": llm.quick_think_llm,
                "backend_url": llm.backend_url,
                "output_language": llm.output_language,
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 1,
                "results_dir": ta_results,
                "data_cache_dir": ta_cache,
            })
        except ImportError:
            # Fallback: read from env directly
            config.update({
                "llm_provider": os.environ.get("TRADINGAGENTS_LLM_PROVIDER", "deepseek"),
                "deep_think_llm": os.environ.get("TRADINGAGENTS_DEEP_THINK_LLM", "deepseek-v4-pro"),
                "quick_think_llm": os.environ.get("TRADINGAGENTS_QUICK_THINK_LLM", "deepseek-v4-flash"),
                "backend_url": os.environ.get("TRADINGAGENTS_LLM_BACKEND_URL", "https://api.deepseek.com"),
                "output_language": "Chinese",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 1,
                "results_dir": ta_results,
                "data_cache_dir": ta_cache,
            })

        # API key: llm_config auto-loads .env at import time.
        if llm_config_available:
            if llm.api_key_env and not os.environ.get(llm.api_key_env):
                print(f"    [提示] 未设置 {llm.api_key_env} 环境变量, 请检查 .env")
        else:
            # Legacy fallback: load DEEPSEEK_API_KEY from TradingAgents .env
            if not os.environ.get("DEEPSEEK_API_KEY") and TA_ENV_FILE.exists():
                try:
                    for line in open(str(TA_ENV_FILE), "r", encoding="utf-8"):
                        if line.startswith("DEEPSEEK_API_KEY="):
                            os.environ["DEEPSEEK_API_KEY"] = line.split("=", 1)[1].strip()
                            break
                except Exception:
                    pass

        # Full 4-analyst team: market, sentiment, news, fundamentals
        graph = TradingAgentsGraph(
            selected_analysts=["market", "social", "news", "fundamentals"],
            config=config, debug=False,
        )
        if snapshot:
            ticker_for_ta = ticker
        elif code.startswith("6") or code.startswith("5"):
            ticker_for_ta = code + ".SH"
        elif code.startswith("8") or code.startswith("4"):
            ticker_for_ta = code + ".BJ"
        else:
            ticker_for_ta = code + ".SZ"
        # Pass P1 factor context for quantitative anchoring
        ta_state, ta_decision = graph.propagate(
            ticker_for_ta, analysis_date,
            quantitative_context=factor_context,
        )
        print(f"    [TradingAgents] ✓ 分析完成 (4 analysts + debate)")
    except Exception as e:
        print(f"    [TradingAgents] ✗ 失败: {e}")
        # No Direct API fallback — TradingAgents is the only path
        print(f"    [提示] TradingAgents 分析失败，请检查 API 连接和配置")

    # ── Step 3: 合并输出 ──
    result = {"signal": "HOLD", "confidence": 5}

    # From snapshot: real buy/sell points
    if snapshot:
        # v5.0: 绝不允许零/负价格进入结果
        try:
            close = float(snapshot.get("close", 0) or 0)
        except (TypeError, ValueError):
            close = 0.0
        if close > 0:
            buy_zone = snapshot.get("buy_zone", (0, 0)) or (0, 0)
            stop_loss = snapshot.get("stop_loss", 0) or 0
            tp_zone = snapshot.get("take_profit_zone", (0, 0)) or (0, 0)
            rebound = snapshot.get("rebound_trigger", 0) or 0

            def _positive(value, fallback=0.0):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    return fallback
                return value if value > 0 else fallback

            try:
                buy_lo = _positive(buy_zone[0])
                buy_hi = _positive(buy_zone[1])
            except (TypeError, IndexError, KeyError):
                buy_lo = buy_hi = 0.0
            try:
                tp_lo = _positive(tp_zone[0])
                tp_hi = _positive(tp_zone[1])
            except (TypeError, IndexError, KeyError):
                tp_lo = tp_hi = 0.0
            stop_loss = _positive(stop_loss)
            rebound = _positive(rebound)

            result.update({
                "buy_point": round((buy_lo + buy_hi) / 2, 2) if buy_hi > 0 else close,
                "buy_zone_low": buy_lo,
                "buy_zone_high": buy_hi,
                "stop_loss": stop_loss,
                "take_profit": tp_hi if tp_hi > 0 else round(close * 1.10, 2),
                "take_profit_1": tp_lo,
                "take_profit_2": tp_hi,
                "rebound_trigger": rebound,
                "current_price": close,
                "trend": snapshot.get("trend", ""),
            })

    # From TradingAgents: signal + reasoning
    if ta_decision:
        # TradingAgents returns 5-level rating: Buy / Overweight / Hold / Underweight / Sell
        rating = str(ta_decision).strip()
        if rating in ("Buy", "Overweight"):
            result["signal"] = "BUY"
            result["confidence"] = 8 if rating == "Buy" else 6
        elif rating in ("Sell", "Underweight"):
            result["signal"] = "SELL"
            result["confidence"] = 8 if rating == "Sell" else 6
        else:
            # "Hold" or unrecognized
            result["signal"] = "HOLD"
            result["confidence"] = 5

        # Store the full TA state if available (for richer reporting)
        if ta_state:
            result["ta_market_report"] = ta_state.get("market_report", "")[:300]
            result["ta_sentiment_report"] = ta_state.get("sentiment_report", "")[:300]
            result["ta_news_report"] = ta_state.get("news_report", "")[:300]
            result["ta_fundamentals_report"] = ta_state.get("fundamentals_report", "")[:300]
        result["ta_decision"] = str(ta_decision)

    # From factor context: enhance signal
    if factor_context:
        if "偏多信号" in factor_context:
            if result["signal"] == "HOLD":
                result["signal"] = "BUY"
                result["confidence"] = 6
            result["confidence"] = min(10, result["confidence"] + 1)
        elif "偏空信号" in factor_context:
            if result["signal"] == "HOLD":
                result["signal"] = "SELL"
                result["confidence"] = 6
            result["confidence"] = min(10, result["confidence"] + 1)

    # Build strategy and rationale (v5.0: 只引用结果 dict, 避免未绑定局部变量)
    if snapshot:
        trend = snapshot.get("trend", "")
        buy_lo = result.get("buy_zone_low", 0)
        buy_hi = result.get("buy_zone_high", 0)
        stop_loss = result.get("stop_loss", 0)
        rebound = result.get("rebound_trigger", 0)
        tp1 = result.get("take_profit_1", 0)
        tp2 = result.get("take_profit_2", 0)
        if result["signal"] == "BUY":
            result["strategy"] = f"低吸区间 ¥{buy_lo:.2f}-{buy_hi:.2f}，站上 ¥{rebound:.2f} 加仓"
            result["rationale"] = f"{trend}；止损 ¥{stop_loss:.2f}，目标 ¥{tp1:.2f}-{tp2:.2f}"
        elif result["signal"] == "SELL":
            result["strategy"] = f"反弹至 ¥{rebound:.2f} 附近减仓"
            result["rationale"] = trend
        else:
            result["strategy"] = "观望，等待明确信号"
            result["rationale"] = trend

    return result


def main():
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║  P7 交互式日度决策 (完整版)                                     ║
║  {now}                                         ║
║                                                                  ║
║  预检→选股→挑票→因子→LLM→开仓→风控→三建议                      ║
╚══════════════════════════════════════════════════════════════════╝
""")

    # v5.0: 服务层 (决策日志原子持久化) + 本次会话的决策对象 (直接传给执行阶段)
    journal_service = JournalService()
    decision_records: dict[str, DecisionRecord] = {}

    # ════════════════════════════════════════════
    #  预检: 模型健康检查
    # ════════════════════════════════════════════
    print(f"\n{'─'*55}\n  预检: 模型健康检查\n{'─'*55}")

    health = model_health_check()
    for msg in health["messages"]:
        print(f"  {msg}")

    if health["warning"]:
        proceed = user_select("模型状态有警告，是否继续？", ["继续（我已知晓风险）", "退出，先去重训模型"])
        if "退出" in proceed:
            print("\n[退出] 建议运行: python p0_realtime_screener.py --train --optimize")
            return

    # ════════════════════════════════════════════
    #  阶段 1: 选股
    # ════════════════════════════════════════════
    stage_header(1, "量化选股 (42因子 + LightGBM 排序)")

    # Market regime
    regime, regime_label, regime_mult = detect_regime()
    live_mode = is_market_hours()
    print(f"\n  市场状态: {regime_label}  |  仓位系数: {regime_mult}×")
    print(f"  数据模式: {data_mode_label(live_mode)}")

    # Run P0: 盘中先刷新缓存再选股，盘前/盘后直接用缓存
    if live_mode:
        print(f"\n  [数据] 盘中模式 — 拉取最新行情...")
        run("data_engine.py --update", timeout=300)
        print(f"  [P0] 基于最新数据扫描...")
        output = run("p0_realtime_screener.py --top 5 --use-cache", timeout=60)
    else:
        print(f"\n  [P0] 从缓存扫描 300 只 CSI300...")
        output = run("p0_realtime_screener.py --top 5 --use-cache", timeout=60)
    if "ProxyError" in output or "RemoteDisconnected" in output:
        print("  [重试] 网络波动...")
        time.sleep(2)
        output = run("p0_realtime_screener.py --top 5 --use-cache")

    stocks = parse_top_n(output, n=5)
    if not stocks:
        print("  [X] 选股失败，请手动: python p7_daily_decision.py --code <CODE>")
        return

    # Display ranking
    print(f"\n  {'#':<4} {'Code':<10} {'Name':<10} {'Score':>8}")
    print(f"  {'─'*35}")
    for s in stocks:
        print(f"  {s['rank']:<4} {s['code']:<10} {s['name']:<10} {s['score']:>+8.4f}")

    # ── 缺口2: 深度因子展示 ──
    print(f"\n  [深度因子快照]")
    for s in stocks:
        snapshot = deep_factor_snapshot(s["code"], s["name"])
        print(snapshot)
        time.sleep(0.5)

    # ════════════════════════════════════════════
    #  阶段 2: 人工挑票
    # ════════════════════════════════════════════
    stage_header(2, "挑选分析目标")

    print(f"  输入序号选择 (如 1,3 或 1-3 或 all):")
    for s in stocks:
        print(f"    [{s['rank']}] {s['code']} {s['name']}  score={s['score']:+.4f}")
    print(f"    [0] 跳过，只看持仓")

    choice = input(f"  → ").strip().lower()

    target_codes = []
    if choice == "0" or choice == "":
        print("  跳过选股，仅检查持仓")
    elif choice == "all":
        target_codes = [s["code"] for s in stocks]
    else:
        # Parse: "1,3" or "1-3" or "1 2 3"
        indices = set()
        for part in choice.replace(",", " ").replace("-", " ").split():
            try:
                idx = int(part)
                if 1 <= idx <= len(stocks):
                    indices.add(idx)
            except ValueError:
                pass
        target_codes = [stocks[i-1]["code"] for i in sorted(indices)]

    if target_codes:
        print(f"  已选: {', '.join(target_codes)}")

    # ════════════════════════════════════════════
    #  阶段 3: 因子注入 + 成本 + LLM
    # ════════════════════════════════════════════
    for code in target_codes:
        stage_header(3, f"因子注入 & LLM决策 — {code}")

        # 3a. P1 factor anchoring
        print(f"\n  [P1] 因子锚定...")
        run(f"p1_factor_anchor.py {code} --inject -o p1_ctx_{code}.txt", timeout=120)
        ctx_file = os.path.join(SCRIPT_DIR, f"p1_ctx_{code}.txt")

        if not os.path.exists(ctx_file):
            print(f"  [X] 因子锚定失败")
            continue

        with open(ctx_file, "r", encoding="utf-8") as f:
            factor_context = f.read()

        print(f"  ✓ 因子上下文已生成 ({len(factor_context)} 字符)")

        # ── 缺口3: 成本估算 ──
        print(f"\n  [P4] 成本估算: {estimate_cost(len(target_codes))}")

        # 3b. Auto LLM — call DeepSeek API directly
        print(f"\n  [LLM] 自动调用 DeepSeek API 分析中...")
        decision = auto_llm_decision(code, factor_context)

        if decision:
            signal = decision.get("signal", "HOLD")
            confidence = decision.get("confidence", 5)
            cur_px = decision.get("current_price", 0)
            buy_lo = decision.get("buy_zone_low", 0)
            buy_hi = decision.get("buy_zone_high", 0)
            buy_pt = decision.get("buy_point", 0)
            stop_loss = decision.get("stop_loss", 0)
            tp1 = decision.get("take_profit_1", 0)
            tp2 = decision.get("take_profit_2", 0)
            rebound = decision.get("rebound_trigger", 0)
            trend = decision.get("trend", "")
            strategy = decision.get("strategy", "")
            rationale = decision.get("rationale", "")
            ta_text = decision.get("ta_decision", "")

            sig_icon = {"BUY": "🟢 买入", "SELL": "🔴 卖出", "HOLD": "🟡 观望"}.get(signal, signal)
            conf_bar = "█" * confidence + "░" * (10 - confidence)

            print(f"\n  {'═'*56}")
            print(f"  📋 {code} 决策报告 (TradingAgents + 量化因子)")
            print(f"  {'═'*56}")
            print(f"  信号: {sig_icon}  |  置信度: [{conf_bar}] {confidence}/10")
            print(f"  当前价: ¥{cur_px:.2f}")

            if buy_lo > 0:
                print(f"  {'─'*56}")
                print(f"  🎯 低吸区间:   ¥{buy_lo:.2f} — ¥{buy_hi:.2f}")
                print(f"  📈 转强触发价: ¥{rebound:.2f}  (站上后加仓)")
                print(f"  🛑 止损价:     ¥{stop_loss:.2f}  ({(stop_loss/cur_px-1)*100:+.1f}%)")
                print(f"  💰 止盈区间:   ¥{tp1:.2f} — ¥{tp2:.2f}")
                rr = abs(tp1 - buy_pt) / abs(buy_pt - stop_loss) if abs(buy_pt - stop_loss) > 0 else 0
                print(f"  📊 盈亏比:     {rr:.1f}:1")

            if trend:
                print(f"  {'─'*56}")
                print(f"  📊 趋势: {trend}")
            if strategy:
                print(f"  📝 策略: {strategy}")
            if rationale:
                print(f"  💡 依据: {rationale}")

            if ta_text:
                print(f"  {'─'*56}")
                print(f"  🤖 TradingAgents 分析:")
                for line in ta_text[:400].split("\n"):
                    if line.strip():
                        print(f"     {line.strip()}")
            print(f"  {'═'*56}")
        else:
            print(f"\n  [X] LLM 调用失败，手动输入")
            signal = input("  Signal (BUY/HOLD/SELL): ").strip().upper()
            confidence = input("  Confidence (1-10): ").strip()
            try:
                confidence = int(confidence)
            except ValueError:
                confidence = 5
            decision = {"signal": signal, "confidence": confidence, "verdict": ""}

        # 3c. 构建完整 DecisionRecord (含价格/买卖点/因子快照), 原子持久化 (v5.0)
        signal = decision.get("signal", "HOLD")
        confidence = decision.get("confidence", 5)
        if signal in ("BUY", "HOLD", "SELL"):
            name = next((s["name"] for s in stocks if s["code"] == code), "")
            record = build_decision_record(code, decision, factor_context, name=name)
            try:
                journal_service.record(record)
                decision_records[code] = record
                print(f"  ✅ 已记录: {record.id} — {record.signal} "
                      f"(conf={record.confidence}, 价=¥{record.current_price:.2f})")
            except Exception as e:
                print(f"  [!] 记录失败: {e}")

    # ════════════════════════════════════════════
    #  阶段 4: 开仓 / 调仓
    # ════════════════════════════════════════════
    stage_header(4, "开仓 & 调仓")

    # 4a. 持仓管理 — 先处理卖出
    from p2_risk_manager import RiskManager
    rm = RiskManager()
    if rm.state.positions:
        print(f"\n  📦 当前持仓:")
        pos_list = list(rm.state.positions.items())
        for i, (c, p) in enumerate(pos_list, 1):
            pnl = p.unrealized_pnl_pct
            emoji = "🟢" if pnl >= 0 else "🔴"
            print(f"    [{i}] {c} {p.name:<8s} ¥{p.current_price:.2f}  {emoji}{pnl:+.1%}")

        sell_choice = user_select("要卖出哪些？(输入序号，0=不卖)", 
                                  [f"{c} {p.name} ({p.unrealized_pnl_pct:+.1%})" for c, p in pos_list])
        if sell_choice:
            sell_code = sell_choice.split()[0]
            sell_price_str = input("  实际成交价（必填）: ").strip()
            sell_shares_str = input("  实际成交股数（必填，100股整数倍）: ").strip()
            if not sell_price_str or not sell_shares_str:
                print("  [拒绝] 未提供完整成交信息，不登记卖出")
            else:
                rm.sell_partial(
                    sell_code, float(sell_price_str), int(sell_shares_str)
                )

    # 4b. 新开仓 — 只处理 LLM=BUY 的 (v5.0: 使用内存中的 DecisionRecord, 不再回读日志)
    buy_codes = [
        (code, record)
        for code, record in decision_records.items()
        if record.signal == "BUY"
    ]

    if not buy_codes:
        print(f"\n  ℹ️  LLM 未给出 BUY 信号，跳过开仓")
    else:
        for code, record in buy_codes:
            # v5.0: 绝不允许零/负价格流入仓位建议
            if not record.has_valid_price():
                print(f"\n  🎯 {code} 开仓")
                print(f"  [X] 无有效价格 (current=¥{record.current_price:.2f}, "
                      f"buy_point=¥{record.buy_point:.2f}), 跳过开仓建议")
                continue

            entry_px = record.suggested_entry_price()
            print(f"\n  🎯 {code} 开仓")
            rank_idx = target_codes.index(code) if code in target_codes else 0
            score_pct = max(50, 100 - rank_idx * 5)

            # 服务层仓位建议 (进程内, 不解析子进程输出)
            try:
                from quant.services import PortfolioService
                sizing = PortfolioService().suggest_size(
                    code=code,
                    entry_price=entry_px,
                    model_score_percentile=score_pct,
                    market_regime=regime,
                )
            except Exception as exc:
                print(f"  [!] 仓位建议失败: {exc}")
                sizing = None

            kelly_shares = "?"
            kelly_pct = "?"
            blocked_reason = ""
            if sizing:
                kelly_shares = str(sizing.get("suggested_shares", "?"))
                kelly_pct = f"{sizing.get('suggested_pct', '?')}%"
                blocked_reason = sizing.get("block_reason", "")
                if sizing.get("blocked"):
                    kelly_shares = "0"

            print(f"  当前价: ¥{record.current_price:.2f}  |  低吸: ¥{record.buy_point:.2f}")
            print(f"  止损: ¥{record.stop_loss:.2f}  |  止盈: ¥{record.take_profit_1:.2f}")
            print(f"  Kelly建议: {kelly_pct} / {kelly_shares}股"
                  + (f"  [禁止: {blocked_reason}]" if blocked_reason else ""))

            action = user_select("操作:", [
                f"买入 (建议{kelly_shares}股 @ ¥{entry_px:.2f})",
                "输入自定义股数",
                "跳过",
            ])
            if action and "跳过" not in action:
                if "自定义" in action:
                    shares = input("  股数: ").strip()
                else:
                    shares = str(kelly_shares).replace("股", "").strip()
                try:
                    shares = int(shares)
                except ValueError:
                    shares = 0
                # v5.0: 进程内开仓, 价格守卫 (正数)
                if entry_px <= 0 or shares <= 0:
                    print(f"  [X] 无效开仓参数 (价格¥{entry_px:.2f}, 股数{shares}), 已跳过")
                    continue
                from p2_risk_manager import RiskManager
                rm = RiskManager()
                if rm.add_position(code, entry_px, shares, record.name):
                    print(f"  ✅ 已开仓 {code} {shares}股 @ ¥{entry_px:.2f}")
                else:
                    print(f"  [X] 开仓被风控拒绝")

    # ════════════════════════════════════════════
    #  阶段 5: 风控更新
    # ════════════════════════════════════════════
    stage_header(5, "持仓更新 & 风险评估")

    print("\n  [P2] 更新行情 + 检查止损...")
    portfolio_service = PortfolioService()
    try:
        # v5.0: 进程内更新 (网络行情; 失败时降级为现有快照)
        snapshot = portfolio_service.update_prices()
    except Exception as exc:
        print(f"  [!] 行情更新失败: {exc} (使用本地快照)")
        snapshot = portfolio_service.snapshot()

    alerts = 0
    for pos in snapshot.positions:
        pnl = pos.unrealized_pnl_pct
        print(f"  {pos.code} {pos.name:<8s} 成本: ¥{pos.entry_price:.2f} → 现价: ¥{pos.current_price:.2f}  ({pnl:+.1%})")
        if pos.risk_signals:
            alerts += 1
            for signal_text in pos.risk_signals:
                print(f"    ⚠️  {signal_text}")

    # 行业集中度 (结构化快照, 不解析文本)
    sector_data = dict(snapshot.sector_exposure)
    if sector_data:
        max_sec = max(sector_data, key=sector_data.get)
        max_pct = sector_data[max_sec]
        print(f"\n  最大行业敞口: {max_sec} {max_pct:.1f}%")
        if max_pct > 40:
            print(f"  ⚠️ {max_sec}行业超过40%上限!")
        # Detect hidden correlation (e.g., 银行+证券=金融)
        finance_pct = sum(v for k, v in sector_data.items()
                          if k in ("银行", "证券", "保险", "多元金融"))
        if finance_pct > 50:
            print(f"  ⚠️ 金融行业合计敞口 {finance_pct:.1f}% (银行+证券+保险)")

    print(f"\n  投资组合汇总: 总市值 ¥{snapshot.total_market_value:,.0f}  |  "
          f"浮动盈亏 ¥{snapshot.unrealized_pnl:+,.0f}  |  "
          f"当前净值 ¥{snapshot.net_value:,.0f}  |  "
          f"回撤 {snapshot.drawdown_pct:+.1%}")

    if alerts > 0:
        print(f"\n  ⚠️ {alerts} 条风控告警 — 请立即处理")
    else:
        print(f"\n  🟢 风控正常")

    # ════════════════════════════════════════════
    #  终章: 三条建议
    # ════════════════════════════════════════════
    print(f"\n{'═'*60}")
    print(f"  P7 日度决策完成 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'═'*60}")

    suggestions = generate_three_suggestions(regime, target_codes, regime_label)
    print(f"\n  ┌{'─'*56}┐")
    print(f"  │  今日三条建议{' '*42}│")
    print(f"  ├{'─'*56}┤")
    for i, s in enumerate(suggestions, 1):
        # Word wrap at 54 chars
        words = s.split()
        line = f"  │ {i}. "
        for w in words:
            if len(line) + len(w) + 1 > 58:
                print(f"{line}{' '*(58-len(line))}│")
                line = f"  │    {w}"
            else:
                line += f" {w}" if line.endswith(".") or line.endswith(":") else f"{w}" if line.endswith(".") else f" {w}"
        print(f"{line}{' '*(58-len(line))}│")
    print(f"  └{'─'*56}┘")

    # Quick summary
    print(f"""
  市场: {regime_label}  |  分析: {len(target_codes)}只  |  风控: {'🟢正常' if alerts==0 else f'⚠️{alerts}告警'}
  {'─'*45}
  下次运行: python p7_daily_decision.py
  盘中监控: python p5_live_monitor.py --interval 60
  决策统计: python p6_decision_journal.py --stats
""")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n[中断] — {datetime.now().strftime('%H:%M:%S')}")
    except Exception as e:
        print(f"\n[错误] {e}")
        import traceback
        traceback.print_exc()

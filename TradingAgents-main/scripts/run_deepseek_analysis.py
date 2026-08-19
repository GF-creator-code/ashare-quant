from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.dataflows.eastmoney import build_trade_plan_snapshot, is_a_share_symbol
from tradingagents.graph.trading_graph import TradingAgentsGraph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a DeepSeek-backed TradingAgents analysis.")
    parser.add_argument("--ticker", default="SPY", help="Ticker to analyze, for example SPY or 0700.HK.")
    parser.add_argument(
        "--date",
        default=dt.date.today().isoformat(),
        help="Analysis date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--analysts",
        default="market",
        help="Comma-separated analysts: market,social,news,fundamentals.",
    )
    parser.add_argument("--asset-type", default="stock", choices=["stock", "crypto"])
    parser.add_argument(
        "--data-vendor",
        default=None,
        help="Override all data categories, for example eastmoney, yfinance, or alpha_vantage.",
    )
    return parser.parse_args()


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _excerpt(value: str, limit: int = 900) -> str:
    text = (value or "").strip()
    if not text:
        return "无"
    text = "\n".join(line.rstrip() for line in text.splitlines() if line.strip())
    return text if len(text) <= limit else text[:limit].rstrip() + "\n..."


def _write_a_share_summary(
    final_state: dict,
    decision: str,
    ticker: str,
    analysis_date: str,
    results_dir: Path,
) -> Path | None:
    if not is_a_share_symbol(ticker):
        return None

    snapshot = build_trade_plan_snapshot(ticker, analysis_date)
    quote = snapshot["quote"]
    output_dir = results_dir / ticker.upper() / "TradingAgentsStrategy_logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"a_share_summary_{analysis_date}.md"

    investment = final_state.get("investment_debate_state", {})
    risk = final_state.get("risk_debate_state", {})

    lines = [
        f"# A股分析摘要：{snapshot['name']} ({ticker.upper()})",
        "",
        "## 数据截止时间",
        f"- 分析日期参数：{analysis_date}",
        f"- 最新K线截止：{snapshot['latest_bar_date']} 收盘",
        f"- 东方财富快照时间：{quote.get('quote_time') or 'N/A'}",
        f"- 本地抓取时间：{quote.get('retrieved_at')}",
        "",
        "说明：东方财富公开行情不是交易所逐笔实时源。交易时间内可接近最新快照，盘后以当日收盘数据为准；非交易日沿用最近一个交易日。",
        "",
        "## 今日/最近交易日趋势",
        f"- 最新价/收盘参考：{_fmt(quote.get('last') or snapshot['close'])}",
        f"- 涨跌幅：{_fmt(quote.get('change_pct'))}%",
        f"- 当日区间：{_fmt(quote.get('low'))} - {_fmt(quote.get('high'))}",
        f"- 换手率：{_fmt(quote.get('turnover_pct'))}%",
        f"- 趋势判断：{snapshot['trend']}",
        f"- MA5/MA10/MA20/MA60：{_fmt(snapshot['ma5'])} / {_fmt(snapshot['ma10'])} / {_fmt(snapshot['ma20'])} / {_fmt(snapshot['ma60'])}",
        f"- RSI：{_fmt(snapshot['rsi'])}",
        f"- MACD/DIF/Signal/Hist：{_fmt(snapshot['macd'], 4)} / {_fmt(snapshot['macds'], 4)} / {_fmt(snapshot['macdh'], 4)}",
        "",
        "## 参考买卖点",
        f"- 低吸观察区：{_fmt(snapshot['buy_zone'][0])} - {_fmt(snapshot['buy_zone'][1])}",
        f"- 右侧转强触发价：收盘重新站上 {_fmt(snapshot['rebound_trigger'])} 后再考虑加仓",
        f"- 风险止损位：跌破 {_fmt(snapshot['stop_loss'])} 且不能快速收回，降低仓位",
        f"- 分批止盈/减仓区：{_fmt(snapshot['take_profit_zone'][0])} - {_fmt(snapshot['take_profit_zone'][1])}",
        "",
        "这些价位是基于最近K线、均线、ATR和阶段高低点计算的交易参考，不是保证成交或收益的价格。",
        "",
        "## Agent最终结论",
        _excerpt(decision, 1400),
        "",
        "## 情绪/社交分析报告",
        _excerpt(final_state.get("sentiment_report", ""), 1400),
        "",
        "## 大致辩论过程",
        "",
        "### 多头研究员",
        _excerpt(investment.get("bull_history", ""), 1000),
        "",
        "### 空头研究员",
        _excerpt(investment.get("bear_history", ""), 1000),
        "",
        "### 研究经理裁决",
        _excerpt(investment.get("judge_decision", ""), 1000),
        "",
        "### 激进风险观点",
        _excerpt(risk.get("aggressive_history", ""), 800),
        "",
        "### 保守风险观点",
        _excerpt(risk.get("conservative_history", ""), 800),
        "",
        "### 中性风险观点",
        _excerpt(risk.get("neutral_history", ""), 800),
        "",
        "### 组合经理最终裁决",
        _excerpt(risk.get("judge_decision", final_state.get("final_trade_decision", "")), 1000),
        "",
    ]

    output_file.write_text("\n".join(lines), encoding="utf-8")
    return output_file


def main() -> int:
    args = parse_args()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("DEEPSEEK_API_KEY is missing. Add it to .env or set it in the shell first.")
        return 2

    started_at = dt.datetime.now()
    analysts = [item.strip() for item in args.analysts.split(",") if item.strip()]
    config = DEFAULT_CONFIG.copy()
    config.update(
        {
            "llm_provider": "deepseek",
            "deep_think_llm": os.environ.get(
                "TRADINGAGENTS_DEEP_THINK_LLM", "deepseek-reasoner"
            ),
            "quick_think_llm": os.environ.get(
                "TRADINGAGENTS_QUICK_THINK_LLM", "deepseek-chat"
            ),
            "backend_url": os.environ.get(
                "TRADINGAGENTS_LLM_BACKEND_URL", "https://api.deepseek.com"
            ),
            "output_language": os.environ.get("TRADINGAGENTS_OUTPUT_LANGUAGE", "Chinese"),
            "max_debate_rounds": int(os.environ.get("TRADINGAGENTS_MAX_DEBATE_ROUNDS", "1")),
            "max_risk_discuss_rounds": int(os.environ.get("TRADINGAGENTS_MAX_RISK_ROUNDS", "1")),
        }
    )
    if args.data_vendor:
        config["data_vendors"] = {
            "core_stock_apis": args.data_vendor,
            "technical_indicators": args.data_vendor,
            "fundamental_data": args.data_vendor,
            "news_data": args.data_vendor,
        }

    ticker = args.ticker.upper()
    print(
        f"[{started_at:%H:%M:%S}] Starting TradingAgents: "
        f"ticker={ticker}, date={args.date}, analysts={','.join(analysts)}, "
        f"provider=deepseek, data_vendor={config['data_vendors'].get('core_stock_apis')}",
        flush=True,
    )
    print(
        f"[{dt.datetime.now():%H:%M:%S}] Building agent graph. "
        "The analysis can take several minutes because each analyst and debate role calls the LLM.",
        flush=True,
    )
    graph = TradingAgentsGraph(selected_analysts=analysts, config=config, debug=False)
    print(f"[{dt.datetime.now():%H:%M:%S}] Running analysis. Waiting for DeepSeek and data tools...", flush=True)
    final_state, decision = graph.propagate(ticker, args.date, asset_type=args.asset_type)
    print(f"[{dt.datetime.now():%H:%M:%S}] Analysis finished. Writing reports...", flush=True)
    print("\nFinal decision:\n")
    print(decision)
    print("\nLogs directory:")
    results_dir = Path(config["results_dir"]).resolve()
    print(results_dir)
    if (args.data_vendor or "").lower() == "eastmoney" or config["data_vendors"].get("core_stock_apis") == "eastmoney":
        summary = _write_a_share_summary(final_state, decision, ticker, args.date, results_dir)
        if summary:
            print("\nA-share summary report:")
            print(summary)
    elapsed = dt.datetime.now() - started_at
    print(f"\n[{dt.datetime.now():%H:%M:%S}] Done. Elapsed: {elapsed}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

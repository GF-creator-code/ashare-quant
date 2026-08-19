"""Report generation for backtest results.

Outputs console-formatted tables and Markdown reports.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional
from pathlib import Path


def _fmt_pct(value: Optional[float], default: str = "—") -> str:
    if value is None:
        return default
    return f"{value:+.2f}%"


def _fmt_ratio(value: Optional[float], default: str = "—") -> str:
    if value is None:
        return default
    return f"{value:.2f}"


def _fmt_int(value: int, default: str = "—") -> str:
    return str(value) if value else default


def console_summary(results: list, title: str = "Backtest Results") -> str:
    """Generate a console-formatted summary table.

    Args:
        results: List of BacktestResult objects
        title: Header for the report

    Returns:
        Multi-line string suitable for terminal output
    """
    if not results:
        return "No results to display."

    lines = []
    sep = "=" * 90
    lines.append(sep)
    lines.append(f"  {title}")
    lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(sep)
    lines.append("")

    # Per-result tables
    for i, r in enumerate(results):
        lines.append(f"--- {r.ticker or f'Run #{i+1}'} | {r.strategy_name} ---")
        lines.append(f"  Period: {r.start_date} → {r.end_date}")
        lines.append("")

        # Key metrics in a compact grid
        rows = [
            ("Initial Cash", f"{r.initial_cash:,.0f} CNY"),
            ("Final Value", f"{r.final_value:,.0f} CNY"),
            ("Total Return", _fmt_pct(r.total_return_pct)),
            ("CAGR", _fmt_pct(r.cagr_pct)),
            ("Annual Volatility", _fmt_pct(r.annual_volatility_pct)),
            ("Sharpe Ratio", _fmt_ratio(r.sharpe_ratio)),
            ("Max Drawdown", _fmt_pct(r.max_drawdown_pct)),
            ("Max DD Duration", f"{r.max_drawdown_days} days"),
            ("Calmar Ratio", _fmt_ratio(r.calmar_ratio)),
            ("", ""),
            ("Total Trades", _fmt_int(r.total_trades)),
            ("Win Rate", _fmt_pct(r.win_rate_pct)),
            ("Profit Factor", _fmt_ratio(r.profit_factor)),
            ("Avg Win / Avg Loss", f"{_fmt_pct(r.avg_win_pct)} / {_fmt_pct(r.avg_loss_pct)}"),
            ("Avg Holding Days", f"{r.avg_holding_days:.1f}"),
        ]

        if r.benchmark_return_pct is not None:
            rows.append(("", ""))
            rows.append(("Benchmark Return", _fmt_pct(r.benchmark_return_pct)))
            rows.append(("Alpha", _fmt_pct(r.alpha_pct)))

        col_w = max(len(k) for k, _ in rows) + 2
        for label, value in rows:
            if not label:
                lines.append("")
            else:
                lines.append(f"  {label:<{col_w}} {value}")

        if r.errors:
            lines.append("")
            lines.append("  Warnings:")
            for err in r.errors:
                lines.append(f"    ! {err}")

        lines.append("")

    lines.append(sep)

    # Aggregate summary (only if multiple results)
    if len(results) > 1:
        lines.append("  AGGREGATE")
        lines.append(f"  Total Results: {len(results)}")
        avg_return = sum(r.total_return_pct for r in results) / len(results)
        lines.append(f"  Average Return: {_fmt_pct(avg_return)}")
        total_trades = sum(r.total_trades for r in results)
        lines.append(f"  Combined Trades: {total_trades}")
        lines.append(sep)

    return "\n".join(lines)


def markdown_report(results: list, title: str = "Backtest Report") -> str:
    """Generate a detailed Markdown report.

    Args:
        results: List of BacktestResult objects
        title: Report title

    Returns:
        Markdown-formatted string
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = []
    md.append(f"# {title}")
    md.append(f"*Generated: {now}*")
    md.append("")

    for i, r in enumerate(results):
        section = f"{r.ticker} — {r.strategy_name}" if r.ticker else f"Run #{i+1} — {r.strategy_name}"
        md.append(f"## {section}")
        md.append(f"**Period:** {r.start_date} → {r.end_date}")
        md.append("")

        md.append("### Performance Metrics")
        md.append("")
        md.append("| Metric | Value |")
        md.append("|--------|-------|")
        md.append(f"| Initial Cash | {r.initial_cash:,.0f} CNY |")
        md.append(f"| Final Value | {r.final_value:,.0f} CNY |")
        md.append(f"| Total Return | {_fmt_pct(r.total_return_pct)} |")
        md.append(f"| CAGR | {_fmt_pct(r.cagr_pct)} |")
        md.append(f"| Annual Volatility | {_fmt_pct(r.annual_volatility_pct)} |")
        md.append(f"| Sharpe Ratio | {_fmt_ratio(r.sharpe_ratio)} |")
        md.append(f"| Max Drawdown | {_fmt_pct(r.max_drawdown_pct)} |")
        md.append(f"| Max DD Duration | {r.max_drawdown_days} days |")
        md.append(f"| Calmar Ratio | {_fmt_ratio(r.calmar_ratio)} |")
        md.append("")

        md.append("### Trade Statistics")
        md.append("")
        md.append("| Metric | Value |")
        md.append("|--------|-------|")
        md.append(f"| Total Trades | {r.total_trades} |")
        md.append(f"| Win Rate | {_fmt_pct(r.win_rate_pct)} |")
        md.append(f"| Profit Factor | {_fmt_ratio(r.profit_factor)} |")
        md.append(f"| Avg Win | {_fmt_pct(r.avg_win_pct)} |")
        md.append(f"| Avg Loss | {_fmt_pct(r.avg_loss_pct)} |")
        md.append(f"| Avg Holding Days | {r.avg_holding_days:.1f} |")
        md.append("")

        if r.benchmark_return_pct is not None:
            md.append("### Benchmark Comparison")
            md.append("")
            md.append("| Metric | Value |")
            md.append("|--------|-------|")
            md.append(f"| Benchmark Return | {_fmt_pct(r.benchmark_return_pct)} |")
            md.append(f"| Alpha | {_fmt_pct(r.alpha_pct)} |")
            md.append("")

        if r.errors:
            md.append("### Warnings")
            for err in r.errors:
                md.append(f"- {err}")
            md.append("")

        if r.trades:
            md.append("### Trade List")
            md.append("")
            md.append("| Date | Action | Price | PnL |")
            md.append("|------|--------|-------|-----|")
            for t in r.trades[:50]:  # Limit to 50 trades
                md.append(f"| {t.get('date', '')} | {t.get('action', '')} | "
                          f"{t.get('price', '')} | {t.get('pnl', '')} |")
            md.append("")

    if len(results) > 1:
        md.append("## Aggregate Summary")
        md.append("")
        avg_return = sum(r.total_return_pct for r in results) / len(results)
        total_trades = sum(r.total_trades for r in results)
        positive = sum(1 for r in results if r.total_return_pct > 0)
        md.append(f"- **Results:** {len(results)} backtest runs")
        md.append(f"- **Positive runs:** {positive}/{len(results)}")
        md.append(f"- **Average return:** {_fmt_pct(avg_return)}")
        md.append(f"- **Combined trades:** {total_trades}")
        md.append("")

    md.append("---")
    md.append("*Report generated by TradingAgents Backtesting Engine*")
    md.append(f"*Powered by backtrader {_get_backtrader_version()}*")

    return "\n".join(md)


def save_report(markdown: str, ticker: str = "") -> Path:
    """Save a markdown report to the reports directory."""
    report_dir = Path.home() / ".tradingagents" / "reports" / "backtests"
    report_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = f"{ticker}_" if ticker else ""
    filename = f"{label}backtest_{ts}.md"
    path = report_dir / filename
    path.write_text(markdown, encoding="utf-8")
    return path


def _get_backtrader_version() -> str:
    try:
        import backtrader as bt
        return getattr(bt, "__version__", "unknown")
    except Exception:
        return "unknown"

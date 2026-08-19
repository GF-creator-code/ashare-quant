"""
Quant CLI Display — 终端显示工具
=================================
提取全项目通用的终端格式化、emoji、进度条等显示逻辑。

设计原则:
    - 显示层与业务逻辑分离
    - 支持非 unicode 终端降级
    - 函数无副作用，可测试

用法:
    from quant.cli.display import green, red, bold, progress_bar
    print(green("✓ 交易成功"))
    print(progress_bar(0.7, width=20))
"""

from __future__ import annotations

import sys
from typing import Optional

# ═══════════════════════════════════════════════════════════════
#  Unicode/ASCII 降级检测
# ═══════════════════════════════════════════════════════════════

def _supports_unicode() -> bool:
    """检测终端是否支持 unicode emoji。"""
    return sys.stdout.encoding and "utf" in sys.stdout.encoding.lower()


_UNICODE = _supports_unicode()


# ═══════════════════════════════════════════════════════════════
#  ANSI 颜色
# ═══════════════════════════════════════════════════════════════

_RESET = "\033[0m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_BLUE = "\033[34m"
_CYAN = "\033[36m"
_BOLD = "\033[1m"
_DIM = "\033[2m"


def red(text: str) -> str:
    return f"{_RED}{text}{_RESET}" if _UNICODE else text


def green(text: str) -> str:
    return f"{_GREEN}{text}{_RESET}" if _UNICODE else text


def yellow(text: str) -> str:
    return f"{_YELLOW}{text}{_RESET}" if _UNICODE else text


def blue(text: str) -> str:
    return f"{_BLUE}{text}{_RESET}" if _UNICODE else text


def cyan(text: str) -> str:
    return f"{_CYAN}{text}{_RESET}" if _UNICODE else text


def bold(text: str) -> str:
    return f"{_BOLD}{text}{_RESET}" if _UNICODE else text


def dim(text: str) -> str:
    return f"{_DIM}{text}{_RESET}" if _UNICODE else text


# ═══════════════════════════════════════════════════════════════
#  Emoji (带 ASCII 降级)
# ═══════════════════════════════════════════════════════════════

_EMOJI_MAP = {
    "bull": ("🟢", "[+]"),
    "bear": ("🔴", "[-]"),
    "sideways": ("🟡", "[~]"),
    "up": ("📈", "/\\"),
    "down": ("📉", "\\/"),
    "warning": ("⚠️", "[!]"),
    "check": ("✓", "[ok]"),
    "cross": ("✗", "[x]"),
    "star": ("⭐", "*"),
    "fire": ("🔥", "!"),
    "info": ("ℹ️", "[i]"),
    "money": ("💰", "$"),
    "chart": ("📊", "[=]"),
    "target": ("🎯", ">"),
    "shield": ("🛡️", "[#]"),
    "brain": ("🧠", "[AI]"),
    "rocket": ("🚀", "^^"),
    "hourglass": ("⏳", "[..]"),
    "circuit_breaker": ("🔴", "!!"),
    "normal": ("🟢", "[]"),
}


def emoji(name: str) -> str:
    """获取 emoji，不支持 unicode 时自动降级为 ASCII。

    Args:
        name: emoji 名称 (bull/bear/warning/check/cross 等)

    Returns:
        unicode emoji 或 ASCII 替代字符
    """
    pair = _EMOJI_MAP.get(name, ("", ""))
    return pair[0] if _UNICODE else pair[1]


def status_badge(status: str) -> str:
    """状态徽章。

    Args:
        status: 'bull', 'bear', 'sideways', 'warning', 'normal', 'circuit_breaker'

    Returns:
        带颜色的状态徽章
    """
    icon = emoji(status)
    if status in ("bull", "normal"):
        return green(icon)
    elif status in ("bear", "circuit_breaker"):
        return red(icon)
    elif status in ("warning",):
        return yellow(icon)
    return icon


# ═══════════════════════════════════════════════════════════════
#  进度条 / 计量条
# ═══════════════════════════════════════════════════════════════

def progress_bar(
    fraction: float,
    width: int = 20,
    fill_char: str = "█",
    empty_char: str = "░",
    label: str = "",
) -> str:
    """横向进度条。

    Args:
        fraction: 0.0 ~ 1.0
        width: 条宽度 (字符数)
        fill_char: 填充字符
        empty_char: 空白字符
        label: 可选的百分比标签

    Returns:
        进度条字符串，如 "████████░░░░░░░░░░░░ 40%"
    """
    fraction = max(0, min(1, fraction))
    filled = int(round(fraction * width))
    bar = fill_char * filled + empty_char * (width - filled)

    if label:
        return f"{bar} {label}"
    pct = int(fraction * 100)
    return f"{bar} {pct}%"


def confidence_bar(confidence: int, max_conf: int = 10) -> str:
    """置信度指示条 (1-10 级别)。

    Args:
        confidence: 1-10
        max_conf: 最大级别

    Returns:
        字符串如 "🟢🟢🟢🟢🟢🟢⚪⚪⚪⚪"
    """
    confidence = max(0, min(max_conf, confidence))
    filled = "█" * confidence
    empty = "░" * (max_conf - confidence)
    return filled + empty


# ═══════════════════════════════════════════════════════════════
#  格式化辅助
# ═══════════════════════════════════════════════════════════════

def pnl_color(value: float) -> str:
    """盈亏着色。

    Returns:
        ANSI 颜色代码字符串
    """
    if value > 0:
        return _RED  # A股红色为涨
    elif value < 0:
        return _GREEN  # A股绿色为跌
    return ""


def pnl_format(value: float, pct: bool = False) -> str:
    """格式化盈亏显示。

    Args:
        value: 盈亏值
        pct: True 则格式化为百分比

    Returns:
        如 "+1,234.56" 或 "+3.21%"
    """
    if pct:
        s = f"{value:+.2%}"
    else:
        s = f"{value:+,.2f}"
    return f"{pnl_color(value)}{s}{_RESET}" if _UNICODE else s


def money(value: float) -> str:
    """格式化金额显示。

    Returns:
        "¥1,234.56" 或 "¥12.34万"
    """
    if abs(value) >= 1e8:
        return f"¥{value/1e8:.2f}亿"
    elif abs(value) >= 1e4:
        return f"¥{value/1e4:.2f}万"
    else:
        return f"¥{value:,.2f}"


def divider(char: str = "─", width: int = 70) -> str:
    """水平分隔线。"""
    return char * width


def header(title: str, width: int = 70) -> str:
    """格式化标题。

    Returns:
        "══════ title ══════"
    """
    side = (width - len(title) - 2) // 2
    return f"{'═' * side} {bold(title)} {'═' * side}"


def table_row(cells: list[str], widths: list[int], align: str = "<") -> str:
    """格式化表格行。

    Args:
        cells: 单元格内容
        widths: 每列宽度
        align: 对齐方式 '<' / '>' / '^'

    Returns:
        对齐的表格行字符串
    """
    fmt_cells = []
    for cell, w in zip(cells, widths):
        fmt_cells.append(f"{cell:{align}{w}}")
    return " │ ".join(fmt_cells)


def signal_label(signal: str) -> str:
    """交易信号标签。

    Args:
        signal: 'BUY', 'SELL', 'HOLD'

    Returns:
        带颜色的标签
    """
    labels = {
        "BUY": red("买入") if _UNICODE else "[买入]",
        "SELL": green("卖出") if _UNICODE else "[卖出]",
        "HOLD": yellow("持有") if _UNICODE else "[持有]",
    }
    return labels.get(signal.upper(), signal)


def signal_direction_label(direction: str, score: float) -> str:
    """量化信号方向标签 (P1 结构: bullish/bearish/neutral + score)。

    Args:
        direction: 'bullish' / 'bearish' / 'neutral'
        score: 信号强度 -1 ~ +1

    Returns:
        带颜色的方向标签
    """
    if direction == "bullish":
        return red(f"📈 偏多 ({score:+.2f})") if _UNICODE else f"[bullish {score:+.2f}]"
    elif direction == "bearish":
        return green(f"📉 偏空 ({score:+.2f})") if _UNICODE else f"[bearish {score:+.2f}]"
    return yellow(f"📊 中性 ({score:+.2f})") if _UNICODE else f"[neutral {score:+.2f}]"


def print_screen_table(results) -> None:
    """打印选股排名表 (ScreeningResult 列表)。

    Args:
        results: list[quant.services.models.ScreeningResult]
    """
    print(f"{'#':<4} {'Code':<10} {'Name':<12} {'Score':>8} {'5dRet':>8} {'RSI':>6} {'Trend':>8} {'VolR':>8}")
    print(divider("-", 70))
    for result in results:
        name = (result.name or "")[:10]
        m5 = result.mom_5d
        rsi = result.rsi_14
        tr = result.trend_10d
        vr = result.volr_5d
        print(
            f"{result.rank:<4} {result.code:<10} {name:<12} {result.score:>+8.4f} "
            f"{(f'{m5:+.2%}' if m5 is not None else '-'):>8} "
            f"{(f'{rsi:.1f}' if rsi is not None else '-'):>6} "
            f"{(f'{tr:+.4f}' if tr is not None else '-'):>8} "
            f"{(f'{vr:.2f}' if vr is not None else '-'):>8}"
        )
    print(divider("-", 70))


def print_factor_report(report) -> None:
    """打印单票因子分析报告 (FactorReport)。

    Args:
        report: quant.services.models.FactorReport
    """
    print(header(f"因子分析: {report.name or report.code} ({report.code})"))
    print(f"数据日期: {report.data_date or '-'}  |  交易日数: {report.data_rows}")
    print(f"现价: ¥{report.price:.2f}" + (f"  |  5日涨跌: {report.change_5d_pct:+.2%}" if report.change_5d_pct is not None else ""))
    print()
    print(f"综合信号: {signal_direction_label(report.signal_direction, report.signal_score)}")
    print(f"详情: {report.signal_summary}")
    print(divider())

    print(f"\n{'因子':<14} {'名称':<10} {'数值':>10} {'解读'}")
    print(divider("-", 70))
    for factor in report.factors:
        pct = f"前{factor.percentile:.0f}%" if factor.percentile is not None else "-"
        print(f"{factor.key:<14} {factor.name:<10} {factor.value:>+10.4f}  {factor.interpretation} ({pct})")

    if report.bullish_factors:
        print(f"\n🟢 偏多因子:")
        for factor in report.bullish_factors:
            print(f"  - {factor.name} ({factor.key}): {factor.interpretation} (值={factor.value:+.4f})")
    if report.bearish_factors:
        print(f"\n🔴 偏空因子:")
        for factor in report.bearish_factors:
            print(f"  - {factor.name} ({factor.key}): {factor.interpretation} (值={factor.value:+.4f})")


def print_portfolio_snapshot(snapshot) -> None:
    """打印投资组合快照 (PortfolioSnapshot)。

    Args:
        snapshot: quant.services.models.PortfolioSnapshot
    """
    print(header("P2 风控状态"))
    breaker = f"🔴 熔断中 (至 {snapshot.circuit_breaker_until})" if snapshot.circuit_breaker else "🟢 正常"
    print(f"总现金: ¥{snapshot.total_cash:,.2f}  |  持仓数: {len(snapshot.positions)}  |  熔断: {breaker}")
    print(f"总市值: ¥{snapshot.total_market_value:,.2f}  |  浮动盈亏: ¥{snapshot.unrealized_pnl:+,.2f}")
    print(f"当前净值: ¥{snapshot.net_value:,.2f}  |  历史峰值: ¥{snapshot.peak_value:,.2f}  |  回撤: {snapshot.drawdown_pct:+.1%}")
    print(divider())

    if snapshot.positions:
        print(f"\n{'Code':<10} {'Name':<10} {'PnL%':>8} {'Stop':>10} {'ATR':>8} {'Signals'}")
        print(divider("-", 60))
        for pos in snapshot.positions:
            signals = "⚠️" if pos.risk_signals else "✓"
            print(f"{pos.code:<10} {pos.name:<10} {pos.unrealized_pnl_pct:>+7.1%} "
                  f"¥{pos.trailing_stop:>8.2f} ¥{pos.atr:>7.2f} {signals}")

    if snapshot.sector_exposure:
        print(f"\n行业集中度:")
        for sector, pct in sorted(snapshot.sector_exposure.items(), key=lambda item: -item[1]):
            warn = " ⚠️ 超40%" if pct > 40 else ""
            print(f"  {sector:<10s} {pct:>5.1f}%{warn}")

    log = list(snapshot.trade_log)[-5:]
    if log:
        print(f"\n最近交易日志 ({len(log)}条):")
        for entry in log:
            if isinstance(entry, dict):
                print(f"  {str(entry.get('date', ''))[:10]} {entry.get('event', '')}: {entry.get('reason', entry.get('code', ''))}")


def print_journal_stats(stats) -> None:
    """打印决策日志统计 (JournalStats)。

    Args:
        stats: quant.services.models.JournalStats
    """
    print(header("P6 决策统计"))
    print(f"总决策: {stats.total_decisions}  |  已回看: {stats.reviewed}  |  待回看: {stats.pending}")
    print(f"整体准确率: {stats.overall_accuracy:.1%}")

    if stats.by_signal:
        print(f"\n按信号类型:")
        icons = {"BUY": "📈", "SELL": "📉", "HOLD": "⏸️"}
        for signal, item in stats.by_signal.items():
            print(f"  {icons.get(signal, '')} {signal}: {item['n']}次, 准确率{item['accuracy']:.0%}, "
                  f"均PnL{item['avg_pnl_pct']:+.1f}%, 平均信心{item['avg_confidence']:.0f}/10")

    if stats.high_confidence_accuracy is not None:
        print(f"\n信心≥7 准确率: {stats.high_confidence_accuracy:.1%}")
        print(f"信心≤4 准确率: {stats.low_confidence_accuracy:.1%}")
        print(f"校准相关性: {stats.calibration_corr:+.2f} "
              f"({'✓ LLM自我认知准确' if stats.calibration_corr > 0.3 else '⚠ LLM信心与实际脱节'})")


def print_validation_summary(summary) -> None:
    """打印前向验证汇总 (ValidationSummary)。

    Args:
        summary: quant.services.models.ValidationSummary
    """
    print(header("P3 前向验证汇总"))
    if summary.error:
        print(red(f"✗ {summary.error}"))
        return
    print(f"窗口数: {summary.n_windows}  |  平均IC: {summary.mean_ic:+.4f}  |  IC标准差: {summary.ic_std:.4f}")
    print(f"平均Spread: {summary.mean_spread:+.4f}  |  Bootstrap IC: {summary.bootstrap_mean:+.4f} "
          f"({summary.bootstrap_p_positive:.0%} P(IC>0))")
    if summary.windows:
        print(f"\n{'W#':<4} {'TrainTo':<10} {'TestPeriod':<18} {'n':>5} {'IC':>8} {'Spread':>8} {'WinRate':>8}")
        print(divider("-", 70))
        for window in summary.windows:
            print(f"{window.window:<4} {window.train_period:<10} {window.test_period:<18} {window.n_test:>5} "
                  f"{window.rank_ic:>+8.4f} {window.spread:>+8.4f} {window.top_win_rate:>7.1%}")


def print_backtest_summary(summary) -> None:
    """打印回测汇总 (BacktestSummary)。

    Args:
        summary: quant.services.models.BacktestSummary
    """
    print(header("回测报告"))
    ratio = lambda value: "N/A" if value is None else f"{value:.2f}"
    print(f"区间: {summary.start} ~ {summary.end}  |  初始资金: ¥{summary.initial_capital:,.0f}")
    print(f"总收益率: {summary.total_return:>+8.2f}%  |  年化: {summary.annual_return:>+8.2f}%")
    print(f"最终权益: ¥{summary.final_equity:>12,.2f}  |  夏普: {ratio(summary.sharpe_ratio):>8}")
    print(f"最大回撤: {summary.max_drawdown:>8.2f}% ({summary.max_drawdown_date})")
    print(f"成交笔数: {summary.total_fills:>6d}  |  平仓: {summary.total_roundtrips:>6d}  |  拒单: {summary.rejected_orders:>6d}")
    print(f"胜率: {summary.win_rate:>7.1f}%  |  盈亏比: {ratio(summary.profit_factor):>8}")
    if summary.benchmark_return is not None:
        print(f"基准收益: {summary.benchmark_return:+.2f}%")


def print_training_summary(summary) -> None:
    """打印训练汇总 (TrainingSummary)。

    Args:
        summary: quant.services.models.TrainingSummary
    """
    print(header("模型训练"))
    if summary.error:
        print(red(f"✗ {summary.error}"))
        return
    print(f"版本: {summary.version}  |  样本: {summary.n_rows}  |  特征: {summary.n_features}")
    print(f"CV 平均日度IC: {summary.cv_mean_ic:+.4f} ± {summary.cv_std_ic:.4f}")
    if summary.best_params:
        print(f"参数: {summary.best_params}")
    if summary.artifact_path:
        print(f"模型 → {summary.artifact_path}")

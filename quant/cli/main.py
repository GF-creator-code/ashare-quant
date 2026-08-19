"""
Quant CLI Main — 统一命令行入口
================================
替代 menu.py，提供结构化的 CLI 命令。所有命令通过
quant.services 服务层调用 (结构化 dataclass, 无 stdout 解析, 无子进程)。

用法:
    python -m quant.cli.main menu          # 交互菜单
    python -m quant.cli.main screen        # 选股 Top20
    python -m quant.cli.main analyze CODE  # 分析单只股票
    python -m quant.cli.main risk          # 风控状态
    python -m quant.cli.main train         # 模型训练 (ModelTrainer 面板路径)
    python -m quant.cli.main monitor       # 盘中监控
    python -m quant.cli.main journal       # 决策日志统计
    python -m quant.cli.main backtest      # 回测

v5.0: 统一服务层, 修复所有损坏命令, 无 shell=True。
"""

from __future__ import annotations

import argparse
import os
import sys


def _configure_utf8_stdio() -> None:
    """Keep CLI output UTF-8 when Windows stdout is redirected/captured."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


_configure_utf8_stdio()

# 确保项目根在 path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import _proxy_bypass  # noqa

from quant.core.config import get_config
from quant.core.logging import get_logger, setup_logging
from quant.core.calendar import is_market_hours, market_session
from quant.cli.display import (
    green, red, yellow, bold, header, divider,
    print_screen_table, print_factor_report, print_portfolio_snapshot,
    print_journal_stats, print_validation_summary, print_backtest_summary,
    print_training_summary, signal_label,
)
from quant.services import (
    BacktestService,
    BacktestServiceError,
    FactorService,
    FactorServiceError,
    JournalService,
    JournalServiceError,
    PortfolioService,
    PortfolioServiceError,
    ScreenService,
    ScreeningError,
    TrainService,
    TrainingServiceError,
    ValidationService,
)

logger = get_logger(__name__)
cfg = get_config()


def cmd_menu():
    """启动交互式菜单。"""
    # 委托到 menu.py
    import menu
    menu.main()


def cmd_screen(top: int = 20, use_cache: bool = True, live: bool = False):
    """服务层选股 (P0 实时选股)。"""
    print(header(f"量化选股 Top{top}"))
    print(f"模式: {'🟢 实时' if live else '📦 缓存'} | 时间: {market_session()}")

    service = ScreenService()
    try:
        mode = "realtime" if (live or not use_cache) else "cache"
        results = service.screen(top_n=top, mode=mode)
    except ScreeningError as exc:
        print(red(f"✗ 选股失败: {exc}"))
        sys.exit(1)

    if not results:
        print(red("✗ 无选股结果"))
        sys.exit(1)
    print_screen_table(results)
    print(f"有效股票: {len(results)}")
    print(f">> 下一步: python -m quant.cli.main analyze <CODE>")


def cmd_analyze(code: str):
    """服务层因子分析 (P1)。"""
    service = FactorService()
    try:
        report = service.analyze(code)
    except FactorServiceError as exc:
        print(red(f"✗ 分析失败: {exc}"))
        sys.exit(1)
    print_factor_report(report)


def cmd_risk(action: str = "status"):
    """风控管理 (P2 服务层)。"""
    service = PortfolioService()
    if action == "status":
        try:
            snapshot = service.snapshot()
        except PortfolioServiceError as exc:
            print(red(f"✗ 风控状态获取失败: {exc}"))
            sys.exit(1)
        print_portfolio_snapshot(snapshot)
    elif action in ("update", "check"):
        print("更新市价并执行风控检查...")
        try:
            snapshot = service.update_prices()
        except PortfolioServiceError as exc:
            print(red(f"✗ 风控更新失败: {exc}"))
            sys.exit(1)
        print_portfolio_snapshot(snapshot)
        alerts = [
            (pos.code, pos.risk_signals)
            for pos in snapshot.positions
            if pos.risk_signals
        ]
        if alerts:
            print(f"\n⚠️ 风控告警 ({len(alerts)}条):")
            for code, signals in alerts:
                for signal in signals:
                    print(f"  {code}: {signal}")
        else:
            print(f"\n🟢 风控正常")


def cmd_train(optimize: bool = False, quick: bool = False):
    """模型训练 — ModelTrainer 面板路径 (trainer.py 无 main)。"""
    print(header("模型训练"))
    print(f"开始时间: {bold(__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M'))}")

    service = TrainService()
    try:
        summary = service.train(optimize=optimize, quick=quick)
    except TrainingServiceError as exc:
        print(red(f"✗ 训练失败: {exc}"))
        sys.exit(1)
    print_training_summary(summary)


def cmd_monitor(codes: str = ""):
    """盘中监控 (P5 服务层, --codes 单个逗号分隔参数)。"""
    print(header("盘中监控"))
    code_list = [c.strip() for c in codes.split(",") if c.strip()] if codes else []

    try:
        import p5_live_monitor as p5
    except ImportError as exc:
        print(red(f"✗ p5_live_monitor 不可用: {exc}"))
        sys.exit(1)

    if not code_list:
        state = p5.load_portfolio_state()
        positions = (state or {}).get("positions", {})
        code_list = list(positions.keys())
        if not code_list:
            print(yellow("[!] 无持仓数据, 请指定 --codes 000001,600519"))
            return
    print(f"监控标的: {len(code_list)} 只 — {', '.join(code_list[:10])}")

    try:
        live = p5.fetch_realtime_prices(code_list)
    except Exception as exc:
        print(red(f"✗ 行情获取失败: {exc}"))
        sys.exit(1)

    success = sum(1 for value in live.values() if "error" not in value)
    print(f"行情: {success}/{len(code_list)} 成功")
    for code in code_list:
        data = live.get(code, {})
        if "error" in data:
            print(f"  {code}: {red('✗ ' + str(data['error']))}")
            continue
        price = data.get("price")
        change = data.get("change_pct", 0)
        if price:
            print(f"  {code}: ¥{price:.2f} ({change:+.2%})  {data.get('time', '')}")
        else:
            print(f"  {code}: 无价格")

    state = p5.load_portfolio_state()
    if state and state.get("positions") and success:
        try:
            alerts = p5.check_p2_alerts(state["positions"], live, state)
            critical = sum(1 for a in alerts if a["level"] == "critical")
            warning = sum(1 for a in alerts if a["level"] == "warning")
            print(f"\n风控告警: 🔴{critical}  🟠{warning}  🟢{len(alerts) - critical - warning}")
            for alert in alerts:
                if alert["level"] != "ok":
                    for message in alert["messages"]:
                        print(f"  ⚠️  {alert['code']} {alert['name']}: {message}")
        except Exception as exc:
            logger.warning("告警计算失败: %s", exc)


def cmd_journal(action: str = "stats", code: str = ""):
    """决策日志统计 / 回看 (P6 服务层)。"""
    service = JournalService()
    if action == "stats":
        try:
            stats = service.stats()
        except JournalServiceError as exc:
            print(red(f"✗ 统计失败: {exc}"))
            sys.exit(1)
        print_journal_stats(stats)
    elif action == "review":
        if not code:
            print(yellow("请指定代码: python -m quant.cli.main journal --action review --code <CODE>"))
            return
        try:
            result = service.review(code=code)
        except JournalServiceError as exc:
            print(red(f"✗ 回看失败: {exc}"))
            sys.exit(1)
        if result is None:
            print(yellow(f"[!] {code} 无可回看决策或无法获取当前价格 (网络?)"))
            return
        print(f"\n决策回看 — {result.get('id', '')}")
        print(f"  {signal_label(result.get('signal', 'HOLD'))} (confidence: {result.get('confidence', '?')}/10)")
        print(f"  分析时价: ¥{result.get('price_at_analysis', 0):.2f}")
        print(f"  当前价:   ¥{result.get('exit_price', 0):.2f}  ({result.get('pnl_pct', 0):+.2f}%)")
        print(f"  结果:     {'✅ 正确' if result.get('was_correct') else '❌ 错误'}")


def cmd_backtest(start: str = "", end: str = "", top_n: int = 10,
                 rebalance: int = 5, capital: float = 100000):
    """回测 (quant.risk.backtest 服务层)。"""
    print(header("回测"))
    service = BacktestService(initial_capital=capital)
    try:
        summary = service.run(
            start=start or None,
            end=end or None,
            top_n=top_n,
            rebalance_freq=rebalance,
        )
    except BacktestServiceError as exc:
        print(red(f"✗ 回测失败: {exc}"))
        sys.exit(1)
    print_backtest_summary(summary)


def cmd_validate():
    """前向验证汇总 (P3 服务层)。"""
    print(header("P3 前向验证"))
    service = ValidationService()
    summary = service.summary()
    print_validation_summary(summary)


def main():
    parser = argparse.ArgumentParser(
        description="Quant v5.0 — A股量化交易系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m quant.cli.main menu              # 交互菜单
  python -m quant.cli.main screen --top 10   # 选股 Top10
  python -m quant.cli.main analyze 000001    # 分析平安银行
  python -m quant.cli.main risk --action update  # 更新风控
  python -m quant.cli.main monitor --codes 000001,600519  # 监控指定股票
  python -m quant.cli.main journal --action review --code 000001  # 决策回看
  python -m quant.cli.main backtest --top 5  # 回测
"""
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # menu
    subparsers.add_parser("menu", help="交互式菜单")

    # screen
    p_screen = subparsers.add_parser("screen", help="实时选股")
    p_screen.add_argument("--top", type=int, default=20)
    p_screen.add_argument("--live", action="store_true")
    p_screen.add_argument("--no-cache", action="store_true")

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="因子分析")
    p_analyze.add_argument("code", help="股票代码")

    # risk
    p_risk = subparsers.add_parser("risk", help="风控管理")
    p_risk.add_argument("--action", choices=["status", "update", "check"], default="status")

    # train
    p_train = subparsers.add_parser("train", help="模型训练")
    p_train.add_argument("--optimize", action="store_true")
    p_train.add_argument("--quick", action="store_true", help="快速模式 (小面板, 用于冒烟测试)")

    # monitor
    p_monitor = subparsers.add_parser("monitor", help="盘中监控")
    p_monitor.add_argument("--codes", default="", help="逗号分隔的股票代码 (单个参数)")

    # journal
    p_journal = subparsers.add_parser("journal", help="决策日志")
    p_journal.add_argument("--action", choices=["stats", "review"], default="stats")
    p_journal.add_argument("--code", default="", help="回看指定股票代码")

    # backtest (可选)
    p_backtest = subparsers.add_parser("backtest", help="回测")
    p_backtest.add_argument("--start", default="", help="开始日期 YYYY-MM-DD")
    p_backtest.add_argument("--end", default="", help="结束日期 YYYY-MM-DD")
    p_backtest.add_argument("--top", type=int, default=10, help="Top-N 标的数")
    p_backtest.add_argument("--rebalance", type=int, default=5, help="调仓频率(交易日)")
    p_backtest.add_argument("--capital", type=float, default=100000, help="初始资金")

    # validate
    subparsers.add_parser("validate", help="前向验证汇总")

    args = parser.parse_args()

    if args.command == "menu" or args.command is None:
        cmd_menu()
    elif args.command == "screen":
        cmd_screen(top=args.top, use_cache=not args.no_cache, live=args.live)
    elif args.command == "analyze":
        cmd_analyze(args.code)
    elif args.command == "risk":
        cmd_risk(args.action)
    elif args.command == "train":
        cmd_train(args.optimize, args.quick)
    elif args.command == "monitor":
        cmd_monitor(args.codes)
    elif args.command == "journal":
        cmd_journal(args.action, args.code)
    elif args.command == "backtest":
        cmd_backtest(args.start, args.end, args.top, args.rebalance, args.capital)
    elif args.command == "validate":
        cmd_validate()


if __name__ == "__main__":
    setup_logging()
    main()

"""Main backtest runner — orchestrates memory log parsing, data download,
strategy backtesting, and report generation.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from .data_manager import download_stock_data, download_benchmark_data
from .engine import BacktestEngine, BacktestResult
from .strategies import DecisionReplayStrategy, BuyAndHoldStrategy
from .reporter import console_summary, markdown_report, save_report


DEFAULT_CAPITAL = 100_000
DEFAULT_HOLDING_DAYS = 20
DEFAULT_STOP_LOSS = -0.10
DEFAULT_TAKE_PROFIT = 0.30
DEFAULT_BENCHMARK = "sh000300"  # CSI 300


def run_backtest_from_memory(
    memory_log_path: Optional[str] = None,
    initial_cash: float = DEFAULT_CAPITAL,
    holding_days: int = DEFAULT_HOLDING_DAYS,
    stop_loss_pct: float = DEFAULT_STOP_LOSS,
    take_profit_pct: float = DEFAULT_TAKE_PROFIT,
    benchmark: str = DEFAULT_BENCHMARK,
    data_start: Optional[str] = None,
    initial_position_pct: float = 0.0,
) -> list[BacktestResult]:
    """Parse the TradingAgents memory log and backtest all decisions.

    Args:
        memory_log_path: Path to trading_memory.md. Uses default if None.
        initial_cash: Starting capital per ticker.
        holding_days: Max days to hold a position.
        stop_loss_pct: Stop-loss threshold (negative, e.g. -0.10).
        take_profit_pct: Take-profit threshold (positive, e.g. 0.30).
        benchmark: Benchmark index code (e.g. 'sh000300').
        data_start: Override data start date 'YYYYMMDD'.

    Returns:
        List of BacktestResult objects, one per ticker.
    """
    # Import here to avoid circular dependency at module level
    from tradingagents.agents.utils.memory import TradingMemoryLog

    # Parse memory log
    if memory_log_path is None:
        memory_log_path = str(Path.home() / ".tradingagents" / "memory" / "trading_memory.md")

    log_path = Path(memory_log_path)
    if not log_path.exists():
        raise FileNotFoundError(f"Memory log not found: {memory_log_path}")

    mem = TradingMemoryLog({"memory_log_path": str(log_path)})
    entries = mem.load_entries()

    if not entries:
        raise ValueError("No entries found in memory log")

    # Group decisions by ticker, sorted by date
    ticker_decisions: dict[str, list[dict]] = {}
    for e in entries:
        ticker = e["ticker"]
        if ticker not in ticker_decisions:
            ticker_decisions[ticker] = []
        ticker_decisions[ticker].append(e)

    # Sort each ticker's decisions by date
    for ticker in ticker_decisions:
        ticker_decisions[ticker].sort(key=lambda d: d["date"])

    results = []

    for ticker, decisions in ticker_decisions.items():
        print(f"\nBacktesting {ticker} with {len(decisions)} decision(s)...")

        # Skip non-A-share tickers (US stocks etc.)
        from tradingagents.dataflows.eastmoney import is_a_share_symbol
        if not is_a_share_symbol(ticker):
            result = BacktestResult(
                ticker=ticker,
                strategy_name=DecisionReplayStrategy.__name__,
                start_date=decisions[0]["date"],
                end_date=decisions[-1]["date"],
                errors=[f"Skipped: {ticker} is not an A-share stock"],
            )
            results.append(result)
            continue

        # Determine date range for data download
        dates = [d["date"] for d in decisions]
        min_date = min(dates)
        max_date = max(dates)

        # Expand range: start 60 days before first decision, end after last
        data_start_date = data_start or _shift_date(min_date, -60)
        data_end_date = _shift_date(max_date, holding_days + 30)

        try:
            # Download data
            df_stock = download_stock_data(
                ticker,
                start=data_start_date,
                end=data_end_date,
            )
            if df_stock.empty:
                result = BacktestResult(
                    ticker=ticker,
                    strategy_name=DecisionReplayStrategy.__name__,
                    start_date=min_date,
                    end_date=max_date,
                    errors=[f"No data for {ticker} in range {data_start_date}–{data_end_date}"],
                )
                results.append(result)
                continue

            # Download benchmark
            try:
                df_bench = download_benchmark_data(
                    benchmark=benchmark,
                    start=data_start_date,
                    end=data_end_date,
                )
            except Exception:
                df_bench = None

            # Run strategy backtest
            engine = BacktestEngine(initial_cash=initial_cash)
            engine.add_stock_data(df_stock)
            engine.add_strategy(
                DecisionReplayStrategy,
                decisions=decisions,
                holding_days=holding_days,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                initial_position_pct=initial_position_pct,
            )
            if df_bench is not None and not df_bench.empty:
                try:
                    engine.add_benchmark_data(df_bench)
                except Exception:
                    pass

            result = engine.run()
            result.ticker = ticker
            results.append(result)

            # Run buy-and-hold for comparison
            engine_bh = BacktestEngine(initial_cash=initial_cash)
            engine_bh.add_stock_data(df_stock)
            engine_bh.add_strategy(BuyAndHoldStrategy)
            result_bh = engine_bh.run()
            result_bh.ticker = f"{ticker} (Buy&Hold)"
            results.append(result_bh)

        except Exception as e:
            result = BacktestResult(
                ticker=ticker,
                strategy_name=DecisionReplayStrategy.__name__,
                start_date=min_date,
                end_date=max_date,
                errors=[str(e)],
            )
            results.append(result)

    return results


def run_backtest_single(
    ticker: str,
    start: str,
    end: Optional[str] = None,
    strategy: str = "buy-hold",
    initial_cash: float = DEFAULT_CAPITAL,
    benchmark: str = DEFAULT_BENCHMARK,
) -> list[BacktestResult]:
    """Run a backtest for a single ticker with a simple strategy.

    Args:
        ticker: Stock code (e.g. '600519.SH')
        start: Start date 'YYYYMMDD'
        end: End date 'YYYYMMDD', defaults to today
        strategy: 'buy-hold' only for now
        initial_cash: Starting capital
        benchmark: Benchmark index code

    Returns:
        List of BacktestResult objects
    """
    if end is None:
        end = datetime.now().strftime("%Y%m%d")

    results = []

    print(f"\nBacktesting {ticker} ({start} → {end}) with {strategy}...")

    try:
        df_stock = download_stock_data(ticker, start=start, end=end)
        if df_stock.empty:
            return [BacktestResult(
                ticker=ticker, strategy_name=strategy,
                start_date=start, end_date=end,
                errors=[f"No data for {ticker}"],
            )]

        try:
            df_bench = download_benchmark_data(benchmark=benchmark, start=start, end=end)
        except Exception:
            df_bench = None

        strategy_cls = {"buy-hold": BuyAndHoldStrategy}.get(strategy, BuyAndHoldStrategy)

        engine = BacktestEngine(initial_cash=initial_cash)
        engine.add_stock_data(df_stock)
        engine.add_strategy(strategy_cls)
        if df_bench is not None and not df_bench.empty:
            try:
                engine.add_benchmark_data(df_bench)
            except Exception:
                pass

        result = engine.run()
        result.ticker = ticker
        results.append(result)

    except Exception as e:
        results.append(BacktestResult(
            ticker=ticker, strategy_name=strategy,
            start_date=start, end_date=end or "",
            initial_cash=initial_cash, errors=[str(e)],
        ))

    return results


def _shift_date(date_str: str, days: int) -> str:
    """Shift a date string by N days."""
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        dt = datetime.strptime(date_str, "%Y%m%d")
    shifted = dt + timedelta(days=days)
    return shifted.strftime("%Y%m%d")

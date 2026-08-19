"""Backtesting engine wrapping backtrader's Cerebro."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime

import backtrader as bt

from .data_manager import to_backtrader_feed


@dataclass
class BacktestResult:
    """Aggregated results from a single backtest run."""

    ticker: str
    strategy_name: str
    start_date: str
    end_date: str

    # Core metrics
    initial_cash: float = 0.0
    final_value: float = 0.0
    total_return_pct: float = 0.0
    cagr_pct: float = 0.0
    annual_volatility_pct: float = 0.0

    # Risk metrics
    sharpe_ratio: Optional[float] = None
    max_drawdown_pct: float = 0.0
    max_drawdown_days: int = 0
    calmar_ratio: Optional[float] = None

    # Trade metrics
    total_trades: int = 0
    win_rate_pct: float = 0.0
    profit_factor: Optional[float] = None
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    avg_holding_days: float = 0.0

    # Benchmark comparison
    benchmark_return_pct: Optional[float] = None
    alpha_pct: Optional[float] = None

    # Raw data for charts
    equity_curve: list[dict] = field(default_factory=list)
    trades: list[dict] = field(default_factory=list)

    errors: list[str] = field(default_factory=list)


class BacktestEngine:
    """Wraps backtrader.Cerebro for convenient backtesting.

    Usage:
        engine = BacktestEngine(initial_cash=100000)
        engine.add_stock_data(df_stock)
        engine.add_strategy(DecisionReplayStrategy, decisions=decisions)
        engine.add_benchmark_data(df_benchmark)
        results = engine.run()
    """

    def __init__(
        self,
        initial_cash: float = 100_000,
        commission: float = 0.0003,  # A-share typical: 0.03%
        risk_free_rate: float = 0.02,
    ):
        self.initial_cash = initial_cash
        self.commission = commission
        self.risk_free_rate = risk_free_rate
        self._cerebro = bt.Cerebro()
        self._cerebro.broker.setcash(initial_cash)
        self._cerebro.broker.setcommission(commission=commission)
        self._benchmark_cerebro: Optional[bt.Cerebro] = None
        self._has_stock_data = False
        self._has_benchmark_data = False

        # Default analyzers
        self._cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
        self._cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        self._cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe",
                                  timeframe=bt.TimeFrame.Days, riskfreerate=risk_free_rate)
        self._cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
        self._cerebro.addanalyzer(bt.analyzers.AnnualReturn, _name="annreturn")
        self._cerebro.addanalyzer(bt.analyzers.VWR, _name="vwr")

    def add_stock_data(self, df):
        """Add stock OHLCV data feed."""
        data_feed = to_backtrader_feed(df)
        self._cerebro.adddata(data_feed)
        self._has_stock_data = True

    def add_strategy(self, strategy_cls, **params):
        """Add a strategy with parameters."""
        self._cerebro.addstrategy(strategy_cls, **params)

    def add_benchmark_data(self, df):
        """Add benchmark data as a separate Cerebro for comparison."""
        self._benchmark_cerebro = bt.Cerebro()
        self._benchmark_cerebro.broker.setcash(self.initial_cash)
        self._benchmark_cerebro.broker.setcommission(commission=self.commission)
        data_feed = to_backtrader_feed(df)
        self._benchmark_cerebro.adddata(data_feed)
        from .strategies import BenchmarkStrategy
        self._benchmark_cerebro.addstrategy(BenchmarkStrategy)
        self._has_benchmark_data = True

    def run(self) -> BacktestResult:
        """Run the backtest and return parsed results."""
        if not self._has_stock_data:
            return BacktestResult(
                ticker="",
                strategy_name="",
                start_date="",
                end_date="",
                errors=["No stock data added"],
            )

        # Run main backtest
        strat_results = self._cerebro.run()
        if not strat_results:
            return BacktestResult(
                ticker="",
                strategy_name="",
                start_date="",
                end_date="",
                errors=["Backtest produced no results"],
            )

        result = self._extract_results(strat_results[0])

        # Run benchmark backtest
        if self._has_benchmark_data and self._benchmark_cerebro is not None:
            try:
                bench_results = self._benchmark_cerebro.run()
                if bench_results:
                    bench_final = self._benchmark_cerebro.broker.getvalue()
                    result.benchmark_return_pct = (
                        (bench_final - self.initial_cash) / self.initial_cash * 100
                    )
                    result.alpha_pct = result.total_return_pct - result.benchmark_return_pct
            except Exception as e:
                result.errors.append(f"Benchmark run failed: {e}")

        return result

    def _extract_results(self, strat_instance) -> BacktestResult:
        """Parse backtrader analyzers into a BacktestResult."""
        # Data info — backtrader stores dates as float ordinals (days since 01-01-01)
        # Use bt.num2date for correct conversion
        data = strat_instance.datas[0]
        dt_arr = data.datetime.array
        if len(dt_arr) > 0:
            import backtrader as bt
            start_date = bt.num2date(dt_arr[0]).strftime("%Y-%m-%d")
            end_date = bt.num2date(dt_arr[-1]).strftime("%Y-%m-%d")
        else:
            start_date = end_date = "—"

        final_value = self._cerebro.broker.getvalue()

        result = BacktestResult(
            ticker="",
            strategy_name=strat_instance.__class__.__name__,
            start_date=start_date,
            end_date=end_date,
            initial_cash=self.initial_cash,
            final_value=final_value,
            total_return_pct=(final_value - self.initial_cash) / self.initial_cash * 100,
        )

        # Trade analysis
        ta = strat_instance.analyzers.trades.get_analysis()
        result.total_trades = ta.get("total", {}).get("total", 0) or 0

        if result.total_trades > 0:
            won = ta.get("won", {}).get("total", 0) or 0
            lost = ta.get("lost", {}).get("total", 0) or 0
            result.win_rate_pct = won / result.total_trades * 100 if result.total_trades > 0 else 0

            won_pnl = ta.get("won", {}).get("pnl", {})
            lost_pnl = ta.get("lost", {}).get("pnl", {})
            if won_pnl:
                result.avg_win_pct = (won_pnl.get("average", 0) or 0) / self.initial_cash * 100
            if lost_pnl:
                result.avg_loss_pct = (lost_pnl.get("average", 0) or 0) / self.initial_cash * 100

            # Profit factor
            gross_win = won_pnl.get("total", 0) or 0
            gross_loss = abs(lost_pnl.get("total", 0)) if lost_pnl else 0
            result.profit_factor = gross_win / gross_loss if gross_loss > 0 else None

            # Average holding days
            result.avg_holding_days = ta.get("len", {}).get("average", 0) or 0

        # Drawdown
        dd = strat_instance.analyzers.drawdown.get_analysis()
        result.max_drawdown_pct = dd.get("max", {}).get("drawdown", 0) or 0
        result.max_drawdown_days = dd.get("max", {}).get("len", 0) or 0

        # Sharpe
        sharpe = strat_instance.analyzers.sharpe.get_analysis()
        result.sharpe_ratio = sharpe.get("sharperatio")
        # backtrader sometimes returns a dict keyed by timeframe
        if result.sharpe_ratio is None and isinstance(sharpe, dict):
            for v in sharpe.values():
                if isinstance(v, (int, float)) and v != 0:
                    result.sharpe_ratio = float(v)
                    break

        # Calculate CAGR and volatility from total return + days
        start_dt = bt.num2date(dt_arr[0])
        end_dt = bt.num2date(dt_arr[-1])
        total_days = (end_dt - start_dt).days
        if total_days > 0 and result.total_return_pct > -100:
            years = total_days / 365.25
            total_factor = 1 + result.total_return_pct / 100
            if total_factor > 0:
                result.cagr_pct = (total_factor ** (1.0 / years) - 1.0) * 100

        # VWR for annualized volatility
        vwr = strat_instance.analyzers.vwr.get_analysis()
        raw_vwr = vwr.get("vwr", 0) or 0
        result.annual_volatility_pct = abs(raw_vwr)

        # Calmar
        if result.max_drawdown_pct != 0 and result.cagr_pct:
            result.calmar_ratio = result.cagr_pct / abs(result.max_drawdown_pct)

        # Equity curve
        result.equity_curve = self._build_equity_curve(data)

        return result

    def _build_equity_curve(self, data) -> list[dict]:
        """Build a simplified equity curve from the data feed.

        Uses .array for raw access (avoids stale index after run).
        Backtrader stores dates as float ordinals; bt.num2date converts them.
        """
        import backtrader as bt
        curve = []
        dt_array = data.datetime.array
        cl_array = data.close.array
        n = min(len(dt_array), len(cl_array))
        for i in range(n):
            val = dt_array[i]
            if val is None or val == 0.0:
                continue
            curve.append({
                "date": bt.num2date(val).strftime("%Y-%m-%d"),
                "close": float(cl_array[i]),
            })
        return curve

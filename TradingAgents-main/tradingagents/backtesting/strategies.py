"""Backtesting strategies for TradingAgents.

- DecisionReplayStrategy: replays TradingAgents memory-log decisions
- BuyAndHoldStrategy: simple benchmark strategy
"""

import backtrader as bt
from datetime import datetime


class DecisionReplayStrategy(bt.Strategy):
    """Replay TradingAgents decisions as trades.

    Each decision is executed on its trade_date. The position is held until
    the next decision for the same ticker, or until holding_days expires,
    or until stop-loss / take-profit triggers.

    Params:
        decisions: list of dicts with keys [date, ticker, rating]
        holding_days: max days to hold a position (default 20)
        stop_loss_pct: stop-loss threshold from entry price (default -0.10)
        take_profit_pct: take-profit threshold from entry price (default 0.30)
        size_buy: position fraction for Buy rating (default 0.95)
        size_overweight: position fraction for Overweight rating (default 0.70)
        size_hold: position fraction for Hold rating (default 0.0, close position)
        size_underweight: fraction to *keep* for Underweight (default 0.25, sell 75%)
        size_sell: fraction to *keep* for Sell (default 0.0, sell all)
    """

    params = dict(
        decisions=None,
        holding_days=20,
        stop_loss_pct=-0.10,
        take_profit_pct=0.30,
        size_buy=0.95,
        size_overweight=0.70,
        size_hold=0.0,
        size_underweight=0.25,
        size_sell=0.0,
        initial_position_pct=0.0,  # fraction of portfolio to pre-load as position
    )

    def __init__(self):
        self._decisions = self.p.decisions or []
        # Build date→decision lookup for O(1) access
        self._decision_map = {}
        for d in self._decisions:
            self._decision_map[str(d["date"])] = d

        self._entry_price = None
        self._entry_date = None
        self._bars_held = 0
        self._active_decision = None
        self._trade_count = 0
        self._initial_position_done = False

    def next(self):
        current_date = self.datas[0].datetime.date(0).isoformat()
        current_close = self.datas[0].close[0]
        current_open = self.datas[0].open[0]

        # On first bar: establish initial position if configured
        if not self._initial_position_done:
            self._initial_position_done = True
            init_pct = self.p.initial_position_pct
            if init_pct > 0.001 and not self.position:
                target_value = self.broker.getvalue() * init_pct
                size = int(target_value / current_open)
                if size > 0:
                    self.buy(size=size)
                    self._entry_price = current_open
                    self._entry_date = current_date

        # Check for a new decision on this date
        if current_date in self._decision_map:
            self._active_decision = self._decision_map[current_date]
            self._execute_decision(current_open)
            self._entry_price = current_open
            self._entry_date = current_date
            self._bars_held = 0

        # Manage open position: stop-loss, take-profit, time expiry
        if self.position:
            self._bars_held += 1

            # Stop-loss check
            if self._entry_price and self._entry_price > 0:
                pnl_pct = (current_close - self._entry_price) / self._entry_price
                if pnl_pct <= self.p.stop_loss_pct:
                    self.close()
                    return

                if pnl_pct >= self.p.take_profit_pct:
                    self.close()
                    return

            # Time expiry
            if self._bars_held >= self.p.holding_days:
                self.close()
                return

    def _execute_decision(self, price):
        rating = self._active_decision.get("rating", "Hold") if self._active_decision else "Hold"
        has_position = self.position.size > 0 if self.position else False

        # ------------------------------------------------------------------
        # Rating semantics (allocation view, starting from zero as baseline):
        #   Buy         → open a large position
        #   Overweight  → open a moderate position
        #   Hold        → maintain current state (do nothing)
        #   Underweight → reduce existing position; if none, stay out
        #   Sell        → close existing position; if none, stay out
        # ------------------------------------------------------------------
        if rating in ("Buy", "Overweight"):
            size_map = {"Buy": self.p.size_buy, "Overweight": self.p.size_overweight}
            target_fraction = size_map[rating]
            current_value = self.broker.getvalue()
            target_value = current_value * target_fraction
            current_position_value = self.position.size * price if has_position else 0.0
            size = int((target_value - current_position_value) / price)
            if size > 0:
                self.buy(size=size)
                self._trade_count += 1
            elif size < 0:
                self.sell(size=abs(size))
                self._trade_count += 1

        elif rating == "Sell":
            if has_position:
                self.close()
                self._trade_count += 1

        elif rating == "Underweight":
            # Only act if we already have a position — reduce it
            if has_position:
                current_value = self.broker.getvalue()
                target_value = current_value * self.p.size_underweight
                current_position_value = self.position.size * price
                size = int((target_value - current_position_value) / price)
                if size < 0:
                    self.sell(size=abs(size))
                    self._trade_count += 1

        # Hold: do nothing (maintain current state, whether in or out)

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Margin, order.Rejected]:
            pass  # backtrader handles cash tracking automatically

    def notify_trade(self, trade):
        if trade.isclosed:
            pass  # trade details captured by analyzers


class BuyAndHoldStrategy(bt.Strategy):
    """Buy on the first bar, hold until the end."""

    params = dict(
        buy_fraction=0.95,
    )

    def __init__(self):
        self._bought = False

    def next(self):
        if not self._bought:
            size = int(self.broker.getcash() * self.p.buy_fraction / self.datas[0].close[0])
            if size > 0:
                self.buy(size=size)
                self._bought = True


class BenchmarkStrategy(bt.Strategy):
    """Track benchmark index as an observable — no real trades, just price tracking.

    This strategy is intended to be run alongside the benchmark data feed
    so we can compare the benchmark's performance to the strategy's performance.
    It buys the benchmark on the first bar and holds.
    """

    params = dict(
        buy_fraction=0.95,
    )

    def __init__(self):
        self._bought = False

    def next(self):
        if not self._bought:
            cash = self.broker.getcash()
            size = int(cash * self.p.buy_fraction / self.datas[0].close[0])
            if size > 0:
                self.buy(size=size)
                self._bought = True

"""
P2: 量化风控层
=============
独立风控模块，提供硬编码风控规则，不依赖 LLM。

规则：
  1. 单票仓位上限: ≤30% 总资金
  2. 硬止损: -8% 无条件离场
  3. ATR 移动止损: 2× ATR(14) 动态跟随
  4. 最大回撤熔断: 账户回撤 15% → 停止交易一周

用法：
  python p2_risk_manager.py --check           # 检查所有持仓风控状态
  python p2_risk_manager.py --add 000002 3.50 1000  # 新增持仓(代码 成本 股数)
  python p2_risk_manager.py --update          # 更新市价并检查风控
  python p2_risk_manager.py --mark-from-cache # 离线估值: 用 data_cache 最新收盘价
                                              #   标记 (行情接口挂起时的兜底)
  python p2_risk_manager.py --portfolio 100000 # 设置总资金
"""

import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import _proxy_bypass  # noqa — must be first, before akshare
import json, argparse, math, time
from datetime import date, datetime, timedelta
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional
import numpy as np, pandas as pd
import warnings

from quant.portfolio import (
    LOT_SIZE,
    PortfolioLedger,
    PortfolioLedgerError,
    PortfolioLedgerRepository,
    migrate_legacy_p2_state,
    minimum_buy_shares,
)

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

STATE_FILE = os.path.join(SCRIPT_DIR, "p2_portfolio_state.json")
COMMISSION_RATE = 0.00025
MIN_COMMISSION = 5.0
SELL_STAMP_TAX_RATE = 0.0005


def _commission(gross_amount: float) -> float:
    """Current default A-share commission for one fill."""
    return max(MIN_COMMISSION, gross_amount * COMMISSION_RATE)


def _sell_stamp_tax(gross_amount: float) -> float:
    """Current A-share stamp tax, charged only on sales."""
    return gross_amount * SELL_STAMP_TAX_RATE


# ═══════════════════════════════════════════════════════════════
#  Data structures
# ═══════════════════════════════════════════════════════════════

@dataclass
class Position:
    """Backend-compatible merged view of a canonical ledger position."""

    code: str
    name: str = ""
    entry_price: float = 0.0       # 买入加权均价（不含手续费）
    current_price: float = 0.0     # 当前市价
    shares: int = 0                # 所有批次合计持仓股数
    entry_date: str = ""           # 最早买入日期
    atr: float = 0.0               # 当前 ATR(14)
    hard_stop: float = 0.0         # -8% 硬止损价
    trailing_stop: float = 0.0     # ATR 移动止损价
    peak_price: float = 0.0        # 持仓期间最高价
    unrealized_pnl_pct: float = 0.0
    risk_signals: list = field(default_factory=list)
    _cost_basis: float = field(default=0.0, repr=False)

    def update(self, price: float, atr: float = 0):
        if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
            raise PortfolioLedgerError("price must be positive")
        self.current_price = float(price)
        if isinstance(atr, (int, float)) and math.isfinite(atr) and atr > 0:
            self.atr = float(atr)
        if price > self.peak_price:
            self.peak_price = float(price)

        basis = self.cost_basis
        if basis > 0:
            self.unrealized_pnl_pct = (self.market_value - basis) / basis

        if self.hard_stop == 0:
            self.hard_stop = self.entry_price * 0.92
        if self.trailing_stop == 0:
            self.trailing_stop = self.hard_stop

        if self.atr > 0 and self.peak_price > 0:
            self.trailing_stop = max(
                self.trailing_stop, self.peak_price - 2 * self.atr
            )
        self.trailing_stop = max(self.trailing_stop, self.hard_stop)

        self.risk_signals = []
        if price <= self.hard_stop:
            self.risk_signals.append(f"HARD_STOP: 现价{price:.2f} <= 硬止损{self.hard_stop:.2f} (-8%)")
        if price <= self.trailing_stop:
            self.risk_signals.append(f"TRAILING_STOP: 现价{price:.2f} <= 移动止损{self.trailing_stop:.2f} (2xATR)")
        if self.unrealized_pnl_pct <= -0.15:
            self.risk_signals.append(f"MAX_LOSS: 浮亏{self.unrealized_pnl_pct:+.1%} 超过15%")

    @property
    def market_value(self) -> float:
        return self.current_price * self.shares

    @property
    def cost_basis(self) -> float:
        return self._cost_basis or self.entry_price * self.shares


class PortfolioState:
    """Compatibility adapter whose accounting values come from the ledger."""

    def __init__(
        self,
        total_cash: float = 100000.0,
        positions: Optional[dict] = None,
        peak_value: float = 0.0,
        drawdown_pct: float = 0.0,
        circuit_breaker: bool = False,
        circuit_breaker_until: str = "",
        last_update: str = "",
        trade_log: Optional[list] = None,
        *,
        ledger: Optional[PortfolioLedger] = None,
        position_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ):
        if ledger is None and positions:
            legacy_positions = {}
            for code, position in positions.items():
                if isinstance(position, Position):
                    legacy_positions[code] = {
                        "code": position.code,
                        "entry_price": position.entry_price,
                        "current_price": position.current_price or position.entry_price,
                        "shares": position.shares,
                        "entry_date": position.entry_date or date.today().isoformat(),
                    }
                elif isinstance(position, Mapping):
                    legacy_positions[code] = dict(position)
                else:
                    raise PortfolioLedgerError("positions must contain Position or mapping values")
            ledger = migrate_legacy_p2_state(
                {"total_cash": total_cash, "positions": legacy_positions}
            )
        self.ledger = ledger or PortfolioLedger(total_cash)
        self.positions: dict[str, Position] = {}
        self.peak_value = float(peak_value or 0.0)
        self.drawdown_pct = float(drawdown_pct or 0.0)
        self.circuit_breaker = bool(circuit_breaker)
        self.circuit_breaker_until = str(circuit_breaker_until or "")
        self.last_update = str(last_update or "")
        self.trade_log = list(trade_log or [])
        self.sync_positions(position_metadata)
        if self.peak_value <= 0:
            self.peak_value = self.net_value

    @property
    def total_cash(self) -> float:
        """Legacy name for canonical available cash."""
        return self.ledger.cash_available

    @total_cash.setter
    def total_cash(self, value: float) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise PortfolioLedgerError("total_cash must be a non-negative finite number")
        self.ledger.cash_available = float(value)

    @property
    def total_market_value(self) -> float:
        return self.ledger.total_market_value

    @property
    def total_unrealized_pnl(self) -> float:
        return self.ledger.total_unrealized_pnl

    @property
    def net_value(self) -> float:
        return self.ledger.equity

    def sync_positions(
        self, metadata: Optional[Mapping[str, Mapping[str, Any]]] = None
    ) -> None:
        """Merge ledger lots into the position objects expected by callers."""
        metadata = metadata or {}
        old_positions = self.positions
        merged: dict[str, Position] = {}
        for code, lots in self.ledger.lots.items():
            shares = self.ledger.shares_owned(code)
            gross_basis = sum(lot.gross_cost_basis for lot in lots)
            entry_price = gross_basis / shares
            current_price = self.ledger.mark_prices[code]
            entry_date = min(lot.acquired_date for lot in lots).isoformat()
            source = dict(metadata.get(code, {}))
            previous = old_positions.get(code)

            name = str(source.get("name", previous.name if previous else ""))
            hard_stop = float(
                source.get(
                    "hard_stop",
                    previous.hard_stop if previous else entry_price * 0.92,
                )
                or entry_price * 0.92
            )
            trailing_stop = float(
                source.get(
                    "trailing_stop",
                    previous.trailing_stop if previous else hard_stop,
                )
                or hard_stop
            )
            peak_price = float(
                source.get(
                    "peak_price",
                    previous.peak_price if previous else current_price,
                )
                or current_price
            )
            pos = Position(
                code=code,
                name=name,
                entry_price=entry_price,
                current_price=current_price,
                shares=shares,
                entry_date=entry_date,
                atr=float(source.get("atr", previous.atr if previous else 0.0) or 0.0),
                hard_stop=hard_stop,
                trailing_stop=max(trailing_stop, hard_stop),
                peak_price=max(peak_price, current_price),
                risk_signals=list(
                    source.get(
                        "risk_signals", previous.risk_signals if previous else []
                    )
                    or []
                ),
                _cost_basis=self.ledger.remaining_cost_basis(code),
            )
            pos.unrealized_pnl_pct = (
                (pos.market_value - pos.cost_basis) / pos.cost_basis
                if pos.cost_basis > 0
                else 0.0
            )
            merged[code] = pos
        self.positions = merged

    def update_drawdown(self):
        """Update high-water mark and circuit breaker from account equity."""
        current = self.net_value
        if current > self.peak_value:
            self.peak_value = current
        if self.peak_value > 0:
            self.drawdown_pct = (current - self.peak_value) / self.peak_value
        else:
            self.drawdown_pct = 0.0

        if self.drawdown_pct <= -0.15 and not self.circuit_breaker:
            self.circuit_breaker = True
            self.circuit_breaker_until = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
            self.trade_log.append({
                "date": datetime.now().isoformat(),
                "event": "CIRCUIT_BREAKER",
                "reason": f"回撤{self.drawdown_pct:.1%}触发15%熔断, 停至{self.circuit_breaker_until}"
            })

        if self.circuit_breaker and self.circuit_breaker_until:
            if datetime.now().strftime("%Y-%m-%d") >= self.circuit_breaker_until:
                self.circuit_breaker = False
                self.trade_log.append({
                    "date": datetime.now().isoformat(),
                    "event": "CIRCUIT_BREAKER_RELEASE",
                    "reason": "熔断期结束, 恢复交易"
                })


# ═══════════════════════════════════════════════════════════════
#  Risk Manager
# ═══════════════════════════════════════════════════════════════

class _PersistableP2Ledger(PortfolioLedger):
    """Ledger payload carrying non-accounting P2 compatibility metadata."""

    p2_state: dict[str, Any]

    @classmethod
    def wrap(
        cls, ledger: PortfolioLedger, p2_state: Mapping[str, Any]
    ) -> "_PersistableP2Ledger":
        wrapped = cls.from_dict(ledger.to_dict())
        wrapped.p2_state = dict(p2_state)
        return wrapped

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["p2_state"] = self.p2_state
        return payload


class RiskManager:
    """Portfolio-level risk controller backed by the canonical ledger."""

    def __init__(
        self,
        total_cash: float = 100000,
        state_path: Optional[str | os.PathLike[str]] = None,
    ):
        self.state_path = os.fspath(state_path or STATE_FILE)
        self.repository = PortfolioLedgerRepository(self.state_path)
        self._loaded_revision = self.repository.revision()
        self._migrated_legacy = False
        self.state = self._load_state() or PortfolioState(total_cash=total_cash)
        if self._migrated_legacy:
            self.save()

    @property
    def ledger(self) -> PortfolioLedger:
        return self.state.ledger

    def _load_state(self) -> Optional[PortfolioState]:
        if not os.path.exists(self.state_path):
            return None
        with open(self.state_path, "r", encoding="utf-8") as source:
            data = json.load(source)

        if data.get("schema_version") == PortfolioLedger.schema_version:
            ledger = self.repository.load()
            p2_data = data.get("p2_state", {})
            position_metadata = p2_data.get("positions", {})
        else:
            ledger = migrate_legacy_p2_state(data)
            p2_data = data
            position_metadata = data.get("positions", {})
            self._migrated_legacy = True

        return PortfolioState(
            ledger=ledger,
            peak_value=p2_data.get("peak_value", 0),
            drawdown_pct=p2_data.get("drawdown_pct", 0),
            circuit_breaker=p2_data.get("circuit_breaker", False),
            circuit_breaker_until=p2_data.get("circuit_breaker_until", ""),
            last_update=p2_data.get("last_update", ""),
            trade_log=p2_data.get("trade_log", []),
            position_metadata=position_metadata,
        )

    def _p2_payload(self) -> dict[str, Any]:
        positions = {
            code: {
                "name": pos.name,
                "atr": pos.atr,
                "hard_stop": pos.hard_stop,
                "trailing_stop": pos.trailing_stop,
                "peak_price": pos.peak_price,
                "risk_signals": list(pos.risk_signals),
            }
            for code, pos in self.state.positions.items()
        }
        return {
            "peak_value": self.state.peak_value,
            "drawdown_pct": self.state.drawdown_pct,
            "circuit_breaker": self.state.circuit_breaker,
            "circuit_breaker_until": self.state.circuit_breaker_until,
            "last_update": self.state.last_update,
            "trade_log": self.state.trade_log[-50:],
            "positions": positions,
        }

    def save(self):
        """Persist schema v2 atomically through the canonical repository."""
        self.state.last_update = datetime.now().isoformat()
        payload = _PersistableP2Ledger.wrap(self.ledger, self._p2_payload())
        self._loaded_revision = self.repository.save(
            payload, expected_revision=self._loaded_revision
        )

    def set_portfolio(self, total_cash: float):
        if self.ledger.fills or self.ledger.lots:
            print("[拒绝] 已有交易或持仓时不能直接重设可用现金")
            return False
        self.state.total_cash = total_cash
        self.state.update_drawdown()
        self.state.peak_value = max(self.state.peak_value, self.state.net_value)
        self.save()
        print(f"可用现金: ¥{total_cash:,.0f}")
        return True

    @staticmethod
    def _valid_buy_input(code: str, price: float, shares: int) -> Optional[str]:
        if not isinstance(code, str) or not code.strip():
            return "股票代码不能为空"
        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not math.isfinite(price)
            or price <= 0
        ):
            return "价格必须为正数"
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            return "股数必须为正整数"
        if shares % LOT_SIZE:
            return f"买入股数必须为{LOT_SIZE}股的整数倍"
        minimum = minimum_buy_shares(code.strip())
        if shares < minimum:
            return f"{code.strip()} 买入不得少于{minimum}股"
        return None

    def add_position(
        self,
        code: str,
        entry_price: float,
        shares: int,
        name: str = "",
        *,
        trade_date: date | datetime | str | None = None,
    ):
        """Buy a lot, deducting gross cost and A-share commission from cash."""
        if self.state.circuit_breaker:
            print(f"[熔断] 禁止开仓, 熔断至 {self.state.circuit_breaker_until}")
            return False

        validation_error = self._valid_buy_input(code, entry_price, shares)
        if validation_error:
            print(f"[拒绝] {validation_error}")
            return False
        code = code.strip()
        entry_price = float(entry_price)
        gross_cost = entry_price * shares
        commission = _commission(gross_cost)
        equity = self.state.net_value
        existing = self.state.positions.get(code)
        existing_mv = existing.market_value if existing else 0.0
        projected_position_mv = (
            (existing.shares if existing else 0) + shares
        ) * entry_price
        # A repeated fill becomes the mark for all owned lots in the ledger.
        # Account for that re-mark and the commission in post-trade equity.
        projected_equity = (
            equity - existing_mv - gross_cost - commission + projected_position_mv
        )
        max_position = projected_equity * 0.30
        if projected_position_mv > max_position and not math.isclose(
            projected_position_mv, max_position, abs_tol=1e-9
        ):
            print(f"[拒绝] 总仓位{projected_position_mv:,.0f} 超过30%上限 ({max_position:,.0f})")
            return False

        sector = _STOCK_SECTOR.get(code, "未知")
        sector_exposure = sum(
            pos.market_value
            for held_code, pos in self.state.positions.items()
            if _STOCK_SECTOR.get(held_code, "未知") == sector
        )
        projected_sector_mv = sector_exposure - existing_mv + projected_position_mv
        max_sector = projected_equity * 0.40
        if projected_sector_mv > max_sector and not math.isclose(
            projected_sector_mv, max_sector, abs_tol=1e-9
        ):
            print(f"[拒绝] {sector}行业敞口超过40%上限 ({max_sector:,.0f})")
            return False

        prior_name = existing.name if existing else ""
        try:
            fill = self.ledger.buy(
                code,
                entry_price,
                shares,
                trade_date=trade_date,
                commission=commission,
            )
        except PortfolioLedgerError as exc:
            print(f"[拒绝] {exc}")
            return False

        self.state.sync_positions(
            {code: {"name": name or prior_name}}
        )
        pos = self.state.positions[code]
        pos.hard_stop = pos.entry_price * 0.92
        pos.trailing_stop = max(pos.trailing_stop, pos.hard_stop)
        pos.peak_price = max(pos.peak_price, entry_price)
        self.state.trade_log.append({
            "date": datetime.now().isoformat(),
            "event": "OPEN" if existing is None else "ADD",
            "code": code,
            "price": entry_price,
            "shares": shares,
            "cost": gross_cost,
            "commission": fill.fees.commission,
            "hard_stop": pos.hard_stop,
        })
        self.state.update_drawdown()
        self.save()
        print(f"[开仓] {code} {pos.name}  ¥{entry_price} × {shares}股 = ¥{gross_cost:,.0f}")
        print(f"       手续费: ¥{commission:.2f}  硬止损: ¥{pos.hard_stop:.2f} (-8%)")
        return True

    def remove_position(
        self,
        code: str,
        sell_price: float = None,
        name: str = "",
        *,
        trade_date: date | datetime | str | None = None,
        confirmed_shares: int | None = None,
    ):
        """Close a position only from an explicitly confirmed fill.

        ``confirmed_shares`` deliberately duplicates the current position size:
        callers must provide both the actual execution price and share count so
        a quote lookup or stale UI mark can never be mistaken for a fill.
        """
        pos = self.state.positions.get(code)
        if pos is None:
            print(f"[!] {code} 不在持仓中")
            return False

        if sell_price is None:
            print(f"[拒绝] 必须提供 {code} 的实际成交价格和股数")
            return False
        if confirmed_shares != pos.shares:
            print(
                f"[拒绝] 必须确认全部成交股数 {pos.shares}，"
                f"收到 {confirmed_shares!r}"
            )
            return False

        shares = pos.shares
        gross_proceeds = sell_price * shares if isinstance(sell_price, (int, float)) else 0
        commission = _commission(gross_proceeds) if gross_proceeds > 0 else 0
        stamp_tax = _sell_stamp_tax(gross_proceeds) if gross_proceeds > 0 else 0
        try:
            fill = self.ledger.sell(
                code,
                sell_price,
                shares,
                trade_date=trade_date,
                commission=commission,
                stamp_tax=stamp_tax,
            )
        except PortfolioLedgerError as exc:
            print(f"[拒绝] {exc}")
            return False

        consumed_cost = fill.net_amount - fill.realized_pnl
        pnl_pct = fill.realized_pnl / consumed_cost if consumed_cost else 0.0
        effective_date = fill.trade_date
        hold_days = (effective_date - date.fromisoformat(pos.entry_date)).days
        self.state.trade_log.append({
            "date": datetime.now().isoformat(),
            "event": "CLOSE",
            "code": code,
            "name": name or pos.name,
            "sell_price": sell_price,
            "shares": shares,
            "proceeds": round(fill.net_amount, 2),
            "commission": round(fill.fees.commission, 2),
            "stamp_tax": round(fill.fees.stamp_tax, 2),
            "pnl": round(fill.realized_pnl, 2),
            "pnl_pct": round(pnl_pct, 4),
            "hold_days": hold_days,
        })
        self.state.sync_positions()
        self.state.update_drawdown()
        self.save()

        indicator = "盈利" if fill.realized_pnl >= 0 else "亏损"
        print(f"[{indicator}] [平仓] {code} {name or pos.name}")
        print(f"       卖出净额: ¥{fill.net_amount:,.2f} ({sell_price:.2f} × {shares}股)")
        print(f"       成本: ¥{consumed_cost:,.2f}")
        print(f"       盈亏: ¥{fill.realized_pnl:+,.2f} ({pnl_pct:+.2%})")
        print(f"       持有: {hold_days} 天  现金: ¥{self.state.total_cash:,.2f}")
        return True

    def sell_partial(
        self,
        code: str,
        sell_price: float,
        sell_shares: int,
        *,
        trade_date: date | datetime | str | None = None,
    ):
        """Sell some shares through the canonical FIFO/T+1 ledger."""
        pos = self.state.positions.get(code)
        if pos is None:
            print(f"[!] {code} 不在持仓中")
            return False
        if isinstance(sell_shares, bool) or not isinstance(sell_shares, int) or sell_shares <= 0:
            print("[拒绝] 卖出股数必须为正整数")
            return False
        if sell_shares % LOT_SIZE:
            print(f"[拒绝] 卖出股数必须为{LOT_SIZE}股的整数倍")
            return False
        if sell_shares > pos.shares:
            print(f"[拒绝] 卖出{sell_shares}股超过持仓{pos.shares}股")
            return False
        if sell_shares == pos.shares:
            return self.remove_position(
                code,
                sell_price,
                pos.name,
                trade_date=trade_date,
                confirmed_shares=sell_shares,
            )

        gross_proceeds = sell_price * sell_shares if isinstance(sell_price, (int, float)) else 0
        commission = _commission(gross_proceeds) if gross_proceeds > 0 else 0
        stamp_tax = _sell_stamp_tax(gross_proceeds) if gross_proceeds > 0 else 0
        try:
            fill = self.ledger.sell(
                code,
                sell_price,
                sell_shares,
                trade_date=trade_date,
                commission=commission,
                stamp_tax=stamp_tax,
            )
        except PortfolioLedgerError as exc:
            print(f"[拒绝] {exc}")
            return False

        consumed_cost = fill.net_amount - fill.realized_pnl
        pnl_pct = fill.realized_pnl / consumed_cost if consumed_cost else 0.0
        self.state.trade_log.append({
            "date": datetime.now().isoformat(),
            "event": "SELL_PARTIAL",
            "code": code,
            "name": pos.name,
            "sell_price": sell_price,
            "shares": sell_shares,
            "proceeds": round(fill.net_amount, 2),
            "commission": round(fill.fees.commission, 2),
            "stamp_tax": round(fill.fees.stamp_tax, 2),
            "pnl": round(fill.realized_pnl, 2),
            "pnl_pct": round(pnl_pct, 4),
        })
        self.state.sync_positions()
        self.state.update_drawdown()
        self.save()

        remaining = self.state.positions[code].shares
        indicator = "盈利" if fill.realized_pnl >= 0 else "亏损"
        print(f"[{indicator}] [减仓] {code} {pos.name}")
        print(f"       卖出净额: ¥{fill.net_amount:,.2f} ({sell_price:.2f} × {sell_shares}股)")
        print(f"       盈亏: ¥{fill.realized_pnl:+,.2f} ({pnl_pct:+.2%})")
        print(f"       剩余: {remaining}股  现金: ¥{self.state.total_cash:,.2f}")
        return True

    def close_all(
        self,
        fills: Mapping[str, tuple[float, int]] | None = None,
        *,
        trade_date: date | datetime | str | None = None,
    ):
        """Close positions only from ``{code: (fill_price, shares)}`` fills."""
        if not self.state.positions:
            print("当前无持仓")
            return 0
        if not fills:
            print("[拒绝] 清仓必须逐只提供实际成交价格和股数")
            return 0

        codes = list(self.state.positions.keys())
        closed = 0
        for code in codes:
            fill = fills.get(code)
            if not fill or len(fill) != 2:
                print(f"[拒绝] {code} 缺少实际成交价格和股数")
                continue
            sell_price, shares = fill
            if self.sell_partial(
                code, sell_price, shares, trade_date=trade_date
            ):
                closed += 1
        print(f"\n已清仓 {closed} 只股票")
        return closed

    def _try_fetch(self, code: str):
        """Try multiple akshare APIs in order. Returns (price, atr, source) or (None, None, '')."""
        import akshare as ak

        sd35 = (datetime.now() - timedelta(days=35)).strftime("%Y%m%d")
        ed = datetime.now().strftime("%Y%m%d")
        prefix = ("sh" if code.startswith(("6","5")) else
                  "bj" if code.startswith(("8","4")) else "sz")

        # API 1: stock_zh_a_daily (most reliable, but yesterday's close)
        for attempt in range(2):
            try:
                df = ak.stock_zh_a_daily(symbol=f"{prefix}{code}",
                                         start_date=sd35, end_date=ed, adjust="qfq")
                if df is not None and len(df) >= 15:
                    c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
                    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
                    return c.iloc[-1], tr.iloc[-14:].mean(), "daily"
            except Exception:
                time.sleep(0.6)

        # API 2: stock_zh_a_hist (today's intraday bar)
        for attempt in range(2):
            try:
                df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                        start_date=sd35, end_date=ed, adjust="qfq")
                if df is not None and len(df) >= 15:
                    df = df.rename(columns={"开盘":"open","收盘":"close","最高":"high","最低":"low","成交量":"volume"})
                    c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
                    n = len(c)
                    ch = c.iloc[:n-1] if n>14 else c; hh = h.iloc[:n-1] if n>14 else h; ll = l.iloc[:n-1] if n>14 else l
                    tr = pd.concat([hh-ll,(hh-ch.shift()).abs(),(ll-ch.shift()).abs()],axis=1).max(axis=1)
                    return c.iloc[-1], tr.iloc[-14:].mean(), "hist"
            except Exception:
                time.sleep(0.5)

        # API 3: stock_zh_a_spot (sina source, different domain)
        try:
            spot = ak.stock_zh_a_spot()
            row = spot[spot["代码"] == code]
            if len(row) > 0:
                price = float(row.iloc[0]["最新价"])
                # ATR: re-try daily for ATR only
                try:
                    df = ak.stock_zh_a_daily(symbol=f"{prefix}{code}",
                                             start_date=sd35, end_date=ed, adjust="qfq")
                    if df is not None and len(df) >= 15:
                        c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
                        tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
                        return price, tr.iloc[-14:].mean(), "sina"
                except Exception:
                    pass
                return price, None, "sina"
        except Exception:
            pass

        return None, None, ""

    def fetch_price_and_atr(self, code: str) -> tuple:
        """Fetch current price + ATR with multiple API fallbacks."""
        price, atr, source = self._try_fetch(code)
        if price is None:
            print(f"  [!] {code} 所有数据接口(东方财富×2 + 新浪)均失败")
        return price, atr

    def _read_cache_closes(self) -> dict:
        """Read latest close + ATR(14) per code from data_cache (offline)."""
        path = os.path.join(SCRIPT_DIR, "data_cache", "csi300_daily.parquet")
        if not os.path.exists(path):
            print("[!] 缺少 data_cache/csi300_daily.parquet, "
                  "请先运行 python data_engine.py --build 或 --update")
            return {}
        df = pd.read_parquet(path)
        df["code"] = df["code"].astype(str)
        latest = str(df["date"].max())[:10]
        print(f"[离线模式] mark 价来源: data_cache 最新 bar {latest} "
              f"(请确认该日期即你要标记的收盘日)")
        out = {}
        for code, sub in df.groupby("code"):
            sub = sub.sort_values("date")
            c = sub["close"].astype(float)
            h = sub["high"].astype(float)
            l = sub["low"].astype(float)
            tr = pd.concat([h - l, (h - c.shift()).abs(),
                            (l - c.shift()).abs()], axis=1).max(axis=1)
            out[code] = (float(c.iloc[-1]), float(tr.iloc[-14:].mean()))
        return out

    def update_all(self, offline_cache: bool = False):
        """Update all positions with current market prices.

        offline_cache=True 时不碰网络, 用 data_cache 最新收盘价标记,
        作为行情接口 (东财/新浪) 挂起时的兜底。
        """
        if not self.state.positions:
            print("当前无持仓")
            return

        cache_prices = self._read_cache_closes() if offline_cache else None

        print(f"\n{'='*70}")
        print(f"风控检查  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}"
              + ("  [离线]" if offline_cache else ""))
        print(f"熔断状态: {'🔴 熔断中' if self.state.circuit_breaker else '🟢 正常'}")
        print(f"{'='*70}")

        alerts = []
        for code, pos in list(self.state.positions.items()):
            if offline_cache:
                got = cache_prices.get(code)
                if got is None:
                    print(f"  [!] {code} 缓存中无数据, 跳过")
                    continue
                price, atr = got
            else:
                price, atr = self.fetch_price_and_atr(code)
                if price is None:
                    continue

            try:
                self.ledger.set_mark(code, price)
                pos.update(price, atr)
                pos._cost_basis = self.ledger.remaining_cost_basis(code)
            except PortfolioLedgerError as exc:
                print(f"  [!] {code} 行情无效: {exc}")
                continue
            mv = pos.market_value
            pnl = pos.unrealized_pnl_pct
            pct_of_portfolio = (
                mv / self.state.net_value * 100 if self.state.net_value > 0 else 0
            )

            # Status indicators
            stop_status = ""
            if pos.risk_signals:
                stop_status = "🔴 " + " | ".join(pos.risk_signals)
                alerts.append(f"{code}: {stop_status}")

            print(f"\n{pos.name or code} ({code})")
            print(f"  成本: ¥{pos.entry_price:.2f}  →  现价: ¥{price:.2f}  ({pnl:+.1%})")
            print(f"  市值: ¥{mv:,.0f}  ({pct_of_portfolio:.1f}% of portfolio)")
            print(f"  硬止损: ¥{pos.hard_stop:.2f}  |  移动止损: ¥{pos.trailing_stop:.2f}")
            print(f"  最高价: ¥{pos.peak_price:.2f}  |  ATR: ¥{pos.atr:.2f}")
            if pos.risk_signals:
                for s in pos.risk_signals:
                    print(f"  ⚠️  {s}")

        # ── 因子-价格背离检测 (信息性) ──────────────────────────────
        # 模型高分 (score>0) 但趋势因子转负 (trend_10d/macd_hist<0):
        # "超跌反弹预期"未获价格确认, 高分≠上涨确认, 止损纪律仍是唯一裁判。
        try:
            from p0_realtime_screener import screen_from_cache
            res = screen_from_cache(top_n=300)
            score_map = {}
            for idx, r in res.iterrows():
                code = str(idx)
                trend = r.get("trend_10d", 0.0) or 0.0
                macd = r.get("macd_hist", 0.0) or 0.0
                score_map[code] = (float(r["score"]), float(trend), float(macd))
            for code, pos in self.state.positions.items():
                if code not in score_map:
                    continue
                s, trend, macd = score_map[code]
                if s > 0 and (trend < 0 or macd < 0):
                    msg = (f"DIVERGENCE: 模型分{s:+.4f}>0 但趋势转负 "
                           f"(trend_10d={trend:+.4f}, macd_hist={macd:+.4f}) "
                           f"— 高分≠上涨确认, 以止损线为准")
                    pos.risk_signals.append(msg)
                    alerts.append(f"{code}: {msg}")
                    print(f"  ⚠️  {msg}")
        except Exception as e:
            print(f"  [!] 背离检测跳过: {e}")

        # Portfolio summary
        self.state.update_drawdown()
        self.state.last_update = datetime.now().isoformat()
        self.save()

        print(f"\n{'─'*70}")
        print(f"投资组合汇总:")
        print(f"  总市值: ¥{self.state.total_market_value:,.0f}")
        print(f"  浮动盈亏: ¥{self.state.total_unrealized_pnl:+,.0f}")
        print(f"  当前净值: ¥{self.state.net_value:,.0f}")
        print(f"  历史峰值: ¥{self.state.peak_value:,.0f}")
        print(f"  当前回撤: {self.state.drawdown_pct:+.1%}")
        print(f"  熔断状态: {'🔴 熔断' if self.state.circuit_breaker else '🟢 正常'}")

        if not self.state.circuit_breaker:
            remaining_capacity = self.state.net_value * 0.30
            print(f"  单票上限(30%): ¥{remaining_capacity:,.0f}")

        if alerts:
            print(f"\n⚠️ 风控告警 ({len(alerts)}条):")
            for a in alerts:
                print(f"  {a}")

    def check_position_size(self, code: str, proposed_cost: float) -> bool:
        """Pre-trade check: is the position within 30% limit?"""
        existing = self.state.positions.get(code)
        existing_mv = existing.market_value if existing else 0
        total_exposure = existing_mv + proposed_cost
        limit = self.state.net_value * 0.30
        if total_exposure > limit:
            print(f"[风控] {code}: 总敞口{total_exposure:,.0f} > 30%上限{limit:,.0f}")
            return False
        if self.state.circuit_breaker:
            print(f"[风控] 熔断中, 禁止开仓")
            return False
        return True

    def status(self):
        """Print current risk status."""
        print(f"\n{'='*60}")
        print(f"P2 风控状态  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*60}")
        print(f"总资金: ¥{self.state.total_cash:,.0f}")
        print(f"持仓数: {len(self.state.positions)}")
        print(f"熔断: {'🔴 ' + self.state.circuit_breaker_until if self.state.circuit_breaker else '🟢 正常'}")
        print(f"回撤: {self.state.drawdown_pct:+.1%}")

        if self.state.positions:
            print(f"\n{'Code':<10} {'Name':<10} {'PnL%':>8} {'Stop':>10} {'ATR':>8} {'Signals'}")
            print("-" * 60)
            for code, pos in self.state.positions.items():
                signals = "⚠️" if pos.risk_signals else "✓"
                print(f"{code:<10} {pos.name:<10} {pos.unrealized_pnl_pct:>+7.1%} "
                      f"¥{pos.trailing_stop:>8.2f} ¥{pos.atr:>7.2f} {signals}")

        # Sector concentration
        sectors = self._sector_exposure()
        if sectors:
            print(f"\n行业集中度:")
            for sec, pct in sorted(sectors.items(), key=lambda x: -x[1]):
                bar = "█" * int(pct / 2) + "░" * (20 - int(pct / 2))
                warn = " ⚠️ 超40%" if pct > 40 else ""
                print(f"  {sec:<10s} {pct:>5.1f}% [{bar}]{warn}")

        print(f"\n最近交易日志 ({min(5, len(self.state.trade_log))}条):")
        for entry in self.state.trade_log[-5:]:
            print(f"  {entry['date'][:10]} {entry['event']}: {entry.get('reason', entry.get('code', ''))}")

    def _sector_exposure(self) -> dict:
        """Calculate exposure by sector as % of portfolio."""
        sectors = {}
        for code, pos in self.state.positions.items():
            sec = _STOCK_SECTOR.get(code, "未知")
            sectors[sec] = sectors.get(sec, 0) + pos.market_value
        total_nav = self.state.net_value
        if total_nav <= 0:
            return {}
        return {k: v / total_nav * 100 for k, v in sectors.items()}


# ═══════════════════════════════════════════════════════════════
#  Phase 3.1: 仓位优化器 — Kelly + 市场状态 + 行业集中度
# ═══════════════════════════════════════════════════════════════

# A-share industry mapping (CSRC 2012 simplified)
_STOCK_SECTOR = {
    "600519": "食品饮料", "000858": "食品饮料", "002461": "食品饮料",
    "601838": "银行", "601398": "银行", "601939": "银行", "601988": "银行",
    "601995": "证券", "601066": "证券", "601236": "证券",
    "600941": "通信", "000063": "通信", "688009": "通信",
    "601088": "煤炭", "000983": "煤炭",
    "601100": "机械", "601698": "军工",
    "600741": "汽车",
    "601985": "电力", "600674": "电力",
    "600377": "交通", "601298": "交通",
    "002352": "物流", "000538": "医药",
    "601728": "通信", "600036": "银行",
    "600026": "交通", "600930": "电力", "002600": "电子",
}

def _lookup_sector(code: str) -> str:
    """Look up sector, with akshare fallback."""
    if code in _STOCK_SECTOR:
        return _STOCK_SECTOR[code]
    # Try akshare
    try:
        import akshare as ak
        info = ak.stock_individual_info_em(symbol=code)
        if info is not None and len(info) > 0:
            row = info[info["item"] == "行业"]
            if len(row) > 0:
                return str(row.iloc[0]["value"])
    except Exception:
        pass
    return "未知"


class PositionSizer:
    """
    仓位优化器: Kelly 公式 + 市场状态 + 行业集中度。

    公式:
      Position = Kelly_Frac × Regime_Mult × Score_Bonus
      最终受现金、单票30%和行业40%上限约束
    """

    def __init__(self, total_cash: float, positions: dict,
                 model_ic: float = 0.14, top_win_rate: float = 0.40):
        if (
            isinstance(total_cash, bool)
            or not isinstance(total_cash, (int, float))
            or not math.isfinite(total_cash)
            or total_cash < 0
        ):
            raise PortfolioLedgerError("total_cash must be a non-negative finite number")
        self.total_cash = float(total_cash)  # available cash compatibility name
        self.positions = positions
        self.model_ic = model_ic        # from P3 validation
        self.top_win_rate = top_win_rate  # from P3 validation

    @property
    def portfolio_value(self) -> float:
        """Equity implied by available cash and compatibility position views."""
        return self.total_cash + sum(p.market_value for p in self.positions.values())

    def kelly_fraction(self, win_prob: float, avg_win: float, avg_loss: float) -> float:
        """
        Kelly 公式: f* = (p*b - q) / b
        p = win_prob, b = avg_win/avg_loss, q = 1-p
        """
        if avg_loss == 0 or avg_win == 0:
            return 0.10  # conservative default

        b = abs(avg_win / avg_loss) if avg_loss != 0 else 2.0
        p = max(0.1, min(0.9, win_prob))
        q = 1 - p
        kelly = (p * b - q) / b
        # Use half-Kelly for safety (classic risk management)
        half_kelly = max(0.0, kelly * 0.5)
        return min(half_kelly, 0.25)  # cap at 25%

    def regime_multiplier(self, market_regime: str) -> float:
        """Market-regime-adaptive sizing."""
        return {"bull": 1.5, "sideways": 1.0, "bear": 0.40, "unknown": 0.75}.get(
            market_regime, 0.75
        )

    def score_bonus(self, model_score_percentile: float) -> float:
        """Bonus for top-ranked stocks."""
        if model_score_percentile >= 95:
            return 1.5
        elif model_score_percentile >= 90:
            return 1.2
        elif model_score_percentile >= 80:
            return 1.0
        else:
            return 0.7  # penalize low-ranked

    def current_used_pct(self) -> float:
        """Total marked exposure as a fraction of account equity."""
        total_mv = sum(p.market_value for p in self.positions.values())
        return total_mv / self.portfolio_value if self.portfolio_value > 0 else 0

    def sector_exposure_pct(self, code: str) -> float:
        """Current exposure to this stock's sector as % of equity."""
        sec = _lookup_sector(code)
        total_sec_mv = sum(
            p.market_value for c, p in self.positions.items()
            if _lookup_sector(c) == sec
        )
        return (
            total_sec_mv / self.portfolio_value * 100
            if self.portfolio_value > 0
            else 0
        )

    def suggest_size(
        self,
        code: str,
        entry_price: float,
        model_score_percentile: float = 50.0,
        market_regime: str = "sideways",
        win_prob: float | None = None,
    ) -> dict:
        """
        Calculate suggested position size.

        Args:
            code: stock code
            entry_price: planned entry price
            model_score_percentile: 0-100, from P0 ranking
            market_regime: 'bull'/'bear'/'sideways'
            win_prob: override win probability (default: from model top_win_rate)
        Returns:
            dict with suggested_shares, pct_of_portfolio, reasoning
        """
        if (
            isinstance(entry_price, bool)
            or not isinstance(entry_price, (int, float))
            or not math.isfinite(entry_price)
            or entry_price <= 0
        ):
            return {
                "code": code,
                "entry_price": entry_price,
                "suggested_pct": 0.0,
                "suggested_value": 0.0,
                "suggested_shares": 0,
                "kelly_fraction": 0.0,
                "regime_multiplier": self.regime_multiplier(market_regime),
                "score_bonus": self.score_bonus(model_score_percentile),
                "win_prob_est": 0.0,
                "reasoning": ["价格必须为正数"],
                "blocked": True,
                "block_reason": "价格必须为正数",
            }
        entry_price = float(entry_price)

        if win_prob is None:
            win_prob = self.top_win_rate * (model_score_percentile / 50.0)
            win_prob = max(0.15, min(0.65, win_prob))

        avg_win = abs(self.model_ic * 0.6)
        avg_loss = abs(self.model_ic * 0.35)
        kelly = self.kelly_fraction(win_prob, avg_win, avg_loss)
        regime_mult = self.regime_multiplier(market_regime)
        score_bonus = self.score_bonus(model_score_percentile)

        # Kelly already is a portfolio fraction; do not multiply it by an
        # additional 10% base allocation.
        desired_pct = max(0.0, kelly * regime_mult * score_bonus)
        equity = self.portfolio_value
        existing = self.positions.get(code)
        existing_mv = existing.market_value if existing else 0.0
        current_sector_pct = self.sector_exposure_pct(code)

        cash_headroom_pct = self.total_cash / equity if equity > 0 else 0.0
        stock_headroom_pct = max(0.0, (equity * 0.30 - existing_mv) / equity) if equity > 0 else 0.0
        sector_headroom_pct = max(0.0, 0.40 - current_sector_pct / 100.0)
        constrained_pct = min(
            desired_pct,
            cash_headroom_pct,
            stock_headroom_pct,
            sector_headroom_pct,
        )
        constrained_value = equity * constrained_pct
        minimum_shares = minimum_buy_shares(code)
        suggested_shares = int(constrained_value / entry_price / LOT_SIZE) * LOT_SIZE
        if suggested_shares < minimum_shares:
            suggested_shares = 0

        # Commission also has to fit available cash. Reduce whole lots until
        # the order is fundable; suggestions are either zero or at least one lot.
        while suggested_shares >= minimum_shares:
            gross = suggested_shares * entry_price
            if gross + _commission(gross) <= self.total_cash or math.isclose(
                gross + _commission(gross), self.total_cash, abs_tol=1e-9
            ):
                break
            suggested_shares -= LOT_SIZE

        position_value = suggested_shares * entry_price
        position_pct = position_value / equity if equity > 0 else 0.0
        blocked = suggested_shares < minimum_shares
        block_reason = ""
        if blocked:
            minimum_cost = entry_price * minimum_shares
            if self.total_cash < minimum_cost + _commission(minimum_cost):
                block_reason = f"可用现金不足最低{minimum_shares}股"
            elif stock_headroom_pct <= 0:
                block_reason = "单票仓位已达30%上限"
            elif sector_headroom_pct <= 0:
                block_reason = "行业仓位已达40%上限"
            elif kelly <= 0:
                block_reason = "Kelly比例为零"
            else:
                block_reason = "约束后的仓位不足一手"

        payoff_ratio = avg_win / avg_loss if avg_loss else 0.0
        reasoning = [
            f"Kelly: {kelly:.1%}  (p_win={win_prob:.0%}, b={payoff_ratio:.1f})",
            f"Regime: {market_regime} → ×{regime_mult:.2f}",
            f"Score: P{model_score_percentile:.0f} → ×{score_bonus:.2f}",
            f"已用仓位: {self.current_used_pct():.0%}, 行业敞口: {current_sector_pct:.0f}%",
            f"现金上限: ¥{self.total_cash:,.0f}, 单票剩余额度: {stock_headroom_pct:.1%}",
        ]

        return {
            "code": code,
            "entry_price": entry_price,
            "suggested_pct": round(position_pct * 100, 1),
            "suggested_value": round(position_value, 0),
            "suggested_shares": suggested_shares,
            "kelly_fraction": round(kelly, 3),
            "regime_multiplier": regime_mult,
            "score_bonus": round(score_bonus, 2),
            "win_prob_est": round(win_prob, 3),
            "reasoning": reasoning,
            "blocked": blocked,
            "block_reason": block_reason,
        }


def detect_regime_from_cache(code: str | None = None) -> str:
    """
    Detect current market regime from data cache.
    Uses CSI300 index or individual stock K-line.
    """
    try:
        from data_engine import load_cached_data
        from common_features import detect_market_regime

        if code:
            klines = load_cached_data(codes=[code], min_days=60)
            if code in klines:
                return detect_market_regime(klines[code]["close"], window=60)

        # Fallback: load a broad index proxy (several large-cap stocks)
        proxies = ["600519", "000858", "601398", "000063", "600036"]
        klines = load_cached_data(codes=proxies, min_days=60)
        if klines:
            # Average regime across proxies
            regimes = []
            for c, df in list(klines.items())[:5]:
                regimes.append(detect_market_regime(df["close"], window=60))
            # Majority vote
            from collections import Counter
            return Counter(regimes).most_common(1)[0][0]
    except Exception:
        pass
    return "sideways"


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P2 量化风控系统 v3.1")
    parser.add_argument("--check", action="store_true", help="检查所有持仓风控")
    parser.add_argument("--status", action="store_true", help="显示风控状态")
    parser.add_argument("--update", action="store_true", help="更新市价并检查")
    parser.add_argument("--mark-from-cache", action="store_true",
                        help="离线估值: 用 data_cache 最新收盘价标记 (行情接口挂起兜底)")
    parser.add_argument("--portfolio", type=float, help="设置总资金")
    parser.add_argument("--add", nargs=3, metavar=("CODE", "PRICE", "SHARES"),
                        help="新增持仓: CODE PRICE SHARES")
    parser.add_argument("--remove", metavar="CODE",
                        help="已停用；平仓请用 --sell CODE PRICE SHARES")
    parser.add_argument("--sell", nargs=3, metavar=("CODE", "PRICE", "SHARES"),
                        help="减仓: --sell CODE PRICE SHARES")
    parser.add_argument("--close-all", action="store_true",
                        help="清仓所有持仓")
    parser.add_argument("--name", default="", help="股票名称(配合--add/--remove)")
    parser.add_argument("--suggest-size", metavar="CODE", help="仓位建议: CODE")
    parser.add_argument("--price", type=float, help="买入价(配合--suggest-size)")
    parser.add_argument("--score-pct", type=float, default=50.0,
                        help="模型排名分位(配合--suggest-size, 默认50)")
    parser.add_argument("--regime", choices=["bull","bear","sideways","auto"],
                        default="auto", help="市场状态(默认自动检测)")
    args = parser.parse_args()

    rm = RiskManager()

    if args.suggest_size:
        # Detect regime
        regime = args.regime
        if regime == "auto":
            regime = detect_regime_from_cache(args.suggest_size)

        print(f"\n{'='*60}")
        print(f"仓位建议 — {args.suggest_size}")
        print(f"{'='*60}")
        print(f"市场状态: {regime}")

        sizer = PositionSizer(
            total_cash=rm.state.total_cash,
            positions=rm.state.positions,
        )

        price = args.price
        if price is None:
            # Try to fetch live price
            price, _ = rm.fetch_price_and_atr(args.suggest_size)
            if price is None:
                print("[!] 无法获取价格，请用 --price 指定")
                sys.exit(1)
            print(f"实时价: ¥{price:.2f}")

        result = sizer.suggest_size(
            code=args.suggest_size,
            entry_price=price,
            model_score_percentile=args.score_pct,
            market_regime=regime,
        )

        print(f"\n计算结果:")
        print(f"  Kelly比例: {result['kelly_fraction']:.1%}")
        print(f"  预估胜率: {result['win_prob_est']:.0%}")
        print(f"  建议仓位: {result['suggested_pct']:.1f}%")
        print(f"  建议金额: ¥{result['suggested_value']:,.0f}")
        print(f"  建议股数: {result['suggested_shares']}股 (整百)")
        print(f"\n计算逻辑:")
        for r in result['reasoning']:
            print(f"  • {r}")

        if result['blocked']:
            print(f"\n[禁止] 当前约束不允许开仓 (行业集中度/现金储备/持仓上限)")
        else:
            print(f"\n>> 开仓命令: python p2_risk_manager.py --add "
                  f"{args.suggest_size} {price:.2f} {result['suggested_shares']}")

    elif args.portfolio:
        rm.set_portfolio(args.portfolio)
    elif args.remove:
        print("[拒绝] --remove 无法确认成交股数；请用 --sell CODE PRICE SHARES")
    elif args.sell:
        code, price, shares = args.sell
        rm.sell_partial(code, float(price), int(shares))
    elif args.close_all:
        rm.close_all()
    elif args.add:
        code, price, shares = args.add
        rm.add_position(code, float(price), int(shares), args.name)
    elif args.update:
        rm.update_all()
    elif args.mark_from_cache:
        rm.update_all(offline_cache=True)
    elif args.check:
        rm.update_all()
    elif args.status:
        rm.status()
    else:
        rm.status()

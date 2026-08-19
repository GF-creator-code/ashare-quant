"""
P5: 实时监控 & 告警系统
======================
盘中实时拉取持仓行情，检查 P2 风控阈值，触发告警。
支持循环监控模式和单次检查模式。

用法：
  python p5_live_monitor.py --once           # 单次检查
  python p5_live_monitor.py --interval 60    # 每60秒循环监控
  python p5_live_monitor.py --dashboard      # 控制台仪表盘（单次）
  python p5_live_monitor.py --codes 000001,600519  # 监控指定股票
"""

import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import _proxy_bypass  # noqa — must be first, before akshare
import json, argparse, time, warnings
import numpy as np, pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Try rich for fancy display
try:
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    from rich.panel import Panel
    from rich.text import Text
    from rich.layout import Layout
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from common_features import compute_features, interpret_factor, compute_signal_strength

# P2 state integration
P2_STATE_FILE = os.path.join(SCRIPT_DIR, "p2_portfolio_state.json")


# ═══════════════════════════════════════════════════════════════
#  Data fetching
# ═══════════════════════════════════════════════════════════════

def _norm_code(value) -> str:
    """Normalize a stock code to six digits, stripping sh/sz/bj prefixes."""
    code = str(value)
    for prefix in ("sh", "sz", "bj"):
        if code.startswith(prefix):
            code = code[len(prefix):]
    return code.zfill(6)


def _to_float(value, default: float = 0.0) -> float:
    """Safely coerce a quote field to float."""
    try:
        if value is None or value == "-":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


_SPOT_CACHE: dict = {"ts": 0.0, "frame": None}
_SPOT_TTL_SECONDS = 30.0


def _load_live_spot() -> "pd.DataFrame | None":
    """Full-market live snapshot (sina spot), cached for a few seconds.

    盘中日线接口 (stock_zh_a_daily) 不更新当日 bar, 返回的是前一交易日
    收盘, 会误导盘中监控; 全市场快照提供最新价/今开/最高/最低/涨跌幅。
    """
    now = time.monotonic()
    if _SPOT_CACHE["frame"] is not None and now - _SPOT_CACHE["ts"] < _SPOT_TTL_SECONDS:
        return _SPOT_CACHE["frame"]
    try:
        import akshare as ak

        spot = ak.stock_zh_a_spot()
        if spot is not None and len(spot) > 0:
            _SPOT_CACHE.update(ts=time.monotonic(), frame=spot)
            return spot
    except Exception:
        pass
    return None


def _fetch_one_price(code: str) -> dict:
    """Fetch price for one stock — Tencent quote first, spot snapshot,
    then daily API as offline fallback.

    腾讯单票接口 (~1s, 数据最新, 已验证稳定) 首选; 新浪全市场快照
    每次全量抓取 ~13s 且偶发失败、快照还有数十秒延迟, 降为二级。
    """
    import akshare as ak

    code6 = _norm_code(code)

    # 首选: 腾讯实时行情 (qt.gtimg.cn, 逐只, 盘中有效)
    try:
        import requests as _requests

        prefix = ("sh" if code6.startswith("6") else
                  "bj" if code6.startswith(("8", "4")) else "sz")
        resp = _requests.get(f"https://qt.gtimg.cn/q={prefix}{code6}", timeout=8)
        resp.encoding = "gbk"
        payload = resp.text.split("=", 1)[1].strip('"\n;').split("~")
        price = _to_float(payload[3]) if len(payload) > 3 else 0.0
        if len(payload) >= 35 and price > 0:
            return {
                "price": price,
                "change_pct": _to_float(payload[32], 0.0) / 100.0,
                "open": _to_float(payload[5], price),
                "high": _to_float(payload[33], price),
                "low": _to_float(payload[34], price),
                "volume": _to_float(payload[6], 0.0) * 100.0,  # 腾讯单位: 手 → 股
                "name": str(payload[1]),
                "time": datetime.now().strftime("%H:%M:%S"),
            }
    except Exception:
        pass

    # 二级: 全市场实时快照 (含盘中最新价/今开/最高/最低/涨跌幅)
    spot = _load_live_spot()
    if spot is not None:
        spot_code = spot["代码"].map(_norm_code)
        row = spot.loc[spot_code == code6]
        if len(row) > 0:
            r = row.iloc[0]
            price = _to_float(r.get("最新价"))
            if price and price > 0:
                return {
                    "price": price,
                    "change_pct": _to_float(r.get("涨跌幅"), 0.0) / 100.0,
                    "open": _to_float(r.get("今开"), price),
                    "high": _to_float(r.get("最高"), price),
                    "low": _to_float(r.get("最低"), price),
                    "volume": _to_float(r.get("成交量"), 0.0),
                    "name": str(r.get("名称", "")),
                    "time": datetime.now().strftime("%H:%M:%S"),
                }

    # 兜底: 日线接口 (可能为前一交易日, 离线可用)
    ed = datetime.now().strftime("%Y%m%d")
    sd5 = (datetime.now() - timedelta(days=10)).strftime("%Y%m%d")
    try:
        prefix = ("sh" if code6.startswith(("6", "5")) else
                  "bj" if code6.startswith(("8", "4")) else "sz")
        df = ak.stock_zh_a_daily(symbol=f"{prefix}{code6}", start_date=sd5, end_date=ed, adjust="qfq")
        if df is not None and len(df) >= 2:
            last = df.iloc[-1]; prev = df.iloc[-2]
            price = float(last["close"])
            prev_close = float(prev["close"]) if prev["close"] else price
            return {
                "price": price,
                "change_pct": (price - prev_close) / prev_close if prev_close else 0,
                "open": float(last.get("open", price)),
                "high": float(last.get("high", price)),
                "low": float(last.get("low", price)),
                "volume": float(last.get("volume", 0)),
                "time": datetime.now().strftime("%H:%M:%S"),
            }
    except Exception:
        pass

    return {"error": "无法获取行情"}


def fetch_realtime_prices(codes: list[str], retries: int = 2) -> dict:
    """
    Fetch real-time prices for given stock codes.
    Uses multiple API fallbacks.
    Returns {code: {price, change_pct, volume, high, low, open, name, time}}
    """
    result = {}
    for code in codes:
        for attempt in range(max(1, retries)):
            data = _fetch_one_price(code)
            if "error" not in data:
                break
            if attempt < retries - 1:
                time.sleep(1.0 + attempt)  # 偶发网络抖动, 退避重试
        data["time"] = datetime.now().strftime("%H:%M:%S")
        result[code] = data
    return result


def fetch_intraday_klines(codes: list[str]) -> dict:
    """Fetch intraday K-line for factor computation (uses daily kline as approximation)."""
    import akshare as ak

    klines = {}
    ed = datetime.now().strftime("%Y%m%d")
    sd = (datetime.now() - timedelta(days=120)).strftime("%Y%m%d")

    for code in codes:
        try:
            prefix = (
                "sh" if (code.startswith("6") or code.startswith("5"))
                else ("bj" if (code.startswith("8") or code.startswith("4")) else "sz")
            )
            df = ak.stock_zh_a_daily(
                symbol=f"{prefix}{code}", start_date=sd, end_date=ed, adjust="qfq"
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "date": "date", "open": "open", "high": "high",
                    "low": "low", "close": "close", "volume": "volume",
                })
                df["date"] = pd.to_datetime(df["date"])
                klines[code] = df
        except Exception:
            pass
        time.sleep(0.03)

    return klines


# ═══════════════════════════════════════════════════════════════
#  P2 integration
# ═══════════════════════════════════════════════════════════════

def load_portfolio_state() -> dict | None:
    """Load P2 portfolio state if available."""
    if os.path.exists(P2_STATE_FILE):
        with open(P2_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def positions_from_state(state: dict) -> dict:
    """Build P5 position view from the canonical P2 ledger.

    P2 save() persists schema v2 (lots + p2_state metadata) and drops the
    legacy top-level ``positions`` dict, so derive entry/shares from lots and
    merge risk metadata from ``p2_state.positions``. Falls back to the legacy
    top-level view when present.
    """
    legacy = state.get("positions")
    if legacy:
        return legacy
    out = {}
    for code, lots in (state.get("lots") or {}).items():
        if not lots:
            continue
        shares = sum(int(lot["shares"]) for lot in lots)
        if shares <= 0:
            continue
        entry = (
            sum(float(lot["price"]) * int(lot["shares"]) for lot in lots) / shares
        )
        meta = (state.get("p2_state") or {}).get("positions", {}).get(code, {})
        out[code] = {
            "name": meta.get("name", ""),
            "entry_price": entry,
            "shares": shares,
            "hard_stop": meta.get("hard_stop", entry * 0.92),
            "trailing_stop": meta.get("trailing_stop", entry * 0.92),
            "peak_price": meta.get("peak_price", entry),
            "atr": meta.get("atr", 0),
            "risk_signals": meta.get("risk_signals", []),
        }
    return out


def check_p2_alerts(positions: dict, live_prices: dict, portfolio_state: dict) -> list[dict]:
    """
    Check all positions against P2 risk thresholds.
    Returns list of alert dicts.
    """
    alerts = []
    total_cash = portfolio_state.get("total_cash", 100000)

    for code, pos in positions.items():
        live = live_prices.get(code, {})
        if "error" in live:
            continue

        price = live.get("price")
        if price is None:
            continue

        entry = pos.get("entry_price", 0)
        hard_stop = pos.get("hard_stop", entry * 0.92)
        trailing_stop = pos.get("trailing_stop", entry * 0.92)
        peak = pos.get("peak_price", entry)
        atr = pos.get("atr", 0)
        shares = pos.get("shares", 0)

        pnl_pct = (price - entry) / entry if entry > 0 else 0
        mv = price * shares

        alert_level = "ok"
        alert_msgs = []

        # Hard stop check
        if price <= hard_stop:
            alert_level = "critical"
            alert_msgs.append(f"🔴 硬止损触发: {price:.2f} ≤ {hard_stop:.2f} (-8%)")

        # Trailing stop check
        elif price <= trailing_stop:
            alert_level = "warning"
            alert_msgs.append(f"🟠 移动止损触发: {price:.2f} ≤ {trailing_stop:.2f}")

        # Drawdown alert
        if pnl_pct <= -0.10:
            if alert_level == "ok":
                alert_level = "warning"
            alert_msgs.append(f"🟡 浮亏过大: {pnl_pct:+.1%}")

        # Position size alert
        pct_of_portfolio = mv / total_cash if total_cash else 0
        if pct_of_portfolio > 0.30:
            alert_msgs.append(f"🟠 仓位超限: {pct_of_portfolio:.1%} > 30%")

        # Update trailing stop based on live price
        new_trailing = trailing_stop
        if price > peak:
            new_peak = price
            if atr > 0:
                new_trailing = max(trailing_stop, new_peak - 2 * atr)
        else:
            new_peak = peak

        alerts.append({
            "code": code,
            "name": pos.get("name", live.get("name", "")),
            "price": price,
            "entry": entry,
            "pnl_pct": pnl_pct,
            "shares": shares,
            "hard_stop": hard_stop,
            "trailing_stop": trailing_stop,
            "new_trailing": round(new_trailing, 2),
            "mv": mv,
            "pct_portfolio": round(pct_of_portfolio * 100, 1),
            "level": alert_level,
            "messages": alert_msgs,
        })

    return alerts


# ═══════════════════════════════════════════════════════════════
#  Display
# ═══════════════════════════════════════════════════════════════

def display_alerts(alerts: list[dict], mode: str = "plain"):
    """Display risk alerts."""
    if not alerts:
        print("无持仓数据")
        return

    critical = [a for a in alerts if a["level"] == "critical"]
    warnings = [a for a in alerts if a["level"] == "warning"]
    ok = [a for a in alerts if a["level"] == "ok"]

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*70}")
    print(f"P5 实时监控  —  {now}")
    print(f"{'='*70}")

    if critical:
        print(f"\n🔴 严重告警 ({len(critical)}条):")
        for a in critical:
            print(f"  {a['code']} {a['name']}  "
                  f"现价 {a['price']:.2f}  |  浮亏 {a['pnl_pct']:+.1%}")
            for m in a["messages"]:
                print(f"    {m}")

    if warnings:
        print(f"\n🟠 警告 ({len(warnings)}条):")
        for a in warnings:
            print(f"  {a['code']} {a['name']}  "
                  f"现价 {a['price']:.2f}  |  浮亏 {a['pnl_pct']:+.1%}")

    if ok:
        print(f"\n🟢 正常 ({len(ok)}条):")
        for a in ok:
            print(f"  {a['code']} {a['name']}  "
                  f"现价 {a['price']:.2f}  |  浮盈 {a['pnl_pct']:+.1%}")

    # Portfolio summary
    total_mv = sum(a["mv"] for a in alerts)
    total_pnl = sum((a["price"] - a["entry"]) * a.get("shares", 0) for a in alerts)
    print(f"\n{'─'*70}")
    print(f"总持仓市值: ¥{total_mv:,.0f}  |  浮动盈亏: ¥{total_pnl:+,.0f}")
    print(f"告警: {len(critical)}严重 {len(warnings)}警告 {len(ok)}正常")


def display_table(alerts: list[dict]):
    """Display rich table or plain text table."""
    if HAS_RICH:
        console = Console()
        table = Table(title=f"P5 实时监控 — {datetime.now().strftime('%H:%M:%S')}")

        table.add_column("Code", style="cyan")
        table.add_column("Name")
        table.add_column("Price", justify="right")
        table.add_column("PnL%", justify="right")
        table.add_column("Stop", justify="right")
        table.add_column("Status")

        for a in alerts:
            status = {"ok": "🟢", "warning": "🟠", "critical": "🔴"}.get(a["level"], "?")
            pnl_style = "green" if a["pnl_pct"] >= 0 else "red"
            table.add_row(
                a["code"], a["name"][:8],
                f"{a['price']:.2f}",
                f"[{pnl_style}]{a['pnl_pct']:+.1%}[/{pnl_style}]",
                f"{a['trailing_stop']:.2f}",
                f"{status} {' | '.join(a['messages']) if a['messages'] else '正常'}",
            )

        console.print(table)
    else:
        display_alerts(alerts)


def display_dashboard(alerts: list[dict], factors_data: dict = None):
    """Show comprehensive dashboard."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n╔{'═'*68}╗")
    print(f"║ P5 量化监控仪表盘 {' ' * 48} ║")
    print(f"║ {now} {' ' * (68 - len(now))} ║")
    print(f"╠{'═'*68}╣")

    # Portfolio section
    total_mv = sum(a["mv"] for a in alerts)
    total_pnl = sum((a["price"] - a["entry"]) * a.get("shares", 0) for a in alerts)

    print(f"║ 持仓明细 {' ' * 58} ║")
    print(f"║ {'Code':<10} {'Name':<10} {'Price':>8} {'PnL%':>8} {'Stop':>8} {'状态':<12} ║")
    print(f"║ {'─'*58} ║")

    for a in alerts:
        status = {"ok": "🟢 正常", "warning": "🟠 注意", "critical": "🔴 危险"}.get(a["level"], "?")
        pnl_str = f"{a['pnl_pct']:+.1%}"
        print(f"║ {a['code']:<10} {a['name']:<10} {a['price']:>8.2f} {pnl_str:>8} "
              f"{a['trailing_stop']:>8.2f} {status:<12} ║")

    print(f"╠{'═'*68}╣")
    print(f"║ 总市值: ¥{total_mv:>12,.0f}  |  浮盈: ¥{total_pnl:>+12,.0f} {' '*7} ║")
    print(f"╚{'═'*68}╝")

    # Portfolio state summary
    state = load_portfolio_state()
    if state:
        dd = state.get("drawdown_pct", 0)
        cb = state.get("circuit_breaker", False)
        print(f"\n风控状态: {'🔴 熔断中' if cb else '🟢 正常'}  |  回撤: {dd:+.1%}")
        if state.get("circuit_breaker_until"):
            print(f"熔断截止: {state['circuit_breaker_until']}")


# ═══════════════════════════════════════════════════════════════
#  Monitor loop
# ═══════════════════════════════════════════════════════════════

def run_monitor_loop(interval: int = 60, codes: list[str] | None = None,
                     single_shot: bool = False):
    """Main monitor loop."""
    if codes is None:
        # Load codes from P2 state
        state = load_portfolio_state()
        if state and positions_from_state(state):
            codes = list(positions_from_state(state).keys())
        else:
            print("[!] 无持仓数据，请指定 --codes 或先设置 P2 持仓")
            return

    if not codes:
        print("[!] 无监控标的")
        return

    print(f"监控标的: {len(codes)} 只 — {', '.join(codes[:10])}{'...' if len(codes) > 10 else ''}")
    print(f"刷新间隔: {interval}s  |  模式: {'单次' if single_shot else '循环 (Ctrl+C 退出)'}")
    print()

    iteration = 0
    while True:
        iteration += 1
        t0 = time.time()

        try:
            # Fetch live prices
            live = fetch_realtime_prices(codes)
            success = sum(1 for v in live.values() if "error" not in v)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] #{iteration}  "
                  f"行情: {success}/{len(codes)} 成功  ", end="")

            # Load P2 state
            state = load_portfolio_state()
            if state:
                alerts = check_p2_alerts(positions_from_state(state), live, state)

                # Quick summary line
                critical = sum(1 for a in alerts if a["level"] == "critical")
                warning = sum(1 for a in alerts if a["level"] == "warning")
                if critical > 0:
                    print(f"🔴 {critical}严重告警!", end="")
                elif warning > 0:
                    print(f"🟠 {warning}警告", end="")
                else:
                    print(f"🟢 正常", end="")

                # Show PnL
                total_pnl = sum(
                    (a["price"] - a["entry"]) * a.get("shares", 0)
                    for a in alerts
                )
                print(f"  |  浮盈: ¥{total_pnl:+,.0f}", end="")

                # If alerts triggered, show detail
                if critical > 0 or warning > 0:
                    print()
                    for a in alerts:
                        if a["messages"]:
                            for m in a["messages"]:
                                print(f"  ⚠️  {a['code']} {a['name']}: {m}")
            else:
                # Simple display without P2
                print(f"  (无P2风控)", end="")
                for code, data in live.items():
                    if "error" not in data:
                        p = data.get("price", "?")
                        chg = data.get("change_pct", 0)
                        chg_str = f"{chg:+.2%}" if chg else ""
                        print(f"\n  {code}: ¥{p} {chg_str}", end="")

            print(f"  ({time.time()-t0:.1f}s)")

        except Exception as e:
            print(f"\n[!] 错误: {e}")

        if single_shot:
            break

        time.sleep(interval)


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P5 实时监控 & 告警系统")
    parser.add_argument("--once", action="store_true", help="单次检查（默认循环）")
    parser.add_argument("--interval", "-i", type=int, default=60, help="刷新间隔秒数")
    parser.add_argument("--dashboard", action="store_true", help="显示仪表盘")
    parser.add_argument("--codes", "-c", help="监控代码，逗号分隔")
    parser.add_argument("--factors", action="store_true", help="同时计算量化因子")
    args = parser.parse_args()

    codes = None
    if args.codes:
        codes = [c.strip() for c in args.codes.split(",")]

    try:
        if args.dashboard:
            # Full dashboard mode
            if codes is None:
                state = load_portfolio_state()
                if state and positions_from_state(state):
                    codes = list(positions_from_state(state).keys())

            if not codes:
                print("[!] 无持仓，请用 --codes 指定")
                sys.exit(0)

            live = fetch_realtime_prices(codes)
            state = load_portfolio_state() or {"positions": {}, "total_cash": 100000}
            alerts = check_p2_alerts(positions_from_state(state), live, state)

            # Optional: factor computation
            factors_data = None
            if args.factors:
                klines = fetch_intraday_klines(codes)
                if klines:
                    X = compute_features(klines, min_days=30)
                    factors_data = X

            display_dashboard(alerts, factors_data)

        elif args.once:
            run_monitor_loop(interval=args.interval, codes=codes, single_shot=True)
        else:
            run_monitor_loop(interval=args.interval, codes=codes, single_shot=False)

    except KeyboardInterrupt:
        print(f"\n监控已停止 — {datetime.now().strftime('%H:%M:%S')}")

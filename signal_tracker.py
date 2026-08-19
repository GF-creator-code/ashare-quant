# -*- coding: utf-8 -*-
"""每日信号跟踪器 — 模型 Top-N 名单的样本外表现验证

记录每日模型 Top-N 名单, 5 个交易日后从缓存回填实际收益,
统计胜率 / 平均收益 / 超额 (vs 全市场等权)。这是"模型信号是否
持续有效"的唯一事实来源 — 攒够 20+ 个交易日即可给出稳定结论。

用法:
  python signal_tracker.py --record --top 10   # 收盘后记录当日 Top10
  python signal_tracker.py --settle            # 回填已到期条目的 5 日收益
  python signal_tracker.py --report            # 统计报告

存储: data_cache/signal_tracker.json (gitignored)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRACKER_PATH = os.path.join(SCRIPT_DIR, "data_cache", "signal_tracker.json")
PARQUET_PATH = os.path.join(SCRIPT_DIR, "data_cache", "csi300_daily.parquet")
HORIZON = 5  # 5 个交易日后回填


def _load() -> dict:
    if os.path.exists(TRACKER_PATH):
        with open(TRACKER_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"entries": []}


def _save(data: dict) -> None:
    tmp = TRACKER_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, TRACKER_PATH)


def _load_parquet() -> pd.DataFrame:
    df = pd.read_parquet(PARQUET_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["code", "date"])


def _trading_dates(df: pd.DataFrame) -> list:
    return sorted(df["date"].unique())


def _latest_cache_date(df: pd.DataFrame) -> pd.Timestamp:
    return df["date"].max()


def record(top_n: int = 10) -> None:
    """用生产模型计算当日 Top-N 并记录。"""
    from p0_realtime_screener import screen_from_cache

    df = _load_parquet()
    latest = _latest_cache_date(df)
    data = _load()

    if any(e["date"] == str(latest.date()) for e in data["entries"]):
        print(f"  已有 {latest.date()} 的记录, 跳过 (--force 可覆盖)")
        return

    res = screen_from_cache(top_n=top_n)
    res = res.sort_values("score", ascending=False).head(top_n)
    top = [
        {"code": str(code), "score": float(row["score"])}
        for code, row in res.iterrows()
    ]
    data["entries"].append({
        "date": str(latest.date()),
        "top": top,
        "status": "pending",
    })
    _save(data)
    print(f"✓ 记录 {latest.date()} Top{len(top)}: "
          + ", ".join(f"{e['code']}({e['score']:+.4f})" for e in top[:5])
          + (" ..." if len(top) > 5 else ""))


def settle() -> None:
    """对 pending 条目, 5 个交易日后回填收益 + 全市场等权基准。"""
    df = _load_parquet()
    dates = _trading_dates(df)

    # 按 code 索引, 便于 O(1) 查价
    code_groups = {code: g for code, g in df.groupby("code")}
    all_codes = list(code_groups)

    def price_at(code: str, d: pd.Timestamp):
        g = code_groups[code]
        rows = g[g["date"] == d]
        return float(rows["close"].iloc[0]) if len(rows) else None

    def bench_ret(d0: pd.Timestamp, d1: pd.Timestamp) -> float | None:
        """全市场等权 (d0 收盘 → d1 收盘), 需要两只都有数据的股票。"""
        rets = []
        for code in all_codes:
            p0, p1 = price_at(code, d0), price_at(code, d1)
            if p0 and p1:
                rets.append(p1 / p0 - 1)
        return float(np.mean(rets)) if rets else None

    data = _load()
    n_settled = 0
    state_changed = False
    for entry in data["entries"]:
        if entry["status"] != "pending":
            continue
        d0 = pd.Timestamp(entry["date"])
        if d0 not in dates:
            print(f"  [!] {entry['date']} 不在缓存交易日中, 跳过")
            entry["status"] = "stale"
            state_changed = True
            continue
        pos = dates.index(d0)
        if pos + HORIZON >= len(dates):
            continue  # 未到期
        d1 = dates[pos + HORIZON]

        fwd = {}
        for item in entry["top"]:
            p0, p1 = price_at(item["code"], d0), price_at(item["code"], d1)
            if p0 and p1:
                fwd[item["code"]] = p1 / p0 - 1
        bench = bench_ret(d0, d1)
        if not fwd:
            continue
        entry["fwd"] = {k: round(v, 6) for k, v in fwd.items()}
        entry["bench"] = round(bench, 6) if bench is not None else None
        entry["status"] = "resolved"
        n_settled += 1
        state_changed = True
        print(f"✓ {entry['date']}: 回填 {len(fwd)} 只, "
              f"组合均 {np.mean(list(fwd.values())):+.2%}, "
              f"等权基准 {bench:+.2%}" if bench is not None else
              f"✓ {entry['date']}: 回填 {len(fwd)} 只 (无基准)")

    if state_changed:
        _save(data)
    else:
        print("  无可回填条目 (均为 5 交易日内, 未到期)")


def report() -> None:
    data = _load()
    resolved = [e for e in data["entries"] if e["status"] == "resolved"]
    if not resolved:
        print(f"尚无已回填条目 ({len(data['entries'])} 条记录, 均未到期或 pending)")
        return

    print(f"信号跟踪统计 — {len(resolved)} 个已回填交易日")
    print("=" * 66)
    header = f"{'信号日':<12}{'TopN':>5}{'组合5日':>9}{'等权基准':>9}{'超额':>8}{'胜率':>7}"
    print(header)
    print("-" * 66)
    excesses, combos, win_flags = [], [], []
    for e in sorted(resolved, key=lambda x: x["date"]):
        fwd = list(e.get("fwd", {}).values())
        combo = float(np.mean(fwd)) if fwd else float("nan")
        bench = e.get("bench")
        excess = combo - bench if bench is not None else float("nan")
        win = float(np.mean([1 if v > 0 else 0 for v in fwd])) if fwd else float("nan")
        combos.append(combo)
        excesses.append(excess)
        win_flags.append(win)
        print(
            f"{e['date']:<12}{len(fwd):>5}"
            f"{combo:>+8.2%}{bench:>+8.2%}" if bench is not None else
            f"{e['date']:<12}{len(fwd):>5}{combo:>+8.2%}{'N/A':>9}",
            end=""
        )
        print(f"{excess:>+8.2%}{win:>7.1%}" if not np.isnan(excess) else f"{'N/A':>8}{win:>7.1%}")

    print("-" * 66)
    print(f"平均组合 5 日收益: {np.mean(combos):+.2%}")
    valid_ex = [x for x in excesses if not np.isnan(x)]
    if valid_ex:
        print(f"平均超额 (vs 等权): {np.mean(valid_ex):+.2%}  "
              f"| 超额为正比例: {np.mean([1 if x > 0 else 0 for x in valid_ex]):.0%}")
    print(f"组合 5 日收益为正比例: {np.mean([1 if x > 0 else 0 for x in combos]):.0%}")
    print(f"平均个股胜率: {np.mean(win_flags):.1%}")
    print("=" * 66)
    print("说明: 每交易日收盘后 --record, 之后 --settle 自动回填。")


def main() -> None:
    parser = argparse.ArgumentParser(description="每日信号跟踪器")
    parser.add_argument("--record", action="store_true", help="记录当日 Top-N")
    parser.add_argument("--top", type=int, default=10, help="Top-N 数量 (默认10)")
    parser.add_argument("--settle", action="store_true", help="回填 5 日收益")
    parser.add_argument("--report", action="store_true", help="统计报告")
    args = parser.parse_args()

    if args.record:
        record(top_n=args.top)
    elif args.settle:
        settle()
    elif args.report:
        report()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

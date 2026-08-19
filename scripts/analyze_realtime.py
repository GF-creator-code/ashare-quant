# -*- coding: utf-8 -*-
"""持仓排名 + 可买性清单 (标准盘中/收盘流程第 5 步)

用法: python scripts/analyze_realtime.py   (任意目录下均可运行)
     python scripts/analyze_realtime.py --cash 50000   # 无账本时指定现金
- 持仓估值: 现金 + 持仓市值 + 权益 + 单票 30% 上限
- 持仓在股票池中的排名 (p0 模型分数)
- Top 可买性: 一手金额 ≤ 现金、≤ 单票 30% 上限、非已持仓

账本 p2_portfolio_state.json 为私有文件不随仓库分发; 缺失时持仓部分
跳过, 现金取 --cash (默认 100000), 并在输出中明确标注。
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from p0_realtime_screener import screen_from_cache

parser = argparse.ArgumentParser(description="持仓排名 + 可买性清单")
parser.add_argument("--cash", type=float, default=100000.0,
                    help="账本缺失时使用的现金 (默认 100000)")
args = parser.parse_args()

ledger_path = ROOT / "p2_portfolio_state.json"
if ledger_path.exists():
    with open(ledger_path, encoding="utf-8") as f:
        state = json.load(f)
    cash = state["cash_available"]
    lots = state["lots"]
else:
    print(f"[注] 未找到 {ledger_path.name} (私有账本, 不随仓库分发); "
          f"现金按 --cash = {args.cash:.0f}, 持仓为空\n")
    cash = args.cash
    lots = {}

parquet_path = ROOT / "data_cache" / "csi300_daily.parquet"
if not parquet_path.exists():
    print(f"[!] 缺少 {parquet_path}\n    请先运行: python data_engine.py --build")
    sys.exit(1)
df = pd.read_parquet(parquet_path)
df["date"] = pd.to_datetime(df["date"])
latest = df["date"].max()
today = df[df["date"] == latest]
px = today.set_index("code")["close"]
print(f"数据日期: {latest.date()}\n")

mv_total = 0.0
for code, lot_list in lots.items():
    shares = sum(l["shares"] for l in lot_list)
    cost = lot_list[0]["price"]
    cur = float(px.get(code, float("nan")))
    mv = shares * cur
    mv_total += mv
    pnl_pct = (cur / cost - 1) * 100
    print(f"持仓 {code} {shares}股 @{cost:.2f} → 现价 {cur:.2f}  "
          f"市值 {mv:.2f}  盈亏 {pnl_pct:+.2f}%")

equity = cash + mv_total
cap = 0.3 * equity
print(f"\n现金 {cash:.2f} + 持仓市值 {mv_total:.2f} = 权益 {equity:.2f}")
print(f"单票上限 30% = {cap:.2f}  现金买力 = {cash:.2f}")

# 持仓排名 + Top 可买性
res = screen_from_cache(top_n=300)
res = res.sort_values("score", ascending=False).reset_index()
res["rank"] = range(1, len(res) + 1)
if lots:
    print("\n持仓在 300 池中的位置:")
    for code in lots:
        row = res[res["code"].astype(str) == str(code)]
        if len(row):
            r = row.iloc[0]
            print(f"  {code} : #{int(r['rank'])}  score {r['score']:+.4f}  "
                  f"RSI {r.get('rsi_14', float('nan'))}  5dRet {r.get('mom_5d', float('nan')):+.2%}")

held = set(lots.keys())
print(f"\nTop 可买性 (一手=100股, 688为200股, 限额 {cap:.0f}, 仅正分数):")
for _, r in res.iterrows():
    code = str(r["code"])
    score = r["score"]
    if score <= 0:
        continue
    price = float(px.get(code, float("nan")))
    lot_size = 200 if code.startswith("688") else 100
    cost_one = price * lot_size
    if cost_one > cash or cost_one > cap:
        continue
    held_mark = " (已持)" if code in held else ""
    print(f"  #{int(r['rank'])} {code:<10} score {score:+.4f} "
          f"价 {price:>7.2f} {lot_size}股= {cost_one:>7.0f} ✓{held_mark}")

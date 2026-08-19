# -*- coding: utf-8 -*-
"""通过服务层接口审计模型盈利能力 (历史数据)

- 数据: data_cache/csi300_daily.parquet (全缓存)
- 模型: 生产模型 models/ensemble.pkl (47 特征), 逐调仓日 out-of-time 打分
- 特征: 与生产完全同源 — common_features._compute_ts_features 每只股票全历史
  算一次 (因果无前视), 调仓日切片 + _attach_cross_sectional 当日横截面
- 执行: BacktestEngine (T+1 开盘成交, 滑点 0.1%), ModelScoreStrategy
- 输出: Top5 / Top10 / Top20 三档 + 等权全市场基准

用法: python audit_profitability.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from quant.services.backtest import BacktestService
from quant.risk.backtest import BacktestEngine, ModelScoreStrategy
from common_features import _compute_ts_features, _attach_cross_sectional

t_total = time.time()
svc = BacktestService(initial_capital=100_000.0)

print("[1/4] 加载缓存 K 线...", flush=True)
klines = svc._load_klines()
n_stocks = len(klines)
all_dates = sorted({
    pd.Timestamp(d).normalize()
    for frame in klines.values()
    for d in frame["date"]
})
end = all_dates[-1].strftime("%Y-%m-%d")
start = all_dates[-min(180, len(all_dates))].strftime("%Y-%m-%d")
dates_in_range = [
    pd.Timestamp(d).strftime("%Y-%m-%d")
    for d in all_dates
    if pd.Timestamp(start) <= d <= pd.Timestamp(end)
]
print(f"     {n_stocks} 只股票, 审计区间 {start} ~ {end} ({len(dates_in_range)} 交易日)", flush=True)

print("[2/4] 每只股票全历史特征 (一次) + 逐调仓日 out-of-time 打分...", flush=True)
t0 = time.time()
ts_by_code = {}
for code, frame in klines.items():
    ts = _compute_ts_features(code, frame, min_days=60)
    if ts is not None and len(ts):
        ts["date"] = pd.to_datetime(ts["date"])
        ts_by_code[code] = ts.tail(400)  # 180 天审计区间 + 60 日窗口 + 余量
print(f"     特征表: {len(ts_by_code)} 只, 耗时 {time.time()-t0:.0f}s", flush=True)

model, imputer, feature_cols, kind = svc._load_model()
print(f"     模型: {kind}, {len(feature_cols)} 特征, imputer={type(imputer).__name__ if imputer is not None else None}", flush=True)


def snapshot(date: pd.Timestamp):
    """调仓日 t 的横截面特征 (只用 <= t 的行)。"""
    rows = {}
    for code, ts in ts_by_code.items():
        hist = ts[ts["date"] <= date]
        if len(hist) == 0:
            continue
        row = hist.iloc[-1].drop(labels=["date", "code"], errors="ignore")
        rows[code] = row
    if not rows:
        return None
    frame = pd.DataFrame(rows).T
    return _attach_cross_sectional(frame)


rebalance_dates = [
    pd.Timestamp(d) for d in dates_in_range[4::5]
]  # 第 5, 10, ... 个交易日调仓
scores_by_date = {}
for date in rebalance_dates:
    features = snapshot(date)
    if features is None or len(features) < 30:
        continue
    avail = [c for c in feature_cols if c in features.columns]
    X = features[avail]
    X = X.fillna(X.median())
    pred = model.predict(np.clip(X.values, -10, 10))
    scores_by_date[date.strftime("%Y-%m-%d")] = {
        str(code): float(s) for code, s in zip(X.index, pred)
    }
print(f"     调仓日分数: {len(scores_by_date)} 天, "
      f"每日均 {np.mean([len(v) for v in scores_by_date.values()]):.0f} 只, "
      f"耗时 {time.time()-t0:.0f}s", flush=True)

print("[3/4] 三档集中度回测 (T+1, 滑点0.1%)...", flush=True)
results = []
for top_n in (5, 10, 20):
    engine = BacktestEngine(
        start=start, end=end,
        initial_capital=100_000.0,
        slippage=0.001,
        enable_t1=True,
    )
    strategy = ModelScoreStrategy(scores_by_date, top_n=top_n, rebalance_freq=5)
    m = engine.run(strategy, klines)
    results.append((top_n, m))
    print(f"     Top{top_n:<3d} 完成: 收益 {m.get('total_return', float('nan')):+.2f}%", flush=True)

print("[4/4] 基准: 同期全市场等权...", flush=True)
closes = pd.DataFrame({
    c: frame.set_index("date")["close"] for c, frame in klines.items()
}).sort_index()
seg = closes.loc[pd.Timestamp(start):pd.Timestamp(end)].ffill().bfill()
bench = float((seg.iloc[-1] / seg.iloc[0] - 1).mean()) * 100.0

print()
print("=" * 82)
print(f"模型盈利能力审计 — {start} ~ {end}  (生产模型 {kind}, {n_stocks} 只, T+1, 含费用)")
print("=" * 82)
print(f"{'配置':<7}{'总收益':>9}{'年化':>9}{'夏普':>7}{'最大回撤':>9}{'成交':>7}{'胜率':>7}{'盈亏比':>8}{'成本/权益':>10}{'超额vs等权':>11}")
print("-" * 82)
for top_n, m in results:
    costs = float(m.get("total_transaction_costs", 0.0)) or 0.0
    equity = float(m.get("final_equity", 0.0)) or 1.0
    sharpe = m.get("sharpe_ratio")
    sharpe_s = f"{sharpe:>7.2f}" if sharpe is not None else "   N/A "
    excess = float(m.get("total_return", 0.0)) - bench
    print(
        f"Top{top_n:<6d}"
        f"{float(m.get('total_return', 0.0)):>+8.2f}%"
        f"{float(m.get('annual_return', 0.0)):>+8.2f}%"
        f"{sharpe_s}"
        f"{float(m.get('max_drawdown', 0.0)):>+8.2f}%"
        f"{int(m.get('total_fills', 0)):>7d}"
        f"{float(m.get('win_rate', 0.0)):>6.1f}%"
        f"{m.get('profit_factor') or float('nan'):>8.2f}"
        f"{costs / equity:>9.2f}%"
        f"{excess:>+10.2f}pct"
    )
print("-" * 82)
print(f"{'等权基准':<7}{bench:>+8.2f}%")
print("=" * 82)
print(f"总耗时: {time.time()-t_total:.0f}s")

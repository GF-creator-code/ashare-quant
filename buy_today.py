"""Quant v4.0 — 今日买入智能筛选"""
import sys, warnings, os, time, json
from pathlib import Path
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import _proxy_bypass
from discipline_config import load_discipline
import pandas as pd, numpy as np
from datetime import datetime

D = load_discipline()
CM, DL = D["common"], D["daily"]

t0 = time.time()
print('=' * 60)
print(f'  Quant v4.0 今日买入筛选  {datetime.now().strftime("%Y-%m-%d %H:%M")}')
print('=' * 60)

# 1. Update data
from data_engine import fetch_single_stock
df = pd.read_parquet(ROOT / 'data_cache' / 'csi300_daily.parquet')
df['date'] = pd.to_datetime(df['date'])
end_date = datetime.now().strftime('%Y%m%d')
latest_per_code = df.groupby('code')['date'].max()
codes_all = sorted(df['code'].unique().tolist())
need_upd = [c for c in codes_all if c in latest_per_code.index and 
            latest_per_code[c] < pd.Timestamp(datetime.now() - pd.Timedelta(days=2))]

print(f'[1/4] 数据更新: {len(need_upd)}只需更新...')
upd, fail = 0, 0
for i, code in enumerate(need_upd):
    sd = (latest_per_code[code] + pd.Timedelta(days=1)).strftime('%Y%m%d')
    try:
        new = fetch_single_stock(code, sd, end_date, max_retries=1)
        if new is not None and not new.empty:
            df = pd.concat([df, new], ignore_index=True)
            upd += 1
    except:
        fail += 1
    if i % 3 == 2:
        time.sleep(0.12)
if upd > 0:
    df = df.drop_duplicates(subset=['code', 'date'])
    df.to_parquet(ROOT / 'data_cache' / 'csi300_daily.parquet', index=False)
print(f'  OK: {upd}更新/{fail}失败, {time.time()-t0:.0f}s')

# 2. Factors
print('[2/4] 因子计算...')
from quant.factors.compute import compute_single_stock, cross_sectional_zscore, winsorize_mad

latest = df['date'].max()
klines, feats_raw = {}, {}
for code, group in df.groupby('code'):
    hist = group[group['date'] <= latest].sort_values('date')
    if len(hist) >= 60:
        klines[code] = hist
        fv = compute_single_stock(code, hist, min_days=60)
        if fv is not None:
            feats_raw[code] = fv

feats_df = pd.DataFrame(feats_raw.values(), index=feats_raw.keys())
feats_df = feats_df.drop(columns=['code'], errors='ignore')
feats_df = feats_df.fillna(feats_df.median())
for col in feats_df.columns:
    feats_df[col] = winsorize_mad(feats_df[col])
feats_z = cross_sectional_zscore(feats_df)
composite = feats_z.mean(axis=1)
print(f'  {len(feats_z)}只 x {feats_z.shape[1]}因子, {time.time()-t0:.0f}s')

# 3. Smart filter
print('[3/4] 智能筛选...')
try:
    with open(ROOT / 'data_cache' / 'csi300_meta.json') as f:
        stock_names = json.load(f).get('names', {})
except:
    stock_names = {}

candidates = []
for code in feats_z.index:
    row = feats_z.loc[code]
    hist = klines[code]
    close = float(hist['close'].iloc[-1])
    prev_close = float(hist['close'].iloc[-2]) if len(hist) >= 2 else close
    chg = (close - prev_close) / prev_close * 100
    high20 = float(hist['high'].iloc[-20:].max())
    z = composite[code]
    rsi_z = row.get('rsi_14', 0)
    mom20_z = row.get('mom_20d', 0)
    volr10_z = row.get('volr_10d', 0)
    mdd_z = row.get('mdd_20d', 0)
    bb_z = row.get('bb_pct_b', 0)
    dist = (high20 - close) / high20 * 100

    if (z > DL["z_min"] and rsi_z < DL["rsi_z_max"] and
            mom20_z > DL["mom20_z_min"] and dist > DL["dist_min"] and
            volr10_z > DL["volr10_z_min"]):
        score = z * 0.35 + mom20_z * 0.25 - rsi_z * 0.15 + mdd_z * 0.15 - bb_z * 0.10
        candidates.append({
            'code': code, 'name': stock_names.get(code, ''),
            'close': close, 'chg': chg, 'z': z, 'score': score,
            'mom20_z': mom20_z, 'rsi_z': rsi_z, 'dist': dist,
        })

candidates.sort(key=lambda x: x['score'], reverse=True)
print(f'  初选: {len(candidates)}只')

print(f'\n  {"-"*78}')
print(f'  {"排名":<4s} {"代码":<10s} {"名称":<14s} {"价格":>8s} {"涨跌":>8s} {"综合z":>7s} {"距前高":>7s} {"评分":>6s}')
print(f'  {"-"*78}')
for i, c in enumerate(candidates[:12], 1):
    star = chr(11088) if i <= 3 else '  '
    print(f'  {star}{i:<3d} {c["code"]:<10s} {c["name"]:<14s} {c["close"]:>8.2f} {c["chg"]:>+7.2f}% {c["z"]:>+7.3f} {c["dist"]:>6.1f}% {c["score"]:>6.2f}')

# 4. Best pick P1
pick = candidates[0]
code = pick['code']
print(f'\n[4/4] 最佳买入标的: {code} {pick["name"]}')
print('=' * 60)

from quant.factors.definitions import FACTOR_META, FACTOR_CATEGORIES
row = feats_z.loc[code]
hist = klines[code]
c = float(hist['close'].iloc[-1])
prev = float(hist['close'].iloc[-2]) if len(hist) >= 2 else c
chg_pct = (c - prev) / prev * 100
h20 = float(hist['high'].iloc[-20:].max())
l20 = float(hist['low'].iloc[-20:].min())
v_now = float(hist['volume'].iloc[-1])
v_20 = float(hist['volume'].iloc[-20:].mean())

print(f'  现价: {c:.2f} ({chg_pct:+.2f}%)')
print(f'  20日: {l20:.2f} ~ {h20:.2f} | 量比: {v_now/v_20:.2f}x')

for cat_name, cat_data in FACTOR_CATEGORIES.items():
    cat_factors = [f for f in cat_data['factors'] if f in row.index]
    if not cat_factors:
        continue
    cat_scores = [(f, row[f]) for f in cat_factors]
    cat_scores.sort(key=lambda x: abs(x[1]), reverse=True)
    
    items = []
    for fname, zval in cat_scores[:4]:
        meta = FACTOR_META.get(fname)
        name = meta[0] if meta else fname
        pct = (feats_z[fname] < zval).mean() * 100
        if zval > 1.0:
            sig = '+'
        elif zval > 0.3:
            sig = '~'
        elif zval > -0.3:
            sig = '.'
        elif zval > -1.0:
            sig = '-'
        else:
            sig = '!'
        items.append(f'{sig}{name}(P{pct:.0f})')
    
    print(f'  {cat_data["label"]:<8s}: {"  ".join(items)}')

strong = int((row > 1.0).sum())
mild = int(((row > 0.3) & (row <= 1.0)).sum())
neut = int(((row >= -0.3) & (row <= 0.3)).sum())
weak = int(((row < -0.3) & (row >= -1.0)).sum())
vweak = int((row < -1.0).sum())

print(f'\n  多空分解: {strong}极强 {mild}偏强 {neut}中性 {weak}偏弱 {vweak}极弱')
print(f'  综合z-score: {composite[code]:+.3f}')

# Buy zone (参数来自 discipline.json / 内置默认)
buy_lo = round(c * (1 + DL["buy_lo"]), 2)
buy_hi = round(c * (1 + DL["buy_hi"]), 2)
stop = round(c * (1 - CM["hard_stop_pct"]), 2)
target = round(c * (1 + DL["target_pct"]), 2)

print(f'\n  操作参考:')
print(f'    买入区间: {buy_lo:.2f} ~ {buy_hi:.2f} ({DL["buy_hi"]:.0%} ~ {DL["buy_lo"]:.0%})')
print(f'    止损:      {stop:.2f} (-{CM["hard_stop_pct"]:.0%})')
print(f'    目标:      {target:.2f} (+{DL["target_pct"]:.0%})')
print(f'    仓位:      {CM["position_pct"][0]:.0%}-{CM["position_pct"][1]:.0%}')

elapsed = time.time() - t0
print(f'\n{"="*60}')
print(f'  完成! {elapsed:.0f}s | 数据: {latest.date()}')
print(f'{"="*60}')

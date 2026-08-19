"""P1 因子锚定 — 今日真实数据"""
import warnings, os, json
warnings.filterwarnings('ignore')
os.environ['QUANT_LOG_LEVEL'] = 'WARNING'
import numpy as np, pandas as pd
from datetime import datetime

print('=' * 62)
print(f'  P1 因子锚定 — 今日真实数据 {datetime.now().strftime("%Y-%m-%d %H:%M")}')
print('=' * 62)

df = pd.read_parquet('data_cache/csi300_daily.parquet')
df['date'] = pd.to_datetime(df['date'])

try:
    with open('data_cache/csi300_meta.json', 'r') as f:
        stock_names = json.load(f).get('names', {})
except:
    stock_names = {}

from quant.factors.compute import FactorComputer, compute_single_stock, cross_sectional_zscore, winsorize_mad
from quant.factors.definitions import FACTOR_META, FACTOR_CATEGORIES

latest_date = df['date'].max()
all_feats, klines_all = {}, {}

for code, group in df.groupby('code'):
    hist = group[group['date'] <= latest_date].sort_values('date')
    if len(hist) >= 60:
        klines_all[code] = hist
        fv = compute_single_stock(code, hist, min_days=60)
        if fv is not None:
            all_feats[code] = fv

feats_df = pd.DataFrame(all_feats.values(), index=all_feats.keys())
feats_df = feats_df.drop(columns=['code'], errors='ignore')
feats_df = feats_df.fillna(feats_df.median())
for col in feats_df.columns:
    feats_df[col] = winsorize_mad(feats_df[col])
feats_z = cross_sectional_zscore(feats_df)

composite = feats_z.mean(axis=1).sort_values(ascending=False)

print(f'\n  数据日期: {latest_date.date()} | {len(feats_z)}只股票')
print(f'\n  今日综合排名 Top-20:')
print(f'  {"排名":<5s} {"代码":<10s} {"名称":<14s} {"综合z":>8s} {"涨跌":>8s} {"信号"}')
print(f'  {"-"*60}')
for rank, (code, score) in enumerate(composite.head(20).items(), 1):
    name = stock_names.get(code, '')
    hist = klines_all.get(code)
    if hist is not None and len(hist) >= 2:
        chg = (float(hist['close'].iloc[-1]) - float(hist['close'].iloc[-2])) / float(hist['close'].iloc[-2]) * 100
    else:
        chg = 0
    sig = '🟢🟢' if score > 1.5 else ('🟢' if score > 0.8 else ('🟡' if score > 0 else '🔴'))
    print(f'  {rank:<5d} {code:<10s} {name:<14s} {score:>+8.3f} {chg:>+7.2f}% {sig}')

# Deep dive on 600160
code = '600160'
print(f'\n{"="*62}')
print(f'  深度分析: {code} {stock_names.get(code,"")}')
print(f'{"="*62}')

if code in feats_z.index:
    row = feats_z.loc[code]
    hist = klines_all[code]
    
    c = float(hist['close'].iloc[-1])
    c_prev = float(hist['close'].iloc[-2])
    chg = (c - c_prev) / c_prev * 100
    high20 = float(hist['high'].iloc[-20:].max())
    low20 = float(hist['low'].iloc[-20:].min())
    vol_today = float(hist['volume'].iloc[-1])
    vol20 = float(hist['volume'].iloc[-20:].mean())
    
    print(f'  收盘: {c:.2f} ({chg:+.2f}%)')
    print(f'  20日区间: {low20:.2f} ~ {high20:.2f}')
    if vol20 > 0:
        print(f'  量比: {vol_today/vol20:.2f}x')
    
    for cat_name, cat_data in FACTOR_CATEGORIES.items():
        cat_factors = [f for f in cat_data['factors'] if f in row.index]
        if not cat_factors:
            continue
        print(f'\n  >> {cat_data["label"]} ({len(cat_factors)}因子)')
        for fname in cat_factors:
            zval = row[fname]
            meta = FACTOR_META.get(fname)
            if meta is None:
                continue
            pct = (feats_z[fname] < zval).mean() * 100
            bar = chr(9608) * int(pct/5) + chr(9617) * (20 - int(pct/5))
            if zval > 1.5: interp = '+++'
            elif zval > 0.5: interp = '++ '
            elif zval > -0.5: interp = ' ~ '
            elif zval > -1.5: interp = '-- '
            else: interp = '---'
            print(f'    {meta[0]:<14s} z={zval:+6.2f} {interp} P{pct:5.1f} [{bar}]')
    
    strong = int((row > 1.0).sum())
    mild = int(((row > 0.5) & (row <= 1.0)).sum())
    weak = int(((row < -0.5) & (row >= -1.0)).sum())
    vweak = int((row < -1.0).sum())
    total_z = row.mean()
    
    print(f'\n  {"-"*50}')
    print(f'  多空分解: {strong}极强 {mild}偏强 {weak}偏弱 {vweak}极弱')
    print(f'  综合z-score: {total_z:+.3f}')
    
    if total_z > 1.0:
        verdict = '强烈看多'
    elif total_z > 0.5:
        verdict = '看多'
    elif total_z > 0:
        verdict = '偏多'
    elif total_z > -0.5:
        verdict = '偏空'
    else:
        verdict = '看空'
    print(f'  判定: {verdict}')
    
    top3 = row.nlargest(3)
    bot3 = row.nsmallest(3)
    print(f'  最强因子: {" | ".join(f"{k}({v:+.1f})" for k,v in top3.items())}')
    print(f'  最弱因子: {" | ".join(f"{k}({v:+.1f})" for k,v in bot3.items())}')

print(f'\n{"="*62}')
print(f'  数据日期: {latest_date.date()} | 今日已收盘')
print(f'{"="*62}')

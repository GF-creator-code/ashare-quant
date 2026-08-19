"""Quant v4.0 — 盘中实时买入筛选"""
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
CM, IN = D["common"], D["intraday"]

T0 = time.time()
NOW = datetime.now()
print('=' * 60)
print(f'  Quant v4.0 实时盘中筛选  {NOW.strftime("%Y-%m-%d %H:%M")}')
print(f'  市场状态: {"交易中" if NOW.weekday()<5 and 930<=NOW.hour*100+NOW.minute<=1500 else "已收盘"}')
print('=' * 60)

# ── 1. 实时行情 ──
print('[1/4] 拉取实时行情...')
import akshare as ak

t1 = time.time()
try:
    spot = ak.stock_zh_a_spot_em()
    spot_dict = {}
    for _, row in spot.iterrows():
        code = str(row['代码'])
        try:
            spot_dict[code] = {
                'price': float(row['最新价']),
                'chg_pct': float(row['涨跌幅']),
                'volume': float(row['成交量']),
                'high': float(row['最高']),
                'low': float(row['最低']),
                'open': float(row['今开']),
                'name': str(row.get('名称', '')),
            }
        except:
            pass
    print(f'  获取 {len(spot_dict)} 只股票实时行情, {time.time()-t1:.1f}s')
except Exception as e:
    print(f'  spot_em 失败: {e}, 尝试备选...')
    try:
        spot = ak.stock_zh_a_spot()
        spot_dict = {}
        for _, row in spot.iterrows():
            code = str(row['代码'])
            try:
                spot_dict[code] = {
                    'price': float(row['最新价']),
                    'chg_pct': float(row['涨跌幅']),
                    'volume': float(row['成交量']),
                    'high': float(row['最高']),
                    'low': float(row['最低']),
                    'open': float(row['今开']),
                    'name': str(row.get('名称', '')),
                }
            except:
                pass
        print(f'  备选成功: {len(spot_dict)}只, {time.time()-t1:.1f}s')
    except Exception as e2:
        print(f'  实时行情全部失败: {e2}')
        spot_dict = {}

# ── 2. 加载历史+合并今日 ──
print('[2/4] 合并历史+今日数据...')
df = pd.read_parquet(ROOT / 'data_cache' / 'csi300_daily.parquet')
df['date'] = pd.to_datetime(df['date'])

today_str = NOW.strftime('%Y-%m-%d')
codes_with_spot = set(spot_dict.keys()) & set(df['code'].unique())
print(f'  匹配: {len(codes_with_spot)}只有实时价+历史数据')

# Add today's intraday bar to klines
klines = {}
for code in codes_with_spot:
    hist = df[df['code'] == code].sort_values('date')
    if len(hist) < 60:
        continue
    
    s = spot_dict[code]
    today_row = pd.DataFrame([{
        'date': pd.Timestamp(today_str),
        'open': s['open'],
        'high': s['high'],
        'low': s['low'],
        'close': s['price'],
        'volume': s['volume'],
        'code': code,
    }])
    full = pd.concat([hist, today_row], ignore_index=True)
    klines[code] = full

print(f'  有效股票: {len(klines)}只 (历史>=60天)')

# ── 3. 因子计算 ──
print('[3/4] 实时因子计算...')
from quant.factors.compute import compute_single_stock, cross_sectional_zscore, winsorize_mad

t2 = time.time()
feats_raw = {}
for code, hist in klines.items():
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
print(f'  {len(feats_z)}只 x {feats_z.shape[1]}因子, {time.time()-t2:.1f}s')

# ── 4. 智能筛选 ──
print('[4/4] 实时智能筛选...')
candidates = []
for code in feats_z.index:
    row = feats_z.loc[code]
    hist = klines[code]
    close = spot_dict[code]['price']
    chg = spot_dict[code]['chg_pct']
    high20 = max(float(hist['high'].iloc[-20:].max()), spot_dict[code]['high'])
    name = spot_dict[code].get('name', '')
    z = composite[code]
    rsi_z = row.get('rsi_14', 0)
    mom20_z = row.get('mom_20d', 0)
    volr10_z = row.get('volr_10d', 0)
    mdd_z = row.get('mdd_20d', 0)
    bb_z = row.get('bb_pct_b', 0)
    adx_z = row.get('adx_14', 0)
    trend_z = row.get('trend_10d', 0)
    dist = (high20 - close) / high20 * 100

    # Stricter real-time filters (参数来自 discipline.json / 内置默认)
    if (z > IN["z_min"] and rsi_z < IN["rsi_z_max"] and
            mom20_z > IN["mom20_z_min"] and dist > IN["dist_min"] and
            volr10_z > IN["volr10_z_min"] and chg < IN["chg_max"]):
        
        score = (z * 0.30 + mom20_z * 0.20 + trend_z * 0.15 + 
                adx_z * 0.10 + mdd_z * 0.10 - rsi_z * 0.10 - bb_z * 0.05)
        candidates.append({
            'code': code, 'name': name, 'close': close, 'chg': chg,
            'z': z, 'score': score, 'mom20_z': mom20_z, 'rsi_z': rsi_z,
            'dist': dist, 'trend_z': trend_z, 'adx_z': adx_z,
        })

candidates.sort(key=lambda x: x['score'], reverse=True)
print(f'  通过筛选: {len(candidates)}只')

print(f'\n  {"─"*85}')
print(f'  {"排名":<4s} {"代码":<10s} {"名称":<12s} {"现价":>8s} {"涨幅":>7s} {"综合z":>7s} {"距前高":>7s} {"趋势":>6s} {"评分":>6s}')
print(f'  {"─"*85}')
for i, c in enumerate(candidates[:15], 1):
    s = chr(11088) if i <= 3 else '  '
    print(f'  {s}{i:<3d} {c["code"]:<10s} {c["name"]:<12s} {c["close"]:>8.2f} {c["chg"]:>+6.2f}% {c["z"]:>+7.3f} {c["dist"]:>6.1f}% {c["trend_z"]:>+6.2f} {c["score"]:>6.2f}')

# Best pick deep analysis
if candidates:
    pick = candidates[0]
    code = pick['code']
    print(f'\n{"="*60}')
    print(f'  🥇 最佳标的: {code} {pick["name"]}')
    print(f'{"="*60}')
    
    row = feats_z.loc[code]
    hist = klines[code]
    c = pick['close']
    chg_pct = pick['chg']
    h20 = max(float(hist['high'].iloc[-20:].max()), spot_dict[code]['high'])
    l20 = min(float(hist['low'].iloc[-20:].min()), spot_dict[code]['low'])
    v_now = spot_dict[code]['volume']
    v_20 = float(hist['volume'].iloc[-20:].mean())
    
    print(f'  现价: {c:.2f} ({chg_pct:+.2f}%)')
    print(f'  20日: {l20:.2f} ~ {h20:.2f} | 量比: {v_now/v_20:.2f}x')
    
    from quant.factors.definitions import FACTOR_META, FACTOR_CATEGORIES
    
    # Category summary
    for cat_name, cat_data in FACTOR_CATEGORIES.items():
        cat_factors = [f for f in cat_data['factors'] if f in row.index]
        if not cat_factors:
            continue
        cat_scores = [(f, row[f]) for f in cat_factors]
        cat_scores.sort(key=lambda x: abs(x[1]), reverse=True)
        
        items = []
        for fname, zval in cat_scores[:3]:
            meta = FACTOR_META.get(fname)
            name = meta[0] if meta else fname
            pct = (feats_z[fname] < zval).mean() * 100
            if zval > 1.0: sig = '+'
            elif zval > 0.3: sig = '~'
            elif zval > -0.3: sig = '.'
            elif zval > -1.0: sig = '-'
            else: sig = '!'
            items.append(f'{sig}{name} P{pct:.0f}')
        
        print(f'  {cat_data["label"]:<8s}: {"  ".join(items)}')
    
    strong = int((row > 1.0).sum())
    mild = int(((row > 0.3) & (row <= 1.0)).sum())
    neut = int(((row >= -0.3) & (row <= 0.3)).sum())
    weak = int(((row < -0.3) & (row >= -1.0)).sum())
    vweak = int((row < -1.0).sum())
    
    print(f'\n  多空: {strong}↑↑ {mild}↑ {neut}~ {weak}↓ {vweak}↓↓ | z={composite[code]:+.3f}')
    
    # Today-specific buy zone (参数来自 discipline.json / 内置默认)
    buy = round(c * (1 + IN["buy_pct"]), 2)
    stop = round(c * (1 - CM["hard_stop_pct"]), 2)
    target = round(c * (1 + IN["target_pct"]), 2)

    print(f'\n  操作建议 (今日盘中):')
    print(f'    现价: {c:.2f}  |  建议买入: <= {buy:.2f} ({IN["buy_pct"]:.1%})')
    print(f'    止损: {stop:.2f} (-{CM["hard_stop_pct"]:.0%})  |  目标: {target:.2f} (+{IN["target_pct"]:.0%})')
    print(f'    仓位: {CM["position_pct"][0]:.0%}-{CM["position_pct"][1]:.0%}')
    
    # Also show #2 and #3
    if len(candidates) >= 3:
        print(f'\n  {"─"*50}')
        print(f'  备选:')
        for i in [1, 2]:
            c2 = candidates[i]
            print(f'  #{i+1} {c2["code"]} {c2["name"]:<12s} {c2["close"]:.2f} ({c2["chg"]:+.2f}%) z={c2["z"]:+.3f} 评分={c2["score"]:.2f}')

elapsed = time.time() - T0
print(f'\n{"="*60}')
print(f'  实时筛选完成! {elapsed:.0f}s | {NOW.strftime("%H:%M:%S")}')
print(f'{"="*60}')

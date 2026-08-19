"""
Quant v4.0 正式回测脚本 — 5日前向收益，无前视偏差。
"""
import sys, time, warnings, os
warnings.filterwarnings('ignore')
os.environ['QUANT_LOG_LEVEL'] = 'WARNING'
import numpy as np, pandas as pd
from scipy.stats import spearmanr

t_total = time.time()
print('=' * 62)
print('  Quant v4.0 正式回测 (5日前向收益, 无前视偏差)')
print('=' * 62)

# ═══ 1. 加载数据 ═══
print('\n[1/6] 加载数据...')
df = pd.read_parquet('data_cache/csi300_daily.parquet')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['code', 'date'])
print(f'  300只股票, {df["date"].nunique()}个交易日')

# ═══ 2. 滚动因子 + 5日标签 ═══
print('[2/6] 滚动因子计算 + 5日标签 (逐日对齐)...')
from quant.factors.compute import compute_single_stock, winsorize_mad, cross_sectional_zscore

HORIZON = 5
MIN_DAYS = 120

dates = sorted(df['date'].unique())
train_cutoff = pd.Timestamp('2025-06-30')
train_dates = [d for d in dates if d <= train_cutoff][-252:]
test_dates = [d for d in dates if d > train_cutoff]

print(f'  训练期: {train_dates[0].date()} ~ {train_dates[-1].date()} ({len(train_dates)}天)')
print(f'  测试期: {test_dates[0].date()} ~ {test_dates[-1].date()} ({len(test_dates)}天)')

# 缓存股票数据
stock_factors = {}
for code in df['code'].unique():
    stock_factors[code] = df[df['code'] == code].sort_values('date')

# 训练集: 采样 (每5天一次减少计算)
t0 = time.time()
X_train_list, y_train_list = [], []
sample_dates_train = train_dates[::5]
for d in sample_dates_train:
    day_feats, day_labels = {}, {}
    for code, stock_df in stock_factors.items():
        hist = stock_df[stock_df['date'] <= d]
        if len(hist) < MIN_DAYS:
            continue
        future = stock_df[stock_df['date'] > d]
        if len(future) < HORIZON:
            continue
        # Purge: 5 日标签不得跨入测试期 (训练样本 label_end <= train_cutoff)
        if future["date"].iloc[HORIZON - 1] > train_cutoff:
            continue
        fwd_price = float(future['close'].iloc[HORIZON - 1])
        curr_price = float(hist['close'].iloc[-1])
        fwd_ret = (fwd_price - curr_price) / (curr_price + 1e-10)

        fv = compute_single_stock(code, hist, min_days=MIN_DAYS)
        if fv is not None and not np.isnan(fwd_ret):
            day_feats[code] = fv
            day_labels[code] = fwd_ret

    if len(day_feats) >= 50:
        feats_df = pd.DataFrame(day_feats.values(), index=day_feats.keys())
        feats_df = feats_df.drop(columns=['code'], errors='ignore')
        feats_df = feats_df.fillna(feats_df.median())
        for col in feats_df.columns:
            feats_df[col] = winsorize_mad(feats_df[col])
        feats_z = cross_sectional_zscore(feats_df)

        labels_arr = np.array([day_labels[c] for c in feats_df.index])
        X_train_list.append(feats_z.values)
        y_train_list.append(labels_arr)

X_train = np.vstack(X_train_list)
y_train = np.concatenate(y_train_list)
print(f'  训练集: {len(y_train)}条样本, {time.time()-t0:.0f}s')

# 测试集
t0 = time.time()
X_test_list, y_test_list, test_meta = [], [], []
sample_dates_test = test_dates[::5]
for d in sample_dates_test:
    day_feats, day_labels = {}, {}
    for code, stock_df in stock_factors.items():
        hist = stock_df[stock_df['date'] <= d]
        if len(hist) < MIN_DAYS:
            continue
        future = stock_df[stock_df['date'] > d]
        if len(future) < HORIZON:
            continue
        fwd_price = float(future['close'].iloc[HORIZON - 1])
        curr_price = float(hist['close'].iloc[-1])
        fwd_ret = (fwd_price - curr_price) / (curr_price + 1e-10)

        fv = compute_single_stock(code, hist, min_days=MIN_DAYS)
        if fv is not None and not np.isnan(fwd_ret):
            day_feats[code] = fv
            day_labels[code] = fwd_ret

    if len(day_feats) >= 30:
        feats_df = pd.DataFrame(day_feats.values(), index=day_feats.keys())
        feats_df = feats_df.drop(columns=['code'], errors='ignore')
        feats_df = feats_df.fillna(feats_df.median())
        for col in feats_df.columns:
            feats_df[col] = winsorize_mad(feats_df[col])
        feats_z = cross_sectional_zscore(feats_df)

        labels_arr = np.array([day_labels[c] for c in feats_df.index])
        X_test_list.append(feats_z.values)
        y_test_list.append(labels_arr)
        test_meta.append((d, list(feats_df.index)))

X_test = np.vstack(X_test_list)
y_test = np.concatenate(y_test_list)
print(f'  测试集: {len(y_test)}条样本, {time.time()-t0:.0f}s')

# ═══ 3. 模型训练 ═══
print(f'\n[3/6] 模型训练 (CV 5-fold)...')
from quant.models.trainer import ModelTrainer

t0 = time.time()
trainer = ModelTrainer(use_optuna=False, use_mlflow=False, n_cv_splits=5)
result = trainer.train(X_train, y_train)
train_time = time.time() - t0

cv_ic = result['cv_mean_ic']
print(f'  CV IC: {cv_ic:.4f} +/- {result["cv_std_ic"]:.4f}')

# 测试集
pred_test = trainer.predict(X_test)
mask = ~(np.isnan(y_test) | np.isnan(pred_test))
test_ic, _ = spearmanr(y_test[mask], pred_test[mask])
print(f'  Test IC: {test_ic:.4f}')

# 每个采样日 (date -> {code: score})，供 ModelScoreStrategy 回测交易
scores_by_date = {}
row = 0
for d, codes in test_meta:
    n = len(codes)
    scores_by_date[d] = dict(zip(codes, pred_test[row:row + n]))
    row += n

order = np.argsort(pred_test)[::-1]
top20_ret = np.mean(y_test[order[:20]])
bot20_ret = np.mean(y_test[order[-20:]])
spread = top20_ret - bot20_ret
top_win = np.mean(y_test[order[:20]] > 0)
print(f'  Top20收益: {top20_ret:.4f}  |  Bottom20: {bot20_ret:.4f}  |  Spread: {spread:.4f}')
print(f'  Top20胜率: {top_win:.1%}')
print(f'  训练耗时: {train_time:.1f}s')

imp = trainer.feature_importance()
top5_str = " | ".join(f"{r['feature']}({r['pct']:.1f}%)" for _, r in imp.head(5).iterrows())
print(f'  Top5因子: {top5_str}')

# ═══ 4. 因子IC ═══
print(f'\n[4/6] 因子IC分析...')
from quant.factors.validation import factor_ic_summary

X_train_df = pd.DataFrame(X_train, columns=[f'f{i}' for i in range(X_train.shape[1])])
ic_report = factor_ic_summary(X_train_df, pd.Series(y_train))
healthy = (ic_report['status'] == 'HEALTHY').sum()
weak = (ic_report['status'] == 'WEAK').sum()
negative = (ic_report['status'] == 'NEGATIVE').sum()
print(f'  有效:{healthy} | 弱效:{weak} | 反向:{negative}')
for _, r in ic_report.head(5).iterrows():
    print(f'  {r["factor"]:20s} IC={r["ic"]:+.4f}  P(IC>0)={r["p_positive"]:.1%}  {r["status"]}')

# ═══ 5. 回测 ═══
print(f'\n[5/6] 事件驱动回测 (模型信号 Top10 等权, 5日调仓, T+1 开盘成交, 万2.5佣金, 0.1%印花税, 0.1%滑点)...')
from quant.risk.backtest import BacktestEngine

# 真实模型信号回测: 每个调仓日取当日模型分数 Top10 等权。
# ModelScoreStrategy 负责整手预算、买不起的剔除+权重再分配、旧持仓清零。
from quant.risk.backtest import ModelScoreStrategy

klines = {}
for code, grp in df.groupby('code'):
    klines[code] = grp.sort_values('date')

strategy = ModelScoreStrategy(scores_by_date, top_n=10, rebalance_days=5)
if scores_by_date:
    first_key = next(iter(scores_by_date))
    print(
        f'  分数表: {len(scores_by_date)} 个调仓日, '
        f'首个 {first_key}, 当日 {len(scores_by_date[first_key])} 只'
    )
else:
    print('  [!] 分数表为空 — 回测将不会产生任何交易')
engine = BacktestEngine(
    start='2025-07-01', end='2026-06-30',
    initial_capital=100000,
    commission=0.00025,
    slippage=0.001,
    stamp_tax=0.001,
)

t0 = time.time()
bt_result = engine.run(strategy, klines)
bt_time = time.time() - t0

print(f'  回测耗时: {bt_time:.1f}s')
print(f'  {"-" * 50}')
print(f'  总收益率:   {bt_result["total_return"]:>+8.2f}%')
print(f'  年化收益率: {bt_result["annual_return"]:>+8.2f}%')
sharpe = bt_result.get("sharpe_ratio")
if sharpe is not None:
    print(f'  夏普比率:   {sharpe:>8.2f}')
else:
    print('  夏普比率:   N/A (净值无波动)')
print(f'  最大回撤:   {bt_result["max_drawdown"]:>8.2f}%')
print(f'  胜率:       {bt_result["win_rate"]:>8.1f}%')
pf = bt_result.get("profit_factor")
if pf:
    print(f'  盈亏比:     {pf:>8.2f}')
print(f'  交易次数:   {bt_result["total_trades"]:>8d}')
total_cost = bt_result["total_commission"] + bt_result["total_stamp_tax"] + bt_result["total_slippage"]
print(f'  交易成本:   {total_cost:>8,.0f}')
print(f'  最终权益:   {bt_result["final_equity"]:>12,.2f}')

# 基准对比: 同期全市场等权 (非复权持有)
pivot = df[df["date"].isin([test_dates[0], test_dates[-1]])].pivot(
    index="code", columns="date", values="close"
).dropna()
bench_ret = (pivot.iloc[:, -1] / pivot.iloc[:, 0] - 1).mean()
print(f'  同期等权基准: {bench_ret:>+8.2%}  (超额 {bt_result["total_return"] - bench_ret * 100:>+8.2f}pct)')

# ═══ 6. 模型校准 ═══
print(f'\n[6/6] 模型校准 (Conformal Prediction)...')
from quant.models.calibration import ModelCalibrator

cal = ModelCalibrator()
cal.fit(y_test, pred_test)
lower, upper = cal.interval(pred_test[:100], alpha=0.10)
interval_width = np.mean(upper - lower)
coverage = np.mean((y_test[:100] >= lower) & (y_test[:100] <= upper))
print(f'  90%置信区间宽度: {interval_width:.4f}')
print(f'  实际覆盖率: {coverage:.1%} (目标90%)')

# 总结
print()
print('=' * 62)
print(f'  回测完成! 总耗时: {time.time()-t_total:.0f}s')
print()
print('  关键指标总结:')
print(f'    模型 Test IC: {test_ic:.4f} ({"有效" if test_ic > 0.03 else "弱效"})')
print(f'    模型 Spread:  {spread:.4f} (Top20-Bottom20)')
print(f'    回测夏普:    {bt_result["sharpe_ratio"]:.2f}')
print(f'    回测收益:    {bt_result["total_return"]:+.1f}%')
print('=' * 62)

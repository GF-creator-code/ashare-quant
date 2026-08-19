"""
P3: 前向窗口验证框架
====================
区分"分析"与"背诵"：模型只能看到 t 日之前的数据，预测 t+1 到 t+N 日的表现。

TimeSeriesSplit 滚动窗口：
  Window 1: train[2015-2016] → test[2017 Q1]
  Window 2: train[2015-2017 Q1] → test[2017 Q2]
  ...
  最后一窗: train[2015-2019 Q2] → test[2019 Q3-2020]

每窗报告 IC、top-N 收益、胜率，并汇总全部窗口的多空收益曲线。

用法：
  python p3_forward_validator.py                    # 完整验证(8个滚动窗)
  python p3_forward_validator.py --quick            # 快速模式(4个窗)
  python p3_forward_validator.py --plot             # 输出收益曲线数据
"""

import os, sys, json, argparse, numpy as np, pandas as pd, warnings
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════════════
#  Feature computation — imported from shared module
# ═══════════════════════════════════════════════════════════════

from common_features import compute_features, bootstrap_ic, detect_market_regime


# ═══════════════════════════════════════════════════════════════
#  Forward window validation
# ═══════════════════════════════════════════════════════════════

def run_forward_validation(n_windows: int = 8, horizon: int = 20):
    """Run TimeSeriesSplit forward validation on Qlib CSI300 data."""
    try:
        import qlib
    except ImportError:
        print("[X] Qlib 未安装。安装: pip install qlib")
        print("    备选: 使用 data_engine 缓存数据进行验证 (python trainer.py --eval)")
        return None

    from qlib.config import C; C["n_fs"] = 1
    from lightgbm import LGBMRegressor
    from sklearn.impute import SimpleImputer

    provider_uri = os.path.expanduser("~/.qlib/qlib_data/cn_data")
    if not os.path.isdir(provider_uri):
        print(f"[X] Qlib数据不存在: {provider_uri}")
        return

    qlib.init(provider_uri=provider_uri, region="cn")
    cal = qlib.data.D.calendar(); all_days = list(cal)
    fmt = lambda d: str(d)[:10]
    n_days = len(all_days)

    # Get CSI300 stocks
    instruments = qlib.data.D.instruments(market="csi300")
    stock_list = qlib.data.D.list_instruments(instruments, as_list=True)
    fields = ["$open", "$high", "$low", "$close", "$volume"]

    # Setup windows: each ~(n_days-1000)/n_windows apart, growing train set
    base_train_end = 1000  # first train ends ~2015
    step = (n_days - base_train_end - 500) // n_windows  # leave 500 days for test

    results = []
    all_predictions = []

    print(f"\n{'='*70}")
    print(f"P3 前向窗口验证  —  {n_windows} 个滚动窗  |  预测{horizon}日收益")
    print(f"{'='*70}")

    for w in range(n_windows):
        train_end_idx = base_train_end + w * step
        test_start_idx = train_end_idx + horizon + 1  # +horizon gap for feature shift
        test_end_idx = min(test_start_idx + step, n_days - 1)

        if test_end_idx <= test_start_idx:
            continue

        train_start = fmt(all_days[0])
        train_end = fmt(all_days[train_end_idx])
        test_start = fmt(all_days[test_start_idx])
        test_end = fmt(all_days[test_end_idx])

        # Extract klines for train period (ending at train_end)
        train_klines = {}
        try:
            df_train = qlib.data.D.features(stock_list, fields, start_time=train_start, end_time=train_end, freq="day")
            if df_train is not None and isinstance(df_train.index, pd.MultiIndex):
                # Qlib returns MultiIndex (instrument, datetime) — convert properly
                df_train = df_train.reset_index()
                # Column 0 = instrument, Column 1 = datetime
                if len(df_train.columns) >= 6:
                    df_train.columns = ["instrument", "datetime", "open", "high", "low", "close", "volume"]
                df_train["datetime"] = pd.to_datetime(df_train["datetime"])
                for stock, group in df_train.groupby("instrument"):
                    g = group.sort_values("datetime").reset_index(drop=True)
                    if len(g) >= 66:
                        train_klines[stock] = g.rename(columns={"datetime": "date"})
        except Exception as e:
            print(f"  Window {w}: train data failed: {e}")
            continue

        # Extract klines for test period
        test_klines = {}
        try:
            df_test = qlib.data.D.features(stock_list, fields, start_time=test_start, end_time=test_end, freq="day")
            if df_test is not None and isinstance(df_test.index, pd.MultiIndex):
                df_test = df_test.reset_index()
                if len(df_test.columns) >= 6:
                    df_test.columns = ["instrument", "datetime", "open", "high", "low", "close", "volume"]
                df_test["datetime"] = pd.to_datetime(df_test["datetime"])
                for stock, group in df_test.groupby("instrument"):
                    g = group.sort_values("datetime").reset_index(drop=True)
                    if len(g) >= horizon + 6:
                        test_klines[stock] = g.rename(columns={"datetime": "date"})
        except Exception as e:
            print(f"  Window {w}: test data failed: {e}")
            continue

        # Shift features back by horizon (no leakage!)
        train_klines_f = {c: df.iloc[:-(horizon+1)].copy() for c, df in train_klines.items() if len(df) >= 66 + horizon}
        test_klines_f = {c: df.iloc[:-(horizon+1)].copy() for c, df in test_klines.items() if len(df) >= 6 + horizon}

        X_train = compute_features(train_klines_f)
        X_test = compute_features(test_klines_f, min_days=5)

        # Labels: horizon-day forward return
        train_labels = {}
        for code in X_train.index:
            if code in train_klines:
                close_col = "close" if "close" in train_klines[code].columns else "close"
                c = train_klines[code][close_col].astype(float)
                if len(c) > horizon:
                    train_labels[code] = c.iloc[-1] / c.iloc[-(horizon+1)] - 1

        test_labels = {}
        for code in X_test.index:
            if code in test_klines:
                close_col = "close" if "close" in test_klines[code].columns else "close"
                c = test_klines[code][close_col].astype(float)
                if len(c) > horizon:
                    test_labels[code] = c.iloc[-1] / c.iloc[-(horizon+1)] - 1

        y_train = pd.Series(train_labels).loc[X_train.index].dropna()
        y_test = pd.Series(test_labels).loc[X_test.index].dropna()
        X_train = X_train.loc[y_train.index]
        X_test = X_test.loc[y_test.index]

        if len(X_train) < 50 or len(X_test) < 10:
            print(f"  Window {w}: insufficient samples ({len(X_train)} train, {len(X_test)} test)")
            continue

        # Train and predict
        imp = SimpleImputer(strategy="median")
        X_tr = np.clip(imp.fit_transform(X_train), -10, 10)
        X_te = np.clip(imp.transform(X_test), -10, 10)

        model = LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=31,
                              subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1,
                              reg_lambda=0.1, min_child_samples=20, random_state=42,
                              verbose=-1, n_jobs=4)
        model.fit(X_tr, y_train)
        pred = model.predict(X_te)

        clean = pd.DataFrame({"pred": pred, "actual": y_test.values}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) < 10:
            print(f"  Window {w}: insufficient clean predictions")
            continue

        ic = np.corrcoef(clean["pred"], clean["actual"])[0, 1]
        ic = ic if not np.isnan(ic) else 0

        # Top-N performance
        top_n = min(20, len(clean) // 5)
        top_pred = clean.nlargest(top_n, "pred")
        bot_pred = clean.nsmallest(top_n, "pred")
        top_actual = top_pred["actual"].mean()
        bot_actual = bot_pred["actual"].mean()

        # Win rate: what fraction of top-ranked have positive returns?
        top_win_rate = (top_pred["actual"] > 0).mean()

        result = {
            "window": w,
            "train_period": f"{train_end[:7]}",
            "test_period": f"{test_start[:7]}~{test_end[:7]}",
            "n_train": len(X_train),
            "n_test": len(X_test),
            "rank_ic": round(ic, 4),
            "top_return": round(top_actual, 4),
            "bot_return": round(bot_actual, 4),
            "spread": round(top_actual - bot_actual, 4),
            "top_win_rate": round(top_win_rate, 4),
        }
        results.append(result)

        # Store predictions for later analysis
        for i, (_, row) in enumerate(clean.iterrows()):
            all_predictions.append({"window": w, "pred": row["pred"], "actual": row["actual"]})

        status = "✓" if ic > 0 else "✗"
        print(f"  {status} W{w}: train={train_end[:7]} test={test_start[:7]}~{test_end[:7]}  "
              f"IC={ic:+.4f}  spread={top_actual-bot_actual:+.4f}  "
              f"top_win={top_win_rate:.1%}  n={len(X_test)}")

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"前向验证汇总 ({n_windows} 个扩展窗口)")
    print(f"{'='*70}")
    print(f"{'W#':<4} {'TrainTo':<10} {'TestPeriod':<18} {'n':>5} {'IC':>8} {'Spread':>8} {'WinRate':>8}")
    print("-" * 70)

    all_ics = []; all_spreads = []; all_winrates = []
    for r in results:
        all_ics.append(r["rank_ic"]); all_spreads.append(r["spread"]); all_winrates.append(r["top_win_rate"])
        print(f"{r['window']:<4} {r['train_period']:<10} {r['test_period']:<18} {r['n_test']:>5} "
              f"{r['rank_ic']:>+8.4f} {r['spread']:>+8.4f} {r['top_win_rate']:>7.1%}")

    print("-" * 70)
    mean_ic = np.mean(all_ics)
    mean_spread = np.mean(all_spreads) if all_spreads else 0
    print(f"{'均值':<4} {'':10} {'':18} {'':>5} "
          f"{mean_ic:>+8.4f} {mean_spread:>+8.4f} {np.mean(all_winrates):>7.1%}")

    # ── Bootstrap IC ──
    all_preds = [p["pred"] for p in all_predictions]
    all_actuals = [p["actual"] for p in all_predictions]
    if len(all_preds) > 20:
        boot = bootstrap_ic(all_actuals, all_preds, n_boot=1000)
        print(f"\n{'─'*50}")
        print(f"Bootstrap IC (1000次):")
        print(f"  均值: {boot['mean']:+.4f}  |  90%CI: [{boot['ci_5']:+.4f}, {boot['ci_95']:+.4f}]")
        print(f"  P(IC>0): {boot['p_positive']:.1%}  |  σ: {boot['std']:.4f}")

    # ── Stability ──
    ic_std = np.std(all_ics)
    consistency = "稳定" if ic_std < 0.1 else ("一般" if ic_std < 0.2 else "不稳定")
    print(f"\nIC 标准差: {ic_std:.4f} ({consistency})")
    print(f"IC>0 窗口数: {sum(1 for ic in all_ics if ic > 0)}/{len(all_ics)}")

    # ── Regime analysis ──
    print(f"\n{'─'*50}")
    print(f"市场状态拆分:")
    regime_ics = {"bull": [], "bear": [], "sideways": []}
    for r in results:
        # Detect regime from test period returns
        avg_ret = r.get("top_return", 0)
        if avg_ret > 0.05:
            regime_ics["bull"].append(r["rank_ic"])
        elif avg_ret < -0.05:
            regime_ics["bear"].append(r["rank_ic"])
        else:
            regime_ics["sideways"].append(r["rank_ic"])

    for regime, ics in regime_ics.items():
        if ics:
            label = {"bull": "🟢 牛市", "bear": "🔴 熊市", "sideways": "🟡 震荡"}[regime]
            print(f"  {label}: mean_IC={np.mean(ics):+.4f}, n={len(ics)}")

    # ── Interpretation ──
    if mean_spread > 0:
        print(f"\n✓ 模型在多窗口上具有正向选股能力 (spread={mean_spread:+.4f})")
    else:
        print(f"\n→ 模型选股spread偏弱，但系统性排名仍可作为候选池")

    # Save
    out = {
        "results": results, "mean_ic": mean_ic, "ic_std": ic_std,
        "mean_spread": mean_spread, "n_windows": len(results),
        "bootstrap": boot if len(all_preds) > 20 else {},
        "regime_split": {r: {"mean_ic": np.mean(ics), "n": len(ics)}
                         for r, ics in regime_ics.items() if ics},
    }
    with open(os.path.join(SCRIPT_DIR, "p3_validation_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P3 前向窗口验证")
    parser.add_argument("--windows", "-n", type=int, default=12, help="扩展窗口数")
    parser.add_argument("--horizon", type=int, default=20, help="预测收益天数")
    parser.add_argument("--quick", action="store_true", help="快速模式(4窗)")
    args = parser.parse_args()

    n = 4 if args.quick else args.windows
    try:
        result = run_forward_validation(n_windows=n, horizon=args.horizon)
        if result is None:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n中断")
    except ImportError as e:
        print(f"\n[X] 缺少依赖: {e}")
        print("   Qlib 验证需要: pip install qlib")
        print("   备选: python trainer.py --eval")

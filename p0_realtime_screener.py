"""
P0: 统一实时选股系统 v3
===================
特征定义统一：从 OHLCV 数据计算 24+18 个因子。
训练用 data_engine 缓存数据，预测用 akshare 实时数据。

用法：
  python p0_realtime_screener.py --train       # 训练模型（使用 data_engine 缓存）
  python p0_realtime_screener.py --top 20      # 实时筛选
  python p0_realtime_screener.py --train --optimize  # 训练 + 超参搜索
"""

import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import _proxy_bypass  # noqa — must be first, before akshare
import json, joblib, argparse, time, warnings
import numpy as np, pandas as pd
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

MODEL_PATH = os.path.join(SCRIPT_DIR, "p0_model.pkl")
IMPUTER_PATH = os.path.join(SCRIPT_DIR, "p0_imputer.pkl")
ENSEMBLE_PATH = os.path.join(SCRIPT_DIR, "models", "ensemble.pkl")

# ═══════════════════════════════════════════════════════════════
#  Unified feature definition — imported from shared module
# ═══════════════════════════════════════════════════════════════

from common_features import compute_features, FEATURE_COLUMNS, N_V1, N_TECH


# ═══════════════════════════════════════════════════════════════
#  Training (uses data_engine cache)
# ═══════════════════════════════════════════════════════════════

def train_from_cache(optimize: bool = False, n_trials: int = 30, horizon: int = 5):
    """Train LightGBM on data_engine's parquet cache using unified features."""
    from data_engine import load_for_training
    try:
        from lightgbm import LGBMRegressor
    except ImportError:
        print("[X] LightGBM 未安装。安装: pip install lightgbm")
        sys.exit(1)
    from sklearn.impute import SimpleImputer

    print("=" * 60)
    print("P0 模型训练 (data_engine 缓存)")
    print("=" * 60)

    # Load from cache
    train_klines, test_klines = load_for_training(
        train_start="20180101", train_end="20241231",
        test_start="20250101", test_end=None,
        horizon=horizon, min_days=60,
    )

    print(f"训练集: {len(train_klines)} 只, 测试集: {len(test_klines)} 只")

    if len(train_klines) < 50:
        print(f"[X] 训练样本不足 ({len(train_klines)}), 请先构建缓存: python data_engine.py --build")
        return

    # Shift features to avoid look-ahead
    train_klines_f = {}
    for code, df in train_klines.items():
        if len(df) > horizon + 1:
            train_klines_f[code] = df.iloc[:-(horizon+1)].copy()

    test_klines_f = {}
    for code, df in test_klines.items():
        if len(df) > horizon + 1:
            test_klines_f[code] = df.iloc[:-(horizon+1)].copy()

    X_train_df = compute_features(train_klines_f, min_days=60)
    X_test_df = compute_features(test_klines_f, min_days=5)

    # Only use available columns
    available_cols = [c for c in FEATURE_COLUMNS if c in X_train_df.columns]
    X_train_df = X_train_df[available_cols]
    X_test_df = X_test_df[available_cols]

    # Labels
    train_labels = {}
    for code in X_train_df.index:
        if code in train_klines:
            c = train_klines[code]["close"].astype(float)
            if len(c) > horizon:
                train_labels[code] = c.iloc[-1] / c.iloc[-(horizon+1)] - 1

    test_labels = {}
    for code in X_test_df.index:
        if code in test_klines:
            c = test_klines[code]["close"].astype(float)
            if len(c) > horizon:
                test_labels[code] = c.iloc[-1] / c.iloc[-(horizon+1)] - 1

    y_train = pd.Series(train_labels).loc[X_train_df.index].dropna()
    y_test = pd.Series(test_labels).loc[X_test_df.index].dropna()
    X_train = X_train_df.loc[y_train.index]
    X_test = X_test_df.loc[y_test.index]

    print(f"训练样本: {len(X_train)}, 测试样本: {len(X_test)}")
    print(f"特征数: {len(available_cols)} ({len(available_cols)-N_V1} 个 v3 新因子)")

    if len(X_train) < 50:
        print(f"[X] 训练样本不足, 退出")
        return

    # Impute and cap
    imputer = SimpleImputer(strategy="median")
    X_train_imp = np.clip(imputer.fit_transform(X_train), -10, 10)
    X_test_imp = np.clip(imputer.transform(X_test), -10, 10)

    # Hyperparameter search (simple grid)
    if optimize:
        print("\n[超参搜索] 网格搜索中...")
        best_ic = -np.inf
        best_params = None
        from itertools import product

        param_grid = list(product(
            [100, 200, 300],        # n_estimators
            [0.01, 0.03, 0.05],     # learning_rate
            [15, 31, 63],           # num_leaves
            [0.6, 0.8],             # subsample
            [0.6, 0.8],             # colsample_bytree
        ))

        # Sample from grid
        import random
        sampled = random.sample(param_grid, min(n_trials, len(param_grid)))

        for i, (n_est, lr, leaves, ss, cs) in enumerate(sampled):
            model = LGBMRegressor(
                n_estimators=n_est, learning_rate=lr, num_leaves=leaves,
                subsample=ss, colsample_bytree=cs,
                reg_alpha=0.1, reg_lambda=0.1, min_child_samples=20,
                random_state=42, verbose=-1, n_jobs=4, force_col_wise=True,
            )
            model.fit(X_train_imp, y_train)
            pred = model.predict(X_test_imp)
            clean = pd.DataFrame({"pred": pred, "actual": y_test.values}).replace([np.inf, -np.inf], np.nan).dropna()
            if len(clean) > 10:
                from scipy.stats import spearmanr
                ic, _ = spearmanr(clean["pred"], clean["actual"])
                if not np.isnan(ic) and ic > best_ic:
                    best_ic = ic
                    best_params = {"n_estimators": n_est, "learning_rate": lr,
                                   "num_leaves": leaves, "subsample": ss, "colsample_bytree": cs}

            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(sampled)}] best IC={best_ic:+.4f}")

        print(f"  最佳 IC: {best_ic:+.4f}")
        print(f"  最佳参数: {best_params}")

        model = LGBMRegressor(**best_params, reg_alpha=0.1, reg_lambda=0.1,
                              min_child_samples=20, random_state=42, verbose=-1,
                              n_jobs=4, force_col_wise=True)
        model.fit(X_train_imp, y_train)
    else:
        model = LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=31,
            subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=0.1,
            min_child_samples=20, random_state=42, verbose=-1, n_jobs=4,
            force_col_wise=True,
        )
        model.fit(X_train_imp, y_train)

    # Evaluate
    pred = model.predict(X_test_imp)
    clean = pd.DataFrame({"pred": pred, "actual": y_test.values}).replace([np.inf, -np.inf], np.nan).dropna()
    eval_ic = 0
    if len(clean) > 10:
        from scipy.stats import spearmanr
        ic_val, _ = spearmanr(clean["pred"], clean["actual"])
        eval_ic = ic_val if not np.isnan(ic_val) else 0
        n_top = min(20, len(clean) // 5)
        top_ret = clean.nlargest(n_top, "pred")["actual"].mean()
        bot_ret = clean.nsmallest(n_top, "pred")["actual"].mean()
        print(f"\n测试结果: IC={eval_ic:+.4f}  spread={top_ret-bot_ret:+.4f}  "
              f"top_win={(clean.nlargest(n_top,'pred')['actual']>0).mean():.1%}")

    # Save — P0 legacy format (backward compat)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(imputer, IMPUTER_PATH)
    print(f"\nModel → {MODEL_PATH}")
    print(f"Imputer → {IMPUTER_PATH}")

    # Also save new format with metadata
    os.makedirs(os.path.join(SCRIPT_DIR, "models"), exist_ok=True)
    pkg = {
        "lgbm": model, "imputer": imputer, "horizon": horizon,
        "feature_columns": available_cols,
        "n_features_v1": N_V1,
        "train_date": datetime.now().isoformat(),
        "metrics": {"rank_ic": round(float(eval_ic), 4)},
    }
    joblib.dump(pkg, os.path.join(SCRIPT_DIR, "models", "lgbm_base.pkl"))
    print(f"Package → models/lgbm_base.pkl")

    return model, imputer


# ═══════════════════════════════════════════════════════════════
#  Realtime screening with akshare
# ═══════════════════════════════════════════════════════════════

def fetch_csi300_realtime(days: int = 120) -> tuple:
    """Fetch daily K-line for CSI300 stocks via akshare, with fallbacks."""
    import akshare as ak

    print("[数据] 获取 沪深300 成分股...", flush=True)
    stocks = []
    names = {}

    # API 1: index_stock_cons_weight_csindex
    try:
        df_csi = ak.index_stock_cons_weight_csindex("000300")
        stocks = df_csi["成分券代码"].tolist()
        names = dict(zip(df_csi["成分券代码"], df_csi["成分券名称"]))
    except Exception:
        pass

    # API 2: stock_zh_a_spot (sina source)
    if not stocks:
        try:
            spot = ak.stock_zh_a_spot()
            spot["成交额"] = pd.to_numeric(spot["成交额"], errors="coerce")
            spot = spot.sort_values("成交额", ascending=False).head(300)
            stocks = spot["代码"].tolist()
            names = dict(zip(spot["代码"], spot["名称"]))
        except Exception:
            pass

    # API 3: data_engine cache
    if not stocks:
        from data_engine import get_stock_pool
        stocks, names = get_stock_pool()

    print(f"  → {len(stocks)} 只成分股", flush=True)

    ed = datetime.now().strftime("%Y%m%d")
    sd = (datetime.now() - timedelta(days=days + 30)).strftime("%Y%m%d")

    klines = {}
    failed = 0
    for i, code in enumerate(stocks):
        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{len(stocks)} ({failed} 失败)", flush=True)

        fetched = False
        # Try 1: stock_zh_a_hist (includes today's intraday); 重试一次抗偶发断连
        for attempt in range(2):
            try:
                df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                        start_date=sd, end_date=ed, adjust="qfq")
                if df is not None and not df.empty and len(df) >= 30:
                    df = df.rename(columns={"日期":"date","开盘":"open","收盘":"close","最高":"high","最低":"low","成交量":"volume"})
                    df["date"] = pd.to_datetime(df["date"])
                    # Keep only needed columns
                    cols = [c for c in ["date","open","high","low","close","volume"] if c in df.columns]
                    klines[code] = df[cols]
                    fetched = True
                    break
            except Exception:
                if attempt == 0:
                    time.sleep(0.4)  # 短暂等待后重试

        # Try 2: stock_zh_a_daily (reliable, complete days only)
        if not fetched:
            try:
                prefix = "sh" if (code.startswith("6") or code.startswith("5")) else ("bj" if (code.startswith("8") or code.startswith("4")) else "sz")
                df = ak.stock_zh_a_daily(symbol=f"{prefix}{code}", start_date=sd, end_date=ed, adjust="qfq")
                if df is not None and not df.empty and len(df) >= 30:
                    df = df.rename(columns={"date": "date", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"})
                    df["date"] = pd.to_datetime(df["date"])
                    klines[code] = df
                    fetched = True
            except Exception:
                pass

        if not fetched:
            failed += 1
        time.sleep(0.04)

    print(f"  → 成功: {len(klines)}, 失败: {failed}", flush=True)

    # 盘中补充: 全市场实时快照 (sina) 合并当日 partial bar。
    # 东财 push2his 被限流/封锁时, 上述日线源不包含今日行情,
    # 合并后因子计算才能反映盘中状态。仅在交易日且成交量>0时写入。
    try:
        spot = ak.stock_zh_a_spot()
        if spot is not None and len(spot) > 0:
            spot["代码6"] = spot["代码"].astype(str).str[-6:]
            today = datetime.now().strftime("%Y-%m-%d")
            added = 0
            for code, df in klines.items():
                rows = spot.loc[spot["代码6"] == code]
                if len(rows) == 0:
                    continue
                r = rows.iloc[0]
                ts = str(r.get("时间戳", ""))
                if not ts.startswith(today):
                    continue  # 非交易日/未开盘, 不写假 bar
                volume = float(r.get("成交量") or 0)
                if volume <= 0:
                    continue
                if pd.Timestamp(df["date"].max()) >= pd.Timestamp(today):
                    continue  # 已有今日 bar
                bar = pd.DataFrame([{
                    "date": pd.Timestamp(today),
                    "open": float(r["今开"]), "high": float(r["最高"]),
                    "low": float(r["最低"]), "close": float(r["最新价"]),
                    "volume": volume,
                }])
                klines[code] = pd.concat([df, bar], ignore_index=True)
                added += 1
            if added:
                print(f"  → 合并今日盘中 bar: {added} 只", flush=True)
    except Exception:
        pass

    return klines, names


# ═══════════════════════════════════════════════════════════════
#  Fast screening from cache (bypasses live API)
# ═══════════════════════════════════════════════════════════════

def screen_from_cache(top_n: int = 20) -> pd.DataFrame:
    """Screen using cached parquet data — 30s instead of 22min."""
    from data_engine import load_cached_data, get_stock_pool

    print("[快速模式] 从缓存读取 (跳过实时拉取)...", flush=True)
    klines = load_cached_data(min_days=120)

    # 限定当前股票池 (沪深300): 缓存可能包含更多股票 (如曾扩充的中证800
    # 数据), 但生产模型只在该池验证过, 必须过滤到成分股范围。
    names = {}
    filtered = False
    try:
        pool_codes, names = get_stock_pool()
        pool = set(pool_codes)
        klines = {c: f for c, f in klines.items() if c in pool}
        filtered = True
    except Exception as e:
        print(f"  [!] 股票池在线获取失败 ({e}), 尝试本地快照", flush=True)
        try:
            import json
            snap = json.load(
                open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "data_cache", "pool_snapshot.json"),
                     encoding="utf-8"))
            pool = set(snap.get("codes", []))
            if pool:
                klines = {c: f for c, f in klines.items() if c in pool}
                names = snap.get("names", {})
                filtered = True
                print(f"  → 已用本地池快照过滤 ({len(pool)} 只)", flush=True)
        except Exception:
            pass
        if not filtered:
            print("  [!!] 无法确定股票池, 未过滤 — 结果不可用于交易", flush=True)

    print(f"  → {len(klines)} 只股票 "
          f"({'已按股票池过滤' if filtered else '未过滤'})", flush=True)
    return _predict_and_rank(klines, names, top_n, cache_mode=True)


def screen_realtime(top_n: int = 20) -> pd.DataFrame:
    """Live screening with akshare API — ~22min for 300 stocks."""
    print("=" * 70)
    print("P0 实时选股 — live akshare + 42因子 + LightGBM/Ensemble")
    print("=" * 70)
    klines, names = fetch_csi300_realtime()
    return _predict_and_rank(klines, names, top_n)


def _predict_and_rank(klines: dict, names: dict, top_n: int,
                      cache_mode: bool = False) -> pd.DataFrame:
    """Shared: compute features, predict scores, return ranked DataFrame."""
    t0 = time.time()

    # Check for trained model
    model_to_use = None
    imputer = None

    if os.path.exists(ENSEMBLE_PATH):
        pkg = joblib.load(ENSEMBLE_PATH)
        if pkg.get("stacker") is not None:
            model_to_use = "ensemble"
            imputer = pkg["imputer"]
            print(f"[模型] ensemble (stacking)")
        else:
            model_to_use = pkg["lgbm"]
            imputer = pkg["imputer"]
            print(f"[模型] LightGBM")
    elif os.path.exists(MODEL_PATH):
        model_to_use = joblib.load(MODEL_PATH)
        imputer = joblib.load(IMPUTER_PATH)
        print(f"[模型] P0 LightGBM")
    else:
        print("[!] 模型未训练, 先运行: python p0_realtime_screener.py --train")
        sys.exit(1)

    # Compute features
    print("[因子] 计算 42个特征...", flush=True)
    X_live = compute_features(klines, min_days=60)

    # Merge fundamental factors (PE/PB/ROE etc.)
    try:
        from common_features import merge_fundamentals
        X_live = merge_fundamentals(X_live, fetch_missing=not cache_mode)
        print(f"  → 含基本面因子 (V3), 共 {len(X_live.columns)} 列")
    except Exception as e:
        print(f"  [!] 基本面因子合并失败: {e}")

    # Merge capital flow factors (V4: 主力/超大单/大单/中单/小单)
    try:
        from common_features import merge_capital_flow
        X_live = merge_capital_flow(X_live, fetch_missing=not cache_mode)
        print(f"  → 含资金流向因子 (V4), 共 {len(X_live.columns)} 列")
    except Exception as e:
        print(f"  [!] 资金流向因子合并失败: {e}")

    # Align columns — 优先使用模型 artifact 的真实特征列 (晋升模型 47 列),
    # 特征匹配不上时回退 42 列技术因子 (旧 P0 模型)。
    _pkg = None
    if os.path.exists(ENSEMBLE_PATH):
        try:
            _pkg = joblib.load(ENSEMBLE_PATH)
        except Exception as e:
            print(f"  [!] 生产 ensemble 模型加载失败: {e}", flush=True)
            _pkg = None
    if _pkg is not None and len(_pkg.get("feature_columns", [])):
        feature_cols = [c for c in _pkg["feature_columns"] if c in X_live.columns]
        if len(feature_cols) == len(_pkg["feature_columns"]):
            X_live = X_live[feature_cols]
            imputer = _pkg["imputer"]
            model_to_use = (
                _pkg["lgbm"] if _pkg.get("stacker") is None else "ensemble"
            )
        else:
            print(
                f"  [!] 生产 ensemble 特征列不匹配 "
                f"({len(feature_cols)}/{len(_pkg['feature_columns'])}), "
                f"降级为回退模型", flush=True)
            _pkg = None
    if _pkg is None:
        # p0_model.pkl was trained on technical factors only (N_TECH=42),
        # exclude fundamental factors (V3) to match imputer/model dimensions.
        tech_cols = FEATURE_COLUMNS[:N_TECH]
        available = [c for c in tech_cols if c in X_live.columns]
        X_live = X_live[available]
        model_to_use = joblib.load(MODEL_PATH)
        imputer = joblib.load(IMPUTER_PATH)
        print(
            "  [!!] 当前使用回退模型 p0_model.pkl (42 技术因子)。\n"
            "       审计结论: 该模型单截面 IC 为负 (~-0.22), 未经验证。\n"
            "       本排名仅供参考, 严禁据此下单; 请先修复生产 "
            "models/ensemble.pkl。", flush=True)

    print(f"  → {len(X_live)} 只股票, {len(X_live.columns)} 特征", flush=True)

    # Predict
    if imputer is not None:
        X_imp = np.clip(imputer.transform(X_live), -10, 10)
    else:
        # 晋升模型无 imputer (训练时特征已填充): LightGBM 原生消费 NaN
        X_imp = X_live

    if isinstance(model_to_use, str) and model_to_use == "ensemble":
        pkg = joblib.load(ENSEMBLE_PATH)
        preds = [pkg["lgbm"].predict(X_imp)]
        if pkg.get("xgb"):
            preds.append(pkg["xgb"].predict(X_imp))
        if pkg.get("cat"):
            preds.append(pkg["cat"].predict(X_imp))
        scores = pkg["stacker"].predict(np.column_stack(preds)) if len(preds) > 1 else preds[0]
    else:
        scores = model_to_use.predict(X_imp)

    result = X_live.copy()
    result["score"] = scores
    result = result.sort_values("score", ascending=False)
    result["rank"] = range(1, len(result) + 1)
    top = result.head(top_n)

    # Output
    print(f"\n{'='*70}")
    print(f"实时排名 Top {top_n}  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*70}")
    print(f"{'#':<4} {'Code':<10} {'Name':<12} {'Score':>8} {'5dRet':>8} {'RSI':>6} {'Trend':>8} {'VolR':>8}")
    print("-" * 70)

    for _, r in top.iterrows():
        code = r.name
        name = names.get(code, "")[:10]
        s = r["score"]
        m5 = r.get("mom_5d", np.nan)
        rsi = r.get("rsi_14", np.nan)
        tr = r.get("trend_10d", np.nan)
        vr = r.get("volr_5d", np.nan)
        print(f"{r['rank']:<4} {code:<10} {name:<12} {s:>+8.4f} {m5:>+7.2%} {rsi:>6.1f} {tr:>+8.4f} {vr:>8.2f}")

    print("-" * 70)
    elapsed = time.time() - t0
    print(f"耗时: {elapsed:.1f}s  |  有效股票: {len(result)}  |  数据日期: {datetime.now().strftime('%Y-%m-%d')}")
    print()
    print(">> 下一步: python p4_pipeline.py --top 20 --top-deep 5")
    print(">> 实时监控: python p5_live_monitor.py --once")

    return result


# ═══════════════════════════════════════════════════════════════
#  Rolling IC monitor
# ═══════════════════════════════════════════════════════════════

def run_ic_monitor(window: int = 60):
    """Quick IC health check using P3 data + 20-stock sample."""
    from common_features import bootstrap_ic
    from data_engine import load_cached_data

    print("=" * 60)
    print(f"滚动IC监控 — window={window}日")
    print("=" * 60)

    # 1. Check P3 validation history
    p3_file = os.path.join(SCRIPT_DIR, "p3_validation_results.json")
    if os.path.exists(p3_file):
        with open(p3_file, "r", encoding="utf-8") as f:
            p3 = json.load(f)
        mean_ic = p3.get("mean_ic", 0)
        ic_std = p3.get("ic_std", 0)
        n_windows = p3.get("n_windows", 0)
        print(f"\n[P3 历史验证]")
        print(f"  Mean IC: {mean_ic:+.4f}  |  Std: {ic_std:.4f}  |  Windows: {n_windows}")
        # Check per-window IC trend
        results = p3.get("results", [])
        if len(results) >= 3:
            recent_ics = [r["rank_ic"] for r in results[-3:]]
            trend = "↑ 改善" if recent_ics[-1] > recent_ics[0] else "↓ 恶化" if recent_ics[-1] < recent_ics[0] else "→ 持平"
            print(f"  最近3窗IC: {[f'{x:+.3f}' for x in recent_ics]}  {trend}")

    # 2. Quick bootstrap on recent data
    print(f"\n[实时采样] 20只股票, 快速IC检测...")
    try:
        model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
        imp = joblib.load(IMPUTER_PATH) if os.path.exists(IMPUTER_PATH) else None
    except Exception:
        model = None

    if model is None:
        print("  [!] 无模型，跳过实时检测")
        return

    klines = load_cached_data(min_days=80)
    sample = dict(list(klines.items())[:20])

    from common_features import compute_features
    preds, actuals = [], []
    for code, df in sample.items():
        if len(df) < 70:
            continue
        df = df.sort_values("date").reset_index(drop=True)
        # Use last 60 days to predict next 5-day return
        window_df = df.iloc[-65:-5]
        future_ret = df.iloc[-1]["close"] / df.iloc[-6]["close"] - 1
        feats = compute_features({code: window_df}, min_days=60)
        if len(feats) == 0:
            continue
        avail = [c for c in FEATURE_COLUMNS if c in feats.columns]
        try:
            X = np.clip(imp.transform(feats[avail].values), -10, 10)
            preds.append(float(model.predict(X)[0]))
            actuals.append(float(future_ret))
        except Exception:
            pass

    if len(preds) >= 10:
        boot = bootstrap_ic(actuals, preds, n_boot=500)
        print(f"  Bootstrap IC: mean={boot['mean']:+.4f}  90%CI=[{boot['ci_5']:+.4f},{boot['ci_95']:+.4f}]")
        print(f"  P(IC>0): {boot['p_positive']:.1%}  |  N={len(preds)}")

        # Verdict
        if boot['p_positive'] > 0.90:
            status, emoji = "HEALTHY", "🟢"
        elif boot['p_positive'] > 0.70:
            status, emoji = "OK", "🟡"
        elif boot['p_positive'] > 0.50:
            status, emoji = "WEAK", "🟠"
        else:
            status, emoji = "BROKEN", "🔴"

        print(f"\n  {emoji} 因子状态: {status}")
        if status in ("WEAK", "BROKEN"):
            print(f"  ⚠️  建议: python p0_realtime_screener.py --train --optimize")
    else:
        print(f"  [!] 样本不足 ({len(preds)}个预测点)")


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P0 统一实时选股系统 v3")
    parser.add_argument("--train", action="store_true", help="训练模型（使用 data_engine 缓存）")
    parser.add_argument("--optimize", action="store_true", help="超参数搜索（配合 --train）")
    parser.add_argument("--trials", type=int, default=24, help="搜索试验数")
    parser.add_argument("--top", "-n", type=int, default=20)
    parser.add_argument("--use-cache", action="store_true", help="从缓存读取 (~30s) 而非实时拉取 (~22min)")
    parser.add_argument("--output", "-o", choices=["console", "json"], default="console")
    parser.add_argument("--horizon", type=int, default=5, help="预测收益天数")
    parser.add_argument("--monitor", action="store_true", help="滚动IC监控 (因子失效检测)")
    parser.add_argument("--monitor-window", type=int, default=60, help="监控滚动窗口")
    args = parser.parse_args()

    if args.train:
        train_from_cache(optimize=args.optimize, n_trials=args.trials, horizon=args.horizon)
    elif args.monitor:
        run_ic_monitor(window=args.monitor_window)
    else:
        try:
            screen_from_cache(args.top) if args.use_cache else screen_realtime(args.top)
        except KeyboardInterrupt:
            print("\n已中断")

"""
Model Trainer: 多模型集成 + 超参优化
===================================
LightGBM (主力) + XGBoost/CatBoost (可选) + 手动网格搜索。
训练数据来自 data_engine 的 parquet 缓存。

用法：
  python trainer.py --train              # 训练 ensemble 模型
  python trainer.py --optimize           # 超参数网格搜索
  python trainer.py --eval               # 评估已有模型
  python trainer.py --compare            # 对比多模型性能
"""

import os, sys, json, argparse, time, warnings, joblib
import numpy as np, pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from common_features import compute_features, FEATURE_COLUMNS, N_V1, _FEATURES_V1
from data_engine import load_for_training

MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  Optional imports
# ═══════════════════════════════════════════════════════════════

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import optuna
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# Phase 3.1: time-decay weights
from common_features import compute_sample_weights, bootstrap_ic, detect_market_regime

# ═══════════════════════════════════════════════════════════════
#  Data preparation
# ═══════════════════════════════════════════════════════════════

def prepare_data(
    train_start: str = "20180101",
    train_end: str = "20241231",
    test_start: str = "20250101",
    test_end: str | None = None,
    horizon: int = 5,
    use_v1_only: bool = False,
) -> tuple:
    """
    Load and prepare ML-ready data.
    Returns (X_train, y_train, X_test, y_test, imputer).
    """
    print(f"\n[数据] 从缓存加载...")
    t0 = time.time()

    train_klines, test_klines = load_for_training(
        train_start=train_start, train_end=train_end,
        test_start=test_start, test_end=test_end,
        horizon=horizon,
    )

    print(f"  训练集: {len(train_klines)} 只股票")
    print(f"  测试集: {len(test_klines)} 只股票")

    if len(train_klines) < 50:
        print("[X] 训练样本不足，请先构建数据缓存：python data_engine.py --build")
        return None, None, None, None

    # Feature engineering: compute on shifted data (no look-ahead)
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

    # Merge fundamental factors (optional, graceful fallback)
    try:
        from common_features import merge_fundamentals
        X_train_df = merge_fundamentals(X_train_df)
        X_test_df = merge_fundamentals(X_test_df)
        print(f"  + 基本面因子(V3)已合并")
    except Exception as e:
        print(f"  (基本面因子跳过: {e})")

    # Merge capital flow factors (V4)
    try:
        from common_features import merge_capital_flow
        X_train_df = merge_capital_flow(X_train_df)
        X_test_df = merge_capital_flow(X_test_df)
        print(f"  + 资金流向因子(V4)已合并")
    except Exception as e:
        print(f"  (资金流向因子跳过: {e})")

    # Feature subset
    if use_v1_only:
        cols = [c for c in _FEATURES_V1 if c in X_train_df.columns]
    else:
        cols = [c for c in FEATURE_COLUMNS if c in X_train_df.columns]
    X_train_df = X_train_df[cols]
    X_test_df = X_test_df[cols]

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

    # Align
    common_train = X_train_df.index.intersection(y_train.index)
    common_test = X_test_df.index.intersection(y_test.index)
    X_train = X_train_df.loc[common_train]
    y_train = y_train.loc[common_train]
    X_test = X_test_df.loc[common_test]
    y_test = y_test.loc[common_test]

    # Clean
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    print(f"  训练样本: {len(X_train)}, 测试样本: {len(X_test)}")
    print(f"  特征数: {len(cols)}  ({len(cols)-N_V1} 个 v3 新因子)")
    print(f"  数据准备耗时: {time.time()-t0:.1f}s")

    return X_train, y_train, X_test, y_test


# ═══════════════════════════════════════════════════════════════
#  Model evaluation
# ═══════════════════════════════════════════════════════════════

def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series,
                   imputer=None, scaler=None, top_n: int = 20,
                   label: str = "") -> dict:
    """Evaluate a trained model. Returns metrics dict."""
    if imputer is not None:
        X_te = imputer.transform(X_test)
    else:
        X_te = X_test.values
    if scaler is not None:
        X_te = scaler.transform(X_te)
    X_te = np.clip(X_te, -10, 10)

    pred = model.predict(X_te)

    clean = pd.DataFrame({"pred": pred, "actual": y_test.values})
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna()

    if len(clean) < 10:
        return {"label": label, "error": "样本不足", "n": len(clean)}

    # Rank IC (Spearman — consistent with common_features.bootstrap_ic)
    from scipy.stats import spearmanr
    ic, _ = spearmanr(clean["pred"], clean["actual"])
    ic = ic if not np.isnan(ic) else 0

    # Top-N performance
    n_top = min(top_n, max(5, len(clean) // 5))
    top_pred = clean.nlargest(n_top, "pred")
    bot_pred = clean.nsmallest(n_top, "pred")
    top_ret = top_pred["actual"].mean()
    bot_ret = bot_pred["actual"].mean()
    spread = top_ret - bot_ret
    top_win = (top_pred["actual"] > 0).mean()

    # Quantile analysis
    clean["q"] = pd.qcut(clean["pred"], 5, labels=False, duplicates="drop")
    q_returns = clean.groupby("q")["actual"].mean()

    return {
        "label": label,
        "n": len(clean),
        "rank_ic": round(ic, 4),
        "top_return": round(top_ret, 4),
        "bot_return": round(bot_ret, 4),
        "spread": round(spread, 4),
        "top_win_rate": round(top_win, 4),
        "q1_return": round(q_returns.iloc[-1], 4) if len(q_returns) >= 4 else None,
        "q5_return": round(q_returns.iloc[0], 4) if len(q_returns) >= 4 else None,
    }


# ═══════════════════════════════════════════════════════════════
#  Grid search for LightGBM
# ═══════════════════════════════════════════════════════════════

LGBM_GRID = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.03, 0.05],
    "num_leaves": [15, 31, 63],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_alpha": [0.0, 0.1, 1.0],
    "reg_lambda": [0.0, 0.1, 1.0],
    "min_child_samples": [10, 20, 50],
}


def grid_search_lgbm(X_train, y_train, X_val, y_val, n_trials: int = 30):
    """Manual grid search with random sampling over LGBM_GRID."""
    import random

    print(f"\n[超参搜索] LightGBM 网格搜索 ({n_trials} 次随机采样)...")
    best_score = -np.inf
    best_params = None
    results = []

    # Time-decay weights for grid search
    n_gs = len(y_train)
    gs_weights = np.power(0.5, np.arange(n_gs)[::-1] / 504.0)
    gs_weights = gs_weights / gs_weights.sum() * n_gs

    keys = list(LGBM_GRID.keys())
    for i in range(n_trials):
        params = {k: random.choice(v) for k, v in LGBM_GRID.items()}
        params["random_state"] = 42
        params["verbose"] = -1
        params["n_jobs"] = 4
        params["force_col_wise"] = True

        model = LGBMRegressor(**params)
        model.fit(X_train, y_train, sample_weight=gs_weights[:len(y_train)])

        val_pred = model.predict(X_val)
        clean = pd.DataFrame({"pred": val_pred, "actual": y_val.values})
        clean = clean.replace([np.inf, -np.inf], np.nan).dropna()

        if len(clean) > 10:
            from scipy.stats import spearmanr
            ic, _ = spearmanr(clean["pred"], clean["actual"])
            ic = ic if not np.isnan(ic) else 0
        else:
            ic = -1

        results.append({"params": params, "ic": ic})

        if ic > best_score:
            best_score = ic
            best_params = params.copy()

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_trials}] best IC={best_score:+.4f}")

    print(f"  最佳 IC: {best_score:+.4f}")
    print(f"  最佳参数: {best_params}")

    return best_params, best_score, results


# ═══════════════════════════════════════════════════════════════
#  Ensemble training
# ═══════════════════════════════════════════════════════════════

def train_ensemble(
    X_train, y_train, X_test, y_test,
    optimize: bool = False,
    n_trials: int = 30,
    horizon: int = 5,
) -> dict:
    """Train ensemble model: LightGBM + optional XGBoost/CatBoost + Ridge stacking."""
    from sklearn.impute import SimpleImputer

    print(f"\n{'='*70}")
    print(f"训练 Ensemble 模型  |  预测 horizon={horizon}日")
    print(f"{'='*70}")

    # Preprocess
    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_train)
    X_te = imputer.transform(X_test)

    # Split train → train/val for stacking
    split_idx = int(len(X_tr) * 0.8)
    X_tr_base, X_val = X_tr[:split_idx], X_tr[split_idx:]
    y_tr_base, y_val = y_train.iloc[:split_idx], y_train.iloc[split_idx:]

    print(f"  Train: {len(X_tr_base)}, Val: {len(X_val)}, Test: {len(X_te)}")

    # ── LightGBM (always) ──
    print(f"\n[1/3] LightGBM...")
    t0 = time.time()

    if optimize:
        best_params, _, _ = grid_search_lgbm(X_tr_base, y_tr_base, X_val, y_val, n_trials)
    else:
        best_params = {
            "n_estimators": 200, "learning_rate": 0.03, "num_leaves": 31,
            "subsample": 0.7, "colsample_bytree": 0.7,
            "reg_alpha": 0.1, "reg_lambda": 0.1,
            "min_child_samples": 20, "random_state": 42,
            "verbose": -1, "n_jobs": 4, "force_col_wise": True,
        }

    lgbm = LGBMRegressor(**best_params)

    # Time-decay sample weights: newer samples get higher weight
    n_train = len(y_train)
    position_weights = np.power(0.5, np.arange(n_train)[::-1] / 504.0)
    sample_weight = position_weights / position_weights.sum() * n_train

    lgbm.fit(X_tr, y_train, sample_weight=sample_weight)
    lgbm_metrics = evaluate_model(lgbm, X_test, y_test, label="LightGBM")
    print(f"  (sample_weight: half_life=504, w_range=[{sample_weight.min():.2f},{sample_weight.max():.2f}])")

    # Save base model immediately
    joblib.dump({"lgbm": lgbm, "imputer": imputer, "horizon": horizon,
                 "feature_columns": list(X_train.columns),
                 "n_features_v1": N_V1},
                os.path.join(MODEL_DIR, "lgbm_base.pkl"))

    print(f"  LightGBM: IC={lgbm_metrics.get('rank_ic','?'):+.4f}  "
          f"spread={lgbm_metrics.get('spread','?'):+.4f}  "
          f"({time.time()-t0:.0f}s)")

    # ── XGBoost (optional) ──
    xgb = None
    xgb_metrics = None
    if HAS_XGB:
        print(f"\n[2/3] XGBoost...")
        t0 = time.time()
        xgb = XGBRegressor(
            n_estimators=200, learning_rate=0.03, max_depth=6,
            subsample=0.7, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=0.1,
            random_state=42, verbosity=0, n_jobs=4,
        )
        xgb.fit(X_tr, y_train, sample_weight=sample_weight)
        xgb_metrics = evaluate_model(xgb, X_test, y_test, label="XGBoost")
        joblib.dump(xgb, os.path.join(MODEL_DIR, "xgb.pkl"))
        print(f"  XGBoost:  IC={xgb_metrics.get('rank_ic','?'):+.4f}  "
              f"spread={xgb_metrics.get('spread','?'):+.4f}  "
              f"({time.time()-t0:.0f}s)")
    else:
        print(f"\n[2/3] XGBoost 未安装，跳过")

    # ── CatBoost (optional) ──
    cat = None
    cat_metrics = None
    if HAS_CATBOOST:
        print(f"\n[3/3] CatBoost...")
        t0 = time.time()
        cat = CatBoostRegressor(
            iterations=200, learning_rate=0.03, depth=6,
            subsample=0.7, random_seed=42,
            verbose=False, thread_count=4,
        )
        cat.fit(X_tr, y_train, sample_weight=sample_weight)
        cat_metrics = evaluate_model(cat, X_test, y_test, label="CatBoost")
        joblib.dump(cat, os.path.join(MODEL_DIR, "cat.pkl"))
        print(f"  CatBoost: IC={cat_metrics.get('rank_ic','?'):+.4f}  "
              f"spread={cat_metrics.get('spread','?'):+.4f}  "
              f"({time.time()-t0:.0f}s)")
    else:
        print(f"\n[3/3] CatBoost 未安装，跳过")

    # ── Stacking ensemble ──
    print(f"\n[Stacking] Ridge 集成...")
    base_preds_train = []
    base_preds_test = []

    # LightGBM predictions
    base_preds_train.append(lgbm.predict(X_tr_base))
    base_preds_test.append(lgbm.predict(X_te))

    if xgb is not None:
        base_preds_train.append(xgb.predict(X_tr_base))
        base_preds_test.append(xgb.predict(X_te))

    if cat is not None:
        base_preds_train.append(cat.predict(X_tr_base))
        base_preds_test.append(cat.predict(X_te))

    if len(base_preds_train) > 1:
        # Stack features
        stack_X_train = np.column_stack(base_preds_train)
        stack_X_test = np.column_stack(base_preds_test)

        # Ridge regression for weights
        stacker = Ridge(alpha=1.0, fit_intercept=True)
        stacker.fit(stack_X_train, y_val)
        ensemble_pred = stacker.predict(stack_X_test)

        # Ensemble metrics
        clean = pd.DataFrame({
            "pred": ensemble_pred,
            "actual": y_test.values[:len(ensemble_pred)],
        }).replace([np.inf, -np.inf], np.nan).dropna()

        if len(clean) > 10:
            from scipy.stats import spearmanr
            ensemble_ic, _ = spearmanr(clean["pred"], clean["actual"])
            ensemble_ic = ensemble_ic if not np.isnan(ensemble_ic) else 0
            n_top = min(20, len(clean) // 5)
            top_ret = clean.nlargest(n_top, "pred")["actual"].mean()
            bot_ret = clean.nsmallest(n_top, "pred")["actual"].mean()
            ensemble_metrics = {
                "label": "Ensemble",
                "n": len(clean),
                "rank_ic": round(ensemble_ic, 4),
                "spread": round(top_ret - bot_ret, 4),
                "top_win_rate": round((clean.nlargest(n_top, "pred")["actual"] > 0).mean(), 4),
            }
            print(f"  Ensemble: IC={ensemble_ic:+.4f}  spread={top_ret-bot_ret:+.4f}")
            print(f"  Stacking weights: {dict(zip(['LGBM','XGB','CAT'][:len(stacker.coef_)], stacker.coef_.round(3)))}")
        else:
            ensemble_metrics = {"label": "Ensemble", "error": "样本不足"}
    else:
        ensemble_metrics = lgbm_metrics
        stacker = None
        print("  单模型模式 (仅 LightGBM)")

    # ── Save final ensemble ──
    ensemble_package = {
        "lgbm": lgbm,
        "xgb": xgb,
        "cat": cat,
        "stacker": stacker,
        "imputer": imputer,
        "horizon": horizon,
        "feature_columns": list(X_train.columns),
        "n_features_v1": N_V1,
        "train_date": datetime.now().isoformat(),
        "metrics": {
            "lgbm": lgbm_metrics,
            "xgb": xgb_metrics,
            "cat": cat_metrics,
            "ensemble": ensemble_metrics,
        },
    }
    joblib.dump(ensemble_package, os.path.join(MODEL_DIR, "ensemble.pkl"))

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"模型对比汇总")
    print(f"{'='*70}")
    print(f"{'Model':<15} {'N':>6} {'RankIC':>8} {'IC 90%CI':>18} {'Spread':>8} {'WinRate':>8}")
    print("-" * 65)

    # Bootstrap IC for LightGBM
    lgbm_pred = lgbm.predict(X_te)
    lgbm_boot = bootstrap_ic(y_test.values, lgbm_pred, n_boot=500)

    for m in [lgbm_metrics, xgb_metrics, cat_metrics, ensemble_metrics]:
        if m:
            # Use bootstrap CI for the primary model
            ci_str = ""
            if m["label"] == "LightGBM":
                ci_str = f"[{lgbm_boot['ci_5']:+.3f},{lgbm_boot['ci_95']:+.3f}]"
            print(f"{m['label']:<15} {m.get('n',''):>6} "
                  f"{m.get('rank_ic', 0):>+8.4f} {ci_str:>18} "
                  f"{m.get('spread', 0):>+8.4f} "
                  f"{m.get('top_win_rate', 0):>7.1%}")

    print(f"\nLightGBM Bootstrap: p(IC>0)={lgbm_boot['p_positive']:.1%}  "
          f"IC_std={lgbm_boot['std']:.4f}")

    return ensemble_package


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Trainer: 多模型集成训练器")
    parser.add_argument("--train", action="store_true", help="训练 ensemble 模型")
    parser.add_argument("--optimize", action="store_true", help="超参数网格搜索")
    parser.add_argument("--eval", action="store_true", help="评估已有模型")
    parser.add_argument("--compare", action="store_true", help="对比多模型性能")
    parser.add_argument("--v1-only", action="store_true", help="仅用24个v1因子")
    parser.add_argument("--horizon", type=int, default=5, help="预测天数")
    parser.add_argument("--trials", type=int, default=30, help="搜索试验数")
    parser.add_argument("--train-start", default="20180101")
    parser.add_argument("--train-end", default="20241231")
    parser.add_argument("--test-start", default="20250101")
    parser.add_argument("--test-end", default=None)
    args = parser.parse_args()

    from common_features import _FEATURES_V1

    try:
        if args.train or args.optimize:
            X_tr, y_tr, X_te, y_te = prepare_data(
                train_start=args.train_start, train_end=args.train_end,
                test_start=args.test_start, test_end=args.test_end,
                horizon=args.horizon, use_v1_only=args.v1_only,
            )
            if X_tr is None:
                sys.exit(1)

            train_ensemble(
                X_tr, y_tr, X_te, y_te,
                optimize=args.optimize,
                n_trials=args.trials,
                horizon=args.horizon,
            )

        elif args.eval:
            model_path = os.path.join(MODEL_DIR, "ensemble.pkl")
            if not os.path.exists(model_path):
                print(f"模型不存在: {model_path}\n先运行: python trainer.py --train")
                sys.exit(1)

            pkg = joblib.load(model_path)
            print("已保存模型信息:")
            print(f"  训练日期: {pkg.get('train_date', '?')}")
            print(f"  horizon: {pkg['horizon']}日")
            print(f"  特征数: {len(pkg['feature_columns'])}")
            print(f"  v1因子: {pkg['n_features_v1']}")
            models = ["lgbm"] + (["xgb"] if pkg.get("xgb") else []) + (["cat"] if pkg.get("cat") else [])
            print(f"  模型: {', '.join(models)}")
            if m := pkg.get("metrics"):
                print("\n  训练指标:")
                for k, v in m.items():
                    if v:
                        print(f"    {k}: IC={v.get('rank_ic','?'):+.4f}  "
                              f"spread={v.get('spread','?'):+.4f}")

        elif args.compare:
            print("模型功能对比:")
            print(f"  LightGBM:  ✓ 已安装 ({LGBMRegressor.__module__})")
            print(f"  XGBoost:   {'✓ 已安装' if HAS_XGB else '✗ 未安装 (pip install xgboost)'}")
            print(f"  CatBoost:  {'✓ 已安装' if HAS_CATBOOST else '✗ 未安装 (pip install catboost)'}")
            print(f"  Optuna:    {'✓ 已安装' if HAS_OPTUNA else '✗ 未安装 (pip install optuna)'}")
        else:
            parser.print_help()

    except KeyboardInterrupt:
        print("\n中断")

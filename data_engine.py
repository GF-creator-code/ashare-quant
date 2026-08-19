"""
Data Engine: akshare → parquet 本地缓存
======================================
替代 Qlib 作为训练数据源。拉取 CSI300 全量历史日线，
存为本地 parquet，支持增量更新和时间范围过滤。

用法：
  python data_engine.py --build           # 首次构建全量缓存
  python data_engine.py --update          # 增量更新最近 30 天
  python data_engine.py --stats           # 查看缓存统计
  python data_engine.py --check-missing   # 检查缺失股票

缓存结构:
  data_cache/
    csi300_daily.parquet    — 全量日线 (code + date 索引)
    csi300_meta.json        — 元数据 (股票名单、最后更新日)
"""

import os, sys, argparse, time, warnings
import numpy as np, pandas as pd
import requests
from datetime import datetime, timedelta

from quant.data import HistoricalDataStore, StockCode
from quant.data.network import apply_no_proxy

# 数据客户端网络配置 (幂等): 绕过系统代理对行情主机的干扰
apply_no_proxy()

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SCRIPT_DIR, "data_cache")
PARQUET_PATH = os.path.join(CACHE_DIR, "csi300_daily.parquet")
META_PATH = os.path.join(CACHE_DIR, "csi300_meta.json")
os.makedirs(CACHE_DIR, exist_ok=True)


def get_historical_store() -> HistoricalDataStore:
    """Return the canonical local history store used by legacy APIs."""
    return HistoricalDataStore(
        PARQUET_PATH,
        META_PATH,
        source="akshare",
        adjustment="qfq",
    )


# ═══════════════════════════════════════════════════════════════
#  Core functions
# ═══════════════════════════════════════════════════════════════

POOL_INDEX = "000300"  # 沪深300 — 生产模型经审计验证的有效域


def get_stock_pool() -> tuple:
    """Return (codes, names) for current CSI300 constituents (000300).

    注意: 曾于 2026-08-14 尝试扩至中证800 (000906), 但审计证明生产模型
    在 806 池上超额为负 (旧模型 -11.35pct / 重训模型 -25.22pct),
    已回退至沪深300。806 池数据仍保留在缓存中, 不影响使用。
    """
    import akshare as ak
    try:
        df = ak.index_stock_cons_weight_csindex(POOL_INDEX)
        codes = df["成分券代码"].tolist()
        names = dict(zip(df["成分券代码"], df["成分券名称"]))
    except Exception:
        # Fallback: top 300 by turnover
        spot = ak.stock_zh_a_spot_em()
        spot["成交额"] = pd.to_numeric(spot["成交额"], errors="coerce")
        spot = spot.sort_values("成交额", ascending=False).head(300)
        codes = spot["代码"].tolist()
        names = dict(zip(spot["代码"], spot["名称"]))
    normalized_codes = [str(StockCode(str(code))) for code in codes]
    normalized_names = {
        str(StockCode(str(code))): str(name) for code, name in names.items()
    }
    # 成功后更新本地快照, 供筛选端在线接口失败时兜底
    try:
        import json
        snap_path = os.path.join(CACHE_DIR, "pool_snapshot.json")
        with open(snap_path, "w", encoding="utf-8") as f:
            json.dump(
                {"codes": normalized_codes, "names": normalized_names,
                 "generated_at": datetime.now().isoformat()},
                f, ensure_ascii=False, indent=1)
    except Exception:
        pass
    return normalized_codes, normalized_names


# 兼容别名：旧代码仍可用 get_csi300_stocks（返回沪深300）
get_csi300_stocks = get_stock_pool


def fetch_single_stock(code: str, start_date: str, end_date: str,
                       max_retries: int = 3) -> pd.DataFrame | None:
    """Fetch daily K-line for one stock via akshare. Returns DataFrame or None.
    Retries up to max_retries times on transient failures."""
    import akshare as ak

    code = str(StockCode(code))
    prefix = (
        "sh" if (code.startswith("6") or code.startswith("5"))
        else ("bj" if (code.startswith("8") or code.startswith("4")) else "sz")
    )
    for attempt in range(max_retries):
        try:
            df = ak.stock_zh_a_daily(
                symbol=f"{prefix}{code}",
                start_date=start_date, end_date=end_date,
                adjust="qfq",
            )
            if df is None or df.empty:
                return None

            df = df.rename(columns={
                "date": "date", "open": "open", "high": "high",
                "low": "low", "close": "close", "volume": "volume",
            })
            required = ["date", "open", "high", "low", "close", "volume"]
            df = df[[c for c in required if c in df.columns]]
            df["date"] = pd.to_datetime(df["date"])
            df["code"] = code
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            return df.dropna(subset=["close"])
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))  # exponential backoff
    return None


# ═══════════════════════════════════════════════════════════════
#  Tencent close-snapshot fallback
# ═══════════════════════════════════════════════════════════════

TENCENT_QUOTE_URL = "https://qt.gtimg.cn/q="
TENCENT_BATCH = 60
TENCENT_RETRIES = 2


def _to_tencent_symbol(code: str) -> str:
    """Map a 6-digit A-share code to a Tencent symbol (sh/sz/bj prefix)."""
    code = str(StockCode(code))
    if code.startswith(("6", "5")):
        return "sh" + code
    if code.startswith(("0", "3")):
        return "sz" + code
    if code.startswith(("4", "8")):
        return "bj" + code
    raise ValueError(f"无法映射到腾讯代码: {code}")


def fetch_tencent_snapshot_bars(
    codes,
    trade_date: str,
    oshare_map: dict | None = None,
) -> tuple:
    """Fetch full-market daily bars for one trade date from Tencent close
    snapshots (qt.gtimg.cn). Used when the Sina daily API lags and has not
    published the current session's bar yet.

    Tencent field layout (GBK, ~-separated): [3] close, [5] open, [6] volume
    in lots (x100), [30] quote timestamp YYYYMMDDHHMMSS, [33] high, [34] low,
    [37] amount in 10k CNY. Volume/amount are converted to shares/CNY;
    turnover is estimated from outstanding shares when available.

    Returns (frame, failed_codes) — frame has date/open/high/low/close/
    volume/code plus amount and turnover when computable.
    """
    frames = []
    failed = []
    for i in range(0, len(codes), TENCENT_BATCH):
        chunk = codes[i:i + TENCENT_BATCH]
        url = TENCENT_QUOTE_URL + ",".join(_to_tencent_symbol(c) for c in chunk)
        text = None
        for attempt in range(TENCENT_RETRIES + 1):
            try:
                resp = requests.get(url, timeout=10)
                resp.encoding = "gbk"
                text = resp.text
                break
            except Exception:
                if attempt < TENCENT_RETRIES:
                    time.sleep(1 + attempt)
        if text is None:
            failed.extend(chunk)
            continue

        for line in text.strip().split("\n"):
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            code = key.split("_")[-1].strip('"')
            if code[:2].isalpha():  # sh601127 -> 601127
                code = code[2:]
            if "~" not in val:
                failed.append(code)
                continue
            f = val.strip('"\n').split("~")
            if len(f) < 38 or not f[30].startswith(trade_date):
                failed.append(code)
                continue
            try:
                close = float(f[3]); open_ = float(f[5])
                high = float(f[33]); low = float(f[34])
                volume = float(f[6]) * 100.0    # 手 → 股
                amount = float(f[37]) * 10000.0  # 万元 → 元
            except (ValueError, IndexError):
                failed.append(code)
                continue
            out_sh = (
                float(oshare_map.get(code, float("nan"))) if oshare_map else float("nan")
            )
            turnover = (
                volume / out_sh if out_sh == out_sh and out_sh > 0 else float("nan")
            )
            frames.append({
                "date": pd.Timestamp(
                    f"{trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:8]}"
                ),
                "open": open_, "high": high, "low": low, "close": close,
                "volume": volume, "code": code, "amount": amount,
                "turnover": turnover,
            })
        time.sleep(0.2)

    if not frames:
        return pd.DataFrame(), failed
    return pd.DataFrame(frames), failed


def _tencent_fallback(
    store, names, codes, trade_date: str, existing: pd.DataFrame,
) -> None:
    """Upsert the trade_date bars from Tencent snapshots for ``codes``.

    Prints progress; used as the closing-time fallback when the Sina daily
    API has not published the current session's bar yet.
    """
    if not codes:
        return
    oshare_map = (
        existing.dropna(subset=["outstanding_share"])
        .sort_values("date")
        .drop_duplicates("code", keep="last")
        .set_index("code")["outstanding_share"]
        .to_dict()
    )
    frame, failed = fetch_tencent_snapshot_bars(sorted(codes), trade_date, oshare_map)
    if not len(frame):
        print(f"[!] 腾讯快照无当日数据 ({len(failed)} 只失败), 跳过")
        return
    store.upsert(
        frame,
        names=names,
        source="tencent-snapshot",
        adjustment="qfq",
        failed_codes=failed,
        extra_metadata={
            "build_date": datetime.now().isoformat(),
            "updated": len(frame),
            "failed": len(failed),
            "fallback": "tencent-snapshot",
        },
    )
    print(
        f"✓ 腾讯收盘快照补齐 {trade_date} — {len(frame)} 行, {len(failed)} 失败"
    )


def build_cache(start_date: str = "20150101", end_date: str | None = None):
    """Build full parquet cache for CSI300 stocks."""
    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")

    codes, names = get_stock_pool()
    print(f"股票池(沪深300): {len(codes)} 只")
    print(f"时间范围: {start_date} ~ {end_date}")
    print(f"缓存目录: {CACHE_DIR}")
    print()

    store = get_historical_store()
    existing_df = store.load() if store.exists else None
    existing_codes = (
        set(existing_df["code"].unique()) if existing_df is not None else set()
    )
    freshness = store.per_stock_freshness(codes) if store.exists else {}
    if existing_df is not None:
        print(f"已有缓存: {len(existing_codes)} 只股票, 增量拉取新模式...")

    new_frames = []
    new_count = 0
    failed_codes = []

    for i, code in enumerate(codes):
        stock_start = start_date

        # Existing stocks advance independently from their own latest date.
        last_date = freshness.get(code)
        if last_date is not None:
            stock_start = (last_date + timedelta(days=1)).strftime("%Y%m%d")
            if stock_start >= end_date:
                continue  # Up to date

        if (i + 1) % 30 == 0:
            print(
                f"  [{i+1}/{len(codes)}] 进度... "
                f"(新增 {new_count}, 失败 {len(failed_codes)})",
                flush=True,
            )
            time.sleep(0.05)

        df = fetch_single_stock(code, stock_start, end_date)
        if df is not None and len(df) > 0:
            new_frames.append(df)
            new_count += 1
        else:
            failed_codes.append(code)

        time.sleep(0.06)

    print("\n合并写入 parquet...", flush=True)
    extra_metadata = {
        "build_date": datetime.now().isoformat(),
        "stock_count": len(codes),
        "new_fetched": new_count,
        "failed": len(failed_codes),
    }
    if new_frames:
        combined = store.upsert(
            pd.concat(new_frames, ignore_index=True),
            names=names,
            failed_codes=failed_codes,
            extra_metadata=extra_metadata,
        )
    elif existing_df is not None:
        combined = store.save(
            existing_df,
            names=names,
            failed_codes=failed_codes,
            extra_metadata=extra_metadata,
        )
    else:
        combined = store.save(
            pd.DataFrame(columns=["code", "date", "open", "high", "low", "close", "volume"]),
            names=names,
            failed_codes=failed_codes,
            extra_metadata=extra_metadata,
        )

    print("\n✓ 缓存构建完成")
    print(f"  股票数: {combined['code'].nunique()}")
    print(f"  总行数: {len(combined):,}")
    print(f"  新增: {new_count}, 失败: {len(failed_codes)}")
    print(f"  文件: {PARQUET_PATH}")


def update_cache(days: int = 30):
    """Incrementally update cache with recent data."""
    if not os.path.exists(PARQUET_PATH):
        print("缓存不存在，请先运行 --build")
        return

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days + 5)).strftime("%Y%m%d")

    codes, names = get_stock_pool()
    store = get_historical_store()
    existing = store.load()
    existing_codes = set(existing["code"].unique())

    # Identify codes needing update (existing + new), then advance each code
    # from its own latest date rather than from the dataset-wide maximum.
    all_codes = set(codes) | existing_codes
    new_codes = all_codes - existing_codes
    freshness = store.per_stock_freshness(all_codes)

    print(f"现有缓存: {len(existing_codes)} 只")
    print(f"当前成分股: {len(codes)} 只")
    print(f"新增成分股: {len(new_codes)} 只")
    print(f"增量更新范围: {start_date} ~ {end_date}")

    # Probe the Sina daily API for the current session's bar.  After the
    # close the qfq endpoint often lags by hours; when every cached stock is
    # already at the API's latest date, fall straight back to Tencent close
    # snapshots instead of burning ~9 minutes on empty per-stock fetches.
    today = datetime.now().date()
    probe = fetch_single_stock(
        next(iter(sorted(all_codes))),
        (datetime.now() - timedelta(days=3)).strftime("%Y%m%d"),
        end_date,
    )
    sina_latest = (
        probe["date"].max().date() if probe is not None and len(probe) else None
    )
    if sina_latest is not None and sina_latest < today:
        cache_current = all(
            freshness.get(c) is not None and freshness[c].date() >= sina_latest
            for c in all_codes
        )
        if cache_current:
            print("[fallback] 新浪日线接口尚未产出当日 bar，改用腾讯收盘快照补齐")
            _tencent_fallback(store, names, sorted(all_codes), end_date, existing)
            return
        print(
            f"[提示] 新浪接口最新 {sina_latest} (当日未产出), 逐只推进后补当日缺口"
        )

    frames = []
    updated = 0
    failed_codes = []

    for i, code in enumerate(sorted(all_codes)):
        code_start = start_date
        last_date = freshness.get(code)
        if last_date is not None:
            code_start = (last_date + timedelta(days=1)).strftime("%Y%m%d")
            if code_start >= end_date:
                continue  # Already current

        if (i + 1) % 50 == 0:
            print(
                f"  [{i+1}/{len(all_codes)}] 更新中... "
                f"(更新 {updated}, 失败 {len(failed_codes)})",
                flush=True,
            )

        df = fetch_single_stock(code, code_start, end_date)
        if df is not None and len(df) > 0:
            frames.append(df)
            updated += 1
        else:
            failed_codes.append(code)

        time.sleep(0.06)

    extra_metadata = {
        "build_date": datetime.now().isoformat(),
        "updated": updated,
        "failed": len(failed_codes),
    }
    if frames:
        store.upsert(
            pd.concat(frames, ignore_index=True),
            names=names,
            failed_codes=failed_codes,
            extra_metadata=extra_metadata,
        )
    else:
        store.save(
            existing,
            names=names,
            failed_codes=failed_codes,
            extra_metadata=extra_metadata,
        )

    print(
        f"\n✓ 增量更新完成 — {updated} 只更新, "
        f"{len(failed_codes)} 失败"
    )

    # Sina lagged behind the current session: backfill the gap from Tencent
    # close snapshots so the cache still ends on today's bar.
    if sina_latest is not None and sina_latest < today:
        freshness_after = store.per_stock_freshness(all_codes)
        stale = [
            c for c in all_codes
            if freshness_after.get(c) is None or freshness_after[c].date() < today
        ]
        if stale:
            _tencent_fallback(store, names, stale, end_date, existing)


def load_cached_data(
    start_date: str | None = None,
    end_date: str | None = None,
    codes: list[str] | None = None,
    min_days: int = 60,
) -> dict:
    """
    Load from parquet cache, return {code: DataFrame} dict.
    Each DataFrame has columns: date, open, high, low, close, volume.
    Only returns stocks with >= min_days of data in the date range.
    """
    store = get_historical_store()
    if not store.exists:
        raise FileNotFoundError(f"缓存不存在: {PARQUET_PATH}\n请先运行: python data_engine.py --build")

    df = store.load(start_date=start_date, end_date=end_date, codes=codes)

    klines = {}
    for code, group in df.groupby("code"):
        g = group.sort_values("date").reset_index(drop=True)
        if len(g) >= min_days:
            klines[code] = g

    return klines


def get_cache_stats() -> dict:
    """Return statistics about cached data."""
    store = get_historical_store()
    if not store.exists:
        return {"exists": False}

    df = store.load()
    codes = df["code"].unique()
    dates = df["date"]

    # Per-stock date ranges
    stock_ranges = {}
    for code, group in df.groupby("code"):
        d = group["date"]
        stock_ranges[code] = (str(d.min())[:10], str(d.max())[:10], len(d))

    return {
        "exists": True,
        "path": PARQUET_PATH,
        "n_stocks": len(codes),
        "n_rows": len(df),
        "date_min": str(dates.min())[:10],
        "date_max": str(dates.max())[:10],
        "size_mb": round(os.path.getsize(PARQUET_PATH) / 1_048_576, 1),
        "stocks_with_5yr": sum(1 for _, _, n in stock_ranges.values() if n >= 1200),
        "stocks_with_2yr": sum(1 for _, _, n in stock_ranges.values() if n >= 480),
        "stocks_with_60d": sum(1 for _, _, n in stock_ranges.values() if n >= 60),
    }


def check_missing():
    """Check which CSI300 stocks are missing or have insufficient data."""
    codes, names = get_stock_pool()

    if not os.path.exists(PARQUET_PATH):
        print(f"缓存不存在，{len(codes)} 只成分股全部缺失")
        return

    df = get_historical_store().load()
    cached_codes = set(df["code"].unique())

    missing = [c for c in codes if c not in cached_codes]
    short_data = []
    for c in cached_codes & set(codes):
        n = len(df[df["code"] == c])
        if n < 120:
            short_data.append((c, n))

    print(f"股票池(沪深300): {len(codes)}")
    print(f"缓存中有数据: {len(cached_codes & set(codes))}")
    print(f"完全缺失: {len(missing)}")
    print(f"数据不足 (<120天): {len(short_data)}")

    if missing:
        print(f"\n缺失股票 ({len(missing)}):")
        for c in missing[:20]:
            print(f"  {c} {names.get(c, '')}")
        if len(missing) > 20:
            print(f"  ... 等{len(missing)}只")

    if short_data:
        print(f"\n数据不足 ({len(short_data)}):")
        for c, n in short_data[:10]:
            print(f"  {c} {names.get(c,''):<10s} {n}天")


def load_for_training(
    train_start: str = "20180101",
    train_end: str = "20241231",
    test_start: str = "20250101",
    test_end: str | None = None,
    min_days: int = 60,
    horizon: int = 5,
) -> tuple:
    """
    Load data split for ML training from cache.
    Returns (train_klines, test_klines) — dicts of {code: DataFrame}.
    Feature window is automatically shifted to avoid look-ahead.
    """
    if test_end is None:
        test_end = datetime.now().strftime("%Y%m%d")

    all_data = load_cached_data(min_days=min_days + horizon + 1)

    train_klines = {}
    test_klines = {}

    for code, df in all_data.items():
        df = df.sort_values("date").reset_index(drop=True)

        # Train: data within [train_start, train_end]
        train_mask = (df["date"] >= pd.Timestamp(train_start)) & (
            df["date"] <= pd.Timestamp(train_end)
        )
        train_df = df[train_mask]
        if len(train_df) >= min_days + horizon + 1:
            train_klines[code] = train_df

        # Test: data within [test_start, test_end]
        test_mask = (df["date"] >= pd.Timestamp(test_start)) & (
            df["date"] <= pd.Timestamp(test_end)
        )
        test_df = df[test_mask]
        if len(test_df) >= min_days + horizon + 1:
            test_klines[code] = test_df

    return train_klines, test_klines


def check_freshness():
    """检查缓存新鲜度: 每只股票最新日期 vs 缓存全局最新日期。"""
    store = get_historical_store()
    if not store.exists:
        print("缓存不存在。运行 python data_engine.py --build 来创建。")
        return

    df = store.load()
    codes = sorted(df["code"].unique())
    freshness = store.per_stock_freshness(codes)
    latest = df["date"].max()
    today = datetime.now().date()

    stale, rows = [], []
    for c in codes:
        last = freshness.get(c)
        if last is None:
            stale.append(c)
            continue
        days_behind = (latest - last).days if last is not None else 0
        rows.append((c, last.date(), days_behind))
        if days_behind > 0:
            stale.append(c)

    print(f"缓存: {len(codes)} 只 | 全局最新: {latest.date()} | 今天: {today}")
    print(f"覆盖齐全 (全部到 {latest.date()}): {'✅' if not stale else '❌ ' + str(len(stale)) + ' 只落后'}")
    if stale:
        examples = sorted(
            (c, last, days) for c, last, days in rows if days > 0
        )[:10]
        for c, last, days in examples:
            print(f"  {c} 停在 {last} (落后 {days} 天)")
        if len(stale) > 10:
            print(f"  ... 共 {len(stale)} 只")
    if latest.date() < today:
        print(f"[提示] 缓存最新 {latest.date()} < 今天 {today}: 新浪接口可能延迟, "
              f"再跑 --update 将自动走腾讯收盘快照兜底")


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Engine: akshare → parquet 缓存")
    parser.add_argument("--build", action="store_true", help="首次构建全量缓存")
    parser.add_argument("--update", action="store_true", help="增量更新最近30天")
    parser.add_argument("--stats", action="store_true", help="查看缓存统计")
    parser.add_argument("--check-fresh", action="store_true", help="检查缓存新鲜度")
    parser.add_argument("--check-missing", action="store_true", help="检查缺失股票")
    parser.add_argument("--start", default="20150101", help="构建起始日期 (默认2015)")
    parser.add_argument("--end", help="构建截止日期 (默认今天)")
    args = parser.parse_args()

    try:
        if args.build:
            build_cache(start_date=args.start, end_date=args.end)
        elif args.update:
            update_cache()
        elif args.stats:
            stats = get_cache_stats()
            if not stats["exists"]:
                print("缓存不存在。运行 python data_engine.py --build 来创建。")
            else:
                print(f"数据缓存统计")
                print(f"{'='*50}")
                print(f"文件: {stats['path']}")
                print(f"大小: {stats['size_mb']:.1f} MB")
                print(f"股票数: {stats['n_stocks']}")
                print(f"总行数: {stats['n_rows']:,}")
                print(f"日期范围: {stats['date_min']} ~ {stats['date_max']}")
                print(f"≥5年数据: {stats['stocks_with_5yr']} 只")
                print(f"≥2年数据: {stats['stocks_with_2yr']} 只")
                print(f"≥60天数据: {stats['stocks_with_60d']} 只")
        elif args.check_missing:
            check_missing()
        elif args.check_fresh:
            check_freshness()
        else:
            parser.print_help()
    except KeyboardInterrupt:
        print("\n中断")

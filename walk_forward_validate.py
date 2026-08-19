"""Walk-forward 无泄漏验证 — 三段截止日训练 + 样本外回测。

用法:
    python walk_forward_validate.py

对每个截止日 cutoff:
  1. 用 label_end_date <= cutoff 的样本全量训练 (300 只 × 40 采样日);
  2. 用该模型的 out-of-time 分数 (每个调仓日 t 只用 <=t 的行情) 回测
     [cutoff+1, 2026-07-31] 窗口 (严格样本外);
  3. 最后一个 cutoff (2026-07-31) 的模型晋升为生效模型。

结果写入 data_cache/walk_forward_results.json。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
import _proxy_bypass  # noqa: E402

import pandas as pd  # noqa: E402

from data_engine import load_cached_data  # noqa: E402
from quant.models.trainer import ModelArtifact  # noqa: E402
from quant.services.backtest import BacktestService  # noqa: E402
from quant.services.training import TrainService  # noqa: E402

# (训练截止日, 样本外验证起点, 是否晋升为生效模型)
CUTOFFS = [
    ("2026-05-31", "2026-06-01", False),
    ("2026-06-30", "2026-07-01", False),
    ("2026-07-31", None, True),
]
END = "2026-07-31"


def main() -> None:
    results: list[dict] = []
    for cutoff, val_start, promote in CUTOFFS:
        entry: dict = {"train_cutoff": cutoff}
        t0 = time.time()
        trainer = TrainService()
        summary = trainer.train(
            max_stocks=300,
            max_dates=250,
            n_splits=3,
            train_end_date=cutoff,
            promote=promote,
        )
        entry.update(
            {
                "n_rows": summary.n_rows,
                "n_features": summary.n_features,
                "cv_mean_ic": summary.cv_mean_ic,
                "cv_std_ic": summary.cv_std_ic,
                "artifact": summary.artifact_path,
                "promoted": summary.promoted_path or "",
                "train_seconds": round(time.time() - t0, 1),
            }
        )
        print(
            f"[{cutoff}] 样本 {summary.n_rows} | CV IC {summary.cv_mean_ic:+.4f}"
            f" ± {summary.cv_std_ic:.4f} | 耗时 {entry['train_seconds']}s"
            f"{' | 已晋升' if summary.promoted_path else ''}",
            flush=True,
        )

        if val_start:
            artifact = ModelArtifact.load(summary.artifact_path)

            def loader():
                return (artifact.model, None, list(artifact.feature_names), "lgbm")

            bt = BacktestService(
                initial_capital=100_000.0,
                model_loader=loader,
            )
            t1 = time.time()
            bt_summary = bt.run(
                start=val_start, end=END, top_n=10, rebalance_freq=5
            )
            entry.update(
                {
                    "oos_start": val_start,
                    "oos_end": END,
                    "oos_total_return": bt_summary.total_return,
                    "oos_annual_return": bt_summary.annual_return,
                    "oos_final_equity": bt_summary.final_equity,
                    "oos_sharpe": bt_summary.sharpe_ratio,
                    "oos_max_drawdown": bt_summary.max_drawdown,
                    "oos_max_drawdown_date": bt_summary.max_drawdown_date,
                    "oos_fills": bt_summary.total_fills,
                    "oos_roundtrips": bt_summary.total_roundtrips,
                    "oos_win_rate": bt_summary.win_rate,
                    "oos_backtest_seconds": round(time.time() - t1, 1),
                }
            )
            print(
                f"  样本外回测 {val_start}~{END}: 收益 {bt_summary.total_return:+.2f}%"
                f" | 期末 ¥{bt_summary.final_equity:,.2f}"
                f" | 夏普 {bt_summary.sharpe_ratio}"
                f" | 回撤 {bt_summary.max_drawdown:.2f}%"
                f" | {entry['oos_fills']} 笔成交 | 胜率 {bt_summary.win_rate:.1f}%"
                f" | 耗时 {entry['oos_backtest_seconds']}s",
                flush=True,
            )

        results.append(entry)

    out_path = PROJECT_ROOT / "data_cache" / "walk_forward_results.json"
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n✓ 结果已写入 {out_path}")


if __name__ == "__main__":
    main()

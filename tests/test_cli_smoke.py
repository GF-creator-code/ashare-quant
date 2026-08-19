"""CLI smoke tests — every subcommand must return without crashing.

Runs the real CLI as a subprocess with offline/embedded fixtures where
possible.  Network-dependent commands (``monitor``) are skipped when the
network is unavailable.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PARQUET = PROJECT_ROOT / "data_cache" / "csi300_daily.parquet"

requires_data = pytest.mark.skipif(
    not DATA_PARQUET.exists(),
    reason="需要数据缓存: 请先运行 python data_engine.py --build",
)


def run_cli(
    *args: str, timeout: int = 300, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    """运行 ``python -m quant.cli.main <args>`` 并返回结果。"""
    import os as _os

    full_env = dict(_os.environ)
    full_env["PYTHONUTF8"] = "1"
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, "-m", "quant.cli.main", *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=full_env,
    )


def test_cli_help():
    result = run_cli("--help", timeout=60)
    assert result.returncode == 0
    assert "screen" in result.stdout


@requires_data
def test_cli_screen_smoke():
    """screen 走服务层 (缓存模式, 离线)。"""
    result = run_cli("screen", "--top", "5", timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Code" in result.stdout
    assert "Name" in result.stdout


def test_cli_analyze_smoke():
    """analyze 使用缓存数据降级 (离线安全)。"""
    result = run_cli("analyze", "000001", timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "因子分析" in result.stdout
    assert "000001" in result.stdout


def test_cli_risk_smoke():
    result = run_cli("risk", "--action", "status", timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "风控" in result.stdout


@requires_data
def test_cli_train_smoke(tmp_path):
    """train 使用 ModelTrainer 面板路径 (--quick 小面板)。

    模型产物写入临时目录 (QUANT_MODELS_DIR), 不污染生产 models/ 目录。
    """
    models_dir = tmp_path / "models"
    result = run_cli(
        "train", "--quick", timeout=420, env={"QUANT_MODELS_DIR": str(models_dir)}
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "模型训练" in result.stdout
    # 训练产物确实写入隔离目录
    assert any(models_dir.glob("lgbm_*.pkl")), "训练应产出 lgbm 模型文件"


def test_cli_journal_smoke():
    result = run_cli("journal", "--action", "stats", timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "决策统计" in result.stdout


@requires_data
def test_cli_backtest_smoke():
    # 短区间: 逐调仓日无泄漏评分使全区间回测耗时较长, 冒烟测试用 1 个月窗口
    result = run_cli(
        "backtest", "--start", "2026-07-01", "--end", "2026-07-31",
        "--top", "3", "--rebalance", "10", timeout=420,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "回测报告" in result.stdout


def test_cli_monitor_smoke():
    """monitor 需要网络; 不可用时跳过。"""
    try:
        result = run_cli("monitor", "--codes", "000001", timeout=180)
    except subprocess.TimeoutExpired:
        pytest.skip("网络不可用或行情接口超时")
    if result.returncode != 0:
        combined = (result.stdout + result.stderr).lower()
        if any(keyword in combined for keyword in ("prox", "网络", "timeout", "超时", "获取失败")):
            pytest.skip("网络不可用: " + combined[-300:])
        pytest.fail(f"monitor 失败: {result.stderr[-2000:]}")
    assert result.returncode == 0
    assert "监控" in result.stdout

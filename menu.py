"""
量化交易系统 — 终端快捷菜单
用法: python menu.py

v4.0: 使用统一基础设施, 修复 shell=True 安全问题。
"""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _proxy_bypass  # noqa
from datetime import datetime
from project_config import PROJECT_ROOT, get_python
from quant.core.calendar import is_market_hours
from quant.core.logging import get_logger

logger = get_logger(__name__)

CD = str(PROJECT_ROOT / "TradingAgents-main")
PY = get_python()
ROOT = str(PROJECT_ROOT)


def run(script, args="", timeout=300):
    """Run a project Python script, return output.

    v4.0: 使用 list 参数 (无 shell=True)，安全且跨平台。
    """
    script_path = os.path.join(ROOT, script)
    if not os.path.exists(script_path):
        script_path = script  # fallback

    cmd = [PY, script_path] + (args.split() if args else [])
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        logger.warning(f"脚本超时: {script} ({timeout}s)")
        return "[超时]"
    except FileNotFoundError:
        logger.error(f"找不到 Python: {PY}")
        return f"[错误: 找不到 Python]"
    except Exception as e:
        logger.error(f"脚本失败: {script} — {e}")
        return f"[错误: {e}]"


def show_top20():
    """Step 2: P0 screening — use cache for speed (~5s, not 5min)"""
    print("P0 选股中 (~5秒, 缓存模式)...")
    out = run("p0_realtime_screener.py", "--top 20 --use-cache", timeout=120)
    # Extract just the ranking table
    lines = out.split("\n")
    in_table = False
    header_printed = False
    for line in lines:
        if "实时排名" in line:
            in_table = True
            continue
        if in_table:
            if "---" in line:
                if not header_printed:
                    header_printed = True
                    print("-" * 70)
                    continue
                else:
                    break
            if header_printed and line.strip():
                print(line)
    # Print summary line
    for line in lines:
        if "耗时:" in line or "有效股票:" in line:
            print(line.strip())
    # Hint
    for line in lines:
        if ">>" in line:
            print(line.strip())


def analyze_stock(code):
    """Step 3: P1 factor anchor"""
    print(f"P1 因子锚定 {code}...")
    out = run(f"p1_factor_anchor.py", f"{code} --inject -o p1_ctx_{code}.txt", timeout=120)
    for line in out.split("\n"):
        if any(kw in line for kw in ["综合信号", "多空分解", "已保存"]):
            print(line.strip())


def portfolio_status():
    """Step 4: risk check"""
    out = run("p2_risk_manager.py", "--status", timeout=60)
    print(out)


def portfolio_update():
    """Update portfolio prices + risk"""
    out = run("p2_risk_manager.py", "--update", timeout=120)
    for line in out.split("\n"):
        if any(kw in line for kw in ["风控", "熔断", "总市值", "浮动盈亏", "回撤", "⚠"]):
            print(line.strip())


def suggest_size(code):
    """Kelly position sizing"""
    out = run("p2_risk_manager.py", f"--suggest-size {code} --regime auto --score-pct 70", timeout=120)
    print(out)


def monitor(codes=""):
    """P5 live monitor"""
    args = f"--codes {codes} --once" if codes else "--once"
    run("p5_live_monitor.py", args, timeout=30)
    # Quick cache-based check as fallback
    try:
        import pandas as pd
        df = pd.read_parquet(os.path.join(ROOT, "data_cache", "csi300_daily.parquet"))
        target = codes.split()[0] if codes else "601398"
        rows = df[df["code"] == target]
        if len(rows) > 0:
            r = rows.sort_values("date").iloc[-1]
            p = float(r["close"])
            d = str(r["date"])[:10]
            print(f"{d} {target}={p:.2f}")
    except Exception:
        pass


def show_menu():
    market_status = "🟢 盘中" if is_market_hours() else "⚪ 盘后"
    print(f"""
  ═══ 量化交易系统 v4.0  {datetime.now().strftime('%m-%d %H:%M')} {market_status} ═══
  [1] 更新数据    [2] 选股 Top20   [3] 分析股票
  [4] 持仓状态    [5] 更新风控     [6] 仓位建议
  [7] 盘中监控    [8] 模型训练     [9] 决策统计
  [0] 退出
  """)


def main():
    while True:
        show_menu()
        ch = input("  → ").strip()

        if ch == "1":
            print("data_engine --update ...")
            out = run("data_engine.py", "--update", timeout=300)
            print(out.split("\n")[-2] if out else "完成")

        elif ch == "2":
            show_top20()

        elif ch == "3":
            code = input("  代码: ").strip()
            if code:
                analyze_stock(code)

        elif ch == "4":
            portfolio_status()

        elif ch == "5":
            portfolio_update()

        elif ch == "6":
            code = input("  代码: ").strip()
            if code:
                suggest_size(code)

        elif ch == "7":
            codes = input("  代码 (回车=601398): ").strip() or "601398"
            monitor(codes)

        elif ch == "8":
            print("训练中 (10-30min)...")
            out = run("p0_realtime_screener.py", "--train --optimize", timeout=1800)
            for line in out.split("\n")[-5:]:
                print(line)

        elif ch == "9":
            out = run("p6_decision_journal.py", "--stats", timeout=30)
            print(out)

        elif ch == "0":
            print("退出")
            break

        else:
            print("  无效, 输入 0-9")

        input("\n  [回车继续] ")


if __name__ == "__main__":
    main()

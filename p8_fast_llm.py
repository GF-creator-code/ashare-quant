"""
P8: LLM 快速分析模式
====================
切换快速模型，分析速度从 7-10分钟 → 2-3分钟。
准确性略降但适合快速扫描，最终决策仍可切回深度模型确认。

用法:
  python p8_fast_llm.py              # 快速模式
  python p8_fast_llm.py --pro        # 标准模式 (更深思, 更准但更慢)
  python p8_fast_llm.py --single     # 单分析师模式 (仅 market, 最快)
  python p8_fast_llm.py --provider openai  # 指定 LLM 提供商
"""

import os, sys, subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from project_config import TRADINGAGENTS_DIR, get_python

TRADING_DIR = TRADINGAGENTS_DIR


def get_env_overrides(use_flash: bool = True, single_analyst: bool = False) -> dict:
    """Build environment variable overrides for fast mode.

    Uses env vars instead of .env file patching — safer and provider-agnostic.
    Specific model names are set in .env / llm_config; this function only
    controls the behavioral flags.
    """
    overrides = {}

    if single_analyst:
        overrides["TRADINGAGENTS_MAX_DEBATE_ROUNDS"] = "0"
        overrides["TRADINGAGENTS_MAX_RISK_ROUNDS"] = "0"

    return overrides


def main():
    import argparse
    parser = argparse.ArgumentParser(description="P8 LLM 快速分析")
    parser.add_argument("--pro", action="store_true",
                        help="标准模式 (深度思考模型, 更准但更慢)")
    parser.add_argument("--single", action="store_true",
                        help="单分析师 (最快, 欠深度)")
    parser.add_argument("--provider", type=str, default=None,
                        help="LLM 提供商 (deepseek/openai/anthropic/google/...)")
    args = parser.parse_args()

    use_flash = not args.pro

    # Try to get model names from llm_config if available
    try:
        from llm_config import get_llm_config
        llm = get_llm_config()
        if args.provider:
            os.environ["LLM_PROVIDER"] = args.provider
            from llm_config import reset_llm_config
            reset_llm_config()
            llm = get_llm_config()
        deep_model = llm.deep_think_llm
        quick_model = llm.quick_think_llm
        provider_name = llm.provider
    except ImportError:
        # Fallback: read from env directly
        deep_model = os.environ.get("TRADINGAGENTS_DEEP_THINK_LLM", "deepseek-v4-pro")
        quick_model = os.environ.get("TRADINGAGENTS_QUICK_THINK_LLM", "deepseek-v4-flash")
        provider_name = os.environ.get("LLM_PROVIDER", "deepseek")

    chosen_model = quick_model if use_flash else deep_model
    mode_desc = (f"⚡ 快速模式 ({provider_name} {quick_model}, ~2-3min)" if use_flash else
                 f"🎯 精准模式 ({provider_name} {deep_model}, ~7-10min)")
    if args.single:
        mode_desc += " + 单分析师 (跳过辩论)"

    print(f"""
╔══════════════════════════════════════════╗
║  P8 LLM 分析                             ║
║  {mode_desc:<35s} ║
╚══════════════════════════════════════════╝
""")

    try:
        # Build environment with overrides
        env_overrides = get_env_overrides(use_flash=use_flash,
                                          single_analyst=args.single)
        if use_flash:
            # Use quick model for both deep and quick thinking
            env_overrides["TRADINGAGENTS_DEEP_THINK_LLM"] = chosen_model
            env_overrides["TRADINGAGENTS_QUICK_THINK_LLM"] = chosen_model

        # Merge with current environment
        run_env = os.environ.copy()
        run_env.update(env_overrides)

        # Run TradingAgents via Python module (cross-platform)
        venv_python = get_python()
        print(f"[启动] TradingAgents ({provider_name})...\n")
        subprocess.run(
            [venv_python, "-m", "cli.main", "analyze"],
            cwd=str(TRADING_DIR),
            env=run_env,
        )

    except KeyboardInterrupt:
        print("\n[中断]")


if __name__ == "__main__":
    main()

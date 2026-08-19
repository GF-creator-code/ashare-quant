# A-Share Quantitative Trading System (A股量化交易系统 v4.0)

![CI](https://github.com/GF-creator-code/ashare-quant/actions/workflows/ci.yml/badge.svg)

A modular quantitative trading pipeline for Chinese A-share stocks: factor-based screening → multi-agent LLM analysis → risk-managed execution.

---

## Overview / 概述

This system screens CSI 300 stocks using a **47-feature model (42 technical + 5 cross-sectional)** ranked by LightGBM, then feeds top picks into **TradingAgents** — a multi-agent LLM framework — for deep analysis. A Kelly-based risk manager handles position sizing, stop-loss, and portfolio circuit breakers.

- **47-feature model**: 42 V1/V2 technical factors (momentum / volatility / candlestick / trend) + 5 cross-sectional factors (rank momentum, relative strength, market momentum). 基本面 (V3) / 资金流 (V4) 因子需单独合并, 不参与生产打分
- **Multi-model ensemble**: LightGBM (primary) + XGBoost/CatBoost (optional) with Ridge stacking
- **Multi-LLM support**: DeepSeek / OpenAI / Anthropic / Google Gemini / xAI Grok / Qwen / GLM / MiniMax / OpenRouter / Ollama / Azure
- **Risk management**: Hard stop (-8%), ATR trailing stop, 15% drawdown circuit breaker, Kelly position sizing
- **Data**: akshare (新浪 qfq 日线) + **腾讯收盘快照兜底** (新浪延迟时 18s 补齐全市场当日 bar), parquet 缓存 (原子写, (code,date) 唯一)

## Architecture / 架构

```
data_engine.py  (akshare 新浪 → parquet 缓存, 腾讯快照兜底, --check-fresh 检查)
       │
       ▼
quant/factors + quant/data  (因子与数据服务层, 唯一实现)
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  Daily Workflow:                                     │
│                                                      │
│  data_engine --update  (incremental data update)     │
│       │                                              │
│       ▼                                              │
│  p0_realtime_screener --top 10  (47-feature scoring) │
│       │                                              │
│       ▼                                              │
│  signal_tracker --record   (每日 Top-N 信号留痕)     │
│       │                                              │
│       ▼                                              │
│  Human filtering: 10 → 2~3 picks                     │
│       │                                              │
│       ▼                                              │
│  p1_factor_anchor <CODE> --inject  (quant context)   │
│       │                                              │
│       ▼                                              │
│  TradingAgents analyze  (multi-agent LLM analysis)   │
│       │                                              │
│       ▼                                              │
│  p2_risk_manager  (canonical ledger, 30% 单票上限)   │
│  p5_live_monitor --interval 60   (live monitoring)   │
│       │                                              │
│       ▼                                              │
│  signal_tracker --settle / --report  (5日收益回填)   │
└──────────────────────────────────────────────────────┘
```

## Verification / 验证

- **audit_profitability.py** — 通过服务层接口审计模型盈利能力: 生产模型逐调仓日 out-of-time 打分, Top5/10/20 三档 + 等权基准, 93s 完成
- **run_backtest.py** — 正式回测 (真实模型信号 Top10 等权, 5 日调仓, T+1 开盘成交, 训练标签 purge)
- **tests/** — 190+ pytest (账本不变量, CV 日期隔离, 因子 schema, 回测引擎, 校准, CLI smoke; 数据缓存缺失时 CLI smoke 自动 skip)

## Quick Start / 快速开始

### Prerequisites / 环境要求

- Python 3.10+
- Git (for TradingAgents submodule)
- An LLM API key (DeepSeek recommended for Chinese markets)

### Setup / 安装

```bash
# 1. Clone and enter project
git clone <repo-url>
cd ashare-quant

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure LLM provider
cp .env.example .env
# Edit .env: set LLM_PROVIDER and your API key

# 5. Configure TradingAgents
cp .env.example TradingAgents-main/.env
# Edit TradingAgents-main/.env similarly

# 5b. (Optional) Customize strategy / discipline parameters
cp discipline.example.json discipline.json
# Edit discipline.json: stop-loss, buy zones, filter thresholds, position sizing

# 6. First run: build data cache and train model
python data_engine.py --build     # 30-60 min, one time only
python p0_realtime_screener.py --train  # 10-30 min
```

### Daily Use / 日常使用

```bash
# Interactive menu (recommended)
python menu.py

# Or step by step:
python data_engine.py --update          # 1. Update data
python p0_realtime_screener.py --top 20  # 2. Screen stocks
python scripts/analyze_realtime.py      # 2b. Holdings rank + buyability (任意目录可跑; 无账本时 --cash 指定现金)
python p1_factor_anchor.py <CODE> --inject  # 3. Factor anchor
python p7_daily_decision.py             # 4. Full daily decision
python p5_live_monitor.py --interval 60  # 5. Live monitor
```

### Web Dashboard / Web 仪表盘（可选）

```bash
# Backend (FastAPI)
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload

# Frontend (React + Vite)
cd frontend && npm install && npm run dev
```

### Testing / 测试

```bash
pip install pytest
pytest tests/ -q          # 190+ tests: ledger invariants, CV date isolation,
                          # factor schema, backtest engine, calibration, CLI smoke
```

## Multi-LLM Configuration / 多模型配置

Set `LLM_PROVIDER` in `.env` to switch providers. All provider-specific settings (model names, pricing, backend URL) are resolved automatically.

| Provider | deep_think Model | quick_think Model | Approx. Cost/Stock |
|----------|-----------------|-------------------|-------------------|
| **DeepSeek** | deepseek-v4-pro | deepseek-v4-flash | ~$0.003 |
| **OpenAI** | o1 | gpt-4o | ~$0.04 |
| **Anthropic** | claude-opus-4 | claude-sonnet-4 | ~$0.06 |
| **Google** | gemini-2.5-pro | gemini-2.5-flash | ~$0.01 |
| **xAI** | grok-3 | grok-3-mini | ~$0.006 |
| **Qwen** | qwen-max | qwen-plus | ~$0.003 |
| **GLM** | glm-6 | glm-6-flash | ~$0.002 |
| **Ollama** | (local model) | (local model) | Free |

To override model names or backend URL, set `TRADINGAGENTS_DEEP_THINK_LLM`, `TRADINGAGENTS_QUICK_THINK_LLM`, or `TRADINGAGENTS_LLM_BACKEND_URL` in `.env`.

See `.env.example` for all supported providers and their API key formats.

## Pipeline Modules / 流水线模块

| Module | Description |
|--------|-------------|
| `data_engine.py` | akshare → parquet cache. Build once, update daily |
| `trainer.py` | Multi-model trainer (LGBM + XGBoost/CatBoost + Ridge ensemble) |
| `p0_realtime_screener.py` | Realtime screening: 47-feature model scoring → Top N |
| `signal_tracker.py` | Daily Top-N signal logging + 5-day outcome settlement |
| `p1_factor_anchor.py` | Factor report + TradingAgents context injection |
| `p2_risk_manager.py` | Risk control: stop-loss, ATR trailing, circuit breaker, Kelly sizing; `--mark-from-cache` 离线估值兜底 |
| `p3_forward_validator.py` | Forward-window validation with bootstrap IC |
| `p4_pipeline.py` | Tiered screening pipeline + cost estimation |
| `p5_live_monitor.py` | Intraday monitoring + risk alerts |
| `p6_decision_journal.py` | Structured LLM decision logging + N-day review |
| `p7_daily_decision.py` | Interactive daily decision (5-phase workflow) |
| `p8_fast_llm.py` | Fast LLM analysis mode |
| `menu.py` | Terminal quick menu |
| `llm_config.py` | Multi-LLM provider configuration registry |
| `project_config.py` | Centralized path discovery |

## Project Structure / 项目结构

```
$PROJECT_ROOT/
├── README.md                  ← This file
├── docs/                      ← Operations & architecture guides
│   ├── OPERATIONS.md          ← Daily workflows, discipline rules, pitfalls
│   └── ARCHITECTURE.md        ← Module reference & modification guide
├── .env.example               ← LLM configuration template
├── .gitignore                 ← Excludes personal state, caches, models
├── requirements.txt           ← Python dependencies
├── pyproject.toml             ← Package metadata
├── LICENSE                    ← MIT License
├── llm_config.py              ← Multi-LLM provider registry
├── project_config.py          ← Path discovery (compat layer)
├── _proxy_bypass.py           ← Windows proxy bypass
├── menu.py                    ← Terminal shortcut menu
├── common_features.py         ← 56 factor definitions + signal strength
├── data_engine.py             ← Data engine: akshare → parquet
├── trainer.py                 ← Model trainer
├── p0_realtime_screener.py    ← Realtime screening
├── p1_factor_anchor.py        ← Factor anchoring
├── p2_risk_manager.py         ← Risk management + portfolio ledger
├── p3_forward_validator.py    ← Forward validation
├── p4_pipeline.py             ← Tiered pipeline
├── p5_live_monitor.py         ← Live monitoring
├── p6_decision_journal.py     ← Decision journal
├── p7_daily_decision.py       ← Daily decision
├── p8_fast_llm.py             ← Fast LLM analysis
├── signal_tracker.py          ← Signal logging + outcome settlement
├── run_backtest.py            ← Formal backtest
├── audit_profitability.py     ← Model profitability audit
├── scripts/analyze_realtime.py← Holdings rank + buyability report
├── quant/                     ← Shared infrastructure package
├── backend/                   ← FastAPI web backend
├── frontend/                  ← React dashboard
├── tests/                     ← pytest suite
├── data_cache/                ← Parquet cache (generated, gitignored)
├── models/                    ← Trained models (generated, gitignored)
├── p4_cache/                  ← Screening cache (generated, gitignored)
├── p6_journal/                ← Decision journal (private, gitignored)
└── TradingAgents-main/        ← Multi-agent LLM framework (MIT)
```

## Documentation / 文档

- **[docs/OPERATIONS.md](docs/OPERATIONS.md)** — 运维手册：每日流程、纪律规则、已知坑、对账方法
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — 架构指南：模块详解、数据流、修改指南、命令速查

## FAQ

**Q: Why does `_proxy_bypass.py` exist?**
A: Windows sometimes sets a system proxy (127.0.0.1:7890) that interferes with akshare requests. This module monkey-patches `requests` to disable proxy lookups. It is harmless on non-Windows systems.

**Q: Can I use this for non-Chinese markets?**
A: The factor model and data pipeline are designed for A-shares. To adapt: (1) replace `akshare` with your market's data source, (2) update `data_engine.py` to fetch your symbols, (3) adjust `TRADINGAGENTS_DATA_VENDOR` to `yfinance` or another provider.

**Q: Do I need to use TradingAgents?**
A: The factor screening (P0-P3) works independently. TradingAgents provides LLM-powered deep analysis, but you can skip it and make decisions based on factor reports alone.

## Disclaimer / 免责声明

This project is for **educational and research purposes only**. It does not constitute financial advice. Past performance does not guarantee future results. Trading stocks involves risk of loss. Use at your own discretion.

本项目仅供学习和研究使用，不构成任何投资建议。股市有风险，投资需谨慎。

## License

MIT License — see [LICENSE](LICENSE) file.

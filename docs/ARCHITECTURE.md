# 架构与维护指南（Architecture Guide）

## 项目概览

A股量化选股 + AI 深度分析流水线。核心思路：**因子模型排序 → 人工过滤 → LLM 多智能体分析 → 风控执行**。

- **LLM**: 多模型支持 (DeepSeek / OpenAI / Anthropic / Google / xAI / Qwen / GLM / MiniMax / OpenRouter / Ollama / Azure，见 `.env.example`)
- **数据**: akshare（新浪 qfq 日线 + 腾讯收盘快照兜底）
- **模型**: LightGBM (主力) + XGBoost/CatBoost (可选)，Ridge 堆叠集成
- **输出语言**: 中文

## 目录结构

```
$PROJECT_ROOT/
├── README.md                  ← 快速开始
├── docs/                      ← 本目录：运维与架构文档
├── .env.example               ← LLM 配置模板
├── _proxy_bypass.py           ← 代理绕过（网络脚本最先导入）
│
│   === 核心流水线 (P0-P8) ===
├── project_config.py          ← [共享] 路径发现 + Python 解释器发现（兼容层）
├── common_features.py         ← [共享] 56 因子定义 (V1+V2+V3+V4) + 信号强度
├── data_engine.py             ← akshare → parquet 数据缓存
├── trainer.py                 ← 多模型训练器
├── p0_realtime_screener.py    ← 选股：训练模型 / 实时筛选 Top N
├── p1_factor_anchor.py        ← 因子锚定：单票量化报告 / 注入 TradingAgents
├── p2_risk_manager.py         ← 风控：持仓账本 + 止损 + 熔断
├── p3_forward_validator.py    ← 验证：前向窗口滚动回测
├── p4_pipeline.py             ← 管线：分级筛选 + 成本估算
├── p5_live_monitor.py         ← 监控：盘中实时行情 + 风控告警
├── p6_decision_journal.py     ← 决策日志：LLM 结构化记录 + 回看验证
├── p7_daily_decision.py       ← 一键日度决策：选股→锚定→仓位→持仓
├── p8_fast_llm.py             ← 快速 LLM 分析（flash 切换 + 单分析师）
├── signal_tracker.py          ← 每日 Top10 信号留痕 + 5 日收益结算
├── run_backtest.py            ← 正式回测（Top10 等权 / 5 日调仓 / T+1 开盘成交）
├── walk_forward_validate.py   ← 走查验证
├── audit_profitability.py     ← 模型盈利能力审计（服务层接口）
├── scripts/analyze_realtime.py← 持仓排名 + 可买性清单
│
│   === 服务层 ===
├── quant/                     ← 统一基础设施包
│   ├── core/                  ← 配置 (唯一配置源)、交易日历、日志
│   ├── data/                  ← 数据域模型 / 网络 / parquet 存储
│   ├── factors/               ← 因子计算与校验（唯一实现）
│   ├── models/                ← 训练器 / 集成 / 校准 / 面板 CV
│   ├── portfolio/             ← 账本（ledger adapter）
│   ├── risk/                  ← 回测风控
│   ├── services/              ← 数据/因子/训练/筛选/组合/日志服务层
│   └── cli/                   ← 统一 CLI 展示层
├── backend/                   ← FastAPI Web 后端（REST + WebSocket）
├── frontend/                  ← React + Vite Web 仪表盘
├── tests/                     ← 185+ pytest 测试
│
│   === 数据 & 模型 & 状态（运行期生成，已 gitignore）===
├── data_cache/                ← parquet 日线缓存 (data_engine 生成)
├── models/                    ← 训练产出 (lgbm_*.pkl / ensemble.pkl)
├── p2_portfolio_state.json    ← 持仓账本 (P2 读写，私有)
├── p3_validation_results.json ← 前向验证结果
├── p4_cache/                  ← P4 筛选缓存 (1h TTL)
├── p6_journal/                ← 决策日志数据（私有）
│
│   === 外部依赖 ===
└── TradingAgents-main/        ← LLM 多智能体框架 (独立项目, MIT)
    ├── tradingagents/         ← 核心代码
    ├── cli/                   ← CLI 入口
    └── .env.example           ← 需复制为 .env 并填写 API Key
```

## 架构：P0 → P8 数据流

```
data_engine.py (akshare → parquet 缓存, 腾讯快照兜底)
       │
       ▼
trainer.py / p0 --train  (LightGBM 训练, 时间衰减加权)
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  每日工作流:                                          │
│                                                      │
│  data_engine --update  (增量更新日线)                 │
│       │                                              │
│       ▼                                              │
│  p0_realtime_screener --top 20  (47特征模型排序)      │
│       │                                              │
│       ▼                                              │
│  人工过滤: 20 → 2~3 只                                │
│       │                                              │
│       ▼                                              │
│  p1_factor_anchor <CODE> --inject  (生成量化上下文)   │
│       │                                              │
│       ▼                                              │
│  tradingagents analyze  (LLM 深度分析 + 因子注入)     │
│       │                                              │
│       ▼                                              │
│  p6_decision_journal --record  (记录 LLM 决策)        │
│       │                                              │
│       ▼                                              │
│  p2_risk_manager --suggest-size  (Kelly 仓位建议)     │
│  p2_risk_manager --add  (开仓，自动设止损)            │
│       │                                              │
│       ▼                                              │
│  p5_live_monitor --interval 60  (盘中监控 + 告警)     │
│       │                                              │
│       ▼                                              │
│  signal_tracker --settle/--review  (N 天后验证)       │
│                                                      │
│  加速分析: p8_fast_llm --flash (2-3min vs 7-10min)    │
└──────────────────────────────────────────────────────┘
```

## 各模块要点

### `quant/core/config.py` — 唯一配置源
- 所有路径基于本文件位置推导（向上三级 = 项目根），不依赖 CWD，可整体移动目录。
- 环境变量可覆盖关键配置；交易时段、轮询参数等常量均在此定义。
- `project_config.py` / `backend/app/config.py` 均为向后兼容层，委托到此处。

### `common_features.py` — 因子定义中心
- **56 个因子** (FEATURE_COLUMNS)：24 V1 + 18 V2 技术因子（生产用 42 个）+ 7 V3 基本面 + 7 V4 资金流向（按需合并，不参与生产打分）。
- `N_V1 = 24`、`N_TECH = 42`、`N_V4 = 7` 为向后兼容关键常量，不要改。
- **修改注意**：新因子必须追加到 FEATURE_COLUMNS 末尾，不能改变现有顺序。

### `_proxy_bypass.py` — 代理绕过
- Windows 系统代理（如 127.0.0.1:7890）会干扰行情请求；本模块按行情主机名单设置 `NO_PROXY`，无全局补丁。
- 所有需要网络的脚本最开头：
  ```python
  import os, sys
  SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
  sys.path.insert(0, SCRIPT_DIR)
  import _proxy_bypass  # noqa
  ```

### `data_engine.py` — 数据引擎
- CLI: `--build` (首次) / `--update` (增量) / `--check-fresh` / `--stats`
- 输出: `data_cache/csi300_daily.parquet`（原子写，(code,date) 唯一）
- 新浪延迟时用腾讯收盘快照兜底，18s 补齐全市场当日 bar。

### `trainer.py` — 模型训练器
- LightGBM (必须) + XGBoost/CatBoost (可选)，Ridge 堆叠。
- 时间衰减加权（half_life=504 天），Bootstrap IC 置信区间，随机网格搜索。
- CLI: `--train` / `--optimize` / `--eval` / `--compare`

### `p0_realtime_screener.py` — 实时选股
- `--train`：从缓存训练（训练/测试按年份切分）；`--train --optimize` 带超参搜索。
- `--top 20`：实时行情 → 因子 → 模型打分排序；股票池 3 级降级。
- `--monitor`：滚动 IC 监控（BREAKDOWN/WEAKENING/DECLINING/HEALTHY）。
- 数据获取多接口备用 (akshare_hist → akshare_daily → sina_spot)。

### `p2_risk_manager.py` — 风控
- 硬止损 -8%，ATR 移动止损 (2×ATR)，账户回撤 15% 熔断，单票 ≤30%。
- **PositionSizer**: Kelly × 市场状态 × 分数，行业集中度 ≤40%。
- 状态文件 `p2_portfolio_state.json`；账本带陈旧写入检测与跨进程锁。
- 价格获取 3 层备用（东财日线 → 东财盘中 → 新浪）。

### `p3_forward_validator.py` — 前向验证
- 12 个扩展窗口，Bootstrap IC 置信区间（p(IC>0)、90%CI），市场状态拆分。
- 输出 `p3_validation_results.json`。

### `p6_decision_journal.py` — LLM 决策日志
- 强制 LLM 输出 BUY/HOLD/SELL + confidence 1-10 + 理由；N 天后回看验证；按信号类型/置信度统计校准度。

### `p7_daily_decision.py` / `p8_fast_llm.py`
- P7：5 阶段交互流程（预检→选股→挑票→因子注入+LLM→开仓风控→三建议），自动调用 TradingAgents 4 分析师，输出低吸区间/止损/止盈。
- P8：flash 快速模式（7-10min → 2-3min）、单分析师模式、多提供商切换。

### backend / frontend — Web 仪表盘
- `backend/`：FastAPI，REST + WebSocket，复用 `quant/services` 服务层。启动：`uvicorn backend.app.main:app`（或见 backend 内入口）。
- `frontend/`：React 19 + Vite + Tailwind。开发：`cd frontend && npm install && npm run dev`；构建：`npm run build`。

## 已知问题 & 对策

| 问题 | 症状 | 对策 |
|------|------|------|
| Windows 代理干扰 | `ProxyError: 127.0.0.1:7890` | `_proxy_bypass.py` 自动处理 |
| 东财接口不稳定 | `RemoteDisconnected` | P2/P5/P0 均 3 层备用接口 + 重试 |
| 盘中实时价不更新 | 显示昨日收盘价 | `stock_zh_a_hist` 含今日 partial bar |
| 基本面 API 偶发超时 | 同花顺接口挂起 | try/except 包裹；主 API 已含 ROE/负债率 |
| 资金流向 API 限速 | 全量拉取约 12s | 筛选模式 `fetch_missing=False` 跳过 |
| P0 无模型时运行 | `sys.exit(1)` 直接退出 | 先 `p0_realtime_screener.py --train` |

## 修改指南

1. **新增路径/目录**：编辑 `quant/core/config.py` 添加常量，所有脚本经此取路径，避免硬编码。
2. **加新因子**：编辑 `common_features.py`，追加到对应 `_FEATURES_*` 末尾 + `FACTOR_META`/`DISPLAY_KEYS` 元数据；不改既有顺序与 `N_V1`/`N_TECH` 常量。
3. **改模型逻辑**：编辑 `trainer.py` 后重训（注意：重训常使验证 IC 变负，先审计再替换生产模型）。
4. **改风控规则**：编辑 `p2_risk_manager.py` 的 `Position.update()` 与 `PortfolioState.update_drawdown()`。
5. **新增网络 API**：在对应 `_try_fetch` / `_fetch_one_price` 等方法追加备用层。

## 常用命令速查

```bash
# 数据维护
python data_engine.py --build       # 首次构建缓存 (仅一次)
python data_engine.py --update      # 增量更新 (每日)
python data_engine.py --check-fresh # 新鲜度校验
python data_engine.py --stats       # 查看统计

# 模型
python p0_realtime_screener.py --train            # 训练
python p0_realtime_screener.py --train --optimize # 训练 + 超参搜索
python trainer.py --compare                       # 查看可用模型

# 选股
python p0_realtime_screener.py --top 20           # 实时筛选
python p4_pipeline.py --top 20 --top-deep 5       # 分级管线

# 因子分析
python p1_factor_anchor.py <CODE> --inject -o p1_ctx_<CODE>.txt

# 风控
python p2_risk_manager.py --status
python p2_risk_manager.py --update
python p2_risk_manager.py --add <CODE> <PRICE> <SHARES> --name <NAME>
python p2_risk_manager.py --sell <CODE> <PRICE> <SHARES>

# 监控
python p5_live_monitor.py --once
python p5_live_monitor.py --interval 60
python p5_live_monitor.py --dashboard

# 信号追踪
python signal_tracker.py --record   # 收盘后记录官方 Top10
python signal_tracker.py --settle   # 结算到期信号
python signal_tracker.py --report   # 胜率报告

# 快速决策
python p7_daily_decision.py
python p8_fast_llm.py --single      # 最快模式

# 验证与审计
python p3_forward_validator.py --quick
python audit_profitability.py
python run_backtest.py

# 测试
pytest tests/ -q
```

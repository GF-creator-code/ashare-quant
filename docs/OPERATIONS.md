# 运维手册（Operations Manual）

> 面向维护者的日常操作指南。本文件不含任何个人持仓信息；
> 个人账本 `p2_portfolio_state.json` 等私有文件请见「私有文件」一节，绝不提交。

## 一、运行环境

- 项目根目录 = 本仓库根。所有路径由 `quant/core/config.py` 基于 `__file__` 位置推导，不依赖工作目录。
- 建议统一使用一个虚拟环境（如 `TradingAgents-main/.venv` 或项目根 `.venv`），不要混用系统 Python。
- 首次使用：`pip install -r requirements.txt`，然后按 README 完成 `.env` 配置、`data_engine.py --build` 与模型训练。

## 二、标准流程（在项目根目录运行）

### 开盘 / 盘中

1. 腾讯实时报价：requests 请求 `qt.gtimg.cn`（GBK 编码），字段 `[1]`=名称 `[3]`=现价 `[4]`=昨收 `[5]`=今开 `[32]`=涨跌% `[33]`=最高 `[34]`=最低
2. `python data_engine.py --update`（盘中=实时快照；仅收盘后为官方收盘价）
3. `python data_engine.py --check-fresh` 校验数据新鲜度
4. `python p0_realtime_screener.py --top 10 --use-cache`（约 40–50 秒）
5. `python scripts/analyze_realtime.py`（持仓在股票池中的排名 + 可买性清单）

### 收盘（15:00 后，正式流程）

```bash
python data_engine.py --update            # 官方收盘价入库
python data_engine.py --check-fresh
python p0_realtime_screener.py --top 10   # 收盘 bar 排名 = 官方结果
python signal_tracker.py --record         # 每日官方 Top10 留痕
python signal_tracker.py --settle         # 结算到期信号（HORIZON=5 天）
python signal_tracker.py --report         # 胜率/超额收益报告
```

## 三、纪律规则（建议严格执行）

- **仅整手**：买入/卖出均须 100 股整数倍；688 科创板最低买入 200 股。
- **绝不虚构成交**：必须拿到真实「成交价 + 成交股数」后才登记到账本；禁止用缓存价、实时行情或空价格推定成交。
- **收盘 bar 排名是官方结果**，盘中排名仅供参考。
- 失败必须如实汇报（含旧缓存、接口断连），不得描述为成功。
- 行业集中度 ≤ 40% projected equity（同行业合计）；单票 ≤ 30% equity。
- 佣金按 max(5, 成交额×0.00025) 保守记账；卖出计印花税；硬止损 -8%。

## 四、私有文件（绝不提交）

- `p2_portfolio_state.json` —— 唯一账本（cash_available / lots / mark_prices / p2_state 止损 / realized_pnl）
- `.bak*` 备份文件
- `logs/`、`tmp/*.log` 运行日志
- `p6_journal/` 决策日志、`data_cache/signal_tracker.json` 信号记录

以上均已在 `.gitignore` 中排除。

## 五、关键脚本

- `p2_risk_manager.py`：`--add CODE PRICE SHARES --name NAME`（含行业集中度检查）、`--check`、`--sell CODE PRICE SHARES`
- `signal_tracker.py`：`--record` 记录每日官方 Top10；`--settle` 结算第 5 日收益；数据在 `data_cache/signal_tracker.json`（键 `entries`，HORIZON=5 天）
- `scripts/analyze_realtime.py`：可买性/持仓排名（用缓存）

## 六、已知坑

- **午间休市 11:30–13:00** 腾讯接口不稳定（`RemoteDisconnected`）→ 等待恢复后重试，如实汇报。
- `p2_risk_manager --check` 的 mark 价可能过期 → 用实时腾讯报价做真实估值；发现过期 mark 时用实时价 set_mark 后再保存。
- `p2_risk_manager --check/--update` 的联网行情（东财/新浪）可能长时间挂起 → 先 `data_engine.py --update` 补齐当日 bar，再 `python p2_risk_manager.py --mark-from-cache` 用缓存收盘价离线标记（与联网路径同一套止损/回撤/保存逻辑）。
- `cmd | tail` 会缓冲 → 输出重定向到文件再读尾部；长命令放后台并监控任务输出。
- 长时训练（如 47 特征面板训练）可能挂起 → 训练服务使用 `fetch_missing=False` 跳过资金流拉取。
- 账本有陈旧写入检测和跨进程锁：出现 `portfolio state changed since it was loaded` 时必须重新加载后再登记，禁止覆盖。
- 已有交易或持仓时禁止用 `--portfolio` 直接重设可用现金。

## 七、账本与券商对账方法

若账本净值与券商总资产出现偏差：

1. 从账本逐日重算盈亏：每日持仓 × 官方收盘价变动 − 当日成交费用；
2. 与券商 app 的「盈亏日历」逐日比对；
3. 差异通常来自：账本外交易（系统启用前的历史持仓）、买卖佣金口径差异；
4. 修正方式：在账本新增一次性标注的校准条目（如 `cash_adjustments`），**不得**伪造成交记录；峰值同步调整，操作前备份账本。

## 八、模型维护注意事项

- 生产模型为沪深300池训练的 47 特征 LightGBM 集成；**重训常导致验证 IC 变负，勿随意重训**。
- 扩大股票池（如中证800）前先做盈利能力审计（`audit_profitability.py`），审计不通过应回退。
- 因子价格背离（排名靠前但持仓亏损）属正常现象：模型排序的是 5 日截面期望收益，不是短期涨跌；止损线是唯一裁决者。

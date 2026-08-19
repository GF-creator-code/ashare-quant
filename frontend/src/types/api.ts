/* ═══════════════════════════════════════════════════════════════
   API 响应类型定义
   ═══════════════════════════════════════════════════════════════ */

// ─── 通用 ───

export interface TaskStatus {
  task_id: string;
  task_type: string;
  status: 'pending' | 'running' | 'done' | 'error';
  progress_pct: number;
  message: string;
  result: unknown;
  error: string | null;
  created_at: string;
  updated_at: string;
}

/** 后台任务提交结果 */
export interface TaskSubmitResult {
  message?: string;
  task_id: string;
}

/** 实时选股任务结果（task.result） */
export interface RealtimeScreeningResult {
  stocks: StockItem[];
  elapsed_s: number;
  source: string;
  n_total: number;
}

/** 分级管线任务结果（task.result） */
export interface PipelineResult {
  ranked_count: number;
  deep_stocks: { code: string; name: string; score: number }[];
  quick_stocks: { code: string; name: string; score: number }[];
  error?: string;
}

/** LLM 多智能体分析任务结果（task.result） */
export interface AgentAnalysisResult {
  code: string;
  name: string;
  trade_date: string;
  signal: string;
  analysis_type: string;
  verdict?: string;
  bull_case?: string;
  bear_case?: string;
  error?: string;
}

// ─── Dashboard ───

export interface DashboardSummary {
  portfolio_total_cash: number;
  portfolio_net_value: number;
  portfolio_positions_count: number;
  portfolio_drawdown_pct: number;
  portfolio_circuit_breaker: boolean;
  model_ic: number | null;
  model_ic_health: string;
  model_last_trained: string;
  regime: string;
  regime_label: string;
  alerts_critical: number;
  alerts_warning: number;
  alerts_ok: number;
  last_update: string;
}

// ─── Screener ───

export interface StockItem {
  rank: number;
  code: string;
  name: string;
  score: number;
  mom_5d: number | null;
  rsi_14: number | null;
  trend_10d: number | null;
  volr_5d: number | null;
}

export interface ScreenerResult {
  stocks: StockItem[];
  elapsed_s: number;
  source: string;
  n_total: number;
}

export interface ICMonitorResult {
  mean_ic: number;
  std_ic: number;
  p_positive: number;
  ci_5: number;
  ci_95: number;
  health_status: string;
  trend: string;
  window: number;
  n: number;
}

// ─── Factors ───

export interface FactorItem {
  key: string;
  name: string;
  value: number;
  interpretation: string;
  percentile: number | null;
}

export interface FactorReport {
  code: string;
  name: string;
  signal_score: number;
  signal_direction: 'bullish' | 'bearish' | 'neutral';
  signal_summary: string;
  price: number;
  change_5d_pct: number;
  rsi_14: number;
  factors: FactorItem[];
  bullish_factors: FactorItem[];
  bearish_factors: FactorItem[];
  neutral_factors: FactorItem[];
}

// ─── Risk / Portfolio ───

export interface PositionItem {
  code: string;
  name: string;
  entry_price: number;
  current_price: number;
  shares: number;
  entry_date: string;
  pnl_pct: number;
  unrealized_pnl: number;
  market_value: number;
  pct_of_portfolio: number;
  hard_stop: number;
  trailing_stop: number;
  peak_price: number;
  atr: number;
  risk_signals: string[];
}

export interface TradeLogItem {
  date: string;
  event: string;
  code: string;
  price: number;
  shares: number;
  cost: number;
  hard_stop: number;
  pnl: number;
  pnl_pct: number;
}

export interface PortfolioStatus {
  total_cash: number;
  total_market_value: number;
  unrealized_pnl: number;
  net_value: number;
  peak_value: number;
  drawdown_pct: number;
  circuit_breaker: boolean;
  circuit_breaker_until: string;
  positions: PositionItem[];
  trade_log: TradeLogItem[];
  sector_exposure: Record<string, number>;
}

export interface SuggestSizeResult {
  code: string;
  entry_price: number;
  suggested_pct: number;
  suggested_value: number;
  suggested_shares: number;
  kelly_fraction: number;
  regime_multiplier: number;
  score_bonus: number;
  win_prob_est: number;
  reasoning: string;
  blocked: boolean;
  block_reason: string;
}

// ─── Validation ───

export interface ValidationWindow {
  window: string;
  train_period: string;
  test_period: string;
  n_train: number;
  n_test: number;
  rank_ic: number;
  top_return: number;
  bot_return: number;
  spread: number;
  top_win_rate: number;
}

export interface ValidationResult {
  windows: ValidationWindow[];
  mean_ic: number;
  ic_std: number;
  mean_spread: number;
  n_windows: number;
  bootstrap_mean: number;
  bootstrap_std: number;
  bootstrap_ci_5: number;
  bootstrap_ci_95: number;
  bootstrap_p_positive: number;
  regime_bull_ic: number | null;
  regime_bear_ic: number | null;
  regime_sideways_ic: number | null;
}

// ─── Decision Journal ───

export interface DecisionItem {
  id: string;
  code: string;
  name: string;
  date: string;
  price_at_analysis: number;
  signal: string;
  confidence: number;
  target_price: number;
  time_horizon_days: number;
  verdict: string;
  bull_case: string;
  bear_case: string;
  key_risks: string[];
  action_taken: string;
  entry_price: number;
  exit_price: number;
  exit_date: string;
  pnl_pct: number;
  was_correct: boolean | null;
  review_date: string;
  review_notes: string;
}

export interface JournalStats {
  total_decisions: number;
  reviewed: number;
  pending: number;
  overall_accuracy: number;
  by_signal: Record<string, number>;
  high_confidence_accuracy: number;
  low_confidence_accuracy: number;
}

// ─── Monitor ───

export interface PriceItem {
  code: string;
  price: number;
  change_pct: number;
  open: number;
  high: number;
  low: number;
  volume: number;
  time: string;
}

export interface AlertItem {
  code: string;
  name: string;
  price: number;
  pnl_pct: number;
  level: 'critical' | 'warning' | 'ok';
  messages: string[];
}

export interface MonitorAlerts {
  alerts: AlertItem[];
  critical: number;
  warning: number;
  ok: number;
  total_mv: number;
  total_pnl: number;
}

// ─── Data ───

export interface CacheStats {
  stock_count: number;
  date_range_start: string;
  date_range_end: string;
  last_build: string;
  last_update: string;
  row_count: number;
  file_size_mb: number;
}

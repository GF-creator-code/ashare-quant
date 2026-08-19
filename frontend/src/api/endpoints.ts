/* ═══════════════════════════════════════════════════════════════
   API 端点函数 — 类型化的 API 调用
   ═══════════════════════════════════════════════════════════════
   - 所有非 2xx 响应由 client.ts 拦截器转为 ApiError（含服务端 detail）
   - 关键响应做形状校验（expectObject / expectArray）
   - 长耗时同步接口使用更大的 per-request timeout；
     更长任务走「提交 task_id + 轮询」模式（见 utils/tasks.ts）
   ═══════════════════════════════════════════════════════════════ */

import { apiClient, expectArray, expectObject } from './client';
import type {
  DashboardSummary,
  ScreenerResult,
  ICMonitorResult,
  FactorReport,
  PortfolioStatus,
  SuggestSizeResult,
  ValidationResult,
  DecisionItem,
  JournalStats,
  MonitorAlerts,
  CacheStats,
  TaskStatus,
  TaskSubmitResult,
} from '../types/api';

// ─── Dashboard ───

export async function fetchDashboardSummary(): Promise<DashboardSummary> {
  const { data } = await apiClient.get('/dashboard/summary');
  return data as DashboardSummary;
}

// ─── Screener ───
// cache 模式同步返回（约 30s，放长 timeout）；realtime 模式提交后台任务返回 task_id

export async function fetchScreenerTop(
  n: number,
  mode: 'cache',
): Promise<ScreenerResult>;
export async function fetchScreenerTop(
  n: number,
  mode: 'realtime',
): Promise<TaskSubmitResult>;
export async function fetchScreenerTop(
  n: number,
  mode: 'cache' | 'realtime',
): Promise<ScreenerResult | TaskSubmitResult> {
  const { data } = await apiClient.get('/screener/top', {
    params: { n, mode },
    timeout: mode === 'cache' ? 120000 : 30000,
  });
  const obj = expectObject(data, '选股结果');
  if (mode === 'realtime') {
    const taskId = obj.task_id;
    if (typeof taskId !== 'string' || !taskId) {
      throw new Error('选股任务提交失败: 缺少 task_id');
    }
    return { message: obj.message as string, task_id: taskId };
  }
  const stocks = expectArray(obj.stocks, '选股列表');
  return {
    stocks: stocks as ScreenerResult['stocks'],
    elapsed_s: (obj.elapsed_s as number) ?? 0,
    source: (obj.source as string) ?? 'cache',
    n_total: (obj.n_total as number) ?? stocks.length,
  };
}

export async function postTrainModel(
  optimize = false,
  trials = 24,
): Promise<TaskSubmitResult> {
  const { data } = await apiClient.post('/screener/train', null, {
    params: { optimize, trials },
  });
  const obj = expectObject(data, '训练任务');
  return { task_id: obj.task_id as string, message: obj.message as string };
}

export async function fetchICMonitor(window = 60): Promise<ICMonitorResult> {
  const { data } = await apiClient.get('/screener/ic-monitor', {
    params: { window },
    timeout: 60000,
  });
  return data as ICMonitorResult;
}

// ─── Factors ───

export async function fetchFactorReport(
  code: string,
  options: { signal?: AbortSignal } = {},
): Promise<FactorReport> {
  const { data } = await apiClient.get(`/factors/${code}`, {
    signal: options.signal,
    timeout: 120000,
  });
  const obj = expectObject(data, '因子报告');
  expectArray(obj.factors, '因子列表');
  return data as FactorReport;
}

export async function fetchFactorInject(
  code: string,
  options: { signal?: AbortSignal } = {},
): Promise<{ code: string; context: string }> {
  const { data } = await apiClient.get(`/factors/${code}/inject`, {
    signal: options.signal,
    timeout: 120000,
  });
  const obj = expectObject(data, '注入上下文');
  if (typeof obj.context !== 'string') throw new Error('注入上下文格式异常');
  return { code, context: obj.context };
}

// ─── Risk / Portfolio ───

export async function fetchPortfolioStatus(): Promise<PortfolioStatus> {
  const { data } = await apiClient.get('/risk/status', { timeout: 60000 });
  const obj = expectObject(data, '持仓状态');
  expectArray(obj.positions, '持仓列表');
  return data as PortfolioStatus;
}

export async function postAddPosition(body: {
  code: string;
  name?: string;
  entry_price: number;
  shares: number;
}): Promise<{ success: boolean; message: string }> {
  const { data } = await apiClient.post('/risk/position', body, { timeout: 30000 });
  const obj = expectObject(data, '新增持仓结果');
  return {
    success: Boolean(obj.success),
    message: (obj.message as string) ?? '',
  };
}

export async function deletePosition(
  code: string,
  price: number,
  shares: number,
): Promise<{ success: boolean; message?: string; error?: string }> {
  const { data } = await apiClient.delete(`/risk/position/${code}`, {
    params: { price, shares },
    timeout: 30000,
  });
  const obj = expectObject(data, '平仓结果');
  return {
    success: Boolean(obj.success),
    message: obj.message as string,
    error: obj.error as string,
  };
}

/** 部分卖出 — PATCH /risk/position/{code} */
export async function patchPosition(
  code: string,
  price: number,
  shares: number,
): Promise<{ success: boolean; message?: string; error?: string }> {
  const { data } = await apiClient.patch(
    `/risk/position/${code}`,
    { price, shares },
    { timeout: 30000 },
  );
  const obj = expectObject(data, '部分卖出结果');
  return {
    success: Boolean(obj.success),
    message: obj.message as string,
    error: obj.error as string,
  };
}

export async function postUpdatePrices(): Promise<{
  alerts: { code: string; level: string; message: string }[];
  net_value: number;
  error?: string;
}> {
  const { data } = await apiClient.post('/risk/update', null, { timeout: 60000 });
  const obj = expectObject(data, '行情更新结果');
  return {
    alerts: (obj.alerts as { code: string; level: string; message: string }[]) ?? [],
    net_value: (obj.net_value as number) ?? 0,
    error: obj.error as string,
  };
}

export async function fetchSuggestSize(
  code: string,
  scorePct = 50,
  price = 0,
): Promise<SuggestSizeResult> {
  const { data } = await apiClient.get('/risk/suggest-size', {
    params: { code, score_pct: scorePct, price },
    timeout: 60000,
  });
  return data as SuggestSizeResult;
}

// ─── Validation ───

export async function fetchValidationResults(): Promise<ValidationResult> {
  const { data } = await apiClient.get('/validation/results', { timeout: 30000 });
  const obj = expectObject(data, '回测结果');
  expectArray(obj.windows, '回测窗口');
  return data as ValidationResult;
}

// ─── Monitor ───

export async function fetchPrices(
  codes: string,
): Promise<{ prices: Record<string, unknown> }> {
  const { data } = await apiClient.get('/monitor/prices', {
    params: { codes },
    timeout: 30000,
  });
  return data as { prices: Record<string, unknown> };
}

export async function fetchMonitorAlerts(): Promise<MonitorAlerts> {
  const { data } = await apiClient.get('/monitor/alerts', { timeout: 30000 });
  const obj = expectObject(data, '告警数据');
  expectArray(obj.alerts, '告警列表');
  return data as MonitorAlerts;
}

// ─── Journal ───

export async function fetchDecisions(params: {
  code?: string;
  signal?: string;
  limit?: number;
  offset?: number;
}): Promise<{ decisions: DecisionItem[]; total: number; reviewed: number; pending: number }> {
  const { data } = await apiClient.get('/journal/decisions', { params });
  const obj = expectObject(data, '决策记录');
  expectArray(obj.decisions, '决策列表');
  return data as { decisions: DecisionItem[]; total: number; reviewed: number; pending: number };
}

export async function fetchJournalStats(): Promise<JournalStats> {
  const { data } = await apiClient.get('/journal/stats');
  return data as JournalStats;
}

export async function fetchInjectPrompt(code: string): Promise<{ code: string; prompt: string }> {
  const { data } = await apiClient.get(`/journal/inject/${code}`);
  return data as { code: string; prompt: string };
}

// ─── Data ───

export async function fetchCacheStats(): Promise<CacheStats> {
  const { data } = await apiClient.get('/data/cache/stats', { timeout: 30000 });
  return data as CacheStats;
}

export async function postDataUpdate(): Promise<TaskSubmitResult> {
  const { data } = await apiClient.post('/data/update', null, { timeout: 30000 });
  const obj = expectObject(data, '数据更新任务');
  return { task_id: obj.task_id as string, message: obj.message as string };
}

// ─── Pipeline ───

export async function postPipelineRun(
  top = 20,
  topDeep = 5,
  noCache = false,
): Promise<TaskSubmitResult> {
  const { data } = await apiClient.post(
    '/pipeline/run',
    null,
    {
      params: { top, top_deep: topDeep, no_cache: noCache },
      timeout: 30000,
    },
  );
  const obj = expectObject(data, '管线任务');
  return { task_id: obj.task_id as string, message: obj.message as string };
}

// ─── Agents (LLM 多智能体) ───

export async function postAgentAnalyze(
  code: string,
  name = '',
): Promise<TaskSubmitResult> {
  const { data } = await apiClient.post(
    '/agents/analyze',
    { code, name, analysis_type: 'full' },
    { timeout: 30000 },
  );
  const obj = expectObject(data, '分析任务');
  if (typeof obj.task_id !== 'string') {
    throw new Error((obj.error as string) || '分析任务提交失败');
  }
  return { task_id: obj.task_id, message: obj.message as string };
}

// ─── Daily Decision ───

export async function postDailyStart(): Promise<TaskSubmitResult> {
  const { data } = await apiClient.post('/daily/start', null, { timeout: 30000 });
  const obj = expectObject(data, '日度决策任务');
  return { task_id: obj.task_id as string, message: obj.message as string };
}

export async function fetchDailyStage(
  stage: number,
): Promise<{ stage: number; title: string; data: Record<string, unknown>; available_actions: string[] }> {
  const { data } = await apiClient.get(`/daily/stage/${stage}`, { timeout: 30000 });
  expectObject(data, '阶段数据');
  return data as {
    stage: number;
    title: string;
    data: Record<string, unknown>;
    available_actions: string[];
  };
}

// ─── Tasks ───

export async function fetchTask(taskId: string): Promise<TaskStatus> {
  const { data } = await apiClient.get(`/tasks/${taskId}`, { timeout: 30000 });
  const obj = expectObject(data, '任务状态');
  const status = obj.status;
  if (typeof status !== 'string' || !['pending', 'running', 'done', 'error'].includes(status)) {
    throw new Error('任务状态格式异常');
  }
  return data as TaskStatus;
}

export async function fetchAllTasks(): Promise<{ tasks: TaskStatus[] }> {
  const { data } = await apiClient.get('/tasks');
  return data as { tasks: TaskStatus[] };
}

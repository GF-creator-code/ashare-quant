/* ═══════════════════════════════════════════════════════════════
   后台任务轮询 — 提交任务后轮询 GET /tasks/{task_id} 至终态
   ═══════════════════════════════════════════════════════════════ */

import { fetchTask } from '../api/endpoints';
import type { TaskStatus } from '../types/api';

export interface PollTaskOptions {
  /** 轮询间隔（毫秒），默认 3000 */
  intervalMs?: number;
  /** 超时（毫秒），默认 30 分钟 */
  timeoutMs?: number;
  /** 每次轮询的进度回调（可驱动 UI 进度展示） */
  onUpdate?: (task: TaskStatus) => void;
  /** 取消信号（组件卸载时停止轮询） */
  signal?: AbortSignal;
}

export const TASK_INTERVAL = 3000;

/** 轮询任务直至 done/error，返回终态任务；error 时抛出异常 */
export async function pollTask(
  taskId: string,
  options: PollTaskOptions = {},
): Promise<TaskStatus> {
  const { intervalMs = TASK_INTERVAL, timeoutMs = 30 * 60 * 1000, onUpdate, signal } = options;
  const deadline = Date.now() + timeoutMs;

  for (;;) {
    if (signal?.aborted) {
      throw new Error('任务已取消');
    }
    const task = await fetchTask(taskId);
    onUpdate?.(task);

    if (task.status === 'done') return task;
    if (task.status === 'error') {
      throw new Error(task.error || `任务执行失败 (${task.task_type})`);
    }
    if (Date.now() > deadline) {
      throw new Error(`任务超时 (${taskId})`);
    }
    await new Promise((resolve) => {
      const t = setTimeout(resolve, intervalMs);
      signal?.addEventListener('abort', () => {
        clearTimeout(t);
        resolve(undefined);
      }, { once: true });
    });
  }
}

/** 任务类型 → 合理的轮询间隔/超时 */
export function taskPollConfig(taskType: string): { intervalMs: number; timeoutMs: number } {
  switch (taskType) {
    case 'screening':
      // 实时选股约 22 分钟
      return { intervalMs: 5000, timeoutMs: 45 * 60 * 1000 };
    case 'llm_analysis':
      // LLM 多智能体分析可能较久
      return { intervalMs: 5000, timeoutMs: 60 * 60 * 1000 };
    case 'data_update':
      return { intervalMs: 3000, timeoutMs: 15 * 60 * 1000 };
    case 'data_build':
      return { intervalMs: 5000, timeoutMs: 60 * 60 * 1000 };
    case 'validation':
      return { intervalMs: 5000, timeoutMs: 45 * 60 * 1000 };
    case 'training':
      return { intervalMs: 5000, timeoutMs: 60 * 60 * 1000 };
    default:
      return { intervalMs: 3000, timeoutMs: 30 * 60 * 1000 };
  }
}

/** 从任务结果中安全取出 stocks 数组（Screener 实时结果） */
export function extractResultArray<T>(task: TaskStatus, key: string): T[] {
  const result = task.result;
  if (result !== null && typeof result === 'object') {
    const value = (result as Record<string, unknown>)[key];
    if (Array.isArray(value)) return value as T[];
  }
  return [];
}

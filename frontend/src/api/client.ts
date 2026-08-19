/* ═══════════════════════════════════════════════════════════════
   Axios 实例 — 统一的 API 客户端
   ═══════════════════════════════════════════════════════════════ */

import axios, { AxiosError } from 'axios';

/** 统一的 API 错误 — 携带 HTTP 状态码与服务端错误信息 */
export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

/** 判断错误是否为请求中止（AbortController / 组件卸载） */
export function isAbortError(error: unknown): boolean {
  if (axios.isCancel(error)) return true;
  if (error instanceof Error && error.name === 'CanceledError') return true;
  return false;
}

function getServerMessage(data: unknown): string {
  if (data === null || typeof data !== 'object') return '';
  const obj = data as Record<string, unknown>;
  for (const key of ['detail', 'message', 'error']) {
    const v = obj[key];
    if (typeof v === 'string' && v.trim()) return v.trim();
  }
  return '';
}

export const apiClient = axios.create({
  baseURL: '/api/v1',
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
});

// 响应拦截器 — 统一错误处理（非 2xx → ApiError，暴露服务端 detail）
apiClient.interceptors.response.use(
  (response) => response,
  (error: unknown) => {
    if (isAbortError(error)) {
      return Promise.reject(error);
    }
    const err = error as AxiosError<unknown>;
    const status = err.response?.status;
    const serverMessage = getServerMessage(err.response?.data);
    const fallback = status != null ? `请求失败 (HTTP ${status})` : '';
    const message = serverMessage || fallback || err.message || '网络请求失败';
    console.error(`[API Error] ${status ?? ''} ${message}`);
    return Promise.reject(new ApiError(message, status));
  },
);

// ─── 响应形状校验 — 防止后端返回畸形数据导致渲染崩溃 ───

export function expectObject(data: unknown, what: string): Record<string, unknown> {
  if (data === null || typeof data !== 'object' || Array.isArray(data)) {
    throw new ApiError(`${what}格式异常`);
  }
  return data as Record<string, unknown>;
}

export function expectArray(data: unknown, what: string): unknown[] {
  if (!Array.isArray(data)) {
    throw new ApiError(`${what}格式异常`);
  }
  return data;
}

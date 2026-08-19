import { useEffect, useRef, useState } from 'react';
import { GitBranch, Loader2, ArrowRight, CheckCircle2, XCircle } from 'lucide-react';
import { postPipelineRun } from '../api/endpoints';
import { pollTask } from '../utils/tasks';
import type { TaskStatus, PipelineResult } from '../types/api';

export function Pipeline() {
  const [running, setRunning] = useState(false);
  const [task, setTask] = useState<TaskStatus | null>(null);
  const [result, setResult] = useState<PipelineResult | null>(null);
  const [error, setError] = useState('');
  const cancelledRef = useRef(false);

  useEffect(() => {
    return () => {
      cancelledRef.current = true;
    };
  }, []);

  const runPipeline = async () => {
    setRunning(true);
    setError('');
    setResult(null);
    setTask(null);
    try {
      const { task_id } = await postPipelineRun(20, 5, false);
      const done = await pollTask(task_id, {
        intervalMs: 5000,
        timeoutMs: 45 * 60 * 1000,
        onUpdate: (t) => {
          if (cancelledRef.current) throw new Error('已取消');
          setTask(t);
        },
      });
      if (cancelledRef.current) return;
      const r = done.result as PipelineResult | null;
      if (r && typeof r === 'object' && r.error) {
        setError(`管线执行失败: ${r.error}`);
      } else {
        setResult(r ?? { ranked_count: 0, deep_stocks: [], quick_stocks: [] });
      }
    } catch (e: unknown) {
      if (cancelledRef.current) return;
      setError(e instanceof Error ? e.message : '管线运行失败');
    } finally {
      if (!cancelledRef.current) setRunning(false);
    }
  };

  return (
    <div className="space-y-5 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">分级管线</h1>
          <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
            P0选股 → 深度分析 → 成本估算 — 一键批量处理
          </p>
        </div>
        <button
          onClick={runPipeline}
          disabled={running}
          className="btn btn-primary"
        >
          {running ? <Loader2 size={14} className="animate-spin" /> : <GitBranch size={14} />}
          {running ? '运行中...' : '运行管线'}
        </button>
      </div>

      {/* 后台任务进度 */}
      {task && task.status !== 'done' && (
        <div className="card p-4 flex items-center gap-3 animate-slide-up">
          <Loader2 size={18} className="animate-spin flex-shrink-0" style={{ color: 'var(--color-accent)' }} />
          <div className="flex-1 min-w-0">
            <div className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
              管线任务运行中 ({task.status})
            </div>
            <div className="text-xs mt-0.5 font-mono" style={{ color: 'var(--color-text-muted)' }}>
              {task.task_id} · {task.message || '处理中...'} · 进度 {task.progress_pct.toFixed(0)}%
            </div>
          </div>
          <div className="progress-bar w-40 flex-shrink-0">
            <div className="progress-bar-fill" style={{ width: `${Math.max(5, task.progress_pct)}%` }} />
          </div>
        </div>
      )}

      {error && (
        <div className="card p-4 text-center" style={{ background: 'rgba(239,68,68,0.06)', borderColor: 'rgba(239,68,68,0.3)' }}>
          <span style={{ color: 'var(--color-bear)', fontSize: '13px' }}>{error}</span>
        </div>
      )}

      {/* 任务结果 */}
      {result && (
        <div className="space-y-4 animate-slide-up">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="card p-5 flex items-center gap-3">
              <CheckCircle2 size={22} style={{ color: 'var(--color-bull)' }} />
              <div>
                <div className="text-2xl font-bold font-mono">{result.ranked_count}</div>
                <div className="text-xs" style={{ color: 'var(--color-text-muted)' }}>排名股票数</div>
              </div>
            </div>
            <div className="card p-5 flex items-center gap-3">
              <CheckCircle2 size={22} style={{ color: 'var(--color-accent)' }} />
              <div>
                <div className="text-2xl font-bold font-mono">{result.deep_stocks.length}</div>
                <div className="text-xs" style={{ color: 'var(--color-text-muted)' }}>深度分析标的</div>
              </div>
            </div>
            <div className="card p-5 flex items-center gap-3">
              <CheckCircle2 size={22} style={{ color: 'var(--color-warning)' }} />
              <div>
                <div className="text-2xl font-bold font-mono">{result.quick_stocks.length}</div>
                <div className="text-xs" style={{ color: 'var(--color-text-muted)' }}>快速筛选标的</div>
              </div>
            </div>
          </div>

          {result.deep_stocks.length > 0 && (
            <div className="card overflow-hidden">
              <div className="px-4 py-3 font-semibold text-sm" style={{ borderBottom: '1px solid var(--color-border)' }}>
                深度分析 Top {result.deep_stocks.length}
              </div>
              <div className="overflow-x-auto">
                <table className="table-quant">
                  <thead>
                    <tr>
                      {['代码', '名称', '评分'].map((h) => <th key={h}>{h}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {result.deep_stocks.map((s, i) => (
                      <tr key={`${s.code}-${i}`}>
                        <td className="cell-mono font-medium">{s.code || '-'}</td>
                        <td>{s.name || s.code || '-'}</td>
                        <td className="cell-mono">{s.score != null ? s.score.toFixed(4) : '-'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {!running && !result && !error && (
        <div className="card p-10">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {[
              { step: 1, title: 'P0 因子选股', desc: '42因子模型对沪深300成分股打分排序，输出 Top 20', icon: '🔍' },
              { step: 2, title: '深度因子分析', desc: '对 Top 5 候选标的逐一进行完整因子锚定分析', icon: '📊' },
              { step: 3, title: '成本与执行', desc: '计算冲击成本、滑点估算，输出最优执行方案', icon: '⚡' },
            ].map((s, i) => (
              <div key={s.step} className="text-center">
                <div
                  className="w-14 h-14 rounded-2xl flex items-center justify-center mx-auto mb-3 text-2xl"
                  style={{ background: 'var(--color-surface-hover)' }}
                >
                  {s.icon}
                </div>
                <div className="text-xs font-semibold mb-1" style={{ color: 'var(--color-accent)' }}>
                  阶段 {s.step}
                </div>
                <h3 className="font-semibold text-sm mb-1.5">{s.title}</h3>
                <p className="text-xs" style={{ color: 'var(--color-text-muted)', lineHeight: 1.5 }}>{s.desc}</p>
                {i < 2 && (
                  <div className="flex justify-center mt-3">
                    <ArrowRight size={16} style={{ color: 'var(--color-text-muted)' }} />
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="text-center mt-8">
            <p className="text-sm" style={{ color: 'var(--color-text-secondary)' }}>
              点击上方按钮启动分级筛选流水线
            </p>
            <p className="text-xs mt-1" style={{ color: 'var(--color-text-muted)' }}>
              预计耗时 2-5 分钟 · 使用缓存加速
            </p>
          </div>
        </div>
      )}

      {result && result.deep_stocks.length === 0 && (
        <div className="card p-8 text-center">
          <XCircle size={24} style={{ color: 'var(--color-text-muted)' }} className="mx-auto mb-2" />
          <p style={{ color: 'var(--color-text-muted)' }}>管线完成，但未返回深度分析标的</p>
        </div>
      )}
    </div>
  );
}

import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { Calendar, Loader2, Check, Search, BarChart3, Shield, Zap, ArrowRight, AlertTriangle } from 'lucide-react';
import { postDailyStart, fetchDailyStage } from '../api/endpoints';
import { pollTask } from '../utils/tasks';
import type { TaskStatus } from '../types/api';

const STAGES = [
  { num: 0, title: '预检', desc: '模型健康 + IC监控', icon: Search },
  { num: 1, title: '选股', desc: 'P0量化选股 Top5', icon: BarChart3 },
  { num: 2, title: '挑票', desc: '人工选择目标', icon: Calendar },
  { num: 3, title: '分析', desc: '因子注入 + LLM', icon: Zap },
  { num: 4, title: '执行', desc: '开仓 + 风控更新', icon: Shield },
];

export function DailyDecision() {
  const [currentStage, setCurrentStage] = useState(0);
  const [running, setRunning] = useState(false);
  const [task, setTask] = useState<TaskStatus | null>(null);
  const [resultMessage, setResultMessage] = useState('');
  const [error, setError] = useState('');
  // 阶段数据（含其对应阶段号，避免展示过期数据）
  const [stageData, setStageData] = useState<{ stage: number; data: Record<string, unknown> } | null>(null);
  const cancelledRef = useRef(false);

  useEffect(() => {
    return () => {
      cancelledRef.current = true;
    };
  }, []);

  // 加载当前阶段详情（真实 API: /daily/stage/{stage}）
  useEffect(() => {
    let cancelled = false;
    fetchDailyStage(currentStage)
      .then((res) => {
        if (cancelled) return;
        setStageData({ stage: currentStage, data: res.data });
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [currentStage]);

  const startDaily = async () => {
    setRunning(true);
    setError('');
    setResultMessage('');
    setTask(null);
    try {
      const { task_id } = await postDailyStart();
      const done = await pollTask(task_id, {
        intervalMs: 3000,
        timeoutMs: 30 * 60 * 1000,
        onUpdate: (t) => {
          if (cancelledRef.current) throw new Error('已取消');
          setTask(t);
        },
      });
      if (cancelledRef.current) return;
      const r = done.result as { message?: string; status?: string } | null;
      if (r && typeof r === 'object') {
        if (r.status === 'error' || (r.message ?? '').includes('失败')) {
          setError(r.message || '日度决策流程启动失败');
        } else {
          setResultMessage(r.message || '日度决策流程已完成');
        }
      } else {
        setResultMessage('日度决策流程已完成');
      }
    } catch (e: unknown) {
      if (cancelledRef.current) return;
      setError(e instanceof Error ? e.message : '启动失败');
    } finally {
      if (!cancelledRef.current) setRunning(false);
    }
  };

  return (
    <div className="space-y-5 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold">日度决策</h1>
        <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
          五步流程 — 从选股到执行，量化投资决策全链路
        </p>
      </div>

      {/* Progress Stepper */}
      <div className="card p-6">
        <div className="flex items-start justify-between gap-2">
          {STAGES.map((s, i) => (
            <div key={s.num} className="flex items-center flex-1 min-w-0">
              <button
                type="button"
                onClick={() => setCurrentStage(i)}
                disabled={running}
                className="flex flex-col items-center flex-1 text-left"
                title={`查看阶段详情: ${s.title}`}
              >
                <div
                  className="w-10 h-10 rounded-full flex items-center justify-center text-sm font-bold transition-all duration-300 flex-shrink-0"
                  style={{
                    background:
                      i < currentStage
                        ? 'var(--gradient-bull)'
                        : i === currentStage
                          ? 'var(--gradient-accent)'
                          : 'var(--color-border)',
                    color: i <= currentStage ? '#fff' : 'var(--color-text-muted)',
                    boxShadow:
                      i === currentStage ? 'var(--shadow-glow-accent)' : 'none',
                  }}
                >
                  {i < currentStage ? (
                    <Check size={18} />
                  ) : i === currentStage && running ? (
                    <Loader2 size={16} className="animate-spin" />
                  ) : (
                    s.num + 1
                  )}
                </div>
                <div className="flex items-center gap-1 mt-2">
                  <s.icon size={12} style={{ color: i <= currentStage ? 'var(--color-accent)' : 'var(--color-text-muted)' }} />
                  <span className="text-xs font-medium" style={{ color: i <= currentStage ? 'var(--color-text)' : 'var(--color-text-muted)' }}>
                    {s.title}
                  </span>
                </div>
                <span className="text-xs mt-0.5 text-center leading-tight" style={{ color: 'var(--color-text-muted)' }}>
                  {s.desc}
                </span>
              </button>
              {i < STAGES.length - 1 && (
                <ArrowRight
                  size={14}
                  className="flex-shrink-0 mx-1 mt-4"
                  style={{ color: i < currentStage ? 'var(--color-bull)' : 'var(--color-text-muted)' }}
                />
              )}
            </div>
          ))}
        </div>

        {/* 当前阶段数据（真实 API） */}
        <div className="mt-4 rounded-lg p-4 text-xs font-mono" style={{ background: 'var(--color-bg)', color: 'var(--color-text-secondary)', border: '1px solid var(--color-border)' }}>
          {stageData && stageData.stage === currentStage ? (
            <pre className="whitespace-pre-wrap leading-relaxed">{JSON.stringify(stageData.data, null, 2)}</pre>
          ) : (
            <span>正在加载阶段数据...</span>
          )}
        </div>
      </div>

      {/* 后台任务进度 */}
      {task && task.status !== 'done' && (
        <div className="card p-4 flex items-center gap-3 animate-slide-up">
          <Loader2 size={18} className="animate-spin flex-shrink-0" style={{ color: 'var(--color-accent)' }} />
          <div className="flex-1 min-w-0">
            <div className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
              日度决策任务运行中 ({task.status})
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
        <div className="card p-4 flex items-center gap-3" style={{ background: 'rgba(239,68,68,0.06)', borderColor: 'rgba(239,68,68,0.3)' }}>
          <AlertTriangle size={18} style={{ color: 'var(--color-bear)' }} />
          <span style={{ color: 'var(--color-bear)', fontSize: '13px' }}>{error}</span>
        </div>
      )}

      {resultMessage && (
        <div className="card p-4" style={{ background: 'rgba(34,197,94,0.06)', borderColor: 'rgba(34,197,94,0.3)' }}>
          <span style={{ color: 'var(--color-bull)', fontSize: '13px' }}>{resultMessage}</span>
        </div>
      )}

      {/* CTA */}
      <div className="card p-10 text-center">
        <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
          style={{ background: 'var(--color-surface-hover)' }}>
          <Calendar size={28} style={{ color: 'var(--color-text-muted)' }} />
        </div>
        <h3 className="font-semibold text-base mb-1" style={{ color: 'var(--color-text)' }}>
          准备开始今日决策
        </h3>
        <p className="text-sm mb-6 leading-relaxed" style={{ color: 'var(--color-text-muted)' }}>
          通过 API 启动日度决策流程，任务状态实时轮询；完整交互式流程亦可由终端运行{' '}
          <code className="px-2 py-0.5 rounded text-xs font-mono"
            style={{ background: 'var(--color-surface-hover)', color: 'var(--color-accent)' }}>
            python p7_daily_decision.py
          </code>
        </p>
        <div className="flex justify-center gap-3">
          <button className="btn btn-primary" onClick={startDaily} disabled={running}>
            {running ? <Loader2 size={14} className="animate-spin" /> : <Zap size={14} />}
            {running ? '启动中...' : '启动决策流程'}
          </button>
          <Link to="/journal" className="btn btn-secondary">
            查看历史记录
          </Link>
        </div>
      </div>
    </div>
  );
}

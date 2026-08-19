import { useEffect, useRef, useState } from 'react';
import { Bot, Loader2, TrendingUp, Target, Shield, Zap, ArrowRight, Users, MessageSquare, AlertTriangle } from 'lucide-react';
import { postAgentAnalyze } from '../api/endpoints';
import { pollTask } from '../utils/tasks';
import type { TaskStatus, AgentAnalysisResult } from '../types/api';

export function Agents() {
  const [code, setCode] = useState('');
  const [running, setRunning] = useState(false);
  const [task, setTask] = useState<TaskStatus | null>(null);
  const [result, setResult] = useState<AgentAnalysisResult | null>(null);
  const [error, setError] = useState('');
  const cancelledRef = useRef(false);

  useEffect(() => {
    return () => {
      cancelledRef.current = true;
    };
  }, []);

  const handleAnalyze = async () => {
    const c = code.trim();
    if (!c) return;
    setRunning(true);
    setError('');
    setResult(null);
    setTask(null);
    try {
      const { task_id } = await postAgentAnalyze(c);
      const done = await pollTask(task_id, {
        intervalMs: 5000,
        timeoutMs: 60 * 60 * 1000,
        onUpdate: (t) => {
          if (cancelledRef.current) throw new Error('已取消');
          setTask(t);
        },
      });
      if (cancelledRef.current) return;
      const r = done.result as AgentAnalysisResult | null;
      if (r && typeof r === 'object' && r.error) {
        setError(`分析失败: ${r.error}`);
        setResult(null);
      } else {
        setResult(r ?? null);
      }
    } catch (e: unknown) {
      if (cancelledRef.current) return;
      setError(e instanceof Error ? e.message : '分析任务启动失败');
    } finally {
      if (!cancelledRef.current) setRunning(false);
    }
  };

  const signalBadge = (signal: string | undefined) => {
    if (!signal) return null;
    if (signal === 'BUY') {
      return <span className="badge badge-bull">买入信号</span>;
    }
    if (signal === 'SELL') {
      return <span className="badge badge-bear">卖出信号</span>;
    }
    if (signal === 'HOLD' || signal === 'NEUTRAL') {
      return <span className="badge badge-warn">持有</span>;
    }
    return <span className="badge">{signal}</span>;
  };

  return (
    <div className="space-y-5 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold">LLM 多智能体分析</h1>
        <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
          DeepSeek V4-Pro · 4分析师 → 牛熊辩论 → 交易提案 → 风控博弈 → 最终决策
        </p>
      </div>

      {/* Input */}
      <div className="card p-5">
        <div className="flex items-center gap-3 mb-4">
          <div className="w-10 h-10 rounded-lg flex items-center justify-center"
            style={{ background: 'var(--gradient-accent)' }}>
            <Bot size={20} style={{ color: '#fff' }} />
          </div>
          <div>
            <h3 className="font-semibold" style={{ color: 'var(--color-text)' }}>TradingAgents 深度分析</h3>
            <p className="text-xs" style={{ color: 'var(--color-text-muted)' }}>
              多智能体协作分析框架 · 中英文输出
            </p>
          </div>
        </div>
        <div className="flex gap-2">
          <input
            type="text" placeholder="输入股票代码，如 600519" value={code}
            onChange={(e) => setCode(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleAnalyze()}
            className="input flex-1 py-2.5" />
          <button onClick={handleAnalyze} disabled={running || !code.trim()}
            className="btn btn-primary">
            {running ? <Loader2 size={16} className="animate-spin" /> : <Zap size={16} />}
            {running ? '分析中...' : '开始分析'}
          </button>
        </div>
      </div>

      {/* 后台任务进度 */}
      {task && task.status !== 'done' && (
        <div className="card p-4 flex items-center gap-3 animate-slide-up">
          <Loader2 size={18} className="animate-spin flex-shrink-0" style={{ color: 'var(--color-accent)' }} />
          <div className="flex-1 min-w-0">
            <div className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
              LLM 多智能体分析运行中 ({task.status})
            </div>
            <div className="text-xs mt-0.5 font-mono" style={{ color: 'var(--color-text-muted)' }}>
              {task.task_id} · {task.message || '分析师协作中...'} · 进度 {task.progress_pct.toFixed(0)}%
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

      {/* 分析结果 */}
      {result && (
        <div className="space-y-4 animate-slide-up">
          <div className="card-glass-accent p-5" style={{ borderLeft: '4px solid var(--color-accent)' }}>
            <div className="flex items-center gap-3 mb-3">
              <span className="font-mono font-bold text-lg">{result.code || code}</span>
              <span className="text-sm" style={{ color: 'var(--color-text-muted)' }}>{result.name}</span>
              {signalBadge(result.signal)}
              {result.trade_date && (
                <span className="text-xs font-mono" style={{ color: 'var(--color-text-muted)' }}>{result.trade_date}</span>
              )}
            </div>
            {result.verdict && (
              <p className="text-sm leading-relaxed" style={{ color: 'var(--color-text-secondary)' }}>{result.verdict}</p>
            )}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
              {result.bull_case && (
                <div className="rounded-lg p-3" style={{ background: 'rgba(34,197,94,0.06)', border: '1px solid rgba(34,197,94,0.2)' }}>
                  <div className="text-xs font-semibold mb-1" style={{ color: 'var(--color-bull)' }}>多方观点</div>
                  <p className="text-xs leading-relaxed" style={{ color: 'var(--color-text-secondary)' }}>{result.bull_case}</p>
                </div>
              )}
              {result.bear_case && (
                <div className="rounded-lg p-3" style={{ background: 'rgba(239,68,68,0.06)', border: '1px solid rgba(239,68,68,0.2)' }}>
                  <div className="text-xs font-semibold mb-1" style={{ color: 'var(--color-bear)' }}>空方观点</div>
                  <p className="text-xs leading-relaxed" style={{ color: 'var(--color-text-secondary)' }}>{result.bear_case}</p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Agent Flow */}
      <div className="card p-6">
        <h3 className="font-semibold text-sm mb-5" style={{ color: 'var(--color-text)' }}>分析流程</h3>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {[
            { step: 1, label: '分析师团队', desc: '市场/情绪/新闻/基本面', icon: Users },
            { step: 2, label: '牛熊辩论', desc: '多方 vs 空方研究', icon: MessageSquare },
            { step: 3, label: '交易提案', desc: '买卖点位 + 仓位', icon: TrendingUp },
            { step: 4, label: '风控博弈', desc: '激进vs保守vs中立', icon: Shield },
            { step: 5, label: '最终决策', desc: '基金经理综合评分', icon: Target },
          ].map((s) => (
            <div key={s.step} className="text-center relative">
              <div className="w-10 h-10 rounded-xl mx-auto flex items-center justify-center text-sm font-bold text-white mb-2"
                style={{ background: 'var(--gradient-accent)' }}>
                <s.icon size={18} />
              </div>
              <div className="w-5 h-5 rounded-full mx-auto mb-1 flex items-center justify-center text-xs font-bold"
                style={{ background: 'var(--color-surface-hover)', color: 'var(--color-accent)' }}>
                {s.step}
              </div>
              <div className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>{s.label}</div>
              <div className="text-xs mt-0.5 leading-tight" style={{ color: 'var(--color-text-muted)' }}>{s.desc}</div>
              {s.step < 5 && (
                <div className="hidden md:block absolute top-5 -right-1.5">
                  <ArrowRight size={14} style={{ color: 'var(--color-text-muted)' }} />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Empty result */}
      {!running && !result && !error && (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <Bot size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-secondary)' }}>输入股票代码，启动多智能体深度分析</p>
          <p className="text-xs mt-1.5" style={{ color: 'var(--color-text-muted)' }}>
            使用 DeepSeek V4-Pro 驱动 · Token 消耗约 50k-150k · 后台任务预计数分钟
          </p>
        </div>
      )}
    </div>
  );
}

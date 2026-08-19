import { useEffect, useState } from 'react';
import { BookOpen, TrendingUp, TrendingDown, Minus, Check, X, Target } from 'lucide-react';
import { fetchDecisions, fetchJournalStats } from '../api/endpoints';
import { formatPct } from '../utils/format';
import type { DecisionItem, JournalStats } from '../types/api';
import { Loading } from '../components/Loading';

export function DecisionJournal() {
  const [decisions, setDecisions] = useState<DecisionItem[]>([]);
  const [stats, setStats] = useState<JournalStats | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetchDecisions({ limit: 50 }),
      fetchJournalStats(),
    ]).then(([d, s]) => {
      if (cancelled) return;
      setDecisions(d.decisions);
      setStats(s);
    }).catch(() => {}).finally(() => {
      if (!cancelled) setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const signalBadge = (s: string) => {
    if (s === 'BUY') return (
      <span className="badge badge-bull flex items-center gap-1">
        <TrendingUp size={10} /> 买入
      </span>
    );
    if (s === 'SELL') return (
      <span className="badge badge-bear flex items-center gap-1">
        <TrendingDown size={10} /> 卖出
      </span>
    );
    return (
      <span className="badge badge-warn flex items-center gap-1">
        <Minus size={10} /> 持有
      </span>
    );
  };

  if (loading) {
    return (
      <div className="space-y-5 animate-fade-in">
        <h1 className="text-2xl font-bold">决策日志</h1>
        <Loading text="加载决策记录..." />
      </div>
    );
  }

  return (
    <div className="space-y-5 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold">决策日志</h1>
        <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
          LLM 结构化决策 · 回看验证 · 准确率统计
        </p>
      </div>

      {/* Stats */}
      {stats && stats.total_decisions > 0 && (
        <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 animate-slide-up">
          {[
            { label: '总决策', value: stats.total_decisions.toString(), icon: Target },
            {
              // 准确率为小数
              label: '整体准确率',
              value: formatPct(stats.overall_accuracy, 0),
              color: stats.overall_accuracy > 0.6 ? 'var(--color-bull)' : stats.overall_accuracy > 0.4 ? 'var(--color-warning)' : 'var(--color-bear)',
              icon: stats.overall_accuracy > 0.5 ? Check : X,
            },
            {
              label: '高置信准确',
              value: formatPct(stats.high_confidence_accuracy, 0),
              color: stats.high_confidence_accuracy > 0.7 ? 'var(--color-bull)' : 'var(--color-warning)',
              icon: TrendingUp,
            },
            {
              label: '低置信准确',
              value: formatPct(stats.low_confidence_accuracy, 0),
              icon: Minus,
            },
            { label: '待回顾', value: stats.pending.toString(), icon: BookOpen },
          ].map((c, i) => (
            <div key={`${c.label}-${i}`} className="card p-3 text-center">
              <c.icon size={14} style={{ color: c.color || 'var(--color-accent)' }} className="mx-auto mb-1" />
              <div style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{c.label}</div>
              <div className="font-bold mt-0.5" style={{ color: c.color }}>{c.value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Decisions */}
      {decisions.length === 0 ? (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <BookOpen size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-secondary)' }}>暂无决策记录</p>
          <p className="text-xs mt-1.5" style={{ color: 'var(--color-text-muted)' }}>
            运行日度决策或 LLM 分析后，决策将自动记录在此
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {decisions.map((d) => (
            <div
              key={d.id}
              className="card p-4 transition-all duration-200"
              style={{
                borderLeft: `4px solid ${
                  d.signal === 'BUY' ? 'var(--color-bull)'
                    : d.signal === 'SELL' ? 'var(--color-bear)'
                      : 'var(--color-warning)'
                }`,
              }}
            >
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="font-mono font-semibold">{d.code}</span>
                  {signalBadge(d.signal)}
                  <span className="text-xs" style={{ color: 'var(--color-text-muted)' }}>
                    置信度 {d.confidence}/10
                  </span>
                  {d.was_correct !== null && (
                    d.was_correct
                      ? <Check size={14} style={{ color: 'var(--color-bull)' }} />
                      : <X size={14} style={{ color: 'var(--color-bear)' }} />
                  )}
                </div>
                <span className="text-xs font-mono" style={{ color: 'var(--color-text-muted)' }}>{d.date}</span>
              </div>
              <p className="text-sm leading-relaxed" style={{ color: 'var(--color-text-secondary)' }}>
                {d.verdict?.slice(0, 200)}{(d.verdict?.length ?? 0) > 200 ? '...' : ''}
              </p>
              {d.pnl_pct !== undefined && d.pnl_pct !== null && (
                <div className="mt-2 text-xs font-mono" style={{
                  color: d.pnl_pct >= 0 ? 'var(--color-bull)' : 'var(--color-bear)',
                }}>
                  实际收益: {formatPct(d.pnl_pct, 2)}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

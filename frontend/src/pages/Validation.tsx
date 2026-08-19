import { useEffect, useState } from 'react';
import { Activity } from 'lucide-react';
import { fetchValidationResults } from '../api/endpoints';
import { formatPct, formatNumber4 } from '../utils/format';
import type { ValidationResult } from '../types/api';
import { SkeletonTable } from '../components/Loading';

/** 兼容 regime 字段的两种形态: 数值 或 { mean_ic: n } 字典（后端某些版本写入 dict） */
type RegimeValue = number | null | { mean_ic?: number; ic?: number } | undefined;

function toIcNumber(value: RegimeValue): number | null {
  if (value == null) return null;
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null;
  }
  if (typeof value === 'object') {
    const v = value.mean_ic ?? value.ic;
    return v != null && Number.isFinite(v) ? v : null;
  }
  return null;
}

export function Validation() {
  const [data, setData] = useState<ValidationResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    fetchValidationResults()
      .then((d) => {
        if (!cancelled) setData(d);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : '加载失败');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (loading) {
    return (
      <div className="space-y-5 animate-fade-in">
        <h1 className="text-2xl font-bold">回测验证</h1>
        <div className="grid grid-cols-5 gap-3">
          {Array.from({ length: 5 }).map((_, i) => (
            <div key={i} className="skeleton skeleton-card" />
          ))}
        </div>
        <SkeletonTable rows={6} cols={10} />
      </div>
    );
  }

  return (
    <div className="space-y-5 animate-fade-in">
      <h1 className="text-2xl font-bold">回测验证</h1>

      {error || !data || data.windows.length === 0 ? (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <Activity size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-secondary)' }}>{error || '暂无回测数据'}</p>
          <p className="text-xs mt-1.5" style={{ color: 'var(--color-text-muted)' }}>请先运行 P3 前向验证程序</p>
        </div>
      ) : (
        <>
          {/* Summary Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            {[
              { label: '均值 IC', value: formatNumber4(data.mean_ic), color: data.mean_ic > 0 ? 'var(--color-bull)' : 'var(--color-bear)' },
              { label: 'IC 标准差', value: formatNumber4(data.ic_std) },
              {
                // bootstrap_p_positive 为小数
                label: 'P(IC>0)',
                value: formatPct(data.bootstrap_p_positive, 0),
                color: data.bootstrap_p_positive > 0.8 ? 'var(--color-bull)' : data.bootstrap_p_positive > 0.5 ? 'var(--color-warning)' : 'var(--color-bear)',
              },
              {
                label: '90% CI',
                value: `[${formatNumber4(data.bootstrap_ci_5)}, ${formatNumber4(data.bootstrap_ci_95)}]`,
              },
              { label: '窗口数', value: data.n_windows.toString() },
            ].map((c, i) => (
              <div key={`${c.label}-${i}`} className="card p-3 text-center">
                <div style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{c.label}</div>
                <div className="font-bold text-sm mt-1 font-mono" style={{ color: c.color }}>{c.value}</div>
              </div>
            ))}
          </div>

          {/* Regime Breakdown — 兼容数值/字典两种后端形态，统一保留 4 位小数 */}
          <div className="grid grid-cols-3 gap-4">
            {[
              { label: '牛市 IC', value: toIcNumber(data.regime_bull_ic), color: 'var(--color-bull)', gradient: 'linear-gradient(135deg, rgba(34,197,94,0.08), rgba(16,185,129,0.04))' },
              { label: '熊市 IC', value: toIcNumber(data.regime_bear_ic), color: 'var(--color-bear)', gradient: 'linear-gradient(135deg, rgba(239,68,68,0.08), rgba(244,63,94,0.04))' },
              { label: '震荡市 IC', value: toIcNumber(data.regime_sideways_ic), color: 'var(--color-warning)', gradient: 'linear-gradient(135deg, rgba(245,158,11,0.08), rgba(251,191,36,0.04))' },
            ].map((r) => (
              <div
                key={r.label}
                className="card p-5 text-center"
                style={{
                  background: `${r.gradient}, var(--color-surface)`,
                  borderLeft: `3px solid ${r.color}`,
                }}
              >
                <div className="text-sm font-medium mb-2" style={{ color: 'var(--color-text-secondary)' }}>
                  {r.label}
                </div>
                <div className="text-2xl font-bold font-mono" style={{ color: r.color }}>
                  {r.value != null ? formatNumber4(r.value) : '-'}
                </div>
              </div>
            ))}
          </div>

          {/* Per-Window Table — 收益/胜率均为小数，使用 Intl 百分比格式化 */}
          <div className="card overflow-hidden">
            <div className="overflow-x-auto">
              <table className="table-quant">
                <thead>
                  <tr>
                    {['窗口', '训练期', '测试期', 'N训练', 'N测试', 'Rank IC', 'Top收益', '底收益', 'Spread', '胜率'].map((h) => (
                      <th key={h}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.windows.map((w, i) => (
                    <tr key={`${w.window}-${i}`}>
                      <td className="text-xs">{w.window}</td>
                      <td className="cell-mono text-xs">{w.train_period}</td>
                      <td className="cell-mono text-xs">{w.test_period}</td>
                      <td>{w.n_train}</td>
                      <td>{w.n_test}</td>
                      <td className="cell-mono" style={{ color: w.rank_ic > 0 ? 'var(--color-bull)' : 'var(--color-bear)' }}>
                        {formatNumber4(w.rank_ic)}
                      </td>
                      <td className="cell-mono cell-bull">{formatPct(w.top_return, 2)}</td>
                      <td className="cell-mono cell-bear">{formatPct(w.bot_return, 2)}</td>
                      <td className="cell-mono font-semibold" style={{ color: w.spread > 0 ? 'var(--color-bull)' : 'var(--color-bear)' }}>
                        {formatPct(w.spread, 2)}
                      </td>
                      <td>{formatPct(w.top_win_rate, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

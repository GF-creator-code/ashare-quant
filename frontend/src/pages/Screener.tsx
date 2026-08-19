import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { RefreshCw, Zap, BarChart3, Loader2 } from 'lucide-react';
import { fetchScreenerTop, fetchICMonitor } from '../api/endpoints';
import { pollTask, extractResultArray, taskPollConfig } from '../utils/tasks';
import { formatPct } from '../utils/format';
import type { StockItem, ICMonitorResult, TaskStatus } from '../types/api';
import { SkeletonTable } from '../components/Loading';

type Mode = 'cache' | 'realtime';

export function Screener() {
  const [stocks, setStocks] = useState<StockItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [mode, setMode] = useState<Mode>('cache');
  const [icData, setIcData] = useState<ICMonitorResult | null>(null);
  const [error, setError] = useState('');
  const [task, setTask] = useState<TaskStatus | null>(null);
  const cancelledRef = useRef(false);

  // 组件卸载标记 — 停止轮询与后续 setState
  useEffect(() => {
    return () => {
      cancelledRef.current = true;
    };
  }, []);

  // 初始加载: 缓存模式 + IC 监控（所有 setState 均在异步回调中）
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const result = await fetchScreenerTop(20, 'cache');
      if (cancelled) return;
      setStocks(result.stocks);
      setLoading(false);
    })().catch((e: unknown) => {
      if (cancelled) return;
      setError(e instanceof Error ? e.message : '加载失败');
      setLoading(false);
    });
    fetchICMonitor(60)
      .then((ic) => {
        if (!cancelled) setIcData(ic);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const loadCache = async () => {
    setLoading(true);
    setError('');
    setTask(null);
    try {
      const result = await fetchScreenerTop(20, 'cache');
      setStocks(result.stocks);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : '加载失败');
    } finally {
      setLoading(false);
    }
  };

  /** 实时模式: 提交后台任务并轮询至终态 */
  const runRealtime = async () => {
    setLoading(true);
    setError('');
    try {
      const { task_id } = await fetchScreenerTop(20, 'realtime');
      setLoading(false);
      const config = taskPollConfig('screening');
      const done = await pollTask(task_id, {
        ...config,
        onUpdate: (t) => {
          if (cancelledRef.current) throw new Error('已取消');
          setTask(t);
        },
      });
      if (cancelledRef.current) return;
      const result = extractResultArray<StockItem>(done, 'stocks');
      setStocks(result);
      setTask(null);
      if (result.length === 0) {
        setError('实时选股完成，但没有返回结果（可能实时数据源不可用）');
      }
    } catch (e: unknown) {
      if (cancelledRef.current) return;
      setLoading(false);
      setError(e instanceof Error ? e.message : '实时选股失败');
    }
  };

  const switchMode = (m: Mode) => {
    setMode(m);
    if (m === 'cache') {
      void loadCache();
    } else {
      void runRealtime();
    }
  };

  const formatScore = (v: number) => {
    const color = v > 0.5 ? 'var(--color-bull)' : v > 0 ? 'var(--color-warning)' : 'var(--color-bear)';
    const pct = Math.max(0, Math.min(100, v * 100));
    return (
      <div className="flex items-center gap-2">
        <span className="font-mono text-xs font-semibold" style={{ color, minWidth: '48px' }}>
          {v.toFixed(4)}
        </span>
        <div className="progress-bar flex-1 max-w-[60px]">
          <div
            className="progress-bar-fill"
            style={{
              width: `${pct}%`,
              background: color,
            }}
          />
        </div>
      </div>
    );
  };

  const percentCell = (v: number | null | undefined, digits = 2) => {
    if (v == null) return <span className="cell-mono" style={{ color: 'var(--color-text-muted)' }}>-</span>;
    const cls = v > 0 ? 'cell-bull' : v < 0 ? 'cell-bear' : '';
    return <span className={`font-mono ${cls}`}>{formatPct(v, digits)}</span>;
  };

  return (
    <div className="space-y-5 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">选股筛选</h1>
          <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
            P0 因子模型 — 沪深300成分股实时评分
          </p>
        </div>
        <div className="flex items-center gap-1 p-0.5 rounded-lg" style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}>
          <button
            onClick={() => switchMode('cache')}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-all duration-200"
            style={{
              background: mode === 'cache' ? 'var(--gradient-accent)' : 'transparent',
              color: mode === 'cache' ? '#fff' : 'var(--color-text-secondary)',
            }}
          >
            <RefreshCw size={12} /> 缓存 (~30s)
          </button>
          <button
            onClick={() => switchMode('realtime')}
            disabled={loading && mode === 'realtime'}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-all duration-200"
            style={{
              background: mode === 'realtime' ? 'var(--gradient-accent)' : 'transparent',
              color: mode === 'realtime' ? '#fff' : 'var(--color-text-secondary)',
              opacity: loading && mode === 'realtime' ? 0.6 : 1,
              cursor: loading && mode === 'realtime' ? 'not-allowed' : 'pointer',
            }}
          >
            <Zap size={12} /> 实时 (~22min)
          </button>
        </div>
      </div>

      {/* IC Monitor */}
      {icData && (
        <div className="grid grid-cols-5 gap-3 animate-slide-up">
          {[
            { label: '均值 IC', value: icData.mean_ic.toFixed(4), color: icData.mean_ic > 0 ? 'var(--color-bull)' : 'var(--color-bear)' },
            { label: 'P(IC>0)', value: formatPct(icData.p_positive, 0) },
            { label: '标准差', value: icData.std_ic.toFixed(4) },
            {
              label: '健康状态',
              value: icData.health_status,
              color:
                icData.health_status === 'HEALTHY'
                  ? 'var(--color-bull)'
                  : icData.health_status === 'WEAKENING'
                    ? 'var(--color-warning)'
                    : 'var(--color-bear)',
            },
            { label: '窗口', value: `${icData.n} 期` },
          ].map((item, i) => (
            <div
              key={`${item.label}-${i}`}
              className="card p-3 text-center"
              style={{ borderColor: 'var(--color-border)' }}
            >
              <div style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{item.label}</div>
              <div className="font-semibold text-sm mt-1" style={{ color: item.color }}>
                {item.value}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Realtime 任务进度 */}
      {task && (
        <div className="card p-4 flex items-center gap-3 animate-slide-up">
          <Loader2 size={18} className="animate-spin flex-shrink-0" style={{ color: 'var(--color-accent)' }} />
          <div className="flex-1 min-w-0">
            <div className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
              实时选股任务运行中
            </div>
            <div className="text-xs mt-0.5 font-mono" style={{ color: 'var(--color-text-muted)' }}>
              {task.task_id} · {task.message || task.status} · 进度 {task.progress_pct.toFixed(0)}%
            </div>
          </div>
          {task.progress_pct > 0 && task.progress_pct < 100 && (
            <div className="progress-bar w-40 flex-shrink-0">
              <div className="progress-bar-fill" style={{ width: `${task.progress_pct}%` }} />
            </div>
          )}
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="card p-4 text-center" style={{ background: 'rgba(239,68,68,0.06)', borderColor: 'rgba(239,68,68,0.3)' }}>
          <span style={{ color: 'var(--color-bear)', fontSize: '13px' }}>{error}</span>
        </div>
      )}

      {/* Table */}
      {loading ? (
        <SkeletonTable rows={10} cols={8} />
      ) : stocks.length === 0 && !error ? (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <BarChart3 size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-muted)' }}>暂无选股结果</p>
          <p className="text-xs mt-1" style={{ color: 'var(--color-text-muted)' }}>点击上方按钮运行选股模型</p>
        </div>
      ) : (
        <div className="card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="table-quant">
              <thead>
                <tr>
                  {['#', '代码', '名称', '评分', '5日动量', 'RSI(14)', '趋势', '成交量比'].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {stocks.map((s, i) => {
                  const code = s.code || '';
                  const name = s.name || code || '-';
                  return (
                    // 代码可能缺失或重复，追加 rank 保证 key 唯一
                    <tr key={`${s.rank ?? i}-${code}-${i}`}>
                      <td style={{ color: 'var(--color-text-muted)', width: '40px' }}>{s.rank ?? i + 1}</td>
                      <td className="cell-mono font-medium">{code || '-'}</td>
                      <td>
                        {code ? (
                          <Link to={`/factors/${code}`} className="hover:underline" style={{ color: 'var(--color-text)' }}>
                            {name}
                          </Link>
                        ) : (
                          <span style={{ color: 'var(--color-text-muted)' }}>{name}</span>
                        )}
                      </td>
                      <td>{formatScore(s.score ?? 0)}</td>
                      <td>{percentCell(s.mom_5d)}</td>
                      <td className="cell-mono">{s.rsi_14 != null ? s.rsi_14.toFixed(1) : '-'}</td>
                      <td>{percentCell(s.trend_10d)}</td>
                      <td className="cell-mono">{s.volr_5d != null ? s.volr_5d.toFixed(2) : '-'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

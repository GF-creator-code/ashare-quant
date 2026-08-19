import { useEffect, useRef, useState } from 'react';
import { Database, Loader2, RefreshCw, HardDrive, Calendar, Clock, AlertTriangle, X } from 'lucide-react';
import { fetchCacheStats, postDataUpdate } from '../api/endpoints';
import { pollTask } from '../utils/tasks';
import type { CacheStats, TaskStatus } from '../types/api';

export function DataManagement() {
  const [stats, setStats] = useState<CacheStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [updating, setUpdating] = useState(false);
  const [task, setTask] = useState<TaskStatus | null>(null);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const cancelledRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    fetchCacheStats()
      .then((s) => {
        if (!cancelled) setStats(s);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : '加载缓存状态失败');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      cancelledRef.current = true;
    };
  }, []);

  /** 增量更新: 提交后台任务 → 轮询至终态 → 刷新缓存统计 */
  const handleUpdate = async () => {
    setUpdating(true);
    setError('');
    setSuccess('');
    setTask(null);
    try {
      const { task_id } = await postDataUpdate();
      await pollTask(task_id, {
        intervalMs: 3000,
        timeoutMs: 15 * 60 * 1000,
        onUpdate: (t) => {
          if (cancelledRef.current) throw new Error('已取消');
          setTask(t);
        },
      });
      if (cancelledRef.current) return;
      const s = await fetchCacheStats();
      setStats(s);
      setSuccess('数据更新完成');
    } catch (e: unknown) {
      if (cancelledRef.current) return;
      setError(e instanceof Error ? e.message : '数据更新失败');
    } finally {
      if (!cancelledRef.current) setUpdating(false);
    }
  };

  if (loading) {
    return (
      <div className="space-y-5 animate-fade-in">
        <h1 className="text-2xl font-bold">数据管理</h1>
        <div className="grid grid-cols-3 gap-4">
          {Array.from({ length: 3 }).map((_, i) => (
            <div key={i} className="skeleton skeleton-card" />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-5 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">数据管理</h1>
          <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
            akshare → parquet 缓存 · 沪深300日线数据
          </p>
        </div>
        <button onClick={handleUpdate} disabled={updating}
          className="btn btn-primary">
          {updating ? <Loader2 size={14} className="animate-spin" /> : <RefreshCw size={14} />}
          {updating ? '更新中...' : '增量更新'}
        </button>
      </div>

      {/* 任务进度 */}
      {task && task.status !== 'done' && (
        <div className="card p-4 flex items-center gap-3 animate-slide-up">
          <Loader2 size={18} className="animate-spin flex-shrink-0" style={{ color: 'var(--color-accent)' }} />
          <div className="flex-1 min-w-0">
            <div className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
              数据更新任务运行中 ({task.status})
            </div>
            <div className="text-xs mt-0.5 font-mono" style={{ color: 'var(--color-text-muted)' }}>
              {task.task_id} · {task.message || '更新中...'} · 进度 {task.progress_pct.toFixed(0)}%
            </div>
          </div>
          <div className="progress-bar w-40 flex-shrink-0">
            <div className="progress-bar-fill" style={{ width: `${Math.max(5, task.progress_pct)}%` }} />
          </div>
        </div>
      )}

      {/* 错误/成功反馈 */}
      {error && (
        <div className="card p-3 flex items-center justify-between animate-slide-up"
          style={{ background: 'rgba(239,68,68,0.06)', borderColor: 'rgba(239,68,68,0.3)' }}>
          <span className="flex items-center gap-2" style={{ color: 'var(--color-bear)', fontSize: '13px' }}>
            <AlertTriangle size={14} /> {error}
          </span>
          <button onClick={() => setError('')} className="btn btn-ghost btn-sm"><X size={14} /></button>
        </div>
      )}
      {success && (
        <div className="card p-3 flex items-center justify-between animate-slide-up"
          style={{ background: 'rgba(34,197,94,0.06)', borderColor: 'rgba(34,197,94,0.3)' }}>
          <span style={{ color: 'var(--color-bull)', fontSize: '13px' }}>{success}</span>
          <button onClick={() => setSuccess('')} className="btn btn-ghost btn-sm"><X size={14} /></button>
        </div>
      )}

      {stats ? (
        <>
          {/* Overview Cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              { label: '股票数量', value: stats.stock_count.toString(), sub: '沪深300成分股', icon: Database, color: 'var(--color-accent)' },
              { label: '数据行数', value: stats.row_count.toLocaleString(), sub: '日线级别', icon: HardDrive, color: '#a78bfa' },
              { label: '文件大小', value: `${stats.file_size_mb.toFixed(1)} MB`, sub: 'parquet 压缩', icon: HardDrive, color: 'var(--color-bull)' },
            ].map((c) => (
              <div key={c.label} className="card p-5">
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <div className="text-2xl font-bold font-mono">{c.value}</div>
                    <div style={{ color: 'var(--color-text-muted)', fontSize: '12px' }}>{c.label}</div>
                  </div>
                  <div className="w-10 h-10 rounded-lg flex items-center justify-center"
                    style={{ background: `${c.color}20` }}>
                    <c.icon size={20} style={{ color: c.color }} />
                  </div>
                </div>
                <div style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{c.sub}</div>
              </div>
            ))}
          </div>

          {/* Cache Details */}
          <div className="card p-5">
            <h3 className="font-semibold text-sm mb-4" style={{ color: 'var(--color-text)' }}>缓存详情</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {[
                { label: '数据起始', value: stats.date_range_start || '-', icon: Calendar },
                { label: '数据截止', value: stats.date_range_end || '-', icon: Calendar },
                { label: '最后构建', value: stats.last_build || '未构建', icon: Clock },
                { label: '最后更新', value: stats.last_update || '未更新', icon: RefreshCw },
              ].map((item) => (
                <div key={item.label} className="flex items-center gap-3">
                  <item.icon size={14} style={{ color: 'var(--color-text-muted)' }} />
                  <div>
                    <div style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{item.label}</div>
                    <div className="font-mono text-sm mt-0.5">{item.value}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      ) : (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <Database size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-secondary)' }}>暂无缓存数据</p>
          <p className="text-xs mt-1.5" style={{ color: 'var(--color-text-muted)' }}>
            终端运行 <code className="px-1.5 py-0.5 rounded text-xs font-mono"
              style={{ background: 'var(--color-surface-hover)', color: 'var(--color-accent)' }}>
              python data_engine.py --build
            </code> 首次构建缓存
          </p>
        </div>
      )}
    </div>
  );
}

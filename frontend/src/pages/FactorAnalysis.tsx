import { useEffect, useRef, useState } from 'react';
import { useNavigate, useParams, useSearchParams } from 'react-router';
import { Search, TrendingUp, TrendingDown, Minus, Loader2, Copy, Check } from 'lucide-react';
import { fetchFactorReport, fetchFactorInject } from '../api/endpoints';
import { isAbortError } from '../api/client';
import { formatPct, formatPctPoints, formatMoney } from '../utils/format';
import type { FactorReport } from '../types/api';

export function FactorAnalysis() {
  const { code: urlCode } = useParams<{ code: string }>();
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();

  // 输入框草稿值（不触发分析）与已提交代码（触发分析）分离。
  // 已提交代码直接由 URL 派生，提交动作即更新 URL。
  const urlSubmitted = urlCode ?? searchParams.get('code') ?? '';
  const submitted = urlSubmitted;
  const [draft, setDraft] = useState(urlSubmitted);

  const [data, setData] = useState<FactorReport | null>(null);
  const [error, setError] = useState('');
  const [context, setContext] = useState('');
  const [contextLoading, setContextLoading] = useState(false);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const injectControllerRef = useRef<AbortController | null>(null);

  // 提交分析: 仅在此处更新已提交代码（Enter / 按钮 / URL 路由均汇入 URL）
  const submit = (c: string) => {
    const value = (c || '').trim();
    if (!value) return;
    setDraft(value);
    setData(null);
    setError('');
    setContext('');
    if (urlCode) {
      navigate(`/factors/${value}`);
    } else {
      setSearchParams({ code: value }, { replace: true });
    }
  };

  // 分析请求 — 仅依赖 submitted；组件卸载/代码变化时中止过期请求
  useEffect(() => {
    if (!submitted) return;
    const controller = new AbortController();
    let stale = false;
    (async () => {
      const result = await fetchFactorReport(submitted, { signal: controller.signal });
      if (stale) return;
      setData(result);
      setError('');
    })().catch((e: unknown) => {
      if (stale || isAbortError(e)) return;
      setError(e instanceof Error ? e.message : '加载失败');
      setData(null);
    });
    return () => {
      stale = true;
      controller.abort();
    };
  }, [submitted]);

  const loadContext = async () => {
    if (!submitted) return;
    injectControllerRef.current?.abort();
    const controller = new AbortController();
    injectControllerRef.current = controller;
    setContextLoading(true);
    try {
      const result = await fetchFactorInject(submitted, { signal: controller.signal });
      setContext(result.context);
    } catch (e: unknown) {
      if (isAbortError(e)) return;
      setContext(`// 上下文生成失败: ${e instanceof Error ? e.message : '未知错误'}`);
    } finally {
      if (!controller.signal.aborted) setContextLoading(false);
    }
  };

  const handleCopy = async (text: string) => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    copyTimerRef.current = setTimeout(() => setCopied(false), 2000);
  };

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      injectControllerRef.current?.abort();
    };
  }, []);

  const dirIcon = (d: string) => {
    if (d === 'bullish') return <TrendingUp size={18} style={{ color: 'var(--color-bull)' }} />;
    if (d === 'bearish') return <TrendingDown size={18} style={{ color: 'var(--color-bear)' }} />;
    return <Minus size={18} style={{ color: 'var(--color-warning)' }} />;
  };

  // 加载中 = 已提交但尚无匹配该代码的结果
  const loading = submitted !== '' && (data === null || data.code !== submitted) && !error;

  return (
    <div className="space-y-5 animate-fade-in">
      <h1 className="text-2xl font-bold">因子分析</h1>

      {/* Search */}
      <div className="flex gap-2">
        <div className="flex-1 flex items-center gap-2 rounded-lg pl-3 pr-1 py-1"
          style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}>
          <Search size={16} style={{ color: 'var(--color-text-muted)' }} />
          <input
            type="text" placeholder="输入股票代码，如 600519" value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && submit(draft)}
            className="flex-1 bg-transparent border-none outline-none text-sm py-1.5"
            style={{ color: 'var(--color-text)' }}
          />
        </div>
        <button onClick={() => submit(draft)} disabled={loading || !draft.trim()}
          className="btn btn-primary">
          {loading ? <Loader2 size={16} className="animate-spin" /> : '分析'}
        </button>
      </div>

      {error && (
        <div className="card p-4 text-center" style={{ background: 'rgba(239,68,68,0.06)', borderColor: 'rgba(239,68,68,0.3)' }}>
          <span style={{ color: 'var(--color-bear)', fontSize: '13px' }}>{error}</span>
        </div>
      )}

      {loading && (
        <div className="card p-12 text-center">
          <Loader2 size={32} className="animate-spin mx-auto mb-3" style={{ color: 'var(--color-accent)' }} />
          <p style={{ color: 'var(--color-text-muted)' }}>正在计算因子...</p>
        </div>
      )}

      {data && !loading && (
        <>
          {/* Signal Header — 全部来自结构化 API 字段，不解析 Markdown */}
          <div className="card-glass-accent p-5" style={{
            borderLeft: `4px solid ${
              data.signal_direction === 'bullish' ? 'var(--color-bull)'
                : data.signal_direction === 'bearish' ? 'var(--color-bear)'
                  : 'var(--color-warning)'
            }`,
          }}>
            <div className="flex items-center gap-3 mb-4">
              {dirIcon(data.signal_direction)}
              <span className="text-lg font-bold">{data.name || data.code || '-'}</span>
              <span className="badge" style={{
                background: data.signal_score > 0.5 ? 'var(--color-bull-dim)' : data.signal_score > 0 ? 'var(--color-warning-dim)' : 'var(--color-bear-dim)',
                color: data.signal_score > 0.5 ? 'var(--color-bull)' : data.signal_score > 0 ? 'var(--color-warning)' : 'var(--color-bear)',
              }}>
                信号 {data.signal_score.toFixed(2)}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-4 mb-3">
              <div>
                <span style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>现价</span>
                <div className="font-semibold font-mono">{data.price > 0 ? formatMoney(data.price) : '-'}</div>
              </div>
              <div>
                <span style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>5日涨跌</span>
                <div className="font-mono font-semibold" style={{ color: data.change_5d_pct >= 0 ? 'var(--color-bull)' : 'var(--color-bear)' }}>
                  {/* change_5d_pct 来自 API 的百分数（0-100 单位） */}
                  {formatPctPoints(data.change_5d_pct, 2)}
                </div>
              </div>
              <div>
                <span style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>RSI(14)</span>
                <div className="font-mono font-semibold">{data.rsi_14 > 0 ? data.rsi_14.toFixed(1) : '-'}</div>
              </div>
            </div>
            <p style={{ color: 'var(--color-text-secondary)', fontSize: '13px', lineHeight: 1.6 }}>{data.signal_summary}</p>
          </div>

          {/* Factor Table */}
          {data.factors.length > 0 && (
            <div className="card overflow-hidden">
              <div className="px-4 py-3 font-semibold text-sm" style={{ borderBottom: '1px solid var(--color-border)' }}>
                因子详情
              </div>
              <div className="overflow-x-auto">
                <table className="table-quant">
                  <thead>
                    <tr>
                      {['因子', '名称', '数值', '分位数', '解读'].map((h) => (
                        <th key={h}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {data.factors.map((f, i) => (
                      <tr key={`${f.key}-${i}`}>
                        <td className="cell-mono text-xs">{f.key}</td>
                        <td>{f.name}</td>
                        <td className="cell-mono">{typeof f.value === 'number' ? f.value.toFixed(4) : '-'}</td>
                        <td>
                          {f.percentile != null ? (
                            <div className="flex items-center gap-2">
                              <span className="cell-mono text-xs" style={{ minWidth: '36px' }}>
                                {formatPct(f.percentile, 0)}
                              </span>
                              <div className="progress-bar flex-1 max-w-[40px]">
                                <div
                                  className="progress-bar-fill progress-bar-fill-accent"
                                  style={{ width: `${Math.min(100, f.percentile * 100)}%` }}
                                />
                              </div>
                            </div>
                          ) : '-'}
                        </td>
                        <td className="text-xs" style={{ color: 'var(--color-text-muted)' }}>{f.interpretation}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Signal Breakdown */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              { title: '看多因子', items: data.bullish_factors || [], color: 'var(--color-bull)', bg: 'rgba(34,197,94,0.06)' },
              { title: '看空因子', items: data.bearish_factors || [], color: 'var(--color-bear)', bg: 'rgba(239,68,68,0.06)' },
              { title: '中性因子', items: data.neutral_factors || [], color: 'var(--color-warning)', bg: 'rgba(245,158,11,0.06)' },
            ].map((group) => (
              <div key={group.title} className="card p-4" style={{ borderLeft: `3px solid ${group.color}` }}>
                <h3 className="font-semibold text-sm mb-3" style={{ color: group.color }}>
                  {group.title} ({group.items.length})
                </h3>
                <div className="space-y-2">
                  {group.items.map((f, i) => (
                    <div key={`${f.key}-${i}`} className="flex justify-between text-xs">
                      <span style={{ color: 'var(--color-text-secondary)' }}>{f.name}</span>
                      <span className="cell-mono">{typeof f.value === 'number' ? f.value.toFixed(4) : '-'}</span>
                    </div>
                  ))}
                  {group.items.length === 0 && (
                    <p className="text-xs" style={{ color: 'var(--color-text-muted)' }}>暂无</p>
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* Inject Context */}
          <div className="card p-4">
            <div className="flex items-center justify-between mb-3">
              <span className="font-semibold text-sm">TradingAgents 注入上下文</span>
              <div className="flex gap-2">
                <button onClick={loadContext} disabled={contextLoading} className="btn btn-primary btn-sm">
                  {contextLoading ? <Loader2 size={14} className="animate-spin" /> : '生成'}
                </button>
                {context && (
                  <button onClick={() => handleCopy(context)} className="btn btn-secondary btn-sm">
                    {copied ? <Check size={14} /> : <Copy size={14} />} {copied ? '已复制' : '复制'}
                  </button>
                )}
              </div>
            </div>
            {context && (
              <pre className="rounded-lg p-4 text-xs overflow-x-auto" style={{
                background: 'var(--color-bg)',
                color: 'var(--color-text-secondary)',
                maxHeight: '300px',
                fontFamily: 'var(--font-mono)',
                lineHeight: 1.5,
              }}>
                {context}
              </pre>
            )}
          </div>
        </>
      )}

      {!data && !loading && !error && (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <Search size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-secondary)' }}>输入股票代码查看完整的因子分析报告</p>
          <p className="text-xs mt-1.5" style={{ color: 'var(--color-text-muted)' }}>支持沪深300成分股，如 600519、000858、601318</p>
        </div>
      )}
    </div>
  );
}

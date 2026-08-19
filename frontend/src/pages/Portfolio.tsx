import { useEffect, useState } from 'react';
import { Shield, Plus, X, Loader2, AlertTriangle, TrendingUp, TrendingDown } from 'lucide-react';
import {
  fetchPortfolioStatus, postAddPosition, deletePosition, patchPosition,
  fetchSuggestSize, postUpdatePrices,
} from '../api/endpoints';
import { formatPct, formatPctPoints, formatMoney, formatSignedMoney, formatShares } from '../utils/format';
import type { PortfolioStatus, PositionItem, SuggestSizeResult } from '../types/api';
import { SkeletonTable } from '../components/Loading';

export function Portfolio() {
  const [data, setData] = useState<PortfolioStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [banner, setBanner] = useState<{ type: 'error' | 'success'; text: string } | null>(null);
  const [actionLoading, setActionLoading] = useState<string | null>(null);
  const [showAdd, setShowAdd] = useState(false);
  const [addForm, setAddForm] = useState({ code: '', name: '', entry_price: '', shares: '100' });
  const [addLoading, setAddLoading] = useState(false);
  const [suggestCode, setSuggestCode] = useState('');
  const [suggestResult, setSuggestResult] = useState<SuggestSizeResult | null>(null);
  const [suggestLoading, setSuggestLoading] = useState(false);
  // 部分卖出: code → { shares }
  const [partialTarget, setPartialTarget] = useState<string | null>(null);
  const [partialShares, setPartialShares] = useState('');
  const [sellPrices, setSellPrices] = useState<Record<string, string>>({});

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const result = await fetchPortfolioStatus();
      if (cancelled) return;
      setData(result);
      setLoading(false);
    })().catch((e: unknown) => {
      if (cancelled) return;
      setError(e instanceof Error ? e.message : '加载失败');
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const reload = async () => {
    try {
      const result = await fetchPortfolioStatus();
      setData(result);
    } catch (e: unknown) {
      setBanner({ type: 'error', text: `刷新失败: ${e instanceof Error ? e.message : '未知错误'}` });
    }
  };

  const handleAdd = async () => {
    const code = addForm.code.trim();
    const entryPrice = parseFloat(addForm.entry_price);
    const shares = parseInt(addForm.shares, 10);
    if (!code || !Number.isFinite(entryPrice) || entryPrice <= 0 || !Number.isFinite(shares) || shares <= 0) {
      setBanner({ type: 'error', text: '请填写有效的代码、入场价和股数' });
      return;
    }
    setAddLoading(true);
    setBanner(null);
    try {
      // 注意: shares 字段为股数（1 手 = 100 股），非手数
      const res = await postAddPosition({ code, name: addForm.name, entry_price: entryPrice, shares });
      if (!res.success) {
        setBanner({ type: 'error', text: res.message || '添加失败' });
      } else {
        setBanner({ type: 'success', text: res.message || '添加成功' });
      }
      setShowAdd(false);
      setAddForm({ code: '', name: '', entry_price: '', shares: '100' });
      await reload();
    } catch (e: unknown) {
      setBanner({ type: 'error', text: e instanceof Error ? e.message : '添加失败' });
    } finally {
      setAddLoading(false);
    }
  };

  const handleClose = async (pos: PositionItem) => {
    const price = parseFloat(sellPrices[pos.code] ?? '');
    if (!Number.isFinite(price) || price <= 0) {
      setBanner({ type: 'error', text: '请输入券商报告的实际成交价' });
      return;
    }
    if (!window.confirm(`确认登记平仓 ${pos.code}：${pos.shares} 股 @ ¥${price}？`)) return;
    const code = pos.code;
    setActionLoading(code);
    setBanner(null);
    try {
      const res = await deletePosition(code, price, pos.shares);
      if (!res.success) {
        setBanner({ type: 'error', text: res.error || res.message || `平仓失败: ${code}` });
      } else {
        setBanner({ type: 'success', text: `已平仓 ${code}` });
      }
      await reload();
      setSellPrices((current) => ({ ...current, [code]: '' }));
    } catch (e: unknown) {
      setBanner({ type: 'error', text: e instanceof Error ? e.message : '平仓失败' });
    } finally {
      setActionLoading(null);
    }
  };

  const handlePartial = async (pos: PositionItem) => {
    const shares = parseInt(partialShares, 10);
    if (!Number.isFinite(shares) || shares <= 0) {
      setBanner({ type: 'error', text: '请输入有效的卖出股数' });
      return;
    }
    if (shares >= pos.shares) {
      setBanner({ type: 'error', text: `部分卖出股数需小于持仓股数 ${pos.shares} 股` });
      return;
    }
    if (shares % 100 !== 0) {
      setBanner({ type: 'error', text: '卖出股数必须为 100 股整数倍' });
      return;
    }
    const price = parseFloat(sellPrices[pos.code] ?? '');
    if (!Number.isFinite(price) || price <= 0) {
      setBanner({ type: 'error', text: '请输入券商报告的实际成交价' });
      return;
    }
    setActionLoading(`${pos.code}-partial`);
    setBanner(null);
    try {
      const res = await patchPosition(pos.code, price, shares);
      if (!res.success) {
        setBanner({ type: 'error', text: res.error || res.message || `部分卖出失败: ${pos.code}` });
      } else {
        setBanner({ type: 'success', text: `已部分卖出 ${pos.code} ${shares} 股` });
      }
      setPartialTarget(null);
      setPartialShares('');
      setSellPrices((current) => ({ ...current, [pos.code]: '' }));
      await reload();
    } catch (e: unknown) {
      setBanner({ type: 'error', text: e instanceof Error ? e.message : '部分卖出失败' });
    } finally {
      setActionLoading(null);
    }
  };

  const handleSuggest = async () => {
    if (!suggestCode.trim()) return;
    setSuggestLoading(true);
    setBanner(null);
    try {
      const result = await fetchSuggestSize(suggestCode.trim(), 50, 0);
      setSuggestResult(result);
    } catch (e: unknown) {
      setBanner({ type: 'error', text: `仓位建议失败: ${e instanceof Error ? e.message : '未知错误'}` });
    } finally {
      setSuggestLoading(false);
    }
  };

  const handleUpdate = async () => {
    setActionLoading('update');
    setBanner(null);
    try {
      const res = await postUpdatePrices();
      if (res.error) {
        setBanner({ type: 'error', text: `行情更新失败: ${res.error}` });
      } else {
        setBanner({ type: 'success', text: '行情已更新' });
      }
      await reload();
    } catch (e: unknown) {
      setBanner({ type: 'error', text: e instanceof Error ? e.message : '行情更新失败' });
    } finally {
      setActionLoading(null);
    }
  };

  if (loading) {
    return (
      <div className="space-y-5 animate-fade-in">
        <h1 className="text-2xl font-bold">持仓风控</h1>
        <div className="grid grid-cols-4 gap-3">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="skeleton skeleton-card" />
          ))}
        </div>
        <SkeletonTable rows={4} cols={9} />
      </div>
    );
  }

  if (error) {
    return (
      <div className="space-y-5 animate-fade-in">
        <h1 className="text-2xl font-bold">持仓风控</h1>
        <div className="card p-10 text-center">
          <div className="w-14 h-14 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'rgba(239,68,68,0.1)' }}>
            <AlertTriangle size={28} style={{ color: 'var(--color-bear)' }} />
          </div>
          <p style={{ color: 'var(--color-text-muted)' }}>加载失败: {error}</p>
          <button onClick={() => { setError(''); setLoading(true); void reload().finally(() => setLoading(false)); }} className="btn btn-primary mt-4">重试</button>
        </div>
      </div>
    );
  }

  const d = data!;
  const totalValue = d.total_market_value + d.total_cash;

  return (
    <div className="space-y-5 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">持仓风控</h1>
          <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
            实时估值 · Kelly仓位优化 · 硬止损 + ATR移动止损
          </p>
        </div>
        <div className="flex gap-2">
          <button onClick={handleUpdate} disabled={actionLoading === 'update'} className="btn btn-secondary btn-sm">
            {actionLoading === 'update' ? <Loader2 size={12} className="animate-spin" /> : null} 刷新行情
          </button>
          <button onClick={() => setShowAdd(true)} className="btn btn-primary btn-sm">
            <Plus size={12} /> 添加持仓
          </button>
        </div>
      </div>

      {/* 操作反馈（错误/成功横幅） */}
      {banner && (
        <div className="card p-3 flex items-center justify-between animate-slide-up"
          style={{
            background: banner.type === 'error' ? 'rgba(239,68,68,0.06)' : 'rgba(34,197,94,0.06)',
            borderColor: banner.type === 'error' ? 'rgba(239,68,68,0.3)' : 'rgba(34,197,94,0.3)',
          }}>
          <span style={{ color: banner.type === 'error' ? 'var(--color-bear)' : 'var(--color-bull)', fontSize: '13px' }}>
            {banner.text}
          </span>
          <button onClick={() => setBanner(null)} className="btn btn-ghost btn-sm"><X size={14} /></button>
        </div>
      )}

      {/* Summary */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {[
          { label: '总权益', value: formatMoney(totalValue), icon: Shield },
          {
            label: '浮动盈亏',
            value: formatSignedMoney(d.unrealized_pnl),
            color: d.unrealized_pnl >= 0 ? 'var(--color-bull)' : 'var(--color-bear)',
            icon: d.unrealized_pnl >= 0 ? TrendingUp : TrendingDown,
          },
          {
            // drawdown_pct 为小数（-0.05 = -5%）
            label: '最大回撤',
            value: formatPct(d.drawdown_pct, 1),
            color: d.drawdown_pct < -0.05 ? 'var(--color-bear)' : d.drawdown_pct < -0.02 ? 'var(--color-warning)' : 'var(--color-bull)',
            icon: AlertTriangle,
          },
          { label: '持仓数', value: `${d.positions.length} 只`, icon: Shield },
        ].map((c, i) => (
          <div key={`${c.label}-${i}`} className="card p-4">
            <div className="flex items-center justify-between mb-2">
              <span style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{c.label}</span>
              <c.icon size={14} style={{ color: c.color || 'var(--color-accent)' }} />
            </div>
            <div className="text-lg font-bold font-mono" style={{ color: c.color }}>
              {c.value}
            </div>
          </div>
        ))}
      </div>

      {/* Circuit Breaker */}
      {d.circuit_breaker && (
        <div className="flex items-center gap-3 rounded-xl p-4 animate-border-pulse"
          style={{ background: 'rgba(239,68,68,0.06)', border: '1px solid rgba(239,68,68,0.35)' }}>
          <div className="w-9 h-9 rounded-full flex items-center justify-center flex-shrink-0"
            style={{ background: 'rgba(239,68,68,0.15)' }}>
            <AlertTriangle size={18} style={{ color: 'var(--color-bear)' }} />
          </div>
          <div>
            <div className="font-semibold text-sm" style={{ color: 'var(--color-bear)' }}>熔断生效</div>
            <div className="text-xs" style={{ color: 'var(--color-text-muted)' }}>暂停新开仓 · 截止: {d.circuit_breaker_until}</div>
          </div>
        </div>
      )}

      {/* Positions */}
      {d.positions.length === 0 ? (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <Shield size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-secondary)' }}>暂无持仓</p>
          <button onClick={() => setShowAdd(true)} className="btn btn-primary mt-4">添加第一笔持仓</button>
        </div>
      ) : (
        <div className="card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="table-quant">
              <thead>
                <tr>
                  {['代码', '名称', '入场价', '现价', '盈亏%', '市值', '占比', '止损', '操作'].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {d.positions.map((pos: PositionItem) => (
                  <tr key={pos.code}>
                    <td className="cell-mono font-medium">{pos.code}</td>
                    <td>{pos.name || pos.code}</td>
                    <td className="cell-mono">{pos.entry_price.toFixed(2)}</td>
                    <td className="cell-mono">{pos.current_price.toFixed(2)}</td>
                    {/* pnl_pct 为小数 */}
                    <td className="cell-mono font-semibold" style={{
                      color: pos.pnl_pct >= 0 ? 'var(--color-bull)' : 'var(--color-bear)',
                    }}>
                      {formatPct(pos.pnl_pct, 2)}
                    </td>
                    <td className="cell-mono">{formatMoney(pos.market_value)}</td>
                    <td>
                      {/* pct_of_portfolio 后端直接返回百分数（0-100） */}
                      <div className="flex items-center gap-2">
                        <span className="text-xs">{formatPctPoints(pos.pct_of_portfolio, 1)}</span>
                        <div className="progress-bar flex-1 max-w-[40px]">
                          <div
                            className="progress-bar-fill progress-bar-fill-accent"
                            style={{ width: `${Math.min(100, pos.pct_of_portfolio)}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="cell-mono text-xs" style={{ color: 'var(--color-bear)' }}>
                      {pos.hard_stop.toFixed(2)}
                    </td>
                    <td>
                      <div className="flex items-center gap-1">
                        <input
                          type="number" min={0.01} step="0.01"
                          aria-label={`${pos.code} 实际成交价`}
                          placeholder="实际成交价"
                          value={sellPrices[pos.code] ?? ''}
                          onChange={(e) => setSellPrices((current) => ({
                            ...current,
                            [pos.code]: e.target.value,
                          }))}
                          className="input w-28"
                        />
                        <button
                          onClick={() => {
                            setPartialTarget(partialTarget === pos.code ? null : pos.code);
                            setPartialShares('');
                          }}
                          disabled={actionLoading !== null}
                          className="btn btn-secondary btn-sm">
                          部分卖出
                        </button>
                        <button onClick={() => handleClose(pos)}
                          disabled={actionLoading === pos.code}
                          className="btn btn-danger btn-sm">
                          {actionLoading === pos.code ? <Loader2 size={11} className="animate-spin" /> : <X size={11} />} 平仓
                        </button>
                      </div>
                      {partialTarget === pos.code && (
                        <div className="flex flex-wrap items-center gap-1 mt-1.5 animate-slide-up">
                          <input
                            type="number" min={100} step={100} max={pos.shares - 100}
                            placeholder={`股数 (最多 ${pos.shares - 100})`}
                            value={partialShares}
                            onChange={(e) => setPartialShares(e.target.value)}
                            className="input w-32"
                          />
                          <button
                            onClick={() => handlePartial(pos)}
                            disabled={actionLoading === `${pos.code}-partial`}
                            className="btn btn-primary btn-sm">
                            {actionLoading === `${pos.code}-partial` ? <Loader2 size={11} className="animate-spin" /> : '确认'}
                          </button>
                          <button onClick={() => setPartialTarget(null)} className="btn btn-ghost btn-sm">取消</button>
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Position Sizer */}
      <div className="card p-5">
        <h3 className="font-semibold text-sm mb-3">仓位建议 (Kelly)</h3>
        <div className="flex gap-2 mb-3">
          <input type="text" placeholder="股票代码" value={suggestCode}
            onChange={(e) => setSuggestCode(e.target.value)}
            className="input flex-1" />
          <button onClick={handleSuggest} disabled={suggestLoading || !suggestCode.trim()} className="btn btn-primary">
            {suggestLoading ? <Loader2 size={16} className="animate-spin" /> : null} 计算
          </button>
        </div>
        {suggestResult && (
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-sm animate-slide-up">
            {[
              // suggested_pct 后端返回百分数（0-100）
              { label: '建议仓位', value: formatPctPoints(suggestResult.suggested_pct, 1) },
              { label: '建议金额', value: formatMoney(suggestResult.suggested_value) },
              // suggested_shares 为股数（非手数）
              { label: '建议股数', value: formatShares(suggestResult.suggested_shares) },
              // kelly_fraction 为小数
              { label: 'Kelly分数', value: formatPct(suggestResult.kelly_fraction, 1) },
            ].map((item) => (
              <div key={item.label}>
                <span style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{item.label}</span>
                <div className="font-semibold mt-0.5">{item.value}</div>
              </div>
            ))}
            {suggestResult.blocked && (
              <div className="col-span-full text-sm" style={{ color: 'var(--color-bear)' }}>
                ⚠ {suggestResult.block_reason}
              </div>
            )}
            <div className="col-span-full text-xs" style={{ color: 'var(--color-text-muted)' }}>
              {suggestResult.reasoning}
            </div>
          </div>
        )}
      </div>

      {/* Add Modal */}
      {showAdd && (
        <div className="fixed inset-0 z-50 flex items-center justify-center modal-backdrop animate-fade-in">
          <div className="modal-glass p-6 w-96 animate-scale-in">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-bold">新增持仓</h3>
              <button onClick={() => setShowAdd(false)} className="btn btn-ghost btn-sm">
                <X size={18} />
              </button>
            </div>
            <div className="space-y-3">
              {[
                { label: '股票代码', key: 'code', placeholder: '如 600519' },
                { label: '名称', key: 'name', placeholder: '可选' },
                { label: '入场价', key: 'entry_price', placeholder: '买入价格' },
                // shares 为股数: 1 手 = 100 股
                { label: '股数', key: 'shares', placeholder: '股数（1手=100股），如 100' },
              ].map((f) => (
                <div key={f.key}>
                  <label className="block text-xs mb-1" style={{ color: 'var(--color-text-muted)' }}>{f.label}</label>
                  <input type="text" placeholder={f.placeholder}
                    value={addForm[f.key as keyof typeof addForm]}
                    onChange={(e) => setAddForm({ ...addForm, [f.key]: e.target.value })}
                    className="input" />
                </div>
              ))}
              <button onClick={handleAdd} disabled={addLoading} className="btn btn-primary w-full justify-center">
                {addLoading ? <Loader2 size={16} className="animate-spin" /> : '确认添加'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

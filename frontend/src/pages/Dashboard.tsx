import { useEffect, useState } from 'react';
import { Link } from 'react-router';
import {
  TrendingUp, AlertTriangle, Shield, Activity,
  BarChart3, Radio, Zap, ArrowRight, Target, LineChart,
} from 'lucide-react';
import { fetchDashboardSummary } from '../api/endpoints';
import { formatPct } from '../utils/format';
import type { DashboardSummary } from '../types/api';

export function Dashboard() {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    fetchDashboardSummary()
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
      <div className="space-y-6 animate-fade-in">
        <div className="skeleton skeleton-heading w-28" />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="skeleton skeleton-card" />
          ))}
        </div>
        <div className="skeleton skeleton-card" style={{ height: 300 }} />
      </div>
    );
  }

  if (error) {
    return (
      <div className="space-y-6">
        <h1 className="text-2xl font-bold">仪表盘</h1>
        <div className="card p-10 text-center">
          <div
            className="w-14 h-14 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'rgba(245,158,11,0.15)' }}
          >
            <AlertTriangle size={28} style={{ color: 'var(--color-warning)' }} />
          </div>
          <p style={{ color: 'var(--color-text-muted)' }}>数据加载失败: {error}</p>
          <button
            onClick={() => window.location.reload()}
            className="btn btn-primary mt-4"
          >
            重试
          </button>
        </div>
      </div>
    );
  }

  const d = data!;

  const statCards = [
    {
      label: '组合净值',
      value: `¥${Math.round(d.portfolio_net_value).toLocaleString('zh-CN')}`,
      icon: BarChart3,
      // drawdown_pct 为小数（-0.05 = -5%）
      sub: d.portfolio_drawdown_pct < 0
        ? `回撤 ${formatPct(d.portfolio_drawdown_pct, 1)}`
        : '无回撤',
      warn: d.portfolio_drawdown_pct < -0.05,
      gradient: 'linear-gradient(135deg, rgba(59,130,246,0.12), rgba(99,102,241,0.08))',
    },
    {
      label: '现金余额',
      value: `¥${Math.round(d.portfolio_total_cash).toLocaleString('zh-CN')}`,
      icon: Shield,
      sub: `${d.portfolio_positions_count} 个持仓`,
      warn: false,
      gradient: 'linear-gradient(135deg, rgba(34,197,94,0.12), rgba(16,185,129,0.08))',
    },
    {
      label: '市场状态',
      value: d.regime_label,
      icon: Activity,
      sub:
        d.regime === 'bear' ? '谨慎操作' : d.regime === 'bull' ? '积极做多' : '中性观望',
      warn: d.regime === 'bear',
      gradient:
        d.regime === 'bear'
          ? 'linear-gradient(135deg, rgba(239,68,68,0.12), rgba(244,63,94,0.08))'
          : d.regime === 'bull'
            ? 'linear-gradient(135deg, rgba(34,197,94,0.12), rgba(16,185,129,0.08))'
            : 'linear-gradient(135deg, rgba(245,158,11,0.12), rgba(251,191,36,0.08))',
    },
    {
      label: '风控告警',
      value: `${d.alerts_critical + d.alerts_warning}`,
      icon: d.alerts_critical > 0 ? AlertTriangle : TrendingUp,
      sub: d.alerts_critical > 0 ? `${d.alerts_critical} 严重` : '一切正常',
      warn: d.alerts_critical > 0,
      gradient:
        d.alerts_critical > 0
          ? 'linear-gradient(135deg, rgba(239,68,68,0.15), rgba(244,63,94,0.1))'
          : 'linear-gradient(135deg, rgba(34,197,94,0.08), rgba(16,185,129,0.04))',
    },
  ];

  const quickLinks = [
    {
      to: '/screener',
      label: '选股筛选',
      desc: '运行 P0 因子模型，实时筛选沪深300最优标的',
      icon: BarChart3,
      color: 'var(--color-accent)',
      bg: 'rgba(59,130,246,0.1)',
    },
    {
      to: '/portfolio',
      label: '持仓管理',
      desc: '查看持仓明细、风控状态、仓位建议与 Kelly 优化',
      icon: Shield,
      color: 'var(--color-bull)',
      bg: 'rgba(34,197,94,0.1)',
    },
    {
      to: '/monitor',
      label: '实时监控',
      desc: 'WebSocket 实时价格推送 + 风控指标异动告警',
      icon: Radio,
      color: '#a78bfa',
      bg: 'rgba(167,139,250,0.1)',
    },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold" style={{ color: 'var(--color-text)' }}>仪表盘</h1>
          <p className="text-sm mt-0.5" style={{ color: 'var(--color-text-secondary)' }}>
            最后更新: {d.last_update || '—'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={`px-3 py-1 rounded-full text-xs font-medium ${
              d.model_ic_health === 'HEALTHY'
                ? 'badge badge-bull'
                : d.model_ic_health === 'WEAKENING'
                  ? 'badge badge-warn'
                  : 'badge badge-bear'
            }`}
          >
            IC {d.model_ic?.toFixed(3) ?? 'N/A'} · {d.model_ic_health}
          </span>
        </div>
      </div>

      {/* ─── Stat Cards ─── */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {statCards.map((c, i) => (
          <div
            key={i}
            className={`card p-5 transition-all duration-300 ${
              c.warn ? 'animate-border-pulse' : ''
            }`}
            style={{
              background: `${c.gradient}, var(--color-surface)`,
              borderColor: c.warn ? 'rgba(239,68,68,0.4)' : 'var(--color-border)',
            }}
          >
            <div className="flex items-center justify-between mb-3">
              <span style={{ color: 'var(--color-text-secondary)', fontSize: '12px', fontWeight: 500 }}>
                {c.label}
              </span>
              <c.icon
                size={18}
                style={{
                  color: c.warn ? 'var(--color-warning)' : 'var(--color-accent)',
                }}
              />
            </div>
            <div className="text-2xl font-bold mb-1" style={{ fontFamily: 'var(--font-mono)' }}>
              {c.value}
            </div>
            <div
              style={{
                color: c.warn ? 'var(--color-warning)' : 'var(--color-text-muted)',
                fontSize: '12px',
              }}
            >
              {c.sub}
            </div>
          </div>
        ))}
      </div>

      {/* ─── Chart + Quick Links ─── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Portfolio History — 后端暂无历史净值序列，显示明确空状态（不使用模拟数据） */}
        <div className="lg:col-span-2 card-glass-accent p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="font-semibold text-sm" style={{ color: 'var(--color-text)' }}>
                组合净值走势
              </h3>
              <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
                历史净值序列（数据源暂未提供）
              </p>
            </div>
          </div>
          <div className="flex flex-col items-center justify-center py-16 text-center">
            <div className="w-14 h-14 rounded-full flex items-center justify-center mb-4"
              style={{ background: 'var(--color-surface-hover)' }}>
              <LineChart size={26} style={{ color: 'var(--color-text-muted)' }} />
            </div>
            <p style={{ color: 'var(--color-text-secondary)', fontSize: '13px' }}>暂无净值历史数据</p>
            <p className="text-xs mt-1.5" style={{ color: 'var(--color-text-muted)', maxWidth: '360px', lineHeight: 1.6 }}>
              当前后端仅提供持仓快照，未提供逐日净值序列。启用每日状态落盘后可在此展示真实历史净值曲线。
            </p>
          </div>
        </div>

        {/* Quick Links */}
        <div className="space-y-3">
          <h3 className="font-semibold text-sm px-1" style={{ color: 'var(--color-text)' }}>
            快速操作
          </h3>
          {quickLinks.map((item, i) => (
            <Link
              key={i}
              to={item.to}
              className="card-glass-light p-4 flex gap-4 transition-all duration-300 hover:opacity-90 group"
            >
              <div
                className="w-10 h-10 rounded-lg flex items-center justify-center flex-shrink-0 transition-transform duration-300 group-hover:scale-110"
                style={{ background: item.bg }}
              >
                <item.icon size={20} style={{ color: item.color }} />
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-1.5">
                  <h4 className="font-medium text-sm" style={{ color: 'var(--color-text)' }}>
                    {item.label}
                  </h4>
                  <ArrowRight
                    size={12}
                    className="transition-transform duration-300 group-hover:translate-x-1"
                    style={{ color: 'var(--color-text-muted)' }}
                  />
                </div>
                <p className="text-xs mt-0.5 leading-relaxed" style={{ color: 'var(--color-text-muted)' }}>
                  {item.desc}
                </p>
              </div>
            </Link>
          ))}

          {/* Model Status */}
          <div className="card-glass-light p-4">
            <div className="flex items-center gap-2 mb-2">
              <Target size={14} style={{ color: 'var(--color-accent)' }} />
              <span className="text-xs font-medium" style={{ color: 'var(--color-text-secondary)' }}>
                模型状态
              </span>
            </div>
            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span style={{ color: 'var(--color-text-muted)' }}>最近训练</span>
                <span style={{ color: 'var(--color-text-secondary)' }}>
                  {d.model_last_trained || 'N/A'}
                </span>
              </div>
              <div className="flex justify-between text-xs">
                <span style={{ color: 'var(--color-text-muted)' }}>Rank IC</span>
                <span
                  className="font-mono"
                  style={{
                    color: (d.model_ic ?? 0) > 0 ? 'var(--color-bull)' : 'var(--color-bear)',
                  }}
                >
                  {d.model_ic?.toFixed(4) ?? 'N/A'}
                </span>
              </div>
              <div className="flex justify-between text-xs">
                <span style={{ color: 'var(--color-text-muted)' }}>IC 健康度</span>
                <span
                  style={{
                    color:
                      d.model_ic_health === 'HEALTHY'
                        ? 'var(--color-bull)'
                        : d.model_ic_health === 'WEAKENING'
                          ? 'var(--color-warning)'
                          : 'var(--color-bear)',
                  }}
                >
                  {d.model_ic_health}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* ─── Circuit Breaker Warning ─── */}
      {d.portfolio_circuit_breaker && (
        <div
          className="flex items-center gap-3 rounded-xl p-4 animate-border-pulse"
          style={{
            background: 'rgba(239,68,68,0.08)',
            border: '1px solid rgba(239,68,68,0.35)',
          }}
        >
          <div
            className="w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0"
            style={{ background: 'rgba(239,68,68,0.2)' }}
          >
            <AlertTriangle size={16} style={{ color: 'var(--color-bear)' }} />
          </div>
          <div>
            <div className="font-semibold text-sm" style={{ color: 'var(--color-bear)' }}>
              熔断生效
            </div>
            <div className="text-xs" style={{ color: 'var(--color-text-muted)' }}>
              暂停所有新开仓操作。风控规则已触发，请检查持仓回撤和风险敞口。
            </div>
          </div>
          <Link
            to="/portfolio"
            className="btn btn-danger btn-sm ml-auto"
          >
            查看详情
          </Link>
        </div>
      )}

      {/* ─── Bottom row: alert summary ─── */}
      {(d.alerts_critical > 0 || d.alerts_warning > 0) && (
        <div
          className="card p-4 flex items-center gap-4"
          style={{
            background: `linear-gradient(135deg, rgba(239,68,68,0.06), rgba(245,158,11,0.04)), var(--color-surface)`,
          }}
        >
          <div className="flex items-center gap-2">
            <AlertTriangle size={16} style={{ color: 'var(--color-warning)' }} />
            <span className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
              近期告警
            </span>
          </div>
          <div className="flex gap-3 text-xs">
            <span className="badge badge-bear">{d.alerts_critical} 严重</span>
            <span className="badge badge-warn">{d.alerts_warning} 警告</span>
            <span className="badge badge-bull">{d.alerts_ok} 正常</span>
          </div>
          <Link
            to="/monitor"
            className="btn btn-ghost btn-sm ml-auto"
            style={{ fontSize: '12px' }}
          >
            <Zap size={12} /> 查看监控
          </Link>
        </div>
      )}
    </div>
  );
}

import { useEffect, useMemo, useState } from 'react';
import { Radio, AlertTriangle } from 'lucide-react';
import { wsClient } from '../api/websocket';
import { fetchMonitorAlerts, fetchPortfolioStatus } from '../api/endpoints';
import { formatPct, formatMoney } from '../utils/format';
import type { AlertItem } from '../types/api';

interface LivePrice {
  price: number;
  change_pct: number;
  time: string;
  name?: string;
}

export function LiveMonitor() {
  const [connected, setConnected] = useState(false);
  const [prices, setPrices] = useState<Record<string, LivePrice>>({});
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let disposed = false;
    wsClient.connect();

    const unsubConn = wsClient.onConnection(setConnected);
    const unsubPrice = wsClient.onMessage('price_update', (msg: unknown) => {
      const m = msg as { data?: Record<string, LivePrice> };
      if (m.data) setPrices((prev) => ({ ...prev, ...m.data }));
    });
    const unsubAlert = wsClient.onMessage('alert', (msg: unknown) => {
      const m = msg as { data?: AlertItem };
      if (m.data) {
        setAlerts((prev) => {
          const next = [m.data!, ...prev].slice(0, 50);
          // 同代码去重，保留最新
          return next.filter((a, i) => next.findIndex((x) => x.code === a.code) === i);
        });
      }
    });

    // 订阅时附带持仓/告警股票代码，让后端推送对应实时价格
    const loadCodesAndSubscribe = async () => {
      const codes = new Set<string>();
      try {
        const [alertsRes, portfolioRes] = await Promise.allSettled([
          fetchMonitorAlerts(),
          fetchPortfolioStatus(),
        ]);
        if (alertsRes.status === 'fulfilled') {
          for (const a of alertsRes.value.alerts) {
            if (a.code) codes.add(a.code);
          }
          if (!disposed) {
            setAlerts(alertsRes.value.alerts);
          }
        }
        if (portfolioRes.status === 'fulfilled') {
          for (const p of portfolioRes.value.positions) {
            if (p.code) codes.add(p.code);
          }
        }
      } catch { /* 静默: 订阅仍会建立 */ }
      if (disposed) return;
      wsClient.subscribe(['prices', 'alerts'], codes.size > 0 ? [...codes] : undefined);
      setLoading(false);
    };
    void loadCodesAndSubscribe();

    return () => {
      disposed = true;
      unsubConn();
      unsubPrice();
      unsubAlert();
      wsClient.unsubscribe(['prices', 'alerts']);
    };
  }, []);

  // 告警汇总直接从最新告警列表推导 — 新推送的告警会同步更新汇总
  const alertSummary = useMemo(() => {
    let critical = 0;
    let warning = 0;
    let ok = 0;
    for (const a of alerts) {
      if (a.level === 'critical') critical++;
      else if (a.level === 'warning') warning++;
      else ok++;
    }
    return { critical, warning, ok };
  }, [alerts]);

  const formatPctCell = (v: number | null | undefined) => {
    if (v == null) return null;
    const color = v > 0 ? 'var(--color-bull)' : v < 0 ? 'var(--color-bear)' : undefined;
    return <span className="font-mono" style={{ color }}>{formatPct(v, 2)}</span>;
  };

  const priceEntries = Object.entries(prices);

  return (
    <div className="space-y-5 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">实时监控</h1>
          <p className="text-xs mt-0.5" style={{ color: 'var(--color-text-muted)' }}>
            WebSocket 实时行情推送 + 风控指标异动监测
          </p>
        </div>
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium"
          style={{
            background: connected ? 'rgba(34,197,94,0.08)' : 'rgba(239,68,68,0.08)',
            color: connected ? 'var(--color-bull)' : 'var(--color-bear)',
            border: `1px solid ${connected ? 'rgba(34,197,94,0.2)' : 'rgba(239,68,68,0.2)'}`,
          }}>
          <span className={`status-dot ${connected ? 'status-dot-live' : 'status-dot-offline'}`} />
          {connected ? '已连接' : '未连接'}
        </div>
      </div>

      {/* Alert Summary — 随告警列表实时更新 */}
      <div className="grid grid-cols-3 gap-3">
        {[
          { label: '严重', value: alertSummary.critical, color: 'var(--color-bear)', bg: 'rgba(239,68,68,0.06)' },
          { label: '警告', value: alertSummary.warning, color: 'var(--color-warning)', bg: 'rgba(245,158,11,0.06)' },
          { label: '正常', value: alertSummary.ok, color: 'var(--color-bull)', bg: 'rgba(34,197,94,0.06)' },
        ].map((c) => (
          <div key={c.label} className="card p-4 text-center" style={{ background: c.bg }}>
            <div className="text-2xl font-bold font-mono" style={{ color: c.color }}>{c.value}</div>
            <div style={{ color: 'var(--color-text-muted)', fontSize: '11px' }}>{c.label}</div>
          </div>
        ))}
      </div>

      {/* Live Prices */}
      {priceEntries.length > 0 && (
        <div className="card-glass-accent overflow-hidden animate-slide-up">
          <div className="px-4 py-3 font-semibold text-sm" style={{ borderBottom: '1px solid var(--color-border)' }}>
            <div className="flex items-center gap-2">
              <span className="status-dot status-dot-live" />
              实时价格
            </div>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3 p-4">
            {priceEntries.map(([code, info]) => (
              <div
                key={code}
                className="rounded-lg p-3 transition-all duration-200"
                style={{
                  background: info.change_pct >= 0
                    ? 'linear-gradient(135deg, rgba(34,197,94,0.06), transparent)'
                    : 'linear-gradient(135deg, rgba(239,68,68,0.06), transparent)',
                  border: `1px solid ${info.change_pct >= 0 ? 'rgba(34,197,94,0.15)' : 'rgba(239,68,68,0.15)'}`,
                }}
              >
                <div className="flex items-center justify-between mb-1">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="font-mono font-semibold text-xs">{code}</span>
                    {info.name && (
                      <span className="text-xs truncate" style={{ color: 'var(--color-text-muted)' }}>{info.name}</span>
                    )}
                  </div>
                  <span className="text-xs" style={{ color: 'var(--color-text-muted)' }}>{info.time?.slice(-8)}</span>
                </div>
                <div className="text-lg font-bold font-mono">{formatMoney(info.price)}</div>
                <div className="text-xs mt-0.5">{formatPctCell(info.change_pct)}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Alerts */}
      {alerts.length > 0 && (
        <div className="card-glass overflow-hidden">
          <div className="px-4 py-3 font-semibold text-sm" style={{ borderBottom: '1px solid var(--color-border)' }}>
            风控告警 ({alerts.length})
          </div>
          <div className="divide-y" style={{ borderColor: 'var(--color-border)' }}>
            {alerts.map((a, i) => (
              <div
                key={`${a.code}-${i}`}
                className="px-4 py-3 flex items-center gap-3"
                style={{
                  borderLeft: `3px solid ${
                    a.level === 'critical' ? 'var(--color-bear)'
                      : a.level === 'warning' ? 'var(--color-warning)'
                        : 'var(--color-bull)'
                  }`,
                  background: a.level === 'critical' ? 'rgba(239,68,68,0.04)' : 'transparent',
                }}
              >
                <AlertTriangle size={16} style={{
                  color: a.level === 'critical' ? 'var(--color-bear)'
                    : a.level === 'warning' ? 'var(--color-warning)' : 'var(--color-bull)',
                }} />
                <span className="font-mono font-medium text-sm">{a.code}</span>
                <span className="text-sm">{a.name || a.code}</span>
                <span className="font-mono text-sm">{formatMoney(a.price)}</span>
                <span className="text-xs flex-1" style={{ color: 'var(--color-text-muted)' }}>{a.messages?.join('; ')}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Empty */}
      {!loading && priceEntries.length === 0 && alerts.length === 0 && (
        <div className="card p-16 text-center">
          <div className="w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4"
            style={{ background: 'var(--color-surface-hover)' }}>
            <Radio size={28} style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <p style={{ color: 'var(--color-text-secondary)' }}>暂无实时数据</p>
          <p className="text-xs mt-1.5" style={{ color: 'var(--color-text-muted)' }}>
            WebSocket 连接已建立，等待数据推送...
          </p>
        </div>
      )}
    </div>
  );
}

import { NavLink } from 'react-router';
import {
  LayoutDashboard, BarChart3, PieChart, Shield, Activity,
  GitBranch, Radio, BookOpen, Calendar, Bot, Database,
  ChevronLeft, ChevronRight, TrendingUp,
} from 'lucide-react';

const NAV_ITEMS = [
  { to: '/', icon: LayoutDashboard, label: '仪表盘' },
  { to: '/screener', icon: BarChart3, label: '选股' },
  { to: '/factors', icon: PieChart, label: '因子分析' },
  { to: '/portfolio', icon: Shield, label: '持仓风控' },
  { to: '/validation', icon: Activity, label: '回测验证' },
  { to: '/pipeline', icon: GitBranch, label: '分级管线' },
  { to: '/monitor', icon: Radio, label: '实时监控' },
  { to: '/journal', icon: BookOpen, label: '决策日志' },
  { to: '/daily', icon: Calendar, label: '日度决策' },
  { to: '/agents', icon: Bot, label: 'LLM分析' },
  { to: '/data', icon: Database, label: '数据管理' },
];

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
}

export function Sidebar({ collapsed, onToggle }: SidebarProps) {
  const navLinkClasses = (isActive: boolean) => {
    const base =
      'flex items-center gap-3 px-3 py-2.5 my-0.5 rounded-lg text-sm transition-all duration-200 relative';
    const active = isActive ? 'font-medium' : '';
    return `${base} ${active}`;
  };

  return (
    <aside
      className={`flex-shrink-0 flex flex-col transition-all duration-300 ease-out relative z-10 ${
        collapsed ? 'w-16' : 'w-56'
      }`}
      style={{
        background: 'var(--glass-bg-strong)',
        backdropFilter: 'blur(32px) saturate(160%)',
        WebkitBackdropFilter: 'blur(32px) saturate(160%)',
        borderRight: '1px solid var(--glass-border-strong)',
        boxShadow: '4px 0 32px rgba(0,0,0,0.3), inset -1px 0 0 rgba(255,255,255,0.03)',
      }}
    >
      {/* Logo */}
      <div
        className="h-14 flex items-center gap-2.5 px-3"
        style={{ borderBottom: '1px solid var(--glass-border)' }}
      >
        <div
          className="flex-shrink-0 w-8 h-8 rounded-lg flex items-center justify-center"
          style={{
            background: 'var(--gradient-accent)',
            boxShadow: '0 4px 12px rgba(59,130,246,0.35)',
          }}
        >
          <TrendingUp size={17} style={{ color: '#fff' }} />
        </div>
        {!collapsed && (
          <div className="overflow-hidden">
            <div className="font-bold text-sm leading-tight" style={{ color: 'var(--color-text)' }}>
              AlphaQuant
            </div>
            <div className="text-xs leading-tight" style={{ color: 'var(--color-text-muted)' }}>
              量化交易系统
            </div>
          </div>
        )}
      </div>

      {/* Toggle */}
      <button
        onClick={onToggle}
        className="mx-auto mt-2 p-1.5 rounded-lg transition-all duration-200 hover:opacity-70"
        style={{
          color: 'var(--color-text-muted)',
          background: 'rgba(255,255,255,0.03)',
        }}
        title={collapsed ? '展开菜单' : '收起菜单'}
      >
        {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
      </button>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto py-2 px-1.5">
        {NAV_ITEMS.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) => navLinkClasses(isActive)}
            style={({ isActive }) => ({
              background: isActive
                ? 'linear-gradient(135deg, rgba(59,130,246,0.18), rgba(99,102,241,0.10))'
                : 'transparent',
              color: isActive ? 'var(--color-text)' : 'var(--color-text-secondary)',
              borderLeft: isActive ? '3px solid var(--color-accent)' : '3px solid transparent',
              backdropFilter: isActive ? 'blur(8px)' : 'none',
              boxShadow: isActive ? '0 0 16px rgba(59,130,246,0.08)' : 'none',
            })}
            title={collapsed ? label : undefined}
          >
            <Icon size={18} className="flex-shrink-0" />
            {!collapsed && <span className="truncate">{label}</span>}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      <div
        style={{
          borderTop: '1px solid var(--glass-border)',
          background: 'rgba(255,255,255,0.01)',
        }}
      >
        {!collapsed ? (
          <div className="px-4 py-3 space-y-2">
            <div className="flex items-center gap-3">
              <div
                className="w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold"
                style={{
                  background: 'var(--gradient-accent)',
                  color: '#fff',
                  boxShadow: '0 2px 8px rgba(59,130,246,0.3)',
                }}
              >
                Q
              </div>
              <div className="flex-1 min-w-0">
                <div className="text-xs font-medium truncate" style={{ color: 'var(--color-text)' }}>
                  Quant Team
                </div>
                <div className="text-xs" style={{ color: 'var(--color-text-muted)' }}>
                  v1.0
                </div>
              </div>
              <span className="status-dot status-dot-live flex-shrink-0" />
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center py-3 gap-2">
            <div
              className="w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold"
              style={{
                background: 'var(--gradient-accent)',
                color: '#fff',
                boxShadow: '0 2px 8px rgba(59,130,246,0.3)',
              }}
            >
              Q
            </div>
            <span className="status-dot status-dot-live" title="系统运行中" />
          </div>
        )}
      </div>
    </aside>
  );
}

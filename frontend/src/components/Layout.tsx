import { useState, useEffect, type ReactNode } from 'react';
import { useLocation } from 'react-router';
import { Sidebar } from './Sidebar';

export function Layout({ children }: { children: ReactNode }) {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const location = useLocation();

  // Scroll to top on route change
  useEffect(() => {
    const main = document.getElementById('main-content');
    if (main) main.scrollTop = 0;
  }, [location.pathname]);

  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggle={() => setSidebarCollapsed((v) => !v)}
      />
      <main
        id="main-content"
        className="flex-1 overflow-y-auto"
        style={{ background: 'var(--color-bg)' }}
      >
        <div className="p-6 max-w-[1400px] mx-auto" key={location.pathname}>
          <div className="page-enter">{children}</div>
        </div>
      </main>
    </div>
  );
}

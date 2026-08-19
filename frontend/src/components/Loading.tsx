import { Loader2 } from 'lucide-react';

export function Loading({ text = '加载中...' }: { text?: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-20 animate-fade-in">
      <Loader2
        size={32}
        className="animate-spin mb-4"
        style={{ color: 'var(--color-accent)' }}
      />
      <p style={{ color: 'var(--color-text-muted)' }}>{text}</p>
    </div>
  );
}

/** Skeleton loading card — mimics a stat card */
export function SkeletonCard() {
  return (
    <div className="card p-5 space-y-3">
      <div className="skeleton skeleton-text w-16" />
      <div className="skeleton skeleton-heading w-32" />
      <div className="skeleton skeleton-text w-24" />
    </div>
  );
}

/** Skeleton loading table — mimics table rows */
export function SkeletonTable({ rows = 8, cols = 6 }: { rows?: number; cols?: number }) {
  return (
    <div className="card p-4 space-y-0 overflow-hidden animate-fade-in">
      {/* Header */}
      <div className="flex gap-4 mb-3 px-2">
        {Array.from({ length: cols }).map((_, i) => (
          <div key={i} className="skeleton h-3 flex-1" />
        ))}
      </div>
      <div style={{ borderTop: '1px solid var(--color-border)' }} />
      {/* Rows */}
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i}>
          <div className="flex gap-4 py-3 px-2">
            {Array.from({ length: cols }).map((_, j) => (
              <div key={j} className="skeleton h-3 flex-1" />
            ))}
          </div>
          <div style={{ borderTop: '1px solid var(--color-border)' }} />
        </div>
      ))}
    </div>
  );
}

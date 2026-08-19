import { type ReactNode } from 'react';
import { Inbox } from 'lucide-react';

interface Props {
  icon?: ReactNode;
  title?: string;
  description?: string;
  action?: ReactNode;
}

export function EmptyState({
  icon,
  title = '暂无数据',
  description,
  action,
}: Props) {
  return (
    <div className="flex flex-col items-center justify-center py-20 text-center animate-fade-in">
      <div
        className="w-20 h-20 rounded-full flex items-center justify-center mb-5"
        style={{ background: 'var(--color-surface-hover)' }}
      >
        {icon || (
          <Inbox size={36} style={{ color: 'var(--color-text-muted)' }} />
        )}
      </div>
      <h3
        className="text-base font-semibold mb-1.5"
        style={{ color: 'var(--color-text)' }}
      >
        {title}
      </h3>
      {description && (
        <p
          className="text-sm max-w-sm leading-relaxed mb-5"
          style={{ color: 'var(--color-text-muted)' }}
        >
          {description}
        </p>
      )}
      {action}
    </div>
  );
}

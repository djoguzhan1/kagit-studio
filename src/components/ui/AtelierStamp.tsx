import type { ReactNode } from 'react';

export type AtelierStampTone = 'ink' | 'vermilion' | 'sketch' | 'ok' | 'warn';

export interface AtelierStampProps {
  tone?: AtelierStampTone;
  className?: string;
  children: ReactNode;
}

const TONE_CLASSES: Record<AtelierStampTone, string> = {
  ink: 'bg-subtle text-ink-muted border-line',
  vermilion: 'bg-accent-vermilion/10 text-ink-primary border-accent-vermilion/55',
  sketch: 'bg-accent-sketch/15 text-ink-primary border-accent-sketch/55',
  ok: 'stamp-ok bg-status-ok/10 text-ink-primary border-status-ok/55',
  warn: 'stamp-warn bg-status-warn/10 text-ink-primary border-status-warn/55',
};

const DOT_CLASSES: Record<AtelierStampTone, string> = {
  ink: 'bg-ink-muted',
  vermilion: 'bg-accent-vermilion',
  sketch: 'bg-accent-sketch',
  ok: 'bg-status-ok',
  warn: 'bg-status-warn',
};

/**
 * Understated 1px-framed editorial studio stamp (always >= 12px mono).
 * Used for concise honesty labels like "Birebir Senin Çizgin", "%0 AI Sahne", or "X-Ray".
 */
export function AtelierStamp({ tone = 'ink', className = '', children }: AtelierStampProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-xs font-medium leading-none tracking-tight ${TONE_CLASSES[tone]} ${className}`.trim()}
    >
      <span
        className={`h-1.5 w-1.5 shrink-0 rounded-full ${DOT_CLASSES[tone]}`}
        aria-hidden="true"
      />
      {children}
    </span>
  );
}

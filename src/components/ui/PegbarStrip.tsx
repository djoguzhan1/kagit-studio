export interface PegbarStripProps {
  align?: 'center' | 'start';
  className?: string;
}

/**
 * Subtle decorative ACME animation pegbar hole mark (○ ▬ ○) at opacity 0.25.
 * Purely ornamental and hidden from assistive technology.
 */
export function PegbarStrip({ align = 'center', className = '' }: PegbarStripProps) {
  return (
    <div
      data-pegbar="true"
      aria-hidden="true"
      className={`flex items-center pointer-events-none select-none opacity-30 text-ink-primary ${
        align === 'center' ? 'justify-center' : 'justify-start'
      } ${className}`.trim()}
    >
      <svg width="72" height="10" viewBox="0 0 72 10" fill="none">
        <circle cx="9" cy="5" r="3" stroke="currentColor" strokeWidth="1.2" />
        <rect x="24" y="2.2" width="24" height="5.6" rx="2.8" stroke="currentColor" strokeWidth="1.2" />
        <circle cx="63" cy="5" r="3" stroke="currentColor" strokeWidth="1.2" />
      </svg>
    </div>
  );
}

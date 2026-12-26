import { useId } from 'react';

/**
 * Inktrope Brand Emblem:
 * Flat editorial paper sheet with left ACME pegbar perforations and a crisp
 * vermilion origami motion dart. Bound to atelier CSS tokens so both Light Paper
 * and Dark Cinema themes remain balanced. Uses `useId()` to prevent gradient collisions.
 */
export function BrandEmblem({ className = 'w-9 h-9' }: { className?: string }) {
  const rawId = useId().replace(/:/g, '');
  const gradId = `inktropeSheetGrad_${rawId}`;

  return (
    <div
      className={`brand-emblem relative rounded-xl bg-paper border border-line flex items-center justify-center overflow-hidden shrink-0 ${className}`.trim()}
      aria-hidden="true"
    >
      <svg viewBox="0 0 40 40" className="w-full h-full">
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" style={{ stopColor: 'var(--bg-paper)' }} />
            <stop offset="100%" style={{ stopColor: 'var(--bg-subtle)' }} />
          </linearGradient>
        </defs>
        <rect width="40" height="40" fill={`url(#${gradId})`} />

        {/* Left binding margin & vertical animation pegbar holes */}
        <line
          x1="9.5"
          y1="0"
          x2="9.5"
          y2="40"
          style={{ stroke: 'var(--border-ink)' }}
          strokeWidth="1"
          strokeDasharray="2 2"
        />
        <circle cx="5" cy="11" r="1.6" style={{ fill: 'var(--ink-primary)' }} />
        <rect x="3.5" y="17.5" width="3" height="5.5" rx="1.5" style={{ fill: 'var(--ink-primary)' }} />
        <circle cx="5" cy="29.5" r="1.6" style={{ fill: 'var(--ink-primary)' }} />

        {/* Subtle folded top-right sheet corner */}
        <path
          className="brand-emblem-curl"
          d="M29 0 L40 11 L31.5 11 C30 11 29 10 29 8.5 Z"
          style={{ fill: 'var(--bg-subtle)', stroke: 'var(--border-ink)' }}
          strokeWidth="0.8"
        />

        {/* Vermilion motion trail & crisp origami dart */}
        <path
          className="brand-emblem-trail"
          d="M12.5 29 C16 27.5, 20 23.5, 24.5 18.5"
          style={{ stroke: 'var(--accent-vermilion)' }}
          strokeWidth="2.8"
          strokeLinecap="round"
          fill="none"
        />
        <path
          d="M32.5 12.5 L20.5 16.2 L25 19.3 L27.8 24 Z"
          style={{ fill: 'var(--accent-vermilion)', stroke: 'var(--ink-primary)' }}
          strokeWidth="1.2"
          strokeLinejoin="round"
        />
        <path
          d="M32.5 12.5 L25 19.3"
          style={{ stroke: 'var(--bg-paper)' }}
          strokeWidth="1"
          strokeLinecap="round"
        />
      </svg>
    </div>
  );
}

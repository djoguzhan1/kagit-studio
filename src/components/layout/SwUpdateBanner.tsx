import { RefreshCw, X } from 'lucide-react';
import { useT } from '../../i18n/translations';
import { AtelierButton } from '../ui/AtelierButton';

export interface SwUpdateBannerProps {
  reloading: boolean;
  onReload: () => void;
  onDismiss: () => void;
}

/**
 * Top-flow update notice strip (`shrink-0`, never fixed to the bottom viewport edge).
 * Guarantees primary actions and timelines at the bottom are never obstructed on mobile or desktop.
 */
export function SwUpdateBanner({ reloading, onReload, onDismiss }: SwUpdateBannerProps) {
  const t = useT();

  return (
    <div
      role="status"
      aria-live="polite"
      className="z-20 shrink-0 w-full border-b border-[var(--glass-border)] bg-subtle px-3 py-2 sm:px-5"
    >
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2.5">
        <p className="min-w-0 flex-1 text-xs font-semibold leading-snug text-ink-primary">
          {t('swUpdateReadyToast')}
        </p>

        <div className="flex shrink-0 items-center gap-2">
          <AtelierButton
            variant="primary"
            size="sm"
            disabled={reloading}
            onClick={onReload}
          >
            <RefreshCw
              className={`h-3.5 w-3.5 shrink-0 ${reloading ? 'animate-spin' : ''}`.trim()}
              aria-hidden="true"
            />
            <span>{t('swUpdateReloadBtn')}</span>
          </AtelierButton>

          <AtelierButton
            variant="ghost"
            size="sm"
            iconOnly
            onClick={onDismiss}
            aria-label={t('swUpdateDismissAria')}
            title={t('swUpdateDismissAria')}
          >
            <X className="h-4 w-4 shrink-0" aria-hidden="true" />
          </AtelierButton>
        </div>
      </div>
    </div>
  );
}

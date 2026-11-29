import { useEffect, useState } from 'react';
import { AlertTriangle, Download, FileWarning, RefreshCw, X } from 'lucide-react';
import type { StorageHealthSnapshot, StudioLocale } from '../../types/studio';
import { translate, translateFmt } from '../../i18n/translations';
import { KeycapButton } from './KeycapButton';

export interface StorageHealthBannerProps {
  health: StorageHealthSnapshot;
  locale: StudioLocale;
  onDownloadEmergencyBackup: () => void | Promise<void>;
  onRetrySave?: () => void | Promise<void>;
  onExportQuarantine?: () => void | Promise<void>;
  onDismiss?: () => void;
  className?: string;
}

/**
 * Pure props-driven hardware alert banner (`studio-ui-kit`, Rank 2 — zero `useStudioStore` imports).
 * Alerts artists in plain, non-technical language whenever local browser storage enters
 * `memory-fallback` / `quota-exceeded` protection or isolates damaged notebook entries.
 */
export function StorageHealthBanner({
  health,
  locale,
  onDownloadEmergencyBackup,
  onRetrySave,
  onExportQuarantine,
  onDismiss,
  className = '',
}: StorageHealthBannerProps) {
  const [downloading, setDownloading] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [dismissedQuarantineStamp, setDismissedQuarantineStamp] = useState<string | null>(null);

  useEffect(() => {
    if (health.mode === 'memory-fallback' || health.unsavedRamMirrorActive) {
      setDismissedQuarantineStamp(null);
    }
  }, [health.mode, health.unsavedRamMirrorActive, health.updatedAt]);

  const isQuotaIssue = health.reason === 'quota-exceeded';
  const hasActiveStorageFallback =
    health.mode === 'memory-fallback' ||
    Boolean(health.unsavedRamMirrorActive) ||
    isQuotaIssue ||
    health.reason === 'security-restricted' ||
    health.reason === 'idb-unavailable' ||
    health.reason === 'idb-corrupt' ||
    health.reason === 'write-failed';

  const hasQuarantine = health.quarantinedCount > 0;
  const quarantineStamp = `${health.scope}:${health.quarantinedCount}`;
  const quarantineVisible = hasQuarantine && dismissedQuarantineStamp !== quarantineStamp;

  if (!hasActiveStorageFallback && !quarantineVisible) {
    return null;
  }

  const primaryTitle = hasActiveStorageFallback
    ? translate(locale, isQuotaIssue ? 'storageQuotaExceededTitle' : 'storageMemoryFallbackTitle')
    : translateFmt(locale, 'storageQuarantineNotice', { count: health.quarantinedCount });

  const primaryDesc = hasActiveStorageFallback
    ? translate(locale, isQuotaIssue ? 'storageQuotaExceededDesc' : 'storageMemoryFallbackDesc')
    : null;

  const secondaryQuarantineText =
    hasActiveStorageFallback && quarantineVisible
      ? translateFmt(locale, 'storageQuarantineNotice', { count: health.quarantinedCount })
      : null;

  const canDismiss = Boolean(onDismiss) || (!hasActiveStorageFallback && quarantineVisible);

  const handleBackupClick = async () => {
    if (downloading) return;
    setDownloading(true);
    try {
      await onDownloadEmergencyBackup();
    } finally {
      setDownloading(false);
    }
  };

  const handleRetryClick = async () => {
    if (!onRetrySave || retrying) return;
    setRetrying(true);
    try {
      await onRetrySave();
    } finally {
      setRetrying(false);
    }
  };

  const handleDismiss = () => {
    if (!hasActiveStorageFallback && quarantineVisible) {
      setDismissedQuarantineStamp(quarantineStamp);
    }
    onDismiss?.();
  };

  return (
    <div
      role="alert"
      aria-live="assertive"
      data-storage-mode={health.mode}
      data-storage-reason={health.reason ?? 'healthy'}
      className={`w-full border-b border-amber-500/45 bg-amber-950/90 text-amber-50 px-3 py-2 shadow-md backdrop-blur-sm z-[75] ${className}`.trim()}
    >
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2.5">
        <div className="flex min-w-0 flex-1 items-start gap-2.5">
          <span
            className="mt-0.5 inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-amber-500/20 text-amber-300"
            aria-hidden="true"
          >
            {hasActiveStorageFallback ? (
              <AlertTriangle className="h-4 w-4" />
            ) : (
              <FileWarning className="h-4 w-4" />
            )}
          </span>
          <div className="min-w-0 flex-1">
            <p className="text-xs font-bold leading-snug text-amber-100">{primaryTitle}</p>
            {primaryDesc && (
              <p className="mt-0.5 text-[11px] leading-relaxed text-amber-200/90">{primaryDesc}</p>
            )}
            {secondaryQuarantineText && (
              <p className="mt-0.5 text-[11px] font-medium leading-snug text-amber-300">
                {secondaryQuarantineText}
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <KeycapButton
            size="sm"
            variant="brass"
            disabled={downloading}
            onClick={() => void handleBackupClick()}
          >
            <Download className="mr-1.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{translate(locale, 'storageDownloadBackupBtn')}</span>
          </KeycapButton>

          {hasActiveStorageFallback && onRetrySave && (
            <KeycapButton
              size="sm"
              variant="ivory"
              disabled={retrying}
              onClick={() => void handleRetryClick()}
            >
              <RefreshCw
                className={`mr-1.5 h-3.5 w-3.5 shrink-0 ${retrying ? 'animate-spin' : ''}`.trim()}
                aria-hidden="true"
              />
              <span>{translate(locale, 'storageRetrySaveBtn')}</span>
            </KeycapButton>
          )}

          {quarantineVisible && onExportQuarantine && (
            <KeycapButton
              size="sm"
              variant="graphite"
              onClick={() => void onExportQuarantine()}
            >
              <span>{translate(locale, 'storageQuarantineExportBtn')}</span>
            </KeycapButton>
          )}

          {canDismiss && !health.unsavedRamMirrorActive && (
            <button
              type="button"
              onClick={handleDismiss}
              aria-label={translate(locale, 'storageDismissBannerBtn')}
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
            >
              <X className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">{translate(locale, 'storageDismissBannerBtn')}</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export default StorageHealthBanner;

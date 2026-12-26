import { useEffect, useState } from 'react';
import { AlertTriangle, Download, FileWarning, RefreshCw, X } from 'lucide-react';
import type { StorageHealthSnapshot, StudioLocale } from '../../types/studio';
import { translate, translateFmt } from '../../i18n/translations';
import { AtelierButton } from './AtelierButton';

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
 * Pure props-driven top-flow alert strip (`shrink-0`, never fixed to bottom).
 * Alerts artists in plain language when local browser storage enters temporary
 * protection mode, reaches capacity, or isolates damaged entries.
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
      className={`z-20 shrink-0 w-full border-b border-status-warn/40 bg-status-warn/10 px-3 py-2.5 text-ink-primary sm:px-5 ${className}`.trim()}
    >
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2.5">
        <div className="flex min-w-0 flex-1 items-start gap-2.5">
          <span
            className="mt-0.5 inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-status-warn/30 bg-status-warn/15 text-status-warn"
            aria-hidden="true"
          >
            {hasActiveStorageFallback ? (
              <AlertTriangle className="h-4 w-4" />
            ) : (
              <FileWarning className="h-4 w-4" />
            )}
          </span>
          <div className="min-w-0 flex-1">
            <p className="text-xs font-bold leading-snug text-ink-primary">{primaryTitle}</p>
            {primaryDesc && (
              <p className="mt-0.5 text-xs leading-relaxed text-ink-muted">{primaryDesc}</p>
            )}
            {secondaryQuarantineText && (
              <p className="mt-0.5 text-xs font-medium leading-snug text-ink-primary">
                {secondaryQuarantineText}
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <AtelierButton
            variant="primary"
            size="sm"
            disabled={downloading}
            onClick={() => void handleBackupClick()}
          >
            <Download className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{translate(locale, 'storageDownloadBackupBtn')}</span>
          </AtelierButton>

          {hasActiveStorageFallback && onRetrySave && (
            <AtelierButton
              variant="secondary"
              size="sm"
              disabled={retrying}
              onClick={() => void handleRetryClick()}
            >
              <RefreshCw
                className={`h-3.5 w-3.5 shrink-0 ${retrying ? 'animate-spin' : ''}`.trim()}
                aria-hidden="true"
              />
              <span>{translate(locale, 'storageRetrySaveBtn')}</span>
            </AtelierButton>
          )}

          {quarantineVisible && onExportQuarantine && (
            <AtelierButton
              variant="secondary"
              size="sm"
              onClick={() => void onExportQuarantine()}
            >
              <span>{translate(locale, 'storageQuarantineExportBtn')}</span>
            </AtelierButton>
          )}

          {canDismiss && !health.unsavedRamMirrorActive && (
            <AtelierButton
              variant="ghost"
              size="sm"
              onClick={handleDismiss}
              aria-label={translate(locale, 'storageDismissBannerBtn')}
            >
              <X className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">
                {translate(locale, 'storageDismissBannerBtn')}
              </span>
            </AtelierButton>
          )}
        </div>
      </div>
    </div>
  );
}

export default StorageHealthBanner;

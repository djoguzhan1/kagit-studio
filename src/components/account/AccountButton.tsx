import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cloud,
  CloudOff,
  HardDrive,
  Loader2,
  Lock,
  RefreshCw,
  User,
} from 'lucide-react';
import type { CloudSyncStatus } from '../../types/studio';
import { useStudioStore } from '../../store/useStudioStore';
import { toBcp47Locale, useT, type TranslationKey } from '../../i18n/translations';

type AccountDotTone = 'ok' | 'warn' | 'vermilion';

interface CloudBadgeVisual {
  dotTone: AccountDotTone;
  pulse?: boolean;
  labelKey: TranslationKey;
  summaryKey: TranslationKey;
  Icon: typeof Cloud;
  iconClassName: string;
}

const DOT_TONE_CLASSES: Record<AccountDotTone, string> = {
  ok: 'bg-status-ok',
  warn: 'bg-status-warn',
  vermilion: 'bg-accent-vermilion',
};

export function resolveHonestCloudBadge(
  status: CloudSyncStatus | 'session-mismatch',
  errorKey?: TranslationKey | null
): CloudBadgeVisual {
  if (status === 'session-mismatch' || errorKey === 'cloudErrSessionMismatch') {
    return {
      dotTone: 'vermilion',
      labelKey: 'cloudErrSessionMismatch',
      summaryKey: 'cloudStatusError',
      Icon: AlertTriangle,
      iconClassName: 'text-accent-vermilion',
    };
  }

  switch (status) {
    case 'synced':
      return {
        dotTone: 'ok',
        labelKey: 'cloudStatusSynced',
        summaryKey: 'acctStatusSynced',
        Icon: CheckCircle2,
        iconClassName: 'text-status-ok',
      };
    case 'syncing':
      return {
        dotTone: 'warn',
        pulse: true,
        labelKey: 'cloudStatusSyncing',
        summaryKey: 'acctStatusSyncing',
        Icon: Loader2,
        iconClassName: 'text-status-warn animate-spin',
      };
    case 'idle':
      return {
        dotTone: 'warn',
        labelKey: 'cloudStatusIdle',
        summaryKey: 'cloudStatusIdle',
        Icon: Cloud,
        iconClassName: 'text-status-warn',
      };
    case 'offline':
      return {
        dotTone: 'warn',
        labelKey: 'cloudStatusOffline',
        summaryKey: 'acctStatusLocal',
        Icon: CloudOff,
        iconClassName: 'text-status-warn',
      };
    case 'offline-pending':
      return {
        dotTone: 'warn',
        labelKey: 'cloudStatusOfflinePending',
        summaryKey: 'acctStatusLocal',
        Icon: CloudOff,
        iconClassName: 'text-status-warn',
      };
    case 'auth-expired':
      return {
        dotTone: 'vermilion',
        labelKey: 'cloudStatusAuthExpired',
        summaryKey: 'cloudStatusAuthExpired',
        Icon: Lock,
        iconClassName: 'text-accent-vermilion',
      };
    case 'quota-exceeded':
      return {
        dotTone: 'vermilion',
        labelKey: 'cloudStatusQuotaExceeded',
        summaryKey: 'cloudStatusQuotaExceeded',
        Icon: HardDrive,
        iconClassName: 'text-accent-vermilion',
      };
    case 'conflict-recovered':
      return {
        dotTone: 'warn',
        labelKey: 'cloudStatusConflictRecovered',
        summaryKey: 'cloudStatusConflictRecovered',
        Icon: RefreshCw,
        iconClassName: 'text-status-warn',
      };
    case 'error':
    default:
      return {
        dotTone: 'vermilion',
        labelKey: 'cloudStatusError',
        summaryKey: 'cloudStatusError',
        Icon: CloudOff,
        iconClassName: 'text-accent-vermilion',
      };
  }
}

export function AccountButton({ compact = false }: { compact?: boolean }) {
  const {
    cloudUser,
    cloudSyncStatus,
    cloudSyncErrorKey,
    oauthLinkPrompt,
    locale,
    openAccountModal,
  } = useStudioStore();
  const [imgFailed, setImgFailed] = useState(false);
  const t = useT();

  useEffect(() => {
    setImgFailed(false);
  }, [cloudUser?.avatarUrl]);

  if (!cloudUser) {
    const linkPending = Boolean(oauthLinkPrompt?.pending);
    return (
      <button
        type="button"
        onClick={openAccountModal}
        className={`inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl border text-xs font-semibold transition-colors ${
          linkPending
            ? 'border-status-warn/60 bg-status-warn/10 text-ink-primary hover:bg-status-warn/15'
            : 'border-line bg-canvas text-ink-muted hover:bg-subtle hover:text-ink-primary'
        } ${compact ? 'px-2.5' : 'px-3'}`}
        title={linkPending ? t('cloudOAuthLinkTitle') : t('acctVaultBtnTitle')}
        aria-label={t('acctSignIn')}
      >
        {linkPending && (
          <span
            className="h-2 w-2 shrink-0 rounded-full bg-status-warn motion-safe:animate-pulse"
            aria-hidden="true"
          />
        )}
        <User className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
        <span className={compact ? 'hidden xl:inline' : 'hidden lg:inline'}>
          {t('acctSignIn')}
        </span>
      </button>
    );
  }

  const firstName = (
    cloudUser.name ||
    cloudUser.email.split('@')[0] ||
    t('acctDefaultMember')
  )
    .split(' ')[0]
    .slice(0, 14);
  const initials = firstName.slice(0, 2).toLocaleUpperCase(toBcp47Locale(locale));

  const badge = resolveHonestCloudBadge(cloudSyncStatus, cloudSyncErrorKey);
  const statusText = t(badge.labelKey);
  const summaryText = t(badge.summaryKey);
  const StatusIcon = badge.Icon;
  const borderClass =
    badge.dotTone === 'vermilion'
      ? 'border-accent-vermilion/60 hover:border-accent-vermilion'
      : 'border-line hover:border-ink-muted/60';

  return (
    <button
      type="button"
      onClick={openAccountModal}
      data-cloud-status={cloudSyncStatus}
      className={`inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl border bg-canvas text-xs font-bold text-ink-primary transition-colors hover:bg-subtle ${borderClass} ${
        compact ? 'px-2.5' : 'px-3'
      }`}
      title={`${cloudUser.email} — ${statusText} (${summaryText})`}
      aria-label={`${firstName} — ${statusText}`}
    >
      <span
        aria-hidden="true"
        className={`h-2 w-2 shrink-0 rounded-full ${DOT_TONE_CLASSES[badge.dotTone]} ${
          badge.pulse ? 'motion-safe:animate-pulse' : ''
        }`.trim()}
      />
      {cloudUser.avatarUrl && !imgFailed ? (
        <img
          src={cloudUser.avatarUrl}
          alt={firstName}
          referrerPolicy="no-referrer"
          onError={() => setImgFailed(true)}
          className="h-5 w-5 shrink-0 rounded-full border border-line object-cover"
        />
      ) : (
        <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-line bg-subtle font-mono text-xs font-bold text-ink-primary">
          {initials}
        </span>
      )}
      <span
        className={`${compact ? 'hidden xl:inline' : 'hidden lg:inline'} max-w-[96px] truncate`}
      >
        {firstName}
      </span>
      <StatusIcon
        aria-hidden="true"
        className={`h-3.5 w-3.5 shrink-0 ${badge.iconClassName} ${
          cloudSyncStatus === 'synced' ? 'hidden sm:inline' : ''
        }`}
      />
    </button>
  );
}

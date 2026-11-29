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
import { soundEngine } from '../../engine/soundEngine';
import { toBcp47Locale, useT, type TranslationKey } from '../../i18n/translations';
import type { KeycapLedTone } from '../ui/KeycapButton';

interface CloudBadgeVisual {
  ledTone: Exclude<KeycapLedTone, 'off'> | undefined;
  pulse?: boolean;
  labelKey: TranslationKey;
  summaryKey: TranslationKey;
  Icon: typeof Cloud;
  iconClassName: string;
}

export function resolveHonestCloudBadge(
  status: CloudSyncStatus | 'session-mismatch',
  errorKey?: TranslationKey | null
): CloudBadgeVisual {
  if (status === 'session-mismatch' || errorKey === 'cloudErrSessionMismatch') {
    return {
      ledTone: 'vermilion',
      labelKey: 'cloudErrSessionMismatch',
      summaryKey: 'cloudStatusError',
      Icon: AlertTriangle,
      iconClassName: 'text-ink-vermilion',
    };
  }

  switch (status) {
    case 'synced':
      return {
        ledTone: 'emerald',
        labelKey: 'cloudStatusSynced',
        summaryKey: 'acctStatusSynced',
        Icon: CheckCircle2,
        iconClassName: 'text-ink-emerald',
      };
    case 'syncing':
      return {
        ledTone: 'amber',
        pulse: true,
        labelKey: 'cloudStatusSyncing',
        summaryKey: 'acctStatusSyncing',
        Icon: Loader2,
        iconClassName: 'text-ink-brass animate-spin',
      };
    case 'idle':
      return {
        ledTone: 'amber',
        labelKey: 'cloudStatusIdle',
        summaryKey: 'cloudStatusIdle',
        Icon: Cloud,
        iconClassName: 'text-ink-brass',
      };
    case 'offline':
      return {
        ledTone: 'amber',
        labelKey: 'cloudStatusOffline',
        summaryKey: 'acctStatusLocal',
        Icon: CloudOff,
        iconClassName: 'text-ink-brass',
      };
    case 'offline-pending':
      return {
        ledTone: 'amber',
        labelKey: 'cloudStatusOfflinePending',
        summaryKey: 'acctStatusLocal',
        Icon: CloudOff,
        iconClassName: 'text-ink-brass',
      };
    case 'auth-expired':
      return {
        ledTone: 'vermilion',
        labelKey: 'cloudStatusAuthExpired',
        summaryKey: 'cloudStatusAuthExpired',
        Icon: Lock,
        iconClassName: 'text-ink-vermilion',
      };
    case 'quota-exceeded':
      return {
        ledTone: 'vermilion',
        labelKey: 'cloudStatusQuotaExceeded',
        summaryKey: 'cloudStatusQuotaExceeded',
        Icon: HardDrive,
        iconClassName: 'text-ink-vermilion',
      };
    case 'conflict-recovered':
      return {
        ledTone: 'amber',
        labelKey: 'cloudStatusConflictRecovered',
        summaryKey: 'cloudStatusConflictRecovered',
        Icon: RefreshCw,
        iconClassName: 'text-ink-brass',
      };
    case 'error':
    default:
      return {
        ledTone: 'vermilion',
        labelKey: 'cloudStatusError',
        summaryKey: 'cloudStatusError',
        Icon: CloudOff,
        iconClassName: 'text-ink-vermilion',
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

  const handleOpen = () => {
    soundEngine.click(1.06);
    openAccountModal();
  };

  if (!cloudUser) {
    const linkPending = Boolean(oauthLinkPrompt?.pending);
    return (
      <button
        type="button"
        onClick={handleOpen}
        className={`min-w-[44px] min-h-[44px] rounded-xl console-well border ${
          linkPending
            ? 'border-ink-brass text-desk-text'
            : 'border-desk-border hover:border-ink-brass/75 text-desk-muted hover:text-desk-text'
        } inline-flex items-center justify-center gap-1.5 font-semibold transition-colors ${
          compact ? 'px-2.5 text-xs' : 'px-2.5 sm:px-3 text-xs'
        }`}
        title={linkPending ? t('cloudOAuthLinkTitle') : t('acctVaultBtnTitle')}
        aria-label={t('acctSignIn')}
      >
        {linkPending && <span className="hardware-led" data-on="amber" data-pulse="true" />}
        <User className="w-4 h-4 text-ink-brass shrink-0" />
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
    badge.ledTone === 'vermilion'
      ? 'border-ink-vermilion/70 hover:border-ink-vermilion'
      : 'border-ink-brass/55 hover:border-ink-brass';

  return (
    <button
      type="button"
      onClick={handleOpen}
      data-cloud-status={cloudSyncStatus}
      className={`min-w-[44px] min-h-[44px] rounded-xl bg-desk-panel/90 border ${borderClass} text-desk-text inline-flex items-center justify-center gap-1.5 font-bold transition-colors shadow-sm ${
        compact ? 'px-2 text-xs' : 'px-2.5 text-xs'
      }`}
      title={`${cloudUser.email} — ${statusText} (${summaryText})`}
      aria-label={`${firstName} — ${statusText}`}
    >
      <span
        className="hardware-led"
        data-on={badge.ledTone}
        data-pulse={badge.pulse ? 'true' : undefined}
      />
      {cloudUser.avatarUrl && !imgFailed ? (
        <img
          src={cloudUser.avatarUrl}
          alt={firstName}
          referrerPolicy="no-referrer"
          onError={() => setImgFailed(true)}
          className="w-5 h-5 rounded-full object-cover border border-desk-border shrink-0"
        />
      ) : (
        <span className="w-5 h-5 rounded-full bg-ink-brass/20 border border-ink-brass/60 text-ink-brass font-mono text-[11px] font-bold inline-flex items-center justify-center shrink-0">
          {initials}
        </span>
      )}
      <span className={`${compact ? 'hidden xl:inline' : 'hidden lg:inline'} truncate max-w-[96px]`}>
        {firstName}
      </span>
      <StatusIcon
        className={`w-3.5 h-3.5 shrink-0 ${badge.iconClassName} ${
          cloudSyncStatus === 'synced' ? 'hidden sm:inline' : ''
        }`}
      />
    </button>
  );
}

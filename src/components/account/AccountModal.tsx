import { useState, type FormEvent } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Cloud,
  CloudOff,
  Download,
  FolderUp,
  HardDrive,
  Loader2,
  Lock,
  LogOut,
  Mail,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  User,
  X,
} from 'lucide-react';
import type { CloudSyncStatus } from '../../types/studio';
import { useStudioStore } from '../../store/useStudioStore';
import { getGoogleLoginUrl, loginWithEmail, registerWithEmail } from '../../platform/cloudSync';
import {
  toBcp47Locale,
  useT,
  useTFmt,
  type TranslationKey,
} from '../../i18n/translations';
import { useModalA11y } from '../../hooks/useModalA11y';
import { AtelierButton } from '../ui/AtelierButton';
import { PegbarStrip } from '../ui/PegbarStrip';

function GoogleGLogo() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4 shrink-0" aria-hidden="true">
      <path
        fill="#EA4335"
        d="M12 10.2v3.9h5.5c-.24 1.26-.97 2.33-2.06 3.05l3.33 2.58c1.94-1.79 3.06-4.43 3.06-7.55 0-.73-.07-1.43-.19-2.1H12z"
      />
      <path
        fill="#34A853"
        d="M12 22c2.78 0 5.12-.92 6.83-2.5l-3.33-2.58c-.92.62-2.1.99-3.5.99-2.69 0-4.97-1.82-5.79-4.26H2.77v2.67C4.47 19.7 7.97 22 12 22z"
      />
      <path
        fill="#FBBC05"
        d="M6.21 13.65A6.02 6.02 0 0 1 5.89 12c0-.57.1-1.13.32-1.65V7.68H2.77A9.98 9.98 0 0 0 2 12c0 1.61.39 3.13 1.07 4.32l3.14-2.67z"
      />
      <path
        fill="#4285F4"
        d="M12 5.98c1.51 0 2.87.52 3.94 1.54l2.95-2.95C17.11 2.9 14.78 2 12 2 7.97 2 4.47 4.3 2.77 7.68l3.44 2.67c.82-2.44 3.1-4.37 5.79-4.37z"
      />
    </svg>
  );
}

const NETWORK_ERROR_RE =
  /failed to fetch|load failed|networkerror|network request failed|fetch error|err_internet_disconnected|offline|timed? ?out|aborted/i;
const LINK_EXPIRED_RE = /link_ticket_expired|410/i;
const QUOTA_ERROR_RE = /quotaexceeded|quota_exceeded|413|507/i;
const SESSION_MISMATCH_RE = /session_user_mismatch|account_mismatch/i;
const AUTH_EXPIRED_RE = /auth_expired|unauthorized|401/i;
const RAW_TECHNICAL_JARGON_RE =
  /domexception|abortcontroller|indexeddb|serviceworker|broadcastchannel|sqlite|d1_error|stack trace|typeerror|syntaxerror|referenceerror|chunkloaderror/i;

function resolveLocalizedModalError(
  err: unknown,
  t: (key: TranslationKey) => string,
  fallbackKey: TranslationKey
): string {
  if (err && typeof err === 'object') {
    const maybeKey = (err as { translationKey?: unknown }).translationKey;
    if (typeof maybeKey === 'string' && maybeKey.length > 0) {
      return t(maybeKey as TranslationKey);
    }
  }

  const raw =
    typeof err === 'string'
      ? err.trim()
      : err instanceof Error
        ? err.message.trim()
        : '';

  if (!raw) return t(fallbackKey);
  if (NETWORK_ERROR_RE.test(raw)) return t('cloudErrNetworkOffline');
  if (LINK_EXPIRED_RE.test(raw)) return t('cloudOAuthLinkExpired');
  if (QUOTA_ERROR_RE.test(raw)) return t('cloudErrQuotaExceeded');
  if (SESSION_MISMATCH_RE.test(raw)) return t('cloudErrSessionMismatch');
  if (AUTH_EXPIRED_RE.test(raw)) return t('cloudErrAuthExpired');
  if (RAW_TECHNICAL_JARGON_RE.test(raw)) return t(fallbackKey);
  return raw;
}

const INPUT_CLASS =
  'w-full min-h-[44px] rounded-xl border border-line bg-canvas px-3 py-2 text-xs text-ink-primary placeholder:text-ink-muted focus:border-accent-sketch focus:outline-none';

export default function AccountModal() {
  const {
    cloudUser,
    cloudSyncStatus,
    cloudSyncErrorKey,
    cloudSyncErrorMessage,
    cloudLastSyncedAt,
    cloudBlobBytes,
    googleAuthEnabled,
    guestImportableCount,
    signOutGuardOpen,
    oauthLinkPrompt,
    storageHealth,
    actors,
    locale,
    accountModalOpen,
    closeAccountModal,
    closeSignOutGuard,
    hasUnsyncedCloudChanges,
    downloadEmergencyBackupZip,
    dismissOAuthLinkPrompt,
    submitOAuthLinkExistingPassword,
    submitOAuthClaimCleanVault,
    completeCloudSignIn,
    importGuestProjectsToAccount,
    syncCloudNow,
    signOutAccount,
    permanentlyDeleteAccount,
    notify,
  } = useStudioStore();

  const t = useT();
  const tf = useTFmt();

  const [tab, setTab] = useState<'login' | 'register'>('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [oauthLinkPassword, setOauthLinkPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [backupBusy, setBackupBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [localSignOutGuard, setLocalSignOutGuard] = useState(false);

  const dialogRef = useModalA11y<HTMLDivElement>({
    open: accountModalOpen,
    onClose: closeAccountModal,
    closeDisabled: busy || backupBusy,
  });

  if (!accountModalOpen) return null;

  const activeSignOutGuard = Boolean(cloudUser && (signOutGuardOpen || localSignOutGuard));
  const activeOAuthPrompt = Boolean(!cloudUser && oauthLinkPrompt?.pending);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    const cleanEmail = email.trim().toLowerCase();
    if (!cleanEmail || !password) {
      setError(t('acctErrEmailPass'));
      return;
    }
    if (tab === 'register' && password.length < 8) {
      setError(t('acctErrPassLen'));
      return;
    }

    setBusy(true);
    try {
      const res =
        tab === 'register'
          ? await registerWithEmail({
              email: cleanEmail,
              password,
              name: name.trim() || undefined,
            })
          : await loginWithEmail({ email: cleanEmail, password });

      await completeCloudSignIn(res.user, res.googleEnabled);
      notify(
        tab === 'register'
          ? tf('acctWelcomeToast', { name: res.user.name })
          : tf('acctSignedInToast', { name: res.user.name }),
        'ok'
      );
      setPassword('');
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'acctErrActionFailed'));
    } finally {
      setBusy(false);
    }
  };

  const handleGoogleSignIn = () => {
    setError(null);
    if (!googleAuthEnabled) {
      setError(t('acctErrGoogleUnconfigured'));
      return;
    }
    window.location.href = getGoogleLoginUrl();
  };

  const handleOAuthLinkExisting = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!oauthLinkPassword) {
      setError(t('acctErrEmailPass'));
      return;
    }
    setBusy(true);
    try {
      await submitOAuthLinkExistingPassword(oauthLinkPassword);
      setOauthLinkPassword('');
      const linkedUser = useStudioStore.getState().cloudUser;
      if (linkedUser) {
        notify(tf('acctSignedInToast', { name: linkedUser.name }), 'ok');
      }
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'acctErrActionFailed'));
    } finally {
      setBusy(false);
    }
  };

  const handleOAuthClaimClean = async () => {
    setError(null);
    setBusy(true);
    try {
      await submitOAuthClaimCleanVault();
      setOauthLinkPassword('');
      const freshUser = useStudioStore.getState().cloudUser;
      if (freshUser) {
        notify(tf('acctWelcomeToast', { name: freshUser.name }), 'ok');
      }
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'acctErrActionFailed'));
    } finally {
      setBusy(false);
    }
  };

  const handleManualSync = async () => {
    setBusy(true);
    setError(null);
    try {
      await syncCloudNow();
      if (useStudioStore.getState().cloudSyncStatus === 'synced') {
        setLocalSignOutGuard(false);
        closeSignOutGuard();
      }
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'cloudErrNetworkOffline'));
    } finally {
      setBusy(false);
    }
  };

  const handleImportGuest = async () => {
    setBusy(true);
    setError(null);
    try {
      await importGuestProjectsToAccount();
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'acctErrActionFailed'));
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadBackup = async () => {
    if (backupBusy) return;
    setBackupBusy(true);
    setError(null);
    try {
      await downloadEmergencyBackupZip();
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'acctErrActionFailed'));
    } finally {
      setBackupBusy(false);
    }
  };

  const handleSignOutRequest = async () => {
    setError(null);
    const unsyncedBefore =
      hasUnsyncedCloudChanges() ||
      storageHealth.mode === 'memory-fallback' ||
      Boolean(storageHealth.unsavedRamMirrorActive);

    setBusy(true);
    try {
      const maybeRes = (await signOutAccount({ checkUnsynced: true })) as unknown as
        | { blockedByUnsynced?: boolean }
        | undefined;
      const latest = useStudioStore.getState();
      if (
        maybeRes?.blockedByUnsynced === true ||
        latest.signOutGuardOpen ||
        (latest.cloudUser && unsyncedBefore)
      ) {
        setLocalSignOutGuard(true);
      } else {
        setLocalSignOutGuard(false);
      }
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'cloudErrNetworkOffline'));
      if (unsyncedBefore) {
        setLocalSignOutGuard(true);
      }
    } finally {
      setBusy(false);
    }
  };

  const handleForceDiscardSignOut = async () => {
    setError(null);
    setBusy(true);
    try {
      await signOutAccount({ forceDiscard: true });
      setLocalSignOutGuard(false);
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'acctErrActionFailed'));
    } finally {
      setBusy(false);
    }
  };

  const handleCancelSignOutGuard = () => {
    setLocalSignOutGuard(false);
    closeSignOutGuard();
  };

  const handleDeleteAccount = async () => {
    setBusy(true);
    setError(null);
    try {
      await permanentlyDeleteAccount();
    } catch (err) {
      setError(resolveLocalizedModalError(err, t, 'acctErrDeleteFailed'));
    } finally {
      setBusy(false);
    }
  };

  const usedMb = (cloudBlobBytes / (1024 * 1024)).toFixed(2);
  const lastSyncLabel = cloudLastSyncedAt
    ? new Date(cloudLastSyncedAt).toLocaleTimeString(toBcp47Locale(locale), {
        hour: '2-digit',
        minute: '2-digit',
      })
    : '—';

  const effectiveStatus: CloudSyncStatus | 'session-mismatch' =
    cloudSyncErrorKey === 'cloudErrSessionMismatch' ? 'session-mismatch' : cloudSyncStatus;

  const isVermilionStatus =
    effectiveStatus === 'auth-expired' ||
    effectiveStatus === 'quota-exceeded' ||
    effectiveStatus === 'session-mismatch' ||
    effectiveStatus === 'error';

  const renderHonestSyncStatusLine = () => {
    switch (effectiveStatus) {
      case 'synced':
        return (
          <span className="inline-flex flex-wrap items-center gap-1 text-ink-primary">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-status-ok" aria-hidden="true" />
            <span>{t('cloudStatusSynced')}</span>
            <span className="text-ink-muted">· {tf('acctSyncedAt', { time: lastSyncLabel })}</span>
          </span>
        );
      case 'syncing':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-status-warn" aria-hidden="true" />
            <span>{t('cloudStatusSyncing')}</span>
            <span className="sr-only">{t('acctStatusSyncing')}</span>
          </span>
        );
      case 'idle':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <Cloud className="h-3.5 w-3.5 shrink-0 text-status-warn" aria-hidden="true" />
            <span>{t('cloudStatusIdle')}</span>
          </span>
        );
      case 'offline':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <CloudOff className="h-3.5 w-3.5 shrink-0 text-status-warn" aria-hidden="true" />
            <span>{t('cloudStatusOffline')}</span>
            <span className="text-ink-muted">· {t('acctOfflineLocal')}</span>
          </span>
        );
      case 'offline-pending':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <CloudOff className="h-3.5 w-3.5 shrink-0 text-status-warn" aria-hidden="true" />
            <span>{t('cloudStatusOfflinePending')}</span>
          </span>
        );
      case 'auth-expired':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <Lock className="h-3.5 w-3.5 shrink-0 text-accent-vermilion" aria-hidden="true" />
            <span>{t('cloudStatusAuthExpired')}</span>
          </span>
        );
      case 'quota-exceeded':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <HardDrive className="h-3.5 w-3.5 shrink-0 text-accent-vermilion" aria-hidden="true" />
            <span>{t('cloudStatusQuotaExceeded')}</span>
          </span>
        );
      case 'conflict-recovered':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <RefreshCw className="h-3.5 w-3.5 shrink-0 text-status-warn" aria-hidden="true" />
            <span>{t('cloudStatusConflictRecovered')}</span>
          </span>
        );
      case 'session-mismatch':
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-accent-vermilion" aria-hidden="true" />
            <span>{t('cloudErrSessionMismatch')}</span>
          </span>
        );
      case 'error':
      default:
        return (
          <span className="inline-flex items-center gap-1 text-ink-primary">
            <CloudOff className="h-3.5 w-3.5 shrink-0 text-accent-vermilion" aria-hidden="true" />
            <span>{t('cloudStatusError')}</span>
          </span>
        );
    }
  };

  const syncAdvisoryText =
    effectiveStatus !== 'synced' && effectiveStatus !== 'syncing'
      ? cloudSyncErrorKey
        ? t(cloudSyncErrorKey)
        : cloudSyncErrorMessage
          ? resolveLocalizedModalError(cloudSyncErrorMessage, t, 'cloudErrServerGeneric')
          : effectiveStatus === 'auth-expired'
            ? t('cloudErrAuthExpired')
            : effectiveStatus === 'quota-exceeded'
              ? t('cloudErrQuotaExceeded')
              : null
      : null;

  return (
    <div
      onClick={() => !busy && !backupBusy && closeAccountModal()}
      className="fixed inset-0 z-[60] flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm sm:p-4"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="account-modal-title"
        onClick={(e) => e.stopPropagation()}
        className="atelier-pop-in flex max-h-[calc(100dvh-1.5rem)] w-full max-w-md flex-col overflow-hidden rounded-3xl border border-[var(--glass-border)] bg-paper shadow-2xl"
      >
        <div className="shrink-0 pt-2.5">
          <PegbarStrip />
        </div>

        {/* Fixed Header */}
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-line px-5 py-3">
          <div className="min-w-0">
            <h2
              id="account-modal-title"
              className="flex items-center gap-2 text-base font-extrabold text-ink-primary"
            >
              <Cloud className="h-4 w-4 shrink-0 text-accent-vermilion" aria-hidden="true" />
              <span className="truncate">
                {cloudUser ? t('acctTitlePrivate') : t('acctTitleOptional')}
              </span>
            </h2>
            <p className="mt-0.5 text-xs font-medium text-status-ok">
              ● {t('acctZeroAdsBadge')}
            </p>
          </div>
          <AtelierButton
            variant="ghost"
            size="sm"
            iconOnly
            disabled={busy || backupBusy}
            onClick={closeAccountModal}
            aria-label={t('acctCloseAria')}
          >
            <X className="h-4 w-4 shrink-0" aria-hidden="true" />
          </AtelierButton>
        </div>

        {/* Scrollable Body */}
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain p-5">
          {!cloudUser ? (
            activeOAuthPrompt ? (
              <div
                data-oauth-branch-c="true"
                className="space-y-3.5 rounded-2xl border border-status-warn/50 bg-status-warn/10 p-4"
              >
                <div className="flex items-start gap-2.5">
                  <ShieldAlert
                    className="mt-0.5 h-5 w-5 shrink-0 text-status-warn"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 space-y-1">
                    <h3 className="text-sm font-extrabold leading-snug text-ink-primary">
                      {t('cloudOAuthLinkTitle')}
                    </h3>
                    {oauthLinkPrompt?.emailHint && (
                      <div className="truncate font-mono text-xs text-ink-primary">
                        {oauthLinkPrompt.emailHint}
                      </div>
                    )}
                    <p className="text-xs leading-relaxed text-ink-muted">
                      {t('cloudOAuthLinkDesc')}
                    </p>
                  </div>
                </div>

                <form onSubmit={handleOAuthLinkExisting} className="space-y-2.5">
                  <label className="block space-y-1">
                    <span className="flex items-center gap-1.5 text-xs font-semibold text-ink-muted">
                      <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                      {t('acctPasswordLabel')}
                    </span>
                    <input
                      type="password"
                      required
                      autoComplete="current-password"
                      value={oauthLinkPassword}
                      onChange={(e) => setOauthLinkPassword(e.target.value)}
                      placeholder={t('cloudOAuthLinkPasswordPlaceholder')}
                      className={INPUT_CLASS}
                    />
                  </label>

                  {error && (
                    <div
                      role="alert"
                      className="flex items-start gap-2 rounded-xl border border-accent-vermilion/45 bg-accent-vermilion/10 px-3 py-2 text-xs text-ink-primary"
                    >
                      <AlertCircle
                        className="mt-0.5 h-4 w-4 shrink-0 text-accent-vermilion"
                        aria-hidden="true"
                      />
                      <span>{error}</span>
                    </div>
                  )}

                  <AtelierButton type="submit" variant="primary" fullWidth disabled={busy}>
                    {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
                    <span>{t('cloudOAuthLinkConfirmBtn')}</span>
                  </AtelierButton>
                </form>

                <div className="space-y-2 border-t border-line pt-2.5">
                  <AtelierButton
                    variant="secondary"
                    fullWidth
                    disabled={busy}
                    onClick={() => void handleOAuthClaimClean()}
                  >
                    <GoogleGLogo />
                    <span>{t('cloudOAuthClaimCleanBtn')}</span>
                  </AtelierButton>

                  <AtelierButton
                    variant="ghost"
                    fullWidth
                    disabled={busy}
                    onClick={() => {
                      setError(null);
                      setOauthLinkPassword('');
                      dismissOAuthLinkPrompt();
                    }}
                  >
                    {t('acctDeleteCancel')}
                  </AtelierButton>
                </div>
              </div>
            ) : (
              <>
                <div className="flex items-start gap-2.5 rounded-2xl border border-line bg-subtle/60 p-3.5 text-xs leading-relaxed text-ink-muted">
                  <ShieldCheck
                    className="mt-0.5 h-4 w-4 shrink-0 text-status-ok"
                    aria-hidden="true"
                  />
                  <span>{t('acctGuestGuarantee')}</span>
                </div>

                <button
                  type="button"
                  disabled={busy}
                  onClick={handleGoogleSignIn}
                  className="flex min-h-[44px] w-full items-center justify-center gap-2.5 rounded-2xl border border-line bg-white px-4 py-2.5 text-xs font-bold text-stone-900 transition-colors hover:bg-stone-100 disabled:opacity-55"
                >
                  <GoogleGLogo />
                  <span>{t('acctGoogleBtn')}</span>
                  {!googleAuthEnabled && (
                    <span className="rounded-md border border-stone-300 bg-stone-100 px-2 py-0.5 font-mono text-xs text-stone-700">
                      {t('acctGooglePending')}
                    </span>
                  )}
                </button>

                <div className="flex items-center gap-3 text-xs font-medium text-ink-muted">
                  <span className="h-px flex-1 bg-line" />
                  <span>{t('acctOrEmail')}</span>
                  <span className="h-px flex-1 bg-line" />
                </div>

                <div
                  role="tablist"
                  aria-label={t('acctTitleOptional')}
                  className="grid grid-cols-2 gap-1.5 rounded-xl border border-line bg-subtle p-1"
                >
                  <button
                    id="account-tab-login"
                    type="button"
                    role="tab"
                    aria-selected={tab === 'login'}
                    aria-controls="account-tabpanel-auth"
                    onClick={() => {
                      setTab('login');
                      setError(null);
                    }}
                    className={`min-h-[44px] rounded-lg text-xs font-bold transition-colors ${
                      tab === 'login'
                        ? 'border border-accent-sketch/40 bg-paper text-ink-primary'
                        : 'text-ink-muted hover:text-ink-primary'
                    }`}
                  >
                    {t('acctSignIn')}
                  </button>
                  <button
                    id="account-tab-register"
                    type="button"
                    role="tab"
                    aria-selected={tab === 'register'}
                    aria-controls="account-tabpanel-auth"
                    onClick={() => {
                      setTab('register');
                      setError(null);
                    }}
                    className={`min-h-[44px] rounded-lg text-xs font-bold transition-colors ${
                      tab === 'register'
                        ? 'border border-accent-sketch/40 bg-paper text-ink-primary'
                        : 'text-ink-muted hover:text-ink-primary'
                    }`}
                  >
                    {t('acctCreateFreeTab')}
                  </button>
                </div>

                <form
                  role="tabpanel"
                  id="account-tabpanel-auth"
                  aria-labelledby={tab === 'login' ? 'account-tab-login' : 'account-tab-register'}
                  onSubmit={handleSubmit}
                  className="space-y-3"
                >
                  {tab === 'register' && (
                    <label className="block space-y-1">
                      <span className="flex items-center gap-1.5 text-xs font-semibold text-ink-muted">
                        <User className="h-3.5 w-3.5" aria-hidden="true" />
                        {t('acctDisplayName')}
                      </span>
                      <input
                        type="text"
                        autoComplete="name"
                        value={name}
                        onChange={(e) => setName(e.target.value)}
                        placeholder={t('acctNamePlaceholder')}
                        maxLength={60}
                        className={INPUT_CLASS}
                      />
                    </label>
                  )}

                  <label className="block space-y-1">
                    <span className="flex items-center gap-1.5 text-xs font-semibold text-ink-muted">
                      <Mail className="h-3.5 w-3.5" aria-hidden="true" />
                      {t('acctEmailLabel')}
                    </span>
                    <input
                      type="email"
                      required
                      autoComplete="email"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder={t('acctEmailPlaceholder')}
                      className={INPUT_CLASS}
                    />
                  </label>

                  <label className="block space-y-1">
                    <span className="flex items-center gap-1.5 text-xs font-semibold text-ink-muted">
                      <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                      {t('acctPasswordLabel')}
                    </span>
                    <input
                      type="password"
                      required
                      minLength={8}
                      autoComplete={tab === 'register' ? 'new-password' : 'current-password'}
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      placeholder="••••••••"
                      className={INPUT_CLASS}
                    />
                  </label>

                  {error && (
                    <div
                      role="alert"
                      className="flex items-start gap-2 rounded-xl border border-accent-vermilion/45 bg-accent-vermilion/10 px-3 py-2 text-xs text-ink-primary"
                    >
                      <AlertCircle
                        className="mt-0.5 h-4 w-4 shrink-0 text-accent-vermilion"
                        aria-hidden="true"
                      />
                      <span>{error}</span>
                    </div>
                  )}

                  <AtelierButton type="submit" variant="primary" fullWidth disabled={busy}>
                    {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
                    <span>
                      {tab === 'register' ? t('acctCreateSubmit') : t('acctSignInSubmit')}
                    </span>
                  </AtelierButton>
                </form>
              </>
            )
          ) : (
            <>
              <div
                data-cloud-status={effectiveStatus}
                className="flex items-center gap-3 rounded-2xl border border-line bg-subtle/60 p-3.5"
              >
                {cloudUser.avatarUrl ? (
                  <img
                    src={cloudUser.avatarUrl}
                    alt={cloudUser.name}
                    referrerPolicy="no-referrer"
                    className="h-11 w-11 shrink-0 rounded-full border border-line object-cover"
                  />
                ) : (
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full border border-line bg-paper font-mono text-sm font-extrabold text-ink-primary">
                    {(cloudUser.name || cloudUser.email).slice(0, 2).toUpperCase()}
                  </div>
                )}
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-extrabold text-ink-primary">
                    {cloudUser.name}
                  </div>
                  <div className="truncate font-mono text-xs text-ink-muted">
                    {cloudUser.email}
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 text-xs font-medium">
                    {renderHonestSyncStatusLine()}
                  </div>
                </div>
              </div>

              {syncAdvisoryText && !activeSignOutGuard && (
                <div
                  role="status"
                  className={`space-y-2 rounded-2xl border p-3 text-xs leading-relaxed text-ink-primary ${
                    isVermilionStatus
                      ? 'border-accent-vermilion/45 bg-accent-vermilion/10'
                      : 'border-status-warn/45 bg-status-warn/10'
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <AlertTriangle
                      className={`mt-0.5 h-4 w-4 shrink-0 ${
                        isVermilionStatus ? 'text-accent-vermilion' : 'text-status-warn'
                      }`}
                      aria-hidden="true"
                    />
                    <span>{syncAdvisoryText}</span>
                  </div>
                  {effectiveStatus === 'quota-exceeded' && (
                    <AtelierButton
                      variant="secondary"
                      fullWidth
                      disabled={backupBusy || busy}
                      onClick={() => void handleDownloadBackup()}
                    >
                      <Download className="h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>{t('storageDownloadBackupBtn')}</span>
                    </AtelierButton>
                  )}
                </div>
              )}

              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-2xl border border-line bg-canvas p-3">
                  <div className="text-xs font-medium text-ink-muted">{t('acctActorsLabel')}</div>
                  <div className="mt-0.5 font-mono text-lg font-extrabold text-ink-primary">
                    {actors.length}
                  </div>
                </div>
                <div className="rounded-2xl border border-line bg-canvas p-3">
                  <div className="text-xs font-medium text-ink-muted">{t('acctStorageLabel')}</div>
                  <div className="mt-0.5 font-mono text-lg font-extrabold text-ink-primary">
                    {usedMb} MB
                  </div>
                </div>
              </div>

              {guestImportableCount > 0 && (
                <div className="space-y-2.5 rounded-2xl border border-accent-sketch/40 bg-accent-sketch/10 p-3.5">
                  <p className="text-xs font-semibold leading-snug text-ink-primary">
                    {tf('acctGuestFound', { count: guestImportableCount })}
                  </p>
                  <AtelierButton
                    variant="sketch"
                    fullWidth
                    disabled={busy}
                    onClick={() => void handleImportGuest()}
                  >
                    <FolderUp className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{tf('acctImportGuestBtn', { count: guestImportableCount })}</span>
                  </AtelierButton>
                </div>
              )}

              {error && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-accent-vermilion/45 bg-accent-vermilion/10 px-3 py-2 text-xs text-ink-primary"
                >
                  <AlertCircle
                    className="mt-0.5 h-4 w-4 shrink-0 text-accent-vermilion"
                    aria-hidden="true"
                  />
                  <span>{error}</span>
                </div>
              )}

              {activeSignOutGuard ? (
                <div
                  role="alert"
                  data-signout-guard="true"
                  className="space-y-3 rounded-2xl border border-accent-vermilion/55 bg-accent-vermilion/10 p-3.5"
                >
                  <div className="flex items-start gap-2">
                    <AlertTriangle
                      className="mt-0.5 h-4 w-4 shrink-0 text-accent-vermilion"
                      aria-hidden="true"
                    />
                    <div className="space-y-1">
                      <div className="text-xs font-extrabold text-ink-primary">
                        {t('cloudSignOutGuardTitle')}
                      </div>
                      <p className="text-xs leading-relaxed text-ink-muted">
                        {t('cloudSignOutGuardDesc')}
                      </p>
                      {syncAdvisoryText && (
                        <p className="text-xs font-semibold text-ink-primary">
                          {syncAdvisoryText}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="space-y-2 pt-1">
                    <AtelierButton
                      variant="primary"
                      fullWidth
                      disabled={backupBusy || busy}
                      onClick={() => void handleDownloadBackup()}
                    >
                      {backupBusy ? (
                        <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                      ) : (
                        <Download className="h-4 w-4 shrink-0" aria-hidden="true" />
                      )}
                      <span>{t('cloudSignOutDownloadAndStayBtn')}</span>
                    </AtelierButton>

                    <AtelierButton
                      variant="secondary"
                      fullWidth
                      disabled={busy || backupBusy}
                      onClick={() => void handleManualSync()}
                    >
                      <RefreshCw
                        className={`h-4 w-4 shrink-0 ${busy ? 'animate-spin' : ''}`.trim()}
                        aria-hidden="true"
                      />
                      <span>{t('cloudSignOutRetrySyncBtn')}</span>
                    </AtelierButton>

                    <AtelierButton
                      variant="danger"
                      fullWidth
                      disabled={busy || backupBusy}
                      onClick={() => void handleForceDiscardSignOut()}
                    >
                      <LogOut className="h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>{t('cloudSignOutForceDiscardBtn')}</span>
                    </AtelierButton>

                    <AtelierButton
                      variant="ghost"
                      fullWidth
                      disabled={busy || backupBusy}
                      onClick={handleCancelSignOutGuard}
                    >
                      {t('cloudSignOutCancelBtn')}
                    </AtelierButton>
                  </div>
                </div>
              ) : (
                <div className="space-y-2 pt-1">
                  <AtelierButton
                    variant="secondary"
                    fullWidth
                    disabled={busy}
                    onClick={() => void handleManualSync()}
                  >
                    <RefreshCw
                      className={`h-4 w-4 shrink-0 ${busy ? 'animate-spin' : ''}`.trim()}
                      aria-hidden="true"
                    />
                    <span>{t('acctSyncNowBtn')}</span>
                  </AtelierButton>

                  <AtelierButton
                    variant="ghost"
                    fullWidth
                    disabled={busy}
                    onClick={() => void handleSignOutRequest()}
                  >
                    <LogOut className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{t('acctSignOutBtn')}</span>
                  </AtelierButton>
                </div>
              )}

              <div className="border-t border-line pt-2.5">
                {!confirmDelete ? (
                  <AtelierButton
                    variant="ghost"
                    fullWidth
                    disabled={busy || backupBusy}
                    onClick={() => setConfirmDelete(true)}
                  >
                    <Trash2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{t('acctDeleteBtn')}</span>
                  </AtelierButton>
                ) : (
                  <div className="space-y-2.5 rounded-2xl border border-accent-vermilion/45 bg-accent-vermilion/10 p-3.5">
                    <p className="text-xs font-semibold leading-relaxed text-ink-primary">
                      {t('acctDeleteWarn')}
                    </p>
                    <div className="flex gap-2">
                      <AtelierButton
                        variant="primary"
                        size="sm"
                        disabled={busy}
                        onClick={() => void handleDeleteAccount()}
                        className="flex-1"
                      >
                        {t('acctDeleteConfirm')}
                      </AtelierButton>
                      <AtelierButton
                        variant="secondary"
                        size="sm"
                        disabled={busy}
                        onClick={() => setConfirmDelete(false)}
                        className="flex-1"
                      >
                        {t('acctDeleteCancel')}
                      </AtelierButton>
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

import { Component, type ErrorInfo, type ReactNode } from 'react';
import { Download, Home, RefreshCw, ShieldCheck, WifiOff } from 'lucide-react';
import type { StudioLocale } from '../../types/studio';
import { useStudioStore } from '../../store/useStudioStore';
import { translate } from '../../i18n/translations';
import { isChunkLoadError, resetAllLazyModules } from '../../platform/lazyWithRetry';
import { readLegacyLocaleFallback } from '../../platform/legacyStorageMigration';
import { AtelierButton } from './AtelierButton';
import { PegbarStrip } from './PegbarStrip';

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  error: unknown;
  backupBusy: boolean;
}

const SUPPORTED_LOCALES: ReadonlySet<string> = new Set(['tr', 'en']);

function resolveSafeStudioLocale(): StudioLocale {
  try {
    const storeLocale = useStudioStore.getState()?.locale;
    if (typeof storeLocale === 'string' && SUPPORTED_LOCALES.has(storeLocale)) {
      return storeLocale as StudioLocale;
    }
  } catch {
    // Store unavailable; try saved locale fallback below
  }
  const saved = readLegacyLocaleFallback();
  if (saved && SUPPORTED_LOCALES.has(saved)) {
    return saved;
  }
  return 'tr';
}

/**
 * Top-level Atelier Error Boundary — prevents blank error screens for artists.
 * Resets open modal flags, clears failed module loads, and offers emergency
 * `.inktrope.zip` backup download with plain, reassuring copy.
 */
export class StudioErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, error: null, backupBusy: false };

  static getDerivedStateFromError(error: Error): Partial<State> {
    return {
      hasError: true,
      error,
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('[INKTROPE Studio Recovery]', error, info.componentStack);
  }

  private handleReturnHome = () => {
    resetAllLazyModules();
    try {
      useStudioStore.setState({
        accountModalOpen: false,
        legalModalOpen: false,
        activeSurface: 'showcase',
      });
    } catch {
      // Proceed to boundary reset even if store threw
    }
    this.setState({ hasError: false, error: null, backupBusy: false });
  };

  private handleReload = () => {
    window.location.reload();
  };

  private handleEmergencyBackup = async (): Promise<void> => {
    if (this.state.backupBusy) return;
    this.setState({ backupBusy: true });
    try {
      const { exportEmergencyStudioBackupZip } = await import(
        '../../platform/portableVaultArchive'
      );
      await exportEmergencyStudioBackupZip();
    } catch (err) {
      console.warn('[INKTROPE Root Emergency Backup Failed]', err);
    } finally {
      this.setState({ backupBusy: false });
    }
  };

  render() {
    if (!this.state.hasError) return this.props.children;

    const locale = resolveSafeStudioLocale();
    const chunkError = isChunkLoadError(this.state.error);
    const headingText = chunkError
      ? translate(locale, 'errChunkOfflineTitle')
      : translate(locale, 'errBoundaryTitle');
    const bodyText = chunkError
      ? translate(locale, 'errChunkOfflineDesc')
      : translate(locale, 'errBoundaryDesc');

    return (
      <div className="studio-ambient-bg flex min-h-[100dvh] items-center justify-center p-6 text-ink-primary">
        <div
          role="alert"
          aria-live="assertive"
          className="w-full max-w-md space-y-5 rounded-3xl border border-[var(--glass-border)] bg-paper p-6 text-center shadow-2xl"
        >
          <PegbarStrip />

          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-status-warn/40 bg-status-warn/10 text-status-warn">
            {chunkError ? (
              <WifiOff className="h-6 w-6" aria-hidden="true" />
            ) : (
              <ShieldCheck className="h-6 w-6" aria-hidden="true" />
            )}
          </div>

          <div className="space-y-2">
            <h1 className="text-lg font-extrabold text-ink-primary">{headingText}</h1>
            <p className="text-xs leading-relaxed text-ink-muted">{bodyText}</p>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
            <AtelierButton variant="primary" size="md" onClick={this.handleReturnHome}>
              <Home className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{translate(locale, 'errBoundaryHome')}</span>
            </AtelierButton>

            <AtelierButton
              variant="secondary"
              size="md"
              disabled={this.state.backupBusy}
              onClick={() => void this.handleEmergencyBackup()}
            >
              <Download className="h-4 w-4 shrink-0 text-status-warn" aria-hidden="true" />
              <span>{translate(locale, 'storageDownloadBackupBtn')}</span>
            </AtelierButton>

            <AtelierButton variant="ghost" size="md" onClick={this.handleReload}>
              <RefreshCw className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{translate(locale, 'errBoundaryReload')}</span>
            </AtelierButton>
          </div>
        </div>
      </div>
    );
  }
}

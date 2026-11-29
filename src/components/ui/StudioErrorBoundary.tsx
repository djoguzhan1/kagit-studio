import { Component, type ErrorInfo, type ReactNode } from 'react';
import { Download, Home, RefreshCw, ShieldCheck, WifiOff } from 'lucide-react';
import type { StudioLocale } from '../../types/studio';
import { useStudioStore } from '../../store/useStudioStore';
import { translate } from '../../i18n/translations';
import { isChunkLoadError, resetAllLazyModules } from '../../engine/lazyWithRetry';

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
    // store unavailable; try localStorage fallback below
  }
  try {
    if (typeof localStorage !== 'undefined') {
      const saved =
        localStorage.getItem('kagit:locale:v1') ?? localStorage.getItem('inktrope:locale');
      if (typeof saved === 'string' && SUPPORTED_LOCALES.has(saved)) {
        return saved as StudioLocale;
      }
    }
  } catch {
    // SecurityError in restricted storage context
  }
  return 'tr';
}

/**
 * Top-level Studio Error Boundary — prevents white/black screens of death for real users.
 * Preserves SINIF-A first-click modal-flag reset to Desk, strips technical stack/error leaks,
 * resets poisoned lazy chunks, and offers 1-click emergency `.inktrope.zip` backup download.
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

  private handleReturnToDesk = () => {
    resetAllLazyModules();
    try {
      useStudioStore.setState({
        activeTourMode: null,
        exportOpen: false,
        filmExportOpen: false,
        puppetExportOpen: false,
        accountModalOpen: false,
        legalOpen: false,
        overviewShowOpen: false,
      });
      useStudioStore.getState().setMode('desk');
    } catch {
      // fall through to state reset if store itself threw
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
        '../../engine/portableVaultArchive'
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
      <div className="min-h-screen desk-workbench-mat flex items-center justify-center p-6 text-desk-text">
        <div
          role="alert"
          aria-live="assertive"
          className="w-full max-w-md rounded-3xl bg-desk-surface border-2 border-ink-brass/70 shadow-2xl p-6 text-center space-y-4"
        >
          <div className="w-12 h-12 rounded-2xl bg-ink-brass/20 border border-ink-brass mx-auto flex items-center justify-center">
            {chunkError ? (
              <WifiOff className="w-6 h-6 text-ink-brass" />
            ) : (
              <ShieldCheck className="w-6 h-6 text-ink-brass" />
            )}
          </div>

          <div className="space-y-1.5">
            <h1 className="text-lg font-extrabold text-desk-text">{headingText}</h1>
            <p className="text-xs text-desk-muted leading-relaxed">{bodyText}</p>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
            <button
              type="button"
              onClick={this.handleReturnToDesk}
              className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl bg-ink-vermilion text-white text-xs font-extrabold inline-flex items-center justify-center gap-1.5 hover:brightness-110 shadow"
            >
              <Home className="w-4 h-4" />
              <span>{translate(locale, 'errBoundaryHome')}</span>
            </button>

            <button
              type="button"
              disabled={this.state.backupBusy}
              onClick={() => void this.handleEmergencyBackup()}
              className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl console-well border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text inline-flex items-center justify-center gap-1.5 disabled:opacity-60"
            >
              <Download className="w-4 h-4 text-ink-brass" />
              <span>{translate(locale, 'storageDownloadBackupBtn')}</span>
            </button>

            <button
              type="button"
              onClick={this.handleReload}
              className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl console-well border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text inline-flex items-center justify-center gap-1.5"
            >
              <RefreshCw className="w-4 h-4" />
              <span>{translate(locale, 'errBoundaryReload')}</span>
            </button>
          </div>
        </div>
      </div>
    );
  }
}

import { Component, Fragment, type ErrorInfo, type ReactNode } from 'react';
import { Download, Home, RefreshCw, ShieldAlert, WifiOff } from 'lucide-react';
import type { StudioLocale } from '../../types/studio';
import { translate } from '../../i18n/translations';
import { isChunkLoadError, resetLazyModule } from '../../platform/lazyWithRetry';
import { AtelierButton } from './AtelierButton';
import { PegbarStrip } from './PegbarStrip';

export interface WorkspaceErrorBoundaryProps {
  surface: string;
  moduleKey?: string;
  locale: StudioLocale;
  onReturnToDesk: () => void;
  onDownloadBackup?: () => void | Promise<void>;
  children: ReactNode;
}

interface WorkspaceErrorBoundaryState {
  hasError: boolean;
  error: unknown;
  retryNonce: number;
  backupBusy: boolean;
}

/**
 * Pure-props error boundary isolating the active Inktrope surface
 * (`showcase` | `cast` | `studio` | `share`) with in-place retry,
 * emergency `.inktrope.zip` backup download, and return-to-showcase recovery.
 */
export class WorkspaceErrorBoundary extends Component<
  WorkspaceErrorBoundaryProps,
  WorkspaceErrorBoundaryState
> {
  state: WorkspaceErrorBoundaryState = {
    hasError: false,
    error: null,
    retryNonce: 0,
    backupBusy: false,
  };

  static getDerivedStateFromError(error: unknown): Partial<WorkspaceErrorBoundaryState> {
    return {
      hasError: true,
      error,
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(
      `[INKTROPE Surface Recovery:${this.resolveModuleKey()}]`,
      error,
      info.componentStack
    );
  }

  componentDidUpdate(prevProps: WorkspaceErrorBoundaryProps): void {
    if (
      (prevProps.surface !== this.props.surface || prevProps.moduleKey !== this.props.moduleKey) &&
      this.state.hasError
    ) {
      resetLazyModule(this.resolveModuleKey(prevProps));
      this.setState({
        hasError: false,
        error: null,
        backupBusy: false,
      });
    }
  }

  componentWillUnmount(): void {
    if (this.state.hasError) {
      resetLazyModule(this.resolveModuleKey());
    }
  }

  private resolveModuleKey(props: WorkspaceErrorBoundaryProps = this.props): string {
    return props.moduleKey ?? `surface:${props.surface}`;
  }

  private handleRetry = (): void => {
    resetLazyModule(this.resolveModuleKey());
    this.setState((prev) => ({
      hasError: false,
      error: null,
      retryNonce: prev.retryNonce + 1,
    }));
  };

  private handleReturnHome = (): void => {
    resetLazyModule(this.resolveModuleKey());
    this.setState({ hasError: false, error: null, backupBusy: false });
    this.props.onReturnToDesk();
  };

  private handleDownloadBackup = async (): Promise<void> => {
    if (this.state.backupBusy) return;
    this.setState({ backupBusy: true });
    try {
      if (this.props.onDownloadBackup) {
        await this.props.onDownloadBackup();
        return;
      }
      const { exportEmergencyStudioBackupZip } = await import(
        '../../platform/portableVaultArchive'
      );
      await exportEmergencyStudioBackupZip();
    } catch (err) {
      console.warn('[INKTROPE Surface Backup Fallback]', err);
    } finally {
      this.setState({ backupBusy: false });
    }
  };

  render() {
    if (!this.state.hasError) {
      return <Fragment key={this.state.retryNonce}>{this.props.children}</Fragment>;
    }

    const { locale } = this.props;
    const chunkError = isChunkLoadError(this.state.error);
    const titleText = chunkError
      ? translate(locale, 'errChunkOfflineTitle')
      : translate(locale, 'errWorkspaceTitle');
    const descText = chunkError
      ? translate(locale, 'errChunkOfflineDesc')
      : translate(locale, 'errWorkspaceDesc');

    return (
      <div
        role="alert"
        aria-live="assertive"
        className="flex flex-1 items-center justify-center p-6 text-ink-primary"
      >
        <div className="w-full max-w-lg space-y-5 rounded-3xl border border-[var(--glass-border)] bg-paper p-6 text-center shadow-2xl">
          <PegbarStrip />

          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-status-warn/40 bg-status-warn/10 text-status-warn">
            {chunkError ? (
              <WifiOff className="h-6 w-6" aria-hidden="true" />
            ) : (
              <ShieldAlert className="h-6 w-6 text-accent-vermilion" aria-hidden="true" />
            )}
          </div>

          <div className="space-y-2">
            <h2 className="text-lg font-extrabold text-ink-primary">{titleText}</h2>
            <p className="text-xs leading-relaxed text-ink-muted">{descText}</p>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
            <AtelierButton variant="primary" size="md" onClick={this.handleRetry}>
              <RefreshCw className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{translate(locale, 'errWorkspaceRetryBtn')}</span>
            </AtelierButton>

            <AtelierButton
              variant="secondary"
              size="md"
              disabled={this.state.backupBusy}
              onClick={() => void this.handleDownloadBackup()}
            >
              <Download className="h-4 w-4 shrink-0 text-status-warn" aria-hidden="true" />
              <span>{translate(locale, 'storageDownloadBackupBtn')}</span>
            </AtelierButton>

            <AtelierButton variant="ghost" size="md" onClick={this.handleReturnHome}>
              <Home className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{translate(locale, 'errWorkspaceBackDeskBtn')}</span>
            </AtelierButton>
          </div>
        </div>
      </div>
    );
  }
}

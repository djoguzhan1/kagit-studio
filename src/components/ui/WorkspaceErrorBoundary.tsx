import { Component, Fragment, type ErrorInfo, type ReactNode } from 'react';
import { ArrowLeft, Download, Home, RefreshCw, ShieldAlert, WifiOff } from 'lucide-react';
import type { StudioLocale, StudioMode } from '../../types/studio';
import { translate } from '../../i18n/translations';
import { isChunkLoadError, resetLazyModule } from '../../engine/lazyWithRetry';

export interface WorkspaceErrorBoundaryProps {
  mode: StudioMode;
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
 * Pure-props error boundary isolating the active studio workspace (`draw` | `paper` | `puppet` | `film`)
 * while preserving `TopConsoleBar` and providing in-place chunk retry, backup download & desk recovery.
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
      `[INKTROPE Workspace Recovery:${this.resolveModuleKey()}]`,
      error,
      info.componentStack
    );
  }

  componentDidUpdate(prevProps: WorkspaceErrorBoundaryProps): void {
    if (
      (prevProps.mode !== this.props.mode || prevProps.moduleKey !== this.props.moduleKey) &&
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
    return props.moduleKey ?? `workspace:${props.mode}`;
  }

  private handleRetry = (): void => {
    resetLazyModule(this.resolveModuleKey());
    this.setState((prev) => ({
      hasError: false,
      error: null,
      retryNonce: prev.retryNonce + 1,
    }));
  };

  private handleReturnToDesk = (): void => {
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
        '../../engine/portableVaultArchive'
      );
      await exportEmergencyStudioBackupZip();
    } catch (err) {
      console.warn('[INKTROPE Workspace Backup Fallback]', err);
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
        className="flex-1 flex items-center justify-center p-6 desk-surface-mat text-desk-text"
      >
        <div className="w-full max-w-lg rounded-3xl bg-desk-surface border-2 border-ink-brass/70 shadow-2xl p-6 text-center space-y-4">
          <div className="w-12 h-12 rounded-2xl bg-ink-brass/20 border border-ink-brass mx-auto flex items-center justify-center">
            {chunkError ? (
              <WifiOff className="w-6 h-6 text-ink-brass" />
            ) : (
              <ShieldAlert className="w-6 h-6 text-ink-vermilion" />
            )}
          </div>

          <div className="space-y-1.5">
            <h2 className="text-lg font-extrabold text-desk-text">{titleText}</h2>
            <p className="text-xs text-desk-muted leading-relaxed">{descText}</p>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
            <button
              type="button"
              onClick={this.handleRetry}
              className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl bg-ink-vermilion text-white text-xs font-extrabold inline-flex items-center justify-center gap-1.5 hover:brightness-110 shadow transition-all"
            >
              <RefreshCw className="w-4 h-4" />
              <span>{translate(locale, 'errWorkspaceRetryBtn')}</span>
            </button>

            <button
              type="button"
              disabled={this.state.backupBusy}
              onClick={() => void this.handleDownloadBackup()}
              className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl console-well border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text inline-flex items-center justify-center gap-1.5 disabled:opacity-60 transition-colors"
            >
              <Download className="w-4 h-4 text-ink-brass" />
              <span>{translate(locale, 'storageDownloadBackupBtn')}</span>
            </button>

            <button
              type="button"
              onClick={this.handleReturnToDesk}
              className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl console-well border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text inline-flex items-center justify-center gap-1.5 transition-colors"
            >
              <Home className="w-4 h-4" />
              <span>{translate(locale, 'errWorkspaceBackDeskBtn')}</span>
            </button>
          </div>
        </div>
      </div>
    );
  }
}

export interface ConsoleBarErrorBoundaryProps {
  locale: StudioLocale;
  moduleKey?: string;
  onReturnToDesk: () => void;
  children: ReactNode;
}

interface ConsoleBarErrorBoundaryState {
  hasError: boolean;
  error: unknown;
  retryNonce: number;
}

/**
 * Slim h-14 header recovery boundary for `TopConsoleBar`:
 * Ensures a header chunk/render failure never unmounts the active drawing canvas underneath.
 */
export class ConsoleBarErrorBoundary extends Component<
  ConsoleBarErrorBoundaryProps,
  ConsoleBarErrorBoundaryState
> {
  state: ConsoleBarErrorBoundaryState = {
    hasError: false,
    error: null,
    retryNonce: 0,
  };

  static getDerivedStateFromError(error: unknown): Partial<ConsoleBarErrorBoundaryState> {
    return {
      hasError: true,
      error,
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('[INKTROPE ConsoleBar Recovery]', error, info.componentStack);
  }

  componentDidUpdate(prevProps: ConsoleBarErrorBoundaryProps): void {
    if (prevProps.moduleKey !== this.props.moduleKey && this.state.hasError) {
      resetLazyModule(prevProps.moduleKey ?? 'shell:top-console');
      this.setState({ hasError: false, error: null });
    }
  }

  componentWillUnmount(): void {
    if (this.state.hasError) {
      resetLazyModule(this.resolveModuleKey());
    }
  }

  private resolveModuleKey(): string {
    return this.props.moduleKey ?? 'shell:top-console';
  }

  private handleRetry = (): void => {
    resetLazyModule(this.resolveModuleKey());
    this.setState((prev) => ({
      hasError: false,
      error: null,
      retryNonce: prev.retryNonce + 1,
    }));
  };

  private handleReturnToDesk = (): void => {
    resetLazyModule(this.resolveModuleKey());
    this.setState({ hasError: false, error: null });
    this.props.onReturnToDesk();
  };

  render() {
    if (!this.state.hasError) {
      return <Fragment key={this.state.retryNonce}>{this.props.children}</Fragment>;
    }

    const { locale } = this.props;
    const chunkError = isChunkLoadError(this.state.error);
    const statusLabel = chunkError
      ? translate(locale, 'errChunkOfflineTitle')
      : translate(locale, 'errModalTitle');

    return (
      <header
        role="alert"
        className="h-14 px-2 sm:px-3 border-b border-desk-border bg-desk-surface flex items-center justify-between gap-2 shrink-0 select-none z-30 text-desk-text"
      >
        <button
          type="button"
          onClick={this.handleReturnToDesk}
          className="min-w-[44px] min-h-[44px] px-3 rounded-xl console-well border border-desk-border hover:border-ink-brass text-xs font-semibold text-desk-text inline-flex items-center justify-center gap-1.5 transition-colors shrink-0"
        >
          <ArrowLeft className="w-4 h-4 shrink-0" />
          <span>{translate(locale, 'errWorkspaceBackDeskBtn')}</span>
        </button>

        <span className="text-xs font-semibold text-desk-muted truncate">{statusLabel}</span>

        <button
          type="button"
          onClick={this.handleRetry}
          className="min-w-[44px] min-h-[44px] px-3 rounded-xl bg-ink-vermilion text-white text-xs font-extrabold inline-flex items-center justify-center gap-1.5 hover:brightness-110 shadow shrink-0"
        >
          <RefreshCw className="w-4 h-4 shrink-0" />
          <span>{translate(locale, 'errModalRetryBtn')}</span>
        </button>
      </header>
    );
  }
}

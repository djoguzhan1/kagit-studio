import { Component, Fragment, useId, useRef, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, RefreshCw, WifiOff, X } from 'lucide-react';
import type { StudioLocale } from '../../types/studio';
import { translate } from '../../i18n/translations';
import { useModalA11y } from '../../hooks/useModalA11y';
import { isChunkLoadError, resetLazyModule } from '../../engine/lazyWithRetry';

export interface ModalErrorBoundaryProps {
  moduleKey: string;
  locale: StudioLocale;
  onClose: () => void;
  title?: string;
  children: ReactNode;
}

interface ModalErrorBoundaryState {
  hasError: boolean;
  error: unknown;
  retryNonce: number;
}

interface ModalErrorDialogCardProps {
  locale: StudioLocale;
  chunkError: boolean;
  customTitle?: string;
  onRetry: () => void;
  onClose: () => void;
}

function ModalErrorDialogCard({
  locale,
  chunkError,
  customTitle,
  onRetry,
  onClose,
}: ModalErrorDialogCardProps) {
  const headingId = useId();
  const descId = useId();
  const retryBtnRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useModalA11y<HTMLDivElement>({
    open: true,
    onClose,
    modal: true,
    initialFocusRef: retryBtnRef,
  });

  const resolvedTitle = chunkError
    ? translate(locale, 'errChunkOfflineTitle')
    : customTitle || translate(locale, 'errModalTitle');
  const resolvedDesc = chunkError
    ? translate(locale, 'errChunkOfflineDesc')
    : translate(locale, 'errModalDesc');
  const closeLabel = translate(locale, 'errModalCloseBtn');

  return (
    <div
      className="fixed inset-0 z-[70] bg-black/60 backdrop-blur-sm flex items-center justify-center p-4 text-desk-text"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={headingId}
        aria-describedby={descId}
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md rounded-3xl bg-desk-surface border-2 border-ink-brass/70 shadow-2xl p-6 space-y-4 relative"
      >
        <button
          type="button"
          onClick={onClose}
          aria-label={closeLabel}
          title={closeLabel}
          className="absolute top-3.5 right-3.5 min-w-[44px] min-h-[44px] rounded-xl console-well border border-desk-border hover:border-ink-brass text-desk-muted hover:text-desk-text inline-flex items-center justify-center transition-colors"
        >
          <X className="w-4 h-4" />
        </button>

        <div className="w-12 h-12 rounded-2xl bg-ink-brass/20 border border-ink-brass flex items-center justify-center">
          {chunkError ? (
            <WifiOff className="w-6 h-6 text-ink-brass" />
          ) : (
            <AlertTriangle className="w-6 h-6 text-ink-vermilion" />
          )}
        </div>

        <div className="space-y-1.5 pr-10">
          <h2 id={headingId} className="text-base font-extrabold text-desk-text">
            {resolvedTitle}
          </h2>
          <p id={descId} className="text-xs text-desk-muted leading-relaxed">
            {resolvedDesc}
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2.5 pt-2">
          <button
            type="button"
            onClick={onClose}
            className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl console-well border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text inline-flex items-center justify-center gap-1.5 transition-colors"
          >
            <X className="w-4 h-4" />
            <span>{closeLabel}</span>
          </button>

          <button
            ref={retryBtnRef}
            type="button"
            onClick={onRetry}
            className="min-h-[44px] min-w-[44px] px-4 py-2 rounded-xl bg-ink-vermilion text-white text-xs font-extrabold inline-flex items-center justify-center gap-1.5 hover:brightness-110 shadow transition-all"
          >
            <RefreshCw className="w-4 h-4" />
            <span>{translate(locale, 'errModalRetryBtn')}</span>
          </button>
        </div>
      </div>
    </div>
  );
}

/**
 * Granular pure-props error boundary for optional modals & overlays.
 * Prevents a modal crash or offline lazy-chunk failure from unmounting the active studio canvas.
 */
export class ModalErrorBoundary extends Component<
  ModalErrorBoundaryProps,
  ModalErrorBoundaryState
> {
  state: ModalErrorBoundaryState = {
    hasError: false,
    error: null,
    retryNonce: 0,
  };

  static getDerivedStateFromError(error: unknown): Partial<ModalErrorBoundaryState> {
    return {
      hasError: true,
      error,
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[INKTROPE Modal Recovery:${this.props.moduleKey}]`, error, info.componentStack);
  }

  componentDidUpdate(prevProps: ModalErrorBoundaryProps): void {
    if (prevProps.moduleKey !== this.props.moduleKey && this.state.hasError) {
      resetLazyModule(prevProps.moduleKey);
      this.setState({ hasError: false, error: null });
    }
  }

  componentWillUnmount(): void {
    if (this.state.hasError) {
      resetLazyModule(this.props.moduleKey);
    }
  }

  private handleRetry = (): void => {
    resetLazyModule(this.props.moduleKey);
    this.setState((prev) => ({
      hasError: false,
      error: null,
      retryNonce: prev.retryNonce + 1,
    }));
  };

  private handleClose = (): void => {
    resetLazyModule(this.props.moduleKey);
    this.setState({ hasError: false, error: null });
    this.props.onClose();
  };

  render() {
    if (this.state.hasError) {
      return (
        <ModalErrorDialogCard
          locale={this.props.locale}
          chunkError={isChunkLoadError(this.state.error)}
          customTitle={this.props.title}
          onRetry={this.handleRetry}
          onClose={this.handleClose}
        />
      );
    }

    return <Fragment key={this.state.retryNonce}>{this.props.children}</Fragment>;
  }
}

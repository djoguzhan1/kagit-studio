import { Component, Fragment, useId, useRef, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, RefreshCw, WifiOff, X } from 'lucide-react';
import type { StudioLocale } from '../../types/studio';
import { translate } from '../../i18n/translations';
import { useModalA11y } from '../../hooks/useModalA11y';
import { isChunkLoadError, resetLazyModule } from '../../platform/lazyWithRetry';
import { AtelierButton } from './AtelierButton';
import { PegbarStrip } from './PegbarStrip';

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
      className="fixed inset-0 z-[60] flex items-center justify-center bg-black/75 p-4 text-ink-primary backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={headingId}
        aria-describedby={descId}
        onClick={(e) => e.stopPropagation()}
        className="atelier-pop-in relative w-full max-w-md space-y-4 rounded-3xl border border-[var(--glass-border)] bg-paper p-6 shadow-2xl"
      >
        <PegbarStrip align="start" />

        <AtelierButton
          variant="ghost"
          size="sm"
          iconOnly
          onClick={onClose}
          aria-label={closeLabel}
          title={closeLabel}
          className="absolute right-3.5 top-3.5"
        >
          <X className="h-4 w-4 shrink-0" aria-hidden="true" />
        </AtelierButton>

        <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-status-warn/40 bg-status-warn/10 text-status-warn">
          {chunkError ? (
            <WifiOff className="h-6 w-6" aria-hidden="true" />
          ) : (
            <AlertTriangle className="h-6 w-6 text-accent-vermilion" aria-hidden="true" />
          )}
        </div>

        <div className="space-y-1.5 pr-10">
          <h2 id={headingId} className="text-base font-extrabold text-ink-primary">
            {resolvedTitle}
          </h2>
          <p id={descId} className="text-xs leading-relaxed text-ink-muted">
            {resolvedDesc}
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2.5 pt-2">
          <AtelierButton variant="secondary" size="md" onClick={onClose}>
            <X className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{closeLabel}</span>
          </AtelierButton>

          <AtelierButton ref={retryBtnRef} variant="primary" size="md" onClick={onRetry}>
            <RefreshCw className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{translate(locale, 'errModalRetryBtn')}</span>
          </AtelierButton>
        </div>
      </div>
    </div>
  );
}

/**
 * Granular pure-props error boundary for dialogs.
 * Isolates dialog or offline load failures without unmounting the active view.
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

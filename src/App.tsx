import { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { RefreshCw, X } from 'lucide-react';
import {
  flushActiveCanvasNow,
  flushScheduledPersistNow,
  useStudioStore,
} from './store/useStudioStore';
import StudioDeskHub from './components/desk/StudioDeskHub';
import { StudioTransitionOverlay } from './components/ui/StudioTransitionOverlay';
import { StorageHealthBanner } from './components/ui/StorageHealthBanner';
import {
  ConsoleBarErrorBoundary,
  WorkspaceErrorBoundary,
} from './components/ui/WorkspaceErrorBoundary';
import { ModalErrorBoundary } from './components/ui/ModalErrorBoundary';
import { lazyWithRetry } from './engine/lazyWithRetry';
import {
  CHARACTER_3D_STUDIO_MODULE_KEY,
  STUDIO_WORKSPACE_MODULE_KEYS,
  lazyCharacter3DStudio,
  lazyStudioWorkspaces,
  preloadStudioModule,
} from './engine/studioModuleLoaders';
import { is3dRigEnabled, setFeatureFlagOverride } from './config/featureFlags';
import { fetchGoogleOAuthLinkStatus } from './engine/cloudSync';
import { useT } from './i18n/translations';

export { preloadStudioModule };

const TOP_CONSOLE_MODULE_KEY = 'shell:top-console';
const EXPORT_MODAL_MODULE_KEY = 'modal:export';
const GUIDE_OVERLAY_MODULE_KEY = 'modal:guide-overlay';
const OVERVIEW_SHOW_MODULE_KEY = 'modal:overview-show';
const LEGAL_MODAL_MODULE_KEY = 'modal:legal';
const ACCOUNT_MODAL_MODULE_KEY = 'modal:account';

const TopConsoleBar = lazyWithRetry(
  TOP_CONSOLE_MODULE_KEY,
  () => import('./components/studio/TopConsoleBar')
);
const DrawWorkspace = lazyStudioWorkspaces.draw;
const PaperCameraStudio = lazyStudioWorkspaces.paper;
const PuppetStudio = lazyStudioWorkspaces.puppet;
const Character3DStudio = lazyCharacter3DStudio;
const FilmDirectorStudio = lazyStudioWorkspaces.film;

const ExportModal = lazyWithRetry(
  EXPORT_MODAL_MODULE_KEY,
  () => import('./components/export/ExportModal')
);
const StudioGuideOverlay = lazyWithRetry(
  GUIDE_OVERLAY_MODULE_KEY,
  () => import('./components/guide/StudioGuideOverlay')
);
const StudioOverviewShow = lazyWithRetry(
  OVERVIEW_SHOW_MODULE_KEY,
  () => import('./components/guide/StudioOverviewShow')
);
const LegalPolicyModal = lazyWithRetry(
  LEGAL_MODAL_MODULE_KEY,
  () => import('./components/legal/LegalPolicyModal')
);
const AccountModal = lazyWithRetry(
  ACCOUNT_MODAL_MODULE_KEY,
  () => import('./components/account/AccountModal')
);

interface SwUpdateWindow extends Window {
  __inktropeSwUpdateReady?: boolean;
  __inktropeApplySwUpdate?: () => void | Promise<void>;
  __inktropeSwReloaded?: boolean;
}

export interface GentleSwReloadDeps {
  flushCanvas: (opts?: { timeoutMs?: number }) => Promise<unknown>;
  flushPersist: () => Promise<unknown>;
  applySwUpdate?: () => void | Promise<void>;
  reloadPage: () => void;
  addControllerChangeListener?: (cb: () => void) => () => void;
  flushTimeoutMs?: number;
  controllerFallbackMs?: number;
}

export async function performGentleSwReload(deps: GentleSwReloadDeps): Promise<void> {
  const flushCeilingMs = Math.min(1_500, Math.max(20, deps.flushTimeoutMs ?? 1_400));
  const fallbackMs = Math.min(600, Math.max(10, deps.controllerFallbackMs ?? 400));

  let flushTimer: ReturnType<typeof setTimeout> | null = null;
  try {
    const flushWork = (async () => {
      await deps.flushCanvas({ timeoutMs: Math.min(1_200, flushCeilingMs) });
      await deps.flushPersist();
    })();
    flushWork.catch(() => undefined);

    await Promise.race([
      flushWork,
      new Promise<void>((resolve) => {
        flushTimer = setTimeout(resolve, flushCeilingMs);
      }),
    ]);
  } catch {
    // ignore flush error before user-requested refresh
  } finally {
    if (flushTimer !== null) {
      clearTimeout(flushTimer);
      flushTimer = null;
    }
  }

  await new Promise<void>((resolve) => {
    let reloaded = false;
    let fallbackTimer: ReturnType<typeof setTimeout> | null = null;
    let detachControllerListener: (() => void) | undefined;

    const triggerReloadOnce = () => {
      if (reloaded) return;
      reloaded = true;
      if (fallbackTimer !== null) {
        clearTimeout(fallbackTimer);
        fallbackTimer = null;
      }
      try {
        detachControllerListener?.();
      } catch {
        // ignore
      }
      try {
        deps.reloadPage();
      } finally {
        resolve();
      }
    };

    try {
      if (deps.addControllerChangeListener) {
        detachControllerListener = deps.addControllerChangeListener(triggerReloadOnce);
      }
    } catch {
      // ignore restricted SW container
    }

    fallbackTimer = setTimeout(triggerReloadOnce, fallbackMs);

    try {
      void Promise.resolve(deps.applySwUpdate?.()).catch(() => undefined);
    } catch {
      // ignore SW postMessage failure; fallback timer still completes reload
    }
  });
}

function StudioModuleLoader({ label }: { label: string }) {
  return (
    <div className="flex-1 flex flex-col items-center justify-center gap-3 desk-surface-mat">
      <div className="w-9 h-9 rounded-xl bg-[#F7F3E9] border border-desk-border shadow-md flex items-center justify-center">
        <span className="w-2.5 h-2.5 rounded-full bg-ink-vermilion animate-pulse" />
      </div>
      <p className="font-mono text-xs text-desk-muted">{label}</p>
    </div>
  );
}

function stripAuthQueryParamsSafely(): void {
  if (typeof window === 'undefined' || !window.location.search) return;
  try {
    const sp = new URLSearchParams(window.location.search);
    if (!sp.has('auth') && !sp.has('auth_error')) return;
    sp.delete('auth');
    sp.delete('auth_error');
    const clean = sp.toString();
    const nextUrl = `${window.location.pathname}${clean ? `?${clean}` : ''}${window.location.hash}`;
    window.history.replaceState({}, '', nextUrl);
  } catch {
    // ignore restricted History API environments
  }
}

export default function App() {
  const {
    ready,
    mode,
    locale,
    bootstrap,
    setMode,
    exportOpen,
    setExportOpen,
    activeTourMode,
    stopTour,
    overviewShowOpen,
    setOverviewShowOpen,
    legalOpen,
    closeLegal,
    accountModalOpen,
    openAccountModal,
    closeAccountModal,
    storageHealth,
    storageBannerDismissed,
    dismissStorageBanner,
    retryStoragePersistNow,
    downloadEmergencyBackupZip,
    toast,
    clearToast,
  } = useStudioStore();
  const t = useT();

  const [swUpdateReady, setSwUpdateReady] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return Boolean((window as SwUpdateWindow).__inktropeSwUpdateReady);
  });
  const [swReloading, setSwReloading] = useState(false);
  const swReloadingRef = useRef(false);
  const [use3dRig, setUse3dRig] = useState<boolean>(() => {
    if (typeof window !== 'undefined' && window.location.search) {
      try {
        const sp = new URLSearchParams(window.location.search);
        if (sp.get('rig3d') === '1') {
          setFeatureFlagOverride({ USE_3D_RIG: true });
          return true;
        }
      } catch {
        // ignore URL parse error
      }
    }
    return is3dRigEnabled();
  });

  useEffect(() => {
    if (typeof window !== 'undefined' && window.location.search) {
      try {
        const sp = new URLSearchParams(window.location.search);
        if (sp.get('rig3d') === '1' && !is3dRigEnabled()) {
          setFeatureFlagOverride({ USE_3D_RIG: true });
          setUse3dRig(true);
        }
      } catch {
        // ignore URL parse error
      }
    }
  }, []);

  const handleSwitchTo3dRig = useCallback(() => {
    setFeatureFlagOverride({ USE_3D_RIG: true });
    setUse3dRig(true);
  }, []);

  const handleSwitchTo25dRig = useCallback(() => {
    setFeatureFlagOverride({ USE_3D_RIG: false });
    setUse3dRig(false);
  }, []);

  useEffect(() => {
    let initialAuthParam: string | null = null;
    if (typeof window !== 'undefined' && window.location.search) {
      try {
        initialAuthParam = new URLSearchParams(window.location.search).get('auth');
      } catch {
        initialAuthParam = null;
      }
    }

    // Start bootstrap first so `/?auth=ok` is observed synchronously before query cleanup
    void bootstrap();
    stripAuthQueryParamsSafely();

    if (initialAuthParam === 'link_prompt') {
      openAccountModal();
      void fetchGoogleOAuthLinkStatus()
        .then((promptState) => {
          if (promptState.pending) {
            useStudioStore.setState({
              oauthLinkPrompt: promptState,
              accountModalOpen: true,
            });
          }
        })
        .catch(() => {});
    } else if (initialAuthParam === 'ok') {
      void fetchGoogleOAuthLinkStatus()
        .then((promptState) => {
          if (promptState.pending) {
            useStudioStore.setState({
              oauthLinkPrompt: promptState,
              accountModalOpen: true,
            });
          }
        })
        .catch(() => {});
    }
  }, [bootstrap, openAccountModal]);

  useEffect(() => {
    if (typeof window === 'undefined') return undefined;
    const onSwReady = () => {
      setSwUpdateReady(true);
    };
    window.addEventListener('inktrope:sw-update-ready', onSwReady);
    if ((window as SwUpdateWindow).__inktropeSwUpdateReady) {
      setSwUpdateReady(true);
    }
    return () => {
      window.removeEventListener('inktrope:sw-update-ready', onSwReady);
    };
  }, []);

  const handleReturnToDesk = useCallback(() => {
    setMode('desk');
  }, [setMode]);

  const handleCloseExport = useCallback(() => {
    setExportOpen(false);
  }, [setExportOpen]);

  const handleCloseOverviewShow = useCallback(() => {
    setOverviewShowOpen(false);
  }, [setOverviewShowOpen]);

  const handleDownloadEmergencyBackup = useCallback(async (): Promise<void> => {
    await downloadEmergencyBackupZip();
  }, [downloadEmergencyBackupZip]);

  const handleRetryStoragePersist = useCallback(async (): Promise<void> => {
    await retryStoragePersistNow();
  }, [retryStoragePersistNow]);

  const handleGentleSwReload = useCallback(async () => {
    if (swReloadingRef.current) return;
    swReloadingRef.current = true;
    setSwReloading(true);
    const swWin = (typeof window !== 'undefined' ? window : undefined) as
      | SwUpdateWindow
      | undefined;

    await performGentleSwReload({
      flushCanvas: flushActiveCanvasNow,
      flushPersist: flushScheduledPersistNow,
      applySwUpdate: () => swWin?.__inktropeApplySwUpdate?.(),
      reloadPage: () => {
        if (!swWin || swWin.__inktropeSwReloaded) return;
        swWin.__inktropeSwReloaded = true;
        swWin.location.reload();
      },
      addControllerChangeListener: (cb) => {
        try {
          const sw =
            typeof navigator !== 'undefined' && 'serviceWorker' in navigator
              ? navigator.serviceWorker
              : undefined;
          if (!sw || typeof sw.addEventListener !== 'function') return () => {};
          sw.addEventListener('controllerchange', cb, { once: true });
          return () => {
            try {
              sw.removeEventListener('controllerchange', cb);
            } catch {
              // ignore
            }
          };
        } catch {
          return () => {};
        }
      },
    });
  }, []);

  const showStorageBanner =
    !storageBannerDismissed ||
    storageHealth.mode === 'memory-fallback' ||
    Boolean(storageHealth.unsavedRamMirrorActive) ||
    storageHealth.reason === 'quota-exceeded';

  if (!ready && mode !== 'desk') {
    return (
      <div className="min-h-screen desk-workbench-mat flex flex-col items-center justify-center gap-3">
        <div className="w-10 h-10 rounded-xl bg-[#F7F3E9] border border-desk-border shadow-lg flex items-center justify-center">
          <span className="w-3 h-3 rounded-full bg-ink-vermilion animate-pulse" />
        </div>
        <p className="font-mono text-xs text-desk-muted">{t('loadingDesk')}</p>
      </div>
    );
  }

  return (
    <div className="h-[100dvh] flex flex-col overflow-hidden bg-desk-bg text-desk-text">
      {showStorageBanner && (
        <StorageHealthBanner
          health={storageHealth}
          locale={locale}
          onDownloadEmergencyBackup={handleDownloadEmergencyBackup}
          onRetrySave={handleRetryStoragePersist}
          onExportQuarantine={
            storageHealth.quarantinedCount > 0 ? handleDownloadEmergencyBackup : undefined
          }
          onDismiss={dismissStorageBanner}
        />
      )}

      {mode === 'desk' ? (
        <WorkspaceErrorBoundary
          mode="desk"
          moduleKey="workspace:desk"
          locale={locale}
          onReturnToDesk={handleReturnToDesk}
          onDownloadBackup={handleDownloadEmergencyBackup}
        >
          <div className="flex-1 overflow-y-auto lg:overflow-hidden">
            <StudioDeskHub />
          </div>
        </WorkspaceErrorBoundary>
      ) : (
        <>
          <ConsoleBarErrorBoundary
            locale={locale}
            moduleKey={TOP_CONSOLE_MODULE_KEY}
            onReturnToDesk={handleReturnToDesk}
          >
            <Suspense
              fallback={
                <div className="h-14 shrink-0 border-b border-desk-border/85 bg-desk-surface/95" />
              }
            >
              <TopConsoleBar />
            </Suspense>
          </ConsoleBarErrorBoundary>

          <WorkspaceErrorBoundary
            mode={mode}
            moduleKey={
              mode === 'puppet' && use3dRig
                ? CHARACTER_3D_STUDIO_MODULE_KEY
                : STUDIO_WORKSPACE_MODULE_KEYS[mode]
            }
            locale={locale}
            onReturnToDesk={handleReturnToDesk}
            onDownloadBackup={handleDownloadEmergencyBackup}
          >
            {mode === 'draw' && (
              <Suspense fallback={<StudioModuleLoader label={t('loadingDraw')} />}>
                <DrawWorkspace />
              </Suspense>
            )}

            {mode === 'paper' && (
              <Suspense fallback={<StudioModuleLoader label={t('loadingPaper')} />}>
                <PaperCameraStudio />
              </Suspense>
            )}

            {mode === 'puppet' &&
              (use3dRig ? (
                <div className="flex-1 min-h-0 overflow-y-auto flex flex-col">
                  <Suspense fallback={<StudioModuleLoader label={t('loadingPuppet')} />}>
                    <Character3DStudio onSwitchTo25d={handleSwitchTo25dRig} />
                  </Suspense>
                </div>
              ) : (
                <>
                  <Suspense fallback={<StudioModuleLoader label={t('loadingPuppet')} />}>
                    <PuppetStudio />
                  </Suspense>
                  <button
                    type="button"
                    data-testid="canary-switch-to-3d"
                    onClick={handleSwitchTo3dRig}
                    className="fixed bottom-20 lg:bottom-4 right-3 sm:right-4 z-[45] px-3 py-1.5 rounded-full bg-desk-panel/95 backdrop-blur-md border border-ink-brass/60 text-ink-brass hover:bg-ink-brass hover:text-neutral-950 text-[11px] font-bold shadow-lg transition-colors inline-flex items-center gap-1.5"
                  >
                    <span>{t('rig3dSwitchTo3d')}</span>
                  </button>
                </>
              ))}

            {mode === 'film' && (
              <Suspense fallback={<StudioModuleLoader label={t('loadingFilm')} />}>
                <FilmDirectorStudio />
              </Suspense>
            )}
          </WorkspaceErrorBoundary>
        </>
      )}

      {exportOpen && (
        <ModalErrorBoundary
          moduleKey={EXPORT_MODAL_MODULE_KEY}
          locale={locale}
          onClose={handleCloseExport}
        >
          <Suspense fallback={null}>
            <ExportModal />
          </Suspense>
        </ModalErrorBoundary>
      )}

      <StudioTransitionOverlay mode={mode} />

      {activeTourMode && (
        <ModalErrorBoundary
          moduleKey={GUIDE_OVERLAY_MODULE_KEY}
          locale={locale}
          onClose={stopTour}
        >
          <Suspense fallback={null}>
            <StudioGuideOverlay />
          </Suspense>
        </ModalErrorBoundary>
      )}

      {overviewShowOpen && (
        <ModalErrorBoundary
          moduleKey={OVERVIEW_SHOW_MODULE_KEY}
          locale={locale}
          onClose={handleCloseOverviewShow}
        >
          <Suspense fallback={null}>
            <StudioOverviewShow />
          </Suspense>
        </ModalErrorBoundary>
      )}

      {legalOpen && (
        <ModalErrorBoundary
          moduleKey={LEGAL_MODAL_MODULE_KEY}
          locale={locale}
          onClose={closeLegal}
        >
          <Suspense fallback={null}>
            <LegalPolicyModal />
          </Suspense>
        </ModalErrorBoundary>
      )}

      {accountModalOpen && (
        <ModalErrorBoundary
          moduleKey={ACCOUNT_MODAL_MODULE_KEY}
          locale={locale}
          onClose={closeAccountModal}
        >
          <Suspense fallback={null}>
            <AccountModal />
          </Suspense>
        </ModalErrorBoundary>
      )}

      {/* Gentle non-disruptive Service Worker update notice — NEVER auto-reloads active canvas! */}
      {swUpdateReady && !toast && (
        <div
          role="status"
          aria-live="polite"
          className="toast-pop-in fixed bottom-28 lg:bottom-4 right-3 sm:right-4 z-[58] max-w-[calc(100vw-1.5rem)] sm:max-w-md px-3.5 py-2 rounded-2xl bg-desk-panel/95 backdrop-blur-md border border-ink-brass/70 shadow-2xl flex items-center gap-2.5"
        >
          <span className="hardware-led" data-on="emerald" />
          <span className="text-xs font-semibold text-desk-text flex-1 min-w-0">
            {t('swUpdateReadyToast')}
          </span>
          <button
            type="button"
            disabled={swReloading}
            onClick={() => void handleGentleSwReload()}
            className="min-h-[36px] px-2.5 py-1 rounded-xl bg-ink-brass text-neutral-950 text-[11px] font-extrabold inline-flex items-center gap-1 hover:brightness-105 shrink-0 disabled:opacity-60"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${swReloading ? 'animate-spin' : ''}`} />
            <span>{t('swUpdateReloadBtn')}</span>
          </button>
          <button
            type="button"
            onClick={() => {
              (window as SwUpdateWindow).__inktropeSwUpdateReady = false;
              setSwUpdateReady(false);
            }}
            aria-label={t('storageDismissBannerBtn')}
            className="min-w-[32px] min-h-[32px] p-1 rounded-lg text-desk-muted hover:text-desk-text inline-flex items-center justify-center shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Tactile Studio Toast — docked safely above bottom timeline on mobile (<1024px) so top ToolDeck is NEVER occluded! */}
      {toast && (
        <div
          onClick={clearToast}
          role="status"
          aria-live="polite"
          className="toast-pop-in fixed bottom-28 lg:bottom-auto lg:top-16 left-1/2 -translate-x-1/2 z-[60] max-w-[calc(100vw-1.5rem)] sm:max-w-md px-4 py-2 rounded-2xl bg-desk-panel/95 backdrop-blur-md border border-desk-border shadow-2xl flex items-center gap-2.5 cursor-pointer"
        >
          <span
            className="hardware-led"
            data-on={
              toast.tone === 'error'
                ? 'vermilion'
                : toast.tone === 'info'
                  ? 'amber'
                  : 'emerald'
            }
          />
          <span className="text-xs font-semibold text-desk-text">{toast.message}</span>
        </div>
      )}
    </div>
  );
}

import { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { ShieldCheck } from 'lucide-react';
import {
  flushScheduledPersistNow,
  useStudioStore,
  type AppSurface,
} from './store/useStudioStore';
import { AppHeader } from './components/layout/AppHeader';
import { SwUpdateBanner } from './components/layout/SwUpdateBanner';
import { StorageHealthBanner } from './components/ui/StorageHealthBanner';
import { WorkspaceErrorBoundary } from './components/ui/WorkspaceErrorBoundary';
import { ModalErrorBoundary } from './components/ui/ModalErrorBoundary';
import { ShowcaseHome } from './components/showcase/ShowcaseHome';
import {
  ACCOUNT_MODAL_MODULE_KEY,
  ACTOR_STUDIO_MODULE_KEY,
  CAST_ROSTER_MODULE_KEY,
  LEGAL_MODAL_MODULE_KEY,
  SHARE_SHOWCASE_MODULE_KEY,
  lazyAccountModal,
  lazyActorStudioView,
  lazyCastRosterView,
  lazyLegalPolicyModal,
  lazyShareShowcaseView,
} from './platform/moduleLoaders';
import { fetchGoogleOAuthLinkStatus } from './platform/cloudSync';
import { stripShareHashPrefix } from './platform/legacyStorageMigration';
import { useT } from './i18n/translations';

const AccountModal = lazyAccountModal;
const LegalPolicyModal = lazyLegalPolicyModal;
const CastRosterView = lazyCastRosterView;
const ActorStudioView = lazyActorStudioView;
const ShareShowcaseView = lazyShareShowcaseView;

interface SwUpdateWindow extends Window {
  __inktropeSwUpdateReady?: boolean;
  __inktropeApplySwUpdate?: () => void | Promise<void>;
  __inktropeSwReloaded?: boolean;
}

export interface GentleSwReloadDeps {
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
    const flushWork = Promise.resolve(deps.flushPersist());
    flushWork.catch(() => undefined);

    await Promise.race([
      flushWork,
      new Promise<void>((resolve) => {
        flushTimer = setTimeout(resolve, flushCeilingMs);
      }),
    ]);
  } catch {
    // Ignore flush errors before user-requested refresh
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
      // Ignore restricted environments
    }

    fallbackTimer = setTimeout(triggerReloadOnce, fallbackMs);

    try {
      void Promise.resolve(deps.applySwUpdate?.()).catch(() => undefined);
    } catch {
      // Fallback timer still completes reload
    }
  });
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
    // Ignore restricted history environments
  }
}

export interface ParsedRoute {
  surface: AppSurface;
  actorId: string | null;
  shareId: string | null;
  redirectPath: string | null;
}

export function resolveAppRoute(
  pathname: string,
  search = '',
  hash = ''
): ParsedRoute {
  const clean = pathname.replace(/\/+$/, '') || '/';

  // Legacy `/?s=<id>` -> clean `/s/<id>` canonical redirect
  if (search) {
    try {
      const sp = new URLSearchParams(search);
      const legacyShare = sp.get('s')?.trim();
      if (legacyShare && (clean === '/' || clean === '')) {
        const nextPath = `/s/${encodeURIComponent(legacyShare)}`;
        return {
          surface: 'share',
          actorId: null,
          shareId: legacyShare,
          redirectPath: `${nextPath}${hash || ''}`,
        };
      }
    } catch {
      // ignore malformed query strings
    }
  }

  if (clean === '/cast') {
    return { surface: 'cast', actorId: null, shareId: null, redirectPath: null };
  }

  if (clean.startsWith('/studio/')) {
    const rawId = clean.slice('/studio/'.length);
    if (rawId) {
      let decoded = rawId;
      try {
        decoded = decodeURIComponent(rawId);
      } catch {
        decoded = rawId;
      }
      return { surface: 'studio', actorId: decoded, shareId: null, redirectPath: null };
    }
  }

  if (clean.startsWith('/s/')) {
    const rawShareId = clean.slice('/s/'.length);
    if (rawShareId) {
      let decoded = rawShareId;
      try {
        decoded = decodeURIComponent(rawShareId);
      } catch {
        decoded = rawShareId;
      }
      return { surface: 'share', actorId: null, shareId: decoded, redirectPath: null };
    }
  }

  // Offline `#inktrope=<token>` (or legacy migrated hash prefix) showcase link on `/`
  if (clean === '/' && hash) {
    const stripped = stripShareHashPrefix(hash);
    if (stripped.prefix && stripped.token.trim().length > 0) {
      return { surface: 'share', actorId: null, shareId: null, redirectPath: null };
    }
  }

  return { surface: 'showcase', actorId: null, shareId: null, redirectPath: null };
}

export function buildAppPath(
  surface: AppSurface,
  activeActorId: string | null,
  activeShareId: string | null = null
): string {
  if (surface === 'cast') return '/cast';
  if (surface === 'studio' && activeActorId) {
    return `/studio/${encodeURIComponent(activeActorId)}`;
  }
  if (surface === 'share' && activeShareId) {
    return `/s/${encodeURIComponent(activeShareId)}`;
  }
  return '/';
}

export function resolveNextHistoryUrl(params: {
  surface: AppSurface;
  activeActorId: string | null;
  activeShareId: string | null;
  currentPathname: string;
  currentSearch: string;
  currentHash: string;
}): string | null {
  const nextPath = buildAppPath(params.surface, params.activeActorId, params.activeShareId);
  const keepSearch = params.surface === 'showcase' ? params.currentSearch : '';
  const hasShareHash = Boolean(stripShareHashPrefix(params.currentHash).prefix);
  const nextHash = hasShareHash ? '' : params.currentHash;
  if (
    params.currentPathname === nextPath &&
    params.currentSearch === keepSearch &&
    params.currentHash === nextHash
  ) {
    return null;
  }
  return `${nextPath}${keepSearch}${nextHash}`;
}

export default function App() {
  const {
    ready,
    actors,
    activeActorId,
    activeSurface,
    activeShareId,
    locale,
    bootstrap,
    setSurface,
    setActiveActor,
    legalModalOpen,
    openLegal,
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
  const [routeInitialized, setRouteInitialized] = useState(false);
  const handlingPopStateRef = useRef(false);
  const pendingRouteActorIdRef = useRef<string | null>(null);
  const initialAuthParamRef = useRef<string | null | undefined>(undefined);
  const [missingStudioActorId, setMissingStudioActorId] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window !== 'undefined') {
      if (initialAuthParamRef.current === undefined) {
        if (window.location.search) {
          try {
            initialAuthParamRef.current = new URLSearchParams(window.location.search).get('auth');
          } catch {
            initialAuthParamRef.current = null;
          }
        } else {
          initialAuthParamRef.current = null;
        }
      }

      const initialRoute = resolveAppRoute(
        window.location.pathname,
        window.location.search,
        window.location.hash
      );
      if (initialRoute.redirectPath) {
        try {
          window.history.replaceState({}, '', initialRoute.redirectPath);
        } catch {
          // ignore restricted history environments
        }
      }
      pendingRouteActorIdRef.current = initialRoute.actorId;
      setSurface(initialRoute.surface, initialRoute.shareId);
      if (initialRoute.actorId) {
        setActiveActor(initialRoute.actorId);
      }
      setRouteInitialized(true);
    }

    const initialAuthParam = initialAuthParamRef.current ?? null;
    void bootstrap({ initialAuthParam });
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
  }, [bootstrap, openAccountModal, setActiveActor, setSurface]);

  // Honor initial hard-reloaded `/studio/:id` once bootstrap finishes loading actors
  useEffect(() => {
    if (!ready) return;
    const targetId = pendingRouteActorIdRef.current;
    if (!targetId) return;
    pendingRouteActorIdRef.current = null;
    if (actors.some((a) => a.id === targetId)) {
      setMissingStudioActorId(null);
      setActiveActor(targetId);
    } else {
      setMissingStudioActorId(targetId);
    }
  }, [ready, actors, setActiveActor]);

  // Browser Back / Forward sync
  useEffect(() => {
    if (typeof window === 'undefined') return undefined;
    const onPopState = () => {
      handlingPopStateRef.current = true;
      const parsed = resolveAppRoute(
        window.location.pathname,
        window.location.search,
        window.location.hash
      );
      if (parsed.redirectPath) {
        try {
          window.history.replaceState({}, '', parsed.redirectPath);
        } catch {
          // ignore restricted history environments
        }
      }
      if (parsed.actorId) {
        const liveState = useStudioStore.getState();
        if (!liveState.ready) {
          pendingRouteActorIdRef.current = parsed.actorId;
          setMissingStudioActorId(null);
          setActiveActor(parsed.actorId);
        } else {
          pendingRouteActorIdRef.current = null;
          const exists = liveState.actors.some((a) => a.id === parsed.actorId);
          if (exists) {
            setMissingStudioActorId(null);
            setActiveActor(parsed.actorId);
          } else {
            setMissingStudioActorId(parsed.actorId);
          }
        }
      } else {
        pendingRouteActorIdRef.current = null;
        setMissingStudioActorId(null);
      }
      setSurface(parsed.surface, parsed.shareId);
      requestAnimationFrame(() => {
        handlingPopStateRef.current = false;
      });
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, [setActiveActor, setSurface]);

  // Clear missing-route state when navigating away or choosing a valid actor
  useEffect(() => {
    if (activeSurface !== 'studio' && missingStudioActorId !== null) {
      setMissingStudioActorId(null);
    } else if (
      activeSurface === 'studio' &&
      missingStudioActorId !== null &&
      activeActorId !== null &&
      actors.some((a) => a.id === activeActorId && a.id === missingStudioActorId)
    ) {
      setMissingStudioActorId(null);
    }
  }, [activeSurface, activeActorId, actors, missingStudioActorId]);

  // Sync History API URL when activeSurface / activeActorId / activeShareId changes
  useEffect(() => {
    if (typeof window === 'undefined' || !routeInitialized) return;
    if (handlingPopStateRef.current) return;
    if (activeSurface === 'studio' && pendingRouteActorIdRef.current) return;
    if (activeSurface === 'studio' && missingStudioActorId) return;
    if (activeSurface === 'share' && !activeShareId) return;
    const nextUrl = resolveNextHistoryUrl({
      surface: activeSurface,
      activeActorId,
      activeShareId,
      currentPathname: window.location.pathname,
      currentSearch: window.location.search,
      currentHash: window.location.hash,
    });
    if (!nextUrl) return;
    try {
      window.history.pushState({}, '', nextUrl);
    } catch {
      // ignore restricted history environments
    }
  }, [routeInitialized, activeSurface, activeActorId, activeShareId, missingStudioActorId]);

  useEffect(() => {
    if (typeof window === 'undefined') return undefined;
    const onSwReady = () => setSwUpdateReady(true);
    window.addEventListener('inktrope:sw-update-ready', onSwReady);
    if ((window as SwUpdateWindow).__inktropeSwUpdateReady) {
      setSwUpdateReady(true);
    }
    return () => window.removeEventListener('inktrope:sw-update-ready', onSwReady);
  }, []);

  const handleReturnToShowcase = useCallback(() => {
    if (typeof window !== 'undefined' && window.location.hash) {
      try {
        const stripped = stripShareHashPrefix(window.location.hash);
        if (stripped.prefix) {
          window.history.replaceState({}, '', `${window.location.pathname}${window.location.search}`);
        }
      } catch {
        // ignore restricted history environments
      }
    }
    setSurface('showcase');
  }, [setSurface]);

  const handleDownloadEmergencyBackup = useCallback(async (): Promise<void> => {
    await downloadEmergencyBackupZip();
  }, [downloadEmergencyBackupZip]);

  const handleRetryStoragePersist = useCallback(async (): Promise<void> => {
    await retryStoragePersistNow();
  }, [retryStoragePersistNow]);

  const handleDismissSwBanner = useCallback(() => {
    if (typeof window !== 'undefined') {
      (window as SwUpdateWindow).__inktropeSwUpdateReady = false;
    }
    setSwUpdateReady(false);
  }, []);

  const handleGentleSwReload = useCallback(async () => {
    if (swReloadingRef.current) return;
    swReloadingRef.current = true;
    setSwReloading(true);
    const swWin = (typeof window !== 'undefined' ? window : undefined) as
      | SwUpdateWindow
      | undefined;

    await performGentleSwReload({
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

  const toastToneBorder =
    toast?.tone === 'ok'
      ? 'border-status-ok/55'
      : toast?.tone === 'error'
        ? 'border-accent-vermilion/60'
        : 'border-[var(--glass-border)]';

  const activeModuleKey =
    activeSurface === 'cast'
      ? CAST_ROSTER_MODULE_KEY
      : activeSurface === 'studio'
        ? ACTOR_STUDIO_MODULE_KEY
        : activeSurface === 'share'
          ? SHARE_SHOWCASE_MODULE_KEY
          : `surface:${activeSurface}`;

  return (
    <div className="studio-ambient-bg flex min-h-[100dvh] flex-col text-ink-primary">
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

      {swUpdateReady && (
        <SwUpdateBanner
          reloading={swReloading}
          onReload={() => void handleGentleSwReload()}
          onDismiss={handleDismissSwBanner}
        />
      )}

      <AppHeader />

      {toast && (
        <div
          data-toast-bar="true"
          className="w-full shrink-0 border-b border-[var(--glass-border)] bg-canvas/95 px-3 py-2"
        >
          <div className="mx-auto flex max-w-6xl justify-center">
            <button
              type="button"
              onClick={clearToast}
              role="status"
              aria-live="polite"
              aria-label={t('toastDismissAria')}
              className={`atelier-pop-in min-h-[44px] max-w-full cursor-pointer break-words rounded-2xl border bg-paper px-4 py-2 text-xs font-semibold text-ink-primary shadow-lg sm:max-w-lg ${toastToneBorder}`}
            >
              {toast.message}
            </button>
          </div>
        </div>
      )}

      <WorkspaceErrorBoundary
        surface={activeSurface}
        moduleKey={activeModuleKey}
        locale={locale}
        onReturnToDesk={handleReturnToShowcase}
        onDownloadBackup={handleDownloadEmergencyBackup}
      >
        {activeSurface === 'cast' ? (
          <Suspense
            fallback={
              <main className="mx-auto flex w-full max-w-6xl flex-1 items-center justify-center px-4 py-16" />
            }
          >
            <CastRosterView />
          </Suspense>
        ) : activeSurface === 'studio' ? (
          <Suspense
            fallback={
              <main className="mx-auto flex w-full max-w-6xl flex-1 items-center justify-center px-4 py-16" />
            }
          >
            <ActorStudioView
              actorId={activeActorId}
              missingActorId={missingStudioActorId}
            />
          </Suspense>
        ) : activeSurface === 'share' ? (
          <Suspense
            fallback={
              <main className="mx-auto flex w-full max-w-5xl flex-1 items-center justify-center px-4 py-16" />
            }
          >
            <ShareShowcaseView
              shareId={activeShareId}
              onStartOwn={handleReturnToShowcase}
            />
          </Suspense>
        ) : (
          <ShowcaseHome />
        )}
      </WorkspaceErrorBoundary>

      <footer className="shrink-0 border-t border-line/70 bg-paper/75 px-4 py-2">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2">
          <span className="font-mono text-xs font-medium text-ink-muted">Inktrope</span>
          <div className="flex flex-wrap items-center gap-1">
            <button
              type="button"
              onClick={() => openLegal('privacy')}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl px-3 text-xs font-semibold text-ink-muted transition-colors hover:bg-subtle hover:text-ink-primary"
            >
              <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-status-ok" aria-hidden="true" />
              <span>{t('footerPrivacyBtn')}</span>
            </button>
            <button
              type="button"
              onClick={() => openLegal('terms')}
              className="inline-flex min-h-[44px] items-center rounded-xl px-3 text-xs font-semibold text-ink-muted transition-colors hover:bg-subtle hover:text-ink-primary"
            >
              {t('footerTermsBtn')}
            </button>
            <button
              type="button"
              onClick={() => openLegal('storage')}
              className="inline-flex min-h-[44px] items-center rounded-xl px-3 text-xs font-semibold text-ink-muted transition-colors hover:bg-subtle hover:text-ink-primary"
            >
              {t('footerStorageBtn')}
            </button>
          </div>
        </div>
      </footer>

      {legalModalOpen && (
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
    </div>
  );
}

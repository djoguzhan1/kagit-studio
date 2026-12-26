import { lazyWithRetry, preloadLazyModule } from './lazyWithRetry';

/**
 * Incremental lazy module loaders (`src/platform/moduleLoaders.ts`).
 * All modals and lazy surfaces (`CastRosterView`, `ActorStudioView`, `ShareShowcaseView`) are wired.
 */

export const ACCOUNT_MODAL_MODULE_KEY = 'modal:account' as const;
export const LEGAL_MODAL_MODULE_KEY = 'modal:legal' as const;
export const CAST_ROSTER_MODULE_KEY = 'surface:cast' as const;
export const ACTOR_STUDIO_MODULE_KEY = 'surface:studio' as const;
export const SHARE_SHOWCASE_MODULE_KEY = 'surface:share' as const;

function createResilientLoader<M extends { default: React.ComponentType<any> }>(
  rawFactory: () => Promise<M>
): () => Promise<M> {
  let cachedPromise: Promise<M> | null = null;
  return () => {
    if (cachedPromise) return cachedPromise;
    cachedPromise = rawFactory().catch((err) => {
      cachedPromise = null;
      throw err;
    });
    return cachedPromise;
  };
}

export const modalModuleLoaders = {
  account: createResilientLoader(() => import('../components/account/AccountModal')),
  legal: createResilientLoader(() => import('../components/legal/LegalPolicyModal')),
} as const;

export const surfaceModuleLoaders = {
  cast: createResilientLoader(() => import('../components/cast/CastRosterView')),
  studio: createResilientLoader(() => import('../components/studio/ActorStudioView')),
  share: createResilientLoader(() => import('../components/share/ShareShowcaseView')),
} as const;

export const lazyAccountModal = lazyWithRetry(
  ACCOUNT_MODAL_MODULE_KEY,
  modalModuleLoaders.account
);

export const lazyLegalPolicyModal = lazyWithRetry(
  LEGAL_MODAL_MODULE_KEY,
  modalModuleLoaders.legal
);

export const lazyCastRosterView = lazyWithRetry(
  CAST_ROSTER_MODULE_KEY,
  surfaceModuleLoaders.cast
);

export const lazyActorStudioView = lazyWithRetry(
  ACTOR_STUDIO_MODULE_KEY,
  surfaceModuleLoaders.studio
);

export const lazyShareShowcaseView = lazyWithRetry(
  SHARE_SHOWCASE_MODULE_KEY,
  surfaceModuleLoaders.share
);

export function preloadAccountModal(): Promise<boolean> {
  return preloadLazyModule(ACCOUNT_MODAL_MODULE_KEY).catch(() => false);
}

export function preloadLegalPolicyModal(): Promise<boolean> {
  return preloadLazyModule(LEGAL_MODAL_MODULE_KEY).catch(() => false);
}

export function preloadCastRosterView(): Promise<boolean> {
  return preloadLazyModule(CAST_ROSTER_MODULE_KEY).catch(() => false);
}

export function preloadActorStudioView(): Promise<boolean> {
  return preloadLazyModule(ACTOR_STUDIO_MODULE_KEY).catch(() => false);
}

export function preloadShareShowcaseView(): Promise<boolean> {
  return preloadLazyModule(SHARE_SHOWCASE_MODULE_KEY).catch(() => false);
}

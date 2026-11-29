import type { StudioMode } from '../types/studio';
import { lazyWithRetry, preloadLazyModule } from './lazyWithRetry';

type ActiveWorkspaceMode = Exclude<StudioMode, 'desk'>;

export const STUDIO_WORKSPACE_MODULE_KEYS: Record<ActiveWorkspaceMode, string> = {
  draw: 'workspace:draw',
  paper: 'workspace:paper',
  puppet: 'workspace:puppet',
  film: 'workspace:film',
} as const;

const rawWorkspaceFactories = {
  draw: () => import('../components/studio/DrawWorkspace'),
  paper: () => import('../components/paper/PaperCameraStudio'),
  puppet: () => import('../components/puppet/PuppetStudio'),
  film: () => import('../components/film/FilmDirectorStudio'),
} as const;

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

/**
 * Shared lazy studio module loaders extracted at Gate-0 to break the
 * `App.tsx <-> StudioDeskHub.tsx` runtime circular dependency (Tarjan SCC = 0),
 * hardened so failed offline loads never stay cached and hover preloads never leak rejections.
 */
export const studioLoaders = {
  draw: createResilientLoader(rawWorkspaceFactories.draw),
  paper: createResilientLoader(rawWorkspaceFactories.paper),
  puppet: createResilientLoader(rawWorkspaceFactories.puppet),
  film: createResilientLoader(rawWorkspaceFactories.film),
} as const;

export const lazyStudioWorkspaces = {
  draw: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.draw, studioLoaders.draw),
  paper: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.paper, studioLoaders.paper),
  puppet: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.puppet, studioLoaders.puppet),
  film: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.film, studioLoaders.film),
} as const;

export function preloadStudioModule(target: StudioMode): Promise<boolean> {
  if (target === 'desk') {
    return Promise.resolve(true);
  }
  try {
    return preloadLazyModule(STUDIO_WORKSPACE_MODULE_KEYS[target]).catch(() => false);
  } catch {
    return Promise.resolve(false);
  }
}

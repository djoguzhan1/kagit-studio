import type { StudioMode } from '../types/studio';
import { is3dRigEnabled } from '../config/featureFlags';
import type {
  ThreeCharacter3DRuntime,
  ThreeCharacter3DRuntimeOptions,
} from './cel3d/three3dRigRuntime';
import { lazyWithRetry, preloadLazyModule } from './lazyWithRetry';

type ActiveWorkspaceMode = Exclude<StudioMode, 'desk'>;

export const STUDIO_WORKSPACE_MODULE_KEYS: Record<ActiveWorkspaceMode, string> = {
  draw: 'workspace:draw',
  paper: 'workspace:paper',
  puppet: 'workspace:puppet',
  film: 'workspace:film',
} as const;

export const CHARACTER_3D_STUDIO_MODULE_KEY = 'workspace:character3d';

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

export const loadCharacter3DStudioModule = createResilientLoader(
  () => import('../components/rig/Character3DStudio')
);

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

export const studioModuleLoaders = {
  ...studioLoaders,
  character3d: loadCharacter3DStudioModule,
} as const;

export const lazyStudioWorkspaces = {
  draw: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.draw, studioLoaders.draw),
  paper: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.paper, studioLoaders.paper),
  puppet: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.puppet, studioLoaders.puppet),
  film: lazyWithRetry(STUDIO_WORKSPACE_MODULE_KEYS.film, studioLoaders.film),
} as const;

export const lazyCharacter3DStudio = lazyWithRetry(
  CHARACTER_3D_STUDIO_MODULE_KEY,
  loadCharacter3DStudioModule
);

export function preloadStudioModule(target: StudioMode): Promise<boolean> {
  if (target === 'desk') {
    return Promise.resolve(true);
  }
  if (target === 'puppet' && is3dRigEnabled()) {
    void preloadLazyModule(CHARACTER_3D_STUDIO_MODULE_KEY).catch(() => false);
    void import('./cel3d/three3dRigRuntime').catch(() => null);
  }
  try {
    return preloadLazyModule(STUDIO_WORKSPACE_MODULE_KEYS[target]).catch(() => false);
  } catch {
    return Promise.resolve(false);
  }
}

/**
 * Strangler Fig lazy seam for Phase 4 Three.js WebGL2 Character 3D Runtime.
 * Returns `null` without loading `three-webgl2-runtime` when `USE_3D_RIG === false`.
 */
export async function loadCharacter3DRuntime(
  options?: ThreeCharacter3DRuntimeOptions
): Promise<ThreeCharacter3DRuntime | null> {
  if (!is3dRigEnabled()) {
    return null;
  }
  const mod = await import('./cel3d/three3dRigRuntime');
  return new mod.ThreeCharacter3DRuntime(options);
}

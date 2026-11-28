import type { StudioMode } from '../types/studio';

/**
 * Shared lazy studio module loaders extracted at Gate-0 to break the
 * `App.tsx <-> StudioDeskHub.tsx` runtime circular dependency (SCC #3).
 */
export const studioLoaders = {
  draw: () => import('../components/studio/DrawWorkspace'),
  paper: () => import('../components/paper/PaperCameraStudio'),
  puppet: () => import('../components/puppet/PuppetStudio'),
  film: () => import('../components/film/FilmDirectorStudio'),
} as const;

export function preloadStudioModule(target: StudioMode): void {
  if (target !== 'desk') {
    void studioLoaders[target]();
  }
}

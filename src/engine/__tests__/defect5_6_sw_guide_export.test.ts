import { beforeAll, describe, expect, it, vi } from 'vitest';
import { performGentleSwReload } from '../../App';

interface NodeFsLike {
  readFileSync: (p: string, enc: string) => string;
}

interface NodePathLike {
  join: (...parts: string[]) => string;
  resolve: (...parts: string[]) => string;
}

let fsMod!: NodeFsLike;
let pathMod!: NodePathLike;
let REPO_ROOT = '.';

beforeAll(async () => {
  const fsSpec = `node:${'fs'}`;
  const pathSpec = `node:${'path'}`;
  fsMod = (await import(/* @vite-ignore */ fsSpec)) as NodeFsLike;
  pathMod = (await import(/* @vite-ignore */ pathSpec)) as NodePathLike;
  REPO_ROOT = pathMod.resolve('.');
});

describe('Milestone 5 — SW Update Reload, Solid Tailwind v3 Backdrops & ExportModal Barriers', () => {
  it('1a. performGentleSwReload completes in < 2000ms and reloads once even when flushScheduledPersistNow never resolves', async () => {
    let reloadCount = 0;
    let applyCalled = 0;

    const start = Date.now();
    await performGentleSwReload({
      flushCanvas: async () => undefined,
      flushPersist: () => new Promise<void>(() => {}), // stalled IDB — never resolves
      applySwUpdate: () => {
        applyCalled += 1;
      },
      reloadPage: () => {
        reloadCount += 1;
      },
    });
    const elapsedMs = Date.now() - start;

    expect(applyCalled).toBe(1);
    expect(reloadCount).toBe(1);
    expect(elapsedMs).toBeLessThan(2_000);
  });

  it('1b. performGentleSwReload reloads immediately on controllerchange and ignores fallback double-reload', async () => {
    let reloadCount = 0;
    let triggerControllerChange: (() => void) | null = null;

    const start = Date.now();
    await performGentleSwReload({
      flushCanvas: () => new Promise<void>(() => {}), // stalled canvas flusher
      flushPersist: async () => undefined,
      flushTimeoutMs: 120,
      controllerFallbackMs: 400,
      addControllerChangeListener: (cb) => {
        triggerControllerChange = cb;
        return () => {
          triggerControllerChange = null;
        };
      },
      applySwUpdate: async () => {
        setTimeout(() => {
          triggerControllerChange?.();
          triggerControllerChange?.();
        }, 15);
      },
      reloadPage: () => {
        reloadCount += 1;
      },
    });
    const elapsedMs = Date.now() - start;

    // Wait past the 400ms fallback window to verify no second reload fires
    await new Promise((r) => setTimeout(r, 450));
    expect(reloadCount).toBe(1);
    expect(elapsedMs).toBeLessThan(500);
  });

  it('1c. App.tsx and main.tsx wire swReloadingRef re-entrancy guard, Promise.race flush ceiling, and safe __inktropeApplySwUpdate', () => {
    const appSrc = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'src/App.tsx'), 'utf8');
    expect(appSrc).toContain('swReloadingRef');
    expect(appSrc).toContain('performGentleSwReload');
    expect(appSrc).toContain('__inktropeSwReloaded');

    const mainSrc = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'src/main.tsx'), 'utf8');
    expect(mainSrc).toContain('__inktropeApplySwUpdate');
    expect(mainSrc).toContain('SKIP_WAITING');
    expect(mainSrc).toContain('controllerchange');
    expect(mainSrc).toContain('__inktropeSwReloaded');
    expect(mainSrc).toContain('if (!waiting)');
  });

  it('2. owned UI components contain ZERO invalid Tailwind v3 opacity modifiers (/98, /92, /88) and use solid/valid backdrops', () => {
    const ownedUiFiles = [
      'src/components/guide/GuideLauncherButton.tsx',
      'src/components/guide/StudioGuideOverlay.tsx',
      'src/components/studio/TopConsoleBar.tsx',
      'src/components/desk/StudioDrawer.tsx',
      'src/components/desk/StudioDeskHub.tsx',
      'src/App.tsx',
      'src/components/export/ExportModal.tsx',
    ];

    const invalidOpacityRe = /\/(?:98|92|88)\b/;
    const nonFiveStepBgRe = /\bbg-[a-z0-9-]+\/(?!0\b|5\b|10\b|15\b|20\b|25\b|30\b|35\b|40\b|45\b|50\b|55\b|60\b|65\b|70\b|75\b|80\b|85\b|90\b|95\b|100\b)\d{1,3}\b/;

    for (const rel of ownedUiFiles) {
      const src = fsMod.readFileSync(pathMod.join(REPO_ROOT, rel), 'utf8');
      expect(src, `${rel} must not use /98, /92, /88`).not.toMatch(invalidOpacityRe);
      expect(src, `${rel} must only use valid Tailwind v3 opacity steps`).not.toMatch(
        nonFiveStepBgRe
      );
    }

    const guideLauncher = fsMod.readFileSync(
      pathMod.join(REPO_ROOT, 'src/components/guide/GuideLauncherButton.tsx'),
      'utf8'
    );
    expect(guideLauncher).toContain('bg-desk-panel');

    const guideOverlay = fsMod.readFileSync(
      pathMod.join(REPO_ROOT, 'src/components/guide/StudioGuideOverlay.tsx'),
      'utf8'
    );
    expect(guideOverlay).toContain('bg-desk-panel');

    const topBar = fsMod.readFileSync(
      pathMod.join(REPO_ROOT, 'src/components/studio/TopConsoleBar.tsx'),
      'utf8'
    );
    expect(topBar).toContain('bg-desk-panel');
  });

  it('3. public/sw.js preserves CACHE_NAME token and handles SKIP_WAITING cleanly without deadlocking', async () => {
    const swCode = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'public/sw.js'), 'utf8');
    expect(swCode).toContain('/*__INKTROPE_SW_CACHE_NAME__*/');
    expect(swCode).toContain("data.type === 'SKIP_WAITING'");

    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const skipWaitingSpy = vi.fn(async () => undefined);
    const claimSpy = vi.fn(async () => undefined);

    const mockSelf = {
      location: new URL('https://inktrope.app'),
      skipWaiting: skipWaitingSpy,
      clients: { claim: claimSpy },
      addEventListener(type: string, cb: (ev: unknown) => void) {
        const arr = listeners.get(type) ?? [];
        arr.push(cb);
        listeners.set(type, arr);
      },
    };
    const mockCaches = {
      open: async () => ({ match: async () => undefined, put: async () => undefined }),
      keys: async () => [],
      delete: async () => true,
    };

    const runner = new Function('self', 'caches', 'fetch', swCode);
    runner(mockSelf, mockCaches, async () => new Response('ok', { status: 200 }));

    const waitUntilPromises: Promise<unknown>[] = [];
    for (const handler of listeners.get('message') ?? []) {
      handler({
        data: { type: 'SKIP_WAITING' },
        waitUntil(p: Promise<unknown>) {
          waitUntilPromises.push(Promise.resolve(p));
        },
      });
    }
    await Promise.all(waitUntilPromises);
    expect(skipWaitingSpy).toHaveBeenCalledTimes(1);

    // Also works when ExtendableMessageEvent.waitUntil is absent
    for (const handler of listeners.get('message') ?? []) {
      handler({ data: { type: 'SKIP_WAITING' } });
    }
    expect(skipWaitingSpy).toHaveBeenCalledTimes(2);
  });

  it('4. ExportModal.tsx bounds canvas flush and guards multi-scene allScenes empty/codec barriers cleanly', () => {
    const exportModalSrc = fsMod.readFileSync(
      pathMod.join(REPO_ROOT, 'src/components/export/ExportModal.tsx'),
      'utf8'
    );
    expect(exportModalSrc).toContain('flushActiveCanvasNow({ timeoutMs: 1_500 })');
    expect(exportModalSrc).toContain('Array.isArray(s?.frames)');
    expect(exportModalSrc).toContain("requiresFrames: 'all'");
    expect(exportModalSrc).toContain("t('exportErrEmptyFrames')");
    expect(exportModalSrc).toContain("t('exportWebViewFallbackToast')");
  });
});

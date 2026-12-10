import { beforeAll, describe, expect, it } from 'vitest';
import { TRANSLATIONS } from '../../i18n/translations';
import { isChunkLoadError, lazyWithRetry, resetLazyModule } from '../lazyWithRetry';

interface NodeFsEntryLike {
  name: string;
  isDirectory: () => boolean;
}

interface NodeFsLike {
  existsSync: (p: string) => boolean;
  readdirSync: (p: string, opts: { withFileTypes: true }) => NodeFsEntryLike[];
  readFileSync: (p: string, enc: string) => string;
}

interface NodePathLike {
  dirname: (p: string) => string;
  join: (...parts: string[]) => string;
  relative: (from: string, to: string) => string;
  resolve: (...parts: string[]) => string;
}

let fsMod!: NodeFsLike;
let pathMod!: NodePathLike;
let REPO_ROOT = '.';
let SRC_ROOT = 'src';

beforeAll(async () => {
  const fsSpec = `node:${'fs'}`;
  const pathSpec = `node:${'path'}`;
  fsMod = (await import(/* @vite-ignore */ fsSpec)) as NodeFsLike;
  pathMod = (await import(/* @vite-ignore */ pathSpec)) as NodePathLike;
  REPO_ROOT = pathMod.resolve('.');
  SRC_ROOT = pathMod.resolve('src');
});

function collectRuntimeSourceFiles(dir: string, acc: string[] = []): string[] {
  for (const ent of fsMod.readdirSync(dir, { withFileTypes: true })) {
    const full = pathMod.join(dir, ent.name);
    if (ent.isDirectory()) {
      if (ent.name === '__tests__' || ent.name === 'node_modules') continue;
      collectRuntimeSourceFiles(full, acc);
    } else if (/\.(ts|tsx)$/.test(ent.name) && !ent.name.endsWith('.d.ts')) {
      acc.push(full);
    }
  }
  return acc;
}

function stripCommentsPreserveLines(code: string): string {
  return code
    .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, ' '))
    .replace(/(^|[^:])\/\/.*$/gm, '$1');
}

function extractStaticValueImportSpecifiers(rawCode: string): string[] {
  const code = stripCommentsPreserveLines(rawCode);
  const specs: string[] = [];
  // Bound clauses so `export const/function/...` declarations never scan across the entire file.
  const fromRe =
    /(?:^|\n|;)\s*(?:import\s+(?!type\b)(?:['"]([^'"]+)['"]|[^;'"`]*?\s+from\s+['"]([^'"]+)['"])|export\s+(?=[*{])[^;'"`]*?\s+from\s+['"]([^'"]+)['"])/g;
  let match: RegExpExecArray | null;
  while ((match = fromRe.exec(code)) !== null) {
    specs.push(match[1] ?? match[2] ?? match[3]);
  }
  return specs;
}

interface InMemorySwHarness {
  triggerInstall: () => Promise<void>;
  triggerActivate: () => Promise<void>;
  dispatchNavigate: (urlOrPath: string) => Promise<Response | null>;
  dispatchSubresourceFetch: (urlOrPath: string) => Promise<Response | null>;
  matchCached: (urlOrPath: string) => Promise<Response | undefined>;
  listCacheKeys: () => Promise<string[]>;
}

function createInMemoryServiceWorkerHarness(
  swCode: string,
  networkHandler: (url: URL, init?: RequestInit) => Promise<Response> | Response,
  origin = 'https://inktrope.app'
): InMemorySwHarness {
  const buckets = new Map<string, Map<string, Response>>();

  const normalizeKey = (reqOrUrl: RequestInfo | URL): string => {
    if (typeof reqOrUrl === 'string') {
      return new URL(reqOrUrl, origin).href;
    }
    if (reqOrUrl instanceof URL) {
      return reqOrUrl.href;
    }
    return new URL(reqOrUrl.url, origin).href;
  };

  const makeCache = (bucket: Map<string, Response>) => ({
    async match(req: RequestInfo | URL): Promise<Response | undefined> {
      const hit = bucket.get(normalizeKey(req));
      return hit ? hit.clone() : undefined;
    },
    async put(req: RequestInfo | URL, res: Response): Promise<void> {
      bucket.set(normalizeKey(req), res.clone());
    },
    async delete(req: RequestInfo | URL): Promise<boolean> {
      return bucket.delete(normalizeKey(req));
    },
    async keys(): Promise<Request[]> {
      return Array.from(bucket.keys()).map((u) => new Request(u));
    },
  });

  const mockCaches = {
    async open(name: string) {
      let bucket = buckets.get(name);
      if (!bucket) {
        bucket = new Map<string, Response>();
        buckets.set(name, bucket);
      }
      return makeCache(bucket);
    },
    async keys(): Promise<string[]> {
      return Array.from(buckets.keys());
    },
    async delete(name: string): Promise<boolean> {
      return buckets.delete(name);
    },
    async match(req: RequestInfo | URL): Promise<Response | undefined> {
      const key = normalizeKey(req);
      for (const bucket of buckets.values()) {
        const found = bucket.get(key);
        if (found) return found.clone();
      }
      return undefined;
    },
  };

  const listeners = new Map<string, Array<(ev: unknown) => void>>();
  const mockSelf = {
    location: new URL(origin),
    skipWaiting: async () => undefined,
    clients: {
      claim: async () => undefined,
    },
    addEventListener(type: string, cb: (ev: unknown) => void) {
      const arr = listeners.get(type) ?? [];
      arr.push(cb);
      listeners.set(type, arr);
    },
  };

  const mockFetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const rawUrl =
      typeof input === 'string'
        ? input
        : input instanceof URL
          ? input.href
          : input.url;
    const resolvedUrl = new URL(rawUrl, origin);
    return await networkHandler(resolvedUrl, init);
  };

  const runner = new Function('self', 'caches', 'fetch', swCode);
  runner(mockSelf, mockCaches, mockFetch);

  const runExtendableEvent = async (type: 'install' | 'activate'): Promise<void> => {
    const pending: Promise<unknown>[] = [];
    const ev = {
      waitUntil(p: Promise<unknown>) {
        pending.push(Promise.resolve(p));
      },
    };
    for (const handler of listeners.get(type) ?? []) {
      handler(ev);
    }
    await Promise.all(pending);
  };

  const dispatchFetchInternal = async (
    urlOrPath: string,
    mode: RequestMode
  ): Promise<Response | null> => {
    const fullUrl = new URL(urlOrPath, origin).href;
    const baseReq = new Request(fullUrl, { method: 'GET' });
    const reqProxy = new Proxy(baseReq, {
      get(target, prop) {
        if (prop === 'mode') return mode;
        const val = Reflect.get(target, prop, target);
        return typeof val === 'function' ? val.bind(target) : val;
      },
    });

    let responded: Promise<Response> | null = null;
    const ev = {
      request: reqProxy,
      respondWith(r: Promise<Response> | Response) {
        responded = Promise.resolve(r);
      },
    };
    for (const handler of listeners.get('fetch') ?? []) {
      handler(ev);
    }
    return responded ? await responded : null;
  };

  return {
    triggerInstall: () => runExtendableEvent('install'),
    triggerActivate: () => runExtendableEvent('activate'),
    dispatchNavigate: (urlOrPath: string) => dispatchFetchInternal(urlOrPath, 'navigate'),
    dispatchSubresourceFetch: (urlOrPath: string) => dispatchFetchInternal(urlOrPath, 'cors'),
    matchCached: (urlOrPath: string) => mockCaches.match(urlOrPath),
    async listCacheKeys(): Promise<string[]> {
      const out: string[] = [];
      for (const bucket of buckets.values()) {
        for (const k of bucket.keys()) out.push(k);
      }
      return out;
    },
  };
}

function makeSyntheticResponse(
  body: string,
  opts: {
    status?: number;
    contentType?: string;
    redirected?: boolean;
    responseType?: ResponseType;
  } = {}
): Response {
  const res = new Response(body, {
    status: opts.status ?? 200,
    headers: opts.contentType ? { 'Content-Type': opts.contentType } : undefined,
  });
  if (opts.redirected !== undefined) {
    Object.defineProperty(res, 'redirected', {
      value: opts.redirected,
      configurable: true,
    });
  }
  if (opts.responseType !== undefined) {
    Object.defineProperty(res, 'type', {
      value: opts.responseType,
      configurable: true,
    });
  }
  return res;
}

describe('F2-06 QA-0 Final Gate 2A — Bundle Topology, Static Tarjan SCC, In-Memory SW SEO/MIME Shield & CSP/Jargon Seal', () => {
  it('1. enforces static Tarjan SCC === 0, zero self-loops, and upward layer isolation across all runtime src/**/*.{ts,tsx} modules (VETO-S3-09)', () => {
    const runtimeFiles = collectRuntimeSourceFiles(SRC_ROOT).sort();
    expect(runtimeFiles.length).toBeGreaterThan(60);

    const fileSet = new Set(runtimeFiles);
    const resolveLocalModule = (fromFile: string, spec: string): string | null => {
      if (!spec.startsWith('.')) return null;
      const base = pathMod.resolve(pathMod.dirname(fromFile), spec);
      const candidates = [
        base,
        `${base}.ts`,
        `${base}.tsx`,
        pathMod.join(base, 'index.ts'),
        pathMod.join(base, 'index.tsx'),
      ];
      for (const c of candidates) {
        if (fileSet.has(c)) return c;
      }
      return null;
    };

    const adj = new Map<string, string[]>();
    const selfLoops: string[] = [];
    let totalEdges = 0;

    for (const file of runtimeFiles) {
      const raw = fsMod.readFileSync(file, 'utf8');
      const deps = new Set<string>();
      for (const spec of extractStaticValueImportSpecifiers(raw)) {
        const target = resolveLocalModule(file, spec);
        if (!target) continue;
        if (target === file) {
          selfLoops.push(pathMod.relative(REPO_ROOT, file));
        } else {
          deps.add(target);
        }
      }
      totalEdges += deps.size;
      adj.set(file, Array.from(deps));
    }

    expect(totalEdges).toBeGreaterThan(120);
    expect(selfLoops).toEqual([]);

    // Tarjan's Strongly Connected Components algorithm
    let index = 0;
    const indices = new Map<string, number>();
    const lowlink = new Map<string, number>();
    const onStack = new Set<string>();
    const stack: string[] = [];
    const cycles: string[][] = [];

    const strongConnect = (v: string): void => {
      indices.set(v, index);
      lowlink.set(v, index);
      index += 1;
      stack.push(v);
      onStack.add(v);

      for (const w of adj.get(v) ?? []) {
        if (!indices.has(w)) {
          strongConnect(w);
          lowlink.set(v, Math.min(lowlink.get(v)!, lowlink.get(w)!));
        } else if (onStack.has(w)) {
          lowlink.set(v, Math.min(lowlink.get(v)!, indices.get(w)!));
        }
      }

      if (lowlink.get(v) === indices.get(v)) {
        const scc: string[] = [];
        let w: string;
        do {
          w = stack.pop()!;
          onStack.delete(w);
          scc.push(w);
        } while (w !== v);

        if (scc.length > 1) {
          cycles.push(scc.map((p) => pathMod.relative(REPO_ROOT, p)));
        }
      }
    };

    for (const f of runtimeFiles) {
      if (!indices.has(f)) strongConnect(f);
    }

    expect(cycles).toEqual([]);

    // Verify foundational leaf/engine modules never statically import `useStudioStore`, `exportEngine`, or `src/components/*`
    const isolatedEngineModules = [
      'src/engine/canonicalMediaMime.ts',
      'src/engine/scopeEpochGuard.ts',
      'src/engine/db.ts',
      'src/engine/projectSchemaValidator.ts',
      'src/engine/mediaIntakeGate.ts',
      'src/engine/mediaAudioVideoGate.ts',
      'src/engine/mediaCaptureGuard.ts',
      'src/engine/tabSyncChannel.ts',
      'src/engine/lazyWithRetry.ts',
    ];
    for (const rel of isolatedEngineModules) {
      const full = pathMod.join(REPO_ROOT, rel);
      const targets = (adj.get(full) ?? []).map((t) => pathMod.relative(REPO_ROOT, t));
      const illegal = targets.filter(
        (t) =>
          t.includes('useStudioStore') ||
          t.includes('exportEngine') ||
          t.startsWith('src/components/')
      );
      expect(illegal, `Illegal upward import in ${rel}`).toEqual([]);
    }
  }, 20_000);

  it('2. verifies vite.config.ts CHUNK_GROUPS covers all F2-06 modules without duplicates and configures inktropePwaManifestPlugin (VETO-S3-10, VETO-S3-13)', () => {
    const viteConfigPath = pathMod.join(REPO_ROOT, 'vite.config.ts');
    const viteSrc = fsMod.readFileSync(viteConfigPath, 'utf8');

    const chunkBlockMatch = viteSrc.match(
      /const\s+CHUNK_GROUPS\s*:\s*Record<[^>]+>\s*=\s*\{([\s\S]*?)\n\};/
    );
    expect(chunkBlockMatch).not.toBeNull();
    const chunkBlock = chunkBlockMatch![1];

    const groups = new Map<string, string[]>();
    const groupRe = /['"]([^'"]+)['"]\s*:\s*\[([\s\S]*?)\]/g;
    let gm: RegExpExecArray | null;
    while ((gm = groupRe.exec(chunkBlock)) !== null) {
      const groupName = gm[1];
      const body = gm[2];
      const entries: string[] = [];
      const itemRe = /['"]([^'"]+)['"]/g;
      let im: RegExpExecArray | null;
      while ((im = itemRe.exec(body)) !== null) {
        entries.push(im[1]);
      }
      groups.set(groupName, entries);
    }

    // Every listed module path in CHUNK_GROUPS must exist on disk and appear in at most 1 chunk group
    const seenPaths = new Map<string, string>();
    const missingOnDisk: string[] = [];
    const duplicates: string[] = [];

    for (const [groupName, entries] of groups.entries()) {
      for (const suffix of entries) {
        const rel = suffix.replace(/^\/+/, '');
        if (!fsMod.existsSync(pathMod.join(REPO_ROOT, rel))) {
          missingOnDisk.push(`${groupName}:${suffix}`);
        }
        const prev = seenPaths.get(suffix);
        if (prev) {
          duplicates.push(`${suffix} in both ${prev} and ${groupName}`);
        } else {
          seenPaths.set(suffix, groupName);
        }
      }
    }
    expect(missingOnDisk).toEqual([]);
    expect(duplicates).toEqual([]);

    // Verify all F2-06 architectural modules are explicitly mapped into their canonical chunks
    const expectedAssignments: Record<string, string[]> = {
      'studio-types': ['/src/engine/scopeEpochGuard.ts', '/src/engine/canonicalMediaMime.ts'],
      'worker-clients': ['/src/engine/rigWorkerClient.ts', '/src/engine/paperWorkerClient.ts'],
      'studio-state-core': [
        '/src/store/useStudioStore.ts',
        '/src/engine/db.ts',
        '/src/engine/projectSchemaValidator.ts',
        '/src/engine/mediaIntakeGate.ts',
        '/src/engine/tabSyncChannel.ts',
        '/src/engine/lazyWithRetry.ts',
        '/src/engine/cloudSync.ts',
        '/src/engine/soundEngine.ts',
        '/src/engine/deviceTierEngine.ts',
        '/src/engine/starterFlipbookShell.ts',
        '/src/engine/starterFlipbook.ts',
        '/src/engine/videoExportEngine.ts',
      ],
      'webgl-raster-core': [
        '/src/engine/webglResourcePool.ts',
        '/src/engine/webglSkinnedRenderer.ts',
      ],
      'rig-character-core': [
        '/src/engine/skeletonSkinEngine.ts',
        '/src/engine/characterIntakeEngine.ts',
        '/src/engine/turnaroundSlicer.ts',
        '/src/engine/viewRigBlender.ts',
      ],
      'audio-mocap-core': [
        '/src/engine/filmMocapLipSync.ts',
        '/src/engine/audioEngine.ts',
        '/src/engine/liveAudioStudio.ts',
        '/src/engine/mediaCaptureGuard.ts',
        '/src/engine/mediaAudioVideoGate.ts',
      ],
      'media-export-core': [
        '/src/engine/exportEngine.ts',
        '/src/engine/archiveValidator.ts',
        '/src/engine/portableVaultArchive.ts',
      ],
      'studio-ui-kit': [
        '/src/components/ui/StudioErrorBoundary.tsx',
        '/src/components/ui/StorageHealthBanner.tsx',
        '/src/components/ui/ModalErrorBoundary.tsx',
        '/src/components/ui/WorkspaceErrorBoundary.tsx',
        '/src/hooks/useModalA11y.ts',
        '/src/hooks/useManagedRafLoop.ts',
      ],
    };

    for (const [chunkName, requiredPaths] of Object.entries(expectedAssignments)) {
      const actual = groups.get(chunkName) ?? [];
      for (const reqPath of requiredPaths) {
        expect(actual, `${chunkName} must contain ${reqPath}`).toContain(reqPath);
      }
    }

    // Verify `inktropePwaManifestPlugin` parses module scripts, modulepreload & stylesheet links and injects all 4 SW tokens
    expect(viteSrc).toContain('inktropePwaManifestPlugin()');
    expect(viteSrc).toMatch(/modulepreload\|stylesheet/);
    expect(viteSrc).toContain('__INKTROPE_SW_CACHE_NAME__');
    expect(viteSrc).toContain('__INKTROPE_CORE_SHELL_URLS__');
    expect(viteSrc).toContain('__INKTROPE_STATIC_SEO_URLS__');
    expect(viteSrc).toContain('__INKTROPE_DEFERRED_STUDIO_URLS__');
  });

  it('3a. public/sw.js handles 307/308 redirected /about cold-cache navigations via redirect: "follow" and returns clean 200 SEO HTML (never 503 Offline) (VETO-S3-14)', async () => {
    const swCode = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'public/sw.js'), 'utf8');
    const observedRedirects: Array<RequestRedirect | undefined> = [];

    const seoAboutHtml =
      '<!doctype html><html lang="tr"><head><title>INKTROPE Hakkında</title></head><body><main><h1>INKTROPE</h1></main></body></html>';

    const harness = createInMemoryServiceWorkerHarness(swCode, async (url, init) => {
      observedRedirects.push(init?.redirect);
      // Simulate Cloudflare Pages / Vercel 307/308 slash redirect:
      // If SW ever used `redirect: 'manual'`, browser returns `opaqueredirect` (status 0)!
      if (init?.redirect === 'manual') {
        return makeSyntheticResponse('', { status: 0, responseType: 'opaqueredirect' });
      }
      if (url.pathname === '/about' || url.pathname === '/about/') {
        return makeSyntheticResponse(seoAboutHtml, {
          status: 200,
          contentType: 'text/html; charset=utf-8',
          redirected: true, // Followed 308 `/about` -> `/about/`
        });
      }
      return makeSyntheticResponse('Not Found', { status: 404, contentType: 'text/plain' });
    });

    const navRes = await harness.dispatchNavigate('/about');
    expect(navRes).not.toBeNull();
    expect(navRes!.status).toBe(200);
    expect(navRes!.redirected).toBe(false);
    expect(observedRedirects.every((r) => r === 'follow')).toBe(true);

    const body = await navRes!.text();
    expect(body).toContain('INKTROPE Hakkında');
    expect(body).not.toContain('id="root"');

    // Both `/about` and `/about/` must be cached cleanly without `redirected: true`
    const cachedNoSlash = await harness.matchCached('/about');
    const cachedWithSlash = await harness.matchCached('/about/');
    expect(cachedNoSlash?.status).toBe(200);
    expect(cachedNoSlash?.redirected).toBe(false);
    expect(cachedWithSlash?.status).toBe(200);
    expect(cachedWithSlash?.redirected).toBe(false);
  });

  it('3b. public/sw.js rejects vite-preview <div id="root"> SPA fallbacks on /about via isValidSeoHtmlResponse and serves /about, /about/, /guide, /privacy, /terms 100% offline', async () => {
    const swCode = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'public/sw.js'), 'utf8');
    let serverOnline = true;

    const spaIndexShell =
      '<!doctype html><html lang="tr"><body><div id="root"><main>Studio Shell</main></div><script type="module" src="/assets/index-BKJmJlyd.js"></script></body></html>';

    const seoDocs: Record<string, string> = {
      about: '<!doctype html><html lang="tr"><head><title>Hakkında</title></head><body><article data-seo="about">Hakkında İçerik</article></body></html>',
      guide: '<!doctype html><html lang="tr"><head><title>Rehber</title></head><body><article data-seo="guide">Rehber İçerik</article></body></html>',
      privacy: '<!doctype html><html lang="tr"><head><title>Gizlilik</title></head><body><article data-seo="privacy">KVKK ve Gizlilik</article></body></html>',
      terms: '<!doctype html><html lang="tr"><head><title>Koşullar</title></head><body><article data-seo="terms">Kullanım Koşulları</article></body></html>',
    };

    const harness = createInMemoryServiceWorkerHarness(swCode, async (url) => {
      if (!serverOnline) {
        throw new TypeError('Failed to fetch');
      }
      const p = url.pathname;
      if (p === '/' || p === '/index.html') {
        return makeSyntheticResponse(spaIndexShell, {
          status: 200,
          contentType: 'text/html; charset=utf-8',
        });
      }
      if (p === '/manifest.webmanifest') {
        return makeSyntheticResponse('{"name":"INKTROPE"}', {
          status: 200,
          contentType: 'application/manifest+json',
        });
      }
      if (p.endsWith('.png') || p.endsWith('.svg')) {
        return makeSyntheticResponse('ICON_BIN', {
          status: 200,
          contentType: p.endsWith('.svg') ? 'image/svg+xml' : 'image/png',
        });
      }

      // Simulate `vite preview` trap: slashless `/about`, `/guide`, `/privacy`, `/terms` return SPA `<div id="root">`!
      if (p === '/about' || p === '/guide' || p === '/privacy' || p === '/terms') {
        return makeSyntheticResponse(spaIndexShell, {
          status: 200,
          contentType: 'text/html; charset=utf-8',
        });
      }

      // Trailing-slash `/about/` or `/about/index.html` serves the real static SEO document!
      const seoMatch = p.match(/^\/(about|guide|privacy|terms)\/(?:index\.html)?$/);
      if (seoMatch) {
        return makeSyntheticResponse(seoDocs[seoMatch[1]], {
          status: 200,
          contentType: 'text/html; charset=utf-8',
          redirected: true,
        });
      }

      return makeSyntheticResponse('Not Found', { status: 404, contentType: 'text/plain' });
    });

    // Run SW install lifecycle (precaches CORE_SHELL_URLS + STATIC_SEO_URLS)
    await harness.triggerInstall();
    await harness.triggerActivate();

    // Sever network completely!
    serverOnline = false;

    for (const route of ['/about', '/about/', '/guide', '/privacy', '/terms']) {
      const res = await harness.dispatchNavigate(route);
      expect(res, `Offline SEO route ${route} must resolve`).not.toBeNull();
      expect(res!.status).toBe(200);
      expect(res!.redirected).toBe(false);
      const html = await res!.text();
      const expectedSlug = route.replace(/\//g, '');
      expect(html).toContain(`data-seo="${expectedSlug}"`);
      expect(html).not.toContain('id="root"');
    }

    // Offline SPA navigations with query params (`/?mode=draw`, `/?s=...`) still serve SPA shell cleanly
    const drawNav = await harness.dispatchNavigate('/?mode=draw');
    expect(drawNav?.status).toBe(200);
    expect(drawNav?.redirected).toBe(false);
    expect(await drawNav!.text()).toContain('id="root"');

    // Private `/api/*` endpoints are strictly bypassed (`respondWith` never called)
    const apiBypass = await harness.dispatchSubresourceFetch('/api/auth/me');
    expect(apiBypass).toBeNull();
  });

  it('3c. public/sw.js blocks 200 text/html SPA fallback responses from poisoning /assets/*.js and /assets/*.css caches', async () => {
    const swCode = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'public/sw.js'), 'utf8');
    let serveHtmlPoison = true;

    const harness = createInMemoryServiceWorkerHarness(swCode, async (url) => {
      if (serveHtmlPoison) {
        return makeSyntheticResponse('<!doctype html><div id="root">SPA Fallback</div>', {
          status: 200,
          contentType: 'text/html; charset=utf-8',
        });
      }
      if (url.pathname.endsWith('.js')) {
        return makeSyntheticResponse('export const ok = 1;', {
          status: 200,
          contentType: 'application/javascript; charset=utf-8',
          redirected: true,
        });
      }
      if (url.pathname.endsWith('.css')) {
        return makeSyntheticResponse('body { margin: 0; }', {
          status: 200,
          contentType: 'text/css; charset=utf-8',
          redirected: true,
        });
      }
      return makeSyntheticResponse('Not Found', { status: 404 });
    });

    // Phase 1: Server mistakenly returns `200 text/html` for `.js` and `.css` chunks -> MUST reject & NEVER cache!
    const poisonedJs = await harness.dispatchSubresourceFetch('/assets/DrawWorkspace-Dep78bd9.js');
    const poisonedCss = await harness.dispatchSubresourceFetch('/assets/index-tWEGLRFP.css');

    expect(poisonedJs).not.toBeNull();
    expect(poisonedJs!.status).toBe(0);
    expect(poisonedJs!.type).toBe('error');
    expect(poisonedCss).not.toBeNull();
    expect(poisonedCss!.status).toBe(0);
    expect(poisonedCss!.type).toBe('error');

    expect(await harness.matchCached('/assets/DrawWorkspace-Dep78bd9.js')).toBeUndefined();
    expect(await harness.matchCached('/assets/index-tWEGLRFP.css')).toBeUndefined();
    expect(await harness.listCacheKeys()).toEqual([]);

    // Phase 2: Authentic MIME responses arrive -> cached cleanly with `redirected === false`
    serveHtmlPoison = false;
    const validJs = await harness.dispatchSubresourceFetch('/assets/DrawWorkspace-Dep78bd9.js');
    const validCss = await harness.dispatchSubresourceFetch('/assets/index-tWEGLRFP.css');

    expect(validJs?.status).toBe(200);
    expect(validJs?.redirected).toBe(false);
    expect(await validJs!.text()).toBe('export const ok = 1;');

    expect(validCss?.status).toBe(200);
    expect(validCss?.redirected).toBe(false);
    expect(await validCss!.text()).toBe('body { margin: 0; }');

    expect(await harness.matchCached('/assets/DrawWorkspace-Dep78bd9.js')).toBeDefined();
    expect(await harness.matchCached('/assets/index-tWEGLRFP.css')).toBeDefined();
  });

  it('4. enforces CSP connect-src lock, pure-props error boundary / banner store isolation, and 0 banned technical jargon in TR/EN dictionaries', () => {
    // (a) CSP lock in `public/_headers` and `vercel.json` (`VETO-S2-11`, `VETO-S3-08`)
    for (const relPath of ['public/_headers', 'vercel.json']) {
      const txt = fsMod.readFileSync(pathMod.join(REPO_ROOT, relPath), 'utf8');
      expect(txt, `${relPath} must preserve exact connect-src`).toContain(
        "connect-src 'self' blob: data:;"
      );
      expect(txt, `${relPath} must preserve script-src`).toContain("script-src 'self' blob:;");
      expect(txt, `${relPath} must preserve object-src`).toContain("object-src 'none';");
      expect(txt, `${relPath} must preserve frame-ancestors`).toContain("frame-ancestors 'none'");

      const connectDirectives = txt.match(/connect-src[^;]+;/g) ?? [];
      expect(connectDirectives.length).toBeGreaterThan(0);
      for (const dir of connectDirectives) {
        expect(dir).not.toMatch(/localhost|127\.0\.0\.1|\*|ws:|wss:/i);
      }
    }

    // (b) Pure-props isolation (`0` `useStudioStore` imports) in error boundaries & `StorageHealthBanner`, wired in `App.tsx`
    const purePropsUiFiles = [
      'src/components/ui/ModalErrorBoundary.tsx',
      'src/components/ui/WorkspaceErrorBoundary.tsx',
      'src/components/ui/StorageHealthBanner.tsx',
    ];
    for (const rel of purePropsUiFiles) {
      const raw = stripCommentsPreserveLines(
        fsMod.readFileSync(pathMod.join(REPO_ROOT, rel), 'utf8')
      );
      expect(raw, `${rel} must have 0 useStudioStore references`).not.toMatch(/\buseStudioStore\b/);
    }

    const appSrc = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'src/App.tsx'), 'utf8');
    expect(appSrc).toContain('<StorageHealthBanner');
    expect(appSrc).toContain('<WorkspaceErrorBoundary');
    expect(appSrc).toContain('<ConsoleBarErrorBoundary');
    expect(appSrc).toContain('<ModalErrorBoundary');

    // (c) Zero banned technical jargon across TR & EN dictionary strings (`VETO-S3-07`)
    // (`legalPrivacyPoint1Body` is the pre-existing statutory KVKK/GDPR privacy policy disclosure from F1-01)
    const universalBannedJargonRe =
      /\b(AbortController|ServiceWorker|BroadcastChannel|Tombstone|EOCD|IHDR|ChunkLoadError|QuotaExceededError|DOMException|Failed to fetch)\b/i;
    const uiIndexedDbJargonRe = /\bIndexedDB\b/i;

    const jargonLeaks: string[] = [];
    for (const locale of ['tr', 'en'] as const) {
      const dict = TRANSLATIONS[locale];
      for (const [key, val] of Object.entries(dict)) {
        if (universalBannedJargonRe.test(val)) {
          jargonLeaks.push(`${locale}.${key}: ${val}`);
        } else if (key !== 'legalPrivacyPoint1Body' && uiIndexedDbJargonRe.test(val)) {
          jargonLeaks.push(`${locale}.${key}: ${val}`);
        }
      }
    }
    expect(jargonLeaks).toEqual([]);
  });

  it('5. [DBT-KAPI2B-QA4-01] lazyWithRetry keeps entry.lazyComponent in Rejected state for ErrorBoundary propagation (0 infinite retry storm) and recovers in 1 fresh load via resetLazyModule', async () => {
    interface ReactLazyInternal {
      _payload: unknown;
      _init: (payload: unknown) => unknown;
    }

    const moduleKey = 'test:r2-modal-chunk-recovery';
    let factoryCallCount = 0;
    let shouldResolve = false;

    const RecoveredModalComponent = ({ label }: { label: string }) => label;

    const WrappedLazy = lazyWithRetry(
      moduleKey,
      async () => {
        factoryCallCount += 1;
        if (!shouldResolve) {
          throw new TypeError('Failed to fetch dynamically imported module: /assets/ExportModal.js');
        }
        return { default: RecoveredModalComponent };
      },
      { retryDelayMs: 0 }
    );

    const invokeWrapper = (props: { label: string }) =>
      (WrappedLazy as unknown as (p: { label: string }) => { type: unknown; props: unknown })(
        props
      );

    // 1st render kicks off dynamic `import()` and throws pending Promise (React Suspense contract)
    const el1 = invokeWrapper({ label: 'initial' });
    const lazyExotic1 = el1.type as ReactLazyInternal;
    expect(typeof lazyExotic1._init).toBe('function');

    let thrownPendingPromise: Promise<unknown> | null = null;
    try {
      lazyExotic1._init(lazyExotic1._payload);
    } catch (thrown) {
      expect(thrown).toBeInstanceOf(Promise);
      thrownPendingPromise = thrown as Promise<unknown>;
    }
    expect(thrownPendingPromise).not.toBeNull();
    expect(factoryCallCount).toBe(1);

    // Wait for dynamic `import()` rejection to settle
    await expect(thrownPendingPromise).rejects.toSatisfy((err: unknown) => isChunkLoadError(err));

    // Subsequent React Suspense re-renders MUST keep the exact same `entry.lazyComponent` in `Rejected` state
    // (synchronously throwing `err` up to ModalErrorBoundary / WorkspaceErrorBoundary with 0 extra network retries!)
    for (let reRender = 0; reRender < 4; reRender++) {
      const elNext = invokeWrapper({ label: `rerender-${reRender}` });
      expect(elNext.type).toBe(el1.type);
      const lazyNext = elNext.type as ReactLazyInternal;
      expect(() => lazyNext._init(lazyNext._payload)).toThrow(
        /Failed to fetch dynamically imported module/
      );
    }
    expect(factoryCallCount).toBe(1);

    // Clicking Retry / Close triggers `resetLazyModule(moduleKey)` -> recovers in 1 single fresh load!
    shouldResolve = true;
    resetLazyModule(moduleKey);

    const elRetry = invokeWrapper({ label: 'recovered' });
    expect(elRetry.type).not.toBe(el1.type);
    const lazyRetry = elRetry.type as ReactLazyInternal;

    let retryPromise: Promise<unknown> | null = null;
    try {
      lazyRetry._init(lazyRetry._payload);
    } catch (thrown) {
      retryPromise = thrown as Promise<unknown>;
    }
    expect(retryPromise).not.toBeNull();
    await retryPromise;
    expect(factoryCallCount).toBe(2);

    // Once resolved, subsequent renders bypass Suspense and render `RecoveredModalComponent` synchronously (`factoryCallCount` stays 2)
    const elSync = invokeWrapper({ label: 'sync-fast-path' });
    expect(elSync.type).toBe(RecoveredModalComponent);
    expect(factoryCallCount).toBe(2);
  });
});

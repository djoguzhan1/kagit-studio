const CACHE_NAME = /*__INKTROPE_SW_CACHE_NAME__*/ 'inktrope-v5-dev';

const CORE_SHELL_URLS = /*__INKTROPE_CORE_SHELL_URLS__*/ [
  '/',
  '/manifest.webmanifest',
  '/icon.svg',
  '/icon-180.png',
  '/icon-192.png',
  '/icon-512.png',
];

const STATIC_SEO_URLS = /*__INKTROPE_STATIC_SEO_URLS__*/ [
  '/about',
  '/guide',
  '/privacy',
  '/terms',
];

const DEFERRED_STUDIO_URLS = /*__INKTROPE_DEFERRED_STUDIO_URLS__*/ [];

const SEO_SLUG_SET = new Set(['about', 'guide', 'privacy', 'terms']);

function resolveCanonicalSeoRoute(pathname) {
  const trimmed = pathname.replace(/\/index\.html$/i, '').replace(/\/+$/, '');
  if (!trimmed.startsWith('/')) return null;
  const slug = trimmed.slice(1);
  if (SEO_SLUG_SET.has(slug)) {
    return `/${slug}`;
  }
  return null;
}

/**
 * Strips `response.redirected === true` before caching or responding so Chromium
 * navigations (`redirect: 'manual'` / static directory slashes) never fail with `ERR_FAILED` (`VETO-S3-14`).
 */
async function cleanRedirectedResponse(res) {
  if (!res) return res;
  if (!res.redirected) return res;
  const body = await res.blob();
  const headers = new Headers(res.headers);
  return new Response(body, {
    status: res.status || 200,
    statusText: res.statusText || 'OK',
    headers,
  });
}

/**
 * Guards `/assets/*` and static subresources against SPA HTML fallback MIME poisoning:
 * a `text/html` fallback must NEVER be cached under a `.js` / `.css` / `.woff2` / `.wasm` key.
 */
function isValidAssetResponse(pathname, res) {
  if (!res || res.status !== 200) return false;
  if (res.type !== 'basic' && res.type !== 'default') return false;
  const ct = (res.headers.get('content-type') || '').toLowerCase();

  if (/\.(?:m?js)$/i.test(pathname)) {
    if (ct.includes('text/html')) return false;
    if (ct && !ct.includes('javascript') && !ct.includes('ecmascript')) return false;
    return true;
  }
  if (/\.css$/i.test(pathname)) {
    if (ct.includes('text/html')) return false;
    if (ct && !ct.includes('text/css')) return false;
    return true;
  }
  if (/\.(?:woff2|wasm|png|jpe?g|webp|svg|ico)$/i.test(pathname)) {
    if (ct.includes('text/html')) return false;
    return true;
  }
  if (/\.webmanifest$/i.test(pathname)) {
    if (ct.includes('text/html')) return false;
    return true;
  }
  return true;
}

function isValidHtmlDocumentResponse(res) {
  if (!res || res.status !== 200) return false;
  if (res.type !== 'basic' && res.type !== 'default') return false;
  const ct = (res.headers.get('content-type') || '').toLowerCase();
  return !ct || ct.includes('text/html');
}

/**
 * Ensures a fetched static SEO page (`/about`, `/guide`, `/privacy`, `/terms`) is a genuine
 * standalone HTML document and NEVER the SPA `/index.html` fallback shell (`<div id="root">`).
 */
function isValidSeoHtmlResponse(res, htmlText) {
  if (!isValidHtmlDocumentResponse(res)) return false;
  if (typeof htmlText !== 'string' || htmlText.trim().length === 0) return false;
  if (/<div\s+id=["']root["']/i.test(htmlText)) return false;
  return /<(?:!doctype\s+html|html)\b/i.test(htmlText);
}

/**
 * Fetches a canonical static SEO route using `redirect: 'follow'` across trailing-slash
 * directory candidates (`[`${canonicalSeo}/`, `${canonicalSeo}/index.html`, canonicalSeo]`)
 * so neither Cloudflare `auto-trailing-slash` `307/308` redirects (`opaqueredirect` on `req.redirect === 'manual'`)
 * nor SPA fallback servers (`vite preview`) can break or poison SEO pages (`RT3-VETO-01`).
 * Stores the clean non-redirected response under both `canonicalSeo` and `${canonicalSeo}/`.
 */
async function fetchAndCacheCanonicalSeoRoute(cache, canonicalSeo) {
  const candidates = [`${canonicalSeo}/`, `${canonicalSeo}/index.html`, canonicalSeo];
  for (let i = 0; i < candidates.length; i++) {
    const candidateUrl = candidates[i];
    try {
      const res = await fetch(candidateUrl, {
        cache: 'no-cache',
        redirect: 'follow',
        credentials: 'same-origin',
      });
      if (!isValidHtmlDocumentResponse(res)) continue;
      const htmlText = await res.text();
      if (!isValidSeoHtmlResponse(res, htmlText)) continue;

      const headers = new Headers(res.headers);
      if (!headers.has('content-type')) {
        headers.set('content-type', 'text/html; charset=utf-8');
      }
      const clean = await cleanRedirectedResponse(
        new Response(htmlText, {
          status: 200,
          statusText: res.statusText || 'OK',
          headers,
        })
      );
      await Promise.all([
        cache.put(canonicalSeo, clean.clone()),
        cache.put(`${canonicalSeo}/`, clean.clone()),
      ]);
      return clean;
    } catch {
      // Try next candidate
    }
  }
  return null;
}

async function fetchAndCacheCanonicalUrl(cache, urlPath, isHtmlDoc) {
  const res = await fetch(urlPath, {
    cache: 'no-cache',
    redirect: 'follow',
    credentials: 'same-origin',
  });
  const clean = await cleanRedirectedResponse(res);
  if (isHtmlDoc) {
    if (!isValidHtmlDocumentResponse(clean)) {
      throw new Error(`Invalid HTML precache response for ${urlPath}`);
    }
  } else if (!isValidAssetResponse(urlPath, clean)) {
    throw new Error(`Invalid asset precache response for ${urlPath}`);
  }
  await cache.put(urlPath, clean);
}

let deferredWarmupPromise = null;

function warmDeferredStudioAssets() {
  if (deferredWarmupPromise || DEFERRED_STUDIO_URLS.length === 0) {
    return deferredWarmupPromise || Promise.resolve();
  }
  deferredWarmupPromise = caches
    .open(CACHE_NAME)
    .then(async (cache) => {
      const queue = DEFERRED_STUDIO_URLS.slice();
      const workers = Array.from({ length: Math.min(4, queue.length) }, async () => {
        while (queue.length > 0) {
          const nextUrl = queue.shift();
          if (!nextUrl) break;
          try {
            const existing = await cache.match(nextUrl);
            if (existing) continue;
            const res = await fetch(nextUrl, {
              redirect: 'follow',
              credentials: 'same-origin',
            });
            if (!isValidAssetResponse(nextUrl, res)) continue;
            const clean = await cleanRedirectedResponse(res);
            await cache.put(nextUrl, clean);
          } catch {
            // Best-effort idle warmup — ignore offline / transient failures
          }
        }
      });
      await Promise.all(workers);
    })
    .catch(() => undefined);

  return deferredWarmupPromise;
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then(async (cache) => {
        await Promise.all(
          CORE_SHELL_URLS.map((u) => fetchAndCacheCanonicalUrl(cache, u, u === '/'))
        );
        // Best-effort precache of static SEO pages (`/about`, `/guide`, `/privacy`, `/terms`)
        await Promise.all(
          STATIC_SEO_URLS.map((seoUrl) => {
            const canonical = resolveCanonicalSeoRoute(seoUrl) || seoUrl;
            return fetchAndCacheCanonicalSeoRoute(cache, canonical).catch(() => undefined);
          })
        );
      })
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
      .then(() => {
        void warmDeferredStudioAssets();
      })
  );
});

self.addEventListener('message', (event) => {
  const data = event.data;
  if (!data || typeof data !== 'object') return;
  if (data.type === 'SKIP_WAITING') {
    const p = self.skipWaiting();
    if (typeof event.waitUntil === 'function') {
      event.waitUntil(Promise.resolve(p));
    }
  } else if (data.type === 'WARM_STUDIO_ASSETS') {
    void warmDeferredStudioAssets();
  }
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Absolute bypass for private API, auth, OAuth, share, and cloud-sync endpoints
  if (url.pathname === '/api' || url.pathname.startsWith('/api/')) return;

  // 1. Static SEO routes (`/about`, `/guide`, `/privacy`, `/terms` with or without trailing slash)
  // NEVER fall back to `/` SPA shell (`VETO-S3-14` / `RT3-VETO-01`)!
  const canonicalSeo = resolveCanonicalSeoRoute(url.pathname);
  if (canonicalSeo !== null) {
    event.respondWith(
      (async () => {
        const cache = await caches.open(CACHE_NAME);
        const liveSeo = await fetchAndCacheCanonicalSeoRoute(cache, canonicalSeo);
        if (liveSeo) {
          return liveSeo;
        }
        const cachedCandidates = [
          await cache.match(canonicalSeo),
          await cache.match(`${canonicalSeo}/`),
          await cache.match(`${canonicalSeo}/index.html`),
        ];
        for (let i = 0; i < cachedCandidates.length; i++) {
          const cand = cachedCandidates[i];
          if (!cand) continue;
          const text = await cand.clone().text();
          if (isValidSeoHtmlResponse(cand, text)) {
            return cleanRedirectedResponse(cand);
          }
        }
        return new Response('Offline', {
          status: 503,
          headers: { 'Content-Type': 'text/plain; charset=utf-8' },
        });
      })()
    );
    return;
  }

  // 2. SPA HTML navigations (`/`, `/cast`, `/studio/:id`, `/s/:id`, `/?s=...`, `/?auth=ok`) — query string preserved in URL bar
  const isSpaNavigation =
    canonicalSeo === null &&
    !url.pathname.startsWith('/assets/') &&
    (req.mode === 'navigate' ||
      url.pathname === '/' ||
      url.pathname === '/index.html' ||
      url.pathname === '/cast' ||
      url.pathname.startsWith('/studio/') ||
      url.pathname.startsWith('/s/'));

  if (isSpaNavigation) {
    event.respondWith(
      (async () => {
        const cache = await caches.open(CACHE_NAME);
        try {
          const netRes = await fetch(req.url, {
            redirect: 'follow',
            credentials: 'same-origin',
            headers: req.headers,
          });
          const clean = await cleanRedirectedResponse(netRes);
          if (isValidHtmlDocumentResponse(clean)) {
            await cache.put('/', clean.clone());
            return clean;
          }
        } catch {
          // Offline fallback to precached canonical `'/'` shell
        }
        const cachedShell = (await cache.match('/')) || (await cache.match('/index.html'));
        if (cachedShell) {
          return cleanRedirectedResponse(cachedShell);
        }
        return Response.error();
      })()
    );
    return;
  }

  // 3. Hashed immutable Vite assets (`/assets/*`) & static shell subresources with strict MIME guard
  const isImmutableHashedAsset =
    url.pathname.startsWith('/assets/') && /-[A-Za-z0-9_-]{8,}\.[a-z0-9]+$/i.test(url.pathname);

  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(req);

      if (cached && isImmutableHashedAsset) {
        return cleanRedirectedResponse(cached);
      }

      const fetchAndUpdate = async () => {
        const netRes = await fetch(req.url, {
          redirect: 'follow',
          credentials: 'same-origin',
        });
        if (!isValidAssetResponse(url.pathname, netRes)) {
          if (cached) return cleanRedirectedResponse(cached);
          return Response.error();
        }
        const clean = await cleanRedirectedResponse(netRes);
        await cache.put(req, clean.clone());
        return clean;
      };

      if (cached) {
        void fetchAndUpdate().catch(() => undefined);
        return cleanRedirectedResponse(cached);
      }

      try {
        return await fetchAndUpdate();
      } catch {
        return Response.error();
      }
    })()
  );
});

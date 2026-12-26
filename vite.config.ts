import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * Strips legacy `.woff` fallback sources from `@fontsource/*.css` at build/transform time
 * while preserving 100% of `.woff2` Latin + Turkish (`latin-ext`) font faces.
 */
function stripLegacyWoffSources(): Plugin {
  return {
    name: 'inktrope-strip-legacy-woff',
    enforce: 'pre',
    transform(code, id) {
      const cleanId = id.split('?')[0].replace(/\\/g, '/');
      if (!cleanId.includes('@fontsource') || !cleanId.endsWith('.css')) return null;
      const next = code
        .replace(/,\s*url\([^)]+\.woff\)\s*format\(['"]woff['"]\)/g, '')
        .replace(/url\([^)]+\.woff\)\s*format\(['"]woff['"]\)\s*,\s*/g, '');
      return next === code ? null : { code: next, map: null };
    },
  };
}

function extractHtmlAssetUrls(indexHtml: string): string[] {
  const found: string[] = [];
  const addUrl = (raw: string | undefined) => {
    if (!raw) return;
    const clean = raw.trim();
    if (!clean.startsWith('/') || clean.startsWith('//')) return;
    if (!found.includes(clean)) found.push(clean);
  };

  const scriptTagRe = /<script\b[^>]*>/gi;
  let tagMatch: RegExpExecArray | null;
  while ((tagMatch = scriptTagRe.exec(indexHtml)) !== null) {
    const tag = tagMatch[0];
    if (!/\btype\s*=\s*['"]module['"]/i.test(tag)) continue;
    const srcMatch = tag.match(/\bsrc\s*=\s*['"]([^'"]+)['"]/i);
    addUrl(srcMatch?.[1]);
  }

  const linkTagRe = /<link\b[^>]*>/gi;
  while ((tagMatch = linkTagRe.exec(indexHtml)) !== null) {
    const tag = tagMatch[0];
    if (!/\brel\s*=\s*['"](?:modulepreload|stylesheet)['"]/i.test(tag)) continue;
    const hrefMatch = tag.match(/\bhref\s*=\s*['"]([^'"]+)['"]/i);
    addUrl(hrefMatch?.[1]);
  }

  return found;
}

/**
 * Parses emitted `<outDir>/index.html` and injects a content-hashed cache manifest into `<outDir>/sw.js`.
 */
function inktropePwaManifestPlugin(): Plugin {
  let fallbackOutDir = 'dist';

  return {
    name: 'inktrope-pwa-manifest',
    apply: 'build',
    configResolved(config) {
      fallbackOutDir = path.resolve(config.root, config.build.outDir || 'dist');
    },
    writeBundle(outputOptions) {
      const outDir = outputOptions.dir ? path.resolve(outputOptions.dir) : fallbackOutDir;
      const indexHtmlPath = path.join(outDir, 'index.html');
      const swPath = path.join(outDir, 'sw.js');
      if (!fs.existsSync(indexHtmlPath) || !fs.existsSync(swPath)) return;

      const indexHtml = fs.readFileSync(indexHtmlPath, 'utf8');
      const entryAssets = extractHtmlAssetUrls(indexHtml);

      const coreShellSet = new Set<string>(['/', '/manifest.webmanifest']);
      for (const rootAsset of ['/icon.svg', '/icon-180.png', '/icon-192.png', '/icon-512.png']) {
        if (fs.existsSync(path.join(outDir, rootAsset.slice(1)))) {
          coreShellSet.add(rootAsset);
        }
      }
      for (const assetUrl of entryAssets) {
        coreShellSet.add(assetUrl);
      }

      const staticSeoUrls: string[] = [];
      for (const slug of ['about', 'guide', 'privacy', 'terms']) {
        if (fs.existsSync(path.join(outDir, slug, 'index.html'))) {
          staticSeoUrls.push(`/${slug}`);
        }
      }

      const deferredStudioUrls: string[] = [];
      const assetsDir = path.join(outDir, 'assets');
      if (fs.existsSync(assetsDir)) {
        const assetEntries = fs.readdirSync(assetsDir).sort();
        for (const fileName of assetEntries) {
          if (fileName.endsWith('.map')) continue;
          const urlPath = `/assets/${fileName}`;
          if (coreShellSet.has(urlPath)) continue;
          if (/\.(?:m?js|css|woff2|wasm)$/i.test(fileName)) {
            deferredStudioUrls.push(urlPath);
          }
        }
      }

      const coreShellUrls = Array.from(coreShellSet);
      const hashInput = JSON.stringify({
        core: coreShellUrls,
        seo: staticSeoUrls,
        deferred: deferredStudioUrls,
        indexSha: crypto.createHash('sha256').update(indexHtml).digest('hex').slice(0, 12),
      });
      const buildHash = crypto.createHash('sha256').update(hashInput).digest('hex').slice(0, 10);
      const cacheName = `inktrope-v5-${buildHash}`;

      let swCode = fs.readFileSync(swPath, 'utf8');
      swCode = swCode
        .replace(
          /\/\*__INKTROPE_SW_CACHE_NAME__\*\/\s*['"][^'"]*['"]/,
          JSON.stringify(cacheName)
        )
        .replace(
          /\/\*__INKTROPE_CORE_SHELL_URLS__\*\/\s*\[[\s\S]*?\]/,
          JSON.stringify(coreShellUrls, null, 2)
        )
        .replace(
          /\/\*__INKTROPE_STATIC_SEO_URLS__\*\/\s*\[[\s\S]*?\]/,
          JSON.stringify(staticSeoUrls, null, 2)
        )
        .replace(
          /\/\*__INKTROPE_DEFERRED_STUDIO_URLS__\*\/\s*\[[\s\S]*?\]/,
          JSON.stringify(deferredStudioUrls, null, 2)
        );

      fs.writeFileSync(swPath, swCode, 'utf8');
    },
  };
}

const CHUNK_GROUPS: Record<string, readonly string[]> = {
  'i18n-dict': ['/src/i18n/translations.ts'],
  'platform-core': [
    '/src/types/studio.ts',
    '/src/store/useStudioStore.ts',
    '/src/platform/legacyStorageMigration.ts',
    '/src/platform/canonicalMediaMime.ts',
    '/src/platform/scopeEpochGuard.ts',
    '/src/platform/tabSyncChannel.ts',
    '/src/platform/lazyWithRetry.ts',
    '/src/platform/mediaIntakeGate.ts',
    '/src/platform/mediaAudioGate.ts',
    '/src/platform/mediaCaptureGuard.ts',
    '/src/platform/archiveValidator.ts',
    '/src/platform/zipBuilder.ts',
    '/src/platform/actorSchemaValidator.ts',
    '/src/platform/db.ts',
    '/src/platform/cloudSync.ts',
    '/src/platform/opfsWriterWorker.ts',
    '/src/platform/portableVaultArchive.ts',
    '/src/platform/shareCodec.ts',
    '/src/platform/sampleHeroAsset.ts',
    '/src/platform/moduleLoaders.ts',
  ],
};

function resolveManualChunk(rawId: string): string | undefined {
  const id = rawId.split('?')[0].replace(/\\/g, '/');
  if (id.includes('/node_modules/')) {
    if (/\/node_modules\/(react|react-dom|scheduler|zustand|idb-keyval)\//.test(id)) {
      return 'react-vendor';
    }
    if (id.includes('/node_modules/lucide-react/')) {
      return 'icons-vendor';
    }
    return undefined;
  }

  for (const [chunkName, suffixes] of Object.entries(CHUNK_GROUPS)) {
    for (let i = 0; i < suffixes.length; i++) {
      if (id.endsWith(suffixes[i])) {
        return chunkName;
      }
    }
  }
  return undefined;
}

export default defineConfig({
  plugins: [stripLegacyWoffSources(), react(), inktropePwaManifestPlugin()],
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: resolveManualChunk,
      },
    },
  },
});

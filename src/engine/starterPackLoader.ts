/**
 * Starter Pack Loader (`/starter-pack/v1/`)
 * ---------------------------------------------------------------------------
 * Pure, cycle-free leaf engine module for fetching, validating, caching, and
 * offline-falling-back to KÂĞIT Studio's `/starter-pack/v1/` manifest and
 * binary assets.
 */

export const STARTER_PACK_BASE_PATH = '/starter-pack/v1/';
export const STARTER_PACK_SCHEMA_VERSION = 1 as const;

export const MAX_ASSET_CACHE_ENTRIES = 32;
export const MAX_MANIFEST_CACHE_ENTRIES = 8;
export const DEFAULT_MAX_ASSET_BYTES = 16 * 1024 * 1024; // 16 MiB

export type StarterPackSource = 'remote-starter-pack' | 'embedded-fallback';

export interface StarterPackCharacterEntry {
  id: string;
  name: string;
  nameEn?: string;
  description?: string;
  kind: 'humanoid' | 'quadruped' | 'creature' | 'prop' | (string & {});
  assetPath: string;
  thumbnailPath?: string;
  defaultWorldId?: string;
  defaultPreset?: string;
  essential?: boolean;
  width?: number;
  height?: number;
  tags?: string[];
}

export interface StarterPackWorldEntry {
  id: 'rainy' | 'meadow' | 'space' | 'concert' | 'escape' | (string & {});
  name: string;
  nameEn?: string;
  description?: string;
  backdropPath?: string;
  thumbnailPath?: string;
  ambientColor?: string;
  essential?: boolean;
  tags?: string[];
}

export interface StarterPackAudioEntry {
  id: string;
  name: string;
  nameEn?: string;
  category: 'foley' | 'ambience' | 'music' | 'voice' | (string & {});
  assetPath: string;
  durationSec?: number;
  loop?: boolean;
  worldId?: string;
  essential?: boolean;
}

export interface StarterPackManifest {
  schemaVersion: number;
  packId: string;
  version: string;
  generatedAt?: string;
  characters: StarterPackCharacterEntry[];
  worlds: StarterPackWorldEntry[];
  audio: StarterPackAudioEntry[];
}

export interface LoadStarterPackManifestOptions {
  baseUrl?: string;
  fetchFn?: typeof fetch;
  forceRefresh?: boolean;
  signal?: AbortSignal;
}

export interface LoadStarterPackManifestResult {
  manifest: StarterPackManifest;
  source: StarterPackSource;
}

export interface LoadStarterPackAssetOptions {
  baseUrl?: string;
  fetchFn?: typeof fetch;
  maxBytes?: number;
  signal?: AbortSignal;
}

export interface LoadStarterPackAssetResult {
  bytes: Uint8Array;
  url: string;
  fromCache: boolean;
}

export interface PreloadStarterPackEssentialsResult {
  manifest: StarterPackManifest;
  source: StarterPackSource;
  preloadedAssets: string[];
  failedAssets: string[];
}

/**
 * Canonical offline fallback manifest aligned with `starterPresets.ts`,
 * `sampleHeroAsset.ts`, `starterFlipbookShell.ts`, and `storybookWorlds.ts`.
 */
const EMBEDDED_FALLBACK_MANIFEST: StarterPackManifest = {
  schemaVersion: STARTER_PACK_SCHEMA_VERSION,
  packId: 'kagit-starter-pack-v1',
  version: '1.0.0-embedded',
  characters: [
    {
      id: 'horned-baron',
      name: 'Şapkalı Baron',
      nameEn: 'Horned Baron',
      description: 'Official hand-inked studio mascot pre-rigged with 2-Bone IK pins.',
      kind: 'humanoid',
      assetPath: 'characters/horned-baron.png',
      defaultWorldId: 'meadow',
      defaultPreset: 'bounce',
      essential: true,
      width: 542,
      height: 640,
      tags: ['mascot', 'ik-rig', 'hand-inked'],
    },
    {
      id: 'ornek-a4-4kare-defter',
      name: 'Örnek A4 4-Kare Defter',
      nameEn: 'Sample A4 4-Pose Sketchbook',
      description: 'Desk-lit A4 sketchbook 2x2 grid with Non-Photo Blue guides.',
      kind: 'prop',
      assetPath: 'characters/ornek-a4-4kare-defter.jpg',
      defaultWorldId: 'rainy',
      essential: false,
      width: 1200,
      height: 900,
      tags: ['paper-camera', 'sketchbook', '2x2-grid'],
    },
    {
      id: 'kagit-ucak-ruzgar',
      name: 'Kağıt Uçak & Rüzgar',
      nameEn: 'Paper Plane & Wind',
      description: '16-frame hand-inked starter flipbook sequence at 12 FPS.',
      kind: 'prop',
      assetPath: 'characters/kagit-ucak-ruzgar.png',
      defaultWorldId: 'meadow',
      essential: false,
      tags: ['flipbook', 'starter-demo', '12fps'],
    },
  ],
  worlds: [
    {
      id: 'rainy',
      name: 'Yağmurlu Gece',
      nameEn: 'Rainy Night',
      description: 'Stormy night street with puddle reflections and lightning flashes.',
      ambientColor: '#172338',
      essential: true,
      tags: ['storybook', 'night', 'rain'],
    },
    {
      id: 'meadow',
      name: 'Güneşli Çayır',
      nameEn: 'Sunlit Meadow',
      description: 'Buoyant sunlit hilltop stroll with drifting clouds.',
      ambientColor: '#78B7D0',
      essential: true,
      tags: ['storybook', 'daylight', 'meadow'],
    },
    {
      id: 'space',
      name: 'Uzay Boşluğu',
      nameEn: 'Deep Space',
      description: 'Zero-gravity starfield and floating nebula backdrop.',
      ambientColor: '#0B0F1E',
      tags: ['storybook', 'sci-fi', 'space'],
    },
    {
      id: 'concert',
      name: 'Konser Sahnesi',
      nameEn: 'Concert Stage',
      description: 'Dramatic stage spotlights and rhythmic crowd silhouette.',
      ambientColor: '#2A1238',
      tags: ['storybook', 'stage', 'music'],
    },
    {
      id: 'escape',
      name: 'Kaçış Koridoru',
      nameEn: 'Escape Corridor',
      description: 'High-tempo chase corridor with dramatic perspective lines.',
      ambientColor: '#2C1D1A',
      tags: ['storybook', 'action', 'chase'],
    },
  ],
  audio: [
    {
      id: 'rain-puddle-ambience',
      name: 'Yağmur & Su Birikintisi',
      nameEn: 'Rain & Puddle Ambience',
      category: 'ambience',
      assetPath: 'audio/rain-puddle-ambience.wav',
      loop: true,
      worldId: 'rainy',
      essential: false,
    },
    {
      id: 'meadow-breeze-ambience',
      name: 'Çayır Esintisi',
      nameEn: 'Meadow Breeze',
      category: 'ambience',
      assetPath: 'audio/meadow-breeze-ambience.wav',
      loop: true,
      worldId: 'meadow',
      essential: false,
    },
    {
      id: 'paper-rustle-foley',
      name: 'Kağıt Hışırtısı',
      nameEn: 'Paper Rustle Foley',
      category: 'foley',
      assetPath: 'audio/paper-rustle-foley.wav',
      loop: false,
      essential: false,
    },
  ],
};

const manifestCache = new Map<string, LoadStarterPackManifestResult>();
const assetCache = new Map<string, Uint8Array>();

function normalizeBaseUrl(baseUrl?: string): string {
  if (!baseUrl) return '';
  const trimmed = baseUrl.trim();
  if (!trimmed || trimmed === '/') return '';
  return trimmed.replace(/\/+$/, '');
}

function resolveStarterPackUrl(relativePath: string, baseUrl?: string): string {
  const base = normalizeBaseUrl(baseUrl);
  return `${base}${STARTER_PACK_BASE_PATH}${relativePath}`;
}

function getDefaultFetch(fetchFn?: typeof fetch): typeof fetch | null {
  if (typeof fetchFn === 'function') return fetchFn;
  if (typeof globalThis.fetch === 'function') return globalThis.fetch.bind(globalThis);
  return null;
}

function setBoundedManifestCache(key: string, value: LoadStarterPackManifestResult): void {
  if (manifestCache.has(key)) {
    manifestCache.delete(key);
  } else if (manifestCache.size >= MAX_MANIFEST_CACHE_ENTRIES) {
    const oldestKey = manifestCache.keys().next().value;
    if (oldestKey !== undefined) {
      manifestCache.delete(oldestKey);
    }
  }
  manifestCache.set(key, value);
}

function setBoundedAssetCache(key: string, bytes: Uint8Array): void {
  if (assetCache.has(key)) {
    assetCache.delete(key);
  } else if (assetCache.size >= MAX_ASSET_CACHE_ENTRIES) {
    const oldestKey = assetCache.keys().next().value;
    if (oldestKey !== undefined) {
      assetCache.delete(oldestKey);
    }
  }
  assetCache.set(key, bytes);
}

function touchAssetCache(key: string): Uint8Array | undefined {
  const existing = assetCache.get(key);
  if (!existing) return undefined;
  // Refresh LRU recency
  assetCache.delete(key);
  assetCache.set(key, existing);
  return existing;
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

function assertSafePathCandidate(candidate: string, rawPath: string): void {
  if (
    candidate.includes('\0') ||
    candidate.includes('\\') ||
    candidate.startsWith('//') ||
    /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(candidate)
  ) {
    throw new Error(`Invalid starter pack asset path: "${rawPath}"`);
  }

  const withoutLeading = candidate.replace(/^\/+/, '');
  if (!withoutLeading) {
    throw new Error(`Starter pack asset path must point to a file: "${rawPath}"`);
  }

  const segments = withoutLeading.split('/');
  for (const seg of segments) {
    if (!seg || seg === '.' || seg === '..') {
      throw new Error(`Path traversal is not allowed in starter pack asset path: "${rawPath}"`);
    }
  }
}

/**
 * Validates and normalizes a relative starter-pack asset path.
 * Rejects path traversal (`..`), double/multi-encoded traversal (`%252e%252e%252f`),
 * backslashes, null bytes, protocol-relative paths (`//`), absolute URLs, and
 * scheme/protocol injection.
 */
function sanitizeRelativeAssetPath(rawPath: string): string {
  if (typeof rawPath !== 'string') {
    throw new Error('Starter pack asset path must be a string.');
  }

  const trimmed = rawPath.trim();
  if (!trimmed) {
    throw new Error('Starter pack asset path cannot be empty.');
  }

  assertSafePathCandidate(trimmed, rawPath);

  // Iteratively decode URI components to defeat single/double/multi-encoded traversal
  let current = trimmed;
  const maxDecodePasses = 8;
  for (let pass = 0; pass < maxDecodePasses; pass++) {
    let next: string;
    try {
      next = decodeURIComponent(current);
    } catch {
      throw new Error(`Malformed URI encoding in starter pack asset path: "${rawPath}"`);
    }
    if (next === current) {
      break;
    }
    assertSafePathCandidate(next, rawPath);
    current = next;
  }

  // If percent-encoding still remains after bounded passes, reject defensively
  if (/%[0-9a-fA-F]{2}/.test(current)) {
    throw new Error(`Nested URI encoding is not allowed in starter pack asset path: "${rawPath}"`);
  }

  return trimmed.replace(/^\/+/, '');
}

function validateManifest(raw: unknown): StarterPackManifest | null {
  if (!isPlainRecord(raw)) return null;
  if (raw.schemaVersion !== STARTER_PACK_SCHEMA_VERSION) return null;

  if (!Array.isArray(raw.characters) || raw.characters.length === 0) return null;
  if (!Array.isArray(raw.worlds) || raw.worlds.length === 0) return null;
  if (raw.audio !== undefined && !Array.isArray(raw.audio)) return null;

  const characters: StarterPackCharacterEntry[] = [];
  for (const entry of raw.characters) {
    if (!isPlainRecord(entry)) return null;
    if (!isNonEmptyString(entry.id) || !isNonEmptyString(entry.name) || !isNonEmptyString(entry.assetPath)) {
      return null;
    }
    characters.push({
      ...(entry as unknown as StarterPackCharacterEntry),
      id: entry.id.trim(),
      name: entry.name.trim(),
      kind: isNonEmptyString(entry.kind) ? entry.kind.trim() : 'humanoid',
      assetPath: entry.assetPath.trim(),
    });
  }

  const worlds: StarterPackWorldEntry[] = [];
  for (const entry of raw.worlds) {
    if (!isPlainRecord(entry)) return null;
    if (!isNonEmptyString(entry.id) || !isNonEmptyString(entry.name)) {
      return null;
    }
    worlds.push({
      ...(entry as unknown as StarterPackWorldEntry),
      id: entry.id.trim(),
      name: entry.name.trim(),
    });
  }

  const audio: StarterPackAudioEntry[] = [];
  if (Array.isArray(raw.audio)) {
    for (const entry of raw.audio) {
      if (!isPlainRecord(entry)) return null;
      if (!isNonEmptyString(entry.id) || !isNonEmptyString(entry.name) || !isNonEmptyString(entry.assetPath)) {
        return null;
      }
      audio.push({
        ...(entry as unknown as StarterPackAudioEntry),
        id: entry.id.trim(),
        name: entry.name.trim(),
        category: isNonEmptyString(entry.category) ? entry.category.trim() : 'foley',
        assetPath: entry.assetPath.trim(),
      });
    }
  }

  return {
    schemaVersion: STARTER_PACK_SCHEMA_VERSION,
    packId: isNonEmptyString(raw.packId) ? raw.packId.trim() : 'kagit-starter-pack-v1',
    version: isNonEmptyString(raw.version) ? raw.version.trim() : '1.0.0',
    generatedAt: isNonEmptyString(raw.generatedAt) ? raw.generatedAt.trim() : undefined,
    characters,
    worlds,
    audio,
  };
}

function cloneManifest(manifest: StarterPackManifest): StarterPackManifest {
  return {
    ...manifest,
    characters: manifest.characters.map((c) => ({
      ...c,
      tags: c.tags ? [...c.tags] : undefined,
    })),
    worlds: manifest.worlds.map((w) => ({
      ...w,
      tags: w.tags ? [...w.tags] : undefined,
    })),
    audio: manifest.audio.map((a) => ({ ...a })),
  };
}

/**
 * Fetches and validates `${baseUrl}/starter-pack/v1/manifest.json`.
 * Caches results in a bounded module cache and gracefully falls back to the
 * embedded offline manifest if offline, HTTP non-200, or invalid schema.
 * Never poisons `manifestCache` when aborted via `AbortSignal` / `AbortError`.
 */
export async function loadStarterPackManifest(
  opts?: LoadStarterPackManifestOptions
): Promise<LoadStarterPackManifestResult> {
  const cacheKey = normalizeBaseUrl(opts?.baseUrl) || '__default__';

  if (!opts?.forceRefresh) {
    const cached = manifestCache.get(cacheKey);
    if (cached) {
      return {
        manifest: cloneManifest(cached.manifest),
        source: cached.source,
      };
    }
  }

  let wasAborted = Boolean(opts?.signal?.aborted);
  const fetchImpl = getDefaultFetch(opts?.fetchFn);

  if (fetchImpl && !wasAborted) {
    const url = resolveStarterPackUrl('manifest.json', opts?.baseUrl);
    try {
      const response = await fetchImpl(url, {
        method: 'GET',
        signal: opts?.signal,
        headers: { Accept: 'application/json' },
      });

      if (response.ok) {
        const json: unknown = await response.json();
        const validated = validateManifest(json);
        if (validated) {
          const result: LoadStarterPackManifestResult = {
            manifest: validated,
            source: 'remote-starter-pack',
          };
          setBoundedManifestCache(cacheKey, result);
          return {
            manifest: cloneManifest(validated),
            source: 'remote-starter-pack',
          };
        }
      }
    } catch (err) {
      if (isAbortError(err) || opts?.signal?.aborted) {
        wasAborted = true;
      }
      // Offline, aborted, network error, or malformed JSON -> fall back cleanly
    }
  }

  const fallbackResult: LoadStarterPackManifestResult = {
    manifest: cloneManifest(EMBEDDED_FALLBACK_MANIFEST),
    source: 'embedded-fallback',
  };

  if (!wasAborted && !opts?.signal?.aborted) {
    setBoundedManifestCache(cacheKey, fallbackResult);
  }

  return {
    manifest: cloneManifest(fallbackResult.manifest),
    source: fallbackResult.source,
  };
}

async function readResponseBytesWithLimit(
  response: Response,
  cleanPath: string,
  maxBytes: number,
  signal?: AbortSignal
): Promise<Uint8Array> {
  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let totalBytes = 0;

    try {
      while (true) {
        if (signal?.aborted) {
          await reader.cancel().catch(() => {});
          const abortErr = new Error('The operation was aborted.');
          abortErr.name = 'AbortError';
          throw abortErr;
        }

        const { done, value } = await reader.read();
        if (done) {
          break;
        }

        if (value && value.byteLength > 0) {
          totalBytes += value.byteLength;
          if (totalBytes > maxBytes) {
            await reader.cancel().catch(() => {});
            throw new Error(
              `Starter pack asset "${cleanPath}" exceeds maxBytes (${totalBytes} > ${maxBytes}).`
            );
          }
          chunks.push(value);
        }
      }
    } finally {
      reader.releaseLock?.();
    }

    const result = new Uint8Array(totalBytes);
    let offset = 0;
    for (const chunk of chunks) {
      result.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return result;
  }

  const buffer = await response.arrayBuffer();
  const bytes = new Uint8Array(buffer);

  if (bytes.byteLength > maxBytes) {
    throw new Error(
      `Starter pack asset "${cleanPath}" exceeds maxBytes (${bytes.byteLength} > ${maxBytes}).`
    );
  }

  return bytes;
}

/**
 * Loads a binary asset from `/starter-pack/v1/<relativePath>` with path-traversal
 * protection, streamed byte-size bounds, and a bounded LRU cache (max 32 entries).
 */
export async function loadStarterPackAsset(
  relativePath: string,
  opts?: LoadStarterPackAssetOptions
): Promise<LoadStarterPackAssetResult> {
  const cleanPath = sanitizeRelativeAssetPath(relativePath);
  const url = resolveStarterPackUrl(cleanPath, opts?.baseUrl);
  const maxBytes =
    typeof opts?.maxBytes === 'number' && Number.isFinite(opts.maxBytes) && opts.maxBytes > 0
      ? opts.maxBytes
      : DEFAULT_MAX_ASSET_BYTES;

  const cached = touchAssetCache(url);
  if (cached) {
    if (cached.byteLength > maxBytes) {
      throw new Error(
        `Cached starter pack asset "${cleanPath}" (${cached.byteLength} bytes) exceeds maxBytes (${maxBytes}).`
      );
    }
    return {
      bytes: cached,
      url,
      fromCache: true,
    };
  }

  const fetchImpl = getDefaultFetch(opts?.fetchFn);
  if (!fetchImpl) {
    throw new Error(`Fetch API is unavailable to load starter pack asset "${cleanPath}".`);
  }

  const response = await fetchImpl(url, {
    method: 'GET',
    signal: opts?.signal,
  });

  if (!response.ok) {
    throw new Error(
      `Failed to load starter pack asset "${cleanPath}" (HTTP ${response.status}).`
    );
  }

  const contentLengthHeader = response.headers?.get?.('content-length');
  if (contentLengthHeader) {
    const declaredBytes = Number(contentLengthHeader);
    if (Number.isFinite(declaredBytes) && declaredBytes > maxBytes) {
      throw new Error(
        `Starter pack asset "${cleanPath}" exceeds maxBytes (${declaredBytes} > ${maxBytes}).`
      );
    }
  }

  const bytes = await readResponseBytesWithLimit(
    response,
    cleanPath,
    maxBytes,
    opts?.signal
  );

  setBoundedAssetCache(url, bytes);

  return {
    bytes,
    url,
    fromCache: false,
  };
}

/**
 * Resets all cached starter-pack manifests and assets.
 */
export function clearStarterPackCache(): void {
  manifestCache.clear();
  assetCache.clear();
}

/**
 * Preloads the starter-pack manifest and essential starter-pack assets
 * without throwing on offline or missing-asset failures.
 */
export async function preloadStarterPackEssentials(
  opts?: LoadStarterPackManifestOptions & LoadStarterPackAssetOptions
): Promise<PreloadStarterPackEssentialsResult> {
  const { manifest, source } = await loadStarterPackManifest({
    baseUrl: opts?.baseUrl,
    fetchFn: opts?.fetchFn,
    forceRefresh: opts?.forceRefresh,
    signal: opts?.signal,
  });

  const essentialPaths = new Set<string>();

  for (const character of manifest.characters) {
    if (character.essential) {
      essentialPaths.add(character.assetPath);
      if (character.thumbnailPath) {
        essentialPaths.add(character.thumbnailPath);
      }
    }
  }

  for (const world of manifest.worlds) {
    if (world.essential) {
      if (world.backdropPath) essentialPaths.add(world.backdropPath);
      if (world.thumbnailPath) essentialPaths.add(world.thumbnailPath);
    }
  }

  for (const audio of manifest.audio) {
    if (audio.essential) {
      essentialPaths.add(audio.assetPath);
    }
  }

  const paths = Array.from(essentialPaths);
  const preloadedAssets: string[] = [];
  const failedAssets: string[] = [];

  if (paths.length > 0) {
    const settled = await Promise.allSettled(
      paths.map((assetPath) =>
        loadStarterPackAsset(assetPath, {
          baseUrl: opts?.baseUrl,
          fetchFn: opts?.fetchFn,
          maxBytes: opts?.maxBytes,
          signal: opts?.signal,
        })
      )
    );

    settled.forEach((result, index) => {
      const assetPath = paths[index];
      if (result.status === 'fulfilled') {
        preloadedAssets.push(assetPath);
      } else {
        failedAssets.push(assetPath);
      }
    });
  }

  return {
    manifest,
    source,
    preloadedAssets,
    failedAssets,
  };
}

/**
 * Bounded LRU ArrayBuffer cache for remote (`http://`, `https://`, `/api/`) GLB assets.
 *
 * Keeps `ThreeCharacter3DRuntime`, `Character3DStudio`, `CharacterMasterModal`, and
 * `FilmDirectorStudio` from re-downloading the same `.glb` binary across studio switches
 * and repeated audit/playback mounts, while bounding total memory footprint.
 */

export const DEFAULT_GLB_CACHE_MAX_ENTRIES = 12;
export const DEFAULT_GLB_CACHE_MAX_BYTES = 64 * 1024 * 1024; // 64 MiB

export function isCacheableGlbUrl(url: string): boolean {
  if (typeof url !== 'string') return false;
  const trimmed = url.trim();
  return (
    trimmed.startsWith('http://') ||
    trimmed.startsWith('https://') ||
    trimmed.startsWith('/api/')
  );
}

interface CacheEntry {
  buffer: ArrayBuffer;
  byteLength: number;
}

export class GlbAssetCache {
  private readonly maxEntries: number;
  private readonly maxBytes: number;
  private readonly entries = new Map<string, CacheEntry>();
  private readonly inflight = new Map<string, Promise<ArrayBuffer>>();
  private totalBytes = 0;

  constructor(
    maxEntries: number = DEFAULT_GLB_CACHE_MAX_ENTRIES,
    maxBytes: number = DEFAULT_GLB_CACHE_MAX_BYTES
  ) {
    this.maxEntries = Math.max(1, maxEntries);
    this.maxBytes = Math.max(1024, maxBytes);
  }

  get(url: string): ArrayBuffer | null {
    const key = url.trim();
    const entry = this.entries.get(key);
    if (!entry) return null;
    // Refresh LRU order (Map iteration order is insertion order)
    this.entries.delete(key);
    this.entries.set(key, entry);
    return entry.buffer;
  }

  has(url: string): boolean {
    return this.entries.has(url.trim());
  }

  set(url: string, buffer: ArrayBuffer): void {
    const key = url.trim();
    if (!key || !(buffer instanceof ArrayBuffer)) return;
    const byteLength = buffer.byteLength;
    if (byteLength > this.maxBytes) {
      // Single asset exceeds entire cache budget; do not cache it
      return;
    }

    const existing = this.entries.get(key);
    if (existing) {
      this.totalBytes -= existing.byteLength;
      this.entries.delete(key);
    }

    while (
      this.entries.size >= this.maxEntries ||
      this.totalBytes + byteLength > this.maxBytes
    ) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.entries.get(oldestKey);
      if (oldest) {
        this.totalBytes -= oldest.byteLength;
      }
      this.entries.delete(oldestKey);
    }

    this.entries.set(key, { buffer, byteLength });
    this.totalBytes += byteLength;
  }

  delete(url: string): boolean {
    const key = url.trim();
    const existing = this.entries.get(key);
    if (!existing) return false;
    this.totalBytes -= existing.byteLength;
    return this.entries.delete(key);
  }

  clear(): void {
    this.entries.clear();
    this.inflight.clear();
    this.totalBytes = 0;
  }

  getStats(): { entryCount: number; totalBytes: number; maxEntries: number; maxBytes: number } {
    return {
      entryCount: this.entries.size,
      totalBytes: this.totalBytes,
      maxEntries: this.maxEntries,
      maxBytes: this.maxBytes,
    };
  }

  async fetchArrayBuffer(
    url: string,
    options: { signal?: AbortSignal; bypassCache?: boolean } = {}
  ): Promise<ArrayBuffer> {
    const key = url.trim();
    if (!options.bypassCache) {
      const cached = this.get(key);
      if (cached) return cached;
    }

    const existingInflight = this.inflight.get(key);
    if (existingInflight && !options.signal) {
      return await existingInflight;
    }

    const promise = (async () => {
      const res = await fetch(key, options.signal ? { signal: options.signal } : undefined);
      if (!res.ok) {
        throw new Error(`Failed to fetch GLB (${res.status} ${res.statusText}): ${key}`);
      }
      const buffer = await res.arrayBuffer();
      if (isCacheableGlbUrl(key)) {
        this.set(key, buffer);
      }
      return buffer;
    })();

    if (!options.signal) {
      this.inflight.set(key, promise);
    }
    try {
      return await promise;
    } finally {
      if (!options.signal) {
        this.inflight.delete(key);
      }
    }
  }
}

export const sharedGlbAssetCache = new GlbAssetCache();

export async function fetchGlbArrayBuffer(
  url: string,
  options: { signal?: AbortSignal; bypassCache?: boolean } = {}
): Promise<ArrayBuffer> {
  return sharedGlbAssetCache.fetchArrayBuffer(url, options);
}

export function clearGlbAssetCache(): void {
  sharedGlbAssetCache.clear();
}

export function getGlbAssetCacheStats(): {
  entryCount: number;
  totalBytes: number;
  maxEntries: number;
  maxBytes: number;
} {
  return sharedGlbAssetCache.getStats();
}

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';

const fakeIdb = new Map<IDBValidKey, unknown>();
let failSetWithQuota = false;

vi.mock('idb-keyval', () => ({
  get: vi.fn(async (key: IDBValidKey) => fakeIdb.get(key)),
  set: vi.fn(async (key: IDBValidKey, value: unknown) => {
    if (failSetWithQuota) {
      const err = new Error('QuotaExceededError');
      err.name = 'QuotaExceededError';
      throw err;
    }
    fakeIdb.set(key, value);
  }),
  del: vi.fn(async (key: IDBValidKey) => {
    fakeIdb.delete(key);
  }),
  keys: vi.fn(async () => Array.from(fakeIdb.keys())),
  clear: vi.fn(async () => {
    fakeIdb.clear();
  }),
}));

import {
  DEAD_STORAGE_KEYS,
  LEGACY_ALT_LOCALE_KEY,
  LEGACY_ARCHIVE_FORMAT_ID,
  LEGACY_GOOGLE_ENABLED_KEY,
  LEGACY_LOCALE_KEY,
  LEGACY_PENDING_LOGOUT_KEY,
  LEGACY_SEAL_MIGRATED_KEY,
  LEGACY_SESSION_SEAL_KEY,
  LEGACY_SHARE_HASH_PREFIX,
  LEGACY_TAB_LOCK_PREFIX,
  LEGACY_TAB_SYNC_FALLBACK_KEY,
  LEGACY_UI_PREFS_KEY,
  LEGACY_V1_UI_PREFS_KEY,
  CANONICAL_GOOGLE_ENABLED_KEY,
  CANONICAL_PENDING_LOGOUT_KEY,
  CANONICAL_SEAL_MIGRATED_KEY,
  CANONICAL_SESSION_SEAL_KEY,
  CANONICAL_TAB_LOCK_PREFIX,
  CANONICAL_TAB_SYNC_FALLBACK_KEY,
  CANONICAL_UI_PREFS_KEY,
  migrateLegacyIdbKeysForScope,
  migrateLegacyWebStorageOnce,
  readLegacyLocaleFallback,
  resetLegacyMigrationFlagForTests,
  stripShareHashPrefix,
} from '../src/platform/legacyStorageMigration';
import {
  adaptLegacyStudioProjectToActor,
  createDefaultGateStates,
  createDefaultSceneDraft,
  partitionAndSanitizeActors,
  sanitizeRasterDataUrl,
} from '../src/platform/actorSchemaValidator';
import {
  getQuarantinedActors,
  getStorageHealth,
  loadAllActorsForScope,
  loadBlobForScope,
  loadGuestActorsOnly,
  loadGuestBlob,
  loadLocalTombstones,
  loadQuarantineRecords,
  recordLocalTombstone,
  resetDbStateForTests,
  saveAllActorsForScope,
  saveBlobForExactScope,
  setActiveStorageScope,
  sweepUnreferencedBlobs,
  withTransientBlobLease,
  drainRamMirrorToIdb,
} from '../src/platform/db';
import {
  DEFAULT_CLOUD_SAFE_MAX_BYTES,
  DEFAULT_MAX_INTAKE_IMAGE_BYTES,
  encodeCanvasToCloudSafeBlob,
  isMediaIntakeAbortError,
  MediaIntakeError,
  sniffAndValidateImageHeader,
} from '../src/platform/mediaIntakeGate';
import {
  CURRENT_ARCHIVE_FORMAT_ID,
  exportEmergencyStudioBackupZip,
  exportPortableBackupZip,
  finalizeZipBlobWithStreamingGuard,
  importPortableBackupZip,
  importPortableVaultActorsZip,
} from '../src/platform/portableVaultArchive';
import {
  ArchiveValidationError,
  MAX_ARCHIVE_ENTRIES,
  MAX_ARCHIVE_SINGLE_ENTRY_BYTES,
  MAX_ARCHIVE_TOTAL_UNCOMPRESSED,
  preflightVerifyZipCentralDir,
} from '../src/platform/archiveValidator';
import {
  buildZipBlob,
  crc32,
  deflateRawSync,
  extractZipEntries,
} from '../src/platform/zipBuilder';
import {
  decodeActorShowcaseToken,
  encodeActorShowcaseToken,
  isValidDotlessShareToken,
} from '../src/platform/shareCodec';
import {
  computeProjectsDigest,
  publishTabSyncMessage,
  resetTabSyncChannelForTests,
  subscribeTabSync,
  withCrossTabSyncLock,
} from '../src/platform/tabSyncChannel';
import { scopeEpochGuard } from '../src/platform/scopeEpochGuard';
import {
  OPFS_MEMORY_CEILING_BYTES,
  OpfsStreamingWriter,
} from '../src/platform/opfsWriterWorker';
import { useStudioStore, cancelPendingPersistenceTimers } from '../src/store/useStudioStore';
import { translate } from '../src/i18n/translations';
import { StaleScopeEpochError } from '../src/platform/scopeEpochGuard';
import * as idbKv from 'idb-keyval';
import {
  claimCleanGoogleOAuthAccount,
  classifyCloudHttpFailure,
  deleteCloudAccount,
  registerWithEmail,
  resetCloudSyncMemo,
} from '../src/platform/cloudSync';
import type { InktropeActor } from '../src/types/studio';

function createMemoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
}

function makeValidPngBytes(width: number, height: number, hasAlpha = true): Uint8Array {
  const bytes = new Uint8Array(8 + 25 + 12);
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  const dv = new DataView(bytes.buffer);
  dv.setUint32(8, 13, false);
  bytes.set([0x49, 0x48, 0x44, 0x52], 12); // IHDR
  dv.setUint32(16, width, false);
  dv.setUint32(20, height, false);
  bytes[24] = 8; // bit depth
  bytes[25] = hasAlpha ? 6 : 2;
  dv.setUint32(29, crc32(bytes.subarray(12, 29)), false);
  dv.setUint32(33, 0, false);
  bytes.set([0x49, 0x45, 0x4e, 0x44], 37); // IEND
  dv.setUint32(41, crc32(bytes.subarray(37, 41)), false);
  return bytes;
}

function makeValidJpegBytes(width: number, height: number): Uint8Array {
  return new Uint8Array([
    0xff, 0xd8,
    0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
    0xff, 0xc0, 0x00, 0x0b, 0x08, (height >>> 8) & 0xff, height & 0xff, (width >>> 8) & 0xff, width & 0xff, 0x01, 0x01, 0x11, 0x00,
    0xff, 0xd9,
  ]);
}

function makeValidWebpBytes(width: number, height: number, hasAlpha = false): Uint8Array {
  // RIFF + size + WEBP + VP8X chunk (10 bytes payload: flags, 3 reserved, w-1 24-bit LE, h-1 24-bit LE)
  const buf = new Uint8Array(12 + 8 + 10);
  const dv = new DataView(buf.buffer);
  buf.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
  dv.setUint32(4, buf.byteLength - 8, true);
  buf.set([0x57, 0x45, 0x42, 0x50], 8); // WEBP
  buf.set([0x56, 0x50, 0x38, 0x58], 12); // VP8X
  dv.setUint32(16, 10, true);
  buf[20] = hasAlpha ? 0x10 : 0x00;
  const w1 = width - 1;
  const h1 = height - 1;
  buf[24] = w1 & 0xff;
  buf[25] = (w1 >>> 8) & 0xff;
  buf[26] = (w1 >>> 16) & 0xff;
  buf[27] = h1 & 0xff;
  buf[28] = (h1 >>> 8) & 0xff;
  buf[29] = (h1 >>> 16) & 0xff;
  return buf;
}

interface CraftedZipEntry {
  name: string;
  method?: number;
  compData?: Uint8Array;
  declaredCompSize?: number;
  declaredUncompSize?: number;
  localOffsetOverride?: number;
  expectedCrc?: number;
}

function craftRawZip(entries: CraftedZipEntry[]): Uint8Array {
  const enc = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const cdParts: Uint8Array[] = [];
  const localOffsets: number[] = [];
  let cursor = 0;

  for (const e of entries) {
    const nameBytes = enc.encode(e.name);
    const data = e.compData ?? new Uint8Array(0);
    const method = e.method ?? 0;
    const compSize = e.declaredCompSize ?? data.byteLength;
    const uncompSize = e.declaredUncompSize ?? data.byteLength;
    const crcVal = e.expectedCrc ?? crc32(data);

    localOffsets.push(cursor);
    const lh = new Uint8Array(30 + nameBytes.length);
    const ldv = new DataView(lh.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(6, 0x0800, true);
    ldv.setUint16(8, method, true);
    ldv.setUint32(14, crcVal, true);
    ldv.setUint32(18, compSize, true);
    ldv.setUint32(22, uncompSize, true);
    ldv.setUint16(26, nameBytes.length, true);
    lh.set(nameBytes, 30);

    localParts.push(lh, data);
    cursor += lh.byteLength + data.byteLength;
  }

  const cdStart = cursor;
  let cdSize = 0;
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    const nameBytes = enc.encode(e.name);
    const data = e.compData ?? new Uint8Array(0);
    const method = e.method ?? 0;
    const compSize = e.declaredCompSize ?? data.byteLength;
    const uncompSize = e.declaredUncompSize ?? data.byteLength;
    const crcVal = e.expectedCrc ?? crc32(data);
    const localOffset = e.localOffsetOverride ?? localOffsets[i];

    const ch = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(ch.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(8, 0x0800, true);
    cdv.setUint16(10, method, true);
    cdv.setUint32(16, crcVal, true);
    cdv.setUint32(20, compSize, true);
    cdv.setUint32(24, uncompSize, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint32(42, localOffset, true);
    ch.set(nameBytes, 46);
    cdParts.push(ch);
    cdSize += ch.byteLength;
  }

  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(8, entries.length, true);
  edv.setUint16(10, entries.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, cdStart, true);

  const totalLen = cdStart + cdSize + eocd.byteLength;
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const p of localParts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  for (const p of cdParts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  out.set(eocd, pos);
  return out;
}

function makeActor(id: string, name: string, sourceBlobKey: string | null = null): InktropeActor {
  const now = '2026-12-26T12:00:00.000Z';
  return {
    id,
    schemaVersion: 2,
    name,
    sourceKind: 'digital-file',
    sourceBlobKey,
    width: 640,
    height: 800,
    gateStates: createDefaultGateStates(),
    gate0: null,
    gate1: null,
    gate2: null,
    sceneDraft: createDefaultSceneDraft(),
    createdAt: now,
    updatedAt: now,
  };
}

let mockLocalStorage: Storage;
let mockSessionStorage: Storage;

beforeEach(() => {
  fakeIdb.clear();
  failSetWithQuota = false;
  mockLocalStorage = createMemoryStorage();
  mockSessionStorage = createMemoryStorage();
  vi.stubGlobal('localStorage', mockLocalStorage);
  vi.stubGlobal('sessionStorage', mockSessionStorage);
  resetLegacyMigrationFlagForTests();
  resetDbStateForTests();
  resetTabSyncChannelForTests();
  scopeEpochGuard.resetForTests('guest');
  vi.clearAllMocks();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('legacyStorageMigration', () => {
  it('migrates kagit:* session/tab/locale + inktrope:locale to inktrope:* and deletes dead keys', () => {
    mockLocalStorage.setItem(LEGACY_SESSION_SEAL_KEY, 'usr_42');
    mockLocalStorage.setItem(LEGACY_SEAL_MIGRATED_KEY, '1');
    mockLocalStorage.setItem(LEGACY_PENDING_LOGOUT_KEY, '1');
    mockLocalStorage.setItem(LEGACY_GOOGLE_ENABLED_KEY, '1');
    mockLocalStorage.setItem(LEGACY_TAB_SYNC_FALLBACK_KEY, '{"t":1}');
    mockLocalStorage.setItem(`${LEGACY_TAB_LOCK_PREFIX}cloud-push:usr_42`, '{"holder":"a"}');
    mockLocalStorage.setItem(LEGACY_UI_PREFS_KEY, JSON.stringify({ theme: 'night', locale: 'en' }));
    mockLocalStorage.setItem(LEGACY_ALT_LOCALE_KEY, 'en');
    for (const dead of DEAD_STORAGE_KEYS) {
      mockLocalStorage.setItem(dead, 'stale');
      mockSessionStorage.setItem(dead, 'stale');
    }

    const res = migrateLegacyWebStorageOnce({ force: true });

    expect(mockLocalStorage.getItem(CANONICAL_SESSION_SEAL_KEY)).toBe('usr_42');
    expect(mockLocalStorage.getItem(CANONICAL_SEAL_MIGRATED_KEY)).toBe('1');
    expect(mockLocalStorage.getItem(CANONICAL_PENDING_LOGOUT_KEY)).toBe('1');
    expect(mockLocalStorage.getItem(CANONICAL_GOOGLE_ENABLED_KEY)).toBe('1');
    expect(mockLocalStorage.getItem(CANONICAL_TAB_SYNC_FALLBACK_KEY)).toBe('{"t":1}');
    expect(mockLocalStorage.getItem(`${CANONICAL_TAB_LOCK_PREFIX}cloud-push:usr_42`)).toBe(
      '{"holder":"a"}'
    );
    expect(JSON.parse(mockLocalStorage.getItem(CANONICAL_UI_PREFS_KEY)!)).toEqual({
      theme: 'cinema',
      locale: 'en',
    });

    expect(mockLocalStorage.getItem(LEGACY_SESSION_SEAL_KEY)).toBeNull();
    expect(mockLocalStorage.getItem(LEGACY_UI_PREFS_KEY)).toBeNull();
    expect(mockLocalStorage.getItem(LEGACY_ALT_LOCALE_KEY)).toBeNull();
    expect(mockLocalStorage.getItem(`${LEGACY_TAB_LOCK_PREFIX}cloud-push:usr_42`)).toBeNull();

    for (const dead of DEAD_STORAGE_KEYS) {
      expect(mockLocalStorage.getItem(dead)).toBeNull();
      expect(mockSessionStorage.getItem(dead)).toBeNull();
    }
    expect(res.migratedLocale).toBe('en');
    expect(res.removedDeadKeys.length).toBeGreaterThanOrEqual(DEAD_STORAGE_KEYS.length);
  });

  it('provides readLegacyLocaleFallback, LEGACY_ARCHIVE_FORMAT_ID, and stripShareHashPrefix', () => {
    expect(LEGACY_ARCHIVE_FORMAT_ID).toBe('kagit-backup-v2');
    expect(LEGACY_SHARE_HASH_PREFIX).toBe('kagit');

    mockLocalStorage.setItem(LEGACY_LOCALE_KEY, 'en');
    expect(readLegacyLocaleFallback()).toBe('en');

    expect(stripShareHashPrefix('#kagit=abc_123')).toEqual({
      prefix: 'kagit',
      token: 'abc_123',
    });
    expect(stripShareHashPrefix('#inktrope=xyz_789')).toEqual({
      prefix: 'inktrope',
      token: 'xyz_789',
    });
  });

  it('migrates legacy IndexedDB guest & user-scoped keys cleanly', async () => {
    fakeIdb.set('kagit:projects:v1', [{ id: 'prj_1', name: 'Eski', frames: [] }]);
    fakeIdb.set('kagit:blob:b1', new Blob([makeValidPngBytes(16, 16)], { type: 'image/png' }));
    fakeIdb.set('kagit:tombstones:v1', [{ id: 'prj_del', deletedAt: '2026-01-01T00:00:00Z' }]);

    await migrateLegacyIdbKeysForScope('guest', {
      get: async (k) => fakeIdb.get(k) as never,
      set: async (k, v) => {
        fakeIdb.set(k, v);
      },
      del: async (k) => {
        fakeIdb.delete(k);
      },
      keys: async () => Array.from(fakeIdb.keys()),
    });

    expect(fakeIdb.has('kagit:projects:v1')).toBe(false);
    expect(fakeIdb.has('inktrope:actors:v1')).toBe(true);
    expect(fakeIdb.has('kagit:blob:b1')).toBe(false);
    expect(fakeIdb.has('inktrope:blob:b1')).toBe(true);
    expect(fakeIdb.has('kagit:tombstones:v1')).toBe(false);
    expect(fakeIdb.has('inktrope:tombstones:v1')).toBe(true);
  });

  it('migrates isolated inktrope:locale fallback and enforces { force: false } idempotency', () => {
    mockLocalStorage.setItem(LEGACY_ALT_LOCALE_KEY, 'en');
    expect(mockLocalStorage.getItem(LEGACY_UI_PREFS_KEY)).toBeNull();
    expect(mockLocalStorage.getItem(LEGACY_LOCALE_KEY)).toBeNull();
    expect(readLegacyLocaleFallback()).toBe('en');

    const first = migrateLegacyWebStorageOnce({ force: true });
    expect(first.migratedLocale).toBe('en');
    expect(JSON.parse(mockLocalStorage.getItem(CANONICAL_UI_PREFS_KEY)!)).toEqual({
      theme: 'cinema',
      locale: 'en',
    });
    expect(mockLocalStorage.getItem(LEGACY_ALT_LOCALE_KEY)).toBeNull();

    // Second call with { force: false } must NOT overwrite canonical inktrope:ui-prefs:v2
    mockLocalStorage.setItem(CANONICAL_UI_PREFS_KEY, JSON.stringify({ theme: 'paper', locale: 'tr' }));
    mockLocalStorage.setItem(LEGACY_ALT_LOCALE_KEY, 'en');
    const second = migrateLegacyWebStorageOnce({ force: false });
    expect(second.migratedKeys).toEqual([]);
    expect(second.migratedLocale).toBeNull();
    expect(JSON.parse(mockLocalStorage.getItem(CANONICAL_UI_PREFS_KEY)!)).toEqual({
      theme: 'paper',
      locale: 'tr',
    });
  });

  it('performs one-time v1 -> v2 migration preserving locale only, resetting theme to cinema, and deleting v1 key', () => {
    expect(LEGACY_V1_UI_PREFS_KEY).toBe('inktrope:ui-prefs:v1');
    expect(CANONICAL_UI_PREFS_KEY).toBe('inktrope:ui-prefs:v2');

    mockLocalStorage.setItem(
      LEGACY_V1_UI_PREFS_KEY,
      JSON.stringify({ theme: 'paper', locale: 'en' })
    );
    expect(readLegacyLocaleFallback()).toBe('en');

    const migrated = migrateLegacyWebStorageOnce({ force: true });
    expect(migrated.migratedLocale).toBe('en');
    expect(JSON.parse(mockLocalStorage.getItem(CANONICAL_UI_PREFS_KEY)!)).toEqual({
      theme: 'cinema',
      locale: 'en',
    });
    expect(mockLocalStorage.getItem(LEGACY_V1_UI_PREFS_KEY)).toBeNull();

    // Subsequent user preference ('paper') stored in v2 must remain untouched on re-run
    mockLocalStorage.setItem(
      CANONICAL_UI_PREFS_KEY,
      JSON.stringify({ theme: 'paper', locale: 'tr' })
    );
    mockLocalStorage.setItem(
      LEGACY_V1_UI_PREFS_KEY,
      JSON.stringify({ theme: 'paper', locale: 'en' })
    );
    migrateLegacyWebStorageOnce({ force: true });
    expect(JSON.parse(mockLocalStorage.getItem(CANONICAL_UI_PREFS_KEY)!)).toEqual({
      theme: 'paper',
      locale: 'tr',
    });
    expect(mockLocalStorage.getItem(LEGACY_V1_UI_PREFS_KEY)).toBeNull();
  });

  it('migrates user-scoped kagit:u:<uid>:* IDB keys preserving quarantined items, dirty flags, and corrupt roots without silent deletion', async () => {
    const uid = 'usr_77';
    const blobBytes = makeValidPngBytes(12, 12, true);
    fakeIdb.set(`kagit:u:${uid}:projects:v1`, [
      { id: 'prj_u77', name: 'Valid Legacy', frames: [{ thumbKey: 'blob_u77_ok', layers: [] }] },
      { id: 'prj_bad', broken: true, sourceBlobKey: 'blob_u77_quarantine' },
    ]);
    fakeIdb.set(`kagit:u:${uid}:quarantine:v1`, [
      { id: 'q_prev', rawId: 'q_prev', name: 'Old Q', reason: 'old', quarantinedAt: '2026-01-01T00:00:00Z', rawBytesLength: 2, rawJsonPreview: '{}', extractedBlobKeys: ['blob_q_prev'] },
    ]);
    fakeIdb.set(`kagit:v1:${uid}:dirty-projects`, ['prj_u77']);
    fakeIdb.set(`kagit:u:${uid}:tombstones:v1`, [{ id: 'prj_gone', deletedAt: '2026-01-02T00:00:00Z' }]);
    fakeIdb.set(`kagit:u:${uid}:blob:blob_u77_ok`, new Blob([blobBytes], { type: 'image/png' }));
    fakeIdb.set(`kagit:u:${uid}:blob:blob_u77_quarantine`, new Blob([blobBytes], { type: 'image/png' }));

    const kv = {
      get: async (k: string) => fakeIdb.get(k) as never,
      set: async (k: string, v: unknown) => {
        fakeIdb.set(k, v);
      },
      del: async (k: string) => {
        fakeIdb.delete(k);
      },
      keys: async () => Array.from(fakeIdb.keys()),
    };

    const res = await migrateLegacyIdbKeysForScope(uid, kv, (raw) => {
      const part = partitionAndSanitizeActors(raw);
      return { items: part.valid, quarantined: part.quarantined };
    });

    expect(res.migratedOk).toBe(true);
    expect(fakeIdb.has(`kagit:u:${uid}:projects:v1`)).toBe(false);
    expect(fakeIdb.has(`kagit:u:${uid}:quarantine:v1`)).toBe(false);
    expect(fakeIdb.has(`kagit:v1:${uid}:dirty-projects`)).toBe(false);
    expect(fakeIdb.has(`kagit:u:${uid}:tombstones:v1`)).toBe(false);

    const migratedActors = fakeIdb.get(`inktrope:u:${uid}:actors:v1`) as InktropeActor[];
    expect(migratedActors).toHaveLength(1);
    expect(migratedActors[0].name).toBe('Valid Legacy');

    const migratedQ = fakeIdb.get(`inktrope:u:${uid}:quarantine:v1`) as Array<{ id: string; extractedBlobKeys: string[] }>;
    expect(migratedQ.map((q) => q.id).sort()).toEqual(['prj_bad', 'q_prev']);
    expect(migratedQ.find((q) => q.id === 'prj_bad')?.extractedBlobKeys).toContain('blob_u77_quarantine');
    expect(fakeIdb.get(`inktrope:v1:${uid}:dirty-actors`)).toEqual(['prj_u77']);
    expect(fakeIdb.has(`inktrope:u:${uid}:blob:blob_u77_quarantine`)).toBe(true);

    // Non-array corrupt root value must be quarantined instead of silently deleted (without adaptItems too)
    fakeIdb.set('kagit:u:usr_88:projects:v1', { corruptRoot: true, blobKey: 'blob_root_keep' });
    const rootRes = await migrateLegacyIdbKeysForScope('usr_88', kv);
    expect(rootRes.migratedOk).toBe(true);
    expect(fakeIdb.has('kagit:u:usr_88:projects:v1')).toBe(false);
    const rootQ = fakeIdb.get('inktrope:u:usr_88:quarantine:v1') as Array<{ reason: string; extractedBlobKeys: string[] }>;
    expect(rootQ).toHaveLength(1);
    expect(rootQ[0].reason).toBe('corrupt_legacy_items_root');
    expect(rootQ[0].extractedBlobKeys).toContain('blob_root_keep');

    // If quarantine write fails, legacy.itemsKey MUST NOT be deleted
    fakeIdb.set('kagit:u:usr_fail:projects:v1', [{ id: 'bad_item', broken: true }]);
    const failKv = {
      ...kv,
      set: async (k: string, v: unknown) => {
        if (k === 'inktrope:u:usr_fail:quarantine:v1') {
          throw new Error('quarantine write failed');
        }
        fakeIdb.set(k, v);
      },
    };
    const failRes = await migrateLegacyIdbKeysForScope('usr_fail', failKv, (raw) => {
      const part = partitionAndSanitizeActors(raw);
      return { items: part.valid, quarantined: part.quarantined };
    });
    expect(failRes.migratedOk).toBe(false);
    expect(fakeIdb.has('kagit:u:usr_fail:projects:v1')).toBe(true);
  });
});

describe('actorSchemaValidator', () => {
  it('adapts legacy StudioProject following exact source blob priority order', () => {
    const p1 = adaptLegacyStudioProjectToActor({
      id: 'prj_p1',
      name: 'Priority 1',
      masterRig: { views: { front: { blobKey: 'blob_front' } } },
      meshRigs: [{ sourceBlobKey: 'blob_mesh' }],
      rigs: [{ sourceBlobKey: 'blob_rig' }],
      frames: [{ thumbKey: 'blob_thumb', layers: [{ role: 'ink', blobKey: 'blob_layer' }] }],
    });
    expect(p1?.sourceBlobKey).toBe('blob_front');
    expect(p1?.legacyPreserved).toBe(true);
    expect(p1?.schemaVersion).toBe(2);

    const p2 = adaptLegacyStudioProjectToActor({
      id: 'prj_p2',
      name: 'Priority 2',
      meshRigs: [{ sourceBlobKey: 'blob_mesh' }],
      rigs: [{ sourceBlobKey: 'blob_rig' }],
      frames: [{ thumbKey: 'blob_thumb', layers: [{ role: 'ink', blobKey: 'blob_layer' }] }],
    });
    expect(p2?.sourceBlobKey).toBe('blob_mesh');

    const p3 = adaptLegacyStudioProjectToActor({
      id: 'prj_p3',
      name: 'Priority 3',
      rigs: [{ sourceBlobKey: 'blob_rig' }],
      frames: [{ thumbKey: 'blob_thumb', layers: [{ role: 'ink', blobKey: 'blob_layer' }] }],
    });
    expect(p3?.sourceBlobKey).toBe('blob_rig');

    const p4Layer = adaptLegacyStudioProjectToActor({
      id: 'prj_p4l',
      name: 'Priority 4 Layer',
      frames: [{ thumbKey: 'blob_thumb', layers: [{ role: 'ink', blobKey: 'blob_layer' }] }],
    });
    expect(p4Layer?.sourceBlobKey).toBe('blob_layer');

    const p4Thumb = adaptLegacyStudioProjectToActor({
      id: 'prj_p4t',
      name: 'Priority 4 Thumb',
      frames: [{ thumbKey: 'blob_thumb', layers: [{ role: 'ink', blobKey: null }] }],
    });
    expect(p4Thumb?.sourceBlobKey).toBe('blob_thumb');
  });

  it('quarantines irreparable records while preserving valid & adapted actors', () => {
    const res = partitionAndSanitizeActors([
      makeActor('act_ok', 'Hero', 'blob_hero'),
      { id: 'prj_leg', name: 'Old', frames: [{ thumbKey: 'blob_old', layers: [] }] },
      { bad: 'no id or schema' },
    ]);
    expect(res.valid).toHaveLength(2);
    expect(res.quarantined).toHaveLength(1);
  });

  it('rejects SVG/XSS data URLs and keeps valid raster data URLs', () => {
    expect(
      sanitizeRasterDataUrl('data:image/svg+xml;base64,PHN2Zy8+')
    ).toBeNull();
    expect(sanitizeRasterDataUrl('https://evil.example/tracker.png')).toBeNull();

    const pngBytes = makeValidPngBytes(4, 4, true);
    const pngB64 = Buffer.from(pngBytes).toString('base64');
    expect(sanitizeRasterDataUrl(`data:image/png;base64,${pngB64}`)).toBe(
      `data:image/png;base64,${pngB64}`
    );
  });
});

describe('db scoped storage, RAM mirror fallback, tombstones & GC', () => {
  it('isolates guest vs member vaults and drains RAM mirror after QuotaExceededError', async () => {
    const guestBlob = new Blob([makeValidPngBytes(8, 8)], { type: 'image/png' });
    const gKey = await saveBlobForExactScope('guest', guestBlob, 'blob_guest_1');
    await saveAllActorsForScope('guest', [makeActor('act_g1', 'Guest Hero', gKey)]);

    setActiveStorageScope('usr_1');
    expect(await loadAllActorsForScope('usr_1')).toEqual([]);
    expect(await loadBlobForScope('usr_1', 'blob_guest_1')).toBeNull();

    failSetWithQuota = true;
    await saveAllActorsForScope('usr_1', [makeActor('act_u1', 'User Hero', null)]);
    expect(getStorageHealth('usr_1').mode).toBe('memory-fallback');
    expect((await loadAllActorsForScope('usr_1'))[0]?.name).toBe('User Hero');

    failSetWithQuota = false;
    const drained = await drainRamMirrorToIdb('usr_1');
    expect(drained).toBe(true);
    expect(getStorageHealth('usr_1').mode).toBe('idb');
  });

  it('records tombstones, rolls back failed transient leases, and sweeps unreferenced blobs', async () => {
    await saveBlobForExactScope('guest', new Blob([makeValidPngBytes(4, 4)], { type: 'image/png' }), 'blob_keep');
    await saveBlobForExactScope('guest', new Blob([makeValidPngBytes(4, 4)], { type: 'image/png' }), 'blob_orphan');

    await expect(
      withTransientBlobLease(async (ctx) => {
        await ctx.saveLeasedBlob(
          new Blob([makeValidPngBytes(4, 4)], { type: 'image/png' }),
          'blob_temp_fail'
        );
        throw new Error('boom');
      })
    ).rejects.toThrow('boom');
    expect(await loadBlobForScope('guest', 'blob_temp_fail')).toBeNull();

    const removed = await sweepUnreferencedBlobs([makeActor('act_1', 'Keep', 'blob_keep')], {
      scope: 'guest',
    });
    expect(removed).toBe(1);
    expect(await loadBlobForScope('guest', 'blob_keep')).not.toBeNull();
    expect(await loadBlobForScope('guest', 'blob_orphan')).toBeNull();

    await recordLocalTombstone('guest', 'act_deleted');
    const tombs = await loadLocalTombstones('guest');
    expect(tombs.some((t) => t.id === 'act_deleted')).toBe(true);
  });

  it('persists quarantined records via loadAllActorsForScope, reloads them cleanly, and protects their extractedBlobKeys during GC', async () => {
    const png = new Blob([makeValidPngBytes(8, 8, true)], { type: 'image/png' });
    await saveBlobForExactScope('guest', png, 'blob_valid');
    await saveBlobForExactScope('guest', png, 'blob_quarantined');
    await saveBlobForExactScope('guest', png, 'blob_true_orphan');

    fakeIdb.set('inktrope:actors:v1', [
      makeActor('act_good', 'Good Actor', 'blob_valid'),
      { id: 'act_corrupt', name: 'Corrupt', schemaVersion: 99, sourceBlobKey: 'blob_quarantined' },
    ]);

    const loaded = await loadAllActorsForScope('guest');
    expect(loaded).toHaveLength(1);
    expect(loaded[0].id).toBe('act_good');

    const summaries = getQuarantinedActors('guest');
    expect(summaries).toHaveLength(1);
    expect(summaries[0].id).toBe('act_corrupt');

    // Simulate cold restart (empty RAM cache) before reading quarantine & running GC sweep
    resetDbStateForTests();
    const persisted = await loadQuarantineRecords('guest');
    expect(persisted).toHaveLength(1);
    expect(persisted[0].extractedBlobKeys).toContain('blob_quarantined');

    resetDbStateForTests();
    const swept = await sweepUnreferencedBlobs(loaded, { scope: 'guest' });
    expect(swept).toBe(1);
    expect(await loadBlobForScope('guest', 'blob_valid')).not.toBeNull();
    expect(await loadBlobForScope('guest', 'blob_quarantined')).not.toBeNull();
    expect(await loadBlobForScope('guest', 'blob_true_orphan')).toBeNull();
  });

  it('preserves quarantined records & blob keys across real legacy IDB migration in loadAllActorsForScope', async () => {
    const png = new Blob([makeValidPngBytes(8, 8, true)], { type: 'image/png' });
    fakeIdb.set('kagit:u:usr_mig:projects:v1', [
      { id: 'prj_ok', name: 'Ok Legacy', frames: [{ thumbKey: 'blob_leg_ok', layers: [] }] },
      { id: 'prj_bad', broken: true, sourceBlobKey: 'blob_leg_q' },
    ]);
    fakeIdb.set('kagit:u:usr_mig:blob:blob_leg_ok', png);
    fakeIdb.set('kagit:u:usr_mig:blob:blob_leg_q', png);
    fakeIdb.set('kagit:u:usr_mig:blob:blob_leg_orphan', png);

    const actors = await loadAllActorsForScope('usr_mig');
    expect(actors).toHaveLength(1);
    expect(actors[0].name).toBe('Ok Legacy');
    expect(fakeIdb.has('kagit:u:usr_mig:projects:v1')).toBe(false);
    expect(getQuarantinedActors('usr_mig').map((q) => q.id)).toEqual(['prj_bad']);

    const swept = await sweepUnreferencedBlobs(actors, { scope: 'usr_mig' });
    expect(swept).toBe(1);
    expect(await loadBlobForScope('usr_mig', 'blob_leg_q')).not.toBeNull();
    expect(await loadBlobForScope('usr_mig', 'blob_leg_orphan')).toBeNull();
  });
});

describe('mediaIntakeGate', () => {
  it('accepts valid PNG headers and rejects empty, SVG/XSS, HEIC, and pixel-bomb payloads', async () => {
    const validPng = new Blob([makeValidPngBytes(120, 160, true)], { type: 'image/png' });
    const header = await sniffAndValidateImageHeader(validPng);
    expect(header.mime).toBe('image/png');
    expect(header.width).toBe(120);
    expect(header.height).toBe(160);
    expect(header.hasAlpha).toBe(true);

    await expect(sniffAndValidateImageHeader(new Blob([]))).rejects.toBeInstanceOf(
      MediaIntakeError
    );

    const svgPayload = new Blob(['<svg xmlns="http://www.w3.org/2000/svg"></svg>'], {
      type: 'image/svg+xml',
    });
    await expect(sniffAndValidateImageHeader(svgPayload)).rejects.toMatchObject({
      code: 'UNSAFE_MARKUP',
    });

    const heic = new Uint8Array([
      0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63, 0, 0, 0, 0,
    ]);
    await expect(sniffAndValidateImageHeader(new Blob([heic]))).rejects.toMatchObject({
      code: 'UNSUPPORTED_BRAND',
    });

    const bomb = new Blob([makeValidPngBytes(9000, 9000, true)], { type: 'image/png' });
    await expect(sniffAndValidateImageHeader(bomb)).rejects.toMatchObject({
      code: 'DIMENSIONS_EXCEEDED',
    });
  });

  it('validates opaque JPEG/WebP headers and rejects files over 25 MB', async () => {
    const jpg = new Blob([makeValidJpegBytes(640, 480)], { type: 'image/jpeg' });
    const jpgHeader = await sniffAndValidateImageHeader(jpg);
    expect(jpgHeader.mime).toBe('image/jpeg');
    expect(jpgHeader.hasAlpha).toBe(false);
    expect(jpgHeader.width).toBe(640);
    expect(jpgHeader.height).toBe(480);

    const webp = new Blob([makeValidWebpBytes(512, 512, false)], { type: 'image/webp' });
    const webpHeader = await sniffAndValidateImageHeader(webp);
    expect(webpHeader.mime).toBe('image/webp');
    expect(webpHeader.hasAlpha).toBe(false);
    expect(webpHeader.width).toBe(512);
    expect(webpHeader.height).toBe(512);

    const oversized = { size: DEFAULT_MAX_INTAKE_IMAGE_BYTES + 1 } as Blob;
    await expect(sniffAndValidateImageHeader(oversized)).rejects.toMatchObject({
      code: 'FILE_TOO_LARGE',
    });
  });

  it('never emits image/jpeg for alpha artwork in encodeCanvasToCloudSafeBlob and enforces <= 3.8 MB ceiling', async () => {
    const requestedMimes: string[] = [];
    const pngHead = makeValidPngBytes(64, 64, true);
    const webpHead = makeValidWebpBytes(64, 64, true);

    const padBlob = (head: Uint8Array, totalSize: number, mime: string): Blob => {
      const out = new Uint8Array(totalSize);
      out.set(head, 0);
      return new Blob([out], { type: mime });
    };

    const makeMockCanvas = (w: number, h: number): HTMLCanvasElement =>
      ({
        width: w,
        height: h,
        getContext: () => ({
          clearRect: () => {},
          fillRect: () => {},
          drawImage: () => {},
          fillStyle: '',
        }),
        toBlob: (cb: (b: Blob | null) => void, mime = 'image/png', quality?: number) => {
          requestedMimes.push(mime);
          if (mime === 'image/webp') {
            // Simulate large WebP at full res (>3.8 MB), compact WebP after step-down (<=1024px)
            const size =
              w > 1024 || (quality ?? 1) > 0.85
                ? DEFAULT_CLOUD_SAFE_MAX_BYTES + 50_000
                : 120_000;
            cb(padBlob(webpHead, size, 'image/webp'));
            return;
          }
          if (mime === 'image/png') {
            // Oversized PNG at large dimension so encoder tries step-down WebP/PNG
            const size = w > 768 ? DEFAULT_CLOUD_SAFE_MAX_BYTES + 100_000 : 250_000;
            cb(padBlob(pngHead, size, 'image/png'));
            return;
          }
          cb(null);
        },
      }) as unknown as HTMLCanvasElement;

    const prevDoc = globalThis.document;
    vi.stubGlobal('document', {
      createElement: (tag: string) => (tag === 'canvas' ? makeMockCanvas(1024, 1024) : {}),
    });
    try {
      const encoded = await encodeCanvasToCloudSafeBlob(makeMockCanvas(1600, 1600), {
        hasAlpha: true,
        maxBytes: DEFAULT_CLOUD_SAFE_MAX_BYTES,
      });
      expect(requestedMimes).not.toContain('image/jpeg');
      expect(['image/webp', 'image/png']).toContain(encoded.mime);
      expect(encoded.hasAlpha).toBe(true);
      expect(encoded.byteLength).toBeLessThanOrEqual(DEFAULT_CLOUD_SAFE_MAX_BYTES);

      // Even if WebP falls back to PNG, image/jpeg must NEVER be requested
      requestedMimes.length = 0;
      const pngOnlyCanvas = {
        width: 512,
        height: 512,
        getContext: () => ({ clearRect: () => {}, fillRect: () => {}, drawImage: () => {} }),
        toBlob: (cb: (b: Blob | null) => void, mime = 'image/png') => {
          requestedMimes.push(mime);
          cb(padBlob(pngHead, 10_000, 'image/png'));
        },
      } as unknown as HTMLCanvasElement;
      const pngEncoded = await encodeCanvasToCloudSafeBlob(pngOnlyCanvas, { hasAlpha: true });
      expect(requestedMimes).not.toContain('image/jpeg');
      expect(pngEncoded.mime).toBe('image/png');
      expect(pngEncoded.hasAlpha).toBe(true);
    } finally {
      vi.stubGlobal('document', prevDoc);
    }
  });
});

describe('portableVaultArchive & OpfsStreamingWriter', () => {
  it('round-trips .inktrope.zip (inktrope-backup-v3) and streams with OpfsStreamingWriter', async () => {
    const pngBytes = makeValidPngBytes(32, 32, true);
    const key = await saveBlobForExactScope(
      'guest',
      new Blob([pngBytes], { type: 'image/png' }),
      'blob_actor_1'
    );
    const actor = makeActor('act_exp', 'Kaptan Çizgi', key);

    const exported = await exportPortableBackupZip(actor, undefined, {
      skipDownload: true,
      streamingThresholdBytes: 16,
    });
    expect(exported.filename.endsWith('.inktrope.zip')).toBe(true);
    expect(exported.usedStreamingWriter).toBe(true);

    const zipBytes = new Uint8Array(await exported.blob.arrayBuffer());
    const entries = extractZipEntries(zipBytes);
    const manifest = JSON.parse(new TextDecoder().decode(entries.get('manifest.json')!));
    expect(manifest.format).toBe(CURRENT_ARCHIVE_FORMAT_ID);

    const restored = await importPortableBackupZip(exported.blob, 'tr');
    expect(restored.name).toBe('Kaptan Çizgi');
    expect(restored.schemaVersion).toBe(2);
    expect(restored.sourceBlobKey).toBeTruthy();
    expect(await loadBlobForScope('guest', restored.sourceBlobKey!)).not.toBeNull();

    const emergency = await exportEmergencyStudioBackupZip({
      actors: [actor],
      scope: 'guest',
      skipDownload: true,
    });
    const emergencyRestored = await importPortableVaultActorsZip(emergency.blob, 'tr');
    expect(emergencyRestored).toHaveLength(1);
    expect(emergencyRestored[0].name).toBe('Kaptan Çizgi');
  });

  it('reads legacy kagit-backup-v2 archives and rejects path traversal zips', async () => {
    const pngBytes = makeValidPngBytes(16, 16, true);
    const legacyManifest = JSON.stringify({
      format: LEGACY_ARCHIVE_FORMAT_ID,
      project: {
        id: 'prj_legacy',
        name: 'Legacy Archive Hero',
        frames: [{ thumbKey: 'blob_leg', layers: [] }],
      },
      mimeMap: { blob_leg: 'image/png' },
    });
    const legacyZip = buildZipBlob([
      { name: 'manifest.json', data: new TextEncoder().encode(legacyManifest) },
      { name: 'blobs/blob_leg', data: pngBytes },
    ]);

    const imported = await importPortableBackupZip(legacyZip, 'en');
    expect(imported.name).toBe('Legacy Archive Hero');
    expect(imported.legacyPreserved).toBe(true);
    expect(imported.sourceBlobKey).toBeTruthy();

    const badZip = buildZipBlob([
      { name: '../evil.txt', data: new TextEncoder().encode('nope') },
    ]);
    await expect(importPortableBackupZip(badZip, 'en')).rejects.toThrow();

    // Missing and empty manifest.format must be rejected
    const missingFmtZip = buildZipBlob([
      {
        name: 'manifest.json',
        data: new TextEncoder().encode(
          JSON.stringify({ actor: makeActor('act_nofmt', 'No Format', null) })
        ),
      },
    ]);
    await expect(importPortableBackupZip(missingFmtZip, 'en')).rejects.toThrow();

    const emptyFmtZip = buildZipBlob([
      {
        name: 'manifest.json',
        data: new TextEncoder().encode(
          JSON.stringify({ format: '', actor: makeActor('act_emptyfmt', 'Empty Format', null) })
        ),
      },
    ]);
    await expect(importPortableBackupZip(emptyFmtZip, 'en')).rejects.toThrow();
  });

  it('blocks zip bombs (ratio >100:1, single >32MB, total >250MB, overlapping offsets, ZIP64, >2500 entries)', () => {
    // 1. Compression ratio > 100:1 (128 KiB zeros deflated with real RFC 1951 encoder)
    const zeros = new Uint8Array(128 * 1024);
    const deflated = deflateRawSync(zeros);
    expect(zeros.byteLength / deflated.byteLength).toBeGreaterThan(100);
    const ratioBomb = craftRawZip([
      {
        name: 'bomb.bin',
        method: 8,
        compData: deflated,
        declaredCompSize: deflated.byteLength,
        declaredUncompSize: zeros.byteLength,
        expectedCrc: crc32(zeros),
      },
    ]);
    expect(() => preflightVerifyZipCentralDir(ratioBomb)).toThrowError(ArchiveValidationError);
    expect(() => extractZipEntries(ratioBomb)).toThrow(/ratio/i);

    // 2. Single file > 32 MB
    const singleBomb = craftRawZip([
      {
        name: 'huge.bin',
        method: 0,
        compData: new Uint8Array([1]),
        declaredCompSize: 1,
        declaredUncompSize: MAX_ARCHIVE_SINGLE_ENTRY_BYTES + 1,
      },
    ]);
    expect(() => preflightVerifyZipCentralDir(singleBomb)).toThrow(/single-entry/i);

    // 3. Total uncompressed > 250 MB (9 x 30 MB = 270 MB)
    const multiEntries: CraftedZipEntry[] = [];
    for (let i = 0; i < 9; i++) {
      multiEntries.push({
        name: `part_${i}.bin`,
        method: 8,
        compData: new Uint8Array(400_000),
        declaredCompSize: 400_000,
        declaredUncompSize: 30 * 1024 * 1024,
      });
    }
    expect(9 * 30 * 1024 * 1024).toBeGreaterThan(MAX_ARCHIVE_TOTAL_UNCOMPRESSED);
    expect(() => preflightVerifyZipCentralDir(craftRawZip(multiEntries))).toThrow(/uncompressed total/i);

    // 4. Overlapping local header offset bomb
    const overlapBomb = craftRawZip([
      { name: 'a.bin', compData: new Uint8Array([1, 2, 3, 4]), localOffsetOverride: 0 },
      { name: 'b.bin', compData: new Uint8Array([5, 6, 7, 8]), localOffsetOverride: 0 },
    ]);
    expect(() => preflightVerifyZipCentralDir(overlapBomb)).toThrow(/Overlapping/i);

    // 5. ZIP64 sentinel (0xFFFFFFFF)
    const zip64Bomb = craftRawZip([
      {
        name: 'z64.bin',
        method: 0,
        compData: new Uint8Array([1]),
        declaredCompSize: 0xffffffff,
        declaredUncompSize: 1,
      },
    ]);
    expect(() => preflightVerifyZipCentralDir(zip64Bomb)).toThrow(/ZIP64/i);

    // 6. > 2,500 entries
    const tooManyEntries: CraftedZipEntry[] = [];
    for (let i = 0; i < MAX_ARCHIVE_ENTRIES + 1; i++) {
      tooManyEntries.push({ name: `f_${i}.txt`, compData: new Uint8Array(0) });
    }
    expect(() => preflightVerifyZipCentralDir(craftRawZip(tooManyEntries))).toThrow(/entry count/i);
  });

  it('propagates OpfsStreamingWriter 150 MiB ceiling, init, and write errors without silent fallback', async () => {
    const payload = new Uint8Array(2048);
    const abortSpy = vi.spyOn(OpfsStreamingWriter.prototype, 'abort');

    try {
      // Streaming writer ceiling overflow throws deterministically (never returns usedStreamingWriter: false)
      await expect(
        finalizeZipBlobWithStreamingGuard(
          [{ name: 'manifest.json', data: payload }],
          'overflow.inktrope.zip',
          16,
          { maxMemoryBytes: 512 }
        )
      ).rejects.toThrow(/ceiling/i);
      expect(abortSpy).toHaveBeenCalled();

      // Verify exact 150 MiB ceiling constant enforcement directly
      const memWriter = new OpfsStreamingWriter();
      await memWriter.init('ceiling150.inktrope.zip');
      await expect(
        memWriter.writeChunk(new Uint8Array(OPFS_MEMORY_CEILING_BYTES + 1))
      ).rejects.toThrow(/ceiling/i);
      await memWriter.abort();

      // writer.init() failure inside try block propagates and calls abort()
      abortSpy.mockClear();
      const initSpy = vi
        .spyOn(OpfsStreamingWriter.prototype, 'init')
        .mockRejectedValueOnce(new Error('OPFS init denied'));
      await expect(
        finalizeZipBlobWithStreamingGuard(
          [{ name: 'manifest.json', data: payload }],
          'init-fail.inktrope.zip',
          16
        )
      ).rejects.toThrow('OPFS init denied');
      expect(abortSpy).toHaveBeenCalled();
      initSpy.mockRestore();

      // Disk write error propagates cleanly and calls abort()
      abortSpy.mockClear();
      await expect(
        finalizeZipBlobWithStreamingGuard(
          [{ name: 'manifest.json', data: payload }],
          'disk-fail.inktrope.zip',
          16,
          {
            flushThresholdBytes: 64,
            handle: {
              write: async () => {
                throw new Error('disk full');
              },
              close: async () => {},
            },
          }
        )
      ).rejects.toThrow('disk full');
      expect(abortSpy).toHaveBeenCalled();
    } finally {
      abortSpy.mockRestore();
    }
  });

  it('flushes OpfsStreamingWriter chunks cleanly within memory ceiling', async () => {
    const chunksWritten: number[] = [];
    const writer = new OpfsStreamingWriter();
    await writer.init('test.inktrope.zip', {
      flushThresholdBytes: 8,
      handle: {
        write: async (buf) => {
          chunksWritten.push((buf as Uint8Array).byteLength);
          return (buf as Uint8Array).byteLength;
        },
        close: async () => {},
      },
    });
    await writer.writeChunk(new Uint8Array([1, 2, 3, 4, 5]));
    await writer.writeChunk(new Uint8Array([6, 7, 8, 9, 10]));
    const fin = await writer.finalize();
    expect(fin.usedOpfs).toBe(true);
    expect(fin.totalBytesWritten).toBe(10);
    expect(chunksWritten.reduce((a, b) => a + b, 0)).toBe(10);
  });
});

describe('shareCodec', () => {
  it('encodes dotless Base64URL ActorShowcaseSnapshot and decodes #inktrope= and legacy #kagit= prefixes', () => {
    const pngB64 = Buffer.from(makeValidPngBytes(4, 4, true)).toString('base64');
    const token = encodeActorShowcaseToken({
      actorName: 'Baron',
      sourceKind: 'sample',
      sourceImageDataUrl: `data:image/png;base64,${pngB64}`,
      width: 542,
      height: 640,
      gateStates: createDefaultGateStates(),
      scenePreset: 'wave',
      speechText: 'Merhaba!',
      createdAt: '2026-12-26T12:00:00.000Z',
    });

    expect(isValidDotlessShareToken(token)).toBe(true);
    expect(token.includes('.')).toBe(false);

    const fromCanonical = decodeActorShowcaseToken(`#inktrope=${token}`);
    const fromLegacy = decodeActorShowcaseToken(`#kagit=${token}`);
    expect(fromCanonical?.actorName).toBe('Baron');
    expect(fromLegacy?.actorName).toBe('Baron');
    expect(fromLegacy?.scenePreset).toBe('wave');
  });
});

describe('tabSyncChannel & scopeEpochGuard', () => {
  it('computes deterministic digests, suppresses self-echo, acquires lock, and invalidates stale scope tickets', async () => {
    const digestA = computeProjectsDigest([
      { id: 'b', updatedAt: '2' },
      { id: 'a', updatedAt: '1' },
    ]);
    const digestB = computeProjectsDigest([
      { id: 'a', updatedAt: '1' },
      { id: 'b', updatedAt: '2' },
    ]);
    expect(digestA).toBe(digestB);

    const received: string[] = [];
    const unsub = subscribeTabSync((env) => received.push(env.msgId));
    publishTabSyncMessage({
      type: 'PROJECTS_UPDATED',
      scope: 'guest',
      digest: digestA,
    });
    expect(received).toHaveLength(0);
    unsub();

    const lockRes = await withCrossTabSyncLock('test-lock', async () => 42);
    expect(lockRes.acquired).toBe(true);
    expect(lockRes.result).toBe(42);
    expect(mockLocalStorage.getItem(`${CANONICAL_TAB_LOCK_PREFIX}test-lock`)).toBeNull();

    const purged: string[] = [];
    const unreg1 = scopeEpochGuard.registerSessionPurgeHook(() => {
      throw new Error('hook failure must be isolated');
    });
    const unreg2 = scopeEpochGuard.registerSessionPurgeHook((prev, next) => {
      purged.push(`${prev}->${next}`);
    });
    const ticket = scopeEpochGuard.issueTicket('scope');
    scopeEpochGuard.advanceAuthScope('usr_99');
    expect(ticket.isCurrentScope()).toBe(false);
    expect(ticket.signal.aborted).toBe(true);
    await scopeEpochGuard.runSessionPurgeHooks('guest', 'usr_99');
    expect(purged).toEqual(['guest->usr_99']);
    unreg1();
    unreg2();
  });
});

describe('useStudioStore.importGuestProjectsToAccount (P1-D4)', () => {
  it('remaps colliding blob keys, clears guest vault after migration, and notifies honestly after syncCloudNow', async () => {
    const uid = 'usr_import_test';
    const userScope = uid;
    resetCloudSyncMemo(uid);

    const memberBytes = makeValidPngBytes(16, 16, false);
    const guestBytes = makeValidPngBytes(32, 32, true);
    const memberSharedActor = makeActor('act_shared', 'Member Actor', 'blob_shared');
    const guestCollidingActor = makeActor('act_shared', 'Guest Colliding Actor', 'blob_shared');
    const guestDiffIdSameBlob = makeActor('act_guest_diff', 'Guest Same Blob', 'blob_shared_2');
    const memberOtherBlobActor = makeActor('act_member_2', 'Member Other', 'blob_shared_2');

    // Seed member vault
    await saveBlobForExactScope(userScope, new Blob([memberBytes], { type: 'image/png' }), 'blob_shared');
    await saveBlobForExactScope(userScope, new Blob([memberBytes], { type: 'image/png' }), 'blob_shared_2');
    await saveAllActorsForScope(userScope, [memberSharedActor, memberOtherBlobActor]);

    // Seed guest vault
    await saveBlobForExactScope('guest', new Blob([guestBytes], { type: 'image/png' }), 'blob_shared');
    await saveBlobForExactScope('guest', new Blob([guestBytes], { type: 'image/png' }), 'blob_shared_2');
    await saveAllActorsForScope('guest', [guestCollidingActor, guestDiffIdSameBlob]);

    setActiveStorageScope(userScope);
    scopeEpochGuard.advanceAuthScope(userScope);

    const eventOrder: string[] = [];
    const origNotify = useStudioStore.getState().notify;
    const origSync = useStudioStore.getState().syncCloudNow;

    useStudioStore.setState({
      cloudUser: {
        id: uid,
        email: 'member@example.com',
        name: 'Member',
        avatarUrl: null,
        hasGoogle: false,
        hasPassword: true,
        createdAt: Date.now(),
      },
      locale: 'tr',
      actors: [memberSharedActor, memberOtherBlobActor],
      activeActorId: memberSharedActor.id,
      guestImportableCount: 2,
      cloudSyncStatus: 'idle',
      cloudSyncErrorKey: null,
      notify: (msg, tone) => {
        eventOrder.push(`notify:${tone}:${msg}`);
        origNotify(msg, tone);
      },
      syncCloudNow: async () => {
        eventOrder.push('sync:start');
        await origSync();
        eventOrder.push(`sync:end:${useStudioStore.getState().cloudSyncStatus}`);
      },
    });

    // Case 1: Offline / failed cloud sync -> MUST NOT emit cloudStatusSynced
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch');
      })
    );

    const importedCount = await useStudioStore.getState().importGuestProjectsToAccount();
    expect(importedCount).toBe(2);

    // Member original blobs must remain 100% untouched
    const memberBlob1 = new Uint8Array(await (await loadBlobForScope(userScope, 'blob_shared'))!.arrayBuffer());
    const memberBlob2 = new Uint8Array(await (await loadBlobForScope(userScope, 'blob_shared_2'))!.arrayBuffer());
    expect(Array.from(memberBlob1)).toEqual(Array.from(memberBytes));
    expect(Array.from(memberBlob2)).toEqual(Array.from(memberBytes));

    // Imported actors must point to NEW distinct blob keys containing guest bytes
    const nextActors = useStudioStore.getState().actors;
    const imported1 = nextActors.find((a) => a.name === 'Guest Colliding Actor')!;
    const imported2 = nextActors.find((a) => a.name === 'Guest Same Blob')!;
    expect(imported1.id).not.toBe('act_shared');
    expect(imported1.sourceBlobKey).not.toBe('blob_shared');
    expect(imported2.sourceBlobKey).not.toBe('blob_shared_2');
    const impBlob1 = new Uint8Array(await (await loadBlobForScope(userScope, imported1.sourceBlobKey!))!.arrayBuffer());
    const impBlob2 = new Uint8Array(await (await loadBlobForScope(userScope, imported2.sourceBlobKey!))!.arrayBuffer());
    expect(Array.from(impBlob1)).toEqual(Array.from(guestBytes));
    expect(Array.from(impBlob2)).toEqual(Array.from(guestBytes));

    // Guest vault must be cleared and guestImportableCount reset to 0
    expect(await loadGuestActorsOnly()).toEqual([]);
    expect(await loadGuestBlob('blob_shared')).toBeNull();
    expect(await loadGuestBlob('blob_shared_2')).toBeNull();
    expect(useStudioStore.getState().guestImportableCount).toBe(0);

    // Notification must occur STRICTLY after syncCloudNow finishes and must NOT claim synced!
    const syncEndIdx = eventOrder.findIndex((e) => e.startsWith('sync:end:'));
    const notifyIdx = eventOrder.findIndex((e) => e.startsWith('notify:'));
    expect(syncEndIdx).toBeGreaterThan(-1);
    expect(notifyIdx).toBeGreaterThan(syncEndIdx);
    expect(eventOrder[notifyIdx]).not.toContain(translate('tr', 'cloudStatusSynced'));
    expect(eventOrder[notifyIdx]).toContain('notify:info:');

    // Case 2: Successful cloud sync -> emits cloudStatusSynced strictly after syncCloudNow finishes
    eventOrder.length = 0;
    const guestActorOnline = makeActor('act_online', 'Guest Online', 'blob_online');
    await saveBlobForExactScope('guest', new Blob([guestBytes], { type: 'image/png' }), 'blob_online');
    await saveAllActorsForScope('guest', [guestActorOnline]);
    useStudioStore.setState({ guestImportableCount: 1 });

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method ?? 'GET';
        if (url === '/api/cloud/projects' && method === 'GET') {
          return new Response(
            JSON.stringify({ projects: [], tombstones: [], totalBlobBytes: 0 }),
            { status: 200, headers: { 'Content-Type': 'application/json' } }
          );
        }
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      })
    );

    const onlineImported = await useStudioStore.getState().importGuestProjectsToAccount();
    expect(onlineImported).toBe(1);
    expect(await loadGuestActorsOnly()).toEqual([]);
    const onSyncEndIdx = eventOrder.findIndex((e) => e === 'sync:end:synced');
    const onNotifyIdx = eventOrder.findIndex((e) =>
      e.startsWith(`notify:ok:${translate('tr', 'cloudStatusSynced')}`)
    );
    expect(onSyncEndIdx).toBeGreaterThan(-1);
    expect(onNotifyIdx).toBeGreaterThan(onSyncEndIdx);

    useStudioStore.setState({
      cloudUser: null,
      notify: origNotify,
      syncCloudNow: origSync,
      actors: [],
      activeActorId: null,
      guestImportableCount: 0,
      cloudSyncStatus: 'guest',
    });
  });
});

describe('P3-D5 HTTP 409 auth error discrimination & locale-aware default actor name', () => {
  it('preserves duplicate-email 409 message on register and verified-account 409 on claim-clean while mapping session_user_mismatch 409', async () => {
    useStudioStore.setState({ locale: 'tr' });

    // 1. Register HTTP 409 (duplicate email, no mismatch code) must preserve server human message
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({ error: 'Bu e-posta zaten kayıtlı. Giriş yapmayı dene.' }),
          { status: 409, headers: { 'Content-Type': 'application/json' } }
        )
      )
    );
    await expect(
      registerWithEmail({ email: 'dup@example.com', password: 'password123' })
    ).rejects.toThrow('Bu e-posta zaten kayıtlı. Giriş yapmayı dene.');

    // 2. claim-clean HTTP 409 (verified_account_requires_password) must preserve server human message
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            ok: false,
            code: 'verified_account_requires_password',
            error: 'Doğrulanmış hesap kasası şifre doğrulaması olmadan sıfırlanamaz.',
          }),
          { status: 409, headers: { 'Content-Type': 'application/json' } }
        )
      )
    );
    await expect(claimCleanGoogleOAuthAccount()).rejects.toThrow(
      'Doğrulanmış hesap kasası şifre doğrulaması olmadan sıfırlanamaz.'
    );

    // 3. Real session_user_mismatch HTTP 409 must map to cloudErrSessionMismatch
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            code: 'session_user_mismatch',
            error: 'Account changed in another tab.',
          }),
          { status: 409, headers: { 'Content-Type': 'application/json' } }
        )
      )
    );
    await expect(deleteCloudAccount('usr_expected')).rejects.toThrow(
      translate('tr', 'cloudErrSessionMismatch')
    );

    // 4. account_mismatch HTTP 409 must also map to cloudErrSessionMismatch
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            code: 'account_mismatch',
            error: 'Different account active.',
          }),
          { status: 409, headers: { 'Content-Type': 'application/json' } }
        )
      )
    );
    await expect(deleteCloudAccount('usr_expected')).rejects.toThrow(
      translate('tr', 'cloudErrSessionMismatch')
    );
  });

  it('classifies HTTP 409 quota responses as quota-exceeded and keeps session_user_mismatch/corrupt 409 separate', () => {
    expect(
      classifyCloudHttpFailure(409, { error: 'Ücretsiz bulut sınırı (50 oyuncu) doldu.' })
    ).toEqual({
      status: 'quota-exceeded',
      code: 'quota_exceeded',
      errorKey: 'cloudErrQuotaExceeded',
    });

    expect(
      classifyCloudHttpFailure(409, { error: 'Bulut medya kotası doldu.' })
    ).toEqual({
      status: 'quota-exceeded',
      code: 'quota_exceeded',
      errorKey: 'cloudErrQuotaExceeded',
    });

    expect(
      classifyCloudHttpFailure(409, {
        code: 'session_user_mismatch',
        error: 'Active session changed in another tab',
      })
    ).toEqual({
      status: 'conflict-recovered',
      code: 'session_mismatch',
      errorKey: 'cloudErrSessionMismatch',
    });

    expect(
      classifyCloudHttpFailure(409, {
        code: 'account_mismatch',
        error: 'Quota limit hint must not mask account mismatch (50).',
      })
    ).toEqual({
      status: 'conflict-recovered',
      code: 'session_mismatch',
      errorKey: 'cloudErrSessionMismatch',
    });

    expect(
      classifyCloudHttpFailure(409, {
        code: 'corrupt_blob_chunks',
        error: 'Bozuk veya eksik medya parçası.',
      })
    ).toEqual({
      status: 'error',
      code: 'server_error',
      errorKey: 'cloudErrServerGeneric',
    });
  });

  it('uses locale-aware actorDefaultName when createActorFromBlob receives an empty name', async () => {
    setActiveStorageScope('guest');
    const pngBlob = new Blob([makeValidPngBytes(16, 16, true)], { type: 'image/png' });

    useStudioStore.setState({ locale: 'tr', actors: [], activeActorId: null });
    const trActor = await useStudioStore.getState().createActorFromBlob({
      name: '   ',
      sourceKind: 'digital-file',
      blob: pngBlob,
      width: 16,
      height: 16,
    });
    expect(trActor.name).toBe('Oyuncu');

    useStudioStore.setState({ locale: 'en' });
    const enActor = await useStudioStore.getState().createActorFromBlob({
      name: '',
      sourceKind: 'digital-file',
      blob: pngBlob,
      width: 16,
      height: 16,
    });
    expect(enActor.name).toBe('Actor');

    useStudioStore.setState({ locale: 'tr', actors: [], activeActorId: null });
  });
});

function makeFramedPngBytes(width: number, height: number, hasAlpha = true): Uint8Array {
  const idatPayload = new Uint8Array([0x78, 0x01, 0x01, 0x01, 0x00, 0xfe, 0xff, 0x00, 0x00, 0x01, 0x00, 0x01]);
  const bytes = new Uint8Array(8 + 25 + (12 + idatPayload.byteLength) + 12);
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  const dv = new DataView(bytes.buffer);
  dv.setUint32(8, 13, false);
  bytes.set([0x49, 0x48, 0x44, 0x52], 12); // IHDR
  dv.setUint32(16, width, false);
  dv.setUint32(20, height, false);
  bytes[24] = 8;
  bytes[25] = hasAlpha ? 6 : 2;
  dv.setUint32(29, crc32(bytes.subarray(12, 29)), false);
  const idatOff = 33;
  dv.setUint32(idatOff, idatPayload.byteLength, false);
  bytes.set([0x49, 0x44, 0x41, 0x54], idatOff + 4); // IDAT
  bytes.set(idatPayload, idatOff + 8);
  dv.setUint32(
    idatOff + 8 + idatPayload.byteLength,
    crc32(bytes.subarray(idatOff + 4, idatOff + 8 + idatPayload.byteLength)),
    false
  );
  const iendOff = idatOff + 12 + idatPayload.byteLength;
  dv.setUint32(iendOff, 0, false);
  bytes.set([0x49, 0x45, 0x4e, 0x44], iendOff + 4); // IEND
  dv.setUint32(iendOff + 8, crc32(bytes.subarray(iendOff + 4, iendOff + 8)), false);
  return bytes;
}

describe('Paket P4 — Store Drawing Intake, Sample Actor, Rename/Delete, Surface Continuity & Vault Backup', () => {
  it('accepts valid PNG/JPEG/WebP in intakeDrawingFile and rejects SVG/XSS/HEIC/empty/pixel-bomb without mutating actors', async () => {
    setActiveStorageScope('guest');
    useStudioStore.setState({
      locale: 'tr',
      actors: [],
      activeActorId: null,
      activeSurface: 'showcase',
    });

    const pngBytes = makeFramedPngBytes(160, 220, true);
    const pngFile = new File([pngBytes], 'kahraman_eskiz.png', { type: 'image/png' });
    const pngActor = await useStudioStore.getState().intakeDrawingFile(pngFile, 'digital-file');
    expect(pngActor.name).toBe('kahraman eskiz');
    expect(pngActor.sourceKind).toBe('digital-file');
    expect(pngActor.width).toBe(160);
    expect(pngActor.height).toBe(220);
    expect(pngActor.sourceBlobKey).toBeTruthy();
    expect(useStudioStore.getState().activeActorId).toBe(pngActor.id);
    expect(await loadBlobForScope('guest', pngActor.sourceBlobKey!)).not.toBeNull();

    const jpgFile = new File([makeValidJpegBytes(320, 480)], 'defter_sayfasi.jpg', {
      type: 'image/jpeg',
    });
    const jpgActor = await useStudioStore.getState().intakeDrawingFile(jpgFile, 'paper-photo');
    expect(jpgActor.name).toBe('defter sayfasi');
    expect(jpgActor.sourceKind).toBe('paper-photo');
    expect(useStudioStore.getState().actors).toHaveLength(2);

    const webpFile = new File([makeValidWebpBytes(256, 256, true)], 'karakter.webp', {
      type: 'image/webp',
    });
    const webpActor = await useStudioStore.getState().intakeDrawingFile(webpFile, 'digital-file');
    expect(webpActor.sourceKind).toBe('digital-file');
    expect(useStudioStore.getState().actors).toHaveLength(3);

    const snapshotCount = useStudioStore.getState().actors.length;
    const snapshotActive = useStudioStore.getState().activeActorId;

    // SVG / XSS
    const svgFile = new File(['<svg><script>alert(1)</script></svg>'], 'evil.svg', {
      type: 'image/svg+xml',
    });
    await expect(
      useStudioStore.getState().intakeDrawingFile(svgFile, 'digital-file')
    ).rejects.toMatchObject({ code: 'UNSAFE_MARKUP' });

    // Empty file
    await expect(
      useStudioStore.getState().intakeDrawingFile(new Blob([]), 'digital-file')
    ).rejects.toMatchObject({ code: 'EMPTY_FILE' });

    // HEIC brand
    const heic = new Uint8Array([
      0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63, 0, 0, 0, 0,
    ]);
    await expect(
      useStudioStore.getState().intakeDrawingFile(new Blob([heic]), 'paper-photo')
    ).rejects.toMatchObject({ code: 'UNSUPPORTED_BRAND' });

    // Pixel bomb
    const bomb = new Blob([makeFramedPngBytes(9000, 9000, true)], { type: 'image/png' });
    await expect(
      useStudioStore.getState().intakeDrawingFile(bomb, 'digital-file')
    ).rejects.toMatchObject({ code: 'DIMENSIONS_EXCEEDED' });

    // Corrupt PNG framing (missing IDAT/IEND)
    const noIdatPng = makeValidPngBytes(120, 120, true);
    await expect(
      useStudioStore.getState().intakeDrawingFile(new Blob([noIdatPng], { type: 'image/png' }), 'digital-file')
    ).rejects.toBeInstanceOf(MediaIntakeError);

    expect(useStudioStore.getState().actors).toHaveLength(snapshotCount);
    expect(useStudioStore.getState().activeActorId).toBe(snapshotActive);
  });

  it('loads real sample PNG in loadSampleActor and rejects honestly when fetch fails', async () => {
    setActiveStorageScope('guest');
    useStudioStore.setState({ locale: 'tr', actors: [], activeActorId: null });

    const realSamplePath = path.join(process.cwd(), 'public', 'assets', 'sample-hero.png');
    const sampleBytes = new Uint8Array(fs.readFileSync(realSamplePath));
    const expectedHeader = await sniffAndValidateImageHeader(
      new Blob([sampleBytes], { type: 'image/png' })
    );
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(sampleBytes, { status: 200, headers: { 'Content-Type': 'image/png' } }))
    );

    const sampleActor = await useStudioStore.getState().loadSampleActor();
    expect(sampleActor.name).toBe('Şapkalı Baron');
    expect(sampleActor.sourceKind).toBe('sample');
    expect(sampleActor.width).toBe(expectedHeader.width);
    expect(sampleActor.height).toBe(expectedHeader.height);
    expect(useStudioStore.getState().activeActorId).toBe(sampleActor.id);
    expect(await loadBlobForScope('guest', sampleActor.sourceBlobKey!)).not.toBeNull();

    // EN locale uses English sample title
    useStudioStore.setState({ locale: 'en' });
    const enSample = await useStudioStore.getState().loadSampleActor();
    expect(enSample.name).toBe('Horned Baron');

    // Honest HTTP failure — never fabricates a fallback actor
    const countBeforeFail = useStudioStore.getState().actors.length;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('missing', { status: 404 }))
    );
    await expect(useStudioStore.getState().loadSampleActor()).rejects.toThrow(
      translate('en', 'dropzoneSampleLoadErr')
    );
    expect(useStudioStore.getState().actors).toHaveLength(countBeforeFail);
  });

  it('supports renameActor, deleteActor with tombstone + GC, and keeps activeActorId across surface switches (#35)', async () => {
    setActiveStorageScope('guest');
    useStudioStore.setState({ locale: 'tr', actors: [], activeActorId: null, activeSurface: 'showcase' });

    const firstBlobKey = await saveBlobForExactScope(
      'guest',
      new Blob([makeValidPngBytes(128, 128, true)], { type: 'image/png' }),
      'blob_p4_first'
    );
    const secondBlobKey = await saveBlobForExactScope(
      'guest',
      new Blob([makeValidPngBytes(128, 128, true)], { type: 'image/png' }),
      'blob_p4_second'
    );
    const first = makeActor('act_p4_1', 'Birinci', firstBlobKey);
    const second = makeActor('act_p4_2', 'İkinci', secondBlobKey);
    useStudioStore.setState({ actors: [first, second], activeActorId: first.id });

    // Rename ignores empty string, updates valid name monotonically
    useStudioStore.getState().renameActor(first.id, '   ');
    expect(useStudioStore.getState().actors.find((a) => a.id === first.id)?.name).toBe('Birinci');

    useStudioStore.getState().renameActor(first.id, 'Yeni Kaptan');
    const renamed = useStudioStore.getState().actors.find((a) => a.id === first.id)!;
    expect(renamed.name).toBe('Yeni Kaptan');
    expect(Date.parse(renamed.updatedAt)).toBeGreaterThan(Date.parse(first.updatedAt));
    expect(useStudioStore.getState().activeActorId).toBe(first.id);

    // Surface switching must NEVER drop actors or activeActorId (#35)
    useStudioStore.getState().setSurface('cast');
    expect(useStudioStore.getState().activeActorId).toBe(first.id);
    useStudioStore.getState().openActorStudio(second.id);
    expect(useStudioStore.getState().activeSurface).toBe('studio');
    expect(useStudioStore.getState().activeActorId).toBe(second.id);
    useStudioStore.getState().setSurface('showcase');
    expect(useStudioStore.getState().activeActorId).toBe(second.id);
    expect(useStudioStore.getState().actors).toHaveLength(2);

    // Deleting active actor selects next remaining actor, records tombstone, and sweeps orphan blob
    await useStudioStore.getState().deleteActor(second.id);
    expect(useStudioStore.getState().actors.map((a) => a.id)).toEqual([first.id]);
    expect(useStudioStore.getState().activeActorId).toBe(first.id);
    const tombs = await loadLocalTombstones('guest');
    expect(tombs.some((t) => t.id === second.id)).toBe(true);
    expect(await loadBlobForScope('guest', secondBlobKey)).toBeNull();
    expect(await loadBlobForScope('guest', firstBlobKey)).not.toBeNull();
  });

  it('round-trips vault actors through store exportVaultBackup and importVaultBackup (.inktrope.zip)', async () => {
    setActiveStorageScope('guest');
    useStudioStore.setState({ locale: 'tr', actors: [], activeActorId: null });

    // Empty vault notifies honestly without throwing
    const emptyRes = await useStudioStore.getState().exportVaultBackup();
    expect(emptyRes.actorCount).toBe(0);
    expect(useStudioStore.getState().toast?.message).toBe(translate('tr', 'castBackupEmptyToast'));

    const pngKey = await saveBlobForExactScope(
      'guest',
      new Blob([makeValidPngBytes(96, 128, true)], { type: 'image/png' }),
      'blob_vault_exp'
    );
    const hero = makeActor('act_vault_1', 'Yedek Kahraman', pngKey);
    useStudioStore.setState({ actors: [hero], activeActorId: hero.id });

    // Export real zip blob via exportEmergencyStudioBackupZip and verify store importVaultBackup
    const expZip = await exportEmergencyStudioBackupZip({
      actors: [hero],
      scope: 'guest',
      skipDownload: true,
    });
    const expStore = await useStudioStore.getState().exportVaultBackup();
    expect(expStore.actorCount).toBe(1);
    expect(expStore.filename.endsWith('.inktrope.zip')).toBe(true);

    // Clear store list and import back via store.importVaultBackup
    useStudioStore.setState({ actors: [], activeActorId: null });
    const importedCount = await useStudioStore.getState().importVaultBackup(expZip.blob);
    expect(importedCount).toBe(1);
    const restored = useStudioStore.getState().actors[0];
    expect(restored.name).toBe('Yedek Kahraman');
    expect(useStudioStore.getState().activeActorId).toBe(restored.id);
    expect(await loadBlobForScope('guest', restored.sourceBlobKey!)).not.toBeNull();

    // Corrupt backup fails cleanly with error toast and leaves actors untouched
    const beforeCorrupt = useStudioStore.getState().actors.length;
    await expect(
      useStudioStore.getState().importVaultBackup(new Blob(['not a zip'], { type: 'application/zip' }))
    ).rejects.toThrow();
    expect(useStudioStore.getState().actors).toHaveLength(beforeCorrupt);
    expect(useStudioStore.getState().toast?.tone).toBe('error');

    useStudioStore.setState({ locale: 'tr', actors: [], activeActorId: null, toast: null });
  });

  it('P4-D2: preserves early in-flight actors and keeps authEpoch/camera alive on guest->guest cold-load bootstrap, while isolating guest->user', async () => {
    cancelPendingPersistenceTimers();
    setActiveStorageScope('guest');
    scopeEpochGuard.resetForTests('guest');

    const oldBlobKey = await saveBlobForExactScope(
      'guest',
      new Blob([makeValidPngBytes(64, 64, true)], { type: 'image/png' }),
      'blob_boot_old'
    );
    const oldActor = makeActor('act_boot_old', 'Eski Kayıt', oldBlobKey);
    await saveAllActorsForScope('guest', [oldActor], { replaceExact: true });

    useStudioStore.setState({
      ready: false,
      actors: [],
      activeActorId: null,
      cloudUser: null,
      cloudSyncStatus: 'guest',
    });

    // Defer /api/auth/me response to simulate slow cold load
    let resolveAuthMe!: (res: Response) => void;
    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/auth/me')) {
          return new Promise<Response>((resolve) => {
            resolveAuthMe = resolve;
          });
        }
        return Promise.resolve(
          new Response(JSON.stringify({ ok: true, connectionState: 'unconnected' }), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          })
        );
      })
    );

    const startSnap = scopeEpochGuard.getSnapshot();
    const cameraTicket = scopeEpochGuard.issueTicket('nav');

    const bootPromise = useStudioStore.getState().bootstrap();

    // Wait a microtask so fetchAuthMe is definitely in flight
    await Promise.resolve();
    const earlyFile = new File([makeFramedPngBytes(120, 140, true)], 'erken_cizim.png', {
      type: 'image/png',
    });
    const earlyActor = await useStudioStore.getState().intakeDrawingFile(earlyFile, 'digital-file');
    expect(useStudioStore.getState().activeActorId).toBe(earlyActor.id);

    // Resolve guest -> guest
    resolveAuthMe(
      new Response(JSON.stringify({ user: null, googleEnabled: false }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    await bootPromise;

    const afterGuestSnap = scopeEpochGuard.getSnapshot();
    expect(afterGuestSnap.authEpoch).toBe(startSnap.authEpoch);
    expect(afterGuestSnap.vaultGeneration).toBe(startSnap.vaultGeneration);
    expect(cameraTicket.signal.aborted).toBe(false);
    expect(useStudioStore.getState().ready).toBe(true);
    expect(useStudioStore.getState().activeActorId).toBe(earlyActor.id);
    const idsAfterGuest = useStudioStore.getState().actors.map((a) => a.id);
    expect(idsAfterGuest).toContain(earlyActor.id);
    expect(idsAfterGuest).toContain(oldActor.id);

    // Now verify genuine scope change (guest -> usr_boot_x) STILL advances epoch and isolates guest actors
    cancelPendingPersistenceTimers();
    const userBlobKey = await saveBlobForExactScope(
      'usr_boot_x',
      new Blob([makeValidPngBytes(48, 48, true)], { type: 'image/png' }),
      'blob_usr_x'
    );
    const userActor = makeActor('act_usr_x', 'Bulut Oyuncu', userBlobKey);
    await saveAllActorsForScope('usr_boot_x', [userActor], { replaceExact: true });
    useStudioStore.setState({ ready: false });

    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/auth/me')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                user: {
                  id: 'usr_boot_x',
                  email: 'x@example.com',
                  name: 'Artist X',
                  avatarUrl: null,
                  hasGoogle: false,
                  hasPassword: true,
                  createdAt: Date.now(),
                },
                googleEnabled: false,
              }),
              { status: 200, headers: { 'Content-Type': 'application/json' } }
            )
          );
        }
        if (url.includes('/api/cloud/projects')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({ projects: [], tombstones: [], blobKeys: [], totalBlobBytes: 0 }),
              { status: 200, headers: { 'Content-Type': 'application/json' } }
            )
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({ ok: true }), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          })
        );
      })
    );

    // Stamp session seal just like a genuine signed-in session (required by fetchAuthMe when sealMigrated=1)
    mockLocalStorage.setItem(CANONICAL_SESSION_SEAL_KEY, 'usr_boot_x');
    const beforeSwitchEpoch = scopeEpochGuard.getSnapshot().authEpoch;
    await useStudioStore.getState().bootstrap();
    expect(scopeEpochGuard.getSnapshot().authEpoch).toBeGreaterThan(beforeSwitchEpoch);
    expect(scopeEpochGuard.getSnapshot().activeScope).toBe('usr_boot_x');
    expect(useStudioStore.getState().actors.some((a) => a.id === earlyActor.id)).toBe(false);
    expect(useStudioStore.getState().actors.some((a) => a.id === userActor.id)).toBe(true);
    mockLocalStorage.removeItem(CANONICAL_SESSION_SEAL_KEY);

    cancelPendingPersistenceTimers();
    useStudioStore.setState({ cloudUser: null, actors: [], activeActorId: null, cloudSyncStatus: 'guest' });
  });

  it('P4-D3: deleteActor uses fresh snapshot + scope/cloudUser match, and intake/sample/import abort cleanly on scope change', async () => {
    cancelPendingPersistenceTimers();
    setActiveStorageScope('guest');
    scopeEpochGuard.resetForTests('guest');

    const delBlobKey = await saveBlobForExactScope(
      'guest',
      new Blob([makeValidPngBytes(40, 40, true)], { type: 'image/png' }),
      'blob_del_target'
    );
    const keepBlobKey = await saveBlobForExactScope(
      'guest',
      new Blob([makeValidPngBytes(40, 40, true)], { type: 'image/png' }),
      'blob_keep_target'
    );
    const delActor = makeActor('act_del_target', 'Silinecek', delBlobKey);
    const keepActor = makeActor('act_keep_target', 'Kalacak', keepBlobKey);
    await saveAllActorsForScope('guest', [delActor, keepActor], { replaceExact: true });
    useStudioStore.setState({
      locale: 'tr',
      cloudUser: null,
      actors: [delActor, keepActor],
      activeActorId: delActor.id,
    });

    // 1. Concurrent add during deleteActor tombstone write must NOT be overwritten or blob-swept
    let releaseTombstone!: () => void;
    const tombstoneEntered = new Promise<void>((resolve) => {
      const origSet = idbKv.set.getMockImplementation()!;
      vi.mocked(idbKv.set).mockImplementationOnce(async (key: IDBValidKey, value: unknown) => {
        if (String(key).endsWith('tombstones:v1')) {
          resolve();
          await new Promise<void>((r) => {
            releaseTombstone = r;
          });
        }
        return origSet(key, value);
      });
    });

    const delPromise = useStudioStore.getState().deleteActor(delActor.id);
    await tombstoneEntered;

    const concurrentActor = await useStudioStore.getState().createActorFromBlob({
      name: 'Eşzamanlı Eklenen',
      sourceKind: 'digital-file',
      blob: new Blob([makeValidPngBytes(44, 44, true)], { type: 'image/png' }),
      width: 44,
      height: 44,
    });
    releaseTombstone();
    await delPromise;

    const afterDeleteIds = useStudioStore.getState().actors.map((a) => a.id);
    expect(afterDeleteIds).not.toContain(delActor.id);
    expect(afterDeleteIds).toContain(keepActor.id);
    expect(afterDeleteIds).toContain(concurrentActor.id);
    expect(await loadBlobForScope('guest', delBlobKey)).toBeNull();
    expect(await loadBlobForScope('guest', concurrentActor.sourceBlobKey!)).not.toBeNull();
    const persistedAfterDelete = await loadAllActorsForScope('guest');
    expect(persistedAfterDelete.map((a) => a.id)).toContain(concurrentActor.id);
    expect(persistedAfterDelete.map((a) => a.id)).not.toContain(delActor.id);

    // 2. deleteActor must NEVER call deleteCloudActor if scope changed mid-flight
    const cloudDeleteCalls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        if (init?.method === 'DELETE') {
          cloudDeleteCalls.push(String(input));
        }
        return Promise.resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      })
    );

    setActiveStorageScope('usr_a');
    scopeEpochGuard.advanceAuthScope('usr_a');
    const cloudActorA = makeActor('act_cloud_a', 'Hesap A', null);
    await saveAllActorsForScope('usr_a', [cloudActorA], { replaceExact: true });
    useStudioStore.setState({
      cloudUser: {
        id: 'usr_a',
        email: 'a@example.com',
        name: 'A',
        avatarUrl: null,
        hasGoogle: false,
        hasPassword: true,
        createdAt: Date.now(),
      },
      actors: [cloudActorA],
      activeActorId: cloudActorA.id,
    });

    let releaseCloudTomb!: () => void;
    const cloudTombEntered = new Promise<void>((resolve) => {
      const origSet = idbKv.set.getMockImplementation()!;
      vi.mocked(idbKv.set).mockImplementationOnce(async (key: IDBValidKey, value: unknown) => {
        if (String(key).includes('tombstones:v1')) {
          resolve();
          await new Promise<void>((r) => {
            releaseCloudTomb = r;
          });
        }
        return origSet(key, value);
      });
    });

    const staleDeletePromise = useStudioStore.getState().deleteActor(cloudActorA.id);
    await cloudTombEntered;
    scopeEpochGuard.advanceAuthScope('usr_b');
    setActiveStorageScope('usr_b');
    useStudioStore.setState({
      cloudUser: {
        id: 'usr_b',
        email: 'b@example.com',
        name: 'B',
        avatarUrl: null,
        hasGoogle: false,
        hasPassword: true,
        createdAt: Date.now(),
      },
      actors: [],
      activeActorId: null,
    });
    releaseCloudTomb();
    await staleDeletePromise;
    expect(cloudDeleteCalls).toEqual([]);

    // 2b. Same scope with mismatched cloudUser.id must NEVER call deleteCloudActor
    setActiveStorageScope('guest');
    scopeEpochGuard.advanceAuthScope('guest');
    const mismatchActor = makeActor('act_mismatch_u', 'Mismatch', null);
    await saveAllActorsForScope('guest', [mismatchActor], { replaceExact: true });
    useStudioStore.setState({
      cloudUser: {
        id: 'usr_mismatch',
        email: 'm@example.com',
        name: 'M',
        avatarUrl: null,
        hasGoogle: false,
        hasPassword: true,
        createdAt: Date.now(),
      },
      actors: [mismatchActor],
      activeActorId: mismatchActor.id,
    });
    await useStudioStore.getState().deleteActor(mismatchActor.id);
    expect(cloudDeleteCalls).toEqual([]);
    useStudioStore.setState({ cloudUser: null });

    // 3. intakeDrawingFile aborts safely without polluting new scope
    let releaseIntakeRead!: () => void;
    const intakePng = makeFramedPngBytes(64, 64, true);
    const slowBlob = new Blob([intakePng], { type: 'image/png' });
    const origSlice = slowBlob.slice.bind(slowBlob);
    vi.spyOn(slowBlob, 'slice').mockImplementation((...args) => {
      const s = origSlice(...args);
      const origAb = s.arrayBuffer.bind(s);
      vi.spyOn(s, 'arrayBuffer').mockImplementation(
        () =>
          new Promise<ArrayBuffer>((resolve) => {
            releaseIntakeRead = () => {
              void origAb().then(resolve);
            };
          })
      );
      return s;
    });

    const intakePromise = useStudioStore.getState().intakeDrawingFile(slowBlob, 'digital-file', 'Kaçak');
    await Promise.resolve();
    scopeEpochGuard.advanceAuthScope('usr_c');
    setActiveStorageScope('usr_c');
    useStudioStore.setState({ cloudUser: null, actors: [], activeActorId: null });
    releaseIntakeRead();
    await intakePromise.then(
      () => {
        throw new Error('Expected intakeDrawingFile to reject on scope change');
      },
      (err) => {
        expect(err instanceof StaleScopeEpochError || isMediaIntakeAbortError(err)).toBe(true);
      }
    );
    expect(useStudioStore.getState().actors).toEqual([]);
    expect(await loadAllActorsForScope('usr_c')).toEqual([]);

    // 4. loadSampleActor aborts safely without polluting new scope
    const realSamplePath = path.join(process.cwd(), 'public', 'assets', 'sample-hero.png');
    const sampleBytes = new Uint8Array(fs.readFileSync(realSamplePath));
    let resolveSampleFetch!: (res: Response) => void;
    vi.stubGlobal(
      'fetch',
      vi.fn(
        () =>
          new Promise<Response>((resolve) => {
            resolveSampleFetch = resolve;
          })
      )
    );
    const samplePromise = useStudioStore.getState().loadSampleActor();
    await Promise.resolve();
    scopeEpochGuard.advanceAuthScope('usr_d');
    setActiveStorageScope('usr_d');
    useStudioStore.setState({ actors: [], activeActorId: null });
    resolveSampleFetch(
      new Response(sampleBytes, { status: 200, headers: { 'Content-Type': 'image/png' } })
    );
    await expect(samplePromise).rejects.toBeInstanceOf(StaleScopeEpochError);
    expect(useStudioStore.getState().actors).toEqual([]);
    expect(await loadAllActorsForScope('usr_d')).toEqual([]);

    // 5. importVaultBackup returns 0 safely without polluting new scope or leaving orphan blobs
    setActiveStorageScope('usr_e');
    scopeEpochGuard.advanceAuthScope('usr_e');
    const expBlobKey = await saveBlobForExactScope(
      'usr_e',
      new Blob([makeValidPngBytes(48, 48, true)], { type: 'image/png' }),
      'blob_imp_race'
    );
    const expZip = await exportEmergencyStudioBackupZip({
      actors: [makeActor('act_imp_race', 'Yarış Yedek', expBlobKey)],
      scope: 'usr_e',
      skipDownload: true,
    });
    let releaseZipRead!: () => void;
    const origZipAb = expZip.blob.arrayBuffer.bind(expZip.blob);
    vi.spyOn(expZip.blob, 'arrayBuffer').mockImplementation(
      () =>
        new Promise<ArrayBuffer>((resolve) => {
          releaseZipRead = () => {
            void origZipAb().then(resolve);
          };
        })
    );
    useStudioStore.setState({ actors: [], activeActorId: null, toast: null });
    const importPromise = useStudioStore.getState().importVaultBackup(expZip.blob);
    // Allow dynamic import() of portableVaultArchive to reach arrayBuffer()
    await new Promise((r) => setTimeout(r, 15));
    scopeEpochGuard.advanceAuthScope('usr_f');
    setActiveStorageScope('usr_f');
    useStudioStore.setState({ actors: [], activeActorId: null });
    releaseZipRead();
    const importedCount = await importPromise;
    expect(importedCount).toBe(0);
    expect(useStudioStore.getState().actors).toEqual([]);
    expect(useStudioStore.getState().toast).toBeNull();
    expect(await loadAllActorsForScope('usr_f')).toEqual([]);

    cancelPendingPersistenceTimers();
    useStudioStore.setState({ locale: 'tr', cloudUser: null, actors: [], activeActorId: null, toast: null });
  });
});

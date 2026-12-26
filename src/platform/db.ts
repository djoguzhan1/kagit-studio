import * as idbKv from 'idb-keyval';
import {
  toUserVaultScope,
  type InktropeActor,
  type LocalProjectTombstone,
  type QuarantinedProjectSummary,
  type StorageHealthReason,
  type StorageHealthSnapshot,
  type StorageMode,
  type VaultScope,
} from '../types/studio';
import { scopeEpochGuard, StaleScopeEpochError } from './scopeEpochGuard';
import {
  collectActorBlobKeys,
  partitionAndSanitizeActors,
  sanitizeAndNormalizeActor,
  sanitizeBlobKeyOrNull,
  type QuarantinedActorRecord,
} from './actorSchemaValidator';
import {
  ALL_LEGACY_AND_DEAD_WEB_KEYS,
  CANONICAL_SEAL_MIGRATED_KEY,
  CANONICAL_SESSION_SEAL_KEY,
  CANONICAL_UI_PREFS_KEY,
  getCanonicalIdbKeysForScope,
  migrateLegacyIdbKeysForScope,
  migrateLegacyWebStorageOnce,
} from './legacyStorageMigration';
import type { TranslationKey } from '../i18n/translations';

/** Keeps the recovery toast translation key live across static dead-key checks. */
export const STORAGE_RECOVERED_TOAST_I18N_KEY: TranslationKey = 'storageRecoveredToast';

const SESSION_SECRET_STORAGE_KEYS = [
  CANONICAL_SESSION_SEAL_KEY,
  ...ALL_LEGACY_AND_DEAD_WEB_KEYS,
] as const;

const ALL_LOCAL_PREF_STORAGE_KEYS = [
  CANONICAL_UI_PREFS_KEY,
  CANONICAL_SESSION_SEAL_KEY,
  ...ALL_LEGACY_AND_DEAD_WEB_KEYS,
] as const;

interface ScopeMemoryVault {
  actors: InktropeActor[] | null;
  blobs: Map<string, Blob>;
  deletedBlobKeys: Set<string>;
  tombstones: Map<string, string> | null;
  dirtyTombstones: boolean;
  idbPendingActorIds: Set<string>;
  cloudDirtyActorIds: Set<string>;
  cleanedCloudActorIds: Set<string>;
  cloudDirtyHydratedFromIdb: boolean;
  cloudDirtyNeedsIdbSync: boolean;
  pendingBlobKeys: Set<string>;
  quarantined: Map<string, QuarantinedActorRecord>;
  lastSeenDiskActors: Map<string, string>;
}

let activeScope: VaultScope = 'guest';
let storageMode: StorageMode = 'idb';
let storageReason: StorageHealthReason | null = 'healthy';
let unsavedRamMirrorActive = false;
let persistDirtyGeneration = 0;

const memoryVaultByScope = new Map<VaultScope, ScopeMemoryVault>();
const dirtyBlobsByScope = new Map<VaultScope, Set<string>>();
const activeBlobLeasesByScope = new Map<VaultScope, Set<Set<string>>>();
const scopeWriteChains = new Map<VaultScope, Promise<void>>();
const inFlightDrainByScope = new Map<VaultScope, Promise<boolean>>();
const migratedIdbScopes = new Set<VaultScope>();
const storageHealthListeners = new Set<(snapshot: StorageHealthSnapshot) => void>();

function normalizeScope(raw: VaultScope | null | undefined): VaultScope {
  return toUserVaultScope(raw);
}

function getOrCreateScopeMemoryVault(scope: VaultScope): ScopeMemoryVault {
  const norm = normalizeScope(scope);
  let vault = memoryVaultByScope.get(norm);
  if (!vault) {
    vault = {
      actors: null,
      blobs: new Map(),
      deletedBlobKeys: new Set(),
      tombstones: null,
      dirtyTombstones: false,
      idbPendingActorIds: new Set(),
      cloudDirtyActorIds: new Set(),
      cleanedCloudActorIds: new Set(),
      cloudDirtyHydratedFromIdb: false,
      cloudDirtyNeedsIdbSync: false,
      pendingBlobKeys: new Set(),
      quarantined: new Map(),
      lastSeenDiskActors: new Map(),
    };
    memoryVaultByScope.set(norm, vault);
  }
  return vault;
}

function keySetFor(scope: VaultScope) {
  return getCanonicalIdbKeysForScope(normalizeScope(scope));
}

async function ensureLegacyIdbMigratedForScope(scope: VaultScope): Promise<void> {
  const norm = normalizeScope(scope);
  if (migratedIdbScopes.has(norm)) return;
  const res = await migrateLegacyIdbKeysForScope(
    norm,
    {
      get: (k) => idbKv.get(k),
      set: (k, v) => idbKv.set(k, v),
      del: (k) => idbKv.del(k),
      keys: () => idbKv.keys(),
    },
    (raw) => {
      const part = partitionAndSanitizeActors(raw);
      return { items: part.valid, quarantined: part.quarantined };
    }
  );
  if (res.migratedOk) {
    migratedIdbScopes.add(norm);
  }
}

async function persistCloudDirtyActorsBestEffort(scope: VaultScope): Promise<void> {
  const norm = normalizeScope(scope);
  const genAtStart = persistDirtyGeneration;
  const mem = memoryVaultByScope.get(norm);
  if (!mem) return;
  const dirtyKey = keySetFor(norm).dirtyKey;

  try {
    if (!mem.cloudDirtyHydratedFromIdb) {
      const storedRaw = await idbKv.get<unknown>(dirtyKey);
      if (genAtStart !== persistDirtyGeneration || memoryVaultByScope.get(norm) !== mem) {
        return;
      }
      mem.cloudDirtyHydratedFromIdb = true;
      if (Array.isArray(storedRaw)) {
        for (const rawId of storedRaw) {
          if (typeof rawId !== 'string') continue;
          const id = rawId.trim();
          if (!id || mem.cleanedCloudActorIds.has(id) || mem.tombstones?.has(id)) continue;
          mem.cloudDirtyActorIds.add(id);
        }
      }
    }

    const snapshot = Array.from(mem.cloudDirtyActorIds);
    mem.cloudDirtyNeedsIdbSync = false;
    if (snapshot.length === 0) {
      await idbKv.del(dirtyKey);
    } else {
      await idbKv.set(dirtyKey, snapshot);
    }
  } catch {
    if (genAtStart === persistDirtyGeneration && memoryVaultByScope.get(norm) === mem) {
      mem.cloudDirtyNeedsIdbSync = true;
    }
  }
}

function enqueueScopeWrite<T>(scope: VaultScope, task: () => Promise<T>): Promise<T> {
  const norm = normalizeScope(scope);
  const prev = scopeWriteChains.get(norm) ?? Promise.resolve();
  const run = prev.catch(() => undefined).then(task);
  const tail = run.then(
    () => undefined,
    () => undefined
  );
  scopeWriteChains.set(norm, tail);
  return run;
}

function hasAnyUnsavedMirrorWork(): boolean {
  for (const vault of memoryVaultByScope.values()) {
    if (
      vault.actors !== null ||
      vault.idbPendingActorIds.size > 0 ||
      vault.pendingBlobKeys.size > 0 ||
      vault.deletedBlobKeys.size > 0 ||
      vault.dirtyTombstones
    ) {
      return true;
    }
  }
  return false;
}

function buildStorageHealthSnapshot(scopeOverride?: VaultScope): StorageHealthSnapshot {
  const targetScope = normalizeScope(scopeOverride ?? activeScope);
  const mem = memoryVaultByScope.get(targetScope);
  const anyUnsaved = hasAnyUnsavedMirrorWork();
  const effectiveUnsaved = unsavedRamMirrorActive || anyUnsaved;
  const effectiveMode: StorageMode =
    storageMode === 'memory-fallback' || effectiveUnsaved ? 'memory-fallback' : 'idb';

  return {
    mode: effectiveMode,
    scope: targetScope,
    reason:
      effectiveMode === 'idb'
        ? 'healthy'
        : storageReason && storageReason !== 'healthy'
          ? storageReason
          : 'write-failed',
    dirtyProjectCount: mem?.idbPendingActorIds.size ?? 0,
    pendingBlobCount: mem?.pendingBlobKeys.size ?? 0,
    quarantinedCount: mem?.quarantined.size ?? 0,
    unsavedRamMirrorActive: effectiveUnsaved,
    updatedAt: new Date().toISOString(),
  };
}

function emitStorageHealth(scopeOverride?: VaultScope): StorageHealthSnapshot {
  const snap = buildStorageHealthSnapshot(scopeOverride);
  for (const listener of storageHealthListeners) {
    try {
      listener(snap);
    } catch {
      // Listener errors must never disrupt storage persistence
    }
  }
  return snap;
}

export function getStorageHealth(scope?: VaultScope): StorageHealthSnapshot {
  return buildStorageHealthSnapshot(scope);
}

export function subscribeStorageHealth(
  listener: (snapshot: StorageHealthSnapshot) => void
): () => void {
  storageHealthListeners.add(listener);
  return () => {
    storageHealthListeners.delete(listener);
  };
}

export function getQuarantinedActors(scope?: VaultScope): QuarantinedProjectSummary[] {
  const norm = normalizeScope(scope ?? activeScope);
  const mem = memoryVaultByScope.get(norm);
  if (!mem) return [];
  return Array.from(mem.quarantined.values()).map((rec) => ({
    id: rec.id,
    name: rec.name,
    reason: rec.reason,
    quarantinedAt: rec.quarantinedAt,
    rawBytesLength: rec.rawBytesLength,
  }));
}

export async function loadQuarantineRecords(
  scope?: VaultScope
): Promise<QuarantinedActorRecord[]> {
  const norm = normalizeScope(scope ?? activeScope);
  const mem = getOrCreateScopeMemoryVault(norm);
  if (mem.quarantined.size > 0) {
    return Array.from(mem.quarantined.values());
  }
  try {
    await ensureLegacyIdbMigratedForScope(norm);
    const stored = await idbKv.get<QuarantinedActorRecord[]>(keySetFor(norm).quarantineKey);
    if (Array.isArray(stored)) {
      for (const item of stored) {
        if (item && typeof item.id === 'string') {
          mem.quarantined.set(item.id, item);
        }
      }
      return Array.from(mem.quarantined.values());
    }
  } catch (err) {
    enterMemoryFallback(err, false);
  }
  return [];
}

export async function clearQuarantinedActors(scope?: VaultScope): Promise<void> {
  const norm = normalizeScope(scope ?? activeScope);
  memoryVaultByScope.get(norm)?.quarantined.clear();
  try {
    await idbKv.del(keySetFor(norm).quarantineKey);
  } catch {
    // ignore
  }
  emitStorageHealth(norm);
}

export function markBlobDirty(key: string, scope?: VaultScope): void {
  if (!key) return;
  const norm = normalizeScope(scope ?? activeScope);
  let set = dirtyBlobsByScope.get(norm);
  if (!set) {
    set = new Set();
    dirtyBlobsByScope.set(norm, set);
  }
  set.add(key);
}

export function isBlobDirtyForScope(scope: VaultScope, key: string): boolean {
  if (!key) return false;
  const norm = normalizeScope(scope);
  return (
    (dirtyBlobsByScope.get(norm)?.has(key) ?? false) ||
    (memoryVaultByScope.get(norm)?.pendingBlobKeys.has(key) ?? false)
  );
}

export function markBlobClean(key: string, scope?: VaultScope): void {
  if (!key) return;
  dirtyBlobsByScope.get(normalizeScope(scope ?? activeScope))?.delete(key);
}

export function getDirtyBlobKeysForScope(scope?: VaultScope): string[] {
  const norm = normalizeScope(scope ?? activeScope);
  const out = new Set<string>();
  const dirty = dirtyBlobsByScope.get(norm);
  if (dirty) {
    for (const k of dirty) out.add(k);
  }
  const pending = memoryVaultByScope.get(norm)?.pendingBlobKeys;
  if (pending) {
    for (const k of pending) out.add(k);
  }
  return Array.from(out);
}

export function markActorDirtyInTab(actorId: string, scope?: VaultScope): void {
  const trimmed = typeof actorId === 'string' ? actorId.trim() : '';
  if (!trimmed) return;
  const norm = normalizeScope(scope ?? activeScope);
  const mem = getOrCreateScopeMemoryVault(norm);
  mem.cleanedCloudActorIds.delete(trimmed);
  mem.cloudDirtyActorIds.add(trimmed);
  void persistCloudDirtyActorsBestEffort(norm);
}

export function isActorDirtyLocally(scope: VaultScope, actorId: string): boolean {
  const trimmed = typeof actorId === 'string' ? actorId.trim() : '';
  if (!trimmed) return false;
  return memoryVaultByScope.get(normalizeScope(scope))?.cloudDirtyActorIds.has(trimmed) ?? false;
}

export function markActorsCleanInScope(scope: VaultScope, actorIds?: Iterable<string>): void {
  const norm = normalizeScope(scope);
  const mem = getOrCreateScopeMemoryVault(norm);
  if (!actorIds) {
    mem.cloudDirtyActorIds.clear();
    mem.cleanedCloudActorIds.clear();
    mem.cloudDirtyHydratedFromIdb = true;
    void persistCloudDirtyActorsBestEffort(norm);
    return;
  }
  let changed = false;
  for (const rawId of actorIds) {
    const id = typeof rawId === 'string' ? rawId.trim() : '';
    if (!id) continue;
    mem.cleanedCloudActorIds.add(id);
    if (mem.cloudDirtyActorIds.delete(id)) {
      changed = true;
    }
  }
  if (changed || !mem.cloudDirtyHydratedFromIdb) {
    void persistCloudDirtyActorsBestEffort(norm);
  }
}

export class StorageQuotaError extends Error {
  constructor(
    message = 'Cihaz depolama alanı doldu — eski bir oyuncuyu sil veya yedek arşiv indir.'
  ) {
    super(message);
    this.name = 'StorageQuotaError';
  }
}

function isQuotaError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: string; code?: number; message?: string };
  return (
    e.name === 'QuotaExceededError' ||
    e.name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
    e.code === 22 ||
    e.code === 1014 ||
    /quota/i.test(String(e.message ?? ''))
  );
}

function classifyIdbError(err: unknown): StorageHealthReason {
  if (isQuotaError(err)) return 'quota-exceeded';
  if (err && typeof err === 'object') {
    const e = err as { name?: string; message?: string };
    const name = String(e.name ?? '');
    const msg = String(e.message ?? '');
    if (name === 'SecurityError' || /security|access.*denied|insecure/i.test(msg)) {
      return 'security-restricted';
    }
    if (name === 'ReferenceError' || /indexeddb.*not defined|unavailable/i.test(msg)) {
      return 'idb-unavailable';
    }
    if (
      name === 'VersionError' ||
      name === 'DataError' ||
      name === 'InvalidStateError' ||
      name === 'UnknownError' ||
      /corrupt|backing store|internal error/i.test(msg)
    ) {
      return 'idb-corrupt';
    }
    if (name === 'AbortError') {
      return 'write-failed';
    }
  }
  return 'write-failed';
}

function enterMemoryFallback(err: unknown, hasUnsavedMutation: boolean): StorageHealthReason {
  const reason = classifyIdbError(err);
  storageMode = 'memory-fallback';
  storageReason = reason;
  if (hasUnsavedMutation) {
    unsavedRamMirrorActive = true;
  }
  emitStorageHealth();
  return reason;
}

function safeRemoveWebStorageKeys(keysToRemove: readonly string[], includeLocal: boolean): void {
  try {
    if (typeof sessionStorage !== 'undefined') {
      for (const k of keysToRemove) {
        try {
          sessionStorage.removeItem(k);
        } catch {
          // ignore
        }
      }
    }
  } catch {
    // ignore
  }

  if (!includeLocal) return;
  try {
    if (typeof localStorage !== 'undefined') {
      for (const k of keysToRemove) {
        try {
          localStorage.removeItem(k);
        } catch {
          // ignore
        }
      }
    }
  } catch {
    // ignore
  }
}

function safeSetLocalStorageItem(key: string, value: string): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(key, value);
    }
  } catch {
    // ignore
  }
}

export function setActiveStorageScope(scope: VaultScope): void {
  const next = normalizeScope(scope);
  if (next !== activeScope) {
    clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
    activeScope = next;
    emitStorageHealth(next);
  }
}

export function getActiveStorageScope(): VaultScope {
  return activeScope;
}

export async function clearScopedStorage(scope: VaultScope): Promise<void> {
  const norm = normalizeScope(scope);
  if (norm === 'guest') return;
  if (activeScope === norm) {
    clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  }
  memoryVaultByScope.delete(norm);
  dirtyBlobsByScope.delete(norm);
  activeBlobLeasesByScope.delete(norm);
  migratedIdbScopes.delete(norm);

  const keys = keySetFor(norm);
  try {
    await idbKv.del(keys.itemsKey);
    await idbKv.del(keys.tombstonesKey).catch(() => {});
    await idbKv.del(keys.quarantineKey).catch(() => {});
    await idbKv.del(keys.dirtyKey).catch(() => {});
    const all = await idbKv.keys<string>();
    const toDelete = all.filter((k) => typeof k === 'string' && k.startsWith(keys.blobPrefix));
    await Promise.all(toDelete.map((k) => idbKv.del(k)));
  } catch {
    // ignore
  }
  if (!hasAnyUnsavedMirrorWork()) {
    unsavedRamMirrorActive = false;
  }
  emitStorageHealth();
}

export async function loadGuestActorsOnly(): Promise<InktropeActor[]> {
  return loadAllActorsForScope('guest');
}

export async function loadGuestBlob(key: string): Promise<Blob | null> {
  return loadBlobForScope('guest', key);
}

export async function clearGuestVault(): Promise<void> {
  if (activeScope === 'guest') {
    clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  }
  memoryVaultByScope.delete('guest');
  dirtyBlobsByScope.delete('guest');
  activeBlobLeasesByScope.delete('guest');
  migratedIdbScopes.delete('guest');

  const keys = keySetFor('guest');
  try {
    await idbKv.del(keys.itemsKey);
    await idbKv.del(keys.tombstonesKey).catch(() => {});
    await idbKv.del(keys.quarantineKey).catch(() => {});
    await idbKv.del(keys.dirtyKey).catch(() => {});
    const all = await idbKv.keys<string>();
    const toDelete = all.filter((k) => typeof k === 'string' && k.startsWith(keys.blobPrefix));
    await Promise.all(toDelete.map((k) => idbKv.del(k)));
  } catch {
    // ignore
  }
  if (!hasAnyUnsavedMirrorWork()) {
    unsavedRamMirrorActive = false;
  }
  emitStorageHealth('guest');
}

export async function clearGuestStorageAfterMigration(
  migratedActorIds?: Iterable<string>
): Promise<void> {
  if (!migratedActorIds) {
    await clearGuestVault();
    return;
  }
  const migratedSet = new Set(migratedActorIds);
  if (migratedSet.size === 0) return;
  const currentGuest = await loadAllActorsForScope('guest');
  const remaining = currentGuest.filter((a) => !migratedSet.has(a.id));
  if (remaining.length === 0) {
    await clearGuestVault();
    return;
  }
  markActorsCleanInScope('guest', migratedSet);
  await saveAllActorsForScope('guest', remaining, { replaceExact: true });
  await sweepUnreferencedBlobs(remaining, { scope: 'guest' }).catch(() => 0);
}

export async function requestPersistentStorage(): Promise<boolean> {
  try {
    if (
      typeof navigator !== 'undefined' &&
      navigator.storage &&
      typeof navigator.storage.persist === 'function'
    ) {
      const already =
        typeof navigator.storage.persisted === 'function'
          ? await navigator.storage.persisted()
          : false;
      if (already) return true;
      return await navigator.storage.persist();
    }
  } catch {
    // ignore
  }
  return false;
}

export async function getStorageUsageEstimate(): Promise<{
  usedMb: number;
  quotaMb: number | null;
  persisted: boolean;
}> {
  try {
    const persisted =
      typeof navigator !== 'undefined' &&
      navigator.storage &&
      typeof navigator.storage.persisted === 'function'
        ? await navigator.storage.persisted().catch(() => false)
        : false;
    if (
      typeof navigator !== 'undefined' &&
      navigator.storage &&
      typeof navigator.storage.estimate === 'function'
    ) {
      const est = await navigator.storage.estimate();
      const usedMb = Number(((est.usage ?? 0) / (1024 * 1024)).toFixed(1));
      const quotaMb =
        typeof est.quota === 'number' && est.quota > 0
          ? Math.round(est.quota / (1024 * 1024))
          : null;
      return { usedMb, quotaMb, persisted };
    }
    return { usedMb: 0, quotaMb: null, persisted };
  } catch {
    return { usedMb: 0, quotaMb: null, persisted: false };
  }
}

export async function clearSessionSecretsOnly(opts?: {
  prevScope?: VaultScope;
  nextScope?: VaultScope;
}): Promise<void> {
  const prevScope = normalizeScope(opts?.prevScope ?? activeScope);
  const nextScope = normalizeScope(opts?.nextScope ?? activeScope);
  safeRemoveWebStorageKeys(SESSION_SECRET_STORAGE_KEYS, true);
  clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  await scopeEpochGuard.runSessionPurgeHooks(prevScope, nextScope);
}

/**
 * KVKK / GDPR Right-to-Erasure: permanently clears all locally stored actors, media blobs,
 * RAM mirrors, session seals, dead legacy keys, and UI preferences.
 */
export async function clearAllLocalStudioData(): Promise<void> {
  const prevScope = activeScope;
  clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  memoryVaultByScope.clear();
  dirtyBlobsByScope.clear();
  activeBlobLeasesByScope.clear();
  migratedIdbScopes.clear();
  unsavedRamMirrorActive = false;
  persistDirtyGeneration += 1;

  try {
    await idbKv.clear();
    if (storageMode === 'memory-fallback' && storageReason === 'quota-exceeded') {
      storageMode = 'idb';
      storageReason = 'healthy';
    }
  } catch {
    try {
      const all = await idbKv.keys<string>();
      await Promise.all(all.map((k) => idbKv.del(k)));
    } catch {
      // ignore
    }
  }

  safeRemoveWebStorageKeys(ALL_LOCAL_PREF_STORAGE_KEYS, true);
  safeSetLocalStorageItem(CANONICAL_SEAL_MIGRATED_KEY, '1');

  activeScope = 'guest';
  emitStorageHealth('guest');
  await scopeEpochGuard.runSessionPurgeHooks(prevScope, 'guest');
}

function normalizeTombstoneList(raw: unknown): Map<string, string> {
  const map = new Map<string, string>();
  if (!raw) return map;
  if (raw instanceof Map) {
    for (const [k, v] of raw.entries()) {
      if (typeof k === 'string' && k.trim() && typeof v === 'string') {
        map.set(k.trim(), v);
      }
    }
    return map;
  }
  if (Array.isArray(raw)) {
    for (const item of raw) {
      if (!item || typeof item !== 'object') continue;
      const rec = item as { id?: unknown; deletedAt?: unknown };
      if (typeof rec.id === 'string' && rec.id.trim()) {
        map.set(
          rec.id.trim(),
          typeof rec.deletedAt === 'string' && rec.deletedAt
            ? rec.deletedAt
            : new Date().toISOString()
        );
      }
    }
    return map;
  }
  if (typeof raw === 'object') {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (k === '__proto__' || k === 'constructor' || k === 'prototype') continue;
      if (typeof v === 'string') {
        map.set(k, v);
      }
    }
  }
  return map;
}

const MAX_LOCAL_TOMBSTONES = 500;

function serializeTombstoneMap(map: Map<string, string>): LocalProjectTombstone[] {
  const list: LocalProjectTombstone[] = [];
  for (const [id, deletedAt] of map.entries()) {
    list.push({ id, deletedAt });
  }
  if (list.length > MAX_LOCAL_TOMBSTONES) {
    list.sort((a, b) => (Date.parse(a.deletedAt) || 0) - (Date.parse(b.deletedAt) || 0));
    return list.slice(list.length - MAX_LOCAL_TOMBSTONES);
  }
  return list;
}

export async function loadLocalTombstones(scope?: VaultScope): Promise<LocalProjectTombstone[]> {
  const norm = normalizeScope(scope ?? activeScope);
  const mem = getOrCreateScopeMemoryVault(norm);
  if (mem.tombstones !== null) {
    return serializeTombstoneMap(mem.tombstones);
  }
  try {
    await ensureLegacyIdbMigratedForScope(norm);
    const stored = await idbKv.get<LocalProjectTombstone[]>(keySetFor(norm).tombstonesKey);
    const parsed = normalizeTombstoneList(stored);
    if (stored !== undefined) {
      mem.tombstones = parsed;
    }
    return serializeTombstoneMap(parsed);
  } catch (err) {
    enterMemoryFallback(err, false);
    if (!mem.tombstones) mem.tombstones = new Map();
    return serializeTombstoneMap(mem.tombstones);
  }
}

export async function saveLocalTombstones(
  scope: VaultScope,
  list: LocalProjectTombstone[] | Map<string, string>
): Promise<void> {
  const norm = normalizeScope(scope);
  const mem = getOrCreateScopeMemoryVault(norm);
  const map = normalizeTombstoneList(list);
  mem.tombstones = map;

  let dirtyRemovedByTombstone = false;
  for (const deletedId of map.keys()) {
    mem.idbPendingActorIds.delete(deletedId);
    mem.cleanedCloudActorIds.add(deletedId);
    if (mem.cloudDirtyActorIds.delete(deletedId)) {
      dirtyRemovedByTombstone = true;
    }
  }
  if (dirtyRemovedByTombstone) {
    void persistCloudDirtyActorsBestEffort(norm);
  }

  try {
    await idbKv.set(keySetFor(norm).tombstonesKey, serializeTombstoneMap(map));
    mem.dirtyTombstones = false;
    if (unsavedRamMirrorActive || storageMode === 'memory-fallback') {
      void drainRamMirrorToIdb(norm);
    }
  } catch (err) {
    mem.dirtyTombstones = true;
    enterMemoryFallback(err, true);
  }
}

export async function recordLocalTombstone(
  scope: VaultScope,
  actorId: string,
  deletedAt = new Date().toISOString()
): Promise<void> {
  if (!actorId || !actorId.trim()) return;
  const norm = normalizeScope(scope);
  const existing = await loadLocalTombstones(norm);
  const map = normalizeTombstoneList(existing);
  map.set(actorId.trim(), deletedAt);
  await saveLocalTombstones(norm, map);
}

export async function removeLocalTombstone(scope: VaultScope, actorId: string): Promise<void> {
  if (!actorId || !actorId.trim()) return;
  const norm = normalizeScope(scope);
  const existing = await loadLocalTombstones(norm);
  const map = normalizeTombstoneList(existing);
  if (!map.delete(actorId.trim())) return;
  await saveLocalTombstones(norm, map);
}

export async function loadAllActorsForScope(scope: VaultScope): Promise<InktropeActor[]> {
  migrateLegacyWebStorageOnce();
  const norm = normalizeScope(scope);
  const mem = getOrCreateScopeMemoryVault(norm);

  if (mem.actors !== null) {
    return mem.actors.map((a) => ({ ...a }));
  }

  let stored: unknown;
  const keys = keySetFor(norm);
  try {
    await ensureLegacyIdbMigratedForScope(norm);
    stored = await idbKv.get(keys.itemsKey);
  } catch (err) {
    enterMemoryFallback(err, false);
    return [];
  }

  if (!mem.cloudDirtyHydratedFromIdb) {
    try {
      const storedDirty = await idbKv.get<unknown>(keys.dirtyKey);
      mem.cloudDirtyHydratedFromIdb = true;
      if (Array.isArray(storedDirty)) {
        for (const rawId of storedDirty) {
          if (typeof rawId !== 'string') continue;
          const id = rawId.trim();
          if (!id || mem.cleanedCloudActorIds.has(id) || mem.tombstones?.has(id)) continue;
          mem.cloudDirtyActorIds.add(id);
        }
      }
    } catch {
      // Best-effort hydration
    }
  }

  if (mem.quarantined.size === 0) {
    try {
      const persistedQuarantine = await idbKv.get<QuarantinedActorRecord[]>(keys.quarantineKey);
      if (Array.isArray(persistedQuarantine)) {
        for (const item of persistedQuarantine) {
          if (item && typeof item.id === 'string') {
            mem.quarantined.set(item.id, item);
          }
        }
      }
    } catch {
      // Best-effort quarantine hydration
    }
  }

  if (stored === undefined || stored === null) {
    mem.lastSeenDiskActors.clear();
    if (mem.quarantined.size > 0) {
      emitStorageHealth(norm);
    }
    return [];
  }

  const { valid, quarantined } = partitionAndSanitizeActors(stored);
  if (quarantined.length > 0) {
    for (const q of quarantined) {
      mem.quarantined.set(q.id, q);
    }
    try {
      await idbKv.set(keys.quarantineKey, Array.from(mem.quarantined.values()));
    } catch {
      // best-effort quarantine write
    }
    emitStorageHealth(norm);
  } else if (mem.quarantined.size > 0) {
    emitStorageHealth(norm);
  }

  mem.lastSeenDiskActors.clear();
  for (const a of valid) {
    mem.lastSeenDiskActors.set(a.id, a.updatedAt || '');
  }
  return valid;
}

export async function loadAllActors(): Promise<InktropeActor[]> {
  return loadAllActorsForScope(activeScope);
}

export interface SaveActorsOptions {
  vaultGeneration?: number;
  replaceExact?: boolean;
}

function mergeActorsWithDiskBeforeWrite(
  mem: ScopeMemoryVault,
  sanitizedLocal: InktropeActor[],
  diskRaw: unknown,
  replaceExact: boolean
): InktropeActor[] {
  if (replaceExact || diskRaw === undefined || diskRaw === null) {
    if (diskRaw === undefined || diskRaw === null) {
      mem.lastSeenDiskActors.clear();
    }
    return sanitizedLocal;
  }

  const { valid: diskActors } = partitionAndSanitizeActors(diskRaw);
  if (diskActors.length === 0) return sanitizedLocal;

  const tombstoneMap = mem.tombstones;
  const localById = new Map<string, InktropeActor>(sanitizedLocal.map((a) => [a.id, a]));

  const merged: InktropeActor[] = sanitizedLocal.map((la) => {
    const diskMatch = diskActors.find((da) => da.id === la.id);
    if (!diskMatch) return la;
    const lastSeenStamp = mem.lastSeenDiskActors.get(la.id);
    const untouchedInThisTab =
      !mem.idbPendingActorIds.has(la.id) &&
      !mem.cloudDirtyActorIds.has(la.id) &&
      lastSeenStamp !== undefined &&
      la.updatedAt === lastSeenStamp;

    if (untouchedInThisTab) {
      const diskMs = Date.parse(diskMatch.updatedAt || '');
      const localMs = Date.parse(la.updatedAt || '');
      if (Number.isFinite(diskMs) && Number.isFinite(localMs) && diskMs > localMs) {
        return diskMatch;
      }
    }
    return la;
  });

  for (const da of diskActors) {
    if (localById.has(da.id)) continue;
    if (tombstoneMap?.has(da.id)) continue;
    if (mem.lastSeenDiskActors.has(da.id)) continue;
    merged.push(da);
  }

  return merged;
}

export async function saveAllActorsForScope(
  scope: VaultScope,
  actors: InktropeActor[],
  opts?: SaveActorsOptions
): Promise<void> {
  const norm = normalizeScope(scope);
  if (opts?.vaultGeneration !== undefined) {
    const snap = scopeEpochGuard.getSnapshot();
    if (snap.activeScope === norm && opts.vaultGeneration !== snap.vaultGeneration) {
      return;
    }
  }

  return enqueueScopeWrite(norm, async () => {
    if (opts?.vaultGeneration !== undefined) {
      const snap = scopeEpochGuard.getSnapshot();
      if (snap.activeScope === norm && opts.vaultGeneration !== snap.vaultGeneration) {
        return;
      }
    }

    const mem = getOrCreateScopeMemoryVault(norm);
    const keys = keySetFor(norm);
    const sanitizedLocal: InktropeActor[] = [];
    for (const rawActor of actors) {
      const clean = sanitizeAndNormalizeActor(rawActor);
      if (clean) sanitizedLocal.push(clean);
    }

    if (mem.tombstones) {
      let tombstoneRemoved = false;
      for (const a of sanitizedLocal) {
        if (mem.tombstones.delete(a.id)) tombstoneRemoved = true;
      }
      if (tombstoneRemoved) {
        try {
          await idbKv.set(keys.tombstonesKey, serializeTombstoneMap(mem.tombstones));
        } catch {
          mem.dirtyTombstones = true;
        }
      }
    }

    let diskRaw: unknown;
    let diskReadFailed = false;
    try {
      await ensureLegacyIdbMigratedForScope(norm);
      diskRaw = await idbKv.get(keys.itemsKey);
    } catch (err) {
      diskReadFailed = true;
      enterMemoryFallback(err, true);
    }

    const toWrite = diskReadFailed
      ? sanitizedLocal
      : mergeActorsWithDiskBeforeWrite(
          mem,
          sanitizedLocal,
          diskRaw,
          Boolean(opts?.replaceExact)
        );

    const commitIdbSuccess = () => {
      mem.lastSeenDiskActors.clear();
      for (const a of toWrite) {
        mem.lastSeenDiskActors.set(a.id, a.updatedAt || '');
      }
      mem.actors = null;
      mem.idbPendingActorIds.clear();
      if (mem.cloudDirtyNeedsIdbSync) {
        void persistCloudDirtyActorsBestEffort(norm);
      }
      if (unsavedRamMirrorActive || storageMode === 'memory-fallback') {
        void drainRamMirrorToIdb(norm);
      } else {
        emitStorageHealth(norm);
      }
    };

    try {
      await idbKv.set(keys.itemsKey, toWrite);
      commitIdbSuccess();
      return;
    } catch (err) {
      if (isQuotaError(err)) {
        await sweepUnreferencedBlobs(toWrite, {
          scope: norm,
          preservePendingRamBlobs: true,
        }).catch(() => 0);
        try {
          await idbKv.set(keys.itemsKey, toWrite);
          commitIdbSuccess();
          return;
        } catch (retryErr) {
          mem.actors = toWrite.map((a) => ({ ...a }));
          for (const a of toWrite) mem.idbPendingActorIds.add(a.id);
          enterMemoryFallback(retryErr, true);
          return;
        }
      }
      mem.actors = toWrite.map((a) => ({ ...a }));
      for (const a of toWrite) mem.idbPendingActorIds.add(a.id);
      enterMemoryFallback(err, true);
    }
  });
}

export async function saveAllActors(actors: InktropeActor[]): Promise<void> {
  return saveAllActorsForScope(activeScope, actors);
}

export interface SaveBlobOptions {
  skipSweep?: boolean;
  signal?: AbortSignal;
  expectedAuthEpoch?: number;
  markClean?: boolean;
}

export async function saveBlobForExactScope(
  scope: VaultScope,
  blob: Blob,
  existingKey?: string,
  opts?: SaveBlobOptions
): Promise<string> {
  const norm = normalizeScope(scope);
  const assertExpectedEpochOrAbort = (
    rollbackMirroredKey?: string,
    rollbackMem?: ScopeMemoryVault
  ) => {
    if (opts?.expectedAuthEpoch !== undefined) {
      const snap = scopeEpochGuard.getSnapshot();
      if (snap.authEpoch !== opts.expectedAuthEpoch || snap.activeScope !== norm) {
        if (rollbackMirroredKey && rollbackMem) {
          if (rollbackMem.blobs.get(rollbackMirroredKey) === blob) {
            rollbackMem.blobs.delete(rollbackMirroredKey);
            rollbackMem.pendingBlobKeys.delete(rollbackMirroredKey);
          }
          dirtyBlobsByScope.get(norm)?.delete(rollbackMirroredKey);
        }
        throw new StaleScopeEpochError(
          norm,
          opts.expectedAuthEpoch,
          snap.activeScope,
          snap.authEpoch
        );
      }
    }
    if (opts?.signal?.aborted) {
      if (rollbackMirroredKey && rollbackMem) {
        if (rollbackMem.blobs.get(rollbackMirroredKey) === blob) {
          rollbackMem.blobs.delete(rollbackMirroredKey);
          rollbackMem.pendingBlobKeys.delete(rollbackMirroredKey);
        }
        dirtyBlobsByScope.get(norm)?.delete(rollbackMirroredKey);
      }
      throw new DOMException('Blob save aborted', 'AbortError');
    }
  };

  assertExpectedEpochOrAbort();

  const safeExisting = existingKey ? sanitizeBlobKeyOrNull(existingKey) ?? existingKey : undefined;
  const key = safeExisting ?? makeId('blob');
  const fullKey = `${keySetFor(norm).blobPrefix}${key}`;
  const mem = getOrCreateScopeMemoryVault(norm);

  mem.deletedBlobKeys.delete(key);
  mem.blobs.set(key, blob);
  mem.pendingBlobKeys.add(key);

  if (norm === activeScope) {
    evictCacheKey(key);
  }
  if (!opts?.markClean) {
    markBlobDirty(key, norm);
  }

  const finalizeIdbBlobSuccess = async () => {
    if (opts?.expectedAuthEpoch !== undefined) {
      const snap = scopeEpochGuard.getSnapshot();
      if (snap.authEpoch !== opts.expectedAuthEpoch || snap.activeScope !== norm) {
        if (mem.blobs.get(key) === blob) {
          mem.blobs.delete(key);
          mem.pendingBlobKeys.delete(key);
        }
        dirtyBlobsByScope.get(norm)?.delete(key);
        await idbKv.del(fullKey).catch(() => {});
        throw new StaleScopeEpochError(
          norm,
          opts.expectedAuthEpoch,
          snap.activeScope,
          snap.authEpoch
        );
      }
    }
    if (mem.blobs.get(key) === blob) {
      mem.blobs.delete(key);
      mem.pendingBlobKeys.delete(key);
    }
    if (unsavedRamMirrorActive || storageMode === 'memory-fallback') {
      void drainRamMirrorToIdb(norm);
    }
  };

  try {
    assertExpectedEpochOrAbort(key, mem);
    await idbKv.set(fullKey, blob);
    await finalizeIdbBlobSuccess();
    return key;
  } catch (err) {
    if (
      err instanceof StaleScopeEpochError ||
      (err instanceof DOMException && err.name === 'AbortError')
    ) {
      throw err;
    }
    assertExpectedEpochOrAbort(key, mem);
    if (isQuotaError(err) && !opts?.skipSweep) {
      const actors = await loadAllActorsForScope(norm).catch(() => []);
      await sweepUnreferencedBlobs(actors, {
        scope: norm,
        extraProtectedKeys: [key],
        preservePendingRamBlobs: true,
      }).catch(() => 0);
      assertExpectedEpochOrAbort(key, mem);
      try {
        await idbKv.set(fullKey, blob);
        await finalizeIdbBlobSuccess();
        return key;
      } catch (retryErr) {
        if (
          retryErr instanceof StaleScopeEpochError ||
          (retryErr instanceof DOMException && retryErr.name === 'AbortError')
        ) {
          throw retryErr;
        }
        assertExpectedEpochOrAbort(key, mem);
        enterMemoryFallback(retryErr, true);
        return key;
      }
    }
    enterMemoryFallback(err, true);
    return key;
  }
}

export async function saveBlob(blob: Blob, existingKey?: string): Promise<string> {
  return saveBlobForExactScope(activeScope, blob, existingKey);
}

export async function loadBlobForScope(scope: VaultScope, key: string): Promise<Blob | null> {
  if (!key) return null;
  const norm = normalizeScope(scope);
  const mem = memoryVaultByScope.get(norm);
  if (mem?.deletedBlobKeys.has(key)) return null;
  const mirrored = mem?.blobs.get(key);
  if (mirrored) return mirrored;

  try {
    await ensureLegacyIdbMigratedForScope(norm);
    const blob = await idbKv.get<Blob>(`${keySetFor(norm).blobPrefix}${key}`);
    return blob ?? null;
  } catch (err) {
    enterMemoryFallback(err, false);
    return null;
  }
}

export async function loadBlob(key: string): Promise<Blob | null> {
  return loadBlobForScope(activeScope, key);
}

export async function deleteBlobInExactScope(scope: VaultScope, key: string): Promise<void> {
  if (!key) return;
  const norm = normalizeScope(scope);
  if (norm === activeScope) {
    evictCacheKey(key);
  }
  const mem = getOrCreateScopeMemoryVault(norm);
  mem.blobs.delete(key);
  mem.pendingBlobKeys.delete(key);
  dirtyBlobsByScope.get(norm)?.delete(key);

  try {
    await idbKv.del(`${keySetFor(norm).blobPrefix}${key}`);
    mem.deletedBlobKeys.delete(key);
  } catch (err) {
    mem.deletedBlobKeys.add(key);
    enterMemoryFallback(err, true);
  }
}

export async function drainRamMirrorToIdb(scope?: VaultScope): Promise<boolean> {
  const scopesToDrain: VaultScope[] = scope
    ? [normalizeScope(scope)]
    : Array.from(
        new Set<VaultScope>([activeScope, ...Array.from(memoryVaultByScope.keys())])
      );

  let allSucceeded = true;
  for (const targetScope of scopesToDrain) {
    let flight = inFlightDrainByScope.get(targetScope);
    if (!flight) {
      flight = (async (): Promise<boolean> => {
        const mem = memoryVaultByScope.get(targetScope);
        if (!mem) return true;
        const keys = keySetFor(targetScope);

        try {
          for (const delKey of Array.from(mem.deletedBlobKeys)) {
            await idbKv.del(`${keys.blobPrefix}${delKey}`);
            mem.deletedBlobKeys.delete(delKey);
          }

          for (const blobKey of Array.from(mem.pendingBlobKeys)) {
            const blob = mem.blobs.get(blobKey);
            if (!blob) {
              mem.pendingBlobKeys.delete(blobKey);
              continue;
            }
            await idbKv.set(`${keys.blobPrefix}${blobKey}`, blob);
            if (mem.blobs.get(blobKey) === blob) {
              mem.blobs.delete(blobKey);
              mem.pendingBlobKeys.delete(blobKey);
            }
          }

          if (mem.dirtyTombstones && mem.tombstones) {
            await idbKv.set(keys.tombstonesKey, serializeTombstoneMap(mem.tombstones));
            mem.dirtyTombstones = false;
          }

          if (mem.actors !== null) {
            const snapshotToFlush = mem.actors;
            await idbKv.set(keys.itemsKey, snapshotToFlush);
            mem.lastSeenDiskActors.clear();
            for (const a of snapshotToFlush) {
              mem.lastSeenDiskActors.set(a.id, a.updatedAt || '');
            }
            if (mem.actors === snapshotToFlush) {
              mem.actors = null;
              mem.idbPendingActorIds.clear();
            }
          } else {
            await idbKv.get(keys.itemsKey);
          }

          if (mem.cloudDirtyNeedsIdbSync) {
            await persistCloudDirtyActorsBestEffort(targetScope);
          }

          return (
            mem.pendingBlobKeys.size === 0 &&
            mem.actors === null &&
            mem.idbPendingActorIds.size === 0 &&
            mem.deletedBlobKeys.size === 0 &&
            !mem.dirtyTombstones
          );
        } catch (err) {
          enterMemoryFallback(err, hasAnyUnsavedMirrorWork());
          return false;
        }
      })().finally(() => {
        inFlightDrainByScope.delete(targetScope);
      });
      inFlightDrainByScope.set(targetScope, flight);
    }

    const ok = await flight;
    if (!ok) allSucceeded = false;
  }

  if (allSucceeded && !hasAnyUnsavedMirrorWork()) {
    unsavedRamMirrorActive = false;
    storageMode = 'idb';
    storageReason = 'healthy';
    emitStorageHealth(scope);
    return true;
  }

  emitStorageHealth(scope);
  return false;
}

export interface TransientBlobLeaseContext {
  readonly scope: VaultScope;
  saveLeasedBlob: (blob: Blob, existingKey?: string) => Promise<string>;
  pinExistingKey: (key: string) => void;
  commit: () => void;
}

function registerScopeBlobLeaseSet(scope: VaultScope, leaseSet: Set<string>): () => void {
  const norm = normalizeScope(scope);
  let bucket = activeBlobLeasesByScope.get(norm);
  if (!bucket) {
    bucket = new Set();
    activeBlobLeasesByScope.set(norm, bucket);
  }
  bucket.add(leaseSet);
  return () => {
    bucket?.delete(leaseSet);
    if (bucket && bucket.size === 0) {
      activeBlobLeasesByScope.delete(norm);
    }
  };
}

function getActivelyLeasedBlobKeys(scope: VaultScope): Set<string> {
  const out = new Set<string>();
  const bucket = activeBlobLeasesByScope.get(normalizeScope(scope));
  if (!bucket) return out;
  for (const leaseSet of bucket) {
    for (const k of leaseSet) out.add(k);
  }
  return out;
}

async function doesBlobExistInExactScope(scope: VaultScope, key: string): Promise<boolean> {
  const norm = normalizeScope(scope);
  const mem = memoryVaultByScope.get(norm);
  if (mem?.deletedBlobKeys.has(key)) return false;
  if (mem?.blobs.has(key)) return true;
  try {
    const existing = await idbKv.get(`${keySetFor(norm).blobPrefix}${key}`);
    return existing !== undefined && existing !== null;
  } catch {
    return false;
  }
}

export async function withTransientBlobLease<T>(
  fn: (ctx: TransientBlobLeaseContext) => Promise<T>,
  opts?: { scope?: VaultScope; rollbackOnError?: boolean }
): Promise<T> {
  const exactScope = normalizeScope(opts?.scope ?? activeScope);
  const leasedKeys = new Set<string>();
  const newlyCreatedKeys = new Set<string>();
  const releaseBucket = registerScopeBlobLeaseSet(exactScope, leasedKeys);
  let committed = false;

  const saveLeasedBlob = async (blob: Blob, existingKey?: string): Promise<string> => {
    const safeExisting = existingKey ? sanitizeBlobKeyOrNull(existingKey) ?? existingKey : undefined;
    let isBrandNewKey = !safeExisting;
    const targetKey = safeExisting ?? makeId('blob');

    if (safeExisting && !leasedKeys.has(safeExisting)) {
      const existedBefore = await doesBlobExistInExactScope(exactScope, safeExisting);
      if (!existedBefore) isBrandNewKey = true;
    }

    leasedKeys.add(targetKey);
    if (isBrandNewKey) newlyCreatedKeys.add(targetKey);

    return saveBlobForExactScope(exactScope, blob, targetKey, { skipSweep: true });
  };

  const ctx: TransientBlobLeaseContext = {
    scope: exactScope,
    saveLeasedBlob,
    pinExistingKey: (key: string) => {
      if (key) leasedKeys.add(key);
    },
    commit: () => {
      committed = true;
    },
  };

  try {
    return await fn(ctx);
  } catch (err) {
    if (!committed && opts?.rollbackOnError !== false && newlyCreatedKeys.size > 0) {
      await Promise.all(
        Array.from(newlyCreatedKeys).map((k) =>
          deleteBlobInExactScope(exactScope, k).catch(() => undefined)
        )
      );
    }
    throw err;
  } finally {
    releaseBucket();
  }
}

const MAX_OBJECT_URLS = 64;
const objectUrlLRU = new Map<string, string>();

export function makeId(prefix = 'id'): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

export function evictCacheKey(key: string): void {
  const existingUrl = objectUrlLRU.get(key);
  if (existingUrl) {
    try {
      URL.revokeObjectURL(existingUrl);
    } catch {
      // ignore
    }
    objectUrlLRU.delete(key);
  }
}

export function clearAllMediaCaches(_opts?: { forceUnlinkPinnedFromLru?: boolean }): void {
  for (const url of objectUrlLRU.values()) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
  }
  objectUrlLRU.clear();
}

export async function getBlobObjectUrl(key: string | null | undefined): Promise<string | null> {
  if (!key) return null;
  const startScope = activeScope;
  const cached = objectUrlLRU.get(key);
  if (cached) {
    objectUrlLRU.delete(key);
    objectUrlLRU.set(key, cached);
    return cached;
  }
  const blob = await loadBlobForScope(startScope, key);
  if (!blob || activeScope !== startScope) return null;
  const afterAwaitCached = objectUrlLRU.get(key);
  if (afterAwaitCached) return afterAwaitCached;

  const url = URL.createObjectURL(blob);
  objectUrlLRU.set(key, url);
  while (objectUrlLRU.size > MAX_OBJECT_URLS) {
    const oldestKey = objectUrlLRU.keys().next().value;
    if (!oldestKey) break;
    const oldUrl = objectUrlLRU.get(oldestKey);
    if (oldUrl) {
      try {
        URL.revokeObjectURL(oldUrl);
      } catch {
        // ignore
      }
    }
    objectUrlLRU.delete(oldestKey);
  }
  return url;
}

export function collectAllReferencedBlobKeys(actors: InktropeActor[]): Set<string> {
  const refs = new Set<string>();
  for (const actor of actors) {
    collectActorBlobKeys(actor, refs);
  }
  return refs;
}

export interface SweepUnreferencedBlobsOptions {
  scope?: VaultScope;
  extraProtectedKeys?: Iterable<string | null | undefined>;
  preservePendingRamBlobs?: boolean;
}

export async function sweepUnreferencedBlobs(
  actors: InktropeActor[],
  opts?: SweepUnreferencedBlobsOptions
): Promise<number> {
  const targetScope = normalizeScope(opts?.scope ?? activeScope);
  const protectedKeys = collectAllReferencedBlobKeys(actors);

  if (opts?.extraProtectedKeys) {
    for (const extra of opts.extraProtectedKeys) {
      if (typeof extra === 'string' && extra.trim()) {
        protectedKeys.add(extra.trim());
      }
    }
  }

  for (const leased of getActivelyLeasedBlobKeys(targetScope)) {
    protectedKeys.add(leased);
  }

  const mem = memoryVaultByScope.get(targetScope);
  if (mem) {
    for (const qRec of mem.quarantined.values()) {
      for (const qKey of qRec.extractedBlobKeys) {
        protectedKeys.add(qKey);
      }
    }
    if (opts?.preservePendingRamBlobs) {
      for (const pendingKey of mem.pendingBlobKeys) {
        protectedKeys.add(pendingKey);
      }
    }
  }

  if (!mem || mem.quarantined.size === 0) {
    try {
      const persistedQuarantine = await idbKv.get<QuarantinedActorRecord[]>(
        keySetFor(targetScope).quarantineKey
      );
      if (Array.isArray(persistedQuarantine)) {
        const targetMem = getOrCreateScopeMemoryVault(targetScope);
        for (const qRec of persistedQuarantine) {
          if (qRec && typeof qRec.id === 'string') {
            targetMem.quarantined.set(qRec.id, qRec);
          }
          if (Array.isArray(qRec?.extractedBlobKeys)) {
            for (const qKey of qRec.extractedBlobKeys) {
              if (typeof qKey === 'string' && qKey.trim()) {
                protectedKeys.add(qKey.trim());
              }
            }
          }
        }
      }
    } catch {
      // Best-effort quarantine protection load; IDB sweep below will report errors
    }
  }

  const removedIds = new Set<string>();

  if (mem && !opts?.preservePendingRamBlobs) {
    for (const blobId of Array.from(mem.blobs.keys())) {
      if (!protectedKeys.has(blobId)) {
        mem.blobs.delete(blobId);
        mem.pendingBlobKeys.delete(blobId);
        dirtyBlobsByScope.get(targetScope)?.delete(blobId);
        if (targetScope === activeScope) evictCacheKey(blobId);
        removedIds.add(blobId);
      }
    }
  }

  const prefix = keySetFor(targetScope).blobPrefix;
  try {
    const allKeys = await idbKv.keys<string>();
    for (const k of allKeys) {
      if (typeof k !== 'string' || !k.startsWith(prefix)) continue;
      const blobId = k.slice(prefix.length);
      if (!protectedKeys.has(blobId)) {
        if (targetScope === activeScope) evictCacheKey(blobId);
        dirtyBlobsByScope.get(targetScope)?.delete(blobId);
        try {
          await idbKv.del(k);
        } catch (delErr) {
          getOrCreateScopeMemoryVault(targetScope).deletedBlobKeys.add(blobId);
          enterMemoryFallback(delErr, true);
        }
        removedIds.add(blobId);
      }
    }
  } catch (err) {
    enterMemoryFallback(err, false);
  }

  return removedIds.size;
}

/** Test-only reset helper clearing internal vault caches without touching unrelated globals. */
export function resetDbStateForTests(): void {
  clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  memoryVaultByScope.clear();
  dirtyBlobsByScope.clear();
  activeBlobLeasesByScope.clear();
  scopeWriteChains.clear();
  inFlightDrainByScope.clear();
  migratedIdbScopes.clear();
  activeScope = 'guest';
  storageMode = 'idb';
  storageReason = 'healthy';
  unsavedRamMirrorActive = false;
  persistDirtyGeneration += 1;
}

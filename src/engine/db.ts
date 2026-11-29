import * as idbKv from 'idb-keyval';
import {
  toUserVaultScope,
  type LocalProjectTombstone,
  type QuarantinedProjectSummary,
  type StorageHealthReason,
  type StorageHealthSnapshot,
  type StorageMode,
  type StudioProject,
  type VaultScope,
} from '../types/studio';
import { scopeEpochGuard, StaleScopeEpochError } from './scopeEpochGuard';
import {
  collectMasterRigBlobKeys,
  partitionAndSanitizeProjects,
  sanitizeAndNormalizeProject,
  sanitizeBlobKeyOrNull,
  type QuarantinedProjectRecord,
} from './projectSchemaValidator';
import type { TranslationKey } from '../i18n/translations';

/** Keeps the recovery toast translation key live across static dead-key checks (`f1_02`). */
export const STORAGE_RECOVERED_TOAST_I18N_KEY: TranslationKey = 'storageRecoveredToast';

const GUEST_PROJECTS_KEY = 'kagit:projects:v1';
const GUEST_BLOB_PREFIX = 'kagit:blob:';
const GUEST_TOMBSTONES_KEY = 'kagit:tombstones:v1';
const GUEST_QUARANTINE_KEY = 'kagit:quarantine:v1';
const GUEST_DIRTY_PROJECTS_KEY = 'kagit:v1:guest:dirty-projects';

const SESSION_SECRET_STORAGE_KEYS = [
  'inktrope:byok-gemini-key',
  'kagit:cloud-gpu-url:v1',
  'kagit:session-seal:v1',
] as const;

const ALL_LOCAL_PREF_STORAGE_KEYS = [
  'kagit:ui-prefs:v1',
  'kagit:prefs:v1',
  'kagit:tour-progress:v1',
  'kagit:perf-pref:v1',
  'kagit:cloud-gpu-url:v1',
  'inktrope:byok-gemini-key',
  'kagit:session-seal:v1',
] as const;

interface ScopeMemoryVault {
  projects: StudioProject[] | null;
  blobs: Map<string, Blob>;
  deletedBlobKeys: Set<string>;
  tombstones: Map<string, string> | null;
  dirtyTombstones: boolean;
  /** Projects waiting in the RAM mirror (`projects !== null`) to be flushed to local IndexedDB */
  idbPendingProjectIds: Set<string>;
  /** Projects modified locally in this scope and NOT yet synced/confirmed clean with cloud (`DBT-RT1-01`) */
  cloudDirtyProjectIds: Set<string>;
  /** Projects explicitly cleaned/tombstoned in this tab so async IDB hydration cannot resurrect stale flags */
  cleanedCloudProjectIds: Set<string>;
  cloudDirtyHydratedFromIdb: boolean;
  cloudDirtyNeedsIdbSync: boolean;
  pendingBlobKeys: Set<string>;
  quarantined: Map<string, QuarantinedProjectRecord>;
  lastSeenDiskProjects: Map<string, string>;
}

let activeScope: VaultScope = 'guest';
let storageMode: StorageMode = 'idb';
let storageReason: StorageHealthReason | null = 'healthy';
let unsavedRamMirrorActive = false;

const memoryVaultByScope = new Map<VaultScope, ScopeMemoryVault>();
const dirtyBlobsByScope = new Map<VaultScope, Set<string>>();
const activeBlobLeasesByScope = new Map<VaultScope, Set<Set<string>>>();
const scopeWriteChains = new Map<VaultScope, Promise<void>>();
const inFlightDrainByScope = new Map<VaultScope, Promise<boolean>>();
const storageHealthListeners = new Set<(snapshot: StorageHealthSnapshot) => void>();

function normalizeScope(raw: VaultScope | null | undefined): VaultScope {
  return toUserVaultScope(raw);
}

let persistDirtyGeneration = 0;

function getOrCreateScopeMemoryVault(scope: VaultScope): ScopeMemoryVault {
  const norm = normalizeScope(scope);
  let vault = memoryVaultByScope.get(norm);
  if (!vault) {
    vault = {
      projects: null,
      blobs: new Map(),
      deletedBlobKeys: new Set(),
      tombstones: null,
      dirtyTombstones: false,
      idbPendingProjectIds: new Set(),
      cloudDirtyProjectIds: new Set(),
      cleanedCloudProjectIds: new Set(),
      cloudDirtyHydratedFromIdb: false,
      cloudDirtyNeedsIdbSync: false,
      pendingBlobKeys: new Set(),
      quarantined: new Map(),
      lastSeenDiskProjects: new Map(),
    };
    memoryVaultByScope.set(norm, vault);
  }
  return vault;
}

function projectsKeyFor(scope: VaultScope): string {
  const norm = normalizeScope(scope);
  return norm === 'guest' ? GUEST_PROJECTS_KEY : `kagit:u:${norm}:projects:v1`;
}

function blobPrefixFor(scope: VaultScope): string {
  const norm = normalizeScope(scope);
  return norm === 'guest' ? GUEST_BLOB_PREFIX : `kagit:u:${norm}:blob:`;
}

function tombstonesKeyFor(scope: VaultScope): string {
  const norm = normalizeScope(scope);
  return norm === 'guest' ? GUEST_TOMBSTONES_KEY : `kagit:u:${norm}:tombstones:v1`;
}

function quarantineKeyFor(scope: VaultScope): string {
  const norm = normalizeScope(scope);
  return norm === 'guest' ? GUEST_QUARANTINE_KEY : `kagit:u:${norm}:quarantine:v1`;
}

function dirtyProjectsKeyFor(scope: VaultScope): string {
  const norm = normalizeScope(scope);
  return norm === 'guest' ? GUEST_DIRTY_PROJECTS_KEY : `kagit:v1:${norm}:dirty-projects`;
}

async function persistCloudDirtyProjectsBestEffort(scope: VaultScope): Promise<void> {
  const norm = normalizeScope(scope);
  const genAtStart = persistDirtyGeneration;
  const mem = memoryVaultByScope.get(norm);
  if (!mem) return;

  try {
    if (!mem.cloudDirtyHydratedFromIdb) {
      const storedRaw = await idbKv.get<unknown>(dirtyProjectsKeyFor(norm));
      if (genAtStart !== persistDirtyGeneration || memoryVaultByScope.get(norm) !== mem) {
        return;
      }
      mem.cloudDirtyHydratedFromIdb = true;
      if (Array.isArray(storedRaw)) {
        for (const rawId of storedRaw) {
          if (typeof rawId !== 'string') continue;
          const id = rawId.trim();
          if (!id || mem.cleanedCloudProjectIds.has(id) || mem.tombstones?.has(id)) continue;
          mem.cloudDirtyProjectIds.add(id);
        }
      }
    }

    const snapshot = Array.from(mem.cloudDirtyProjectIds);
    mem.cloudDirtyNeedsIdbSync = false;
    if (snapshot.length === 0) {
      await idbKv.del(dirtyProjectsKeyFor(norm));
    } else {
      await idbKv.set(dirtyProjectsKeyFor(norm), snapshot);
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
      vault.projects !== null ||
      vault.idbPendingProjectIds.size > 0 ||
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
    dirtyProjectCount: mem?.idbPendingProjectIds.size ?? 0,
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

export function getQuarantinedProjects(scope?: VaultScope): QuarantinedProjectSummary[] {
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

export async function loadQuarantineRecords(scope?: VaultScope): Promise<QuarantinedProjectRecord[]> {
  const norm = normalizeScope(scope ?? activeScope);
  const mem = getOrCreateScopeMemoryVault(norm);
  if (mem.quarantined.size > 0) {
    return Array.from(mem.quarantined.values());
  }
  try {
    const stored = await idbKv.get<QuarantinedProjectRecord[]>(quarantineKeyFor(norm));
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

export async function clearQuarantinedProjects(scope?: VaultScope): Promise<void> {
  const norm = normalizeScope(scope ?? activeScope);
  const mem = memoryVaultByScope.get(norm);
  mem?.quarantined.clear();
  try {
    await idbKv.del(quarantineKeyFor(norm));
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

export function isBlobDirty(key: string, scope?: VaultScope): boolean {
  return isBlobDirtyForScope(scope ?? activeScope, key);
}

export function markBlobClean(key: string, scope?: VaultScope): void {
  if (!key) return;
  const norm = normalizeScope(scope ?? activeScope);
  dirtyBlobsByScope.get(norm)?.delete(key);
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

export function markProjectDirtyInTab(projectId: string, scope?: VaultScope): void {
  const trimmed = typeof projectId === 'string' ? projectId.trim() : '';
  if (!trimmed) return;
  const norm = normalizeScope(scope ?? activeScope);
  const mem = getOrCreateScopeMemoryVault(norm);
  mem.cleanedCloudProjectIds.delete(trimmed);
  mem.cloudDirtyProjectIds.add(trimmed);
  void persistCloudDirtyProjectsBestEffort(norm);
}

export function isProjectDirtyLocally(scope: VaultScope, projectId: string): boolean {
  const trimmed = typeof projectId === 'string' ? projectId.trim() : '';
  if (!trimmed) return false;
  const mem = memoryVaultByScope.get(normalizeScope(scope));
  return mem?.cloudDirtyProjectIds.has(trimmed) ?? false;
}

export function markProjectsCleanInScope(
  scope: VaultScope,
  projectIds?: Iterable<string>
): void {
  const norm = normalizeScope(scope);
  const mem = getOrCreateScopeMemoryVault(norm);
  if (!projectIds) {
    mem.cloudDirtyProjectIds.clear();
    mem.cleanedCloudProjectIds.clear();
    mem.cloudDirtyHydratedFromIdb = true;
    void persistCloudDirtyProjectsBestEffort(norm);
    return;
  }
  let changed = false;
  for (const rawId of projectIds) {
    const id = typeof rawId === 'string' ? rawId.trim() : '';
    if (!id) continue;
    mem.cleanedCloudProjectIds.add(id);
    if (mem.cloudDirtyProjectIds.delete(id)) {
      changed = true;
    }
  }
  if (changed || !mem.cloudDirtyHydratedFromIdb) {
    void persistCloudDirtyProjectsBestEffort(norm);
  }
}

export class StorageQuotaError extends Error {
  constructor(
    message = 'Cihaz depolama alanı doldu — eski bir defteri sil veya yedek arşiv indir.'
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

async function idbSetManyCompat(entries: [IDBValidKey, unknown][]): Promise<void> {
  if (entries.length === 0) return;
  const maybeSetMany = (
    idbKv as unknown as { setMany?: (pairs: [IDBValidKey, unknown][]) => Promise<void> }
  ).setMany;
  if (typeof maybeSetMany === 'function') {
    await maybeSetMany(entries);
    return;
  }
  await Promise.all(entries.map(([k, v]) => idbKv.set(k, v)));
}

function safeRemoveWebStorageKeys(keysToRemove: readonly string[], includeLocal: boolean): void {
  try {
    if (typeof sessionStorage !== 'undefined') {
      for (const k of keysToRemove) {
        try {
          sessionStorage.removeItem(k);
        } catch {
          // ignore SecurityError
        }
      }
      try {
        sessionStorage.removeItem('kagit:desk-awakened:v3');
      } catch {
        // ignore
      }
    }
  } catch {
    // ignore SecurityError on restricted iframe/storage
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
    // ignore SecurityError / QuotaExceededError
  }
}

/**
 * Switches local storage namespace between `'guest'` and a signed-in user ID.
 * Immediately unlinks & purges all decoded GPU `ImageBitmap`s and `ObjectURL`s so zero textures
 * can ever bleed between two accounts sharing the same browser.
 */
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

/**
 * Permanently wipes a single signed-in user's local IndexedDB & RAM-mirror vault on Sign Out.
 */
export async function clearScopedStorage(scope: VaultScope): Promise<void> {
  const norm = normalizeScope(scope);
  if (norm === 'guest') return;
  if (activeScope === norm) {
    clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  }
  memoryVaultByScope.delete(norm);
  dirtyBlobsByScope.delete(norm);
  activeBlobLeasesByScope.delete(norm);

  const pKey = projectsKeyFor(norm);
  const tKey = tombstonesKeyFor(norm);
  const qKey = quarantineKeyFor(norm);
  const dKey = dirtyProjectsKeyFor(norm);
  const bPrefix = blobPrefixFor(norm);
  try {
    await idbKv.del(pKey);
    await idbKv.del(tKey).catch(() => {});
    await idbKv.del(qKey).catch(() => {});
    await idbKv.del(dKey).catch(() => {});
    const all = await idbKv.keys<string>();
    const toDelete = all.filter((k) => typeof k === 'string' && k.startsWith(bPrefix));
    await Promise.all(toDelete.map((k) => idbKv.del(k)));
  } catch {
    // ignore storage delete failure in restricted environments
  }
  if (!hasAnyUnsavedMirrorWork()) {
    unsavedRamMirrorActive = false;
  }
  emitStorageHealth();
}

/** Dual-mode (`RAM Mirror -> IDB`) peek into guest projects for account migration or inspection */
export async function loadGuestProjectsOnly(): Promise<StudioProject[]> {
  return loadAllProjectsForScope('guest');
}

/** Alias of `loadGuestProjectsOnly` matching F2-06 dual-mode guest vault contract */
export async function loadGuestProjects(): Promise<StudioProject[]> {
  return loadAllProjectsForScope('guest');
}

export async function loadGuestBlob(key: string): Promise<Blob | null> {
  return loadBlobForScope('guest', key);
}

/** Wipes the local `'guest'` vault (both RAM mirror and IndexedDB) cleanly after migration or reset */
export async function clearGuestVault(): Promise<void> {
  if (activeScope === 'guest') {
    clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  }
  memoryVaultByScope.delete('guest');
  dirtyBlobsByScope.delete('guest');
  activeBlobLeasesByScope.delete('guest');

  try {
    await idbKv.del(GUEST_PROJECTS_KEY);
    await idbKv.del(GUEST_TOMBSTONES_KEY).catch(() => {});
    await idbKv.del(GUEST_QUARANTINE_KEY).catch(() => {});
    await idbKv.del(GUEST_DIRTY_PROJECTS_KEY).catch(() => {});
    const all = await idbKv.keys<string>();
    const toDelete = all.filter((k) => typeof k === 'string' && k.startsWith(GUEST_BLOB_PREFIX));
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
  migratedProjectIds?: Iterable<string>
): Promise<void> {
  if (!migratedProjectIds) {
    await clearGuestVault();
    return;
  }
  const migratedSet = new Set(migratedProjectIds);
  if (migratedSet.size === 0) return;
  const currentGuest = await loadAllProjectsForScope('guest');
  const remaining = currentGuest.filter((p) => !migratedSet.has(p.id));
  if (remaining.length === 0) {
    await clearGuestVault();
    return;
  }
  markProjectsCleanInScope('guest', migratedSet);
  await saveAllProjectsForScope('guest', remaining, { replaceExact: true });
  await sweepUnreferencedBlobs(remaining, { scope: 'guest' }).catch(() => 0);
}

/** Requests persistent browser storage so iOS/Android/Chrome won't evict user notebooks after 7 days */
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
    // ignore unsupported environments
  }
  return false;
}

/** Reports human-readable local storage usage (MB) for the Legal/Storage Transparency panel */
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

/**
 * Wipes BYOK API keys, custom GPU endpoint secrets, and session seal from BOTH `sessionStorage`
 * and `localStorage` (`U2-04`), unlinks GPU/ObjectURL caches, and triggers all registered
 * `scopeEpochGuard` session purge hooks (`VETO-S2-12`).
 */
export async function clearSessionSecretsOnly(opts?: {
  prevScope?: VaultScope;
  nextScope?: VaultScope;
}): Promise<void> {
  const prevScope = normalizeScope(opts?.prevScope ?? activeScope);
  const nextScope = normalizeScope(opts?.nextScope ?? activeScope);
  safeRemoveWebStorageKeys(SESSION_SECRET_STORAGE_KEYS, true);
  disposeAllKeyedBitmapLeaseBags();
  clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  await scopeEpochGuard.runSessionPurgeHooks(prevScope, nextScope);
}

/**
 * KVKK / GDPR Right-to-Erasure: permanently clears all locally stored projects, media blobs,
 * RAM mirrors, BYOK secrets (across BOTH `sessionStorage` and `localStorage`), and preferences.
 */
export async function clearAllLocalStudioData(): Promise<void> {
  const prevScope = activeScope;
  disposeAllKeyedBitmapLeaseBags();
  clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });

  memoryVaultByScope.clear();
  dirtyBlobsByScope.clear();
  activeBlobLeasesByScope.clear();
  unsavedRamMirrorActive = false;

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
  // VETO-S1-03 & VETO-S2-10: Re-stamp migration seal as final step so bootstrap stays in clean guest mode
  safeSetLocalStorageItem('kagit:seal-migrated:v1', '1');

  activeScope = 'guest';
  emitStorageHealth('guest');
  await scopeEpochGuard.runSessionPurgeHooks(prevScope, 'guest');
}

/**
 * Local Project Tombstones (`VETO-S2-04` & `VETO-S1-02`)
 */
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
          typeof rec.deletedAt === 'string' && rec.deletedAt ? rec.deletedAt : new Date().toISOString()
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
    const stored = await idbKv.get<LocalProjectTombstone[]>(tombstonesKeyFor(norm));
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
    mem.idbPendingProjectIds.delete(deletedId);
    mem.cleanedCloudProjectIds.add(deletedId);
    if (mem.cloudDirtyProjectIds.delete(deletedId)) {
      dirtyRemovedByTombstone = true;
    }
  }
  if (dirtyRemovedByTombstone) {
    void persistCloudDirtyProjectsBestEffort(norm);
  }
  const serialized = serializeTombstoneMap(map);

  try {
    await idbKv.set(tombstonesKeyFor(norm), serialized);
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
  projectId: string,
  deletedAt = new Date().toISOString()
): Promise<void> {
  if (!projectId || !projectId.trim()) return;
  const norm = normalizeScope(scope);
  const existing = await loadLocalTombstones(norm);
  const map = normalizeTombstoneList(existing);
  map.set(projectId.trim(), deletedAt);
  await saveLocalTombstones(norm, map);
}

export async function removeLocalTombstone(scope: VaultScope, projectId: string): Promise<void> {
  if (!projectId || !projectId.trim()) return;
  const norm = normalizeScope(scope);
  const existing = await loadLocalTombstones(norm);
  const map = normalizeTombstoneList(existing);
  if (!map.delete(projectId.trim())) return;
  await saveLocalTombstones(norm, map);
}

/**
 * Dual-Mode (`RAM Mirror -> IDB`) Project & Blob Drivers (`VETO-S1-01`, `VETO-S1-02`, `VETO-S3-06`)
 */
export async function loadAllProjectsForScope(scope: VaultScope): Promise<StudioProject[]> {
  const norm = normalizeScope(scope);
  const mem = getOrCreateScopeMemoryVault(norm);

  // 1st Priority (`VETO-S1-01`): Unflushed RAM mirror always takes precedence over stale IDB!
  if (mem.projects !== null) {
    return mem.projects.map((p) => ({ ...p }));
  }

  let stored: unknown;
  try {
    stored = await idbKv.get(projectsKeyFor(norm));
  } catch (err) {
    enterMemoryFallback(err, false);
    return [];
  }

  if (!mem.cloudDirtyHydratedFromIdb) {
    try {
      const storedDirty = await idbKv.get<unknown>(dirtyProjectsKeyFor(norm));
      mem.cloudDirtyHydratedFromIdb = true;
      if (Array.isArray(storedDirty)) {
        for (const rawId of storedDirty) {
          if (typeof rawId !== 'string') continue;
          const id = rawId.trim();
          if (!id || mem.cleanedCloudProjectIds.has(id) || mem.tombstones?.has(id)) continue;
          mem.cloudDirtyProjectIds.add(id);
        }
      }
    } catch {
      // Best-effort hydration; RAM `cloudDirtyProjectIds` remains authoritative
    }
  }

  if (stored === undefined || stored === null) {
    mem.lastSeenDiskProjects.clear();
    return [];
  }

  const { valid, quarantined } = partitionAndSanitizeProjects(stored);
  if (quarantined.length > 0) {
    for (const q of quarantined) {
      mem.quarantined.set(q.id, q);
    }
    try {
      await idbKv.set(quarantineKeyFor(norm), Array.from(mem.quarantined.values()));
    } catch {
      // Quarantine persistence is best-effort; in-memory quarantine remains intact
    }
    emitStorageHealth(norm);
  }

  mem.lastSeenDiskProjects.clear();
  for (const p of valid) {
    mem.lastSeenDiskProjects.set(p.id, p.updatedAt || '');
  }
  return valid;
}

export async function loadAllProjects(): Promise<StudioProject[]> {
  return loadAllProjectsForScope(activeScope);
}

export interface SaveProjectsOptions {
  vaultGeneration?: number;
  replaceExact?: boolean;
}

function mergeProjectsWithDiskBeforeWrite(
  mem: ScopeMemoryVault,
  sanitizedLocal: StudioProject[],
  diskRaw: unknown,
  replaceExact: boolean
): StudioProject[] {
  if (replaceExact || diskRaw === undefined || diskRaw === null) {
    if (diskRaw === undefined || diskRaw === null) {
      mem.lastSeenDiskProjects.clear();
    }
    return sanitizedLocal;
  }

  const { valid: diskProjects } = partitionAndSanitizeProjects(diskRaw);
  if (diskProjects.length === 0) {
    return sanitizedLocal;
  }

  const tombstoneMap = mem.tombstones;
  const localById = new Map<string, StudioProject>();
  for (const lp of sanitizedLocal) {
    localById.set(lp.id, lp);
  }

  const merged: StudioProject[] = sanitizedLocal.map((lp) => {
    const diskMatch = diskProjects.find((dp) => dp.id === lp.id);
    if (!diskMatch) return lp;

    const lastSeenStamp = mem.lastSeenDiskProjects.get(lp.id);
    const untouchedInThisTab =
      !mem.idbPendingProjectIds.has(lp.id) &&
      !mem.cloudDirtyProjectIds.has(lp.id) &&
      lastSeenStamp !== undefined &&
      lp.updatedAt === lastSeenStamp;

    if (untouchedInThisTab) {
      const diskMs = Date.parse(diskMatch.updatedAt || '');
      const localMs = Date.parse(lp.updatedAt || '');
      if (Number.isFinite(diskMs) && Number.isFinite(localMs) && diskMs > localMs) {
        return diskMatch;
      }
    }
    return lp;
  });

  // Preserve projects newly created in sibling browser tabs (never seen in this tab & not tombstoned)
  for (const dp of diskProjects) {
    if (localById.has(dp.id)) continue;
    if (tombstoneMap?.has(dp.id)) continue;
    if (mem.lastSeenDiskProjects.has(dp.id)) {
      continue;
    }
    merged.push(dp);
  }

  return merged;
}

export async function saveAllProjectsForScope(
  scope: VaultScope,
  projects: StudioProject[],
  opts?: SaveProjectsOptions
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
    const sanitizedLocal: StudioProject[] = [];
    for (const rawProj of projects) {
      const clean = sanitizeAndNormalizeProject(rawProj);
      if (clean) {
        sanitizedLocal.push(clean);
      }
    }

    if (mem.tombstones) {
      let tombstoneRemoved = false;
      for (const p of sanitizedLocal) {
        if (mem.tombstones.delete(p.id)) {
          tombstoneRemoved = true;
        }
      }
      if (tombstoneRemoved) {
        try {
          await idbKv.set(tombstonesKeyFor(norm), serializeTombstoneMap(mem.tombstones));
        } catch {
          mem.dirtyTombstones = true;
        }
      }
    }

    let diskRaw: unknown;
    let diskReadFailed = false;
    try {
      diskRaw = await idbKv.get(projectsKeyFor(norm));
    } catch (err) {
      diskReadFailed = true;
      enterMemoryFallback(err, true);
    }

    const toWrite = diskReadFailed
      ? sanitizedLocal
      : mergeProjectsWithDiskBeforeWrite(
          mem,
          sanitizedLocal,
          diskRaw,
          Boolean(opts?.replaceExact)
        );

    const pKey = projectsKeyFor(norm);
    const commitIdbSuccess = () => {
      mem.lastSeenDiskProjects.clear();
      for (const p of toWrite) {
        mem.lastSeenDiskProjects.set(p.id, p.updatedAt || '');
      }
      mem.projects = null;
      mem.idbPendingProjectIds.clear();
      if (mem.cloudDirtyNeedsIdbSync) {
        void persistCloudDirtyProjectsBestEffort(norm);
      }
      if (unsavedRamMirrorActive || storageMode === 'memory-fallback') {
        void drainRamMirrorToIdb(norm);
      } else {
        emitStorageHealth(norm);
      }
    };

    try {
      await idbKv.set(pKey, toWrite);
      commitIdbSuccess();
      return;
    } catch (err) {
      if (isQuotaError(err)) {
        await sweepUnreferencedBlobs(toWrite, { scope: norm, preservePendingRamBlobs: true }).catch(() => 0);
        try {
          await idbKv.set(pKey, toWrite);
          commitIdbSuccess();
          return;
        } catch (retryErr) {
          mem.projects = toWrite.map((p) => ({ ...p }));
          for (const p of toWrite) mem.idbPendingProjectIds.add(p.id);
          enterMemoryFallback(retryErr, true);
          return;
        }
      }
      mem.projects = toWrite.map((p) => ({ ...p }));
      for (const p of toWrite) mem.idbPendingProjectIds.add(p.id);
      enterMemoryFallback(err, true);
    }
  });
}

export async function saveAllProjects(projects: StudioProject[]): Promise<void> {
  return saveAllProjectsForScope(activeScope, projects);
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
  const assertExpectedEpochOrAbort = (rollbackMirroredKey?: string, rollbackMem?: ScopeMemoryVault) => {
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

  // Unconditional pre-write guard BEFORE mutating `mem.blobs` or touching `idbKv.set` (`DBT-RT1-02`)
  assertExpectedEpochOrAbort();

  const safeExisting = existingKey ? sanitizeBlobKeyOrNull(existingKey) ?? existingKey : undefined;
  const key = safeExisting ?? makeId('blob');
  const fullKey = `${blobPrefixFor(norm)}${key}`;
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
    if (err instanceof StaleScopeEpochError || (err instanceof DOMException && err.name === 'AbortError')) {
      throw err;
    }
    assertExpectedEpochOrAbort(key, mem);
    if (isQuotaError(err) && !opts?.skipSweep) {
      const projects = await loadAllProjectsForScope(norm).catch(() => []);
      await sweepUnreferencedBlobs(projects, {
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

/** Alias preserving symmetry with `loadBlobForScope` */
export const saveBlobForScope = saveBlobForExactScope;

export async function saveBlob(blob: Blob, existingKey?: string): Promise<string> {
  return saveBlobForExactScope(activeScope, blob, existingKey);
}

export async function saveBlobsBatch(
  items: { key: string; blob: Blob }[],
  opts?: { scope?: VaultScope }
): Promise<void> {
  if (items.length === 0) return;
  const norm = normalizeScope(opts?.scope ?? activeScope);
  const prefix = blobPrefixFor(norm);
  const mem = getOrCreateScopeMemoryVault(norm);

  for (const it of items) {
    mem.deletedBlobKeys.delete(it.key);
    mem.blobs.set(it.key, it.blob);
    mem.pendingBlobKeys.add(it.key);
    if (norm === activeScope) {
      evictCacheKey(it.key);
    }
    markBlobDirty(it.key, norm);
  }

  const pairs: [IDBValidKey, unknown][] = items.map((it) => [`${prefix}${it.key}`, it.blob]);
  const clearMirroredBatch = () => {
    for (const it of items) {
      if (mem.blobs.get(it.key) === it.blob) {
        mem.blobs.delete(it.key);
        mem.pendingBlobKeys.delete(it.key);
      }
    }
    if (unsavedRamMirrorActive || storageMode === 'memory-fallback') {
      void drainRamMirrorToIdb(norm);
    }
  };

  try {
    await idbSetManyCompat(pairs);
    clearMirroredBatch();
  } catch (err) {
    if (isQuotaError(err)) {
      const projects = await loadAllProjectsForScope(norm).catch(() => []);
      await sweepUnreferencedBlobs(projects, {
        scope: norm,
        extraProtectedKeys: items.map((it) => it.key),
        preservePendingRamBlobs: true,
      }).catch(() => 0);
      try {
        await idbSetManyCompat(pairs);
        clearMirroredBatch();
        return;
      } catch (retryErr) {
        enterMemoryFallback(retryErr, true);
        return;
      }
    }
    enterMemoryFallback(err, true);
  }
}

export async function loadBlobForScope(scope: VaultScope, key: string): Promise<Blob | null> {
  if (!key) return null;
  const norm = normalizeScope(scope);
  const mem = memoryVaultByScope.get(norm);
  if (mem?.deletedBlobKeys.has(key)) {
    return null;
  }
  // 1st Priority (`VETO-S1-01`): Check unflushed RAM mirror BEFORE IndexedDB!
  const mirrored = mem?.blobs.get(key);
  if (mirrored) {
    return mirrored;
  }

  try {
    const blob = await idbKv.get<Blob>(`${blobPrefixFor(norm)}${key}`);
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
    await idbKv.del(`${blobPrefixFor(norm)}${key}`);
    mem.deletedBlobKeys.delete(key);
  } catch (err) {
    mem.deletedBlobKeys.add(key);
    enterMemoryFallback(err, true);
  }
}

export async function deleteBlob(key: string): Promise<void> {
  return deleteBlobInExactScope(activeScope, key);
}

/**
 * Single-flight background flush of RAM-mirrored blobs, deletions, tombstones, and project lists
 * back into IndexedDB (`VETO-S1-01` & `VETO-S1-02`).
 * Strictly refuses to lower `unsavedRamMirrorActive` or exit `'memory-fallback'` until EVERY
 * pending blob and dirty project record has been verified written to IndexedDB!
 */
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

        try {
          const prefix = blobPrefixFor(targetScope);

          for (const delKey of Array.from(mem.deletedBlobKeys)) {
            await idbKv.del(`${prefix}${delKey}`);
            mem.deletedBlobKeys.delete(delKey);
          }

          for (const blobKey of Array.from(mem.pendingBlobKeys)) {
            const blob = mem.blobs.get(blobKey);
            if (!blob) {
              mem.pendingBlobKeys.delete(blobKey);
              continue;
            }
            await idbKv.set(`${prefix}${blobKey}`, blob);
            if (mem.blobs.get(blobKey) === blob) {
              mem.blobs.delete(blobKey);
              mem.pendingBlobKeys.delete(blobKey);
            }
          }

          if (mem.dirtyTombstones && mem.tombstones) {
            await idbKv.set(tombstonesKeyFor(targetScope), serializeTombstoneMap(mem.tombstones));
            mem.dirtyTombstones = false;
          }

          if (mem.projects !== null) {
            const snapshotToFlush = mem.projects;
            await idbKv.set(projectsKeyFor(targetScope), snapshotToFlush);
            mem.lastSeenDiskProjects.clear();
            for (const p of snapshotToFlush) {
              mem.lastSeenDiskProjects.set(p.id, p.updatedAt || '');
            }
            if (mem.projects === snapshotToFlush) {
              mem.projects = null;
              mem.idbPendingProjectIds.clear();
            }
          } else {
            await idbKv.get(projectsKeyFor(targetScope));
          }

          if (mem.cloudDirtyNeedsIdbSync) {
            await persistCloudDirtyProjectsBestEffort(targetScope);
          }

          return (
            mem.pendingBlobKeys.size === 0 &&
            mem.projects === null &&
            mem.idbPendingProjectIds.size === 0 &&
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
    if (!ok) {
      allSucceeded = false;
    }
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

/**
 * Lease-Based Transient Blob Protection & Atomic Scope Rollback (`U1-03`, `VETO-S1-05`)
 */
export interface TransientBlobLeaseContext {
  readonly scope: VaultScope;
  saveLeasedBlob: (blob: Blob, existingKey?: string) => Promise<string>;
  leaseBlob: (blob: Blob, existingKey?: string) => Promise<string>;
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
    for (const k of leaseSet) {
      out.add(k);
    }
  }
  return out;
}

async function doesBlobExistInExactScope(scope: VaultScope, key: string): Promise<boolean> {
  const norm = normalizeScope(scope);
  const mem = memoryVaultByScope.get(norm);
  if (mem?.deletedBlobKeys.has(key)) return false;
  if (mem?.blobs.has(key)) return true;
  try {
    const existing = await idbKv.get(`${blobPrefixFor(norm)}${key}`);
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
      if (!existedBefore) {
        isBrandNewKey = true;
      }
    }

    leasedKeys.add(targetKey);
    if (isBrandNewKey) {
      newlyCreatedKeys.add(targetKey);
    }

    return saveBlobForExactScope(exactScope, blob, targetKey, { skipSweep: true });
  };

  const ctx: TransientBlobLeaseContext = {
    scope: exactScope,
    saveLeasedBlob,
    leaseBlob: saveLeasedBlob,
    pinExistingKey: (key: string) => {
      if (key) leasedKeys.add(key);
    },
    commit: () => {
      committed = true;
    },
  };

  try {
    const result = await fn(ctx);
    return result;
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

/**
 * Device-aware byte + entry budget for decoded ImageBitmaps:
 * - Mobile / <= 2 GB RAM: 32 MB RGBA budget, 128 entry cap
 * - Mid-tier <= 4 GB RAM: 64 MB RGBA budget, 192 entry cap
 * - Desktop / > 4 GB RAM: 128 MB RGBA budget, 320 entry cap
 */
function getBitmapBudget(): { maxBytes: number; maxEntries: number } {
  const mem =
    typeof navigator !== 'undefined'
      ? (navigator as unknown as { deviceMemory?: number }).deviceMemory
      : undefined;
  if (typeof mem === 'number' && mem <= 2) {
    return { maxBytes: 32 * 1024 * 1024, maxEntries: 128 };
  }
  if (typeof mem === 'number' && mem <= 4) {
    return { maxBytes: 64 * 1024 * 1024, maxEntries: 192 };
  }
  return { maxBytes: 128 * 1024 * 1024, maxEntries: 320 };
}

const MAX_OBJECT_URLS = 64;
const DEFERRED_BITMAP_CLOSE_MS = 2_000;
const DETACHED_BITMAP_HARD_CLOSE_MS = 10_000;

interface CachedBitmapEntry {
  key: string;
  bmp: ImageBitmap;
  bytes: number;
  pinCount: number;
  evicted: boolean;
}

export interface BitmapLease {
  readonly key: string;
  readonly bitmap: ImageBitmap;
  readonly byteLength: number;
  release(): void;
}

const bitmapLRU = new Map<string, CachedBitmapEntry>();
let bitmapTotalBytes = 0;
const inFlightBitmaps = new Map<string, Promise<CachedBitmapEntry | null>>();
const pendingCloseBitmaps = new Map<ImageBitmap, ReturnType<typeof setTimeout>>();
const objectUrlLRU = new Map<string, string>();
let cacheGeneration = 0;

const bitmapLeaseFinalizer =
  typeof FinalizationRegistry !== 'undefined'
    ? new FinalizationRegistry<() => void>((cleanup) => {
        try {
          cleanup();
        } catch {
          // ignore GC finalizer errors
        }
      })
    : null;

export class BitmapLeaseScope {
  private readonly leases: BitmapLease[] = [];
  private disposed = false;

  async acquire(key: string | null | undefined): Promise<ImageBitmap | null> {
    if (this.disposed || !key) return null;
    const lease = await acquireBitmapLease(key);
    if (!lease) return null;
    if (this.disposed) {
      lease.release();
      return null;
    }
    this.leases.push(lease);
    return lease.bitmap;
  }

  async acquireMany(
    blobKeys: ReadonlyArray<string | null | undefined>
  ): Promise<(ImageBitmap | null)[]> {
    return Promise.all(blobKeys.map((k) => this.acquire(k)));
  }

  releaseAll(): void {
    this.disposed = true;
    while (this.leases.length > 0) {
      const lease = this.leases.pop()!;
      lease.release();
    }
  }

  dispose(): void {
    this.releaseAll();
  }
}

export interface KeyedBitmapLeaseBagOptions {
  /** Delay before `.close()` on unlinked shared LRU bitmaps (default: `10_000` ms per `VETO-S1-10`; `0` = immediate) */
  detachedCloseDelayMs?: number;
}

interface BagEntry {
  key: string;
  bitmap: ImageBitmap;
  lease: BitmapLease | null;
  ownedCustomBitmap: boolean;
}

const openKeyedBitmapBags = new Set<KeyedBitmapLeaseBag>();

function disposeAllKeyedBitmapLeaseBags(): void {
  for (const bag of Array.from(openKeyedBitmapBags)) {
    bag.dispose();
  }
  openKeyedBitmapBags.clear();
}

function isBitmapLeaseLike(val: unknown): val is BitmapLease {
  return (
    Boolean(val) &&
    typeof val === 'object' &&
    'bitmap' in (val as Record<string, unknown>) &&
    typeof (val as BitmapLease).release === 'function'
  );
}

/**
 * Long-lived scene texture bag (`VETO-S1-10`) for `FilmDirectorStudio`, `MeshWarpStage`, and `PuppetStudio`.
 * - Holds at most ONE lease per `blobKey` (zero duplicate pin leaks across 60fps renders).
 * - `retainOnlyKeys(activeKeys)` immediately releases and schedules safe `.close()` for off-stage textures.
 * - Automatically purged on account/session transitions via `scopeEpochGuard.registerSessionPurgeHook`.
 */
export class KeyedBitmapLeaseBag {
  private readonly entries = new Map<string, BagEntry>();
  private readonly inFlight = new Map<
    string,
    { token: symbol; promise: Promise<ImageBitmap | null> }
  >();
  private readonly detachedCloseDelayMs: number;
  private disposed = false;

  constructor(opts?: KeyedBitmapLeaseBagOptions) {
    this.detachedCloseDelayMs = Math.max(
      0,
      opts?.detachedCloseDelayMs ?? DETACHED_BITMAP_HARD_CLOSE_MS
    );
    openKeyedBitmapBags.add(this);
  }

  get size(): number {
    return this.entries.size;
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  getSync(key: string | null | undefined): ImageBitmap | null {
    if (this.disposed || !key) return null;
    return this.entries.get(key)?.bitmap ?? null;
  }

  async acquireKey(
    key: string | null | undefined,
    loader?: (key: string) => Promise<BitmapLease | ImageBitmap | null>
  ): Promise<ImageBitmap | null> {
    if (this.disposed || !key) return null;
    const existing = this.entries.get(key);
    if (existing) {
      return existing.bitmap;
    }

    const pending = this.inFlight.get(key);
    if (pending) {
      return pending.promise;
    }

    const token = Symbol(key);
    const promise = (async (): Promise<ImageBitmap | null> => {
      try {
        if (loader) {
          const loaded = await loader(key);
          if (!loaded) return null;
          const isLease = isBitmapLeaseLike(loaded);
          const leaseObj: BitmapLease | null = isLease ? loaded : null;
          const bmp: ImageBitmap = isLease ? loaded.bitmap : (loaded as ImageBitmap);

          if (this.disposed || this.inFlight.get(key)?.token !== token) {
            if (leaseObj) {
              leaseObj.release();
            } else {
              closeBitmapNowSafely(bmp);
            }
            return null;
          }

          this.entries.set(key, {
            key,
            bitmap: bmp,
            lease: leaseObj,
            ownedCustomBitmap: !leaseObj,
          });
          return bmp;
        }

        const lease = await acquireBitmapLease(key);
        if (!lease) return null;

        if (this.disposed || this.inFlight.get(key)?.token !== token) {
          lease.release();
          return null;
        }

        this.entries.set(key, {
          key,
          bitmap: lease.bitmap,
          lease,
          ownedCustomBitmap: false,
        });
        return lease.bitmap;
      } finally {
        if (this.inFlight.get(key)?.token === token) {
          this.inFlight.delete(key);
        }
      }
    })();

    this.inFlight.set(key, { token, promise });
    return promise;
  }

  releaseKey(key: string | null | undefined): void {
    if (!key) return;
    this.inFlight.delete(key);

    const item = this.entries.get(key);
    if (!item) return;
    this.entries.delete(key);

    if (item.ownedCustomBitmap) {
      closeBitmapNowSafely(item.bitmap);
      return;
    }

    if (item.lease) {
      item.lease.release();
      const lruEntry = bitmapLRU.get(key);
      if (lruEntry && lruEntry.bmp === item.bitmap && lruEntry.pinCount === 0) {
        bitmapLRU.delete(key);
        bitmapTotalBytes = Math.max(0, bitmapTotalBytes - lruEntry.bytes);
        lruEntry.evicted = true;
        if (this.detachedCloseDelayMs === 0) {
          closeBitmapNowSafely(item.bitmap);
        } else {
          scheduleDeferredBitmapClose(item.bitmap, this.detachedCloseDelayMs);
        }
      }
    }
  }

  retainOnlyKeys(activeKeys: Iterable<string | null | undefined>): void {
    const keep = new Set<string>();
    for (const k of activeKeys) {
      if (k) keep.add(k);
    }
    for (const k of Array.from(this.inFlight.keys())) {
      if (!keep.has(k)) {
        this.inFlight.delete(k);
      }
    }
    for (const k of Array.from(this.entries.keys())) {
      if (!keep.has(k)) {
        this.releaseKey(k);
      }
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    openKeyedBitmapBags.delete(this);
    this.inFlight.clear();
    for (const k of Array.from(this.entries.keys())) {
      this.releaseKey(k);
    }
    this.entries.clear();
  }
}

function estimateBitmapBytes(bmp: ImageBitmap): number {
  const w = Math.max(1, Number(bmp.width) || 1);
  const h = Math.max(1, Number(bmp.height) || 1);
  return w * h * 4;
}

function closeBitmapNowSafely(bmp: ImageBitmap): void {
  const timer = pendingCloseBitmaps.get(bmp);
  if (timer !== undefined) {
    clearTimeout(timer);
    pendingCloseBitmaps.delete(bmp);
  }
  try {
    bmp.close();
  } catch {
    // already closed
  }
}

function scheduleDeferredBitmapClose(
  bmp: ImageBitmap,
  delayMs = DEFERRED_BITMAP_CLOSE_MS
): void {
  const existingTimer = pendingCloseBitmaps.get(bmp);
  if (existingTimer !== undefined) {
    if (delayMs >= DEFERRED_BITMAP_CLOSE_MS) return;
    clearTimeout(existingTimer);
    pendingCloseBitmaps.delete(bmp);
  }
  const timer = setTimeout(() => {
    pendingCloseBitmaps.delete(bmp);
    try {
      bmp.close();
    } catch {
      // ignore
    }
  }, delayMs);
  (timer as unknown as { unref?: () => void }).unref?.();
  pendingCloseBitmaps.set(bmp, timer);
}

function enforceBitmapCacheBudget(): void {
  const { maxBytes, maxEntries } = getBitmapBudget();

  if (bitmapTotalBytes > maxBytes || bitmapLRU.size > maxEntries) {
    for (const [k, entry] of bitmapLRU) {
      if (bitmapTotalBytes <= maxBytes && bitmapLRU.size <= maxEntries) break;
      if (entry.pinCount > 0) {
        continue;
      }
      bitmapLRU.delete(k);
      bitmapTotalBytes = Math.max(0, bitmapTotalBytes - entry.bytes);
      entry.evicted = true;
      scheduleDeferredBitmapClose(entry.bmp, DEFERRED_BITMAP_CLOSE_MS);
    }
  }

  const maxPinnedBytes = Math.floor(maxBytes * 0.5);
  let pinnedBytes = 0;
  for (const entry of bitmapLRU.values()) {
    if (entry.pinCount > 0) {
      pinnedBytes += entry.bytes;
    }
  }
  if (pinnedBytes > maxPinnedBytes) {
    for (const [k, entry] of bitmapLRU) {
      if (pinnedBytes <= maxPinnedBytes) break;
      if (entry.pinCount <= 0) continue;
      bitmapLRU.delete(k);
      bitmapTotalBytes = Math.max(0, bitmapTotalBytes - entry.bytes);
      pinnedBytes = Math.max(0, pinnedBytes - entry.bytes);
      entry.evicted = true;
      entry.pinCount = 0;
      scheduleDeferredBitmapClose(entry.bmp, DETACHED_BITMAP_HARD_CLOSE_MS);
    }
  }
}

export function getBitmapCacheStats(): {
  entries: number;
  pinnedEntries: number;
  totalBytes: number;
  maxBytes: number;
  maxEntries: number;
  pendingCloseCount: number;
} {
  let pinnedEntries = 0;
  for (const entry of bitmapLRU.values()) {
    if (entry.pinCount > 0) pinnedEntries++;
  }
  const { maxBytes, maxEntries } = getBitmapBudget();
  return {
    entries: bitmapLRU.size,
    pinnedEntries,
    totalBytes: bitmapTotalBytes,
    maxBytes,
    maxEntries,
    pendingCloseCount: pendingCloseBitmaps.size,
  };
}

export function makeId(prefix = 'k'): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

export function evictCacheKey(key: string): void {
  inFlightBitmaps.delete(key);
  const existingEntry = bitmapLRU.get(key);
  if (existingEntry) {
    bitmapLRU.delete(key);
    bitmapTotalBytes = Math.max(0, bitmapTotalBytes - existingEntry.bytes);
    existingEntry.evicted = true;
    if (existingEntry.pinCount === 0) {
      scheduleDeferredBitmapClose(existingEntry.bmp);
    } else {
      scheduleDeferredBitmapClose(existingEntry.bmp, DETACHED_BITMAP_HARD_CLOSE_MS);
    }
  }
  const existingUrl = objectUrlLRU.get(key);
  if (existingUrl) {
    URL.revokeObjectURL(existingUrl);
    objectUrlLRU.delete(key);
  }
}

export function clearAllMediaCaches(opts?: { forceUnlinkPinnedFromLru?: boolean }): void {
  cacheGeneration++;
  inFlightBitmaps.clear();

  for (const [bmp, timer] of pendingCloseBitmaps) {
    clearTimeout(timer);
    try {
      bmp.close();
    } catch {
      // ignore
    }
  }
  pendingCloseBitmaps.clear();

  for (const [key, entry] of bitmapLRU) {
    if (entry.pinCount > 0) {
      if (opts?.forceUnlinkPinnedFromLru) {
        bitmapLRU.delete(key);
        bitmapTotalBytes = Math.max(0, bitmapTotalBytes - entry.bytes);
        entry.evicted = true;
        entry.pinCount = 0;
        scheduleDeferredBitmapClose(entry.bmp, DETACHED_BITMAP_HARD_CLOSE_MS);
      }
      continue;
    }
    bitmapLRU.delete(key);
    bitmapTotalBytes = Math.max(0, bitmapTotalBytes - entry.bytes);
    entry.evicted = true;
    closeBitmapNowSafely(entry.bmp);
  }

  for (const url of objectUrlLRU.values()) {
    URL.revokeObjectURL(url);
  }
  objectUrlLRU.clear();
}

/** LRU-cached ObjectURL for UI thumbnails and reference sheets */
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
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    objectUrlLRU.delete(oldestKey);
  }
  return url;
}

async function decodeBlobToBitmapSafely(blob: Blob): Promise<ImageBitmap | null> {
  if (typeof createImageBitmap === 'function') {
    try {
      return await createImageBitmap(blob);
    } catch {
      // Fallback for older Safari / WebKit builds on special image profiles
    }
  }
  if (typeof document === 'undefined' || typeof Image === 'undefined') return null;
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = async () => {
      try {
        const c = document.createElement('canvas');
        c.width = img.naturalWidth || 1;
        c.height = img.naturalHeight || 1;
        c.getContext('2d')?.drawImage(img, 0, 0);
        URL.revokeObjectURL(url);
        if (typeof createImageBitmap === 'function') {
          const decoded = await createImageBitmap(c);
          c.width = 0;
          c.height = 0;
          resolve(decoded);
        } else {
          c.width = 0;
          c.height = 0;
          resolve(null);
        }
      } catch {
        URL.revokeObjectURL(url);
        resolve(null);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(null);
    };
    img.src = url;
  });
}

async function resolveCachedBitmapEntry(key: string): Promise<CachedBitmapEntry | null> {
  const existing = bitmapLRU.get(key);
  if (existing && !existing.evicted) {
    bitmapLRU.delete(key);
    bitmapLRU.set(key, existing);
    return existing;
  }

  const inFlight = inFlightBitmaps.get(key);
  if (inFlight) {
    return inFlight;
  }

  const startGen = cacheGeneration;
  const startScope = activeScope;
  let flightPromise: Promise<CachedBitmapEntry | null> | null = null;
  flightPromise = (async (): Promise<CachedBitmapEntry | null> => {
    try {
      const blob = await loadBlobForScope(startScope, key);
      if (!blob) return null;
      const bmp = await decodeBlobToBitmapSafely(blob);
      if (!bmp) return null;

      const bytes = estimateBitmapBytes(bmp);
      const entry: CachedBitmapEntry = {
        key,
        bmp,
        bytes,
        pinCount: 0,
        evicted: false,
      };

      if (
        cacheGeneration !== startGen ||
        activeScope !== startScope ||
        inFlightBitmaps.get(key) !== flightPromise
      ) {
        entry.evicted = true;
        scheduleDeferredBitmapClose(bmp);
        return entry;
      }

      const superseded = bitmapLRU.get(key);
      if (superseded && superseded !== entry) {
        bitmapLRU.delete(key);
        bitmapTotalBytes = Math.max(0, bitmapTotalBytes - superseded.bytes);
        superseded.evicted = true;
        if (superseded.pinCount === 0) {
          scheduleDeferredBitmapClose(superseded.bmp);
        }
      }

      bitmapLRU.set(key, entry);
      bitmapTotalBytes += bytes;
      enforceBitmapCacheBudget();
      return entry;
    } finally {
      if (inFlightBitmaps.get(key) === flightPromise) {
        inFlightBitmaps.delete(key);
      }
    }
  })();

  inFlightBitmaps.set(key, flightPromise);
  return flightPromise;
}

/** Acquires a pinned `BitmapLease` (`pinCount > 0` + `FinalizationRegistry` safety net) */
export async function acquireBitmapLease(
  key: string | null | undefined
): Promise<BitmapLease | null> {
  if (!key) return null;
  const entry = await resolveCachedBitmapEntry(key);
  if (!entry) return null;

  entry.pinCount++;
  const pendingTimer = pendingCloseBitmaps.get(entry.bmp);
  if (pendingTimer !== undefined) {
    clearTimeout(pendingTimer);
    pendingCloseBitmaps.delete(entry.bmp);
  }

  let released = false;
  const unregisterToken = {};

  const decrementPin = () => {
    if (released) return;
    released = true;
    entry.pinCount = Math.max(0, entry.pinCount - 1);
    if (entry.pinCount === 0) {
      if (entry.evicted) {
        scheduleDeferredBitmapClose(entry.bmp);
      } else {
        enforceBitmapCacheBudget();
      }
    }
  };

  const lease: BitmapLease = {
    key: entry.key,
    bitmap: entry.bmp,
    byteLength: entry.bytes,
    release: () => {
      if (released) return;
      bitmapLeaseFinalizer?.unregister(unregisterToken);
      decrementPin();
    },
  };

  bitmapLeaseFinalizer?.register(lease, decrementPin, unregisterToken);
  return lease;
}

/** Executes `fn` inside an automatic RAII `BitmapLeaseScope` that releases all pinned bitmaps in `finally` */
export async function withBitmapLeaseScope<T>(
  fn: (scope: BitmapLeaseScope) => Promise<T> | T
): Promise<T> {
  const scope = new BitmapLeaseScope();
  try {
    return await fn(scope);
  } finally {
    scope.releaseAll();
  }
}

/** Byte-budgeted, single-flight coalesced GPU-decoded ImageBitmap cache for zero-stutter 60fps rendering */
export async function getBlobBitmap(key: string | null | undefined): Promise<ImageBitmap | null> {
  if (!key) return null;
  const entry = await resolveCachedBitmapEntry(key);
  return entry ? entry.bmp : null;
}

/**
 * Exhaustive collector of EVERY binary blob referenced anywhere in any project
 * (including multi-scene frames, paper originals, fixed backgrounds, FK rigs,
 * 2D Mesh Warp rigs, `project.masterRig` + `fg.actor.masterRig` + `fg.actors[i].masterRig`,
 * 1..6 multi-actor Film casts, audio tracks, and reference sheets).
 */
export function collectAllReferencedBlobKeys(projects: StudioProject[]): Set<string> {
  const refs = new Set<string>();
  const collectFrames = (frames: StudioProject['frames'] | undefined) => {
    if (!Array.isArray(frames)) return;
    for (const frame of frames) {
      if (!frame) continue;
      if (frame.thumbKey) refs.add(frame.thumbKey);
      if (frame.paperOriginalBlobKey) refs.add(frame.paperOriginalBlobKey);
      if (Array.isArray(frame.layers)) {
        for (const layer of frame.layers) {
          if (layer?.blobKey) refs.add(layer.blobKey);
        }
      }
    }
  };

  const collectFilmActor = (
    actor: NonNullable<StudioProject['filmGraph']>['actor'] | null | undefined
  ) => {
    if (!actor) return;
    if (actor.sourceBlobKey) refs.add(actor.sourceBlobKey);
    if (actor.decomposed) {
      if (actor.decomposed.depthBlobKey) refs.add(actor.decomposed.depthBlobKey);
      if (actor.decomposed.normalBlobKey) refs.add(actor.decomposed.normalBlobKey);
      if (Array.isArray(actor.decomposed.parts)) {
        for (const pt of actor.decomposed.parts) {
          if (pt?.blobKey) refs.add(pt.blobKey);
        }
      }
    }
    if (actor.masterRig) {
      collectMasterRigBlobKeys(actor.masterRig, refs);
    }
  };

  for (const project of projects) {
    if (!project) continue;
    if (project.backgroundBlobKey) refs.add(project.backgroundBlobKey);
    collectFrames(project.frames);
    if (Array.isArray(project.scenes)) {
      for (const sc of project.scenes) {
        if (!sc) continue;
        if (sc.backgroundBlobKey) refs.add(sc.backgroundBlobKey);
        collectFrames(sc.frames);
      }
    }
    if (Array.isArray(project.rigs)) {
      for (const rig of project.rigs) {
        if (!rig) continue;
        if (rig.sourceBlobKey) refs.add(rig.sourceBlobKey);
        if (Array.isArray(rig.parts)) {
          for (const part of rig.parts) {
            if (part?.blobKey) refs.add(part.blobKey);
          }
        }
      }
    }
    if (Array.isArray(project.meshRigs)) {
      for (const mr of project.meshRigs) {
        if (mr?.sourceBlobKey) refs.add(mr.sourceBlobKey);
      }
    }
    if (project.masterRig) {
      collectMasterRigBlobKeys(project.masterRig, refs);
    }
    if (project.filmGraph) {
      const fg = project.filmGraph;
      collectFilmActor(fg.actor);
      if (Array.isArray(fg.actors)) {
        for (const castActor of fg.actors) {
          collectFilmActor(castActor);
        }
      }
      if (fg.world) {
        if (fg.world.customBgBlobKey) refs.add(fg.world.customBgBlobKey);
        if (fg.world.decomposedBg) {
          if (fg.world.decomposedBg.depthBlobKey) refs.add(fg.world.decomposedBg.depthBlobKey);
          if (Array.isArray(fg.world.decomposedBg.planes)) {
            for (const pl of fg.world.decomposedBg.planes) {
              if (pl?.blobKey) refs.add(pl.blobKey);
            }
          }
        }
      }
      if (Array.isArray(fg.shots)) {
        for (const sh of fg.shots) {
          if (sh?.voiceTrack?.audioBlobKey) refs.add(sh.voiceTrack.audioBlobKey);
        }
      }
    }
    if (project.audio?.blobKey) {
      refs.add(project.audio.blobKey);
    }
    if (Array.isArray(project.references)) {
      for (const refItem of project.references) {
        if (refItem?.blobKey) refs.add(refItem.blobKey);
      }
    }
  }
  return refs;
}

export interface SweepUnreferencedBlobsOptions {
  scope?: VaultScope;
  extraProtectedKeys?: Iterable<string | null | undefined>;
  preservePendingRamBlobs?: boolean;
}

/**
 * Safely deletes only genuinely unreferenced blobs within the target vault scope,
 * strictly protecting `project.masterRig`, `fg.actors[i].masterRig`, `extraProtectedKeys`
 * (e.g. `lastDeletedFrame`), quarantined project blobs, and active `withTransientBlobLease` keys.
 */
export async function sweepUnreferencedBlobs(
  projects: StudioProject[],
  opts?: SweepUnreferencedBlobsOptions
): Promise<number> {
  const targetScope = normalizeScope(opts?.scope ?? activeScope);
  const protectedKeys = collectAllReferencedBlobKeys(projects);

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

  const removedIds = new Set<string>();

  if (mem && !opts?.preservePendingRamBlobs) {
    for (const blobId of Array.from(mem.blobs.keys())) {
      if (!protectedKeys.has(blobId)) {
        mem.blobs.delete(blobId);
        mem.pendingBlobKeys.delete(blobId);
        dirtyBlobsByScope.get(targetScope)?.delete(blobId);
        if (targetScope === activeScope) {
          evictCacheKey(blobId);
        }
        removedIds.add(blobId);
      }
    }
  }

  const prefix = blobPrefixFor(targetScope);
  try {
    const allKeys = await idbKv.keys<string>();
    for (const k of allKeys) {
      if (typeof k !== 'string' || !k.startsWith(prefix)) continue;
      const blobId = k.slice(prefix.length);
      if (!protectedKeys.has(blobId)) {
        if (targetScope === activeScope) {
          evictCacheKey(blobId);
        }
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

export async function canvasToPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('Canvas PNG dönüştürülemedi'))),
      'image/png'
    );
  });
}

export async function canvasToWebpOrJpegBlob(
  canvas: HTMLCanvasElement,
  quality = 0.88
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => {
        if (b) return resolve(b);
        canvas.toBlob(
          (fb) => (fb ? resolve(fb) : reject(new Error('Görsel dönüştürülemedi'))),
          'image/jpeg',
          quality
        );
      },
      'image/webp',
      quality
    );
  });
}

/** Deterministic reset helper for unit/chaos test isolation */
export function resetStorageEngineForTests(): void {
  persistDirtyGeneration += 1;
  disposeAllKeyedBitmapLeaseBags();
  clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  memoryVaultByScope.clear();
  dirtyBlobsByScope.clear();
  activeBlobLeasesByScope.clear();
  scopeWriteChains.clear();
  inFlightDrainByScope.clear();
  activeScope = 'guest';
  storageMode = 'idb';
  storageReason = 'healthy';
  unsavedRamMirrorActive = false;
}

scopeEpochGuard.registerSessionPurgeHook((_prevScope, nextScope) => {
  disposeAllKeyedBitmapLeaseBags();
  clearAllMediaCaches({ forceUnlinkPinnedFromLru: true });
  activeScope = normalizeScope(nextScope);
});

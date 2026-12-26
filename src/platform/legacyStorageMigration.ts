import { toUserVaultScope, type StudioLocale, type VaultScope } from '../types/studio';

/**
 * Isolated legacy migration bridge (`kagit:*` -> `inktrope:*`).
 * This is the ONLY file under `src/` permitted to contain legacy `kagit` identifiers
 * (including archive format IDs, locale keys, share hash prefixes, and storage keys).
 */

export const LEGACY_ARCHIVE_FORMAT_ID = 'kagit-backup-v2' as const;
export const LEGACY_LOCALE_KEY = 'kagit:locale:v1' as const;
export const LEGACY_ALT_LOCALE_KEY = 'inktrope:locale' as const;
export const LEGACY_SHARE_HASH_PREFIX = 'kagit' as const;
export const CANONICAL_SHARE_HASH_PREFIX = 'inktrope' as const;

export const LEGACY_UI_PREFS_KEY = 'kagit:ui-prefs:v1' as const;
export const LEGACY_PREFS_KEY = 'kagit:prefs:v1' as const;
export const LEGACY_V1_UI_PREFS_KEY = 'inktrope:ui-prefs:v1' as const;
export const CANONICAL_UI_PREFS_KEY = 'inktrope:ui-prefs:v2' as const;

export const LEGACY_SESSION_SEAL_KEY = 'kagit:session-seal:v1' as const;
export const LEGACY_SEAL_MIGRATED_KEY = 'kagit:seal-migrated:v1' as const;
export const LEGACY_PENDING_LOGOUT_KEY = 'kagit:pending-logout:v1' as const;
export const LEGACY_GOOGLE_ENABLED_KEY = 'kagit:google-enabled:v1' as const;
export const LEGACY_TAB_SYNC_FALLBACK_KEY = 'kagit:tab-sync-fallback:v1' as const;
export const LEGACY_TAB_LOCK_PREFIX = 'kagit:tab-lock:v1:' as const;

export const CANONICAL_SESSION_SEAL_KEY = 'inktrope:session-seal:v1' as const;
export const CANONICAL_SEAL_MIGRATED_KEY = 'inktrope:seal-migrated:v1' as const;
export const CANONICAL_PENDING_LOGOUT_KEY = 'inktrope:pending-logout:v1' as const;
export const CANONICAL_GOOGLE_ENABLED_KEY = 'inktrope:google-enabled:v1' as const;
export const CANONICAL_TAB_SYNC_FALLBACK_KEY = 'inktrope:tab-sync-fallback:v1' as const;
export const CANONICAL_TAB_LOCK_PREFIX = 'inktrope:tab-lock:v1:' as const;

export const DEAD_STORAGE_KEYS = [
  'kagit:cloud-gpu-url:v1',
  'inktrope:byok-gemini-key',
  'kagit:tour-progress:v1',
  'kagit:perf-pref:v1',
  'kagit:desk-awakened:v3',
] as const;

export const LEGACY_SESSION_KEY_MAP: ReadonlyArray<readonly [string, string]> = [
  [LEGACY_SESSION_SEAL_KEY, CANONICAL_SESSION_SEAL_KEY],
  [LEGACY_SEAL_MIGRATED_KEY, CANONICAL_SEAL_MIGRATED_KEY],
  [LEGACY_PENDING_LOGOUT_KEY, CANONICAL_PENDING_LOGOUT_KEY],
  [LEGACY_GOOGLE_ENABLED_KEY, CANONICAL_GOOGLE_ENABLED_KEY],
  [LEGACY_TAB_SYNC_FALLBACK_KEY, CANONICAL_TAB_SYNC_FALLBACK_KEY],
];

export const ALL_LEGACY_AND_DEAD_WEB_KEYS: readonly string[] = [
  ...DEAD_STORAGE_KEYS,
  LEGACY_LOCALE_KEY,
  LEGACY_ALT_LOCALE_KEY,
  LEGACY_UI_PREFS_KEY,
  LEGACY_PREFS_KEY,
  LEGACY_V1_UI_PREFS_KEY,
  LEGACY_SESSION_SEAL_KEY,
  LEGACY_SEAL_MIGRATED_KEY,
  LEGACY_PENDING_LOGOUT_KEY,
  LEGACY_GOOGLE_ENABLED_KEY,
  LEGACY_TAB_SYNC_FALLBACK_KEY,
];

const SUPPORTED_LOCALES = new Set<StudioLocale>(['tr', 'en']);

function parseLocaleToken(raw: string | null | undefined): StudioLocale | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim().toLowerCase();
  if (SUPPORTED_LOCALES.has(trimmed as StudioLocale)) {
    return trimmed as StudioLocale;
  }
  return null;
}

function parseLocaleFromPrefsJson(raw: string | null | undefined): StudioLocale | null {
  if (typeof raw !== 'string' || !raw.trim()) return null;
  try {
    const parsed = JSON.parse(raw) as { locale?: unknown };
    return parseLocaleToken(typeof parsed?.locale === 'string' ? parsed.locale : null);
  } catch {
    return null;
  }
}

/**
 * Safely resolves saved user locale across canonical and legacy storage keys
 * (`inktrope:ui-prefs:v2`, `inktrope:ui-prefs:v1`, `kagit:locale:v1`, `inktrope:locale`, `kagit:ui-prefs:v1`, `kagit:prefs:v1`).
 */
export function readLegacyLocaleFallback(): StudioLocale | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    const canonicalPrefs = parseLocaleFromPrefsJson(localStorage.getItem(CANONICAL_UI_PREFS_KEY));
    if (canonicalPrefs) return canonicalPrefs;

    const v1Prefs = parseLocaleFromPrefsJson(localStorage.getItem(LEGACY_V1_UI_PREFS_KEY));
    if (v1Prefs) return v1Prefs;

    const directLegacy = parseLocaleToken(localStorage.getItem(LEGACY_LOCALE_KEY));
    if (directLegacy) return directLegacy;

    const altLegacy = parseLocaleToken(localStorage.getItem(LEGACY_ALT_LOCALE_KEY));
    if (altLegacy) return altLegacy;

    const legacyUi = parseLocaleFromPrefsJson(localStorage.getItem(LEGACY_UI_PREFS_KEY));
    if (legacyUi) return legacyUi;

    const legacyPrefs = parseLocaleFromPrefsJson(localStorage.getItem(LEGACY_PREFS_KEY));
    if (legacyPrefs) return legacyPrefs;
  } catch {
    // Ignore SecurityError in restricted storage contexts
  }
  return null;
}

export interface StrippedShareHashResult {
  prefix: typeof CANONICAL_SHARE_HASH_PREFIX | typeof LEGACY_SHARE_HASH_PREFIX | null;
  token: string;
}

/**
 * Strips `#inktrope=` or legacy `#kagit=` share hash prefix cleanly.
 * New links always emit `/s/:id` or `#inktrope=`; legacy `#kagit=` remains readable.
 */
export function stripShareHashPrefix(raw: string): StrippedShareHashResult {
  if (typeof raw !== 'string') return { prefix: null, token: '' };
  const trimmed = raw.trim();
  const match = /^#?(inktrope|kagit)=(.*)$/s.exec(trimmed);
  if (match) {
    return {
      prefix: match[1] as typeof CANONICAL_SHARE_HASH_PREFIX | typeof LEGACY_SHARE_HASH_PREFIX,
      token: match[2].trim(),
    };
  }
  return { prefix: null, token: trimmed };
}

export interface LegacyWebMigrationResult {
  migratedKeys: string[];
  removedDeadKeys: string[];
  migratedLocale: StudioLocale | null;
}

let webStorageMigratedOnce = false;

/**
 * Performs a one-way idempotent migration of `kagit:*`, `inktrope:locale`, and
 * `inktrope:ui-prefs:v1` web storage keys into canonical `inktrope:*` keys, resets
 * the initial V2 theme default to `'cinema'` (preserving locale only), and deletes
 * dead keys unconditionally from both `localStorage` and `sessionStorage`.
 */
export function migrateLegacyWebStorageOnce(opts?: { force?: boolean }): LegacyWebMigrationResult {
  if (webStorageMigratedOnce && !opts?.force) {
    return { migratedKeys: [], removedDeadKeys: [], migratedLocale: null };
  }
  webStorageMigratedOnce = true;

  const migratedKeys: string[] = [];
  const removedDeadKeys: string[] = [];
  let migratedLocale: StudioLocale | null = null;

  const safeRemove = (store: Storage | undefined, key: string, trackDead = false) => {
    if (!store) return;
    try {
      if (store.getItem(key) !== null) {
        store.removeItem(key);
        if (trackDead) removedDeadKeys.push(key);
      }
    } catch {
      // ignore SecurityError
    }
  };

  let ls: Storage | undefined;
  let ss: Storage | undefined;
  try {
    ls = typeof localStorage !== 'undefined' ? localStorage : undefined;
  } catch {
    ls = undefined;
  }
  try {
    ss = typeof sessionStorage !== 'undefined' ? sessionStorage : undefined;
  } catch {
    ss = undefined;
  }

  // 1. Unconditionally delete dead keys from both localStorage and sessionStorage
  for (const deadKey of DEAD_STORAGE_KEYS) {
    safeRemove(ls, deadKey, true);
    safeRemove(ss, deadKey, true);
  }

  if (!ls) {
    return { migratedKeys, removedDeadKeys, migratedLocale };
  }

  // 2. Migrate session & tab keys one-way
  for (const [legacyKey, canonicalKey] of LEGACY_SESSION_KEY_MAP) {
    try {
      const legacyVal = ls.getItem(legacyKey);
      if (legacyVal !== null) {
        if (ls.getItem(canonicalKey) === null) {
          ls.setItem(canonicalKey, legacyVal);
        }
        ls.removeItem(legacyKey);
        migratedKeys.push(`${legacyKey}->${canonicalKey}`);
      }
    } catch {
      // ignore restricted storage
    }
  }

  // 3. Migrate legacy tab-lock lease keys (`kagit:tab-lock:v1:*` -> `inktrope:tab-lock:v1:*`)
  try {
    const keysToMove: string[] = [];
    for (let i = 0; i < ls.length; i++) {
      const k = ls.key(i);
      if (k && k.startsWith(LEGACY_TAB_LOCK_PREFIX)) {
        keysToMove.push(k);
      }
    }
    for (const oldKey of keysToMove) {
      const suffix = oldKey.slice(LEGACY_TAB_LOCK_PREFIX.length);
      const nextKey = `${CANONICAL_TAB_LOCK_PREFIX}${suffix}`;
      const val = ls.getItem(oldKey);
      if (val !== null && ls.getItem(nextKey) === null) {
        ls.setItem(nextKey, val);
      }
      ls.removeItem(oldKey);
      migratedKeys.push(`${oldKey}->${nextKey}`);
    }
  } catch {
    // ignore storage iteration failures
  }

  // 4. Migrate locale only (new V2 theme always defaults to `'cinema'`), then remove old pref keys
  try {
    const existingCanonicalRaw = ls.getItem(CANONICAL_UI_PREFS_KEY);
    const legacyLocale =
      parseLocaleFromPrefsJson(ls.getItem(LEGACY_V1_UI_PREFS_KEY)) ??
      parseLocaleToken(ls.getItem(LEGACY_LOCALE_KEY)) ??
      parseLocaleToken(ls.getItem(LEGACY_ALT_LOCALE_KEY)) ??
      parseLocaleFromPrefsJson(ls.getItem(LEGACY_UI_PREFS_KEY)) ??
      parseLocaleFromPrefsJson(ls.getItem(LEGACY_PREFS_KEY));

    if (!existingCanonicalRaw && legacyLocale) {
      ls.setItem(
        CANONICAL_UI_PREFS_KEY,
        JSON.stringify({ theme: 'cinema', locale: legacyLocale })
      );
      migratedLocale = legacyLocale;
      migratedKeys.push(`locale->${CANONICAL_UI_PREFS_KEY}`);
    } else if (legacyLocale) {
      migratedLocale = legacyLocale;
    }

    for (const oldKey of [
      LEGACY_V1_UI_PREFS_KEY,
      LEGACY_LOCALE_KEY,
      LEGACY_ALT_LOCALE_KEY,
      LEGACY_UI_PREFS_KEY,
      LEGACY_PREFS_KEY,
    ]) {
      if (ls.getItem(oldKey) !== null) {
        ls.removeItem(oldKey);
      }
    }
  } catch {
    // ignore
  }

  return { migratedKeys, removedDeadKeys, migratedLocale };
}

export function resetLegacyMigrationFlagForTests(): void {
  webStorageMigratedOnce = false;
}

export interface LegacyIdbKeySet {
  readonly itemsKey: string;
  readonly blobPrefix: string;
  readonly tombstonesKey: string;
  readonly quarantineKey: string;
  readonly dirtyKey: string;
}

export function getLegacyIdbKeysForScope(scope: VaultScope): LegacyIdbKeySet {
  const norm = toUserVaultScope(scope);
  if (norm === 'guest') {
    return {
      itemsKey: 'kagit:projects:v1',
      blobPrefix: 'kagit:blob:',
      tombstonesKey: 'kagit:tombstones:v1',
      quarantineKey: 'kagit:quarantine:v1',
      dirtyKey: 'kagit:v1:guest:dirty-projects',
    };
  }
  return {
    itemsKey: `kagit:u:${norm}:projects:v1`,
    blobPrefix: `kagit:u:${norm}:blob:`,
    tombstonesKey: `kagit:u:${norm}:tombstones:v1`,
    quarantineKey: `kagit:u:${norm}:quarantine:v1`,
    dirtyKey: `kagit:v1:${norm}:dirty-projects`,
  };
}

export function getCanonicalIdbKeysForScope(scope: VaultScope): LegacyIdbKeySet {
  const norm = toUserVaultScope(scope);
  if (norm === 'guest') {
    return {
      itemsKey: 'inktrope:actors:v1',
      blobPrefix: 'inktrope:blob:',
      tombstonesKey: 'inktrope:tombstones:v1',
      quarantineKey: 'inktrope:quarantine:v1',
      dirtyKey: 'inktrope:v1:guest:dirty-actors',
    };
  }
  return {
    itemsKey: `inktrope:u:${norm}:actors:v1`,
    blobPrefix: `inktrope:u:${norm}:blob:`,
    tombstonesKey: `inktrope:u:${norm}:tombstones:v1`,
    quarantineKey: `inktrope:u:${norm}:quarantine:v1`,
    dirtyKey: `inktrope:v1:${norm}:dirty-actors`,
  };
}

export interface LegacyIdbKvAdapter {
  get<T = unknown>(key: string): Promise<T | undefined>;
  set(key: string, value: unknown): Promise<void>;
  del(key: string): Promise<void>;
  keys(): Promise<unknown[]>;
}

export interface LegacyIdbAdaptResult {
  items: unknown[];
  quarantined?: unknown[];
}

export interface LegacyIdbMigrationResult {
  migratedCount: number;
  migratedOk: boolean;
}

const LEGACY_BLOB_KEY_RE = /^[a-zA-Z0-9._:-]{1,128}$/;
const FORBIDDEN_LEGACY_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function extractLegacyBlobKeysBasic(raw: unknown): string[] {
  const found = new Set<string>();
  const stack: Array<{ node: unknown; depth: number; keyHint: string }> = [
    { node: raw, depth: 0, keyHint: '' },
  ];
  let visited = 0;

  while (stack.length > 0 && visited < 4_000) {
    const { node, depth, keyHint } = stack.pop()!;
    visited += 1;
    if (!node || depth > 12) continue;
    if (typeof node === 'string') {
      const trimmed = node.trim();
      if (
        trimmed &&
        !FORBIDDEN_LEGACY_KEYS.has(trimmed) &&
        !trimmed.includes('..') &&
        !trimmed.includes('/') &&
        !trimmed.includes('\\') &&
        LEGACY_BLOB_KEY_RE.test(trimmed) &&
        (trimmed.startsWith('blob_') || /blobkey|thumbkey|audioblobkey/i.test(keyHint))
      ) {
        found.add(trimmed);
      }
      continue;
    }
    if (Array.isArray(node)) {
      for (let i = 0; i < Math.min(node.length, 500); i += 1) {
        stack.push({ node: node[i], depth: depth + 1, keyHint });
      }
      continue;
    }
    if (typeof node === 'object') {
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) {
        if (FORBIDDEN_LEGACY_KEYS.has(k)) continue;
        stack.push({ node: v, depth: depth + 1, keyHint: k });
      }
    }
  }
  return Array.from(found);
}

function createCorruptLegacyQuarantineRecord(
  scope: VaultScope,
  raw: unknown,
  reason: string
): Record<string, unknown> {
  const norm = toUserVaultScope(scope);
  let preview = '"[unserializable]"';
  let byteLength = 0;
  try {
    const serialized = JSON.stringify(raw) ?? '';
    preview = serialized.slice(0, 4_096);
    byteLength = serialized.length;
  } catch {
    // keep fallback preview
  }
  const id = `quarantine_legacy_root_${norm}_${reason}`;
  return {
    id,
    rawId: id,
    name: 'Recovered Legacy Data',
    reason,
    quarantinedAt: new Date().toISOString(),
    rawBytesLength: byteLength,
    rawJsonPreview: preview,
    extractedBlobKeys: extractLegacyBlobKeysBasic(raw),
  };
}

function getQuarantineDedupKey(entry: unknown): string {
  if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
    const rec = entry as { id?: unknown };
    if (typeof rec.id === 'string' && rec.id.trim()) {
      return `id:${rec.id.trim()}`;
    }
  }
  try {
    return `raw:${JSON.stringify(entry) ?? 'undefined'}`;
  } catch {
    return `raw:unserializable:${String(entry)}`;
  }
}

function dedupQuarantineRecords(existing: unknown, incoming: unknown[]): unknown[] {
  const out: unknown[] = [];
  const indexByKey = new Map<string, number>();

  const pushUnique = (entry: unknown, mergeIfExists: boolean) => {
    const key = getQuarantineDedupKey(entry);
    const existingIdx = indexByKey.get(key);
    if (existingIdx !== undefined) {
      if (
        mergeIfExists &&
        out[existingIdx] &&
        typeof out[existingIdx] === 'object' &&
        !Array.isArray(out[existingIdx]) &&
        entry &&
        typeof entry === 'object' &&
        !Array.isArray(entry)
      ) {
        const cur = out[existingIdx] as Record<string, unknown>;
        const inc = entry as Record<string, unknown>;
        if (Array.isArray(cur.extractedBlobKeys) || Array.isArray(inc.extractedBlobKeys)) {
          const union = new Set<string>();
          for (const k of Array.isArray(cur.extractedBlobKeys) ? cur.extractedBlobKeys : []) {
            if (typeof k === 'string' && k.trim()) union.add(k.trim());
          }
          for (const k of Array.isArray(inc.extractedBlobKeys) ? inc.extractedBlobKeys : []) {
            if (typeof k === 'string' && k.trim()) union.add(k.trim());
          }
          out[existingIdx] = { ...cur, extractedBlobKeys: Array.from(union) };
        }
      }
      return;
    }
    indexByKey.set(key, out.length);
    out.push(entry);
  };

  if (Array.isArray(existing)) {
    for (const item of existing) pushUnique(item, false);
  } else if (existing !== undefined && existing !== null) {
    pushUnique(existing, false);
  }

  for (const item of incoming) pushUnique(item, true);
  return out;
}

/**
 * One-way scoped IndexedDB key migration from `kagit:*` to `inktrope:*`.
 * Adapts legacy `StudioProject[]` records via the caller's `adaptItems` callback,
 * persists BOTH valid actors and quarantined/corrupt records (including non-array roots)
 * BEFORE deleting legacy keys, moves blobs/tombstones/quarantine/dirty flags without
 * overwriting existing canonical entries, and guarantees zero silent data loss on write failure.
 */
export async function migrateLegacyIdbKeysForScope(
  scope: VaultScope,
  kv: LegacyIdbKvAdapter,
  adaptItems?: (raw: unknown) => unknown[] | LegacyIdbAdaptResult
): Promise<LegacyIdbMigrationResult> {
  const legacy = getLegacyIdbKeysForScope(scope);
  const canonical = getCanonicalIdbKeysForScope(scope);
  let migratedCount = 0;

  try {
    // 1. Migrate projects -> actors + merge quarantined records BEFORE deleting legacy keys
    const legacyItems = await kv.get(legacy.itemsKey);
    const legacyQuarantine = await kv.get(legacy.quarantineKey);
    const incomingQuarantine: unknown[] = [];
    if (Array.isArray(legacyQuarantine)) {
      incomingQuarantine.push(...legacyQuarantine);
    } else if (legacyQuarantine !== undefined && legacyQuarantine !== null) {
      incomingQuarantine.push(
        createCorruptLegacyQuarantineRecord(scope, legacyQuarantine, 'corrupt_legacy_quarantine_root')
      );
    }

    if (legacyItems !== undefined) {
      let nextValidItems: unknown[] = [];
      let quarantinedFromItems: unknown[] = [];
      if (adaptItems) {
        const adapted = adaptItems(legacyItems);
        if (Array.isArray(adapted)) {
          nextValidItems = adapted;
        } else if (adapted && typeof adapted === 'object') {
          nextValidItems = Array.isArray(adapted.items) ? adapted.items : [];
          quarantinedFromItems = Array.isArray(adapted.quarantined) ? adapted.quarantined : [];
        }
      } else if (Array.isArray(legacyItems)) {
        nextValidItems = legacyItems;
      } else {
        quarantinedFromItems = [
          createCorruptLegacyQuarantineRecord(scope, legacyItems, 'corrupt_legacy_items_root'),
        ];
      }

      const existingCanonical = await kv.get(canonical.itemsKey);
      if (existingCanonical === undefined) {
        await kv.set(canonical.itemsKey, nextValidItems);
      }

      incomingQuarantine.push(...quarantinedFromItems);
      if (incomingQuarantine.length > 0) {
        const existingQuarantine = await kv.get(canonical.quarantineKey);
        const mergedQuarantine = dedupQuarantineRecords(existingQuarantine, incomingQuarantine);
        await kv.set(canonical.quarantineKey, mergedQuarantine);
      }

      // Delete legacy.itemsKey ONLY AFTER both valid and quarantine writes succeeded
      await kv.del(legacy.itemsKey);
      migratedCount += 1;

      if (legacyQuarantine !== undefined) {
        await kv.del(legacy.quarantineKey);
        migratedCount += 1;
      }
    } else if (legacyQuarantine !== undefined) {
      if (incomingQuarantine.length > 0) {
        const existingQuarantine = await kv.get(canonical.quarantineKey);
        const mergedQuarantine = dedupQuarantineRecords(existingQuarantine, incomingQuarantine);
        await kv.set(canonical.quarantineKey, mergedQuarantine);
      }
      await kv.del(legacy.quarantineKey);
      migratedCount += 1;
    }

    // 2. Migrate tombstones & dirty flags
    for (const pair of [
      [legacy.tombstonesKey, canonical.tombstonesKey],
      [legacy.dirtyKey, canonical.dirtyKey],
    ] as const) {
      const [oldKey, newKey] = pair;
      const val = await kv.get(oldKey);
      if (val !== undefined) {
        const existing = await kv.get(newKey);
        if (existing === undefined) {
          await kv.set(newKey, val);
        }
        await kv.del(oldKey);
        migratedCount += 1;
      }
    }

    // 3. Migrate scoped binary blobs (`kagit:blob:*` / `kagit:u:<uid>:blob:*`)
    const allKeys = await kv.keys();
    for (const rawKey of allKeys) {
      if (typeof rawKey !== 'string' || !rawKey.startsWith(legacy.blobPrefix)) continue;
      const suffix = rawKey.slice(legacy.blobPrefix.length);
      if (!suffix) continue;
      const nextKey = `${canonical.blobPrefix}${suffix}`;
      const existing = await kv.get(nextKey);
      if (existing === undefined) {
        const blobVal = await kv.get(rawKey);
        if (blobVal !== undefined) {
          await kv.set(nextKey, blobVal);
        }
      }
      await kv.del(rawKey);
      migratedCount += 1;
    }

    return { migratedCount, migratedOk: true };
  } catch {
    // Best-effort migration; caller falls back cleanly without losing unmigrated legacy keys
    return { migratedCount, migratedOk: false };
  }
}

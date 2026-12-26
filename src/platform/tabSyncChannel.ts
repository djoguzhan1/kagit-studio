import { toUserVaultScope, type VaultScope } from '../types/studio';

/**
 * Rank-1 Cross-Tab Synchronization, Echo-Free Broadcast Ring & Leader Lock (`VETO-S1-06`, `VETO-S1-07`).
 * Strictly leaf-safe (`Tarjan SCC = 0`): imports ONLY Rank-0 types/helpers (`../types/studio`)
 * and communicates upward via listener/responder registration.
 */

import {
  CANONICAL_TAB_LOCK_PREFIX,
  CANONICAL_TAB_SYNC_FALLBACK_KEY,
  migrateLegacyWebStorageOnce,
} from './legacyStorageMigration';

export const TAB_SYNC_CHANNEL_NAME = 'inktrope:auth-sync' as const;
const TAB_SYNC_STORAGE_FALLBACK_KEY = CANONICAL_TAB_SYNC_FALLBACK_KEY;
const TAB_LOCK_STORAGE_PREFIX = CANONICAL_TAB_LOCK_PREFIX;
const MSG_RING_CAPACITY = 128;
const FALLBACK_LOCK_LEASE_MS = 5_000;

export type AuthScopeChangeReason =
  | 'login'
  | 'logout'
  | 'account_deleted'
  | 'session_switched'
  | 'kvkk_cleared';

export type TabSyncPayload =
  | {
      type: 'AUTH_SCOPE_CHANGED';
      prevScope: VaultScope;
      nextScope: VaultScope;
      userId: string | null;
      reason: AuthScopeChangeReason;
    }
  | {
      type: 'PROJECTS_UPDATED';
      scope: VaultScope;
      digest: string;
      updatedProjectIds?: string[];
    }
  | {
      type: 'PROJECT_DELETED';
      scope: VaultScope;
      projectId: string;
      deletedAt: string;
    }
  | {
      type: 'REQUEST_TABS_FLUSH';
      requestId: string;
      scope: VaultScope;
    }
  | {
      type: 'TAB_FLUSH_ACK';
      requestId: string;
      scope: VaultScope;
      flushed: boolean;
      hasUnsyncedCanvas: boolean;
      busyProjectId?: string | null;
      busyFrameId?: string | null;
    };

export type TabSyncEnvelope = TabSyncPayload & {
  msgId: string;
  senderTabId: string;
  sentAt: number;
};

export type TabSyncListener = (envelope: TabSyncEnvelope) => void;

export interface TabFlushAckSummary {
  senderTabId: string;
  flushed: boolean;
  hasUnsyncedCanvas: boolean;
  busyProjectId: string | null;
  busyFrameId: string | null;
}

export interface RequestOtherTabsFlushResult {
  ackCount: number;
  anyHasUnsyncedCanvas: boolean;
  acks: TabFlushAckSummary[];
}

export type TabFlushResponder = (req: {
  requestId: string;
  scope: VaultScope;
  senderTabId: string;
}) => Promise<{
  flushed: boolean;
  hasUnsyncedCanvas: boolean;
  busyProjectId?: string | null;
  busyFrameId?: string | null;
}>;

function randomId(prefix: string): string {
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      return `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 16)}`;
    }
  } catch {
    // ignore
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

let currentTabId = randomId('tab');

const seenMsgRing: string[] = [];
const seenMsgSet = new Set<string>();
const listeners = new Set<TabSyncListener>();
let flushResponder: TabFlushResponder | null = null;

let broadcastChannelInstance: BroadcastChannel | null = null;
let transportInitialized = false;
let usingStorageFallback = false;
let storageEventHandler: ((ev: StorageEvent) => void) | null = null;

function recordSeenMsgId(msgId: string): boolean {
  if (!msgId || seenMsgSet.has(msgId)) {
    return false;
  }
  if (seenMsgRing.length >= MSG_RING_CAPACITY) {
    const oldest = seenMsgRing.shift();
    if (oldest !== undefined) {
      seenMsgSet.delete(oldest);
    }
  }
  seenMsgRing.push(msgId);
  seenMsgSet.add(msgId);
  return true;
}

function isValidEnvelope(raw: unknown): raw is TabSyncEnvelope {
  if (!raw || typeof raw !== 'object') return false;
  const obj = raw as Record<string, unknown>;
  if (typeof obj.msgId !== 'string' || !obj.msgId) return false;
  if (typeof obj.senderTabId !== 'string' || !obj.senderTabId) return false;
  if (typeof obj.type !== 'string') return false;
  return (
    obj.type === 'AUTH_SCOPE_CHANGED' ||
    obj.type === 'PROJECTS_UPDATED' ||
    obj.type === 'PROJECT_DELETED' ||
    obj.type === 'REQUEST_TABS_FLUSH' ||
    obj.type === 'TAB_FLUSH_ACK'
  );
}

function dispatchIncomingEnvelope(raw: unknown): void {
  if (!isValidEnvelope(raw)) return;
  if (raw.senderTabId === currentTabId) return;
  if (!recordSeenMsgId(raw.msgId)) return;

  if (raw.type === 'REQUEST_TABS_FLUSH' && flushResponder) {
    const responder = flushResponder;
    const reqScope = toUserVaultScope(raw.scope);
    void Promise.resolve()
      .then(() =>
        responder({
          requestId: raw.requestId,
          scope: reqScope,
          senderTabId: raw.senderTabId,
        })
      )
      .then((ack) => {
        publishTabSyncMessage({
          type: 'TAB_FLUSH_ACK',
          requestId: raw.requestId,
          scope: reqScope,
          flushed: Boolean(ack.flushed),
          hasUnsyncedCanvas: Boolean(ack.hasUnsyncedCanvas),
          busyProjectId: ack.busyProjectId ?? null,
          busyFrameId: ack.busyFrameId ?? null,
        });
      })
      .catch(() => {
        publishTabSyncMessage({
          type: 'TAB_FLUSH_ACK',
          requestId: raw.requestId,
          scope: reqScope,
          flushed: false,
          hasUnsyncedCanvas: true,
          busyProjectId: null,
          busyFrameId: null,
        });
      });
  }

  for (const listener of Array.from(listeners)) {
    try {
      listener(raw);
    } catch {
      // Fault-isolated: one subscriber throwing never blocks sibling listeners
    }
  }
}

function ensureTransportInitialized(): void {
  if (transportInitialized) return;
  transportInitialized = true;
  migrateLegacyWebStorageOnce();

  // VETO-S1-06: Single-transport rule — prefer BroadcastChannel exclusively when supported;
  // fall back to `storage` events ONLY when BroadcastChannel is unavailable!
  if (typeof BroadcastChannel !== 'undefined') {
    try {
      const bc = new BroadcastChannel(TAB_SYNC_CHANNEL_NAME);
      bc.onmessage = (ev: MessageEvent) => {
        dispatchIncomingEnvelope(ev?.data);
      };
      broadcastChannelInstance = bc;
      usingStorageFallback = false;
      return;
    } catch {
      broadcastChannelInstance = null;
    }
  }

  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    usingStorageFallback = true;
    storageEventHandler = (ev: StorageEvent) => {
      if (ev.key !== TAB_SYNC_STORAGE_FALLBACK_KEY || !ev.newValue) return;
      try {
        const parsed: unknown = JSON.parse(ev.newValue);
        dispatchIncomingEnvelope(parsed);
      } catch {
        // ignore malformed storage payload
      }
    };
    window.addEventListener('storage', storageEventHandler);
  }
}

export function getCurrentTabId(): string {
  return currentTabId;
}

/**
 * Computes a fast deterministic `id:updatedAt` digest across a project list so
 * cross-tab sync suppresses redundant writes & infinite ping-pong loops (`VETO-S1-06`).
 */
export function computeProjectsDigest(
  projects: ReadonlyArray<{ id: string; updatedAt?: string }>
): string {
  if (!projects || projects.length === 0) return 'empty';
  return projects
    .map((p) => `${p.id}:${p.updatedAt ?? ''}`)
    .sort()
    .join('|');
}

export function subscribeTabSync(listener: TabSyncListener): () => void {
  ensureTransportInitialized();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function registerTabFlushResponder(responder: TabFlushResponder | null): () => void {
  ensureTransportInitialized();
  flushResponder = responder;
  return () => {
    if (flushResponder === responder) {
      flushResponder = null;
    }
  };
}

export function publishTabSyncMessage(payload: TabSyncPayload): TabSyncEnvelope | null {
  ensureTransportInitialized();
  const envelope: TabSyncEnvelope = {
    ...payload,
    msgId: randomId('msg'),
    senderTabId: currentTabId,
    sentAt: Date.now(),
  };
  recordSeenMsgId(envelope.msgId);

  if (broadcastChannelInstance) {
    try {
      broadcastChannelInstance.postMessage(envelope);
      return envelope;
    } catch {
      // Channel closed or restricted
    }
  }

  if (usingStorageFallback) {
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(TAB_SYNC_STORAGE_FALLBACK_KEY, JSON.stringify(envelope));
        return envelope;
      }
    } catch {
      // ignore QuotaExceededError / SecurityError
    }
  }

  return null;
}

/**
 * Broadcasts `REQUEST_TABS_FLUSH` before sign-out or scope switch so open sibling tabs flush
 * active strokes (`VETO-S1-07`). Never blocks longer than `timeoutMs` (default `250 ms`), and
 * resolves in `0 ms` in non-browser unit-test runtimes where no sibling tabs can exist.
 */
export async function requestOtherTabsFlush(
  timeoutMs = 250,
  scope: VaultScope = 'guest'
): Promise<RequestOtherTabsFlushResult> {
  ensureTransportInitialized();
  const normalizedScope = toUserVaultScope(scope);

  if (!broadcastChannelInstance && !usingStorageFallback) {
    return { ackCount: 0, anyHasUnsyncedCanvas: false, acks: [] };
  }

  const requestId = randomId('flush');
  const acks: TabFlushAckSummary[] = [];

  return new Promise<RequestOtherTabsFlushResult>((resolve) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const finish = () => {
      if (settled) return;
      settled = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      unsub();
      resolve({
        ackCount: acks.length,
        anyHasUnsyncedCanvas: acks.some((a) => a.hasUnsyncedCanvas || !a.flushed),
        acks,
      });
    };

    const unsub = subscribeTabSync((env) => {
      if (env.type !== 'TAB_FLUSH_ACK' || env.requestId !== requestId) return;
      if (acks.some((a) => a.senderTabId === env.senderTabId)) return;
      acks.push({
        senderTabId: env.senderTabId,
        flushed: env.flushed,
        hasUnsyncedCanvas: env.hasUnsyncedCanvas,
        busyProjectId: env.busyProjectId ?? null,
        busyFrameId: env.busyFrameId ?? null,
      });
    });

    const sent = publishTabSyncMessage({
      type: 'REQUEST_TABS_FLUSH',
      requestId,
      scope: normalizedScope,
    });

    if (!sent || timeoutMs <= 0) {
      finish();
      return;
    }

    timer = setTimeout(finish, Math.min(2_000, Math.max(10, timeoutMs)));
  });
}

export interface CrossTabSyncLockOptions {
  /** When true (default), skips execution immediately if another tab already holds the lock. */
  ifAvailable?: boolean;
  /** Maximum wait time when `ifAvailable === false` (default `8_000 ms`). */
  timeoutMs?: number;
}

/**
 * Coordinates single-leader cloud push across multiple tabs (`VETO-S1-06`).
 * Uses Web Locks API (`navigator.locks.request`) when available, falling back to a
 * short-lived `5_000 ms` `localStorage` lease or direct execution in restricted runtimes.
 */
export async function withCrossTabSyncLock<T>(
  key: string,
  fn: () => Promise<T>,
  opts?: CrossTabSyncLockOptions
): Promise<{ acquired: boolean; result?: T }> {
  const safeKey = `inktrope:sync:${key}`;
  const ifAvailable = opts?.ifAvailable !== false;
  const timeoutMs = opts?.timeoutMs ?? 8_000;

  const navLocks =
    typeof navigator !== 'undefined'
      ? (
          navigator as Navigator & {
            locks?: {
              request: <R>(
                name: string,
                options: { ifAvailable?: boolean; signal?: AbortSignal },
                callback: (lock: object | null) => Promise<R>
              ) => Promise<R>;
            };
          }
        ).locks
      : undefined;

  if (navLocks && typeof navLocks.request === 'function') {
    if (ifAvailable) {
      return navLocks.request(safeKey, { ifAvailable: true }, async (lock) => {
        if (!lock) return { acquired: false };
        const result = await fn();
        return { acquired: true, result };
      });
    }

    const abortCtrl = new AbortController();
    const timer = setTimeout(() => abortCtrl.abort(), timeoutMs);
    try {
      return await navLocks.request(safeKey, { signal: abortCtrl.signal }, async (lock) => {
        clearTimeout(timer);
        if (!lock) return { acquired: false };
        const result = await fn();
        return { acquired: true, result };
      });
    } catch (err) {
      if ((err as { name?: string })?.name === 'AbortError') {
        return { acquired: false };
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  // Fallback: 5s TTL lease in localStorage when Web Locks API is unavailable
  const storageKey = `${TAB_LOCK_STORAGE_PREFIX}${key}`;
  let claimedStorageLease = false;
  try {
    if (typeof localStorage !== 'undefined') {
      const now = Date.now();
      const rawExisting = localStorage.getItem(storageKey);
      if (rawExisting) {
        try {
          const parsed = JSON.parse(rawExisting) as { holder?: string; expiresAt?: number };
          if (
            parsed &&
            parsed.holder &&
            parsed.holder !== currentTabId &&
            typeof parsed.expiresAt === 'number' &&
            parsed.expiresAt > now
          ) {
            return { acquired: false };
          }
        } catch {
          // overwrite corrupt lease
        }
      }
      const leasePayload = JSON.stringify({
        holder: currentTabId,
        expiresAt: now + FALLBACK_LOCK_LEASE_MS,
      });
      localStorage.setItem(storageKey, leasePayload);
      const confirmRaw = localStorage.getItem(storageKey);
      if (confirmRaw && confirmRaw !== leasePayload) {
        return { acquired: false };
      }
      claimedStorageLease = true;
    }
  } catch {
    // Restricted storage (e.g. private WebView / Node test) -> proceed in single-tab mode
  }

  try {
    const result = await fn();
    return { acquired: true, result };
  } finally {
    if (claimedStorageLease) {
      try {
        const curRaw = localStorage.getItem(storageKey);
        if (curRaw) {
          const parsed = JSON.parse(curRaw) as { holder?: string };
          if (parsed?.holder === currentTabId) {
            localStorage.removeItem(storageKey);
          }
        }
      } catch {
        // ignore
      }
    }
  }
}

export function resetTabSyncChannelForTests(): void {
  if (broadcastChannelInstance) {
    try {
      broadcastChannelInstance.close();
    } catch {
      // ignore
    }
    broadcastChannelInstance = null;
  }
  if (storageEventHandler && typeof window !== 'undefined') {
    try {
      window.removeEventListener('storage', storageEventHandler);
    } catch {
      // ignore
    }
    storageEventHandler = null;
  }
  transportInitialized = false;
  usingStorageFallback = false;
  seenMsgRing.length = 0;
  seenMsgSet.clear();
  listeners.clear();
  flushResponder = null;
  currentTabId = randomId('tab');
}

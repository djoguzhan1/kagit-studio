/**
 * INKTROPE First-Party Cloud Auth, Session Seal & Honest Delta Sync Client.
 * - Strictly optional: guest mode runs 100% locally with zero network dependency.
 * - Uses first-party HttpOnly; Secure; SameSite=Lax cookies on /api/* + client Session Seal (`inktrope:session-seal:v1`)
 *   with automatic one-way migration from legacy keys via `legacyStorageMigration.ts`.
 * - Adapts remote D1 legacy `StudioProject` payloads deterministically into `InktropeActor`.
 */

import type {
  CloudSyncStatus,
  GoogleOAuthLinkPromptState,
  InktropeActor,
  StudioLocale,
} from '../types/studio';
import { translate, type TranslationKey } from '../i18n/translations';
import { scopeEpochGuard } from './scopeEpochGuard';
import { adaptLegacyStudioProjectToActor } from './actorSchemaValidator';
import {
  CANONICAL_GOOGLE_ENABLED_KEY,
  CANONICAL_PENDING_LOGOUT_KEY,
  CANONICAL_SEAL_MIGRATED_KEY,
  CANONICAL_SESSION_SEAL_KEY,
  migrateLegacyWebStorageOnce,
} from './legacyStorageMigration';
import {
  collectAllReferencedBlobKeys,
  isActorDirtyLocally,
  isBlobDirtyForScope,
  loadBlobForScope,
  loadLocalTombstones,
  makeId,
  markActorDirtyInTab,
  markActorsCleanInScope,
  markBlobClean,
  recordLocalTombstone,
  removeLocalTombstone,
  saveBlobForExactScope,
} from './db';

export type { CloudSyncStatus };

export interface CloudUser {
  id: string;
  email: string;
  name: string;
  avatarUrl: string | null;
  hasGoogle: boolean;
  hasPassword: boolean;
  createdAt: number;
}

export interface AuthMeResult {
  user: CloudUser | null;
  googleEnabled: boolean;
  apiAvailable: boolean;
}

export type CloudSyncErrorCode =
  | 'offline'
  | 'auth_expired'
  | 'session_mismatch'
  | 'quota_exceeded'
  | 'missing_referenced_blob'
  | 'rate_limited'
  | 'server_error';

export interface CloudPushResult {
  ok: boolean;
  status: CloudSyncStatus;
  code?: CloudSyncErrorCode;
  errorKey?: TranslationKey;
  uploadedProjects: number;
  uploadedBlobs: number;
  deletedTombstones: number;
  missingBlobKeys?: string[];
}

export interface CloudVaultSyncResult {
  ok: boolean;
  status: CloudSyncStatus;
  code?: CloudSyncErrorCode;
  errorKey?: TranslationKey;
  mergedActors: InktropeActor[];
  changedLocally: boolean;
  forkedOfflineCopies: number;
  totalBlobBytes: number;
  missingBlobKeys?: string[];
}

interface CloudRemoteTombstone {
  id?: string;
  projectId?: string;
  deletedAt?: string;
}

interface CloudProjectsResponse {
  projects: Array<{
    id: string;
    name: string;
    updatedAt: string;
    project: unknown;
  }>;
  tombstones?: CloudRemoteTombstone[];
  blobKeys: string[];
  totalBlobBytes: number;
}

export const SESSION_SEAL_STORAGE_KEY = CANONICAL_SESSION_SEAL_KEY;
export const SEAL_MIGRATED_STORAGE_KEY = CANONICAL_SEAL_MIGRATED_KEY;
export const PENDING_LOGOUT_STORAGE_KEY = CANONICAL_PENDING_LOGOUT_KEY;
export const GOOGLE_ENABLED_HINT_STORAGE_KEY = CANONICAL_GOOGLE_ENABLED_KEY;

const MAX_SINGLE_CLOUD_BLOB_BYTES = 4 * 1024 * 1024;
const CLOUD_REQUEST_TIMEOUT_MS = 20_000;

const uploadedBlobCache = new Map<string, Set<string>>();
const pushedActorStamp = new Map<string, Map<string, string>>();
const pushedTombstoneCache = new Map<string, Set<string>>();
const memorySealFallback = new Map<string, string>();
let lastKnownGoogleEnabled = false;

function resolveActiveUiLocale(): StudioLocale {
  try {
    if (typeof document !== 'undefined') {
      const lang = document.documentElement.getAttribute('lang');
      if (lang === 'en') return 'en';
    }
  } catch {
    // ignore
  }
  return 'tr';
}

function safeStorageGet(key: string): string | null {
  migrateLegacyWebStorageOnce();
  if (typeof localStorage !== 'undefined') {
    try {
      return localStorage.getItem(key);
    } catch {
      // Restricted storage fallback
    }
  }
  return memorySealFallback.get(key) ?? null;
}

function safeStorageSet(key: string, value: string): void {
  memorySealFallback.set(key, value);
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(key, value);
    }
  } catch {
    // ignore
  }
}

function safeStorageRemove(key: string): void {
  memorySealFallback.delete(key);
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(key);
    }
  } catch {
    // ignore
  }
}

export function stampSessionSeal(userId: string): void {
  const clean = userId.trim();
  if (!clean || clean === 'guest') return;
  safeStorageSet(SESSION_SEAL_STORAGE_KEY, clean);
  safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
  safeStorageRemove(PENDING_LOGOUT_STORAGE_KEY);
}

export function getStampedSessionSealUserId(): string | null {
  const val = safeStorageGet(SESSION_SEAL_STORAGE_KEY)?.trim() ?? '';
  return val && val !== 'guest' ? val : null;
}

export function hasPendingLogoutSeal(): boolean {
  return safeStorageGet(PENDING_LOGOUT_STORAGE_KEY) === '1';
}

function setRememberedGoogleEnabled(enabled: boolean): boolean {
  const clean = Boolean(enabled);
  lastKnownGoogleEnabled = clean;
  safeStorageSet(GOOGLE_ENABLED_HINT_STORAGE_KEY, clean ? '1' : '0');
  return clean;
}

export function getRememberedGoogleEnabled(): boolean {
  const stored = safeStorageGet(GOOGLE_ENABLED_HINT_STORAGE_KEY);
  if (stored === '1') return true;
  if (stored === '0') return false;
  return lastKnownGoogleEnabled;
}

function hasOAuthLinkPromptInWindowUrl(): boolean {
  if (typeof window === 'undefined' || !window.location?.search) return false;
  try {
    return new URLSearchParams(window.location.search).get('auth') === 'link_prompt';
  } catch {
    return false;
  }
}

export function markSessionUnsealedOnLocalWipe(): void {
  safeStorageRemove(SESSION_SEAL_STORAGE_KEY);
  safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
  safeStorageSet(PENDING_LOGOUT_STORAGE_KEY, '1');
}

export interface FlushPendingLogoutOptions {
  preserveOAuthLink?: boolean;
  timeoutMs?: number;
}

export async function flushPendingLogoutToServer(
  opts?: FlushPendingLogoutOptions
): Promise<boolean> {
  const preserveOAuthLink = opts?.preserveOAuthLink === true;
  const timeoutMs = opts?.timeoutMs ?? 4_000;
  try {
    const res = await fetchWithTimeout(
      '/api/auth/logout',
      {
        method: 'POST',
        credentials: 'same-origin',
        ...(preserveOAuthLink ? { headers: { 'X-Preserve-OAuth-Link': '1' } } : {}),
      },
      timeoutMs
    );
    if (res.ok) {
      safeStorageRemove(PENDING_LOGOUT_STORAGE_KEY);
      const logoutJson = await parseJsonSafe<{ ok?: boolean; googleEnabled?: boolean }>(res);
      if (typeof logoutJson?.googleEnabled === 'boolean') {
        setRememberedGoogleEnabled(logoutJson.googleEnabled);
      }
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

export async function dismissGoogleOAuthLinkChallenge(): Promise<void> {
  if (getStampedSessionSealUserId()) return;
  try {
    const res = await fetchWithTimeout(
      '/api/auth/logout',
      { method: 'POST', credentials: 'same-origin' },
      4_000
    );
    if (res.ok) {
      const logoutJson = await parseJsonSafe<{ ok?: boolean; googleEnabled?: boolean }>(res);
      if (typeof logoutJson?.googleEnabled === 'boolean') {
        setRememberedGoogleEnabled(logoutJson.googleEnabled);
      }
    }
  } catch {
    // ignore
  }
}

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('online', () => {
    if (hasPendingLogoutSeal() && !getStampedSessionSealUserId()) {
      void flushPendingLogoutToServer({ preserveOAuthLink: true });
    }
  });
}

scopeEpochGuard.registerSessionPurgeHook((_prevScope, nextScope) => {
  if (nextScope === 'guest') {
    memorySealFallback.delete(SESSION_SEAL_STORAGE_KEY);
  }
});

export function resetCloudSyncMemo(userId?: string): void {
  if (userId) {
    uploadedBlobCache.delete(userId);
    pushedActorStamp.delete(userId);
    pushedTombstoneCache.delete(userId);
  } else {
    uploadedBlobCache.clear();
    pushedActorStamp.clear();
    pushedTombstoneCache.clear();
    lastKnownGoogleEnabled = false;
    safeStorageRemove(GOOGLE_ENABLED_HINT_STORAGE_KEY);
  }
}

function getUserBlobMemo(userId: string): Set<string> {
  let set = uploadedBlobCache.get(userId);
  if (!set) {
    set = new Set();
    uploadedBlobCache.set(userId, set);
  }
  return set;
}

function getUserStampMemo(userId: string): Map<string, string> {
  let map = pushedActorStamp.get(userId);
  if (!map) {
    map = new Map();
    pushedActorStamp.set(userId, map);
  }
  return map;
}

function getUserPushedTombstoneSet(userId: string): Set<string> {
  let set = pushedTombstoneCache.get(userId);
  if (!set) {
    set = new Set();
    pushedTombstoneCache.set(userId, set);
  }
  return set;
}

export function isActorSyncedInCloudMemo(
  userId: string,
  actorId: string,
  updatedAt: string
): boolean {
  const stamp = getUserStampMemo(userId).get(actorId);
  return stamp !== undefined && stamp === updatedAt;
}

function buildExpectedUserHeaders(
  userId: string | null | undefined,
  extra?: Record<string, string>
): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const clean = typeof userId === 'string' ? userId.trim() : '';
  if (clean && clean !== 'guest') {
    headers['X-Expected-User-Id'] = clean;
  }
  return headers;
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs = CLOUD_REQUEST_TIMEOUT_MS,
  externalSignal?: AbortSignal
): Promise<Response> {
  if (externalSignal?.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
  const controller = new AbortController();
  const onExternalAbort = () => controller.abort();
  externalSignal?.addEventListener('abort', onExternalAbort, { once: true });
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener('abort', onExternalAbort);
  }
}

async function parseJsonSafe<T>(res: Response): Promise<T | null> {
  try {
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

function sanitizeServerAuthErrorMessage(
  rawError: string | undefined,
  status: number,
  fallbackKey: TranslationKey,
  code?: string
): string {
  const locale = resolveActiveUiLocale();
  if (status === 401 && fallbackKey === 'cloudOAuthLinkExpired') {
    return translate(locale, 'cloudOAuthLinkExpired');
  }
  if (
    status === 409 &&
    (code === 'session_user_mismatch' ||
      code === 'account_mismatch' ||
      fallbackKey === 'cloudErrSessionMismatch')
  ) {
    return translate(locale, 'cloudErrSessionMismatch');
  }
  if (status === 413 || status === 507) {
    return translate(locale, 'cloudErrQuotaExceeded');
  }
  if (rawError && typeof rawError === 'string') {
    const trimmed = rawError.trim();
    const hasRawBrowserJargon =
      /failed to fetch|networkerror|load failed|domexception|abortcontroller|sqlite|d1_error|stack trace/i.test(
        trimmed
      );
    if (trimmed && !hasRawBrowserJargon) {
      return trimmed;
    }
  }
  return translate(locale, fallbackKey);
}

export function classifyCloudHttpFailure(
  status: number,
  body: { error?: string; code?: string } | null
): {
  status: CloudSyncStatus;
  code: CloudSyncErrorCode;
  errorKey: TranslationKey;
} {
  const errCode = body?.code ?? '';
  const errText = body?.error ?? '';

  if (status === 401 || status === 403) {
    return { status: 'auth-expired', code: 'auth_expired', errorKey: 'cloudErrAuthExpired' };
  }
  if (
    status === 409 &&
    (errCode === 'session_user_mismatch' || errCode === 'account_mismatch')
  ) {
    return {
      status: 'conflict-recovered',
      code: 'session_mismatch',
      errorKey: 'cloudErrSessionMismatch',
    };
  }
  if (
    status === 413 ||
    status === 507 ||
    errCode === 'quota_exceeded' ||
    ((status === 400 || status === 409 || status === 422) &&
      /kota|quota|limit|sınır|50/i.test(errText))
  ) {
    return {
      status: 'quota-exceeded',
      code: 'quota_exceeded',
      errorKey: 'cloudErrQuotaExceeded',
    };
  }
  if (status === 429) {
    return {
      status: 'offline-pending',
      code: 'rate_limited',
      errorKey: 'cloudErrServerGeneric',
    };
  }
  return { status: 'error', code: 'server_error', errorKey: 'cloudErrServerGeneric' };
}

function classifyCloudNetworkException(): {
  status: CloudSyncStatus;
  code: CloudSyncErrorCode;
  errorKey: TranslationKey;
} {
  return {
    status: 'offline-pending',
    code: 'offline',
    errorKey: 'cloudErrNetworkOffline',
  };
}

export interface FetchAuthMeOptions {
  isOAuthCallback?: boolean;
  preserveOAuthLinkChallenge?: boolean;
}

export async function fetchAuthMe(opts?: FetchAuthMeOptions): Promise<AuthMeResult> {
  const isOAuthCallback = opts?.isOAuthCallback === true;
  const preserveOAuthLinkChallenge =
    opts?.preserveOAuthLinkChallenge === true || hasOAuthLinkPromptInWindowUrl();
  const pendingLogout = hasPendingLogoutSeal();
  const sealedUid = getStampedSessionSealUserId();
  const sealMigrated = safeStorageGet(SEAL_MIGRATED_STORAGE_KEY) === '1';

  if (preserveOAuthLinkChallenge) {
    if (!isOAuthCallback && pendingLogout) {
      await flushPendingLogoutToServer({ preserveOAuthLink: true, timeoutMs: 4_000 });
    }
    try {
      const res = await fetchWithTimeout(
        '/api/auth/me',
        { method: 'GET', credentials: 'omit', cache: 'no-store' },
        10_000
      );
      const ct = res.headers.get('content-type') || '';
      if (!res.ok || !ct.includes('application/json')) {
        return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
      }
      const data = await parseJsonSafe<{ user?: CloudUser | null; googleEnabled?: boolean }>(res);
      if (!data) {
        return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
      }
      if (typeof data.googleEnabled === 'boolean') {
        setRememberedGoogleEnabled(data.googleEnabled);
      }
      return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: true };
    } catch {
      return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
    }
  }

  if (!isOAuthCallback && (pendingLogout || (!sealedUid && sealMigrated))) {
    const sweptOk = await flushPendingLogoutToServer({ preserveOAuthLink: true, timeoutMs: 4_000 });
    return {
      user: null,
      googleEnabled: getRememberedGoogleEnabled(),
      apiAvailable: sweptOk,
    };
  }

  try {
    const res = await fetchWithTimeout(
      '/api/auth/me',
      { method: 'GET', credentials: 'same-origin', cache: 'no-store' },
      10_000
    );
    const ct = res.headers.get('content-type') || '';
    if (!res.ok || !ct.includes('application/json')) {
      return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
    }
    const data = await parseJsonSafe<{ user?: CloudUser | null; googleEnabled?: boolean }>(res);
    if (!data) {
      return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
    }

    if (typeof data.googleEnabled === 'boolean') {
      setRememberedGoogleEnabled(data.googleEnabled);
    }
    if (data.user) {
      stampSessionSeal(data.user.id);
    } else {
      safeStorageRemove(SESSION_SEAL_STORAGE_KEY);
      safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
    }

    return {
      user: data.user ?? null,
      googleEnabled: getRememberedGoogleEnabled(),
      apiAvailable: true,
    };
  } catch {
    return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
  }
}

export async function registerWithEmail(payload: {
  email: string;
  password: string;
  name?: string;
}): Promise<{ user: CloudUser; googleEnabled: boolean }> {
  const locale = resolveActiveUiLocale();
  let res: Response;
  try {
    res = await fetchWithTimeout('/api/auth/register', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  } catch {
    throw new Error(translate(locale, 'cloudErrNetworkOffline'));
  }

  const data = await parseJsonSafe<{
    user?: CloudUser;
    googleEnabled?: boolean;
    error?: string;
    code?: string;
  }>(res);
  if (!res.ok || !data?.user) {
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed', data?.code)
    );
  }
  if (typeof data.googleEnabled === 'boolean') {
    setRememberedGoogleEnabled(data.googleEnabled);
  }
  stampSessionSeal(data.user.id);
  return { user: data.user, googleEnabled: getRememberedGoogleEnabled() };
}

export async function loginWithEmail(payload: {
  email: string;
  password: string;
}): Promise<{ user: CloudUser; googleEnabled: boolean }> {
  const locale = resolveActiveUiLocale();
  let res: Response;
  try {
    res = await fetchWithTimeout('/api/auth/login', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  } catch {
    throw new Error(translate(locale, 'cloudErrNetworkOffline'));
  }

  const data = await parseJsonSafe<{
    user?: CloudUser;
    googleEnabled?: boolean;
    error?: string;
    code?: string;
  }>(res);
  if (!res.ok || !data?.user) {
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed', data?.code)
    );
  }
  if (typeof data.googleEnabled === 'boolean') {
    setRememberedGoogleEnabled(data.googleEnabled);
  }
  stampSessionSeal(data.user.id);
  return { user: data.user, googleEnabled: getRememberedGoogleEnabled() };
}

export async function logoutAccount(): Promise<{ ok: boolean; clearedRemotely: boolean }> {
  safeStorageRemove(SESSION_SEAL_STORAGE_KEY);
  safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
  try {
    const res = await fetchWithTimeout(
      '/api/auth/logout',
      { method: 'POST', credentials: 'same-origin' },
      8_000
    );
    if (res.ok) {
      safeStorageRemove(PENDING_LOGOUT_STORAGE_KEY);
      const logoutJson = await parseJsonSafe<{ ok?: boolean; googleEnabled?: boolean }>(res);
      if (typeof logoutJson?.googleEnabled === 'boolean') {
        setRememberedGoogleEnabled(logoutJson.googleEnabled);
      }
      return { ok: true, clearedRemotely: true };
    }
    safeStorageSet(PENDING_LOGOUT_STORAGE_KEY, '1');
    return { ok: false, clearedRemotely: false };
  } catch {
    safeStorageSet(PENDING_LOGOUT_STORAGE_KEY, '1');
    return { ok: false, clearedRemotely: false };
  }
}

export async function deleteCloudAccount(expectedUserId?: string): Promise<void> {
  const locale = resolveActiveUiLocale();
  const uid = expectedUserId ?? scopeEpochGuard.getSnapshot().activeScope;
  let res: Response;
  try {
    res = await fetchWithTimeout('/api/auth/account', {
      method: 'DELETE',
      credentials: 'same-origin',
      headers: buildExpectedUserHeaders(uid),
    });
  } catch {
    throw new Error(translate(locale, 'cloudErrNetworkOffline'));
  }

  if (!res.ok) {
    const data = await parseJsonSafe<{ error?: string; code?: string }>(res);
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrDeleteFailed', data?.code)
    );
  }

  safeStorageRemove(SESSION_SEAL_STORAGE_KEY);
  safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
  safeStorageRemove(PENDING_LOGOUT_STORAGE_KEY);
}

export function getGoogleLoginUrl(): string {
  return '/api/auth/google/start';
}

export async function fetchGoogleOAuthLinkStatus(): Promise<GoogleOAuthLinkPromptState> {
  try {
    const res = await fetchWithTimeout(
      '/api/auth/google/link-status',
      { method: 'GET', credentials: 'same-origin', cache: 'no-store' },
      8_000
    );
    if (!res.ok) return { pending: false };
    const data = await parseJsonSafe<{
      pending?: boolean;
      emailHint?: string;
      email?: string;
      hasExistingProjects?: boolean;
      expiresInSec?: number;
    }>(res);
    if (!data || data.pending === false) return { pending: false };
    return {
      pending: true,
      emailHint: data.emailHint ?? data.email,
      hasExistingProjects: data.hasExistingProjects ?? true,
      expiresInSec: data.expiresInSec,
    };
  } catch {
    return { pending: true, hasExistingProjects: true };
  }
}

export async function confirmGoogleOAuthLinkExisting(
  password: string
): Promise<{ user: CloudUser; googleEnabled: boolean }> {
  const locale = resolveActiveUiLocale();
  let res: Response;
  try {
    res = await fetchWithTimeout('/api/auth/google/link-existing', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password }),
    });
  } catch {
    throw new Error(translate(locale, 'cloudErrNetworkOffline'));
  }

  const data = await parseJsonSafe<{
    user?: CloudUser;
    googleEnabled?: boolean;
    error?: string;
    code?: string;
  }>(res);
  if (!res.ok || !data?.user) {
    if (res.status === 410 || data?.code === 'link_ticket_expired') {
      throw new Error(translate(locale, 'cloudOAuthLinkExpired'));
    }
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed', data?.code)
    );
  }

  const googleEnabled = setRememberedGoogleEnabled(
    typeof data.googleEnabled === 'boolean' ? data.googleEnabled : true
  );
  stampSessionSeal(data.user.id);
  return { user: data.user, googleEnabled };
}

export async function claimCleanGoogleOAuthAccount(): Promise<{
  user: CloudUser;
  googleEnabled: boolean;
}> {
  const locale = resolveActiveUiLocale();
  let res: Response;
  try {
    res = await fetchWithTimeout('/api/auth/google/claim-clean', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirmClean: true, confirmCleanVault: true }),
    });
  } catch {
    throw new Error(translate(locale, 'cloudErrNetworkOffline'));
  }

  const data = await parseJsonSafe<{
    user?: CloudUser;
    googleEnabled?: boolean;
    error?: string;
    code?: string;
  }>(res);
  if (!res.ok || !data?.user) {
    if (res.status === 410 || data?.code === 'link_ticket_expired') {
      throw new Error(translate(locale, 'cloudOAuthLinkExpired'));
    }
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed', data?.code)
    );
  }

  const googleEnabled = setRememberedGoogleEnabled(
    typeof data.googleEnabled === 'boolean' ? data.googleEnabled : true
  );
  stampSessionSeal(data.user.id);
  return { user: data.user, googleEnabled };
}

export async function deleteCloudActor(
  userId: string,
  actorId: string
): Promise<{ ok: boolean; status: CloudSyncStatus; errorKey?: TranslationKey }> {
  getUserStampMemo(userId).delete(actorId);
  try {
    const res = await fetchWithTimeout(`/api/cloud/projects/${encodeURIComponent(actorId)}`, {
      method: 'DELETE',
      credentials: 'same-origin',
      headers: buildExpectedUserHeaders(userId),
    });
    if (res.ok || res.status === 404) {
      getUserPushedTombstoneSet(userId).add(actorId);
      return { ok: true, status: 'synced' };
    }
    const body = await parseJsonSafe<{ error?: string; code?: string }>(res);
    const classified = classifyCloudHttpFailure(res.status, body);
    return { ok: false, status: classified.status, errorKey: classified.errorKey };
  } catch {
    const net = classifyCloudNetworkException();
    return { ok: false, status: net.status, errorKey: net.errorKey };
  }
}

function actorTimestamp(a: InktropeActor): number {
  const ms = Date.parse(a.updatedAt || a.createdAt || '');
  return Number.isFinite(ms) ? ms : 0;
}

function hasAnyDirtyBlobInActor(userId: string, actor: InktropeActor): boolean {
  const refs = collectAllReferencedBlobKeys([actor]);
  for (const k of refs) {
    if (isBlobDirtyForScope(userId, k)) return true;
  }
  return false;
}

/**
 * Full bidirectional vault sync for `userId` with honest status reporting,
 * deterministic legacy `StudioProject` read adaptation, tombstone propagation,
 * and clock-skew offline fork protection.
 */
export async function syncUserVault(
  userId: string,
  localActors: InktropeActor[],
  opts?: { signal?: AbortSignal; locale?: StudioLocale }
): Promise<CloudVaultSyncResult> {
  const locale = opts?.locale ?? resolveActiveUiLocale();
  const signal = opts?.signal;

  let res: Response;
  try {
    res = await fetchWithTimeout(
      '/api/cloud/projects',
      {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
        headers: buildExpectedUserHeaders(userId),
      },
      CLOUD_REQUEST_TIMEOUT_MS,
      signal
    );
  } catch {
    const net = classifyCloudNetworkException();
    return {
      ok: false,
      status: net.status,
      code: net.code,
      errorKey: net.errorKey,
      mergedActors: localActors,
      changedLocally: false,
      forkedOfflineCopies: 0,
      totalBlobBytes: 0,
    };
  }

  if (!res.ok) {
    const errBody = await parseJsonSafe<{ error?: string; code?: string }>(res);
    const classified = classifyCloudHttpFailure(res.status, errBody);
    return {
      ok: false,
      status: classified.status,
      code: classified.code,
      errorKey: classified.errorKey,
      mergedActors: localActors,
      changedLocally: false,
      forkedOfflineCopies: 0,
      totalBlobBytes: 0,
    };
  }

  const remote = await parseJsonSafe<CloudProjectsResponse>(res);
  if (!remote || !Array.isArray(remote.projects)) {
    return {
      ok: false,
      status: 'error',
      code: 'server_error',
      errorKey: 'cloudErrServerGeneric',
      mergedActors: localActors,
      changedLocally: false,
      forkedOfflineCopies: 0,
      totalBlobBytes: 0,
    };
  }

  const remoteBlobSet = getUserBlobMemo(userId);
  remoteBlobSet.clear();
  for (const k of remote.blobKeys || []) remoteBlobSet.add(k);

  const stampMemo = getUserStampMemo(userId);
  const pushedTombstones = getUserPushedTombstoneSet(userId);

  const localTombstones = await loadLocalTombstones(userId);
  const localTombstoneMap = new Map<string, string>();
  for (const t of localTombstones) {
    if (t.id) localTombstoneMap.set(t.id, t.deletedAt);
  }

  const remoteTombstoneMap = new Map<string, string>();
  for (const rt of remote.tombstones || []) {
    const tid = (rt.id ?? rt.projectId ?? '').trim();
    if (tid) remoteTombstoneMap.set(tid, rt.deletedAt || new Date().toISOString());
  }

  const localById = new Map(localActors.map((a) => [a.id, a]));
  const remoteById = new Map<string, InktropeActor>();
  for (const r of remote.projects || []) {
    const adapted = adaptLegacyStudioProjectToActor(r.project, locale);
    if (adapted) {
      remoteById.set(adapted.id, adapted);
    }
  }

  // 1. Push local tombstones to cloud
  for (const [tombId, tombDeletedAt] of localTombstoneMap.entries()) {
    if (localById.has(tombId)) continue;
    const remActor = remoteById.get(tombId);
    const tombMs = Date.parse(tombDeletedAt) || 0;
    const remMs = remActor ? actorTimestamp(remActor) : 0;

    if (remActor && remMs > tombMs + 1_000) {
      await removeLocalTombstone(userId, tombId);
      localTombstoneMap.delete(tombId);
      continue;
    }

    if (remActor || !pushedTombstones.has(tombId)) {
      try {
        const delRes = await fetchWithTimeout(
          `/api/cloud/projects/${encodeURIComponent(tombId)}`,
          {
            method: 'DELETE',
            credentials: 'same-origin',
            headers: buildExpectedUserHeaders(userId),
          },
          CLOUD_REQUEST_TIMEOUT_MS,
          signal
        );
        if (!delRes.ok && delRes.status !== 404) {
          const errBody = await parseJsonSafe<{ error?: string; code?: string }>(delRes);
          const classified = classifyCloudHttpFailure(delRes.status, errBody);
          return {
            ok: false,
            status: classified.status,
            code: classified.code,
            errorKey: classified.errorKey,
            mergedActors: localActors,
            changedLocally: false,
            forkedOfflineCopies: 0,
            totalBlobBytes: remote.totalBlobBytes || 0,
          };
        }
        pushedTombstones.add(tombId);
        remoteById.delete(tombId);
        stampMemo.delete(tombId);
      } catch {
        const net = classifyCloudNetworkException();
        return {
          ok: false,
          status: net.status,
          code: net.code,
          errorKey: net.errorKey,
          mergedActors: localActors,
          changedLocally: false,
          forkedOfflineCopies: 0,
          totalBlobBytes: remote.totalBlobBytes || 0,
        };
      }
    }
  }

  const mergedMap = new Map<string, InktropeActor>();
  const toPush: InktropeActor[] = [];
  const remoteUpdatedActors: InktropeActor[] = [];
  const pendingLocalTombstones: Array<{ id: string; deletedAt: string }> = [];
  let changedLocally = false;
  let forkedOfflineCopies = 0;

  const allIds = new Set([...localById.keys(), ...remoteById.keys()]);
  for (const id of allIds) {
    const loc = localById.get(id);
    const rem = remoteById.get(id);

    if (loc && !rem) {
      const remoteDeletedAt = remoteTombstoneMap.get(id);
      const wasSyncedPreviously = stampMemo.has(id);

      if (remoteDeletedAt || wasSyncedPreviously) {
        const dirtyLocally =
          isActorDirtyLocally(userId, id) ||
          hasAnyDirtyBlobInActor(userId, loc) ||
          (wasSyncedPreviously && stampMemo.get(id) !== loc.updatedAt);

        if (dirtyLocally) {
          const forkSuffix = translate(locale, 'cloudOfflineForkSuffix');
          const forkedName = loc.name.includes(forkSuffix)
            ? loc.name
            : `${loc.name} ${forkSuffix}`;
          const forkedActor: InktropeActor = {
            ...loc,
            id: makeId('act'),
            name: forkedName,
            updatedAt: new Date().toISOString(),
          };
          mergedMap.set(forkedActor.id, forkedActor);
          toPush.push(forkedActor);
          markActorDirtyInTab(forkedActor.id, userId);
          pendingLocalTombstones.push({
            id,
            deletedAt: remoteDeletedAt || new Date().toISOString(),
          });
          forkedOfflineCopies += 1;
          changedLocally = true;
        } else {
          pendingLocalTombstones.push({
            id,
            deletedAt: remoteDeletedAt || new Date().toISOString(),
          });
          changedLocally = true;
        }
      } else {
        mergedMap.set(id, loc);
        toPush.push(loc);
      }
    } else if (!loc && rem) {
      if (localTombstoneMap.has(id)) continue;
      mergedMap.set(id, rem);
      stampMemo.set(id, rem.updatedAt);
      remoteUpdatedActors.push(rem);
      changedLocally = true;
    } else if (loc && rem) {
      const lt = actorTimestamp(loc);
      const rt = actorTimestamp(rem);
      if (rt > lt + 500 && !isActorDirtyLocally(userId, id)) {
        mergedMap.set(id, rem);
        stampMemo.set(id, rem.updatedAt);
        remoteUpdatedActors.push(rem);
        changedLocally = true;
      } else if (lt > rt + 500 || isActorDirtyLocally(userId, id)) {
        mergedMap.set(id, loc);
        toPush.push(loc);
      } else {
        mergedMap.set(id, loc);
        stampMemo.set(id, loc.updatedAt);
      }
    }
  }

  let mergedActors = Array.from(mergedMap.values()).sort(
    (a, b) => actorTimestamp(b) - actorTimestamp(a)
  );

  // 2. Download missing or updated remote blobs into exact userId scope
  const remoteFreshBlobKeys = collectAllReferencedBlobKeys(remoteUpdatedActors);
  const allRefs = collectAllReferencedBlobKeys(mergedActors);

  for (const key of allRefs) {
    if (signal?.aborted) {
      const net = classifyCloudNetworkException();
      return {
        ok: false,
        status: net.status,
        code: net.code,
        errorKey: net.errorKey,
        mergedActors: localActors,
        changedLocally: false,
        forkedOfflineCopies: 0,
        totalBlobBytes: remote.totalBlobBytes || 0,
      };
    }

    const localExisting = await loadBlobForScope(userId, key);
    const mustRefreshFromRemote =
      (!localExisting || remoteFreshBlobKeys.has(key)) && !isBlobDirtyForScope(userId, key);

    if (mustRefreshFromRemote && remoteBlobSet.has(key)) {
      let bRes: Response;
      try {
        bRes = await fetchWithTimeout(
          `/api/cloud/blobs/${encodeURIComponent(key)}`,
          {
            method: 'GET',
            credentials: 'same-origin',
            cache: 'no-store',
            headers: buildExpectedUserHeaders(userId),
          },
          CLOUD_REQUEST_TIMEOUT_MS,
          signal
        );
      } catch {
        const net = classifyCloudNetworkException();
        return {
          ok: false,
          status: net.status,
          code: net.code,
          errorKey: net.errorKey,
          mergedActors,
          changedLocally,
          forkedOfflineCopies,
          totalBlobBytes: remote.totalBlobBytes || 0,
        };
      }

      if (!bRes.ok) {
        const errBody = await parseJsonSafe<{ error?: string; code?: string }>(bRes);
        const classified = classifyCloudHttpFailure(bRes.status, errBody);
        return {
          ok: false,
          status: classified.status,
          code: classified.code,
          errorKey: classified.errorKey,
          mergedActors,
          changedLocally,
          forkedOfflineCopies,
          totalBlobBytes: remote.totalBlobBytes || 0,
        };
      }

      const blob = await bRes.blob();
      if (blob.size > 0) {
        await saveBlobForExactScope(userId, blob, key, { markClean: true });
        markBlobClean(key, userId);
        changedLocally = true;
      }
    }
  }

  // 3. Upload missing or locally-dirty blobs
  let totalBlobBytes = remote.totalBlobBytes || 0;
  const missingBlobKeys: string[] = [];

  for (const key of allRefs) {
    const needsUpload = !remoteBlobSet.has(key) || isBlobDirtyForScope(userId, key);
    if (!needsUpload) continue;

    const blob = await loadBlobForScope(userId, key);
    if (!blob || blob.size === 0) {
      missingBlobKeys.push(key);
      continue;
    }
    if (blob.size > MAX_SINGLE_CLOUD_BLOB_BYTES) {
      return {
        ok: false,
        status: 'quota-exceeded',
        code: 'quota_exceeded',
        errorKey: 'cloudErrQuotaExceeded',
        mergedActors,
        changedLocally,
        forkedOfflineCopies,
        totalBlobBytes,
      };
    }

    let upRes: Response;
    try {
      upRes = await fetchWithTimeout(
        `/api/cloud/blobs/${encodeURIComponent(key)}`,
        {
          method: 'PUT',
          credentials: 'same-origin',
          headers: buildExpectedUserHeaders(userId, {
            'Content-Type': blob.type || 'application/octet-stream',
          }),
          body: blob,
        },
        CLOUD_REQUEST_TIMEOUT_MS,
        signal
      );
    } catch {
      const net = classifyCloudNetworkException();
      return {
        ok: false,
        status: net.status,
        code: net.code,
        errorKey: net.errorKey,
        mergedActors,
        changedLocally,
        forkedOfflineCopies,
        totalBlobBytes,
      };
    }

    if (!upRes.ok) {
      const errBody = await parseJsonSafe<{ error?: string; code?: string }>(upRes);
      const classified = classifyCloudHttpFailure(upRes.status, errBody);
      return {
        ok: false,
        status: classified.status,
        code: classified.code,
        errorKey: classified.errorKey,
        mergedActors,
        changedLocally,
        forkedOfflineCopies,
        totalBlobBytes,
      };
    }

    if (!remoteBlobSet.has(key)) totalBlobBytes += blob.size;
    remoteBlobSet.add(key);
    markBlobClean(key, userId);
  }

  if (missingBlobKeys.length > 0) {
    return {
      ok: false,
      status: 'error',
      code: 'missing_referenced_blob',
      errorKey: 'cloudErrMissingBlob',
      mergedActors,
      changedLocally,
      forkedOfflineCopies,
      totalBlobBytes,
      missingBlobKeys,
    };
  }

  // 4. Push modified or new actors to existing `/api/cloud/projects/:id`
  const cleanActorIds: string[] = [];
  for (const actor of toPush) {
    if (stampMemo.get(actor.id) === actor.updatedAt && !isActorDirtyLocally(userId, actor.id)) {
      continue;
    }

    let putRes: Response;
    try {
      putRes = await fetchWithTimeout(
        `/api/cloud/projects/${encodeURIComponent(actor.id)}`,
        {
          method: 'PUT',
          credentials: 'same-origin',
          headers: buildExpectedUserHeaders(userId, { 'Content-Type': 'application/json' }),
          body: JSON.stringify({ project: actor }),
        },
        CLOUD_REQUEST_TIMEOUT_MS,
        signal
      );
    } catch {
      const net = classifyCloudNetworkException();
      return {
        ok: false,
        status: net.status,
        code: net.code,
        errorKey: net.errorKey,
        mergedActors,
        changedLocally,
        forkedOfflineCopies,
        totalBlobBytes,
      };
    }

    if (!putRes.ok) {
      const errBody = await parseJsonSafe<{ error?: string; code?: string }>(putRes);
      const classified = classifyCloudHttpFailure(putRes.status, errBody);
      return {
        ok: false,
        status: classified.status,
        code: classified.code,
        errorKey: classified.errorKey,
        mergedActors,
        changedLocally,
        forkedOfflineCopies,
        totalBlobBytes,
      };
    }

    const putBody = await parseJsonSafe<{ ok?: boolean; updatedAt?: string }>(putRes);
    const persistedUpdatedAt =
      typeof putBody?.updatedAt === 'string' && putBody.updatedAt.trim()
        ? putBody.updatedAt.trim()
        : actor.updatedAt;
    if (persistedUpdatedAt !== actor.updatedAt) {
      const aligned: InktropeActor = { ...actor, updatedAt: persistedUpdatedAt };
      mergedActors = mergedActors.map((ma) => (ma.id === actor.id ? aligned : ma));
      stampMemo.set(actor.id, aligned.updatedAt);
      changedLocally = true;
    } else {
      stampMemo.set(actor.id, actor.updatedAt);
    }
    cleanActorIds.push(actor.id);
  }

  if (cleanActorIds.length > 0) {
    markActorsCleanInScope(userId, cleanActorIds);
  }

  for (const dt of pendingLocalTombstones) {
    stampMemo.delete(dt.id);
    await recordLocalTombstone(userId, dt.id, dt.deletedAt);
  }

  if (remoteBlobSet.size > allRefs.size + 4) {
    void fetchWithTimeout(
      '/api/cloud/blobs/gc',
      {
        method: 'POST',
        credentials: 'same-origin',
        headers: buildExpectedUserHeaders(userId, { 'Content-Type': 'application/json' }),
        body: JSON.stringify({ activeKeys: Array.from(allRefs) }),
      },
      10_000,
      signal
    ).catch(() => {});
  }

  return {
    ok: true,
    status: forkedOfflineCopies > 0 ? 'conflict-recovered' : 'synced',
    mergedActors,
    changedLocally,
    forkedOfflineCopies,
    totalBlobBytes,
  };
}

export async function pushLocalChangesToCloud(
  userId: string,
  actors: InktropeActor[],
  opts?: { signal?: AbortSignal }
): Promise<CloudPushResult> {
  const signal = opts?.signal;
  const remoteBlobSet = getUserBlobMemo(userId);
  const stampMemo = getUserStampMemo(userId);
  const pushedTombstones = getUserPushedTombstoneSet(userId);
  const localIds = new Set(actors.map((a) => a.id));

  const tombstones = await loadLocalTombstones(userId);
  let deletedTombstones = 0;
  for (const t of tombstones) {
    if (!t.id || localIds.has(t.id) || pushedTombstones.has(t.id)) continue;
    let delRes: Response;
    try {
      delRes = await fetchWithTimeout(
        `/api/cloud/projects/${encodeURIComponent(t.id)}`,
        {
          method: 'DELETE',
          credentials: 'same-origin',
          headers: buildExpectedUserHeaders(userId),
        },
        CLOUD_REQUEST_TIMEOUT_MS,
        signal
      );
    } catch {
      const net = classifyCloudNetworkException();
      return {
        ok: false,
        status: net.status,
        code: net.code,
        errorKey: net.errorKey,
        uploadedProjects: 0,
        uploadedBlobs: 0,
        deletedTombstones,
      };
    }

    if (!delRes.ok && delRes.status !== 404) {
      const errBody = await parseJsonSafe<{ error?: string; code?: string }>(delRes);
      const classified = classifyCloudHttpFailure(delRes.status, errBody);
      return {
        ok: false,
        status: classified.status,
        code: classified.code,
        errorKey: classified.errorKey,
        uploadedProjects: 0,
        uploadedBlobs: 0,
        deletedTombstones,
      };
    }
    pushedTombstones.add(t.id);
    stampMemo.delete(t.id);
    deletedTombstones += 1;
  }

  const allRefs = collectAllReferencedBlobKeys(actors);
  const missingBlobKeys: string[] = [];
  let uploadedBlobs = 0;

  for (const key of allRefs) {
    const needsUpload = !remoteBlobSet.has(key) || isBlobDirtyForScope(userId, key);
    if (!needsUpload) continue;

    const blob = await loadBlobForScope(userId, key);
    if (!blob || blob.size === 0) {
      missingBlobKeys.push(key);
      continue;
    }
    if (blob.size > MAX_SINGLE_CLOUD_BLOB_BYTES) {
      return {
        ok: false,
        status: 'quota-exceeded',
        code: 'quota_exceeded',
        errorKey: 'cloudErrQuotaExceeded',
        uploadedProjects: 0,
        uploadedBlobs,
        deletedTombstones,
      };
    }

    let upRes: Response;
    try {
      upRes = await fetchWithTimeout(
        `/api/cloud/blobs/${encodeURIComponent(key)}`,
        {
          method: 'PUT',
          credentials: 'same-origin',
          headers: buildExpectedUserHeaders(userId, {
            'Content-Type': blob.type || 'application/octet-stream',
          }),
          body: blob,
        },
        CLOUD_REQUEST_TIMEOUT_MS,
        signal
      );
    } catch {
      const net = classifyCloudNetworkException();
      return {
        ok: false,
        status: net.status,
        code: net.code,
        errorKey: net.errorKey,
        uploadedProjects: 0,
        uploadedBlobs,
        deletedTombstones,
      };
    }

    if (!upRes.ok) {
      const errBody = await parseJsonSafe<{ error?: string; code?: string }>(upRes);
      const classified = classifyCloudHttpFailure(upRes.status, errBody);
      return {
        ok: false,
        status: classified.status,
        code: classified.code,
        errorKey: classified.errorKey,
        uploadedProjects: 0,
        uploadedBlobs,
        deletedTombstones,
      };
    }

    remoteBlobSet.add(key);
    markBlobClean(key, userId);
    uploadedBlobs += 1;
  }

  if (missingBlobKeys.length > 0) {
    return {
      ok: false,
      status: 'error',
      code: 'missing_referenced_blob',
      errorKey: 'cloudErrMissingBlob',
      uploadedProjects: 0,
      uploadedBlobs,
      deletedTombstones,
      missingBlobKeys,
    };
  }

  let uploadedProjects = 0;
  const cleanIds: string[] = [];

  for (const actor of actors) {
    if (stampMemo.get(actor.id) === actor.updatedAt && !isActorDirtyLocally(userId, actor.id)) {
      continue;
    }

    let putRes: Response;
    try {
      putRes = await fetchWithTimeout(
        `/api/cloud/projects/${encodeURIComponent(actor.id)}`,
        {
          method: 'PUT',
          credentials: 'same-origin',
          headers: buildExpectedUserHeaders(userId, { 'Content-Type': 'application/json' }),
          body: JSON.stringify({ project: actor }),
        },
        CLOUD_REQUEST_TIMEOUT_MS,
        signal
      );
    } catch {
      const net = classifyCloudNetworkException();
      return {
        ok: false,
        status: net.status,
        code: net.code,
        errorKey: net.errorKey,
        uploadedProjects,
        uploadedBlobs,
        deletedTombstones,
      };
    }

    if (!putRes.ok) {
      const errBody = await parseJsonSafe<{ error?: string; code?: string }>(putRes);
      const classified = classifyCloudHttpFailure(putRes.status, errBody);
      return {
        ok: false,
        status: classified.status,
        code: classified.code,
        errorKey: classified.errorKey,
        uploadedProjects,
        uploadedBlobs,
        deletedTombstones,
      };
    }

    const putBody = await parseJsonSafe<{ ok?: boolean; updatedAt?: string }>(putRes);
    const persistedUpdatedAt =
      typeof putBody?.updatedAt === 'string' && putBody.updatedAt.trim()
        ? putBody.updatedAt.trim()
        : actor.updatedAt;
    stampMemo.set(actor.id, persistedUpdatedAt);
    cleanIds.push(actor.id);
    uploadedProjects += 1;
  }

  if (cleanIds.length > 0) {
    markActorsCleanInScope(userId, cleanIds);
  }

  return {
    ok: true,
    status: 'synced',
    uploadedProjects,
    uploadedBlobs,
    deletedTombstones,
  };
}

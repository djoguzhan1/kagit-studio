/**
 * INKTROPE First-Party Cloud Auth, Session Seal & Honest Delta Sync Client (Cloudflare Workers + D1)
 * - Strictly optional: guest mode runs 100% locally with zero network dependency.
 * - Uses first-party HttpOnly; Secure; SameSite=Lax cookies on /api/* + client Session Seal (`kagit:session-seal:v1`)
 *   so offline logouts never resurrect stale sessions (`VETO-S1-03`, `VETO-S2-10`).
 * - Honest structured statuses (`'synced' | 'offline-pending' | 'auth-expired' | 'quota-exceeded' | 'conflict-recovered' | 'error'`),
 *   strict missing-blob checks (`VETO-S1-02`), tombstone propagation & clock-skew offline fork recovery (`VETO-S2-04`).
 */

import type {
  CloudSyncStatus,
  GoogleOAuthLinkPromptState,
  StudioLocale,
  StudioProject,
} from '../types/studio';
import { translate, type TranslationKey } from '../i18n/translations';
import { scopeEpochGuard } from './scopeEpochGuard';
import { isUntouchedStarterProject } from './starterFlipbookShell';
import {
  collectAllReferencedBlobKeys,
  isBlobDirtyForScope,
  isProjectDirtyLocally,
  loadBlobForScope,
  loadLocalTombstones,
  makeId,
  markBlobClean,
  markProjectDirtyInTab,
  markProjectsCleanInScope,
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
  mergedProjects: StudioProject[];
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
    project: StudioProject;
  }>;
  tombstones?: CloudRemoteTombstone[];
  blobKeys: string[];
  totalBlobBytes: number;
}

export const SESSION_SEAL_STORAGE_KEY = 'kagit:session-seal:v1';
export const SEAL_MIGRATED_STORAGE_KEY = 'kagit:seal-migrated:v1';
export const PENDING_LOGOUT_STORAGE_KEY = 'kagit:pending-logout:v1';
export const GOOGLE_ENABLED_HINT_STORAGE_KEY = 'kagit:google-enabled:v1';

const MAX_SINGLE_CLOUD_BLOB_BYTES = 4 * 1024 * 1024;
const CLOUD_REQUEST_TIMEOUT_MS = 20_000;

const uploadedBlobCache = new Map<string, Set<string>>();
const pushedProjectStamp = new Map<string, Map<string, string>>();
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
  if (typeof localStorage !== 'undefined') {
    try {
      return localStorage.getItem(key);
    } catch {
      // Restricted storage fallback (SecurityError)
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
    // ignore SecurityError / QuotaExceededError
  }
}

function safeStorageRemove(key: string): void {
  memorySealFallback.delete(key);
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(key);
    }
  } catch {
    // ignore SecurityError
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
  /** Preserves an active `inktrope_oauth_link` Branch-C challenge cookie on the server. */
  preserveOAuthLink?: boolean;
  timeoutMs?: number;
}

/**
 * Scrubs any residual `HttpOnly` `inktrope_sid` cookie on the server (`VETO-S1-03`, `VETO-S2-10`).
 * Never sends `X-Expected-User-Id` on `/api/auth/logout`.
 */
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
      const logoutJson = await parseJsonSafe<{
        ok?: boolean;
        googleEnabled?: boolean;
      }>(res);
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

/**
 * Best-effort cleanup when a guest user explicitly cancels the Google OAuth Branch-C link prompt.
 * Never arms `kagit:pending-logout:v1` and never runs if a sealed user session is active.
 */
export async function dismissGoogleOAuthLinkChallenge(): Promise<void> {
  if (getStampedSessionSealUserId()) return;
  try {
    const res = await fetchWithTimeout(
      '/api/auth/logout',
      {
        method: 'POST',
        credentials: 'same-origin',
      },
      4_000
    );
    if (res.ok) {
      const logoutJson = await parseJsonSafe<{
        ok?: boolean;
        googleEnabled?: boolean;
      }>(res);
      if (typeof logoutJson?.googleEnabled === 'boolean') {
        setRememberedGoogleEnabled(logoutJson.googleEnabled);
      }
    }
  } catch {
    // Ignore network error on explicit prompt dismissal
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
    pushedProjectStamp.delete(userId);
    pushedTombstoneCache.delete(userId);
  } else {
    uploadedBlobCache.clear();
    pushedProjectStamp.clear();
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
  let map = pushedProjectStamp.get(userId);
  if (!map) {
    map = new Map();
    pushedProjectStamp.set(userId, map);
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

export function isProjectSyncedInCloudMemo(
  userId: string,
  projectId: string,
  updatedAt: string
): boolean {
  const stamp = getUserStampMemo(userId).get(projectId);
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
    return await fetch(url, {
      ...init,
      signal: controller.signal,
    });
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
  fallbackKey: TranslationKey
): string {
  const locale = resolveActiveUiLocale();
  if (status === 401 && fallbackKey === 'cloudOAuthLinkExpired') {
    return translate(locale, 'cloudOAuthLinkExpired');
  }
  if (status === 409) {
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

function classifyCloudHttpFailure(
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
    return {
      status: 'auth-expired',
      code: 'auth_expired',
      errorKey: 'cloudErrAuthExpired',
    };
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
    ((status === 400 || status === 422) && /kota|quota|limit|50/i.test(errText))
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
  return {
    status: 'error',
    code: 'server_error',
    errorKey: 'cloudErrServerGeneric',
  };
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
  /** Set true on `/?auth=ok` Google OAuth callback so a newly issued session is accepted & sealed. */
  isOAuthCallback?: boolean;
  /**
   * Set true on `/?auth=link_prompt` Google OAuth Branch-C return so background session-seal
   * checks never wipe the `HttpOnly` `inktrope_oauth_link` challenge cookie (`TICKET-QA2-KAPI2B-01`).
   */
  preserveOAuthLinkChallenge?: boolean;
}

export async function fetchAuthMe(opts?: FetchAuthMeOptions): Promise<AuthMeResult> {
  const isOAuthCallback = opts?.isOAuthCallback === true;
  const preserveOAuthLinkChallenge =
    opts?.preserveOAuthLinkChallenge === true || hasOAuthLinkPromptInWindowUrl();
  const pendingLogout = hasPendingLogoutSeal();
  const sealedUid = getStampedSessionSealUserId();
  const sealMigrated = safeStorageGet(SEAL_MIGRATED_STORAGE_KEY) === '1';

  // TICKET-QA2-KAPI2B-01: During `/?auth=link_prompt` Google OAuth Branch-C challenge boot,
  // NEVER wipe `inktrope_oauth_link` via unfiltered `POST /api/auth/logout` and NEVER resurrect
  // any stale `inktrope_sid` cookie (probe `/api/auth/me` with `credentials: 'omit'`).
  if (!isOAuthCallback && preserveOAuthLinkChallenge) {
    if (pendingLogout) {
      await flushPendingLogoutToServer({ preserveOAuthLink: true, timeoutMs: 4_000 });
    }
    try {
      const res = await fetchWithTimeout(
        '/api/auth/me',
        {
          method: 'GET',
          credentials: 'omit',
          cache: 'no-store',
        },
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
      return {
        user: null,
        googleEnabled: getRememberedGoogleEnabled(),
        apiAvailable: true,
      };
    } catch {
      return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
    }
  }

  // VETO-S1-03, VETO-S2-10 & TICKET-QA2-KAPI2B-02: If user signed out offline (or wiped local data,
  // or reloads as an unsealed guest after `sealMigrated === '1'`) and this is NOT a fresh `?auth=ok`
  // OAuth return, NEVER call `/api/auth/me` (preventing stale `inktrope_sid` resurrection) while
  // preserving `googleEnabled` + `apiAvailable` across reloads!
  if (!isOAuthCallback && (pendingLogout || (!sealedUid && sealMigrated))) {
    const sweptOk = await flushPendingLogoutToServer({
      preserveOAuthLink: true,
      timeoutMs: 4_000,
    });
    return {
      user: null,
      googleEnabled: getRememberedGoogleEnabled(),
      apiAvailable: sweptOk,
    };
  }

  try {
    const res = await fetchWithTimeout(
      '/api/auth/me',
      {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
      },
      10_000
    );
    const ct = res.headers.get('content-type') || '';
    if (!res.ok || !ct.includes('application/json')) {
      return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
    }
    const data = await parseJsonSafe<{ user: CloudUser | null; googleEnabled?: boolean }>(res);
    if (!data) {
      return { user: null, googleEnabled: getRememberedGoogleEnabled(), apiAvailable: false };
    }

    if (typeof data.googleEnabled === 'boolean') {
      setRememberedGoogleEnabled(data.googleEnabled);
    }
    const googleEnabled = getRememberedGoogleEnabled();
    if (data.user) {
      stampSessionSeal(data.user.id);
    } else {
      safeStorageRemove(SESSION_SEAL_STORAGE_KEY);
      safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
    }

    return {
      user: data.user ?? null,
      googleEnabled,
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
  }>(res);
  if (!res.ok || !data?.user) {
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed')
    );
  }
  if (typeof data.googleEnabled === 'boolean') {
    setRememberedGoogleEnabled(data.googleEnabled);
  }
  const googleEnabled = getRememberedGoogleEnabled();
  stampSessionSeal(data.user.id);
  return { user: data.user, googleEnabled };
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
  }>(res);
  if (!res.ok || !data?.user) {
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed')
    );
  }
  if (typeof data.googleEnabled === 'boolean') {
    setRememberedGoogleEnabled(data.googleEnabled);
  }
  const googleEnabled = getRememberedGoogleEnabled();
  stampSessionSeal(data.user.id);
  return { user: data.user, googleEnabled };
}

/**
 * Unconditionally clears local Session Seal and calls `POST /api/auth/logout` (without `X-Expected-User-Id`).
 * If offline or network fails, records `kagit:pending-logout:v1` so the stale cookie is scrubbed on reconnect (`VETO-S2-10`).
 */
export async function logoutAccount(): Promise<{ ok: boolean; clearedRemotely: boolean }> {
  safeStorageRemove(SESSION_SEAL_STORAGE_KEY);
  safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
  try {
    const res = await fetchWithTimeout(
      '/api/auth/logout',
      {
        method: 'POST',
        credentials: 'same-origin',
      },
      8_000
    );
    if (res.ok) {
      safeStorageRemove(PENDING_LOGOUT_STORAGE_KEY);
      const logoutJson = await parseJsonSafe<{
        ok?: boolean;
        googleEnabled?: boolean;
      }>(res);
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
    const data = await parseJsonSafe<{ error?: string }>(res);
    throw new Error(
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrDeleteFailed')
    );
  }

  safeStorageRemove(SESSION_SEAL_STORAGE_KEY);
  safeStorageSet(SEAL_MIGRATED_STORAGE_KEY, '1');
  safeStorageRemove(PENDING_LOGOUT_STORAGE_KEY);
}

export function getGoogleLoginUrl(): string {
  return '/api/auth/google/start';
}

/**
 * Google OAuth Branch-C Safe Account Linking Helpers (`VETO-S2-01` & `VETO-S2-02`)
 * Canonical endpoints: `/api/auth/google/link-status`, `/api/auth/google/link-existing`, `/api/auth/google/claim-clean`.
 */
export async function fetchGoogleOAuthLinkStatus(): Promise<GoogleOAuthLinkPromptState> {
  try {
    const res = await fetchWithTimeout(
      '/api/auth/google/link-status',
      {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
      },
      8_000
    );
    if (!res.ok) {
      return { pending: false };
    }
    const data = await parseJsonSafe<{
      pending?: boolean;
      emailHint?: string;
      email?: string;
      hasExistingProjects?: boolean;
      expiresInSec?: number;
    }>(res);
    if (!data || data.pending === false) {
      return { pending: false };
    }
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
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed')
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
      sanitizeServerAuthErrorMessage(data?.error, res.status, 'acctErrActionFailed')
    );
  }

  const googleEnabled = setRememberedGoogleEnabled(
    typeof data.googleEnabled === 'boolean' ? data.googleEnabled : true
  );
  stampSessionSeal(data.user.id);
  return { user: data.user, googleEnabled };
}

export async function deleteCloudProject(
  userId: string,
  projectId: string
): Promise<{ ok: boolean; status: CloudSyncStatus; errorKey?: TranslationKey }> {
  getUserStampMemo(userId).delete(projectId);
  try {
    const res = await fetchWithTimeout(`/api/cloud/projects/${encodeURIComponent(projectId)}`, {
      method: 'DELETE',
      credentials: 'same-origin',
      headers: buildExpectedUserHeaders(userId),
    });
    if (res.ok || res.status === 404) {
      getUserPushedTombstoneSet(userId).add(projectId);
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

function projectTimestamp(p: StudioProject): number {
  const ms = Date.parse(p.updatedAt || p.createdAt || '');
  return Number.isFinite(ms) ? ms : 0;
}

/**
 * Recognizes unedited 16-frame (and legacy <=12-frame) starter flipbook demos accurately (`UZMAN-2` fix).
 */
export function isStarterDemoProject(p: StudioProject): boolean {
  return isUntouchedStarterProject(p);
}

function hasAnyDirtyBlobInProject(userId: string, proj: StudioProject): boolean {
  const refs = collectAllReferencedBlobKeys([proj]);
  for (const k of refs) {
    if (isBlobDirtyForScope(userId, k)) return true;
  }
  return false;
}

/**
 * Full bidirectional sync for `userId` with honest status reporting, scoped RAM->IDB access,
 * tombstone propagation, and clock-skew offline fork protection (`VETO-S1-01/02`, `VETO-S2-04`).
 */
export async function syncUserVault(
  userId: string,
  localProjects: StudioProject[],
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
      mergedProjects: localProjects,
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
      mergedProjects: localProjects,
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
      mergedProjects: localProjects,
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

  // Separate untouched auto-starter demos from real user projects so starter shells never pollute cloud vaults
  const untouchedStarters = localProjects.filter((p) => isStarterDemoProject(p));
  const realLocalProjects = localProjects.filter((p) => !isStarterDemoProject(p));

  const localTombstones = await loadLocalTombstones(userId);
  const localTombstoneMap = new Map<string, string>();
  for (const t of localTombstones) {
    if (t.id) localTombstoneMap.set(t.id, t.deletedAt);
  }

  const remoteTombstoneMap = new Map<string, string>();
  for (const rt of remote.tombstones || []) {
    const tid = (rt.id ?? rt.projectId ?? '').trim();
    if (tid) {
      remoteTombstoneMap.set(tid, rt.deletedAt || new Date().toISOString());
    }
  }

  const localById = new Map(realLocalProjects.map((p) => [p.id, p]));
  const remoteById = new Map((remote.projects || []).map((r) => [r.id, r.project]));

  // 1. Push local tombstones to cloud so offline-deleted projects never resurrect from server!
  for (const [tombId, tombDeletedAt] of localTombstoneMap.entries()) {
    if (localById.has(tombId)) continue;
    const remProj = remoteById.get(tombId);
    const tombMs = Date.parse(tombDeletedAt) || 0;
    const remMs = remProj ? projectTimestamp(remProj) : 0;

    if (remProj && remMs > tombMs + 1_000) {
      // Remote project was explicitly updated well after this local deletion -> honor newer remote edit
      await removeLocalTombstone(userId, tombId);
      localTombstoneMap.delete(tombId);
      continue;
    }

    if (remProj || !pushedTombstones.has(tombId)) {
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
            mergedProjects: localProjects,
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
          mergedProjects: localProjects,
          changedLocally: false,
          forkedOfflineCopies: 0,
          totalBlobBytes: remote.totalBlobBytes || 0,
        };
      }
    }
  }

  const mergedMap = new Map<string, StudioProject>();
  const toPush: StudioProject[] = [];
  const remoteUpdatedProjects: StudioProject[] = [];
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
          isProjectDirtyLocally(userId, id) ||
          hasAnyDirtyBlobInProject(userId, loc) ||
          (wasSyncedPreviously && stampMemo.get(id) !== loc.updatedAt);

        if (dirtyLocally) {
          // VETO-S2-04 Clock-Skew Protection: NEVER delete locally modified offline work! Fork as "(Offline Copy)"!
          const forkSuffix = translate(locale, 'cloudOfflineForkSuffix');
          const forkedName = loc.name.includes(forkSuffix)
            ? loc.name
            : `${loc.name} ${forkSuffix}`;
          const forkedProject: StudioProject = {
            ...loc,
            id: makeId('prj'),
            name: forkedName,
            isUntouchedStarterDemo: false,
            updatedAt: new Date().toISOString(),
          };
          mergedMap.set(forkedProject.id, forkedProject);
          toPush.push(forkedProject);
          markProjectDirtyInTab(forkedProject.id, userId);
          // Defer tombstone persistence until upload succeeds (`ok: true`) so `ok: false` never leaves an orphan tombstone!
          pendingLocalTombstones.push({
            id,
            deletedAt: remoteDeletedAt || new Date().toISOString(),
          });
          forkedOfflineCopies += 1;
          changedLocally = true;
        } else {
          // Cleanly deleted on another device -> drop locally and defer tombstone until sync succeeds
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
      if (localTombstoneMap.has(id)) {
        continue;
      }
      mergedMap.set(id, rem);
      stampMemo.set(id, rem.updatedAt);
      remoteUpdatedProjects.push(rem);
      changedLocally = true;
    } else if (loc && rem) {
      const lt = projectTimestamp(loc);
      const rt = projectTimestamp(rem);
      if (rt > lt + 500 && !isProjectDirtyLocally(userId, id)) {
        mergedMap.set(id, rem);
        stampMemo.set(id, rem.updatedAt);
        remoteUpdatedProjects.push(rem);
        changedLocally = true;
      } else if (lt > rt + 500 || isProjectDirtyLocally(userId, id)) {
        mergedMap.set(id, loc);
        toPush.push(loc);
      } else {
        mergedMap.set(id, loc);
        stampMemo.set(id, loc.updatedAt);
      }
    }
  }

  let mergedProjects = Array.from(mergedMap.values()).sort(
    (a, b) => projectTimestamp(b) - projectTimestamp(a)
  );

  // If the account has zero projects on both cloud and local, preserve an existing local starter demo without uploading it
  if (mergedProjects.length === 0 && untouchedStarters.length > 0) {
    mergedProjects = [untouchedStarters[0]];
  } else if (untouchedStarters.length > 0 && mergedProjects.length > 0) {
    changedLocally = true;
  }

  // 2. Download missing OR remotely-updated blobs strictly into `userId` scope (`VETO-S1-05`)
  const remoteFreshBlobKeys = collectAllReferencedBlobKeys(remoteUpdatedProjects);
  const realMergedProjects = mergedProjects.filter((p) => !isStarterDemoProject(p));
  const allRefs = collectAllReferencedBlobKeys(realMergedProjects);

  for (const key of allRefs) {
    if (signal?.aborted) {
      const net = classifyCloudNetworkException();
      return {
        ok: false,
        status: net.status,
        code: net.code,
        errorKey: net.errorKey,
        mergedProjects: localProjects,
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
          mergedProjects,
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
          mergedProjects,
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

  // 3. Upload missing OR locally-dirty blobs referenced by `realMergedProjects` (`VETO-S1-02` strict `!blob` check!)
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
        mergedProjects,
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
        mergedProjects,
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
        mergedProjects,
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
      mergedProjects,
      changedLocally,
      forkedOfflineCopies,
      totalBlobBytes,
      missingBlobKeys,
    };
  }

  // 4. Upsert modified or new local projects & align clean stamps
  const cleanProjectIds: string[] = [];
  for (const proj of toPush) {
    if (stampMemo.get(proj.id) === proj.updatedAt && !isProjectDirtyLocally(userId, proj.id)) {
      continue;
    }

    let putRes: Response;
    try {
      putRes = await fetchWithTimeout(
        `/api/cloud/projects/${encodeURIComponent(proj.id)}`,
        {
          method: 'PUT',
          credentials: 'same-origin',
          headers: buildExpectedUserHeaders(userId, {
            'Content-Type': 'application/json',
          }),
          body: JSON.stringify({ project: proj }),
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
        mergedProjects,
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
        mergedProjects,
        changedLocally,
        forkedOfflineCopies,
        totalBlobBytes,
      };
    }

    const putBody = await parseJsonSafe<{
      ok?: boolean;
      updatedAt?: string;
      serverUpdatedAt?: string;
    }>(putRes);
    const persistedUpdatedAt =
      typeof putBody?.updatedAt === 'string' && putBody.updatedAt.trim()
        ? putBody.updatedAt.trim()
        : proj.updatedAt;
    if (persistedUpdatedAt !== proj.updatedAt) {
      const aligned = { ...proj, updatedAt: persistedUpdatedAt };
      mergedProjects = mergedProjects.map((mp) => (mp.id === proj.id ? aligned : mp));
      stampMemo.set(proj.id, aligned.updatedAt);
      changedLocally = true;
    } else {
      stampMemo.set(proj.id, proj.updatedAt);
    }
    cleanProjectIds.push(proj.id);
  }

  if (cleanProjectIds.length > 0) {
    markProjectsCleanInScope(userId, cleanProjectIds);
  }

  for (const dt of pendingLocalTombstones) {
    stampMemo.delete(dt.id);
    await recordLocalTombstone(userId, dt.id, dt.deletedAt);
  }

  // 5. Best-effort orphaned cloud blob GC when remote holds stale blobs
  if (remoteBlobSet.size > allRefs.size + 4) {
    void fetchWithTimeout(
      '/api/cloud/blobs/gc',
      {
        method: 'POST',
        credentials: 'same-origin',
        headers: buildExpectedUserHeaders(userId, {
          'Content-Type': 'application/json',
        }),
        body: JSON.stringify({ activeKeys: Array.from(allRefs) }),
      },
      10_000,
      signal
    ).catch(() => {});
  }

  return {
    ok: true,
    status: forkedOfflineCopies > 0 ? 'conflict-recovered' : 'synced',
    mergedProjects,
    changedLocally,
    forkedOfflineCopies,
    totalBlobBytes,
  };
}

/**
 * Honest incremental push after local edits (`SINIF-B` Fake Green Badge Fix + `VETO-S1-02`):
 * - Never ignores `!res.ok` (`401`, `409`, `413`, `429`, `500`) or network failures.
 * - Strictly rejects missing local blobs (`!blob` -> `'missing_referenced_blob'`, NEVER `'synced'`).
 * - Propagates local tombstones (`DELETE /api/cloud/projects/:id`) with `X-Expected-User-Id`.
 */
export async function pushLocalChangesToCloud(
  userId: string,
  projects: StudioProject[],
  opts?: { signal?: AbortSignal }
): Promise<CloudPushResult> {
  const signal = opts?.signal;
  const remoteBlobSet = getUserBlobMemo(userId);
  const stampMemo = getUserStampMemo(userId);
  const pushedTombstones = getUserPushedTombstoneSet(userId);

  const pushableProjects = projects.filter((p) => !isStarterDemoProject(p));
  const localIds = new Set(pushableProjects.map((p) => p.id));

  // 1. Propagate any unpushed local tombstones first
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

  // 2. Upload all missing or dirty blobs referenced by `pushableProjects`
  const allRefs = collectAllReferencedBlobKeys(pushableProjects);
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

  // 3. Push modified projects & verify every HTTP response (`!putRes.ok` NEVER marked synced!)
  let uploadedProjects = 0;
  const cleanIds: string[] = [];

  for (const proj of pushableProjects) {
    if (stampMemo.get(proj.id) === proj.updatedAt && !isProjectDirtyLocally(userId, proj.id)) {
      continue;
    }

    let putRes: Response;
    try {
      putRes = await fetchWithTimeout(
        `/api/cloud/projects/${encodeURIComponent(proj.id)}`,
        {
          method: 'PUT',
          credentials: 'same-origin',
          headers: buildExpectedUserHeaders(userId, {
            'Content-Type': 'application/json',
          }),
          body: JSON.stringify({ project: proj }),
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

    const putBody = await parseJsonSafe<{
      ok?: boolean;
      updatedAt?: string;
      serverUpdatedAt?: string;
    }>(putRes);
    const persistedUpdatedAt =
      typeof putBody?.updatedAt === 'string' && putBody.updatedAt.trim()
        ? putBody.updatedAt.trim()
        : proj.updatedAt;
    stampMemo.set(proj.id, persistedUpdatedAt);
    cleanIds.push(proj.id);
    uploadedProjects += 1;
  }

  if (cleanIds.length > 0) {
    markProjectsCleanInScope(userId, cleanIds);
  }

  return {
    ok: true,
    status: 'synced',
    uploadedProjects,
    uploadedBlobs,
    deletedTombstones,
  };
}

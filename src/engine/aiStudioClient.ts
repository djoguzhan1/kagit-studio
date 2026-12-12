import type { UniversalActionId } from './universalCreatureRig';
import type { UniversalCreatureClass } from './conformingMeshEngine';
import type { CharacterViewAngle } from '../types/masterRig';
import type { FilmEmotionId } from '../types/film';
import type { StudioLocale } from '../types/studio';
import { translate, type TranslationKey } from '../i18n/translations';
import { scopeEpochGuard } from './scopeEpochGuard';

/**
 * INKTROPE V4 — Typed Client for Optional Cloudflare Workers AI & BYOK Services.
 *
 * - Default flow stays 100% client-side, instant, and $0 (never alters hand-drawn pixels!).
 * - Attaches `X-Expected-User-Id` on authenticated `/api/ai/*` requests (`VETO-S2-05`).
 * - Enforces `25_000 ms` `AbortController` timeout + immediate scope-change cancellation (`VETO-S2-12`).
 * - Zero technical jargon in returned error strings (`VETO-S3-07`).
 */

const BYOK_KEY_STORAGE = 'inktrope:byok-gemini-key';
export const AI_STUDIO_REQUEST_TIMEOUT_MS = 25_000;

const activeAiControllers = new Set<AbortController>();

function resolveAiLocale(explicit?: StudioLocale): StudioLocale {
  if (explicit === 'en' || explicit === 'tr') return explicit;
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

function buildAiRequestHeaders(
  extra?: Record<string, string>,
  expectedUserId?: string
): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const activeScope = expectedUserId ?? scopeEpochGuard.getSnapshot().activeScope;
  if (activeScope && activeScope !== 'guest') {
    headers['X-Expected-User-Id'] = activeScope;
  }
  return headers;
}

const CLEAN_AI_ERROR_BY_CODE: Readonly<Record<string, TranslationKey>> = {
  auth_expired: 'cloudErrAuthExpired',
  session_user_mismatch: 'cloudErrSessionMismatch',
  account_mismatch: 'cloudErrSessionMismatch',
  monthly_budget_capped: 'v4AiLimitNotice',
  budget_capped: 'v4AiLimitNotice',
  daily_quota_exceeded: 'v4AiLimitNotice',
  daily_limit: 'v4AiLimitNotice',
  rate_limited: 'v4AiLimitNotice',
  ai_timeout: 'workerErrTimeout',
  timeout: 'workerErrTimeout',
  ai_unavailable: 'cloudErrServerGeneric',
  byok_error: 'v4AiMissingKeyNotice',
  empty_image: 'rigErrReadSingle',
  invalid_image: 'rigErrReadSingle',
  parse_error: 'cloudErrServerGeneric',
  invalid_prompt: 'cloudErrServerGeneric',
};

export function localizeAiHttpFailure(
  status: number,
  data: { code?: string; error?: string },
  locale: StudioLocale
): { code: string; error: string } {
  const code = data.code || `http_${status}`;
  if (status === 401 || status === 403) {
    return { code: 'auth_expired', error: translate(locale, 'cloudErrAuthExpired') };
  }
  if (
    status === 409 &&
    (data.code === 'session_user_mismatch' || data.code === 'account_mismatch')
  ) {
    return { code: 'session_user_mismatch', error: translate(locale, 'cloudErrSessionMismatch') };
  }
  if (data.code && CLEAN_AI_ERROR_BY_CODE[data.code]) {
    return { code, error: translate(locale, CLEAN_AI_ERROR_BY_CODE[data.code]) };
  }
  if (status === 429) {
    return { code, error: translate(locale, 'v4AiLimitNotice') };
  }
  if (status === 504) {
    return { code: data.code || 'ai_timeout', error: translate(locale, 'workerErrTimeout') };
  }
  if (status === 503 || status === 502) {
    return { code, error: translate(locale, 'cloudErrServerGeneric') };
  }
  if (status === 400) {
    return { code, error: translate(locale, 'rigErrReadSingle') };
  }
  if (
    data.error &&
    !/failed to fetch|networkerror|domexception|abortcontroller|sqlite|stack trace|json|gemini|neuron|[çğıöşüÇĞİÖŞÜ]|\b(?:taslak|gerekli|yanıt|üretilemedi|doldu|çevrimdışı|bulunamadı|sahne|anahtar|lütfen|geçersiz|yapay|senaryo)\b/i.test(
      data.error
    )
  ) {
    return { code, error: data.error };
  }
  return { code, error: translate(locale, 'cloudErrServerGeneric') };
}

export function getSavedByokGeminiKey(): string {
  try {
    return sessionStorage.getItem(BYOK_KEY_STORAGE) || '';
  } catch {
    return '';
  }
}

export function setSavedByokGeminiKey(key: string): void {
  try {
    const trimmed = key.trim();
    if (!trimmed) {
      sessionStorage.removeItem(BYOK_KEY_STORAGE);
    } else {
      sessionStorage.setItem(BYOK_KEY_STORAGE, trimmed);
    }
  } catch {
    // ignore private browsing restrictions
  }
}

export function clearSavedByokGeminiKey(): void {
  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.removeItem(BYOK_KEY_STORAGE);
    }
  } catch {
    // ignore
  }
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(BYOK_KEY_STORAGE);
    }
  } catch {
    // ignore
  }
}

function abortAllInFlightAiRequests(): void {
  for (const ctrl of Array.from(activeAiControllers)) {
    try {
      ctrl.abort();
    } catch {
      // ignore
    }
  }
  activeAiControllers.clear();
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  clearSavedByokGeminiKey();
  abortAllInFlightAiRequests();
});

export interface AiStudioStatus {
  ok: boolean;
  aiAvailable: boolean;
  monthlyBudgetCapped: boolean;
  quotas: {
    directFilm: { used: number; limit: number; remaining: number };
    sideGuide: { used: number; limit: number; remaining: number };
  };
}

export interface DirectedActorTrack {
  actorId: string;
  action: UniversalActionId | string;
  emotion: FilmEmotionId;
  startX: number;
  endX: number;
  groundY: number;
  viewYawDeg: number;
  lookAtActorId: string | null;
  dialogue: string;
}

export interface DirectedShotPlan {
  title: string;
  durationSec: number;
  scene: string;
  camera: string;
  transition: 'cut' | 'dissolve' | 'dip-to-black';
  primaryActorId: string;
  narration: string;
  actorTracks: Record<string, DirectedActorTrack>;
}

export interface DirectedScreenplayResponse {
  ok: boolean;
  source?: string;
  code?: string;
  error?: string;
  screenplay?: {
    title: string;
    shots: DirectedShotPlan[];
  };
}

export interface SideGuideResponse {
  ok: boolean;
  cached?: boolean;
  source?: string;
  isMultiSheet?: boolean;
  imageDataUrl?: string;
  code?: string;
  error?: string;
}

async function runBoundedAiFetch(
  url: string,
  init: RequestInit,
  timeoutMs = AI_STUDIO_REQUEST_TIMEOUT_MS,
  externalSignal?: AbortSignal
): Promise<Response> {
  if (externalSignal?.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
  const scopeSignal = scopeEpochGuard.getSnapshot().scopeSignal;
  const controller = new AbortController();
  activeAiControllers.add(controller);

  const abortNow = () => {
    try {
      controller.abort();
    } catch {
      // ignore
    }
  };
  scopeSignal.addEventListener('abort', abortNow, { once: true });
  externalSignal?.addEventListener('abort', abortNow, { once: true });
  const timer = setTimeout(abortNow, timeoutMs);

  try {
    return await fetch(url, {
      ...init,
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
    activeAiControllers.delete(controller);
    scopeSignal.removeEventListener('abort', abortNow);
    externalSignal?.removeEventListener('abort', abortNow);
  }
}

export async function fetchAiStudioStatus(opts?: {
  expectedUserId?: string;
  signal?: AbortSignal;
}): Promise<AiStudioStatus | null> {
  try {
    const res = await runBoundedAiFetch(
      '/api/ai/status',
      {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
        headers: buildAiRequestHeaders(undefined, opts?.expectedUserId),
      },
      10_000,
      opts?.signal
    );
    if (!res.ok) return null;
    return (await res.json()) as AiStudioStatus;
  } catch {
    return null;
  }
}

/**
 * Downscales any transparent character image onto a clean white square <= 448×448
 * (satisfies FLUX.2 Klein 9B's < 512×512 input image requirement cleanly & releases canvas RAM!).
 */
export async function prepareReferenceDataUrlForAi(
  sourceDataUrl: string,
  maxDim = 448
): Promise<string> {
  const locale = resolveAiLocale();
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const sw = img.naturalWidth || maxDim;
      const sh = img.naturalHeight || maxDim;
      const scale = Math.min(1, maxDim / Math.max(sw, sh));
      const dw = Math.max(64, Math.round(sw * scale));
      const dh = Math.max(64, Math.round(sh * scale));
      const c = document.createElement('canvas');
      c.width = maxDim;
      c.height = maxDim;
      const ctx = c.getContext('2d');
      if (!ctx) {
        c.width = 0;
        c.height = 0;
        resolve(sourceDataUrl);
        return;
      }
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(0, 0, maxDim, maxDim);
      const ox = Math.round((maxDim - dw) * 0.5);
      const oy = Math.round((maxDim - dh) * 0.5);
      ctx.drawImage(img, ox, oy, dw, dh);
      const encoded = c.toDataURL('image/jpeg', 0.9);
      c.width = 0;
      c.height = 0;
      resolve(encoded);
    };
    img.onerror = () => reject(new Error(translate(locale, 'intakeErrCorruptDecode')));
    img.src = sourceDataUrl;
  });
}

export async function requestAiDirectedFilm(params: {
  prompt: string;
  locale: 'tr' | 'en';
  actors: Array<{
    id: string;
    name: string;
    creatureClass: UniversalCreatureClass;
    viewCount: number;
  }>;
  byokGeminiKey?: string;
  expectedUserId?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
}): Promise<DirectedScreenplayResponse> {
  const locale = resolveAiLocale(params.locale);
  const timeoutMs =
    typeof params.timeoutMs === 'number' && Number.isFinite(params.timeoutMs) && params.timeoutMs > 0
      ? params.timeoutMs
      : 6_000;
  const key = (params.byokGeminiKey ?? getSavedByokGeminiKey()).trim();
  const headers = buildAiRequestHeaders(
    {
      'Content-Type': 'application/json',
      ...(key ? { 'X-User-Gemini-Key': key } : {}),
    },
    params.expectedUserId
  );

  try {
    const res = await runBoundedAiFetch(
      '/api/ai/direct-film',
      {
        method: 'POST',
        credentials: 'same-origin',
        headers,
        body: JSON.stringify({
          prompt: params.prompt,
          locale: params.locale,
          actors: params.actors,
        }),
      },
      timeoutMs,
      params.signal
    );
    const data = (await res.json().catch(() => ({}))) as DirectedScreenplayResponse;
    if (!res.ok) {
      const localized = localizeAiHttpFailure(res.status, data, locale);
      return { ok: false, code: localized.code, error: localized.error };
    }
    return data;
  } catch {
    return {
      ok: false,
      code: 'network_fallback',
      error: translate(locale, 'cloudErrNetworkOffline'),
    };
  }
}

export async function requestAiSideProfileGuide(params: {
  frontDataUrl: string;
  creatureClass: UniversalCreatureClass;
  targetAngle: Exclude<CharacterViewAngle, 'front'>;
  byokGeminiKey?: string;
  byokFullTurnaround?: boolean;
  locale?: StudioLocale;
  expectedUserId?: string;
  signal?: AbortSignal;
}): Promise<SideGuideResponse> {
  const locale = resolveAiLocale(params.locale);
  let prepared: string;
  try {
    prepared = await prepareReferenceDataUrlForAi(params.frontDataUrl, 448);
  } catch {
    return {
      ok: false,
      code: 'invalid_image',
      error: translate(locale, 'intakeErrCorruptDecode'),
    };
  }

  const key = (params.byokGeminiKey ?? getSavedByokGeminiKey()).trim();
  const headers = buildAiRequestHeaders(
    {
      'Content-Type': 'application/json',
      ...(key ? { 'X-User-Gemini-Key': key } : {}),
    },
    params.expectedUserId
  );

  try {
    const res = await runBoundedAiFetch(
      '/api/ai/side-guide',
      {
        method: 'POST',
        credentials: 'same-origin',
        headers,
        body: JSON.stringify({
          imageDataUrl: prepared,
          creatureClass: params.creatureClass,
          targetAngle: params.targetAngle,
          byokFullTurnaround: Boolean(params.byokFullTurnaround && key),
          locale,
        }),
      },
      AI_STUDIO_REQUEST_TIMEOUT_MS,
      params.signal
    );
    const data = (await res.json().catch(() => ({}))) as SideGuideResponse;
    if (!res.ok) {
      const localized = localizeAiHttpFailure(res.status, data, locale);
      return { ok: false, code: localized.code, error: localized.error };
    }
    return data;
  } catch {
    return {
      ok: false,
      code: 'network_error',
      error: translate(locale, 'cloudErrNetworkOffline'),
    };
  }
}

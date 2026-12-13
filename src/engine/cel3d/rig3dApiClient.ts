/**
 * Edge Rig API Client for Kagit Studio 3D Pipeline (`/api/rig/*`).
 *
 * Milestone M1 (Faz 5):
 * - Zero `three`, `useStudioStore`, `exportEngine`, `studioModuleLoaders`, or `src/components/*` imports.
 * - Pre-flight Zero-Template / 100%-Quad / >= 3.0mm Cleft invariant guards.
 * - Safe JSON parsing & HTML SPA fallback protection (never throws SyntaxError or logs console.error).
 * - 736 TL early warning + 920 TL (`429 GPU_BUDGET_EXCEEDED`) circuit-breaker fallback.
 * - Abortable `pollRigJobUntilReady` with progressive `draftGlbUrl -> heroGlbUrl` tier upgrade hook.
 */

import { canDispatchGpuJob } from '../../config/featureFlags';
import type {
  GpuBudgetStatus,
  RigDrawingInput,
  RigJobStatus,
  RigStatusResponse,
  RigSubmitRequest,
  SynthesisTier,
} from '../../types/rig-pipeline';

export const GPU_BUDGET_WARN_TL = 736;
export const GPU_BUDGET_CAP_TL = 920;

export interface RigSubmitClientOptions {
  jobId?: string;
  userId?: string;
  characterId?: string;
  zeroTemplate?: boolean;
  enforceQuadDeform?: boolean;
  synthesisTier?: SynthesisTier;
  minCleftSeparationMm?: number;
  targetPolyCount?: number;
  drawing?: RigDrawingInput;
  signal?: AbortSignal;
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  headers?: Record<string, string>;
}

export type RigSubmitClientResult =
  | {
      ok: true;
      jobId: string;
      status: RigJobStatus;
      tier: SynthesisTier;
      estimatedDurationSec: number;
      rawR2Key: string;
      budgetWarning: boolean;
      budgetStatus: Partial<GpuBudgetStatus>;
    }
  | {
      ok: false;
      fallbackRequired: boolean;
      statusCode: number;
      code: string;
      message: string;
      budgetWarning: boolean;
      budgetStatus?: Partial<GpuBudgetStatus>;
    };

export interface RigClientRequestOptions {
  signal?: AbortSignal;
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  headers?: Record<string, string>;
}

export type RigStatusClientResult =
  | {
      ok: true;
      statusCode: number;
      job: RigStatusResponse;
      budgetWarning: boolean;
    }
  | {
      ok: false;
      fallbackRequired: boolean;
      statusCode: number;
      code: string;
      message: string;
      budgetWarning: boolean;
    };

export type RigBudgetClientResult =
  | {
      ok: true;
      statusCode: number;
      budget: Partial<GpuBudgetStatus> & { rate?: number; monthKey?: string };
      canDispatch: boolean;
      warning: boolean;
      fallbackRequired: boolean;
    }
  | {
      ok: false;
      fallbackRequired: boolean;
      statusCode: number;
      code: string;
      message: string;
      canDispatch: boolean;
      warning: boolean;
    };

export interface PollRigJobOptions extends RigClientRequestOptions {
  intervalMs?: number;
  timeoutMs?: number;
  onProgress?: (status: RigStatusResponse) => void;
  onTierUpgrade?: (status: RigStatusResponse) => void;
}

export type PollRigJobResult =
  | {
      ok: true;
      job: RigStatusResponse;
      budgetWarning: boolean;
    }
  | {
      ok: false;
      fallbackRequired: boolean;
      statusCode: number;
      code: string;
      message: string;
      job?: RigStatusResponse;
      budgetWarning: boolean;
    };

function normalizeBaseUrl(baseUrl?: string): string {
  if (typeof baseUrl !== 'string' || baseUrl.trim().length === 0) return '';
  return baseUrl.trim().replace(/\/+$/, '');
}

function resolveFetch(fetchImpl?: typeof fetch): typeof fetch | null {
  if (typeof fetchImpl === 'function') return fetchImpl;
  if (typeof globalThis.fetch === 'function') return globalThis.fetch.bind(globalThis);
  return null;
}

function generateClientJobId(): string {
  const c = globalThis.crypto as { randomUUID?: () => string } | undefined;
  if (c && typeof c.randomUUID === 'function') {
    return `job_rig_${c.randomUUID().replace(/-/g, '').slice(0, 16)}`;
  }
  const rand = Math.floor(Math.random() * 1e9)
    .toString(36)
    .padStart(6, '0');
  return `job_rig_${Date.now().toString(36)}_${rand}`;
}

function readHeaderCaseInsensitive(
  headers: Headers | Record<string, string> | undefined,
  name: string
): string | null {
  if (!headers) return null;
  const anyHeaders = headers as { get?: (key: string) => string | null };
  if (typeof anyHeaders.get === 'function') {
    return anyHeaders.get(name) ?? anyHeaders.get(name.toLowerCase()) ?? null;
  }
  const target = name.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() === target && typeof v === 'string') {
      return v;
    }
  }
  return null;
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  if (err && typeof err === 'object') {
    const rec = err as { name?: unknown; code?: unknown };
    if (rec.name === 'AbortError' || rec.code === 'ABORT_ERR') return true;
  }
  return false;
}

function hasBudgetWarning(
  resHeaders: Headers | Record<string, string> | undefined,
  budgetStatus?: Partial<GpuBudgetStatus> | null
): boolean {
  const hdrVal = readHeaderCaseInsensitive(resHeaders, 'X-GPU-Budget-Warning');
  if (hdrVal && hdrVal.trim().toLowerCase() === 'true') {
    return true;
  }
  if (budgetStatus?.warning === true) {
    return true;
  }
  if (
    typeof budgetStatus?.spentTry === 'number' &&
    Number.isFinite(budgetStatus.spentTry) &&
    budgetStatus.spentTry >= GPU_BUDGET_WARN_TL
  ) {
    return true;
  }
  return false;
}

type SafeJsonParseOutcome =
  | { ok: true; data: Record<string, unknown> }
  | { ok: false; code: 'INVALID_RESPONSE'; message: string };

async function safeReadJsonObject(res: Response): Promise<SafeJsonParseOutcome> {
  const contentType = readHeaderCaseInsensitive(res.headers, 'content-type');
  if (contentType !== null && !/\bjson\b/i.test(contentType)) {
    return {
      ok: false,
      code: 'INVALID_RESPONSE',
      message: `Expected JSON response but received '${contentType || 'unknown'}'`,
    };
  }

  let rawText = '';
  try {
    if (typeof res.text === 'function') {
      rawText = await res.text();
    } else if (typeof res.json === 'function') {
      const parsedDirect = (await res.json()) as unknown;
      if (parsedDirect && typeof parsedDirect === 'object' && !Array.isArray(parsedDirect)) {
        return { ok: true, data: parsedDirect as Record<string, unknown> };
      }
      return {
        ok: false,
        code: 'INVALID_RESPONSE',
        message: 'Response payload is not a JSON object',
      };
    }
  } catch {
    return {
      ok: false,
      code: 'INVALID_RESPONSE',
      message: 'Failed to read HTTP response body',
    };
  }

  const trimmed = rawText.trim();
  if (trimmed.length === 0 || trimmed.startsWith('<')) {
    return {
      ok: false,
      code: 'INVALID_RESPONSE',
      message: 'Received empty or HTML fallback payload instead of JSON',
    };
  }

  try {
    const parsed = JSON.parse(trimmed) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return {
        ok: false,
        code: 'INVALID_RESPONSE',
        message: 'Response JSON is not an object',
      };
    }
    return { ok: true, data: parsed as Record<string, unknown> };
  } catch {
    return {
      ok: false,
      code: 'INVALID_RESPONSE',
      message: 'Malformed JSON in API response',
    };
  }
}

export async function submitRigJob(
  options: RigSubmitClientOptions = {}
): Promise<RigSubmitClientResult> {
  // 1. Pre-flight Invariant Guards (Zero network request on violation)
  const zeroTemplate = options.zeroTemplate ?? true;
  if (zeroTemplate !== true) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 400,
      code: 'INVALID_ZERO_TEMPLATE',
      message: 'zeroTemplate must be true (Zero-Template constraint)',
      budgetWarning: false,
    };
  }

  const enforceQuadDeform = options.enforceQuadDeform ?? true;
  if (enforceQuadDeform !== true) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 400,
      code: 'INVALID_QUAD_DEFORM',
      message: 'enforceQuadDeform must be true (100% Quad deformation constraint)',
      budgetWarning: false,
    };
  }

  const minCleftSeparationMm =
    options.minCleftSeparationMm === undefined ? 3.2 : options.minCleftSeparationMm;
  if (
    typeof minCleftSeparationMm !== 'number' ||
    !Number.isFinite(minCleftSeparationMm) ||
    minCleftSeparationMm < 3.0
  ) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 400,
      code: 'INVALID_CLEFT_SEPARATION',
      message: 'minCleftSeparationMm must be a finite number >= 3.0 mm',
      budgetWarning: false,
    };
  }

  const synthesisTier: SynthesisTier = options.synthesisTier ?? 'fast_draft';
  if (synthesisTier !== 'fast_draft' && synthesisTier !== 'hero_3d') {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 400,
      code: 'INVALID_SYNTHESIS_TIER',
      message: "synthesisTier must be 'fast_draft' | 'hero_3d'",
      budgetWarning: false,
    };
  }

  if (options.signal?.aborted) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 0,
      code: 'ABORTED',
      message: 'Rig submission aborted',
      budgetWarning: false,
    };
  }

  const fetchFn = resolveFetch(options.fetchImpl);
  if (!fetchFn) {
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: 'Fetch API unavailable in current runtime',
      budgetWarning: false,
    };
  }

  const targetPolyCount =
    typeof options.targetPolyCount === 'number' &&
    Number.isFinite(options.targetPolyCount) &&
    options.targetPolyCount > 0
      ? Math.round(options.targetPolyCount)
      : synthesisTier === 'hero_3d'
        ? 18000
        : 8000;

  const jobId =
    typeof options.jobId === 'string' && options.jobId.trim().length > 0
      ? options.jobId.trim()
      : generateClientJobId();

  const payload: RigSubmitRequest = {
    jobId,
    ...(options.userId ? { userId: options.userId } : {}),
    ...(options.characterId ? { characterId: options.characterId } : {}),
    clientTimestamp: new Date().toISOString(),
    ...(options.drawing ? { drawing: options.drawing } : {}),
    synthesisTier,
    zeroTemplate: true,
    enforceQuadDeform: true,
    minCleftSeparationMm,
    maxBoneInfluencesPerVertex: 4,
    targetPolyCount,
    pipelineConfig: {
      tier: synthesisTier,
      zeroTemplate: true,
      enforceQuadDeform: true,
      minCleftSeparationMm,
      maxBoneInfluencesPerVertex: 4,
      targetPolyCount,
      enableSkeletalThinStrokeProtection: true,
      enableBoundaryStitchedMouth: true,
    },
  };

  const url = `${normalizeBaseUrl(options.baseUrl)}/api/rig/submit`;
  let res: Response;
  try {
    res = await fetchFn(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
        ...(options.headers ?? {}),
      },
      body: JSON.stringify(payload),
      ...(options.signal ? { signal: options.signal } : {}),
    });
  } catch (err) {
    if (isAbortError(err, options.signal)) {
      return {
        ok: false,
        fallbackRequired: false,
        statusCode: 0,
        code: 'ABORTED',
        message: 'Rig submission aborted',
        budgetWarning: false,
      };
    }
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: err instanceof Error ? err.message : 'Network request failed',
      budgetWarning: false,
    };
  }

  const parsed = await safeReadJsonObject(res);
  if (!parsed.ok) {
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: res.status || 0,
      code: parsed.code,
      message: parsed.message,
      budgetWarning: hasBudgetWarning(res.headers, null),
    };
  }

  const data = parsed.data;
  const budgetStatus =
    data.budgetStatus && typeof data.budgetStatus === 'object'
      ? (data.budgetStatus as Partial<GpuBudgetStatus>)
      : undefined;
  const budgetWarning = hasBudgetWarning(res.headers, budgetStatus);

  if (
    res.status === 429 ||
    data.code === 'GPU_BUDGET_EXCEEDED' ||
    data.client_fallback_required === true
  ) {
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: res.status || 429,
      code: typeof data.code === 'string' ? data.code : 'GPU_BUDGET_EXCEEDED',
      message: typeof data.error === 'string' ? data.error : 'GPU budget exceeded',
      budgetWarning: true,
      budgetStatus,
    };
  }

  if (!res.ok || data.ok === false) {
    return {
      ok: false,
      fallbackRequired: res.status >= 500 || data.client_fallback_required === true,
      statusCode: res.status,
      code: typeof data.code === 'string' ? data.code : 'SUBMIT_FAILED',
      message:
        typeof data.error === 'string'
          ? data.error
          : typeof data.message === 'string'
            ? data.message
            : `Rig submission failed with HTTP ${res.status}`,
      budgetWarning,
      budgetStatus,
    };
  }

  const resolvedJobId = typeof data.jobId === 'string' ? data.jobId : jobId;
  const resolvedTier: SynthesisTier =
    data.tier === 'hero_3d' || data.tier === 'fast_draft' ? data.tier : synthesisTier;
  const resolvedStatus: RigJobStatus =
    data.status === 'queued' ||
    data.status === 'processing' ||
    data.status === 'completed' ||
    data.status === 'failed'
      ? data.status
      : 'queued';
  const estimatedDurationSec =
    typeof data.estimatedDurationSec === 'number' && Number.isFinite(data.estimatedDurationSec)
      ? data.estimatedDurationSec
      : resolvedTier === 'hero_3d'
        ? 35
        : 12;

  return {
    ok: true,
    jobId: resolvedJobId,
    status: resolvedStatus,
    tier: resolvedTier,
    estimatedDurationSec,
    rawR2Key: typeof data.rawR2Key === 'string' ? data.rawR2Key : '',
    budgetWarning,
    budgetStatus: budgetStatus ?? {},
  };
}

export async function getRigJobStatus(
  jobId: string,
  options: RigClientRequestOptions = {}
): Promise<RigStatusClientResult> {
  const cleanJobId = typeof jobId === 'string' ? jobId.trim() : '';
  if (!cleanJobId) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 400,
      code: 'INVALID_JOB_ID',
      message: 'Job ID is required',
      budgetWarning: false,
    };
  }

  if (options.signal?.aborted) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 0,
      code: 'ABORTED',
      message: 'Status request aborted',
      budgetWarning: false,
    };
  }

  const fetchFn = resolveFetch(options.fetchImpl);
  if (!fetchFn) {
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: 'Fetch API unavailable in current runtime',
      budgetWarning: false,
    };
  }

  const url = `${normalizeBaseUrl(options.baseUrl)}/api/rig/status/${encodeURIComponent(cleanJobId)}`;
  let res: Response;
  try {
    res = await fetchFn(url, {
      method: 'GET',
      headers: {
        Accept: 'application/json',
        ...(options.headers ?? {}),
      },
      ...(options.signal ? { signal: options.signal } : {}),
    });
  } catch (err) {
    if (isAbortError(err, options.signal)) {
      return {
        ok: false,
        fallbackRequired: false,
        statusCode: 0,
        code: 'ABORTED',
        message: 'Status request aborted',
        budgetWarning: false,
      };
    }
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: err instanceof Error ? err.message : 'Network request failed',
      budgetWarning: false,
    };
  }

  const parsed = await safeReadJsonObject(res);
  if (!parsed.ok) {
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: res.status || 0,
      code: parsed.code,
      message: parsed.message,
      budgetWarning: hasBudgetWarning(res.headers, null),
    };
  }

  const data = parsed.data;
  const budgetStatus =
    data.budgetStatus && typeof data.budgetStatus === 'object'
      ? (data.budgetStatus as Partial<GpuBudgetStatus>)
      : undefined;
  const budgetWarning = hasBudgetWarning(res.headers, budgetStatus);

  if (res.status === 404) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 404,
      code: typeof data.code === 'string' ? data.code : 'NOT_FOUND',
      message: typeof data.error === 'string' ? data.error : 'Job not found',
      budgetWarning,
    };
  }

  if (!res.ok) {
    return {
      ok: false,
      fallbackRequired: res.status >= 500 || res.status === 429,
      statusCode: res.status,
      code: typeof data.code === 'string' ? data.code : 'STATUS_FETCH_FAILED',
      message: typeof data.error === 'string' ? data.error : `Status fetch failed (${res.status})`,
      budgetWarning,
    };
  }

  const job = data as unknown as RigStatusResponse;
  return {
    ok: true,
    statusCode: res.status,
    job,
    budgetWarning,
  };
}

export async function getRigBudgetStatus(
  options: RigClientRequestOptions = {}
): Promise<RigBudgetClientResult> {
  if (options.signal?.aborted) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 0,
      code: 'ABORTED',
      message: 'Budget request aborted',
      canDispatch: false,
      warning: false,
    };
  }

  const fetchFn = resolveFetch(options.fetchImpl);
  if (!fetchFn) {
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: 'Fetch API unavailable in current runtime',
      canDispatch: false,
      warning: false,
    };
  }

  const url = `${normalizeBaseUrl(options.baseUrl)}/api/rig/budget`;
  let res: Response;
  try {
    res = await fetchFn(url, {
      method: 'GET',
      headers: {
        Accept: 'application/json',
        ...(options.headers ?? {}),
      },
      ...(options.signal ? { signal: options.signal } : {}),
    });
  } catch (err) {
    if (isAbortError(err, options.signal)) {
      return {
        ok: false,
        fallbackRequired: false,
        statusCode: 0,
        code: 'ABORTED',
        message: 'Budget request aborted',
        canDispatch: false,
        warning: false,
      };
    }
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: err instanceof Error ? err.message : 'Network request failed',
      canDispatch: false,
      warning: false,
    };
  }

  const parsed = await safeReadJsonObject(res);
  if (!parsed.ok) {
    return {
      ok: false,
      fallbackRequired: true,
      statusCode: res.status || 0,
      code: parsed.code,
      message: parsed.message,
      canDispatch: false,
      warning: false,
    };
  }

  const data = parsed.data;
  if (!res.ok) {
    return {
      ok: false,
      fallbackRequired: res.status >= 500 || res.status === 429,
      statusCode: res.status,
      code: typeof data.code === 'string' ? data.code : 'BUDGET_FETCH_FAILED',
      message: typeof data.error === 'string' ? data.error : `Budget fetch failed (${res.status})`,
      canDispatch: false,
      warning: hasBudgetWarning(res.headers, null),
    };
  }

  const budgetRaw =
    data.budget && typeof data.budget === 'object'
      ? (data.budget as Partial<GpuBudgetStatus> & { rate?: number; monthKey?: string })
      : (data as Partial<GpuBudgetStatus> & { rate?: number; monthKey?: string });

  const spentTry =
    typeof budgetRaw.spentTry === 'number' && Number.isFinite(budgetRaw.spentTry)
      ? budgetRaw.spentTry
      : 0;
  const dispatchDecision = canDispatchGpuJob(spentTry, 0);
  const hardCapped = budgetRaw.hardCapped === true || spentTry >= GPU_BUDGET_CAP_TL;
  const warning =
    hasBudgetWarning(res.headers, budgetRaw) || dispatchDecision.warning || hardCapped;
  const canDispatch = dispatchDecision.allowed && !hardCapped;

  return {
    ok: true,
    statusCode: res.status,
    budget: budgetRaw,
    canDispatch,
    warning,
    fallbackRequired: !canDispatch,
  };
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<'elapsed' | 'aborted'> {
  if (signal?.aborted) {
    return Promise.resolve('aborted');
  }
  const safeMs = Number.isFinite(ms) && ms > 0 ? ms : 0;
  return new Promise<'elapsed' | 'aborted'>((resolve) => {
    let settled = false;
    let timerId: ReturnType<typeof setTimeout> | null = null;

    const cleanup = () => {
      if (timerId !== null) {
        clearTimeout(timerId);
        timerId = null;
      }
      if (signal) {
        signal.removeEventListener('abort', onAbort);
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve('aborted');
    };

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    timerId = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve('elapsed');
    }, safeMs);
  });
}

export async function pollRigJobUntilReady(
  jobId: string,
  options: PollRigJobOptions = {}
): Promise<PollRigJobResult> {
  const intervalMs =
    typeof options.intervalMs === 'number' &&
    Number.isFinite(options.intervalMs) &&
    options.intervalMs >= 0
      ? options.intervalMs
      : 1000;
  const timeoutMs =
    typeof options.timeoutMs === 'number' &&
    Number.isFinite(options.timeoutMs) &&
    options.timeoutMs > 0
      ? options.timeoutMs
      : 60_000;

  if (options.signal?.aborted) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 0,
      code: 'ABORTED',
      message: 'Polling aborted',
      budgetWarning: false,
    };
  }

  const deadline = Date.now() + timeoutMs;
  let lastJob: RigStatusResponse | undefined;
  let lastBudgetWarning = false;
  let seenDraftUrl: string | null = null;
  let emittedHeroUrl: string | null = null;
  let lastTier: SynthesisTier | null = null;

  while (true) {
    if (options.signal?.aborted) {
      return {
        ok: false,
        fallbackRequired: false,
        statusCode: 0,
        code: 'ABORTED',
        message: 'Polling aborted',
        job: lastJob,
        budgetWarning: lastBudgetWarning,
      };
    }

    const res = await getRigJobStatus(jobId, options);
    if (!res.ok) {
      return {
        ok: false,
        fallbackRequired: res.fallbackRequired,
        statusCode: res.statusCode,
        code: res.code,
        message: res.message,
        job: lastJob,
        budgetWarning: res.budgetWarning || lastBudgetWarning,
      };
    }

    const job = res.job;
    lastJob = job;
    lastBudgetWarning = lastBudgetWarning || res.budgetWarning;

    options.onProgress?.(job);

    const draftUrl =
      typeof job.artifacts?.draftGlbUrl === 'string' && job.artifacts.draftGlbUrl.length > 0
        ? job.artifacts.draftGlbUrl
        : null;
    const heroUrl =
      typeof job.artifacts?.heroGlbUrl === 'string' && job.artifacts.heroGlbUrl.length > 0
        ? job.artifacts.heroGlbUrl
        : null;

    if (draftUrl && !seenDraftUrl) {
      seenDraftUrl = draftUrl;
    }

    const tierUpgradedToHero =
      lastTier === 'fast_draft' && job.tier === 'hero_3d' && (heroUrl !== null || draftUrl !== null);
    const progressiveHeroUpgrade =
      heroUrl !== null &&
      heroUrl !== emittedHeroUrl &&
      (seenDraftUrl !== null && heroUrl !== seenDraftUrl);

    if (progressiveHeroUpgrade || tierUpgradedToHero) {
      emittedHeroUrl = heroUrl ?? draftUrl;
      options.onTierUpgrade?.(job);
    }

    lastTier = job.tier;

    if (job.status === 'completed') {
      return {
        ok: true,
        job,
        budgetWarning: lastBudgetWarning,
      };
    }

    if (job.status === 'failed') {
      return {
        ok: false,
        fallbackRequired: true,
        statusCode: res.statusCode,
        code: typeof job.code === 'string' ? job.code : 'RIG_JOB_FAILED',
        message: typeof job.error === 'string' ? job.error : 'Rig job failed',
        job,
        budgetWarning: lastBudgetWarning,
      };
    }

    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) {
      return {
        ok: false,
        fallbackRequired: true,
        statusCode: 0,
        code: 'POLL_TIMEOUT',
        message: `Rig job polling timed out after ${timeoutMs} ms`,
        job: lastJob,
        budgetWarning: lastBudgetWarning,
      };
    }

    const waitState = await sleepWithAbort(Math.min(intervalMs, remainingMs), options.signal);
    if (waitState === 'aborted') {
      return {
        ok: false,
        fallbackRequired: false,
        statusCode: 0,
        code: 'ABORTED',
        message: 'Polling aborted',
        job: lastJob,
        budgetWarning: lastBudgetWarning,
      };
    }

    if (Date.now() >= deadline) {
      return {
        ok: false,
        fallbackRequired: true,
        statusCode: 0,
        code: 'POLL_TIMEOUT',
        message: `Rig job polling timed out after ${timeoutMs} ms`,
        job: lastJob,
        budgetWarning: lastBudgetWarning,
      };
    }
  }
}

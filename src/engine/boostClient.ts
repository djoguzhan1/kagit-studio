import type { FilmProjectGraph } from '../types/film';

/**
 * Pure, cycle-free leaf client for KÂĞIT Studio Cloud Boost rendering.
 * Handles Recipe-JSON UTF-8 size validation, multipart asset uploads,
 * 210s job polling, and graceful HTTP 200 / network / 5xx downgrade to local-webcodecs.
 */

export const BOOST_RECIPE_MAX_BYTES = 2 * 1024 * 1024; // 2 MiB Recipe-JSON ceiling
export const BOOST_POLL_TIMEOUT_MS = 210_000; // 210s poll timeout
export const BOOST_DEFAULT_POLL_INTERVAL_MS = 2_000;
export const BOOST_MAX_POLL_ATTEMPTS = 1_000;
export const BOOST_MAX_CONSECUTIVE_INVALID_POLLS = 3;

export type BoostRecipeInput = FilmProjectGraph | Record<string, unknown> | string;
export type BoostBinaryAsset = Blob | Uint8Array;
export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

export class BoostRecipeTooLargeError extends Error {
  readonly code = 'RECIPE_TOO_LARGE' as const;
  readonly byteLength: number;
  readonly maxBytes: number;

  constructor(byteLength: number, maxBytes: number = BOOST_RECIPE_MAX_BYTES) {
    super(`Boost recipe payload (${byteLength} bytes) exceeds ${maxBytes} byte ceiling`);
    this.name = 'BoostRecipeTooLargeError';
    this.byteLength = byteLength;
    this.maxBytes = maxBytes;
  }
}

export class BoostRecipeNotSerializableError extends Error {
  readonly code = 'RECIPE_NOT_SERIALIZABLE' as const;

  constructor(message: string = 'Boost recipe payload is not JSON-serializable') {
    super(message);
    this.name = 'BoostRecipeNotSerializableError';
  }
}

export interface PrepareBoostRecipeOptions {
  maxBytes?: number;
  compact?: boolean;
  throwOnTooLarge?: boolean;
  throwOnError?: boolean;
}

export type PrepareBoostRecipeResult =
  | {
      ok: true;
      json: string;
      byteLength: number;
      maxBytes: number;
    }
  | {
      ok: false;
      byteLength: number;
      maxBytes: number;
      error: 'RECIPE_TOO_LARGE' | 'RECIPE_NOT_SERIALIZABLE';
    };

const utf8Encoder = new TextEncoder();

export function getUtf8ByteLength(text: string): number {
  return utf8Encoder.encode(text).byteLength;
}

/**
 * Serializes a recipe object or JSON string and enforces the 2 MiB UTF-8 byte ceiling
 * before any payload can be sent to a Worker. Never throws on circular/BigInt recipes
 * unless `throwOnTooLarge` / `throwOnError` is explicitly requested.
 */
export function prepareBoostRecipePayload(
  recipe: BoostRecipeInput,
  options: PrepareBoostRecipeOptions = {},
): PrepareBoostRecipeResult {
  const maxBytes = options.maxBytes ?? BOOST_RECIPE_MAX_BYTES;
  const shouldThrowOnError = Boolean(options.throwOnError ?? options.throwOnTooLarge);
  let json: string | undefined;

  try {
    if (typeof recipe === 'string') {
      if (options.compact) {
        const parsed: unknown = JSON.parse(recipe);
        json = JSON.stringify(parsed);
      } else {
        json = recipe;
      }
    } else {
      json = JSON.stringify(recipe);
    }
  } catch (err) {
    if (shouldThrowOnError) {
      throw new BoostRecipeNotSerializableError(
        `Failed to serialize boost recipe to JSON: ${getErrorMessage(err)}`,
      );
    }
    return {
      ok: false,
      byteLength: 0,
      maxBytes,
      error: 'RECIPE_NOT_SERIALIZABLE',
    };
  }

  if (typeof json !== 'string') {
    if (shouldThrowOnError) {
      throw new BoostRecipeNotSerializableError('Failed to serialize boost recipe to JSON string');
    }
    return {
      ok: false,
      byteLength: 0,
      maxBytes,
      error: 'RECIPE_NOT_SERIALIZABLE',
    };
  }

  const byteLength = getUtf8ByteLength(json);

  if (byteLength > maxBytes) {
    if (options.throwOnTooLarge) {
      throw new BoostRecipeTooLargeError(byteLength, maxBytes);
    }
    return {
      ok: false,
      byteLength,
      maxBytes,
      error: 'RECIPE_TOO_LARGE',
    };
  }

  return {
    ok: true,
    json,
    byteLength,
    maxBytes,
  };
}

export interface BoostMultipartInput {
  recipe: BoostRecipeInput;
  audio?: BoostBinaryAsset | null;
  audioFilename?: string;
  assets?: Record<string, BoostBinaryAsset | null | undefined>;
  maxRecipeBytes?: number;
  compactRecipe?: boolean;
}

export interface BoostMultipartFormResult {
  formData: FormData;
  recipeBytes: number;
  recipeJson: string;
}

function toSafeBlob(asset: BoostBinaryAsset, mimeType: string): Blob {
  if (asset instanceof Blob) {
    return asset;
  }
  const copy = new Uint8Array(asset.byteLength);
  copy.set(asset);
  return new Blob([copy], { type: mimeType });
}

/**
 * Builds a FormData payload containing `recipe` (JSON Blob), optional `audio`,
 * and optional named `assets`, enforcing the 2 MiB Recipe-JSON ceiling.
 */
export function buildBoostMultipartFormData(
  input: BoostMultipartInput,
): BoostMultipartFormResult {
  const prepared = prepareBoostRecipePayload(input.recipe, {
    maxBytes: input.maxRecipeBytes ?? BOOST_RECIPE_MAX_BYTES,
    compact: input.compactRecipe,
    throwOnTooLarge: true,
    throwOnError: true,
  });

  if (!prepared.ok) {
    if (prepared.error === 'RECIPE_NOT_SERIALIZABLE') {
      throw new BoostRecipeNotSerializableError();
    }
    throw new BoostRecipeTooLargeError(prepared.byteLength, prepared.maxBytes);
  }

  const formData = new FormData();
  formData.append(
    'recipe',
    new Blob([prepared.json], { type: 'application/json' }),
    'recipe.json',
  );

  if (input.audio != null) {
    formData.append(
      'audio',
      toSafeBlob(input.audio, 'application/octet-stream'),
      input.audioFilename ?? 'audio.bin',
    );
  }

  if (input.assets) {
    for (const [assetName, assetValue] of Object.entries(input.assets)) {
      if (assetValue == null) continue;
      formData.append(
        assetName,
        toSafeBlob(assetValue, 'application/octet-stream'),
        assetName,
      );
    }
  }

  return {
    formData,
    recipeBytes: prepared.byteLength,
    recipeJson: prepared.json,
  };
}

export interface UploadBoostAssetMultipartOptions extends BoostMultipartInput {
  baseUrl?: string;
  endpointPath?: string;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  fetchFn?: FetchLike;
}

export interface UploadBoostAssetMultipartResult {
  ok: boolean;
  status: number;
  recipeBytes: number;
  data: unknown;
  response: Response;
}

function normalizeBaseUrl(baseUrl?: string): string {
  if (!baseUrl) return '';
  return baseUrl.replace(/\/+$/, '');
}

async function safeParseJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

/**
 * Uploads a validated recipe + optional binary audio/assets to `/api/boost/render-multipart`
 * with AbortSignal and fetchFn injection support.
 */
export async function uploadBoostAssetMultipart(
  options: UploadBoostAssetMultipartOptions,
): Promise<UploadBoostAssetMultipartResult> {
  const fetchImpl = options.fetchFn ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function') {
    throw new Error('No fetch implementation available for boost multipart upload');
  }

  const { formData, recipeBytes } = buildBoostMultipartFormData(options);
  const base = normalizeBaseUrl(options.baseUrl);
  const path = options.endpointPath ?? '/api/boost/render-multipart';
  const url = `${base}${path.startsWith('/') ? path : `/${path}`}`;

  const response = await fetchImpl(url, {
    method: 'POST',
    body: formData,
    headers: options.headers,
    signal: options.signal,
  });

  const data = await safeParseJson(response);

  return {
    ok: response.ok,
    status: response.status,
    recipeBytes,
    data,
    response,
  };
}

export interface BoostJobProgress {
  status: 'submitting' | 'queued' | 'processing' | 'completed' | 'fallback' | 'failed' | 'timeout';
  jobId?: string;
  progress?: number;
  elapsedMs: number;
  attempt: number;
}

export interface SubmitAndPollBoostRenderOptions {
  recipe: BoostRecipeInput;
  baseUrl?: string;
  audio?: BoostBinaryAsset | null;
  audioFilename?: string;
  assets?: Record<string, BoostBinaryAsset | null | undefined>;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  fetchFn?: FetchLike;
  pollTimeoutMs?: number;
  pollIntervalMs?: number;
  maxPollAttempts?: number;
  maxConsecutiveInvalidPolls?: number;
  maxRecipeBytes?: number;
  compactRecipe?: boolean;
  nowFn?: () => number;
  sleepFn?: (ms: number, signal?: AbortSignal) => Promise<void>;
  onProgress?: (progress: BoostJobProgress) => void;
}

export type BoostRenderResult =
  | {
      status: 'completed';
      jobId: string;
      outputUrl: string;
      sha256?: string;
      elapsedMs: number;
      recipeBytes: number;
    }
  | {
      status: 'fallback';
      fallback: 'local-webcodecs';
      reason: string;
      recipeBytes: number;
      jobId?: string;
      elapsedMs?: number;
    }
  | {
      status: 'failed';
      jobId?: string;
      error: string;
      reason?: string;
      elapsedMs: number;
      recipeBytes: number;
    }
  | {
      status: 'timeout';
      jobId?: string;
      elapsedMs: number;
      pollTimeoutMs: number;
      recipeBytes: number;
    };

function createAbortError(reason?: unknown): Error {
  if (reason instanceof Error) return reason;
  const err = new Error(typeof reason === 'string' && reason ? reason : 'The operation was aborted');
  err.name = 'AbortError';
  return err;
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

function getErrorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(createAbortError(signal.reason));
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);

    const onAbort = () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      reject(createAbortError(signal?.reason));
    };

    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFallbackPayload(data: unknown): data is Record<string, unknown> {
  if (!isRecord(data)) return false;
  return data.fallback === 'local-webcodecs' || data.status === 'fallback';
}

function extractStringField(data: unknown, keys: string[]): string | undefined {
  if (!isRecord(data)) return undefined;
  for (const key of keys) {
    const val = data[key];
    if (typeof val === 'string' && val.length > 0) {
      return val;
    }
  }
  return undefined;
}

function hasMultipartPayloads(options: SubmitAndPollBoostRenderOptions): boolean {
  if (options.audio != null) return true;
  if (!options.assets) return false;
  return Object.values(options.assets).some((v) => v != null);
}

function sanitizeNonNegativeMs(value: number | undefined, fallbackMs: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    return fallbackMs;
  }
  return value;
}

function sanitizePositiveInt(value: number | undefined, fallbackInt: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 1) {
    return fallbackInt;
  }
  return Math.floor(value);
}

/**
 * Submits a render recipe (JSON or multipart) to the Boost API and polls `/api/boost/jobs/:jobId`
 * up to `BOOST_POLL_TIMEOUT_MS` (210s). Gracefully downgrades to `{ status: 'fallback', fallback: 'local-webcodecs' }`
 * on HTTP 200 fallback signals, 5xx responses, repeated malformed poll JSON, or network failures without throwing.
 */
export async function submitAndPollBoostRender(
  options: SubmitAndPollBoostRenderOptions,
): Promise<BoostRenderResult> {
  const {
    signal,
    fetchFn = globalThis.fetch,
    maxRecipeBytes = BOOST_RECIPE_MAX_BYTES,
    compactRecipe = false,
    nowFn = () => Date.now(),
    sleepFn = defaultSleep,
    onProgress,
  } = options;

  const pollTimeoutMs = sanitizeNonNegativeMs(options.pollTimeoutMs, BOOST_POLL_TIMEOUT_MS);
  const pollIntervalMs = sanitizeNonNegativeMs(
    options.pollIntervalMs,
    BOOST_DEFAULT_POLL_INTERVAL_MS,
  );
  const maxPollAttempts = sanitizePositiveInt(
    options.maxPollAttempts,
    BOOST_MAX_POLL_ATTEMPTS,
  );
  const maxConsecutiveInvalidPolls = sanitizePositiveInt(
    options.maxConsecutiveInvalidPolls,
    BOOST_MAX_CONSECUTIVE_INVALID_POLLS,
  );

  if (signal?.aborted) {
    throw createAbortError(signal.reason);
  }

  const prepared = prepareBoostRecipePayload(options.recipe, {
    maxBytes: maxRecipeBytes,
    compact: compactRecipe,
  });

  if (!prepared.ok) {
    return {
      status: 'failed',
      error: prepared.error,
      reason:
        prepared.error === 'RECIPE_TOO_LARGE'
          ? `Recipe JSON (${prepared.byteLength} bytes) exceeds ${prepared.maxBytes} byte limit`
          : 'Boost recipe could not be serialized to JSON',
      elapsedMs: 0,
      recipeBytes: prepared.byteLength,
    };
  }

  if (typeof fetchFn !== 'function') {
    return {
      status: 'fallback',
      fallback: 'local-webcodecs',
      reason: 'No fetch implementation available',
      recipeBytes: prepared.byteLength,
    };
  }

  const base = normalizeBaseUrl(options.baseUrl);
  const startMs = nowFn();
  onProgress?.({ status: 'submitting', elapsedMs: 0, attempt: 0 });

  let submitResponse: Response;
  let submitData: unknown;

  try {
    if (hasMultipartPayloads(options)) {
      const uploadRes = await uploadBoostAssetMultipart({
        recipe: prepared.json,
        audio: options.audio,
        audioFilename: options.audioFilename,
        assets: options.assets,
        maxRecipeBytes,
        baseUrl: base,
        headers: options.headers,
        signal,
        fetchFn,
      });
      submitResponse = uploadRes.response;
      submitData = uploadRes.data;
    } else {
      submitResponse = await fetchFn(`${base}/api/boost/render`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...options.headers,
        },
        body: prepared.json,
        signal,
      });
      submitData = await safeParseJson(submitResponse);
    }
  } catch (err) {
    if (signal?.aborted || isAbortError(err)) {
      throw err;
    }
    return {
      status: 'fallback',
      fallback: 'local-webcodecs',
      reason: `Network error during boost submit: ${getErrorMessage(err)}`,
      recipeBytes: prepared.byteLength,
      elapsedMs: Math.max(0, nowFn() - startMs),
    };
  }

  if (isFallbackPayload(submitData)) {
    const reason =
      extractStringField(submitData, ['reason', 'message', 'detail']) ??
      `Server returned local-webcodecs fallback (HTTP ${submitResponse.status})`;
    onProgress?.({
      status: 'fallback',
      elapsedMs: Math.max(0, nowFn() - startMs),
      attempt: 0,
    });
    return {
      status: 'fallback',
      fallback: 'local-webcodecs',
      reason,
      recipeBytes: prepared.byteLength,
      elapsedMs: Math.max(0, nowFn() - startMs),
    };
  }

  if (submitResponse.status >= 500) {
    return {
      status: 'fallback',
      fallback: 'local-webcodecs',
      reason: `Server error HTTP ${submitResponse.status} during boost submit`,
      recipeBytes: prepared.byteLength,
      elapsedMs: Math.max(0, nowFn() - startMs),
    };
  }

  if (!submitResponse.ok) {
    return {
      status: 'failed',
      error: extractStringField(submitData, ['error', 'code']) ?? `HTTP_${submitResponse.status}`,
      reason:
        extractStringField(submitData, ['reason', 'message', 'detail']) ??
        `Boost submit failed with HTTP ${submitResponse.status}`,
      elapsedMs: Math.max(0, nowFn() - startMs),
      recipeBytes: prepared.byteLength,
    };
  }

  if (isRecord(submitData) && submitData.status === 'completed') {
    const outputUrl = extractStringField(submitData, ['outputUrl', 'url']);
    if (outputUrl) {
      const jobId = extractStringField(submitData, ['jobId', 'id']) ?? '';
      const sha256 = extractStringField(submitData, ['sha256']);
      const elapsedMs = Math.max(0, nowFn() - startMs);
      onProgress?.({ status: 'completed', jobId, progress: 1, elapsedMs, attempt: 0 });
      return {
        status: 'completed',
        jobId,
        outputUrl,
        ...(sha256 ? { sha256 } : {}),
        elapsedMs,
        recipeBytes: prepared.byteLength,
      };
    }
  }

  const jobId = extractStringField(submitData, ['jobId', 'id']);
  if (!jobId) {
    return {
      status: 'fallback',
      fallback: 'local-webcodecs',
      reason: 'Boost submit response did not include a jobId',
      recipeBytes: prepared.byteLength,
      elapsedMs: Math.max(0, nowFn() - startMs),
    };
  }

  const pollUrl = `${base}/api/boost/jobs/${encodeURIComponent(jobId)}`;
  let attempt = 0;
  let consecutiveInvalidPolls = 0;

  while (true) {
    if (signal?.aborted) {
      throw createAbortError(signal.reason);
    }

    const elapsedBeforePoll = Math.max(0, nowFn() - startMs);
    if (elapsedBeforePoll >= pollTimeoutMs || attempt >= maxPollAttempts) {
      onProgress?.({ status: 'timeout', jobId, elapsedMs: elapsedBeforePoll, attempt });
      return {
        status: 'timeout',
        jobId,
        elapsedMs: elapsedBeforePoll,
        pollTimeoutMs,
        recipeBytes: prepared.byteLength,
      };
    }

    attempt += 1;
    let pollResponse: Response;
    let pollData: unknown;

    try {
      pollResponse = await fetchFn(pollUrl, {
        method: 'GET',
        headers: options.headers,
        signal,
      });
      pollData = await safeParseJson(pollResponse);
    } catch (err) {
      if (signal?.aborted || isAbortError(err)) {
        throw err;
      }
      return {
        status: 'fallback',
        fallback: 'local-webcodecs',
        reason: `Network error polling boost job ${jobId}: ${getErrorMessage(err)}`,
        recipeBytes: prepared.byteLength,
        jobId,
        elapsedMs: Math.max(0, nowFn() - startMs),
      };
    }

    const elapsedMs = Math.max(0, nowFn() - startMs);

    if (isFallbackPayload(pollData)) {
      const reason =
        extractStringField(pollData, ['reason', 'message', 'detail']) ??
        `Server returned local-webcodecs fallback for job ${jobId}`;
      onProgress?.({ status: 'fallback', jobId, elapsedMs, attempt });
      return {
        status: 'fallback',
        fallback: 'local-webcodecs',
        reason,
        recipeBytes: prepared.byteLength,
        jobId,
        elapsedMs,
      };
    }

    if (pollResponse.status >= 500) {
      return {
        status: 'fallback',
        fallback: 'local-webcodecs',
        reason: `Server error HTTP ${pollResponse.status} polling boost job ${jobId}`,
        recipeBytes: prepared.byteLength,
        jobId,
        elapsedMs,
      };
    }

    if (!pollResponse.ok) {
      onProgress?.({ status: 'failed', jobId, elapsedMs, attempt });
      return {
        status: 'failed',
        jobId,
        error: extractStringField(pollData, ['error', 'code']) ?? `HTTP_${pollResponse.status}`,
        reason:
          extractStringField(pollData, ['reason', 'message', 'detail']) ??
          `Boost job poll failed with HTTP ${pollResponse.status}`,
        elapsedMs,
        recipeBytes: prepared.byteLength,
      };
    }

    if (!isRecord(pollData)) {
      consecutiveInvalidPolls += 1;
      if (consecutiveInvalidPolls >= maxConsecutiveInvalidPolls) {
        const reason = `Boost job ${jobId} returned malformed JSON ${consecutiveInvalidPolls} consecutive times`;
        onProgress?.({ status: 'fallback', jobId, elapsedMs, attempt });
        return {
          status: 'fallback',
          fallback: 'local-webcodecs',
          reason,
          recipeBytes: prepared.byteLength,
          jobId,
          elapsedMs,
        };
      }
    } else {
      consecutiveInvalidPolls = 0;
      const status = pollData.status;
      const progress = typeof pollData.progress === 'number' ? pollData.progress : undefined;

      if (status === 'completed') {
        const outputUrl = extractStringField(pollData, ['outputUrl', 'url']);
        if (!outputUrl) {
          return {
            status: 'fallback',
            fallback: 'local-webcodecs',
            reason: `Boost job ${jobId} completed without an outputUrl`,
            recipeBytes: prepared.byteLength,
            jobId,
            elapsedMs,
          };
        }
        const sha256 = extractStringField(pollData, ['sha256']);
        onProgress?.({ status: 'completed', jobId, progress: 1, elapsedMs, attempt });
        return {
          status: 'completed',
          jobId,
          outputUrl,
          ...(sha256 ? { sha256 } : {}),
          elapsedMs,
          recipeBytes: prepared.byteLength,
        };
      }

      if (status === 'failed' || status === 'error') {
        const error = extractStringField(pollData, ['error', 'code']) ?? 'BOOST_JOB_FAILED';
        const reason = extractStringField(pollData, ['reason', 'message', 'detail']);
        onProgress?.({ status: 'failed', jobId, elapsedMs, attempt });
        return {
          status: 'failed',
          jobId,
          error,
          ...(reason ? { reason } : {}),
          elapsedMs,
          recipeBytes: prepared.byteLength,
        };
      }

      onProgress?.({
        status: status === 'queued' ? 'queued' : 'processing',
        jobId,
        progress,
        elapsedMs,
        attempt,
      });
    }

    if (elapsedMs >= pollTimeoutMs || attempt >= maxPollAttempts) {
      onProgress?.({ status: 'timeout', jobId, elapsedMs, attempt });
      return {
        status: 'timeout',
        jobId,
        elapsedMs,
        pollTimeoutMs,
        recipeBytes: prepared.byteLength,
      };
    }

    await sleepFn(pollIntervalMs, signal);

    const elapsedAfterSleep = Math.max(0, nowFn() - startMs);
    if (elapsedAfterSleep >= pollTimeoutMs) {
      onProgress?.({ status: 'timeout', jobId, elapsedMs: elapsedAfterSleep, attempt });
      return {
        status: 'timeout',
        jobId,
        elapsedMs: elapsedAfterSleep,
        pollTimeoutMs,
        recipeBytes: prepared.byteLength,
      };
    }
  }
}

/**
 * Edge Rig API Client for Kagit Studio 3D Pipeline (`/api/rig/*`).
 *
 * Milestone M1 (Faz 5):
 * - Zero `three`, `useStudioStore`, `exportEngine`, `studioModuleLoaders`, or `src/components/*` imports.
 * - Pre-flight Zero-Template / 100%-Quad / >= 3.0mm Cleft invariant guards.
 * - Safe JSON parsing & HTML SPA fallback protection (never throws SyntaxError or logs console.error).
 * - 2080 TL early warning + 2601 TL (`429 GPU_BUDGET_EXCEEDED`) circuit-breaker fallback.
 * - Ticketed `PUT /api/rig/raw/:jobId` upload flow when JSON payload exceeds 6 MB (`RIG_INLINE_MAX_BYTES`).
 * - RigGuidedAssistHintsV2 serialization (`partPins <= 32`, `layerOrderPairs`, `guidedViews`, etc.).
 * - Abortable `pollRigJobUntilReady` (`150_000 ms` default timeout) with progressive `draftGlbUrl -> heroGlbUrl` tier upgrade hook.
 */

import { canDispatchGpuJob } from '../../config/featureFlags';
import type {
  GpuBudgetStatus,
  RigAssistMode,
  RigBackPaletteOrView,
  RigDrawingInput,
  RigEyeMouthHint,
  RigGuidedAssistHintsV2,
  RigGuidedViewHint,
  RigJobStatus,
  RigLayerOrderPair,
  RigMaterialShadowOverride,
  RigPartPinHint,
  RigRoute,
  RigStatusResponse,
  RigSubmitRequest,
  RigUploadMode,
  SynthesisTier,
} from '../../types/rig-pipeline';

export const GPU_BUDGET_WARN_TL = 2080;
export const GPU_BUDGET_CAP_TL = 2601;
export const RIG_INLINE_MAX_BYTES = 6 * 1024 * 1024; // 6 MiB pre-parse worker cap
export const RIG_DEFAULT_POLL_TIMEOUT_MS = 360_000;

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
  sourceImageUrl?: string;
  route?: RigRoute;
  assistMode?: RigAssistMode;
  uploadMode?: RigUploadMode;
  assistHints?: RigGuidedAssistHintsV2;
  partPins?: RigPartPinHint[];
  layerOrderPairs?: Array<RigLayerOrderPair | [string, string]>;
  backPaletteOrView?: RigBackPaletteOrView | string;
  materialShadowOverride?: RigMaterialShadowOverride;
  guidedViews?: RigGuidedViewHint[];
  eyeMouthHint?: RigEyeMouthHint;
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
      uploadMode?: RigUploadMode;
      uploadedAssets?: string[];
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

export function resolveRigArtifactUrl(rawUrl: unknown, baseUrl?: string): string | null {
  if (typeof rawUrl !== 'string') return null;
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  if (/^https?:\/\//i.test(trimmed) || trimmed.startsWith('blob:') || trimmed.startsWith('data:')) {
    return trimmed;
  }
  const base = normalizeBaseUrl(baseUrl);
  if (!base) {
    return trimmed.startsWith('/') ? trimmed : `/${trimmed}`;
  }
  return trimmed.startsWith('/') ? `${base}${trimmed}` : `${base}/${trimmed}`;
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
  const warnLimit =
    typeof budgetStatus?.warningLimitTry === 'number' &&
    Number.isFinite(budgetStatus.warningLimitTry)
      ? budgetStatus.warningLimitTry
      : GPU_BUDGET_WARN_TL;
  if (
    typeof budgetStatus?.spentTry === 'number' &&
    Number.isFinite(budgetStatus.spentTry) &&
    budgetStatus.spentTry >= warnLimit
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

function utf8ByteLength(text: string): number {
  if (typeof TextEncoder !== 'undefined') {
    return new TextEncoder().encode(text).byteLength;
  }
  return text.length;
}

function clamp01(val: number): number {
  if (!Number.isFinite(val)) return 0.5;
  return Math.max(0, Math.min(1, val));
}

function dataUrlToBinary(dataUrl: string): { bytes: Uint8Array; contentType: string } {
  const trimmed = dataUrl.trim();
  const commaIdx = trimmed.indexOf(',');
  if (commaIdx < 0) {
    const encoded =
      typeof TextEncoder !== 'undefined'
        ? new TextEncoder().encode(trimmed)
        : new Uint8Array(Array.from(trimmed).map((ch) => ch.charCodeAt(0) & 0xff));
    return {
      bytes: encoded,
      contentType: 'application/octet-stream',
    };
  }
  const header = trimmed.slice(0, commaIdx);
  const body = trimmed.slice(commaIdx + 1);
  const mimeMatch = /^data:([^;,]+)/i.exec(header);
  const contentType = mimeMatch?.[1] || 'application/octet-stream';
  if (/;base64$/i.test(header)) {
    const bin = atob(body);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return { bytes, contentType };
  }
  const decoded = decodeURIComponent(body);
  const encoded =
    typeof TextEncoder !== 'undefined'
      ? new TextEncoder().encode(decoded)
      : new Uint8Array(Array.from(decoded).map((ch) => ch.charCodeAt(0) & 0xff));
  return {
    bytes: encoded,
    contentType,
  };
}

export function serializeRigGuidedAssistHintsV2(
  hints?: RigGuidedAssistHintsV2 | null
): RigGuidedAssistHintsV2 {
  if (!hints || typeof hints !== 'object') return {};

  const out: RigGuidedAssistHintsV2 = {};

  if (hints.assistMode) {
    out.assistMode = hints.assistMode;
  }

  if (Array.isArray(hints.partPins) && hints.partPins.length > 0) {
    out.partPins = hints.partPins.slice(0, 32).map((pin, idx) => ({
      id: typeof pin.id === 'string' && pin.id.trim() ? pin.id.trim() : `pin_${idx + 1}`,
      label: typeof pin.label === 'string' && pin.label.trim() ? pin.label.trim() : 'part',
      xNorm: Number(clamp01(pin.xNorm).toFixed(4)),
      yNorm: Number(clamp01(pin.yNorm).toFixed(4)),
      ...(typeof pin.radiusNorm === 'number' && Number.isFinite(pin.radiusNorm)
        ? { radiusNorm: Number(Math.max(0.01, Math.min(1, pin.radiusNorm)).toFixed(4)) }
        : {}),
      ...(typeof pin.maskDataUrl === 'string' && pin.maskDataUrl.trim()
        ? { maskDataUrl: pin.maskDataUrl.trim() }
        : {}),
      ...(typeof pin.r2RawKey === 'string' && pin.r2RawKey.trim()
        ? { r2RawKey: pin.r2RawKey.trim() }
        : {}),
    }));
  }

  if (Array.isArray(hints.layerOrderPairs) && hints.layerOrderPairs.length > 0) {
    out.layerOrderPairs = hints.layerOrderPairs
      .map((pair): RigLayerOrderPair | null => {
        if (Array.isArray(pair) && pair.length >= 2) {
          const front = String(pair[0] ?? '').trim();
          const back = String(pair[1] ?? '').trim();
          return front && back ? { front, back } : null;
        }
        if (pair && typeof pair === 'object') {
          const rec = pair as RigLayerOrderPair;
          const front = String(rec.front ?? '').trim();
          const back = String(rec.back ?? '').trim();
          if (!front || !back) return null;
          return {
            front,
            back,
            ...(typeof rec.confidence === 'number' && Number.isFinite(rec.confidence)
              ? { confidence: clamp01(rec.confidence) }
              : {}),
          };
        }
        return null;
      })
      .filter((item): item is RigLayerOrderPair => item !== null);
    if (out.layerOrderPairs.length === 0) delete out.layerOrderPairs;
  }

  if (hints.backPaletteOrView !== undefined) {
    if (typeof hints.backPaletteOrView === 'string') {
      const trimmed = hints.backPaletteOrView.trim();
      if (trimmed) out.backPaletteOrView = trimmed;
    } else if (hints.backPaletteOrView && typeof hints.backPaletteOrView === 'object') {
      out.backPaletteOrView = { ...hints.backPaletteOrView };
    }
  }

  if (hints.materialShadowOverride && typeof hints.materialShadowOverride === 'object') {
    const m = hints.materialShadowOverride;
    const matOut: RigMaterialShadowOverride = {};
    if (typeof m.preset === 'string' && m.preset.trim()) matOut.preset = m.preset.trim();
    if (typeof m.shadowWarmthShift === 'number' && Number.isFinite(m.shadowWarmthShift)) {
      matOut.shadowWarmthShift = Number(clamp01(m.shadowWarmthShift).toFixed(4));
    }
    if (typeof m.shadowDepth === 'number' && Number.isFinite(m.shadowDepth)) {
      matOut.shadowDepth = Number(clamp01(m.shadowDepth).toFixed(4));
    }
    if (typeof m.terminatorBias === 'number' && Number.isFinite(m.terminatorBias)) {
      matOut.terminatorBias = Number(Math.max(-0.25, Math.min(0.25, m.terminatorBias)).toFixed(4));
    }
    if (typeof m.specSssSigned === 'number' && Number.isFinite(m.specSssSigned)) {
      matOut.specSssSigned = Number(clamp01(m.specSssSigned).toFixed(4));
    }
    if (m.regionOverrides && typeof m.regionOverrides === 'object') {
      matOut.regionOverrides = { ...m.regionOverrides };
    }
    if (Object.keys(matOut).length > 0) {
      out.materialShadowOverride = matOut;
    }
  }

  if (Array.isArray(hints.guidedViews) && hints.guidedViews.length > 0) {
    const views = hints.guidedViews.filter(
      (v) => v && (v.angleDeg === 90 || v.angleDeg === 180 || v.angleDeg === 270)
    );
    if (views.length > 0) {
      out.guidedViews = views.map((v) => ({
        angleDeg: v.angleDeg,
        ...(typeof v.dataUrl === 'string' && v.dataUrl.trim() ? { dataUrl: v.dataUrl.trim() } : {}),
        ...(typeof v.r2RawKey === 'string' && v.r2RawKey.trim()
          ? { r2RawKey: v.r2RawKey.trim() }
          : {}),
        ...(typeof v.assetId === 'string' && v.assetId.trim() ? { assetId: v.assetId.trim() } : {}),
        ...(typeof v.width === 'number' && Number.isFinite(v.width) ? { width: v.width } : {}),
        ...(typeof v.height === 'number' && Number.isFinite(v.height) ? { height: v.height } : {}),
      }));
    }
  }

  if (hints.eyeMouthHint && typeof hints.eyeMouthHint === 'object') {
    out.eyeMouthHint = { ...hints.eyeMouthHint };
  }

  return out;
}

export interface UploadRigRawAssetOptions extends RigClientRequestOptions {
  assetKey?: string;
  uploadTicket?: string;
  rawPutUrl?: string;
  contentType?: string;
}

export async function uploadRigRawAsset(
  jobId: string,
  body: Uint8Array | ArrayBuffer | string,
  options: UploadRigRawAssetOptions = {}
): Promise<{
  ok: boolean;
  statusCode: number;
  code?: string;
  message?: string;
  r2RawKey?: string;
}> {
  const fetchFn = resolveFetch(options.fetchImpl);
  if (!fetchFn) {
    return {
      ok: false,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: 'Fetch API unavailable in current runtime',
    };
  }

  const base = normalizeBaseUrl(options.baseUrl);
  const assetKey = options.assetKey?.trim() || 'front';
  const rawCandidate =
    options.rawPutUrl && options.rawPutUrl.trim()
      ? resolveRigArtifactUrl(options.rawPutUrl, base) ||
        `${base}/api/rig/raw/${encodeURIComponent(jobId)}`
      : `${base}/api/rig/raw/${encodeURIComponent(jobId)}`;

  let targetUrl = rawCandidate;
  try {
    const isAbsolute = /^https?:\/\//i.test(rawCandidate);
    const parsedUrl = isAbsolute
      ? new URL(rawCandidate)
      : new URL(
          rawCandidate.startsWith('/') ? rawCandidate : `/${rawCandidate}`,
          'https://placeholder.local'
        );
    parsedUrl.searchParams.set('asset', assetKey);
    targetUrl = isAbsolute
      ? parsedUrl.toString()
      : `${parsedUrl.pathname}${parsedUrl.search}${parsedUrl.hash}`;
  } catch {
    const sep = rawCandidate.includes('?') ? '&' : '?';
    if (/[?&]asset=/.test(rawCandidate)) {
      targetUrl = rawCandidate.replace(
        /([?&])asset=[^&]*/,
        `$1asset=${encodeURIComponent(assetKey)}`
      );
    } else {
      targetUrl = `${rawCandidate}${sep}asset=${encodeURIComponent(assetKey)}`;
    }
  }

  const headers: Record<string, string> = {
    ...(options.headers ?? {}),
    'Content-Type': options.contentType || 'application/octet-stream',
    Accept: 'application/json',
  };
  if (options.uploadTicket) {
    headers['X-Rig-Upload-Ticket'] = options.uploadTicket;
  }

  const requestBody: BodyInit =
    body instanceof Uint8Array
      ? (body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength) as ArrayBuffer)
      : body;

  try {
    const putRes = await fetchFn(targetUrl, {
      method: 'PUT',
      headers,
      body: requestBody,
      ...(options.signal ? { signal: options.signal } : {}),
    });

    const parsed = await safeReadJsonObject(putRes);
    if (!putRes.ok) {
      return {
        ok: false,
        statusCode: putRes.status,
        code: parsed.ok && typeof parsed.data.code === 'string' ? parsed.data.code : 'RAW_UPLOAD_FAILED',
        message:
          parsed.ok && typeof parsed.data.error === 'string'
            ? parsed.data.error
            : `Raw asset upload failed (${putRes.status})`,
      };
    }

    return {
      ok: true,
      statusCode: putRes.status,
      r2RawKey:
        parsed.ok && typeof parsed.data.r2RawKey === 'string'
          ? parsed.data.r2RawKey
          : parsed.ok && typeof parsed.data.rawR2Key === 'string'
            ? parsed.data.rawR2Key
            : undefined,
    };
  } catch (err) {
    if (isAbortError(err, options.signal)) {
      return {
        ok: false,
        statusCode: 0,
        code: 'ABORTED',
        message: 'Raw upload aborted',
      };
    }
    return {
      ok: false,
      statusCode: 0,
      code: 'NETWORK_UNAVAILABLE',
      message: err instanceof Error ? err.message : 'Raw upload failed',
    };
  }
}

function extractTicketedAssetsFromPayload(payload: RigSubmitRequest): {
  metadataPayload: RigSubmitRequest;
  assetBlobs: Map<string, { bytes: Uint8Array; contentType: string }>;
} {
  const assetBlobs = new Map<string, { bytes: Uint8Array; contentType: string }>();
  const metadataPayload: RigSubmitRequest = {
    ...payload,
    uploadMode: 'ticketed_r2',
    ticketedUpload: true,
  };

  if (payload.drawing && typeof payload.drawing === 'object') {
    const drawingCopy: RigDrawingInput = { ...payload.drawing };
    if (typeof drawingCopy.dataUrl === 'string' && drawingCopy.dataUrl.length > 0) {
      assetBlobs.set('front', dataUrlToBinary(drawingCopy.dataUrl));
      delete drawingCopy.dataUrl;
    }
    metadataPayload.drawing = drawingCopy;
  }

  if (Array.isArray(payload.guidedViews) && payload.guidedViews.length > 0) {
    metadataPayload.guidedViews = payload.guidedViews.map((view) => {
      const viewCopy: RigGuidedViewHint = { ...view };
      if (typeof viewCopy.dataUrl === 'string' && viewCopy.dataUrl.length > 0) {
        const key = `view_${viewCopy.angleDeg}`;
        assetBlobs.set(key, dataUrlToBinary(viewCopy.dataUrl));
        delete viewCopy.dataUrl;
      }
      return viewCopy;
    });
  }

  if (payload.backPaletteOrView && typeof payload.backPaletteOrView === 'object') {
    const backCopy: RigBackPaletteOrView = { ...payload.backPaletteOrView };
    if (typeof backCopy.dataUrl === 'string' && backCopy.dataUrl.length > 0) {
      if (!assetBlobs.has('view_180')) {
        assetBlobs.set('view_180', dataUrlToBinary(backCopy.dataUrl));
      }
      delete backCopy.dataUrl;
    }
    metadataPayload.backPaletteOrView = backCopy;
  }

  if (Array.isArray(payload.partPins) && payload.partPins.length > 0) {
    metadataPayload.partPins = payload.partPins.map((pin) => {
      const pinCopy: RigPartPinHint = { ...pin };
      if (typeof pinCopy.maskDataUrl === 'string' && pinCopy.maskDataUrl.length > 0) {
        assetBlobs.set(`pin_mask_${pinCopy.id}`, dataUrlToBinary(pinCopy.maskDataUrl));
        delete pinCopy.maskDataUrl;
      }
      return pinCopy;
    });
  }

  if (assetBlobs.size === 0) {
    // Fallback when payload size exceeds 6 MB without standard dataUrl fields
    const fullBytes =
      typeof TextEncoder !== 'undefined'
        ? new TextEncoder().encode(JSON.stringify(payload))
        : new Uint8Array(0);
    assetBlobs.set('front', { bytes: fullBytes, contentType: 'application/json' });
    delete metadataPayload.sourceImageUrl;
  }

  metadataPayload.pendingAssets = Array.from(assetBlobs.keys());
  return { metadataPayload, assetBlobs };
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

  const rawPins = options.partPins ?? options.assistHints?.partPins;
  if (Array.isArray(rawPins) && rawPins.length > 32) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 400,
      code: 'INVALID_PART_PINS',
      message: 'partPins must not exceed 32 pins',
      budgetWarning: false,
    };
  }

  const rawGuidedViews = options.guidedViews ?? options.assistHints?.guidedViews;
  if (
    Array.isArray(rawGuidedViews) &&
    rawGuidedViews.some((v) => !v || (v.angleDeg !== 90 && v.angleDeg !== 180 && v.angleDeg !== 270))
  ) {
    return {
      ok: false,
      fallbackRequired: false,
      statusCode: 400,
      code: 'INVALID_GUIDED_VIEW_ANGLE',
      message: 'guidedViews angleDeg must be 90, 180, or 270',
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

  const serializedHints = serializeRigGuidedAssistHintsV2({
    ...(options.assistHints ?? {}),
    ...(options.assistMode ? { assistMode: options.assistMode } : {}),
    ...(options.partPins ? { partPins: options.partPins } : {}),
    ...(options.layerOrderPairs ? { layerOrderPairs: options.layerOrderPairs } : {}),
    ...(options.backPaletteOrView !== undefined ? { backPaletteOrView: options.backPaletteOrView } : {}),
    ...(options.materialShadowOverride
      ? { materialShadowOverride: options.materialShadowOverride }
      : {}),
    ...(options.guidedViews ? { guidedViews: options.guidedViews } : {}),
    ...(options.eyeMouthHint ? { eyeMouthHint: options.eyeMouthHint } : {}),
  });

  const payload: RigSubmitRequest = {
    jobId,
    ...(options.userId ? { userId: options.userId } : {}),
    ...(options.characterId ? { characterId: options.characterId } : {}),
    clientTimestamp: new Date().toISOString(),
    ...(options.drawing ? { drawing: options.drawing } : {}),
    ...(options.sourceImageUrl ? { sourceImageUrl: options.sourceImageUrl } : {}),
    ...(options.route ? { route: options.route } : {}),
    ...(serializedHints.assistMode ? { assistMode: serializedHints.assistMode } : {}),
    ...(options.uploadMode ? { uploadMode: options.uploadMode } : {}),
    ...(serializedHints.partPins ? { partPins: serializedHints.partPins } : {}),
    ...(serializedHints.layerOrderPairs
      ? { layerOrderPairs: serializedHints.layerOrderPairs }
      : {}),
    ...(serializedHints.backPaletteOrView !== undefined
      ? { backPaletteOrView: serializedHints.backPaletteOrView }
      : {}),
    ...(serializedHints.materialShadowOverride
      ? { materialShadowOverride: serializedHints.materialShadowOverride }
      : {}),
    ...(serializedHints.guidedViews ? { guidedViews: serializedHints.guidedViews } : {}),
    ...(serializedHints.eyeMouthHint ? { eyeMouthHint: serializedHints.eyeMouthHint } : {}),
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

  const inlineJson = JSON.stringify(payload);
  const needsTicketedUpload =
    options.uploadMode === 'ticketed_r2' || utf8ByteLength(inlineJson) > RIG_INLINE_MAX_BYTES;

  const sendSubmitPost = async (
    bodyPayload: RigSubmitRequest,
    serializedBody?: string
  ): Promise<
    | { ok: true; res: Response; data: Record<string, unknown> }
    | { ok: false; result: RigSubmitClientResult }
  > => {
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
        body: serializedBody ?? JSON.stringify(bodyPayload),
        ...(options.signal ? { signal: options.signal } : {}),
      });
    } catch (err) {
      if (isAbortError(err, options.signal)) {
        return {
          ok: false,
          result: {
            ok: false,
            fallbackRequired: false,
            statusCode: 0,
            code: 'ABORTED',
            message: 'Rig submission aborted',
            budgetWarning: false,
          },
        };
      }
      return {
        ok: false,
        result: {
          ok: false,
          fallbackRequired: true,
          statusCode: 0,
          code: 'NETWORK_UNAVAILABLE',
          message: err instanceof Error ? err.message : 'Network request failed',
          budgetWarning: false,
        },
      };
    }

    const parsed = await safeReadJsonObject(res);
    if (!parsed.ok) {
      return {
        ok: false,
        result: {
          ok: false,
          fallbackRequired: true,
          statusCode: res.status || 0,
          code: parsed.code,
          message: parsed.message,
          budgetWarning: hasBudgetWarning(res.headers, null),
        },
      };
    }

    return { ok: true, res, data: parsed.data };
  };

  let useTicketedFlow = needsTicketedUpload;
  let ticketedExtraction = useTicketedFlow ? extractTicketedAssetsFromPayload(payload) : null;

  let postOutcome = await sendSubmitPost(
    ticketedExtraction ? ticketedExtraction.metadataPayload : payload,
    ticketedExtraction ? undefined : inlineJson
  );
  if (!postOutcome.ok) {
    return postOutcome.result;
  }

  // Fallback to ticketed PUT upload if server enforces 6 MB cap with 413 USE_TICKETED_UPLOAD
  if (
    !useTicketedFlow &&
    (postOutcome.res.status === 413 || postOutcome.data.code === 'USE_TICKETED_UPLOAD')
  ) {
    useTicketedFlow = true;
    ticketedExtraction = extractTicketedAssetsFromPayload(payload);
    postOutcome = await sendSubmitPost(ticketedExtraction.metadataPayload);
    if (!postOutcome.ok) {
      return postOutcome.result;
    }
  }

  const { res, data } = postOutcome;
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
  let rawR2Key = typeof data.rawR2Key === 'string' ? data.rawR2Key : '';
  const uploadedAssets: string[] = [];

  if (useTicketedFlow && ticketedExtraction && ticketedExtraction.assetBlobs.size > 0) {
    const uploadTicket =
      typeof data.uploadTicket === 'string'
        ? data.uploadTicket
        : typeof data.ticket === 'string'
          ? data.ticket
          : undefined;
    const rawPutUrl =
      typeof data.rawUploadUrl === 'string'
        ? data.rawUploadUrl
        : typeof data.rawPutUrl === 'string'
          ? data.rawPutUrl
          : typeof data.putUrl === 'string'
            ? data.putUrl
            : undefined;

    for (const [assetKey, blob] of ticketedExtraction.assetBlobs.entries()) {
      const putOutcome = await uploadRigRawAsset(resolvedJobId, blob.bytes, {
        assetKey,
        uploadTicket,
        rawPutUrl,
        contentType: blob.contentType,
        baseUrl: options.baseUrl,
        fetchImpl: fetchFn,
        headers: options.headers,
        signal: options.signal,
      });
      if (!putOutcome.ok) {
        return {
          ok: false,
          fallbackRequired: putOutcome.statusCode >= 500 || putOutcome.statusCode === 429,
          statusCode: putOutcome.statusCode,
          code: putOutcome.code ?? 'RAW_UPLOAD_FAILED',
          message: putOutcome.message ?? `Failed to upload raw asset '${assetKey}'`,
          budgetWarning,
          budgetStatus,
        };
      }
      if (putOutcome.r2RawKey && !rawR2Key) {
        rawR2Key = putOutcome.r2RawKey;
      }
      uploadedAssets.push(assetKey);
    }
  }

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
    rawR2Key,
    ...(useTicketedFlow ? { uploadMode: 'ticketed_r2', uploadedAssets } : {}),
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
  const base = normalizeBaseUrl(options.baseUrl);
  if (job.artifacts && typeof job.artifacts === 'object') {
    job.artifacts = {
      ...job.artifacts,
      draftGlbUrl: resolveRigArtifactUrl(job.artifacts.draftGlbUrl, base),
      heroGlbUrl: resolveRigArtifactUrl(job.artifacts.heroGlbUrl, base),
      metadataUrl: resolveRigArtifactUrl(job.artifacts.metadataUrl, base),
    };
  } else if (typeof job.glbR2Key === 'string' && job.glbR2Key.length > 0) {
    const encodedId = encodeURIComponent(job.jobId || cleanJobId);
    job.artifacts = {
      draftGlbUrl: resolveRigArtifactUrl(`/api/rig/artifact/${encodedId}?tier=draft`, base),
      heroGlbUrl: resolveRigArtifactUrl(`/api/rig/artifact/${encodedId}?tier=hero`, base),
      metadataUrl: null,
      glbR2Key: job.glbR2Key,
    };
  }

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
  const capTry =
    typeof budgetRaw.hardCapLimitTry === 'number' && Number.isFinite(budgetRaw.hardCapLimitTry)
      ? budgetRaw.hardCapLimitTry
      : GPU_BUDGET_CAP_TL;
  const dispatchDecision = canDispatchGpuJob(spentTry, 0);
  const hardCapped = budgetRaw.hardCapped === true || spentTry >= capTry;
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
      : RIG_DEFAULT_POLL_TIMEOUT_MS;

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

import type {
  DrawingSourceKind,
  StrataGateId,
  StrataGateState,
  StrataMotionPresetId,
} from '../engine-slot/types';
import { deflateRawSync, inflateRawSync } from './zipBuilder';
import { parseSafeJson } from './archiveValidator';
import { sanitizeRasterDataUrl } from './actorSchemaValidator';
import {
  CANONICAL_SHARE_HASH_PREFIX,
  stripShareHashPrefix,
} from './legacyStorageMigration';

/**
 * Actor Showcase Share Codec (`src/platform/shareCodec.ts`).
 * Replaces legacy stroke/toy/world share payloads with `ActorShowcaseSnapshot`
 * (Deflate + dotless Base64URL for `/api/share` and `#inktrope=` URLs).
 */

export interface ActorShowcaseSnapshot {
  readonly v: 2;
  readonly kind: 'actor-showcase';
  readonly actorName: string;
  readonly sourceKind: DrawingSourceKind;
  readonly sourceImageDataUrl?: string;
  readonly width: number;
  readonly height: number;
  readonly gateStates: Readonly<Record<StrataGateId, StrataGateState>>;
  readonly scenePreset?: StrataMotionPresetId;
  readonly speechText?: string;
  readonly createdAt: string;
}

export type ShareEnvelopeKind = 'actor-showcase' | 'project' | 'stage-image';

export type FetchShareShowcaseResult =
  | {
      readonly status: 'ok';
      readonly snapshot: ActorShowcaseSnapshot;
      readonly sourceKind: ShareEnvelopeKind;
    }
  | { readonly status: 'not-found' }
  | { readonly status: 'invalid' }
  | { readonly status: 'error' };

export const MAX_SHARE_TOKEN_CHARS = 520_000;
export const MAX_SHARE_COMPRESSED_BYTES = 512 * 1024;
export const MAX_SHARE_INFLATED_BYTES = 2 * 1024 * 1024;

const VALID_SOURCE_KINDS = new Set<DrawingSourceKind>(['digital-file', 'paper-photo', 'sample']);
const VALID_GATE_STATES = new Set<StrataGateState>([
  'disconnected',
  'idle',
  'queued',
  'running',
  'ready',
  'error',
]);
const VALID_MOTION_PRESETS = new Set<StrataMotionPresetId>(['wave', 'walk', 'turn360', 'idle']);
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;
const SAFE_SHARE_ID_RE = /^[A-Za-z0-9_-]{6,32}$/;

function createAbortError(): Error {
  if (typeof DOMException === 'function') {
    return new DOMException('Aborted', 'AbortError');
  }
  const err = new Error('Aborted');
  err.name = 'AbortError';
  return err;
}

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof Error && err.name === 'AbortError') ||
    (typeof DOMException === 'function' && err instanceof DOMException && err.name === 'AbortError')
  );
}

function bytesToBase64Url(bytes: Uint8Array): string {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function base64UrlToBytes(b64: string): Uint8Array {
  if (!b64 || !/^[A-Za-z0-9\-_+/=]+$/.test(b64)) {
    throw new Error('Invalid Base64URL share token');
  }
  const norm = b64.replace(/-/g, '+').replace(/_/g, '/');
  if (norm.length % 4 === 1) {
    throw new Error('Malformed Base64URL token length');
  }
  const pad = norm.length % 4 === 0 ? '' : '='.repeat(4 - (norm.length % 4));
  const bin = atob(norm + pad);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function sanitizeGateStates(raw: unknown): Record<StrataGateId, StrataGateState> {
  const src = raw && typeof raw === 'object' && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : {};
  const pick = (id: StrataGateId): StrataGateState =>
    VALID_GATE_STATES.has(src[id] as StrataGateState)
      ? (src[id] as StrataGateState)
      : 'disconnected';
  return {
    gate0: pick('gate0'),
    gate1: pick('gate1'),
    gate2: pick('gate2'),
    gate3: pick('gate3'),
  };
}

/**
 * Encodes an `ActorShowcaseSnapshot` into a dotless Base64URL Deflate string
 * compatible with Worker `/api/share` (`BASE64URL_RE = /^[A-Za-z0-9_-]+$/`).
 */
export function encodeActorShowcaseToken(
  snapshot: Omit<ActorShowcaseSnapshot, 'v' | 'kind'> & { v?: 2; kind?: 'actor-showcase' }
): string {
  const safeImageUrl = snapshot.sourceImageDataUrl
    ? sanitizeRasterDataUrl(snapshot.sourceImageDataUrl) ?? undefined
    : undefined;

  const payload: ActorShowcaseSnapshot = {
    v: 2,
    kind: 'actor-showcase',
    actorName: String(snapshot.actorName || 'Oyuncu').trim().slice(0, 80) || 'Oyuncu',
    sourceKind: VALID_SOURCE_KINDS.has(snapshot.sourceKind)
      ? snapshot.sourceKind
      : 'digital-file',
    ...(safeImageUrl ? { sourceImageDataUrl: safeImageUrl } : {}),
    width: Math.max(64, Math.min(4096, Math.round(Number(snapshot.width) || 512))),
    height: Math.max(64, Math.min(4096, Math.round(Number(snapshot.height) || 512))),
    gateStates: sanitizeGateStates(snapshot.gateStates),
    ...(snapshot.scenePreset && VALID_MOTION_PRESETS.has(snapshot.scenePreset)
      ? { scenePreset: snapshot.scenePreset }
      : {}),
    ...(typeof snapshot.speechText === 'string' && snapshot.speechText.trim()
      ? { speechText: snapshot.speechText.trim().slice(0, 280) }
      : {}),
    createdAt:
      typeof snapshot.createdAt === 'string' && snapshot.createdAt
        ? snapshot.createdAt.slice(0, 64)
        : new Date().toISOString(),
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(payload));
  const deflated = deflateRawSync(jsonBytes);
  return bytesToBase64Url(deflated);
}

/**
 * Safely decodes a dotless Base64URL Deflate `ActorShowcaseSnapshot` token,
 * supporting canonical and legacy hash prefixes via `legacyStorageMigration.ts`.
 */
export function decodeActorShowcaseToken(rawToken: string): ActorShowcaseSnapshot | null {
  try {
    if (typeof rawToken !== 'string') return null;
    let raw = rawToken.trim();
    if (!raw || raw.length > MAX_SHARE_TOKEN_CHARS + 64) return null;
    try {
      raw = decodeURIComponent(raw);
    } catch {
      // keep raw when not percent-encoded
    }

    const { token } = stripShareHashPrefix(raw);
    const clean = token.trim();
    if (!clean || clean.length > MAX_SHARE_TOKEN_CHARS) return null;

    const compressed = base64UrlToBytes(clean);
    if (compressed.byteLength === 0 || compressed.byteLength > MAX_SHARE_COMPRESSED_BYTES) {
      return null;
    }

    const inflated = inflateRawSync(compressed, MAX_SHARE_INFLATED_BYTES);
    const jsonText = new TextDecoder('utf-8', { fatal: true }).decode(inflated);
    const parsed = parseSafeJson<Record<string, unknown>>(jsonText, {
      maxBytes: MAX_SHARE_INFLATED_BYTES,
      maxDepth: 12,
      maxNodes: 25_000,
    });

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
    if (parsed.v !== 2 || parsed.kind !== 'actor-showcase') return null;

    let safeImageUrl: string | undefined;
    if (
      parsed.sourceImageDataUrl !== undefined &&
      parsed.sourceImageDataUrl !== null &&
      parsed.sourceImageDataUrl !== ''
    ) {
      const sanitized = sanitizeRasterDataUrl(parsed.sourceImageDataUrl);
      if (!sanitized) return null;
      safeImageUrl = sanitized;
    }

    return {
      v: 2,
      kind: 'actor-showcase',
      actorName:
        typeof parsed.actorName === 'string' && parsed.actorName.trim()
          ? parsed.actorName.trim().slice(0, 80)
          : 'Oyuncu',
      sourceKind: VALID_SOURCE_KINDS.has(parsed.sourceKind as DrawingSourceKind)
        ? (parsed.sourceKind as DrawingSourceKind)
        : 'digital-file',
      ...(safeImageUrl ? { sourceImageDataUrl: safeImageUrl } : {}),
      width: Math.max(64, Math.min(4096, Math.round(Number(parsed.width) || 512))),
      height: Math.max(64, Math.min(4096, Math.round(Number(parsed.height) || 512))),
      gateStates: sanitizeGateStates(parsed.gateStates),
      ...(VALID_MOTION_PRESETS.has(parsed.scenePreset as StrataMotionPresetId)
        ? { scenePreset: parsed.scenePreset as StrataMotionPresetId }
        : {}),
      ...(typeof parsed.speechText === 'string' && parsed.speechText.trim()
        ? { speechText: parsed.speechText.trim().slice(0, 280) }
        : {}),
      createdAt:
        typeof parsed.createdAt === 'string' && parsed.createdAt
          ? parsed.createdAt.slice(0, 64)
          : new Date().toISOString(),
    };
  } catch {
    return null;
  }
}

export function isValidDotlessShareToken(token: string): boolean {
  return typeof token === 'string' && token.length > 0 && BASE64URL_RE.test(token);
}

/**
 * Publishes an `ActorShowcaseSnapshot` to `/api/share` returning `/s/:id`.
 * Falls back cleanly to a canonical `#inktrope=<token>` URL when offline,
 * while propagating caller `AbortSignal` cancellations as `AbortError`.
 */
export async function publishActorShowcaseShare(
  snapshot: Omit<ActorShowcaseSnapshot, 'v' | 'kind'>,
  opts?: { signal?: AbortSignal }
): Promise<{ url: string; shareId: string | null; offlineFallback: boolean }> {
  const externalSignal = opts?.signal;
  if (externalSignal?.aborted) {
    throw createAbortError();
  }

  const payloadB64 = encodeActorShowcaseToken(snapshot);
  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'https://inktrope.com';

  if (typeof fetch === 'function' && payloadB64.length <= 490_000) {
    try {
      const res = await fetch('/api/share', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        ...(externalSignal ? { signal: externalSignal } : {}),
        body: JSON.stringify({
          kind: 'actor-showcase',
          payloadB64,
          mimeType: 'application/x-inktrope-actor-showcase',
        }),
      });
      if (externalSignal?.aborted) {
        throw createAbortError();
      }
      if (res.ok) {
        const json = (await res.json()) as { id?: unknown };
        if (externalSignal?.aborted) {
          throw createAbortError();
        }
        if (typeof json?.id === 'string' && SAFE_SHARE_ID_RE.test(json.id)) {
          return {
            url: `${origin}/s/${json.id}`,
            shareId: json.id,
            offlineFallback: false,
          };
        }
      }
    } catch (err) {
      if (externalSignal?.aborted || isAbortError(err)) {
        throw createAbortError();
      }
      // Offline fallback below
    }
  }

  if (externalSignal?.aborted) {
    throw createAbortError();
  }

  return {
    url: `${origin}/#${CANONICAL_SHARE_HASH_PREFIX}=${payloadB64}`,
    shareId: null,
    offlineFallback: true,
  };
}

function parseEnvelopeKind(raw: unknown): ShareEnvelopeKind {
  if (raw === 'project' || raw === 'stage-image') return raw;
  return 'actor-showcase';
}

function adaptLegacyShareSnapshot(
  parsed: Record<string, unknown>,
  envelopeKind: ShareEnvelopeKind
): ActorShowcaseSnapshot | null {
  const imageCandidates = [
    parsed.sourceImageDataUrl,
    parsed.stageImageDataUrl,
    parsed.imageDataUrl,
    parsed.previewDataUrl,
    parsed.thumbnailDataUrl,
    parsed.dataUrl,
  ];
  let safeImageUrl: string | undefined;
  for (const candidate of imageCandidates) {
    if (typeof candidate === 'string' && candidate.trim()) {
      const sanitized = sanitizeRasterDataUrl(candidate);
      if (sanitized) {
        safeImageUrl = sanitized;
        break;
      }
    }
  }

  const rawName =
    typeof parsed.actorName === 'string' && parsed.actorName.trim()
      ? parsed.actorName
      : typeof parsed.name === 'string' && parsed.name.trim()
        ? parsed.name
        : typeof parsed.title === 'string' && parsed.title.trim()
          ? parsed.title
          : envelopeKind === 'stage-image'
            ? 'Sahne Görseli'
            : 'Oyuncu';

  return {
    v: 2,
    kind: 'actor-showcase',
    actorName: String(rawName).trim().slice(0, 80) || 'Oyuncu',
    sourceKind: VALID_SOURCE_KINDS.has(parsed.sourceKind as DrawingSourceKind)
      ? (parsed.sourceKind as DrawingSourceKind)
      : 'digital-file',
    ...(safeImageUrl ? { sourceImageDataUrl: safeImageUrl } : {}),
    width: Math.max(64, Math.min(4096, Math.round(Number(parsed.width) || 512))),
    height: Math.max(64, Math.min(4096, Math.round(Number(parsed.height) || 512))),
    gateStates: sanitizeGateStates(parsed.gateStates),
    ...(VALID_MOTION_PRESETS.has(parsed.scenePreset as StrataMotionPresetId)
      ? { scenePreset: parsed.scenePreset as StrataMotionPresetId }
      : {}),
    ...(typeof parsed.speechText === 'string' && parsed.speechText.trim()
      ? { speechText: parsed.speechText.trim().slice(0, 280) }
      : {}),
    createdAt:
      typeof parsed.createdAt === 'string' && parsed.createdAt
        ? parsed.createdAt.slice(0, 64)
        : new Date().toISOString(),
  };
}

/**
 * Decodes either a canonical `v: 2` `'actor-showcase'` token or a legacy
 * `'project'` / `'stage-image'` share envelope safely.
 */
export function decodeShareEnvelopeToken(
  rawToken: string,
  envelopeKind: ShareEnvelopeKind = 'actor-showcase'
): ActorShowcaseSnapshot | null {
  const canonical = decodeActorShowcaseToken(rawToken);
  if (canonical) return canonical;

  if (envelopeKind === 'actor-showcase') return null;

  try {
    if (typeof rawToken !== 'string') return null;
    let raw = rawToken.trim();
    if (!raw || raw.length > MAX_SHARE_TOKEN_CHARS + 64) return null;
    try {
      raw = decodeURIComponent(raw);
    } catch {
      // keep raw when not percent-encoded
    }
    const { token } = stripShareHashPrefix(raw);
    const clean = token.trim();
    if (!clean || clean.length > MAX_SHARE_TOKEN_CHARS) return null;

    const compressed = base64UrlToBytes(clean);
    if (compressed.byteLength === 0 || compressed.byteLength > MAX_SHARE_COMPRESSED_BYTES) {
      return null;
    }

    const inflated = inflateRawSync(compressed, MAX_SHARE_INFLATED_BYTES);
    const jsonText = new TextDecoder('utf-8', { fatal: true }).decode(inflated);
    const parsed = parseSafeJson<Record<string, unknown>>(jsonText, {
      maxBytes: MAX_SHARE_INFLATED_BYTES,
      maxDepth: 12,
      maxNodes: 25_000,
    });
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
    return adaptLegacyShareSnapshot(parsed, envelopeKind);
  } catch {
    return null;
  }
}

/**
 * Fetches and validates an `'actor-showcase'` (or backward-compatible `'project'` / `'stage-image'`)
 * share package from `GET /api/share/:id` with explicit UI recovery status and merged
 * external `AbortSignal` + internal 6s timeout cancellation.
 */
export async function fetchShareShowcaseResult(
  shareId: string,
  opts?: { signal?: AbortSignal }
): Promise<FetchShareShowcaseResult> {
  const externalSignal = opts?.signal;
  if (externalSignal?.aborted) {
    throw createAbortError();
  }
  if (!shareId || !SAFE_SHARE_ID_RE.test(shareId)) {
    return { status: 'invalid' };
  }
  if (typeof fetch !== 'function') {
    return { status: 'error' };
  }
  const ctrl = new AbortController();
  const onExternalAbort = () => {
    if (!ctrl.signal.aborted) {
      ctrl.abort(externalSignal?.reason);
    }
  };
  if (externalSignal) {
    externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }
  const timer = setTimeout(() => ctrl.abort(), 6_000);
  if (typeof (timer as unknown as { unref?: () => void })?.unref === 'function') {
    (timer as unknown as { unref: () => void }).unref();
  }
  try {
    const res = await fetch(`/api/share/${encodeURIComponent(shareId)}`, {
      signal: ctrl.signal,
    });
    if (externalSignal?.aborted) {
      throw createAbortError();
    }
    if (res.status === 404 || res.status === 410) {
      return { status: 'not-found' };
    }
    if (res.status === 400) {
      return { status: 'invalid' };
    }
    if (!res.ok) {
      return { status: 'error' };
    }
    const text = await res.text();
    if (externalSignal?.aborted) {
      throw createAbortError();
    }
    const json = parseSafeJson<{ kind?: unknown; payloadB64?: unknown }>(text, {
      maxBytes: 2 * 1024 * 1024,
      maxDepth: 8,
    });
    if (typeof json?.payloadB64 !== 'string' || !json.payloadB64.trim()) {
      return { status: 'invalid' };
    }
    const sourceKind = parseEnvelopeKind(json.kind);
    const snapshot = decodeShareEnvelopeToken(json.payloadB64, sourceKind);
    if (!snapshot) {
      return { status: 'invalid' };
    }
    return { status: 'ok', snapshot, sourceKind };
  } catch (err) {
    if (externalSignal?.aborted) {
      throw createAbortError();
    }
    if (isAbortError(err)) {
      return { status: 'error' };
    }
    return { status: 'error' };
  } finally {
    clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }
}

/**
 * Fetches and validates an `ActorShowcaseSnapshot` from `GET /api/share/:id`.
 */
export async function fetchActorShowcaseById(
  shareId: string,
  opts?: { signal?: AbortSignal }
): Promise<ActorShowcaseSnapshot | null> {
  const result = await fetchShareShowcaseResult(shareId, opts);
  return result.status === 'ok' ? result.snapshot : null;
}

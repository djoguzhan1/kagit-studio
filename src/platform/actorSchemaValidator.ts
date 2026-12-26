import type {
  DrawingSourceKind,
  StrataGate0Output,
  StrataGate1Output,
  StrataGate2Output,
  StrataGateId,
  StrataGateState,
  StrataMotionPresetId,
  StrataSceneDraft,
  StrataSpeechDraft,
  StrataTimelineClip,
} from '../engine-slot/types';
import type {
  InktropeActor,
  QuarantinedProjectSummary,
  StudioLocale,
} from '../types/studio';
import { hasForbiddenMarkupSignature, sniffCanonicalMediaMime } from './canonicalMediaMime';
import { translate } from '../i18n/translations';

export const MAX_RASTER_DATA_URL_BYTES = 6 * 1024 * 1024; // 6 MB decoded raster cap
export const MAX_RASTER_DATA_URL_DIMENSION = 4_096;
export const MAX_RASTER_DATA_URL_PIXELS = 4_096 * 4_096;
export const MAX_ACTOR_DIMENSION = 4_096;
export const MIN_ACTOR_DIMENSION = 64;

const SAFE_BLOB_KEY_RE = /^[a-zA-Z0-9._:-]{1,128}$/;
const FORBIDDEN_PROTO_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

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

export interface SanitizeRasterDataUrlOptions {
  maxBytes?: number;
  maxDimension?: number;
  maxPixels?: number;
}

export interface QuarantinedActorRecord extends QuarantinedProjectSummary {
  rawId: string;
  rawJsonPreview: string;
  extractedBlobKeys: string[];
}

export interface PartitionSanitizeActorsResult {
  valid: InktropeActor[];
  quarantined: QuarantinedActorRecord[];
  mutatedCount: number;
}

function localFallbackId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

export function createDefaultGateStates(): Record<StrataGateId, StrataGateState> {
  return {
    gate0: 'disconnected',
    gate1: 'disconnected',
    gate2: 'disconnected',
    gate3: 'disconnected',
  };
}

export function createDefaultSceneDraft(): StrataSceneDraft {
  return {
    activePreset: 'idle',
    speech: { kind: 'none' },
    autoBlink: true,
    eyeFollowEnabled: true,
    eyeTargetNormalized: null,
    clips: [],
  };
}

export function isSafeBlobKeyString(val: unknown): val is string {
  if (typeof val !== 'string') return false;
  const trimmed = val.trim();
  if (!trimmed || FORBIDDEN_PROTO_KEYS.has(trimmed)) return false;
  if (
    trimmed.includes('..') ||
    trimmed.includes('/') ||
    trimmed.includes('\\') ||
    trimmed.includes('\0')
  ) {
    return false;
  }
  return SAFE_BLOB_KEY_RE.test(trimmed);
}

export function sanitizeBlobKeyOrNull(val: unknown): string | null {
  return isSafeBlobKeyString(val) ? val.trim() : null;
}

function decodeBase64Prefix(b64: string, maxChars: number): Uint8Array | null {
  const sliceLen = Math.min(b64.length, maxChars - (maxChars % 4));
  const target = sliceLen > 0 ? b64.slice(0, sliceLen) : b64;
  try {
    if (typeof atob === 'function') {
      const bin = atob(target);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        out[i] = bin.charCodeAt(i);
      }
      return out;
    }
    const bufCtor = (
      globalThis as unknown as {
        Buffer?: { from(s: string, enc: string): Uint8Array };
      }
    ).Buffer;
    if (bufCtor) {
      return new Uint8Array(bufCtor.from(target, 'base64'));
    }
    return null;
  } catch {
    return null;
  }
}

function sniffGifHeader(
  bytes: Uint8Array,
  maxDimension: number,
  maxPixels: number
): { ok: boolean; width?: number; height?: number } {
  if (bytes.byteLength < 6) return { ok: false };
  const isGif87 =
    bytes[0] === 0x47 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x38 &&
    bytes[4] === 0x37 &&
    bytes[5] === 0x61;
  const isGif89 =
    bytes[0] === 0x47 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x38 &&
    bytes[4] === 0x39 &&
    bytes[5] === 0x61;
  if (!isGif87 && !isGif89) return { ok: false };
  if (bytes.byteLength === 6) return { ok: true };
  if (bytes.byteLength < 10) return { ok: false };
  const width = (bytes[6] | (bytes[7] << 8)) >>> 0;
  const height = (bytes[8] | (bytes[9] << 8)) >>> 0;
  if (
    width <= 0 ||
    height <= 0 ||
    width > maxDimension ||
    height > maxDimension ||
    width * height > maxPixels
  ) {
    return { ok: false, width, height };
  }
  return { ok: true, width, height };
}

/**
 * Validates and normalizes inline `data:image/(png|jpeg|webp|gif);base64,...` strings.
 * Strictly strips external tracking URLs, `image/svg+xml` / `text/html` XSS vectors,
 * malformed Base64 payloads, `> 6 MB` byte bombs, and `> 4096x4096` pixel decompression bombs.
 */
export function sanitizeRasterDataUrl(
  url: unknown,
  opts?: SanitizeRasterDataUrlOptions
): string | null {
  if (typeof url !== 'string') return null;
  const trimmed = url.trim();
  if (!trimmed) return null;

  const maxBytes = opts?.maxBytes ?? MAX_RASTER_DATA_URL_BYTES;
  const maxDimension = opts?.maxDimension ?? MAX_RASTER_DATA_URL_DIMENSION;
  const maxPixels = opts?.maxPixels ?? MAX_RASTER_DATA_URL_PIXELS;

  const maxAllowedChars = Math.ceil((maxBytes * 4) / 3) + 256;
  if (trimmed.length > maxAllowedChars) return null;

  const commaIdx = trimmed.indexOf(',');
  if (commaIdx < 18 || commaIdx > 128) return null;

  const header = trimmed.slice(0, commaIdx).trim().toLowerCase();
  const headerMatch = /^data:image\/(png|jpeg|jpg|webp|gif);base64$/.exec(header);
  if (!headerMatch) return null;

  const declaredSub = headerMatch[1] === 'jpg' ? 'jpeg' : headerMatch[1];
  const expectedMime = `image/${declaredSub}` as
    | 'image/png'
    | 'image/jpeg'
    | 'image/webp'
    | 'image/gif';

  const cleanB64 = trimmed.slice(commaIdx + 1).replace(/\s+/g, '');
  if (cleanB64.length < 8) return null;

  const rem = cleanB64.length % 4;
  if (rem === 1) return null;
  const paddedB64 = rem === 0 ? cleanB64 : cleanB64 + '='.repeat(4 - rem);
  if (!/^[A-Za-z0-9+/]+={0,2}$/.test(paddedB64)) return null;

  const padChars = paddedB64.endsWith('==') ? 2 : paddedB64.endsWith('=') ? 1 : 0;
  const approxDecodedBytes = Math.floor((paddedB64.length * 3) / 4) - padChars;
  if (approxDecodedBytes <= 0 || approxDecodedBytes > maxBytes) {
    return null;
  }

  const headerBytes = decodeBase64Prefix(paddedB64, 131_072);
  if (!headerBytes || headerBytes.byteLength === 0) return null;

  if (expectedMime === 'image/gif') {
    const gifCheck = sniffGifHeader(headerBytes, maxDimension, maxPixels);
    if (!gifCheck.ok) return null;
    return `data:image/gif;base64,${paddedB64}`;
  }

  const sniff = sniffCanonicalMediaMime(headerBytes, expectedMime, {
    maxDimension,
    maxPixels,
  });
  if (!sniff.ok || sniff.kind !== 'image') return null;
  if (sniff.mime !== 'image/png' && sniff.mime !== 'image/jpeg' && sniff.mime !== 'image/webp') {
    return null;
  }
  if (hasForbiddenMarkupSignature(headerBytes) && headerBytes.byteLength < 12) {
    return null;
  }

  return `data:${sniff.mime};base64,${paddedB64}`;
}

/**
 * Deeply extracts candidate `blobKey` strings from an arbitrary (potentially corrupt) JSON payload
 * so quarantined actor records never have their binary drawings prematurely swept by GC.
 */
export function extractCandidateBlobKeysDeep(raw: unknown, out?: Set<string>): Set<string> {
  const found = out ?? new Set<string>();
  const stack: Array<{ node: unknown; depth: number; keyHint: string }> = [
    { node: raw, depth: 0, keyHint: '' },
  ];
  let visited = 0;

  while (stack.length > 0 && visited < 6_000) {
    const { node, depth, keyHint } = stack.pop()!;
    visited++;
    if (!node || depth > 14) continue;

    if (typeof node === 'string') {
      if (
        (node.startsWith('blob_') || /blobkey|thumbkey|audioblobkey/i.test(keyHint)) &&
        isSafeBlobKeyString(node)
      ) {
        found.add(node.trim());
      }
      continue;
    }

    if (Array.isArray(node)) {
      for (let i = 0; i < Math.min(node.length, 800); i++) {
        stack.push({ node: node[i], depth: depth + 1, keyHint });
      }
      continue;
    }

    if (typeof node === 'object') {
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) {
        if (FORBIDDEN_PROTO_KEYS.has(k)) continue;
        stack.push({ node: v, depth: depth + 1, keyHint: k });
      }
    }
  }

  return found;
}

/** Collects every safe binary blob key referenced by an `InktropeActor`. */
export function collectActorBlobKeys(
  actor: InktropeActor | null | undefined,
  out?: Set<string>
): Set<string> {
  const target = out ?? new Set<string>();
  if (!actor) return target;

  const src = sanitizeBlobKeyOrNull(actor.sourceBlobKey);
  if (src) target.add(src);

  if (actor.gate0) {
    const g0 = sanitizeBlobKeyOrNull(actor.gate0.cleanedFrontBlobKey);
    if (g0) target.add(g0);
    const g0Src = sanitizeBlobKeyOrNull((actor.gate0 as { sourceBlobKey?: unknown }).sourceBlobKey);
    if (g0Src) target.add(g0Src);
  }

  if (actor.gate1) {
    for (const val of Object.values(actor.gate1.views ?? {})) {
      const k = sanitizeBlobKeyOrNull(val);
      if (k) target.add(k);
    }
    for (const val of Object.values(actor.gate1.expressions ?? {})) {
      const k = sanitizeBlobKeyOrNull(val);
      if (k) target.add(k);
    }
  }

  if (actor.gate2) {
    for (const layer of actor.gate2.layers ?? []) {
      const k = sanitizeBlobKeyOrNull(layer?.pngBlobKey);
      if (k) target.add(k);
    }
  }

  if (actor.sceneDraft?.speech?.kind === 'audio') {
    const aud = sanitizeBlobKeyOrNull(actor.sceneDraft.speech.audioBlobKey);
    if (aud) target.add(aud);
  }

  return target;
}

function sanitizeGateStates(raw: unknown): Record<StrataGateId, StrataGateState> {
  const def = createDefaultGateStates();
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return def;
  const r = raw as Record<string, unknown>;
  const pick = (id: StrataGateId): StrataGateState =>
    VALID_GATE_STATES.has(r[id] as StrataGateState)
      ? (r[id] as StrataGateState)
      : 'disconnected';
  return {
    gate0: pick('gate0'),
    gate1: pick('gate1'),
    gate2: pick('gate2'),
    gate3: pick('gate3'),
  };
}

function sanitizeSpeechDraft(raw: unknown): StrataSpeechDraft {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { kind: 'none' };
  }
  const s = raw as Record<string, unknown>;
  if (s.kind === 'text' && typeof s.text === 'string') {
    return {
      kind: 'text',
      text: s.text.slice(0, 500),
      locale: s.locale === 'en' ? 'en' : 'tr',
    };
  }
  if (s.kind === 'audio') {
    const audioBlobKey = sanitizeBlobKeyOrNull(s.audioBlobKey);
    const dur = Number(s.durationSec);
    if (audioBlobKey) {
      return {
        kind: 'audio',
        audioBlobKey,
        durationSec: Number.isFinite(dur) ? Math.max(0, Math.min(300, dur)) : 0,
      };
    }
  }
  return { kind: 'none' };
}

function sanitizeSceneDraft(raw: unknown): StrataSceneDraft {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return createDefaultSceneDraft();
  }
  const d = raw as Record<string, unknown>;
  const activePreset: StrataMotionPresetId = VALID_MOTION_PRESETS.has(
    d.activePreset as StrataMotionPresetId
  )
    ? (d.activePreset as StrataMotionPresetId)
    : 'idle';

  const clips: StrataTimelineClip[] = [];
  if (Array.isArray(d.clips)) {
    for (const rawClip of d.clips.slice(0, 64)) {
      if (!rawClip || typeof rawClip !== 'object' || Array.isArray(rawClip)) continue;
      const c = rawClip as Record<string, unknown>;
      const preset: StrataMotionPresetId = VALID_MOTION_PRESETS.has(
        c.preset as StrataMotionPresetId
      )
        ? (c.preset as StrataMotionPresetId)
        : 'idle';
      const startSec = Number(c.startSec);
      const durationSec = Number(c.durationSec);
      clips.push({
        id:
          typeof c.id === 'string' && c.id.trim()
            ? c.id.trim().slice(0, 80)
            : localFallbackId('clip'),
        preset,
        startSec: Number.isFinite(startSec) ? Math.max(0, Math.min(300, startSec)) : 0,
        durationSec: Number.isFinite(durationSec) ? Math.max(0.2, Math.min(60, durationSec)) : 2,
      });
    }
  }

  let eyeTargetNormalized: { readonly x: number; readonly y: number } | null = null;
  if (
    d.eyeTargetNormalized &&
    typeof d.eyeTargetNormalized === 'object' &&
    !Array.isArray(d.eyeTargetNormalized)
  ) {
    const et = d.eyeTargetNormalized as Record<string, unknown>;
    const x = Number(et.x);
    const y = Number(et.y);
    if (Number.isFinite(x) && Number.isFinite(y)) {
      eyeTargetNormalized = {
        x: Math.max(0, Math.min(1, x)),
        y: Math.max(0, Math.min(1, y)),
      };
    }
  }

  return {
    activePreset,
    speech: sanitizeSpeechDraft(d.speech),
    autoBlink: typeof d.autoBlink === 'boolean' ? d.autoBlink : true,
    eyeFollowEnabled: typeof d.eyeFollowEnabled === 'boolean' ? d.eyeFollowEnabled : true,
    eyeTargetNormalized,
    clips,
  };
}

function clampDim(raw: unknown, fallback: number): number {
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(MIN_ACTOR_DIMENSION, Math.min(MAX_ACTOR_DIMENSION, Math.round(n)));
}

function pickFirstFrameBlobKey(framesRaw: unknown): string | null {
  if (!Array.isArray(framesRaw) || framesRaw.length === 0) return null;
  const firstFrame = framesRaw[0];
  if (!firstFrame || typeof firstFrame !== 'object' || Array.isArray(firstFrame)) return null;
  const f = firstFrame as Record<string, unknown>;

  if (Array.isArray(f.layers)) {
    const rolePreference = ['ink', 'color', 'rough', 'paper'] as const;
    for (const preferredRole of rolePreference) {
      for (const rawLayer of f.layers) {
        if (!rawLayer || typeof rawLayer !== 'object' || Array.isArray(rawLayer)) continue;
        const l = rawLayer as Record<string, unknown>;
        if (l.role === preferredRole) {
          const bk = sanitizeBlobKeyOrNull(l.blobKey);
          if (bk) return bk;
        }
      }
    }
    for (const rawLayer of f.layers) {
      if (!rawLayer || typeof rawLayer !== 'object' || Array.isArray(rawLayer)) continue;
      const bk = sanitizeBlobKeyOrNull((rawLayer as Record<string, unknown>).blobKey);
      if (bk) return bk;
    }
  }

  return sanitizeBlobKeyOrNull(f.thumbKey);
}

/**
 * Deterministic read bridge converting legacy `StudioProject` rows (from live D1 `projects.meta_json`
 * or migrated local IndexedDB vaults) into `InktropeActor` (`schemaVersion: 2`) without crashing
 * or quarantining existing user artwork.
 *
 * Source blob priority order (exact master-plan contract):
 * 1. `masterRig.views.front.blobKey`
 * 2. `meshRigs[0].sourceBlobKey`
 * 3. `rigs[0].sourceBlobKey`
 * 4. `frames[0].layers[*].blobKey` -> `frames[0].thumbKey`
 */
export function adaptLegacyStudioProjectToActor(
  raw: unknown,
  locale: StudioLocale = 'tr'
): InktropeActor | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const p = raw as Record<string, unknown>;

  if (typeof p.id !== 'string' || !p.id.trim() || FORBIDDEN_PROTO_KEYS.has(p.id.trim())) {
    return null;
  }

  // Already a v2 InktropeActor -> sanitize directly
  if (p.schemaVersion === 2) {
    return sanitizeAndNormalizeActor(raw, locale);
  }

  // Must look like a legacy StudioProject (`frames` or `scenes` or `masterRig`/`meshRigs`/`rigs`)
  const looksLegacy =
    Array.isArray(p.frames) ||
    Array.isArray(p.scenes) ||
    Boolean(p.masterRig && typeof p.masterRig === 'object') ||
    Array.isArray(p.meshRigs) ||
    Array.isArray(p.rigs);
  if (!looksLegacy) return null;

  let sourceBlobKey: string | null = null;

  // Priority 1: masterRig.views.front.blobKey
  const masterRig = p.masterRig as
    | { views?: { front?: { blobKey?: unknown } } }
    | null
    | undefined;
  if (masterRig && typeof masterRig === 'object' && masterRig.views?.front) {
    sourceBlobKey = sanitizeBlobKeyOrNull(masterRig.views.front.blobKey);
  }

  // Priority 2: meshRigs[0].sourceBlobKey
  if (!sourceBlobKey && Array.isArray(p.meshRigs) && p.meshRigs.length > 0) {
    const firstMesh = p.meshRigs[0] as Record<string, unknown> | null;
    if (firstMesh && typeof firstMesh === 'object') {
      sourceBlobKey = sanitizeBlobKeyOrNull(firstMesh.sourceBlobKey);
    }
  }

  // Priority 3: rigs[0].sourceBlobKey
  if (!sourceBlobKey && Array.isArray(p.rigs) && p.rigs.length > 0) {
    const firstRig = p.rigs[0] as Record<string, unknown> | null;
    if (firstRig && typeof firstRig === 'object') {
      sourceBlobKey = sanitizeBlobKeyOrNull(firstRig.sourceBlobKey);
    }
  }

  // Priority 4: frames[0].layers[*].blobKey -> frames[0].thumbKey
  if (!sourceBlobKey) {
    sourceBlobKey = pickFirstFrameBlobKey(p.frames);
  }
  if (!sourceBlobKey && Array.isArray(p.scenes) && p.scenes.length > 0) {
    const firstScene = p.scenes[0] as Record<string, unknown> | null;
    if (firstScene && typeof firstScene === 'object') {
      sourceBlobKey = pickFirstFrameBlobKey(firstScene.frames);
    }
  }

  const nowIso = new Date().toISOString();
  const createdAt =
    typeof p.createdAt === 'string' && p.createdAt.trim() ? p.createdAt : nowIso;
  const updatedAt =
    typeof p.updatedAt === 'string' && p.updatedAt.trim() ? p.updatedAt : createdAt;

  const fallbackName = translate(locale, 'storageCorruptRecoveredName');
  const name =
    typeof p.name === 'string' && p.name.trim() ? p.name.trim().slice(0, 120) : fallbackName;

  return {
    id: p.id.trim().slice(0, 96),
    schemaVersion: 2,
    name,
    sourceKind: 'digital-file',
    sourceBlobKey,
    width: clampDim(p.width, 1024),
    height: clampDim(p.height, 1024),
    gateStates: createDefaultGateStates(),
    gate0: null,
    gate1: null,
    gate2: null,
    sceneDraft: createDefaultSceneDraft(),
    legacyPreserved: true,
    createdAt,
    updatedAt,
  };
}

interface InternalActorValidation {
  actor: InktropeActor | null;
  mutated: boolean;
  rejectReason: string;
}

function validateActorInternal(
  raw: unknown,
  locale: StudioLocale = 'tr'
): InternalActorValidation {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { actor: null, mutated: false, rejectReason: 'not_an_object' };
  }

  const r = raw as Record<string, unknown>;
  if (typeof r.id !== 'string' || !r.id.trim() || FORBIDDEN_PROTO_KEYS.has(r.id.trim())) {
    return { actor: null, mutated: false, rejectReason: 'missing_actor_id' };
  }

  // Deterministically bridge legacy StudioProject objects before validating v2 schema
  if (r.schemaVersion !== 2) {
    const adapted = adaptLegacyStudioProjectToActor(raw, locale);
    if (adapted) {
      return { actor: adapted, mutated: true, rejectReason: '' };
    }
    return { actor: null, mutated: false, rejectReason: 'unsupported_schema_version' };
  }

  let mutated = false;
  if (Object.prototype.hasOwnProperty.call(r, '__proto__')) {
    mutated = true;
  }

  const id = r.id.trim().slice(0, 96);
  const fallbackName = translate(locale, 'storageCorruptRecoveredName');
  const name =
    typeof r.name === 'string' && r.name.trim() ? r.name.trim().slice(0, 120) : fallbackName;
  if (typeof r.name !== 'string' || !r.name.trim()) mutated = true;

  const sourceKind: DrawingSourceKind = VALID_SOURCE_KINDS.has(r.sourceKind as DrawingSourceKind)
    ? (r.sourceKind as DrawingSourceKind)
    : 'digital-file';
  if (sourceKind !== r.sourceKind) mutated = true;

  const sourceBlobKey = sanitizeBlobKeyOrNull(r.sourceBlobKey);
  if (r.sourceBlobKey !== null && r.sourceBlobKey !== undefined && !sourceBlobKey) {
    mutated = true;
  }

  const width = clampDim(r.width, 1024);
  const height = clampDim(r.height, 1024);
  if (width !== r.width || height !== r.height) mutated = true;

  const nowIso = new Date().toISOString();
  const createdAt =
    typeof r.createdAt === 'string' && r.createdAt.trim() ? r.createdAt : nowIso;
  const updatedAt =
    typeof r.updatedAt === 'string' && r.updatedAt.trim() ? r.updatedAt : createdAt;

  const gate0 =
    r.gate0 && typeof r.gate0 === 'object' && !Array.isArray(r.gate0)
      ? (r.gate0 as StrataGate0Output)
      : null;
  const gate1 =
    r.gate1 && typeof r.gate1 === 'object' && !Array.isArray(r.gate1)
      ? (r.gate1 as StrataGate1Output)
      : null;
  const gate2 =
    r.gate2 && typeof r.gate2 === 'object' && !Array.isArray(r.gate2)
      ? (r.gate2 as StrataGate2Output)
      : null;

  const actor: InktropeActor = {
    id,
    schemaVersion: 2,
    name,
    sourceKind,
    sourceBlobKey,
    width,
    height,
    gateStates: sanitizeGateStates(r.gateStates),
    gate0,
    gate1,
    gate2,
    sceneDraft: sanitizeSceneDraft(r.sceneDraft),
    ...(r.legacyPreserved === true ? { legacyPreserved: true } : {}),
    createdAt,
    updatedAt,
  };

  return { actor, mutated, rejectReason: '' };
}

export function sanitizeAndNormalizeActor(
  raw: unknown,
  locale: StudioLocale = 'tr'
): InktropeActor | null {
  return validateActorInternal(raw, locale).actor;
}

function safePreviewJson(raw: unknown): { preview: string; byteLength: number } {
  try {
    const serialized = JSON.stringify(raw) ?? '';
    return {
      preview: serialized.slice(0, 4_096),
      byteLength: serialized.length,
    };
  } catch {
    return { preview: '"[unserializable]"', byteLength: 0 };
  }
}

/**
 * Partitions a stored actor/project array into valid normalized `InktropeActor[]`
 * (automatically adapting legacy `StudioProject` records!) and isolated `QuarantinedActorRecord[]`.
 */
export function partitionAndSanitizeActors(
  rawList: unknown,
  locale: StudioLocale = 'tr'
): PartitionSanitizeActorsResult {
  if (rawList === undefined || rawList === null) {
    return { valid: [], quarantined: [], mutatedCount: 0 };
  }

  const nowIso = new Date().toISOString();
  if (!Array.isArray(rawList)) {
    const { preview, byteLength } = safePreviewJson(rawList);
    const fallbackId = localFallbackId('quarantine');
    return {
      valid: [],
      quarantined: [
        {
          id: fallbackId,
          rawId: fallbackId,
          name: translate(locale, 'storageCorruptRecoveredName'),
          reason: 'corrupt_actors_root',
          quarantinedAt: nowIso,
          rawBytesLength: byteLength,
          rawJsonPreview: preview,
          extractedBlobKeys: Array.from(extractCandidateBlobKeysDeep(rawList)),
        },
      ],
      mutatedCount: 1,
    };
  }

  const valid: InktropeActor[] = [];
  const quarantined: QuarantinedActorRecord[] = [];
  const seenIds = new Set<string>();
  let mutatedCount = 0;

  for (let i = 0; i < rawList.length; i++) {
    const item = rawList[i];
    const check = validateActorInternal(item, locale);
    if (check.actor) {
      let actor = check.actor;
      if (seenIds.has(actor.id)) {
        actor = { ...actor, id: `${actor.id}_${i}` };
        mutatedCount++;
      } else if (check.mutated) {
        mutatedCount++;
      }
      seenIds.add(actor.id);
      valid.push(actor);
    } else {
      mutatedCount++;
      const rec =
        item && typeof item === 'object' && !Array.isArray(item)
          ? (item as Record<string, unknown>)
          : null;
      const rawId =
        rec && typeof rec.id === 'string' && rec.id.trim()
          ? rec.id.trim().slice(0, 96)
          : `${localFallbackId('quarantine')}_${i}`;
      const rawName =
        rec && typeof rec.name === 'string' && rec.name.trim()
          ? rec.name.trim().slice(0, 120)
          : translate(locale, 'storageCorruptRecoveredName');
      const { preview, byteLength } = safePreviewJson(item);
      quarantined.push({
        id: rawId,
        rawId,
        name: rawName,
        reason: check.rejectReason || 'corrupt_actor_schema',
        quarantinedAt: nowIso,
        rawBytesLength: byteLength,
        rawJsonPreview: preview,
        extractedBlobKeys: Array.from(extractCandidateBlobKeysDeep(item)),
      });
    }
  }

  return { valid, quarantined, mutatedCount };
}

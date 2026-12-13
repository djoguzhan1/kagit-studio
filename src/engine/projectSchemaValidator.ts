import {
  ASPECT_DIMENSIONS,
  type AspectPreset,
  type AudioTrackData,
  type CameraKeyframe,
  type CelFrame,
  type CelLayer,
  type Character3DModelRef,
  type EasingType,
  type LayerBlendMode,
  type LayerRole,
  type MeshFrameOffsets,
  type MeshPin,
  type MeshWarpRig,
  type ModelMeta3D,
  type ModelQualityTier,
  type PaperStyleId,
  type PartTransform,
  type PuppetKeyframe,
  type PuppetPart,
  type PuppetRig,
  type QuarantinedProjectSummary,
  type ReferenceItem,
  type SceneAtmosphereId,
  type StudioLocale,
  type StudioProject,
  type StudioScene,
  type SynthesisTier,
} from '../types/studio';
import type {
  BackgroundPlane25D,
  DecomposedBackgroundSet25D,
  DecomposedCharacterRig25D,
  DecomposedPart25D,
  FilmActor,
  FilmEmotionId,
  FilmProjectGraph,
  FilmShot,
  FilmWorldConfig,
  StyleDNA,
} from '../types/film';
import {
  VIEW_ANGLE_ORDER,
  defaultViewAnchors,
  type CharacterMasterRig,
  type CharacterViewAngle,
  type CustomEyeKey,
  type CustomFaceSprites,
  type CustomMouthKey,
  type RigViewSlot,
  type ViewAnchors,
} from '../types/masterRig';
import { hasForbiddenMarkupSignature, sniffCanonicalMediaMime } from './canonicalMediaMime';
import { translate } from '../i18n/translations';
import type { UniversalCreatureClass } from './conformingMeshEngine';

export const DEFAULT_STUDIO_PALETTE: readonly string[] = [
  '#1C1917',
  '#E54D2E',
  '#2563EB',
  '#D99B26',
  '#16A34A',
  '#8B5E3C',
  '#EFE6D5',
];

export const MAX_RASTER_DATA_URL_BYTES = 6 * 1024 * 1024; // 6 MB decoded raster cap
export const MAX_RASTER_DATA_URL_DIMENSION = 4_096; // 4096x4096 pixel bomb cap
export const MAX_RASTER_DATA_URL_PIXELS = 4_096 * 4_096; // 16,777,216 pixels
export const MAX_PROJECT_DIMENSION = 4_096;
export const MIN_PROJECT_DIMENSION = 64;

const SAFE_BLOB_KEY_RE = /^[a-zA-Z0-9._:-]{1,128}$/;
const HEX_COLOR_RE = /^#[0-9a-fA-F]{3,8}$/;
const FORBIDDEN_PROTO_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

const VALID_ASPECTS = new Set<AspectPreset>(['16:9', '9:16', '1:1', '4:3']);
const VALID_PAPER_STYLES = new Set<PaperStyleId>(['bristol', 'grid', 'lined', 'kraft', 'acme12']);
const VALID_ATMOSPHERES = new Set<SceneAtmosphereId>(['none', 'sunset', 'night-lamp', 'vintage-1970']);
const VALID_LAYER_ROLES = new Set<LayerRole>(['ink', 'color', 'rough', 'paper']);
const VALID_BLEND_MODES = new Set<LayerBlendMode>(['source-over', 'multiply']);
const VALID_EASINGS = new Set<EasingType>(['linear', 'easeInOut', 'elastic', 'bounce', 'step']);
const VALID_MOUTH_KEYS: readonly CustomMouthKey[] = ['closed', 'A', 'E', 'O', 'U', 'smile'];
const VALID_EYE_KEYS: readonly CustomEyeKey[] = ['neutral', 'happy', 'surprised', 'angry'];
const VALID_CREATURE_CLASSES = new Set<UniversalCreatureClass>([
  'humanoid',
  'quadruped',
  'avian_winged',
  'aquatic_fish',
  'serpentine_tentacle',
  'biped_tailed',
  'amorphous_vehicle',
]);
const VALID_MESH_EMOTIONS = new Set<FilmEmotionId>([
  'neutral',
  'tired',
  'surprised',
  'happy',
  'determined',
  'angry',
]);

export interface SanitizeRasterDataUrlOptions {
  maxBytes?: number;
  maxDimension?: number;
  maxPixels?: number;
}

export interface QuarantinedProjectRecord extends QuarantinedProjectSummary {
  rawId: string;
  rawJsonPreview: string;
  extractedBlobKeys: string[];
}

export interface PartitionSanitizeResult {
  valid: StudioProject[];
  quarantined: QuarantinedProjectRecord[];
  mutatedCount: number;
}

function localFallbackId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

export function isSafeBlobKeyString(val: unknown): val is string {
  if (typeof val !== 'string') return false;
  const trimmed = val.trim();
  if (!trimmed || FORBIDDEN_PROTO_KEYS.has(trimmed)) return false;
  if (trimmed.includes('..') || trimmed.includes('/') || trimmed.includes('\\') || trimmed.includes('\0')) {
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
    const bufCtor = (globalThis as unknown as { Buffer?: { from(s: string, enc: string): Uint8Array } }).Buffer;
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
  if (bytes.byteLength === 6) {
    return { ok: true };
  }
  if (bytes.byteLength < 10) return { ok: false };
  const width = (bytes[6] | (bytes[7] << 8)) >>> 0;
  const height = (bytes[8] | (bytes[9] << 8)) >>> 0;
  if (width <= 0 || height <= 0 || width > maxDimension || height > maxDimension || width * height > maxPixels) {
    return { ok: false, width, height };
  }
  return { ok: true, width, height };
}

/**
 * Validates and normalizes inline `data:image/(png|jpeg|webp|gif);base64,...` strings.
 * Strictly strips external tracking URLs (`https://...`), `image/svg+xml` / `text/html` XSS vectors,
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
  const expectedMime = `image/${declaredSub}` as 'image/png' | 'image/jpeg' | 'image/webp' | 'image/gif';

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
    allowLocalVideo: false,
    maxDimension,
    maxPixels,
  });
  if (!sniff.ok || sniff.kind !== 'image') {
    return null;
  }
  if (sniff.mime !== 'image/png' && sniff.mime !== 'image/jpeg' && sniff.mime !== 'image/webp') {
    return null;
  }
  if (hasForbiddenMarkupSignature(headerBytes) && headerBytes.byteLength < 12) {
    return null;
  }

  return `data:${sniff.mime};base64,${paddedB64}`;
}

/**
 * Exhaustively collects all safe binary `blobKey` references inside a `CharacterMasterRig`
 * (`sourceBlobKey`, `views.*.blobKey`, `faceSprites.mouthBlobKeys[*]`, `faceSprites.eyeBlobKeys[*]`).
 */
export function collectMasterRigBlobKeys(
  rig: CharacterMasterRig | null | undefined,
  out?: Set<string>
): Set<string> {
  const target = out ?? new Set<string>();
  if (!rig || typeof rig !== 'object' || Array.isArray(rig)) return target;

  const rawRig = rig as unknown as Record<string, unknown>;
  const rootSrcKey = sanitizeBlobKeyOrNull(rawRig.sourceBlobKey);
  if (rootSrcKey) target.add(rootSrcKey);

  const views = rig.views;
  if (views && typeof views === 'object' && !Array.isArray(views)) {
    for (const angle of VIEW_ANGLE_ORDER) {
      const slot = views[angle];
      if (slot && typeof slot === 'object') {
        const slotKey = sanitizeBlobKeyOrNull(slot.blobKey);
        if (slotKey) target.add(slotKey);
        const slotSrcKey = sanitizeBlobKeyOrNull((slot as unknown as Record<string, unknown>).sourceBlobKey);
        if (slotSrcKey) target.add(slotSrcKey);
      }
    }
    for (const [k, slot] of Object.entries(views as Record<string, unknown>)) {
      if (FORBIDDEN_PROTO_KEYS.has(k) || !slot || typeof slot !== 'object') continue;
      const slotKey = sanitizeBlobKeyOrNull((slot as Record<string, unknown>).blobKey);
      if (slotKey) target.add(slotKey);
    }
  }

  const fs = rig.faceSprites;
  if (fs && typeof fs === 'object' && !Array.isArray(fs)) {
    if (fs.mouthBlobKeys && typeof fs.mouthBlobKeys === 'object') {
      for (const [mk, val] of Object.entries(fs.mouthBlobKeys)) {
        if (FORBIDDEN_PROTO_KEYS.has(mk)) continue;
        const clean = sanitizeBlobKeyOrNull(val);
        if (clean) target.add(clean);
      }
    }
    if (fs.eyeBlobKeys && typeof fs.eyeBlobKeys === 'object') {
      for (const [ek, val] of Object.entries(fs.eyeBlobKeys)) {
        if (FORBIDDEN_PROTO_KEYS.has(ek)) continue;
        const clean = sanitizeBlobKeyOrNull(val);
        if (clean) target.add(clean);
      }
    }
  }

  return target;
}

function sanitizeViewAnchors(raw: unknown): ViewAnchors {
  const def = defaultViewAnchors();
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return def;
  const r = raw as Record<string, unknown>;
  const clamp01 = (v: unknown, fb: number) => {
    const n = Number(v);
    return Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : fb;
  };
  const headTopV = clamp01(r.headTopV, def.headTopV);
  const soleV = clamp01(r.soleV, def.soleV);
  return {
    headTopV,
    eyeLineV: clamp01(r.eyeLineV, def.eyeLineV),
    shoulderV: clamp01(r.shoulderV, def.shoulderV),
    hipV: clamp01(r.hipV, def.hipV),
    soleV,
    centerU: clamp01(r.centerU, def.centerU),
    heightFrac: clamp01(r.heightFrac, Math.max(0.05, soleV - headTopV)),
  };
}

/**
 * Sanitizes every `dataUrl` and `blobKey` field on a `CharacterMasterRig`
 * (`sourceDataUrl`, `sourceBlobKey`, `views.*.dataUrl`, `faceSprites.mouths[*]`, `faceSprites.eyes[*]`).
 */
export function sanitizeMasterRigDataUrls(
  rig: CharacterMasterRig | null | undefined,
  opts?: SanitizeRasterDataUrlOptions
): CharacterMasterRig | undefined {
  if (!rig || typeof rig !== 'object' || Array.isArray(rig)) return undefined;

  const rawRig = rig as unknown as Record<string, unknown>;
  const id = typeof rig.id === 'string' && rig.id.trim() ? rig.id.trim().slice(0, 96) : localFallbackId('rig');
  const name = typeof rig.name === 'string' && rig.name.trim() ? rig.name.trim().slice(0, 80) : 'Karakter';

  const cleanViews: Partial<Record<CharacterViewAngle, RigViewSlot>> = {};
  if (rig.views && typeof rig.views === 'object' && !Array.isArray(rig.views)) {
    for (const angle of VIEW_ANGLE_ORDER) {
      const slot = rig.views[angle];
      if (!slot || typeof slot !== 'object' || Array.isArray(slot)) continue;
      const cleanDataUrl = sanitizeRasterDataUrl(slot.dataUrl, opts) ?? '';
      const cleanBlobKey = sanitizeBlobKeyOrNull(slot.blobKey);
      const rawW = Number(slot.width);
      const rawH = Number(slot.height);
      const width = Number.isFinite(rawW) && rawW >= 1 && rawW <= MAX_RASTER_DATA_URL_DIMENSION ? Math.round(rawW) : 512;
      const height = Number.isFinite(rawH) && rawH >= 1 && rawH <= MAX_RASTER_DATA_URL_DIMENSION ? Math.round(rawH) : 512;
      const source =
        slot.source === 'original_drawing' ||
        slot.source === 'traced_drawing' ||
        slot.source === 'multi_pose_sheet' ||
        slot.source === 'ai_style_locked'
          ? slot.source
          : 'original_drawing';

      cleanViews[angle] = {
        angle,
        dataUrl: cleanDataUrl,
        ...(cleanBlobKey ? { blobKey: cleanBlobKey } : slot.blobKey === null ? { blobKey: null } : {}),
        source,
        anchors: sanitizeViewAnchors(slot.anchors),
        width,
        height,
        createdAt: Number.isFinite(Number(slot.createdAt)) ? Number(slot.createdAt) : Date.now(),
      };
    }
  }

  let cleanFaceSprites: CustomFaceSprites | undefined;
  if (rig.faceSprites && typeof rig.faceSprites === 'object' && !Array.isArray(rig.faceSprites)) {
    const fs = rig.faceSprites;
    const mouths: Partial<Record<CustomMouthKey, string>> = {};
    if (fs.mouths && typeof fs.mouths === 'object' && !Array.isArray(fs.mouths)) {
      for (const mk of VALID_MOUTH_KEYS) {
        const clean = sanitizeRasterDataUrl(fs.mouths[mk], opts);
        if (clean) mouths[mk] = clean;
      }
    }

    const eyes: Partial<Record<CustomEyeKey, string>> = {};
    if (fs.eyes && typeof fs.eyes === 'object' && !Array.isArray(fs.eyes)) {
      for (const ek of VALID_EYE_KEYS) {
        const clean = sanitizeRasterDataUrl(fs.eyes[ek], opts);
        if (clean) eyes[ek] = clean;
      }
    }

    const mouthBlobKeys: Partial<Record<CustomMouthKey, string>> = {};
    if (fs.mouthBlobKeys && typeof fs.mouthBlobKeys === 'object' && !Array.isArray(fs.mouthBlobKeys)) {
      for (const mk of VALID_MOUTH_KEYS) {
        const cleanKey = sanitizeBlobKeyOrNull(fs.mouthBlobKeys[mk]);
        if (cleanKey) mouthBlobKeys[mk] = cleanKey;
      }
    }

    const eyeBlobKeys: Partial<Record<CustomEyeKey, string>> = {};
    if (fs.eyeBlobKeys && typeof fs.eyeBlobKeys === 'object' && !Array.isArray(fs.eyeBlobKeys)) {
      for (const ek of VALID_EYE_KEYS) {
        const cleanKey = sanitizeBlobKeyOrNull(fs.eyeBlobKeys[ek]);
        if (cleanKey) eyeBlobKeys[ek] = cleanKey;
      }
    }

    cleanFaceSprites = {
      autoInkStyle: Boolean(fs.autoInkStyle ?? true),
      ...(Object.keys(mouths).length > 0 ? { mouths } : {}),
      ...(Object.keys(eyes).length > 0 ? { eyes } : {}),
      ...(Object.keys(mouthBlobKeys).length > 0 ? { mouthBlobKeys } : {}),
      ...(Object.keys(eyeBlobKeys).length > 0 ? { eyeBlobKeys } : {}),
    };
  }

  let cleanJointOverrides: Record<string, { x: number; y: number }> | undefined;
  if (rig.jointOverrides && typeof rig.jointOverrides === 'object' && !Array.isArray(rig.jointOverrides)) {
    cleanJointOverrides = {};
    for (const [jk, jv] of Object.entries(rig.jointOverrides)) {
      if (FORBIDDEN_PROTO_KEYS.has(jk) || !jv || typeof jv !== 'object') continue;
      const x = Number((jv as { x?: unknown }).x);
      const y = Number((jv as { y?: unknown }).y);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        cleanJointOverrides[jk.slice(0, 48)] = {
          x: Math.max(-0.5, Math.min(1.5, x)),
          y: Math.max(-0.5, Math.min(1.5, y)),
        };
      }
    }
  }

  const out: CharacterMasterRig & { sourceBlobKey?: string | null; sourceDataUrl?: string } = {
    id,
    name,
    creatureClass: rig.creatureClass || 'humanoid',
    views: cleanViews,
    ...(Array.isArray(rig.customSlitLines) ? { customSlitLines: rig.customSlitLines.slice(0, 64) } : {}),
    ...(cleanJointOverrides ? { jointOverrides: cleanJointOverrides } : {}),
    ...(Array.isArray(rig.weightStrokes) ? { weightStrokes: rig.weightStrokes.slice(0, 512) } : {}),
    ...(cleanFaceSprites ? { faceSprites: cleanFaceSprites } : {}),
    updatedAt: Number.isFinite(Number(rig.updatedAt)) ? Number(rig.updatedAt) : Date.now(),
  };

  if ('sourceBlobKey' in rawRig) {
    const cleanSrcBlob = sanitizeBlobKeyOrNull(rawRig.sourceBlobKey);
    if (cleanSrcBlob) {
      out.sourceBlobKey = cleanSrcBlob;
    } else if (rawRig.sourceBlobKey === null) {
      out.sourceBlobKey = null;
    }
  }
  if ('sourceDataUrl' in rawRig) {
    const cleanSrcUrl = sanitizeRasterDataUrl(rawRig.sourceDataUrl, opts);
    if (cleanSrcUrl) {
      out.sourceDataUrl = cleanSrcUrl;
    }
  }

  return out;
}

/**
 * Deeply extracts candidate `blobKey` strings from an arbitrary (potentially corrupt) JSON payload
 * so quarantined project records never have their underlying binary drawings prematurely swept by GC.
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

function sanitizeLayer(raw: unknown): CelLayer | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const l = raw as Record<string, unknown>;
  const id = typeof l.id === 'string' && l.id.trim() ? l.id.trim().slice(0, 80) : localFallbackId('lyr');
  const role: LayerRole = VALID_LAYER_ROLES.has(l.role as LayerRole) ? (l.role as LayerRole) : 'ink';
  const defaultName = role === 'color' ? 'Boya' : role === 'rough' ? 'Eskiz (Mavi)' : 'Mürekkep';
  const name = typeof l.name === 'string' && l.name.trim() ? l.name.trim().slice(0, 80) : defaultName;
  const blendMode: LayerBlendMode = VALID_BLEND_MODES.has(l.blendMode as LayerBlendMode)
    ? (l.blendMode as LayerBlendMode)
    : 'source-over';
  const rawOpacity = Number(l.opacity);
  const opacity = Number.isFinite(rawOpacity) ? Math.max(0, Math.min(1, rawOpacity)) : 1;

  return {
    id,
    name,
    role,
    visible: typeof l.visible === 'boolean' ? l.visible : true,
    locked: typeof l.locked === 'boolean' ? l.locked : false,
    opacity,
    blendMode,
    blobKey: sanitizeBlobKeyOrNull(l.blobKey),
  };
}

function sanitizeFrame(raw: unknown): CelFrame | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const f = raw as Record<string, unknown>;
  if (!Array.isArray(f.layers)) {
    return null;
  }

  const rawLayers = f.layers;
  const cleanLayers: CelLayer[] = [];
  for (let i = 0; i < Math.min(rawLayers.length, 24); i++) {
    const cl = sanitizeLayer(rawLayers[i]);
    if (cl) cleanLayers.push(cl);
  }
  if (rawLayers.length > 0 && cleanLayers.length === 0) {
    return null;
  }

  const id = typeof f.id === 'string' && f.id.trim() ? f.id.trim().slice(0, 80) : localFallbackId('frm');
  const rawHold = Number(f.hold);
  const hold = Number.isFinite(rawHold) ? Math.max(1, Math.min(60, Math.round(rawHold))) : 1;
  const thumbKey = sanitizeBlobKeyOrNull(f.thumbKey);
  const paperOriginalBlobKey = sanitizeBlobKeyOrNull(f.paperOriginalBlobKey);
  const rawShake = Number(f.cameraShake);
  const cameraShake = Number.isFinite(rawShake) ? Math.max(0, Math.min(3, rawShake)) : undefined;

  return {
    id,
    hold,
    layers: cleanLayers,
    thumbKey,
    ...(paperOriginalBlobKey !== null ? { paperOriginalBlobKey } : f.paperOriginalBlobKey === null ? { paperOriginalBlobKey: null } : {}),
    ...(typeof f.note === 'string' ? { note: f.note.slice(0, 160) } : {}),
    ...(cameraShake !== undefined ? { cameraShake } : {}),
  };
}

function sanitizeCameraKeyframes(raw: unknown): CameraKeyframe[] {
  if (!Array.isArray(raw)) return [];
  const out: CameraKeyframe[] = [];
  for (const item of raw.slice(0, 240)) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    const k = item as Record<string, unknown>;
    const frame = Number(k.frame);
    const zoom = Number(k.zoom);
    const panX = Number(k.panX);
    const panY = Number(k.panY);
    const tiltDeg = Number(k.tiltDeg);
    if (!Number.isFinite(frame)) continue;
    out.push({
      frame: Math.max(0, Math.round(frame)),
      zoom: Number.isFinite(zoom) ? Math.max(0.5, Math.min(3.5, zoom)) : 1,
      panX: Number.isFinite(panX) ? Math.max(-1, Math.min(1, panX)) : 0,
      panY: Number.isFinite(panY) ? Math.max(-1, Math.min(1, panY)) : 0,
      tiltDeg: Number.isFinite(tiltDeg) ? Math.max(-45, Math.min(45, tiltDeg)) : 0,
    });
  }
  return out;
}

function sanitizeScene(raw: unknown): StudioScene | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const s = raw as Record<string, unknown>;
  if (!Array.isArray(s.frames)) return null;

  const cleanFrames: CelFrame[] = [];
  for (let i = 0; i < Math.min(s.frames.length, 600); i++) {
    const cf = sanitizeFrame(s.frames[i]);
    if (cf) cleanFrames.push(cf);
  }
  if (s.frames.length > 0 && cleanFrames.length === 0) {
    return null;
  }

  const id = typeof s.id === 'string' && s.id.trim() ? s.id.trim().slice(0, 80) : localFallbackId('scn');
  const name = typeof s.name === 'string' && s.name.trim() ? s.name.trim().slice(0, 80) : 'Sahne 1';
  const rawParallax = Number(s.backgroundParallax);
  const backgroundParallax = Number.isFinite(rawParallax) ? Math.max(0, Math.min(1, rawParallax)) : 0.35;
  const atmosphere: SceneAtmosphereId = VALID_ATMOSPHERES.has(s.atmosphere as SceneAtmosphereId)
    ? (s.atmosphere as SceneAtmosphereId)
    : 'none';

  return {
    id,
    name,
    frames: cleanFrames,
    backgroundBlobKey: sanitizeBlobKeyOrNull(s.backgroundBlobKey),
    backgroundParallax,
    cameraKeyframes: sanitizeCameraKeyframes(s.cameraKeyframes),
    atmosphere,
  };
}

function sanitizePuppetRig(raw: unknown): PuppetRig | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  if (!Array.isArray(r.parts)) return null;

  const parts: PuppetPart[] = [];
  for (const rp of r.parts.slice(0, 64)) {
    if (!rp || typeof rp !== 'object' || Array.isArray(rp)) continue;
    const p = rp as Record<string, unknown>;
    const blobKey = sanitizeBlobKeyOrNull(p.blobKey) ?? '';
    parts.push({
      id: typeof p.id === 'string' && p.id.trim() ? p.id.trim().slice(0, 80) : localFallbackId('prt'),
      name: typeof p.name === 'string' && p.name.trim() ? p.name.trim().slice(0, 80) : 'Parça',
      parentId: typeof p.parentId === 'string' && p.parentId.trim() ? p.parentId.trim().slice(0, 80) : null,
      blobKey,
      x: Number(p.x) || 0,
      y: Number(p.y) || 0,
      w: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Number(p.w) || 64)),
      h: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Number(p.h) || 64)),
      pivotX: Number(p.pivotX) || 0,
      pivotY: Number(p.pivotY) || 0,
      zIndex: Number(p.zIndex) || 0,
      mouthSlot:
        p.mouthSlot === 'closed' || p.mouthSlot === 'half' || p.mouthSlot === 'wide' || p.mouthSlot === 'round'
          ? p.mouthSlot
          : null,
    });
  }

  const keyframes: PuppetKeyframe[] = [];
  if (Array.isArray(r.keyframes)) {
    for (const rk of r.keyframes.slice(0, 300)) {
      if (!rk || typeof rk !== 'object' || Array.isArray(rk)) continue;
      const k = rk as Record<string, unknown>;
      const transforms: Record<string, PartTransform> = {};
      if (k.transforms && typeof k.transforms === 'object' && !Array.isArray(k.transforms)) {
        for (const [tk, tv] of Object.entries(k.transforms as Record<string, unknown>)) {
          if (FORBIDDEN_PROTO_KEYS.has(tk) || !tv || typeof tv !== 'object') continue;
          const tr = tv as Record<string, unknown>;
          transforms[tk.slice(0, 80)] = {
            dx: Number(tr.dx) || 0,
            dy: Number(tr.dy) || 0,
            rotation: Number(tr.rotation) || 0,
            scaleX: Number.isFinite(Number(tr.scaleX)) ? Number(tr.scaleX) : 1,
            scaleY: Number.isFinite(Number(tr.scaleY)) ? Number(tr.scaleY) : 1,
          };
        }
      }
      keyframes.push({
        id: typeof k.id === 'string' && k.id.trim() ? k.id.trim().slice(0, 80) : localFallbackId('kf'),
        frame: Math.max(0, Math.round(Number(k.frame) || 0)),
        easing: VALID_EASINGS.has(k.easing as EasingType) ? (k.easing as EasingType) : 'easeInOut',
        transforms,
      });
    }
  }

  return {
    id: typeof r.id === 'string' && r.id.trim() ? r.id.trim().slice(0, 80) : localFallbackId('rig'),
    name: typeof r.name === 'string' && r.name.trim() ? r.name.trim().slice(0, 80) : 'Kukla',
    sourceBlobKey: sanitizeBlobKeyOrNull(r.sourceBlobKey) ?? '',
    sourceW: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Math.round(Number(r.sourceW) || 512))),
    sourceH: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Math.round(Number(r.sourceH) || 512))),
    parts,
    keyframes,
    totalFrames: Math.max(1, Math.min(600, Math.round(Number(r.totalFrames) || 24))),
  };
}

function sanitizeMeshRig(raw: unknown): MeshWarpRig | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const mr = raw as Record<string, unknown>;
  const pins: MeshPin[] = [];
  if (Array.isArray(mr.pins)) {
    for (const rp of mr.pins.slice(0, 64)) {
      if (!rp || typeof rp !== 'object' || Array.isArray(rp)) continue;
      const p = rp as Record<string, unknown>;
      pins.push({
        id: typeof p.id === 'string' && p.id.trim() ? p.id.trim().slice(0, 80) : localFallbackId('pin'),
        label: typeof p.label === 'string' ? p.label.slice(0, 60) : 'Pim',
        role:
          p.role === 'root' ||
          p.role === 'head' ||
          p.role === 'hand-l' ||
          p.role === 'hand-r' ||
          p.role === 'foot-l' ||
          p.role === 'foot-r' ||
          p.role === 'tail' ||
          p.role === 'custom'
            ? p.role
            : 'custom',
        x: Math.max(-0.5, Math.min(1.5, Number(p.x) || 0.5)),
        y: Math.max(-0.5, Math.min(1.5, Number(p.y) || 0.5)),
      });
    }
  }

  const frames: MeshFrameOffsets[] = [];
  if (Array.isArray(mr.frames)) {
    for (const rf of mr.frames.slice(0, 600)) {
      if (!rf || typeof rf !== 'object' || Array.isArray(rf)) continue;
      const offsets: MeshFrameOffsets = {};
      for (const [pk, pv] of Object.entries(rf as Record<string, unknown>)) {
        if (FORBIDDEN_PROTO_KEYS.has(pk) || !pv || typeof pv !== 'object') continue;
        const o = pv as Record<string, unknown>;
        const rawDx = Number(o.dx);
        const rawDy = Number(o.dy);
        offsets[pk.slice(0, 80)] = {
          dx: Number.isFinite(rawDx) ? Math.max(-2, Math.min(2, rawDx)) : 0,
          dy: Number.isFinite(rawDy) ? Math.max(-2, Math.min(2, rawDy)) : 0,
        };
      }
      frames.push(offsets);
    }
  }

  return {
    id: typeof mr.id === 'string' && mr.id.trim() ? mr.id.trim().slice(0, 80) : localFallbackId('mrg'),
    name: typeof mr.name === 'string' && mr.name.trim() ? mr.name.trim().slice(0, 80) : 'Kukla',
    sourceBlobKey: sanitizeBlobKeyOrNull(mr.sourceBlobKey) ?? '',
    sourceW: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Math.round(Number(mr.sourceW) || 512))),
    sourceH: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Math.round(Number(mr.sourceH) || 512))),
    pins,
    frames,
    totalFrames: Math.max(1, Math.min(600, Math.round(Number(mr.totalFrames) || 24))),
    lineBoil: Math.max(0, Math.min(1, Number(mr.lineBoil) || 0)),
    ...(mr.mouthPos && typeof mr.mouthPos === 'object' && !Array.isArray(mr.mouthPos)
      ? {
          mouthPos: {
            x: Math.max(0, Math.min(1, Number((mr.mouthPos as Record<string, unknown>).x) || 0.5)),
            y: Math.max(0, Math.min(1, Number((mr.mouthPos as Record<string, unknown>).y) || 0.3)),
            scale: Math.max(0.2, Math.min(3, Number((mr.mouthPos as Record<string, unknown>).scale) || 1)),
          },
        }
      : mr.mouthPos === null
        ? { mouthPos: null }
        : {}),
    ...(typeof mr.autoBlink === 'boolean' ? { autoBlink: mr.autoBlink } : {}),
    ...(typeof mr.emotion === 'string'
      ? {
          emotion: VALID_MESH_EMOTIONS.has(mr.emotion as FilmEmotionId)
            ? (mr.emotion as FilmEmotionId)
            : 'neutral',
        }
      : {}),
    ...(typeof mr.creatureClass === 'string' && VALID_CREATURE_CLASSES.has(mr.creatureClass as UniversalCreatureClass)
      ? { creatureClass: mr.creatureClass as UniversalCreatureClass }
      : {}),
    ...(mr.autoRigSummary && typeof mr.autoRigSummary === 'object' && !Array.isArray(mr.autoRigSummary)
      ? {
          autoRigSummary: {
            score: Math.max(
              0,
              Math.min(100, Math.round(Number((mr.autoRigSummary as Record<string, unknown>).score) || 0))
            ),
            secondaryChainCount: Math.max(
              0,
              Math.min(
                64,
                Math.round(Number((mr.autoRigSummary as Record<string, unknown>).secondaryChainCount) || 0)
              )
            ),
            rigidPropCount: Math.max(
              0,
              Math.min(16, Math.round(Number((mr.autoRigSummary as Record<string, unknown>).rigidPropCount) || 0))
            ),
          },
        }
      : {}),
  };
}

function sanitizeSafeModelUrl(raw: unknown, allowDataGlb = true): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 12 * 1024 * 1024) return null;
  const lower = trimmed.toLowerCase();
  if (
    lower.startsWith('javascript:') ||
    lower.startsWith('vbscript:') ||
    lower.startsWith('file:')
  ) {
    return null;
  }
  if (lower.startsWith('data:')) {
    if (!allowDataGlb) return null;
    if (
      /^data:(?:model\/gltf-binary|model\/gltf\+json|application\/octet-stream|application\/json);base64,[a-z0-9+/=\s]+$/i.test(
        trimmed
      )
    ) {
      return trimmed.replace(/\s+/g, '');
    }
    return null;
  }
  if (trimmed.startsWith('/') && !trimmed.startsWith('//')) {
    return trimmed.slice(0, 1024);
  }
  if (lower.startsWith('https://') || lower.startsWith('http://') || lower.startsWith('blob:')) {
    return trimmed.slice(0, 1024);
  }
  return null;
}

function sanitizeModelMeta3d(raw: unknown): ModelMeta3D | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const m = raw as Record<string, unknown>;
  const ms =
    m.meshStats && typeof m.meshStats === 'object' && !Array.isArray(m.meshStats)
      ? (m.meshStats as Record<string, unknown>)
      : null;
  const sk =
    m.skeleton && typeof m.skeleton === 'object' && !Array.isArray(m.skeleton)
      ? (m.skeleton as Record<string, unknown>)
      : null;
  const skin =
    m.skinning && typeof m.skinning === 'object' && !Array.isArray(m.skinning)
      ? (m.skinning as Record<string, unknown>)
      : null;
  const bs =
    m.blendshapes && typeof m.blendshapes === 'object' && !Array.isArray(m.blendshapes)
      ? (m.blendshapes as Record<string, unknown>)
      : null;
  const sr =
    m.shaderRequirements &&
    typeof m.shaderRequirements === 'object' &&
    !Array.isArray(m.shaderRequirements)
      ? (m.shaderRequirements as Record<string, unknown>)
      : null;

  if (!ms || !sk || !skin || !bs || !sr) return undefined;

  const qualityTier: ModelQualityTier =
    m.qualityTier === 'hero_90_99' ||
    m.qualityTier === 'camouflaged_75_85' ||
    m.qualityTier === 'proxy_fallback'
      ? m.qualityTier
      : 'camouflaged_75_85';

  const bones = Array.isArray(sk.bones)
    ? sk.bones
        .slice(0, 256)
        .filter((b): b is Record<string, unknown> => Boolean(b && typeof b === 'object' && !Array.isArray(b)))
        .map((b, idx) => ({
          id: typeof b.id === 'string' && b.id.trim() ? b.id.trim().slice(0, 64) : `bone_${idx}`,
          name: typeof b.name === 'string' && b.name.trim() ? b.name.trim().slice(0, 64) : `bone_${idx}`,
          parentId: typeof b.parentId === 'string' && b.parentId.trim() ? b.parentId.trim().slice(0, 64) : null,
          head: (Array.isArray(b.head) && b.head.length === 3
            ? [Number(b.head[0]) || 0, Number(b.head[1]) || 0, Number(b.head[2]) || 0]
            : [0, 0, 0]) as [number, number, number],
          tail: (Array.isArray(b.tail) && b.tail.length === 3
            ? [Number(b.tail[0]) || 0, Number(b.tail[1]) || 0, Number(b.tail[2]) || 0]
            : [0, 0.1, 0]) as [number, number, number],
        }))
    : [];

  const bsNames = Array.isArray(bs.names)
    ? bs.names.filter((n): n is string => typeof n === 'string').slice(0, 128).map((n) => n.slice(0, 64))
    : [];

  const outlineClamp =
    Array.isArray(sr.outlineClampPx) && sr.outlineClampPx.length === 2
      ? ([
          Math.max(0.4, Math.min(4, Number(sr.outlineClampPx[0]) || 0.8)),
          Math.max(0.4, Math.min(6, Number(sr.outlineClampPx[1]) || 2.4)),
        ] as [number, number])
      : ([0.8, 2.4] as [number, number]);

  return {
    formatVersion: '1.0.0',
    jobId: typeof m.jobId === 'string' && m.jobId.trim() ? m.jobId.trim().slice(0, 96) : localFallbackId('job'),
    createdAt: typeof m.createdAt === 'string' ? m.createdAt.slice(0, 64) : new Date().toISOString(),
    qualityTier,
    ...(typeof m.zeroTemplate === 'boolean' ? { zeroTemplate: m.zeroTemplate } : {}),
    ...(typeof m.modelId === 'string' ? { modelId: m.modelId.slice(0, 96) } : {}),
    ...(typeof m.version === 'string' ? { version: m.version.slice(0, 32) } : {}),
    ...(typeof m.exportTimestamp === 'string' ? { exportTimestamp: m.exportTimestamp.slice(0, 64) } : {}),
    meshStats: {
      totalQuads: Math.max(0, Math.round(Number(ms.totalQuads) || 0)),
      totalTris: Math.max(0, Math.round(Number(ms.totalTris) || 0)),
      totalVertices: Math.max(0, Math.round(Number(ms.totalVertices) || 0)),
      deformZoneQuadPercent: Number.isFinite(Number(ms.deformZoneQuadPercent))
        ? Math.max(0, Math.min(100, Number(ms.deformZoneQuadPercent)))
        : 100,
      cleftSeparationMm: Number.isFinite(Number(ms.cleftSeparationMm))
        ? Math.max(0, Math.min(50, Number(ms.cleftSeparationMm)))
        : 3.2,
      isWatertight: Boolean(ms.isWatertight),
      hasBuccalPocket: Boolean(ms.hasBuccalPocket),
      ...(Number.isFinite(Number(ms.buccalPocketDepthMm))
        ? { buccalPocketDepthMm: Math.max(0, Math.min(100, Number(ms.buccalPocketDepthMm))) }
        : {}),
    },
    skeleton: {
      boneCount: Math.max(0, Math.min(512, Math.round(Number(sk.boneCount) || 0))),
      has10Fingers: Boolean(sk.has10Fingers),
      fingerBoneCount: Math.max(0, Math.min(256, Math.round(Number(sk.fingerBoneCount) || 0))),
      hasTmjJaw: Boolean(sk.hasTmjJaw),
      rootBoneName:
        typeof sk.rootBoneName === 'string' && sk.rootBoneName.trim()
          ? sk.rootBoneName.trim().slice(0, 64)
          : 'Root',
      bones,
    },
    skinning: {
      method: 'DualQuaternionSkinning',
      maxInfluencesPerVertex: Math.max(1, Math.min(8, Math.round(Number(skin.maxInfluencesPerVertex) || 4))),
      weightsNormalized: Boolean(skin.weightsNormalized),
      hasPsdMorphs: Boolean(skin.hasPsdMorphs),
    },
    blendshapes: {
      totalCount: Math.max(0, Math.min(256, Math.round(Number(bs.totalCount) || bsNames.length))),
      names: bsNames,
      hasFacs64: Boolean(bs.hasFacs64),
    },
    shaderRequirements: {
      celRampSteps: Math.max(1, Math.min(8, Math.round(Number(sr.celRampSteps) || 3))),
      invertedHullWidthPx: Number.isFinite(Number(sr.invertedHullWidthPx))
        ? Math.max(0.4, Math.min(6, Number(sr.invertedHullWidthPx)))
        : 1.8,
      outlineClampPx: outlineClamp,
      outlineColorHex:
        typeof sr.outlineColorHex === 'string' && HEX_COLOR_RE.test(sr.outlineColorHex)
          ? sr.outlineColorHex
          : '#111116',
      requiresSmoothNormalsTexCoord1: Boolean(sr.requiresSmoothNormalsTexCoord1 ?? true),
    },
  };
}

function sanitizeCharacter3dModel(raw: unknown): Character3DModelRef | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const m = raw as Record<string, unknown>;
  const glbUrl = sanitizeSafeModelUrl(m.glbUrl, true);
  if (!glbUrl) return null;

  const metaUrl = m.metaUrl !== undefined ? sanitizeSafeModelUrl(m.metaUrl, true) ?? undefined : undefined;
  const meta = m.meta !== undefined ? sanitizeModelMeta3d(m.meta) : undefined;
  const activeTier: SynthesisTier = m.activeTier === 'hero_3d' ? 'hero_3d' : 'fast_draft';
  const nowIso = new Date().toISOString();

  return {
    id: typeof m.id === 'string' && m.id.trim() ? m.id.trim().slice(0, 96) : localFallbackId('c3d'),
    name: typeof m.name === 'string' && m.name.trim() ? m.name.trim().slice(0, 80) : '3D Karakter',
    glbUrl,
    ...(metaUrl ? { metaUrl } : {}),
    ...(meta ? { meta } : {}),
    activeTier,
    createdAt: typeof m.createdAt === 'string' ? m.createdAt.slice(0, 64) : nowIso,
    updatedAt: typeof m.updatedAt === 'string' ? m.updatedAt.slice(0, 64) : nowIso,
  };
}

function sanitizeAudioTrack(raw: unknown): AudioTrackData | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const a = raw as Record<string, unknown>;
  const blobKey = sanitizeBlobKeyOrNull(a.blobKey);
  if (!blobKey) return null;

  return {
    id: typeof a.id === 'string' && a.id.trim() ? a.id.trim().slice(0, 80) : localFallbackId('aud'),
    name: typeof a.name === 'string' && a.name.trim() ? a.name.trim().slice(0, 120) : 'Ses',
    blobKey,
    mimeType: typeof a.mimeType === 'string' && a.mimeType.trim() ? a.mimeType.trim().slice(0, 64) : 'audio/webm',
    durationSec: Math.max(0, Math.min(3600, Number(a.durationSec) || 0)),
    peaks: Array.isArray(a.peaks) ? a.peaks.slice(0, 4096).map((v) => Math.max(0, Math.min(1, Number(v) || 0))) : [],
    rmsPerFrame: Array.isArray(a.rmsPerFrame)
      ? a.rmsPerFrame.slice(0, 4096).map((v) => Math.max(0, Math.min(1, Number(v) || 0)))
      : [],
    ...(Array.isArray(a.visemesPerFrame)
      ? { visemesPerFrame: a.visemesPerFrame.slice(0, 4096) as AudioTrackData['visemesPerFrame'] }
      : {}),
    ...(a.voiceEffect === 'natural' || a.voiceEffect === 'chipmunk' || a.voiceEffect === 'giant' || a.voiceEffect === 'robot'
      ? { voiceEffect: a.voiceEffect }
      : {}),
    volume: Number.isFinite(Number(a.volume)) ? Math.max(0, Math.min(2, Number(a.volume))) : 1,
    muted: Boolean(a.muted),
  };
}

function sanitizeReferenceItem(raw: unknown): ReferenceItem | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  const blobKey = sanitizeBlobKeyOrNull(r.blobKey);
  if (!blobKey) return null;
  const swatches = Array.isArray(r.swatches)
    ? r.swatches.filter((c): c is string => typeof c === 'string' && HEX_COLOR_RE.test(c)).slice(0, 16)
    : [];
  return {
    id: typeof r.id === 'string' && r.id.trim() ? r.id.trim().slice(0, 80) : localFallbackId('ref'),
    name: typeof r.name === 'string' && r.name.trim() ? r.name.trim().slice(0, 80) : 'Referans',
    blobKey,
    swatches,
  };
}

function sanitizeFilmActor(raw: unknown): FilmActor | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const a = raw as Record<string, unknown>;
  const rawDna = a.styleDna && typeof a.styleDna === 'object' && !Array.isArray(a.styleDna)
    ? (a.styleDna as Record<string, unknown>)
    : {};
  const styleDna: StyleDNA = {
    palette: Array.isArray(rawDna.palette)
      ? rawDna.palette.filter((c): c is string => typeof c === 'string' && HEX_COLOR_RE.test(c)).slice(0, 12)
      : ['#1C1917', '#E54D2E', '#FAF3E4'],
    inkColor: typeof rawDna.inkColor === 'string' && HEX_COLOR_RE.test(rawDna.inkColor) ? rawDna.inkColor : '#1C1917',
    accentColor:
      typeof rawDna.accentColor === 'string' && HEX_COLOR_RE.test(rawDna.accentColor) ? rawDna.accentColor : '#E54D2E',
    warmTemp: Number.isFinite(Number(rawDna.warmTemp)) ? Math.max(-1, Math.min(1, Number(rawDna.warmTemp))) : 0,
    contrast: Number.isFinite(Number(rawDna.contrast)) ? Math.max(0, Math.min(1, Number(rawDna.contrast))) : 0.7,
    lineWeightPx: Number.isFinite(Number(rawDna.lineWeightPx))
      ? Math.max(0.5, Math.min(24, Number(rawDna.lineWeightPx)))
      : 3,
    styleTag:
      rawDna.styleTag === 'sketch' ||
      rawDna.styleTag === 'ink-watercolor' ||
      rawDna.styleTag === 'anime-cel' ||
      rawDna.styleTag === 'storybook'
        ? rawDna.styleTag
        : 'ink-watercolor',
  };

  let decomposed: DecomposedCharacterRig25D | null = null;
  if (a.decomposed && typeof a.decomposed === 'object' && !Array.isArray(a.decomposed)) {
    const d = a.decomposed as Record<string, unknown>;
    if (Array.isArray(d.parts)) {
      const parts: DecomposedPart25D[] = [];
      for (const rp of d.parts.slice(0, 32)) {
        if (!rp || typeof rp !== 'object' || Array.isArray(rp)) continue;
        const pt = rp as Record<string, unknown>;
        parts.push({
          ...(pt as unknown as DecomposedPart25D),
          blobKey: sanitizeBlobKeyOrNull(pt.blobKey) ?? '',
        });
      }
      decomposed = {
        parts,
        depthBlobKey: sanitizeBlobKeyOrNull(d.depthBlobKey),
        normalBlobKey: sanitizeBlobKeyOrNull(d.normalBlobKey),
        sourceEngine: d.sourceEngine === 'cloud-gpu' ? 'cloud-gpu' : 'local-cv',
        createdAt: typeof d.createdAt === 'string' ? d.createdAt : new Date().toISOString(),
      };
    }
  }

  const sanitizedMasterRig = a.masterRig ? sanitizeMasterRigDataUrls(a.masterRig as CharacterMasterRig) : undefined;

  return {
    ...(a as unknown as FilmActor),
    id: typeof a.id === 'string' && a.id.trim() ? a.id.trim().slice(0, 80) : localFallbackId('act'),
    name: typeof a.name === 'string' && a.name.trim() ? a.name.trim().slice(0, 80) : 'Oyuncu',
    sourceBlobKey: sanitizeBlobKeyOrNull(a.sourceBlobKey),
    sourceW: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Math.round(Number(a.sourceW) || 512))),
    sourceH: Math.max(1, Math.min(MAX_PROJECT_DIMENSION, Math.round(Number(a.sourceH) || 512))),
    styleDna,
    rigidHeadEndY: Number.isFinite(Number(a.rigidHeadEndY)) ? Math.max(0, Math.min(1, Number(a.rigidHeadEndY))) : 0.36,
    secondaryPhysics: Boolean(a.secondaryPhysics ?? true),
    decomposed,
    masterRig: sanitizedMasterRig ?? (a.masterRig === null ? null : undefined),
  };
}

function sanitizeFilmGraph(raw: unknown): FilmProjectGraph | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const fg = raw as Record<string, unknown>;
  const primaryActor = sanitizeFilmActor(fg.actor);
  if (!primaryActor) return null;
  if (!fg.world || typeof fg.world !== 'object' || Array.isArray(fg.world)) return null;
  if (!Array.isArray(fg.shots)) return null;

  const wRaw = fg.world as Record<string, unknown>;
  let decomposedBg: DecomposedBackgroundSet25D | null = null;
  if (wRaw.decomposedBg && typeof wRaw.decomposedBg === 'object' && !Array.isArray(wRaw.decomposedBg)) {
    const db = wRaw.decomposedBg as Record<string, unknown>;
    if (Array.isArray(db.planes)) {
      const planes: BackgroundPlane25D[] = [];
      for (const rpl of db.planes.slice(0, 12)) {
        if (!rpl || typeof rpl !== 'object' || Array.isArray(rpl)) continue;
        const pl = rpl as Record<string, unknown>;
        const bk = sanitizeBlobKeyOrNull(pl.blobKey);
        if (!bk) continue;
        planes.push({
          zLayer:
            pl.zLayer === 'z0' || pl.zLayer === 'z1' || pl.zLayer === 'z2' || pl.zLayer === 'z3' || pl.zLayer === 'z5'
              ? pl.zLayer
              : 'z2',
          label: typeof pl.label === 'string' ? pl.label.slice(0, 60) : 'Katman',
          parallax: Number.isFinite(Number(pl.parallax)) ? Number(pl.parallax) : 1,
          blobKey: bk,
        });
      }
      decomposedBg = {
        planes,
        depthBlobKey: sanitizeBlobKeyOrNull(db.depthBlobKey),
        horizonY: Number.isFinite(Number(db.horizonY)) ? Math.max(0.2, Math.min(0.9, Number(db.horizonY))) : 0.56,
        lightAngleDeg: Number.isFinite(Number(db.lightAngleDeg)) ? Number(db.lightAngleDeg) : 20,
        sourceEngine: db.sourceEngine === 'cloud-gpu' ? 'cloud-gpu' : 'local-cv',
        createdAt: typeof db.createdAt === 'string' ? db.createdAt : new Date().toISOString(),
      };
    }
  }

  const world: FilmWorldConfig = {
    ...(wRaw as unknown as FilmWorldConfig),
    customBgBlobKey: sanitizeBlobKeyOrNull(wRaw.customBgBlobKey),
    decomposedBg,
    horizonY: Number.isFinite(Number(wRaw.horizonY)) ? Math.max(0.2, Math.min(0.9, Number(wRaw.horizonY))) : 0.56,
    weatherIntensity: Number.isFinite(Number(wRaw.weatherIntensity))
      ? Math.max(0, Math.min(1, Number(wRaw.weatherIntensity)))
      : 0.5,
    windStrength: Number.isFinite(Number(wRaw.windStrength))
      ? Math.max(-1, Math.min(1, Number(wRaw.windStrength)))
      : 0.2,
    lightAngleDeg: Number.isFinite(Number(wRaw.lightAngleDeg)) ? Number(wRaw.lightAngleDeg) : 22,
  };

  let actors: FilmActor[] | undefined;
  if (Array.isArray(fg.actors) && fg.actors.length > 0) {
    const cleanedCast: FilmActor[] = [];
    for (const ca of fg.actors.slice(0, 6)) {
      const sa = sanitizeFilmActor(ca);
      if (sa) cleanedCast.push(sa);
    }
    if (cleanedCast.length > 0) actors = cleanedCast;
  }

  const shots: FilmShot[] = [];
  for (const rs of fg.shots.slice(0, 64)) {
    if (!rs || typeof rs !== 'object' || Array.isArray(rs)) continue;
    const sh = rs as Record<string, unknown>;
    let voiceTrack = sh.voiceTrack as FilmShot['voiceTrack'];
    if (voiceTrack && typeof voiceTrack === 'object' && !Array.isArray(voiceTrack)) {
      const vt = voiceTrack as unknown as Record<string, unknown>;
      voiceTrack = {
        ...(voiceTrack as NonNullable<FilmShot['voiceTrack']>),
        audioBlobKey: sanitizeBlobKeyOrNull(vt.audioBlobKey) ?? '',
      };
    } else {
      voiceTrack = null;
    }
    shots.push({
      ...(sh as unknown as FilmShot),
      id: typeof sh.id === 'string' && sh.id.trim() ? sh.id.trim().slice(0, 80) : localFallbackId('sht'),
      durationSec: Math.max(0.5, Math.min(60, Number(sh.durationSec) || 3)),
      voiceTrack,
    });
  }

  return {
    version: '2.5d-v1',
    prompt: typeof fg.prompt === 'string' ? fg.prompt.slice(0, 2000) : '',
    actor: primaryActor,
    ...(actors ? { actors } : {}),
    world,
    shots,
    foleyEnabled: Boolean(fg.foleyEnabled ?? true),
    musicBedEnabled: Boolean(fg.musicBedEnabled ?? true),
  };
}

interface InternalProjectValidation {
  project: StudioProject | null;
  mutated: boolean;
  rejectReason: string;
}

function validateProjectInternal(raw: unknown, locale: StudioLocale = 'tr'): InternalProjectValidation {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { project: null, mutated: false, rejectReason: 'not_an_object' };
  }

  const p = raw as Record<string, unknown>;
  if (typeof p.id !== 'string' || !p.id.trim() || FORBIDDEN_PROTO_KEYS.has(p.id.trim())) {
    return { project: null, mutated: false, rejectReason: 'missing_project_id' };
  }
  const id = p.id.trim().slice(0, 96);

  let mutated = false;
  if (Object.prototype.hasOwnProperty.call(p, '__proto__')) {
    mutated = true;
  }

  const hasValidScenesArray = Array.isArray(p.scenes) && p.scenes.length > 0;
  const hasFramesArray = Array.isArray(p.frames);

  if (!hasFramesArray && !hasValidScenesArray) {
    return { project: null, mutated: false, rejectReason: 'missing_frames_array' };
  }

  let cleanScenes: StudioScene[] | undefined;
  if (Array.isArray(p.scenes)) {
    cleanScenes = [];
    for (let i = 0; i < Math.min(p.scenes.length, 48); i++) {
      const sc = sanitizeScene(p.scenes[i]);
      if (sc) {
        cleanScenes.push(sc);
      } else {
        mutated = true;
      }
    }
    if (p.scenes.length > 0 && cleanScenes.length === 0 && !hasFramesArray) {
      return { project: null, mutated: false, rejectReason: 'corrupt_scenes' };
    }
  }

  let cleanFrames: CelFrame[] = [];
  if (hasFramesArray) {
    const rawFrames = p.frames as unknown[];
    // VETO-S3-06: `frames: []` (0-frame empty project) MUST be accepted as valid!
    for (let i = 0; i < Math.min(rawFrames.length, 600); i++) {
      const cf = sanitizeFrame(rawFrames[i]);
      if (cf) {
        cleanFrames.push(cf);
      } else {
        mutated = true;
      }
    }
    if (rawFrames.length > 0 && cleanFrames.length === 0 && (!cleanScenes || cleanScenes.length === 0)) {
      return { project: null, mutated: false, rejectReason: 'no_recoverable_frames' };
    }
  }

  const aspect: AspectPreset = VALID_ASPECTS.has(p.aspect as AspectPreset) ? (p.aspect as AspectPreset) : '16:9';
  if (p.aspect !== aspect) mutated = true;

  const defDim = ASPECT_DIMENSIONS[aspect];
  const rawW = Number(p.width);
  const rawH = Number(p.height);
  const width =
    Number.isFinite(rawW) && rawW >= MIN_PROJECT_DIMENSION && rawW <= MAX_PROJECT_DIMENSION
      ? Math.round(rawW)
      : defDim.w;
  const height =
    Number.isFinite(rawH) && rawH >= MIN_PROJECT_DIMENSION && rawH <= MAX_PROJECT_DIMENSION
      ? Math.round(rawH)
      : defDim.h;
  if (width !== p.width || height !== p.height) mutated = true;

  const fps: 8 | 12 | 15 | 24 =
    p.fps === 8 || p.fps === 12 || p.fps === 15 || p.fps === 24 ? p.fps : 12;
  if (fps !== p.fps) mutated = true;

  const paperColor = typeof p.paperColor === 'string' && HEX_COLOR_RE.test(p.paperColor) ? p.paperColor : '#F7F3E9';
  const paperStyle: PaperStyleId = VALID_PAPER_STYLES.has(p.paperStyle as PaperStyleId)
    ? (p.paperStyle as PaperStyleId)
    : 'bristol';
  const rawGrain = Number(p.paperGrain);
  const paperGrain = Number.isFinite(rawGrain) ? Math.max(0, Math.min(1, rawGrain)) : 0.3;

  let palette: string[] = [];
  if (Array.isArray(p.palette)) {
    palette = p.palette.filter((c): c is string => typeof c === 'string' && HEX_COLOR_RE.test(c)).slice(0, 32);
  } else {
    mutated = true;
  }
  if (palette.length === 0) {
    palette = [...DEFAULT_STUDIO_PALETTE];
    mutated = true;
  }

  let recentColors: string[];
  if (Array.isArray(p.recentColors)) {
    const validRecent = p.recentColors
      .filter((c): c is string => typeof c === 'string' && HEX_COLOR_RE.test(c))
      .slice(0, 12);
    recentColors = validRecent.length > 0 ? validRecent : palette.slice(0, 6);
  } else {
    if (p.recentColors !== undefined) mutated = true;
    recentColors = palette.slice(0, 6);
  }

  const rigs: PuppetRig[] = [];
  if (Array.isArray(p.rigs)) {
    for (const rr of p.rigs.slice(0, 24)) {
      const sr = sanitizePuppetRig(rr);
      if (sr) rigs.push(sr);
      else mutated = true;
    }
  } else if (p.rigs !== undefined) {
    mutated = true;
  }

  const meshRigs: MeshWarpRig[] = [];
  if (Array.isArray(p.meshRigs)) {
    for (const rmr of p.meshRigs.slice(0, 24)) {
      const smr = sanitizeMeshRig(rmr);
      if (smr) meshRigs.push(smr);
      else mutated = true;
    }
  } else if (p.meshRigs !== undefined) {
    mutated = true;
  }

  let character3dModels: Character3DModelRef[] | undefined;
  if (Array.isArray(p.character3dModels)) {
    const cleanedModels: Character3DModelRef[] = [];
    for (const rm of p.character3dModels.slice(0, 24)) {
      const sm = sanitizeCharacter3dModel(rm);
      if (sm) cleanedModels.push(sm);
      else mutated = true;
    }
    character3dModels = cleanedModels;
  } else if (p.character3dModels !== undefined) {
    mutated = true;
  }

  const references: ReferenceItem[] = [];
  if (Array.isArray(p.references)) {
    for (const rref of p.references.slice(0, 48)) {
      const sref = sanitizeReferenceItem(rref);
      if (sref) references.push(sref);
      else mutated = true;
    }
  } else if (p.references !== undefined) {
    mutated = true;
  }

  const audio = p.audio ? sanitizeAudioTrack(p.audio) : null;
  if (p.audio && !audio) mutated = true;

  let masterRig: CharacterMasterRig | null | undefined;
  if (p.masterRig !== undefined && p.masterRig !== null) {
    masterRig = sanitizeMasterRigDataUrls(p.masterRig as CharacterMasterRig) ?? null;
    if (!masterRig) mutated = true;
  } else if (p.masterRig === null) {
    masterRig = null;
  }

  let filmGraph: FilmProjectGraph | null | undefined;
  if (p.filmGraph !== undefined && p.filmGraph !== null) {
    filmGraph = sanitizeFilmGraph(p.filmGraph);
    if (!filmGraph) mutated = true;
  } else if (p.filmGraph === null) {
    filmGraph = null;
  }

  const fallbackRecoveredName = translate(locale, 'storageCorruptRecoveredName');
  const name =
    typeof p.name === 'string' && p.name.trim()
      ? p.name.trim().slice(0, 120)
      : fallbackRecoveredName;
  if (typeof p.name !== 'string' || !p.name.trim()) mutated = true;

  const nowIso = new Date().toISOString();
  const createdAt = typeof p.createdAt === 'string' ? p.createdAt : nowIso;
  const updatedAt = typeof p.updatedAt === 'string' ? p.updatedAt : createdAt;

  let finalScenes: StudioScene[];
  let activeSceneId: string;
  let activeFrames: CelFrame[];
  let backgroundBlobKey: string | null;
  let backgroundParallax: number;
  let cameraKeyframes: CameraKeyframe[];
  let atmosphere: SceneAtmosphereId;

  if (cleanScenes && cleanScenes.length > 0) {
    const activeSc = cleanScenes.find((s) => s.id === p.activeSceneId) ?? cleanScenes[0];
    finalScenes = cleanScenes;
    activeSceneId = activeSc.id;
    activeFrames = activeSc.frames;
    backgroundBlobKey = activeSc.backgroundBlobKey ?? sanitizeBlobKeyOrNull(p.backgroundBlobKey);
    backgroundParallax = activeSc.backgroundParallax ?? 0.35;
    cameraKeyframes = activeSc.cameraKeyframes ?? sanitizeCameraKeyframes(p.cameraKeyframes);
    atmosphere = activeSc.atmosphere ?? 'none';
  } else {
    const scId = typeof p.activeSceneId === 'string' && p.activeSceneId.trim()
      ? p.activeSceneId.trim().slice(0, 80)
      : localFallbackId('scn');
    backgroundBlobKey = sanitizeBlobKeyOrNull(p.backgroundBlobKey);
    const rawParallax = Number(p.backgroundParallax);
    backgroundParallax = Number.isFinite(rawParallax) ? Math.max(0, Math.min(1, rawParallax)) : 0.35;
    cameraKeyframes = sanitizeCameraKeyframes(p.cameraKeyframes);
    atmosphere = VALID_ATMOSPHERES.has(p.atmosphere as SceneAtmosphereId)
      ? (p.atmosphere as SceneAtmosphereId)
      : 'none';
    const firstScene: StudioScene = {
      id: scId,
      name: 'Sahne 1',
      frames: cleanFrames,
      backgroundBlobKey,
      backgroundParallax,
      cameraKeyframes,
      atmosphere,
    };
    finalScenes = [firstScene];
    activeSceneId = scId;
    activeFrames = cleanFrames;
  }

  const normalized: StudioProject = {
    id,
    name,
    aspect,
    width,
    height,
    fps,
    paperColor,
    paperStyle,
    paperGrain,
    ...(typeof p.starterPendingHydration === 'boolean'
      ? { starterPendingHydration: p.starterPendingHydration }
      : {}),
    ...(typeof p.isUntouchedStarterDemo === 'boolean'
      ? { isUntouchedStarterDemo: p.isUntouchedStarterDemo }
      : {}),
    frames: activeFrames,
    scenes: finalScenes,
    activeSceneId,
    backgroundBlobKey,
    backgroundParallax,
    cameraKeyframes,
    atmosphere,
    rigs,
    meshRigs,
    ...(character3dModels !== undefined ? { character3dModels } : {}),
    ...(masterRig !== undefined ? { masterRig } : {}),
    ...(filmGraph !== undefined ? { filmGraph } : {}),
    audio,
    references,
    palette,
    recentColors,
    createdAt,
    updatedAt,
  };

  return { project: normalized, mutated, rejectReason: '' };
}

/**
 * Sanitizes and normalizes a single untrusted/stored project object into a safe `StudioProject`,
 * or returns `null` if the record is irreparably corrupt.
 * Note (`VETO-S3-06`): Projects with `frames: []` (0 frames) are strictly valid and preserved!
 */
export function sanitizeAndNormalizeProject(
  raw: unknown,
  locale: StudioLocale = 'tr'
): StudioProject | null {
  return validateProjectInternal(raw, locale).project;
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
 * Partitions a stored project array into clean, normalized `StudioProject[]` items and
 * isolated `QuarantinedProjectRecord[]` summaries so a single corrupt entry never bricks startup.
 */
export function partitionAndSanitizeProjects(
  rawList: unknown,
  locale: StudioLocale = 'tr'
): PartitionSanitizeResult {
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
          reason: 'corrupt_projects_root',
          quarantinedAt: nowIso,
          rawBytesLength: byteLength,
          rawJsonPreview: preview,
          extractedBlobKeys: Array.from(extractCandidateBlobKeysDeep(rawList)),
        },
      ],
      mutatedCount: 1,
    };
  }

  const valid: StudioProject[] = [];
  const quarantined: QuarantinedProjectRecord[] = [];
  const seenIds = new Set<string>();
  let mutatedCount = 0;

  for (let i = 0; i < rawList.length; i++) {
    const item = rawList[i];
    const check = validateProjectInternal(item, locale);
    if (check.project) {
      let proj = check.project;
      if (seenIds.has(proj.id)) {
        proj = { ...proj, id: `${proj.id}_${i}` };
        mutatedCount++;
      } else if (check.mutated) {
        mutatedCount++;
      }
      seenIds.add(proj.id);
      valid.push(proj);
    } else {
      mutatedCount++;
      const rec = item && typeof item === 'object' && !Array.isArray(item)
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
        reason: check.rejectReason || 'corrupt_project_schema',
        quarantinedAt: nowIso,
        rawBytesLength: byteLength,
        rawJsonPreview: preview,
        extractedBlobKeys: Array.from(extractCandidateBlobKeysDeep(item)),
      });
    }
  }

  return { valid, quarantined, mutatedCount };
}

import type { CharacterMasterRig, CharacterViewAngle, CustomMouthKey, RigViewSlot, ViewAnchors } from '../types/masterRig';
import { getAvailableRigAngles } from '../types/masterRig';
import type { FilmEmotionId } from '../types/film';
import type { LimbPartId, RiggedCharacterPack, Vec2 } from './skeletonSkinEngine';
import { buildRiggedCharacterPackAsync } from './skeletonSkinEngine';
import { cancelRigChannel } from './rigWorkerClient';
import {
  analyzeDrawingAnatomyFromPixels,
  renderMultiLayerRiggedCharacter,
  type ArticulatedCartoonPose,
  type CharacterLiveAnchors,
  type RiggedIKOverrides,
} from './cartoonMotionEngine';
import { disposeCharacterIntakeCaches } from './characterIntakeEngine';
import type { KlausLightConfig } from './cpuRasterizer';
import { loadBlob } from './db';
import type { FaceAuxAtlasData } from './eyeLayerInpaint';
import {
  buildFaceBlendshapeBank,
  FACE_MORPH_CHANNELS,
  type FaceBlendshapeBank,
} from './faceBlendshapeEngine';
import {
  createFacialActingState,
  evaluateFaceRuntimeStateZeroGC,
  FACIAL_FRAME_BLOCK_FLOATS,
  type FacialActingState,
  type FacialStepFps,
  type FacialVoiceFrameSample,
} from './facialActingEngine';
import {
  DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
  DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
  releaseCanvasMemory,
  sniffCanonicalMediaMime,
} from './mediaIntakeGate';
import { div255Exact, type GpuBoneTransform2D } from './renderParitySpec';
import { scopeEpochGuard } from './scopeEpochGuard';
import type { UniversalActionId } from './universalCreatureRig';

/**
 * INKTROPE V4 — 360° 2.5D Multi-View Rig Blender, Single-View Depth Parallax & Premultiplied Linear Compositor.
 *
 * - Single-view mode: cylindrical 2.5D depth-map perspective projection (`u' = c_u + (u - c_u)*cos(psi) + k_yaw * z(u,v) * sin(psi)`)
 *   so nose/chest/crown step forward while ears/back recede instead of flat 2D horizontal crushing.
 * - Multi-view mode: order-independent premultiplied linear crossfade `(1 - t) * C_lo + t * C_hi`
 *   on a reusable offscreen scratch canvas triad (`alpha = 1.0` in opaque interior, `0%` background ghosting,
 *   `0.00 px` registration/draw-order discontinuity across `t = 0.5`), plus deterministic `prewarmMasterRigViewsAsync`
 *   export barrier and `disposeMasterRigRuntimeCache` memory release.
 */

export interface ViewBlendLayer {
  angle: CharacterViewAngle;
  mirrorX: boolean;
  /** Subtle spherical 2.5D perspective horizontal foreshortening (0.78..1.00) */
  squashX: number;
  /** Subtle vertical parallax shear in radians (-0.06..+0.06) */
  skewY: number;
  /** Layer blend opacity (primary + secondary = 1.0) */
  opacity: number;
}

export interface Resolved25DViewBlend {
  normalizedYawDeg: number;
  primary: ViewBlendLayer;
  secondary: ViewBlendLayer | null;
  /** -1..+1 horizontal directional light rotation shift as character turns */
  lightShiftX: number;
  /** True when the character is currently facing away from camera (> 115° yaw) */
  isBackFacing: boolean;
  /** Human-friendly angle sector label */
  activeSector: CharacterViewAngle;
}

/** Normalizes any degree angle cleanly into [-180, +180] */
export function normalizeYawDeg(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  let a = (((deg + 180) % 360) + 360) % 360 - 180;
  if (a === -180 && deg > 0) a = 180;
  return a;
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) {
    return v === Infinity ? hi : lo;
  }
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-5, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function canonicalAbsDegForAngle(angle: CharacterViewAngle): number {
  switch (angle) {
    case 'front':
      return 0;
    case 'threeQuarter':
      return 45;
    case 'side':
      return 90;
    case 'back':
      return 180;
  }
}

/**
 * Pure cylindrical 2.5D depth-relief UV projection for single-view yaw rotation:
 * Front-facing surface features (`zNorm > 0`: nose, upper chest, shoulders, hat brim) translate forward
 * with `sin(yaw)` while lateral edges foreshorten smoothly (`>= 0.78`), avoiding flat cardboard scaling.
 */
export function projectSingleView25DDepthUV(
  u: number,
  v: number,
  depthNorm: number,
  yawDeg: number,
  centerU = 0.5
): { u: number; v: number } {
  const yaw = normalizeYawDeg(yawDeg);
  const psi = (yaw * Math.PI) / 180;
  const foreshorten = clamp(0.80 + 0.20 * Math.abs(Math.cos(psi)), 0.78, 1.0);
  const kYaw = 0.085;
  const z = clamp(depthNorm, -1, 1);
  // Smooth upper-chest & shoulder band (v in ~0.26..0.60) extends 2.5D cylindrical depth alongside head
  const chestBand = smoothstep(0.24, 0.36, v) * (1 - smoothstep(0.50, 0.66, v));
  const chestReliefGain = 1 + 0.34 * chestBand;
  const shoulderPerspective = (u - centerU) * Math.sin(psi) * (0.022 + 0.016 * chestBand);
  return {
    u: centerU + (u - centerU) * foreshorten + kYaw * z * Math.sin(psi) * chestReliefGain,
    v: v + shoulderPerspective,
  };
}

/**
 * Computes upper-chest & shoulder 2.5D parallax couplings for single-view yaw rotation so
 * clavicles and chest rotate/foreshorten naturally alongside the head.
 */
export function computeSingleViewChestShoulderParallax(yawDeg: number): {
  chestCounterRad: number;
  shoulderShrugL: number;
  shoulderShrugR: number;
  chestDepthShiftU: number;
} {
  const yaw = normalizeYawDeg(yawDeg);
  const psi = (yaw * Math.PI) / 180;
  const sinPsi = Math.sin(psi);
  return {
    chestCounterRad: clamp(sinPsi * 0.14, -0.14, 0.14),
    shoulderShrugL: clamp(-sinPsi * 0.28, -0.3, 0.3),
    shoulderShrugR: clamp(sinPsi * 0.28, -0.3, 0.3),
    chestDepthShiftU: projectSingleView25DDepthUV(0.5, 0.42, 0.36, yaw, 0.5).u - 0.5,
  };
}

export interface MultiViewLayerAlignment {
  regDx: number;
  regDy: number;
  scaleX: number;
  scaleY: number;
  pivotU: number;
  pivotV: number;
}

/**
 * Computes sole-locked 5-line `ViewAnchors` span alignment (`headTopV`, `shoulderV`, `hipV`, `soleV`, `centerU`)
 * so `front ↔ 3/4 ↔ side` crossfades align head, shoulders, torso, and feet cleanly with minimal ghosting.
 */
export function computeMultiViewLayerAlignment(
  layerAnch: ViewAnchors,
  targetCenterU: number,
  targetSoleV: number,
  targetSpanV: number,
  targetTorsoSpanV: number,
  mirrorX: boolean,
  boundsW: number,
  boundsH: number
): MultiViewLayerAlignment {
  const safeCenterU = Number.isFinite(targetCenterU) ? targetCenterU : 0.5;
  const safeSoleV = Number.isFinite(targetSoleV) ? targetSoleV : 0.9;
  const safeTargetSpanV =
    Number.isFinite(targetSpanV) && targetSpanV > 0.05 ? targetSpanV : 0.72;
  const safeTargetTorsoV =
    Number.isFinite(targetTorsoSpanV) && targetTorsoSpanV > 0.02 ? targetTorsoSpanV : 0.25;
  const safeW = Number.isFinite(boundsW) ? Math.max(0, boundsW) : 0;
  const safeH = Number.isFinite(boundsH) ? Math.max(0, boundsH) : 0;

  const anchCenterU = Number.isFinite(layerAnch.centerU) ? layerAnch.centerU : safeCenterU;
  const anchHeadTopV = Number.isFinite(layerAnch.headTopV) ? layerAnch.headTopV : 0.12;
  const anchShoulderV = Number.isFinite(layerAnch.shoulderV) ? layerAnch.shoulderV : 0.3;
  const anchHipV = Number.isFinite(layerAnch.hipV) ? layerAnch.hipV : 0.58;
  const anchSoleV = Number.isFinite(layerAnch.soleV) ? layerAnch.soleV : safeSoleV;

  const layerCU = mirrorX ? 1 - anchCenterU : anchCenterU;
  const layerSpanV = Math.max(0.18, anchSoleV - anchHeadTopV);
  const layerTorsoV = Math.max(0.08, anchHipV - anchShoulderV);
  const fullScaleY = safeTargetSpanV / layerSpanV;
  const torsoScaleY = safeTargetTorsoV / layerTorsoV;
  const scaleY = clamp(fullScaleY * 0.72 + torsoScaleY * 0.28, 0.84, 1.18);
  const scaleX = clamp(1 + (scaleY - 1) * 0.35, 0.9, 1.12);
  return {
    regDx: clamp((safeCenterU - layerCU) * safeW, -safeW, safeW),
    regDy: clamp((safeSoleV - anchSoleV) * safeH, -safeH, safeH),
    scaleX,
    scaleY,
    pivotU: safeCenterU,
    pivotV: safeSoleV,
  };
}

/**
 * Resolves exact 360° 2.5D multi-view blending for any combination of uploaded drawings.
 * Keeps `(primary = loNode, secondary = hiNode)` strictly continuous across the entire crossfade
 * band `(0.02 < t < 0.98)` without flipping draw order at `t = 0.5`.
 */
export function resolve25DViewBlend(
  yawDeg: number,
  availableAngles: CharacterViewAngle[]
): Resolved25DViewBlend {
  const yaw = normalizeYawDeg(yawDeg);
  const absYaw = Math.abs(yaw);
  const sign = yaw < 0 ? -1 : 1;
  const yawRad = (yaw * Math.PI) / 180;
  const lightShiftX = Math.sin(yawRad);

  const hasFront = availableAngles.includes('front');
  const has34 = availableAngles.includes('threeQuarter');
  const hasSide = availableAngles.includes('side');
  const hasBack = availableAngles.includes('back');

  const fallbackFront: CharacterViewAngle = hasFront
    ? 'front'
    : has34
      ? 'threeQuarter'
      : hasSide
        ? 'side'
        : hasBack
          ? 'back'
          : 'front';

  const makeLayer = (
    angle: CharacterViewAngle,
    canonicalAbsYaw: number,
    opacity: number,
    mirrorX: boolean,
    skewDamp = 1,
    explicitMirSign?: number
  ): ViewBlendLayer => {
    const deltaRad = ((absYaw - canonicalAbsYaw) * Math.PI) / 180;
    const squashX = clamp(0.80 + 0.20 * Math.cos(deltaRad * 1.15), 0.78, 1.0);
    const mirSign = explicitMirSign ?? (mirrorX ? -1 : sign);
    const skewY = clamp(Math.sin(deltaRad) * mirSign * 0.032 * skewDamp, -0.055, 0.055);
    return {
      angle,
      mirrorX,
      squashX,
      skewY,
      opacity: clamp(opacity, 0, 1),
    };
  };

  interface AngleNode {
    deg: number;
    angle: CharacterViewAngle;
    canMirror: boolean;
  }
  const singleViewCanMirror = fallbackFront === 'side' || fallbackFront === 'threeQuarter';
  const frontNodeDeg = canonicalAbsDegForAngle(fallbackFront);
  const nodes: AngleNode[] = [{ deg: frontNodeDeg, angle: fallbackFront, canMirror: singleViewCanMirror }];
  if (has34 && fallbackFront !== 'threeQuarter') {
    nodes.push({ deg: 45, angle: 'threeQuarter', canMirror: true });
  }
  if (hasSide && fallbackFront !== 'side') {
    nodes.push({ deg: 90, angle: 'side', canMirror: true });
  }
  if (hasBack && fallbackFront !== 'back') {
    nodes.push({ deg: 180, angle: 'back', canMirror: false });
  }

  // Fast [-6°, +6°] polarity flip across yaw = 0° when 'front' is absent and the frontmost view is mirrorable
  // (e.g. ['side'], ['threeQuarter'], ['side', 'back'], ['threeQuarter', 'side']), preventing both a 180° flip
  // at -0.01 <-> +0.01 AND the wide 44° Janus double-nose ghosting artifact; outside ±6°, single-view ellipsoidal
  // wrap (FC-11) extrapolates smoothly with zero pop.
  if (!hasFront && nodes[0].canMirror && absYaw < 6) {
    const rightWeight = smoothstep(-6, 6, yaw);
    const leftWeight = 1 - rightWeight;
    const zeroDamp = smoothstep(0, 6, absYaw);
    if (rightWeight > 0.02 && leftWeight > 0.02) {
      return {
        normalizedYawDeg: yaw,
        primary: makeLayer(nodes[0].angle, nodes[0].deg, rightWeight, false, zeroDamp, 1),
        secondary: makeLayer(nodes[0].angle, nodes[0].deg, leftWeight, true, zeroDamp, -1),
        lightShiftX,
        isBackFacing: absYaw > 115,
        activeSector: nodes[0].angle,
      };
    }
  }

  if (nodes.length === 1) {
    if (!hasBack && singleViewCanMirror && absYaw > 158) {
      const seamHalf = smoothstep(158, 180, absYaw) * 0.5;
      const rightWeight = sign >= 0 ? 1 - seamHalf : seamHalf;
      const leftWeight = 1 - rightWeight;
      if (rightWeight > 0.02 && leftWeight > 0.02) {
        return {
          normalizedYawDeg: yaw,
          primary: makeLayer(fallbackFront, nodes[0].deg, rightWeight, false, 1, 1),
          secondary: makeLayer(fallbackFront, nodes[0].deg, leftWeight, true, 1, -1),
          lightShiftX,
          isBackFacing: absYaw > 115,
          activeSector: fallbackFront,
        };
      }
    }
    const mirror = singleViewCanMirror ? yaw < 0 : false;
    const squash = clamp(0.80 + 0.20 * Math.abs(Math.cos(yawRad)), 0.78, 1.0);
    const skew = clamp(Math.sin(yawRad) * 0.035, -0.055, 0.055);
    return {
      normalizedYawDeg: yaw,
      primary: {
        angle: fallbackFront,
        mirrorX: mirror,
        squashX: squash,
        skewY: skew,
        opacity: 1,
      },
      secondary: null,
      lightShiftX,
      isBackFacing: absYaw > 115,
      activeSector: fallbackFront,
    };
  }

  let loIdx = 0;
  for (let i = 0; i < nodes.length - 1; i++) {
    if (absYaw >= nodes[i].deg) loIdx = i;
  }
  const loNode = nodes[loIdx];
  const hiNode = nodes[Math.min(nodes.length - 1, loIdx + 1)];

  if (loNode === hiNode || absYaw >= hiNode.deg) {
    // When no dedicated Back view exists and yaw approaches +-180°, crossfade right/left mirrored side smoothly
    if (!hasBack && hiNode.canMirror && absYaw > 158) {
      const seamHalf = smoothstep(158, 180, absYaw) * 0.5;
      const rightWeight = sign >= 0 ? 1 - seamHalf : seamHalf;
      const leftWeight = 1 - rightWeight;
      if (rightWeight > 0.02 && leftWeight > 0.02) {
        return {
          normalizedYawDeg: yaw,
          primary: makeLayer(hiNode.angle, hiNode.deg, rightWeight, false, 1, 1),
          secondary: makeLayer(hiNode.angle, hiNode.deg, leftWeight, true, 1, -1),
          lightShiftX,
          isBackFacing: absYaw > 115,
          activeSector: hiNode.angle,
        };
      }
    }
    const mirror = hiNode.canMirror ? sign < 0 : false;
    return {
      normalizedYawDeg: yaw,
      primary: makeLayer(hiNode.angle, hiNode.deg, 1, mirror),
      secondary: null,
      lightShiftX,
      isBackFacing: absYaw > 115,
      activeSector: hiNode.angle,
    };
  }

  const mid = (loNode.deg + hiNode.deg) * 0.5;
  const halfBand = Math.min(10, (hiNode.deg - loNode.deg) * 0.22);
  const blendToHi = smoothstep(mid - halfBand, mid + halfBand, absYaw);

  const loMirror = loNode.canMirror ? sign < 0 : false;
  const hiMirror = hiNode.canMirror ? sign < 0 : false;

  if (blendToHi <= 0.02) {
    return {
      normalizedYawDeg: yaw,
      primary: makeLayer(loNode.angle, loNode.deg, 1, loMirror),
      secondary: null,
      lightShiftX,
      isBackFacing: absYaw > 115,
      activeSector: loNode.angle,
    };
  }
  if (blendToHi >= 0.98) {
    return {
      normalizedYawDeg: yaw,
      primary: makeLayer(hiNode.angle, hiNode.deg, 1, hiMirror),
      secondary: null,
      lightShiftX,
      isBackFacing: absYaw > 115,
      activeSector: hiNode.angle,
    };
  }

  // Order-independent continuous weights: NEVER swap primary/secondary at blendToHi = 0.5!
  const loWeight = 1 - blendToHi;
  const hiWeight = blendToHi;
  const activeSector = blendToHi >= 0.5 ? hiNode.angle : loNode.angle;

  return {
    normalizedYawDeg: yaw,
    primary: makeLayer(loNode.angle, loNode.deg, loWeight, loMirror),
    secondary: makeLayer(hiNode.angle, hiNode.deg, hiWeight, hiMirror),
    lightShiftX,
    isBackFacing: absYaw > 115,
    activeSector,
  };
}

/**
 * Pure premultiplied linear RGBA blend `(1 - t) * C_lo + t * C_hi`:
 * - Completely symmetric / order-independent (`blend(A, B, 1-t, t) === blend(B, A, t, 1-t)`).
 * - Preserves `alpha = 255` (`1.0`) whenever both `lo` and `hi` are opaque (`255`) for `wLo + wHi = 1`,
 *   eliminating the `25%` background ghosting of double `source-over` draws (`1 - t + t^2 = 0.75`).
 */
export function blendPremultipliedLinearRGBA(
  loRgba: Uint8ClampedArray,
  hiRgba: Uint8ClampedArray,
  outRgba: Uint8ClampedArray,
  wLo: number,
  wHi: number,
  pixelCount?: number
): void {
  const n = pixelCount ?? Math.min(loRgba.length, hiRgba.length, outRgba.length) >>> 2;
  const kLo = clamp(wLo, 0, 1);
  const kHi = clamp(wHi, 0, 1);

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const aLo = loRgba[o + 3];
    const aHi = hiRgba[o + 3];
    if (aLo === 0 && aHi === 0) {
      outRgba[o] = 0;
      outRgba[o + 1] = 0;
      outRgba[o + 2] = 0;
      outRgba[o + 3] = 0;
      continue;
    }
    const pLo = kLo * (aLo / 255);
    const pHi = kHi * (aHi / 255);
    const outAlphaNorm = Math.min(1, pLo + pHi);
    if (outAlphaNorm <= 1e-5) {
      outRgba[o] = 0;
      outRgba[o + 1] = 0;
      outRgba[o + 2] = 0;
      outRgba[o + 3] = 0;
      continue;
    }
    const invA = 1 / outAlphaNorm;
    outRgba[o] = Math.round((loRgba[o] * pLo + hiRgba[o] * pHi) * invA);
    outRgba[o + 1] = Math.round((loRgba[o + 1] * pLo + hiRgba[o + 1] * pHi) * invA);
    outRgba[o + 2] = Math.round((loRgba[o + 2] * pLo + hiRgba[o + 2] * pHi) * invA);
    outRgba[o + 3] = Math.round(outAlphaNorm * 255);
  }
}

// ============================================================================
// CUSTOM MOUTH INK-STYLE HARMONIZER + SHARED PREWARMED RUNTIME CACHE REGISTRY
// ============================================================================

function parseRgbString(rgb: string): [number, number, number] {
  const m = rgb.match(/(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
  if (!m) return [28, 25, 23];
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

const MAX_RIG_VIEW_CANVAS_DIM = 1024;
const MAX_MOUTH_SPRITE_DIM = 256;

function decodeBase64PrefixBytes(b64: string, maxBytes: number): Uint8Array | null {
  const clean = b64.slice(0, Math.min(b64.length, Math.ceil((maxBytes * 4) / 3) + 16)).replace(/\s+/g, '');
  const alignedLen = clean.length - (clean.length % 4);
  if (alignedLen <= 0) return new Uint8Array(0);
  const slice = clean.slice(0, alignedLen);
  try {
    if (typeof atob === 'function') {
      const bin = atob(slice);
      const out = new Uint8Array(Math.min(maxBytes, bin.length));
      for (let i = 0; i < out.byteLength; i++) {
        out[i] = bin.charCodeAt(i);
      }
      return out;
    }
    const gBuf = (globalThis as { Buffer?: { from(s: string, e: string): Uint8Array } }).Buffer;
    if (gBuf) {
      const buf = gBuf.from(slice, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, Math.min(maxBytes, buf.byteLength));
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Validates `data:` / `blob:` rig image URLs BEFORE assigning `img.src`, blocking external tracking URLs,
 * `image/svg+xml` XSS vectors, `HEIC`/`AVIF`, and `> 8192 px` / `> 25 MP` base64 decompression bombs in `0 ms`.
 */
function isSafeRigImageSourceUrl(url: string | undefined | null): boolean {
  if (!url || typeof url !== 'string') return false;
  const trimmed = url.trim();
  if (trimmed.startsWith('blob:')) {
    return true;
  }
  if (!trimmed.startsWith('data:')) {
    return false;
  }
  const comma = trimmed.indexOf(',');
  if (comma < 5) return false;
  const meta = trimmed.slice(5, comma).toLowerCase();
  if (!meta.includes(';base64')) return false;
  if (meta.includes('svg') || meta.includes('xml') || meta.includes('html')) return false;

  const semi = meta.indexOf(';');
  const declaredMime = semi >= 0 ? meta.slice(0, semi) : meta;
  const headBytes = decodeBase64PrefixBytes(trimmed.slice(comma + 1), 65_536);
  if (!headBytes || headBytes.byteLength === 0) return false;

  const res = sniffCanonicalMediaMime(headBytes, declaredMime || undefined, {
    allowLocalVideo: false,
    maxDimension: DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
    maxPixels: DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
  });
  return res.ok && res.kind === 'image';
}

function harmonizeMouthSpriteToInk(
  img: HTMLImageElement,
  inkColor: string,
  autoInkStyle: boolean
): HTMLCanvasElement | null {
  const rawW = img.naturalWidth || img.width || 96;
  const rawH = img.naturalHeight || img.height || 96;
  if (
    rawW <= 0 ||
    rawH <= 0 ||
    rawW > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    rawH > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    rawW * rawH > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
  ) {
    return null;
  }
  const scale = Math.min(1, MAX_MOUTH_SPRITE_DIM / Math.max(1, rawW, rawH));
  const targetW = Math.max(16, Math.round(rawW * scale));
  const targetH = Math.max(16, Math.round(rawH * scale));

  const out = document.createElement('canvas');
  out.width = targetW;
  out.height = targetH;
  const outCtx = out.getContext('2d');
  if (!outCtx) {
    releaseCanvasMemory(out);
    return null;
  }

  if (!autoInkStyle) {
    outCtx.drawImage(img, 0, 0, targetW, targetH);
    return out;
  }

  const scratch = document.createElement('canvas');
  scratch.width = targetW;
  scratch.height = targetH;
  try {
    const sctx = scratch.getContext('2d', { willReadFrequently: true });
    if (!sctx) {
      outCtx.drawImage(img, 0, 0, targetW, targetH);
      return out;
    }
    sctx.drawImage(img, 0, 0, targetW, targetH);
    const [ir, ig, ib] = parseRgbString(inkColor);
    const im = sctx.getImageData(0, 0, targetW, targetH);
    const d = im.data;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i + 3] < 24) continue;
      const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      if (lum < 110) {
        const k = 0.72;
        d[i] = Math.round(d[i] * (1 - k) + ir * k);
        d[i + 1] = Math.round(d[i + 1] * (1 - k) + ig * k);
        d[i + 2] = Math.round(d[i + 2] * (1 - k) + ib * k);
      }
    }
    outCtx.putImageData(im, 0, 0);
    return out;
  } finally {
    releaseCanvasMemory(scratch);
  }
}

function zeroCanvasBuffer(c: HTMLCanvasElement | null | undefined): void {
  releaseCanvasMemory(c);
}

/**
 * Zeroes ONLY already-materialized value properties on `obj` without ever invoking
 * lazy `Object.defineProperty` getters (prevents allocating 25 lazy canvases just to free them!).
 */
function zeroMaterializedCanvasProp(obj: object | null | undefined, prop: string): void {
  if (!obj) return;
  const desc = Object.getOwnPropertyDescriptor(obj, prop);
  if (!desc || !('value' in desc)) return;
  const val = desc.value as HTMLCanvasElement | null | undefined;
  if (val && typeof val.width === 'number') {
    val.width = 0;
    val.height = 0;
  }
}

function releaseRiggedCharacterPackCanvases(pack: RiggedCharacterPack | null | undefined): void {
  if (!pack) return;
  // Delegate to skeletonSkinEngine's lazy-canvas disposal hook if present, NEVER touching caller-owned `sourceCanvas`!
  (pack as { disposeLazyCanvases?: () => void }).disposeLazyCanvases?.();
  zeroMaterializedCanvasProp(pack, 'filledCanvas');
  zeroMaterializedCanvasProp(pack, 'nightFilledCanvas');
  const partsDesc = Object.getOwnPropertyDescriptor(pack, 'parts');
  const partsObj =
    partsDesc && 'value' in partsDesc
      ? (partsDesc.value as Partial<Record<LimbPartId, object>> | undefined)
      : undefined;
  if (partsObj) {
    for (const key of Object.keys(partsObj) as LimbPartId[]) {
      const pDesc = Object.getOwnPropertyDescriptor(partsObj, key);
      const part = pDesc && 'value' in pDesc ? (pDesc.value as object | null | undefined) : null;
      if (!part) continue;
      (part as { disposeLazyCanvases?: () => void }).disposeLazyCanvases?.();
      zeroMaterializedCanvasProp(part, 'canvas');
      zeroMaterializedCanvasProp(part, 'darkCanvas');
      zeroMaterializedCanvasProp(part, 'nightCanvas');
      zeroMaterializedCanvasProp(part, 'nightFarCanvas');
    }
  }
}

interface CachedAngleRig {
  dataUrl: string;
  pack: RiggedCharacterPack;
  lastUsed: number;
}

const ALL_CUSTOM_MOUTH_KEYS: readonly CustomMouthKey[] = ['closed', 'A', 'E', 'O', 'U', 'smile'];

function getSlotCacheKey(slot: RigViewSlot | undefined | null): string {
  if (!slot) return '';
  if (slot.dataUrl) return slot.dataUrl;
  if (slot.blobKey) return `blobKey:${slot.blobKey}`;
  return '';
}

function hashShortStr(s: string | undefined): string {
  if (!s) return '0';
  let h1 = 2166136261 >>> 0;
  let h2 = (2166136261 ^ 0x9e3779b9) >>> 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 16777619) >>> 0;
    h2 ^= (c + i) & 0xffff;
    h2 = Math.imul(h2, 16777619) >>> 0;
  }
  return `${s.length}_${h1.toString(36)}_${h2.toString(36)}`;
}

function hashViewSlotSig(slot: RigViewSlot | undefined): string {
  if (!slot) return 'none';
  const a = slot.anchors;
  const ancSig = a
    ? `${a.headTopV.toFixed(4)},${a.eyeLineV.toFixed(4)},${a.shoulderV.toFixed(4)},${a.hipV.toFixed(4)},${a.soleV.toFixed(4)},${a.centerU.toFixed(4)},${a.heightFrac.toFixed(4)}`
    : '';
  const lmSig = slot.faceLandmarks
    ? Array.from(slot.faceLandmarks, (v) => v.toFixed(4)).join(',')
    : '';
  return `${hashShortStr(slot.dataUrl)}:${slot.blobKey ?? ''}:${slot.facingSign ?? 0}:${slot.refScaleRatio ?? 1}:${ancSig}:${hashShortStr(lmSig)}`;
}

function computeMasterRigKey(rig: CharacterMasterRig): string {
  const slitsSig = rig.customSlitLines
    ? rig.customSlitLines
        .map((s) => `${s.angle ?? 'front'}:${s.x0},${s.y0},${s.x1},${s.y1}`)
        .join(';')
    : '';
  const strokesSig = rig.weightStrokes
    ? rig.weightStrokes.map((w) => `${w.region}:${w.x},${w.y},${w.radius},${w.strength}`).join(';')
    : '';
  const jointsSig = rig.jointOverrides
    ? Object.entries(rig.jointOverrides)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([k, v]) => `${k}:${v.x},${v.y}`)
        .join(';')
    : '';
  const vF = hashViewSlotSig(rig.views.front);
  const v34 = hashViewSlotSig(rig.views.threeQuarter);
  const vS = hashViewSlotSig(rig.views.side);
  const vB = hashViewSlotSig(rig.views.back);
  return `${rig.id}|${rig.creatureClass}|s:${hashShortStr(slitsSig)}|w:${hashShortStr(strokesSig)}|j:${hashShortStr(jointsSig)}|v:${vF}_${v34}_${vS}_${vB}`;
}

function computeMasterMouthSig(rig: CharacterMasterRig): string {
  const fs = rig.faceSprites;
  const mouths = fs?.mouths;
  const mouthBlobs = fs?.mouthBlobKeys;
  if (!mouths && !mouthBlobs) return '';
  let hasAny = false;
  const parts: string[] = [String(Boolean(fs?.autoInkStyle ?? true))];
  for (const k of ALL_CUSTOM_MOUTH_KEYS) {
    const url = mouths?.[k];
    const bKey = mouthBlobs?.[k] ?? '';
    if (url || bKey) hasAny = true;
    parts.push(`${k}:${hashShortStr(url)}:${bKey}`);
  }
  return hasAny ? parts.join('|') : '';
}

interface PrewarmedBankRecord {
  rigId: string;
  angles: Map<CharacterViewAngle, CachedAngleRig>;
  mouths: Partial<Record<CustomMouthKey, CanvasImageSource>>;
  mouthSig: string;
  lastUsed: number;
}

const MAX_PREWARMED_RIGS = 8;
const ALL_VIEW_ANGLES: CharacterViewAngle[] = ['front', 'threeQuarter', 'side', 'back'];
const _activeRuntimeCaches = new Map<string, Set<MasterRigRuntimeCache>>();
const _sharedPrewarmedBank = new Map<string, PrewarmedBankRecord>();
const _inFlightPrewarms = new Map<string, Promise<void>>();
let _cachePurgeEpoch = 0;

function evictBankRecordResources(rec: PrewarmedBankRecord): void {
  for (const entry of rec.angles.values()) {
    if (!isPackStillReferenced(entry.pack)) {
      releaseRiggedCharacterPackCanvases(entry.pack);
    }
  }
  const mouthStillUsed = Array.from(_sharedPrewarmedBank.values()).some((b) =>
    Object.values(b.mouths).some((m) => Object.values(rec.mouths).includes(m))
  );
  if (!mouthStillUsed) {
    for (const m of Object.values(rec.mouths)) {
      if (m && typeof (m as HTMLCanvasElement).width === 'number') {
        zeroCanvasBuffer(m as HTMLCanvasElement);
      }
    }
  }
}

/**
 * Purges stale `rigKey` entries for the same `rigId` and enforces `MAX_PREWARMED_RIGS = 8` LRU cap
 * so `_sharedPrewarmedBank` never grows unbounded or pins obsolete packs across edits.
 */
function prunePrewarmedBank(activeRigId: string, activeRigKey: string): void {
  const evicted: PrewarmedBankRecord[] = [];
  for (const [key, rec] of Array.from(_sharedPrewarmedBank.entries())) {
    if ((rec.rigId === activeRigId || key.startsWith(`${activeRigId}|`)) && key !== activeRigKey) {
      _sharedPrewarmedBank.delete(key);
      evicted.push(rec);
    }
  }
  if (_sharedPrewarmedBank.size > MAX_PREWARMED_RIGS) {
    const ordered = Array.from(_sharedPrewarmedBank.entries()).sort(
      (a, b) => a[1].lastUsed - b[1].lastUsed
    );
    while (_sharedPrewarmedBank.size > MAX_PREWARMED_RIGS && ordered.length > 0) {
      const cand = ordered.shift()!;
      if (cand[0] === activeRigKey) continue;
      _sharedPrewarmedBank.delete(cand[0]);
      evicted.push(cand[1]);
    }
  }
  for (const rec of evicted) {
    evictBankRecordResources(rec);
  }
}

function getOrCreatePrewarmedBankRecord(rigId: string, rigKey: string): PrewarmedBankRecord {
  let bank = _sharedPrewarmedBank.get(rigKey);
  if (!bank) {
    bank = {
      rigId,
      angles: new Map(),
      mouths: {},
      mouthSig: '',
      lastUsed: performance.now(),
    };
    _sharedPrewarmedBank.set(rigKey, bank);
  } else {
    bank.lastUsed = performance.now();
  }
  prunePrewarmedBank(rigId, rigKey);
  return bank;
}

function isPackStillReferenced(target: RiggedCharacterPack): boolean {
  for (const set of _activeRuntimeCaches.values()) {
    for (const c of set) {
      if (c.holdsPack(target)) return true;
    }
  }
  for (const bank of _sharedPrewarmedBank.values()) {
    for (const entry of bank.angles.values()) {
      if (entry.pack === target) return true;
    }
  }
  return false;
}

async function decodeBlobToCanvasAsync(
  blob: Blob,
  fallbackW = 512,
  fallbackH = 512
): Promise<HTMLCanvasElement | null> {
  if (typeof document === 'undefined') return null;

  // Validate binary image magic header & pixel-bomb bounds BEFORE decoding
  try {
    const slice = typeof blob.slice === 'function' ? blob.slice(0, 65_536) : blob;
    if (typeof slice.arrayBuffer === 'function') {
      const ab = await slice.arrayBuffer();
      const head = new Uint8Array(ab);
      if (head.byteLength > 0) {
        const sniff = sniffCanonicalMediaMime(head, blob.type || undefined, {
          allowLocalVideo: false,
          maxDimension: DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
          maxPixels: DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
        });
        if (!sniff.ok || sniff.kind !== 'image') {
          return null;
        }
      }
    }
  } catch {
    return null;
  }

  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(blob);
      try {
        const rawW = bmp.width || fallbackW || 512;
        const rawH = bmp.height || fallbackH || 512;
        if (
          rawW <= 0 ||
          rawH <= 0 ||
          rawW > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
          rawH > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
          rawW * rawH > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
        ) {
          return null;
        }
        const scale = Math.min(1, MAX_RIG_VIEW_CANVAS_DIM / Math.max(1, rawW, rawH));
        const c = document.createElement('canvas');
        c.width = Math.max(16, Math.round(rawW * scale));
        c.height = Math.max(16, Math.round(rawH * scale));
        const ctx = c.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          zeroCanvasBuffer(c);
          return null;
        }
        ctx.drawImage(bmp, 0, 0, c.width, c.height);
        return c;
      } finally {
        try {
          bmp.close();
        } catch {
          // ignore
        }
      }
    } catch {
      // Fall through to ObjectURL + Image fallback
    }
  }

  if (typeof Image !== 'undefined' && typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
    const objUrl = URL.createObjectURL(blob);
    try {
      return await new Promise<HTMLCanvasElement | null>((resolve) => {
        const img = new Image();
        img.onload = () => {
          const rawW = img.naturalWidth || fallbackW || 512;
          const rawH = img.naturalHeight || fallbackH || 512;
          if (
            rawW <= 0 ||
            rawH <= 0 ||
            rawW > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
            rawH > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
            rawW * rawH > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
          ) {
            resolve(null);
            return;
          }
          const scale = Math.min(1, MAX_RIG_VIEW_CANVAS_DIM / Math.max(1, rawW, rawH));
          const c = document.createElement('canvas');
          c.width = Math.max(16, Math.round(rawW * scale));
          c.height = Math.max(16, Math.round(rawH * scale));
          const ctx = c.getContext('2d', { willReadFrequently: true });
          if (!ctx) {
            zeroCanvasBuffer(c);
            resolve(null);
            return;
          }
          ctx.drawImage(img, 0, 0, c.width, c.height);
          resolve(c);
        };
        img.onerror = () => resolve(null);
        img.src = objUrl;
      });
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  }

  // Headless DOM-less canvas mock fallback
  const safeW = Math.max(16, Math.min(MAX_RIG_VIEW_CANVAS_DIM, fallbackW || 512));
  const safeH = Math.max(16, Math.min(MAX_RIG_VIEW_CANVAS_DIM, fallbackH || 512));
  const c = document.createElement('canvas');
  c.width = safeW;
  c.height = safeH;
  return c;
}

async function decodeSlotToCanvasAsync(slot: RigViewSlot): Promise<HTMLCanvasElement | null> {
  const fw = slot.width || 512;
  const fh = slot.height || 512;
  if (slot.dataUrl) {
    return decodeDataUrlToCanvasAsync(slot.dataUrl, fw, fh);
  }
  if (slot.blobKey) {
    const blob = await loadBlob(slot.blobKey);
    if (!blob) return null;
    return decodeBlobToCanvasAsync(blob, fw, fh);
  }
  return null;
}

function decodeDataUrlToCanvasAsync(
  dataUrl: string,
  fallbackW = 512,
  fallbackH = 512
): Promise<HTMLCanvasElement | null> {
  if (typeof document === 'undefined') return Promise.resolve(null);
  if (!isSafeRigImageSourceUrl(dataUrl)) return Promise.resolve(null);
  if (typeof Image === 'undefined') {
    const safeW = Math.max(16, Math.min(MAX_RIG_VIEW_CANVAS_DIM, fallbackW || 512));
    const safeH = Math.max(16, Math.min(MAX_RIG_VIEW_CANVAS_DIM, fallbackH || 512));
    const c = document.createElement('canvas');
    c.width = safeW;
    c.height = safeH;
    return Promise.resolve(c);
  }
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const rawW = img.naturalWidth || fallbackW || 512;
      const rawH = img.naturalHeight || fallbackH || 512;
      if (
        rawW <= 0 ||
        rawH <= 0 ||
        rawW > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
        rawH > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
        rawW * rawH > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
      ) {
        resolve(null);
        return;
      }
      const scale = Math.min(1, MAX_RIG_VIEW_CANVAS_DIM / Math.max(1, rawW, rawH));
      const c = document.createElement('canvas');
      c.width = Math.max(16, Math.round(rawW * scale));
      c.height = Math.max(16, Math.round(rawH * scale));
      const ctx = c.getContext('2d', { willReadFrequently: true });
      if (!ctx) {
        zeroCanvasBuffer(c);
        resolve(null);
        return;
      }
      ctx.drawImage(img, 0, 0, c.width, c.height);
      resolve(c);
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}

async function loadAndHarmonizeMouthSlotAsync(
  url: string | undefined,
  blobKey: string | undefined,
  refInkColor: string,
  autoInk: boolean
): Promise<CanvasImageSource | null> {
  if (typeof document === 'undefined') return null;
  if (url) {
    if (!isSafeRigImageSourceUrl(url) || typeof Image === 'undefined') return null;
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(harmonizeMouthSpriteToInk(img, refInkColor, autoInk));
      img.onerror = () => resolve(null);
      img.src = url;
    });
  }
  if (blobKey) {
    const blob = await loadBlob(blobKey);
    if (!blob) return null;
    const canvas = await decodeBlobToCanvasAsync(blob, 96, 96);
    if (!canvas) return null;
    if (typeof Image !== 'undefined' && typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
      // Harmonize via Image/Canvas directly
      const objUrl = URL.createObjectURL(blob);
      try {
        const harmonized = await new Promise<HTMLCanvasElement | null>((resolve) => {
          const img = new Image();
          img.onload = () => resolve(harmonizeMouthSpriteToInk(img, refInkColor, autoInk));
          img.onerror = () => resolve(null);
          img.src = objUrl;
        });
        if (harmonized) {
          zeroCanvasBuffer(canvas);
          return harmonized;
        }
      } finally {
        URL.revokeObjectURL(objUrl);
      }
    }
    return canvas;
  }
  return null;
}

function decodeMouthSpritesAsync(
  rig: CharacterMasterRig,
  refInkColor: string
): Promise<Partial<Record<CustomMouthKey, CanvasImageSource>>> {
  const mouths = rig.faceSprites?.mouths;
  const mouthBlobs = rig.faceSprites?.mouthBlobKeys;
  if ((!mouths && !mouthBlobs) || typeof document === 'undefined') {
    return Promise.resolve({});
  }
  const autoInk = rig.faceSprites?.autoInkStyle ?? true;
  const tasks = ALL_CUSTOM_MOUTH_KEYS.map(async (key): Promise<[CustomMouthKey, CanvasImageSource | null]> => {
    const sprite = await loadAndHarmonizeMouthSlotAsync(
      mouths?.[key],
      mouthBlobs?.[key],
      refInkColor,
      autoInk
    );
    return [key, sprite];
  });
  return Promise.all(tasks).then((entries) => {
    const out: Partial<Record<CustomMouthKey, CanvasImageSource>> = {};
    for (const [k, v] of entries) {
      if (v) out[k] = v;
    }
    return out;
  });
}

// ============================================================================
// CUSTOM MOUTH (ALL 6 KEYS) u_faceAuxAtlas PACKER & TURNAROUND MORPH BANK
// ============================================================================

const _packCustomMouthAuxState = new WeakMap<
  RiggedCharacterPack,
  {
    mouthsRef: Partial<Record<CustomMouthKey, CanvasImageSource>>;
    baseAux: FaceAuxAtlasData;
    rects: Partial<Record<CustomMouthKey, Float32Array>>;
  }
>();

const _packTurnaroundBankCache = new WeakMap<
  RiggedCharacterPack,
  {
    sig: string;
    bank: FaceBlendshapeBank | null;
  }
>();

function extractSourceRgbaForAtlas(
  src: CanvasImageSource
): { rgba: Uint8ClampedArray; w: number; h: number } | null {
  if (typeof document === 'undefined') return null;
  const maybeCanvas = src as HTMLCanvasElement;
  const rawW = Number(
    (src as HTMLCanvasElement).width ??
      (src as HTMLImageElement).naturalWidth ??
      (src as ImageBitmap).width ??
      0
  );
  const rawH = Number(
    (src as HTMLCanvasElement).height ??
      (src as HTMLImageElement).naturalHeight ??
      (src as ImageBitmap).height ??
      0
  );
  if (rawW <= 0 || rawH <= 0) return null;
  const w = Math.min(96, rawW);
  const h = Math.min(96, rawH);

  if (typeof maybeCanvas.getContext === 'function' && rawW === w && rawH === h) {
    try {
      const ctx = maybeCanvas.getContext('2d', { willReadFrequently: true });
      if (ctx) {
        const im = ctx.getImageData(0, 0, w, h);
        return { rgba: im.data, w, h };
      }
    } catch {
      // Fall through to scratch canvas blit
    }
  }

  const tmp = document.createElement('canvas');
  tmp.width = w;
  tmp.height = h;
  try {
    const tctx = tmp.getContext('2d', { willReadFrequently: true });
    if (!tctx) return null;
    tctx.drawImage(src, 0, 0, w, h);
    const im = tctx.getImageData(0, 0, w, h);
    return { rgba: new Uint8ClampedArray(im.data), w, h };
  } catch {
    return null;
  } finally {
    releaseCanvasMemory(tmp);
  }
}

function packCustomMouthTilePremul(
  straightRgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  atlas: Uint8Array,
  atlasW: number,
  atlasH: number,
  ax: number,
  ay: number,
  dstW: number,
  dstH: number
): Float32Array {
  const gutter = 4;
  const extrude = 2;
  if (
    dstW <= 0 ||
    dstH <= 0 ||
    ax < gutter ||
    ay < gutter ||
    ax + dstW + gutter > atlasW ||
    ay + dstH + gutter > atlasH
  ) {
    return new Float32Array([0, 0, 0, 0]);
  }
  for (let dy = -extrude; dy < dstH + extrude; dy++) {
    const cy = dy < 0 ? 0 : dy >= dstH ? dstH - 1 : dy;
    const sy = Math.min(srcH - 1, Math.floor((cy * srcH) / dstH));
    const dstRow = (ay + dy) * atlasW;
    const srcRow = sy * srcW;
    for (let dx = -extrude; dx < dstW + extrude; dx++) {
      const cx = dx < 0 ? 0 : dx >= dstW ? dstW - 1 : dx;
      const sx = Math.min(srcW - 1, Math.floor((cx * srcW) / dstW));
      const soff = (srcRow + sx) * 4;
      const doff = (dstRow + ax + dx) * 4;
      const a = straightRgba[soff + 3];
      if (a === 0) {
        atlas[doff] = 0;
        atlas[doff + 1] = 0;
        atlas[doff + 2] = 0;
        atlas[doff + 3] = 0;
      } else if (a === 255) {
        atlas[doff] = straightRgba[soff];
        atlas[doff + 1] = straightRgba[soff + 1];
        atlas[doff + 2] = straightRgba[soff + 2];
        atlas[doff + 3] = 255;
      } else {
        atlas[doff] = div255Exact(straightRgba[soff] * a);
        atlas[doff + 1] = div255Exact(straightRgba[soff + 1] * a);
        atlas[doff + 2] = div255Exact(straightRgba[soff + 2] * a);
        atlas[doff + 3] = a;
      }
    }
  }
  return new Float32Array([ax / atlasW, ay / atlasH, dstW / atlasW, dstH / atlasH]);
}

function syncCustomMouthsIntoAuxAtlas(
  pack: RiggedCharacterPack,
  mouths: Partial<Record<CustomMouthKey, CanvasImageSource>> | undefined
): Partial<Record<CustomMouthKey, Float32Array>> | null {
  if (!mouths || !pack.skinnedMesh?.faceAuxAtlas) return null;
  const activeKeys = ALL_CUSTOM_MOUTH_KEYS.filter((k) => Boolean(mouths[k]));
  if (activeKeys.length === 0) return null;

  const cached = _packCustomMouthAuxState.get(pack);
  if (cached && cached.mouthsRef === mouths) {
    return cached.rects;
  }

  const baseAux = cached?.baseAux ?? pack.skinnedMesh.faceAuxAtlas;
  const atlasW: 512 = 512;
  const atlasH: 256 = 256;
  const nextAtlas = new Uint8Array(atlasW * atlasH * 4);

  // Copy existing eye/cavity atlas top-left block into 512x256
  const copyW = Math.min(baseAux.atlasW, atlasW);
  const copyH = Math.min(baseAux.atlasH, atlasH);
  for (let y = 0; y < copyH; y++) {
    const srcOff = y * baseAux.atlasW * 4;
    const dstOff = y * atlasW * 4;
    nextAtlas.set(baseAux.atlasPremulRgba.subarray(srcOff, srcOff + copyW * 4), dstOff);
  }

  const scaleU = baseAux.atlasW / atlasW;
  const scaleV = baseAux.atlasH / atlasH;
  const scaleRect = (r: Float32Array): Float32Array =>
    new Float32Array([r[0] * scaleU, r[1] * scaleV, r[2] * scaleU, r[3] * scaleV]);

  const eyeIrisAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array] = [
    scaleRect(baseAux.eyeIrisAtlasRect[0]),
    scaleRect(baseAux.eyeIrisAtlasRect[1]),
    scaleRect(baseAux.eyeIrisAtlasRect[2]),
    scaleRect(baseAux.eyeIrisAtlasRect[3]),
  ];
  const eyeScleraAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array] = [
    scaleRect(baseAux.eyeScleraAtlasRect[0]),
    scaleRect(baseAux.eyeScleraAtlasRect[1]),
    scaleRect(baseAux.eyeScleraAtlasRect[2]),
    scaleRect(baseAux.eyeScleraAtlasRect[3]),
  ];

  // Determine vertical start below existing eye tiles (leaving 4px gutter)
  let maxEyeBottomPx = baseAux.atlasH === 128 ? 128 : 0;
  for (let k = 0; k < 4; k++) {
    const ir = baseAux.eyeIrisAtlasRect[k];
    const sr = baseAux.eyeScleraAtlasRect[k];
    if (ir[3] > 0) maxEyeBottomPx = Math.max(maxEyeBottomPx, Math.ceil((ir[1] + ir[3]) * baseAux.atlasH));
    if (sr[3] > 0) maxEyeBottomPx = Math.max(maxEyeBottomPx, Math.ceil((sr[1] + sr[3]) * baseAux.atlasH));
  }
  const startY = Math.min(188, Math.max(4, maxEyeBottomPx + 8));
  const availH = atlasH - startY - 4;
  const twoRows = availH >= 64 && activeKeys.length > 3 ? false : activeKeys.length > 3;
  const tileW = twoRows ? 120 : 76;
  const tileH = twoRows ? Math.max(16, Math.floor((availH - 12) / 2)) : Math.min(56, Math.max(16, availH - 4));

  const rects: Partial<Record<CustomMouthKey, Float32Array>> = {};
  let sx = 4;
  let sy = startY;
  for (const key of activeKeys) {
    const src = mouths[key];
    if (!src) continue;
    const pixels = extractSourceRgbaForAtlas(src);
    if (!pixels) continue;
    if (sx + tileW + 4 > atlasW) {
      sx = 4;
      sy += tileH + 8;
    }
    if (sy + tileH + 4 > atlasH) break;
    rects[key] = packCustomMouthTilePremul(
      pixels.rgba,
      pixels.w,
      pixels.h,
      nextAtlas,
      atlasW,
      atlasH,
      sx,
      sy,
      tileW,
      tileH
    );
    sx += tileW + 8;
  }

  const defaultRect =
    rects.A ??
    rects.closed ??
    rects.O ??
    rects.E ??
    rects.U ??
    rects.smile ??
    scaleRect(baseAux.mouthCavAtlasRect);

  const updatedAux: FaceAuxAtlasData = {
    atlasPremulRgba: nextAtlas,
    atlasW,
    atlasH,
    eyeIrisAtlasRect,
    eyeScleraAtlasRect,
    mouthCavAtlasRect: defaultRect,
    eyeBoxL: baseAux.eyeBoxL,
    eyeBoxR: baseAux.eyeBoxR,
    mouthBoxRest: baseAux.mouthBoxRest,
    maxGazeShiftUV: baseAux.maxGazeShiftUV,
    hasScleraTiles: baseAux.hasScleraTiles,
    hasMouthCavityTile: Object.keys(rects).length > 0 || baseAux.hasMouthCavityTile,
  };

  pack.skinnedMesh.faceAuxAtlas = updatedAux;
  _packCustomMouthAuxState.set(pack, { mouthsRef: mouths, baseAux, rects });
  return rects;
}

export class MasterRigRuntimeCache {
  private cache = new Map<CharacterViewAngle, CachedAngleRig>();
  private loading = new Set<CharacterViewAngle>();
  private customMouths: Partial<Record<CustomMouthKey, CanvasImageSource>> = {};
  private customMouthSig = '';
  private rigKey = '';
  private rigId = '';
  /** Keep all 3 secondary views (`threeQuarter`, `side`, `back`) resident alongside `front`! */
  private maxSecondary = 3;

  constructor(private rig: CharacterMasterRig) {
    this.rigId = rig.id;
    this.rigKey = computeMasterRigKey(rig);
    this.registerSelf(rig.id);
    this.hydrateFromPrewarmedBank(rig);
    this.syncCustomMouths(rig);
  }

  private registerSelf(rigId: string): void {
    let set = _activeRuntimeCaches.get(rigId);
    if (!set) {
      set = new Set();
      _activeRuntimeCaches.set(rigId, set);
    }
    set.add(this);
  }

  private unregisterSelf(rigId: string): void {
    const set = _activeRuntimeCaches.get(rigId);
    if (!set) return;
    set.delete(this);
    if (set.size === 0) _activeRuntimeCaches.delete(rigId);
  }

  private hydrateFromPrewarmedBank(rig: CharacterMasterRig): void {
    const bank = _sharedPrewarmedBank.get(this.rigKey);
    if (!bank) return;
    const now = performance.now();
    bank.lastUsed = now;
    for (const [angle, entry] of bank.angles.entries()) {
      const slotKey = getSlotCacheKey(rig.views[angle]);
      if (slotKey && entry.dataUrl === slotKey) {
        this.cache.set(angle, { dataUrl: entry.dataUrl, pack: entry.pack, lastUsed: now });
      }
    }
    const mouthSig = computeMasterMouthSig(rig);
    if (bank.mouthSig === mouthSig && Object.keys(bank.mouths).length > 0) {
      this.customMouthSig = mouthSig;
      this.customMouths = { ...bank.mouths };
      for (const entry of this.cache.values()) {
        entry.pack.customMouthBitmaps = this.customMouths as Partial<
          Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
        >;
        syncCustomMouthsIntoAuxAtlas(entry.pack, this.customMouths);
      }
    }
  }

  public holdsPack(pack: RiggedCharacterPack): boolean {
    for (const entry of this.cache.values()) {
      if (entry.pack === pack) return true;
    }
    return false;
  }

  private syncCustomMouths(rig: CharacterMasterRig): void {
    const nextSig = computeMasterMouthSig(rig);
    if (nextSig === this.customMouthSig) return;
    const prevMouths = this.customMouths;
    this.customMouthSig = nextSig;
    const mouths = rig.faceSprites?.mouths;
    const mouthBlobs = rig.faceSprites?.mouthBlobKeys;
    if ((!mouths && !mouthBlobs) || typeof document === 'undefined') {
      this.customMouths = {};
      for (const oldSrc of Object.values(prevMouths)) {
        if (oldSrc && typeof (oldSrc as HTMLCanvasElement).width === 'number') {
          zeroCanvasBuffer(oldSrc as HTMLCanvasElement);
        }
      }
      return;
    }
    const autoInk = rig.faceSprites?.autoInkStyle ?? true;
    const nextMap: Partial<Record<CustomMouthKey, CanvasImageSource>> = {};
    const purgeSnap = _cachePurgeEpoch;
    for (const key of ALL_CUSTOM_MOUTH_KEYS) {
      const url = mouths?.[key];
      const bKey = mouthBlobs?.[key];
      if (!url && !bKey) continue;
      const refInk = this.cache.get('front')?.pack.inkColor ?? '#1C1917';
      void loadAndHarmonizeMouthSlotAsync(url, bKey, refInk, autoInk).then((sprite) => {
        if (!sprite || this.customMouthSig !== nextSig || _cachePurgeEpoch !== purgeSnap) {
          if (sprite && typeof (sprite as HTMLCanvasElement).width === 'number') {
            zeroCanvasBuffer(sprite as HTMLCanvasElement);
          }
          return;
        }
        nextMap[key] = sprite;
        this.customMouths = { ...nextMap };
        for (const entry of this.cache.values()) {
          entry.pack.customMouthBitmaps = this.customMouths as Partial<
            Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
          >;
          syncCustomMouthsIntoAuxAtlas(entry.pack, this.customMouths);
        }
      });
    }
  }

  public syncRig(rig: CharacterMasterRig): void {
    if (rig.id !== this.rigId) {
      this.unregisterSelf(this.rigId);
      this.rigId = rig.id;
      this.registerSelf(rig.id);
    }
    this.rig = rig;
    const nextKey = computeMasterRigKey(rig);
    if (nextKey !== this.rigKey) {
      const oldEntries = Array.from(this.cache.values());
      for (const ang of ALL_VIEW_ANGLES) {
        cancelRigChannel(`master-cache:${this.rigId}:${ang}`);
      }
      this.rigKey = nextKey;
      this.cache.clear();
      this.loading.clear();
      // Purge stale prewarmed bank entries for `this.rigId` BEFORE checking `isPackStillReferenced`!
      prunePrewarmedBank(this.rigId, nextKey);
      this.hydrateFromPrewarmedBank(rig);
      for (const old of oldEntries) {
        if (!isPackStillReferenced(old.pack)) {
          releaseRiggedCharacterPackCanvases(old.pack);
        }
      }
    }
    this.syncCustomMouths(rig);
  }

  public getAvailableAngles(): CharacterViewAngle[] {
    return getAvailableRigAngles(this.rig);
  }

  public getViewAnchors(angle: CharacterViewAngle): ViewAnchors | null {
    return this.rig.views[angle]?.anchors ?? null;
  }

  public getViewRefScaleRatio(angle: CharacterViewAngle): number {
    const r = this.rig.views[angle]?.refScaleRatio;
    return typeof r === 'number' && Number.isFinite(r) && r > 0 ? r : 1;
  }

  public getViewLandmarks(angle: CharacterViewAngle): Float32Array | null {
    return this.rig.views[angle]?.faceLandmarks ?? null;
  }

  public getTurnaroundMorphBank(
    angle: CharacterViewAngle,
    pack: RiggedCharacterPack
  ): FaceBlendshapeBank | null {
    const mesh = pack.skinnedMesh;
    if (!mesh || !mesh.facialProfile || (mesh.headVertexCount ?? 0) <= 0) return null;

    const avail: CharacterViewAngle[] = this.getAvailableAngles().filter((a) => a !== 'back');
    const ordered: CharacterViewAngle[] = (['front', 'threeQuarter', 'side'] as CharacterViewAngle[]).filter(
      (a) => avail.includes(a)
    );
    const idx = ordered.indexOf(angle);
    const prevAng = idx > 0 ? ordered[idx - 1] : null;
    const nextAng = idx >= 0 && idx < ordered.length - 1 ? ordered[idx + 1] : null;

    const curLm = this.rig.views[angle]?.faceLandmarks;
    const prevLm = prevAng ? this.rig.views[prevAng]?.faceLandmarks : undefined;
    const nextLm = nextAng ? this.rig.views[nextAng]?.faceLandmarks : undefined;
    const lmSig = `${this.rigKey}|${angle}|${prevLm ? prevLm.length : 0}|${nextLm ? nextLm.length : 0}`;

    const cached = _packTurnaroundBankCache.get(pack);
    if (cached && cached.sig === lmSig) {
      return cached.bank;
    }

    let prevDelta: Float32Array | undefined;
    let nextDelta: Float32Array | undefined;
    if (curLm && curLm.length >= 24 && prevLm && prevLm.length >= 24) {
      prevDelta = new Float32Array(24);
      for (let i = 0; i < 24; i++) prevDelta[i] = prevLm[i] - curLm[i];
    }
    if (curLm && curLm.length >= 24 && nextLm && nextLm.length >= 24) {
      nextDelta = new Float32Array(24);
      for (let i = 0; i < 24; i++) nextDelta[i] = nextLm[i] - curLm[i];
    }

    const bank = buildFaceBlendshapeBank(mesh, {
      facialProfile: mesh.facialProfile,
      viewAngle: angle,
      anchors: this.rig.views[angle]?.anchors ?? null,
      sideNotchProfile: angle === 'side',
      turnaroundDeltas: prevDelta || nextDelta ? { prev: prevDelta, next: nextDelta } : undefined,
      turnaroundLandmarkCentersUV: curLm && curLm.length >= 24 ? curLm : undefined,
    });
    _packTurnaroundBankCache.set(pack, { sig: lmSig, bank });
    return bank;
  }

  public getCustomMouths(): Partial<Record<CustomMouthKey, CanvasImageSource>> {
    return this.customMouths;
  }

  public getPack(angle: CharacterViewAngle): RiggedCharacterPack | null {
    const slot = this.rig.views[angle];
    const slotKey = getSlotCacheKey(slot);
    if (!slot || !slotKey) return null;

    const existing = this.cache.get(angle);
    if (existing && existing.dataUrl === slotKey) {
      existing.lastUsed = performance.now();
      existing.pack.customMouthBitmaps = this.customMouths as Partial<
        Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
      >;
      syncCustomMouthsIntoAuxAtlas(existing.pack, this.customMouths);
      return existing.pack;
    }

    const bankRec = _sharedPrewarmedBank.get(this.rigKey);
    const bankEntry = bankRec?.angles.get(angle);
    if (bankRec && bankEntry && bankEntry.dataUrl === slotKey) {
      bankRec.lastUsed = performance.now();
      bankEntry.pack.customMouthBitmaps = this.customMouths as Partial<
        Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
      >;
      syncCustomMouthsIntoAuxAtlas(bankEntry.pack, this.customMouths);
      this.put(angle, slotKey, bankEntry.pack);
      return bankEntry.pack;
    }

    // Trigger non-blocking off-main-thread Worker rig construction (`buildRiggedCharacterPackAsync`)
    if (!this.loading.has(angle) && typeof document !== 'undefined') {
      this.loading.add(angle);
      const keySnap = this.rigKey;
      const rigSnap = this.rig;
      const slotSnap = slot;
      const purgeSnap = _cachePurgeEpoch;
      void decodeSlotToCanvasAsync(slotSnap)
        .then((c) => {
          if (!c || this.rigKey !== keySnap || _cachePurgeEpoch !== purgeSnap) {
            zeroCanvasBuffer(c);
            this.loading.delete(angle);
            return;
          }
          const ctx = c.getContext('2d', { willReadFrequently: true });
          if (!ctx) {
            zeroCanvasBuffer(c);
            this.loading.delete(angle);
            return;
          }
          const imgData = ctx.getImageData(0, 0, c.width, c.height);
          const anatomy = analyzeDrawingAnatomyFromPixels(imgData.data, c.width, c.height);
          return buildRiggedCharacterPackAsync(c, anatomy, {
            creatureClass: rigSnap.creatureClass,
            meshOptions: {
              customSlitLines: rigSnap.customSlitLines?.filter(
                (l) => (l.angle ?? 'front') === angle
              ),
              jointOverrides: angle === 'front' ? rigSnap.jointOverrides : undefined,
              weightStrokes: angle === 'front' ? rigSnap.weightStrokes : undefined,
            },
            channelKey: `master-cache:${rigSnap.id}:${angle}`,
          });
        })
        .then((pack) => {
          this.loading.delete(angle);
          if (!pack) return;
          if (this.rigKey !== keySnap || _cachePurgeEpoch !== purgeSnap) {
            if (!isPackStillReferenced(pack)) releaseRiggedCharacterPackCanvases(pack);
            return;
          }
          pack.customMouthBitmaps = this.customMouths as Partial<
            Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
          >;
          syncCustomMouthsIntoAuxAtlas(pack, this.customMouths);
          this.put(angle, slotKey, pack);
        })
        .catch(() => {
          this.loading.delete(angle);
        });
    }

    return null;
  }

  public prewarmAngle(angle: CharacterViewAngle, pack: RiggedCharacterPack, dataUrl: string): void {
    pack.customMouthBitmaps = this.customMouths as Partial<
      Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
    >;
    syncCustomMouthsIntoAuxAtlas(pack, this.customMouths);
    this.put(angle, dataUrl, pack);
    const bank = getOrCreatePrewarmedBankRecord(this.rigId, this.rigKey);
    if (this.customMouthSig) {
      bank.mouthSig = this.customMouthSig;
      bank.mouths = { ...this.customMouths };
    }
    bank.angles.set(angle, { dataUrl, pack, lastUsed: performance.now() });
  }

  public applyPrewarmedMouths(
    mouthSig: string,
    mouths: Partial<Record<CustomMouthKey, CanvasImageSource>>
  ): void {
    this.customMouthSig = mouthSig;
    this.customMouths = { ...mouths };
    for (const entry of this.cache.values()) {
      entry.pack.customMouthBitmaps = this.customMouths as Partial<
        Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
      >;
      syncCustomMouthsIntoAuxAtlas(entry.pack, this.customMouths);
    }
  }

  private put(angle: CharacterViewAngle, dataUrl: string, pack: RiggedCharacterPack): void {
    const prev = this.cache.get(angle);
    this.cache.set(angle, { dataUrl, pack, lastUsed: performance.now() });
    if (prev && prev.pack !== pack && !isPackStillReferenced(prev.pack)) {
      releaseRiggedCharacterPackCanvases(prev.pack);
    }
    this.evictSecondaryIfNeeded();
  }

  private evictSecondaryIfNeeded(): void {
    const secondaries: Array<[CharacterViewAngle, CachedAngleRig]> = [];
    for (const [ang, entry] of this.cache.entries()) {
      if (ang !== 'front') secondaries.push([ang, entry]);
    }
    if (secondaries.length <= this.maxSecondary) return;
    secondaries.sort((a, b) => a[1].lastUsed - b[1].lastUsed);
    while (secondaries.length > this.maxSecondary) {
      const oldest = secondaries.shift();
      if (oldest) {
        this.cache.delete(oldest[0]);
        if (!isPackStillReferenced(oldest[1].pack)) {
          releaseRiggedCharacterPackCanvases(oldest[1].pack);
        }
      }
    }
  }

  public dispose(): void {
    for (const ang of ALL_VIEW_ANGLES) {
      cancelRigChannel(`master-cache:${this.rigId}:${ang}`);
    }
    const entries = Array.from(this.cache.values());
    const mouths = this.customMouths;
    this.cache.clear();
    this.loading.clear();
    this.customMouths = {};
    this.customMouthSig = '';
    this.unregisterSelf(this.rigId);
    for (const entry of entries) {
      if (!isPackStillReferenced(entry.pack)) {
        releaseRiggedCharacterPackCanvases(entry.pack);
      }
    }
    const mouthStillUsed = Array.from(_sharedPrewarmedBank.values()).some((b) =>
      Object.values(b.mouths).some((m) => Object.values(mouths).includes(m))
    );
    if (!mouthStillUsed) {
      for (const m of Object.values(mouths)) {
        if (m && typeof (m as HTMLCanvasElement).width === 'number') {
          zeroCanvasBuffer(m as HTMLCanvasElement);
        }
      }
    }
  }
}

/**
 * Deterministically builds & caches ALL available view angles (`front`, `threeQuarter`, `side`, `back`)
 * and custom mouth sprites BEFORE Frame 0 of video/GIF export begins, eliminating the race condition
 * where Frame 0 rendered `fallbackFrontPack` instead of the requested side/back/3-4 angle.
 */
export async function prewarmMasterRigViewsAsync(
  rig: CharacterMasterRig,
  targetCache?: MasterRigRuntimeCache | null
): Promise<MasterRigRuntimeCache> {
  const cache = targetCache ?? new MasterRigRuntimeCache(rig);
  cache.syncRig(rig);

  const rigKey = computeMasterRigKey(rig);
  const purgeSnap = _cachePurgeEpoch;
  let pending = _inFlightPrewarms.get(rigKey);
  if (!pending) {
    pending = (async () => {
      const bank = getOrCreatePrewarmedBankRecord(rig.id, rigKey);

      const angles = getAvailableRigAngles(rig);
      await Promise.all(
        angles.map(async (angle) => {
          const slot = rig.views[angle];
          const slotKey = getSlotCacheKey(slot);
          if (!slot || !slotKey) return;
          const existing = bank!.angles.get(angle);
          if (existing && existing.dataUrl === slotKey) return;

          const canvas = await decodeSlotToCanvasAsync(slot);
          if (!canvas) return;
          if (_cachePurgeEpoch !== purgeSnap) {
            zeroCanvasBuffer(canvas);
            return;
          }
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) {
            zeroCanvasBuffer(canvas);
            return;
          }
          const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
          const anatomy = analyzeDrawingAnatomyFromPixels(imgData.data, canvas.width, canvas.height);
          const pack = await buildRiggedCharacterPackAsync(canvas, anatomy, {
            creatureClass: rig.creatureClass,
            meshOptions: {
              customSlitLines: rig.customSlitLines?.filter(
                (l) => (l.angle ?? 'front') === angle
              ),
              jointOverrides: angle === 'front' ? rig.jointOverrides : undefined,
              weightStrokes: angle === 'front' ? rig.weightStrokes : undefined,
            },
            channelKey: `master-prewarm:${rig.id}:${angle}`,
          });
          if (_cachePurgeEpoch !== purgeSnap) {
            releaseRiggedCharacterPackCanvases(pack);
            zeroCanvasBuffer(canvas);
            return;
          }
          bank!.angles.set(angle, {
            dataUrl: slotKey,
            pack,
            lastUsed: performance.now(),
          });
        })
      );

      if (_cachePurgeEpoch !== purgeSnap) return;

      const mouthSig = computeMasterMouthSig(rig);
      if (mouthSig && bank.mouthSig !== mouthSig) {
        const refInk = bank.angles.get('front')?.pack.inkColor ?? '#1C1917';
        const decodedMouths = await decodeMouthSpritesAsync(rig, refInk);
        if (_cachePurgeEpoch !== purgeSnap) {
          for (const m of Object.values(decodedMouths)) {
            if (m && typeof (m as HTMLCanvasElement).width === 'number') {
              zeroCanvasBuffer(m as HTMLCanvasElement);
            }
          }
          return;
        }
        bank.mouths = decodedMouths;
        bank.mouthSig = mouthSig;
      }
      for (const entry of bank.angles.values()) {
        entry.pack.customMouthBitmaps = bank.mouths as Partial<
          Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>
        >;
        syncCustomMouthsIntoAuxAtlas(entry.pack, bank.mouths);
      }
    })();

    _inFlightPrewarms.set(rigKey, pending);
    try {
      await pending;
    } finally {
      _inFlightPrewarms.delete(rigKey);
    }
  } else {
    await pending;
  }

  const bank = _sharedPrewarmedBank.get(rigKey);
  if (bank) {
    if (bank.mouthSig) {
      cache.applyPrewarmedMouths(bank.mouthSig, bank.mouths);
    }
    for (const [angle, entry] of bank.angles.entries()) {
      cache.prewarmAngle(angle, entry.pack, entry.dataUrl);
    }
  }
  return cache;
}

// ============================================================================
// REUSABLE OFFSCREEN PREMULTIPLIED BLEND SURFACES & GLOBAL CACHE CLEANUP
// ============================================================================

let _blendCanvasLo: HTMLCanvasElement | null = null;
let _blendCanvasHi: HTMLCanvasElement | null = null;
let _blendCanvasComp: HTMLCanvasElement | null = null;
let _nativePlusSupported: boolean | null = null;

function ensureScratchCanvas(
  existing: HTMLCanvasElement | null,
  w: number,
  h: number
): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } | null {
  if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
    return null;
  }
  const c = existing ?? document.createElement('canvas');
  if (c.width < w) c.width = w;
  if (c.height < h) c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  return { canvas: c, ctx };
}

function probeNativeAdditivePlus(): boolean {
  if (_nativePlusSupported !== null) return _nativePlusSupported;
  if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
    _nativePlusSupported = false;
    return false;
  }
  try {
    const a = document.createElement('canvas');
    const b = document.createElement('canvas');
    const c = document.createElement('canvas');
    a.width = a.height = 1;
    b.width = b.height = 1;
    c.width = c.height = 1;
    const ca = a.getContext('2d');
    const cb = b.getContext('2d');
    const cc = c.getContext('2d', { willReadFrequently: true });
    if (!ca || !cb || !cc) {
      zeroCanvasBuffer(a);
      zeroCanvasBuffer(b);
      zeroCanvasBuffer(c);
      _nativePlusSupported = false;
      return false;
    }
    ca.fillStyle = 'rgba(100, 140, 180, 1)';
    ca.fillRect(0, 0, 1, 1);
    cb.fillStyle = 'rgba(200, 60, 100, 1)';
    cb.fillRect(0, 0, 1, 1);

    cc.clearRect(0, 0, 1, 1);
    cc.globalCompositeOperation = 'source-over';
    cc.globalAlpha = 0.5;
    cc.drawImage(a, 0, 0);
    cc.globalCompositeOperation = 'lighter';
    cc.globalAlpha = 0.5;
    cc.drawImage(b, 0, 0);
    const px = cc.getImageData(0, 0, 1, 1).data;
    zeroCanvasBuffer(a);
    zeroCanvasBuffer(b);
    zeroCanvasBuffer(c);
    // Exact Porter-Duff Plus on premultiplied RGBA yields R=150, G=100, B=140, A=255 (never 191!)
    _nativePlusSupported =
      px[3] >= 253 &&
      Math.abs(px[0] - 150) <= 3 &&
      Math.abs(px[1] - 100) <= 3 &&
      Math.abs(px[2] - 140) <= 3;
  } catch {
    _nativePlusSupported = false;
  }
  return _nativePlusSupported;
}

/**
 * Releases cached `RiggedCharacterPack` pixel buffers, custom mouth bitmaps, worker channels,
 * and shared offscreen blend canvases for `rigId` (or all rigs when `rigId` is omitted).
 */
export function disposeMasterRigRuntimeCache(rigId?: string): void {
  if (rigId) {
    for (const ang of ALL_VIEW_ANGLES) {
      cancelRigChannel(`master-cache:${rigId}:${ang}`);
      cancelRigChannel(`master-prewarm:${rigId}:${ang}`);
    }
    const caches = _activeRuntimeCaches.get(rigId);
    const bankPacks: RiggedCharacterPack[] = [];
    const bankMouths: CanvasImageSource[] = [];
    for (const [key, bank] of Array.from(_sharedPrewarmedBank.entries())) {
      if (bank.rigId === rigId || key.startsWith(`${rigId}|`)) {
        for (const entry of bank.angles.values()) bankPacks.push(entry.pack);
        for (const m of Object.values(bank.mouths)) {
          if (m) bankMouths.push(m);
        }
        _sharedPrewarmedBank.delete(key);
      }
    }
    if (caches) {
      for (const c of Array.from(caches)) {
        c.dispose();
      }
      _activeRuntimeCaches.delete(rigId);
    }
    for (const pack of bankPacks) {
      if (!isPackStillReferenced(pack)) {
        releaseRiggedCharacterPackCanvases(pack);
      }
    }
    for (const m of bankMouths) {
      if (typeof (m as HTMLCanvasElement).width === 'number') {
        zeroCanvasBuffer(m as HTMLCanvasElement);
      }
    }
    return;
  }

  _cachePurgeEpoch += 1;
  for (const key of Array.from(_inFlightPrewarms.keys())) {
    const idPart = key.split('|')[0];
    if (idPart) {
      for (const ang of ALL_VIEW_ANGLES) {
        cancelRigChannel(`master-prewarm:${idPart}:${ang}`);
      }
    }
  }
  _inFlightPrewarms.clear();

  for (const id of Array.from(_activeRuntimeCaches.keys())) {
    disposeMasterRigRuntimeCache(id);
  }
  for (const bank of _sharedPrewarmedBank.values()) {
    for (const entry of bank.angles.values()) {
      releaseRiggedCharacterPackCanvases(entry.pack);
    }
    for (const m of Object.values(bank.mouths)) {
      if (m && typeof (m as HTMLCanvasElement).width === 'number') {
        zeroCanvasBuffer(m as HTMLCanvasElement);
      }
    }
  }
  _sharedPrewarmedBank.clear();
  zeroCanvasBuffer(_blendCanvasLo);
  zeroCanvasBuffer(_blendCanvasHi);
  zeroCanvasBuffer(_blendCanvasComp);
  _blendCanvasLo = null;
  _blendCanvasHi = null;
  _blendCanvasComp = null;
  disposeCharacterIntakeCaches();
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  disposeMasterRigRuntimeCache();
});

export interface Root25DTransform {
  pivotX: number;
  pivotY: number;
  squashX: number;
  skewY: number;
  scaleY: number;
}

/**
 * Applies root 2.5D turnaround foreshortening/alignment (`effectiveSquashX`, `skewY`, `alignScaleY`)
 * directly into `gpuBones` in actor-local space before skinning while keeping `u_bounds.z` unsquashed.
 */
export function applyRoot25DTransformToGpuBones(
  gpuBones: readonly GpuBoneTransform2D[],
  bounds: { x: number; y: number },
  root: Root25DTransform
): void {
  const px = root.pivotX - bounds.x;
  const py = root.pivotY - bounds.y;
  const sx = root.squashX;
  const ky = root.skewY;
  const sy = root.scaleY;
  for (let i = 0; i < gpuBones.length; i++) {
    const b = gpuBones[i] as {
      m00: number;
      m01: number;
      tx: number;
      m10: number;
      m11: number;
      ty: number;
      sx?: number;
      sy?: number;
      pxx?: number;
      pxy?: number;
      pyy?: number;
    };
    const m00 = b.m00;
    const m01 = b.m01;
    const m10 = b.m10;
    const m11 = b.m11;
    b.m00 = sx * m00;
    b.m01 = sx * m01;
    b.m10 = ky * m00 + sy * m10;
    b.m11 = ky * m01 + sy * m11;
    const tx = b.tx;
    const ty = b.ty;
    b.tx = px + (tx - px) * sx;
    b.ty = py + (tx - px) * ky + (ty - py) * sy;
    b.sx = undefined;
    b.sy = undefined;
    b.pxx = undefined;
    b.pxy = undefined;
    b.pyy = undefined;
  }
}

export interface RenderMasterRigOptions {
  boilTick?: number;
  timeSec?: number;
  nightLampPos?: Vec2 | null;
  smearVelX?: number;
  isReflection?: boolean;
  emotion?: FilmEmotionId;
  eyeLeadX?: number;
  ikOverrides?: RiggedIKOverrides | null;
  klausLight?: KlausLightConfig | null;
  forceCpuRaster?: boolean;
  universalAction?: UniversalActionId;
  customMouths?: Partial<Record<CustomMouthKey, CanvasImageSource>>;
  yawDeg: number;
  stepFps?: FacialStepFps;
  lookAtX?: number;
  lookAtY?: number;
  gazeLockMode?: 'free' | 'target-locked';
  voiceFrames?: ReadonlyArray<FacialVoiceFrameSample> | null;
  useGpuFacePipeline?: boolean;
  layerFilter?: 'all' | 'arm_back' | 'body_no_arms' | 'arm_front';
  backArmRegion?: 2 | 3;
}

const _actingStateByKey = new WeakMap<object, FacialActingState>();
const _sharedFacialFrameF32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
const _sharedFacialFrameU32 = new Uint32Array(_sharedFacialFrameF32.buffer);
const _sharedMorphWeightsLo = new Float32Array(FACE_MORPH_CHANNELS);
const _sharedMorphWeightsHi = new Float32Array(FACE_MORPH_CHANNELS);

function transformAnchorPoint(
  pt: Vec2,
  pivotX: number,
  pivotY: number,
  squashX: number,
  skewY: number,
  scaleY = 1
): Vec2 {
  const dx = pt.x - pivotX;
  const dy = pt.y - pivotY;
  return {
    x: pivotX + dx * squashX,
    y: pivotY + dx * skewY + dy * scaleY,
  };
}

function transformLiveAnchors(
  a: CharacterLiveAnchors,
  pivotX: number,
  pivotY: number,
  squashX: number,
  skewY: number,
  scaleY = 1
): CharacterLiveAnchors {
  return {
    neckScreen: transformAnchorPoint(a.neckScreen, pivotX, pivotY, squashX, skewY, scaleY),
    mouthScreen: transformAnchorPoint(a.mouthScreen, pivotX, pivotY, squashX, skewY, scaleY),
    footLeftScreen: transformAnchorPoint(a.footLeftScreen, pivotX, pivotY, squashX, skewY, scaleY),
    footRightScreen: transformAnchorPoint(a.footRightScreen, pivotX, pivotY, squashX, skewY, scaleY),
    headTopScreen: transformAnchorPoint(a.headTopScreen, pivotX, pivotY, squashX, skewY, scaleY),
    handLeftScreen: transformAnchorPoint(a.handLeftScreen, pivotX, pivotY, squashX, skewY, scaleY),
    handRightScreen: transformAnchorPoint(a.handRightScreen, pivotX, pivotY, squashX, skewY, scaleY),
    pelvisScreen: transformAnchorPoint(a.pelvisScreen, pivotX, pivotY, squashX, skewY, scaleY),
  };
}

function blendVec2(a: Vec2, b: Vec2, wA: number, wB: number): Vec2 {
  return { x: a.x * wA + b.x * wB, y: a.y * wA + b.y * wB };
}

function blendLiveAnchors(
  lo: CharacterLiveAnchors,
  hi: CharacterLiveAnchors,
  wLo: number,
  wHi: number
): CharacterLiveAnchors {
  const sum = Math.max(1e-6, wLo + wHi);
  const a = wLo / sum;
  const b = wHi / sum;
  return {
    neckScreen: blendVec2(lo.neckScreen, hi.neckScreen, a, b),
    mouthScreen: blendVec2(lo.mouthScreen, hi.mouthScreen, a, b),
    footLeftScreen: blendVec2(lo.footLeftScreen, hi.footLeftScreen, a, b),
    footRightScreen: blendVec2(lo.footRightScreen, hi.footRightScreen, a, b),
    headTopScreen: blendVec2(lo.headTopScreen, hi.headTopScreen, a, b),
    handLeftScreen: blendVec2(lo.handLeftScreen, hi.handLeftScreen, a, b),
    handRightScreen: blendVec2(lo.handRightScreen, hi.handRightScreen, a, b),
    pelvisScreen: blendVec2(lo.pelvisScreen, hi.pelvisScreen, a, b),
  };
}

/**
 * Renders any 1..4 angle CharacterMasterRig smoothly across full 360° (-180°..+180°):
 * - Single-view rigs use true 2.5D cylindrical depth-map parallax (head/chest/hat turn relief + viewYawRad foreshortening).
 * - Multi-view rigs register 5-line sole/spine anchors symmetrically onto a continuous weighted target anchor
 *   and blend offscreen via premultiplied linear math `(1 - t) * C_lo + t * C_hi` (`alpha = 1.0`, `0%` ghosting, `0.00 px` t=0.5 jump).
 */
export function renderMasterRigCharacter(
  ctx: CanvasRenderingContext2D,
  cache: MasterRigRuntimeCache | null,
  fallbackFrontPack: RiggedCharacterPack,
  pose: ArticulatedCartoonPose,
  bounds: { x: number; y: number; w: number; h: number },
  opts: RenderMasterRigOptions
): { anchors: CharacterLiveAnchors; blend: Resolved25DViewBlend } {
  const available = cache ? cache.getAvailableAngles() : (['front'] as CharacterViewAngle[]);
  const blend = resolve25DViewBlend(opts.yawDeg, available);
  const yawRad = (blend.normalizedYawDeg * Math.PI) / 180;
  const absYaw = Math.abs(blend.normalizedYawDeg);
  const hasFront = available.includes('front');
  const isSingleView25D = available.length <= 1;
  const effectiveCustomMouths =
    opts.customMouths ?? cache?.getCustomMouths() ?? fallbackFrontPack.customMouthBitmaps;

  // Compute order-independent continuous target registration anchor `(targetCenterU, targetSoleV)`
  const hasTwoLayers = Boolean(blend.secondary && blend.secondary.opacity > 0.001);
  const isCrossAngle = Boolean(
    hasTwoLayers && blend.secondary && blend.primary.angle !== blend.secondary.angle
  );
  const crossBlendT = isCrossAngle && blend.secondary ? clamp(blend.secondary.opacity, 0, 1) : 0;
  const priAnchorsRef = cache?.getViewAnchors(blend.primary.angle) ?? null;
  const secAnchorsRef =
    hasTwoLayers && blend.secondary ? cache?.getViewAnchors(blend.secondary.angle) ?? null : null;

  let targetCenterU: number | null = null;
  let targetSoleV: number | null = null;
  let targetSpanV: number | null = null;
  let targetTorsoSpanV: number | null = null;
  if (hasTwoLayers && blend.secondary && priAnchorsRef && secAnchorsRef) {
    const wPri = blend.primary.opacity;
    const wSec = blend.secondary.opacity;
    const priCU = blend.primary.mirrorX ? 1 - priAnchorsRef.centerU : priAnchorsRef.centerU;
    const secCU = blend.secondary.mirrorX ? 1 - secAnchorsRef.centerU : secAnchorsRef.centerU;
    targetCenterU = wPri * priCU + wSec * secCU;
    targetSoleV = wPri * priAnchorsRef.soleV + wSec * secAnchorsRef.soleV;
    const priSpan = Math.max(0.18, priAnchorsRef.soleV - priAnchorsRef.headTopV);
    const secSpan = Math.max(0.18, secAnchorsRef.soleV - secAnchorsRef.headTopV);
    targetSpanV = wPri * priSpan + wSec * secSpan;
    const priTorso = Math.max(0.08, priAnchorsRef.hipV - priAnchorsRef.shoulderV);
    const secTorso = Math.max(0.08, secAnchorsRef.hipV - secAnchorsRef.shoulderV);
    targetTorsoSpanV = wPri * priTorso + wSec * secTorso;
  } else if (priAnchorsRef) {
    targetCenterU = blend.primary.mirrorX ? 1 - priAnchorsRef.centerU : priAnchorsRef.centerU;
    targetSoleV = priAnchorsRef.soleV;
    targetSpanV = Math.max(0.18, priAnchorsRef.soleV - priAnchorsRef.headTopV);
    targetTorsoSpanV = Math.max(0.08, priAnchorsRef.hipV - priAnchorsRef.shoulderV);
  }

  const singleViewChestParallax = isSingleView25D
    ? computeSingleViewChestShoulderParallax(blend.normalizedYawDeg)
    : null;

  // Evaluate shared M=32 facial acting state ONCE per frame across lo & hi (0 double-mouth ghosting!)
  const primaryPack = (cache ? cache.getPack(blend.primary.angle) : null) ?? fallbackFrontPack;
  const secondaryPack =
    hasTwoLayers && blend.secondary
      ? (cache ? cache.getPack(blend.secondary.angle) : null) ?? fallbackFrontPack
      : null;
  const primaryCustomRects = syncCustomMouthsIntoAuxAtlas(primaryPack, effectiveCustomMouths);
  if (secondaryPack && secondaryPack !== primaryPack) {
    syncCustomMouthsIntoAuxAtlas(secondaryPack, effectiveCustomMouths);
  }

  const stateOwner: object = cache ?? fallbackFrontPack;
  let actingState = _actingStateByKey.get(stateOwner);
  if (!actingState) {
    actingState = createFacialActingState();
    _actingStateByKey.set(stateOwner, actingState);
  }

  const sharedProfile = primaryPack.skinnedMesh?.facialProfile ?? null;
  const hasSharedFacialBlock = Boolean(sharedProfile);
  if (sharedProfile && primaryPack.skinnedMesh) {
    const timeSec = opts.timeSec ?? pose.timeSec ?? (opts.boilTick ?? 0) * 0.165;
    evaluateFaceRuntimeStateZeroGC(
      actingState,
      {
        profile: sharedProfile,
        auxAtlas: primaryPack.skinnedMesh.faceAuxAtlas ?? null,
        timeSec,
        stepFps: opts.stepFps,
        emotion: opts.emotion ?? 'neutral',
        viseme: pose.viseme,
        mouthOpen: pose.mouthOpen,
        headYawRad: yawRad,
        lookAtX: opts.lookAtX ?? opts.eyeLeadX ?? 0,
        lookAtY: opts.lookAtY ?? 0,
        gazeLockMode: opts.gazeLockMode ?? 'free',
        hasMirror: blend.primary.mirrorX,
        actorSquashY: pose.squashY,
        voiceFrames: opts.voiceFrames ?? null,
        customMouthAtlasRects: primaryCustomRects,
        viewCorrPrev: 0,
        viewCorrNext: crossBlendT,
      },
      _sharedFacialFrameF32,
      _sharedFacialFrameU32
    );
    for (let m = 0; m < 30; m++) {
      _sharedMorphWeightsLo[m] = _sharedFacialFrameF32[m];
      _sharedMorphWeightsHi[m] = _sharedFacialFrameF32[m];
    }
  } else {
    _sharedMorphWeightsLo.fill(0);
    _sharedMorphWeightsHi.fill(0);
  }
  // Turnaround facial alignment weights across [12.6..32.4°], [35..55°], [57.6..77.4°]
  _sharedMorphWeightsLo[30] = 0;
  _sharedMorphWeightsLo[31] = isCrossAngle ? crossBlendT : 0;
  _sharedMorphWeightsHi[30] = isCrossAngle ? 1 - crossBlendT : 0;
  _sharedMorphWeightsHi[31] = 0;

  const drawSingleLayer = (
    targetCtx: CanvasRenderingContext2D,
    layer: ViewBlendLayer,
    offsetX: number,
    offsetY: number,
    applyLayerAlpha: boolean,
    isSecondaryLayer: boolean
  ): CharacterLiveAnchors => {
    const pack =
      (isSecondaryLayer ? secondaryPack : primaryPack) ??
      (cache ? cache.getPack(layer.angle) : null) ??
      fallbackFrontPack;
    const facing: 1 | -1 = layer.mirrorX ? -1 : 1;
    const hideFrontFace = layer.angle === 'back' || (isSingleView25D && blend.isBackFacing);

    const syntheticHeadTurn = isSingleView25D
      ? clamp(pose.headTurnX + Math.sin(yawRad) * 0.92, -1, 1)
      : clamp(pose.headTurnX + blend.lightShiftX * 0.28, -1, 1);

    const canonicalDeg = canonicalAbsDegForAngle(layer.angle);
    const signYaw = blend.normalizedYawDeg < 0 ? -1 : 1;
    const residualYawDeg = isSingleView25D
      ? blend.normalizedYawDeg
      : (Math.abs(blend.normalizedYawDeg) - canonicalDeg) * signYaw;
    const internalViewYawRad = isSingleView25D
      ? yawRad
      : (residualYawDeg * Math.PI) / 180;

    const layerPose: ArticulatedCartoonPose = {
      ...pose,
      facing,
      headTurnX: syntheticHeadTurn,
      viewYawRad: internalViewYawRad,
      chestCounterRad: singleViewChestParallax
        ? clamp(pose.chestCounterRad + singleViewChestParallax.chestCounterRad, -0.35, 0.35)
        : pose.chestCounterRad,
      shoulderShrugL: singleViewChestParallax
        ? (pose.shoulderShrugL ?? 0) + singleViewChestParallax.shoulderShrugL * facing
        : pose.shoulderShrugL,
      shoulderShrugR: singleViewChestParallax
        ? (pose.shoulderShrugR ?? 0) + singleViewChestParallax.shoulderShrugR * facing
        : pose.shoulderShrugR,
      mouthOpen: hideFrontFace ? 0 : pose.mouthOpen,
      viseme: hideFrontFace ? 'closed' : pose.viseme,
    };

    const baseLight: KlausLightConfig = opts.klausLight ?? {
      lx: -0.34,
      ly: -0.58,
      rimR: 0.99,
      rimG: 0.96,
      rimB: 0.88,
      rimStrength: 0.24,
      shadowR: 0.16,
      shadowG: 0.14,
      shadowB: 0.18,
      shadowStrength: 0.18,
    };
    const shiftedLight: KlausLightConfig = {
      ...baseLight,
      lx: clamp(baseLight.lx + blend.lightShiftX * 0.55, -0.96, 0.96),
    };

    let regDx = 0;
    let regDy = 0;
    let alignScaleX = 1;
    let alignScaleY = 1;
    let pivotU = 0.5;
    let pivotV = 1.0;
    const blendWeight =
      hasTwoLayers && blend.secondary
        ? Math.min(blend.primary.opacity, blend.secondary.opacity) * 2
        : 0;
    const alignBlend = smoothstep(0, 0.25, blendWeight);
    if (
      cache &&
      targetCenterU !== null &&
      targetSoleV !== null &&
      targetSpanV !== null &&
      targetTorsoSpanV !== null
    ) {
      const layerAnch = cache.getViewAnchors(layer.angle);
      if (layerAnch) {
        const align = computeMultiViewLayerAlignment(
          layerAnch,
          targetCenterU,
          targetSoleV,
          targetSpanV,
          targetTorsoSpanV,
          layer.mirrorX,
          bounds.w,
          bounds.h
        );
        regDx = align.regDx;
        regDy = align.regDy;
        alignScaleX = 1 + (align.scaleX - 1) * alignBlend;
        alignScaleY = 1 + (align.scaleY - 1) * alignBlend;
        pivotU = align.pivotU;
        pivotV = align.pivotV;
      }
    }

    const effectiveSquashX =
      (isSingleView25D
        ? clamp(0.86 + 0.14 * Math.abs(Math.cos(yawRad)), 0.86, 1.0)
        : layer.squashX) * alignScaleX;
    const depthReliefShiftPx =
      isSingleView25D && singleViewChestParallax
        ? ((projectSingleView25DDepthUV(0.5, 0.5, 0.32, blend.normalizedYawDeg).u - 0.5) * 0.65 +
            singleViewChestParallax.chestDepthShiftU * 0.35) *
          bounds.w
        : 0;

    const worldPivotX = bounds.x + bounds.w * pivotU;
    const worldPivotY = bounds.y + bounds.h * pivotV;
    const localPivotX = worldPivotX - offsetX;
    const localPivotY = worldPivotY - offsetY;
    const slotRefScale = cache?.getViewRefScaleRatio?.(layer.angle) ?? 1;
    const safeRefScale =
      typeof slotRefScale === 'number' && Number.isFinite(slotRefScale) && slotRefScale > 0
        ? slotRefScale
        : 1;
    const layerBounds = {
      x: bounds.x - offsetX + regDx + depthReliefShiftPx,
      y: bounds.y - offsetY + regDy,
      w: bounds.w * safeRefScale,
      h: bounds.h,
    };

    const innerYawDeg = pack.creatureClass === 'humanoid' ? residualYawDeg : 0;
    const hasConformingMesh = Boolean(
      (pack.useMultiPart && pack.skinnedMesh) ||
        (!pack.useMultiPart &&
          pack.skinnedMesh &&
          pack.skinnedMesh.creatureClass &&
          pack.skinnedMesh.creatureClass !== 'humanoid' &&
          pack.skinnedMesh.bones.length >= 6) ||
        (!pack.useMultiPart && pack.silhouetteMesh)
    );
    const rootTransform: Root25DTransform = {
      pivotX: localPivotX,
      pivotY: localPivotY,
      squashX: effectiveSquashX,
      skewY: layer.skewY,
      scaleY: alignScaleY,
    };

    const safeInvSqX = Math.max(0.1, effectiveSquashX);
    const safeInvScY = Math.max(0.1, alignScaleY);
    const invIkPoint = (pt: Vec2 | null | undefined): Vec2 | null | undefined => {
      if (!pt) return pt;
      const dx = pt.x - worldPivotX;
      const dy = pt.y - worldPivotY;
      const lx = dx / safeInvSqX;
      const ly = (dy - lx * layer.skewY) / safeInvScY;
      return {
        x: localPivotX + lx,
        y: localPivotY + ly,
      };
    };
    const invIkDelta = (d: Vec2 | null | undefined): Vec2 | null | undefined => {
      if (!d) return d;
      const dx = d.x / safeInvSqX;
      const dy = (d.y - dx * layer.skewY) / safeInvScY;
      return { x: dx, y: dy };
    };
    const invIkOverrides: RiggedIKOverrides | null | undefined = opts.ikOverrides
      ? {
          handLeft: invIkPoint(opts.ikOverrides.handLeft),
          handRight: invIkPoint(opts.ikOverrides.handRight),
          footLeft: invIkPoint(opts.ikOverrides.footLeft),
          footRight: invIkPoint(opts.ikOverrides.footRight),
          headOffset: invIkDelta(opts.ikOverrides.headOffset),
        }
      : opts.ikOverrides;

    const layerMorphWeights = isSecondaryLayer ? _sharedMorphWeightsHi : _sharedMorphWeightsLo;
    const viewCorrPrev = layerMorphWeights[30];
    const viewCorrNext = layerMorphWeights[31];
    const useSingleViewWrap = isSingleView25D || (!hasFront && absYaw >= 6);
    const psiEffRad = useSingleViewWrap ? clamp(internalViewYawRad * 0.45, -0.52, 0.52) : 0;
    const layerMorphBank = cache?.getTurnaroundMorphBank?.(layer.angle, pack) ?? null;

    targetCtx.save();
    if (applyLayerAlpha) {
      targetCtx.globalAlpha *= layer.opacity;
    }
    if (!hasConformingMesh) {
      targetCtx.translate(localPivotX, localPivotY);
      targetCtx.transform(effectiveSquashX, layer.skewY, 0, alignScaleY, 0, 0);
      targetCtx.translate(-localPivotX, -localPivotY);
    }

    type ExtendedRenderOpts = NonNullable<Parameters<typeof renderMultiLayerRiggedCharacter>[4]> & {
      rootTransform?: Root25DTransform;
      morphWeights?: Float32Array;
      faceRuntimeBlock?: Float32Array;
      viewCorrPrev?: number;
      viewCorrNext?: number;
      hasSingleViewWrap?: boolean;
      psiEffRad?: number;
      customMouthAtlasRects?: Partial<Record<CustomMouthKey, Float32Array>> | null;
    };

    const renderOpts: ExtendedRenderOpts = {
      boilTick: opts.boilTick,
      timeSec: opts.timeSec,
      nightLampPos: opts.nightLampPos
        ? { x: opts.nightLampPos.x - offsetX, y: opts.nightLampPos.y - offsetY }
        : opts.nightLampPos,
      smearVelX: opts.smearVelX,
      isReflection: opts.isReflection,
      emotion: hideFrontFace ? 'neutral' : opts.emotion,
      eyeLeadX: opts.eyeLeadX,
      ikOverrides: invIkOverrides,
      klausLight: shiftedLight,
      forceCpuRaster: opts.forceCpuRaster,
      universalAction: opts.universalAction,
      customMouths: effectiveCustomMouths,
      suppressCheekBlush: true,
      yawDeg: innerYawDeg,
      useGpuFacePipeline: opts.useGpuFacePipeline ?? hasConformingMesh,
      hasGpuFaceMorphs: Boolean(layerMorphBank && layerMorphBank.headVertexCount > 0),
      faceMorphBank: layerMorphBank,
      facialActingState: actingState,
      rootTransform: hasConformingMesh ? rootTransform : undefined,
      morphWeights: layerMorphWeights,
      faceRuntimeBlock: hasSharedFacialBlock ? _sharedFacialFrameF32 : undefined,
      viewCorrPrev,
      viewCorrNext,
      hasSingleViewWrap: useSingleViewWrap,
      psiEffRad,
      customMouthAtlasRects: _packCustomMouthAuxState.get(pack)?.rects ?? primaryCustomRects,
      layerFilter: opts.layerFilter,
      backArmRegion: opts.backArmRegion,
    };

    const rawAnchors = renderMultiLayerRiggedCharacter(targetCtx, pack, layerPose, layerBounds, renderOpts);

    targetCtx.restore();

    const shiftedRaw: CharacterLiveAnchors = {
      neckScreen: { x: rawAnchors.neckScreen.x + offsetX, y: rawAnchors.neckScreen.y + offsetY },
      mouthScreen: { x: rawAnchors.mouthScreen.x + offsetX, y: rawAnchors.mouthScreen.y + offsetY },
      footLeftScreen: { x: rawAnchors.footLeftScreen.x + offsetX, y: rawAnchors.footLeftScreen.y + offsetY },
      footRightScreen: { x: rawAnchors.footRightScreen.x + offsetX, y: rawAnchors.footRightScreen.y + offsetY },
      headTopScreen: { x: rawAnchors.headTopScreen.x + offsetX, y: rawAnchors.headTopScreen.y + offsetY },
      handLeftScreen: { x: rawAnchors.handLeftScreen.x + offsetX, y: rawAnchors.handLeftScreen.y + offsetY },
      handRightScreen: { x: rawAnchors.handRightScreen.x + offsetX, y: rawAnchors.handRightScreen.y + offsetY },
      pelvisScreen: { x: rawAnchors.pelvisScreen.x + offsetX, y: rawAnchors.pelvisScreen.y + offsetY },
    };
    return transformLiveAnchors(shiftedRaw, worldPivotX, worldPivotY, effectiveSquashX, layer.skewY, alignScaleY);
  };

  if (!hasTwoLayers || !blend.secondary) {
    const anchors = drawSingleLayer(ctx, blend.primary, 0, 0, true, false);
    return { anchors, blend };
  }

  // Dynamic WebGL FBO / scratch ROI around character bounds (no 2048px clamp!)
  const safeBoundsW = Number.isFinite(bounds.w) ? Math.max(1, bounds.w) : 256;
  const safeBoundsH = Number.isFinite(bounds.h) ? Math.max(1, bounds.h) : 256;
  const marginX = Math.max(48, Math.ceil(safeBoundsW * 0.45));
  const marginY = Math.max(48, Math.ceil(safeBoundsH * 0.35));
  const roiX = Math.floor((Number.isFinite(bounds.x) ? bounds.x : 0) - marginX);
  const roiY = Math.floor((Number.isFinite(bounds.y) ? bounds.y : 0) - marginY);
  const roiW = Math.max(32, Math.ceil(safeBoundsW + marginX * 2));
  const roiH = Math.max(32, Math.ceil(safeBoundsH + marginY * 2));

  const loSurf = ensureScratchCanvas(_blendCanvasLo, roiW, roiH);
  const hiSurf = ensureScratchCanvas(_blendCanvasHi, roiW, roiH);
  const compSurf = ensureScratchCanvas(_blendCanvasComp, roiW, roiH);

  if (loSurf && hiSurf && compSurf && typeof ctx.drawImage === 'function') {
    _blendCanvasLo = loSurf.canvas;
    _blendCanvasHi = hiSurf.canvas;
    _blendCanvasComp = compSurf.canvas;

    loSurf.ctx.clearRect(0, 0, roiW, roiH);
    hiSurf.ctx.clearRect(0, 0, roiW, roiH);
    compSurf.ctx.clearRect(0, 0, roiW, roiH);

    // Render both layers at FULL alpha = 1.0 into isolated scratch buffers
    const loAnchors = drawSingleLayer(loSurf.ctx, blend.primary, roiX, roiY, false, false);
    const hiAnchors = drawSingleLayer(hiSurf.ctx, blend.secondary, roiX, roiY, false, true);

    const wLo = blend.primary.opacity;
    const wHi = blend.secondary.opacity;

    if (probeNativeAdditivePlus()) {
      // Exact GPU premultiplied linear blend: (1 - t) * Lo + t * Hi on transparent scratch surface
      compSurf.ctx.save();
      compSurf.ctx.globalCompositeOperation = 'source-over';
      compSurf.ctx.globalAlpha = wLo;
      compSurf.ctx.drawImage(loSurf.canvas, 0, 0, roiW, roiH, 0, 0, roiW, roiH);
      compSurf.ctx.globalCompositeOperation = 'lighter';
      compSurf.ctx.globalAlpha = wHi;
      compSurf.ctx.drawImage(hiSurf.canvas, 0, 0, roiW, roiH, 0, 0, roiW, roiH);
      compSurf.ctx.restore();
    } else {
      // Exact premultiplied RGBA software compositor for headless/mock canvas environments
      const loImg = loSurf.ctx.getImageData(0, 0, roiW, roiH);
      const hiImg = hiSurf.ctx.getImageData(0, 0, roiW, roiH);
      const outImg = compSurf.ctx.createImageData(roiW, roiH);
      blendPremultipliedLinearRGBA(loImg.data, hiImg.data, outImg.data, wLo, wHi, roiW * roiH);
      compSurf.ctx.putImageData(outImg, 0, 0);
    }

    // Single `source-over` blit onto destination scene preserves `alpha = 1.0` in opaque interior (0% ghosting!)
    ctx.drawImage(compSurf.canvas, 0, 0, roiW, roiH, roiX, roiY, roiW, roiH);

    const anchors = blendLiveAnchors(loAnchors, hiAnchors, wLo, wHi);
    return { anchors, blend };
  }

  // Headless spy-only fallback when no DOM/Canvas pixel buffer exists
  const loAnchors = drawSingleLayer(ctx, blend.primary, 0, 0, true, false);
  const hiAnchors = drawSingleLayer(ctx, blend.secondary, 0, 0, true, true);
  return {
    anchors: blendLiveAnchors(loAnchors, hiAnchors, blend.primary.opacity, blend.secondary.opacity),
    blend,
  };
}

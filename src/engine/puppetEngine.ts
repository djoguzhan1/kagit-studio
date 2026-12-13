import type {
  AudioTrackData,
  EasingType,
  PartTransform,
  PuppetKeyframe,
  PuppetPart,
  PuppetRig,
} from '../types/studio';
import {
  canvasToPngBlob,
  makeId,
  withBitmapLeaseScope,
  withTransientBlobLease,
  type TransientBlobLeaseContext,
} from './db';
import { localizePinOrPartLabel, type StudioLocale } from '../i18n/translations';
import { getVoiceEffectRate, rmsToMouthViseme, type MouthViseme } from './audioEngine';
import {
  analyzeDrawingAnatomyFromPixels,
  type PrestonBlairViseme,
} from './cartoonMotionEngine';
import { dispatchLegacyPuppetMouthActing } from './facialActingEngine';
import { getOrBuildCachedRigPack } from './characterIntakeEngine';
import { unwrapAngleNear } from './renderParitySpec';
import type { LimbPartId, RiggedCharacterPack } from './skeletonSkinEngine';
import type { ConformingSkinnedMesh, UniversalCreatureClass } from './conformingMeshEngine';

export const IDENTITY_TRANSFORM: PartTransform = {
  dx: 0,
  dy: 0,
  rotation: 0,
  scaleX: 1,
  scaleY: 1,
};

/**
 * Pure bone-hierarchy cycle detector: returns true if setting `childId.parentId = candidateParentId`
 * would form a self-loop or cycle (A -> B -> A or deeper A -> B -> C -> A).
 */
export function wouldCreateBoneCycle(
  parts: PuppetPart[],
  childId: string,
  candidateParentId: string | null
): boolean {
  if (!candidateParentId) return false;
  if (candidateParentId === childId) return true;
  const byId = new Map(parts.map((p) => [p.id, p]));
  const visited = new Set<string>([childId]);
  let cur: string | null = candidateParentId;
  while (cur) {
    if (visited.has(cur)) return true;
    visited.add(cur);
    cur = byId.get(cur)?.parentId ?? null;
  }
  return false;
}

export type RigPresetId = 'breathe' | 'bounce' | 'wave' | 'walk' | 'dance';

export interface WorldBoneGeometry {
  partId: string;
  pivotX: number;
  pivotY: number;
  parentPivotX: number | null;
  parentPivotY: number | null;
  rotHandleX: number;
  rotHandleY: number;
  scaleHandleX: number;
  scaleHandleY: number;
  centerX: number;
  centerY: number;
  radius: number;
  worldRotationRad: number;
}

export interface RenderPuppetFrameOptions {
  audio?: AudioTrackData | null;
  selectedPartId?: string | null;
  showSkeleton?: boolean;
  paperColor?: string;
  partBitmaps?: ReadonlyMap<string, CanvasImageSource>;
  customMouths?: Partial<Record<'closed' | 'A' | 'E' | 'O' | 'U' | 'smile', CanvasImageSource>>;
  maskUnderlayColor?: string;
  hasDrawnMouth?: boolean;
  anatomy?: { mouthX?: number; mouthY?: number; mouthScale?: number } | null;
}

const _headAnatomyMouthCache = new WeakMap<object, { mouthX: number; mouthY: number }>();

function resolvePuppetHeadMouthAnchor(
  bmp: CanvasImageSource,
  isSinglePart: boolean,
  override?: { mouthX?: number; mouthY?: number } | null
): { mouthX: number; mouthY: number } {
  if (
    override &&
    Number.isFinite(override.mouthX) &&
    Number.isFinite(override.mouthY)
  ) {
    return { mouthX: override.mouthX!, mouthY: override.mouthY! };
  }
  const defaultRel = { mouthX: 0.5, mouthY: isSinglePart ? 0.24 : 0.72 };
  if (!isSinglePart) {
    return defaultRel;
  }
  if (typeof bmp === 'object' && bmp !== null) {
    const cached = _headAnatomyMouthCache.get(bmp);
    if (cached) return cached;
  }
  const maybeCanvas = bmp as {
    width?: number;
    height?: number;
    getContext?: (id: '2d') => CanvasRenderingContext2D | null;
  };
  if (
    typeof maybeCanvas.getContext === 'function' &&
    typeof maybeCanvas.width === 'number' &&
    typeof maybeCanvas.height === 'number' &&
    maybeCanvas.width >= 8 &&
    maybeCanvas.height >= 8
  ) {
    try {
      const sctx = maybeCanvas.getContext('2d');
      if (sctx && typeof sctx.getImageData === 'function') {
        const img = sctx.getImageData(0, 0, maybeCanvas.width, maybeCanvas.height);
        const anat = analyzeDrawingAnatomyFromPixels(img.data, maybeCanvas.width, maybeCanvas.height);
        const res = { mouthX: anat.mouthX, mouthY: anat.mouthY };
        if (typeof bmp === 'object' && bmp !== null) {
          _headAnatomyMouthCache.set(bmp, res);
        }
        return res;
      }
    } catch {
      // ignore tainted/headless canvas read failure
    }
  }
  return defaultRel;
}

const _headMouthCache = new WeakMap<
  object,
  Map<string, { maskUnderlayColor: string; hasDrawnMouth: boolean }>
>();

function samplePuppetHeadMouthAppearance(
  bmp: CanvasImageSource,
  relX: number,
  relY: number,
  fallbackColor: string
): { maskUnderlayColor: string; hasDrawnMouth: boolean } {
  const key = `${relX.toFixed(2)},${relY.toFixed(2)}`;
  if (typeof bmp === 'object' && bmp !== null) {
    const perBmp = _headMouthCache.get(bmp);
    const hit = perBmp?.get(key);
    if (hit) return hit;
  }
  const fallback = { maskUnderlayColor: fallbackColor || '#FAF3E4', hasDrawnMouth: false };
  if (typeof document === 'undefined') return fallback;

  const dim = bmp as {
    width?: number;
    height?: number;
    naturalWidth?: number;
    naturalHeight?: number;
  };
  const bw = dim.naturalWidth ?? dim.width ?? 0;
  const bh = dim.naturalHeight ?? dim.height ?? 0;
  if (bw < 4 || bh < 4) return fallback;

  const cw = 32;
  const ch = 24;
  const sx = Math.max(0, Math.min(bw - 1, Math.floor((relX - 0.14) * bw)));
  const sy = Math.max(0, Math.min(bh - 1, Math.floor((relY - 0.10) * bh)));
  const sw = Math.max(1, Math.min(bw - sx, Math.ceil(bw * 0.28)));
  const sh = Math.max(1, Math.min(bh - sy, Math.ceil(bh * 0.20)));

  const c = document.createElement('canvas');
  c.width = cw;
  c.height = ch;
  try {
    const sctx = c.getContext('2d', { willReadFrequently: true });
    if (!sctx) return fallback;
    sctx.clearRect(0, 0, cw, ch);
    sctx.drawImage(bmp, sx, sy, sw, sh, 0, 0, cw, ch);
    const data = sctx.getImageData(0, 0, cw, ch).data;

    let sr = 0;
    let sg = 0;
    let sb = 0;
    let skinCnt = 0;
    let mouthDark = 0;
    let mouthTotal = 0;

    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const o = (y * cw + x) * 4;
        const a = data[o + 3];
        if (a < 180) continue;
        const lum = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
        if (lum > 105) {
          sr += data[o];
          sg += data[o + 1];
          sb += data[o + 2];
          skinCnt++;
        }
        if (x >= 6 && x <= 25 && y >= 6 && y <= 17) {
          mouthTotal++;
          if (lum < 95) mouthDark++;
        }
      }
    }

    const res = {
      maskUnderlayColor:
        skinCnt > 0
          ? `rgb(${Math.round(sr / skinCnt)}, ${Math.round(sg / skinCnt)}, ${Math.round(sb / skinCnt)})`
          : fallback.maskUnderlayColor,
      hasDrawnMouth: mouthTotal > 12 && (mouthDark / mouthTotal >= 0.10 || mouthDark >= 4),
    };
    if (typeof bmp === 'object' && bmp !== null && (skinCnt > 0 || mouthDark > 0)) {
      let perBmp = _headMouthCache.get(bmp);
      if (!perBmp) {
        perBmp = new Map();
        _headMouthCache.set(bmp, perBmp);
      }
      perBmp.set(key, res);
    }
    return res;
  } catch {
    return fallback;
  } finally {
    c.width = 0;
    c.height = 0;
  }
}

export function applyEasing(t: number, easing: EasingType): number {
  const c = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  switch (easing) {
    case 'step':
      return c < 1 ? 0 : 1;
    case 'easeInOut':
      return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
    case 'bounce': {
      const n1 = 7.5625;
      const d1 = 2.75;
      if (c < 1 / d1) return n1 * c * c;
      if (c < 2 / d1) {
        const x = c - 1.5 / d1;
        return n1 * x * x + 0.75;
      }
      if (c < 2.5 / d1) {
        const x = c - 2.25 / d1;
        return n1 * x * x + 0.9375;
      }
      const x = c - 2.625 / d1;
      return n1 * x * x + 0.984375;
    }
    case 'elastic': {
      if (c === 0 || c === 1) return c;
      const c4 = (2 * Math.PI) / 3;
      return Math.pow(2, -10 * c) * Math.sin((c * 10 - 0.75) * c4) + 1;
    }
    case 'linear':
    default:
      return c;
  }
}

export function interpolateRigTransforms(
  rig: PuppetRig,
  frameIndex: number
): Record<string, PartTransform> {
  const sorted = [...rig.keyframes].sort((a, b) => a.frame - b.frame);
  if (sorted.length === 0) return {};
  if (frameIndex <= sorted[0].frame) return { ...sorted[0].transforms };
  if (frameIndex >= sorted[sorted.length - 1].frame) {
    return { ...sorted[sorted.length - 1].transforms };
  }

  let prev: PuppetKeyframe = sorted[0];
  let next: PuppetKeyframe = sorted[1];
  for (let i = 0; i < sorted.length - 1; i++) {
    if (frameIndex >= sorted[i].frame && frameIndex <= sorted[i + 1].frame) {
      prev = sorted[i];
      next = sorted[i + 1];
      break;
    }
  }

  const span = next.frame - prev.frame;
  const rawT = span > 0 ? (frameIndex - prev.frame) / span : 0;
  const eased = applyEasing(rawT, prev.easing);

  const out: Record<string, PartTransform> = {};
  const degToRad = Math.PI / 180;
  const radToDeg = 180 / Math.PI;
  for (const part of rig.parts) {
    const a = prev.transforms[part.id] ?? IDENTITY_TRANSFORM;
    const b = next.transforms[part.id] ?? IDENTITY_TRANSFORM;
    const aRotRad = (Number.isFinite(a.rotation) ? a.rotation : 0) * degToRad;
    const bRotRadRaw = (Number.isFinite(b.rotation) ? b.rotation : 0) * degToRad;
    const bRotUnwrapped = unwrapAngleNear(bRotRadRaw, aRotRad);
    const interpRotDeg = (aRotRad + (bRotUnwrapped - aRotRad) * eased) * radToDeg;

    out[part.id] = {
      dx: a.dx + (b.dx - a.dx) * eased,
      dy: a.dy + (b.dy - a.dy) * eased,
      rotation: interpRotDeg,
      scaleX: a.scaleX + (b.scaleX - a.scaleX) * eased,
      scaleY: a.scaleY + (b.scaleY - a.scaleY) * eased,
    };
  }
  return out;
}

/** 2D affine matrix [a, b, c, d, e, f] for pure world-space FK bone math */
export type Mat2D = [number, number, number, number, number, number];

export interface MatchedRigParts {
  root: PuppetPart | undefined;
  head: PuppetPart | undefined;
  armR: PuppetPart | undefined;
  armL: PuppetPart | undefined;
  legR: PuppetPart | undefined;
  legL: PuppetPart | undefined;
  tail: PuppetPart | undefined;
}

function resolveAnatomicalPartsFromList(parts: readonly PuppetPart[]): MatchedRigParts {
  const root = parts.find((p) => p.parentId === null) ?? parts[0];
  const rootId = root?.id;
  const armR = parts.find(
    (p) =>
      p.id !== rootId &&
      /(?:sağ\s*kol|kol\s*sağ|right\s*arm|ön\s*sağ|front\s*right|sağ\s*kanat|right\s*wing|^sağ$|^right$)/i.test(
        p.name
      )
  );
  const armL = parts.find(
    (p) =>
      p.id !== rootId &&
      p.id !== armR?.id &&
      /(?:sol\s*kol|kol\s*sol|left\s*arm|ön\s*sol|front\s*left|sol\s*kanat|left\s*wing|^sol$|^left$)/i.test(
        p.name
      )
  );
  const legL = parts.find(
    (p) =>
      p.id !== rootId &&
      /(?:sol\s*bacak|bacak\s*sol|left\s*leg|arka\s*sol|back\s*left|sol\s*ayak|left\s*foot)/i.test(
        p.name
      )
  );
  const legR = parts.find(
    (p) =>
      p.id !== rootId &&
      p.id !== legL?.id &&
      /(?:sağ\s*bacak|bacak\s*sağ|right\s*leg|arka\s*sağ|back\s*right|sağ\s*ayak|right\s*foot)/i.test(
        p.name
      )
  );
  const head = parts.find(
    (p) =>
      p.id !== rootId &&
      /(?:^|(?<!\p{L}))(?:baş|kafa|head|üst|top)(?:$|(?=\P{L}))/iu.test(p.name)
  );
  const tail = parts.find((p) => p.id !== rootId && /kuyruk|tail/i.test(p.name));
  return { root, head, armR, armL, legR, legL, tail };
}

export function resolveRigAnatomicalParts(rig: PuppetRig): MatchedRigParts {
  return resolveAnatomicalPartsFromList(rig.parts);
}

export function sortPuppetPartsForDraw(
  parts: readonly PuppetPart[],
  worldMats: ReadonlyMap<string, Mat2D>,
  baseMat: Mat2D
): PuppetPart[] {
  if (parts.length <= 1) return [...parts];

  const matDet = (m: Mat2D): number => m[0] * m[3] - m[1] * m[2];
  const { root, armL, armR, legL, legR } = resolveAnatomicalPartsFromList(parts);
  const rootMat = root ? (worldMats.get(root.id) ?? baseMat) : baseMat;
  const isRootMirrored = matDet(rootMat) < 0;

  const orderIndex = new Map<string, number>();
  const sortKey = new Map<string, { z: number; tie: number }>();
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    orderIndex.set(p.id, i);
    sortKey.set(p.id, { z: p.zIndex, tie: i });
  }

  if (armL && armR) {
    const detL = matDet(worldMats.get(armL.id) ?? baseMat);
    const detR = matDet(worldMats.get(armR.id) ?? baseMat);
    if (isRootMirrored || (detL < 0 && detR < 0)) {
      sortKey.set(armL.id, { z: armR.zIndex, tie: orderIndex.get(armR.id)! });
      sortKey.set(armR.id, { z: armL.zIndex, tie: orderIndex.get(armL.id)! });
    }
  }

  if (legL && legR) {
    const detL = matDet(worldMats.get(legL.id) ?? baseMat);
    const detR = matDet(worldMats.get(legR.id) ?? baseMat);
    if (isRootMirrored || (detL < 0 && detR < 0)) {
      sortKey.set(legL.id, { z: legR.zIndex, tie: orderIndex.get(legR.id)! });
      sortKey.set(legR.id, { z: legL.zIndex, tie: orderIndex.get(legL.id)! });
    }
  }

  return [...parts].sort((a, b) => {
    const ka = sortKey.get(a.id)!;
    const kb = sortKey.get(b.id)!;
    if (ka.z !== kb.z) return ka.z - kb.z;
    return ka.tie - kb.tie;
  });
}

function mulMat(m1: Mat2D, m2: Mat2D): Mat2D {
  return [
    m1[0] * m2[0] + m1[2] * m2[1],
    m1[1] * m2[0] + m1[3] * m2[1],
    m1[0] * m2[2] + m1[2] * m2[3],
    m1[1] * m2[2] + m1[3] * m2[3],
    m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
    m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
  ];
}

function applyMat(m: Mat2D, x: number, y: number): { x: number; y: number } {
  return { x: m[0] * x + m[2] * y + m[4], y: m[1] * x + m[3] * y + m[5] };
}

function resolveSafePuppetViewport(
  rig: PuppetRig,
  canvasW: number,
  canvasH: number
): { fitScale: number; offsetX: number; offsetY: number } {
  const safeCanvasW = Number.isFinite(canvasW) && canvasW > 0 ? canvasW : 512;
  const safeCanvasH = Number.isFinite(canvasH) && canvasH > 0 ? canvasH : 512;
  const hasValidSrc =
    Number.isFinite(rig.sourceW) &&
    rig.sourceW > 0 &&
    Number.isFinite(rig.sourceH) &&
    rig.sourceH > 0;
  if (!hasValidSrc) {
    return { fitScale: 1, offsetX: 0, offsetY: 0 };
  }
  const rawFit = Math.min((safeCanvasW * 0.86) / rig.sourceW, (safeCanvasH * 0.86) / rig.sourceH);
  const fitScale = Number.isFinite(rawFit) && rawFit > 0 ? rawFit : 1;
  const offsetX = (safeCanvasW - rig.sourceW * fitScale) * 0.5;
  const offsetY = (safeCanvasH - rig.sourceH * fitScale) * 0.5;
  return { fitScale, offsetX, offsetY };
}

/**
 * Computes shear-free child world matrix via Polar Orthogonal Scale Compensation:
 * - Child pivot `P_world = parentMat * (pivot + tr.d)` stays 0.000 px welded onto the squashed parent socket!
 * - Parent's anisotropic squash `(scaleX != scaleY)` is polar-decomposed into pure orthogonal rotation
 *   `R(theta_parent)` + isotropic geometric scale `sqrt(|det(L_parent)|)`, completely eliminating the
 *   32.54° child limb shear distortion (`column0 . column1 === 0.000000` always!).
 */
function composeShearFreeBoneWorldMatrix(
  part: PuppetPart,
  tr: PartTransform,
  parentMat: Mat2D,
  hasParentPart: boolean
): Mat2D {
  const px = part.x + part.pivotX;
  const py = part.y + part.pivotY;
  const dx = Number.isFinite(tr.dx) ? tr.dx : 0;
  const dy = Number.isFinite(tr.dy) ? tr.dy : 0;
  const sx = Number.isFinite(tr.scaleX) ? tr.scaleX : 1;
  const sy = Number.isFinite(tr.scaleY) ? tr.scaleY : 1;
  const rad = ((Number.isFinite(tr.rotation) ? tr.rotation : 0) * Math.PI) / 180;
  const cosC = Math.cos(rad);
  const sinC = Math.sin(rad);

  if (!hasParentPart) {
    const t1: Mat2D = [1, 0, 0, 1, px + dx, py + dy];
    const r: Mat2D = [cosC, sinC, -sinC, cosC, 0, 0];
    const s: Mat2D = [sx, 0, 0, sy, 0, 0];
    const t2: Mat2D = [1, 0, 0, 1, -px, -py];
    return mulMat(parentMat, mulMat(mulMat(mulMat(t1, r), s), t2));
  }

  // 1) Exact world-space socket pivot on squashed/rotated parent
  const worldPivX = parentMat[0] * (px + dx) + parentMat[2] * (py + dy) + parentMat[4];
  const worldPivY = parentMat[1] * (px + dx) + parentMat[3] * (py + dy) + parentMat[5];

  // 2) Polar decomposition of parent 2x2 linear block [a c; b d] -> orthogonal R(theta_p) * diag(signX * isoS, isoS)
  const pa = parentMat[0];
  const pb = parentMat[1];
  const pc = parentMat[2];
  const pd = parentMat[3];
  const detP = pa * pd - pb * pc;
  const signP = detP < 0 ? -1 : 1;
  const isoScale = Math.sqrt(Math.max(1e-12, Math.abs(detP)));
  const rx = signP * pa + pd;
  const ry = signP * pb - pc;
  const rNorm = Math.hypot(rx, ry);
  const cosP = rNorm > 1e-8 ? rx / rNorm : 1;
  const sinP = rNorm > 1e-8 ? ry / rNorm : 0;

  // Parent orthogonal frame: isoScale * [cosP -sinP; sinP cosP] * [signP 0; 0 1]
  const o00 = isoScale * cosP * signP;
  const o10 = isoScale * sinP * signP;
  const o01 = -isoScale * sinP;
  const o11 = isoScale * cosP;

  // Child local linear block: R(rad) * diag(sx, sy)
  const c00 = cosC * sx;
  const c10 = sinC * sx;
  const c01 = -sinC * sy;
  const c11 = cosC * sy;

  const m0 = o00 * c00 + o01 * c10;
  const m1 = o10 * c00 + o11 * c10;
  const m2 = o00 * c01 + o01 * c11;
  const m3 = o10 * c01 + o11 * c11;
  const m4 = worldPivX - (m0 * px + m2 * py);
  const m5 = worldPivY - (m1 * px + m3 * py);
  return [m0, m1, m2, m3, m4, m5];
}

function buildWorldMatrixMap(
  rig: PuppetRig,
  transforms: Record<string, PartTransform>,
  baseMat: Mat2D
): Map<string, Mat2D> {
  const partsById = new Map(rig.parts.map((p) => [p.id, p]));
  const worldMats = new Map<string, Mat2D>();

  const getWorldMat = (part: PuppetPart, visited = new Set<string>()): Mat2D => {
    const cached = worldMats.get(part.id);
    if (cached) return cached;
    visited.add(part.id);
    const parent = part.parentId ? partsById.get(part.parentId) : undefined;
    const hasValidParent = Boolean(parent && !visited.has(parent.id));
    const parentMat = hasValidParent ? getWorldMat(parent!, visited) : baseMat;
    const m = composeShearFreeBoneWorldMatrix(
      part,
      transforms[part.id] ?? IDENTITY_TRANSFORM,
      parentMat,
      hasValidParent
    );
    worldMats.set(part.id, m);
    return m;
  };

  for (const part of rig.parts) {
    getWorldMat(part);
  }
  return worldMats;
}

/** Computes exact world-space canvas coordinates for every bone pivot, arrow & rotation gizmo handle */
export function computeRigWorldGeometry(
  rig: PuppetRig,
  frameIndex: number,
  canvasW: number,
  canvasH: number
): { joints: Map<string, WorldBoneGeometry>; fitScale: number } {
  const transforms = interpolateRigTransforms(rig, frameIndex);
  const partsById = new Map(rig.parts.map((p) => [p.id, p]));
  const { fitScale, offsetX, offsetY } = resolveSafePuppetViewport(rig, canvasW, canvasH);

  const baseMat: Mat2D = [fitScale, 0, 0, fitScale, offsetX, offsetY];
  const worldMats = buildWorldMatrixMap(rig, transforms, baseMat);

  const joints = new Map<string, WorldBoneGeometry>();
  for (const part of rig.parts) {
    const m = worldMats.get(part.id) ?? baseMat;
    const piv = applyMat(m, part.x + part.pivotX, part.y + part.pivotY);
    const ctr = applyMat(m, part.x + part.w * 0.5, part.y + part.h * 0.5);
    const worldRot = Math.atan2(m[1], m[0]);

    const handleDist = Math.max(46, Math.min(82, Math.max(part.w, part.h) * fitScale * 0.55));
    const hx = piv.x + Math.sin(worldRot) * handleDist;
    const hy = piv.y - Math.cos(worldRot) * handleDist;

    const radius = Math.max(24, Math.hypot(part.w, part.h) * fitScale * 0.36);
    const sx = ctr.x + Math.cos(worldRot + Math.PI * 0.25) * radius;
    const sy = ctr.y + Math.sin(worldRot + Math.PI * 0.25) * radius;

    let parentPivotX: number | null = null;
    let parentPivotY: number | null = null;
    if (part.parentId && partsById.has(part.parentId)) {
      const parentPart = partsById.get(part.parentId)!;
      const pm = worldMats.get(parentPart.id) ?? baseMat;
      const pp = applyMat(pm, parentPart.x + parentPart.pivotX, parentPart.y + parentPart.pivotY);
      parentPivotX = pp.x;
      parentPivotY = pp.y;
    }

    joints.set(part.id, {
      partId: part.id,
      pivotX: piv.x,
      pivotY: piv.y,
      parentPivotX,
      parentPivotY,
      rotHandleX: hx,
      rotHandleY: hy,
      scaleHandleX: sx,
      scaleHandleY: sy,
      centerX: ctr.x,
      centerY: ctr.y,
      radius,
      worldRotationRad: worldRot,
    });
  }

  return { joints, fitScale };
}

function mapMouthVisemeToPrestonBlair(v: MouthViseme): PrestonBlairViseme {
  if (v === 'closed') return 'closed';
  if (v === 'half') return 'EE';
  if (v === 'round') return 'OO';
  return 'AA';
}

function mapPrestonBlairToMouthSlot(v: PrestonBlairViseme): MouthViseme {
  if (v === 'closed') return 'closed';
  if (v === 'EE' || v === 'FV') return 'half';
  if (v === 'OH' || v === 'OO') return 'round';
  return 'wide';
}

function drawPuppetFrameCore(
  ctx: CanvasRenderingContext2D,
  rig: PuppetRig,
  frameIndex: number,
  canvasW: number,
  canvasH: number,
  partBitmaps: ReadonlyMap<string, CanvasImageSource>,
  options?: RenderPuppetFrameOptions
): void {
  if (options?.paperColor) {
    ctx.fillStyle = options.paperColor;
    ctx.fillRect(0, 0, canvasW, canvasH);
  } else {
    ctx.clearRect(0, 0, canvasW, canvasH);
  }

  const transforms = interpolateRigTransforms(rig, frameIndex);
  const { fitScale, offsetX, offsetY } = resolveSafePuppetViewport(rig, canvasW, canvasH);
  const baseMat: Mat2D = [fitScale, 0, 0, fitScale, offsetX, offsetY];
  const worldMats = buildWorldMatrixMap(rig, transforms, baseMat);

  const activeAudio = options?.audio && !options.audio.muted ? options.audio : null;
  const fxRate = getVoiceEffectRate(activeAudio?.voiceEffect);
  const audioIdx =
    activeAudio && activeAudio.rmsPerFrame.length > 0
      ? Math.floor(frameIndex * fxRate) % activeAudio.rmsPerFrame.length
      : 0;
  const prevAudioIdx =
    activeAudio && activeAudio.rmsPerFrame.length > 0
      ? Math.max(0, (Math.floor(frameIndex * fxRate) - 1 + activeAudio.rmsPerFrame.length) % activeAudio.rmsPerFrame.length)
      : 0;
  const rms =
    activeAudio && activeAudio.rmsPerFrame.length > 0
      ? activeAudio.rmsPerFrame[audioIdx]
      : null;
  const prevRms =
    activeAudio && activeAudio.rmsPerFrame.length > 0
      ? activeAudio.rmsPerFrame[prevAudioIdx]
      : 0;

  const formantViseme: PrestonBlairViseme | null =
    activeAudio && activeAudio.visemesPerFrame && activeAudio.visemesPerFrame.length > 0
      ? activeAudio.visemesPerFrame[audioIdx % activeAudio.visemesPerFrame.length]
      : rms !== null
        ? mapMouthVisemeToPrestonBlair(rmsToMouthViseme(rms, prevRms))
        : null;

  const activeSlotViseme: MouthViseme | null = formantViseme
    ? mapPrestonBlairToMouthSlot(formantViseme)
    : rms !== null
      ? rmsToMouthViseme(rms, prevRms)
      : null;

  const hasMouthSlots = rig.parts.some((p) => Boolean(p.mouthSlot));
  const headPart =
    rig.parts.find((p) => /baş|kafa|head/i.test(p.name)) ??
    (rig.parts.length === 1 ? rig.parts[0] : null);

  const sorted = sortPuppetPartsForDraw(rig.parts, worldMats, baseMat);

  for (const part of sorted) {
    if (hasMouthSlots && part.mouthSlot && activeSlotViseme) {
      if (part.mouthSlot !== activeSlotViseme) continue;
    }

    const bmp = partBitmaps.get(part.blobKey);
    if (!bmp) continue;

    const wm = worldMats.get(part.id) ?? baseMat;
    ctx.save();
    ctx.transform(wm[0], wm[1], wm[2], wm[3], wm[4], wm[5]);
    ctx.drawImage(bmp, part.x, part.y, part.w, part.h);
    ctx.restore();

    if (!hasMouthSlots && headPart && part.id === headPart.id && (formantViseme || options?.customMouths?.closed)) {
      const mouthVis = formantViseme ?? 'closed';
      const mouthOpen = rms !== null ? Math.min(1, rms * 1.25) : 0;
      if (mouthVis !== 'closed' || options?.customMouths?.closed) {
        const isSinglePart = rig.parts.length === 1;
        const mouthAnchor = resolvePuppetHeadMouthAnchor(bmp, isSinglePart, options?.anatomy);
        const mxLocal = part.x + part.w * mouthAnchor.mouthX;
        const myLocal = part.y + part.h * mouthAnchor.mouthY;
        const mouthWorld = applyMat(wm, mxLocal, myLocal);
        const headScale = Math.hypot(wm[0], wm[1]) || 1;
        const headOwnRot = Math.atan2(wm[1], wm[0]);
        const mScale = Math.max(0.55, Math.min(1.45, part.w / 145)) * headScale;
        const mouthMeta =
          options?.maskUnderlayColor !== undefined && options?.hasDrawnMouth !== undefined
            ? { maskUnderlayColor: options.maskUnderlayColor, hasDrawnMouth: options.hasDrawnMouth }
            : samplePuppetHeadMouthAppearance(
                bmp,
                mouthAnchor.mouthX,
                mouthAnchor.mouthY,
                options?.paperColor || '#FAF3E4'
              );
        dispatchLegacyPuppetMouthActing(ctx, {
          x: mouthWorld.x,
          y: mouthWorld.y,
          scale: mScale,
          viseme: mouthVis,
          mouthOpen: mouthVis === 'closed' ? 0 : Math.max(0.35, mouthOpen),
          tiltRad: headOwnRot,
          maskUnderlayColor: options?.maskUnderlayColor ?? mouthMeta.maskUnderlayColor,
          hasDrawnMouth: options?.hasDrawnMouth ?? mouthMeta.hasDrawnMouth,
          customMouths: options?.customMouths,
          paperColor: options?.paperColor,
        });
      }
    }
  }

  if (options?.showSkeleton && rig.parts.length > 0) {
    const { joints } = computeRigWorldGeometry(rig, frameIndex, canvasW, canvasH);

    for (const j of joints.values()) {
      if (j.parentPivotX !== null && j.parentPivotY !== null) {
        const dx = j.pivotX - j.parentPivotX;
        const dy = j.pivotY - j.parentPivotY;
        const len = Math.hypot(dx, dy);
        if (len > 4) {
          const nx = -dy / len;
          const ny = dx / len;
          ctx.save();
          ctx.fillStyle = 'rgba(217, 155, 38, 0.28)';
          ctx.strokeStyle = 'rgba(217, 155, 38, 0.85)';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(j.parentPivotX + nx * 6, j.parentPivotY + ny * 6);
          ctx.lineTo(j.pivotX, j.pivotY);
          ctx.lineTo(j.parentPivotX - nx * 6, j.parentPivotY - ny * 6);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    for (const j of joints.values()) {
      const isSelected = j.partId === options.selectedPartId;
      ctx.save();

      if (isSelected) {
        ctx.strokeStyle = 'rgba(229, 77, 46, 0.65)';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.arc(j.centerX, j.centerY, j.radius, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = '#E54D2E';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(j.pivotX, j.pivotY);
        ctx.lineTo(j.rotHandleX, j.rotHandleY);
        ctx.stroke();

        ctx.fillStyle = '#D99B26';
        ctx.beginPath();
        ctx.arc(j.rotHandleX, j.rotHandleY, 10, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2.5;
        ctx.stroke();

        ctx.save();
        ctx.translate(j.scaleHandleX, j.scaleHandleY);
        ctx.rotate(j.worldRotationRad + Math.PI * 0.25);
        ctx.fillStyle = '#16A34A';
        ctx.fillRect(-7, -7, 14, 14);
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2.2;
        ctx.strokeRect(-7, -7, 14, 14);
        ctx.restore();
      }

      ctx.fillStyle = isSelected ? '#E54D2E' : '#2563EB';
      ctx.beginPath();
      ctx.arc(j.pivotX, j.pivotY, isSelected ? 8 : 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.restore();
    }
  }
}

/**
 * Synchronous zero-blocking cutout renderer for 60 FPS requestAnimationFrame playback
 * when part bitmaps are pre-cached in memory.
 */
export function renderPuppetFrameSync(
  ctx: CanvasRenderingContext2D,
  rig: PuppetRig,
  frameIndex: number,
  canvasW: number,
  canvasH: number,
  partBitmaps: ReadonlyMap<string, CanvasImageSource>,
  options?: RenderPuppetFrameOptions
): boolean {
  for (const part of rig.parts) {
    if (!partBitmaps.has(part.blobKey)) return false;
  }
  drawPuppetFrameCore(ctx, rig, frameIndex, canvasW, canvasH, partBitmaps, options);
  return true;
}

export async function renderPuppetFrame(
  ctx: CanvasRenderingContext2D,
  rig: PuppetRig,
  frameIndex: number,
  canvasW: number,
  canvasH: number,
  options?: RenderPuppetFrameOptions
): Promise<void> {
  if (options?.partBitmaps && renderPuppetFrameSync(ctx, rig, frameIndex, canvasW, canvasH, options.partBitmaps, options)) {
    return;
  }
  await withBitmapLeaseScope(async (leaseScope) => {
    const loaded = new Map<string, CanvasImageSource>();
    for (const part of rig.parts) {
      const cached = options?.partBitmaps?.get(part.blobKey);
      if (cached) {
        loaded.set(part.blobKey, cached);
      } else {
        const bmp = await leaseScope.acquire(part.blobKey);
        if (bmp) loaded.set(part.blobKey, bmp);
      }
    }
    drawPuppetFrameCore(ctx, rig, frameIndex, canvasW, canvasH, loaded, options);
  });
}

/** 1-Click Editable Physical Motion Presets honoring the real bone hierarchy */
export function generateMotionPresetKeyframes(
  rig: PuppetRig,
  preset: RigPresetId
): PuppetKeyframe[] {
  const N = Math.max(8, rig.totalFrames);
  const q1 = Math.round(N * 0.25);
  const q2 = Math.round(N * 0.5);
  const q3 = Math.round(N * 0.75);
  const end = N - 1;

  const base = (): Record<string, PartTransform> => {
    const m: Record<string, PartTransform> = {};
    for (const p of rig.parts) m[p.id] = { ...IDENTITY_TRANSFORM };
    return m;
  };

  const { root, head, armR, armL, legR, legL, tail } = resolveRigAnatomicalParts(rig);

  if (preset === 'breathe') {
    const inhale = base();
    if (root) inhale[root.id] = { dx: 0, dy: -6, rotation: 0, scaleX: 1.03, scaleY: 1.05 };
    if (head) inhale[head.id] = { dx: 0, dy: -2, rotation: -3, scaleX: 1, scaleY: 1 };
    if (armR && armR.id !== root?.id) inhale[armR.id] = { dx: 0, dy: 0, rotation: -6, scaleX: 1, scaleY: 1 };
    if (armL && armL.id !== root?.id) inhale[armL.id] = { dx: 0, dy: 0, rotation: 6, scaleX: 1, scaleY: 1 };
    if (tail && tail.id !== root?.id) inhale[tail.id] = { dx: 0, dy: 0, rotation: 6, scaleX: 1, scaleY: 1 };

    return [
      { id: makeId('kf'), frame: 0, easing: 'easeInOut', transforms: base() },
      { id: makeId('kf'), frame: q2, easing: 'easeInOut', transforms: inhale },
      { id: makeId('kf'), frame: end, easing: 'easeInOut', transforms: base() },
    ];
  }

  if (preset === 'bounce') {
    const squash = base();
    const peak = base();
    if (root) {
      squash[root.id] = { dx: 0, dy: 20, rotation: 0, scaleX: 1.12, scaleY: 0.88 };
      peak[root.id] = { dx: 0, dy: -60, rotation: 3, scaleX: 0.94, scaleY: 1.08 };
    }
    if (head && head.id !== root?.id) {
      squash[head.id] = { dx: 0, dy: 4, rotation: 3, scaleX: 1, scaleY: 1 };
      peak[head.id] = { dx: 0, dy: -2, rotation: -6, scaleX: 1, scaleY: 1 };
    }
    if (tail && tail.id !== root?.id) {
      squash[tail.id] = { dx: 0, dy: 0, rotation: 8, scaleX: 1, scaleY: 1 };
      peak[tail.id] = { dx: 0, dy: 0, rotation: -8, scaleX: 1, scaleY: 1 };
    }
    return [
      { id: makeId('kf'), frame: 0, easing: 'easeInOut', transforms: base() },
      { id: makeId('kf'), frame: q1, easing: 'easeInOut', transforms: squash },
      { id: makeId('kf'), frame: q2, easing: 'bounce', transforms: peak },
      { id: makeId('kf'), frame: q3, easing: 'easeInOut', transforms: squash },
      { id: makeId('kf'), frame: end, easing: 'easeInOut', transforms: base() },
    ];
  }

  if (preset === 'wave') {
    const targetArm = armR ?? head ?? root;
    const up = base();
    const down = base();
    if (root && root.id !== targetArm?.id) {
      up[root.id] = { dx: -8, dy: -3, rotation: -3, scaleX: 0.99, scaleY: 1.02 };
      down[root.id] = { dx: -5, dy: 2, rotation: -1, scaleX: 1.01, scaleY: 0.99 };
    }
    if (targetArm) {
      up[targetArm.id] = { dx: 0, dy: 0, rotation: -46, scaleX: 1, scaleY: 1 };
      down[targetArm.id] = { dx: 0, dy: 0, rotation: 16, scaleX: 1, scaleY: 1 };
    }
    if (armL && armL.id !== targetArm?.id && armL.id !== root?.id) {
      up[armL.id] = { dx: 0, dy: 0, rotation: 10, scaleX: 1, scaleY: 1 };
      down[armL.id] = { dx: 0, dy: 0, rotation: 4, scaleX: 1, scaleY: 1 };
    }
    if (head && head.id !== targetArm?.id) {
      up[head.id] = { dx: 0, dy: 0, rotation: 8, scaleX: 1, scaleY: 1 };
      down[head.id] = { dx: 0, dy: 0, rotation: -6, scaleX: 1, scaleY: 1 };
    }
    if (tail && tail.id !== targetArm?.id && tail.id !== root?.id) {
      up[tail.id] = { dx: 0, dy: 0, rotation: 8, scaleX: 1, scaleY: 1 };
      down[tail.id] = { dx: 0, dy: 0, rotation: -8, scaleX: 1, scaleY: 1 };
    }
    return [
      { id: makeId('kf'), frame: 0, easing: 'easeInOut', transforms: base() },
      { id: makeId('kf'), frame: q1, easing: 'easeInOut', transforms: up },
      { id: makeId('kf'), frame: q2, easing: 'easeInOut', transforms: down },
      { id: makeId('kf'), frame: q3, easing: 'easeInOut', transforms: up },
      { id: makeId('kf'), frame: end, easing: 'easeInOut', transforms: base() },
    ];
  }

  if (preset === 'dance') {
    const grooveL = base();
    const dipMid = base();
    const grooveR = base();
    if (root) {
      grooveL[root.id] = { dx: -18, dy: -8, rotation: -6, scaleX: 0.97, scaleY: 1.04 };
      dipMid[root.id] = { dx: 0, dy: 14, rotation: 0, scaleX: 1.07, scaleY: 0.93 };
      grooveR[root.id] = { dx: 18, dy: -8, rotation: 6, scaleX: 0.97, scaleY: 1.04 };
    }
    if (head && head.id !== root?.id) {
      grooveL[head.id] = { dx: 0, dy: -2, rotation: 9, scaleX: 1, scaleY: 1 };
      dipMid[head.id] = { dx: 0, dy: 3, rotation: 0, scaleX: 1, scaleY: 1 };
      grooveR[head.id] = { dx: 0, dy: -2, rotation: -9, scaleX: 1, scaleY: 1 };
    }
    if (armL && armL.id !== root?.id) {
      grooveL[armL.id] = { dx: 0, dy: 0, rotation: 42, scaleX: 1, scaleY: 1 };
      dipMid[armL.id] = { dx: 0, dy: 0, rotation: 14, scaleX: 1, scaleY: 1 };
      grooveR[armL.id] = { dx: 0, dy: 0, rotation: -24, scaleX: 1, scaleY: 1 };
    }
    if (armR && armR.id !== root?.id) {
      grooveL[armR.id] = { dx: 0, dy: 0, rotation: 24, scaleX: 1, scaleY: 1 };
      dipMid[armR.id] = { dx: 0, dy: 0, rotation: -14, scaleX: 1, scaleY: 1 };
      grooveR[armR.id] = { dx: 0, dy: 0, rotation: -42, scaleX: 1, scaleY: 1 };
    }
    if (legL && legL.id !== root?.id) {
      grooveL[legL.id] = { dx: 0, dy: -6, rotation: 12, scaleX: 1, scaleY: 1 };
      grooveR[legL.id] = { dx: 0, dy: 0, rotation: -8, scaleX: 1, scaleY: 1 };
    }
    if (legR && legR.id !== root?.id) {
      grooveL[legR.id] = { dx: 0, dy: 0, rotation: 8, scaleX: 1, scaleY: 1 };
      grooveR[legR.id] = { dx: 0, dy: -6, rotation: -12, scaleX: 1, scaleY: 1 };
    }
    if (tail && tail.id !== root?.id) {
      grooveL[tail.id] = { dx: 0, dy: 0, rotation: 8, scaleX: 1, scaleY: 1 };
      dipMid[tail.id] = { dx: 0, dy: 0, rotation: 0, scaleX: 1, scaleY: 1 };
      grooveR[tail.id] = { dx: 0, dy: 0, rotation: -8, scaleX: 1, scaleY: 1 };
    }
    return [
      { id: makeId('kf'), frame: 0, easing: 'easeInOut', transforms: dipMid },
      { id: makeId('kf'), frame: q1, easing: 'easeInOut', transforms: grooveL },
      { id: makeId('kf'), frame: q2, easing: 'easeInOut', transforms: dipMid },
      { id: makeId('kf'), frame: q3, easing: 'easeInOut', transforms: grooveR },
      { id: makeId('kf'), frame: end, easing: 'easeInOut', transforms: dipMid },
    ];
  }

  const makeWalkPose = (
    hipDx: number,
    hipDy: number,
    hipRot: number,
    sqY: number,
    legLAng: number,
    legRAng: number,
    legLDx: number,
    legRDx: number,
    legLDy: number,
    legRDy: number,
    armLAng: number,
    armRAng: number,
    headRot: number
  ) => {
    const tr = base();
    if (root) {
      tr[root.id] = {
        dx: hipDx,
        dy: hipDy,
        rotation: hipRot,
        scaleX: Number((1 / sqY).toFixed(3)),
        scaleY: sqY,
      };
    }
    if (head && head.id !== root?.id) {
      tr[head.id] = {
        dx: Math.round(-hipDx * 0.25),
        dy: Math.round(hipDy * 0.15),
        rotation: headRot,
        scaleX: 1,
        scaleY: 1,
      };
    }
    if (legL && legL.id !== root?.id) tr[legL.id] = { dx: legLDx, dy: legLDy, rotation: legLAng, scaleX: 1, scaleY: 1 };
    if (legR && legR.id !== root?.id) tr[legR.id] = { dx: legRDx, dy: legRDy, rotation: legRAng, scaleX: 1, scaleY: 1 };
    if (armL && armL.id !== root?.id) {
      tr[armL.id] = { dx: Math.round(-armLAng * 0.12), dy: 0, rotation: armLAng, scaleX: 1, scaleY: 1 };
    }
    if (armR && armR.id !== root?.id) {
      tr[armR.id] = { dx: Math.round(-armRAng * 0.12), dy: 0, rotation: armRAng, scaleX: 1, scaleY: 1 };
    }
    if (tail && tail.id !== root?.id) {
      tr[tail.id] = { dx: 0, dy: 0, rotation: Math.round(-hipRot * 2), scaleX: 1, scaleY: 1 };
    }
    return tr;
  };

  const contactA = makeWalkPose(4, 0, 3, 1.0, 26, -24, -6, 6, 0, 0, -22, 22, -2);
  const downA = makeWalkPose(7, 8, 4, 0.94, 18, -14, -4, 4, 0, -4, -18, 18, 4);
  const passingA = makeWalkPose(3, -4, 1, 1.02, -4, 6, 1, -2, 0, -14, 4, -4, 2);
  const upA = makeWalkPose(-2, -10, -2, 1.04, -18, 22, 5, -5, 0, -6, 18, -18, -3);
  const contactB = makeWalkPose(-4, 0, -3, 1.0, -24, 26, 6, -6, 0, 0, 22, -22, 2);
  const downB = makeWalkPose(-7, 8, -4, 0.94, -14, 18, 4, -4, -4, 0, 18, -18, -4);
  const passingB = makeWalkPose(-3, -4, -1, 1.02, 6, -4, -2, 1, -14, 0, -4, 4, -2);
  const upB = makeWalkPose(2, -10, 2, 1.04, 22, -18, -5, 5, -6, 0, -18, 18, 3);

  const f = (u: number) => Math.max(0, Math.min(end, Math.round(u * end)));
  return [
    { id: makeId('kf'), frame: 0, easing: 'easeInOut', transforms: contactA },
    { id: makeId('kf'), frame: f(0.125), easing: 'easeInOut', transforms: downA },
    { id: makeId('kf'), frame: f(0.25), easing: 'easeInOut', transforms: passingA },
    { id: makeId('kf'), frame: f(0.375), easing: 'easeInOut', transforms: upA },
    { id: makeId('kf'), frame: f(0.5), easing: 'easeInOut', transforms: contactB },
    { id: makeId('kf'), frame: f(0.625), easing: 'easeInOut', transforms: downB },
    { id: makeId('kf'), frame: f(0.75), easing: 'easeInOut', transforms: passingB },
    { id: makeId('kf'), frame: f(0.875), easing: 'easeInOut', transforms: upB },
    { id: makeId('kf'), frame: end, easing: 'easeInOut', transforms: contactA },
  ];
}

export function extractLassoCutout(
  sourceCanvas: HTMLCanvasElement,
  polygon: { x: number; y: number }[]
): { canvas: HTMLCanvasElement; x: number; y: number; w: number; h: number } | null {
  if (polygon.length < 3) return null;
  let minX = sourceCanvas.width;
  let minY = sourceCanvas.height;
  let maxX = 0;
  let maxY = 0;
  for (const pt of polygon) {
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }
  const pad = 4;
  const x = Math.max(0, Math.floor(minX - pad));
  const y = Math.max(0, Math.floor(minY - pad));
  const w = Math.min(sourceCanvas.width - x, Math.ceil(maxX - x + pad * 2));
  const h = Math.min(sourceCanvas.height - y, Math.ceil(maxY - y + pad * 2));
  if (w < 8 || h < 8) return null;

  const out = document.createElement('canvas');
  out.width = w;
  out.height = h;
  const ctx = out.getContext('2d')!;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(polygon[0].x - x, polygon[0].y - y);
  for (let i = 1; i < polygon.length; i++) {
    ctx.lineTo(polygon[i].x - x, polygon[i].y - y);
  }
  ctx.closePath();
  ctx.clip();
  ctx.drawImage(sourceCanvas, x, y, w, h, 0, 0, w, h);
  ctx.restore();

  return { canvas: out, x, y, w, h };
}

export function sampleLocalBodyFillStyle(
  filledCanvas: HTMLCanvasElement,
  cx: number,
  cy: number,
  fallback: string
): string {
  const ctx = filledCanvas.getContext('2d');
  if (!ctx) return fallback;
  const sw = filledCanvas.width;
  const sh = filledCanvas.height;
  const rx = Math.max(0, Math.min(sw - 1, Math.round(cx)));
  const ry = Math.max(0, Math.min(sh - 1, Math.round(cy)));
  const x0 = Math.max(0, rx - 8);
  const y0 = Math.max(0, ry - 8);
  const bw = Math.min(sw - x0, 17);
  const bh = Math.min(sh - y0, 17);
  const data = ctx.getImageData(x0, y0, bw, bh).data;

  let darkR = 0;
  let darkG = 0;
  let darkB = 0;
  let darkCnt = 0;

  let brightR = 0;
  let brightG = 0;
  let brightB = 0;
  let brightCnt = 0;

  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 200) continue;
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    if (lum < 45) {
      darkR += r;
      darkG += g;
      darkB += b;
      darkCnt++;
    } else {
      brightR += r;
      brightG += g;
      brightB += b;
      brightCnt++;
    }
  }

  // If dark pixels dominate (e.g. Baron's black/charcoal suit), sample dark fabric so joint cap matches.
  // If non-dark pixels dominate (e.g. skin/colored fabric with dark outline strokes), sample bright pixels.
  if (darkCnt > 0 && darkCnt >= brightCnt) {
    return `rgb(${Math.round(darkR / darkCnt)}, ${Math.round(darkG / darkCnt)}, ${Math.round(darkB / darkCnt)})`;
  }
  if (brightCnt > 0) {
    return `rgb(${Math.round(brightR / brightCnt)}, ${Math.round(brightG / brightCnt)}, ${Math.round(brightB / brightCnt)})`;
  }

  let sr = 0;
  let sg = 0;
  let sb = 0;
  let cnt = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 180) continue;
    sr += data[i];
    sg += data[i + 1];
    sb += data[i + 2];
    cnt++;
  }
  if (cnt === 0) return fallback;
  return `rgb(${Math.round(sr / cnt)}, ${Math.round(sg / cnt)}, ${Math.round(sb / cnt)})`;
}

export interface AutoSplitPuppetOptions {
  lease?: TransientBlobLeaseContext;
  signal?: AbortSignal;
}

/**
 * Composites cropped `inpaintedSubPatches` (or packed `inpaintedMiniAtlas` cells) into a
 * `(sw × sh)` RGBA socket backing buffer without reading the deprecated `inpaintedSocketOnlyRgba`.
 */
export function compositeSocketSubPatchesToRgba(
  mesh: ConformingSkinnedMesh | null | undefined,
  sw: number,
  sh: number
): Uint8ClampedArray | null {
  if (!mesh || sw <= 0 || sh <= 0) return null;
  const subPatches = mesh.inpaintedSubPatches;
  if (subPatches && subPatches.length > 0) {
    const out = new Uint8ClampedArray(sw * sh * 4);
    const atlas = mesh.inpaintedMiniAtlas;
    const atlasRgba = atlas?.atlasRgba;
    const atlasW = atlas?.atlasW ?? 0;
    const atlasH = atlas?.atlasH ?? 0;
    let wroteAny = false;

    for (let p = 0; p < subPatches.length; p++) {
      const sp = subPatches[p];
      if (!sp || sp.w <= 0 || sp.h <= 0) continue;
      const hasDirect = sp.rgba && sp.rgba.length >= sp.w * sp.h * 4;
      const hasAtlas =
        !hasDirect &&
        atlasRgba &&
        atlasW > 0 &&
        atlasH > 0 &&
        sp.atlasX !== undefined &&
        sp.atlasY !== undefined;
      if (!hasDirect && !hasAtlas) continue;

      for (let ly = 0; ly < sp.h; ly++) {
        const dy = sp.y + ly;
        if (dy < 0 || dy >= sh) continue;
        const dstRow = dy * sw;
        for (let lx = 0; lx < sp.w; lx++) {
          const dx = sp.x + lx;
          if (dx < 0 || dx >= sw) continue;
          const so = hasDirect
            ? (ly * sp.w + lx) * 4
            : ((sp.atlasY! + ly) * atlasW + (sp.atlasX! + lx)) * 4;
          const srcBuf = hasDirect ? sp.rgba : atlasRgba!;
          const a = srcBuf[so + 3];
          if (a === 0) continue;
          const doff = (dstRow + dx) * 4;
          if (a >= out[doff + 3]) {
            out[doff] = srcBuf[so];
            out[doff + 1] = srcBuf[so + 1];
            out[doff + 2] = srcBuf[so + 2];
            out[doff + 3] = a;
            wroteAny = true;
          }
        }
      }
    }
    return wroteAny ? out : null;
  }

  if (mesh.inpaintedSocketOnlyRgba && mesh.inpaintedSocketOnlyRgba.length === sw * sh * 4) {
    return mesh.inpaintedSocketOnlyRgba;
  }
  return null;
}

interface CreaturePartGroupSpec {
  key: string;
  nameTr: string;
  zIndex: number;
  isRoot: boolean;
  boneIndices: number[];
  pivotBoneIdx: number;
}

function getCreaturePartSpecs(creatureClass: UniversalCreatureClass): CreaturePartGroupSpec[] {
  if (creatureClass === 'quadruped') {
    return [
      { key: 'torso', nameTr: 'Gövde', zIndex: 3, isRoot: true, boneIndices: [0, 1, 2], pivotBoneIdx: 0 },
      { key: 'tail', nameTr: 'Kuyruk', zIndex: 1, isRoot: false, boneIndices: [17, 18], pivotBoneIdx: 17 },
      { key: 'leg_l', nameTr: 'Arka Sol', zIndex: 2, isRoot: false, boneIndices: [11, 12, 13], pivotBoneIdx: 11 },
      { key: 'leg_r', nameTr: 'Arka Sağ', zIndex: 4, isRoot: false, boneIndices: [14, 15, 16], pivotBoneIdx: 14 },
      { key: 'arm_l', nameTr: 'Ön Sol', zIndex: 2, isRoot: false, boneIndices: [5, 6, 7], pivotBoneIdx: 5 },
      { key: 'arm_r', nameTr: 'Ön Sağ', zIndex: 5, isRoot: false, boneIndices: [8, 9, 10], pivotBoneIdx: 8 },
      { key: 'head', nameTr: 'Baş', zIndex: 6, isRoot: false, boneIndices: [3, 4], pivotBoneIdx: 3 },
    ];
  }
  if (creatureClass === 'avian_winged') {
    return [
      { key: 'torso', nameTr: 'Gövde', zIndex: 3, isRoot: true, boneIndices: [0, 1], pivotBoneIdx: 0 },
      { key: 'tail', nameTr: 'Kuyruk', zIndex: 1, isRoot: false, boneIndices: [14, 15], pivotBoneIdx: 14 },
      { key: 'leg_l', nameTr: 'Sol Ayak', zIndex: 2, isRoot: false, boneIndices: [10, 11], pivotBoneIdx: 10 },
      { key: 'leg_r', nameTr: 'Sağ Ayak', zIndex: 2, isRoot: false, boneIndices: [12, 13], pivotBoneIdx: 12 },
      { key: 'wing_l', nameTr: 'Sol Kanat', zIndex: 4, isRoot: false, boneIndices: [4, 5, 6], pivotBoneIdx: 4 },
      { key: 'wing_r', nameTr: 'Sağ Kanat', zIndex: 6, isRoot: false, boneIndices: [7, 8, 9], pivotBoneIdx: 7 },
      { key: 'head', nameTr: 'Baş', zIndex: 5, isRoot: false, boneIndices: [2, 3], pivotBoneIdx: 2 },
    ];
  }
  if (creatureClass === 'biped_tailed') {
    return [
      { key: 'torso', nameTr: 'Gövde', zIndex: 3, isRoot: true, boneIndices: [0, 1, 11], pivotBoneIdx: 0 },
      { key: 'tail', nameTr: 'Kuyruk', zIndex: 1, isRoot: false, boneIndices: [21, 22, 23], pivotBoneIdx: 21 },
      { key: 'leg_l', nameTr: 'Sol Bacak', zIndex: 2, isRoot: false, boneIndices: [7, 8, 17, 18], pivotBoneIdx: 7 },
      { key: 'leg_r', nameTr: 'Sağ Bacak', zIndex: 2, isRoot: false, boneIndices: [9, 10, 19, 20], pivotBoneIdx: 9 },
      { key: 'arm_l', nameTr: 'Sol Kol', zIndex: 4, isRoot: false, boneIndices: [3, 4, 13, 14], pivotBoneIdx: 3 },
      { key: 'arm_r', nameTr: 'Sağ Kol', zIndex: 6, isRoot: false, boneIndices: [5, 6, 15, 16], pivotBoneIdx: 5 },
      { key: 'head', nameTr: 'Baş', zIndex: 5, isRoot: false, boneIndices: [2, 12], pivotBoneIdx: 2 },
    ];
  }
  if (creatureClass === 'aquatic_fish') {
    return [
      { key: 'torso', nameTr: 'Gövde', zIndex: 3, isRoot: true, boneIndices: [1, 2, 6, 7, 8, 9], pivotBoneIdx: 1 },
      { key: 'tail', nameTr: 'Kuyruk', zIndex: 2, isRoot: false, boneIndices: [3, 4, 5], pivotBoneIdx: 3 },
      { key: 'head', nameTr: 'Baş', zIndex: 4, isRoot: false, boneIndices: [0, 10], pivotBoneIdx: 0 },
    ];
  }
  if (creatureClass === 'serpentine_tentacle') {
    return [
      { key: 'torso', nameTr: 'Gövde', zIndex: 3, isRoot: true, boneIndices: [4, 5, 6, 7, 8, 9], pivotBoneIdx: 6 },
      { key: 'tail', nameTr: 'Kuyruk', zIndex: 2, isRoot: false, boneIndices: [10, 11, 12, 13, 14, 15], pivotBoneIdx: 10 },
      { key: 'head', nameTr: 'Baş', zIndex: 4, isRoot: false, boneIndices: [0, 1, 2, 3], pivotBoneIdx: 2 },
    ];
  }
  // amorphous_vehicle
  return [
    { key: 'torso', nameTr: 'Gövde', zIndex: 3, isRoot: true, boneIndices: [0, 3], pivotBoneIdx: 0 },
    { key: 'head', nameTr: 'Üst', zIndex: 5, isRoot: false, boneIndices: [1], pivotBoneIdx: 1 },
    { key: 'arm_l', nameTr: 'Sol', zIndex: 4, isRoot: false, boneIndices: [2, 5, 7], pivotBoneIdx: 5 },
    { key: 'arm_r', nameTr: 'Sağ', zIndex: 4, isRoot: false, boneIndices: [4, 6, 8], pivotBoneIdx: 6 },
  ];
}

function distSqPointToSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  if (lenSq <= 1e-10) {
    const dx = px - ax;
    const dy = py - ay;
    return dx * dx + dy * dy;
  }
  let t = ((px - ax) * abx + (py - ay) * aby) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const qx = ax + abx * t;
  const qy = ay + aby * t;
  const dx = px - qx;
  const dy = py - qy;
  return dx * dx + dy * dy;
}

async function autoSplitCreatureToPuppetParts(
  pack: RiggedCharacterPack,
  sw: number,
  sh: number,
  locale: StudioLocale,
  lease: TransientBlobLeaseContext,
  rootId: string,
  signal?: AbortSignal
): Promise<PuppetPart[] | null> {
  const mesh = pack.skinnedMesh;
  if (!mesh || mesh.bones.length < 6) return null;

  const specs = getCreaturePartSpecs(pack.creatureClass);
  const boneToGroup = new Int8Array(mesh.bones.length).fill(0);
  for (let g = 0; g < specs.length; g++) {
    for (const bi of specs[g].boneIndices) {
      if (bi >= 0 && bi < boneToGroup.length) {
        boneToGroup[bi] = g;
      }
    }
  }

  const fctx = pack.filledCanvas.getContext('2d', { willReadFrequently: true });
  if (!fctx) return null;
  const filledData = fctx.getImageData(0, 0, sw, sh).data;

  // Map each opaque pixel to its closest bone (using mesh vertices for speed/accuracy when dense, plus bone segment fallback)
  const bones = mesh.bones;
  const totalPx = sw * sh;
  const pxGroup = new Int8Array(totalPx).fill(-1);
  const groupCounts = new Int32Array(specs.length);
  const minX = new Int32Array(specs.length).fill(sw);
  const maxX = new Int32Array(specs.length).fill(-1);
  const minY = new Int32Array(specs.length).fill(sh);
  const maxY = new Int32Array(specs.length).fill(-1);

  for (let y = 0; y < sh; y++) {
    const v = y / Math.max(1, sh - 1);
    const row = y * sw;
    for (let x = 0; x < sw; x++) {
      const idx = row + x;
      const a = filledData[idx * 4 + 3];
      if (a < 20) continue;
      const u = x / Math.max(1, sw - 1);
      let bestBi = 0;
      let bestD2 = Infinity;
      for (let bi = 0; bi < bones.length; bi++) {
        const bn = bones[bi];
        const d2 = distSqPointToSegment(u, v, bn.start.x, bn.start.y, bn.end.x, bn.end.y);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestBi = bi;
        }
      }
      const grp = boneToGroup[bestBi];
      pxGroup[idx] = grp;
      groupCounts[grp]++;
      if (x < minX[grp]) minX[grp] = x;
      if (x > maxX[grp]) maxX[grp] = x;
      if (y < minY[grp]) minY[grp] = y;
      if (y > maxY[grp]) maxY[grp] = y;
    }
  }

  const activeGroups = specs.filter((_, gi) => groupCounts[gi] >= 18).length;
  if (activeGroups < 2) return null;

  let socketCanvas: HTMLCanvasElement | null = null;
  try {
    const socketRgba = compositeSocketSubPatchesToRgba(mesh, sw, sh);
    if (socketRgba && socketRgba.length === sw * sh * 4 && typeof ImageData !== 'undefined') {
      socketCanvas = document.createElement('canvas');
      socketCanvas.width = sw;
      socketCanvas.height = sh;
      socketCanvas
        .getContext('2d')
        ?.putImageData(new ImageData(new Uint8ClampedArray(socketRgba), sw, sh), 0, 0);
    }

    const rJoint = Math.max(6, Math.round(Math.min(sw, sh) * 0.048));
    const parts: PuppetPart[] = [];

    for (let gi = 0; gi < specs.length; gi++) {
      if (signal?.aborted) {
        const abortErr = new Error('Auto-split aborted.');
        abortErr.name = 'AbortError';
        throw abortErr;
      }
      if (groupCounts[gi] < 18 || maxX[gi] < minX[gi]) continue;
      const sp = specs[gi];
      const pivBone = bones[Math.max(0, Math.min(bones.length - 1, sp.pivotBoneIdx))];
      const pivX = pivBone.start.x * sw;
      const pivY = pivBone.start.y * sh;
      const pad = Math.max(6, rJoint);

      let minPxX = Math.min(minX[gi] - 4, Math.floor(pivX - pad));
      let minPxY = Math.min(minY[gi] - 4, Math.floor(pivY - pad));
      let maxPxX = Math.max(maxX[gi] + 5, Math.ceil(pivX + pad));
      let maxPxY = Math.max(maxY[gi] + 5, Math.ceil(pivY + pad));

      if (sp.isRoot) {
        for (let ci = 0; ci < specs.length; ci++) {
          if (ci === gi || specs[ci].isRoot || groupCounts[ci] < 18 || maxX[ci] < minX[ci]) continue;
          const cSp = specs[ci];
          const cPivBone = bones[Math.max(0, Math.min(bones.length - 1, cSp.pivotBoneIdx))];
          const cPivX = cPivBone.start.x * sw;
          const cPivY = cPivBone.start.y * sh;
          minPxX = Math.min(minPxX, Math.floor(cPivX - pad));
          minPxY = Math.min(minPxY, Math.floor(cPivY - pad));
          maxPxX = Math.max(maxPxX, Math.ceil(cPivX + pad));
          maxPxY = Math.max(maxPxY, Math.ceil(cPivY + pad));
        }
      }

      const x1 = Math.min(sw, maxPxX);
      const y1 = Math.min(sh, maxPxY);
      const x0 = Math.max(0, Math.min(minPxX, x1 - 8));
      const y0 = Math.max(0, Math.min(minPxY, y1 - 8));
      const pw = Math.max(1, x1 - x0);
      const ph = Math.max(1, y1 - y0);

      const pc = document.createElement('canvas');
      pc.width = pw;
      pc.height = ph;
      try {
        const pctx = pc.getContext('2d');
        if (pctx) {
          if (typeof ImageData !== 'undefined') {
            const imgData = pctx.createImageData(pw, ph);
            const out = imgData.data;
            for (let ly = 0; ly < ph; ly++) {
              const sy = y0 + ly;
              if (sy < 0 || sy >= sh) continue;
              const sRow = sy * sw;
              const dRow = ly * pw;
              for (let lx = 0; lx < pw; lx++) {
                const sx = x0 + lx;
                if (sx < 0 || sx >= sw) continue;
                const sIdx = sRow + sx;
                const srcOff = sIdx * 4;
                const srcA = filledData[srcOff + 3];
                if (srcA < 16) continue;
                if (pxGroup[sIdx] !== gi) continue;
                const doff = (dRow + lx) * 4;
                out[doff] = filledData[srcOff];
                out[doff + 1] = filledData[srcOff + 1];
                out[doff + 2] = filledData[srcOff + 2];
                out[doff + 3] = srcA;
              }
            }
            pctx.putImageData(imgData, 0, 0);
          } else {
            pctx.drawImage(pack.filledCanvas, x0, y0, pw, ph, 0, 0, pw, ph);
          }

          if (sp.isRoot && socketCanvas) {
            pctx.save();
            pctx.globalCompositeOperation = 'destination-over';
            pctx.drawImage(socketCanvas, x0, y0, pw, ph, 0, 0, pw, ph);
            pctx.restore();
          }
        }

        const blobKey = await lease.saveLeasedBlob(await canvasToPngBlob(pc));
        parts.push({
          id: sp.isRoot ? rootId : makeId('prt'),
          name: localizePinOrPartLabel(sp.nameTr, locale),
          parentId: sp.isRoot ? null : rootId,
          blobKey,
          x: x0,
          y: y0,
          w: pw,
          h: ph,
          pivotX: Math.max(0, Math.min(pw, Math.round(pivX - x0))),
          pivotY: Math.max(0, Math.min(ph, Math.round(pivY - y0))),
          zIndex: sp.zIndex,
          mouthSlot: null,
        });
      } finally {
        pc.width = 0;
        pc.height = 0;
      }
    }

    if (parts.length >= 2) {
      if (!parts.some((p) => p.parentId === null)) {
        parts[0].parentId = null;
        for (let i = 1; i < parts.length; i++) parts[i].parentId = parts[0].id;
      }
      return parts;
    }
    return null;
  } finally {
    if (socketCanvas) {
      socketCanvas.width = 0;
      socketCanvas.height = 0;
    }
  }
}

/**
 * 1-Click Geodesic Auto-Splitter for Parçalı Kukla (Cutout Puppet Mode).
 * Wraps multi-limb blob writes in `withTransientBlobLease` (`rollbackOnError: true`)
 * so mid-loop quota/encode errors automatically roll back partial limb blobs (`VETO-S1-05`),
 * and zeros all temporary `<canvas>` buffers in `finally`.
 */
export async function autoSplitCanvasToPuppetParts(
  sourceCanvas: HTMLCanvasElement,
  locale: StudioLocale = 'tr',
  opts?: AutoSplitPuppetOptions
): Promise<PuppetPart[]> {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  if (sw < 16 || sh < 16) return [];

  const runWithLease = async (lease: TransientBlobLeaseContext): Promise<PuppetPart[]> => {
    if (opts?.signal?.aborted) {
      const abortErr = new Error('Auto-split aborted.');
      abortErr.name = 'AbortError';
      throw abortErr;
    }

    const pack = getOrBuildCachedRigPack(sourceCanvas);
    const rootId = makeId('prt');

    const specs: {
      id: LimbPartId;
      nameTr: string;
      nameEn: string;
      zIndex: number;
      isRoot: boolean;
    }[] = [
      { id: 'torso', nameTr: 'Gövde', nameEn: 'Torso', zIndex: 3, isRoot: true },
      { id: 'leg_l', nameTr: 'Sol Bacak', nameEn: 'Left Leg', zIndex: 1, isRoot: false },
      { id: 'leg_r', nameTr: 'Sağ Bacak', nameEn: 'Right Leg', zIndex: 2, isRoot: false },
      { id: 'arm_l', nameTr: 'Sol Kol', nameEn: 'Left Arm', zIndex: 4, isRoot: false },
      { id: 'head', nameTr: 'Baş', nameEn: 'Head', zIndex: 5, isRoot: false },
      { id: 'arm_r', nameTr: 'Sağ Kol', nameEn: 'Right Arm', zIndex: 6, isRoot: false },
    ];

    const distinctLimbCount = (['head', 'arm_l', 'arm_r', 'leg_l', 'leg_r'] as LimbPartId[]).filter(
      (id) => (pack.parts[id]?.pixelCount ?? 0) >= 24
    ).length;

    if (pack.creatureClass && pack.creatureClass !== 'humanoid') {
      const creatureParts = await autoSplitCreatureToPuppetParts(
        pack,
        sw,
        sh,
        locale,
        lease,
        rootId,
        opts?.signal
      );
      if (creatureParts && creatureParts.length >= 2) {
        return creatureParts;
      }
    }

    if (!pack.useMultiPart && distinctLimbCount < 2) {
      const blobKey = await lease.saveLeasedBlob(await canvasToPngBlob(pack.filledCanvas));
      return [
        {
          id: rootId,
          name: localizePinOrPartLabel('Gövde', locale),
          parentId: null,
          blobKey,
          x: 0,
          y: 0,
          w: sw,
          h: sh,
          pivotX: Math.round(pack.anatomy.centerX * sw),
          pivotY: Math.round(pack.anatomy.hipV * sh),
          zIndex: 1,
          mouthSlot: null,
        },
      ];
    }

    let socketCanvas: HTMLCanvasElement | null = null;
    try {
      const socketRgba = compositeSocketSubPatchesToRgba(pack.skinnedMesh, sw, sh);
      if (socketRgba && socketRgba.length === sw * sh * 4 && typeof ImageData !== 'undefined') {
        socketCanvas = document.createElement('canvas');
        socketCanvas.width = sw;
        socketCanvas.height = sh;
        socketCanvas
          .getContext('2d')
          ?.putImageData(new ImageData(new Uint8ClampedArray(socketRgba), sw, sh), 0, 0);
      }

      const jointCapsuleByPart = new Map<LimbPartId, { pivX: number; pivY: number; rJoint: number }>();
      for (const sp of specs) {
        const seg = pack.parts[sp.id];
        if (!seg || seg.pixelCount < 6) continue;
        const rawW = Math.max(8, (seg.u1 - seg.u0) * sw);
        const rawH = Math.max(8, (seg.v1 - seg.v0) * sh);
        const limbWidth =
          sp.id === 'head'
            ? Math.max(14, rawW * 0.34)
            : sp.id === 'torso'
              ? Math.max(14, rawW * 0.3)
              : Math.max(12, Math.min(rawW, rawH));
        const rJoint = Math.max(8, Math.min(Math.round(Math.min(sw, sh) * 0.075), Math.round(0.55 * limbWidth)));
        jointCapsuleByPart.set(sp.id, {
          pivX: seg.root.x * sw,
          pivY: seg.root.y * sh,
          rJoint,
        });
      }

      const parts: PuppetPart[] = [];
      for (const sp of specs) {
        if (opts?.signal?.aborted) {
          const abortErr = new Error('Auto-split aborted.');
          abortErr.name = 'AbortError';
          throw abortErr;
        }

        const seg = pack.parts[sp.id];
        if (!seg || seg.pixelCount < 6) continue;
        const cap = jointCapsuleByPart.get(sp.id)!;
        const pad = 6;

        let minPxX = Math.floor(seg.u0 * sw) - pad;
        let minPxY = Math.floor(seg.v0 * sh) - pad;
        let maxPxX = Math.ceil(seg.u1 * sw) + pad;
        let maxPxY = Math.ceil(seg.v1 * sh) + pad;

        minPxX = Math.min(minPxX, Math.floor(cap.pivX - cap.rJoint - 2));
        minPxY = Math.min(minPxY, Math.floor(cap.pivY - cap.rJoint - 2));
        maxPxX = Math.max(maxPxX, Math.ceil(cap.pivX + cap.rJoint + 2));
        maxPxY = Math.max(maxPxY, Math.ceil(cap.pivY + cap.rJoint + 2));

        if (sp.isRoot) {
          for (const [childId, cCap] of jointCapsuleByPart.entries()) {
            if (childId === 'torso') continue;
            minPxX = Math.min(minPxX, Math.floor(cCap.pivX - cCap.rJoint - 2));
            minPxY = Math.min(minPxY, Math.floor(cCap.pivY - cCap.rJoint - 2));
            maxPxX = Math.max(maxPxX, Math.ceil(cCap.pivX + cCap.rJoint + 2));
            maxPxY = Math.max(maxPxY, Math.ceil(cCap.pivY + cCap.rJoint + 2));
          }
        }

        const x1 = Math.min(sw, maxPxX);
        const y1 = Math.min(sh, maxPxY);
        const x0 = Math.max(0, Math.min(minPxX, x1 - 8));
        const y0 = Math.max(0, Math.min(minPxY, y1 - 8));
        const pw = Math.max(1, x1 - x0);
        const ph = Math.max(1, y1 - y0);

        const pc = document.createElement('canvas');
        pc.width = pw;
        pc.height = ph;
        try {
          const pctx = pc.getContext('2d')!;

          pctx.drawImage(seg.canvas, x0, y0, pw, ph, 0, 0, pw, ph);

          if (sp.isRoot) {
            for (const childId of ['leg_l', 'leg_r', 'arm_l', 'arm_r', 'head'] as LimbPartId[]) {
              const cCap = jointCapsuleByPart.get(childId);
              if (!cCap) continue;
              const sampleY =
                childId === 'leg_l' || childId === 'leg_r'
                  ? Math.max(0, cCap.pivY - cCap.rJoint * 0.45)
                  : childId === 'head'
                    ? Math.min(sh - 1, cCap.pivY + cCap.rJoint * 0.45)
                    : cCap.pivY;
              const sampleX =
                childId === 'arm_l'
                  ? Math.min(sw - 1, cCap.pivX + cCap.rJoint * 0.45)
                  : childId === 'arm_r'
                    ? Math.max(0, cCap.pivX - cCap.rJoint * 0.45)
                    : cCap.pivX;
              const fillStyle = sampleLocalBodyFillStyle(pack.filledCanvas, sampleX, sampleY, pack.faceFillColor);

              pctx.save();
              pctx.globalCompositeOperation = 'destination-over';
              pctx.beginPath();
              pctx.arc(cCap.pivX - x0, cCap.pivY - y0, cCap.rJoint * 0.92, 0, Math.PI * 2);
              pctx.clip();
              pctx.fillStyle = fillStyle;
              pctx.fillRect(0, 0, pw, ph);
              pctx.restore();
            }
            if (socketCanvas) {
              pctx.save();
              pctx.globalCompositeOperation = 'destination-over';
              pctx.drawImage(socketCanvas, x0, y0, pw, ph, 0, 0, pw, ph);
              pctx.restore();
            }
          }

          pctx.save();
          pctx.globalCompositeOperation = 'destination-in';
          pctx.drawImage(pack.filledCanvas, x0, y0, pw, ph, 0, 0, pw, ph);
          pctx.restore();

          const blobKey = await lease.saveLeasedBlob(await canvasToPngBlob(pc));

          parts.push({
            id: sp.isRoot ? rootId : makeId('prt'),
            name: localizePinOrPartLabel(sp.nameTr, locale),
            parentId: sp.isRoot ? null : rootId,
            blobKey,
            x: x0,
            y: y0,
            w: pw,
            h: ph,
            pivotX: Math.max(0, Math.min(pw, Math.round(cap.pivX - x0))),
            pivotY: Math.max(0, Math.min(ph, Math.round(cap.pivY - y0))),
            zIndex: sp.zIndex,
            mouthSlot: null,
          });
        } finally {
          pc.width = 0;
          pc.height = 0;
        }
      }

      if (parts.length > 0 && !parts.some((p) => p.parentId === null)) {
        parts[0].parentId = null;
        const fallbackRoot = parts[0].id;
        for (let i = 1; i < parts.length; i++) {
          parts[i].parentId = fallbackRoot;
        }
      }

      return parts;
    } finally {
      if (socketCanvas) {
        socketCanvas.width = 0;
        socketCanvas.height = 0;
      }
    }
  };

  if (opts?.lease) {
    return runWithLease(opts.lease);
  }

  return withTransientBlobLease(
    async (lease) => {
      const parts = await runWithLease(lease);
      lease.commit();
      return parts;
    },
    { rollbackOnError: true }
  );
}

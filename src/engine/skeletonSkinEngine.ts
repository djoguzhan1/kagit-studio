import {
  analyzeAutoRigRGBA,
  refineHumanoidAnatomyWithAutoRig,
  type AutoPropSpec,
  type AutoRigReport,
} from './autoRigSetupEngine';
import type { DrawingAnatomy } from './cartoonMotionEngine';
import {
  buildConformingSkinnedMeshRGBA,
  buildSilhouetteConformingMeshRGBA,
  type ConformingMeshBuildOptions,
  type ConformingSkinnedMesh,
  type UniversalCreatureClass,
} from './conformingMeshEngine';
import {
  buildUniversalCreatureMeshRGBA,
  classifyUniversalCreatureRGBA,
  getCreatureRestEyeAnchors,
} from './universalCreatureRig';
import { buildFullRigPackInWorkerAsync } from './rigWorkerClient';

/**
 * KÂĞIT V4 Skeleton, Cropped Lazy Limb Patch & Ink-Graph Skinning Engine
 * ----------------------------------------------------------------------
 *  1. 1px Contour-Aware Gouache Volume Fill — seals 1px outline micro-breaks while preserving 2..6px finger/leg gaps!
 *  2. Zero-Allocation Int32Array Dial's Geodesic Limb Segmentation — zero JS bucket arrays!
 *  3. 26 -> 1 Eager Canvas Diet — allocates ONLY 1 eager `filledCanvas`; stores `±0.04` UV padded `CroppedLimbPatch`
 *     buffers and exposes lazy `Object.defineProperty` getters for `part.canvas`, `part.darkCanvas`, `part.nightCanvas`,
 *     `part.nightFarCanvas` & `pack.nightFilledCanvas`.
 *  4. Zero-Offset Cropped Limb Helpers (`drawCroppedPartInActorBounds`, `blitCroppedPartFromFullSourceRect`, `sampleCroppedPartTexelXY`).
 */

export type LimbPartId = 'head' | 'torso' | 'arm_l' | 'arm_r' | 'leg_l' | 'leg_r';

export interface Vec2 {
  x: number;
  y: number;
}

export interface TwoBoneIKSolution {
  root: Vec2;
  mid: Vec2;
  end: Vec2;
  upperAngle: number;
  lowerAngle: number;
}

export interface DetectedEyes {
  found: boolean;
  left: Vec2;
  right: Vec2;
  radius: number;
  eyeMode?: 'pair' | 'cyclops' | 'led_visor' | 'lateral' | 'multi' | 'none';
  eyeList?: Array<{ x: number; y: number; r: number; polarity: string }>;
}

export interface DetectFaceEyesOptions {
  creatureClass?: UniversalCreatureClass;
  grainSigma?: number;
  beakProtrusionRatio?: number;
}

export interface CroppedLimbPatch {
  cropX: number;
  cropY: number;
  cropW: number;
  cropH: number;
  cropU0: number;
  cropV0: number;
  cropU1: number;
  cropV1: number;
  rgba: Uint8ClampedArray;
  darkRgba: Uint8ClampedArray;
}

export interface SegmentedLimbPart {
  id: LimbPartId;
  /** Lazy full-size `(sw × sh)` canvas materialized on first read (0 eager allocation!) */
  canvas: HTMLCanvasElement;
  /** Lazy full-size `(sw × sh)` darker far-side cutout materialized on first read */
  darkCanvas: HTMLCanvasElement;
  /** Cropped `±0.04` UV safety-padded RGBA patch for fast zero-full-canvas rendering & sampling */
  croppedPatch: CroppedLimbPatch;
  /** Normalized 0..1 tight opaque bounding box inside full actor canvas */
  u0: number;
  v0: number;
  u1: number;
  v1: number;
  /** Primary joint anchor (normalized 0..1 of full actor canvas) */
  root: Vec2;
  /** Mid hinge joint (elbow / knee, normalized 0..1) */
  mid: Vec2;
  /** End effector (wrist / ankle, normalized 0..1) */
  end: Vec2;
  /** Number of opaque pixels owned by this part */
  pixelCount: number;
}

export type CharacterArchetype = 'humanoid' | 'quadruped' | 'floater';

export interface RiggedCharacterPack {
  /** Solid interior-filled full actor canvas (the ONLY eager `<canvas>` allocated by `buildRiggedCharacterPack`!) */
  filledCanvas: HTMLCanvasElement;
  /** Lazy night-lit warm paper-cutout rim version of filledCanvas (materialized only if read!) */
  nightFilledCanvas: HTMLCanvasElement;
  /** Original outline/color canvas */
  sourceCanvas: HTMLCanvasElement;
  anatomy: DrawingAnatomy;
  eyes: DetectedEyes;
  parts: Record<LimbPartId, SegmentedLimbPart>;
  /** True when distinct articulated limbs were cleanly extracted (false for single-blob ghosts/clouds) */
  useMultiPart: boolean;
  /** Auto-detected character archetype */
  archetype: CharacterArchetype;
  /** V4 Universal 7-Class Creature Rig Type */
  creatureClass: UniversalCreatureClass;
  /** Dominant warm fill hex used for eyelid blinks */
  faceFillColor: string;
  /** Sampled dark ink color of the drawing for invisible continuous joint-socket welds */
  inkColor: string;
  /** True when artist already drew a prominent mouth/grin */
  hasDrawnMouth: boolean;
  /** Zero-Kopma continuous topology-aware 21-bone conforming skinned mesh */
  skinnedMesh: ConformingSkinnedMesh | null;
  /** Air-split WebGL2 silhouette conforming mesh */
  silhouetteMesh: ConformingSkinnedMesh | null;
  /** Optional zero-click auto-rig analysis report (creature confidence, secondary chains, props, quality) */
  autoRigReport?: AutoRigReport;
  /** Optional normalized eye anchors (populated for both humanoids and universal creatures) */
  eyeAnchors?: { left: Vec2; right: Vec2 };
  /** Optional artist-uploaded custom mouth sprites (closed, A, E, O) resolved for live lip-sync */
  customMouthBitmaps?: Partial<Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>>;
  /** Releases materialized internal/lazy `<canvas>` buffers (`width = 0; height = 0`) without touching `sourceCanvas` or triggering unmaterialized getters */
  disposeLazyCanvases?: () => void;
}

export interface PreparedLimbPartRGBA {
  id: LimbPartId;
  /** Cropped `cropW * cropH * 4` RGBA buffer */
  rgba: Uint8ClampedArray;
  /** Cropped `cropW * cropH * 4` pre-tinted dark RGBA buffer */
  darkRgba: Uint8ClampedArray;
  /** Empty `Uint8ClampedArray(0)` in V4 (kept for Worker transferable contract compatibility) */
  nightRgba: Uint8ClampedArray;
  /** Empty `Uint8ClampedArray(0)` in V4 (kept for Worker transferable contract compatibility) */
  nightFarRgba: Uint8ClampedArray;
  cropX: number;
  cropY: number;
  cropW: number;
  cropH: number;
  cropU0: number;
  cropV0: number;
  cropU1: number;
  cropV1: number;
  u0: number;
  v0: number;
  u1: number;
  v1: number;
  root: Vec2;
  mid: Vec2;
  end: Vec2;
  pixelCount: number;
}

export interface PreparedRigPackBaseRGBA {
  filledRgba: Uint8ClampedArray;
  /** Empty `Uint8ClampedArray(0)` in V4 (synthesized lazily only if `nightFilledCanvas` is read) */
  nightFilledRgba: Uint8ClampedArray;
  sw: number;
  sh: number;
  anatomy: DrawingAnatomy;
  eyes: DetectedEyes;
  partsRgba: Record<LimbPartId, PreparedLimbPartRGBA>;
  archetype: CharacterArchetype;
  faceFillColor: string;
  inkColor: string;
  hasDrawnMouth: boolean;
  autoRigReport?: AutoRigReport;
}

const CROPPED_UV_MARGIN = 0.04;

/** Internal WeakMap storing lazy `cropW × cropH` patch canvases without polluting full `part.canvas` */
const _croppedCanvasCache = new WeakMap<
  SegmentedLimbPart,
  { normal?: HTMLCanvasElement; dark?: HTMLCanvasElement }
>();

function getOrCreateCroppedPatchCanvas(
  part: SegmentedLimbPart,
  variant: 'normal' | 'dark'
): HTMLCanvasElement {
  let entry = _croppedCanvasCache.get(part);
  if (!entry) {
    entry = {};
    _croppedCanvasCache.set(part, entry);
  }
  const existing = variant === 'dark' ? entry.dark : entry.normal;
  if (existing) return existing;

  const patch = part.croppedPatch;
  const buf = variant === 'dark' ? patch.darkRgba : patch.rgba;
  const c = rgbaToHtmlCanvas(buf, patch.cropW, patch.cropH);
  if (variant === 'dark') entry.dark = c;
  else entry.normal = c;
  return c;
}

/**
 * Draws a cropped `SegmentedLimbPart` (`'normal'` or `'dark'`) into full actor screen bounds
 * `(actorOriginX, actorOriginY, actorW, actorH)` without allocating a full `(sw × sh)` canvas.
 */
export function drawCroppedPartInActorBounds(
  ctx: CanvasRenderingContext2D,
  pack: RiggedCharacterPack,
  partId: LimbPartId,
  variant: 'normal' | 'dark',
  actorOriginX: number,
  actorOriginY: number,
  actorW: number,
  actorH: number
): void {
  const part = pack.parts[partId];
  if (!part || part.pixelCount <= 0 || actorW === 0 || actorH === 0) return;
  const patch = part.croppedPatch;
  if (!patch || patch.cropW <= 0 || patch.cropH <= 0) return;

  const dw = (patch.cropU1 - patch.cropU0) * actorW;
  const dh = (patch.cropV1 - patch.cropV0) * actorH;
  if (Math.abs(dw) < 1e-4 || Math.abs(dh) < 1e-4) return;

  const dx = actorOriginX + patch.cropU0 * actorW;
  const dy = actorOriginY + patch.cropV0 * actorH;
  const patchCanvas = getOrCreateCroppedPatchCanvas(part, variant);
  ctx.drawImage(patchCanvas, dx, dy, dw, dh);
}

/**
 * Blits an arbitrary source rectangle `(srcX, srcY, srcW, srcH)` expressed in full
 * `(pack.filledCanvas.width × pack.filledCanvas.height)` actor pixel coordinates from
 * `pack.parts[partId]` into `(dstX, dstY, dstW, dstH)` on `dstCtx`, clipping cleanly to `croppedPatch`.
 */
export function blitCroppedPartFromFullSourceRect(
  dstCtx: CanvasRenderingContext2D,
  pack: RiggedCharacterPack,
  partId: LimbPartId,
  srcX: number,
  srcY: number,
  srcW: number,
  srcH: number,
  dstX: number,
  dstY: number,
  dstW: number,
  dstH: number
): void {
  const part = pack.parts[partId];
  if (
    !part ||
    part.pixelCount <= 0 ||
    !Number.isFinite(srcX) ||
    !Number.isFinite(srcY) ||
    !Number.isFinite(srcW) ||
    !Number.isFinite(srcH) ||
    !Number.isFinite(dstX) ||
    !Number.isFinite(dstY) ||
    !Number.isFinite(dstW) ||
    !Number.isFinite(dstH) ||
    srcW === 0 ||
    srcH === 0 ||
    dstW === 0 ||
    dstH === 0
  ) {
    return;
  }
  const patch = part.croppedPatch;
  if (!patch || patch.cropW <= 0 || patch.cropH <= 0) return;

  const sX0 = srcW < 0 ? srcX + srcW : srcX;
  const absSrcW = Math.abs(srcW);
  const sX1 = sX0 + absSrcW;

  const sY0 = srcH < 0 ? srcY + srcH : srcY;
  const absSrcH = Math.abs(srcH);
  const sY1 = sY0 + absSrcH;

  const ix0 = Math.max(sX0, patch.cropX);
  const iy0 = Math.max(sY0, patch.cropY);
  const ix1 = Math.min(sX1, patch.cropX + patch.cropW);
  const iy1 = Math.min(sY1, patch.cropY + patch.cropH);
  if (ix1 <= ix0 || iy1 <= iy0) return;

  const localSrcX = ix0 - patch.cropX;
  const localSrcY = iy0 - patch.cropY;
  const localSrcW = ix1 - ix0;
  const localSrcH = iy1 - iy0;

  const dEdgeX0 = dstX + ((ix0 - srcX) / srcW) * dstW;
  const dEdgeX1 = dstX + ((ix1 - srcX) / srcW) * dstW;
  const dEdgeY0 = dstY + ((iy0 - srcY) / srcH) * dstH;
  const dEdgeY1 = dstY + ((iy1 - srcY) / srcH) * dstH;

  const minDstX = Math.min(dEdgeX0, dEdgeX1);
  const posDstW = Math.abs(dEdgeX1 - dEdgeX0);
  const minDstY = Math.min(dEdgeY0, dEdgeY1);
  const posDstH = Math.abs(dEdgeY1 - dEdgeY0);
  if (posDstW < 1e-4 || posDstH < 1e-4) return;

  const patchCanvas = getOrCreateCroppedPatchCanvas(part, 'normal');
  const flipX = srcW * dstW < 0;
  const flipY = srcH * dstH < 0;
  if (!flipX && !flipY) {
    dstCtx.drawImage(
      patchCanvas,
      localSrcX,
      localSrcY,
      localSrcW,
      localSrcH,
      minDstX,
      minDstY,
      posDstW,
      posDstH
    );
  } else {
    dstCtx.save();
    dstCtx.translate(flipX ? minDstX + posDstW : minDstX, flipY ? minDstY + posDstH : minDstY);
    dstCtx.scale(flipX ? -1 : 1, flipY ? -1 : 1);
    dstCtx.drawImage(patchCanvas, localSrcX, localSrcY, localSrcW, localSrcH, 0, 0, posDstW, posDstH);
    dstCtx.restore();
  }
}

/**
 * Maps normalized full-actor UV `(fullU, fullV) ∈ [0..1]²` into integer texel coordinates `(tx, ty)`
 * inside `part.croppedPatch.rgba` (`width = cropW`, `height = cropH`). Because `croppedPatch` carries
 * a `±0.04` UV transparent border wherever the limb does not touch the canvas edge, clamped out-of-bounds
 * UVs safely read transparent `[0,0,0,0]` texels with zero branch or bounds hazard.
 */
export function sampleCroppedPartTexelXY(
  part: SegmentedLimbPart,
  fullU: number,
  fullV: number
): { tx: number; ty: number; rgba: Uint8ClampedArray; width: number; height: number } {
  const patch = part.croppedPatch;
  const width = Math.max(1, patch.cropW);
  const height = Math.max(1, patch.cropH);
  if (!Number.isFinite(fullU) || !Number.isFinite(fullV)) {
    return {
      tx: 0,
      ty: 0,
      rgba: patch.rgba,
      width,
      height,
    };
  }
  const uClamped = fullU < 0 ? 0 : fullU > 1 ? 1 : fullU;
  const vClamped = fullV < 0 ? 0 : fullV > 1 ? 1 : fullV;
  const spanU = Math.max(1e-8, patch.cropU1 - patch.cropU0);
  const spanV = Math.max(1e-8, patch.cropV1 - patch.cropV0);
  const localU = (uClamped - patch.cropU0) / spanU;
  const localV = (vClamped - patch.cropV0) / spanV;
  const tx = Math.max(0, Math.min(width - 1, Math.floor(localU * width)));
  const ty = Math.max(0, Math.min(height - 1, Math.floor(localV * height)));
  return {
    tx,
    ty,
    rgba: patch.rgba,
    width,
    height,
  };
}

// ============================================================================
// 1. ANALYTIC 2-BONE INVERSE KINEMATICS (True Bending Knees & Elbows!)
// ============================================================================

export function solveTwoBoneIK(
  rootX: number,
  rootY: number,
  targetX: number,
  targetY: number,
  len1: number,
  len2: number,
  bendDir: 1 | -1
): TwoBoneIKSolution {
  const l1 = Math.max(0.001, len1);
  const l2 = Math.max(0.001, len2);
  const dx = targetX - rootX;
  const dy = targetY - rootY;
  const rawDist = Math.hypot(dx, dy);

  const minDist = Math.abs(l1 - l2) + 0.002;
  const maxDist = (l1 + l2) * 0.994;
  const d = Math.max(minDist, Math.min(maxDist, rawDist || minDist));

  const baseAngle = Math.atan2(dy, dx);
  const cosAlpha = Math.max(-1, Math.min(1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)));
  const alpha = Math.acos(cosAlpha);

  const upperAngle = baseAngle + bendDir * alpha;
  const midX = rootX + Math.cos(upperAngle) * l1;
  const midY = rootY + Math.sin(upperAngle) * l1;

  const endX = rootX + Math.cos(baseAngle) * d;
  const endY = rootY + Math.sin(baseAngle) * d;
  const lowerAngle = Math.atan2(endY - midY, endX - midX);

  return {
    root: { x: rootX, y: rootY },
    mid: { x: midX, y: midY },
    end: { x: endX, y: endY },
    upperAngle,
    lowerAngle,
  };
}

// ============================================================================
// 2. CLOSED-CONTOUR AUTOMATIC GOUACHE VOLUME FILL (1px Contour-Aware Bridging!)
// ============================================================================

/**
 * Finds enclosed interior transparent cavities (head circle, coat/torso polygon, hat)
 * using exterior border BFS with strictly **1px** contour-aware micro-gap bridging so
 * 1px sketchy pen breaks seal cleanly while `2..6 px` finger & leg gaps NEVER glue together!
 */
export function fillClosedContoursRGBA(
  srcRgba: Uint8ClampedArray,
  width: number,
  height: number,
  headEndV: number
): { rgba: Uint8ClampedArray; filledPixels: number } {
  const out = new Uint8ClampedArray(srcRgba);
  if (width < 8 || height < 8) return { rgba: out, filledPixels: 0 };

  const pw = width + 2;
  const ph = height + 2;
  const total = pw * ph;

  // Build binary wall mask (opaque stroke = 1)
  const wall = new Uint8Array(total);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (srcRgba[(y * width + x) * 4 + 3] > 52) {
        wall[(y + 1) * pw + (x + 1)] = 1;
      }
    }
  }

  // Contour-Aware Bridging (1px base seal + cavity-validated endpoint corks, ZERO 2..6px finger/leg fusion!):
  // Blind `closeR = 3` previously marked every 2..6px finger/leg channel `sealed = 1`, which blocked `exterior`
  // AND caused those open 2..6px gaps themselves to be painted opaque with gouache!
  // Fix:
  //  1) Apply 1px micro-gap seal on strokes.
  //  2) Probe candidate endpoint corks (`closeR = 3`) ONLY to locate genuine wide interior volumes (`area >= 48`
  //     AND interior 3x3 clearance >= 7px wide — impossible inside 2..6px parallel finger/leg channels!),
  //     discarding every bridge pixel that does NOT directly plug a wide hollow head/torso cavity!
  const sealed1 = new Uint8Array(wall);
  for (let y = 1; y < ph - 1; y++) {
    const row = y * pw;
    for (let x = 1; x < pw - 1; x++) {
      const idx = row + x;
      if (wall[idx]) continue;
      if ((wall[idx - 1] && wall[idx + 1]) || (wall[idx - pw] && wall[idx + pw])) {
        sealed1[idx] = 1;
      } else if (wall[idx - pw - 1] && wall[idx + pw + 1]) {
        sealed1[idx] = 1;
        sealed1[idx - 1] = 1;
      } else if (wall[idx - pw + 1] && wall[idx + pw - 1]) {
        sealed1[idx] = 1;
        sealed1[idx + 1] = 1;
      }
    }
  }

  const probeR = 3;
  const dilH = new Uint8Array(total);
  for (let y = 0; y < ph; y++) {
    const row = y * pw;
    for (let x = 0; x < pw; x++) {
      const x0 = Math.max(0, x - probeR);
      const x1 = Math.min(pw - 1, x + probeR);
      for (let kx = x0; kx <= x1; kx++) {
        if (wall[row + kx]) {
          dilH[row + x] = 1;
          break;
        }
      }
    }
  }
  const dil = new Uint8Array(total);
  for (let y = 0; y < ph; y++) {
    const y0 = Math.max(0, y - probeR);
    const y1 = Math.min(ph - 1, y + probeR);
    const row = y * pw;
    for (let x = 0; x < pw; x++) {
      for (let ky = y0; ky <= y1; ky++) {
        if (dilH[ky * pw + x]) {
          dil[row + x] = 1;
          break;
        }
      }
    }
  }
  const eroH = new Uint8Array(total);
  for (let y = 0; y < ph; y++) {
    const row = y * pw;
    for (let x = probeR; x < pw - probeR; x++) {
      let all = 1;
      for (let kx = x - probeR; kx <= x + probeR; kx++) {
        if (!dil[row + kx]) {
          all = 0;
          break;
        }
      }
      eroH[row + x] = all;
    }
  }
  const candSealed = new Uint8Array(sealed1);
  for (let y = probeR; y < ph - probeR; y++) {
    const row = y * pw;
    for (let x = probeR; x < pw - probeR; x++) {
      let all = 1;
      for (let ky = y - probeR; ky <= y + probeR; ky++) {
        if (!eroH[ky * pw + x]) {
          all = 0;
          break;
        }
      }
      if (all) candSealed[row + x] = 1;
    }
  }

  // Probe exterior air against `candSealed` to identify candidate unsealed hollow rooms
  const extProbe = new Uint8Array(total);
  const queue = new Int32Array(total);
  let qHead = 0;
  let qTail = 0;
  extProbe[0] = 1;
  queue[qTail++] = 0;
  while (qHead < qTail) {
    const cur = queue[qHead++];
    const cx = cur % pw;
    const cy = (cur - cx) / pw;
    if (cx > 0 && !extProbe[cur - 1] && !candSealed[cur - 1]) { extProbe[cur - 1] = 1; queue[qTail++] = cur - 1; }
    if (cx + 1 < pw && !extProbe[cur + 1] && !candSealed[cur + 1]) { extProbe[cur + 1] = 1; queue[qTail++] = cur + 1; }
    if (cy > 0 && !extProbe[cur - pw] && !candSealed[cur - pw]) { extProbe[cur - pw] = 1; queue[qTail++] = cur - pw; }
    if (cy + 1 < ph && !extProbe[cur + pw] && !candSealed[cur + pw]) { extProbe[cur + pw] = 1; queue[qTail++] = cur + pw; }
  }

  // Validate unsealed cavities: ONLY genuine wide rooms (`area >= 48` & `minSpan >= 7px`) retain endpoint corks;
  // narrow 2..6px finger/leg channels have `0` valid cavity area so ALL `candSealed \ sealed1` pixels stay open!
  const validCav = new Uint8Array(total);
  const cavVis = new Uint8Array(total);
  const compPixels: number[] = [];
  for (let i = 0; i < total; i++) {
    if (extProbe[i] || candSealed[i] || cavVis[i]) continue;
    compPixels.length = 0;
    qHead = 0;
    qTail = 0;
    cavVis[i] = 1;
    queue[qTail++] = i;
    let minCx = pw;
    let maxCx = 0;
    let minCy = ph;
    let maxCy = 0;
    let wideCoreCnt = 0;
    while (qHead < qTail) {
      const cur = queue[qHead++];
      compPixels.push(cur);
      const cx = cur % pw;
      const cy = (cur - cx) / pw;
      if (cx < minCx) minCx = cx;
      if (cx > maxCx) maxCx = cx;
      if (cy < minCy) minCy = cy;
      if (cy > maxCy) maxCy = cy;
      if (
        cx >= 3 && cx + 3 < pw && cy >= 3 && cy + 3 < ph &&
        !wall[cur - 3] && !wall[cur + 3] && !wall[cur - 3 * pw] && !wall[cur + 3 * pw]
      ) {
        wideCoreCnt++;
      }
      if (cx > 0 && !extProbe[cur - 1] && !candSealed[cur - 1] && !cavVis[cur - 1]) { cavVis[cur - 1] = 1; queue[qTail++] = cur - 1; }
      if (cx + 1 < pw && !extProbe[cur + 1] && !candSealed[cur + 1] && !cavVis[cur + 1]) { cavVis[cur + 1] = 1; queue[qTail++] = cur + 1; }
      if (cy > 0 && !extProbe[cur - pw] && !candSealed[cur - pw] && !cavVis[cur - pw]) { cavVis[cur - pw] = 1; queue[qTail++] = cur - pw; }
      if (cy + 1 < ph && !extProbe[cur + pw] && !candSealed[cur + pw] && !cavVis[cur + pw]) { cavVis[cur + pw] = 1; queue[qTail++] = cur + pw; }
    }
    if (compPixels.length >= 48 && maxCx - minCx + 1 >= 7 && maxCy - minCy + 1 >= 7 && wideCoreCnt >= 4) {
      for (let k = 0; k < compPixels.length; k++) validCav[compPixels[k]] = 1;
    }
  }

  // Keep `candSealed` bridge corks ONLY within 3px of a verified wide cavity (`validCav`); everything else uses strict `sealed1`!
  const sealed = new Uint8Array(sealed1);
  for (let y = 1; y < ph - 1; y++) {
    const row = y * pw;
    for (let x = 1; x < pw - 1; x++) {
      const idx = row + x;
      if (!candSealed[idx] || sealed[idx]) continue;
      let touchesValidCavity = false;
      const y0 = Math.max(0, y - probeR);
      const y1 = Math.min(ph - 1, y + probeR);
      const x0 = Math.max(0, x - probeR);
      const x1 = Math.min(pw - 1, x + probeR);
      for (let ky = y0; ky <= y1 && !touchesValidCavity; ky++) {
        const kRow = ky * pw;
        for (let kx = x0; kx <= x1; kx++) {
          if (validCav[kRow + kx]) {
            touchesValidCavity = true;
            break;
          }
        }
      }
      if (touchesValidCavity) sealed[idx] = 1;
    }
  }

  // Final exterior BFS against `sealed`
  const exterior = new Uint8Array(total);
  qHead = 0;
  qTail = 0;
  exterior[0] = 1;
  queue[qTail++] = 0;
  while (qHead < qTail) {
    const cur = queue[qHead++];
    const cx = cur % pw;
    const cy = (cur - cx) / pw;
    if (cx > 0 && !exterior[cur - 1] && !sealed[cur - 1]) { exterior[cur - 1] = 1; queue[qTail++] = cur - 1; }
    if (cx + 1 < pw && !exterior[cur + 1] && !sealed[cur + 1]) { exterior[cur + 1] = 1; queue[qTail++] = cur + 1; }
    if (cy > 0 && !exterior[cur - pw] && !sealed[cur - pw]) { exterior[cur - pw] = 1; queue[qTail++] = cur - pw; }
    if (cy + 1 < ph && !exterior[cur + pw] && !sealed[cur + pw]) { exterior[cur + pw] = 1; queue[qTail++] = cur + pw; }
  }

  let totalInterior = 0;
  let opaqueInterior = 0;
  let semiTransparentInterior = 0;
  let headInterior = 0;
  let headOpaqueInterior = 0;
  for (let y = 0; y < height; y++) {
    const v = y / Math.max(1, height - 1);
    const inHead = v <= headEndV + 0.02;
    for (let x = 0; x < width; x++) {
      const pIdx = (y + 1) * pw + (x + 1);
      if (exterior[pIdx]) continue;
      totalInterior++;
      if (inHead) headInterior++;
      const srcA = srcRgba[(y * width + x) * 4 + 3];
      if (srcA > 30 && srcA < 245) {
        semiTransparentInterior++;
      }
      if (srcA >= 210) {
        opaqueInterior++;
        if (inHead) headOpaqueInterior++;
      }
    }
  }
  const semiTransparentRatio = totalInterior > 0 ? semiTransparentInterior / totalInterior : 0;
  const bodyHollowInterior = (totalInterior - headInterior) - (opaqueInterior - headOpaqueInterior);
  const isOpenHeadStickFigure =
    headInterior >= 200 &&
    headEndV < 0.6 &&
    headOpaqueInterior / headInterior < 0.18 &&
    bodyHollowInterior < 100;
  const alreadySolidArt =
    totalInterior > 64 &&
    opaqueInterior / totalInterior > 0.62 &&
    (headInterior < 24 || headOpaqueInterior / headInterior > 0.8);
  // Guard 9B & 5A: preserve watercolor/charcoal paper tooth and open-head 1-2px stick figures
  if (alreadySolidArt || isOpenHeadStickFigure || (totalInterior > 24 && semiTransparentRatio > 0.25)) {
    return { rgba: out, filledPixels: 0 };
  }

  let filledPixels = 0;
  for (let y = 0; y < height; y++) {
    const v = y / Math.max(1, height - 1);
    const inHead = v <= headEndV + 0.02;
    for (let x = 0; x < width; x++) {
      const pIdx = (y + 1) * pw + (x + 1);
      if (exterior[pIdx]) continue;

      const oIdx = (y * width + x) * 4;
      const srcA = srcRgba[oIdx + 3];
      if (srcA >= 245) continue;

      const u = x / Math.max(1, width - 1);
      const shade = 1 - ((u - 0.35) * 0.06 + (v - 0.25) * 0.07);
      const baseR = inHead ? 252 : 244;
      const baseG = inHead ? 246 : 234;
      const baseB = inHead ? 232 : 215;

      const fr = Math.max(0, Math.min(255, Math.round(baseR * shade)));
      const fg = Math.max(0, Math.min(255, Math.round(baseG * shade)));
      const fb = Math.max(0, Math.min(255, Math.round(baseB * shade)));

      const sa = srcA / 255;
      out[oIdx] = Math.round(srcRgba[oIdx] * sa + fr * (1 - sa));
      out[oIdx + 1] = Math.round(srcRgba[oIdx + 1] * sa + fg * (1 - sa));
      out[oIdx + 2] = Math.round(srcRgba[oIdx + 2] * sa + fb * (1 - sa));
      out[oIdx + 3] = 255;
      filledPixels++;
    }
  }

  return { rgba: out, filledPixels };
}

// ============================================================================
// 3. GEODESIC INK-GRAPH LIMB SEGMENTATION (Zero-Alloc Int32Array Dial Queue!)
// ============================================================================

const PART_ORDER: LimbPartId[] = ['head', 'torso', 'arm_l', 'arm_r', 'leg_l', 'leg_r'];

function detectTorsoWalls(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy
): { leftU: number; rightU: number } {
  const cx = Math.max(2, Math.min(width - 3, Math.round(anatomy.centerX * (width - 1))));
  const y0 = Math.max(1, Math.round((anatomy.headEndV + (anatomy.hipV - anatomy.headEndV) * 0.22) * (height - 1)));
  const y1 = Math.min(height - 2, Math.round((anatomy.hipV - 0.04) * (height - 1)));

  const leftWalls: number[] = [];
  const rightWalls: number[] = [];

  for (let y = y0; y <= y1; y++) {
    let lx = cx;
    let gap = 0;
    for (let x = cx; x >= 0; x--) {
      if (rgba[(y * width + x) * 4 + 3] > 28) {
        lx = x;
        gap = 0;
      } else {
        gap++;
        if (gap > Math.max(2, Math.round(width * 0.028))) break;
      }
    }
    let rx = cx;
    gap = 0;
    for (let x = cx; x < width; x++) {
      if (rgba[(y * width + x) * 4 + 3] > 28) {
        rx = x;
        gap = 0;
      } else {
        gap++;
        if (gap > Math.max(2, Math.round(width * 0.028))) break;
      }
    }
    if (rx - lx >= 2) {
      leftWalls.push(lx / Math.max(1, width - 1));
      rightWalls.push(rx / Math.max(1, width - 1));
    }
  }

  if (leftWalls.length === 0) {
    return {
      leftU: Math.max(0.24, Math.min(anatomy.centerX - 0.08, anatomy.shoulderLeftX)),
      rightU: Math.min(0.76, Math.max(anatomy.centerX + 0.08, anatomy.shoulderRightX)),
    };
  }
  leftWalls.sort((a, b) => a - b);
  rightWalls.sort((a, b) => a - b);
  const innerL = leftWalls[Math.min(leftWalls.length - 1, Math.floor(leftWalls.length * 0.7))];
  const innerR = rightWalls[Math.max(0, Math.floor(rightWalls.length * 0.3))];
  return {
    leftU: Math.max(0.2, Math.min(anatomy.centerX - 0.06, innerL)),
    rightU: Math.min(0.8, Math.max(anatomy.centerX + 0.06, innerR)),
  };
}

export function computeGeodesicPartLabels(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy,
  props?: AutoPropSpec[]
): { labels: Int8Array; counts: Record<LimbPartId, number> } {
  const N = width * height;
  const labels = new Int8Array(N).fill(-1);
  const dist = new Int32Array(N).fill(1_000_000);
  const opaque = new Uint8Array(N);
  const propSideMask = new Uint8Array(N);

  for (let i = 0; i < N; i++) {
    if (rgba[i * 4 + 3] > 28) opaque[i] = 1;
  }

  let hasLeftProp = false;
  let hasRightProp = false;
  if (props && props.length > 0) {
    for (let pi = 0; pi < props.length; pi++) {
      const p = props[pi];
      if (p.confidence < 0.5) continue;
      const partIdx = p.side === 'left' ? 2 : 3;
      if (p.side === 'left') hasLeftProp = true;
      else hasRightProp = true;
      const px0 = Math.max(0, Math.floor((p.bboxNorm.minU - 0.01) * (width - 1)));
      const px1 = Math.min(width - 1, Math.ceil((p.bboxNorm.maxU + 0.01) * (width - 1)));
      const py0 = Math.max(0, Math.floor(p.gripUV.y * (height - 1)));
      const py1 = Math.min(height - 1, Math.ceil(p.bboxNorm.maxV * (height - 1)));
      for (let y = py0; y <= py1; y++) {
        const row = y * width;
        for (let x = px0; x <= px1; x++) {
          if (opaque[row + x]) propSideMask[row + x] = partIdx;
        }
      }
    }
  }

  const torsoWalls = detectTorsoWalls(rgba, width, height, anatomy);
  const torsoLeftCol = Math.round(torsoWalls.leftU * (width - 1));
  const torsoRightCol = Math.round(torsoWalls.rightU * (width - 1));

  // Zero-allocation Int32Array intrusive doubly-linked Dial's priority queue
  const MAX_COST = 4096;
  const bucketHead = new Int32Array(MAX_COST).fill(-1);
  const nodePrev = new Int32Array(N).fill(-1);
  const nodeNext = new Int32Array(N).fill(-1);
  const nodeBucket = new Int16Array(N).fill(-1);

  const insertDialBucket = (idx: number, cost: number) => {
    const oldB = nodeBucket[idx];
    if (oldB >= 0) {
      const p = nodePrev[idx];
      const n = nodeNext[idx];
      if (p >= 0) nodeNext[p] = n;
      else bucketHead[oldB] = n;
      if (n >= 0) nodePrev[n] = p;
    }
    const head = bucketHead[cost];
    nodePrev[idx] = -1;
    nodeNext[idx] = head;
    if (head >= 0) nodePrev[head] = idx;
    bucketHead[cost] = idx;
    nodeBucket[idx] = cost;
  };

  const pushSeedAt = (idx: number, partIdx: number, initCost = 0) => {
    if (idx < 0 || idx >= N || initCost < 0 || initCost >= MAX_COST) return;
    if (initCost < dist[idx]) {
      dist[idx] = initCost;
      labels[idx] = partIdx;
      insertDialBucket(idx, initCost);
    }
  };

  const pushSeed = (nx: number, ny: number, partIdx: number, initCost = 0) => {
    const gx = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
    const gy = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
    let bestIdx = gy * width + gx;
    let bestD2 = opaque[bestIdx] ? 0 : Infinity;
    if (bestD2 > 0) {
      const rad = Math.max(4, Math.round(Math.min(width, height) * 0.1));
      for (let dy = -rad; dy <= rad; dy++) {
        const y = gy + dy;
        if (y < 0 || y >= height) continue;
        for (let dx = -rad; dx <= rad; dx++) {
          const x = gx + dx;
          if (x < 0 || x >= width) continue;
          const idx = y * width + x;
          if (!opaque[idx]) continue;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestIdx = idx;
          }
        }
      }
    }
    pushSeedAt(bestIdx, partIdx, initCost);
  };

  const seedSegment = (x0: number, y0: number, x1: number, y1: number, partIdx: number, steps = 5) => {
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      pushSeed(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, partIdx, 0);
    }
  };

  const neckRow = Math.round(anatomy.headEndV * (height - 1));
  const hipRow = Math.round(anatomy.hipV * (height - 1));
  const midCol = Math.round(anatomy.centerX * (width - 1));
  const headCol = Math.round(anatomy.headCenterX * (width - 1));
  const isBigChibiHead = anatomy.headEndV >= 0.42;
  const maxFaceHalfCols = isBigChibiHead
    ? Math.max(6, Math.round(width * 0.44))
    : Math.max(
        6,
        Math.min(
          Math.round(width * 0.34),
          Math.max(Math.round(width * 0.24), Math.round((torsoRightCol - torsoLeftCol) * 0.72))
        )
      );
  let headMinCol = Math.max(0, headCol - maxFaceHalfCols);
  let headMaxCol = Math.min(width - 1, headCol + maxFaceHalfCols);
  const hScanY0 = Math.max(0, Math.round((anatomy.headCenterY - 0.10) * (height - 1)));
  const hScanY1 = Math.max(hScanY0 + 1, neckRow - 2);
  let measuredL = width;
  let measuredR = -1;
  for (let y = hScanY0; y <= hScanY1; y++) {
    const row = y * width;
    let rowHasCenter = false;
    for (let dx = -3; dx <= 3; dx++) {
      const cx = headCol + dx;
      if (cx >= 0 && cx < width && opaque[row + cx]) {
        rowHasCenter = true;
        break;
      }
    }
    if (!rowHasCenter) continue;
    let lx = headCol;
    let gap = 0;
    const minLimit = Math.max(0, headCol - maxFaceHalfCols);
    for (let x = headCol; x >= minLimit; x--) {
      if (opaque[row + x]) {
        lx = x;
        gap = 0;
      } else {
        gap++;
        if (gap > 1) break;
      }
    }
    let rx = headCol;
    gap = 0;
    const maxLimit = Math.min(width - 1, headCol + maxFaceHalfCols);
    for (let x = headCol; x <= maxLimit; x++) {
      if (opaque[row + x]) {
        rx = x;
        gap = 0;
      } else {
        gap++;
        if (gap > 1) break;
      }
    }
    if (rx - lx >= 4) {
      if (lx < measuredL) measuredL = lx;
      if (rx > measuredR) measuredR = rx;
    }
  }
  if (measuredR > measuredL) {
    headMinCol = Math.max(0, measuredL - 2);
    headMaxCol = Math.min(width - 1, measuredR + 2);
  }
  const shoulderTopRow = Math.max(2, Math.round((anatomy.headEndV - 0.025) * (height - 1)));

  seedSegment(anatomy.headCenterX, Math.max(0.06, anatomy.headCenterY - 0.08), anatomy.headCenterX, anatomy.headCenterY + 0.04, 0, 4);
  seedSegment(anatomy.centerX, Math.min(anatomy.hipV - 0.04, anatomy.neckY + 0.05), anatomy.centerX, anatomy.hipV - 0.03, 1, 5);

  const armMinRow = Math.max(0, shoulderTopRow);
  const armMaxRow = Math.min(height - 1, hipRow + 1);
  let seededArmL = false;
  let seededArmR = false;
  for (let y = armMinRow; y <= armMaxRow; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (!opaque[idx]) continue;
      if (y < neckRow && x >= headMinCol - 1 && x <= headMaxCol + 1) continue;
      if (x <= torsoLeftCol - 2 && (y >= neckRow || x < headMinCol - 1)) {
        pushSeedAt(idx, 2, 0);
        seededArmL = true;
      } else if (x >= torsoRightCol + 2 && (y >= neckRow || x > headMaxCol + 1)) {
        pushSeedAt(idx, 3, 0);
        seededArmR = true;
      } else if (y < neckRow && y >= Math.max(2, neckRow - 2) && (x < headMinCol - 1 || x > headMaxCol + 1)) {
        pushSeedAt(idx, 1, 0);
      }
    }
  }
  if (!seededArmL) {
    seedSegment(
      (torsoWalls.leftU + anatomy.handLeftX) * 0.5,
      (anatomy.shoulderY + anatomy.handLeftY) * 0.5,
      anatomy.handLeftX,
      anatomy.handLeftY,
      2,
      4
    );
  }
  if (!seededArmR) {
    seedSegment(
      (torsoWalls.rightU + anatomy.handRightX) * 0.5,
      (anatomy.shoulderY + anatomy.handRightY) * 0.5,
      anatomy.handRightX,
      anatomy.handRightY,
      3,
      4
    );
  }

  seedSegment(
    Math.min(anatomy.centerX - 0.06, (anatomy.centerX - 0.08 + anatomy.footLeftX) * 0.5),
    Math.min(anatomy.groundV - 0.08, anatomy.hipV + 0.04),
    anatomy.footLeftX,
    Math.max(anatomy.hipV + 0.1, anatomy.groundV - 0.03),
    4,
    6
  );
  seedSegment(
    Math.max(anatomy.centerX + 0.06, (anatomy.centerX + 0.08 + anatomy.footRightX) * 0.5),
    Math.min(anatomy.groundV - 0.08, anatomy.hipV + 0.04),
    anatomy.footRightX,
    Math.max(anatomy.hipV + 0.1, anatomy.groundV - 0.03),
    5,
    6
  );

  for (let i = 0; i < N; i++) {
    if (propSideMask[i] > 0) {
      pushSeedAt(i, propSideMask[i], 0);
    }
  }

  for (let c = 0; c < MAX_COST; c++) {
    while (bucketHead[c] !== -1) {
      const cur = bucketHead[c];
      const nxt = nodeNext[cur];
      bucketHead[c] = nxt;
      if (nxt >= 0) nodePrev[nxt] = -1;
      nodePrev[cur] = -1;
      nodeNext[cur] = -1;
      nodeBucket[cur] = -1;
      if (dist[cur] < c) continue;

      const lbl = labels[cur];
      const cx = cur % width;
      const cy = (cur - cx) / width;

      const relax = (nx: number, ny: number) => {
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) return;
        const nIdx = ny * width + nx;
        let stepCost = opaque[nIdx] ? 2 : 44;
        const footLCol = anatomy.footLeftX * (width - 1);
        const footRCol = anatomy.footRightX * (width - 1);
        const legMarginPx = Math.max(4, width * 0.06);
        if (
          opaque[nIdx] &&
          ny > hipRow &&
          (propSideMask[nIdx] === lbl ||
            (!hasLeftProp && lbl === 2 && nx < Math.min(torsoLeftCol - 2, footLCol - legMarginPx)) ||
            (!hasRightProp && lbl === 3 && nx > Math.max(torsoRightCol + 2, footRCol + legMarginPx)))
        ) {
          stepCost = 1;
        }
        // Prevent arm <-> leg bridging across cane/boot contact
        if (propSideMask[nIdx] > 0 && lbl !== propSideMask[nIdx]) stepCost += 48;
        if (ny > hipRow + 2 && !propSideMask[nIdx] && ((hasLeftProp && lbl === 2) || (hasRightProp && lbl === 3))) {
          stepCost += 48;
        } else if (
          ny > hipRow &&
          !propSideMask[nIdx] &&
          ((lbl === 2 && nx >= footLCol - legMarginPx) || (lbl === 3 && nx <= footRCol + legMarginPx))
        ) {
          stepCost += 28;
        }
        if (propSideMask[cur] > 0 && ny > hipRow && !propSideMask[nIdx] && (lbl === 2 || lbl === 3)) {
          stepCost += 48;
        }
        if (lbl === 0 && (ny > neckRow + 1 || nx < headMinCol - 2 || nx > headMaxCol + 2)) stepCost += 18;
        if (lbl !== 0 && ny < neckRow - 1 && nx >= headMinCol && nx <= headMaxCol) stepCost += 18;
        if (lbl === 1 && (nx < torsoLeftCol - 1 || nx > torsoRightCol + 1)) stepCost += 18;
        if (lbl === 1 && ny > hipRow + 2 && Math.abs(nx - midCol) > 3) stepCost += 14;
        if (lbl === 2 && nx > torsoLeftCol + 1) stepCost += 14;
        if (lbl === 3 && nx < torsoRightCol - 1) stepCost += 14;
        if ((lbl === 4 || lbl === 5) && ny < hipRow - 1) stepCost += 12;
        if (lbl === 4 && nx > midCol + 2) stepCost += 12;
        if (lbl === 5 && nx < midCol - 2) stepCost += 12;

        const nd = c + stepCost;
        if (nd < dist[nIdx] && nd < MAX_COST) {
          dist[nIdx] = nd;
          labels[nIdx] = lbl;
          insertDialBucket(nIdx, nd);
        }
      };

      relax(cx - 1, cy);
      relax(cx + 1, cy);
      relax(cx, cy - 1);
      relax(cx, cy + 1);
    }
  }

  const counts: Record<LimbPartId, number> = {
    head: 0,
    torso: 0,
    arm_l: 0,
    arm_r: 0,
    leg_l: 0,
    leg_r: 0,
  };
  for (let i = 0; i < N; i++) {
    if (!opaque[i]) continue;
    let lbl = labels[i];
    if (lbl < 0 || lbl >= PART_ORDER.length) {
      lbl = 1;
      labels[i] = 1;
    }
    counts[PART_ORDER[lbl]]++;
  }

  return { labels, counts };
}

// ============================================================================
// 4. FACE EYE DETECTOR & ON-DEMAND NIGHT HALO BAKER
// ============================================================================

function computeHeadGrainSigma(
  srcRgba: Uint8ClampedArray,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): number {
  const sx0 = Math.max(1, x0 + 1);
  const sx1 = Math.min(width - 2, x1 - 1);
  const sy0 = Math.max(1, y0 + 1);
  const sy1 = Math.min(height - 2, y1 - 1);
  if (sx1 <= sx0 || sy1 <= sy0) return 0;

  const diffs: number[] = [];
  const step = sx1 - sx0 > 120 || sy1 - sy0 > 120 ? 2 : 1;
  for (let y = sy0; y <= sy1; y += step) {
    for (let x = sx0; x <= sx1; x += step) {
      const o = (y * width + x) * 4;
      if (srcRgba[o + 3] < 128) continue;
      let lumSum = 0;
      let minL = 255;
      let maxL = 0;
      let valid = true;
      for (let dy = -1; dy <= 1 && valid; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const no = ((y + dy) * width + (x + dx)) * 4;
          if (srcRgba[no + 3] < 128) {
            valid = false;
            break;
          }
          const l = 0.299 * srcRgba[no] + 0.587 * srcRgba[no + 1] + 0.114 * srcRgba[no + 2];
          lumSum += l;
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
        }
      }
      if (!valid || maxL - minL > 65) continue;
      const centerL = 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
      diffs.push(Math.abs(centerL - lumSum / 9));
    }
  }
  if (diffs.length <= 16) return 0;
  diffs.sort((a, b) => a - b);
  const med = diffs[diffs.length >> 1];
  const p75 = diffs[Math.floor(diffs.length * 0.75)];
  return Math.max(med * 1.4826, p75 * 1.05);
}

function smoothRoiGaussianSigma12(
  srcRgba: Uint8ClampedArray,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): Uint8ClampedArray {
  const rw = Math.max(1, x1 - x0 + 1);
  const rh = Math.max(1, y1 - y0 + 1);
  const k = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136];
  const tmp = new Float32Array(rw * rh * 4);
  const out = new Uint8ClampedArray(rw * rh * 4);

  for (let ly = 0; ly < rh; ly++) {
    const sy = Math.max(0, Math.min(height - 1, y0 + ly));
    for (let lx = 0; lx < rw; lx++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sa = 0;
      for (let d = -2; d <= 2; d++) {
        const sx = Math.max(0, Math.min(width - 1, x0 + lx + d));
        const o = (sy * width + sx) * 4;
        const wt = k[d + 2];
        sr += srcRgba[o] * wt;
        sg += srcRgba[o + 1] * wt;
        sb += srcRgba[o + 2] * wt;
        sa += srcRgba[o + 3] * wt;
      }
      const to = (ly * rw + lx) * 4;
      tmp[to] = sr;
      tmp[to + 1] = sg;
      tmp[to + 2] = sb;
      tmp[to + 3] = sa;
    }
  }

  for (let ly = 0; ly < rh; ly++) {
    for (let lx = 0; lx < rw; lx++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sa = 0;
      for (let d = -2; d <= 2; d++) {
        const ny = Math.max(0, Math.min(rh - 1, ly + d));
        const to = (ny * rw + lx) * 4;
        const wt = k[d + 2];
        sr += tmp[to] * wt;
        sg += tmp[to + 1] * wt;
        sb += tmp[to + 2] * wt;
        sa += tmp[to + 3] * wt;
      }
      const oo = (ly * rw + lx) * 4;
      out[oo] = Math.round(sr);
      out[oo + 1] = Math.round(sg);
      out[oo + 2] = Math.round(sb);
      out[oo + 3] = Math.round(sa);
    }
  }
  return out;
}

export function detectFaceEyesFromPixels(
  srcRgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy,
  opts?: DetectFaceEyesOptions
): DetectedEyes {
  const fallback: DetectedEyes = {
    found: false,
    left: { x: anatomy.headCenterX - 0.065, y: anatomy.headCenterY - 0.015 },
    right: { x: anatomy.headCenterX + 0.065, y: anatomy.headCenterY - 0.015 },
    radius: 0.024,
    eyeMode: 'none',
    eyeList: [],
  };
  if (width < 24 || height < 24) return fallback;

  const cxPx = Math.round(anatomy.headCenterX * width);
  const spanX = Math.max(6, Math.round(width * 0.14));

  const headTopPx = Math.max(2, Math.floor(height * 0.03));
  const headBotPx = Math.min(height - 3, Math.ceil(anatomy.headEndV * height));

  const boxHalfW = Math.max(spanX, Math.round(width * 0.2));
  const boxX0 = Math.max(1, cxPx - boxHalfW);
  const boxX1 = Math.min(width - 2, cxPx + boxHalfW);
  const boxY0 = headTopPx;
  const boxY1 = headBotPx;
  const bw = boxX1 - boxX0 + 1;
  const bh = boxY1 - boxY0 + 1;
  const headArea = Math.max(64, bw * bh);

  // Guard 9C: separable sigma = 1.2px Gaussian pre-filter on head ROI when grainSigma > 6.5
  const grainSigma =
    opts?.grainSigma ?? computeHeadGrainSigma(srcRgba, width, height, boxX0, boxY0, boxX1, boxY1);
  const smoothRoi =
    grainSigma > 6.5 && bw >= 8 && bh >= 8
      ? smoothRoiGaussianSigma12(srcRgba, width, height, boxX0, boxY0, boxX1, boxY1)
      : null;

  const samplePixel = (px: number, py: number): [number, number, number, number] => {
    if (smoothRoi && px >= boxX0 && px <= boxX1 && py >= boxY0 && py <= boxY1) {
      const o = ((py - boxY0) * bw + (px - boxX0)) * 4;
      return [smoothRoi[o], smoothRoi[o + 1], smoothRoi[o + 2], smoothRoi[o + 3]];
    }
    const o = (py * width + px) * 4;
    return [srcRgba[o], srcRgba[o + 1], srcRgba[o + 2], srcRgba[o + 3]];
  };

  // Estimate anterior beak/snout protrusion in head box for lateral avian/quadruped exemption
  let beakProtrusionRatio = opts?.beakProtrusionRatio ?? 0;
  if (opts?.beakProtrusionRatio === undefined && bw >= 8 && bh >= 8) {
    let maxColH = 0;
    let hMinX = boxX1 + 1;
    let hMaxX = boxX0 - 1;
    const colHs = new Int32Array(bw);
    for (let lx = 0; lx < bw; lx++) {
      const px = boxX0 + lx;
      let ch = 0;
      for (let py = boxY0; py <= boxY1; py++) {
        if (samplePixel(px, py)[3] >= 48) ch++;
      }
      colHs[lx] = ch;
      if (ch > 0) {
        if (px < hMinX) hMinX = px;
        if (px > hMaxX) hMaxX = px;
        if (ch > maxColH) maxColH = ch;
      }
    }
    if (maxColH >= 6 && hMaxX > hMinX + 4) {
      let cSum = 0;
      let cCnt = 0;
      for (let lx = 0; lx < bw; lx++) {
        if (colHs[lx] >= maxColH * 0.85) {
          cSum += boxX0 + lx;
          cCnt++;
        }
      }
      const cranCx = cCnt > 0 ? cSum / cCnt : (hMinX + hMaxX) * 0.5;
      const lSp = cranCx - hMinX;
      const rSp = hMaxX - cranCx;
      const cranHalf = Math.min(lSp, rSp, bh * 0.62);
      const prot = Math.max(0, Math.max(lSp, rSp) - cranHalf);
      const ratio = prot / Math.max(8, cranHalf * 2);
      if (ratio > 0.22) {
        const rightSide = rSp >= lSp;
        const tipX0 = rightSide ? Math.max(hMinX, Math.round(hMaxX - prot * 0.55)) : hMinX;
        const tipX1 = rightSide ? hMaxX : Math.min(hMaxX, Math.round(hMinX + prot * 0.55));
        let tipMaxH = 0;
        for (let x = tipX0; x <= tipX1; x++) {
          const lx = x - boxX0;
          if (lx >= 0 && lx < bw && colHs[lx] > tipMaxH) tipMaxH = colHs[lx];
        }
        if (tipMaxH > 0 && tipMaxH <= maxColH * 0.68) {
          beakProtrusionRatio = ratio;
        }
      }
    }
  }

  let faceStartRow = Math.max(headTopPx, Math.floor((anatomy.headCenterY - 0.08) * height));
  let faceEndRow = Math.min(headBotPx, Math.ceil((anatomy.headCenterY + 0.06) * height));

  let bestRunTop = -1;
  let bestRunBot = -1;
  let curRunTop = -1;
  const faceScanHalfW = Math.max(4, Math.round(width * 0.09));
  for (let y = headTopPx; y <= headBotPx; y++) {
    let brightCnt = 0;
    let totalCnt = 0;
    for (let x = Math.max(1, cxPx - faceScanHalfW); x <= Math.min(width - 2, cxPx + faceScanHalfW); x++) {
      const [r, g, b, a] = samplePixel(x, y);
      if (a < 140) continue;
      totalCnt++;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      if (lum > 165) brightCnt++;
    }
    const isBrightRow = totalCnt > 3 && brightCnt / totalCnt > 0.34;
    if (isBrightRow) {
      if (curRunTop === -1) curRunTop = y;
      if (y - curRunTop > bestRunBot - bestRunTop) {
        bestRunTop = curRunTop;
        bestRunBot = y;
      }
    } else {
      curRunTop = -1;
    }
  }
  const hasBrightFaceFill = bestRunTop >= 0 && bestRunBot - bestRunTop >= Math.max(10, height * 0.07);
  if (hasBrightFaceFill) {
    const faceH = bestRunBot - bestRunTop;
    faceStartRow = Math.max(headTopPx, bestRunTop + Math.round(faceH * 0.08));
    faceEndRow = Math.min(headBotPx, bestRunTop + Math.round(faceH * 0.56));
  }

  const yMin = faceStartRow;
  const yMax = Math.max(yMin + 4, faceEndRow);

  // Guard 3B: Dual-polarity LED visor pass (lum > 170 || sat > 65 inside dark visor lum < 95, spanX > 0.20 * headW)
  if (bw >= 8 && bh >= 8) {
    const vVis = new Uint8Array(bw * bh);
    const vQueue = new Int32Array(bw * bh);
    let headDrawnW = 0;
    for (let ly = Math.floor(bh * 0.2); ly <= Math.ceil(bh * 0.6); ly++) {
      const py = boxY0 + ly;
      let rMin = boxX1;
      let rMax = boxX0;
      for (let px = boxX0; px <= boxX1; px++) {
        if (samplePixel(px, py)[3] >= 120) {
          if (px < rMin) rMin = px;
          if (px > rMax) rMax = px;
        }
      }
      if (rMax >= rMin && rMax - rMin + 1 > headDrawnW) headDrawnW = rMax - rMin + 1;
    }
    const effectiveHeadW = Math.max(10, headDrawnW || bw);
    const visorY0 = Math.floor(bh * 0.08);
    const visorY1 = Math.ceil(bh * 0.78);
    let bestVisor: { minX: number; maxX: number; minY: number; maxY: number; area: number } | null = null;

    for (let ly = visorY0; ly <= visorY1; ly++) {
      const py = boxY0 + ly;
      for (let lx = 1; lx < bw - 1; lx++) {
        const idx = ly * bw + lx;
        if (vVis[idx]) continue;
        const [r, g, b, a] = samplePixel(boxX0 + lx, py);
        if (a < 140 || 0.299 * r + 0.587 * g + 0.114 * b >= 95) continue;
        vVis[idx] = 1;
        let qh = 0;
        let qt = 0;
        vQueue[qt++] = idx;
        let vMinX = boxX0 + lx;
        let vMaxX = vMinX;
        let vMinY = py;
        let vMaxY = py;
        let area = 0;
        let touchesTopBot = false;
        while (qh < qt) {
          const cur = vQueue[qh++];
          const clx = cur % bw;
          const cly = (cur - clx) / bw;
          const cpx = boxX0 + clx;
          const cpy = boxY0 + cly;
          area++;
          if (cpx < vMinX) vMinX = cpx;
          if (cpx > vMaxX) vMaxX = cpx;
          if (cpy < vMinY) vMinY = cpy;
          if (cpy > vMaxY) vMaxY = cpy;
          if (cly === 0 || cly === bh - 1) touchesTopBot = true;
          for (let dy = -1; dy <= 1; dy++) {
            const nly = cly + dy;
            if (nly < visorY0 || nly > visorY1) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nlx = clx + dx;
              if (nlx < 0 || nlx >= bw) continue;
              const ni = nly * bw + nlx;
              if (vVis[ni]) continue;
              const [nr, ng, nb, na] = samplePixel(boxX0 + nlx, boxY0 + nly);
              if (na >= 140 && 0.299 * nr + 0.587 * ng + 0.114 * nb < 95) {
                vVis[ni] = 1;
                vQueue[qt++] = ni;
              }
            }
          }
        }
        const vw = vMaxX - vMinX + 1;
        const vh = vMaxY - vMinY + 1;
        const fillR = area / Math.max(1, vw * vh);
        if (
          !touchesTopBot &&
          vw > effectiveHeadW * 0.20 &&
          vh >= 5 &&
          vw > vh * 1.1 &&
          fillR > 0.35 &&
          (!bestVisor || area > bestVisor.area)
        ) {
          bestVisor = { minX: vMinX, maxX: vMaxX, minY: vMinY, maxY: vMaxY, area };
        }
      }
    }

    if (bestVisor) {
      const vw = bestVisor.maxX - bestVisor.minX + 1;
      const vh = bestVisor.maxY - bestVisor.minY + 1;
      const ledVis = new Uint8Array(vw * vh);
      const ledQ = new Int32Array(vw * vh);
      const leds: Array<{ cx: number; cy: number; r: number; area: number }> = [];
      for (let vy = 0; vy < vh; vy++) {
        for (let vx = 0; vx < vw; vx++) {
          const lIdx = vy * vw + vx;
          if (ledVis[lIdx]) continue;
          const [r, g, b, a] = samplePixel(bestVisor.minX + vx, bestVisor.minY + vy);
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          const sat = Math.max(r, g, b) - Math.min(r, g, b);
          if (a < 140 || (lum <= 170 && sat <= 65)) continue;
          ledVis[lIdx] = 1;
          let qh = 0;
          let qt = 0;
          ledQ[qt++] = lIdx;
          let sx = 0;
          let sy = 0;
          let area = 0;
          let minX = bestVisor.minX + vx;
          let maxX = minX;
          let minY = bestVisor.minY + vy;
          let maxY = minY;
          let touchesEdge = false;
          while (qh < qt) {
            const cur = ledQ[qh++];
            const cvx = cur % vw;
            const cvy = (cur - cvx) / vw;
            const cpx = bestVisor.minX + cvx;
            const cpy = bestVisor.minY + cvy;
            sx += cpx;
            sy += cpy;
            area++;
            if (cpx < minX) minX = cpx;
            if (cpx > maxX) maxX = cpx;
            if (cpy < minY) minY = cpy;
            if (cpy > maxY) maxY = cpy;
            if (cvx === 0 || cvx === vw - 1 || cvy === 0 || cvy === vh - 1) touchesEdge = true;
            for (let dy = -1; dy <= 1; dy++) {
              const nvy = cvy + dy;
              if (nvy < 0 || nvy >= vh) continue;
              for (let dx = -1; dx <= 1; dx++) {
                if (dx === 0 && dy === 0) continue;
                const nvx = cvx + dx;
                if (nvx < 0 || nvx >= vw) continue;
                const ni = nvy * vw + nvx;
                if (ledVis[ni]) continue;
                const [nr, ng, nb, na] = samplePixel(bestVisor.minX + nvx, bestVisor.minY + nvy);
                const nLum = 0.299 * nr + 0.587 * ng + 0.114 * nb;
                const nSat = Math.max(nr, ng, nb) - Math.min(nr, ng, nb);
                if (na >= 140 && (nLum > 170 || nSat > 65)) {
                  ledVis[ni] = 1;
                  ledQ[qt++] = ni;
                }
              }
            }
          }
          if (!touchesEdge && area >= 2 && area <= bestVisor.area * 0.45) {
            const rad = Math.max(
              0.014,
              Math.min(0.05, (Math.max(maxX - minX + 1, maxY - minY + 1) * 0.5) / Math.max(width, height))
            );
            leds.push({ cx: sx / area / width, cy: sy / area / height, r: rad, area });
          }
        }
      }
      if (leds.length >= 1) {
        // Distinguish dark robot visor + bright LEDs from clear glasses frames enclosing skin pockets + dark pupils
        let hasDarkPupilInsideLed = false;
        let lowSatLedCount = 0;
        for (let li = 0; li < leds.length; li++) {
          const lCx = Math.round(leds[li].cx * width);
          const lCy = Math.round(leds[li].cy * height);
          const lRad = Math.max(2, Math.round(leds[li].r * Math.max(width, height)));
          let darkInside = 0;
          let satSum = 0;
          let pxCnt = 0;
          for (let py = Math.max(bestVisor.minY, lCy - lRad); py <= Math.min(bestVisor.maxY, lCy + lRad); py++) {
            for (let px = Math.max(bestVisor.minX, lCx - lRad); px <= Math.min(bestVisor.maxX, lCx + lRad); px++) {
              const [r, g, b, a] = samplePixel(px, py);
              if (a < 120) continue;
              pxCnt++;
              const lum = 0.299 * r + 0.587 * g + 0.114 * b;
              satSum += Math.max(r, g, b) - Math.min(r, g, b);
              if (lum < 110) darkInside++;
            }
          }
          if (darkInside >= 2) hasDarkPupilInsideLed = true;
          if (pxCnt > 0 && satSum / pxCnt < 50) lowSatLedCount++;
        }
        // Check if cheek directly below visor has warm skin matching low-sat bright pockets
        let matchesCheekSkin = false;
        if (lowSatLedCount === leds.length && bestVisor.maxY + 3 <= boxY1) {
          const cheekY = Math.min(boxY1, bestVisor.maxY + 3);
          const [cr, cg, cb, ca] = samplePixel(cxPx, cheekY);
          const [lr, lg, lb, la] = samplePixel(
            Math.round(leds[0].cx * width),
            Math.round(leds[0].cy * height)
          );
          if (
            ca >= 140 &&
            la >= 140 &&
            Math.hypot(cr - lr, cg - lg, cb - lb) < 42
          ) {
            matchesCheekSkin = true;
          }
        }
        if (!hasDarkPupilInsideLed && !matchesCheekSkin) {
          leds.sort((a, b) => a.cx - b.cx);
          const eyeList = leds.map((l) => ({ x: l.cx, y: l.cy, r: l.r, polarity: 'led_visor' }));
          const lEye = leds[0];
          const rEye = leds[leds.length - 1];
          return {
            found: true,
            left: { x: lEye.cx, y: lEye.cy },
            right: { x: rEye.cx, y: rEye.cy },
            radius: Math.max(lEye.r, rEye.r),
            eyeMode: leds.length > 2 ? 'multi' : 'led_visor',
            eyeList,
          };
        }
      }
    }
  }

  // Check if a dark component bridges the midline (cyclops, glasses, sunglasses) before bright-fill fast path
  let hasMidlineDarkBridge = false;
  for (let y = yMin; y <= yMax && !hasMidlineDarkBridge; y++) {
    let midRun = 0;
    for (let x = Math.max(1, cxPx - 2); x <= Math.min(width - 2, cxPx + 2); x++) {
      const [r, g, b, a] = samplePixel(x, y);
      if (a >= 120 && 0.299 * r + 0.587 * g + 0.114 * b < 110) midRun++;
    }
    if (midRun >= 4) hasMidlineDarkBridge = true;
  }

  const findDarkEyeDot = (x0: number, x1: number): { x: number; y: number; count: number } => {
    let sx = 0;
    let sy = 0;
    let cnt = 0;
    const lx0 = Math.max(1, x0);
    const lx1 = Math.min(width - 2, x1);
    for (let y = yMin; y <= yMax; y++) {
      for (let x = lx0; x <= lx1; x++) {
        const [r, g, b, a] = samplePixel(x, y);
        if (a < 140) continue;
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (lum < 110) {
          const [lr, lg, lb, la] = samplePixel(Math.max(0, x - 3), y);
          const [rr, rg, rb, ra] = samplePixel(Math.min(width - 1, x + 3), y);
          const lBright = la > 140 && lr + lg + lb > 420;
          const rBright = ra > 140 && rr + rg + rb > 420;
          const weight = lBright || rBright ? 3 : 1;
          sx += x * weight;
          sy += y * weight;
          cnt += weight;
        }
      }
    }
    if (cnt < 3 || cnt > (yMax - yMin + 1) * (lx1 - lx0 + 1) * 1.45) {
      return { x: 0, y: 0, count: 0 };
    }
    return { x: sx / cnt / width, y: sy / cnt / height, count: cnt };
  };

  const allowLateral =
    beakProtrusionRatio > 0.22 ||
    opts?.creatureClass === 'avian_winged' ||
    opts?.creatureClass === 'quadruped';

  if (hasBrightFaceFill && !hasMidlineDarkBridge && !allowLateral) {
    const innerSpan = Math.max(5, Math.round(width * 0.095));
    const leftEye = findDarkEyeDot(cxPx - innerSpan, cxPx - 2);
    const rightEye = findDarkEyeDot(cxPx + 2, cxPx + innerSpan);

    if (leftEye.count >= 3 && rightEye.count >= 3) {
      const avgY = (leftEye.y + rightEye.y) * 0.5;
      if (Math.abs(leftEye.y - rightEye.y) < 0.06 && rightEye.x - leftEye.x > 0.032) {
        const approxR = Math.max(
          0.018,
          Math.min(0.034, (Math.sqrt((leftEye.count + rightEye.count) * 0.25) / Math.max(width, height)) * 0.85)
        );
        return {
          found: true,
          left: { x: leftEye.x, y: avgY },
          right: { x: rightEye.x, y: avgY },
          radius: approxR,
          eyeMode: 'pair',
          eyeList: [
            { x: leftEye.x, y: avgY, r: approxR, polarity: 'dark' },
            { x: rightEye.x, y: avgY, r: approxR, polarity: 'dark' },
          ],
        };
      }
    }

    const wideL = findDarkEyeDot(cxPx - spanX, cxPx - 2);
    const wideR = findDarkEyeDot(cxPx + 2, cxPx + spanX);
    if (wideL.count >= 3 && wideR.count >= 3) {
      const avgY = (wideL.y + wideR.y) * 0.5;
      if (Math.abs(wideL.y - wideR.y) < 0.06 && wideR.x - wideL.x > 0.04) {
        return {
          found: true,
          left: { x: wideL.x, y: avgY },
          right: { x: wideR.x, y: avgY },
          radius: 0.024,
          eyeMode: 'pair',
          eyeList: [
            { x: wideL.x, y: avgY, r: 0.024, polarity: 'dark' },
            { x: wideR.x, y: avgY, r: 0.024, polarity: 'dark' },
          ],
        };
      }
    }
  }

  // Connected-component dark eye-dot / eye-circle detector supporting BOTH transparent-interior
  // hand-drawn faces (a < 24 surrounding dark lum < 110 eyes), anime eyes (`0.18 * headArea`),
  // cyclops, glasses, and lateral avian/quadruped eyes.
  if (bw >= 8 && bh >= 8) {
    const visited = new Uint8Array(bw * bh);
    const queue = new Int32Array(bw * bh);
    const maxEyeW = Math.max(7, Math.round(bw * 0.48));
    const maxEyeH = Math.max(7, Math.round(bh * 0.48));
    const maxEyeArea = Math.max(48, Math.round(headArea * 0.18));
    const mouthCutoffY =
      anatomy.mouthY > anatomy.headCenterY
        ? Math.min(boxY1, Math.round((anatomy.mouthY - 0.012) * height))
        : boxY0 + Math.round(bh * 0.82);

    const isDarkPixel = (px: number, py: number): boolean => {
      if (px < 0 || px >= width || py < 0 || py >= height) return false;
      const [r, g, b, a] = samplePixel(px, py);
      if (a < 120) return false;
      return 0.299 * r + 0.587 * g + 0.114 * b < 110;
    };

    const isClearSurround = (px: number, py: number): boolean => {
      if (px < 0 || px >= width || py < 0 || py >= height) return false;
      const [r, g, b, a] = samplePixel(px, py);
      if (a < 24) return true;
      if (a >= 140) {
        return 0.299 * r + 0.587 * g + 0.114 * b > 155;
      }
      return false;
    };

    interface EyeCand {
      cx: number;
      cy: number;
      area: number;
      w: number;
      h: number;
      circularity: number;
    }
    const leftCands: EyeCand[] = [];
    const rightCands: EyeCand[] = [];
    const allCands: EyeCand[] = [];
    let cyclopsCand: EyeCand | null = null;
    let glassesResult: DetectedEyes | null = null;

    for (let ly = 0; ly < bh; ly++) {
      const py = boxY0 + ly;
      for (let lx = 0; lx < bw; lx++) {
        const lIdx = ly * bw + lx;
        if (visited[lIdx]) continue;
        const px = boxX0 + lx;
        if (!isDarkPixel(px, py)) continue;

        visited[lIdx] = 1;
        let qh = 0;
        let qt = 0;
        queue[qt++] = lIdx;
        let sumX = 0;
        let sumY = 0;
        let area = 0;
        let perim = 0;
        let minX = px;
        let maxX = px;
        let minY = py;
        let maxY = py;
        let touchesLR = false;
        let touchesTB = false;

        while (qh < qt) {
          const cur = queue[qh++];
          const clx = cur % bw;
          const cly = (cur - clx) / bw;
          const cpx = boxX0 + clx;
          const cpy = boxY0 + cly;
          sumX += cpx;
          sumY += cpy;
          area++;
          if (cpx < minX) minX = cpx;
          if (cpx > maxX) maxX = cpx;
          if (cpy < minY) minY = cpy;
          if (cpy > maxY) maxY = cpy;
          if (clx === 0 || clx === bw - 1) touchesLR = true;
          if (cly === 0 || cly === bh - 1) touchesTB = true;

          let cardPerim = 0;
          if (clx === 0 || !isDarkPixel(cpx - 1, cpy)) cardPerim++;
          if (clx === bw - 1 || !isDarkPixel(cpx + 1, cpy)) cardPerim++;
          if (cly === 0 || !isDarkPixel(cpx, cpy - 1)) cardPerim++;
          if (cly === bh - 1 || !isDarkPixel(cpx, cpy + 1)) cardPerim++;
          if (cardPerim > 0) perim++;

          for (let dy = -1; dy <= 1; dy++) {
            const nly = cly + dy;
            if (nly < 0 || nly >= bh) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nlx = clx + dx;
              if (nlx < 0 || nlx >= bw) continue;
              const nIdx = nly * bw + nlx;
              if (visited[nIdx]) continue;
              if (isDarkPixel(boxX0 + nlx, boxY0 + nly)) {
                visited[nIdx] = 1;
                queue[qt++] = nIdx;
              }
            }
          }
        }

        const cw = maxX - minX + 1;
        const ch = maxY - minY + 1;
        const ccx = sumX / area;
        const ccy = sumY / area;
        const circularity = (4 * Math.PI * area) / Math.max(1, perim * perim);
        const straddlesMidline = minX < cxPx - 2 && maxX > cxPx + 2;

        // Midline exemption 1: Dual-lens glasses / sunglasses pockets
        if (
          !glassesResult &&
          straddlesMidline &&
          !touchesLR &&
          !touchesTB &&
          ccy <= mouthCutoffY &&
          cw >= bw * 0.34 &&
          ch >= 6 &&
          ch <= bh * 0.55
        ) {
          const padX = Math.max(2, Math.round(cw * 0.08));
          const padY = Math.max(2, Math.round(ch * 0.18));
          const lPocket = {
            minX: minX + padX,
            minY: minY + padY,
            maxX: Math.floor(cxPx - padX),
            maxY: maxY - padY,
          };
          const rPocket = {
            minX: Math.ceil(cxPx + padX),
            minY: minY + padY,
            maxX: maxX - padX,
            maxY: maxY - padY,
          };
          if (
            lPocket.maxX > lPocket.minX + 2 &&
            rPocket.maxX > rPocket.minX + 2 &&
            lPocket.maxY > lPocket.minY + 1
          ) {
            const measurePocket = (p: typeof lPocket) => {
              const lums: number[] = [];
              let bestDarkX = 0;
              let bestDarkY = 0;
              let darkCnt = 0;
              for (let y = p.minY; y <= p.maxY; y++) {
                for (let x = p.minX; x <= p.maxX; x++) {
                  const [r, g, b, a] = samplePixel(x, y);
                  if (a < 80) continue;
                  const l = 0.299 * r + 0.587 * g + 0.114 * b;
                  lums.push(l);
                  if (l < 115) {
                    bestDarkX += x;
                    bestDarkY += y;
                    darkCnt++;
                  }
                }
              }
              if (lums.length === 0) return { p75: 0, count: 0, dotX: (p.minX + p.maxX) * 0.5, dotY: (p.minY + p.maxY) * 0.5 };
              lums.sort((a, b) => a - b);
              return {
                p75: lums[Math.floor(lums.length * 0.75)],
                count: lums.length,
                dotX: darkCnt >= 2 ? bestDarkX / darkCnt : (p.minX + p.maxX) * 0.5,
                dotY: darkCnt >= 2 ? bestDarkY / darkCnt : (p.minY + p.maxY) * 0.5,
              };
            };
            const lp = measurePocket(lPocket);
            const rp = measurePocket(rPocket);
            let bridgeH = 0;
            for (let y = minY; y <= maxY; y++) {
              const [r, g, b, a] = samplePixel(cxPx, y);
              if (a >= 120 && 0.299 * r + 0.587 * g + 0.114 * b < 100) bridgeH++;
            }
            if (lp.count >= 6 && rp.count >= 6 && bridgeH > 0 && bridgeH <= ch * 0.48) {
              const avgLensLum = (lp.p75 + rp.p75) * 0.5;
              if (avgLensLum < 105) {
                glassesResult = { ...fallback, eyeMode: 'none', eyeList: [] };
              } else {
                const rad = Math.max(0.018, Math.min(0.04, (ch * 0.32) / Math.max(width, height)));
                const lPt = { x: lp.dotX / width, y: lp.dotY / height };
                const rPt = { x: rp.dotX / width, y: rp.dotY / height };
                glassesResult = {
                  found: true,
                  left: lPt,
                  right: rPt,
                  radius: rad,
                  eyeMode: 'pair',
                  eyeList: [
                    { x: lPt.x, y: lPt.y, r: rad, polarity: 'dark' },
                    { x: rPt.x, y: rPt.y, r: rad, polarity: 'dark' },
                  ],
                };
              }
            }
          }
        }

        const edgeBlocked = allowLateral ? touchesTB : touchesLR || touchesTB;
        if (
          edgeBlocked ||
          area < 3 ||
          area > maxEyeArea ||
          cw > maxEyeW ||
          ch > maxEyeH ||
          Math.max(cw, ch) / Math.max(1, Math.min(cw, ch)) > 2.8
        ) {
          continue;
        }
        if (ccy > mouthCutoffY) continue;

        const rCx = Math.round(ccx);
        const rCy = Math.round(ccy);
        let clearCount = 0;
        if (isClearSurround(minX - 2, rCy)) clearCount++;
        if (isClearSurround(maxX + 2, rCy)) clearCount++;
        if (isClearSurround(rCx, minY - 2)) clearCount++;
        if (isClearSurround(rCx, maxY + 2)) clearCount++;

        // Midline exemption 2: Central Cyclops eye (4*pi*A/P^2 > 0.42)
        if (straddlesMidline) {
          if (
            Math.abs(ccx - cxPx) <= bw * 0.14 &&
            area >= 12 &&
            ch >= 4 &&
            cw / Math.max(1, ch) <= 2.2 &&
            circularity > 0.42 &&
            clearCount >= 2
          ) {
            const cCand: EyeCand = { cx: ccx, cy: ccy, area, w: cw, h: ch, circularity };
            if (!cyclopsCand || area * circularity > cyclopsCand.area * cyclopsCand.circularity) {
              cyclopsCand = cCand;
            }
          }
          continue;
        }

        if (clearCount < (allowLateral ? 2 : 3)) continue;

        const cand: EyeCand = { cx: ccx, cy: ccy, area, w: cw, h: ch, circularity };
        allCands.push(cand);
        if (ccx < cxPx - 1) leftCands.push(cand);
        else if (ccx > cxPx + 1) rightCands.push(cand);
      }
    }

    if (glassesResult) {
      return glassesResult;
    }

    const targetY = hasBrightFaceFill
      ? bestRunTop + (bestRunBot - bestRunTop) * 0.34
      : anatomy.headCenterY * height;
    let bestScore = Infinity;
    let bestL: EyeCand | null = null;
    let bestR: EyeCand | null = null;
    const maxSymErr = allowLateral ? 0.24 : 0.08;
    const maxSizeRatio = allowLateral ? 4.5 : 4.2;

    for (const l of leftCands) {
      for (const r of rightCands) {
        const sepX = (r.cx - l.cx) / width;
        const dy = Math.abs(l.cy - r.cy) / height;
        if (sepX <= 0.032 || sepX > 0.34 || dy >= 0.065) continue;
        const sizeRatio = Math.max(l.area, r.area) / Math.max(1, Math.min(l.area, r.area));
        if (sizeRatio > maxSizeRatio) continue;
        const symErr = Math.abs((l.cx + r.cx) * 0.5 - cxPx) / width;
        if (symErr > maxSymErr) continue;
        const yDist = Math.abs((l.cy + r.cy) * 0.5 - targetY) / height;
        const score = dy * 4 + symErr * 2.5 + yDist * 1.6 + Math.abs(sepX - 0.12) * 0.4;
        if (score < bestScore) {
          bestScore = score;
          bestL = l;
          bestR = r;
        }
      }
    }

    if (bestL && bestR) {
      const avgY = ((bestL.cy + bestR.cy) * 0.5) / height;
      const avgDim = (bestL.w + bestL.h + bestR.w + bestR.h) * 0.25;
      const approxR = Math.max(0.018, Math.min(0.065, (avgDim * 0.55) / Math.max(width, height)));
      const lPt = { x: bestL.cx / width, y: avgY };
      const rPt = { x: bestR.cx / width, y: avgY };
      return {
        found: true,
        left: lPt,
        right: rPt,
        radius: approxR,
        eyeMode: 'pair',
        eyeList: [
          { x: lPt.x, y: lPt.y, r: approxR, polarity: 'dark' },
          { x: rPt.x, y: rPt.y, r: approxR, polarity: 'dark' },
        ],
      };
    }

    // Guard 6A: Cyclops single eye (suppresses 2-eye fallback)
    if (cyclopsCand) {
      const cPt = { x: cyclopsCand.cx / width, y: cyclopsCand.cy / height };
      const cR = Math.max(
        0.02,
        Math.min(0.08, (Math.max(cyclopsCand.w, cyclopsCand.h) * 0.52) / Math.max(width, height))
      );
      return {
        found: true,
        left: cPt,
        right: cPt,
        radius: cR,
        eyeMode: 'cyclops',
        eyeList: [{ x: cPt.x, y: cPt.y, r: cR, polarity: 'dark' }],
      };
    }

    // Guard 4A: Lateral avian/quadruped single-eye return when beak/snout protrusion > 0.22
    if (allowLateral && allCands.length >= 1) {
      allCands.sort((a, b) => b.area - a.area);
      const lat = allCands[0];
      const latPt = { x: lat.cx / width, y: lat.cy / height };
      const latR = Math.max(
        0.018,
        Math.min(0.055, (Math.max(lat.w, lat.h) * 0.52) / Math.max(width, height))
      );
      return {
        found: true,
        left: latPt,
        right: latPt,
        radius: latR,
        eyeMode: 'lateral',
        eyeList: [{ x: latPt.x, y: latPt.y, r: latR, polarity: 'dark' }],
      };
    }
  }
  return fallback;
}

/** Lazy on-demand night halo baker (invoked ONLY if a night fallback getter is actually read!) */
function bakeNightHaloRGBA(
  srcBuf: Uint8ClampedArray,
  w: number,
  h: number,
  haloRadius: number,
  farTint: boolean
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(w * h * 4);
  if (w <= 0 || h <= 0 || srcBuf.length < w * h * 4) return out;

  const hMax = new Uint8Array(w * h);
  const dil = new Uint8Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let mx = 0;
      const sx0 = Math.max(0, x - haloRadius);
      const sx1 = Math.min(w - 1, x + haloRadius);
      for (let sx = sx0; sx <= sx1; sx++) {
        const a = srcBuf[(row + sx) * 4 + 3];
        if (a > mx) mx = a;
      }
      hMax[row + x] = mx;
    }
  }
  for (let y = 0; y < h; y++) {
    const sy0 = Math.max(0, y - haloRadius);
    const sy1 = Math.min(h - 1, y + haloRadius);
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let mx = 0;
      for (let sy = sy0; sy <= sy1; sy++) {
        const a = hMax[sy * w + x];
        if (a > mx) mx = a;
      }
      dil[row + x] = mx;
    }
  }

  for (let i = 0; i < w * h; i++) {
    const haloA = dil[i];
    if (haloA <= 16) continue;
    const off = i * 4;
    const a = srcBuf[off + 3];
    const sa = a / 255;
    const ha = Math.min(1, (haloA / 255) * 0.9);
    const outA = sa + ha * (1 - sa);
    if (outA <= 0.01) continue;
    if (!farTint) {
      out[off] = Math.min(255, Math.round((srcBuf[off] * sa + 252 * ha * (1 - sa)) / outA));
      out[off + 1] = Math.min(255, Math.round((srcBuf[off + 1] * sa + 240 * ha * (1 - sa)) / outA));
      out[off + 2] = Math.min(255, Math.round((srcBuf[off + 2] * sa + 212 * ha * (1 - sa)) / outA));
    } else {
      out[off] = Math.min(255, Math.round((srcBuf[off] * 0.86 * sa + 218 * ha * (1 - sa)) / outA));
      out[off + 1] = Math.min(255, Math.round((srcBuf[off + 1] * 0.86 * sa + 212 * ha * (1 - sa)) / outA));
      out[off + 2] = Math.min(255, Math.round((srcBuf[off + 2] * 0.9 * sa + 196 * ha * (1 - sa)) / outA));
    }
    out[off + 3] = Math.min(255, Math.round(outA * 255));
  }
  return out;
}

function downsampleRgbaToGrid(
  src: Uint8ClampedArray,
  sw: number,
  sh: number,
  gw: number,
  gh: number
): Uint8ClampedArray {
  if (sw === gw && sh === gh) return new Uint8ClampedArray(src);
  const dst = new Uint8ClampedArray(gw * gh * 4);
  const scaleX = sw / gw;
  const scaleY = sh / gh;

  for (let gy = 0; gy < gh; gy++) {
    const sy0 = Math.floor(gy * scaleY);
    const sy1 = Math.min(sh, Math.max(sy0 + 1, Math.ceil((gy + 1) * scaleY)));
    for (let gx = 0; gx < gw; gx++) {
      const sx0 = Math.floor(gx * scaleX);
      const sx1 = Math.min(sw, Math.max(sx0 + 1, Math.ceil((gx + 1) * scaleX)));
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sa = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const ro = sy * sw;
        for (let sx = sx0; sx < sx1; sx++) {
          const o = (ro + sx) * 4;
          const a = src[o + 3];
          sr += src[o] * a;
          sg += src[o + 1] * a;
          sb += src[o + 2] * a;
          sa += a;
          cnt++;
        }
      }
      const dOff = (gy * gw + gx) * 4;
      if (sa > 0 && cnt > 0) {
        dst[dOff] = Math.round(sr / sa);
        dst[dOff + 1] = Math.round(sg / sa);
        dst[dOff + 2] = Math.round(sb / sa);
        dst[dOff + 3] = Math.round(sa / cnt);
      }
    }
  }
  return dst;
}

function rgbaToHtmlCanvas(rgba: Uint8ClampedArray, w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = Math.max(1, w);
  c.height = Math.max(1, h);
  if (w > 0 && h > 0 && rgba.length === w * h * 4) {
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      const img = ctx.createImageData(w, h);
      img.data.set(rgba);
      ctx.putImageData(img, 0, 0);
    }
  }
  return c;
}

function croppedPatchToFullCanvas(
  patchRgba: Uint8ClampedArray,
  cropX: number,
  cropY: number,
  cropW: number,
  cropH: number,
  sw: number,
  sh: number
): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = Math.max(1, sw);
  c.height = Math.max(1, sh);
  if (sw > 0 && sh > 0 && cropW > 0 && cropH > 0 && patchRgba.length === cropW * cropH * 4) {
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      const img = ctx.createImageData(cropW, cropH);
      img.data.set(patchRgba);
      ctx.putImageData(img, cropX, cropY);
    }
  }
  return c;
}

/**
 * Reads RGBA pixels from `sourceCanvas` via a temporary `{ willReadFrequently: true }` analysis
 * canvas (released immediately via `.width = 0; .height = 0`) whenever `sourceCanvas` is a real
 * DOM canvas whose primary context may have been created without `willReadFrequently: true`.
 */
function extractSourceRgbaCleanly(
  sourceCanvas: HTMLCanvasElement,
  sw: number,
  sh: number
): Uint8ClampedArray | null {
  if (sw <= 0 || sh <= 0) return new Uint8ClampedArray(0);
  if (
    typeof document !== 'undefined' &&
    typeof HTMLCanvasElement !== 'undefined' &&
    sourceCanvas instanceof HTMLCanvasElement
  ) {
    const scratch = document.createElement('canvas');
    scratch.width = sw;
    scratch.height = sh;
    try {
      const scratchCtx = scratch.getContext('2d', { willReadFrequently: true });
      if (scratchCtx) {
        scratchCtx.drawImage(sourceCanvas, 0, 0, sw, sh);
        return scratchCtx.getImageData(0, 0, sw, sh).data;
      }
    } catch {
      // Fall through to direct sourceCanvas context readback (e.g. synthetic test doubles)
    } finally {
      scratch.width = 0;
      scratch.height = 0;
    }
  }
  const sctx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  if (!sctx) return null;
  return sctx.getImageData(0, 0, sw, sh).data;
}

// ============================================================================
// 5. PURE RGBA WORKER-SAFE PACK BUILDER + 1-CANVAS LAZY HYDRATION
// ============================================================================

export function prepareRigPackBaseRGBA(
  srcRgba: Uint8ClampedArray,
  sw: number,
  sh: number,
  initialAnatomy: DrawingAnatomy
): PreparedRigPackBaseRGBA {
  const anatomy: DrawingAnatomy = { ...initialAnatomy };

  const { rgba: filledRgba } = fillClosedContoursRGBA(srcRgba, sw, sh, anatomy.headEndV);
  for (let i = 0; i < filledRgba.length; i += 4) {
    if (filledRgba[i + 3] === 0) {
      filledRgba[i] = 0;
      filledRgba[i + 1] = 0;
      filledRgba[i + 2] = 0;
    }
  }
  let autoRigReport = analyzeAutoRigRGBA(filledRgba, sw, sh, { anatomy });
  if (autoRigReport.quality.detectedCreatureClass === 'humanoid') {
    const refined = refineHumanoidAnatomyWithAutoRig(filledRgba, sw, sh, anatomy, autoRigReport);
    Object.assign(anatomy, refined);
    autoRigReport = analyzeAutoRigRGBA(filledRgba, sw, sh, {
      anatomy,
      creatureClass: autoRigReport.quality.detectedCreatureClass,
    });
  }
  const nightFilledRgba = new Uint8ClampedArray(0);
  let eyes = detectFaceEyesFromPixels(filledRgba, sw, sh, anatomy, {
    creatureClass: autoRigReport.quality.detectedCreatureClass,
  });
  if (!eyes.found) {
    eyes = detectFaceEyesFromPixels(srcRgba, sw, sh, anatomy, {
      creatureClass: autoRigReport.quality.detectedCreatureClass,
    });
  }

  const maxGrid = 112;
  const scale = Math.min(1, maxGrid / Math.max(sw, sh));
  const gw = Math.max(24, Math.round(sw * scale));
  const gh = Math.max(24, Math.round(sh * scale));
  const gData = downsampleRgbaToGrid(filledRgba, sw, sh, gw, gh);

  const torsoWalls = detectTorsoWalls(gData, gw, gh, anatomy);
  const { labels, counts } = computeGeodesicPartLabels(gData, gw, gh, anatomy, autoRigReport.props);

  const jointSpecs: Record<LimbPartId, { root: Vec2; mid: Vec2; end: Vec2 }> = {
    head: {
      root: { x: anatomy.neckX, y: anatomy.headEndV },
      mid: { x: anatomy.headCenterX, y: anatomy.headCenterY },
      end: { x: anatomy.headCenterX, y: Math.max(0.02, anatomy.headCenterY - 0.14) },
    },
    torso: {
      root: { x: anatomy.centerX, y: anatomy.hipV },
      mid: { x: anatomy.centerX, y: (anatomy.hipV + anatomy.neckY) * 0.5 },
      end: { x: anatomy.neckX, y: anatomy.headEndV },
    },
    arm_l: {
      root: { x: torsoWalls.leftU, y: anatomy.shoulderY },
      mid: {
        x: (torsoWalls.leftU + anatomy.handLeftX) * 0.5,
        y: (anatomy.shoulderY + anatomy.handLeftY) * 0.5 + 0.02,
      },
      end: { x: anatomy.handLeftX, y: anatomy.handLeftY },
    },
    arm_r: {
      root: { x: torsoWalls.rightU, y: anatomy.shoulderY },
      mid: {
        x: (torsoWalls.rightU + anatomy.handRightX) * 0.5,
        y: (anatomy.shoulderY + anatomy.handRightY) * 0.5 + 0.02,
      },
      end: { x: anatomy.handRightX, y: anatomy.handRightY },
    },
    leg_l: {
      root: { x: Math.max(torsoWalls.leftU + 0.02, anatomy.centerX - 0.075), y: anatomy.hipV },
      mid: {
        x: (anatomy.centerX - 0.075 + anatomy.footLeftX) * 0.5,
        y: (anatomy.hipV + anatomy.groundV) * 0.5,
      },
      end: { x: anatomy.footLeftX, y: anatomy.groundV },
    },
    leg_r: {
      root: { x: Math.min(torsoWalls.rightU - 0.02, anatomy.centerX + 0.075), y: anatomy.hipV },
      mid: {
        x: (anatomy.centerX + 0.075 + anatomy.footRightX) * 0.5,
        y: (anatomy.hipV + anatomy.groundV) * 0.5,
      },
      end: { x: anatomy.footRightX, y: anatomy.groundV },
    },
  };

  {
    const armLCol = Math.round(torsoWalls.leftU * (gw - 1));
    const armRCol = Math.round(torsoWalls.rightU * (gw - 1));
    const armLYs: number[] = [];
    const armRYs: number[] = [];
    const hipBand0 = Math.max(0, Math.round((anatomy.hipV - 0.02) * (gh - 1)));
    const hipBand1 = Math.min(gh - 1, Math.round((anatomy.hipV + 0.09) * (gh - 1)));
    let legLX = 0;
    let legLCnt = 0;
    let legRX = 0;
    let legRCnt = 0;

    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        if (gData[(y * gw + x) * 4 + 3] <= 28) continue;
        const lbl = labels[y * gw + x];
        if (lbl === 2 && x >= armLCol - 6 && x <= armLCol + 2) {
          armLYs.push(y);
        } else if (lbl === 3 && x >= armRCol - 2 && x <= armRCol + 6) {
          armRYs.push(y);
        } else if (lbl === 4 && y >= hipBand0 && y <= hipBand1) {
          legLX += x;
          legLCnt++;
        } else if (lbl === 5 && y >= hipBand0 && y <= hipBand1) {
          legRX += x;
          legRCnt++;
        }
      }
    }
    if (armLYs.length > 2) {
      armLYs.sort((a, b) => a - b);
      jointSpecs.arm_l.root.y = armLYs[Math.floor(armLYs.length * 0.24)] / Math.max(1, gh - 1);
    }
    if (armRYs.length > 2) {
      armRYs.sort((a, b) => a - b);
      jointSpecs.arm_r.root.y = armRYs[Math.floor(armRYs.length * 0.24)] / Math.max(1, gh - 1);
    }
    if (legLCnt > 1) jointSpecs.leg_l.root.x = Math.min(anatomy.centerX - 0.03, legLX / legLCnt / Math.max(1, gw - 1));
    if (legRCnt > 1) jointSpecs.leg_r.root.x = Math.max(anatomy.centerX + 0.03, legRX / legRCnt / Math.max(1, gw - 1));
  }

  const partsRgba = {} as Record<LimbPartId, PreparedLimbPartRGBA>;
  const jointOverlapPx = Math.max(10, Math.round(Math.min(sw, sh) * 0.068));
  const hipMaxY = Math.round(anatomy.hipV * (sh - 1)) + 4;
  const keepAlphaScratch = new Uint8Array(sw * sh);
  const padX = Math.max(1, Math.ceil(sw * CROPPED_UV_MARGIN));
  const padY = Math.max(1, Math.ceil(sh * CROPPED_UV_MARGIN));

  PART_ORDER.forEach((partId, partIdx) => {
    const spec = jointSpecs[partId];
    keepAlphaScratch.fill(0);

    const jxPx = spec.root.x * (sw - 1);
    const jyPx = spec.root.y * (sh - 1);

    let minX = sw;
    let minY = sh;
    let maxX = -1;
    let maxY = -1;
    let pxCount = 0;

    for (let y = 0; y < sh; y++) {
      const gy = Math.min(gh - 1, Math.floor((y / Math.max(1, sh - 1)) * (gh - 1)));
      const gRow = gy * gw;
      const sRow = y * sw;
      for (let x = 0; x < sw; x++) {
        const idx = sRow + x;
        const srcOff = idx * 4;
        const a = filledRgba[srcOff + 3];
        if (a < 16) continue;

        const gx = Math.min(gw - 1, Math.floor((x / Math.max(1, sw - 1)) * (gw - 1)));
        const owner = labels[gRow + gx];

        let keepAlpha = 0;
        if (owner === partIdx) {
          keepAlpha = 1;
        } else if (partId !== 'torso') {
          const isLeg = partId === 'leg_l' || partId === 'leg_r';
          const isArm = partId === 'arm_l' || partId === 'arm_r';
          const effectiveOverlap = isLeg ? jointOverlapPx * 1.45 : isArm ? jointOverlapPx * 1.4 : jointOverlapPx;
          const d2 = (x - jxPx) * (x - jxPx) + (y - jyPx) * (y - jyPx);
          if (d2 < effectiveOverlap * effectiveOverlap && (owner === 1 || (isLeg && (owner === 4 || owner === 5)))) {
            const t = 1 - Math.sqrt(d2) / effectiveOverlap;
            keepAlpha = t * t * (3 - 2 * t) * 0.98;
          } else if (partId === 'head' && owner === 1) {
            const dyNeck = y - anatomy.headEndV * (sh - 1);
            const dxNeck = Math.abs(x - anatomy.neckX * (sw - 1));
            if (dyNeck >= 0 && dyNeck < jointOverlapPx * 0.9 && dxNeck < sw * 0.16) {
              keepAlpha = (1 - dyNeck / (jointOverlapPx * 0.9)) * 0.92;
            }
          }
        } else if (partId === 'torso' && y <= hipMaxY + jointOverlapPx * 1.2) {
          const nearNeck = Math.hypot(x - anatomy.neckX * sw, y - anatomy.headEndV * sh) < jointOverlapPx * 1.1;
          const nearShL = Math.hypot(x - jointSpecs.arm_l.root.x * sw, y - jointSpecs.arm_l.root.y * sh) < jointOverlapPx * 1.35;
          const nearShR = Math.hypot(x - jointSpecs.arm_r.root.x * sw, y - jointSpecs.arm_r.root.y * sh) < jointOverlapPx * 1.35;
          const nearHipL = Math.hypot(x - jointSpecs.leg_l.root.x * sw, y - jointSpecs.leg_l.root.y * sh) < jointOverlapPx * 1.25;
          const nearHipR = Math.hypot(x - jointSpecs.leg_r.root.x * sw, y - jointSpecs.leg_r.root.y * sh) < jointOverlapPx * 1.25;
          if (
            (nearNeck && owner === 0) ||
            (nearShL && owner === 2) ||
            (nearShR && owner === 3) ||
            (nearHipL && owner === 4) ||
            (nearHipR && owner === 5)
          ) {
            keepAlpha = 0.92;
          }
        }

        if (keepAlpha > 0.02) {
          const outA = Math.round(a * keepAlpha);
          if (outA > 0) {
            keepAlphaScratch[idx] = outA;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            pxCount++;
          }
        }
      }
    }

    // Compute cropped rectangle with ±0.04 UV safety margin clamped to [0..sw, 0..sh]
    const hasPixels = pxCount > 0 && maxX >= minX && maxY >= minY;
    const cropX = hasPixels ? Math.max(0, minX - padX) : 0;
    const cropY = hasPixels ? Math.max(0, minY - padY) : 0;
    const cropEndX = hasPixels ? Math.min(sw, maxX + 1 + padX) : 1;
    const cropEndY = hasPixels ? Math.min(sh, maxY + 1 + padY) : 1;
    const cropW = Math.max(1, cropEndX - cropX);
    const cropH = Math.max(1, cropEndY - cropY);

    const cropRgba = new Uint8ClampedArray(cropW * cropH * 4);
    const cropDarkRgba = new Uint8ClampedArray(cropW * cropH * 4);

    if (hasPixels) {
      for (let y = minY; y <= maxY; y++) {
        const sRow = y * sw;
        const dRow = (y - cropY) * cropW;
        for (let x = minX; x <= maxX; x++) {
          const outA = keepAlphaScratch[sRow + x];
          const dOff = (dRow + (x - cropX)) * 4;
          if (outA === 0) {
            cropRgba[dOff] = 0;
            cropRgba[dOff + 1] = 0;
            cropRgba[dOff + 2] = 0;
            cropRgba[dOff + 3] = 0;
            cropDarkRgba[dOff] = 0;
            cropDarkRgba[dOff + 1] = 0;
            cropDarkRgba[dOff + 2] = 0;
            cropDarkRgba[dOff + 3] = 0;
            continue;
          }
          const sOff = (sRow + x) * 4;
          const r = filledRgba[sOff];
          const g = filledRgba[sOff + 1];
          const b = filledRgba[sOff + 2];
          cropRgba[dOff] = r;
          cropRgba[dOff + 1] = g;
          cropRgba[dOff + 2] = b;
          cropRgba[dOff + 3] = outA;

          cropDarkRgba[dOff] = Math.round(r * 0.85);
          cropDarkRgba[dOff + 1] = Math.round(g * 0.84);
          cropDarkRgba[dOff + 2] = Math.round(b * 0.87);
          cropDarkRgba[dOff + 3] = outA;
        }
      }
    }

    let refinedEnd = { ...spec.end };
    if (pxCount > 12 && hasPixels) {
      const tipBand = Math.max(4, Math.round((maxX - minX) * 0.14));
      if (partId === 'arm_l') {
        let sy = 0;
        let cnt = 0;
        for (let y = minY; y <= maxY; y++) {
          const sRow = y * sw;
          for (let x = minX; x <= Math.min(maxX, minX + tipBand); x++) {
            if (keepAlphaScratch[sRow + x] > 60) {
              sy += y;
              cnt++;
            }
          }
        }
        refinedEnd = {
          x: minX / Math.max(1, sw - 1),
          y: cnt > 0 ? sy / cnt / Math.max(1, sh - 1) : spec.end.y,
        };
      } else if (partId === 'arm_r') {
        let sy = 0;
        let cnt = 0;
        for (let y = minY; y <= maxY; y++) {
          const sRow = y * sw;
          for (let x = Math.max(minX, maxX - tipBand); x <= maxX; x++) {
            if (keepAlphaScratch[sRow + x] > 60) {
              sy += y;
              cnt++;
            }
          }
        }
        refinedEnd = {
          x: maxX / Math.max(1, sw - 1),
          y: cnt > 0 ? sy / cnt / Math.max(1, sh - 1) : spec.end.y,
        };
      } else if (partId === 'leg_l' || partId === 'leg_r') {
        const footBand = Math.max(4, Math.round((maxY - minY) * 0.12));
        let sx = 0;
        let cnt = 0;
        for (let y = Math.max(minY, maxY - footBand); y <= maxY; y++) {
          const sRow = y * sw;
          for (let x = minX; x <= maxX; x++) {
            if (keepAlphaScratch[sRow + x] > 60) {
              sx += x;
              cnt++;
            }
          }
        }
        refinedEnd = {
          x: cnt > 0 ? sx / cnt / Math.max(1, sw - 1) : spec.end.x,
          y: maxY / Math.max(1, sh - 1),
        };
      }
    }
    const refinedMid: Vec2 = {
      x: (spec.root.x + refinedEnd.x) * 0.5,
      y: (spec.root.y + refinedEnd.y) * 0.5,
    };

    partsRgba[partId] = {
      id: partId,
      rgba: cropRgba,
      darkRgba: cropDarkRgba,
      nightRgba: new Uint8ClampedArray(0),
      nightFarRgba: new Uint8ClampedArray(0),
      cropX,
      cropY,
      cropW,
      cropH,
      cropU0: cropX / sw,
      cropV0: cropY / sh,
      cropU1: (cropX + cropW) / sw,
      cropV1: (cropY + cropH) / sh,
      u0: hasPixels ? minX / sw : 0,
      v0: hasPixels ? minY / sh : 0,
      u1: hasPixels ? (maxX + 1) / sw : 1,
      v1: hasPixels ? (maxY + 1) / sh : 1,
      root: spec.root,
      mid: refinedMid,
      end: refinedEnd,
      pixelCount: pxCount,
    };
  });

  const totalOpaque = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
  const aspectWH = sw / Math.max(1, sh);
  const hasRealLegs =
    anatomy.bipedal &&
    counts.leg_l / totalOpaque > 0.012 &&
    counts.leg_r / totalOpaque > 0.012 &&
    counts.head / totalOpaque > 0.04;

  let neckMinRowW = sw;
  let bodyMaxRowW = 1;
  const ny0 = Math.max(0, Math.floor((anatomy.headEndV - 0.06) * sh));
  const ny1 = Math.min(sh - 1, Math.ceil((anatomy.headEndV + 0.06) * sh));
  const by0 = Math.max(0, Math.floor(anatomy.headEndV * sh));
  const by1 = Math.min(sh - 1, Math.ceil(Math.min(0.9, anatomy.groundV - 0.06) * sh));
  for (let y = ny0; y <= by1; y += 2) {
    let lx = sw;
    let rx = -1;
    const row = y * sw;
    for (let x = 0; x < sw; x += 2) {
      if (filledRgba[(row + x) * 4 + 3] > 28) {
        if (x < lx) lx = x;
        if (x > rx) rx = x;
      }
    }
    if (rx > lx) {
      const rw = rx - lx;
      if (y <= ny1 && rw < neckMinRowW) neckMinRowW = rw;
      if (y >= by0 && rw > bodyMaxRowW) bodyMaxRowW = rw;
    }
  }
  const hasRealNeckNarrowing = neckMinRowW < bodyMaxRowW * 0.66;

  const hasDressHumanoidSilhouette =
    !anatomy.bipedal &&
    aspectWH <= 1.22 &&
    hasRealNeckNarrowing &&
    counts.head / totalOpaque > 0.04 &&
    counts.arm_l / totalOpaque > 0.014 &&
    counts.arm_r / totalOpaque > 0.014 &&
    anatomy.handRightX - anatomy.handLeftX > 0.56;

  let archetype: CharacterArchetype = 'floater';
  const detectedClass = autoRigReport.quality.detectedCreatureClass;
  if (detectedClass !== 'humanoid' && !hasDressHumanoidSilhouette) {
    archetype = detectedClass === 'quadruped' ? 'quadruped' : 'floater';
  } else if (aspectWH > 1.22 && anatomy.bipedal) {
    archetype = 'quadruped';
  } else if ((hasRealLegs || hasDressHumanoidSilhouette) && aspectWH <= 1.22) {
    archetype = 'humanoid';
  }

  const toHexByte = (v: number): string =>
    Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0').toUpperCase();
  const rgbToHex6 = (r: number, g: number, b: number): string =>
    `#${toHexByte(r)}${toHexByte(g)}${toHexByte(b)}`;

  const fx = Math.max(0, Math.min(sw - 1, Math.round(anatomy.headCenterX * (sw - 1))));
  const fy = Math.max(0, Math.min(sh - 1, Math.round(anatomy.headCenterY * (sh - 1))));
  const fOff = (fy * sw + fx) * 4;
  let faceFillR = 250;
  let faceFillG = 243;
  let faceFillB = 228;
  let hasFaceFillSample = false;
  if (filledRgba[fOff + 3] > 200 && filledRgba[fOff] + filledRgba[fOff + 1] + filledRgba[fOff + 2] > 320) {
    faceFillR = filledRgba[fOff];
    faceFillG = filledRgba[fOff + 1];
    faceFillB = filledRgba[fOff + 2];
    hasFaceFillSample = true;
  } else {
    // Sample face/chin region around mouth & head center so a single dark nose/line pixel doesn't miss skin fill
    const sx0 = Math.max(0, Math.floor((anatomy.mouthX - 0.08) * sw));
    const sx1 = Math.min(sw - 1, Math.ceil((anatomy.mouthX + 0.08) * sw));
    const sy0 = Math.max(0, Math.floor((anatomy.headCenterY - 0.04) * sh));
    const sy1 = Math.min(sh - 1, Math.ceil((anatomy.headEndV - 0.02) * sh));
    const frList: number[] = [];
    const fgList: number[] = [];
    const fbList: number[] = [];
    for (let y = sy0; y <= sy1; y++) {
      for (let x = sx0; x <= sx1; x++) {
        const o = (y * sw + x) * 4;
        if (filledRgba[o + 3] > 200 && filledRgba[o] + filledRgba[o + 1] + filledRgba[o + 2] > 320) {
          frList.push(filledRgba[o]);
          fgList.push(filledRgba[o + 1]);
          fbList.push(filledRgba[o + 2]);
        }
      }
    }
    if (frList.length > 0) {
      frList.sort((a, b) => a - b);
      fgList.sort((a, b) => a - b);
      fbList.sort((a, b) => a - b);
      const mid = frList.length >> 1;
      faceFillR = frList[mid];
      faceFillG = fgList[mid];
      faceFillB = fbList[mid];
      hasFaceFillSample = true;
    }
  }
  const faceFillColor = hasFaceFillSample ? rgbToHex6(faceFillR, faceFillG, faceFillB) : '#FAF3E4';
  const faceFillLum = 0.299 * faceFillR + 0.587 * faceFillG + 0.114 * faceFillB;

  let inkR = 28;
  let inkG = 25;
  let inkB = 23;
  let inkCnt = 0;
  let sumIR = 0;
  let sumIG = 0;
  let sumIB = 0;
  const stepInk = Math.max(1, Math.floor((sw * sh) / 2400));
  for (let i = 0; i < sw * sh; i += stepInk) {
    const o = i * 4;
    if (srcRgba[o + 3] < 160) continue;
    const lum = 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
    if (lum < 120) {
      sumIR += srcRgba[o];
      sumIG += srcRgba[o + 1];
      sumIB += srcRgba[o + 2];
      inkCnt++;
    }
  }
  if (inkCnt > 4) {
    inkR = Math.round(sumIR / inkCnt);
    inkG = Math.round(sumIG / inkCnt);
    inkB = Math.round(sumIB / inkCnt);
  }
  const inkColor = `rgb(${inkR}, ${inkG}, ${inkB})`;

  const eyeClearY = eyes.found
    ? Math.ceil((Math.max(eyes.left.y, eyes.right.y) + Math.max(0.025, eyes.radius * 1.15)) * sh)
    : Math.floor((anatomy.headCenterY + 0.015) * sh);
  const mx0 = Math.max(0, Math.floor((anatomy.mouthX - 0.095) * sw));
  const mx1 = Math.min(sw - 1, Math.ceil((anatomy.mouthX + 0.095) * sw));
  const my0 = Math.max(0, eyeClearY, Math.floor((anatomy.mouthY - 0.055) * sh));
  const my1 = Math.min(
    sh - 1,
    Math.floor((anatomy.headEndV - 0.018) * sh),
    Math.ceil((anatomy.mouthY + 0.058) * sh)
  );
  const darkMouthLumMax = Math.max(122, Math.min(165, faceFillLum - 42));
  let mouthDarkPx = 0;
  let mouthTotalPx = 0;
  let mouthMinX = sw;
  let mouthMaxX = -1;
  for (let y = my0; y <= my1; y++) {
    for (let x = mx0; x <= mx1; x++) {
      const o = (y * sw + x) * 4;
      mouthTotalPx++;
      if (filledRgba[o + 3] > 110) {
        const lum = 0.299 * filledRgba[o] + 0.587 * filledRgba[o + 1] + 0.114 * filledRgba[o + 2];
        if (lum < darkMouthLumMax) {
          mouthDarkPx++;
          if (x < mouthMinX) mouthMinX = x;
          if (x > mouthMaxX) mouthMaxX = x;
        }
      }
    }
  }
  const mouthBoxW = Math.max(1, mx1 - mx0 + 1);
  const mouthColSpan = mouthMaxX >= mouthMinX ? mouthMaxX - mouthMinX + 1 : 0;
  const hasDrawnMouth =
    mouthTotalPx > 12 &&
    (mouthDarkPx / mouthTotalPx >= 0.045 || (mouthDarkPx >= 10 && mouthColSpan >= Math.max(4, mouthBoxW * 0.24)));

  return {
    filledRgba,
    nightFilledRgba,
    sw,
    sh,
    anatomy,
    eyes,
    partsRgba,
    archetype,
    faceFillColor,
    inkColor,
    hasDrawnMouth,
    autoRigReport,
  };
}

export function resolveCreatureClassFromBaseRGBA(
  base: PreparedRigPackBaseRGBA,
  explicit?: UniversalCreatureClass
): UniversalCreatureClass {
  if (explicit) return explicit;
  const autoReportClass = base.autoRigReport?.quality.detectedCreatureClass;
  if (autoReportClass && autoReportClass !== 'humanoid') {
    return autoReportClass;
  }
  if (base.archetype === 'humanoid') return 'humanoid';
  const auto = classifyUniversalCreatureRGBA(base.filledRgba, base.sw, base.sh, base.anatomy);
  if (auto.creatureClass !== 'humanoid') return auto.creatureClass;
  return base.archetype === 'quadruped' ? 'quadruped' : 'amorphous_vehicle';
}

export function hydrateRigPackFromWorkerData(
  sourceCanvas: HTMLCanvasElement,
  base: PreparedRigPackBaseRGBA,
  skinnedMesh: ConformingSkinnedMesh | null,
  silhouetteMesh: ConformingSkinnedMesh | null,
  creatureClass: UniversalCreatureClass
): RiggedCharacterPack {
  const { sw, sh } = base;
  const anatomy = base.anatomy;
  const haloR = Math.max(2, Math.min(5, Math.round(Math.min(sw, sh) * 0.014)));

  // THE ONLY EAGER CANVAS ALLOCATION (`26 -> 1` canvas diet!)
  const filledCanvas = rgbaToHtmlCanvas(base.filledRgba, sw, sh);

  const parts = {} as Record<LimbPartId, SegmentedLimbPart>;
  const partDisposers: Array<() => void> = [];
  for (const partId of PART_ORDER) {
    const p = base.partsRgba[partId];
    const cropX = p.cropW > 0 ? p.cropX : 0;
    const cropY = p.cropH > 0 ? p.cropY : 0;
    const cropW = p.cropW > 0 ? p.cropW : sw;
    const cropH = p.cropH > 0 ? p.cropH : sh;
    const croppedPatch: CroppedLimbPatch = {
      cropX,
      cropY,
      cropW,
      cropH,
      cropU0: p.cropW > 0 ? p.cropU0 : 0,
      cropV0: p.cropH > 0 ? p.cropV0 : 0,
      cropU1: p.cropW > 0 ? p.cropU1 : 1,
      cropV1: p.cropH > 0 ? p.cropV1 : 1,
      rgba: p.rgba,
      darkRgba: p.darkRgba,
    };

    let lazyCanvas: HTMLCanvasElement | null = null;
    let lazyDarkCanvas: HTMLCanvasElement | null = null;

    const partObj = {
      id: partId,
      croppedPatch,
      u0: p.u0,
      v0: p.v0,
      u1: p.u1,
      v1: p.v1,
      root: { ...p.root },
      mid: { ...p.mid },
      end: { ...p.end },
      pixelCount: p.pixelCount,
    } as SegmentedLimbPart;

    Object.defineProperty(partObj, 'canvas', {
      enumerable: true,
      configurable: true,
      get(): HTMLCanvasElement {
        if (!lazyCanvas) {
          lazyCanvas = croppedPatchToFullCanvas(croppedPatch.rgba, cropX, cropY, cropW, cropH, sw, sh);
        }
        return lazyCanvas;
      },
    });

    Object.defineProperty(partObj, 'darkCanvas', {
      enumerable: true,
      configurable: true,
      get(): HTMLCanvasElement {
        if (!lazyDarkCanvas) {
          lazyDarkCanvas = croppedPatchToFullCanvas(croppedPatch.darkRgba, cropX, cropY, cropW, cropH, sw, sh);
        }
        return lazyDarkCanvas;
      },
    });

    partDisposers.push(() => {
      if (lazyCanvas && lazyCanvas !== sourceCanvas) {
        lazyCanvas.width = 0;
        lazyCanvas.height = 0;
        lazyCanvas = null;
      }
      if (lazyDarkCanvas && lazyDarkCanvas !== sourceCanvas) {
        lazyDarkCanvas.width = 0;
        lazyDarkCanvas.height = 0;
        lazyDarkCanvas = null;
      }
      const cachedCrop = _croppedCanvasCache.get(partObj);
      if (cachedCrop) {
        if (cachedCrop.normal && cachedCrop.normal !== sourceCanvas) {
          cachedCrop.normal.width = 0;
          cachedCrop.normal.height = 0;
        }
        if (cachedCrop.dark && cachedCrop.dark !== sourceCanvas) {
          cachedCrop.dark.width = 0;
          cachedCrop.dark.height = 0;
        }
        _croppedCanvasCache.delete(partObj);
      }
    });

    parts[partId] = partObj;
  }

  const isHumanoid = creatureClass === 'humanoid';
  if (isHumanoid && skinnedMesh && skinnedMesh.bones.length >= 11) {
    parts.arm_l.root = { ...skinnedMesh.bones[3].start };
    parts.arm_l.mid = { ...skinnedMesh.bones[3].end };
    parts.arm_l.end = { ...skinnedMesh.bones[4].end };
    parts.arm_r.root = { ...skinnedMesh.bones[5].start };
    parts.arm_r.mid = { ...skinnedMesh.bones[5].end };
    parts.arm_r.end = { ...skinnedMesh.bones[6].end };
    parts.leg_l.root = { ...skinnedMesh.bones[7].start };
    parts.leg_l.mid = { ...skinnedMesh.bones[7].end };
    parts.leg_l.end = { ...skinnedMesh.bones[8].end };
    parts.leg_r.root = { ...skinnedMesh.bones[9].start };
    parts.leg_r.mid = { ...skinnedMesh.bones[9].end };
    parts.leg_r.end = { ...skinnedMesh.bones[10].end };

    anatomy.handLeftX = skinnedMesh.bones[4].end.x;
    anatomy.handLeftY = skinnedMesh.bones[4].end.y;
    anatomy.handRightX = skinnedMesh.bones[6].end.x;
    anatomy.handRightY = skinnedMesh.bones[6].end.y;
    anatomy.footLeftX = skinnedMesh.bones[8].end.x;
    anatomy.footRightX = skinnedMesh.bones[10].end.x;
  }

  let lazyNightFilledCanvas: HTMLCanvasElement | null = null;
  const creatureRestEyes = !isHumanoid ? getCreatureRestEyeAnchors(skinnedMesh) : undefined;
  const packObj = {
    filledCanvas,
    sourceCanvas,
    anatomy,
    eyes: base.eyes,
    parts,
    useMultiPart: isHumanoid,
    archetype: isHumanoid ? 'humanoid' : creatureClass === 'quadruped' ? 'quadruped' : base.archetype,
    creatureClass,
    faceFillColor: base.faceFillColor,
    inkColor: base.inkColor,
    hasDrawnMouth: base.hasDrawnMouth,
    skinnedMesh,
    silhouetteMesh,
    autoRigReport: base.autoRigReport,
    eyeAnchors: creatureRestEyes ?? { left: { ...base.eyes.left }, right: { ...base.eyes.right } },
    disposeLazyCanvases() {
      for (let i = 0; i < partDisposers.length; i++) {
        partDisposers[i]();
      }
      if (lazyNightFilledCanvas && lazyNightFilledCanvas !== sourceCanvas) {
        lazyNightFilledCanvas.width = 0;
        lazyNightFilledCanvas.height = 0;
        lazyNightFilledCanvas = null;
      }
      if (filledCanvas && filledCanvas !== sourceCanvas) {
        filledCanvas.width = 0;
        filledCanvas.height = 0;
      }
    },
  } as RiggedCharacterPack;

  Object.defineProperty(packObj, 'nightFilledCanvas', {
    enumerable: true,
    configurable: true,
    get(): HTMLCanvasElement {
      if (!lazyNightFilledCanvas) {
        let srcPixels = base.filledRgba;
        if (srcPixels.length < sw * sh * 4) {
          const ctx = filledCanvas.getContext('2d', { willReadFrequently: true });
          srcPixels = ctx ? ctx.getImageData(0, 0, sw, sh).data : new Uint8ClampedArray(sw * sh * 4);
        }
        const nightRgba =
          base.nightFilledRgba.length === sw * sh * 4
            ? base.nightFilledRgba
            : bakeNightHaloRGBA(srcPixels, sw, sh, haloR, false);
        lazyNightFilledCanvas = rgbaToHtmlCanvas(nightRgba, sw, sh);
      }
      return lazyNightFilledCanvas;
    },
  });

  return packObj;
}

export interface BuildRigPackOptions {
  creatureClass?: UniversalCreatureClass;
  meshOptions?: ConformingMeshBuildOptions;
  /** Optional coalescing channel key: cancels any superseded in-flight worker request on the same channel */
  channelKey?: string;
  signal?: AbortSignal;
}

export function buildRiggedCharacterPack(
  sourceCanvas: HTMLCanvasElement,
  anatomy: DrawingAnatomy,
  opts?: BuildRigPackOptions
): RiggedCharacterPack {
  const sw = Math.max(1, Math.floor(sourceCanvas.width || 1));
  const sh = Math.max(1, Math.floor(sourceCanvas.height || 1));
  const srcRgba =
    extractSourceRgbaCleanly(sourceCanvas, sw, sh) ?? new Uint8ClampedArray(sw * sh * 4);

  const base = prepareRigPackBaseRGBA(srcRgba, sw, sh, anatomy);
  const creatureClass = resolveCreatureClassFromBaseRGBA(base, opts?.creatureClass);
  const skinnedMesh =
    creatureClass === 'humanoid'
      ? buildConformingSkinnedMeshRGBA(base.filledRgba, base.sw, base.sh, base.anatomy, opts?.meshOptions)
      : buildUniversalCreatureMeshRGBA(base.filledRgba, base.sw, base.sh, base.anatomy, creatureClass, opts?.meshOptions);
  const silhouetteMesh =
    skinnedMesh ?? buildSilhouetteConformingMeshRGBA(base.filledRgba, base.sw, base.sh);
  return hydrateRigPackFromWorkerData(sourceCanvas, base, skinnedMesh, silhouetteMesh, creatureClass);
}

export async function buildRiggedCharacterPackAsync(
  sourceCanvas: HTMLCanvasElement,
  anatomy: DrawingAnatomy,
  opts?: BuildRigPackOptions
): Promise<RiggedCharacterPack> {
  if (opts?.signal?.aborted) {
    const abortErr = new Error('Rig pack build aborted');
    abortErr.name = 'AbortError';
    throw abortErr;
  }

  const sw = Math.floor(sourceCanvas.width || 0);
  const sh = Math.floor(sourceCanvas.height || 0);
  if (sw > 8192 || sh > 8192) {
    throw new Error(`Rig dimensions exceed max supported size (${sw}x${sh})`);
  }
  if (sw <= 0 || sh <= 0) {
    return buildRiggedCharacterPack(sourceCanvas, anatomy, opts);
  }
  const srcRgba = extractSourceRgbaCleanly(sourceCanvas, sw, sh);
  if (!srcRgba) {
    return buildRiggedCharacterPack(sourceCanvas, anatomy, opts);
  }

  const workerCallOpts = {
    channelKey: opts?.channelKey,
    signal: opts?.signal,
  };

  const fullWorkerRes = await buildFullRigPackInWorkerAsync(srcRgba, sw, sh, anatomy, {
    creatureClass: opts?.creatureClass,
    meshOptions: opts?.meshOptions,
    ...workerCallOpts,
  });

  if (opts?.signal?.aborted) {
    const abortErr = new Error('Rig pack build aborted');
    abortErr.name = 'AbortError';
    throw abortErr;
  }

  if (fullWorkerRes) {
    return hydrateRigPackFromWorkerData(
      sourceCanvas,
      fullWorkerRes.base,
      fullWorkerRes.skinnedMesh,
      fullWorkerRes.silhouetteMesh,
      fullWorkerRes.creatureClass
    );
  }

  throw new Error('Rig worker rejected build or exceeded main-thread fallback dimensions');
}

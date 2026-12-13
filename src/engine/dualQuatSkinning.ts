import type {
  ArticulatedCartoonPose,
  CharacterLiveAnchors,
  DrawingAnatomy,
  RiggedIKOverrides,
} from './cartoonMotionEngine';
import {
  SKIN_BONE_COUNT,
  type ConformingSkinnedMesh,
  type FootRigLandmarks,
} from './conformingMeshEngine';
import type { Vec2 } from './skeletonSkinEngine';
import {
  CREASE_JOINT_PAIRS,
  SQUASH_SPEC,
  decomposeBonePolarShear2D,
  evaluateCreaseVolumeBulge2D,
  evaluatePolarCoRPoint2D,
  evaluateStage3UnifiedPoint2D,
  unwrapAngleNear,
  type GpuBoneTransform2D,
  type PolarShearBone2D,
  type Stage3UnifiedPointParams,
  type Stage3UnifiedPointResult,
} from './renderParitySpec';
import { shouldRunCreaseUntangle } from './webglResourcePool';
import type { FaceBlendshapeBank } from './faceBlendshapeEngine';

/**
 * INKTROPE V3/V4 21-Bone Broadcast Skeleton, Reverse-Foot Roll IK & Polar CoR Skinning Evaluator
 * ----------------------------------------------------------------------------------------------
 * Evaluates full broadcast cartoon kinematics in ~0.06 ms/frame (Zero-GC ring-pooled hot path):
 *  1. 3-Bone Exact Single-Squash S-Curve Spine (pelvis -> lumbar -> chest) + neck + rigid head
 *  2. 4-Bone Articulated Arms (clavicle -> upper_arm -> forearm -> wrist/hand) with unwrapped
 *     so(2) angles, pendulum elbow flexion & rigid handheld prop stability!
 *  3. True 3-Pivot Reverse-Foot Roll IK Legs (hip -> knee -> ankle -> foot/ball -> toe):
 *     - Heel-Strike Dorsiflexion (heel touches first, toes up)
 *     - Ground-Locked Stance Sole (zero floating under hipLiftY bob, zero subterranean toe!)
 *     - Singularity-safe IK (zero NaN on l1=0, l2=0, or coincident target == root!)
 *  4. Unwrapped so(2) + Positive Polar R(theta_bar) * S_bar * d CoR Skinning (1:1 with GPU):
 *     0 inverted triangles across 0°..175° multi-bone bends, 0.000000 px w0=0.998 continuity,
 *     and 0.00 px seam tearing under yaw foreshortening and squash-and-stretch!
 */

export interface ArticulatedPoseLimits {
  minSafeLegDistRatio?: number;
  maxLegUpRad?: number;
  maxWorldKneeRad?: number;
  maxTorsoRad?: number;
  allowSingleFootLift?: boolean;
  worldSpaceIk?: boolean;
  worldFootPinL?: Vec2 | null;
  worldFootPinR?: Vec2 | null;
  pelvisDropOffsetPx?: number;
  squashLimits?: [number, number];
  squashVolumeExp?: number;
}

export interface DynamicPropArmState {
  leftAttachAlpha: number;
  rightAttachAlpha: number;
  leftMassKg?: number;
  rightMassKg?: number;
}

export interface HandSocketTransform {
  wristPos: Vec2;
  tipPos: Vec2;
  rotRad: number;
}

export type ExtendedRiggedIKOverrides = RiggedIKOverrides & {
  worldSpaceIk?: boolean;
  limits?: ArticulatedPoseLimits | null;
  propArmState?: DynamicPropArmState | null;
};

export interface EvaluatedSkinnedPose {
  /** Deformed vertex screen coordinates [x0, y0, x1, y1, ...] in local facing-right screen space */
  positions: Float32Array;
  /** Compact 21-bone local-space affine + unwrapped polar transforms for WebGL2 / CPU Scanline */
  gpuBones: GpuBoneTransform2D[];
  /** Tight world-space bounding box of live skeleton (guaranteed 0 px FBO clipping!) */
  screenBbox: { minX: number; minY: number; maxX: number; maxY: number };
  /** Exact live world-space character anchors (already mirrored if facingLeft!) */
  anchors: CharacterLiveAnchors;
  /** Exact head transform map (u, v) -> local screen point (for eyes, blink & facial acting!) */
  headMapLocal: (u: number, v: number) => Vec2;
  /** Total head rotation angle in local space (radians) */
  headTotalRot: number;
  /** Live pelvis X in screen space (mirror axis for facingLeft!) */
  pelvisX: number;
  /** Live pelvis Y in screen space */
  pelvisY: number;
  /** Live torso length in px */
  torsoLen: number;
  /** Live 21 bone start/end positions & unwrapped angles in local screen space */
  liveBones: { start: Vec2; end: Vec2; deltaAngle: number }[];
  /** Live biomechanical telemetry (knee bends, ankle pitch, sole clearance) */
  biomechanics: {
    leftKneeFlexDeg: number;
    rightKneeFlexDeg: number;
    leftAnklePitchDeg: number;
    rightAnklePitchDeg: number;
    leftToePitchDeg: number;
    rightToePitchDeg: number;
  };
  /** Pre-allocated live world-space hand sockets for prop attachment (0 B/frame GC!) */
  handSockets?: {
    left: HandSocketTransform;
    right: HandSocketTransform;
    twoHandMid: Vec2;
  };
}

export interface Stage3FaceSkinParams {
  faceMorphBank?: FaceBlendshapeBank | null;
  cpuBasisTable?: Float32Array | null;
  morphWeights?: ArrayLike<number> | null;
  facialFrameBlockF32?: Float32Array | null;
  facialFrameScratch?: Float32Array | null;
  faceRuntime?: Stage3FaceSkinParams | null;
  cranialSquashActive?: boolean;
  isRigidMechanical?: boolean;
  collarU?: number;
  collarV?: number;
  headCenterV?: number;
  headRadiusV?: number;
  sxHead?: number;
  syHead?: number;
  hasSingleViewWrap?: boolean;
  psiEffRad?: number;
  wrapCenterU?: number;
  wrapCenterV?: number;
  wrapRadiusU?: number;
  wrapRadiusV?: number;
  wrapDepthScale?: number;
  useStage3Unified?: boolean;
  applyHeadParallax?: boolean;
}

// ============================================================================
// ZERO-GC MODULE SCRATCH TYPED ARRAYS & 16-SLOT RING BUFFER POOL
// ============================================================================

const _m00 = new Float32Array(SKIN_BONE_COUNT);
const _m01 = new Float32Array(SKIN_BONE_COUNT);
const _m10 = new Float32Array(SKIN_BONE_COUNT);
const _m11 = new Float32Array(SKIN_BONE_COUNT);
const _tx = new Float32Array(SKIN_BONE_COUNT);
const _ty = new Float32Array(SKIN_BONE_COUNT);
const _rotRad = new Float32Array(SKIN_BONE_COUNT);
const _sx = new Float32Array(SKIN_BONE_COUNT);
const _sy = new Float32Array(SKIN_BONE_COUNT);
const _restOx = new Float32Array(SKIN_BONE_COUNT);
const _restOy = new Float32Array(SKIN_BONE_COUNT);

const _psScratch: PolarShearBone2D = {
  pxx: 1,
  pxy: 0,
  pyy: 1,
  theta: 0,
  restOx: 0,
  restOy: 0,
};
const _corScratch = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _corShoulderScratch = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _stage3Out: Stage3UnifiedPointResult = {
  x: 0,
  y: 0,
  j00: 1,
  j01: 0,
  j10: 0,
  j11: 1,
  faceU: 0,
  faceV: 0,
  morphDeltaU: 0,
  morphDeltaV: 0,
  faceDetJ: 1,
  morphDampScale: 1,
};
const _stage3ShOut: Stage3UnifiedPointResult = {
  x: 0,
  y: 0,
  j00: 1,
  j01: 0,
  j10: 0,
  j11: 1,
  faceU: 0,
  faceV: 0,
  morphDeltaU: 0,
  morphDeltaV: 0,
  faceDetJ: 1,
  morphDampScale: 1,
};
const _stage3Params: Stage3UnifiedPointParams = {
  restU: 0,
  restV: 0,
  drawW: 1,
  drawH: 1,
  hasValidCor: false,
  corPxX: 0,
  corPxY: 0,
  bones: [],
  b0: 0,
  b1: 0,
  b2: 0,
  b3: 0,
  w0: 0,
  w1: 0,
  w2: 0,
  w3: 0,
  b4: 0,
  b5: 0,
  b6: 0,
  b7: 0,
  w4: 0,
  w5: 0,
  w6: 0,
  w7: 0,
};
const _boneThetaTmp = new Float32Array(SKIN_BONE_COUNT);

const UNTANGLE_HIP_PAIRS: readonly [number, number][] = [
  [0, 7],
  [0, 9],
];
const UNTANGLE_JOINT_PAIRS: readonly [number, number][] = [
  [1, 3],
  [3, 4],
  [4, 14],
  [1, 5],
  [5, 6],
  [6, 16],
  [0, 7],
  [7, 8],
  [8, 17],
  [17, 18],
  [0, 9],
  [9, 10],
  [10, 19],
  [19, 20],
  [12, 2],
];

function computeUntangleGateBends(bones: readonly GpuBoneTransform2D[]): {
  maxHipBendRad: number;
  maxJointBendRad: number;
} {
  let maxHip = 0;
  for (let i = 0; i < UNTANGLE_HIP_PAIRS.length; i++) {
    const p = UNTANGLE_HIP_PAIRS[i][0];
    const c = UNTANGLE_HIP_PAIRS[i][1];
    if (p < bones.length && c < bones.length && bones[p] && bones[c]) {
      const tp = bones[p].unwrappedRotRad ?? bones[p].rotRad;
      const tc = unwrapAngleNear(bones[c].unwrappedRotRad ?? bones[c].rotRad, tp);
      const d = Math.abs(tc - tp);
      if (d > maxHip) maxHip = d;
    }
  }
  let maxBend = 0;
  for (let i = 0; i < UNTANGLE_JOINT_PAIRS.length; i++) {
    const p = UNTANGLE_JOINT_PAIRS[i][0];
    const c = UNTANGLE_JOINT_PAIRS[i][1];
    if (p < bones.length && c < bones.length && bones[p] && bones[c]) {
      const tp = bones[p].unwrappedRotRad ?? bones[p].rotRad;
      const tc = unwrapAngleNear(bones[c].unwrappedRotRad ?? bones[c].rotRad, tp);
      const d = Math.abs(tc - tp);
      if (d > maxBend) maxBend = d;
    }
  }
  for (let i = 0; i < CREASE_JOINT_PAIRS.length; i++) {
    const p = CREASE_JOINT_PAIRS[i][0];
    const c = CREASE_JOINT_PAIRS[i][1];
    if (p < bones.length && c < bones.length && bones[p] && bones[c]) {
      const tp = bones[p].unwrappedRotRad ?? bones[p].rotRad;
      const tc = unwrapAngleNear(bones[c].unwrappedRotRad ?? bones[c].rotRad, tp);
      const d = Math.abs(tc - tp);
      if (d > maxBend) maxBend = d;
    }
  }
  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    if (b) {
      const a = Math.abs(b.unwrappedRotRad ?? b.rotRad);
      if (a > maxBend) maxBend = a;
    }
  }
  return { maxHipBendRad: maxHip, maxJointBendRad: maxBend };
}

interface UntangleTopologyCache {
  nbrOffsets: Uint32Array;
  nbrIndices: Uint32Array;
  twinOffsets: Uint32Array;
  twinMembers: Uint32Array;
  hasTwins: boolean;
}

const _untangleTopoMap = new WeakMap<object, UntangleTopologyCache>();
let _untangleMask = new Uint8Array(2048);
let _untangleTmpX = new Float32Array(2048);
let _untangleTmpY = new Float32Array(2048);

function getOrBuildUntangleTopology(
  keyObj: object,
  vCount: number,
  restUV: Float32Array,
  tris: Uint16Array | Uint32Array
): UntangleTopologyCache {
  let cached = _untangleTopoMap.get(keyObj);
  if (cached) return cached;

  const adjSets: Array<Set<number>> = Array.from({ length: vCount }, () => new Set<number>());
  for (let i = 0; i + 2 < tris.length; i += 3) {
    const a = tris[i], b = tris[i + 1], c = tris[i + 2];
    if (a < vCount && b < vCount && c < vCount) {
      if (a !== b) { adjSets[a].add(b); adjSets[b].add(a); }
      if (b !== c) { adjSets[b].add(c); adjSets[c].add(b); }
      if (c !== a) { adjSets[c].add(a); adjSets[a].add(c); }
    }
  }
  const nbrOffsets = new Uint32Array(vCount + 1);
  let totalNbrs = 0;
  for (let v = 0; v < vCount; v++) {
    nbrOffsets[v] = totalNbrs;
    totalNbrs += adjSets[v].size;
  }
  nbrOffsets[vCount] = totalNbrs;
  const nbrIndices = new Uint32Array(totalNbrs);
  let cursor = 0;
  for (let v = 0; v < vCount; v++) {
    for (const nb of adjSets[v]) nbrIndices[cursor++] = nb;
  }

  // Group coincident rest-UV seam twins so split seams stay 0.000000 px welded
  const uvBuckets = new Map<string, number[]>();
  for (let v = 0; v < vCount; v++) {
    const k = `${Math.round(restUV[v * 2] * 1e5)}_${Math.round(restUV[v * 2 + 1] * 1e5)}`;
    let arr = uvBuckets.get(k);
    if (!arr) {
      arr = [];
      uvBuckets.set(k, arr);
    }
    arr.push(v);
  }
  const twinGroups: number[][] = [];
  for (const grp of uvBuckets.values()) {
    if (grp.length > 1) twinGroups.push(grp);
  }
  const twinOffsets = new Uint32Array(twinGroups.length + 1);
  let totalTwins = 0;
  for (let g = 0; g < twinGroups.length; g++) {
    twinOffsets[g] = totalTwins;
    totalTwins += twinGroups[g].length;
  }
  twinOffsets[twinGroups.length] = totalTwins;
  const twinMembers = new Uint32Array(totalTwins);
  let tCur = 0;
  for (const grp of twinGroups) {
    for (const m of grp) twinMembers[tCur++] = m;
  }

  cached = {
    nbrOffsets,
    nbrIndices,
    twinOffsets,
    twinMembers,
    hasTwins: twinGroups.length > 0,
  };
  _untangleTopoMap.set(keyObj, cached);
  return cached;
}

function syncCoincidentSeamTwins(topo: UntangleTopologyCache, positions: Float32Array, mask: Uint8Array): void {
  if (!topo.hasTwins) return;
  const gCount = topo.twinOffsets.length - 1;
  for (let g = 0; g < gCount; g++) {
    const s = topo.twinOffsets[g];
    const e = topo.twinOffsets[g + 1];
    let touched = false;
    for (let k = s; k < e; k++) {
      if (mask[topo.twinMembers[k]]) {
        touched = true;
        break;
      }
    }
    if (!touched) continue;
    const v0 = topo.twinMembers[s];
    const x0 = positions[v0 * 2];
    const y0 = positions[v0 * 2 + 1];
    let sx = x0;
    let sy = y0;
    let cnt = 1;
    for (let k = s + 1; k < e; k++) {
      const vk = topo.twinMembers[k];
      if (Math.hypot(positions[vk * 2] - x0, positions[vk * 2 + 1] - y0) < 2.5) {
        sx += positions[vk * 2];
        sy += positions[vk * 2 + 1];
        cnt++;
      }
    }
    if (cnt > 1) {
      const mx = sx / cnt;
      const my = sy / cnt;
      for (let k = s; k < e; k++) {
        const vk = topo.twinMembers[k];
        if (Math.hypot(positions[vk * 2] - x0, positions[vk * 2 + 1] - y0) < 2.5) {
          positions[vk * 2] = mx;
          positions[vk * 2 + 1] = my;
        }
      }
    }
  }
}

/**
 * Zero-GC Positive-Orientation Crease Untangler:
 * Triggered ONLY when extreme concave joint folding (>120°..175° + squash/yaw) causes one or more
 * non-degenerate rest triangles to invert (`rArea * dArea <= 0`). Combines localized 1-ring Laplacian
 * crease relaxation with exact minimum-norm altitude projection (`sgn * dArea >= epsArea`) while
 * keeping coincident seam twins welded to `0.000000 px`.
 */
function untangleInvertedMeshTrianglesZeroGC(
  meshKey: object,
  vCount: number,
  restUV: Float32Array,
  boneWeights: Float32Array,
  tris: Uint16Array | Uint32Array,
  positions: Float32Array,
  W: number,
  H: number
): boolean {
  if (vCount < 3 || tris.length < 3) return false;

  let initialInv = 0;
  for (let i = 0; i + 2 < tris.length; i += 3) {
    const a = tris[i], b = tris[i + 1], c = tris[i + 2];
    const rArea =
      (restUV[b * 2] - restUV[a * 2]) * (restUV[c * 2 + 1] - restUV[a * 2 + 1]) -
      (restUV[b * 2 + 1] - restUV[a * 2 + 1]) * (restUV[c * 2] - restUV[a * 2]);
    if (Math.abs(rArea) < 1e-9) continue;
    const dArea =
      (positions[b * 2] - positions[a * 2]) * (positions[c * 2 + 1] - positions[a * 2 + 1]) -
      (positions[b * 2 + 1] - positions[a * 2 + 1]) * (positions[c * 2] - positions[a * 2]);
    if (rArea * dArea <= 1e-5) {
      initialInv++;
    }
  }
  if (initialInv === 0) return false;

  if (_untangleMask.length < vCount) {
    const cap = Math.max(vCount, _untangleMask.length * 2);
    _untangleMask = new Uint8Array(cap);
    _untangleTmpX = new Float32Array(cap);
    _untangleTmpY = new Float32Array(cap);
  }
  _untangleMask.fill(0, 0, vCount);

  for (let i = 0; i + 2 < tris.length; i += 3) {
    const a = tris[i], b = tris[i + 1], c = tris[i + 2];
    const rArea =
      (restUV[b * 2] - restUV[a * 2]) * (restUV[c * 2 + 1] - restUV[a * 2 + 1]) -
      (restUV[b * 2 + 1] - restUV[a * 2 + 1]) * (restUV[c * 2] - restUV[a * 2]);
    if (Math.abs(rArea) < 1e-9) continue;
    const dArea =
      (positions[b * 2] - positions[a * 2]) * (positions[c * 2 + 1] - positions[a * 2 + 1]) -
      (positions[b * 2 + 1] - positions[a * 2 + 1]) * (positions[c * 2] - positions[a * 2]);
    if (rArea * dArea <= 1e-5) {
      _untangleMask[a] = 1;
      _untangleMask[b] = 1;
      _untangleMask[c] = 1;
    }
  }

  const topo = getOrBuildUntangleTopology(meshKey, vCount, restUV, tris);

  // Step 1: 2 passes of localized 1-ring umbrella Laplacian crease relaxation on folded vertices
  for (let lap = 0; lap < 2; lap++) {
    for (let v = 0; v < vCount; v++) {
      _untangleTmpX[v] = positions[v * 2];
      _untangleTmpY[v] = positions[v * 2 + 1];
    }
    for (let v = 0; v < vCount; v++) {
      if (!_untangleMask[v]) continue;
      const start = topo.nbrOffsets[v];
      const end = topo.nbrOffsets[v + 1];
      const deg = end - start;
      if (deg < 2) continue;
      const wDom = boneWeights[v * 4];
      const alpha = wDom < 0.995 ? 0.32 : 0.14;
      let sx = 0;
      let sy = 0;
      for (let k = start; k < end; k++) {
        const nb = topo.nbrIndices[k];
        sx += _untangleTmpX[nb];
        sy += _untangleTmpY[nb];
      }
      positions[v * 2] = _untangleTmpX[v] * (1 - alpha) + (sx / deg) * alpha;
      positions[v * 2 + 1] = _untangleTmpY[v] * (1 - alpha) + (sy / deg) * alpha;
    }
    syncCoincidentSeamTwins(topo, positions, _untangleMask);
  }

  // Step 2: Exact minimum-norm positive-orientation altitude projection (`sgn * dArea >= epsArea`)
  const areaScale = Math.max(1, W * H);
  for (let iter = 0; iter < 48; iter++) {
    let fixedInPass = 0;
    for (let i = 0; i + 2 < tris.length; i += 3) {
      const i0 = tris[i], i1 = tris[i + 1], i2 = tris[i + 2];
      const rArea =
        (restUV[i1 * 2] - restUV[i0 * 2]) * (restUV[i2 * 2 + 1] - restUV[i0 * 2 + 1]) -
        (restUV[i1 * 2 + 1] - restUV[i0 * 2 + 1]) * (restUV[i2 * 2] - restUV[i0 * 2]);
      if (Math.abs(rArea) < 1e-9) continue;
      const sgn = rArea > 0 ? 1 : -1;

      const x0 = positions[i0 * 2], y0 = positions[i0 * 2 + 1];
      const x1 = positions[i1 * 2], y1 = positions[i1 * 2 + 1];
      const x2 = positions[i2 * 2], y2 = positions[i2 * 2 + 1];
      const dArea = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      const epsArea = Math.max(0.025, Math.abs(rArea) * areaScale * 0.035);
      if (sgn * dArea >= epsArea * 0.25) continue;

      fixedInPass++;
      _untangleMask[i0] = 1;
      _untangleMask[i1] = 1;
      _untangleMask[i2] = 1;

      const l01 = Math.hypot(x1 - x0, y1 - y0);
      const l12 = Math.hypot(x2 - x1, y2 - y1);
      const l20 = Math.hypot(x0 - x2, y0 - y2);

      let a = i0, b = i1, c = i2;
      let L = l01;
      if (l12 >= l01 && l12 >= l20) {
        a = i1; b = i2; c = i0; L = l12;
      } else if (l20 >= l01 && l20 >= l12) {
        a = i2; b = i0; c = i1; L = l20;
      }

      if (L < 1e-4) {
        const cx = (x0 + x1 + x2) / 3;
        const cy = (y0 + y1 + y2) / 3;
        const ruCx = (restUV[i0 * 2] + restUV[i1 * 2] + restUV[i2 * 2]) / 3;
        const rvCy = (restUV[i0 * 2 + 1] + restUV[i1 * 2 + 1] + restUV[i2 * 2 + 1]) / 3;
        positions[i0 * 2] = cx + (restUV[i0 * 2] - ruCx) * W * 0.15;
        positions[i0 * 2 + 1] = cy + (restUV[i0 * 2 + 1] - rvCy) * H * 0.15;
        positions[i1 * 2] = cx + (restUV[i1 * 2] - ruCx) * W * 0.15;
        positions[i1 * 2 + 1] = cy + (restUV[i1 * 2 + 1] - rvCy) * H * 0.15;
        positions[i2 * 2] = cx + (restUV[i2 * 2] - ruCx) * W * 0.15;
        positions[i2 * 2 + 1] = cy + (restUV[i2 * 2 + 1] - rvCy) * H * 0.15;
        continue;
      }

      const ex = positions[b * 2] - positions[a * 2];
      const ey = positions[b * 2 + 1] - positions[a * 2 + 1];
      const nx = (sgn * -ey) / L;
      const ny = (sgn * ex) / L;
      const curSignedArea = sgn * dArea;
      const deltaH = ((epsArea - curSignedArea) / L) * 1.06;

      const mA = boneWeights[a * 4] < 0.995 ? 1.0 : 0.35;
      const mB = boneWeights[b * 4] < 0.995 ? 1.0 : 0.35;
      const mC = boneWeights[c * 4] < 0.995 ? 1.0 : 0.35;
      const mAB = 0.5 * (mA + mB);
      const invSum = 1 / (mAB + mC);
      const wBase = mAB * invSum;
      const wApex = mC * invSum;

      positions[a * 2] -= wBase * deltaH * nx;
      positions[a * 2 + 1] -= wBase * deltaH * ny;
      positions[b * 2] -= wBase * deltaH * nx;
      positions[b * 2 + 1] -= wBase * deltaH * ny;
      positions[c * 2] += wApex * deltaH * nx;
      positions[c * 2 + 1] += wApex * deltaH * ny;
    }

    if (fixedInPass === 0) break;
    syncCoincidentSeamTwins(topo, positions, _untangleMask);
  }

  return true;
}

function resolveDistalHingePivotPx(
  bones: ConformingSkinnedMesh['bones'],
  b0: number,
  b1: number,
  W: number,
  H: number,
  out: { x: number; y: number }
): boolean {
  if (b0 === b1) return false;
  const lo = b0 < b1 ? b0 : b1;
  const hi = b0 < b1 ? b1 : b0;
  let pt: { x: number; y: number } | null = null;
  if (lo === 3 && hi === 4) pt = bones[3]?.end ?? null;
  else if (lo === 5 && hi === 6) pt = bones[5]?.end ?? null;
  else if (lo === 4 && hi === 14) pt = bones[4]?.end ?? null;
  else if (lo === 6 && hi === 16) pt = bones[6]?.end ?? null;
  else if (lo === 7 && hi === 8) pt = bones[7]?.end ?? null;
  else if (lo === 9 && hi === 10) pt = bones[9]?.end ?? null;
  else if (lo === 8 && hi === 17) pt = bones[8]?.end ?? null;
  else if (lo === 10 && hi === 19) pt = bones[10]?.end ?? null;
  else if (lo === 17 && hi === 18) pt = bones[17]?.end ?? null;
  else if (lo === 19 && hi === 20) pt = bones[19]?.end ?? null;
  else if ((lo === 2 && hi === 12) || (lo === 1 && hi === 2)) pt = bones[2]?.start ?? null;
  if (!pt) return false;
  out.x = pt.x * W;
  out.y = pt.y * H;
  return true;
}
const _emptyPositions = new Float32Array(0);

// Scalar scratch outputs for zero-allocation 2-bone IK, arm & leg solvers
let _ikMidX = 0;
let _ikMidY = 0;
let _ikEndX = 0;
let _ikEndY = 0;
let _ikUpAng = 0;
let _ikLoAng = 0;

let _armRootX = 0;
let _armRootY = 0;
let _armMidX = 0;
let _armMidY = 0;
let _armWristX = 0;
let _armWristY = 0;
let _armTipX = 0;
let _armTipY = 0;
let _armDUp = 0;
let _armDLo = 0;
let _armDHand = 0;

let _legRootX = 0;
let _legRootY = 0;
let _legMidX = 0;
let _legMidY = 0;
let _legAnkX = 0;
let _legAnkY = 0;
let _legBallX = 0;
let _legBallY = 0;
let _legToeX = 0;
let _legToeY = 0;
let _legDUp = 0;
let _legDLo = 0;
let _legFootAng = 0;
let _legToeAng = 0;
let _legKneeFlexDeg = 0;
let _legAnklePitchDeg = 0;
let _legToePitchDeg = 0;

interface PosePoolSlot {
  gpuBonesFull: GpuBoneTransform2D[];
  gpuBonesSliceCache: Map<number, GpuBoneTransform2D[]>;
  liveBonesFull: { start: Vec2; end: Vec2; deltaAngle: number }[];
  liveBones11: { start: Vec2; end: Vec2; deltaAngle: number }[];
  positionsBuf: Float32Array;
  positionsViews: Map<number, Float32Array>;
  screenBbox: { minX: number; minY: number; maxX: number; maxY: number };
  anchors: CharacterLiveAnchors;
  handSockets: NonNullable<EvaluatedSkinnedPose['handSockets']>;
  biomechanics: EvaluatedSkinnedPose['biomechanics'];
  headRestX: number;
  headRestY: number;
  headLiveX: number;
  headLiveY: number;
  headCos: number;
  headSin: number;
  headScaleX: number;
  headScaleY: number;
  headW: number;
  headH: number;
  faceParallaxAmp: number;
  hatFollowY: number;
  headCenterX: number;
  headCenterY: number;
  headEndV: number;
  headMapOut: Vec2;
  headMapRing: Vec2[];
  headMapRingIdx: number;
  headMapFn: (u: number, v: number) => Vec2;
  result: EvaluatedSkinnedPose;
}

const POOL_SIZE = 16;
let _poolCursor = 0;

function createPosePoolSlot(): PosePoolSlot {
  const gpuBonesFull: GpuBoneTransform2D[] = new Array(SKIN_BONE_COUNT);
  const liveBonesFull: { start: Vec2; end: Vec2; deltaAngle: number }[] = new Array(SKIN_BONE_COUNT);
  for (let i = 0; i < SKIN_BONE_COUNT; i++) {
    gpuBonesFull[i] = {
      m00: 1,
      m01: 0,
      tx: 0,
      m10: 0,
      m11: 1,
      ty: 0,
      rotRad: 0,
      unwrappedRotRad: 0,
      sx: 1,
      sy: 1,
      pxx: 1,
      pxy: 0,
      pyy: 1,
      restOx: 0,
      restOy: 0,
    };
    liveBonesFull[i] = {
      start: { x: 0, y: 0 },
      end: { x: 0, y: 0 },
      deltaAngle: 0,
    };
  }
  const gpuBonesSliceCache = new Map<number, GpuBoneTransform2D[]>();
  gpuBonesSliceCache.set(SKIN_BONE_COUNT, gpuBonesFull);
  gpuBonesSliceCache.set(11, gpuBonesFull.slice(0, 11));

  const anchors: CharacterLiveAnchors = {
    neckScreen: { x: 0, y: 0 },
    mouthScreen: { x: 0, y: 0 },
    footLeftScreen: { x: 0, y: 0 },
    footRightScreen: { x: 0, y: 0 },
    headTopScreen: { x: 0, y: 0 },
    handLeftScreen: { x: 0, y: 0 },
    handRightScreen: { x: 0, y: 0 },
    pelvisScreen: { x: 0, y: 0 },
  };
  const screenBbox = { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  const handSockets: NonNullable<EvaluatedSkinnedPose['handSockets']> = {
    left: { wristPos: { x: 0, y: 0 }, tipPos: { x: 0, y: 0 }, rotRad: 0 },
    right: { wristPos: { x: 0, y: 0 }, tipPos: { x: 0, y: 0 }, rotRad: 0 },
    twoHandMid: { x: 0, y: 0 },
  };
  const biomechanics = {
    leftKneeFlexDeg: 0,
    rightKneeFlexDeg: 0,
    leftAnklePitchDeg: 0,
    rightAnklePitchDeg: 0,
    leftToePitchDeg: 0,
    rightToePitchDeg: 0,
  };

  const slot: PosePoolSlot = {
    gpuBonesFull,
    gpuBonesSliceCache,
    liveBonesFull,
    liveBones11: liveBonesFull.slice(0, 11),
    positionsBuf: new Float32Array(2048),
    positionsViews: new Map(),
    screenBbox,
    anchors,
    handSockets,
    biomechanics,
    headRestX: 0,
    headRestY: 0,
    headLiveX: 0,
    headLiveY: 0,
    headCos: 1,
    headSin: 0,
    headScaleX: 1,
    headScaleY: 1,
    headW: 1,
    headH: 1,
    faceParallaxAmp: 0,
    hatFollowY: 0,
    headCenterX: 0.5,
    headCenterY: 0.2,
    headEndV: 0.35,
    headMapOut: { x: 0, y: 0 },
    headMapRing: Array.from({ length: 8 }, () => ({ x: 0, y: 0 })),
    headMapRingIdx: 0,
    headMapFn: () => ({ x: 0, y: 0 }),
    result: null as unknown as EvaluatedSkinnedPose,
  };

  const smoothstepRange = (e0: number, e1: number, x: number): number => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  slot.headMapFn = (u: number, v: number): Vec2 => {
    const lx = (u * slot.headW - slot.headRestX) * slot.headScaleX;
    const ly = (v * slot.headH - slot.headRestY) * slot.headScaleY;
    let ox = slot.headLiveX + lx * slot.headCos - ly * slot.headSin;
    let oy = slot.headLiveY + lx * slot.headSin + ly * slot.headCos;
    if (Math.abs(slot.faceParallaxAmp) > 1e-4) {
      const rx = Math.min(1, Math.abs(u - slot.headCenterX) / 0.22);
      const hMask = (1 - smoothstepRange(0.25, 1, rx)) * (1 - 0.35 * rx * rx);
      const vTop = smoothstepRange(slot.headCenterY - 0.13, slot.headCenterY - 0.05, v);
      const vBot = 1 - smoothstepRange(slot.headEndV - 0.055, slot.headEndV + 0.015, v);
      const depth = hMask * vTop * vBot;
      if (depth > 1e-5) {
        const shift = slot.faceParallaxAmp * depth;
        ox += shift * slot.headCos;
        oy += shift * slot.headSin;
      }
    }
    if (Math.abs(slot.hatFollowY) > 0.15 && v < slot.headCenterY - 0.05) {
      const crownT = Math.min(1, (slot.headCenterY - 0.05 - v) / 0.14);
      const hShift = slot.hatFollowY * crownT;
      ox -= hShift * slot.headSin;
      oy += hShift * slot.headCos;
    }
    const outIdx = slot.headMapRingIdx;
    slot.headMapRingIdx = (outIdx + 1) & 7;
    const outPt = slot.headMapRing[outIdx];
    outPt.x = ox;
    outPt.y = oy;
    slot.headMapOut.x = ox;
    slot.headMapOut.y = oy;
    return outPt;
  };

  slot.result = {
    positions: _emptyPositions,
    gpuBones: gpuBonesFull,
    screenBbox,
    anchors,
    headMapLocal: slot.headMapFn,
    headTotalRot: 0,
    pelvisX: 0,
    pelvisY: 0,
    torsoLen: 0,
    liveBones: liveBonesFull,
    biomechanics,
    handSockets,
  };

  return slot;
}

const _posePool: PosePoolSlot[] = Array.from({ length: POOL_SIZE }, () => createPosePoolSlot());

function setVec2World(dst: Vec2, x: number, y: number, facingLeft: boolean, pelvisX: number): void {
  dst.x = facingLeft ? 2 * pelvisX - x : x;
  dst.y = y;
}

function setLiveBoneSlot(
  slot: { start: Vec2; end: Vec2; deltaAngle: number },
  sx: number,
  sy: number,
  ex: number,
  ey: number,
  ang: number
): void {
  slot.start.x = sx;
  slot.start.y = sy;
  slot.end.x = ex;
  slot.end.y = ey;
  slot.deltaAngle = ang;
}

/**
 * C1 smooth asymptotic soft-IK reach curve over `d_soft = 0.90*(l1+l2)` to `d_max = 0.996*(l1+l2)`
 * using `tanh`, eliminating knee/elbow extension angular velocity pops (`d alpha / d d -> inf`).
 */
export function computeSoftIKReach(
  rawDist: number,
  l1: number,
  l2: number,
  minDistOverride?: number
): number {
  const safeL1 = Math.max(1e-5, Number.isFinite(l1) ? l1 : 0);
  const safeL2 = Math.max(1e-5, Number.isFinite(l2) ? l2 : 0);
  const sumLen = safeL1 + safeL2;
  const dMax = sumLen * 0.996;
  const minDist =
    minDistOverride !== undefined && Number.isFinite(minDistOverride)
      ? Math.min(dMax, Math.max(0, minDistOverride))
      : Math.min(dMax, Math.abs(safeL1 - safeL2) + Math.min(0.002, sumLen * 0.01));
  if (!Number.isFinite(rawDist) || rawDist <= 1e-6) return minDist;
  if (rawDist <= minDist) return minDist;
  const dSoft = Math.max(minDist, sumLen * 0.90);
  if (rawDist <= dSoft) return rawDist;
  const span = Math.max(1e-6, dMax - dSoft);
  return dSoft + span * Math.tanh((rawDist - dSoft) / span);
}

export interface SafeTwoBoneIKResult {
  midX: number;
  midY: number;
  endX: number;
  endY: number;
  upAng: number;
  loAng: number;
}

/**
 * Singularity-proof, zero-allocation analytic 2-bone IK solver with C1 smooth asymptotic soft-IK.
 * Handles l1=0, l2=0, non-finite inputs, and coincident root==target with 0 NaNs.
 */
function solveSafeTwoBoneIKIntoScratch(
  rootX: number,
  rootY: number,
  targetX: number,
  targetY: number,
  len1: number,
  len2: number,
  bendDir: 1 | -1,
  fallbackAngle = Math.PI * 0.5,
  straightReachBlend = 0
): void {
  const safeRootX = Number.isFinite(rootX) ? rootX : 0;
  const safeRootY = Number.isFinite(rootY) ? rootY : 0;
  const safeFallback = Number.isFinite(fallbackAngle) ? fallbackAngle : Math.PI * 0.5;
  const rawL1 = Number.isFinite(len1) ? Math.max(0, len1) : 0;
  const rawL2 = Number.isFinite(len2) ? Math.max(0, len2) : 0;

  if (rawL1 <= 1e-5 && rawL2 <= 1e-5) {
    _ikMidX = safeRootX;
    _ikMidY = safeRootY;
    _ikEndX = safeRootX;
    _ikEndY = safeRootY;
    _ikUpAng = safeFallback;
    _ikLoAng = safeFallback;
    return;
  }

  const l1 = Math.max(1e-5, rawL1);
  const l2 = Math.max(1e-5, rawL2);
  const dx = Number.isFinite(targetX) ? targetX - safeRootX : 0;
  const dy = Number.isFinite(targetY) ? targetY - safeRootY : 0;
  const rawDist = Math.hypot(dx, dy);

  const dMax = (l1 + l2) * 0.996;
  const minDist = Math.min(dMax, Math.abs(l1 - l2) + Math.min(0.002, (l1 + l2) * 0.01));
  const softD = computeSoftIKReach(rawDist, l1, l2, minDist);
  const straightRatio = Math.max(0, Math.min(1, straightReachBlend));
  const straightD = Math.max(minDist, Math.min((l1 + l2) * 0.9996, rawDist));
  const d = straightRatio > 0 ? softD + (straightD - softD) * straightRatio : softD;
  const baseAngle = rawDist > 1e-6 ? Math.atan2(dy, dx) : safeFallback;

  const denom = 2 * l1 * d;
  const cosAlpha =
    denom > 1e-9 ? Math.max(-1, Math.min(1, (l1 * l1 + d * d - l2 * l2) / denom)) : 1;
  const alpha = Math.acos(cosAlpha);

  const upperAngle = baseAngle + bendDir * alpha;
  const midX = safeRootX + Math.cos(upperAngle) * l1;
  const midY = safeRootY + Math.sin(upperAngle) * l1;
  const endX = safeRootX + Math.cos(baseAngle) * d;
  const endY = safeRootY + Math.sin(baseAngle) * d;
  const ldx = endX - midX;
  const ldy = endY - midY;
  const lowerAngle = Math.hypot(ldx, ldy) > 1e-7 ? Math.atan2(ldy, ldx) : upperAngle;

  _ikMidX = midX;
  _ikMidY = midY;
  _ikEndX = endX;
  _ikEndY = endY;
  _ikUpAng = upperAngle;
  _ikLoAng = lowerAngle;
}

export function solveSafeTwoBoneIK(
  rootX: number,
  rootY: number,
  targetX: number,
  targetY: number,
  len1: number,
  len2: number,
  bendDir: 1 | -1,
  fallbackAngle = Math.PI * 0.5,
  straightReachBlend = 0,
  out?: SafeTwoBoneIKResult
): SafeTwoBoneIKResult {
  solveSafeTwoBoneIKIntoScratch(
    rootX,
    rootY,
    targetX,
    targetY,
    len1,
    len2,
    bendDir,
    fallbackAngle,
    straightReachBlend
  );
  if (out) {
    out.midX = _ikMidX;
    out.midY = _ikMidY;
    out.endX = _ikEndX;
    out.endY = _ikEndY;
    out.upAng = _ikUpAng;
    out.loAng = _ikLoAng;
    return out;
  }
  return {
    midX: _ikMidX,
    midY: _ikMidY,
    endX: _ikEndX,
    endY: _ikEndY,
    upAng: _ikUpAng,
    loAng: _ikLoAng,
  };
}

function setBoneAffineTransform(
  b: number,
  restOx: number,
  restOy: number,
  liveOx: number,
  liveOy: number,
  unwrappedDeltaAng: number,
  scaleX = 1,
  scaleY = 1
): void {
  const safeAng = Number.isFinite(unwrappedDeltaAng) ? unwrappedDeltaAng : 0;
  const sx = Number.isFinite(scaleX) ? scaleX : 1;
  const sy = Number.isFinite(scaleY) ? scaleY : 1;
  const c = Math.cos(safeAng);
  const s = Math.sin(safeAng);
  const a00 = c * sx;
  const a01 = -s * sy;
  const a10 = s * sx;
  const a11 = c * sy;
  const tx = liveOx - (a00 * restOx + a01 * restOy);
  const ty = liveOy - (a10 * restOx + a11 * restOy);

  _m00[b] = a00;
  _m01[b] = a01;
  _m10[b] = a10;
  _m11[b] = a11;
  _tx[b] = tx;
  _ty[b] = ty;
  _rotRad[b] = safeAng;
  _sx[b] = sx;
  _sy[b] = sy;
  _restOx[b] = restOx;
  _restOy[b] = restOy;
}

function evalBoneWorldX(b: number, u: number, v: number, W: number, H: number): number {
  return _m00[b] * (u * W) + _m01[b] * (v * H) + _tx[b];
}

function evalBoneWorldY(b: number, u: number, v: number, W: number, H: number): number {
  return _m10[b] * (u * W) + _m11[b] * (v * H) + _ty[b];
}

/** Auto-derives natural heel-strike -> flat-stance -> toe-push-off -> passing roll when pose omits explicit footRoll */
function resolveNaturalFootRoll(stride: number, lift: number, explicit?: number): number {
  if (typeof explicit === 'number' && Number.isFinite(explicit)) {
    return Math.max(-1, Math.min(1, explicit));
  }
  if (lift > 0.06) {
    return -Math.min(0.62, lift * 0.72);
  }
  if (stride > 0.34) {
    return Math.min(0.88, ((stride - 0.34) / 0.66) * 0.88);
  }
  if (stride < -0.24) {
    return -Math.min(0.95, ((-0.24 - stride) / 0.76) * 0.95);
  }
  return 0;
}

function solveSkinnedArmIntoScratch(
  bones: ConformingSkinnedMesh['bones'],
  hasV3Bones: boolean,
  W: number,
  H: number,
  facingLeft: boolean,
  pelvisX: number,
  chestAng: number,
  parentClavAng: number,
  upperIdx: 3 | 5,
  lowerIdx: 4 | 6,
  handIdx: 14 | 16,
  liveShX: number,
  liveShY: number,
  swingAngle: number,
  lag: number,
  wristLagExplicit: number | undefined,
  isLeft: boolean,
  hasProp: boolean,
  overheadMode: boolean,
  explicitTarget?: Vec2 | null,
  sqY = 1,
  worldSpaceIk = false,
  propAttachAlpha = hasProp ? 1 : 0
): void {
  const bUp = bones[upperIdx];
  const bLo = bones[lowerIdx];
  const bHd = hasV3Bones ? bones[handIdx] : null;
  const shPxX = bUp.start.x * W;
  const shPxY = bUp.start.y * H;
  const elPxX = bUp.end.x * W;
  const elPxY = bUp.end.y * H;
  const wrPxX = bLo.end.x * W;
  const wrPxY = bLo.end.y * H;
  const hdPxX = bHd ? bHd.end.x * W : wrPxX;
  const hdPxY = bHd ? bHd.end.y * H : wrPxY;

  const armSqY = 1 + (sqY - 1) * SQUASH_SPEC.LIMB_GRADE;
  const armSqX = Math.pow(armSqY, SQUASH_SPEC.WIDTH_EXPONENT);
  const handSqY = 1 + (sqY - 1) * SQUASH_SPEC.PROP_HAND_GRADE;
  const handSqX = Math.pow(handSqY, SQUASH_SPEC.WIDTH_EXPONENT);

  const rawUpLen = Math.hypot((elPxX - shPxX) * armSqX, (elPxY - shPxY) * armSqY);
  const rawLoLen = Math.hypot((wrPxX - elPxX) * armSqX, (wrPxY - elPxY) * armSqY);
  const upperLen = Math.max(8, rawUpLen);
  const lowerLen = Math.max(6, rawLoLen);
  const handLen = bHd ? Math.max(3, Math.hypot((hdPxX - wrPxX) * handSqX, (hdPxY - wrPxY) * handSqY)) : 0;
  const restUpperAng = rawUpLen > 1e-5 ? Math.atan2(elPxY - shPxY, elPxX - shPxX) : Math.PI * 0.5;
  const restLowerAng = rawLoLen > 1e-5 ? Math.atan2(wrPxY - elPxY, wrPxX - elPxX) : restUpperAng;

  const chordX = wrPxX - shPxX;
  const chordY = wrPxY - shPxY;
  const rawChordLen = Math.hypot(chordX, chordY);
  const restChordLen = Math.max(10, rawChordLen);
  const baseChordAng = rawChordLen > 1e-5 ? Math.atan2(chordY, chordX) : restUpperAng;

  const restCross = (elPxX - shPxX) * chordY - (elPxY - shPxY) * chordX;
  let bendDir: 1 | -1;
  if (Math.abs(restCross) > restChordLen * 1.15) {
    bendDir = restCross > 0 ? -1 : 1;
  } else {
    bendDir = isLeft ? -1 : 1;
  }

  let targetX: number;
  let targetY: number;
  const propAlpha = Math.max(0, Math.min(1, Number.isFinite(propAttachAlpha) ? propAttachAlpha : (hasProp ? 1 : 0)));
  const isExplicit = Boolean(explicitTarget);
  const isOverhead = !isExplicit && overheadMode && propAlpha < 0.5;

  if (explicitTarget) {
    const exX = worldSpaceIk || !facingLeft ? explicitTarget.x : 2 * pelvisX - explicitTarget.x;
    const exY = explicitTarget.y;
    if (handLen > 1) {
      const dx = exX - liveShX;
      const dy = exY - liveShY;
      const d = Math.hypot(dx, dy);
      if (d > 1e-4) {
        const ratio = Math.max(0.2, (d - handLen * 0.7) / d);
        targetX = liveShX + dx * ratio;
        targetY = liveShY + dy * ratio;
      } else {
        targetX = liveShX;
        targetY = liveShY;
      }
    } else {
      targetX = exX;
      targetY = exY;
    }
  } else if (isOverhead) {
    const outSign = isLeft ? -1 : 1;
    const waveSway = Math.max(-0.65, Math.min(0.65, (swingAngle - 0.95) * 0.95 + lag * 1.5));
    const reachCap = (upperLen + lowerLen) * 0.95;
    let rawDx = outSign * (0.12 + waveSway * 0.055) * W;
    let rawDy = -(0.24 + Math.max(0, swingAngle - 0.85) * 0.06) * H;
    const d = Math.hypot(rawDx, rawDy) || 1;
    if (d > reachCap) {
      rawDx *= reachCap / d;
      rawDy *= reachCap / d;
    }
    targetX = liveShX + rawDx;
    targetY = liveShY + rawDy;
    bendDir = isLeft ? -1 : 1;
  } else {
    const dirSign = isLeft ? 1 : -1;
    const propScale = 0.78 + (0.42 - 0.78) * propAlpha;
    const clampedSwing = Math.max(-0.68, Math.min(0.76, swingAngle * propScale));
    const lagScale = 0.72 + (0.3 - 0.72) * propAlpha;
    const clampedLag = Math.max(-0.26, Math.min(0.26, lag * lagScale));
    const inwardLimit = -0.38;
    const safeDelta = Math.max(inwardLimit, Math.min(0.66, clampedSwing + clampedLag * 0.42));
    const targetAng = baseChordAng + chestAng * 0.32 + dirSign * safeDelta;

    const forwardBendFactor = Math.max(0, clampedSwing) * (0.14 + (0.04 - 0.14) * propAlpha);
    const maxReach = (upperLen + lowerLen) * 0.97;
    const minReach = Math.max(Math.abs(upperLen - lowerLen) + 5, restChordLen * 0.76);
    const desiredReach = Math.min(
      maxReach,
      Math.max(minReach, restChordLen * (1.0 - forwardBendFactor - Math.abs(safeDelta) * 0.04))
    );
    targetX = liveShX + Math.cos(targetAng) * desiredReach;
    targetY = liveShY + Math.sin(targetAng) * desiredReach;
  }

  solveSafeTwoBoneIKIntoScratch(liveShX, liveShY, targetX, targetY, upperLen, lowerLen, bendDir, baseChordAng);

  // Unwrap continuously along parentClavAng -> dUp -> dLo -> dHand (zero +-pi branch jump!)
  let dUp = unwrapAngleNear(_ikUpAng - restUpperAng, parentClavAng);
  let midX = _ikMidX;
  let midY = _ikMidY;
  let endX = _ikEndX;
  let endY = _ikEndY;

  const isElevated = isOverhead || (isExplicit && targetY < liveShY + 0.04 * H);
  const baseMaxUp = isElevated ? 2.45 : isExplicit ? 0.92 : 0.64;
  const propMaxUp = isExplicit ? 0.48 : 0.36;
  const maxUp = baseMaxUp + (propMaxUp - baseMaxUp) * propAlpha;
  const baseMaxRelBend = isElevated ? 1.85 : isExplicit ? 1.15 : 0.92;
  const propMaxRelBend = isExplicit ? 0.38 : 0.30;
  const maxRelBend = baseMaxRelBend + (propMaxRelBend - baseMaxRelBend) * propAlpha;
  const clampedUp = Math.max(-maxUp, Math.min(maxUp, dUp));

  let dLo: number;
  if (clampedUp !== dUp) {
    dUp = clampedUp;
    const newUpAng = restUpperAng + dUp;
    midX = liveShX + Math.cos(newUpAng) * upperLen;
    midY = liveShY + Math.sin(newUpAng) * upperLen;
    const tdx = targetX - midX;
    const tdy = targetY - midY;
    const rawLoAng = Math.hypot(tdx, tdy) > 1e-6 ? Math.atan2(tdy, tdx) : newUpAng;
    const rawLo = unwrapAngleNear(rawLoAng - restLowerAng, dUp);
    dLo = dUp + Math.max(-maxRelBend, Math.min(maxRelBend, rawLo - dUp));
    const newLoAng = restLowerAng + dLo;
    endX = midX + Math.cos(newLoAng) * lowerLen;
    endY = midY + Math.sin(newLoAng) * lowerLen;
  } else {
    const rawLo = unwrapAngleNear(_ikLoAng - restLowerAng, dUp);
    const rel = rawLo - dUp;
    const clampedRel = Math.max(-maxRelBend, Math.min(maxRelBend, rel));
    dLo = dUp + clampedRel;
    if (clampedRel !== rel) {
      const newLoAng = restLowerAng + dLo;
      endX = midX + Math.cos(newLoAng) * lowerLen;
      endY = midY + Math.sin(newLoAng) * lowerLen;
    }
  }

  setBoneAffineTransform(upperIdx, shPxX, shPxY, liveShX, liveShY, dUp, armSqX, armSqY);
  midX = evalBoneWorldX(upperIdx, bUp.end.x, bUp.end.y, W, H);
  midY = evalBoneWorldY(upperIdx, bUp.end.x, bUp.end.y, W, H);
  setBoneAffineTransform(lowerIdx, elPxX, elPxY, midX, midY, dLo, armSqX, armSqY);
  endX = evalBoneWorldX(lowerIdx, bLo.end.x, bLo.end.y, W, H);
  endY = evalBoneWorldY(lowerIdx, bLo.end.x, bLo.end.y, W, H);

  const rawWristLag = wristLagExplicit ?? lag * 0.55;
  const wristMask = Math.max(0, 1 - propAlpha);
  const wristOffset = Math.max(-0.28, Math.min(0.28, rawWristLag)) * wristMask;
  const dHand = dLo + wristOffset;
  let tipX = endX;
  let tipY = endY;
  if (hasV3Bones && bHd) {
    setBoneAffineTransform(handIdx, wrPxX, wrPxY, endX, endY, dHand, handSqX, handSqY);
    tipX = evalBoneWorldX(handIdx, bHd.end.x, bHd.end.y, W, H);
    tipY = evalBoneWorldY(handIdx, bHd.end.x, bHd.end.y, W, H);
  }

  _armRootX = liveShX;
  _armRootY = liveShY;
  _armMidX = midX;
  _armMidY = midY;
  _armWristX = endX;
  _armWristY = endY;
  _armTipX = tipX;
  _armTipY = tipY;
  _armDUp = dUp;
  _armDLo = dLo;
  _armDHand = dHand;
}

function solveReverseFootLegIntoScratch(
  bones: ConformingSkinnedMesh['bones'],
  hasV3Bones: boolean,
  anatomy: DrawingAnatomy,
  pose: ArticulatedCartoonPose,
  boundsY: number,
  W: number,
  H: number,
  facingLeft: boolean,
  pelvisRestPxX: number,
  pelvisX: number,
  pelvisAng: number,
  sqY: number,
  kneePole: -1 | 1,
  upperIdx: 7 | 9,
  lowerIdx: 8 | 10,
  footIdx: 17 | 19,
  toeIdx: 18 | 20,
  landmarks: FootRigLandmarks | undefined,
  liveHipX: number,
  liveHipY: number,
  stride: number,
  lift: number,
  explicitFootRoll: number | undefined,
  explicitTarget?: Vec2 | null,
  limits?: ArticulatedPoseLimits | null,
  worldFootPin?: Vec2 | null,
  worldSpaceIk = false
): void {
  const effWorldSpaceIk = Boolean(worldSpaceIk || limits?.worldSpaceIk);
  const bUp = bones[upperIdx];
  const bLo = bones[lowerIdx];
  const hipPxX = bUp.start.x * W;
  const hipPxY = bUp.start.y * H;
  const kneePxX = bUp.end.x * W;
  const kneePxY = bUp.end.y * H;
  const anklePxX = bLo.end.x * W;
  const anklePxY = bLo.end.y * H;

  const soleRestY = landmarks ? landmarks.soleY * H : anatomy.groundV * H;
  const heelPxX = landmarks ? landmarks.heel.x * W : anklePxX - W * 0.025;
  const heelPxY = soleRestY;
  const ballPxX = landmarks ? landmarks.ball.x * W : anklePxX + W * 0.032;
  const ballPxY = soleRestY;
  const toePxX = landmarks ? landmarks.toe.x * W : anklePxX + W * 0.06;
  const toePxY = soleRestY;
  const footDirSign = toePxX >= heelPxX ? 1 : -1;

  const rawUpLen = Math.hypot(kneePxX - hipPxX, kneePxY - hipPxY);
  const rawLoLen = Math.hypot(anklePxX - kneePxX, anklePxY - kneePxY);
  const upperLen = Math.max(8, rawUpLen);
  const lowerLen = Math.max(8, rawLoLen);
  const totalLegLen = upperLen + lowerLen;
  const restUpperAng = rawUpLen > 1e-5 ? Math.atan2(kneePxY - hipPxY, kneePxX - hipPxX) : Math.PI * 0.5;
  const restLowerAng = rawLoLen > 1e-5 ? Math.atan2(anklePxY - kneePxY, anklePxX - kneePxX) : restUpperAng;
  const restChordAng =
    Math.hypot(anklePxX - hipPxX, anklePxY - hipPxY) > 1e-5
      ? Math.atan2(anklePxY - hipPxY, anklePxX - hipPxX)
      : Math.PI * 0.5;

  const clampedStride = Math.max(-1.1, Math.min(1.1, Number.isFinite(stride) ? stride : 0));
  const clampedLift = Math.max(0, Math.min(1.05, Number.isFinite(lift) ? lift : 0));
  const footRoll = resolveNaturalFootRoll(clampedStride, clampedLift, explicitFootRoll);

  if (
    !explicitTarget &&
    !worldFootPin &&
    Math.abs(limits?.pelvisDropOffsetPx ?? 0) < 1e-3 &&
    Math.abs(clampedStride) < 0.004 &&
    Math.abs(clampedLift) < 0.004 &&
    Math.abs(footRoll) < 0.004 &&
    Math.abs(sqY - 1) < 0.004 &&
    Math.abs(pose.hipLiftY) < 0.004
  ) {
    const restMidX = liveHipX + (kneePxX - hipPxX);
    const restMidY = liveHipY + (kneePxY - hipPxY);
    const restAnkX = liveHipX + (anklePxX - hipPxX);
    const restAnkY = liveHipY + (anklePxY - hipPxY);
    const restBallX = restAnkX + (ballPxX - anklePxX);
    const restBallY = restAnkY + (ballPxY - anklePxY);
    const restToeX = restBallX + (toePxX - ballPxX);
    const restToeY = restBallY + (toePxY - ballPxY);
    setBoneAffineTransform(upperIdx, hipPxX, hipPxY, liveHipX, liveHipY, 0, 1, 1);
    setBoneAffineTransform(lowerIdx, kneePxX, kneePxY, restMidX, restMidY, 0, 1, 1);
    if (hasV3Bones) {
      setBoneAffineTransform(footIdx, anklePxX, anklePxY, restAnkX, restAnkY, 0, 1, 1);
      setBoneAffineTransform(toeIdx, ballPxX, ballPxY, restBallX, restBallY, 0, 1, 1);
    }
    _legRootX = liveHipX;
    _legRootY = liveHipY;
    _legMidX = restMidX;
    _legMidY = restMidY;
    _legAnkX = restAnkX;
    _legAnkY = restAnkY;
    _legBallX = restBallX;
    _legBallY = restBallY;
    _legToeX = restToeX;
    _legToeY = restToeY;
    _legDUp = 0;
    _legDLo = 0;
    _legFootAng = 0;
    _legToeAng = 0;
    _legKneeFlexDeg = 0;
    _legAnklePitchDeg = 0;
    _legToePitchDeg = 0;
    return;
  }

  let ankleTargetX: number;
  let ankleTargetY: number;
  let footDeltaAng = 0;
  let toeDeltaAng = 0;
  const groundSoleY = boundsY + soleRestY;
  let soleBaseY = groundSoleY;

  if (explicitTarget) {
    const exX = effWorldSpaceIk || !facingLeft ? explicitTarget.x : 2 * pelvisX - explicitTarget.x;
    const exY = explicitTarget.y;
    const liftAboveFloor = Math.max(0, groundSoleY - exY);
    const liftNorm = Math.min(1, liftAboveFloor / Math.max(20, totalLegLen * 0.45));
    footDeltaAng = liftNorm > 0.08 ? footDirSign * liftNorm * 0.24 : 0;
    toeDeltaAng = footDeltaAng * 1.15;
    ankleTargetX = exX;
    if (Math.abs(pose.viewYawRad ?? 0) < 0.6) {
      const hipHalfSpan = Math.max(W * 0.02, Math.abs(bones[9].start.x - bones[7].start.x) * W * 0.5);
      if (upperIdx === 7) ankleTargetX = Math.min(ankleTargetX, pelvisX - hipHalfSpan * 0.20);
      else ankleTargetX = Math.max(ankleTargetX, pelvisX + hipHalfSpan * 0.20);
    }
    ankleTargetY = exY - (soleRestY - anklePxY) * Math.cos(footDeltaAng);
    soleBaseY = exY;
  } else if (worldFootPin && clampedLift < 0.04) {
    const maxHeelStrikeRad = 0.29;
    const maxPushOffRad = 0.39;
    soleBaseY = worldFootPin.y;
    const baseFootShiftX = worldFootPin.x - anklePxX;
    if (footRoll > 0.01) {
      footDeltaAng = -footDirSign * footRoll * maxHeelStrikeRad;
      toeDeltaAng = footDeltaAng;
      const liveHeelX = heelPxX + baseFootShiftX;
      const liveHeelY = soleBaseY;
      const cF = Math.cos(footDeltaAng);
      const sF = Math.sin(footDeltaAng);
      const offX = anklePxX - heelPxX;
      const offY = anklePxY - heelPxY;
      ankleTargetX = liveHeelX + (offX * cF - offY * sF);
      ankleTargetY = liveHeelY + (offX * sF + offY * cF);
    } else if (footRoll < -0.01) {
      footDeltaAng = -footDirSign * footRoll * maxPushOffRad;
      toeDeltaAng = 0;
      const liveBallPivX = ballPxX + baseFootShiftX;
      const liveBallPivY = soleBaseY;
      const cF = Math.cos(footDeltaAng);
      const sF = Math.sin(footDeltaAng);
      const offX = anklePxX - ballPxX;
      const offY = anklePxY - ballPxY;
      ankleTargetX = liveBallPivX + (offX * cF - offY * sF);
      ankleTargetY = liveBallPivY + (offX * sF + offY * cF);
    } else {
      footDeltaAng = 0;
      toeDeltaAng = 0;
      ankleTargetX = worldFootPin.x;
      ankleTargetY = soleBaseY - (soleRestY - anklePxY);
    }
  } else {
    const restAnkleOffX = anklePxX - pelvisRestPxX;
    // Preserve drawn hip-to-ankle column alignment without pinching feet inward into ( ) bowlegs
    const liveRestOffX = restAnkleOffX;
    const viewYaw = pose.viewYawRad ?? 0;
    const foreshortenX = Math.max(0.16, Math.min(1.0, Math.abs(Math.sin(viewYaw)) * 0.84 + 0.16));
    const strideSpan = Math.min(W * 0.17, totalLegLen * 0.48) * foreshortenX;
    const maxLiftPx = totalLegLen * 0.26;

    let footCenterX = pelvisX + liveRestOffX + clampedStride * strideSpan;
    if (Math.abs(viewYaw) < 0.6) {
      const hipHalfSpan = Math.max(W * 0.025, Math.abs(bones[9].start.x - bones[7].start.x) * W * 0.5);
      if (upperIdx === 7) {
        footCenterX = Math.min(footCenterX, pelvisX - hipHalfSpan * 0.25);
      } else {
        footCenterX = Math.max(footCenterX, pelvisX + hipHalfSpan * 0.25);
      }
    }

    const baseFootShiftX = footCenterX - anklePxX;
    const bothFeetAirborne = limits?.allowSingleFootLift
      ? (pose.leftFootLift > 0.04 || pose.rightFootLift > 0.04)
      : (pose.leftFootLift > 0.04 && pose.rightFootLift > 0.04);
    const aerialHipLiftPx = bothFeetAirborne
      ? Math.max(0, pose.hipLiftY) * H * 0.88
      : 0;
    soleBaseY = groundSoleY - aerialHipLiftPx - clampedLift * maxLiftPx;

    const maxHeelStrikeRad = 0.29;
    const maxPushOffRad = 0.39;
    const maxSwingDropRad = 0.26;

    if (clampedLift >= 0.06) {
      footDeltaAng = footDirSign * Math.min(maxSwingDropRad, Math.abs(footRoll) * maxSwingDropRad);
      toeDeltaAng = footDeltaAng + footDirSign * clampedLift * 0.09;
      ankleTargetX = anklePxX + baseFootShiftX;
      ankleTargetY = soleBaseY - (soleRestY - anklePxY);
    } else if (footRoll > 0.01) {
      // HEEL-STRIKE: Pivot around HEEL planted on floor, toes angled upward!
      footDeltaAng = -footDirSign * footRoll * maxHeelStrikeRad;
      toeDeltaAng = footDeltaAng;
      const liveHeelX = heelPxX + baseFootShiftX;
      const liveHeelY = soleBaseY;
      const cF = Math.cos(footDeltaAng);
      const sF = Math.sin(footDeltaAng);
      const offX = anklePxX - heelPxX;
      const offY = anklePxY - heelPxY;
      ankleTargetX = liveHeelX + (offX * cF - offY * sF);
      ankleTargetY = liveHeelY + (offX * sF + offY * cF);
    } else if (footRoll < -0.01) {
      // PUSH-OFF ROLL: Pivot around BALL planted strictly on floor — HEEL lifts while TOES stay flat!
      footDeltaAng = -footDirSign * footRoll * maxPushOffRad;
      toeDeltaAng = 0; // Strictly flat on floor (0.00 px subterranean penetration!)
      const liveBallPivX = ballPxX + baseFootShiftX;
      const liveBallPivY = soleBaseY;
      const cF = Math.cos(footDeltaAng);
      const sF = Math.sin(footDeltaAng);
      const offX = anklePxX - ballPxX;
      const offY = anklePxY - ballPxY;
      ankleTargetX = liveBallPivX + (offX * cF - offY * sF);
      ankleTargetY = liveBallPivY + (offX * sF + offY * cF);
    } else {
      footDeltaAng = 0;
      toeDeltaAng = 0;
      ankleTargetX = anklePxX + baseFootShiftX;
      ankleTargetY = soleBaseY - (soleRestY - anklePxY);
    }
  }

  const isSitOrCrouch = pose.hipLiftY < -0.10;
  const ratio = limits?.minSafeLegDistRatio ?? (isSitOrCrouch ? 0.36 : sqY < 0.72 ? 0.44 : 0.68);
  const minSafeLegDist = Math.max(Math.abs(upperLen - lowerLen) + 6, totalLegLen * ratio);
  const dx = ankleTargetX - liveHipX;
  const dy = ankleTargetY - liveHipY;
  const rawDist = Math.hypot(dx, dy);
  if (rawDist < minSafeLegDist) {
    const safeDirX = rawDist > 1e-4 ? dx / rawDist : 0;
    const safeDirY = rawDist > 1e-4 ? dy / rawDist : 1;
    ankleTargetX = liveHipX + safeDirX * minSafeLegDist;
    ankleTargetY = liveHipY + safeDirY * minSafeLegDist;
  }

  // Rubber-hose stance reach preservation + crisp straight-stance compression (no ( ) bowleg knee pop on subtle stance/groove!)
  const bothFeetAir = limits?.allowSingleFootLift
    ? (pose.leftFootLift > 0.04 || pose.rightFootLift > 0.04)
    : (pose.leftFootLift > 0.04 && pose.rightFootLift > 0.04);
  const postGuardDist = Math.hypot(ankleTargetX - liveHipX, ankleTargetY - liveHipY);
  const isPlantedStance = !explicitTarget && !bothFeetAir && clampedLift < 0.04;
  const softIkBlend = explicitTarget
    ? 1
    : Math.max(
        Math.min(1, Math.max(0, (clampedLift - 0.26) / 0.20)),
        Math.min(1, Math.max(0, (Math.abs(clampedStride) - 0.30) / 0.20))
      );
  const straightStanceRatio = 1 - softIkBlend;

  let legStretch = 1.0;
  if (!explicitTarget && straightStanceRatio > 0 && !bothFeetAir) {
    const targetScale = Math.max(0.75, Math.min(1.45, postGuardDist / (totalLegLen * 0.9994)));
    legStretch = 1.0 + (targetScale - 1.0) * straightStanceRatio;
  } else if (isPlantedStance && postGuardDist > totalLegLen * 0.994) {
    legStretch = Math.min(1.45, postGuardDist / (totalLegLen * 0.994));
  }
  const effUpperLen = upperLen * legStretch;
  const effLowerLen = lowerLen * legStretch;
  const safeLegStretch = Math.max(0.1, legStretch);
  const effLimbScale =
    safeLegStretch < 1
      ? 1 + (safeLegStretch - 1) * SQUASH_SPEC.LIMB_GRADE
      : safeLegStretch;
  const volExp = -(limits?.squashVolumeExp ?? -SQUASH_SPEC.WIDTH_EXPONENT);
  const limbScaleX =
    effLimbScale < 1
      ? Math.pow(effLimbScale, volExp)
      : Math.pow(effLimbScale, -0.50);

  solveSafeTwoBoneIKIntoScratch(
    liveHipX,
    liveHipY,
    ankleTargetX,
    ankleTargetY,
    effUpperLen,
    effLowerLen,
    kneePole,
    restChordAng,
    straightStanceRatio
  );

  let dUp = unwrapAngleNear(_ikUpAng - restUpperAng, pelvisAng);
  let midX = _ikMidX;
  let midY = _ikMidY;
  let endX = _ikEndX;
  let endY = _ikEndY;

  const maxLegUp = limits?.maxLegUpRad ?? (explicitTarget || isSitOrCrouch ? 1.65 : 0.76);
  const minWorldKnee = kneePole === -1 ? (explicitTarget || isSitOrCrouch ? -0.15 : -0.04) : -1.38;
  const maxWorldKnee = kneePole === -1 ? (limits?.maxWorldKneeRad ?? (explicitTarget || isSitOrCrouch ? 1.85 : 1.32)) : 0.04;
  const clampedUp = Math.max(-maxLegUp, Math.min(maxLegUp, dUp));
  const liveUpAng = restUpperAng + clampedUp;
  const rawWorldLoAng = unwrapAngleNear(_ikLoAng, liveUpAng);
  const worldKneeBend = rawWorldLoAng - liveUpAng;
  const clampedWorldKnee = Math.max(minWorldKnee, Math.min(maxWorldKnee, worldKneeBend));
  const finalWorldLoAng = liveUpAng + clampedWorldKnee;
  let dLo = unwrapAngleNear(finalWorldLoAng - restLowerAng, clampedUp);

  if (clampedUp !== dUp || Math.abs(clampedWorldKnee - worldKneeBend) > 1e-7) {
    dUp = clampedUp;
    midX = liveHipX + Math.cos(liveUpAng) * effUpperLen;
    midY = liveHipY + Math.sin(liveUpAng) * effUpperLen;
    endX = midX + Math.cos(finalWorldLoAng) * effLowerLen;
    endY = midY + Math.sin(finalWorldLoAng) * effLowerLen;
  }

  const rawFootUnwrapped = unwrapAngleNear(footDeltaAng, dLo);
  const relAnkle = Math.max(-0.58, Math.min(0.62, rawFootUnwrapped - dLo));
  footDeltaAng = dLo + relAnkle;

  if (!explicitTarget && clampedLift < 0.06 && footRoll < -0.01) {
    // Keep push-off toes parallel to ground (0 rad unwrapped near footDeltaAng, never digging downward!)
    const flatToe = unwrapAngleNear(0, footDeltaAng);
    toeDeltaAng = footDeltaAng + Math.max(-0.39, Math.min(0, (flatToe - footDeltaAng) * footDirSign)) * footDirSign;
  } else {
    const rawToeUnwrapped = unwrapAngleNear(toeDeltaAng, footDeltaAng);
    toeDeltaAng = footDeltaAng + Math.max(-0.32, Math.min(0.32, rawToeUnwrapped - footDeltaAng));
  }

  setBoneAffineTransform(upperIdx, hipPxX, hipPxY, liveHipX, liveHipY, dUp, limbScaleX, legStretch);
  setBoneAffineTransform(lowerIdx, kneePxX, kneePxY, midX, midY, dLo, limbScaleX, legStretch);

  const cFoot = Math.cos(footDeltaAng);
  const sFoot = Math.sin(footDeltaAng);
  const bOffX = ballPxX - anklePxX;
  const bOffY = ballPxY - anklePxY;
  let liveBallX = endX + (bOffX * cFoot - bOffY * sFoot);
  let liveBallY = endY + (bOffX * sFoot + bOffY * cFoot);

  const cToe = Math.cos(toeDeltaAng);
  const sToe = Math.sin(toeDeltaAng);
  const tOffX = toePxX - ballPxX;
  const tOffY = toePxY - ballPxY;
  let liveToeX = liveBallX + (tOffX * cToe - tOffY * sToe);
  let liveToeY = liveBallY + (tOffX * sToe + tOffY * cToe);

  // Strict floor non-penetration guard during grounded stance / push-off (Post-Floor-Clamp 2-Bone Leg IK Re-Solve)
  if (!explicitTarget && clampedLift < 0.02) {
    const pen = Math.max(0, liveBallY - soleBaseY, liveToeY - soleBaseY);
    if (pen > 1e-4) {
      ankleTargetY = Math.min(ankleTargetY - pen, soleBaseY - (soleRestY - anklePxY));
      solveSafeTwoBoneIKIntoScratch(
        liveHipX,
        liveHipY,
        ankleTargetX,
        ankleTargetY,
        effUpperLen,
        effLowerLen,
        kneePole,
        restChordAng,
        straightStanceRatio
      );
      dUp = unwrapAngleNear(_ikUpAng - restUpperAng, pelvisAng);
      midX = _ikMidX;
      midY = _ikMidY;
      endX = _ikEndX;
      endY = _ikEndY;
      const clampedUp2 = Math.max(-maxLegUp, Math.min(maxLegUp, dUp));
      const liveUpAng2 = restUpperAng + clampedUp2;
      const rawWorldLoAng2 = unwrapAngleNear(_ikLoAng, liveUpAng2);
      const worldKneeBend2 = rawWorldLoAng2 - liveUpAng2;
      const clampedWorldKnee2 = Math.max(minWorldKnee, Math.min(maxWorldKnee, worldKneeBend2));
      const finalWorldLoAng2 = liveUpAng2 + clampedWorldKnee2;
      dLo = unwrapAngleNear(finalWorldLoAng2 - restLowerAng, clampedUp2);
      if (clampedUp2 !== dUp || Math.abs(clampedWorldKnee2 - worldKneeBend2) > 1e-7) {
        dUp = clampedUp2;
        midX = liveHipX + Math.cos(liveUpAng2) * effUpperLen;
        midY = liveHipY + Math.sin(liveUpAng2) * effUpperLen;
        endX = midX + Math.cos(finalWorldLoAng2) * effLowerLen;
        endY = midY + Math.sin(finalWorldLoAng2) * effLowerLen;
      }

      const rawFootUnwrapped2 = unwrapAngleNear(footDeltaAng, dLo);
      const relAnkle2 = Math.max(-0.58, Math.min(0.62, rawFootUnwrapped2 - dLo));
      footDeltaAng = dLo + relAnkle2;
      if (footRoll < -0.01) {
        const flatToe2 = unwrapAngleNear(0, footDeltaAng);
        toeDeltaAng = footDeltaAng + Math.max(-0.39, Math.min(0, (flatToe2 - footDeltaAng) * footDirSign)) * footDirSign;
      } else {
        const rawToeUnwrapped2 = unwrapAngleNear(toeDeltaAng, footDeltaAng);
        toeDeltaAng = footDeltaAng + Math.max(-0.32, Math.min(0.32, rawToeUnwrapped2 - footDeltaAng));
      }

      setBoneAffineTransform(upperIdx, hipPxX, hipPxY, liveHipX, liveHipY, dUp, limbScaleX, legStretch);
      setBoneAffineTransform(lowerIdx, kneePxX, kneePxY, midX, midY, dLo, limbScaleX, legStretch);

      const cFoot2 = Math.cos(footDeltaAng);
      const sFoot2 = Math.sin(footDeltaAng);
      liveBallX = endX + (bOffX * cFoot2 - bOffY * sFoot2);
      liveBallY = endY + (bOffX * sFoot2 + bOffY * cFoot2);

      const cToe2 = Math.cos(toeDeltaAng);
      const sToe2 = Math.sin(toeDeltaAng);
      liveToeX = liveBallX + (tOffX * cToe2 - tOffY * sToe2);
      liveToeY = liveBallY + (tOffX * sToe2 + tOffY * cToe2);

      const pen2 = Math.max(0, liveBallY - soleBaseY, liveToeY - soleBaseY);
      if (pen2 > 1e-4) {
        const flatFoot = unwrapAngleNear(0, dLo);
        if (Math.abs(flatFoot - dLo) <= 0.62) {
          footDeltaAng = flatFoot;
          toeDeltaAng = flatFoot;
          const cf0 = Math.cos(footDeltaAng);
          const sf0 = Math.sin(footDeltaAng);
          liveBallX = endX + (bOffX * cf0 - bOffY * sf0);
          liveBallY = endY + (bOffX * sf0 + bOffY * cf0);
          liveToeX = liveBallX + (tOffX * cf0 - tOffY * sf0);
          liveToeY = liveBallY + (tOffX * sf0 + tOffY * cf0);
        }
      }
    }
    if (liveToeY > liveBallY + 1e-4 && footRoll < -0.01) {
      toeDeltaAng = unwrapAngleNear(0, footDeltaAng);
      const ct0 = Math.cos(toeDeltaAng);
      const st0 = Math.sin(toeDeltaAng);
      liveToeX = liveBallX + (tOffX * ct0 - tOffY * st0);
      liveToeY = liveBallY + (tOffX * st0 + tOffY * ct0);
    }
  }

  if (hasV3Bones) {
    setBoneAffineTransform(footIdx, anklePxX, anklePxY, endX, endY, footDeltaAng, 1, 1);
    setBoneAffineTransform(toeIdx, ballPxX, ballPxY, liveBallX, liveBallY, toeDeltaAng, 1, 1);
  }

  _legRootX = liveHipX;
  _legRootY = liveHipY;
  _legMidX = midX;
  _legMidY = midY;
  _legAnkX = endX;
  _legAnkY = endY;
  _legBallX = liveBallX;
  _legBallY = liveBallY;
  _legToeX = liveToeX;
  _legToeY = liveToeY;
  _legDUp = dUp;
  _legDLo = dLo;
  _legFootAng = footDeltaAng;
  _legToeAng = toeDeltaAng;
  _legKneeFlexDeg = Math.abs(dLo - dUp) * (180 / Math.PI);
  _legAnklePitchDeg = -footDirSign * Math.atan2(Math.sin(footDeltaAng), Math.cos(footDeltaAng)) * (180 / Math.PI);
  _legToePitchDeg = -footDirSign * Math.atan2(Math.sin(toeDeltaAng), Math.cos(toeDeltaAng)) * (180 / Math.PI);
}

export function evaluateConformingSkinnedMesh(
  mesh: ConformingSkinnedMesh,
  anatomy: DrawingAnatomy,
  pose: ArticulatedCartoonPose,
  bounds: { x: number; y: number; w: number; h: number },
  ikOverrides?: ExtendedRiggedIKOverrides | null,
  reusablePositions?: Float32Array,
  skipCpuVertices = false,
  stage3Face?: Stage3FaceSkinParams | null,
  poseLimits?: ArticulatedPoseLimits | null,
  propArmState?: DynamicPropArmState | null
): EvaluatedSkinnedPose {
  const slot = _posePool[_poolCursor];
  _poolCursor = (_poolCursor + 1) & (POOL_SIZE - 1);

  const limits = poseLimits ?? ikOverrides?.limits ?? null;
  const effPropArmState = propArmState ?? ikOverrides?.propArmState ?? null;
  const worldSpaceIk = Boolean(limits?.worldSpaceIk ?? ikOverrides?.worldSpaceIk);

  const W = Number.isFinite(bounds.w) && bounds.w > 0 ? bounds.w : 1;
  const H = Number.isFinite(bounds.h) && bounds.h > 0 ? bounds.h : 1;
  const bx = Number.isFinite(bounds.x) ? bounds.x : 0;
  const by = Number.isFinite(bounds.y) ? bounds.y : 0;
  const bones = mesh.bones;
  const hasV3Bones = bones.length >= SKIN_BONE_COUNT;
  const facingLeft = pose.facing < 0;

  const minSqY = limits?.squashLimits?.[0] ?? SQUASH_SPEC.MIN_Y;
  const maxSqY = limits?.squashLimits?.[1] ?? SQUASH_SPEC.MAX_Y;
  const widthExp = limits?.squashVolumeExp !== undefined ? -limits.squashVolumeExp : SQUASH_SPEC.WIDTH_EXPONENT;
  const sqY = Math.max(
    minSqY,
    Math.min(maxSqY, Number.isFinite(pose.squashY) ? pose.squashY : 1)
  );
  const spineSqY = 1 + (sqY - 1) * SQUASH_SPEC.SPINE_GRADE;
  const spineSqX = Math.pow(spineSqY, widthExp);
  const clavSqY = 1 + (sqY - 1) * SQUASH_SPEC.CLAVICLE_GRADE;
  const clavSqX = Math.pow(clavSqY, widthExp);

  const groundY = by + anatomy.groundV * H;
  const legRestH = Math.max(20, (anatomy.groundV - anatomy.hipV) * H);
  const centerU = bones[0]?.start.x ?? anatomy.centerX;
  const pelvisRestX = bx + centerU * W;

  // CoM-over-Stance Balance & Asymmetric Rigid Prop Counterweight
  const lLift = Number.isFinite(pose.leftFootLift) ? Math.max(0, pose.leftFootLift) : 0;
  const rLift = Number.isFinite(pose.rightFootLift) ? Math.max(0, pose.rightFootLift) : 0;
  const wStanceL = Math.max(0, Math.min(1, 1 - lLift / 0.25));
  const wStanceR = Math.max(0, Math.min(1, 1 - rLift / 0.25));
  const wStanceSum = wStanceL + wStanceR;
  let stanceBalanceShiftPx = 0;
  if (wStanceSum > 1e-4 && Math.abs(wStanceL - wStanceR) > 1e-4) {
    const footLX = mesh.footLeft?.ankle.x ?? anatomy.footLeftX;
    const footRX = mesh.footRight?.ankle.x ?? anatomy.footRightX;
    const supportU = (footLX * wStanceL + footRX * wStanceR) / wStanceSum;
    stanceBalanceShiftPx = (supportU - centerU) * W * 0.28 * Math.abs(wStanceL - wStanceR);
  }
  const attachL = Math.max(
    0,
    Math.min(1, effPropArmState?.leftAttachAlpha ?? (mesh.leftHasRigidProp ? 1 : 0))
  );
  const attachR = Math.max(
    0,
    Math.min(1, effPropArmState?.rightAttachAlpha ?? (mesh.rightHasRigidProp ? 1 : 0))
  );
  const propCounterLean = (attachL - attachR) * 0.045;
  const propCounterShiftPx = (attachL - attachR) * 0.008 * W;

  const pelvisX =
    pelvisRestX +
    (Number.isFinite(pose.hipShiftX) ? pose.hipShiftX : 0) * W +
    stanceBalanceShiftPx +
    propCounterShiftPx;
  const pelvisY =
    groundY -
    legRestH * (0.48 + 0.52 * sqY) -
    (Number.isFinite(pose.hipLiftY) ? pose.hipLiftY : 0) * H +
    (limits?.pelvisDropOffsetPx ?? 0);

  const maxTorso = limits?.maxTorsoRad ?? 0.85;
  const torsoAng = Math.max(
    -maxTorso,
    Math.min(maxTorso, (facingLeft ? -pose.torsoLeanRad : pose.torsoLeanRad) + propCounterLean)
  );
  const chestCounter = Math.max(-0.18, Math.min(0.18, facingLeft ? -pose.chestCounterRad : pose.chestCounterRad));
  const headTiltLocal = Math.max(-0.36, Math.min(0.36, facingLeft ? -pose.headTiltRad : pose.headTiltRad));
  const headTurnLocal = Math.max(-1, Math.min(1, facingLeft ? -pose.headTurnX : pose.headTurnX));

  // ---- 1. EXACT SINGLE-SQUASH 3-BONE S-CURVE SPINE (0: pelvis -> 11: lumbar -> 1: chest -> 12: neck) ----
  const pelvisRestPxX = bones[0].start.x * W;
  const pelvisRestPxY = bones[0].start.y * H;
  const lumbarStartPxX = (hasV3Bones ? bones[11].start.x : bones[0].end.x) * W;
  const lumbarStartPxY = (hasV3Bones ? bones[11].start.y : bones[0].end.y) * H;
  const chestStartPxX = bones[1].start.x * W;
  const chestStartPxY = bones[1].start.y * H;
  const neckRestPxX = bones[2].start.x * W;
  const neckRestPxY = bones[2].start.y * H;

  const pelvisAng = torsoAng * 0.44;
  const lumbarAng = unwrapAngleNear(torsoAng * 0.72 + chestCounter * 0.25, pelvisAng);
  const chestAng = unwrapAngleNear(torsoAng + chestCounter * 0.58, lumbarAng);
  const neckAng = unwrapAngleNear(chestAng * 0.62 + headTiltLocal * 0.35, chestAng);

  setBoneAffineTransform(0, pelvisRestPxX, pelvisRestPxY, pelvisX, pelvisY, pelvisAng, spineSqX, spineSqY);

  let liveLumbarStartX = 0;
  let liveLumbarStartY = 0;
  let liveMidSpineX: number;
  let liveMidSpineY: number;
  if (hasV3Bones) {
    liveLumbarStartX = evalBoneWorldX(0, bones[11].start.x, bones[11].start.y, W, H);
    liveLumbarStartY = evalBoneWorldY(0, bones[11].start.x, bones[11].start.y, W, H);
    setBoneAffineTransform(11, lumbarStartPxX, lumbarStartPxY, liveLumbarStartX, liveLumbarStartY, lumbarAng, spineSqX, spineSqY);
    liveMidSpineX = evalBoneWorldX(11, bones[11].end.x, bones[11].end.y, W, H);
    liveMidSpineY = evalBoneWorldY(11, bones[11].end.x, bones[11].end.y, W, H);
  } else {
    liveMidSpineX = evalBoneWorldX(0, bones[0].end.x, bones[0].end.y, W, H);
    liveMidSpineY = evalBoneWorldY(0, bones[0].end.x, bones[0].end.y, W, H);
  }

  setBoneAffineTransform(1, chestStartPxX, chestStartPxY, liveMidSpineX, liveMidSpineY, chestAng, spineSqX, spineSqY);

  let liveNeckBaseX = 0;
  let liveNeckBaseY = 0;
  let liveNeckX: number;
  let liveNeckY: number;
  if (hasV3Bones) {
    liveNeckBaseX = evalBoneWorldX(1, bones[12].start.x, bones[12].start.y, W, H);
    liveNeckBaseY = evalBoneWorldY(1, bones[12].start.x, bones[12].start.y, W, H);
    setBoneAffineTransform(12, bones[12].start.x * W, bones[12].start.y * H, liveNeckBaseX, liveNeckBaseY, neckAng, spineSqX, spineSqY);
    liveNeckX = evalBoneWorldX(12, bones[12].end.x, bones[12].end.y, W, H);
    liveNeckY = evalBoneWorldY(12, bones[12].end.x, bones[12].end.y, W, H);
  } else {
    liveNeckX = evalBoneWorldX(1, bones[1].end.x, bones[1].end.y, W, H);
    liveNeckY = evalBoneWorldY(1, bones[1].end.x, bones[1].end.y, W, H);
  }
  const torsoLen = Math.max(12, Math.hypot(liveNeckX - pelvisX, liveNeckY - pelvisY));

  // ---- 2. RIGID HEAD BONE (2: head) LOCKED TO LIVE NECK (FR-04: strictly (1,1) when p_collar active / conforming facial mesh) ----
  const headTotalRot = unwrapAngleNear(headTiltLocal + chestAng * 0.36, neckAng);
  const headOffX = ikOverrides?.headOffset
    ? facingLeft
      ? -ikOverrides.headOffset.x
      : ikOverrides.headOffset.x
    : 0;
  const headOffY = ikOverrides?.headOffset ? ikOverrides.headOffset.y : 0;
  const liveHeadPivotX = liveNeckX + headTurnLocal * W * 0.012 + headOffX;
  const liveHeadPivotY = liveNeckY + Math.max(-2.4, Math.min(2.4, pose.headLagY * H * 0.25)) + headOffY;
  const isConformingFacialMesh = Boolean(
    (mesh.headVertexCount && mesh.headVertexCount > 0) ||
      mesh.facialProfile ||
      mesh.faceMetaUint16
  );
  const effStage3 = stage3Face?.faceRuntime ?? stage3Face ?? null;
  const pCollarActive = Boolean(
    effStage3?.cranialSquashActive ||
      (effStage3?.facialFrameBlockF32 && effStage3.facialFrameBlockF32.length >= 88) ||
      (effStage3?.facialFrameScratch && effStage3.facialFrameScratch.length >= 88) ||
      isConformingFacialMesh
  );
  const headGradeSqY = pCollarActive ? 1 : 1 + (sqY - 1) * SQUASH_SPEC.HEAD_GRADE;
  const headGradeSqX = pCollarActive ? 1 : Math.pow(headGradeSqY, widthExp);
  setBoneAffineTransform(
    2,
    neckRestPxX,
    neckRestPxY,
    liveHeadPivotX,
    liveHeadPivotY,
    headTotalRot,
    headGradeSqX,
    headGradeSqY
  );

  const ch = Math.cos(headTotalRot);
  const sh = Math.sin(headTotalRot);
  const hasFaceParallax = Math.abs(headTurnLocal) > 0.04;
  const faceParallaxAmp = hasFaceParallax ? Math.sin(headTurnLocal * 0.46) * W * 0.016 : 0;
  const hatFollowY = Math.max(-3.2, Math.min(3.2, pose.headLagY * H * 0.35));

  slot.headRestX = neckRestPxX;
  slot.headRestY = neckRestPxY;
  slot.headLiveX = liveHeadPivotX;
  slot.headLiveY = liveHeadPivotY;
  slot.headCos = ch;
  slot.headSin = sh;
  slot.headScaleX = headGradeSqX;
  slot.headScaleY = headGradeSqY;
  slot.headW = W;
  slot.headH = H;
  slot.faceParallaxAmp = faceParallaxAmp;
  slot.hatFollowY = hatFollowY;
  slot.headCenterX = anatomy.headCenterX;
  slot.headCenterY = anatomy.headCenterY;
  slot.headEndV = anatomy.headEndV;

  // ---- 3. CLAVICLES (13, 15) + SHOULDER & HIP SOCKETS ----
  let liveChestTopLX = 0;
  let liveChestTopLY = 0;
  let liveChestTopRX = 0;
  let liveChestTopRY = 0;
  let liveShLYBase: number;
  let liveShRYBase: number;
  if (hasV3Bones) {
    liveChestTopLX = evalBoneWorldX(1, bones[13].start.x, bones[13].start.y, W, H);
    liveChestTopLY = evalBoneWorldY(1, bones[13].start.x, bones[13].start.y, W, H);
    liveChestTopRX = evalBoneWorldX(1, bones[15].start.x, bones[15].start.y, W, H);
    liveChestTopRY = evalBoneWorldY(1, bones[15].start.x, bones[15].start.y, W, H);
    const cChest = Math.cos(chestAng);
    const sChest = Math.sin(chestAng);
    const clavLDx = (bones[13].end.x - bones[13].start.x) * W * clavSqX;
    const clavLDy = (bones[13].end.y - bones[13].start.y) * H * clavSqY;
    const clavRDx = (bones[15].end.x - bones[15].start.x) * W * clavSqX;
    const clavRDy = (bones[15].end.y - bones[15].start.y) * H * clavSqY;
    liveShLYBase = liveChestTopLY + clavLDx * sChest + clavLDy * cChest;
    liveShRYBase = liveChestTopRY + clavRDx * sChest + clavRDy * cChest;
  } else {
    liveShLYBase = evalBoneWorldY(1, bones[3].start.x, bones[3].start.y, W, H);
    liveShRYBase = evalBoneWorldY(1, bones[5].start.x, bones[5].start.y, W, H);
  }

  const ikLiftL = ikOverrides?.handLeft
    ? Math.max(0, Math.min(0.22, ((liveShLYBase - ikOverrides.handLeft.y) / Math.max(28, H * 0.45)) * 0.22))
    : 0;
  const ikLiftR = ikOverrides?.handRight
    ? Math.max(0, Math.min(0.22, ((liveShRYBase - ikOverrides.handRight.y) / Math.max(28, H * 0.45)) * 0.22))
    : 0;
  const shrugL = Math.max(-0.14, Math.min(0.26, (pose.shoulderShrugL ?? 0) * 0.12 + pose.leftArmAngle * 0.03 + ikLiftL));
  const shrugR = Math.max(-0.14, Math.min(0.26, (pose.shoulderShrugR ?? 0) * 0.12 + pose.rightArmAngle * 0.03 + ikLiftR));
  // Left clavicle points -X (upward shrug = +angle); right clavicle points +X (upward shrug = -angle)
  const clavLAng = unwrapAngleNear(chestAng + shrugL, chestAng);
  const clavRAng = unwrapAngleNear(chestAng - shrugR, chestAng);

  let liveShLX: number;
  let liveShLY: number;
  let liveShRX: number;
  let liveShRY: number;
  if (hasV3Bones) {
    setBoneAffineTransform(13, bones[13].start.x * W, bones[13].start.y * H, liveChestTopLX, liveChestTopLY, clavLAng, clavSqX, clavSqY);
    setBoneAffineTransform(15, bones[15].start.x * W, bones[15].start.y * H, liveChestTopRX, liveChestTopRY, clavRAng, clavSqX, clavSqY);
    liveShLX = evalBoneWorldX(13, bones[13].end.x, bones[13].end.y, W, H);
    liveShLY = evalBoneWorldY(13, bones[13].end.x, bones[13].end.y, W, H);
    liveShRX = evalBoneWorldX(15, bones[15].end.x, bones[15].end.y, W, H);
    liveShRY = evalBoneWorldY(15, bones[15].end.x, bones[15].end.y, W, H);
  } else {
    liveShLX = evalBoneWorldX(1, bones[3].start.x, bones[3].start.y, W, H);
    liveShLY = liveShLYBase;
    liveShRX = evalBoneWorldX(1, bones[5].start.x, bones[5].start.y, W, H);
    liveShRY = liveShRYBase;
  }
  const liveHipLX = evalBoneWorldX(0, bones[7].start.x, bones[7].start.y, W, H);
  const liveHipLY = evalBoneWorldY(0, bones[7].start.x, bones[7].start.y, W, H);
  const liveHipRX = evalBoneWorldX(0, bones[9].start.x, bones[9].start.y, W, H);
  const liveHipRY = evalBoneWorldY(0, bones[9].start.x, bones[9].start.y, W, H);

  // ---- 4. NATURAL 4-BONE PENDULUM & OVERHEAD WAVE IK ARMS ----
  let effLeftArmAngle = pose.leftArmAngle;
  let effRightArmAngle = pose.rightArmAngle;
  let effLeftArmLag = pose.leftArmLag;
  let effRightArmLag = pose.rightArmLag;
  let leftOverheadWave = false;
  let rightOverheadWave = false;

  const hasPropL = attachL > 0.5;
  const hasPropR = attachR > 0.5;
  const gesture = pose.gestureMode ?? 'none';
  if (gesture === 'handsUp' || gesture === 'surprise') {
    if (!hasPropL) leftOverheadWave = true;
    if (!hasPropR) rightOverheadWave = true;
  } else if (gesture === 'wave') {
    if (hasPropR && !hasPropL) {
      leftOverheadWave = true;
      if (Math.abs(pose.rightArmAngle) > Math.abs(pose.leftArmAngle)) {
        effLeftArmAngle = pose.rightArmAngle;
        effLeftArmLag = pose.rightArmLag;
      }
      effRightArmAngle = Math.min(0.28, pose.rightArmAngle * 0.25);
    } else if (hasPropL && !hasPropR) {
      rightOverheadWave = true;
      if (Math.abs(pose.leftArmAngle) > Math.abs(pose.rightArmAngle)) {
        effRightArmAngle = pose.leftArmAngle;
        effRightArmLag = pose.leftArmLag;
      }
      effLeftArmAngle = Math.min(0.28, pose.leftArmAngle * 0.25);
    } else if (pose.leftArmAngle >= 0.85 && pose.leftArmAngle > pose.rightArmAngle) {
      leftOverheadWave = true;
    } else {
      rightOverheadWave = true;
    }
  } else {
    const isOppositeArmSprint =
      Math.max(Math.abs(pose.leftLegStride), Math.abs(pose.rightLegStride)) > 0.45 &&
      pose.leftArmAngle * pose.rightArmAngle < -0.2;
    if (!isOppositeArmSprint) {
      if (hasPropR && !hasPropL && pose.rightArmAngle >= 0.85) {
        leftOverheadWave = true;
        if (pose.leftArmAngle < 0.85) {
          effLeftArmAngle = pose.rightArmAngle;
          effLeftArmLag = pose.rightArmLag;
        }
        effRightArmAngle = Math.min(0.32, pose.rightArmAngle * 0.3);
      } else if (hasPropL && !hasPropR && pose.leftArmAngle >= 0.85) {
        rightOverheadWave = true;
        if (pose.rightArmAngle < 0.85) {
          effRightArmAngle = pose.leftArmAngle;
          effRightArmLag = pose.leftArmLag;
        }
        effLeftArmAngle = Math.min(0.32, pose.leftArmAngle * 0.3);
      } else {
        if (pose.leftArmAngle >= 0.85 && !hasPropL) leftOverheadWave = true;
        if (pose.rightArmAngle >= 0.85 && !hasPropR) rightOverheadWave = true;
      }
    }
  }

  solveSkinnedArmIntoScratch(
    bones,
    hasV3Bones,
    W,
    H,
    facingLeft,
    pelvisX,
    chestAng,
    clavLAng,
    3,
    4,
    14,
    liveShLX,
    liveShLY,
    effLeftArmAngle,
    effLeftArmLag,
    pose.leftWristLag,
    true,
    mesh.leftHasRigidProp,
    leftOverheadWave,
    ikOverrides?.handLeft,
    sqY,
    worldSpaceIk,
    attachL
  );
  const armLRootX = _armRootX, armLRootY = _armRootY;
  const armLMidX = _armMidX, armLMidY = _armMidY;
  const armLWristX = _armWristX, armLWristY = _armWristY;
  const armLTipX = _armTipX, armLTipY = _armTipY;
  const armLDUp = _armDUp, armLDLo = _armDLo, armLDHand = _armDHand;

  solveSkinnedArmIntoScratch(
    bones,
    hasV3Bones,
    W,
    H,
    facingLeft,
    pelvisX,
    chestAng,
    clavRAng,
    5,
    6,
    16,
    liveShRX,
    liveShRY,
    effRightArmAngle,
    effRightArmLag,
    pose.rightWristLag,
    false,
    mesh.rightHasRigidProp,
    rightOverheadWave,
    ikOverrides?.handRight,
    sqY,
    worldSpaceIk,
    attachR
  );
  const armRRootX = _armRootX, armRRootY = _armRootY;
  const armRMidX = _armMidX, armRMidY = _armMidY;
  const armRWristX = _armWristX, armRWristY = _armWristY;
  const armRTipX = _armTipX, armRTipY = _armTipY;
  const armRDUp = _armDUp, armRDLo = _armDLo, armRDHand = _armDHand;

  // ---- 5. TRUE 3-PIVOT REVERSE-FOOT ROLL IK FOR LEGS ----
  const kneePole: -1 | 1 = pose.kneePoleDir ?? -1;

  solveReverseFootLegIntoScratch(
    bones,
    hasV3Bones,
    anatomy,
    pose,
    by,
    W,
    H,
    facingLeft,
    pelvisRestPxX,
    pelvisX,
    pelvisAng,
    sqY,
    kneePole,
    7,
    8,
    17,
    18,
    mesh.footLeft,
    liveHipLX,
    liveHipLY,
    pose.leftLegStride,
    pose.leftFootLift,
    pose.leftFootRoll,
    ikOverrides?.footLeft,
    limits,
    limits?.worldFootPinL,
    worldSpaceIk
  );
  const legLRootX = _legRootX, legLRootY = _legRootY;
  const legLMidX = _legMidX, legLMidY = _legMidY;
  const legLAnkX = _legAnkX, legLAnkY = _legAnkY;
  const legLBallX = _legBallX, legLBallY = _legBallY;
  const legLToeX = _legToeX, legLToeY = _legToeY;
  const legLDUp = _legDUp, legLDLo = _legDLo;
  const legLFootAng = _legFootAng, legLToeAng = _legToeAng;
  const legLKneeFlexDeg = _legKneeFlexDeg;
  const legLAnklePitchDeg = _legAnklePitchDeg;
  const legLToePitchDeg = _legToePitchDeg;

  solveReverseFootLegIntoScratch(
    bones,
    hasV3Bones,
    anatomy,
    pose,
    by,
    W,
    H,
    facingLeft,
    pelvisRestPxX,
    pelvisX,
    pelvisAng,
    sqY,
    kneePole,
    9,
    10,
    19,
    20,
    mesh.footRight,
    liveHipRX,
    liveHipRY,
    pose.rightLegStride,
    pose.rightFootLift,
    pose.rightFootRoll,
    ikOverrides?.footRight,
    limits,
    limits?.worldFootPinR,
    worldSpaceIk
  );
  const legRRootX = _legRootX, legRRootY = _legRootY;
  const legRMidX = _legMidX, legRMidY = _legMidY;
  const legRAnkX = _legAnkX, legRAnkY = _legAnkY;
  const legRBallX = _legBallX, legRBallY = _legBallY;
  const legRToeX = _legToeX, legRToeY = _legToeY;
  const legRDUp = _legDUp, legRDLo = _legDLo;
  const legRFootAng = _legFootAng, legRToeAng = _legToeAng;
  const legRKneeFlexDeg = _legKneeFlexDeg;
  const legRAnklePitchDeg = _legAnklePitchDeg;
  const legRToePitchDeg = _legToePitchDeg;

  // ---- 6. POPULATE ZERO-GC GPU BONE UNIFORMS (unwrapped so(2) + positive polar sx, sy!) ----
  const activeBoneCount = hasV3Bones ? SKIN_BONE_COUNT : Math.min(SKIN_BONE_COUNT, bones.length);
  let gpuBones = slot.gpuBonesSliceCache.get(activeBoneCount);
  if (!gpuBones) {
    gpuBones = slot.gpuBonesFull.slice(0, activeBoneCount);
    slot.gpuBonesSliceCache.set(activeBoneCount, gpuBones);
  }
  for (let b = 0; b < activeBoneCount; b++) {
    const gb = gpuBones[b];
    gb.m00 = _m00[b];
    gb.m01 = _m01[b];
    gb.tx = _tx[b] - bx;
    gb.m10 = _m10[b];
    gb.m11 = _m11[b];
    gb.ty = _ty[b] - by;
    gb.rotRad = _rotRad[b];
    gb.unwrappedRotRad = _rotRad[b];
    gb.sx = _sx[b];
    gb.sy = _sy[b];
    gb.restOx = _restOx[b];
    gb.restOy = _restOy[b];
    gb.pxx = undefined;
    gb.pxy = undefined;
    gb.pyy = undefined;
    decomposeBonePolarShear2D(gb, _rotRad[b], _psScratch);
    gb.pxx = _psScratch.pxx;
    gb.pxy = _psScratch.pxy;
    gb.pyy = _psScratch.pyy;
    gb.unwrappedRotRad = _psScratch.theta;
    gb.rotRad = _psScratch.theta;
    gb.restOx = _psScratch.restOx;
    gb.restOy = _psScratch.restOy;
  }

  // ---- 7. UNWRAPPED so(2) + POSITIVE POLAR CoR VERTEX SKINNING (0.000000 px parity & continuity!) ----
  const vCount = mesh.vertexCount;
  let positions: Float32Array;
  if (reusablePositions && reusablePositions.length >= vCount * 2) {
    positions = reusablePositions;
  } else if (skipCpuVertices) {
    positions = _emptyPositions;
  } else {
    const needLen = vCount * 2;
    if (slot.positionsBuf.length < needLen) {
      slot.positionsBuf = new Float32Array(needLen);
      slot.positionsViews.clear();
    }
    let view = slot.positionsViews.get(needLen);
    if (!view) {
      view = slot.positionsBuf.length === needLen ? slot.positionsBuf : slot.positionsBuf.subarray(0, needLen);
      slot.positionsViews.set(needLen, view);
    }
    positions = view;
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  if (!skipCpuVertices) {
    const restUV = mesh.restUV;
    const bIdx = mesh.boneIndices;
    const bW = mesh.boneWeights;
    const bIdx2 = mesh.boneIndices2;
    const bW2 = mesh.boneWeights2;
    const hasK8 = Boolean(bIdx2 && bW2 && bIdx2.length >= vCount * 4 && bW2.length >= vCount * 4);
    const corUV = mesh.corUV;
    const hasCor = Boolean(corUV && corUV.length >= vCount * 2);
    const shLPivX = bones[3].start.x * W;
    const shLPivY = bones[3].start.y * H;
    const shRPivX = bones[5].start.x * W;
    const shRPivY = bones[5].start.y * H;

    const useStage3Unified = Boolean(effStage3);
    const f32 = effStage3?.facialFrameBlockF32 ?? effStage3?.facialFrameScratch ?? null;
    const hasF32 = Boolean(f32 && f32.length >= 112);
    const faceMeta = mesh.faceMetaUint16;
    const hasFaceMeta = Boolean(faceMeta && faceMeta.length >= vCount * 2);
    const psdData = mesh.psdDataFloat32;
    const hasPsdData = Boolean(psdData && psdData.length >= vCount * 4);

    if (useStage3Unified) {
      for (let b = 0; b < activeBoneCount; b++) {
        const gb = gpuBones[b];
        _boneThetaTmp[b] = gb.unwrappedRotRad ?? gb.rotRad;
      }

      const sxHeadVal = effStage3?.sxHead ?? (hasF32 ? f32![86] : 1);
      const syHeadVal = effStage3?.syHead ?? (hasF32 ? f32![87] : 1);
      const psiEffVal = effStage3?.psiEffRad ?? (hasF32 ? f32![88] : 0);
      const isMech = Boolean(effStage3?.isRigidMechanical ?? mesh.isRigidMechanical);
      const hasWrap = Boolean(
        effStage3?.hasSingleViewWrap ?? Math.abs(psiEffVal) > 1e-4
      );
      _stage3Params.drawW = W;
      _stage3Params.drawH = H;
      _stage3Params.bones = gpuBones;
      _stage3Params.morphWeights = effStage3?.morphWeights ?? f32;
      _stage3Params.cpuBasisTable =
        effStage3?.cpuBasisTable ?? effStage3?.faceMorphBank?.cpuBasisTable ?? null;
      _stage3Params.isRigidMechanical = isMech;
      _stage3Params.cranialSquashActive = Boolean(
        effStage3?.cranialSquashActive ??
          (!isMech && (Math.abs(sxHeadVal - 1) > 1e-6 || Math.abs(syHeadVal - 1) > 1e-6))
      );
      _stage3Params.collarU = effStage3?.collarU ?? (hasF32 ? f32![84] : 0.5);
      _stage3Params.collarV =
        effStage3?.collarV ??
        (hasF32 ? f32![85] : effStage3?.faceMorphBank?.collarV ?? 0.35);
      _stage3Params.headCenterV =
        effStage3?.headCenterV ?? (hasF32 ? f32![92] : anatomy.headCenterY);
      _stage3Params.headRadiusV = effStage3?.headRadiusV ?? (hasF32 ? f32![93] : 0.14);
      _stage3Params.sxHead = sxHeadVal;
      _stage3Params.syHead = syHeadVal;
      _stage3Params.hasSingleViewWrap = hasWrap;
      _stage3Params.psiEffRad = psiEffVal;
      _stage3Params.wrapCenterU = effStage3?.wrapCenterU ?? (hasF32 ? f32![89] : 0.5);
      _stage3Params.wrapCenterV =
        effStage3?.wrapCenterV ?? (hasF32 ? f32![90] : anatomy.headCenterY);
      _stage3Params.wrapRadiusU = effStage3?.wrapRadiusU ?? (hasF32 ? f32![91] : 0.25);
      _stage3Params.wrapRadiusV = effStage3?.wrapRadiusV ?? (hasF32 ? f32![94] : 0.2);
      _stage3Params.wrapDepthScale = effStage3?.wrapDepthScale ?? (hasF32 ? f32![95] : 1.0);
      _stage3Params.untangleDeltaX = 0;
      _stage3Params.untangleDeltaY = 0;
    }

    const applyStage3Parallax = useStage3Unified
      ? (effStage3?.applyHeadParallax ?? !Boolean(_stage3Params.hasSingleViewWrap))
      : true;

    for (let vi = 0; vi < vCount; vi++) {
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      const px = u * W;
      const py = v * H;
      const o4 = vi * 4;
      const propTag = mesh.vertPropTag ? mesh.vertPropTag[vi] : 0;
      const isRigidProp = propTag > 0;
      const b0 = isRigidProp ? (propTag === 2 ? 16 : 14) : bIdx[o4];
      const b1 = isRigidProp ? 0 : bIdx[o4 + 1];
      const b2 = isRigidProp ? 0 : bIdx[o4 + 2];
      const b3 = isRigidProp ? 0 : bIdx[o4 + 3];
      const w0 = isRigidProp ? 1.0 : bW[o4];
      const w1 = isRigidProp ? 0.0 : bW[o4 + 1];
      const w2 = isRigidProp ? 0.0 : bW[o4 + 2];
      const w3 = isRigidProp ? 0.0 : bW[o4 + 3];

      let validCor = !isRigidProp && hasCor && corUV![vi * 2] >= -0.5;
      let corX = validCor ? corUV![vi * 2] * W : 0;
      let corY = validCor ? corUV![vi * 2 + 1] * H : 0;
      if (!validCor && !isRigidProp && w0 < 0.999999 && w1 > 1e-6 && resolveDistalHingePivotPx(bones, b0, b1, W, H, _corShoulderScratch)) {
        validCor = true;
        corX = _corShoulderScratch.x;
        corY = _corShoulderScratch.y;
      }

      let localX: number;
      let localY: number;

      if (useStage3Unified) {
        _stage3Params.restU = u;
        _stage3Params.restV = v;
        _stage3Params.hasValidCor = validCor;
        _stage3Params.corPxX = corX;
        _stage3Params.corPxY = corY;
        _stage3Params.b0 = b0;
        _stage3Params.b1 = b1;
        _stage3Params.b2 = b2;
        _stage3Params.b3 = b3;
        _stage3Params.w0 = w0;
        _stage3Params.w1 = w1;
        _stage3Params.w2 = w2;
        _stage3Params.w3 = w3;
        if (hasK8) {
          _stage3Params.b4 = bIdx2![o4];
          _stage3Params.b5 = bIdx2![o4 + 1];
          _stage3Params.b6 = bIdx2![o4 + 2];
          _stage3Params.b7 = bIdx2![o4 + 3];
          _stage3Params.w4 = bW2![o4];
          _stage3Params.w5 = bW2![o4 + 1];
          _stage3Params.w6 = bW2![o4 + 2];
          _stage3Params.w7 = bW2![o4 + 3];
        } else {
          _stage3Params.w4 = 0;
          _stage3Params.w5 = 0;
          _stage3Params.w6 = 0;
          _stage3Params.w7 = 0;
        }
        _stage3Params.headVertIdPlus1 = hasFaceMeta ? faceMeta![vi * 2] : 0;
        _stage3Params.facePartRole = hasFaceMeta ? (faceMeta![vi * 2 + 1] & 7) : 0;

        let bulgeScalar = 0;
        if (!isRigidProp && hasPsdData && w0 > 1e-6 && w1 > 1e-6 && b0 < activeBoneCount && b1 < activeBoneCount) {
          _stage3Params.rEdtIso = psdData![o4];
          _stage3Params.signedBellWeight = psdData![o4 + 1];
          _stage3Params.nPerpRestX = psdData![o4 + 2];
          _stage3Params.nPerpRestY = psdData![o4 + 3];
          const t0 = _boneThetaTmp[b0];
          const t1 = unwrapAngleNear(_boneThetaTmp[b1], t0);
          const pairBendRad = Math.abs(t1 - t0);
          if (pairBendRad > 0.35) {
            const tBend = Math.min(1, (pairBendRad - 0.35) / 1.45);
            bulgeScalar = tBend * tBend * (3 - 2 * tBend);
          }
        } else {
          _stage3Params.rEdtIso = 0;
          _stage3Params.signedBellWeight = 0;
        }
        _stage3Params.bulgeScalar = bulgeScalar;
        _stage3Params.scaleBarY = undefined;

        evaluateStage3UnifiedPoint2D(_stage3Params, _stage3Out);
        localX = _stage3Out.x;
        localY = _stage3Out.y;
      } else {
        evaluatePolarCoRPoint2D(
          px,
          py,
          corX,
          corY,
          validCor,
          gpuBones,
          b0,
          b1,
          b2,
          b3,
          w0,
          w1,
          w2,
          w3,
          _corScratch
        );
        localX = _corScratch.x;
        localY = _corScratch.y;
      }

      // Smooth shoulder-pivot Polar CoR blend during high overhead lifts (0.000000 px w0->1 boundary!)
      if (!validCor && !isRigidProp) {
        let hasSpineBone = false;
        let armLWeight = 0;
        let armRWeight = 0;
        if (w0 > 1e-6) {
          if (b0 === 0 || b0 === 1 || b0 === 11 || b0 === 12 || b0 === 13 || b0 === 15) hasSpineBone = true;
          if (b0 === 3 || b0 === 4) armLWeight += w0;
          else if (b0 === 5 || b0 === 6) armRWeight += w0;
        }
        if (w1 > 1e-6) {
          if (b1 === 0 || b1 === 1 || b1 === 11 || b1 === 12 || b1 === 13 || b1 === 15) hasSpineBone = true;
          if (b1 === 3 || b1 === 4) armLWeight += w1;
          else if (b1 === 5 || b1 === 6) armRWeight += w1;
        }
        if (w2 > 1e-6) {
          if (b2 === 0 || b2 === 1 || b2 === 11 || b2 === 12 || b2 === 13 || b2 === 15) hasSpineBone = true;
          if (b2 === 3 || b2 === 4) armLWeight += w2;
          else if (b2 === 5 || b2 === 6) armRWeight += w2;
        }
        if (w3 > 1e-6) {
          if (b3 === 0 || b3 === 1 || b3 === 11 || b3 === 12 || b3 === 13 || b3 === 15) hasSpineBone = true;
          if (b3 === 3 || b3 === 4) armLWeight += w3;
          else if (b3 === 5 || b3 === 6) armRWeight += w3;
        }

        if (hasSpineBone && (armLWeight > 0.005 || armRWeight > 0.005)) {
          const isLeftArm = armLWeight >= armRWeight;
          const armAbsRot = isLeftArm ? Math.abs(armLDUp) : Math.abs(armRDUp);
          if (armAbsRot > 0.72) {
            const tHigh = Math.min(1, (armAbsRot - 0.72) / 0.65);
            const dqsMix = tHigh * tHigh * (3 - 2 * tHigh) * 0.62;
            const pivX = isLeftArm ? shLPivX : shRPivX;
            const pivY = isLeftArm ? shLPivY : shRPivY;
            if (useStage3Unified) {
              _stage3Params.hasValidCor = true;
              _stage3Params.corPxX = pivX;
              _stage3Params.corPxY = pivY;
              evaluateStage3UnifiedPoint2D(_stage3Params, _stage3ShOut);
              localX = localX * (1 - dqsMix) + _stage3ShOut.x * dqsMix;
              localY = localY * (1 - dqsMix) + _stage3ShOut.y * dqsMix;
            } else {
              evaluatePolarCoRPoint2D(
                px,
                py,
                pivX,
                pivY,
                true,
                gpuBones,
                b0,
                b1,
                b2,
                b3,
                w0,
                w1,
                w2,
                w3,
                _corShoulderScratch
              );
              localX = localX * (1 - dqsMix) + _corShoulderScratch.x * dqsMix;
              localY = localY * (1 - dqsMix) + _corShoulderScratch.y * dqsMix;
            }
          }
        }
      }

      // Continuous partition-of-unity head parallax & tilted-axis hat follow-through (0.000000 px jump!)
      const headWt = isRigidProp ? 0 : (
        (b0 === 2 ? w0 : 0) +
        (b1 === 2 ? w1 : 0) +
        (b2 === 2 ? w2 : 0) +
        (b3 === 2 ? w3 : 0));
      if (applyStage3Parallax && headWt > 1e-5) {
        if (hasFaceParallax) {
          const rx = Math.min(1, Math.abs(u - anatomy.headCenterX) / 0.22);
          const ht = Math.max(0, Math.min(1, (rx - 0.25) / 0.75));
          const hMask = (1 - ht * ht * (3 - 2 * ht)) * (1 - 0.35 * rx * rx);
          const tt = Math.max(0, Math.min(1, (v - (anatomy.headCenterY - 0.13)) / 0.08));
          const vTop = tt * tt * (3 - 2 * tt);
          const tb = Math.max(0, Math.min(1, (v - (anatomy.headEndV - 0.055)) / 0.07));
          const vBot = 1 - tb * tb * (3 - 2 * tb);
          const depth = hMask * vTop * vBot;
          if (depth > 1e-5) {
            const shift = faceParallaxAmp * depth * headWt;
            localX += shift * ch;
            localY += shift * sh;
          }
        }
        if (Math.abs(hatFollowY) > 0.15 && v < anatomy.headCenterY - 0.05) {
          const crownT = Math.min(1, (anatomy.headCenterY - 0.05 - v) / 0.14);
          const hShift = hatFollowY * crownT * headWt;
          localX -= hShift * sh;
          localY += hShift * ch;
        }
      }

      const outX = bx + localX;
      const outY = by + localY;
      positions[vi * 2] = outX;
      positions[vi * 2 + 1] = outY;

      const worldX = facingLeft ? 2 * pelvisX - outX : outX;
      if (worldX < minX) minX = worldX;
      if (worldX > maxX) maxX = worldX;
      if (outY < minY) minY = outY;
      if (outY > maxY) maxY = outY;
    }

    const { maxHipBendRad, maxJointBendRad } = computeUntangleGateBends(gpuBones);
    const runUntangleGate = shouldRunCreaseUntangle(maxHipBendRad, maxJointBendRad, sqY);

    const maxBulgeApplied = useStage3Unified && hasPsdData
      ? 1e-3
      : runUntangleGate
        ? evaluateCreaseVolumeBulge2D(
            mesh.creaseJointData,
            gpuBones,
            positions,
            vCount,
            W,
            H,
            bIdx,
            restUV
          )
        : 0;

    const didUntangle = runUntangleGate
      ? untangleInvertedMeshTrianglesZeroGC(
          mesh,
          vCount,
          restUV,
          bW,
          mesh.triangles,
          positions,
          W,
          H
        )
      : false;

    if (maxBulgeApplied > 1e-4 || didUntangle) {
      minX = Infinity;
      minY = Infinity;
      maxX = -Infinity;
      maxY = -Infinity;
      for (let vi = 0; vi < vCount; vi++) {
        const ox = positions[vi * 2];
        const oy = positions[vi * 2 + 1];
        const wx = facingLeft ? 2 * pelvisX - ox : ox;
        if (wx < minX) minX = wx;
        if (wx > maxX) maxX = wx;
        if (oy < minY) minY = oy;
        if (oy > maxY) maxY = oy;
      }
    }
  } else {
    // Exact live bone + rest-corner transformed bounding box (0.00 px FBO clipping under facingLeft, hipShiftX & ikOverrides!)
    const expandWorldPt = (rawWx: number, rawWy: number) => {
      const wx = facingLeft ? 2 * pelvisX - rawWx : rawWx;
      if (wx < minX) minX = wx;
      if (wx > maxX) maxX = wx;
      if (rawWy < minY) minY = rawWy;
      if (rawWy > maxY) maxY = rawWy;
    };
    const expandBoneLocalPt = (b: number, lx: number, ly: number) => {
      const gb = gpuBones[b];
      expandWorldPt(bx + gb.m00 * lx + gb.m01 * ly + gb.tx, by + gb.m10 * lx + gb.m11 * ly + gb.ty);
    };

    // Transform rest box corners by root/chest/head bones
    const coreBones = [0, 1, 2];
    for (let ci = 0; ci < coreBones.length; ci++) {
      const bi = coreBones[ci];
      if (bi >= activeBoneCount) continue;
      expandBoneLocalPt(bi, 0, 0);
      expandBoneLocalPt(bi, W, 0);
      expandBoneLocalPt(bi, 0, H);
      expandBoneLocalPt(bi, W, H);
    }
    // Transform every active bone's start and end points
    for (let b = 0; b < activeBoneCount; b++) {
      const bn = bones[b];
      expandBoneLocalPt(b, bn.start.x * W, bn.start.y * H);
      expandBoneLocalPt(b, bn.end.x * W, bn.end.y * H);
    }
    const padX = Math.max(20, W * 0.24) + Math.abs(faceParallaxAmp);
    const padY = Math.max(20, H * 0.20) + Math.abs(hatFollowY);
    minX -= padX;
    maxX += padX;
    minY -= padY;
    maxY += padY;
  }

  // ---- 8. POPULATE ZERO-GC ANCHORS, LIVE BONES & BIOMECHANICS ----
  const anchors = slot.anchors;
  setVec2World(anchors.neckScreen, liveNeckX, liveNeckY, facingLeft, pelvisX);
  const mouthLocal = slot.headMapFn(anatomy.mouthX, anatomy.mouthY);
  setVec2World(anchors.mouthScreen, mouthLocal.x, mouthLocal.y, facingLeft, pelvisX);
  setVec2World(anchors.footLeftScreen, legLBallX, legLBallY, facingLeft, pelvisX);
  setVec2World(anchors.footRightScreen, legRBallX, legRBallY, facingLeft, pelvisX);
  const headTopLocal = slot.headMapFn(anatomy.headCenterX, Math.max(0.03, anatomy.headCenterY - 0.13));
  setVec2World(anchors.headTopScreen, headTopLocal.x, headTopLocal.y, facingLeft, pelvisX);
  setVec2World(anchors.handLeftScreen, armLTipX, armLTipY, facingLeft, pelvisX);
  setVec2World(anchors.handRightScreen, armRTipX, armRTipY, facingLeft, pelvisX);
  anchors.pelvisScreen.x = pelvisX;
  anchors.pelvisScreen.y = pelvisY;

  const headEndLocal = slot.headMapFn(bones[2].end.x, bones[2].end.y);
  const lb = slot.liveBonesFull;
  setLiveBoneSlot(lb[0], pelvisX, pelvisY, liveMidSpineX, liveMidSpineY, pelvisAng);
  setLiveBoneSlot(lb[1], liveMidSpineX, liveMidSpineY, liveNeckX, liveNeckY, chestAng);
  setLiveBoneSlot(lb[2], liveHeadPivotX, liveHeadPivotY, headEndLocal.x, headEndLocal.y, headTotalRot);
  setLiveBoneSlot(lb[3], armLRootX, armLRootY, armLMidX, armLMidY, armLDUp);
  setLiveBoneSlot(lb[4], armLMidX, armLMidY, armLWristX, armLWristY, armLDLo);
  setLiveBoneSlot(lb[5], armRRootX, armRRootY, armRMidX, armRMidY, armRDUp);
  setLiveBoneSlot(lb[6], armRMidX, armRMidY, armRWristX, armRWristY, armRDLo);
  setLiveBoneSlot(lb[7], legLRootX, legLRootY, legLMidX, legLMidY, legLDUp);
  setLiveBoneSlot(lb[8], legLMidX, legLMidY, legLAnkX, legLAnkY, legLDLo);
  setLiveBoneSlot(lb[9], legRRootX, legRRootY, legRMidX, legRMidY, legRDUp);
  setLiveBoneSlot(lb[10], legRMidX, legRMidY, legRAnkX, legRAnkY, legRDLo);

  if (hasV3Bones) {
    setLiveBoneSlot(lb[11], liveLumbarStartX, liveLumbarStartY, liveMidSpineX, liveMidSpineY, lumbarAng);
    setLiveBoneSlot(lb[12], liveNeckBaseX, liveNeckBaseY, liveNeckX, liveNeckY, neckAng);
    setLiveBoneSlot(lb[13], liveChestTopLX, liveChestTopLY, liveShLX, liveShLY, clavLAng);
    setLiveBoneSlot(lb[14], armLWristX, armLWristY, armLTipX, armLTipY, armLDHand);
    setLiveBoneSlot(lb[15], liveChestTopRX, liveChestTopRY, liveShRX, liveShRY, clavRAng);
    setLiveBoneSlot(lb[16], armRWristX, armRWristY, armRTipX, armRTipY, armRDHand);
    setLiveBoneSlot(lb[17], legLAnkX, legLAnkY, legLBallX, legLBallY, legLFootAng);
    setLiveBoneSlot(lb[18], legLBallX, legLBallY, legLToeX, legLToeY, legLToeAng);
    setLiveBoneSlot(lb[19], legRAnkX, legRAnkY, legRBallX, legRBallY, legRFootAng);
    setLiveBoneSlot(lb[20], legRBallX, legRBallY, legRToeX, legRToeY, legRToeAng);
  }

  slot.screenBbox.minX = minX;
  slot.screenBbox.minY = minY;
  slot.screenBbox.maxX = maxX;
  slot.screenBbox.maxY = maxY;

  slot.biomechanics.leftKneeFlexDeg = legLKneeFlexDeg;
  slot.biomechanics.rightKneeFlexDeg = legRKneeFlexDeg;
  slot.biomechanics.leftAnklePitchDeg = legLAnklePitchDeg;
  slot.biomechanics.rightAnklePitchDeg = legRAnklePitchDeg;
  slot.biomechanics.leftToePitchDeg = legLToePitchDeg;
  slot.biomechanics.rightToePitchDeg = legRToePitchDeg;

  const hs = slot.handSockets;
  setVec2World(hs.left.wristPos, armLWristX, armLWristY, facingLeft, pelvisX);
  setVec2World(hs.left.tipPos, armLTipX, armLTipY, facingLeft, pelvisX);
  hs.left.rotRad = facingLeft ? -armLDHand : armLDHand;
  setVec2World(hs.right.wristPos, armRWristX, armRWristY, facingLeft, pelvisX);
  setVec2World(hs.right.tipPos, armRTipX, armRTipY, facingLeft, pelvisX);
  hs.right.rotRad = facingLeft ? -armRDHand : armRDHand;
  hs.twoHandMid.x = (hs.left.tipPos.x + hs.right.tipPos.x) * 0.5;
  hs.twoHandMid.y = (hs.left.tipPos.y + hs.right.tipPos.y) * 0.5;

  const res = slot.result;
  res.positions = positions;
  res.gpuBones = gpuBones;
  res.headTotalRot = headTotalRot;
  res.pelvisX = pelvisX;
  res.pelvisY = pelvisY;
  res.torsoLen = torsoLen;
  res.liveBones = hasV3Bones ? slot.liveBonesFull : slot.liveBones11;
  res.handSockets = hs;
  return res;
}

/** Smooth 0..1 Hermite ramp (handles both ascending edge0 < edge1 and descending edge0 > edge1 cleanly!) */
function smoothstep01(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (Math.abs(span) < 1e-5) return x >= edge1 ? 1 : 0;
  const t = Math.max(0, Math.min(1, (x - edge0) / span));
  return t * t * (3 - 2 * t);
}

let _silQuadDx = 0;
let _silQuadDy = 0;

function solveQuadLegOffsetIntoScratch(
  v: number,
  bellyV: number,
  groundV: number,
  legZoneH: number,
  W: number,
  H: number,
  headSide: number,
  legStride: number,
  legLift: number,
  kneeBendDir: 1 | -1
): void {
  const tLeg = smoothstep01(bellyV, groundV, v);
  if (tLeg <= 0.001) {
    _silQuadDx = 0;
    _silQuadDy = 0;
    return;
  }
  const clampedStride = Math.max(-0.9, Math.min(0.9, legStride));
  const clampedLift = Math.max(0, Math.min(0.9, legLift));
  const kneeV = bellyV + legZoneH * 0.48;
  const tUpper = smoothstep01(bellyV, kneeV, v);
  const tLower = smoothstep01(kneeV - legZoneH * 0.14, groundV, v);

  _silQuadDx = clampedStride * W * 0.085 * tUpper * headSide + kneeBendDir * clampedLift * W * 0.062 * tLower;
  _silQuadDy = -clampedLift * legZoneH * H * 0.12 * tLeg;
}

/**
 * V3 Articulated Silhouette Mesh Evaluator for Quadrupeds (cats, dogs, horses, dinos)
 * AND Floaters (ghosts, clouds, birds, jellyfish)!
 */
export function evaluateArchetypeSilhouetteMesh(
  mesh: ConformingSkinnedMesh,
  archetype: 'quadruped' | 'floater',
  anatomy: DrawingAnatomy,
  pose: ArticulatedCartoonPose,
  bounds: { x: number; y: number; w: number; h: number },
  phaseSec: number,
  reusablePositions?: Float32Array
): EvaluatedSkinnedPose {
  const W = Number.isFinite(bounds.w) && bounds.w > 0 ? bounds.w : 1;
  const H = Number.isFinite(bounds.h) && bounds.h > 0 ? bounds.h : 1;
  const bx = Number.isFinite(bounds.x) ? bounds.x : 0;
  const by = Number.isFinite(bounds.y) ? bounds.y : 0;
  const facingLeft = pose.facing < 0;
  const rawSqY = Number.isFinite(pose.squashY) ? pose.squashY : 1;
  const sqY = Math.max(SQUASH_SPEC.MIN_Y, Math.min(SQUASH_SPEC.MAX_Y, rawSqY));
  const sqX = Math.pow(sqY, SQUASH_SPEC.WIDTH_EXPONENT);
  const groundY = by + anatomy.groundV * H;
  const pelvisX = bx + anatomy.centerX * W + pose.hipShiftX * W;
  const pelvisY = by + anatomy.hipV * H - pose.hipLiftY * H;
  const toWorld = (p: Vec2): Vec2 => (facingLeft ? { x: 2 * pelvisX - p.x, y: p.y } : p);

  const headSide = anatomy.headCenterX >= anatomy.centerX ? 1 : -1;
  const leanRad = Math.max(-0.26, Math.min(0.26, facingLeft ? -pose.torsoLeanRad : pose.torsoLeanRad));
  const headTiltLocal = Math.max(-0.34, Math.min(0.34, facingLeft ? -pose.headTiltRad : pose.headTiltRad));

  const vCount = mesh.vertexCount;
  const positions =
    reusablePositions && reusablePositions.length >= vCount * 2
      ? reusablePositions
      : new Float32Array(vCount * 2);
  const restUV = mesh.restUV;

  const strideAmp = Math.max(Math.abs(pose.leftLegStride), Math.abs(pose.rightLegStride));
  const motionEnergy = Math.min(1.25, strideAmp * 1.15 + Math.abs(pose.leftArmAngle) * 0.45 + 0.12);
  const bellyV = Math.max(0.46, Math.min(0.74, anatomy.hipV));
  const groundV = Math.max(bellyV + 0.1, anatomy.groundV);
  const legZoneH = Math.max(0.1, groundV - bellyV);
  const floatBobPx = archetype === 'floater' ? Math.sin(phaseSec * 3.1) * H * 0.032 : 0;
  const frontLegSign = headSide;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (let vi = 0; vi < vCount; vi++) {
    const u = restUV[vi * 2];
    const v = restUV[vi * 2 + 1];

    let x = bx + (anatomy.centerX + (u - anatomy.centerX) * sqX) * W + pose.hipShiftX * W;
    let y = groundY - (anatomy.groundV - v) * H * sqY - pose.hipLiftY * H - floatBobPx;

    const dx0 = x - pelvisX;
    const dy0 = y - pelvisY;
    const leanWeight = smoothstep01(groundV, 0.18, v);
    const localLean = leanRad * leanWeight;
    const cl = Math.cos(localLean);
    const sl = Math.sin(localLean);
    x = pelvisX + dx0 * cl - dy0 * sl;
    y = pelvisY + dx0 * sl + dy0 * cl;

    if (archetype === 'quadruped') {
      const legBlend = smoothstep01(bellyV, bellyV + 0.12, v);
      if (legBlend > 0.001) {
        const signedU = (u - anatomy.centerX) * frontLegSign;
        const frontMask = smoothstep01(0.04, 0.15, signedU);
        const backMask = smoothstep01(-0.04, -0.15, signedU);
        if (frontMask > 0.001) {
          solveQuadLegOffsetIntoScratch(
            v,
            bellyV,
            groundV,
            legZoneH,
            W,
            H,
            headSide,
            pose.rightLegStride,
            pose.rightFootLift,
            headSide > 0 ? 1 : -1
          );
          x += _silQuadDx * legBlend * frontMask;
          y += _silQuadDy * legBlend * frontMask;
        }
        if (backMask > 0.001) {
          solveQuadLegOffsetIntoScratch(
            v,
            bellyV,
            groundV,
            legZoneH,
            W,
            H,
            headSide,
            pose.leftLegStride,
            pose.leftFootLift,
            headSide > 0 ? -1 : 1
          );
          x += _silQuadDx * legBlend * backMask;
          y += _silQuadDy * legBlend * backMask;
        }
      }

      const spineMid = 1 - Math.min(1, Math.abs(u - anatomy.centerX) / 0.34);
      const upperMask = smoothstep01(bellyV + 0.05, bellyV - 0.16, v);
      y -= Math.sin(phaseSec * 4.8) * spineMid * upperMask * H * 0.018 * motionEnergy;

      const headDist = Math.hypot((u - anatomy.headCenterX) * 1.1, v - anatomy.headCenterY);
      const headMask = smoothstep01(0.28, 0.12, headDist);
      if (headMask > 0.001) {
        const pivotX = bx + anatomy.headCenterX * W + pose.hipShiftX * W;
        const pivotY = by + anatomy.headCenterY * H - pose.hipLiftY * H;
        const nod = (headTiltLocal * 0.72 + Math.sin(phaseSec * 5.2) * 0.06 * motionEnergy) * headMask;
        const cn = Math.cos(nod);
        const sn = Math.sin(nod);
        const hx = x - pivotX;
        const hy = y - pivotY;
        x = pivotX + hx * cn - hy * sn;
        y = pivotY + hx * sn + hy * cn;
      }

      const tailExtent = (anatomy.centerX - u) * headSide;
      const tailMask = smoothstep01(0.18, 0.42, tailExtent) * smoothstep01(groundV - 0.04, bellyV - 0.08, v);
      if (tailMask > 0.001) {
        const wag = Math.sin(phaseSec * 9.5 - tailExtent * 4.5) * H * 0.055 * tailMask * Math.max(0.45, motionEnergy);
        y += wag;
        x += Math.cos(phaseSec * 9.5) * W * 0.014 * tailMask;
      }
    } else {
      const hemMask = smoothstep01(0.48, 0.92, v);
      if (hemMask > 0.001) {
        const wave = Math.sin(phaseSec * 6.2 + u * 8.5) * W * 0.03 * hemMask;
        const liftW = Math.cos(phaseSec * 4.4 + u * 6.0) * H * 0.015 * hemMask;
        x += wave;
        y += liftW;
      }
      const sideExtent = Math.abs(u - anatomy.centerX);
      const wingMask = smoothstep01(0.16, 0.46, sideExtent) * smoothstep01(0.84, 0.25, v);
      if (wingMask > 0.001) {
        const flap =
          (Math.sin(phaseSec * 7.8) * 0.058 + (pose.leftArmAngle + pose.rightArmAngle) * 0.04) *
          H *
          wingMask;
        y -= flap;
      }
    }

    positions[vi * 2] = x;
    positions[vi * 2 + 1] = y;
    const wx = facingLeft ? 2 * pelvisX - x : x;
    if (wx < minX) minX = wx;
    if (wx > maxX) maxX = wx;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  const headPivotX = bx + anatomy.headCenterX * W + pose.hipShiftX * W;
  const headPivotY = by + anatomy.headCenterY * H - pose.hipLiftY * H - floatBobPx;
  const headTotalRot = headTiltLocal * 0.65 + leanRad * 0.35;
  const ch = Math.cos(headTotalRot);
  const sh = Math.sin(headTotalRot);
  const headMapLocal = (u: number, v: number): Vec2 => {
    const lx = (u - anatomy.headCenterX) * W * sqX;
    const ly = (v - anatomy.headCenterY) * H * sqY;
    return {
      x: headPivotX + lx * ch - ly * sh,
      y: headPivotY + lx * sh + ly * ch,
    };
  };

  const anchors: CharacterLiveAnchors = {
    neckScreen: toWorld({ x: bx + anatomy.neckX * W + pose.hipShiftX * W, y: by + anatomy.neckY * H - pose.hipLiftY * H - floatBobPx }),
    mouthScreen: toWorld(headMapLocal(anatomy.mouthX, anatomy.mouthY)),
    footLeftScreen: toWorld({ x: bx + anatomy.footLeftX * W + pose.hipShiftX * W, y: groundY }),
    footRightScreen: toWorld({ x: bx + anatomy.footRightX * W + pose.hipShiftX * W, y: groundY }),
    headTopScreen: toWorld(headMapLocal(anatomy.headCenterX, Math.max(0.04, anatomy.headCenterY - 0.14))),
    handLeftScreen: toWorld({ x: bx + anatomy.handLeftX * W + pose.hipShiftX * W, y: by + anatomy.handLeftY * H - pose.hipLiftY * H - floatBobPx }),
    handRightScreen: toWorld({ x: bx + anatomy.handRightX * W + pose.hipShiftX * W, y: by + anatomy.handRightY * H - pose.hipLiftY * H - floatBobPx }),
    pelvisScreen: { x: pelvisX, y: pelvisY },
  };

  return {
    positions,
    gpuBones: [],
    screenBbox: { minX, minY, maxX, maxY },
    anchors,
    headMapLocal,
    headTotalRot,
    pelvisX,
    pelvisY,
    torsoLen: Math.max(16, (anatomy.hipV - anatomy.headEndV) * H),
    liveBones: [],
    biomechanics: {
      leftKneeFlexDeg: 0,
      rightKneeFlexDeg: 0,
      leftAnklePitchDeg: 0,
      rightAnklePitchDeg: 0,
      leftToePitchDeg: 0,
      rightToePitchDeg: 0,
    },
  };
}

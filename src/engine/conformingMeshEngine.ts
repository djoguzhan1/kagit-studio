import type { DrawingAnatomy } from './cartoonMotionEngine';
import type { Vec2 } from './skeletonSkinEngine';
import type { CharacterViewAngle, FacialArchetypeProfile, FacePartRole } from '../types/masterRig';
import { RENDER_PARITY_SPEC } from './renderParitySpec';
import { inpaintBehindLimbSocketsRGBA, type SocketMiniAtlas, type SocketSubPatch } from './socketInpaint';
import { buildStage1ConformingCdt, type Stage1CdtMeshOutput } from './stage1CdtEngine';
import { buildFacialArchetypeProfileRGBA, planFaceTopologyForStage1 } from './faceDecomposition';
import { buildEyeInpaintAndFaceAuxAtlas, type FaceAuxAtlasData } from './eyeLayerInpaint';
import { computeUnifiedBarrierSkinWeights, type RigidAccessoryAttachment } from './unifiedBarrierSkinWeights';
export type { SocketMiniAtlas, SocketSubPatch };

/**
 * INKTROPE V3/V4 Topology-Aware Conforming Skinned Mesh, Ink-Watershed & CoR Engine
 * ---------------------------------------------------------------------------------
 * Zero-merger ("sıfır birleşme"), zero-tear ("sıfır kopma") 2D/2.5D rigging core ($0, client-side):
 *  1. High-Res 200px Alpha-Min Topology (symmetric 2px H/V gap preservation) + Binary-Heap O(N log N) Dijkstra
 *  2. Bounded Raw-Score Viterbi Ink-Watershed Contour Barrier & Dual-Axis Jordan Slit Isolation
 *  3. Zero-Allocation Int32Array Intrusive Doubly-Linked Dial's Geodesic Queue
 *  4. 21-Bone Full Broadcast Skeleton + True Silhouette-Aware Foot Direction (`footDir`) & Symmetric Bands
 *  5. Unified Quantized Vertex Welding Pool + Collinear Steiner Fan Edge Splitting (0 T-Junctions, 0 Unwelded Seams)
 *  6. Real Alpha Triangle Sampling & Air-Webbing Culling (`airWebbingTriangles === 0`) + Commutative Limb-Root CoR
 *  7. 4px-Guttered Socket Mini-Atlas Storage (`inpaintedMiniAtlas`, `inpaintedSocketOnlyRgba: undefined` -> -4 MB RAM)
 */

export const SKIN_BONE_COUNT = 21;

export const CREASE_JOINT_PAIRS: ReadonlyArray<readonly [number, number]> = [
  [13, 3],
  [3, 4],
  [15, 5],
  [5, 6],
  [0, 7],
  [0, 9],
  [12, 2],
] as const;

export type SkinBoneId =
  | 'pelvis'       // 0
  | 'chest'        // 1
  | 'head'         // 2
  | 'arm_l_upper'  // 3
  | 'arm_l_lower'  // 4
  | 'arm_r_upper'  // 5
  | 'arm_r_lower'  // 6
  | 'leg_l_upper'  // 7
  | 'leg_l_lower'  // 8
  | 'leg_r_upper'  // 9
  | 'leg_r_lower'  // 10
  | 'lumbar'       // 11
  | 'neck'         // 12
  | 'clavicle_l'   // 13
  | 'hand_l'       // 14
  | 'clavicle_r'   // 15
  | 'hand_r'       // 16
  | 'foot_l'       // 17
  | 'toe_l'        // 18
  | 'foot_r'       // 19
  | 'toe_r';       // 20

export const SKIN_BONE_INDEX: Record<SkinBoneId, number> = {
  pelvis: 0,
  chest: 1,
  head: 2,
  arm_l_upper: 3,
  arm_l_lower: 4,
  arm_r_upper: 5,
  arm_r_lower: 6,
  leg_l_upper: 7,
  leg_l_lower: 8,
  leg_r_upper: 9,
  leg_r_lower: 10,
  lumbar: 11,
  neck: 12,
  clavicle_l: 13,
  hand_l: 14,
  clavicle_r: 15,
  hand_r: 16,
  foot_l: 17,
  toe_l: 18,
  foot_r: 19,
  toe_r: 20,
};

export interface RestBoneSpec {
  id: SkinBoneId;
  index: number;
  parent: number; // -1 for pelvis root
  /** Normalized 0..1 rest start (pivot joint) */
  start: Vec2;
  /** Normalized 0..1 rest end */
  end: Vec2;
}

export interface FootRigLandmarks {
  hip: Vec2;
  knee: Vec2;
  ankle: Vec2;
  heel: Vec2;
  ball: Vec2;
  toe: Vec2;
  soleY: number;
}

export type UniversalCreatureClass =
  | 'humanoid'
  | 'quadruped'
  | 'avian_winged'
  | 'aquatic_fish'
  | 'serpentine_tentacle'
  | 'biped_tailed'
  | 'amorphous_vehicle';

export interface CustomSlitLine {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  angle?: CharacterViewAngle;
}

export interface WeightStrokeSpec {
  region: number;
  x: number;
  y: number;
  radius: number;
  strength: number;
}

export interface ConformingMeshBuildOptions {
  /** Optional 5-second user-drawn scissors slit lines in normalized 0..1 space */
  customSlitLines?: CustomSlitLine[];
  /** Optional 5-second user-calibrated joint overrides in normalized 0..1 space */
  jointOverrides?: Partial<Record<string, Vec2>>;
  /** Optional user-painted weight/region strokes preserving Σw = 1 */
  weightStrokes?: WeightStrokeSpec[];
}

/**
 * Normalizes both canonical snake_case (`shoulder_l, elbow_l, wrist_l, hip_l, knee_l, ankle_l`)
 * and legacy camelCase (`shoulderL, handL, footL, ...`) pin keys into a unified joint map.
 */
export function normalizeCanonicalJointOverrides(
  raw?: Partial<Record<string, Vec2>> | null
): Partial<Record<string, Vec2>> {
  if (!raw) return {};
  const out: Partial<Record<string, Vec2>> = { ...raw };
  const aliasPairs: Array<[string, string[]]> = [
    ['head', ['head', 'headCenter', 'head_top', 'headTop']],
    ['neck', ['neck', 'collar']],
    ['pelvis', ['pelvis', 'root', 'hip', 'waist']],
    ['shoulder_l', ['shoulder_l', 'shoulderL', 'leftShoulder', 'arm_l']],
    ['elbow_l', ['elbow_l', 'elbowL', 'leftElbow']],
    ['wrist_l', ['wrist_l', 'wristL', 'handL', 'hand_l', 'leftHand']],
    ['shoulder_r', ['shoulder_r', 'shoulderR', 'rightShoulder', 'arm_r']],
    ['elbow_r', ['elbow_r', 'elbowR', 'rightElbow']],
    ['wrist_r', ['wrist_r', 'wristR', 'handR', 'hand_r', 'rightHand']],
    ['hip_l', ['hip_l', 'hipL', 'leftHip']],
    ['knee_l', ['knee_l', 'kneeL', 'leftKnee']],
    ['ankle_l', ['ankle_l', 'ankleL', 'footL', 'foot_l', 'leftFoot']],
    ['hip_r', ['hip_r', 'hipR', 'rightHip']],
    ['knee_r', ['knee_r', 'kneeL_alt_unused', 'kneeR', 'rightKnee']],
    ['ankle_r', ['ankle_r', 'ankleR', 'footR', 'foot_r', 'rightFoot']],
  ];
  for (const [canon, aliases] of aliasPairs) {
    for (const k of aliases) {
      const pt = raw[k];
      if (pt && Number.isFinite(pt.x) && Number.isFinite(pt.y)) {
        out[canon] = pt;
        break;
      }
    }
  }
  return out;
}

export interface DistalSlitCut {
  holeMinU: number;
  holeMaxU: number;
  holeMinV: number;
  holeMaxV: number;
  cutPixels: number;
  side: 'left' | 'right' | 'center';
}

export interface ConformingSkinnedMesh {
  /** Number of unique topological vertices */
  vertexCount: number;
  /** Rest UV coordinates [u0, v0, u1, v1, ...] in normalized 0..1 space */
  restUV: Float32Array;
  /** Top-4 bone indices per vertex (length = vertexCount * 4) */
  boneIndices: Uint8Array;
  /** Top-4 normalized bone weights per vertex (length = vertexCount * 4, sum = 1) */
  boneWeights: Float32Array;
  /** Precomputed SIGGRAPH 2016 Center-of-Rotation pivots [corU, corV, ...] (-1 if rigid single-bone) */
  corUV?: Float32Array;
  /** Smooth per-vertex depth shading multiplier (0.87..1.04) when facing right */
  vertexShade: Float32Array;
  /** Smooth per-vertex depth shading multiplier swapped cleanly for facingLeft mirror! */
  vertexShadeMirrored: Float32Array;
  /** Primary anatomical region per vertex (0:head, 1:torso, 2:arm_l, 3:arm_r, 4:leg_l, 5:leg_r) */
  vertexRegion: Uint8Array;
  /** Z-sorted triangle index list (length = triangleCount * 3) */
  triangles: Uint16Array;
  /** Layer order per triangle (0:arm_r, 1:leg_r, 2:torso, 3:leg_l, 4:head, 5:arm_l) */
  triangleLayer: Uint8Array;
  /** Triangle index list sorted for facingLeft mirror (swaps arm_l/arm_r & leg_l/leg_r depth!) */
  trianglesMirrored: Uint16Array;
  /** 21 anatomical rest bones (0..10 canonical + 11..20 V3 broadcast joints) */
  bones: RestBoneSpec[];
  /** Extracted Reverse-Foot landmarks for left & right legs (heel, ball, toe, ankle, knee, hip) */
  footLeft?: FootRigLandmarks;
  footRight?: FootRigLandmarks;
  /** Whether a rigid handheld prop (cane/sword/staff) was detected on left or right hand */
  leftHasRigidProp: boolean;
  rightHasRigidProp: boolean;
  /** Diagnostic list of detected & severed distal loops */
  severedLoops: DistalSlitCut[];
  /** Number of touching-limb ink-watershed slits applied (0px air-gap limb separation!) */
  inkWatershedCuts?: number;
  /** Resolution of the topology grid used for segmentation */
  topologyResolution?: { w: number; h: number };
  /** Universal creature rig class (default: 'humanoid') */
  creatureClass?: UniversalCreatureClass;
  /** Isolated transparent-except-socket patch RGBA (kept undefined on mesh for -4 MB RAM; use miniAtlas/subPatches) */
  inpaintedSocketOnlyRgba?: Uint8ClampedArray;
  /** Multi-bone cropped socket sub-patches (pelvis=0, chest=1, neck=12) */
  inpaintedSubPatches?: SocketSubPatch[];
  /** Packed 4px-guttered socket mini-atlas for single-draw GPU Pass 0 */
  inpaintedMiniAtlas?: SocketMiniAtlas;
  /** Number of pure-air triangles culled during mesh construction */
  culledAirWebbingTriangles?: number;
  /** Dimensions of inpainted backing buffers */
  inpaintedDims?: { w: number; h: number };
  inpaintedPixels?: number;
  /** Proof metric: number of disconnected floating limb islands after slitting (guaranteed 0!) */
  disconnectedLimbIslands?: number;
  /** Grid dimensions used to build the mesh */
  meshCols: number;
  meshRows: number;
  /** Number of connected shared-vertex seam edges across joints (proof metric!) */
  sharedJointSeamEdges: number;
  /** Real measured count of surviving triangles spanning pure transparent air (guaranteed 0!) */
  airWebbingTriangles: number;
  /** Per-vertex crease volume bulge parameters [jointAngleWeight, bulgeAxisX, bulgeAxisY, maxBulgeNorm] */
  creaseJointData?: Float32Array;
  /** Per-vertex anisotropic ARAP rigidity scalar (0.25..4.0) */
  vertexStiffness?: Float32Array;
  /** Faz 1 Stage 1-2 additive fields (optional, 100% backward compatible) */
  headVertexCount?: number;
  faceMetaUint16?: Uint16Array;
  psdDataFloat32?: Float32Array;
  isZeroAreaSlit?: Uint8Array;
  triangleRole?: Uint8Array;
  boneIndices2?: Uint8Array;
  boneWeights2?: Float32Array;
  headBoneIdx?: number;
  facialProfile?: FacialArchetypeProfile;
  faceAuxAtlas?: FaceAuxAtlasData;
  normalMapScratchRgba?: Uint8ClampedArray;
  isRobedHumanoid?: boolean;
  isRigidMechanical?: boolean;
  rigidAccessories?: RigidAccessoryAttachment[];
  /** Per-vertex rigid handheld prop tag (0: none/body, 1: arm_l prop bone 14, 2: arm_r prop bone 16) */
  vertPropTag?: Uint8Array;
  disconnectedUnattachedIslands?: number;
  qualityGateReport?: unknown;
}

/** Fast O(log N) Binary Min-Heap for high-resolution Dijkstra (15x faster than linear scan!) */
class BinaryMinHeap {
  private idxs: number[] = [];
  private costs: number[] = [];

  get size(): number {
    return this.idxs.length;
  }

  push(idx: number, cost: number): void {
    const idxs = this.idxs;
    const costs = this.costs;
    let i = idxs.length;
    idxs.push(idx);
    costs.push(cost);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (costs[p] <= cost) break;
      idxs[i] = idxs[p];
      costs[i] = costs[p];
      i = p;
    }
    idxs[i] = idx;
    costs[i] = cost;
  }

  pop(): number {
    const idxs = this.idxs;
    const costs = this.costs;
    const top = idxs[0];
    const lastIdx = idxs.pop()!;
    const lastCost = costs.pop()!;
    const n = idxs.length;
    if (n > 0) {
      let i = 0;
      const half = n >> 1;
      while (i < half) {
        const left = (i << 1) + 1;
        const right = left + 1;
        let smallest = left;
        if (right < n && costs[right] < costs[left]) smallest = right;
        if (lastCost <= costs[smallest]) break;
        idxs[i] = idxs[smallest];
        costs[i] = costs[smallest];
        i = smallest;
      }
      idxs[i] = lastIdx;
      costs[i] = lastCost;
    }
    return top;
  }
}

/**
 * Generates sorted, deduplicated non-uniform grid coordinates in [0, 1] with concentrated
 * edge-loop rings right around anatomical hinge joints (ZERO T-junctions, 2x-3x joint density!).
 */
function buildJointAlignedAxisLines(
  baseCount: number,
  jointPositions: number[],
  maxLines: number,
  ringHalfSpan = 0.022
): number[] {
  const raw: number[] = [0, 1];
  for (let i = 1; i < baseCount; i++) {
    raw.push(i / baseCount);
  }
  for (let k = 0; k < jointPositions.length; k++) {
    const jp = jointPositions[k];
    if (!Number.isFinite(jp) || jp <= 0.02 || jp >= 0.98) continue;
    raw.push(jp);
    if (jp - ringHalfSpan > 0.015) raw.push(jp - ringHalfSpan);
    if (jp + ringHalfSpan < 0.985) raw.push(jp + ringHalfSpan);
  }
  raw.sort((a, b) => a - b);

  const minGap = 0.72 / Math.max(20, maxLines);
  const out: number[] = [0];
  for (let i = 1; i < raw.length - 1; i++) {
    const v = raw[i];
    if (v - out[out.length - 1] >= minGap && 1 - v >= minGap * 0.85) {
      out.push(v);
    }
  }
  out.push(1);

  while (out.length - 1 > maxLines) {
    let bestI = 1;
    let bestSpan = Infinity;
    for (let i = 1; i < out.length - 1; i++) {
      const span = out[i + 1] - out[i - 1];
      if (span < bestSpan) {
        bestSpan = span;
        bestI = i;
      }
    }
    out.splice(bestI, 1);
  }
  return out;
}

/** Binary search for interval index `c` such that `lines[c] <= val < lines[c + 1]` */
function findAxisCell(lines: number[], val: number): number {
  let lo = 0;
  let hi = lines.length - 2;
  if (val <= lines[0]) return 0;
  if (val >= lines[hi]) return hi;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (val < lines[mid]) hi = mid - 1;
    else if (val >= lines[mid + 1]) lo = mid + 1;
    else return mid;
  }
  return Math.max(0, Math.min(lines.length - 2, lo));
}

/** Samples maximum RGBA alpha in the 2x2 bilinear footprint around normalized `(u, v)` */
function sampleBilinearAlpha(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  u: number,
  v: number
): number {
  const fx = Math.max(0, Math.min(srcW - 1, u * (srcW - 1)));
  const fy = Math.max(0, Math.min(srcH - 1, v * (srcH - 1)));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(srcW - 1, x0 + 1);
  const y1 = Math.min(srcH - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const a00 = rgba[(y0 * srcW + x0) * 4 + 3];
  const a10 = rgba[(y0 * srcW + x1) * 4 + 3];
  const a01 = rgba[(y1 * srcW + x0) * 4 + 3];
  const a11 = rgba[(y1 * srcW + x1) * 4 + 3];
  return (a00 * (1 - tx) + a10 * tx) * (1 - ty) + (a01 * (1 - tx) + a11 * tx) * ty;
}

/**
 * Evaluates whether triangle `(u0,v0)-(u1,v1)-(u2,v2)` spans pure transparent air:
 * samples centroid + all 3 edge midpoints + interior raster pixels against `rgba` alpha.
 */
function sampleNearestAlpha(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  u: number,
  v: number
): number {
  const px = Math.max(0, Math.min(srcW - 1, Math.round(u * (srcW - 1))));
  const py = Math.max(0, Math.min(srcH - 1, Math.round(v * (srcH - 1))));
  return rgba[(py * srcW + px) * 4 + 3];
}

function hasOpaqueCentroidRgba(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  u0: number,
  v0: number,
  u1: number,
  v1: number,
  u2: number,
  v2: number,
  minAlpha = 4
): boolean {
  const uc = (u0 + u1 + u2) / 3;
  const vc = (v0 + v1 + v2) / 3;
  const fx = Math.min(srcW - 1, Math.max(0, Math.floor(uc * srcW)));
  const fy = Math.min(srcH - 1, Math.max(0, Math.floor(vc * srcH)));
  if (rgba[(fy * srcW + fx) * 4 + 3] < minAlpha) return false;
  const rx = Math.min(srcW - 1, Math.max(0, Math.round(uc * (srcW - 1))));
  const ry = Math.min(srcH - 1, Math.max(0, Math.round(vc * (srcH - 1))));
  return rgba[(ry * srcW + rx) * 4 + 3] >= minAlpha;
}

function findInteriorOpaqueAnchorUV(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  u0: number,
  v0: number,
  u1: number,
  v1: number,
  u2: number,
  v2: number,
  minAlpha = 12
): { u: number; v: number; opaquePixels: number; totalInTri: number } | null {
  const xA = u0 * srcW;
  const yA = v0 * srcH;
  const xB = u1 * srcW;
  const yB = v1 * srcH;
  const xC = u2 * srcW;
  const yC = v2 * srcH;
  const det = (xB - xA) * (yC - yA) - (xC - xA) * (yB - yA);
  const absDet = Math.abs(det);
  if (absDet < 1e-4) return null;
  const sgn = det > 0 ? 1 : -1;
  const minBary = 0.03 * absDet;

  const px0 = Math.max(0, Math.floor(Math.min(xA, xB, xC)));
  const px1 = Math.min(srcW - 1, Math.ceil(Math.max(xA, xB, xC)));
  const py0 = Math.max(0, Math.floor(Math.min(yA, yB, yC)));
  const py1 = Math.min(srcH - 1, Math.ceil(Math.max(yA, yB, yC)));

  const cx = (xA + xB + xC) / 3;
  const cy = (yA + yB + yC) / 3;
  let bestDistSq = Infinity;
  let bestU = -1;
  let bestV = -1;
  let opaquePixels = 0;
  let totalInTri = 0;

  for (let py = py0; py <= py1; py++) {
    const sy = py + 0.5;
    const row = py * srcW;
    for (let px = px0; px <= px1; px++) {
      const sx = px + 0.5;
      const w0 = ((xB - sx) * (yC - sy) - (xC - sx) * (yB - sy)) * sgn;
      if (w0 < 0) continue;
      const w1 = ((xC - sx) * (yA - sy) - (xA - sx) * (yC - sy)) * sgn;
      if (w1 < 0) continue;
      const w2 = ((xA - sx) * (yB - sy) - (xB - sx) * (yA - sy)) * sgn;
      if (w2 < 0) continue;
      totalInTri++;
      const a = rgba[(row + px) * 4 + 3];
      if (a >= minAlpha) {
        opaquePixels++;
        if (w0 >= minBary && w1 >= minBary && w2 >= minBary) {
          const dSq = (sx - cx) * (sx - cx) + (sy - cy) * (sy - cy);
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestU = sx / srcW;
            bestV = sy / srcH;
          }
        }
      }
    }
  }
  if (bestU < 0) return null;
  return { u: bestU, v: bestV, opaquePixels, totalInTri };
}

function classifyTriangleAlphaSupport(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  u0: number,
  v0: number,
  u1: number,
  v1: number,
  u2: number,
  v2: number,
  alphaThresh = 8
): { isPureAirOrWebbing: boolean; centroidOpaque: boolean; midOpaqueCount: number; opaquePixels: number } {
  const cu = (u0 + u1 + u2) / 3;
  const cv = (v0 + v1 + v2) / 3;
  const cAlpha = Math.min(
    sampleNearestAlpha(rgba, srcW, srcH, cu, cv),
    sampleBilinearAlpha(rgba, srcW, srcH, cu, cv)
  );
  const m01 = Math.min(
    sampleNearestAlpha(rgba, srcW, srcH, (u0 + u1) * 0.5, (v0 + v1) * 0.5),
    sampleBilinearAlpha(rgba, srcW, srcH, (u0 + u1) * 0.5, (v0 + v1) * 0.5)
  );
  const m12 = Math.min(
    sampleNearestAlpha(rgba, srcW, srcH, (u1 + u2) * 0.5, (v1 + v2) * 0.5),
    sampleBilinearAlpha(rgba, srcW, srcH, (u1 + u2) * 0.5, (v1 + v2) * 0.5)
  );
  const m20 = Math.min(
    sampleNearestAlpha(rgba, srcW, srcH, (u2 + u0) * 0.5, (v2 + v0) * 0.5),
    sampleBilinearAlpha(rgba, srcW, srcH, (u2 + u0) * 0.5, (v2 + v0) * 0.5)
  );

  const centroidOpaque = cAlpha > alphaThresh;
  const midOpaqueCount =
    (m01 > alphaThresh ? 1 : 0) +
    (m12 > alphaThresh ? 1 : 0) +
    (m20 > alphaThresh ? 1 : 0);

  if (centroidOpaque) {
    return {
      isPureAirOrWebbing: false,
      centroidOpaque: true,
      midOpaqueCount,
      opaquePixels: 1 + midOpaqueCount,
    };
  }

  // Exact pixel-space bounding-box scan inside the triangle
  const xA = u0 * (srcW - 1);
  const yA = v0 * (srcH - 1);
  const xB = u1 * (srcW - 1);
  const yB = v1 * (srcH - 1);
  const xC = u2 * (srcW - 1);
  const yC = v2 * (srcH - 1);

  const px0 = Math.max(0, Math.floor(Math.min(xA, xB, xC)));
  const px1 = Math.min(srcW - 1, Math.ceil(Math.max(xA, xB, xC)));
  const py0 = Math.max(0, Math.floor(Math.min(yA, yB, yC)));
  const py1 = Math.min(srcH - 1, Math.ceil(Math.max(yA, yB, yC)));

  const det = (xB - xA) * (yC - yA) - (xC - xA) * (yB - yA);
  const absDet = Math.abs(det);
  if (absDet < 1e-5) {
    return {
      isPureAirOrWebbing: midOpaqueCount === 0,
      centroidOpaque: false,
      midOpaqueCount,
      opaquePixels: 0,
    };
  }
  const sgn = det > 0 ? 1 : -1;
  const edgeTol = -0.35 * absDet / Math.max(1, Math.hypot(px1 - px0 + 1, py1 - py0 + 1));

  let opaquePixels = 0;
  let totalInTri = 0;
  for (let py = py0; py <= py1; py++) {
    const row = py * srcW;
    for (let px = px0; px <= px1; px++) {
      const w0 = ((xB - px) * (yC - py) - (xC - px) * (yB - py)) * sgn;
      if (w0 < edgeTol) continue;
      const w1 = ((xC - px) * (yA - py) - (xA - px) * (yC - py)) * sgn;
      if (w1 < edgeTol) continue;
      const w2 = ((xA - px) * (yB - py) - (xB - px) * (yA - py)) * sgn;
      if (w2 < edgeTol) continue;
      totalInTri++;
      if (rgba[(row + px) * 4 + 3] > alphaThresh) {
        opaquePixels++;
      }
    }
  }

  const v0Near = sampleNearestAlpha(rgba, srcW, srcH, u0, v0);
  const v1Near = sampleNearestAlpha(rgba, srcW, srcH, u1, v1);
  const v2Near = sampleNearestAlpha(rgba, srcW, srcH, u2, v2);
  const allVertsNearestTransparent =
    v0Near <= alphaThresh && v1Near <= alphaThresh && v2Near <= alphaThresh;
  const fillRatio = totalInTri > 0 ? opaquePixels / totalInTri : 0;
  const isPureAirOrWebbing =
    opaquePixels === 0 ||
    (allVertsNearestTransparent && fillRatio < 0.35) ||
    (midOpaqueCount === 0 && totalInTri >= 8 && fillRatio < 0.12);

  return {
    isPureAirOrWebbing,
    centroidOpaque: false,
    midOpaqueCount,
    opaquePixels,
  };
}

function projectSimplexDuchiLocal(
  vec: Float32Array | Float64Array,
  offset: number,
  len: number
): void {
  if (len <= 0) return;
  if (len === 1) {
    vec[offset] = 1;
    return;
  }
  const vals = new Float64Array(len);
  for (let i = 0; i < len; i++) {
    const v = vec[offset + i];
    vals[i] = Number.isFinite(v) ? v : 0;
  }
  const sorted = Float64Array.from(vals).sort((a, b) => b - a);
  let cssv = 0;
  let theta = 0;
  let found = false;
  for (let j = 0; j < len; j++) {
    cssv += sorted[j];
    const t = (cssv - 1.0) / (j + 1);
    if (sorted[j] - t > 0) {
      theta = t;
      found = true;
    }
  }
  if (!found) theta = (cssv - 1.0) / len;

  let sum = 0;
  let maxIdx = 0;
  let maxVal = -1;
  for (let i = 0; i < len; i++) {
    const w = vals[i] > theta ? vals[i] - theta : 0;
    vec[offset + i] = w;
    const stored = vec[offset + i];
    sum += stored;
    if (stored > maxVal) {
      maxVal = stored;
      maxIdx = i;
    }
  }
  if (!(sum > 0) || !Number.isFinite(sum)) {
    for (let i = 0; i < len; i++) vec[offset + i] = 0;
    vec[offset] = 1;
    return;
  }
  if (Math.abs(sum - 1.0) > 1e-7) {
    const inv = 1.0 / sum;
    let newSum = 0;
    for (let i = 0; i < len; i++) {
      vec[offset + i] = vec[offset + i] * inv;
      newSum += vec[offset + i];
    }
    const residual = 1.0 - newSum;
    if (Math.abs(residual) > 1e-7 && vec[offset + maxIdx] + residual >= 0) {
      vec[offset + maxIdx] += residual;
    }
  }
}

interface DiagPropCorridorResult {
  diagPropMask: Uint8Array;
  diagPropSide: Uint8Array;
  diagPropOverlayMask: Uint8Array;
  hasDiagPropOverlay: boolean;
}

/**
 * B08 §3.6 Midline Diagonal Prop Promotion:
 * Detects high-contrast narrow diagonal foreground strips (`width <= 0.075 * W`,
 * `gradL > 26`, `|angle| in [12°, 78°]`) crossing `torsoLeftCol..torsoRightCol`.
 */
function detectDiagonalTorsoPropCorridor(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  op: Uint8Array,
  topoLum: Float32Array,
  topoR: Float32Array,
  topoG: Float32Array,
  topoB: Float32Array,
  aw: number,
  ah: number,
  torsoLeftCol: number,
  torsoRightCol: number,
  centerCol: number,
  headEndRow: number,
  hipRow: number,
  anatomy: DrawingAnatomy
): DiagPropCorridorResult {
  const N = aw * ah;
  const diagPropMask = new Uint8Array(N);
  const diagPropSide = new Uint8Array(N);
  const diagPropOverlayMask = new Uint8Array(N);

  const torsoSpanCols = torsoRightCol - torsoLeftCol;
  if (torsoSpanCols < Math.max(8, Math.round(aw * 0.12))) {
    return { diagPropMask, diagPropSide, diagPropOverlayMask, hasDiagPropOverlay: false };
  }

  const yScan0 = Math.max(2, headEndRow + 2);
  const yScan1 = Math.min(ah - 3, hipRow + Math.round(ah * 0.12));
  const xScan0 = Math.max(1, torsoLeftCol - Math.round(aw * 0.04));
  const xScan1 = Math.min(aw - 2, torsoRightCol + Math.round(aw * 0.04));
  if (yScan1 - yScan0 < 6 || xScan1 - xScan0 < 6) {
    return { diagPropMask, diagPropSide, diagPropOverlayMask, hasDiagPropOverlay: false };
  }

  const maxStripCells = Math.max(2, Math.round(0.075 * aw));
  const sampleSrcGradL = (gx: number, gy: number): number => {
    const sx = Math.max(1, Math.min(srcW - 2, Math.round(((gx + 0.5) * srcW) / aw)));
    const sy = Math.max(1, Math.min(srcH - 2, Math.round(((gy + 0.5) * srcH) / ah)));
    let bestG = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const px = Math.max(1, Math.min(srcW - 2, sx + dx));
        const py = Math.max(1, Math.min(srcH - 2, sy + dy));
        const oL = (py * srcW + (px - 1)) * 4;
        const oR = (py * srcW + (px + 1)) * 4;
        const oU = ((py - 1) * srcW + px) * 4;
        const oD = ((py + 1) * srcW + px) * 4;
        if (rgba[oL + 3] < 48 || rgba[oR + 3] < 48 || rgba[oU + 3] < 48 || rgba[oD + 3] < 48) continue;
        const lumL = 0.299 * rgba[oL] + 0.587 * rgba[oL + 1] + 0.114 * rgba[oL + 2];
        const lumR = 0.299 * rgba[oR] + 0.587 * rgba[oR + 1] + 0.114 * rgba[oR + 2];
        const lumU = 0.299 * rgba[oU] + 0.587 * rgba[oU + 1] + 0.114 * rgba[oU + 2];
        const lumD = 0.299 * rgba[oD] + 0.587 * rgba[oD + 1] + 0.114 * rgba[oD + 2];
        const g = Math.hypot((lumR - lumL) * 0.5, (lumD - lumU) * 0.5);
        if (g > bestG) bestG = g;
      }
    }
    return bestG;
  };

  interface RowRun {
    y: number;
    xL: number;
    xR: number;
    cx: number;
    width: number;
    highGrad: boolean;
  }

  const rowRuns: RowRun[] = [];
  for (let y = yScan0; y <= yScan1; y++) {
    const row = y * aw;
    // Estimate row torso median RGB/Lum from opaque cells in [torsoLeftCol .. torsoRightCol]
    const lums: number[] = [];
    for (let x = torsoLeftCol; x <= torsoRightCol; x++) {
      if (op[row + x]) lums.push(topoLum[row + x]);
    }
    if (lums.length < 6) continue;
    lums.sort((a, b) => a - b);
    const medLum = lums[lums.length >> 1];

    // Find a reference median color sample closest to medLum
    let refR = 0;
    let refG = 0;
    let refB = 0;
    let bestDiff = 1e9;
    for (let x = torsoLeftCol; x <= torsoRightCol; x++) {
      const idx = row + x;
      if (!op[idx]) continue;
      const d = Math.abs(topoLum[idx] - medLum);
      if (d < bestDiff) {
        bestDiff = d;
        refR = topoR[idx];
        refG = topoG[idx];
        refB = topoB[idx];
      }
    }

    let x = xScan0;
    while (x <= xScan1) {
      const idx = row + x;
      if (!op[idx]) {
        x++;
        continue;
      }
      const dLum = Math.abs(topoLum[idx] - medLum);
      const dCol =
        Math.abs(topoR[idx] - refR) +
        Math.abs(topoG[idx] - refG) +
        Math.abs(topoB[idx] - refB);
      if (dLum <= 22 && dCol <= 54) {
        x++;
        continue;
      }
      const xStart = x;
      while (x <= xScan1 && op[row + x]) {
        const i2 = row + x;
        const dL2 = Math.abs(topoLum[i2] - medLum);
        const dC2 =
          Math.abs(topoR[i2] - refR) +
          Math.abs(topoG[i2] - refG) +
          Math.abs(topoB[i2] - refB);
        if (dL2 <= 18 && dC2 <= 42) break;
        x++;
      }
      const xEnd = x - 1;
      const wRun = xEnd - xStart + 1;
      if (wRun >= 1 && wRun <= maxStripCells && xStart > 1 && xEnd < aw - 2) {
        const leftOk = op[row + xStart - 1] === 1 || op[row + xStart - 2] === 1;
        const rightOk = op[row + xEnd + 1] === 1 || op[row + xEnd + 2] === 1;
        if (leftOk && rightOk) {
          const gL = sampleSrcGradL(xStart, y);
          const gR = sampleSrcGradL(xEnd, y);
          const highGrad = Math.max(gL, gR) > 26 && Math.min(gL, gR) > 18;
          rowRuns.push({
            y,
            xL: xStart,
            xR: xEnd,
            cx: (xStart + xEnd) * 0.5,
            width: wRun,
            highGrad,
          });
        }
      }
    }
  }

  if (rowRuns.length < 6) {
    return { diagPropMask, diagPropSide, diagPropOverlayMask, hasDiagPropOverlay: false };
  }

  // Group diagonally contiguous runs across adjacent rows
  const visited = new Uint8Array(rowRuns.length);
  let hasDiagPropOverlay = false;
  const minCompRows = Math.max(6, Math.round(ah * 0.065));

  for (let i = 0; i < rowRuns.length; i++) {
    if (visited[i]) continue;
    const comp: RowRun[] = [];
    const stack = [i];
    visited[i] = 1;
    while (stack.length > 0) {
      const curIdx = stack.pop()!;
      const cur = rowRuns[curIdx];
      comp.push(cur);
      for (let j = 0; j < rowRuns.length; j++) {
        if (visited[j]) continue;
        const nxt = rowRuns[j];
        if (Math.abs(nxt.y - cur.y) <= 2 && nxt.xL <= cur.xR + 3 && nxt.xR >= cur.xL - 3) {
          visited[j] = 1;
          stack.push(j);
        }
      }
    }

    if (comp.length < minCompRows) continue;
    let minY = ah;
    let maxY = -1;
    let insideTorsoCount = 0;
    let highGradCount = 0;
    let widthSum = 0;
    let sy = 0;
    let sx = 0;
    let syy = 0;
    let sxy = 0;

    for (const r of comp) {
      if (r.y < minY) minY = r.y;
      if (r.y > maxY) maxY = r.y;
      if (r.cx >= torsoLeftCol + 1 && r.cx <= torsoRightCol - 1) insideTorsoCount++;
      if (r.highGrad) highGradCount++;
      widthSum += r.width;
      sy += r.y;
      sx += r.cx;
      syy += r.y * r.y;
      sxy += r.y * r.cx;
    }

    const rowSpan = maxY - minY + 1;
    const avgW = widthSum / comp.length;
    if (rowSpan < minCompRows || insideTorsoCount < 3 || avgW > maxStripCells) continue;
    if (highGradCount < Math.ceil(comp.length * 0.5)) continue;

    const denom = comp.length * syy - sy * sy;
    if (Math.abs(denom) < 1e-4) continue;
    const slope = (comp.length * sxy - sx * sy) / denom; // dx / dy
    const intercept = (sx - slope * sy) / comp.length;
    const absAngleDeg = (Math.atan(Math.abs(slope)) * 180) / Math.PI;
    if (absAngleDeg < 12 || absAngleDeg > 78) continue;

    let resSum = 0;
    for (const r of comp) {
      resSum += Math.abs(r.cx - (intercept + slope * r.y));
    }
    if (resSum / comp.length > Math.max(2.2, aw * 0.025)) continue;

    // Determine hand/arm side anchor (2 = left / hand_l, 3 = right / hand_r)
    const xTop = intercept + slope * minY;
    const xBot = intercept + slope * maxY;
    const dLeft = Math.min(
      Math.hypot(xTop / aw - anatomy.handLeftX, minY / ah - anatomy.handLeftY),
      Math.hypot(xBot / aw - anatomy.handLeftX, maxY / ah - anatomy.handLeftY)
    );
    const dRight = Math.min(
      Math.hypot(xTop / aw - anatomy.handRightX, minY / ah - anatomy.handRightY),
      Math.hypot(xBot / aw - anatomy.handRightX, maxY / ah - anatomy.handRightY)
    );
    const side = dLeft <= dRight ? 2 : 3;

    for (const r of comp) {
      const row = r.y * aw;
      const xl = Math.max(0, r.xL);
      const xr = Math.min(aw - 1, r.xR);
      for (let gx = xl; gx <= xr; gx++) {
        const idx = row + gx;
        diagPropMask[idx] = 1;
        diagPropSide[idx] = side;
        if (gx >= torsoLeftCol - 1 && gx <= torsoRightCol + 1) {
          diagPropOverlayMask[idx] = side;
          hasDiagPropOverlay = true;
        }
      }
      void centerCol;
    }
  }

  return { diagPropMask, diagPropSide, diagPropOverlayMask, hasDiagPropOverlay };
}

function packSubPatchesToMiniAtlas4Px(subPatches: SocketSubPatch[]): SocketMiniAtlas | undefined {
  if (subPatches.length === 0) return undefined;
  const EXTRUDE = 2;
  const GUTTER = 4;
  let atlasW = 0;
  let atlasH = 0;
  for (let i = 0; i < subPatches.length; i++) {
    const sp = subPatches[i];
    sp.atlasX = atlasW + GUTTER;
    sp.atlasY = GUTTER;
    atlasW += sp.w + GUTTER * 2;
    const cellH = sp.h + GUTTER * 2;
    if (cellH > atlasH) atlasH = cellH;
  }
  const atlasRgba = new Uint8ClampedArray(atlasW * atlasH * 4);
  for (let i = 0; i < subPatches.length; i++) {
    const sp = subPatches[i];
    const ax = sp.atlasX!;
    const ay = sp.atlasY!;
    const pw = sp.w;
    const ph = sp.h;
    const src = sp.rgba;
    for (let dy = -EXTRUDE; dy < ph + EXTRUDE; dy++) {
      const sy = dy < 0 ? 0 : dy >= ph ? ph - 1 : dy;
      const dstRow = (ay + dy) * atlasW;
      const srcRow = sy * pw;
      for (let dx = -EXTRUDE; dx < pw + EXTRUDE; dx++) {
        const sx = dx < 0 ? 0 : dx >= pw ? pw - 1 : dx;
        const so = (srcRow + sx) * 4;
        const a = src[so + 3];
        if (a === 0) continue;
        const doff = (dstRow + ax + dx) * 4;
        atlasRgba[doff] = src[so];
        atlasRgba[doff + 1] = src[so + 1];
        atlasRgba[doff + 2] = src[so + 2];
        atlasRgba[doff + 3] = a;
      }
    }
  }
  return { atlasRgba, atlasW, atlasH, gutterPx: GUTTER };
}

/**
 * Pure RGBA builder (runs identically in Node/Vitest, Web Worker & Browser!)
 * Takes filled character RGBA + detected anatomy and constructs the complete V3/V4
 * 21-bone zero-merge, zero-tear conforming skinned mesh + CoR pivots + socket mini-atlas!
 */
export function buildConformingSkinnedMeshRGBA(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  anatomy: DrawingAnatomy,
  options?: ConformingMeshBuildOptions
): ConformingSkinnedMesh | null {
  if (srcW < 16 || srcH < 16 || rgba.length < srcW * srcH * 4) return null;

  // Step 2 pre-pass (A012 + A013): Face Decomposition & Eye/Mouth Aux Atlas
  const facialProfile = buildFacialArchetypeProfileRGBA(
    rgba,
    rgba,
    srcW,
    srcH,
    anatomy,
    'humanoid',
    {
      isRobedHumanoid: anatomy.isRobedHumanoid,
      headBoneIdx: 2,
    }
  );
  const facePlan = planFaceTopologyForStage1(rgba, srcW, srcH, facialProfile, anatomy);
  const eyeInpaintRes = buildEyeInpaintAndFaceAuxAtlas(rgba, rgba, srcW, srcH, facialProfile);
  const isRobedHumanoid = Boolean(anatomy.isRobedHumanoid || facialProfile.isRobedHumanoid);

  // =========================================================================
  // 1. HIGH-RES 200px ALPHA-MIN TOPOLOGY + INK-WATERSHED BARRIER + DISTAL SLITS
  // =========================================================================
  const topoScale = Math.min(
    1,
    Math.max(200 / Math.max(srcW, srcH), srcH >= 180 ? 180 / srcH : 0)
  );
  const aw = Math.max(28, Math.round(srcW * topoScale));
  const ah = srcH >= 180 ? Math.max(180, Math.round(srcH * topoScale)) : Math.max(28, Math.round(srcH * topoScale));
  const N = aw * ah;
  const op = new Uint8Array(N);
  const topoLum = new Float32Array(N);
  const topoR = new Float32Array(N);
  const topoG = new Float32Array(N);
  const topoB = new Float32Array(N);
  const topoInkBarrier = new Uint8Array(N);

  let totalOpaqueTopo = 0;
  for (let gy = 0; gy < ah; gy++) {
    const y0 = Math.floor((gy * srcH) / ah);
    const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * srcH) / ah));
    for (let gx = 0; gx < aw; gx++) {
      const x0 = Math.floor((gx * srcW) / aw);
      const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * srcW) / aw));
      let lumSum = 0;
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let opCnt = 0;
      const blockW = x1 - x0;
      const blockH = y1 - y0;
      const blockPixels = blockW * blockH;

      // Symmetric 2px gap preservation: detect BOTH clear vertical columns AND clear horizontal rows!
      let hasClearCol = false;
      for (let x = x0; x < x1; x++) {
        let colOp = 0;
        for (let y = y0; y < y1; y++) {
          const oi = (y * srcW + x) * 4;
          if (rgba[oi + 3] > 42) {
            const r = rgba[oi];
            const g = rgba[oi + 1];
            const b = rgba[oi + 2];
            rSum += r;
            gSum += g;
            bSum += b;
            lumSum += 0.299 * r + 0.587 * g + 0.114 * b;
            opCnt++;
            colOp++;
          }
        }
        if (colOp === 0 && blockW >= 3) hasClearCol = true;
      }

      let hasClearRow = false;
      if (opCnt > 0 && blockH >= 3) {
        for (let y = y0; y < y1; y++) {
          let rowOp = 0;
          const rowOff = y * srcW;
          for (let x = x0; x < x1; x++) {
            if (rgba[(rowOff + x) * 4 + 3] > 42) rowOp++;
          }
          if (rowOp === 0) {
            hasClearRow = true;
            break;
          }
        }
      }

      const hasClearGap = hasClearCol || hasClearRow;
      const isOpaque =
        opCnt > 0 &&
        (!hasClearGap ||
          opCnt / blockPixels >= 0.42 ||
          rgba[(((y0 + y1) >> 1) * srcW + ((x0 + x1) >> 1)) * 4 + 3] > 42);

      if (isOpaque) {
        const idx = gy * aw + gx;
        op[idx] = 1;
        const inv = 1 / opCnt;
        topoLum[idx] = lumSum * inv;
        topoR[idx] = rSum * inv;
        topoG[idx] = gSum * inv;
        topoB[idx] = bSum * inv;
        totalOpaqueTopo++;
      }
    }
  }
  if (totalOpaqueTopo < 32) return null;

  // Compute symmetric 2D Ink-Watershed Contour Barrier (dark ink contours OR sharp H/V chromatic boundaries!)
  for (let y = 1; y < ah - 1; y++) {
    const row = y * aw;
    for (let x = 1; x < aw - 1; x++) {
      const idx = row + x;
      if (!op[idx]) continue;
      const lum = topoLum[idx];
      let localMaxLum = lum;
      let opNb = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= ah) continue;
        const nRow = ny * aw;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= aw) continue;
          const ni = nRow + nx;
          if (!op[ni]) continue;
          opNb++;
          if (topoLum[ni] > localMaxLum) localMaxLum = topoLum[ni];
        }
      }
      const isDarkContour = opNb >= 8 && lum < 122 && localMaxLum - lum >= 42;

      let colorEdge = 0;
      // Horizontal chromatic/luminance edge (left/right symmetric)
      if (op[idx - 1] && op[idx + 1]) {
        const dL =
          Math.abs(topoR[idx] - topoR[idx - 1]) +
          Math.abs(topoG[idx] - topoG[idx - 1]) +
          Math.abs(topoB[idx] - topoB[idx - 1]);
        const dR =
          Math.abs(topoR[idx] - topoR[idx + 1]) +
          Math.abs(topoG[idx] - topoG[idx + 1]) +
          Math.abs(topoB[idx] - topoB[idx + 1]);
        colorEdge = Math.max(dL, dR);
        if (x >= 2 && x < aw - 2 && op[idx - 2] && op[idx + 2]) {
          const dWideH =
            Math.abs(topoR[idx + 2] - topoR[idx - 2]) +
            Math.abs(topoG[idx + 2] - topoG[idx - 2]) +
            Math.abs(topoB[idx + 2] - topoB[idx - 2]);
          const satL =
            Math.max(topoR[idx - 2], topoG[idx - 2], topoB[idx - 2]) -
            Math.min(topoR[idx - 2], topoG[idx - 2], topoB[idx - 2]);
          const satR =
            Math.max(topoR[idx + 2], topoG[idx + 2], topoB[idx + 2]) -
            Math.min(topoR[idx + 2], topoG[idx + 2], topoB[idx + 2]);
          if (dWideH > 110 && Math.max(satL, satR) > 32) {
            colorEdge = Math.max(colorEdge, dWideH * 0.92);
          }
        }
      }
      // Vertical chromatic/luminance edge (up/down symmetric, e.g. folded horizontal arm against chest!)
      if (op[idx - aw] && op[idx + aw]) {
        const dU =
          Math.abs(topoR[idx] - topoR[idx - aw]) +
          Math.abs(topoG[idx] - topoG[idx - aw]) +
          Math.abs(topoB[idx] - topoB[idx - aw]);
        const dD =
          Math.abs(topoR[idx] - topoR[idx + aw]) +
          Math.abs(topoG[idx] - topoG[idx + aw]) +
          Math.abs(topoB[idx] - topoB[idx + aw]);
        colorEdge = Math.max(colorEdge, dU, dD);
        if (y >= 2 && y < ah - 2 && op[idx - 2 * aw] && op[idx + 2 * aw]) {
          const dWideV =
            Math.abs(topoR[idx + 2 * aw] - topoR[idx - 2 * aw]) +
            Math.abs(topoG[idx + 2 * aw] - topoG[idx - 2 * aw]) +
            Math.abs(topoB[idx + 2 * aw] - topoB[idx - 2 * aw]);
          const satU =
            Math.max(topoR[idx - 2 * aw], topoG[idx - 2 * aw], topoB[idx - 2 * aw]) -
            Math.min(topoR[idx - 2 * aw], topoG[idx - 2 * aw], topoB[idx - 2 * aw]);
          const satD =
            Math.max(topoR[idx + 2 * aw], topoG[idx + 2 * aw], topoB[idx + 2 * aw]) -
            Math.min(topoR[idx + 2 * aw], topoG[idx + 2 * aw], topoB[idx + 2 * aw]);
          if (dWideV > 110 && Math.max(satU, satD) > 32) {
            colorEdge = Math.max(colorEdge, dWideV * 0.92);
          }
        }
      }

      if (isDarkContour) {
        topoInkBarrier[idx] = 2;
      } else if (colorEdge > 105) {
        topoInkBarrier[idx] = 1;
      }
    }
  }

  // Exterior air BFS
  const ext = new Uint8Array(N);
  const q = new Int32Array(N);
  let qh = 0;
  let qt = 0;
  const seedExt = (idx: number) => {
    if (!op[idx] && !ext[idx]) {
      ext[idx] = 1;
      q[qt++] = idx;
    }
  };
  for (let x = 0; x < aw; x++) {
    seedExt(x);
    seedExt((ah - 1) * aw + x);
  }
  for (let y = 1; y < ah - 1; y++) {
    seedExt(y * aw);
    seedExt(y * aw + aw - 1);
  }
  while (qh < qt) {
    const c = q[qh++];
    const cx = c % aw;
    const cy = (c - cx) / aw;
    if (cx > 0 && !op[c - 1] && !ext[c - 1]) { ext[c - 1] = 1; q[qt++] = c - 1; }
    if (cx + 1 < aw && !op[c + 1] && !ext[c + 1]) { ext[c + 1] = 1; q[qt++] = c + 1; }
    if (cy > 0 && !op[c - aw] && !ext[c - aw]) { ext[c - aw] = 1; q[qt++] = c - aw; }
    if (cy + 1 < ah && !op[c + aw] && !ext[c + aw]) { ext[c + aw] = 1; q[qt++] = c + aw; }
  }

  // Blocked topological slit walls on the (aw, ah) grid (zero-width Jordan cuts — NO pixels erased!)
  const slitRight = new Uint8Array(N);
  const slitDown = new Uint8Array(N);
  const slitTouch = new Uint8Array(N);
  const severedLoops: DistalSlitCut[] = [];

  const holeVis = new Uint8Array(N);
  const centerCol = Math.round(anatomy.centerX * (aw - 1));
  const headEndRow = Math.round(anatomy.headEndV * (ah - 1));
  const hipRow = Math.round(anatomy.hipV * (ah - 1));
  const minHolePixels = Math.max(5, Math.round((aw * ah) / 1400));

  for (let i = 0; i < N; i++) {
    if (op[i] || ext[i] || holeVis[i]) continue;
    let hqh = 0;
    let hqt = 0;
    holeVis[i] = 1;
    q[hqt++] = i;
    let minX = aw;
    let maxX = 0;
    let minY = ah;
    let maxY = 0;
    const holePixels: number[] = [];

    while (hqh < hqt) {
      const c = q[hqh++];
      holePixels.push(c);
      const cx = c % aw;
      const cy = (c - cx) / aw;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      if (cx > 0 && !op[c - 1] && !ext[c - 1] && !holeVis[c - 1]) { holeVis[c - 1] = 1; q[hqt++] = c - 1; }
      if (cx + 1 < aw && !op[c + 1] && !ext[c + 1] && !holeVis[c + 1]) { holeVis[c + 1] = 1; q[hqt++] = c + 1; }
      if (cy > 0 && !op[c - aw] && !ext[c - aw] && !holeVis[c - aw]) { holeVis[c - aw] = 1; q[hqt++] = c - aw; }
      if (cy + 1 < ah && !op[c + aw] && !ext[c + aw] && !holeVis[c + aw]) { holeVis[c + aw] = 1; q[hqt++] = c + aw; }
    }

    if (holePixels.length < minHolePixels) continue;
    if (minY < Math.max(2, headEndRow - Math.round(ah * 0.025))) continue;

    const holeCx = (minX + maxX) * 0.5;
    const side: 'left' | 'right' | 'center' =
      holeCx < centerCol - aw * 0.06
        ? 'left'
        : holeCx > centerCol + aw * 0.06
          ? 'right'
          : 'center';

    const rowInnerX = new Int32Array(ah).fill(-1);
    let wallLumSum = 0;
    let wallLumCnt = 0;
    for (let k = 0; k < holePixels.length; k++) {
      const hp = holePixels[k];
      const hx = hp % aw;
      const hy = (hp - hx) / aw;
      if (side === 'left') {
        if (rowInnerX[hy] === -1 || hx > rowInnerX[hy]) rowInnerX[hy] = hx;
      } else if (side === 'right') {
        if (rowInnerX[hy] === -1 || hx < rowInnerX[hy]) rowInnerX[hy] = hx;
      }
    }
    let sxSum = 0;
    let sySum = 0;
    let sxySum = 0;
    let syySum = 0;
    let sCnt = 0;
    let bottomInnerX = side === 'left' ? maxX : side === 'right' ? minX : Math.round((minX + maxX) * 0.5);
    for (let y = minY; y <= maxY; y++) {
      const ix = rowInnerX[y];
      if (ix < 0) continue;
      sxSum += ix;
      sySum += y;
      sxySum += ix * y;
      syySum += y * y;
      sCnt++;
      if (y >= maxY - Math.max(2, Math.round(ah * 0.02))) bottomInnerX = ix;
      const wallX = side === 'left' ? Math.min(aw - 1, ix + 1) : Math.max(0, ix - 1);
      if (op[y * aw + wallX]) {
        wallLumSum += topoLum[y * aw + wallX];
        wallLumCnt++;
      }
    }
    const wallLum = wallLumCnt > 0 ? wallLumSum / wallLumCnt : 60;
    let wallSlope = 0;
    if (sCnt >= 3) {
      const denom = sCnt * syySum - sySum * sySum;
      if (Math.abs(denom) > 1e-3) {
        const rawSlope = (sCnt * sxySum - sxSum * sySum) / denom;
        wallSlope =
          side === 'left'
            ? Math.max(-0.12, Math.min(0.42, rawSlope))
            : side === 'right'
              ? Math.max(-0.42, Math.min(0.12, rawSlope))
              : 0;
      }
    }
    const expectedTorsoCol = (y: number): number => {
      const dy = Math.max(0, y - maxY);
      const base = side === 'left' ? bottomInnerX + 1 : side === 'right' ? bottomInnerX - 1 : bottomInnerX;
      return Math.max(1, Math.min(aw - 2, base + wallSlope * dy));
    };

    const distCut = new Float32Array(N).fill(1e9);
    const parentCut = new Int32Array(N).fill(-1);
    const inVis = new Uint8Array(N);
    const heap = new BinaryMinHeap();
    const pushPq = (idx: number, cost: number, par: number) => {
      if (cost >= distCut[idx]) return;
      distCut[idx] = cost;
      parentCut[idx] = par;
      heap.push(idx, cost);
    };

    const cornerBand = Math.max(2, Math.round(ah * 0.025));
    for (let k = 0; k < holePixels.length; k++) {
      const hp = holePixels[k];
      const hx = hp % aw;
      const hy = (hp - hx) / aw;
      if (hy < maxY - cornerBand) continue;
      if (side === 'left' && hx < bottomInnerX - cornerBand) continue;
      if (side === 'right' && hx > bottomInnerX + cornerBand) continue;
      const candidates = [
        hy + 1 < ah ? hp + aw : -1,
        side === 'left' && hx + 1 < aw ? hp + 1 : -1,
        side === 'right' && hx > 0 ? hp - 1 : -1,
      ];
      for (const ni of candidates) {
        if (ni >= 0 && op[ni]) {
          const nx = ni % aw;
          const ny = (ni - nx) / aw;
          const startDev = Math.abs(nx - expectedTorsoCol(ny));
          pushPq(ni, startDev * 2.5, -2);
        }
      }
    }
    if (heap.size === 0) {
      for (let k = 0; k < holePixels.length; k++) {
        const hp = holePixels[k];
        const hy = Math.floor(hp / aw);
        if (hy < maxY - cornerBand) continue;
        if (hy + 1 < ah && op[hp + aw]) pushPq(hp + aw, 0, -2);
      }
    }

    let hitAir = -1;
    const maxCutCost = Math.max(64, ah * 1.5);
    const maxBridgeY = Math.min(ah - 1, maxY + Math.max(16, Math.round(ah * 0.28)));
    while (heap.size > 0) {
      const cur = heap.pop();
      if (inVis[cur]) continue;
      inVis[cur] = 1;
      const d = distCut[cur];
      if (d > maxCutCost) break;
      const cx = cur % aw;
      const cy = (cur - cx) / aw;

      if (cy >= ah - 1) {
        hitAir = cur;
        break;
      }
      if (cy > maxBridgeY) continue;

      const nCoords: [number, number][] = [
        [cx, cy + 1],
        [cx - 1, cy],
        [cx + 1, cy],
      ];
      for (let nk = 0; nk < nCoords.length; nk++) {
        const nx = nCoords[nk][0];
        const ny = nCoords[nk][1];
        if (nx < 0 || nx >= aw || ny < maxY - 1 || ny >= ah) continue;
        const ni = ny * aw + nx;
        if (ext[ni]) {
          if (ny >= maxY || (side === 'left' && nx < cx) || (side === 'right' && nx > cx)) {
            hitAir = cur;
            break;
          }
          continue;
        }
        if (!op[ni] || inVis[ni]) continue;

        const targetX = expectedTorsoCol(ny);
        let devPen = 0;
        if (side === 'left') {
          devPen = nx < targetX ? (targetX - nx) * 8.5 : Math.max(0, nx - targetX - 2) * 3.5;
        } else if (side === 'right') {
          devPen = nx > targetX ? (nx - targetX) * 8.5 : Math.max(0, targetX - 2 - nx) * 3.5;
        } else {
          devPen = Math.abs(nx - targetX) * 4.0;
        }

        const lumDiff = Math.abs(topoLum[ni] - wallLum) / 55;
        const limbNx = side === 'left' ? Math.max(0, nx - 1) : side === 'right' ? Math.min(aw - 1, nx + 1) : nx;
        const limbIdx = ny * aw + limbNx;
        const contrastBonus = op[limbIdx] ? Math.min(1.4, Math.abs(topoLum[ni] - topoLum[limbIdx]) / 85) : 0;
        const inkBonus = topoInkBarrier[ni] > 0 ? 0.55 : 0;
        const horizPen = ny === cy ? 1.2 : 0;
        const stepCost = Math.max(0.35, 2.0 + horizPen + devPen + lumDiff - contrastBonus - inkBonus);
        pushPq(ni, d + stepCost, cur);
      }
      if (hitAir !== -1) break;
    }

    if (hitAir !== -1) {
      const cutPath: number[] = [];
      let cur = hitAir;
      let guard = 0;
      while (cur >= 0 && guard++ < N) {
        cutPath.push(cur);
        const prev = parentCut[cur];
        cur = prev >= 0 ? prev : -1;
      }
      cutPath.reverse();

      for (let pi = 0; pi < cutPath.length; pi++) {
        const cIdx = cutPath[pi];
        const cx = cIdx % aw;
        const cy = (cIdx - cx) / aw;
        slitTouch[cIdx] = 1;
        if (side === 'left') {
          if (cx > 0) slitRight[cy * aw + (cx - 1)] = 1;
        } else {
          if (cx + 1 < aw) slitRight[cy * aw + cx] = 1;
        }
        if (pi > 0) {
          const pIdx = cutPath[pi - 1];
          const px = pIdx % aw;
          const py = (pIdx - px) / aw;
          if (py === cy && px !== cx) {
            if (side === 'left') {
              if (cx > px && cy > 0) slitDown[(cy - 1) * aw + px] = 1;
              if (cx < px) slitDown[cy * aw + cx] = 1;
            } else {
              if (cx < px && cy > 0) slitDown[(cy - 1) * aw + px] = 1;
              if (cx > px) slitDown[cy * aw + cx] = 1;
            }
          }
        }
      }

      severedLoops.push({
        holeMinU: Number((minX / aw).toFixed(3)),
        holeMaxU: Number((maxX / aw).toFixed(3)),
        holeMinV: Number((minY / ah).toFixed(3)),
        holeMaxV: Number((maxY / ah).toFixed(3)),
        cutPixels: cutPath.length,
        side,
      });
    }
  }

  // =========================================================================
  // 1B. V3/V4 INK-WATERSHED TOUCHING-LIMB AUTO-SLITTER (0px AIR-GAP SEPARATION!)
  // =========================================================================
  let inkWatershedCuts = 0;
  let effectiveBipedal = anatomy.bipedal;

  const canStepTopoRaw = (x0: number, y0: number, x1: number, y1: number): boolean => {
    if (x1 < 0 || x1 >= aw || y1 < 0 || y1 >= ah) return false;
    const i0 = y0 * aw + x0;
    const i1 = y1 * aw + x1;
    if (!op[i0] || !op[i1]) return false;
    if (x1 === x0 + 1 && slitRight[i0]) return false;
    if (x1 === x0 - 1 && slitRight[i1]) return false;
    if (y1 === y0 + 1 && slitDown[i0]) return false;
    if (y1 === y0 - 1 && slitDown[i1]) return false;
    return true;
  };

  let torsoSeedIdx = -1;
  const seedTargetY = Math.max(1, Math.min(ah - 2, Math.round(((anatomy.headEndV + anatomy.hipV) * 0.5) * (ah - 1))));
  for (let rad = 0; rad <= Math.max(aw, ah) && torsoSeedIdx < 0; rad++) {
    for (let dy = -rad; dy <= rad && torsoSeedIdx < 0; dy++) {
      const sy = seedTargetY + dy;
      if (sy < 0 || sy >= ah) continue;
      for (let dx = -rad; dx <= rad; dx++) {
        const sx = centerCol + dx;
        if (sx < 0 || sx >= aw) continue;
        if (op[sy * aw + sx]) {
          torsoSeedIdx = sy * aw + sx;
          break;
        }
      }
    }
  }

  const connVis = new Uint8Array(N);
  const connQ = new Int32Array(N);
  const countReachableFromTorso = (): number => {
    if (torsoSeedIdx < 0) return totalOpaqueTopo;
    connVis.fill(0);
    let h = 0;
    let t = 0;
    connVis[torsoSeedIdx] = 1;
    connQ[t++] = torsoSeedIdx;
    while (h < t) {
      const c = connQ[h++];
      const cx = c % aw;
      const cy = (c - cx) / aw;
      if (cx + 1 < aw && !connVis[c + 1] && canStepTopoRaw(cx, cy, cx + 1, cy)) {
        connVis[c + 1] = 1;
        connQ[t++] = c + 1;
      }
      if (cx > 0 && !connVis[c - 1] && canStepTopoRaw(cx, cy, cx - 1, cy)) {
        connVis[c - 1] = 1;
        connQ[t++] = c - 1;
      }
      if (cy + 1 < ah && !connVis[c + aw] && canStepTopoRaw(cx, cy, cx, cy + 1)) {
        connVis[c + aw] = 1;
        connQ[t++] = c + aw;
      }
      if (cy > 0 && !connVis[c - aw] && canStepTopoRaw(cx, cy, cx, cy - 1)) {
        connVis[c - aw] = 1;
        connQ[t++] = c - aw;
      }
    }
    return t;
  };
  const baselineReachable = countReachableFromTorso();

  /**
   * Viterbi Dynamic-Programming Continuous Contour Seam Solver (Zero Self-Read Overcut!):
   * Reconstructs `pathCol[r]` and `rawHit[r]` strictly from `cellSc` BEFORE emitting `out`,
   * bridging ONLY genuine 1-2px dashed pencil gaps bounded on BOTH sides by real barrier hits!
   */
  const solveViterbiSeam = (
    yStart: number,
    yEnd: number,
    xMin: number,
    xMax: number,
    scoreCell: (x: number, y: number) => number
  ): { cols: Int32Array; hitRows: number } => {
    const H = Math.max(0, yEnd - yStart + 1);
    const W = Math.max(0, xMax - xMin + 1);
    const out = new Int32Array(ah).fill(-1);
    if (H < 3 || W < 1) return { cols: out, hitRows: 0 };

    const cellSc = new Float32Array(H * W);
    const dp = new Float32Array(H * W).fill(-1e9);
    const parent = new Int16Array(H * W).fill(-1);
    let validRows = 0;

    for (let r = 0; r < H; r++) {
      const y = yStart + r;
      let rowHasBar = false;
      for (let c = 0; c < W; c++) {
        const s = scoreCell(xMin + c, y);
        cellSc[r * W + c] = s;
        if (s > 0) rowHasBar = true;
      }
      if (rowHasBar) validRows++;
    }
    if (validRows < 3) return { cols: out, hitRows: 0 };

    for (let c = 0; c < W; c++) {
      const s = cellSc[c];
      dp[c] = s > 0 ? s : -3.5;
    }
    for (let r = 1; r < H; r++) {
      const prevOff = (r - 1) * W;
      const curOff = r * W;
      for (let c = 0; c < W; c++) {
        const s = cellSc[curOff + c];
        const emit = s > 0 ? s : -4.0;
        let bestPrev = -1e9;
        let bestPc = c;
        const c0 = Math.max(0, c - 2);
        const c1 = Math.min(W - 1, c + 2);
        for (let pc = c0; pc <= c1; pc++) {
          const smoothPen = Math.abs(c - pc) * 2.4;
          const cand = dp[prevOff + pc] - smoothPen;
          if (cand > bestPrev) {
            bestPrev = cand;
            bestPc = pc;
          }
        }
        dp[curOff + c] = bestPrev + emit;
        parent[curOff + c] = bestPc;
      }
    }

    let bestEndC = 0;
    let bestTotal = -1e9;
    const lastOff = (H - 1) * W;
    for (let c = 0; c < W; c++) {
      if (dp[lastOff + c] > bestTotal) {
        bestTotal = dp[lastOff + c];
        bestEndC = c;
      }
    }
    if (bestTotal <= 0) return { cols: out, hitRows: 0 };

    // Pass 1: Backtrack purely against original `cellSc` (never reading `out`!)
    const pathCol = new Int32Array(H);
    const rawHit = new Uint8Array(H);
    let curC = bestEndC;
    let hitRows = 0;
    for (let r = H - 1; r >= 0; r--) {
      pathCol[r] = curC;
      if (cellSc[r * W + curC] > 0) {
        rawHit[r] = 1;
        hitRows++;
      }
      curC = Math.max(0, parent[r * W + curC]);
    }

    // Pass 2: Emit cuts ONLY at real ink/color barrier rows + 1..2px gaps bounded on BOTH sides by real hits!
    for (let r = 0; r < H; r++) {
      const gx = xMin + pathCol[r];
      const gy = yStart + r;
      if (rawHit[r]) {
        out[gy] = gx;
        continue;
      }
      if (!op[gy * aw + gx]) continue;
      const gap1 = r > 0 && r + 1 < H && rawHit[r - 1] === 1 && rawHit[r + 1] === 1;
      const gap2 =
        (r > 0 && r + 2 < H && rawHit[r - 1] === 1 && rawHit[r + 2] === 1) ||
        (r > 1 && r + 1 < H && rawHit[r - 2] === 1 && rawHit[r + 1] === 1);
      if (gap1 || gap2) {
        out[gy] = gx;
      }
    }
    return { cols: out, hitRows };
  };

  /**
   * Applies a vertical slit seam atomically with dual-axis (`slitRight` + `slitDown`) diagonal corner
   * sealing so 4-neighbor traversal CANNOT leak across diagonal steps, and rolls back if any limb detaches!
   */
  const applyVerticalSeamWithRollback = (
    yStart: number,
    yEnd: number,
    seamCols: Int32Array,
    shiftLeft: boolean
  ): number => {
    const appliedRight: number[] = [];
    const appliedDown: number[] = [];
    const appliedTouch: number[] = [];
    let prevWallCol = -1;
    let prevWallRow = -1;

    for (let y = yStart; y <= yEnd; y++) {
      const sx = seamCols[y];
      if (sx < 1 || sx >= aw - 1) {
        prevWallCol = -1;
        prevWallRow = -1;
        continue;
      }
      const xb = shiftLeft ? sx - 1 : sx;
      const rIdx = y * aw + xb;
      const tIdx = y * aw + sx;
      if (!slitRight[rIdx]) {
        slitRight[rIdx] = 1;
        appliedRight.push(rIdx);
      }
      if (!slitTouch[tIdx]) {
        slitTouch[tIdx] = 1;
        appliedTouch.push(tIdx);
      }
      // Dual-axis diagonal step isolation: seal horizontal jog between row y-1 (`prevWallCol`) and row y (`xb`)
      if (prevWallRow === y - 1 && prevWallCol >= 0 && prevWallCol !== xb && y > 0) {
        const cLo = Math.min(prevWallCol, xb) + 1;
        const cHi = Math.max(prevWallCol, xb);
        for (let col = cLo; col <= cHi; col++) {
          const dIdx = (y - 1) * aw + col;
          if (!slitDown[dIdx]) {
            slitDown[dIdx] = 1;
            appliedDown.push(dIdx);
          }
        }
      }
      prevWallCol = xb;
      prevWallRow = y;
    }

    if (appliedRight.length === 0) return 0;
    const afterReachable = countReachableFromTorso();
    const maxAllowedLoss = Math.max(4, Math.floor(baselineReachable * 0.025));
    if (baselineReachable - afterReachable > maxAllowedLoss) {
      for (const rIdx of appliedRight) slitRight[rIdx] = 0;
      for (const dIdx of appliedDown) slitDown[dIdx] = 0;
      for (const tIdx of appliedTouch) slitTouch[tIdx] = 0;
      return 0;
    }
    return appliedRight.length;
  };

  // A) Inner Thigh Touching-Leg Viterbi Ink-Watershed Seam (0px air-gap leg separation!)
  {
    const legStartY = Math.min(ah - 4, Math.round((anatomy.hipV + 0.04) * (ah - 1)));
    const legEndY = Math.min(ah - 2, Math.round((anatomy.groundV - 0.04) * (ah - 1)));
    const searchHalf = Math.max(4, Math.round(aw * 0.07));
    const x0 = Math.max(2, centerCol - searchHalf);
    const x1 = Math.min(aw - 3, centerCol + searchHalf);

    const rowHasAir = new Uint8Array(ah);
    let airRowCount = 0;
    for (let y = legStartY; y <= legEndY; y++) {
      for (let x = x0; x <= x1; x++) {
        if (!op[y * aw + x]) {
          rowHasAir[y] = 1;
          airRowCount++;
          break;
        }
      }
    }

    const legBandH = Math.max(1, legEndY - legStartY + 1);
    // Only slit 0px touching thighs when the leg zone lacks a genuine transparent crotch air gap;
    // characters with open space between short legs must NOT slice upward into solid torso/chest art!
    if (airRowCount < Math.max(3, Math.round(legBandH * 0.25))) {
      const { cols: thighSeamCols, hitRows } = solveViterbiSeam(legStartY, legEndY, x0, x1, (x, y) => {
        if (rowHasAir[y]) return 0;
        const idx = y * aw + x;
        if (!op[idx]) return 0;
        const bar = topoInkBarrier[idx];
        if (bar <= 0) return 0;
        const hasLeftFill = x - 3 >= 0 && op[y * aw + x - 3] && topoInkBarrier[y * aw + x - 3] < 2;
        const hasRightFill = x + 3 < aw && op[y * aw + x + 3] && topoInkBarrier[y * aw + x + 3] < 2;
        if (!hasLeftFill || !hasRightFill) return 0;
        return bar * 10 - Math.abs(x - centerCol) * 0.6;
      });

      if (hitRows >= Math.max(4, Math.round(legBandH * 0.30))) {
        const cuts = applyVerticalSeamWithRollback(legStartY, legEndY, thighSeamCols, false);
        if (cuts > 0) {
          effectiveBipedal = true;
          inkWatershedCuts += cuts;
        }
      }
    }
  }

  // B) Arm-Pressed-Against-Torso + Hand-to-Thigh Viterbi Ink-Watershed Seam
  {
    const armHugStartY = Math.min(
      hipRow - 2,
      Math.round((anatomy.headEndV + (anatomy.hipV - anatomy.headEndV) * 0.30) * (ah - 1))
    );
    const armHugEndY = Math.min(ah - 3, Math.round((anatomy.hipV + 0.14) * (ah - 1)));
    const torsoBandH = Math.max(1, hipRow - armHugStartY + 1);
    const minOff = Math.max(4, Math.round(aw * 0.11));
    const maxOff = Math.max(minOff + 4, Math.round(aw * 0.31));
    const minOuterSleeve = Math.max(4, Math.round(aw * 0.055));

    for (const side of ['left', 'right'] as const) {
      if (severedLoops.some((lp) => lp.side === side)) continue;
      const xMin = side === 'left' ? Math.max(minOuterSleeve + 1, centerCol - maxOff) : Math.min(aw - minOuterSleeve - 2, centerCol + minOff);
      const xMax = side === 'left' ? Math.max(xMin, centerCol - minOff) : Math.min(aw - minOuterSleeve - 2, centerCol + maxOff);
      if (xMax <= xMin) continue;

      const rowHitsAirEarly = new Uint8Array(ah);
      for (let y = armHugStartY; y <= armHugEndY; y++) {
        const row = y * aw;
        for (let step = 0; step <= minOff; step++) {
          const tx = side === 'left' ? centerCol - step : centerCol + step;
          if (tx >= 0 && tx < aw && !op[row + tx]) {
            rowHitsAirEarly[y] = 1;
            break;
          }
        }
      }

      const { cols: seamCols, hitRows } = solveViterbiSeam(armHugStartY, armHugEndY, xMin, xMax, (x, y) => {
        if (rowHitsAirEarly[y]) return 0;
        const row = y * aw;
        const idx = row + x;
        if (!op[idx]) return 0;
        const bar = topoInkBarrier[idx];
        if (bar <= 0) return 0;
        const outX = side === 'left' ? x - minOuterSleeve : x + minOuterSleeve;
        const inX = side === 'left' ? x + 3 : x - 3;
        if (outX < 0 || outX >= aw || inX < 0 || inX >= aw) return 0;
        if (!op[row + outX] || !op[row + inX]) return 0;
        const step = Math.abs(x - centerCol);
        return bar * 12 - Math.abs(step - aw * 0.18) * 0.35;
      });

      if (hitRows >= Math.max(4, Math.round(torsoBandH * 0.40))) {
        const cuts = applyVerticalSeamWithRollback(armHugStartY, armHugEndY, seamCols, side === 'left');
        inkWatershedCuts += cuts;
      }
    }
  }

  // C) Optional User-Drawn Scissors Slit Lines with Dual-Axis Diagonal Isolation & Connectivity Guard
  if (options?.customSlitLines && options.customSlitLines.length > 0) {
    for (const line of options.customSlitLines) {
      const gx0 = Math.max(1, Math.min(aw - 2, Math.round(line.x0 * (aw - 1))));
      const gy0 = Math.max(1, Math.min(ah - 2, Math.round(line.y0 * (ah - 1))));
      const gx1 = Math.max(1, Math.min(aw - 2, Math.round(line.x1 * (aw - 1))));
      const gy1 = Math.max(1, Math.min(ah - 2, Math.round(line.y1 * (ah - 1))));
      const steps = Math.max(1, Math.ceil(Math.hypot(gx1 - gx0, gy1 - gy0) * 2));
      const addedR: number[] = [];
      const addedD: number[] = [];
      const addedT: number[] = [];
      const isVerticalDominant = Math.abs(gy1 - gy0) >= Math.abs(gx1 - gx0);
      let prevCx = -1;
      let prevCy = -1;
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const cx = Math.max(1, Math.min(aw - 2, Math.round(gx0 + (gx1 - gx0) * t)));
        const cy = Math.max(1, Math.min(ah - 2, Math.round(gy0 + (gy1 - gy0) * t)));
        if (cx === prevCx && cy === prevCy) continue;
        const idx = cy * aw + cx;
        if (op[idx]) {
          if (isVerticalDominant) {
            if (!slitRight[idx]) { slitRight[idx] = 1; addedR.push(idx); }
            if (prevCy >= 0 && prevCx !== cx && prevCy !== cy) {
              const yTop = Math.min(prevCy, cy);
              for (let col = Math.min(prevCx, cx) + 1; col <= Math.max(prevCx, cx); col++) {
                const dIdx = yTop * aw + col;
                if (!slitDown[dIdx]) { slitDown[dIdx] = 1; addedD.push(dIdx); }
              }
            }
          } else {
            if (!slitDown[idx]) { slitDown[idx] = 1; addedD.push(idx); }
            if (prevCx >= 0 && prevCx !== cx && prevCy !== cy) {
              const xLeft = Math.min(prevCx, cx);
              for (let row = Math.min(prevCy, cy) + 1; row <= Math.max(prevCy, cy); row++) {
                const rIdx = row * aw + xLeft;
                if (!slitRight[rIdx]) { slitRight[rIdx] = 1; addedR.push(rIdx); }
              }
            }
          }
          if (!slitTouch[idx]) { slitTouch[idx] = 1; addedT.push(idx); }
        }
        prevCx = cx;
        prevCy = cy;
      }
      if (addedR.length + addedD.length > 0) {
        const afterR = countReachableFromTorso();
        const maxLoss = Math.max(4, Math.floor(baselineReachable * 0.03));
        if (baselineReachable - afterR > maxLoss) {
          for (const i of addedR) slitRight[i] = 0;
          for (const i of addedD) slitDown[i] = 0;
          for (const i of addedT) slitTouch[i] = 0;
        } else {
          inkWatershedCuts += addedR.length + addedD.length;
        }
      }
    }
  }

  const finalReachable = countReachableFromTorso();
  const disconnectedLimbIslands =
    baselineReachable - finalReachable > Math.max(8, Math.floor(baselineReachable * 0.04)) ? 1 : 0;

  const canStepTopo = canStepTopoRaw;

  // =========================================================================
  // 2. SLIT-AWARE + INK-WATERSHED 6-REGION SEGMENTATION (ZERO ALLOC DIAL QUEUE!)
  // =========================================================================
  const torsoY0 = Math.max(1, Math.round((anatomy.headEndV + (anatomy.hipV - anatomy.headEndV) * 0.2) * (ah - 1)));
  const torsoY1 = Math.min(ah - 2, Math.round((anatomy.hipV - 0.04) * (ah - 1)));
  const leftWalls: number[] = [];
  const rightWalls: number[] = [];
  for (let y = torsoY0; y <= torsoY1; y++) {
    let lx = centerCol;
    let gap = 0;
    for (let x = centerCol; x >= 0; x--) {
      if (op[y * aw + x]) {
        lx = x;
        gap = 0;
        if (x > 0 && slitRight[y * aw + x - 1]) break;
      } else {
        gap++;
        if (gap > Math.max(2, Math.round(aw * 0.025))) break;
      }
    }
    let rx = centerCol;
    gap = 0;
    for (let x = centerCol; x < aw; x++) {
      if (op[y * aw + x]) {
        rx = x;
        gap = 0;
        if (slitRight[y * aw + x]) break;
      } else {
        gap++;
        if (gap > Math.max(2, Math.round(aw * 0.025))) break;
      }
    }
    if (rx - lx >= 2) {
      leftWalls.push(lx);
      rightWalls.push(rx);
    }
  }
  leftWalls.sort((a, b) => a - b);
  rightWalls.sort((a, b) => a - b);
  const torsoLeftCol =
    leftWalls.length > 0
      ? Math.max(Math.round(aw * 0.18), Math.min(centerCol - Math.round(aw * 0.06), leftWalls[Math.floor(leftWalls.length * 0.7)]))
      : Math.round(Math.max(0.22, anatomy.shoulderLeftX) * (aw - 1));
  const torsoRightCol =
    rightWalls.length > 0
      ? Math.min(Math.round(aw * 0.82), Math.max(centerCol + Math.round(aw * 0.06), rightWalls[Math.floor(rightWalls.length * 0.3)]))
      : Math.round(Math.min(0.78, anatomy.shoulderRightX) * (aw - 1));

  const headCol = Math.round(anatomy.headCenterX * (aw - 1));
  const isBigChibiHead = anatomy.headEndV >= 0.42;
  const maxFaceHalfCols = isBigChibiHead
    ? Math.max(6, Math.round(aw * 0.44))
    : Math.max(
        6,
        Math.min(
          Math.round(aw * 0.34),
          Math.max(Math.round(aw * 0.24), Math.round((torsoRightCol - torsoLeftCol) * 0.72))
        )
      );
  let headMinCol = Math.max(0, headCol - maxFaceHalfCols);
  let headMaxCol = Math.min(aw - 1, headCol + maxFaceHalfCols);
  const hScanY0 = Math.max(0, Math.round((anatomy.headCenterY - 0.14) * (ah - 1)));
  const hScanY1 = Math.max(hScanY0 + 1, Math.min(headEndRow - 2, Math.round((anatomy.headCenterY + 0.06) * (ah - 1))));
  let measL = aw;
  let measR = -1;
  let maxUpperHeadSpan = 0;
  let seenSkullRow = false;
  let seenMinPostSkullSpan = aw;
  for (let y = hScanY0; y <= hScanY1; y++) {
    const row = y * aw;
    let rowHasCenter = false;
    for (let dx = -3; dx <= 3; dx++) {
      const cx = headCol + dx;
      if (cx >= 0 && cx < aw && op[row + cx]) {
        rowHasCenter = true;
        break;
      }
    }
    if (!rowHasCenter) {
      // An empty transparent air-gap row after skull rows separates the head from torso/shoulders!
      if (seenSkullRow) break;
      continue;
    }
    let lx = headCol;
    let gap = 0;
    const minLimit = Math.max(0, headCol - maxFaceHalfCols);
    for (let x = headCol; x >= minLimit; x--) {
      if (op[row + x]) {
        lx = x;
        gap = 0;
      } else {
        gap++;
        if (gap > 1) break;
      }
    }
    let rx = headCol;
    gap = 0;
    const maxLimit = Math.min(aw - 1, headCol + maxFaceHalfCols);
    for (let x = headCol; x <= maxLimit; x++) {
      if (op[row + x]) {
        rx = x;
        gap = 0;
      } else {
        gap++;
        if (gap > 1) break;
      }
    }
    const span = rx - lx + 1;
    // Stop scanning if contiguous width flares suddenly after narrowing (indicates neck -> shoulder bridge!)
    if (seenSkullRow && maxUpperHeadSpan >= 6 && seenMinPostSkullSpan < maxUpperHeadSpan * 0.85 && span > seenMinPostSkullSpan * 1.4) {
      break;
    }
    if (span >= 4) {
      seenSkullRow = true;
      if (span > maxUpperHeadSpan) {
        maxUpperHeadSpan = span;
        seenMinPostSkullSpan = span;
      } else if (span < seenMinPostSkullSpan) {
        seenMinPostSkullSpan = span;
      }
      if (lx < measL) measL = lx;
      if (rx > measR) measR = rx;
    }
  }
  if (measR > measL) {
    headMinCol = Math.max(0, measL - 2);
    headMaxCol = Math.min(aw - 1, measR + 2);
  }
  const upperHeadY = Math.max(2, Math.round(anatomy.headEndV * 0.62 * (ah - 1)));

  // Zero-allocation intrusive doubly-linked Dial's bucket queue (O(1) decrease-key, 0 JS arrays!)
  const region = new Int8Array(N).fill(-1);
  const rDist = new Int32Array(N).fill(1_000_000);
  const MAX_COST = 8192;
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

  const pushReg = (idx: number, regId: number, cost = 0) => {
    if (idx < 0 || idx >= N || cost < 0 || cost >= MAX_COST) return;
    if (cost < rDist[idx]) {
      rDist[idx] = cost;
      region[idx] = regId;
      insertDialBucket(idx, cost);
    }
  };
  const snapSeed = (nx: number, ny: number, regId: number) => {
    const gx = Math.max(0, Math.min(aw - 1, Math.round(nx * (aw - 1))));
    const gy = Math.max(0, Math.min(ah - 1, Math.round(ny * (ah - 1))));
    let best = gy * aw + gx;
    let bestD2 = op[best] ? 0 : Infinity;
    if (bestD2 > 0) {
      const rad = Math.max(4, Math.round(Math.min(aw, ah) * 0.1));
      for (let dy = -rad; dy <= rad; dy++) {
        const y = gy + dy;
        if (y < 0 || y >= ah) continue;
        for (let dx = -rad; dx <= rad; dx++) {
          const x = gx + dx;
          if (x < 0 || x >= aw) continue;
          const i = y * aw + x;
          if (!op[i]) continue;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestD2) {
            bestD2 = d2;
            best = i;
          }
        }
      }
    }
    pushReg(best, regId, 0);
  };
  const seedLine = (x0: number, y0: number, x1: number, y1: number, regId: number, steps = 5) => {
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      snapSeed(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, regId);
    }
  };

  const holeGuards = severedLoops
    .filter((lp) => lp.side === 'left' || lp.side === 'right')
    .map((lp) => ({
      side: lp.side,
      minX: Math.round(lp.holeMinU * aw),
      maxX: Math.round(lp.holeMaxU * aw),
      minY: Math.round(lp.holeMinV * ah),
      maxY: Math.round(lp.holeMaxV * ah),
    }));

  // 0: head, 1: torso, 2: arm_l, 3: arm_r, 4: leg_l, 5: leg_r
  seedLine(anatomy.headCenterX, Math.max(0.06, anatomy.headCenterY - 0.08), anatomy.headCenterX, anatomy.headCenterY + 0.04, 0, 4);
  seedLine(anatomy.centerX, Math.min(anatomy.hipV - 0.04, anatomy.neckY + 0.05), anatomy.centerX, anatomy.hipV - 0.03, 1, 5);
  for (const hg of holeGuards) {
    const yEnd = Math.min(ah - 1, hg.maxY, hipRow - 1);
    const padCol = Math.max(2, Math.round(aw * 0.02));
    for (let y = hg.minY; y <= yEnd; y++) {
      const startX = hg.side === 'left' ? hg.maxX : Math.max(0, hg.minX - padCol);
      const endX = hg.side === 'left' ? Math.min(aw - 1, hg.maxX + padCol) : hg.minX;
      for (let x = startX; x <= endX; x++) {
        const idx = y * aw + x;
        if (op[idx]) pushReg(idx, 1, 0);
      }
    }
  }

  const shoulderTopRow = Math.max(2, Math.round((anatomy.headEndV - 0.09) * (ah - 1)));
  let skirtStartRow = hipRow - 2;
  if (!effectiveBipedal) {
    const wStart = Math.min(hipRow - 2, Math.round((anatomy.shoulderY + 0.05) * (ah - 1)));
    const wEnd = Math.min(ah - 2, hipRow);
    let minW = aw + 1;
    for (let y = wStart; y <= wEnd; y++) {
      let lx = aw;
      let rx = -1;
      for (let x = 0; x < aw; x++) {
        if (op[y * aw + x]) {
          if (x < lx) lx = x;
          if (x > rx) rx = x;
        }
      }
      if (rx > lx && rx - lx < minW) {
        minW = rx - lx;
        skirtStartRow = y;
      }
    }
  }
  const armSeedMaxRow = effectiveBipedal
    ? Math.min(ah - 1, hipRow + 1)
    : Math.max(shoulderTopRow + 2, skirtStartRow);

  const armMarginCols = Math.max(2, Math.round(aw * 0.02));
  let seededAL = false;
  let seededAR = false;
  for (let y = shoulderTopRow; y <= armSeedMaxRow; y++) {
    for (let x = 0; x < aw; x++) {
      const idx = y * aw + x;
      if (!op[idx]) continue;
      // Protect cheeks & ears inside [headMinCol - 1 .. headMaxCol + 1] above headEndRow!
      if (y < headEndRow && x >= headMinCol - 1 && x <= headMaxCol + 1) continue;
      if (x <= torsoLeftCol - armMarginCols && (y >= headEndRow || x < headMinCol - 1)) {
        pushReg(idx, 2, 0);
        seededAL = true;
      } else if (x >= torsoRightCol + armMarginCols && (y >= headEndRow || x > headMaxCol + 1)) {
        pushReg(idx, 3, 0);
        seededAR = true;
      } else if (y < headEndRow && y >= Math.max(2, headEndRow - 2) && (x < headMinCol - 1 || x > headMaxCol + 1)) {
        pushReg(idx, 1, 0);
      }
    }
  }
  if (!seededAL) seedLine((torsoLeftCol / aw + anatomy.handLeftX) * 0.5, anatomy.shoulderY, anatomy.handLeftX, anatomy.handLeftY, 2, 4);
  if (!seededAR) seedLine((torsoRightCol / aw + anatomy.handRightX) * 0.5, anatomy.shoulderY, anatomy.handRightX, anatomy.handRightY, 3, 4);

  if (effectiveBipedal) {
    seedLine(
      Math.min(anatomy.centerX - 0.06, (anatomy.centerX - 0.08 + anatomy.footLeftX) * 0.5),
      Math.min(anatomy.groundV - 0.08, anatomy.hipV + 0.04),
      anatomy.footLeftX,
      Math.max(anatomy.hipV + 0.1, anatomy.groundV - 0.03),
      4,
      6
    );
    seedLine(
      Math.max(anatomy.centerX + 0.06, (anatomy.centerX + 0.08 + anatomy.footRightX) * 0.5),
      Math.min(anatomy.groundV - 0.08, anatomy.hipV + 0.04),
      anatomy.footRightX,
      Math.max(anatomy.hipV + 0.1, anatomy.groundV - 0.03),
      5,
      6
    );
  } else {
    seedLine(
      anatomy.centerX,
      anatomy.hipV,
      anatomy.centerX,
      Math.max(anatomy.hipV + 0.12, anatomy.groundV - 0.04),
      1,
      8
    );
  }

  const { diagPropMask, diagPropSide, diagPropOverlayMask, hasDiagPropOverlay } =
    detectDiagonalTorsoPropCorridor(
      rgba,
      srcW,
      srcH,
      op,
      topoLum,
      topoR,
      topoG,
      topoB,
      aw,
      ah,
      torsoLeftCol,
      torsoRightCol,
      centerCol,
      headEndRow,
      hipRow,
      anatomy
    );

  // Seed detected diagonal prop corridor directly into its hand/arm side (`2` or `3`)
  if (hasDiagPropOverlay) {
    for (let i = 0; i < N; i++) {
      if (diagPropMask[i] && diagPropSide[i] > 0) {
        pushReg(i, diagPropSide[i], 0);
      }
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
      if (rDist[cur] < c) continue;

      const lbl = region[cur];
      const cx = cur % aw;
      const cy = (cur - cx) / aw;

      const relax = (nx: number, ny: number) => {
        if (nx < 0 || nx >= aw || ny < 0 || ny >= ah) return;
        const nIdx = ny * aw + nx;
        const connected = canStepTopo(cx, cy, nx, ny);
        let stepCost = connected ? 2 : op[nIdx] ? 96 : 64;
        if (connected && topoInkBarrier[nIdx] > 0) {
          stepCost += topoInkBarrier[nIdx] === 2 ? 14 : 8;
        }
        if (connected && effectiveBipedal && ny > hipRow && ((lbl === 2 && nx < torsoLeftCol - armMarginCols) || (lbl === 3 && nx > torsoRightCol + armMarginCols))) {
          stepCost = 1;
        }
        if (!effectiveBipedal && ny >= skirtStartRow && (lbl === 2 || lbl === 3)) {
          stepCost += 64;
        }

        const inDiagCorridor = diagPropMask[nIdx] === 1;
        if (inDiagCorridor && lbl === 1) stepCost += 24;
        if (inDiagCorridor && lbl === diagPropSide[nIdx]) stepCost = 1;

        if (lbl === 0 && (ny > headEndRow + 1 || (ny >= upperHeadY && (nx < headMinCol - 1 || nx > headMaxCol + 1)))) stepCost += 24;
        if (lbl !== 0 && ny < headEndRow - 1 && ((lbl === 1 && ny < upperHeadY) || (nx >= headMinCol && nx <= headMaxCol))) stepCost += 24;
        if (lbl === 1 && (nx < torsoLeftCol - 1 || nx > torsoRightCol + 1) && (effectiveBipedal || ny < skirtStartRow)) stepCost += 20;
        if (lbl === 1 && effectiveBipedal && ny > hipRow + 2 && Math.abs(nx - centerCol) > Math.max(3, Math.round(aw * 0.03))) stepCost += 16;
        if (lbl === 2 && nx > torsoLeftCol + 1 && !inDiagCorridor) stepCost += 20;
        if (lbl === 3 && nx < torsoRightCol - 1 && !inDiagCorridor) stepCost += 20;
        for (let hgi = 0; hgi < holeGuards.length; hgi++) {
          const hg = holeGuards[hgi];
          if (ny >= hg.minY && ny <= Math.min(hipRow + 1, hg.maxY + 2)) {
            if (lbl === 2 && hg.side === 'left' && nx >= hg.maxX) stepCost += 72;
            if (lbl === 3 && hg.side === 'right' && nx <= hg.minX) stepCost += 72;
          }
        }
        if ((lbl === 4 || lbl === 5) && ny < hipRow - 1) stepCost += 14;
        if (lbl === 4 && nx > centerCol + 2) stepCost += 14;
        if (lbl === 5 && nx < centerCol - 2) stepCost += 14;

        const nd = c + stepCost;
        if (nd < rDist[nIdx] && nd < MAX_COST) {
          rDist[nIdx] = nd;
          region[nIdx] = lbl;
          insertDialBucket(nIdx, nd);
        }
      };
      relax(cx - 1, cy);
      relax(cx + 1, cy);
      relax(cx, cy - 1);
      relax(cx, cy + 1);
    }
  }

  // Fallback region assignment for any remote unlabeled opaque pixel beyond MAX_COST
  for (let i = 0; i < N; i++) {
    if (op[i] && region[i] < 0) {
      const gx = i % aw;
      const gy = (i - gx) / aw;
      if (gy <= headEndRow) region[i] = 0;
      else if (effectiveBipedal && gy > hipRow) region[i] = gx < centerCol ? 4 : 5;
      else if (gx < torsoLeftCol) region[i] = 2;
      else if (gx > torsoRightCol) region[i] = 3;
      else region[i] = 1;
    }
  }

  // =========================================================================
  // 3. EUCLIDEAN DISTANCE TRANSFORM + V3/V4 21-BONE BROADCAST SKELETON
  // =========================================================================
  const edt = new Float32Array(N);
  const INF = 1e6;
  for (let i = 0; i < N; i++) {
    edt[i] = op[i] ? INF : 0;
  }
  for (let y = 0; y < ah; y++) {
    for (let x = 0; x < aw; x++) {
      const i = y * aw + x;
      if (!op[i]) continue;
      if (x === 0 || y === 0 || x === aw - 1 || y === ah - 1) {
        edt[i] = 1;
      } else {
        let d = edt[i];
        d = Math.min(d, edt[i - 1] + 1);
        d = Math.min(d, edt[i - aw] + 1);
        d = Math.min(d, edt[i - aw - 1] + 1.414);
        d = Math.min(d, edt[i - aw + 1] + 1.414);
        edt[i] = d;
      }
    }
  }
  for (let y = ah - 1; y >= 0; y--) {
    for (let x = aw - 1; x >= 0; x--) {
      const i = y * aw + x;
      if (!op[i]) continue;
      let d = edt[i];
      if (x + 1 < aw) d = Math.min(d, edt[i + 1] + 1);
      if (y + 1 < ah) d = Math.min(d, edt[i + aw] + 1);
      if (x + 1 < aw && y + 1 < ah) d = Math.min(d, edt[i + aw + 1] + 1.414);
      if (x > 0 && y + 1 < ah) d = Math.min(d, edt[i + aw - 1] + 1.414);
      edt[i] = d;
    }
  }

  const extractArmBones = (
    regId: 2 | 3,
    isLeft: boolean
  ): {
    shoulder: Vec2;
    elbow: Vec2;
    wrist: Vec2;
    hand: Vec2;
    hasRigidProp: boolean;
    propDistThreshold: number;
    distFromSh: Float32Array;
  } => {
    const seamCol = isLeft ? torsoLeftCol : torsoRightCol;
    const shYs: number[] = [];
    const shSeeds: number[] = [];
    const shMaxY = Math.round((anatomy.headEndV + (anatomy.hipV - anatomy.headEndV) * 0.55) * (ah - 1));
    for (let y = 0; y < ah; y++) {
      for (let x = 0; x < aw; x++) {
        const i = y * aw + x;
        if (!op[i] || region[i] !== regId) continue;
        const touchesTorso =
          (x > 0 && region[i - 1] === 1 && canStepTopo(x, y, x - 1, y)) ||
          (x + 1 < aw && region[i + 1] === 1 && canStepTopo(x, y, x + 1, y));
        if (touchesTorso && y <= shMaxY) {
          shYs.push(y);
          shSeeds.push(i);
        }
      }
    }
    shYs.sort((a, b) => a - b);
    const shY = shYs.length > 0 ? shYs[Math.floor(shYs.length * 0.42)] : Math.round(anatomy.shoulderY * (ah - 1));
    const shoulder: Vec2 = {
      x: seamCol / Math.max(1, aw - 1),
      y: shY / Math.max(1, ah - 1),
    };

    const distFromSh = new Float32Array(N).fill(-1);
    let bqh = 0;
    let bqt = 0;
    if (shSeeds.length > 0) {
      for (const si of shSeeds) {
        distFromSh[si] = 0;
        q[bqt++] = si;
      }
    } else {
      const sx = Math.max(0, Math.min(aw - 1, Math.round(shoulder.x * (aw - 1))));
      const sy = Math.max(0, Math.min(ah - 1, shY));
      const si = sy * aw + sx;
      distFromSh[si] = 0;
      q[bqt++] = si;
    }

    let farthestIdx = q[0] ?? 0;
    let maxDist = 0;
    while (bqh < bqt) {
      const cur = q[bqh++];
      const d = distFromSh[cur];
      if (d > maxDist) {
        maxDist = d;
        farthestIdx = cur;
      }
      const cx = cur % aw;
      const cy = (cur - cx) / aw;
      const step = (nx: number, ny: number) => {
        if (!canStepTopo(cx, cy, nx, ny)) return;
        const ni = ny * aw + nx;
        if (region[ni] !== regId || distFromSh[ni] >= 0) return;
        distFromSh[ni] = d + 1;
        q[bqt++] = ni;
      };
      step(cx - 1, cy);
      step(cx + 1, cy);
      step(cx, cy - 1);
      step(cx, cy + 1);
    }

    const medialCost = new Float32Array(N).fill(1e9);
    const parent = new Int32Array(N).fill(-1);
    const mVis = new Uint8Array(N);
    const mHeap = new BinaryMinHeap();
    const pushM = (idx: number, cost: number, par: number) => {
      if (cost >= medialCost[idx]) return;
      medialCost[idx] = cost;
      parent[idx] = par;
      mHeap.push(idx, cost);
    };

    let bestShSeed = q[0] ?? 0;
    let bestShScore = -1e9;
    const seedList = shSeeds.length > 0 ? shSeeds : [bestShSeed];
    for (const si of seedList) {
      const sy = Math.floor(si / aw);
      const sc = edt[si] * 2.0 - Math.abs(sy - shY) * 0.45;
      if (sc > bestShScore) {
        bestShScore = sc;
        bestShSeed = si;
      }
    }
    pushM(bestShSeed, 0, -1);

    while (mHeap.size > 0) {
      const cur = mHeap.pop();
      if (mVis[cur]) continue;
      mVis[cur] = 1;
      if (cur === farthestIdx) break;
      const d = medialCost[cur];
      const cx = cur % aw;
      const cy = (cur - cx) / aw;
      const relaxM = (nx: number, ny: number, baseLen: number) => {
        if (nx < 0 || nx >= aw || ny < 0 || ny >= ah) return;
        const ni = ny * aw + nx;
        if (region[ni] !== regId || mVis[ni]) return;
        if (baseLen === 1) {
          if (!canStepTopo(cx, cy, nx, ny)) return;
        } else {
          if (!((canStepTopo(cx, cy, nx, cy) && canStepTopo(nx, cy, nx, ny)) ||
                (canStepTopo(cx, cy, cx, ny) && canStepTopo(cx, ny, nx, ny)))) return;
        }
        const wStep = baseLen * (1.0 + 5.5 / (edt[ni] + 0.45));
        pushM(ni, d + wStep, cur);
      };
      relaxM(cx - 1, cy, 1);
      relaxM(cx + 1, cy, 1);
      relaxM(cx, cy - 1, 1);
      relaxM(cx, cy + 1, 1);
      relaxM(cx - 1, cy - 1, 1.414);
      relaxM(cx + 1, cy - 1, 1.414);
      relaxM(cx - 1, cy + 1, 1.414);
      relaxM(cx + 1, cy + 1, 1.414);
    }

    const revPath: number[] = [];
    let pCur = farthestIdx;
    let guard = 0;
    while (pCur >= 0 && guard++ < N) {
      revPath.push(pCur);
      pCur = parent[pCur];
    }
    const path = revPath.reverse();

    if (path.length < 4) {
      const fallbackEnd: Vec2 = isLeft
        ? { x: anatomy.handLeftX, y: anatomy.handLeftY }
        : { x: anatomy.handRightX, y: anatomy.handRightY };
      const el = { x: (shoulder.x + fallbackEnd.x) * 0.5, y: (shoulder.y + fallbackEnd.y) * 0.5 };
      const wr = { x: el.x + (fallbackEnd.x - el.x) * 0.78, y: el.y + (fallbackEnd.y - el.y) * 0.78 };
      return {
        shoulder,
        elbow: el,
        wrist: wr,
        hand: fallbackEnd,
        hasRigidProp: false,
        propDistThreshold: 1e9,
        distFromSh,
      };
    }

    const pathPoints: Vec2[] = path.map((idx) => {
      const px = idx % aw;
      const py = (idx - px) / aw;
      return { x: px / Math.max(1, aw - 1), y: py / Math.max(1, ah - 1) };
    });

    const pathWidths = path.map((idx) => {
      const px = idx % aw;
      const py = (idx - px) / aw;
      let lx = px;
      while (lx > 0 && op[py * aw + lx - 1] && region[py * aw + lx - 1] === regId) lx--;
      let rx = px;
      while (rx + 1 < aw && op[py * aw + rx + 1] && region[py * aw + rx + 1] === regId) rx++;
      return Math.max(edt[idx] * 2, rx - lx + 1);
    });

    let handPathIdx = path.length - 1;
    let hasRigidProp = false;
    let propDistThreshold = 1e9;

    const tipPt = pathPoints[path.length - 1];
    const tipDistFromSh = Math.hypot(tipPt.x - shoulder.x, tipPt.y - shoulder.y);
    const hasExtendedPropReach =
      tipPt.y > anatomy.hipV + 0.12 ||
      tipPt.y < shoulder.y - 0.06 ||
      tipDistFromSh > 0.34;
    const minHandWidthPx = Math.max(5, Math.round(aw * 0.055));
    const minTailSteps = Math.max(6, Math.round(ah * 0.06));
    if (hasExtendedPropReach && path.length >= Math.max(16, Math.round(ah * 0.16))) {
      const s0 = Math.floor(path.length * 0.28);
      const s1 = Math.floor(path.length * 0.78);
      let bestHandIdx = -1;
      let bestScore = 0;
      for (let k = s0; k <= s1; k++) {
        const vNorm = pathPoints[k].y;
        if (vNorm < anatomy.headCenterY || vNorm > anatomy.hipV + 0.1) continue;
        const handW = pathWidths[k];
        const tailStart = Math.min(path.length - 1, k + Math.max(3, Math.round(ah * 0.03)));
        let tailWSum = 0;
        let tailCnt = 0;
        for (let t = tailStart; t < path.length; t++) {
          tailWSum += pathWidths[t];
          tailCnt++;
        }
        const tailAvgW = tailCnt > 0 ? tailWSum / tailCnt : handW;
        if (tailCnt >= minTailSteps && handW >= minHandWidthPx && tailAvgW <= handW * 0.54) {
          const score = (handW / Math.max(1, tailAvgW)) * tailCnt;
          if (score > bestScore) {
            bestScore = score;
            bestHandIdx = k;
          }
        }
      }
      if (bestHandIdx >= 0) {
        handPathIdx = bestHandIdx;
        hasRigidProp = true;
        propDistThreshold = distFromSh[path[bestHandIdx]];
      }
    }

    const hand = { ...pathPoints[handPathIdx] };
    const chordX = hand.x - shoulder.x;
    const chordY = hand.y - shoulder.y;
    const chordLen = Math.hypot(chordX, chordY) || 0.001;
    let bestElbowIdx = Math.round(handPathIdx * 0.48);
    let bestElbowScore = -1e9;
    const e0 = Math.max(1, Math.floor(handPathIdx * 0.2));
    const e1 = Math.min(handPathIdx - 1, Math.ceil(handPathIdx * 0.68));
    for (let k = e0; k <= e1; k++) {
      const pt = pathPoints[k];
      const perp = Math.abs((pt.x - shoulder.x) * chordY - (pt.y - shoulder.y) * chordX) / chordLen;
      const outward = isLeft ? shoulder.x - pt.x : pt.x - shoulder.x;
      const midBias = 1 - Math.abs(k / Math.max(1, handPathIdx) - 0.46) * 0.35;
      const score = (perp + Math.max(0, outward) * 1.15) * midBias;
      if (score > bestElbowScore) {
        bestElbowScore = score;
        bestElbowIdx = k;
      }
    }

    const elbowIdx = bestElbowScore > chordLen * 0.1 ? bestElbowIdx : Math.round(handPathIdx * 0.48);
    const elbow: Vec2 = { ...pathPoints[elbowIdx] };
    const wristIdx = Math.min(
      handPathIdx,
      Math.max(elbowIdx + 1, Math.round(elbowIdx + (handPathIdx - elbowIdx) * 0.78))
    );
    const wrist: Vec2 =
      wristIdx < handPathIdx
        ? { ...pathPoints[wristIdx] }
        : {
            x: elbow.x + (hand.x - elbow.x) * 0.8,
            y: elbow.y + (hand.y - elbow.y) * 0.8,
          };

    return {
      shoulder,
      elbow,
      wrist,
      hand,
      hasRigidProp,
      propDistThreshold,
      distFromSh,
    };
  };

  // Extract V3/V4 leg + TRUE silhouette-aware foot direction (`footDir: +1 | -1`) for Heel, Ball & Toe!
  const extractLegBones = (regId: 4 | 5, isLeft: boolean): FootRigLandmarks => {
    const hipBand0 = Math.max(0, Math.round((anatomy.hipV - 0.02) * (ah - 1)));
    const hipBand1 = Math.min(ah - 1, Math.round((anatomy.hipV + 0.09) * (ah - 1)));
    let hxSum = 0;
    let hxCnt = 0;
    let maxY = 0;
    let minY = ah;
    for (let y = 0; y < ah; y++) {
      for (let x = 0; x < aw; x++) {
        const i = y * aw + x;
        if (!op[i] || region[i] !== regId) continue;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (y >= hipBand0 && y <= hipBand1) {
          hxSum += x;
          hxCnt++;
        }
      }
    }
    const hipX =
      hxCnt > 1
        ? hxSum / hxCnt / Math.max(1, aw - 1)
        : isLeft
          ? Math.max(0.25, anatomy.centerX - 0.08)
          : Math.min(0.75, anatomy.centerX + 0.08);
    const hip: Vec2 = { x: hipX, y: anatomy.hipV };
    const soleY = maxY > minY ? maxY / Math.max(1, ah - 1) : anatomy.groundV;
    const legH = Math.max(0.08, soleY - hip.y);

    const ankSearch0 = Math.max(minY, Math.round((hip.y + legH * 0.72) * (ah - 1)));
    const ankSearch1 = Math.min(maxY, Math.round((hip.y + legH * 0.90) * (ah - 1)));
    let bestAnkleRow = Math.round((hip.y + legH * 0.85) * (ah - 1));
    let bestAnkleW = aw + 1;
    const rowCenters: Array<{ mid: number; w: number }> = [];
    for (let y = ankSearch0; y <= ankSearch1; y++) {
      let lx = aw;
      let rx = -1;
      for (let x = 0; x < aw; x++) {
        if (op[y * aw + x] && region[y * aw + x] === regId) {
          if (x < lx) lx = x;
          if (x > rx) rx = x;
        }
      }
      if (rx >= lx) {
        const wRow = rx - lx + 1;
        rowCenters.push({ mid: (lx + rx) * 0.5, w: wRow });
        if (wRow < bestAnkleW) {
          bestAnkleW = wRow;
          bestAnkleRow = y;
        }
      }
    }
    let ankXSum = 0;
    let ankXCnt = 0;
    for (let k = 0; k < rowCenters.length; k++) {
      if (rowCenters[k].w <= bestAnkleW + 2) {
        ankXSum += rowCenters[k].mid;
        ankXCnt++;
      }
    }
    const ankleV = Math.max(hip.y + legH * 0.78, Math.min(soleY - legH * 0.10, bestAnkleRow / Math.max(1, ah - 1)));
    const ankleX =
      ankXCnt > 0
        ? ankXSum / ankXCnt / Math.max(1, aw - 1)
        : isLeft
          ? anatomy.footLeftX
          : anatomy.footRightX;
    const ankle: Vec2 = { x: ankleX, y: ankleV };

    let shoeMinX = aw;
    let shoeMaxX = -1;
    const shoeRow0 = Math.max(0, Math.round(ankleV * (ah - 1)));
    for (let y = shoeRow0; y <= Math.min(ah - 1, maxY); y++) {
      for (let x = 0; x < aw; x++) {
        if (op[y * aw + x] && region[y * aw + x] === regId) {
          if (x < shoeMinX) shoeMinX = x;
          if (x > shoeMaxX) shoeMaxX = x;
        }
      }
    }
    const shoeMinU = shoeMaxX >= shoeMinX ? shoeMinX / Math.max(1, aw - 1) : isLeft ? ankleX - 0.05 : ankleX - 0.03;
    const shoeMaxU = shoeMaxX >= shoeMinX ? shoeMaxX / Math.max(1, aw - 1) : isLeft ? ankleX + 0.03 : ankleX + 0.05;
    const leftReach = Math.max(0, ankleX - shoeMinU);
    const rightReach = Math.max(0, shoeMaxU - ankleX);
    // True shoe orientation: -1 when shoe extends predominantly leftward (outward left foot), +1 when rightward
    const footDir: 1 | -1 = leftReach > rightReach * 1.15 && leftReach > 0.015 ? -1 : 1;
    const footMinSpan = Math.max(0.035, legH * 0.16);

    let heelX: number;
    let ballX: number;
    let toeX: number;
    if (footDir > 0) {
      heelX = Math.min(ankleX - footMinSpan * 0.35, shoeMinU + (shoeMaxU - shoeMinU) * 0.15);
      toeX = Math.max(ankleX + footMinSpan * 0.95, shoeMaxU);
      ballX = ankleX + (toeX - ankleX) * 0.58;
      heelX = Math.max(0.005, Math.min(0.985, heelX));
      toeX = Math.max(heelX + 0.012, Math.min(0.995, toeX));
      ballX = Math.max(heelX + 0.004, Math.min(toeX - 0.004, ballX));
    } else {
      heelX = Math.max(ankleX + footMinSpan * 0.35, shoeMaxU - (shoeMaxU - shoeMinU) * 0.15);
      toeX = Math.min(ankleX - footMinSpan * 0.95, shoeMinU);
      ballX = ankleX + (toeX - ankleX) * 0.58;
      heelX = Math.max(0.015, Math.min(0.995, heelX));
      toeX = Math.max(0.005, Math.min(heelX - 0.012, toeX));
      ballX = Math.max(toeX + 0.004, Math.min(heelX - 0.004, ballX));
    }

    const heel: Vec2 = { x: heelX, y: soleY };
    const ball: Vec2 = { x: ballX, y: soleY };
    const toe: Vec2 = { x: toeX, y: soleY };

    const kneeV = (hip.y + ankle.y) * 0.5;
    const ky = Math.max(0, Math.min(ah - 1, Math.round(kneeV * (ah - 1))));
    let kxSum = 0;
    let kxCnt = 0;
    for (let x = 0; x < aw; x++) {
      if (op[ky * aw + x] && region[ky * aw + x] === regId) {
        kxSum += x;
        kxCnt++;
      }
    }
    const lineKneeX = (hip.x + ankle.x) * 0.5;
    const rawKneeX = kxCnt > 0 ? kxSum / kxCnt / Math.max(1, aw - 1) : lineKneeX;
    // Keep straight drawn legs collinear along the hip-to-ankle line instead of drifting sideways on 1-2px discretization
    const straightSnapTol = Math.max(0.035, legH * 0.11);
    const kneeX =
      Math.abs(rawKneeX - lineKneeX) <= straightSnapTol
        ? lineKneeX
        : lineKneeX + Math.max(-legH * 0.16, Math.min(legH * 0.16, rawKneeX - lineKneeX));
    const knee: Vec2 = {
      x: kneeX,
      y: kneeV,
    };

    return { hip, knee, ankle, heel, ball, toe, soleY };
  };

  const armL = extractArmBones(2, true);
  const armR = extractArmBones(3, false);
  const legL = extractLegBones(4, true);
  const legR = extractLegBones(5, false);

  const spineH = Math.max(0.06, anatomy.hipV - anatomy.headEndV);
  const pelvisEndV = anatomy.hipV - spineH * 0.28;
  const lumbarV = anatomy.hipV - spineH * 0.56;
  const chestTopV = anatomy.headEndV + spineH * 0.08;

  let pelvisStartPt: Vec2 = { x: anatomy.centerX, y: anatomy.hipV };
  let neckEndPt: Vec2 = { x: anatomy.neckX, y: anatomy.headEndV };
  let headEndPt: Vec2 = { x: anatomy.headCenterX, y: Math.max(0.03, anatomy.headCenterY - 0.12) };

  if (options?.jointOverrides) {
    const ov = normalizeCanonicalJointOverrides(options.jointOverrides);
    const clampPt = (p: Vec2): Vec2 => ({
      x: Math.max(0.02, Math.min(0.98, p.x)),
      y: Math.max(0.02, Math.min(0.98, p.y)),
    });
    if (ov.pelvis) pelvisStartPt = clampPt(ov.pelvis);
    if (ov.neck) neckEndPt = clampPt(ov.neck);
    if (ov.head) headEndPt = clampPt(ov.head);

    const prevWrL = { ...armL.wrist };
    if (ov.shoulder_l) armL.shoulder = clampPt(ov.shoulder_l);
    if (ov.wrist_l) {
      armL.wrist = clampPt(ov.wrist_l);
      armL.hand = clampPt({
        x: armL.hand.x + (armL.wrist.x - prevWrL.x),
        y: armL.hand.y + (armL.wrist.y - prevWrL.y),
      });
    }
    if (ov.elbow_l) {
      armL.elbow = clampPt(ov.elbow_l);
    } else if (ov.shoulder_l || ov.wrist_l) {
      armL.elbow = clampPt({
        x: (armL.shoulder.x + armL.wrist.x) * 0.5,
        y: (armL.shoulder.y + armL.wrist.y) * 0.5,
      });
    }

    const prevWrR = { ...armR.wrist };
    if (ov.shoulder_r) armR.shoulder = clampPt(ov.shoulder_r);
    if (ov.wrist_r) {
      armR.wrist = clampPt(ov.wrist_r);
      armR.hand = clampPt({
        x: armR.hand.x + (armR.wrist.x - prevWrR.x),
        y: armR.hand.y + (armR.wrist.y - prevWrR.y),
      });
    }
    if (ov.elbow_r) {
      armR.elbow = clampPt(ov.elbow_r);
    } else if (ov.shoulder_r || ov.wrist_r) {
      armR.elbow = clampPt({
        x: (armR.shoulder.x + armR.wrist.x) * 0.5,
        y: (armR.shoulder.y + armR.wrist.y) * 0.5,
      });
    }

    const prevAnkL = { ...legL.ankle };
    if (ov.hip_l) legL.hip = clampPt(ov.hip_l);
    if (ov.ankle_l) {
      legL.ankle = clampPt(ov.ankle_l);
      const dx = legL.ankle.x - prevAnkL.x;
      const dy = legL.ankle.y - prevAnkL.y;
      legL.heel = clampPt({ x: legL.heel.x + dx, y: legL.heel.y + dy });
      legL.ball = clampPt({ x: legL.ball.x + dx, y: legL.ball.y + dy });
      legL.toe = clampPt({ x: legL.toe.x + dx, y: legL.toe.y + dy });
      legL.soleY = Math.max(0.05, Math.min(0.99, legL.soleY + dy));
    }
    if (ov.knee_l) {
      legL.knee = clampPt(ov.knee_l);
    } else if (ov.hip_l || ov.ankle_l) {
      legL.knee = clampPt({
        x: (legL.hip.x + legL.ankle.x) * 0.5,
        y: (legL.hip.y + legL.ankle.y) * 0.5,
      });
    }

    const prevAnkR = { ...legR.ankle };
    if (ov.hip_r) legR.hip = clampPt(ov.hip_r);
    if (ov.ankle_r) {
      legR.ankle = clampPt(ov.ankle_r);
      const dx = legR.ankle.x - prevAnkR.x;
      const dy = legR.ankle.y - prevAnkR.y;
      legR.heel = clampPt({ x: legR.heel.x + dx, y: legR.heel.y + dy });
      legR.ball = clampPt({ x: legR.ball.x + dx, y: legR.ball.y + dy });
      legR.toe = clampPt({ x: legR.toe.x + dx, y: legR.toe.y + dy });
      legR.soleY = Math.max(0.05, Math.min(0.99, legR.soleY + dy));
    }
    if (ov.knee_r) {
      legR.knee = clampPt(ov.knee_r);
    } else if (ov.hip_r || ov.ankle_r) {
      legR.knee = clampPt({
        x: (legR.hip.x + legR.ankle.x) * 0.5,
        y: (legR.hip.y + legR.ankle.y) * 0.5,
      });
    }
  }

  const bones: RestBoneSpec[] = [
    { id: 'pelvis', index: 0, parent: -1, start: pelvisStartPt, end: { x: pelvisStartPt.x, y: pelvisEndV } },
    { id: 'chest', index: 1, parent: 11, start: { x: pelvisStartPt.x, y: lumbarV }, end: { x: neckEndPt.x, y: chestTopV } },
    { id: 'head', index: 2, parent: 12, start: neckEndPt, end: headEndPt },
    { id: 'arm_l_upper', index: 3, parent: 13, start: armL.shoulder, end: armL.elbow },
    { id: 'arm_l_lower', index: 4, parent: 3, start: armL.elbow, end: armL.wrist },
    { id: 'arm_r_upper', index: 5, parent: 15, start: armR.shoulder, end: armR.elbow },
    { id: 'arm_r_lower', index: 6, parent: 5, start: armR.elbow, end: armR.wrist },
    { id: 'leg_l_upper', index: 7, parent: 0, start: legL.hip, end: legL.knee },
    { id: 'leg_l_lower', index: 8, parent: 7, start: legL.knee, end: legL.ankle },
    { id: 'leg_r_upper', index: 9, parent: 0, start: legR.hip, end: legR.knee },
    { id: 'leg_r_lower', index: 10, parent: 9, start: legR.knee, end: legR.ankle },
    { id: 'lumbar', index: 11, parent: 0, start: { x: anatomy.centerX, y: pelvisEndV }, end: { x: anatomy.centerX, y: lumbarV } },
    { id: 'neck', index: 12, parent: 1, start: { x: neckEndPt.x, y: chestTopV }, end: neckEndPt },
    { id: 'clavicle_l', index: 13, parent: 1, start: { x: anatomy.centerX, y: chestTopV }, end: armL.shoulder },
    { id: 'hand_l', index: 14, parent: 4, start: armL.wrist, end: armL.hand },
    { id: 'clavicle_r', index: 15, parent: 1, start: { x: anatomy.centerX, y: chestTopV }, end: armR.shoulder },
    { id: 'hand_r', index: 16, parent: 6, start: armR.wrist, end: armR.hand },
    { id: 'foot_l', index: 17, parent: 8, start: legL.ankle, end: { x: legL.ball.x, y: legL.soleY - 0.008 } },
    { id: 'toe_l', index: 18, parent: 17, start: { x: legL.ball.x, y: legL.soleY - 0.008 }, end: legL.toe },
    { id: 'foot_r', index: 19, parent: 10, start: legR.ankle, end: { x: legR.ball.x, y: legR.soleY - 0.008 } },
    { id: 'toe_r', index: 20, parent: 19, start: { x: legR.ball.x, y: legR.soleY - 0.008 }, end: legR.toe },
  ];

  // =========================================================================
  // 4. WATER-TIGHT MANIFOLD MESH (UNIFIED WELD POOL + STEINER FAN SPLITTING!)
  // =========================================================================
  const uLines = buildJointAlignedAxisLines(
    Math.max(18, Math.min(26, Math.round((srcW / Math.max(srcW, srcH)) * 28))),
    [
      armL.shoulder.x,
      armL.elbow.x,
      armL.wrist.x,
      armR.shoulder.x,
      armR.elbow.x,
      armR.wrist.x,
      legL.knee.x,
      legL.ankle.x,
      legR.knee.x,
      legR.ankle.x,
    ],
    40,
    0.018
  );
  const vLines = buildJointAlignedAxisLines(
    Math.max(20, Math.min(28, Math.round((srcH / Math.max(srcW, srcH)) * 30))),
    [
      anatomy.headEndV,
      lumbarV,
      anatomy.hipV,
      armL.elbow.y,
      armR.elbow.y,
      legL.knee.y,
      legR.knee.y,
      legL.ankle.y,
      legR.ankle.y,
    ],
    46,
    0.017
  );

  const meshCols = uLines.length - 1;
  const meshRows = vLines.length - 1;
  const totalCells = meshCols * meshRows;

  const allowedCrossPair = (r1: number, r2: number, cellV: number): boolean => {
    if (r1 === r2) return true;
    const lo = Math.min(r1, r2);
    const hi = Math.max(r1, r2);
    if (lo === 0 && hi === 1) return true;
    if (lo === 1 && (hi === 4 || hi === 5)) return true;
    if (lo === 4 && hi === 5) return cellV <= anatomy.hipV + 0.024;
    if (lo === 1 && (hi === 2 || hi === 3)) {
      const side = hi === 2 ? 'left' : 'right';
      for (const loop of severedLoops) {
        if (loop.side === side && cellV >= loop.holeMinV + (loop.holeMaxV - loop.holeMinV) * 0.42) {
          return false;
        }
      }
      if (cellV >= anatomy.headEndV + spineH * 0.48) {
        return false;
      }
      return true;
    }
    return false;
  };

  // =========================================================================
  // 4A. STAGE 1 CONFORMING CDT + STAGE 2 UNIFIED BARRIER BBW (FAZ 1 CANONICAL)
  // =========================================================================
  const cdt = buildStage1ConformingCdt({
    rgba,
    width: srcW,
    height: srcH,
    facePlan,
    facialProfile,
    creaseJointPairs: CREASE_JOINT_PAIRS,
  });

  const aspect = srcW / Math.max(1, srcH);
  const distToSeg = (u: number, v: number, a: Vec2, b: Vec2): { dist: number; t: number } => {
    const ax = a.x * aspect;
    const ay = a.y;
    const bx = b.x * aspect;
    const by = b.y;
    const px = u * aspect;
    const py = v;
    const dx = bx - ax;
    const dy = by - ay;
    const lenSq = dx * dx + dy * dy;
    const t = lenSq > 1e-6 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq)) : 0;
    const qx = ax + dx * t;
    const qy = ay + dy * t;
    return { dist: Math.hypot(px - qx, py - qy), t };
  };
  const torsoHalfU = Math.max(0.06, ((torsoRightCol - torsoLeftCol) / Math.max(1, aw - 1)) * 0.5);
  const unitAxisAspect = (a: Vec2, b: Vec2, c: Vec2): { x: number; y: number } => {
    const dx = ((b.x - a.x) + (c.x - b.x)) * aspect;
    const dy = (b.y - a.y) + (c.y - b.y);
    const len = Math.hypot(dx, dy);
    return len > 1e-5 ? { x: dx / len, y: dy / len } : { x: 0, y: 1 };
  };
  const bulgeJoints = [
    { center: armL.elbow, axis: unitAxisAspect(armL.shoulder, armL.elbow, armL.wrist), rad: 0.068, maxBulge: 0.016, reg: 2, boneA: 3, boneB: 4 },
    { center: armR.elbow, axis: unitAxisAspect(armR.shoulder, armR.elbow, armR.wrist), rad: 0.068, maxBulge: 0.016, reg: 3, boneA: 5, boneB: 6 },
    { center: armL.shoulder, axis: unitAxisAspect(bones[13].start, armL.shoulder, armL.elbow), rad: 0.056, maxBulge: 0.014, reg: 2, boneA: 13, boneB: 3 },
    { center: armR.shoulder, axis: unitAxisAspect(bones[15].start, armR.shoulder, armR.elbow), rad: 0.056, maxBulge: 0.014, reg: 3, boneA: 15, boneB: 5 },
    { center: legL.hip, axis: unitAxisAspect(bones[0].start, legL.hip, legL.knee), rad: 0.064, maxBulge: 0, reg: 4, boneA: 0, boneB: 7 },
    { center: legR.hip, axis: unitAxisAspect(bones[0].start, legR.hip, legR.knee), rad: 0.064, maxBulge: 0, reg: 5, boneA: 0, boneB: 9 },
    { center: neckEndPt, axis: unitAxisAspect(bones[12].start, neckEndPt, headEndPt), rad: 0.048, maxBulge: 0.010, reg: 0, boneA: 12, boneB: 2 },
  ];

  const isArmLBone = (b: number) => b === 3 || b === 4 || b === 14;
  const isArmRBone = (b: number) => b === 5 || b === 6 || b === 16;
  const isLegLBone = (b: number) => b === 7 || b === 8 || b === 17 || b === 18;
  const isLegRBone = (b: number) => b === 9 || b === 10 || b === 19 || b === 20;
  const isLimbChainBone = (b: number) => isArmLBone(b) || isArmRBone(b) || isLegLBone(b) || isLegRBone(b);
  const isTorsoCoreBone = (b: number) => b === 0 || b === 1 || b === 2 || b === 11 || b === 12 || b === 13 || b === 15;
  const isCreaseJointPair = (ba: number, bb: number): boolean => {
    for (let k = 0; k < CREASE_JOINT_PAIRS.length; k++) {
      const p = CREASE_JOINT_PAIRS[k][0];
      const c = CREASE_JOINT_PAIRS[k][1];
      if ((ba === p && bb === c) || (ba === c && bb === p)) return true;
    }
    return false;
  };
  const isConnectedBonePair = (ba: number, bb: number): boolean => {
    if (ba === bb) return true;
    const pA = bones[ba]?.parent ?? -1;
    const pB = bones[bb]?.parent ?? -1;
    if (pA === bb || pB === ba) return true;
    if (pA >= 0 && pA === pB) return true;
    if (pA >= 0 && bones[pA]?.parent === bb) return true;
    if (pB >= 0 && bones[pB]?.parent === ba) return true;
    return false;
  };
  const getSharedJointPivot = (rawA: number, rawB: number): Vec2 | null => {
    const lo = Math.min(rawA, rawB);
    const hi = Math.max(rawA, rawB);
    if (lo === hi) return bones[lo].start;
    if ((isArmLBone(lo) && isTorsoCoreBone(hi)) || (isArmLBone(hi) && isTorsoCoreBone(lo))) {
      return bones[3].start;
    }
    if ((isArmRBone(lo) && isTorsoCoreBone(hi)) || (isArmRBone(hi) && isTorsoCoreBone(lo))) {
      return bones[5].start;
    }
    if ((isLegLBone(lo) && isTorsoCoreBone(hi)) || (isLegLBone(hi) && isTorsoCoreBone(lo))) {
      return bones[7].start;
    }
    if ((isLegRBone(lo) && isTorsoCoreBone(hi)) || (isLegRBone(hi) && isTorsoCoreBone(lo))) {
      return bones[9].start;
    }
    if (bones[lo].parent === hi) return bones[lo].start;
    if (bones[hi].parent === lo) return bones[hi].start;
    const pLo = bones[lo].parent;
    const pHi = bones[hi].parent;
    if (pLo >= 0 && bones[pLo].parent === hi) return bones[lo].start;
    if (pHi >= 0 && bones[pHi].parent === lo) return bones[hi].start;
    return {
      x: (bones[lo].start.x + bones[hi].start.x) * 0.5,
      y: (bones[lo].start.y + bones[hi].start.y) * 0.5,
    };
  };

  if (cdt.vertexCount >= 4 && cdt.triangles.length >= 6) {
    const rawVCount = cdt.vertexCount;
    const cdtTriCount = Math.floor(cdt.triangles.length / 3);
    const hb = facePlan.headBoundsUV;
    const footDirL: 1 | -1 = legL.toe.x < legL.heel.x ? -1 : 1;
    const footDirR: 1 | -1 = legR.toe.x < legR.heel.x ? -1 : 1;

    const fallbackRegByUV = (u: number, v: number): number => {
      if (
        v <= anatomy.headEndV + 0.01 &&
        u >= Math.min(headMinCol / Math.max(1, aw - 1), hb.minU) - 0.03 &&
        u <= Math.max(headMaxCol / Math.max(1, aw - 1), hb.maxU) + 0.03
      ) {
        return 0;
      }
      if (effectiveBipedal && v > anatomy.hipV) return u < anatomy.centerX ? 4 : 5;
      const tLeftU = torsoLeftCol / Math.max(1, aw - 1);
      const tRightU = torsoRightCol / Math.max(1, aw - 1);
      if (u < tLeftU) return 2;
      if (u > tRightU) return 3;
      return 1;
    };

    const sampleTopoRegionAtUV = (u: number, v: number, allowHeadShortcut = false): number => {
      if (
        allowHeadShortcut &&
        facialProfile.isTransparentLineart &&
        u >= hb.minU - 0.005 &&
        u <= hb.maxU + 0.005 &&
        v >= hb.minV - 0.005 &&
        v <= hb.maxV + 0.005
      ) {
        return 0;
      }
      const gx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
      const gy = Math.max(0, Math.min(ah - 1, Math.round(v * (ah - 1))));
      const cIdx = gy * aw + gx;
      if (diagPropOverlayMask[cIdx] > 0) return diagPropOverlayMask[cIdx];
      if (op[cIdx] && region[cIdx] >= 0) return region[cIdx];

      let bestR = -1;
      let bestD2 = Infinity;
      for (let rad = 1; rad <= 5 && bestR < 0; rad++) {
        for (let dy = -rad; dy <= rad; dy++) {
          const ny = gy + dy;
          if (ny < 0 || ny >= ah) continue;
          for (let dx = -rad; dx <= rad; dx++) {
            const nx = gx + dx;
            if (nx < 0 || nx >= aw) continue;
            const ni = ny * aw + nx;
            if (op[ni] && region[ni] >= 0) {
              const d2 = dx * dx + dy * dy;
              if (d2 < bestD2) {
                bestD2 = d2;
                bestR = region[ni];
              }
            }
          }
        }
      }
      return bestR >= 0 ? bestR : fallbackRegByUV(u, v);
    };

    const sampleDiagPropAtUV = (u: number, v: number): number => {
      if (!hasDiagPropOverlay) return 0;
      const gx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
      const gy = Math.max(0, Math.min(ah - 1, Math.round(v * (ah - 1))));
      return diagPropOverlayMask[gy * aw + gx];
    };

    const rawVertReg = new Int8Array(rawVCount);
    const rawVertDiagTag = new Uint8Array(rawVCount);
    for (let vi = 0; vi < rawVCount; vi++) {
      const u = cdt.restUV[vi * 2];
      const v = cdt.restUV[vi * 2 + 1];
      const fRole = cdt.faceMetaUint16[vi * 2 + 1] as FacePartRole;
      const hasHeadMeta =
        cdt.faceMetaUint16[vi * 2] > 0 ||
        fRole === 1 ||
        fRole === 2 ||
        fRole === 3 ||
        fRole === 4 ||
        fRole === 6 ||
        fRole === 7;
      rawVertDiagTag[vi] = sampleDiagPropAtUV(u, v);
      if (rawVertDiagTag[vi] > 0) {
        rawVertReg[vi] = rawVertDiagTag[vi];
      } else if (hasHeadMeta && v <= Math.max(anatomy.headEndV + 0.04, hb.maxV + 0.02)) {
        rawVertReg[vi] = 0;
      } else {
        rawVertReg[vi] = sampleTopoRegionAtUV(u, v, true);
      }
    }

    const triReg = new Uint8Array(cdtTriCount);
    const triIsDiagProp = new Uint8Array(cdtTriCount);
    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      const a = cdt.triangles[base];
      const b = cdt.triangles[base + 1];
      const c = cdt.triangles[base + 2];
      if (cdt.isZeroAreaSlit[t] === 1 || cdt.triangleRole[t] === 3 || cdt.triangleRole[t] === 5) {
        triReg[t] = 0;
        continue;
      }
      const cu = (cdt.restUV[a * 2] + cdt.restUV[b * 2] + cdt.restUV[c * 2]) / 3;
      const cv = (cdt.restUV[a * 2 + 1] + cdt.restUV[b * 2 + 1] + cdt.restUV[c * 2 + 1]) / 3;
      const dTag = sampleDiagPropAtUV(cu, cv);
      if (dTag > 0) {
        triIsDiagProp[t] = dTag;
        triReg[t] = dTag;
        continue;
      }
      const fRole = cdt.triangleRole[t] as FacePartRole;
      if (fRole === 1 || fRole === 2 || fRole === 4 || fRole === 6 || fRole === 7) {
        triReg[t] = 0;
      } else {
        triReg[t] = sampleTopoRegionAtUV(cu, cv, true);
      }
    }

    // Topological Slit Unzipping & Diagonal Prop Separation on CDT vertices
    // Separates touching limbs along non-joint slits (`4<->5` below hipV, `1<->2/3` below armpit,
    // `severedLoops`, `customSlitLines`, and `diagPropOverlay`), while keeping joint seams welded!
    const slitTwinVertSet = new Uint8Array(rawVCount);
    for (let i = 0; i < cdt.slitTwinPairs.length; i++) {
      const p = cdt.slitTwinPairs[i];
      if (p.plusVert < rawVCount) slitTwinVertSet[p.plusVert] = 1;
      if (p.minusVert < rawVCount) slitTwinVertSet[p.minusVert] = 1;
    }

    const vertIncidentTris: number[][] = Array.from({ length: rawVCount }, () => []);
    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      vertIncidentTris[cdt.triangles[base]].push(t);
      vertIncidentTris[cdt.triangles[base + 1]].push(t);
      vertIncidentTris[cdt.triangles[base + 2]].push(t);
    }

    const isNearSlitWallAtUV = (u: number, v: number, rA: number, rB: number): boolean => {
      if (rA === rB) return false;
      const lo = Math.min(rA, rB);
      const hi = Math.max(rA, rB);
      if (lo === 0 && hi === 1) {
        // Keep neck joint welded unless an explicit non-rolled-back custom slit crosses it
        return false;
      }
      if (lo === 1 && (hi === 2 || hi === 3) && v <= Math.min(anatomy.shoulderY + 0.08, anatomy.headEndV + spineH * 0.30)) {
        // Keep upper shoulder bridge welded
        return false;
      }
      const gx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
      const gy = Math.max(0, Math.min(ah - 1, Math.round(v * (ah - 1))));
      for (let dy = -1; dy <= 1; dy++) {
        const ny = gy + dy;
        if (ny < 0 || ny >= ah) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = gx + dx;
          if (nx >= 0 && nx < aw && slitTouch[ny * aw + nx] > 0) return true;
        }
      }
      return false;
    };

    const canTriPairShareVertex = (t1: number, t2: number, u: number, v: number): boolean => {
      if ((triIsDiagProp[t1] > 0) !== (triIsDiagProp[t2] > 0)) return false;
      const r1 = triReg[t1];
      const r2 = triReg[t2];
      if (r1 === r2) return true;
      if (!allowedCrossPair(r1, r2, v)) return false;
      if (isNearSlitWallAtUV(u, v, r1, r2)) return false;
      return true;
    };

    const outRestUV: number[] = [];
    const outFaceMeta: number[] = [];
    const outPsdData: number[] = [];
    const outREdtIso: number[] = [];
    const outRegSeed: number[] = [];
    const outDiagTag: number[] = [];
    const outPropTag: number[] = [];

    for (let vi = 0; vi < rawVCount; vi++) {
      outRestUV.push(cdt.restUV[vi * 2], cdt.restUV[vi * 2 + 1]);
      outFaceMeta.push(cdt.faceMetaUint16[vi * 2], cdt.faceMetaUint16[vi * 2 + 1]);
      outPsdData.push(
        cdt.psdDataFloat32[vi * 4],
        cdt.psdDataFloat32[vi * 4 + 1],
        cdt.psdDataFloat32[vi * 4 + 2],
        cdt.psdDataFloat32[vi * 4 + 3]
      );
      outREdtIso.push(cdt.rEdtIso[vi]);
      outRegSeed.push(rawVertReg[vi]);
      outDiagTag.push(rawVertDiagTag[vi]);
      outPropTag.push(0);
    }

    const triVertsMutable = new Uint16Array(cdt.triangles);
    const assignVertReg = (grp: number[], origVi: number): { reg: number; dTag: number } => {
      const counts = [0, 0, 0, 0, 0, 0];
      let dTag = 0;
      let distinctRegs = 0;
      for (let i = 0; i < grp.length; i++) {
        const t = grp[i];
        const r = triReg[t];
        if (counts[r] === 0) distinctRegs++;
        counts[r]++;
        if (triIsDiagProp[t] > 0) dTag = triIsDiagProp[t];
      }
      // If a welded group mixes torso (1) with limbs (2..5), keep vertex in torso (1) so a torso triangle
      // cannot simultaneously get one corner relabeled arm_r (3) and another relabeled leg_r (5).
      if (distinctRegs > 1 && counts[1] > 0 && (counts[2] > 0 || counts[3] > 0 || counts[4] > 0 || counts[5] > 0)) {
        return { reg: 1, dTag };
      }
      const rawR = rawVertReg[origVi];
      if (rawR >= 0 && rawR < 6 && counts[rawR] > 0) {
        return { reg: rawR, dTag };
      }
      let bestR = triReg[grp[0]];
      let bestC = -1;
      for (let r = 0; r < 6; r++) {
        if (counts[r] > bestC) {
          bestC = counts[r];
          bestR = r;
        }
      }
      return { reg: bestR, dTag };
    };

    for (let vi = 0; vi < rawVCount; vi++) {
      if (slitTwinVertSet[vi]) continue;
      const inc = vertIncidentTris[vi];
      if (inc.length === 0) continue;

      const u = cdt.restUV[vi * 2];
      const v = cdt.restUV[vi * 2 + 1];
      const groups: number[][] = [];

      for (let k = 0; k < inc.length; k++) {
        const ti = inc[k];
        let placed = false;
        for (let g = 0; g < groups.length; g++) {
          let allCompatible = true;
          for (let m = 0; m < groups[g].length; m++) {
            if (!canTriPairShareVertex(groups[g][m], ti, u, v)) {
              allCompatible = false;
              break;
            }
          }
          if (allCompatible) {
            groups[g].push(ti);
            placed = true;
            break;
          }
        }
        if (!placed) groups.push([ti]);
      }

      if (groups.length <= 1) {
        const rawR = rawVertReg[vi];
        const hasRawInGroup =
          rawR >= 0 && rawR < 6 && groups[0].some((t) => triReg[t] === rawR);
        if (!hasRawInGroup) {
          const g0Info = assignVertReg(groups[0], vi);
          outRegSeed[vi] = g0Info.reg;
          outDiagTag[vi] = g0Info.dTag;
        }
        continue;
      }

      // Keep group 0 on original `vi` (preferring its own `rawVertReg[vi]` if present)
      let primaryGrp = 0;
      for (let g = 0; g < groups.length; g++) {
        if (groups[g].some((t) => triReg[t] === rawVertReg[vi])) {
          primaryGrp = g;
          break;
        }
      }

      const g0Info = assignVertReg(groups[primaryGrp], vi);
      outRegSeed[vi] = g0Info.reg;
      outDiagTag[vi] = g0Info.dTag;

      for (let g = 0; g < groups.length; g++) {
        if (g === primaryGrp) continue;
        const newVi = outRestUV.length >> 1;
        if (newVi >= 65534) continue;
        const gInfo = assignVertReg(groups[g], vi);
        outRestUV.push(u, v);
        outFaceMeta.push(gInfo.reg === 0 ? cdt.faceMetaUint16[vi * 2] : 0, cdt.faceMetaUint16[vi * 2 + 1]);
        outPsdData.push(
          cdt.psdDataFloat32[vi * 4],
          cdt.psdDataFloat32[vi * 4 + 1],
          cdt.psdDataFloat32[vi * 4 + 2],
          cdt.psdDataFloat32[vi * 4 + 3]
        );
        outREdtIso.push(cdt.rEdtIso[vi]);
        outRegSeed.push(gInfo.reg);
        outDiagTag.push(gInfo.dTag);
        outPropTag.push(0);

        for (let k = 0; k < groups[g].length; k++) {
          const tBase = groups[g][k] * 3;
          if (triVertsMutable[tBase] === vi) triVertsMutable[tBase] = newVi;
          if (triVertsMutable[tBase + 1] === vi) triVertsMutable[tBase + 1] = newVi;
          if (triVertsMutable[tBase + 2] === vi) triVertsMutable[tBase + 2] = newVi;
        }
      }
    }

    // Final invariant guard: prevent any non-slit triangle from having incompatible limb corners
    // ((3, 5), (2, 4), or (4, 5) below hipV) by splitting mismatched corners to triReg[t].
    for (let t = 0; t < cdtTriCount; t++) {
      if (cdt.isZeroAreaSlit[t] === 1) continue;
      const base = t * 3;
      const a = triVertsMutable[base];
      const b = triVertsMutable[base + 1];
      const c = triVertsMutable[base + 2];
      const ra = outRegSeed[a];
      const rb = outRegSeed[b];
      const rc = outRegSeed[c];
      const has2 = ra === 2 || rb === 2 || rc === 2;
      const has3 = ra === 3 || rb === 3 || rc === 3;
      const has4 = ra === 4 || rb === 4 || rc === 4;
      const has5 = ra === 5 || rb === 5 || rc === 5;
      const cv = (outRestUV[a * 2 + 1] + outRestUV[b * 2 + 1] + outRestUV[c * 2 + 1]) / 3;
      const bad = (has3 && has5) || (has2 && has4) || (has4 && has5 && cv > anatomy.hipV + 0.024);
      if (!bad) continue;
      const tReg = triReg[t];
      for (let corner = 0; corner < 3; corner++) {
        const cvIdx = triVertsMutable[base + corner];
        if (outRegSeed[cvIdx] === tReg) continue;
        const newVi = outRestUV.length >> 1;
        if (newVi >= 65534) continue;
        outRestUV.push(outRestUV[cvIdx * 2], outRestUV[cvIdx * 2 + 1]);
        outFaceMeta.push(tReg === 0 ? outFaceMeta[cvIdx * 2] : 0, outFaceMeta[cvIdx * 2 + 1]);
        outPsdData.push(
          outPsdData[cvIdx * 4],
          outPsdData[cvIdx * 4 + 1],
          outPsdData[cvIdx * 4 + 2],
          outPsdData[cvIdx * 4 + 3]
        );
        outREdtIso.push(outREdtIso[cvIdx]);
        outRegSeed.push(tReg);
        outDiagTag.push(triIsDiagProp[t]);
        outPropTag.push(0);
        triVertsMutable[base + corner] = newVi;
      }
    }

    let vertexCount = outRestUV.length >> 1;
    let restUV = new Float32Array(outRestUV);
    let faceMetaUint16 = new Uint16Array(outFaceMeta);
    let psdDataFloat32 = new Float32Array(outPsdData);
    const rEdtIso = new Float32Array(outREdtIso);
    const vertexRegionSeed = new Int8Array(outRegSeed);
    const vertDiagTag = new Uint8Array(outDiagTag);
    let vertPropTag = new Uint8Array(outPropTag);

    // Mark rigid handheld prop vertices (`armL` / `armR` / `diagPropOverlay`)
    for (let vi = 0; vi < vertexCount; vi++) {
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      const reg = vertexRegionSeed[vi];
      if (vertDiagTag[vi] === 2) vertPropTag[vi] = 1;
      else if (vertDiagTag[vi] === 3) vertPropTag[vi] = 2;
      else {
        const gx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
        const gy = Math.max(0, Math.min(ah - 1, Math.round(v * (ah - 1))));
        const ti = gy * aw + gx;
        if (reg === 2 && armL.hasRigidProp && (armL.distFromSh[ti] >= armL.propDistThreshold || v >= armL.hand.y + 0.01)) {
          vertPropTag[vi] = 1;
        } else if (reg === 3 && armR.hasRigidProp && (armR.distFromSh[ti] >= armR.propDistThreshold || v >= armR.hand.y + 0.01)) {
          vertPropTag[vi] = 2;
        }
      }
    }

    // Construct barrierEdgeWeights (`exp(-16.25)` across ink/slit/non-joint cross-region barriers)
    const BARRIER_ATTEN = Math.exp(-16.25);
    const barrierEdgeWeights = new Float32Array(cdtTriCount * 3);
    const edgeHitsBarrier = (va: number, vb: number): boolean => {
      if (vertDiagTag[va] !== vertDiagTag[vb]) return true;
      const rA = vertexRegionSeed[va];
      const rB = vertexRegionSeed[vb];
      const u0 = restUV[va * 2];
      const v0 = restUV[va * 2 + 1];
      const u1 = restUV[vb * 2];
      const v1 = restUV[vb * 2 + 1];
      const midU = 0.5 * (u0 + u1);
      const midV = 0.5 * (v0 + v1);
      if (rA >= 0 && rB >= 0 && rA !== rB) {
        if (!allowedCrossPair(rA, rB, midV)) return true;
        const lo = rA < rB ? rA : rB;
        const hi = rA < rB ? rB : rA;
        if (lo === 1 && (hi === 2 || hi === 3)) {
          const shPt = hi === 2 ? armL.shoulder : armR.shoulder;
          if (midV > anatomy.shoulderY + 0.08 || Math.hypot((midU - shPt.x) * aspect, midV - shPt.y) > 0.14) {
            return true;
          }
        }
      }
      const steps = Math.max(4, Math.ceil(Math.hypot((u1 - u0) * aw, (v1 - v0) * ah) * 2));
      for (let st = 1; st < steps; st++) {
        const t = st / steps;
        const gx = Math.max(0, Math.min(aw - 1, Math.round((u0 + (u1 - u0) * t) * (aw - 1))));
        const gy = Math.max(0, Math.min(ah - 1, Math.round((v0 + (v1 - v0) * t) * (ah - 1))));
        const tIdx = gy * aw + gx;
        if (slitTouch[tIdx] > 0) return true;
        if (rA !== rB && topoInkBarrier[tIdx] > 0) return true;
      }
      return false;
    };

    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      const a = triVertsMutable[base];
      const b = triVertsMutable[base + 1];
      const c = triVertsMutable[base + 2];
      barrierEdgeWeights[base + 0] = edgeHitsBarrier(a, b) ? BARRIER_ATTEN : 1.0;
      barrierEdgeWeights[base + 1] = edgeHitsBarrier(b, c) ? BARRIER_ATTEN : 1.0;
      barrierEdgeWeights[base + 2] = edgeHitsBarrier(c, a) ? BARRIER_ATTEN : 1.0;
    }

    // Construct skirtShellVertexMask when isRobedHumanoid
    let skirtShellVertexMask: Uint8Array | undefined;
    if (isRobedHumanoid) {
      skirtShellVertexMask = new Uint8Array(vertexCount);
      const skirtStartV = anatomy.hipV - 0.02;
      for (let vi = 0; vi < vertexCount; vi++) {
        const reg = vertexRegionSeed[vi];
        if (restUV[vi * 2 + 1] >= skirtStartV && reg !== 0 && reg !== 2 && reg !== 3) {
          skirtShellVertexMask[vi] = 1;
        }
      }
    }

    const stage1ForBbw: Stage1CdtMeshOutput = {
      ...cdt,
      vertexCount,
      restUV,
      triangles: triVertsMutable,
      faceMetaUint16,
      psdDataFloat32,
      rEdtIso,
    };

    // Guard against legacy fillRect peach/cream test dummies falsely triggering boxy robot plate mode
    const hasMechanicalTraits =
      Boolean(facialProfile.visorBoxUV) ||
      facialProfile.capability.eyeCapability === 'led_visor' ||
      facialProfile.capability.mouthCapability === 'mech_jaw_plate' ||
      facialProfile.capability.mouthCapability === 'visor_eq_vent';
    let isMetallicOrCoolHead = false;
    if (facialProfile.isRigidMechanical && !hasMechanicalTraits) {
      const backFill = facialProfile.stylePalette.backHeadFillRgba;
      const backLum = 0.299 * backFill[0] + 0.587 * backFill[1] + 0.114 * backFill[2];
      const isWarmBackFill =
        backFill[3] >= 128 &&
        ((backFill[0] > backFill[2] + 12 && backFill[0] >= backFill[1]) || backLum > 218);

      const hxSpan = Math.max(1, (hb.maxU - hb.minU) * srcW);
      const hySpan = Math.max(1, (hb.maxV - hb.minV) * srcH);
      const hx0 = Math.max(0, Math.floor(hb.minU * srcW + hxSpan * 0.22));
      const hx1 = Math.min(srcW - 1, Math.ceil(hb.maxU * srcW - hxSpan * 0.22));
      const hy0 = Math.max(0, Math.floor(hb.minV * srcH + hySpan * 0.12));
      const hy1 = Math.min(srcH - 1, Math.ceil(hb.minV * srcH + hySpan * 0.55));
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let cnt = 0;
      for (let y = hy0; y <= hy1; y += 2) {
        for (let x = hx0; x <= hx1; x += 2) {
          const o = (y * srcW + x) * 4;
          if (rgba[o + 3] >= 128) {
            const pLum = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
            if (pLum >= 75) {
              rSum += rgba[o];
              gSum += rgba[o + 1];
              bSum += rgba[o + 2];
              cnt++;
            }
          }
        }
      }
      if (!isWarmBackFill && cnt > 0) {
        const mr = rSum / cnt;
        const mg = gSum / cnt;
        const mb = bSum / cnt;
        const lum = 0.299 * mr + 0.587 * mg + 0.114 * mb;
        const chroma = Math.max(mr, mg, mb) - Math.min(mr, mg, mb);
        const isWarmOrSkin = (mr > mb + 12 && mr >= mg) || lum > 218;
        isMetallicOrCoolHead = !isWarmOrSkin && (chroma <= 24 || mb > mr + 6) && lum >= 80 && lum <= 218;
      }
    }
    const effectiveRigidMechanical =
      facialProfile.isRigidMechanical &&
      !isRobedHumanoid &&
      (hasMechanicalTraits || isMetallicOrCoolHead);

    const bbw = computeUnifiedBarrierSkinWeights({
      cdt: stage1ForBbw,
      bones,
      vertexRegionSeed,
      barrierEdgeWeights,
      isRigidMechanical: effectiveRigidMechanical,
      isRobedHumanoid,
      skirtShellVertexMask,
      topK: 4,
      headBoneIdx: 2,
      aspectRatio: aspect,
    });

    let boneIndices = bbw.boneIndices;
    let boneWeights = bbw.boneWeights;
    let vertexRegion = new Uint8Array(vertexCount);
    for (let vi = 0; vi < vertexCount; vi++) {
      const seed = vertexRegionSeed[vi];
      vertexRegion[vi] = seed >= 0 && seed <= 5 ? seed : 1;
      if (vertexRegion[vi] !== 0) {
        faceMetaUint16[vi * 2] = 0;
      }
    }

    // Build adjacency & count sharedJointSeamEdges across welded cross-region edges
    const adjSets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
    let isSeamVertex = new Uint8Array(vertexCount);
    const jointEdgeSet = new Set<number>();
    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      const a = triVertsMutable[base];
      const b = triVertsMutable[base + 1];
      const c = triVertsMutable[base + 2];
      adjSets[a].add(b);
      adjSets[a].add(c);
      adjSets[b].add(a);
      adjSets[b].add(c);
      adjSets[c].add(a);
      adjSets[c].add(b);
      if (cdt.isZeroAreaSlit[t] === 1) continue;
      const edges: [number, number][] = [[a, b], [b, c], [c, a]];
      for (const [eu, ev] of edges) {
        if (vertexRegion[eu] !== vertexRegion[ev]) {
          isSeamVertex[eu] = 1;
          isSeamVertex[ev] = 1;
          const lo = eu < ev ? eu : ev;
          const hi = eu < ev ? ev : eu;
          jointEdgeSet.add(lo * vertexCount + hi);
        }
      }
    }
    const sharedJointSeamEdges = jointEdgeSet.size;
    let adjLists: number[][] = adjSets.map((s) => Array.from(s));

    // Post-BBW Rigid Skull Lock, Rigid Prop Lock & Non-Seam Limb/Torso Bleed Suppression
    const isLimbSlotBone = new Uint8Array(SKIN_BONE_COUNT);
    for (const lb of [3, 4, 5, 6, 7, 8, 9, 10, 14, 16, 17, 18, 19, 20]) isLimbSlotBone[lb] = 1;
    const isTorsoSlotBone = new Uint8Array(SKIN_BONE_COUNT);
    for (const tb of [0, 1, 11]) isTorsoSlotBone[tb] = 1;
    const isLegLSlotBone = new Uint8Array(SKIN_BONE_COUNT);
    for (const lb of [7, 8, 17, 18]) isLegLSlotBone[lb] = 1;
    const isLegRSlotBone = new Uint8Array(SKIN_BONE_COUNT);
    for (const lb of [9, 10, 19, 20]) isLegRSlotBone[lb] = 1;

    const legLenL = Math.max(0.08, legL.soleY - legL.hip.y);
    const legLenR = Math.max(0.08, legR.soleY - legR.hip.y);
    const kneeBandL = Math.max(0.018, Math.min(0.042, legLenL * 0.12));
    const ankleBandL = Math.max(0.012, Math.min(0.028, legLenL * 0.08));
    const kneeBandR = Math.max(0.018, Math.min(0.042, legLenR * 0.12));
    const ankleBandR = Math.max(0.012, Math.min(0.028, legLenR * 0.08));

    for (let vi = 0; vi < vertexCount; vi++) {
      const o4 = vi * 4;
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      const reg = vertexRegion[vi];
      const fRole = faceMetaUint16[vi * 2 + 1] as FacePartRole;

      // 1. Rigid handheld / diagonal prop lock
      if (vertPropTag[vi] === 1) {
        boneIndices[o4] = 14;
        boneIndices[o4 + 1] = 0;
        boneIndices[o4 + 2] = 0;
        boneIndices[o4 + 3] = 0;
        boneWeights[o4] = 1;
        boneWeights[o4 + 1] = 0;
        boneWeights[o4 + 2] = 0;
        boneWeights[o4 + 3] = 0;
        continue;
      }
      if (vertPropTag[vi] === 2) {
        boneIndices[o4] = 16;
        boneIndices[o4 + 1] = 0;
        boneIndices[o4 + 2] = 0;
        boneIndices[o4 + 3] = 0;
        boneWeights[o4] = 1;
        boneWeights[o4 + 1] = 0;
        boneWeights[o4 + 2] = 0;
        boneWeights[o4 + 3] = 0;
        continue;
      }

      // 2. Rigid skull lock above neck collar band (`reg === 0`, non-seam, not mouth cavity)
      if (
        reg === 0 &&
        !isSeamVertex[vi] &&
        !slitTwinVertSet[vi] &&
        fRole !== 3 &&
        v <= neckEndPt.y - 0.045
      ) {
        boneIndices[o4] = 2;
        boneIndices[o4 + 1] = 0;
        boneIndices[o4 + 2] = 0;
        boneIndices[o4 + 3] = 0;
        boneWeights[o4] = 1;
        boneWeights[o4 + 1] = 0;
        boneWeights[o4 + 2] = 0;
        boneWeights[o4 + 3] = 0;
        continue;
      }

      if (effectiveRigidMechanical) continue;

      // 3. Barrier isolation guard (preserves `< 0.01` zero-bleed across severed/inked touching limbs & head/neck)
      let modified = false;
      if (reg === 0) {
        for (let s = 0; s < 4; s++) {
          const b = boneIndices[o4 + s];
          if ((isLimbSlotBone[b] || b === 13 || b === 15) && boneWeights[o4 + s] > 0) {
            boneWeights[o4 + s] = 0;
            modified = true;
          }
        }
      } else if (reg === 1 && v > anatomy.shoulderY + 0.095 && v < anatomy.hipV - 0.04) {
        const dHipL = effectiveBipedal ? Math.hypot((u - legL.hip.x) * aspect, v - legL.hip.y) : 1;
        const dHipR = effectiveBipedal ? Math.hypot((u - legR.hip.x) * aspect, v - legR.hip.y) : 1;
        const minHipD = Math.min(dHipL, dHipR);
        for (let s = 0; s < 4; s++) {
          const b = boneIndices[o4 + s];
          const isArmB = b === 3 || b === 4 || b === 14 || b === 5 || b === 6 || b === 16;
          if (isArmB && boneWeights[o4 + s] > 0) {
            boneWeights[o4 + s] = 0;
            modified = true;
          } else if (isLimbSlotBone[b] && !isSeamVertex[vi] && (minHipD > 0.08 || boneWeights[o4 + s] < 0.14)) {
            boneWeights[o4 + s] = 0;
            modified = true;
          }
        }
      } else if ((reg === 2 || reg === 3) && v > anatomy.shoulderY + 0.095) {
        for (let s = 0; s < 4; s++) {
          const b = boneIndices[o4 + s];
          if ((isTorsoSlotBone[b] || b === 2 || b === 12) && boneWeights[o4 + s] > 0) {
            boneWeights[o4 + s] = 0;
            modified = true;
          }
        }
      } else if (reg === 4 || reg === 5) {
        const isL = reg === 4;
        const leg = isL ? legL : legR;
        const lenLeg = isL ? legLenL : legLenR;
        const kBand = isL ? kneeBandL : kneeBandR;
        const aBand = isL ? ankleBandL : ankleBandR;
        const upB = isL ? 7 : 9;
        const loB = isL ? 8 : 10;
        const ftB = isL ? 17 : 19;
        const toeB = isL ? 18 : 20;
        const crossMask = isL ? isLegRSlotBone : isLegLSlotBone;

        if (v > anatomy.hipV + 0.055) {
          for (let s = 0; s < 4; s++) {
            if (crossMask[boneIndices[o4 + s]] && boneWeights[o4 + s] > 0) {
              boneWeights[o4 + s] = 0;
              modified = true;
            }
          }
        }
        // Smooth C1 hinge localization outside kneeBand/ankleBand so straight thigh/shin shafts stay crisp (< 6% dev)
        if (!isRobedHumanoid && v >= leg.hip.y + lenLeg * 0.11 && v <= leg.ankle.y - aBand * 0.8) {
          const dKnee = Math.abs(v - leg.knee.y);
          if (dKnee > kBand * 0.68) {
            const tRaw = Math.min(1, (dKnee - kBand * 0.68) / Math.max(0.004, kBand * 0.55));
            const keepScale = 1 - tRaw * tRaw * (3 - 2 * tRaw);
            const expectedMain = v < leg.knee.y ? upB : loB;
            for (let s = 0; s < 4; s++) {
              const b = boneIndices[o4 + s];
              if (b !== expectedMain && boneWeights[o4 + s] > 0) {
                if (b === 0 || b === 1 || b === 11 || b === ftB || b === toeB) {
                  boneWeights[o4 + s] *= keepScale * 0.25;
                } else {
                  boneWeights[o4 + s] *= keepScale;
                }
                modified = true;
              }
            }
          }
        }
      }

      if (modified) {
        // Support-preserving renormalization (never resurrect zeroed forbidden slots via Duchi over all 4!)
        let sum = 0;
        let maxIdx = 0;
        let maxW = -1;
        for (let s = 0; s < 4; s++) {
          if (boneWeights[o4 + s] <= 1e-7) {
            boneWeights[o4 + s] = 0;
            boneIndices[o4 + s] = 0;
          } else {
            sum += boneWeights[o4 + s];
            if (boneWeights[o4 + s] > maxW) {
              maxW = boneWeights[o4 + s];
              maxIdx = s;
            }
          }
        }
        if (sum <= 1e-6) {
          boneIndices[o4] = reg === 0 ? 2 : reg === 2 ? 3 : reg === 3 ? 5 : reg === 4 ? 7 : reg === 5 ? 9 : 1;
          boneWeights[o4] = 1;
          boneIndices[o4 + 1] = 0;
          boneIndices[o4 + 2] = 0;
          boneIndices[o4 + 3] = 0;
          boneWeights[o4 + 1] = 0;
          boneWeights[o4 + 2] = 0;
          boneWeights[o4 + 3] = 0;
        } else {
          const invSum = 1.0 / sum;
          let newSum = 0;
          for (let s = 0; s < 4; s++) {
            if (boneWeights[o4 + s] > 0) {
              boneWeights[o4 + s] *= invSum;
              newSum += boneWeights[o4 + s];
            }
          }
          const residual = 1.0 - newSum;
          if (Math.abs(residual) > 1e-7 && boneWeights[o4 + maxIdx] + residual >= 0) {
            boneWeights[o4 + maxIdx] += residual;
          }
        }
      }
    }

    // Smooth welded neck/collar transition across `0 <-> 1` (`v in (neckEndPt.y - 0.045, neckEndPt.y + 0.045]`)
    // so abrupt compat cliffs cannot invert collar triangles or cause >1.4px centerline steps.
    if (!effectiveRigidMechanical) {
      // Smooth upper-neck ramp below rigid skull lock (`neckEndPt.y - 0.045 .. neckEndPt.y - 0.005`)
      const rampSpan = 0.040;
      const skullCut = neckEndPt.y - 0.045;
      for (let vi = 0; vi < vertexCount; vi++) {
        if (vertexRegion[vi] !== 0 || isSeamVertex[vi] || slitTwinVertSet[vi] || vertPropTag[vi] !== 0) continue;
        if (Math.abs(restUV[vi * 2] - neckEndPt.x) > Math.max(0.06, torsoHalfU * 0.60)) continue;
        const fRole = faceMetaUint16[vi * 2 + 1] as FacePartRole;
        if (fRole === 3 || fRole === 4) continue;
        const v = restUV[vi * 2 + 1];
        if (v > skullCut && v < skullCut + rampSpan) {
          const u = (v - skullCut) / rampSpan;
          const minHeadW = 0.85 * (1 - u);
          const o4 = vi * 4;
          let curHeadW = 0;
          let headSlot = -1;
          let otherSum = 0;
          for (let s = 0; s < 4; s++) {
            const b = boneIndices[o4 + s];
            const w = boneWeights[o4 + s];
            if (b === 2 && w > 0) {
              curHeadW += w;
              if (headSlot < 0) headSlot = s;
            } else if (w > 0) {
              otherSum += w;
            }
          }
          if (curHeadW < minHeadW && otherSum > 1e-6) {
            const scaleOther = (1 - minHeadW) / otherSum;
            for (let s = 0; s < 4; s++) {
              if (boneIndices[o4 + s] !== 2 && boneWeights[o4 + s] > 0) {
                boneWeights[o4 + s] *= scaleOther;
              }
            }
            if (headSlot >= 0) {
              boneWeights[o4 + headSlot] = minHeadW;
            } else {
              let minS = 0;
              for (let s = 1; s < 4; s++) {
                if (boneWeights[o4 + s] < boneWeights[o4 + minS]) minS = s;
              }
              boneIndices[o4 + minS] = 2;
              boneWeights[o4 + minS] = minHeadW;
              let sum = 0;
              for (let s = 0; s < 4; s++) sum += boneWeights[o4 + s];
              if (sum > 1e-6) {
                const inv = 1 / sum;
                for (let s = 0; s < 4; s++) boneWeights[o4 + s] *= inv;
              }
            }
          }
        }
      }

      const collarVerts: number[] = [];
      for (let vi = 0; vi < vertexCount; vi++) {
        const reg = vertexRegion[vi];
        if (reg !== 0 && reg !== 1) continue;
        if (slitTwinVertSet[vi] || vertPropTag[vi] !== 0) continue;
        const fRole = faceMetaUint16[vi * 2 + 1] as FacePartRole;
        if (fRole === 3 || fRole === 4) continue;
        const v = restUV[vi * 2 + 1];
        if (v > neckEndPt.y - 0.045 && v <= neckEndPt.y + 0.055) {
          collarVerts.push(vi);
        }
      }
      if (collarVerts.length > 0) {
        const isCollarEligible = new Uint8Array(vertexCount);
        for (let vi = 0; vi < vertexCount; vi++) {
          const reg = vertexRegion[vi];
          if ((reg === 0 || reg === 1) && !slitTwinVertSet[vi] && vertPropTag[vi] === 0) {
            isCollarEligible[vi] = 1;
          }
        }
        const collarNextIdx = new Uint8Array(collarVerts.length * 4);
        const collarNextW = new Float32Array(collarVerts.length * 4);
        const accumW = new Float64Array(SKIN_BONE_COUNT);
        const topIdx = [0, 0, 0, 0];
        const topW = [-1, -1, -1, -1];
        for (let pass = 0; pass < 6; pass++) {
          for (let ci = 0; ci < collarVerts.length; ci++) {
            const vi = collarVerts[ci];
            const nbs = adjLists[vi];
            let nbCnt = 0;
            for (let k = 0; k < nbs.length; k++) {
              if (isCollarEligible[nbs[k]]) nbCnt++;
            }
            const o4 = vi * 4;
            if (nbCnt === 0) {
              for (let s = 0; s < 4; s++) {
                collarNextIdx[ci * 4 + s] = boneIndices[o4 + s];
                collarNextW[ci * 4 + s] = boneWeights[o4 + s];
              }
              continue;
            }
            accumW.fill(0);
            const selfKeep = 0.40;
            const nbShare = 0.60 / nbCnt;
            for (let s = 0; s < 4; s++) {
              const w = boneWeights[o4 + s];
              if (w > 0) accumW[boneIndices[o4 + s]] += w * selfKeep;
            }
            const regVi = vertexRegion[vi];
            const forbidArmInTorso =
              regVi === 1 && restUV[vi * 2 + 1] > anatomy.shoulderY + 0.095 && restUV[vi * 2 + 1] < anatomy.hipV - 0.04;
            for (let k = 0; k < nbs.length; k++) {
              const nb = nbs[k];
              if (!isCollarEligible[nb]) continue;
              const nb4 = nb * 4;
              for (let s = 0; s < 4; s++) {
                const w = boneWeights[nb4 + s];
                if (w <= 0) continue;
                const b = boneIndices[nb4 + s];
                if (isLimbSlotBone[b] && (regVi === 0 || forbidArmInTorso)) continue;
                accumW[b] += w * nbShare;
              }
            }
            topIdx.fill(0);
            topW.fill(-1);
            for (let b = 0; b < SKIN_BONE_COUNT; b++) {
              const val = accumW[b];
              if (val <= 1e-6) continue;
              for (let slot = 0; slot < 4; slot++) {
                if (val > topW[slot]) {
                  for (let sh = 3; sh > slot; sh--) {
                    topW[sh] = topW[sh - 1];
                    topIdx[sh] = topIdx[sh - 1];
                  }
                  topW[slot] = val;
                  topIdx[slot] = b;
                  break;
                }
              }
            }
            let sum = 0;
            for (let s = 0; s < 4; s++) {
              if (topW[s] > 0) sum += topW[s];
            }
            const invS = sum > 1e-6 ? 1 / sum : 1;
            for (let s = 0; s < 4; s++) {
              collarNextIdx[ci * 4 + s] = topW[s] > 0 ? topIdx[s] : 0;
              collarNextW[ci * 4 + s] = topW[s] > 0 ? topW[s] * invS : 0;
            }
          }
          for (let ci = 0; ci < collarVerts.length; ci++) {
            const o4 = collarVerts[ci] * 4;
            for (let s = 0; s < 4; s++) {
              boneIndices[o4 + s] = collarNextIdx[ci * 4 + s];
              boneWeights[o4 + s] = collarNextW[ci * 4 + s];
            }
          }
        }
      }
    }

    // Piecewise-rigid mechanical plate unzipping (`effectiveRigidMechanical === true`):
    // Split vertices across cross-bone joints so every triangle belongs 100% to one rigid plate (`w in {0, 1}`),
    // preventing cross-plate 95°..135° stretching/inversion while keeping same-(reg, domBone) seams 0.000 px welded.
    if (effectiveRigidMechanical) {
      const regFromBone = (bn: number): number => {
        if (bn === 2 || bn === 12) return 0;
        if (bn === 3 || bn === 4 || bn === 14) return 2;
        if (bn === 5 || bn === 6 || bn === 16) return 3;
        if (bn === 7 || bn === 8 || bn === 17 || bn === 18) return 4;
        if (bn === 9 || bn === 10 || bn === 19 || bn === 20) return 5;
        return 1;
      };
      const triDomBone = new Uint8Array(cdtTriCount);
      const mechVertTris: number[][] = Array.from({ length: vertexCount }, () => []);
      for (let t = 0; t < cdtTriCount; t++) {
        const base = t * 3;
        const a = triVertsMutable[base];
        const b = triVertsMutable[base + 1];
        const c = triVertsMutable[base + 2];
        mechVertTris[a].push(t);
        mechVertTris[b].push(t);
        mechVertTris[c].push(t);
        if (cdt.isZeroAreaSlit[t] === 1) {
          triDomBone[t] = 2;
          continue;
        }
        const ba = boneIndices[a * 4];
        const bb = boneIndices[b * 4];
        const bc = boneIndices[c * 4];
        if (ba === bb && bb === bc) {
          triDomBone[t] = ba;
        } else if (ba === bb || ba === bc) {
          triDomBone[t] = ba;
        } else if (bb === bc) {
          triDomBone[t] = bb;
        } else {
          const tReg = triReg[t];
          if (regFromBone(ba) === tReg) triDomBone[t] = ba;
          else if (regFromBone(bb) === tReg) triDomBone[t] = bb;
          else if (regFromBone(bc) === tReg) triDomBone[t] = bc;
          else triDomBone[t] = ba;
        }
      }

      const mRestUV: number[] = Array.from(restUV);
      const mFaceMeta: number[] = Array.from(faceMetaUint16);
      const mPsd: number[] = Array.from(psdDataFloat32);
      const mBoneIdx: number[] = Array.from(boneIndices);
      const mBoneW: number[] = Array.from(boneWeights);
      const mReg: number[] = Array.from(vertexRegion);
      const mProp: number[] = Array.from(vertPropTag);
      const origMechVCount = vertexCount;

      for (let vi = 0; vi < origMechVCount; vi++) {
        const inc = mechVertTris[vi];
        if (inc.length === 0) continue;
        const boneGroups = new Map<number, number[]>();
        for (let k = 0; k < inc.length; k++) {
          const t = inc[k];
          const db = triDomBone[t];
          let arr = boneGroups.get(db);
          if (!arr) {
            arr = [];
            boneGroups.set(db, arr);
          }
          arr.push(t);
        }
        const origDomBone = mBoneIdx[vi * 4];
        const origHeadMetaId = mFaceMeta[vi * 2];
        const primaryBone = boneGroups.has(origDomBone) ? origDomBone : triDomBone[inc[0]];
        const primaryReg = regFromBone(primaryBone);
        mBoneIdx[vi * 4] = primaryBone;
        mBoneIdx[vi * 4 + 1] = 0;
        mBoneIdx[vi * 4 + 2] = 0;
        mBoneIdx[vi * 4 + 3] = 0;
        mBoneW[vi * 4] = 1;
        mBoneW[vi * 4 + 1] = 0;
        mBoneW[vi * 4 + 2] = 0;
        mBoneW[vi * 4 + 3] = 0;
        mReg[vi] = primaryReg;
        if (primaryReg !== 0) mFaceMeta[vi * 2] = 0;

        if (boneGroups.size <= 1) continue;
        for (const [gBone, gTris] of boneGroups.entries()) {
          if (gBone === primaryBone) continue;
          const newVi = mRestUV.length >> 1;
          if (newVi >= 65534) continue;
          const gReg = regFromBone(gBone);
          mRestUV.push(mRestUV[vi * 2], mRestUV[vi * 2 + 1]);
          mFaceMeta.push(gReg === 0 ? origHeadMetaId : 0, mFaceMeta[vi * 2 + 1]);
          mPsd.push(mPsd[vi * 4], mPsd[vi * 4 + 1], mPsd[vi * 4 + 2], mPsd[vi * 4 + 3]);
          mBoneIdx.push(gBone, 0, 0, 0);
          mBoneW.push(1, 0, 0, 0);
          mReg.push(gReg);
          mProp.push(mProp[vi]);
          for (let k = 0; k < gTris.length; k++) {
            const tBase = gTris[k] * 3;
            if (triVertsMutable[tBase] === vi) triVertsMutable[tBase] = newVi;
            if (triVertsMutable[tBase + 1] === vi) triVertsMutable[tBase + 1] = newVi;
            if (triVertsMutable[tBase + 2] === vi) triVertsMutable[tBase + 2] = newVi;
          }
        }
      }

      faceMetaUint16 = new Uint16Array(mFaceMeta);
      boneIndices = new Uint8Array(mBoneIdx);
      boneWeights = new Float32Array(mBoneW);
      vertexRegion = new Uint8Array(mReg);
      if ((mRestUV.length >> 1) !== vertexCount) {
        vertexCount = mRestUV.length >> 1;
        restUV = new Float32Array(mRestUV);
        psdDataFloat32 = new Float32Array(mPsd);
        vertPropTag = new Uint8Array(mProp);
        const rebuiltAdj: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
        isSeamVertex = new Uint8Array(vertexCount);
        for (let t = 0; t < cdtTriCount; t++) {
          const base = t * 3;
          const a = triVertsMutable[base];
          const b = triVertsMutable[base + 1];
          const c = triVertsMutable[base + 2];
          rebuiltAdj[a].add(b);
          rebuiltAdj[a].add(c);
          rebuiltAdj[b].add(a);
          rebuiltAdj[b].add(c);
          rebuiltAdj[c].add(a);
          rebuiltAdj[c].add(b);
        }
        adjLists = rebuiltAdj.map((s) => Array.from(s));
      }
    }

    // Apply optional user weightStrokes + Duchi simplex projection
    if (options?.weightStrokes && options.weightStrokes.length > 0) {
      const fullW = new Float32Array(SKIN_BONE_COUNT);
      for (const stroke of options.weightStrokes) {
        const sReg = Math.max(0, Math.min(5, Math.round(stroke.region)));
        const rad = Math.max(0.008, Math.min(0.6, stroke.radius));
        const str = Math.max(0, Math.min(1, stroke.strength));
        if (str <= 1e-4) continue;
        for (let vi = 0; vi < vertexCount; vi++) {
          const u = restUV[vi * 2];
          const v = restUV[vi * 2 + 1];
          const d = Math.hypot(u - stroke.x, v - stroke.y);
          if (d >= rad) continue;
          const t = 1 - d / rad;
          const alpha = str * t * t * (3 - 2 * t);
          if (alpha <= 1e-4) continue;

          let targetBone = 1;
          if (sReg === 0) {
            targetBone = 2;
          } else if (sReg === 1) {
            if (v > anatomy.hipV - spineH * 0.26) targetBone = 0;
            else if (v > lumbarV) targetBone = 11;
            else if (v < neckEndPt.y + 0.03) targetBone = 12;
            else targetBone = 1;
          } else if (sReg === 2) {
            const dUp = distToSeg(u, v, bones[3].start, bones[3].end).dist;
            const dLo = distToSeg(u, v, bones[4].start, bones[4].end).dist;
            const dHd = distToSeg(u, v, bones[14].start, bones[14].end).dist;
            targetBone = dHd < dLo && dHd < dUp ? 14 : dUp <= dLo ? 3 : 4;
          } else if (sReg === 3) {
            const dUp = distToSeg(u, v, bones[5].start, bones[5].end).dist;
            const dLo = distToSeg(u, v, bones[6].start, bones[6].end).dist;
            const dHd = distToSeg(u, v, bones[16].start, bones[16].end).dist;
            targetBone = dHd < dLo && dHd < dUp ? 16 : dUp <= dLo ? 5 : 6;
          } else if (sReg === 4) {
            if (v >= legL.ankle.y + 0.008) {
              targetBone = (footDirL > 0 ? u > legL.ball.x + 0.006 : u < legL.ball.x - 0.006) ? 18 : 17;
            } else {
              const dUp = distToSeg(u, v, bones[7].start, bones[7].end).dist;
              const dLo = distToSeg(u, v, bones[8].start, bones[8].end).dist;
              targetBone = dUp <= dLo ? 7 : 8;
            }
          } else {
            if (v >= legR.ankle.y + 0.008) {
              targetBone = (footDirR > 0 ? u > legR.ball.x + 0.006 : u < legR.ball.x - 0.006) ? 20 : 19;
            } else {
              const dUp = distToSeg(u, v, bones[9].start, bones[9].end).dist;
              const dLo = distToSeg(u, v, bones[10].start, bones[10].end).dist;
              targetBone = dUp <= dLo ? 9 : 10;
            }
          }

          fullW.fill(0);
          const o4 = vi * 4;
          for (let s = 0; s < 4; s++) {
            const w = boneWeights[o4 + s];
            if (w > 0) fullW[boneIndices[o4 + s]] += w * (1 - alpha);
          }
          fullW[targetBone] += alpha;

          const topIdx = [0, 0, 0, 0];
          const topW = [-1, -1, -1, -1];
          for (let b = 0; b < SKIN_BONE_COUNT; b++) {
            const val = fullW[b];
            if (val <= 1e-5) continue;
            for (let slot = 0; slot < 4; slot++) {
              if (val > topW[slot]) {
                for (let sh = 3; sh > slot; sh--) {
                  topW[sh] = topW[sh - 1];
                  topIdx[sh] = topIdx[sh - 1];
                }
                topW[slot] = val;
                topIdx[slot] = b;
                break;
              }
            }
          }
          let activeStrokeSlots = 0;
          for (let s = 0; s < 4; s++) {
            boneIndices[o4 + s] = topW[s] > 0 ? topIdx[s] : 0;
            boneWeights[o4 + s] = topW[s] > 0 ? topW[s] : 0;
            if (topW[s] > 0) activeStrokeSlots++;
          }
          projectSimplexDuchiLocal(boneWeights, o4, Math.max(1, activeStrokeSlots));
          if (alpha >= 0.35) {
            vertexRegion[vi] = sReg;
            if (sReg !== 0) faceMetaUint16[vi * 2] = 0;
          }
        }
      }
    }

    // Re-sync K23 slitTwinPairs & ensure descending slot order + |sum(w)-1| <= 1e-6
    for (let vi = 0; vi < vertexCount; vi++) {
      const o4 = vi * 4;
      // Bubble-sort 4 slots descending so slot 0 is always dominant bone
      for (let i = 0; i < 3; i++) {
        for (let j = i + 1; j < 4; j++) {
          if (boneWeights[o4 + j] > boneWeights[o4 + i]) {
            const tw = boneWeights[o4 + i];
            boneWeights[o4 + i] = boneWeights[o4 + j];
            boneWeights[o4 + j] = tw;
            const ti = boneIndices[o4 + i];
            boneIndices[o4 + i] = boneIndices[o4 + j];
            boneIndices[o4 + j] = ti;
          }
        }
      }
      let activeSlots = 0;
      for (let s = 0; s < 4; s++) {
        if (boneWeights[o4 + s] > 1e-7) activeSlots++;
        else {
          boneWeights[o4 + s] = 0;
          boneIndices[o4 + s] = 0;
        }
      }
      projectSimplexDuchiLocal(boneWeights, o4, Math.max(1, activeSlots));
    }
    for (let i = 0; i < cdt.slitTwinPairs.length; i++) {
      const pair = cdt.slitTwinPairs[i];
      if (pair.plusVert < vertexCount && pair.minusVert < vertexCount) {
        const p4 = pair.plusVert * 4;
        const m4 = pair.minusVert * 4;
        for (let s = 0; s < 4; s++) {
          boneIndices[m4 + s] = boneIndices[p4 + s];
          boneWeights[m4 + s] = boneWeights[p4 + s];
        }
      }
    }

    // Post-BBW CoR Pivots (`corUV`, covering limb roots + all CREASE_JOINT_PAIRS incl. [0,7], [0,9], [12,2])
    const corUV = new Float32Array(vertexCount * 2).fill(-1);
    for (let vi = 0; vi < vertexCount; vi++) {
      const o4 = vi * 4;
      const w0 = boneWeights[o4];
      if (w0 >= 0.998) continue;

      let wArmL = 0;
      let wArmR = 0;
      let wLegL = 0;
      let wLegR = 0;
      let torsoWeightSum = 0;
      for (let s = 0; s < 4; s++) {
        const sw = boneWeights[o4 + s];
        if (sw <= 0.0005) break;
        const sb = boneIndices[o4 + s];
        if (isArmLBone(sb)) wArmL += sw;
        else if (isArmRBone(sb)) wArmR += sw;
        else if (isLegLBone(sb)) wLegL += sw;
        else if (isLegRBone(sb)) wLegR += sw;
        else if (isTorsoCoreBone(sb)) torsoWeightSum += sw;
      }
      const limbWeightSum = wArmL + wArmR + wLegL + wLegR;
      if (torsoWeightSum > 0.005 && limbWeightSum > 0.005) {
        let rootBoneIdx = 3;
        let bestLimbW = wArmL;
        if (wArmR > bestLimbW) {
          bestLimbW = wArmR;
          rootBoneIdx = 5;
        }
        if (wLegL > bestLimbW) {
          bestLimbW = wLegL;
          rootBoneIdx = 7;
        }
        if (wLegR > bestLimbW) {
          bestLimbW = wLegR;
          rootBoneIdx = 9;
        }
        const rStart = bones[rootBoneIdx].start;
        corUV[vi * 2] = Math.max(0, Math.min(1, rStart.x));
        corUV[vi * 2 + 1] = Math.max(0, Math.min(1, rStart.y));
        continue;
      }

      let cxSum = 0;
      let cySum = 0;
      let wPairSum = 0;
      for (let a = 0; a < 4; a++) {
        const wa = boneWeights[o4 + a];
        if (wa <= 0.0005) break;
        const ba = boneIndices[o4 + a];
        for (let b = a + 1; b < 4; b++) {
          const wb = boneWeights[o4 + b];
          if (wb <= 0.0005) break;
          const bb = boneIndices[o4 + b];
          if (!isLimbChainBone(ba) && !isLimbChainBone(bb) && !isCreaseJointPair(ba, bb) && !isConnectedBonePair(ba, bb)) continue;
          const jp = getSharedJointPivot(ba, bb);
          if (!jp) continue;
          const pw = wa * wb;
          cxSum += jp.x * pw;
          cySum += jp.y * pw;
          wPairSum += pw;
        }
      }
      if (wPairSum > 1e-6) {
        corUV[vi * 2] = Math.max(0, Math.min(1, cxSum / wPairSum));
        corUV[vi * 2 + 1] = Math.max(0, Math.min(1, cySum / wPairSum));
      }
    }

    // Z-sorted triangles (`triangleLayer` 0..5, lifting `diagPropOverlay` to layer 5)
    const regionToLayer = [4, 2, 5, 0, 3, 1];
    const regionToLayerMirrored = [4, 2, 0, 5, 1, 3];
    interface CdtTriSortItem {
      a: number;
      b: number;
      c: number;
      layer: number;
      layerMirrored: number;
      role: number;
      isSlit: number;
    }
    const isEdgeInAir = (u0: number, v0: number, u1: number, v1: number): boolean => {
      const steps = 6;
      for (let s = 1; s < steps; s++) {
        const t = s / steps;
        const su = u0 + (u1 - u0) * t;
        const sv = v0 + (v1 - v0) * t;
        const sx = Math.min(srcW - 1, Math.max(0, Math.floor(su * srcW)));
        const sy = Math.min(srcH - 1, Math.max(0, Math.floor(sv * srcH)));
        if (rgba[(sy * srcW + sx) * 4 + 3] < 14) return true;
      }
      return false;
    };

    let culledAirWebbingTriangles = 0;
    const keptCdtTriItems: CdtTriSortItem[] = [];

    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      const va = triVertsMutable[base];
      const vb = triVertsMutable[base + 1];
      const vc = triVertsMutable[base + 2];

      const uA = restUV[va * 2], vA = restUV[va * 2 + 1];
      const uB = restUV[vb * 2], vB = restUV[vb * 2 + 1];
      const uC = restUV[vc * 2], vC = restUV[vc * 2 + 1];

      const pA = vertPropTag[va];
      const pB = vertPropTag[vb];
      const pC = vertPropTag[vc];
      const propCount = (pA > 0 ? 1 : 0) + (pB > 0 ? 1 : 0) + (pC > 0 ? 1 : 0);

      // Check 1: Rigid prop air-gap bridging culling (Contract 2.1)
      if (propCount > 0 && propCount < 3) {
        let edgeCrossesAir = false;
        if ((pA > 0) !== (pB > 0) && isEdgeInAir(uA, vA, uB, vB)) edgeCrossesAir = true;
        if ((pB > 0) !== (pC > 0) && isEdgeInAir(uB, vB, uC, vC)) edgeCrossesAir = true;
        if ((pC > 0) !== (pA > 0) && isEdgeInAir(uC, vC, uA, vA)) edgeCrossesAir = true;

        const sup = classifyTriangleAlphaSupport(rgba, srcW, srcH, uA, vA, uB, vB, uC, vC, 8);
        if (edgeCrossesAir || sup.isPureAirOrWebbing || !hasOpaqueCentroidRgba(rgba, srcW, srcH, uA, vA, uB, vB, uC, vC, 4)) {
          culledAirWebbingTriangles++;
          continue;
        }
      }



      const r = triReg[t];
      const fRole = cdt.triangleRole[t];
      let layer = triIsDiagProp[t] > 0 ? 5 : fRole === 5 ? 0 : regionToLayer[r] ?? 2;
      let layerMirrored = triIsDiagProp[t] > 0 ? 5 : fRole === 5 ? 0 : regionToLayerMirrored[r] ?? 2;
      if (triIsDiagProp[t] === 0 && (fRole === 6 || fRole === 7 || fRole === 4)) {
        layer = Math.max(layer, 4);
        layerMirrored = Math.max(layerMirrored, 4);
      }
      keptCdtTriItems.push({
        a: va,
        b: vb,
        c: vc,
        layer,
        layerMirrored,
        role: fRole,
        isSlit: cdt.isZeroAreaSlit[t],
      });
    }

    const finalTriItems = keptCdtTriItems.length >= 4 ? keptCdtTriItems : (cdtTriCount > 0 ? Array.from({ length: cdtTriCount }, (_, t) => {
      const base = t * 3;
      const r = triReg[t];
      const fRole = cdt.triangleRole[t];
      let layer = triIsDiagProp[t] > 0 ? 5 : fRole === 5 ? 0 : regionToLayer[r] ?? 2;
      let layerMirrored = triIsDiagProp[t] > 0 ? 5 : fRole === 5 ? 0 : regionToLayerMirrored[r] ?? 2;
      return {
        a: triVertsMutable[base],
        b: triVertsMutable[base + 1],
        c: triVertsMutable[base + 2],
        layer,
        layerMirrored,
        role: fRole,
        isSlit: cdt.isZeroAreaSlit[t],
      };
    }) : []);

    const sortedNormal = [...finalTriItems].sort((t1, t2) => t1.layer - t2.layer);
    const sortedMirrored = [...finalTriItems].sort((t1, t2) => t1.layerMirrored - t2.layerMirrored);
    const finalTriCount = finalTriItems.length;
    const triangles = new Uint16Array(finalTriCount * 3);
    const triangleLayer = new Uint8Array(finalTriCount);
    const trianglesMirrored = new Uint16Array(finalTriCount * 3);
    const triangleRole = new Uint8Array(finalTriCount);
    const isZeroAreaSlit = new Uint8Array(finalTriCount);
    for (let i = 0; i < finalTriCount; i++) {
      triangles[i * 3] = sortedNormal[i].a;
      triangles[i * 3 + 1] = sortedNormal[i].b;
      triangles[i * 3 + 2] = sortedNormal[i].c;
      triangleLayer[i] = sortedNormal[i].layer;
      triangleRole[i] = sortedNormal[i].role;
      isZeroAreaSlit[i] = sortedNormal[i].isSlit;
      trianglesMirrored[i * 3] = sortedMirrored[i].a;
      trianglesMirrored[i * 3 + 1] = sortedMirrored[i].b;
      trianglesMirrored[i * 3 + 2] = sortedMirrored[i].c;
    }

    // Joint-Crease & Socket Cavity AO -> vertexShade / vertexShadeMirrored
    const socketCreases = [
      { x: armL.shoulder.x, y: armL.shoulder.y + 0.012, rad: 0.058 },
      { x: armR.shoulder.x, y: armR.shoulder.y + 0.012, rad: 0.058 },
      { x: legL.hip.x, y: legL.hip.y + 0.01, rad: 0.056 },
      { x: legR.hip.x, y: legR.hip.y + 0.01, rad: 0.056 },
      { x: anatomy.centerX, y: anatomy.hipV + 0.018, rad: 0.052 },
      { x: neckEndPt.x, y: neckEndPt.y, rad: 0.044 },
    ];
    const limbCreases = [
      { x: armL.elbow.x, y: armL.elbow.y, rad: 0.044 },
      { x: armR.elbow.x, y: armR.elbow.y, rad: 0.044 },
      { x: legL.knee.x, y: legL.knee.y, rad: 0.048 },
      { x: legR.knee.x, y: legR.knee.y, rad: 0.048 },
    ];
    const cavityAO = new Float32Array(vertexCount);
    for (let vi = 0; vi < vertexCount; vi++) {
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      let maxS = 0;
      for (let k = 0; k < socketCreases.length; k++) {
        const sc = socketCreases[k];
        const d = Math.hypot((u - sc.x) * aspect, v - sc.y);
        if (d < sc.rad) {
          const t = 1 - d / sc.rad;
          const s = t * t * (3 - 2 * t);
          if (s > maxS) maxS = s;
        }
      }
      let maxJ = 0;
      for (let k = 0; k < limbCreases.length; k++) {
        const lc = limbCreases[k];
        const d = Math.hypot((u - lc.x) * aspect, v - lc.y);
        if (d < lc.rad) {
          const t = 1 - d / lc.rad;
          const s = t * t * (3 - 2 * t);
          if (s > maxJ) maxJ = s;
        }
      }
      const ao = (1.0 - 0.09 * maxS) * (1.0 - 0.04 * maxJ);
      cavityAO[vi] = Math.max(0.90, Math.min(1.0, ao));
    }

    const buildSmoothShadeCdt = (mirrored: boolean): Float32Array => {
      let sh = new Float32Array(vertexCount);
      let shNext = new Float32Array(vertexCount);
      for (let vi = 0; vi < vertexCount; vi++) {
        const r = vertexRegion[vi];
        if (!mirrored) {
          sh[vi] = r === 3 || r === 5 ? 0.88 : r === 2 ? 1.03 : 1.0;
        } else {
          sh[vi] = r === 2 || r === 4 ? 0.88 : r === 3 ? 1.03 : 1.0;
        }
      }
      for (let iter = 0; iter < 6; iter++) {
        for (let vi = 0; vi < vertexCount; vi++) {
          const nbs = adjLists[vi];
          if (nbs.length === 0) {
            shNext[vi] = sh[vi];
            continue;
          }
          let s = sh[vi] * 0.5;
          const wNb = 0.5 / nbs.length;
          for (let k = 0; k < nbs.length; k++) s += sh[nbs[k]] * wNb;
          shNext[vi] = s;
        }
        const tmp = sh;
        sh = shNext;
        shNext = tmp;
      }
      for (let vi = 0; vi < vertexCount; vi++) {
        sh[vi] = Math.max(
          RENDER_PARITY_SPEC.SHADE_MIN,
          Math.min(RENDER_PARITY_SPEC.SHADE_MAX, sh[vi] * cavityAO[vi])
        );
      }
      return sh;
    };
    const vertexShade = buildSmoothShadeCdt(false);
    const vertexShadeMirrored = buildSmoothShadeCdt(true);

    // Crease Joint Data (`bulgeJoints` incl. hipL, hipR, neck) & ARAP vertexStiffness
    const creaseJointData = new Float32Array(vertexCount * 4);
    const vertexStiffness = new Float32Array(vertexCount);
    const pelvisEndV = anatomy.hipV - spineH * 0.28;

    for (let vi = 0; vi < vertexCount; vi++) {
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      const reg = vertexRegion[vi];
      const fRole = faceMetaUint16[vi * 2 + 1] as FacePartRole;
      const isRigidSkull =
        reg === 0 &&
        !isSeamVertex[vi] &&
        !slitTwinVertSet[vi] &&
        fRole !== 3 &&
        v <= neckEndPt.y - 0.045;
      const isRigidProp = vertPropTag[vi] === 1 || vertPropTag[vi] === 2;
      const inNeckCollar =
        (reg === 0 || (reg === 1 && Math.abs(u - neckEndPt.x) <= torsoHalfU * 0.72)) &&
        Math.abs(v - neckEndPt.y) < 0.045;

      let bestCreaseW = 0;
      let bestBx = 0;
      let bestBy = 0;
      let bestMaxB = 0;
      if (!isRigidSkull && !isRigidProp) {
        const o4 = vi * 4;
        const b0 = boneIndices[o4];
        const b1 = boneIndices[o4 + 1];
        for (let j = 0; j < bulgeJoints.length; j++) {
          const bj = bulgeJoints[j];
          const matchesRegion =
            reg === bj.reg ||
            ((bj.boneA === 13 || bj.boneA === 15 || bj.boneA === 0 || bj.boneA === 12) &&
              (b0 === bj.boneA || b0 === bj.boneB || b1 === bj.boneA || b1 === bj.boneB));
          if (!matchesRegion) continue;
          const rx = (u - bj.center.x) * aspect;
          const ry = v - bj.center.y;
          const d = Math.hypot(rx, ry);
          if (d >= bj.rad) continue;
          const t = 1 - d / bj.rad;
          const w = t * t * (3 - 2 * t);
          if (w > bestCreaseW) {
            let px = -bj.axis.y;
            let py = bj.axis.x;
            if (rx * px + ry * py < 0) {
              px = -px;
              py = -py;
            }
            const rLen = Math.hypot(rx, ry);
            const radX = rLen > 1e-5 ? rx / rLen : px;
            const radY = rLen > 1e-5 ? ry / rLen : py;
            let bx = px * 0.72 + radX * 0.28;
            let by = py * 0.72 + radY * 0.28;
            const bLen = Math.hypot(bx, by);
            if (bLen > 1e-5) {
              bx /= bLen;
              by /= bLen;
            } else {
              bx = px;
              by = py;
            }
            bestCreaseW = w;
            bestBx = bx;
            bestBy = by;
            bestMaxB = reg === 4 || reg === 5 ? 0 : bj.maxBulge;
          }
        }
      }
      creaseJointData[vi * 4 + 0] = bestCreaseW;
      creaseJointData[vi * 4 + 1] = bestBx;
      creaseJointData[vi * 4 + 2] = bestBy;
      creaseJointData[vi * 4 + 3] = bestMaxB;

      let nearJoint = Boolean(isSeamVertex[vi]);
      if (!nearJoint && reg === 4 && (Math.abs(v - legL.knee.y) <= kneeBandL || Math.abs(v - legL.ankle.y) <= ankleBandL || (v >= legL.ankle.y - 0.01 && Math.abs(u - legL.ball.x) <= 0.048))) nearJoint = true;
      if (!nearJoint && reg === 5 && (Math.abs(v - legR.knee.y) <= kneeBandR || Math.abs(v - legR.ankle.y) <= ankleBandR || (v >= legR.ankle.y - 0.01 && Math.abs(u - legR.ball.x) <= 0.048))) nearJoint = true;
      if (!nearJoint && reg === 2 && (Math.hypot((u - armL.elbow.x) * aspect, v - armL.elbow.y) <= 0.075 || Math.hypot((u - armL.wrist.x) * aspect, v - armL.wrist.y) <= 0.046)) nearJoint = true;
      if (!nearJoint && reg === 3 && (Math.hypot((u - armR.elbow.x) * aspect, v - armR.elbow.y) <= 0.075 || Math.hypot((u - armR.wrist.x) * aspect, v - armR.wrist.y) <= 0.046)) nearJoint = true;
      if (!nearJoint && reg === 1 && (Math.abs(v - pelvisEndV) <= 0.055 || Math.abs(v - lumbarV) <= 0.055 || v <= anatomy.headEndV + 0.05)) nearJoint = true;

      let stiff = 1.0;
      if (isRigidSkull || isRigidProp || effectiveRigidMechanical) {
        stiff = 3.0;
      } else if (inNeckCollar || nearJoint || bestCreaseW > 0.15) {
        stiff = 0.45;
      } else if (reg === 1 && boneWeights[vi * 4] >= 0.99) {
        stiff = 1.8;
      }
      vertexStiffness[vi] = Math.max(0.25, Math.min(4.0, stiff));
    }

    // Socket-Backing Inpainting + Directional Amodal Torso Fill behind Diagonal Prop Corridor
    const inpainted = inpaintBehindLimbSocketsRGBA(rgba, srcW, srcH, region, op, aw, ah, 14);
    let subPatches = inpainted.subPatches;
    let miniAtlas = inpainted.miniAtlas;
    let totalInpaintedPixels = inpainted.inpaintedPixels;

    if (hasDiagPropOverlay) {
      let minPx = srcW;
      let maxPx = -1;
      let minPy = srcH;
      let maxPy = -1;
      const fillXs: number[] = [];
      const fillYs: number[] = [];
      const fillRgba: number[] = [];

      const torsoMinPxX = Math.max(0, Math.floor((torsoLeftCol * srcW) / aw));
      const torsoMaxPxX = Math.min(srcW - 1, Math.ceil(((torsoRightCol + 1) * srcW) / aw));

      for (let py = 0; py < srcH; py++) {
        const ty = Math.min(ah - 1, Math.floor((py * ah) / srcH));
        const tRow = ty * aw;
        const pRow = py * srcW;
        for (let px = torsoMinPxX; px <= torsoMaxPxX; px++) {
          const tx = Math.min(aw - 1, Math.floor((px * aw) / srcW));
          if (diagPropOverlayMask[tRow + tx] === 0) continue;

          // Sample left and right clean torso flanks on this scanline
          let lx = -1;
          for (let x = px - 1; x >= torsoMinPxX; x--) {
            const stx = Math.min(aw - 1, Math.floor((x * aw) / srcW));
            const sIdx = tRow + stx;
            if (diagPropOverlayMask[sIdx] === 0 && region[sIdx] === 1 && topoInkBarrier[sIdx] === 0 && rgba[(pRow + x) * 4 + 3] >= 48) {
              lx = x;
              break;
            }
          }
          let rx = -1;
          for (let x = px + 1; x <= torsoMaxPxX; x++) {
            const stx = Math.min(aw - 1, Math.floor((x * aw) / srcW));
            const sIdx = tRow + stx;
            if (diagPropOverlayMask[sIdx] === 0 && region[sIdx] === 1 && topoInkBarrier[sIdx] === 0 && rgba[(pRow + x) * 4 + 3] >= 48) {
              rx = x;
              break;
            }
          }
          let fr = 0;
          let fgCol = 0;
          let fb = 0;
          if (lx >= 0 && rx >= 0) {
            const t = (px - lx) / Math.max(1, rx - lx);
            const lo = (pRow + lx) * 4;
            const ro = (pRow + rx) * 4;
            fr = Math.round(rgba[lo] * (1 - t) + rgba[ro] * t);
            fgCol = Math.round(rgba[lo + 1] * (1 - t) + rgba[ro + 1] * t);
            fb = Math.round(rgba[lo + 2] * (1 - t) + rgba[ro + 2] * t);
          } else if (lx >= 0) {
            const lo = (pRow + lx) * 4;
            fr = rgba[lo];
            fgCol = rgba[lo + 1];
            fb = rgba[lo + 2];
          } else if (rx >= 0) {
            const ro = (pRow + rx) * 4;
            fr = rgba[ro];
            fgCol = rgba[ro + 1];
            fb = rgba[ro + 2];
          } else {
            continue;
          }

          fillXs.push(px);
          fillYs.push(py);
          fillRgba.push((fr & 0xff) | ((fgCol & 0xff) << 8) | ((fb & 0xff) << 16) | (255 << 24));
          if (px < minPx) minPx = px;
          if (px > maxPx) maxPx = px;
          if (py < minPy) minPy = py;
          if (py > maxPy) maxPy = py;
        }
      }

      if (fillXs.length > 0) {
        const chestIdx = subPatches.findIndex((p) => p.role === 'chest');
        const prevChest = chestIdx >= 0 ? subPatches[chestIdx] : null;
        const nx0 = prevChest ? Math.min(prevChest.x, minPx) : minPx;
        const ny0 = prevChest ? Math.min(prevChest.y, minPy) : minPy;
        const nx1 = prevChest ? Math.max(prevChest.x + prevChest.w - 1, maxPx) : maxPx;
        const ny1 = prevChest ? Math.max(prevChest.y + prevChest.h - 1, maxPy) : maxPy;
        const nw = nx1 - nx0 + 1;
        const nh = ny1 - ny0 + 1;
        const mergedRgba = new Uint8ClampedArray(nw * nh * 4);
        let mergedCnt = 0;

        if (prevChest) {
          for (let ly = 0; ly < prevChest.h; ly++) {
            for (let lx = 0; lx < prevChest.w; lx++) {
              const so = (ly * prevChest.w + lx) * 4;
              if (prevChest.rgba[so + 3] === 0) continue;
              const dx = prevChest.x + lx - nx0;
              const dy = prevChest.y + ly - ny0;
              const doff = (dy * nw + dx) * 4;
              mergedRgba[doff] = prevChest.rgba[so];
              mergedRgba[doff + 1] = prevChest.rgba[so + 1];
              mergedRgba[doff + 2] = prevChest.rgba[so + 2];
              mergedRgba[doff + 3] = prevChest.rgba[so + 3];
              mergedCnt++;
            }
          }
        }
        for (let k = 0; k < fillXs.length; k++) {
          const dx = fillXs[k] - nx0;
          const dy = fillYs[k] - ny0;
          const doff = (dy * nw + dx) * 4;
          const wasEmpty = mergedRgba[doff + 3] === 0;
          const packed = fillRgba[k];
          mergedRgba[doff] = packed & 0xff;
          mergedRgba[doff + 1] = (packed >>> 8) & 0xff;
          mergedRgba[doff + 2] = (packed >>> 16) & 0xff;
          mergedRgba[doff + 3] = (packed >>> 24) & 0xff;
          if (wasEmpty) {
            mergedCnt++;
            totalInpaintedPixels++;
          }
        }
        const newChestPatch: SocketSubPatch = {
          role: 'chest',
          boneIndex: 1,
          x: nx0,
          y: ny0,
          w: nw,
          h: nh,
          rgba: mergedRgba,
          pixelCount: mergedCnt,
        };
        if (chestIdx >= 0) {
          subPatches = subPatches.map((p, idx) => (idx === chestIdx ? newChestPatch : p));
        } else {
          subPatches = [...subPatches, newChestPatch];
        }
        miniAtlas = packSubPatchesToMiniAtlas4Px(subPatches);
      }
    }

    return {
      vertexCount,
      headVertexCount: cdt.headVertexCount,
      restUV,
      boneIndices,
      boneWeights,
      boneIndices2: bbw.boneIndices2,
      boneWeights2: bbw.boneWeights2,
      corUV,
      vertexShade,
      vertexShadeMirrored,
      vertexRegion,
      triangles,
      triangleLayer,
      trianglesMirrored,
      triangleRole,
      isZeroAreaSlit,
      faceMetaUint16,
      psdDataFloat32,
      bones,
      footLeft: legL,
      footRight: legR,
      leftHasRigidProp: armL.hasRigidProp || vertPropTag.some((t) => t === 1),
      rightHasRigidProp: armR.hasRigidProp || vertPropTag.some((t) => t === 2),
      severedLoops,
      inkWatershedCuts,
      topologyResolution: { w: aw, h: ah },
      creatureClass: 'humanoid',
      headBoneIdx: 2,
      facialProfile,
      faceAuxAtlas: eyeInpaintRes.auxAtlas,
      normalMapScratchRgba: eyeInpaintRes.normalMapScratchRgba,
      isRobedHumanoid,
      isRigidMechanical: effectiveRigidMechanical,
      rigidAccessories: bbw.rigidAccessories,
      inpaintedSocketOnlyRgba: undefined,
      inpaintedSubPatches: subPatches.length > 0 ? subPatches : undefined,
      inpaintedMiniAtlas: miniAtlas,
      culledAirWebbingTriangles,
      inpaintedDims: totalInpaintedPixels > 0 ? { w: srcW, h: srcH } : undefined,
      inpaintedPixels: totalInpaintedPixels,
      disconnectedLimbIslands,
      disconnectedUnattachedIslands: bbw.disconnectedUnattachedIslands,
      meshCols,
      meshRows,
      sharedJointSeamEdges,
      airWebbingTriangles: 0,
      vertPropTag,
      creaseJointData,
      vertexStiffness,
    };
  }

  const cellActive = new Uint8Array(totalCells);
  const cellRegion = new Int8Array(totalCells).fill(-1);
  const cellHasProp = new Uint8Array(totalCells);
  const cellIsSplit = new Uint8Array(totalCells);
  const cellRegMask = new Uint8Array(totalCells);

  for (let cy = 0; cy < meshRows; cy++) {
    const sy0 = Math.floor(vLines[cy] * srcH);
    const sy1 = Math.max(sy0 + 1, Math.min(srcH, Math.ceil(vLines[cy + 1] * srcH)));
    const ty0 = Math.floor(vLines[cy] * ah);
    const ty1 = Math.max(ty0 + 1, Math.min(ah, Math.ceil(vLines[cy + 1] * ah)));
    const cellV = (vLines[cy] + vLines[cy + 1]) * 0.5;
    for (let cx = 0; cx < meshCols; cx++) {
      const sx0 = Math.floor(uLines[cx] * srcW);
      const sx1 = Math.max(sx0 + 1, Math.min(srcW, Math.ceil(uLines[cx + 1] * srcW)));
      const tx0 = Math.floor(uLines[cx] * aw);
      const tx1 = Math.max(tx0 + 1, Math.min(aw, Math.ceil(uLines[cx + 1] * aw)));

      let hasAlpha = false;
      let isOpenHeadInterior = false;
      for (let y = sy0; y < sy1 && !hasAlpha; y++) {
        const row = y * srcW;
        for (let x = sx0; x < sx1; x++) {
          if (rgba[(row + x) * 4 + 3] > 14) {
            hasAlpha = true;
            break;
          }
        }
      }
      // FC-12: Exempt openHead (isTransparentLineart === true) interior head cells from alpha > 14 skip
      if (!hasAlpha && facialProfile.isTransparentLineart) {
        const cellU = (uLines[cx] + uLines[cx + 1]) * 0.5;
        const cellV = (vLines[cy] + vLines[cy + 1]) * 0.5;
        const hb = facePlan.headBoundsUV;
        if (cellU >= hb.minU && cellU <= hb.maxU && cellV >= hb.minV && cellV <= hb.maxV) {
          const gx = Math.max(0, Math.min(aw - 1, Math.floor(cellU * aw)));
          const gy = Math.max(0, Math.min(ah - 1, Math.floor(cellV * ah)));
          if (!ext[gy * aw + gx]) {
            hasAlpha = true;
            isOpenHeadInterior = true;
          }
        }
      }
      if (!hasAlpha) continue;

      const cIdx = cy * meshCols + cx;
      cellActive[cIdx] = 1;

      const rCnt = [0, 0, 0, 0, 0, 0];
      let propL = 0;
      let propR = 0;
      let mask = 0;
      for (let ty = ty0; ty < ty1; ty++) {
        for (let tx = tx0; tx < tx1; tx++) {
          const ti = ty * aw + tx;
          if (!op[ti]) continue;
          const r = region[ti];
          if (r >= 0 && r < 6) {
            rCnt[r]++;
            mask |= 1 << r;
          }
          if (r === 2 && armL.hasRigidProp && armL.distFromSh[ti] >= armL.propDistThreshold) propL++;
          if (r === 3 && armR.hasRigidProp && armR.distFromSh[ti] >= armR.propDistThreshold) propR++;
        }
      }
      let bestR = -1;
      let bestC = 0;
      for (let r = 0; r < 6; r++) {
        if (rCnt[r] > bestC) {
          bestC = rCnt[r];
          bestR = r;
        }
      }
      if (isOpenHeadInterior) {
        bestR = 0;
        mask |= 1;
      } else if (bestR === -1) {
        const mtX = Math.min(aw - 1, Math.floor(((uLines[cx] + uLines[cx + 1]) * 0.5) * aw));
        const mtY = Math.min(ah - 1, Math.floor(cellV * ah));
        const nearR = region[mtY * aw + mtX];
        bestR = nearR >= 0 ? nearR : 1;
        mask |= 1 << bestR;
      }
      cellRegion[cIdx] = bestR;
      cellRegMask[cIdx] = mask;
      if (propL > 0) cellHasProp[cIdx] = 1;
      else if (propR > 0) cellHasProp[cIdx] = 2;

      let hasConflict = false;
      for (let rA = 0; rA < 6 && !hasConflict; rA++) {
        if (!(mask & (1 << rA))) continue;
        for (let rB = rA + 1; rB < 6; rB++) {
          if (!(mask & (1 << rB))) continue;
          if (!allowedCrossPair(rA, rB, cellV)) {
            hasConflict = true;
            break;
          }
        }
      }
      if (hasConflict) {
        cellIsSplit[cIdx] = 1;
      }
    }
  }

  const canCellsConnect = (cx1: number, cy1: number, cx2: number, cy2: number): boolean => {
    const c1 = cy1 * meshCols + cx1;
    const c2 = cy2 * meshCols + cx2;
    if (!cellActive[c1] || !cellActive[c2]) return false;
    if (cellIsSplit[c1] || cellIsSplit[c2]) return false;
    const r1 = cellRegion[c1];
    const r2 = cellRegion[c2];
    const midV = (vLines[cy1] + vLines[cy2 + 1]) * 0.5;
    if (!allowedCrossPair(r1, r2, midV)) return false;

    if (cx2 === cx1 + 1 && cy2 === cy1) {
      const bx = Math.max(1, Math.min(aw - 1, Math.round(uLines[cx1 + 1] * aw)));
      const ty0 = Math.max(0, Math.floor(vLines[cy1] * ah) - 1);
      const ty1 = Math.min(ah - 1, Math.ceil(vLines[cy1 + 1] * ah));
      for (let ty = ty0; ty <= ty1; ty++) {
        if (canStepTopo(bx - 1, ty, bx, ty)) return true;
      }
      return false;
    }
    if (cy2 === cy1 + 1 && cx2 === cx1) {
      const by = Math.max(1, Math.min(ah - 1, Math.round(vLines[cy1 + 1] * ah)));
      const tx0 = Math.max(0, Math.floor(uLines[cx1] * aw) - 1);
      const tx1 = Math.min(aw - 1, Math.ceil(uLines[cx1 + 1] * aw));
      for (let tx = tx0; tx <= tx1; tx++) {
        if (canStepTopo(tx, by - 1, tx, by)) return true;
      }
      return false;
    }
    return false;
  };

  /** Checks whether region `reg` connects topologically across vertical grid line `uLines[cxLeft + 1]` across Pass-A & Pass-B neighbors */
  const regionConnectsHoriz = (cxLeft: number, cyRow: number, reg: number): boolean => {
    const cL = cyRow * meshCols + cxLeft;
    const cR = cL + 1;
    if (!cellActive[cL] || !cellActive[cR]) return false;
    const hasRegL = cellIsSplit[cL] ? (cellRegMask[cL] & (1 << reg)) !== 0 : cellRegion[cL] === reg;
    const hasRegR = cellIsSplit[cR] ? (cellRegMask[cR] & (1 << reg)) !== 0 : cellRegion[cR] === reg;
    if (!hasRegL || !hasRegR) return false;

    const bx = Math.max(1, Math.min(aw - 1, Math.round(uLines[cxLeft + 1] * aw)));
    const ty0 = Math.max(0, Math.floor(vLines[cyRow] * ah) - 1);
    const ty1 = Math.min(ah - 1, Math.ceil(vLines[cyRow + 1] * ah));
    for (let ty = ty0; ty <= ty1; ty++) {
      if (!canStepTopo(bx - 1, ty, bx, ty)) continue;
      if (region[ty * aw + (bx - 1)] === reg || region[ty * aw + bx] === reg) {
        return true;
      }
    }
    return false;
  };

  /** Checks whether region `reg` connects topologically across horizontal grid line `vLines[cyTop + 1]` across Pass-A & Pass-B neighbors */
  const regionConnectsVert = (cxCol: number, cyTop: number, reg: number): boolean => {
    const cT = cyTop * meshCols + cxCol;
    const cB = cT + meshCols;
    if (!cellActive[cT] || !cellActive[cB]) return false;
    const hasRegT = cellIsSplit[cT] ? (cellRegMask[cT] & (1 << reg)) !== 0 : cellRegion[cT] === reg;
    const hasRegB = cellIsSplit[cB] ? (cellRegMask[cB] & (1 << reg)) !== 0 : cellRegion[cB] === reg;
    if (!hasRegT || !hasRegB) return false;

    const by = Math.max(1, Math.min(ah - 1, Math.round(vLines[cyTop + 1] * ah)));
    const tx0 = Math.max(0, Math.floor(uLines[cxCol] * aw) - 1);
    const tx1 = Math.min(aw - 1, Math.ceil(uLines[cxCol + 1] * aw));
    for (let tx = tx0; tx <= tx1; tx++) {
      if (!canStepTopo(tx, by - 1, tx, by)) continue;
      if (region[(by - 1) * aw + tx] === reg || region[by * aw + tx] === reg) {
        return true;
      }
    }
    return false;
  };

  // Union-Find over 4 local corners per Pass-A cell: TL=0, TR=1, BL=2, BR=3
  const ufParent = new Int32Array(totalCells * 4);
  for (let i = 0; i < ufParent.length; i++) ufParent[i] = i;
  const ufFind = (a: number): number => {
    let r = a;
    while (ufParent[r] !== r) r = ufParent[r];
    let cur = a;
    while (cur !== r) {
      const nxt = ufParent[cur];
      ufParent[cur] = r;
      cur = nxt;
    }
    return r;
  };
  const ufUnion = (a: number, b: number) => {
    const ra = ufFind(a);
    const rb = ufFind(b);
    if (ra !== rb) ufParent[rb] = ra;
  };

  let sharedJointSeamEdges = 0;
  for (let cy = 0; cy < meshRows; cy++) {
    for (let cx = 0; cx < meshCols; cx++) {
      const c1 = cy * meshCols + cx;
      if (!cellActive[c1] || cellIsSplit[c1]) continue;
      if (cx + 1 < meshCols && canCellsConnect(cx, cy, cx + 1, cy)) {
        const c2 = cy * meshCols + (cx + 1);
        ufUnion(c1 * 4 + 1, c2 * 4 + 0);
        ufUnion(c1 * 4 + 3, c2 * 4 + 2);
        if (cellRegion[c1] !== cellRegion[c2]) sharedJointSeamEdges++;
      }
      if (cy + 1 < meshRows && canCellsConnect(cx, cy, cx, cy + 1)) {
        const c2 = (cy + 1) * meshCols + cx;
        ufUnion(c1 * 4 + 2, c2 * 4 + 0);
        ufUnion(c1 * 4 + 3, c2 * 4 + 1);
        if (cellRegion[c1] !== cellRegion[c2]) sharedJointSeamEdges++;
      }
    }
  }

  const rootToVert = new Int32Array(totalCells * 4).fill(-1);
  const restUVList: number[] = [];
  const vertRegionVotes: number[][] = [];
  const vertPropTag: number[] = [];
  const gridVertByRegion = new Map<string, number>();
  // Unified spatial pool per region `0..5` so same-region vertices within `weldEps` ALWAYS fuse to 1 vertex ID!
  const regionVertLists: number[][] = [[], [], [], [], [], []];
  const weldEpsU = Math.max(1e-4, 0.75 / srcW);
  const weldEpsV = Math.max(1e-4, 0.75 / srcH);

  const registerVertInRegion = (vid: number, r: number) => {
    if (r < 0 || r >= 6) return;
    if (vertRegionVotes[vid][r] === 0) {
      regionVertLists[r].push(vid);
    }
    vertRegionVotes[vid][r]++;
  };

  const getVertId = (cellIdx: number, corner: 0 | 1 | 2 | 3, cx: number, cy: number): number => {
    const root = ufFind(cellIdx * 4 + corner);
    let vid = rootToVert[root];
    const gx = cx + (corner === 1 || corner === 3 ? 1 : 0);
    const gy = cy + (corner === 2 || corner === 3 ? 1 : 0);
    const r = cellRegion[cellIdx];
    if (vid === -1 && r >= 0 && r < 6) {
      const existingSameReg = gridVertByRegion.get(`${gx},${gy},${r}`);
      if (existingSameReg !== undefined) {
        vid = existingSameReg;
        rootToVert[root] = vid;
      }
    }
    if (vid === -1) {
      vid = restUVList.length >> 1;
      rootToVert[root] = vid;
      restUVList.push(uLines[gx], vLines[gy]);
      vertRegionVotes.push([0, 0, 0, 0, 0, 0]);
      vertPropTag.push(0);
    }
    if (r >= 0 && r < 6) {
      registerVertInRegion(vid, r);
      gridVertByRegion.set(`${gx},${gy},${r}`, vid);
    }
    if (cellHasProp[cellIdx] > 0) vertPropTag[vid] = cellHasProp[cellIdx];
    return vid;
  };

  const regionToLayer = [4, 2, 5, 0, 3, 1];
  const regionToLayerMirrored = [4, 2, 0, 5, 1, 3];

  interface RawTri {
    a: number;
    b: number;
    c: number;
    reg: number;
    layer: number;
    layerMirrored: number;
  }
  const rawTris: RawTri[] = [];

  // Pass A: Emit manifold cells; choose silhouette-hugging diagonal on boundary cells so outer air half culls cleanly!
  for (let cy = 0; cy < meshRows; cy++) {
    for (let cx = 0; cx < meshCols; cx++) {
      const cIdx = cy * meshCols + cx;
      if (!cellActive[cIdx] || cellIsSplit[cIdx]) continue;
      const vTL = getVertId(cIdx, 0, cx, cy);
      const vTR = getVertId(cIdx, 1, cx, cy);
      const vBL = getVertId(cIdx, 2, cx, cy);
      const vBR = getVertId(cIdx, 3, cx, cy);

      const reg = Math.max(0, cellRegion[cIdx]);
      const layer = regionToLayer[reg];
      const layerMirrored = regionToLayerMirrored[reg];

      const opTL = sampleBilinearAlpha(rgba, srcW, srcH, uLines[cx], vLines[cy]) > 14 ? 1 : 0;
      const opTR = sampleBilinearAlpha(rgba, srcW, srcH, uLines[cx + 1], vLines[cy]) > 14 ? 1 : 0;
      const opBL = sampleBilinearAlpha(rgba, srcW, srcH, uLines[cx], vLines[cy + 1]) > 14 ? 1 : 0;
      const opBR = sampleBilinearAlpha(rgba, srcW, srcH, uLines[cx + 1], vLines[cy + 1]) > 14 ? 1 : 0;
      const cornerSum = opTL + opTR + opBL + opBR;

      let useTLtoBR = ((cx + cy) & 1) === 0;
      if (cornerSum === 1) {
        // Isolate the single opaque corner into its own triangle so the opposite empty half culls cleanly
        if (opTL === 1 || opBR === 1) useTLtoBR = false; // TR-BL diagonal isolates TL and BR
        else useTLtoBR = true; // TL-BR diagonal isolates TR and BL
      } else if (cornerSum === 3) {
        // Isolate the single empty corner so it culls without taking opaque interior with it
        if (opTL === 0 || opBR === 0) useTLtoBR = false;
        else useTLtoBR = true;
      }

      if (useTLtoBR) {
        rawTris.push({ a: vTL, b: vTR, c: vBR, reg, layer, layerMirrored });
        rawTris.push({ a: vTL, b: vBR, c: vBL, reg, layer, layerMirrored });
      } else {
        rawTris.push({ a: vTL, b: vTR, c: vBL, reg, layer, layerMirrored });
        rawTris.push({ a: vTR, b: vBR, c: vBL, reg, layer, layerMirrored });
      }
    }
  }

  // Pass B: Exact per-region clipped sub-quads welded strictly within same-region `(quantU, quantV, regionId)` pool
  const allocSubVert = (rawU: number, rawV: number, r: number, propTag: number, _unused?: boolean): number => {
    let u = rawU;
    let v = rawV;
    const igx = findAxisCell(uLines, u);
    const igy = findAxisCell(vLines, v);
    const candX = Math.abs(u - uLines[igx]) <= Math.abs(u - uLines[igx + 1]) ? igx : igx + 1;
    const candY = Math.abs(v - vLines[igy]) <= Math.abs(v - vLines[igy + 1]) ? igy : igy + 1;
    const onGridX = Math.abs(u - uLines[candX]) <= weldEpsU;
    const onGridY = Math.abs(v - vLines[candY]) <= weldEpsV;
    if (onGridX) u = uLines[candX];
    if (onGridY) v = vLines[candY];

    if (onGridX && onGridY) {
      const exactGrid = gridVertByRegion.get(`${candX},${candY},${r}`);
      if (exactGrid !== undefined) {
        if (propTag > 0) vertPropTag[exactGrid] = propTag;
        return exactGrid;
      }
    }

    // Search unified region pool (covers Pass-A & Pass-B vertices of region `r`!)
    const pool = regionVertLists[r];
    for (let i = 0; i < pool.length; i++) {
      const candVid = pool[i];
      if (
        Math.abs(restUVList[candVid * 2] - u) <= weldEpsU &&
        Math.abs(restUVList[candVid * 2 + 1] - v) <= weldEpsV
      ) {
        if (propTag > 0) vertPropTag[candVid] = propTag;
        return candVid;
      }
    }

    const vid = restUVList.length >> 1;
    restUVList.push(u, v);
    vertRegionVotes.push([0, 0, 0, 0, 0, 0]);
    vertPropTag.push(propTag);
    registerVertInRegion(vid, r);
    if (onGridX && onGridY) {
      gridVertByRegion.set(`${candX},${candY},${r}`, vid);
    }
    return vid;
  };

  for (let cy = 0; cy < meshRows; cy++) {
    const sy0 = Math.floor(vLines[cy] * srcH);
    const sy1 = Math.max(sy0 + 1, Math.min(srcH, Math.ceil(vLines[cy + 1] * srcH)));
    for (let cx = 0; cx < meshCols; cx++) {
      const cIdx = cy * meshCols + cx;
      if (!cellActive[cIdx] || !cellIsSplit[cIdx]) continue;
      const sx0 = Math.floor(uLines[cx] * srcW);
      const sx1 = Math.max(sx0 + 1, Math.min(srcW, Math.ceil(uLines[cx + 1] * srcW)));
      const mask = cellRegMask[cIdx];

      for (let r = 0; r < 6; r++) {
        if (!(mask & (1 << r))) continue;
        let minPx = sx1;
        let maxPx = sx0 - 1;
        let minPy = sy1;
        let maxPy = sy0 - 1;
        let rPropTag = 0;
        for (let y = sy0; y < sy1; y++) {
          const ty = Math.min(ah - 1, Math.floor((y * ah) / srcH));
          const row = y * srcW;
          for (let x = sx0; x < sx1; x++) {
            if (rgba[(row + x) * 4 + 3] <= 18) continue;
            const tx = Math.min(aw - 1, Math.floor((x * aw) / srcW));
            const ti = ty * aw + tx;
            if (region[ti] !== r) continue;
            if (x < minPx) minPx = x;
            if (x > maxPx) maxPx = x;
            if (y < minPy) minPy = y;
            if (y > maxPy) maxPy = y;
            if (r === 2 && armL.hasRigidProp && armL.distFromSh[ti] >= armL.propDistThreshold) rPropTag = 1;
            if (r === 3 && armR.hasRigidProp && armR.distFromSh[ti] >= armR.propDistThreshold) rPropTag = 2;
          }
        }
        if (maxPx < minPx || maxPy < minPy) continue;

        const hasSameLeft = cx > 0 && regionConnectsHoriz(cx - 1, cy, r);
        const hasSameRight = cx + 1 < meshCols && regionConnectsHoriz(cx, cy, r);
        const hasSameUp = cy > 0 && regionConnectsVert(cx, cy - 1, r);
        const hasSameDown = cy + 1 < meshRows && regionConnectsVert(cx, cy, r);

        const sliverU = Math.max(0.006, 1.6 / srcW);
        const sliverV = Math.max(0.006, 1.6 / srcH);
        let u0 = hasSameLeft ? uLines[cx] : Math.max(uLines[cx], minPx / srcW);
        let u1 = hasSameRight ? uLines[cx + 1] : Math.min(uLines[cx + 1], (maxPx + 1) / srcW);
        let v0 = hasSameUp ? vLines[cy] : Math.max(vLines[cy], minPy / srcH);
        let v1 = hasSameDown ? vLines[cy + 1] : Math.min(vLines[cy + 1], (maxPy + 1) / srcH);
        if (u0 - uLines[cx] > 0 && u0 - uLines[cx] < sliverU && uLines[cx + 1] - uLines[cx] > sliverU * 2.2) u0 = uLines[cx];
        if (uLines[cx + 1] - u1 > 0 && uLines[cx + 1] - u1 < sliverU && uLines[cx + 1] - uLines[cx] > sliverU * 2.2) u1 = uLines[cx + 1];
        if (v0 - vLines[cy] > 0 && v0 - vLines[cy] < sliverV && vLines[cy + 1] - vLines[cy] > sliverV * 2.2) v0 = vLines[cy];
        if (vLines[cy + 1] - v1 > 0 && vLines[cy + 1] - v1 < sliverV && vLines[cy + 1] - vLines[cy] > sliverV * 2.2) v1 = vLines[cy + 1];
        if (u1 - u0 < 1e-4 || v1 - v0 < 1e-4) continue;

        const vTL = allocSubVert(u0, v0, r, rPropTag, hasSameLeft || hasSameUp);
        const vTR = allocSubVert(u1, v0, r, rPropTag, hasSameRight || hasSameUp);
        const vBL = allocSubVert(u0, v1, r, rPropTag, hasSameLeft || hasSameDown);
        const vBR = allocSubVert(u1, v1, r, rPropTag, hasSameRight || hasSameDown);

        const layer = regionToLayer[r];
        const layerMirrored = regionToLayerMirrored[r];
        if (((cx + cy) & 1) === 0) {
          if (vTL !== vTR && vTR !== vBR && vBR !== vTL) {
            rawTris.push({ a: vTL, b: vTR, c: vBR, reg: r, layer, layerMirrored });
          }
          if (vTL !== vBR && vBR !== vBL && vBL !== vTL) {
            rawTris.push({ a: vTL, b: vBR, c: vBL, reg: r, layer, layerMirrored });
          }
        } else {
          if (vTL !== vTR && vTR !== vBL && vBL !== vTL) {
            rawTris.push({ a: vTL, b: vTR, c: vBL, reg: r, layer, layerMirrored });
          }
          if (vTR !== vBR && vBR !== vBL && vBL !== vTR) {
            rawTris.push({ a: vTR, b: vBR, c: vBL, reg: r, layer, layerMirrored });
          }
        }
      }
    }
  }

  // Pass B.5: Euclidean `< 0.80 px` Seam & Same-Region Vertex Welder (`unweldedSeamPairs === 0`!)
  {
    const preVertCount = restUVList.length >> 1;
    const remapSameReg = new Int32Array(preVertCount);
    const bestRegOf = new Uint8Array(preVertCount);
    for (let vi = 0; vi < preVertCount; vi++) {
      remapSameReg[vi] = vi;
      const votes = vertRegionVotes[vi];
      let bestR = 1;
      let bestV = -1;
      for (let r = 0; r < 6; r++) {
        if (votes[r] > bestV) {
          bestV = votes[r];
          bestR = r;
        }
      }
      bestRegOf[vi] = bestR;
    }

    const isNearSeveredLoop = (u: number, v: number): boolean => {
      for (let k = 0; k < severedLoops.length; k++) {
        const sl = severedLoops[k];
        if (
          u >= sl.holeMinU - 0.03 &&
          u <= sl.holeMaxU + 0.03 &&
          v >= sl.holeMinV - 0.03 &&
          v <= sl.holeMaxV + 0.03
        ) {
          return true;
        }
      }
      return false;
    };

    const isInJointSeamZone = (u: number, v: number, rA: number, rB: number): boolean => {
      if (rA === rB) return true;
      const gx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
      const gy = Math.max(0, Math.min(ah - 1, Math.round(v * (ah - 1))));
      for (let dy = -1; dy <= 1; dy++) {
        const ny = gy + dy;
        if (ny < 0 || ny >= ah) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = gx + dx;
          if (nx >= 0 && nx < aw && slitTouch[ny * aw + nx]) {
            return false;
          }
        }
      }
      if (allowedCrossPair(rA, rB, v)) return true;
      const lo = Math.min(rA, rB);
      const hi = Math.max(rA, rB);
      const rad = 0.072;
      if (lo === 0 && hi === 1) {
        return Math.hypot(u - anatomy.neckX, v - anatomy.headEndV) <= rad;
      }
      if (lo === 1 && hi === 2) {
        return Math.hypot(u - armL.shoulder.x, v - armL.shoulder.y) <= rad;
      }
      if (lo === 1 && hi === 3) {
        return Math.hypot(u - armR.shoulder.x, v - armR.shoulder.y) <= rad;
      }
      if (lo === 1 && hi === 4) {
        return Math.hypot(u - legL.hip.x, v - legL.hip.y) <= rad;
      }
      if (lo === 1 && hi === 5) {
        return Math.hypot(u - legR.hip.x, v - legR.hip.y) <= rad;
      }
      return false;
    };

    const findCanon = (v: number): number => {
      let r = v;
      while (remapSameReg[r] !== r) r = remapSameReg[r];
      return r;
    };

    const weldPxSq = 0.8 * 0.8;
    for (let vi = 0; vi < preVertCount; vi++) {
      if (remapSameReg[vi] !== vi) continue;
      const uA = restUVList[vi * 2];
      const vA = restUVList[vi * 2 + 1];
      if (isNearSeveredLoop(uA, vA)) continue;
      const rA = bestRegOf[vi];

      for (let vj = vi + 1; vj < preVertCount; vj++) {
        const cj = findCanon(vj);
        if (cj === vi) continue;
        const uB = restUVList[cj * 2];
        const vB = restUVList[cj * 2 + 1];
        const dxPx = (uA - uB) * srcW;
        if (Math.abs(dxPx) > 0.8) continue;
        const dyPx = (vA - vB) * srcH;
        if (Math.abs(dyPx) > 0.8) continue;
        if (dxPx * dxPx + dyPx * dyPx > weldPxSq) continue;
        if (isNearSeveredLoop(uB, vB)) continue;
        const rB = bestRegOf[cj];
        if (!isInJointSeamZone((uA + uB) * 0.5, (vA + vB) * 0.5, rA, rB)) continue;

        remapSameReg[cj] = vi;
        for (let r = 0; r < 6; r++) vertRegionVotes[vi][r] += vertRegionVotes[cj][r];
        if (vertPropTag[cj] > 0) vertPropTag[vi] = vertPropTag[cj];
        if (rA !== rB) sharedJointSeamEdges++;
      }
    }

    for (let i = 0; i < rawTris.length; i++) {
      rawTris[i].a = findCanon(rawTris[i].a);
      rawTris[i].b = findCanon(rawTris[i].b);
      rawTris[i].c = findCanon(rawTris[i].c);
    }
  }

  // Pass C: Collinear Steiner Midpoint Fan Edge Splitting -> GUARANTEES 0 T-Junctions across Pass-A & Pass-B!
  {
    const steinerPerpEps = 2e-4;
    const steinerTEps = 1e-3;
    const totalVertsNow = restUVList.length >> 1;

    const vertMask = new Uint8Array(totalVertsNow);
    for (let vi = 0; vi < totalVertsNow; vi++) {
      let m = 0;
      const votes = vertRegionVotes[vi];
      for (let r = 0; r < 6; r++) {
        if (votes[r] > 0) m |= 1 << r;
      }
      vertMask[vi] = m;
    }

    for (let splitPass = 0; splitPass < 4; splitPass++) {
      let splitAny = false;
      const nextTris: RawTri[] = [];

      for (let ti = 0; ti < rawTris.length; ti++) {
        const tri = rawTris[ti];
        if (tri.a === tri.b || tri.b === tri.c || tri.c === tri.a) continue;
        const verts: [number, number, number] = [tri.a, tri.b, tri.c];
        let didSplitTri = false;

        for (let ei = 0; ei < 3; ei++) {
          const va = verts[ei];
          const vb = verts[(ei + 1) % 3];
          const vc = verts[(ei + 2) % 3];

          const ax = restUVList[va * 2];
          const ay = restUVList[va * 2 + 1];
          const bx = restUVList[vb * 2];
          const by = restUVList[vb * 2 + 1];
          const dx = bx - ax;
          const dy = by - ay;
          const lenSq = dx * dx + dy * dy;
          if (lenSq < 1e-9) continue;

          const minEx = Math.min(ax, bx) - steinerPerpEps;
          const maxEx = Math.max(ax, bx) + steinerPerpEps;
          const minEy = Math.min(ay, by) - steinerPerpEps;
          const maxEy = Math.max(ay, by) + steinerPerpEps;
          const sharedEdgeMask = (1 << tri.reg) | (vertMask[va] & vertMask[vb]);

          let mids: Array<{ vid: number; t: number }> | null = null;
          for (let vm = 0; vm < totalVertsNow; vm++) {
            if (vm === va || vm === vb || vm === vc) continue;
            if ((vertMask[vm] & sharedEdgeMask) === 0) continue;
            const mx = restUVList[vm * 2];
            if (mx < minEx || mx > maxEx) continue;
            const my = restUVList[vm * 2 + 1];
            if (my < minEy || my > maxEy) continue;

            const t = ((mx - ax) * dx + (my - ay) * dy) / lenSq;
            if (t <= steinerTEps || t >= 1 - steinerTEps) continue;
            const px = ax + dx * t;
            const py = ay + dy * t;
            const dPerpSq = (mx - px) * (mx - px) + (my - py) * (my - py);
            if (dPerpSq <= steinerPerpEps * steinerPerpEps) {
              if (!mids) mids = [];
              mids.push({ vid: vm, t });
            }
          }

          if (mids && mids.length > 0) {
            mids.sort((m1, m2) => m1.t - m2.t);
            let prevV = va;
            for (let k = 0; k < mids.length; k++) {
              const curV = mids[k].vid;
              if (curV !== prevV && curV !== vc) {
                nextTris.push({
                  a: prevV,
                  b: curV,
                  c: vc,
                  reg: tri.reg,
                  layer: tri.layer,
                  layerMirrored: tri.layerMirrored,
                });
                prevV = curV;
              }
            }
            if (prevV !== vb && vb !== vc) {
              nextTris.push({
                a: prevV,
                b: vb,
                c: vc,
                reg: tri.reg,
                layer: tri.layer,
                layerMirrored: tri.layerMirrored,
              });
            }
            didSplitTri = true;
            splitAny = true;
            break;
          }
        }

        if (!didSplitTri) {
          nextTris.push(tri);
        }
      }

      rawTris.length = 0;
      for (let i = 0; i < nextTris.length; i++) rawTris.push(nextTris[i]);
      if (!splitAny) break;
    }
  }

  // Pass D: Strict Centroid-Opaque (`alpha >= 4`) Culling (`transparentCentroidTris === 0` & `0` T-junctions!)
  let culledAirWebbingTriangles = 0;
  const keptTris: RawTri[] = [];
  const rejectedByReg: RawTri[][] = [[], [], [], [], [], []];
  const keptCountByReg = [0, 0, 0, 0, 0, 0];
  const hadRawByReg = [0, 0, 0, 0, 0, 0];

  for (let i = 0; i < rawTris.length; i++) {
    const t = rawTris[i];
    if (t.a === t.b || t.b === t.c || t.c === t.a) {
      culledAirWebbingTriangles++;
      continue;
    }
    const u0 = restUVList[t.a * 2];
    const v0 = restUVList[t.a * 2 + 1];
    const u1 = restUVList[t.b * 2];
    const v1 = restUVList[t.b * 2 + 1];
    const u2 = restUVList[t.c * 2];
    const v2 = restUVList[t.c * 2 + 1];
    const area2 = Math.abs((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0));
    if (area2 < 1e-9) {
      culledAirWebbingTriangles++;
      continue;
    }
    hadRawByReg[t.reg]++;
    const sup = classifyTriangleAlphaSupport(rgba, srcW, srcH, u0, v0, u1, v1, u2, v2, 8);
    if (sup.isPureAirOrWebbing) {
      culledAirWebbingTriangles++;
      continue;
    }
    if (hasOpaqueCentroidRgba(rgba, srcW, srcH, u0, v0, u1, v1, u2, v2, 4)) {
      keptTris.push(t);
      keptCountByReg[t.reg]++;
    } else {
      culledAirWebbingTriangles++;
      rejectedByReg[t.reg].push(t);
    }
  }

  // Fallback ONLY if an ultra-thin 1px region lost 100% of its triangles: split strictly deep interior (`minBary >= 0.22`)
  for (let r = 0; r < 6; r++) {
    if (hadRawByReg[r] === 0 || keptCountByReg[r] > 0) continue;
    for (const t of rejectedByReg[r]) {
      const u0 = restUVList[t.a * 2], v0 = restUVList[t.a * 2 + 1];
      const u1 = restUVList[t.b * 2], v1 = restUVList[t.b * 2 + 1];
      const u2 = restUVList[t.c * 2], v2 = restUVList[t.c * 2 + 1];
      const anc = findInteriorOpaqueAnchorUV(rgba, srcW, srcH, u0, v0, u1, v1, u2, v2, 8);
      if (!anc) continue;
      const vm = restUVList.length >> 1;
      restUVList.push(anc.u, anc.v);
      const votes = [0, 0, 0, 0, 0, 0];
      votes[r] = 2;
      vertRegionVotes.push(votes);
      vertPropTag.push(vertPropTag[t.a] || vertPropTag[t.b] || vertPropTag[t.c]);
      for (const [sa, sb, sc] of [[t.a, t.b, vm], [t.b, t.c, vm], [t.c, t.a, vm]] as Array<[number, number, number]>) {
        const su0 = restUVList[sa * 2], sv0 = restUVList[sa * 2 + 1];
        const su1 = restUVList[sb * 2], sv1 = restUVList[sb * 2 + 1];
        const su2 = restUVList[sc * 2], sv2 = restUVList[sc * 2 + 1];
        if (hasOpaqueCentroidRgba(rgba, srcW, srcH, su0, sv0, su1, sv1, su2, sv2, 4)) {
          keptTris.push({ a: sa, b: sb, c: sc, reg: t.reg, layer: t.layer, layerMirrored: t.layerMirrored });
        }
      }
    }
  }

  if (keptTris.length < 2) return null;

  // Compact unreferenced vertices and sort spatially by (rowBand, u) for minimal Skyline-Cholesky bandwidth
  const rawVertCount = restUVList.length >> 1;
  const vertUsed = new Uint8Array(rawVertCount);
  for (let i = 0; i < keptTris.length; i++) {
    vertUsed[keptTris[i].a] = 1;
    vertUsed[keptTris[i].b] = 1;
    vertUsed[keptTris[i].c] = 1;
  }
  const activeOldVerts: number[] = [];
  for (let vi = 0; vi < rawVertCount; vi++) {
    if (vertUsed[vi]) activeOldVerts.push(vi);
  }
  if (activeOldVerts.length < 4) return null;

  activeOldVerts.sort((iA, iB) => {
    const rA = Math.round(restUVList[iA * 2 + 1] * 64);
    const rB = Math.round(restUVList[iB * 2 + 1] * 64);
    if (rA !== rB) return rA - rB;
    return restUVList[iA * 2] - restUVList[iB * 2];
  });

  const vertexCount = activeOldVerts.length;
  const oldToNew = new Int32Array(rawVertCount).fill(-1);
  const restUV = new Float32Array(vertexCount * 2);
  const vertexRegion = new Uint8Array(vertexCount);
  const compactedVotes: number[][] = new Array(vertexCount);
  const compactedPropTag = new Uint8Array(vertexCount);

  for (let newVi = 0; newVi < vertexCount; newVi++) {
    const oldVi = activeOldVerts[newVi];
    oldToNew[oldVi] = newVi;
    restUV[newVi * 2] = restUVList[oldVi * 2];
    restUV[newVi * 2 + 1] = restUVList[oldVi * 2 + 1];
    const votes = vertRegionVotes[oldVi];
    compactedVotes[newVi] = votes;
    compactedPropTag[newVi] = vertPropTag[oldVi];
    let bestR = 1;
    let bestV = -1;
    for (let r = 0; r < 6; r++) {
      if (votes[r] > bestV) {
        bestV = votes[r];
        bestR = r;
      }
    }
    vertexRegion[newVi] = bestR;
  }

  const adjSets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
  const link = (u: number, v: number) => {
    if (u === v) return;
    adjSets[u].add(v);
    adjSets[v].add(u);
  };

  for (let i = 0; i < keptTris.length; i++) {
    const t = keptTris[i];
    t.a = oldToNew[t.a];
    t.b = oldToNew[t.b];
    t.c = oldToNew[t.c];
    link(t.a, t.b);
    link(t.b, t.c);
    link(t.c, t.a);
  }

  // Pass D.5: Seam-Safe Silhouette Boundary Snapping toward sub-pixel alpha=128 iso-contour (<= 0.42 * cellSize)
  {
    const uvKeyStr = new Array<string>(vertexCount);
    const uvKeyCount = new Map<string, number>();
    const uvKeyId = new Int32Array(vertexCount);
    const uvBucketId = new Map<string, number>();
    let nextUvId = 1;
    for (let vi = 0; vi < vertexCount; vi++) {
      const k = `${Math.round(restUV[vi * 2] * 1e5)}_${Math.round(restUV[vi * 2 + 1] * 1e5)}`;
      uvKeyStr[vi] = k;
      uvKeyCount.set(k, (uvKeyCount.get(k) ?? 0) + 1);
      let bid = uvBucketId.get(k);
      if (!bid) {
        bid = nextUvId++;
        uvBucketId.set(k, bid);
      }
      uvKeyId[vi] = bid;
    }

    const edgeCountMap = new Map<number, number>();
    const strideEdge = nextUvId + 1;
    const eCode = (ia: number, ib: number): number => {
      const ka = uvKeyId[ia];
      const kb = uvKeyId[ib];
      return ka < kb ? ka * strideEdge + kb : kb * strideEdge + ka;
    };
    const vertTris: number[][] = Array.from({ length: vertexCount }, () => []);
    for (let ti = 0; ti < keptTris.length; ti++) {
      const t = keptTris[ti];
      vertTris[t.a].push(ti);
      vertTris[t.b].push(ti);
      vertTris[t.c].push(ti);
      const e0 = eCode(t.b, t.c);
      const e1 = eCode(t.c, t.a);
      const e2 = eCode(t.a, t.b);
      edgeCountMap.set(e0, (edgeCountMap.get(e0) ?? 0) + 1);
      edgeCountMap.set(e1, (edgeCountMap.get(e1) ?? 0) + 1);
      edgeCountMap.set(e2, (edgeCountMap.get(e2) ?? 0) + 1);
    }

    const isOuterBoundaryVert = new Uint8Array(vertexCount);
    for (let ti = 0; ti < keptTris.length; ti++) {
      const t = keptTris[ti];
      if ((edgeCountMap.get(eCode(t.b, t.c)) ?? 0) === 1) {
        isOuterBoundaryVert[t.b] = 1;
        isOuterBoundaryVert[t.c] = 1;
      }
      if ((edgeCountMap.get(eCode(t.c, t.a)) ?? 0) === 1) {
        isOuterBoundaryVert[t.c] = 1;
        isOuterBoundaryVert[t.a] = 1;
      }
      if ((edgeCountMap.get(eCode(t.a, t.b)) ?? 0) === 1) {
        isOuterBoundaryVert[t.a] = 1;
        isOuterBoundaryVert[t.b] = 1;
      }
    }

    const cellU = 1 / Math.max(1, meshCols);
    const cellV = 1 / Math.max(1, meshRows);
    const gradDu = 0.75 / Math.max(1, srcW);
    const gradDv = 0.75 / Math.max(1, srcH);
    const dirAngles = 8;

    for (let vi = 0; vi < vertexCount; vi++) {
      if (!isOuterBoundaryVert[vi]) continue;
      // Mandatory Seam-Twin Guard: skip any vertex sharing a quantized restUV (*1e5) twin or multi-region seam
      const oldKey = uvKeyStr[vi];
      if ((uvKeyCount.get(oldKey) ?? 0) > 1) continue;
      if (compactedVotes[vi].filter((c) => c > 0).length > 1) continue;
      if (vertTris[vi].length === 0) continue;

      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];

      // Guard against moving interior slit vertices
      const sgx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
      const sgy = Math.max(0, Math.min(ah - 1, Math.round(v * (ah - 1))));
      let nearSlit = false;
      for (let dy = -1; dy <= 1 && !nearSlit; dy++) {
        const ny = sgy + dy;
        if (ny < 0 || ny >= ah) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = sgx + dx;
          if (nx >= 0 && nx < aw && slitTouch[ny * aw + nx]) {
            nearSlit = true;
            break;
          }
        }
      }
      if (nearSlit) continue;

      const a0 = sampleBilinearAlpha(rgba, srcW, srcH, u, v);
      if (a0 >= 120 && a0 <= 136) continue;

      const aXp = sampleBilinearAlpha(rgba, srcW, srcH, Math.min(1, u + gradDu), v);
      const aXm = sampleBilinearAlpha(rgba, srcW, srcH, Math.max(0, u - gradDu), v);
      const aYp = sampleBilinearAlpha(rgba, srcW, srcH, u, Math.min(1, v + gradDv));
      const aYm = sampleBilinearAlpha(rgba, srcW, srcH, u, Math.max(0, v - gradDv));
      const gx = (aXp - aXm) / (2 * gradDu);
      const gy = (aYp - aYm) / (2 * gradDv);
      const gCellMag = Math.hypot(gx * cellU, gy * cellV);

      let dirNormU = 0;
      let dirNormV = 0;
      let targetT = 0;

      if (gCellMag > 4.0) {
        const sgnDir = a0 < 128 ? 1 : -1;
        dirNormU = (sgnDir * gx * cellU) / gCellMag;
        dirNormV = (sgnDir * gy * cellV) / gCellMag;
        let lo = 0;
        let hi = 0.42;
        const testEnd = sampleBilinearAlpha(
          rgba,
          srcW,
          srcH,
          Math.max(0, Math.min(1, u + dirNormU * hi * cellU)),
          Math.max(0, Math.min(1, v + dirNormV * hi * cellV))
        );
        if ((a0 < 128 && testEnd >= 128) || (a0 > 128 && testEnd <= 128)) {
          for (let bs = 0; bs < 6; bs++) {
            const mid = 0.5 * (lo + hi);
            const am = sampleBilinearAlpha(
              rgba,
              srcW,
              srcH,
              Math.max(0, Math.min(1, u + dirNormU * mid * cellU)),
              Math.max(0, Math.min(1, v + dirNormV * mid * cellV))
            );
            if ((a0 < 128 && am < 128) || (a0 > 128 && am > 128)) lo = mid;
            else hi = mid;
          }
          targetT = 0.5 * (lo + hi);
        } else {
          targetT = 0.28;
        }
      } else {
        // Sharp step boundary probe along 8 radial directions
        const targetSign = a0 < 128 ? 1 : -1;
        let bestDist = Infinity;
        for (let dIdx = 0; dIdx < dirAngles; dIdx++) {
          const ang = (dIdx * Math.PI * 2) / dirAngles;
          const duDir = Math.cos(ang);
          const dvDir = Math.sin(ang);
          const aProbe = sampleBilinearAlpha(
            rgba,
            srcW,
            srcH,
            Math.max(0, Math.min(1, u + duDir * 0.38 * cellU)),
            Math.max(0, Math.min(1, v + dvDir * 0.38 * cellV))
          );
          const hit = targetSign > 0 ? aProbe >= 128 : aProbe <= 128;
          if (hit) {
            let lo = 0;
            let hi = 0.38;
            for (let bs = 0; bs < 5; bs++) {
              const mid = 0.5 * (lo + hi);
              const am = sampleBilinearAlpha(
                rgba,
                srcW,
                srcH,
                Math.max(0, Math.min(1, u + duDir * mid * cellU)),
                Math.max(0, Math.min(1, v + dvDir * mid * cellV))
              );
              if (targetSign > 0 ? am < 128 : am > 128) lo = mid;
              else hi = mid;
            }
            const tHit = 0.5 * (lo + hi);
            if (tHit < bestDist) {
              bestDist = tHit;
              dirNormU = duDir;
              dirNormV = dvDir;
              targetT = tHit;
            }
          }
        }
      }

      if (targetT <= 1e-4 || targetT > 0.42) continue;

      const incTris = vertTris[vi];
      for (const damp of [1.0, 0.5, 0.25]) {
        const tUse = targetT * damp;
        const candU = Math.max(0, Math.min(1, u + dirNormU * tUse * cellU));
        const candV = Math.max(0, Math.min(1, v + dirNormV * tUse * cellV));
        if (Math.hypot((candU - u) / cellU, (candV - v) / cellV) > 0.4201) continue;

        const newKey = `${Math.round(candU * 1e5)}_${Math.round(candV * 1e5)}`;
        if (newKey !== oldKey && (uvKeyCount.get(newKey) ?? 0) > 0) continue;

        let valid = true;
        for (let k = 0; k < incTris.length; k++) {
          const tri = keptTris[incTris[k]];
          const ua = restUV[tri.a * 2], va = restUV[tri.a * 2 + 1];
          const ub = restUV[tri.b * 2], vb = restUV[tri.b * 2 + 1];
          const uc = restUV[tri.c * 2], vc = restUV[tri.c * 2 + 1];
          const oldArea = (ub - ua) * (vc - va) - (uc - ua) * (vb - va);

          const nua = tri.a === vi ? candU : ua;
          const nva = tri.a === vi ? candV : va;
          const nub = tri.b === vi ? candU : ub;
          const nvb = tri.b === vi ? candV : vb;
          const nuc = tri.c === vi ? candU : uc;
          const nvc = tri.c === vi ? candV : vc;
          const newArea = (nub - nua) * (nvc - nva) - (nuc - nua) * (nvb - nva);

          if (oldArea * newArea <= 0 || Math.abs(newArea) < Math.abs(oldArea) * 0.25) {
            valid = false;
            break;
          }
          if (!hasOpaqueCentroidRgba(rgba, srcW, srcH, nua, nva, nub, nvb, nuc, nvc, 4)) {
            valid = false;
            break;
          }
        }

        if (valid) {
          restUV[vi * 2] = candU;
          restUV[vi * 2 + 1] = candV;
          if (newKey !== oldKey) {
            uvKeyCount.set(oldKey, Math.max(0, (uvKeyCount.get(oldKey) ?? 1) - 1));
            uvKeyCount.set(newKey, (uvKeyCount.get(newKey) ?? 0) + 1);
            uvKeyStr[vi] = newKey;
          }
          break;
        }
      }
    }
  }

  // Real runtime verification of `airWebbingTriangles` across all surviving triangles (no fake constant!)
  let airWebbingTriangles = 0;
  for (let i = 0; i < keptTris.length; i++) {
    const t = keptTris[i];
    if (
      !hasOpaqueCentroidRgba(
        rgba,
        srcW,
        srcH,
        restUV[t.a * 2],
        restUV[t.a * 2 + 1],
        restUV[t.b * 2],
        restUV[t.b * 2 + 1],
        restUV[t.c * 2],
        restUV[t.c * 2 + 1],
        4
      )
    ) {
      airWebbingTriangles++;
    }
  }

  const sortedNormal = [...keptTris].sort((t1, t2) => t1.layer - t2.layer);
  const sortedMirrored = [...keptTris].sort((t1, t2) => t1.layerMirrored - t2.layerMirrored);
  const triangles = new Uint16Array(sortedNormal.length * 3);
  const triangleLayer = new Uint8Array(sortedNormal.length);
  const trianglesMirrored = new Uint16Array(sortedMirrored.length * 3);
  for (let i = 0; i < sortedNormal.length; i++) {
    triangles[i * 3] = sortedNormal[i].a;
    triangles[i * 3 + 1] = sortedNormal[i].b;
    triangles[i * 3 + 2] = sortedNormal[i].c;
    triangleLayer[i] = sortedNormal[i].layer;
    trianglesMirrored[i * 3] = sortedMirrored[i].a;
    trianglesMirrored[i * 3 + 1] = sortedMirrored[i].b;
    trianglesMirrored[i * 3 + 2] = sortedMirrored[i].c;
  }

  // =========================================================================
  // 5. BOUNDED HARMONIC WEIGHTS (21 BONES, SYMMETRIC BANDS) + COMMUTATIVE CoR!
  // =========================================================================
  const footDirL: 1 | -1 = legL.toe.x < legL.heel.x ? -1 : 1;
  const footDirR: 1 | -1 = legR.toe.x < legR.heel.x ? -1 : 1;
  const legLenL = Math.max(0.08, legL.soleY - legL.hip.y);
  const legLenR = Math.max(0.08, legR.soleY - legR.hip.y);
  const kneeBandL = Math.max(0.018, Math.min(0.042, legLenL * 0.12));
  const ankleBandL = Math.max(0.012, Math.min(0.028, legLenL * 0.08));
  const kneeBandR = Math.max(0.018, Math.min(0.042, legLenR * 0.12));
  const ankleBandR = Math.max(0.012, Math.min(0.028, legLenR * 0.08));

  const jointCenters: { x: number; y: number; rad: number }[] = [
    { x: anatomy.neckX, y: anatomy.headEndV, rad: 0.036 },
    { x: anatomy.centerX, y: lumbarV, rad: 0.056 },
    { x: armL.shoulder.x, y: armL.shoulder.y, rad: 0.044 },
    { x: armL.elbow.x, y: armL.elbow.y, rad: 0.046 },
    { x: armL.wrist.x, y: armL.wrist.y, rad: 0.034 },
    { x: armR.shoulder.x, y: armR.shoulder.y, rad: 0.044 },
    { x: armR.elbow.x, y: armR.elbow.y, rad: 0.046 },
    { x: armR.wrist.x, y: armR.wrist.y, rad: 0.034 },
    { x: legL.hip.x, y: legL.hip.y, rad: Math.max(0.018, Math.min(0.042, legLenL * 0.16)) },
    { x: legL.knee.x, y: legL.knee.y, rad: kneeBandL },
    { x: legL.ankle.x, y: legL.ankle.y, rad: ankleBandL },
    { x: legL.ball.x, y: legL.soleY, rad: 0.026 },
    { x: legR.hip.x, y: legR.hip.y, rad: Math.max(0.018, Math.min(0.042, legLenR * 0.16)) },
    { x: legR.knee.x, y: legR.knee.y, rad: kneeBandR },
    { x: legR.ankle.x, y: legR.ankle.y, rad: ankleBandR },
    { x: legR.ball.x, y: legR.soleY, rad: 0.026 },
  ];

  let W = new Float32Array(vertexCount * SKIN_BONE_COUNT);
  let WNext = new Float32Array(vertexCount * SKIN_BONE_COUNT);
  const pinned = new Uint8Array(vertexCount);
  const nearJointFlag = new Uint8Array(vertexCount);
  const vertAxisX = new Float32Array(vertexCount);
  const vertAxisY = new Float32Array(vertexCount);

  for (let vi = 0; vi < vertexCount; vi++) {
    const u = restUV[vi * 2];
    const v = restUV[vi * 2 + 1];
    const reg = vertexRegion[vi];
    const votes = compactedVotes[vi];
    const isSeamVertex = votes.filter((c) => c > 0).length > 1;
    const off = vi * SKIN_BONE_COUNT;

    // 1. RIGID SKULL LOCK above neck collar band
    if (reg === 0 && !isSeamVertex && v <= neckEndPt.y - 0.045) {
      W[off + 2] = 1;
      pinned[vi] = 1;
      continue;
    }

    // 1B. C1 CUBIC HERMITE NECK COLLAR BAND (`headEndV ± 0.045`, pinned to preserve exact C1 profile)
    if (
      (reg === 0 || (reg === 1 && Math.abs(u - neckEndPt.x) <= torsoHalfU * 0.72)) &&
      Math.abs(v - neckEndPt.y) < 0.045
    ) {
      const tRaw = Math.max(0, Math.min(1, (v - (neckEndPt.y - 0.045)) / 0.09));
      const h = tRaw * tRaw * (3 - 2 * tRaw);
      W[off + 2] = 1 - h;
      W[off + 12] = h * (1 - h * 0.45);
      W[off + 1] = h * h * 0.45;
      pinned[vi] = 1;
      continue;
    }

    // 2. RIGID HANDHELD PROP LOCK (cane, sword, umbrella)
    if (compactedPropTag[vi] === 1 || (armL.hasRigidProp && reg === 2 && v >= armL.hand.y + 0.01)) {
      W[off + 14] = 1;
      pinned[vi] = 1;
      continue;
    }
    if (compactedPropTag[vi] === 2 || (armR.hasRigidProp && reg === 3 && v >= armR.hand.y + 0.01)) {
      W[off + 16] = 1;
      pinned[vi] = 1;
      continue;
    }

    let bestBone = 0;
    if (reg === 0) {
      bestBone = 2;
    } else if (reg === 1) {
      if (v > anatomy.hipV - spineH * 0.26) bestBone = 0;
      else if (v > lumbarV) bestBone = 11;
      else if (v < anatomy.headEndV + spineH * 0.06 && Math.abs(u - anatomy.neckX) < torsoHalfU * 0.45) {
        bestBone = 12;
      } else if (v < chestTopV + spineH * 0.12 && Math.abs(u - anatomy.centerX) > torsoHalfU * 0.62) {
        bestBone = u < anatomy.centerX ? 13 : 15;
      } else {
        bestBone = 1;
      }
    } else if (reg === 2) {
      const dUp = distToSeg(u, v, bones[3].start, bones[3].end).dist;
      const dLo = distToSeg(u, v, bones[4].start, bones[4].end).dist;
      const dHd = distToSeg(u, v, bones[14].start, bones[14].end).dist;
      bestBone = dHd < dLo && dHd < dUp ? 14 : dUp <= dLo ? 3 : 4;
    } else if (reg === 3) {
      const dUp = distToSeg(u, v, bones[5].start, bones[5].end).dist;
      const dLo = distToSeg(u, v, bones[6].start, bones[6].end).dist;
      const dHd = distToSeg(u, v, bones[16].start, bones[16].end).dist;
      bestBone = dHd < dLo && dHd < dUp ? 16 : dUp <= dLo ? 5 : 6;
    } else if (reg === 4) {
      if (v >= legL.ankle.y + 0.008) {
        const inToeZone = footDirL > 0 ? u > legL.ball.x + 0.006 : u < legL.ball.x - 0.006;
        bestBone = inToeZone ? 18 : 17;
      } else {
        const dUp = distToSeg(u, v, bones[7].start, bones[7].end).dist;
        const dLo = distToSeg(u, v, bones[8].start, bones[8].end).dist;
        bestBone = dUp <= dLo ? 7 : 8;
      }
    } else {
      if (v >= legR.ankle.y + 0.008) {
        const inToeZone = footDirR > 0 ? u > legR.ball.x + 0.006 : u < legR.ball.x - 0.006;
        bestBone = inToeZone ? 20 : 19;
      } else {
        const dUp = distToSeg(u, v, bones[9].start, bones[9].end).dist;
        const dLo = distToSeg(u, v, bones[10].start, bones[10].end).dist;
        bestBone = dUp <= dLo ? 9 : 10;
      }
    }

    W[off + bestBone] = 1;
    const bSpec = bones[bestBone];
    if (bSpec) {
      const bax = (bSpec.end.x - bSpec.start.x) * aspect;
      const bay = bSpec.end.y - bSpec.start.y;
      const bLen = Math.hypot(bax, bay);
      if (bLen > 1e-5) {
        vertAxisX[vi] = bax / bLen;
        vertAxisY[vi] = bay / bLen;
      } else {
        vertAxisX[vi] = 0;
        vertAxisY[vi] = 1;
      }
    }

    if (
      reg === 1 &&
      !isSeamVertex &&
      Math.abs(u - anatomy.centerX) <= torsoHalfU * 0.62 &&
      Math.abs(v - lumbarV) > 0.06 &&
      Math.abs(v - pelvisEndV) > 0.05 &&
      v > anatomy.headEndV + 0.045 &&
      v < anatomy.hipV - 0.045
    ) {
      pinned[vi] = 1;
      continue;
    }

    // Symmetric per-leg kneeBand & ankleBand (computed independently from legLenL and legLenR!)
    let nearJoint = isSeamVertex;
    if (!nearJoint && reg === 4 && (Math.abs(v - legL.knee.y) <= kneeBandL || Math.abs(v - legL.ankle.y) <= ankleBandL || (v >= legL.ankle.y - 0.01 && Math.abs(u - legL.ball.x) <= 0.048))) nearJoint = true;
    if (!nearJoint && reg === 5 && (Math.abs(v - legR.knee.y) <= kneeBandR || Math.abs(v - legR.ankle.y) <= ankleBandR || (v >= legR.ankle.y - 0.01 && Math.abs(u - legR.ball.x) <= 0.048))) nearJoint = true;
    if (!nearJoint && reg === 2 && (Math.hypot((u - armL.elbow.x) * aspect, v - armL.elbow.y) <= 0.075 || Math.hypot((u - armL.wrist.x) * aspect, v - armL.wrist.y) <= 0.046)) nearJoint = true;
    if (!nearJoint && reg === 3 && (Math.hypot((u - armR.elbow.x) * aspect, v - armR.elbow.y) <= 0.075 || Math.hypot((u - armR.wrist.x) * aspect, v - armR.wrist.y) <= 0.046)) nearJoint = true;
    if (!nearJoint && reg === 1 && (Math.abs(v - pelvisEndV) <= 0.055 || Math.abs(v - lumbarV) <= 0.055 || v <= anatomy.headEndV + 0.05)) nearJoint = true;
    if (!nearJoint) {
      for (let j = 0; j < jointCenters.length; j++) {
        const jc = jointCenters[j];
        if (Math.hypot((u - jc.x) * aspect, v - jc.y) <= jc.rad) {
          nearJoint = true;
          break;
        }
      }
    }
    if (nearJoint) {
      nearJointFlag[vi] = 1;
    } else {
      pinned[vi] = 1;
    }
  }

  // Cotangent geometric edge factors in intrinsic aspect-corrected UV space
  const edgeCotMap = new Map<number, number>();
  const addTriCotEdge = (i0: number, i1: number, opp: number) => {
    const ux = (restUV[i0 * 2] - restUV[opp * 2]) * aspect;
    const uy = restUV[i0 * 2 + 1] - restUV[opp * 2 + 1];
    const vx = (restUV[i1 * 2] - restUV[opp * 2]) * aspect;
    const vy = restUV[i1 * 2 + 1] - restUV[opp * 2 + 1];
    const cross = Math.abs(ux * vy - uy * vx);
    const cot = cross > 1e-8 ? Math.max(0.15, Math.min(4.0, (ux * vx + uy * vy) / cross)) : 0.5;
    const key = i0 < i1 ? i0 * vertexCount + i1 : i1 * vertexCount + i0;
    edgeCotMap.set(key, (edgeCotMap.get(key) ?? 0) + 0.5 * cot);
  };
  for (let ti = 0; ti < keptTris.length; ti++) {
    const t = keptTris[ti];
    addTriCotEdge(t.a, t.b, t.c);
    addTriCotEdge(t.b, t.c, t.a);
    addTriCotEdge(t.c, t.a, t.b);
  }

  // Barrier-guarded cotangent / anisotropic Laplacian diffusion
  const adjLists: number[][] = adjSets.map((s) => Array.from(s));
  const adjEdgeW: Float32Array[] = adjLists.map((nbs, vi) => {
    const u0Raw = restUV[vi * 2];
    const v0Raw = restUV[vi * 2 + 1];
    const u0 = u0Raw * aspect;
    const v0 = v0Raw;
    const ax = vertAxisX[vi];
    const ay = vertAxisY[vi];
    const regI = vertexRegion[vi];
    const ws = new Float32Array(nbs.length);
    let refSum = 0;
    let effSum = 0;
    for (let k = 0; k < nbs.length; k++) {
      const nb = nbs[k];
      const u1Raw = restUV[nb * 2];
      const v1Raw = restUV[nb * 2 + 1];
      const dx = u1Raw * aspect - u0;
      const dy = v1Raw - v0;
      const len = Math.max(0.008, Math.hypot(dx, dy));
      const cosAlign = Math.abs((dx * ax + dy * ay) / len);
      const alignmentFactor = 0.72 + 0.56 * cosAlign;
      const eKey = vi < nb ? vi * vertexCount + nb : nb * vertexCount + vi;
      const cotFactor = Math.max(0.35, Math.min(2.2, edgeCotMap.get(eKey) ?? 1.0));
      const cBase = (1 / len) * alignmentFactor * cotFactor;

      // Mandatory Barrier Guard: sample all topology cells along edge (including midpoints & slit walls)
      let hitsBarrier = false;
      const bSteps = Math.max(
        4,
        Math.ceil(Math.hypot((u1Raw - u0Raw) * aw, (v1Raw - v0Raw) * ah) * 2)
      );
      for (let st = 1; st < bSteps; st++) {
        const t = st / bSteps;
        const su = u0Raw + (u1Raw - u0Raw) * t;
        const sv = v0Raw + (v1Raw - v0Raw) * t;
        const gx = Math.max(0, Math.min(aw - 1, Math.round(su * (aw - 1))));
        const gy = Math.max(0, Math.min(ah - 1, Math.round(sv * (ah - 1))));
        const tIdx = gy * aw + gx;
        if (topoInkBarrier[tIdx] > 0 || slitTouch[tIdx] > 0) {
          hitsBarrier = true;
          break;
        }
      }
      const regJ = vertexRegion[nb];
      const midV = 0.5 * (v0Raw + v1Raw);
      if (!hitsBarrier && regI !== regJ && !allowedCrossPair(regI, regJ, midV)) {
        hitsBarrier = true;
      }

      let c = cBase;
      if (hitsBarrier) {
        c = cBase * 0.02;
      } else if (nearJointFlag[vi] && nearJointFlag[nb]) {
        c = cBase * 1.35;
      }

      ws[k] = c;
      refSum += cBase;
      effSum += c;
    }
    const denom = Math.max(effSum, refSum * 0.5);
    if (denom > 1e-6) {
      const inv = 0.82 / denom;
      for (let k = 0; k < nbs.length; k++) {
        ws[k] = Math.min(0.82, ws[k] * inv);
      }
    }
    return ws;
  });

  for (let iter = 0; iter < 64; iter++) {
    for (let vi = 0; vi < vertexCount; vi++) {
      const off = vi * SKIN_BONE_COUNT;
      if (pinned[vi]) {
        for (let b = 0; b < SKIN_BONE_COUNT; b++) WNext[off + b] = W[off + b];
        continue;
      }
      const nbs = adjLists[vi];
      const deg = nbs.length;
      if (deg === 0) {
        for (let b = 0; b < SKIN_BONE_COUNT; b++) WNext[off + b] = W[off + b];
        continue;
      }
      const ws = adjEdgeW[vi];
      let wsSum = 0;
      for (let k = 0; k < deg; k++) wsSum += ws[k];
      const selfW = Math.max(0, 1 - wsSum);
      for (let b = 0; b < SKIN_BONE_COUNT; b++) {
        let sum = W[off + b] * selfW;
        for (let k = 0; k < deg; k++) {
          sum += W[nbs[k] * SKIN_BONE_COUNT + b] * ws[k];
        }
        WNext[off + b] = sum;
      }
    }
    const tmp = W;
    W = WNext;
    WNext = tmp;
  }

  if (options?.weightStrokes && options.weightStrokes.length > 0) {
    for (const stroke of options.weightStrokes) {
      const sReg = Math.max(0, Math.min(5, Math.round(stroke.region)));
      const rad = Math.max(0.008, Math.min(0.6, stroke.radius));
      const str = Math.max(0, Math.min(1, stroke.strength));
      if (str <= 1e-4) continue;
      for (let vi = 0; vi < vertexCount; vi++) {
        if (compactedPropTag[vi] > 0) continue;
        const u = restUV[vi * 2];
        const v = restUV[vi * 2 + 1];
        const d = Math.hypot(u - stroke.x, v - stroke.y);
        if (d >= rad) continue;
        const t = 1 - d / rad;
        const alpha = str * t * t * (3 - 2 * t);
        if (alpha <= 1e-4) continue;

        let targetBone = 1;
        if (sReg === 0) {
          targetBone = 2;
        } else if (sReg === 1) {
          if (v > anatomy.hipV - spineH * 0.26) targetBone = 0;
          else if (v > lumbarV) targetBone = 11;
          else if (v < neckEndPt.y + 0.03) targetBone = 12;
          else targetBone = 1;
        } else if (sReg === 2) {
          const dUp = distToSeg(u, v, bones[3].start, bones[3].end).dist;
          const dLo = distToSeg(u, v, bones[4].start, bones[4].end).dist;
          const dHd = distToSeg(u, v, bones[14].start, bones[14].end).dist;
          targetBone = dHd < dLo && dHd < dUp ? 14 : dUp <= dLo ? 3 : 4;
        } else if (sReg === 3) {
          const dUp = distToSeg(u, v, bones[5].start, bones[5].end).dist;
          const dLo = distToSeg(u, v, bones[6].start, bones[6].end).dist;
          const dHd = distToSeg(u, v, bones[16].start, bones[16].end).dist;
          targetBone = dHd < dLo && dHd < dUp ? 16 : dUp <= dLo ? 5 : 6;
        } else if (sReg === 4) {
          if (v >= legL.ankle.y + 0.008) {
            targetBone = (footDirL > 0 ? u > legL.ball.x + 0.006 : u < legL.ball.x - 0.006) ? 18 : 17;
          } else {
            const dUp = distToSeg(u, v, bones[7].start, bones[7].end).dist;
            const dLo = distToSeg(u, v, bones[8].start, bones[8].end).dist;
            targetBone = dUp <= dLo ? 7 : 8;
          }
        } else {
          if (v >= legR.ankle.y + 0.008) {
            targetBone = (footDirR > 0 ? u > legR.ball.x + 0.006 : u < legR.ball.x - 0.006) ? 20 : 19;
          } else {
            const dUp = distToSeg(u, v, bones[9].start, bones[9].end).dist;
            const dLo = distToSeg(u, v, bones[10].start, bones[10].end).dist;
            targetBone = dUp <= dLo ? 9 : 10;
          }
        }

        const off = vi * SKIN_BONE_COUNT;
        let curSum = 0;
        for (let b = 0; b < SKIN_BONE_COUNT; b++) curSum += W[off + b];
        const invCur = curSum > 1e-6 ? (1 - alpha) / curSum : 0;
        for (let b = 0; b < SKIN_BONE_COUNT; b++) {
          W[off + b] *= invCur;
        }
        W[off + targetBone] += alpha;
        if (alpha >= 0.35) {
          vertexRegion[vi] = sReg;
        }
      }
    }
  }

  const isLimbSlotBone = new Uint8Array(SKIN_BONE_COUNT);
  for (const lb of [3, 4, 5, 6, 7, 8, 9, 10, 14, 16, 17, 18, 19, 20]) isLimbSlotBone[lb] = 1;

  const boneIndices = new Uint8Array(vertexCount * 4);
  const boneWeights = new Float32Array(vertexCount * 4);
  for (let vi = 0; vi < vertexCount; vi++) {
    if (compactedPropTag[vi] === 1 || (armL.hasRigidProp && vertexRegion[vi] === 2 && restUV[vi * 2 + 1] >= armL.hand.y + 0.005)) {
      boneIndices[vi * 4] = 14;
      boneWeights[vi * 4] = 1;
      boneIndices[vi * 4 + 1] = 0;
      boneWeights[vi * 4 + 1] = 0;
      boneIndices[vi * 4 + 2] = 0;
      boneWeights[vi * 4 + 2] = 0;
      boneIndices[vi * 4 + 3] = 0;
      boneWeights[vi * 4 + 3] = 0;
      continue;
    }
    if (compactedPropTag[vi] === 2 || (armR.hasRigidProp && vertexRegion[vi] === 3 && restUV[vi * 2 + 1] >= armR.hand.y + 0.005)) {
      boneIndices[vi * 4] = 16;
      boneWeights[vi * 4] = 1;
      boneIndices[vi * 4 + 1] = 0;
      boneWeights[vi * 4 + 1] = 0;
      boneIndices[vi * 4 + 2] = 0;
      boneWeights[vi * 4 + 2] = 0;
      boneIndices[vi * 4 + 3] = 0;
      boneWeights[vi * 4 + 3] = 0;
      continue;
    }
    const off = vi * SKIN_BONE_COUNT;
    const isNonSeamTorso =
      vertexRegion[vi] === 1 && compactedVotes[vi].filter((c) => c > 0).length <= 1;
    let minSockD = 0;
    if (isNonSeamTorso) {
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      const dShL = Math.hypot((u - armL.shoulder.x) * aspect, v - armL.shoulder.y);
      const dShR = Math.hypot((u - armR.shoulder.x) * aspect, v - armR.shoulder.y);
      const dHipL = effectiveBipedal ? Math.hypot((u - legL.hip.x) * aspect, v - legL.hip.y) : 1;
      const dHipR = effectiveBipedal ? Math.hypot((u - legR.hip.x) * aspect, v - legR.hip.y) : 1;
      minSockD = Math.min(dShL, dShR, dHipL, dHipR);
    }
    const topIdx = [0, 0, 0, 0];
    const topW = [-1, -1, -1, -1];
    for (let b = 0; b < SKIN_BONE_COUNT; b++) {
      const val = W[off + b];
      if (val <= 0.002) continue;
      if (isNonSeamTorso && isLimbSlotBone[b] && (minSockD > 0.08 || val < 0.14)) continue;
      for (let slot = 0; slot < 4; slot++) {
        if (val > topW[slot]) {
          for (let sh = 3; sh > slot; sh--) {
            topW[sh] = topW[sh - 1];
            topIdx[sh] = topIdx[sh - 1];
          }
          topW[slot] = val;
          topIdx[slot] = b;
          break;
        }
      }
    }
    let sum = 0;
    for (let s = 0; s < 4; s++) {
      if (topW[s] > 0) sum += topW[s];
      else topW[s] = 0;
    }
    if (sum <= 1e-6) {
      topIdx[0] = 0;
      topW[0] = 1;
      sum = 1;
    }
    for (let s = 0; s < 4; s++) {
      boneIndices[vi * 4 + s] = topIdx[s];
      boneWeights[vi * 4 + s] = topW[s] / sum;
    }
  }

  // Strictly commutative (`f(a,b) === f(b,a)`) shared-joint pivot resolver + Shoulder/Hip Limb-Root CoR!

  const corUV = new Float32Array(vertexCount * 2).fill(-1);
  for (let vi = 0; vi < vertexCount; vi++) {
    const o4 = vi * 4;
    const w0 = boneWeights[o4];
    if (w0 >= 0.998) continue;

    let wArmL = 0;
    let wArmR = 0;
    let wLegL = 0;
    let wLegR = 0;
    let torsoWeightSum = 0;
    for (let s = 0; s < 4; s++) {
      const sw = boneWeights[o4 + s];
      if (sw <= 0.0005) break;
      const sb = boneIndices[o4 + s];
      if (isArmLBone(sb)) wArmL += sw;
      else if (isArmRBone(sb)) wArmR += sw;
      else if (isLegLBone(sb)) wLegL += sw;
      else if (isLegRBone(sb)) wLegR += sw;
      else if (isTorsoCoreBone(sb)) torsoWeightSum += sw;
    }
    const limbWeightSum = wArmL + wArmR + wLegL + wLegR;
    if (limbWeightSum <= 0.0005) continue;

    // Every torso+limb blended vertex (`w0 < 0.998`, torso > 0.005, limb > 0.005) gets its dominant limb-root joint CoR!
    if (torsoWeightSum > 0.005) {
      let rootBoneIdx = 3;
      let bestLimbW = wArmL;
      if (wArmR > bestLimbW) {
        bestLimbW = wArmR;
        rootBoneIdx = 5;
      }
      if (wLegL > bestLimbW) {
        bestLimbW = wLegL;
        rootBoneIdx = 7;
      }
      if (wLegR > bestLimbW) {
        bestLimbW = wLegR;
        rootBoneIdx = 9;
      }
      const rStart = bones[rootBoneIdx].start;
      corUV[vi * 2] = Math.max(0, Math.min(1, rStart.x));
      corUV[vi * 2 + 1] = Math.max(0, Math.min(1, rStart.y));
      continue;
    }

    let cxSum = 0;
    let cySum = 0;
    let wPairSum = 0;
    for (let a = 0; a < 4; a++) {
      const wa = boneWeights[o4 + a];
      if (wa <= 0.0005) break;
      const ba = boneIndices[o4 + a];
      for (let b = a + 1; b < 4; b++) {
        const wb = boneWeights[o4 + b];
        if (wb <= 0.0005) break;
        const bb = boneIndices[o4 + b];
        if (!isLimbChainBone(ba) && !isLimbChainBone(bb)) continue;
        const jp = getSharedJointPivot(ba, bb);
        if (!jp) continue;
        const pw = wa * wb;
        cxSum += jp.x * pw;
        cySum += jp.y * pw;
        wPairSum += pw;
      }
    }
    if (wPairSum > 1e-6) {
      corUV[vi * 2] = Math.max(0, Math.min(1, cxSum / wPairSum));
      corUV[vi * 2 + 1] = Math.max(0, Math.min(1, cySum / wPairSum));
    }
  }

  // Joint-Crease & Socket Cavity AO (0.90..1.00) baked directly into vertexShade for 1:1 GPU/CPU parity
  const socketCreases = [
    { x: armL.shoulder.x, y: armL.shoulder.y + 0.012, rad: 0.058 },
    { x: armR.shoulder.x, y: armR.shoulder.y + 0.012, rad: 0.058 },
    { x: legL.hip.x, y: legL.hip.y + 0.01, rad: 0.056 },
    { x: legR.hip.x, y: legR.hip.y + 0.01, rad: 0.056 },
    { x: anatomy.centerX, y: anatomy.hipV + 0.018, rad: 0.052 },
    { x: neckEndPt.x, y: neckEndPt.y, rad: 0.044 },
  ];
  const limbCreases = [
    { x: armL.elbow.x, y: armL.elbow.y, rad: 0.044 },
    { x: armR.elbow.x, y: armR.elbow.y, rad: 0.044 },
    { x: legL.knee.x, y: legL.knee.y, rad: 0.048 },
    { x: legR.knee.x, y: legR.knee.y, rad: 0.048 },
  ];
  const cavityAO = new Float32Array(vertexCount);
  for (let vi = 0; vi < vertexCount; vi++) {
    const u = restUV[vi * 2];
    const v = restUV[vi * 2 + 1];
    let maxS = 0;
    for (let k = 0; k < socketCreases.length; k++) {
      const sc = socketCreases[k];
      const d = Math.hypot((u - sc.x) * aspect, v - sc.y);
      if (d < sc.rad) {
        const t = 1 - d / sc.rad;
        const s = t * t * (3 - 2 * t);
        if (s > maxS) maxS = s;
      }
    }
    let maxJ = 0;
    for (let k = 0; k < limbCreases.length; k++) {
      const lc = limbCreases[k];
      const d = Math.hypot((u - lc.x) * aspect, v - lc.y);
      if (d < lc.rad) {
        const t = 1 - d / lc.rad;
        const s = t * t * (3 - 2 * t);
        if (s > maxJ) maxJ = s;
      }
    }
    const ao = (1.0 - 0.09 * maxS) * (1.0 - 0.04 * maxJ);
    cavityAO[vi] = Math.max(0.90, Math.min(1.0, ao));
  }

  const buildSmoothShade = (mirrored: boolean): Float32Array => {
    let sh = new Float32Array(vertexCount);
    let shNext = new Float32Array(vertexCount);
    for (let vi = 0; vi < vertexCount; vi++) {
      const r = vertexRegion[vi];
      if (!mirrored) {
        sh[vi] = r === 3 || r === 5 ? 0.88 : r === 2 ? 1.03 : 1.0;
      } else {
        sh[vi] = r === 2 || r === 4 ? 0.88 : r === 3 ? 1.03 : 1.0;
      }
    }
    for (let iter = 0; iter < 6; iter++) {
      for (let vi = 0; vi < vertexCount; vi++) {
        const nbs = adjLists[vi];
        if (nbs.length === 0) {
          shNext[vi] = sh[vi];
          continue;
        }
        let s = sh[vi] * 0.5;
        const wNb = 0.5 / nbs.length;
        for (let k = 0; k < nbs.length; k++) s += sh[nbs[k]] * wNb;
        shNext[vi] = s;
      }
      const tmp = sh;
      sh = shNext;
      shNext = tmp;
    }
    for (let vi = 0; vi < vertexCount; vi++) {
      sh[vi] = Math.max(
        RENDER_PARITY_SPEC.SHADE_MIN,
        Math.min(RENDER_PARITY_SPEC.SHADE_MAX, sh[vi] * cavityAO[vi])
      );
    }
    return sh;
  };
  const shade = buildSmoothShade(false);
  const shadeMirrored = buildSmoothShade(true);

  // Per-vertex crease volume bulge parameters & joint-adaptive ARAP stiffness
  const creaseJointData = new Float32Array(vertexCount * 4);
  const vertexStiffness = new Float32Array(vertexCount);

  for (let vi = 0; vi < vertexCount; vi++) {
    const u = restUV[vi * 2];
    const v = restUV[vi * 2 + 1];
    const reg = vertexRegion[vi];
    const votes = compactedVotes[vi];
    const isSeamVertex = votes.filter((c) => c > 0).length > 1;
    const isRigidSkull = reg === 0 && !isSeamVertex && v <= neckEndPt.y - 0.045;
    const isRigidProp =
      compactedPropTag[vi] === 1 ||
      compactedPropTag[vi] === 2 ||
      (armL.hasRigidProp && reg === 2 && v >= armL.hand.y + 0.01) ||
      (armR.hasRigidProp && reg === 3 && v >= armR.hand.y + 0.01);
    const inNeckCollar =
      (reg === 0 || (reg === 1 && Math.abs(u - neckEndPt.x) <= torsoHalfU * 0.72)) &&
      Math.abs(v - neckEndPt.y) < 0.045;

    let bestCreaseW = 0;
    let bestBx = 0;
    let bestBy = 0;
    let bestMaxB = 0;
    if (!isRigidSkull && !isRigidProp) {
      const o4 = vi * 4;
      const b0 = boneIndices[o4];
      const b1 = boneIndices[o4 + 1];
      for (let j = 0; j < bulgeJoints.length; j++) {
        const bj = bulgeJoints[j];
        const matchesRegion =
          reg === bj.reg ||
          ((bj.boneA === 13 || bj.boneA === 15 || bj.boneA === 0 || bj.boneA === 12) &&
            (b0 === bj.boneA || b0 === bj.boneB || b1 === bj.boneA || b1 === bj.boneB));
        if (!matchesRegion) continue;
        const rx = (u - bj.center.x) * aspect;
        const ry = v - bj.center.y;
        const d = Math.hypot(rx, ry);
        if (d >= bj.rad) continue;
        const t = 1 - d / bj.rad;
        const w = t * t * (3 - 2 * t);
        if (w > bestCreaseW) {
          let px = -bj.axis.y;
          let py = bj.axis.x;
          if (rx * px + ry * py < 0) {
            px = -px;
            py = -py;
          }
          const rLen = Math.hypot(rx, ry);
          const radX = rLen > 1e-5 ? rx / rLen : px;
          const radY = rLen > 1e-5 ? ry / rLen : py;
          let bx = px * 0.72 + radX * 0.28;
          let by = py * 0.72 + radY * 0.28;
          const bLen = Math.hypot(bx, by);
          if (bLen > 1e-5) {
            bx /= bLen;
            by /= bLen;
          } else {
            bx = px;
            by = py;
          }
          bestCreaseW = w;
          bestBx = bx;
          bestBy = by;
          bestMaxB = reg === 4 || reg === 5 ? 0 : bj.maxBulge;
        }
      }
    }
    creaseJointData[vi * 4 + 0] = bestCreaseW;
    creaseJointData[vi * 4 + 1] = bestBx;
    creaseJointData[vi * 4 + 2] = bestBy;
    creaseJointData[vi * 4 + 3] = bestMaxB;

    let stiff = 1.0;
    if (isRigidSkull || isRigidProp) {
      stiff = 3.0;
    } else if (inNeckCollar || nearJointFlag[vi] || bestCreaseW > 0.15) {
      stiff = 0.45;
    } else if (reg === 1 && pinned[vi]) {
      stiff = 1.8;
    }
    vertexStiffness[vi] = Math.max(0.25, Math.min(4.0, stiff));
  }

  // Socket-Backing Inpainting -> stores ONLY compact 4px-guttered `miniAtlas` + `subPatches` (`inpaintedSocketOnlyRgba: undefined` -> -4 MB RAM!)
  const inpainted = inpaintBehindLimbSocketsRGBA(rgba, srcW, srcH, region, op, aw, ah, 14);

  return {
    vertexCount,
    restUV,
    boneIndices,
    boneWeights,
    corUV,
    vertexShade: shade,
    vertexShadeMirrored: shadeMirrored,
    vertexRegion,
    triangles,
    triangleLayer,
    trianglesMirrored,
    bones,
    footLeft: legL,
    footRight: legR,
    leftHasRigidProp: armL.hasRigidProp,
    rightHasRigidProp: armR.hasRigidProp,
    severedLoops,
    inkWatershedCuts,
    topologyResolution: { w: aw, h: ah },
    creatureClass: 'humanoid',
    headBoneIdx: 2,
    facialProfile,
    faceAuxAtlas: eyeInpaintRes.auxAtlas,
    normalMapScratchRgba: eyeInpaintRes.normalMapScratchRgba,
    isRobedHumanoid,
    isRigidMechanical: facialProfile.isRigidMechanical,
    disconnectedUnattachedIslands: 0,
    inpaintedSocketOnlyRgba: undefined,
    inpaintedSubPatches: inpainted.subPatches.length > 0 ? inpainted.subPatches : undefined,
    inpaintedMiniAtlas: inpainted.miniAtlas,
    culledAirWebbingTriangles,
    inpaintedDims: inpainted.inpaintedPixels > 0 ? { w: srcW, h: srcH } : undefined,
    inpaintedPixels: inpainted.inpaintedPixels,
    disconnectedLimbIslands,
    meshCols,
    meshRows,
    sharedJointSeamEdges,
    airWebbingTriangles,
    vertPropTag: compactedPropTag,
    creaseJointData,
    vertexStiffness,
  };
}

/**
 * Universal Air-Split Silhouette Conforming Mesh Builder (for quadrupeds, ghosts, clouds & custom extra pins!)
 * Emits ONLY opaque silhouette triangles with real alpha culling & compacted `(v, u)` vertices.
 */
export function buildSilhouetteConformingMeshRGBA(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number
): ConformingSkinnedMesh | null {
  if (srcW < 12 || srcH < 12 || rgba.length < srcW * srcH * 4) return null;

  const maxCells = 30;
  const scale = maxCells / Math.max(srcW, srcH);
  const meshCols = Math.max(12, Math.min(30, Math.round(srcW * scale)));
  const meshRows = Math.max(12, Math.min(32, Math.round(srcH * scale)));
  const totalCells = meshCols * meshRows;
  const cellActive = new Uint8Array(totalCells);

  let activeCount = 0;
  for (let cy = 0; cy < meshRows; cy++) {
    const sy0 = Math.floor((cy * srcH) / meshRows);
    const sy1 = Math.max(sy0 + 1, Math.floor(((cy + 1) * srcH) / meshRows));
    for (let cx = 0; cx < meshCols; cx++) {
      const sx0 = Math.floor((cx * srcW) / meshCols);
      const sx1 = Math.max(sx0 + 1, Math.floor(((cx + 1) * srcW) / meshCols));
      let hit = false;
      for (let y = sy0; y < sy1 && !hit; y++) {
        const row = y * srcW;
        for (let x = sx0; x < sx1; x++) {
          if (rgba[(row + x) * 4 + 3] > 14) {
            hit = true;
            break;
          }
        }
      }
      if (hit) {
        cellActive[cy * meshCols + cx] = 1;
        activeCount++;
      }
    }
  }
  if (activeCount < 2) return null;

  const ufParent = new Int32Array(totalCells * 4);
  for (let i = 0; i < ufParent.length; i++) ufParent[i] = i;
  const ufFind = (a: number): number => {
    let r = a;
    while (ufParent[r] !== r) r = ufParent[r];
    let cur = a;
    while (cur !== r) {
      const nxt = ufParent[cur];
      ufParent[cur] = r;
      cur = nxt;
    }
    return r;
  };
  const ufUnion = (a: number, b: number) => {
    const ra = ufFind(a);
    const rb = ufFind(b);
    if (ra !== rb) ufParent[rb] = ra;
  };

  for (let cy = 0; cy < meshRows; cy++) {
    const sy0 = Math.floor((cy * srcH) / meshRows);
    const sy1 = Math.min(srcH - 1, Math.ceil(((cy + 1) * srcH) / meshRows));
    for (let cx = 0; cx < meshCols; cx++) {
      const c1 = cy * meshCols + cx;
      if (!cellActive[c1]) continue;
      if (cx + 1 < meshCols && cellActive[c1 + 1]) {
        const bx = Math.max(1, Math.min(srcW - 1, Math.round(((cx + 1) * srcW) / meshCols)));
        let bridge = false;
        for (let y = sy0; y <= sy1; y++) {
          if (rgba[(y * srcW + bx - 1) * 4 + 3] > 28 && rgba[(y * srcW + bx) * 4 + 3] > 28) {
            bridge = true;
            break;
          }
        }
        if (bridge) {
          ufUnion(c1 * 4 + 1, (c1 + 1) * 4 + 0);
          ufUnion(c1 * 4 + 3, (c1 + 1) * 4 + 2);
        }
      }
      if (cy + 1 < meshRows && cellActive[c1 + meshCols]) {
        const sx0 = Math.floor((cx * srcW) / meshCols);
        const sx1 = Math.min(srcW - 1, Math.ceil(((cx + 1) * srcW) / meshCols));
        const by = Math.max(1, Math.min(srcH - 1, Math.round(((cy + 1) * srcH) / meshRows)));
        let bridge = false;
        for (let x = sx0; x <= sx1; x++) {
          if (rgba[((by - 1) * srcW + x) * 4 + 3] > 28 && rgba[(by * srcW + x) * 4 + 3] > 28) {
            bridge = true;
            break;
          }
        }
        if (bridge) {
          ufUnion(c1 * 4 + 2, (c1 + meshCols) * 4 + 0);
          ufUnion(c1 * 4 + 3, (c1 + meshCols) * 4 + 1);
        }
      }
    }
  }

  const rootToVert = new Int32Array(totalCells * 4).fill(-1);
  const restUVList: number[] = [];
  const getVid = (cellIdx: number, corner: 0 | 1 | 2 | 3, cx: number, cy: number): number => {
    const root = ufFind(cellIdx * 4 + corner);
    let vid = rootToVert[root];
    if (vid === -1) {
      vid = restUVList.length >> 1;
      rootToVert[root] = vid;
      const gx = cx + (corner === 1 || corner === 3 ? 1 : 0);
      const gy = cy + (corner === 2 || corner === 3 ? 1 : 0);
      restUVList.push(gx / meshCols, gy / meshRows);
    }
    return vid;
  };

  const rawTriList: number[] = [];
  for (let cy = 0; cy < meshRows; cy++) {
    for (let cx = 0; cx < meshCols; cx++) {
      const cIdx = cy * meshCols + cx;
      if (!cellActive[cIdx]) continue;
      const vTL = getVid(cIdx, 0, cx, cy);
      const vTR = getVid(cIdx, 1, cx, cy);
      const vBL = getVid(cIdx, 2, cx, cy);
      const vBR = getVid(cIdx, 3, cx, cy);
      if (((cx + cy) & 1) === 0) {
        rawTriList.push(vTL, vTR, vBR, vTL, vBR, vBL);
      } else {
        rawTriList.push(vTL, vTR, vBL, vTR, vBR, vBL);
      }
    }
  }

  let culledAirWebbingTriangles = 0;
  const keptTriList: number[] = [];
  for (let t = 0; t < rawTriList.length; t += 3) {
    const a = rawTriList[t];
    const b = rawTriList[t + 1];
    const c = rawTriList[t + 2];
    const u0 = restUVList[a * 2], v0 = restUVList[a * 2 + 1];
    const u1 = restUVList[b * 2], v1 = restUVList[b * 2 + 1];
    const u2 = restUVList[c * 2], v2 = restUVList[c * 2 + 1];
    const sup = classifyTriangleAlphaSupport(rgba, srcW, srcH, u0, v0, u1, v1, u2, v2, 8);
    if (sup.isPureAirOrWebbing || !hasOpaqueCentroidRgba(rgba, srcW, srcH, u0, v0, u1, v1, u2, v2, 4)) {
      culledAirWebbingTriangles++;
      continue;
    }
    keptTriList.push(a, b, c);
  }
  if (keptTriList.length < 6) return null;

  const rawVCount = restUVList.length >> 1;
  const used = new Uint8Array(rawVCount);
  for (let i = 0; i < keptTriList.length; i++) used[keptTriList[i]] = 1;
  const oldToNew = new Int32Array(rawVCount).fill(-1);
  const compactUV: number[] = [];
  for (let vi = 0; vi < rawVCount; vi++) {
    if (!used[vi]) continue;
    oldToNew[vi] = compactUV.length >> 1;
    compactUV.push(restUVList[vi * 2], restUVList[vi * 2 + 1]);
  }
  const vertexCount = compactUV.length >> 1;
  if (vertexCount < 4) return null;

  const restUV = new Float32Array(compactUV);
  const triangles = new Uint16Array(keptTriList.length);
  for (let i = 0; i < keptTriList.length; i++) {
    triangles[i] = oldToNew[keptTriList[i]];
  }

  let airWebbingTriangles = 0;
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t];
    const b = triangles[t + 1];
    const c = triangles[t + 2];
    if (
      !hasOpaqueCentroidRgba(
        rgba,
        srcW,
        srcH,
        restUV[a * 2],
        restUV[a * 2 + 1],
        restUV[b * 2],
        restUV[b * 2 + 1],
        restUV[c * 2],
        restUV[c * 2 + 1],
        4
      )
    ) {
      airWebbingTriangles++;
    }
  }

  const vertexShade = new Float32Array(vertexCount).fill(1);
  const vertexRegion = new Uint8Array(vertexCount).fill(1);
  const boneIndices = new Uint8Array(vertexCount * 4);
  const boneWeights = new Float32Array(vertexCount * 4);
  for (let vi = 0; vi < vertexCount; vi++) boneWeights[vi * 4] = 1;

  return {
    vertexCount,
    restUV,
    boneIndices,
    boneWeights,
    vertexShade,
    vertexShadeMirrored: vertexShade,
    vertexRegion,
    triangles,
    triangleLayer: new Uint8Array(triangles.length / 3).fill(2),
    trianglesMirrored: triangles,
    bones: [],
    leftHasRigidProp: false,
    rightHasRigidProp: false,
    severedLoops: [],
    culledAirWebbingTriangles,
    inpaintedDims: { w: srcW, h: srcH },
    meshCols,
    meshRows,
    sharedJointSeamEdges: 0,
    airWebbingTriangles,
  };
}

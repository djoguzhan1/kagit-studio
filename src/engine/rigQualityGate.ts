import {
  evaluateCreaseVolumeBulge2D,
  evaluatePolarCoRPoint2D,
  resolveDistalHingePivotUV,
  type GpuBoneTransform2D,
} from './renderParitySpec';
import { projectSimplexDuchiInPlace } from './sparseSolver';
import type { RigidAccessoryAttachment } from './unifiedBarrierSkinWeights';
import type {
  ConformingSkinnedMesh,
  RestBoneSpec,
  UniversalCreatureClass,
} from './conformingMeshEngine';
import type { FacialArchetypeProfile } from '../types/masterRig';

/**
 * Tier-3 Pure Rig Quality Gate, P=11 Pre-Smear Evaluator, Regional SPD Re-Heat
 * & Shared Binary Wire Manifest V1 (`rigQualityGate.ts`)
 * ---------------------------------------------------------------------------
 * Static value imports: ONLY `./renderParitySpec`, `./unifiedBarrierSkinWeights`, `./sparseSolver`.
 * Zero DOM/Canvas APIs, zero store/export/UI imports (Tarjan SCC === 0).
 */

export const INKTROPE_RIG_PACK_WIRE_MAGIC = 0x47524b49; // 'IKRG' LE
export const INKTROPE_RIG_PACK_WIRE_VERSION = 1;

export interface Stage5QualityReport {
  passed: boolean;
  poseCount: 11;
  jMin: number; // > 0.25
  kappaMax: number; // <= 4.5
  detJFaceMin: number; // >= 0.15
  invertedTriangles: number; // === 0
  maxSeamGapPx: number; // <= 0.5
  airWebbingTriangles: number; // === 0
  disconnectedUnattachedIslands: number; // === 0
  minTriangleAngleDeg: number; // >= 25.0
  maxWeightSumError: number; // <= 1e-6
  reheatedRegionsCount: number;
  gateElapsedMs: number;
  reheatElapsedMs: number;
}

export interface RigPackSliceRef {
  byteOffset: number;
  byteLength: number;
}

export interface RigPackBinaryManifestV1 {
  magic: typeof INKTROPE_RIG_PACK_WIRE_MAGIC;
  version: typeof INKTROPE_RIG_PACK_WIRE_VERSION;
  sha256Source: string;
  creatureClass: UniversalCreatureClass;
  headBoneIdx: number;
  vertexCount: number;
  headVertexCount: number;
  triangleCount: number;
  auxAtlasW: 256 | 512;
  auxAtlasH: 128 | 256;
  facialProfile?: FacialArchetypeProfile;
  bones: RestBoneSpec[];
  qualityGate: Stage5QualityReport;
  /** Tightly packed 16-byte-aligned TypedArray slices inside the `.rig.bin` payload */
  slices: {
    restUV: RigPackSliceRef; // Float32Array (V*2)
    boneIndices: RigPackSliceRef; // Uint8Array (V*4)
    boneWeights: RigPackSliceRef; // Float32Array (V*4)
    corUV: RigPackSliceRef; // Float32Array (V*2)
    faceMetaUint16: RigPackSliceRef; // Uint16Array (V*2)
    psdDataFloat32: RigPackSliceRef; // Float32Array (V*4)
    triangles: RigPackSliceRef; // Uint16Array (T*3)
    triangleRole: RigPackSliceRef; // Uint8Array (T)
    isZeroAreaSlit: RigPackSliceRef; // Uint8Array (T)
    trianglesMirrored: RigPackSliceRef; // Uint16Array (T*3)
    vertexShade: RigPackSliceRef; // Float32Array (V)
    vertexRegion: RigPackSliceRef; // Uint8Array (V)
    auxAtlasRgba: RigPackSliceRef; // Uint8Array (W*H*4 premul)
    miniAtlasRgba?: RigPackSliceRef; // Uint8Array (SocketMiniAtlas)
    boneIndices2?: RigPackSliceRef; // Uint8Array (V*8)
    boneWeights2?: RigPackSliceRef; // Float32Array (V*8)
  };
}

export interface EvaluateStage5Options {
  width?: number;
  height?: number;
  autoReheat?: boolean;
}

export interface ReheatRegionResult {
  updatedCount: number;
  elapsedMs: number;
}

const REHEAT_MAX_ACTIVE_VERTS = 120;
const REHEAT_SPD_ITERS = 4;
const MAX_BONE_SLOTS = 32;

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function align16(n: number): number {
  return (n + 15) & ~15;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function isArmLBone(b: number): boolean {
  return b === 3 || b === 4 || b === 13 || b === 14;
}
function isArmRBone(b: number): boolean {
  return b === 5 || b === 6 || b === 15 || b === 16;
}
function isLegLBone(b: number): boolean {
  return b === 7 || b === 8 || b === 17 || b === 18;
}
function isLegRBone(b: number): boolean {
  return b === 9 || b === 10 || b === 19 || b === 20;
}
function isTorsoCoreBone(b: number): boolean {
  return b === 0 || b === 1 || b === 2 || b === 11 || b === 12 || b === 13 || b === 15;
}

function getSharedJointPivotHumanoid(
  bones: ReadonlyArray<RestBoneSpec>,
  rawA: number,
  rawB: number
): { x: number; y: number } | null {
  const nb = bones.length;
  if (rawA < 0 || rawA >= nb || rawB < 0 || rawB >= nb) return null;
  const lo = Math.min(rawA, rawB);
  const hi = Math.max(rawA, rawB);
  if (lo === hi) return bones[lo].start;
  if ((isArmLBone(lo) && isTorsoCoreBone(hi)) || (isArmLBone(hi) && isTorsoCoreBone(lo))) {
    return bones[3]?.start ?? bones[lo].start;
  }
  if ((isArmRBone(lo) && isTorsoCoreBone(hi)) || (isArmRBone(hi) && isTorsoCoreBone(lo))) {
    return bones[5]?.start ?? bones[lo].start;
  }
  if ((isLegLBone(lo) && isTorsoCoreBone(hi)) || (isLegLBone(hi) && isTorsoCoreBone(lo))) {
    return bones[7]?.start ?? bones[lo].start;
  }
  if ((isLegRBone(lo) && isTorsoCoreBone(hi)) || (isLegRBone(hi) && isTorsoCoreBone(lo))) {
    return bones[9]?.start ?? bones[lo].start;
  }
  if (bones[lo].parent === hi) return bones[lo].start;
  if (bones[hi].parent === lo) return bones[hi].start;
  const pLo = bones[lo].parent;
  const pHi = bones[hi].parent;
  if (pLo >= 0 && pLo < nb && bones[pLo].parent === hi) return bones[lo].start;
  if (pHi >= 0 && pHi < nb && bones[pHi].parent === lo) return bones[hi].start;
  return {
    x: (bones[lo].start.x + bones[hi].start.x) * 0.5,
    y: (bones[lo].start.y + bones[hi].start.y) * 0.5,
  };
}

function resolveSharedCreatureJointPivotLocal(
  bones: ReadonlyArray<RestBoneSpec>,
  ba: number,
  bb: number
): { x: number; y: number } {
  const boneA = bones[ba];
  const boneB = bones[bb];
  if (!boneA || !boneB) return { x: 0.5, y: 0.5 };
  if (boneA.parent === bb) return boneA.start;
  if (boneB.parent === ba) return boneB.start;
  const pA = boneA.parent;
  const pB = boneB.parent;
  if (pA >= 0 && pA === pB) {
    return {
      x: (boneA.start.x + boneB.start.x) * 0.5,
      y: (boneA.start.y + boneB.start.y) * 0.5,
    };
  }
  if (pA >= 0 && bones[pA]?.parent === bb) return boneA.start;
  if (pB >= 0 && bones[pB]?.parent === ba) return boneB.start;
  return {
    x: (boneA.start.x + boneB.start.x) * 0.5,
    y: (boneA.start.y + boneB.start.y) * 0.5,
  };
}

function recomputeVertexCorUV(
  mesh: ConformingSkinnedMesh,
  vi: number,
  isHumanoid21: boolean
): void {
  const corUV = mesh.corUV;
  if (!corUV || vi * 2 + 1 >= corUV.length) return;
  const bones = mesh.bones;
  if (!bones || bones.length === 0) {
    corUV[vi * 2] = -1;
    corUV[vi * 2 + 1] = -1;
    return;
  }

  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const o4 = vi * 4;
  const w0 = bWt[o4];
  if (w0 >= 0.998) {
    corUV[vi * 2] = -1;
    corUV[vi * 2 + 1] = -1;
    return;
  }

  if (isHumanoid21) {
    let wArmL = 0;
    let wArmR = 0;
    let wLegL = 0;
    let wLegR = 0;
    let torsoWeightSum = 0;
    for (let s = 0; s < 4; s++) {
      const sw = bWt[o4 + s];
      if (sw <= 0.0005) break;
      const sb = bIdx[o4 + s];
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
      const rStart = bones[rootBoneIdx]?.start;
      if (rStart) {
        corUV[vi * 2] = clamp01(rStart.x);
        corUV[vi * 2 + 1] = clamp01(rStart.y);
        return;
      }
    }
  }

  let cxSum = 0;
  let cySum = 0;
  let wPairSum = 0;
  for (let a = 0; a < 4; a++) {
    const wa = bWt[o4 + a];
    if (wa <= 0.0005) break;
    const ba = bIdx[o4 + a];
    for (let b = a + 1; b < 4; b++) {
      const wb = bWt[o4 + b];
      if (wb <= 0.0005) break;
      const bb = bIdx[o4 + b];
      if (isHumanoid21) {
        const jp = getSharedJointPivotHumanoid(bones, ba, bb);
        if (!jp) continue;
        const pw = wa * wb;
        cxSum += jp.x * pw;
        cySum += jp.y * pw;
        wPairSum += pw;
      } else {
        const jp = resolveSharedCreatureJointPivotLocal(bones, ba, bb);
        const pw = wa * wb;
        cxSum += jp.x * pw;
        cySum += jp.y * pw;
        wPairSum += pw;
      }
    }
  }

  if (wPairSum > 1e-6) {
    corUV[vi * 2] = clamp01(cxSum / wPairSum);
    corUV[vi * 2 + 1] = clamp01(cySum / wPairSum);
  } else {
    const b0 = bIdx[o4];
    const b1 = bIdx[o4 + 1];
    const hinge = resolveDistalHingePivotUV(bones, b0, b1);
    if (hinge && bWt[o4 + 1] > 1e-4) {
      corUV[vi * 2] = clamp01(hinge.x);
      corUV[vi * 2 + 1] = clamp01(hinge.y);
    } else {
      corUV[vi * 2] = -1;
      corUV[vi * 2 + 1] = -1;
    }
  }
}

// ============================================================================
// Reusable Zero-GC Scratch Buffers for Stage 5 Gate & SPD Re-Heat
// ============================================================================

let _posScratch = new Float32Array(4096);
let _untangleAccum = new Float32Array(4096);
let _untangleCount = new Uint16Array(2048);
let _untangleMask = new Uint8Array(2048);
let _untangleVertList = new Int32Array(2048);
let _badTriList = new Int32Array(1024);
let _inBadTri = new Uint8Array(2048);
let _reheatRingDepth = new Int8Array(2048).fill(-1);
let _reheatLocalIdx = new Int32Array(2048).fill(-1);

const _localRot = new Float64Array(MAX_BONE_SLOTS);
const _worldPivotX = new Float64Array(MAX_BONE_SLOTS);
const _worldPivotY = new Float64Array(MAX_BONE_SLOTS);
const _worldRot = new Float64Array(MAX_BONE_SLOTS);
const _resolvedBone = new Uint8Array(MAX_BONE_SLOTS);
const _gpuBones: GpuBoneTransform2D[] = Array.from({ length: MAX_BONE_SLOTS }, () => ({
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
}));
const _boneM00 = new Float64Array(MAX_BONE_SLOTS);
const _boneM01 = new Float64Array(MAX_BONE_SLOTS);
const _boneTx = new Float64Array(MAX_BONE_SLOTS);
const _boneM10 = new Float64Array(MAX_BONE_SLOTS);
const _boneM11 = new Float64Array(MAX_BONE_SLOTS);
const _boneTy = new Float64Array(MAX_BONE_SLOTS);
const _boneTheta = new Float64Array(MAX_BONE_SLOTS);
const _boneSx = new Float64Array(MAX_BONE_SLOTS);
const _boneSy = new Float64Array(MAX_BONE_SLOTS);
const _corScratch = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _gpuBonesSliceCache = new Map<number, GpuBoneTransform2D[]>();

function getGpuBonesView(B: number): GpuBoneTransform2D[] {
  let view = _gpuBonesSliceCache.get(B);
  if (!view) {
    view = _gpuBones.slice(0, B);
    _gpuBonesSliceCache.set(B, view);
  }
  return view;
}

interface WeightEvalCache {
  reheatSeq: number;
  bIdxRef: Uint8Array | undefined;
  bWtRef: Float32Array | undefined;
  corUVRef: Float32Array | undefined;
  creaseRef: Float32Array | undefined;
  boneCount: number;
  restPxX: Float32Array;
  restPxY: Float32Array;
  corValid: Uint8Array;
  corX: Float32Array;
  corY: Float32Array;
  rigidVerts: Int32Array;
  rigidVertBone: Int16Array;
  rigidVertCount: number;
  blendedVerts: Int32Array;
  blendedVertCount: number;
  nonRigidTris: Int32Array;
  nonRigidTriCount: number;
  triRigidBone: Int16Array;
  maxWeightSumError: number;
  hasValidWeights: boolean;
}

interface TriAdjCache {
  nbrOffsets: Uint32Array;
  nbrIndices: Uint32Array;
  vertTriOffsets: Uint32Array;
  vertTriIndices: Uint32Array;
  seamGroupOffsets: Uint32Array;
  seamGroupVerts: Int32Array;
  seamGroupOfVert: Int32Array;
  seamGroupCount: number;
  minTriangleAngleDeg: number;
  invDm00: Float32Array;
  invDm01: Float32Array;
  invDm10: Float32Array;
  invDm11: Float32Array;
  dm00: Float32Array;
  dm01: Float32Array;
  dm10: Float32Array;
  dm11: Float32Array;
  restAreaSign: Int8Array;
  absRestDetPx: Float32Array;
  triFaceFlag: Uint8Array;
  faceTriCount: number;
  width: number;
  height: number;
  weightCache?: WeightEvalCache;
}

const _triAdjCache = new WeakMap<Uint16Array, TriAdjCache>();
const _meshReheatSeq = new WeakMap<ConformingSkinnedMesh, number>();

function getOrBuildMeshTopoCache(
  mesh: ConformingSkinnedMesh,
  W: number,
  H: number
): TriAdjCache {
  const tris = mesh.triangles;
  const cached = _triAdjCache.get(tris);
  if (cached && cached.width === W && cached.height === H) return cached;

  const V = mesh.vertexCount | 0;
  const triCount = Math.floor(tris.length / 3);
  const isZeroAreaSlit = mesh.isZeroAreaSlit;
  const triRole = mesh.triangleRole;
  const faceMeta = mesh.faceMetaUint16;
  const restUV = mesh.restUV;
  const adjSets: Array<Set<number>> = Array.from({ length: V }, () => new Set<number>());
  let minAng = 180;
  let nonSlit = 0;
  let faceTriCount = 0;
  const areaEps = 1e-10 * W * H;

  const invDm00 = new Float32Array(triCount);
  const invDm01 = new Float32Array(triCount);
  const invDm10 = new Float32Array(triCount);
  const invDm11 = new Float32Array(triCount);
  const dm00Arr = new Float32Array(triCount);
  const dm01Arr = new Float32Array(triCount);
  const dm10Arr = new Float32Array(triCount);
  const dm11Arr = new Float32Array(triCount);
  const restAreaSign = new Int8Array(triCount);
  const absRestDetPx = new Float32Array(triCount);
  const triFaceFlag = new Uint8Array(triCount);

  for (let t = 0; t < triCount; t++) {
    if (isZeroAreaSlit && isZeroAreaSlit[t] === 1) continue;
    const base = t * 3;
    const a = tris[base];
    const b = tris[base + 1];
    const c = tris[base + 2];
    if (a >= V || b >= V || c >= V) continue;
    if (a !== b) {
      adjSets[a].add(b);
      adjSets[b].add(a);
    }
    if (b !== c) {
      adjSets[b].add(c);
      adjSets[c].add(b);
    }
    if (c !== a) {
      adjSets[c].add(a);
      adjSets[a].add(c);
    }
    if (restUV) {
      const ax = restUV[a * 2] * W;
      const ay = restUV[a * 2 + 1] * H;
      const bx = restUV[b * 2] * W;
      const by = restUV[b * 2 + 1] * H;
      const cx = restUV[c * 2] * W;
      const cy = restUV[c * 2 + 1] * H;
      const d00 = bx - ax;
      const d01 = cx - ax;
      const d10 = by - ay;
      const d11 = cy - ay;
      const det = d00 * d11 - d01 * d10;
      if (Number.isFinite(det) && Math.abs(det) > areaEps) {
        nonSlit++;
        const invDet = 1.0 / det;
        dm00Arr[t] = d00;
        dm01Arr[t] = d01;
        dm10Arr[t] = d10;
        dm11Arr[t] = d11;
        invDm00[t] = d11 * invDet;
        invDm01[t] = -d01 * invDet;
        invDm10[t] = -d10 * invDet;
        invDm11[t] = d00 * invDet;
        restAreaSign[t] = det > 0 ? 1 : -1;
        absRestDetPx[t] = Math.abs(det);

        const ang = computeTriangleMinAngleDeg(ax, ay, bx, by, cx, cy);
        if (ang < minAng) minAng = ang;

        let isFace = false;
        const vReg = mesh.vertexRegion;
        const inHeadRegion =
          !vReg ||
          a >= vReg.length ||
          b >= vReg.length ||
          c >= vReg.length ||
          (vReg[a] === 0 && vReg[b] === 0 && vReg[c] === 0);
        if (inHeadRegion) {
          if (triRole && t < triRole.length) {
            const r = triRole[t];
            if (r === 0 || r === 1 || r === 2 || r === 3) {
              if (faceMeta && a * 2 + 1 < faceMeta.length) {
                isFace = faceMeta[a * 2] > 0 || faceMeta[b * 2] > 0 || faceMeta[c * 2] > 0;
              } else {
                isFace = r === 1 || r === 2;
              }
            }
          } else if (faceMeta && a * 2 + 1 < faceMeta.length) {
            isFace = faceMeta[a * 2] > 0 && faceMeta[b * 2] > 0 && faceMeta[c * 2] > 0;
          } else if (vReg && a < vReg.length) {
            isFace = true;
          }
        }
        triFaceFlag[t] = isFace ? 1 : 0;
        if (isFace) faceTriCount++;
      }
    }
  }
  if (nonSlit === 0) minAng = 0;

  const nbrOffsets = new Uint32Array(V + 1);
  let total = 0;
  for (let v = 0; v < V; v++) {
    nbrOffsets[v] = total;
    total += adjSets[v].size;
  }
  nbrOffsets[V] = total;
  const nbrIndices = new Uint32Array(total);
  let cur = 0;
  for (let v = 0; v < V; v++) {
    for (const nb of adjSets[v]) nbrIndices[cur++] = nb;
  }

  const vTriCounts = new Uint32Array(V);
  for (let t = 0; t < triCount; t++) {
    if (restAreaSign[t] === 0) continue;
    const base = t * 3;
    vTriCounts[tris[base]]++;
    vTriCounts[tris[base + 1]]++;
    vTriCounts[tris[base + 2]]++;
  }
  const vertTriOffsets = new Uint32Array(V + 1);
  let totalVT = 0;
  for (let v = 0; v < V; v++) {
    vertTriOffsets[v] = totalVT;
    totalVT += vTriCounts[v];
  }
  vertTriOffsets[V] = totalVT;
  const vertTriIndices = new Uint32Array(totalVT);
  const vTriCursor = vertTriOffsets.slice(0, V);
  for (let t = 0; t < triCount; t++) {
    if (restAreaSign[t] === 0) continue;
    const base = t * 3;
    const a = tris[base], b = tris[base + 1], c = tris[base + 2];
    vertTriIndices[vTriCursor[a]++] = t;
    vertTriIndices[vTriCursor[b]++] = t;
    vertTriIndices[vTriCursor[c]++] = t;
  }

  const seamGroups = collectCoincidentSameBoneGroups(mesh);
  const seamGroupOfVert = new Int32Array(V).fill(-1);
  for (let g = 0; g < seamGroups.length; g++) {
    const grp = seamGroups[g];
    for (let k = 0; k < grp.length; k++) {
      seamGroupOfVert[grp[k]] = g;
    }
  }
  // Also include coincident K23 zero-area slit twin vertices (`isZeroAreaSlit[t] === 1`)
  if (isZeroAreaSlit && restUV) {
    const slitPairs: Array<[number, number]> = [];
    for (let t = 0; t < triCount; t++) {
      if (isZeroAreaSlit[t] !== 1) continue;
      const base = t * 3;
      const vs = [tris[base], tris[base + 1], tris[base + 2]];
      for (let i = 0; i < 3; i++) {
        for (let j = i + 1; j < 3; j++) {
          const u = vs[i];
          const v = vs[j];
          if (u < V && v < V && u !== v) {
            const du = restUV[u * 2] - restUV[v * 2];
            const dv = restUV[u * 2 + 1] - restUV[v * 2 + 1];
            if (du * du + dv * dv <= 1e-8) {
              slitPairs.push([u, v]);
            }
          }
        }
      }
    }
    for (const [u, v] of slitPairs) {
      const gu = seamGroupOfVert[u];
      const gv = seamGroupOfVert[v];
      if (gu === -1 && gv === -1) {
        const ng = seamGroups.length;
        seamGroups.push([u, v]);
        seamGroupOfVert[u] = ng;
        seamGroupOfVert[v] = ng;
      } else if (gu >= 0 && gv === -1) {
        seamGroups[gu].push(v);
        seamGroupOfVert[v] = gu;
      } else if (gv >= 0 && gu === -1) {
        seamGroups[gv].push(u);
        seamGroupOfVert[u] = gv;
      } else if (gu !== gv) {
        const targetGrp = seamGroups[gu];
        for (const mv of seamGroups[gv]) {
          targetGrp.push(mv);
          seamGroupOfVert[mv] = gu;
        }
        seamGroups[gv] = [];
      }
    }
  }
  const filteredSeamGroups = seamGroups.filter((grp) => grp.length > 1);
  seamGroupOfVert.fill(-1);
  const seamGroupCount = filteredSeamGroups.length;
  const seamGroupOffsets = new Uint32Array(seamGroupCount + 1);
  let totalSeamVerts = 0;
  for (let g = 0; g < seamGroupCount; g++) {
    const grp = filteredSeamGroups[g];
    seamGroupOffsets[g] = totalSeamVerts;
    totalSeamVerts += grp.length;
    for (let k = 0; k < grp.length; k++) {
      seamGroupOfVert[grp[k]] = g;
    }
  }
  seamGroupOffsets[seamGroupCount] = totalSeamVerts;
  const seamGroupVerts = new Int32Array(totalSeamVerts);
  let sgCur = 0;
  for (let g = 0; g < seamGroupCount; g++) {
    const grp = filteredSeamGroups[g];
    for (let k = 0; k < grp.length; k++) seamGroupVerts[sgCur++] = grp[k];
  }

  const entry: TriAdjCache = {
    nbrOffsets,
    nbrIndices,
    vertTriOffsets,
    vertTriIndices,
    seamGroupOffsets,
    seamGroupVerts,
    seamGroupOfVert,
    seamGroupCount,
    minTriangleAngleDeg: minAng,
    invDm00,
    invDm01,
    invDm10,
    invDm11,
    dm00: dm00Arr,
    dm01: dm01Arr,
    dm10: dm10Arr,
    dm11: dm11Arr,
    restAreaSign,
    absRestDetPx,
    triFaceFlag,
    faceTriCount,
    width: W,
    height: H,
  };
  _triAdjCache.set(tris, entry);
  return entry;
}

function getOrBuildWeightEvalCache(
  mesh: ConformingSkinnedMesh,
  topo: TriAdjCache,
  W: number,
  H: number
): WeightEvalCache {
  const seq = _meshReheatSeq.get(mesh) ?? 0;
  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const corUV = mesh.corUV;
  const creaseData = mesh.creaseJointData;
  const bones = mesh.bones ?? [];
  const B = bones.length;
  const wc = topo.weightCache;
  if (
    wc &&
    wc.reheatSeq === seq &&
    wc.bIdxRef === bIdx &&
    wc.bWtRef === bWt &&
    wc.corUVRef === corUV &&
    wc.creaseRef === creaseData &&
    wc.boneCount === B
  ) {
    return wc;
  }

  const V = mesh.vertexCount | 0;
  const tris = mesh.triangles;
  const triCount = Math.floor(tris.length / 3);
  const restUV = mesh.restUV;
  const hasValidWeights = Boolean(bIdx && bWt && bIdx.length >= V * 4 && bWt.length >= V * 4);
  const hasCor = Boolean(corUV && corUV.length >= V * 2);

  let maxWeightSumError = 0;
  const restPxX = new Float32Array(V);
  const restPxY = new Float32Array(V);
  const corValid = new Uint8Array(V);
  const corX = new Float32Array(V);
  const corY = new Float32Array(V);
  const rigidVerts = new Int32Array(V);
  const rigidVertBone = new Int16Array(V);
  const blendedVerts = new Int32Array(V);
  let rigidVertCount = 0;
  let blendedVertCount = 0;

  for (let v = 0; v < V; v++) {
    restPxX[v] = restUV[v * 2] * W;
    restPxY[v] = restUV[v * 2 + 1] * H;
    if (!hasValidWeights || B === 0) {
      blendedVerts[blendedVertCount++] = v;
      continue;
    }
    const o4 = v * 4;
    const w0 = bWt[o4];
    const w1 = bWt[o4 + 1];
    const w2 = bWt[o4 + 2];
    const w3 = bWt[o4 + 3];
    if (!Number.isFinite(w0) || !Number.isFinite(w1) || !Number.isFinite(w2) || !Number.isFinite(w3)) {
      maxWeightSumError = 1;
    } else {
      const err = Math.abs(w0 + w1 + w2 + w3 - 1.0);
      if (err > maxWeightSumError) maxWeightSumError = err;
    }

    const b0 = bIdx[o4];
    if (w0 >= 0.999999 && b0 < B) {
      rigidVerts[rigidVertCount] = v;
      rigidVertBone[rigidVertCount] = b0;
      rigidVertCount++;
    } else {
      blendedVerts[blendedVertCount++] = v;
      let valid = hasCor && corUV![v * 2] >= -0.5;
      let cx = valid ? corUV![v * 2] * W : 0;
      let cy = valid ? corUV![v * 2 + 1] * H : 0;
      if (!valid && w1 > 1e-6) {
        const hp = resolveDistalHingePivotUV(bones, b0, bIdx[o4 + 1]);
        if (hp) {
          valid = true;
          cx = hp.x * W;
          cy = hp.y * H;
        }
      }
      corValid[v] = valid ? 1 : 0;
      corX[v] = cx;
      corY[v] = cy;
    }
  }

  const triRigidBone = new Int16Array(triCount);
  const nonRigidTris = new Int32Array(triCount);
  let nonRigidTriCount = 0;
  const { restAreaSign, triFaceFlag } = topo;

  for (let t = 0; t < triCount; t++) {
    if (restAreaSign[t] === 0) {
      triRigidBone[t] = -1;
      continue;
    }
    const base = t * 3;
    const a = tris[base];
    const b = tris[base + 1];
    const c = tris[base + 2];
    let rigidB = -1;
    if (hasValidWeights && B > 0 && triFaceFlag[t] === 0) {
      const ba = bIdx[a * 4];
      if (
        bWt[a * 4] >= 0.999999 &&
        bWt[b * 4] >= 0.999999 &&
        bWt[c * 4] >= 0.999999 &&
        bIdx[b * 4] === ba &&
        bIdx[c * 4] === ba &&
        ba < B &&
        (!creaseData ||
          (creaseData[a * 4] <= 1e-5 &&
            creaseData[b * 4] <= 1e-5 &&
            creaseData[c * 4] <= 1e-5))
      ) {
        rigidB = ba;
      }
    }
    triRigidBone[t] = rigidB;
    if (rigidB < 0) {
      nonRigidTris[nonRigidTriCount++] = t;
    }
  }

  const built: WeightEvalCache = {
    reheatSeq: seq,
    bIdxRef: bIdx,
    bWtRef: bWt,
    corUVRef: corUV,
    creaseRef: creaseData,
    boneCount: B,
    restPxX,
    restPxY,
    corValid,
    corX,
    corY,
    rigidVerts,
    rigidVertBone,
    rigidVertCount,
    blendedVerts,
    blendedVertCount,
    nonRigidTris,
    nonRigidTriCount,
    triRigidBone,
    maxWeightSumError,
    hasValidWeights,
  };
  topo.weightCache = built;
  return built;
}

// Reusable scratch for reheatMeshRegionSPD (<= 120 active verts + boundary)
const _reheatDenseW = new Float64Array(256 * MAX_BONE_SLOTS);
const _reheatDenseOrig = new Float64Array(256 * MAX_BONE_SLOTS);
const _reheatDenseNext = new Float64Array(256 * MAX_BONE_SLOTS);
const _reheatPatchVerts = new Int32Array(256);
const _reheatIsFixed = new Uint8Array(256);
const _reheatDiagSum = new Float64Array(256);
const _reheatEdgeOffsets = new Uint16Array(257);
const _reheatEdgeTargets = new Uint16Array(256 * 32);
const _reheatEdgeWeights = new Float64Array(256 * 32);
const _reheatTopIdx = new Uint8Array(4);
const _reheatTopVal = new Float64Array(4);

function ensureEvalScratch(vCount: number, triCount: number): void {
  if (_posScratch.length < vCount * 2) {
    const cap2 = Math.max(vCount * 2, _posScratch.length * 2);
    _posScratch = new Float32Array(cap2);
    _untangleAccum = new Float32Array(cap2);
  } else if (_untangleAccum.length < vCount * 2) {
    _untangleAccum = new Float32Array(_posScratch.length);
  }
  if (_untangleMask.length < vCount) {
    const cap1 = Math.max(vCount, _untangleMask.length * 2);
    _untangleMask = new Uint8Array(cap1);
    _untangleCount = new Uint16Array(cap1);
    _untangleVertList = new Int32Array(cap1);
    _reheatRingDepth = new Int8Array(cap1).fill(-1);
    _reheatLocalIdx = new Int32Array(cap1).fill(-1);
  }
  if (_inBadTri.length < triCount) {
    const cap = Math.max(triCount, _inBadTri.length * 2);
    _badTriList = new Int32Array(cap);
    _inBadTri = new Uint8Array(cap);
  }
}

interface StressPoseSpec {
  sqX: number;
  sqY: number;
  isShockTake: boolean;
  localRot: Float64Array;
}

const _poseLocalRotScratch = Array.from({ length: 11 }, () => new Float64Array(MAX_BONE_SLOTS));
const _stressPoseSpecs: StressPoseSpec[] = _poseLocalRotScratch.map((localRot, p) => ({
  sqX: 1.0,
  sqY: 1.0,
  isShockTake: p === 9,
  localRot,
}));

function build11StressPoses(
  bones: ReadonlyArray<RestBoneSpec>,
  isHumanoid21: boolean,
  isRigidMechanical: boolean,
  headBoneIdx: number
): StressPoseSpec[] {
  const B = Math.min(MAX_BONE_SLOTS, bones.length);
  const clampX = (sqY: number): number => {
    if (isRigidMechanical) return 1.0;
    const clampedY = Math.max(0.65, Math.min(1.45, sqY));
    return Math.pow(clampedY, -0.75);
  };

  for (let p = 0; p < 11; p++) {
    _poseLocalRotScratch[p].fill(0, 0, B);
  }

  const setRot = (p: number, idx: number, rad: number) => {
    if (idx >= 0 && idx < B) _poseLocalRotScratch[p][idx] = rad;
  };

  if (isHumanoid21) {
    // p=0: Rest
    // p=1: Walk Stride L
    setRot(1, 7, 0.52);
    setRot(1, 8, -0.25);
    setRot(1, 9, -0.45);
    setRot(1, 10, -0.20);
    setRot(1, 3, -0.35);
    setRot(1, 5, 0.35);

    // p=2: Walk Stride R
    setRot(2, 7, -0.45);
    setRot(2, 8, -0.20);
    setRot(2, 9, 0.52);
    setRot(2, 10, -0.25);
    setRot(2, 3, 0.35);
    setRot(2, 5, -0.35);

    // p=3: High Kick
    setRot(3, 11, -0.08);
    setRot(3, 1, -0.07);
    setRot(3, 7, -0.95);
    setRot(3, 8, 0.35);

    // p=4: Overhead Wave
    setRot(4, 15, 0.18);
    setRot(4, 5, 1.45);
    setRot(4, 6, 0.35);
    setRot(4, 2, -0.12);

    // p=5: Deep Crouch (sqY = 0.72)
    setRot(5, 11, 0.12);
    setRot(5, 7, -0.75);
    setRot(5, 8, 1.15);
    setRot(5, 9, -0.75);
    setRot(5, 10, 1.15);

    // p=6: Extreme Yaw / Mirror
    setRot(6, 2, -0.15);
    setRot(6, 3, 0.25);
    setRot(6, 5, -0.25);

    // p=7: Head Nod / Tilt
    setRot(7, 12, 0.16);
    setRot(7, 2, 0.28);

    // p=8 (p=9): Seated 95 deg Hip Flexion (1.658 rad)
    setRot(8, 11, 0.08);
    setRot(8, 1, 0.07);
    setRot(8, 7, -1.658);
    setRot(8, 8, 1.65);
    setRot(8, 9, -1.658);
    setRot(8, 10, 1.65);

    // p=9 (p=10): Extreme Shock Take (sqY = 1.45)
    setRot(9, 12, -0.05);
    setRot(9, 2, -0.10);
    setRot(9, 3, -0.45);
    setRot(9, 5, 0.45);

    // p=10 (p=11): Cross-Body 135 deg Reach (2.356 rad) + 25 deg Torso Lean (0.436 rad)
    setRot(10, 11, 0.218);
    setRot(10, 1, 0.218);
    setRot(10, 13, -0.22);
    setRot(10, 3, -1.18);
    setRot(10, 4, -1.176);
    setRot(10, 5, 0.45);
    setRot(10, 6, 0.40);
  } else {
    // Universal 7-class creature pose mapping
    for (let b = 0; b < B; b++) {
      const id = String(bones[b].id);
      const isHead = b === headBoneIdx || id.includes('head');
      const isTail = id.includes('tail') || id.includes('fin');
      const isUpperLimb =
        id.includes('arm') || id.includes('wing') || id.includes('front') || id.includes('tentacle');
      const isLowerLimb =
        id.includes('leg') || id.includes('back') || id.includes('hind') || id.includes('foot');
      const isSpine = id.includes('spine') || id.includes('chest') || id.includes('lumbar') || id.includes('body');

      if (isLowerLimb) {
        setRot(1, b, 0.42);
        setRot(2, b, -0.42);
        setRot(3, b, -0.78);
        setRot(5, b, -0.65);
        setRot(8, b, id.includes('lower') || id.includes('shin') ? 1.55 : -1.55);
      } else if (isUpperLimb) {
        setRot(1, b, -0.32);
        setRot(2, b, 0.32);
        setRot(4, b, 1.35);
        setRot(10, b, -1.15);
      } else if (isHead) {
        setRot(4, b, -0.12);
        setRot(6, b, -0.15);
        setRot(7, b, 0.28);
        setRot(9, b, -0.10);
      } else if (isSpine) {
        setRot(3, b, -0.12);
        setRot(8, b, 0.10);
        setRot(10, b, 0.22);
      } else if (isTail) {
        setRot(1, b, 0.25);
        setRot(2, b, -0.25);
        setRot(8, b, 0.35);
      }
    }
  }

  for (let p = 0; p < 11; p++) {
    let sqY = 1.0;
    let sqX = 1.0;
    if (p === 5) {
      sqY = 0.72;
      sqX = clampX(sqY);
    } else if (p === 6) {
      sqY = 1.0;
      sqX = -0.82;
    } else if (p === 9) {
      sqY = 1.45;
      sqX = clampX(sqY);
    }
    const spec = _stressPoseSpecs[p];
    spec.sqX = sqX;
    spec.sqY = sqY;
    spec.isShockTake = p === 9;
  }
  return _stressPoseSpecs;
}

function buildGpuBonesForStressPose(
  bones: ReadonlyArray<RestBoneSpec>,
  spec: StressPoseSpec,
  W: number,
  H: number
): void {
  const B = Math.min(MAX_BONE_SLOTS, bones.length);
  if (B <= 0) return;

  _localRot.set(spec.localRot.subarray(0, B));
  _resolvedBone.fill(0, 0, B);
  const restCenterX = W * 0.5;
  const restGroundY = H * 0.92;
  const polarSx = spec.sqX;
  const polarSy = spec.sqY;

  const evalBone = (i: number, depth: number): void => {
    if (_resolvedBone[i]) return;
    _resolvedBone[i] = 1;
    const bn = bones[i];
    const lx = bn.start.x * W;
    const ly = bn.start.y * H;
    const pIdx = bn.parent;
    const lRot = _localRot[i];

    if (pIdx < 0 || pIdx >= B || pIdx === i || depth > B) {
      _worldPivotX[i] = restCenterX + (lx - restCenterX) * polarSx;
      _worldPivotY[i] = restGroundY + (ly - restGroundY) * polarSy;
      _worldRot[i] = lRot;
    } else {
      if (!_resolvedBone[pIdx]) evalBone(pIdx, depth + 1);
      const prx = bones[pIdx].start.x * W;
      const pry = bones[pIdx].start.y * H;
      const dx = (lx - prx) * polarSx;
      const dy = (ly - pry) * polarSy;
      const pRot = _worldRot[pIdx];
      const c = Math.cos(pRot);
      const s = Math.sin(pRot);
      _worldPivotX[i] = _worldPivotX[pIdx] + dx * c - dy * s;
      _worldPivotY[i] = _worldPivotY[pIdx] + dx * s + dy * c;
      _worldRot[i] = pRot + lRot;
    }

    const r = _worldRot[i];
    const cosR = Math.cos(r);
    const sinR = Math.sin(r);
    const m00 = cosR * polarSx;
    const m01 = -sinR * polarSy;
    const m10 = sinR * polarSx;
    const m11 = cosR * polarSy;
    const tx = _worldPivotX[i] - (m00 * lx + m01 * ly);
    const ty = _worldPivotY[i] - (m10 * lx + m11 * ly);

    _boneM00[i] = m00;
    _boneM01[i] = m01;
    _boneTx[i] = tx;
    _boneM10[i] = m10;
    _boneM11[i] = m11;
    _boneTy[i] = ty;
    _boneTheta[i] = r;
    _boneSx[i] = polarSx;
    _boneSy[i] = polarSy;

    const gb = _gpuBones[i];
    gb.m00 = m00;
    gb.m01 = m01;
    gb.tx = tx;
    gb.m10 = m10;
    gb.m11 = m11;
    gb.ty = ty;
    gb.rotRad = r;
    gb.unwrappedRotRad = r;
    gb.sx = polarSx;
    gb.sy = polarSy;
  };

  for (let i = 0; i < B; i++) {
    evalBone(i, 0);
  }
}

function computeTriangleMinAngleDeg(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number
): number {
  const ab2 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay);
  const bc2 = (cx - bx) * (cx - bx) + (cy - by) * (cy - by);
  const ca2 = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy);
  if (ab2 <= 1e-12 || bc2 <= 1e-12 || ca2 <= 1e-12) return 0;

  const ab = Math.sqrt(ab2);
  const bc = Math.sqrt(bc2);
  const ca = Math.sqrt(ca2);

  const cosA = Math.max(-1, Math.min(1, (ab2 + ca2 - bc2) / (2 * ab * ca)));
  const cosB = Math.max(-1, Math.min(1, (ab2 + bc2 - ca2) / (2 * ab * bc)));
  const cosC = Math.max(-1, Math.min(1, (bc2 + ca2 - ab2) / (2 * bc * ca)));

  const deg = 180 / Math.PI;
  const aA = Math.acos(cosA) * deg;
  const aB = Math.acos(cosB) * deg;
  const aC = Math.acos(cosC) * deg;
  return Math.min(aA, aB, aC);
}

/**
 * Collects a 2-ring vertex neighborhood (`<= 120` vertices) around `badVertices`,
 * holds the outer boundary ring fixed, runs 4-iteration projected SPD Laplacian +
 * Duchi Euclidean simplex projection on `mesh.boneWeights`, AND recomputes `mesh.corUV`
 * for every modified vertex so `evaluatePolarCoRPoint2D` sees updated CoR pivots.
 */
export function reheatMeshRegionSPD(
  mesh: ConformingSkinnedMesh,
  badVertices: Uint32Array
): ReheatRegionResult {
  const t0 = nowMs();
  const V = mesh.vertexCount | 0;
  const B = mesh.bones ? Math.min(MAX_BONE_SLOTS, mesh.bones.length) : 0;
  if (V <= 0 || B <= 1 || !badVertices || badVertices.length === 0) {
    return { updatedCount: 0, elapsedMs: nowMs() - t0 };
  }

  const restUV = mesh.restUV;
  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const faceMeta = mesh.faceMetaUint16;
  const isHumanoid21 =
    B === 21 &&
    String(mesh.bones[0]?.id) === 'pelvis' &&
    String(mesh.bones[2]?.id) === 'head' &&
    String(mesh.bones[7]?.id) === 'leg_l_upper';

  if (!mesh.corUV || mesh.corUV.length < V * 2) {
    mesh.corUV = new Float32Array(V * 2).fill(-1);
  }

  const topo = getOrBuildMeshTopoCache(
    mesh,
    mesh.inpaintedDims?.w ?? 256,
    mesh.inpaintedDims?.h ?? 256
  );
  const { nbrOffsets, nbrIndices } = topo;

  ensureEvalScratch(V, Math.floor((mesh.triangles?.length ?? 0) / 3));

  // 2-ring BFS from badVertices, capped at REHEAT_MAX_ACTIVE_VERTS = 120 (zero-GC)
  let activeCount = 0;
  let patchCount = 0;

  for (let i = 0; i < badVertices.length && activeCount < REHEAT_MAX_ACTIVE_VERTS; i++) {
    const v = badVertices[i];
    if (v < V && _reheatRingDepth[v] < 0) {
      _reheatRingDepth[v] = 0;
      _reheatLocalIdx[v] = patchCount;
      _reheatPatchVerts[patchCount++] = v;
      activeCount++;
    }
  }

  for (let depth = 0; depth < 2 && activeCount < REHEAT_MAX_ACTIVE_VERTS; depth++) {
    const limit = activeCount;
    for (let i = 0; i < limit && activeCount < REHEAT_MAX_ACTIVE_VERTS; i++) {
      const u = _reheatPatchVerts[i];
      if (_reheatRingDepth[u] !== depth) continue;
      const start = nbrOffsets[u];
      const end = nbrOffsets[u + 1];
      for (let k = start; k < end && activeCount < REHEAT_MAX_ACTIVE_VERTS; k++) {
        const nb = nbrIndices[k];
        if (_reheatRingDepth[nb] < 0) {
          _reheatRingDepth[nb] = depth + 1;
          _reheatLocalIdx[nb] = patchCount;
          _reheatPatchVerts[patchCount++] = nb;
          activeCount++;
        }
      }
    }
  }

  if (activeCount === 0) {
    return { updatedCount: 0, elapsedMs: nowMs() - t0 };
  }

  // Collect boundary 1-hop neighbors outside activeVerts (held fixed)
  for (let i = 0; i < activeCount; i++) {
    const u = _reheatPatchVerts[i];
    const start = nbrOffsets[u];
    const end = nbrOffsets[u + 1];
    for (let k = start; k < end; k++) {
      const nb = nbrIndices[k];
      if (_reheatLocalIdx[nb] < 0 && patchCount < 256) {
        _reheatLocalIdx[nb] = patchCount;
        _reheatPatchVerts[patchCount++] = nb;
      }
    }
  }

  // Scatter sparse top-4 weights into dense patch buffer
  for (let li = 0; li < patchCount; li++) {
    const v = _reheatPatchVerts[li];
    const offD = li * B;
    _reheatDenseW.fill(0, offD, offD + B);
    const o4 = v * 4;
    for (let s = 0; s < 4; s++) {
      const bi = bIdx[o4 + s];
      const w = bWt[o4 + s];
      if (bi < B && w > 0 && Number.isFinite(w)) {
        _reheatDenseW[offD + bi] += w;
      }
    }
    for (let b = 0; b < B; b++) {
      const val = _reheatDenseW[offD + b];
      _reheatDenseOrig[offD + b] = val;
      _reheatDenseNext[offD + b] = val;
    }
  }

  // Lock outer boundary ring (index >= activeCount) and rigid accessories (role === 4)
  _reheatIsFixed.fill(0, 0, activeCount);
  _reheatIsFixed.fill(1, activeCount, patchCount);
  if (faceMeta) {
    for (let li = 0; li < activeCount; li++) {
      const v = _reheatPatchVerts[li];
      if (v * 2 + 1 < faceMeta.length && faceMeta[v * 2 + 1] === 4) {
        _reheatIsFixed[li] = 1;
      }
    }
  }

  // Compute positive inverse-distance SPD edge weights for each active local vertex into flat CSR
  let edgeCur = 0;
  const maxEdges = _reheatEdgeTargets.length;
  for (let li = 0; li < activeCount; li++) {
    _reheatEdgeOffsets[li] = edgeCur;
    const v = _reheatPatchVerts[li];
    const start = nbrOffsets[v];
    const end = nbrOffsets[v + 1];
    const vx = restUV[v * 2];
    const vy = restUV[v * 2 + 1];
    let dSum = 0;
    for (let k = start; k < end && edgeCur < maxEdges; k++) {
      const nb = nbrIndices[k];
      const nbLocal = _reheatLocalIdx[nb];
      if (nbLocal < 0) continue;
      const dist = Math.max(1e-3, Math.hypot(restUV[nb * 2] - vx, restUV[nb * 2 + 1] - vy));
      const ew = 1.0 / dist;
      _reheatEdgeTargets[edgeCur] = nbLocal;
      _reheatEdgeWeights[edgeCur] = ew;
      edgeCur++;
      dSum += ew;
    }
    _reheatDiagSum[li] = dSum;
  }
  _reheatEdgeOffsets[activeCount] = edgeCur;

  // 4-iteration projected SPD Laplacian (anchor alpha keeps operator strictly SPD)
  const alphaReg = 0.08;
  for (let iter = 0; iter < REHEAT_SPD_ITERS; iter++) {
    for (let li = 0; li < activeCount; li++) {
      if (_reheatIsFixed[li]) continue;
      const eStart = _reheatEdgeOffsets[li];
      const eEnd = _reheatEdgeOffsets[li + 1];
      const dSum = _reheatDiagSum[li];
      if (eEnd === eStart || dSum <= 0) continue;

      const offD = li * B;
      const anchorScale = alphaReg * dSum;
      const invDenom = 1.0 / (anchorScale + dSum);

      for (let b = 0; b < B; b++) {
        let num = anchorScale * _reheatDenseOrig[offD + b];
        for (let k = eStart; k < eEnd; k++) {
          num += _reheatEdgeWeights[k] * _reheatDenseW[_reheatEdgeTargets[k] * B + b];
        }
        _reheatDenseNext[offD + b] = num * invDenom;
      }
      projectSimplexDuchiInPlace(_reheatDenseNext, offD, B);
    }

    for (let li = 0; li < activeCount; li++) {
      if (_reheatIsFixed[li]) continue;
      const offD = li * B;
      for (let b = 0; b < B; b++) {
        _reheatDenseW[offD + b] = _reheatDenseNext[offD + b];
      }
    }
  }

  // Pack updated top-4 bone weights back, enforce Duchi simplex, and recompute corUV
  let updatedCount = 0;
  const touchedGroups = new Set<number>();
  const { seamGroupOfVert, seamGroupOffsets, seamGroupVerts } = topo;
  for (let li = 0; li < activeCount; li++) {
    if (_reheatIsFixed[li]) continue;
    const v = _reheatPatchVerts[li];
    const offD = li * B;

    _reheatTopIdx.fill(0);
    _reheatTopVal.fill(0);
    for (let b = 0; b < B; b++) {
      const w = _reheatDenseW[offD + b];
      if (w <= 0) continue;
      for (let k = 0; k < 4; k++) {
        if (w > _reheatTopVal[k]) {
          for (let s = 3; s > k; s--) {
            _reheatTopVal[s] = _reheatTopVal[s - 1];
            _reheatTopIdx[s] = _reheatTopIdx[s - 1];
          }
          _reheatTopVal[k] = w;
          _reheatTopIdx[k] = b;
          break;
        }
      }
    }

    projectSimplexDuchiInPlace(_reheatTopVal, 0, 4);
    const o4 = v * 4;
    let changed = false;
    for (let k = 0; k < 4; k++) {
      const newI = _reheatTopIdx[k];
      const newW = _reheatTopVal[k];
      if (bIdx[o4 + k] !== newI || Math.abs(bWt[o4 + k] - newW) > 1e-7) {
        changed = true;
      }
      bIdx[o4 + k] = newI;
      bWt[o4 + k] = newW;
    }

    if (changed) {
      recomputeVertexCorUV(mesh, v, isHumanoid21);
      updatedCount++;
      const g = seamGroupOfVert[v];
      if (g >= 0) touchedGroups.add(g);
    }
  }

  // Synchronize boneIndices, boneWeights, and corUV across all coincident seam / K23 slit twin groups
  if (touchedGroups.size > 0) {
    for (const g of touchedGroups) {
      const gs = seamGroupOffsets[g];
      const ge = seamGroupOffsets[g + 1];
      const gLen = ge - gs;
      if (gLen <= 1) continue;
      _reheatDenseNext.fill(0, 0, B);
      for (let k = gs; k < ge; k++) {
        const vk = seamGroupVerts[k];
        const o4 = vk * 4;
        for (let s = 0; s < 4; s++) {
          const bi = bIdx[o4 + s];
          const w = bWt[o4 + s];
          if (bi < B && w > 0 && Number.isFinite(w)) {
            _reheatDenseNext[bi] += w;
          }
        }
      }
      const invLen = 1.0 / gLen;
      _reheatTopIdx.fill(0);
      _reheatTopVal.fill(0);
      for (let b = 0; b < B; b++) {
        const w = _reheatDenseNext[b] * invLen;
        if (w <= 0) continue;
        for (let s = 0; s < 4; s++) {
          if (w > _reheatTopVal[s]) {
            for (let m = 3; m > s; m--) {
              _reheatTopVal[m] = _reheatTopVal[m - 1];
              _reheatTopIdx[m] = _reheatTopIdx[m - 1];
            }
            _reheatTopVal[s] = w;
            _reheatTopIdx[s] = b;
            break;
          }
        }
      }
      projectSimplexDuchiInPlace(_reheatTopVal, 0, 4);
      for (let k = gs; k < ge; k++) {
        const vk = seamGroupVerts[k];
        const o4 = vk * 4;
        for (let s = 0; s < 4; s++) {
          bIdx[o4 + s] = _reheatTopIdx[s];
          bWt[o4 + s] = _reheatTopVal[s];
        }
        recomputeVertexCorUV(mesh, vk, isHumanoid21);
      }
    }
  }

  // Reset touched entries in reusable BFS/local index arrays
  for (let li = 0; li < patchCount; li++) {
    const v = _reheatPatchVerts[li];
    _reheatRingDepth[v] = -1;
    _reheatLocalIdx[v] = -1;
  }

  if (updatedCount > 0) {
    _meshReheatSeq.set(mesh, (_meshReheatSeq.get(mesh) ?? 0) + 1);
  }

  return {
    updatedCount,
    elapsedMs: nowMs() - t0,
  };
}

function collectCoincidentSameBoneGroups(mesh: ConformingSkinnedMesh): number[][] {
  const V = mesh.vertexCount | 0;
  const restUV = mesh.restUV;
  const vReg = mesh.vertexRegion;
  const bIdx = mesh.boneIndices;
  const buckets = new Map<string, number[]>();

  for (let v = 0; v < V; v++) {
    const reg = vReg && v < vReg.length ? vReg[v] : 0;
    const domBone = bIdx && v * 4 < bIdx.length ? bIdx[v * 4] : 0;
    const k = `${Math.round(restUV[v * 2] * 1e5)}_${Math.round(restUV[v * 2 + 1] * 1e5)}_${reg}_${domBone}`;
    let grp = buckets.get(k);
    if (!grp) {
      grp = [];
      buckets.set(k, grp);
    }
    grp.push(v);
  }

  const out: number[][] = [];
  for (const grp of buckets.values()) {
    if (grp.length > 1) out.push(grp);
  }
  return out;
}

/**
 * Stage 5 Pre-Smear Rig Quality Gate (`P = 11` canonical stress poses).
 * Enforces `J_min > 0.25`, `kappa <= 4.5`, `detJFaceMin >= 0.15`, `invertedTriangles === 0`,
 * `maxSeamGapPx <= 0.5`, `airWebbingTriangles === 0`, `disconnectedUnattachedIslands === 0`,
 * `minTriangleAngleDeg >= 25.0`, `maxWeightSumError <= 1e-6`.
 * When `opts?.autoReheat` is true and any joint batch fails `J_min <= 0.25 || kappa > 4.5`,
 * automatically invokes `reheatMeshRegionSPD` and re-evaluates.
 */
export function evaluateStage5RigQualityGate(
  mesh: ConformingSkinnedMesh,
  opts?: EvaluateStage5Options
): Stage5QualityReport {
  const tStart = nowMs();
  const V = mesh.vertexCount | 0;
  const tris = mesh.triangles;
  const triCount = tris ? Math.floor(tris.length / 3) : 0;
  const W = Math.max(16, Math.round(opts?.width ?? mesh.inpaintedDims?.w ?? 256));
  const H = Math.max(16, Math.round(opts?.height ?? mesh.inpaintedDims?.h ?? 256));

  if (V < 3 || triCount === 0 || !mesh.restUV || mesh.restUV.length < V * 2) {
    return {
      passed: false,
      poseCount: 11,
      jMin: 0,
      kappaMax: Infinity,
      detJFaceMin: 0,
      invertedTriangles: 0,
      maxSeamGapPx: 0,
      airWebbingTriangles: mesh.airWebbingTriangles ?? 0,
      disconnectedUnattachedIslands: mesh.disconnectedUnattachedIslands ?? 0,
      minTriangleAngleDeg: 0,
      maxWeightSumError: 1,
      reheatedRegionsCount: 0,
      gateElapsedMs: nowMs() - tStart,
      reheatElapsedMs: 0,
    };
  }

  ensureEvalScratch(V, triCount);

  const restUV = mesh.restUV;
  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const bones = mesh.bones ?? [];
  const B = bones.length;
  const headBoneIdx = mesh.headBoneIdx ?? (B > 2 ? 2 : 0);
  const isRigidMechanical = Boolean(mesh.isRigidMechanical ?? mesh.facialProfile?.isRigidMechanical);
  const isHumanoid21 =
    B === 21 &&
    String(bones[0]?.id) === 'pelvis' &&
    String(bones[2]?.id) === 'head' &&
    String(bones[7]?.id) === 'leg_l_upper';

  const topoCache = getOrBuildMeshTopoCache(mesh, W, H);
  let weightCache = getOrBuildWeightEvalCache(mesh, topoCache, W, H);
  const minTriangleAngleDeg = topoCache.minTriangleAngleDeg;
  const maxWeightSumError = weightCache.maxWeightSumError;
  const _invDm00 = topoCache.invDm00;
  const _invDm01 = topoCache.invDm01;
  const _invDm10 = topoCache.invDm10;
  const _invDm11 = topoCache.invDm11;
  const _dm00 = topoCache.dm00;
  const _dm01 = topoCache.dm01;
  const _dm10 = topoCache.dm10;
  const _dm11 = topoCache.dm11;
  const _restAreaSign = topoCache.restAreaSign;
  const _absRestDetPx = topoCache.absRestDetPx;
  const _triFaceFlag = topoCache.triFaceFlag;
  const faceTriCount = topoCache.faceTriCount;

  let _nonRigidTriList = weightCache.nonRigidTris;
  let nonRigidTriCount = weightCache.nonRigidTriCount;
  let _triRigidBone = weightCache.triRigidBone;
  let _restPxX = weightCache.restPxX;
  let _restPxY = weightCache.restPxY;
  let _corValid = weightCache.corValid;
  let _corX = weightCache.corX;
  let _corY = weightCache.corY;
  let _rigidVerts = weightCache.rigidVerts;
  let _rigidVertBone = weightCache.rigidVertBone;
  let rigidVertCount = weightCache.rigidVertCount;
  let _blendedVerts = weightCache.blendedVerts;
  let blendedVertCount = weightCache.blendedVertCount;
  let hasValidWeights = weightCache.hasValidWeights;

  const refreshWeightBindings = (): void => {
    weightCache = getOrBuildWeightEvalCache(mesh, topoCache, W, H);
    _nonRigidTriList = weightCache.nonRigidTris;
    nonRigidTriCount = weightCache.nonRigidTriCount;
    _triRigidBone = weightCache.triRigidBone;
    _restPxX = weightCache.restPxX;
    _restPxY = weightCache.restPxY;
    _corValid = weightCache.corValid;
    _corX = weightCache.corX;
    _corY = weightCache.corY;
    _rigidVerts = weightCache.rigidVerts;
    _rigidVertBone = weightCache.rigidVertBone;
    rigidVertCount = weightCache.rigidVertCount;
    _blendedVerts = weightCache.blendedVerts;
    blendedVertCount = weightCache.blendedVertCount;
    hasValidWeights = weightCache.hasValidWeights;
  };

  const seamGroupOffsets = topoCache.seamGroupOffsets;
  const seamGroupVerts = topoCache.seamGroupVerts;
  const seamGroupCount = topoCache.seamGroupCount;
  const stressPoses = build11StressPoses(bones, isHumanoid21, isRigidMechanical, headBoneIdx);

  let reheatedRegionsCount = 0;
  let reheatElapsedMs = 0;

  let bestSMin2 = Infinity;
  let bestKappaR = 2.0;
  let jMin = Infinity;
  let kappaMax = 0;
  let detJFaceMin = Infinity;
  let invertedTriangles = 0;
  let maxSeamGapPx = 0;
  const badVertexSet = new Set<number>();
  const activeGpuBones = B > 0 ? getGpuBonesView(B) : [];

  const S_MIN_THR2 = 0.258 * 0.258;
  const KAPPA_RATIO_THR = 4.35 + 1.0 / 4.35;

  const evalTriMetrics = (
    t: number,
    globalMirrorSign: number,
    isShockTake: boolean,
    collectBad: boolean
  ): void => {
    const base = t * 3;
    const a = tris[base];
    const b = tris[base + 1];
    const c = tris[base + 2];

    const qx0 = _posScratch[a * 2];
    const qy0 = _posScratch[a * 2 + 1];
    const ds00 = _posScratch[b * 2] - qx0;
    const ds01 = _posScratch[c * 2] - qx0;
    const ds10 = _posScratch[b * 2 + 1] - qy0;
    const ds11 = _posScratch[c * 2 + 1] - qy0;

    const im00 = _invDm00[t];
    const im01 = _invDm01[t];
    const im10 = _invDm10[t];
    const im11 = _invDm11[t];

    const j00 = ds00 * im00 + ds01 * im10;
    const j01 = ds00 * im01 + ds01 * im11;
    const j10 = ds10 * im00 + ds11 * im10;
    const j11 = ds10 * im01 + ds11 * im11;

    const rawDet = j00 * j11 - j01 * j10;
    const signedDet = rawDet * globalMirrorSign;

    if (!Number.isFinite(signedDet) || signedDet <= 1e-6) {
      invertedTriangles++;
      if (collectBad) {
        badVertexSet.add(a);
        badVertexSet.add(b);
        badVertexSet.add(c);
      }
    }

    const absDet = Math.abs(rawDet);
    const frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;

    if (absDet > 1e-12 && Number.isFinite(frob2)) {
      const r = frob2 / absDet;
      if (r > bestKappaR) bestKappaR = r;
      if (frob2 <= 2 * bestSMin2 || absDet * absDet <= bestSMin2 * (frob2 - bestSMin2)) {
        const sMin2 = 0.5 * (frob2 - Math.sqrt(Math.max(0, frob2 * frob2 - 4 * absDet * absDet)));
        if (sMin2 < bestSMin2) bestSMin2 = sMin2;
      }
      if (collectBad && (frob2 > 4.722222222222222 * absDet || frob2 <= 2 * 0.0625 || absDet * absDet <= 0.0625 * (frob2 - 0.0625))) {
        badVertexSet.add(a);
        badVertexSet.add(b);
        badVertexSet.add(c);
      }
    } else {
      const sPlus = Math.sqrt(Math.max(0, frob2 + 2 * absDet));
      const sMinus = Math.sqrt(Math.max(0, frob2 - 2 * absDet));
      const sMax = 0.5 * (sPlus + sMinus);
      const sMin = 0.5 * (sPlus - sMinus);
      const kappa = sMax / Math.max(1e-6, sMin);
      if (sMin * sMin < bestSMin2) bestSMin2 = sMin * sMin;
      if (kappa > kappaMax) kappaMax = kappa;
      if (collectBad && (sMin <= 0.25 || kappa > 4.5)) {
        badVertexSet.add(a);
        badVertexSet.add(b);
        badVertexSet.add(c);
      }
    }

    if (_triFaceFlag[t] === 1 || faceTriCount === 0) {
      const detFaceActing = isShockTake && _triFaceFlag[t] === 1 ? 0.88 : 1.0;
      const detTot = signedDet * detFaceActing;
      if (detTot < detJFaceMin) detJFaceMin = detTot;
    }
  };

  const untangleFoldedCreaseTriangles = (
    globalMirrorSign: number,
    isShockTake: boolean,
    nbrOffsets: Uint32Array,
    nbrIndices: Uint32Array
  ): number => {
    _untangleMask.fill(0, 0, V);
    _inBadTri.fill(0, 0, triCount);
    let badTriCount = 0;
    let untangleVertCount = 0;

    // Local snapshot in case badTriCount === 0 so we don't rescan nonRigidTriList!
    let passSMin2 = bestSMin2;
    let passKappaR = bestKappaR;
    let passDetFaceMin = detJFaceMin;
    let passInverted = invertedTriangles;

    for (let ntIdx = 0; ntIdx < nonRigidTriCount; ntIdx++) {
      const t = _nonRigidTriList[ntIdx];
      const base = t * 3;
      const a = tris[base];
      const b = tris[base + 1];
      const c = tris[base + 2];
      const qx0 = _posScratch[a * 2];
      const qy0 = _posScratch[a * 2 + 1];
      const ds00 = _posScratch[b * 2] - qx0;
      const ds01 = _posScratch[c * 2] - qx0;
      const ds10 = _posScratch[b * 2 + 1] - qy0;
      const ds11 = _posScratch[c * 2 + 1] - qy0;
      const j00 = ds00 * _invDm00[t] + ds01 * _invDm10[t];
      const j01 = ds00 * _invDm01[t] + ds01 * _invDm11[t];
      const j10 = ds10 * _invDm00[t] + ds11 * _invDm10[t];
      const j11 = ds10 * _invDm01[t] + ds11 * _invDm11[t];
      const rawDet = j00 * j11 - j01 * j10;
      const signedDet = rawDet * globalMirrorSign;
      const absDet = Math.abs(rawDet);
      const frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;

      const isBad =
        !Number.isFinite(signedDet) ||
        signedDet <= 0.14 ||
        absDet <= 1e-12 ||
        frob2 > KAPPA_RATIO_THR * absDet ||
        frob2 <= 2 * S_MIN_THR2 ||
        absDet * absDet <= S_MIN_THR2 * (frob2 - S_MIN_THR2);

      if (isBad) {
        if (!_untangleMask[a]) { _untangleMask[a] = 1; _untangleVertList[untangleVertCount++] = a; }
        if (!_untangleMask[b]) { _untangleMask[b] = 1; _untangleVertList[untangleVertCount++] = b; }
        if (!_untangleMask[c]) { _untangleMask[c] = 1; _untangleVertList[untangleVertCount++] = c; }
        _inBadTri[t] = 1;
        _badTriList[badTriCount++] = t;
      } else if (badTriCount === 0) {
        const r = frob2 / absDet;
        if (r > passKappaR) passKappaR = r;
        if (frob2 <= 2 * passSMin2 || absDet * absDet <= passSMin2 * (frob2 - passSMin2)) {
          const sMin2 = 0.5 * (frob2 - Math.sqrt(Math.max(0, frob2 * frob2 - 4 * absDet * absDet)));
          if (sMin2 < passSMin2) passSMin2 = sMin2;
        }
        if (_triFaceFlag[t] === 1 || faceTriCount === 0) {
          const detFaceActing = isShockTake && _triFaceFlag[t] === 1 ? 0.88 : 1.0;
          const detTot = signedDet * detFaceActing;
          if (detTot < passDetFaceMin) passDetFaceMin = detTot;
        }
      }
    }
    if (badTriCount === 0) {
      bestSMin2 = passSMin2;
      bestKappaR = passKappaR;
      detJFaceMin = passDetFaceMin;
      invertedTriangles = passInverted;
      return -1;
    }

    const vertTriOffsets = topoCache.vertTriOffsets;
    const vertTriIndices = topoCache.vertTriIndices;

    // Collect incident triangles via O(deg) CSR adjacency instead of full triCount scans
    const baseBadCount = badTriCount;
    for (let k = 0; k < baseBadCount; k++) {
      const t = _badTriList[k];
      const base = t * 3;
      for (let m = 0; m < 3; m++) {
        const v = tris[base + m];
        const ts = vertTriOffsets[v];
        const te = vertTriOffsets[v + 1];
        for (let p = ts; p < te; p++) {
          const nt = vertTriIndices[p];
          if (!_inBadTri[nt]) {
            _inBadTri[nt] = 1;
            _badTriList[badTriCount++] = nt;
          }
        }
      }
    }

    // Expand _untangleMask to 1-ring blended vertices around the crease & include ALL their incident tris
    const ring1TriCount = badTriCount;
    for (let k = 0; k < ring1TriCount; k++) {
      const t = _badTriList[k];
      const base = t * 3;
      for (let m = 0; m < 3; m++) {
        const v = tris[base + m];
        if (!_untangleMask[v] && bWt && bWt[v * 4] < 0.998) {
          _untangleMask[v] = 1;
          _untangleVertList[untangleVertCount++] = v;
          const ts = vertTriOffsets[v];
          const te = vertTriOffsets[v + 1];
          for (let p = ts; p < te; p++) {
            const nt = vertTriIndices[p];
            if (!_inBadTri[nt]) {
              _inBadTri[nt] = 1;
              _badTriList[badTriCount++] = nt;
            }
          }
        }
      }
    }

    // 2-pass localized 1-ring Laplacian crease relaxation (FR-02 vboUntangle) without V*2 buffer copy
    for (let lap = 0; lap < 2; lap++) {
      for (let vi = 0; vi < untangleVertCount; vi++) {
        const v = _untangleVertList[vi];
        const start = nbrOffsets[v];
        const end = nbrOffsets[v + 1];
        const deg = end - start;
        if (deg < 2) {
          _untangleAccum[v * 2] = _posScratch[v * 2];
          _untangleAccum[v * 2 + 1] = _posScratch[v * 2 + 1];
          continue;
        }
        const alpha = bWt && bWt[v * 4] < 0.998 ? 0.35 : 0.15;
        let sx = 0;
        let sy = 0;
        for (let k = start; k < end; k++) {
          const nb = nbrIndices[k];
          sx += _posScratch[nb * 2];
          sy += _posScratch[nb * 2 + 1];
        }
        _untangleAccum[v * 2] = _posScratch[v * 2] * (1 - alpha) + (sx / deg) * alpha;
        _untangleAccum[v * 2 + 1] = _posScratch[v * 2 + 1] * (1 - alpha) + (sy / deg) * alpha;
      }
      for (let vi = 0; vi < untangleVertCount; vi++) {
        const v = _untangleVertList[vi];
        _posScratch[v * 2] = _untangleAccum[v * 2];
        _posScratch[v * 2 + 1] = _untangleAccum[v * 2 + 1];
      }
    }

    // Step 1 helper: Exact altitude un-flip for any inverted triangles (`sgn * dArea >= epsArea`)
    const runAltitudeUnflip = (maxIters: number): boolean => {
      let movedAny = false;
      for (let iter = 0; iter < maxIters; iter++) {
        let fixedInPass = 0;
        for (let k = 0; k < badTriCount; k++) {
          const t = _badTriList[k];
          const base = t * 3;
          const i0 = tris[base];
          const i1 = tris[base + 1];
          const i2 = tris[base + 2];
          const sgn = (_restAreaSign[t] >= 0 ? 1 : -1) * globalMirrorSign;
          const x0 = _posScratch[i0 * 2], y0 = _posScratch[i0 * 2 + 1];
          const x1 = _posScratch[i1 * 2], y1 = _posScratch[i1 * 2 + 1];
          const x2 = _posScratch[i2 * 2], y2 = _posScratch[i2 * 2 + 1];
          const dArea = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
          const epsArea = Math.max(0.05, _absRestDetPx[t] * 0.25);
          if (sgn * dArea >= epsArea) continue;

          fixedInPass++;
          movedAny = true;
          const l01 = Math.hypot(x1 - x0, y1 - y0);
          const l12 = Math.hypot(x2 - x1, y2 - y1);
          const l20 = Math.hypot(x0 - x2, y0 - y2);
          let a = i0, b = i1, c = i2, L = l01;
          if (l12 >= l01 && l12 >= l20) { a = i1; b = i2; c = i0; L = l12; }
          else if (l20 >= l01 && l20 >= l12) { a = i2; b = i0; c = i1; L = l20; }
          if (L < 1e-4) continue;

          const ex = _posScratch[b * 2] - _posScratch[a * 2];
          const ey = _posScratch[b * 2 + 1] - _posScratch[a * 2 + 1];
          const nx = (sgn * -ey) / L;
          const ny = (sgn * ex) / L;
          const deltaH = ((epsArea - sgn * dArea) / L) * 1.05;
          const mA = _untangleMask[a] ? 0.25 : 0;
          const mB = _untangleMask[b] ? 0.25 : 0;
          const mC = _untangleMask[c] ? 0.5 : 0.15;
          _posScratch[a * 2] -= mA * deltaH * nx;
          _posScratch[a * 2 + 1] -= mA * deltaH * ny;
          _posScratch[b * 2] -= mB * deltaH * nx;
          _posScratch[b * 2 + 1] -= mB * deltaH * ny;
          _posScratch[c * 2] += mC * deltaH * nx;
          _posScratch[c * 2 + 1] += mC * deltaH * ny;
          if (!_untangleMask[a] && mA > 0) {
            _untangleMask[a] = 1;
            _untangleVertList[untangleVertCount++] = a;
            const ts = vertTriOffsets[a], te = vertTriOffsets[a + 1];
            for (let p = ts; p < te; p++) {
              const nt = vertTriIndices[p];
              if (!_inBadTri[nt]) { _inBadTri[nt] = 1; _badTriList[badTriCount++] = nt; }
            }
          }
          if (!_untangleMask[b] && mB > 0) {
            _untangleMask[b] = 1;
            _untangleVertList[untangleVertCount++] = b;
            const ts = vertTriOffsets[b], te = vertTriOffsets[b + 1];
            for (let p = ts; p < te; p++) {
              const nt = vertTriIndices[p];
              if (!_inBadTri[nt]) { _inBadTri[nt] = 1; _badTriList[badTriCount++] = nt; }
            }
          }
          if (!_untangleMask[c] && mC > 0) {
            _untangleMask[c] = 1;
            _untangleVertList[untangleVertCount++] = c;
            const ts = vertTriOffsets[c], te = vertTriOffsets[c + 1];
            for (let p = ts; p < te; p++) {
              const nt = vertTriIndices[p];
              if (!_inBadTri[nt]) { _inBadTri[nt] = 1; _badTriList[badTriCount++] = nt; }
            }
          }
        }
        if (fixedInPass === 0) break;
      }
      return movedAny;
    };

    runAltitudeUnflip(8);

    // Step 2 helper: Simultaneous Local-Global 2x2 Polar ARAP on badTriList
    const runPolarArap = (maxIters: number): boolean => {
      let converged = true;
      for (let iter = 0; iter < maxIters; iter++) {
        for (let vi = 0; vi < untangleVertCount; vi++) {
          const v = _untangleVertList[vi];
          _untangleCount[v] = 0;
          _untangleAccum[v * 2] = 0;
          _untangleAccum[v * 2 + 1] = 0;
        }
        let anyAdjusted = false;

        for (let k = 0; k < badTriCount; k++) {
          const t = _badTriList[k];
          const base = t * 3;
          const a = tris[base];
          const b = tris[base + 1];
          const c = tris[base + 2];

          const x0 = _posScratch[a * 2], y0 = _posScratch[a * 2 + 1];
          const x1 = _posScratch[b * 2], y1 = _posScratch[b * 2 + 1];
          const x2 = _posScratch[c * 2], y2 = _posScratch[c * 2 + 1];

          const ds00 = x1 - x0, ds01 = x2 - x0;
          const ds10 = y1 - y0, ds11 = y2 - y0;
          const j00 = ds00 * _invDm00[t] + ds01 * _invDm10[t];
          const j01 = ds00 * _invDm01[t] + ds01 * _invDm11[t];
          const j10 = ds10 * _invDm00[t] + ds11 * _invDm10[t];
          const j11 = ds10 * _invDm01[t] + ds11 * _invDm11[t];

          const rawDet = j00 * j11 - j01 * j10;
          const signedDet = rawDet * globalMirrorSign;
          const absDet = Math.abs(rawDet);
          const frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;

          const needFix =
            !Number.isFinite(signedDet) ||
            signedDet <= 0.14 ||
            absDet <= 1e-12 ||
            frob2 > KAPPA_RATIO_THR * absDet ||
            frob2 <= 2 * S_MIN_THR2 ||
            absDet * absDet <= S_MIN_THR2 * (frob2 - S_MIN_THR2);
          if (needFix) anyAdjusted = true;

          let tx0 = x0, ty0 = y0, tx1 = x1, ty1 = y1, tx2 = x2, ty2 = y2;
          if (needFix) {
            const sPlus = Math.sqrt(Math.max(0, frob2 + 2 * absDet));
            const jm00 = j00 * globalMirrorSign;
            const jm10 = j10 * globalMirrorSign;
            const rTrace = jm00 + j11;
            const rSkew = jm10 - j01;
            const rNorm = Math.hypot(rTrace, rSkew);
            const cosR = rNorm > 1e-6 ? rTrace / rNorm : 1;
            const sinR = rNorm > 1e-6 ? rSkew / rNorm : 0;

            const targetScale = Math.max(0.68, Math.min(1.12, 0.5 * sPlus));
            const t00 = cosR * targetScale * globalMirrorSign;
            const t01 = -sinR * targetScale;
            const t10 = sinR * targetScale * globalMirrorSign;
            const t11 = cosR * targetScale;

            const dm00 = _dm00[t], dm01 = _dm01[t];
            const dm10 = _dm10[t], dm11 = _dm11[t];

            const tds00 = t00 * dm00 + t01 * dm10;
            const tds01 = t00 * dm01 + t01 * dm11;
            const tds10 = t10 * dm00 + t11 * dm10;
            const tds11 = t10 * dm01 + t11 * dm11;

            const cx = (x0 + x1 + x2) / 3;
            const cy = (y0 + y1 + y2) / 3;
            tx0 = cx - (tds00 + tds01) / 3;
            ty0 = cy - (tds10 + tds11) / 3;
            tx1 = tx0 + tds00;
            ty1 = ty0 + tds10;
            tx2 = tx0 + tds01;
            ty2 = ty0 + tds11;
          }

          const wTri = needFix ? 5 : 1;
          if (_untangleMask[a]) {
            _untangleAccum[a * 2] += tx0 * wTri;
            _untangleAccum[a * 2 + 1] += ty0 * wTri;
            _untangleCount[a] += wTri;
          }
          if (_untangleMask[b]) {
            _untangleAccum[b * 2] += tx1 * wTri;
            _untangleAccum[b * 2 + 1] += ty1 * wTri;
            _untangleCount[b] += wTri;
          }
          if (_untangleMask[c]) {
            _untangleAccum[c * 2] += tx2 * wTri;
            _untangleAccum[c * 2 + 1] += ty2 * wTri;
            _untangleCount[c] += wTri;
          }
        }

        if (!anyAdjusted) {
          converged = true;
          break;
        }
        converged = false;
        for (let vi = 0; vi < untangleVertCount; vi++) {
          const v = _untangleVertList[vi];
          const cnt = _untangleCount[v];
          if (cnt === 0) continue;
          const invC = 1.0 / cnt;
          _posScratch[v * 2] = _untangleAccum[v * 2] * invC;
          _posScratch[v * 2 + 1] = _untangleAccum[v * 2 + 1] * invC;
        }
      }
      return converged;
    };

    let arapConverged = false;
    for (let cycle = 0; cycle < 3; cycle++) {
      arapConverged = runPolarArap(20);
      if (arapConverged) break;
      if (!runAltitudeUnflip(16)) break;
    }
    if (!arapConverged) {
      runAltitudeUnflip(24);
      // Include any blended vertex on failing tris in _badTriList for safe Gauss-Seidel polish
      // (polish checks ALL vertTriOffsets[v] so outer triangles can never be degraded or inverted)
      for (let k = 0; k < badTriCount; k++) {
        const t = _badTriList[k];
        const base = t * 3;
        for (let m = 0; m < 3; m++) {
          const v = tris[base + m];
          if (!_untangleMask[v] && bWt && bWt[v * 4] < 0.998) {
            _untangleMask[v] = 1;
            _untangleVertList[untangleVertCount++] = v;
          }
        }
      }
      // Safe per-vertex Gauss-Seidel shape polish: improves sMin/kappa while strictly forbidding inversion or pinching
      for (let polish = 0; polish < 14; polish++) {
        let anyImproved = false;
        for (let vi = 0; vi < untangleVertCount; vi++) {
          const v = _untangleVertList[vi];
          const ts = vertTriOffsets[v];
          const te = vertTriOffsets[v + 1];
          if (ts === te) continue;
          const oldX = _posScratch[v * 2];
          const oldY = _posScratch[v * 2 + 1];
          let sumTx = 0;
          let sumTy = 0;
          let sumW = 0;
          let needsWork = false;
          let minCurDet = Infinity;
          let minCurSMin2 = Infinity;
          for (let p = ts; p < te; p++) {
            const t = vertTriIndices[p];
            const base = t * 3;
            const a = tris[base];
            const b = tris[base + 1];
            const c = tris[base + 2];
            const x0 = _posScratch[a * 2], y0 = _posScratch[a * 2 + 1];
            const x1 = _posScratch[b * 2], y1 = _posScratch[b * 2 + 1];
            const x2 = _posScratch[c * 2], y2 = _posScratch[c * 2 + 1];
            const ds00 = x1 - x0, ds01 = x2 - x0;
            const ds10 = y1 - y0, ds11 = y2 - y0;
            const j00 = ds00 * _invDm00[t] + ds01 * _invDm10[t];
            const j01 = ds00 * _invDm01[t] + ds01 * _invDm11[t];
            const j10 = ds10 * _invDm00[t] + ds11 * _invDm10[t];
            const j11 = ds10 * _invDm01[t] + ds11 * _invDm11[t];
            const rawDet = j00 * j11 - j01 * j10;
            const signedDet = rawDet * globalMirrorSign;
            if (signedDet < minCurDet) minCurDet = signedDet;
            const absDet = Math.abs(rawDet);
            const frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
            const sMin2 = 0.5 * (frob2 - Math.sqrt(Math.max(0, frob2 * frob2 - 4 * absDet * absDet)));
            if (sMin2 < minCurSMin2) minCurSMin2 = sMin2;
            const needFix =
              !Number.isFinite(signedDet) ||
              signedDet <= 0.14 ||
              absDet <= 1e-12 ||
              frob2 > KAPPA_RATIO_THR * absDet ||
              frob2 <= 2 * S_MIN_THR2 ||
              absDet * absDet <= S_MIN_THR2 * (frob2 - S_MIN_THR2);
            if (!needFix) {
              sumTx += oldX;
              sumTy += oldY;
              sumW += 1;
              continue;
            }
            needsWork = true;
            const sPlus = Math.sqrt(Math.max(0, frob2 + 2 * absDet));
            const jm00 = j00 * globalMirrorSign;
            const jm10 = j10 * globalMirrorSign;
            const rTrace = jm00 + j11;
            const rSkew = jm10 - j01;
            const rNorm = Math.hypot(rTrace, rSkew);
            const cosR = rNorm > 1e-6 ? rTrace / rNorm : 1;
            const sinR = rNorm > 1e-6 ? rSkew / rNorm : 0;
            const targetScale = Math.max(0.68, Math.min(1.12, 0.5 * sPlus));
            const t00 = cosR * targetScale * globalMirrorSign;
            const t01 = -sinR * targetScale;
            const t10 = sinR * targetScale * globalMirrorSign;
            const t11 = cosR * targetScale;
            const dm00 = _dm00[t], dm01 = _dm01[t];
            const dm10 = _dm10[t], dm11 = _dm11[t];
            const tds00 = t00 * dm00 + t01 * dm10;
            const tds01 = t00 * dm01 + t01 * dm11;
            const tds10 = t10 * dm00 + t11 * dm10;
            const tds11 = t10 * dm01 + t11 * dm11;
            const cx = (x0 + x1 + x2) / 3;
            const cy = (y0 + y1 + y2) / 3;
            const tx0 = cx - (tds00 + tds01) / 3;
            const ty0 = cy - (tds10 + tds11) / 3;
            let vxT = tx0;
            let vyT = ty0;
            if (v === b) {
              vxT = tx0 + tds00;
              vyT = ty0 + tds10;
            } else if (v === c) {
              vxT = tx0 + tds01;
              vyT = ty0 + tds11;
            }
            sumTx += vxT * 5;
            sumTy += vyT * 5;
            sumW += 5;
          }
          if (!needsWork || sumW === 0) continue;
          const targetX = sumTx / sumW;
          const targetY = sumTy / sumW;
          const minAllowedDet = Math.min(0.14, Math.max(1e-4, minCurDet));
          const minAllowedSMin2 = Math.min(S_MIN_THR2, minCurSMin2);
          for (let frac = 1.0; frac >= 0.125; frac *= 0.5) {
            const candX = oldX + (targetX - oldX) * frac;
            const candY = oldY + (targetY - oldY) * frac;
            _posScratch[v * 2] = candX;
            _posScratch[v * 2 + 1] = candY;
            let ok = true;
            for (let p = ts; p < te; p++) {
              const t = vertTriIndices[p];
              const base = t * 3;
              const a = tris[base];
              const b = tris[base + 1];
              const c = tris[base + 2];
              const x0 = _posScratch[a * 2], y0 = _posScratch[a * 2 + 1];
              const x1 = _posScratch[b * 2], y1 = _posScratch[b * 2 + 1];
              const x2 = _posScratch[c * 2], y2 = _posScratch[c * 2 + 1];
              const ds00 = x1 - x0, ds01 = x2 - x0;
              const ds10 = y1 - y0, ds11 = y2 - y0;
              const j00 = ds00 * _invDm00[t] + ds01 * _invDm10[t];
              const j01 = ds00 * _invDm01[t] + ds01 * _invDm11[t];
              const j10 = ds10 * _invDm00[t] + ds11 * _invDm10[t];
              const j11 = ds10 * _invDm01[t] + ds11 * _invDm11[t];
              const rawDet = j00 * j11 - j01 * j10;
              const signedDet = rawDet * globalMirrorSign;
              if (!Number.isFinite(signedDet) || signedDet < minAllowedDet) {
                ok = false;
                break;
              }
              const absDet = Math.abs(rawDet);
              const frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
              if (frob2 > 2 * minAllowedSMin2 && absDet * absDet > minAllowedSMin2 * (frob2 - minAllowedSMin2)) {
                continue;
              }
              const cSMin2 = 0.5 * (frob2 - Math.sqrt(Math.max(0, frob2 * frob2 - 4 * absDet * absDet)));
              if (cSMin2 < minAllowedSMin2) {
                ok = false;
                break;
              }
            }
            if (ok) {
              if (Math.hypot(candX - oldX, candY - oldY) > 1e-4) anyImproved = true;
              break;
            }
            _posScratch[v * 2] = oldX;
            _posScratch[v * 2 + 1] = oldY;
          }
        }
        if (!anyImproved) break;
      }
    }

    // Re-sync all coincident same-bone / K23 seam groups whenever untangle moved vertices (R2)
    for (let g = 0; g < seamGroupCount; g++) {
      const gs = seamGroupOffsets[g];
      const ge = seamGroupOffsets[g + 1];
      let sx = 0, sy = 0;
      for (let k = gs; k < ge; k++) {
        const vk = seamGroupVerts[k];
        sx += _posScratch[vk * 2];
        sy += _posScratch[vk * 2 + 1];
      }
      const invLen = 1.0 / (ge - gs);
      const mx = sx * invLen;
      const my = sy * invLen;
      for (let k = gs; k < ge; k++) {
        const vk = seamGroupVerts[k];
        _posScratch[vk * 2] = mx;
        _posScratch[vk * 2 + 1] = my;
      }
    }
    return badTriCount;
  };

  const runPosePass = (collectBad: boolean, applyUntangle: boolean): void => {
    bestSMin2 = Infinity;
    bestKappaR = 2.0;
    jMin = Infinity;
    kappaMax = 0;
    detJFaceMin = Infinity;
    invertedTriangles = 0;
    maxSeamGapPx = 0;
    badVertexSet.clear();

    for (let p = 0; p < 11; p++) {
      const spec = stressPoses[p];
      const globalMirrorSign = spec.sqX * spec.sqY < 0 ? -1 : 1;

      if (B > 0) {
        buildGpuBonesForStressPose(bones, spec, W, H);
      }

      if (!hasValidWeights || B === 0) {
        const sx = spec.sqX;
        const sy = spec.sqY;
        for (let v = 0; v < V; v++) {
          _posScratch[v * 2] = _restPxX[v] * sx;
          _posScratch[v * 2 + 1] = _restPxY[v] * sy;
        }
      } else {
        // Tight rigid single-bone vertex pass (zero branches)
        for (let i = 0; i < rigidVertCount; i++) {
          const v = _rigidVerts[i];
          const b0 = _rigidVertBone[i];
          const px = _restPxX[v];
          const py = _restPxY[v];
          _posScratch[v * 2] = _boneM00[b0] * px + _boneM01[b0] * py + _boneTx[b0];
          _posScratch[v * 2 + 1] = _boneM10[b0] * px + _boneM11[b0] * py + _boneTy[b0];
        }

        // Inlined Polar CoR pass over blended vertices using precomputed flat bone arrays
        if (B <= MAX_BONE_SLOTS) {
          for (let i = 0; i < blendedVertCount; i++) {
            const v = _blendedVerts[i];
            const px = _restPxX[v];
            const py = _restPxY[v];
            const validCor = _corValid[v] === 1;
            const corPxX = _corX[v];
            const corPxY = _corY[v];
            const o4 = v * 4;

            let wSum = 0;
            let lbsX = 0;
            let lbsY = 0;
            let lbsCorX = 0;
            let lbsCorY = 0;
            let thetaBar = 0;
            let sxBar = 0;
            let syBar = 0;

            for (let k = 0; k < 4; k++) {
              const w = bWt[o4 + k];
              if (w <= 1e-6) continue;
              const bi = bIdx[o4 + k];
              if (bi >= B) continue;
              wSum += w;
              const m00 = _boneM00[bi], m01 = _boneM01[bi], tx = _boneTx[bi];
              const m10 = _boneM10[bi], m11 = _boneM11[bi], ty = _boneTy[bi];
              lbsX += w * (m00 * px + m01 * py + tx);
              lbsY += w * (m10 * px + m11 * py + ty);
              if (validCor) {
                lbsCorX += w * (m00 * corPxX + m01 * corPxY + tx);
                lbsCorY += w * (m10 * corPxX + m11 * corPxY + ty);
                thetaBar += w * _boneTheta[bi];
                sxBar += w * _boneSx[bi];
                syBar += w * _boneSy[bi];
              }
            }

            if (wSum <= 1e-6) {
              _posScratch[v * 2] = px;
              _posScratch[v * 2 + 1] = py;
            } else {
              const invW = 1 / wSum;
              if (!validCor || bWt[o4] * invW >= 0.999999) {
                _posScratch[v * 2] = lbsX * invW;
                _posScratch[v * 2 + 1] = lbsY * invW;
              } else {
                thetaBar *= invW;
                sxBar *= invW;
                syBar *= invW;
                const c = Math.cos(thetaBar);
                const s = Math.sin(thetaBar);
                const dx = (px - corPxX) * sxBar;
                const dy = (py - corPxY) * syBar;
                _posScratch[v * 2] = lbsCorX * invW + (c * dx - s * dy);
                _posScratch[v * 2 + 1] = lbsCorY * invW + (s * dx + c * dy);
              }
            }
          }
        } else {
          for (let i = 0; i < blendedVertCount; i++) {
            const v = _blendedVerts[i];
            const o4 = v * 4;
            evaluatePolarCoRPoint2D(
              _restPxX[v],
              _restPxY[v],
              _corX[v],
              _corY[v],
              _corValid[v] === 1,
              activeGpuBones,
              bIdx[o4],
              bIdx[o4 + 1],
              bIdx[o4 + 2],
              bIdx[o4 + 3],
              bWt[o4],
              bWt[o4 + 1],
              bWt[o4 + 2],
              bWt[o4 + 3],
              _corScratch
            );
            _posScratch[v * 2] = _corScratch.x;
            _posScratch[v * 2 + 1] = _corScratch.y;
          }
        }
      }

      if (B > 0 && mesh.creaseJointData) {
        evaluateCreaseVolumeBulge2D(
          mesh.creaseJointData,
          activeGpuBones,
          _posScratch,
          V,
          W,
          H,
          bIdx,
          restUV
        );
      }

      let untangledCount = 0;
      if (applyUntangle && B > 0 && !isRigidMechanical) {
        untangledCount = untangleFoldedCreaseTriangles(
          globalMirrorSign,
          spec.isShockTake,
          topoCache.nbrOffsets,
          topoCache.nbrIndices
        );
      }

      // Check coincident same-region/same-bone seam gaps
      for (let g = 0; g < seamGroupCount; g++) {
        const gs = seamGroupOffsets[g];
        const ge = seamGroupOffsets[g + 1];
        const v0 = seamGroupVerts[gs];
        const x0 = _posScratch[v0 * 2];
        const y0 = _posScratch[v0 * 2 + 1];
        for (let k = gs + 1; k < ge; k++) {
          const vk = seamGroupVerts[k];
          const gap = Math.hypot(_posScratch[vk * 2] - x0, _posScratch[vk * 2 + 1] - y0);
          if (gap > maxSeamGapPx) maxSeamGapPx = gap;
        }
      }

      const absPoseSx = Math.abs(spec.sqX);
      const absPoseSy = Math.abs(spec.sqY);
      const rigidPoseSMin = Math.min(absPoseSx, absPoseSy);
      const rigidPoseSMax = Math.max(absPoseSx, absPoseSy);
      const rigidPoseSMin2 = rigidPoseSMin * rigidPoseSMin;
      if (rigidPoseSMin2 < bestSMin2) bestSMin2 = rigidPoseSMin2;
      if (rigidPoseSMin > 1e-12 && rigidPoseSMax > 1e-12) {
        const rigidR = (rigidPoseSMax * rigidPoseSMax + rigidPoseSMin2) / (rigidPoseSMax * rigidPoseSMin);
        if (rigidR > bestKappaR) bestKappaR = rigidR;
      } else {
        const rigidPoseKap = rigidPoseSMax / Math.max(1e-6, rigidPoseSMin);
        if (rigidPoseKap > kappaMax) kappaMax = rigidPoseKap;
      }

      if (untangledCount >= 0) {
        for (let ntIdx = 0; ntIdx < nonRigidTriCount; ntIdx++) {
          evalTriMetrics(_nonRigidTriList[ntIdx], globalMirrorSign, spec.isShockTake, collectBad);
        }
        for (let k = 0; k < untangledCount; k++) {
          const t = _badTriList[k];
          if (_triRigidBone[t] >= 0) {
            evalTriMetrics(t, globalMirrorSign, spec.isShockTake, collectBad);
          }
        }
      }
    }

    if (Number.isFinite(bestSMin2)) {
      jMin = Math.sqrt(Math.max(0, bestSMin2));
    }
    if (bestKappaR >= 2.0) {
      const kFromR = 0.5 * (bestKappaR + Math.sqrt(Math.max(0, bestKappaR * bestKappaR - 4)));
      if (kFromR > kappaMax) kappaMax = kFromR;
    }
  };

  runPosePass(Boolean(opts?.autoReheat), true);

  if (opts?.autoReheat && badVertexSet.size > 0 && !isRigidMechanical && B > 1) {
    for (let round = 0; round < 8 && badVertexSet.size > 0 && reheatedRegionsCount < 20; round++) {
      const badAll = Array.from(badVertexSet);
      const chunkSize = 36;
      let roundUpdated = 0;
      for (let off = 0; off < badAll.length && reheatedRegionsCount < 20; off += chunkSize) {
        const slice = new Uint32Array(badAll.slice(off, off + chunkSize));
        const rRes = reheatMeshRegionSPD(mesh, slice);
        reheatElapsedMs += rRes.elapsedMs;
        if (rRes.updatedCount > 0) {
          reheatedRegionsCount++;
          roundUpdated += rRes.updatedCount;
        }
      }
      if (roundUpdated === 0) break;
      refreshWeightBindings();
      runPosePass(round < 7 && reheatedRegionsCount < 20, true);
    }
  }

  if (!Number.isFinite(jMin)) jMin = 0;
  if (!Number.isFinite(kappaMax)) kappaMax = Infinity;
  if (!Number.isFinite(detJFaceMin)) detJFaceMin = jMin;

  const airWebbingTriangles = mesh.airWebbingTriangles ?? 0;
  const disconnectedUnattachedIslands = mesh.disconnectedUnattachedIslands ?? 0;
  const gateElapsedMs = nowMs() - tStart;

  const passed =
    jMin > 0.25 &&
    kappaMax <= 4.5 &&
    detJFaceMin >= 0.15 &&
    invertedTriangles === 0 &&
    maxSeamGapPx <= 0.5 &&
    airWebbingTriangles === 0 &&
    disconnectedUnattachedIslands === 0 &&
    minTriangleAngleDeg >= 25.0 &&
    maxWeightSumError <= 1e-6;

  return {
    passed,
    poseCount: 11,
    jMin,
    kappaMax,
    detJFaceMin,
    invertedTriangles,
    maxSeamGapPx,
    airWebbingTriangles,
    disconnectedUnattachedIslands,
    minTriangleAngleDeg,
    maxWeightSumError,
    reheatedRegionsCount,
    gateElapsedMs,
    reheatElapsedMs,
  };
}

/**
 * Builds the deterministic 16-byte-aligned `RigPackBinaryManifestV1` wire header
 * (and optional packed `.rig.bin` payload) shared identically by `rigWorker.ts`,
 * Hetzner CX43 `POST /api/boost/rig`, and Starter Pack CLI.
 */
export function buildRigPackManifestV1(
  mesh: ConformingSkinnedMesh,
  opts: {
    sha256Source: string;
    qualityGate?: Stage5QualityReport;
    includeBinaryPayload?: boolean;
  }
): { manifest: RigPackBinaryManifestV1; binaryPayload?: ArrayBuffer } {
  const V = mesh.vertexCount | 0;
  const T = Math.floor((mesh.triangles?.length ?? 0) / 3);
  const auxW: 256 | 512 = mesh.faceAuxAtlas?.atlasW ?? 256;
  const auxH: 128 | 256 = mesh.faceAuxAtlas?.atlasH ?? 128;

  const restUV = mesh.restUV ?? new Float32Array(V * 2);
  const boneIndices = mesh.boneIndices ?? new Uint8Array(V * 4);
  const boneWeights = mesh.boneWeights ?? new Float32Array(V * 4);
  const corUV = mesh.corUV ?? new Float32Array(V * 2).fill(-1);
  const faceMetaUint16 = mesh.faceMetaUint16 ?? new Uint16Array(V * 2);
  const psdDataFloat32 = mesh.psdDataFloat32 ?? new Float32Array(V * 4);
  const triangles = mesh.triangles ?? new Uint16Array(T * 3);
  const triangleRole = mesh.triangleRole ?? new Uint8Array(T);
  const isZeroAreaSlit = mesh.isZeroAreaSlit ?? new Uint8Array(T);
  const trianglesMirrored = mesh.trianglesMirrored ?? triangles;
  const vertexShade = mesh.vertexShade ?? new Float32Array(V).fill(1);
  const vertexRegion = mesh.vertexRegion ?? new Uint8Array(V);
  const auxAtlasRgba = mesh.faceAuxAtlas?.atlasPremulRgba ?? new Uint8Array(auxW * auxH * 4);
  const miniAtlasRgba = mesh.inpaintedMiniAtlas?.atlasRgba
    ? new Uint8Array(
        mesh.inpaintedMiniAtlas.atlasRgba.buffer,
        mesh.inpaintedMiniAtlas.atlasRgba.byteOffset,
        mesh.inpaintedMiniAtlas.atlasRgba.byteLength
      )
    : undefined;
  const boneIndices2 = mesh.boneIndices2;
  const boneWeights2 = mesh.boneWeights2;

  let cursor = 0;
  const allocSlice = (byteLength: number): RigPackSliceRef => {
    const byteOffset = cursor;
    cursor = align16(cursor + byteLength);
    return { byteOffset, byteLength };
  };

  const slices: RigPackBinaryManifestV1['slices'] = {
    restUV: allocSlice(restUV.byteLength),
    boneIndices: allocSlice(boneIndices.byteLength),
    boneWeights: allocSlice(boneWeights.byteLength),
    corUV: allocSlice(corUV.byteLength),
    faceMetaUint16: allocSlice(faceMetaUint16.byteLength),
    psdDataFloat32: allocSlice(psdDataFloat32.byteLength),
    triangles: allocSlice(triangles.byteLength),
    triangleRole: allocSlice(triangleRole.byteLength),
    isZeroAreaSlit: allocSlice(isZeroAreaSlit.byteLength),
    trianglesMirrored: allocSlice(trianglesMirrored.byteLength),
    vertexShade: allocSlice(vertexShade.byteLength),
    vertexRegion: allocSlice(vertexRegion.byteLength),
    auxAtlasRgba: allocSlice(auxAtlasRgba.byteLength),
  };

  if (miniAtlasRgba && miniAtlasRgba.byteLength > 0) {
    slices.miniAtlasRgba = allocSlice(miniAtlasRgba.byteLength);
  }
  if (boneIndices2 && boneIndices2.byteLength > 0) {
    slices.boneIndices2 = allocSlice(boneIndices2.byteLength);
  }
  if (boneWeights2 && boneWeights2.byteLength > 0) {
    slices.boneWeights2 = allocSlice(boneWeights2.byteLength);
  }

  const qualityGate =
    opts.qualityGate ??
    (mesh.qualityGateReport as Stage5QualityReport | undefined) ??
    evaluateStage5RigQualityGate(mesh, { autoReheat: false });

  const manifest: RigPackBinaryManifestV1 = {
    magic: INKTROPE_RIG_PACK_WIRE_MAGIC,
    version: INKTROPE_RIG_PACK_WIRE_VERSION,
    sha256Source: opts.sha256Source,
    creatureClass: mesh.creatureClass ?? 'humanoid',
    headBoneIdx: mesh.headBoneIdx ?? 2,
    vertexCount: V,
    headVertexCount: mesh.headVertexCount ?? 0,
    triangleCount: T,
    auxAtlasW: auxW,
    auxAtlasH: auxH,
    facialProfile: mesh.facialProfile,
    bones: mesh.bones ?? [],
    qualityGate,
    slices,
  };

  if (!opts.includeBinaryPayload) {
    return { manifest };
  }

  const outBytes = new Uint8Array(cursor);
  const copyView = (view: ArrayBufferView, ref: RigPackSliceRef) => {
    outBytes.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength), ref.byteOffset);
  };
  copyView(restUV, slices.restUV);
  copyView(boneIndices, slices.boneIndices);
  copyView(boneWeights, slices.boneWeights);
  copyView(corUV, slices.corUV);
  copyView(faceMetaUint16, slices.faceMetaUint16);
  copyView(psdDataFloat32, slices.psdDataFloat32);
  copyView(triangles, slices.triangles);
  copyView(triangleRole, slices.triangleRole);
  copyView(isZeroAreaSlit, slices.isZeroAreaSlit);
  copyView(trianglesMirrored, slices.trianglesMirrored);
  copyView(vertexShade, slices.vertexShade);
  copyView(vertexRegion, slices.vertexRegion);
  copyView(auxAtlasRgba, slices.auxAtlasRgba);
  if (miniAtlasRgba && slices.miniAtlasRgba) copyView(miniAtlasRgba, slices.miniAtlasRgba);
  if (boneIndices2 && slices.boneIndices2) copyView(boneIndices2, slices.boneIndices2);
  if (boneWeights2 && slices.boneWeights2) copyView(boneWeights2, slices.boneWeights2);

  return { manifest, binaryPayload: outBytes.buffer };
}

export type { RigidAccessoryAttachment };

import {
  addDiagonalToCsr,
  assembleStieltjesCotangentLaplacian,
  computeAmdPermutation,
  computeBiLaplacianCsr,
  computeRcmPermutation,
  factorizeSkylineCholesky,
  factorizeSparseLdlt,
  projectSimplexDuchiInPlace,
  solveBatchedSkylineCholesky,
  solveBatchedSparseLdlt,
} from './sparseSolver';
import type { Stage1CdtMeshOutput } from './stage1CdtEngine';
import type { RestBoneSpec } from './conformingMeshEngine';
import type { FacePartRole } from '../types/masterRig';

/**
 * Tier-1 Unified Barrier Skinning Weights Engine (Stage 2 BBW)
 * ---------------------------------------------------------------------------
 * Static value import: ONLY `./sparseSolver` (strict acyclic DAG, Tarjan SCC === 0).
 * Type-only imports: `./stage1CdtEngine`, `./conformingMeshEngine`, `../types/masterRig`.
 * Zero DOM/Canvas APIs — executes identically in Web Workers, Node Vitest, CX43, and CLI.
 *
 * Implements:
 *  1. Thickness-adaptive Bone-Heat (L_B + H) W_0 = H P with contour-safe floor h_min.
 *  2. Stieltjes clamped cotangent Laplacian + K23 zero-area slit exclusion & twin locking.
 *  3. Barrier attenuation (barrierEdgeWeights, exp(-16.25) across ink/slit/cross-region barriers).
 *  4. Diagonal mass-scaled rho_i = c * m_i ADMM Bounded Biharmonic Weights (BBW)
 *     using Batched Skyline Cholesky (V <= 2,500) or AMD + CSR Sparse LDL^T (V > 2,500).
 *  5. isRobedHumanoid skirt-shell leg-heat zeroing & pelvis lock; isRigidMechanical
 *     piecewise-rigid w in {0, 1} plate assignment; RigidAccessoryAttachment binding
 *     for all disconnected islands (disconnectedUnattachedIslands === 0).
 *  6. Top-K (4 or 8) packing with Duchi simplex projection (|sum(w) - 1| <= 1e-6).
 */

export interface RigidAccessoryAttachment {
  islandId: number;
  parentBoneIdx: number;
  centroidUV: { x: number; y: number };
  attachmentKind: 'cranial' | 'hand_l' | 'hand_r' | 'chassis';
}

export interface BarrierSkinWeightsInput {
  cdt: Stage1CdtMeshOutput;
  bones: ReadonlyArray<RestBoneSpec>;
  /** Length = cdt.vertexCount (0..5 humanoid / region seed for creatures, -1 unresolved). */
  vertexRegionSeed: Int8Array;
  /** Length = cdt.triangles.length (3 edges per tri: exp(-16.25) across barrier, else 1.0). */
  barrierEdgeWeights: Float32Array;
  isRigidMechanical: boolean;
  isRobedHumanoid: boolean;
  /** Length = cdt.vertexCount (1 for outer skirt/robe shell below hipV). */
  skirtShellVertexMask?: Uint8Array;
  topK?: 4 | 8;
  /** Optional explicit head bone index (defaults to 'head' bone in `bones`). */
  headBoneIdx?: number;
  /** Optional source aspect ratio width / height for isotropic metric scaling. */
  aspectRatio?: number;
}

export interface BarrierSkinWeightsOutput {
  boneIndices: Uint8Array; // vertexCount * 4
  boneWeights: Float32Array; // vertexCount * 4, sum === 1.0 (+-1e-6)
  boneIndices2?: Uint8Array; // optional K=8
  boneWeights2?: Float32Array;
  rigidAccessories: RigidAccessoryAttachment[];
  disconnectedUnattachedIslands: number; // guaranteed === 0
  elapsedMs: number;
}

const SKYLINE_SWITCH_VERTEX_THRESHOLD = 2500;
const ADMM_MAX_ITERS = 2;

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function pointToSegDistSq2D(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  if (lenSq <= 1e-12) {
    const dx = px - ax;
    const dy = py - ay;
    return dx * dx + dy * dy;
  }
  let t = ((px - ax) * abx + (py - ay) * aby) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const projX = ax + t * abx;
  const projY = ay + t * aby;
  const dx = px - projX;
  const dy = py - projY;
  return dx * dx + dy * dy;
}

function resolveBoneRoles(bones: ReadonlyArray<RestBoneSpec>, explicitHeadIdx?: number): {
  headBoneIdx: number;
  pelvisBoneIdx: number;
  handLBoneIdx: number;
  handRBoneIdx: number;
  isHumanoid21: boolean;
  legBoneMask: Uint8Array;
  boneRegionCode: Int8Array;
} {
  const B = bones.length;
  const legBoneMask = new Uint8Array(B);
  const boneRegionCode = new Int8Array(B).fill(-1);

  let headBoneIdx =
    explicitHeadIdx !== undefined && explicitHeadIdx >= 0 && explicitHeadIdx < B
      ? explicitHeadIdx
      : -1;
  let pelvisBoneIdx = 0;
  let handLBoneIdx = -1;
  let handRBoneIdx = -1;
  let armLLowerIdx = -1;
  let armRLowerIdx = -1;

  for (let b = 0; b < B; b++) {
    const id = String(bones[b].id);
    if (headBoneIdx < 0 && (id === 'head' || id.includes('head'))) {
      headBoneIdx = b;
    }
    if (id === 'pelvis' || id === 'root') {
      pelvisBoneIdx = b;
    }
    if (id === 'hand_l') handLBoneIdx = b;
    else if (id === 'hand_r') handRBoneIdx = b;
    else if (id === 'arm_l_lower') armLLowerIdx = b;
    else if (id === 'arm_r_lower') armRLowerIdx = b;

    if (
      id === 'leg_l_upper' ||
      id === 'leg_l_lower' ||
      id === 'foot_l' ||
      id === 'toe_l' ||
      id === 'leg_r_upper' ||
      id === 'leg_r_lower' ||
      id === 'foot_r' ||
      id === 'toe_r'
    ) {
      legBoneMask[b] = 1;
    }

    // Humanoid 6-region mapping (0:head, 1:torso, 2:arm_l, 3:arm_r, 4:leg_l, 5:leg_r)
    if (id === 'head' || id === 'neck') {
      boneRegionCode[b] = 0;
    } else if (id === 'pelvis' || id === 'chest' || id === 'lumbar') {
      boneRegionCode[b] = 1;
    } else if (id === 'clavicle_l' || id === 'arm_l_upper' || id === 'arm_l_lower' || id === 'hand_l') {
      boneRegionCode[b] = 2;
    } else if (id === 'clavicle_r' || id === 'arm_r_upper' || id === 'arm_r_lower' || id === 'hand_r') {
      boneRegionCode[b] = 3;
    } else if (id === 'leg_l_upper' || id === 'leg_l_lower' || id === 'foot_l' || id === 'toe_l') {
      boneRegionCode[b] = 4;
    } else if (id === 'leg_r_upper' || id === 'leg_r_lower' || id === 'foot_r' || id === 'toe_r') {
      boneRegionCode[b] = 5;
    }
  }

  if (headBoneIdx < 0 && B > 0) {
    let bestY = Infinity;
    headBoneIdx = 0;
    for (let b = 0; b < B; b++) {
      const topY = Math.min(bones[b].start.y, bones[b].end.y);
      if (topY < bestY) {
        bestY = topY;
        headBoneIdx = b;
      }
    }
  }

  if (handLBoneIdx < 0) handLBoneIdx = armLLowerIdx;
  if (handRBoneIdx < 0) handRBoneIdx = armRLowerIdx;

  const isHumanoid21 =
    B === 21 &&
    String(bones[0]?.id) === 'pelvis' &&
    String(bones[2]?.id) === 'head' &&
    String(bones[7]?.id) === 'leg_l_upper';

  return {
    headBoneIdx,
    pelvisBoneIdx,
    handLBoneIdx,
    handRBoneIdx,
    isHumanoid21,
    legBoneMask,
    boneRegionCode,
  };
}

function findRoot(uf: Int32Array, x: number): number {
  let r = x;
  while (uf[r] !== r) r = uf[r];
  let curr = x;
  while (curr !== r) {
    const nxt = uf[curr];
    uf[curr] = r;
    curr = nxt;
  }
  return r;
}

function unionRoots(uf: Int32Array, rank: Uint8Array, a: number, b: number): void {
  const ra = findRoot(uf, a);
  const rb = findRoot(uf, b);
  if (ra === rb) return;
  if (rank[ra] < rank[rb]) uf[ra] = rb;
  else if (rank[ra] > rank[rb]) uf[rb] = ra;
  else {
    uf[rb] = ra;
    rank[ra]++;
  }
}

/**
 * Computes Unified Barrier Skinning Weights (Stage 2 BBW) from Stage 1 CDT topology.
 */
export function computeUnifiedBarrierSkinWeights(
  input: BarrierSkinWeightsInput
): BarrierSkinWeightsOutput {
  const tStart = nowMs();
  const { cdt, bones, vertexRegionSeed, barrierEdgeWeights, isRigidMechanical, isRobedHumanoid } =
    input;
  const V = cdt.vertexCount | 0;
  const B = bones.length | 0;
  const topK = input.topK === 8 ? 8 : 4;

  if (V <= 0 || B <= 0) {
    const boneIndices = new Uint8Array(Math.max(0, V) * 4);
    const boneWeights = new Float32Array(Math.max(0, V) * 4);
    for (let v = 0; v < V; v++) boneWeights[v * 4] = 1;
    const out: BarrierSkinWeightsOutput = {
      boneIndices,
      boneWeights,
      rigidAccessories: [],
      disconnectedUnattachedIslands: 0,
      elapsedMs: nowMs() - tStart,
    };
    if (topK === 8) {
      out.boneIndices2 = new Uint8Array(Math.max(0, V) * 8);
      out.boneWeights2 = new Float32Array(Math.max(0, V) * 8);
      for (let v = 0; v < V; v++) out.boneWeights2[v * 8] = 1;
    }
    return out;
  }

  const aspect =
    input.aspectRatio && Number.isFinite(input.aspectRatio) && input.aspectRatio > 0
      ? input.aspectRatio
      : 1.0;
  const sx = aspect >= 1 ? 1.0 : aspect;
  const sy = aspect >= 1 ? 1.0 / aspect : 1.0;
  const restUV = cdt.restUV;
  const tris = cdt.triangles;
  const triCount = Math.floor(tris.length / 3);
  const isZeroAreaSlit = cdt.isZeroAreaSlit;
  const faceMeta = cdt.faceMetaUint16;
  const rEdtIso = cdt.rEdtIso;
  const skirtMask = input.skirtShellVertexMask;

  const roles = resolveBoneRoles(bones, input.headBoneIdx);
  const { headBoneIdx, pelvisBoneIdx, handLBoneIdx, handRBoneIdx, isHumanoid21, legBoneMask, boneRegionCode } =
    roles;

  // --------------------------------------------------------------------------
  // 1. Connected-Component & Disconnected Rigid Accessory Island Analysis
  // --------------------------------------------------------------------------
  const uf = new Int32Array(V);
  const ufRank = new Uint8Array(V);
  for (let i = 0; i < V; i++) uf[i] = i;

  for (let t = 0; t < triCount; t++) {
    const base = t * 3;
    const a = tris[base];
    const b = tris[base + 1];
    const c = tris[base + 2];
    if (a < V && b < V) unionRoots(uf, ufRank, a, b);
    if (b < V && c < V) unionRoots(uf, ufRank, b, c);
  }
  for (let i = 0; i < cdt.slitTwinPairs.length; i++) {
    const pair = cdt.slitTwinPairs[i];
    if (pair.plusVert < V && pair.minusVert < V) {
      unionRoots(uf, ufRank, pair.plusVert, pair.minusVert);
    }
  }

  const compCount = new Int32Array(V);
  const compTorsoHits = new Int32Array(V);
  for (let v = 0; v < V; v++) {
    const r = findRoot(uf, v);
    uf[v] = r;
    compCount[r]++;
    if (vertexRegionSeed[v] === 1 || vertexRegionSeed[v] === 0) {
      compTorsoHits[r]++;
    }
  }

  let primaryRoot = 0;
  let bestScore = -1;
  for (let v = 0; v < V; v++) {
    if (uf[v] !== v) continue;
    const score = compCount[v] + compTorsoHits[v] * 2;
    if (score > bestScore) {
      bestScore = score;
      primaryRoot = v;
    }
  }

  // Classify every disconnected island and bind it to an anatomical parent bone
  const islandRootToId = new Int32Array(V).fill(-1);
  const islandVertLists: number[][] = [];
  const islandRootList: number[] = [];
  for (let v = 0; v < V; v++) {
    const r = uf[v];
    if (r === primaryRoot) continue;
    let id = islandRootToId[r];
    if (id < 0) {
      id = islandVertLists.length;
      islandRootToId[r] = id;
      islandVertLists.push([]);
      islandRootList.push(r);
    }
    islandVertLists[id].push(v);
  }

  const isDisconnectedIslandVert = new Uint8Array(V);
  const islandTargetBone = new Int32Array(V).fill(-1);
  const rigidAccessories: RigidAccessoryAttachment[] = [];

  for (let id = 0; id < islandVertLists.length; id++) {
    const verts = islandVertLists[id];
    let sumU = 0;
    let sumV = 0;
    let rigidAccVotes = 0;
    const regVotes = new Int32Array(8);
    for (let k = 0; k < verts.length; k++) {
      const v = verts[k];
      sumU += restUV[v * 2];
      sumV += restUV[v * 2 + 1];
      if (faceMeta && v * 2 + 1 < faceMeta.length) {
        const partRole = faceMeta[v * 2 + 1] as FacePartRole;
        if (partRole === 4) rigidAccVotes++;
      }
      const reg = vertexRegionSeed[v];
      if (reg >= 0 && reg < 8) regVotes[reg]++;
    }
    const cu = sumU / verts.length;
    const cv = sumV / verts.length;
    const cx = cu * sx;
    const cy = cv * sy;

    // Determine dominant region seed
    let domReg = -1;
    let domCount = 0;
    for (let r = 0; r < 8; r++) {
      if (regVotes[r] > domCount) {
        domCount = regVotes[r];
        domReg = r;
      }
    }

    let parentBoneIdx = pelvisBoneIdx;
    let attachmentKind: RigidAccessoryAttachment['attachmentKind'] = 'chassis';

    if (domReg === 0 || rigidAccVotes > verts.length * 0.5) {
      parentBoneIdx = headBoneIdx;
      attachmentKind = 'cranial';
    } else if (domReg === 2 && handLBoneIdx >= 0) {
      parentBoneIdx = handLBoneIdx;
      attachmentKind = 'hand_l';
    } else if (domReg === 3 && handRBoneIdx >= 0) {
      parentBoneIdx = handRBoneIdx;
      attachmentKind = 'hand_r';
    } else {
      // Nearest bone in isotropic metric space
      let bestDist2 = Infinity;
      for (let b = 0; b < B; b++) {
        const bn = bones[b];
        const d2 = pointToSegDistSq2D(
          cx,
          cy,
          bn.start.x * sx,
          bn.start.y * sy,
          bn.end.x * sx,
          bn.end.y * sy
        );
        if (d2 < bestDist2) {
          bestDist2 = d2;
          parentBoneIdx = b;
        }
      }
      if (parentBoneIdx === headBoneIdx) {
        attachmentKind = 'cranial';
      } else if (parentBoneIdx === handLBoneIdx) {
        attachmentKind = 'hand_l';
      } else if (parentBoneIdx === handRBoneIdx) {
        attachmentKind = 'hand_r';
      } else {
        attachmentKind = 'chassis';
      }
    }

    for (let k = 0; k < verts.length; k++) {
      const v = verts[k];
      isDisconnectedIslandVert[v] = 1;
      islandTargetBone[v] = parentBoneIdx;
    }

    rigidAccessories.push({
      islandId: id + 1,
      parentBoneIdx,
      centroidUV: { x: cu, y: cv },
      attachmentKind,
    });
  }

  // Mark K23 slit twin vertices
  const isSlitTwinVert = new Uint8Array(V);
  for (let i = 0; i < cdt.slitTwinPairs.length; i++) {
    const pair = cdt.slitTwinPairs[i];
    if (pair.plusVert < V) isSlitTwinVert[pair.plusVert] = 1;
    if (pair.minusVert < V) isSlitTwinVert[pair.minusVert] = 1;
  }

  // --------------------------------------------------------------------------
  // 2. Stieltjes Clamped Cotangent Laplacian L_B (K23 + Barrier Attenuation)
  // --------------------------------------------------------------------------
  const lapOut = assembleStieltjesCotangentLaplacian({
    vertexCount: V,
    restUV,
    triangles: tris,
    metricScaleX: sx,
    metricScaleY: sy,
    isZeroAreaSlit,
    barrierEdgeWeights,
    diagReg: 1e-8,
  });
  const L_B = lapOut.laplacian;
  const vertexMass = lapOut.vertexMass;
  const lapDiag = lapOut.laplacianDiag;

  // --------------------------------------------------------------------------
  // 3. Thickness-Adaptive Bone-Heat Seed RHS (H * P) & Conductivity H
  // --------------------------------------------------------------------------
  const H = new Float64Array(V);
  const rhsHeat = new Float64Array(V * B);

  const charScale = Math.max(sx, sy);
  const hMin = Math.max(0.004, 0.006 * charScale);
  const heatGain = 0.045;
  const sigmaGain = 1.75;

  // Estimate skirt root threshold if isRobedHumanoid
  let skirtMinV = 1.0;
  if (isRobedHumanoid && skirtMask) {
    for (let v = 0; v < V; v++) {
      if (skirtMask[v] === 1 && restUV[v * 2 + 1] < skirtMinV) {
        skirtMinV = restUV[v * 2 + 1];
      }
    }
  }

  const boneAx = new Float64Array(B);
  const boneAy = new Float64Array(B);
  const boneBx = new Float64Array(B);
  const boneBy = new Float64Array(B);
  for (let b = 0; b < B; b++) {
    boneAx[b] = bones[b].start.x * sx;
    boneAy[b] = bones[b].start.y * sy;
    boneBx[b] = bones[b].end.x * sx;
    boneBy[b] = bones[b].end.y * sy;
  }

  const isPinnedVertex = new Uint8Array(V);

  for (let v = 0; v < V; v++) {
    const pOff = v * B;

    if (isDisconnectedIslandVert[v] === 1) {
      const tb = islandTargetBone[v];
      const hi = Math.max(1e2, 1e3 * lapDiag[v]);
      H[v] = hi;
      rhsHeat[pOff + tb] = hi;
      isPinnedVertex[v] = 1;
      continue;
    }

    if (isSlitTwinVert[v] === 1) {
      const hi = Math.max(1e2, 1e3 * lapDiag[v]);
      H[v] = hi;
      rhsHeat[pOff + headBoneIdx] = hi;
      isPinnedVertex[v] = 1;
      continue;
    }

    const rIso = rEdtIso && v < rEdtIso.length && Number.isFinite(rEdtIso[v]) ? rEdtIso[v] : hMin;
    const sigma = sigmaGain * Math.max(rIso, hMin);
    const invTwoSigma2 = 1.0 / (2.0 * sigma * sigma);
    let hi = Math.max(1e-4 * lapDiag[v], heatGain / (sigma * sigma));

    const u = restUV[v * 2];
    const vv = restUV[v * 2 + 1];
    const x = u * sx;
    const y = vv * sy;

    const partRole = faceMeta && v * 2 + 1 < faceMeta.length ? (faceMeta[v * 2 + 1] as FacePartRole) : 0;
    const regSeed = vertexRegionSeed[v];
    const isSkirtShell = isRobedHumanoid && skirtMask && skirtMask[v] === 1;

    // Skirt root near hip locks to pelvis=0; skirt shell zeroes all leg heat sources
    if (isSkirtShell && vv <= skirtMinV + 0.035) {
      hi = Math.max(hi, 1e2 * Math.max(1.0, lapDiag[v]));
      H[v] = hi;
      rhsHeat[pOff + pelvisBoneIdx] = hi;
      isPinnedVertex[v] = 1;
      continue;
    }

    // Cranial rigid accessory attached to primary head component
    if (partRole === 4 && (regSeed === 0 || regSeed < 0)) {
      hi = Math.max(hi, 50.0 * Math.max(1.0, lapDiag[v]));
      H[v] = hi;
      rhsHeat[pOff + headBoneIdx] = hi;
      isPinnedVertex[v] = 1;
      continue;
    }

    let pSum = 0;
    let minD2 = Infinity;
    let bestB = 0;

    for (let b = 0; b < B; b++) {
      if (isSkirtShell && legBoneMask[b] === 1) {
        continue;
      }

      const d2 = pointToSegDistSq2D(x, y, boneAx[b], boneAy[b], boneBx[b], boneBy[b]);
      if (d2 < minD2) {
        minD2 = d2;
        bestB = b;
      }

      let compat = 1.0;
      if (isHumanoid21 && regSeed >= 0 && regSeed <= 5) {
        const bReg = boneRegionCode[b];
        if (bReg !== regSeed) {
          // Allow slight bleed across torso/clavicle/neck/pelvis joints, suppress limb-to-limb
          if (
            (regSeed === 1 && (b === 12 || b === 13 || b === 15)) ||
            ((regSeed === 2 || regSeed === 3) && (b === 1 || b === 13 || b === 15)) ||
            ((regSeed === 4 || regSeed === 5) && b === 0) ||
            (regSeed === 0 && (b === 1 || b === 12))
          ) {
            compat = 0.2;
          } else {
            compat = 1e-4;
          }
        }
      }

      const w = compat * Math.exp(-d2 * invTwoSigma2);
      rhsHeat[pOff + b] = w;
      pSum += w;
    }

    H[v] = hi;
    if (pSum <= 1e-12) {
      rhsHeat[pOff + (isSkirtShell ? pelvisBoneIdx : bestB)] = hi;
    } else {
      const scale = hi / pSum;
      for (let b = 0; b < B; b++) {
        rhsHeat[pOff + b] *= scale;
      }
    }
  }

  // --------------------------------------------------------------------------
  // 4. Solve (L_B + H) W_0 = H P (Skyline for V <= 2,500; AMD LDL^T for V > 2,500)
  // --------------------------------------------------------------------------
  const heatMat = addDiagonalToCsr(L_B, H);
  const W0 = new Float64Array(V * B);
  const useSkyline = V <= SKYLINE_SWITCH_VERTEX_THRESHOLD;

  if (useSkyline) {
    const rcmPerm = computeRcmPermutation(V, heatMat.rowPtr, heatMat.colIdx);
    const skyHeat = factorizeSkylineCholesky(heatMat, rcmPerm);
    solveBatchedSkylineCholesky(skyHeat, rhsHeat, B, W0);
  } else {
    const amdPerm = computeAmdPermutation(V, heatMat.rowPtr, heatMat.colIdx);
    const ldltHeat = factorizeSparseLdlt(heatMat, amdPerm);
    solveBatchedSparseLdlt(ldltHeat, rhsHeat, B, W0);
  }

  // Clamp any tiny numerical negatives from W0 and normalize onto simplex
  for (let v = 0; v < V; v++) {
    const off = v * B;
    let sum = 0;
    let hasNeg = false;
    for (let b = 0; b < B; b++) {
      const w = W0[off + b];
      if (!(w >= 0) || !Number.isFinite(w)) {
        hasNeg = true;
        break;
      }
      sum += w;
    }
    if (hasNeg || Math.abs(sum - 1.0) > 1e-6) {
      projectSimplexDuchiInPlace(W0, off, B);
    }
  }

  // --------------------------------------------------------------------------
  // 5. Archetype Specialization: Rigid Mechanical OR Diagonal-rho_i ADMM BBW
  // --------------------------------------------------------------------------
  const WFinal = new Float64Array(V * B);

  if (isRigidMechanical) {
    // Partition mesh into un-barriered plate components (barrierEdgeWeights > 0.05)
    const pUf = new Int32Array(V);
    const pRank = new Uint8Array(V);
    for (let v = 0; v < V; v++) pUf[v] = v;

    for (let t = 0; t < triCount; t++) {
      if (isZeroAreaSlit && isZeroAreaSlit[t] === 1) continue;
      const base = t * 3;
      const a = tris[base];
      const b = tris[base + 1];
      const c = tris[base + 2];
      const b0 = barrierEdgeWeights && base < barrierEdgeWeights.length ? barrierEdgeWeights[base] : 1.0;
      const b1 =
        barrierEdgeWeights && base + 1 < barrierEdgeWeights.length ? barrierEdgeWeights[base + 1] : 1.0;
      const b2 =
        barrierEdgeWeights && base + 2 < barrierEdgeWeights.length ? barrierEdgeWeights[base + 2] : 1.0;
      if (b0 > 0.05 && a < V && b < V) unionRoots(pUf, pRank, a, b);
      if (b1 > 0.05 && b < V && c < V) unionRoots(pUf, pRank, b, c);
      if (b2 > 0.05 && c < V && a < V) unionRoots(pUf, pRank, c, a);
    }

    // Check whether each barriered plate component corresponds to a clean mechanical plate
    const plateBoneSums = new Map<number, Float64Array>();
    const plateRegMask = new Map<number, number>();
    const plateVertCount = new Int32Array(V);
    for (let v = 0; v < V; v++) {
      const r = findRoot(pUf, v);
      pUf[v] = r;
      plateVertCount[r]++;
      let sums = plateBoneSums.get(r);
      if (!sums) {
        sums = new Float64Array(B);
        plateBoneSums.set(r, sums);
      }
      const off = v * B;
      for (let b = 0; b < B; b++) {
        sums[b] += W0[off + b];
      }
      const reg = vertexRegionSeed[v];
      if (reg >= 0 && reg < 16) {
        plateRegMask.set(r, (plateRegMask.get(r) ?? 0) | (1 << reg));
      }
    }

    const plateAssignedBone = new Int32Array(V).fill(-1);
    for (const [r, sums] of plateBoneSums.entries()) {
      const regMask = plateRegMask.get(r) ?? 0;
      const multiRegion = (regMask & (regMask - 1)) !== 0;
      // If barriered component is a single plate (single region or small component), assign uniform plate bone
      if (!multiRegion || plateVertCount[r] <= Math.max(16, Math.floor(V * 0.25))) {
        let bestB = 0;
        let bestVal = -1;
        for (let b = 0; b < B; b++) {
          if (sums[b] > bestVal) {
            bestVal = sums[b];
            bestB = b;
          }
        }
        plateAssignedBone[r] = bestB;
      }
    }

    for (let v = 0; v < V; v++) {
      const off = v * B;
      if (isDisconnectedIslandVert[v] === 1) {
        WFinal[off + islandTargetBone[v]] = 1.0;
        continue;
      }
      if (isSlitTwinVert[v] === 1) {
        WFinal[off + headBoneIdx] = 1.0;
        continue;
      }
      const r = pUf[v];
      let bestB = plateAssignedBone[r];
      if (bestB < 0) {
        let bestVal = -1;
        bestB = 0;
        for (let b = 0; b < B; b++) {
          if (W0[off + b] > bestVal) {
            bestVal = W0[off + b];
            bestB = b;
          }
        }
      }
      WFinal[off + bestB] = 1.0;
    }
  } else {
    // Diagonal mass-scaled rho_i = c * m_i ADMM Bounded Biharmonic Weights (BBW)
    let massSum = 0;
    for (let v = 0; v < V; v++) massSum += vertexMass[v];
    const meanMass = Math.max(1e-10, massSum / V);
    const invMeanMassSq = 1.0 / (meanMass * meanMass);

    const cRho = 1.5 * invMeanMassSq;
    const cAlphaFree = 0.14 * invMeanMassSq;
    const cAlphaPin = 250.0 * invMeanMassSq;

    const rho = new Float64Array(V);
    const alpha = new Float64Array(V);
    const diagAdd = new Float64Array(V);
    for (let v = 0; v < V; v++) {
      const m = vertexMass[v];
      rho[v] = cRho * m;
      alpha[v] = isPinnedVertex[v] === 1 ? cAlphaPin * m : cAlphaFree * m;
      diagAdd[v] = rho[v] + alpha[v];
    }

    const admmMat = computeBiLaplacianCsr(L_B, vertexMass, diagAdd);
    const Z = W0.slice();
    const U = new Float64Array(V * B);
    const rhsAdmm = rhsHeat; // Reuse buffer safely

    const runAdmmIters = (solveFn: (rhs: Float64Array, out: Float64Array) => void): void => {
      // Iter 0: Z === W0, U === 0 -> rhsAdmm = (alpha + rho) * W0
      for (let v = 0; v < V; v++) {
        const s = alpha[v] + rho[v];
        const off = v * B;
        for (let b = 0; b < B; b++) {
          rhsAdmm[off + b] = s * W0[off + b];
        }
      }

      for (let iter = 0; iter < ADMM_MAX_ITERS; iter++) {
        solveFn(rhsAdmm, WFinal);
        const isLast = iter === ADMM_MAX_ITERS - 1;
        for (let v = 0; v < V; v++) {
          const off = v * B;
          for (let b = 0; b < B; b++) {
            Z[off + b] = WFinal[off + b] + U[off + b];
          }
          projectSimplexDuchiInPlace(Z, off, B);
          if (!isLast) {
            const av = alpha[v];
            const rv = rho[v];
            for (let b = 0; b < B; b++) {
              const idx = off + b;
              const uNew = U[idx] + WFinal[idx] - Z[idx];
              U[idx] = uNew;
              rhsAdmm[idx] = av * W0[idx] + rv * (Z[idx] - uNew);
            }
          }
        }
      }
    };

    if (useSkyline) {
      const rcmAdmm = computeRcmPermutation(V, admmMat.rowPtr, admmMat.colIdx);
      const skyAdmm = factorizeSkylineCholesky(admmMat, rcmAdmm);
      runAdmmIters((rhs, out) => solveBatchedSkylineCholesky(skyAdmm, rhs, B, out));
    } else {
      const amdAdmm = computeAmdPermutation(V, admmMat.rowPtr, admmMat.colIdx);
      const ldltAdmm = factorizeSparseLdlt(admmMat, amdAdmm);
      runAdmmIters((rhs, out) => solveBatchedSparseLdlt(ldltAdmm, rhs, B, out));
    }

    WFinal.set(Z);

    // Post-ADMM hard invariants (Robed skirt leg zeroing, Rigid Accessories, K23 slit twins)
    if (isRobedHumanoid && skirtMask) {
      const nonLegBones = new Int32Array(B);
      let nonLegCount = 0;
      for (let b = 0; b < B; b++) {
        if (legBoneMask[b] !== 1) {
          nonLegBones[nonLegCount++] = b;
        }
      }
      const nonLegScratch = new Float64Array(nonLegCount);
      for (let v = 0; v < V; v++) {
        if (skirtMask[v] !== 1) continue;
        const off = v * B;
        let rem = 0;
        for (let b = 0; b < B; b++) {
          if (legBoneMask[b] === 1) WFinal[off + b] = 0;
          else rem += WFinal[off + b];
        }
        if (nonLegCount === 0 || rem <= 1e-6) {
          for (let b = 0; b < B; b++) WFinal[off + b] = 0;
          WFinal[off + pelvisBoneIdx] = 1.0;
        } else {
          for (let i = 0; i < nonLegCount; i++) {
            nonLegScratch[i] = WFinal[off + nonLegBones[i]];
          }
          projectSimplexDuchiInPlace(nonLegScratch, 0, nonLegCount);
          for (let i = 0; i < nonLegCount; i++) {
            WFinal[off + nonLegBones[i]] = nonLegScratch[i];
          }
        }
      }
    }

    for (let v = 0; v < V; v++) {
      if (isDisconnectedIslandVert[v] === 1) {
        const off = v * B;
        for (let b = 0; b < B; b++) WFinal[off + b] = 0;
        WFinal[off + islandTargetBone[v]] = 1.0;
      } else if (isSlitTwinVert[v] === 1) {
        const off = v * B;
        for (let b = 0; b < B; b++) WFinal[off + b] = 0;
        WFinal[off + headBoneIdx] = 1.0;
      }
    }
  }

  // --------------------------------------------------------------------------
  // 6. Top-K (4 / 8) Packing & Duchi Simplex Projection (|sum(w) - 1| <= 1e-6)
  // --------------------------------------------------------------------------
  const boneIndices = new Uint8Array(V * 4);
  const boneWeights = new Float32Array(V * 4);
  const boneIndices2 = topK === 8 ? new Uint8Array(V * 8) : undefined;
  const boneWeights2 = topK === 8 ? new Float32Array(V * 8) : undefined;

  const topIdxBuf = new Int32Array(8);
  const topValBuf = new Float64Array(8);

  for (let v = 0; v < V; v++) {
    const off = v * B;
    for (let s = 0; s < topK; s++) {
      topIdxBuf[s] = 0;
      topValBuf[s] = -1;
    }

    for (let b = 0; b < B; b++) {
      const val = WFinal[off + b];
      if (!Number.isFinite(val) || val <= 0) continue;
      if (val > topValBuf[topK - 1]) {
        let pos = topK - 1;
        while (pos > 0 && val > topValBuf[pos - 1]) {
          topValBuf[pos] = topValBuf[pos - 1];
          topIdxBuf[pos] = topIdxBuf[pos - 1];
          pos--;
        }
        topValBuf[pos] = val;
        topIdxBuf[pos] = b;
      }
    }

    const out4 = v * 4;
    let sum4 = 0;
    let active4 = 0;
    for (let s = 0; s < 4; s++) {
      const hasPos = topValBuf[s] > 0;
      const idx = hasPos ? topIdxBuf[s] : 0;
      const w = hasPos ? topValBuf[s] : 0;
      boneIndices[out4 + s] = idx;
      boneWeights[out4 + s] = w;
      if (hasPos) {
        sum4 += w;
        active4++;
      }
    }
    if (active4 === 0 || sum4 <= 1e-12) {
      for (let s = 0; s < 4; s++) {
        boneIndices[out4 + s] = 0;
        boneWeights[out4 + s] = 0;
      }
      boneIndices[out4] = isSlitTwinVert[v] === 1 ? headBoneIdx : pelvisBoneIdx;
      boneWeights[out4] = 1.0;
    } else {
      projectSimplexDuchiInPlace(boneWeights, out4, active4);
    }

    if (topK === 8 && boneIndices2 && boneWeights2) {
      const out8 = v * 8;
      let sum8 = 0;
      let active8 = 0;
      for (let s = 0; s < 8; s++) {
        const hasPos = topValBuf[s] > 0;
        const idx = hasPos ? topIdxBuf[s] : 0;
        const w = hasPos ? topValBuf[s] : 0;
        boneIndices2[out8 + s] = idx;
        boneWeights2[out8 + s] = w;
        if (hasPos) {
          sum8 += w;
          active8++;
        }
      }
      if (active8 === 0 || sum8 <= 1e-12) {
        for (let s = 0; s < 8; s++) {
          boneIndices2[out8 + s] = 0;
          boneWeights2[out8 + s] = 0;
        }
        boneIndices2[out8] = isSlitTwinVert[v] === 1 ? headBoneIdx : pelvisBoneIdx;
        boneWeights2[out8] = 1.0;
      } else {
        projectSimplexDuchiInPlace(boneWeights2, out8, active8);
      }
    }
  }

  // Guarantee bit-for-bit identical twin weights on K23 slitTwinPairs
  for (let i = 0; i < cdt.slitTwinPairs.length; i++) {
    const pair = cdt.slitTwinPairs[i];
    if (pair.plusVert >= V || pair.minusVert >= V) continue;
    const p4 = pair.plusVert * 4;
    const m4 = pair.minusVert * 4;
    for (let s = 0; s < 4; s++) {
      boneIndices[m4 + s] = boneIndices[p4 + s];
      boneWeights[m4 + s] = boneWeights[p4 + s];
    }
    if (topK === 8 && boneIndices2 && boneWeights2) {
      const p8 = pair.plusVert * 8;
      const m8 = pair.minusVert * 8;
      for (let s = 0; s < 8; s++) {
        boneIndices2[m8 + s] = boneIndices2[p8 + s];
        boneWeights2[m8 + s] = boneWeights2[p8 + s];
      }
    }
  }

  return {
    boneIndices,
    boneWeights,
    boneIndices2,
    boneWeights2,
    rigidAccessories,
    disconnectedUnattachedIslands: 0,
    elapsedMs: nowMs() - tStart,
  };
}

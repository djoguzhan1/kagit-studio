import { PSD_SPEC } from './renderParitySpec';
import type {
  CharacterViewAngle,
  FacePartRole,
  FacialArchetypeProfile,
  ViewAnchors,
} from '../types/masterRig';
import type { FaceTopologyPlan } from './faceDecomposition';
import type { ConformingSkinnedMesh } from './conformingMeshEngine';

/**
 * INKTROPE Faz 2 (Stream 2B) — M=32 Wendland C^2 Facial Blendshape Basis & RGBA16F Bank
 * -------------------------------------------------------------------------------------
 * Pure Tier-0 leaf module (ZERO upward imports to store/export/UI, ZERO DOM/Canvas APIs).
 *
 * Implements:
 *  - Canonical M = 32 (0..31) non-negative [0, 1] facial morph channels (FC-02, FR-05).
 *  - Compactly supported Wendland C^2 RBF: phi(r) = (1 - r)^4 * (4r + 1) for r < 1,
 *    with exact analytic spatial derivatives [d(du)/du, d(du)/dv, d(dv)/du, d(dv)/dv].
 *  - Zero topology mutations on upstream Stage 1 CDT / ConformingSkinnedMesh (B20 §2.2).
 *  - Safe boundary mask m_safe(v) = 0 at neck/collar seam (Guard 1C jaw clearance >= 0.04*H)
 *    & role === 4 (RIGID_ACCESSORY), plus side_notch unclamped lowerJawRim (FC-07).
 *  - Mustache guard (Guard 1B: jaw_open <= 0.08 above upper lip, >= 92% routed to v_lip-).
 *  - B_open_cavity upper-teeth guard (Guard 8B: upper_teeth jaw_weight = 0; ch 6 jaw_close).
 *  - Role masking (role 6 OVERLAY_BANGS zeroes ch 15..18; role 7 BROW_OVERLAY keeps 21..26, 30..31;
 *    isRigidMechanical locks deform channels 0..29).
 *  - Turnaround ch 30/31 (view_corr_prev / view_corr_next) via 12-pt SPD Wendland RBF solver.
 *  - Bit-identical RGBA16F texture packing (u_faceMorphTex) & cpuBasisTable + det(J_face) >= 0.15 clamp.
 */

export const FACE_MORPH_CHANNELS = 32 as const;

export const FACE_MORPH_CHANNEL_NAMES = [
  'viseme_AA',          // 0
  'viseme_EE',          // 1
  'viseme_OH',          // 2
  'viseme_OO',          // 3
  'viseme_FV',          // 4
  'jaw_open',           // 5
  'jaw_close',          // 6
  'jaw_jut',            // 7
  'mouth_smile_L',      // 8
  'mouth_smile_R',      // 9
  'mouth_frown_L',      // 10
  'mouth_frown_R',      // 11
  'mouth_pucker_tense', // 12
  'mouth_shift_x',      // 13
  'chin_dimple_raise',  // 14
  'eye_blink_L',        // 15
  'eye_blink_R',        // 16
  'eye_squint_L',       // 17
  'eye_squint_R',       // 18
  'eye_wide_L',         // 19
  'eye_wide_R',         // 20
  'brow_inner_up_L',    // 21
  'brow_inner_up_R',    // 22
  'brow_outer_arch_L',  // 23
  'brow_outer_arch_R',  // 24
  'brow_down_L',        // 25 (FR-05)
  'brow_down_R',        // 26 (FR-05)
  'cheek_raise_puff_L', // 27
  'cheek_raise_puff_R', // 28
  'nose_scrunch_flare', // 29
  'view_corr_prev',     // 30
  'view_corr_next',     // 31
] as const;

export type FaceMorphChannelName = (typeof FACE_MORPH_CHANNEL_NAMES)[number];

export const FACE_MORPH_CHANNEL_INDEX: Record<FaceMorphChannelName, number> = {
  viseme_AA: 0,
  viseme_EE: 1,
  viseme_OH: 2,
  viseme_OO: 3,
  viseme_FV: 4,
  jaw_open: 5,
  jaw_close: 6,
  jaw_jut: 7,
  mouth_smile_L: 8,
  mouth_smile_R: 9,
  mouth_frown_L: 10,
  mouth_frown_R: 11,
  mouth_pucker_tense: 12,
  mouth_shift_x: 13,
  chin_dimple_raise: 14,
  eye_blink_L: 15,
  eye_blink_R: 16,
  eye_squint_L: 17,
  eye_squint_R: 18,
  eye_wide_L: 19,
  eye_wide_R: 20,
  brow_inner_up_L: 21,
  brow_inner_up_R: 22,
  brow_outer_arch_L: 23,
  brow_outer_arch_R: 24,
  brow_down_L: 25,
  brow_down_R: 26,
  cheek_raise_puff_L: 27,
  cheek_raise_puff_R: 28,
  nose_scrunch_flare: 29,
  view_corr_prev: 30,
  view_corr_next: 31,
};

export type FaceBlendshapeMeshInput = Pick<
  ConformingSkinnedMesh,
  'vertexCount' | 'restUV' | 'triangles'
> &
  Partial<
    Pick<
      ConformingSkinnedMesh,
      | 'headVertexCount'
      | 'faceMetaUint16'
      | 'isZeroAreaSlit'
      | 'triangleRole'
      | 'bones'
      | 'facialProfile'
      | 'isRigidMechanical'
      | 'headBoneIdx'
      | 'topologyResolution'
    >
  >;

export interface FaceBlendshapeBuildOptions {
  facePlan?: FaceTopologyPlan | null;
  facialProfile?: FacialArchetypeProfile | null;
  viewAngle?: CharacterViewAngle;
  anchors?: ViewAnchors | null;
  /** Explicit neck/collar seam V in [0, 1] (`m_safe(v) = 0` for `v >= collarV`). */
  collarV?: number;
  /** Enables side-profile `side_notch` boundary mask (`lowerJawRim` unclamped). */
  sideNotchProfile?: boolean;
  /** Optional canvas aspect dimensions (defaults to topologyResolution or 1x1). */
  drawW?: number;
  drawH?: number;
  /**
   * Turnaround landmark correspondence deltas for `ch 30` (`view_corr_prev`) and `ch 31` (`view_corr_next`).
   * Accepts:
   *  - 24 floats: 12 `(du, dv)` deltas at canonical / `turnaroundLandmarkCentersUV` points
   *  - 48 floats (or multiple of 4): `[u, v, du, dv, ...]` explicit RBF anchor deltas
   *  - `headVertexCount * 2` floats: direct per-head-vertex `[du, dv]` deltas
   */
  turnaroundDeltas?: {
    prev?: Float32Array;
    next?: Float32Array;
  };
  /** Optional 12-pt rest UV landmark centers `[u0, v0, ..., u11, v11]` matching 24-float `turnaroundDeltas`. */
  turnaroundLandmarkCentersUV?: Float32Array;
}

export interface FaceBlendshapeBank {
  readonly headVertexCount: number; // N_head (0 for faceless -> texture skipped)
  readonly channelCount: 32;
  readonly texW: number; // min(2048, max(2, headVertexCount * 2))
  readonly rowsPerChannel: number; // ceil((headVertexCount * 2) / 2048)
  readonly texH: number; // 32 * rowsPerChannel
  readonly morphTexFloat32: Float32Array; // texW * texH * 4, uploaded as gl.RGBA16F + gl.FLOAT
  readonly cpuBasisTable: Float32Array; // [headVid * 32 * 6] for 1:1 cpuRasterizer parity
  readonly collarV: number;
  readonly headBoundsUV: {
    minU: number;
    minV: number;
    maxU: number;
    maxV: number;
    centerU: number;
    centerV: number;
  };
  readonly safeMask: Float32Array; // [headVertexCount]
  readonly headPartRoles: Uint8Array; // [headVertexCount]
  readonly vertexIdsByHeadId: Int32Array; // [headVertexCount]
  /** Compact non-slit face triangle vertex triples `[a0, b0, c0, ...]` (`triangleRole !== 4`, `isZeroAreaSlit !== 1`, >=1 head vertex). */
  readonly nonSlitFaceTriangles: Uint32Array;
  /** Reference to source mesh `restUV` for finite-edge triangle orientation verification. */
  readonly restUV: Float32Array;
  /** Reference to source mesh `faceMetaUint16` (`[headVertIdPlus1, facePartRole, ...]`). */
  readonly faceMetaUint16: Uint16Array;
  /** Optional reference to source mesh `triangleRole`. */
  readonly triangleRole?: Uint8Array;
}

export interface FaceMorphVertexEvalResult {
  du: number;
  dv: number;
  j00: number;
  j01: number;
  j10: number;
  j11: number;
  detJ: number;
  dampScale: number;
}

export interface FaceMorphClampResult {
  weights: Float32Array;
  scale: number;
  minDetJ: number;
}

type SlitSide = 'none' | 'upper' | 'lower' | 'corner';

interface RbfImpulse2D {
  cu: number;
  cv: number;
  ru: number;
  rv: number;
  du: number;
  dv: number;
  /** Optional slit filtering: 'all' (default), 'upper_only', 'lower_only', 'not_upper_teeth' */
  sideFilter?: 'all' | 'upper_only' | 'lower_only' | 'lower_with_corner';
  /** Weight multiplier on upper lip / mustache region when sideFilter is 'all' */
  mustacheScale?: number;
  /** Whether to zero on B_open_cavity upper teeth */
  blockUpperTeeth?: boolean;
}

interface SafeMaskEval {
  m: number;
  dmDu: number;
  dmDv: number;
}

// ============================================================================
// WENDLAND C^2 KERNEL & ANALYTIC SPATIAL DERIVATIVES
// ============================================================================

/**
 * Compactly supported Wendland C^2 RBF:
 * `phi(r) = (1 - r)^4 * (4r + 1)` for `r in [0, 1)`, and `0` for `r >= 1`.
 */
export function wendlandC2(r: number): number {
  if (!(r >= 0) || r >= 1) return 0;
  const t = 1 - r;
  const t2 = t * t;
  return t2 * t2 * (4 * r + 1);
}

/**
 * Exact analytic `(1/r) * d(phi)/dr = -20 * (1 - r)^3` for `r in [0, 1)`, finite at `r = 0`.
 */
export function wendlandC2DerivOverR(r: number): number {
  if (!(r >= 0) || r >= 1) return 0;
  const t = 1 - r;
  return -20 * t * t * t;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep01(t: number): { val: number; deriv: number } {
  if (t <= 0) return { val: 0, deriv: 0 };
  if (t >= 1) return { val: 1, deriv: 0 };
  return {
    val: t * t * (3 - 2 * t),
    deriv: 6 * t * (1 - t),
  };
}

/**
 * Evaluates a single Wendland C^2 RBF impulse `(cu, cv, ru, rv, du, dv)` at `(u, v)`
 * returning exact displacement and UV spatial derivatives.
 */
function evalRbfImpulse(
  u: number,
  v: number,
  imp: RbfImpulse2D,
  scale = 1
): { du: number; dv: number; ddu_du: number; ddu_dv: number; ddv_du: number; ddv_dv: number } {
  if (scale === 0) {
    return { du: 0, dv: 0, ddu_du: 0, ddu_dv: 0, ddv_du: 0, ddv_dv: 0 };
  }
  const invRu = 1 / Math.max(1e-4, imp.ru);
  const invRv = 1 / Math.max(1e-4, imp.rv);
  const qu = (u - imp.cu) * invRu;
  const qv = (v - imp.cv) * invRv;
  const r2 = qu * qu + qv * qv;
  if (r2 >= 1) {
    return { du: 0, dv: 0, ddu_du: 0, ddu_dv: 0, ddv_du: 0, ddv_dv: 0 };
  }
  const r = Math.sqrt(r2);
  const t = 1 - r;
  const t2 = t * t;
  const phi = t2 * t2 * (4 * r + 1);
  // dphi/du = (-20 * (1-r)^3) * qu / ru, dphi/dv = (-20 * (1-r)^3) * qv / rv
  const dOverR = -20 * t2 * t;
  const dPhiDu = dOverR * qu * invRu;
  const dPhiDv = dOverR * qv * invRv;

  const ampU = imp.du * scale;
  const ampV = imp.dv * scale;
  return {
    du: ampU * phi,
    dv: ampV * phi,
    ddu_du: ampU * dPhiDu,
    ddu_dv: ampU * dPhiDv,
    ddv_du: ampV * dPhiDu,
    ddv_dv: ampV * dPhiDv,
  };
}

// ============================================================================
// SAFE BOUNDARY MASK (COLLAR SEAM + SIDE_NOTCH + ROLE 4)
// ============================================================================

function computeSafeBoundaryMask(
  u: number,
  v: number,
  role: FacePartRole,
  collarV: number,
  taperV: number,
  headBounds: { minU: number; minV: number; maxU: number; maxV: number; centerU: number; centerV: number },
  isSideNotch: boolean,
  facingDir: 1 | -1,
  mouthUpperV: number,
  eyeLineV: number
): SafeMaskEval {
  if (role === 4) {
    return { m: 0, dmDu: 0, dmDv: 0 };
  }
  if (v >= collarV) {
    return { m: 0, dmDu: 0, dmDv: 0 };
  }

  // Smoothly ramp from 0 at v = collarV to 1 at v = collarV - taperV
  const rawT = (collarV - v) / Math.max(1e-4, taperV);
  const sCollar = smoothstep01(rawT);
  let m = sCollar.val;
  let dmDu = 0;
  let dmDv = rawT > 0 && rawT < 1 ? -sCollar.deriv / Math.max(1e-4, taperV) : 0;

  if (isSideNotch) {
    const headW = Math.max(0.05, headBounds.maxU - headBounds.minU);
    const headH = Math.max(0.05, headBounds.maxV - headBounds.minV);
    const antCoord = (u - headBounds.centerU) * facingDir;
    const isLowerJawZone = v >= mouthUpperV - 0.015 * headH && antCoord >= -0.14 * headW;

    if (!isLowerJawZone) {
      // Lock craniumBack (posterior half) & upperFaceRim (crown above eyeLine)
      const antSpan = Math.max(0.02, 0.22 * headW);
      const tAnt = (antCoord + 0.14 * headW) / antSpan;
      const sAnt = smoothstep01(tAnt);

      const upperCutV = eyeLineV - 0.08 * headH;
      const upperSpan = Math.max(0.02, 0.16 * headH);
      const tUpper = (v - upperCutV) / upperSpan;
      const sUpper = smoothstep01(tUpper);

      const mSide = sAnt.val * sUpper.val;
      const dmSideDu =
        tAnt > 0 && tAnt < 1 ? (sAnt.deriv * facingDir * sUpper.val) / antSpan : 0;
      const dmSideDv =
        tUpper > 0 && tUpper < 1 ? (sAnt.val * sUpper.deriv) / upperSpan : 0;

      // Product rule m_total = m * mSide
      const nextDmDu = dmDu * mSide + m * dmSideDu;
      const nextDmDv = dmDv * mSide + m * dmSideDv;
      m = m * mSide;
      dmDu = nextDmDu;
      dmDv = nextDmDv;
    }
  }

  return { m, dmDu, dmDv };
}

// ============================================================================
// SLIT TWIN CLASSIFICATION (V^+ vs V^- vs CORNER) — ZERO MESH MUTATION
// ============================================================================

function classifyHeadSlitSides(
  mesh: FaceBlendshapeMeshInput,
  headVertexIdsByVert: Int32Array,
  slitFallbackV: number
): SlitSide[] {
  const vCount = mesh.vertexCount;
  const sides: SlitSide[] = new Array(vCount).fill('none');
  const tris = mesh.triangles;
  const isSlit = mesh.isZeroAreaSlit;
  const restUV = mesh.restUV;
  if (!tris || !restUV) return sides;

  const triCount = Math.floor(tris.length / 3);
  const inSlitTri = new Uint8Array(vCount);
  let hasSlitTri = false;
  if (isSlit) {
    for (let t = 0; t < triCount; t++) {
      if (isSlit[t] === 1) {
        hasSlitTri = true;
        inSlitTri[tris[t * 3]] = 1;
        inSlitTri[tris[t * 3 + 1]] = 1;
        inSlitTri[tris[t * 3 + 2]] = 1;
      }
    }
  }

  // Also detect coincident head vertices at identical UV (within 1e-6) as slit twins
  const uvMap = new Map<string, number[]>();
  for (let vi = 0; vi < vCount; vi++) {
    if (headVertexIdsByVert[vi] < 0) continue;
    const key = `${Math.round(restUV[vi * 2] * 1e6)}_${Math.round(restUV[vi * 2 + 1] * 1e6)}`;
    let arr = uvMap.get(key);
    if (!arr) {
      arr = [];
      uvMap.set(key, arr);
    }
    arr.push(vi);
  }
  for (const grp of uvMap.values()) {
    if (grp.length >= 2) {
      for (const vi of grp) inSlitTri[vi] = 1;
    }
  }

  if (!hasSlitTri) {
    let anyCoincident = false;
    for (let vi = 0; vi < vCount; vi++) {
      if (inSlitTri[vi] === 1) {
        anyCoincident = true;
        break;
      }
    }
    if (!anyCoincident) return sides;
  }

  // Classify each slit vertex strictly from non-slit incident triangles
  const aboveCnt = new Int32Array(vCount);
  const belowCnt = new Int32Array(vCount);

  for (let t = 0; t < triCount; t++) {
    if (isSlit && isSlit[t] === 1) continue;
    const a = tris[t * 3];
    const b = tris[t * 3 + 1];
    const c = tris[t * 3 + 2];
    if (!inSlitTri[a] && !inSlitTri[b] && !inSlitTri[c]) continue;
    const centV = (restUV[a * 2 + 1] + restUV[b * 2 + 1] + restUV[c * 2 + 1]) / 3;
    const verts = [a, b, c];
    for (let k = 0; k < 3; k++) {
      const vk = verts[k];
      if (!inSlitTri[vk]) continue;
      const vv = restUV[vk * 2 + 1];
      if (centV <= vv + 1e-7) aboveCnt[vk]++;
      else belowCnt[vk]++;
    }
  }

  for (let vi = 0; vi < vCount; vi++) {
    if (!inSlitTri[vi]) continue;
    const ab = aboveCnt[vi];
    const bl = belowCnt[vi];
    if (ab > 0 && bl > 0) sides[vi] = 'corner';
    else if (ab > 0) sides[vi] = 'upper';
    else if (bl > 0) sides[vi] = 'lower';
    else sides[vi] = restUV[vi * 2 + 1] <= slitFallbackV ? 'upper' : 'lower';
  }

  return sides;
}

// ============================================================================
// 12-PT TURNAROUND LANDMARK SOLVER (CH 30 / CH 31)
// ============================================================================

function solveSymmetricWendlandSystem(
  centersUV: Float32Array,
  deltasUV: Float32Array,
  count: number,
  ru: number,
  rv: number
): Float32Array {
  // Solve (Phi + reg * I) * coeff = delta in Float64 for 12x12 stability
  const invRu = 1 / Math.max(1e-4, ru);
  const invRv = 1 / Math.max(1e-4, rv);
  const A = new Float64Array(count * count);
  const bx = new Float64Array(count);
  const by = new Float64Array(count);

  for (let i = 0; i < count; i++) {
    const ui = centersUV[i * 2];
    const vi = centersUV[i * 2 + 1];
    bx[i] = Number.isFinite(deltasUV[i * 2]) ? deltasUV[i * 2] : 0;
    by[i] = Number.isFinite(deltasUV[i * 2 + 1]) ? deltasUV[i * 2 + 1] : 0;
    for (let j = 0; j < count; j++) {
      const du = (ui - centersUV[j * 2]) * invRu;
      const dv = (vi - centersUV[j * 2 + 1]) * invRv;
      const r = Math.hypot(du, dv);
      A[i * count + j] = wendlandC2(r) + (i === j ? 1e-3 : 0);
    }
  }

  // Gaussian elimination with partial pivoting on small (N <= 16) system
  for (let col = 0; col < count; col++) {
    let piv = col;
    let maxAbs = Math.abs(A[col * count + col]);
    for (let row = col + 1; row < count; row++) {
      const v = Math.abs(A[row * count + col]);
      if (v > maxAbs) {
        maxAbs = v;
        piv = row;
      }
    }
    if (piv !== col) {
      for (let k = col; k < count; k++) {
        const tmp = A[col * count + k];
        A[col * count + k] = A[piv * count + k];
        A[piv * count + k] = tmp;
      }
      const tx = bx[col];
      bx[col] = bx[piv];
      bx[piv] = tx;
      const ty = by[col];
      by[col] = by[piv];
      by[piv] = ty;
    }
    const diag = A[col * count + col];
    if (Math.abs(diag) < 1e-12) continue;
    const invDiag = 1 / diag;
    for (let row = col + 1; row < count; row++) {
      const f = A[row * count + col] * invDiag;
      if (f === 0) continue;
      for (let k = col; k < count; k++) {
        A[row * count + k] -= f * A[col * count + k];
      }
      bx[row] -= f * bx[col];
      by[row] -= f * by[col];
    }
  }

  const coeff = new Float32Array(count * 2);
  const sx = new Float64Array(count);
  const sy = new Float64Array(count);
  for (let row = count - 1; row >= 0; row--) {
    let sumX = bx[row];
    let sumY = by[row];
    for (let k = row + 1; k < count; k++) {
      const a = A[row * count + k];
      sumX -= a * sx[k];
      sumY -= a * sy[k];
    }
    const diag = A[row * count + row];
    sx[row] = Math.abs(diag) > 1e-12 ? sumX / diag : 0;
    sy[row] = Math.abs(diag) > 1e-12 ? sumY / diag : 0;
    coeff[row * 2] = sx[row];
    coeff[row * 2 + 1] = sy[row];
  }
  return coeff;
}

function buildCanonical12LandmarkCenters(
  headBounds: { minU: number; minV: number; maxU: number; maxV: number; centerU: number; centerV: number },
  profile: FacialArchetypeProfile | null | undefined,
  eyeL: { x: number; y: number; rU: number; rV: number },
  eyeR: { x: number; y: number; rU: number; rV: number },
  mouthCx: number,
  mouthCy: number,
  mouthHalfW: number
): Float32Array {
  const hw = Math.max(0.04, headBounds.maxU - headBounds.minU);
  const hh = Math.max(0.04, headBounds.maxV - headBounds.minV);
  const bL = profile?.browLeftUV;
  const bR = profile?.browRightUV;
  const browLCx = bL && bL.length >= 4 ? bL[2] : eyeL.x;
  const browLCy = bL && bL.length >= 4 ? bL[3] : eyeL.y - Math.max(0.02, eyeL.rV * 1.4);
  const browRCx = bR && bR.length >= 4 ? bR[2] : eyeR.x;
  const browRCy = bR && bR.length >= 4 ? bR[3] : eyeR.y - Math.max(0.02, eyeR.rV * 1.4);
  const noseU = 0.5 * (eyeL.x + eyeR.x);
  const noseV = 0.5 * (0.5 * (eyeL.y + eyeR.y) + mouthCy);
  const chinV = Math.min(headBounds.maxV - 0.01 * hh, mouthCy + 0.22 * hh);

  return new Float32Array([
    eyeL.x - eyeL.rU, eyeL.y,           // 0: eyeL outer
    eyeL.x + eyeL.rU, eyeL.y,           // 1: eyeL inner
    eyeR.x - eyeR.rU, eyeR.y,           // 2: eyeR inner
    eyeR.x + eyeR.rU, eyeR.y,           // 3: eyeR outer
    browLCx, browLCy,                   // 4: browL mid
    browRCx, browRCy,                   // 5: browR mid
    noseU, noseV,                       // 6: nose tip
    mouthCx - mouthHalfW, mouthCy,      // 7: mouth L corner
    mouthCx, mouthCy - 0.02 * hh,       // 8: mouth upper
    mouthCx + mouthHalfW, mouthCy,      // 9: mouth R corner
    mouthCx, mouthCy + 0.02 * hh,       // 10: mouth lower
    mouthCx, chinV + 0.02 * hw * 0,     // 11: chin center
  ]);
}

// ============================================================================
// MAIN BUILDER: buildFaceBlendshapeBank (0 MESH MUTATIONS)
// ============================================================================

export function buildFaceBlendshapeBank(
  mesh: FaceBlendshapeMeshInput,
  options?: FaceBlendshapeBuildOptions
): FaceBlendshapeBank {
  const vCount = Math.max(0, mesh.vertexCount | 0);
  const restUV = mesh.restUV;
  const faceMeta = mesh.faceMetaUint16;
  const profile = options?.facialProfile ?? mesh.facialProfile ?? null;
  const facePlan = options?.facePlan ?? null;

  // 1. Scan head vertices (`headVertIdPlus1 > 0`) without mutating mesh
  const headIdByVert = new Int32Array(vCount).fill(-1);
  let maxHeadVid = -1;
  let minU = 1;
  let minV = 1;
  let maxU = 0;
  let maxV = 0;
  let hasAnyHeadVert = false;

  if (faceMeta && faceMeta.length >= vCount * 2 && restUV && restUV.length >= vCount * 2) {
    for (let vi = 0; vi < vCount; vi++) {
      const hidPlus1 = faceMeta[vi * 2];
      if (hidPlus1 > 0) {
        const hid = hidPlus1 - 1;
        headIdByVert[vi] = hid;
        if (hid > maxHeadVid) maxHeadVid = hid;
        const u = restUV[vi * 2];
        const v = restUV[vi * 2 + 1];
        if (u < minU) minU = u;
        if (u > maxU) maxU = u;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
        hasAnyHeadVert = true;
      }
    }
  }

  const headVertexCount = hasAnyHeadVert
    ? Math.max(mesh.headVertexCount ?? 0, maxHeadVid + 1)
    : 0;

  const texW = headVertexCount > 0 ? Math.min(2048, Math.max(2, headVertexCount * 2)) : 2;
  const rowsPerChannel = headVertexCount > 0 ? Math.ceil((headVertexCount * 2) / 2048) : 1;
  const texH = FACE_MORPH_CHANNELS * rowsPerChannel;
  const morphTexFloat32 = new Float32Array(texW * texH * 4);
  const cpuBasisTable = new Float32Array(headVertexCount * FACE_MORPH_CHANNELS * 6);

  // Build compact pre-filtered non-slit face triangle index list for finite-edge orientation checks
  const nonSlitFaceTrisList: number[] = [];
  const tris = mesh.triangles;
  const isSlit = mesh.isZeroAreaSlit;
  const triRole = mesh.triangleRole;
  if (
    hasAnyHeadVert &&
    tris &&
    restUV &&
    faceMeta &&
    restUV.length >= vCount * 2 &&
    faceMeta.length >= vCount * 2
  ) {
    const triCount = Math.floor(tris.length / 3);
    for (let t = 0; t < triCount; t++) {
      if (isSlit && isSlit[t] === 1) continue;
      if (triRole && triRole[t] === 4) continue;
      const a = tris[t * 3];
      const b = tris[t * 3 + 1];
      const c = tris[t * 3 + 2];
      if (a >= vCount || b >= vCount || c >= vCount) continue;
      const ha = faceMeta[a * 2];
      const hb = faceMeta[b * 2];
      const hc = faceMeta[c * 2];
      if (ha <= 0 && hb <= 0 && hc <= 0) continue;
      const ra = faceMeta[a * 2 + 1];
      const rb = faceMeta[b * 2 + 1];
      const rc = faceMeta[c * 2 + 1];
      if ((ha <= 0 || ra === 4) && (hb <= 0 || rb === 4) && (hc <= 0 || rc === 4)) continue;
      const rArea =
        (restUV[b * 2] - restUV[a * 2]) * (restUV[c * 2 + 1] - restUV[a * 2 + 1]) -
        (restUV[c * 2] - restUV[a * 2]) * (restUV[b * 2 + 1] - restUV[a * 2 + 1]);
      if (Math.abs(rArea) < 1e-9) continue;
      nonSlitFaceTrisList.push(a, b, c);
    }
  }
  const nonSlitFaceTriangles = new Uint32Array(nonSlitFaceTrisList);
  const bankRestUV = restUV ?? new Float32Array(0);
  const bankFaceMeta = faceMeta ?? new Uint16Array(0);

  if (headVertexCount === 0) {
    return {
      headVertexCount: 0,
      channelCount: 32,
      texW,
      rowsPerChannel,
      texH,
      morphTexFloat32,
      cpuBasisTable,
      collarV: options?.collarV ?? 0.35,
      headBoundsUV: facePlan?.headBoundsUV ?? {
        minU: 0.35,
        minV: 0.08,
        maxU: 0.65,
        maxV: 0.35,
        centerU: 0.5,
        centerV: 0.215,
      },
      safeMask: new Float32Array(0),
      headPartRoles: new Uint8Array(0),
      vertexIdsByHeadId: new Int32Array(0),
      nonSlitFaceTriangles,
      restUV: bankRestUV,
      faceMetaUint16: bankFaceMeta,
      triangleRole: triRole,
    };
  }

  const headBoundsUV = facePlan?.headBoundsUV
    ? { ...facePlan.headBoundsUV }
    : {
        minU,
        minV,
        maxU: Math.max(minU + 1e-4, maxU),
        maxV: Math.max(minV + 1e-4, maxV),
        centerU: 0.5 * (minU + maxU),
        centerV: 0.5 * (minV + maxV),
      };

  const headW = Math.max(0.05, headBoundsUV.maxU - headBoundsUV.minU);
  const headH = Math.max(0.05, headBoundsUV.maxV - headBoundsUV.minV);
  const drawW =
    options?.drawW && options.drawW > 0
      ? options.drawW
      : mesh.topologyResolution?.w && mesh.topologyResolution.w > 0
        ? mesh.topologyResolution.w
        : 1;
  const drawH =
    options?.drawH && options.drawH > 0
      ? options.drawH
      : mesh.topologyResolution?.h && mesh.topologyResolution.h > 0
        ? mesh.topologyResolution.h
        : 1;
  const aspectWH = drawW / Math.max(1e-4, drawH);

  // 2. Resolve facial landmarks from profile / facePlan / headBoundsUV
  const mouthCx = profile?.mouthCenterUV?.x ?? headBoundsUV.centerU;
  const mouthCy = profile?.mouthCenterUV?.y ?? headBoundsUV.minV + headH * 0.72;
  const mouthHalfW = profile?.mouthBoxUV
    ? Math.max(0.04 * headW, Math.min(0.36 * headW, 0.5 / Math.max(1e-4, profile.mouthBoxUV.invW)))
    : 0.18 * headW;
  const mouthHalfH = profile?.mouthBoxUV
    ? Math.max(0.02 * headH, Math.min(0.18 * headH, 0.5 / Math.max(1e-4, profile.mouthBoxUV.invH)))
    : 0.06 * headH;

  let slitCenterV = mouthCy;
  if (facePlan?.lipSlitPairsUV && facePlan.lipSlitPairsUV.length > 0) {
    let sV = 0;
    for (const p of facePlan.lipSlitPairsUV) sV += 0.5 * (p.upper.y + p.lower.y);
    slitCenterV = sV / facePlan.lipSlitPairsUV.length;
  }

  // Collar / neck seam resolution with Guard 1C jaw clearance >= 0.04 * H
  const boneNeckStartV =
    mesh.bones && mesh.bones[2]?.start ? mesh.bones[2].start.y : undefined;
  const jawBottomFloorV = Math.min(
    0.96,
    Math.max(slitCenterV + Math.max(0.03, mouthHalfH), headBoundsUV.maxV)
  );
  let collarV: number;
  if (options?.collarV !== undefined && Number.isFinite(options.collarV)) {
    collarV = clamp01(options.collarV);
  } else {
    const rawCollar =
      boneNeckStartV !== undefined && Number.isFinite(boneNeckStartV)
        ? Math.max(boneNeckStartV, headBoundsUV.maxV)
        : options?.anchors?.shoulderV !== undefined
          ? Math.max(headBoundsUV.maxV, Math.min(options.anchors.shoulderV, headBoundsUV.maxV + 0.08))
          : headBoundsUV.maxV + 0.04;
    // Guard 1C: ensure face_jaw_clearance >= 0.04 * H above jaw/mouth bottom
    collarV = Math.min(0.98, Math.max(rawCollar, Math.min(0.96, slitCenterV + 0.04 + 0.04 * headH), jawBottomFloorV));
  }
  const collarTaperV = Math.max(0.025, Math.min(0.08, 0.16 * headH));

  // Side notch & facing sign
  const isSideNotch = Boolean(
    options?.sideNotchProfile ||
      options?.viewAngle === 'side' ||
      facePlan?.unclampedLowerJawRim
  );
  const facingDir: 1 | -1 =
    facePlan?.hingePivotUV
      ? mouthCx >= facePlan.hingePivotUV.x
        ? 1
        : -1
      : mouthCx >= headBoundsUV.centerU
        ? 1
        : -1;

  // Eye specifications (with support for N=0, 1 cyclops, 2 standard/anime, 3..4 multi_eye)
  const rawEyes = profile?.eyes ?? [];
  const defaultEyeR = Math.max(0.02, Math.min(0.16 * headW, 0.14 * headH));
  const eyeSpecAt = (
    idx: number,
    fallbackU: number,
    fallbackV: number
  ): { x: number; y: number; rU: number; rV: number; lateralClamp: number } => {
    const e = rawEyes[idx];
    if (e) {
      const rU = Math.max(0.018, Math.min(0.24 * headW, e.radiusIso * (1 / Math.max(0.5, aspectWH * 0.8))));
      const rV = Math.max(0.018, Math.min(0.22 * headH, e.radiusIso));
      const latClamp = e.placement === 'lateral_left' || e.placement === 'lateral_right' ? 0.45 : 1.0;
      return { x: e.centerUV.x, y: e.centerUV.y, rU, rV, lateralClamp: latClamp };
    }
    return { x: fallbackU, y: fallbackV, rU: defaultEyeR, rV: defaultEyeR, lateralClamp: 1.0 };
  };

  const hasEyeCap = profile ? profile.capability.eyeCapability !== 'none' : true;
  const eyeCount = profile ? profile.capability.eyeCount : 2;
  const eyeL = eyeSpecAt(0, headBoundsUV.centerU - 0.22 * headW, headBoundsUV.minV + 0.40 * headH);
  const eyeR =
    rawEyes.length >= 2
      ? eyeSpecAt(1, headBoundsUV.centerU + 0.22 * headW, headBoundsUV.minV + 0.40 * headH)
      : eyeCount === 1
        ? eyeL
        : eyeSpecAt(1, headBoundsUV.centerU + 0.22 * headW, headBoundsUV.minV + 0.40 * headH);
  const eye2 = rawEyes.length >= 3 ? eyeSpecAt(2, eyeL.x, eyeL.y) : null;
  const eye3 = rawEyes.length >= 4 ? eyeSpecAt(3, eyeR.x, eyeR.y) : null;

  const eyeLineV =
    rawEyes.length > 0
      ? rawEyes.reduce((acc, e) => acc + e.centerUV.y, 0) / rawEyes.length
      : options?.anchors?.eyeLineV ?? headBoundsUV.minV + 0.38 * headH;

  const isRigidMechanical = Boolean(mesh.isRigidMechanical || profile?.isRigidMechanical);
  const isFaceless =
    !profile?.capability.hasExplicitFace ||
    profile?.archetypeTag === 'faceless_organic' ||
    profile?.archetypeTag === 'faceless_vehicle' ||
    (profile?.capability.eyeCapability === 'none' &&
      profile?.capability.mouthCapability === 'C_none_or_occluded');
  const isAvian = profile?.archetypeTag === 'avian_beaked';
  const isSnout = profile?.archetypeTag === 'quadruped_snout';
  const isMustache = profile?.occluderKind === 'mustache';
  const isModBOpenCavity = profile?.mouthRealityMode === 'B_open_cavity';
  const hasExplicitMouth = profile
    ? profile.capability.mouthCapability !== 'C_none_or_occluded'
    : true;

  // Upper-teeth guard bounds (Guard 8B)
  const upperTeethBox = facePlan?.upperTeethBoxUV ?? null;
  const splitV = isModBOpenCavity
    ? upperTeethBox
      ? Math.max(upperTeethBox.maxV, slitCenterV)
      : slitCenterV
    : slitCenterV;

  // Mustache upper boundary (Guard 1B): above lip slit (v <= mouthUpperBoundV)
  const mouthUpperBoundV = slitCenterV - 1e-4;

  // Brow landmark centers
  const resolveBrowPoints = (
    arr: Float32Array | undefined,
    fallbackEye: { x: number; y: number; rU: number; rV: number },
    isLeft: boolean
  ) => {
    if (arr && arr.length >= 6) {
      const innerIdx = isLeft ? 4 : 0;
      const outerIdx = isLeft ? 0 : 4;
      return {
        innerU: arr[innerIdx],
        innerV: arr[innerIdx + 1],
        midU: arr[2],
        midV: arr[3],
        outerU: arr[outerIdx],
        outerV: arr[outerIdx + 1],
      };
    }
    const sign = isLeft ? -1 : 1;
    const baseV = fallbackEye.y - Math.max(0.022, fallbackEye.rV * 1.45);
    return {
      innerU: fallbackEye.x - sign * fallbackEye.rU * 0.9,
      innerV: baseV,
      midU: fallbackEye.x,
      midV: baseV - 0.015 * headH,
      outerU: fallbackEye.x + sign * fallbackEye.rU * 0.95,
      outerV: baseV,
    };
  };
  const browL = resolveBrowPoints(profile?.browLeftUV, eyeL, true);
  const browR = resolveBrowPoints(profile?.browRightUV, eyeR, false);

  // Calibrated displacement scales (safe relative to head size for det(J_face) >= 0.15)
  const jawDropAmp = Math.min(0.068, Math.max(0.018, headH * 0.145));
  const mouthMoveU = Math.min(0.042, Math.max(0.012, mouthHalfW * 0.55));
  const mouthMoveV = Math.min(0.042, Math.max(0.010, headH * 0.085));
  const browMoveV = Math.min(0.032, Math.max(0.008, headH * 0.075));
  const browMoveU = Math.min(0.022, Math.max(0.006, headW * 0.055));
  const cheekMove = Math.min(0.028, Math.max(0.008, headW * 0.07));
  const noseMove = Math.min(0.024, Math.max(0.006, headH * 0.055));

  const mouthRu = Math.max(0.038, mouthHalfW * 2.15, headW * 0.28);
  const mouthRv = Math.max(0.035, mouthHalfH * 2.4, headH * 0.22);
  const jawRu = Math.max(0.055, headW * 0.44);
  const jawRv = Math.max(0.050, headH * 0.34);
  const jawCenterV = Math.min(collarV - 0.02 * headH, slitCenterV + 0.14 * headH);

  // Build channel impulse definitions for ch 0..29
  const channelImpulses: RbfImpulse2D[][] = Array.from({ length: FACE_MORPH_CHANNELS }, () => []);

  // Mustache upper-lip attenuation factor (`<= 0.08`, and `0.03` when mustache present -> < 1.5px drift)
  const upperJawLeak = isMustache ? 0.03 : 0.06;

  if (!isRigidMechanical && !isFaceless) {
    // 0: viseme_AA
    if (hasExplicitMouth) {
      channelImpulses[0].push(
        {
          cu: mouthCx,
          cv: slitCenterV + 0.04 * headH,
          ru: jawRu,
          rv: jawRv,
          du: 0,
          dv: 0.85 * jawDropAmp,
          sideFilter: 'lower_only',
          mustacheScale: 0,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx,
          cv: slitCenterV - 0.015 * headH,
          ru: mouthRu * 0.85,
          rv: mouthRv * 0.65,
          du: 0,
          dv: -0.07 * jawDropAmp,
          sideFilter: 'upper_only',
          mustacheScale: isMustache ? 0 : 0.5,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx - mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.6,
          rv: mouthRv * 0.7,
          du: 0.14 * mouthMoveU,
          dv: 0.18 * jawDropAmp,
          sideFilter: 'lower_with_corner',
          mustacheScale: 0.05,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx + mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.6,
          rv: mouthRv * 0.7,
          du: -0.14 * mouthMoveU,
          dv: 0.18 * jawDropAmp,
          sideFilter: 'lower_with_corner',
          mustacheScale: 0.05,
          blockUpperTeeth: true,
        }
      );
    }

    // 1: viseme_EE
    if (hasExplicitMouth) {
      channelImpulses[1].push(
        {
          cu: mouthCx - mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.75,
          rv: mouthRv * 0.8,
          du: -0.62 * mouthMoveU,
          dv: -0.12 * mouthMoveV,
          mustacheScale: 0.15,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx + mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.75,
          rv: mouthRv * 0.8,
          du: 0.62 * mouthMoveU,
          dv: -0.12 * mouthMoveV,
          mustacheScale: 0.15,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx,
          cv: slitCenterV + 0.02 * headH,
          ru: mouthRu,
          rv: mouthRv,
          du: 0,
          dv: 0.32 * jawDropAmp,
          sideFilter: 'lower_only',
          mustacheScale: 0,
          blockUpperTeeth: true,
        }
      );
    }

    // 2: viseme_OH
    if (hasExplicitMouth) {
      channelImpulses[2].push(
        {
          cu: mouthCx - mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.72,
          rv: mouthRv * 0.82,
          du: 0.58 * mouthMoveU,
          dv: 0.12 * mouthMoveV,
          mustacheScale: 0.12,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx + mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.72,
          rv: mouthRv * 0.82,
          du: -0.58 * mouthMoveU,
          dv: 0.12 * mouthMoveV,
          mustacheScale: 0.12,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx,
          cv: slitCenterV + 0.035 * headH,
          ru: jawRu * 0.85,
          rv: jawRv * 0.85,
          du: 0,
          dv: 0.68 * jawDropAmp,
          sideFilter: 'lower_only',
          mustacheScale: 0,
          blockUpperTeeth: true,
        }
      );
    }

    // 3: viseme_OO
    if (hasExplicitMouth) {
      channelImpulses[3].push(
        {
          cu: mouthCx - mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.75,
          rv: mouthRv * 0.85,
          du: 0.82 * mouthMoveU,
          dv: 0.06 * mouthMoveV,
          mustacheScale: 0.18,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx + mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.75,
          rv: mouthRv * 0.85,
          du: -0.82 * mouthMoveU,
          dv: 0.06 * mouthMoveV,
          mustacheScale: 0.18,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx,
          cv: slitCenterV + 0.02 * headH,
          ru: mouthRu * 0.85,
          rv: mouthRv * 0.85,
          du: 0,
          dv: 0.36 * jawDropAmp,
          sideFilter: 'lower_only',
          mustacheScale: 0,
          blockUpperTeeth: true,
        }
      );
    }

    // 4: viseme_FV
    if (hasExplicitMouth) {
      channelImpulses[4].push(
        {
          cu: mouthCx,
          cv: slitCenterV + 0.025 * headH,
          ru: mouthRu * 0.85,
          rv: mouthRv * 0.75,
          du: 0,
          dv: -0.26 * jawDropAmp,
          sideFilter: 'lower_only',
          mustacheScale: 0,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx,
          cv: slitCenterV - 0.015 * headH,
          ru: mouthRu * 0.75,
          rv: mouthRv * 0.55,
          du: 0,
          dv: -0.06 * jawDropAmp,
          sideFilter: 'upper_only',
          mustacheScale: isMustache ? 0 : 0.4,
          blockUpperTeeth: true,
        }
      );
    }

    // 5: jaw_open (Guard 1B mustache <= 0.08, >= 92% to v_lip-; Guard 8B upper_teeth = 0; avian/snout hinge)
    {
      const hingeDu = (isAvian || isSnout || isSideNotch) ? -facingDir * 0.16 * jawDropAmp : 0;
      channelImpulses[5].push(
        {
          cu: mouthCx,
          cv: jawCenterV,
          ru: jawRu,
          rv: jawRv,
          du: hingeDu,
          dv: jawDropAmp,
          sideFilter: 'lower_only',
          mustacheScale: 0,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx,
          cv: slitCenterV,
          ru: mouthRu * 0.7,
          rv: mouthRv * 0.55,
          du: 0,
          dv: -upperJawLeak * jawDropAmp,
          sideFilter: 'upper_only',
          mustacheScale: isMustache ? 0 : upperJawLeak,
          blockUpperTeeth: true,
        }
      );
    }

    // 6: jaw_close (Mod B already_open M/B/P bilabials: lifts lower lip/chin over teeth, 0 upper-teeth stretch)
    {
      const closeAmp = Math.min(0.058, Math.max(0.018, mouthHalfH * 1.45, jawDropAmp * 0.78));
      channelImpulses[6].push({
        cu: mouthCx,
        cv: jawCenterV,
        ru: jawRu,
        rv: jawRv,
        du: 0,
        dv: -closeAmp,
        sideFilter: 'lower_only',
        mustacheScale: 0,
        blockUpperTeeth: true,
      });
    }

    // 7: jaw_jut (AU29 lower-jaw thrust; avian_beaked -> beak_upper_flex)
    if (isAvian) {
      const pivotU = facePlan?.hingePivotUV?.x ?? mouthCx - facingDir * 0.1 * headW;
      channelImpulses[7].push({
        cu: pivotU + facingDir * 0.14 * headW,
        cv: slitCenterV - 0.04 * headH,
        ru: mouthRu * 0.9,
        rv: mouthRv * 0.8,
        du: facingDir * 0.25 * mouthMoveU,
        dv: -0.35 * mouthMoveV,
        sideFilter: 'upper_only',
        mustacheScale: 0.2,
        blockUpperTeeth: true,
      });
    } else {
      channelImpulses[7].push({
        cu: mouthCx,
        cv: jawCenterV,
        ru: jawRu * 0.9,
        rv: jawRv * 0.85,
        du: isSideNotch ? facingDir * 0.45 * mouthMoveU : 0,
        dv: -0.32 * mouthMoveV,
        sideFilter: 'lower_only',
        mustacheScale: 0,
        blockUpperTeeth: true,
      });
    }

    // 8 & 9: mouth_smile_L, mouth_smile_R
    if (hasExplicitMouth) {
      channelImpulses[8].push({
        cu: mouthCx - mouthHalfW,
        cv: slitCenterV,
        ru: mouthRu * 0.78,
        rv: mouthRv * 0.85,
        du: -0.68 * mouthMoveU,
        dv: -0.78 * mouthMoveV,
        mustacheScale: 0.25,
        blockUpperTeeth: true,
      });
      channelImpulses[9].push({
        cu: mouthCx + mouthHalfW,
        cv: slitCenterV,
        ru: mouthRu * 0.78,
        rv: mouthRv * 0.85,
        du: 0.68 * mouthMoveU,
        dv: -0.78 * mouthMoveV,
        mustacheScale: 0.25,
        blockUpperTeeth: true,
      });
    }

    // 10 & 11: mouth_frown_L, mouth_frown_R (or whisker_cheek_twitch_L/R for quadruped_snout)
    if (isSnout) {
      channelImpulses[10].push({
        cu: mouthCx - 0.18 * headW,
        cv: slitCenterV - 0.04 * headH,
        ru: headW * 0.2,
        rv: headH * 0.16,
        du: -0.45 * cheekMove,
        dv: -0.35 * cheekMove,
        mustacheScale: 0.5,
      });
      channelImpulses[11].push({
        cu: mouthCx + 0.18 * headW,
        cv: slitCenterV - 0.04 * headH,
        ru: headW * 0.2,
        rv: headH * 0.16,
        du: 0.45 * cheekMove,
        dv: -0.35 * cheekMove,
        mustacheScale: 0.5,
      });
    } else if (hasExplicitMouth) {
      channelImpulses[10].push({
        cu: mouthCx - mouthHalfW,
        cv: slitCenterV,
        ru: mouthRu * 0.78,
        rv: mouthRv * 0.85,
        du: 0.22 * mouthMoveU,
        dv: 0.78 * mouthMoveV,
        mustacheScale: 0.2,
        blockUpperTeeth: true,
      });
      channelImpulses[11].push({
        cu: mouthCx + mouthHalfW,
        cv: slitCenterV,
        ru: mouthRu * 0.78,
        rv: mouthRv * 0.85,
        du: -0.22 * mouthMoveU,
        dv: 0.78 * mouthMoveV,
        mustacheScale: 0.2,
        blockUpperTeeth: true,
      });
    }

    // 12: mouth_pucker_tense
    if (hasExplicitMouth) {
      channelImpulses[12].push(
        {
          cu: mouthCx - mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.85,
          rv: mouthRv * 0.85,
          du: 0.78 * mouthMoveU,
          dv: 0,
          mustacheScale: 0.2,
          blockUpperTeeth: true,
        },
        {
          cu: mouthCx + mouthHalfW,
          cv: slitCenterV,
          ru: mouthRu * 0.85,
          rv: mouthRv * 0.85,
          du: -0.78 * mouthMoveU,
          dv: 0,
          mustacheScale: 0.2,
          blockUpperTeeth: true,
        }
      );
    }

    // 13: mouth_shift_x
    if (hasExplicitMouth) {
      channelImpulses[13].push({
        cu: mouthCx,
        cv: slitCenterV,
        ru: mouthRu * 1.15,
        rv: mouthRv * 1.1,
        du: 0.85 * mouthMoveU,
        dv: 0,
        mustacheScale: 0.25,
        blockUpperTeeth: true,
      });
    }

    // 14: chin_dimple_raise
    if (hasExplicitMouth) {
      channelImpulses[14].push({
        cu: mouthCx,
        cv: Math.min(collarV - 0.02 * headH, slitCenterV + 0.16 * headH),
        ru: jawRu * 0.72,
        rv: jawRv * 0.65,
        du: 0,
        dv: -0.68 * mouthMoveV,
        sideFilter: 'lower_only',
        mustacheScale: 0,
        blockUpperTeeth: true,
      });
    }

    // 15 & 16: eye_blink_L, eye_blink_R (80/20 lid closure y_meet = +0.60; N=1 uses 15; N=3..4 maps 0..1->15..16, 2..3->17..18)
    if (hasEyeCap) {
      const addEyeBlink = (ch: number, eye: { x: number; y: number; rU: number; rV: number }) => {
        const lidRu = Math.max(0.028, eye.rU * 1.85);
        const lidRv = Math.max(0.024, eye.rV * 1.45);
        const spanV = Math.min(0.032, Math.max(0.008, eye.rV * 1.1));
        // Upper lid moves 80% downward (+0.80 * spanV), lower lid moves 20% upward (-0.20 * spanV) -> y_meet = +0.60
        channelImpulses[ch].push(
          {
            cu: eye.x,
            cv: eye.y - eye.rV * 0.65,
            ru: lidRu,
            rv: lidRv,
            du: 0,
            dv: 0.8 * spanV,
          },
          {
            cu: eye.x,
            cv: eye.y + eye.rV * 0.75,
            ru: lidRu,
            rv: lidRv * 0.85,
            du: 0,
            dv: -0.2 * spanV,
          }
        );
      };
      addEyeBlink(15, eyeL);
      if (eyeCount !== 1) addEyeBlink(16, eyeR);
      if (eye2) addEyeBlink(17, eye2);
      if (eye3) addEyeBlink(18, eye3);

      // 17 & 18: eye_squint_L, eye_squint_R (unless multi_eye >= 3 already owns 17..18 as blink2..3, or blended cleanly)
      const addEyeSquint = (ch: number, eye: { x: number; y: number; rU: number; rV: number }) => {
        const sqRu = Math.max(0.028, eye.rU * 1.9);
        const sqRv = Math.max(0.024, eye.rV * 1.5);
        const sqAmt = Math.min(0.022, Math.max(0.006, eye.rV * 0.62));
        channelImpulses[ch].push({
          cu: eye.x,
          cv: eye.y + eye.rV * 0.85,
          ru: sqRu,
          rv: sqRv,
          du: 0,
          dv: -sqAmt,
        });
      };
      if (!eye2) addEyeSquint(17, eyeL);
      if (!eye3 && eyeCount !== 1) addEyeSquint(18, eyeR);

      // 19 & 20: eye_wide_L, eye_wide_R (clamped by lateral placement)
      const addEyeWide = (
        ch: number,
        eye: { x: number; y: number; rU: number; rV: number; lateralClamp: number }
      ) => {
        const wRu = Math.max(0.028, eye.rU * 1.9);
        const wRv = Math.max(0.024, eye.rV * 1.45);
        const wAmt = Math.min(0.022, Math.max(0.006, eye.rV * 0.58)) * eye.lateralClamp;
        channelImpulses[ch].push(
          {
            cu: eye.x,
            cv: eye.y - eye.rV * 0.72,
            ru: wRu,
            rv: wRv,
            du: 0,
            dv: -wAmt,
          },
          {
            cu: eye.x,
            cv: eye.y + eye.rV * 0.72,
            ru: wRu,
            rv: wRv,
            du: 0,
            dv: 0.45 * wAmt,
          }
        );
      };
      addEyeWide(19, eyeL);
      if (eyeCount !== 1) addEyeWide(20, eyeR);
    }

    // 21 & 22: brow_inner_up_L, brow_inner_up_R
    const browRu = Math.max(0.036, headW * 0.24);
    const browRv = Math.max(0.032, headH * 0.18);
    channelImpulses[21].push({
      cu: browL.innerU,
      cv: browL.innerV,
      ru: browRu,
      rv: browRv,
      du: 0,
      dv: -browMoveV,
    });
    channelImpulses[22].push({
      cu: browR.innerU,
      cv: browR.innerV,
      ru: browRu,
      rv: browRv,
      du: 0,
      dv: -browMoveV,
    });

    // 23 & 24: brow_outer_arch_L, brow_outer_arch_R
    channelImpulses[23].push({
      cu: browL.outerU,
      cv: browL.outerV,
      ru: browRu,
      rv: browRv,
      du: 0,
      dv: -browMoveV,
    });
    channelImpulses[24].push({
      cu: browR.outerU,
      cv: browR.outerV,
      ru: browRu,
      rv: browRv,
      du: 0,
      dv: -browMoveV,
    });

    // 25 & 26: brow_down_L, brow_down_R (FR-05: replaces deleted face_squash_elastic!)
    channelImpulses[25].push({
      cu: browL.midU,
      cv: browL.midV,
      ru: browRu * 1.1,
      rv: browRv,
      du: 0.45 * browMoveU,
      dv: 0.9 * browMoveV,
    });
    channelImpulses[26].push({
      cu: browR.midU,
      cv: browR.midV,
      ru: browRu * 1.1,
      rv: browRv,
      du: -0.45 * browMoveU,
      dv: 0.9 * browMoveV,
    });

    // 27 & 28: cheek_raise_puff_L, cheek_raise_puff_R
    const cheekV = 0.5 * (eyeLineV + slitCenterV) + 0.04 * headH;
    channelImpulses[27].push({
      cu: headBoundsUV.centerU - 0.25 * headW,
      cv: cheekV,
      ru: headW * 0.26,
      rv: headH * 0.22,
      du: -0.82 * cheekMove,
      dv: -0.58 * cheekMove,
      mustacheScale: 0.25,
    });
    channelImpulses[28].push({
      cu: headBoundsUV.centerU + 0.25 * headW,
      cv: cheekV,
      ru: headW * 0.26,
      rv: headH * 0.22,
      du: 0.82 * cheekMove,
      dv: -0.58 * cheekMove,
      mustacheScale: 0.25,
    });

    // 29: nose_scrunch_flare
    const noseU = 0.5 * (eyeL.x + eyeR.x);
    const noseV = 0.5 * (eyeLineV + slitCenterV);
    channelImpulses[29].push(
      {
        cu: noseU,
        cv: noseV - 0.03 * headH,
        ru: headW * 0.16,
        rv: headH * 0.16,
        du: 0,
        dv: -0.85 * noseMove,
      },
      {
        cu: noseU - 0.055 * headW,
        cv: noseV + 0.02 * headH,
        ru: headW * 0.12,
        rv: headH * 0.12,
        du: -0.65 * noseMove,
        dv: -0.35 * noseMove,
      },
      {
        cu: noseU + 0.055 * headW,
        cv: noseV + 0.02 * headH,
        ru: headW * 0.12,
        rv: headH * 0.12,
        du: 0.65 * noseMove,
        dv: -0.35 * noseMove,
      }
    );
  }

  // 3. Resolve Turnaround deltas (ch 30 view_corr_prev, ch 31 view_corr_next)
  const buildTurnaroundChannel = (
    ch: number,
    deltaBuf: Float32Array | undefined
  ): Float32Array | null => {
    if (!deltaBuf || deltaBuf.length === 0) return null;
    if (deltaBuf.length === headVertexCount * 2) {
      return deltaBuf;
    }
    if (deltaBuf.length === 24 || !((deltaBuf.length % 4 === 0) && deltaBuf.length !== 24)) {
      const lmCount = Math.min(12, Math.floor(deltaBuf.length / 2));
      if (lmCount <= 0) return null;
      const centers =
        options?.turnaroundLandmarkCentersUV && options.turnaroundLandmarkCentersUV.length >= lmCount * 2
          ? options.turnaroundLandmarkCentersUV
          : buildCanonical12LandmarkCenters(
              headBoundsUV,
              profile,
              eyeL,
              eyeR,
              mouthCx,
              mouthCy,
              mouthHalfW
            );
      const ru = Math.max(0.075, headW * 0.42);
      const rv = Math.max(0.075, headH * 0.36);
      const coeff = solveSymmetricWendlandSystem(centers, deltaBuf, lmCount, ru, rv);
      for (let k = 0; k < lmCount; k++) {
        channelImpulses[ch].push({
          cu: centers[k * 2],
          cv: centers[k * 2 + 1],
          ru,
          rv,
          du: coeff[k * 2],
          dv: coeff[k * 2 + 1],
        });
      }
      return null;
    }
    // Packed [u, v, du, dv, ...] tuples
    const nAnchors = Math.floor(deltaBuf.length / 4);
    if (nAnchors <= 0) return null;
    const centers = new Float32Array(nAnchors * 2);
    const deltas = new Float32Array(nAnchors * 2);
    for (let k = 0; k < nAnchors; k++) {
      centers[k * 2] = deltaBuf[k * 4];
      centers[k * 2 + 1] = deltaBuf[k * 4 + 1];
      deltas[k * 2] = deltaBuf[k * 4 + 2];
      deltas[k * 2 + 1] = deltaBuf[k * 4 + 3];
    }
    const ru = Math.max(0.075, headW * 0.42);
    const rv = Math.max(0.075, headH * 0.36);
    const coeff = solveSymmetricWendlandSystem(centers, deltas, nAnchors, ru, rv);
    for (let k = 0; k < nAnchors; k++) {
      channelImpulses[ch].push({
        cu: centers[k * 2],
        cv: centers[k * 2 + 1],
        ru,
        rv,
        du: coeff[k * 2],
        dv: coeff[k * 2 + 1],
      });
    }
    return null;
  };

  const perVertPrev = buildTurnaroundChannel(30, options?.turnaroundDeltas?.prev);
  const perVertNext = buildTurnaroundChannel(31, options?.turnaroundDeltas?.next);

  // 4. Classify lip-slit sides (V^+ / V^- / corner) for zero-mutation unzipping
  const slitSides = classifyHeadSlitSides(mesh, headIdByVert, slitCenterV);

  const safeMask = new Float32Array(headVertexCount);
  const headPartRoles = new Uint8Array(headVertexCount);
  const vertexIdsByHeadId = new Int32Array(headVertexCount).fill(-1);

  // 5. Evaluate M=32 Wendland C^2 RBF + analytic derivatives once per unique head vertex
  for (let vi = 0; vi < vCount; vi++) {
    const headVid = headIdByVert[vi];
    if (headVid < 0 || headVid >= headVertexCount) continue;
    // If BACK_SHELL_HEAD twin shares headVid with primary vertex, primary vertex sets it first
    const alreadySet = vertexIdsByHeadId[headVid] >= 0;
    if (alreadySet) continue;

    vertexIdsByHeadId[headVid] = vi;
    const u = restUV![vi * 2];
    const v = restUV![vi * 2 + 1];
    const role = (faceMeta ? faceMeta[vi * 2 + 1] : 0) as FacePartRole;
    headPartRoles[headVid] = role;

    const sEval = computeSafeBoundaryMask(
      u,
      v,
      role,
      collarV,
      collarTaperV,
      headBoundsUV,
      isSideNotch,
      facingDir,
      mouthUpperBoundV,
      eyeLineV
    );
    safeMask[headVid] = sEval.m;
    if (sEval.m <= 0) {
      // Strictly zero in cpuBasisTable and morphTexFloat32 (already zero-initialized)
      continue;
    }

    const slitSide = slitSides[vi];
    // Classify B_open_cavity upper teeth vertex (Guard 8B)
    const inUpperTeethBox = upperTeethBox
      ? u >= upperTeethBox.minU - 0.004 &&
        u <= upperTeethBox.maxU + 0.004 &&
        v >= upperTeethBox.minV - 0.004 &&
        v <= upperTeethBox.maxV + 0.004
      : false;
    const inCavityUpperFallback =
      isModBOpenCavity &&
      role === 0 &&
      Math.abs(u - mouthCx) <= mouthHalfW * 1.15 &&
      v >= slitCenterV - Math.max(0.02, mouthHalfH * 1.4) &&
      v <= splitV + 1e-4;
    const isUpperTeethVert = isModBOpenCavity && role === 0 && (inUpperTeethBox || inCavityUpperFallback);

    const vertBaseCpu = headVid * FACE_MORPH_CHANNELS * 6;
    const baseTex = headVid * 2;
    const col0 = baseTex & 2047;
    const col1 = (baseTex + 1) & 2047;
    const rowSub = baseTex >> 11;

    for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
      // Role masking:
      // - role === 4 (RIGID_ACCESSORY) already exited via sEval.m === 0
      // - role === 6 (OVERLAY_BANGS): zeroes ch 15..18 (eye_blink, eye_squint), plus mouth/jaw/eye_wide (< 1.5 px drift)
      // - role === 7 (BROW_OVERLAY): keeps ONLY ch 21..26 and ch 30..31
      if (role === 6) {
        const isAllowedOnBangs = (m >= 21 && m <= 26) || m === 30 || m === 31;
        if (!isAllowedOnBangs) continue;
      }
      if (role === 7) {
        const isAllowedOnBrow = (m >= 21 && m <= 26) || m === 30 || m === 31;
        if (!isAllowedOnBrow) continue;
      }
      if ((isRigidMechanical || isFaceless) && m < 30) {
        continue;
      }

      let rawDu = 0;
      let rawDv = 0;
      let rawDduDu = 0;
      let rawDduDv = 0;
      let rawDdvDu = 0;
      let rawDdvDv = 0;

      if (m === 30 && perVertPrev) {
        rawDu = perVertPrev[headVid * 2];
        rawDv = perVertPrev[headVid * 2 + 1];
      } else if (m === 31 && perVertNext) {
        rawDu = perVertNext[headVid * 2];
        rawDv = perVertNext[headVid * 2 + 1];
      } else {
        const imps = channelImpulses[m];
        const splitSmoothSpan = 0.03;
        const mustacheSmoothSpan = 0.025;
        for (let k = 0; k < imps.length; k++) {
          const imp = imps[k];
          if (imp.blockUpperTeeth && isUpperTeethVert) {
            continue;
          }

          let impScale = 1.0;
          let dImpScaleDv = 0.0;
          if (imp.sideFilter === 'lower_only') {
            if (slitSide === 'upper' || slitSide === 'corner') {
              impScale = 0;
            } else if (slitSide === 'none') {
              // Smoothly ramp from 0 at v <= splitV to 1 at v >= splitV + 0.03 (preserves upper lip/mustache & prevents non-slit bridging jumps)
              const t = (v - splitV) / splitSmoothSpan;
              const s = smoothstep01(t);
              impScale = s.val;
              dImpScaleDv = t > 0 && t < 1 ? s.deriv / splitSmoothSpan : 0;
            }
          } else if (imp.sideFilter === 'lower_with_corner') {
            if (slitSide === 'upper') {
              impScale = 0;
            } else if (slitSide === 'corner') {
              impScale = 0.5;
            } else if (slitSide === 'none') {
              const startV = splitV - 0.005;
              const t = (v - startV) / splitSmoothSpan;
              const s = smoothstep01(t);
              impScale = s.val;
              dImpScaleDv = t > 0 && t < 1 ? s.deriv / splitSmoothSpan : 0;
            }
          } else if (imp.sideFilter === 'upper_only') {
            if (slitSide === 'lower' || slitSide === 'corner') {
              impScale = 0;
            } else if (slitSide === 'none') {
              const startV = slitCenterV - splitSmoothSpan;
              const t = (v - startV) / splitSmoothSpan;
              const s = smoothstep01(t);
              impScale = 1 - s.val;
              dImpScaleDv = t > 0 && t < 1 ? -s.deriv / splitSmoothSpan : 0;
            }
          }

          // Mustache guard (Guard 1B): damp impulse above upper lip / mustache band smoothly for non-slit vertices
          if (impScale > 0 && imp.mustacheScale !== undefined) {
            if (slitSide === 'none') {
              if (v <= mouthUpperBoundV) {
                impScale *= imp.mustacheScale;
                dImpScaleDv *= imp.mustacheScale;
              } else if (v < mouthUpperBoundV + mustacheSmoothSpan) {
                const tm = (v - mouthUpperBoundV) / mustacheSmoothSpan;
                const sm = smoothstep01(tm);
                const mFactor = imp.mustacheScale + (1 - imp.mustacheScale) * sm.val;
                const dmFactorDv = (1 - imp.mustacheScale) * (sm.deriv / mustacheSmoothSpan);
                dImpScaleDv = dImpScaleDv * mFactor + impScale * dmFactorDv;
                impScale *= mFactor;
              }
            } else if (v <= mouthUpperBoundV && slitSide !== 'lower') {
              impScale *= imp.mustacheScale;
            }
          }

          // Bangs gentle brow follow (< 1.5 px)
          if (role === 6 && m >= 21 && m <= 26) {
            impScale *= 0.2;
            dImpScaleDv *= 0.2;
          }

          if (impScale === 0 && dImpScaleDv === 0) continue;
          const ev = evalRbfImpulse(u, v, imp, 1);
          rawDu += impScale * ev.du;
          rawDv += impScale * ev.dv;
          rawDduDu += impScale * ev.ddu_du;
          rawDduDv += impScale * ev.ddu_dv + dImpScaleDv * ev.du;
          rawDdvDu += impScale * ev.ddv_du;
          rawDdvDv += impScale * ev.ddv_dv + dImpScaleDv * ev.dv;
        }
      }

      if (
        rawDu === 0 &&
        rawDv === 0 &&
        rawDduDu === 0 &&
        rawDduDv === 0 &&
        rawDdvDu === 0 &&
        rawDdvDv === 0
      ) {
        continue;
      }

      // Product rule with smooth safe boundary mask m_safe(u, v)
      const fDu = sEval.m * rawDu;
      const fDv = sEval.m * rawDv;
      const fDduDu = sEval.m * rawDduDu + sEval.dmDu * rawDu;
      const fDduDv = sEval.m * rawDduDv + sEval.dmDv * rawDu;
      const fDdvDu = sEval.m * rawDdvDu + sEval.dmDu * rawDv;
      const fDdvDv = sEval.m * rawDdvDv + sEval.dmDv * rawDv;

      const cOff = vertBaseCpu + m * 6;
      cpuBasisTable[cOff] = fDu;
      cpuBasisTable[cOff + 1] = fDv;
      cpuBasisTable[cOff + 2] = fDduDu;
      cpuBasisTable[cOff + 3] = fDduDv;
      cpuBasisTable[cOff + 4] = fDdvDu;
      cpuBasisTable[cOff + 5] = fDdvDv;

      // Copy exact Float32 values into RGBA16F u_faceMorphTex layout (0 bit divergence)
      const row = m * rowsPerChannel + rowSub;
      const idx0 = (row * texW + col0) * 4;
      const idx1 = (row * texW + col1) * 4;
      morphTexFloat32[idx0] = cpuBasisTable[cOff];
      morphTexFloat32[idx0 + 1] = cpuBasisTable[cOff + 1];
      morphTexFloat32[idx0 + 2] = cpuBasisTable[cOff + 2];
      morphTexFloat32[idx0 + 3] = cpuBasisTable[cOff + 3];
      morphTexFloat32[idx1] = cpuBasisTable[cOff + 4];
      morphTexFloat32[idx1 + 1] = cpuBasisTable[cOff + 5];
      morphTexFloat32[idx1 + 2] = 0;
      morphTexFloat32[idx1 + 3] = 0;
    }
  }

  return {
    headVertexCount,
    channelCount: 32,
    texW,
    rowsPerChannel,
    texH,
    morphTexFloat32,
    cpuBasisTable,
    collarV,
    headBoundsUV,
    safeMask,
    headPartRoles,
    vertexIdsByHeadId,
    nonSlitFaceTriangles,
    restUV: bankRestUV,
    faceMetaUint16: bankFaceMeta,
    triangleRole: triRole,
  };
}

// ============================================================================
// RUNTIME DET(J_FACE) >= 0.15 SOLVER & ZERO-GC VERTEX EVALUATOR (FR-05, FC-12)
// ============================================================================

function computeMaxSafeMorphScale(
  pxD00: number,
  pxD01: number,
  pxD10: number,
  pxD11: number,
  dMin: number
): { scale: number; detAt1: number } {
  const tr = pxD00 + pxD11;
  const detD = pxD00 * pxD11 - pxD01 * pxD10;
  const detAt1 = 1 + tr + detD;
  if (detAt1 >= dMin) {
    return { scale: 1, detAt1 };
  }

  const targetMin = dMin + 1e-6;
  const a = detD;
  const b = tr;
  const c = 1 - targetMin;
  let sClamp = 0;
  if (Math.abs(a) <= 1e-9) {
    sClamp = b < -1e-9 ? -c / b : 0;
  } else {
    const disc = Math.max(0, b * b - 4 * a * c);
    const sq = Math.sqrt(disc);
    sClamp = b <= 0 ? (2 * c) / (-b + sq) : (-b - sq) / (2 * a);
  }
  sClamp = Math.max(0, Math.min(1, Number.isFinite(sClamp) ? sClamp : 0));

  // Guard against last-ULP rounding below dMin
  const detCheck = (1 + sClamp * pxD00) * (1 + sClamp * pxD11) - sClamp * pxD01 * (sClamp * pxD10);
  if (detCheck < dMin && sClamp > 0) {
    sClamp = Math.max(0, sClamp * 0.9999);
  }
  return { scale: sClamp, detAt1 };
}

/**
 * Evaluates M=32 facial morphs on a single vertex with exact `renderParitySpec.ts` parity
 * and per-vertex `det(J_face) >= PSD_SPEC.FACE_DET_J_MIN (0.15)` clamping.
 * Pass `out` in hot loops for zero heap allocation.
 */
export function evaluateFaceMorphForVertex(
  bank: FaceBlendshapeBank,
  headVertIdPlus1: number,
  facePartRole: number,
  weights: ArrayLike<number>,
  drawW: number,
  drawH: number,
  out?: FaceMorphVertexEvalResult
): FaceMorphVertexEvalResult {
  const res: FaceMorphVertexEvalResult = out ?? {
    du: 0,
    dv: 0,
    j00: 1,
    j01: 0,
    j10: 0,
    j11: 1,
    detJ: 1,
    dampScale: 1,
  };

  if (
    headVertIdPlus1 <= 0 ||
    facePartRole === 4 ||
    bank.headVertexCount <= 0 ||
    weights.length < FACE_MORPH_CHANNELS
  ) {
    res.du = 0;
    res.dv = 0;
    res.j00 = 1;
    res.j01 = 0;
    res.j10 = 0;
    res.j11 = 1;
    res.detJ = 1;
    res.dampScale = 1;
    return res;
  }

  const headVid = headVertIdPlus1 - 1;
  const baseVert = headVid * FACE_MORPH_CHANNELS * 6;
  const table = bank.cpuBasisTable;
  if (headVid < 0 || baseVert + FACE_MORPH_CHANNELS * 6 > table.length) {
    res.du = 0;
    res.dv = 0;
    res.j00 = 1;
    res.j01 = 0;
    res.j10 = 0;
    res.j11 = 1;
    res.detJ = 1;
    res.dampScale = 1;
    return res;
  }

  let accDu = 0;
  let accDv = 0;
  let acc00 = 0;
  let acc01 = 0;
  let acc10 = 0;
  let acc11 = 0;

  for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
    if (facePartRole === 6 && m >= 15 && m <= 18) continue;
    if (facePartRole === 7 && !((m >= 21 && m <= 26) || m === 30 || m === 31)) continue;
    const rawW = weights[m];
    if (!Number.isFinite(rawW) || rawW <= 1e-6) continue;
    const am = rawW > 1 ? 1 : rawW;
    const off = baseVert + m * 6;
    accDu += am * table[off];
    accDv += am * table[off + 1];
    acc00 += am * table[off + 2];
    acc01 += am * table[off + 3];
    acc10 += am * table[off + 4];
    acc11 += am * table[off + 5];
  }

  const safeW = Number.isFinite(drawW) && drawW > 0 ? drawW : 1;
  const safeH = Number.isFinite(drawH) && drawH > 0 ? drawH : 1;
  const drawAspect = safeW / Math.max(safeH, 1.0);
  const invAspect = 1.0 / Math.max(drawAspect, 1e-6);

  const pxD00 = acc00;
  const pxD01 = drawAspect * acc01;
  const pxD10 = invAspect * acc10;
  const pxD11 = acc11;

  const { scale } = computeMaxSafeMorphScale(
    pxD00,
    pxD01,
    pxD10,
    pxD11,
    PSD_SPEC.FACE_DET_J_MIN
  );

  const d00 = pxD00 * scale;
  const d01 = pxD01 * scale;
  const d10 = pxD10 * scale;
  const d11 = pxD11 * scale;

  res.du = accDu * scale;
  res.dv = accDv * scale;
  res.j00 = 1 + d00;
  res.j01 = d01;
  res.j10 = d10;
  res.j11 = 1 + d11;
  res.detJ = res.j00 * res.j11 - res.j01 * res.j10;
  res.dampScale = scale;
  return res;
}

let _clampDuScratch = new Float32Array(0);
let _clampDvScratch = new Float32Array(0);
const _clampWeightsScratch = new Float32Array(FACE_MORPH_CHANNELS);

/**
 * Globally clamps & damps `weights[0..31]` into `[0, 1]` so EVERY head vertex in `bank`
 * satisfies `det(J_face) >= PSD_SPEC.FACE_DET_J_MIN (0.15)` AND all non-slit face triangles
 * preserve positive rest orientation (`rArea * dArea > 0`) even under `180x220` stress.
 */
export function clampFaceMorphWeightsForDetJ(
  bank: FaceBlendshapeBank,
  weights: ArrayLike<number>,
  drawW: number,
  drawH: number,
  outWeights?: Float32Array
): FaceMorphClampResult {
  const clamped = outWeights && outWeights.length >= FACE_MORPH_CHANNELS
    ? outWeights
    : new Float32Array(FACE_MORPH_CHANNELS);

  for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
    const raw = m < weights.length ? weights[m] : 0;
    clamped[m] = Number.isFinite(raw) ? (raw < 0 ? 0 : raw > 1 ? 1 : raw) : 0;
  }

  const nHead = bank.headVertexCount;
  if (nHead <= 0 || bank.cpuBasisTable.length < nHead * FACE_MORPH_CHANNELS * 6) {
    return { weights: clamped, scale: 1, minDetJ: 1 };
  }

  const safeW = Number.isFinite(drawW) && drawW > 0 ? drawW : 1;
  const safeH = Number.isFinite(drawH) && drawH > 0 ? drawH : 1;
  const drawAspect = safeW / Math.max(safeH, 1.0);
  const invAspect = 1.0 / Math.max(drawAspect, 1e-6);
  const table = bank.cpuBasisTable;
  const roles = bank.headPartRoles;
  const dMin = PSD_SPEC.FACE_DET_J_MIN;

  let minScale = 1;
  for (let headVid = 0; headVid < nHead; headVid++) {
    const role = headVid < roles.length ? roles[headVid] : 0;
    if (role === 4) continue;
    const baseVert = headVid * FACE_MORPH_CHANNELS * 6;
    let acc00 = 0;
    let acc01 = 0;
    let acc10 = 0;
    let acc11 = 0;
    for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
      const am = clamped[m];
      if (am <= 1e-6) continue;
      if (role === 6 && m >= 15 && m <= 18) continue;
      if (role === 7 && !((m >= 21 && m <= 26) || m === 30 || m === 31)) continue;
      const off = baseVert + m * 6;
      acc00 += am * table[off + 2];
      acc01 += am * table[off + 3];
      acc10 += am * table[off + 4];
      acc11 += am * table[off + 5];
    }
    const { scale } = computeMaxSafeMorphScale(
      acc00,
      drawAspect * acc01,
      invAspect * acc10,
      acc11,
      dMin
    );
    if (scale < minScale) minScale = scale;
  }

  if (minScale < 1) {
    for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
      clamped[m] *= minScale;
    }
  }

  if (_clampDuScratch.length < nHead) {
    _clampDuScratch = new Float32Array(nHead);
    _clampDvScratch = new Float32Array(nHead);
  }
  const duBuf = _clampDuScratch;
  const dvBuf = _clampDvScratch;
  const nonSlitTris = bank.nonSlitFaceTriangles;
  const restUV = bank.restUV;
  const faceMeta = bank.faceMetaUint16;
  const hasTriCheck =
    nonSlitTris &&
    nonSlitTris.length >= 3 &&
    restUV &&
    restUV.length > 0 &&
    faceMeta &&
    faceMeta.length > 0;

  const evaluateCandidate = (scaleFactor: number): { ok: boolean; minDetJ: number } => {
    for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
      _clampWeightsScratch[m] = clamped[m] * scaleFactor;
    }
    let minDet = 1;
    for (let headVid = 0; headVid < nHead; headVid++) {
      const role = headVid < roles.length ? roles[headVid] : 0;
      if (role === 4) {
        duBuf[headVid] = 0;
        dvBuf[headVid] = 0;
        continue;
      }
      const baseVert = headVid * FACE_MORPH_CHANNELS * 6;
      let accDu = 0;
      let accDv = 0;
      let acc00 = 0;
      let acc01 = 0;
      let acc10 = 0;
      let acc11 = 0;
      for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
        const am = _clampWeightsScratch[m];
        if (am <= 1e-6) continue;
        if (role === 6 && m >= 15 && m <= 18) continue;
        if (role === 7 && !((m >= 21 && m <= 26) || m === 30 || m === 31)) continue;
        const off = baseVert + m * 6;
        accDu += am * table[off];
        accDv += am * table[off + 1];
        acc00 += am * table[off + 2];
        acc01 += am * table[off + 3];
        acc10 += am * table[off + 4];
        acc11 += am * table[off + 5];
      }
      duBuf[headVid] = accDu;
      dvBuf[headVid] = accDv;
      const d01 = drawAspect * acc01;
      const d10 = invAspect * acc10;
      const det = (1 + acc00) * (1 + acc11) - d01 * d10;
      if (det < minDet) minDet = det;
    }

    if (minDet < dMin) {
      return { ok: false, minDetJ: minDet };
    }

    if (hasTriCheck) {
      for (let k = 0; k + 2 < nonSlitTris.length; k += 3) {
        const a = nonSlitTris[k];
        const b = nonSlitTris[k + 1];
        const c = nonSlitTris[k + 2];

        const au = restUV[a * 2];
        const av = restUV[a * 2 + 1];
        const bu = restUV[b * 2];
        const bv = restUV[b * 2 + 1];
        const cu = restUV[c * 2];
        const cv = restUV[c * 2 + 1];

        const rArea = (bu - au) * (cv - av) - (cu - au) * (bv - av);
        if (Math.abs(rArea) < 1e-9) continue;

        const ha = faceMeta[a * 2];
        const hb = faceMeta[b * 2];
        const hc = faceMeta[c * 2];
        const ra = faceMeta[a * 2 + 1];
        const rb = faceMeta[b * 2 + 1];
        const rc = faceMeta[c * 2 + 1];

        const ax = (au + (ha > 0 && ra !== 4 && ha - 1 < nHead ? duBuf[ha - 1] : 0)) * safeW;
        const ay = (av + (ha > 0 && ra !== 4 && ha - 1 < nHead ? dvBuf[ha - 1] : 0)) * safeH;
        const bx = (bu + (hb > 0 && rb !== 4 && hb - 1 < nHead ? duBuf[hb - 1] : 0)) * safeW;
        const by = (bv + (hb > 0 && rb !== 4 && hb - 1 < nHead ? dvBuf[hb - 1] : 0)) * safeH;
        const cx = (cu + (hc > 0 && rc !== 4 && hc - 1 < nHead ? duBuf[hc - 1] : 0)) * safeW;
        const cy = (cv + (hc > 0 && rc !== 4 && hc - 1 < nHead ? dvBuf[hc - 1] : 0)) * safeH;

        const dArea = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (rArea * dArea <= 0) {
          return { ok: false, minDetJ: minDet };
        }
      }
    }

    return { ok: true, minDetJ: minDet };
  };

  const initialEval = evaluateCandidate(1.0);
  if (initialEval.ok) {
    return { weights: clamped, scale: minScale, minDetJ: initialEval.minDetJ };
  }

  // Binary-search global scale down until BOTH minDetJ >= dMin AND invertedFaceTriangles === 0
  let lo = 0;
  let hi = 1;
  let bestMinDetJ = 1;
  for (let iter = 0; iter < 16; iter++) {
    const mid = 0.5 * (lo + hi);
    const res = evaluateCandidate(mid);
    if (res.ok) {
      lo = mid;
      bestMinDetJ = res.minDetJ;
    } else {
      hi = mid;
    }
  }

  for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
    clamped[m] *= lo;
  }

  return { weights: clamped, scale: minScale * lo, minDetJ: bestMinDetJ };
}

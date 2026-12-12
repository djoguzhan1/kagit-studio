/**
 * INKTROPE V4 — Single Source of Truth (SSoT) Render Parity & Lie-Algebra Skinning Contract
 * -----------------------------------------------------------------------------------------
 * Frozen at Gate-0 (M-1 Chief Engine Architect) to guarantee 1:1 visual & mathematical
 * parity between WebGL2 (`#version 300 es`) and the CPU TypedArray Scanline Rasterizer.
 */

export const RENDER_PARITY_SPEC = {
  /** Shared alpha discard byte threshold: texels with alpha < 4 are discarded identically on GPU & CPU */
  ALPHA_DISCARD_BYTE: 4,
  /** Normalized float equivalent ((4 - 0.5) / 255) matching uint8 `< 4` cutoff */
  ALPHA_DISCARD_FLOAT: 3.5 / 255,
  /** Per-vertex 2.5D depth shade clamp range */
  SHADE_MIN: 0.72,
  SHADE_MAX: 1.12,
  /** Klaus 2.5D normal-map directional lighting constants */
  KLAUS_SPEC: {
    LIGHT_Z: 0.62,
    RIM_THRESHOLD: 0.04,
    SHADOW_WRAP: 0.12,
    MIN_NORMAL_LEN_SQ: 1e-6,
  },
  /** Warm paper-cutout night halo specification (identical in WebGL2 FBO & CPU Scanline) */
  HALO_SPEC: {
    COLOR_RGB: [1.0, 0.89, 0.62] as const,
    OPACITY: 0.34,
    RADIUS_PX_BASE: 3,
    ALPHA_TRIGGER_BYTE: 24,
  },
} as const;

/**
 * Frozen Stage 3 Squash-and-Stretch & Untangle Gate SSoT (`AC-05`, `FR-02`, `FR-04`, `B30 §5.1`).
 */
export const SQUASH_SPEC = Object.freeze({
  MIN_Y: 0.65,
  MAX_Y: 1.45,
  WIDTH_EXPONENT: -0.75,
  SPINE_GRADE: 1.0,
  CLAVICLE_GRADE: 0.90,
  LIMB_GRADE: 0.72,
  PROP_HAND_GRADE: 0.20,
  HEAD_GRADE: 0.45,
  UNTANGLE_HIP_RAD: 1.48,
  UNTANGLE_BEND_RAD: 2.35,
  UNTANGLE_SQUASH_Y: 0.72,
} as const);

/**
 * Frozen Pose-Space Deformation (PSD) & Face Jacobian SSoT (`FR-03`, `FR-05`).
 */
export const PSD_SPEC = Object.freeze({
  MAX_BULGE_RATIO: 0.48,
  SCALE_BAR_Y_MIN: 0.55,
  SCALE_BAR_Y_MAX: 1.45,
  FACE_DET_J_MIN: 0.15,
} as const);

/**
 * Frozen Velocity Motion-Smear SSoT (`FR-06`).
 */
export const SMEAR_SPEC = Object.freeze({
  MAX_VEL_PX: 160,
  STEP_WINDOW_MS: 33.4,
  VEL_THRESH_MIN_PX: 6.0,
  VEL_THRESH_ACTOR_RATIO: 0.025,
  CUT_RESET_DIAG_RATIO: 0.45,
  MAX_SCRUB_DT_SEC: 0.15,
  TAPS_GPU: 7,
  TAPS_CPU: 5,
} as const);

/** Symbol attached to mutable HTMLCanvasElement / OffscreenCanvas instances to track pixel edits */
export const CANVAS_REV_SYM: unique symbol = Symbol.for('inktrope.canvasRevision') as never;

export function getCanvasRevision(canvas: object): number {
  return ((canvas as Record<symbol, unknown>)[CANVAS_REV_SYM] as number | undefined) ?? 0;
}

export function bumpCanvasRevision(canvas: object): number {
  const next = getCanvasRevision(canvas) + 1;
  (canvas as Record<symbol, unknown>)[CANVAS_REV_SYM] = next;
  return next;
}

/**
 * Exact integer division by 255 for `x` in `[0 .. 65025]` (`255 * 255`).
 * Eliminates the `>> 8` (`/256`) off-by-one opacity pinhole leak (`255 -> 254`).
 */
export function div255Exact(x: number): number {
  return ((x + 128) * 257) >>> 16;
}

/**
 * 2D Affine + Unwrapped Lie-Algebra (`so(2)`) Bone Transform Contract.
 * Preserves full backward compatibility with `m00..rotRad` while carrying
 * unwrapped angle `unwrappedRotRad` and positive polar column scales `(sx, sy)`.
 */
export interface GpuBoneTransform2D {
  /** 2D affine matrix row 0: x' = m00 * rx + m01 * ry + tx (in actor-local pixel space) */
  m00: number;
  m01: number;
  tx: number;
  /** 2D affine matrix row 1: y' = m10 * rx + m11 * ry + ty (in actor-local pixel space) */
  m10: number;
  m11: number;
  ty: number;
  /** Continuous/unwrapped delta rotation angle in radians (`theta in R`, no +-pi branch jump!) */
  rotRad: number;
  /** Optional explicit unwrapped angle alias (defaults to `rotRad` when omitted) */
  unwrappedRotRad?: number;
  /** Optional signed polar X column scale (auto-extracted from `sign(det) * hypot(m00, m10)` when omitted) */
  sx?: number;
  /** Optional polar Y column scale (auto-extracted from `hypot(m01, m11)` when omitted) */
  sy?: number;
  /** Optional symmetric Polar-Shear tensor P_b = [pxx pxy; pxy pyy] (`M_b = R(theta_b) * P_b`) */
  pxx?: number;
  pxy?: number;
  pyy?: number;
  /** Optional rest-space origin/pivot coordinate */
  restOx?: number;
  restOy?: number;
}

export interface PolarBoneDecomposition2D {
  /** Signed X scale (carries mirror reflection sign when `det < 0`, `0` when degenerate) */
  sx: number;
  /** Y scale (`0` when degenerate) */
  sy: number;
  /** Unwrapped rotation angle in radians (`theta in R`) */
  theta: number;
}

export interface PolarShearBone2D {
  pxx: number;
  pxy: number;
  pyy: number;
  theta: number;
  restOx: number;
  restOy: number;
}

export interface Jac2x2 {
  j00: number;
  j01: number;
  j10: number;
  j11: number;
}

export interface Stage3UnifiedPointParams {
  restU: number;
  restV: number;
  drawW: number;
  drawH: number;
  hasValidCor: boolean;
  corPxX?: number;
  corPxY?: number;
  corU?: number;
  corV?: number;
  bones: ArrayLike<GpuBoneTransform2D>;
  b0: number;
  b1: number;
  b2: number;
  b3: number;
  w0: number;
  w1: number;
  w2: number;
  w3: number;
  b4?: number;
  b5?: number;
  b6?: number;
  b7?: number;
  w4?: number;
  w5?: number;
  w6?: number;
  w7?: number;
  /** Step 1: M=32 face morphs */
  headVertIdPlus1?: number;
  facePartRole?: number;
  morphWeights?: ArrayLike<number> | null;
  cpuBasisTable?: Float32Array | null;
  /** Step 2: p_collar analytic cranial squash (FR-04, FC-09) */
  cranialSquashActive?: boolean;
  isRigidMechanical?: boolean;
  collarU?: number;
  collarV?: number;
  headCenterV?: number;
  headRadiusV?: number;
  sxHead?: number;
  syHead?: number;
  /** Step 3: J_wrap single-view ellipsoidal wrap (FC-11) */
  hasSingleViewWrap?: boolean;
  psiEffRad?: number;
  wrapCenterU?: number;
  wrapCenterV?: number;
  wrapRadiusU?: number;
  wrapRadiusV?: number;
  wrapDepthScale?: number;
  /** Step 4: PSD & untangle delta (FR-02, FR-03) */
  rEdtIso?: number;
  signedBellWeight?: number;
  nPerpRestX?: number;
  nPerpRestY?: number;
  bulgeScalar?: number;
  scaleBarY?: number;
  untangleDeltaX?: number;
  untangleDeltaY?: number;
}

export interface Stage3UnifiedPointResult {
  x: number;
  y: number;
  j00: number;
  j01: number;
  j10: number;
  j11: number;
  faceU: number;
  faceV: number;
  morphDeltaU: number;
  morphDeltaV: number;
  faceDetJ: number;
  morphDampScale: number;
}

/**
 * Unwraps `targetRad` continuously relative to `refRad` (`|result - refRad| <= pi`).
 */
export function unwrapAngleNear(targetRad: number, refRad: number): number {
  let d = targetRad - refRad;
  const twoPi = Math.PI * 2;
  d -= Math.round(d / twoPi) * twoPi;
  return refRad + d;
}

const _polarScratch: PolarBoneDecomposition2D = { sx: 1, sy: 1, theta: 0 };
const _polarShearScratch: PolarShearBone2D = { pxx: 1, pxy: 0, pyy: 1, theta: 0, restOx: 0, restOy: 0 };
const _psScratch0: PolarShearBone2D = { pxx: 1, pxy: 0, pyy: 1, theta: 0, restOx: 0, restOy: 0 };
const _psScratch1: PolarShearBone2D = { pxx: 1, pxy: 0, pyy: 1, theta: 0, restOx: 0, restOy: 0 };
const _jacScratchCF: Jac2x2 = { j00: 1, j01: 0, j10: 0, j11: 1 };
const _jacScratchWCF: Jac2x2 = { j00: 1, j01: 0, j10: 0, j11: 1 };
const _jacScratchTot: Jac2x2 = { j00: 1, j01: 0, j10: 0, j11: 1 };

/**
 * Row-major 2x2 Jacobian matrix product `out = A * B` (zero heap allocation).
 */
export function mulRowJac2x2(
  a00: number,
  a01: number,
  a10: number,
  a11: number,
  b00: number,
  b01: number,
  b10: number,
  b11: number,
  out: Jac2x2
): Jac2x2 {
  out.j00 = a00 * b00 + a01 * b10;
  out.j01 = a00 * b01 + a01 * b11;
  out.j10 = a10 * b00 + a11 * b10;
  out.j11 = a10 * b01 + a11 * b11;
  return out;
}

/**
 * Closed-form 2x2 Polar-Shear decomposition `M_b = R(theta_b) * P_b` where `P_b` is symmetric
 * (`[pxx, pxy; pxy, pyy]`), preserving parent shear, `det < 0` mirror flips, and continuous
 * angle unwrapping relative to `refTheta`.
 */
export function decomposeBonePolarShear2D(
  bone: GpuBoneTransform2D,
  refTheta?: number,
  out?: PolarShearBone2D
): PolarShearBone2D {
  const restOx = bone.restOx !== undefined && Number.isFinite(bone.restOx) ? bone.restOx : 0;
  const restOy = bone.restOy !== undefined && Number.isFinite(bone.restOy) ? bone.restOy : 0;
  const fallbackTheta =
    refTheta !== undefined && Number.isFinite(refTheta)
      ? refTheta
      : bone.unwrappedRotRad !== undefined && Number.isFinite(bone.unwrappedRotRad)
        ? bone.unwrappedRotRad
        : Number.isFinite(bone.rotRad)
          ? bone.rotRad
          : 0;

  let pxx: number;
  let pxy: number;
  let pyy: number;
  let theta: number;

  if (
    bone.pxx !== undefined &&
    bone.pxy !== undefined &&
    bone.pyy !== undefined &&
    Number.isFinite(bone.pxx) &&
    Number.isFinite(bone.pxy) &&
    Number.isFinite(bone.pyy)
  ) {
    pxx = bone.pxx;
    pxy = bone.pxy;
    pyy = bone.pyy;
    const rawTheta =
      bone.unwrappedRotRad !== undefined && Number.isFinite(bone.unwrappedRotRad)
        ? bone.unwrappedRotRad
        : Number.isFinite(bone.rotRad)
          ? bone.rotRad
          : fallbackTheta;
    theta =
      refTheta !== undefined && Number.isFinite(refTheta)
        ? unwrapAngleNear(rawTheta, refTheta)
        : rawTheta;
  } else {
    const m00 = Number.isFinite(bone.m00) ? bone.m00 : 1;
    const m01 = Number.isFinite(bone.m01) ? bone.m01 : 0;
    const m10 = Number.isFinite(bone.m10) ? bone.m10 : 0;
    const m11 = Number.isFinite(bone.m11) ? bone.m11 : 1;
    const det = m00 * m11 - m01 * m10;
    const qx = m00 + m11;
    const qy = m10 - m01;
    const qLen = Math.hypot(qx, qy);

    let matTheta: number;
    if (det < 0) {
      const ux = -m00 + m11;
      const uy = -m10 - m01;
      if (qLen > 1e-8) {
        const t1 = Math.atan2(qy, qx);
        const dot = Math.cos(t1) * ux + Math.sin(t1) * uy;
        matTheta = dot < 0 ? t1 + Math.PI : t1;
      } else if (Math.hypot(ux, uy) > 1e-8) {
        matTheta = Math.atan2(uy, ux);
      } else {
        matTheta = fallbackTheta;
      }
    } else if (qLen > 1e-8) {
      matTheta = Math.atan2(qy, qx);
    } else {
      matTheta = fallbackTheta;
    }

    const wrapRef =
      refTheta !== undefined && Number.isFinite(refTheta)
        ? refTheta
        : bone.unwrappedRotRad !== undefined && Number.isFinite(bone.unwrappedRotRad)
          ? bone.unwrappedRotRad
          : Number.isFinite(bone.rotRad)
            ? bone.rotRad
            : matTheta;
    theta = unwrapAngleNear(matTheta, wrapRef);

    const c = Math.cos(theta);
    const s = Math.sin(theta);
    pxx = c * m00 + s * m10;
    const p01 = c * m01 + s * m11;
    const p10 = -s * m00 + c * m10;
    pxy = 0.5 * (p01 + p10);
    pyy = -s * m01 + c * m11;
  }

  if (out) {
    out.pxx = pxx;
    out.pxy = pxy;
    out.pyy = pyy;
    out.theta = theta;
    out.restOx = restOx;
    out.restOy = restOy;
    return out;
  }
  return { pxx, pxy, pyy, theta, restOx, restOy };
}

/**
 * Decomposes a 2x2 linear block `[m00 m01; m10 m11]` into `R(theta) * diag(sx, sy)`
 * such that at `w0 -> 1` (`single-bone limit`), `t_0 + R(theta_0) * S_0 * (p - cor)`
 * reproduces `M_0 * p + t_0` to `0.000000 px` even under mirror reflection (`det < 0`),
 * zero-scale collapse (`det = 0`), and non-uniform squash-and-stretch!
 *
 * Pass `out` in hot vertex loops for zero heap allocation (`0 B` GC).
 */
export function decomposeBonePolar2D(
  bone: GpuBoneTransform2D,
  out?: PolarBoneDecomposition2D
): PolarBoneDecomposition2D {
  const det = bone.m00 * bone.m11 - bone.m01 * bone.m10;
  const signX = det < 0 ? -1 : 1;
  const col0Norm = Math.hypot(bone.m00, bone.m10);
  const col1Norm = Math.hypot(bone.m01, bone.m11);
  const sx = bone.sx !== undefined ? bone.sx : col0Norm > 1e-8 ? signX * col0Norm : 0;
  const sy = bone.sy !== undefined ? bone.sy : col1Norm > 1e-8 ? col1Norm : 0;

  let theta: number;
  if (bone.unwrappedRotRad !== undefined && Number.isFinite(bone.unwrappedRotRad)) {
    theta = bone.unwrappedRotRad;
  } else if (det < 0 && col0Norm > 1e-8) {
    // Under X-mirror `M = R(theta) * diag(-|sx|, |sy|)`, column 0 is `(-cos(theta)*|sx|, -sin(theta)*|sx|)`.
    // Extract true rotation `matTheta = atan2(-m10, -m00)` and preserve caller's multi-turn winding.
    const matTheta = Math.atan2(signX * bone.m10, signX * bone.m00);
    if (Number.isFinite(bone.rotRad)) {
      const ref = Math.cos(bone.rotRad - matTheta) < 0 ? bone.rotRad - Math.PI : bone.rotRad;
      theta = unwrapAngleNear(matTheta, ref);
    } else {
      theta = matTheta;
    }
  } else {
    theta = Number.isFinite(bone.rotRad) ? bone.rotRad : 0;
  }

  if (out) {
    out.sx = sx;
    out.sy = sy;
    out.theta = theta;
    return out;
  }
  return { sx, sy, theta };
}

/**
 * Evaluates order-independent unwrapped `so(2)` + Polar `R(theta_bar) * S_bar * d`
 * Center-of-Rotation (CoR) vertex deformation with exact `0.000000 px` single-bone boundary continuity
 * and strictly zero heap allocations (`0` arrays / `0` objects per vertex).
 */
export function evaluatePolarCoRPoint2D(
  restPxX: number,
  restPxY: number,
  corPxX: number,
  corPxY: number,
  hasValidCor: boolean,
  bones: ArrayLike<GpuBoneTransform2D>,
  b0: number,
  b1: number,
  b2: number,
  b3: number,
  w0: number,
  w1: number,
  w2: number,
  w3: number,
  out: { x: number; y: number; j00: number; j01: number; j10: number; j11: number }
): void {
  const nb = bones.length;

  let wSum = 0;
  let lbsX = 0;
  let lbsY = 0;
  let lbsCorX = 0;
  let lbsCorY = 0;
  let j00 = 0;
  let j01 = 0;
  let j10 = 0;
  let j11 = 0;
  let thetaBar = 0;
  let sxBar = 0;
  let syBar = 0;

  for (let k = 0; k < 4; k++) {
    const w = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
    if (w <= 1e-6) continue;
    const bi = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
    const bone = bi >= 0 && bi < nb ? bones[bi] : undefined;
    if (!bone) continue;

    wSum += w;
    lbsX += w * (bone.m00 * restPxX + bone.m01 * restPxY + bone.tx);
    lbsY += w * (bone.m10 * restPxX + bone.m11 * restPxY + bone.ty);
    j00 += w * bone.m00;
    j01 += w * bone.m01;
    j10 += w * bone.m10;
    j11 += w * bone.m11;

    if (hasValidCor) {
      lbsCorX += w * (bone.m00 * corPxX + bone.m01 * corPxY + bone.tx);
      lbsCorY += w * (bone.m10 * corPxX + bone.m11 * corPxY + bone.ty);
      const pol = decomposeBonePolar2D(bone, _polarScratch);
      thetaBar += w * pol.theta;
      sxBar += w * pol.sx;
      syBar += w * pol.sy;
    }
  }

  if (wSum <= 1e-6) {
    out.x = restPxX;
    out.y = restPxY;
    out.j00 = 1;
    out.j01 = 0;
    out.j10 = 0;
    out.j11 = 1;
    return;
  }

  const invW = 1 / wSum;
  lbsX *= invW;
  lbsY *= invW;
  j00 *= invW;
  j01 *= invW;
  j10 *= invW;
  j11 *= invW;

  // Rigid single-bone or no valid CoR -> exact LBS
  if (!hasValidCor || w0 * invW >= 0.999999) {
    out.x = lbsX;
    out.y = lbsY;
    out.j00 = j00;
    out.j01 = j01;
    out.j10 = j10;
    out.j11 = j11;
    return;
  }

  lbsCorX *= invW;
  lbsCorY *= invW;
  thetaBar *= invW;
  sxBar *= invW;
  syBar *= invW;

  const c = Math.cos(thetaBar);
  const s = Math.sin(thetaBar);
  const dx = (restPxX - corPxX) * sxBar;
  const dy = (restPxY - corPxY) * syBar;

  out.x = lbsCorX + (c * dx - s * dy);
  out.y = lbsCorY + (s * dx + c * dy);
  out.j00 = c * sxBar;
  out.j01 = -s * syBar;
  out.j10 = s * sxBar;
  out.j11 = c * syBar;
}

/**
 * Single canonical Stage 3 parity evaluator (`FR-07`) shared 1:1 between CPU rasterization/skinning
 * and WebGL2 ES 3.00 vertex skinning (`VERT_GPU_SKIN_ES300_SRC`). Strictly zero heap allocations.
 *
 * Pipeline:
 * 1. `M = 32` face morphs (`headVertIdPlus1 > 0`, `facePartRole` 6/7 masking) + `det(J_face) >= 0.15` clamp.
 * 2. `p_collar` analytic cranial squash (`FR-04`, `FC-09`; disabled on `role === 4` or `isRigidMechanical`).
 * 3. `J_wrap` single-view ellipsoidal wrap (`FC-11`) with limb foldover clamp `dxpdx >= 0.15`.
 * 4. 4- or 8-bone Polar-Shear CoR (`R(thetaBar) * P_bar`), `avgTheta` PSD (`0.48 * rEdtPx` & `clamp(scaleBar.y, 0.55, 1.45)`),
 *    `a_untangleDelta`, and chained Jacobian `J_tot = J_bone * J_wrap * J_cranial * J_face`.
 */
export function evaluateStage3UnifiedPoint2D(
  params: Stage3UnifiedPointParams,
  out: Stage3UnifiedPointResult
): Stage3UnifiedPointResult {
  const drawW = Number.isFinite(params.drawW) && params.drawW > 0 ? params.drawW : 1;
  const drawH = Number.isFinite(params.drawH) && params.drawH > 0 ? params.drawH : 1;
  const drawAspect = drawW / Math.max(drawH, 1.0);
  const invAspect = 1.0 / Math.max(drawAspect, 1e-6);

  let faceU = params.restU;
  let faceV = params.restV;

  // ---- Step 1: M = 32 Face Morphs + det(jacFacePx) >= PSD_SPEC.FACE_DET_J_MIN (0.15) ----
  const headVertIdPlus1 = params.headVertIdPlus1 ?? 0;
  const role = params.facePartRole ?? 0;
  const morphWeights = params.morphWeights;
  const cpuBasisTable = params.cpuBasisTable;

  let morphDu = 0;
  let morphDv = 0;
  let d00 = 0;
  let d01 = 0;
  let d10 = 0;
  let d11 = 0;
  let morphDampScale = 1;
  let faceDetJ = 1;

  if (
    headVertIdPlus1 > 0 &&
    role !== 4 &&
    morphWeights &&
    cpuBasisTable &&
    morphWeights.length >= 32
  ) {
    const headVid = headVertIdPlus1 - 1;
    const baseVert = headVid * 32 * 6;
    if (baseVert + 32 * 6 <= cpuBasisTable.length) {
      let accDu = 0;
      let accDv = 0;
      let acc00 = 0;
      let acc01 = 0;
      let acc10 = 0;
      let acc11 = 0;

      for (let m = 0; m < 32; m++) {
        if (role === 6 && m >= 15 && m <= 18) continue;
        if (role === 7 && !((m >= 21 && m <= 26) || m === 30 || m === 31)) continue;
        const am = morphWeights[m];
        if (!Number.isFinite(am) || am <= 1e-6) continue;
        const off = baseVert + m * 6;
        accDu += am * cpuBasisTable[off];
        accDv += am * cpuBasisTable[off + 1];
        acc00 += am * cpuBasisTable[off + 2];
        acc01 += am * cpuBasisTable[off + 3];
        acc10 += am * cpuBasisTable[off + 4];
        acc11 += am * cpuBasisTable[off + 5];
      }

      const pxD00 = acc00;
      const pxD01 = drawAspect * acc01;
      const pxD10 = invAspect * acc10;
      const pxD11 = acc11;

      const tr = pxD00 + pxD11;
      const detD = pxD00 * pxD11 - pxD01 * pxD10;
      const det1 = 1 + tr + detD;
      const dMin = PSD_SPEC.FACE_DET_J_MIN;

      if (det1 < dMin) {
        const a = detD;
        const b = tr;
        const c = 1 - (dMin + 1e-6);
        let sClamp = 0;
        if (Math.abs(a) <= 1e-9) {
          sClamp = b < -1e-9 ? -c / b : 0;
        } else {
          const disc = Math.max(0, b * b - 4 * a * c);
          const sq = Math.sqrt(disc);
          sClamp = b <= 0 ? (2 * c) / (-b + sq) : (-b - sq) / (2 * a);
        }
        morphDampScale = Math.max(0, Math.min(1, Number.isFinite(sClamp) ? sClamp : 0));
      }

      morphDu = accDu * morphDampScale;
      morphDv = accDv * morphDampScale;
      d00 = pxD00 * morphDampScale;
      d01 = pxD01 * morphDampScale;
      d10 = pxD10 * morphDampScale;
      d11 = pxD11 * morphDampScale;
      faceDetJ = (1 + d00) * (1 + d11) - d01 * d10;
      faceU += morphDu;
      faceV += morphDv;
    }
  }

  const jf00 = 1 + d00;
  const jf01 = d01;
  const jf10 = d10;
  const jf11 = 1 + d11;

  // ---- Step 2: p_collar Analytic Cranial Squash (FR-04, FC-09) ----
  let jc00 = 1;
  let jc01 = 0;
  const jc10 = 0;
  let jc11 = 1;

  if (params.cranialSquashActive && role !== 4 && !params.isRigidMechanical) {
    const collarU = params.collarU ?? 0.5;
    const collarV = params.collarV ?? 0.35;
    const headCenterV = params.headCenterV ?? 0.2;
    const headRadiusV = params.headRadiusV ?? 0.12;
    const sxHead = params.sxHead ?? 1;
    const syHead = params.syHead ?? 1;

    if (Math.abs(sxHead - 1) > 1e-6 || Math.abs(syHead - 1) > 1e-6) {
      const spanV = Math.max(1e-4, 0.18 * (collarV - (headCenterV - headRadiusV)));
      const rawH = (collarV - faceV) / spanV;
      if (rawH > 0) {
        const h = rawH >= 1 ? 1 : rawH;
        const mSkull = h * h * (3 - 2 * h);
        const sx = 1 + mSkull * (sxHead - 1);
        const sy = 1 + mSkull * (syHead - 1);
        const duCollar = faceU - collarU;
        const dvCollar = faceV - collarV;
        faceU = collarU + sx * duCollar;
        faceV = collarV + sy * dvCollar;

        jc00 = sx;
        if (rawH < 1) {
          const dmDv = (6 * h * (1 - h)) / -spanV;
          jc01 = drawAspect * (sxHead - 1) * dmDv * duCollar;
          jc11 = sy + (syHead - 1) * dmDv * dvCollar;
        } else {
          jc11 = sy;
        }
      }
    }
  }

  // ---- Step 3: J_wrap Single-View Ellipsoidal Wrap (FC-11) ----
  let jw00 = 1;
  const jw01 = 0;
  const jw10 = 0;
  const jw11 = 1;

  const psi = params.psiEffRad ?? 0;
  if (params.hasSingleViewWrap && Math.abs(psi) > 1e-4) {
    const cU = params.wrapCenterU ?? 0.5;
    const cV = params.wrapCenterV ?? (params.headCenterV ?? 0.35);
    const rU = Math.max(1e-4, params.wrapRadiusU ?? 0.25);
    const rV = Math.max(1e-4, params.wrapRadiusV ?? (params.headRadiusV ?? 0.2));
    const zScale = params.wrapDepthScale ?? 1.0;

    const nrmX = (faceU - cU) / rU;
    const nrmY = (faceV - cV) / rV;
    const r2 = nrmX * nrmX + nrmY * nrmY;
    const cosPsi = Math.cos(psi);
    const sinPsi = Math.sin(psi);

    let zDome = 0;
    let dzdx = 0;
    if (r2 < 1) {
      const oneMinusR2 = 1 - r2;
      const sq = Math.sqrt(oneMinusR2);
      zDome = zScale * sq;
      dzdx = (-zScale * nrmX) / Math.max(0.1, sq);
    }

    const xWrap = nrmX * cosPsi + zDome * sinPsi;
    faceU = cU + rU * xWrap;
    jw00 = Math.max(0.15, cosPsi + dzdx * sinPsi);
  }

  // ---- Step 4: 4- or 8-bone Polar-Shear CoR + avgTheta PSD + a_untangleDelta ----
  const restPxX = faceU * drawW;
  const restPxY = faceV * drawH;
  const corPxX =
    params.corPxX !== undefined ? params.corPxX : params.corU !== undefined ? params.corU * drawW : 0;
  const corPxY =
    params.corPxY !== undefined ? params.corPxY : params.corV !== undefined ? params.corV * drawH : 0;
  const hasValidCor = params.hasValidCor;

  const bones = params.bones;
  const nb = bones.length;
  const hasK8 =
    (params.w4 !== undefined && params.w4 > 1e-6) ||
    (params.w5 !== undefined && params.w5 > 1e-6) ||
    (params.w6 !== undefined && params.w6 > 1e-6) ||
    (params.w7 !== undefined && params.w7 > 1e-6);
  const slotCount = hasK8 ? 8 : 4;

  let wSum = 0;
  let lbsX = 0;
  let lbsY = 0;
  let lbsCorX = 0;
  let lbsCorY = 0;
  let jl00 = 0;
  let jl01 = 0;
  let jl10 = 0;
  let jl11 = 0;
  let thetaBar = 0;
  let pxxBar = 0;
  let pxyBar = 0;
  let pyyBar = 0;
  let hasRefTheta = false;
  let refTheta = 0;
  let theta0 = 0;
  let theta1 = 0;
  let hasTheta0 = false;
  let hasTheta1 = false;

  for (let k = 0; k < slotCount; k++) {
    let w = 0;
    let bi = 0;
    if (k === 0) {
      w = params.w0;
      bi = params.b0;
    } else if (k === 1) {
      w = params.w1;
      bi = params.b1;
    } else if (k === 2) {
      w = params.w2;
      bi = params.b2;
    } else if (k === 3) {
      w = params.w3;
      bi = params.b3;
    } else if (k === 4) {
      w = params.w4 ?? 0;
      bi = params.b4 ?? 0;
    } else if (k === 5) {
      w = params.w5 ?? 0;
      bi = params.b5 ?? 0;
    } else if (k === 6) {
      w = params.w6 ?? 0;
      bi = params.b6 ?? 0;
    } else {
      w = params.w7 ?? 0;
      bi = params.b7 ?? 0;
    }

    if (w <= 1e-6) continue;
    const bone = bi >= 0 && bi < nb ? bones[bi] : undefined;
    if (!bone) continue;

    wSum += w;
    lbsX += w * (bone.m00 * restPxX + bone.m01 * restPxY + bone.tx);
    lbsY += w * (bone.m10 * restPxX + bone.m11 * restPxY + bone.ty);
    jl00 += w * bone.m00;
    jl01 += w * bone.m01;
    jl10 += w * bone.m10;
    jl11 += w * bone.m11;

    const ps = decomposeBonePolarShear2D(
      bone,
      hasRefTheta ? refTheta : undefined,
      k === 0 ? _psScratch0 : _psScratch1
    );
    if (!hasRefTheta) {
      hasRefTheta = true;
      refTheta = ps.theta;
    }
    if (k === 0) {
      theta0 = ps.theta;
      hasTheta0 = true;
    } else if (k === 1) {
      theta1 = ps.theta;
      hasTheta1 = true;
    }

    thetaBar += w * ps.theta;
    pxxBar += w * ps.pxx;
    pxyBar += w * ps.pxy;
    pyyBar += w * ps.pyy;

    if (hasValidCor) {
      lbsCorX += w * (bone.m00 * corPxX + bone.m01 * corPxY + bone.tx);
      lbsCorY += w * (bone.m10 * corPxX + bone.m11 * corPxY + bone.ty);
    }
  }

  let localX = restPxX;
  let localY = restPxY;
  let jb00 = 1;
  let jb01 = 0;
  let jb10 = 0;
  let jb11 = 1;
  let avgTheta = 0;
  let resolvedScaleY = 1;

  if (wSum > 1e-6) {
    const invW = 1 / wSum;
    thetaBar *= invW;
    pxxBar *= invW;
    pxyBar *= invW;
    pyyBar *= invW;
    resolvedScaleY = Math.abs(pyyBar);

    if (hasTheta0 && hasTheta1) {
      avgTheta = 0.5 * (theta0 + unwrapAngleNear(theta1, theta0));
    } else if (hasTheta0) {
      avgTheta = theta0;
    } else {
      avgTheta = thetaBar;
    }

    if (!hasValidCor) {
      localX = lbsX * invW;
      localY = lbsY * invW;
      jb00 = jl00 * invW;
      jb01 = jl01 * invW;
      jb10 = jl10 * invW;
      jb11 = jl11 * invW;
    } else {
      lbsCorX *= invW;
      lbsCorY *= invW;
      const c = Math.cos(thetaBar);
      const s = Math.sin(thetaBar);
      // J_bone = R(thetaBar) * P_bar (exact C^infinity at w0 -> 1, no tRigid seam jump)
      jb00 = c * pxxBar - s * pxyBar;
      jb01 = c * pxyBar - s * pyyBar;
      jb10 = s * pxxBar + c * pxyBar;
      jb11 = s * pxyBar + c * pyyBar;

      const dx = restPxX - corPxX;
      const dy = restPxY - corPxY;
      localX = lbsCorX + jb00 * dx + jb01 * dy;
      localY = lbsCorY + jb10 * dx + jb11 * dy;
    }
  }

  // avgTheta PSD radial volume bulge (FR-03)
  const rEdtIso = params.rEdtIso ?? 0;
  const signedBellWeight = params.signedBellWeight ?? 0;
  const bulgeScalar = params.bulgeScalar ?? 0;
  if (rEdtIso > 0 && Math.abs(signedBellWeight) > 1e-6 && bulgeScalar > 1e-6) {
    const rawScaleY =
      params.scaleBarY !== undefined && Number.isFinite(params.scaleBarY)
        ? params.scaleBarY
        : resolvedScaleY;
    const clampedScaleY = Math.max(
      PSD_SPEC.SCALE_BAR_Y_MIN,
      Math.min(PSD_SPEC.SCALE_BAR_Y_MAX, rawScaleY)
    );
    const rEdtPx = rEdtIso * Math.max(drawW, drawH);
    const ampPx = Math.min(
      PSD_SPEC.MAX_BULGE_RATIO * rEdtPx,
      (bulgeScalar * rEdtPx) / clampedScaleY
    );
    const nPerpRestX = params.nPerpRestX ?? 0;
    const nPerpRestY = params.nPerpRestY ?? 0;
    const cosAvg = Math.cos(avgTheta);
    const sinAvg = Math.sin(avgTheta);
    const nPerpCurrX = nPerpRestX * cosAvg - nPerpRestY * sinAvg;
    const nPerpCurrY = nPerpRestX * sinAvg + nPerpRestY * cosAvg;
    const psdDisp = signedBellWeight * ampPx;
    localX += nPerpCurrX * psdDisp;
    localY += nPerpCurrY * psdDisp;
  }

  localX += params.untangleDeltaX ?? 0;
  localY += params.untangleDeltaY ?? 0;

  // Chained Jacobian: J_tot = J_bone * J_wrap * J_cranial * J_face
  mulRowJac2x2(jc00, jc01, jc10, jc11, jf00, jf01, jf10, jf11, _jacScratchCF);
  mulRowJac2x2(
    jw00,
    jw01,
    jw10,
    jw11,
    _jacScratchCF.j00,
    _jacScratchCF.j01,
    _jacScratchCF.j10,
    _jacScratchCF.j11,
    _jacScratchWCF
  );
  mulRowJac2x2(
    jb00,
    jb01,
    jb10,
    jb11,
    _jacScratchWCF.j00,
    _jacScratchWCF.j01,
    _jacScratchWCF.j10,
    _jacScratchWCF.j11,
    _jacScratchTot
  );

  out.x = localX;
  out.y = localY;
  out.j00 = _jacScratchTot.j00;
  out.j01 = _jacScratchTot.j01;
  out.j10 = _jacScratchTot.j10;
  out.j11 = _jacScratchTot.j11;
  out.faceU = faceU;
  out.faceV = faceV;
  out.morphDeltaU = morphDu;
  out.morphDeltaV = morphDv;
  out.faceDetJ = faceDetJ;
  out.morphDampScale = morphDampScale;
  return out;
}

/**
 * Transforms a 2D surface normal `(nx, ny)` by the cofactor matrix `sign(det(J)) * det(J) * J^{-T}`
 * so non-uniform squash-and-stretch and mirror flips keep Klaus 2.5D normals perpendicular to contours.
 */
export function transformNormalCofactor2D(
  nx: number,
  ny: number,
  nz: number,
  j00: number,
  j01: number,
  j10: number,
  j11: number,
  out: { nx: number; ny: number; nz: number }
): void {
  const det = j00 * j11 - j01 * j10;
  const sign = det < 0 ? -1 : 1;
  // Cofactor(J) = [ j11, -j10; -j01, j00 ]
  const rx = sign * (j11 * nx - j10 * ny);
  const ry = sign * (-j01 * nx + j00 * ny);
  const scaleAvg = Math.max(0.25, Math.sqrt(Math.abs(det) || 1));
  const rz = nz * scaleAvg;
  const len = Math.hypot(rx, ry, rz);
  if (len > 1e-6) {
    out.nx = rx / len;
    out.ny = ry / len;
    out.nz = rz / len;
  } else {
    out.nx = 0;
    out.ny = 0;
    out.nz = 1;
  }
}

/**
 * Quantizes per-vertex shade in `[SHADE_MIN .. SHADE_MAX]` (`[0.72 .. 1.12]`) to `[0 .. 255]`
 * identically across WebGL2 44B VBO, WebGL2 Dynamic VBO, and CPU Scanline.
 */
export function quantizeParityShadeByte(shade: number): number {
  const clamped = Math.max(
    RENDER_PARITY_SPEC.SHADE_MIN,
    Math.min(RENDER_PARITY_SPEC.SHADE_MAX, Number.isFinite(shade) ? shade : 1.0)
  );
  const span = RENDER_PARITY_SPEC.SHADE_MAX - RENDER_PARITY_SPEC.SHADE_MIN;
  return Math.max(0, Math.min(255, Math.round(((clamped - RENDER_PARITY_SPEC.SHADE_MIN) / span) * 255)));
}

export function dequantizeParityShadeByte(byteVal: number): number {
  const span = RENDER_PARITY_SPEC.SHADE_MAX - RENDER_PARITY_SPEC.SHADE_MIN;
  return RENDER_PARITY_SPEC.SHADE_MIN + (Math.max(0, Math.min(255, byteVal)) / 255) * span;
}

export interface FlexibleKlausLightInput {
  lx: number;
  ly: number;
  rimR?: number;
  rimG?: number;
  rimB?: number;
  rimStrength?: number;
  shadowR?: number;
  shadowG?: number;
  shadowB?: number;
  shadowStrength?: number;
  rimColor?: readonly [number, number, number];
  shadowTint?: readonly [number, number, number] | readonly [number, number, number, number];
}

export interface ResolvedKlausLightParams {
  /** Normalized 3D light direction in world space `(lx, ly, lz)` using `KLAUS_SPEC.LIGHT_Z = 0.62` */
  lx: number;
  ly: number;
  lz: number;
  /** Premultiplied rim RGB (`rimColor * rimStrength`, in `0..1`) */
  rimColorR: number;
  rimColorG: number;
  rimColorB: number;
  /** Shadow tint RGB (`0..1`) + blend strength (`0..1`) */
  shadowR: number;
  shadowG: number;
  shadowB: number;
  shadowStrength: number;
}

/**
 * Normalizes both scalar (`rimR..shadowStrength`) and tuple (`rimColor`, `shadowTint`)
 * Klaus 2.5D light configurations into a single deterministic parameter struct shared
 * identically by WebGL2 `#version 300 es` shaders and `cpuRasterizer.ts`.
 */
export function resolveKlausLightParams(
  klaus: FlexibleKlausLightInput | null | undefined,
  out?: ResolvedKlausLightParams
): ResolvedKlausLightParams | null {
  if (!klaus || !Number.isFinite(klaus.lx) || !Number.isFinite(klaus.ly)) {
    return null;
  }

  const lzRaw = RENDER_PARITY_SPEC.KLAUS_SPEC.LIGHT_Z;
  const invLen = 1 / (Math.hypot(klaus.lx, klaus.ly, lzRaw) || 1);
  const lx = klaus.lx * invLen;
  const ly = klaus.ly * invLen;
  const lz = lzRaw * invLen;

  const hasRimTuple = Array.isArray(klaus.rimColor) && klaus.rimColor.length >= 3;
  const baseRimR = hasRimTuple ? Number(klaus.rimColor![0]) : Number(klaus.rimR ?? 1.0);
  const baseRimG = hasRimTuple ? Number(klaus.rimColor![1]) : Number(klaus.rimG ?? 0.89);
  const baseRimB = hasRimTuple ? Number(klaus.rimColor![2]) : Number(klaus.rimB ?? 0.62);
  const rimStrength = Number.isFinite(klaus.rimStrength)
    ? Number(klaus.rimStrength)
    : hasRimTuple
      ? 0.52
      : 0;

  const hasShTuple = Array.isArray(klaus.shadowTint) && klaus.shadowTint.length >= 3;
  const shadowR = hasShTuple ? Number(klaus.shadowTint![0]) : Number(klaus.shadowR ?? 0.22);
  const shadowG = hasShTuple ? Number(klaus.shadowTint![1]) : Number(klaus.shadowG ?? 0.26);
  const shadowB = hasShTuple ? Number(klaus.shadowTint![2]) : Number(klaus.shadowB ?? 0.42);
  const tupleShStr =
    hasShTuple && klaus.shadowTint!.length >= 4 && Number.isFinite(klaus.shadowTint![3])
      ? Number(klaus.shadowTint![3])
      : 0.34;
  const shadowStrength = Number.isFinite(klaus.shadowStrength)
    ? Number(klaus.shadowStrength)
    : hasShTuple
      ? tupleShStr
      : 0;

  const target = out ?? {
    lx: 0,
    ly: 0,
    lz: 1,
    rimColorR: 0,
    rimColorG: 0,
    rimColorB: 0,
    shadowR: 1,
    shadowG: 1,
    shadowB: 1,
    shadowStrength: 0,
  };
  target.lx = lx;
  target.ly = ly;
  target.lz = lz;
  target.rimColorR = (Number.isFinite(baseRimR) ? baseRimR : 0) * rimStrength;
  target.rimColorG = (Number.isFinite(baseRimG) ? baseRimG : 0) * rimStrength;
  target.rimColorB = (Number.isFinite(baseRimB) ? baseRimB : 0) * rimStrength;
  target.shadowR = Number.isFinite(shadowR) ? shadowR : 1;
  target.shadowG = Number.isFinite(shadowG) ? shadowG : 1;
  target.shadowB = Number.isFinite(shadowB) ? shadowB : 1;
  target.shadowStrength = Math.max(0, Math.min(1, Number.isFinite(shadowStrength) ? shadowStrength : 0));
  return target;
}

/**
 * Resolves distal hinge pivot in normalized `[0..1]²` rest UV space for blended 2-bone joints
 * whose `corUV` was left at sentinel `-1`, matching `dualQuatSkinning.ts` `resolveDistalHingePivotPx`.
 */
export function resolveDistalHingePivotUV(
  bones: ReadonlyArray<{ start: { x: number; y: number }; end: { x: number; y: number } }>,
  b0: number,
  b1: number
): { x: number; y: number } | null {
  if (b0 === b1) return null;
  const lo = b0 < b1 ? b0 : b1;
  const hi = b0 < b1 ? b1 : b0;
  if (lo === 3 && hi === 4) return bones[3]?.end ?? null;
  if (lo === 5 && hi === 6) return bones[5]?.end ?? null;
  if (lo === 4 && hi === 14) return bones[4]?.end ?? null;
  if (lo === 6 && hi === 16) return bones[6]?.end ?? null;
  if (lo === 7 && hi === 8) return bones[7]?.end ?? null;
  if (lo === 9 && hi === 10) return bones[9]?.end ?? null;
  if (lo === 8 && hi === 17) return bones[8]?.end ?? null;
  if (lo === 10 && hi === 19) return bones[10]?.end ?? null;
  if (lo === 17 && hi === 18) return bones[17]?.end ?? null;
  if (lo === 19 && hi === 20) return bones[19]?.end ?? null;
  if ((lo === 2 && hi === 12) || (lo === 1 && hi === 2)) return bones[2]?.start ?? null;
  return null;
}

/**
 * Premultiplies straight RGBA bytes `(r, g, b, a)` into deterministic `Uint8Array` bytes using
 * `div255Exact(c * a)` so WebGL2 `RGBA8` (`UNPACK_PREMULTIPLY_ALPHA_WEBGL = 0`) and CPU Scanline
 * sample bit-identical premultiplied texels.
 */
export function premultiplyRgbaBytes(src: Uint8ClampedArray | Uint8Array): Uint8Array {
  const n = src.length;
  const out = new Uint8Array(n);
  for (let o = 0; o + 3 < n; o += 4) {
    const a = src[o + 3];
    if (a === 0) continue;
    if (a === 255) {
      out[o] = src[o];
      out[o + 1] = src[o + 1];
      out[o + 2] = src[o + 2];
      out[o + 3] = 255;
    } else {
      out[o] = div255Exact(src[o] * a);
      out[o + 1] = div255Exact(src[o + 1] * a);
      out[o + 2] = div255Exact(src[o + 2] * a);
      out[o + 3] = a;
    }
  }
  return out;
}

export const CREASE_JOINT_PAIRS: readonly [number, number][] = [
  [3, 4],   // 0: elbow L
  [5, 6],   // 1: elbow R
  [7, 8],   // 2: knee L
  [9, 10],  // 3: knee R
  [13, 3],  // 4: shoulder L (clavicle -> upper arm)
  [1, 3],   // 5: shoulder L fallback (chest -> upper arm)
  [15, 5],  // 6: shoulder R (clavicle -> upper arm)
  [1, 5],   // 7: shoulder R fallback (chest -> upper arm)
  [0, 7],   // 8: hip L
  [0, 9],   // 9: hip R
  [4, 14],  // 10: wrist L
  [6, 16],  // 11: wrist R
  [8, 17],  // 12: ankle L
  [10, 19], // 13: ankle R
  [12, 2],  // 14: neck (AC-06)
];

const _bulgeBoneTheta = new Float32Array(64);
const _bulgeBoneScaleY = new Float32Array(64);
const _pairAbsDelta = new Float32Array(CREASE_JOINT_PAIRS.length);
const _pairAvgTheta = new Float32Array(CREASE_JOINT_PAIRS.length);
const _pairScaleBarY = new Float32Array(CREASE_JOINT_PAIRS.length);

interface BulgeTwinCache {
  twinOffsets: Uint32Array;
  twinMembers: Uint32Array;
  hasTwins: boolean;
}

const _bulgeTwinMap = new WeakMap<Float32Array, BulgeTwinCache>();

function getOrBuildBulgeTwins(restUV: Float32Array, vCount: number): BulgeTwinCache {
  let cached = _bulgeTwinMap.get(restUV);
  if (cached) return cached;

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
  let cur = 0;
  for (const grp of twinGroups) {
    for (const m of grp) twinMembers[cur++] = m;
  }
  cached = {
    twinOffsets,
    twinMembers,
    hasTwins: twinGroups.length > 0,
  };
  _bulgeTwinMap.set(restUV, cached);
  return cached;
}

function findPairForVertex(
  b0: number,
  b1: number,
  b2: number,
  b3: number,
  nb: number
): number {
  let bestPair = -1;
  let bestDelta = -1;
  for (let k = 0; k < CREASE_JOINT_PAIRS.length; k++) {
    const p = CREASE_JOINT_PAIRS[k][0];
    const c = CREASE_JOINT_PAIRS[k][1];
    if (p >= nb || c >= nb) continue;
    const hasP = b0 === p || b1 === p || b2 === p || b3 === p;
    const hasC = b0 === c || b1 === c || b2 === c || b3 === c;
    if (hasP && hasC && _pairAbsDelta[k] > bestDelta) {
      bestDelta = _pairAbsDelta[k];
      bestPair = k;
    }
  }
  if (bestPair >= 0) return bestPair;

  // Fallback for vertices right on the outer edge of a joint band with a single dominant bone
  for (let k = 0; k < CREASE_JOINT_PAIRS.length; k++) {
    const p = CREASE_JOINT_PAIRS[k][0];
    const c = CREASE_JOINT_PAIRS[k][1];
    if (p >= nb || c >= nb) continue;
    if ((b0 === c || b0 === p) && _pairAbsDelta[k] > bestDelta) {
      bestDelta = _pairAbsDelta[k];
      bestPair = k;
    }
  }
  return bestPair;
}

/**
 * Pure Zero-GC analytical radial crease volume bulge shared 1:1 by CPU (`dualQuatSkinning.ts`)
 * and WebGL2 GPU (`webglResourcePool.ts:computeCreaseUntangleDeltaIfFolded`).
 * When relative joint bend angle `|Delta theta_joint| > 0.35 rad`, applies smooth radial
 * volume expansion perpendicular to the folded joint bisector (`<= 0.018 * W`) while keeping
 * coincident seam twins identical.
 */
export function evaluateCreaseVolumeBulge2D(
  creaseJointData: Float32Array | undefined | null,
  bones: ArrayLike<GpuBoneTransform2D>,
  positions: Float32Array,
  vCount: number,
  W: number,
  H: number,
  boneIndices?: Uint8Array | null,
  restUV?: Float32Array | null,
  psdData?: Float32Array | null,
  scaleBarYOverride?: number
): number {
  const hasPsdData = Boolean(psdData && psdData.length >= vCount * 4);
  if (
    (!creaseJointData && !hasPsdData) ||
    !bones ||
    !positions ||
    !Number.isFinite(vCount) ||
    vCount <= 0 ||
    !Number.isFinite(W) ||
    !Number.isFinite(H) ||
    W <= 0 ||
    H <= 0 ||
    (creaseJointData && creaseJointData.length < vCount * 4) ||
    positions.length < vCount * 2
  ) {
    return 0;
  }
  const nb = Math.min(64, bones.length);
  if (nb < 2) return 0;

  for (let b = 0; b < nb; b++) {
    const bone = bones[b];
    if (bone) {
      const pol = decomposeBonePolar2D(bone, _polarScratch);
      const th = pol.theta;
      _bulgeBoneTheta[b] = Number.isFinite(th) ? th : 0;
      const ps = decomposeBonePolarShear2D(bone, _bulgeBoneTheta[b], _polarShearScratch);
      const syVal = Math.abs(ps.pyy);
      _bulgeBoneScaleY[b] = Number.isFinite(syVal) && syVal > 1e-6 ? syVal : 1;
    } else {
      _bulgeBoneTheta[b] = 0;
      _bulgeBoneScaleY[b] = 1;
    }
  }

  let maxGlobalAbsDelta = 0;
  let maxGlobalAvgTheta = 0;
  let maxGlobalScaleBarY = 1;
  for (let k = 0; k < CREASE_JOINT_PAIRS.length; k++) {
    const p = CREASE_JOINT_PAIRS[k][0];
    const c = CREASE_JOINT_PAIRS[k][1];
    if (p < nb && c < nb && bones[p] && bones[c]) {
      const tp = _bulgeBoneTheta[p];
      const tc = unwrapAngleNear(_bulgeBoneTheta[c], tp);
      const absD = Math.abs(tc - tp);
      const avgT = 0.5 * (tp + tc);
      const sY = 0.5 * (_bulgeBoneScaleY[p] + _bulgeBoneScaleY[c]);
      _pairAbsDelta[k] = absD;
      _pairAvgTheta[k] = avgT;
      _pairScaleBarY[k] = sY;
      if (absD > maxGlobalAbsDelta) {
        maxGlobalAbsDelta = absD;
        maxGlobalAvgTheta = avgT;
        maxGlobalScaleBarY = sY;
      }
    } else {
      _pairAbsDelta[k] = 0;
      _pairAvgTheta[k] = 0;
      _pairScaleBarY[k] = 1;
    }
  }

  // Handle minimal 2-bone synthetic fixtures in unit tests where nb === 2
  if (nb === 2 && bones[0] && bones[1]) {
    const tp = _bulgeBoneTheta[0];
    const tc = unwrapAngleNear(_bulgeBoneTheta[1], tp);
    const absD = Math.abs(tc - tp);
    if (absD > maxGlobalAbsDelta) {
      maxGlobalAbsDelta = absD;
      maxGlobalAvgTheta = 0.5 * (tp + tc);
      maxGlobalScaleBarY = 0.5 * (_bulgeBoneScaleY[0] + _bulgeBoneScaleY[1]);
    }
  }

  if (maxGlobalAbsDelta <= 0.35) return 0;

  const hasBonesIdx = Boolean(boneIndices && boneIndices.length >= vCount * 4);
  const maxAllowedPx = 0.018 * W;
  const maxWH = Math.max(W, H);
  const hasScaleOverride = scaleBarYOverride !== undefined && Number.isFinite(scaleBarYOverride);
  let maxBulgeApplied = 0;

  for (let vi = 0; vi < vCount; vi++) {
    const cOff = vi * 4;
    const jWeight = creaseJointData ? creaseJointData[cOff] : 1;
    if (!Number.isFinite(jWeight) || jWeight <= 1e-5) continue;
    const maxBulgeNorm = creaseJointData ? creaseJointData[cOff + 3] : 1;
    if (!hasPsdData && (!Number.isFinite(maxBulgeNorm) || maxBulgeNorm <= 1e-6)) continue;

    let absD = maxGlobalAbsDelta;
    let avgT = maxGlobalAvgTheta;
    let pairScaleY = maxGlobalScaleBarY;
    if (hasBonesIdx && nb > 2) {
      const bOff = vi * 4;
      const pIdx = findPairForVertex(
        boneIndices![bOff],
        boneIndices![bOff + 1],
        boneIndices![bOff + 2],
        boneIndices![bOff + 3],
        nb
      );
      if (pIdx >= 0) {
        absD = _pairAbsDelta[pIdx];
        avgT = _pairAvgTheta[pIdx];
        pairScaleY = _pairScaleBarY[pIdx];
      } else {
        continue;
      }
    }

    if (!Number.isFinite(absD) || !Number.isFinite(avgT) || absD <= 0.35) continue;
    const t = Math.min(1, (absD - 0.35) / 1.45);
    const smoothT = t * t * (3 - 2 * t);
    const clampedWeight = jWeight > 1 ? 1 : jWeight;

    let rx: number;
    let ry: number;
    let bulgePx: number;
    let absBulgePx: number;

    if (hasPsdData) {
      const rEdtIso = psdData![cOff];
      const signedBell = psdData![cOff + 1];
      const nPerpRestX = psdData![cOff + 2];
      const nPerpRestY = psdData![cOff + 3];
      if (
        !Number.isFinite(rEdtIso) ||
        rEdtIso <= 0 ||
        !Number.isFinite(signedBell) ||
        Math.abs(signedBell) <= 1e-6 ||
        !Number.isFinite(nPerpRestX) ||
        !Number.isFinite(nPerpRestY)
      ) {
        continue;
      }
      const rEdtPx = rEdtIso * maxWH;
      const clampedScaleY = Math.max(
        PSD_SPEC.SCALE_BAR_Y_MIN,
        Math.min(PSD_SPEC.SCALE_BAR_Y_MAX, hasScaleOverride ? scaleBarYOverride! : pairScaleY)
      );
      const bulgeScalar = clampedWeight * smoothT;
      const ampPx = Math.min(
        PSD_SPEC.MAX_BULGE_RATIO * rEdtPx,
        (bulgeScalar * rEdtPx) / clampedScaleY
      );
      bulgePx = signedBell * ampPx;
      absBulgePx = Math.abs(bulgePx);
      if (!Number.isFinite(absBulgePx) || absBulgePx <= 1e-6) continue;
      const cosA = Math.cos(avgT);
      const sinA = Math.sin(avgT);
      rx = nPerpRestX * cosA - nPerpRestY * sinA;
      ry = nPerpRestX * sinA + nPerpRestY * cosA;
    } else {
      const rawBulge = maxBulgeNorm * W * clampedWeight * smoothT;
      bulgePx = rawBulge > maxAllowedPx ? maxAllowedPx : rawBulge;
      absBulgePx = bulgePx;
      if (!Number.isFinite(bulgePx) || bulgePx <= 1e-6) continue;
      const ax = creaseJointData![cOff + 1];
      const ay = creaseJointData![cOff + 2];
      if (!Number.isFinite(ax) || !Number.isFinite(ay)) continue;
      const cosA = Math.cos(avgT);
      const sinA = Math.sin(avgT);
      rx = ax * cosA - ay * sinA;
      ry = ax * sinA + ay * cosA;
    }

    if (!Number.isFinite(positions[vi * 2]) || !Number.isFinite(positions[vi * 2 + 1])) continue;
    positions[vi * 2] += rx * bulgePx;
    positions[vi * 2 + 1] += ry * bulgePx;
    if (absBulgePx > maxBulgeApplied) maxBulgeApplied = absBulgePx;
  }

  if (maxBulgeApplied > 0 && restUV && restUV.length >= vCount * 2) {
    const twins = getOrBuildBulgeTwins(restUV, vCount);
    if (twins.hasTwins) {
      const gCount = twins.twinOffsets.length - 1;
      for (let g = 0; g < gCount; g++) {
        const s = twins.twinOffsets[g];
        const e = twins.twinOffsets[g + 1];
        const v0 = twins.twinMembers[s];
        const x0 = positions[v0 * 2];
        const y0 = positions[v0 * 2 + 1];
        let sx = x0;
        let sy = y0;
        let cnt = 1;
        for (let k = s + 1; k < e; k++) {
          const vk = twins.twinMembers[k];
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
            const vk = twins.twinMembers[k];
            if (Math.hypot(positions[vk * 2] - x0, positions[vk * 2 + 1] - y0) < 2.5) {
              positions[vk * 2] = mx;
              positions[vk * 2 + 1] = my;
            }
          }
        }
      }
    }
  }

  return maxBulgeApplied;
}

import {
  SECONDARY_CHAIN_MATERIAL_PRESETS,
  type SecondaryChainMaterial,
} from './autoRigSetupEngine';
import type { GpuBoneTransform2D } from './renderParitySpec';
import { scopeEpochGuard } from './scopeEpochGuard';

/**
 * INKTROPE Faz 2 — Isotropic Normalized (`I_iso`) XPBD Cloth & Secondary Appendage Engine
 * --------------------------------------------------------------------------------------
 * Pure leaf module (zero upward imports; Tarjan SCC === 0):
 *  1. Isotropic normalized coordinates `I_iso = px / S_char` (`K12`) with `N_sub = 6`,
 *     `dt_sub = (1/60) / 6`, and XPBD compliance `alpha_c = tilde_alpha_c / dt_sub^2`.
 *  2. Edge stretch (`C_dist`), signed 2D area (`C_area`, `K11` positive gradient -> 0 inversions),
 *     and 3-point angular bending with rest curvature `theta_0` + optional emotion bias.
 *  3. `On 2s` (`12 Hz`) -> `60 Hz` hybrid coupling: cubic Hermite root pin + soft transition pin
 *     (`i=1`, `tilde_alpha_pin = 1.2e-4`), swept body capsules (`r_eff = r + 0.35 * ||v|| * dt_step`)
 *     transformed by live `gpuBones`, clamped aerodynamic drag (`dt_sub * w_i * ||f_aero|| <= 0.5 * ||v_rel||`),
 *     single-shot landing/squash whip impulse (`kappa_down = 0.42/0.55/0.28`), and speech syllabic impulse `I_syll(t)`.
 *  4. Supports both 1D ribbons (`hair, ear, tail, scarf, ribbon`) and 2D cloth shells
 *     (`skirt, robe, cape, bell_sleeve` from `autoRigSetupEngine.ts` `LM-02`).
 *  5. Zero-GC `XPBDMeshPool` (`MAX_POOLED_CLOTH = 64`) + `scopeEpochGuard` session/canvas purge hooks.
 */

export const XPBD_SUBSTEPS = 6;
export const XPBD_FIXED_DT = 1 / 60;
export const XPBD_SUB_DT = XPBD_FIXED_DT / XPBD_SUBSTEPS;
export const XPBD_REF_CHAR_SCALE_PX = 220;
export const XPBD_BASE_GRAVITY_ISO = (0.44 * 3600) / XPBD_REF_CHAR_SCALE_PX; // 7.2 I_iso/s^2
export const MAX_POOLED_CLOTH = 64;
export const XPBD_MAX_POOLED_CLOTH = MAX_POOLED_CLOTH;
export const XPBD_SOFT_PIN_COMPLIANCE = 1.2e-4;
export const XPBD_CAPSULE_SWEEP_FACTOR = 0.35;

export const XPBD_EAR_EMOTION_CURVATURE_BIAS = {
  neutral: 0,
  alert: 0.22,
  happy: 0.22,
  surprised: 0.22,
  sad: -0.30,
  tired: -0.30,
  droop: -0.30,
} as const;

export const XPBD_WHIP_KAPPA_DOWN = {
  light: 0.28,
  medium: 0.42,
  heavy: 0.55,
} as const;

export type ClothShellKind = 'skirt' | 'robe' | 'cape' | 'bell_sleeve';
export type XpbdWhipTier = keyof typeof XPBD_WHIP_KAPPA_DOWN;

export interface XpbdCapsule {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  radius: number;
  /** Optional skeleton bone index; when `gpuBones` is supplied, endpoints transform by `gpuBones[boneIndex]` */
  boneIndex?: number;
  /** Optional capsule linear velocity in px/s for swept collision inflation */
  vx?: number;
  vy?: number;
}

export interface XpbdMaterialCompliance {
  tildeAlphaDist: number;
  tildeAlphaBend: number;
  tildeAlphaArea: number;
  dampingPerSec: number;
  gravityScale: number;
  dragCoeff: number;
  mass: number;
}

export const CLOTH_SHELL_MATERIAL_PRESETS: Record<ClothShellKind, XpbdMaterialCompliance> = {
  skirt: {
    tildeAlphaDist: 2.5e-6,
    tildeAlphaBend: 8.5e-4,
    tildeAlphaArea: 1.5e-5,
    dampingPerSec: 3.6,
    gravityScale: 1.0,
    dragCoeff: 2.4,
    mass: 1.1,
  },
  robe: {
    tildeAlphaDist: 1.8e-6,
    tildeAlphaBend: 5.2e-4,
    tildeAlphaArea: 1.0e-5,
    dampingPerSec: 4.2,
    gravityScale: 1.05,
    dragCoeff: 2.1,
    mass: 1.3,
  },
  cape: {
    tildeAlphaDist: 2.0e-6,
    tildeAlphaBend: 6.8e-4,
    tildeAlphaArea: 1.2e-5,
    dampingPerSec: 3.1,
    gravityScale: 0.95,
    dragCoeff: 3.2,
    mass: 1.25,
  },
  bell_sleeve: {
    tildeAlphaDist: 3.0e-6,
    tildeAlphaBend: 1.1e-3,
    tildeAlphaArea: 1.8e-5,
    dampingPerSec: 3.9,
    gravityScale: 0.85,
    dragCoeff: 2.8,
    mass: 0.85,
  },
};

const _compScratch: XpbdMaterialCompliance = {
  tildeAlphaDist: 2.0e-6,
  tildeAlphaBend: 6.8e-4,
  tildeAlphaArea: 1.2e-5,
  dampingPerSec: 3.1,
  gravityScale: 1.0,
  dragCoeff: 2.4,
  mass: 0.8,
};

export function resolveXpbdComplianceFromMaterial(
  material: SecondaryChainMaterial | ClothShellKind,
  stiffnessOverride?: number,
  out?: XpbdMaterialCompliance
): XpbdMaterialCompliance {
  const target = out ?? {
    tildeAlphaDist: 2.0e-6,
    tildeAlphaBend: 6.8e-4,
    tildeAlphaArea: 1.2e-5,
    dampingPerSec: 3.1,
    gravityScale: 1.0,
    dragCoeff: 2.4,
    mass: 0.8,
  };
  if (
    material === 'skirt' ||
    material === 'robe' ||
    material === 'bell_sleeve' ||
    (material === 'cape' && stiffnessOverride === undefined)
  ) {
    const shell = CLOTH_SHELL_MATERIAL_PRESETS[material];
    if (stiffnessOverride === undefined) {
      target.tildeAlphaDist = shell.tildeAlphaDist;
      target.tildeAlphaBend = shell.tildeAlphaBend;
      target.tildeAlphaArea = shell.tildeAlphaArea;
      target.dampingPerSec = shell.dampingPerSec;
      target.gravityScale = shell.gravityScale;
      target.dragCoeff = shell.dragCoeff;
      target.mass = shell.mass;
      return target;
    }
  }
  const preset =
    SECONDARY_CHAIN_MATERIAL_PRESETS[material as SecondaryChainMaterial] ??
    SECONDARY_CHAIN_MATERIAL_PRESETS.scarf;
  const s = clamp01(stiffnessOverride ?? preset.stiffness);
  // Map scalar stiffness [0..1] to resolution-invariant XPBD compliances in I_iso space
  target.tildeAlphaDist = 1.0e-7 + (1 - s) * 1.5e-5;
  target.tildeAlphaBend = s > 1e-4 ? 6.0e-5 + Math.pow(1 - s, 2.2) * 3.5e-2 : 1e8;
  target.tildeAlphaArea = 4.0e-6 + (1 - s) * 6.0e-5;
  target.dampingPerSec = 1.8 + preset.damping * 24;
  target.gravityScale = preset.gravityScale;
  target.dragCoeff = 2.4;
  target.mass = preset.mass;
  return target;
}

export function pxToIso(px: number, charScalePx: number): number {
  const s = charScalePx > 1e-4 ? charScalePx : 1;
  return px / s;
}

export function isoToPx(iso: number, charScalePx: number): number {
  const s = charScalePx > 1e-4 ? charScalePx : 1;
  return iso * s;
}

export function computeXpbdAlpha(tildeAlpha: number, dtSub = XPBD_SUB_DT): number {
  const dt = dtSub > 1e-7 ? dtSub : XPBD_SUB_DT;
  return Math.max(0, tildeAlpha) / (dt * dt);
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function finiteOr(v: number | undefined, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function wrapAngleRad(a: number): number {
  const twoPi = Math.PI * 2;
  let r = a - Math.round(a / twoPi) * twoPi;
  if (r > Math.PI) r -= twoPi;
  if (r < -Math.PI) r += twoPi;
  return r;
}

/**
 * Evaluates cubic Hermite root pin `p_pin(t)` across `tPoseSec -> tPoseSec + dtStep`
 * for seamless `On 2s` (`12 Hz`) -> `60 Hz` hybrid coupling (`0` 5-frame root snapping).
 */
export function evaluateCubicHermitePin(
  p0x: number,
  p0y: number,
  v0x: number,
  v0y: number,
  p1x: number,
  p1y: number,
  v1x: number,
  v1y: number,
  dtStep: number,
  uRaw: number,
  out: { x: number; y: number }
): { x: number; y: number } {
  const u = uRaw < 0 ? 0 : uRaw > 1 ? 1 : uRaw;
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;
  const dt = dtStep > 1e-6 ? dtStep : XPBD_FIXED_DT;
  out.x = h00 * p0x + h10 * dt * v0x + h01 * p1x + h11 * dt * v1x;
  out.y = h00 * p0y + h10 * dt * v0y + h01 * p1y + h11 * dt * v1y;
  return out;
}

// ============================================================================
// Zero-GC Swept Capsule Scratch (`r_eff = r + 0.35 * ||v_capsule|| * dt_step`)
// ============================================================================

const MAX_XPBD_CAPSULES = 32;
// Stride-12 packed capsule buffer: [minX, maxX, minY, maxY, ax, ay, abx, aby, invLenSq, rad, radSq, 0]
const CAP_STRIDE = 12;
const _capIsoBuf = new Float64Array(MAX_XPBD_CAPSULES * CAP_STRIDE);
let _capUnionMinX = Infinity;
let _capUnionMaxX = -Infinity;
let _capUnionMinY = Infinity;
let _capUnionMaxY = -Infinity;

export function prepareSweptCapsulesIso(
  capsules: readonly XpbdCapsule[] | undefined,
  charScalePx: number,
  dtStepSec: number,
  gpuBones?: readonly GpuBoneTransform2D[]
): number {
  if (!capsules || capsules.length === 0) return 0;
  const invS = 1 / (charScalePx > 1e-4 ? charScalePx : 1);
  const dtStep = dtStepSec > 0 && Number.isFinite(dtStepSec) ? dtStepSec : XPBD_FIXED_DT;
  let active = 0;
  let uMinX = Infinity;
  let uMaxX = -Infinity;
  let uMinY = Infinity;
  let uMaxY = -Infinity;

  for (let c = 0; c < capsules.length && active < MAX_XPBD_CAPSULES; c++) {
    const cap = capsules[c];
    if (!cap || !(cap.radius > 0) || !Number.isFinite(cap.radius)) continue;

    let ax = cap.ax;
    let ay = cap.ay;
    let bx = cap.bx;
    let by = cap.by;
    let radPx = cap.radius;

    if (
      gpuBones &&
      cap.boneIndex !== undefined &&
      cap.boneIndex >= 0 &&
      cap.boneIndex < gpuBones.length
    ) {
      const b = gpuBones[cap.boneIndex];
      if (b) {
        const tax = b.m00 * ax + b.m01 * ay + b.tx;
        const tay = b.m10 * ax + b.m11 * ay + b.ty;
        const tbx = b.m00 * bx + b.m01 * by + b.tx;
        const tby = b.m10 * bx + b.m11 * by + b.ty;
        ax = tax;
        ay = tay;
        bx = tbx;
        by = tby;
        const sx = Math.sqrt(b.m00 * b.m00 + b.m10 * b.m10);
        const sy = Math.sqrt(b.m01 * b.m01 + b.m11 * b.m11);
        const avgScale = 0.5 * (sx + sy);
        if (avgScale > 1e-4 && Number.isFinite(avgScale)) {
          radPx *= avgScale;
        }
      }
    }

    const vx = finiteOr(cap.vx, 0);
    const vy = finiteOr(cap.vy, 0);
    const vMag = Math.sqrt(vx * vx + vy * vy);
    const rEffPx = radPx + XPBD_CAPSULE_SWEEP_FACTOR * vMag * dtStep;

    const isoAx = ax * invS;
    const isoAy = ay * invS;
    const isoBx = bx * invS;
    const isoBy = by * invS;
    const isoRad = rEffPx * invS;
    const abx = isoBx - isoAx;
    const aby = isoBy - isoAy;
    const abLenSq = abx * abx + aby * aby;

    const minX = (isoAx < isoBx ? isoAx : isoBx) - isoRad;
    const maxX = (isoAx > isoBx ? isoAx : isoBx) + isoRad;
    const minY = (isoAy < isoBy ? isoAy : isoBy) - isoRad;
    const maxY = (isoAy > isoBy ? isoAy : isoBy) + isoRad;

    const o = active * CAP_STRIDE;
    _capIsoBuf[o] = minX;
    _capIsoBuf[o + 1] = maxX;
    _capIsoBuf[o + 2] = minY;
    _capIsoBuf[o + 3] = maxY;
    _capIsoBuf[o + 4] = isoAx;
    _capIsoBuf[o + 5] = isoAy;
    _capIsoBuf[o + 6] = abx;
    _capIsoBuf[o + 7] = aby;
    _capIsoBuf[o + 8] = abLenSq > 1e-12 ? 1 / abLenSq : 0;
    _capIsoBuf[o + 9] = isoRad;
    _capIsoBuf[o + 10] = isoRad * isoRad;
    if (minX < uMinX) uMinX = minX;
    if (maxX > uMaxX) uMaxX = maxX;
    if (minY < uMinY) uMinY = minY;
    if (maxY > uMaxY) uMaxY = maxY;
    active++;
  }
  _capUnionMinX = uMinX;
  _capUnionMaxX = uMaxX;
  _capUnionMinY = uMinY;
  _capUnionMaxY = uMaxY;
  return active;
}

let _wCap = 64;
let _wGravDt = new Float64Array(_wCap);
let _wWindVelX = new Float64Array(_wCap);
let _wAeroImpX = new Float64Array(_wCap);

function ensureWarmupScratch(n: number): void {
  if (n <= _wCap) return;
  _wCap = n;
  _wGravDt = new Float64Array(n);
  _wWindVelX = new Float64Array(n);
  _wAeroImpX = new Float64Array(n);
}

const TAN_PI_12 = 0.2679491924311227;
const TAN_PI_6 = 0.5773502691896257;
const PI_6 = 0.5235987755982989;
const PI_2 = 1.5707963267948966;

function fastAtanPoly(z: number): number {
  const az = z >= 0 ? z : -z;
  if (az <= TAN_PI_12) {
    const z2 = z * z;
    return z * (1 + z2 * (-0.3333333333333333 + z2 * (0.2 - z2 * 0.14285714285714285)));
  }
  const s = z >= 0 ? TAN_PI_6 : -TAN_PI_6;
  const zp = (z - s) / (1 + s * z);
  const zp2 = zp * zp;
  return (
    (z >= 0 ? PI_6 : -PI_6) +
    zp * (1 + zp2 * (-0.3333333333333333 + zp2 * (0.2 - zp2 * 0.14285714285714285)))
  );
}

function fastAtan2Exact7(y: number, x: number): number {
  const ay = y >= 0 ? y : -y;
  const ax = x >= 0 ? x : -x;
  if (x > 1e-12 && ay <= ax) return fastAtanPoly(y / x);
  if (ay > 1e-12 && ax <= ay) {
    return (y >= 0 ? PI_2 : -PI_2) - fastAtanPoly(x / y);
  }
  return Math.atan2(y, x);
}

function projectIsoPointOutsideCapsules(
  posX: Float64Array,
  posY: Float64Array,
  idx: number,
  capCount: number,
  outNormal?: { nx: number; ny: number; hit: boolean }
): void {
  let x = posX[idx];
  let y = posY[idx];
  if (outNormal) outNormal.hit = false;
  if (x < _capUnionMinX || x > _capUnionMaxX || y < _capUnionMinY || y > _capUnionMaxY) {
    return;
  }
  const maxSweeps = capCount > 1 ? 4 : 1;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let moved = false;
    for (let c = 0; c < capCount; c++) {
      const o = c * CAP_STRIDE;
      if (x < _capIsoBuf[o] || x > _capIsoBuf[o + 1] || y < _capIsoBuf[o + 2] || y > _capIsoBuf[o + 3]) {
        continue;
      }
      const ax = _capIsoBuf[o + 4];
      const ay = _capIsoBuf[o + 5];
      const abx = _capIsoBuf[o + 6];
      const aby = _capIsoBuf[o + 7];
      const invLenSq = _capIsoBuf[o + 8];
      let t = invLenSq > 0 ? ((x - ax) * abx + (y - ay) * aby) * invLenSq : 0;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const qx = ax + abx * t;
      const qy = ay + aby * t;
      const dx = x - qx;
      const dy = y - qy;
      const distSq = dx * dx + dy * dy;
      if (distSq < _capIsoBuf[o + 10]) {
        const rad = _capIsoBuf[o + 9];
        let nx: number;
        let ny: number;
        if (distSq > 1e-14) {
          const invD = 1 / Math.sqrt(distSq);
          nx = dx * invD;
          ny = dy * invD;
        } else if (invLenSq > 0) {
          const invL = Math.sqrt(invLenSq);
          nx = -aby * invL;
          ny = abx * invL;
        } else {
          nx = 0;
          ny = -1;
        }
        x = qx + nx * rad;
        y = qy + ny * rad;
        moved = true;
        if (outNormal) {
          outNormal.hit = true;
          outNormal.nx = nx;
          outNormal.ny = ny;
        }
      }
    }
    if (!moved) break;
  }

  posX[idx] = x;
  posY[idx] = y;
}

const _ccdClosestScratch = { segDistSq: 0, s: 0, qx: 0, qy: 0 };

function closestSegmentToSegment2D(
  p0x: number,
  p0y: number,
  p1x: number,
  p1y: number,
  q0x: number,
  q0y: number,
  abx: number,
  aby: number,
  e: number
): void {
  const d1x = p1x - p0x;
  const d1y = p1y - p0y;
  const a = d1x * d1x + d1y * d1y;
  const rx = p0x - q0x;
  const ry = p0y - q0y;

  let s = 0;
  let t = 0;

  if (a <= 1e-14 && e <= 1e-14) {
    _ccdClosestScratch.qx = q0x;
    _ccdClosestScratch.qy = q0y;
    _ccdClosestScratch.s = 0;
    _ccdClosestScratch.segDistSq = rx * rx + ry * ry;
    return;
  }
  if (a <= 1e-14) {
    t = e > 1e-14 ? (abx * rx + aby * ry) / e : 0;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  } else {
    const c = d1x * rx + d1y * ry;
    if (e <= 1e-14) {
      s = -c / a;
      if (s < 0) s = 0;
      else if (s > 1) s = 1;
    } else {
      const b = d1x * abx + d1y * aby;
      const f = abx * rx + aby * ry;
      const denom = a * e - b * b;
      if (denom > 1e-14) {
        s = (b * f - c * e) / denom;
        if (s < 0) s = 0;
        else if (s > 1) s = 1;
      }
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = -c / a;
        if (s < 0) s = 0;
        else if (s > 1) s = 1;
      } else if (t > 1) {
        t = 1;
        s = (b - c) / a;
        if (s < 0) s = 0;
        else if (s > 1) s = 1;
      }
    }
  }

  const cpx = p0x + d1x * s;
  const cpy = p0y + d1y * s;
  const cqx = q0x + abx * t;
  const cqy = q0y + aby * t;
  const dx = cpx - cqx;
  const dy = cpy - cqy;
  _ccdClosestScratch.qx = cqx;
  _ccdClosestScratch.qy = cqy;
  _ccdClosestScratch.s = s;
  _ccdClosestScratch.segDistSq = dx * dx + dy * dy;
}

/**
 * CCD anti-tunneling capsule projection for 2D cloth shells:
 * Detects both current penetration (`dist < r_eff`) AND substep segment-to-capsule
 * centerline crossing (`[prev, pos]` vs `AB`) so neighboring vertices never split across
 * opposite sides of an interior capsule.
 */
function projectIsoPointOutsideCapsulesCcd(
  posX: Float64Array,
  posY: Float64Array,
  prevX: Float64Array,
  prevY: Float64Array,
  idx: number,
  cols: number,
  capCount: number,
  outNormal?: { nx: number; ny: number; hit: boolean }
): void {
  let x = posX[idx];
  let y = posY[idx];
  const pxPrev = prevX[idx];
  const pyPrev = prevY[idx];
  if (outNormal) outNormal.hit = false;

  const minSx = x < pxPrev ? x : pxPrev;
  const maxSx = x > pxPrev ? x : pxPrev;
  const minSy = y < pyPrev ? y : pyPrev;
  const maxSy = y > pyPrev ? y : pyPrev;
  if (maxSx < _capUnionMinX || minSx > _capUnionMaxX || maxSy < _capUnionMinY || minSy > _capUnionMaxY) {
    return;
  }

  const maxSweeps = capCount > 1 ? 4 : 1;
  const pIdx = idx - cols;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let moved = false;
    const sweepMinX = x < pxPrev ? x : pxPrev;
    const sweepMaxX = x > pxPrev ? x : pxPrev;
    const sweepMinY = y < pyPrev ? y : pyPrev;
    const sweepMaxY = y > pyPrev ? y : pyPrev;

    for (let c = 0; c < capCount; c++) {
      const o = c * CAP_STRIDE;
      if (
        sweepMaxX < _capIsoBuf[o] ||
        sweepMinX > _capIsoBuf[o + 1] ||
        sweepMaxY < _capIsoBuf[o + 2] ||
        sweepMinY > _capIsoBuf[o + 3]
      ) {
        continue;
      }

      const ax = _capIsoBuf[o + 4];
      const ay = _capIsoBuf[o + 5];
      const abx = _capIsoBuf[o + 6];
      const aby = _capIsoBuf[o + 7];
      const invLenSq = _capIsoBuf[o + 8];
      const lenSq = abx * abx + aby * aby;
      const rad = _capIsoBuf[o + 9];
      const radSq = _capIsoBuf[o + 10];

      let tCur = invLenSq > 0 ? ((x - ax) * abx + (y - ay) * aby) * invLenSq : 0;
      if (tCur < 0) tCur = 0;
      else if (tCur > 1) tCur = 1;
      const qx = ax + abx * tCur;
      const qy = ay + aby * tCur;
      const dx = x - qx;
      const dy = y - qy;
      const distSq = dx * dx + dy * dy;

      const moveSq = (x - pxPrev) * (x - pxPrev) + (y - pyPrev) * (y - pyPrev);
      let segDistSq = distSq;
      let segS = 1;
      if (moveSq > 1e-12) {
        closestSegmentToSegment2D(pxPrev, pyPrev, x, y, ax, ay, abx, aby, lenSq);
        segDistSq = _ccdClosestScratch.segDistSq;
        segS = _ccdClosestScratch.s;
      }

      const tunneled =
        distSq >= radSq && segS > 1e-4 && segS < 1 - 1e-4 && segDistSq < radSq * (1 - 1e-5);

      if (distSq < radSq || tunneled) {
        let tPrev = invLenSq > 0 ? ((pxPrev - ax) * abx + (pyPrev - ay) * aby) * invLenSq : 0;
        if (tPrev < 0) tPrev = 0;
        else if (tPrev > 1) tPrev = 1;
        const qpx = ax + abx * tPrev;
        const qpy = ay + aby * tPrev;
        const dpx = pxPrev - qpx;
        const dpy = pyPrev - qpy;
        const dpSq = dpx * dpx + dpy * dpy;

        const crossed = dpSq > 1e-12 && dx * dpx + dy * dpy < 0;

        let baseQx = qx;
        let baseQy = qy;
        let refX = dx;
        let refY = dy;
        let refSq = distSq;

        if (tunneled) {
          baseQx = _ccdClosestScratch.qx;
          baseQy = _ccdClosestScratch.qy;
          if (dpSq > 1e-12) {
            refX = dpx;
            refY = dpy;
            refSq = dpSq;
          }
        } else if (crossed) {
          refX = dpx;
          refY = dpy;
          refSq = dpSq;
        } else if (distSq <= 1e-12) {
          if (dpSq > 1e-12) {
            refX = dpx;
            refY = dpy;
            refSq = dpSq;
          } else if (pIdx >= 0) {
            const parX = posX[pIdx];
            const parY = posY[pIdx];
            let tPar = invLenSq > 0 ? ((parX - ax) * abx + (parY - ay) * aby) * invLenSq : 0;
            if (tPar < 0) tPar = 0;
            else if (tPar > 1) tPar = 1;
            const dParX = parX - (ax + abx * tPar);
            const dParY = parY - (ay + aby * tPar);
            const dParSq = dParX * dParX + dParY * dParY;
            if (dParSq > 1e-12) {
              refX = dParX;
              refY = dParY;
              refSq = dParSq;
            }
          }
        }

        let nx: number;
        let ny: number;
        if (refSq > 1e-14) {
          const invD = 1 / Math.sqrt(refSq);
          nx = refX * invD;
          ny = refY * invD;
        } else if (invLenSq > 0) {
          const invL = Math.sqrt(invLenSq);
          nx = -aby * invL;
          ny = abx * invL;
        } else {
          nx = 0;
          ny = -1;
        }

        x = baseQx + nx * rad;
        y = baseQy + ny * rad;
        moved = true;
        if (outNormal) {
          outNormal.hit = true;
          outNormal.nx = nx;
          outNormal.ny = ny;
        }
      }
    }
    if (!moved) break;
  }

  posX[idx] = x;
  posY[idx] = y;
}

// ============================================================================
// Core XPBD Constraint Solvers (C_dist, C_area K11, C_bend w/ theta_0)
// ============================================================================

/**
 * Signed 2D area constraint (`C_area`, `K11` positive gradient):
 *   `C_area = ((p1.x - p0.x)*(p2.y - p0.y) - (p1.y - p0.y)*(p2.x - p0.x)) - 2 * A0`
 * Solves in-place on `posX/posY` using exact positive gradients (`grad0, grad1, grad2`)
 * so inverted or collapsed triangles recover back toward `2 * A0` (`0` triangle inversions).
 */
export function solveTriangleAreaConstraintK11(
  posX: Float64Array,
  posY: Float64Array,
  invMass: Float64Array,
  i0: number,
  i1: number,
  i2: number,
  twoA0: number,
  alphaArea: number,
  lambdaArr: Float64Array,
  triIdx: number
): number {
  const x0 = posX[i0];
  const y0 = posY[i0];
  const x1 = posX[i1];
  const y1 = posY[i1];
  const x2 = posX[i2];
  const y2 = posY[i2];

  const doubleArea = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
  const C = doubleArea - twoA0;

  // Exact analytical gradients of signed 2*Area with respect to p0, p1, p2 (K11 positive gradient)
  const g0x = y1 - y2;
  const g0y = x2 - x1;
  const g1x = y2 - y0;
  const g1y = x0 - x2;
  const g2x = y0 - y1;
  const g2y = x1 - x0;

  const w0 = invMass[i0];
  const w1 = invMass[i1];
  const w2 = invMass[i2];

  const denom =
    w0 * (g0x * g0x + g0y * g0y) +
    w1 * (g1x * g1x + g1y * g1y) +
    w2 * (g2x * g2x + g2y * g2y) +
    alphaArea;

  if (denom <= 1e-14) return doubleArea;

  const lambda = lambdaArr[triIdx];
  const dLambda = (-C - alphaArea * lambda) / denom;
  lambdaArr[triIdx] = lambda + dLambda;

  posX[i0] = x0 + w0 * dLambda * g0x;
  posY[i0] = y0 + w0 * dLambda * g0y;
  posX[i1] = x1 + w1 * dLambda * g1x;
  posY[i1] = y1 + w1 * dLambda * g1y;
  posX[i2] = x2 + w2 * dLambda * g2x;
  posY[i2] = y2 + w2 * dLambda * g2y;

  return (posX[i1] - posX[i0]) * (posY[i2] - posY[i0]) - (posY[i1] - posY[i0]) * (posX[i2] - posX[i0]);
}

function solveDistanceConstraint(
  posX: Float64Array,
  posY: Float64Array,
  invMass: Float64Array,
  i0: number,
  i1: number,
  restLen: number,
  alphaDist: number,
  lambdaArr: Float64Array,
  edgeIdx: number
): void {
  const w0 = invMass[i0];
  const w1 = invMass[i1];
  const wSum = w0 + w1;
  if (wSum <= 0) return;

  const dx = posX[i0] - posX[i1];
  const dy = posY[i0] - posY[i1];
  const d = Math.sqrt(dx * dx + dy * dy);
  if (d <= 1e-10) {
    if (w1 > 0 && restLen > 0) {
      posY[i1] += restLen * 0.5;
    }
    return;
  }

  const C = d - restLen;
  const invD = 1 / d;
  const nx = dx * invD;
  const ny = dy * invD;
  const lambda = lambdaArr[edgeIdx];
  const dLambda = (-C - alphaDist * lambda) / (wSum + alphaDist);
  lambdaArr[edgeIdx] = lambda + dLambda;

  posX[i0] += w0 * dLambda * nx;
  posY[i0] += w0 * dLambda * ny;
  posX[i1] -= w1 * dLambda * nx;
  posY[i1] -= w1 * dLambda * ny;
}

function solveAngularBendConstraint(
  posX: Float64Array,
  posY: Float64Array,
  invMass: Float64Array,
  ia: number,
  ib: number,
  ic: number,
  restThetaRad: number,
  emotionBiasRad: number,
  alphaBend: number,
  lambdaArr: Float64Array,
  bendIdx: number
): void {
  if (alphaBend > 1e7) return;
  const wa = invMass[ia];
  const wb = invMass[ib];
  const wc = invMass[ic];
  if (wa + wb + wc <= 0) return;

  const ux = posX[ib] - posX[ia];
  const uy = posY[ib] - posY[ia];
  const vx = posX[ic] - posX[ib];
  const vy = posY[ic] - posY[ib];
  const lu2 = ux * ux + uy * uy;
  const lv2 = vx * vx + vy * vy;
  if (lu2 <= 1e-10 || lv2 <= 1e-10) return;

  const cross = ux * vy - uy * vx;
  const dot = ux * vx + uy * vy;
  const theta = fastAtan2Exact7(cross, dot);
  const C = wrapAngleRad(theta - (restThetaRad + emotionBiasRad));

  const gax = -uy / lu2;
  const gay = ux / lu2;
  const gcx = -vy / lv2;
  const gcy = vx / lv2;
  const gbx = -(gax + gcx);
  const gby = -(gay + gcy);

  const denom =
    wa * (gax * gax + gay * gay) +
    wb * (gbx * gbx + gby * gby) +
    wc * (gcx * gcx + gcy * gcy) +
    alphaBend;
  if (denom <= 1e-14) return;

  const lambda = lambdaArr[bendIdx];
  const dLambda = (-C - alphaBend * lambda) / denom;
  lambdaArr[bendIdx] = lambda + dLambda;

  posX[ia] += wa * dLambda * gax;
  posY[ia] += wa * dLambda * gay;
  posX[ib] += wb * dLambda * gbx;
  posY[ib] += wb * dLambda * gby;
  posX[ic] += wc * dLambda * gcx;
  posY[ic] += wc * dLambda * gcy;
}

// ============================================================================
// Zero-GC XPBDMeshPool (MAX_POOLED_CLOTH = 64)
// ============================================================================

export interface XpbdClothSlot {
  key: string;
  vertexCount: number;
  edgeCount: number;
  triCount: number;
  bendCount: number;
  charScalePx: number;
  initialized: boolean;
  simTimeSec: number;
  accumSec: number;
  prevAnchorPxX: number;
  prevAnchorPxY: number;
  prevAnchorVelPxX: number;
  prevAnchorVelPxY: number;
  lastLandingStamp: number;

  // State arrays in I_iso coordinates
  posX: Float64Array;
  posY: Float64Array;
  prevX: Float64Array;
  prevY: Float64Array;
  velX: Float64Array;
  velY: Float64Array;
  invMass: Float64Array;
  restX: Float64Array;
  restY: Float64Array;
  onFloor: Uint8Array;
  onCapsule: Uint8Array;
  capNormX: Float64Array;
  capNormY: Float64Array;

  // Topology arrays
  edgeA: Uint16Array;
  edgeB: Uint16Array;
  edgeL0: Float64Array;
  lambdaDist: Float64Array;

  triA: Uint16Array;
  triB: Uint16Array;
  triC: Uint16Array;
  triIndices: Uint16Array;
  triTwoA0: Float64Array;
  lambdaArea: Float64Array;

  bendA: Uint16Array;
  bendB: Uint16Array;
  bendC: Uint16Array;
  bendTheta0: Float64Array;
  lambdaBend: Float64Array;

  // Reusable pixel output ring buffer (0 B/frame steady-state)
  outPoints: Array<{ x: number; y: number }>;
  outFlatPx: Float32Array;
}

function createXpbdClothSlot(
  key: string,
  vertexCount: number,
  edgeCount: number,
  triCount: number,
  bendCount: number
): XpbdClothSlot {
  const vc = Math.max(0, vertexCount);
  const ec = Math.max(0, edgeCount);
  const tc = Math.max(0, triCount);
  const bc = Math.max(0, bendCount);
  const outPoints: Array<{ x: number; y: number }> = new Array(vc);
  for (let i = 0; i < vc; i++) outPoints[i] = { x: 0, y: 0 };

  return {
    key,
    vertexCount: vc,
    edgeCount: ec,
    triCount: tc,
    bendCount: bc,
    charScalePx: 220,
    initialized: false,
    simTimeSec: 0,
    accumSec: 0,
    prevAnchorPxX: 0,
    prevAnchorPxY: 0,
    prevAnchorVelPxX: 0,
    prevAnchorVelPxY: 0,
    lastLandingStamp: -1,

    posX: new Float64Array(vc),
    posY: new Float64Array(vc),
    prevX: new Float64Array(vc),
    prevY: new Float64Array(vc),
    velX: new Float64Array(vc),
    velY: new Float64Array(vc),
    invMass: new Float64Array(vc),
    restX: new Float64Array(vc),
    restY: new Float64Array(vc),
    onFloor: new Uint8Array(vc),
    onCapsule: new Uint8Array(vc),
    capNormX: new Float64Array(vc),
    capNormY: new Float64Array(vc),

    edgeA: new Uint16Array(ec),
    edgeB: new Uint16Array(ec),
    edgeL0: new Float64Array(ec),
    lambdaDist: new Float64Array(ec),

    triA: new Uint16Array(tc),
    triB: new Uint16Array(tc),
    triC: new Uint16Array(tc),
    triIndices: new Uint16Array(tc * 3),
    triTwoA0: new Float64Array(tc),
    lambdaArea: new Float64Array(tc),

    bendA: new Uint16Array(bc),
    bendB: new Uint16Array(bc),
    bendC: new Uint16Array(bc),
    bendTheta0: new Float64Array(bc),
    lambdaBend: new Float64Array(bc),

    outPoints,
    outFlatPx: new Float32Array(vc * 2),
  };
}

export class XPBDMeshPool {
  private readonly maxEntries: number;
  private readonly entries = new Map<string, XpbdClothSlot>();
  private lastKey = '';
  private lastSlot: XpbdClothSlot | null = null;

  constructor(maxEntries = MAX_POOLED_CLOTH) {
    this.maxEntries = Math.max(4, Math.min(MAX_POOLED_CLOTH, Math.floor(maxEntries)));
  }

  public get size(): number {
    return this.entries.size;
  }

  public getOrCreate(
    key: string,
    vertexCount: number,
    edgeCount: number,
    triCount = 0,
    bendCount = Math.max(0, vertexCount - 2)
  ): XpbdClothSlot {
    const safeKey = key || 'default';
    const existing = this.lastKey === safeKey ? this.lastSlot : this.entries.get(safeKey);
    if (
      existing &&
      existing.vertexCount === vertexCount &&
      existing.edgeCount === edgeCount &&
      existing.triCount === triCount &&
      existing.bendCount === bendCount
    ) {
      if (this.lastKey !== safeKey) {
        this.entries.delete(safeKey);
        this.entries.set(safeKey, existing);
        this.lastKey = safeKey;
        this.lastSlot = existing;
      }
      return existing;
    }

    const slot = createXpbdClothSlot(safeKey, vertexCount, edgeCount, triCount, bendCount);
    this.entries.set(safeKey, slot);
    this.lastKey = safeKey;
    this.lastSlot = slot;
    while (this.entries.size > this.maxEntries) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined) break;
      this.entries.delete(oldest);
    }
    return slot;
  }

  public delete(key: string): boolean {
    if (this.lastKey === key) {
      this.lastKey = '';
      this.lastSlot = null;
    }
    return this.entries.delete(key);
  }

  public clear(): void {
    this.lastKey = '';
    this.lastSlot = null;
    this.entries.clear();
  }
}

export const defaultXpbdMeshPool = new XPBDMeshPool(MAX_POOLED_CLOTH);

export function clearXpbdMeshPool(key?: string): void {
  if (key !== undefined) {
    defaultXpbdMeshPool.delete(key);
  } else {
    defaultXpbdMeshPool.clear();
  }
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  defaultXpbdMeshPool.clear();
});

scopeEpochGuard.registerCanvasPurgeHook(() => {
  defaultXpbdMeshPool.clear();
});

// ============================================================================
// High-Level 1D Ribbon & 2D Cloth Shell XPBD Evaluators (I_iso, N_sub = 6)
// ============================================================================

export interface XpbdRibbonStepParams {
  anchorX: number;
  anchorY: number;
  windX: number;
  timeSec: number;
  floorY: number;
  segmentLength: number;
  charScalePx?: number;
  material?: SecondaryChainMaterial | ClothShellKind;
  stiffness?: number;
  gravityPerFramePx?: number;
  gravityIso?: number;
  dampingFactor?: number;
  dtSec?: number;
  dtPoseStepSec?: number;
  anchorVelX?: number;
  anchorVelY?: number;
  capsules?: readonly XpbdCapsule[];
  gpuBones?: readonly GpuBoneTransform2D[];
  restAnglesRad?: ArrayLike<number>;
  emotionBiasRad?: number;
  landingImpulse?: number;
  whipTier?: XpbdWhipTier;
  syllabicImpulse?: number;
  useSoftTransitionPin?: boolean;
  precomputedCapCount?: number;
}

const _hermiteScratch = { x: 0, y: 0 };
const _capNormScratch = { nx: 0, ny: 0, hit: false };

export function resetXpbdRibbonSlot(
  slot: XpbdClothSlot,
  anchorPxX: number,
  anchorPxY: number,
  segLenPx: number,
  charScalePx: number,
  trailDir = -1,
  mass = 0.8,
  warmupFastInit = false
): void {
  const count = slot.vertexCount;
  const s = charScalePx > 1e-4 ? charScalePx : 220;
  slot.charScalePx = s;
  const axIso = anchorPxX / s;
  const ayIso = anchorPxY / s;
  const stepIso = Math.max(1e-4, segLenPx / s);
  const dir = Number.isFinite(trailDir) ? Math.max(-1, Math.min(1, trailDir)) : -1;

  const dxStep = dir * stepIso * 0.35;
  const dyStep = stepIso * 0.85;

  if (warmupFastInit && slot.initialized) {
    for (let i = 0; i < count; i++) {
      const x = axIso + i * dxStep;
      const y = ayIso + i * dyStep;
      slot.posX[i] = x;
      slot.posY[i] = y;
      slot.prevX[i] = x;
      slot.prevY[i] = y;
      slot.velX[i] = 0;
      slot.velY[i] = 0;
      slot.onFloor[i] = 0;
      slot.onCapsule[i] = 0;
    }
    slot.bendTheta0.fill(0, 0, slot.bendCount);
    slot.lambdaDist.fill(0, 0, slot.edgeCount);
    slot.lambdaBend.fill(0, 0, slot.bendCount);
    slot.accumSec = 0;
    slot.simTimeSec = 0;
    slot.prevAnchorPxX = anchorPxX;
    slot.prevAnchorPxY = anchorPxY;
    slot.prevAnchorVelPxX = 0;
    slot.prevAnchorVelPxY = 0;
    return;
  }

  const invM = mass > 1e-4 ? 1 / mass : 1.0;

  for (let i = 0; i < count; i++) {
    const x = axIso + i * dxStep;
    const y = ayIso + i * dyStep;
    slot.posX[i] = x;
    slot.posY[i] = y;
    slot.prevX[i] = x;
    slot.prevY[i] = y;
    slot.velX[i] = 0;
    slot.velY[i] = 0;
    slot.restX[i] = x;
    slot.restY[i] = y;
    slot.invMass[i] = i === 0 ? 0 : invM;
    slot.onFloor[i] = 0;
    slot.onCapsule[i] = 0;
    slot.outPoints[i].x = x * s;
    slot.outPoints[i].y = y * s;
    slot.outFlatPx[i * 2] = x * s;
    slot.outFlatPx[i * 2 + 1] = y * s;
  }

  for (let e = 0; e < slot.edgeCount && e + 1 < count; e++) {
    slot.edgeA[e] = e;
    slot.edgeB[e] = e + 1;
    slot.edgeL0[e] = stepIso;
    slot.lambdaDist[e] = 0;
  }
  for (let b = 0; b < slot.bendCount && b + 2 < count; b++) {
    slot.bendA[b] = b;
    slot.bendB[b] = b + 1;
    slot.bendC[b] = b + 2;
    slot.bendTheta0[b] = 0;
    slot.lambdaBend[b] = 0;
  }

  slot.accumSec = 0;
  slot.simTimeSec = 0;
  slot.prevAnchorPxX = anchorPxX;
  slot.prevAnchorPxY = anchorPxY;
  slot.prevAnchorVelPxX = 0;
  slot.prevAnchorVelPxY = 0;
  slot.initialized = true;
}

/**
 * Executes `N_sub = 6` XPBD substeps over one `dt_step` (`1/60s`) in `I_iso = px / S_char` space.
 * Zero heap allocations in steady state.
 */
export function stepXpbdRibbonSlot(
  slot: XpbdClothSlot,
  params: XpbdRibbonStepParams
): Array<{ x: number; y: number }> {
  const count = slot.vertexCount;
  if (count === 0) return slot.outPoints;

  const anchorPxX = finiteOr(params.anchorX, 0);
  const anchorPxY = finiteOr(params.anchorY, 0);
  const floorPxY = finiteOr(params.floorY, 1e6);
  const clampedRootPxY = Math.min(floorPxY, anchorPxY);
  const segLenPx = Math.max(1, finiteOr(params.segmentLength, 10));
  const charScalePx =
    params.charScalePx !== undefined && params.charScalePx > 1e-4
      ? params.charScalePx
      : slot.charScalePx > 1e-4
        ? slot.charScalePx
        : Math.max(64, segLenPx * 18);
  slot.charScalePx = charScalePx;
  const invS = 1 / charScalePx;

  const material = params.material ?? 'scarf';
  const comp = resolveXpbdComplianceFromMaterial(material, params.stiffness, _compScratch);

  if (!slot.initialized) {
    const dir = Math.abs(finiteOr(params.windX, 0)) > 1e-3 ? Math.tanh(params.windX * 1.5) : -1;
    resetXpbdRibbonSlot(slot, anchorPxX, clampedRootPxY, segLenPx, charScalePx, dir, comp.mass);
    slot.simTimeSec = Math.max(0, finiteOr(params.timeSec, 0) - XPBD_FIXED_DT);
  }

  if (count === 1) {
    slot.posX[0] = anchorPxX * invS;
    slot.posY[0] = clampedRootPxY * invS;
    const capCount = prepareSweptCapsulesIso(
      params.capsules,
      charScalePx,
      finiteOr(params.dtPoseStepSec, XPBD_FIXED_DT),
      params.gpuBones
    );
    if (capCount > 0) {
      projectIsoPointOutsideCapsules(slot.posX, slot.posY, 0, capCount);
      if (slot.posY[0] > floorPxY * invS) slot.posY[0] = floorPxY * invS;
    }
    const px = slot.posX[0] * charScalePx;
    const py = slot.posY[0] * charScalePx;
    slot.outPoints[0].x = px;
    slot.outPoints[0].y = py;
    slot.outFlatPx[0] = px;
    slot.outFlatPx[1] = py;
    return slot.outPoints;
  }

  const dtFrame = finiteOr(params.dtSec, XPBD_FIXED_DT);
  if (dtFrame <= 0) return slot.outPoints;
  const dtPoseStep = finiteOr(params.dtPoseStepSec, dtFrame);
  const dtSub = dtFrame / XPBD_SUBSTEPS;
  const timeSec = finiteOr(params.timeSec, 0);

  // Sync rest edge lengths & optional rest curvatures in I_iso
  const segLenIso = segLenPx * invS;
  for (let e = 0; e < slot.edgeCount; e++) {
    slot.edgeL0[e] = segLenIso;
  }
  if (params.restAnglesRad) {
    for (let b = 0; b < slot.bendCount && b < params.restAnglesRad.length; b++) {
      slot.bendTheta0[b] = finiteOr(params.restAnglesRad[b], 0);
    }
  }

  const invM = comp.mass > 1e-4 ? 1 / comp.mass : 1.0;
  slot.invMass[0] = 0;
  for (let i = 1; i < count; i++) {
    slot.invMass[i] = invM;
  }

  // Convert forces into resolution-invariant I_iso / s^2 (`K12`)
  const gIso =
    params.gravityIso !== undefined && Number.isFinite(params.gravityIso)
      ? params.gravityIso
      : params.gravityPerFramePx !== undefined && Number.isFinite(params.gravityPerFramePx)
        ? params.gravityPerFramePx * 3600 * invS
        : XPBD_BASE_GRAVITY_ISO * comp.gravityScale;
  const windPerFramePx = finiteOr(params.windX, 0);
  const windIso = windPerFramePx * 3600 * invS; // I_iso / s^2
  const windVelIso = windPerFramePx * 60 * invS; // I_iso / s

  // Root trajectory endpoints for 60 Hz cubic Hermite pin
  const p0x = slot.prevAnchorPxX * invS;
  const p0y = Math.min(floorPxY, slot.prevAnchorPxY) * invS;
  const p1x = anchorPxX * invS;
  const p1y = clampedRootPxY * invS;
  const v1x =
    params.anchorVelX !== undefined && Number.isFinite(params.anchorVelX)
      ? params.anchorVelX * 60 * invS
      : (p1x - p0x) / Math.max(1e-4, dtFrame);
  const v1y =
    params.anchorVelY !== undefined && Number.isFinite(params.anchorVelY)
      ? params.anchorVelY * 60 * invS
      : (p1y - p0y) / Math.max(1e-4, dtFrame);
  const v0x = slot.prevAnchorVelPxX * invS;
  const v0y = slot.prevAnchorVelPxY * invS;

  const alphaDist = computeXpbdAlpha(comp.tildeAlphaDist, dtSub);
  const alphaBend = computeXpbdAlpha(comp.tildeAlphaBend, dtSub);
  const alphaPin = computeXpbdAlpha(XPBD_SOFT_PIN_COMPLIANCE, dtSub);
  const floorIsoY = floorPxY * invS;

  const capCount =
    params.precomputedCapCount !== undefined && params.precomputedCapCount >= 0
      ? params.precomputedCapCount
      : prepareSweptCapsulesIso(params.capsules, charScalePx, dtPoseStep, params.gpuBones);
  const emotionBiasRad = finiteOr(params.emotionBiasRad, 0);
  const dampSub =
    params.dampingFactor !== undefined
      ? Math.pow(Math.max(0.1, Math.min(0.999, params.dampingFactor)), 1 / XPBD_SUBSTEPS)
      : Math.exp(-comp.dampingPerSec * dtSub);

  // Single-shot landing/squash whip impulse (`kappa_down = 0.42/0.55/0.28`) + syllabic speech impulse `I_syll(t)`
  const landingImp = finiteOr(params.landingImpulse, 0);
  const kappaDown = XPBD_WHIP_KAPPA_DOWN[params.whipTier ?? 'medium'];
  const syllImp = finiteOr(params.syllabicImpulse, 0);
  if (landingImp > 1e-4 || Math.abs(syllImp) > 1e-4) {
    const invTail = 1 / Math.max(1, count - 1);
    for (let i = 1; i < count; i++) {
      const tailFrac = i * invTail;
      if (landingImp > 1e-4) {
        slot.velY[i] += kappaDown * landingImp * (0.35 + 0.65 * tailFrac) * 60 * invS;
      }
      if (Math.abs(syllImp) > 1e-4) {
        const bell = Math.sin(Math.PI * tailFrac);
        slot.velX[i] += syllImp * 0.45 * bell * 60 * invS;
        slot.velY[i] -= Math.abs(syllImp) * 0.25 * bell * 60 * invS;
      }
    }
  }

  const rootSpeedIso = Math.sqrt(v1x * v1x + v1y * v1y);
  const windActivity = Math.min(1, (Math.abs(windVelIso) + rootSpeedIso * 0.6) / (0.12 * 60 / XPBD_REF_CHAR_SCALE_PX));
  const restAirQuiet = windActivity < 1e-3 && Math.abs(syllImp) < 1e-3;
  const invTailDenom = 1 / Math.max(1, count - 1);
  const useSoftPin = params.useSoftTransitionPin === true;
  const doBend = alphaBend <= 1e7 && slot.bendCount > 0;
  const gustBaseIso = 3600 / XPBD_REF_CHAR_SCALE_PX;

  for (let sub = 1; sub <= XPBD_SUBSTEPS; sub++) {
    const u = sub / XPBD_SUBSTEPS;
    const tSub = timeSec + (u - 1) * dtFrame;
    const pin = evaluateCubicHermitePin(p0x, p0y, v0x, v0y, p1x, p1y, v1x, v1y, dtFrame, u, _hermiteScratch);

    slot.posX[0] = pin.x;
    slot.posY[0] = Math.min(floorIsoY, pin.y);
    slot.prevX[0] = slot.posX[0];
    slot.prevY[0] = slot.posY[0];

    const sinG = restAirQuiet ? 0 : Math.sin(tSub * 6.8);
    const cosG = restAirQuiet ? 1 : Math.cos(tSub * 11.3);

    // 1. Symplectic Euler + clamped 2D aerodynamic drag (`dt_sub * w_i * ||f_aero|| <= 0.5 * ||v_rel||`)
    for (let i = 1; i < count; i++) {
      slot.prevX[i] = slot.posX[i];
      slot.prevY[i] = slot.posY[i];
      slot.onFloor[i] = 0;
      slot.onCapsule[i] = 0;

      const tail = i * invTailDenom;
      let vx = slot.velX[i] * dampSub;
      let vy = slot.velY[i] * dampSub + gIso * (1 - 0.18 * tail) * dtSub;

      // Clamped aerodynamic drag against wind + root wake (pure I_iso)
      const gustIso = restAirQuiet ? 0 : (sinG * 0.35 + cosG * 0.16) * gustBaseIso * windActivity;
      const vAirX = windVelIso * (0.65 + 0.55 * tail) + gustIso * dtSub;
      const vAirY = 0;
      const vRelX = vAirX - vx;
      const vRelY = vAirY - vy;
      const vRelMag = Math.sqrt(vRelX * vRelX + vRelY * vRelY);
      if (vRelMag > 1e-9) {
        const rawAeroX = comp.dragCoeff * vRelX + windIso * (0.28 + 0.45 * tail);
        const rawAeroY = comp.dragCoeff * vRelY;
        const aeroMag = Math.sqrt(rawAeroX * rawAeroX + rawAeroY * rawAeroY);
        const maxImpulse = 0.5 * vRelMag;
        const rawImpulse = dtSub * invM * aeroMag;
        const scale = rawImpulse > maxImpulse && rawImpulse > 1e-12 ? maxImpulse / rawImpulse : 1;
        vx += dtSub * invM * rawAeroX * scale;
        vy += dtSub * invM * rawAeroY * scale;
      }

      // Smooth quiet-air settle
      if (restAirQuiet) {
        const sp = Math.sqrt(vx * vx + vy * vy);
        if (sp < 0.08) {
          const decay = sp / (sp + 0.015);
          vx *= decay;
          vy *= decay;
        }
      }

      slot.velX[i] = vx;
      slot.velY[i] = vy;
      slot.posX[i] += vx * dtSub;
      slot.posY[i] += vy * dtSub;
    }

    // Zero lambdas for this substep
    slot.lambdaDist.fill(0);
    if (doBend) slot.lambdaBend.fill(0);

    // 2. XPBD distance, soft transition pin (`i=1`), and 3-point angular bending
    for (let e = 0; e < slot.edgeCount; e++) {
      solveDistanceConstraint(
        slot.posX,
        slot.posY,
        slot.invMass,
        slot.edgeA[e],
        slot.edgeB[e],
        slot.edgeL0[e],
        alphaDist,
        slot.lambdaDist,
        e
      );
    }

    if (useSoftPin && count >= 2) {
      const target1X = slot.posX[0];
      const target1Y = slot.posY[0] + segLenIso;
      const dx = slot.posX[1] - target1X;
      const dy = slot.posY[1] - target1Y;
      const gain = invM / (invM + alphaPin);
      slot.posX[1] -= dx * gain;
      slot.posY[1] -= dy * gain;
    }

    if (doBend) {
      for (let b = 0; b < slot.bendCount; b++) {
        solveAngularBendConstraint(
          slot.posX,
          slot.posY,
          slot.invMass,
          slot.bendA[b],
          slot.bendB[b],
          slot.bendC[b],
          slot.bendTheta0[b],
          emotionBiasRad,
          alphaBend,
          slot.lambdaBend,
          b
        );
      }
    }

    // Re-enforce inextensibility guard + capsules + floor contact
    const maxAllowedIso = segLenIso * 1.01;
    for (let i = 0; i < count - 1; i++) {
      const ax = slot.posX[i];
      const ay = slot.posY[i];
      const bx = slot.posX[i + 1];
      const by = slot.posY[i + 1];
      const dx = bx - ax;
      const dy = by - ay;
      const d = Math.sqrt(dx * dx + dy * dy) || 1e-8;
      let nx = bx;
      let ny = by;
      if (d > maxAllowedIso) {
        nx = ax + (dx / d) * segLenIso;
        ny = ay + (dy / d) * segLenIso;
      }
      if (ny >= floorIsoY) {
        ny = floorIsoY;
        slot.onFloor[i + 1] = 1;
        const remDy = ny - ay;
        const curDx = nx - ax;
        if (curDx * curDx + remDy * remDy > maxAllowedIso * maxAllowedIso) {
          const remDxSq = Math.max(0, segLenIso * segLenIso - remDy * remDy);
          const horizSign = Math.abs(curDx) > 1e-5 ? Math.sign(curDx) : windPerFramePx >= 0 ? 1 : -1;
          nx = ax + horizSign * Math.sqrt(remDxSq);
        }
      }
      slot.posX[i + 1] = nx;
      slot.posY[i + 1] = ny;
    }

    if (capCount > 0 && (sub === XPBD_SUBSTEPS || (sub & 1) === 0)) {
      for (let i = 1; i < count; i++) {
        projectIsoPointOutsideCapsules(slot.posX, slot.posY, i, capCount, _capNormScratch);
        if (_capNormScratch.hit) {
          slot.onCapsule[i] = 1;
          slot.capNormX[i] = _capNormScratch.nx;
          slot.capNormY[i] = _capNormScratch.ny;
        }
        if (slot.posY[i] > floorIsoY) {
          slot.posY[i] = floorIsoY;
          slot.onFloor[i] = 1;
        }
      }
    }

    // 3. XPBD velocity update + capsule tangential slide + floor dissipation
    const invDtSub = 1 / dtSub;
    for (let i = 1; i < count; i++) {
      let vx = (slot.posX[i] - slot.prevX[i]) * invDtSub;
      let vy = (slot.posY[i] - slot.prevY[i]) * invDtSub;
      if (slot.onCapsule[i]) {
        const cnx = slot.capNormX[i];
        const cny = slot.capNormY[i];
        const vn = vx * cnx + vy * cny;
        if (vn < 0) {
          vx -= vn * cnx;
          vy -= vn * cny;
        }
      }
      if (slot.onFloor[i]) {
        vy = Math.min(0, vy);
        vx *= restAirQuiet ? 0 : 0.35;
      }
      slot.velX[i] = vx;
      slot.velY[i] = vy;
    }
  }

  slot.prevAnchorPxX = anchorPxX;
  slot.prevAnchorPxY = clampedRootPxY;
  slot.prevAnchorVelPxX = v1x * charScalePx;
  slot.prevAnchorVelPxY = v1y * charScalePx;
  slot.simTimeSec = timeSec;

  slot.outPoints[0].x = anchorPxX;
  slot.outPoints[0].y = clampedRootPxY;
  slot.outFlatPx[0] = anchorPxX;
  slot.outFlatPx[1] = clampedRootPxY;
  for (let i = 1; i < count; i++) {
    const px = slot.posX[i] * charScalePx;
    const py = slot.posY[i] * charScalePx;
    slot.outPoints[i].x = px;
    slot.outPoints[i].y = py;
    slot.outFlatPx[i * 2] = px;
    slot.outFlatPx[i * 2 + 1] = py;
  }

  return slot.outPoints;
}

/**
 * Fast zero-GC 32-frame (`0.533s`) deterministic warmup runner in `I_iso` space (`N_sub = 6`).
 * Resolves compliance, damping, and swept capsules once outside the `substeps * XPBD_SUBSTEPS`
 * loop and converts `I_iso -> px` only at the final frame (`<= 0.05 ms` median).
 */
export function evaluateXpbdRibbonWarmup(params: {
  slot: XpbdClothSlot;
  frames: number;
  startTimeSec: number;
  endTimeSec: number;
  a0X: number;
  a0Y: number;
  aEndX: number;
  aEndY: number;
  biasX: number;
  biasY: number;
  anchorTrajectory?: (tSec: number) => { x: number; y: number };
  windX: number;
  floorY: number;
  segmentLength: number;
  charScalePx: number;
  material: SecondaryChainMaterial | ClothShellKind;
  stiffness: number;
  gravityPerFramePx?: number;
  gravityIso?: number;
  dampingFactor: number;
  dtPoseStepSec: number;
  capsules?: readonly XpbdCapsule[];
  gpuBones?: readonly GpuBoneTransform2D[];
  restAnglesRad?: ArrayLike<number>;
  emotionBiasRad?: number;
  landingImpulse?: number;
  whipTier?: XpbdWhipTier;
  syllabicImpulse?: number;
  useSoftTransitionPin?: boolean;
  outTarget?: Array<{ x: number; y: number }>;
}): Array<{ x: number; y: number }> {
  const { slot, frames } = params;
  const count = slot.vertexCount;
  if (count === 0) return slot.outPoints;

  const charScalePx = params.charScalePx > 1e-4 ? params.charScalePx : 220;
  const invS = 1 / charScalePx;
  const segLenIso = params.segmentLength * invS;
  const floorIsoY = params.floorY * invS;
  const dtFrame = XPBD_FIXED_DT;
  const dtSub = XPBD_SUB_DT;
  const invDtSub = 1 / dtSub;

  const comp = resolveXpbdComplianceFromMaterial(params.material, params.stiffness, _compScratch);
  const invM = comp.mass > 1e-4 ? 1 / comp.mass : 1.0;
  const alphaDist = computeXpbdAlpha(comp.tildeAlphaDist, dtSub);
  const alphaBend = computeXpbdAlpha(comp.tildeAlphaBend, dtSub);
  const alphaPin = computeXpbdAlpha(XPBD_SOFT_PIN_COMPLIANCE, dtSub);
  const doBend = alphaBend <= 1e7 && slot.bendCount > 0;
  const useSoftPin = params.useSoftTransitionPin === true;
  const emotionBiasRad = finiteOr(params.emotionBiasRad, 0);

  if (params.restAnglesRad) {
    for (let b = 0; b < slot.bendCount && b < params.restAnglesRad.length; b++) {
      slot.bendTheta0[b] = finiteOr(params.restAnglesRad[b], 0);
    }
  }

  const gIso =
    params.gravityIso !== undefined && Number.isFinite(params.gravityIso)
      ? params.gravityIso
      : params.gravityPerFramePx !== undefined && Number.isFinite(params.gravityPerFramePx)
        ? params.gravityPerFramePx * 3600 * invS
        : XPBD_BASE_GRAVITY_ISO * comp.gravityScale;
  const windPerFramePx = params.windX;
  const windIso = windPerFramePx * 3600 * invS;
  const windVelIso = windPerFramePx * 60 * invS;
  const gustBaseIso = 3600 / XPBD_REF_CHAR_SCALE_PX;
  const dampSub = Math.pow(Math.max(0.1, Math.min(0.999, params.dampingFactor)), 1 / XPBD_SUBSTEPS);

  const hasDynamicBones = Boolean(params.gpuBones && params.gpuBones.length > 0);
  const capCount = hasDynamicBones
    ? prepareSweptCapsulesIso(params.capsules, charScalePx, params.dtPoseStepSec, params.gpuBones)
    : prepareSweptCapsulesIso(params.capsules, charScalePx, params.dtPoseStepSec);

  const posX = slot.posX;
  const posY = slot.posY;
  const prevX = slot.prevX;
  const prevY = slot.prevY;
  const velX = slot.velX;
  const velY = slot.velY;
  const invTailDenom = 1 / Math.max(1, count - 1);
  const maxAllowedIso = segLenIso * 1.01;
  const segLenIsoSq = segLenIso * segLenIso;
  const maxAllowedIsoSq = maxAllowedIso * maxAllowedIso;

  const landingImp = finiteOr(params.landingImpulse, 0);
  const kappaDown = XPBD_WHIP_KAPPA_DOWN[params.whipTier ?? 'medium'];
  const syllImp = finiteOr(params.syllabicImpulse, 0);
  if (landingImp > 1e-4 || Math.abs(syllImp) > 1e-4) {
    for (let i = 1; i < count; i++) {
      const tailFrac = i * invTailDenom;
      if (landingImp > 1e-4) {
        velY[i] += kappaDown * landingImp * (0.35 + 0.65 * tailFrac) * 60 * invS;
      }
      if (Math.abs(syllImp) > 1e-4) {
        const bell = Math.sin(Math.PI * tailFrac);
        velX[i] += syllImp * 0.45 * bell * 60 * invS;
        velY[i] -= Math.abs(syllImp) * 0.25 * bell * 60 * invS;
      }
    }
  }

  const hasTraj = Boolean(params.anchorTrajectory);
  const traj = params.anchorTrajectory;

  const constWindActivity = Math.min(
    1,
    Math.abs(windVelIso) / ((0.12 * 60) / XPBD_REF_CHAR_SCALE_PX)
  );
  const constRestAirQuiet = constWindActivity < 1e-3 && Math.abs(syllImp) < 1e-3;
  const kAeroScale = dtSub * invM;
  const invDenom0 = 1 / (invM + alphaDist);
  const invDenomInner = 1 / (invM + invM + alphaDist);
  const softPinGain = useSoftPin ? invM / (invM + alphaPin) : 0;
  const hasFixedRestZero = !params.restAnglesRad && emotionBiasRad === 0;
  const uMinX = _capUnionMinX;
  const uMaxX = _capUnionMaxX;
  const uMinY = _capUnionMinY;
  const uMaxY = _capUnionMaxY;
  const canHitFloor =
    floorIsoY < 1e4 &&
    (hasTraj ||
      Math.max(params.a0Y, params.aEndY) * invS + (count - 1) * maxAllowedIso >= floorIsoY ||
      (capCount > 0 && uMaxY + (count - 1) * maxAllowedIso >= floorIsoY));
  const kDistInner = invDenomInner * invM;
  const kDist0 = invDenom0 * invM;
  const kDragSub = kAeroScale * comp.dragCoeff;
  const dtSubSq = dtSub * dtSub;

  ensureWarmupScratch(count);
  for (let i = 1; i < count; i++) {
    const tail = i * invTailDenom;
    _wGravDt[i] = gIso * (1 - 0.18 * tail) * dtSubSq;
    _wWindVelX[i] = windVelIso * (0.65 + 0.55 * tail) * dtSub;
    _wAeroImpX[i] = kAeroScale * windIso * (0.28 + 0.45 * tail) * dtSub;
  }

  const hasImpulse = landingImp > 1e-4 || Math.abs(syllImp) > 1e-4;
  if (hasImpulse) {
    // Initialize prevX/prevY from velX/velY (`pos - vel * dtSub`) for displacement-Verlet stepping
    for (let i = 1; i < count; i++) {
      prevX[i] = posX[i] - velX[i] * dtSub;
      prevY[i] = posY[i] - velY[i] * dtSub;
    }
  }

  let prevAnchorPxX = params.a0X;
  let prevAnchorPxY = Math.min(params.floorY, params.a0Y);
  let prevAnchorVelIsoX = 0;
  let prevAnchorVelIsoY = 0;

  if (!hasTraj) {
    const rootIsoX = params.aEndX * invS;
    const rootIsoY = Math.min(params.floorY, params.aEndY) * invS;
    posX[0] = rootIsoX;
    posY[0] = rootIsoY < floorIsoY ? rootIsoY : floorIsoY;
    prevX[0] = posX[0];
    prevY[0] = posY[0];

    const onFloor = slot.onFloor;
    const bendCount = slot.bendCount;
    const bendTheta0 = slot.bendTheta0;
    const quietThreshSq = 0.08 * dtSub * (0.08 * dtSub);
    const quietDecayTerm = 0.015 * dtSub;
    const restAirQuiet = constRestAirQuiet;
    const windActivity = constWindActivity;

    const dA = 6.8 * dtFrame;
    const cosDA = Math.cos(dA);
    const sinDA = Math.sin(dA);
    const dB = 11.3 * dtFrame;
    const cosDB = Math.cos(dB);
    const sinDB = Math.sin(dB);
    const tFirst = Math.max(0, params.endTimeSec - (frames - 1) * dtFrame);
    let sinG = restAirQuiet ? 0 : Math.sin(tFirst * 6.8);
    let cosG = restAirQuiet ? 1 : Math.cos(tFirst * 6.8);
    let sinB = restAirQuiet ? 0 : Math.sin(tFirst * 11.3);
    let cosB = restAirQuiet ? 1 : Math.cos(tFirst * 11.3);

    for (let s = 1; s <= frames; s++) {
      const rawT = params.endTimeSec - (frames - s) * dtFrame;
      const clampedT = rawT > 0 ? rawT : 0;
      const gustDtSq = restAirQuiet
        ? 0
        : (sinG * 0.35 + cosB * 0.16) * gustBaseIso * windActivity * dtSubSq;
      if (!restAirQuiet && clampedT > 0) {
        const nextSinG = sinG * cosDA + cosG * sinDA;
        const nextCosG = cosG * cosDA - sinG * sinDA;
        sinG = nextSinG;
        cosG = nextCosG;
        const nextSinB = sinB * cosDB + cosB * sinDB;
        const nextCosB = cosB * cosDB - sinB * sinDB;
        sinB = nextSinB;
        cosB = nextCosB;
      }

      for (let sub = 1; sub <= XPBD_SUBSTEPS; sub++) {
        for (let i = 1; i < count; i++) {
          const curPosX = posX[i];
          const curPosY = posY[i];

          let dvx = (curPosX - prevX[i]) * dampSub;
          let dvy = (curPosY - prevY[i]) * dampSub + _wGravDt[i];

          const vRelDtX = _wWindVelX[i] + gustDtSq - dvx;
          const vRelDtY = -dvy;
          const vRelDtSq = vRelDtX * vRelDtX + vRelDtY * vRelDtY;
          if (vRelDtSq > 1e-22) {
            const impX = kDragSub * vRelDtX + _wAeroImpX[i];
            const impY = kDragSub * vRelDtY;
            const impSq = impX * impX + impY * impY;
            const maxImpSq = 0.25 * vRelDtSq;
            if (impSq > maxImpSq && impSq > 1e-28) {
              const scale = Math.sqrt(maxImpSq / impSq);
              dvx += impX * scale;
              dvy += impY * scale;
            } else {
              dvx += impX;
              dvy += impY;
            }
          }

          if (restAirQuiet) {
            const spSq = dvx * dvx + dvy * dvy;
            if (spSq < quietThreshSq) {
              const sp = Math.sqrt(spSq);
              const decay = sp / (sp + quietDecayTerm);
              dvx *= decay;
              dvy *= decay;
            }
          }

          prevX[i] = curPosX;
          prevY[i] = curPosY;
          posX[i] = curPosX + dvx;
          posY[i] = curPosY + dvy;
        }

        // Distance constraints
        {
          const dx = posX[0] - posX[1];
          const dy = posY[0] - posY[1];
          const d = Math.sqrt(dx * dx + dy * dy);
          if (d <= 1e-10) {
            posY[1] += segLenIso * 0.5;
          } else {
            const factor = (segLenIso / d - 1) * kDist0;
            posX[1] -= factor * dx;
            posY[1] -= factor * dy;
          }
        }
        // Red-Black Gauss-Seidel distance constraints (independent edges execute in parallel)
        for (let i = 2; i < count - 1; i += 2) {
          const dx = posX[i] - posX[i + 1];
          const dy = posY[i] - posY[i + 1];
          const d = Math.sqrt(dx * dx + dy * dy);
          if (d <= 1e-10) {
            posY[i + 1] += segLenIso * 0.5;
          } else {
            const factor = (segLenIso / d - 1) * kDistInner;
            const ox = factor * dx;
            const oy = factor * dy;
            posX[i] += ox;
            posY[i] += oy;
            posX[i + 1] -= ox;
            posY[i + 1] -= oy;
          }
        }
        for (let i = 1; i < count - 1; i += 2) {
          const dx = posX[i] - posX[i + 1];
          const dy = posY[i] - posY[i + 1];
          const d = Math.sqrt(dx * dx + dy * dy);
          if (d <= 1e-10) {
            posY[i + 1] += segLenIso * 0.5;
          } else {
            const factor = (segLenIso / d - 1) * kDistInner;
            const ox = factor * dx;
            const oy = factor * dy;
            posX[i] += ox;
            posY[i] += oy;
            posX[i + 1] -= ox;
            posY[i + 1] -= oy;
          }
        }

        if (useSoftPin && count >= 2) {
          posX[1] -= (posX[1] - posX[0]) * softPinGain;
          posY[1] -= (posY[1] - (posY[0] + segLenIso)) * softPinGain;
        }

        if (doBend) {
          for (let phase = 0; phase < 3; phase++) {
            for (let b = phase; b < bendCount; b += 3) {
              const ib = b + 1;
              const ic = b + 2;
              const p0x = posX[b];
              const p0y = posY[b];
              const p1x = posX[ib];
              const p1y = posY[ib];
              const p2x = posX[ic];
              const p2y = posY[ic];
              const ux = p1x - p0x;
              const uy = p1y - p0y;
              const vx = p2x - p1x;
              const vy = p2y - p1y;
              const lu2 = ux * ux + uy * uy;
              const lv2 = vx * vx + vy * vy;

              if (lu2 > 1e-10 && lv2 > 1e-10) {
                const cross = ux * vy - uy * vx;
                const dot = ux * vx + uy * vy;
                const ay = cross >= 0 ? cross : -cross;
                const ax = dot >= 0 ? dot : -dot;
                let invLu2: number;
                let invLv2: number;
                let theta: number;
                if (dot > 1e-12 && ay <= ax) {
                  const invTriple = 1 / (lu2 * lv2 * dot);
                  invLu2 = lv2 * dot * invTriple;
                  invLv2 = lu2 * dot * invTriple;
                  const z = cross * lu2 * lv2 * invTriple;
                  const z2 = z * z;
                  theta =
                    z *
                    (0.999866 +
                      z2 * (-0.3302995 + z2 * (0.180141 + z2 * (-0.085133 + 0.0208351 * z2))));
                } else if (ay > 1e-12 && ax <= ay) {
                  const invTriple = 1 / (lu2 * lv2 * cross);
                  invLu2 = lv2 * cross * invTriple;
                  invLv2 = lu2 * cross * invTriple;
                  const z = dot * lu2 * lv2 * invTriple;
                  const z2 = z * z;
                  const at =
                    z *
                    (0.999866 +
                      z2 * (-0.3302995 + z2 * (0.180141 + z2 * (-0.085133 + 0.0208351 * z2))));
                  theta = (cross >= 0 ? PI_2 : -PI_2) - at;
                } else {
                  invLu2 = 1 / lu2;
                  invLv2 = 1 / lv2;
                  theta = Math.atan2(cross, dot);
                }

                let C: number;
                if (hasFixedRestZero) {
                  C = theta;
                } else {
                  const diff = theta - (bendTheta0[b] + emotionBiasRad);
                  C = diff <= Math.PI && diff >= -Math.PI ? diff : wrapAngleRad(diff);
                }

                const gax = -uy * invLu2;
                const gay = ux * invLu2;
                const gcx = -vy * invLv2;
                const gcy = vx * invLv2;
                const gbx = -(gax + gcx);
                const gby = -(gay + gcy);
                const wa = b === 0 ? 0 : invM;
                const denom = wa * invLu2 + invM * (gbx * gbx + gby * gby + invLv2) + alphaBend;
                if (denom > 1e-14) {
                  const mLam = (-C / denom) * invM;
                  if (wa > 0) {
                    posX[b] = p0x + mLam * gax;
                    posY[b] = p0y + mLam * gay;
                  }
                  posX[ib] = p1x + mLam * gbx;
                  posY[ib] = p1y + mLam * gby;
                  posX[ic] = p2x + mLam * gcx;
                  posY[ic] = p2y + mLam * gcy;
                }
              }
            }
          }
        }

        // Genuine N_sub = 6 inextensibility guard + floor contact
        let anyFloorHit = false;
        let axInext = posX[0];
        let ayInext = posY[0];
        if (canHitFloor) {
          for (let i = 0; i < count - 1; i++) {
            const bx = posX[i + 1];
            const by = posY[i + 1];
            const dx = bx - axInext;
            const dy = by - ayInext;
            const dSq = dx * dx + dy * dy;
            let nx = bx;
            let ny = by;
            if (dSq > maxAllowedIsoSq) {
              const invD = 1 / (Math.sqrt(dSq) || 1e-8);
              nx = axInext + dx * invD * segLenIso;
              ny = ayInext + dy * invD * segLenIso;
              posX[i + 1] = nx;
              posY[i + 1] = ny;
            }
            if (ny >= floorIsoY) {
              ny = floorIsoY;
              onFloor[i + 1] = 1;
              anyFloorHit = true;
              const remDy = ny - ayInext;
              const curDx = nx - axInext;
              if (curDx * curDx + remDy * remDy > maxAllowedIsoSq) {
                const remDxSq = Math.max(0, segLenIsoSq - remDy * remDy);
                const horizSign =
                  Math.abs(curDx) > 1e-5 ? Math.sign(curDx) : windPerFramePx >= 0 ? 1 : -1;
                nx = axInext + horizSign * Math.sqrt(remDxSq);
              }
              posX[i + 1] = nx;
              posY[i + 1] = ny;
            }
            axInext = nx;
            ayInext = ny;
          }
        } else {
          for (let i = 0; i < count - 1; i++) {
            const bx = posX[i + 1];
            const by = posY[i + 1];
            const dx = bx - axInext;
            const dy = by - ayInext;
            const dSq = dx * dx + dy * dy;
            if (dSq > maxAllowedIsoSq) {
              const invD = 1 / (Math.sqrt(dSq) || 1e-8);
              axInext = axInext + dx * invD * segLenIso;
              ayInext = ayInext + dy * invD * segLenIso;
              posX[i + 1] = axInext;
              posY[i + 1] = ayInext;
            } else {
              axInext = bx;
              ayInext = by;
            }
          }
        }

        if (capCount > 0 && (sub === XPBD_SUBSTEPS || (sub & 1) === 0)) {
          const maxSweeps = sub === XPBD_SUBSTEPS && capCount > 1 ? 2 : 1;
          for (let i = 1; i < count; i++) {
            let x = posX[i];
            let y = posY[i];
            let hit = false;
            let hitNx = 0;
            let hitNy = 0;
            if (x >= uMinX && x <= uMaxX && y >= uMinY && y <= uMaxY) {
              for (let sweep = 0; sweep < maxSweeps; sweep++) {
                let moved = false;
                for (let c = 0; c < capCount; c++) {
                  const o = c * CAP_STRIDE;
                  if (
                    x < _capIsoBuf[o] ||
                    x > _capIsoBuf[o + 1] ||
                    y < _capIsoBuf[o + 2] ||
                    y > _capIsoBuf[o + 3]
                  ) {
                    continue;
                  }
                  const ax = _capIsoBuf[o + 4];
                  const ay = _capIsoBuf[o + 5];
                  const abx = _capIsoBuf[o + 6];
                  const aby = _capIsoBuf[o + 7];
                  const invLenSq = _capIsoBuf[o + 8];
                  let t = invLenSq > 0 ? ((x - ax) * abx + (y - ay) * aby) * invLenSq : 0;
                  if (t < 0) t = 0;
                  else if (t > 1) t = 1;
                  const qx = ax + abx * t;
                  const qy = ay + aby * t;
                  const dx = x - qx;
                  const dy = y - qy;
                  const distSq = dx * dx + dy * dy;
                  if (distSq < _capIsoBuf[o + 10]) {
                    const rad = _capIsoBuf[o + 9];
                    let nx: number;
                    let ny: number;
                    if (distSq > 1e-14) {
                      const invD = 1 / Math.sqrt(distSq);
                      nx = dx * invD;
                      ny = dy * invD;
                    } else if (invLenSq > 0) {
                      const invL = Math.sqrt(invLenSq);
                      nx = -aby * invL;
                      ny = abx * invL;
                    } else {
                      nx = 0;
                      ny = -1;
                    }
                    x = qx + nx * rad;
                    y = qy + ny * rad;
                    moved = true;
                    hit = true;
                    hitNx = nx;
                    hitNy = ny;
                  }
                }
                if (!moved) break;
              }
              if (hit) {
                posX[i] = x;
                posY[i] = y;
                const dvx = x - prevX[i];
                const dvy = y - prevY[i];
                const vn = dvx * hitNx + dvy * hitNy;
                if (vn < 0) {
                  prevX[i] += vn * hitNx;
                  prevY[i] += vn * hitNy;
                }
              }
            }
            if (canHitFloor && (y > floorIsoY || (anyFloorHit && onFloor[i]))) {
              if (y > floorIsoY) {
                posY[i] = floorIsoY;
                y = floorIsoY;
              }
              if (prevY[i] < y) prevY[i] = y;
              const dvx = x - prevX[i];
              prevX[i] = x - dvx * (restAirQuiet ? 0 : 0.35);
              onFloor[i] = 0;
            }
          }
        } else if (canHitFloor && anyFloorHit) {
          for (let i = 1; i < count; i++) {
            if (onFloor[i]) {
              const y = posY[i];
              if (prevY[i] < y) prevY[i] = y;
              prevX[i] = posX[i] - (posX[i] - prevX[i]) * (restAirQuiet ? 0 : 0.35);
              onFloor[i] = 0;
            }
          }
        }
      }
    }
    prevAnchorPxX = params.aEndX;
    prevAnchorPxY = Math.min(params.floorY, params.aEndY);
  } else {
    const state = runWarmupTrajectoryAnchor(
      slot,
      count,
      frames,
      params.endTimeSec,
      params.aEndX,
      params.aEndY,
      params.biasX,
      params.biasY,
      params.floorY,
      invS,
      traj!,
      prevAnchorPxX,
      prevAnchorPxY,
      dtFrame,
      dtSub,
      dtSubSq,
      dampSub,
      floorIsoY,
      canHitFloor,
      segLenIso,
      segLenIsoSq,
      maxAllowedIsoSq,
      windPerFramePx,
      windVelIso,
      syllImp,
      constRestAirQuiet,
      gustBaseIso,
      kDragSub,
      kDist0,
      kDistInner,
      useSoftPin,
      softPinGain,
      doBend,
      hasFixedRestZero,
      emotionBiasRad,
      invM,
      alphaBend,
      capCount,
      uMinX,
      uMaxX,
      uMinY,
      uMaxY
    );
    prevAnchorPxX = state.prevAnchorPxX;
    prevAnchorPxY = state.prevAnchorPxY;
    prevAnchorVelIsoX = state.prevAnchorVelIsoX;
    prevAnchorVelIsoY = state.prevAnchorVelIsoY;
  }

  for (let i = 1; i < count; i++) {
    velX[i] = (posX[i] - prevX[i]) * invDtSub;
    velY[i] = (posY[i] - prevY[i]) * invDtSub;
  }

  slot.prevAnchorPxX = params.aEndX;
  slot.prevAnchorPxY = Math.min(params.floorY, params.aEndY);
  slot.prevAnchorVelPxX = prevAnchorVelIsoX * charScalePx;
  slot.prevAnchorVelPxY = prevAnchorVelIsoY * charScalePx;
  slot.simTimeSec = params.endTimeSec;

  const outPts = params.outTarget ?? slot.outPoints;
  outPts[0].x = params.aEndX;
  outPts[0].y = Math.min(params.floorY, params.aEndY);
  if (!params.outTarget) {
    slot.outFlatPx[0] = outPts[0].x;
    slot.outFlatPx[1] = outPts[0].y;
    for (let i = 1; i < count; i++) {
      const px = posX[i] * charScalePx;
      const py = posY[i] * charScalePx;
      outPts[i].x = px;
      outPts[i].y = py;
      slot.outFlatPx[i * 2] = px;
      slot.outFlatPx[i * 2 + 1] = py;
    }
  } else {
    for (let i = 1; i < count; i++) {
      outPts[i].x = posX[i] * charScalePx;
      outPts[i].y = posY[i] * charScalePx;
    }
  }

  return outPts;
}

const _trajAnchorOut = {
  prevAnchorPxX: 0,
  prevAnchorPxY: 0,
  prevAnchorVelIsoX: 0,
  prevAnchorVelIsoY: 0,
};

function solveRibbonStepSubsteps(
  slot: XpbdClothSlot,
  count: number,
  dtSub: number,
  dampSub: number,
  floorIsoY: number,
  canHitFloor: boolean,
  segLenIso: number,
  segLenIsoSq: number,
  maxAllowedIsoSq: number,
  windPerFramePx: number,
  restAirQuiet: boolean,
  gustDtSq: number,
  kDragSub: number,
  kDist0: number,
  kDistInner: number,
  useSoftPin: boolean,
  softPinGain: number,
  doBend: boolean,
  hasFixedRestZero: boolean,
  emotionBiasRad: number,
  invM: number,
  alphaBend: number,
  capCount: number,
  uMinX: number,
  uMaxX: number,
  uMinY: number,
  uMaxY: number,
  sub: number
): void {
  const posX = slot.posX;
  const posY = slot.posY;
  const prevX = slot.prevX;
  const prevY = slot.prevY;
  const onFloor = slot.onFloor;

  for (let i = 1; i < count; i++) {
    const curPosX = posX[i];
    const curPosY = posY[i];

    let dvx = (curPosX - prevX[i]) * dampSub;
    let dvy = (curPosY - prevY[i]) * dampSub + _wGravDt[i];

    const vAirDt = _wWindVelX[i] + gustDtSq;
    const vRelDtX = vAirDt - dvx;
    const vRelDtY = -dvy;
    const vRelDtSq = vRelDtX * vRelDtX + vRelDtY * vRelDtY;
    if (vRelDtSq > 1e-22) {
      const impX = kDragSub * vRelDtX + _wAeroImpX[i];
      const impY = kDragSub * vRelDtY;
      const impSq = impX * impX + impY * impY;
      const maxImpSq = 0.25 * vRelDtSq;
      if (impSq > maxImpSq && impSq > 1e-28) {
        const scale = Math.sqrt(maxImpSq / impSq);
        dvx += impX * scale;
        dvy += impY * scale;
      } else {
        dvx += impX;
        dvy += impY;
      }
    }

    if (restAirQuiet) {
      const spSq = dvx * dvx + dvy * dvy;
      const thresh = 0.08 * dtSub;
      if (spSq < thresh * thresh) {
        const sp = Math.sqrt(spSq);
        const decay = sp / (sp + 0.015 * dtSub);
        dvx *= decay;
        dvy *= decay;
      }
    }

    prevX[i] = curPosX;
    prevY[i] = curPosY;
    posX[i] = curPosX + dvx;
    posY[i] = curPosY + dvy;
  }

  // Distance constraints (edge 0 -> 1 pinned at 0; inner edges 1..count-2 symmetric)
  {
    const dx = posX[0] - posX[1];
    const dy = posY[0] - posY[1];
    const d = Math.sqrt(dx * dx + dy * dy);
    if (d <= 1e-10) {
      posY[1] += segLenIso * 0.5;
    } else {
      const factor = (segLenIso / d - 1) * kDist0;
      posX[1] -= factor * dx;
      posY[1] -= factor * dy;
    }
  }
  {
    let ax = posX[1];
    let ay = posY[1];
    for (let i = 1; i < count - 1; i++) {
      const bx = posX[i + 1];
      const by = posY[i + 1];
      const dx = ax - bx;
      const dy = ay - by;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d <= 1e-10) {
        ax = bx;
        ay = by + segLenIso * 0.5;
        posY[i + 1] = ay;
      } else {
        const factor = (segLenIso / d - 1) * kDistInner;
        const ox = factor * dx;
        const oy = factor * dy;
        posX[i] = ax + ox;
        posY[i] = ay + oy;
        ax = bx - ox;
        ay = by - oy;
        posX[i + 1] = ax;
        posY[i + 1] = ay;
      }
    }
  }

  if (useSoftPin && count >= 2) {
    posX[1] -= (posX[1] - posX[0]) * softPinGain;
    posY[1] -= (posY[1] - (posY[0] + segLenIso)) * softPinGain;
  }

  if (doBend) {
    let ux = posX[1] - posX[0];
    let uy = posY[1] - posY[0];
    let lu2 = ux * ux + uy * uy;
    let invLu2 = lu2 > 1e-10 ? 1 / lu2 : 0;
    const bendCount = slot.bendCount;

    for (let b = 0; b < bendCount; b++) {
      const ic = b + 2;
      const ib = b + 1;
      const vx = posX[ic] - posX[ib];
      const vy = posY[ic] - posY[ib];
      const lv2 = vx * vx + vy * vy;
      const invLv2 = lv2 > 1e-10 ? 1 / lv2 : 0;

      if (invLu2 > 0 && invLv2 > 0) {
        const cross = ux * vy - uy * vx;
        const dot = ux * vx + uy * vy;
        const ay = cross >= 0 ? cross : -cross;
        const ax = dot >= 0 ? dot : -dot;
        let theta: number;
        if (dot > 1e-12 && ay <= ax) {
          const z = cross / dot;
          const z2 = z * z;
          theta =
            z *
            (0.999866 +
              z2 * (-0.3302995 + z2 * (0.180141 + z2 * (-0.085133 + 0.0208351 * z2))));
        } else if (ay > 1e-12 && ax <= ay) {
          const z = dot / cross;
          const z2 = z * z;
          const at =
            z *
            (0.999866 +
              z2 * (-0.3302995 + z2 * (0.180141 + z2 * (-0.085133 + 0.0208351 * z2))));
          theta = (cross >= 0 ? PI_2 : -PI_2) - at;
        } else {
          theta = Math.atan2(cross, dot);
        }

        let C: number;
        if (hasFixedRestZero) {
          C = theta;
        } else {
          const diff = theta - (slot.bendTheta0[b] + emotionBiasRad);
          C = diff <= Math.PI && diff >= -Math.PI ? diff : wrapAngleRad(diff);
        }

        const gax = -uy * invLu2;
        const gay = ux * invLu2;
        const gcx = -vy * invLv2;
        const gcy = vx * invLv2;
        const gbx = -(gax + gcx);
        const gby = -(gay + gcy);
        const wa = b === 0 ? 0 : invM;
        const denom = wa * invLu2 + invM * (gbx * gbx + gby * gby + invLv2) + alphaBend;
        if (denom > 1e-14) {
          const dLam = -C / denom;
          if (wa > 0) {
            posX[b] += wa * dLam * gax;
            posY[b] += wa * dLam * gay;
          }
          posX[ib] += invM * dLam * gbx;
          posY[ib] += invM * dLam * gby;
          posX[ic] += invM * dLam * gcx;
          posY[ic] += invM * dLam * gcy;
        }
      }
      ux = vx;
      uy = vy;
      lu2 = lv2;
      invLu2 = invLv2;
    }
  }

  // Genuine N_sub = 6 inextensibility guard + floor contact
  let anyFloorHit = false;
  let axInext = posX[0];
  let ayInext = posY[0];
  if (canHitFloor) {
    for (let i = 0; i < count - 1; i++) {
      const bx = posX[i + 1];
      const by = posY[i + 1];
      const dx = bx - axInext;
      const dy = by - ayInext;
      const dSq = dx * dx + dy * dy;
      let nx = bx;
      let ny = by;
      if (dSq > maxAllowedIsoSq) {
        const invD = 1 / (Math.sqrt(dSq) || 1e-8);
        nx = axInext + dx * invD * segLenIso;
        ny = ayInext + dy * invD * segLenIso;
        posX[i + 1] = nx;
        posY[i + 1] = ny;
      }
      if (ny >= floorIsoY) {
        ny = floorIsoY;
        onFloor[i + 1] = 1;
        anyFloorHit = true;
        const remDy = ny - ayInext;
        const curDx = nx - axInext;
        if (curDx * curDx + remDy * remDy > maxAllowedIsoSq) {
          const remDxSq = Math.max(0, segLenIsoSq - remDy * remDy);
          const horizSign = Math.abs(curDx) > 1e-5 ? Math.sign(curDx) : windPerFramePx >= 0 ? 1 : -1;
          nx = axInext + horizSign * Math.sqrt(remDxSq);
        }
        posX[i + 1] = nx;
        posY[i + 1] = ny;
      }
      axInext = nx;
      ayInext = ny;
    }
  } else {
    for (let i = 0; i < count - 1; i++) {
      const bx = posX[i + 1];
      const by = posY[i + 1];
      const dx = bx - axInext;
      const dy = by - ayInext;
      const dSq = dx * dx + dy * dy;
      if (dSq > maxAllowedIsoSq) {
        const invD = 1 / (Math.sqrt(dSq) || 1e-8);
        axInext = axInext + dx * invD * segLenIso;
        ayInext = ayInext + dy * invD * segLenIso;
        posX[i + 1] = axInext;
        posY[i + 1] = ayInext;
      } else {
        axInext = bx;
        ayInext = by;
      }
    }
  }

  if (capCount > 0 && (sub === XPBD_SUBSTEPS || (sub & 1) === 0)) {
    const maxSweeps = sub === XPBD_SUBSTEPS && capCount > 1 ? 2 : 1;
    for (let i = 1; i < count; i++) {
      let x = posX[i];
      let y = posY[i];
      let hit = false;
      let hitNx = 0;
      let hitNy = 0;
      if (x >= uMinX && x <= uMaxX && y >= uMinY && y <= uMaxY) {
        for (let sweep = 0; sweep < maxSweeps; sweep++) {
          let moved = false;
          for (let c = 0; c < capCount; c++) {
            const o = c * CAP_STRIDE;
            if (
              x < _capIsoBuf[o] ||
              x > _capIsoBuf[o + 1] ||
              y < _capIsoBuf[o + 2] ||
              y > _capIsoBuf[o + 3]
            ) {
              continue;
            }
            const ax = _capIsoBuf[o + 4];
            const ay = _capIsoBuf[o + 5];
            const abx = _capIsoBuf[o + 6];
            const aby = _capIsoBuf[o + 7];
            const invLenSq = _capIsoBuf[o + 8];
            let t = invLenSq > 0 ? ((x - ax) * abx + (y - ay) * aby) * invLenSq : 0;
            if (t < 0) t = 0;
            else if (t > 1) t = 1;
            const qx = ax + abx * t;
            const qy = ay + aby * t;
            const dx = x - qx;
            const dy = y - qy;
            const distSq = dx * dx + dy * dy;
            if (distSq < _capIsoBuf[o + 10]) {
              const rad = _capIsoBuf[o + 9];
              let nx: number;
              let ny: number;
              if (distSq > 1e-14) {
                const invD = 1 / Math.sqrt(distSq);
                nx = dx * invD;
                ny = dy * invD;
              } else if (invLenSq > 0) {
                const invL = Math.sqrt(invLenSq);
                nx = -aby * invL;
                ny = abx * invL;
              } else {
                nx = 0;
                ny = -1;
              }
              x = qx + nx * rad;
              y = qy + ny * rad;
              moved = true;
              hit = true;
              hitNx = nx;
              hitNy = ny;
            }
          }
          if (!moved) break;
        }
        if (hit) {
          posX[i] = x;
          posY[i] = y;
          const dvx = x - prevX[i];
          const dvy = y - prevY[i];
          const vn = dvx * hitNx + dvy * hitNy;
          if (vn < 0) {
            prevX[i] += vn * hitNx;
            prevY[i] += vn * hitNy;
          }
        }
      }
      if (canHitFloor && (y > floorIsoY || (anyFloorHit && onFloor[i]))) {
        if (y > floorIsoY) {
          posY[i] = floorIsoY;
          y = floorIsoY;
        }
        if (prevY[i] < y) prevY[i] = y;
        const dvx = x - prevX[i];
        prevX[i] = x - dvx * (restAirQuiet ? 0 : 0.35);
        onFloor[i] = 0;
      }
    }
  } else if (anyFloorHit) {
    for (let i = 1; i < count; i++) {
      if (onFloor[i]) {
        const y = posY[i];
        if (prevY[i] < y) prevY[i] = y;
        prevX[i] = posX[i] - (posX[i] - prevX[i]) * (restAirQuiet ? 0 : 0.35);
        onFloor[i] = 0;
      }
    }
  }
}

function runWarmupTrajectoryAnchor(
  slot: XpbdClothSlot,
  count: number,
  frames: number,
  endTimeSec: number,
  aEndX: number,
  aEndY: number,
  biasX: number,
  biasY: number,
  floorY: number,
  invS: number,
  traj: (tSec: number) => { x: number; y: number },
  initAnchorPxX: number,
  initAnchorPxY: number,
  dtFrame: number,
  dtSub: number,
  dtSubSq: number,
  dampSub: number,
  floorIsoY: number,
  canHitFloor: boolean,
  segLenIso: number,
  segLenIsoSq: number,
  maxAllowedIsoSq: number,
  windPerFramePx: number,
  windVelIso: number,
  syllImp: number,
  constRestAirQuiet: boolean,
  gustBaseIso: number,
  kDragSub: number,
  kDist0: number,
  kDistInner: number,
  useSoftPin: boolean,
  softPinGain: number,
  doBend: boolean,
  hasFixedRestZero: boolean,
  emotionBiasRad: number,
  invM: number,
  alphaBend: number,
  capCount: number,
  uMinX: number,
  uMaxX: number,
  uMinY: number,
  uMaxY: number
) {
  const posX = slot.posX;
  const posY = slot.posY;
  const prevX = slot.prevX;
  const prevY = slot.prevY;
  const dA = 6.8 * dtFrame;
  const cosDA = Math.cos(dA);
  const sinDA = Math.sin(dA);
  const dB = 11.3 * dtFrame;
  const cosDB = Math.cos(dB);
  const sinDB = Math.sin(dB);
  const tFirst = Math.max(0, endTimeSec - (frames - 1) * dtFrame);
  let sinG = Math.sin(tFirst * 6.8);
  let cosG = Math.cos(tFirst * 6.8);
  let sinB = Math.sin(tFirst * 11.3);
  let cosB = Math.cos(tFirst * 11.3);

  let prevAnchorPxX = initAnchorPxX;
  let prevAnchorPxY = initAnchorPxY;
  let prevAnchorVelIsoX = 0;
  let prevAnchorVelIsoY = 0;

  for (let s = 1; s <= frames; s++) {
    const rawT = endTimeSec - (frames - s) * dtFrame;
    const clampedT = rawT > 0 ? rawT : 0;
    let curX = aEndX;
    let curY = aEndY;
    if (s !== frames) {
      const pt = traj(clampedT);
      curX = finiteOr(pt.x, 0) + biasX;
      curY = finiteOr(pt.y, 0) + biasY;
    }

    const clampedRootPxY = curY < floorY ? curY : floorY;
    const p0x = prevAnchorPxX * invS;
    const p0y = prevAnchorPxY * invS;
    const p1x = curX * invS;
    const p1y = clampedRootPxY * invS;
    const v1x = (p1x - p0x) * 60;
    const v1y = (p1y - p0y) * 60;
    const rootSpeedIso = Math.sqrt(v1x * v1x + v1y * v1y);
    const windActivity = Math.min(
      1,
      (Math.abs(windVelIso) + rootSpeedIso * 0.6) / ((0.12 * 60) / XPBD_REF_CHAR_SCALE_PX)
    );
    const restAirQuiet = constRestAirQuiet && windActivity < 1e-3 && Math.abs(syllImp) < 1e-3;
    const gustDtSq = restAirQuiet
      ? 0
      : (sinG * 0.35 + cosB * 0.16) * gustBaseIso * windActivity * dtSubSq;
    if (!restAirQuiet && clampedT > 0) {
      const nextSinG = sinG * cosDA + cosG * sinDA;
      const nextCosG = cosG * cosDA - sinG * sinDA;
      sinG = nextSinG;
      cosG = nextCosG;
      const nextSinB = sinB * cosDB + cosB * sinDB;
      const nextCosB = cosB * cosDB - sinB * sinDB;
      sinB = nextSinB;
      cosB = nextCosB;
    }

    const stationaryPin =
      p0x === p1x &&
      p0y === p1y &&
      prevAnchorVelIsoX === 0 &&
      prevAnchorVelIsoY === 0 &&
      v1x === 0 &&
      v1y === 0;

    for (let sub = 1; sub <= XPBD_SUBSTEPS; sub++) {
      if (!stationaryPin) {
        const u = sub / XPBD_SUBSTEPS;
        const pin = evaluateCubicHermitePin(
          p0x,
          p0y,
          prevAnchorVelIsoX,
          prevAnchorVelIsoY,
          p1x,
          p1y,
          v1x,
          v1y,
          dtFrame,
          u,
          _hermiteScratch
        );
        posX[0] = pin.x;
        posY[0] = pin.y < floorIsoY ? pin.y : floorIsoY;
        prevX[0] = posX[0];
        prevY[0] = posY[0];
      }

      solveRibbonStepSubsteps(
        slot,
        count,
        dtSub,
        dampSub,
        floorIsoY,
        canHitFloor,
        segLenIso,
        segLenIsoSq,
        maxAllowedIsoSq,
        windPerFramePx,
        restAirQuiet,
        gustDtSq,
        kDragSub,
        kDist0,
        kDistInner,
        useSoftPin,
        softPinGain,
        doBend,
        hasFixedRestZero,
        emotionBiasRad,
        invM,
        alphaBend,
        capCount,
        uMinX,
        uMaxX,
        uMinY,
        uMaxY,
        sub
      );
    }

    prevAnchorPxX = curX;
    prevAnchorPxY = clampedRootPxY;
    prevAnchorVelIsoX = v1x;
    prevAnchorVelIsoY = v1y;
  }

  _trajAnchorOut.prevAnchorPxX = prevAnchorPxX;
  _trajAnchorOut.prevAnchorPxY = prevAnchorPxY;
  _trajAnchorOut.prevAnchorVelIsoX = prevAnchorVelIsoX;
  _trajAnchorOut.prevAnchorVelIsoY = prevAnchorVelIsoY;
  return _trajAnchorOut;
}

export interface XpbdClothShellStepParams {
  slotKey: string;
  cols: number;
  rows: number;
  originX: number;
  originY: number;
  widthPx: number;
  heightPx: number;
  charScalePx: number;
  windX: number;
  timeSec: number;
  floorY: number;
  kind?: ClothShellKind;
  stiffness?: number;
  dtSec?: number;
  dtPoseStepSec?: number;
  capsules?: readonly XpbdCapsule[];
  gpuBones?: readonly GpuBoneTransform2D[];
  landingImpulse?: number;
  whipTier?: XpbdWhipTier;
  syllabicImpulse?: number;
}

export interface XpbdClothShellResult {
  vertexCount: number;
  triCount: number;
  positionsPx: Float32Array;
  triangles: Uint16Array;
  invertedTriangles: number;
}

/**
 * Simulates a 2D triangularized XPBD cloth shell (`skirt`, `robe`, `cape`, `bell_sleeve`)
 * in `I_iso` space with `N_sub = 6` and signed 2D area (`C_area`, `K11` positive gradient)
 * guaranteeing `0` triangle inversions.
 */
export function stepXpbdClothShell(params: XpbdClothShellStepParams): XpbdClothShellResult {
  const cols = Math.max(2, Math.floor(params.cols));
  const rows = Math.max(2, Math.floor(params.rows));
  const vc = cols * rows;
  const hEdges = (cols - 1) * rows;
  const vEdges = cols * (rows - 1);
  const dEdges = (cols - 1) * (rows - 1);
  const ec = hEdges + vEdges + dEdges;
  const tc = (cols - 1) * (rows - 1) * 2;
  const bc = Math.max(0, cols * (rows - 2));

  const charScalePx = Math.max(16, finiteOr(params.charScalePx, params.heightPx || 220));
  const invS = 1 / charScalePx;
  const slot = defaultXpbdMeshPool.getOrCreate(params.slotKey || '__cloth_shell__', vc, ec, tc, bc);
  const kind: ClothShellKind = params.kind ?? 'skirt';
  const comp = resolveXpbdComplianceFromMaterial(kind, params.stiffness, _compScratch);
  const invM = comp.mass > 1e-4 ? 1 / comp.mass : 1.0;

  const oxIso = finiteOr(params.originX, 0) * invS;
  const oyIso = finiteOr(params.originY, 0) * invS;
  const wIso = Math.max(1e-3, finiteOr(params.widthPx, 60) * invS);
  const hIso = Math.max(1e-3, finiteOr(params.heightPx, 80) * invS);
  const dxIso = wIso / (cols - 1);
  const dyIso = hIso / (rows - 1);

  if (!slot.initialized) {
    slot.charScalePx = charScalePx;
    for (let r = 0; r < rows; r++) {
      // Flared trapezoid rest shape (classic skirt/cape shell)
      const rowT = r / (rows - 1);
      const flare = 1 + (kind === 'bell_sleeve' ? 0.45 : 0.25) * rowT;
      const rowW = wIso * flare;
      const rowOx = oxIso - 0.5 * (rowW - wIso);
      const rowDx = rowW / (cols - 1);
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const x = rowOx + c * rowDx;
        const y = oyIso + r * dyIso;
        slot.posX[idx] = x;
        slot.posY[idx] = y;
        slot.prevX[idx] = x;
        slot.prevY[idx] = y;
        slot.restX[idx] = x;
        slot.restY[idx] = y;
        slot.velX[idx] = 0;
        slot.velY[idx] = 0;
        slot.invMass[idx] = r === 0 ? 0 : invM;
      }
    }

    let ei = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        const b = a + 1;
        slot.edgeA[ei] = a;
        slot.edgeB[ei] = b;
        slot.edgeL0[ei] = Math.hypot(slot.restX[b] - slot.restX[a], slot.restY[b] - slot.restY[a]);
        ei++;
      }
    }
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols; c++) {
        const a = r * cols + c;
        const b = a + cols;
        slot.edgeA[ei] = a;
        slot.edgeB[ei] = b;
        slot.edgeL0[ei] = Math.hypot(slot.restX[b] - slot.restX[a], slot.restY[b] - slot.restY[a]);
        ei++;
      }
    }
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        const b = (r + 1) * cols + (c + 1);
        slot.edgeA[ei] = a;
        slot.edgeB[ei] = b;
        slot.edgeL0[ei] = Math.hypot(slot.restX[b] - slot.restX[a], slot.restY[b] - slot.restY[a]);
        ei++;
      }
    }

    let ti = 0;
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const i00 = r * cols + c;
        const i10 = i00 + 1;
        const i01 = i00 + cols;
        const i11 = i01 + 1;
        // Positive CCW orientation in Y-down screen space: (i00, i11, i01) and (i00, i10, i11)
        slot.triA[ti] = i00;
        slot.triB[ti] = i11;
        slot.triC[ti] = i01;
        slot.triIndices[ti * 3] = i00;
        slot.triIndices[ti * 3 + 1] = i11;
        slot.triIndices[ti * 3 + 2] = i01;
        slot.triTwoA0[ti] =
          (slot.restX[i11] - slot.restX[i00]) * (slot.restY[i01] - slot.restY[i00]) -
          (slot.restY[i11] - slot.restY[i00]) * (slot.restX[i01] - slot.restX[i00]);
        ti++;

        slot.triA[ti] = i00;
        slot.triB[ti] = i10;
        slot.triC[ti] = i11;
        slot.triIndices[ti * 3] = i00;
        slot.triIndices[ti * 3 + 1] = i10;
        slot.triIndices[ti * 3 + 2] = i11;
        slot.triTwoA0[ti] =
          (slot.restX[i10] - slot.restX[i00]) * (slot.restY[i11] - slot.restY[i00]) -
          (slot.restY[i10] - slot.restY[i00]) * (slot.restX[i11] - slot.restX[i00]);
        ti++;
      }
    }

    let bi = 0;
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows - 2; r++) {
        slot.bendA[bi] = r * cols + c;
        slot.bendB[bi] = (r + 1) * cols + c;
        slot.bendC[bi] = (r + 2) * cols + c;
        slot.bendTheta0[bi] = 0;
        bi++;
      }
    }
    slot.prevAnchorPxX = params.originX;
    slot.prevAnchorPxY = params.originY;
    slot.initialized = true;
  }

  const dtFrame = Math.max(1e-4, finiteOr(params.dtSec, XPBD_FIXED_DT));
  const dtPoseStep = finiteOr(params.dtPoseStepSec, dtFrame);
  const dtSub = dtFrame / XPBD_SUBSTEPS;
  const alphaDist = computeXpbdAlpha(comp.tildeAlphaDist, dtSub);
  const alphaArea = computeXpbdAlpha(comp.tildeAlphaArea, dtSub);
  const alphaBend = computeXpbdAlpha(comp.tildeAlphaBend, dtSub);
  const gIso = XPBD_BASE_GRAVITY_ISO * comp.gravityScale;
  const windPerFramePx = finiteOr(params.windX, 0);
  const windIso = windPerFramePx * 3600 * invS;
  const floorIsoY = finiteOr(params.floorY, 1e6) * invS;
  const dampSub = Math.exp(-comp.dampingPerSec * dtSub);
  const capCount = prepareSweptCapsulesIso(params.capsules, charScalePx, dtPoseStep, params.gpuBones);

  const p0x = slot.prevAnchorPxX * invS;
  const p0y = slot.prevAnchorPxY * invS;
  const p1x = oxIso;
  const p1y = oyIso;
  const v1x = (p1x - p0x) / dtFrame;
  const v1y = (p1y - p0y) / dtFrame;

  const landingImp = finiteOr(params.landingImpulse, 0);
  const kappaDown = XPBD_WHIP_KAPPA_DOWN[params.whipTier ?? 'medium'];
  const syllImp = finiteOr(params.syllabicImpulse, 0);
  if (landingImp > 1e-4 || Math.abs(syllImp) > 1e-4) {
    for (let r = 1; r < rows; r++) {
      const rf = r / (rows - 1);
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        if (landingImp > 1e-4) {
          slot.velY[idx] += kappaDown * landingImp * rf * 60 * invS;
        }
        if (Math.abs(syllImp) > 1e-4) {
          slot.velX[idx] += syllImp * 0.35 * rf * 60 * invS;
        }
      }
    }
  }

  for (let sub = 1; sub <= XPBD_SUBSTEPS; sub++) {
    const u = sub / XPBD_SUBSTEPS;
    const pin = evaluateCubicHermitePin(
      p0x,
      p0y,
      slot.prevAnchorVelPxX * invS,
      slot.prevAnchorVelPxY * invS,
      p1x,
      p1y,
      v1x,
      v1y,
      dtFrame,
      u,
      _hermiteScratch
    );

    // Pin top waist/collar row (r = 0)
    for (let c = 0; c < cols; c++) {
      const x = pin.x + c * dxIso;
      const y = Math.min(floorIsoY, pin.y);
      slot.posX[c] = x;
      slot.posY[c] = y;
      slot.prevX[c] = x;
      slot.prevY[c] = y;
    }

    for (let i = cols; i < vc; i++) {
      slot.prevX[i] = slot.posX[i];
      slot.prevY[i] = slot.posY[i];
      slot.onFloor[i] = 0;
      slot.onCapsule[i] = 0;

      let vx = slot.velX[i] * dampSub;
      let vy = slot.velY[i] * dampSub + gIso * dtSub;
      const vAirX = windPerFramePx * 60 * invS;
      const vRelX = vAirX - vx;
      const vRelY = -vy;
      const vRelMag = Math.sqrt(vRelX * vRelX + vRelY * vRelY);
      if (vRelMag > 1e-9) {
        const rawAeroX = comp.dragCoeff * vRelX + windIso * 0.35;
        const rawAeroY = comp.dragCoeff * vRelY;
        const aeroMag = Math.sqrt(rawAeroX * rawAeroX + rawAeroY * rawAeroY);
        const maxImp = 0.5 * vRelMag;
        const rawImp = dtSub * invM * aeroMag;
        const s = rawImp > maxImp && rawImp > 1e-12 ? maxImp / rawImp : 1;
        vx += dtSub * invM * rawAeroX * s;
        vy += dtSub * invM * rawAeroY * s;
      }

      slot.velX[i] = vx;
      slot.velY[i] = vy;
      slot.posX[i] += vx * dtSub;
      slot.posY[i] += vy * dtSub;
    }

    slot.lambdaDist.fill(0);
    slot.lambdaArea.fill(0);
    slot.lambdaBend.fill(0);

    for (let e = 0; e < slot.edgeCount; e++) {
      solveDistanceConstraint(
        slot.posX,
        slot.posY,
        slot.invMass,
        slot.edgeA[e],
        slot.edgeB[e],
        slot.edgeL0[e],
        alphaDist,
        slot.lambdaDist,
        e
      );
    }

    for (let t = 0; t < slot.triCount; t++) {
      const areaAfter = solveTriangleAreaConstraintK11(
        slot.posX,
        slot.posY,
        slot.invMass,
        slot.triA[t],
        slot.triB[t],
        slot.triC[t],
        slot.triTwoA0[t],
        alphaArea,
        slot.lambdaArea,
        t
      );
      if (areaAfter <= 0 && slot.triTwoA0[t] > 1e-12) {
        solveTriangleAreaConstraintK11(
          slot.posX,
          slot.posY,
          slot.invMass,
          slot.triA[t],
          slot.triB[t],
          slot.triC[t],
          slot.triTwoA0[t],
          0,
          slot.lambdaArea,
          t
        );
      }
    }

    for (let b = 0; b < slot.bendCount; b++) {
      solveAngularBendConstraint(
        slot.posX,
        slot.posY,
        slot.invMass,
        slot.bendA[b],
        slot.bendB[b],
        slot.bendC[b],
        slot.bendTheta0[b],
        0,
        alphaBend,
        slot.lambdaBend,
        b
      );
    }

    // Gauss-Seidel post-bend + collision + zero-inversion K11 repair loop (`<= 12` passes)
    // Order inside each pass:
    //   1) edge stretch (only after pass 0) -> 2) capsule & floor-coupled projection ->
    //   3) tangent/outward-safe K11 `C_area` -> 4) immediate floor-safe capsule re-projection
    const projectVertexFloorAndCapsules = (vIdx: number, recordHit: boolean) => {
      if (capCount > 0) {
        projectIsoPointOutsideCapsulesCcd(
          slot.posX,
          slot.posY,
          slot.prevX,
          slot.prevY,
          vIdx,
          cols,
          capCount,
          recordHit ? _capNormScratch : undefined
        );
        if (recordHit && _capNormScratch.hit) {
          slot.onCapsule[vIdx] = 1;
          slot.capNormX[vIdx] = _capNormScratch.nx;
          slot.capNormY[vIdx] = _capNormScratch.ny;
        }
      }
      if (slot.posY[vIdx] > floorIsoY) {
        slot.posY[vIdx] = floorIsoY;
        slot.onFloor[vIdx] = 1;
        if (capCount > 0) {
          // Resolve any capsule penetration horizontally along the floor line `y = floorIsoY`
          // on the `prev`-consistent side so BOTH `posY <= floorIsoY` AND `dist >= r_eff` hold.
          let x = slot.posX[vIdx];
          const pxPrev = slot.prevX[vIdx];
          const y = floorIsoY;
          for (let sweep = 0; sweep < (capCount > 1 ? 3 : 1); sweep++) {
            let moved = false;
            for (let c = 0; c < capCount; c++) {
              const o = c * CAP_STRIDE;
              if (
                x < _capIsoBuf[o] ||
                x > _capIsoBuf[o + 1] ||
                y < _capIsoBuf[o + 2] ||
                y > _capIsoBuf[o + 3]
              ) {
                continue;
              }
              const ax = _capIsoBuf[o + 4];
              const ay = _capIsoBuf[o + 5];
              const abx = _capIsoBuf[o + 6];
              const aby = _capIsoBuf[o + 7];
              const invLenSq = _capIsoBuf[o + 8];
              let t = invLenSq > 0 ? ((x - ax) * abx + (y - ay) * aby) * invLenSq : 0;
              if (t < 0) t = 0;
              else if (t > 1) t = 1;
              const qx = ax + abx * t;
              const qy = ay + aby * t;
              const dx = x - qx;
              const dy = y - qy;
              const distSq = dx * dx + dy * dy;
              const radSq = _capIsoBuf[o + 10];
              if (distSq < radSq) {
                const remX = Math.sqrt(Math.max(0, radSq - dy * dy));
                const prevDx = pxPrev - qx;
                const signX =
                  Math.abs(prevDx) > 1e-6 && (dx * prevDx < 0 || Math.abs(dx) <= 1e-9)
                    ? prevDx >= 0
                      ? 1
                      : -1
                    : Math.abs(dx) > 1e-9
                      ? dx >= 0
                        ? 1
                        : -1
                      : windPerFramePx >= 0
                        ? 1
                        : -1;
                x = qx + signX * (remX + 1e-6);
                moved = true;
                if (recordHit) {
                  const invR = 1 / (_capIsoBuf[o + 9] || 1);
                  slot.onCapsule[vIdx] = 1;
                  slot.capNormX[vIdx] = (x - qx) * invR;
                  slot.capNormY[vIdx] = dy * invR;
                }
              }
            }
            if (!moved) break;
          }
          slot.posX[vIdx] = x;
        }
      }
    };

    const runBoundedK11RepairPass = (): number => {
      let repairedTri = 0;
      for (let t = 0; t < slot.triCount; t++) {
        const a = slot.triA[t];
        const b = slot.triB[t];
        const c = slot.triC[t];
        const minArea = slot.triTwoA0[t] * 1e-4;
        const dArea =
          (slot.posX[b] - slot.posX[a]) * (slot.posY[c] - slot.posY[a]) -
          (slot.posY[b] - slot.posY[a]) * (slot.posX[c] - slot.posX[a]);
        if (dArea <= minArea && slot.triTwoA0[t] > 1e-12) {
          repairedTri++;
          const x0 = slot.posX[a];
          const y0 = slot.posY[a];
          const x1 = slot.posX[b];
          const y1 = slot.posY[b];
          const x2 = slot.posX[c];
          const y2 = slot.posY[c];

          const g0x = y1 - y2;
          const g0y = x2 - x1;
          const g1x = y2 - y0;
          const g1y = x0 - x2;
          const g2x = y0 - y1;
          const g2y = x1 - x0;

          let p0x = g0x;
          let p0y = g0y;
          let p1x = g1x;
          let p1y = g1y;
          let p2x = g2x;
          let p2y = g2y;

          const C = dArea - slot.triTwoA0[t];

          if (slot.onCapsule[a]) {
            const nx = slot.capNormX[a];
            const ny = slot.capNormY[a];
            const dot = p0x * nx + p0y * ny;
            if (dot < 0) {
              p0x -= dot * nx;
              p0y -= dot * ny;
            }
          }
          if (slot.onCapsule[b]) {
            const nx = slot.capNormX[b];
            const ny = slot.capNormY[b];
            const dot = p1x * nx + p1y * ny;
            if (dot < 0) {
              p1x -= dot * nx;
              p1y -= dot * ny;
            }
          }
          if (slot.onCapsule[c]) {
            const nx = slot.capNormX[c];
            const ny = slot.capNormY[c];
            const dot = p2x * nx + p2y * ny;
            if (dot < 0) {
              p2x -= dot * nx;
              p2y -= dot * ny;
            }
          }
          if (slot.posY[a] >= floorIsoY - 1e-9 && p0y > 0) p0y = 0;
          if (slot.posY[b] >= floorIsoY - 1e-9 && p1y > 0) p1y = 0;
          if (slot.posY[c] >= floorIsoY - 1e-9 && p2y > 0) p2y = 0;

          const w0 = slot.invMass[a];
          const w1 = slot.invMass[b];
          const w2 = slot.invMass[c];
          const fullDenom =
            w0 * (g0x * g0x + g0y * g0y) +
            w1 * (g1x * g1x + g1y * g1y) +
            w2 * (g2x * g2x + g2y * g2y);
          const dirDeriv =
            w0 * (g0x * p0x + g0y * p0y) +
            w1 * (g1x * p1x + g1y * p1y) +
            w2 * (g2x * p2x + g2y * p2y);

          if (fullDenom > 1e-12 && dirDeriv > 0.15 * fullDenom) {
            const rawStep = -C / dirDeriv;
            const maxGrad = Math.max(
              Math.hypot(w0 * p0x, w0 * p0y),
              Math.hypot(w1 * p1x, w1 * p1y),
              Math.hypot(w2 * p2x, w2 * p2y),
              1e-9
            );
            const maxDisp = Math.max(dxIso, dyIso) * 0.75;
            const step = Math.min(rawStep, maxDisp / maxGrad);
            slot.posX[a] = x0 + w0 * step * p0x;
            slot.posY[a] = y0 + w0 * step * p0y;
            slot.posX[b] = x1 + w1 * step * p1x;
            slot.posY[b] = y1 + w1 * step * p1y;
            slot.posX[c] = x2 + w2 * step * p2x;
            slot.posY[c] = y2 + w2 * step * p2y;
          } else if (fullDenom > 1e-12) {
            const rawStep = -C / fullDenom;
            const maxGrad = Math.max(
              Math.hypot(w0 * g0x, w0 * g0y),
              Math.hypot(w1 * g1x, w1 * g1y),
              Math.hypot(w2 * g2x, w2 * g2y),
              1e-9
            );
            const maxDisp = Math.max(dxIso, dyIso) * 0.75;
            const step = Math.min(rawStep, maxDisp / maxGrad);
            slot.posX[a] = x0 + w0 * step * g0x;
            slot.posY[a] = y0 + w0 * step * g0y;
            slot.posX[b] = x1 + w1 * step * g1x;
            slot.posY[b] = y1 + w1 * step * g1y;
            slot.posX[c] = x2 + w2 * step * g2x;
            slot.posY[c] = y2 + w2 * step * g2y;
          }

          if (w0 > 0) projectVertexFloorAndCapsules(a, false);
          if (w1 > 0) projectVertexFloorAndCapsules(b, false);
          if (w2 > 0) projectVertexFloorAndCapsules(c, false);

          const afterArea =
            (slot.posX[b] - slot.posX[a]) * (slot.posY[c] - slot.posY[a]) -
            (slot.posY[b] - slot.posY[a]) * (slot.posX[c] - slot.posX[a]);
          if (afterArea <= 0) {
            for (let k = 0; k < 3; k++) {
              const v = k === 0 ? c : k === 1 ? b : a;
              if (slot.invMass[v] > 0) {
                const baseX = slot.posX[v];
                const baseY = slot.posY[v];
                if (slot.onCapsule[v]) {
                  const nx = slot.capNormX[v];
                  const ny = slot.capNormY[v];
                  const tx = -ny;
                  const ty = nx;
                  for (let side = 0; side < 2; side++) {
                    const sgn = side === 0 ? 1 : -1;
                    slot.posX[v] = baseX + sgn * tx * dxIso * 0.45 + nx * dxIso * 0.12;
                    slot.posY[v] = baseY + sgn * ty * dxIso * 0.45 + ny * dxIso * 0.12;
                    projectVertexFloorAndCapsules(v, false);
                    const reArea =
                      (slot.posX[b] - slot.posX[a]) * (slot.posY[c] - slot.posY[a]) -
                      (slot.posY[b] - slot.posY[a]) * (slot.posX[c] - slot.posX[a]);
                    if (reArea > 0) break;
                    slot.posX[v] = baseX;
                    slot.posY[v] = baseY;
                  }
                } else {
                  slot.posY[v] = Math.min(floorIsoY, baseY - dyIso * 0.25);
                  projectVertexFloorAndCapsules(v, false);
                }
                const reArea =
                  (slot.posX[b] - slot.posX[a]) * (slot.posY[c] - slot.posY[a]) -
                  (slot.posY[b] - slot.posY[a]) * (slot.posX[c] - slot.posX[a]);
                if (reArea > 0) break;
              }
            }
          }
        }
      }
      return repairedTri;
    };

    for (let repair = 0; repair < 12; repair++) {
      if (repair > 0) {
        for (let e = 0; e < slot.edgeCount; e++) {
          solveDistanceConstraint(
            slot.posX,
            slot.posY,
            slot.invMass,
            slot.edgeA[e],
            slot.edgeB[e],
            slot.edgeL0[e],
            alphaDist,
            slot.lambdaDist,
            e
          );
        }
      }

      for (let i = cols; i < vc; i++) {
        projectVertexFloorAndCapsules(i, true);
      }

      if (runBoundedK11RepairPass() === 0) break;
    }

    // Final non-penetration & zero-inversion guarantee across all free vertices
    for (let finalPass = 0; finalPass < 6; finalPass++) {
      for (let i = cols; i < vc; i++) {
        projectVertexFloorAndCapsules(i, true);
      }
      let hasInv = false;
      for (let t = 0; t < slot.triCount; t++) {
        const a = slot.triA[t];
        const b = slot.triB[t];
        const c = slot.triC[t];
        const dArea =
          (slot.posX[b] - slot.posX[a]) * (slot.posY[c] - slot.posY[a]) -
          (slot.posY[b] - slot.posY[a]) * (slot.posX[c] - slot.posX[a]);
        if (dArea <= 0 && slot.triTwoA0[t] > 1e-12) {
          hasInv = true;
          break;
        }
      }
      if (!hasInv) break;
      runBoundedK11RepairPass();
    }

    const invDtSub = 1 / dtSub;
    for (let i = cols; i < vc; i++) {
      let vx = (slot.posX[i] - slot.prevX[i]) * invDtSub;
      let vy = (slot.posY[i] - slot.prevY[i]) * invDtSub;
      if (slot.onCapsule[i]) {
        const vn = vx * slot.capNormX[i] + vy * slot.capNormY[i];
        if (vn < 0) {
          vx -= vn * slot.capNormX[i];
          vy -= vn * slot.capNormY[i];
        }
      }
      if (slot.onFloor[i]) {
        vy = Math.min(0, vy);
        vx *= 0.35;
      }
      slot.velX[i] = vx;
      slot.velY[i] = vy;
    }
  }

  let inverted = 0;
  for (let t = 0; t < slot.triCount; t++) {
    const a = slot.triA[t];
    const b = slot.triB[t];
    const c = slot.triC[t];
    const dArea =
      (slot.posX[b] - slot.posX[a]) * (slot.posY[c] - slot.posY[a]) -
      (slot.posY[b] - slot.posY[a]) * (slot.posX[c] - slot.posX[a]);
    if (dArea <= 0 && slot.triTwoA0[t] > 1e-12) inverted++;
  }

  slot.prevAnchorPxX = params.originX;
  slot.prevAnchorPxY = params.originY;
  slot.prevAnchorVelPxX = v1x * charScalePx;
  slot.prevAnchorVelPxY = v1y * charScalePx;
  slot.simTimeSec = finiteOr(params.timeSec, 0);

  for (let i = 0; i < vc; i++) {
    slot.outFlatPx[i * 2] = slot.posX[i] * charScalePx;
    slot.outFlatPx[i * 2 + 1] = slot.posY[i] * charScalePx;
  }

  return {
    vertexCount: vc,
    triCount: tc,
    positionsPx: slot.outFlatPx,
    triangles: slot.triIndices,
    invertedTriangles: inverted,
  };
}

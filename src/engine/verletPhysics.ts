import {
  SECONDARY_CHAIN_MATERIAL_PRESETS,
  type SecondaryChainMaterial,
} from './autoRigSetupEngine';
import type { GpuBoneTransform2D } from './renderParitySpec';
import {
  XPBD_BASE_GRAVITY_ISO,
  XPBD_FIXED_DT,
  XPBD_REF_CHAR_SCALE_PX,
  clearXpbdMeshPool,
  defaultXpbdMeshPool,
  evaluateXpbdRibbonWarmup,
  prepareSweptCapsulesIso,
  resetXpbdRibbonSlot,
  stepXpbdClothShell,
  stepXpbdRibbonSlot,
  type ClothShellKind,
  type XpbdCapsule,
  type XpbdClothShellResult,
  type XpbdClothShellStepParams,
  type XpbdClothSlot,
  type XpbdWhipTier,
} from './xpbdClothEngine';

export type { ClothShellKind, XpbdClothShellResult, XpbdClothShellStepParams, XpbdWhipTier };
export { clearXpbdMeshPool, stepXpbdClothShell };

/**
 * KÂĞIT Phase 5 + Faz 2 Stream 2C — Time-Step Invariant (`dt`) & `I_iso` XPBD Cloth/Scarf/Hair Solver.
 *  1. Fixed `1/60s` substep accumulator + 3-point quadratic trajectory reconstruction + non-mutating
 *     fractional `alpha` lookahead interpolation (`<= 1.0 px` tip parity across 24 / 60 / 144 Hz).
 *  2. Delegates 1D ribbons and 2D cloth shells (`skirt, robe, cape, bell_sleeve`) to `xpbdClothEngine.ts`
 *     in isotropic normalized space `I_iso = px / S_char` with `N_sub = 6` substeps and `C_area` (`K11`).
 *  3. Deterministic ribbon evaluator (`evaluateDeterministicVerletRibbon`) runs a **32-substep (`0.533s`)**
 *     warmup backed by persistent zero-GC `XPBDMeshPool`.
 *  4. Supports swept body capsules (`r_eff = r + 0.35 * ||v_capsule|| * dt_step`) transformed by live
 *     `gpuBones` while preserving 100% backward compatibility with all `VerletClothChain` callers.
 */

export interface VerletNode {
  x: number;
  y: number;
  px: number;
  py: number;
  pinned?: boolean;
}

export interface VerletCapsule extends XpbdCapsule {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  radius: number;
  boneIndex?: number;
  vx?: number;
  vy?: number;
}

export interface VerletChainConfig {
  nodeCount: number;
  segmentLength: number;
  gravity: number;
  damping: number;
  constraintIterations: number;
  stiffness?: number;
  material?: SecondaryChainMaterial | ClothShellKind;
  charScalePx?: number;
}

export interface VerletStepParams {
  anchorX: number;
  anchorY: number;
  windX: number;
  timeSec: number;
  floorY: number;
  segmentLength?: number;
  anchorVelX?: number;
  anchorVelY?: number;
  dtSec?: number;
  dtPoseStepSec?: number;
  capsules?: readonly VerletCapsule[];
  gpuBones?: readonly GpuBoneTransform2D[];
  stiffness?: number;
  charScalePx?: number;
  restAnglesRad?: ArrayLike<number>;
  emotionBiasRad?: number;
  landingImpulse?: number;
  whipTier?: XpbdWhipTier;
  syllabicImpulse?: number;
  useSoftTransitionPin?: boolean;
}

export function getVerletMaterialPreset(
  material: SecondaryChainMaterial
): { stiffness: number; damping: number; gravityScale: number; mass: number } {
  return SECONDARY_CHAIN_MATERIAL_PRESETS[material] ?? SECONDARY_CHAIN_MATERIAL_PRESETS.scarf;
}

const FIXED_DT = XPBD_FIXED_DT;
const MAX_ACCUM_DT = 0.25;
const MAX_SUBSTEPS_PER_CALL = 16;
const DETERMINISTIC_WARMUP_SUBSTEPS = 32;
export const DEFAULT_VERLET_POOL_CAPACITY = 64;

// Precomputed per-substep capsule scratch (Zero-GC)
const MAX_SCRATCH_CAPSULES = 32;
const _capAx = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capAy = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capAbx = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capAby = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capInvLenSq = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capRad = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capRadSq = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capMinX = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capMaxX = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capMinY = new Float64Array(MAX_SCRATCH_CAPSULES);
const _capMaxY = new Float64Array(MAX_SCRATCH_CAPSULES);

const _detRibbonKeys: string[] = Array.from({ length: 33 }, (_, i) => `__det_ribbon_${i}__`);
const _detWarmupScratch: Parameters<typeof evaluateXpbdRibbonWarmup>[0] = {
  slot: null as unknown as XpbdClothSlot,
  frames: DETERMINISTIC_WARMUP_SUBSTEPS,
  startTimeSec: 0,
  endTimeSec: 0,
  a0X: 0,
  a0Y: 0,
  aEndX: 0,
  aEndY: 0,
  biasX: 0,
  biasY: 0,
  anchorTrajectory: undefined,
  windX: 0,
  floorY: 1e6,
  segmentLength: 10,
  charScalePx: 220,
  material: 'scarf',
  stiffness: 0.35,
  gravityPerFramePx: undefined,
  gravityIso: undefined,
  dampingFactor: 0.91,
  dtPoseStepSec: FIXED_DT,
  capsules: undefined,
  gpuBones: undefined,
  restAnglesRad: undefined,
  emotionBiasRad: 0,
  landingImpulse: 0,
  whipTier: 'medium',
  syllabicImpulse: 0,
  useSoftTransitionPin: false,
  outTarget: undefined,
};

function finiteOr(v: number | undefined, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

let _chainSlotSeq = 0;

export class VerletClothChain {
  public nodes: VerletNode[];
  public readonly config: VerletChainConfig;
  private readonly xpbdKey: string;
  private readonly probeXpbdKey: string;
  private simNodes: VerletNode[];
  private probeNodes: VerletNode[];
  private anchorScratch = { x: 0, y: 0, t: 0 };
  private lookAnchorScratch = { x: 0, y: 0, t: 0 };
  private initialized = false;
  private accumSec = 0;
  private simAnchorX = 0;
  private simAnchorY = 0;
  private simTimeSec = 0;
  private lastCallAnchorX = 0;
  private lastCallAnchorY = 0;
  private lastCallTimeSec = 0;
  private prev2CallAnchorX = 0;
  private prev2CallAnchorY = 0;
  private prevCallDtSec = 0;
  private hasPrev2Call = false;

  constructor(config?: Partial<VerletChainConfig>) {
    const rawCount = Math.floor(finiteOr(config?.nodeCount, 9));
    const safeCount = Math.max(0, rawCount);
    this.config = {
      nodeCount: safeCount,
      segmentLength: Math.max(1, finiteOr(config?.segmentLength, 9)),
      gravity: finiteOr(config?.gravity, 0.42),
      damping: Math.max(0, Math.min(0.999, finiteOr(config?.damping, 0.94))),
      constraintIterations: Math.max(1, Math.floor(finiteOr(config?.constraintIterations, 5))),
      stiffness: Math.max(0, Math.min(1, finiteOr(config?.stiffness, 0.35))),
      material: config?.material,
      charScalePx: config?.charScalePx,
    };
    const slotId = ++_chainSlotSeq;
    this.xpbdKey = `__verlet_chain_${slotId}__`;
    this.probeXpbdKey = `__verlet_chain_probe_${slotId}__`;

    this.nodes = Array.from({ length: safeCount }, (_, i) => ({
      x: 0,
      y: i * this.config.segmentLength,
      px: 0,
      py: i * this.config.segmentLength,
      pinned: i === 0,
    }));
    this.simNodes = Array.from({ length: safeCount }, (_, i) => ({
      x: 0,
      y: i * this.config.segmentLength,
      px: 0,
      py: i * this.config.segmentLength,
      pinned: i === 0,
    }));
    this.probeNodes = Array.from({ length: safeCount }, (_, i) => ({
      x: 0,
      y: i * this.config.segmentLength,
      px: 0,
      py: i * this.config.segmentLength,
      pinned: i === 0,
    }));
  }

  private acquireSlot(key: string, count: number): XpbdClothSlot {
    return defaultXpbdMeshPool.getOrCreate(
      key,
      count,
      Math.max(0, count - 1),
      0,
      Math.max(0, count - 2)
    );
  }

  public reset(anchorX: number, anchorY: number, segLen?: number, trailDir = -1, syncOut = true): void {
    const ax = finiteOr(anchorX, 0);
    const ay = finiteOr(anchorY, 0);
    const step = Math.max(1, finiteOr(segLen, this.config.segmentLength));
    const dir = Number.isFinite(trailDir) ? Math.max(-1, Math.min(1, trailDir)) : -1;
    const count = this.simNodes.length;
    const charScale = Math.max(64, finiteOr(this.config.charScalePx, step * 18));

    for (let i = 0; i < count; i++) {
      const nx = ax + dir * i * step * 0.35;
      const ny = ay + i * step * 0.85;
      this.simNodes[i].x = nx;
      this.simNodes[i].y = ny;
      this.simNodes[i].px = nx;
      this.simNodes[i].py = ny;
      if (syncOut) {
        this.nodes[i].x = nx;
        this.nodes[i].y = ny;
        this.nodes[i].px = nx;
        this.nodes[i].py = ny;
      }
    }

    if (count > 0) {
      const slot = this.acquireSlot(this.xpbdKey, count);
      resetXpbdRibbonSlot(slot, ax, ay, step, charScale, dir);
    }

    this.accumSec = 0;
    this.simAnchorX = ax;
    this.simAnchorY = ay;
    this.simTimeSec = 0;
    this.lastCallAnchorX = ax;
    this.lastCallAnchorY = ay;
    this.lastCallTimeSec = 0;
    this.prev2CallAnchorX = ax;
    this.prev2CallAnchorY = ay;
    this.prevCallDtSec = 0;
    this.hasPrev2Call = false;
    this.initialized = true;
  }

  public prepareCapsules(
    capsules: readonly VerletCapsule[] | undefined,
    gpuBones?: readonly GpuBoneTransform2D[],
    dtPoseStepSec = FIXED_DT
  ): number {
    if (!capsules || capsules.length === 0) return 0;
    const dtStep = dtPoseStepSec > 0 && Number.isFinite(dtPoseStepSec) ? dtPoseStepSec : FIXED_DT;
    let active = 0;
    const len = capsules.length;
    for (let c = 0; c < len && active < MAX_SCRATCH_CAPSULES; c++) {
      const cap = capsules[c];
      let rad = cap.radius;
      if (!(rad > 0) || !Number.isFinite(rad)) continue;
      let ax = cap.ax;
      let ay = cap.ay;
      let bx = cap.bx;
      let by = cap.by;

      if (
        gpuBones &&
        cap.boneIndex !== undefined &&
        cap.boneIndex >= 0 &&
        cap.boneIndex < gpuBones.length
      ) {
        const bone = gpuBones[cap.boneIndex];
        if (bone) {
          const tax = bone.m00 * ax + bone.m01 * ay + bone.tx;
          const tay = bone.m10 * ax + bone.m11 * ay + bone.ty;
          const tbx = bone.m00 * bx + bone.m01 * by + bone.tx;
          const tby = bone.m10 * bx + bone.m11 * by + bone.ty;
          ax = tax;
          ay = tay;
          bx = tbx;
          by = tby;
          const avgScale = 0.5 * (Math.hypot(bone.m00, bone.m10) + Math.hypot(bone.m01, bone.m11));
          if (avgScale > 1e-4 && Number.isFinite(avgScale)) {
            rad *= avgScale;
          }
        }
      }

      const vMag = Math.hypot(finiteOr(cap.vx, 0), finiteOr(cap.vy, 0));
      rad += 0.35 * vMag * dtStep;

      const abx = bx - ax;
      const aby = by - ay;
      const abLenSq = abx * abx + aby * aby;
      _capAx[active] = ax;
      _capAy[active] = ay;
      _capAbx[active] = abx;
      _capAby[active] = aby;
      _capInvLenSq[active] = abLenSq > 1e-8 ? 1 / abLenSq : 0;
      _capRad[active] = rad;
      _capRadSq[active] = rad * rad;
      _capMinX[active] = (ax < bx ? ax : bx) - rad;
      _capMaxX[active] = (ax > bx ? ax : bx) + rad;
      _capMinY[active] = (ay < by ? ay : by) - rad;
      _capMaxY[active] = (ay > by ? ay : by) + rad;
      active++;
    }
    // Keep xpbd swept capsule cache synchronized too
    prepareSweptCapsulesIso(capsules, 220, dtStep, gpuBones);
    return active;
  }

  private projectNodeCapsulesFast(node: VerletNode, capCount: number): void {
    let x = node.x;
    let y = node.y;
    const maxSweeps = capCount > 1 ? 4 : 1;
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      let moved = false;
      for (let c = 0; c < capCount; c++) {
        if (x < _capMinX[c] || x > _capMaxX[c] || y < _capMinY[c] || y > _capMaxY[c]) continue;
        const ax = _capAx[c];
        const ay = _capAy[c];
        const abx = _capAbx[c];
        const aby = _capAby[c];
        const invLenSq = _capInvLenSq[c];
        let t = invLenSq > 0 ? ((x - ax) * abx + (y - ay) * aby) * invLenSq : 0;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        const qx = ax + abx * t;
        const qy = ay + aby * t;
        const dx = x - qx;
        const dy = y - qy;
        const distSq = dx * dx + dy * dy;
        if (distSq < _capRadSq[c]) {
          const rad = _capRad[c];
          let nx: number;
          let ny: number;
          if (distSq > 1e-10) {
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
        }
      }
      if (!moved) break;
    }
    node.x = x;
    node.y = y;
  }

  private copyNodesToSlot(state: VerletNode[], slot: XpbdClothSlot, charScalePx: number): void {
    const invS = 1 / charScalePx;
    const count = state.length;
    for (let i = 0; i < count; i++) {
      const n = state[i];
      slot.posX[i] = n.x * invS;
      slot.posY[i] = n.y * invS;
      slot.prevX[i] = n.px * invS;
      slot.prevY[i] = n.py * invS;
      slot.velX[i] = ((n.x - n.px) * 60) * invS;
      slot.velY[i] = ((n.y - n.py) * 60) * invS;
    }
    slot.charScalePx = charScalePx;
    slot.initialized = true;
  }

  private copySlotToNodes(slot: XpbdClothSlot, state: VerletNode[]): void {
    const count = state.length;
    const pts = slot.outPoints;
    const s = slot.charScalePx;
    for (let i = 0; i < count; i++) {
      const p = pts[i];
      const n = state[i];
      n.px = slot.prevX[i] * s;
      n.py = slot.prevY[i] * s;
      n.x = p.x;
      n.y = p.y;
    }
  }

  /**
   * Executes one exact `FIXED_DT = 1/60s` substep backed by `xpbdClothEngine.ts` (`I_iso`, `N_sub = 6`).
   */
  private integrateFixedSubstep(
    state: VerletNode[],
    slotKey: string,
    anchorX: number,
    anchorY: number,
    windX: number,
    timeSec: number,
    floorY: number,
    segLen: number,
    substepVelX: number,
    substepVelY: number,
    capsules?: readonly VerletCapsule[],
    stiffnessOverride?: number,
    extra?: {
      gpuBones?: readonly GpuBoneTransform2D[];
      charScalePx?: number;
      dtPoseStepSec?: number;
      restAnglesRad?: ArrayLike<number>;
      emotionBiasRad?: number;
      landingImpulse?: number;
      whipTier?: XpbdWhipTier;
      syllabicImpulse?: number;
      useSoftTransitionPin?: boolean;
    },
    syncSlotFromState = false
  ): void {
    const count = state.length;
    if (count === 0) return;

    const charScalePx = Math.max(
      64,
      finiteOr(extra?.charScalePx, finiteOr(this.config.charScalePx, segLen * 18))
    );
    const slot = this.acquireSlot(slotKey, count);
    if (syncSlotFromState || !slot.initialized) {
      this.copyNodesToSlot(state, slot, charScalePx);
      slot.prevAnchorPxX = state[0].x;
      slot.prevAnchorPxY = state[0].y;
    }

    const effStiffness = Math.max(
      0,
      Math.min(1, finiteOr(stiffnessOverride, finiteOr(this.config.stiffness, 0.35)))
    );

    stepXpbdRibbonSlot(slot, {
      anchorX,
      anchorY,
      windX,
      timeSec,
      floorY,
      segmentLength: segLen,
      charScalePx,
      material: this.config.material ?? 'scarf',
      stiffness: effStiffness,
      gravityPerFramePx: this.config.gravity,
      dampingFactor: this.config.damping,
      dtSec: FIXED_DT,
      dtPoseStepSec: extra?.dtPoseStepSec ?? FIXED_DT,
      anchorVelX: substepVelX,
      anchorVelY: substepVelY,
      capsules,
      gpuBones: extra?.gpuBones,
      restAnglesRad: extra?.restAnglesRad,
      emotionBiasRad: extra?.emotionBiasRad,
      landingImpulse: extra?.landingImpulse,
      whipTier: extra?.whipTier,
      syllabicImpulse: extra?.syllabicImpulse,
      useSoftTransitionPin: extra?.useSoftTransitionPin,
    });

    this.copySlotToNodes(slot, state);
  }

  private evalAnchorAtTau(
    tau: number,
    r0: number,
    clampedDt: number,
    pSimX: number,
    pSimY: number,
    tSim: number,
    pPrevX: number,
    pPrevY: number,
    tPrev: number,
    anchorX: number,
    anchorY: number,
    timeSec: number,
    canQuad: boolean,
    pPrev2X: number,
    pPrev2Y: number,
    out: { x: number; y: number; t: number }
  ): { x: number; y: number; t: number } {
    if (r0 > 1e-9 && tau <= r0) {
      const w = Math.max(0, Math.min(1, tau / r0));
      out.x = pSimX + (pPrevX - pSimX) * w;
      out.y = pSimY + (pPrevY - pSimY) * w;
      out.t = tSim + (tPrev - tSim) * w;
      return out;
    }
    const s = clampedDt > 1e-9 ? (tau - r0) / clampedDt : 1;
    const dtSpan = timeSec >= tPrev ? timeSec - tPrev : clampedDt;
    const tVal = tPrev + dtSpan * s;
    if (canQuad && s <= 1.25) {
      const rRatio = clampedDt / this.prevCallDtSec;
      const vLinX = (anchorX - pPrevX + rRatio * rRatio * (pPrevX - pPrev2X)) / (1 + rRatio);
      const vLinY = (anchorY - pPrevY + rRatio * rRatio * (pPrevY - pPrev2Y)) / (1 + rRatio);
      const quadAx = anchorX - pPrevX - vLinX;
      const quadAy = anchorY - pPrevY - vLinY;
      out.x = pPrevX + vLinX * s + quadAx * s * s;
      out.y = pPrevY + vLinY * s + quadAy * s * s;
      out.t = tVal;
      return out;
    }
    out.x = pPrevX + (anchorX - pPrevX) * s;
    out.y = pPrevY + (anchorY - pPrevY) * s;
    out.t = tVal;
    return out;
  }

  /**
   * Direct fixed-dt substep fast-path for deterministic ribbon evaluation (zero-GC).
   */
  public stepDirectSubstep(
    anchorX: number,
    anchorY: number,
    windX: number,
    timeSec: number,
    floorY: number,
    segLen: number,
    velX: number,
    velY: number,
    capsules?: readonly VerletCapsule[],
    stiffnessOverride?: number,
    syncOut = false,
    _precomputedCapCount = -1,
    gpuBones?: readonly GpuBoneTransform2D[],
    charScalePx?: number
  ): VerletNode[] {
    this.integrateFixedSubstep(
      this.simNodes,
      this.xpbdKey,
      anchorX,
      anchorY,
      windX,
      timeSec,
      floorY,
      segLen,
      velX,
      velY,
      capsules,
      stiffnessOverride,
      { gpuBones, charScalePx }
    );
    this.simAnchorX = anchorX;
    this.simAnchorY = anchorY;
    this.simTimeSec = timeSec;
    this.lastCallAnchorX = anchorX;
    this.lastCallAnchorY = anchorY;
    this.lastCallTimeSec = timeSec;
    if (syncOut) {
      const count = this.simNodes.length;
      for (let i = 0; i < count; i++) {
        const sn = this.simNodes[i];
        const out = this.nodes[i];
        out.x = sn.x;
        out.y = sn.y;
        out.px = sn.px;
        out.py = sn.py;
      }
    }
    return this.nodes;
  }

  /**
   * Advances physical cloth chain by `dtSec` (default `1/60s`) with fixed-substep
   * accumulation + 2-segment quadratic trajectory reconstruction + fractional `alpha` lookahead.
   */
  public step(params: VerletStepParams, dtSec?: number): VerletNode[] {
    const count = this.simNodes.length;
    if (count === 0) return this.nodes;

    const anchorX = finiteOr(params.anchorX, 0);
    const anchorY = finiteOr(params.anchorY, 0);
    const windX = finiteOr(params.windX, 0);
    const timeSec = finiteOr(params.timeSec, 0);
    const floorY = finiteOr(params.floorY, 1e6);
    const segLen = Math.max(3, finiteOr(params.segmentLength, this.config.segmentLength));

    const rawDt = dtSec !== undefined ? dtSec : params.dtSec !== undefined ? params.dtSec : FIXED_DT;
    const validDt = Number.isFinite(rawDt) ? rawDt : FIXED_DT;
    if (validDt <= 0) {
      return this.nodes;
    }
    const clampedDt = Math.min(MAX_ACCUM_DT, validDt);

    if (!this.initialized) {
      const initDir = Math.abs(windX) > 1e-3 ? Math.tanh(windX * 1.5) : -1;
      this.reset(anchorX, anchorY, segLen, initDir);
      const t0 = Math.max(0, timeSec - clampedDt);
      this.simTimeSec = t0;
      this.lastCallTimeSec = t0;
    } else {
      const jumpDist = Math.hypot(anchorX - this.lastCallAnchorX, anchorY - this.lastCallAnchorY);
      const maxSpan = Math.max(segLen * Math.max(2, count) * 1.8, segLen * 4);
      const stepScale = Math.max(1, clampedDt / FIXED_DT);
      if (jumpDist > maxSpan * stepScale) {
        const initDir = Math.abs(windX) > 1e-3 ? Math.tanh(windX * 1.5) : -1;
        this.reset(anchorX, anchorY, segLen, initDir);
        const t0 = Math.max(0, timeSec - clampedDt);
        this.simTimeSec = t0;
        this.lastCallTimeSec = t0;
      }
    }

    if (count === 1) {
      let cx = anchorX;
      let cy = Math.min(floorY, anchorY);
      const capCount = this.prepareCapsules(params.capsules, params.gpuBones, params.dtPoseStepSec);
      if (capCount > 0) {
        this.simNodes[0].x = cx;
        this.simNodes[0].y = cy;
        this.projectNodeCapsulesFast(this.simNodes[0], capCount);
        cx = this.simNodes[0].x;
        cy = Math.min(floorY, this.simNodes[0].y);
      }
      this.simNodes[0].px = this.simNodes[0].x;
      this.simNodes[0].py = this.simNodes[0].y;
      this.simNodes[0].x = cx;
      this.simNodes[0].y = cy;
      this.nodes[0].px = this.simNodes[0].px;
      this.nodes[0].py = this.simNodes[0].py;
      this.nodes[0].x = cx;
      this.nodes[0].y = cy;
      this.prev2CallAnchorX = this.lastCallAnchorX;
      this.prev2CallAnchorY = this.lastCallAnchorY;
      this.prevCallDtSec = clampedDt;
      this.hasPrev2Call = true;
      this.simAnchorX = anchorX;
      this.simAnchorY = anchorY;
      this.simTimeSec = timeSec;
      this.lastCallAnchorX = anchorX;
      this.lastCallAnchorY = anchorY;
      this.lastCallTimeSec = timeSec;
      this.accumSec = 0;
      return this.nodes;
    }

    const r0 = this.accumSec;
    const availSec = r0 + clampedDt;
    const pSimX = this.simAnchorX;
    const pSimY = this.simAnchorY;
    const tSim = this.simTimeSec;

    const pPrevX = this.lastCallAnchorX;
    const pPrevY = this.lastCallAnchorY;
    const tPrev =
      r0 > 1e-9 ? this.lastCallTimeSec : timeSec >= clampedDt ? timeSec - clampedDt : this.simTimeSec;
    const canQuad =
      this.hasPrev2Call &&
      this.prevCallDtSec > 1e-6 &&
      Math.abs(clampedDt - this.prevCallDtSec) <= 0.35 * clampedDt;
    const pPrev2X = this.prev2CallAnchorX;
    const pPrev2Y = this.prev2CallAnchorY;

    const hasExplicitVelX = params.anchorVelX !== undefined && Number.isFinite(params.anchorVelX);
    const hasExplicitVelY = params.anchorVelY !== undefined && Number.isFinite(params.anchorVelY);

    const rawSubsteps = Math.floor((availSec + 1e-9) / FIXED_DT);
    const substeps = Math.min(MAX_SUBSTEPS_PER_CALL, Math.max(0, rawSubsteps));

    let prevSubX = pSimX;
    let prevSubY = pSimY;
    const extraOpts = {
      gpuBones: params.gpuBones,
      charScalePx: params.charScalePx,
      dtPoseStepSec: params.dtPoseStepSec,
      restAnglesRad: params.restAnglesRad,
      emotionBiasRad: params.emotionBiasRad,
      landingImpulse: params.landingImpulse,
      whipTier: params.whipTier,
      syllabicImpulse: params.syllabicImpulse,
      useSoftTransitionPin: params.useSoftTransitionPin,
    };

    for (let s = 1; s <= substeps; s++) {
      const pt = this.evalAnchorAtTau(
        s * FIXED_DT,
        r0,
        clampedDt,
        pSimX,
        pSimY,
        tSim,
        pPrevX,
        pPrevY,
        tPrev,
        anchorX,
        anchorY,
        timeSec,
        canQuad,
        pPrev2X,
        pPrev2Y,
        this.anchorScratch
      );
      const subVx = hasExplicitVelX ? (params.anchorVelX as number) : pt.x - prevSubX;
      const subVy = hasExplicitVelY ? (params.anchorVelY as number) : pt.y - prevSubY;

      this.integrateFixedSubstep(
        this.simNodes,
        this.xpbdKey,
        pt.x,
        pt.y,
        windX,
        pt.t,
        floorY,
        segLen,
        subVx,
        subVy,
        params.capsules,
        params.stiffness,
        s === 1 ? extraOpts : { ...extraOpts, landingImpulse: 0 }
      );
      prevSubX = pt.x;
      prevSubY = pt.y;
      this.simAnchorX = pt.x;
      this.simAnchorY = pt.y;
      this.simTimeSec = pt.t;
    }

    this.prev2CallAnchorX = pPrevX;
    this.prev2CallAnchorY = pPrevY;
    this.prevCallDtSec = clampedDt;
    this.hasPrev2Call = true;
    this.lastCallAnchorX = anchorX;
    this.lastCallAnchorY = anchorY;
    this.lastCallTimeSec = timeSec;

    const consumedSec = substeps * FIXED_DT;
    const remSec =
      rawSubsteps > MAX_SUBSTEPS_PER_CALL ? 0 : Math.max(0, availSec - consumedSec);
    this.accumSec = remSec < 1e-8 ? 0 : remSec;
    const alpha = this.accumSec / FIXED_DT;

    if (alpha <= 1e-6) {
      for (let i = 0; i < count; i++) {
        const sn = this.simNodes[i];
        const out = this.nodes[i];
        out.x = sn.x;
        out.y = sn.y;
        out.px = sn.px;
        out.py = sn.py;
      }
      return this.nodes;
    }

    for (let i = 0; i < count; i++) {
      const sn = this.simNodes[i];
      const pn = this.probeNodes[i];
      pn.x = sn.x;
      pn.y = sn.y;
      pn.px = sn.px;
      pn.py = sn.py;
    }

    const lookPt = this.evalAnchorAtTau(
      (substeps + 1) * FIXED_DT,
      r0,
      clampedDt,
      pSimX,
      pSimY,
      tSim,
      pPrevX,
      pPrevY,
      tPrev,
      anchorX,
      anchorY,
      timeSec,
      canQuad,
      pPrev2X,
      pPrev2Y,
      this.lookAnchorScratch
    );
    const lookVx = hasExplicitVelX ? (params.anchorVelX as number) : lookPt.x - this.simAnchorX;
    const lookVy = hasExplicitVelY ? (params.anchorVelY as number) : lookPt.y - this.simAnchorY;
    this.integrateFixedSubstep(
      this.probeNodes,
      this.probeXpbdKey,
      lookPt.x,
      lookPt.y,
      windX,
      lookPt.t,
      floorY,
      segLen,
      lookVx,
      lookVy,
      params.capsules,
      params.stiffness,
      { ...extraOpts, landingImpulse: 0 },
      true
    );

    this.nodes[0].px = this.simNodes[0].px;
    this.nodes[0].py = this.simNodes[0].py;
    this.nodes[0].x = anchorX;
    this.nodes[0].y = Math.min(floorY, anchorY);

    const capCount = this.prepareCapsules(params.capsules, params.gpuBones, params.dtPoseStepSec);
    for (let i = 1; i < count; i++) {
      const sn = this.simNodes[i];
      const pn = this.probeNodes[i];
      const out = this.nodes[i];
      const prev = this.nodes[i - 1];
      const bx = sn.x + (pn.x - sn.x) * alpha;
      const by = sn.y + (pn.y - sn.y) * alpha;
      const dx = bx - prev.x;
      const dy = by - prev.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 0.0001;
      let nx = bx;
      let ny = by;
      if (dist > segLen * 1.02) {
        nx = prev.x + (dx / dist) * segLen;
        ny = prev.y + (dy / dist) * segLen;
      }
      if (ny > floorY) {
        ny = floorY;
      }
      out.x = nx;
      out.y = ny;
      if (capCount > 0) {
        this.projectNodeCapsulesFast(out, capCount);
        if (out.y > floorY) out.y = floorY;
      }
      out.px = sn.px + (pn.px - sn.px) * alpha;
      out.py = sn.py + (pn.py - sn.py) * alpha;
    }

    return this.nodes;
  }
}

/**
 * Bounded LRU pool of persistent `VerletClothChain` instances so live 60 FPS stages
 * reuse continuous inertia without per-frame `new VerletClothChain` + 32-substep warmup.
 */
export class VerletChainPool {
  private readonly maxEntries: number;
  private readonly entries = new Map<string, VerletClothChain>();
  private lastKey = '';
  private lastChain: VerletClothChain | null = null;

  constructor(maxEntries = DEFAULT_VERLET_POOL_CAPACITY) {
    this.maxEntries = Math.max(4, Math.floor(maxEntries));
  }

  public get size(): number {
    return this.entries.size;
  }

  public getOrCreate(key: string, config?: Partial<VerletChainConfig>): VerletClothChain {
    const safeKey = key || 'default';
    const wantedCount = Math.max(0, Math.floor(finiteOr(config?.nodeCount, 9)));
    const fastExisting = this.lastKey === safeKey ? this.lastChain : this.entries.get(safeKey);
    if (fastExisting && fastExisting.config.nodeCount === wantedCount) {
      if (config?.segmentLength !== undefined && Number.isFinite(config.segmentLength)) {
        fastExisting.config.segmentLength = Math.max(1, config.segmentLength);
      }
      if (config?.gravity !== undefined && Number.isFinite(config.gravity)) {
        fastExisting.config.gravity = config.gravity;
      }
      if (config?.damping !== undefined && Number.isFinite(config.damping)) {
        fastExisting.config.damping = Math.max(0, Math.min(0.999, config.damping));
      }
      if (config?.constraintIterations !== undefined && Number.isFinite(config.constraintIterations)) {
        fastExisting.config.constraintIterations = Math.max(1, Math.floor(config.constraintIterations));
      }
      if (config?.stiffness !== undefined && Number.isFinite(config.stiffness)) {
        fastExisting.config.stiffness = Math.max(0, Math.min(1, config.stiffness));
      }
      if (config?.material !== undefined) {
        fastExisting.config.material = config.material;
      }
      if (config?.charScalePx !== undefined && Number.isFinite(config.charScalePx)) {
        fastExisting.config.charScalePx = config.charScalePx;
      }
      if (this.lastKey !== safeKey) {
        this.entries.delete(safeKey);
        this.entries.set(safeKey, fastExisting);
        this.lastKey = safeKey;
        this.lastChain = fastExisting;
      }
      return fastExisting;
    }

    const created = new VerletClothChain(config);
    this.entries.set(safeKey, created);
    this.lastKey = safeKey;
    this.lastChain = created;
    while (this.entries.size > this.maxEntries) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined) break;
      this.entries.delete(oldest);
    }
    return created;
  }

  public delete(key: string): boolean {
    if (this.lastKey === key) {
      this.lastKey = '';
      this.lastChain = null;
    }
    return this.entries.delete(key);
  }

  public clear(): void {
    this.lastKey = '';
    this.lastChain = null;
    this.entries.clear();
  }
}

const _defaultVerletPool = new VerletChainPool(DEFAULT_VERLET_POOL_CAPACITY);

export function getOrCreateVerletChain(
  key: string,
  config?: Partial<VerletChainConfig>
): VerletClothChain {
  return _defaultVerletPool.getOrCreate(key, config);
}

export function stepVerletChain(
  key: string,
  params: VerletStepParams,
  config?: Partial<VerletChainConfig>
): VerletNode[] {
  const chain = getOrCreateVerletChain(key, config);
  return chain.step(params);
}

export function clearVerletChainPool(key?: string): void {
  if (key !== undefined) {
    _defaultVerletPool.delete(key);
  } else {
    _defaultVerletPool.clear();
  }
  clearXpbdMeshPool(key);
}

/**
 * Deterministic pure evaluator for rendering a physically solved scarf/cape/hair/ear/tail ribbon
 * at any arbitrary scrub timestamp `timeSec`.
 * Upgraded to **32 substeps (`0.533s`)** backed by zero-GC `XPBDMeshPool` (`I_iso`, `N_sub = 6`)
 * with swept `gpuBones` capsule support.
 */
const RIBBON_OUTPUT_RING_SLOTS = 8;
const _emptyRibbonOut: { x: number; y: number }[] = [];
const _ribbonOutRings = new Map<
  number,
  { cursor: number; slots: Array<Array<{ x: number; y: number }>> }
>();

function acquireRibbonOutputSlot(count: number): { x: number; y: number }[] {
  let ring = _ribbonOutRings.get(count);
  if (!ring) {
    const slots: Array<Array<{ x: number; y: number }>> = new Array(RIBBON_OUTPUT_RING_SLOTS);
    for (let s = 0; s < RIBBON_OUTPUT_RING_SLOTS; s++) {
      const arr: Array<{ x: number; y: number }> = new Array(count);
      for (let i = 0; i < count; i++) {
        arr[i] = { x: 0, y: 0 };
      }
      slots[s] = arr;
    }
    ring = { cursor: 0, slots };
    _ribbonOutRings.set(count, ring);
    if (_ribbonOutRings.size > 16) {
      const oldest = _ribbonOutRings.keys().next().value;
      if (oldest !== undefined) _ribbonOutRings.delete(oldest);
    }
  }
  const slot = ring.slots[ring.cursor];
  ring.cursor = (ring.cursor + 1) & (RIBBON_OUTPUT_RING_SLOTS - 1);
  return slot;
}

export function evaluateDeterministicVerletRibbon(params: {
  anchorX: number;
  anchorY: number;
  windX: number;
  timeSec: number;
  floorY: number;
  segmentLength: number;
  nodeCount?: number;
  anchorTrajectory?: (tSec: number) => { x: number; y: number };
  capsules?: readonly VerletCapsule[];
  gpuBones?: readonly GpuBoneTransform2D[];
  stiffness?: number;
  material?: SecondaryChainMaterial | ClothShellKind;
  gravity?: number;
  damping?: number;
  charScalePx?: number;
  dtPoseStepSec?: number;
  restAnglesRad?: ArrayLike<number>;
  emotionBiasRad?: number;
  landingImpulse?: number;
  whipTier?: XpbdWhipTier;
  syllabicImpulse?: number;
  useSoftTransitionPin?: boolean;
}): { x: number; y: number }[] {
  const count = Math.max(0, Math.floor(finiteOr(params.nodeCount, 8)));
  if (count === 0) return _emptyRibbonOut;
  const anchorX = finiteOr(params.anchorX, 0);
  const anchorY = finiteOr(params.anchorY, 0);
  const windX = finiteOr(params.windX, 0);
  const timeSec = finiteOr(params.timeSec, 0);
  const floorY = finiteOr(params.floorY, 1e6);
  const step = Math.max(1, finiteOr(params.segmentLength, 10));
  const charScalePx = Math.max(64, finiteOr(params.charScalePx, step * 18));

  if (count === 1) {
    const singleOut = acquireRibbonOutputSlot(1);
    const slot = defaultXpbdMeshPool.getOrCreate('__det_ribbon_1__', 1, 0, 0, 0);
    resetXpbdRibbonSlot(slot, anchorX, Math.min(floorY, anchorY), step, charScalePx, 0);
    const solved = stepXpbdRibbonSlot(slot, {
      anchorX,
      anchorY,
      windX,
      timeSec,
      floorY,
      segmentLength: step,
      charScalePx,
      capsules: params.capsules,
      gpuBones: params.gpuBones,
      dtPoseStepSec: params.dtPoseStepSec,
    });
    singleOut[0].x = solved[0].x;
    singleOut[0].y = solved[0].y;
    return singleOut;
  }

  const substeps = DETERMINISTIC_WARMUP_SUBSTEPS;
  const dt = FIXED_DT;
  const traj = params.anchorTrajectory;

  let biasX = 0;
  let biasY = 0;
  if (traj) {
    const cur = traj(Math.max(0, timeSec));
    biasX = anchorX - finiteOr(cur.x, anchorX);
    biasY = anchorY - finiteOr(cur.y, anchorY);
  }

  const mat = params.material;
  const preset =
    mat && (mat as SecondaryChainMaterial) in SECONDARY_CHAIN_MATERIAL_PRESETS
      ? getVerletMaterialPreset(mat as SecondaryChainMaterial)
      : null;
  const effStiffness = Math.max(
    0,
    Math.min(1, finiteOr(params.stiffness, preset ? preset.stiffness : 0.35))
  );
  const hasExplicitGravity = params.gravity !== undefined && Number.isFinite(params.gravity);
  const effGravity = hasExplicitGravity ? (params.gravity as number) : undefined;
  const effGravityIso = !hasExplicitGravity
    ? XPBD_BASE_GRAVITY_ISO * (preset ? preset.gravityScale : 1)
    : undefined;
  const effDamping = Math.max(
    0,
    Math.min(0.999, finiteOr(params.damping, preset ? Math.max(0.5, 1 - preset.damping) : 0.91))
  );

  const ribbonKey = count < _detRibbonKeys.length ? _detRibbonKeys[count] : `__det_ribbon_${count}__`;
  const slot = defaultXpbdMeshPool.getOrCreate(
    ribbonKey,
    count,
    count - 1,
    0,
    Math.max(0, count - 2)
  );

  const tStart = Math.max(0, timeSec - substeps * dt);
  let a0X = anchorX;
  let a0Y = anchorY;
  if (traj) {
    const p0 = traj(tStart);
    a0X = finiteOr(p0.x, 0) + biasX;
    a0Y = finiteOr(p0.y, 0) + biasY;
  }
  const aEndX = anchorX;
  const aEndY = anchorY;
  const isoToRefPx = XPBD_REF_CHAR_SCALE_PX / charScalePx;
  const dxTotalRef = (aEndX - a0X) * isoToRefPx;
  const windRef = windX * isoToRefPx;
  const windDir = Math.abs(windRef) > 1e-4 ? Math.tanh(windRef * 1.4) : 0;
  let initialTrailDir = windDir;
  if (Math.abs(dxTotalRef) > 1e-8) {
    const motionBlend = 1 - Math.exp(-Math.abs(dxTotalRef) / 1.2);
    const motionDir = -Math.tanh(dxTotalRef / 1.2);
    initialTrailDir = motionDir * motionBlend + windDir * (1 - motionBlend);
  }

  resetXpbdRibbonSlot(
    slot,
    a0X,
    a0Y,
    step,
    charScalePx,
    initialTrailDir,
    preset ? preset.mass : 0.8,
    true
  );

  _detWarmupScratch.slot = slot;
  _detWarmupScratch.frames = substeps;
  _detWarmupScratch.startTimeSec = tStart;
  _detWarmupScratch.endTimeSec = timeSec;
  _detWarmupScratch.a0X = a0X;
  _detWarmupScratch.a0Y = a0Y;
  _detWarmupScratch.aEndX = aEndX;
  _detWarmupScratch.aEndY = aEndY;
  _detWarmupScratch.biasX = biasX;
  _detWarmupScratch.biasY = biasY;
  _detWarmupScratch.anchorTrajectory = traj;
  _detWarmupScratch.windX = windX;
  _detWarmupScratch.floorY = floorY;
  _detWarmupScratch.segmentLength = step;
  _detWarmupScratch.charScalePx = charScalePx;
  _detWarmupScratch.material = mat ?? 'scarf';
  _detWarmupScratch.stiffness = effStiffness;
  _detWarmupScratch.gravityPerFramePx = effGravity;
  _detWarmupScratch.gravityIso = effGravityIso;
  _detWarmupScratch.dampingFactor = effDamping;
  _detWarmupScratch.dtPoseStepSec = params.dtPoseStepSec ?? dt;
  _detWarmupScratch.capsules = params.capsules;
  _detWarmupScratch.gpuBones = params.gpuBones;
  _detWarmupScratch.restAnglesRad = params.restAnglesRad;
  _detWarmupScratch.emotionBiasRad = params.emotionBiasRad;
  _detWarmupScratch.landingImpulse = params.landingImpulse;
  _detWarmupScratch.whipTier = params.whipTier;
  _detWarmupScratch.syllabicImpulse = params.syllabicImpulse;
  _detWarmupScratch.useSoftTransitionPin = params.useSoftTransitionPin;

  const outSlot = acquireRibbonOutputSlot(count);
  _detWarmupScratch.outTarget = outSlot;

  evaluateXpbdRibbonWarmup(_detWarmupScratch);
  return outSlot;
}

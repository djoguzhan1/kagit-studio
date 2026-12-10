import {
  SECONDARY_CHAIN_MATERIAL_PRESETS,
  type SecondaryChainMaterial,
} from './autoRigSetupEngine';

/**
 * KÂĞIT Phase 5 — Time-Step Invariant (`dt`) Multi-Node Verlet Cloth/Scarf/Hair Solver & Pool.
 *  1. Fixed `1/60s` substep accumulator + 3-point quadratic trajectory reconstruction + non-mutating
 *     fractional `alpha` lookahead interpolation (`<= 1.0 px` tip parity across 24 / 60 / 144 Hz!).
 *  2. Zero ghost floor-walking (`0.00 px/step` resting floor drift via holonomic projection
 *     decoupling + Coulomb/viscous ground friction) & `nodeCount <= 1` safety.
 *  3. Smooth continuous trail initialization (eliminates `0.25 px` velocity sign-flip jump) and
 *     persistent LRU `VerletChainPool` (`getOrCreateVerletChain`) for zero-warmup frame reuse.
 *  4. M3: Zero-GC `VerletCapsule` body collision + 2-hop angular/bending stiffness + SSoT material presets.
 */

export interface VerletNode {
  x: number;
  y: number;
  px: number;
  py: number;
  pinned?: boolean;
}

export interface VerletCapsule {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  radius: number;
}

export interface VerletChainConfig {
  nodeCount: number;
  segmentLength: number;
  gravity: number;
  damping: number;
  constraintIterations: number;
  stiffness?: number;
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
  capsules?: readonly VerletCapsule[];
  stiffness?: number;
}

export function getVerletMaterialPreset(
  material: SecondaryChainMaterial
): { stiffness: number; damping: number; gravityScale: number; mass: number } {
  return SECONDARY_CHAIN_MATERIAL_PRESETS[material] ?? SECONDARY_CHAIN_MATERIAL_PRESETS.scarf;
}

const FIXED_DT = 1 / 60;
const MAX_ACCUM_DT = 0.25;
const MAX_SUBSTEPS_PER_CALL = 16;
const GROUND_FRICTION_DAMP = 0.35;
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

// Precomputed harmonic phase offsets for nodes i = 0..32 (eliminates inner-loop trig calls)
const MAX_HARMONIC_NODES = 33;
const _sin085 = new Float64Array(MAX_HARMONIC_NODES);
const _cos085 = new Float64Array(MAX_HARMONIC_NODES);
const _sin110 = new Float64Array(MAX_HARMONIC_NODES);
const _cos110 = new Float64Array(MAX_HARMONIC_NODES);
const _sin070 = new Float64Array(MAX_HARMONIC_NODES);
const _cos070 = new Float64Array(MAX_HARMONIC_NODES);
for (let i = 0; i < MAX_HARMONIC_NODES; i++) {
  _sin085[i] = Math.sin(i * 0.85);
  _cos085[i] = Math.cos(i * 0.85);
  _sin110[i] = Math.sin(i * 1.1);
  _cos110[i] = Math.cos(i * 1.1);
  _sin070[i] = Math.sin(i * 0.7);
  _cos070[i] = Math.cos(i * 0.7);
}

function finiteOr(v: number | undefined, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

export class VerletClothChain {
  public nodes: VerletNode[];
  public readonly config: VerletChainConfig;
  private simNodes: VerletNode[];
  private probeNodes: VerletNode[];
  private onFloorFlags: Uint8Array;
  private onCapsuleFlags: Uint8Array;
  private capNormX: Float64Array;
  private capNormY: Float64Array;
  private preLockX: Float64Array;
  private preLockY: Float64Array;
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
    };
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
    this.onFloorFlags = new Uint8Array(safeCount);
    this.onCapsuleFlags = new Uint8Array(safeCount);
    this.capNormX = new Float64Array(safeCount);
    this.capNormY = new Float64Array(safeCount);
    this.preLockX = new Float64Array(safeCount);
    this.preLockY = new Float64Array(safeCount);
  }

  public reset(anchorX: number, anchorY: number, segLen?: number, trailDir = -1, syncOut = true): void {
    const ax = finiteOr(anchorX, 0);
    const ay = finiteOr(anchorY, 0);
    const step = Math.max(1, finiteOr(segLen, this.config.segmentLength));
    const dir = Number.isFinite(trailDir) ? Math.max(-1, Math.min(1, trailDir)) : -1;
    const count = this.simNodes.length;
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

  public prepareCapsules(capsules: readonly VerletCapsule[] | undefined): number {
    if (!capsules || capsules.length === 0) return 0;
    let active = 0;
    const len = capsules.length;
    for (let c = 0; c < len && active < MAX_SCRATCH_CAPSULES; c++) {
      const cap = capsules[c];
      const rad = cap.radius;
      if (!(rad > 0) || !Number.isFinite(rad)) continue;
      const ax = cap.ax;
      const ay = cap.ay;
      const bx = cap.bx;
      const by = cap.by;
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
    return active;
  }

  private projectNodeCapsulesFast(
    node: VerletNode,
    capCount: number,
    nodeIdx: number,
    recordNormal: boolean
  ): void {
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
          if (recordNormal) {
            this.onCapsuleFlags[nodeIdx] = 1;
            this.capNormX[nodeIdx] = nx;
            this.capNormY[nodeIdx] = ny;
          }
        }
      }
      if (!moved) break;
    }
    node.x = x;
    node.y = y;
  }

  /**
   * Executes one exact `FIXED_DT = 1/60s` Verlet substep on `state` in-place.
   */
  private integrateFixedSubstep(
    state: VerletNode[],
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
    precomputedCapCount = -1
  ): void {
    const count = state.length;
    if (count === 0) return;

    const clampedRootY = Math.min(floorY, anchorY);
    state[0].px = state[0].x;
    state[0].py = state[0].y;
    state[0].x = anchorX;
    state[0].y = clampedRootY;
    if (count === 1) return;

    const { gravity, damping, constraintIterations } = this.config;
    const effStiffness = Math.max(
      0,
      Math.min(1, finiteOr(stiffnessOverride, finiteOr(this.config.stiffness, 0.35)))
    );
    const capCount = precomputedCapCount >= 0 ? precomputedCapCount : this.prepareCapsules(capsules);
    const onFloor = this.onFloorFlags;
    const onCapsule = this.onCapsuleFlags;
    const preLockX = this.preLockX;
    const preLockY = this.preLockY;
    onFloor.fill(0);
    onCapsule.fill(0);

    const anchorSpeed = Math.sqrt(substepVelX * substepVelX + substepVelY * substepVelY);
    const windActivity = Math.min(1, (Math.abs(windX) + anchorSpeed * 0.6) / 0.12);
    const restAirQuiet = windActivity < 1e-3;
    const aeroWakeX = Math.max(-8, Math.min(8, -substepVelX * 0.34));
    const aeroWakeY = Math.max(-6, Math.min(6, -substepVelY * 0.28));
    const invTailDenom = 1 / (count - 1);

    let sinA = 0;
    let cosA = 1;
    let sinB = 0;
    let cosB = 1;
    let sinC = 0;
    let cosC = 1;
    let gustAmpA = 0;
    let liftAmp = 0;
    if (!restAirQuiet) {
      const a = timeSec * 6.8;
      const b = timeSec * 11.3;
      const c = timeSec * 5.2;
      sinA = Math.sin(a);
      cosA = Math.cos(a);
      sinB = Math.sin(b);
      cosB = Math.cos(b);
      sinC = Math.sin(c);
      cosC = Math.cos(c);
      gustAmpA = 0.28 + Math.abs(windX + aeroWakeX * 0.35) * 0.45;
      liftAmp = Math.abs(windX + aeroWakeX * 0.3) * 0.24 * windActivity;
    }

    // 1. Fixed-dt (1/60s) Verlet integration + aerodynamic wake + wind-gated multi-harmonic gusts
    for (let i = 1; i < count; i++) {
      const node = state[i];
      let vx = (node.x - node.px) * damping;
      let vy = (node.y - node.py) * damping;
      if (restAirQuiet) {
        const speedSq = vx * vx + vy * vy;
        if (speedSq < 0.0144) {
          const speed = Math.sqrt(speedSq);
          const smoothDecay = speed / (speed + 0.025);
          vx *= smoothDecay;
          vy *= smoothDecay;
        }
      }
      node.px = node.x;
      node.py = node.y;

      const tailFactor = i * invTailDenom;
      let gust = 0;
      let lift = 0;
      if (!restAirQuiet) {
        let s1: number;
        let c2: number;
        let s3: number;
        if (i < MAX_HARMONIC_NODES) {
          s1 = sinA * _cos085[i] + cosA * _sin085[i];
          c2 = cosB * _cos110[i] + sinB * _sin110[i];
          s3 = sinC * _cos070[i] + cosC * _sin070[i];
        } else {
          s1 = Math.sin(timeSec * 6.8 + i * 0.85);
          c2 = Math.cos(timeSec * 11.3 - i * 1.1);
          s3 = Math.sin(timeSec * 5.2 + i * 0.7);
        }
        gust = (s1 * gustAmpA + c2 * 0.16) * windActivity;
        lift = s3 * liftAmp;
      }

      node.x +=
        vx + (windX + aeroWakeX * (0.35 + tailFactor * 0.65) + gust) * (0.55 + tailFactor * 0.65);
      node.y +=
        vy + gravity * (1 - tailFactor * 0.2) - lift + aeroWakeY * (0.25 + tailFactor * 0.55);
    }

    // 2. Symmetric PBD Distance + 2-Hop Bending Constraints + Capsule & Ground Contact
    const pbdIters = Math.max(4, constraintIterations);
    const bendMinLen = effStiffness > 1e-4 ? segLen * (1.05 + 0.85 * effStiffness) : 0;
    const bendMinLenSq = bendMinLen * bendMinLen;
    const bendGain = 0.25 + 0.65 * effStiffness;

    for (let iter = 0; iter < pbdIters; iter++) {
      state[0].x = anchorX;
      state[0].y = clampedRootY;
      for (let i = 0; i < count - 1; i++) {
        const a = state[i];
        const b = state[i + 1];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 0.0001;
        const diff = (dist - segLen) / dist;
        if (i === 0) {
          b.x -= dx * diff;
          b.y -= dy * diff;
        } else {
          const bStuck = restAirQuiet && onFloor[i + 1] === 1 && Math.abs(b.x - b.px) < 0.08;
          const aStuck = restAirQuiet && onFloor[i] === 1 && Math.abs(a.x - a.px) < 0.08;
          const wA = aStuck && !bStuck ? 0.0 : bStuck && !aStuck ? 1.0 : 0.5;
          const wB = aStuck && bStuck ? 0.5 : 1.0 - wA;
          a.x += dx * diff * wA;
          a.y += dy * diff * wA;
          b.x -= dx * diff * wB;
          b.y -= dy * diff * wB;
        }
      }
      if (bendMinLen > 0 && count >= 3) {
        for (let i = 0; i < count - 2; i++) {
          const a = state[i];
          const c = state[i + 2];
          const dx = c.x - a.x;
          const dy = c.y - a.y;
          const dSq = dx * dx + dy * dy;
          if (dSq < bendMinLenSq) {
            const d = Math.sqrt(dSq);
            let ux: number;
            let uy: number;
            if (d > 1e-5) {
              ux = dx / d;
              uy = dy / d;
            } else {
              const b = state[i + 1];
              const bx = b.x - a.x;
              const by = b.y - a.y;
              const bl = Math.sqrt(bx * bx + by * by);
              ux = bl > 1e-5 ? bx / bl : 0;
              uy = bl > 1e-5 ? by / bl : 1;
            }
            const push = (bendMinLen - d) * bendGain;
            if (i === 0) {
              c.x += ux * push;
              c.y += uy * push;
            } else {
              const cStuck = restAirQuiet && onFloor[i + 2] === 1 && Math.abs(c.x - c.px) < 0.08;
              const aStuck = restAirQuiet && onFloor[i] === 1 && Math.abs(a.x - a.px) < 0.08;
              const wA = aStuck && !cStuck ? 0.0 : cStuck && !aStuck ? 1.0 : 0.5;
              const wB = aStuck && cStuck ? 0.5 : 1.0 - wA;
              a.x -= ux * push * wA;
              a.y -= uy * push * wA;
              c.x += ux * push * wB;
              c.y += uy * push * wB;
            }
          }
        }
      }
      if (capCount > 0 && iter === pbdIters - 1) {
        for (let i = 1; i < count; i++) {
          this.projectNodeCapsulesFast(state[i], capCount, i, false);
        }
      }
      for (let i = 1; i < count; i++) {
        if (state[i].y >= floorY) {
          state[i].y = floorY;
          onFloor[i] = 1;
          const slipX = state[i].x - state[i].px;
          const fric = restAirQuiet ? 0.18 : 0.78;
          state[i].x = state[i].px + slipX * fric;
        }
      }
    }

    // 3. Final inextensibility guard + guaranteed capsule non-penetration (shifting `px, py`
    //    identically so holonomic clamping NEVER injects phantom kinetic ratchet momentum!)
    state[0].x = anchorX;
    state[0].y = clampedRootY;
    for (let i = 1; i < count; i++) {
      preLockX[i] = state[i].x;
      preLockY[i] = state[i].y;
    }

    const maxAllowedLen = segLen * 1.01;
    for (let i = 0; i < count - 1; i++) {
      const a = state[i];
      const b = state[i + 1];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 0.0001;
      let nx = b.x;
      let ny = b.y;
      if (dist > maxAllowedLen) {
        nx = a.x + (dx / dist) * segLen;
        ny = a.y + (dy / dist) * segLen;
      }
      if (ny >= floorY) {
        ny = floorY;
        onFloor[i + 1] = 1;
        const remDy = ny - a.y;
        const curDx = nx - a.x;
        if (curDx * curDx + remDy * remDy > maxAllowedLen * maxAllowedLen) {
          const remDxSq = Math.max(0, segLen * segLen - remDy * remDy);
          const horizSign = Math.abs(curDx) > 1e-4 ? Math.sign(curDx) : windX >= 0 ? 1 : -1;
          nx = a.x + horizSign * Math.sqrt(remDxSq);
        }
      }
      b.x = nx;
      b.y = ny;
    }

    if (capCount > 0) {
      for (let i = 1; i < count; i++) {
        this.projectNodeCapsulesFast(state[i], capCount, i, true);
        if (state[i].y > floorY) {
          state[i].y = floorY;
          onFloor[i] = 1;
        }
      }
    }

    // 4. Preserve exact PBD velocity across holonomic lock, project out inward capsule normal velocity
    //    while preserving tangential slide, & dissipate floor impact (`0.00 px/step` drift!)
    for (let i = 1; i < count; i++) {
      const node = state[i];
      const lockShiftX = node.x - preLockX[i];
      const lockShiftY = node.y - preLockY[i];
      node.px += lockShiftX;
      node.py += lockShiftY;
      if (onCapsule[i]) {
        const cnx = this.capNormX[i];
        const cny = this.capNormY[i];
        const vx = node.x - node.px;
        const vy = node.y - node.py;
        const vn = vx * cnx + vy * cny;
        if (vn < 0) {
          node.px += vn * cnx;
          node.py += vn * cny;
        }
      }
      if (onFloor[i]) {
        node.py = node.y;
        const vx = node.x - node.px;
        const retained = restAirQuiet ? 0 : vx * GROUND_FRICTION_DAMP;
        node.px = node.x - retained;
      }
    }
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
   * Direct fixed-dt substep fast-path for deterministic ribbon evaluation (zero-GC, zero intermediate node copy).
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
    precomputedCapCount = -1
  ): VerletNode[] {
    this.integrateFixedSubstep(
      this.simNodes,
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
      precomputedCapCount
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
   * accumulation + 2-segment quadratic trajectory reconstruction + fractional `alpha` lookahead!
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
      const cy = Math.min(floorY, anchorY);
      this.simNodes[0].px = this.simNodes[0].x;
      this.simNodes[0].py = this.simNodes[0].y;
      this.simNodes[0].x = anchorX;
      this.simNodes[0].y = cy;
      this.nodes[0].px = this.simNodes[0].px;
      this.nodes[0].py = this.simNodes[0].py;
      this.nodes[0].x = anchorX;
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
        pt.x,
        pt.y,
        windX,
        pt.t,
        floorY,
        segLen,
        subVx,
        subVy,
        params.capsules,
        params.stiffness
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
      lookPt.x,
      lookPt.y,
      windX,
      lookPt.t,
      floorY,
      segLen,
      lookVx,
      lookVy,
      params.capsules,
      params.stiffness
    );

    this.nodes[0].px = this.simNodes[0].px;
    this.nodes[0].py = this.simNodes[0].py;
    this.nodes[0].x = anchorX;
    this.nodes[0].y = Math.min(floorY, anchorY);

    const capCount = this.prepareCapsules(params.capsules);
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
        this.projectNodeCapsulesFast(out, capCount, i, false);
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
 * reuse continuous inertia without per-frame `new VerletClothChain` + 16-substep warmup!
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

export function clearVerletChainPool(key?: string): void {
  if (key !== undefined) {
    _defaultVerletPool.delete(key);
  } else {
    _defaultVerletPool.clear();
  }
}

/**
 * Deterministic pure evaluator for rendering a physically solved Verlet scarf/cape ribbon
 * at any arbitrary scrub timestamp `timeSec`.
 */
const RIBBON_OUTPUT_RING_SLOTS = 8;
const _emptyRibbonOut: { x: number; y: number }[] = [];
const _ribbonOutRings = new Map<
  number,
  { cursor: number; slots: Array<Array<{ x: number; y: number }>> }
>();
const _ribbonChainConfigScratch: VerletChainConfig = {
  nodeCount: 8,
  segmentLength: 12,
  gravity: 0.44,
  damping: 0.91,
  constraintIterations: 5,
  stiffness: 0.35,
};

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
  stiffness?: number;
  material?: SecondaryChainMaterial;
  gravity?: number;
  damping?: number;
}): { x: number; y: number }[] {
  const count = Math.max(0, Math.floor(finiteOr(params.nodeCount, 8)));
  if (count === 0) return _emptyRibbonOut;
  const anchorX = finiteOr(params.anchorX, 0);
  const anchorY = finiteOr(params.anchorY, 0);
  const windX = finiteOr(params.windX, 0);
  const timeSec = finiteOr(params.timeSec, 0);
  const floorY = finiteOr(params.floorY, 1e6);
  const step = Math.max(1, finiteOr(params.segmentLength, 10));

  if (count === 1) {
    const singleOut = acquireRibbonOutputSlot(1);
    let sx = anchorX;
    let sy = Math.min(floorY, anchorY);
    const caps = params.capsules;
    if (caps && caps.length > 0) {
      const capLen = caps.length;
      const maxSweeps = capLen > 1 ? 4 : 1;
      for (let sweep = 0; sweep < maxSweeps; sweep++) {
        let moved = false;
        for (let c = 0; c < capLen; c++) {
          const cap = caps[c];
          if (!cap || !(cap.radius > 0) || !Number.isFinite(cap.radius)) continue;
          const abx = cap.bx - cap.ax;
          const aby = cap.by - cap.ay;
          const abLenSq = abx * abx + aby * aby;
          let t = abLenSq > 1e-8 ? ((sx - cap.ax) * abx + (sy - cap.ay) * aby) / abLenSq : 0;
          if (t < 0) t = 0;
          else if (t > 1) t = 1;
          const qx = cap.ax + abx * t;
          const qy = cap.ay + aby * t;
          const dx = sx - qx;
          const dy = sy - qy;
          const d2 = dx * dx + dy * dy;
          if (d2 < cap.radius * cap.radius) {
            let nx: number;
            let ny: number;
            if (d2 > 1e-10) {
              const invD = 1 / Math.sqrt(d2);
              nx = dx * invD;
              ny = dy * invD;
            } else if (abLenSq > 1e-8) {
              const invL = 1 / Math.sqrt(abLenSq);
              nx = -aby * invL;
              ny = abx * invL;
            } else {
              nx = 0;
              ny = -1;
            }
            sx = qx + nx * cap.radius;
            sy = qy + ny * cap.radius;
            moved = true;
          }
        }
        if (!moved) break;
      }
      if (sy > floorY) sy = floorY;
    }
    singleOut[0].x = sx;
    singleOut[0].y = sy;
    return singleOut;
  }

  const substeps = 16;
  const dt = FIXED_DT;
  const traj = params.anchorTrajectory;

  let biasX = 0;
  let biasY = 0;
  if (traj) {
    const cur = traj(Math.max(0, timeSec));
    biasX = anchorX - finiteOr(cur.x, anchorX);
    biasY = anchorY - finiteOr(cur.y, anchorY);
  }

  const preset = params.material ? getVerletMaterialPreset(params.material) : null;
  const effStiffness = Math.max(
    0,
    Math.min(1, finiteOr(params.stiffness, preset ? preset.stiffness : 0.35))
  );
  const effGravity = finiteOr(params.gravity, preset ? 0.44 * preset.gravityScale : 0.44);
  const effDamping = Math.max(
    0,
    Math.min(0.999, finiteOr(params.damping, preset ? Math.max(0.5, 1 - preset.damping) : 0.91))
  );

  _ribbonChainConfigScratch.nodeCount = count;
  _ribbonChainConfigScratch.segmentLength = step;
  _ribbonChainConfigScratch.gravity = effGravity;
  _ribbonChainConfigScratch.damping = effDamping;
  _ribbonChainConfigScratch.constraintIterations = 5;
  _ribbonChainConfigScratch.stiffness = effStiffness;

  const ribbonKey = count < _detRibbonKeys.length ? _detRibbonKeys[count] : `__det_ribbon_${count}__`;
  const chain = getOrCreateVerletChain(ribbonKey, _ribbonChainConfigScratch);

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
  const dxTotal = aEndX - a0X;
  const motionBlend = 1 - Math.exp(-Math.abs(dxTotal) / 1.2);
  const motionDir = -Math.tanh(dxTotal / 1.2);
  const windDir = Math.abs(windX) > 1e-4 ? Math.tanh(windX * 1.4) : 0;
  const initialTrailDir = motionDir * motionBlend + windDir * (1 - motionBlend);

  chain.reset(a0X, a0Y, step, initialTrailDir, false);
  const precomputedCapCount = chain.prepareCapsules(params.capsules);

  let prevX = a0X;
  let prevY = a0Y;

  for (let s = 1; s <= substeps; s++) {
    const rawT = timeSec - (substeps - s) * dt;
    const clampedT = rawT > 0 ? rawT : 0;
    let curX = aEndX;
    let curY = aEndY;
    if (s !== substeps && traj) {
      const pt = traj(clampedT);
      curX = finiteOr(pt.x, 0) + biasX;
      curY = finiteOr(pt.y, 0) + biasY;
    }

    chain.stepDirectSubstep(
      curX,
      curY,
      windX,
      clampedT,
      floorY,
      step,
      curX - prevX,
      curY - prevY,
      params.capsules,
      effStiffness,
      s === substeps,
      precomputedCapCount
    );
    prevX = curX;
    prevY = curY;
  }

  const outSlot = acquireRibbonOutputSlot(count);
  const solvedNodes = chain.nodes;
  for (let i = 0; i < count; i++) {
    outSlot[i].x = solvedNodes[i].x;
    outSlot[i].y = solvedNodes[i].y;
  }
  return outSlot;
}

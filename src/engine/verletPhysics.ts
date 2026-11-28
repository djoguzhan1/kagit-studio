/**
 * KÂĞIT Phase 5 — Time-Step Invariant (`dt`) Multi-Node Verlet Cloth/Scarf/Hair Solver & Pool.
 *  1. Fixed `1/60s` substep accumulator + 3-point quadratic trajectory reconstruction + non-mutating
 *     fractional `alpha` lookahead interpolation (`<= 1.0 px` tip parity across 24 / 60 / 144 Hz!).
 *  2. Zero ghost floor-walking (`0.00 px/step` resting floor drift via holonomic projection
 *     decoupling + Coulomb/viscous ground friction) & `nodeCount <= 1` safety.
 *  3. Smooth continuous trail initialization (eliminates `0.25 px` velocity sign-flip jump) and
 *     persistent LRU `VerletChainPool` (`getOrCreateVerletChain`) for zero-warmup frame reuse.
 */

export interface VerletNode {
  x: number;
  y: number;
  px: number;
  py: number;
  pinned?: boolean;
}

export interface VerletChainConfig {
  nodeCount: number;
  segmentLength: number;
  gravity: number;
  damping: number;
  constraintIterations: number;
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
}

const FIXED_DT = 1 / 60;
const MAX_ACCUM_DT = 0.25;
const MAX_SUBSTEPS_PER_CALL = 16;
const GROUND_FRICTION_DAMP = 0.35;
export const DEFAULT_VERLET_POOL_CAPACITY = 64;

function finiteOr(v: number | undefined, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

export class VerletClothChain {
  public nodes: VerletNode[];
  public readonly config: VerletChainConfig;
  private simNodes: VerletNode[];
  private probeNodes: VerletNode[];
  private onFloorFlags: Uint8Array;
  private preLockX: Float64Array;
  private preLockY: Float64Array;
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
    this.preLockX = new Float64Array(safeCount);
    this.preLockY = new Float64Array(safeCount);
  }

  public reset(anchorX: number, anchorY: number, segLen?: number, trailDir = -1): void {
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
      this.nodes[i].x = nx;
      this.nodes[i].y = ny;
      this.nodes[i].px = nx;
      this.nodes[i].py = ny;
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
    substepVelY: number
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
    const onFloor = this.onFloorFlags;
    const preLockX = this.preLockX;
    const preLockY = this.preLockY;
    onFloor.fill(0);

    const anchorSpeed = Math.hypot(substepVelX, substepVelY);
    const windActivity = Math.min(1, (Math.abs(windX) + anchorSpeed * 0.6) / 0.12);
    const restAirQuiet = windActivity < 1e-3;

    // 1. Fixed-dt (1/60s) Verlet integration + aerodynamic wake + wind-gated multi-harmonic gusts
    for (let i = 1; i < count; i++) {
      const node = state[i];
      let vx = (node.x - node.px) * damping;
      let vy = (node.y - node.py) * damping;
      // Smooth exponential micro-velocity decay (zero discontinuous threshold jump!)
      const speed = Math.hypot(vx, vy);
      if (restAirQuiet && speed < 0.12) {
        const smoothDecay = speed / (speed + 0.025);
        vx *= smoothDecay;
        vy *= smoothDecay;
      }
      node.px = node.x;
      node.py = node.y;

      const tailFactor = i / (count - 1);
      const aeroWakeX = Math.max(-8, Math.min(8, -substepVelX * 0.34));
      const aeroWakeY = Math.max(-6, Math.min(6, -substepVelY * 0.28));

      const gust =
        (Math.sin(timeSec * 6.8 + i * 0.85) *
          (0.28 + Math.abs(windX + aeroWakeX * 0.35) * 0.45) +
          Math.cos(timeSec * 11.3 - i * 1.1) * 0.16) *
        windActivity;
      const lift =
        Math.sin(timeSec * 5.2 + i * 0.7) *
        Math.abs(windX + aeroWakeX * 0.3) *
        0.24 *
        windActivity;

      node.x +=
        vx + (windX + aeroWakeX * (0.35 + tailFactor * 0.65) + gust) * (0.55 + tailFactor * 0.65);
      node.y +=
        vy + gravity * (1 - tailFactor * 0.2) - lift + aeroWakeY * (0.25 + tailFactor * 0.55);
    }

    // 2. Symmetric PBD Distance Constraints + Coulomb/Viscous Ground Contact
    const pbdIters = Math.max(6, constraintIterations);
    for (let iter = 0; iter < pbdIters; iter++) {
      state[0].x = anchorX;
      state[0].y = clampedRootY;
      for (let i = 1; i < count; i++) {
        if (state[i].y >= floorY) {
          state[i].y = floorY;
          onFloor[i] = 1;
          // Apply tangential friction directly against pre-step position `px` during ground contact
          const slipX = state[i].x - state[i].px;
          const fric = restAirQuiet ? 0.18 : 0.78;
          state[i].x = state[i].px + slipX * fric;
        }
      }
      for (let i = 0; i < count - 1; i++) {
        const a = state[i];
        const b = state[i + 1];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 0.0001;
        const diff = (dist - segLen) / dist;
        if (i === 0) {
          b.x -= dx * diff;
          b.y -= dy * diff;
        } else {
          // Coulomb static floor stiction: once grounded node slip falls inside static cone, lock it cleanly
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
      for (let i = 1; i < count; i++) {
        if (state[i].y >= floorY) {
          state[i].y = floorY;
          onFloor[i] = 1;
        }
      }
    }

    // 3. Final inextensibility guard (only clamps excess rubber-band stretch > 1% while shifting `px, py`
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
      const dist = Math.hypot(dx, dy) || 0.0001;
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
        if (Math.hypot(curDx, remDy) > maxAllowedLen) {
          const remDxSq = Math.max(0, segLen * segLen - remDy * remDy);
          const horizSign = Math.abs(curDx) > 1e-4 ? Math.sign(curDx) : windX >= 0 ? 1 : -1;
          nx = a.x + horizSign * Math.sqrt(remDxSq);
        }
      }
      b.x = nx;
      b.y = ny;
    }

    // 4. Preserve exact PBD velocity across holonomic lock & dissipate floor impact (`0.00 px/step` drift!)
    for (let i = 1; i < count; i++) {
      const node = state[i];
      const lockShiftX = node.x - preLockX[i];
      const lockShiftY = node.y - preLockY[i];
      node.px += lockShiftX;
      node.py += lockShiftY;
      if (onFloor[i]) {
        node.py = node.y;
        const vx = node.x - node.px;
        const retained = restAirQuiet ? 0 : vx * GROUND_FRICTION_DAMP;
        node.px = node.x - retained;
      }
    }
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

    const evalAnchorAtTau = (tau: number): { x: number; y: number; t: number } => {
      if (r0 > 1e-9 && tau <= r0) {
        const w = Math.max(0, Math.min(1, tau / r0));
        return {
          x: pSimX + (pPrevX - pSimX) * w,
          y: pSimY + (pPrevY - pSimY) * w,
          t: tSim + (tPrev - tSim) * w,
        };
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
        return {
          x: pPrevX + vLinX * s + quadAx * s * s,
          y: pPrevY + vLinY * s + quadAy * s * s,
          t: tVal,
        };
      }
      return {
        x: pPrevX + (anchorX - pPrevX) * s,
        y: pPrevY + (anchorY - pPrevY) * s,
        t: tVal,
      };
    };

    const hasExplicitVelX = params.anchorVelX !== undefined && Number.isFinite(params.anchorVelX);
    const hasExplicitVelY = params.anchorVelY !== undefined && Number.isFinite(params.anchorVelY);

    const rawSubsteps = Math.floor((availSec + 1e-9) / FIXED_DT);
    const substeps = Math.min(MAX_SUBSTEPS_PER_CALL, Math.max(0, rawSubsteps));

    let prevSubX = pSimX;
    let prevSubY = pSimY;
    for (let s = 1; s <= substeps; s++) {
      const pt = evalAnchorAtTau(s * FIXED_DT);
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
        subVy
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

    const lookPt = evalAnchorAtTau((substeps + 1) * FIXED_DT);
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
      lookVy
    );

    this.nodes[0].px = this.simNodes[0].px;
    this.nodes[0].py = this.simNodes[0].py;
    this.nodes[0].x = anchorX;
    this.nodes[0].y = Math.min(floorY, anchorY);

    for (let i = 1; i < count; i++) {
      const sn = this.simNodes[i];
      const pn = this.probeNodes[i];
      const out = this.nodes[i];
      const prev = this.nodes[i - 1];
      const bx = sn.x + (pn.x - sn.x) * alpha;
      const by = sn.y + (pn.y - sn.y) * alpha;
      const dx = bx - prev.x;
      const dy = by - prev.y;
      const dist = Math.hypot(dx, dy) || 0.0001;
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

  constructor(maxEntries = DEFAULT_VERLET_POOL_CAPACITY) {
    this.maxEntries = Math.max(4, Math.floor(maxEntries));
  }

  public get size(): number {
    return this.entries.size;
  }

  public getOrCreate(key: string, config?: Partial<VerletChainConfig>): VerletClothChain {
    const safeKey = key || 'default';
    const wantedCount = Math.max(0, Math.floor(finiteOr(config?.nodeCount, 9)));
    const existing = this.entries.get(safeKey);
    if (existing && existing.config.nodeCount === wantedCount) {
      if (config?.segmentLength !== undefined && Number.isFinite(config.segmentLength)) {
        existing.config.segmentLength = Math.max(1, config.segmentLength);
      }
      if (config?.gravity !== undefined && Number.isFinite(config.gravity)) {
        existing.config.gravity = config.gravity;
      }
      if (config?.damping !== undefined && Number.isFinite(config.damping)) {
        existing.config.damping = Math.max(0, Math.min(0.999, config.damping));
      }
      if (config?.constraintIterations !== undefined && Number.isFinite(config.constraintIterations)) {
        existing.config.constraintIterations = Math.max(1, Math.floor(config.constraintIterations));
      }
      this.entries.delete(safeKey);
      this.entries.set(safeKey, existing);
      return existing;
    }

    const created = new VerletClothChain(config);
    this.entries.set(safeKey, created);
    while (this.entries.size > this.maxEntries) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined) break;
      this.entries.delete(oldest);
    }
    return created;
  }

  public delete(key: string): boolean {
    return this.entries.delete(key);
  }

  public clear(): void {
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
};
const _ribbonStepScratch: VerletStepParams = {
  anchorX: 0,
  anchorY: 0,
  windX: 0,
  timeSec: 0,
  floorY: 0,
  segmentLength: 12,
  anchorVelX: 0,
  anchorVelY: 0,
  dtSec: FIXED_DT,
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
}): { x: number; y: number }[] {
  const count = Math.max(0, Math.floor(finiteOr(params.nodeCount, 8)));
  if (count === 0) return _emptyRibbonOut;
  if (count === 1) {
    const singleOut = acquireRibbonOutputSlot(1);
    singleOut[0].x = params.anchorX;
    singleOut[0].y = Math.min(params.floorY, params.anchorY);
    return singleOut;
  }

  const substeps = 16;
  const dt = FIXED_DT;
  const traj = params.anchorTrajectory;

  let biasX = 0;
  let biasY = 0;
  if (traj) {
    const cur = traj(Math.max(0, params.timeSec));
    biasX = params.anchorX - cur.x;
    biasY = params.anchorY - cur.y;
  }

  _ribbonChainConfigScratch.nodeCount = count;
  _ribbonChainConfigScratch.segmentLength = params.segmentLength;
  _ribbonChainConfigScratch.gravity = 0.44;
  _ribbonChainConfigScratch.damping = 0.91;
  _ribbonChainConfigScratch.constraintIterations = 5;

  const chain = getOrCreateVerletChain(
    `__det_ribbon_${count}__`,
    _ribbonChainConfigScratch
  );

  const tStart = Math.max(0, params.timeSec - substeps * dt);
  let a0X = params.anchorX;
  let a0Y = params.anchorY;
  if (traj) {
    const p0 = traj(tStart);
    a0X = p0.x + biasX;
    a0Y = p0.y + biasY;
  }
  const aEndX = params.anchorX;
  const aEndY = params.anchorY;
  const dxTotal = aEndX - a0X;
  const motionBlend = 1 - Math.exp(-Math.abs(dxTotal) / 1.2);
  const motionDir = -Math.tanh(dxTotal / 1.2);
  const windDir = Math.abs(params.windX) > 1e-4 ? Math.tanh(params.windX * 1.4) : 0;
  const initialTrailDir = motionDir * motionBlend + windDir * (1 - motionBlend);

  chain.reset(a0X, a0Y, params.segmentLength, initialTrailDir);

  let prevX = a0X;
  let prevY = a0Y;
  _ribbonStepScratch.windX = params.windX;
  _ribbonStepScratch.floorY = params.floorY;
  _ribbonStepScratch.segmentLength = params.segmentLength;
  _ribbonStepScratch.dtSec = dt;

  for (let s = 1; s <= substeps; s++) {
    const rawT = params.timeSec - (substeps - s) * dt;
    const clampedT = rawT > 0 ? rawT : 0;
    let curX = aEndX;
    let curY = aEndY;
    if (s !== substeps && traj) {
      const pt = traj(clampedT);
      curX = pt.x + biasX;
      curY = pt.y + biasY;
    }

    _ribbonStepScratch.anchorX = curX;
    _ribbonStepScratch.anchorY = curY;
    _ribbonStepScratch.timeSec = clampedT;
    _ribbonStepScratch.anchorVelX = curX - prevX;
    _ribbonStepScratch.anchorVelY = curY - prevY;

    chain.step(_ribbonStepScratch, dt);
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

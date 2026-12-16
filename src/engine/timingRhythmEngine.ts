import type {
  ArticulatedPoseSnapshot,
  BeatEvent,
  FilmShot,
  SnapHoldMode,
  TimingBeatAction,
  TimingCurveId,
  TimingEnvelopeSample,
} from '../types/film';
import { SQUASH_SPEC, unwrapAngleNear } from './renderParitySpec';

export type { TimingEnvelopeSample } from '../types/film';

export type Stepped24FpsTriggerReason =
  | 'action'
  | 'envelope'
  | 'plosive'
  | 'eye_dart'
  | 'head_turn'
  | 'default';

export interface Stepped24FpsAdaptiveOptions {
  viseme?: string;
  phoneme?: string;
  eyeDartX?: number;
  prevEyeDartX?: number;
  eyeDartY?: number;
  prevEyeDartY?: number;
  headYawDeg?: number;
  prevHeadYawDeg?: number;
  turnImpulseSec?: number | null;
}

export interface TimingResolutionResult {
  tPoseSec: number;
  tCamSec: number;
  steppedFps: 8 | 12 | 24;
  cadenceIntervalIndex: number;
  cacheKey: number;
  inHitStop: boolean;
  inSnapHold: boolean;
  stillnessMask: number;
  movingHoldTremorPx: number;
  stepAgeMs: number;
  activeBeat: BeatEvent | null;
  envelope: TimingEnvelopeSample;
  isOn1s?: boolean;
  eyeDartLeadSec?: number;
  turnBlinkWeight?: number;
  triggerReason?: Stepped24FpsTriggerReason;
}

export interface OverlapCascadeOutput {
  chestCounterRad: number;
  headTiltRad: number;
  headLagY: number;
  shoulderShrugL: number;
  shoulderShrugR: number;
  leftArmLag: number;
  rightArmLag: number;
  leftWristLag: number;
  rightWristLag: number;
}

export interface QuadrupedBeatPhases {
  cycle: number;
  fl: number;
  br: number;
  fr: number;
  bl: number;
  airborneSuspension: boolean;
}

export interface FivePhaseEnvelopeParams {
  localSec: number;
  startSec: number;
  endSec: number;
  action: TimingBeatAction;
  curve: TimingCurveId;
  snapHoldMode?: SnapHoldMode;
  hitStopFrames?: number;
  stillnessMask?: number;
  anticipationSec?: number;
  impulseSec?: number;
  overshootSec?: number;
  settleSec?: number;
  overshootRatio?: number;
  dampingZeta?: number;
  entrySlopeM0?: number;
}

interface ActionTimingDefaults {
  anticipationSec: number;
  impulseSec: number;
  overshootSec: number;
  settleSec: number;
  overshootRatio: number;
  anticipationDepth: number;
  dampingZeta: number;
}

const ACTION_DEFAULTS: Record<TimingBeatAction, ActionTimingDefaults> = {
  impulse: {
    anticipationSec: 0.08,
    impulseSec: 0.14,
    overshootSec: 0.1,
    settleSec: 0.24,
    overshootRatio: 0.18,
    anticipationDepth: 0.12,
    dampingZeta: 0.72,
  },
  anticipation: {
    anticipationSec: 0.18,
    impulseSec: 0.16,
    overshootSec: 0.08,
    settleSec: 0.24,
    overshootRatio: 0.12,
    anticipationDepth: 0.18,
    dampingZeta: 0.8,
  },
  shock_take: {
    anticipationSec: 2 / 24,
    impulseSec: 1 / 24,
    overshootSec: 1 / 24,
    settleSec: 0.28,
    overshootRatio: 0.35,
    anticipationDepth: 0.15,
    dampingZeta: 0.65,
  },
  turn: {
    anticipationSec: 0.06,
    impulseSec: 0.2,
    overshootSec: 0.08,
    settleSec: 0.22,
    overshootRatio: 0.1,
    anticipationDepth: 0.08,
    dampingZeta: 0.85,
  },
  stop: {
    anticipationSec: 0,
    impulseSec: 0.12,
    overshootSec: 0.1,
    settleSec: 0.26,
    overshootRatio: 0.15,
    anticipationDepth: 0,
    dampingZeta: 0.8,
  },
  walk_step: {
    anticipationSec: 0.03,
    impulseSec: 0.14,
    overshootSec: 0.06,
    settleSec: 0.15,
    overshootRatio: 0.08,
    anticipationDepth: 0.05,
    dampingZeta: 0.9,
  },
  recover: {
    anticipationSec: 0,
    impulseSec: 0.18,
    overshootSec: 0.06,
    settleSec: 0.28,
    overshootRatio: 0.06,
    anticipationDepth: 0,
    dampingZeta: 1.05,
  },
};

const MOVING_HOLD_TREMOR_AMP_PX = 2.4;
const MOVING_HOLD_DECAY_PER_SEC = 5.5;
const MOVING_HOLD_FREQ_HZ = 16;
const MOVING_HOLD_PHASE_RAD = Math.PI / 6;
const SHOCK_MOVING_HOLD_FRAMES = 6;
const OVERLAP_WARMUP_STEPS = 27;
const OVERLAP_WARMUP_DT_SEC = 1 / 60;
const OVERLAP_WARMUP_SPAN_SEC = OVERLAP_WARMUP_STEPS * OVERLAP_WARMUP_DT_SEC; // 0.45s

/**
 * Pre-allocated typed-array state pool for the 5-level overlap chain solver (0 B/frame GC).
 * Layout: 9 channels x [pos, vel] = 18 float64 slots.
 */
const _overlapStatePool = new Float64Array(18);

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function quinticSmoothstep(s: number): number {
  const c = clamp01(s);
  return c * c * c * (c * (c * 6 - 15) + 10);
}

function wrap01(v: number): number {
  const r = v % 1;
  return r < 0 ? r + 1 : r;
}

function snapTo24Hz(sec: number): number {
  return Math.round(sec * 24) / 24;
}

/**
 * Monotonic C^1 spacing map [0, 1] -> [0, 1].
 */
export function applyTimingCurveSpacing(p: number, curve: TimingCurveId): number {
  const c = clamp01(p);
  if (c === 0 || c === 1) return c;
  switch (curve) {
    case 'linear':
      return c;
    case 'ease-in-out':
      return c * c * (3 - 2 * c);
    case 'slow-in-slow-out':
      return c * c * c * (c * (c * 6 - 15) + 10);
    case 'snap-out': {
      const inv = 1 - c;
      return 1 - inv * inv * inv;
    }
    case 'overshoot-settle': {
      const inv = 1 - c;
      return 1 - inv * inv;
    }
    case 'linear-impact':
      return 0.4 * c + 0.6 * c * c;
    default:
      return c;
  }
}

interface ResolvedEnvelopeLayout {
  tAnt: number;
  tImp: number;
  tOvEff: number;
  tSettle: number;
  holdApexDur: number;
  rOv: number;
  alphaAnt: number;
  zeta: number;
  m0: number;
  m1: number;
  hitStopDur: number;
  t1: number;
  t2: number;
  t3: number;
  t3HoldEnd: number;
  t4: number;
}

function resolveEnvelopeLayout(params: FivePhaseEnvelopeParams): ResolvedEnvelopeLayout {
  const defaults = ACTION_DEFAULTS[params.action] ?? ACTION_DEFAULTS.impulse;
  const dur = Math.max(1 / 24, params.endSec - params.startSec);

  let tAnt: number;
  let tImp: number;
  let tOv: number;

  if (params.action === 'shock_take') {
    const rawAnt =
      params.anticipationSec !== undefined ? params.anticipationSec : 2 / 24;
    tAnt = Math.max(0, snapTo24Hz(rawAnt));
    tImp =
      params.impulseSec !== undefined
        ? Math.max(1e-4, params.impulseSec)
        : 1 / 24;
    const rawOv =
      params.overshootSec !== undefined ? params.overshootSec : 1 / 24;
    tOv = rawOv <= 0 ? 0 : Math.max(1 / 24, snapTo24Hz(rawOv));
  } else {
    tAnt = Math.max(0, params.anticipationSec ?? defaults.anticipationSec);
    tImp = Math.max(1e-4, params.impulseSec ?? defaults.impulseSec);
    tOv = Math.max(0, params.overshootSec ?? defaults.overshootSec);
  }

  const rOv = Math.max(0, params.overshootRatio ?? defaults.overshootRatio);
  const alphaAnt = tAnt > 1e-6 ? defaults.anticipationDepth : 0;
  const zeta = Math.max(0.15, params.dampingZeta ?? defaults.dampingZeta);

  // Monotonic Cubic Hermite H_imp constraint (B27 C1, FA-01):
  // Ensure m1 <= 2.85 < 3.0 so H_imp'(p2) >= 0 everywhere (0.000 backward dip).
  let tOvEff = tOv;
  let m1 = 0;
  if (rOv > 1e-4) {
    const minTOv = (2 * rOv * tImp) / (2.85 * (1 + alphaAnt));
    tOvEff = Math.max(tOv, minTOv);
    m1 = (2 * rOv * tImp) / ((1 + alphaAnt) * Math.max(1e-6, tOvEff));
    m1 = Math.min(2.85, Math.max(0, m1));
  }
  const m0 = clamp(params.entrySlopeM0 ?? 0, 0, 2.85);

  const holdApexDur =
    params.action === 'shock_take' && params.snapHoldMode === 'moving-hold'
      ? SHOCK_MOVING_HOLD_FRAMES / 24
      : 0;

  let tSettle = Math.max(1e-3, params.settleSec ?? defaults.settleSec);
  if (params.settleSec === undefined) {
    const used = tAnt + tImp + tOvEff + holdApexDur;
    if (used + tSettle > dur && dur > used + 1 / 24) {
      tSettle = dur - used;
    }
  }

  const hitStopFrames = clamp(Math.round(params.hitStopFrames ?? 0), 0, 6);
  const hitStopDur = hitStopFrames / 24;

  const t1 = tAnt;
  const t2 = t1 + tImp;
  const t3 = t2 + tOvEff;
  const t3HoldEnd = t3 + holdApexDur;
  const t4 = t3HoldEnd + tSettle;

  return {
    tAnt,
    tImp,
    tOvEff,
    tSettle,
    holdApexDur,
    rOv,
    alphaAnt,
    zeta,
    m0,
    m1,
    hitStopDur,
    t1,
    t2,
    t3,
    t3HoldEnd,
    t4,
  };
}

function evalHermiteUnit(p: number, m0: number, m1: number): number {
  const p2 = p * p;
  const p3 = p2 * p;
  return (
    m0 * (p3 - 2 * p2 + p) +
    (-2 * p3 + 3 * p2) +
    m1 * (p3 - p2)
  );
}

function evalSettleDecay(tau: number, tSettle: number, zeta: number): number {
  if (tau <= 0) return 1;
  if (tau >= tSettle) return 0;

  if (zeta > 1.0001) {
    // Exact overdamped slow-pole formulation (B27 C1, FA-01)
    const gamma = Math.sqrt(Math.max(0, zeta * zeta - 1));
    const omegaN = 5.65 / ((zeta - gamma) * Math.max(1e-3, tSettle));
    const s1 = -omegaN * (zeta - gamma);
    const s2 = -omegaN * (zeta + gamma);
    const denom = s2 - s1;
    if (Math.abs(denom) < 1e-9) {
      return (1 + omegaN * tau) * Math.exp(-omegaN * tau);
    }
    return (s2 * Math.exp(s1 * tau) - s1 * Math.exp(s2 * tau)) / denom;
  }

  if (zeta >= 0.9999) {
    const omegaN = 5.65 / Math.max(1e-3, tSettle);
    return (1 + omegaN * tau) * Math.exp(-omegaN * tau);
  }

  const omegaN = 5.65 / (Math.max(0.15, zeta) * Math.max(1e-3, tSettle));
  const omegaD = omegaN * Math.sqrt(Math.max(1e-6, 1 - zeta * zeta));
  return (
    Math.exp(-zeta * omegaN * tau) *
    (Math.cos(omegaD * tau) + ((zeta * omegaN) / omegaD) * Math.sin(omegaD * tau))
  );
}

function evalEnvelopeCoreAtOffset(
  effDt: number,
  layout: ResolvedEnvelopeLayout,
  curve: TimingCurveId
): { u: number; squashDelta: number; arcLift: number; phase: 1 | 2 | 3 | 4 | 5 } {
  const maxSquashPos = SQUASH_SPEC.MAX_Y - 1;
  const minSquashNeg = SQUASH_SPEC.MIN_Y - 1;

  if (effDt <= 0) {
    return { u: 0, squashDelta: 0, arcLift: 0, phase: 1 };
  }

  // Phase 1: Anticipation
  if (layout.tAnt > 1e-6 && effDt < layout.t1) {
    const p1 = clamp01(effDt / layout.tAnt);
    const s1 = applyTimingCurveSpacing(p1, 'ease-in-out');
    const u = -layout.alphaAnt * s1;
    const squashDelta = clamp(-0.16 * Math.sin(Math.PI * 0.5 * p1), minSquashNeg, maxSquashPos);
    const arcLift = -0.035 * Math.sin(Math.PI * 0.5 * p1);
    return { u, squashDelta, arcLift, phase: 1 };
  }

  // Phase 2: Monotonic Cubic Hermite Impulse
  if (effDt < layout.t2) {
    const p2 = clamp01((effDt - layout.t1) / layout.tImp);
    const p2Warped = applyTimingCurveSpacing(p2, curve);
    const h = evalHermiteUnit(p2Warped, layout.m0, layout.m1);
    const u = -layout.alphaAnt + (1 + layout.alphaAnt) * h;
    const rawSquash =
      -0.16 * (1 - p2) + 0.22 * Math.sin(Math.PI * p2) + 0.14 * h;
    const squashDelta = clamp(rawSquash, minSquashNeg, maxSquashPos);
    const arcLift = 0.045 * Math.sin(Math.PI * p2);
    return { u, squashDelta, arcLift, phase: 2 };
  }

  // Phase 3: Overshoot
  if (layout.tOvEff > 1e-6 && effDt < layout.t3) {
    const p3 = clamp01((effDt - layout.t2) / layout.tOvEff);
    const u = 1 + layout.rOv * (2 * p3 - p3 * p3);
    const squashDelta = clamp(0.14 * (1 - p3), minSquashNeg, maxSquashPos);
    const arcLift = 0.025 * layout.rOv * (1 - p3);
    return { u, squashDelta, arcLift, phase: 3 };
  }

  // Optional Shock-Take Moving-Hold Apex Plateau [t3, t3HoldEnd)
  if (layout.holdApexDur > 1e-6 && effDt < layout.t3HoldEnd) {
    return {
      u: 1 + layout.rOv,
      squashDelta: 0,
      arcLift: 0.01 * layout.rOv,
      phase: 3,
    };
  }

  // Phase 4: Settle with Overdamped Slow-Pole + Quintic Tail Fade W_tail over [0.85, 1.0]
  if (effDt < layout.t4) {
    const tau = effDt - layout.t3HoldEnd;
    const p4 = clamp01(tau / layout.tSettle);
    const wTail = p4 <= 0.85 ? 1 : p4 >= 1 ? 0 : 1 - quinticSmoothstep((p4 - 0.85) / 0.15);
    const xDecay = evalSettleDecay(tau, layout.tSettle, layout.zeta);
    const u = 1 + layout.rOv * xDecay * wTail;
    const squashDelta = clamp(
      0.1 * layout.rOv * xDecay * wTail,
      minSquashNeg,
      maxSquashPos
    );
    const arcLift = 0.015 * layout.rOv * xDecay * wTail;
    return { u, squashDelta, arcLift, phase: 4 };
  }

  // Phase 5: Hold
  return { u: 1, squashDelta: 0, arcLift: 0, phase: 5 };
}

/**
 * Evaluates the canonical 5-phase anticipation/impulse/overshoot/settle/hold timing envelope (SSoT AC-01).
 */
export function evaluateFivePhaseTimingEnvelope(
  params: FivePhaseEnvelopeParams
): TimingEnvelopeSample {
  const layout = resolveEnvelopeLayout(params);
  const isDeadFreeze = params.snapHoldMode === 'dead-freeze';
  const stillnessMask = isDeadFreeze ? 0 : clamp01(params.stillnessMask ?? 1);

  const dt = params.localSec - params.startSec;
  if (dt < 0) {
    return {
      u: 0,
      uLag: 0,
      squashDelta: 0,
      arcLift: 0,
      phase: 1,
      inHitStop: false,
      inSnapHold: false,
      stillnessMask,
      movingHoldTremorPx: 0,
    };
  }

  let inHitStop = false;
  let effDt = dt;
  if (layout.hitStopDur > 0 && dt >= layout.t2) {
    if (dt < layout.t2 + layout.hitStopDur) {
      inHitStop = true;
      effDt = layout.t2;
    } else {
      effDt = dt - layout.hitStopDur;
    }
  }

  const core = evalEnvelopeCoreAtOffset(effDt, layout, params.curve);
  const lagCore = evalEnvelopeCoreAtOffset(
    Math.max(0, effDt - 0.045),
    layout,
    params.curve
  );

  let inSnapHold = false;
  let movingHoldTremorPx = 0;

  if (isDeadFreeze) {
    inSnapHold = core.phase === 5;
    movingHoldTremorPx = 0;
  } else if (params.snapHoldMode === 'moving-hold') {
    if (
      params.action === 'shock_take' &&
      effDt >= layout.t3 - 1e-9 &&
      effDt < layout.t3HoldEnd - 1e-9
    ) {
      inSnapHold = true;
      const holdStartSec = params.startSec + layout.t3 + layout.hitStopDur;
      const dtHold =
        Math.floor(Math.max(0, params.localSec - holdStartSec) * 24 + 1e-9) / 24;
      movingHoldTremorPx =
        MOVING_HOLD_TREMOR_AMP_PX *
        Math.exp(-MOVING_HOLD_DECAY_PER_SEC * dtHold) *
        Math.sin(2 * Math.PI * MOVING_HOLD_FREQ_HZ * dtHold + MOVING_HOLD_PHASE_RAD);
    } else if (core.phase === 5) {
      inSnapHold = true;
      const holdStartSec = params.startSec + layout.t4 + layout.hitStopDur;
      const dtHold =
        Math.floor(Math.max(0, params.localSec - holdStartSec) * 24 + 1e-9) / 24;
      movingHoldTremorPx =
        MOVING_HOLD_TREMOR_AMP_PX *
        Math.exp(-MOVING_HOLD_DECAY_PER_SEC * dtHold) *
        Math.sin(2 * Math.PI * MOVING_HOLD_FREQ_HZ * dtHold + MOVING_HOLD_PHASE_RAD);
    }
  }

  return {
    u: core.u,
    uLag: lagCore.u,
    squashDelta: core.squashDelta,
    arcLift: core.arcLift,
    phase: core.phase,
    inHitStop,
    inSnapHold,
    stillnessMask,
    movingHoldTremorPx,
  };
}

/**
 * Collision-free composite stepped pose cache key (B27 C2).
 * Eliminates `Math.floor(0.1667 * 24) === Math.floor(0.191 * 24) === 4` collisions.
 */
export function computeSteppedPoseCacheKey(
  cadenceIntervalIndex: number,
  tPoseSec: number
): number {
  return cadenceIntervalIndex * 65536 + Math.round(tPoseSec * 2400);
}

function findActiveBeat(
  beatEvents: readonly BeatEvent[] | undefined,
  localSec: number,
  actorId?: string
): BeatEvent | null {
  if (!beatEvents || beatEvents.length === 0) return null;
  let best: BeatEvent | null = null;
  for (let i = 0; i < beatEvents.length; i++) {
    const b = beatEvents[i];
    if (actorId && b.actorId !== actorId) continue;
    if (localSec >= b.startSec && localSec <= b.endSec) {
      if (!best || b.startSec >= best.startSec) {
        best = b;
      }
    }
  }
  return best;
}

export const EYE_DART_LEAD_FRAMES = 2;
export const EYE_DART_LEAD_SEC = EYE_DART_LEAD_FRAMES / 24;
export const BLINK_BEFORE_TURN_LEAD_SEC = 1 / 24;
export const RAPID_HEAD_TURN_DEG = 18;
export const BALLISTIC_EYE_DART_X_THRESHOLD = 0.18;
export const BALLISTIC_EYE_DART_Y_THRESHOLD = 0.14;

/**
 * Returns true if the supplied viseme or phoneme represents a bilabial plosive (`/P, B, M/`),
 * which triggers `1s` (`24 Hz`) stepped animation cadence so lip closure never skips a beat.
 */
export function isPlosivePhonemeOrViseme(viseme?: string, phoneme?: string): boolean {
  if (typeof phoneme === 'string' && /^\s*[pbm]/i.test(phoneme)) {
    return true;
  }
  if (typeof viseme === 'string') {
    const clean = viseme.trim().toUpperCase();
    if (clean === 'P' || clean === 'B' || clean === 'M' || clean === 'PBM' || clean === 'MBP') {
      return true;
    }
  }
  return false;
}

/**
 * Evaluates asymmetric `80/20` blink-before-turn choreography (`k_0 - 1` lead `1/24 s` before
 * head turn impulse, peaking `1.0` at `k_0`, and opening smoothly across `k_0 + 1 .. k_0 + 3`).
 */
export function evaluateBlinkBeforeTurnWeight(
  localSec: number,
  turnImpulseSec: number | null | undefined
): number {
  if (
    turnImpulseSec === null ||
    turnImpulseSec === undefined ||
    !Number.isFinite(turnImpulseSec) ||
    !Number.isFinite(localSec)
  ) {
    return 0;
  }
  const dt = localSec - turnImpulseSec;
  if (dt < -BLINK_BEFORE_TURN_LEAD_SEC - 1e-6 || dt > 3.5 / 24) {
    return 0;
  }
  if (dt < 0) {
    const uClose = clamp01((dt + BLINK_BEFORE_TURN_LEAD_SEC) / BLINK_BEFORE_TURN_LEAD_SEC);
    return 0.8 + 0.2 * uClose;
  }
  const uOpen = clamp01(dt / (3.5 / 24));
  return Math.pow(1 - uOpen, 1.35);
}

/**
 * Computes the `2/24 s` eye-dart lead timestamp (`eyeDart` leads `Head` turn by 2 frames @ 24fps).
 */
export function computeEyeDartLeadTime(tPoseSec: number, maxDurSec?: number): number {
  const safeT = Number.isFinite(tPoseSec) ? tPoseSec : 0;
  const lead = safeT + EYE_DART_LEAD_SEC;
  if (typeof maxDurSec === 'number' && Number.isFinite(maxDurSec) && maxDurSec > 0) {
    return clamp(lead, 0, maxDurSec);
  }
  return Math.max(0, lead);
}

function detectAdaptive1sTrigger(
  shot: FilmShot,
  tCamSec: number,
  adaptiveOpts?: Stepped24FpsAdaptiveOptions
): Stepped24FpsTriggerReason | null {
  if (adaptiveOpts) {
    if (isPlosivePhonemeOrViseme(adaptiveOpts.viseme, adaptiveOpts.phoneme)) {
      return 'plosive';
    }
    if (
      adaptiveOpts.eyeDartX !== undefined &&
      adaptiveOpts.prevEyeDartX !== undefined &&
      Math.abs(adaptiveOpts.eyeDartX - adaptiveOpts.prevEyeDartX) > BALLISTIC_EYE_DART_X_THRESHOLD
    ) {
      return 'eye_dart';
    }
    if (
      adaptiveOpts.eyeDartY !== undefined &&
      adaptiveOpts.prevEyeDartY !== undefined &&
      Math.abs(adaptiveOpts.eyeDartY - adaptiveOpts.prevEyeDartY) > BALLISTIC_EYE_DART_Y_THRESHOLD
    ) {
      return 'eye_dart';
    }
    if (
      adaptiveOpts.headYawDeg !== undefined &&
      adaptiveOpts.prevHeadYawDeg !== undefined &&
      Math.abs(adaptiveOpts.headYawDeg - adaptiveOpts.prevHeadYawDeg) > RAPID_HEAD_TURN_DEG
    ) {
      return 'head_turn';
    }
  }

  // Detect bilabial plosive transitions in voiceTrack (closed <-> open energy burst within 1/24 s)
  const frames = shot.voiceTrack?.frames;
  if (frames && frames.length >= 2) {
    for (let i = 1; i < frames.length; i++) {
      const prev = frames[i - 1];
      const curr = frames[i];
      if (Math.abs(curr.t - tCamSec) <= 1 / 24 + 1e-4) {
        const isClosedTransition =
          (prev.viseme === 'closed' && curr.viseme !== 'closed' && curr.energy > 0.14) ||
          (prev.viseme !== 'closed' && curr.viseme === 'closed' && prev.energy > 0.14);
        if (isClosedTransition) {
          return 'plosive';
        }
      }
    }
  }

  // Detect rapid head turns (> 18 deg within 1/24 s) in mocapTrack
  const samples = shot.mocapTrack?.samples;
  if (samples && samples.length >= 2) {
    let prevSample = samples[0];
    for (let i = 1; i < samples.length; i++) {
      const s = samples[i];
      if (s.t >= tCamSec - 1 / 24 && s.t <= tCamSec + 1 / 24) {
        const dDeg = Math.abs((s.headYawRad - prevSample.headYawRad) * (180 / Math.PI));
        if (dDeg > RAPID_HEAD_TURN_DEG) {
          return 'head_turn';
        }
      }
      prevSample = s;
    }
  }

  return null;
}

/**
 * Resolves shot/beat cadence (`8 | 12 | 24` fps), hit-stop & snap-hold time clamping,
 * collision-free cache key, step age, and the active 5-phase `TimingEnvelopeSample`.
 * Extends adaptive `1s` (`24 Hz`) / `2s` (`12 Hz`) triggers for lip-sync plosives (`/P,B,M/`),
 * ballistic eye darts (`|ΔeyeDartX| > 0.18 || |ΔeyeDartY| > 0.14`), and rapid head turns (`|Δψ_head| > 18°`).
 */
export function resolveShotCadenceAndTime(
  shot: FilmShot,
  localSec: number,
  actorId?: string,
  prevPoseTimeSec?: number,
  adaptiveOpts?: Stepped24FpsAdaptiveOptions
): TimingResolutionResult {
  const dur = Math.max(0.5, shot.durationSec);
  const tCamSec = clamp(localSec, 0, dur);
  const activeBeat = findActiveBeat(shot.beatEvents, tCamSec, actorId);
  const spec = activeBeat?.timingSpec;
  const snapHoldMode = spec?.snapHoldMode ?? shot.snapHoldMode;

  let envelope: TimingEnvelopeSample;
  let activeLayout: ResolvedEnvelopeLayout | null = null;

  if (activeBeat) {
    const envParams: FivePhaseEnvelopeParams = {
      localSec: tCamSec,
      startSec: activeBeat.startSec,
      endSec: activeBeat.endSec,
      action: spec?.action ?? 'impulse',
      curve: spec?.curve ?? 'ease-in-out',
      snapHoldMode,
      hitStopFrames: spec?.hitStopFrames,
      stillnessMask: spec?.stillnessMask,
      anticipationSec: spec?.anticipationSec,
      impulseSec: spec?.impulseSec,
      overshootSec: spec?.overshootSec,
      settleSec: spec?.settleSec,
      overshootRatio: spec?.overshootRatio,
      dampingZeta: spec?.dampingZeta,
    };
    activeLayout = resolveEnvelopeLayout(envParams);
    envelope = evaluateFivePhaseTimingEnvelope(envParams);
  } else {
    const stillnessMask =
      snapHoldMode === 'dead-freeze' ? 0 : clamp01(1);
    envelope = {
      u: 1,
      uLag: 1,
      squashDelta: 0,
      arcLift: 0,
      phase: 5,
      inHitStop: false,
      inSnapHold: false,
      stillnessMask,
      movingHoldTremorPx: 0,
    };
  }

  let steppedFps: 8 | 12 | 24;
  let triggerReason: Stepped24FpsTriggerReason = 'default';
  const adaptiveTrigger = detectAdaptive1sTrigger(shot, tCamSec, adaptiveOpts);

  switch (shot.timingMode) {
    case 'on3s-8fps':
      steppedFps = 8;
      break;
    case 'on2s-12fps':
      steppedFps = 12;
      break;
    case 'smooth-24fps':
      steppedFps = 24;
      triggerReason = adaptiveTrigger ?? 'action';
      break;
    case 'hybrid-12-24': {
      const fastShotAction =
        shot.action === 'run' ||
        shot.action === 'jump-joy' ||
        shot.action === 'surprise';
      const fastBeat =
        activeBeat !== null &&
        (spec?.steppedFps === 24 ||
          spec?.action === 'shock_take' ||
          envelope.phase === 2 ||
          envelope.phase === 3);
      if (fastShotAction) {
        steppedFps = 24;
        triggerReason = 'action';
      } else if (fastBeat) {
        steppedFps = 24;
        triggerReason = 'envelope';
      } else if (adaptiveTrigger !== null) {
        steppedFps = 24;
        triggerReason = adaptiveTrigger;
      } else {
        steppedFps = 12;
      }
      break;
    }
    case 'rhythm-auto': {
      const fastShotAction =
        shot.action === 'run' ||
        shot.action === 'jump-joy' ||
        shot.action === 'surprise';
      const fastBeat =
        spec?.action === 'shock_take' ||
        spec?.steppedFps === 24 ||
        (activeBeat !== null && (envelope.phase === 2 || envelope.phase === 3));
      if (fastShotAction) {
        steppedFps = 24;
        triggerReason = 'action';
      } else if (fastBeat) {
        steppedFps = 24;
        triggerReason = 'envelope';
      } else if (adaptiveTrigger !== null) {
        steppedFps = 24;
        triggerReason = adaptiveTrigger;
      } else if (
        envelope.stillnessMask === 0 ||
        spec?.steppedFps === 8 ||
        (activeBeat !== null && envelope.phase === 5) ||
        shot.action === 'idle-breathe'
      ) {
        steppedFps = 8;
      } else {
        steppedFps = 12;
      }
      break;
    }
    default:
      steppedFps = 12;
      break;
  }

  const cadenceIntervalIndex = Math.max(0, Math.floor(tCamSec * steppedFps + 1e-9));
  let tPoseSec = clamp(cadenceIntervalIndex / steppedFps, 0, dur);

  if (envelope.inHitStop && activeBeat && activeLayout) {
    const tHit = activeBeat.startSec + activeLayout.t2;
    tPoseSec = clamp(tHit, 0, dur);
  } else if (
    envelope.inSnapHold &&
    snapHoldMode === 'moving-hold' &&
    activeBeat &&
    activeLayout
  ) {
    const holdOffset =
      (spec?.action ?? 'impulse') === 'shock_take' &&
      tCamSec - activeBeat.startSec < activeLayout.t3HoldEnd + activeLayout.hitStopDur
        ? activeLayout.t3 + activeLayout.hitStopDur
        : activeLayout.t4 + activeLayout.hitStopDur;
    tPoseSec = clamp(activeBeat.startSec + holdOffset, 0, dur);
  } else if (envelope.inHitStop && prevPoseTimeSec !== undefined) {
    tPoseSec = clamp(prevPoseTimeSec, 0, dur);
  }

  const cacheKey = computeSteppedPoseCacheKey(cadenceIntervalIndex, tPoseSec);
  const stepAgeMs = Math.max(0, (tCamSec - tPoseSec) * 1000);
  const turnBlinkWeight = evaluateBlinkBeforeTurnWeight(
    tCamSec,
    adaptiveOpts?.turnImpulseSec ?? null
  );

  return {
    tPoseSec,
    tCamSec,
    steppedFps,
    cadenceIntervalIndex,
    cacheKey,
    inHitStop: envelope.inHitStop,
    inSnapHold: envelope.inSnapHold,
    stillnessMask: envelope.stillnessMask,
    movingHoldTremorPx: envelope.movingHoldTremorPx,
    stepAgeMs,
    activeBeat,
    envelope,
    isOn1s: steppedFps === 24,
    eyeDartLeadSec: EYE_DART_LEAD_SEC,
    turnBlinkWeight,
    triggerReason,
  };
}

export interface Stepped24FpsClockEvaluateInput {
  shot?: FilmShot;
  localSec: number;
  actorId?: string;
  prevPoseTimeSec?: number;
  viseme?: string;
  phoneme?: string;
  eyeDartX?: number;
  eyeDartY?: number;
  headYawDeg?: number;
  turnImpulseSec?: number | null;
  inBurstOrEnvelope?: boolean;
}

export interface Stepped24FpsClockEvaluateResult extends TimingResolutionResult {
  isOn1s: boolean;
  eyeDartLeadSec: number;
  turnBlinkWeight: number;
  triggerReason: Stepped24FpsTriggerReason;
  stepped24CacheKey: number;
}

/**
 * Stateful/deterministic hybrid `1s` (`24 Hz`) / `2s` (`12 Hz`) stepped pose clock
 * supporting plosive (`/P,B,M/`), ballistic eye-dart (`|ΔeyeDartX| > 0.18 || |ΔeyeDartY| > 0.14`),
 * and rapid head-turn (`|Δψ_head| > 18°`) triggers, plus `2/24 s` eye-dart lead and
 * `1/24 s` asymmetric `80/20` blink-before-turn choreography.
 */
export class Stepped24FpsClock {
  private prevEyeDartX = 0;
  private prevEyeDartY = 0;
  private prevHeadYawDeg = 0;
  private lastTurnImpulseSec: number | null = null;
  private initialized = false;

  public reset(): void {
    this.prevEyeDartX = 0;
    this.prevEyeDartY = 0;
    this.prevHeadYawDeg = 0;
    this.lastTurnImpulseSec = null;
    this.initialized = false;
  }

  public evaluate(input: Stepped24FpsClockEvaluateInput): Stepped24FpsClockEvaluateResult {
    const eyeX = Number.isFinite(input.eyeDartX) ? (input.eyeDartX as number) : 0;
    const eyeY = Number.isFinite(input.eyeDartY) ? (input.eyeDartY as number) : 0;
    const yawDeg = Number.isFinite(input.headYawDeg) ? (input.headYawDeg as number) : 0;

    const adaptiveOpts: Stepped24FpsAdaptiveOptions = {
      viseme: input.viseme,
      phoneme: input.phoneme,
      eyeDartX: eyeX,
      prevEyeDartX: this.initialized ? this.prevEyeDartX : eyeX,
      eyeDartY: eyeY,
      prevEyeDartY: this.initialized ? this.prevEyeDartY : eyeY,
      headYawDeg: yawDeg,
      prevHeadYawDeg: this.initialized ? this.prevHeadYawDeg : yawDeg,
      turnImpulseSec: input.turnImpulseSec ?? this.lastTurnImpulseSec,
    };

    if (
      this.initialized &&
      input.turnImpulseSec === undefined &&
      Math.abs(yawDeg - this.prevHeadYawDeg) > RAPID_HEAD_TURN_DEG
    ) {
      this.lastTurnImpulseSec = Math.round(input.localSec * 24) / 24;
      adaptiveOpts.turnImpulseSec = this.lastTurnImpulseSec;
    }

    this.prevEyeDartX = eyeX;
    this.prevEyeDartY = eyeY;
    this.prevHeadYawDeg = yawDeg;
    this.initialized = true;

    if (input.shot) {
      const res = resolveShotCadenceAndTime(
        input.shot,
        input.localSec,
        input.actorId,
        input.prevPoseTimeSec,
        adaptiveOpts
      );
      const isOn1s = res.steppedFps === 24 || Boolean(input.inBurstOrEnvelope);
      const effFps: 8 | 12 | 24 = isOn1s ? 24 : res.steppedFps;
      const cadenceIdx = isOn1s
        ? Math.max(0, Math.floor(res.tCamSec * 24 + 1e-9))
        : res.cadenceIntervalIndex;
      const tPose = isOn1s ? clamp(cadenceIdx / 24, 0, Math.max(0.5, input.shot.durationSec)) : res.tPoseSec;
      const stepped24CacheKey = (isOn1s ? 24 : 12) * 65536 + Math.round(tPose * 2400);
      return {
        ...res,
        steppedFps: effFps,
        tPoseSec: tPose,
        cadenceIntervalIndex: cadenceIdx,
        isOn1s,
        eyeDartLeadSec: res.eyeDartLeadSec ?? EYE_DART_LEAD_SEC,
        turnBlinkWeight: res.turnBlinkWeight ?? 0,
        triggerReason: res.triggerReason ?? (isOn1s ? 'envelope' : 'default'),
        stepped24CacheKey,
      };
    }

    // Standalone clock evaluation (when no FilmShot is supplied)
    const tCamSec = Math.max(0, Number.isFinite(input.localSec) ? input.localSec : 0);
    let triggerReason: Stepped24FpsTriggerReason = 'default';
    if (isPlosivePhonemeOrViseme(adaptiveOpts.viseme, adaptiveOpts.phoneme)) {
      triggerReason = 'plosive';
    } else if (
      Math.abs(eyeX - (adaptiveOpts.prevEyeDartX ?? eyeX)) > BALLISTIC_EYE_DART_X_THRESHOLD ||
      Math.abs(eyeY - (adaptiveOpts.prevEyeDartY ?? eyeY)) > BALLISTIC_EYE_DART_Y_THRESHOLD
    ) {
      triggerReason = 'eye_dart';
    } else if (
      Math.abs(yawDeg - (adaptiveOpts.prevHeadYawDeg ?? yawDeg)) > RAPID_HEAD_TURN_DEG
    ) {
      triggerReason = 'head_turn';
    } else if (input.inBurstOrEnvelope) {
      triggerReason = 'envelope';
    }

    const isOn1s = triggerReason !== 'default';
    const steppedFps: 8 | 12 | 24 = isOn1s ? 24 : 12;
    const cadenceIntervalIndex = Math.max(0, Math.floor(tCamSec * steppedFps + 1e-9));
    const tPoseSec = cadenceIntervalIndex / steppedFps;
    const cacheKey = computeSteppedPoseCacheKey(cadenceIntervalIndex, tPoseSec);
    const stepped24CacheKey = (isOn1s ? 24 : 12) * 65536 + Math.round(tPoseSec * 2400);
    const turnBlinkWeight = evaluateBlinkBeforeTurnWeight(tCamSec, adaptiveOpts.turnImpulseSec);

    return {
      tPoseSec,
      tCamSec,
      steppedFps,
      cadenceIntervalIndex,
      cacheKey,
      inHitStop: false,
      inSnapHold: false,
      stillnessMask: 1,
      movingHoldTremorPx: 0,
      stepAgeMs: Math.max(0, (tCamSec - tPoseSec) * 1000),
      activeBeat: null,
      envelope: {
        u: 1,
        uLag: 1,
        squashDelta: 0,
        arcLift: 0,
        phase: 5,
        inHitStop: false,
        inSnapHold: false,
        stillnessMask: 1,
        movingHoldTremorPx: 0,
      },
      isOn1s,
      eyeDartLeadSec: EYE_DART_LEAD_SEC,
      turnBlinkWeight,
      triggerReason,
      stepped24CacheKey,
    };
  }
}

function stepSecondOrderChannel(
  idx: number,
  targetPos: number,
  omega: number,
  zeta: number,
  dt: number
): number {
  const posIdx = idx * 2;
  const velIdx = posIdx + 1;
  const pos = _overlapStatePool[posIdx];
  const vel = _overlapStatePool[velIdx];
  const acc = omega * omega * (targetPos - pos) - 2 * zeta * omega * vel;
  const nextVel = vel + acc * dt;
  const nextPos = pos + nextVel * dt;
  _overlapStatePool[posIdx] = nextPos;
  _overlapStatePool[velIdx] = nextVel;
  return nextPos;
}

/**
 * 5-level spring-damper overlap cascade (`lumbar/chest -> neck/head -> clavicle -> upper arm -> wrist`)
 * using a fixed 27-step (0.45s @ 60 Hz) deterministic warmup ending at `tPoseSec` (0 B/frame pool,
 * bit-identical on random scrub and cloud scene-split workers).
 */
export function evaluateOverlapChainScrubDeterministic(
  samplePoseAt: (tSec: number) => {
    bodyLeanRad: number;
    verticalLiftNorm: number;
    leftArmSwing: number;
    rightArmSwing: number;
    velocity: number;
    stillnessMask: number;
  },
  tPoseSec: number,
  stiffnessScale = 1,
  out?: OverlapCascadeOutput
): OverlapCascadeOutput {
  const stiffMul = Math.sqrt(clamp(stiffnessScale, 0.25, 4));
  const tStart = tPoseSec - OVERLAP_WARMUP_SPAN_SEC;
  const s0 = samplePoseAt(Math.max(0, tStart));

  const initMask = clamp01(s0.stillnessMask);
  const initChest = -s0.bodyLeanRad * 0.25 * initMask;
  const initHeadTilt = s0.bodyLeanRad * 0.12 * initMask;
  _overlapStatePool.fill(0);
  _overlapStatePool[0] = initChest;
  _overlapStatePool[2] = initHeadTilt;

  let prevLean = s0.bodyLeanRad;
  let prevLift = s0.verticalLiftNorm;
  let prevArmL = s0.leftArmSwing;
  let prevArmR = s0.rightArmSwing;

  const dt = OVERLAP_WARMUP_DT_SEC;
  let finalMask = initMask;

  for (let step = 1; step <= OVERLAP_WARMUP_STEPS; step++) {
    const tSample = Math.max(0, tStart + step * dt);
    const s = samplePoseAt(tSample);
    const mask = clamp01(s.stillnessMask);
    finalMask = mask;

    const dLeanDt = (s.bodyLeanRad - prevLean) / dt;
    const dLiftDt = (s.verticalLiftNorm - prevLift) / dt;
    const dArmLDt = (s.leftArmSwing - prevArmL) / dt;
    const dArmRDt = (s.rightArmSwing - prevArmR) / dt;

    prevLean = s.bodyLeanRad;
    prevLift = s.verticalLiftNorm;
    prevArmL = s.leftArmSwing;
    prevArmR = s.rightArmSwing;

    // Level 1: Lumbar / Chest counter-rotation
    const chestTarget = (-s.bodyLeanRad * 0.25 - dLeanDt * 0.04) * mask;
    const chestPos = stepSecondOrderChannel(0, chestTarget, 16 * stiffMul, 0.72, dt);

    // Level 2: Neck / Head tilt & vertical drag lag
    const headTiltTarget = (chestPos * 0.45 - dLeanDt * 0.025) * mask;
    stepSecondOrderChannel(1, headTiltTarget, 18 * stiffMul, 0.68, dt);

    const headLagYTarget = clamp(-dLiftDt * 0.018, -0.04, 0.04) * mask;
    stepSecondOrderChannel(2, headLagYTarget, 17 * stiffMul, 0.65, dt);

    // Level 3: Clavicle / Shoulder shrug
    const baseShrug = clamp(-dLiftDt * 0.035, -0.06, 0.06);
    const shrugLTarget = (baseShrug + dArmLDt * 0.014) * mask;
    const shrugRTarget = (baseShrug + dArmRDt * 0.014) * mask;
    stepSecondOrderChannel(3, shrugLTarget, 20 * stiffMul, 0.75, dt);
    stepSecondOrderChannel(4, shrugRTarget, 20 * stiffMul, 0.75, dt);

    // Level 4: Upper Arm / Forearm follow-through lag
    const armLLagTarget = clamp(-dArmLDt * 0.055 - dLeanDt * 0.03, -0.45, 0.45) * mask;
    const armRLagTarget = clamp(-dArmRDt * 0.055 - dLeanDt * 0.03, -0.45, 0.45) * mask;
    const armLLag = stepSecondOrderChannel(5, armLLagTarget, 15 * stiffMul, 0.64, dt);
    const armRLag = stepSecondOrderChannel(6, armRLagTarget, 15 * stiffMul, 0.64, dt);

    // Level 5: Wrist / Hand whip lag driven by Level 4 + arm velocity
    const wristLLagTarget = clamp(armLLag * 0.65 - dArmLDt * 0.03, -0.55, 0.55) * mask;
    const wristRLagTarget = clamp(armRLag * 0.65 - dArmRDt * 0.03, -0.55, 0.55) * mask;
    stepSecondOrderChannel(7, wristLLagTarget, 22 * stiffMul, 0.58, dt);
    stepSecondOrderChannel(8, wristRLagTarget, 22 * stiffMul, 0.58, dt);
  }

  const targetOut: OverlapCascadeOutput = out ?? {
    chestCounterRad: 0,
    headTiltRad: 0,
    headLagY: 0,
    shoulderShrugL: 0,
    shoulderShrugR: 0,
    leftArmLag: 0,
    rightArmLag: 0,
    leftWristLag: 0,
    rightWristLag: 0,
  };

  targetOut.chestCounterRad = _overlapStatePool[0] * finalMask;
  targetOut.headTiltRad = _overlapStatePool[2] * finalMask;
  targetOut.headLagY = _overlapStatePool[4] * finalMask;
  targetOut.shoulderShrugL = _overlapStatePool[6] * finalMask;
  targetOut.shoulderShrugR = _overlapStatePool[8] * finalMask;
  targetOut.leftArmLag = _overlapStatePool[10] * finalMask;
  targetOut.rightArmLag = _overlapStatePool[12] * finalMask;
  targetOut.leftWristLag = _overlapStatePool[14] * finalMask;
  targetOut.rightWristLag = _overlapStatePool[16] * finalMask;

  return targetOut;
}

/**
 * Quadruped 4-beat / 2-beat / asymmetric-gallop stride cycle evaluator (LM-05).
 */
export function evaluateQuadrupedBeatCycle(
  gait: 'walk' | 'trot' | 'gallop',
  cumDist: number,
  strideSpanNorm: number
): QuadrupedBeatPhases {
  const span = Math.max(1e-4, strideSpanNorm);
  if (gait === 'trot') {
    const lCycle = 2 * span;
    const cycle = wrap01(cumDist / lCycle);
    return {
      cycle,
      fl: wrap01(cycle),
      br: wrap01(cycle),
      fr: wrap01(cycle - 0.5),
      bl: wrap01(cycle - 0.5),
      airborneSuspension: false,
    };
  }
  if (gait === 'gallop') {
    const lCycle = 4 * span;
    const cycle = wrap01(cumDist / lCycle);
    return {
      cycle,
      bl: wrap01(cycle),
      br: wrap01(cycle - 0.14),
      fl: wrap01(cycle - 0.46),
      fr: wrap01(cycle - 0.6),
      airborneSuspension: cycle >= 0.72 && cycle < 0.96,
    };
  }
  // 'walk': 4-beat lateral sequence (FL=0.00, BR=0.25, FR=0.50, BL=0.75)
  const lCycle = 4 * span;
  const cycle = wrap01(cumDist / lCycle);
  return {
    cycle,
    fl: wrap01(cycle),
    br: wrap01(cycle - 0.25),
    fr: wrap01(cycle - 0.5),
    bl: wrap01(cycle - 0.75),
    airborneSuspension: false,
  };
}

/**
 * Blends cross-shot pose continuity in place using quintic smoothstep and `unwrapAngleNear`
 * for angular channels, eliminating synthetic T-pose snaps at shot/scene entry (Upgrade 2).
 */
export function blendCrossShotContinuityInPlace<
  T extends {
    hipLiftY: number;
    squashY: number;
    squashX: number;
    torsoLeanRad: number;
    chestCounterRad: number;
    headTiltRad: number;
    headTurnX: number;
    leftArmAngle: number;
    rightArmAngle: number;
    leftLegStride: number;
    rightLegStride: number;
    leftFootLift: number;
    rightFootLift: number;
    viewYawRad?: number;
  },
>(
  currPose: T,
  prevPose: Partial<ArticulatedPoseSnapshot> | null | undefined,
  tPoseSec: number,
  blendDurSec = 0.18
): T {
  if (!prevPose || blendDurSec <= 1e-6 || tPoseSec < 0 || tPoseSec >= blendDurSec) {
    return currPose;
  }

  const w = quinticSmoothstep(tPoseSec / blendDurSec);

  if (prevPose.hipLiftY !== undefined) {
    currPose.hipLiftY = lerp(prevPose.hipLiftY, currPose.hipLiftY, w);
  }
  if (prevPose.squashY !== undefined) {
    currPose.squashY = lerp(prevPose.squashY, currPose.squashY, w);
  }
  if (prevPose.squashX !== undefined) {
    currPose.squashX = lerp(prevPose.squashX, currPose.squashX, w);
  }
  if (prevPose.headTurnX !== undefined) {
    currPose.headTurnX = lerp(prevPose.headTurnX, currPose.headTurnX, w);
  }
  if (prevPose.leftLegStride !== undefined) {
    currPose.leftLegStride = lerp(prevPose.leftLegStride, currPose.leftLegStride, w);
  }
  if (prevPose.rightLegStride !== undefined) {
    currPose.rightLegStride = lerp(prevPose.rightLegStride, currPose.rightLegStride, w);
  }
  if (prevPose.leftFootLift !== undefined) {
    currPose.leftFootLift = lerp(prevPose.leftFootLift, currPose.leftFootLift, w);
  }
  if (prevPose.rightFootLift !== undefined) {
    currPose.rightFootLift = lerp(prevPose.rightFootLift, currPose.rightFootLift, w);
  }

  if (prevPose.torsoLeanRad !== undefined) {
    currPose.torsoLeanRad = lerp(
      prevPose.torsoLeanRad,
      unwrapAngleNear(currPose.torsoLeanRad, prevPose.torsoLeanRad),
      w
    );
  }
  if (prevPose.chestCounterRad !== undefined) {
    currPose.chestCounterRad = lerp(
      prevPose.chestCounterRad,
      unwrapAngleNear(currPose.chestCounterRad, prevPose.chestCounterRad),
      w
    );
  }
  if (prevPose.headTiltRad !== undefined) {
    currPose.headTiltRad = lerp(
      prevPose.headTiltRad,
      unwrapAngleNear(currPose.headTiltRad, prevPose.headTiltRad),
      w
    );
  }
  if (prevPose.leftArmAngle !== undefined) {
    currPose.leftArmAngle = lerp(
      prevPose.leftArmAngle,
      unwrapAngleNear(currPose.leftArmAngle, prevPose.leftArmAngle),
      w
    );
  }
  if (prevPose.rightArmAngle !== undefined) {
    currPose.rightArmAngle = lerp(
      prevPose.rightArmAngle,
      unwrapAngleNear(currPose.rightArmAngle, prevPose.rightArmAngle),
      w
    );
  }
  if (currPose.viewYawRad !== undefined && prevPose.viewYawRad !== undefined) {
    currPose.viewYawRad = lerp(
      prevPose.viewYawRad,
      unwrapAngleNear(currPose.viewYawRad, prevPose.viewYawRad),
      w
    );
  }

  return currPose;
}

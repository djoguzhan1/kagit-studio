import type {
  FilmCameraTrack,
  FilmTransitionKind,
  ShotFraming,
  ShotGrammarId,
} from '../types/film';

// ---------------------------------------------------------------------------
// 1. All 12 Cinema Camera Modes (ShotGrammarId)
// ---------------------------------------------------------------------------

export interface CinemaCameraModeSpec {
  readonly id: ShotGrammarId;
  readonly baseZoom: number;
  readonly targetOffsetX: number;
  readonly targetOffsetY: number;
  readonly dutchTiltDeg: number;
  readonly focalLengthMm: number;
  readonly apertureFStop: number;
  readonly dofStrength: number;
  readonly handheldAmpPx: number;
  readonly parallaxGain: number;
  readonly springStiffness: number;
  readonly springDamping: number;
  readonly leadGain: number;
}

export const CINEMA_CAMERA_MODE_IDS: readonly ShotGrammarId[] = [
  'ews',
  'ws',
  'ms',
  'mcu',
  'cu',
  'ecu',
  'ots',
  'two-shot',
  'pov',
  'high-angle',
  'low-angle',
  'dutch-tilt',
] as const;

export const CINEMA_CAMERA_MODES: Readonly<Record<ShotGrammarId, CinemaCameraModeSpec>> = {
  ews: {
    id: 'ews',
    baseZoom: 0.72,
    targetOffsetX: 0,
    targetOffsetY: -0.04,
    dutchTiltDeg: 0,
    focalLengthMm: 18,
    apertureFStop: 8.0,
    dofStrength: 0.12,
    handheldAmpPx: 0.6,
    parallaxGain: 1.35,
    springStiffness: 24,
    springDamping: 1.0,
    leadGain: 0.12,
  },
  ws: {
    id: 'ws',
    baseZoom: 0.92,
    targetOffsetX: 0,
    targetOffsetY: -0.02,
    dutchTiltDeg: 0,
    focalLengthMm: 24,
    apertureFStop: 5.6,
    dofStrength: 0.2,
    handheldAmpPx: 1.0,
    parallaxGain: 1.2,
    springStiffness: 30,
    springDamping: 1.0,
    leadGain: 0.18,
  },
  ms: {
    id: 'ms',
    baseZoom: 1.25,
    targetOffsetX: 0,
    targetOffsetY: -0.05,
    dutchTiltDeg: 0,
    focalLengthMm: 35,
    apertureFStop: 4.0,
    dofStrength: 0.36,
    handheldAmpPx: 1.4,
    parallaxGain: 1.0,
    springStiffness: 38,
    springDamping: 1.0,
    leadGain: 0.24,
  },
  mcu: {
    id: 'mcu',
    baseZoom: 1.65,
    targetOffsetX: 0,
    targetOffsetY: -0.1,
    dutchTiltDeg: 0,
    focalLengthMm: 50,
    apertureFStop: 2.8,
    dofStrength: 0.54,
    handheldAmpPx: 1.8,
    parallaxGain: 0.9,
    springStiffness: 44,
    springDamping: 1.0,
    leadGain: 0.28,
  },
  cu: {
    id: 'cu',
    baseZoom: 2.2,
    targetOffsetX: 0,
    targetOffsetY: -0.15,
    dutchTiltDeg: 0,
    focalLengthMm: 85,
    apertureFStop: 2.0,
    dofStrength: 0.74,
    handheldAmpPx: 2.1,
    parallaxGain: 0.78,
    springStiffness: 52,
    springDamping: 1.0,
    leadGain: 0.3,
  },
  ecu: {
    id: 'ecu',
    baseZoom: 3.1,
    targetOffsetX: 0,
    targetOffsetY: -0.18,
    dutchTiltDeg: 0,
    focalLengthMm: 135,
    apertureFStop: 1.4,
    dofStrength: 0.92,
    handheldAmpPx: 1.6,
    parallaxGain: 0.65,
    springStiffness: 60,
    springDamping: 1.0,
    leadGain: 0.22,
  },
  ots: {
    id: 'ots',
    baseZoom: 1.55,
    targetOffsetX: 0.08,
    targetOffsetY: -0.08,
    dutchTiltDeg: 0,
    focalLengthMm: 50,
    apertureFStop: 2.4,
    dofStrength: 0.64,
    handheldAmpPx: 1.7,
    parallaxGain: 1.15,
    springStiffness: 40,
    springDamping: 1.0,
    leadGain: 0.2,
  },
  'two-shot': {
    id: 'two-shot',
    baseZoom: 1.12,
    targetOffsetX: 0,
    targetOffsetY: -0.04,
    dutchTiltDeg: 0,
    focalLengthMm: 35,
    apertureFStop: 4.0,
    dofStrength: 0.34,
    handheldAmpPx: 1.3,
    parallaxGain: 1.05,
    springStiffness: 32,
    springDamping: 1.0,
    leadGain: 0.16,
  },
  pov: {
    id: 'pov',
    baseZoom: 1.35,
    targetOffsetX: 0,
    targetOffsetY: -0.06,
    dutchTiltDeg: 0,
    focalLengthMm: 28,
    apertureFStop: 2.8,
    dofStrength: 0.45,
    handheldAmpPx: 3.6,
    parallaxGain: 1.25,
    springStiffness: 56,
    springDamping: 0.96,
    leadGain: 0.36,
  },
  'high-angle': {
    id: 'high-angle',
    baseZoom: 1.15,
    targetOffsetX: 0,
    targetOffsetY: 0.1,
    dutchTiltDeg: 0,
    focalLengthMm: 28,
    apertureFStop: 4.5,
    dofStrength: 0.3,
    handheldAmpPx: 1.1,
    parallaxGain: 1.18,
    springStiffness: 34,
    springDamping: 1.0,
    leadGain: 0.2,
  },
  'low-angle': {
    id: 'low-angle',
    baseZoom: 1.32,
    targetOffsetX: 0,
    targetOffsetY: -0.12,
    dutchTiltDeg: 0,
    focalLengthMm: 24,
    apertureFStop: 3.5,
    dofStrength: 0.42,
    handheldAmpPx: 1.5,
    parallaxGain: 1.28,
    springStiffness: 38,
    springDamping: 1.0,
    leadGain: 0.24,
  },
  'dutch-tilt': {
    id: 'dutch-tilt',
    baseZoom: 1.4,
    targetOffsetX: 0.02,
    targetOffsetY: -0.06,
    dutchTiltDeg: 11.5,
    focalLengthMm: 32,
    apertureFStop: 2.8,
    dofStrength: 0.48,
    handheldAmpPx: 2.4,
    parallaxGain: 1.15,
    springStiffness: 46,
    springDamping: 0.98,
    leadGain: 0.28,
  },
};

export function mapFramingToShotGrammar(framing: ShotFraming | undefined): ShotGrammarId {
  switch (framing) {
    case 'wide':
      return 'ws';
    case 'closeup':
      return 'cu';
    case 'low-angle':
      return 'low-angle';
    case 'medium':
    default:
      return 'ms';
  }
}

export function getCinemaCameraModeSpec(mode: ShotGrammarId | undefined): CinemaCameraModeSpec {
  if (mode && Object.prototype.hasOwnProperty.call(CINEMA_CAMERA_MODES, mode)) {
    return CINEMA_CAMERA_MODES[mode];
  }
  return CINEMA_CAMERA_MODES.ms;
}

// ---------------------------------------------------------------------------
// Numeric Safety Helpers
// ---------------------------------------------------------------------------

export const MIN_CAMERA_ZOOM = 0.5;
export const MAX_CAMERA_ZOOM = 4.5;
export const MIN_CAMERA_TILT_DEG = -28;
export const MAX_CAMERA_TILT_DEG = 28;
export const MIN_CAMERA_PAN = -1.25;
export const MAX_CAMERA_PAN = 1.25;
export const MIN_FOCUS_DIST = 0.25;
export const MAX_FOCUS_DIST = 40.0;

function safeFinite(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function clamp(value: number, min: number, max: number): number {
  const v = safeFinite(value, min);
  if (v < min) return min;
  if (v > max) return max;
  return v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep01(t: number): number {
  const u = clamp(t, 0, 1);
  return u * u * (3 - 2 * u);
}

function easeInOutCubic(t: number): number {
  const u = clamp(t, 0, 1);
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
}

/**
 * Exact analytical integration for a 1D damped harmonic spring.
 * Unconditionally stable for all dt >= 0 (including extreme dt values).
 */
function stepAnalyticalSpring(
  current: number,
  velocity: number,
  target: number,
  stiffness: number,
  dampingRatio: number,
  dt: number
): [number, number] {
  const x0 = safeFinite(current, target);
  const v0 = safeFinite(velocity, 0);
  const tgt = safeFinite(target, 0);
  const dtSafe = clamp(dt, 0, 10);

  if (dtSafe <= 0) {
    return [x0, v0];
  }

  const omega = Math.sqrt(clamp(stiffness, 1, 400));
  const zeta = clamp(dampingRatio, 0.5, 2.0);
  const d0 = x0 - tgt;

  // Critically damped (default cinema rig behavior)
  if (Math.abs(zeta - 1.0) < 1e-4) {
    const exp = Math.exp(-omega * dtSafe);
    const c1 = d0;
    const c2 = v0 + omega * d0;
    const dNext = (c1 + c2 * dtSafe) * exp;
    const vNext = (c2 - omega * (c1 + c2 * dtSafe)) * exp;
    return [safeFinite(tgt + dNext, tgt), safeFinite(vNext, 0)];
  }

  // Slightly underdamped
  if (zeta < 1.0) {
    const omegaD = omega * Math.sqrt(1 - zeta * zeta);
    const exp = Math.exp(-zeta * omega * dtSafe);
    const cos = Math.cos(omegaD * dtSafe);
    const sin = Math.sin(omegaD * dtSafe);
    const c1 = d0;
    const c2 = (v0 + zeta * omega * d0) / omegaD;
    const dNext = exp * (c1 * cos + c2 * sin);
    const vNext =
      exp *
      ((c2 * omegaD - zeta * omega * c1) * cos -
        (c1 * omegaD + zeta * omega * c2) * sin);
    return [safeFinite(tgt + dNext, tgt), safeFinite(vNext, 0)];
  }

  // Overdamped
  const root = omega * Math.sqrt(zeta * zeta - 1);
  const r1 = -zeta * omega + root;
  const r2 = -zeta * omega - root;
  const c2 = (v0 - r1 * d0) / (r2 - r1);
  const c1 = d0 - c2;
  const e1 = Math.exp(r1 * dtSafe);
  const e2 = Math.exp(r2 * dtSafe);
  const dNext = c1 * e1 + c2 * e2;
  const vNext = c1 * r1 * e1 + c2 * r2 * e2;
  return [safeFinite(tgt + dNext, tgt), safeFinite(vNext, 0)];
}

function applyDeadzone(current: number, target: number, halfExtent: number): number {
  const dz = Math.max(0, safeFinite(halfExtent, 0));
  const delta = target - current;
  if (Math.abs(delta) <= dz) {
    return current;
  }
  return delta > 0 ? target - dz : target + dz;
}

// ---------------------------------------------------------------------------
// 2. Critically-Damped Cinema Camera Physics
// ---------------------------------------------------------------------------

export interface CinemaCameraTargetActor {
  readonly x: number;
  readonly y: number;
  readonly vx?: number;
  readonly vy?: number;
  readonly depth?: number;
  readonly weight?: number;
}

export interface CinemaCameraStepInput {
  readonly mode?: ShotGrammarId;
  readonly framing?: ShotFraming;
  readonly track?: FilmCameraTrack;
  readonly shotProgress?: number;
  readonly targets?: readonly CinemaCameraTargetActor[];
  readonly targetX?: number;
  readonly targetY?: number;
  readonly targetVx?: number;
  readonly targetVy?: number;
  readonly targetZoom?: number;
  readonly targetTiltDeg?: number;
  readonly targetFocusDist?: number;
  readonly deadzoneX?: number;
  readonly deadzoneY?: number;
  readonly handheldGain?: number;
  readonly traumaImpulse?: number;
  readonly traumaDecayPerSec?: number;
  readonly subjectDepth?: number;
  readonly apertureFStop?: number;
  readonly dofStrength?: number;
  readonly seed?: number;
  readonly viewportWidthPx?: number;
}

export interface CinemaCameraRigState {
  readonly mode: ShotGrammarId;
  /** Critically-damped normalized pan X */
  readonly x: number;
  /** Critically-damped normalized pan Y */
  readonly y: number;
  /** Critically-damped zoom factor in [0.5, 4.5] */
  readonly zoom: number;
  /** Critically-damped camera roll / Dutch tilt in [-28, 28] degrees */
  readonly tiltDeg: number;
  /** Critically-damped rack-focus distance (meters-equivalent) */
  readonly focusDist: number;
  readonly vx: number;
  readonly vy: number;
  readonly vZoom: number;
  readonly vTiltDeg: number;
  readonly vFocusDist: number;
  readonly timeSec: number;
  /** Normalized trauma scalar in [0, 1]; shake scales with trauma^2 */
  readonly trauma: number;
  /** Trauma-squared horizontal shake offset in px */
  readonly shakeX: number;
  /** Trauma-squared vertical shake offset in px */
  readonly shakeY: number;
  /** Trauma-squared rotational shake in degrees */
  readonly shakeRotDeg: number;
  /** Deterministic handheld micro-drift horizontal offset in px */
  readonly handheldX: number;
  /** Deterministic handheld micro-drift vertical offset in px */
  readonly handheldY: number;
  /** Deterministic handheld micro-drift roll in degrees */
  readonly handheldRotDeg: number;
  /** Rack-focus Depth-of-Field blur radius in px */
  readonly dofBlurPx: number;
  readonly dofStrength: number;
  readonly focalLengthMm: number;
  readonly apertureFStop: number;
  readonly parallaxGain: number;
  /** Final composed normalized pan X (x + shake + handheld) */
  readonly renderX: number;
  /** Final composed normalized pan Y (y + shake + handheld) */
  readonly renderY: number;
  /** Final composed clamped zoom in [0.5, 4.5] */
  readonly renderZoom: number;
  /** Final composed clamped tilt in [-28, 28] degrees */
  readonly renderTiltDeg: number;
}

export interface CreateCinemaCameraStateOptions {
  readonly mode?: ShotGrammarId;
  readonly framing?: ShotFraming;
  readonly track?: FilmCameraTrack;
  readonly x?: number;
  readonly y?: number;
  readonly zoom?: number;
  readonly tiltDeg?: number;
  readonly focusDist?: number;
  readonly trauma?: number;
  readonly timeSec?: number;
}

function resolveMode(mode?: ShotGrammarId, framing?: ShotFraming): ShotGrammarId {
  if (mode && Object.prototype.hasOwnProperty.call(CINEMA_CAMERA_MODES, mode)) {
    return mode;
  }
  return mapFramingToShotGrammar(framing);
}

function computeDofBlurPx(
  focusDist: number,
  subjectDepth: number,
  focalLengthMm: number,
  apertureFStop: number,
  dofStrength: number,
  zoom: number
): number {
  const f = clamp(focalLengthMm, 12, 200);
  const n = clamp(apertureFStop, 1.2, 22);
  const df = clamp(focusDist, MIN_FOCUS_DIST, MAX_FOCUS_DIST);
  const ds = clamp(subjectDepth, MIN_FOCUS_DIST, MAX_FOCUS_DIST);
  const strength = clamp(dofStrength, 0, 1);
  const z = clamp(zoom, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);

  const opticalGain = (f / 50) * (2.8 / n);
  const focusError = Math.abs(ds - df) / Math.max(0.5, ds * df);
  const rackBlur = focusError * opticalGain * 14.0;
  const ambientBokeh = strength * opticalGain * (0.65 + 0.35 * z) * 3.8;
  return clamp(rackBlur + ambientBokeh, 0, 32);
}

function computeHarmonicShake(
  trauma: number,
  timeSec: number,
  seed: number
): { shakeX: number; shakeY: number; shakeRotDeg: number } {
  const t = clamp(trauma, 0, 1);
  const mag = t * t;
  if (mag <= 1e-6) {
    return { shakeX: 0, shakeY: 0, shakeRotDeg: 0 };
  }
  const s = safeFinite(seed, 0) * 1.6180339;
  const tau = safeFinite(timeSec, 0);

  const nx =
    Math.sin(tau * 37.3 + s) * 0.58 +
    Math.cos(tau * 61.7 + s * 1.7) * 0.28 +
    Math.sin(tau * 103.1 + s * 0.6) * 0.14;
  const ny =
    Math.cos(tau * 41.9 + s * 1.3) * 0.58 +
    Math.sin(tau * 67.3 + s * 2.1) * 0.28 +
    Math.cos(tau * 97.7 + s * 0.9) * 0.14;
  const nr =
    Math.sin(tau * 29.1 + s * 2.4) * 0.65 +
    Math.cos(tau * 53.3 + s * 1.1) * 0.35;

  return {
    shakeX: safeFinite(nx * mag * 26.0, 0),
    shakeY: safeFinite(ny * mag * 22.0, 0),
    shakeRotDeg: safeFinite(nr * mag * 5.5, 0),
  };
}

function computeHandheldDrift(
  ampPx: number,
  handheldGain: number,
  timeSec: number,
  seed: number
): { handheldX: number; handheldY: number; handheldRotDeg: number } {
  const amp = clamp(ampPx, 0, 24) * clamp(handheldGain, 0, 3);
  if (amp <= 1e-6) {
    return { handheldX: 0, handheldY: 0, handheldRotDeg: 0 };
  }
  const s = safeFinite(seed, 0) * 2.317;
  const tau = safeFinite(timeSec, 0);

  const hx =
    Math.sin(tau * 1.37 + s) * 0.55 +
    Math.cos(tau * 2.93 + s * 1.4) * 0.3 +
    Math.sin(tau * 5.41 + s * 0.7) * 0.15;
  const hy =
    Math.cos(tau * 1.13 + s * 1.9) * 0.55 +
    Math.sin(tau * 2.61 + s * 0.8) * 0.3 +
    Math.cos(tau * 4.87 + s * 1.2) * 0.15;
  const hr =
    Math.sin(tau * 0.89 + s * 1.1) * 0.65 +
    Math.cos(tau * 2.11 + s * 2.3) * 0.35;

  return {
    handheldX: safeFinite(hx * amp, 0),
    handheldY: safeFinite(hy * amp * 0.85, 0),
    handheldRotDeg: safeFinite(hr * amp * 0.14, 0),
  };
}

export function createCinemaCameraState(
  options?: CreateCinemaCameraStateOptions
): CinemaCameraRigState {
  const mode = resolveMode(options?.mode, options?.framing);
  const spec = getCinemaCameraModeSpec(mode);
  const track = options?.track;

  const x = clamp(
    safeFinite(options?.x, safeFinite(track?.fromX, spec.targetOffsetX)),
    MIN_CAMERA_PAN,
    MAX_CAMERA_PAN
  );
  const y = clamp(
    safeFinite(options?.y, safeFinite(track?.fromY, spec.targetOffsetY)),
    MIN_CAMERA_PAN,
    MAX_CAMERA_PAN
  );
  const zoom = clamp(
    safeFinite(options?.zoom, safeFinite(track?.fromZoom, spec.baseZoom)),
    MIN_CAMERA_ZOOM,
    MAX_CAMERA_ZOOM
  );
  const tiltDeg = clamp(
    safeFinite(options?.tiltDeg, safeFinite(track?.tiltDeg, spec.dutchTiltDeg)),
    MIN_CAMERA_TILT_DEG,
    MAX_CAMERA_TILT_DEG
  );
  const focusDist = clamp(
    safeFinite(options?.focusDist, 4.0 / Math.max(0.5, zoom)),
    MIN_FOCUS_DIST,
    MAX_FOCUS_DIST
  );
  const trauma = clamp(safeFinite(options?.trauma, 0), 0, 1);
  const timeSec = Math.max(0, safeFinite(options?.timeSec, 0));
  const dofStrength = clamp(safeFinite(track?.dofStrength, spec.dofStrength), 0, 1);
  const dofBlurPx = computeDofBlurPx(
    focusDist,
    focusDist,
    spec.focalLengthMm,
    spec.apertureFStop,
    dofStrength,
    zoom
  );

  return {
    mode,
    x,
    y,
    zoom,
    tiltDeg,
    focusDist,
    vx: 0,
    vy: 0,
    vZoom: 0,
    vTiltDeg: 0,
    vFocusDist: 0,
    timeSec,
    trauma,
    shakeX: 0,
    shakeY: 0,
    shakeRotDeg: 0,
    handheldX: 0,
    handheldY: 0,
    handheldRotDeg: 0,
    dofBlurPx,
    dofStrength,
    focalLengthMm: spec.focalLengthMm,
    apertureFStop: spec.apertureFStop,
    parallaxGain: spec.parallaxGain,
    renderX: x,
    renderY: y,
    renderZoom: zoom,
    renderTiltDeg: tiltDeg,
  };
}

function resolveActorTargets(
  targets: readonly CinemaCameraTargetActor[] | undefined
): {
  hasTargets: boolean;
  x: number;
  y: number;
  vx: number;
  vy: number;
  depth: number;
  spreadX: number;
} {
  if (!targets || targets.length === 0) {
    return { hasTargets: false, x: 0, y: 0, vx: 0, vy: 0, depth: 3.0, spreadX: 0 };
  }

  let sumW = 0;
  let sumX = 0;
  let sumY = 0;
  let sumVx = 0;
  let sumVy = 0;
  let sumDepth = 0;
  let minX = Infinity;
  let maxX = -Infinity;

  for (let i = 0; i < targets.length; i++) {
    const actor = targets[i];
    if (!actor) continue;
    const ax = safeFinite(actor.x, 0);
    const ay = safeFinite(actor.y, 0);
    const avx = safeFinite(actor.vx, 0);
    const avy = safeFinite(actor.vy, 0);
    const adepth = clamp(safeFinite(actor.depth, 3.0), MIN_FOCUS_DIST, MAX_FOCUS_DIST);
    const w = Math.max(0.01, safeFinite(actor.weight, 1));

    sumW += w;
    sumX += ax * w;
    sumY += ay * w;
    sumVx += avx * w;
    sumVy += avy * w;
    sumDepth += adepth * w;
    if (ax < minX) minX = ax;
    if (ax > maxX) maxX = ax;
  }

  if (sumW <= 0) {
    return { hasTargets: false, x: 0, y: 0, vx: 0, vy: 0, depth: 3.0, spreadX: 0 };
  }

  return {
    hasTargets: true,
    x: sumX / sumW,
    y: sumY / sumW,
    vx: sumVx / sumW,
    vy: sumVy / sumW,
    depth: sumDepth / sumW,
    spreadX: Number.isFinite(minX) && Number.isFinite(maxX) ? maxX - minX : 0,
  };
}

export function stepCinemaCameraPhysics(
  state: CinemaCameraRigState,
  dtSec: number,
  input: CinemaCameraStepInput = {}
): CinemaCameraRigState {
  const mode = resolveMode(input.mode ?? state.mode, input.framing);
  const spec = getCinemaCameraModeSpec(mode);
  const dt = clamp(safeFinite(dtSec, 0), 0, 1.0);
  const nextTimeSec = Math.max(0, safeFinite(state.timeSec, 0) + dt);

  // Track interpolation (if FilmCameraTrack provided)
  const track = input.track;
  const u = smoothstep01(safeFinite(input.shotProgress, 0));
  const trackX = track ? lerp(safeFinite(track.fromX, 0), safeFinite(track.toX, 0), u) : 0;
  const trackY = track ? lerp(safeFinite(track.fromY, 0), safeFinite(track.toY, 0), u) : 0;
  const trackZoom = track
    ? lerp(safeFinite(track.fromZoom, spec.baseZoom), safeFinite(track.toZoom, spec.baseZoom), u)
    : spec.baseZoom;
  const trackTilt = track ? safeFinite(track.tiltDeg, 0) : 0;

  // Actor centroid + velocity look-ahead
  const actorAgg = resolveActorTargets(input.targets);
  const velX = safeFinite(input.targetVx, actorAgg.hasTargets ? actorAgg.vx : 0);
  const velY = safeFinite(input.targetVy, actorAgg.hasTargets ? actorAgg.vy : 0);
  const leadX = clamp(velX * spec.leadGain, -0.35, 0.35);
  const leadY = clamp(velY * spec.leadGain, -0.25, 0.25);

  const baseTargetX =
    input.targetX !== undefined
      ? safeFinite(input.targetX, 0)
      : actorAgg.hasTargets
        ? actorAgg.x + spec.targetOffsetX + trackX
        : spec.targetOffsetX + trackX;
  const baseTargetY =
    input.targetY !== undefined
      ? safeFinite(input.targetY, 0)
      : actorAgg.hasTargets
        ? actorAgg.y + spec.targetOffsetY + trackY
        : spec.targetOffsetY + trackY;

  const rawTargetX = clamp(baseTargetX + leadX, MIN_CAMERA_PAN, MAX_CAMERA_PAN);
  const rawTargetY = clamp(baseTargetY + leadY, MIN_CAMERA_PAN, MAX_CAMERA_PAN);

  // Framing deadzone
  const dzX = clamp(safeFinite(input.deadzoneX, 0.015), 0, 0.4);
  const dzY = clamp(safeFinite(input.deadzoneY, 0.012), 0, 0.4);
  const desiredX = applyDeadzone(safeFinite(state.x, 0), rawTargetX, dzX);
  const desiredY = applyDeadzone(safeFinite(state.y, 0), rawTargetY, dzY);

  // Two-shot / multi-actor automatic framing pull-back when targets spread wide
  const spreadZoomPenalty =
    actorAgg.hasTargets && actorAgg.spreadX > 0.35
      ? 1 / (1 + (actorAgg.spreadX - 0.35) * 0.85)
      : 1;
  const desiredZoom = clamp(
    safeFinite(input.targetZoom, trackZoom * spreadZoomPenalty),
    MIN_CAMERA_ZOOM,
    MAX_CAMERA_ZOOM
  );
  const desiredTiltDeg = clamp(
    safeFinite(input.targetTiltDeg, spec.dutchTiltDeg + trackTilt),
    MIN_CAMERA_TILT_DEG,
    MAX_CAMERA_TILT_DEG
  );

  const subjectDepth = clamp(
    safeFinite(
      input.subjectDepth,
      actorAgg.hasTargets ? actorAgg.depth : 4.0 / Math.max(0.5, desiredZoom)
    ),
    MIN_FOCUS_DIST,
    MAX_FOCUS_DIST
  );
  const desiredFocusDist = clamp(
    safeFinite(input.targetFocusDist, subjectDepth),
    MIN_FOCUS_DIST,
    MAX_FOCUS_DIST
  );

  // Step critically-damped springs
  const [nextX, nextVx] = stepAnalyticalSpring(
    state.x,
    state.vx,
    desiredX,
    spec.springStiffness,
    spec.springDamping,
    dt
  );
  const [nextY, nextVy] = stepAnalyticalSpring(
    state.y,
    state.vy,
    desiredY,
    spec.springStiffness,
    spec.springDamping,
    dt
  );
  const [nextZoomRaw, nextVZoom] = stepAnalyticalSpring(
    state.zoom,
    state.vZoom,
    desiredZoom,
    spec.springStiffness * 0.82,
    1.0,
    dt
  );
  const [nextTiltRaw, nextVTilt] = stepAnalyticalSpring(
    state.tiltDeg,
    state.vTiltDeg,
    desiredTiltDeg,
    spec.springStiffness * 0.9,
    1.0,
    dt
  );
  const [nextFocusRaw, nextVFocus] = stepAnalyticalSpring(
    state.focusDist,
    state.vFocusDist,
    desiredFocusDist,
    spec.springStiffness * 0.7,
    1.0,
    dt
  );

  const nextZoom = clamp(nextZoomRaw, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
  const nextTiltDeg = clamp(nextTiltRaw, MIN_CAMERA_TILT_DEG, MAX_CAMERA_TILT_DEG);
  const nextFocusDist = clamp(nextFocusRaw, MIN_FOCUS_DIST, MAX_FOCUS_DIST);

  // Trauma-squared harmonic shake
  const traumaDecay = Math.max(0, safeFinite(input.traumaDecayPerSec, 1.8));
  const traumaImpulse = Math.max(0, safeFinite(input.traumaImpulse, 0));
  const nextTrauma = clamp(
    safeFinite(state.trauma, 0) + traumaImpulse - traumaDecay * dt,
    0,
    1
  );
  const seed = safeFinite(input.seed, 0);
  const { shakeX, shakeY, shakeRotDeg } = computeHarmonicShake(nextTrauma, nextTimeSec, seed);

  // Handheld micro-drift
  const handheldGain = safeFinite(input.handheldGain, track ? safeFinite(track.handheld, 1) : 1);
  const { handheldX, handheldY, handheldRotDeg } = computeHandheldDrift(
    spec.handheldAmpPx,
    handheldGain,
    nextTimeSec,
    seed
  );

  // Rack-focus DoF blur
  const dofStrength = clamp(
    safeFinite(input.dofStrength, track ? safeFinite(track.dofStrength, spec.dofStrength) : spec.dofStrength),
    0,
    1
  );
  const apertureFStop = clamp(safeFinite(input.apertureFStop, spec.apertureFStop), 1.2, 22);
  const dofBlurPx = computeDofBlurPx(
    nextFocusDist,
    subjectDepth,
    spec.focalLengthMm,
    apertureFStop,
    dofStrength,
    nextZoom
  );

  const viewportW = Math.max(320, safeFinite(input.viewportWidthPx, 1280));
  const renderX = clamp(
    nextX + (shakeX + handheldX) / viewportW,
    MIN_CAMERA_PAN,
    MAX_CAMERA_PAN
  );
  const renderY = clamp(
    nextY + (shakeY + handheldY) / viewportW,
    MIN_CAMERA_PAN,
    MAX_CAMERA_PAN
  );
  const renderZoom = clamp(nextZoom, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
  const renderTiltDeg = clamp(
    nextTiltDeg + shakeRotDeg + handheldRotDeg,
    MIN_CAMERA_TILT_DEG,
    MAX_CAMERA_TILT_DEG
  );

  return {
    mode,
    x: clamp(nextX, MIN_CAMERA_PAN, MAX_CAMERA_PAN),
    y: clamp(nextY, MIN_CAMERA_PAN, MAX_CAMERA_PAN),
    zoom: nextZoom,
    tiltDeg: nextTiltDeg,
    focusDist: nextFocusDist,
    vx: safeFinite(nextVx, 0),
    vy: safeFinite(nextVy, 0),
    vZoom: safeFinite(nextVZoom, 0),
    vTiltDeg: safeFinite(nextVTilt, 0),
    vFocusDist: safeFinite(nextVFocus, 0),
    timeSec: nextTimeSec,
    trauma: nextTrauma,
    shakeX,
    shakeY,
    shakeRotDeg,
    handheldX,
    handheldY,
    handheldRotDeg,
    dofBlurPx,
    dofStrength,
    focalLengthMm: spec.focalLengthMm,
    apertureFStop,
    parallaxGain: spec.parallaxGain,
    renderX,
    renderY,
    renderZoom,
    renderTiltDeg,
  };
}

/**
 * Deterministic camera evaluation at an arbitrary timestamp `timeSec`
 * (safe for timeline scrubbing and offline frame-by-frame export).
 */
export function evaluateCinemaCameraDeterministic(
  timeSec: number,
  input: CinemaCameraStepInput = {},
  initialOptions?: CreateCinemaCameraStateOptions,
  fixedStepSec = 1 / 60
): CinemaCameraRigState {
  const tTarget = Math.max(0, safeFinite(timeSec, 0));
  const step = clamp(safeFinite(fixedStepSec, 1 / 60), 1 / 240, 1 / 15);
  let state = createCinemaCameraState({
    mode: input.mode,
    framing: input.framing,
    track: input.track,
    ...initialOptions,
    timeSec: 0,
  });

  if (tTarget <= 0) {
    return stepCinemaCameraPhysics(state, 0, input);
  }

  // Bound total iterations for very large timestamps while preserving exact phase
  const maxSteps = 240;
  const totalSteps = Math.ceil(tTarget / step);

  if (totalSteps <= maxSteps) {
    let remaining = tTarget;
    for (let i = 0; i < totalSteps; i++) {
      const dt = Math.min(step, remaining);
      const stepInput: CinemaCameraStepInput =
        i === 0 ? input : { ...input, traumaImpulse: 0 };
      state = stepCinemaCameraPhysics(state, dt, stepInput);
      remaining -= dt;
    }
    return state;
  }

  // Fast-forward initial settled portion in coarse steps, then integrate final window finely
  const fineWindow = step * 120;
  const coarseDuration = tTarget - fineWindow;
  const coarseSteps = 120;
  const coarseDt = coarseDuration / coarseSteps;
  for (let i = 0; i < coarseSteps; i++) {
    const stepInput: CinemaCameraStepInput =
      i === 0 ? input : { ...input, traumaImpulse: 0 };
    state = stepCinemaCameraPhysics(state, Math.min(1.0, coarseDt), stepInput);
  }
  // Sync exact clock before fine integration
  state = { ...state, timeSec: coarseDuration };
  let remaining = fineWindow;
  for (let i = 0; i < 120 && remaining > 1e-6; i++) {
    const dt = Math.min(step, remaining);
    state = stepCinemaCameraPhysics(state, dt, { ...input, traumaImpulse: 0 });
    remaining -= dt;
  }
  return state;
}

// ---------------------------------------------------------------------------
// 3. All 8 `prevTransitionTex` Transitions (FilmTransitionKind)
// ---------------------------------------------------------------------------

export const CINEMA_TRANSITION_KINDS: readonly FilmTransitionKind[] = [
  'cut',
  'dissolve',
  'whip_pan',
  'iris_wipe',
  'slide_wipe',
  'flash_impact',
  'match_cut',
  'dip_to_black',
] as const;

export type TransitionDirection = 'left' | 'right' | 'up' | 'down';

export interface CameraTransitionOptions {
  readonly direction?: TransitionDirection;
  readonly irisCenterX?: number;
  readonly irisCenterY?: number;
  readonly maxWhipBlurPx?: number;
  readonly matchZoomBoost?: number;
}

export interface CameraTransitionState {
  readonly kind: FilmTransitionKind;
  readonly progress: number;
  readonly easedProgress: number;
  readonly usesPrevTransitionTex: boolean;
  readonly prevAlpha: number;
  readonly currAlpha: number;
  readonly prevOffsetX: number;
  readonly prevOffsetY: number;
  readonly currOffsetX: number;
  readonly currOffsetY: number;
  readonly whipBlurPx: number;
  readonly irisRadiusNorm: number;
  readonly irisCenterX: number;
  readonly irisCenterY: number;
  readonly slideEdgeNorm: number;
  readonly flashWhiteAlpha: number;
  readonly dipBlackAlpha: number;
  readonly matchZoomScale: number;
  readonly direction: TransitionDirection;
}

function directionToVector(direction: TransitionDirection): [number, number] {
  switch (direction) {
    case 'right':
      return [1, 0];
    case 'up':
      return [0, -1];
    case 'down':
      return [0, 1];
    case 'left':
    default:
      return [-1, 0];
  }
}

export function evaluateCameraTransition(
  kind: FilmTransitionKind,
  rawProgress: number,
  opts: CameraTransitionOptions = {}
): CameraTransitionState {
  const progress = clamp(safeFinite(rawProgress, 0), 0, 1);
  const direction: TransitionDirection = opts.direction ?? 'left';
  const [dirX, dirY] = directionToVector(direction);
  const irisCenterX = clamp(safeFinite(opts.irisCenterX, 0.5), 0, 1);
  const irisCenterY = clamp(safeFinite(opts.irisCenterY, 0.5), 0, 1);
  const maxWhipBlurPx = clamp(safeFinite(opts.maxWhipBlurPx, 28), 0, 96);
  const matchZoomBoost = clamp(safeFinite(opts.matchZoomBoost, 0.22), 0, 1.0);

  switch (kind) {
    case 'cut': {
      const switched = progress >= 0.5;
      return {
        kind: 'cut',
        progress,
        easedProgress: switched ? 1 : 0,
        usesPrevTransitionTex: !switched,
        prevAlpha: switched ? 0 : 1,
        currAlpha: switched ? 1 : 0,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: switched ? 1 : 0,
        flashWhiteAlpha: 0,
        dipBlackAlpha: 0,
        matchZoomScale: 1,
        direction,
      };
    }

    case 'dissolve': {
      const eased = smoothstep01(progress);
      const prevAlpha = 1 - eased;
      return {
        kind: 'dissolve',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: prevAlpha > 1e-4,
        prevAlpha,
        currAlpha: eased,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha: 0,
        dipBlackAlpha: 0,
        matchZoomScale: 1,
        direction,
      };
    }

    case 'whip_pan': {
      const eased = easeInOutCubic(progress);
      const blurEnvelope = Math.pow(Math.sin(Math.PI * progress), 1.5);
      const whipBlurPx = safeFinite(maxWhipBlurPx * blurEnvelope, 0);
      return {
        kind: 'whip_pan',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: progress < 1 - 1e-4,
        prevAlpha: progress < 1 ? 1 : 0,
        currAlpha: progress > 0 ? 1 : 0,
        prevOffsetX: dirX * eased,
        prevOffsetY: dirY * eased,
        currOffsetX: dirX * (eased - 1),
        currOffsetY: dirY * (eased - 1),
        whipBlurPx,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha: 0,
        dipBlackAlpha: 0,
        matchZoomScale: 1,
        direction,
      };
    }

    case 'iris_wipe': {
      const firstHalf = progress < 0.5;
      const eased = smoothstep01(progress);
      const irisRadiusNorm = firstHalf
        ? 1 - smoothstep01(progress * 2)
        : smoothstep01((progress - 0.5) * 2);
      return {
        kind: 'iris_wipe',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: firstHalf,
        prevAlpha: firstHalf ? 1 : 0,
        currAlpha: firstHalf ? 0 : 1,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha: 0,
        dipBlackAlpha: 0,
        matchZoomScale: 1,
        direction,
      };
    }

    case 'slide_wipe': {
      const eased = easeInOutCubic(progress);
      return {
        kind: 'slide_wipe',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: progress < 1 - 1e-4,
        prevAlpha: progress < 1 ? 1 : 0,
        currAlpha: progress > 0 ? 1 : 0,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha: 0,
        dipBlackAlpha: 0,
        matchZoomScale: 1,
        direction,
      };
    }

    case 'flash_impact': {
      const firstHalf = progress < 0.5;
      const eased = smoothstep01(progress);
      const flashEnvelope = Math.sin(Math.PI * progress);
      const flashWhiteAlpha = clamp(flashEnvelope * flashEnvelope, 0, 1);
      return {
        kind: 'flash_impact',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: firstHalf,
        prevAlpha: firstHalf ? 1 : 0,
        currAlpha: firstHalf ? 0 : 1,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha,
        dipBlackAlpha: 0,
        matchZoomScale: 1 + 0.08 * flashWhiteAlpha,
        direction,
      };
    }

    case 'match_cut': {
      const eased = smoothstep01(progress);
      const prevAlpha = 1 - eased;
      const zoomPulse = Math.sin(Math.PI * progress);
      return {
        kind: 'match_cut',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: prevAlpha > 1e-4,
        prevAlpha,
        currAlpha: eased,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha: 0,
        dipBlackAlpha: 0,
        matchZoomScale: 1 + matchZoomBoost * zoomPulse,
        direction,
      };
    }

    case 'dip_to_black': {
      const firstHalf = progress < 0.5;
      const eased = smoothstep01(progress);
      if (firstHalf) {
        const dipBlackAlpha = smoothstep01(progress * 2);
        return {
          kind: 'dip_to_black',
          progress,
          easedProgress: eased,
          usesPrevTransitionTex: true,
          prevAlpha: 1 - dipBlackAlpha,
          currAlpha: 0,
          prevOffsetX: 0,
          prevOffsetY: 0,
          currOffsetX: 0,
          currOffsetY: 0,
          whipBlurPx: 0,
          irisRadiusNorm: 1,
          irisCenterX,
          irisCenterY,
          slideEdgeNorm: eased,
          flashWhiteAlpha: 0,
          dipBlackAlpha,
          matchZoomScale: 1,
          direction,
        };
      }
      const fadeUp = smoothstep01((progress - 0.5) * 2);
      const dipBlackAlpha = 1 - fadeUp;
      return {
        kind: 'dip_to_black',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: false,
        prevAlpha: 0,
        currAlpha: fadeUp,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha: 0,
        dipBlackAlpha,
        matchZoomScale: 1,
        direction,
      };
    }

    default: {
      const eased = smoothstep01(progress);
      const prevAlpha = 1 - eased;
      return {
        kind: 'dissolve',
        progress,
        easedProgress: eased,
        usesPrevTransitionTex: true,
        prevAlpha,
        currAlpha: eased,
        prevOffsetX: 0,
        prevOffsetY: 0,
        currOffsetX: 0,
        currOffsetY: 0,
        whipBlurPx: 0,
        irisRadiusNorm: 1,
        irisCenterX,
        irisCenterY,
        slideEdgeNorm: eased,
        flashWhiteAlpha: 0,
        dipBlackAlpha: 0,
        matchZoomScale: 1,
        direction,
      };
    }
  }
}

export const TRANSITION_UNIFORM_FLOATS = 16;

/**
 * Packs a `CameraTransitionState` into a 16-float (`vec4[4]`) uniform block
 * for WebGL2 `prevTransitionTex` fragment shader passes:
 * - `[0..3]`  : `[kindIndex, progress, easedProgress, usesPrevTransitionTex]`
 * - `[4..7]`  : `[prevAlpha, currAlpha, prevOffsetX, prevOffsetY]`
 * - `[8..11]` : `[currOffsetX, currOffsetY, whipBlurPx, irisRadiusNorm | slideEdgeNorm]`
 * - `[12..15]`: `[irisCenterX, irisCenterY, flashWhiteAlpha - dipBlackAlpha, matchZoomScale]`
 */
export function packTransitionUniforms(
  state: CameraTransitionState,
  out?: Float32Array
): Float32Array {
  const buf = out && out.length >= TRANSITION_UNIFORM_FLOATS
    ? out
    : new Float32Array(TRANSITION_UNIFORM_FLOATS);

  const kindIdx = CINEMA_TRANSITION_KINDS.indexOf(state.kind);
  buf[0] = kindIdx >= 0 ? kindIdx : 0;
  buf[1] = clamp(state.progress, 0, 1);
  buf[2] = clamp(state.easedProgress, 0, 1);
  buf[3] = state.usesPrevTransitionTex ? 1 : 0;
  buf[4] = clamp(state.prevAlpha, 0, 1);
  buf[5] = clamp(state.currAlpha, 0, 1);
  buf[6] = safeFinite(state.prevOffsetX, 0);
  buf[7] = safeFinite(state.prevOffsetY, 0);
  buf[8] = safeFinite(state.currOffsetX, 0);
  buf[9] = safeFinite(state.currOffsetY, 0);
  buf[10] = Math.max(0, safeFinite(state.whipBlurPx, 0));
  buf[11] =
    state.kind === 'slide_wipe'
      ? clamp(state.slideEdgeNorm, 0, 1)
      : clamp(state.irisRadiusNorm, 0, 2);
  buf[12] = clamp(state.irisCenterX, 0, 1);
  buf[13] = clamp(state.irisCenterY, 0, 1);
  buf[14] = clamp(
    safeFinite(state.flashWhiteAlpha, 0) - safeFinite(state.dipBlackAlpha, 0),
    -1,
    1
  );
  buf[15] = clamp(safeFinite(state.matchZoomScale, 1), 0.25, 4.0);

  return buf;
}

function drawScaledCentered(
  ctx: CanvasRenderingContext2D,
  source: HTMLCanvasElement | ImageBitmap,
  width: number,
  height: number,
  scale: number,
  alpha: number
): void {
  if (alpha <= 1e-4) return;
  const s = clamp(scale, 0.25, 4.0);
  ctx.save();
  ctx.globalAlpha = clamp(alpha, 0, 1);
  ctx.translate(width * 0.5, height * 0.5);
  ctx.scale(s, s);
  ctx.drawImage(source, -width * 0.5, -height * 0.5, width, height);
  ctx.restore();
}

export function renderCameraTransitionCanvas2D(
  ctx: CanvasRenderingContext2D,
  prevCanvas: HTMLCanvasElement | ImageBitmap,
  currCanvas: HTMLCanvasElement | ImageBitmap,
  width: number,
  height: number,
  state: CameraTransitionState
): void {
  const w = Math.floor(safeFinite(width, 0));
  const h = Math.floor(safeFinite(height, 0));
  if (w <= 0 || h <= 0) return;

  ctx.save();
  try {
    switch (state.kind) {
      case 'cut': {
        const src = state.usesPrevTransitionTex ? prevCanvas : currCanvas;
        ctx.globalAlpha = 1;
        ctx.drawImage(src, 0, 0, w, h);
        break;
      }

      case 'dissolve':
      default: {
        if (state.usesPrevTransitionTex && state.prevAlpha > 1e-4) {
          ctx.globalAlpha = clamp(state.prevAlpha, 0, 1);
          ctx.drawImage(prevCanvas, 0, 0, w, h);
        }
        if (state.currAlpha > 1e-4) {
          ctx.globalAlpha = clamp(state.currAlpha, 0, 1);
          ctx.drawImage(currCanvas, 0, 0, w, h);
        }
        break;
      }

      case 'whip_pan': {
        const [dirX, dirY] = directionToVector(state.direction);
        const blurPx = clamp(state.whipBlurPx, 0, 96);
        const prevX = state.prevOffsetX * w;
        const prevY = state.prevOffsetY * h;
        const currX = state.currOffsetX * w;
        const currY = state.currOffsetY * h;

        const drawWhipLayer = (
          src: HTMLCanvasElement | ImageBitmap,
          ox: number,
          oy: number
        ) => {
          ctx.globalAlpha = 1;
          ctx.drawImage(src, ox, oy, w, h);
          if (blurPx > 0.75) {
            const taps = [-0.75, -0.35, 0.35, 0.75];
            ctx.globalAlpha = clamp((blurPx / 42) * 0.28, 0.04, 0.28);
            for (let i = 0; i < taps.length; i++) {
              const offset = taps[i] * blurPx;
              ctx.drawImage(src, ox + dirX * offset, oy + dirY * offset, w, h);
            }
          }
        };

        if (state.usesPrevTransitionTex && state.prevAlpha > 1e-4) {
          drawWhipLayer(prevCanvas, prevX, prevY);
        }
        if (state.currAlpha > 1e-4) {
          drawWhipLayer(currCanvas, currX, currY);
        }
        break;
      }

      case 'iris_wipe': {
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, w, h);

        const cx = clamp(state.irisCenterX, 0, 1) * w;
        const cy = clamp(state.irisCenterY, 0, 1) * h;
        const maxR = Math.hypot(
          Math.max(cx, w - cx),
          Math.max(cy, h - cy)
        );
        const radius = clamp(state.irisRadiusNorm, 0, 2) * maxR;

        if (radius > 0.5) {
          ctx.beginPath();
          ctx.arc(cx, cy, radius, 0, Math.PI * 2);
          ctx.clip();
          const src = state.usesPrevTransitionTex ? prevCanvas : currCanvas;
          ctx.globalAlpha = 1;
          ctx.drawImage(src, 0, 0, w, h);
        }
        break;
      }

      case 'slide_wipe': {
        if (state.usesPrevTransitionTex && state.prevAlpha > 1e-4) {
          ctx.globalAlpha = 1;
          ctx.drawImage(prevCanvas, 0, 0, w, h);
        }
        const edge = clamp(state.slideEdgeNorm, 0, 1);
        if (edge > 1e-4) {
          ctx.beginPath();
          switch (state.direction) {
            case 'right':
              ctx.rect(0, 0, w * edge, h);
              break;
            case 'down':
              ctx.rect(0, 0, w, h * edge);
              break;
            case 'up':
              ctx.rect(0, h * (1 - edge), w, h * edge);
              break;
            case 'left':
            default:
              ctx.rect(w * (1 - edge), 0, w * edge, h);
              break;
          }
          ctx.clip();
          ctx.globalAlpha = 1;
          ctx.drawImage(currCanvas, 0, 0, w, h);
        }
        break;
      }

      case 'flash_impact': {
        const src = state.usesPrevTransitionTex ? prevCanvas : currCanvas;
        drawScaledCentered(ctx, src, w, h, state.matchZoomScale, 1);
        if (state.flashWhiteAlpha > 1e-4) {
          ctx.globalAlpha = clamp(state.flashWhiteAlpha, 0, 1);
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, w, h);
        }
        break;
      }

      case 'match_cut': {
        if (state.usesPrevTransitionTex && state.prevAlpha > 1e-4) {
          drawScaledCentered(ctx, prevCanvas, w, h, state.matchZoomScale, state.prevAlpha);
        }
        if (state.currAlpha > 1e-4) {
          drawScaledCentered(ctx, currCanvas, w, h, state.matchZoomScale, state.currAlpha);
        }
        break;
      }

      case 'dip_to_black': {
        const src = state.usesPrevTransitionTex ? prevCanvas : currCanvas;
        ctx.globalAlpha = 1;
        ctx.drawImage(src, 0, 0, w, h);
        if (state.dipBlackAlpha > 1e-4) {
          ctx.globalAlpha = clamp(state.dipBlackAlpha, 0, 1);
          ctx.fillStyle = '#000000';
          ctx.fillRect(0, 0, w, h);
        }
        break;
      }
    }
  } finally {
    ctx.restore();
  }
}

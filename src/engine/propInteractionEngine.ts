import type {
  BeatEvent,
  CatalogPropId,
  ExtendedPropContinuitySnapshot,
  FilmWorldConfig,
  PropSocketId,
} from '../types/film';
import type { TimingEnvelopeSample } from './timingRhythmEngine';
import {
  groundHeightAt,
  sampleWindGustField,
  type TerrainField25D,
} from './environmentPhysicsEngine';
import type {
  DynamicPropArmState,
  EvaluatedSkinnedPose,
} from './dualQuatSkinning';
import { unwrapAngleNear } from './renderParitySpec';

/**
 * KÂĞIT 2.5D Prop Interaction & Ballistics Engine (Faz 4C — Rank-1 Engine)
 * -------------------------------------------------------------------------
 * Zero-DOM, scrub-deterministic prop catalog, socket reservation, 60 Hz ballistics,
 * 0.14s smoothstep catch ramp + impulse cushion IK, 21-step socket pendulum warmup,
 * 3-node XPBD wind-bent 2-bone umbrella rig (`AC-08`), and Canvas2D fallback renderer.
 */

// ============================================================================
// 1. PROP CATALOG (16+ BUILT-IN PROPS) & CUSTOM EXTRACTED PROP REGISTRATION
// ============================================================================

export type PropPendulumMode = 'swing_hinge' | 'liquid_level' | 'rigid';

export interface PropEmissiveLightSpec {
  r: number;
  g: number;
  b: number;
  radiusNorm: number;
  intensity: number;
}

export interface PropDefinition {
  id: CatalogPropId;
  label: string;
  massKg: number;
  radiusNorm: number;
  widthNorm: number;
  heightNorm: number;
  pendulumMode: PropPendulumMode;
  defaultSocket: PropSocketId;
  restitution: number;
  gripUV: { x: number; y: number };
  tipUV: { x: number; y: number };
  emissiveLight?: PropEmissiveLightSpec | null;
  deformableRig?: 'umbrella_2bone_xpbd';
  imageSource?: unknown;
}

export const BUILTIN_PROP_CATALOG: Readonly<
  Record<Exclude<CatalogPropId, `custom:${string}`>, PropDefinition>
> = Object.freeze({
  none: Object.freeze({
    id: 'none',
    label: 'None',
    massKg: 0,
    radiusNorm: 0,
    widthNorm: 0,
    heightNorm: 0,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0,
    gripUV: { x: 0.5, y: 0.5 },
    tipUV: { x: 0.5, y: 0.5 },
    emissiveLight: null,
  }),
  phone: Object.freeze({
    id: 'phone',
    label: 'Phone',
    massKg: 0.22,
    radiusNorm: 0.022,
    widthNorm: 0.042,
    heightNorm: 0.072,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.18,
    gripUV: { x: 0.5, y: 0.72 },
    tipUV: { x: 0.5, y: 0.12 },
    emissiveLight: { r: 0.68, g: 0.84, b: 1.0, radiusNorm: 0.14, intensity: 0.32 },
  }),
  book: Object.freeze({
    id: 'book',
    label: 'Book',
    massKg: 0.65,
    radiusNorm: 0.036,
    widthNorm: 0.095,
    heightNorm: 0.078,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_l',
    restitution: 0.12,
    gripUV: { x: 0.22, y: 0.55 },
    tipUV: { x: 0.85, y: 0.25 },
    emissiveLight: null,
  }),
  mug: Object.freeze({
    id: 'mug',
    label: 'Mug',
    massKg: 0.38,
    radiusNorm: 0.028,
    widthNorm: 0.056,
    heightNorm: 0.064,
    pendulumMode: 'liquid_level',
    defaultSocket: 'hand_r',
    restitution: 0.14,
    gripUV: { x: 0.82, y: 0.52 },
    tipUV: { x: 0.45, y: 0.15 },
    emissiveLight: null,
  }),
  sword: Object.freeze({
    id: 'sword',
    label: 'Sword',
    massKg: 1.35,
    radiusNorm: 0.032,
    widthNorm: 0.044,
    heightNorm: 0.28,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.22,
    gripUV: { x: 0.5, y: 0.86 },
    tipUV: { x: 0.5, y: 0.04 },
    emissiveLight: null,
  }),
  stick: Object.freeze({
    id: 'stick',
    label: 'Stick',
    massKg: 0.48,
    radiusNorm: 0.024,
    widthNorm: 0.026,
    heightNorm: 0.24,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.28,
    gripUV: { x: 0.5, y: 0.78 },
    tipUV: { x: 0.5, y: 0.06 },
    emissiveLight: null,
  }),
  cane: Object.freeze({
    id: 'cane',
    label: 'Cane',
    massKg: 0.58,
    radiusNorm: 0.028,
    widthNorm: 0.045,
    heightNorm: 0.29,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.24,
    gripUV: { x: 0.5, y: 0.14 },
    tipUV: { x: 0.5, y: 0.96 },
    emissiveLight: null,
  }),
  ball: Object.freeze({
    id: 'ball',
    label: 'Ball',
    massKg: 0.43,
    radiusNorm: 0.045,
    widthNorm: 0.09,
    heightNorm: 0.09,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.74,
    gripUV: { x: 0.5, y: 0.5 },
    tipUV: { x: 0.5, y: 0.1 },
    emissiveLight: null,
  }),
  bag: Object.freeze({
    id: 'bag',
    label: 'Bag',
    massKg: 1.85,
    radiusNorm: 0.048,
    widthNorm: 0.11,
    heightNorm: 0.13,
    pendulumMode: 'swing_hinge',
    defaultSocket: 'hand_l',
    restitution: 0.1,
    gripUV: { x: 0.5, y: 0.1 },
    tipUV: { x: 0.5, y: 0.92 },
    emissiveLight: null,
  }),
  key: Object.freeze({
    id: 'key',
    label: 'Key',
    massKg: 0.08,
    radiusNorm: 0.018,
    widthNorm: 0.036,
    heightNorm: 0.062,
    pendulumMode: 'swing_hinge',
    defaultSocket: 'hand_r',
    restitution: 0.32,
    gripUV: { x: 0.5, y: 0.22 },
    tipUV: { x: 0.5, y: 0.92 },
    emissiveLight: null,
  }),
  crown: Object.freeze({
    id: 'crown',
    label: 'Crown',
    massKg: 0.52,
    radiusNorm: 0.034,
    widthNorm: 0.095,
    heightNorm: 0.062,
    pendulumMode: 'rigid',
    defaultSocket: 'head_crown',
    restitution: 0.22,
    gripUV: { x: 0.5, y: 0.88 },
    tipUV: { x: 0.5, y: 0.12 },
    emissiveLight: null,
  }),
  food: Object.freeze({
    id: 'food',
    label: 'Food',
    massKg: 0.34,
    radiusNorm: 0.03,
    widthNorm: 0.082,
    heightNorm: 0.056,
    pendulumMode: 'liquid_level',
    defaultSocket: 'hand_r',
    restitution: 0.12,
    gripUV: { x: 0.5, y: 0.72 },
    tipUV: { x: 0.5, y: 0.18 },
    emissiveLight: null,
  }),
  microphone: Object.freeze({
    id: 'microphone',
    label: 'Microphone',
    massKg: 0.31,
    radiusNorm: 0.024,
    widthNorm: 0.042,
    heightNorm: 0.115,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.2,
    gripUV: { x: 0.5, y: 0.65 },
    tipUV: { x: 0.5, y: 0.12 },
    emissiveLight: null,
  }),
  paper: Object.freeze({
    id: 'paper',
    label: 'Paper',
    massKg: 0.04,
    radiusNorm: 0.026,
    widthNorm: 0.088,
    heightNorm: 0.096,
    pendulumMode: 'swing_hinge',
    defaultSocket: 'hand_r',
    restitution: 0.06,
    gripUV: { x: 0.5, y: 0.82 },
    tipUV: { x: 0.5, y: 0.1 },
    emissiveLight: null,
  }),
  'glowing-letter': Object.freeze({
    id: 'glowing-letter',
    label: 'Glowing Letter',
    massKg: 0.06,
    radiusNorm: 0.028,
    widthNorm: 0.115,
    heightNorm: 0.072,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.08,
    gripUV: { x: 0.5, y: 0.68 },
    tipUV: { x: 0.5, y: 0.22 },
    emissiveLight: { r: 1.0, g: 0.88, b: 0.56, radiusNorm: 0.28, intensity: 0.85 },
  }),
  lantern: Object.freeze({
    id: 'lantern',
    label: 'Lantern',
    massKg: 0.78,
    radiusNorm: 0.042,
    widthNorm: 0.088,
    heightNorm: 0.135,
    pendulumMode: 'swing_hinge',
    defaultSocket: 'hand_r',
    restitution: 0.16,
    gripUV: { x: 0.5, y: 0.08 },
    tipUV: { x: 0.5, y: 0.88 },
    emissiveLight: { r: 1.0, g: 0.78, b: 0.34, radiusNorm: 0.45, intensity: 1.15 },
  }),
  umbrella: Object.freeze({
    id: 'umbrella',
    label: 'Umbrella',
    massKg: 0.62,
    radiusNorm: 0.04,
    widthNorm: 0.24,
    heightNorm: 0.34,
    pendulumMode: 'rigid',
    defaultSocket: 'hand_r',
    restitution: 0.2,
    gripUV: { x: 0.5, y: 0.94 },
    tipUV: { x: 0.5, y: 0.06 },
    emissiveLight: null,
    deformableRig: 'umbrella_2bone_xpbd',
  }),
});

const _extractedPropRegistry = new Map<string, PropDefinition>();

export function registerExtractedProp(
  id: string,
  meta: {
    massKg?: number;
    radiusNorm?: number;
    gripUV: { x: number; y: number };
    tipUV: { x: number; y: number };
    bboxNorm: { w: number; h: number };
    pendulumMode?: PropPendulumMode;
    defaultSocket?: PropSocketId;
    restitution?: number;
    emissiveLight?: PropEmissiveLightSpec | null;
    imageSource?: unknown;
    label?: string;
  }
): `custom:${string}` {
  const rawId = String(id ?? 'prop').trim();
  const cleanSuffix = rawId.startsWith('custom:') ? rawId.slice(7) : rawId;
  const fullId: `custom:${string}` = `custom:${cleanSuffix || 'prop'}`;

  const w = Number.isFinite(meta.bboxNorm.w) && meta.bboxNorm.w > 0 ? meta.bboxNorm.w : 0.08;
  const h = Number.isFinite(meta.bboxNorm.h) && meta.bboxNorm.h > 0 ? meta.bboxNorm.h : 0.14;
  const radiusNorm =
    meta.radiusNorm !== undefined && Number.isFinite(meta.radiusNorm) && meta.radiusNorm > 0
      ? meta.radiusNorm
      : Math.max(0.016, Math.min(0.12, Math.min(w, h) * 0.45));

  const def: PropDefinition = {
    id: fullId,
    label: meta.label ?? (cleanSuffix || 'Extracted Prop'),
    massKg:
      meta.massKg !== undefined && Number.isFinite(meta.massKg) && meta.massKg >= 0
        ? meta.massKg
        : 0.55,
    radiusNorm,
    widthNorm: w,
    heightNorm: h,
    pendulumMode: meta.pendulumMode ?? 'rigid',
    defaultSocket: meta.defaultSocket ?? 'hand_r',
    restitution:
      meta.restitution !== undefined && Number.isFinite(meta.restitution)
        ? Math.max(0, Math.min(0.95, meta.restitution))
        : 0.2,
    gripUV: {
      x: Number.isFinite(meta.gripUV.x) ? meta.gripUV.x : 0.5,
      y: Number.isFinite(meta.gripUV.y) ? meta.gripUV.y : 0.75,
    },
    tipUV: {
      x: Number.isFinite(meta.tipUV.x) ? meta.tipUV.x : 0.5,
      y: Number.isFinite(meta.tipUV.y) ? meta.tipUV.y : 0.15,
    },
    emissiveLight: meta.emissiveLight ?? null,
    imageSource: meta.imageSource,
  };

  _extractedPropRegistry.set(fullId, def);
  return fullId;
}

export function getPropDefinition(propId: CatalogPropId): PropDefinition {
  if (typeof propId === 'string' && propId.startsWith('custom:')) {
    const found = _extractedPropRegistry.get(propId);
    if (found) return found;
    return {
      id: propId,
      label: propId.slice(7) || 'Custom Prop',
      massKg: 0.55,
      radiusNorm: 0.032,
      widthNorm: 0.08,
      heightNorm: 0.14,
      pendulumMode: 'rigid',
      defaultSocket: 'hand_r',
      restitution: 0.2,
      gripUV: { x: 0.5, y: 0.75 },
      tipUV: { x: 0.5, y: 0.15 },
      emissiveLight: null,
    };
  }
  const builtIn = (BUILTIN_PROP_CATALOG as Record<string, PropDefinition | undefined>)[propId];
  return builtIn ?? BUILTIN_PROP_CATALOG.none;
}

// ============================================================================
// 2. MATH HELPERS & CONSTANTS
// ============================================================================

const CATCH_RAMP_DUR_SEC = 0.14;
const CATCH_CUSHION_WINDOW_SEC = 0.18;
const BALLISTIC_GRAVITY = 2.2;
const BALLISTIC_AIR_DRAG = 0.08;
const BALLISTIC_GROUND_FRICTION = 5.5;
const BALLISTIC_RESTITUTION_EPS = 0.04;
const BALLISTIC_FIXED_HZ = 60;
const BALLISTIC_FIXED_DT = 1 / BALLISTIC_FIXED_HZ;
const BALLISTIC_MAX_STEPS = 1800;
const SPRING_WARMUP_STEPS = 21;
const SPRING_WARMUP_DT = 1 / 60;
const UMBRELLA_XPBD_STEPS = 21;
const UMBRELLA_XPBD_DT = 1 / 60;
const UMBRELLA_WIND_ATTENUATION = 0.15;

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return clamp(v, 0, 1);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (Math.abs(span) < 1e-6) return x >= edge1 ? 1 : 0;
  const u = clamp01((x - edge0) / span);
  return u * u * (3 - 2 * u);
}

function socketMatches(eventSocket: PropSocketId, querySocket: PropSocketId): boolean {
  if (eventSocket === querySocket) return true;
  if (
    eventSocket === 'two_hand' &&
    (querySocket === 'hand_l' || querySocket === 'hand_r')
  ) {
    return true;
  }
  if (
    querySocket === 'two_hand' &&
    (eventSocket === 'hand_l' || eventSocket === 'hand_r')
  ) {
    return true;
  }
  return false;
}

// ============================================================================
// 3. SOCKET RESERVATION (`[grab_reach .. catch_cushion]`)
// ============================================================================

/**
 * Returns `true` when `(actorId, socket)` is actively engaged in a prop sequence
 * across the entire `[grab_reach .. catch_cushion]` window so neither
 * `actingChoreographyEngine` nor `film25dEngine` mirrors a catching gesture
 * onto the opposite arm (`AC-02`).
 */
export function isSocketReserved(
  actorId: string,
  socket: PropSocketId,
  tSec: number,
  beatEvents?: readonly BeatEvent[]
): boolean {
  if (!beatEvents || beatEvents.length === 0 || !Number.isFinite(tSec)) {
    return false;
  }

  for (let i = 0; i < beatEvents.length; i++) {
    const ev = beatEvents[i];
    const spec = ev.propSpec;
    if (!spec || spec.propId === 'none') continue;

    const isPrimaryActor = ev.actorId === actorId;
    const isHandoverTarget =
      spec.op === 'handover' && spec.targetActorId === actorId;
    if (!isPrimaryActor && !isHandoverTarget) continue;

    if (!socketMatches(spec.socket, socket)) continue;

    let winStart = ev.startSec;
    let winEnd = ev.endSec;

    switch (spec.op) {
      case 'catch':
        winEnd = Math.max(ev.endSec, ev.startSec + CATCH_CUSHION_WINDOW_SEC);
        break;
      case 'grab':
        winEnd = Math.max(ev.endSec, ev.endSec + CATCH_RAMP_DUR_SEC);
        break;
      case 'handover': {
        const dur = Math.max(CATCH_RAMP_DUR_SEC, ev.endSec - ev.startSec);
        const tHand = ev.startSec + 0.5 * dur;
        winEnd = Math.max(ev.endSec, tHand + CATCH_CUSHION_WINDOW_SEC);
        break;
      }
      case 'hold':
        winEnd = Math.max(ev.startSec, ev.endSec);
        break;
      case 'throw':
      case 'drop':
        winEnd = Math.max(ev.startSec + 0.08, Math.min(ev.endSec, ev.startSec + 0.28));
        break;
    }

    if (tSec >= winStart - 1e-6 && tSec <= winEnd + 1e-6) {
      return true;
    }
  }

  return false;
}

// ============================================================================
// 4. STATELESS 21-STEP PENDULUM SPRING (`swing_hinge`, `liquid_level`, `rigid`)
// ============================================================================

export interface PropSocketSpringResult {
  pendulumAngleRad: number;
  liquidSurfaceAngleRad: number;
  angularVelRadPerSec: number;
}

/**
 * Stateless fixed `21`-step (`0.35s @ 60 Hz`) deterministic pendulum warmup
 * for `'swing_hinge'`, `'liquid_level'`, and `'rigid'` props (`AC-02` Pass C).
 */
export function updatePropSocketSpring(params: {
  propId: CatalogPropId;
  handRotRad: number;
  handVxNorm: number;
  handVyNorm: number;
  tSec: number;
  massKg?: number;
  stillnessMask?: number;
}): PropSocketSpringResult {
  const def = getPropDefinition(params.propId);
  const massKg = Math.max(0.04, params.massKg ?? def.massKg ?? 0.45);
  const handRot = Number.isFinite(params.handRotRad) ? params.handRotRad : 0;
  const vx = Number.isFinite(params.handVxNorm) ? clamp(params.handVxNorm, -3, 3) : 0;
  const vy = Number.isFinite(params.handVyNorm) ? clamp(params.handVyNorm, -3, 3) : 0;
  const t = Number.isFinite(params.tSec) ? params.tSec : 0;
  const stillness = clamp01(params.stillnessMask ?? 1);

  if (def.id === 'none') {
    return { pendulumAngleRad: 0, liquidSurfaceAngleRad: 0, angularVelRadPerSec: 0 };
  }

  const effLen = Math.max(0.08, def.heightNorm * 1.45);
  let theta = 0;
  let omegaVel = 0;
  let slosh = 0;
  let sloshVel = 0;

  if (def.pendulumMode === 'swing_hinge') {
    const omegaN = Math.sqrt(9.81 / effLen);
    const zeta = 0.24;
    const baseTilt = clamp(-vx * 0.42 + handRot * 0.16, -0.85, 0.85);
    theta = baseTilt * 0.55;
    for (let s = 1; s <= SPRING_WARMUP_STEPS; s++) {
      const tSample = t - (SPRING_WARMUP_STEPS - s) * SPRING_WARMUP_DT;
      const sway =
        stillness *
        (vx * 0.14 * Math.sin(tSample * 7.4) - vy * 0.06 * Math.cos(tSample * 5.2));
      const target = baseTilt + sway;
      const acc =
        omegaN * omegaN * (target - theta) - 2 * zeta * omegaN * omegaVel;
      omegaVel += acc * SPRING_WARMUP_DT;
      theta += omegaVel * SPRING_WARMUP_DT;
    }
    theta = clamp(theta, -1.05, 1.05);
    return {
      pendulumAngleRad: theta,
      liquidSurfaceAngleRad: 0,
      angularVelRadPerSec: omegaVel,
    };
  }

  if (def.pendulumMode === 'liquid_level') {
    const omegaCup = 16.0;
    const zetaCup = 0.72;
    const targetCup = clamp(handRot * 0.35, -0.45, 0.45);
    theta = targetCup;

    const omegaSlosh = 12.5;
    const zetaSlosh = 0.34;
    const driveSlosh = clamp(-vx * 0.26 - vy * 0.08, -0.42, 0.42);
    slosh = driveSlosh * 0.45;

    for (let s = 1; s <= SPRING_WARMUP_STEPS; s++) {
      const tSample = t - (SPRING_WARMUP_STEPS - s) * SPRING_WARMUP_DT;
      const accCup =
        omegaCup * omegaCup * (targetCup - theta) - 2 * zetaCup * omegaCup * omegaVel;
      omegaVel += accCup * SPRING_WARMUP_DT;
      theta += omegaVel * SPRING_WARMUP_DT;

      const sloshWave = driveSlosh + stillness * vx * 0.12 * Math.sin(tSample * 9.8);
      const accSlosh =
        omegaSlosh * omegaSlosh * (sloshWave - slosh) -
        2 * zetaSlosh * omegaSlosh * sloshVel;
      sloshVel += accSlosh * SPRING_WARMUP_DT;
      slosh += sloshVel * SPRING_WARMUP_DT;
    }

    return {
      pendulumAngleRad: unwrapAngleNear(theta, handRot),
      liquidSurfaceAngleRad: clamp(slosh, -0.38, 0.38),
      angularVelRadPerSec: omegaVel,
    };
  }

  // 'rigid' mode: stiff damped follow tracking handRot with inertia lag proportional to massKg
  const omegaRigid = 26.0 / Math.sqrt(Math.max(0.35, massKg));
  const zetaRigid = 0.84;
  const inertiaLag = clamp(-vx * 0.08 * Math.min(2.2, massKg), -0.32, 0.32);
  const targetRigid = handRot + inertiaLag;
  theta = handRot;

  for (let s = 1; s <= SPRING_WARMUP_STEPS; s++) {
    const acc =
      omegaRigid * omegaRigid * (targetRigid - theta) -
      2 * zetaRigid * omegaRigid * omegaVel;
    omegaVel += acc * SPRING_WARMUP_DT;
    theta += omegaVel * SPRING_WARMUP_DT;
  }

  return {
    pendulumAngleRad: unwrapAngleNear(theta, handRot),
    liquidSurfaceAngleRad: 0,
    angularVelRadPerSec: omegaVel,
  };
}

// ============================================================================
// 5. 3-NODE XPBD WIND-BEND UMBRELLA RIG (`AC-08`) & RAIN DEFLECTION CAPSULE
// ============================================================================

export interface UmbrellaBoneSegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  rotRad: number;
}

export interface RainDeflectionCapsule {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  radius: number;
  windAttenuation: number;
}

export interface UmbrellaXpbdRigOutput {
  umbrellaBones: readonly [UmbrellaBoneSegment, UmbrellaBoneSegment];
  rainDeflectionCapsule: RainDeflectionCapsule;
}

/**
 * Deterministic `3`-node XPBD wind-bend warmup under `sampleWindGustField` (`AC-08`).
 * Produces 2 articulated bones (shaft + canopy) and a `RainDeflectionCapsule`
 * (`windAttenuation: 0.15`) protecting hair/cloth from penetrating the canopy.
 */
export function evaluateUmbrellaXpbdWindRig(params: {
  gripX: number;
  gripY: number;
  handRotRad: number;
  tSec: number;
  world: Pick<FilmWorldConfig, 'setId' | 'weather' | 'windStrength'>;
}): UmbrellaXpbdRigOutput {
  const L1 = 0.14;
  const L2 = 0.12;
  const baseDirAngle = Math.PI * 0.5 - clamp(params.handRotRad * 0.45, -0.55, 0.55);
  const restDirX = Math.cos(baseDirAngle);
  const restDirY = Math.sin(baseDirAngle);

  const n0x = params.gripX;
  const n0y = params.gripY;

  let n1x = n0x + restDirX * L1;
  let n1y = n0y + restDirY * L1;
  let n2x = n1x + restDirX * L2;
  let n2y = n1y + restDirY * L2;

  let v1x = 0;
  let v1y = 0;
  let v2x = 0;
  let v2y = 0;

  const dt = UMBRELLA_XPBD_DT;
  const tEnd = Number.isFinite(params.tSec) ? params.tSec : 0;

  for (let step = 1; step <= UMBRELLA_XPBD_STEPS; step++) {
    const tSample = Math.max(0, tEnd - (UMBRELLA_XPBD_STEPS - step) * dt);
    const gust = sampleWindGustField(
      clamp01(n2x),
      clamp01(0.78 - n2y),
      tSample,
      params.world
    );

    const prev1x = n1x;
    const prev1y = n1y;
    const prev2x = n2x;
    const prev2y = n2y;

    // External wind + gentle elastic restoration toward grip shaft axis
    const target1x = n0x + restDirX * L1;
    const target1y = n0y + restDirY * L1;
    const target2x = n1x + restDirX * L2;
    const target2y = n1y + restDirY * L2;

    const windAccelX = gust.vx * 1.45;
    const windAccelY = -Math.abs(gust.vx) * 0.22 - gust.vy * 0.35;

    v1x = (v1x + (windAccelX * 0.55 + (target1x - n1x) * 38.0) * dt) * 0.88;
    v1y = (v1y + (windAccelY * 0.35 + (target1y - n1y) * 38.0) * dt) * 0.88;
    v2x = (v2x + (windAccelX * 1.35 + (target2x - n2x) * 24.0) * dt) * 0.86;
    v2y = (v2y + (windAccelY * 0.85 + (target2y - n2y) * 24.0) * dt) * 0.86;

    n1x += v1x * dt;
    n1y += v1y * dt;
    n2x += v2x * dt;
    n2y += v2y * dt;

    // XPBD Distance Constraints (2 iterations for exact inextensible shaft & canopy stem)
    for (let it = 0; it < 2; it++) {
      // Constraint 0-1 (Node 0 pinned)
      const dx01 = n1x - n0x;
      const dy01 = n1y - n0y;
      const len01 = Math.hypot(dx01, dy01);
      if (len01 > 1e-6) {
        const corr = (len01 - L1) / len01;
        n1x -= dx01 * corr;
        n1y -= dy01 * corr;
      }

      // Constraint 1-2 (weighted invMass1 = 0.5, invMass2 = 1.0)
      const dx12 = n2x - n1x;
      const dy12 = n2y - n1y;
      const len12 = Math.hypot(dx12, dy12);
      if (len12 > 1e-6) {
        const corr = (len12 - L2) / len12;
        const w1 = 0.333333;
        const w2 = 0.666667;
        n1x += dx12 * corr * w1;
        n1y += dy12 * corr * w1;
        n2x -= dx12 * corr * w2;
        n2y -= dy12 * corr * w2;
      }
    }

    // Re-enforce pin distance on 0-1
    const fx01 = n1x - n0x;
    const fy01 = n1y - n0y;
    const flen01 = Math.hypot(fx01, fy01);
    if (flen01 > 1e-6) {
      n1x = n0x + (fx01 / flen01) * L1;
      n1y = n0y + (fy01 / flen01) * L1;
    }

    v1x = (n1x - prev1x) / dt;
    v1y = (n1y - prev1y) / dt;
    v2x = (n2x - prev2x) / dt;
    v2y = (n2y - prev2y) / dt;
  }

  const shaftRot = Math.atan2(n1y - n0y, n1x - n0x);
  const canopyRot = Math.atan2(n2y - n1y, n2x - n1x);

  const dxC = n2x - n1x;
  const dyC = n2y - n1y;
  const cLen = Math.max(1e-5, Math.hypot(dxC, dyC));
  const ux = dxC / cLen;
  const uy = dyC / cLen;
  // Canopy rim chord perpendicular to canopy bone
  const perpX = uy;
  const perpY = -ux;
  const canopyHalfW = 0.125;

  const umbrellaBones: readonly [UmbrellaBoneSegment, UmbrellaBoneSegment] = [
    { x0: n0x, y0: n0y, x1: n1x, y1: n1y, rotRad: shaftRot },
    { x0: n1x, y0: n1y, x1: n2x, y1: n2y, rotRad: canopyRot },
  ];

  const rainDeflectionCapsule: RainDeflectionCapsule = {
    ax: n2x - perpX * canopyHalfW,
    ay: n2y - perpY * canopyHalfW,
    bx: n2x + perpX * canopyHalfW,
    by: n2y + perpY * canopyHalfW,
    radius: 0.048,
    windAttenuation: UMBRELLA_WIND_ATTENUATION,
  };

  return { umbrellaBones, rainDeflectionCapsule };
}

// ============================================================================
// 6. WORLD STATE EVALUATION (`60 Hz` BALLISTICS, CATCH RAMP, CUSHION IK, CONTINUITY)
// ============================================================================

export interface PropDrawPrimitive {
  propId: CatalogPropId;
  zEff: number;
  worldX: number;
  worldY: number;
  rotRad: number;
  widthNorm: number;
  heightNorm: number;
  palmBehindFingersFront: boolean;
  emissiveLight?: PropEmissiveLightSpec | null;
  umbrellaBones?: readonly [UmbrellaBoneSegment, UmbrellaBoneSegment] | null;
  rainDeflectionCapsule?: RainDeflectionCapsule | null;
}

export interface PropWorldEvaluationResult {
  propId: CatalogPropId;
  ownerActorId: string | null;
  socket: PropSocketId;
  phase: 'held' | 'grab_reach' | 'airborne' | 'grounded' | 'catch_cushion' | 'handover';
  worldX: number;
  worldY: number;
  worldZ: number;
  vx: number;
  vy: number;
  rotRad: number;
  pendulumAngleRad: number;
  liquidSurfaceAngleRad: number;
  attachAlpha: number;
  tCatchSec: number | null;
  bounceCount: number;
  propArmState: DynamicPropArmState;
  cushionIkOffset: { x: number; y: number };
  torsoLeanDeltaRad: number;
  pelvisDropNorm: number;
  wristLagMask: number;
  umbrellaBones: readonly [UmbrellaBoneSegment, UmbrellaBoneSegment] | null;
  rainDeflectionCapsule: RainDeflectionCapsule | null;
  drawPrimitive: PropDrawPrimitive;
  boundarySnapshot: ExtendedPropContinuitySnapshot;
}

export function extractSocketsFromSkinnedPose(
  pose: EvaluatedSkinnedPose | null | undefined,
  stageW = 1280,
  stageH = 720,
  groundLineY = 0.78
): Record<PropSocketId, { x: number; y: number; rotRad: number }> | null {
  if (!pose) return null;
  const invW = stageW > 0 ? 1 / stageW : 1;
  const invH = stageH > 0 ? 1 / stageH : 1;
  const toWorldY = (screenY: number) => Math.max(0.02, groundLineY - screenY * invH);

  const leftSock = pose.handSockets?.left ?? {
    wristPos: pose.anchors.handLeftScreen,
    tipPos: pose.anchors.handLeftScreen,
    rotRad: 0,
  };
  const rightSock = pose.handSockets?.right ?? {
    wristPos: pose.anchors.handRightScreen,
    tipPos: pose.anchors.handRightScreen,
    rotRad: 0,
  };
  const twoHand = pose.handSockets?.twoHandMid ?? {
    x: (leftSock.tipPos.x + rightSock.tipPos.x) * 0.5,
    y: (leftSock.tipPos.y + rightSock.tipPos.y) * 0.5,
  };

  return {
    hand_l: {
      x: leftSock.tipPos.x * invW,
      y: toWorldY(leftSock.tipPos.y),
      rotRad: leftSock.rotRad,
    },
    hand_r: {
      x: rightSock.tipPos.x * invW,
      y: toWorldY(rightSock.tipPos.y),
      rotRad: rightSock.rotRad,
    },
    two_hand: {
      x: twoHand.x * invW,
      y: toWorldY(twoHand.y),
      rotRad: (leftSock.rotRad + rightSock.rotRad) * 0.5,
    },
    head_crown: {
      x: pose.anchors.headTopScreen.x * invW,
      y: toWorldY(pose.anchors.headTopScreen.y),
      rotRad: pose.headTotalRot,
    },
    beak_socket: {
      x: pose.anchors.mouthScreen.x * invW,
      y: toWorldY(pose.anchors.mouthScreen.y),
      rotRad: pose.headTotalRot,
    },
    muzzle_socket: {
      x: pose.anchors.mouthScreen.x * invW,
      y: toWorldY(pose.anchors.mouthScreen.y),
      rotRad: pose.headTotalRot,
    },
    body_cushion: {
      x: pose.anchors.pelvisScreen.x * invW,
      y: toWorldY(pose.anchors.pelvisScreen.y),
      rotRad: 0,
    },
    world_ground: {
      x: pose.anchors.pelvisScreen.x * invW,
      y: 0.04,
      rotRad: 0,
    },
    world_air: {
      x: pose.anchors.pelvisScreen.x * invW,
      y: 0.35,
      rotRad: 0,
    },
  };
}

interface BallisticState {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  rotRad: number;
  spinVel: number;
  bounceCount: number;
}

function advanceBallistics60Hz(
  state: BallisticState,
  dtTotal: number,
  rProp: number,
  restitution: number,
  terrain?: TerrainField25D | null
): void {
  if (dtTotal <= 1e-7) {
    const floorH = terrain ? groundHeightAt(terrain, state.x, state.z) : 0;
    state.y = Math.max(floorH + rProp, state.y);
    return;
  }

  const rawSteps = Math.floor(dtTotal / BALLISTIC_FIXED_DT);
  const steps = Math.min(BALLISTIC_MAX_STEPS, rawSteps);
  const rem =
    rawSteps > BALLISTIC_MAX_STEPS
      ? 0
      : Math.max(0, dtTotal - steps * BALLISTIC_FIXED_DT);

  const stepOne = (dt: number) => {
    state.vy -= BALLISTIC_GRAVITY * dt;
    const drag = Math.max(0, 1 - BALLISTIC_AIR_DRAG * dt);
    state.vx *= drag;
    state.x += state.vx * dt;
    state.y += state.vy * dt;
    state.rotRad += state.spinVel * dt;

    const floorH = terrain ? groundHeightAt(terrain, state.x, state.z) : 0;
    const minY = floorH + rProp;

    if (state.y <= minY) {
      state.y = minY;
      if (state.vy < 0) {
        const impactVy = -state.vy;
        const bounceVy = impactVy * restitution;
        if (impactVy > BALLISTIC_RESTITUTION_EPS) {
          state.bounceCount++;
        }
        if (bounceVy > BALLISTIC_RESTITUTION_EPS) {
          state.vy = bounceVy;
          state.vx *= 0.86;
          state.spinVel = (state.vx / Math.max(0.02, rProp)) * 0.45;
        } else {
          state.vy = 0;
          const fric = Math.max(0, 1 - BALLISTIC_GROUND_FRICTION * dt);
          state.vx *= fric;
          state.spinVel *= fric;
        }
      } else {
        const fric = Math.max(0, 1 - BALLISTIC_GROUND_FRICTION * dt);
        state.vx *= fric;
        state.spinVel *= fric;
      }
    }
  };

  for (let i = 0; i < steps; i++) {
    stepOne(BALLISTIC_FIXED_DT);
  }
  if (rem > 1e-7) {
    stepOne(rem);
  }

  const finalFloor = terrain ? groundHeightAt(terrain, state.x, state.z) : 0;
  state.y = Math.max(finalFloor + rProp, state.y);
}

function computeCatchImpulseCushion(
  dtSinceCatch: number,
  incomingVx: number,
  incomingVy: number,
  massKg: number
): {
  cushionIkOffset: { x: number; y: number };
  torsoLeanDeltaRad: number;
  pelvisDropNorm: number;
} {
  if (dtSinceCatch < 0 || dtSinceCatch > 0.65) {
    return {
      cushionIkOffset: { x: 0, y: 0 },
      torsoLeanDeltaRad: 0,
      pelvisDropNorm: 0,
    };
  }
  const omega = 22.0;
  const zeta = 0.78;
  const omegaD = omega * Math.sqrt(Math.max(1e-4, 1 - zeta * zeta));
  const h =
    Math.exp(-zeta * omega * dtSinceCatch) *
    (Math.sin(omegaD * dtSinceCatch) / omegaD);

  const jx = massKg * incomingVx;
  const jy = massKg * incomingVy;
  const compliance = 0.18 / (1 + 0.35 * massKg);
  const pulse = h * 18.0; // peak normalized response around dt ~ 0.045s

  return {
    cushionIkOffset: {
      x: clamp(jx * compliance * pulse, -0.09, 0.09),
      y: clamp(jy * compliance * pulse, -0.09, 0.09),
    },
    torsoLeanDeltaRad: clamp(jx * 0.14 * pulse, -0.22, 0.22),
    pelvisDropNorm: clamp(Math.abs(jy) * 0.08 * pulse, 0, 0.06),
  };
}

function resolveSocketAnchor(
  ownerSockets:
    | Record<string, Record<PropSocketId, { x: number; y: number; rotRad: number }>>
    | undefined,
  actorId: string | null,
  socket: PropSocketId,
  fallbackX: number,
  fallbackY: number,
  fallbackRot: number
): { x: number; y: number; rotRad: number } {
  if (!actorId || !ownerSockets) {
    return { x: fallbackX, y: fallbackY, rotRad: fallbackRot };
  }
  const actorMap = ownerSockets[actorId];
  if (!actorMap) {
    return { x: fallbackX, y: fallbackY, rotRad: fallbackRot };
  }
  const s = actorMap[socket] ?? actorMap.hand_r ?? actorMap.hand_l;
  if (!s) {
    return { x: fallbackX, y: fallbackY, rotRad: fallbackRot };
  }
  return {
    x: Number.isFinite(s.x) ? s.x : fallbackX,
    y: Number.isFinite(s.y) ? s.y : fallbackY,
    rotRad: Number.isFinite(s.rotRad) ? s.rotRad : fallbackRot,
  };
}

/**
 * Evaluates deterministic prop kinematics, ballistics, catch ramp, spring cushion,
 * 21-step socket pendulum, 2-bone XPBD umbrella wind-bend, and `SceneBoundaryState`
 * continuity snapshot at `tSec`.
 */
export function evaluatePropWorldState(params: {
  propId: CatalogPropId;
  events: readonly BeatEvent[];
  tSec: number;
  terrain?: TerrainField25D | null;
  ownerSockets?: Record<
    string,
    Record<PropSocketId, { x: number; y: number; rotRad: number }>
  >;
  skinnedPosesByActor?: Record<string, EvaluatedSkinnedPose>;
  boundarySnapshot?: ExtendedPropContinuitySnapshot | null;
  world: Pick<FilmWorldConfig, 'setId' | 'weather' | 'windStrength'>;
  timingEnvelope?: TimingEnvelopeSample | null;
}): PropWorldEvaluationResult {
  const def = getPropDefinition(params.propId);
  const tSec = Number.isFinite(params.tSec) ? Math.max(0, params.tSec) : 0;
  const rProp = def.radiusNorm;

  // Merge skinnedPosesByActor sockets if explicit ownerSockets wasn't passed
  let effectiveSockets = params.ownerSockets;
  if (!effectiveSockets && params.skinnedPosesByActor) {
    const derived: Record<
      string,
      Record<PropSocketId, { x: number; y: number; rotRad: number }>
    > = {};
    for (const aid of Object.keys(params.skinnedPosesByActor)) {
      const sockMap = extractSocketsFromSkinnedPose(params.skinnedPosesByActor[aid]);
      if (sockMap) derived[aid] = sockMap;
    }
    effectiveSockets = derived;
  }

  // Filter & chronologically sort matching prop events (without mutating input)
  const propEvents: BeatEvent[] = [];
  for (let i = 0; i < params.events.length; i++) {
    const ev = params.events[i];
    if (ev.propSpec && ev.propSpec.propId === params.propId) {
      propEvents.push(ev);
    }
  }
  propEvents.sort((a, b) => a.startSec - b.startSec);

  const defaultWorldZ = 0.78;
  const defaultHandX = 0.45;
  const defaultHandY = Math.max(rProp, 0.3);

  let ownerActorId: string | null = null;
  let socket: PropSocketId = def.defaultSocket;
  let phase: PropWorldEvaluationResult['phase'] = 'held';
  let worldX = defaultHandX;
  let worldY = defaultHandY;
  let worldZ = defaultWorldZ;
  let vx = 0;
  let vy = 0;
  let rotRad = 0;
  let attachAlpha = 1;
  let tCatchSec: number | null = null;
  let bounceCount = 0;
  let massKg = def.massKg;
  let cushionIkOffset = { x: 0, y: 0 };
  let torsoLeanDeltaRad = 0;
  let pelvisDropNorm = 0;

  // Initialize from SceneBoundaryState snapshot (Upgrade 2) or earliest event context
  let simTime = 0;
  const bSnap = params.boundarySnapshot;
  let isFreeFlight = false;
  let flightState: BallisticState = {
    x: defaultHandX,
    y: defaultHandY,
    z: defaultWorldZ,
    vx: 0,
    vy: 0,
    rotRad: 0,
    spinVel: 0,
    bounceCount: 0,
  };

  if (bSnap && bSnap.propId === params.propId) {
    ownerActorId = bSnap.ownerActorId;
    socket = bSnap.socket;
    worldX = bSnap.worldX;
    worldY = bSnap.worldY;
    worldZ = bSnap.worldZ;
    vx = bSnap.vx;
    vy = bSnap.vy;
    rotRad = bSnap.rotRad;
    tCatchSec = bSnap.tCatchSec;
    attachAlpha = bSnap.attachAlpha;

    if (ownerActorId === null) {
      isFreeFlight = true;
      flightState = {
        x: worldX,
        y: worldY,
        z: worldZ,
        vx,
        vy,
        rotRad,
        spinVel: vx * 2.5,
        bounceCount: 0,
      };
    } else {
      const sockPos = resolveSocketAnchor(
        effectiveSockets,
        ownerActorId,
        socket,
        worldX,
        worldY,
        rotRad
      );
      worldX = sockPos.x;
      worldY = sockPos.y;
      rotRad = sockPos.rotRad;
      if (tCatchSec !== null) {
        attachAlpha = smoothstep01(0, CATCH_RAMP_DUR_SEC, tSec - tCatchSec);
      }
    }
  } else if (propEvents.length > 0) {
    const first = propEvents[0];
    const firstOp = first.propSpec!.op;
    if (firstOp === 'catch') {
      // Incoming airborne prop approaching catcher before first event
      isFreeFlight = true;
      ownerActorId = null;
      socket = 'world_air';
      attachAlpha = 0;
      const catchAnchor = resolveSocketAnchor(
        effectiveSockets,
        first.actorId,
        first.propSpec!.socket,
        0.65,
        0.32,
        0
      );
      const leadDt = Math.max(0.1, first.startSec);
      const inVx = first.propSpec!.throwVelocityNorm?.x ?? 0.35;
      const inVy = first.propSpec!.throwVelocityNorm?.y ?? -0.15;
      flightState = {
        x: catchAnchor.x - inVx * leadDt,
        y: Math.max(
          rProp,
          catchAnchor.y - inVy * leadDt - 0.5 * BALLISTIC_GRAVITY * leadDt * leadDt
        ),
        z: defaultWorldZ,
        vx: inVx,
        vy: inVy + BALLISTIC_GRAVITY * leadDt,
        rotRad: 0,
        spinVel: 2.2,
        bounceCount: 0,
      };
    } else if (firstOp === 'grab') {
      ownerActorId = null;
      socket = 'world_ground';
      attachAlpha = 0;
      const grabAnchor = resolveSocketAnchor(
        effectiveSockets,
        first.actorId,
        first.propSpec!.socket,
        defaultHandX,
        rProp,
        0
      );
      const floorH = params.terrain
        ? groundHeightAt(params.terrain, grabAnchor.x, defaultWorldZ)
        : 0;
      worldX = grabAnchor.x;
      worldY = floorH + rProp;
      phase = 'grounded';
    } else {
      ownerActorId = first.actorId;
      socket = first.propSpec!.socket;
      attachAlpha = 1;
      const holdAnchor = resolveSocketAnchor(
        effectiveSockets,
        ownerActorId,
        socket,
        defaultHandX,
        defaultHandY,
        0
      );
      worldX = holdAnchor.x;
      worldY = holdAnchor.y;
      rotRad = holdAnchor.rotRad;
    }
  }

  // Step through events chronologically up to tSec
  for (let i = 0; i < propEvents.length; i++) {
    const ev = propEvents[i];
    const spec = ev.propSpec!;
    if (ev.startSec > tSec + 1e-9) {
      break;
    }

    // Advance any ongoing ballistic flight up to ev.startSec
    if (isFreeFlight && ev.startSec > simTime) {
      advanceBallistics60Hz(
        flightState,
        ev.startSec - simTime,
        rProp,
        def.restitution,
        params.terrain
      );
      simTime = ev.startSec;
      worldX = flightState.x;
      worldY = flightState.y;
      vx = flightState.vx;
      vy = flightState.vy;
      rotRad = flightState.rotRad;
      bounceCount += flightState.bounceCount;
      flightState.bounceCount = 0;
    } else {
      simTime = Math.max(simTime, ev.startSec);
    }

    massKg = spec.propMassKg ?? def.massKg;

    if (spec.op === 'hold') {
      isFreeFlight = false;
      ownerActorId = ev.actorId;
      socket = spec.socket;
      attachAlpha = 1;
      tCatchSec = null;
      vx = 0;
      vy = 0;
      phase = 'held';
      const anchor = resolveSocketAnchor(
        effectiveSockets,
        ownerActorId,
        socket,
        worldX,
        worldY,
        rotRad
      );
      worldX = anchor.x;
      worldY = anchor.y;
      rotRad = anchor.rotRad;
    } else if (spec.op === 'grab') {
      const dur = Math.max(0.08, ev.endSec - ev.startSec);
      const grabAnchor = resolveSocketAnchor(
        effectiveSockets,
        ev.actorId,
        spec.socket,
        worldX,
        worldY,
        0
      );
      const floorH = params.terrain
        ? groundHeightAt(params.terrain, grabAnchor.x, worldZ)
        : 0;
      const restY = Math.max(floorH + rProp, worldY);
      if (tSec < ev.endSec) {
        isFreeFlight = false;
        ownerActorId = ev.actorId;
        socket = spec.socket;
        attachAlpha = smoothstep01(ev.startSec + dur * 0.45, ev.endSec, tSec);
        worldX = lerp(worldX, grabAnchor.x, attachAlpha);
        worldY = Math.max(floorH + rProp, lerp(restY, grabAnchor.y, attachAlpha));
        rotRad = unwrapAngleNear(lerp(rotRad, grabAnchor.rotRad, attachAlpha), rotRad);
        phase = 'grab_reach';
      } else {
        isFreeFlight = false;
        ownerActorId = ev.actorId;
        socket = spec.socket;
        attachAlpha = 1;
        worldX = grabAnchor.x;
        worldY = grabAnchor.y;
        rotRad = grabAnchor.rotRad;
        phase = 'held';
      }
    } else if (spec.op === 'throw' || spec.op === 'drop') {
      const releaseAnchor = resolveSocketAnchor(
        effectiveSockets,
        ev.actorId,
        spec.socket,
        worldX,
        Math.max(rProp + 0.18, worldY),
        rotRad
      );
      const floorH = params.terrain
        ? groundHeightAt(params.terrain, releaseAnchor.x, worldZ)
        : 0;
      const startY = Math.max(floorH + rProp, releaseAnchor.y);
      const defaultVx = spec.op === 'throw' ? 0.32 : 0.04;
      const defaultVy = spec.op === 'throw' ? 0.55 : 0.0;
      const launchVx = spec.throwVelocityNorm?.x ?? defaultVx;
      const launchVy = spec.throwVelocityNorm?.y ?? defaultVy;

      isFreeFlight = true;
      ownerActorId = null;
      socket = 'world_air';
      attachAlpha = 0;
      tCatchSec = null;
      simTime = ev.startSec;
      flightState = {
        x: releaseAnchor.x,
        y: startY,
        z: worldZ,
        vx: launchVx,
        vy: launchVy,
        rotRad: releaseAnchor.rotRad,
        spinVel: spec.op === 'throw' ? launchVx * 4.2 : 0.6,
        bounceCount: 0,
      };
      worldX = flightState.x;
      worldY = flightState.y;
      vx = flightState.vx;
      vy = flightState.vy;
      rotRad = flightState.rotRad;
      phase = 'airborne';
    } else if (spec.op === 'catch') {
      const catchTime = ev.startSec;
      const dtCatch = Math.max(0, tSec - catchTime);
      const inX = isFreeFlight ? flightState.x : worldX;
      const inY = isFreeFlight ? flightState.y : worldY;
      const inVx = isFreeFlight ? flightState.vx : vx;
      const inVy = isFreeFlight ? flightState.vy : vy;
      const inRot = isFreeFlight ? flightState.rotRad : rotRad;

      isFreeFlight = false;
      ownerActorId = ev.actorId;
      socket = spec.socket;
      tCatchSec = catchTime;
      attachAlpha = smoothstep01(0, CATCH_RAMP_DUR_SEC, dtCatch);

      const catchAnchor = resolveSocketAnchor(
        effectiveSockets,
        ownerActorId,
        socket,
        inX,
        inY,
        inRot
      );
      const floorH = params.terrain
        ? groundHeightAt(params.terrain, catchAnchor.x, worldZ)
        : 0;

      // Blend smoothly from incoming trajectory to socket over 0.14s (`0 px` snap!)
      const coastX = inX + inVx * Math.min(dtCatch, CATCH_RAMP_DUR_SEC) * 0.35;
      const coastY = Math.max(
        floorH + rProp,
        inY + inVy * Math.min(dtCatch, CATCH_RAMP_DUR_SEC) * 0.35
      );
      worldX = lerp(coastX, catchAnchor.x, attachAlpha);
      worldY = Math.max(floorH + rProp, lerp(coastY, catchAnchor.y, attachAlpha));
      rotRad = unwrapAngleNear(
        inRot + (unwrapAngleNear(catchAnchor.rotRad, inRot) - inRot) * attachAlpha,
        inRot
      );
      vx = inVx * (1 - attachAlpha);
      vy = inVy * (1 - attachAlpha);

      const cushion = computeCatchImpulseCushion(dtCatch, inVx, inVy, massKg);
      cushionIkOffset = cushion.cushionIkOffset;
      torsoLeanDeltaRad = cushion.torsoLeanDeltaRad;
      pelvisDropNorm = cushion.pelvisDropNorm;
      phase = dtCatch < 0.28 ? 'catch_cushion' : 'held';
    } else if (spec.op === 'handover') {
      const dur = Math.max(CATCH_RAMP_DUR_SEC, ev.endSec - ev.startSec);
      const tHand = ev.startSec + 0.5 * dur;
      const giverAnchor = resolveSocketAnchor(
        effectiveSockets,
        ev.actorId,
        spec.socket,
        worldX,
        worldY,
        rotRad
      );
      const receiverId = spec.targetActorId ?? ev.actorId;
      const receiverAnchor = resolveSocketAnchor(
        effectiveSockets,
        receiverId,
        spec.socket,
        giverAnchor.x + 0.08,
        giverAnchor.y,
        giverAnchor.rotRad
      );

      isFreeFlight = false;
      socket = spec.socket;
      if (tSec < tHand) {
        const reach = smoothstep01(ev.startSec, tHand, tSec);
        ownerActorId = ev.actorId;
        tCatchSec = null;
        attachAlpha = 1;
        worldX = lerp(giverAnchor.x, (giverAnchor.x + receiverAnchor.x) * 0.5, reach);
        worldY = lerp(giverAnchor.y, (giverAnchor.y + receiverAnchor.y) * 0.5, reach);
        rotRad = unwrapAngleNear(
          lerp(giverAnchor.rotRad, receiverAnchor.rotRad, reach * 0.5),
          giverAnchor.rotRad
        );
        phase = 'handover';
      } else {
        const dtHand = tSec - tHand;
        ownerActorId = receiverId;
        tCatchSec = tHand;
        attachAlpha = smoothstep01(0, CATCH_RAMP_DUR_SEC, dtHand);
        const midX = (giverAnchor.x + receiverAnchor.x) * 0.5;
        const midY = (giverAnchor.y + receiverAnchor.y) * 0.5;
        worldX = lerp(midX, receiverAnchor.x, attachAlpha);
        worldY = lerp(midY, receiverAnchor.y, attachAlpha);
        rotRad = unwrapAngleNear(
          lerp(giverAnchor.rotRad, receiverAnchor.rotRad, 0.5 + 0.5 * attachAlpha),
          giverAnchor.rotRad
        );
        phase = dtHand < CATCH_RAMP_DUR_SEC ? 'handover' : 'held';
      }
    }
  }

  // Advance remaining free-flight ballistics from last event time up to tSec
  if (isFreeFlight && tSec >= simTime) {
    advanceBallistics60Hz(
      flightState,
      tSec - simTime,
      rProp,
      def.restitution,
      params.terrain
    );
    worldX = flightState.x;
    worldY = flightState.y;
    vx = flightState.vx;
    vy = flightState.vy;
    rotRad = flightState.rotRad;
    bounceCount += flightState.bounceCount;
    const floorH = params.terrain
      ? groundHeightAt(params.terrain, worldX, worldZ)
      : 0;
    const onGround =
      worldY <= floorH + rProp + 1e-4 && Math.abs(vy) < BALLISTIC_RESTITUTION_EPS;
    phase = onGround ? 'grounded' : 'airborne';
    socket = onGround ? 'world_ground' : 'world_air';
  }

  // Final strict floor non-penetration invariant (`0.00 px` floor sink!)
  const finalFloorH = params.terrain
    ? groundHeightAt(params.terrain, worldX, worldZ)
    : 0;
  worldY = Math.max(finalFloorH + rProp, worldY);

  // 21-step stateless pendulum warmup (`swing_hinge`, `liquid_level`, `rigid`)
  const springRes =
    ownerActorId !== null && def.id !== 'none'
      ? updatePropSocketSpring({
          propId: params.propId,
          handRotRad: rotRad,
          handVxNorm: vx,
          handVyNorm: vy,
          tSec,
          massKg,
          stillnessMask: params.timingEnvelope?.stillnessMask ?? 1,
        })
      : { pendulumAngleRad: rotRad, liquidSurfaceAngleRad: 0, angularVelRadPerSec: 0 };

  const effectiveRotRad =
    ownerActorId !== null && def.pendulumMode === 'swing_hinge'
      ? springRes.pendulumAngleRad
      : rotRad;

  // Umbrella 2-bone XPBD wind-bend & rain deflection capsule (`AC-08`)
  let umbrellaBones: readonly [UmbrellaBoneSegment, UmbrellaBoneSegment] | null = null;
  let rainDeflectionCapsule: RainDeflectionCapsule | null = null;
  if (def.deformableRig === 'umbrella_2bone_xpbd') {
    const uRig = evaluateUmbrellaXpbdWindRig({
      gripX: worldX,
      gripY: worldY,
      handRotRad: effectiveRotRad,
      tSec,
      world: params.world,
    });
    umbrellaBones = uRig.umbrellaBones;
    rainDeflectionCapsule = uRig.rainDeflectionCapsule;
  }

  const propArmState: DynamicPropArmState = {
    leftAttachAlpha:
      ownerActorId !== null && (socket === 'hand_l' || socket === 'two_hand')
        ? attachAlpha
        : 0,
    rightAttachAlpha:
      ownerActorId !== null && (socket === 'hand_r' || socket === 'two_hand')
        ? attachAlpha
        : 0,
    leftMassKg:
      socket === 'hand_l' || socket === 'two_hand' ? massKg : 0,
    rightMassKg:
      socket === 'hand_r' || socket === 'two_hand' ? massKg : 0,
  };

  const palmBehindFingersFront =
    ownerActorId !== null &&
    def.id !== 'none' &&
    (socket === 'hand_r' || socket === 'hand_l' || socket === 'two_hand');

  const drawPrimitive: PropDrawPrimitive = {
    propId: params.propId,
    zEff: worldZ + (palmBehindFingersFront ? 0.002 : 0),
    worldX,
    worldY,
    rotRad: effectiveRotRad,
    widthNorm: def.widthNorm,
    heightNorm: def.heightNorm,
    palmBehindFingersFront,
    emissiveLight: def.emissiveLight ?? null,
    umbrellaBones,
    rainDeflectionCapsule,
  };

  const boundarySnapshot: ExtendedPropContinuitySnapshot = {
    propId: params.propId,
    ownerActorId,
    socket,
    worldX,
    worldY,
    worldZ,
    vx,
    vy,
    rotRad: effectiveRotRad,
    tCatchSec,
    attachAlpha,
  };

  return {
    propId: params.propId,
    ownerActorId,
    socket,
    phase,
    worldX,
    worldY,
    worldZ,
    vx,
    vy,
    rotRad: effectiveRotRad,
    pendulumAngleRad: springRes.pendulumAngleRad,
    liquidSurfaceAngleRad: springRes.liquidSurfaceAngleRad,
    attachAlpha,
    tCatchSec,
    bounceCount,
    propArmState,
    cushionIkOffset,
    torsoLeanDeltaRad,
    pelvisDropNorm,
    wristLagMask: 1 - attachAlpha,
    umbrellaBones,
    rainDeflectionCapsule,
    drawPrimitive,
    boundarySnapshot,
  };
}

// ============================================================================
// 7. CANVAS2D PROP RENDERER (16+ CATALOG PROPS + `custom:<id>` + XPBD UMBRELLA)
// ============================================================================

function drawRoundedBox(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

function drawGlowHalo(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  innerColor: string,
  outerColor: string
): void {
  if (radius <= 0) return;
  ctx.save();
  if (typeof ctx.createRadialGradient === 'function') {
    const grad = ctx.createRadialGradient(cx, cy, radius * 0.08, cx, cy, radius);
    grad.addColorStop(0, innerColor);
    grad.addColorStop(1, outerColor);
    ctx.fillStyle = grad;
  } else {
    ctx.fillStyle = outerColor;
  }
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/**
 * Renders all `16+` built-in catalog props, `custom:<id>` extracted props, and
 * 2-bone XPBD wind-bent `umbrella` primitives in Canvas2D (`film25dEngine.ts:3781-3877` replacement).
 */
export function drawPropPrimitivesCanvas2D(
  ctx: CanvasRenderingContext2D,
  primitives: readonly PropDrawPrimitive[],
  opts: {
    drawW: number;
    drawH: number;
    facing: 1 | -1;
    timeSec: number;
    inkColor: string;
    accentColor: string;
    isRainy?: boolean;
  }
): void {
  if (!primitives || primitives.length === 0) return;
  const drawW = Math.max(16, opts.drawW);
  const drawH = Math.max(16, opts.drawH);
  const facing = opts.facing >= 0 ? 1 : -1;
  const ink = opts.inkColor || '#1C1917';
  const accent = opts.accentColor || '#D9432C';
  const strokeW = Math.max(1.8, drawW * 0.012);

  for (let i = 0; i < primitives.length; i++) {
    const prim = primitives[i];
    if (!prim || prim.propId === 'none') continue;

    const px = prim.worldX * drawW;
    const py = prim.worldY * drawH;
    const pw = Math.max(8, (prim.widthNorm || 0.08) * drawW);
    const ph = Math.max(8, (prim.heightNorm || 0.1) * drawH);

    // Special 2-bone XPBD umbrella renderer (`AC-08`)
    if (prim.propId === 'umbrella') {
      ctx.save();
      const b0 = prim.umbrellaBones?.[0];
      const b1 = prim.umbrellaBones?.[1];
      const gripX = b0 ? b0.x0 * drawW : px;
      const gripY = b0 ? b0.y0 * drawH : py;
      // Convert Y-up XPBD deltas into Canvas2D Y-down screen coordinates
      const midX = b0 ? gripX + (b0.x1 - b0.x0) * drawW : gripX - facing * drawW * 0.02;
      const midY = b0 ? gripY - (b0.y1 - b0.y0) * drawH : gripY - drawH * 0.16;
      const domeX = b1 ? midX + (b1.x1 - b1.x0) * drawW : midX - facing * drawW * 0.02;
      const domeY = b1 ? midY - (b1.y1 - b1.y0) * drawH : midY - drawH * 0.14;
      const domeR = Math.max(drawW * 0.34, drawH * 0.2);
      const tilt = b1 ? (b1.x1 - b1.x0) * 1.4 : 0;

      // Handle J-hook & 2-bone bent shaft
      ctx.strokeStyle = '#5C3820';
      ctx.lineWidth = Math.max(3, drawW * 0.018);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(gripX, gripY + drawH * 0.03);
      ctx.lineTo(midX, midY);
      ctx.lineTo(domeX, domeY);
      ctx.stroke();

      // Canopy rotated by XPBD tip bend
      ctx.save();
      ctx.translate(domeX, domeY);
      ctx.rotate(tilt);

      ctx.fillStyle = accent;
      ctx.strokeStyle = ink;
      ctx.lineWidth = Math.max(2.2, strokeW * 1.1);
      ctx.beginPath();
      ctx.arc(0, drawH * 0.04, domeR, Math.PI, 0);
      ctx.quadraticCurveTo(domeR * 0.5, drawH * 0.04 - 9, 0, drawH * 0.04);
      ctx.quadraticCurveTo(-domeR * 0.5, drawH * 0.04 - 9, -domeR, drawH * 0.04);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#FAF2DE';
      ctx.beginPath();
      ctx.moveTo(0, drawH * 0.04 - domeR);
      ctx.quadraticCurveTo(domeR * 0.35, drawH * 0.04 - domeR * 0.45, domeR * 0.32, drawH * 0.04 - 4);
      ctx.quadraticCurveTo(0, drawH * 0.04 - 10, -domeR * 0.32, drawH * 0.04 - 4);
      ctx.quadraticCurveTo(-domeR * 0.35, drawH * 0.04 - domeR * 0.45, 0, drawH * 0.04 - domeR);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      if (opts.isRainy) {
        ctx.strokeStyle = 'rgba(220, 240, 255, 0.78)';
        ctx.lineWidth = 1.4;
        for (let d = 0; d < 4; d++) {
          const dp = (opts.timeSec * 3.1 + d * 0.27) % 1;
          const sx = (d - 1.5) * domeR * 0.36 + (d % 2 === 0 ? 1 : -1) * dp * 10;
          const sy =
            drawH * 0.04 -
            domeR +
            8 +
            Math.abs(d - 1.5) * 6 -
            Math.sin(dp * Math.PI) * 12;
          ctx.globalAlpha = 1 - dp;
          ctx.beginPath();
          ctx.arc(sx, sy, 1.6, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();
      ctx.restore();
      continue;
    }

    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(prim.rotRad * facing);
    ctx.strokeStyle = ink;
    ctx.lineWidth = strokeW;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    if (typeof prim.propId === 'string' && prim.propId.startsWith('custom:')) {
      const def = getPropDefinition(prim.propId);
      const img = def.imageSource as CanvasImageSource | undefined;
      if (img && typeof ctx.drawImage === 'function') {
        try {
          ctx.drawImage(img, -pw * 0.5, -ph * 0.5, pw, ph);
          ctx.restore();
          continue;
        } catch {
          // Fall through to clean vector silhouette if source isn't CanvasImageSource
        }
      }
      ctx.fillStyle = accent;
      ctx.beginPath();
      drawRoundedBox(ctx, -pw * 0.42, -ph * 0.45, pw * 0.84, ph * 0.9, 4);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      continue;
    }

    switch (prim.propId) {
      case 'glowing-letter': {
        drawGlowHalo(
          ctx,
          0,
          0,
          drawW * 0.32,
          'rgba(255, 232, 148, 0.78)',
          'rgba(255, 212, 98, 0.28)'
        );
        ctx.fillStyle = '#FFFDF5';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.55, -ph * 0.45, pw * 1.1, ph * 0.9, 3);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.arc(0, 0, Math.max(3, pw * 0.16), 0, Math.PI * 2);
        ctx.fill();
        break;
      }
      case 'lantern': {
        const flicker = 0.94 + Math.sin(opts.timeSec * 14.3) * 0.06;
        drawGlowHalo(
          ctx,
          0,
          ph * 0.45,
          drawW * 0.5 * flicker,
          'rgba(255, 228, 138, 0.85)',
          'rgba(245, 162, 46, 0.25)'
        );
        ctx.beginPath();
        ctx.arc(0, ph * 0.12, pw * 0.3, Math.PI, 0);
        ctx.stroke();
        ctx.fillStyle = '#F7C95B';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.48, ph * 0.14, pw * 0.96, ph * 0.68, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#FFF9DC';
        ctx.beginPath();
        ctx.ellipse(0, ph * 0.48, pw * 0.22, ph * 0.2, 0, 0, Math.PI * 2);
        ctx.fill();
        break;
      }
      case 'phone': {
        drawGlowHalo(
          ctx,
          0,
          -ph * 0.1,
          pw * 1.5,
          'rgba(170, 218, 255, 0.45)',
          'rgba(140, 195, 255, 0)'
        );
        ctx.fillStyle = '#262932';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.45, -ph * 0.55, pw * 0.9, ph * 1.0, 3);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#CFE8FF';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.34, -ph * 0.44, pw * 0.68, ph * 0.74, 2);
        ctx.fill();
        break;
      }
      case 'book': {
        ctx.fillStyle = accent;
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.5, -ph * 0.42, pw, ph * 0.84, 3);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#FAF5E8';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.38, -ph * 0.32, pw * 0.78, ph * 0.64, 2);
        ctx.fill();
        ctx.beginPath();
        ctx.moveTo(0, -ph * 0.34);
        ctx.lineTo(0, ph * 0.34);
        ctx.stroke();
        break;
      }
      case 'mug': {
        ctx.fillStyle = '#FAF5EB';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.42, -ph * 0.42, pw * 0.76, ph * 0.84, 4);
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(pw * 0.36, 0, pw * 0.22, -Math.PI * 0.5, Math.PI * 0.5);
        ctx.stroke();
        ctx.fillStyle = '#6E3E22';
        ctx.beginPath();
        ctx.ellipse(-pw * 0.04, -ph * 0.34, pw * 0.3, ph * 0.1, 0, 0, Math.PI * 2);
        ctx.fill();
        break;
      }
      case 'sword': {
        ctx.fillStyle = '#D8E0EA';
        ctx.beginPath();
        ctx.moveTo(0, -ph * 0.85);
        ctx.lineTo(pw * 0.3, -ph * 0.18);
        ctx.lineTo(-pw * 0.3, -ph * 0.18);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#C99838';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.65, -ph * 0.2, pw * 1.3, ph * 0.08, 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#5C3820';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.18, -ph * 0.12, pw * 0.36, ph * 0.22, 2);
        ctx.fill();
        ctx.stroke();
        break;
      }
      case 'stick': {
        ctx.strokeStyle = '#6D4728';
        ctx.lineWidth = Math.max(3, pw * 0.42);
        ctx.beginPath();
        ctx.moveTo(0, ph * 0.22);
        ctx.lineTo(0, -ph * 0.78);
        ctx.stroke();
        ctx.strokeStyle = ink;
        ctx.lineWidth = strokeW * 0.8;
        ctx.beginPath();
        ctx.moveTo(0, -ph * 0.35);
        ctx.lineTo(pw * 0.45, -ph * 0.52);
        ctx.stroke();
        break;
      }
      case 'cane': {
        ctx.strokeStyle = '#4B2F1D';
        ctx.lineWidth = Math.max(3, pw * 0.35);
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(0, ph * 0.88);
        ctx.stroke();
        ctx.strokeStyle = '#D6A649';
        ctx.beginPath();
        ctx.arc(-pw * 0.28, 0, pw * 0.28, Math.PI, 0);
        ctx.stroke();
        break;
      }
      case 'ball': {
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.arc(0, 0, pw * 0.48, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(0, 0, pw * 0.48, -0.5, 1.1);
        ctx.stroke();
        break;
      }
      case 'bag': {
        ctx.beginPath();
        ctx.arc(0, ph * 0.08, pw * 0.26, Math.PI, 0);
        ctx.stroke();
        ctx.fillStyle = '#9E6234';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.46, ph * 0.1, pw * 0.92, ph * 0.72, 5);
        ctx.fill();
        ctx.stroke();
        break;
      }
      case 'key': {
        ctx.fillStyle = '#E6B84C';
        ctx.beginPath();
        ctx.arc(0, -ph * 0.24, pw * 0.34, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, -ph * 0.04);
        ctx.lineTo(0, ph * 0.52);
        ctx.lineTo(pw * 0.32, ph * 0.52);
        ctx.moveTo(0, ph * 0.34);
        ctx.lineTo(pw * 0.24, ph * 0.34);
        ctx.stroke();
        break;
      }
      case 'crown': {
        ctx.fillStyle = '#F2C14E';
        ctx.beginPath();
        ctx.moveTo(-pw * 0.46, ph * 0.28);
        ctx.lineTo(-pw * 0.52, -ph * 0.38);
        ctx.lineTo(-pw * 0.18, ph * 0.02);
        ctx.lineTo(0, -ph * 0.48);
        ctx.lineTo(pw * 0.18, ph * 0.02);
        ctx.lineTo(pw * 0.52, -ph * 0.38);
        ctx.lineTo(pw * 0.46, ph * 0.28);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        break;
      }
      case 'food': {
        ctx.fillStyle = '#F8F4EC';
        ctx.beginPath();
        ctx.ellipse(0, ph * 0.14, pw * 0.52, ph * 0.24, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#E58A3C';
        ctx.beginPath();
        ctx.arc(-pw * 0.12, 0, pw * 0.2, 0, Math.PI * 2);
        ctx.arc(pw * 0.14, ph * 0.02, pw * 0.18, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        break;
      }
      case 'microphone': {
        ctx.fillStyle = '#33363F';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.18, -ph * 0.14, pw * 0.36, ph * 0.62, 3);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#B8C0CC';
        ctx.beginPath();
        ctx.arc(0, -ph * 0.28, pw * 0.34, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        break;
      }
      case 'paper': {
        ctx.fillStyle = '#FCF9EE';
        ctx.beginPath();
        drawRoundedBox(ctx, -pw * 0.45, -ph * 0.48, pw * 0.9, ph * 0.96, 2);
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(-pw * 0.28, -ph * 0.22);
        ctx.lineTo(pw * 0.28, -ph * 0.22);
        ctx.moveTo(-pw * 0.28, 0);
        ctx.lineTo(pw * 0.24, 0);
        ctx.moveTo(-pw * 0.28, ph * 0.22);
        ctx.lineTo(pw * 0.18, ph * 0.22);
        ctx.stroke();
        break;
      }
    }

    ctx.restore();
  }
}

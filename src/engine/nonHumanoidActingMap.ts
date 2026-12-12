import type {
  GestureOverlayId,
  ListenerReactionId,
  PersonalityTrait,
  PropSocketId,
  StanceGaitId,
  TimingEnvelopeSample,
} from '../types/film';
import type { UniversalCreatureClass } from './conformingMeshEngine';
import { SQUASH_SPEC } from './renderParitySpec';

/**
 * INKTROPE V4 — Faz 4B Non-Humanoid & Rigid Mechanical Acting Map (Rank-0 Leaf)
 * ----------------------------------------------------------------------------
 * Stateless, deterministic acting-to-bone-delta mapper for all 6 non-humanoid
 * creature classes (`avian_winged`, `quadruped`, `amorphous_vehicle`,
 * `aquatic_fish`, `serpentine_tentacle`, `biped_tailed`) plus strict `LM-05`
 * `isRigidMechanical` chassis clamping & 14 Hz damped antenna resonance.
 *
 * Verified bone bounds (`universalCreatureRig.ts`):
 *  - `avian_winged`        : 16 bones (0..15), head = 3, wings = 4..9, legs = 10..13, tail = 14..15
 *  - `quadruped`           : 19 bones (0..18), head = 4, FL = 5..7, FR = 8..10, BL = 11..13, BR = 14..16, tail = 17..18
 *  - `amorphous_vehicle`   :  9 bones (0..8),  head = 1, skirt/tread = 2..4, lateral = 5..6, base/wheels = 7..8
 *  - `aquatic_fish`        : 11 bones (0..10), head = 0, body/tail = 1..5, fins = 6..9, jaw = 10
 *  - `serpentine_tentacle` : 16 bones (0..15), head = 0, coils = 1..9, tail = 10..15
 *  - `biped_tailed`        : 24 bones (0..23), head = 2, arms = 3..6/13..16, legs = 7..10/17..20, tail = 21..23
 */

export type NonHumanoidCreatureClass = Exclude<UniversalCreatureClass, 'humanoid'>;

export interface CreatureBoneDeltaMap {
  boneRotDeltas: Record<number, number>;
  pelvisOffsetY: number;
  squashDelta: number;
  antennaOscRad: number;
  psdDisabled: boolean;
}

const CREATURE_BONE_COUNTS: Readonly<Record<NonHumanoidCreatureClass, number>> = Object.freeze({
  avian_winged: 16,
  quadruped: 19,
  amorphous_vehicle: 9,
  aquatic_fish: 11,
  serpentine_tentacle: 16,
  biped_tailed: 24,
});

export const NON_HUMANOID_STANCE_MAP: Readonly<
  Record<NonHumanoidCreatureClass, readonly StanceGaitId[]>
> = Object.freeze({
  avian_winged: Object.freeze([
    'stand-neutral',
    'stand-heroic',
    'stand-slouched',
    'stand-alert',
    'walk-casual',
    'walk-confident',
    'walk-tired',
    'walk-sneak',
    'run-sprint',
    'run-panic',
    'jump-launch',
    'jump-air',
    'sit-on-prop',
    'sit-slouched',
    'kneel-crouch',
    'lean-forward',
    'fly-hover',
  ] as const),
  quadruped: Object.freeze([
    'stand-neutral',
    'stand-heroic',
    'stand-slouched',
    'stand-alert',
    'walk-casual',
    'walk-confident',
    'walk-tired',
    'walk-sneak',
    'run-sprint',
    'run-panic',
    'jump-launch',
    'jump-air',
    'sit-on-prop',
    'sit-slouched',
    'kneel-crouch',
    'lean-forward',
    'quad-trot',
    'quad-gallop',
  ] as const),
  amorphous_vehicle: Object.freeze([
    'stand-neutral',
    'stand-heroic',
    'stand-slouched',
    'stand-alert',
    'walk-casual',
    'walk-confident',
    'walk-tired',
    'walk-sneak',
    'run-sprint',
    'run-panic',
    'jump-launch',
    'jump-air',
    'sit-on-prop',
    'sit-slouched',
    'lean-wall',
    'lean-forward',
    'fly-hover',
  ] as const),
  aquatic_fish: Object.freeze([
    'stand-neutral',
    'stand-alert',
    'stand-slouched',
    'walk-casual',
    'walk-confident',
    'walk-tired',
    'walk-sneak',
    'run-sprint',
    'run-panic',
    'jump-launch',
    'jump-air',
    'lean-forward',
    'fly-hover',
  ] as const),
  serpentine_tentacle: Object.freeze([
    'stand-neutral',
    'stand-alert',
    'stand-slouched',
    'walk-casual',
    'walk-confident',
    'walk-tired',
    'walk-sneak',
    'run-sprint',
    'run-panic',
    'jump-launch',
    'sit-on-prop',
    'sit-slouched',
    'kneel-crouch',
    'lean-forward',
  ] as const),
  biped_tailed: Object.freeze([
    'stand-neutral',
    'stand-heroic',
    'stand-slouched',
    'stand-alert',
    'walk-casual',
    'walk-confident',
    'walk-tired',
    'walk-sneak',
    'run-sprint',
    'run-panic',
    'jump-launch',
    'jump-air',
    'sit-on-prop',
    'sit-slouched',
    'kneel-crouch',
    'lean-wall',
    'lean-forward',
  ] as const),
});

export const NON_HUMANOID_GESTURE_MAP: Readonly<
  Record<NonHumanoidCreatureClass, readonly GestureOverlayId[]>
> = Object.freeze({
  avian_winged: Object.freeze([
    'wing-point',
    'wing-flap',
    'wing-tuck',
    'beak-peck',
    'point-at-target',
    'shrug',
    'crossed-arms',
    'startled-recoil',
    'bow',
    'fall-comedic',
    'wave-greet',
    'hands-up',
    'clap',
    'fist-pump',
    'think-chin',
    'peek-around',
    'salute',
    'beckon',
    'push-away',
    'celebrate',
    'shiver',
    'pant-exhausted',
    'double-take-snap',
    'recoil-step',
  ] as const),
  quadruped: Object.freeze([
    'point-at-target',
    'shrug',
    'head-scratch',
    'startled-recoil',
    'bow',
    'fall-comedic',
    'wave-greet',
    'hands-up',
    'fist-pump',
    'think-chin',
    'peek-around',
    'beckon',
    'push-away',
    'celebrate',
    'shiver',
    'pant-exhausted',
    'beak-peck',
    'double-take-snap',
    'recoil-step',
  ] as const),
  amorphous_vehicle: Object.freeze([
    'point-at-target',
    'shrug',
    'startled-recoil',
    'bow',
    'fall-comedic',
    'wave-greet',
    'hands-up',
    'celebrate',
    'shiver',
    'pant-exhausted',
    'peek-around',
    'push-away',
    'double-take-snap',
    'recoil-step',
    'tip-hat',
    'adjust-glasses',
  ] as const),
  aquatic_fish: Object.freeze([
    'startled-recoil',
    'bow',
    'fall-comedic',
    'wave-greet',
    'celebrate',
    'shiver',
    'pant-exhausted',
    'beak-peck',
    'double-take-snap',
    'peek-around',
    'push-away',
  ] as const),
  serpentine_tentacle: Object.freeze([
    'point-at-target',
    'startled-recoil',
    'bow',
    'fall-comedic',
    'wave-greet',
    'beckon',
    'celebrate',
    'shiver',
    'pant-exhausted',
    'beak-peck',
    'double-take-snap',
    'peek-around',
    'recoil-step',
  ] as const),
  biped_tailed: Object.freeze([
    'point-at-target',
    'shrug',
    'crossed-arms',
    'facepalm',
    'head-scratch',
    'startled-recoil',
    'bow',
    'fall-comedic',
    'wave-greet',
    'hands-up',
    'clap',
    'fist-pump',
    'think-chin',
    'peek-around',
    'salute',
    'beckon',
    'push-away',
    'celebrate',
    'shiver',
    'pant-exhausted',
    'adjust-glasses',
    'tip-hat',
    'double-take-snap',
    'wipe-brow',
    'recoil-step',
  ] as const),
});

export const CREATURE_SOCKET_BONE_MAP: Readonly<
  Record<
    NonHumanoidCreatureClass,
    {
      headBoneIdx: number;
      primaryLimbBoneIdx: number;
      tailBoneIndices: readonly number[];
      propSocket: PropSocketId;
    }
  >
> = Object.freeze({
  avian_winged: Object.freeze({
    headBoneIdx: 3,
    primaryLimbBoneIdx: 6,
    tailBoneIndices: Object.freeze([14, 15] as const),
    propSocket: 'beak_socket',
  }),
  quadruped: Object.freeze({
    headBoneIdx: 4,
    primaryLimbBoneIdx: 7,
    tailBoneIndices: Object.freeze([17, 18] as const),
    propSocket: 'muzzle_socket',
  }),
  amorphous_vehicle: Object.freeze({
    headBoneIdx: 1,
    primaryLimbBoneIdx: 6,
    tailBoneIndices: Object.freeze([2, 3, 4] as const),
    propSocket: 'body_cushion',
  }),
  aquatic_fish: Object.freeze({
    headBoneIdx: 0,
    primaryLimbBoneIdx: 6,
    tailBoneIndices: Object.freeze([3, 4, 5] as const),
    propSocket: 'muzzle_socket',
  }),
  serpentine_tentacle: Object.freeze({
    headBoneIdx: 0,
    primaryLimbBoneIdx: 4,
    tailBoneIndices: Object.freeze([10, 11, 12, 13, 14, 15] as const),
    propSocket: 'muzzle_socket',
  }),
  biped_tailed: Object.freeze({
    headBoneIdx: 2,
    primaryLimbBoneIdx: 16,
    tailBoneIndices: Object.freeze([21, 22, 23] as const),
    propSocket: 'hand_r',
  }),
});

const RIGID_ORGANIC_BEND_MAX_RAD = 0.04;
const RIGID_CHASSIS_TILT_MAX_RAD = 0.18;
const RIGID_ANTENNA_FREQ_HZ = 14;
const RIGID_ANTENNA_ZETA = 0.35;
const MAX_BONE_ROT_RAD = 1.65;

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clampSquashDelta(raw: number): number {
  return clamp(raw, SQUASH_SPEC.MIN_Y - 1, SQUASH_SPEC.MAX_Y - 1);
}

function addBoneDelta(
  deltas: Record<number, number>,
  boneIdx: number,
  boneCount: number,
  deltaRad: number
): void {
  if (boneIdx < 0 || boneIdx >= boneCount || !Number.isFinite(deltaRad)) return;
  const next = (deltas[boneIdx] ?? 0) + deltaRad;
  deltas[boneIdx] = clamp(next, -MAX_BONE_ROT_RAD, MAX_BONE_ROT_RAD);
}

function resolvePersonalityMods(personality?: PersonalityTrait): {
  ampScale: number;
  freqScale: number;
  postureBias: number;
  jitterAmp: number;
} {
  switch (personality) {
    case 'energetic':
      return { ampScale: 1.22, freqScale: 1.18, postureBias: -0.04, jitterAmp: 0.02 };
    case 'melancholic':
      return { ampScale: 0.78, freqScale: 0.82, postureBias: 0.09, jitterAmp: 0.0 };
    case 'pompous':
      return { ampScale: 1.08, freqScale: 0.94, postureBias: -0.11, jitterAmp: 0.0 };
    case 'nervous':
      return { ampScale: 1.12, freqScale: 1.25, postureBias: 0.05, jitterAmp: 0.045 };
    case 'stoic':
      return { ampScale: 0.62, freqScale: 0.85, postureBias: -0.02, jitterAmp: 0.0 };
    case 'mischievous':
      return { ampScale: 1.15, freqScale: 1.10, postureBias: 0.06, jitterAmp: 0.015 };
    case 'klutzy':
      return { ampScale: 1.20, freqScale: 1.05, postureBias: 0.07, jitterAmp: 0.03 };
    default:
      return { ampScale: 1.0, freqScale: 1.0, postureBias: 0.0, jitterAmp: 0.0 };
  }
}

function applyListenerReaction(
  deltas: Record<number, number>,
  boneCount: number,
  headBoneIdx: number,
  neckBoneIdx: number,
  tailIndices: readonly number[],
  reaction: ListenerReactionId | undefined,
  t: number,
  u: number,
  ampScale: number
): number {
  if (!reaction) return 0;
  let extraSquash = 0;
  switch (reaction) {
    case 'listen-attentive':
      addBoneDelta(deltas, headBoneIdx, boneCount, -0.08 * ampScale);
      if (neckBoneIdx >= 0) addBoneDelta(deltas, neckBoneIdx, boneCount, -0.04 * ampScale);
      break;
    case 'listen-nod': {
      const nod = Math.sin(t * 5.4) * 0.14 * ampScale;
      addBoneDelta(deltas, headBoneIdx, boneCount, nod);
      if (neckBoneIdx >= 0) addBoneDelta(deltas, neckBoneIdx, boneCount, nod * 0.45);
      break;
    }
    case 'listen-skeptical':
      addBoneDelta(deltas, headBoneIdx, boneCount, 0.16 * ampScale);
      break;
    case 'listen-bored':
      addBoneDelta(deltas, headBoneIdx, boneCount, 0.12 * ampScale + Math.sin(t * 1.4) * 0.04);
      if (neckBoneIdx >= 0) addBoneDelta(deltas, neckBoneIdx, boneCount, 0.06 * ampScale);
      break;
    case 'listen-flinch': {
      const flinch = -0.22 * (1 - 0.5 * u) * ampScale;
      addBoneDelta(deltas, headBoneIdx, boneCount, flinch);
      if (neckBoneIdx >= 0) addBoneDelta(deltas, neckBoneIdx, boneCount, flinch * 0.65);
      break;
    }
    case 'listen-gasp': {
      const gasp = -0.18 * ampScale;
      addBoneDelta(deltas, headBoneIdx, boneCount, gasp);
      if (neckBoneIdx >= 0) addBoneDelta(deltas, neckBoneIdx, boneCount, -0.08 * ampScale);
      extraSquash = 0.05 * (1 - 0.4 * u);
      break;
    }
    case 'listen-chuckle': {
      const chuckle = Math.sin(t * 9.5) * 0.08 * ampScale;
      addBoneDelta(deltas, headBoneIdx, boneCount, chuckle);
      for (let i = 0; i < tailIndices.length; i++) {
        addBoneDelta(deltas, tailIndices[i], boneCount, Math.sin(t * 9.5 - i * 0.5) * 0.08 * ampScale);
      }
      extraSquash = Math.abs(Math.sin(t * 9.5)) * 0.03;
      break;
    }
    case 'listen-glare':
      addBoneDelta(deltas, headBoneIdx, boneCount, 0.14 * ampScale);
      if (neckBoneIdx >= 0) addBoneDelta(deltas, neckBoneIdx, boneCount, 0.06 * ampScale);
      break;
  }
  return extraSquash;
}

function quantizeDetent(value: number, stepRad: number): number {
  if (!Number.isFinite(value) || stepRad <= 1e-6) return 0;
  return Math.round(value / stepRad) * stepRad;
}

function computeDampedAntennaOsc(
  t: number,
  u: number,
  arousal: number,
  excitation: number
): number {
  const omegaN = 2 * Math.PI * RIGID_ANTENNA_FREQ_HZ;
  const omegaD = omegaN * Math.sqrt(1 - RIGID_ANTENNA_ZETA * RIGID_ANTENNA_ZETA);
  // Deterministic envelope-coupled or cyclic impulse decay time (14 Hz, zeta = 0.35)
  const dtAnt = u > 0.001 && u < 0.999 ? u * 0.24 : (t - Math.floor(t * 2) * 0.5) + 0.012;
  const amp = clamp((0.08 + 0.14 * arousal + 0.25 * excitation), 0, 0.32);
  const osc = amp * Math.exp(-RIGID_ANTENNA_ZETA * omegaN * dtAnt) * Math.sin(omegaD * dtAnt + 0.35);
  return clamp(osc, -0.35, 0.35);
}

function applyRigidMechanicalConstraint(
  creatureClass: NonHumanoidCreatureClass,
  deltas: Record<number, number>,
  boneCount: number,
  t: number,
  u: number,
  arousal: number,
  rawSquash: number,
  rawArcLift: number
): { antennaOscRad: number; squashDelta: number; psdDisabled: boolean } {
  const rawRootTilt = deltas[0] ?? 0;
  const steppedTilt = clamp(
    quantizeDetent(rawRootTilt, 0.045),
    -RIGID_CHASSIS_TILT_MAX_RAD,
    RIGID_CHASSIS_TILT_MAX_RAD
  );
  deltas[0] = steppedTilt;

  // Strictly clamp lumbar/chest organic spine bend <= 0.04 rad (`LM-05`)
  const spineClamp = (idx: number) => {
    if (idx >= 0 && idx < boneCount && deltas[idx] !== undefined) {
      deltas[idx] = clamp(deltas[idx], -RIGID_ORGANIC_BEND_MAX_RAD, RIGID_ORGANIC_BEND_MAX_RAD);
    }
  };

  if (creatureClass === 'amorphous_vehicle') {
    spineClamp(1);
    for (let i = 2; i <= 6; i++) spineClamp(i);
    // Mechanical piston-step detents on wheel/base pivots 7..8
    for (let i = 7; i <= 8; i++) {
      if (deltas[i] !== undefined) {
        deltas[i] = clamp(quantizeDetent(deltas[i], 0.09), -0.45, 0.45);
      }
    }
  } else if (creatureClass === 'quadruped') {
    spineClamp(1);
    spineClamp(2);
    for (let i = 5; i <= 16; i++) {
      if (deltas[i] !== undefined) {
        deltas[i] = clamp(quantizeDetent(deltas[i], 0.08), -0.85, 0.85);
      }
    }
  } else if (creatureClass === 'avian_winged') {
    spineClamp(1);
    spineClamp(2);
    for (let i = 4; i <= 13; i++) {
      if (deltas[i] !== undefined) {
        deltas[i] = clamp(quantizeDetent(deltas[i], 0.08), -0.95, 0.95);
      }
    }
  } else if (creatureClass === 'biped_tailed') {
    spineClamp(1);
    spineClamp(11);
    spineClamp(12);
    for (let i = 3; i <= 10; i++) {
      if (deltas[i] !== undefined) {
        deltas[i] = clamp(quantizeDetent(deltas[i], 0.08), -1.1, 1.1);
      }
    }
  } else {
    for (let i = 1; i < boneCount; i++) {
      spineClamp(i);
    }
  }

  const excitation = Math.abs(rawRootTilt) + Math.abs(rawSquash) + Math.abs(rawArcLift);
  const antennaOscRad = computeDampedAntennaOsc(t, u, arousal, excitation);
  return {
    antennaOscRad,
    squashDelta: 0,
    psdDisabled: true,
  };
}

function evaluateAvianWinged(
  deltas: Record<number, number>,
  boneCount: number,
  stance: StanceGaitId,
  gesture: GestureOverlayId,
  u: number,
  uLag: number,
  arcLift: number,
  t: number,
  amp: number,
  freqScale: number,
  postureBias: number,
  valence: number,
  arousal: number
): number {
  let pelvisOffsetY = arcLift * 0.14;
  addBoneDelta(deltas, 0, boneCount, postureBias * 0.6);

  // Stance pass
  if (stance === 'fly-hover') {
    const ph = t * 8.4 * freqScale;
    const flap = Math.sin(ph) * 0.56 * amp;
    const fold = Math.cos(ph) * 0.34 * amp;
    const tip = Math.sin(ph - 0.85) * 0.28 * amp;
    addBoneDelta(deltas, 4, boneCount, -flap);
    addBoneDelta(deltas, 5, boneCount, -fold);
    addBoneDelta(deltas, 6, boneCount, -tip);
    addBoneDelta(deltas, 7, boneCount, flap);
    addBoneDelta(deltas, 8, boneCount, fold);
    addBoneDelta(deltas, 9, boneCount, tip);
    addBoneDelta(deltas, 10, boneCount, 0.24);
    addBoneDelta(deltas, 11, boneCount, -0.34);
    addBoneDelta(deltas, 12, boneCount, 0.24);
    addBoneDelta(deltas, 13, boneCount, -0.34);
    addBoneDelta(deltas, 14, boneCount, Math.sin(ph - 0.5) * 0.12);
    addBoneDelta(deltas, 15, boneCount, Math.sin(ph - 1.1) * 0.16);
    pelvisOffsetY += 0.08 + Math.cos(ph) * 0.03 * amp;
  } else if (
    stance === 'walk-casual' ||
    stance === 'walk-confident' ||
    stance === 'walk-tired' ||
    stance === 'walk-sneak' ||
    stance === 'run-sprint' ||
    stance === 'run-panic'
  ) {
    // Bipedal waddle
    const speed =
      stance === 'run-sprint' || stance === 'run-panic'
        ? 9.4
        : stance === 'walk-sneak'
          ? 4.0
          : stance === 'walk-tired'
            ? 4.4
            : 6.2;
    const ph = t * speed * freqScale;
    const waddleRoll = Math.sin(ph) * 0.09 * amp;
    const legSwing = Math.sin(ph) * (stance.startsWith('run') ? 0.42 : 0.28) * amp;
    addBoneDelta(deltas, 0, boneCount, waddleRoll);
    addBoneDelta(deltas, 10, boneCount, legSwing);
    addBoneDelta(deltas, 11, boneCount, -Math.max(0, legSwing) * 0.55);
    addBoneDelta(deltas, 12, boneCount, -legSwing);
    addBoneDelta(deltas, 13, boneCount, -Math.max(0, -legSwing) * 0.55);
    // Semi-tucked wings
    addBoneDelta(deltas, 4, boneCount, 0.18);
    addBoneDelta(deltas, 5, boneCount, 0.22);
    addBoneDelta(deltas, 7, boneCount, -0.18);
    addBoneDelta(deltas, 8, boneCount, -0.22);
    addBoneDelta(deltas, 14, boneCount, Math.sin(ph - 0.4) * 0.10);
    addBoneDelta(deltas, 15, boneCount, Math.sin(ph - 0.9) * 0.12);
    pelvisOffsetY += Math.abs(Math.sin(ph)) * 0.025 * amp;
  } else if (stance === 'jump-launch' || stance === 'jump-air' || stance === 'stand-alert') {
    // Hop / alert flare
    const isAir = stance === 'jump-air' || arcLift > 0.05;
    const crouch = isAir ? -0.18 : 0.34;
    addBoneDelta(deltas, 10, boneCount, crouch);
    addBoneDelta(deltas, 11, boneCount, -crouch * 1.35);
    addBoneDelta(deltas, 12, boneCount, crouch);
    addBoneDelta(deltas, 13, boneCount, -crouch * 1.35);
    const flare = isAir ? 0.38 : 0.22;
    addBoneDelta(deltas, 4, boneCount, -flare * amp);
    addBoneDelta(deltas, 7, boneCount, flare * amp);
    addBoneDelta(deltas, 14, boneCount, -0.16);
    addBoneDelta(deltas, 15, boneCount, -0.20);
    if (stance === 'jump-launch') pelvisOffsetY -= 0.06;
    if (stance === 'jump-air') pelvisOffsetY += 0.12;
  } else {
    // Perch (`sit-*`, `stand-neutral`, `stand-slouched`, `kneel-crouch`, `lean-*`, `stand-heroic`)
    const isSlouch = stance === 'stand-slouched' || stance === 'sit-slouched';
    const isSit = stance === 'sit-on-prop' || stance === 'sit-slouched' || stance === 'kneel-crouch';
    if (isSit) {
      addBoneDelta(deltas, 10, boneCount, 0.28);
      addBoneDelta(deltas, 11, boneCount, -0.52);
      addBoneDelta(deltas, 12, boneCount, 0.28);
      addBoneDelta(deltas, 13, boneCount, -0.52);
      pelvisOffsetY -= 0.10;
    }
    if (stance === 'stand-heroic') {
      addBoneDelta(deltas, 0, boneCount, -0.08);
      addBoneDelta(deltas, 1, boneCount, -0.06);
    } else if (isSlouch || stance === 'lean-forward') {
      addBoneDelta(deltas, 0, boneCount, 0.14);
      addBoneDelta(deltas, 1, boneCount, 0.08);
    }
    // Folded wings + tail perch balance
    addBoneDelta(deltas, 4, boneCount, 0.24);
    addBoneDelta(deltas, 5, boneCount, 0.32);
    addBoneDelta(deltas, 7, boneCount, -0.24);
    addBoneDelta(deltas, 8, boneCount, -0.32);
    addBoneDelta(deltas, 14, boneCount, 0.16);
    addBoneDelta(deltas, 15, boneCount, 0.22);
  }

  // Gesture pass
  const gAmp = u * amp;
  switch (gesture) {
    case 'wing-point':
    case 'point-at-target':
    case 'beckon':
    case 'salute': {
      addBoneDelta(deltas, 7, boneCount, -0.68 * gAmp);
      addBoneDelta(deltas, 8, boneCount, -0.24 * gAmp);
      addBoneDelta(deltas, 9, boneCount, -0.14 * gAmp);
      addBoneDelta(deltas, 4, boneCount, 0.28 * gAmp);
      addBoneDelta(deltas, 3, boneCount, -0.10 * uLag);
      break;
    }
    case 'wing-flap':
    case 'hands-up':
    case 'celebrate':
    case 'fist-pump':
    case 'clap': {
      const wave = Math.sin(t * 10.5 * freqScale) * 0.42 * gAmp;
      addBoneDelta(deltas, 4, boneCount, -0.45 * gAmp + wave);
      addBoneDelta(deltas, 5, boneCount, -0.28 * gAmp + wave * 0.6);
      addBoneDelta(deltas, 6, boneCount, -0.20 * gAmp);
      addBoneDelta(deltas, 7, boneCount, 0.45 * gAmp - wave);
      addBoneDelta(deltas, 8, boneCount, 0.28 * gAmp - wave * 0.6);
      addBoneDelta(deltas, 9, boneCount, 0.20 * gAmp);
      addBoneDelta(deltas, 3, boneCount, -0.16 * uLag);
      addBoneDelta(deltas, 14, boneCount, -0.14 * gAmp);
      addBoneDelta(deltas, 15, boneCount, -0.18 * gAmp);
      break;
    }
    case 'wing-tuck':
    case 'crossed-arms':
    case 'shrug':
    case 'shiver': {
      const shiv = gesture === 'shiver' ? Math.sin(t * 24) * 0.08 * amp : 0;
      addBoneDelta(deltas, 4, boneCount, 0.34 * gAmp + shiv);
      addBoneDelta(deltas, 5, boneCount, 0.48 * gAmp);
      addBoneDelta(deltas, 6, boneCount, 0.36 * gAmp);
      addBoneDelta(deltas, 7, boneCount, -0.34 * gAmp - shiv);
      addBoneDelta(deltas, 8, boneCount, -0.48 * gAmp);
      addBoneDelta(deltas, 9, boneCount, -0.36 * gAmp);
      addBoneDelta(deltas, 1, boneCount, 0.08 * uLag);
      break;
    }
    case 'beak-peck':
    case 'bow':
    case 'think-chin': {
      const peck = gesture === 'beak-peck' ? 0.38 : gesture === 'bow' ? 0.34 : 0.20;
      addBoneDelta(deltas, 2, boneCount, peck * 0.65 * gAmp);
      addBoneDelta(deltas, 3, boneCount, peck * gAmp);
      addBoneDelta(deltas, 14, boneCount, -0.22 * uLag);
      addBoneDelta(deltas, 15, boneCount, -0.26 * uLag);
      break;
    }
    case 'startled-recoil':
    case 'double-take-snap':
    case 'recoil-step':
    case 'fall-comedic': {
      addBoneDelta(deltas, 0, boneCount, -0.16 * gAmp);
      addBoneDelta(deltas, 2, boneCount, -0.22 * gAmp);
      addBoneDelta(deltas, 3, boneCount, -0.28 * gAmp);
      addBoneDelta(deltas, 4, boneCount, -0.38 * gAmp);
      addBoneDelta(deltas, 7, boneCount, 0.38 * gAmp);
      addBoneDelta(deltas, 14, boneCount, 0.28 * uLag);
      addBoneDelta(deltas, 15, boneCount, 0.32 * uLag);
      break;
    }
    case 'wave-greet': {
      const wv = Math.sin(t * 8.5 * freqScale) * 0.26 * gAmp;
      addBoneDelta(deltas, 7, boneCount, -0.52 * gAmp + wv);
      addBoneDelta(deltas, 8, boneCount, -0.28 * gAmp + wv * 0.5);
      addBoneDelta(deltas, 3, boneCount, -0.08 * uLag);
      break;
    }
    case 'pant-exhausted': {
      const pant = Math.sin(t * 7.2) * 0.10 * amp;
      addBoneDelta(deltas, 1, boneCount, 0.14 + pant);
      addBoneDelta(deltas, 3, boneCount, 0.18 + pant * 0.8);
      addBoneDelta(deltas, 4, boneCount, 0.26);
      addBoneDelta(deltas, 7, boneCount, -0.26);
      break;
    }
    default: {
      // Subtle expressive wing & crest accent
      addBoneDelta(deltas, 3, boneCount, Math.sin(t * 3.8) * 0.08 * gAmp);
      addBoneDelta(deltas, 4, boneCount, -0.14 * gAmp);
      addBoneDelta(deltas, 7, boneCount, 0.14 * gAmp);
      break;
    }
  }

  // Valence/arousal tail modulation
  const tailFreq = 2.6 + arousal * 3.8;
  const tailAmp = (0.06 + Math.max(0, valence) * 0.12) * amp;
  addBoneDelta(deltas, 14, boneCount, Math.sin(t * tailFreq) * tailAmp);
  addBoneDelta(deltas, 15, boneCount, Math.sin(t * tailFreq - 0.6) * tailAmp * 1.25);

  return pelvisOffsetY;
}

function evaluateQuadruped(
  deltas: Record<number, number>,
  boneCount: number,
  stance: StanceGaitId,
  gesture: GestureOverlayId,
  u: number,
  uLag: number,
  arcLift: number,
  t: number,
  amp: number,
  freqScale: number,
  postureBias: number,
  valence: number,
  arousal: number,
  quadrupedPhases?: { fl: number; br: number; fr: number; bl: number } | null
): number {
  let pelvisOffsetY = arcLift * 0.14;
  addBoneDelta(deltas, 0, boneCount, postureBias * 0.4);

  const isSeatedStance = stance === 'sit-on-prop' || stance === 'sit-slouched';
  const isMovingStance =
    stance === 'walk-casual' ||
    stance === 'walk-confident' ||
    stance === 'walk-tired' ||
    stance === 'walk-sneak' ||
    stance === 'run-sprint' ||
    stance === 'run-panic' ||
    stance === 'quad-trot' ||
    stance === 'quad-gallop';

  if (isSeatedStance) {
    // Sit-haunches (`A045_REPORT.md` §2.2)
    pelvisOffsetY -= 0.14;
    // Pitch spine 0..2 upward (-0.38 rad total)
    addBoneDelta(deltas, 0, boneCount, -0.14);
    addBoneDelta(deltas, 1, boneCount, -0.14);
    addBoneDelta(deltas, 2, boneCount, -0.10);
    // Straighten front legs 5..10 (+0.15 rad)
    addBoneDelta(deltas, 5, boneCount, 0.15);
    addBoneDelta(deltas, 6, boneCount, -0.08);
    addBoneDelta(deltas, 8, boneCount, 0.15);
    addBoneDelta(deltas, 9, boneCount, -0.08);
    // Flex back legs 11..13 & 14..16 (+1.25 rad knee fold)
    addBoneDelta(deltas, 11, boneCount, -0.68);
    addBoneDelta(deltas, 12, boneCount, 1.25);
    addBoneDelta(deltas, 13, boneCount, -0.45);
    addBoneDelta(deltas, 14, boneCount, -0.64);
    addBoneDelta(deltas, 15, boneCount, 1.20);
    addBoneDelta(deltas, 16, boneCount, -0.42);
  } else if (isMovingStance) {
    // 4-beat `L_cycle` consumption across FL (5..7), FR (8..10), BL (11..13), BR (14..16)
    const speed =
      stance === 'quad-gallop' || stance === 'run-sprint' || stance === 'run-panic'
        ? 9.2
        : stance === 'quad-trot'
          ? 7.0
          : stance === 'walk-sneak'
            ? 3.8
            : 5.2;
    const baseCyc = (t * speed * freqScale) / (Math.PI * 2);
    const fl = quadrupedPhases ? quadrupedPhases.fl : baseCyc;
    const br = quadrupedPhases ? quadrupedPhases.br : baseCyc + 0.25;
    const fr = quadrupedPhases ? quadrupedPhases.fr : baseCyc + 0.5;
    const bl = quadrupedPhases ? quadrupedPhases.bl : baseCyc + 0.75;

    const strideAmp =
      stance === 'quad-gallop' || stance === 'run-sprint' || stance === 'run-panic'
        ? 0.44
        : stance === 'walk-sneak'
          ? 0.22
          : 0.32;

    const driveLimb = (hipIdx: number, kneeIdx: number, pawIdx: number, phaseNorm: number, isFront: boolean) => {
      const rad = phaseNorm * Math.PI * 2;
      const swing = Math.sin(rad) * strideAmp * amp;
      const lift = Math.max(0, Math.cos(rad)) * strideAmp * 0.85 * amp;
      addBoneDelta(deltas, hipIdx, boneCount, swing);
      addBoneDelta(deltas, kneeIdx, boneCount, isFront ? -lift : lift);
      addBoneDelta(deltas, pawIdx, boneCount, -swing * 0.4 + lift * 0.35);
    };

    driveLimb(5, 6, 7, fl, true);
    driveLimb(8, 9, 10, fr, true);
    driveLimb(11, 12, 13, bl, false);
    driveLimb(14, 15, 16, br, false);

    const spineWave = fl * Math.PI * 2;
    addBoneDelta(deltas, 0, boneCount, Math.sin(spineWave) * 0.07 * amp);
    addBoneDelta(deltas, 1, boneCount, Math.sin(spineWave - 0.55) * 0.08 * amp);
    addBoneDelta(deltas, 2, boneCount, Math.sin(spineWave - 1.10) * 0.07 * amp);
    addBoneDelta(deltas, 3, boneCount, Math.sin(spineWave - 1.45) * 0.05 * amp);
    addBoneDelta(deltas, 4, boneCount, Math.sin(spineWave - 1.75) * 0.05 * amp);
    pelvisOffsetY += Math.abs(Math.sin(spineWave)) * 0.03 * amp;
  } else if (stance === 'kneel-crouch' || stance === 'lean-forward') {
    pelvisOffsetY -= 0.08;
    addBoneDelta(deltas, 1, boneCount, 0.14);
    addBoneDelta(deltas, 5, boneCount, 0.28);
    addBoneDelta(deltas, 6, boneCount, -0.45);
    addBoneDelta(deltas, 8, boneCount, 0.28);
    addBoneDelta(deltas, 9, boneCount, -0.45);
    addBoneDelta(deltas, 11, boneCount, -0.26);
    addBoneDelta(deltas, 12, boneCount, 0.42);
    addBoneDelta(deltas, 14, boneCount, -0.26);
    addBoneDelta(deltas, 15, boneCount, 0.42);
  } else if (stance === 'jump-launch' || stance === 'jump-air') {
    const isAir = stance === 'jump-air' || arcLift > 0.05;
    if (isAir) {
      pelvisOffsetY += 0.12;
      addBoneDelta(deltas, 0, boneCount, -0.18);
      addBoneDelta(deltas, 5, boneCount, -0.42);
      addBoneDelta(deltas, 8, boneCount, -0.38);
      addBoneDelta(deltas, 11, boneCount, 0.42);
      addBoneDelta(deltas, 14, boneCount, 0.38);
    } else {
      pelvisOffsetY -= 0.07;
      addBoneDelta(deltas, 0, boneCount, 0.14);
      addBoneDelta(deltas, 5, boneCount, 0.24);
      addBoneDelta(deltas, 6, boneCount, -0.42);
      addBoneDelta(deltas, 11, boneCount, -0.26);
      addBoneDelta(deltas, 12, boneCount, 0.44);
    }
  } else if (stance === 'stand-alert' || stance === 'stand-heroic') {
    addBoneDelta(deltas, 2, boneCount, -0.12);
    addBoneDelta(deltas, 3, boneCount, -0.08);
    addBoneDelta(deltas, 4, boneCount, -0.08);
  } else if (stance === 'stand-slouched') {
    addBoneDelta(deltas, 1, boneCount, 0.10);
    addBoneDelta(deltas, 3, boneCount, 0.12);
    addBoneDelta(deltas, 4, boneCount, 0.14);
  }

  // Gesture pass
  const gAmp = u * amp;
  const lagAmp = uLag * amp;
  switch (gesture) {
    case 'bow': {
      // Play-bow: drop chest (1, 2) and splay front elbows (5..10) forward while hind legs stay up
      addBoneDelta(deltas, 1, boneCount, 0.28 * gAmp);
      addBoneDelta(deltas, 2, boneCount, 0.22 * gAmp);
      addBoneDelta(deltas, 4, boneCount, -0.26 * lagAmp);
      addBoneDelta(deltas, 5, boneCount, -0.46 * gAmp);
      addBoneDelta(deltas, 6, boneCount, 0.38 * gAmp);
      addBoneDelta(deltas, 8, boneCount, -0.44 * gAmp);
      addBoneDelta(deltas, 9, boneCount, 0.36 * gAmp);
      addBoneDelta(deltas, 11, boneCount, 0.14 * gAmp);
      addBoneDelta(deltas, 14, boneCount, 0.14 * gAmp);
      break;
    }
    case 'hands-up':
    case 'wave-greet':
    case 'celebrate':
    case 'fist-pump':
    case 'salute':
    case 'beckon':
    case 'point-at-target': {
      // Beg-paws / rear upright on hind haunches (`-0.72 rad` across spine 0..2)
      addBoneDelta(deltas, 0, boneCount, -0.28 * gAmp);
      addBoneDelta(deltas, 1, boneCount, -0.26 * gAmp);
      addBoneDelta(deltas, 2, boneCount, -0.18 * lagAmp);
      addBoneDelta(deltas, 11, boneCount, 0.34 * gAmp);
      addBoneDelta(deltas, 12, boneCount, 0.42 * gAmp);
      addBoneDelta(deltas, 14, boneCount, 0.34 * gAmp);
      addBoneDelta(deltas, 15, boneCount, 0.42 * gAmp);
      const paddle = Math.sin(t * 7.8 * freqScale) * 0.24 * gAmp;
      addBoneDelta(deltas, 5, boneCount, -0.48 * gAmp + paddle);
      addBoneDelta(deltas, 6, boneCount, 0.38 * gAmp);
      addBoneDelta(deltas, 8, boneCount, -0.48 * gAmp - (gesture === 'point-at-target' ? 0 : paddle));
      addBoneDelta(deltas, 9, boneCount, 0.38 * gAmp);
      break;
    }
    case 'beak-peck':
    case 'head-scratch':
    case 'think-chin': {
      // Sniff-ground: lower neck/head (2, 3, 4) + 6 Hz nose sniff oscillation
      const sniff = Math.sin(2 * Math.PI * 6 * t) * 0.09 * lagAmp;
      addBoneDelta(deltas, 2, boneCount, 0.32 * gAmp);
      addBoneDelta(deltas, 3, boneCount, 0.28 * lagAmp);
      addBoneDelta(deltas, 4, boneCount, 0.24 * lagAmp + sniff);
      break;
    }
    case 'startled-recoil':
    case 'double-take-snap':
    case 'recoil-step':
    case 'fall-comedic': {
      addBoneDelta(deltas, 0, boneCount, -0.16 * gAmp);
      addBoneDelta(deltas, 3, boneCount, -0.22 * lagAmp);
      addBoneDelta(deltas, 4, boneCount, -0.28 * lagAmp);
      addBoneDelta(deltas, 5, boneCount, -0.28 * gAmp);
      addBoneDelta(deltas, 8, boneCount, -0.28 * gAmp);
      pelvisOffsetY += 0.06 * gAmp;
      break;
    }
    case 'shiver':
    case 'pant-exhausted': {
      const rate = gesture === 'shiver' ? 22 : 7.5;
      const osc = Math.sin(t * rate) * (gesture === 'shiver' ? 0.07 : 0.11) * amp;
      addBoneDelta(deltas, 1, boneCount, osc);
      addBoneDelta(deltas, 3, boneCount, 0.16 * lagAmp + osc * 0.6);
      addBoneDelta(deltas, 4, boneCount, 0.18 * lagAmp + osc);
      break;
    }
    default: {
      addBoneDelta(deltas, 4, boneCount, Math.sin(t * 3.4) * 0.07 * lagAmp);
      break;
    }
  }

  // Tail wag (`17, 18`) driven by (valence, arousal)
  const wagFreq = 3.0 + arousal * 5.2 + (gesture === 'bow' || gesture === 'celebrate' ? 2.5 : 0);
  const wagAmp = (0.12 + Math.max(-0.2, valence) * 0.22 + arousal * 0.10) * amp;
  addBoneDelta(deltas, 17, boneCount, Math.sin(t * wagFreq) * wagAmp);
  addBoneDelta(deltas, 18, boneCount, Math.sin(t * wagFreq - 0.65) * wagAmp * 1.28);

  return pelvisOffsetY;
}

function evaluateAmorphousVehicle(
  deltas: Record<number, number>,
  boneCount: number,
  stance: StanceGaitId,
  gesture: GestureOverlayId,
  u: number,
  uLag: number,
  arcLift: number,
  t: number,
  amp: number,
  freqScale: number,
  postureBias: number,
  arousal: number
): number {
  let pelvisOffsetY = arcLift * 0.15;
  const isMoving =
    stance.startsWith('walk-') ||
    stance.startsWith('run-') ||
    stance === 'fly-hover' ||
    stance === 'jump-launch' ||
    stance === 'jump-air';

  // Core lean (bone 0) & cranial nod (bone 1)
  const leanDir =
    stance === 'lean-forward' || stance === 'run-sprint'
      ? 0.16
      : stance === 'lean-wall' || stance === 'stand-slouched'
        ? -0.10
        : postureBias;
  addBoneDelta(deltas, 0, boneCount, clamp(leanDir, -0.22, 0.22));
  addBoneDelta(deltas, 1, boneCount, Math.sin(t * 3.0 * freqScale) * 0.08 * amp);

  if (isMoving) {
    const freq = stance.startsWith('run') ? 11.5 : 6.8;
    const ph = t * freq * freqScale;
    addBoneDelta(deltas, 0, boneCount, Math.sin(ph) * 0.08 * amp);
    // Skirt/hem ripple on 2, 3, 4
    addBoneDelta(deltas, 2, boneCount, Math.sin(ph) * 0.16 * amp);
    addBoneDelta(deltas, 3, boneCount, Math.sin(ph - 0.6) * 0.14 * amp);
    addBoneDelta(deltas, 4, boneCount, Math.sin(ph - 1.2) * 0.16 * amp);
    // Lateral edge-pulse on 5, 6
    addBoneDelta(deltas, 5, boneCount, Math.sin(ph + 0.4) * 0.14 * amp);
    addBoneDelta(deltas, 6, boneCount, -Math.sin(ph + 0.4) * 0.14 * amp);
    // Base/wheels 7, 8 spin/oscillate when moving
    addBoneDelta(deltas, 7, boneCount, Math.sin(ph * 1.4) * 0.26 * amp);
    addBoneDelta(deltas, 8, boneCount, Math.cos(ph * 1.4) * 0.26 * amp);
    pelvisOffsetY += Math.abs(Math.sin(ph)) * 0.024 * amp;
  } else {
    // Grounded stationary (`7, 8` stay `0`), gentle skirt/lateral breathing
    addBoneDelta(deltas, 2, boneCount, Math.sin(t * 2.6) * 0.06 * amp);
    addBoneDelta(deltas, 3, boneCount, Math.sin(t * 2.6 - 0.5) * 0.05 * amp);
    addBoneDelta(deltas, 4, boneCount, Math.sin(t * 2.6 - 1.0) * 0.06 * amp);
    addBoneDelta(deltas, 5, boneCount, Math.sin(t * 2.2) * 0.05 * amp);
    addBoneDelta(deltas, 6, boneCount, -Math.sin(t * 2.2) * 0.05 * amp);
  }

  const gAmp = u * amp;
  switch (gesture) {
    case 'bow':
    case 'tip-hat':
      addBoneDelta(deltas, 0, boneCount, 0.18 * gAmp);
      addBoneDelta(deltas, 1, boneCount, 0.26 * gAmp);
      break;
    case 'startled-recoil':
    case 'double-take-snap':
    case 'recoil-step':
    case 'fall-comedic':
      addBoneDelta(deltas, 0, boneCount, -0.20 * gAmp);
      addBoneDelta(deltas, 1, boneCount, -0.28 * gAmp);
      addBoneDelta(deltas, 5, boneCount, -0.28 * gAmp);
      addBoneDelta(deltas, 6, boneCount, 0.28 * gAmp);
      break;
    case 'celebrate':
    case 'hands-up':
    case 'wave-greet': {
      const pulse = Math.sin(t * 8.0 * freqScale) * 0.22 * gAmp;
      addBoneDelta(deltas, 1, boneCount, -0.14 * uLag);
      addBoneDelta(deltas, 5, boneCount, -0.26 * gAmp + pulse);
      addBoneDelta(deltas, 6, boneCount, 0.26 * gAmp - pulse);
      break;
    }
    case 'point-at-target':
      addBoneDelta(deltas, 6, boneCount, -0.34 * gAmp);
      addBoneDelta(deltas, 1, boneCount, -0.10 * uLag);
      break;
    case 'shiver':
    case 'pant-exhausted': {
      const s = Math.sin(t * (14 + arousal * 8)) * 0.09 * amp;
      addBoneDelta(deltas, 1, boneCount, s);
      addBoneDelta(deltas, 5, boneCount, s);
      addBoneDelta(deltas, 6, boneCount, -s);
      break;
    }
    default:
      addBoneDelta(deltas, 1, boneCount, Math.sin(t * 3.5) * 0.06 * gAmp);
      break;
  }

  return pelvisOffsetY;
}

function evaluateAquaticFish(
  deltas: Record<number, number>,
  boneCount: number,
  stance: StanceGaitId,
  gesture: GestureOverlayId,
  u: number,
  arcLift: number,
  t: number,
  amp: number,
  freqScale: number,
  arousal: number
): number {
  let pelvisOffsetY = arcLift * 0.12 + Math.sin(t * 2.1) * 0.03 * amp;
  const freq =
    (stance.startsWith('run') ? 9.5 : stance === 'walk-sneak' ? 3.8 : 5.4 + arousal * 2.2) *
    freqScale;
  const sAmp = (stance === 'stand-slouched' || stance === 'walk-tired' ? 0.09 : 0.16) * amp * (0.75 + 0.25 * u);

  // Traveling body wave 0..5
  addBoneDelta(deltas, 0, boneCount, Math.sin(t * freq) * sAmp * 0.35);
  addBoneDelta(deltas, 1, boneCount, Math.sin(t * freq - 0.55) * sAmp * 0.65);
  addBoneDelta(deltas, 2, boneCount, Math.sin(t * freq - 1.15) * sAmp * 0.95);
  addBoneDelta(deltas, 3, boneCount, Math.sin(t * freq - 1.75) * sAmp * 1.25);
  addBoneDelta(deltas, 4, boneCount, Math.sin(t * freq - 2.35) * sAmp * 1.45);
  addBoneDelta(deltas, 5, boneCount, Math.sin(t * freq - 2.95) * sAmp * 1.55);

  // Pectoral fins 6, 7 & dorsal/ventral 8, 9
  addBoneDelta(deltas, 6, boneCount, Math.sin(t * freq + 0.4) * 0.22 * amp);
  addBoneDelta(deltas, 7, boneCount, -Math.sin(t * freq + 0.4) * 0.22 * amp);
  addBoneDelta(deltas, 8, boneCount, Math.sin(t * freq - 0.8) * 0.10 * amp);
  addBoneDelta(deltas, 9, boneCount, Math.sin(t * freq - 1.2) * 0.12 * amp);

  if (gesture === 'beak-peck' || gesture === 'startled-recoil' || gesture === 'pant-exhausted' || gesture === 'celebrate') {
    addBoneDelta(deltas, 10, boneCount, (0.24 + 0.12 * Math.sin(t * 7.0)) * u * amp);
  }
  if (gesture === 'wave-greet' || gesture === 'celebrate') {
    addBoneDelta(deltas, 6, boneCount, -0.35 * u * amp);
    addBoneDelta(deltas, 7, boneCount, 0.35 * u * amp);
  }
  if (gesture === 'startled-recoil' || gesture === 'double-take-snap') {
    addBoneDelta(deltas, 0, boneCount, -0.20 * u * amp);
    addBoneDelta(deltas, 8, boneCount, -0.22 * u * amp);
  }
  if (gesture === 'bow') {
    addBoneDelta(deltas, 0, boneCount, 0.22 * u * amp);
  }

  return pelvisOffsetY;
}

function evaluateSerpentineTentacle(
  deltas: Record<number, number>,
  boneCount: number,
  stance: StanceGaitId,
  gesture: GestureOverlayId,
  u: number,
  arcLift: number,
  t: number,
  amp: number,
  freqScale: number,
  arousal: number
): number {
  const pelvisOffsetY = arcLift * 0.10;
  const freq =
    (stance.startsWith('run') ? 8.4 : stance === 'walk-sneak' ? 3.5 : 4.8 + arousal * 1.8) *
    freqScale;
  const sAmp =
    (stance === 'sit-on-prop' || stance === 'sit-slouched' ? 0.10 : 0.15) *
    amp *
    (0.75 + 0.25 * u);

  for (let i = 0; i < boneCount; i++) {
    const taper = 0.45 + (i / boneCount) * 0.75;
    addBoneDelta(deltas, i, boneCount, Math.sin(t * freq - i * 0.52) * sAmp * taper);
  }

  if (stance === 'stand-alert' || stance === 'lean-forward') {
    addBoneDelta(deltas, 0, boneCount, -0.18);
    addBoneDelta(deltas, 1, boneCount, -0.14);
  } else if (stance === 'sit-on-prop' || stance === 'sit-slouched' || stance === 'kneel-crouch') {
    for (let i = 4; i < boneCount; i++) {
      addBoneDelta(deltas, i, boneCount, (i % 2 === 0 ? 1 : -1) * 0.12);
    }
  }

  const gAmp = u * amp;
  switch (gesture) {
    case 'startled-recoil':
    case 'double-take-snap':
    case 'recoil-step':
      addBoneDelta(deltas, 0, boneCount, -0.24 * gAmp);
      addBoneDelta(deltas, 1, boneCount, -0.18 * gAmp);
      break;
    case 'bow':
    case 'beak-peck':
      addBoneDelta(deltas, 0, boneCount, 0.28 * gAmp);
      addBoneDelta(deltas, 1, boneCount, 0.18 * gAmp);
      break;
    case 'point-at-target':
    case 'wave-greet':
    case 'beckon':
    case 'celebrate':
      addBoneDelta(deltas, 0, boneCount, -0.14 * gAmp);
      addBoneDelta(deltas, 1, boneCount, Math.sin(t * 7.0 * freqScale) * 0.18 * gAmp);
      addBoneDelta(deltas, 2, boneCount, Math.sin(t * 7.0 * freqScale - 0.5) * 0.16 * gAmp);
      break;
    default:
      break;
  }

  return pelvisOffsetY;
}

function evaluateBipedTailed(
  deltas: Record<number, number>,
  boneCount: number,
  stance: StanceGaitId,
  gesture: GestureOverlayId,
  u: number,
  uLag: number,
  arcLift: number,
  t: number,
  amp: number,
  freqScale: number,
  postureBias: number,
  valence: number,
  arousal: number
): number {
  let pelvisOffsetY = arcLift * 0.15;
  addBoneDelta(deltas, 0, boneCount, postureBias * 0.5);

  const isMoving =
    stance.startsWith('walk-') || stance.startsWith('run-');
  const isSit = stance === 'sit-on-prop' || stance === 'sit-slouched' || stance === 'kneel-crouch';

  if (isMoving) {
    const freq = (stance.startsWith('run') ? 8.4 : stance === 'walk-sneak' ? 3.8 : 5.4) * freqScale;
    const ph = t * freq;
    const stride = (stance.startsWith('run') ? 0.42 : 0.28) * amp;
    addBoneDelta(deltas, 0, boneCount, Math.sin(ph) * 0.05 * amp);
    addBoneDelta(deltas, 11, boneCount, Math.sin(ph - 0.35) * 0.045 * amp);
    addBoneDelta(deltas, 1, boneCount, Math.sin(ph - 0.70) * 0.05 * amp);
    addBoneDelta(deltas, 2, boneCount, Math.sin(ph - 0.95) * 0.055 * amp);

    // Legs 7..8 (L), 9..10 (R), feet 17..20
    addBoneDelta(deltas, 7, boneCount, Math.sin(ph) * stride);
    addBoneDelta(deltas, 8, boneCount, -Math.max(0, Math.sin(ph)) * stride * 0.75);
    addBoneDelta(deltas, 9, boneCount, -Math.sin(ph) * stride);
    addBoneDelta(deltas, 10, boneCount, -Math.max(0, -Math.sin(ph)) * stride * 0.75);
    addBoneDelta(deltas, 17, boneCount, -Math.sin(ph) * 0.14 * amp);
    addBoneDelta(deltas, 19, boneCount, Math.sin(ph) * 0.14 * amp);

    // Counter-swing arms 3..6
    addBoneDelta(deltas, 3, boneCount, -Math.sin(ph) * stride * 0.6);
    addBoneDelta(deltas, 5, boneCount, Math.sin(ph) * stride * 0.6);

    // Counter-balancing tail 21..23
    addBoneDelta(deltas, 21, boneCount, -Math.sin(ph - 0.38) * 0.16 * amp);
    addBoneDelta(deltas, 22, boneCount, -Math.sin(ph - 0.76) * 0.20 * amp);
    addBoneDelta(deltas, 23, boneCount, -Math.sin(ph - 1.14) * 0.24 * amp);
    pelvisOffsetY += Math.abs(Math.sin(ph)) * 0.026 * amp;
  } else if (isSit) {
    pelvisOffsetY -= 0.14;
    addBoneDelta(deltas, 7, boneCount, -0.68);
    addBoneDelta(deltas, 8, boneCount, 1.05);
    addBoneDelta(deltas, 9, boneCount, -0.68);
    addBoneDelta(deltas, 10, boneCount, 1.05);
    addBoneDelta(deltas, 21, boneCount, 0.18);
    addBoneDelta(deltas, 22, boneCount, 0.14);
  } else if (stance === 'jump-launch' || stance === 'jump-air') {
    const isAir = stance === 'jump-air' || arcLift > 0.05;
    if (isAir) {
      pelvisOffsetY += 0.14;
      addBoneDelta(deltas, 7, boneCount, -0.34);
      addBoneDelta(deltas, 8, boneCount, 0.56);
      addBoneDelta(deltas, 9, boneCount, -0.34);
      addBoneDelta(deltas, 10, boneCount, 0.56);
      addBoneDelta(deltas, 21, boneCount, -0.22);
    } else {
      pelvisOffsetY -= 0.08;
      addBoneDelta(deltas, 7, boneCount, -0.28);
      addBoneDelta(deltas, 8, boneCount, 0.48);
      addBoneDelta(deltas, 9, boneCount, -0.28);
      addBoneDelta(deltas, 10, boneCount, 0.48);
    }
  } else if (stance === 'stand-heroic') {
    addBoneDelta(deltas, 1, boneCount, -0.10);
    addBoneDelta(deltas, 2, boneCount, -0.08);
  } else if (stance === 'stand-slouched') {
    addBoneDelta(deltas, 11, boneCount, 0.12);
    addBoneDelta(deltas, 1, boneCount, 0.12);
    addBoneDelta(deltas, 2, boneCount, 0.10);
  }

  // Gesture pass mapped onto arms [3..6, 13..16] + head [2] + tail [21..23]
  const gAmp = u * amp;
  switch (gesture) {
    case 'point-at-target':
    case 'salute':
    case 'beckon':
      addBoneDelta(deltas, 15, boneCount, -0.14 * gAmp);
      addBoneDelta(deltas, 5, boneCount, -0.82 * gAmp);
      addBoneDelta(deltas, 6, boneCount, -0.22 * gAmp);
      addBoneDelta(deltas, 16, boneCount, -0.10 * gAmp);
      break;
    case 'wave-greet': {
      const wv = Math.sin(t * 7.8 * freqScale) * 0.24 * gAmp;
      addBoneDelta(deltas, 15, boneCount, -0.16 * gAmp);
      addBoneDelta(deltas, 5, boneCount, -0.78 * gAmp);
      addBoneDelta(deltas, 6, boneCount, -0.36 * gAmp + wv);
      addBoneDelta(deltas, 16, boneCount, wv * 0.5);
      break;
    }
    case 'hands-up':
    case 'celebrate':
    case 'fist-pump':
    case 'clap':
      addBoneDelta(deltas, 13, boneCount, -0.18 * gAmp);
      addBoneDelta(deltas, 3, boneCount, -0.88 * gAmp);
      addBoneDelta(deltas, 4, boneCount, -0.24 * gAmp);
      addBoneDelta(deltas, 15, boneCount, -0.18 * gAmp);
      addBoneDelta(deltas, 5, boneCount, -0.88 * gAmp);
      addBoneDelta(deltas, 6, boneCount, -0.24 * gAmp);
      addBoneDelta(deltas, 2, boneCount, -0.14 * uLag);
      break;
    case 'crossed-arms':
    case 'shrug':
      addBoneDelta(deltas, 3, boneCount, 0.32 * gAmp);
      addBoneDelta(deltas, 4, boneCount, -0.68 * gAmp);
      addBoneDelta(deltas, 5, boneCount, 0.32 * gAmp);
      addBoneDelta(deltas, 6, boneCount, -0.68 * gAmp);
      addBoneDelta(deltas, 13, boneCount, -0.14 * gAmp);
      addBoneDelta(deltas, 15, boneCount, -0.14 * gAmp);
      break;
    case 'facepalm':
    case 'head-scratch':
    case 'think-chin':
    case 'adjust-glasses':
    case 'tip-hat':
    case 'wipe-brow':
      addBoneDelta(deltas, 5, boneCount, -0.64 * gAmp);
      addBoneDelta(deltas, 6, boneCount, -0.78 * gAmp);
      addBoneDelta(deltas, 16, boneCount, -0.20 * gAmp);
      addBoneDelta(deltas, 2, boneCount, 0.14 * uLag);
      break;
    case 'bow':
      addBoneDelta(deltas, 11, boneCount, 0.24 * gAmp);
      addBoneDelta(deltas, 1, boneCount, 0.24 * gAmp);
      addBoneDelta(deltas, 2, boneCount, 0.18 * gAmp);
      addBoneDelta(deltas, 21, boneCount, -0.22 * gAmp);
      break;
    case 'startled-recoil':
    case 'double-take-snap':
    case 'recoil-step':
    case 'fall-comedic':
      addBoneDelta(deltas, 1, boneCount, -0.22 * gAmp);
      addBoneDelta(deltas, 2, boneCount, -0.24 * gAmp);
      addBoneDelta(deltas, 3, boneCount, -0.45 * gAmp);
      addBoneDelta(deltas, 5, boneCount, -0.45 * gAmp);
      addBoneDelta(deltas, 21, boneCount, 0.26 * gAmp);
      break;
    default:
      addBoneDelta(deltas, 2, boneCount, Math.sin(t * 3.0) * 0.06 * gAmp);
      break;
  }

  // Idle/expressive tail wave 21..23
  if (!isMoving) {
    const tailFreq = 2.6 + arousal * 3.4;
    const tailAmp = (0.10 + Math.max(0, valence) * 0.12) * amp;
    addBoneDelta(deltas, 21, boneCount, Math.sin(t * tailFreq) * tailAmp);
    addBoneDelta(deltas, 22, boneCount, Math.sin(t * tailFreq - 0.38) * tailAmp * 1.25);
    addBoneDelta(deltas, 23, boneCount, Math.sin(t * tailFreq - 0.76) * tailAmp * 1.5);
  }

  return pelvisOffsetY;
}

/**
 * Pure stateless deterministic acting-to-bone-delta evaluator for non-humanoid
 * creatures and `isRigidMechanical` rigs (`LM-05`).
 */
export function evaluateNonHumanoidActingDeltas(input: {
  creatureClass: UniversalCreatureClass;
  isRigidMechanical?: boolean;
  stance: StanceGaitId;
  gesture: GestureOverlayId;
  listenerReaction?: ListenerReactionId;
  personality?: PersonalityTrait;
  env: TimingEnvelopeSample;
  valence?: number;
  arousal?: number;
  timeSec: number;
  quadrupedPhases?: { fl: number; br: number; fr: number; bl: number } | null;
}): CreatureBoneDeltaMap {
  const isRigidMechanical = Boolean(input.isRigidMechanical);
  const t = Number.isFinite(input.timeSec) ? input.timeSec : 0;
  const u = clamp(Number.isFinite(input.env.u) ? input.env.u : 0, 0, 1);
  const uLag = clamp(Number.isFinite(input.env.uLag) ? input.env.uLag : u, 0, 1);
  const rawSquash = Number.isFinite(input.env.squashDelta) ? input.env.squashDelta : 0;
  const rawArcLift = Number.isFinite(input.env.arcLift) ? input.env.arcLift : 0;
  const valence = clamp(input.valence ?? 0, -1, 1);
  const arousal = clamp(input.arousal ?? 0.5, 0, 1);
  const pMods = resolvePersonalityMods(input.personality);
  const amp = pMods.ampScale * (0.85 + 0.30 * arousal);

  if (input.creatureClass === 'humanoid') {
    return {
      boneRotDeltas: {},
      pelvisOffsetY: rawArcLift * 0.12,
      squashDelta: isRigidMechanical ? 0 : clampSquashDelta(rawSquash),
      antennaOscRad: isRigidMechanical
        ? computeDampedAntennaOsc(t, u, arousal, Math.abs(rawSquash) + Math.abs(rawArcLift))
        : 0,
      psdDisabled: isRigidMechanical,
    };
  }

  const cls: NonHumanoidCreatureClass = input.creatureClass;
  const boneCount = CREATURE_BONE_COUNTS[cls];
  const socketMeta = CREATURE_SOCKET_BONE_MAP[cls];
  const deltas: Record<number, number> = {};
  let pelvisOffsetY = 0;

  switch (cls) {
    case 'avian_winged':
      pelvisOffsetY = evaluateAvianWinged(
        deltas,
        boneCount,
        input.stance,
        input.gesture,
        u,
        uLag,
        rawArcLift,
        t,
        amp,
        pMods.freqScale,
        pMods.postureBias,
        valence,
        arousal
      );
      break;
    case 'quadruped':
      pelvisOffsetY = evaluateQuadruped(
        deltas,
        boneCount,
        input.stance,
        input.gesture,
        u,
        uLag,
        rawArcLift,
        t,
        amp,
        pMods.freqScale,
        pMods.postureBias,
        valence,
        arousal,
        input.quadrupedPhases
      );
      break;
    case 'amorphous_vehicle':
      pelvisOffsetY = evaluateAmorphousVehicle(
        deltas,
        boneCount,
        input.stance,
        input.gesture,
        u,
        uLag,
        rawArcLift,
        t,
        amp,
        pMods.freqScale,
        pMods.postureBias,
        arousal
      );
      break;
    case 'aquatic_fish':
      pelvisOffsetY = evaluateAquaticFish(
        deltas,
        boneCount,
        input.stance,
        input.gesture,
        u,
        rawArcLift,
        t,
        amp,
        pMods.freqScale,
        arousal
      );
      break;
    case 'serpentine_tentacle':
      pelvisOffsetY = evaluateSerpentineTentacle(
        deltas,
        boneCount,
        input.stance,
        input.gesture,
        u,
        rawArcLift,
        t,
        amp,
        pMods.freqScale,
        arousal
      );
      break;
    case 'biped_tailed':
      pelvisOffsetY = evaluateBipedTailed(
        deltas,
        boneCount,
        input.stance,
        input.gesture,
        u,
        uLag,
        rawArcLift,
        t,
        amp,
        pMods.freqScale,
        pMods.postureBias,
        valence,
        arousal
      );
      break;
  }

  // Nervous / klutzy micro-jitter on head bone
  if (pMods.jitterAmp > 0) {
    addBoneDelta(
      deltas,
      socketMeta.headBoneIdx,
      boneCount,
      Math.sin(t * 17.5) * pMods.jitterAmp
    );
  }

  // Listener reaction overlay
  const neckBoneIdx =
    cls === 'avian_winged'
      ? 2
      : cls === 'quadruped'
        ? 3
        : cls === 'biped_tailed'
          ? 12
          : -1;
  const reactionSquash = applyListenerReaction(
    deltas,
    boneCount,
    socketMeta.headBoneIdx,
    neckBoneIdx,
    socketMeta.tailBoneIndices,
    input.listenerReaction,
    t,
    u,
    pMods.ampScale
  );

  // Moving-hold tremor accent on head bone during snap-hold without breaking hit-stop freeze
  if (input.env.inSnapHold && !input.env.inHitStop && Number.isFinite(input.env.movingHoldTremorPx)) {
    addBoneDelta(deltas, socketMeta.headBoneIdx, boneCount, input.env.movingHoldTremorPx * 0.012);
  }

  if (isRigidMechanical) {
    const rigid = applyRigidMechanicalConstraint(
      cls,
      deltas,
      boneCount,
      t,
      u,
      arousal,
      rawSquash + reactionSquash,
      rawArcLift
    );
    return {
      boneRotDeltas: deltas,
      pelvisOffsetY: clamp(pelvisOffsetY, -0.35, 0.35),
      squashDelta: rigid.squashDelta,
      antennaOscRad: rigid.antennaOscRad,
      psdDisabled: rigid.psdDisabled,
    };
  }

  return {
    boneRotDeltas: deltas,
    pelvisOffsetY: clamp(pelvisOffsetY, -0.4, 0.4),
    squashDelta: clampSquashDelta(rawSquash + reactionSquash),
    antennaOscRad: 0,
    psdDisabled: false,
  };
}

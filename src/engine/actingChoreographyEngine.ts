import type {
  BeatEvent,
  GestureOverlayId,
  ListenerReactionId,
  PersonalityTrait,
  StanceGaitId,
  TimingBeatAction,
  TimingCurveId,
  VisemeId,
} from '../types/film';
import type { RigidAccessoryClearance } from '../types/masterRig';
import type { UniversalCreatureClass } from './conformingMeshEngine';
import type { ArticulatedCartoonPose, RiggedIKOverrides } from './cartoonMotionEngine';
import {
  evaluateQuadrupedBeatCycle,
  type TimingEnvelopeSample,
} from './timingRhythmEngine';
import {
  evaluateNonHumanoidActingDeltas,
  type CreatureBoneDeltaMap,
} from './nonHumanoidActingMap';
import { SQUASH_SPEC, unwrapAngleNear } from './renderParitySpec';

/**
 * INKTROPE V4 — Faz 4B Acting Choreography Engine (Rank-1)
 * --------------------------------------------------------
 * Orthogonal `20 Stance x 29 Gesture x 7 Personality x 8 ListenerReaction` engine
 * with polar shoulder-arc `(r, theta)` chest-clearance interpolation (`AC-02`),
 * `RIGID_ACCESSORY` glasses/hat clearance (`LM-08`), `reservedSockets` catch lock,
 * deterministic `FacialCueEvent` evaluation (`double-blink`, `target-locked`, 3-stage `sigh`),
 * dialogue syllable/punctuation beat extraction, and non-humanoid delegation (`LM-05`).
 *
 * Single Envelope Consumer (`AC-01`): consumes `TimingEnvelopeSample` directly from
 * `timingRhythmEngine.ts` — zero private `easeOutBack` or `0.04 * sin` hold multipliers.
 */

export interface FacialCueOutput {
  blinkOverride: number | null;
  gazeLockMode: 'auto' | 'target-locked';
  eyeWide: number;
  browTilt: number;
  sighShoulderDelta: number;
  sighSquashDelta: number;
  sighMouthOpen: number;
  sighEyeSquint: number;
}

export interface ActingChoreographyInput {
  actorId: string;
  shotId: string;
  creatureClass?: UniversalCreatureClass;
  isRigidMechanical?: boolean;
  stance: StanceGaitId;
  gesture: GestureOverlayId;
  personality?: PersonalityTrait;
  listenerReaction?: ListenerReactionId;
  env: TimingEnvelopeSample;
  tSec: number;
  facing: 1 | -1;
  boundsW: number;
  boundsH: number;
  shoulderLeftPos: { x: number; y: number };
  shoulderRightPos: { x: number; y: number };
  chestCenterPos: { x: number; y: number };
  torsoRadiusPx: number;
  accessoryClearance?: RigidAccessoryClearance | null;
  reservedSockets?: { left: boolean; right: boolean };
  activeBeat?: BeatEvent | null;
  prevGesture?: GestureOverlayId;
  seatTopOffsetNorm?: number;
}

export interface ActingChoreographyOutput {
  poseDelta: Partial<ArticulatedCartoonPose>;
  ikOverrides: RiggedIKOverrides;
  maxTorsoRad: number;
  minSafeLegDistRatio: number;
  maxLegUpRad: number;
  maxWorldKneeRad: number;
  facialCue: FacialCueOutput;
  nonHumanoidDeltas: CreatureBoneDeltaMap | null;
}

const DOUBLE_BLINK_CLOSE_1_SEC = 0.11;
const DOUBLE_BLINK_OPEN_GAP_SEC = 0.08;
const DOUBLE_BLINK_CLOSE_2_SEC = 0.095;

const SIGH_LIFT_END_SEC = 0.28;
const SIGH_HOLD_END_SEC = 0.36;
const SIGH_SLUMP_END_SEC = 0.81;
const SIGH_EXP_RATE = 3.2;

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return clamp(v, 0, 1);
}

function fnv1a32(...parts: string[]): number {
  let hash = 0x811c9dc5;
  for (let p = 0; p < parts.length; p++) {
    const s = parts[p];
    for (let i = 0; i < s.length; i++) {
      hash ^= s.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193);
    }
    hash ^= 0xff;
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/**
 * Polar shoulder-arc `(r, theta)` target interpolation (`AC-02`, `LM-08`).
 * Converts `baseHand` and `targetHand` relative to `shoulder` into polar coordinates,
 * unwraps angles continuously, adds a smooth outward clearance arc bump on `sin(pi * u)`,
 * and strictly enforces `dist(hand, chestCenter) >= minClearanceRadius` across `0 <= u <= 1`
 * so arms never clip through the chest or chin.
 */
export function evaluatePolarShoulderArcTarget(
  baseHand: { x: number; y: number },
  targetHand: { x: number; y: number },
  shoulder: { x: number; y: number },
  chestCenter: { x: number; y: number },
  minClearanceRadius: number,
  u: number,
  refTheta?: number
): { x: number; y: number; theta: number; r: number } {
  const safeU = Number.isFinite(u) ? u : 1;
  const uBell = Math.sin(Math.PI * clamp01(safeU));
  const clearance = Math.max(0, Number.isFinite(minClearanceRadius) ? minClearanceRadius : 0);

  const dx0 = baseHand.x - shoulder.x;
  const dy0 = baseHand.y - shoulder.y;
  const dx1 = targetHand.x - shoulder.x;
  const dy1 = targetHand.y - shoulder.y;

  const r0 = Math.hypot(dx0, dy0);
  const r1 = Math.hypot(dx1, dy1);

  const fallbackTheta =
    refTheta !== undefined && Number.isFinite(refTheta) ? refTheta : Math.PI * 0.5;
  const rawTheta0 = r0 > 1e-6 ? Math.atan2(dy0, dx0) : fallbackTheta;
  const rawTheta1 = r1 > 1e-6 ? Math.atan2(dy1, dx1) : rawTheta0;

  const theta0 =
    refTheta !== undefined && Number.isFinite(refTheta)
      ? unwrapAngleNear(rawTheta0, refTheta)
      : rawTheta0;
  const theta1 = unwrapAngleNear(rawTheta1, theta0);

  const theta = theta0 + (theta1 - theta0) * safeU;
  const dTheta = Math.abs(theta1 - theta0);

  // Estimate chord midpoint clearance deficit against chestCenter to add a smooth outward arc bump
  const midX = (baseHand.x + targetHand.x) * 0.5;
  const midY = (baseHand.y + targetHand.y) * 0.5;
  const midChestDist = Math.hypot(midX - chestCenter.x, midY - chestCenter.y);
  const deficitBump = clearance > midChestDist ? clearance - midChestDist : 0;
  const sweepBump =
    dTheta > 0.25 ? Math.min(r0, r1) * 0.08 * Math.min(1, dTheta / Math.PI) : 0;
  const rBase = r0 + (r1 - r0) * safeU + (deficitBump + sweepBump) * uBell;
  const rSafe = Math.max(1e-4, rBase);

  let x = shoulder.x + Math.cos(theta) * rSafe;
  let y = shoulder.y + Math.sin(theta) * rSafe;

  // Hard radial chest-clearance projection guaranteeing dist(hand, chestCenter) >= minClearanceRadius
  if (clearance > 0) {
    const cx = x - chestCenter.x;
    const cy = y - chestCenter.y;
    const dist = Math.hypot(cx, cy);
    if (dist < clearance) {
      let nx: number;
      let ny: number;
      if (dist > 1e-5) {
        nx = cx / dist;
        ny = cy / dist;
      } else {
        const scx = shoulder.x - chestCenter.x;
        const scy = shoulder.y - chestCenter.y;
        const scLen = Math.hypot(scx, scy);
        if (scLen > 1e-5) {
          nx = scx / scLen;
          ny = scy / scLen;
        } else {
          nx = 1;
          ny = 0;
        }
      }
      const targetDist = clearance + 1e-4;
      x = chestCenter.x + nx * targetDist;
      y = chestCenter.y + ny * targetDist;
    }
  }

  const finalDx = x - shoulder.x;
  const finalDy = y - shoulder.y;
  const finalR = Math.hypot(finalDx, finalDy);
  const finalTheta =
    finalR > 1e-6 ? unwrapAngleNear(Math.atan2(finalDy, finalDx), theta) : theta;

  return { x, y, theta: finalTheta, r: finalR };
}

/**
 * Deterministic evaluator for `FacialCueSpec`:
 * - `[110 ms close, 80 ms open, 95 ms close]` `double-blink`
 * - `'target-locked'` zero-saccade guard
 * - Asymmetric 3-stage `sigh` (`0..0.28s` lift, `0.28..0.36s` apex hold, `0.36..0.81s` `exp(-3.2*u)` slump)
 */
export function evaluateFacialCueEvent(
  beat: BeatEvent | null | undefined,
  tSec: number,
  stillnessMask: number
): FacialCueOutput {
  const mask = clamp01(stillnessMask);
  const cue = beat?.faceCue;
  const gazeLockMode: 'auto' | 'target-locked' =
    cue?.gazeLockMode === 'target-locked' ? 'target-locked' : 'auto';

  if (!beat || !cue) {
    return {
      blinkOverride: null,
      gazeLockMode,
      eyeWide: 0,
      browTilt: 0,
      sighShoulderDelta: 0,
      sighSquashDelta: 0,
      sighMouthOpen: 0,
      sighEyeSquint: 0,
    };
  }

  const inBeat =
    Number.isFinite(tSec) &&
    tSec >= beat.startSec - 1e-9 &&
    tSec <= beat.endSec + 1e-9;

  if (!inBeat) {
    return {
      blinkOverride: null,
      gazeLockMode,
      eyeWide: 0,
      browTilt: 0,
      sighShoulderDelta: 0,
      sighSquashDelta: 0,
      sighMouthOpen: 0,
      sighEyeSquint: 0,
    };
  }

  const dt = Math.max(0, tSec - beat.startSec);

  let blinkOverride: number | null = null;
  if (cue.blinkMode === 'double') {
    const tGapStart = DOUBLE_BLINK_CLOSE_1_SEC;
    const tBlink2Start = DOUBLE_BLINK_CLOSE_1_SEC + DOUBLE_BLINK_OPEN_GAP_SEC;
    const tBlink2End = tBlink2Start + DOUBLE_BLINK_CLOSE_2_SEC;
    if (dt <= tGapStart) {
      blinkOverride = Math.sin((dt / DOUBLE_BLINK_CLOSE_1_SEC) * Math.PI);
    } else if (dt < tBlink2Start) {
      blinkOverride = 0;
    } else if (dt <= tBlink2End) {
      blinkOverride = Math.sin(((dt - tBlink2Start) / DOUBLE_BLINK_CLOSE_2_SEC) * Math.PI);
    } else {
      blinkOverride = 0;
    }
    blinkOverride = clamp01(blinkOverride);
  } else if (cue.blinkMode === 'single') {
    blinkOverride =
      dt <= DOUBLE_BLINK_CLOSE_1_SEC
        ? clamp01(Math.sin((dt / DOUBLE_BLINK_CLOSE_1_SEC) * Math.PI))
        : 0;
  } else if (mask === 0 && gazeLockMode === 'target-locked') {
    blinkOverride = 0;
  }

  let sighShoulderDelta = 0;
  let sighSquashDelta = 0;
  let sighMouthOpen = 0;
  let sighEyeSquint = 0;

  if (cue.sigh) {
    if (dt < SIGH_LIFT_END_SEC) {
      const p = clamp01(dt / SIGH_LIFT_END_SEC);
      const s = p * p * (3 - 2 * p);
      sighShoulderDelta = 0.08 * s;
      sighSquashDelta = 0.02 * s;
      sighMouthOpen = 0.02 * s;
      sighEyeSquint = 0.05 * s;
    } else if (dt < SIGH_HOLD_END_SEC) {
      sighShoulderDelta = 0.08;
      sighSquashDelta = 0.02;
      sighMouthOpen = 0.02;
      sighEyeSquint = 0.05;
    } else {
      const slumpDur = SIGH_SLUMP_END_SEC - SIGH_HOLD_END_SEC;
      const u = clamp01((dt - SIGH_HOLD_END_SEC) / slumpDur);
      const expNorm = (1 - Math.exp(-SIGH_EXP_RATE * u)) / (1 - Math.exp(-SIGH_EXP_RATE));
      sighShoulderDelta = 0.08 + (-0.12 - 0.08) * expNorm;
      sighSquashDelta = 0.02 + (-0.04 - 0.02) * expNorm;
      sighMouthOpen = 0.02 + (0.08 - 0.02) * expNorm;
      sighEyeSquint = 0.05 + (0.25 - 0.05) * expNorm;
    }
  }

  return {
    blinkOverride,
    gazeLockMode,
    eyeWide: clamp01(cue.eyeWide ?? 0),
    browTilt: clamp(cue.browTilt ?? 0, -1, 1),
    sighShoulderDelta,
    sighSquashDelta,
    sighMouthOpen,
    sighEyeSquint,
  };
}

interface ParsedPunctuationCue {
  posRatio: number;
  gesture: GestureOverlayId;
  action: TimingBeatAction;
  curve: TimingCurveId;
  arousal: number;
  valence: number;
  sigh: boolean;
}

function scanDialoguePunctuation(dialogueText: string): ParsedPunctuationCue[] {
  const cues: ParsedPunctuationCue[] = [];
  const text = dialogueText ?? '';
  const len = Math.max(1, text.length);

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const next = i + 1 < text.length ? text[i + 1] : '';

    if ((ch === '?' && next === '!') || (ch === '!' && next === '?')) {
      cues.push({
        posRatio: (i + 1) / len,
        gesture: 'startled-recoil',
        action: 'shock_take',
        curve: 'snap-out',
        arousal: 0.92,
        valence: -0.25,
        sigh: false,
      });
      i++;
      continue;
    }

    if (ch === '.' && next === '.' && text[i + 2] === '.') {
      cues.push({
        posRatio: (i + 1.5) / len,
        gesture: 'think-chin',
        action: 'recover',
        curve: 'slow-in-slow-out',
        arousal: 0.28,
        valence: -0.15,
        sigh: true,
      });
      i += 2;
      continue;
    }

    if (ch === '…') {
      cues.push({
        posRatio: (i + 0.5) / len,
        gesture: 'think-chin',
        action: 'recover',
        curve: 'slow-in-slow-out',
        arousal: 0.28,
        valence: -0.15,
        sigh: true,
      });
      continue;
    }

    if (ch === '?' || ch === '؟') {
      cues.push({
        posRatio: (i + 0.5) / len,
        gesture: 'shrug',
        action: 'anticipation',
        curve: 'ease-in-out',
        arousal: 0.62,
        valence: 0.05,
        sigh: false,
      });
      continue;
    }

    if (ch === '!') {
      cues.push({
        posRatio: (i + 0.5) / len,
        gesture: 'point-at-target',
        action: 'impulse',
        curve: 'snap-out',
        arousal: 0.84,
        valence: 0.35,
        sigh: false,
      });
      continue;
    }

    if (ch === '—' || (ch === '-' && next === '-')) {
      cues.push({
        posRatio: (i + 0.5) / len,
        gesture: 'double-take-snap',
        action: 'turn',
        curve: 'overshoot-settle',
        arousal: 0.72,
        valence: -0.1,
        sigh: false,
      });
      if (ch === '-') i++;
    }
  }

  return cues;
}

/**
 * Extracts deterministic dialogue-driven `BeatEvent[]` from voice energy peaks and
 * TR/EN punctuation (`?`, `?!`, `!`, `...`, `—`). Zero `Math.random()`.
 */
export function extractDialogueGestureCues(
  frames: ReadonlyArray<{ t: number; energy: number; viseme: VisemeId }>,
  dialogueText: string,
  actorId: string,
  shotStartSec = 0
): BeatEvent[] {
  const baseStart = Number.isFinite(shotStartSec) ? shotStartSec : 0;
  const punctCues = scanDialoguePunctuation(dialogueText);
  const events: BeatEvent[] = [];

  const validFrames = frames.filter(
    (f) => Number.isFinite(f.t) && Number.isFinite(f.energy)
  );

  if (validFrames.length === 0) {
    if (punctCues.length === 0) return events;
    const estDur = Math.max(0.8, dialogueText.trim().length * 0.065);
    for (let i = 0; i < punctCues.length; i++) {
      const p = punctCues[i];
      const tCenter = baseStart + clamp01(p.posRatio) * estDur;
      const startSec = Math.max(baseStart, tCenter - 0.14);
      const endSec = Math.max(startSec + 0.36, tCenter + 0.32);
      events.push({
        id: `cue-${actorId}-${i}`,
        actorId,
        startSec,
        endSec,
        gesture: p.gesture,
        valence: p.valence,
        arousal: p.arousal,
        timingSpec: {
          action: p.action,
          curve: p.curve,
          steppedFps: p.action === 'shock_take' ? 24 : 12,
        },
        faceCue: p.sigh ? { sigh: true } : undefined,
      });
    }
    return events;
  }

  const tMin = validFrames[0].t;
  const tMax = Math.max(tMin + 0.4, validFrames[validFrames.length - 1].t);
  const span = Math.max(0.4, tMax - tMin);

  // Detect energy peaks with 0.28s refractory spacing
  const peaks: Array<{ t: number; energy: number; viseme: VisemeId }> = [];
  let lastPeakT = -Infinity;
  for (let i = 0; i < validFrames.length; i++) {
    const curr = validFrames[i];
    if (curr.energy < 0.32) continue;
    const prevE = i > 0 ? validFrames[i - 1].energy : 0;
    const nextE = i + 1 < validFrames.length ? validFrames[i + 1].energy : 0;
    if (curr.energy >= prevE && curr.energy >= nextE && curr.t - lastPeakT >= 0.28) {
      peaks.push(curr);
      lastPeakT = curr.t;
    }
  }

  const usedPunct = new Uint8Array(punctCues.length);

  for (let i = 0; i < peaks.length; i++) {
    const pk = peaks[i];
    const pkRatio = clamp01((pk.t - tMin) / span);

    let bestPunctIdx = -1;
    let bestDist = 0.28;
    for (let j = 0; j < punctCues.length; j++) {
      if (usedPunct[j]) continue;
      const d = Math.abs(punctCues[j].posRatio - pkRatio);
      if (d <= bestDist) {
        bestDist = d;
        bestPunctIdx = j;
      }
    }

    let gesture: GestureOverlayId;
    let action: TimingBeatAction = 'impulse';
    let curve: TimingCurveId = 'ease-in-out';
    let arousal = clamp01(pk.energy);
    let valence = 0.1;
    let sigh = false;

    if (bestPunctIdx >= 0) {
      usedPunct[bestPunctIdx] = 1;
      const p = punctCues[bestPunctIdx];
      gesture = p.gesture;
      action = p.action;
      curve = p.curve;
      arousal = Math.max(arousal, p.arousal);
      valence = p.valence;
      sigh = p.sigh;
    } else if (pk.energy >= 0.74) {
      gesture = pk.viseme === 'OH' ? 'fist-pump' : 'point-at-target';
      action = 'impulse';
      curve = 'snap-out';
      valence = 0.28;
    } else if (pk.viseme === 'OH' || pk.viseme === 'AA') {
      gesture = 'beckon';
      action = 'impulse';
      curve = 'ease-in-out';
    } else if (pk.viseme === 'EE') {
      gesture = 'wave-greet';
      action = 'impulse';
      curve = 'ease-in-out';
    } else {
      gesture = i % 2 === 0 ? 'shrug' : 'think-chin';
      action = 'anticipation';
      curve = 'slow-in-slow-out';
    }

    const startSec = baseStart + Math.max(0, pk.t - 0.06);
    const endSec = Math.max(startSec + 0.34, baseStart + pk.t + 0.38);
    events.push({
      id: `cue-${actorId}-${events.length}`,
      actorId,
      startSec,
      endSec,
      gesture,
      valence,
      arousal,
      timingSpec: {
        action,
        curve,
        steppedFps: action === 'shock_take' ? 24 : 12,
      },
      faceCue: sigh ? { sigh: true } : undefined,
    });
  }

  for (let j = 0; j < punctCues.length; j++) {
    if (usedPunct[j]) continue;
    const p = punctCues[j];
    const tCenter = baseStart + tMin + clamp01(p.posRatio) * span;
    const startSec = Math.max(baseStart, tCenter - 0.12);
    const endSec = Math.max(startSec + 0.36, tCenter + 0.32);
    events.push({
      id: `cue-${actorId}-${events.length}`,
      actorId,
      startSec,
      endSec,
      gesture: p.gesture,
      valence: p.valence,
      arousal: p.arousal,
      timingSpec: {
        action: p.action,
        curve: p.curve,
        steppedFps: p.action === 'shock_take' ? 24 : 12,
      },
      faceCue: p.sigh ? { sigh: true } : undefined,
    });
  }

  events.sort((a, b) => a.startSec - b.startSec || a.endSec - b.endSec);
  for (let i = 0; i < events.length; i++) {
    events[i].id = `cue-${actorId}-${i}`;
  }

  return events;
}

interface PersonalityModifiers {
  ampScale: number;
  freqScale: number;
  postureBiasRad: number;
  shrugBias: number;
  jitterAmp: number;
}

function getPersonalityModifiers(trait?: PersonalityTrait): PersonalityModifiers {
  switch (trait) {
    case 'energetic':
      return {
        ampScale: 1.22,
        freqScale: 1.18,
        postureBiasRad: -0.04,
        shrugBias: 0,
        jitterAmp: 0.015,
      };
    case 'melancholic':
      return {
        ampScale: 0.78,
        freqScale: 0.82,
        postureBiasRad: 0.1,
        shrugBias: -0.02,
        jitterAmp: 0,
      };
    case 'pompous':
      return {
        ampScale: 1.12,
        freqScale: 0.94,
        postureBiasRad: -0.12,
        shrugBias: 0.02,
        jitterAmp: 0,
      };
    case 'nervous':
      return {
        ampScale: 1.1,
        freqScale: 1.24,
        postureBiasRad: 0.05,
        shrugBias: 0.06,
        jitterAmp: 0.035,
      };
    case 'stoic':
      return {
        ampScale: 0.62,
        freqScale: 0.86,
        postureBiasRad: -0.02,
        shrugBias: 0,
        jitterAmp: 0,
      };
    case 'mischievous':
      return {
        ampScale: 1.15,
        freqScale: 1.1,
        postureBiasRad: 0.06,
        shrugBias: 0.01,
        jitterAmp: 0.012,
      };
    case 'klutzy':
      return {
        ampScale: 1.24,
        freqScale: 1.05,
        postureBiasRad: 0.08,
        shrugBias: 0.02,
        jitterAmp: 0.025,
      };
    default:
      return {
        ampScale: 1,
        freqScale: 1,
        postureBiasRad: 0,
        shrugBias: 0,
        jitterAmp: 0,
      };
  }
}

interface StanceEvalResult {
  hipShiftX: number;
  hipLiftY: number;
  squashY: number;
  torsoLeanRad: number;
  chestCounterRad: number;
  headTiltRad: number;
  headLagY: number;
  leftArmAngle: number;
  rightArmAngle: number;
  leftLegStride: number;
  rightLegStride: number;
  leftFootLift: number;
  rightFootLift: number;
  maxTorsoRad: number;
  minSafeLegDistRatio: number;
  maxLegUpRad: number;
  maxWorldKneeRad: number;
}

function evaluateStancePassA(
  stance: StanceGaitId,
  tSec: number,
  facing: 1 | -1,
  stillnessMask: number,
  pMod: PersonalityModifiers,
  seatTopOffsetNorm: number
): StanceEvalResult {
  const tEff = tSec * pMod.freqScale;
  const amp = pMod.ampScale;
  const breath = Math.sin(tEff * 2.2) * 0.015 * stillnessMask;

  const res: StanceEvalResult = {
    hipShiftX: 0,
    hipLiftY: 0,
    squashY: 1,
    torsoLeanRad: pMod.postureBiasRad * facing,
    chestCounterRad: 0,
    headTiltRad: 0,
    headLagY: 0,
    leftArmAngle: 0,
    rightArmAngle: 0,
    leftLegStride: 0,
    rightLegStride: 0,
    leftFootLift: 0,
    rightFootLift: 0,
    maxTorsoRad: 0.85,
    minSafeLegDistRatio: 0.68,
    maxLegUpRad: 0.95,
    maxWorldKneeRad: 1.48,
  };

  switch (stance) {
    case 'stand-neutral':
      res.squashY += breath;
      break;
    case 'stand-heroic':
      res.torsoLeanRad -= 0.08 * facing;
      res.chestCounterRad = -0.05 * facing;
      res.headTiltRad = -0.06 * facing;
      res.squashY = 1.03 + breath;
      res.leftArmAngle = -0.14;
      res.rightArmAngle = -0.14;
      break;
    case 'stand-slouched':
      res.torsoLeanRad += 0.14 * facing;
      res.headTiltRad = 0.11 * facing;
      res.hipLiftY = -0.03;
      res.squashY = 0.96 + breath * 0.7;
      res.leftArmAngle = 0.08;
      res.rightArmAngle = 0.08;
      break;
    case 'stand-alert':
      res.torsoLeanRad -= 0.04 * facing;
      res.squashY = 1.02 + breath * 0.5;
      res.leftLegStride = -0.15;
      res.rightLegStride = 0.15;
      res.leftArmAngle = 0.12;
      res.rightArmAngle = 0.12;
      break;
    case 'walk-casual':
    case 'walk-confident':
    case 'walk-tired':
    case 'walk-sneak': {
      const freq =
        stance === 'walk-confident'
          ? 6.4
          : stance === 'walk-tired'
            ? 4.4
            : stance === 'walk-sneak'
              ? 4.0
              : 5.6;
      const strideScale =
        stance === 'walk-confident'
          ? 0.9
          : stance === 'walk-tired'
            ? 0.62
            : stance === 'walk-sneak'
              ? 0.72
              : 0.78;
      const ph = tEff * freq;
      const cyc = Math.sin(ph) * stillnessMask;
      const liftL = Math.max(0, Math.cos(ph)) * 0.35 * stillnessMask;
      const liftR = Math.max(0, -Math.cos(ph)) * 0.35 * stillnessMask;
      res.leftLegStride = cyc * strideScale;
      res.rightLegStride = -cyc * strideScale;
      res.leftFootLift = liftL;
      res.rightFootLift = liftR;
      res.leftArmAngle = -cyc * 0.48 * amp;
      res.rightArmAngle = cyc * 0.48 * amp;
      res.hipLiftY =
        (stance === 'walk-sneak' ? -0.12 : stance === 'walk-tired' ? -0.04 : 0) +
        Math.abs(Math.cos(ph)) * 0.028 * stillnessMask;
      res.torsoLeanRad +=
        (stance === 'walk-sneak'
          ? 0.22
          : stance === 'walk-tired'
            ? 0.14
            : stance === 'walk-confident'
              ? -0.05
              : 0.05) * facing;
      res.minSafeLegDistRatio = stance === 'walk-sneak' ? 0.52 : 0.68;
      break;
    }
    case 'run-sprint':
    case 'run-panic': {
      const freq = stance === 'run-panic' ? 11.2 : 9.6;
      const ph = tEff * freq;
      const cyc = Math.sin(ph) * stillnessMask;
      res.leftLegStride = cyc * 1.05;
      res.rightLegStride = -cyc * 1.05;
      res.leftFootLift = Math.max(0, Math.cos(ph)) * 0.62 * stillnessMask;
      res.rightFootLift = Math.max(0, -Math.cos(ph)) * 0.62 * stillnessMask;
      res.leftArmAngle = -cyc * 0.78 * amp;
      res.rightArmAngle = cyc * 0.78 * amp;
      res.hipLiftY = Math.abs(Math.sin(ph)) * 0.06 * stillnessMask;
      res.torsoLeanRad += (stance === 'run-panic' ? -0.1 : 0.26) * facing;
      res.maxLegUpRad = 1.45;
      res.maxWorldKneeRad = 1.75;
      res.minSafeLegDistRatio = 0.52;
      break;
    }
    case 'jump-launch':
      res.hipLiftY = -0.14;
      res.squashY = 0.84;
      res.torsoLeanRad += 0.18 * facing;
      res.leftArmAngle = -0.55;
      res.rightArmAngle = -0.55;
      res.minSafeLegDistRatio = 0.5;
      res.maxLegUpRad = 1.35;
      res.maxWorldKneeRad = 1.68;
      break;
    case 'jump-air':
      res.hipLiftY = 0.22;
      res.squashY = 1.12;
      res.torsoLeanRad -= 0.06 * facing;
      res.leftFootLift = 0.55;
      res.rightFootLift = 0.42;
      res.leftArmAngle = 0.75;
      res.rightArmAngle = 0.75;
      res.maxLegUpRad = 1.45;
      res.maxWorldKneeRad = 1.78;
      break;
    case 'sit-on-prop':
      res.hipLiftY = -0.26 + seatTopOffsetNorm;
      res.torsoLeanRad -= 0.02 * facing;
      res.squashY = 0.96;
      res.leftLegStride = 0.35;
      res.rightLegStride = 0.32;
      res.minSafeLegDistRatio = 0.36;
      res.maxLegUpRad = 1.65;
      res.maxWorldKneeRad = 1.85;
      break;
    case 'sit-slouched':
      res.hipLiftY = -0.26 + seatTopOffsetNorm;
      res.torsoLeanRad += 0.16 * facing;
      res.headTiltRad = 0.12 * facing;
      res.squashY = 0.93;
      res.leftLegStride = 0.42;
      res.rightLegStride = 0.36;
      res.minSafeLegDistRatio = 0.36;
      res.maxLegUpRad = 1.65;
      res.maxWorldKneeRad = 1.85;
      break;
    case 'kneel-crouch':
      res.hipLiftY = -0.24;
      res.torsoLeanRad += 0.18 * facing;
      res.squashY = 0.9;
      res.leftLegStride = 0.26;
      res.rightLegStride = -0.22;
      res.minSafeLegDistRatio = 0.38;
      res.maxLegUpRad = 1.65;
      res.maxWorldKneeRad = 1.85;
      break;
    case 'lean-wall':
      res.torsoLeanRad -= 0.14 * facing;
      res.hipShiftX = -0.04 * facing;
      res.leftLegStride = 0.14;
      res.rightLegStride = -0.1;
      res.squashY = 0.99 + breath * 0.5;
      break;
    case 'lean-forward':
      res.torsoLeanRad += 0.24 * facing;
      res.hipShiftX = 0.04 * facing;
      res.squashY = 0.98 + breath * 0.5;
      break;
    case 'fly-hover':
      res.hipLiftY = 0.14 + Math.sin(tEff * 2.8) * 0.025 * stillnessMask;
      res.leftFootLift = 0.28;
      res.rightFootLift = 0.24;
      res.leftArmAngle = 0.32 + Math.sin(tEff * 2.8 + 0.5) * 0.08 * stillnessMask;
      res.rightArmAngle = 0.32 - Math.sin(tEff * 2.8 + 0.5) * 0.08 * stillnessMask;
      res.squashY = 1.04 + breath;
      break;
    case 'quad-trot':
    case 'quad-gallop': {
      const gait = stance === 'quad-gallop' ? 'gallop' : 'trot';
      const q = evaluateQuadrupedBeatCycle(gait, tEff * 0.45, 0.35);
      const stride = (gait === 'gallop' ? 0.85 : 0.62) * stillnessMask;
      res.leftLegStride = Math.sin(q.bl * Math.PI * 2) * stride;
      res.rightLegStride = Math.sin(q.br * Math.PI * 2) * stride;
      res.leftFootLift = Math.max(0, Math.cos(q.bl * Math.PI * 2)) * 0.35 * stillnessMask;
      res.rightFootLift = Math.max(0, Math.cos(q.br * Math.PI * 2)) * 0.35 * stillnessMask;
      res.hipLiftY = (q.airborneSuspension ? 0.1 : 0.03) * stillnessMask;
      res.torsoLeanRad += (gait === 'gallop' ? 0.16 : 0.08) * facing;
      res.maxLegUpRad = 1.45;
      res.maxWorldKneeRad = 1.75;
      break;
    }
  }

  return res;
}

function getRestingHandPos(
  shoulder: { x: number; y: number },
  boundsW: number,
  boundsH: number,
  isLeft: boolean
): { x: number; y: number } {
  return {
    x: shoulder.x + (isLeft ? -0.05 : 0.05) * boundsW,
    y: shoulder.y + 0.24 * boundsH,
  };
}

function resolveGestureTargetHands(
  gesture: GestureOverlayId,
  input: ActingChoreographyInput,
  W: number,
  H: number,
  stillnessMask: number,
  ampScale: number,
  freqScale: number
): {
  leftTarget: { x: number; y: number } | null;
  rightTarget: { x: number; y: number } | null;
  torsoDeltaRad: number;
  chestDeltaRad: number;
  headTiltDeltaRad: number;
  headTurnDeltaX: number;
  hipLiftDelta: number;
  hipShiftDelta: number;
  squashDelta: number;
  leftArmDelta: number;
  rightArmDelta: number;
  shrugL: number;
  shrugR: number;
  maxTorsoOverride?: number;
  gestureMode?: 'none' | 'wave' | 'handsUp' | 'surprise';
} {
  const f = input.facing;
  const t = input.tSec * freqScale;
  const u = clamp(input.env.u, -0.35, 1.45);
  const uLag = clamp(input.env.uLag, -0.35, 1.45);
  const shL = input.shoulderLeftPos;
  const shR = input.shoulderRightPos;
  const chest = input.chestCenterPos;
  const headX = chest.x + f * 0.015 * W;
  const headY = Math.min(shL.y, shR.y) - 0.14 * H;

  const acc = input.accessoryClearance;
  const hasAccessory = Boolean(acc && (acc.hasGlasses || acc.hasHat));
  const visorOutPx = hasAccessory
    ? Math.max(0.045 * W, (acc?.visorForwardOffsetNorm ?? 0) * W)
    : 0;
  const crownUpPx = hasAccessory
    ? Math.max(0, (acc?.crownHeightNorm ?? 0) * H + 0.03 * H)
    : 0;

  let leftTarget: { x: number; y: number } | null = null;
  let rightTarget: { x: number; y: number } | null = null;
  let torsoDeltaRad = 0;
  let chestDeltaRad = 0;
  let headTiltDeltaRad = 0;
  let headTurnDeltaX = 0;
  let hipLiftDelta = 0;
  let hipShiftDelta = 0;
  let squashDelta = 0;
  let leftArmDelta = 0;
  let rightArmDelta = 0;
  let shrugL = 0;
  let shrugR = 0;
  let maxTorsoOverride: number | undefined;
  let gestureMode: 'none' | 'wave' | 'handsUp' | 'surprise' | undefined;

  switch (gesture) {
    case 'point-at-target': {
      rightTarget = {
        x: shR.x + f * 0.28 * W,
        y: shR.y - 0.03 * H,
      };
      torsoDeltaRad = 0.08 * f * u;
      headTurnDeltaX = 0.18 * f * uLag;
      break;
    }
    case 'shrug': {
      leftTarget = { x: shL.x - 0.14 * W, y: shL.y - 0.03 * H };
      rightTarget = { x: shR.x + 0.14 * W, y: shR.y - 0.03 * H };
      shrugL = 0.09 * u;
      shrugR = 0.09 * u;
      headTiltDeltaRad = 0.12 * f * uLag;
      squashDelta = -0.03 * u;
      break;
    }
    case 'crossed-arms': {
      leftTarget = { x: chest.x + 0.07 * W, y: chest.y + 0.06 * H };
      rightTarget = { x: chest.x - 0.07 * W, y: chest.y + 0.04 * H };
      torsoDeltaRad = -0.05 * f * u;
      chestDeltaRad = 0.04 * f * u;
      break;
    }
    case 'facepalm': {
      rightTarget = {
        x: headX + f * (0.03 * W + visorOutPx),
        y: headY - crownUpPx * 0.35,
      };
      torsoDeltaRad = 0.1 * f * u;
      headTiltDeltaRad = 0.16 * f * uLag;
      break;
    }
    case 'head-scratch': {
      rightTarget = {
        x: headX + f * (0.04 * W + (acc?.hasGlasses ? visorOutPx : visorOutPx * 0.6)),
        y: headY - 0.06 * H - crownUpPx,
      };
      headTiltDeltaRad = -0.1 * f * uLag;
      shrugR = 0.05 * u;
      break;
    }
    case 'startled-recoil': {
      const rec = clamp01(u);
      leftTarget = { x: shL.x - 0.12 * W, y: shL.y - 0.14 * H };
      rightTarget = { x: shR.x + 0.12 * W, y: shR.y - 0.14 * H };
      torsoDeltaRad = -0.22 * f * u;
      headTiltDeltaRad = -0.18 * f * uLag;
      hipShiftDelta = -0.05 * f * rec;
      squashDelta = 0.08 * rec;
      shrugL = 0.08 * u;
      shrugR = 0.08 * u;
      gestureMode = 'surprise';
      break;
    }
    case 'bow': {
      torsoDeltaRad = 0.42 * f * u;
      headTiltDeltaRad = 0.24 * f * uLag;
      hipLiftDelta = -0.04 * u;
      rightTarget = { x: chest.x + f * 0.05 * W, y: chest.y + 0.07 * H };
      leftTarget = { x: shL.x - f * 0.06 * W, y: shL.y + 0.2 * H };
      break;
    }
    case 'fall-comedic': {
      torsoDeltaRad = -0.78 * f * u;
      headTiltDeltaRad = -0.35 * f * uLag;
      hipLiftDelta = -0.14 * clamp01(u);
      squashDelta = -0.14 * clamp01(u);
      leftTarget = { x: shL.x - 0.18 * W, y: shL.y - 0.12 * H };
      rightTarget = { x: shR.x + 0.18 * W, y: shR.y - 0.12 * H };
      maxTorsoOverride = 1.35;
      break;
    }
    case 'wave-greet': {
      const waveSwing = Math.sin(t * 7.8) * 0.06 * W * stillnessMask * ampScale;
      rightTarget = {
        x: shR.x + f * 0.13 * W + waveSwing,
        y: shR.y - 0.22 * H,
      };
      headTiltDeltaRad = -0.08 * f * uLag;
      gestureMode = 'wave';
      break;
    }
    case 'hands-up': {
      leftTarget = { x: shL.x - 0.08 * W, y: shL.y - 0.25 * H };
      rightTarget = { x: shR.x + 0.08 * W, y: shR.y - 0.25 * H };
      torsoDeltaRad = -0.08 * f * u;
      shrugL = 0.07 * u;
      shrugR = 0.07 * u;
      gestureMode = 'handsUp';
      break;
    }
    case 'clap': {
      const clapPulse = Math.abs(Math.sin(t * 9.0)) * 0.06 * W * stillnessMask;
      leftTarget = { x: chest.x - clapPulse, y: chest.y + 0.02 * H };
      rightTarget = { x: chest.x + clapPulse, y: chest.y + 0.02 * H };
      break;
    }
    case 'fist-pump': {
      const pumpY = Math.sin(t * 7.2) * 0.03 * H * stillnessMask;
      rightTarget = {
        x: shR.x + f * 0.14 * W,
        y: shR.y - 0.17 * H - pumpY,
      };
      torsoDeltaRad = -0.1 * f * u;
      squashDelta = 0.05 * u;
      break;
    }
    case 'think-chin': {
      rightTarget = {
        x: headX + f * (0.025 * W + (acc?.hasGlasses ? visorOutPx * 0.5 : 0)),
        y: headY + 0.075 * H,
      };
      leftTarget = { x: chest.x - 0.04 * W, y: chest.y + 0.08 * H };
      headTiltDeltaRad = 0.1 * f * uLag;
      break;
    }
    case 'peek-around': {
      torsoDeltaRad = 0.2 * f * u;
      hipShiftDelta = 0.07 * f * u;
      headTurnDeltaX = 0.35 * f * uLag;
      rightTarget = { x: shR.x + f * 0.14 * W, y: shR.y + 0.06 * H };
      break;
    }
    case 'salute': {
      rightTarget = {
        x: headX + f * (0.06 * W + visorOutPx * 0.6),
        y: headY - 0.03 * H - crownUpPx * 0.5,
      };
      torsoDeltaRad = -0.06 * f * u;
      chestDeltaRad = -0.04 * f * u;
      break;
    }
    case 'beckon': {
      const curl = Math.sin(t * 6.4) * 0.04 * W * stillnessMask;
      rightTarget = {
        x: shR.x + f * 0.2 * W - f * curl,
        y: shR.y - 0.06 * H,
      };
      headTiltDeltaRad = -0.07 * f * uLag;
      break;
    }
    case 'push-away': {
      leftTarget = { x: shL.x + f * 0.2 * W, y: shL.y - 0.02 * H };
      rightTarget = { x: shR.x + f * 0.24 * W, y: shR.y - 0.02 * H };
      torsoDeltaRad = -0.12 * f * u;
      break;
    }
    case 'celebrate': {
      const bounce = Math.abs(Math.sin(t * 8.0)) * 0.04 * H * stillnessMask;
      leftTarget = { x: shL.x - 0.12 * W, y: shL.y - 0.24 * H - bounce * 0.5 };
      rightTarget = { x: shR.x + 0.12 * W, y: shR.y - 0.24 * H - bounce * 0.5 };
      hipLiftDelta = bounce * 0.6;
      squashDelta = 0.06 * u;
      gestureMode = 'handsUp';
      break;
    }
    case 'shiver': {
      const j = Math.sin(t * 24) * 0.014 * stillnessMask;
      leftTarget = { x: chest.x + 0.05 * W, y: chest.y + 0.04 * H };
      rightTarget = { x: chest.x - 0.05 * W, y: chest.y + 0.04 * H };
      hipShiftDelta = j;
      shrugL = 0.08 * u;
      shrugR = 0.08 * u;
      squashDelta = -0.05 * u;
      break;
    }
    case 'pant-exhausted': {
      const pant = Math.sin(t * 6.8) * 0.025 * stillnessMask;
      torsoDeltaRad = 0.26 * f * u;
      headTiltDeltaRad = (0.16 + pant) * f;
      squashDelta = pant - 0.04 * u;
      leftTarget = { x: shL.x - 0.04 * W, y: chest.y + 0.18 * H };
      rightTarget = { x: shR.x + 0.04 * W, y: chest.y + 0.18 * H };
      break;
    }
    case 'adjust-glasses': {
      rightTarget = {
        x: headX + f * (0.04 * W + visorOutPx),
        y: headY - crownUpPx * 0.2,
      };
      headTiltDeltaRad = -0.05 * f * uLag;
      break;
    }
    case 'tip-hat': {
      rightTarget = {
        x: headX + f * (0.06 * W + (acc?.hasGlasses ? visorOutPx : 0)),
        y: headY - 0.07 * H - crownUpPx,
      };
      headTiltDeltaRad = 0.1 * f * uLag;
      torsoDeltaRad = 0.06 * f * u;
      break;
    }
    case 'wing-point': {
      rightTarget = { x: shR.x + f * 0.26 * W, y: shR.y - 0.02 * H };
      rightArmDelta = -0.55 * u;
      break;
    }
    case 'wing-flap': {
      const flap = Math.sin(t * 9.5) * 0.38 * stillnessMask;
      leftTarget = { x: shL.x - 0.18 * W, y: shL.y - 0.12 * H + flap * H * 0.25 };
      rightTarget = { x: shR.x + 0.18 * W, y: shR.y - 0.12 * H + flap * H * 0.25 };
      leftArmDelta = flap;
      rightArmDelta = -flap;
      break;
    }
    case 'wing-tuck': {
      leftArmDelta = 0.26 * u;
      rightArmDelta = 0.26 * u;
      shrugL = -0.03 * u;
      shrugR = -0.03 * u;
      break;
    }
    case 'beak-peck': {
      torsoDeltaRad = 0.22 * f * u;
      headTiltDeltaRad = 0.34 * f * uLag;
      break;
    }
    case 'double-take-snap': {
      torsoDeltaRad = -0.18 * f * u;
      headTiltDeltaRad = -0.22 * f * uLag;
      headTurnDeltaX = 0.42 * f * u;
      rightTarget = { x: shR.x + f * 0.1 * W, y: shR.y - 0.12 * H };
      shrugL = 0.06 * u;
      shrugR = 0.06 * u;
      squashDelta = 0.07 * u;
      gestureMode = 'surprise';
      break;
    }
    case 'wipe-brow': {
      rightTarget = {
        x: headX + f * (0.04 * W + visorOutPx),
        y: headY - 0.02 * H - crownUpPx * 0.4,
      };
      torsoDeltaRad = -0.05 * f * u;
      headTiltDeltaRad = -0.08 * f * uLag;
      break;
    }
    case 'recoil-step': {
      torsoDeltaRad = -0.24 * f * u;
      headTiltDeltaRad = -0.16 * f * uLag;
      hipShiftDelta = -0.08 * f * clamp01(u);
      leftTarget = { x: shL.x - 0.12 * W, y: shL.y - 0.08 * H };
      rightTarget = { x: shR.x + 0.12 * W, y: shR.y - 0.08 * H };
      squashDelta = -0.05 * clamp01(u);
      break;
    }
  }

  return {
    leftTarget,
    rightTarget,
    torsoDeltaRad,
    chestDeltaRad,
    headTiltDeltaRad,
    headTurnDeltaX,
    hipLiftDelta,
    hipShiftDelta,
    squashDelta,
    leftArmDelta,
    rightArmDelta,
    shrugL,
    shrugR,
    maxTorsoOverride,
    gestureMode,
  };
}

function applyListenerReactionDelta(
  reaction: ListenerReactionId | undefined,
  tSec: number,
  facing: 1 | -1,
  u: number,
  stillnessMask: number,
  ampScale: number
): {
  torsoRad: number;
  headTiltRad: number;
  headLagY: number;
  squashDelta: number;
  shrug: number;
  browBias: number;
} {
  if (!reaction) {
    return { torsoRad: 0, headTiltRad: 0, headLagY: 0, squashDelta: 0, shrug: 0, browBias: 0 };
  }
  switch (reaction) {
    case 'listen-attentive':
      return {
        torsoRad: 0.06 * facing,
        headTiltRad: 0.05 * facing,
        headLagY: 0,
        squashDelta: 0,
        shrug: 0,
        browBias: 0.05,
      };
    case 'listen-nod':
      return {
        torsoRad: 0.02 * facing,
        headTiltRad: Math.sin(tSec * 5.2) * 0.12 * stillnessMask * ampScale,
        headLagY: Math.sin(tSec * 5.2) * 0.008 * stillnessMask,
        squashDelta: 0,
        shrug: 0,
        browBias: 0.1,
      };
    case 'listen-skeptical':
      return {
        torsoRad: -0.07 * facing,
        headTiltRad: -0.1 * facing,
        headLagY: 0,
        squashDelta: 0,
        shrug: 0.02,
        browBias: -0.35,
      };
    case 'listen-bored':
      return {
        torsoRad: 0.09 * facing,
        headTiltRad: 0.08 * facing + Math.sin(tSec * 1.4) * 0.03 * stillnessMask,
        headLagY: 0.012,
        squashDelta: -0.03,
        shrug: -0.02,
        browBias: -0.2,
      };
    case 'listen-flinch':
      return {
        torsoRad: -0.16 * facing * u,
        headTiltRad: -0.12 * facing * u,
        headLagY: -0.01 * u,
        squashDelta: -0.05 * u,
        shrug: 0.08 * u,
        browBias: -0.3,
      };
    case 'listen-gasp':
      return {
        torsoRad: -0.09 * facing * u,
        headTiltRad: -0.08 * facing * u,
        headLagY: -0.014 * u,
        squashDelta: 0.05 * u,
        shrug: 0.05 * u,
        browBias: 0.45,
      };
    case 'listen-chuckle': {
      const b = Math.abs(Math.sin(tSec * 9.0)) * stillnessMask * ampScale;
      return {
        torsoRad: 0,
        headTiltRad: -0.04 * facing * b,
        headLagY: 0.008 * b,
        squashDelta: 0.03 * b,
        shrug: 0.04 * b,
        browBias: 0.25,
      };
    }
    case 'listen-glare':
      return {
        torsoRad: 0.05 * facing,
        headTiltRad: 0.06 * facing,
        headLagY: 0.004,
        squashDelta: 0,
        shrug: 0,
        browBias: -0.55,
      };
  }
}

/**
 * Evaluates Pass A (20 stances + limits), Pass B (29 gestures + polar shoulder-arc
 * + RIGID_ACCESSORY clearance + reservedSockets lock + 7 personalities + 8 listener reactions
 * + FacialCueEvent), and non-humanoid delegation (`nonHumanoidActingMap.ts`).
 */
export function evaluateActingChoreography(
  input: ActingChoreographyInput
): ActingChoreographyOutput {
  const W = Math.max(1, Number.isFinite(input.boundsW) ? input.boundsW : 200);
  const H = Math.max(1, Number.isFinite(input.boundsH) ? input.boundsH : 300);
  const tSec = Number.isFinite(input.tSec) ? input.tSec : 0;
  const stillnessMask = clamp01(input.env.stillnessMask);
  const isRigidMech = Boolean(input.isRigidMechanical);
  const isNonHumanoid = Boolean(input.creatureClass && input.creatureClass !== 'humanoid');

  // Deterministic tie-break seed (zero Math.random)
  const seedHash = fnv1a32(input.actorId, input.shotId, input.activeBeat?.id ?? 'none');
  const seedBias = ((seedHash & 255) / 255 - 0.5) * 0.004 * stillnessMask;

  const pMod = getPersonalityModifiers(input.personality);
  const facialCue = evaluateFacialCueEvent(input.activeBeat, tSec, stillnessMask);

  // Non-humanoid & rigid mechanical delegation (`LM-05`)
  let nonHumanoidDeltas: CreatureBoneDeltaMap | null = null;
  if (isNonHumanoid || isRigidMech) {
    const cls: UniversalCreatureClass = input.creatureClass ?? 'humanoid';
    const quadPhases =
      cls === 'quadruped'
        ? evaluateQuadrupedBeatCycle(
            input.stance === 'quad-gallop'
              ? 'gallop'
              : input.stance === 'quad-trot'
                ? 'trot'
                : 'walk',
            tSec * 0.45 * stillnessMask,
            0.35
          )
        : null;
    nonHumanoidDeltas = evaluateNonHumanoidActingDeltas({
      creatureClass: cls,
      isRigidMechanical: isRigidMech,
      stance: input.stance,
      gesture: input.gesture,
      listenerReaction: input.listenerReaction,
      personality: input.personality,
      env: input.env,
      valence: input.activeBeat?.valence,
      arousal: input.activeBeat?.arousal,
      timeSec: tSec,
      quadrupedPhases: quadPhases,
    });
  }

  // Pass A: Stance & gait base
  const stanceOut = evaluateStancePassA(
    input.stance,
    tSec,
    input.facing,
    stillnessMask,
    pMod,
    input.seatTopOffsetNorm ?? 0
  );

  // Pass B: Gesture + Polar Shoulder-Arc + Accessory Clearance + Socket Lock
  const gestOut = resolveGestureTargetHands(
    input.gesture,
    input,
    W,
    H,
    stillnessMask,
    pMod.ampScale,
    pMod.freqScale
  );

  const prevGestOut =
    input.prevGesture && input.prevGesture !== input.gesture
      ? resolveGestureTargetHands(
          input.prevGesture,
          input,
          W,
          H,
          stillnessMask,
          pMod.ampScale,
          pMod.freqScale
        )
      : null;

  const baseRestL = getRestingHandPos(input.shoulderLeftPos, W, H, true);
  const baseRestR = getRestingHandPos(input.shoulderRightPos, W, H, false);
  const minClearanceRadius = Math.max(0, Number.isFinite(input.torsoRadiusPx) ? input.torsoRadiusPx : 0);

  const leftReserved = Boolean(input.reservedSockets?.left);
  const rightReserved = Boolean(input.reservedSockets?.right);

  const ikOverrides: RiggedIKOverrides = {};
  if (!isNonHumanoid && !leftReserved && gestOut.leftTarget) {
    const startL = prevGestOut?.leftTarget ?? baseRestL;
    const polarL = evaluatePolarShoulderArcTarget(
      startL,
      gestOut.leftTarget,
      input.shoulderLeftPos,
      input.chestCenterPos,
      minClearanceRadius,
      clamp(input.env.u, -0.35, 1.45)
    );
    ikOverrides.handLeft = { x: polarL.x, y: polarL.y };
  }
  if (!isNonHumanoid && !rightReserved && gestOut.rightTarget) {
    const startR = prevGestOut?.rightTarget ?? baseRestR;
    const polarR = evaluatePolarShoulderArcTarget(
      startR,
      gestOut.rightTarget,
      input.shoulderRightPos,
      input.chestCenterPos,
      minClearanceRadius,
      clamp(input.env.u, -0.35, 1.45)
    );
    ikOverrides.handRight = { x: polarR.x, y: polarR.y };
  }

  // Listener reaction overlay
  const reactOut = applyListenerReactionDelta(
    input.listenerReaction,
    tSec,
    input.facing,
    clamp01(input.env.u),
    stillnessMask,
    pMod.ampScale
  );
  if (reactOut.browBias !== 0 && facialCue.browTilt === 0) {
    facialCue.browTilt = clamp(reactOut.browBias, -1, 1);
  }

  // Personality micro-jitter strictly gated by stillnessMask
  const jitterRad =
    pMod.jitterAmp > 0 ? Math.sin(tSec * 17.5) * pMod.jitterAmp * stillnessMask : 0;

  // Moving-hold tremor only when not in hit-stop and not in dead-freeze (`stillnessMask > 0`)
  const tremorShiftX =
    input.env.inSnapHold && !input.env.inHitStop && stillnessMask > 0
      ? (input.env.movingHoldTremorPx / W) * stillnessMask
      : 0;

  const rawSquashY = isRigidMech
    ? 1
    : 1 +
      (stanceOut.squashY - 1) +
      input.env.squashDelta +
      gestOut.squashDelta +
      reactOut.squashDelta +
      facialCue.sighSquashDelta;
  const squashY = clamp(rawSquashY, SQUASH_SPEC.MIN_Y, SQUASH_SPEC.MAX_Y);
  const squashX = 1 / squashY;

  const rawTorsoRad =
    stanceOut.torsoLeanRad + gestOut.torsoDeltaRad + reactOut.torsoRad + seedBias;
  const maxTorsoRad = isRigidMech
    ? 0.18
    : gestOut.maxTorsoOverride ?? stanceOut.maxTorsoRad;
  const torsoLeanRad = clamp(rawTorsoRad, -maxTorsoRad, maxTorsoRad);

  const poseDelta: Partial<ArticulatedCartoonPose> = {
    hipShiftX: stanceOut.hipShiftX + gestOut.hipShiftDelta + tremorShiftX,
    hipLiftY:
      stanceOut.hipLiftY +
      gestOut.hipLiftDelta +
      (isRigidMech ? 0 : input.env.arcLift * 0.12),
    squashY,
    squashX,
    torsoLeanRad,
    chestCounterRad: stanceOut.chestCounterRad + gestOut.chestDeltaRad,
    headTiltRad:
      stanceOut.headTiltRad +
      gestOut.headTiltDeltaRad +
      reactOut.headTiltRad +
      jitterRad,
    headLagY: stanceOut.headLagY + reactOut.headLagY,
    headTurnX: gestOut.headTurnDeltaX,
    leftArmAngle: leftReserved ? 0 : stanceOut.leftArmAngle + gestOut.leftArmDelta,
    rightArmAngle: rightReserved ? 0 : stanceOut.rightArmAngle + gestOut.rightArmDelta,
    leftLegStride: stanceOut.leftLegStride,
    rightLegStride: stanceOut.rightLegStride,
    leftFootLift: stanceOut.leftFootLift,
    rightFootLift: stanceOut.rightFootLift,
    shoulderShrugL:
      pMod.shrugBias * stillnessMask +
      gestOut.shrugL +
      reactOut.shrug +
      facialCue.sighShoulderDelta,
    shoulderShrugR:
      pMod.shrugBias * stillnessMask +
      gestOut.shrugR +
      reactOut.shrug +
      facialCue.sighShoulderDelta,
    facing: input.facing,
  };

  if (gestOut.gestureMode) {
    poseDelta.gestureMode = gestOut.gestureMode;
  }
  if (facialCue.blinkOverride !== null) {
    poseDelta.blink = facialCue.blinkOverride;
  }
  if (facialCue.sighMouthOpen > 0) {
    poseDelta.mouthOpen = clamp01(facialCue.sighMouthOpen);
  }

  return {
    poseDelta,
    ikOverrides,
    maxTorsoRad,
    minSafeLegDistRatio: stanceOut.minSafeLegDistRatio,
    maxLegUpRad: stanceOut.maxLegUpRad,
    maxWorldKneeRad: stanceOut.maxWorldKneeRad,
    facialCue,
    nonHumanoidDeltas,
  };
}

import type { FaceAuxAtlasData } from './eyeLayerInpaint';
import { SQUASH_SPEC } from './renderParitySpec';
import type { FilmEmotionId, VisemeId } from '../types/film';
import type {
  CustomMouthKey,
  FacialArchetypeProfile,
  MouthRealityMode,
} from '../types/masterRig';

/**
 * INKTROPE V4 — Zero-GC Facial Acting, Saccades/VOR/Blink & 4-Mode Mouth Driver
 * --------------------------------------------------------------------------------
 * Pure leaf module (ZERO upward imports to `useStudioStore`, `exportEngine`, or `src/components/*`).
 *
 * Implements:
 *  - Ballistic saccades (30–50 ms) + 180–650 ms Catmull-Rom fixation drift (`eyeDartX/Y`)
 *  - 3-frame VOR eye-lead anticipation (`dt_lead = 0.105 s`), disk clamp, mirror flip & `cos(headYaw)` foreshortening
 *  - Spherical iris squash `s_parallel(g) = sqrt(1 - 0.16 * ||g||^2)` & compact sclera warp `w(rho)`
 *  - `80/20` asymmetric lid closure (`y_meet = +0.60`), `45–60 ms` closure / `90–120 ms` reopen (`2.15x` on `tired`),
 *    `+-32 ms` L/R stagger (`0.0 s` slam on `surprised`), `stepFps: 8 | 12 | 24` peak-preserving blink envelope
 *  - Zero synthetic white catchlights (`rgba(255,252,240)`) on sketch/dot eyes (`FR-12`)
 *  - 3-frame coarticulation + TMJ spring (`omega_n = 42 rad/s`) + `45 s^-1` bilabial lock (`M/B/P` `jaw_open === 0`)
 *  - 4-Mode Mouth (`A_closed_line`, `B_open_cavity`, `C_none_or_occluded`, `D_custom_sheet` 6 keys) + non-humanoid routing
 *  - Quintic `S5` emotion transitions + anticipation dip, Duchenne `AU12->AU6->AU7*(1-blink)`, prosodic brow beats (`accent > 0.68`)
 *  - Analytic `p_collar` cranial squash (`elastic`, `semi_rigid`, `rigid_plate`) preserving `sx * sy * sz = 1`
 *  - `A1–A10` guards (`sunglasses`, `clear_glasses`, `transparent_lineart`, `faceless`, `isRigidMechanical`)
 *  - Exact 512 B (`128` floats) `FacialFrameBlock` Zero-GC writer + `quantizedFaceMorphHash`
 *  - Legacy cutout puppet fallback helper `dispatchLegacyPuppetMouthActing` (`FR-07`, `FR-09`)
 */

export const FACIAL_FRAME_BLOCK_FLOATS = 128;
export const FACIAL_FRAME_BLOCK_BYTES = 512;

export const LID_MEET_Y_80_20 = 0.6;
export const BILABIAL_LOCK_ALPHA = 4.0;
export const BILABIAL_LOCK_BETA_PER_SEC = 45.0;
export const VOWEL_COARTIC_BETA_PER_SEC = 14.0;
export const TMJ_SPRING_OMEGA_N = 42.0;
export const VOR_EYE_LEAD_SEC = 0.105;
export const EYE_GAZE_MAX_YAW_RAD = 0.6109;
export const EYE_GAZE_MAX_PITCH_RAD = 0.4189;
export const BROW_BEAT_ACCENT_THRESHOLD = 0.68;
export const BROW_BEAT_REFRACTORY_SEC = 0.22;

export const CUSTOM_MOUTH_KEY_ORDER: readonly CustomMouthKey[] = [
  'closed',
  'A',
  'E',
  'O',
  'U',
  'smile',
] as const;

export const MOUTH_REALITY_MODE_TO_INT: Readonly<Record<MouthRealityMode, number>> = {
  A_closed_line: 0,
  B_open_cavity: 1,
  C_none_or_occluded: 2,
  D_custom_sheet: 3,
};

export const FACE_ARCHETYPE_FLAG_HAS_EXPLICIT_FACE = 1 << 0;
export const FACE_ARCHETYPE_FLAG_IS_RIGID_MECHANICAL = 1 << 1;
export const FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART = 1 << 2;
export const FACE_ARCHETYPE_FLAG_IS_SUNGLASSES = 1 << 3;
export const FACE_ARCHETYPE_FLAG_IS_CLEAR_GLASSES = 1 << 4;
export const FACE_ARCHETYPE_FLAG_IS_DOT_INK_OR_SKETCH = 1 << 5;
export const FACE_ARCHETYPE_FLAG_IS_LED_VISOR = 1 << 6;
export const FACE_ARCHETYPE_FLAG_HAS_SCLERA_TILES = 1 << 7;
export const FACE_ARCHETYPE_FLAG_HAS_MOUTH_CAVITY_TILE = 1 << 8;
export const FACE_ARCHETYPE_FLAG_IS_OCCLUDED = 1 << 9;
export const FACE_ARCHETYPE_FLAG_IS_NON_HUMANOID_MOUTH = 1 << 10;
export const FACE_ARCHETYPE_FLAG_IS_SIDE_NOTCH = 1 << 11;

export type FacialGazeLockMode = 'free' | 'target-locked';
export type FacialStepFps = 8 | 12 | 24;

export interface FacialVoiceFrameSample {
  t: number;
  energy: number;
  viseme: VisemeId;
  accent?: number;
}

export interface FacialActingInput {
  profile: FacialArchetypeProfile;
  auxAtlas?: FaceAuxAtlasData | null;
  timeSec: number;
  dtSec?: number;
  stepFps?: FacialStepFps;
  emotion?: FilmEmotionId;
  viseme?: VisemeId;
  mouthOpen?: number;
  vocalEnergy?: number;
  accent?: number;
  isBilabialClosed?: boolean;
  phonemeDurationSec?: number;
  prevViseme?: VisemeId;
  nextViseme?: VisemeId;
  timeSincePrevVisemeSec?: number;
  timeToNextVisemeSec?: number;
  voiceFrames?: ReadonlyArray<FacialVoiceFrameSample> | null;
  headYawRad?: number;
  headYawVelRadPerSec?: number;
  headPitchRad?: number;
  headPitchVelRadPerSec?: number;
  lookAtX?: number;
  lookAtY?: number;
  lookAtVelX?: number;
  lookAtVelY?: number;
  gazeLockMode?: FacialGazeLockMode;
  hasMirror?: boolean;
  actorSquashY?: number;
  collarU?: number;
  collarV?: number;
  headCenterV?: number;
  headRadiusV?: number;
  psiEffRad?: number;
  wrapCenterU?: number;
  wrapCenterV?: number;
  wrapRadiusU?: number;
  wrapRadiusV?: number;
  wrapDepthScale?: number;
  viewCorrPrev?: number;
  viewCorrNext?: number;
  rowsPerChannel?: number;
  seed?: number;
  isSideProfile?: boolean;
  customMouthAtlasRects?: Partial<Record<CustomMouthKey, ArrayLike<number>>> | null;
}

export interface FacialActingState {
  lastTimeSec: number;
  targetEmotionIndex: number;
  prevEmotionIndex: number;
  emotionTransitionProgress: number;
  emotionTransitionDuration: number;
  // Current S5-blended emotion weights: [neutral, tired, surprised, happy, determined, angry]
  emoW0: number;
  emoW1: number;
  emoW2: number;
  emoW3: number;
  emoW4: number;
  emoW5: number;
  // Emotion blend snapshot at transition start
  emoStart0: number;
  emoStart1: number;
  emoStart2: number;
  emoStart3: number;
  emoStart4: number;
  emoStart5: number;
  // TMJ spring state
  tmjJawPos: number;
  tmjJawVel: number;
  // Prosodic brow beat refractory & pulse
  lastBrowBeatTimeSec: number;
  browBeatPulse: number;
  // Output telemetry (zero-GC primitive fields)
  blinkL: number;
  blinkR: number;
  blink2: number;
  blink3: number;
  dotEyeScaleY_L: number;
  dotEyeScaleY_R: number;
  eyeDartX: number;
  eyeDartY: number;
  gazeSolvedX: number;
  gazeSolvedY: number;
  gazeU: number;
  gazeV: number;
  irisSquashScalar: number;
  irisSquashX: number;
  irisSquashY: number;
  jawOpen: number;
  jawClose: number;
  jawDipPx: number;
  headPitchImpulseRad: number;
  scarfBeardRootPinImpulse: number;
  syllabicImpulse: number;
  mechJawEnergy: number;
  sxHead: number;
  syHead: number;
  szHead: number;
  activeCustomMouthKey: CustomMouthKey;
  quantizedFaceMorphHash: number;
  // Cached Uint32Array alias over caller's buffer for zero-GC uvec4 writes when outU32 omitted
  _cachedOutBuffer: ArrayBufferLike | null;
  _cachedOutByteOffset: number;
  _cachedOutU32: Uint32Array | null;
  _voiceFrameCursor: number;
}

export interface LegacyPuppetMouthDispatchParams {
  x: number;
  y: number;
  scale: number;
  viseme: VisemeId;
  mouthOpen: number;
  tiltRad: number;
  maskUnderlayColor?: string;
  hasDrawnMouth?: boolean;
  customMouths?: Partial<Record<CustomMouthKey, CanvasImageSource>>;
  inkColor?: string;
  paperColor?: string;
  emotion?: FilmEmotionId;
  facialProfile?: FacialArchetypeProfile | null;
}

export interface LegacyPuppetMouthDispatchResult {
  dispatched: boolean;
  viseme: VisemeId;
  mouthOpen: number;
  maskUnderlayColor: string | undefined;
  hasDrawnMouth: boolean;
  usedCustomSprite: boolean;
  selectedCustomKey: CustomMouthKey;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-6, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function quinticS5(u: number): number {
  const x = clamp01(u);
  return x * x * x * (10 + x * (-15 + 6 * x));
}

function hashUnit(index: number, seed: number): number {
  let h = (Math.imul(index | 0, 374761393) + Math.imul(seed | 0, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

function emotionIdToIndex(emotion: FilmEmotionId | undefined): number {
  switch (emotion) {
    case 'tired':
      return 1;
    case 'surprised':
      return 2;
    case 'happy':
      return 3;
    case 'determined':
      return 4;
    case 'angry':
      return 5;
    case 'neutral':
    default:
      return 0;
  }
}

function emotionTransitionDurationSec(targetIdx: number): number {
  switch (targetIdx) {
    case 2: // surprised
      return 0.09;
    case 5: // angry
      return 0.16;
    case 4: // determined
      return 0.2;
    case 3: // happy
      return 0.22;
    case 1: // tired
      return 0.42;
    case 0: // neutral
    default:
      return 0.24;
  }
}

/**
 * Compact boundary-vanishing sclera warp `w(rho) = 1 - smoothstep(0.15, 0.96, rho)`.
 * Guarantees `0.000 px` `O_eye` contour wobble at `rho >= 0.96`.
 */
export function evaluateCompactScleraWarp(rho: number): number {
  if (!Number.isFinite(rho)) return 0;
  return 1 - smoothstep(0.15, 0.96, Math.abs(rho));
}

/**
 * Spherical iris squash `s_parallel(g) = sqrt(1 - 0.16 * ||g||^2)` on unit gaze disk.
 */
export function evaluateSphericalIrisSquash(gx: number, gy: number): number {
  const r2 = Math.min(1, gx * gx + gy * gy);
  return Math.sqrt(Math.max(0.01, 1 - 0.16 * r2));
}

/**
 * Selects active tile across all 6 `CustomMouthKey`s (`closed | A | E | O | U | smile`) for `D_custom_sheet`.
 */
export function selectCustomMouthKey(
  viseme: VisemeId,
  mouthOpen: number,
  emotion: FilmEmotionId = 'neutral'
): CustomMouthKey {
  if (viseme === 'closed' || mouthOpen < 0.04) {
    return emotion === 'happy' ? 'smile' : 'closed';
  }
  switch (viseme) {
    case 'AA':
      return 'A';
    case 'EE':
    case 'FV':
      return 'E';
    case 'OH':
      return 'O';
    case 'OO':
      return 'U';
    default:
      return 'A';
  }
}

function customMouthKeyToInt(key: CustomMouthKey): number {
  switch (key) {
    case 'closed':
      return 0;
    case 'A':
      return 1;
    case 'E':
      return 2;
    case 'O':
      return 3;
    case 'U':
      return 4;
    case 'smile':
      return 5;
  }
}

function catmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

/**
 * Ballistic saccades (30–50 ms amplitude-scaled snap) + 180–650 ms Catmull-Rom fixation drift.
 * Consumes both `eyeDartX` (±0.08) and `eyeDartY` (±0.04).
 * Suppressed to `(0, 0)` when `gazeLockMode === 'target-locked'`.
 */
export function evaluateSaccadeAndDrift(
  timeSec: number,
  seed = 17,
  gazeLockMode: FacialGazeLockMode = 'free',
  out?: { eyeDartX: number; eyeDartY: number }
): { eyeDartX: number; eyeDartY: number } {
  const target = out ?? { eyeDartX: 0, eyeDartY: 0 };
  if (gazeLockMode === 'target-locked') {
    target.eyeDartX = 0;
    target.eyeDartY = 0;
    return target;
  }

  const t = Number.isFinite(timeSec) && timeSec > 0 ? timeSec : 0;
  const baseSeed = Number.isFinite(seed) ? Math.floor(seed) | 0 : 17;

  // Deterministic epoch-bounded slot walk over 180–650 ms variable fixation durations
  const epochLen = 120;
  const epoch = Math.floor(t / epochLen);
  const localT = t - epoch * epochLen;
  const epochSeed = (baseSeed ^ Math.imul(epoch, 1597334677)) | 0;

  let slotIdx = 0;
  let slotStart = 0;
  let slotDur = 0.35;
  for (let i = 0; i < 640; i++) {
    const dur = 0.18 + hashUnit(i * 5 + 3, epochSeed) * 0.47; // [180 ms, 650 ms]
    if (slotStart + dur > localT) {
      slotIdx = i;
      slotDur = dur;
      break;
    }
    slotStart += dur;
  }

  const prevX = (hashUnit((slotIdx - 1) * 7 + 11, epochSeed) * 2 - 1) * 0.072;
  const currX = (hashUnit(slotIdx * 7 + 11, epochSeed) * 2 - 1) * 0.072;
  const prevY = (hashUnit((slotIdx - 1) * 7 + 13, epochSeed) * 2 - 1) * 0.034;
  const currY = (hashUnit(slotIdx * 7 + 13, epochSeed) * 2 - 1) * 0.034;

  // Amplitude-scaled ballistic saccade duration in [30 ms, 50 ms]
  const ampNorm = clamp01(Math.hypot((currX - prevX) / 0.144, (currY - prevY) / 0.068));
  const saccadeDur = Math.min(slotDur * 0.5, 0.03 + 0.02 * ampNorm);
  const inSlot = localT - slotStart;

  let baseX: number;
  let baseY: number;
  if (inSlot < saccadeDur) {
    const u = clamp01(inSlot / Math.max(1e-4, saccadeDur));
    // Ballistic main-sequence snap: rapid acceleration + crisp landing
    const b = 1 - Math.pow(1 - u, 3) * (1 + 2.2 * u);
    const bNorm = clamp01(b);
    baseX = prevX + (currX - prevX) * bNorm;
    baseY = prevY + (currY - prevY) * bNorm;
  } else {
    baseX = currX;
    baseY = currY;
  }

  // Subtle Catmull-Rom micro-fixation drift during hold phase
  const holdFrac = clamp01((inSlot - saccadeDur) / Math.max(1e-4, slotDur - saccadeDur));
  const d0x = (hashUnit(slotIdx * 17 + 1, epochSeed) * 2 - 1) * 0.008;
  const d1x = (hashUnit(slotIdx * 17 + 2, epochSeed) * 2 - 1) * 0.008;
  const d2x = (hashUnit(slotIdx * 17 + 3, epochSeed) * 2 - 1) * 0.008;
  const d3x = (hashUnit(slotIdx * 17 + 4, epochSeed) * 2 - 1) * 0.008;

  const d0y = (hashUnit(slotIdx * 17 + 5, epochSeed) * 2 - 1) * 0.006;
  const d1y = (hashUnit(slotIdx * 17 + 6, epochSeed) * 2 - 1) * 0.006;
  const d2y = (hashUnit(slotIdx * 17 + 7, epochSeed) * 2 - 1) * 0.006;
  const d3y = (hashUnit(slotIdx * 17 + 8, epochSeed) * 2 - 1) * 0.006;

  const driftScale = inSlot < saccadeDur ? inSlot / Math.max(1e-4, saccadeDur) : 1;
  const driftX = catmullRom(d0x, d1x, d2x, d3x, holdFrac) * driftScale;
  const driftY = catmullRom(d0y, d1y, d2y, d3y, holdFrac) * driftScale;

  target.eyeDartX = clamp(baseX + driftX, -0.08, 0.08);
  target.eyeDartY = clamp(baseY + driftY, -0.04, 0.04);
  return target;
}

function evalAsymmetricBlinkPulse(
  dtFromStart: number,
  closeDur: number,
  openDur: number
): number {
  if (dtFromStart <= 0 || dtFromStart >= closeDur + openDur) return 0;
  if (dtFromStart <= closeDur) {
    const u = dtFromStart / Math.max(1e-4, closeDur);
    // Brisk 45–60 ms closure
    return clamp01(u * u * (2.2 - 1.2 * u));
  }
  const u = (dtFromStart - closeDur) / Math.max(1e-4, openDur);
  // Slower 90–120 ms elastic reopen
  return clamp01(Math.pow(1 - u, 1.55) * (1 + 0.35 * u));
}

function evalContinuousBlinkRaw(
  t: number,
  baseSeed: number,
  emotion: FilmEmotionId,
  eyeIndex: number,
  eyeCount: number
): number {
  if (t < 0) return 0;
  const epoch = Math.floor(t / 600);
  const localT = t - epoch * 600;
  const epochSeed = (baseSeed ^ Math.imul(epoch, 7919)) | 0;
  const tiredMult = emotion === 'tired' ? 2.15 : 1.0;
  const isSurprised = emotion === 'surprised';

  let acc = 0;
  for (let c = 0; c < 256; c++) {
    const cycleDur = 2.8 + hashUnit(c * 2, epochSeed) * 2.1;
    if (acc + cycleDur > localT - 0.45 && acc <= localT + 0.45) {
      const baseOffset = 0.25 + hashUnit(c * 3 + 1, epochSeed) * 0.35;
      const closeDur = (0.045 + hashUnit(c * 5 + 3, epochSeed) * 0.015) * tiredMult; // 45–60 ms (2.15x tired)
      const openDur = (0.09 + hashUnit(c * 5 + 4, epochSeed) * 0.03) * tiredMult; // 90–120 ms (2.15x tired)

      // L/R +-32 ms stagger (0.0s synchronized slam on surprised), plus hash(k)*0.16s for N >= 3
      let stagger = 0;
      if (!isSurprised) {
        const lrSign = eyeIndex % 2 === 0 ? -1 : 1;
        const lrMag = 0.012 + hashUnit(c * 11 + 5, epochSeed) * 0.02; // up to +-32 ms
        stagger = lrSign * lrMag;
        if (eyeCount >= 3 && eyeIndex >= 2) {
          stagger += hashUnit(c * 13 + eyeIndex * 19, epochSeed) * 0.16;
        }
      }

      const b1Start = acc + baseOffset + stagger;
      let val = evalAsymmetricBlinkPulse(localT - b1Start, closeDur, openDur);

      // 18% natural double-blink burst
      const isDouble = hashUnit(c * 7 + 2, epochSeed) < 0.18;
      if (isDouble) {
        const b2Start = b1Start + closeDur + openDur + 0.085;
        const b2 = evalAsymmetricBlinkPulse(localT - b2Start, closeDur * 0.9, openDur * 0.85);
        if (b2 > val) val = b2;
      }
      if (val > 0) return val;
    }
    if (acc > localT + 0.45) break;
    acc += cycleDur;
  }
  return 0;
}

function hasBlinkPeakInWindow(
  tLo: number,
  tHi: number,
  baseSeed: number,
  emotion: FilmEmotionId,
  eyeIndex: number,
  eyeCount: number
): boolean {
  if (tHi < 0) return false;
  const tRef = Math.max(0, 0.5 * (tLo + tHi));
  const epoch = Math.floor(tRef / 600);
  const localLo = tLo - epoch * 600;
  const localHi = tHi - epoch * 600;
  const epochSeed = (baseSeed ^ Math.imul(epoch, 7919)) | 0;
  const tiredMult = emotion === 'tired' ? 2.15 : 1.0;
  const isSurprised = emotion === 'surprised';

  let acc = 0;
  for (let c = 0; c < 256; c++) {
    const cycleDur = 2.8 + hashUnit(c * 2, epochSeed) * 2.1;
    if (acc + cycleDur >= localLo - 0.5 && acc <= localHi + 0.5) {
      const baseOffset = 0.25 + hashUnit(c * 3 + 1, epochSeed) * 0.35;
      const closeDur = (0.045 + hashUnit(c * 5 + 3, epochSeed) * 0.015) * tiredMult;
      const openDur = (0.09 + hashUnit(c * 5 + 4, epochSeed) * 0.03) * tiredMult;

      let stagger = 0;
      if (!isSurprised) {
        const lrSign = eyeIndex % 2 === 0 ? -1 : 1;
        const lrMag = 0.012 + hashUnit(c * 11 + 5, epochSeed) * 0.02;
        stagger = lrSign * lrMag;
        if (eyeCount >= 3 && eyeIndex >= 2) {
          stagger += hashUnit(c * 13 + eyeIndex * 19, epochSeed) * 0.16;
        }
      }

      const b1Peak = acc + baseOffset + stagger + closeDur;
      if (b1Peak >= localLo && b1Peak <= localHi) return true;

      if (hashUnit(c * 7 + 2, epochSeed) < 0.18) {
        const b2Peak = b1Peak + openDur + 0.085 + closeDur * 0.9;
        if (b2Peak >= localLo && b2Peak <= localHi) return true;
      }
    }
    if (acc > localHi + 0.5) break;
    acc += cycleDur;
  }
  return false;
}

/**
 * Peak-preserving sub-frame blink envelope across `stepFps: 8 | 12 | 24` (`FR-12`).
 * Guarantees `45–60 ms` blink peaks are NEVER skipped on `On 2s` (12 fps) or `On 3s` (8 fps).
 */
export function evaluateBlinkEnvelopeAtTime(
  timeSec: number,
  seed = 17,
  emotion: FilmEmotionId = 'neutral',
  eyeIndex = 0,
  eyeCount = 2,
  stepFps: FacialStepFps = 24
): number {
  const t = Number.isFinite(timeSec) && timeSec > 0 ? timeSec : 0;
  const baseSeed = Number.isFinite(seed) ? Math.floor(seed) | 0 : 17;
  const dtStep = 1 / stepFps;
  const tQuant = Math.floor(t * stepFps + 1e-6) / stepFps;
  const halfWin = 0.5 * dtStep;
  const tLo = tQuant - halfWin;
  const tHi = tQuant + halfWin;

  // Exact peak-hit check inside exposure window so 45-60ms peaks always reach 1.0
  if (hasBlinkPeakInWindow(tLo, tHi, baseSeed, emotion, eyeIndex, eyeCount)) {
    return 1.0;
  }

  let best = evalContinuousBlinkRaw(tQuant, baseSeed, emotion, eyeIndex, eyeCount);
  const samples = stepFps <= 12 ? 4 : 2;
  for (let s = 0; s <= samples; s++) {
    const ts = tLo + ((tHi - tLo) * s) / samples;
    const v = evalContinuousBlinkRaw(ts, baseSeed, emotion, eyeIndex, eyeCount);
    if (v > best) best = v;
  }
  return best;
}

export function createFacialActingState(): FacialActingState {
  return {
    lastTimeSec: -1,
    targetEmotionIndex: 0,
    prevEmotionIndex: 0,
    emotionTransitionProgress: 1,
    emotionTransitionDuration: 0.24,
    emoW0: 1,
    emoW1: 0,
    emoW2: 0,
    emoW3: 0,
    emoW4: 0,
    emoW5: 0,
    emoStart0: 1,
    emoStart1: 0,
    emoStart2: 0,
    emoStart3: 0,
    emoStart4: 0,
    emoStart5: 0,
    tmjJawPos: 0,
    tmjJawVel: 0,
    lastBrowBeatTimeSec: -10,
    browBeatPulse: 0,
    blinkL: 0,
    blinkR: 0,
    blink2: 0,
    blink3: 0,
    dotEyeScaleY_L: 1,
    dotEyeScaleY_R: 1,
    eyeDartX: 0,
    eyeDartY: 0,
    gazeSolvedX: 0,
    gazeSolvedY: 0,
    gazeU: 0,
    gazeV: 0,
    irisSquashScalar: 1,
    irisSquashX: 1,
    irisSquashY: 1,
    jawOpen: 0,
    jawClose: 0,
    jawDipPx: 0,
    headPitchImpulseRad: 0,
    scarfBeardRootPinImpulse: 0,
    syllabicImpulse: 0,
    mechJawEnergy: 0,
    sxHead: 1,
    syHead: 1,
    szHead: 1,
    activeCustomMouthKey: 'closed',
    quantizedFaceMorphHash: 0,
    _cachedOutBuffer: null,
    _cachedOutByteOffset: 0,
    _cachedOutU32: null,
    _voiceFrameCursor: 0,
  };
}

export function resetFacialActingState(state: FacialActingState): void {
  state.lastTimeSec = -1;
  state.targetEmotionIndex = 0;
  state.prevEmotionIndex = 0;
  state.emotionTransitionProgress = 1;
  state.emotionTransitionDuration = 0.24;
  state.emoW0 = 1;
  state.emoW1 = 0;
  state.emoW2 = 0;
  state.emoW3 = 0;
  state.emoW4 = 0;
  state.emoW5 = 0;
  state.emoStart0 = 1;
  state.emoStart1 = 0;
  state.emoStart2 = 0;
  state.emoStart3 = 0;
  state.emoStart4 = 0;
  state.emoStart5 = 0;
  state.tmjJawPos = 0;
  state.tmjJawVel = 0;
  state.lastBrowBeatTimeSec = -10;
  state.browBeatPulse = 0;
  state.blinkL = 0;
  state.blinkR = 0;
  state.blink2 = 0;
  state.blink3 = 0;
  state.dotEyeScaleY_L = 1;
  state.dotEyeScaleY_R = 1;
  state.eyeDartX = 0;
  state.eyeDartY = 0;
  state.gazeSolvedX = 0;
  state.gazeSolvedY = 0;
  state.gazeU = 0;
  state.gazeV = 0;
  state.irisSquashScalar = 1;
  state.irisSquashX = 1;
  state.irisSquashY = 1;
  state.jawOpen = 0;
  state.jawClose = 0;
  state.jawDipPx = 0;
  state.headPitchImpulseRad = 0;
  state.scarfBeardRootPinImpulse = 0;
  state.syllabicImpulse = 0;
  state.mechJawEnergy = 0;
  state.sxHead = 1;
  state.syHead = 1;
  state.szHead = 1;
  state.activeCustomMouthKey = 'closed';
  state.quantizedFaceMorphHash = 0;
  state._voiceFrameCursor = 0;
}

const _dartScratch = { eyeDartX: 0, eyeDartY: 0 };

function findVoiceFrameIndex(
  frames: ReadonlyArray<FacialVoiceFrameSample>,
  timeSec: number,
  hint: number
): number {
  const n = frames.length;
  if (n === 0) return -1;
  if (n === 1) return 0;

  let idx = hint >= 0 && hint < n ? hint : 0;
  if (frames[idx].t <= timeSec && (idx + 1 >= n || frames[idx + 1].t > timeSec)) {
    return idx;
  }
  if (idx + 1 < n && frames[idx + 1].t <= timeSec && (idx + 2 >= n || frames[idx + 2].t > timeSec)) {
    return idx + 1;
  }

  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= timeSec) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function fnv1aStep(hash: number, val: number): number {
  let h = hash ^ (val | 0);
  h = Math.imul(h, 16777619) >>> 0;
  return h;
}

function writeRect4(out: Float32Array, offset: number, rect?: ArrayLike<number> | null): void {
  if (rect && rect.length >= 4) {
    out[offset] = Number.isFinite(rect[0]) ? rect[0] : 0;
    out[offset + 1] = Number.isFinite(rect[1]) ? rect[1] : 0;
    out[offset + 2] = Number.isFinite(rect[2]) ? rect[2] : 0;
    out[offset + 3] = Number.isFinite(rect[3]) ? rect[3] : 0;
  } else {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
    out[offset + 3] = 0;
  }
}

/**
 * Zero-GC Runtime Facial Evaluator (`0 B/frame` heap allocations).
 * Writes the exact 512 B (`128` floats) `FacialFrameBlock` layout into `outF32` (and `outU32` at `112..115`)
 * and returns the `quantizedFaceMorphHash` for `On 2s` FBO cache invalidation (`FC-11`).
 */
export function evaluateFaceRuntimeStateZeroGC(
  state: FacialActingState,
  input: FacialActingInput,
  outF32: Float32Array,
  outU32?: Uint32Array
): number {
  if (!outF32 || outF32.length < FACIAL_FRAME_BLOCK_FLOATS) {
    return 0;
  }

  const profile = input.profile;
  const auxAtlas = input.auxAtlas ?? null;
  const timeSec = Number.isFinite(input.timeSec) && input.timeSec >= 0 ? input.timeSec : 0;
  const rawDt =
    input.dtSec !== undefined && Number.isFinite(input.dtSec)
      ? input.dtSec
      : state.lastTimeSec >= 0
        ? timeSec - state.lastTimeSec
        : 1 / 24;
  const isSeekOrReset = rawDt < 0 || rawDt > 0.35 || state.lastTimeSec < 0;
  const dtSec = isSeekOrReset ? 1 / 24 : clamp(rawDt, 1e-4, 0.2);

  if (timeSec < state.lastBrowBeatTimeSec) {
    state.lastBrowBeatTimeSec = -10;
    state.browBeatPulse = 0;
  }
  state.lastTimeSec = timeSec;

  const seed = input.seed !== undefined && Number.isFinite(input.seed) ? Math.floor(input.seed) | 0 : 17;
  const stepFps: FacialStepFps = input.stepFps === 8 || input.stepFps === 12 ? input.stepFps : 24;
  const emotion: FilmEmotionId = input.emotion ?? 'neutral';
  const targetEmoIdx = emotionIdToIndex(emotion);

  // Zero out morph weights [0..31]
  for (let m = 0; m < 32; m++) {
    outF32[m] = 0;
  }

  // ---- 1. Quintic S5 Emotion Transition + Anticipation Dip (B17) ----
  if (isSeekOrReset) {
    state.targetEmotionIndex = targetEmoIdx;
    state.prevEmotionIndex = targetEmoIdx;
    state.emotionTransitionProgress = 1;
    state.emoW0 = targetEmoIdx === 0 ? 1 : 0;
    state.emoW1 = targetEmoIdx === 1 ? 1 : 0;
    state.emoW2 = targetEmoIdx === 2 ? 1 : 0;
    state.emoW3 = targetEmoIdx === 3 ? 1 : 0;
    state.emoW4 = targetEmoIdx === 4 ? 1 : 0;
    state.emoW5 = targetEmoIdx === 5 ? 1 : 0;
  } else {
    if (targetEmoIdx !== state.targetEmotionIndex) {
      state.prevEmotionIndex = state.targetEmotionIndex;
      state.targetEmotionIndex = targetEmoIdx;
      state.emotionTransitionProgress = 0;
      state.emotionTransitionDuration = emotionTransitionDurationSec(targetEmoIdx);
      state.emoStart0 = state.emoW0;
      state.emoStart1 = state.emoW1;
      state.emoStart2 = state.emoW2;
      state.emoStart3 = state.emoW3;
      state.emoStart4 = state.emoW4;
      state.emoStart5 = state.emoW5;
    }

    if (state.emotionTransitionProgress < 1) {
      state.emotionTransitionProgress = clamp01(
        state.emotionTransitionProgress + dtSec / Math.max(0.04, state.emotionTransitionDuration)
      );
      const u = state.emotionTransitionProgress;
      const s5 = quinticS5(u);
      // Anticipation dip (u < 0.24)
      const antDip = u < 0.24 ? Math.sin((u / 0.24) * Math.PI) * 0.14 : 0;
      const t0 = targetEmoIdx === 0 ? 1 : 0;
      const t1 = targetEmoIdx === 1 ? 1 : 0;
      const t2 = targetEmoIdx === 2 ? 1 : 0;
      const t3 = targetEmoIdx === 3 ? 1 : 0;
      const t4 = targetEmoIdx === 4 ? 1 : 0;
      const t5 = targetEmoIdx === 5 ? 1 : 0;
      const eff = clamp01(s5 - antDip * (1 - u));
      state.emoW0 = clamp01(state.emoStart0 + (t0 - state.emoStart0) * eff);
      state.emoW1 = clamp01(state.emoStart1 + (t1 - state.emoStart1) * eff);
      state.emoW2 = clamp01(state.emoStart2 + (t2 - state.emoStart2) * eff);
      state.emoW3 = clamp01(state.emoStart3 + (t3 - state.emoStart3) * eff);
      state.emoW4 = clamp01(state.emoStart4 + (t4 - state.emoStart4) * eff);
      state.emoW5 = clamp01(state.emoStart5 + (t5 - state.emoStart5) * eff);
    }
  }

  // ---- 2. Archetype & A1–A10 Capability Guards ----
  const cap = profile.capability;
  const eyeCap = cap.eyeCapability;
  const mouthCap = cap.mouthCapability;
  const hasExplicitFace = Boolean(cap.hasExplicitFace);
  const isRigidMechanical = Boolean(profile.isRigidMechanical || profile.rigidityMode === 'rigid_plate');
  const isTransparentLineart = Boolean(profile.isTransparentLineart);
  const isSunglasses = profile.eyewearType === 'sunglasses';
  const isClearGlasses = profile.eyewearType === 'clear_glasses';
  const isLedVisor = eyeCap === 'led_visor' || profile.archetypeTag === 'robot_visor';
  const isDotInkOrSketch =
    eyeCap === 'dot_ink' ||
    isTransparentLineart ||
    (profile.eyes.length > 0 && profile.eyes[0].visualKind === 'dot_ink');
  const isOccluded = profile.occluderKind !== 'none' || profile.mouthRealityMode === 'C_none_or_occluded';
  const isFaceless =
    !hasExplicitFace ||
    profile.archetypeTag === 'faceless_organic' ||
    profile.archetypeTag === 'faceless_vehicle';
  const isNonHumanoidMouth =
    mouthCap === 'beak_hinge' ||
    mouthCap === 'muzzle_jaw_hinge' ||
    mouthCap === 'mech_jaw_plate' ||
    mouthCap === 'visor_eq_vent';
  const isSideNotch =
    Boolean(input.isSideProfile) ||
    mouthCap === 'delicate_cel_slit' ||
    (input.psiEffRad !== undefined && Math.abs(input.psiEffRad) > 0.85);

  const eyeCount = isFaceless ? 0 : Math.min(4, Math.max(0, cap.eyeCount || profile.eyes.length));
  const mouthMode: MouthRealityMode = profile.mouthRealityMode;
  const mouthModeInt = MOUTH_REALITY_MODE_TO_INT[mouthMode] ?? 0;

  // ---- 3. Gaze, Ballistic Saccades, Catmull-Rom Drift & 3-Frame VOR Eye-Lead (FR-12, FC-01, AC-07) ----
  const headYawRad = Number.isFinite(input.headYawRad) ? input.headYawRad! : 0;
  const headYawVel = Number.isFinite(input.headYawVelRadPerSec) ? input.headYawVelRadPerSec! : 0;
  const headPitchRad = Number.isFinite(input.headPitchRad) ? input.headPitchRad! : 0;
  const headPitchVel = Number.isFinite(input.headPitchVelRadPerSec) ? input.headPitchVelRadPerSec! : 0;
  const gazeLockMode: FacialGazeLockMode = input.gazeLockMode ?? 'free';

  let gazeU = 0;
  let gazeV = 0;
  let irisSquashScalar = 1;
  let irisSquashX = 1;
  let irisSquashY = 1;

  if (!isFaceless && !isSunglasses && eyeCount > 0) {
    evaluateSaccadeAndDrift(timeSec, seed, gazeLockMode, _dartScratch);
    state.eyeDartX = _dartScratch.eyeDartX;
    state.eyeDartY = _dartScratch.eyeDartY;

    // 3-Frame VOR eye-lead anticipation at tau = t + 0.105 s:
    // theta_x_eye = theta_x_world(t + 0.105) - psi_head(t) + eye-lead velocity anticipation
    const psiLead = headYawRad + headYawVel * VOR_EYE_LEAD_SEC;
    const pitchLead = headPitchRad + headPitchVel * VOR_EYE_LEAD_SEC;
    const lookX = Number.isFinite(input.lookAtX) ? input.lookAtX! : 0;
    const lookY = Number.isFinite(input.lookAtY) ? input.lookAtY! : 0;
    const lookVx = Number.isFinite(input.lookAtVelX) ? input.lookAtVelX! : 0;
    const lookVy = Number.isFinite(input.lookAtVelY) ? input.lookAtVelY! : 0;

    const thetaXWorld = lookX + lookVx * VOR_EYE_LEAD_SEC;
    const thetaYWorld = lookY + lookVy * VOR_EYE_LEAD_SEC;

    const thetaXEye = thetaXWorld - headYawRad + (psiLead - headYawRad);
    const thetaYEye = thetaYWorld - headPitchRad + (pitchLead - headPitchRad);

    let gx = thetaXEye / EYE_GAZE_MAX_YAW_RAD + state.eyeDartX * 3.5;
    let gy = thetaYEye / EYE_GAZE_MAX_PITCH_RAD + state.eyeDartY * 3.5;

    // Disk clamp ||g|| <= 1 (and clear_glasses inner-lens clamp <= 0.72)
    const maxDiskR = isClearGlasses ? 0.72 : 1.0;
    const r = Math.hypot(gx, gy);
    if (r > maxDiskR) {
      const s = maxDiskR / r;
      gx *= s;
      gy *= s;
    }

    state.gazeSolvedX = gx;
    state.gazeSolvedY = gy;

    // Mirror-sign conversion (B20:68)
    const gazeRestX = input.hasMirror ? -gx : gx;
    const gazeRestY = gy;

    // cos(headYaw) foreshortening (AC-07)
    const foreshortenX = Math.max(0.25, Math.abs(Math.cos(headYawRad)));
    let maxDu = 0;
    let maxDv = 0;
    if (auxAtlas) {
      maxDu = auxAtlas.maxGazeShiftUV.du;
      maxDv = auxAtlas.maxGazeShiftUV.dv;
    } else if (profile.eyes.length > 0) {
      for (let i = 0; i < profile.eyes.length; i++) {
        if (profile.eyes[i].maxGazeShiftUV.du > maxDu) maxDu = profile.eyes[i].maxGazeShiftUV.du;
        if (profile.eyes[i].maxGazeShiftUV.dv > maxDv) maxDv = profile.eyes[i].maxGazeShiftUV.dv;
      }
    }

    const effMaxDu = maxDu * foreshortenX * (isClearGlasses ? 0.78 : 1.0);
    const effMaxDv = maxDv * (isClearGlasses ? 0.78 : 1.0);
    gazeU = gazeRestX * effMaxDu;
    gazeV = gazeRestY * effMaxDv;

    // Spherical iris squash s_parallel(g) = sqrt(1 - 0.16 * ||g||^2)
    irisSquashScalar = evaluateSphericalIrisSquash(gx, gy);
    const gMagSq = gx * gx + gy * gy;
    if (gMagSq > 1e-8) {
      const invG = 1 / gMagSq;
      const loss = 1 - irisSquashScalar;
      irisSquashX = 1 - loss * (gx * gx * invG);
      irisSquashY = 1 - loss * (gy * gy * invG);
    }
  } else {
    state.eyeDartX = 0;
    state.eyeDartY = 0;
    state.gazeSolvedX = 0;
    state.gazeSolvedY = 0;
  }

  state.gazeU = gazeU;
  state.gazeV = gazeV;
  state.irisSquashScalar = irisSquashScalar;
  state.irisSquashX = irisSquashX;
  state.irisSquashY = irisSquashY;

  // ---- 4. 80/20 Asymmetric Blink Envelope + L/R Stagger + 8|12|24 Peak Preservation ----
  let blinkL = 0;
  let blinkR = 0;
  let blink2 = 0;
  let blink3 = 0;

  if (!isFaceless && !isSunglasses && eyeCount > 0) {
    blinkL = evaluateBlinkEnvelopeAtTime(timeSec, seed, emotion, 0, eyeCount, stepFps);
    blinkR =
      eyeCount >= 2
        ? evaluateBlinkEnvelopeAtTime(timeSec, seed, emotion, 1, eyeCount, stepFps)
        : blinkL;
    if (eyeCount >= 3) {
      blink2 = evaluateBlinkEnvelopeAtTime(timeSec, seed, emotion, 2, eyeCount, stepFps);
    }
    if (eyeCount >= 4) {
      blink3 = evaluateBlinkEnvelopeAtTime(timeSec, seed, emotion, 3, eyeCount, stepFps);
    }
  }

  state.blinkL = blinkL;
  state.blinkR = blinkR;
  state.blink2 = blink2;
  state.blink3 = blink3;
  // Transparent lineart dot eye squash (sy: 1.0 -> 0.12)
  state.dotEyeScaleY_L = 1 - 0.88 * blinkL;
  state.dotEyeScaleY_R = 1 - 0.88 * blinkR;

  // ---- 5. 3-Frame Coarticulation + TMJ Spring (42 rad/s) + 45 s^-1 Bilabial Lock ----
  let curViseme: VisemeId = input.viseme ?? 'closed';
  let curEnergy = Number.isFinite(input.vocalEnergy)
    ? clamp01(input.vocalEnergy!)
    : Number.isFinite(input.mouthOpen)
      ? clamp01(input.mouthOpen!)
      : 0;
  let curAccent = Number.isFinite(input.accent) ? clamp01(input.accent!) : 0;

  let wAA = 0;
  let wEE = 0;
  let wOH = 0;
  let wOO = 0;
  let wFV = 0;
  let bilabialDominance = 0;
  let totalWeight = 0;

  const vf = input.voiceFrames;
  if (vf && vf.length > 0) {
    const cIdx = findVoiceFrameIndex(vf, timeSec, state._voiceFrameCursor);
    state._voiceFrameCursor = cIdx;
    const center = vf[cIdx];
    curViseme = center.viseme;
    curEnergy = clamp01(center.energy);
    if (center.accent !== undefined && Number.isFinite(center.accent)) {
      curAccent = clamp01(center.accent);
    }

    const lo = Math.max(0, cIdx - 3);
    const hi = Math.min(vf.length - 1, cIdx + 3);
    for (let i = lo; i <= hi; i++) {
      const f = vf[i];
      const dtAbs = Math.abs(f.t - timeSec);
      if (f.viseme === 'closed') {
        const w = BILABIAL_LOCK_ALPHA * Math.exp(-BILABIAL_LOCK_BETA_PER_SEC * dtAbs);
        bilabialDominance += w;
        totalWeight += w;
      } else {
        const e = clamp01(f.energy);
        const w = (0.4 + 0.8 * e) * Math.exp(-VOWEL_COARTIC_BETA_PER_SEC * dtAbs);
        totalWeight += w;
        if (f.viseme === 'AA') wAA += w * (0.45 + 0.55 * e);
        else if (f.viseme === 'EE') wEE += w * (0.45 + 0.55 * e);
        else if (f.viseme === 'OH') wOH += w * (0.45 + 0.55 * e);
        else if (f.viseme === 'OO') wOO += w * (0.45 + 0.55 * e);
        else if (f.viseme === 'FV') wFV += w * (0.45 + 0.55 * e);
      }
    }
  } else {
    // Direct frame / 3-slot neighbor coarticulation
    const addSlot = (v: VisemeId | undefined, dtAbs: number, e: number): void => {
      if (!v) return;
      if (v === 'closed') {
        const w = BILABIAL_LOCK_ALPHA * Math.exp(-BILABIAL_LOCK_BETA_PER_SEC * dtAbs);
        bilabialDominance += w;
        totalWeight += w;
      } else {
        const w = (0.4 + 0.8 * e) * Math.exp(-VOWEL_COARTIC_BETA_PER_SEC * dtAbs);
        totalWeight += w;
        if (v === 'AA') wAA += w * (0.45 + 0.55 * e);
        else if (v === 'EE') wEE += w * (0.45 + 0.55 * e);
        else if (v === 'OH') wOH += w * (0.45 + 0.55 * e);
        else if (v === 'OO') wOO += w * (0.45 + 0.55 * e);
        else if (v === 'FV') wFV += w * (0.45 + 0.55 * e);
      }
    };

    addSlot(curViseme, 0, curEnergy);
    if (input.prevViseme) {
      addSlot(
        input.prevViseme,
        Math.max(0.01, input.timeSincePrevVisemeSec ?? 0.042),
        curEnergy * 0.7
      );
    }
    if (input.nextViseme) {
      addSlot(
        input.nextViseme,
        Math.max(0.01, input.timeToNextVisemeSec ?? 0.042),
        curEnergy * 0.7
      );
    }
  }

  const bilabialLockActive =
    Boolean(input.isBilabialClosed) ||
    curViseme === 'closed' ||
    (totalWeight > 1e-5 && bilabialDominance / totalWeight >= 0.52);

  if (totalWeight > 1e-5) {
    const invT = 1 / totalWeight;
    wAA = clamp01(wAA * invT);
    wEE = clamp01(wEE * invT);
    wOH = clamp01(wOH * invT);
    wOO = clamp01(wOO * invT);
    wFV = clamp01(wFV * invT);
  }

  // Raw target jaw opening from speech + surprise
  const rawMouthOpen =
    input.mouthOpen !== undefined && Number.isFinite(input.mouthOpen)
      ? clamp01(input.mouthOpen)
      : curEnergy;
  let targetJawOpen = bilabialLockActive
    ? 0
    : clamp01(Math.max(rawMouthOpen, wAA * 0.85 + wOH * 0.72 + wEE * 0.45 + wOO * 0.36 + wFV * 0.2));

  if (!bilabialLockActive && state.emoW2 > 0.25 && targetJawOpen < 0.28) {
    // Subtle jaw drop on surprised
    targetJawOpen = Math.max(targetJawOpen, state.emoW2 * 0.28);
  }

  // TMJ 2nd-order spring (omega_n = 42 rad/s, critically damped zeta = 0.92)
  if (isSeekOrReset) {
    state.tmjJawPos = targetJawOpen;
    state.tmjJawVel = 0;
  } else {
    const subSteps = Math.max(1, Math.min(16, Math.ceil(dtSec / 0.008)));
    const subDt = dtSec / subSteps;
    const w2 = TMJ_SPRING_OMEGA_N * TMJ_SPRING_OMEGA_N;
    const damp = 2 * 0.92 * TMJ_SPRING_OMEGA_N;
    for (let s = 0; s < subSteps; s++) {
      const acc = w2 * (targetJawOpen - state.tmjJawPos) - damp * state.tmjJawVel;
      state.tmjJawVel += acc * subDt;
      state.tmjJawPos = clamp01(state.tmjJawPos + state.tmjJawVel * subDt);
    }
  }

  // Enforce 45 s^-1 bilabial lock: jaw_open === 0 across M/B/P (30–120 ms) even during rapid speech
  if (bilabialLockActive) {
    state.tmjJawPos = 0;
    if (state.tmjJawVel > 0) state.tmjJawVel = 0;
    wAA = 0;
    wEE = 0;
    wOH = 0;
    wOO = 0;
    wFV = 0;
  }

  const jawOpen = state.tmjJawPos;
  let jawClose = 0;
  let jawDipPx = 0;
  let headPitchImpulseRad = 0;
  let scarfBeardRootPinImpulse = 0;
  const syllabicImpulse = clamp01(Math.max(curEnergy, rawMouthOpen));
  let mechJawEnergy = 0;

  // ---- 6. 4-Mode Mouth & Non-Humanoid Routing (B15, FC-07) ----
  const selectedCustomKey = selectCustomMouthKey(curViseme, jawOpen, emotion);
  state.activeCustomMouthKey = selectedCustomKey;

  if (isFaceless) {
    // Faceless (`hasExplicitFace = false`): 0 mouth channels, 0 synthetic eyes/brows/mouths
    state.jawOpen = 0;
    state.jawClose = 0;
    jawDipPx = 0;
    headPitchImpulseRad = isOccluded ? syllabicImpulse * 0.042 : 0;
    scarfBeardRootPinImpulse = isOccluded ? syllabicImpulse : 0;
    mechJawEnergy = 0;
  } else if (mouthMode === 'C_none_or_occluded') {
    // C_none_or_occluded: 0 mouth channels, 0 synthetic mouth pixels; route I_syll to jawDip/cheek/XPBD/pitch
    state.jawOpen = 0;
    state.jawClose = 0;
    if (hasExplicitFace && !isRigidMechanical) {
      jawDipPx = clamp(syllabicImpulse * 2.5, 0, 2.5);
      outF32[27] = clamp01(outF32[27] + syllabicImpulse * 0.25);
      outF32[28] = clamp01(outF32[28] + syllabicImpulse * 0.25);
    } else {
      jawDipPx = 0; // 0 on rigid_plate or faceless
    }
    headPitchImpulseRad = syllabicImpulse * 0.042;
    scarfBeardRootPinImpulse = syllabicImpulse * (isOccluded ? 1.0 : 0.45);
  } else if (mouthCap === 'visor_eq_vent') {
    // Rigid robot EQ vent: 0 organic lip warp, drives u_faceFxParams[1].x & eqEnergy
    mechJawEnergy = syllabicImpulse;
    state.jawOpen = 0;
    state.jawClose = 0;
  } else if (mouthCap === 'mech_jaw_plate') {
    // Rigid mechanical jaw plate: step-quantized or crisp plate drop via u_faceFxParams[1].x + rigid ch 5
    mechJawEnergy = bilabialLockActive ? 0 : jawOpen;
    outF32[5] = bilabialLockActive ? 0 : jawOpen;
    state.jawOpen = outF32[5];
    state.jawClose = 0;
  } else {
    // A_closed_line, B_open_cavity, D_custom_sheet, beak_hinge, muzzle_jaw_hinge, side_notch
    outF32[0] = wAA;
    outF32[1] = wEE;
    outF32[2] = wOH;
    outF32[3] = wOO;
    outF32[4] = wFV;
    outF32[5] = jawOpen;

    if (mouthMode === 'B_open_cavity') {
      // Mod B already_open: jaw_close (ch 6 in [0, 1]) closes lower lip over upper teeth on M/B/P!
      jawClose = bilabialLockActive ? 1.0 : clamp01(1 - jawOpen / 0.16);
      outF32[6] = jawClose;
    } else {
      outF32[6] = 0;
    }

    if (bilabialLockActive) {
      // Mentalis lip-press cue on M/B/P
      outF32[14] = 0.35;
    }

    // Non-humanoid & side-notch routing
    if (mouthCap === 'beak_hinge') {
      outF32[7] = bilabialLockActive ? 0 : clamp01(jawOpen * 0.42); // beak_upper_flex
    } else if (mouthCap === 'muzzle_jaw_hinge') {
      const twitch = clamp01(syllabicImpulse * 0.32 + state.emoW3 * 0.25);
      outF32[10] = twitch; // whisker_cheek_twitch_L
      outF32[11] = twitch; // whisker_cheek_twitch_R
      outF32[29] = clamp01(syllabicImpulse * 0.45 + state.emoW5 * 0.4); // snout_nostril_flare
    }

    if (isSideNotch) {
      // Forward lip protrusion on OO/OH in profile view
      outF32[12] = clamp01(Math.max(outF32[12], wOO * 0.78 + wOH * 0.52));
    }

    state.jawOpen = jawOpen;
    state.jawClose = jawClose;
  }

  state.jawDipPx = jawDipPx;
  state.headPitchImpulseRad = headPitchImpulseRad;
  state.scarfBeardRootPinImpulse = scarfBeardRootPinImpulse;
  state.syllabicImpulse = syllabicImpulse;
  state.mechJawEnergy = mechJawEnergy;

  // ---- 7. Emotion FACS Coupling (Duchenne, Smirk Exclusivity, AU1+AU4, Prosodic Brow Beat) ----
  if (!isFaceless) {
    // Prosodic accent > 0.68 brow beat with 220 ms refractory
    if (curAccent > BROW_BEAT_ACCENT_THRESHOLD && timeSec - state.lastBrowBeatTimeSec >= BROW_BEAT_REFRACTORY_SEC) {
      state.lastBrowBeatTimeSec = timeSec;
      state.browBeatPulse = 1.0;
    } else if (!isSeekOrReset && state.browBeatPulse > 0) {
      state.browBeatPulse = Math.max(0, state.browBeatPulse - dtSec / 0.18);
    } else if (isSeekOrReset) {
      state.browBeatPulse = curAccent > BROW_BEAT_ACCENT_THRESHOLD ? 0.85 : 0;
    }

    const wTired = state.emoW1;
    const wSurp = state.emoW2;
    const wHappy = state.emoW3;
    const wDet = state.emoW4;
    const wAngry = state.emoW5;

    // Duchenne: AU12 -> AU6 -> AU7 * (1 - blink)
    const au12 = wHappy * 0.85;
    const au6 = wHappy * 0.72;
    const au7 = clamp01(wHappy * 0.48 + wDet * 0.32 + wAngry * 0.44 + wTired * 0.55);

    const blinkMaskL = 1 - blinkL;
    const blinkMaskR = 1 - blinkR;

    // Per-side smile / frown exclusivity (skip ch 10..11 overwrite on muzzle_jaw_hinge whisker mode)
    if (mouthMode !== 'C_none_or_occluded' && !isLedVisor) {
      const smileL = clamp01(au12);
      const smileR = clamp01(au12);
      const frownBase = clamp01(wAngry * 0.65 + wTired * 0.45);
      if (smileL >= frownBase) {
        outF32[8] = smileL;
        if (mouthCap !== 'muzzle_jaw_hinge') outF32[10] = 0;
      } else {
        outF32[8] = 0;
        if (mouthCap !== 'muzzle_jaw_hinge') outF32[10] = frownBase;
      }
      if (smileR >= frownBase) {
        outF32[9] = smileR;
        if (mouthCap !== 'muzzle_jaw_hinge') outF32[11] = 0;
      } else {
        outF32[9] = 0;
        if (mouthCap !== 'muzzle_jaw_hinge') outF32[11] = frownBase;
      }

      // Angry tense / pucker & determined chin press
      if (!isSideNotch) {
        outF32[12] = clamp01(Math.max(outF32[12], wAngry * 0.35 + wDet * 0.25));
      }
      outF32[14] = clamp01(Math.max(outF32[14], wDet * 0.38 + wAngry * 0.25));
    }

    // Blinks & squints (eyes 0..1 on ch 15..16, squint/eyes 2..3 on ch 17..18)
    outF32[15] = blinkL;
    outF32[16] = blinkR;
    const squintL = clamp01(au7 * blinkMaskL);
    const squintR = clamp01(au7 * blinkMaskR);
    outF32[17] = eyeCount >= 3 ? Math.max(squintL, blink2) : squintL;
    outF32[18] = eyeCount >= 4 ? Math.max(squintR, blink3) : squintR;

    // Eye wide (AU5, clamped on clear_glasses & sunglasses)
    const eyeWideCap = isSunglasses ? 0 : isClearGlasses ? 0.35 : 1.0;
    const wideVal = clamp01(wSurp * 0.9 * (1 - Math.max(blinkL, blinkR))) * eyeWideCap;
    outF32[19] = wideVal;
    outF32[20] = wideVal;

    // Brows: AU1+AU4 /\ worry, AU1+AU2 surprise, AU4 angry, + prosodic brow beats
    const beatBoost = state.browBeatPulse * 0.45;
    const browInner = clamp01(wSurp * 0.85 + wTired * 0.62 + wHappy * 0.25 + beatBoost);
    const browOuter = clamp01(wSurp * 0.9 + wHappy * 0.55 + wDet * 0.22 + beatBoost * 0.8);
    const browDown = clamp01(wAngry * 0.92 + wDet * 0.65 + wTired * 0.34);

    outF32[21] = browInner;
    outF32[22] = browInner;
    outF32[23] = browOuter;
    outF32[24] = browOuter;
    outF32[25] = browDown;
    outF32[26] = browDown;

    // Cheek raise / puff (ch 27..28)
    outF32[27] = clamp01(Math.max(outF32[27], au6));
    outF32[28] = clamp01(Math.max(outF32[28], au6));

    // Nose scrunch / flare (ch 29)
    outF32[29] = clamp01(Math.max(outF32[29], wAngry * 0.58));
  }

  // Turnaround correspondence weights (ch 30..31)
  outF32[30] = Number.isFinite(input.viewCorrPrev) ? clamp01(input.viewCorrPrev!) : 0;
  outF32[31] = Number.isFinite(input.viewCorrNext) ? clamp01(input.viewCorrNext!) : 0;

  // ---- 8. Analytic p_collar Cranial Squash (FR-04, FC-09) preserving sx * sy * sz = 1 ----
  const actorSqY =
    input.actorSquashY !== undefined && Number.isFinite(input.actorSquashY)
      ? clamp(input.actorSquashY, SQUASH_SPEC.MIN_Y, SQUASH_SPEC.MAX_Y)
      : 1.0;

  let sxHead = 1.0;
  let syHead = 1.0;
  let szHead = 1.0;

  if (!isRigidMechanical && profile.rigidityMode !== 'rigid_plate') {
    const rawSyHead = 1.0 + (actorSqY - 1.0) * SQUASH_SPEC.HEAD_GRADE;
    const rawSxHead = Math.pow(rawSyHead, SQUASH_SPEC.WIDTH_EXPONENT);
    if (profile.rigidityMode === 'semi_rigid') {
      syHead = clamp(rawSyHead, 0.91, 1.1);
      sxHead = clamp(rawSxHead, 0.91, 1.1);
    } else {
      // 'elastic'
      syHead = clamp(rawSyHead, 0.8, 1.24);
      sxHead = clamp(rawSxHead, 0.8, 1.24);
    }
    szHead = 1.0 / Math.max(1e-4, sxHead * syHead);
  }

  state.sxHead = sxHead;
  state.syHead = syHead;
  state.szHead = szHead;

  const collarU = Number.isFinite(input.collarU) ? input.collarU! : 0.5;
  const collarV = Number.isFinite(input.collarV) ? input.collarV! : 0.35;
  const headCenterV = Number.isFinite(input.headCenterV) ? input.headCenterV! : 0.2;
  const headRadiusV = Number.isFinite(input.headRadiusV) ? input.headRadiusV! : 0.14;
  const psiEffRad = Number.isFinite(input.psiEffRad) ? input.psiEffRad! : 0;
  const wrapCenterU = Number.isFinite(input.wrapCenterU) ? input.wrapCenterU! : collarU;
  const wrapCenterV = Number.isFinite(input.wrapCenterV) ? input.wrapCenterV! : headCenterV;
  const wrapRadiusU = Number.isFinite(input.wrapRadiusU) ? input.wrapRadiusU! : 0.22;
  const wrapRadiusV = Number.isFinite(input.wrapRadiusV) ? input.wrapRadiusV! : headRadiusV;
  const wrapDepthScale = Number.isFinite(input.wrapDepthScale) ? input.wrapDepthScale! : 1.0;

  // ---- 9. Write Exact 512 B FacialFrameBlock Layout (`0..127`) ----
  // [32..35] u_gazeShiftUV
  outF32[32] = gazeU;
  outF32[33] = gazeV;
  outF32[34] = irisSquashX;
  outF32[35] = irisSquashY;

  // [36..39] u_eyeBoxL, [40..43] u_eyeBoxR, [44..47] u_mouthBox
  if (auxAtlas) {
    writeRect4(outF32, 36, auxAtlas.eyeBoxL);
    writeRect4(outF32, 40, auxAtlas.eyeBoxR);
    writeRect4(outF32, 44, auxAtlas.mouthBoxRest);
  } else {
    const e0 = profile.eyes[0];
    const e1 = profile.eyes[1];
    if (e0) {
      const invS = 1 / Math.max(1e-4, e0.radiusIso * 2);
      outF32[36] = e0.centerUV.x;
      outF32[37] = e0.centerUV.y;
      outF32[38] = invS;
      outF32[39] = invS;
    } else {
      outF32[36] = 0;
      outF32[37] = 0;
      outF32[38] = 0;
      outF32[39] = 0;
    }
    if (e1) {
      const invS = 1 / Math.max(1e-4, e1.radiusIso * 2);
      outF32[40] = e1.centerUV.x;
      outF32[41] = e1.centerUV.y;
      outF32[42] = invS;
      outF32[43] = invS;
    } else {
      outF32[40] = 0;
      outF32[41] = 0;
      outF32[42] = 0;
      outF32[43] = 0;
    }
    outF32[44] = profile.mouthBoxUV.cx;
    outF32[45] = profile.mouthBoxUV.cy;
    outF32[46] = profile.mouthBoxUV.invW;
    outF32[47] = profile.mouthBoxUV.invH;
  }

  // [48..63] u_eyeIrisAtlasRect[4], [64..79] u_eyeScleraAtlasRect[4]
  for (let k = 0; k < 4; k++) {
    writeRect4(outF32, 48 + k * 4, auxAtlas ? auxAtlas.eyeIrisAtlasRect[k] : null);
    writeRect4(outF32, 64 + k * 4, auxAtlas ? auxAtlas.eyeScleraAtlasRect[k] : null);
  }

  // [80..83] u_mouthCavAtlasRect (selects active tile across all 6 CustomMouthKeys in Mod D)
  let wroteCustomMouth = false;
  if (mouthMode === 'D_custom_sheet' && input.customMouthAtlasRects) {
    const customRect = input.customMouthAtlasRects[selectedCustomKey];
    if (customRect && customRect.length >= 4 && customRect[2] > 0 && customRect[3] > 0) {
      writeRect4(outF32, 80, customRect);
      wroteCustomMouth = true;
    }
  }
  if (!wroteCustomMouth) {
    writeRect4(outF32, 80, auxAtlas ? auxAtlas.mouthCavAtlasRect : null);
  }

  // [84..87] u_cranialSquash
  outF32[84] = collarU;
  outF32[85] = collarV;
  outF32[86] = sxHead;
  outF32[87] = syHead;

  // [88..91] u_headTurnState, [92..95] u_cranialMeta
  outF32[88] = psiEffRad;
  outF32[89] = wrapCenterU;
  outF32[90] = wrapCenterV;
  outF32[91] = wrapRadiusU;

  outF32[92] = headCenterV;
  outF32[93] = headRadiusV;
  outF32[94] = wrapRadiusV;
  outF32[95] = wrapDepthScale;

  // [96..99] u_backHeadFillColor (strictly [0,0,0,0] on transparent_lineart!)
  if (isTransparentLineart) {
    outF32[96] = 0;
    outF32[97] = 0;
    outF32[98] = 0;
    outF32[99] = 0;
  } else {
    const bg = profile.stylePalette.backHeadFillRgba;
    outF32[96] = bg[0] / 255;
    outF32[97] = bg[1] / 255;
    outF32[98] = bg[2] / 255;
    outF32[99] = bg[3] / 255;
  }

  // [100..103] u_visorBox
  const vb = profile.visorBoxUV;
  if (vb) {
    outF32[100] = vb.cx;
    outF32[101] = vb.cy;
    outF32[102] = vb.halfW;
    outF32[103] = vb.halfH;
  } else {
    outF32[100] = 0;
    outF32[101] = 0;
    outF32[102] = 0;
    outF32[103] = 0;
  }

  // [104..111] u_faceFxParams[2]
  outF32[104] = blinkL;
  outF32[105] = blinkR;
  outF32[106] = LID_MEET_Y_80_20; // +0.60
  outF32[107] = isLedVisor ? syllabicImpulse : mechJawEnergy;
  outF32[108] = mechJawEnergy; // u_faceFxParams[1].x (mech_jaw_plate / visor_eq_vent)
  outF32[109] = vb ? vb.cornerR : 0; // u_faceFxParams[1].y
  outF32[110] = szHead; // u_faceFxParams[1].z (sx * sy * sz = 1)
  outF32[111] = jawDipPx; // u_faceFxParams[1].w

  // [112..115] u_faceMetaInt (uvec4: [rowsPerCh, eyeCount, mouthRealityModeInt, archetypeFlags])
  const rowsPerCh =
    input.rowsPerChannel !== undefined && Number.isFinite(input.rowsPerChannel)
      ? Math.max(0, input.rowsPerChannel | 0)
      : 1;
  let archetypeFlags = 0;
  if (hasExplicitFace) archetypeFlags |= FACE_ARCHETYPE_FLAG_HAS_EXPLICIT_FACE;
  if (isRigidMechanical) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_RIGID_MECHANICAL;
  if (isTransparentLineart) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART;
  if (isSunglasses) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_SUNGLASSES;
  if (isClearGlasses) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_CLEAR_GLASSES;
  if (isDotInkOrSketch) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_DOT_INK_OR_SKETCH;
  if (isLedVisor) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_LED_VISOR;
  if (auxAtlas?.hasScleraTiles) archetypeFlags |= FACE_ARCHETYPE_FLAG_HAS_SCLERA_TILES;
  if (auxAtlas?.hasMouthCavityTile) archetypeFlags |= FACE_ARCHETYPE_FLAG_HAS_MOUTH_CAVITY_TILE;
  if (isOccluded) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_OCCLUDED;
  if (isNonHumanoidMouth) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_NON_HUMANOID_MOUTH;
  if (isSideNotch) archetypeFlags |= FACE_ARCHETYPE_FLAG_IS_SIDE_NOTCH;

  let u32Target: Uint32Array | null = null;
  if (outU32 && outU32.length >= 116) {
    u32Target = outU32;
  } else {
    if (
      state._cachedOutBuffer !== outF32.buffer ||
      state._cachedOutByteOffset !== outF32.byteOffset ||
      !state._cachedOutU32
    ) {
      state._cachedOutBuffer = outF32.buffer;
      state._cachedOutByteOffset = outF32.byteOffset;
      state._cachedOutU32 = new Uint32Array(
        outF32.buffer,
        outF32.byteOffset,
        FACIAL_FRAME_BLOCK_FLOATS
      );
    }
    u32Target = state._cachedOutU32;
  }

  u32Target[112] = rowsPerCh >>> 0;
  u32Target[113] = eyeCount >>> 0;
  u32Target[114] = mouthModeInt >>> 0;
  u32Target[115] = archetypeFlags >>> 0;

  // ---- 10. Quantized Face Morph Hash (FC-11 On 2s FBO Cache Invalidation) ----
  // Deadband thresholds: mouthOpen > 0.02 || blink > 0.02 || |deltaGaze| > 0.005
  const qMouthOpen = state.jawOpen > 0.02 ? Math.round(state.jawOpen * 50) : 0;
  const qJawClose = state.jawClose > 0.02 ? Math.round(state.jawClose * 50) : 0;
  const qBlinkL = blinkL > 0.02 ? Math.round(blinkL * 50) : 0;
  const qBlinkR = blinkR > 0.02 ? Math.round(blinkR * 50) : 0;
  const qGazeU = Math.abs(gazeU) > 0.005 ? Math.round(gazeU / 0.005) : 0;
  const qGazeV = Math.abs(gazeV) > 0.005 ? Math.round(gazeV / 0.005) : 0;
  const qVisAA = wAA > 0.02 ? Math.round(wAA * 25) : 0;
  const qVisEE = wEE > 0.02 ? Math.round(wEE * 25) : 0;
  const qVisOH = wOH > 0.02 ? Math.round(wOH * 25) : 0;
  const qVisOO = wOO > 0.02 ? Math.round(wOO * 25) : 0;
  const qVisFV = wFV > 0.02 ? Math.round(wFV * 25) : 0;
  const qEq = mechJawEnergy > 0.02 ? Math.round(mechJawEnergy * 25) : 0;
  const qSx = Math.round(sxHead * 100);
  const qSy = Math.round(syHead * 100);
  const qBrowUp = outF32[21] > 0.02 ? Math.round(outF32[21] * 20) : 0;
  const qBrowDn = outF32[25] > 0.02 ? Math.round(outF32[25] * 20) : 0;
  const qSmile = outF32[8] > 0.02 ? Math.round(outF32[8] * 20) : 0;

  let h = 2166136261;
  h = fnv1aStep(h, qMouthOpen);
  h = fnv1aStep(h, qJawClose);
  h = fnv1aStep(h, qBlinkL);
  h = fnv1aStep(h, qBlinkR);
  h = fnv1aStep(h, qGazeU);
  h = fnv1aStep(h, qGazeV);
  h = fnv1aStep(h, qVisAA);
  h = fnv1aStep(h, qVisEE);
  h = fnv1aStep(h, qVisOH);
  h = fnv1aStep(h, qVisOO);
  h = fnv1aStep(h, qVisFV);
  h = fnv1aStep(h, qEq);
  h = fnv1aStep(h, qSx);
  h = fnv1aStep(h, qSy);
  h = fnv1aStep(h, qBrowUp);
  h = fnv1aStep(h, qBrowDn);
  h = fnv1aStep(h, qSmile);
  h = fnv1aStep(h, customMouthKeyToInt(selectedCustomKey));
  h = fnv1aStep(h, mouthModeInt);
  h = fnv1aStep(h, archetypeFlags);

  state.quantizedFaceMorphHash = h >>> 0;

  // [116..127] u_facialReserved[3]
  outF32[116] = irisSquashScalar;
  outF32[117] = evaluateCompactScleraWarp(0.5);
  outF32[118] = headPitchImpulseRad;
  outF32[119] = scarfBeardRootPinImpulse;
  outF32[120] = jawDipPx;
  outF32[121] = customMouthKeyToInt(selectedCustomKey);
  outF32[122] = blink2;
  outF32[123] = blink3;
  outF32[124] = syllabicImpulse;
  outF32[125] = state.browBeatPulse;
  outF32[126] = (h & 0xffffff) >>> 0;
  outF32[127] = 0;

  return state.quantizedFaceMorphHash;
}

export function colorToRgbTriplet(colorStr: string): { r: number; g: number; b: number } {
  if (!colorStr) return { r: 250, g: 243, b: 228 };
  const s = colorStr.trim().toLowerCase();
  if (s.startsWith('#')) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      return {
        r: parseInt(hex[0] + hex[0], 16) || 250,
        g: parseInt(hex[1] + hex[1], 16) || 243,
        b: parseInt(hex[2] + hex[2], 16) || 228,
      };
    }
    if (hex.length >= 6) {
      return {
        r: parseInt(hex.slice(0, 2), 16) || 250,
        g: parseInt(hex.slice(2, 4), 16) || 243,
        b: parseInt(hex.slice(4, 6), 16) || 228,
      };
    }
  }
  const rgbMatch = s.match(/rgba?\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
  if (rgbMatch) {
    return {
      r: parseInt(rgbMatch[1], 10),
      g: parseInt(rgbMatch[2], 10),
      b: parseInt(rgbMatch[3], 10),
    };
  }
  return { r: 250, g: 243, b: 228 };
}

/**
 * Legacy Cutout Puppet Fallback Helper (`FR-07`, `FR-09`) replacing retired `drawCartoonMouth`
 * sticker stamping in `puppetEngine.ts`. Zero catchlight blobs, enforces `M/B/P` bilabial lock,
 * and supports all 6 `CustomMouthKey`s (`closed | A | E | O | U | smile`).
 */
export function dispatchLegacyPuppetMouthActing(
  ctx: CanvasRenderingContext2D,
  params: LegacyPuppetMouthDispatchParams
): LegacyPuppetMouthDispatchResult {
  const {
    x,
    y,
    scale,
    viseme,
    mouthOpen,
    tiltRad,
    maskUnderlayColor,
    hasDrawnMouth = false,
    customMouths,
    inkColor = '#1C1917',
    emotion = 'neutral',
    facialProfile,
  } = params;

  if (facialProfile?.mouthRealityMode === 'C_none_or_occluded') {
    return {
      dispatched: false,
      viseme,
      mouthOpen: 0,
      maskUnderlayColor,
      hasDrawnMouth,
      usedCustomSprite: false,
      selectedCustomKey: 'closed',
    };
  }

  const isBilabial = viseme === 'closed' || mouthOpen < 0.06;
  const effectiveOpen = isBilabial ? 0 : clamp01(mouthOpen);
  const selectedKey = selectCustomMouthKey(viseme, effectiveOpen, emotion);
  const customSprite = isBilabial
    ? customMouths?.closed
    : customMouths?.[selectedKey] ??
      customMouths?.A ??
      customMouths?.O ??
      customMouths?.E ??
      customMouths?.U ??
      customMouths?.smile;

  if (isBilabial && !customSprite) {
    return {
      dispatched: false,
      viseme,
      mouthOpen: 0,
      maskUnderlayColor,
      hasDrawnMouth,
      usedCustomSprite: false,
      selectedCustomKey: selectedKey,
    };
  }

  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(Number.isFinite(tiltRad) ? tiltRad : 0);
  const s = clamp(Number.isFinite(scale) ? scale : 1, 0.65, 1.45);

  // Soft antialiased feathered radial blend underlay (eliminating harsh white sticker ellipse)
  if (hasDrawnMouth && maskUnderlayColor && (effectiveOpen > 0.08 || Boolean(customSprite))) {
    const rx = (18 + effectiveOpen * 6) * s;
    const ry = (12 + effectiveOpen * 7) * s;
    const rgb = colorToRgbTriplet(maskUnderlayColor);

    if (typeof ctx.createRadialGradient === 'function' && typeof ctx.scale === 'function') {
      ctx.save();
      ctx.beginPath();
      const aspect = ry / Math.max(1e-4, rx);
      ctx.scale(1, aspect);
      const grad = ctx.createRadialGradient(0, 0, rx * 0.35, 0, 0, rx);
      grad.addColorStop(0, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0.98)`);
      grad.addColorStop(0.65, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0.85)`);
      grad.addColorStop(0.88, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0.35)`);
      grad.addColorStop(1, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0)`);
      ctx.fillStyle = grad;
      ctx.arc(0, 0, rx, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    } else {
      ctx.fillStyle = maskUnderlayColor;
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  if (customSprite) {
    const w = 34 * s;
    const h = 24 * s;
    ctx.drawImage(customSprite, -w * 0.5, -h * 0.5, w, h);
    ctx.restore();
    return {
      dispatched: true,
      viseme,
      mouthOpen: effectiveOpen,
      maskUnderlayColor,
      hasDrawnMouth,
      usedCustomSprite: true,
      selectedCustomKey: selectedKey,
    };
  }

  // Clean style-matched ink contour mouth (zero white catchlight blobs)
  // Fed by facialProfile stylePalette if available
  const resolvedInkColor = facialProfile?.stylePalette?.inkRgba
    ? `rgba(${facialProfile.stylePalette.inkRgba.join(',')})`
    : inkColor;
  const resolvedCavityColor = facialProfile?.stylePalette?.cavityRgba
    ? `rgba(${facialProfile.stylePalette.cavityRgba.join(',')})`
    : resolvedInkColor;

  const w = (viseme === 'OO' ? 9 : viseme === 'OH' ? 12 : 16) * s;
  const h = (viseme === 'AA' ? 11 : viseme === 'OH' ? 10 : 7) * effectiveOpen * s;
  ctx.fillStyle = resolvedCavityColor;
  ctx.strokeStyle = resolvedInkColor;
  ctx.lineWidth = Math.max(1.6, 2.2 * s);
  ctx.lineCap = 'round';
  ctx.beginPath();
  if (viseme === 'FV') {
    ctx.moveTo(-w * 0.85, 0);
    ctx.quadraticCurveTo(0, h * 0.45 + 2 * s, w * 0.85, 0);
    ctx.stroke();
  } else {
    ctx.ellipse(0, 0, Math.max(3, w * 0.65), Math.max(2, h), 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();

  return {
    dispatched: true,
    viseme,
    mouthOpen: effectiveOpen,
    maskUnderlayColor,
    hasDrawnMouth,
    usedCustomSprite: false,
    selectedCustomKey: selectedKey,
  };
}

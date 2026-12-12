import type { FilmAudioMixMode, FilmEmotionId, WorldSetId } from '../types/film';

/**
 * KÂĞIT 2.5D Film Director — Adaptive 5-Stem Procedural Score Engine.
 * Pure, cycle-free leaf module: imports ONLY types from `../types/film`.
 * Synthesizes deterministic, zero-NaN 5-stem musical beds (pad, bass, melody,
 * percussion, accent) tailored to world set, emotion, and dialogue ducking.
 */

export const SCORE_STEM_IDS = ['pad', 'bass', 'melody', 'percussion', 'accent'] as const;

export type ScoreStemId = (typeof SCORE_STEM_IDS)[number];

export interface ScoreStemBuffers {
  pad: Float32Array;
  bass: Float32Array;
  melody: Float32Array;
  percussion: Float32Array;
  accent: Float32Array;
  mix: Float32Array;
  sampleRate: number;
  durationSec: number;
  bpm: number;
  keyRootHz: number;
}

export interface ScoreChordSpec {
  /** Semitone offset from keyRootHz for the chord root */
  rootOffset: number;
  /** Semitone intervals forming the chord relative to chord root */
  intervals: readonly number[];
}

export interface ScoreMusicalProfile {
  worldSetId: string;
  emotion: FilmEmotionId;
  /** Scale intervals in semitones relative to keyRootHz */
  scaleIntervals: readonly number[];
  /** 4-bar chord progression loop */
  chordProgression: readonly [ScoreChordSpec, ScoreChordSpec, ScoreChordSpec, ScoreChordSpec];
  /** Tempo in beats per minute, clamped to [72, 144] */
  bpm: number;
  /** Tonic root frequency in Hz */
  keyRootHz: number;
  /** Per-stem mix weights in [0, 1.5] */
  stemGains: Record<ScoreStemId, number>;
  /** Timbral warmth/brightness character */
  timbre: 'warm' | 'bright' | 'dark' | 'ethereal' | 'driving';
}

export interface SynthesizeScoreOptions {
  durationSec: number;
  sampleRate?: number;
  worldSetId?: WorldSetId | string;
  emotion?: FilmEmotionId;
  seed?: number;
  stemGains?: Partial<Record<ScoreStemId, number>>;
  dialogueActiveMask?: Uint8Array | null;
  maskSampleRateHz?: number;
}

// ---------------------------------------------------------------------------
// Scale & Chord Primitives
// ---------------------------------------------------------------------------

const SCALES = {
  majorPentatonic: [0, 2, 4, 7, 9, 12, 14, 16] as const,
  minorPentatonic: [0, 3, 5, 7, 10, 12, 15, 17] as const,
  dorian: [0, 2, 3, 5, 7, 9, 10, 12] as const,
  lydian: [0, 2, 4, 6, 7, 9, 11, 12] as const,
  aeolian: [0, 2, 3, 5, 7, 8, 10, 12] as const,
  mixolydian: [0, 2, 4, 5, 7, 9, 10, 12] as const,
  phrygian: [0, 1, 3, 5, 7, 8, 10, 12] as const,
  major: [0, 2, 4, 5, 7, 9, 11, 12] as const,
} as const;

const CHORD_MAJOR_7: readonly number[] = [0, 4, 7, 11];
const CHORD_MAJOR: readonly number[] = [0, 4, 7, 12];
const CHORD_MINOR_7: readonly number[] = [0, 3, 7, 10];
const CHORD_MINOR: readonly number[] = [0, 3, 7, 12];
const CHORD_SUS2: readonly number[] = [0, 2, 7, 12];
const CHORD_SUS4: readonly number[] = [0, 5, 7, 12];
const CHORD_POWER: readonly number[] = [0, 7, 12, 19];

interface WorldMusicBase {
  keyRootHz: number;
  bpm: number;
  scaleIntervals: readonly number[];
  chordProgression: readonly [ScoreChordSpec, ScoreChordSpec, ScoreChordSpec, ScoreChordSpec];
  timbre: ScoreMusicalProfile['timbre'];
  stemGains: Record<ScoreStemId, number>;
}

const WORLD_BASE_PROFILES: Record<string, WorldMusicBase> = {
  'rainy-alley': {
    keyRootHz: 146.83, // D3
    bpm: 84,
    scaleIntervals: SCALES.dorian,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MINOR_7 },
      { rootOffset: 5, intervals: CHORD_SUS2 },
      { rootOffset: 3, intervals: CHORD_MAJOR_7 },
      { rootOffset: 7, intervals: CHORD_MINOR_7 },
    ],
    timbre: 'dark',
    stemGains: { pad: 0.72, bass: 0.65, melody: 0.58, percussion: 0.42, accent: 0.52 },
  },
  'golden-hill': {
    keyRootHz: 174.61, // F3
    bpm: 92,
    scaleIntervals: SCALES.majorPentatonic,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MAJOR_7 },
      { rootOffset: 7, intervals: CHORD_SUS2 },
      { rootOffset: 9, intervals: CHORD_MINOR_7 },
      { rootOffset: 5, intervals: CHORD_MAJOR_7 },
    ],
    timbre: 'warm',
    stemGains: { pad: 0.75, bass: 0.6, melody: 0.68, percussion: 0.38, accent: 0.55 },
  },
  'moonlit-forest': {
    keyRootHz: 164.81, // E3
    bpm: 78,
    scaleIntervals: SCALES.aeolian,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MINOR_7 },
      { rootOffset: 8, intervals: CHORD_MAJOR_7 },
      { rootOffset: 3, intervals: CHORD_SUS2 },
      { rootOffset: 7, intervals: CHORD_MINOR },
    ],
    timbre: 'ethereal',
    stemGains: { pad: 0.78, bass: 0.55, melody: 0.62, percussion: 0.3, accent: 0.6 },
  },
  forest: {
    keyRootHz: 164.81, // E3
    bpm: 80,
    scaleIntervals: SCALES.aeolian,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MINOR_7 },
      { rootOffset: 8, intervals: CHORD_MAJOR_7 },
      { rootOffset: 3, intervals: CHORD_SUS2 },
      { rootOffset: 7, intervals: CHORD_MINOR },
    ],
    timbre: 'ethereal',
    stemGains: { pad: 0.76, bass: 0.56, melody: 0.62, percussion: 0.34, accent: 0.58 },
  },
  'cosmic-nebula': {
    keyRootHz: 155.56, // Eb3
    bpm: 88,
    scaleIntervals: SCALES.lydian,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MAJOR_7 },
      { rootOffset: 2, intervals: CHORD_SUS2 },
      { rootOffset: 7, intervals: CHORD_MAJOR_7 },
      { rootOffset: -2, intervals: CHORD_SUS4 },
    ],
    timbre: 'ethereal',
    stemGains: { pad: 0.85, bass: 0.58, melody: 0.6, percussion: 0.35, accent: 0.66 },
  },
  'concert-stage': {
    keyRootHz: 220.0, // A3
    bpm: 120,
    scaleIntervals: SCALES.mixolydian,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MAJOR },
      { rootOffset: 10, intervals: CHORD_MAJOR },
      { rootOffset: 5, intervals: CHORD_MAJOR },
      { rootOffset: 7, intervals: CHORD_SUS4 },
    ],
    timbre: 'bright',
    stemGains: { pad: 0.62, bass: 0.78, melody: 0.74, percussion: 0.76, accent: 0.62 },
  },
  'canyon-chase': {
    keyRootHz: 146.83, // D3
    bpm: 132,
    scaleIntervals: SCALES.phrygian,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_POWER },
      { rootOffset: 1, intervals: CHORD_POWER },
      { rootOffset: 5, intervals: CHORD_MINOR },
      { rootOffset: 7, intervals: CHORD_POWER },
    ],
    timbre: 'driving',
    stemGains: { pad: 0.54, bass: 0.84, melody: 0.7, percussion: 0.85, accent: 0.68 },
  },
  'cozy-living-room': {
    keyRootHz: 130.81, // C3
    bpm: 82,
    scaleIntervals: SCALES.majorPentatonic,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MAJOR_7 },
      { rootOffset: 9, intervals: CHORD_MINOR_7 },
      { rootOffset: 5, intervals: CHORD_MAJOR_7 },
      { rootOffset: 7, intervals: CHORD_SUS4 },
    ],
    timbre: 'warm',
    stemGains: { pad: 0.74, bass: 0.58, melody: 0.64, percussion: 0.36, accent: 0.48 },
  },
  'school-hallway': {
    keyRootHz: 196.0, // G3
    bpm: 106,
    scaleIntervals: SCALES.major,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MAJOR },
      { rootOffset: 7, intervals: CHORD_MAJOR },
      { rootOffset: 9, intervals: CHORD_MINOR_7 },
      { rootOffset: 5, intervals: CHORD_MAJOR_7 },
    ],
    timbre: 'bright',
    stemGains: { pad: 0.65, bass: 0.68, melody: 0.72, percussion: 0.6, accent: 0.54 },
  },
  custom: {
    keyRootHz: 130.81, // C3
    bpm: 96,
    scaleIntervals: SCALES.majorPentatonic,
    chordProgression: [
      { rootOffset: 0, intervals: CHORD_MAJOR_7 },
      { rootOffset: 5, intervals: CHORD_MAJOR_7 },
      { rootOffset: 9, intervals: CHORD_MINOR_7 },
      { rootOffset: 7, intervals: CHORD_SUS4 },
    ],
    timbre: 'warm',
    stemGains: { pad: 0.7, bass: 0.64, melody: 0.66, percussion: 0.5, accent: 0.55 },
  },
};

// ---------------------------------------------------------------------------
// Profile Resolution
// ---------------------------------------------------------------------------

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return v < min ? min : v > max ? max : v;
}

function semitonesToRatio(semitones: number): number {
  return Math.pow(2, semitones / 12);
}

/**
 * Resolves a world set and emotion into a complete musical profile
 * (scale intervals, 4-bar chord progression, BPM in [72, 144], root Hz, and per-stem gains).
 */
export function resolveScoreMusicalProfile(
  worldSetId?: WorldSetId | string,
  emotion: FilmEmotionId = 'neutral',
): ScoreMusicalProfile {
  const normalizedWorld = typeof worldSetId === 'string' && worldSetId.trim() ? worldSetId.trim() : 'custom';
  const base = WORLD_BASE_PROFILES[normalizedWorld] ?? WORLD_BASE_PROFILES.custom;

  let bpmDelta = 0;
  let scaleIntervals = base.scaleIntervals;
  let chordProgression = base.chordProgression;
  let timbre = base.timbre;
  const stemGains: Record<ScoreStemId, number> = { ...base.stemGains };

  switch (emotion) {
    case 'tired':
      bpmDelta = -16;
      stemGains.pad *= 1.12;
      stemGains.percussion *= 0.55;
      stemGains.melody *= 0.82;
      stemGains.accent *= 0.65;
      timbre = 'warm';
      break;
    case 'surprised':
      bpmDelta = 10;
      scaleIntervals = SCALES.lydian;
      stemGains.accent *= 1.28;
      stemGains.melody *= 1.12;
      stemGains.percussion *= 0.9;
      timbre = 'bright';
      break;
    case 'happy':
      bpmDelta = 12;
      scaleIntervals = SCALES.majorPentatonic;
      stemGains.melody *= 1.15;
      stemGains.percussion *= 1.1;
      stemGains.accent *= 1.1;
      timbre = 'bright';
      break;
    case 'determined':
      bpmDelta = 16;
      stemGains.bass *= 1.2;
      stemGains.percussion *= 1.22;
      stemGains.accent *= 1.12;
      timbre = 'driving';
      break;
    case 'angry':
      bpmDelta = 22;
      scaleIntervals = SCALES.phrygian;
      chordProgression = [
        { rootOffset: 0, intervals: CHORD_POWER },
        { rootOffset: 1, intervals: CHORD_POWER },
        { rootOffset: 3, intervals: CHORD_MINOR },
        { rootOffset: 7, intervals: CHORD_POWER },
      ];
      stemGains.bass *= 1.26;
      stemGains.percussion *= 1.3;
      stemGains.accent *= 1.25;
      stemGains.pad *= 0.82;
      timbre = 'driving';
      break;
    case 'neutral':
    default:
      break;
  }

  const bpm = Math.round(clamp(base.bpm + bpmDelta, 72, 144));
  for (const id of SCORE_STEM_IDS) {
    stemGains[id] = clamp(stemGains[id], 0, 1.5);
  }

  return {
    worldSetId: normalizedWorld,
    emotion,
    scaleIntervals,
    chordProgression,
    bpm,
    keyRootHz: base.keyRootHz,
    stemGains,
    timbre,
  };
}

/**
 * Maps a FilmAudioMixMode to stem gain multipliers.
 */
export function resolveMixModeStemGains(mode: FilmAudioMixMode): Record<ScoreStemId, number> {
  if (mode === 'muted') {
    return { pad: 0, bass: 0, melody: 0, percussion: 0, accent: 0 };
  }
  if (mode === 'voice-only') {
    return { pad: 0.25, bass: 0.2, melody: 0, percussion: 0, accent: 0 };
  }
  return { pad: 1, bass: 1, melody: 1, percussion: 1, accent: 1 };
}

// ---------------------------------------------------------------------------
// Deterministic PRNG
// ---------------------------------------------------------------------------

function createSeededRng(seed: number): () => number {
  let state = (Math.floor(Number.isFinite(seed) ? seed : 1337) >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// ---------------------------------------------------------------------------
// Mixing
// ---------------------------------------------------------------------------

/**
 * Mixes the 5 score stems into a single bounded Float32Array in [-1, 1] with zero NaN/Inf.
 */
export function mixScoreStems(
  stems: Omit<ScoreStemBuffers, 'mix'>,
  gains?: Partial<Record<ScoreStemId, number>>,
): Float32Array {
  const length = stems.pad.length;
  const out = new Float32Array(length);

  const gPad = clamp(gains?.pad ?? 1, 0, 2);
  const gBass = clamp(gains?.bass ?? 1, 0, 2);
  const gMelody = clamp(gains?.melody ?? 1, 0, 2);
  const gPerc = clamp(gains?.percussion ?? 1, 0, 2);
  const gAccent = clamp(gains?.accent ?? 1, 0, 2);

  const { pad, bass, melody, percussion, accent } = stems;

  for (let i = 0; i < length; i++) {
    const p = Number.isFinite(pad[i]) ? pad[i] : 0;
    const b = Number.isFinite(bass[i]) ? bass[i] : 0;
    const m = Number.isFinite(melody[i]) ? melody[i] : 0;
    const k = Number.isFinite(percussion[i]) ? percussion[i] : 0;
    const a = Number.isFinite(accent[i]) ? accent[i] : 0;

    const sum = p * gPad + b * gBass + m * gMelody + k * gPerc + a * gAccent;
    // Soft saturation keeps headroom musical and strictly within (-1, 1)
    const limited = Math.tanh(sum * 0.85);
    out[i] = Number.isFinite(limited) ? limited : 0;
  }

  return out;
}

// ---------------------------------------------------------------------------
// 5-Stem Synthesis
// ---------------------------------------------------------------------------

const TWO_PI = Math.PI * 2;

function buildDialogueDuckEnvelope(
  totalSamples: number,
  sampleRate: number,
  durationSec: number,
  mask: Uint8Array | null | undefined,
  maskSampleRateHz?: number,
): Float32Array | null {
  if (!mask || mask.length === 0 || totalSamples === 0) return null;
  const rate =
    maskSampleRateHz && Number.isFinite(maskSampleRateHz) && maskSampleRateHz > 0
      ? maskSampleRateHz
      : mask.length / Math.max(1e-6, durationSec);

  const env = new Float32Array(totalSamples);
  const attackCoeff = Math.exp(-1 / Math.max(1, sampleRate * 0.04));
  const releaseCoeff = Math.exp(-1 / Math.max(1, sampleRate * 0.18));

  let current = 1.0;
  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const idx = Math.min(mask.length - 1, Math.max(0, Math.floor(t * rate)));
    const target = mask[idx] > 0 ? 0.28 : 1.0;
    const coeff = target < current ? attackCoeff : releaseCoeff;
    current = target + (current - target) * coeff;
    env[i] = current;
  }
  return env;
}

function synthesizePadStem(
  totalSamples: number,
  sampleRate: number,
  barSec: number,
  profile: ScoreMusicalProfile,
): Float32Array {
  const out = new Float32Array(totalSamples);
  const { chordProgression, keyRootHz, timbre } = profile;
  const detuneCents = timbre === 'ethereal' ? 11 : timbre === 'dark' ? 8 : 6;
  const detuneUp = semitonesToRatio(detuneCents / 100);
  const detuneDown = semitonesToRatio(-detuneCents / 100);

  // Track phase per voice slot (4 chord voices * 2 detuned oscillators)
  const phasesA = new Float64Array(4);
  const phasesB = new Float64Array(4);

  const fadeSamples = Math.min(Math.floor(sampleRate * 0.08), Math.floor(totalSamples * 0.1));
  const chordFadeSec = Math.min(0.18, barSec * 0.12);

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const barFloat = t / barSec;
    const barIdx = Math.floor(barFloat) % 4;
    const barLocalSec = (barFloat - Math.floor(barFloat)) * barSec;
    const chord = chordProgression[barIdx];

    // Smooth cross-envelope at bar boundaries
    let barEnv = 1.0;
    if (barLocalSec < chordFadeSec) {
      barEnv = 0.55 + 0.45 * (barLocalSec / chordFadeSec);
    } else if (barSec - barLocalSec < chordFadeSec) {
      barEnv = 0.55 + 0.45 * ((barSec - barLocalSec) / chordFadeSec);
    }

    // Slow breathing LFO
    const lfo = 0.85 + 0.15 * Math.sin(TWO_PI * 0.22 * t);

    let sample = 0;
    const voiceCount = Math.min(4, chord.intervals.length);
    for (let v = 0; v < voiceCount; v++) {
      const freq = keyRootHz * semitonesToRatio(chord.rootOffset + chord.intervals[v]);
      const incA = (TWO_PI * freq * detuneUp) / sampleRate;
      const incB = (TWO_PI * freq * detuneDown) / sampleRate;

      phasesA[v] = (phasesA[v] + incA) % TWO_PI;
      phasesB[v] = (phasesB[v] + incB) % TWO_PI;

      // Warm fundamental + gentle 2nd & 3rd harmonics
      const oscA =
        Math.sin(phasesA[v]) +
        0.24 * Math.sin(phasesA[v] * 2) +
        (timbre === 'bright' ? 0.09 : 0.04) * Math.sin(phasesA[v] * 3);
      const oscB = Math.sin(phasesB[v]) + 0.22 * Math.sin(phasesB[v] * 2);

      sample += (oscA + oscB) * 0.5;
    }

    let fade = 1.0;
    if (i < fadeSamples) fade = i / Math.max(1, fadeSamples);
    else if (totalSamples - 1 - i < fadeSamples) fade = (totalSamples - 1 - i) / Math.max(1, fadeSamples);

    out[i] = (sample / Math.max(1, voiceCount)) * 0.34 * barEnv * lfo * fade;
  }

  return out;
}

function synthesizeBassStem(
  totalSamples: number,
  sampleRate: number,
  beatSec: number,
  barSec: number,
  profile: ScoreMusicalProfile,
): Float32Array {
  const out = new Float32Array(totalSamples);
  const { chordProgression, keyRootHz, timbre } = profile;
  const subStepSec = timbre === 'driving' ? beatSec * 0.5 : beatSec;

  let phase = 0;
  let lastStepIdx = -1;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const barIdx = Math.floor(t / barSec) % 4;
    const chord = chordProgression[barIdx];

    const stepFloat = t / subStepSec;
    const stepIdx = Math.floor(stepFloat);
    const stepLocalSec = (stepFloat - stepIdx) * subStepSec;

    if (stepIdx !== lastStepIdx) {
      lastStepIdx = stepIdx;
      // Soft phase reset only on very first sample to avoid clicks
      if (i === 0) phase = 0;
    }

    // Root-fifth-octave pattern
    const patternStep = stepIdx % 4;
    const intervalOffset = patternStep === 2 ? 7 : patternStep === 3 && timbre === 'driving' ? 12 : 0;
    // Place bass an octave below pad keyRootHz
    const freq = keyRootHz * 0.5 * semitonesToRatio(chord.rootOffset + intervalOffset);

    phase = (phase + (TWO_PI * freq) / sampleRate) % TWO_PI;

    const attackSec = 0.012;
    const decayRate = timbre === 'driving' ? 6.5 : 4.2;
    const env =
      stepLocalSec < attackSec
        ? stepLocalSec / attackSec
        : Math.exp(-decayRate * (stepLocalSec - attackSec));

    const fundamental = Math.sin(phase);
    const harmonic2 = Math.sin(phase * 2) * (timbre === 'driving' ? 0.36 : 0.22);
    const harmonic3 = Math.sin(phase * 3) * (timbre === 'driving' ? 0.14 : 0.06);

    out[i] = (fundamental + harmonic2 + harmonic3) * env * 0.42;
  }

  return out;
}

function synthesizeMelodyStem(
  totalSamples: number,
  sampleRate: number,
  beatSec: number,
  barSec: number,
  profile: ScoreMusicalProfile,
  rng: () => number,
  duckEnv: Float32Array | null,
): Float32Array {
  const out = new Float32Array(totalSamples);
  const { scaleIntervals, keyRootHz, timbre } = profile;

  // Build an 8-step (2-bar or 4-beat) deterministic melodic motif
  const stepSec = beatSec * 0.5; // eighth-note grid
  const motifLen = 16; // 2 bars of 8th notes
  const motifDegrees: (number | null)[] = [];

  let prevDegree = 0;
  for (let s = 0; s < motifLen; s++) {
    // Guarantee note on step 0 so short clips are always non-zero
    const playProb = s === 0 ? 1.0 : s % 4 === 0 ? 0.85 : 0.62;
    if (rng() > playProb) {
      motifDegrees.push(null);
    } else {
      const stepDelta = Math.floor(rng() * 5) - 2; // -2..+2 scale steps
      const nextDegree = clamp(prevDegree + stepDelta, 0, scaleIntervals.length - 1);
      prevDegree = nextDegree;
      motifDegrees.push(nextDegree);
    }
  }

  let phase = 0;
  let activeFreq = keyRootHz * 2;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const stepFloat = t / stepSec;
    const stepIdx = Math.floor(stepFloat);
    const stepLocalSec = (stepFloat - stepIdx) * stepSec;
    const motifSlot = stepIdx % motifLen;
    const degree = motifDegrees[motifSlot];

    // Transpose gently on bars 3-4 for phrase variation
    const barIdx = Math.floor(t / barSec) % 4;
    const chordRootShift = barIdx >= 2 ? profile.chordProgression[barIdx].rootOffset : 0;

    if (degree !== null) {
      const semitones = scaleIntervals[degree] + chordRootShift * 0.5;
      // Melody sits an octave above keyRootHz
      activeFreq = keyRootHz * 2 * semitonesToRatio(Math.round(semitones));
    }

    const vibrato = 1 + 0.0035 * Math.sin(TWO_PI * 5.2 * t);
    phase = (phase + (TWO_PI * activeFreq * vibrato) / sampleRate) % TWO_PI;

    let env = 0;
    if (degree !== null) {
      const attack = 0.018;
      const decay = timbre === 'bright' ? 5.5 : 4.0;
      env =
        stepLocalSec < attack
          ? stepLocalSec / attack
          : Math.exp(-decay * (stepLocalSec - attack));
    }

    const tone =
      Math.sin(phase) * 0.72 +
      Math.sin(phase * 2) * (timbre === 'bright' ? 0.24 : 0.14) +
      Math.sin(phase * 3) * 0.06;

    const duck = duckEnv ? duckEnv[i] : 1.0;
    out[i] = tone * env * 0.34 * duck;
  }

  return out;
}

function synthesizePercussionStem(
  totalSamples: number,
  sampleRate: number,
  beatSec: number,
  profile: ScoreMusicalProfile,
  rng: () => number,
): Float32Array {
  const out = new Float32Array(totalSamples);
  const sixteenthSec = beatSec * 0.25;
  const { timbre } = profile;

  let kickPhase = 0;
  let prevNoise = 0;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const stepFloat = t / sixteenthSec;
    const stepIdx = Math.floor(stepFloat);
    const stepLocalSec = (stepFloat - stepIdx) * sixteenthSec;
    const gridPos = stepIdx % 16; // 1-bar 16th-note groove

    // Kick on beats 1 and 3 (grid 0, 8), plus syncopated kick for driving
    const isKick = gridPos === 0 || gridPos === 8 || (timbre === 'driving' && gridPos === 10);
    // Soft brush snare on beats 2 and 4 (grid 4, 12)
    const isSnare = gridPos === 4 || gridPos === 12;
    // Soft closed hat on off-beats / 8ths
    const isHat = gridPos % 2 === 0 || (timbre === 'driving' && gridPos % 2 === 1);

    let sample = 0;

    if (isKick && stepLocalSec < 0.16) {
      const kickEnv = Math.exp(-26 * stepLocalSec);
      const kickFreq = 48 + 95 * Math.exp(-42 * stepLocalSec);
      kickPhase = (kickPhase + (TWO_PI * kickFreq) / sampleRate) % TWO_PI;
      sample += Math.sin(kickPhase) * kickEnv * 0.55;
    }

    const white = rng() * 2 - 1;
    // Simple high-pass difference for brush/hat shimmer
    const hpNoise = white - prevNoise * 0.72;
    prevNoise = white;

    if (isSnare && stepLocalSec < 0.14) {
      const snareEnv = Math.exp(-24 * stepLocalSec);
      sample += (hpNoise * 0.65 + white * 0.35) * snareEnv * 0.32;
    }

    if (isHat && stepLocalSec < 0.06) {
      const hatEnv = Math.exp(-68 * stepLocalSec);
      sample += hpNoise * hatEnv * 0.16;
    }

    out[i] = sample;
  }

  return out;
}

function synthesizeAccentStem(
  totalSamples: number,
  sampleRate: number,
  barSec: number,
  profile: ScoreMusicalProfile,
  duckEnv: Float32Array | null,
): Float32Array {
  const out = new Float32Array(totalSamples);
  const { keyRootHz, scaleIntervals, timbre } = profile;

  // Trigger at phrase start (t=0) and every 2-bar phrase boundary so even short clips are non-zero
  const phraseSec = barSec * 2;
  const bellBaseFreq = keyRootHz * 4 * semitonesToRatio(scaleIntervals[Math.min(4, scaleIntervals.length - 1)]);
  const fifthFreq = bellBaseFreq * semitonesToRatio(7);

  let phase1 = 0;
  let phase2 = 0;
  let phase3 = 0;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const phraseFloat = t / phraseSec;
    const phraseIdx = Math.floor(phraseFloat);
    const localSec = (phraseFloat - phraseIdx) * phraseSec;

    // Alternate between root-5th celesta bell and octave chime
    const f1 = phraseIdx % 2 === 0 ? bellBaseFreq : fifthFreq;
    const f2 = f1 * 2.002; // Slight celesta/bell shimmer
    const f3 = f1 * 3.0;

    phase1 = (phase1 + (TWO_PI * f1) / sampleRate) % TWO_PI;
    phase2 = (phase2 + (TWO_PI * f2) / sampleRate) % TWO_PI;
    phase3 = (phase3 + (TWO_PI * f3) / sampleRate) % TWO_PI;

    const attack = 0.008;
    const decay = timbre === 'ethereal' ? 2.4 : 3.6;
    const env =
      localSec < attack
        ? localSec / attack
        : Math.exp(-decay * (localSec - attack));

    const chime =
      Math.sin(phase1) * 0.62 +
      Math.sin(phase2) * 0.28 * Math.exp(-localSec * 2.0) +
      Math.sin(phase3) * 0.12 * Math.exp(-localSec * 4.5);

    const duck = duckEnv ? duckEnv[i] : 1.0;
    out[i] = chime * env * 0.28 * duck;
  }

  return out;
}

/**
 * Synthesizes a complete, deterministic 5-stem adaptive score (`pad`, `bass`,
 * `melody`, `percussion`, `accent`) plus the combined `mix` buffer.
 */
export function synthesizeFiveStemScore(opts: SynthesizeScoreOptions): ScoreStemBuffers {
  const safeDuration =
    Number.isFinite(opts.durationSec) && opts.durationSec > 0 ? opts.durationSec : 0.25;
  const safeSampleRate =
    opts.sampleRate && Number.isFinite(opts.sampleRate) && opts.sampleRate >= 8000
      ? Math.round(opts.sampleRate)
      : 44100;

  const totalSamples = Math.max(1, Math.round(safeDuration * safeSampleRate));
  const profile = resolveScoreMusicalProfile(opts.worldSetId, opts.emotion);

  const combinedSeed =
    ((opts.seed ?? 1337) ^ hashString(`${profile.worldSetId}:${profile.emotion}`)) >>> 0;
  const rng = createSeededRng(combinedSeed);

  const beatSec = 60 / profile.bpm;
  const barSec = beatSec * 4;

  const duckEnv = buildDialogueDuckEnvelope(
    totalSamples,
    safeSampleRate,
    safeDuration,
    opts.dialogueActiveMask,
    opts.maskSampleRateHz,
  );

  const pad = synthesizePadStem(totalSamples, safeSampleRate, barSec, profile);
  const bass = synthesizeBassStem(totalSamples, safeSampleRate, beatSec, barSec, profile);
  const melody = synthesizeMelodyStem(
    totalSamples,
    safeSampleRate,
    beatSec,
    barSec,
    profile,
    rng,
    duckEnv,
  );
  const percussion = synthesizePercussionStem(totalSamples, safeSampleRate, beatSec, profile, rng);
  const accent = synthesizeAccentStem(totalSamples, safeSampleRate, barSec, profile, duckEnv);

  const resolveStemGain = (stem: ScoreStemId): number => {
    const override = opts.stemGains?.[stem];
    return typeof override === 'number' && Number.isFinite(override)
      ? override
      : profile.stemGains[stem];
  };

  const finalGains: Record<ScoreStemId, number> = {
    pad: resolveStemGain('pad'),
    bass: resolveStemGain('bass'),
    melody: resolveStemGain('melody'),
    percussion: resolveStemGain('percussion'),
    accent: resolveStemGain('accent'),
  };

  const mix = mixScoreStems(
    {
      pad,
      bass,
      melody,
      percussion,
      accent,
      sampleRate: safeSampleRate,
      durationSec: safeDuration,
      bpm: profile.bpm,
      keyRootHz: profile.keyRootHz,
    },
    finalGains,
  );

  return {
    pad,
    bass,
    melody,
    percussion,
    accent,
    mix,
    sampleRate: safeSampleRate,
    durationSec: safeDuration,
    bpm: profile.bpm,
    keyRootHz: profile.keyRootHz,
  };
}

/**
 * Phase 7A — Co-Articulated 3D Facial Acting, FACS Morph & Lip-Sync Engine (`facialActing3dEngine.ts`)
 *
 * Pure TypeScript domain module (zero DOM, zero store, zero UI imports).
 * Drives the 16 canonical Stage 4 Sparse FACS morph targets + `Jaw`, `Tongue_Base`, `Tongue_Apex`,
 * `Eye_L`/`Eye_R`, `Head`, `Chest`, and `Shoulder_L`/`Shoulder_R` micro-acting couplings.
 *
 * Anti-robotic cartoon principles implemented mathematically:
 * - Strict M/B/P bilabial lock (`jawOpen === 0`, `mouthPress >= 0.85`)
 * - 22 ms attack / 55 ms release co-articulation smoothing + 1-frame (41.7 ms) visual lead
 * - 24 ms left/right asymmetry phase offset on brows & mouth corners (eliminates uncanny symmetry)
 * - Prosody-coupled eyebrow accents & subtle head nods on speech energy peaks
 * - Deterministic irregular blinks (2.8..4.9 s + 18% double-blink) & micro eye-saccades
 * - 8 cartoon emotions (`neutral`, `happy`, `angry`, `surprised`, `sad`, `skeptical`, `sneaky`, `panicked`)
 */

export const CANONICAL_FACS_MORPH_NAMES = [
  'jawOpen',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthFunnel',
  'mouthPucker',
  'mouthPress',
  'mouthWide',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeWideLeft',
  'eyeWideRight',
  'browInnerUp',
  'browDownLeft',
  'browDownRight',
] as const;

export const CANONICAL_PSD_MORPH_NAMES = [
  'psd_elbow_l_flex',
  'psd_knee_l_flex',
] as const;

export const CANONICAL_ALL_MORPH_NAMES = [
  ...CANONICAL_FACS_MORPH_NAMES,
  ...CANONICAL_PSD_MORPH_NAMES,
] as const;

export type CanonicalFacsMorphName = (typeof CANONICAL_FACS_MORPH_NAMES)[number];
export type CanonicalAllMorphName = (typeof CANONICAL_ALL_MORPH_NAMES)[number];

export type CartoonEmotionId =
  | 'neutral'
  | 'happy'
  | 'angry'
  | 'surprised'
  | 'sad'
  | 'skeptical'
  | 'sneaky'
  | 'panicked';

export const CARTOON_EMOTION_IDS: readonly CartoonEmotionId[] = [
  'neutral',
  'happy',
  'angry',
  'surprised',
  'sad',
  'skeptical',
  'sneaky',
  'panicked',
] as const;

export type SpeechViseme3D = 'rest' | 'A' | 'E' | 'I' | 'O' | 'U' | 'MBP' | 'FV' | 'L';

export interface SpeechCue3D {
  startSec: number;
  endSec: number;
  viseme: SpeechViseme3D;
  energy: number; // 0..1
  emphasis: number; // 0..1 (punctuation / stressed syllable peak)
}

export interface SpeechTimeline3D {
  text: string;
  durationSec: number;
  cues: SpeechCue3D[];
}

export interface FacialActing3DInput {
  timeSec: number;
  emotion?: CartoonEmotionId;
  emotionIntensity?: number; // 0..1 (default 1.0)
  /** Optional pre-built speech timeline (from text or PCM viseme analysis) */
  speech?: SpeechTimeline3D | null;
  /** Optional direct live viseme override (e.g. live microphone or FilmDirectorStudio) */
  liveViseme?: SpeechViseme3D | string;
  liveEnergy?: number; // 0..1
  /** Optional look-at gaze bias (-1..1) */
  gazeYawNorm?: number;
  gazePitchNorm?: number;
  /** Optional seed for deterministic irregular blinking per character */
  actorSeed?: number;
  /** Disable micro-life when inspecting exact static test poses */
  disableMicroLife?: boolean;
}

export interface FacialActing3DFrame {
  morphWeights: Record<CanonicalFacsMorphName, number>;
  jawPitchRad: number;
  tongueBasePitchRad: number;
  tongueApexPitchRad: number;
  eyeYawNorm: number;
  eyePitchNorm: number;
  headAccentPitchRad: number;
  headAccentRollRad: number;
  shoulderLiftRad: number;
  chestPitchRad: number;
  activeViseme: SpeechViseme3D;
  emotion: CartoonEmotionId;
  energy01: number;
  isBilabialLock: boolean;
}

export const FACIAL_COARTICULATION_ATTACK_SEC = 0.022;
export const FACIAL_COARTICULATION_RELEASE_SEC = 0.055;
export const FACIAL_VISUAL_LEAD_SEC = 1 / 24; // 41.67 ms (1 frame at 24 fps)
export const FACIAL_LR_ASYMMETRY_SEC = 0.024; // 24 ms organic L/R offset

interface EmotionPresetSpec {
  morphs: Partial<Record<CanonicalFacsMorphName, number>>;
  shoulderLiftRad: number;
  chestPitchRad: number;
  headTiltRad: number;
  blinkIntervalScale: number;
  breathRateHz: number;
}

const EMOTION_PRESETS: Record<CartoonEmotionId, EmotionPresetSpec> = {
  neutral: {
    morphs: {},
    shoulderLiftRad: 0,
    chestPitchRad: 0,
    headTiltRad: 0,
    blinkIntervalScale: 1.0,
    breathRateHz: 0.28,
  },
  happy: {
    morphs: {
      mouthSmileLeft: 0.85,
      mouthSmileRight: 0.82,
      browInnerUp: 0.24,
      eyeWideLeft: 0.16,
      eyeWideRight: 0.14,
    },
    shoulderLiftRad: 0.03,
    chestPitchRad: -0.02,
    headTiltRad: 0.05,
    blinkIntervalScale: 1.05,
    breathRateHz: 0.34,
  },
  angry: {
    morphs: {
      browDownLeft: 0.94,
      browDownRight: 0.96,
      mouthFrownLeft: 0.72,
      mouthFrownRight: 0.76,
      mouthPress: 0.32,
      eyeWideLeft: 0.18,
      eyeWideRight: 0.15,
    },
    shoulderLiftRad: 0.09,
    chestPitchRad: 0.07,
    headTiltRad: -0.04,
    blinkIntervalScale: 1.35,
    breathRateHz: 0.52,
  },
  surprised: {
    morphs: {
      eyeWideLeft: 0.95,
      eyeWideRight: 0.95,
      browInnerUp: 0.92,
      jawOpen: 0.56,
      mouthFunnel: 0.42,
    },
    shoulderLiftRad: 0.11,
    chestPitchRad: -0.05,
    headTiltRad: 0.02,
    blinkIntervalScale: 1.45,
    breathRateHz: 0.46,
  },
  sad: {
    morphs: {
      browInnerUp: 0.88,
      mouthFrownLeft: 0.78,
      mouthFrownRight: 0.80,
      eyeBlinkLeft: 0.24,
      eyeBlinkRight: 0.26,
    },
    shoulderLiftRad: -0.08,
    chestPitchRad: 0.09,
    headTiltRad: -0.08,
    blinkIntervalScale: 0.85,
    breathRateHz: 0.22,
  },
  skeptical: {
    morphs: {
      browDownLeft: 0.82,
      browInnerUp: 0.46,
      eyeWideRight: 0.42,
      eyeBlinkLeft: 0.28,
      mouthSmileRight: 0.30,
      mouthFrownLeft: 0.42,
      mouthPress: 0.24,
    },
    shoulderLiftRad: 0.02,
    chestPitchRad: 0.01,
    headTiltRad: 0.10,
    blinkIntervalScale: 1.15,
    breathRateHz: 0.27,
  },
  sneaky: {
    morphs: {
      mouthSmileLeft: 0.78,
      mouthSmileRight: 0.44,
      browDownLeft: 0.48,
      browDownRight: 0.36,
      eyeBlinkLeft: 0.34,
      eyeBlinkRight: 0.30,
    },
    shoulderLiftRad: 0.06,
    chestPitchRad: 0.08,
    headTiltRad: -0.07,
    blinkIntervalScale: 1.2,
    breathRateHz: 0.31,
  },
  panicked: {
    morphs: {
      eyeWideLeft: 1.0,
      eyeWideRight: 0.96,
      browInnerUp: 0.98,
      jawOpen: 0.64,
      mouthWide: 0.54,
      mouthFrownLeft: 0.58,
      mouthFrownRight: 0.62,
    },
    shoulderLiftRad: 0.14,
    chestPitchRad: -0.04,
    headTiltRad: 0.06,
    blinkIntervalScale: 0.62,
    breathRateHz: 0.78,
  },
};

interface VisemeTarget3D {
  morphs: Partial<Record<CanonicalFacsMorphName, number>>;
  jawPitchRad: number;
  tongueBasePitchRad: number;
  tongueApexPitchRad: number;
  isBilabialLock: boolean;
}

const VISEME_TARGETS: Record<SpeechViseme3D, VisemeTarget3D> = {
  rest: {
    morphs: {},
    jawPitchRad: 0,
    tongueBasePitchRad: 0,
    tongueApexPitchRad: 0,
    isBilabialLock: false,
  },
  A: {
    morphs: { jawOpen: 0.78, mouthWide: 0.24 },
    jawPitchRad: 0.31,
    tongueBasePitchRad: -0.08,
    tongueApexPitchRad: -0.06,
    isBilabialLock: false,
  },
  E: {
    morphs: { jawOpen: 0.36, mouthWide: 0.74, mouthSmileLeft: 0.22, mouthSmileRight: 0.22 },
    jawPitchRad: 0.15,
    tongueBasePitchRad: 0.05,
    tongueApexPitchRad: 0.08,
    isBilabialLock: false,
  },
  I: {
    morphs: { jawOpen: 0.22, mouthWide: 0.84, mouthSmileLeft: 0.34, mouthSmileRight: 0.34 },
    jawPitchRad: 0.09,
    tongueBasePitchRad: 0.08,
    tongueApexPitchRad: 0.12,
    isBilabialLock: false,
  },
  O: {
    morphs: { jawOpen: 0.58, mouthFunnel: 0.88 },
    jawPitchRad: 0.24,
    tongueBasePitchRad: -0.10,
    tongueApexPitchRad: -0.12,
    isBilabialLock: false,
  },
  U: {
    morphs: { jawOpen: 0.24, mouthPucker: 0.94, mouthFunnel: 0.32 },
    jawPitchRad: 0.10,
    tongueBasePitchRad: -0.08,
    tongueApexPitchRad: -0.10,
    isBilabialLock: false,
  },
  MBP: {
    morphs: { jawOpen: 0.0, mouthPress: 0.92 },
    jawPitchRad: 0.0,
    tongueBasePitchRad: 0.0,
    tongueApexPitchRad: 0.0,
    isBilabialLock: true,
  },
  FV: {
    morphs: { jawOpen: 0.14, mouthPress: 0.36, mouthWide: 0.30 },
    jawPitchRad: 0.05,
    tongueBasePitchRad: 0.0,
    tongueApexPitchRad: 0.02,
    isBilabialLock: false,
  },
  L: {
    morphs: { jawOpen: 0.32, mouthWide: 0.22 },
    jawPitchRad: 0.13,
    tongueBasePitchRad: 0.16,
    tongueApexPitchRad: 0.38,
    isBilabialLock: false,
  },
};

function clamp01(v: number): number {
  return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
}

function clamp(v: number, lo: number, hi: number): number {
  return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : lo;
}

function hash01(n: number): number {
  const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

/**
 * Normalizes any Preston Blair / external viseme token (`closed`, `M`, `BMP`, `AA`, `OH`, `OO`, etc.)
 * into one of the 9 canonical 3D speech visemes.
 */
export function normalizeViseme3D(raw?: string): SpeechViseme3D {
  if (!raw) return 'rest';
  const s = raw.trim().toUpperCase();
  if (!s || s === 'REST' || s === 'SIL' || s === 'SILENT' || s === 'CLOSED' || s === 'X') {
    return 'rest';
  }
  if (s === 'MBP' || s === 'BMP' || s === 'M' || s === 'B' || s === 'P') return 'MBP';
  if (s === 'FV' || s === 'F' || s === 'V') return 'FV';
  if (s === 'L' || s === 'T' || s === 'D' || s === 'N' || s === 'TH') return 'L';
  if (s === 'O' || s === 'OH' || s === 'Ö' || s === 'AO') return 'O';
  if (s === 'U' || s === 'OO' || s === 'Ü' || s === 'W' || s === 'UW') return 'U';
  if (s === 'I' || s === 'İ' || s === 'İ' || s === 'IY' || s === 'EE') return 'I';
  if (s === 'E' || s === 'EH' || s === 'EY' || s === 'SMILE') return 'E';
  if (s === 'A' || s === 'AA' || s === 'AH' || s === 'WIDE' || s === 'OPEN') return 'A';
  return 'A';
}

/**
 * Maps a single Turkish or English letter to a canonical 3D speech viseme.
 */
function charToViseme3D(ch: string): { viseme: SpeechViseme3D; weight: number; energy: number } | null {
  const c = ch.toLocaleLowerCase('tr-TR');
  if ('aâ'.includes(c)) return { viseme: 'A', weight: 1.35, energy: 0.92 };
  if ('e'.includes(c)) return { viseme: 'E', weight: 1.2, energy: 0.78 };
  if ('iıîy'.includes(c)) return { viseme: 'I', weight: 1.1, energy: 0.70 };
  if ('oö'.includes(c)) return { viseme: 'O', weight: 1.35, energy: 0.88 };
  if ('uüw'.includes(c)) return { viseme: 'U', weight: 1.3, energy: 0.82 };
  if ('mbp'.includes(c)) return { viseme: 'MBP', weight: 0.85, energy: 0.65 };
  if ('fv'.includes(c)) return { viseme: 'FV', weight: 0.8, energy: 0.55 };
  if ('ltdnrşçsjzkgcğh'.includes(c)) return { viseme: 'L', weight: 0.65, energy: 0.58 };
  return null;
}

/**
 * Compiles Turkish or English dialogue text into a timed co-articulated `SpeechTimeline3D`
 * with natural punctuation pauses, exclamation/question emphasis peaks, and bilabial M/B/P locks.
 */
export function buildFacialSpeechTimelineFromText(
  text: string,
  durationSec?: number
): SpeechTimeline3D {
  const clean = (text || '').trim();
  if (!clean) {
    return { text: '', durationSec: 0, cues: [] };
  }

  const tokens: Array<{ viseme: SpeechViseme3D; units: number; energy: number; emphasis: number }> = [];
  const hasExclaim = clean.includes('!');
  const hasQuestion = clean.includes('?');

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (ch === ' ' || ch === '\t' || ch === '\n') {
      tokens.push({ viseme: 'rest', units: 0.55, energy: 0, emphasis: 0 });
      continue;
    }
    if (ch === ',' || ch === ';' || ch === ':') {
      tokens.push({ viseme: 'rest', units: 1.6, energy: 0, emphasis: 0 });
      continue;
    }
    if (ch === '.' || ch === '!' || ch === '?') {
      tokens.push({ viseme: 'rest', units: 2.2, energy: 0, emphasis: ch === '!' ? 0.9 : 0.45 });
      continue;
    }
    const mapped = charToViseme3D(ch);
    if (!mapped) continue;
    // Avoid consecutive duplicate identical consonant cues
    const prev = tokens[tokens.length - 1];
    if (prev && prev.viseme === mapped.viseme && mapped.viseme === 'L') {
      prev.units += 0.35;
      continue;
    }
    const wordPosBonus = i === 0 || clean[i - 1] === ' ' ? 0.25 : 0;
    const isVowel = mapped.viseme === 'A' || mapped.viseme === 'E' || mapped.viseme === 'I' || mapped.viseme === 'O' || mapped.viseme === 'U';
    const emph = clamp01(
      (isVowel ? 0.35 : 0.12) +
        wordPosBonus +
        (hasExclaim ? 0.28 : 0) +
        (hasQuestion && i > clean.length * 0.65 ? 0.25 : 0)
    );
    tokens.push({
      viseme: mapped.viseme,
      units: mapped.weight,
      energy: mapped.energy * (hasExclaim ? 1.12 : 1.0),
      emphasis: emph,
    });
  }

  const totalUnits = Math.max(0.1, tokens.reduce((acc, t) => acc + t.units, 0));
  const resolvedDuration =
    typeof durationSec === 'number' && Number.isFinite(durationSec) && durationSec > 0.05
      ? durationSec
      : clamp(totalUnits * 0.085, 0.45, 120);

  const cues: SpeechCue3D[] = [];
  let cursor = 0;
  for (const tok of tokens) {
    const dt = (tok.units / totalUnits) * resolvedDuration;
    cues.push({
      startSec: cursor,
      endSec: cursor + dt,
      viseme: tok.viseme,
      energy: clamp01(tok.energy),
      emphasis: clamp01(tok.emphasis),
    });
    cursor += dt;
  }

  return {
    text: clean,
    durationSec: resolvedDuration,
    cues,
  };
}

/**
 * Evaluates deterministic irregular cartoon blinking (2.8..4.9 s interval + 18% double-blink)
 * with asymmetric fast-close (65 ms) and smooth-open (120 ms).
 */
export function evaluateIrregularBlink01(
  timeSec: number,
  actorSeed = 1,
  intervalScale = 1.0
): number {
  const t = Math.max(0, Number.isFinite(timeSec) ? timeSec : 0);
  const scale = clamp(intervalScale, 0.45, 2.0);
  let cycleStart = 0;

  for (let idx = 0; idx < 2048; idx++) {
    const u = hash01(idx * 17.3 + actorSeed * 3.7);
    const interval = (2.8 + u * 2.1) * scale;
    const cycleEnd = cycleStart + interval;
    if (t < cycleEnd) {
      const local = t - cycleStart;
      const blinkAt = interval * 0.72;
      const single = evalSingleBlinkPulse(local - blinkAt);
      const isDouble = hash01(idx * 29.1 + actorSeed * 11.3) < 0.18;
      const second = isDouble ? evalSingleBlinkPulse(local - (blinkAt + 0.22)) : 0;
      return Math.max(single, second);
    }
    cycleStart = cycleEnd;
  }
  return 0;
}

function evalSingleBlinkPulse(dt: number): number {
  const closeSec = 0.065;
  const holdSec = 0.025;
  const openSec = 0.120;
  if (dt < 0 || dt > closeSec + holdSec + openSec) return 0;
  if (dt < closeSec) {
    const p = dt / closeSec;
    return p * p; // fast ballistic shut
  }
  if (dt < closeSec + holdSec) return 1;
  const p = (dt - closeSec - holdSec) / openSec;
  return 1 - (3 * p * p - 2 * p * p * p); // smooth cubic open
}

function sampleSpeechCueAt(
  speech: SpeechTimeline3D | null | undefined,
  tSec: number
): { viseme: SpeechViseme3D; energy: number; emphasis: number } {
  if (!speech || speech.cues.length === 0 || tSec < 0 || tSec > speech.durationSec) {
    return { viseme: 'rest', energy: 0, emphasis: 0 };
  }
  // Binary search cue
  let lo = 0;
  let hi = speech.cues.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const c = speech.cues[mid];
    if (tSec < c.startSec) {
      hi = mid - 1;
    } else if (tSec > c.endSec) {
      lo = mid + 1;
    } else {
      return { viseme: c.viseme, energy: c.energy, emphasis: c.emphasis };
    }
  }
  return { viseme: 'rest', energy: 0, emphasis: 0 };
}

function createZeroFacsMap(): Record<CanonicalFacsMorphName, number> {
  return {
    jawOpen: 0,
    mouthSmileLeft: 0,
    mouthSmileRight: 0,
    mouthFrownLeft: 0,
    mouthFrownRight: 0,
    mouthFunnel: 0,
    mouthPucker: 0,
    mouthPress: 0,
    mouthWide: 0,
    eyeBlinkLeft: 0,
    eyeBlinkRight: 0,
    eyeWideLeft: 0,
    eyeWideRight: 0,
    browInnerUp: 0,
    browDownLeft: 0,
    browDownRight: 0,
  };
}

/**
 * Evaluates a complete, co-articulated 3D facial acting frame at `input.timeSec`.
 * Stateless & 100% deterministic for frame-locked 24 FPS scrubbing and offline MP4 export.
 */
export function evaluateFacialActing3DFrame(input: FacialActing3DInput): FacialActing3DFrame {
  const t = Math.max(0, Number.isFinite(input.timeSec) ? input.timeSec : 0);
  const emotion: CartoonEmotionId =
    input.emotion && input.emotion in EMOTION_PRESETS ? input.emotion : 'neutral';
  const intensity = clamp01(input.emotionIntensity ?? 1.0);
  const preset = EMOTION_PRESETS[emotion];
  const seed = Number.isFinite(input.actorSeed) ? (input.actorSeed as number) : 1;

  const morphs = createZeroFacsMap();

  // 1) Base Emotion Layer with subtle L/R organic asymmetry breathing
  const asymWaveL = input.disableMicroLife ? 1.0 : 0.96 + 0.04 * Math.sin(t * 2.1 + seed);
  const asymWaveR = input.disableMicroLife
    ? 1.0
    : 0.96 + 0.04 * Math.sin((t - FACIAL_LR_ASYMMETRY_SEC) * 2.1 + seed + 0.7);

  for (const name of CANONICAL_FACS_MORPH_NAMES) {
    const base = preset.morphs[name] ?? 0;
    if (base <= 0) continue;
    const asym = name.endsWith('Left') ? asymWaveL : name.endsWith('Right') ? asymWaveR : 1.0;
    morphs[name] = clamp01(base * intensity * asym);
  }

  // 2) Co-Articulated Speech Lip-Sync (1-frame visual lead + attack/release temporal kernel)
  let activeViseme: SpeechViseme3D = 'rest';
  let energy01 = 0;
  let emphasis01 = 0;
  let isBilabialLock = false;
  let jawPitchRad = (morphs.jawOpen || 0) * 0.28;
  let tongueBasePitchRad = 0;
  let tongueApexPitchRad = 0;

  if (input.liveViseme !== undefined) {
    activeViseme = normalizeViseme3D(input.liveViseme);
    energy01 = clamp01(input.liveEnergy ?? (activeViseme === 'rest' ? 0 : 0.85));
    emphasis01 = energy01 * 0.5;
    const vt = VISEME_TARGETS[activeViseme];
    isBilabialLock = vt.isBilabialLock;
    if (isBilabialLock) {
      morphs.jawOpen = 0;
      morphs.mouthFunnel = 0;
      morphs.mouthPucker = 0;
      morphs.mouthPress = Math.max(morphs.mouthPress, vt.morphs.mouthPress ?? 0.92);
      jawPitchRad = 0;
    } else if (activeViseme !== 'rest') {
      const gain = 0.45 + 0.55 * energy01;
      for (const [k, v] of Object.entries(vt.morphs) as Array<[CanonicalFacsMorphName, number]>) {
        morphs[k] = clamp01(Math.max(morphs[k] * 0.45, v * gain));
      }
      jawPitchRad = Math.max(jawPitchRad, vt.jawPitchRad * gain);
      tongueBasePitchRad = vt.tongueBasePitchRad * gain;
      tongueApexPitchRad = vt.tongueApexPitchRad * gain;
    }
  } else if (input.speech && input.speech.cues.length > 0) {
    // 1-frame visual lead (mouth leads acoustic onset by 41.7 ms)
    const tLead = t + FACIAL_VISUAL_LEAD_SEC;
    const curr = sampleSpeechCueAt(input.speech, tLead);
    const prev = sampleSpeechCueAt(input.speech, tLead - FACIAL_COARTICULATION_RELEASE_SEC);
    const next = sampleSpeechCueAt(input.speech, tLead + FACIAL_COARTICULATION_ATTACK_SEC);

    activeViseme = curr.viseme;
    energy01 = clamp01(curr.energy * 0.65 + prev.energy * 0.20 + next.energy * 0.15);
    emphasis01 = clamp01(curr.emphasis * 0.70 + next.emphasis * 0.30);

    // Strict bilabial M/B/P lock overrides any open-jaw blend!
    if (curr.viseme === 'MBP') {
      isBilabialLock = true;
      morphs.jawOpen = 0;
      morphs.mouthFunnel = 0;
      morphs.mouthPucker = 0;
      morphs.mouthWide *= 0.2;
      morphs.mouthPress = 0.92;
      jawPitchRad = 0;
      tongueBasePitchRad = 0;
      tongueApexPitchRad = 0;
    } else {
      const samples: Array<{ s: { viseme: SpeechViseme3D; energy: number }; w: number }> = [
        { s: curr, w: 0.66 },
        { s: prev, w: 0.20 },
        { s: next, w: 0.14 },
      ];
      const speechMorphAcc = createZeroFacsMap();
      let jawAcc = 0;
      let tBaseAcc = 0;
      let tApexAcc = 0;

      for (const { s, w } of samples) {
        if (s.viseme === 'rest') continue;
        const vt = VISEME_TARGETS[s.viseme];
        const gain = w * (0.45 + 0.55 * s.energy);
        for (const [k, v] of Object.entries(vt.morphs) as Array<[CanonicalFacsMorphName, number]>) {
          speechMorphAcc[k] += v * gain;
        }
        jawAcc += vt.jawPitchRad * gain;
        tBaseAcc += vt.tongueBasePitchRad * gain;
        tApexAcc += vt.tongueApexPitchRad * gain;
      }

      if (energy01 > 0.02) {
        // Blend speech mouth shapes cleanly over emotion base without crushing smile/frown character
        morphs.jawOpen = clamp01(Math.max(morphs.jawOpen * 0.35, speechMorphAcc.jawOpen));
        morphs.mouthFunnel = clamp01(Math.max(morphs.mouthFunnel * 0.35, speechMorphAcc.mouthFunnel));
        morphs.mouthPucker = clamp01(Math.max(morphs.mouthPucker * 0.35, speechMorphAcc.mouthPucker));
        morphs.mouthWide = clamp01(Math.max(morphs.mouthWide * 0.5, speechMorphAcc.mouthWide));
        morphs.mouthPress = clamp01(Math.max(morphs.mouthPress * 0.35, speechMorphAcc.mouthPress));
        morphs.mouthSmileLeft = clamp01(morphs.mouthSmileLeft + speechMorphAcc.mouthSmileLeft * 0.45);
        morphs.mouthSmileRight = clamp01(morphs.mouthSmileRight + speechMorphAcc.mouthSmileRight * 0.45);
        jawPitchRad = Math.max(jawPitchRad * 0.35, jawAcc);
        tongueBasePitchRad = tBaseAcc;
        tongueApexPitchRad = tApexAcc;
      }
    }
  }

  // 3) Prosody-Coupled Brow Accents & Micro-Life (Irregular Blinks + Saccades + Breathing)
  let eyeYawNorm = clamp(input.gazeYawNorm ?? 0, -1, 1);
  let eyePitchNorm = clamp(input.gazePitchNorm ?? 0, -1, 1);
  let headAccentPitchRad = 0;
  let headAccentRollRad = preset.headTiltRad * intensity;
  let shoulderLiftRad = preset.shoulderLiftRad * intensity;
  let chestPitchRad = preset.chestPitchRad * intensity;

  if (!input.disableMicroLife) {
    // Irregular blinks with subtle L/R 12 ms human offset
    const blinkL = evaluateIrregularBlink01(t, seed, preset.blinkIntervalScale);
    const blinkR = evaluateIrregularBlink01(t - 0.012, seed, preset.blinkIntervalScale);
    morphs.eyeBlinkLeft = clamp01(Math.max(morphs.eyeBlinkLeft, blinkL));
    morphs.eyeBlinkRight = clamp01(Math.max(morphs.eyeBlinkRight, blinkR));
    if (morphs.eyeBlinkLeft > 0.5) morphs.eyeWideLeft *= 1 - morphs.eyeBlinkLeft;
    if (morphs.eyeBlinkRight > 0.5) morphs.eyeWideRight *= 1 - morphs.eyeBlinkRight;

    // Micro eye saccades (±0.08)
    const sacStep = Math.floor(t * 1.4 + seed * 3.1);
    eyeYawNorm = clamp(eyeYawNorm + (hash01(sacStep * 13.7) - 0.5) * 0.16, -1, 1);
    eyePitchNorm = clamp(eyePitchNorm + (hash01(sacStep * 23.3 + 5.1) - 0.5) * 0.12, -1, 1);

    // Prosody brow lift + natural speech head nod
    const prosodyBrow = emphasis01 * energy01 * 0.42;
    morphs.browInnerUp = clamp01(morphs.browInnerUp + prosodyBrow);
    const breathWave = Math.sin(t * Math.PI * 2 * preset.breathRateHz + seed);
    chestPitchRad += breathWave * 0.018;
    shoulderLiftRad += breathWave * 0.014;
    headAccentPitchRad += emphasis01 * energy01 * 0.11 * Math.sin(t * 9.5 + seed);
    headAccentRollRad += emphasis01 * energy01 * 0.06 * Math.cos(t * 6.2 + seed);
  }

  return {
    morphWeights: morphs,
    jawPitchRad,
    tongueBasePitchRad,
    tongueApexPitchRad,
    eyeYawNorm,
    eyePitchNorm,
    headAccentPitchRad,
    headAccentRollRad,
    shoulderLiftRad,
    chestPitchRad,
    activeViseme,
    emotion,
    energy01,
    isBilabialLock,
  };
}

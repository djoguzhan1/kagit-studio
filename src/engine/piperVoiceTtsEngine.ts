import type {
  FilmEmotionId,
  VisemeId,
  VoiceLipSyncFrame,
  VoiceLipSyncTrack,
} from '../types/film';

/**
 * Pure, cycle-free LEAF engine for local/remote TR & EN voice synthesis.
 * - 8-voice TR/EN Piper VITS roster + legacy voice alias mapping
 * - Time-Domain Pitch-Synchronous Overlap-Add (TD-PSOLA) pitch & tempo shaping
 * - Pure Klatt vocal-tract formant synthesizer with co-articulated VisemeId lip-sync
 * - Clean RIFF PCM16 WAV encoder
 */

export type PiperLocale = 'tr-TR' | 'en-US' | 'en-GB';
export type PiperVoiceGender = 'female' | 'male';

export interface PiperVitsVoiceSpec {
  id: string;
  locale: PiperLocale;
  piperModelId: string;
  shmPath: string;
  gender: PiperVoiceGender;
  basePitchHz: number;
  speakingRate: number;
  timbreWarmth: number;
  characterArchetype: string;
}

export const PIPER_VITS_VOICE_ROSTER: readonly PiperVitsVoiceSpec[] = [
  {
    id: 'tr_TR-dfki-medium',
    locale: 'tr-TR',
    piperModelId: 'tr_TR-dfki-medium',
    shmPath: '/dev/shm/piper/tr_TR-dfki-medium.onnx',
    gender: 'male',
    basePitchHz: 118,
    speakingRate: 1.0,
    timbreWarmth: 0.68,
    characterArchetype: 'narrator-baritone',
  },
  {
    id: 'tr_TR-fahrettin-medium',
    locale: 'tr-TR',
    piperModelId: 'tr_TR-fahrettin-medium',
    shmPath: '/dev/shm/piper/tr_TR-fahrettin-medium.onnx',
    gender: 'male',
    basePitchHz: 105,
    speakingRate: 0.94,
    timbreWarmth: 0.82,
    characterArchetype: 'wise-mentor',
  },
  {
    id: 'tr_TR-fettah-medium',
    locale: 'tr-TR',
    piperModelId: 'tr_TR-fettah-medium',
    shmPath: '/dev/shm/piper/tr_TR-fettah-medium.onnx',
    gender: 'male',
    basePitchHz: 132,
    speakingRate: 1.06,
    timbreWarmth: 0.54,
    characterArchetype: 'energetic-protagonist',
  },
  {
    id: 'tr_TR-ayse-high',
    locale: 'tr-TR',
    piperModelId: 'tr_TR-ayse-high',
    shmPath: '/dev/shm/piper/tr_TR-ayse-high.onnx',
    gender: 'female',
    basePitchHz: 215,
    speakingRate: 1.02,
    timbreWarmth: 0.74,
    characterArchetype: 'warm-heroine',
  },
  {
    id: 'en_US-lessac-medium',
    locale: 'en-US',
    piperModelId: 'en_US-lessac-medium',
    shmPath: '/dev/shm/piper/en_US-lessac-medium.onnx',
    gender: 'female',
    basePitchHz: 202,
    speakingRate: 1.0,
    timbreWarmth: 0.72,
    characterArchetype: 'clear-storyteller',
  },
  {
    id: 'en_US-ryan-high',
    locale: 'en-US',
    piperModelId: 'en_US-ryan-high',
    shmPath: '/dev/shm/piper/en_US-ryan-high.onnx',
    gender: 'male',
    basePitchHz: 124,
    speakingRate: 1.04,
    timbreWarmth: 0.62,
    characterArchetype: 'heroic-lead',
  },
  {
    id: 'en_US-amy-medium',
    locale: 'en-US',
    piperModelId: 'en_US-amy-medium',
    shmPath: '/dev/shm/piper/en_US-amy-medium.onnx',
    gender: 'female',
    basePitchHz: 224,
    speakingRate: 1.08,
    timbreWarmth: 0.78,
    characterArchetype: 'bright-companion',
  },
  {
    id: 'en_GB-alan-medium',
    locale: 'en-GB',
    piperModelId: 'en_GB-alan-medium',
    shmPath: '/dev/shm/piper/en_GB-alan-medium.onnx',
    gender: 'male',
    basePitchHz: 112,
    speakingRate: 0.96,
    timbreWarmth: 0.75,
    characterArchetype: 'british-chronicler',
  },
] as const;

const TURKISH_DIACRITIC_RE = /[çğıöşüÇĞİÖŞÜ]/;

const LEGACY_VOICE_MAP_EN: Record<string, string> = {
  puck: 'en_US-ryan-high',
  kore: 'en_US-lessac-medium',
  charon: 'en_GB-alan-medium',
  fenrir: 'en_US-ryan-high',
  aoede: 'en_US-amy-medium',
};

const LEGACY_VOICE_MAP_TR: Record<string, string> = {
  puck: 'tr_TR-fettah-medium',
  kore: 'tr_TR-ayse-high',
  charon: 'tr_TR-fahrettin-medium',
  fenrir: 'tr_TR-dfki-medium',
  aoede: 'tr_TR-ayse-high',
};

function findVoiceById(id: string): PiperVitsVoiceSpec | undefined {
  return PIPER_VITS_VOICE_ROSTER.find(
    (v) => v.id === id || v.piperModelId === id,
  );
}

export function listPiperVitsVoices(): readonly PiperVitsVoiceSpec[] {
  return PIPER_VITS_VOICE_ROSTER;
}

export function getPiperVoiceProfile(
  voiceIdOrName?: string,
  text?: string,
): PiperVitsVoiceSpec {
  const isTurkishText = Boolean(text && TURKISH_DIACRITIC_RE.test(text.normalize('NFC')));
  const raw = (voiceIdOrName ?? '').trim();

  if (raw) {
    const exact = findVoiceById(raw);
    if (exact) return exact;

    const lower = raw.toLowerCase();
    const legacyId = isTurkishText
      ? LEGACY_VOICE_MAP_TR[lower]
      : LEGACY_VOICE_MAP_EN[lower];
    if (legacyId) {
      const legacyVoice = findVoiceById(legacyId);
      if (legacyVoice) return legacyVoice;
    }

    const partial = PIPER_VITS_VOICE_ROSTER.find(
      (v) =>
        v.id.toLowerCase().includes(lower) ||
        v.characterArchetype.toLowerCase().includes(lower),
    );
    if (partial) return partial;

    if (lower.startsWith('tr')) {
      return PIPER_VITS_VOICE_ROSTER[0];
    }
    if (lower.startsWith('en-gb') || lower.startsWith('en_gb')) {
      return PIPER_VITS_VOICE_ROSTER[7];
    }
    if (lower.startsWith('en')) {
      return PIPER_VITS_VOICE_ROSTER[4];
    }
  }

  return isTurkishText
    ? PIPER_VITS_VOICE_ROSTER[3] // tr_TR-ayse-high
    : PIPER_VITS_VOICE_ROSTER[4]; // en_US-lessac-medium
}

function clamp(val: number, min: number, max: number): number {
  if (!Number.isFinite(val)) return min;
  return val < min ? min : val > max ? max : val;
}

function sanitizeSample(val: number): number {
  return Number.isFinite(val) ? val : 0;
}

/**
 * Normalized autocorrelation pitch period detector, safe on silence and short buffers.
 */
export function estimatePitchPeriodSamples(
  pcm: Float32Array,
  sampleRate: number,
  minHz = 65,
  maxHz = 380,
): number {
  const sr = Number.isFinite(sampleRate) && sampleRate >= 4000 ? sampleRate : 22050;
  const loHz = clamp(minHz, 40, 300);
  const hiHz = clamp(maxHz, loHz + 20, 600);
  const fallbackPeriod = Math.round(sr / 140);

  if (!pcm || pcm.length < 32) {
    return fallbackPeriod;
  }

  const minLag = Math.max(2, Math.floor(sr / hiHz));
  const maxLag = Math.min(Math.floor(pcm.length / 2) - 1, Math.ceil(sr / loHz));
  if (maxLag <= minLag) {
    return fallbackPeriod;
  }

  // Locate the highest-energy window (up to 2048 samples) to avoid leading silence
  const winLen = Math.min(2048, pcm.length - maxLag);
  if (winLen < 16) {
    return fallbackPeriod;
  }

  let bestStart = 0;
  if (pcm.length > winLen + maxLag + 256) {
    let bestEnergy = -1;
    const step = Math.max(128, Math.floor(winLen / 2));
    for (let s = 0; s + winLen + maxLag <= pcm.length; s += step) {
      let e = 0;
      for (let i = 0; i < winLen; i += 4) {
        const v = sanitizeSample(pcm[s + i]);
        e += v * v;
      }
      if (e > bestEnergy) {
        bestEnergy = e;
        bestStart = s;
      }
    }
  }

  let baseEnergy = 0;
  for (let i = 0; i < winLen; i++) {
    const v = sanitizeSample(pcm[bestStart + i]);
    baseEnergy += v * v;
  }

  if (baseEnergy / winLen < 1e-7) {
    return fallbackPeriod;
  }

  const corr = new Float64Array(maxLag + 1);
  let globalMax = -1;
  let globalMaxLag = fallbackPeriod;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let num = 0;
    let shiftEnergy = 0;
    for (let i = 0; i < winLen; i++) {
      const a = sanitizeSample(pcm[bestStart + i]);
      const b = sanitizeSample(pcm[bestStart + i + lag]);
      num += a * b;
      shiftEnergy += b * b;
    }
    const denom = Math.sqrt(baseEnergy * shiftEnergy);
    const r = denom > 1e-12 ? num / denom : 0;
    corr[lag] = r;
    if (r > globalMax) {
      globalMax = r;
      globalMaxLag = lag;
    }
  }

  if (globalMax < 0.2) {
    return fallbackPeriod;
  }

  // First strong peak >= 0.85 * globalMax to avoid subharmonic octave doubling
  const threshold = globalMax * 0.85;
  let chosenLag = globalMaxLag;
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    if (
      corr[lag] >= threshold &&
      corr[lag] >= corr[lag - 1] &&
      corr[lag] >= corr[lag + 1]
    ) {
      chosenLag = lag;
      break;
    }
  }

  // Parabolic interpolation for sub-sample accuracy
  if (chosenLag > minLag && chosenLag < maxLag) {
    const y0 = corr[chosenLag - 1];
    const y1 = corr[chosenLag];
    const y2 = corr[chosenLag + 1];
    const denom = 2 * (y0 - 2 * y1 + y2);
    if (Math.abs(denom) > 1e-9) {
      const delta = clamp((y0 - y2) / denom, -0.5, 0.5);
      return clamp(Math.round(chosenLag + delta), minLag, maxLag);
    }
  }

  return clamp(chosenLag, minLag, maxLag);
}

interface EmotionProsodyProfile {
  pitchMul: number;
  rateMul: number;
  pitchContourSlope: number;
  vibratoDepth: number;
  energyGain: number;
}

const EMOTION_PROSODY: Record<FilmEmotionId, EmotionProsodyProfile> = {
  neutral: {
    pitchMul: 1.0,
    rateMul: 1.0,
    pitchContourSlope: -0.06,
    vibratoDepth: 0.008,
    energyGain: 1.0,
  },
  happy: {
    pitchMul: 1.12,
    rateMul: 1.08,
    pitchContourSlope: 0.08,
    vibratoDepth: 0.014,
    energyGain: 1.08,
  },
  surprised: {
    pitchMul: 1.24,
    rateMul: 1.12,
    pitchContourSlope: 0.16,
    vibratoDepth: 0.018,
    energyGain: 1.12,
  },
  tired: {
    pitchMul: 0.88,
    rateMul: 0.84,
    pitchContourSlope: -0.14,
    vibratoDepth: 0.005,
    energyGain: 0.85,
  },
  determined: {
    pitchMul: 0.95,
    rateMul: 0.97,
    pitchContourSlope: -0.02,
    vibratoDepth: 0.006,
    energyGain: 1.1,
  },
  angry: {
    pitchMul: 1.08,
    rateMul: 1.14,
    pitchContourSlope: -0.1,
    vibratoDepth: 0.016,
    energyGain: 1.18,
  },
};

/**
 * Real pitch-synchronous Hann-windowed TD-PSOLA resynthesis.
 * Clamps pitchScale to [0.65, 1.65] and timeScale to [0.65, 1.55], zero NaN/Inf.
 */
export function applyTdPsola(
  pcm: Float32Array,
  sampleRate: number,
  opts: { pitchScale?: number; timeScale?: number; emotion?: FilmEmotionId } = {},
): Float32Array {
  if (!pcm || pcm.length === 0) {
    return new Float32Array(0);
  }

  const sr = Number.isFinite(sampleRate) && sampleRate >= 4000 ? sampleRate : 22050;
  const emo = opts.emotion ? EMOTION_PROSODY[opts.emotion] : EMOTION_PROSODY.neutral;

  const rawPitch = (opts.pitchScale ?? 1.0) * emo.pitchMul;
  const rawTime = (opts.timeScale ?? 1.0) * emo.rateMul;
  const pitchScale = clamp(Number.isFinite(rawPitch) ? rawPitch : 1.0, 0.65, 1.65);
  const timeScale = clamp(Number.isFinite(rawTime) ? rawTime : 1.0, 0.65, 1.55);

  const nIn = pcm.length;
  const cleanIn = new Float32Array(nIn);
  for (let i = 0; i < nIn; i++) {
    cleanIn[i] = clamp(sanitizeSample(pcm[i]), -1, 1);
  }

  if (
    nIn < 64 ||
    (Math.abs(pitchScale - 1.0) < 0.004 && Math.abs(timeScale - 1.0) < 0.004)
  ) {
    return cleanIn;
  }

  const globalT0 = estimatePitchPeriodSamples(cleanIn, sr, 65, 380);
  const minT0 = Math.max(8, Math.floor(sr / 420));
  const maxT0 = Math.min(Math.floor(nIn / 2), Math.ceil(sr / 55));

  // Build pitch-synchronous analysis marks snapped to local positive peaks
  const analysisMarks: number[] = [];
  const analysisPeriods: number[] = [];
  let cursor = Math.min(globalT0, Math.floor(nIn / 3));

  while (cursor < nIn) {
    // Refine local T0 in a 40ms neighborhood when buffer is long enough
    let localT0 = globalT0;
    const sliceHalf = Math.min(Math.round(sr * 0.025), Math.floor(nIn / 2));
    if (sliceHalf >= minT0 * 2) {
      const s0 = Math.max(0, cursor - sliceHalf);
      const s1 = Math.min(nIn, cursor + sliceHalf);
      if (s1 - s0 > maxT0 * 2) {
        const sub = cleanIn.subarray(s0, s1);
        const est = estimatePitchPeriodSamples(sub, sr, 65, 380);
        localT0 = clamp(Math.round(0.65 * globalT0 + 0.35 * est), minT0, maxT0);
      }
    }

    const searchRad = Math.max(2, Math.floor(localT0 * 0.25));
    const lo = Math.max(0, cursor - searchRad);
    const hi = Math.min(nIn - 1, cursor + searchRad);
    let peakIdx = cursor;
    let peakVal = -Infinity;
    for (let i = lo; i <= hi; i++) {
      if (cleanIn[i] > peakVal) {
        peakVal = cleanIn[i];
        peakIdx = i;
      }
    }

    analysisMarks.push(peakIdx);
    analysisPeriods.push(localT0);
    cursor = peakIdx + localT0;
    if (cursor <= peakIdx) {
      cursor = peakIdx + Math.max(8, globalT0);
    }
  }

  if (analysisMarks.length < 2) {
    return cleanIn;
  }

  // timeScale > 1.0 => faster speaking rate => shorter output; timeScale < 1.0 => slower => longer
  const nOut = Math.max(1, Math.round(nIn / timeScale));
  const out = new Float32Array(nOut);
  const weightSum = new Float32Array(nOut);

  let synthPos = analysisMarks[0] / timeScale;
  let aIdx = 0;

  while (synthPos < nOut) {
    const targetAnalysisPos = synthPos * timeScale;
    while (
      aIdx + 1 < analysisMarks.length &&
      Math.abs(analysisMarks[aIdx + 1] - targetAnalysisPos) <=
        Math.abs(analysisMarks[aIdx] - targetAnalysisPos)
    ) {
      aIdx++;
    }

    const mark = analysisMarks[aIdx];
    const t0 = analysisPeriods[aIdx];
    const halfWin = Math.max(4, t0);
    const winLen = 2 * halfWin + 1;
    const synthCenter = Math.round(synthPos);

    for (let k = -halfWin; k <= halfWin; k++) {
      const outIdx = synthCenter + k;
      if (outIdx < 0 || outIdx >= nOut) continue;
      const inIdx = mark + k;
      if (inIdx < 0 || inIdx >= nIn) continue;

      // Hann window
      const phase = (k + halfWin) / (winLen - 1);
      const w = 0.5 * (1 - Math.cos(2 * Math.PI * phase));
      out[outIdx] += cleanIn[inIdx] * w;
      weightSum[outIdx] += w;
    }

    const synthStep = Math.max(4, t0 / pitchScale);
    synthPos += synthStep;
  }

  for (let i = 0; i < nOut; i++) {
    const w = weightSum[i];
    const sample = w > 1e-4 ? out[i] / w : 0;
    out[i] = clamp(sanitizeSample(sample), -0.99, 0.99);
  }

  return out;
}

// ============================================================================
// Klatt Formant Synthesizer & Co-Articulated Lip-Sync
// ============================================================================

interface PhonemeSpec {
  viseme: VisemeId;
  f1: number;
  f2: number;
  f3: number;
  b1: number;
  b2: number;
  b3: number;
  durationMs: number;
  voiced: boolean;
  frication: number;
  aspiration: number;
  amplitude: number;
  fricativeCenterHz: number;
}

const SILENCE_PHONEME: PhonemeSpec = {
  viseme: 'closed',
  f1: 300,
  f2: 1200,
  f3: 2400,
  b1: 120,
  b2: 160,
  b3: 220,
  durationMs: 110,
  voiced: false,
  frication: 0,
  aspiration: 0,
  amplitude: 0,
  fricativeCenterHz: 3500,
};

const PHONEME_TABLE: Record<string, PhonemeSpec> = {
  // Vowels (TR & EN)
  a: {
    viseme: 'AA',
    f1: 730,
    f2: 1150,
    f3: 2450,
    b1: 80,
    b2: 110,
    b3: 160,
    durationMs: 115,
    voiced: true,
    frication: 0,
    aspiration: 0.04,
    amplitude: 0.95,
    fricativeCenterHz: 2800,
  },
  e: {
    viseme: 'EE',
    f1: 480,
    f2: 1950,
    f3: 2600,
    b1: 70,
    b2: 100,
    b3: 150,
    durationMs: 105,
    voiced: true,
    frication: 0,
    aspiration: 0.04,
    amplitude: 0.9,
    fricativeCenterHz: 3000,
  },
  i: {
    viseme: 'EE',
    f1: 310,
    f2: 2250,
    f3: 2950,
    b1: 65,
    b2: 95,
    b3: 145,
    durationMs: 100,
    voiced: true,
    frication: 0,
    aspiration: 0.03,
    amplitude: 0.88,
    fricativeCenterHz: 3200,
  },
  ı: {
    viseme: 'EE',
    f1: 410,
    f2: 1450,
    f3: 2450,
    b1: 75,
    b2: 110,
    b3: 155,
    durationMs: 95,
    voiced: true,
    frication: 0,
    aspiration: 0.04,
    amplitude: 0.84,
    fricativeCenterHz: 2800,
  },
  o: {
    viseme: 'OH',
    f1: 520,
    f2: 880,
    f3: 2400,
    b1: 75,
    b2: 105,
    b3: 155,
    durationMs: 115,
    voiced: true,
    frication: 0,
    aspiration: 0.04,
    amplitude: 0.92,
    fricativeCenterHz: 2400,
  },
  ö: {
    viseme: 'OH',
    f1: 430,
    f2: 1550,
    f3: 2300,
    b1: 75,
    b2: 105,
    b3: 155,
    durationMs: 105,
    voiced: true,
    frication: 0,
    aspiration: 0.04,
    amplitude: 0.88,
    fricativeCenterHz: 2600,
  },
  u: {
    viseme: 'OO',
    f1: 330,
    f2: 850,
    f3: 2250,
    b1: 70,
    b2: 100,
    b3: 150,
    durationMs: 105,
    voiced: true,
    frication: 0,
    aspiration: 0.04,
    amplitude: 0.85,
    fricativeCenterHz: 2200,
  },
  ü: {
    viseme: 'OO',
    f1: 310,
    f2: 1750,
    f3: 2350,
    b1: 70,
    b2: 100,
    b3: 150,
    durationMs: 100,
    voiced: true,
    frication: 0,
    aspiration: 0.04,
    amplitude: 0.84,
    fricativeCenterHz: 2500,
  },

  // Labiodentals / bilabials
  f: {
    viseme: 'FV',
    f1: 340,
    f2: 1350,
    f3: 2400,
    b1: 110,
    b2: 140,
    b3: 190,
    durationMs: 80,
    voiced: false,
    frication: 0.65,
    aspiration: 0.15,
    amplitude: 0.45,
    fricativeCenterHz: 4600,
  },
  v: {
    viseme: 'FV',
    f1: 330,
    f2: 1350,
    f3: 2400,
    b1: 100,
    b2: 130,
    b3: 180,
    durationMs: 75,
    voiced: true,
    frication: 0.35,
    aspiration: 0.05,
    amplitude: 0.62,
    fricativeCenterHz: 4000,
  },
  m: {
    viseme: 'closed',
    f1: 280,
    f2: 1100,
    f3: 2200,
    b1: 90,
    b2: 130,
    b3: 180,
    durationMs: 80,
    voiced: true,
    frication: 0,
    aspiration: 0.02,
    amplitude: 0.6,
    fricativeCenterHz: 2200,
  },
  p: {
    viseme: 'closed',
    f1: 300,
    f2: 1150,
    f3: 2250,
    b1: 110,
    b2: 140,
    b3: 190,
    durationMs: 65,
    voiced: false,
    frication: 0.25,
    aspiration: 0.45,
    amplitude: 0.4,
    fricativeCenterHz: 2800,
  },
  b: {
    viseme: 'closed',
    f1: 290,
    f2: 1120,
    f3: 2220,
    b1: 95,
    b2: 130,
    b3: 180,
    durationMs: 65,
    voiced: true,
    frication: 0.08,
    aspiration: 0.1,
    amplitude: 0.58,
    fricativeCenterHz: 2400,
  },

  // Sibilants & fricatives
  s: {
    viseme: 'EE',
    f1: 320,
    f2: 1650,
    f3: 2650,
    b1: 110,
    b2: 140,
    b3: 190,
    durationMs: 85,
    voiced: false,
    frication: 0.85,
    aspiration: 0.1,
    amplitude: 0.5,
    fricativeCenterHz: 5600,
  },
  ş: {
    viseme: 'OO',
    f1: 340,
    f2: 1850,
    f3: 2550,
    b1: 110,
    b2: 140,
    b3: 190,
    durationMs: 90,
    voiced: false,
    frication: 0.82,
    aspiration: 0.12,
    amplitude: 0.54,
    fricativeCenterHz: 3600,
  },
  z: {
    viseme: 'EE',
    f1: 320,
    f2: 1600,
    f3: 2600,
    b1: 95,
    b2: 130,
    b3: 180,
    durationMs: 80,
    voiced: true,
    frication: 0.55,
    aspiration: 0.05,
    amplitude: 0.65,
    fricativeCenterHz: 5000,
  },
  j: {
    viseme: 'OO',
    f1: 340,
    f2: 1850,
    f3: 2550,
    b1: 95,
    b2: 130,
    b3: 180,
    durationMs: 80,
    voiced: true,
    frication: 0.5,
    aspiration: 0.06,
    amplitude: 0.66,
    fricativeCenterHz: 3500,
  },
  ç: {
    viseme: 'OO',
    f1: 350,
    f2: 1800,
    f3: 2550,
    b1: 110,
    b2: 140,
    b3: 190,
    durationMs: 78,
    voiced: false,
    frication: 0.78,
    aspiration: 0.2,
    amplitude: 0.52,
    fricativeCenterHz: 3800,
  },
  c: {
    viseme: 'OO',
    f1: 340,
    f2: 1780,
    f3: 2520,
    b1: 95,
    b2: 130,
    b3: 180,
    durationMs: 75,
    voiced: true,
    frication: 0.42,
    aspiration: 0.08,
    amplitude: 0.65,
    fricativeCenterHz: 3500,
  },
  h: {
    viseme: 'AA',
    f1: 550,
    f2: 1450,
    f3: 2450,
    b1: 130,
    b2: 160,
    b3: 210,
    durationMs: 72,
    voiced: false,
    frication: 0.15,
    aspiration: 0.8,
    amplitude: 0.42,
    fricativeCenterHz: 2400,
  },

  // Liquids, nasals, stops
  n: {
    viseme: 'EE',
    f1: 310,
    f2: 1550,
    f3: 2500,
    b1: 90,
    b2: 125,
    b3: 175,
    durationMs: 75,
    voiced: true,
    frication: 0,
    aspiration: 0.02,
    amplitude: 0.62,
    fricativeCenterHz: 2600,
  },
  l: {
    viseme: 'EE',
    f1: 360,
    f2: 1300,
    f3: 2650,
    b1: 85,
    b2: 120,
    b3: 170,
    durationMs: 75,
    voiced: true,
    frication: 0,
    aspiration: 0.03,
    amplitude: 0.72,
    fricativeCenterHz: 2600,
  },
  r: {
    viseme: 'OH',
    f1: 420,
    f2: 1250,
    f3: 1950,
    b1: 85,
    b2: 120,
    b3: 165,
    durationMs: 75,
    voiced: true,
    frication: 0.12,
    aspiration: 0.04,
    amplitude: 0.7,
    fricativeCenterHz: 2400,
  },
  y: {
    viseme: 'EE',
    f1: 320,
    f2: 2150,
    f3: 2850,
    b1: 75,
    b2: 105,
    b3: 155,
    durationMs: 75,
    voiced: true,
    frication: 0,
    aspiration: 0.03,
    amplitude: 0.74,
    fricativeCenterHz: 2900,
  },
  w: {
    viseme: 'OO',
    f1: 330,
    f2: 780,
    f3: 2200,
    b1: 75,
    b2: 105,
    b3: 155,
    durationMs: 75,
    voiced: true,
    frication: 0,
    aspiration: 0.03,
    amplitude: 0.72,
    fricativeCenterHz: 2000,
  },
  t: {
    viseme: 'EE',
    f1: 340,
    f2: 1650,
    f3: 2550,
    b1: 115,
    b2: 145,
    b3: 195,
    durationMs: 60,
    voiced: false,
    frication: 0.45,
    aspiration: 0.4,
    amplitude: 0.42,
    fricativeCenterHz: 4200,
  },
  d: {
    viseme: 'EE',
    f1: 330,
    f2: 1600,
    f3: 2500,
    b1: 95,
    b2: 130,
    b3: 180,
    durationMs: 62,
    voiced: true,
    frication: 0.1,
    aspiration: 0.08,
    amplitude: 0.6,
    fricativeCenterHz: 3200,
  },
  k: {
    viseme: 'AA',
    f1: 420,
    f2: 1400,
    f3: 2350,
    b1: 115,
    b2: 145,
    b3: 195,
    durationMs: 64,
    voiced: false,
    frication: 0.35,
    aspiration: 0.45,
    amplitude: 0.44,
    fricativeCenterHz: 3000,
  },
  g: {
    viseme: 'AA',
    f1: 380,
    f2: 1450,
    f3: 2350,
    b1: 95,
    b2: 130,
    b3: 180,
    durationMs: 64,
    voiced: true,
    frication: 0.08,
    aspiration: 0.08,
    amplitude: 0.6,
    fricativeCenterHz: 2600,
  },
  ğ: {
    viseme: 'AA',
    f1: 460,
    f2: 1350,
    f3: 2400,
    b1: 80,
    b2: 115,
    b3: 165,
    durationMs: 85,
    voiced: true,
    frication: 0,
    aspiration: 0.06,
    amplitude: 0.72,
    fricativeCenterHz: 2400,
  },
};

function textToPhonemes(text: string): PhonemeSpec[] {
  const normalized = text.normalize('NFC').trim().toLocaleLowerCase('tr-TR');
  if (!normalized) {
    return [SILENCE_PHONEME];
  }

  const out: PhonemeSpec[] = [{ ...SILENCE_PHONEME, durationMs: 45 }];
  let i = 0;

  while (i < normalized.length) {
    const ch = normalized[i];
    const next = i + 1 < normalized.length ? normalized[i + 1] : '';
    const pair = ch + next;

    // English digraphs
    if (pair === 'sh') {
      out.push(PHONEME_TABLE.ş);
      i += 2;
      continue;
    }
    if (pair === 'ch') {
      out.push(PHONEME_TABLE.ç);
      i += 2;
      continue;
    }
    if (pair === 'th') {
      out.push({ ...PHONEME_TABLE.f, viseme: 'EE', fricativeCenterHz: 4200 });
      i += 2;
      continue;
    }
    if (pair === 'oo') {
      out.push({ ...PHONEME_TABLE.u, durationMs: 135 });
      i += 2;
      continue;
    }
    if (pair === 'ee' || pair === 'ea') {
      out.push({ ...PHONEME_TABLE.i, durationMs: 130 });
      i += 2;
      continue;
    }

    if (ch === ' ' || ch === '\t' || ch === '\n') {
      out.push({ ...SILENCE_PHONEME, durationMs: 55 });
      i += 1;
      continue;
    }

    if (ch === ',' || ch === ';' || ch === ':') {
      out.push({ ...SILENCE_PHONEME, durationMs: 150 });
      i += 1;
      continue;
    }

    if (ch === '.' || ch === '!' || ch === '?') {
      out.push({ ...SILENCE_PHONEME, durationMs: 220 });
      i += 1;
      continue;
    }

    // English 'q', 'x' fallback
    if (ch === 'q') {
      out.push(PHONEME_TABLE.k);
      i += 1;
      continue;
    }
    if (ch === 'x') {
      out.push(PHONEME_TABLE.k, PHONEME_TABLE.s);
      i += 1;
      continue;
    }

    const spec = PHONEME_TABLE[ch];
    if (spec) {
      out.push(spec);
    }
    i += 1;
  }

  out.push({ ...SILENCE_PHONEME, durationMs: 70 });
  return out;
}

class KlattResonator {
  private y1 = 0;
  private y2 = 0;
  private a = 0;
  private b = 0;
  private c = 0;

  setParams(freqHz: number, bwHz: number, sampleRate: number): void {
    const f = clamp(freqHz, 60, sampleRate * 0.45);
    const bw = clamp(bwHz, 35, 1200);
    const r = Math.exp((-Math.PI * bw) / sampleRate);
    this.c = -(r * r);
    this.b = 2 * r * Math.cos((2 * Math.PI * f) / sampleRate);
    this.a = 1 - this.b - this.c;
  }

  process(x: number): number {
    const y = this.a * x + this.b * this.y1 + this.c * this.y2;
    this.y2 = this.y1;
    this.y1 = Number.isFinite(y) ? y : 0;
    return this.y1;
  }
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Pure Klatt vocal-tract formant synthesizer with co-articulated VisemeId lip-sync frames.
 */
export function synthesizeKlattLocalPcm(
  text: string,
  emotion: FilmEmotionId,
  voiceSpec: PiperVitsVoiceSpec,
  sampleRate = 22050,
): {
  pcm: Float32Array;
  sampleRate: number;
  lipSyncFrames: VoiceLipSyncFrame[];
} {
  const sr = clamp(Math.round(sampleRate), 8000, 48000);
  const emo = EMOTION_PROSODY[emotion] ?? EMOTION_PROSODY.neutral;
  const phonemes = textToPhonemes(text);

  const rateScale = clamp(voiceSpec.speakingRate * emo.rateMul, 0.65, 1.55);
  const segSamples: number[] = phonemes.map((p) =>
    Math.max(1, Math.round(((p.durationMs / rateScale) * sr) / 1000)),
  );
  const totalSamples = segSamples.reduce((acc, s) => acc + s, 0);

  const pcm = new Float32Array(totalSamples);
  const r1 = new KlattResonator();
  const r2 = new KlattResonator();
  const r3 = new KlattResonator();
  const r4 = new KlattResonator();
  const rFric = new KlattResonator();

  // Warmth shifts F4 & spectral tilt
  const warmth = clamp(voiceSpec.timbreWarmth, 0, 1);
  const f4Hz = lerp(3650, 3150, warmth);
  const baseF0 = clamp(voiceSpec.basePitchHz * emo.pitchMul, 65, 360);

  // Deterministic LCG PRNG for aspiration & frication noise
  let seed = 0x517cc1b7;
  const nextNoise = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };

  let glottalPhase = 0;
  let globalSample = 0;
  let lpPrev = 0;
  const lpAlpha = lerp(0.55, 0.25, warmth);

  // Sample lip-sync frames at 50 Hz (every 20ms)
  const frameStep = Math.max(1, Math.round(sr * 0.02));
  const lipSyncFrames: VoiceLipSyncFrame[] = [];
  let frameEnergyAcc = 0;
  let frameSampleCount = 0;
  let currentFrameViseme: VisemeId = 'closed';

  for (let pIdx = 0; pIdx < phonemes.length; pIdx++) {
    const cur = phonemes[pIdx];
    const prev = pIdx > 0 ? phonemes[pIdx - 1] : cur;
    const next = pIdx + 1 < phonemes.length ? phonemes[pIdx + 1] : cur;
    const nSeg = segSamples[pIdx];
    const transLen = Math.floor(nSeg * 0.28);

    for (let s = 0; s < nSeg; s++) {
      // Co-articulated formant interpolation
      let f1 = cur.f1;
      let f2 = cur.f2;
      let f3 = cur.f3;
      let b1 = cur.b1;
      let b2 = cur.b2;
      let b3 = cur.b3;

      if (transLen > 0 && s < transLen) {
        const alpha = 0.5 + 0.5 * (s / transLen);
        f1 = lerp(prev.f1, cur.f1, alpha);
        f2 = lerp(prev.f2, cur.f2, alpha);
        f3 = lerp(prev.f3, cur.f3, alpha);
        b1 = lerp(prev.b1, cur.b1, alpha);
        b2 = lerp(prev.b2, cur.b2, alpha);
        b3 = lerp(prev.b3, cur.b3, alpha);
      } else if (transLen > 0 && s > nSeg - transLen) {
        const alpha = 0.5 * ((s - (nSeg - transLen)) / transLen);
        f1 = lerp(cur.f1, next.f1, alpha);
        f2 = lerp(cur.f2, next.f2, alpha);
        f3 = lerp(cur.f3, next.f3, alpha);
      }

      // Update resonator coefficients every 16 samples for speed & stability
      if ((s & 15) === 0) {
        r1.setParams(f1, b1, sr);
        r2.setParams(f2, b2, sr);
        r3.setParams(f3, b3, sr);
        r4.setParams(f4Hz, 260, sr);
        rFric.setParams(cur.fricativeCenterHz, 700, sr);
      }

      const progress = totalSamples > 1 ? globalSample / (totalSamples - 1) : 0;
      const vibrato =
        1 +
        emo.vibratoDepth *
          Math.sin((2 * Math.PI * 5.2 * globalSample) / sr);
      const contour = 1 + emo.pitchContourSlope * (progress - 0.5);
      const f0 = clamp(baseF0 * contour * vibrato, 55, 420);

      // Rosenberg glottal pulse (40% open, 16% closing, 44% closed)
      glottalPhase += f0 / sr;
      if (glottalPhase >= 1) glottalPhase -= 1;

      let glottal = 0;
      if (cur.voiced) {
        if (glottalPhase < 0.4) {
          const u = glottalPhase / 0.4;
          glottal = 0.5 * (1 - Math.cos(Math.PI * u));
        } else if (glottalPhase < 0.56) {
          const u = (glottalPhase - 0.4) / 0.16;
          glottal = Math.cos((Math.PI * 0.5) * u);
        }
        // Zero-mean center
        glottal = glottal - 0.28;
      }

      const noise = nextNoise();
      const source =
        glottal * (cur.voiced ? 1.0 : 0.0) + noise * cur.aspiration * 0.45;

      // Parallel Klatt formant sum
      const vocalOut =
        r1.process(source) * 0.65 +
        r2.process(source) * 0.32 +
        r3.process(source) * 0.14 +
        r4.process(source) * 0.06;

      const fricOut =
        cur.frication > 0 ? rFric.process(noise) * cur.frication * 0.45 : 0;

      // Smooth segment envelope
      const envAttack = Math.min(1, s / Math.max(1, Math.min(48, nSeg * 0.2)));
      const envRelease = Math.min(
        1,
        (nSeg - 1 - s) / Math.max(1, Math.min(48, nSeg * 0.2)),
      );
      const env = Math.min(envAttack, envRelease) * cur.amplitude * emo.energyGain;

      const rawSample = (vocalOut + fricOut) * env;
      lpPrev = lpPrev + lpAlpha * (rawSample - lpPrev);
      const sample = clamp(Math.tanh(lpPrev * 1.35), -0.95, 0.95);

      pcm[globalSample] = sanitizeSample(sample);

      frameEnergyAcc += sample * sample;
      frameSampleCount++;
      currentFrameViseme = cur.viseme;

      if (frameSampleCount >= frameStep) {
        const rms = Math.sqrt(frameEnergyAcc / frameSampleCount);
        const energy = clamp(rms * 2.6, 0, 1);
        lipSyncFrames.push({
          t: globalSample / sr,
          energy,
          viseme: energy < 0.04 ? 'closed' : currentFrameViseme,
        });
        frameEnergyAcc = 0;
        frameSampleCount = 0;
      }

      globalSample++;
    }
  }

  if (frameSampleCount > 0) {
    const rms = Math.sqrt(frameEnergyAcc / frameSampleCount);
    const energy = clamp(rms * 2.6, 0, 1);
    lipSyncFrames.push({
      t: globalSample / sr,
      energy,
      viseme: energy < 0.04 ? 'closed' : currentFrameViseme,
    });
  }

  return { pcm, sampleRate: sr, lipSyncFrames };
}

function extractLipSyncFramesFromPcm(
  pcm: Float32Array,
  sampleRate: number,
): VoiceLipSyncFrame[] {
  const sr = clamp(sampleRate, 4000, 48000);
  const step = Math.max(1, Math.round(sr * 0.02));
  const frames: VoiceLipSyncFrame[] = [];

  for (let i = 0; i < pcm.length; i += step) {
    const end = Math.min(pcm.length, i + step);
    const len = end - i;
    let sumSq = 0;
    let zcr = 0;
    let prev = sanitizeSample(pcm[i]);
    for (let j = i; j < end; j++) {
      const v = sanitizeSample(pcm[j]);
      sumSq += v * v;
      if ((v >= 0 && prev < 0) || (v < 0 && prev >= 0)) {
        zcr++;
      }
      prev = v;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, len));
    const energy = clamp(rms * 2.8, 0, 1);
    const zcrNorm = zcr / Math.max(1, len);

    let viseme: VisemeId = 'closed';
    if (energy >= 0.05) {
      if (zcrNorm > 0.28) {
        viseme = 'FV';
      } else if (zcrNorm > 0.16) {
        viseme = 'EE';
      } else if (energy > 0.45) {
        viseme = 'AA';
      } else if (zcrNorm > 0.08) {
        viseme = 'OH';
      } else {
        viseme = 'OO';
      }
    }

    frames.push({
      t: i / sr,
      energy,
      viseme,
    });
  }

  return frames;
}

function buildWaveform48(pcm: Float32Array): number[] {
  const bars = 48;
  const out = new Array<number>(bars).fill(0);
  if (pcm.length === 0) return out;

  const chunk = Math.max(1, Math.floor(pcm.length / bars));
  let maxPeak = 1e-6;
  for (let b = 0; b < bars; b++) {
    const start = b * chunk;
    const end = b === bars - 1 ? pcm.length : Math.min(pcm.length, start + chunk);
    let peak = 0;
    for (let i = start; i < end; i++) {
      const v = Math.abs(sanitizeSample(pcm[i]));
      if (v > peak) peak = v;
    }
    out[b] = peak;
    if (peak > maxPeak) maxPeak = peak;
  }

  for (let b = 0; b < bars; b++) {
    out[b] = clamp(out[b] / maxPeak, 0, 1);
  }
  return out;
}

function encodePcm16Wav(pcm: Float32Array, sampleRate: number): Uint8Array {
  const sr = Math.round(clamp(sampleRate, 8000, 48000));
  const numSamples = pcm.length;
  const dataSize = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format = 1
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = clamp(sanitizeSample(pcm[i]), -1, 1);
    const int16 = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    view.setInt16(offset, int16, true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

export interface PiperOrKlattDialogueRequest {
  text: string;
  emotion?: FilmEmotionId;
  voiceId?: string;
  sampleRate?: number;
  pitchScale?: number;
  timeScale?: number;
  remotePcm?: Float32Array | null;
}

export interface PiperOrKlattDialogueResult {
  pcm: Float32Array;
  sampleRate: number;
  voice: PiperVitsVoiceSpec;
  engineUsed: 'piper-vits-psola' | 'klatt-psola';
  lipSyncTrack: VoiceLipSyncTrack;
  wavBytes: Uint8Array;
}

export function synthesizePiperOrKlattDialogue(
  req: PiperOrKlattDialogueRequest,
): PiperOrKlattDialogueResult {
  const emotion: FilmEmotionId = req.emotion ?? 'neutral';
  const voice = getPiperVoiceProfile(req.voiceId, req.text);
  const sampleRate = clamp(Math.round(req.sampleRate ?? 22050), 8000, 48000);

  let pcm: Float32Array;
  let engineUsed: 'piper-vits-psola' | 'klatt-psola';
  let frames: VoiceLipSyncFrame[];

  if (req.remotePcm && req.remotePcm.length > 0) {
    engineUsed = 'piper-vits-psola';
    pcm = applyTdPsola(req.remotePcm, sampleRate, {
      pitchScale: req.pitchScale,
      timeScale: req.timeScale,
      emotion,
    });
    frames = extractLipSyncFramesFromPcm(pcm, sampleRate);
  } else {
    engineUsed = 'klatt-psola';
    const klatt = synthesizeKlattLocalPcm(req.text, emotion, voice, sampleRate);
    const needsPsola =
      (req.pitchScale !== undefined && Math.abs(req.pitchScale - 1.0) > 0.004) ||
      (req.timeScale !== undefined && Math.abs(req.timeScale - 1.0) > 0.004);

    if (needsPsola) {
      pcm = applyTdPsola(klatt.pcm, sampleRate, {
        pitchScale: req.pitchScale,
        timeScale: req.timeScale,
        emotion: 'neutral', // Emotion prosody already applied in Klatt synthesis
      });
      const actualTimeScale = clamp(req.timeScale ?? 1.0, 0.65, 1.55);
      frames = klatt.lipSyncFrames.map((f) => ({
        t: f.t / actualTimeScale,
        energy: f.energy,
        viseme: f.viseme,
      }));
    } else {
      pcm = klatt.pcm;
      frames = klatt.lipSyncFrames;
    }
  }

  const durationSec = pcm.length / sampleRate;
  const lipSyncTrack: VoiceLipSyncTrack = {
    audioBlobKey: `tts:${voice.id}`,
    durationSec,
    sampleRateHz: sampleRate,
    frames,
    waveform: buildWaveform48(pcm),
    source: 'file',
    label: `${voice.id} (${engineUsed})`,
  };

  const wavBytes = encodePcm16Wav(pcm, sampleRate);

  return {
    pcm,
    sampleRate,
    voice,
    engineUsed,
    lipSyncTrack,
    wavBytes,
  };
}

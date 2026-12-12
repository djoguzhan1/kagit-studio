import type { FilmEmotionId, FilmProjectGraph, WeatherKind, WorldSetId } from '../types/film';
import { loadBlob } from './db';
import { evaluateCharacterPose25D } from './film25dEngine';
import { decodeAudioBlobToMonoPCM } from './filmMocapLipSync';
import type { PcmBufferLike } from './audioEngine';
import {
  mixScoreStems,
  resolveMixModeStemGains,
  resolveScoreMusicalProfile,
  SCORE_STEM_IDS,
  synthesizeFiveStemScore,
  type ScoreStemId,
} from './scoreEngine';

export type ExtendedWorldSetId =
  | WorldSetId
  | 'cosmic-nebula'
  | 'concert-stage'
  | 'canyon-chase'
  | 'space';

export type FilmAudioMixMode = 'full' | 'voice-only' | 'muted';

export interface WorldSoundProfile {
  id: string;
  /** Footstep duration (s), bandpass center (Hz), Q, envelope decay, heel thud start/end (Hz) */
  footstep: {
    durSec: number;
    bpFreqHz: number;
    bpQ: number;
    decay: number;
    thudStartHz: number;
    thudEndHz: number;
    splashMix: number;
  };
  /** Ambient filter cutoff & character */
  ambience: {
    filterType: BiquadFilterType;
    cutoffHz: number;
    q: number;
    gainMul: number;
  };
  /** 4-chord cinematic progression (4 voices per chord in Hz) + warm bell arpeggio notes */
  chords: [
    [number, number, number, number],
    [number, number, number, number],
    [number, number, number, number],
    [number, number, number, number],
  ];
  arpeggioHz: [number, number, number, number];
  padCutoffHz: number;
}

export const WORLD_SOUND_PROFILES: Record<string, WorldSoundProfile> = {
  'rainy-alley': {
    id: 'rainy-alley',
    footstep: {
      durSec: 0.088,
      bpFreqHz: 2150,
      bpQ: 1.15,
      decay: 5.4,
      thudStartHz: 122,
      thudEndHz: 48,
      splashMix: 0.45,
    },
    ambience: { filterType: 'bandpass', cutoffHz: 1480, q: 0.68, gainMul: 1.0 },
    // Dm9 -> Bbmaj7 -> Gm9 -> Asus4
    chords: [
      [146.83, 220.0, 261.63, 329.63],
      [116.54, 174.61, 220.0, 293.66],
      [196.0, 233.08, 293.66, 392.0],
      [110.0, 220.0, 293.66, 329.63],
    ],
    arpeggioHz: [587.33, 659.25, 440.0, 523.25],
    padCutoffHz: 720,
  },
  'golden-hill': {
    id: 'golden-hill',
    footstep: {
      durSec: 0.072,
      bpFreqHz: 720,
      bpQ: 1.65,
      decay: 7.4,
      thudStartHz: 96,
      thudEndHz: 44,
      splashMix: 0.08,
    },
    ambience: { filterType: 'lowpass', cutoffHz: 560, q: 1.05, gainMul: 0.85 },
    // Fmaj9 -> Cmaj7 -> Gm9 -> Bbmaj7 (warm pastoral sunset)
    chords: [
      [174.61, 220.0, 261.63, 392.0],
      [130.81, 196.0, 246.94, 329.63],
      [196.0, 233.08, 293.66, 349.23],
      [116.54, 174.61, 220.0, 293.66],
    ],
    arpeggioHz: [523.25, 659.25, 587.33, 440.0],
    padCutoffHz: 840,
  },
  'moonlit-forest': {
    id: 'moonlit-forest',
    footstep: {
      durSec: 0.068,
      bpFreqHz: 1080,
      bpQ: 1.9,
      decay: 8.2,
      thudStartHz: 106,
      thudEndHz: 46,
      splashMix: 0.14,
    },
    ambience: { filterType: 'lowpass', cutoffHz: 410, q: 1.2, gainMul: 0.78 },
    // Dm9 -> Gm9 -> Bbmaj7 -> Asus4 (nocturnal enchanted forest)
    chords: [
      [146.83, 220.0, 261.63, 329.63],
      [196.0, 233.08, 293.66, 392.0],
      [116.54, 174.61, 220.0, 293.66],
      [110.0, 220.0, 293.66, 329.63],
    ],
    arpeggioHz: [440.0, 523.25, 587.33, 659.25],
    padCutoffHz: 660,
  },
  'cosmic-nebula': {
    id: 'cosmic-nebula',
    footstep: {
      durSec: 0.095,
      bpFreqHz: 1580,
      bpQ: 2.45,
      decay: 6.2,
      thudStartHz: 88,
      thudEndHz: 38,
      splashMix: 0.25,
    },
    ambience: { filterType: 'bandpass', cutoffHz: 620, q: 1.6, gainMul: 0.72 },
    // Dmaj9 -> Bm9 -> Gmaj7#11 -> Asus4 (ethereal Lydian cosmos)
    chords: [
      [146.83, 220.0, 277.18, 369.99],
      [123.47, 185.0, 220.0, 329.63],
      [196.0, 246.94, 293.66, 369.99],
      [110.0, 220.0, 293.66, 329.63],
    ],
    arpeggioHz: [587.33, 739.99, 659.25, 493.88],
    padCutoffHz: 920,
  },
  'concert-stage': {
    id: 'concert-stage',
    footstep: {
      durSec: 0.062,
      bpFreqHz: 860,
      bpQ: 2.6,
      decay: 9.2,
      thudStartHz: 144,
      thudEndHz: 58,
      splashMix: 0.05,
    },
    ambience: { filterType: 'lowpass', cutoffHz: 480, q: 0.9, gainMul: 0.68 },
    // Am9 -> Fmaj7 -> Cmaj9 -> G6 (warm theatrical stage lights)
    chords: [
      [110.0, 196.0, 246.94, 261.63],
      [174.61, 220.0, 261.63, 329.63],
      [130.81, 196.0, 246.94, 293.66],
      [196.0, 246.94, 293.66, 329.63],
    ],
    arpeggioHz: [523.25, 659.25, 783.99, 587.33],
    padCutoffHz: 880,
  },
  'canyon-chase': {
    id: 'canyon-chase',
    footstep: {
      durSec: 0.076,
      bpFreqHz: 1420,
      bpQ: 1.35,
      decay: 7.0,
      thudStartHz: 112,
      thudEndHz: 45,
      splashMix: 0.18,
    },
    ambience: { filterType: 'bandpass', cutoffHz: 780, q: 1.1, gainMul: 0.88 },
    // Dm9 -> C6 -> Bbmaj7 -> Asus4 (red canyon western-cinema pulse)
    chords: [
      [146.83, 220.0, 261.63, 329.63],
      [130.81, 196.0, 220.0, 329.63],
      [116.54, 174.61, 220.0, 293.66],
      [110.0, 220.0, 293.66, 329.63],
    ],
    arpeggioHz: [587.33, 523.25, 440.0, 392.0],
    padCutoffHz: 790,
  },
};

export function getWorldSoundProfile(setId?: ExtendedWorldSetId | string): WorldSoundProfile {
  if (setId === 'space') return WORLD_SOUND_PROFILES['cosmic-nebula'];
  if (setId && WORLD_SOUND_PROFILES[setId]) return WORLD_SOUND_PROFILES[setId];
  return WORLD_SOUND_PROFILES['rainy-alley'];
}

/**
 * Generates an 8.0-second seamless equal-power (`cos/sin`) crossfaded ambience buffer!
 * Includes pink/brown filtered texture, slow wind gust breathing, and individual resonant
 * water-droplet pings when `weather === 'rain'` — with ZERO loop boundary click!
 */
const _ambiencePcmCache = new Map<string, Float32Array>();
const _foleyBufferCache = new WeakMap<BaseAudioContext, Map<string, AudioBuffer>>();

function getOrCreateCachedAudioBuffer(
  ctx: AudioContext,
  key: string,
  buildPcm: (sr: number) => Float32Array
): AudioBuffer {
  let map = _foleyBufferCache.get(ctx);
  if (!map) {
    map = new Map<string, AudioBuffer>();
    _foleyBufferCache.set(ctx, map);
  }
  const fullKey = `${key}:${ctx.sampleRate}`;
  const cached = map.get(fullKey);
  if (cached) return cached;
  const pcm = buildPcm(ctx.sampleRate);
  const buf = ctx.createBuffer(1, pcm.length, ctx.sampleRate);
  buf.getChannelData(0).set(pcm);
  map.set(fullKey, buf);
  return buf;
}

function disconnectOnEnded(source: AudioScheduledSourceNode, nodes: AudioNode[]): void {
  source.onended = () => {
    try {
      source.disconnect();
    } catch {
      // ignore
    }
    for (const n of nodes) {
      try {
        n.disconnect();
      } catch {
        // ignore
      }
    }
  };
}

export function buildSeamlessAmbienceMonoPCM(
  sampleRate: number,
  weather: WeatherKind
): Float32Array {
  const sr = Math.max(8000, Math.round(sampleRate));
  const cacheKey = `${sr}:${weather}`;
  const hit = _ambiencePcmCache.get(cacheKey);
  if (hit) return hit;
  const loopSec = 8.0;
  const xfadeSec = 1.6;
  const len = Math.floor(sr * loopSec);
  const xfadeLen = Math.floor(sr * xfadeSec);
  const rawLen = len + xfadeLen;
  const raw = new Float32Array(rawLen);

  let seed = 0x51f2a9c3;
  const nextWhite = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return ((seed >>> 0) / 4294967295) * 2 - 1;
  };

  let brown = 0;
  let pink0 = 0;
  let pink1 = 0;
  for (let i = 0; i < rawLen; i++) {
    const t = i / sr;
    const w = nextWhite();
    brown = 0.994 * brown + w * 0.055;
    pink0 = 0.955 * pink0 + w * 0.14;
    pink1 = 0.78 * pink1 + w * 0.24;

    // Gentle continuous wind breathing wave (periodic over 8.0s)
    const gust = 0.8 + 0.2 * Math.sin((2 * Math.PI * t) / loopSec);
    if (weather === 'rain') {
      raw[i] = (pink1 * 0.42 + pink0 * 0.36 + brown * 0.22) * gust;
    } else if (weather === 'wind-leaves') {
      const rustle = 0.75 + 0.25 * Math.sin((4 * Math.PI * t) / loopSec + 0.7);
      raw[i] = (brown * 0.68 + pink0 * 0.32) * gust * rustle;
    } else {
      raw[i] = (brown * 0.8 + pink0 * 0.2) * gust * 0.85;
    }
  }

  // Add discrete resonant water-droplet pings on wet cobblestones when weather === 'rain'
  if (weather === 'rain') {
    const dropCount = 30;
    for (let d = 0; d < dropCount; d++) {
      const pos = Math.floor(((d + 0.37) / dropCount) * rawLen);
      const baseHz = 1050 + ((d * 397) % 1350);
      const dropSamples = Math.floor(0.032 * sr);
      let phase = 0;
      for (let k = 0; k < dropSamples && pos + k < rawLen; k++) {
        const u = k / dropSamples;
        const chirpHz = baseHz * (1 + u * 0.22); // upward bubble-cavity pitch chirp!
        phase += (2 * Math.PI * chirpHz) / sr;
        const env = Math.exp(-u * 6.5) * Math.min(1, k / (0.002 * sr));
        raw[pos + k] += Math.sin(phase) * 0.14 * env;
      }
    }
  }

  // Fold tail [len .. len + xfadeLen) onto head [0 .. xfadeLen) using equal-power sin/cos crossfade!
  const out = new Float32Array(len);
  for (let i = 0; i < xfadeLen; i++) {
    const u = i / xfadeLen;
    const gainHead = Math.sin(u * Math.PI * 0.5);
    const gainTail = Math.cos(u * Math.PI * 0.5);
    out[i] = raw[i] * gainHead + raw[len + i] * gainTail;
  }
  for (let i = xfadeLen; i < len; i++) {
    out[i] = raw[i];
  }
  if (_ambiencePcmCache.size > 16) {
    const firstKey = _ambiencePcmCache.keys().next().value;
    if (firstKey !== undefined) _ambiencePcmCache.delete(firstKey);
  }
  _ambiencePcmCache.set(cacheKey, out);
  return out;
}

export const DIALOGUE_DUCK_DB = -9.5;
export const DIALOGUE_DUCK_FLOOR = Math.pow(10, DIALOGUE_DUCK_DB / 20);

export const VOCAL_PRESENCE_NOTCH_LOW_HZ = 1500;
export const VOCAL_PRESENCE_NOTCH_HIGH_HZ = 2800;

export const TARGET_INTEGRATED_LUFS = -16;
export const TRUE_PEAK_CEILING_DBTP = -1.5;

/**
 * Applies a biquad peaking cut filter centered in 1.5-2.8 kHz (~2050 Hz, -5.5 dB, Q=1.6)
 * to music/ambience so dialogue speech remains crisp when `activeMask` is active.
 */
export function applyVocalPresenceNotch(
  samples: Float32Array,
  sampleRate: number,
  activeMask?: Uint8Array | null,
  maskSampleRateHz?: number
): Float32Array {
  const n = samples.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  const sr = Number.isFinite(sampleRate) && sampleRate >= 8000 ? sampleRate : 48000;
  const centerHz = Math.min(
    sr * 0.45,
    Math.sqrt(VOCAL_PRESENCE_NOTCH_LOW_HZ * VOCAL_PRESENCE_NOTCH_HIGH_HZ)
  );
  const q = 1.6;
  const gainDb = -5.5;
  const A = Math.pow(10, gainDb / 40);
  const w0 = (2 * Math.PI * centerHz) / sr;
  const cosW0 = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * q);

  const a0 = 1 + alpha / A;
  const b0 = (1 + alpha * A) / a0;
  const b1 = (-2 * cosW0) / a0;
  const b2 = (1 - alpha * A) / a0;
  const a1 = (-2 * cosW0) / a0;
  const a2 = (1 - alpha / A) / a0;

  const hasMask = Boolean(activeMask && activeMask.length > 0);
  const maskRate =
    maskSampleRateHz && Number.isFinite(maskSampleRateHz) && maskSampleRateHz > 0
      ? maskSampleRateHz
      : sr;
  const attackAlpha = 1 - Math.exp(-1 / Math.max(1, sr * 0.025));
  const releaseAlpha = 1 - Math.exp(-1 / Math.max(1, sr * 0.08));

  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  let gate = hasMask ? 0 : 1;

  for (let i = 0; i < n; i++) {
    const raw = samples[i];
    const x0 = Number.isFinite(raw) ? raw : 0;
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = Number.isFinite(y0) ? y0 : 0;

    if (hasMask && activeMask) {
      const mIdx = Math.min(activeMask.length - 1, Math.max(0, Math.floor((i / sr) * maskRate)));
      const target = activeMask[mIdx] > 0 ? 1 : 0;
      const coeff = target > gate ? attackAlpha : releaseAlpha;
      gate += (target - gate) * coeff;
    }

    const mixed = x0 * (1 - gate) + y1 * gate;
    out[i] = Number.isFinite(mixed) ? mixed : 0;
  }

  return out;
}

function applyBiquadFilter(
  samples: Float32Array,
  b0: number,
  b1: number,
  b2: number,
  a1: number,
  a2: number
): Float32Array {
  const out = new Float32Array(samples.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < samples.length; i++) {
    const raw = samples[i];
    const x0 = Number.isFinite(raw) ? raw : 0;
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = Number.isFinite(y0) ? y0 : 0;
    out[i] = y1;
  }
  return out;
}

function applyKWeighting(samples: Float32Array, sampleRate: number): Float32Array {
  const sr = Number.isFinite(sampleRate) && sampleRate >= 8000 ? sampleRate : 48000;

  // Stage 1: ITU-R BS.1770-4 pre-filter high-shelf (+4 dB above ~1682 Hz)
  const db = 3.999843853973347;
  const f0Shelf = 1681.974450955533;
  const qShelf = 0.7071752369554196;
  const K1 = Math.tan((Math.PI * Math.min(f0Shelf, sr * 0.45)) / sr);
  const Vh = Math.pow(10, db / 20);
  const Vb = Math.pow(Vh, 0.4996667741545416);
  const a0s = 1 + K1 / qShelf + K1 * K1;
  const s1b0 = (Vh + (Vb * K1) / qShelf + K1 * K1) / a0s;
  const s1b1 = (2 * (K1 * K1 - Vh)) / a0s;
  const s1b2 = (Vh - (Vb * K1) / qShelf + K1 * K1) / a0s;
  const s1a1 = (2 * (K1 * K1 - 1)) / a0s;
  const s1a2 = (1 - K1 / qShelf + K1 * K1) / a0s;

  const stage1 = applyBiquadFilter(samples, s1b0, s1b1, s1b2, s1a1, s1a2);

  // Stage 2: ITU-R BS.1770-4 RLB high-pass (~38.14 Hz)
  const f0Hp = 38.13547087602444;
  const qHp = 0.5003270373238773;
  const K2 = Math.tan((Math.PI * Math.min(f0Hp, sr * 0.45)) / sr);
  const a0h = 1 + K2 / qHp + K2 * K2;
  const s2b0 = 1 / a0h;
  const s2b1 = -2 / a0h;
  const s2b2 = 1 / a0h;
  const s2a1 = (2 * (K2 * K2 - 1)) / a0h;
  const s2a2 = (1 - K2 / qHp + K2 * K2) / a0h;

  return applyBiquadFilter(stage1, s2b0, s2b1, s2b2, s2a1, s2a2);
}

/**
 * Estimates BS.1770-style K-weighted integrated loudness in LUFS.
 * Returns `-Infinity` on silence or empty buffers.
 */
export function measureIntegratedLufs(samples: Float32Array, sampleRate: number): number {
  const n = samples.length;
  if (n === 0) return -Infinity;

  const sr = Number.isFinite(sampleRate) && sampleRate >= 8000 ? sampleRate : 48000;
  const kw = applyKWeighting(samples, sr);

  const blockSamples = Math.max(1, Math.round(sr * 0.4));
  const hopSamples = Math.max(1, Math.round(sr * 0.1));

  const blockEnergies: number[] = [];
  if (n < blockSamples) {
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      sumSq += kw[i] * kw[i];
    }
    blockEnergies.push(sumSq / n);
  } else {
    for (let start = 0; start + blockSamples <= n; start += hopSamples) {
      let sumSq = 0;
      for (let i = 0; i < blockSamples; i++) {
        const v = kw[start + i];
        sumSq += v * v;
      }
      blockEnergies.push(sumSq / blockSamples);
    }
  }

  // Absolute gate (-70 LUFS)
  const absGateLinear = Math.pow(10, (-70 + 0.691) / 10);
  let absSum = 0;
  let absCount = 0;
  for (let i = 0; i < blockEnergies.length; i++) {
    if (blockEnergies[i] > absGateLinear && blockEnergies[i] > 1e-12) {
      absSum += blockEnergies[i];
      absCount++;
    }
  }
  if (absCount === 0) return -Infinity;

  const absMean = absSum / absCount;
  // Relative gate (-10 LU below absolute-gated mean)
  const relGateLinear = absMean * Math.pow(10, -10 / 10);
  let relSum = 0;
  let relCount = 0;
  for (let i = 0; i < blockEnergies.length; i++) {
    if (blockEnergies[i] > relGateLinear && blockEnergies[i] > absGateLinear) {
      relSum += blockEnergies[i];
      relCount++;
    }
  }
  if (relCount === 0) return -Infinity;

  const meanEnergy = relSum / relCount;
  if (!(meanEnergy > 1e-12)) return -Infinity;
  return -0.691 + 10 * Math.log10(meanEnergy);
}

/**
 * Estimates BS.1770-style K-weighted integrated loudness in LUFS for a stereo pair
 * by averaging K-weighted channel power `0.5 * (kwL^2 + kwR^2)` so anti-phase stereo
 * signals do not cancel out. Returns `-Infinity` on silence or empty buffers.
 */
export function measureIntegratedLufsStereo(
  left: Float32Array,
  right: Float32Array,
  sampleRate: number
): number {
  const n = Math.min(left.length, right.length);
  if (n === 0) return -Infinity;

  const sr = Number.isFinite(sampleRate) && sampleRate >= 8000 ? sampleRate : 48000;
  const kwL = applyKWeighting(left.length === n ? left : left.subarray(0, n), sr);
  const kwR = applyKWeighting(right.length === n ? right : right.subarray(0, n), sr);

  const blockSamples = Math.max(1, Math.round(sr * 0.4));
  const hopSamples = Math.max(1, Math.round(sr * 0.1));

  const blockEnergies: number[] = [];
  if (n < blockSamples) {
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      sumSq += 0.5 * (kwL[i] * kwL[i] + kwR[i] * kwR[i]);
    }
    blockEnergies.push(sumSq / n);
  } else {
    for (let start = 0; start + blockSamples <= n; start += hopSamples) {
      let sumSq = 0;
      for (let i = 0; i < blockSamples; i++) {
        const l = kwL[start + i];
        const r = kwR[start + i];
        sumSq += 0.5 * (l * l + r * r);
      }
      blockEnergies.push(sumSq / blockSamples);
    }
  }

  // Absolute gate (-70 LUFS)
  const absGateLinear = Math.pow(10, (-70 + 0.691) / 10);
  let absSum = 0;
  let absCount = 0;
  for (let i = 0; i < blockEnergies.length; i++) {
    if (blockEnergies[i] > absGateLinear && blockEnergies[i] > 1e-12) {
      absSum += blockEnergies[i];
      absCount++;
    }
  }
  if (absCount === 0) return -Infinity;

  const absMean = absSum / absCount;
  // Relative gate (-10 LU below absolute-gated mean)
  const relGateLinear = absMean * Math.pow(10, -10 / 10);
  let relSum = 0;
  let relCount = 0;
  for (let i = 0; i < blockEnergies.length; i++) {
    if (blockEnergies[i] > relGateLinear && blockEnergies[i] > absGateLinear) {
      relSum += blockEnergies[i];
      relCount++;
    }
  }
  if (relCount === 0) return -Infinity;

  const meanEnergy = relSum / relCount;
  if (!(meanEnergy > 1e-12)) return -Infinity;
  return -0.691 + 10 * Math.log10(meanEnergy);
}

/**
 * Normalizes a buffer to `targetLufs` (default -16 LUFS) for non-silent mixes, with zero NaN/Inf.
 */
export function normalizeToTargetLufs(
  samples: Float32Array,
  sampleRate: number,
  targetLufs: number = TARGET_INTEGRATED_LUFS
): Float32Array {
  const n = samples.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  const currentLufs = measureIntegratedLufs(samples, sampleRate);
  if (!Number.isFinite(currentLufs) || currentLufs <= -70) {
    for (let i = 0; i < n; i++) {
      out[i] = Number.isFinite(samples[i]) ? samples[i] : 0;
    }
    return out;
  }

  const safeTarget = Number.isFinite(targetLufs) ? targetLufs : TARGET_INTEGRATED_LUFS;
  const gainDb = Math.max(-36, Math.min(36, safeTarget - currentLufs));
  const gain = Math.pow(10, gainDb / 20);

  for (let i = 0; i < n; i++) {
    const v = samples[i];
    out[i] = Number.isFinite(v) ? v * gain : 0;
  }
  return out;
}

/**
 * True-peak limiter with 4x Catmull-Rom oversampled peak detection and smooth gain reduction,
 * guaranteeing `max |sample| <= 10^(ceilingDbTp / 20)` (default -1.5 dBTP).
 */
function sampleTruePeak4x(
  samples: Float32Array,
  i: number,
  n: number
): { s0: number; truePeak: number } {
  const s0 = Number.isFinite(samples[i]) ? samples[i] : 0;
  const sm1 = i > 0 && Number.isFinite(samples[i - 1]) ? samples[i - 1] : s0;
  const s1 = i + 1 < n && Number.isFinite(samples[i + 1]) ? samples[i + 1] : s0;
  const s2 = i + 2 < n && Number.isFinite(samples[i + 2]) ? samples[i + 2] : s1;

  // 4x oversampled Catmull-Rom true-peak check
  let truePeak = Math.abs(s0);
  for (let k = 1; k <= 3; k++) {
    const t = k * 0.25;
    const t2 = t * t;
    const t3 = t2 * t;
    const interp =
      0.5 *
      (2 * s0 +
        (-sm1 + s1) * t +
        (2 * sm1 - 5 * s0 + 4 * s1 - s2) * t2 +
        (-sm1 + 3 * s0 - 3 * s1 + s2) * t3);
    const absInterp = Math.abs(interp);
    if (absInterp > truePeak) truePeak = absInterp;
  }

  return { s0, truePeak };
}

export function applyTruePeakLimiter(
  samples: Float32Array,
  ceilingDbTp: number = TRUE_PEAK_CEILING_DBTP
): Float32Array {
  const n = samples.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  const safeDb = Number.isFinite(ceilingDbTp) ? Math.min(0, ceilingDbTp) : TRUE_PEAK_CEILING_DBTP;
  const ceiling = Math.pow(10, safeDb / 20);

  const attackAlpha = 0.35; // fast attack
  const releaseAlpha = 0.0025; // smooth ~400-sample release
  let gain = 1.0;

  for (let i = 0; i < n; i++) {
    const { s0, truePeak } = sampleTruePeak4x(samples, i, n);

    const desiredGain = truePeak > ceiling ? ceiling / truePeak : 1.0;
    const alpha = desiredGain < gain ? attackAlpha : releaseAlpha;
    gain += (desiredGain - gain) * alpha;
    if (desiredGain < gain) gain = desiredGain;

    let limited = s0 * gain;
    if (limited > ceiling) limited = ceiling;
    else if (limited < -ceiling) limited = -ceiling;
    out[i] = Number.isFinite(limited) ? limited : 0;
  }

  return out;
}

/**
 * Stereo-linked true-peak limiter computing shared gain reduction from `max(|L|, |R|)`
 * across both channels so stereo imaging stays balanced when one channel hits `ceilingDbTp` first.
 */
export function applyTruePeakLimiterStereo(
  left: Float32Array,
  right: Float32Array,
  ceilingDbTp: number = TRUE_PEAK_CEILING_DBTP
): { left: Float32Array; right: Float32Array } {
  const n = Math.min(left.length, right.length);
  const outLeft = new Float32Array(n);
  const outRight = new Float32Array(n);
  if (n === 0) return { left: outLeft, right: outRight };

  const safeDb = Number.isFinite(ceilingDbTp) ? Math.min(0, ceilingDbTp) : TRUE_PEAK_CEILING_DBTP;
  const ceiling = Math.pow(10, safeDb / 20);

  const attackAlpha = 0.35; // fast attack
  const releaseAlpha = 0.0025; // smooth ~400-sample release
  let gain = 1.0;

  for (let i = 0; i < n; i++) {
    const { s0: s0L, truePeak: tpL } = sampleTruePeak4x(left, i, n);
    const { s0: s0R, truePeak: tpR } = sampleTruePeak4x(right, i, n);
    const truePeak = Math.max(tpL, tpR);

    const desiredGain = truePeak > ceiling ? ceiling / truePeak : 1.0;
    const alpha = desiredGain < gain ? attackAlpha : releaseAlpha;
    gain += (desiredGain - gain) * alpha;
    if (desiredGain < gain) gain = desiredGain;

    let limitedL = s0L * gain;
    if (limitedL > ceiling) limitedL = ceiling;
    else if (limitedL < -ceiling) limitedL = -ceiling;
    outLeft[i] = Number.isFinite(limitedL) ? limitedL : 0;

    let limitedR = s0R * gain;
    if (limitedR > ceiling) limitedR = ceiling;
    else if (limitedR < -ceiling) limitedR = -ceiling;
    outRight[i] = Number.isFinite(limitedR) ? limitedR : 0;
  }

  return { left: outLeft, right: outRight };
}

/**
 * Pure Web Audio API Cinema Soundstage & Procedural Foley Engine.
 * Zero external audio assets — synthesizes synchronized:
 * - 8s equal-power crossfaded weather ambience + individual rain droplets & wind hush
 * - 6-world surface-aware Foot-Contact Foley with ±14% pitch & filter cutoff randomization
 * - Delayed dramatic Thunder rolls on lightning flashes & transition cloth whooshes
 * - World-aware 4-chord cinematic pad (`Dm9 -> Bbmaj7 -> Gm9 -> Asus4`) + soft arpeggio + `-9.5 dB` dialogue ducking
 */
export class FilmFoleyEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private ambientSource: AudioBufferSourceNode | null = null;
  private ambientFilter: BiquadFilterNode | null = null;
  private ambientGain: GainNode | null = null;
  private ambientWeather: WeatherKind = 'none';
  private activeWorldSet: ExtendedWorldSetId = 'rainy-alley';
  private musicOscs: OscillatorNode[] = [];
  private musicGain: GainNode | null = null;
  private musicFilter: BiquadFilterNode | null = null;
  private musicTimer: number | null = null;
  private voiceSource: AudioBufferSourceNode | null = null;
  private voiceGain: GainNode | null = null;
  private voiceCache = new Map<string, AudioBuffer>();
  private activeVoiceKey: string | null = null;
  private running = false;
  private readonly monitorToSpeakers: boolean;

  constructor(opts?: { monitorToSpeakers?: boolean }) {
    this.monitorToSpeakers = opts?.monitorToSpeakers ?? true;
  }

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.85;
      if (this.monitorToSpeakers) {
        this.masterGain.connect(this.ctx.destination);
      }
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  public setMasterMuted(muted: boolean): void {
    if (!this.ctx || !this.masterGain) return;
    this.masterGain.gain.setTargetAtTime(muted ? 0.0001 : 0.85, this.ctx.currentTime, 0.04);
  }

  /** Connects all procedural foley into a MediaStreamDestination for fallback stream recording */
  public attachStreamDestination(): MediaStream | null {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return null;
    const dest = ctx.createMediaStreamDestination();
    this.masterGain.connect(dest);
    return dest.stream;
  }

  public startAmbience(
    weather: WeatherKind,
    intensity: number,
    musicBed: boolean,
    setId: ExtendedWorldSetId = 'rainy-alley'
  ): void {
    this.stop();
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    this.running = true;
    this.ambientWeather = weather;
    this.activeWorldSet = setId;

    if (weather !== 'none' && intensity > 0.05) {
      this.spawnAmbientNoise(ctx, weather, intensity, setId);
    }

    if (musicBed) {
      this.spawnMusicPad(ctx, setId);
    }
  }

  /** Smoothly updates weather intensity, world set, or music toggle WITHOUT popping! */
  public updateAmbience(
    weather: WeatherKind,
    intensity: number,
    musicBed: boolean,
    setId?: ExtendedWorldSetId
  ): void {
    const nextSet = setId ?? this.activeWorldSet;
    if (!this.running) {
      this.startAmbience(weather, intensity, musicBed, nextSet);
      return;
    }
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;

    const worldChanged = nextSet !== this.activeWorldSet;
    this.activeWorldSet = nextSet;
    const prof = getWorldSoundProfile(nextSet);

    if (weather === 'none' || intensity <= 0.05) {
      if (this.ambientGain) {
        this.ambientGain.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.12);
      }
    } else if (weather !== this.ambientWeather || !this.ambientSource) {
      this.stopAmbientOnly();
      this.ambientWeather = weather;
      this.spawnAmbientNoise(ctx, weather, intensity, nextSet);
    } else if (this.ambientGain) {
      const targetGain =
        (weather === 'rain' ? 0.11 : 0.075) * Math.max(0.25, intensity) * prof.ambience.gainMul;
      this.ambientGain.gain.setTargetAtTime(targetGain, ctx.currentTime, 0.15);
    }

    if (musicBed && !this.musicGain) {
      this.spawnMusicPad(ctx, nextSet);
    } else if (!musicBed && this.musicGain) {
      this.musicGain.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.12);
    } else if (musicBed && this.musicGain) {
      if (worldChanged && this.musicFilter) {
        this.musicFilter.frequency.setTargetAtTime(prof.padCutoffHz, ctx.currentTime, 0.25);
      }
      this.musicGain.gain.setTargetAtTime(0.038, ctx.currentTime, 0.14);
    }
  }

  private stopAmbientOnly(): void {
    if (this.ambientSource) {
      try {
        this.ambientSource.stop();
      } catch {
        // ignore
      }
      try {
        this.ambientSource.disconnect();
      } catch {
        // ignore
      }
      this.ambientSource = null;
    }
    if (this.ambientFilter) {
      try {
        this.ambientFilter.disconnect();
      } catch {
        // ignore
      }
      this.ambientFilter = null;
    }
    if (this.ambientGain) {
      try {
        this.ambientGain.disconnect();
      } catch {
        // ignore
      }
      this.ambientGain = null;
    }
  }

  private spawnAmbientNoise(
    ctx: AudioContext,
    weather: WeatherKind,
    intensity: number,
    setId: ExtendedWorldSetId
  ): void {
    if (!this.masterGain) return;
    const prof = getWorldSoundProfile(setId);
    const buf = getOrCreateCachedAudioBuffer(ctx, `amb:${weather}`, (sr) =>
      buildSeamlessAmbienceMonoPCM(sr, weather)
    );

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;

    const filter = ctx.createBiquadFilter();
    filter.type = weather === 'rain' ? 'bandpass' : prof.ambience.filterType;
    filter.frequency.value =
      weather === 'rain'
        ? 1480
        : weather === 'wind-leaves'
          ? Math.max(480, prof.ambience.cutoffHz)
          : prof.ambience.cutoffHz;
    filter.Q.value = weather === 'rain' ? 0.65 : prof.ambience.q;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.001, ctx.currentTime);
    gain.gain.linearRampToValueAtTime(
      (weather === 'rain' ? 0.11 : 0.075) * Math.max(0.25, intensity) * prof.ambience.gainMul,
      ctx.currentTime + 0.35
    );

    src.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);
    src.start();
    this.ambientSource = src;
    this.ambientFilter = filter;
    this.ambientGain = gain;
  }

  private spawnMusicPad(ctx: AudioContext, setId: ExtendedWorldSetId): void {
    if (!this.masterGain) return;
    const prof = getWorldSoundProfile(setId);

    const mGain = ctx.createGain();
    mGain.gain.setValueAtTime(0.001, ctx.currentTime);
    mGain.gain.linearRampToValueAtTime(0.038, ctx.currentTime + 0.55);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = prof.padCutoffHz;

    mGain.connect(lp);
    lp.connect(this.masterGain);

    const chord0 = prof.chords[0];
    this.musicOscs = chord0.map((f, idx) => {
      const osc = ctx.createOscillator();
      osc.type = idx % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.setValueAtTime(f, ctx.currentTime);
      osc.detune.value = (idx - 1.5) * 4.5;
      osc.connect(mGain);
      osc.start();
      return osc;
    });
    this.musicGain = mGain;
    this.musicFilter = lp;

    // AudioContext.currentTime lookahead scheduler for 4-chord walk + warm arpeggio bells
    let nextBeatTime = ctx.currentTime + 0.15;
    let beatIdx = 0;
    const beatDur = 0.62; // 4 beats = 2.48s per chord -> 9.92s full 4-chord cycle

    const scheduleAhead = () => {
      if (!this.running || !this.ctx || !this.musicGain) return;
      const curProf = getWorldSoundProfile(this.activeWorldSet);
      while (nextBeatTime < this.ctx.currentTime + 0.35) {
        const chordIdx = Math.floor(beatIdx / 4) % 4;
        const subBeat = beatIdx % 4;
        if (subBeat === 0 && this.musicOscs.length === 4) {
          const targetChord = curProf.chords[chordIdx];
          for (let v = 0; v < 4; v++) {
            this.musicOscs[v].frequency.setTargetAtTime(targetChord[v], nextBeatTime, 0.22);
          }
        }
        // Soft delicate bell arpeggio on beats 0 & 2
        if (subBeat === 0 || subBeat === 2) {
          const arpNote = curProf.arpeggioHz[(chordIdx + (subBeat >> 1)) % 4];
          const bell = this.ctx.createOscillator();
          const bg = this.ctx.createGain();
          bell.type = 'sine';
          bell.frequency.setValueAtTime(arpNote, nextBeatTime);
          bg.gain.setValueAtTime(0.0001, nextBeatTime);
          bg.gain.linearRampToValueAtTime(0.22, nextBeatTime + 0.03);
          bg.gain.exponentialRampToValueAtTime(0.0008, nextBeatTime + 0.85);
          bell.connect(bg);
          bg.connect(this.musicGain);
          disconnectOnEnded(bell, [bg]);
          bell.start(nextBeatTime);
          bell.stop(nextBeatTime + 0.9);
        }
        nextBeatTime += beatDur;
        beatIdx++;
      }
    };

    scheduleAhead();
    if (typeof window !== 'undefined') {
      this.musicTimer = window.setInterval(scheduleAhead, 120);
    }
  }

  /** Auto-ducks cinema music & ambience by -9.5 dB (0.335x) whenever character dialogue plays */
  public setDialogueDucking(speaking: boolean): void {
    if (!this.ctx) return;
    if (this.musicGain) {
      const target = speaking ? 0.038 * DIALOGUE_DUCK_FLOOR : 0.038;
      this.musicGain.gain.setTargetAtTime(target, this.ctx.currentTime, 0.12);
    }
    if (this.ambientGain) {
      const prof = getWorldSoundProfile(this.activeWorldSet);
      const baseAmb =
        (this.ambientWeather === 'rain' ? 0.11 : 0.075) * prof.ambience.gainMul;
      const targetAmb = speaking ? baseAmb * DIALOGUE_DUCK_FLOOR : baseAmb;
      this.ambientGain.gain.setTargetAtTime(targetAmb, this.ctx.currentTime, 0.12);
    }
  }

  /** Exact-frame Foot-Contact Foley sound adapted to all 6 worlds with ±14% pitch & cutoff randomization! */
  public triggerFootstep(setId: ExtendedWorldSetId, energy = 0.8): void {
    if (!this.running) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    const now = ctx.currentTime;
    const prof = getWorldSoundProfile(setId).footstep;

    // ±14% organic per-step pitch & filter cutoff randomization
    const pitchJitter = 1 + (Math.random() * 2 - 1) * 0.14;
    const cutoffJitter = 1 + (Math.random() * 2 - 1) * 0.14;

    const dur = prof.durSec;
    const variant = Math.floor(Math.random() * 4);
    const buf = getOrCreateCachedAudioBuffer(ctx, `foot:${setId}:${variant}`, (sr) => {
      const len = Math.max(32, Math.floor(sr * dur));
      const d = new Float32Array(len);
      let seed = (0x9e3779b9 ^ (variant * 0x85ebca6b)) >>> 0;
      for (let i = 0; i < len; i++) {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        const white = ((seed >>> 0) / 4294967295) * 2 - 1;
        d[i] = white * Math.exp((-i / len) * prof.decay);
      }
      return d;
    });

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = pitchJitter;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(prof.bpFreqHz * cutoffJitter, now);
    bp.Q.value = prof.bpQ;

    const clampedEnergy = Math.max(0.3, Math.min(1.2, energy));
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.095 * clampedEnergy, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + dur);

    src.connect(bp);
    bp.connect(g);
    g.connect(this.masterGain);
    disconnectOnEnded(src, [bp, g]);
    src.start(now);

    // Surface-tuned low heel thud
    const thud = ctx.createOscillator();
    const tg = ctx.createGain();
    thud.type = 'sine';
    thud.frequency.setValueAtTime(prof.thudStartHz * pitchJitter, now);
    thud.frequency.exponentialRampToValueAtTime(Math.max(28, prof.thudEndHz * pitchJitter), now + 0.048);
    tg.gain.setValueAtTime(0.068 * clampedEnergy, now);
    tg.gain.exponentialRampToValueAtTime(0.001, now + 0.052);
    thud.connect(tg);
    tg.connect(this.masterGain);
    disconnectOnEnded(thud, [tg]);
    thud.start(now);
    thud.stop(now + 0.056);
  }

  /** Rolling dramatic thunder rumble triggered after lightning flash */
  public triggerThunder(): void {
    if (!this.running) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    const now = ctx.currentTime;
    const dur = 1.65;
    const buf = getOrCreateCachedAudioBuffer(ctx, 'thunder', (sr) => {
      const len = Math.floor(sr * dur);
      const d = new Float32Array(len);
      let lp = 0;
      let seed = 0xc2b2ae35;
      for (let i = 0; i < len; i++) {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        const n = ((seed >>> 0) / 4294967295) * 2 - 1;
        const t = i / len;
        const crack = Math.exp(-t * 12) * 0.8;
        const rumble = Math.sin(t * Math.PI) * Math.exp(-t * 1.9);
        lp = lp * 0.92 + n * 0.08;
        d[i] = lp * (crack + rumble) * 1.6;
      }
      return d;
    });

    const src = ctx.createBufferSource();
    src.buffer = buf;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(480, now);
    filter.frequency.exponentialRampToValueAtTime(110, now + dur);

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.28, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + dur);

    src.connect(filter);
    filter.connect(g);
    g.connect(this.masterGain);
    disconnectOnEnded(src, [filter, g]);
    src.start(now);
  }

  /** Subtle cloth swoosh / camera transition accent */
  public triggerWhoosh(): void {
    if (!this.running) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    const now = ctx.currentTime;
    const dur = 0.16;
    const buf = getOrCreateCachedAudioBuffer(ctx, 'whoosh', (sr) => {
      const len = Math.floor(sr * dur);
      const d = new Float32Array(len);
      let seed = 0x27d4eb2f;
      for (let i = 0; i < len; i++) {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        const n = ((seed >>> 0) / 4294967295) * 2 - 1;
        d[i] = n * Math.sin((i / len) * Math.PI);
      }
      return d;
    });
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(420, now);
    bp.frequency.exponentialRampToValueAtTime(1350, now + dur);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.07, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + dur);
    src.connect(bp);
    bp.connect(g);
    g.connect(this.masterGain);
    disconnectOnEnded(src, [bp, g]);
    src.start(now);
  }

  /** Plays a recorded, synthesized, or uploaded character voice track cleanly through masterGain */
  public async playVoiceBlob(key: string, blob: Blob, offsetSec = 0): Promise<void> {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    this.stopVoice();
    this.activeVoiceKey = key;

    let decoded = this.voiceCache.get(key);
    if (!decoded) {
      try {
        const arr = await blob.arrayBuffer();
        decoded = await ctx.decodeAudioData(arr.slice(0));
        this.voiceCache.set(key, decoded);
      } catch {
        return;
      }
    }
    if (this.activeVoiceKey !== key || offsetSec >= decoded.duration - 0.04) return;

    const src = ctx.createBufferSource();
    src.buffer = decoded;
    const vg = ctx.createGain();
    vg.gain.value = 1.0;
    src.connect(vg);
    vg.connect(this.masterGain);
    src.onended = () => {
      if (this.voiceSource === src) {
        this.stopVoice();
      } else {
        try {
          src.disconnect();
          vg.disconnect();
        } catch {
          // ignore
        }
      }
    };
    src.start(ctx.currentTime, Math.max(0, offsetSec));
    this.voiceSource = src;
    this.voiceGain = vg;
  }

  public stopVoice(): void {
    this.activeVoiceKey = null;
    if (this.voiceSource) {
      const vs = this.voiceSource;
      this.voiceSource = null;
      vs.onended = null;
      try {
        vs.stop();
      } catch {
        // ignore
      }
      try {
        vs.disconnect();
      } catch {
        // ignore
      }
    }
    if (this.voiceGain) {
      try {
        this.voiceGain.disconnect();
      } catch {
        // ignore
      }
      this.voiceGain = null;
    }
  }

  public stop(): void {
    this.running = false;
    this.stopVoice();
    this.stopAmbientOnly();
    if (this.musicTimer !== null && typeof window !== 'undefined') {
      window.clearInterval(this.musicTimer);
      this.musicTimer = null;
    }
    for (const osc of this.musicOscs) {
      try {
        osc.stop();
      } catch {
        // ignore
      }
      osc.disconnect();
    }
    this.musicOscs = [];
    if (this.musicGain) {
      this.musicGain.disconnect();
      this.musicGain = null;
    }
    if (this.musicFilter) {
      this.musicFilter.disconnect();
      this.musicFilter = null;
    }
    this.ambientWeather = 'none';
  }

  public dispose(): void {
    this.stop();
    this.voiceCache.clear();
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
      this.masterGain = null;
    }
  }
}

// ============================================================================
// DETERMINISTIC SAMPLE-ACCURATE OFFLINE SOUNDSTAGE MIXER FOR MP4 EXPORT
// ============================================================================

export interface RenderFilmSoundtrackOfflineOptions {
  graph: FilmProjectGraph;
  totalDuration?: number;
  sampleRate?: number;
  audioMixMode?: FilmAudioMixMode;
  includeMusic?: boolean;
  loadVoiceBlob?: (blobKey: string) => Promise<Blob | null>;
}

export interface SoundtrackRenderMetadata {
  integratedLufs: number;
  truePeakDbTp: number;
  dialogueDuckDb: number;
  vocalPresenceNotchHz: [number, number];
  scoreBpm?: number;
  scoreKeyRootHz?: number;
  scoreStemsUsed?: readonly ScoreStemId[];
  mixMode: FilmAudioMixMode;
}

export interface SoundtrackRenderResult extends AudioBuffer {
  integratedLufs?: number;
  truePeakDbTp?: number;
  soundtrackMetadata?: SoundtrackRenderMetadata;
}

/**
 * Sample-accurate offline stereo soundstage renderer (`48 kHz` default):
 * Mixes all shots' dialogue voices, exact `evaluateCharacterPose25D` `footContact` surface footsteps
 * (with ±14% pitch/cutoff variation), transition whooshes, lightning thunder rolls, 8s seamless
 * weather ambience, `-9.5 dB` (`0.335x`) dialogue auto-ducking, `1.5–2.8 kHz` vocal presence notch,
 * 5-stem adaptive `scoreEngine` bed, and `-16 LUFS` / `-1.5 dBTP` mastering into a single stereo
 * `AudioBuffer` for WebCodecs H.264 MP4 encoding!
 */
export async function renderFilmSoundtrackOffline(
  opts: RenderFilmSoundtrackOfflineOptions
): Promise<SoundtrackRenderResult | null> {
  const mixMode: FilmAudioMixMode = opts.audioMixMode ?? 'full';
  if (mixMode === 'muted') return null;

  const { graph } = opts;
  const sr = Math.max(
    16_000,
    Math.round(
      typeof opts.sampleRate === 'number' && Number.isFinite(opts.sampleRate)
        ? opts.sampleRate
        : 48_000
    )
  );
  const computedDur = graph.shots.reduce((s, sh) => s + Math.max(0.5, sh.durationSec), 0);
  const totalSec = Math.max(
    0.5,
    typeof opts.totalDuration === 'number' && Number.isFinite(opts.totalDuration)
      ? opts.totalDuration
      : computedDur
  );
  const totalFrames = Math.max(1, Math.ceil(totalSec * sr));

  const left = new Float32Array(totalFrames);
  const right = new Float32Array(totalFrames);
  const speakingGate = new Uint8Array(totalFrames); // 1 whenever character voice/dialogue is active

  const voiceLoader = opts.loadVoiceBlob ?? loadBlob;
  const worldProf = getWorldSoundProfile(graph.world.setId);

  // Deterministic PRNG for repeatable offline foley rendering
  let seed = 0x9e3779b9;
  const nextRand = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return ((seed >>> 0) / 4294967295) * 2 - 1;
  };

  // Helper: 2-pole resonator step for crisp surface bandpass footsteps & whooshes
  const synthesizeFootstepAt = (startSample: number, panX: number, stepIdx: number) => {
    const fp = worldProf.footstep;
    const jitterA = (((stepIdx * 73 + 19) % 29) / 14 - 1) * 0.14; // deterministic ±14%
    const jitterB = (((stepIdx * 41 + 7) % 23) / 11 - 1) * 0.14;
    const pitchMul = 1 + jitterA;
    const cutoffHz = fp.bpFreqHz * (1 + jitterB);

    const len = Math.floor((fp.durSec / pitchMul) * sr);
    const r = Math.exp((-Math.PI * (cutoffHz / Math.max(0.5, fp.bpQ))) / sr);
    const bCoef = 2 * r * Math.cos((2 * Math.PI * Math.min(sr * 0.45, cutoffHz)) / sr);
    const cCoef = -(r * r);
    const aCoef = (1 - r) * 0.65;

    let y1 = 0,
      y2 = 0;
    let thudPhase = 0;
    const pan = Math.max(-0.65, Math.min(0.65, (panX - 0.5) * 1.1));
    const gainL = Math.cos(((pan + 1) * Math.PI) / 4) * 1.35;
    const gainR = Math.sin(((pan + 1) * Math.PI) / 4) * 1.35;

    for (let k = 0; k < len && startSample + k < totalFrames; k++) {
      const u = k / len;
      const env = Math.exp(-u * fp.decay);
      const x = nextRand() * env;
      const bpOut = aCoef * x + bCoef * y1 + cCoef * y2;
      y2 = y1;
      y1 = bpOut;

      const tSec = k / sr;
      let thud = 0;
      if (tSec < 0.052) {
        const curHz =
          fp.thudStartHz * pitchMul * (fp.thudEndHz / fp.thudStartHz) ** (tSec / 0.052);
        thudPhase += (2 * Math.PI * curHz) / sr;
        thud = Math.sin(thudPhase) * Math.exp(-tSec * 58) * 0.085;
      }

      const sig = bpOut * 0.16 + thud;
      left[startSample + k] += sig * gainL;
      right[startSample + k] += sig * gainR;
    }
  };

  const synthesizeWhooshAt = (startSample: number) => {
    const dur = 0.16;
    const len = Math.floor(dur * sr);
    let y1 = 0,
      y2 = 0;
    for (let k = 0; k < len && startSample + k < totalFrames; k++) {
      const u = k / len;
      const freq = 420 * (1350 / 420) ** u;
      const r = Math.exp((-Math.PI * 520) / sr);
      const bCoef = 2 * r * Math.cos((2 * Math.PI * freq) / sr);
      const cCoef = -(r * r);
      const aCoef = (1 - r) * 0.5;
      const env = Math.sin(u * Math.PI) * 0.09;
      const x = nextRand() * env;
      const y = aCoef * x + bCoef * y1 + cCoef * y2;
      y2 = y1;
      y1 = y;
      left[startSample + k] += y * 0.95;
      right[startSample + k] += y * 1.05;
    }
  };

  const synthesizeThunderAt = (startSample: number) => {
    const dur = 1.65;
    const len = Math.floor(dur * sr);
    let lpL = 0,
      lpR = 0;
    for (let k = 0; k < len && startSample + k < totalFrames; k++) {
      const u = k / len;
      const crack = Math.exp(-u * 12) * 0.85;
      const rumble = Math.sin(u * Math.PI) * Math.exp(-u * 1.9);
      lpL = lpL * 0.93 + nextRand() * 0.07;
      lpR = lpR * 0.925 + nextRand() * 0.075;
      const env = (crack + rumble) * 0.34;
      left[startSample + k] += lpL * env;
      right[startSample + k] += lpR * env;
    }
  };

  // 1. Walk shots: mix decoded dialogue voices, footsteps on exact footContact, whooshes & thunder!
  let shotOffsetSec = 0;
  let footstepCounter = 0;

  for (let sIdx = 0; sIdx < graph.shots.length; sIdx++) {
    const sh = graph.shots[sIdx];
    const shDur = Math.max(0.5, sh.durationSec);
    const shotStartSample = Math.floor(shotOffsetSec * sr);

    if (sIdx > 0) {
      synthesizeWhooshAt(Math.max(0, shotStartSample - Math.floor(0.04 * sr)));
    }

    if (typeof sh.lightningAtSec === 'number' && sh.lightningAtSec >= 0) {
      const thSample = Math.floor((shotOffsetSec + sh.lightningAtSec + 0.08) * sr);
      if (thSample < totalFrames) synthesizeThunderAt(thSample);
    }

    // Decode & mix shot dialogue voice blob if present
    let mixedRealVoice = false;
    if (sh.voiceTrack?.audioBlobKey) {
      try {
        const vb = await voiceLoader(sh.voiceTrack.audioBlobKey);
        if (vb) {
          const decoded = await decodeAudioBlobToMonoPCM(vb);
          const maxOutSamples = Math.min(
            Math.floor(shDur * sr),
            totalFrames - shotStartSample
          );
          const ratio = decoded.sampleRate / sr;
          for (let i = 0; i < maxOutSamples; i++) {
            const sp = i * ratio;
            const i0 = Math.floor(sp);
            if (i0 >= decoded.pcm.length) break;
            const i1 = Math.min(decoded.pcm.length - 1, i0 + 1);
            const frac = sp - i0;
            const v = decoded.pcm[i0] * (1 - frac) + decoded.pcm[i1] * frac;
            left[shotStartSample + i] += v * 0.92;
            right[shotStartSample + i] += v * 0.92;
            if (Math.abs(v) > 0.025) {
              speakingGate[shotStartSample + i] = 1;
            }
          }
          mixedRealVoice = true;
        }
      } catch {
        mixedRealVoice = false;
      }
    }

    // Sample exact pose trajectory at 48 Hz to capture every footContact & text-dialogue ducking window
    const poseHz = 48;
    const poseSteps = Math.max(4, Math.ceil(shDur * poseHz));
    let wasFootContact = false;
    for (let p = 0; p < poseSteps; p++) {
      const localSec = (p / poseHz);
      if (localSec >= shDur) break;
      const pose = evaluateCharacterPose25D(sh, localSec, graph.world.horizonY);
      const globalSample = Math.min(totalFrames - 1, Math.floor((shotOffsetSec + localSec) * sr));

      if (pose.footContact && !wasFootContact) {
        synthesizeFootstepAt(globalSample, pose.groundX, footstepCounter++);
      }
      wasFootContact = pose.footContact;

      if (!mixedRealVoice && sh.dialogue.trim().length > 0 && pose.mouthOpen > 0.08) {
        const span = Math.ceil(sr / poseHz);
        for (let k = 0; k < span && globalSample + k < totalFrames; k++) {
          speakingGate[globalSample + k] = 1;
        }
      }
    }

    shotOffsetSec += shDur;
  }

  // 2. Smooth `-9.5 dB` (0.334965x) dialogue ducking envelope (80ms attack, 180ms release)
  const duckEnv = new Float32Array(totalFrames);
  let curDuck = 1.0;
  const attackAlpha = 1 - Math.exp(-1 / (0.08 * sr));
  const releaseAlpha = 1 - Math.exp(-1 / (0.18 * sr));
  const duckFloor = DIALOGUE_DUCK_FLOOR;
  for (let i = 0; i < totalFrames; i++) {
    const target = speakingGate[i] ? duckFloor : 1.0;
    const alpha = target < curDuck ? attackAlpha : releaseAlpha;
    curDuck += (target - curDuck) * alpha;
    duckEnv[i] = curDuck;
  }

  // 3. Mix 8s seamless weather ambience + 5-stem adaptive scoreEngine bed with vocal presence notch
  const musicAmbL = new Float32Array(totalFrames);
  const musicAmbR = new Float32Array(totalFrames);
  let scoreBpm: number | undefined;
  let scoreKeyRootHz: number | undefined;
  let scoreStemsUsed: readonly ScoreStemId[] | undefined;

  if (mixMode === 'full' && graph.world.weather !== 'none' && graph.world.weatherIntensity > 0.05) {
    const ambLoop = buildSeamlessAmbienceMonoPCM(sr, graph.world.weather);
    const baseAmbGain =
      (graph.world.weather === 'rain' ? 0.095 : 0.065) *
      Math.max(0.25, graph.world.weatherIntensity) *
      worldProf.ambience.gainMul;
    const loopLen = ambLoop.length;
    const stereoOffset = Math.floor(loopLen * 0.37);
    for (let i = 0; i < totalFrames; i++) {
      const duckAmb = duckEnv[i];
      musicAmbL[i] += ambLoop[i % loopLen] * baseAmbGain * duckAmb;
      musicAmbR[i] += ambLoop[(i + stereoOffset) % loopLen] * baseAmbGain * duckAmb;
    }
  }

  const wantMusic = opts.includeMusic ?? graph.musicBedEnabled;
  if (wantMusic && (mixMode === 'full' || mixMode === 'voice-only')) {
    const dominantEmotion: FilmEmotionId =
      graph.shots.find((sh) => sh.emotion && sh.emotion !== 'neutral')?.emotion ??
      graph.shots[0]?.emotion ??
      'neutral';
    const scoreProfile = resolveScoreMusicalProfile(graph.world.setId, dominantEmotion);
    const modeGains = resolveMixModeStemGains(mixMode);
    const combinedStemGains: Record<ScoreStemId, number> = {
      pad: scoreProfile.stemGains.pad * modeGains.pad,
      bass: scoreProfile.stemGains.bass * modeGains.bass,
      melody: scoreProfile.stemGains.melody * modeGains.melody,
      percussion: scoreProfile.stemGains.percussion * modeGains.percussion,
      accent: scoreProfile.stemGains.accent * modeGains.accent,
    };

    const scoreBuffers = synthesizeFiveStemScore({
      durationSec: totalSec,
      sampleRate: sr,
      worldSetId: graph.world.setId,
      emotion: dominantEmotion,
      stemGains: combinedStemGains,
      dialogueActiveMask: speakingGate,
      maskSampleRateHz: sr,
    });
    const scoreMix = mixScoreStems(scoreBuffers, combinedStemGains);
    scoreBpm = scoreBuffers.bpm;
    scoreKeyRootHz = scoreBuffers.keyRootHz;
    scoreStemsUsed = SCORE_STEM_IDS.filter((id) => combinedStemGains[id] > 0);

    const scoreMasterGain = mixMode === 'voice-only' ? 0.16 : 0.28;
    const scoreLen = Math.min(totalFrames, scoreMix.length);
    for (let i = 0; i < scoreLen; i++) {
      const duck = duckEnv[i];
      const sL = scoreMix[i] * scoreMasterGain * duck;
      const sR = scoreMix[i > 0 ? i - 1 : 0] * scoreMasterGain * duck;
      musicAmbL[i] += sL;
      musicAmbR[i] += sR;
    }
  }

  // Apply 1.5–2.8 kHz vocal presence notch to music + ambience during active dialogue
  const notchedMusicAmbL = applyVocalPresenceNotch(musicAmbL, sr, speakingGate, sr);
  const notchedMusicAmbR = applyVocalPresenceNotch(musicAmbR, sr, speakingGate, sr);
  for (let i = 0; i < totalFrames; i++) {
    left[i] += notchedMusicAmbL[i];
    right[i] += notchedMusicAmbR[i];
  }

  // 4. Stereo-linked -16 LUFS loudness normalization & -1.5 dBTP true-peak limiting
  const currentLufs = measureIntegratedLufsStereo(left, right, sr);
  if (Number.isFinite(currentLufs) && currentLufs > -70) {
    const gainDb = Math.max(-36, Math.min(36, TARGET_INTEGRATED_LUFS - currentLufs));
    const lufsGain = Math.pow(10, gainDb / 20);
    if (lufsGain !== 1.0 && Number.isFinite(lufsGain)) {
      for (let i = 0; i < totalFrames; i++) {
        left[i] *= lufsGain;
        right[i] *= lufsGain;
      }
    }
  }

  const { left: finalLeft, right: finalRight } = applyTruePeakLimiterStereo(
    left,
    right,
    TRUE_PEAK_CEILING_DBTP
  );

  let maxPeak = 0;
  for (let i = 0; i < totalFrames; i++) {
    const pL = Math.abs(finalLeft[i]);
    const pR = Math.abs(finalRight[i]);
    if (pL > maxPeak) maxPeak = pL;
    if (pR > maxPeak) maxPeak = pR;
  }
  const integratedLufs = measureIntegratedLufsStereo(finalLeft, finalRight, sr);
  const truePeakDbTp = maxPeak > 1e-12 ? 20 * Math.log10(maxPeak) : -Infinity;
  const soundtrackMetadata: SoundtrackRenderMetadata = {
    integratedLufs,
    truePeakDbTp,
    dialogueDuckDb: DIALOGUE_DUCK_DB,
    vocalPresenceNotchHz: [VOCAL_PRESENCE_NOTCH_LOW_HZ, VOCAL_PRESENCE_NOTCH_HIGH_HZ],
    scoreBpm,
    scoreKeyRootHz,
    scoreStemsUsed,
    mixMode,
  };

  const attachMetadata = (buf: SoundtrackRenderResult): SoundtrackRenderResult => {
    buf.integratedLufs = integratedLufs;
    buf.truePeakDbTp = truePeakDbTp;
    buf.soundtrackMetadata = soundtrackMetadata;
    return buf;
  };

  const OfflineAC =
    typeof OfflineAudioContext !== 'undefined'
      ? OfflineAudioContext
      : typeof window !== 'undefined'
        ? (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
            .webkitOfflineAudioContext
        : undefined;

  if (OfflineAC) {
    try {
      const octx = new OfflineAC(2, totalFrames, sr);
      const buf = octx.createBuffer(2, totalFrames, sr) as SoundtrackRenderResult;
      buf.getChannelData(0).set(finalLeft);
      buf.getChannelData(1).set(finalRight);
      return attachMetadata(buf);
    } catch {
      // Fall back to PcmBufferLike in headless environments
    }
  }

  const synthetic: PcmBufferLike = {
    sampleRate: sr,
    length: totalFrames,
    duration: totalFrames / sr,
    numberOfChannels: 2,
    getChannelData: (ch: number) => (ch === 0 ? finalLeft : finalRight),
  };
  return attachMetadata(synthetic as unknown as SoundtrackRenderResult);
}

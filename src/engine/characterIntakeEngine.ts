import {
  analyzeCanvasAnatomy,
  analyzeDrawingAnatomyFromPixels,
  defaultDrawingAnatomy,
  type DrawingAnatomy,
} from './cartoonMotionEngine';
import {
  bumpCanvasRevision,
  getCanvasRevision,
} from './renderParitySpec';
import {
  DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
  DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
  MediaIntakeError,
  decodeValidatedImageToCanvas,
  releaseCanvasMemory,
  sniffAndValidateImageHeader,
  type DecodeValidatedImageOptions,
  type ValidatedImageHeader,
} from './mediaIntakeGate';
import { scopeEpochGuard } from './scopeEpochGuard';
import {
  buildRiggedCharacterPack,
  buildRiggedCharacterPackAsync,
  type BuildRigPackOptions,
  type CharacterArchetype,
  type RiggedCharacterPack,
} from './skeletonSkinEngine';

/**
 * KÂĞIT Studio V4 5-Stage Automatic Character Extraction, Blue-Pencil Safe Keying & 0ms Sync Intake
 * -------------------------------------------------------------------------------------------------
 *  Stage 1: Local Paper Illumination Ceiling Map (flattens phone/hand/desk-lamp shadows!)
 *  Stage 2: Illumination-Normalized Exterior BFS Paper Removal + Local `paperMap` Blue Sketch Pencil Guard
 *  Stage 3: 8-Connected Primary Subject Isolation (strips corner signatures, dates & binder rings!)
 *  Stage 4: Geometric Closed Body-Pocket Cleaner
 *  Stage 5: Monochrome Ink S-Curve Enhancement + Ground-Locked Tight Crop + <2ms Direct Anatomy/Archetype
 *           Estimation (`0` synchronous rig builds on the UI thread!) + Revision-Safe Async Rig Cache.
 */

export interface ForegroundCropBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  cropX: number;
  cropY: number;
  cropW: number;
  cropH: number;
  empty: boolean;
}

export interface LocalPaperMap {
  gw: number;
  gh: number;
  w: number;
  h: number;
  values: Float32Array;
  borderMedianLum: number;
  borderP10Lum: number;
  borderSat: number;
}

export interface PreparedCharacterResult {
  canvas: HTMLCanvasElement;
  width: number;
  height: number;
  anatomy: DrawingAnatomy;
  archetype: CharacterArchetype;
  strippedPaper: boolean;
  isolatedPrimary: boolean;
  cleanedPockets: number;
  boostedPencil: boolean;
  cropped: boolean;
  empty: boolean;
}

export interface PrepareCharacterOptions {
  maxDim?: number;
  stripPaper?: boolean;
  isolateSubject?: boolean;
  cleanPockets?: boolean;
  enhanceInk?: boolean;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 255;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) * 0.5;
}

function percentileOf(values: number[], p: number): number {
  if (values.length === 0) return 255;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p)));
  return sorted[idx];
}

const SRGB_LINEAR_LUT = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255;
    lut[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

function labF(t: number): number {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}

function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const rl = SRGB_LINEAR_LUT[Math.max(0, Math.min(255, Math.round(r)))];
  const gl = SRGB_LINEAR_LUT[Math.max(0, Math.min(255, Math.round(g)))];
  const bl = SRGB_LINEAR_LUT[Math.max(0, Math.min(255, Math.round(b)))];
  const x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
  const y = (0.2126729 * rl + 0.7151522 * gl + 0.072175 * bl) / 1.0;
  const z = (0.0193339 * rl + 0.119192 * gl + 0.9503041 * bl) / 1.08883;
  const fx = labF(x);
  const fy = labF(y);
  const fz = labF(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function evaluatePeriodicLineLattice(
  anchorMask: Uint8Array,
  len: number,
  minLines: number
): { isPeriodic: boolean; centers: number[]; medianGap: number; coherence: number } {
  const centers: number[] = [];
  let i = 0;
  while (i < len) {
    if (!anchorMask[i]) {
      i++;
      continue;
    }
    let j = i;
    while (j + 1 < len && (anchorMask[j + 1] || (j + 2 < len && anchorMask[j + 2]))) {
      j++;
    }
    let sum = 0;
    let cnt = 0;
    for (let k = i; k <= j; k++) {
      if (anchorMask[k]) {
        sum += k;
        cnt++;
      }
    }
    if (cnt > 0) centers.push(sum / cnt);
    i = j + 1;
  }
  if (centers.length < minLines) {
    return { isPeriodic: false, centers, medianGap: 0, coherence: 0 };
  }
  const gaps: number[] = [];
  for (let k = 1; k < centers.length; k++) {
    gaps.push(centers[k] - centers[k - 1]);
  }
  if (gaps.length < minLines - 1) {
    return { isPeriodic: false, centers, medianGap: 0, coherence: 0 };
  }
  const sortedGaps = [...gaps].sort((a, b) => a - b);
  let bestMedianGap = 0;
  let bestStepGaps: number[] = [];
  let bestMatchedSteps = -1;
  let bestCov = 1;
  let bestSingleStepCount = 0;

  for (let gi = 0; gi < sortedGaps.length; gi++) {
    const candGap = sortedGaps[gi];
    if (candGap < 6) continue;
    const stepGaps: number[] = [];
    let matchedSteps = 0;
    let singleStepCount = 0;
    for (const g of gaps) {
      const mult = Math.max(1, Math.round(g / candGap));
      if (mult <= 8 && Math.abs(g - mult * candGap) <= Math.max(2.5, candGap * 0.25)) {
        matchedSteps++;
        if (mult === 1) singleStepCount++;
        stepGaps.push(g / mult);
      } else {
        stepGaps.push(g);
      }
    }
    const mean = stepGaps.reduce((s, v) => s + v, 0) / stepGaps.length;
    let varSum = 0;
    for (const v of stepGaps) {
      const d = v - mean;
      varSum += d * d;
    }
    const cov = mean > 0 ? Math.sqrt(varSum / stepGaps.length) / mean : 1;
    if (
      matchedSteps > bestMatchedSteps ||
      (matchedSteps === bestMatchedSteps && cov < bestCov)
    ) {
      bestMatchedSteps = matchedSteps;
      bestCov = cov;
      bestStepGaps = stepGaps;
      bestMedianGap = candGap;
      bestSingleStepCount = singleStepCount;
    }
  }

  if (bestMedianGap < 6 || bestStepGaps.length === 0) {
    return { isPeriodic: false, centers, medianGap: 0, coherence: 0 };
  }
  const minSingleSteps = gaps.length >= 3 ? 2 : 1;
  const matchRatio = bestMatchedSteps / gaps.length;
  const coherence = Math.max(0, Math.min(1, (1 - bestCov) * 0.6 + matchRatio * 0.4));
  const isPeriodic =
    bestSingleStepCount >= minSingleSteps &&
    coherence >= 0.60 &&
    bestCov <= 0.35 &&
    matchRatio >= 0.65;
  return { isPeriodic, centers, medianGap: bestMedianGap, coherence };
}

// ============================================================================
// STAGE 1: LOCAL PAPER ILLUMINATION CEILING MAP (<1.5ms)
// ============================================================================

export function computeLocalPaperCeilingMap(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  borderMedianLum = 225,
  borderP10Lum = 175,
  borderSat = 8
): LocalPaperMap {
  const maxGrid = 56;
  const scale = Math.min(1, maxGrid / Math.max(1, w, h));
  const gw = Math.max(12, Math.round(w * scale));
  const gh = Math.max(12, Math.round(h * scale));
  const grid = new Float32Array(gw * gh);

  const maxPaperSat = Math.min(68, borderSat + 38);
  for (let gy = 0; gy < gh; gy++) {
    const y0 = Math.floor((gy * h) / gh);
    const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * h) / gh));
    const yStep = y1 - y0 > 4 ? 2 : 1;
    for (let gx = 0; gx < gw; gx++) {
      const x0 = Math.floor((gx * w) / gw);
      const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * w) / gw));
      const xStep = x1 - x0 > 4 ? 2 : 1;
      let bestNeutralLum = 0;
      let bestAnyLum = 0;
      for (let y = y0; y < y1; y += yStep) {
        const row = y * w;
        for (let x = x0; x < x1; x += xStep) {
          const o = (row + x) * 4;
          if (data[o + 3] < 48) continue;
          const r = data[o];
          const g = data[o + 1];
          const b = data[o + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
          const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
          const sat = mx - mn;
          if (lum > bestAnyLum) bestAnyLum = lum;
          if (sat <= maxPaperSat && b - r < 14 && lum > bestNeutralLum) {
            bestNeutralLum = lum;
          }
        }
      }
      grid[gy * gw + gx] = bestNeutralLum > 0 ? bestNeutralLum : bestAnyLum;
    }
  }

  const dilRad = Math.max(3, Math.min(14, Math.round(Math.max(gw, gh) * 0.12)));
  const hMax = new Float32Array(gw * gh);
  const vMax = new Float32Array(gw * gh);

  for (let y = 0; y < gh; y++) {
    const row = y * gw;
    for (let x = 0; x < gw; x++) {
      const x0 = Math.max(0, x - dilRad);
      const x1 = Math.min(gw - 1, x + dilRad);
      let mx = 0;
      for (let sx = x0; sx <= x1; sx++) {
        const v = grid[row + sx];
        if (v > mx) mx = v;
      }
      hMax[row + x] = mx;
    }
  }

  for (let y = 0; y < gh; y++) {
    const y0 = Math.max(0, y - dilRad);
    const y1 = Math.min(gh - 1, y + dilRad);
    for (let x = 0; x < gw; x++) {
      let mx = 0;
      for (let sy = y0; sy <= y1; sy++) {
        const v = hMax[sy * gw + x];
        if (v > mx) mx = v;
      }
      vMax[y * gw + x] = mx;
    }
  }

  const blurRad = Math.max(2, Math.round(dilRad * 0.55));
  let cur = vMax;
  let tmp = hMax;
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < gh; y++) {
      const row = y * gw;
      for (let x = 0; x < gw; x++) {
        const x0 = Math.max(0, x - blurRad);
        const x1 = Math.min(gw - 1, x + blurRad);
        let sum = 0;
        for (let sx = x0; sx <= x1; sx++) sum += cur[row + sx];
        tmp[row + x] = sum / (x1 - x0 + 1);
      }
    }
    for (let y = 0; y < gh; y++) {
      const y0 = Math.max(0, y - blurRad);
      const y1 = Math.min(gh - 1, y + blurRad);
      for (let x = 0; x < gw; x++) {
        let sum = 0;
        for (let sy = y0; sy <= y1; sy++) sum += tmp[sy * gw + x];
        cur[y * gw + x] = sum / (y1 - y0 + 1);
      }
    }
  }

  const minSafeFloor = Math.max(124, Math.min(borderP10Lum * 0.88, borderMedianLum * 0.72));
  for (let i = 0; i < cur.length; i++) {
    if (cur[i] < minSafeFloor) cur[i] = minSafeFloor;
  }

  return {
    gw,
    gh,
    w,
    h,
    values: cur,
    borderMedianLum,
    borderP10Lum,
    borderSat,
  };
}

/** Bilinear sample of the local paper illumination ceiling at pixel `(x, y)` */
export function sampleLocalPaperCeiling(map: LocalPaperMap, x: number, y: number): number {
  const fx = (x / Math.max(1, map.w - 1)) * (map.gw - 1);
  const fy = (y / Math.max(1, map.h - 1)) * (map.gh - 1);
  const x0 = Math.max(0, Math.min(map.gw - 1, Math.floor(fx)));
  const y0 = Math.max(0, Math.min(map.gh - 1, Math.floor(fy)));
  const x1 = Math.min(map.gw - 1, x0 + 1);
  const y1 = Math.min(map.gh - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const v00 = map.values[y0 * map.gw + x0];
  const v10 = map.values[y0 * map.gw + x1];
  const v01 = map.values[y1 * map.gw + x0];
  const v11 = map.values[y1 * map.gw + x1];
  const top = v00 + (v10 - v00) * tx;
  const bot = v01 + (v11 - v01) * tx;
  return top + (bot - top) * ty;
}

// ============================================================================
// STAGE 2: ILLUMINATION-NORMALIZED EXTERIOR BFS PAPER REMOVER + BLUE PENCIL GUARD
// ============================================================================

interface StripScratchPool {
  cap: number;
  lumArr: Float32Array;
  satArr: Uint8Array;
  visited: Uint8Array;
  refLum: Float32Array;
  queue: Int32Array;
  protectedBlueMask: Uint8Array;
  chromaPass: Uint8Array;
  inkBarrier: Uint8Array;
  dilH: Uint8Array;
  dilV: Uint8Array;
  erH: Uint8Array;
  closedBarrier: Uint8Array;
}
let _stripScratch: StripScratchPool | null = null;
function getStripScratch(N: number): StripScratchPool {
  if (!_stripScratch || _stripScratch.cap < N) {
    _stripScratch = {
      cap: N,
      lumArr: new Float32Array(N),
      satArr: new Uint8Array(N),
      visited: new Uint8Array(N),
      refLum: new Float32Array(N),
      queue: new Int32Array(N),
      protectedBlueMask: new Uint8Array(N),
      chromaPass: new Uint8Array(N),
      inkBarrier: new Uint8Array(N),
      dilH: new Uint8Array(N),
      dilV: new Uint8Array(N),
      erH: new Uint8Array(N),
      closedBarrier: new Uint8Array(N),
    };
  } else {
    _stripScratch.visited.fill(0, 0, N);
    _stripScratch.protectedBlueMask.fill(0, 0, N);
    _stripScratch.chromaPass.fill(0, 0, N);
    _stripScratch.inkBarrier.fill(0, 0, N);
  }
  return _stripScratch;
}

export function stripPaperBackgroundBfsRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  outPaperMap?: { map: LocalPaperMap | null }
): boolean {
  if (w < 6 || h < 6 || data.length < w * h * 4) return false;

  const samplesR: number[] = [];
  const samplesG: number[] = [];
  const samplesB: number[] = [];
  const samplesLum: number[] = [];
  let totalSamples = 0;
  let zeroAlphaSamples = 0;
  const steps = Math.min(16, Math.max(4, Math.min(w, h) - 2));
  const insetX = Math.min(2, Math.floor((w - 1) * 0.25));
  const insetY = Math.min(2, Math.floor((h - 1) * 0.25));

  const edgeHits = [0, 0, 0, 0];
  const sampleAt = (x: number, y: number, edgeIdx: number) => {
    const cx = Math.max(0, Math.min(w - 1, x));
    const cy = Math.max(0, Math.min(h - 1, y));
    const o = (cy * w + cx) * 4;
    totalSamples++;
    const a = data[o + 3];
    if (a === 0) zeroAlphaSamples++;
    if (a > 215) {
      const r = data[o];
      const g = data[o + 1];
      const b = data[o + 2];
      samplesR.push(r);
      samplesG.push(g);
      samplesB.push(b);
      samplesLum.push(0.299 * r + 0.587 * g + 0.114 * b);
      edgeHits[edgeIdx]++;
    }
  };

  for (let i = 0; i < steps; i++) {
    const t = steps === 1 ? 0.5 : i / (steps - 1);
    const sx = Math.round(insetX + t * (w - 1 - insetX * 2));
    const sy = Math.round(insetY + t * (h - 1 - insetY * 2));
    sampleAt(sx, insetY, 0);
    sampleAt(sx, h - 1 - insetY, 1);
    sampleAt(insetX, sy, 2);
    sampleAt(w - 1 - insetX, sy, 3);
  }

  if (samplesR.length < totalSamples * 0.65) {
    const minEdgeHits = Math.max(3, Math.ceil(steps * 0.25));
    let activeEdges = 0;
    for (let e = 0; e < 4; e++) {
      if (edgeHits[e] >= minEdgeHits) activeEdges++;
    }
    if (
      activeEdges < 3 ||
      zeroAlphaSamples > totalSamples * 0.75 ||
      samplesR.length < Math.max(16, Math.round(totalSamples * 0.25))
    ) {
      return false;
    }
    const cMedR = medianOf(samplesR);
    const cMedG = medianOf(samplesG);
    const cMedB = medianOf(samplesB);
    const cMedLum = 0.299 * cMedR + 0.587 * cMedG + 0.114 * cMedB;
    let sumSq = 0;
    let coherentCnt = 0;
    for (let i = 0; i < samplesR.length; i++) {
      const dl = samplesLum[i] - cMedLum;
      sumSq += dl * dl;
      const dist = Math.hypot(samplesR[i] - cMedR, samplesG[i] - cMedG, samplesB[i] - cMedB);
      if (Math.abs(dl) <= 32 && dist <= 48) coherentCnt++;
    }
    const lumStd = Math.sqrt(sumSq / samplesR.length);
    if (lumStd > 36 || coherentCnt < samplesR.length * 0.6) {
      return false;
    }
  }

  let bgR = medianOf(samplesR);
  let bgG = medianOf(samplesG);
  let bgB = medianOf(samplesB);
  let bgLum = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;
  let bgSat = Math.max(bgR, bgG, bgB) - Math.min(bgR, bgG, bgB);
  let borderP10Lum = percentileOf(samplesLum, 0.12);

  const N = w * h;
  const sc = getStripScratch(N);
  const lumArr = sc.lumArr;
  const satArr = sc.satArr;
  for (let i = 0; i < N; i++) {
    const o = i * 4;
    const r = data[o];
    const g = data[o + 1];
    const b = data[o + 2];
    lumArr[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    satArr[i] = mx - mn;
  }

  const isWarmTungstenPaper =
    bgLum >= 132 && bgSat <= 98 && bgR >= bgG - 6 && bgG >= bgB - 4;
  const isCoolDaylightPaper =
    bgLum >= 132 && bgSat <= 74 && bgB >= bgG - 6 && bgG >= bgR - 6;
  const isPlausiblePaperBorder =
    bgLum >= 122 && (bgSat <= 58 || isWarmTungstenPaper || isCoolDaylightPaper);

  let deskStripped: Uint8Array | null = null;
  let hadDeskFrame = false;
  if (!isPlausiblePaperBorder) {
    const sheetR: number[] = [];
    const sheetG: number[] = [];
    const sheetB: number[] = [];
    const sheetL: number[] = [];
    let probeTotal = 0;
    const gSteps = 16;
    for (let gy = 0; gy < gSteps; gy++) {
      const py = Math.round(h * (0.12 + (gy / (gSteps - 1)) * 0.76));
      for (let gx = 0; gx < gSteps; gx++) {
        const px = Math.round(w * (0.12 + (gx / (gSteps - 1)) * 0.76));
        const idx = py * w + px;
        if (data[idx * 4 + 3] < 200) continue;
        probeTotal++;
        if (lumArr[idx] >= 165 && satArr[idx] <= 46) {
          sheetR.push(data[idx * 4]);
          sheetG.push(data[idx * 4 + 1]);
          sheetB.push(data[idx * 4 + 2]);
          sheetL.push(lumArr[idx]);
        }
      }
    }
    if (probeTotal >= 32 && sheetL.length >= probeTotal * 0.26) {
      const ds = new Uint8Array(N);
      deskStripped = ds;
      const dq = new Int32Array(N);
      let dqh = 0;
      let dqt = 0;
      const [bgLabL, bgLabA, bgLabB] = rgbToLab(bgR, bgG, bgB);
      const isDeskPx = (idx: number): boolean => {
        if (data[idx * 4 + 3] < 24) return true;
        if (lumArr[idx] >= 156 && satArr[idx] <= 48) return false;
        const o = idx * 4;
        const [l, a, b] = rgbToLab(data[o], data[o + 1], data[o + 2]);
        const dL = l - bgLabL;
        const chromaDist = Math.hypot(a - bgLabA, b - bgLabB);
        const deltaE = Math.hypot(dL, chromaDist);
        return deltaE <= 26 || (Math.abs(dL) <= 38 && chromaDist <= 18);
      };
      const seedDesk = (x: number, y: number) => {
        const idx = y * w + x;
        if (!ds[idx] && isDeskPx(idx)) {
          ds[idx] = 1;
          dq[dqt++] = idx;
        }
      };
      for (let x = 0; x < w; x++) {
        seedDesk(x, 0);
        seedDesk(x, h - 1);
      }
      for (let y = 1; y < h - 1; y++) {
        seedDesk(0, y);
        seedDesk(w - 1, y);
      }
      while (dqh < dqt) {
        const cur = dq[dqh++];
        const cx = cur % w;
        const cy = (cur - cx) / w;
        if (cx > 0 && !ds[cur - 1] && isDeskPx(cur - 1)) { ds[cur - 1] = 1; dq[dqt++] = cur - 1; }
        if (cx + 1 < w && !ds[cur + 1] && isDeskPx(cur + 1)) { ds[cur + 1] = 1; dq[dqt++] = cur + 1; }
        if (cy > 0 && !ds[cur - w] && isDeskPx(cur - w)) { ds[cur - w] = 1; dq[dqt++] = cur - w; }
        if (cy + 1 < h && !ds[cur + w] && isDeskPx(cur + w)) { ds[cur + w] = 1; dq[dqt++] = cur + w; }
      }
      if (dqt >= N * 0.04) {
        hadDeskFrame = true;
        for (let i = 0; i < N; i++) {
          if (ds[i]) {
            const o = i * 4;
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            data[o + 3] = 0;
          }
        }
        bgR = medianOf(sheetR);
        bgG = medianOf(sheetG);
        bgB = medianOf(sheetB);
        bgLum = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;
        bgSat = Math.max(bgR, bgG, bgB) - Math.min(bgR, bgG, bgB);
        borderP10Lum = percentileOf(sheetL, 0.12);
      } else {
        return false;
      }
    } else {
      return false;
    }
  }

  const safeBgLum = Math.max(1, bgLum);
  const bgNr = bgR / safeBgLum;
  const bgNg = bgG / safeBgLum;
  const bgNb = bgB / safeBgLum;
  const chromaDevOf = (idx: number): number => {
    const o = idx * 4;
    const lum = lumArr[idx];
    const dr = Math.abs(data[o] - bgNr * lum);
    const dg = Math.abs(data[o + 1] - bgNg * lum);
    const db = Math.abs(data[o + 2] - bgNb * lum);
    const m1 = dr > dg ? (dr > db ? dr : db) : (dg > db ? dg : db);
    const m2 = (dr + dg + db) * 0.66;
    return m1 > m2 ? m1 : m2;
  };
  const maxChromaDev = bgSat > 52 ? 34 : Math.min(24, Math.max(18, bgSat + 10));

  const paperMap = computeLocalPaperCeilingMap(data, w, h, bgLum, borderP10Lum, bgSat);
  if (outPaperMap) outPaperMap.map = paperMap;

  const visited = sc.visited;
  const refLum = sc.refLum;
  const queue = sc.queue;
  let qHead = 0;
  let qTail = 0;

  const absMinLum = Math.max(102, Math.min(borderP10Lum * 0.64, bgLum * 0.56));
  const seedMinLum = Math.max(absMinLum, Math.min(borderP10Lum - 18, bgLum - 88));
  const maxDropFromRef = 25;
  const maxSingleStep = 18;
  const maxSmoothGradStep = 6.5;

  const isBlueRuleColor = (idx: number): boolean => {
    const o = idx * 4;
    if (data[o + 3] < 120) return false;
    const r = data[o];
    const g = data[o + 1];
    const b = data[o + 2];
    const lum = lumArr[idx];
    const sat = satArr[idx];
    return lum >= Math.max(92, absMinLum - 12) && b >= r + 10 && b >= g + 3 && sat <= 98;
  };
  const isLocalPaperForRule = (px: number, py: number, ruleLum: number): boolean => {
    if (px < 0 || px >= w || py < 0 || py >= h) return true;
    const ni = py * w + px;
    return (
      data[ni * 4 + 3] < 24 ||
      (lumArr[ni] >= Math.max(absMinLum, ruleLum + 3) && chromaDevOf(ni) <= maxChromaDev)
    );
  };
  const isThinBlueRuleCandidate = (x: number, y: number, horiz: boolean): boolean => {
    const idx = y * w + x;
    if (!isBlueRuleColor(idx)) return false;
    const ruleLum = lumArr[idx];
    if (horiz) {
      return (
        (isLocalPaperForRule(x, y - 2, ruleLum) || isLocalPaperForRule(x, y - 3, ruleLum)) &&
        (isLocalPaperForRule(x, y + 2, ruleLum) || isLocalPaperForRule(x, y + 3, ruleLum))
      );
    }
    return (
      (isLocalPaperForRule(x - 2, y, ruleLum) || isLocalPaperForRule(x - 3, y, ruleLum)) &&
      (isLocalPaperForRule(x + 2, y, ruleLum) || isLocalPaperForRule(x + 3, y, ruleLum))
    );
  };

  const isThinGrayRuleCandidate = (x: number, y: number, horiz: boolean): boolean => {
    const idx = y * w + x;
    if (data[idx * 4 + 3] < 120) return false;
    const lum = lumArr[idx];
    if (lum < Math.max(132, absMinLum + 8) || chromaDevOf(idx) > 22) return false;
    if (horiz) {
      if (y < 2 || y >= h - 2) return false;
      const up = lumArr[(y - 2) * w + x];
      const dn = lumArr[(y + 2) * w + x];
      return up >= lum + 10 && dn >= lum + 10 && chromaDevOf((y - 2) * w + x) <= maxChromaDev && chromaDevOf((y + 2) * w + x) <= maxChromaDev;
    } else {
      if (x < 2 || x >= w - 2) return false;
      const lt = lumArr[y * w + (x - 2)];
      const rt = lumArr[y * w + (x + 2)];
      return lt >= lum + 10 && rt >= lum + 10 && chromaDevOf(y * w + (x - 2)) <= maxChromaDev && chromaDevOf(y * w + (x + 2)) <= maxChromaDev;
    }
  };

  const isThinRedMarginCandidate = (x: number, y: number): boolean => {
    const idx = y * w + x;
    if (data[idx * 4 + 3] < 120) return false;
    const o = idx * 4;
    const r = data[o];
    const g = data[o + 1];
    const b = data[o + 2];
    const lum = lumArr[idx];
    if (lum < 105 || r < b + 20 || r < g + 14) return false;
    if (x < 3 || x >= w - 3) return false;
    const ltOk = chromaDevOf(y * w + (x - 3)) <= maxChromaDev || chromaDevOf(y * w + (x - 2)) <= maxChromaDev;
    const rtOk = chromaDevOf(y * w + (x + 3)) <= maxChromaDev || chromaDevOf(y * w + (x + 2)) <= maxChromaDev;
    return ltOk && rtOk;
  };

  const blueAnchorRow = new Uint8Array(h);
  const blueStubRow = new Uint8Array(h);
  const grayAnchorRow = new Uint8Array(h);
  const grayStubRow = new Uint8Array(h);
  const blueAnchorCol = new Uint8Array(w);
  const blueStubCol = new Uint8Array(w);
  const grayAnchorCol = new Uint8Array(w);
  const grayStubCol = new Uint8Array(w);

  const blueRuleRowMask = new Uint8Array(h);
  const blueRuleColMask = new Uint8Array(w);
  const grayRuleRowMask = new Uint8Array(h);
  const grayRuleColMask = new Uint8Array(w);
  const redMarginColMask = new Uint8Array(w);
  let hasRedMarginLine = false;

  const marginX = Math.max(8, Math.round(w * 0.22));
  const marginY = Math.max(8, Math.round(h * 0.22));
  const minRowHits = Math.max(4, Math.floor((marginX * 2) / 7));
  const minColHits = Math.max(4, Math.floor((marginY * 2) / 7));
  const spanX0 = Math.max(2, Math.floor(w * 0.05));
  const spanX1 = Math.min(w - 3, Math.ceil(w * 0.95));
  const spanY0 = Math.max(2, Math.floor(h * 0.05));
  const spanY1 = Math.min(h - 3, Math.ceil(h * 0.95));
  const xSpanStep = w > 180 ? 3 : 2;
  const ySpanStep = h > 180 ? 3 : 2;
  const plainPaperFloor = bgLum - 5;
  const plainSatCeil = bgSat + 6;

  for (let y = 2; y < h - 2; y++) {
    const rowOff = y * w;
    let bSpanHits = 0;
    let gSpanHits = 0;
    let spanProbes = 0;
    let bHitsL = 0;
    let bHitsR = 0;
    let gHitsL = 0;
    let gHitsR = 0;
    let probesL = 0;
    let probesR = 0;
    for (let x = spanX0; x <= spanX1; x += xSpanStep) {
      spanProbes++;
      const pi = rowOff + x;
      if (lumArr[pi] >= plainPaperFloor && satArr[pi] <= plainSatCeil) continue;
      if (isThinBlueRuleCandidate(x, y, true)) bSpanHits++;
      if (isThinGrayRuleCandidate(x, y, true)) gSpanHits++;
    }
    for (let x = 2; x < marginX; x += 3) {
      probesL++;
      const pi = rowOff + x;
      if (lumArr[pi] >= plainPaperFloor && satArr[pi] <= plainSatCeil) continue;
      if (isThinBlueRuleCandidate(x, y, true)) bHitsL++;
      if (isThinGrayRuleCandidate(x, y, true)) gHitsL++;
    }
    for (let x = w - marginX; x < w - 2; x += 3) {
      probesR++;
      const pi = rowOff + x;
      if (lumArr[pi] >= plainPaperFloor && satArr[pi] <= plainSatCeil) continue;
      if (isThinBlueRuleCandidate(x, y, true)) bHitsR++;
      if (isThinGrayRuleCandidate(x, y, true)) gHitsR++;
    }
    if (spanProbes >= 6) {
      if (bSpanHits / spanProbes > 0.55) blueAnchorRow[y] = 1;
      if (gSpanHits / spanProbes > 0.55) grayAnchorRow[y] = 1;
    }
    if (
      probesL >= 3 &&
      probesR >= 3 &&
      bHitsL >= probesL * 0.5 &&
      bHitsR >= probesR * 0.5 &&
      bHitsL + bHitsR >= Math.max(4, Math.floor((marginX * 2) / 9))
    ) {
      blueStubRow[y] = 1;
    }
    if (
      probesL >= 3 &&
      probesR >= 3 &&
      gHitsL >= probesL * 0.55 &&
      gHitsR >= probesR * 0.55 &&
      gHitsL + gHitsR >= minRowHits
    ) {
      grayStubRow[y] = 1;
    }
  }

  const redMarginBand = Math.max(8, Math.round(w * 0.26));
  for (let x = 2; x < w - 2; x++) {
    let bSpanHits = 0;
    let gSpanHits = 0;
    let rSpanHits = 0;
    let spanProbes = 0;
    let bHitsT = 0;
    let bHitsB = 0;
    let gHitsT = 0;
    let gHitsB = 0;
    let probesT = 0;
    let probesB = 0;
    let rHitsT = 0;
    let rHitsB = 0;
    const inSideMargin = x < redMarginBand || x > w - redMarginBand;
    for (let y = spanY0; y <= spanY1; y += ySpanStep) {
      spanProbes++;
      const pi = y * w + x;
      if (lumArr[pi] >= plainPaperFloor && satArr[pi] <= plainSatCeil) continue;
      if (isThinBlueRuleCandidate(x, y, false)) bSpanHits++;
      if (isThinGrayRuleCandidate(x, y, false)) gSpanHits++;
      if (inSideMargin && isThinRedMarginCandidate(x, y)) rSpanHits++;
    }
    for (let y = 2; y < marginY; y += 3) {
      probesT++;
      const pi = y * w + x;
      if (lumArr[pi] >= plainPaperFloor && satArr[pi] <= plainSatCeil) continue;
      if (isThinBlueRuleCandidate(x, y, false)) bHitsT++;
      if (isThinGrayRuleCandidate(x, y, false)) gHitsT++;
      if (inSideMargin && isThinRedMarginCandidate(x, y)) rHitsT++;
    }
    for (let y = h - marginY; y < h - 2; y += 3) {
      probesB++;
      const pi = y * w + x;
      if (lumArr[pi] >= plainPaperFloor && satArr[pi] <= plainSatCeil) continue;
      if (isThinBlueRuleCandidate(x, y, false)) bHitsB++;
      if (isThinGrayRuleCandidate(x, y, false)) gHitsB++;
      if (inSideMargin && isThinRedMarginCandidate(x, y)) rHitsB++;
    }
    if (spanProbes >= 6) {
      if (bSpanHits / spanProbes > 0.55) blueAnchorCol[x] = 1;
      if (gSpanHits / spanProbes > 0.55) grayAnchorCol[x] = 1;
    }
    if (
      probesT >= 3 &&
      probesB >= 3 &&
      bHitsT >= probesT * 0.5 &&
      bHitsB >= probesB * 0.5 &&
      bHitsT + bHitsB >= Math.max(4, Math.floor((marginY * 2) / 9))
    ) {
      blueStubCol[x] = 1;
    }
    if (
      probesT >= 3 &&
      probesB >= 3 &&
      gHitsT >= probesT * 0.55 &&
      gHitsB >= probesB * 0.55 &&
      gHitsT + gHitsB >= minColHits
    ) {
      grayStubCol[x] = 1;
    }
    if (
      inSideMargin &&
      spanProbes >= 6 &&
      rSpanHits / spanProbes > 0.55 &&
      probesT >= 3 &&
      probesB >= 3 &&
      rHitsT >= probesT * 0.55 &&
      rHitsB >= probesB * 0.55
    ) {
      redMarginColMask[x] = 1;
      hasRedMarginLine = true;
    }
  }

  const blueRowLattice = evaluatePeriodicLineLattice(blueAnchorRow, h, 3);
  const blueColLattice = evaluatePeriodicLineLattice(blueAnchorCol, w, 3);
  const grayRowLattice = evaluatePeriodicLineLattice(grayAnchorRow, h, 4);
  const grayColLattice = evaluatePeriodicLineLattice(grayAnchorCol, w, 4);

  const populateRuleMask = (
    dst: Uint8Array,
    anchor: Uint8Array,
    stub: Uint8Array,
    lattice: { isPeriodic: boolean; centers: number[]; medianGap: number },
    len: number
  ) => {
    if (!lattice.isPeriodic) return;
    const baseC = lattice.centers[0];
    const gap = lattice.medianGap;
    for (let i = 0; i < len; i++) {
      if (anchor[i] || stub[i]) {
        dst[i] = 1;
        continue;
      }
      if (gap >= 6) {
        const k = Math.round((i - baseC) / gap);
        if (Math.abs(i - (baseC + k * gap)) <= 1.25) {
          dst[i] = 1;
        }
      }
    }
  };

  populateRuleMask(blueRuleRowMask, blueAnchorRow, blueStubRow, blueRowLattice, h);
  populateRuleMask(blueRuleColMask, blueAnchorCol, blueStubCol, blueColLattice, w);
  populateRuleMask(grayRuleRowMask, grayAnchorRow, grayStubRow, grayRowLattice, h);
  populateRuleMask(grayRuleColMask, grayAnchorCol, grayStubCol, grayColLattice, w);

  const isBlueRuledNotebook = blueRowLattice.isPeriodic || blueColLattice.isPeriodic;
  const isGrayRuledNotebook = grayRowLattice.isPeriodic || grayColLattice.isPeriodic;
  const hasAnyNotebookRule = isBlueRuledNotebook || isGrayRuledNotebook || hasRedMarginLine;

  const isThinBlueRulePx = (x: number, y: number): boolean => {
    const idx = y * w + x;
    if (!isBlueRuleColor(idx)) return false;
    const ruleLum = lumArr[idx];
    const onBlueRow = isBlueRuledNotebook && blueRuleRowMask[y] === 1;
    const onBlueCol = isBlueRuledNotebook && blueRuleColMask[x] === 1;
    const thinVert =
      onBlueRow &&
      (isLocalPaperForRule(x, y - 2, ruleLum) || isLocalPaperForRule(x, y - 3, ruleLum)) &&
      (isLocalPaperForRule(x, y + 2, ruleLum) || isLocalPaperForRule(x, y + 3, ruleLum));
    const thinHoriz =
      onBlueCol &&
      (isLocalPaperForRule(x - 2, y, ruleLum) || isLocalPaperForRule(x - 3, y, ruleLum)) &&
      (isLocalPaperForRule(x + 2, y, ruleLum) || isLocalPaperForRule(x + 3, y, ruleLum));
    const thinCross =
      onBlueRow &&
      onBlueCol &&
      isLocalPaperForRule(x - 2, y - 2, ruleLum) &&
      isLocalPaperForRule(x + 2, y - 2, ruleLum) &&
      isLocalPaperForRule(x - 2, y + 2, ruleLum) &&
      isLocalPaperForRule(x + 2, y + 2, ruleLum);
    return thinVert || thinHoriz || thinCross;
  };

  let blueRuleMedianLum = bgLum - 40;
  let blueRuleMedianSat = 60;
  let blueRuleMedianBR = 50;
  if (isBlueRuledNotebook) {
    const brLums: number[] = [];
    const brSats: number[] = [];
    const brBRs: number[] = [];
    const yStep = Math.max(1, Math.floor(h / 48));
    const xStep = Math.max(1, Math.floor(w / 48));
    for (let y = 2; y < h - 2; y += yStep) {
      if (!blueRuleRowMask[y]) continue;
      for (let x = 2; x < w - 2; x += xStep) {
        if (isThinBlueRulePx(x, y)) {
          const idx = y * w + x;
          const o4 = idx * 4;
          brLums.push(lumArr[idx]);
          brSats.push(satArr[idx]);
          brBRs.push(data[o4 + 2] - data[o4]);
        }
      }
    }
    for (let x = 2; x < w - 2; x += xStep) {
      if (!blueRuleColMask[x]) continue;
      for (let y = 2; y < h - 2; y += yStep) {
        if (isThinBlueRulePx(x, y)) {
          const idx = y * w + x;
          const o4 = idx * 4;
          brLums.push(lumArr[idx]);
          brSats.push(satArr[idx]);
          brBRs.push(data[o4 + 2] - data[o4]);
        }
      }
    }
    if (brLums.length >= 4) {
      blueRuleMedianLum = medianOf(brLums);
      blueRuleMedianSat = medianOf(brSats);
      blueRuleMedianBR = medianOf(brBRs);
    }
  }

  const isNotebookRulePx = (x: number, y: number): boolean => {
    if (!hasAnyNotebookRule) return false;
    if (isBlueRuledNotebook && (blueRuleRowMask[y] || blueRuleColMask[x]) && isThinBlueRulePx(x, y)) {
      return true;
    }
    if (isGrayRuledNotebook) {
      const onGrayRow = grayRuleRowMask[y] === 1;
      const onGrayCol = grayRuleColMask[x] === 1;
      if (onGrayRow && isThinGrayRuleCandidate(x, y, true)) return true;
      if (onGrayCol && isThinGrayRuleCandidate(x, y, false)) return true;
      if (
        onGrayRow &&
        onGrayCol &&
        data[(y * w + x) * 4 + 3] >= 120 &&
        lumArr[y * w + x] >= Math.max(132, absMinLum + 8) &&
        chromaDevOf(y * w + x) <= 22 &&
        isLocalPaperForRule(x - 2, y - 2, lumArr[y * w + x]) &&
        isLocalPaperForRule(x + 2, y - 2, lumArr[y * w + x]) &&
        isLocalPaperForRule(x - 2, y + 2, lumArr[y * w + x]) &&
        isLocalPaperForRule(x + 2, y + 2, lumArr[y * w + x])
      ) {
        return true;
      }
    }
    if (hasRedMarginLine && redMarginColMask[x] && isThinRedMarginCandidate(x, y)) return true;
    return false;
  };

  const protectedBlueMask = sc.protectedBlueMask;
  const minRawBlueMinusRed = Math.floor((bgNb - bgNr) * bgLum + 8);

  const ruleMask = hasAnyNotebookRule ? new Uint8Array(N) : null;
  const chromaPass = sc.chromaPass;
  const inkBarrier = sc.inkBarrier;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    const yUp = Math.max(0, y - 5) * w;
    const yDn = Math.min(h - 1, y + 5) * w;
    const yUp4 = Math.max(0, y - 4) * w;
    const yDn4 = Math.min(h - 1, y + 4) * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      if (data[i * 4 + 3] < 48) {
        chromaPass[i] = 1;
        continue;
      }
      const o4 = i * 4;
      const rPx = data[o4];
      const gPx = data[o4 + 1];
      const bPx = data[o4 + 2];
      const lum = lumArr[i];
      const er = bgNr * lum;
      const eg = bgNg * lum;
      const eb = bgNb * lum;
      const dr = rPx > er ? rPx - er : er - rPx;
      const dg = gPx > eg ? gPx - eg : eg - gPx;
      const db = bPx > eb ? bPx - eb : eb - bPx;
      const m1 = dr > dg ? (dr > db ? dr : db) : (dg > db ? dg : db);
      const m2 = (dr + dg + db) * 0.66;
      const cDev = m1 > m2 ? m1 : m2;
      if (cDev <= maxChromaDev) chromaPass[i] = 1;

      // Evaluate blue-pen / blue-marker ink BEFORE notebook rules so overlapping blue strokes are protected
      let isBlueInk = false;
      if (bPx - rPx >= minRawBlueMinusRed) {
        const netBR = (bPx - rPx) - (eb - er);
        const netBG = (bPx - gPx) - (eb - eg);
        if (netBR >= 10 && netBG >= 2) {
          if (netBR >= 15 || satArr[i] >= bgSat + 12 || sampleLocalPaperCeiling(paperMap, x, y) - lum >= 5) {
            const onVerifiedBlueRule =
              isBlueRuledNotebook && (blueRuleRowMask[y] || blueRuleColMask[x]) && isThinBlueRulePx(x, y);
            if (!onVerifiedBlueRule) {
              isBlueInk = true;
            } else {
              const strongerThanRule =
                lum < Math.max(128, blueRuleMedianLum - 18) ||
                satArr[i] > Math.min(115, blueRuleMedianSat + 18) ||
                bPx - rPx > blueRuleMedianBR + 22;
              let hasOffRuleBlueNeighbor = false;
              if (!strongerThanRule) {
                if (x > 0 && !blueRuleRowMask[y] && !blueRuleColMask[x - 1]) {
                  const no = (i - 1) * 4;
                  if (data[no + 3] >= 48 && data[no + 2] - data[no] >= minRawBlueMinusRed) hasOffRuleBlueNeighbor = true;
                }
                if (!hasOffRuleBlueNeighbor && x + 1 < w && !blueRuleRowMask[y] && !blueRuleColMask[x + 1]) {
                  const no = (i + 1) * 4;
                  if (data[no + 3] >= 48 && data[no + 2] - data[no] >= minRawBlueMinusRed) hasOffRuleBlueNeighbor = true;
                }
                if (!hasOffRuleBlueNeighbor && y > 0 && !blueRuleRowMask[y - 1] && !blueRuleColMask[x]) {
                  const no = (i - w) * 4;
                  if (data[no + 3] >= 48 && data[no + 2] - data[no] >= minRawBlueMinusRed) hasOffRuleBlueNeighbor = true;
                }
                if (!hasOffRuleBlueNeighbor && y + 1 < h && !blueRuleRowMask[y + 1] && !blueRuleColMask[x]) {
                  const no = (i + w) * 4;
                  if (data[no + 3] >= 48 && data[no + 2] - data[no] >= minRawBlueMinusRed) hasOffRuleBlueNeighbor = true;
                }
              }
              if (strongerThanRule || hasOffRuleBlueNeighbor) {
                isBlueInk = true;
              }
            }
          }
        }
      }
      if (isBlueInk) {
        protectedBlueMask[i] = 1;
        inkBarrier[i] = 1;
        continue;
      }

      if (ruleMask && isNotebookRulePx(x, y)) {
        let nearDarkStroke = false;
        const yN0 = y >= 2 ? y - 2 : 0;
        const yN1 = y + 2 < h ? y + 2 : h - 1;
        const xN0 = x >= 2 ? x - 2 : 0;
        const xN1 = x + 2 < w ? x + 2 : w - 1;
        for (let ny = yN0; ny <= yN1 && !nearDarkStroke; ny++) {
          const nRow = ny * w;
          for (let nx = xN0; nx <= xN1; nx++) {
            if (nx === x && ny === y) continue;
            const ni = nRow + nx;
            if (data[ni * 4 + 3] < 48) continue;
            const nLum = lumArr[ni];
            if (nLum < absMinLum || lum - nLum > 28) {
              nearDarkStroke = true;
              break;
            }
          }
        }
        if (!nearDarkStroke) {
          ruleMask[i] = 1;
          chromaPass[i] = 1;
          continue;
        }
      }

      if (lum < absMinLum || cDev > maxChromaDev) {
        inkBarrier[i] = 1;
        continue;
      }
      const xL = x >= 5 ? x - 5 : 0;
      const xR = x + 5 < w ? x + 5 : w - 1;
      const xL4 = x >= 4 ? x - 4 : 0;
      const xR4 = x + 4 < w ? x + 4 : w - 1;
      let localMax = lumArr[row + xL];
      let vTmp = lumArr[row + xR]; if (vTmp > localMax) localMax = vTmp;
      vTmp = lumArr[yUp + x]; if (vTmp > localMax) localMax = vTmp;
      vTmp = lumArr[yDn + x]; if (vTmp > localMax) localMax = vTmp;
      vTmp = lumArr[yUp4 + xL4]; if (vTmp > localMax) localMax = vTmp;
      vTmp = lumArr[yUp4 + xR4]; if (vTmp > localMax) localMax = vTmp;
      vTmp = lumArr[yDn4 + xL4]; if (vTmp > localMax) localMax = vTmp;
      vTmp = lumArr[yDn4 + xR4]; if (vTmp > localMax) localMax = vTmp;
      if (localMax - lum >= 30) {
        inkBarrier[i] = 1;
      }
    }
  }

  const dilH = sc.dilH;
  const dilV = sc.dilV;
  const erH = sc.erH;
  const closedBarrier = sc.closedBarrier;
  const w2 = w * 2;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < Math.min(w, 2); x++) {
      const x1 = Math.min(w - 1, x + 2);
      let any = 0;
      for (let k = 0; k <= x1; k++) any |= inkBarrier[row + k];
      dilH[row + x] = any;
    }
    const xEnd = w - 2;
    for (let x = 2; x < xEnd; x++) {
      const i = row + x;
      dilH[i] = inkBarrier[i - 2] | inkBarrier[i - 1] | inkBarrier[i] | inkBarrier[i + 1] | inkBarrier[i + 2];
    }
    for (let x = Math.max(2, xEnd); x < w; x++) {
      const x0 = Math.max(0, x - 2);
      let any = 0;
      for (let k = x0; k < w; k++) any |= inkBarrier[row + k];
      dilH[row + x] = any;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    if (y >= 2 && y < h - 2) {
      for (let x = 0; x < w; x++) {
        const i = row + x;
        dilV[i] = dilH[i - w2] | dilH[i - w] | dilH[i] | dilH[i + w] | dilH[i + w2];
      }
    } else {
      const y0 = Math.max(0, y - 2);
      const y1 = Math.min(h - 1, y + 2);
      for (let x = 0; x < w; x++) {
        let any = 0;
        for (let k = y0; k <= y1; k++) any |= dilH[k * w + x];
        dilV[row + x] = any;
      }
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < Math.min(w, 2); x++) {
      const x1 = Math.min(w - 1, x + 2);
      let all = 1;
      for (let k = 0; k <= x1; k++) all &= dilV[row + k];
      erH[row + x] = all;
    }
    const xEnd = w - 2;
    for (let x = 2; x < xEnd; x++) {
      const i = row + x;
      erH[i] = dilV[i - 2] & dilV[i - 1] & dilV[i] & dilV[i + 1] & dilV[i + 2];
    }
    for (let x = Math.max(2, xEnd); x < w; x++) {
      const x0 = Math.max(0, x - 2);
      let all = 1;
      for (let k = x0; k < w; k++) all &= dilV[row + k];
      erH[row + x] = all;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    if (y >= 2 && y < h - 2) {
      for (let x = 0; x < w; x++) {
        const i = row + x;
        closedBarrier[i] = erH[i - w2] & erH[i - w] & erH[i] & erH[i + w] & erH[i + w2];
      }
    } else {
      const y0 = Math.max(0, y - 2);
      const y1 = Math.min(h - 1, y + 2);
      for (let x = 0; x < w; x++) {
        let all = 1;
        for (let k = y0; k <= y1; k++) all &= erH[k * w + x];
        closedBarrier[row + x] = all;
      }
    }
  }

  const trySeed = (x: number, y: number) => {
    const idx = y * w + x;
    if (visited[idx]) return;
    const a = data[idx * 4 + 3];
    if (a < 24) {
      visited[idx] = 1;
      refLum[idx] = bgLum;
      queue[qTail++] = idx;
      return;
    }
    if (closedBarrier[idx]) return;
    if (ruleMask && ruleMask[idx]) {
      visited[idx] = 1;
      refLum[idx] = bgLum;
      queue[qTail++] = idx;
      return;
    }
    const lum = lumArr[idx];
    if (lum >= seedMinLum && chromaPass[idx]) {
      visited[idx] = 1;
      refLum[idx] = lum;
      queue[qTail++] = idx;
    }
  };

  const insetSeed = Math.min(3, Math.floor(Math.min(w, h) * 0.05));
  for (let x = 0; x < w; x++) {
    trySeed(x, 0);
    trySeed(x, h - 1);
    if (insetSeed > 0) {
      trySeed(x, insetSeed);
      trySeed(x, h - 1 - insetSeed);
    }
  }
  for (let y = 1; y < h - 1; y++) {
    trySeed(0, y);
    trySeed(w - 1, y);
    if (insetSeed > 0) {
      trySeed(insetSeed, y);
      trySeed(w - 1 - insetSeed, y);
    }
  }
  if (hadDeskFrame && deskStripped) {
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        if (deskStripped[idx]) continue;
        if (
          deskStripped[idx - 1] ||
          deskStripped[idx + 1] ||
          deskStripped[idx - w] ||
          deskStripped[idx + w]
        ) {
          trySeed(x, y);
        }
      }
    }
  }

  if (qTail === 0) return false;

  const nOffsets = [-1, 1, -w, w];
  while (qHead < qTail) {
    const cur = queue[qHead++];
    const cx = cur % w;
    const fromRef = refLum[cur];
    const fromA = data[cur * 4 + 3];
    const fromWasRule = ruleMask !== null && ruleMask[cur] === 1;
    const fromLum = fromA < 24 || fromWasRule ? fromRef : lumArr[cur];

    for (let dir = 0; dir < 4; dir++) {
      if (dir === 0 && cx === 0) continue;
      if (dir === 1 && cx === w - 1) continue;
      const toIdx = cur + nOffsets[dir];
      if (toIdx < 0 || toIdx >= N || visited[toIdx]) continue;

      const toA = data[toIdx * 4 + 3];
      if (toA < 24) {
        visited[toIdx] = 1;
        refLum[toIdx] = fromRef;
        queue[qTail++] = toIdx;
        continue;
      }
      if (closedBarrier[toIdx]) continue;
      if (ruleMask !== null && ruleMask[toIdx] === 1) {
        const tx = toIdx % w;
        const ty = (toIdx - tx) / w;
        let openNeighbors = 0;
        if (tx === 0 || !inkBarrier[toIdx - 1]) openNeighbors++;
        if (tx === w - 1 || !inkBarrier[toIdx + 1]) openNeighbors++;
        if (ty === 0 || !inkBarrier[toIdx - w]) openNeighbors++;
        if (ty === h - 1 || !inkBarrier[toIdx + w]) openNeighbors++;
        const walledHoriz =
          tx > 0 && tx + 1 < w && closedBarrier[toIdx - 1] && closedBarrier[toIdx + 1];
        const walledVert =
          ty > 0 && ty + 1 < h && closedBarrier[toIdx - w] && closedBarrier[toIdx + w];
        if (openNeighbors >= 2 && !walledHoriz && !walledVert) {
          visited[toIdx] = 1;
          refLum[toIdx] = fromRef;
          queue[qTail++] = toIdx;
        }
        continue;
      }
      const toLum = lumArr[toIdx];
      if (toLum < absMinLum || !chromaPass[toIdx]) continue;
      const stepDiff = Math.abs(toLum - fromLum);
      if (stepDiff > maxSingleStep || fromRef - toLum > maxDropFromRef) continue;

      visited[toIdx] = 1;
      if (toLum >= fromRef) {
        refLum[toIdx] = fromRef * 0.72 + toLum * 0.28;
      } else if (stepDiff <= maxSmoothGradStep) {
        refLum[toIdx] = fromRef * 0.93 + toLum * 0.07;
      } else {
        refLum[toIdx] = fromRef;
      }
      queue[qTail++] = toIdx;
    }
  }

  // Stage 2B: Safe drop-shadow gradient continuation & circular pastel medallion/halo peel.
  // Strictly gated so real cartoon clothes/skin/caps inside closed ink outlines and contourless
  // pastel/peach characters without an inner inked core are NEVER stripped.
  const isDarkInkCorePx = (idx: number): boolean =>
    data[idx * 4 + 3] >= 48 && lumArr[idx] < Math.min(96, bgLum * 0.44);

  const computeRemainingStats = () => {
    let fgCount = 0;
    let darkInkCount = 0;
    let fgMinX = w;
    let fgMaxX = -1;
    let fgMinY = h;
    let fgMaxY = -1;
    let inkMinX = w;
    let inkMaxX = -1;
    let inkMinY = h;
    let inkMaxY = -1;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        if (visited[idx] || data[idx * 4 + 3] < 24) continue;
        fgCount++;
        if (x < fgMinX) fgMinX = x;
        if (x > fgMaxX) fgMaxX = x;
        if (y < fgMinY) fgMinY = y;
        if (y > fgMaxY) fgMaxY = y;
        if (isDarkInkCorePx(idx)) {
          darkInkCount++;
          if (x < inkMinX) inkMinX = x;
          if (x > inkMaxX) inkMaxX = x;
          if (y < inkMinY) inkMinY = y;
          if (y > inkMaxY) inkMaxY = y;
        }
      }
    }
    return {
      fgCount,
      darkInkCount,
      fgMinX,
      fgMaxX,
      fgMinY,
      fgMaxY,
      inkMinX,
      inkMaxX,
      inkMinY,
      inkMaxY,
    };
  };

  let remStats = computeRemainingStats();
  const hasInkedSubject =
    qTail > 0 &&
    remStats.fgCount >= 64 &&
    remStats.darkInkCount >= Math.max(24, Math.round(remStats.fgCount * 0.015)) &&
    remStats.inkMaxX - remStats.inkMinX + 1 >= Math.max(4, (remStats.fgMaxX - remStats.fgMinX + 1) * 0.18) &&
    remStats.inkMaxY - remStats.inkMinY + 1 >= Math.max(4, (remStats.fgMaxY - remStats.fgMinY + 1) * 0.22);

  if (hasInkedSubject) {
    // 2B-1: Radial / concentric low-saturation floor drop-shadow continuation (`Milo`)
    const shadowMask = new Uint8Array(N);
    const shadowQ = new Int32Array(N);
    let sqH = 0;
    let sqT = 0;
    const minShadowLum = Math.max(82, bgLum * 0.34);
    const shadowMaxChroma = Math.min(22, maxChromaDev + 4);
    const shadowMaxSat = Math.min(30, bgSat + 18);

    const runShadowBfs = (strictSmooth: boolean) => {
      sqH = 0;
      sqT = 0;
      shadowMask.fill(0, 0, N);
      const inkW = Math.max(1, remStats.inkMaxX - remStats.inkMinX + 1);
      const inkH = Math.max(1, remStats.inkMaxY - remStats.inkMinY + 1);
      const floorStartY = Math.round(remStats.inkMinY + inkH * 0.62);

      const canEnterShadow = (toIdx: number, fromLum: number, fromVisited: boolean): boolean => {
        if (visited[toIdx] || shadowMask[toIdx]) return false;
        if (data[toIdx * 4 + 3] < 24) return false;
        const toLum = lumArr[toIdx];
        if (toLum < minShadowLum) return false;
        if (strictSmooth) {
          if (satArr[toIdx] > shadowMaxSat || chromaDevOf(toIdx) > shadowMaxChroma) return false;
          const maxStepDown = fromVisited ? 22 : 24;
          if (fromLum - toLum > maxStepDown || toLum > fromLum + 16) return false;
          // Halt at sharp edge step into darker/colored ink or garment
          const tx = toIdx % w;
          const ty = (toIdx - tx) / w;
          if (!fromVisited) {
            if (Math.abs(toLum - fromLum) > 24) return false;
            if (tx > 0 && !visited[toIdx - 1] && !shadowMask[toIdx - 1] && isDarkInkCorePx(toIdx - 1) && Math.abs(toLum - lumArr[toIdx - 1]) > 24 && satArr[toIdx - 1] > shadowMaxSat) return false;
            if (tx + 1 < w && !visited[toIdx + 1] && !shadowMask[toIdx + 1] && isDarkInkCorePx(toIdx + 1) && Math.abs(toLum - lumArr[toIdx + 1]) > 24 && satArr[toIdx + 1] > shadowMaxSat) return false;
          }
          void ty;
          return true;
        } else {
          // Strict neutral floor-apron concentric shadow fallback (for stepped drop-shadows like Milo)
          const ty = Math.floor(toIdx / w);
          if (ty < floorStartY) return false;
          if (satArr[toIdx] > 10 || chromaDevOf(toIdx) > 10) return false;
          const maxStepDown = fromVisited ? 44 : 48;
          if (fromLum - toLum > maxStepDown || toLum > fromLum + 16) return false;
          return true;
        }
      };

      for (let y = 1; y < h - 1; y++) {
        if (!strictSmooth && y < floorStartY) continue;
        const row = y * w;
        for (let x = 1; x < w - 1; x++) {
          const idx = row + x;
          if (visited[idx]) continue;
          let visLumSum = 0;
          let visCnt = 0;
          for (const ni of [idx - 1, idx + 1, idx - w, idx + w]) {
            if (visited[ni]) {
              visLumSum += data[ni * 4 + 3] < 24 ? (refLum[ni] || bgLum) : lumArr[ni];
              visCnt++;
            }
          }
          if (visCnt > 0 && canEnterShadow(idx, visLumSum / visCnt, true)) {
            shadowMask[idx] = 1;
            shadowQ[sqT++] = idx;
          }
        }
      }

      let minShLum = 255;
      let maxShLum = 0;
      let sumShLum = 0;
      let shMinX = w;
      let shMaxX = -1;
      let shMinY = h;
      let shMaxY = -1;
      while (sqH < sqT) {
        const cur = shadowQ[sqH++];
        const cLum = lumArr[cur];
        if (cLum < minShLum) minShLum = cLum;
        if (cLum > maxShLum) maxShLum = cLum;
        sumShLum += cLum;
        const cx = cur % w;
        const cy = (cur - cx) / w;
        if (cx < shMinX) shMinX = cx;
        if (cx > shMaxX) shMaxX = cx;
        if (cy < shMinY) shMinY = cy;
        if (cy > shMaxY) shMaxY = cy;
        if (cx > 0 && canEnterShadow(cur - 1, cLum, false)) { shadowMask[cur - 1] = 1; shadowQ[sqT++] = cur - 1; }
        if (cx + 1 < w && canEnterShadow(cur + 1, cLum, false)) { shadowMask[cur + 1] = 1; shadowQ[sqT++] = cur + 1; }
        if (cy > 0 && canEnterShadow(cur - w, cLum, false)) { shadowMask[cur - w] = 1; shadowQ[sqT++] = cur - w; }
        if (cy + 1 < h && canEnterShadow(cur + w, cLum, false)) { shadowMask[cur + w] = 1; shadowQ[sqT++] = cur + w; }
      }

      if (sqT >= 16 && sqT < remStats.fgCount * 0.58 && remStats.fgCount - sqT >= Math.max(80, remStats.fgCount * 0.22)) {
        const avgShLum = sumShLum / sqT;
        const lumSpan = maxShLum - minShLum;
        const shSpanW = shMaxX - shMinX + 1;
        const isConcentricFloorApron =
          shMinY >= floorStartY &&
          shSpanW >= inkW * 0.52 &&
          bgLum - avgShLum <= 78 &&
          lumSpan >= 20 &&
          shMaxY >= remStats.inkMaxY - 2 &&
          (shMinX < remStats.inkMinX - 4 || shMaxX > remStats.inkMaxX + 4);
        const isFlatUnderFootShadow =
          !strictSmooth &&
          !isConcentricFloorApron &&
          shMinY >= remStats.inkMinY + inkH * 0.85 &&
          shMaxY >= remStats.inkMaxY &&
          shSpanW >= inkW * 0.52 &&
          (shMinX < remStats.inkMinX || shMaxX > remStats.inkMaxX) &&
          bgLum - avgShLum <= 42;
        let isBetweenBootsFloorShadow = false;
        if (
          !strictSmooth &&
          !isConcentricFloorApron &&
          !isFlatUnderFootShadow &&
          shMinY >= remStats.inkMinY + inkH * 0.78 &&
          shMaxY >= remStats.inkMaxY - 4 &&
          shSpanW < inkW * 0.52 &&
          bgLum - avgShLum <= 44
        ) {
          const midShX = Math.round((shMinX + shMaxX) * 0.5);
          const midShY = Math.round((shMinY + shMaxY) * 0.5);
          const openTop =
            shMinY > 0 &&
            (visited[(shMinY - 1) * w + midShX] === 1 ||
              (lumArr[(shMinY - 1) * w + midShX] >= bgLum - 12 &&
                satArr[(shMinY - 1) * w + midShX] <= bgSat + 10));
          const openBot = shMaxY + 1 < h && visited[(shMaxY + 1) * w + midShX] === 1;
          const darkLeft = shMinX > 0 && isDarkInkCorePx(midShY * w + (shMinX - 1));
          const darkRight = shMaxX + 1 < w && isDarkInkCorePx(midShY * w + (shMaxX + 1));
          isBetweenBootsFloorShadow = openTop && openBot && darkLeft && darkRight;
        }
        const okToCommit = strictSmooth
          ? (lumSpan >= 10 || isConcentricFloorApron)
          : (isConcentricFloorApron || isFlatUnderFootShadow || isBetweenBootsFloorShadow);
        if (okToCommit) {
          let shadowEatsDarkInk = 0;
          for (let k = 0; k < sqT; k++) {
            if (isDarkInkCorePx(shadowQ[k])) shadowEatsDarkInk++;
          }
          if (shadowEatsDarkInk <= remStats.darkInkCount * 0.08) {
            for (let k = 0; k < sqT; k++) {
              const si = shadowQ[k];
              visited[si] = 1;
              refLum[si] = lumArr[si];
            }
            remStats = computeRemainingStats();
            return true;
          }
        }
      }
      return false;
    };

    if (!runShadowBfs(true)) {
      runShadowBfs(false);
    }

    // 2B-2: Circular / radial pastel medallion & halo shell peel (`Piko`)
    const fgW = remStats.fgMaxX - remStats.fgMinX + 1;
    const fgH = remStats.fgMaxY - remStats.fgMinY + 1;
    const remHasInkedCore =
      remStats.fgCount >= 80 &&
      remStats.darkInkCount >= Math.max(24, Math.round(remStats.fgCount * 0.015)) &&
      remStats.inkMaxX - remStats.inkMinX + 1 >= Math.max(4, fgW * 0.18) &&
      remStats.inkMaxY - remStats.inkMinY + 1 >= Math.max(4, fgH * 0.22);

    if (remHasInkedCore) {
      const fgCx = (remStats.fgMinX + remStats.fgMaxX) * 0.5;
      const fgCy = (remStats.fgMinY + remStats.fgMaxY) * 0.5;
      const perimList: number[] = [];
      for (let y = Math.max(1, remStats.fgMinY); y <= Math.min(h - 2, remStats.fgMaxY); y++) {
        const row = y * w;
        for (let x = Math.max(1, remStats.fgMinX); x <= Math.min(w - 2, remStats.fgMaxX); x++) {
          const idx = row + x;
          if (visited[idx] || data[idx * 4 + 3] < 24) continue;
          if (visited[idx - 1] || visited[idx + 1] || visited[idx - w] || visited[idx + w]) {
            perimList.push(idx);
          }
        }
      }

      const probeStep = Math.max(1, Math.floor(perimList.length / 128));
      const shellR: number[] = [];
      const shellG: number[] = [];
      const shellB: number[] = [];
      const shellQuads: number[] = [];
      const probeDist: number[] = [];
      let totalProbes = 0;

      for (let pi = 0; pi < perimList.length; pi += probeStep) {
        const bIdx = perimList[pi];
        const bx = bIdx % w;
        const by = (bIdx - bx) / w;
        totalProbes++;
        const vx = fgCx - bx;
        const vy = fgCy - by;
        const vLen = Math.hypot(vx, vy) || 1;
        const ux = vx / vLen;
        const uy = vy / vLen;
        for (let d = 1; d <= 6; d++) {
          const sx = Math.max(0, Math.min(w - 1, Math.round(bx + ux * d)));
          const sy = Math.max(0, Math.min(h - 1, Math.round(by + uy * d)));
          const sIdx = sy * w + sx;
          if (visited[sIdx] || data[sIdx * 4 + 3] < 24) continue;
          if (lumArr[sIdx] >= 130 && satArr[sIdx] <= 135) {
            const so = sIdx * 4;
            shellR.push(data[so]);
            shellG.push(data[so + 1]);
            shellB.push(data[so + 2]);
            const qBit = (bx < fgCx ? 0 : 1) | (by < fgCy ? 0 : 2);
            shellQuads.push(qBit);
            probeDist.push(d);
            break;
          }
        }
      }

      if (totalProbes >= 12 && shellR.length >= totalProbes * 0.55) {
        const medR = medianOf(shellR);
        const medG = medianOf(shellG);
        const medB = medianOf(shellB);
        let consistentCount = 0;
        let quadMask = 0;
        let bridgedProbes = 0;
        let bridgedQuadMask = 0;
        for (let i = 0; i < shellR.length; i++) {
          const dist = Math.hypot(shellR[i] - medR, shellG[i] - medG, shellB[i] - medB);
          if (dist <= 58) {
            consistentCount++;
            quadMask |= 1 << shellQuads[i];
            if (probeDist[i] > 1) {
              bridgedProbes++;
              bridgedQuadMask |= 1 << shellQuads[i];
            }
          }
        }
        const quadCount =
          ((quadMask & 1) ? 1 : 0) +
          ((quadMask & 2) ? 1 : 0) +
          ((quadMask & 4) ? 1 : 0) +
          ((quadMask & 8) ? 1 : 0);
        const bridgedQuadCount =
          ((bridgedQuadMask & 1) ? 1 : 0) +
          ((bridgedQuadMask & 2) ? 1 : 0) +
          ((bridgedQuadMask & 4) ? 1 : 0) +
          ((bridgedQuadMask & 8) ? 1 : 0);
        const outerRingRatio = shellR.length > 0 ? bridgedProbes / shellR.length : 0;
        const allowOuterStrokeBridge =
          quadCount === 4 && (outerRingRatio === 0 || (bridgedQuadCount === 4 && outerRingRatio >= 0.45));

        if (quadCount >= 3 && consistentCount >= shellR.length * 0.65) {
          const isMedShellPx = (idx: number): boolean => {
            if (visited[idx] || data[idx * 4 + 3] < 24) return false;
            if (lumArr[idx] < 112 || satArr[idx] > 142) return false;
            const o = idx * 4;
            const dMed = Math.hypot(data[o] - medR, data[o + 1] - medG, data[o + 2] - medB);
            return dMed <= 64 || chromaDevOf(idx) <= Math.max(maxChromaDev + 12, 34);
          };

          const medMask = new Uint8Array(N);
          const bridgeMask = new Uint8Array(N);
          const medQ = new Int32Array(N);
          let mqH = 0;
          let mqT = 0;
          let usedOuterBridge = false;

          for (let pi = 0; pi < perimList.length; pi++) {
            const bIdx = perimList[pi];
            if (medMask[bIdx]) continue;
            if (isMedShellPx(bIdx)) {
              medMask[bIdx] = 1;
              medQ[mqT++] = bIdx;
              continue;
            }
            if (!allowOuterStrokeBridge) continue;
            // Bridge thin <= 5px outer circular medallion border stroke to enter the pastel shell inside
            const bx = bIdx % w;
            const by = (bIdx - bx) / w;
            const vx = fgCx - bx;
            const vy = fgCy - by;
            const vLen = Math.hypot(vx, vy) || 1;
            const ux = vx / vLen;
            const uy = vy / vLen;
            let hitStep = -1;
            for (let d = 1; d <= 5; d++) {
              const sx = Math.max(0, Math.min(w - 1, Math.round(bx + ux * d)));
              const sy = Math.max(0, Math.min(h - 1, Math.round(by + uy * d)));
              const sIdx = sy * w + sx;
              if (isMedShellPx(sIdx)) {
                hitStep = d;
                break;
              }
            }
            if (hitStep > 0) {
              usedOuterBridge = true;
              for (let d = 0; d < hitStep; d++) {
                const sx = Math.max(0, Math.min(w - 1, Math.round(bx + ux * d)));
                const sy = Math.max(0, Math.min(h - 1, Math.round(by + uy * d)));
                const sIdx = sy * w + sx;
                if (!visited[sIdx] && !medMask[sIdx] && !isMedShellPx(sIdx) && data[sIdx * 4 + 3] >= 24) {
                  bridgeMask[sIdx] = 1;
                }
              }
              const hitX = Math.max(0, Math.min(w - 1, Math.round(bx + ux * hitStep)));
              const hitY = Math.max(0, Math.min(h - 1, Math.round(by + uy * hitStep)));
              const hitIdx = hitY * w + hitX;
              if (!visited[hitIdx] && !medMask[hitIdx] && data[hitIdx * 4 + 3] >= 24) {
                medMask[hitIdx] = 1;
                medQ[mqT++] = hitIdx;
              }
            }
          }

          while (mqH < mqT) {
            const cur = medQ[mqH++];
            const cx = cur % w;
            const cy = (cur - cx) / w;
            const co = cur * 4;
            const cr = data[co];
            const cg = data[co + 1];
            const cb = data[co + 2];
            for (const ni of [
              cx > 0 ? cur - 1 : -1,
              cx + 1 < w ? cur + 1 : -1,
              cy > 0 ? cur - w : -1,
              cy + 1 < h ? cur + w : -1,
            ]) {
              if (ni < 0 || medMask[ni] || !isMedShellPx(ni)) continue;
              const no = ni * 4;
              const stepDist = Math.hypot(data[no] - cr, data[no + 1] - cg, data[no + 2] - cb);
              const ny = (ni - (ni % w)) / w;
              const dMedNeighbor = Math.hypot(data[no] - medR, data[no + 1] - medG, data[no + 2] - medB);
              // Bridge oval floor drop-shadows beneath wide legs/boots so enclosed between-legs paper/halo voids peel cleanly
              const isLowerFloorShadowBridge =
                ny >= remStats.fgMinY + fgH * 0.62 &&
                lumArr[ni] >= 170 &&
                lumArr[cur] >= 170 &&
                dMedNeighbor <= 58;
              if (stepDist <= (isLowerFloorShadowBridge ? 60 : 42)) {
                medMask[ni] = 1;
                medQ[mqT++] = ni;
              }
            }
          }

          if (usedOuterBridge) {
            // Restrict bridged medallion mask to its single largest connected component so separate
            // interior pockets (face + torso + legs) behind a character's ink outline are never merged.
            const compVisited = new Uint8Array(N);
            let bestComp: number[] = [];
            for (let y = remStats.fgMinY; y <= remStats.fgMaxY; y++) {
              const row = y * w;
              for (let x = remStats.fgMinX; x <= remStats.fgMaxX; x++) {
                const start = row + x;
                if (!medMask[start] || compVisited[start]) continue;
                const comp: number[] = [];
                let cHead = 0;
                let cTail = 0;
                compVisited[start] = 1;
                medQ[cTail++] = start;
                while (cHead < cTail) {
                  const cur = medQ[cHead++];
                  comp.push(cur);
                  const cx = cur % w;
                  const cy = (cur - cx) / w;
                  if (cx > 0 && medMask[cur - 1] && !compVisited[cur - 1]) { compVisited[cur - 1] = 1; medQ[cTail++] = cur - 1; }
                  if (cx + 1 < w && medMask[cur + 1] && !compVisited[cur + 1]) { compVisited[cur + 1] = 1; medQ[cTail++] = cur + 1; }
                  if (cy > 0 && medMask[cur - w] && !compVisited[cur - w]) { compVisited[cur - w] = 1; medQ[cTail++] = cur - w; }
                  if (cy + 1 < h && medMask[cur + w] && !compVisited[cur + w]) { compVisited[cur + w] = 1; medQ[cTail++] = cur + w; }
                }
                if (comp.length > bestComp.length) bestComp = comp;
              }
            }
            medMask.fill(0);
            for (let k = 0; k < bestComp.length; k++) {
              medMask[bestComp[k]] = 1;
            }
          }

          let peeledMedCount = 0;
          let medMinX = w;
          let medMaxX = -1;
          let medMinY = h;
          let medMaxY = -1;
          let remCount = 0;
          let remDarkCount = 0;
          let nonPerimDarkCount = 0;
          let remMinX = w;
          let remMaxX = -1;
          let remMinY = h;
          let remMaxY = -1;
          let innerMinX = w;
          let innerMaxX = -1;
          let innerMinY = h;
          let innerMaxY = -1;
          let innerSeamTotal = 0;
          let innerSeamDark = 0;

          // Identify outer 5px perimeter band adjacent to visited paper so a dark circular frame
          // stroke around a medallion doesn't cause the commit gate to reject an intact inner character.
          const isOuterRingBand = (px: number, py: number): boolean => {
            for (let dy = -5; dy <= 5; dy += 2) {
              const ny = py + dy;
              if (ny < 0 || ny >= h) return true;
              for (let dx = -5; dx <= 5; dx += 2) {
                const nx = px + dx;
                if (nx < 0 || nx >= w || visited[ny * w + nx]) return true;
              }
            }
            return false;
          };

          for (let y = remStats.fgMinY; y <= remStats.fgMaxY; y++) {
            const row = y * w;
            for (let x = remStats.fgMinX; x <= remStats.fgMaxX; x++) {
              const idx = row + x;
              if (visited[idx] || data[idx * 4 + 3] < 24) continue;
              const isDark = isDarkInkCorePx(idx);
              const inOuterBand = isOuterRingBand(x, y);
              if (isDark && !inOuterBand) nonPerimDarkCount++;
              if (medMask[idx]) {
                peeledMedCount++;
                if (x < medMinX) medMinX = x;
                if (x > medMaxX) medMaxX = x;
                if (y < medMinY) medMinY = y;
                if (y > medMaxY) medMaxY = y;
              } else if (!bridgeMask[idx]) {
                remCount++;
                if (isDark) remDarkCount++;
                if (x < remMinX) remMinX = x;
                if (x > remMaxX) remMaxX = x;
                if (y < remMinY) remMinY = y;
                if (y > remMaxY) remMaxY = y;
                if (!inOuterBand) {
                  if (x < innerMinX) innerMinX = x;
                  if (x > innerMaxX) innerMaxX = x;
                  if (y < innerMinY) innerMinY = y;
                  if (y > innerMaxY) innerMaxY = y;
                }
                if (
                  (x > 0 && medMask[idx - 1]) ||
                  (x + 1 < w && medMask[idx + 1]) ||
                  (y > 0 && medMask[idx - w]) ||
                  (y + 1 < h && medMask[idx + w])
                ) {
                  innerSeamTotal++;
                  if (isDark || lumArr[idx] < 120) innerSeamDark++;
                }
              }
            }
          }

          const remW = remMaxX - remMinX + 1;
          const remH = remMaxY - remMinY + 1;
          const hasInnerSubject = innerMaxX >= innerMinX && innerMaxY >= innerMinY;
          const spansOuterShell =
            medMinX <= remStats.fgMinX + 6 &&
            medMaxX >= remStats.fgMaxX - 6 &&
            medMinY <= remStats.fgMinY + 6 &&
            medMaxY >= remStats.fgMaxY - 6;
          const surroundsInnerSubject = usedOuterBridge
            ? hasInnerSubject &&
              spansOuterShell &&
              medMinX < innerMinX - 5 &&
              medMaxX > innerMaxX + 5 &&
              medMinY < innerMinY - 5 &&
              medMaxY > innerMaxY + 5
            : medMinX <= remMinX + 2 &&
              medMaxX >= remMaxX - 2 &&
              (medMinY <= remMinY + 2 || medMaxY >= remMaxY - 2);
          const minInnerDark = Math.max(20, Math.round(remCount * 0.02), Math.round(nonPerimDarkCount * 0.85));
          const innerInkSeamOk = !usedOuterBridge || (innerSeamTotal > 0 && innerSeamDark / innerSeamTotal >= 0.50);

          if (
            peeledMedCount >= remStats.fgCount * 0.08 &&
            remCount >= Math.max(80, remStats.fgCount * 0.16) &&
            remDarkCount >= minInnerDark &&
            nonPerimDarkCount >= minInnerDark &&
            remW >= fgW * 0.20 &&
            remH >= fgH * 0.24 &&
            remCount > remDarkCount * 1.12 &&
            surroundsInnerSubject &&
            innerInkSeamOk
          ) {
            for (let y = remStats.fgMinY; y <= remStats.fgMaxY; y++) {
              const row = y * w;
              for (let x = remStats.fgMinX; x <= remStats.fgMaxX; x++) {
                const idx = row + x;
                if (medMask[idx] || bridgeMask[idx]) {
                  visited[idx] = 1;
                  refLum[idx] = lumArr[idx];
                }
              }
            }
          }
        }
      }
    }
  }

  let hasStrippedOpaque = false;
  for (let i = 0; i < N; i++) {
    if (visited[i] && data[i * 4 + 3] > 0) {
      hasStrippedOpaque = true;
      break;
    }
  }
  if (!hasStrippedOpaque) return false;

  const findBestFgNeighbor = (
    cx: number,
    cy: number,
    pR: number,
    pG: number,
    pB: number
  ): {
    darkFound: boolean;
    darkR: number;
    darkG: number;
    darkB: number;
    darkLum: number;
    solidFound: boolean;
    solidR: number;
    solidG: number;
    solidB: number;
    solidLum: number;
    solidDistSq: number;
  } => {
    let darkFound = false;
    let bestDarkLum = lumArr[cy * w + cx] - 12;
    let darkR = 0;
    let darkG = 0;
    let darkB = 0;
    let solidFound = false;
    let solidR = 0;
    let solidG = 0;
    let solidB = 0;
    let solidLum = 0;
    let bestPaperDistSq = 18 * 18;
    const y0 = cy >= 2 ? cy - 2 : 0;
    const y1 = cy + 2 < h ? cy + 2 : h - 1;
    const x0 = cx >= 2 ? cx - 2 : 0;
    const x1 = cx + 2 < w ? cx + 2 : w - 1;
    for (let ny = y0; ny <= y1; ny++) {
      const nRow = ny * w;
      for (let nx = x0; nx <= x1; nx++) {
        if (nx === cx && ny === cy) continue;
        const ni = nRow + nx;
        if (visited[ni]) continue;
        const no = ni * 4;
        if (data[no + 3] < 200) continue;
        const nr = data[no];
        const ng = data[no + 1];
        const nb = data[no + 2];
        const nLum = lumArr[ni];
        if (nLum < bestDarkLum) {
          bestDarkLum = nLum;
          darkR = nr;
          darkG = ng;
          darkB = nb;
          darkFound = true;
        }
        const dSq = (nr - pR) * (nr - pR) + (ng - pG) * (ng - pG) + (nb - pB) * (nb - pB);
        if (dSq > bestPaperDistSq) {
          bestPaperDistSq = dSq;
          solidR = nr;
          solidG = ng;
          solidB = nb;
          solidLum = nLum;
          solidFound = true;
        }
      }
    }
    return {
      darkFound,
      darkR,
      darkG,
      darkB,
      darkLum: bestDarkLum,
      solidFound,
      solidR,
      solidG,
      solidB,
      solidLum,
      solidDistSq: bestPaperDistSq,
    };
  };

  let softAlphaCount = 0;
  let nonZeroFgCount = 0;
  for (let i = 0; i < N; i++) {
    if (visited[i]) continue;
    const a = data[i * 4 + 3];
    if (a > 0) {
      nonZeroFgCount++;
      if (a > 30 && a < 245) softAlphaCount++;
    }
  }
  const isSoftMediaSubject = softAlphaCount / Math.max(1, nonZeroFgCount) > 0.25;

  const unmattePaperBorderPixel = (
    idx: number,
    cx: number,
    cy: number,
    localRef: number,
    pRIn: number,
    pGIn: number,
    pBIn: number,
    newlyCleared: number[] | null,
    protectBlueStroke = false
  ): void => {
    const o = idx * 4;
    const a = data[o + 3];
    if (a === 0) {
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      return;
    }
    if (a < 20) {
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      data[o + 3] = 0;
      if (newlyCleared) newlyCleared.push(idx);
      return;
    }

    if (isSoftMediaSubject) {
      const fg = findBestFgNeighbor(cx, cy, pRIn, pGIn, pBIn);
      if (fg.solidFound) {
        const tAlpha = Math.max(0, Math.min(1, a / 255));
        const blend = 0.25 * (1 - tAlpha) + 0.15;
        data[o] = Math.max(0, Math.min(255, Math.round(data[o] + (fg.solidR - data[o]) * blend)));
        data[o + 1] = Math.max(0, Math.min(255, Math.round(data[o + 1] + (fg.solidG - data[o + 1]) * blend)));
        data[o + 2] = Math.max(0, Math.min(255, Math.round(data[o + 2] + (fg.solidB - data[o + 2]) * blend)));
      }
      return;
    }

    const lum = lumArr[idx];
    const relLum = lum / Math.max(1, localRef);
    if (!protectBlueStroke && relLum > 0.84 && chromaPass[idx]) {
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      data[o + 3] = 0;
      if (newlyCleared) newlyCleared.push(idx);
      return;
    }

    const fg = findBestFgNeighbor(cx, cy, pRIn, pGIn, pBIn);
    const pR = pRIn;
    const pG = pGIn;
    const pB = pBIn;

    if (!protectBlueStroke && relLum > 0.72 && chromaPass[idx]) {
      const strength = Math.max(0, Math.min(1, (0.86 - relLum) / 0.16));
      let cover = Math.max(0.08, strength);
      if (fg.darkFound && localRef > fg.darkLum + 20) {
        cover = Math.max(0.05, Math.min(1, (localRef - lum) / (localRef - fg.darkLum)));
      }
      const newA = Math.round(a * Math.min(strength, cover));
      if (newA <= 4) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        data[o + 3] = 0;
        if (newlyCleared) newlyCleared.push(idx);
        return;
      }
      const invCover = 1 - cover;
      let ur = Math.max(0, Math.min(255, Math.round((data[o] - invCover * pR) / cover)));
      let ug = Math.max(0, Math.min(255, Math.round((data[o + 1] - invCover * pG) / cover)));
      let ub = Math.max(0, Math.min(255, Math.round((data[o + 2] - invCover * pB) / cover)));
      if (fg.darkFound && fg.darkLum < 120 && chromaPass[idx]) {
        const uLum = 0.299 * ur + 0.587 * ug + 0.114 * ub;
        if (uLum > fg.darkLum + 24) {
          ur = fg.darkR;
          ug = fg.darkG;
          ub = fg.darkB;
        }
      }
      data[o] = ur;
      data[o + 1] = ug;
      data[o + 2] = ub;
      data[o + 3] = newA;
    } else if (fg.darkFound && localRef > fg.darkLum + 24 && lum > fg.darkLum + 18 && (chromaPass[idx] || a < 255)) {
      const cover = Math.max(0.08, Math.min(1, (localRef - lum) / (localRef - fg.darkLum)));
      const newA = a === 255 ? Math.round(255 * cover) : a;
      if (newA <= 4) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        data[o + 3] = 0;
        if (newlyCleared) newlyCleared.push(idx);
        return;
      }
      const unmCov = a === 255 ? cover : Math.max(0.12, a / 255);
      const invCov = 1 - unmCov;
      let ur = Math.max(0, Math.min(255, Math.round((data[o] - invCov * pR) / unmCov)));
      let ug = Math.max(0, Math.min(255, Math.round((data[o + 1] - invCov * pG) / unmCov)));
      let ub = Math.max(0, Math.min(255, Math.round((data[o + 2] - invCov * pB) / unmCov)));
      if (fg.darkLum < 120 && chromaPass[idx]) {
        const uLum = 0.299 * ur + 0.587 * ug + 0.114 * ub;
        if (uLum > fg.darkLum + 24) {
          ur = fg.darkR;
          ug = fg.darkG;
          ub = fg.darkB;
        }
      }
      data[o] = ur;
      data[o + 1] = ug;
      data[o + 2] = ub;
      data[o + 3] = newA;
    } else if (fg.solidFound || a < 255) {
      // Colored or pre-translucent border pixels: solve out background/paper color along RGB blend segment
      let solvedCov = a < 255 ? Math.max(0.12, a / 255) : 1;
      let newA = a;
      if (fg.solidFound) {
        const vx = fg.solidR - pR;
        const vy = fg.solidG - pG;
        const vz = fg.solidB - pB;
        const denom = vx * vx + vy * vy + vz * vz;
        if (denom > 18 * 18) {
          const ox = data[o] - pR;
          const oy = data[o + 1] - pG;
          const oz = data[o + 2] - pB;
          const tProj = (ox * vx + oy * vy + oz * vz) / denom;
          const resX = ox - tProj * vx;
          const resY = oy - tProj * vy;
          const resZ = oz - tProj * vz;
          const perpDist = Math.hypot(resX, resY, resZ);
          if (perpDist <= 28 && tProj >= 0.04 && tProj < 0.88) {
            solvedCov = Math.max(0.08, Math.min(1, tProj));
            if (a === 255) newA = Math.round(255 * solvedCov);
            else solvedCov = Math.min(solvedCov, Math.max(0.08, a / 255));
          }
        }
      }
      if (newA <= 4) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        data[o + 3] = 0;
        if (newlyCleared) newlyCleared.push(idx);
        return;
      }
      if (a < 255 || newA < a) {
        const invCov = 1 - solvedCov;
        data[o] = Math.max(0, Math.min(255, Math.round((data[o] - invCov * pR) / solvedCov)));
        data[o + 1] = Math.max(0, Math.min(255, Math.round((data[o + 1] - invCov * pG) / solvedCov)));
        data[o + 2] = Math.max(0, Math.min(255, Math.round((data[o + 2] - invCov * pB) / solvedCov)));
        data[o + 3] = newA;
      }
    }
  };

  const ring1Cleared: number[] = [];
  const ring1Unmatted: number[] = [];
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      if (visited[idx]) continue;

      let neighborRef = 0;
      let neighborCnt = 0;
      let bgSumR = 0;
      let bgSumG = 0;
      let bgSumB = 0;
      let bgRgbCnt = 0;
      for (const ni of [idx - 1, idx + 1, idx - w, idx + w]) {
        if (visited[ni]) {
          const rLum = refLum[ni] || bgLum;
          neighborRef += rLum;
          neighborCnt++;
          if (data[ni * 4 + 3] >= 48) {
            const no = ni * 4;
            bgSumR += data[no];
            bgSumG += data[no + 1];
            bgSumB += data[no + 2];
            bgRgbCnt++;
          }
        }
      }
      if (neighborCnt === 0) continue;

      const avgRef = neighborRef / neighborCnt;
      const pR = bgRgbCnt > 0 ? bgSumR / bgRgbCnt : bgNr * avgRef;
      const pG = bgRgbCnt > 0 ? bgSumG / bgRgbCnt : bgNg * avgRef;
      const pB = bgRgbCnt > 0 ? bgSumB / bgRgbCnt : bgNb * avgRef;
      const prevClearedLen = ring1Cleared.length;
      const prevA = data[idx * 4 + 3];
      unmattePaperBorderPixel(
        idx,
        x,
        y,
        avgRef,
        pR,
        pG,
        pB,
        ring1Cleared,
        protectedBlueMask[idx] === 1
      );
      if (ring1Cleared.length === prevClearedLen && data[idx * 4 + 3] < prevA) {
        ring1Unmatted.push(idx);
      }
    }
  }

  let strippedCount = 0;
  for (let i = 0; i < N; i++) {
    if (visited[i]) {
      const o = i * 4;
      if (data[o + 3] > 0) strippedCount++;
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      data[o + 3] = 0;
    }
  }

  if (ring1Cleared.length > 0 || ring1Unmatted.length > 0) {
    for (let k = 0; k < ring1Cleared.length; k++) {
      const idx = ring1Cleared[k];
      visited[idx] = 1;
      refLum[idx] = refLum[idx] || bgLum;
      strippedCount++;
    }
    const seenRing2 = new Uint8Array(N);
    const ring2Seeds = ring1Cleared.length > 0 ? [...ring1Cleared, ...ring1Unmatted] : ring1Unmatted;
    for (let k = 0; k < ring2Seeds.length; k++) {
      const cIdx = ring2Seeds[k];
      const cx = cIdx % w;
      const cy = (cIdx - cx) / w;
      const localPaper = sampleLocalPaperCeiling(paperMap, cx, cy);
      for (const [nx, ny] of [
        [cx - 1, cy],
        [cx + 1, cy],
        [cx, cy - 1],
        [cx, cy + 1],
      ]) {
        if (nx <= 0 || nx >= w - 1 || ny <= 0 || ny >= h - 1) continue;
        const ni = ny * w + nx;
        if (visited[ni] || seenRing2[ni] || protectedBlueMask[ni]) continue;
        seenRing2[ni] = 1;
        unmattePaperBorderPixel(
          ni,
          nx,
          ny,
          localPaper,
          bgNr * localPaper,
          bgNg * localPaper,
          bgNb * localPaper,
          null
        );
      }
    }
  }

  return strippedCount > 0;
}

// ============================================================================
// STAGE 3: 8-CONNECTED PRIMARY SUBJECT ISOLATION (AUTO SIGNATURE/DATE REMOVAL)
// ============================================================================

interface IsoScratchPool {
  cap: number;
  fg: Uint8Array;
  hDil: Uint8Array;
  bridged: Uint8Array;
  labels: Int32Array;
  queue: Int32Array;
  dist: Int32Array;
}
let _isoScratch: IsoScratchPool | null = null;
function getIsoScratch(N: number): IsoScratchPool {
  if (!_isoScratch || _isoScratch.cap < N) {
    _isoScratch = {
      cap: N,
      fg: new Uint8Array(N),
      hDil: new Uint8Array(N),
      bridged: new Uint8Array(N),
      labels: new Int32Array(N),
      queue: new Int32Array(N),
      dist: new Int32Array(N),
    };
  }
  return _isoScratch;
}

export function isolatePrimarySubjectRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  alphaThreshold = 34
): boolean {
  const N = w * h;
  if (w < 12 || h < 12 || data.length < N * 4) return false;

  const isc = getIsoScratch(N);
  const fg = isc.fg;
  let totalFg = 0;
  for (let i = 0; i < N; i++) {
    if (data[i * 4 + 3] > alphaThreshold) {
      fg[i] = 1;
      totalFg++;
    } else {
      fg[i] = 0;
    }
  }
  if (totalFg < 32) return false;

  const bridgeR = Math.max(1, Math.min(3, Math.round(Math.min(w, h) * 0.004)));
  const hDil = isc.hDil;
  const bridged = isc.bridged;
  if (bridgeR === 1) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      hDil[row] = fg[row] | fg[row + 1];
      const xEnd = w - 1;
      for (let x = 1; x < xEnd; x++) {
        const i = row + x;
        hDil[i] = fg[i - 1] | fg[i] | fg[i + 1];
      }
      hDil[row + xEnd] = fg[row + xEnd - 1] | fg[row + xEnd];
    }
    for (let x = 0; x < w; x++) {
      bridged[x] = hDil[x] | hDil[w + x];
    }
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const i = row + x;
        bridged[i] = hDil[i - w] | hDil[i] | hDil[i + w];
      }
    }
    const lastRow = (h - 1) * w;
    for (let x = 0; x < w; x++) {
      bridged[lastRow + x] = hDil[lastRow - w + x] | hDil[lastRow + x];
    }
  } else {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let hit = 0;
        const x0 = Math.max(0, x - bridgeR);
        const x1 = Math.min(w - 1, x + bridgeR);
        for (let sx = x0; sx <= x1; sx++) {
          if (fg[row + sx]) {
            hit = 1;
            break;
          }
        }
        hDil[row + x] = hit;
      }
    }
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - bridgeR);
      const y1 = Math.min(h - 1, y + bridgeR);
      for (let x = 0; x < w; x++) {
        let hit = 0;
        for (let sy = y0; sy <= y1; sy++) {
          if (hDil[sy * w + x]) {
            hit = 1;
            break;
          }
        }
        bridged[y * w + x] = hit;
      }
    }
  }

  const labels = isc.labels;
  labels.fill(-1, 0, N);
  const queue = isc.queue;
  interface CompStats {
    id: number;
    area: number;
    sumX: number;
    sumY: number;
    minX: number;
    minY: number;
    maxX: number;
    maxY: number;
    sumLum: number;
    sumSat: number;
    sumAlpha: number;
    darkPx: number;
    minDistToPrimary: number;
  }
  const comps: CompStats[] = [];

  for (let i = 0; i < N; i++) {
    if (!bridged[i] || labels[i] !== -1) continue;
    const id = comps.length;
    let qHead = 0;
    let qTail = 0;
    labels[i] = id;
    queue[qTail++] = i;

    let area = 0;
    let sumX = 0;
    let sumY = 0;
    let minX = w;
    let minY = h;
    let maxX = 0;
    let maxY = 0;
    let sumLum = 0;
    let sumSat = 0;
    let sumAlpha = 0;
    let darkPx = 0;

    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % w;
      const cy = (cur - cx) / w;
      if (fg[cur]) {
        const o = cur * 4;
        const r = data[o];
        const g = data[o + 1];
        const b = data[o + 2];
        const a = data[o + 3];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
        const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
        area++;
        sumX += cx;
        sumY += cy;
        sumLum += lum;
        sumSat += mx - mn;
        sumAlpha += a;
        if (lum < 128) darkPx++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;
      }

      const y0 = Math.max(0, cy - 1);
      const y1 = Math.min(h - 1, cy + 1);
      const x0 = Math.max(0, cx - 1);
      const x1 = Math.min(w - 1, cx + 1);
      for (let ny = y0; ny <= y1; ny++) {
        const nRow = ny * w;
        for (let nx = x0; nx <= x1; nx++) {
          const ni = nRow + nx;
          if (bridged[ni] && labels[ni] === -1) {
            labels[ni] = id;
            queue[qTail++] = ni;
          }
        }
      }
    }

    comps.push({
      id,
      area,
      sumX,
      sumY,
      minX,
      minY,
      maxX,
      maxY,
      sumLum,
      sumSat,
      sumAlpha,
      darkPx,
      minDistToPrimary: 1_000_000,
    });
  }

  if (comps.length <= 1) return false;

  let primaryId = 0;
  let bestScore = -1;
  const imgCx = w * 0.5;
  const imgCy = h * 0.5;
  const halfDiag = Math.hypot(imgCx, imgCy) || 1;

  for (const c of comps) {
    if (c.area < 4) continue;
    const cx = c.sumX / c.area;
    const cy = c.sumY / c.area;
    const centerDistNorm = Math.min(1, Math.hypot(cx - imgCx, cy - imgCy) / halfDiag);
    const score = c.area * (1.28 - 0.36 * centerDistNorm);
    if (score > bestScore) {
      bestScore = score;
      primaryId = c.id;
    }
  }

  const primary = comps[primaryId];
  if (!primary || primary.area < 24) return false;
  primary.minDistToPrimary = 0;

  const primarySpan = Math.max(1, primary.maxX - primary.minX + 1, primary.maxY - primary.minY + 1);
  const keepNearRadius = Math.max(8, Math.round(primarySpan * 0.082));
  const distScanRadius = Math.max(keepNearRadius, 14, Math.round(primarySpan * 0.55), 36);

  const dist = isc.dist;
  dist.fill(-1, 0, N);
  let qHead = 0;
  let qTail = 0;
  for (let i = 0; i < N; i++) {
    if (fg[i] && labels[i] === primaryId) {
      dist[i] = 0;
      queue[qTail++] = i;
    }
  }

  while (qHead < qTail) {
    const cur = queue[qHead++];
    const d = dist[cur];
    if (d >= distScanRadius) continue;
    const nd = d + 1;
    const cx = cur % w;
    const cy = (cur - cx) / w;

    const visitNeighbor = (ni: number) => {
      if (dist[ni] !== -1) return;
      dist[ni] = nd;
      if (fg[ni]) {
        const cid = labels[ni];
        if (cid >= 0 && nd < comps[cid].minDistToPrimary) {
          comps[cid].minDistToPrimary = nd;
        }
      }
      queue[qTail++] = ni;
    };

    if (cx > 0) visitNeighbor(cur - 1);
    if (cx + 1 < w) visitNeighbor(cur + 1);
    if (cy > 0) visitNeighbor(cur - w);
    if (cy + 1 < h) visitNeighbor(cur + w);
  }

  const keep = new Uint8Array(comps.length);
  const minSpeckArea = Math.max(10, Math.round(primary.area * 0.0005));
  let prunedAny = false;

  for (const c of comps) {
    if (c.id === primaryId) {
      keep[c.id] = 1;
      continue;
    }
    const cw = c.maxX - c.minX + 1;
    const ch = c.maxY - c.minY + 1;
    const touchesFrameEdge =
      c.minX <= 1 || c.maxX >= w - 2 || c.minY <= 1 || c.maxY >= h - 2;
    const isDeskOrFingerMargin =
      touchesFrameEdge &&
      c.minDistToPrimary > 12 &&
      ((cw >= w * 0.42 && ch <= h * 0.22) ||
        (ch >= h * 0.42 && cw <= w * 0.22) ||
        (Math.min(cw, ch) <= Math.max(18, Math.round(Math.min(w, h) * 0.08)) &&
          (c.maxX <= w * 0.16 || c.minX >= w * 0.84 || c.maxY <= h * 0.14 || c.minY >= h * 0.86)));
    if (isDeskOrFingerMargin) {
      prunedAny = true;
      continue;
    }
    if (c.area >= primary.area * 0.28) {
      keep[c.id] = 1;
      continue;
    }
    const avgLum = c.area > 0 ? c.sumLum / c.area : 255;
    const avgSat = c.area > 0 ? c.sumSat / c.area : 0;
    const avgAlpha = c.area > 0 ? c.sumAlpha / c.area : 0;
    const aspectRatio = Math.max(cw, ch) / Math.max(1, Math.min(cw, ch));
    const isElongatedProp =
      aspectRatio >= 2.2 && (c.darkPx >= 6 || avgSat >= 32);
    const isCloseInkProp =
      c.minDistToPrimary <= 14 && avgLum <= 95;
    const isBorderSliver =
      touchesFrameEdge &&
      c.minDistToPrimary > 5 &&
      Math.min(cw, ch) <= 5 &&
      c.area < primary.area * 0.012 &&
      !(isElongatedProp && c.minDistToPrimary <= Math.max(keepNearRadius, 24)) &&
      !isCloseInkProp;
    const spiralMargin = Math.max(10, Math.round(w * 0.075));
    const isEdgeSpiralRing =
      (c.maxX <= spiralMargin || c.minX >= w - 1 - spiralMargin) &&
      c.minDistToPrimary > 6 &&
      c.area < primary.area * 0.045 &&
      !isElongatedProp &&
      !isCloseInkProp;
    if (isBorderSliver || isEdgeSpiralRing) {
      prunedAny = true;
      continue;
    }
    const isInsidePrimaryBBox =
      c.minX >= primary.minX + 2 &&
      c.maxX <= primary.maxX - 2 &&
      c.minY >= primary.minY + 2 &&
      c.maxY <= primary.maxY - 2;
    const isBrightHalftoneSpeck =
      !isInsidePrimaryBBox &&
      c.darkPx === 0 &&
      avgLum >= 168 &&
      avgSat <= 38 &&
      c.area < Math.max(64, Math.round(primary.area * 0.008));
    const isFaintDetachedSmudge =
      !isInsidePrimaryBBox &&
      avgAlpha <= 115 &&
      c.area <= Math.max(28, Math.round(primary.area * 0.002));
    if (isBrightHalftoneSpeck || isFaintDetachedSmudge) {
      prunedAny = true;
      continue;
    }
    const hasInkOrColorFeature = c.darkPx > 0 || avgSat >= 42 || isInsidePrimaryBBox;
    const propKeepRadius = isElongatedProp
      ? Math.max(keepNearRadius, Math.round(primarySpan * 0.55), 36)
      : isCloseInkProp
      ? Math.max(keepNearRadius, 14)
      : keepNearRadius;
    if (
      c.minDistToPrimary <= propKeepRadius &&
      (c.area >= minSpeckArea || (c.minDistToPrimary <= 4 && hasInkOrColorFeature && c.area >= 4))
    ) {
      keep[c.id] = 1;
      continue;
    }
    if (c.area > 0) prunedAny = true;
  }

  if (!prunedAny) return false;

  for (let i = 0; i < N; i++) {
    const o = i * 4;
    if (data[o + 3] === 0) {
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      continue;
    }
    const cid = labels[i];
    if (cid === -1 || !keep[cid]) {
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      data[o + 3] = 0;
    }
  }

  return true;
}

// ============================================================================
// STAGE 4: GEOMETRIC CLOSED BODY-POCKET CLEANER (ARMPITS / LEGS / CANE GAPS)
// ============================================================================

export interface PaperPocketDebugInfo {
  id: number;
  area: number;
  areaRatio: number;
  cxNorm: number;
  cyNorm: number;
  minYNorm: number;
  maxYNorm: number;
  avgRelLum: number;
  avgSat: number;
  stdDevLum: number;
  thinAirBorderRatio: number;
  cleared: boolean;
  reason: string;
}

interface PocketScratchPool {
  cap: number;
  distToAir: Int16Array;
  queue: Int32Array;
  isCand: Uint8Array;
  relLums: Float32Array;
  visited: Uint8Array;
  clearedMask: Uint8Array;
}
let _pocketScratch: PocketScratchPool | null = null;
function getPocketScratch(N: number): PocketScratchPool {
  if (!_pocketScratch || _pocketScratch.cap < N) {
    _pocketScratch = {
      cap: N,
      distToAir: new Int16Array(N),
      queue: new Int32Array(N),
      isCand: new Uint8Array(N),
      relLums: new Float32Array(N),
      visited: new Uint8Array(N),
      clearedMask: new Uint8Array(N),
    };
  } else {
    _pocketScratch.isCand.fill(0, 0, N);
    _pocketScratch.visited.fill(0, 0, N);
    _pocketScratch.clearedMask.fill(0, 0, N);
  }
  return _pocketScratch;
}

export function cleanClosedBodyPaperPocketsRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  paperMap?: LocalPaperMap | null,
  debugOut?: PaperPocketDebugInfo[]
): number {
  const N = w * h;
  if (w < 24 || h < 24 || data.length < N * 4) return 0;

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  let primaryArea = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (data[(row + x) * 4 + 3] > 64) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        primaryArea++;
      }
    }
  }
  if (primaryArea < 200 || maxX <= minX || maxY <= minY) return 0;

  const psc = getPocketScratch(N);
  const isCand = psc.isCand;
  const relLums = psc.relLums;
  const fallbackCeil = paperMap ? paperMap.borderMedianLum : 236;
  const maxPocketSat = paperMap ? Math.min(26, paperMap.borderSat + 16) : 20;
  let candCount = 0;

  for (let y = minY; y <= maxY; y++) {
    const row = y * w;
    for (let x = minX; x <= maxX; x++) {
      const idx = row + x;
      const o = idx * 4;
      if (data[o + 3] < 140) continue;
      const r = data[o];
      const g = data[o + 1];
      const b = data[o + 2];
      const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
      const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
      if (mx - mn > maxPocketSat) continue;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const ceil = paperMap ? sampleLocalPaperCeiling(paperMap, x, y) : fallbackCeil;
      const relLum = lum / Math.max(1, ceil);
      if (relLum >= 0.785 && lum >= 152) {
        isCand[idx] = 1;
        relLums[idx] = relLum;
        candCount++;
      }
    }
  }

  if (candCount < 36) return 0;

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const charSpan = Math.max(bw, bh);

  const thinAirRad = Math.max(5, Math.min(16, Math.round(charSpan * 0.018)));
  const distToAir = psc.distToAir;
  distToAir.fill(thinAirRad + 2, 0, N);
  const queue = psc.queue;
  let qHead = 0;
  let qTail = 0;

  for (let y = minY; y <= maxY; y++) {
    const row = y * w;
    for (let x = minX; x <= maxX; x++) {
      const idx = row + x;
      if (data[idx * 4 + 3] < 32) {
        distToAir[idx] = 0;
        queue[qTail++] = idx;
      } else if (x === 0 || y === 0 || x === w - 1 || y === h - 1) {
        distToAir[idx] = 1;
        queue[qTail++] = idx;
      }
    }
  }
  for (let x = Math.max(0, minX - 1); x <= Math.min(w - 1, maxX + 1); x++) {
    for (const y of [Math.max(0, minY - 1), Math.min(h - 1, maxY + 1)]) {
      const idx = y * w + x;
      if (data[idx * 4 + 3] < 32 && distToAir[idx] > 0) {
        distToAir[idx] = 0;
        queue[qTail++] = idx;
      }
    }
  }
  for (let y = Math.max(0, minY - 1); y <= Math.min(h - 1, maxY + 1); y++) {
    for (const x of [Math.max(0, minX - 1), Math.min(w - 1, maxX + 1)]) {
      const idx = y * w + x;
      if (data[idx * 4 + 3] < 32 && distToAir[idx] > 0) {
        distToAir[idx] = 0;
        queue[qTail++] = idx;
      }
    }
  }

  while (qHead < qTail) {
    const cur = queue[qHead++];
    const d = distToAir[cur];
    if (d >= thinAirRad) continue;
    const nd = d + 1;
    const cx = cur % w;
    const cy = (cur - cx) / w;

    if (cx > minX && distToAir[cur - 1] > nd) {
      distToAir[cur - 1] = nd;
      queue[qTail++] = cur - 1;
    }
    if (cx < maxX && distToAir[cur + 1] > nd) {
      distToAir[cur + 1] = nd;
      queue[qTail++] = cur + 1;
    }
    if (cy > minY && distToAir[cur - w] > nd) {
      distToAir[cur - w] = nd;
      queue[qTail++] = cur - w;
    }
    if (cy < maxY && distToAir[cur + w] > nd) {
      distToAir[cur + w] = nd;
      queue[qTail++] = cur + w;
    }
  }

  const visited = psc.visited;
  const clearedMask = psc.clearedMask;
  let clearedCount = 0;
  let pocketSeq = 0;
  const pocketIndices: number[] = [];

  for (let y = minY; y <= maxY; y++) {
    const row = y * w;
    for (let x = minX; x <= maxX; x++) {
      const startIdx = row + x;
      if (!isCand[startIdx] || visited[startIdx]) continue;

      pocketIndices.length = 0;
      qHead = 0;
      qTail = 0;
      visited[startIdx] = 1;
      queue[qTail++] = startIdx;

      let sumX = 0;
      let sumY = 0;
      let pMinX = w;
      let pMaxX = 0;
      let pMinY = h;
      let pMaxY = 0;
      let sumRelLum = 0;
      let sumLum = 0;
      let sumLumSq = 0;
      let sumSat = 0;
      let borderPx = 0;
      let thinAirBorderPx = 0;
      let nonCandBorderCnt = 0;
      let nonCandBorderLumSum = 0;
      let nonCandBorderSatSum = 0;

      while (qHead < qTail) {
        const cur = queue[qHead++];
        pocketIndices.push(cur);
        const cx = cur % w;
        const cy = (cur - cx) / w;
        sumX += cx;
        sumY += cy;
        if (cx < pMinX) pMinX = cx;
        if (cx > pMaxX) pMaxX = cx;
        if (cy < pMinY) pMinY = cy;
        if (cy > pMaxY) pMaxY = cy;

        const o = cur * 4;
        const r = data[o];
        const g = data[o + 1];
        const b = data[o + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        const sat = Math.max(r, g, b) - Math.min(r, g, b);
        sumRelLum += relLums[cur];
        sumLum += lum;
        sumLumSq += lum * lum;
        sumSat += sat;

        let isBorder = false;
        const step = (nx: number, ny: number) => {
          if (nx < minX || nx > maxX || ny < minY || ny > maxY) {
            isBorder = true;
            return;
          }
          const ni = ny * w + nx;
          if (!isCand[ni]) {
            isBorder = true;
            const no = ni * 4;
            if (data[no + 3] >= 120) {
              const nr = data[no];
              const ng = data[no + 1];
              const nb = data[no + 2];
              nonCandBorderLumSum += 0.299 * nr + 0.587 * ng + 0.114 * nb;
              nonCandBorderSatSum += Math.max(nr, ng, nb) - Math.min(nr, ng, nb);
              nonCandBorderCnt++;
            }
            return;
          }
          if (!visited[ni]) {
            visited[ni] = 1;
            queue[qTail++] = ni;
          }
        };

        step(cx - 1, cy);
        step(cx + 1, cy);
        step(cx, cy - 1);
        step(cx, cy + 1);

        if (isBorder) {
          borderPx++;
          if (distToAir[cur] <= thinAirRad) {
            thinAirBorderPx++;
          }
        }
      }

      const area = pocketIndices.length;
      const areaRatio = area / primaryArea;
      if (area < 36) continue;

      const pocketW = pMaxX - pMinX + 1;
      const cxNorm = (sumX / area - minX) / bw;
      const cyNorm = (sumY / area - minY) / bh;
      const minYNorm = (pMinY - minY) / bh;
      const maxYNorm = (pMaxY - minY) / bh;
      const avgRelLum = sumRelLum / area;
      const avgLum = sumLum / area;
      const variance = Math.max(0, sumLumSq / area - avgLum * avgLum);
      const stdDevLum = Math.sqrt(variance);
      const avgSat = sumSat / area;
      const thinAirBorderRatio = borderPx > 0 ? thinAirBorderPx / borderPx : 1;
      const avgWallLum = nonCandBorderCnt > 0 ? nonCandBorderLumSum / nonCandBorderCnt : 0;
      const avgWallSat = nonCandBorderCnt > 0 ? nonCandBorderSatSum / nonCandBorderCnt : 0;

      let reason = 'ok';
      let shouldClear = true;

      const isLateralArmpitVoid =
        thinAirBorderRatio <= 0.12 &&
        avgWallLum < 80 &&
        Math.abs(cxNorm - 0.5) > 0.18 &&
        pocketW < bw * 0.28;
      const isCollarShirt =
        cyNorm < 0.46 && Math.abs(cxNorm - 0.5) < 0.16;
      const isCenteredWideGarment =
        Math.abs(cxNorm - 0.5) < 0.18 &&
        pocketW >= bw * 0.28 &&
        thinAirBorderRatio <= 0.12 &&
        maxYNorm <= 0.95 &&
        (minYNorm < 0.62 || pocketW >= bw * 0.62);
      const isGarmentWallInterior =
        Math.abs(cxNorm - 0.5) <= 0.22 &&
        maxYNorm < 0.82;
      const isLightGarment =
        avgSat <= 20 &&
        stdDevLum <= 26 &&
        minYNorm >= 0.25 &&
        !isLateralArmpitVoid &&
        (isCollarShirt || isCenteredWideGarment || isGarmentWallInterior);

      if (cyNorm < 0.34 || minYNorm < 0.25) {
        shouldClear = false;
        reason = 'head-zone';
      } else if (areaRatio < 0.011 || areaRatio > 0.28) {
        shouldClear = false;
        reason = areaRatio < 0.011 ? 'too-small' : 'too-large';
      } else if (isLightGarment) {
        shouldClear = false;
        reason = 'light-garment';
      } else if (avgRelLum < 0.805 || avgSat > 20 || stdDevLum > 26) {
        shouldClear = false;
        reason = 'not-paper-texture';
      } else if (thinAirBorderRatio > 0.22) {
        shouldClear = false;
        reason = 'thin-air-outline';
      } else if ((avgWallSat > 42 && avgWallLum > 115) || (bw > bh * 1.18 && maxYNorm < 0.82)) {
        shouldClear = false;
        reason = 'colored-fur-interior';
      }

      if (debugOut) {
        debugOut.push({
          id: pocketSeq++,
          area,
          areaRatio: Number(areaRatio.toFixed(4)),
          cxNorm: Number(cxNorm.toFixed(3)),
          cyNorm: Number(cyNorm.toFixed(3)),
          minYNorm: Number(minYNorm.toFixed(3)),
          maxYNorm: Number(maxYNorm.toFixed(3)),
          avgRelLum: Number(avgRelLum.toFixed(3)),
          avgSat: Number(avgSat.toFixed(1)),
          stdDevLum: Number(stdDevLum.toFixed(1)),
          thinAirBorderRatio: Number(thinAirBorderRatio.toFixed(3)),
          cleared: shouldClear,
          reason,
        });
      }

      if (!shouldClear) continue;

      clearedCount++;
      const ring1: number[] = [];
      for (let k = 0; k < pocketIndices.length; k++) {
        const idx = pocketIndices[k];
        clearedMask[idx] = 1;
        const o = idx * 4;
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        data[o + 3] = 0;
      }

      const defringePocketNeighbor = (nx: number, ny: number, ceil: number, strength: number) => {
        const ni = ny * w + nx;
        const o = ni * 4;
        const a = data[o + 3];
        const newA = Math.round(a * strength);
        if (newA <= 4) {
          clearedMask[ni] = 1;
          data[o] = 0;
          data[o + 1] = 0;
          data[o + 2] = 0;
          data[o + 3] = 0;
          return;
        }
        let bestLum = 255;
        let fgR = 0;
        let fgG = 0;
        let fgB = 0;
        let fgFound = false;
        for (let dy = -1; dy <= 1; dy++) {
          const sy = ny + dy;
          if (sy < minY || sy > maxY) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const sx = nx + dx;
            if (sx < minX || sx > maxX) continue;
            const si = sy * w + sx;
            if (clearedMask[si]) continue;
            const so = si * 4;
            if (data[so + 3] < 200) continue;
            const sLum = 0.299 * data[so] + 0.587 * data[so + 1] + 0.114 * data[so + 2];
            if (sLum < bestLum) {
              bestLum = sLum;
              fgR = data[so];
              fgG = data[so + 1];
              fgB = data[so + 2];
              fgFound = true;
            }
          }
        }
        const cover = Math.max(0.08, strength);
        const invCov = 1 - cover;
        let ur = Math.max(0, Math.min(255, Math.round((data[o] - invCov * ceil) / cover)));
        let ug = Math.max(0, Math.min(255, Math.round((data[o + 1] - invCov * ceil) / cover)));
        let ub = Math.max(0, Math.min(255, Math.round((data[o + 2] - invCov * ceil) / cover)));
        if (fgFound && bestLum < 120) {
          const uLum = 0.299 * ur + 0.587 * ug + 0.114 * ub;
          if (uLum > bestLum + 24) {
            ur = fgR;
            ug = fgG;
            ub = fgB;
          }
        }
        data[o] = ur;
        data[o + 1] = ug;
        data[o + 2] = ub;
        data[o + 3] = newA;
      };

      for (let k = 0; k < pocketIndices.length; k++) {
        const idx = pocketIndices[k];
        const cx = idx % w;
        const cy = (idx - cx) / w;
        const checkRing1 = (nx: number, ny: number) => {
          if (nx < minX || nx > maxX || ny < minY || ny > maxY) return;
          const ni = ny * w + nx;
          if (clearedMask[ni]) return;
          const o = ni * 4;
          const a = data[o + 3];
          if (a === 0) {
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            return;
          }
          if (a < 24) {
            clearedMask[ni] = 1;
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            data[o + 3] = 0;
            return;
          }
          const r = data[o];
          const g = data[o + 1];
          const b = data[o + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          const sat = Math.max(r, g, b) - Math.min(r, g, b);
          const ceil = paperMap ? sampleLocalPaperCeiling(paperMap, nx, ny) : fallbackCeil;
          const relLum = lum / Math.max(1, ceil);
          if (relLum >= 0.71 && sat < maxPocketSat + 12) {
            clearedMask[ni] = 1;
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            data[o + 3] = 0;
            ring1.push(ni);
          } else if (relLum > 0.62 && sat < maxPocketSat + 12) {
            if (relLum > 0.84) {
              clearedMask[ni] = 1;
              data[o] = 0;
              data[o + 1] = 0;
              data[o + 2] = 0;
              data[o + 3] = 0;
            } else {
              const strength = Math.max(0, Math.min(1, (0.74 - relLum) / 0.16));
              defringePocketNeighbor(nx, ny, ceil, strength);
            }
          }
        };
        checkRing1(cx - 1, cy);
        checkRing1(cx + 1, cy);
        checkRing1(cx, cy - 1);
        checkRing1(cx, cy + 1);
      }

      for (let k = 0; k < ring1.length; k++) {
        const idx = ring1[k];
        const cx = idx % w;
        const cy = (idx - cx) / w;
        const featherRing2 = (nx: number, ny: number) => {
          if (nx < minX || nx > maxX || ny < minY || ny > maxY) return;
          const ni = ny * w + nx;
          if (clearedMask[ni]) return;
          const o = ni * 4;
          const a = data[o + 3];
          if (a === 0) {
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            return;
          }
          if (a < 24) {
            clearedMask[ni] = 1;
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            data[o + 3] = 0;
            return;
          }
          const r = data[o];
          const g = data[o + 1];
          const b = data[o + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          const sat = Math.max(r, g, b) - Math.min(r, g, b);
          const ceil = paperMap ? sampleLocalPaperCeiling(paperMap, nx, ny) : fallbackCeil;
          const relLum = lum / Math.max(1, ceil);
          if (relLum > 0.84 && sat < maxPocketSat + 12) {
            clearedMask[ni] = 1;
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            data[o + 3] = 0;
          } else if (relLum > 0.66 && sat < maxPocketSat + 12) {
            const strength = Math.max(0, Math.min(1, (0.82 - relLum) / 0.18));
            defringePocketNeighbor(nx, ny, ceil, strength);
          }
        };
        featherRing2(cx - 1, cy);
        featherRing2(cx + 1, cy);
        featherRing2(cx, cy - 1);
        featherRing2(cx, cy + 1);
      }
    }
  }

  return clearedCount;
}

// ============================================================================
// STAGE 5: MONOCHROME INK S-CURVE + TIGHT CROP + <2ms DIRECT ARCHETYPE ESTIMATOR
// ============================================================================

export function computeTightForegroundBoundsRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  alphaThreshold = 26
): ForegroundCropBounds {
  const rowCounts = new Int32Array(h);
  const colCounts = new Int32Array(w);
  let totalOpaque = 0;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (data[(row + x) * 4 + 3] > alphaThreshold) {
        rowCounts[y]++;
        colCounts[x]++;
        totalOpaque++;
      }
    }
  }

  if (totalOpaque < 4) {
    return {
      minX: 0,
      minY: 0,
      maxX: Math.max(0, w - 1),
      maxY: Math.max(0, h - 1),
      cropX: 0,
      cropY: 0,
      cropW: w,
      cropH: h,
      empty: true,
    };
  }

  const minBandPx = totalOpaque > 48 ? 2 : 1;

  let minX = 0;
  while (minX < w - 1 && colCounts[minX] < minBandPx) minX++;
  let maxX = w - 1;
  while (maxX > minX && colCounts[maxX] < minBandPx) maxX--;

  let minY = 0;
  while (minY < h - 1 && rowCounts[minY] < minBandPx) minY++;
  let maxY = h - 1;
  while (maxY > minY && rowCounts[maxY] < minBandPx) maxY--;

  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);

  const padX = Math.round(Math.max(bw, bh) * 0.08 + 6);
  const padTop = Math.round(bh * 0.06 + 5);
  const padBottom = Math.round(bh * 0.02 + 2);

  const cropX = Math.max(0, minX - padX);
  const cropY = Math.max(0, minY - padTop);
  const right = Math.min(w, maxX + 1 + padX);
  const bottom = Math.min(h, maxY + 1 + padBottom);
  const cropW = Math.max(1, right - cropX);
  const cropH = Math.max(1, bottom - cropY);

  return {
    minX,
    minY,
    maxX,
    maxY,
    cropX,
    cropY,
    cropW,
    cropH,
    empty: false,
  };
}

export function enhanceInkIllustrationRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number
): boolean {
  const N = w * h;
  if (N < 16 || data.length < N * 4) return false;

  let opaqueCount = 0;
  let satSum = 0;
  const lums: number[] = [];
  const step = Math.max(1, Math.floor(N / 4000));

  for (let i = 0; i < N; i += step) {
    const o = i * 4;
    if (data[o + 3] < 48) continue;
    const r = data[o];
    const g = data[o + 1];
    const b = data[o + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    const sat = Math.max(r, g, b) - Math.min(r, g, b);
    opaqueCount++;
    satSum += sat;
    lums.push(lum);
  }

  if (opaqueCount < 16) return false;
  const avgSat = satSum / opaqueCount;
  if (avgSat >= 20) return false;

  lums.sort((a, b) => a - b);
  const p10Lum = lums[Math.floor(lums.length * 0.1)] ?? 0;
  if (p10Lum <= 42) return false;

  const blackPoint = Math.min(138, Math.max(68, p10Lum + 18));
  const whitePoint = Math.max(202, Math.min(234, lums[Math.floor(lums.length * 0.92)] ?? 225));
  const span = Math.max(40, whitePoint - blackPoint);

  for (let i = 0; i < N; i++) {
    const o = i * 4;
    const a = data[o + 3];
    if (a === 0) {
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      continue;
    }
    if (a < 24) continue;
    const r = data[o];
    const g = data[o + 1];
    const b = data[o + 2];
    const sat = Math.max(r, g, b) - Math.min(r, g, b);
    if (sat >= 34) continue;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;

    if (lum <= blackPoint) {
      const t = Math.max(0, Math.min(1, lum / Math.max(1, blackPoint)));
      const targetLum = 18 + t * t * 24;
      const ratio = targetLum / Math.max(1, lum);
      data[o] = Math.max(16, Math.min(255, Math.round(r * ratio)));
      data[o + 1] = Math.max(15, Math.min(255, Math.round(g * ratio)));
      data[o + 2] = Math.max(14, Math.min(255, Math.round(b * ratio)));
      if (a < 240 && p10Lum > 82) {
        data[o + 3] = Math.min(255, Math.round(a * 1.35));
      }
    } else if (lum >= whitePoint && a >= 220) {
      data[o] = 250;
      data[o + 1] = 248;
      data[o + 2] = 243;
    } else if (a >= 200) {
      const u = (lum - blackPoint) / span;
      const s = u * u * (3 - 2 * u);
      const targetLum = 42 + s * 204;
      const ratio = targetLum / Math.max(1, lum);
      data[o] = Math.max(18, Math.min(252, Math.round(r * ratio)));
      data[o + 1] = Math.max(17, Math.min(250, Math.round(g * ratio)));
      data[o + 2] = Math.max(16, Math.min(246, Math.round(b * ratio)));
    }
  }

  return true;
}

export function boostFaintPencilInkRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number
): boolean {
  const N = w * h;
  if (N < 16 || data.length < N * 4) return false;

  let opaqueCount = 0;
  let satSum = 0;
  const lums: number[] = [];
  const step = Math.max(1, Math.floor(N / 4000));
  for (let i = 0; i < N; i += step) {
    const o = i * 4;
    if (data[o + 3] < 48) continue;
    const r = data[o];
    const g = data[o + 1];
    const b = data[o + 2];
    opaqueCount++;
    satSum += Math.max(r, g, b) - Math.min(r, g, b);
    lums.push(0.299 * r + 0.587 * g + 0.114 * b);
  }
  if (opaqueCount < 16) return false;
  if (satSum / opaqueCount >= 22) return false;
  lums.sort((a, b) => a - b);
  const p10Lum = lums[Math.floor(lums.length * 0.1)] ?? 0;
  if (p10Lum <= 82) return false;
  return enhanceInkIllustrationRGBA(data, w, h);
}

export function erasePaperPocketAtPointRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  startX: number,
  startY: number,
  tolerance = 46
): number {
  const sx = Math.max(0, Math.min(w - 1, Math.round(startX)));
  const sy = Math.max(0, Math.min(h - 1, Math.round(startY)));
  const startIdx = sy * w + sx;
  const so = startIdx * 4;
  if (data[so + 3] < 24) return 0;

  const sr = data[so];
  const sg = data[so + 1];
  const sb = data[so + 2];
  const N = w * h;
  const visited = new Uint8Array(N);
  const queue = new Int32Array(N);
  let qHead = 0;
  let qTail = 0;
  visited[startIdx] = 1;
  queue[qTail++] = startIdx;

  const cleared: number[] = [];
  const maxDistSq = tolerance * tolerance;

  while (qHead < qTail) {
    const cur = queue[qHead++];
    cleared.push(cur);
    const cx = cur % w;
    const cy = (cur - cx) / w;

    const tryStep = (nx: number, ny: number) => {
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) return;
      const ni = ny * w + nx;
      if (visited[ni]) return;
      const o = ni * 4;
      if (data[o + 3] < 24) return;
      const dr = data[o] - sr;
      const dg = data[o + 1] - sg;
      const db = data[o + 2] - sb;
      if (dr * dr + dg * dg + db * db <= maxDistSq) {
        visited[ni] = 1;
        queue[qTail++] = ni;
      }
    };

    tryStep(cx - 1, cy);
    tryStep(cx + 1, cy);
    tryStep(cx, cy - 1);
    tryStep(cx, cy + 1);
  }

  for (let i = 0; i < cleared.length; i++) {
    const o = cleared[i] * 4;
    data[o] = 0;
    data[o + 1] = 0;
    data[o + 2] = 0;
    data[o + 3] = 0;
  }

  for (let i = 0; i < cleared.length; i++) {
    const cur = cleared[i];
    const cx = cur % w;
    const cy = (cur - cx) / w;
    for (const [nx, ny] of [
      [cx - 1, cy],
      [cx + 1, cy],
      [cx, cy - 1],
      [cx, cy + 1],
    ]) {
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
      const ni = ny * w + nx;
      if (visited[ni]) continue;
      const o = ni * 4;
      const a = data[o + 3];
      if (a === 0) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        continue;
      }
      if (a < 24) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
        data[o + 3] = 0;
        continue;
      }
      const dr = data[o] - sr;
      const dg = data[o + 1] - sg;
      const db = data[o + 2] - sb;
      const dist = Math.sqrt(dr * dr + dg * dg + db * db);
      if (dist < tolerance * 1.65) {
        const k = Math.max(0, Math.min(1, (dist - tolerance * 0.7) / (tolerance * 0.95)));
        const newA = Math.round(a * k);
        if (newA <= 4) {
          data[o] = 0;
          data[o + 1] = 0;
          data[o + 2] = 0;
          data[o + 3] = 0;
        } else {
          const cov = Math.max(0.08, k);
          data[o] = Math.max(0, Math.min(255, Math.round((data[o] - (1 - cov) * sr) / cov)));
          data[o + 1] = Math.max(0, Math.min(255, Math.round((data[o + 1] - (1 - cov) * sg) / cov)));
          data[o + 2] = Math.max(0, Math.min(255, Math.round((data[o + 2] - (1 - cov) * sb) / cov)));
          data[o + 3] = newA;
        }
      }
    }
  }

  return cleared.length;
}

export interface OptionalServerMaskMergeOptions {
  /** Alpha/RGBA mask returned by CX43 `/api/boost/segment` (same dimensions or scaled to target) */
  serverMaskRgba: Uint8ClampedArray;
  maskWidth: number;
  maskHeight: number;
  /** Blend factor between local BFS cutout and CX43 ONNX alpha (default 0.85, preserving local sharp ink!) */
  alphaWeight?: number;
}

/**
 * Pure client-side mask merge seam for optional CX43 `/api/boost/segment` foreground masks.
 * Zero network calls; preserves sharp local dark ink (`lum < 85`) inside a `2 px` dilation
 * of the scaled server mask (`alpha > 32`) while clearing exterior clutter outside the mask.
 */
export function mergeOptionalServerSegmentationMaskRGBA(
  localRgba: Uint8ClampedArray,
  w: number,
  h: number,
  opts: OptionalServerMaskMergeOptions
): boolean {
  if (!localRgba || w <= 0 || h <= 0 || localRgba.length < w * h * 4) return false;
  if (
    !opts ||
    !opts.serverMaskRgba ||
    opts.maskWidth <= 0 ||
    opts.maskHeight <= 0 ||
    opts.serverMaskRgba.length < opts.maskWidth * opts.maskHeight * 4
  ) {
    return false;
  }

  const N = w * h;
  const mw = opts.maskWidth;
  const mh = opts.maskHeight;
  const maskRgba = opts.serverMaskRgba;
  const weight = Math.max(
    0,
    Math.min(1, typeof opts.alphaWeight === 'number' && Number.isFinite(opts.alphaWeight) ? opts.alphaWeight : 0.85)
  );

  const scaledAlpha = new Uint8Array(N);
  const maskFg = new Uint8Array(N);
  let maskFgCount = 0;

  if (mw === w && mh === h) {
    for (let i = 0; i < N; i++) {
      const a = maskRgba[i * 4 + 3];
      scaledAlpha[i] = a;
      if (a > 32) {
        maskFg[i] = 1;
        maskFgCount++;
      }
    }
  } else {
    for (let y = 0; y < h; y++) {
      const fy = (y / Math.max(1, h - 1)) * (mh - 1);
      const y0 = Math.floor(fy);
      const y1 = Math.min(mh - 1, y0 + 1);
      const ty = fy - y0;
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const fx = (x / Math.max(1, w - 1)) * (mw - 1);
        const x0 = Math.floor(fx);
        const x1 = Math.min(mw - 1, x0 + 1);
        const tx = fx - x0;
        const a00 = maskRgba[(y0 * mw + x0) * 4 + 3];
        const a10 = maskRgba[(y0 * mw + x1) * 4 + 3];
        const a01 = maskRgba[(y1 * mw + x0) * 4 + 3];
        const a11 = maskRgba[(y1 * mw + x1) * 4 + 3];
        const top = a00 + (a10 - a00) * tx;
        const bot = a01 + (a11 - a01) * tx;
        const a = Math.round(top + (bot - top) * ty);
        const idx = row + x;
        scaledAlpha[idx] = a;
        if (a > 32) {
          maskFg[idx] = 1;
          maskFgCount++;
        }
      }
    }
  }

  if (maskFgCount === 0) return false;

  const hDil = new Uint8Array(N);
  const dilated = new Uint8Array(N);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = x >= 2 ? x - 2 : 0;
      const x1 = x + 2 < w ? x + 2 : w - 1;
      let hit = 0;
      for (let sx = x0; sx <= x1; sx++) {
        if (maskFg[row + sx]) {
          hit = 1;
          break;
        }
      }
      hDil[row + x] = hit;
    }
  }
  for (let y = 0; y < h; y++) {
    const y0 = y >= 2 ? y - 2 : 0;
    const y1 = y + 2 < h ? y + 2 : h - 1;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let hit = 0;
      for (let sy = y0; sy <= y1; sy++) {
        if (hDil[sy * w + x]) {
          hit = 1;
          break;
        }
      }
      dilated[row + x] = hit;
    }
  }

  for (let i = 0; i < N; i++) {
    const o = i * 4;
    const localA = localRgba[o + 3];
    if (localA === 0) {
      localRgba[o] = 0;
      localRgba[o + 1] = 0;
      localRgba[o + 2] = 0;
      continue;
    }
    if (!dilated[i]) {
      localRgba[o] = 0;
      localRgba[o + 1] = 0;
      localRgba[o + 2] = 0;
      localRgba[o + 3] = 0;
      continue;
    }
    const lum = 0.299 * localRgba[o] + 0.587 * localRgba[o + 1] + 0.114 * localRgba[o + 2];
    if (lum < 85 && localA >= 48) {
      continue;
    }
    if (maskFg[i]) {
      const targetA = Math.round(localA * (1 - weight) + Math.min(localA, scaledAlpha[i]) * weight);
      if (targetA <= 4) {
        localRgba[o] = 0;
        localRgba[o + 1] = 0;
        localRgba[o + 2] = 0;
        localRgba[o + 3] = 0;
      } else {
        localRgba[o + 3] = targetA;
      }
    } else {
      localRgba[o] = 0;
      localRgba[o + 1] = 0;
      localRgba[o + 2] = 0;
      localRgba[o + 3] = 0;
    }
  }

  return true;
}

function classifyArchetypeFastRGBA(
  srcData: Uint8ClampedArray,
  srcStrideW: number,
  originX: number,
  originY: number,
  subW: number,
  subH: number,
  anatomy: DrawingAnatomy
): CharacterArchetype {
  const aspectWH = subW / Math.max(1, subH);
  const stepX = Math.max(1, Math.ceil(subW / 48));
  const stepY = Math.max(1, Math.ceil(subH / 48));

  let totalOp = 0;
  let headOp = 0;
  let legLOp = 0;
  let legROp = 0;
  let armLOp = 0;
  let armROp = 0;

  const headMaxY = Math.round(anatomy.headEndV * (subH - 1));
  const hipStartY = Math.round(anatomy.hipV * (subH - 1));
  const midX = Math.round(anatomy.centerX * (subW - 1));
  const shLeftX = Math.round(anatomy.shoulderLeftX * (subW - 1));
  const shRightX = Math.round(anatomy.shoulderRightX * (subW - 1));

  let neckMinRowW = subW;
  let bodyMaxRowW = 1;
  const ny0 = Math.max(0, Math.floor((anatomy.headEndV - 0.06) * subH));
  const ny1 = Math.min(subH - 1, Math.ceil((anatomy.headEndV + 0.06) * subH));
  const by0 = Math.max(0, Math.floor(anatomy.headEndV * subH));
  const by1 = Math.min(subH - 1, Math.ceil(Math.min(0.9, anatomy.groundV - 0.06) * subH));

  for (let ly = 0; ly < subH; ly += stepY) {
    const sy = originY + ly;
    const rowOff = sy * srcStrideW;
    let lx = subW;
    let rx = -1;
    for (let x = 0; x < subW; x += stepX) {
      const a = srcData[(rowOff + originX + x) * 4 + 3];
      if (a <= 28) continue;
      totalOp++;
      if (x < lx) lx = x;
      if (x > rx) rx = x;
      if (ly <= headMaxY) headOp++;
      else if (ly >= hipStartY) {
        if (x < midX) legLOp++;
        else legROp++;
      } else {
        if (x < shLeftX) armLOp++;
        else if (x > shRightX) armROp++;
      }
    }
    if (rx > lx && ly >= ny0 && ly <= by1) {
      const rw = rx - lx;
      if (ly <= ny1 && rw < neckMinRowW) neckMinRowW = rw;
      if (ly >= by0 && rw > bodyMaxRowW) bodyMaxRowW = rw;
    }
  }

  const safeTot = Math.max(1, totalOp);
  if (aspectWH > 1.22 && anatomy.bipedal) return 'quadruped';

  const hasRealLegs =
    anatomy.bipedal &&
    legLOp / safeTot > 0.012 &&
    legROp / safeTot > 0.012 &&
    headOp / safeTot > 0.035;

  const hasRealNeckNarrowing = neckMinRowW < bodyMaxRowW * 0.66;
  const hasDressHumanoidSilhouette =
    !anatomy.bipedal &&
    aspectWH <= 1.22 &&
    hasRealNeckNarrowing &&
    headOp / safeTot > 0.035 &&
    armLOp / safeTot > 0.012 &&
    armROp / safeTot > 0.012 &&
    anatomy.handRightX - anatomy.handLeftX > 0.56;

  if ((hasRealLegs || hasDressHumanoidSilhouette) && aspectWH <= 1.22) {
    return 'humanoid';
  }
  return 'floater';
}

function computeFastSubsampledBoundsRGBA(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  alphaThreshold = 26
): ForegroundCropBounds {
  const stepX = Math.max(1, Math.ceil(w / 48));
  const stepY = Math.max(1, Math.ceil(h / 48));
  if (stepX === 1 && stepY === 1) {
    return computeTightForegroundBoundsRGBA(data, w, h, alphaThreshold);
  }

  let coarseMinX = w;
  let coarseMaxX = -1;
  let coarseMinY = h;
  let coarseMaxY = -1;
  let coarseHits = 0;

  for (let y = 0; y < h; y += stepY) {
    const yEnd = Math.min(h, y + stepY);
    for (let x = 0; x < w; x += stepX) {
      const xEnd = Math.min(w, x + stepX);
      let cellMaxAlpha = 0;
      for (let cy = y; cy < yEnd; cy++) {
        const row = cy * w;
        for (let cx = x; cx < xEnd; cx++) {
          const a = data[(row + cx) * 4 + 3];
          if (a > cellMaxAlpha) cellMaxAlpha = a;
        }
      }
      if (cellMaxAlpha > alphaThreshold) {
        if (x < coarseMinX) coarseMinX = x;
        if (xEnd - 1 > coarseMaxX) coarseMaxX = xEnd - 1;
        if (y < coarseMinY) coarseMinY = y;
        if (yEnd - 1 > coarseMaxY) coarseMaxY = yEnd - 1;
        coarseHits++;
      }
    }
  }

  if (coarseHits < 2 || coarseMaxX < coarseMinX || coarseMaxY < coarseMinY) {
    return computeTightForegroundBoundsRGBA(data, w, h, alphaThreshold);
  }

  const scanX0 = Math.max(0, coarseMinX);
  const scanX1 = Math.min(w - 1, coarseMaxX);
  const scanY0 = Math.max(0, coarseMinY);
  const scanY1 = Math.min(h - 1, coarseMaxY);

  let minX = scanX0;
  let maxX = scanX1;
  let minY = scanY0;
  let maxY = scanY1;

  for (let y = scanY0; y <= scanY1; y++) {
    const row = y * w;
    let rowHit = false;
    for (let x = scanX0; x <= scanX1; x++) {
      if (data[(row + x) * 4 + 3] > alphaThreshold) {
        rowHit = true;
        break;
      }
    }
    if (rowHit) {
      minY = y;
      break;
    }
  }
  for (let y = scanY1; y >= minY; y--) {
    const row = y * w;
    let rowHit = false;
    for (let x = scanX0; x <= scanX1; x++) {
      if (data[(row + x) * 4 + 3] > alphaThreshold) {
        rowHit = true;
        break;
      }
    }
    if (rowHit) {
      maxY = y;
      break;
    }
  }
  for (let x = scanX0; x <= scanX1; x++) {
    let colHit = false;
    for (let y = minY; y <= maxY; y++) {
      if (data[(y * w + x) * 4 + 3] > alphaThreshold) {
        colHit = true;
        break;
      }
    }
    if (colHit) {
      minX = x;
      break;
    }
  }
  for (let x = scanX1; x >= minX; x--) {
    let colHit = false;
    for (let y = minY; y <= maxY; y++) {
      if (data[(y * w + x) * 4 + 3] > alphaThreshold) {
        colHit = true;
        break;
      }
    }
    if (colHit) {
      maxX = x;
      break;
    }
  }

  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const padX = Math.round(Math.max(bw, bh) * 0.08 + 6);
  const padTop = Math.round(bh * 0.06 + 5);
  const padBottom = Math.round(bh * 0.02 + 2);

  const cropX = Math.max(0, minX - padX);
  const cropY = Math.max(0, minY - padTop);
  const right = Math.min(w, maxX + 1 + padX);
  const bottom = Math.min(h, maxY + 1 + padBottom);
  const cropW = Math.max(1, right - cropX);
  const cropH = Math.max(1, bottom - cropY);

  return {
    minX,
    minY,
    maxX,
    maxY,
    cropX,
    cropY,
    cropW,
    cropH,
    empty: false,
  };
}

let _fastSubRgbaScratch: Uint8ClampedArray | null = null;
function analyzeSubrectAnatomyFast(
  srcData: Uint8ClampedArray,
  srcStrideW: number,
  originX: number,
  originY: number,
  subW: number,
  subH: number
): DrawingAnatomy {
  const subStep = Math.max(1, Math.ceil(Math.max(subW, subH) / 48));
  const aw = Math.max(8, Math.ceil(subW / subStep));
  const ah = Math.max(8, Math.ceil(subH / subStep));
  const need = aw * ah * 4;
  if (!_fastSubRgbaScratch || _fastSubRgbaScratch.length < need) {
    _fastSubRgbaScratch = new Uint8ClampedArray(need);
  }
  const subRgba = _fastSubRgbaScratch.subarray(0, need);
  if (subStep === 1 && (srcData.byteOffset & 3) === 0) {
    const src32 = new Uint32Array(srcData.buffer, srcData.byteOffset, srcData.byteLength >> 2);
    const dst32 = new Uint32Array(subRgba.buffer, subRgba.byteOffset, aw * ah);
    for (let ay = 0; ay < ah; ay++) {
      const sy = originY + Math.min(subH - 1, ay);
      const sRow = sy * srcStrideW;
      const dRow = ay * aw;
      for (let ax = 0; ax < aw; ax++) {
        dst32[dRow + ax] = src32[sRow + originX + Math.min(subW - 1, ax)];
      }
    }
  } else {
    for (let ay = 0; ay < ah; ay++) {
      const sy0 = Math.min(subH - 1, ay * subStep);
      const sy1 = Math.min(subH, sy0 + subStep);
      const dRow = ay * aw;
      for (let ax = 0; ax < aw; ax++) {
        const sx0 = Math.min(subW - 1, ax * subStep);
        const sx1 = Math.min(subW, sx0 + subStep);
        let bestOff = ((originY + sy0) * srcStrideW + (originX + sx0)) * 4;
        if (subStep > 1) {
          let bestAlpha = -1;
          let bestLum = 256;
          for (let ly = sy0; ly < sy1; ly++) {
            const sRow = (originY + ly) * srcStrideW;
            for (let lx = sx0; lx < sx1; lx++) {
              const o = (sRow + originX + lx) * 4;
              const a = srcData[o + 3];
              if (a > bestAlpha) {
                bestAlpha = a;
                bestLum = 0.299 * srcData[o] + 0.587 * srcData[o + 1] + 0.114 * srcData[o + 2];
                bestOff = o;
              } else if (a === bestAlpha && a > 0) {
                const lum = 0.299 * srcData[o] + 0.587 * srcData[o + 1] + 0.114 * srcData[o + 2];
                if (lum < bestLum) {
                  bestLum = lum;
                  bestOff = o;
                }
              }
            }
          }
        }
        const dOff = (dRow + ax) * 4;
        subRgba[dOff] = srcData[bestOff];
        subRgba[dOff + 1] = srcData[bestOff + 1];
        subRgba[dOff + 2] = srcData[bestOff + 2];
        subRgba[dOff + 3] = srcData[bestOff + 3];
      }
    }
  }
  return analyzeDrawingAnatomyFromPixels(subRgba, aw, ah);
}

export function prepareCharacterCanvas(
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap,
  opts?: PrepareCharacterOptions
): PreparedCharacterResult {
  const maxDim = Math.max(32, Math.min(4096, opts?.maxDim ?? 768));
  const rawW =
    'naturalWidth' in source && source.naturalWidth > 0
      ? source.naturalWidth
      : source.width || 512;
  const rawH =
    'naturalHeight' in source && source.naturalHeight > 0
      ? source.naturalHeight
      : source.height || 512;

  if (
    rawW > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    rawH > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    rawW * rawH > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
  ) {
    throw new MediaIntakeError(
      'DIMENSIONS_EXCEEDED',
      'intakeErrDimensionsExceeded',
      `Character source dimensions (${rawW}x${rawH}) exceed safe limit (${DEFAULT_MAX_INTAKE_IMAGE_DIMENSION}px / ${DEFAULT_MAX_INTAKE_IMAGE_PIXELS}px).`,
      { width: rawW, height: rawH }
    );
  }

  const scale = Math.min(1, maxDim / Math.max(1, rawW, rawH));
  const sw = Math.max(32, Math.round(rawW * scale));
  const sh = Math.max(32, Math.round(rawH * scale));

  const sourceAsCanvas =
    'getContext' in source && typeof (source as HTMLCanvasElement).getContext === 'function'
      ? (source as HTMLCanvasElement)
      : null;

  // ZERO-DRAWIMAGE FAST PATH when pixel-mutating stages are disabled (`stripPaper === false`)
  if (opts?.stripPaper === false && sourceAsCanvas && sw === rawW && sh === rawH) {
    const sctx = sourceAsCanvas.getContext('2d', { willReadFrequently: true });
    if (sctx) {
      const srcData = sctx.getImageData(0, 0, sw, sh).data;
      const bounds = computeFastSubsampledBoundsRGBA(srcData, sw, sh);
      if (bounds.empty) {
        bumpCanvasRevision(sourceAsCanvas);
        return {
          canvas: sourceAsCanvas,
          width: sw,
          height: sh,
          anatomy: defaultDrawingAnatomy(),
          archetype: 'floater',
          strippedPaper: false,
          isolatedPrimary: false,
          cleanedPockets: 0,
          boostedPencil: false,
          cropped: false,
          empty: true,
        };
      }

      const significantCrop =
        bounds.cropW < sw * 0.96 ||
        bounds.cropH < sh * 0.96 ||
        bounds.cropX > 4 ||
        bounds.cropY > 4;

      const anatomy = analyzeSubrectAnatomyFast(
        srcData,
        sw,
        significantCrop ? bounds.cropX : 0,
        significantCrop ? bounds.cropY : 0,
        significantCrop ? bounds.cropW : sw,
        significantCrop ? bounds.cropH : sh
      );
      const archetype = classifyArchetypeFastRGBA(
        srcData,
        sw,
        significantCrop ? bounds.cropX : 0,
        significantCrop ? bounds.cropY : 0,
        significantCrop ? bounds.cropW : sw,
        significantCrop ? bounds.cropH : sh,
        anatomy
      );

      if (!significantCrop) {
        bumpCanvasRevision(sourceAsCanvas);
        return {
          canvas: sourceAsCanvas,
          width: sw,
          height: sh,
          anatomy,
          archetype,
          strippedPaper: false,
          isolatedPrimary: false,
          cleanedPockets: 0,
          boostedPencil: false,
          cropped: false,
          empty: false,
        };
      }

      const outW = Math.max(48, bounds.cropW);
      const outH = Math.max(48, bounds.cropH);
      const out = document.createElement('canvas');
      out.width = outW;
      out.height = outH;
      const octx = out.getContext('2d', { willReadFrequently: true })!;
      if (outW === bounds.cropW && outH === bounds.cropH) {
        const outImg = octx.createImageData(outW, outH);
        const dstData = outImg.data;
        const rowBytes = outW * 4;
        for (let y = 0; y < outH; y++) {
          const srcOff = ((bounds.cropY + y) * sw + bounds.cropX) * 4;
          dstData.set(srcData.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
        }
        octx.putImageData(outImg, 0, 0);
      } else {
        octx.drawImage(
          sourceAsCanvas,
          bounds.cropX,
          bounds.cropY,
          bounds.cropW,
          bounds.cropH,
          0,
          0,
          outW,
          outH
        );
      }
      bumpCanvasRevision(out);
      return {
        canvas: out,
        width: outW,
        height: outH,
        anatomy,
        archetype,
        strippedPaper: false,
        isolatedPrimary: false,
        cleanedPockets: 0,
        boostedPencil: false,
        cropped: true,
        empty: false,
      };
    }
  }

  const work = document.createElement('canvas');
  work.width = sw;
  work.height = sh;
  const wctx = work.getContext('2d', { willReadFrequently: true })!;
  let im: ImageData;
  if (sourceAsCanvas && sw === rawW && sh === rawH) {
    const sctx = sourceAsCanvas.getContext('2d', { willReadFrequently: true });
    if (sctx) {
      const sIm = sctx.getImageData(0, 0, sw, sh);
      im = wctx.createImageData(sw, sh);
      im.data.set(sIm.data);
    } else {
      wctx.drawImage(source, 0, 0, sw, sh);
      im = wctx.getImageData(0, 0, sw, sh);
    }
  } else {
    wctx.drawImage(source, 0, 0, sw, sh);
    im = wctx.getImageData(0, 0, sw, sh);
  }
  const paperMapHolder: { map: LocalPaperMap | null } = { map: null };

  const strippedPaper =
    opts?.stripPaper !== false
      ? stripPaperBackgroundBfsRGBA(im.data, sw, sh, paperMapHolder)
      : false;

  const isolatedPrimary =
    strippedPaper && opts?.isolateSubject !== false
      ? isolatePrimarySubjectRGBA(im.data, sw, sh)
      : false;

  const cleanedPockets =
    strippedPaper && opts?.cleanPockets !== false
      ? cleanClosedBodyPaperPocketsRGBA(im.data, sw, sh, paperMapHolder.map)
      : 0;

  const boostedPencil =
    strippedPaper && opts?.enhanceInk !== false
      ? enhanceInkIllustrationRGBA(im.data, sw, sh)
      : false;

  if (strippedPaper || isolatedPrimary || cleanedPockets > 0) {
    const d = im.data;
    for (let o = 0; o + 3 < d.length; o += 4) {
      if (d[o + 3] === 0) {
        d[o] = 0;
        d[o + 1] = 0;
        d[o + 2] = 0;
      }
    }
  }

  const bounds = computeFastSubsampledBoundsRGBA(im.data, sw, sh);
  if (bounds.empty) {
    wctx.putImageData(im, 0, 0);
    bumpCanvasRevision(work);
    return {
      canvas: work,
      width: sw,
      height: sh,
      anatomy: defaultDrawingAnatomy(),
      archetype: 'floater',
      strippedPaper,
      isolatedPrimary,
      cleanedPockets,
      boostedPencil,
      cropped: false,
      empty: true,
    };
  }

  const significantCrop =
    bounds.cropW < sw * 0.96 ||
    bounds.cropH < sh * 0.96 ||
    bounds.cropX > 4 ||
    bounds.cropY > 4;

  let finalCanvas = work;
  let anatomy: DrawingAnatomy;
  let archetype: CharacterArchetype;

  if (significantCrop) {
    const outW = Math.max(48, bounds.cropW);
    const outH = Math.max(48, bounds.cropH);
    const out = document.createElement('canvas');
    out.width = outW;
    out.height = outH;
    const octx = out.getContext('2d', { willReadFrequently: true })!;
    if (outW === bounds.cropW && outH === bounds.cropH) {
      const outImg = octx.createImageData(outW, outH);
      const dstData = outImg.data;
      const rowBytes = outW * 4;
      for (let y = 0; y < outH; y++) {
        const srcOff = ((bounds.cropY + y) * sw + bounds.cropX) * 4;
        dstData.set(im.data.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
      }
      octx.putImageData(outImg, 0, 0);
      anatomy = analyzeSubrectAnatomyFast(
        im.data,
        sw,
        bounds.cropX,
        bounds.cropY,
        bounds.cropW,
        bounds.cropH
      );
      archetype = classifyArchetypeFastRGBA(
        im.data,
        sw,
        bounds.cropX,
        bounds.cropY,
        bounds.cropW,
        bounds.cropH,
        anatomy
      );
    } else {
      wctx.putImageData(im, 0, 0);
      octx.drawImage(
        work,
        bounds.cropX,
        bounds.cropY,
        bounds.cropW,
        bounds.cropH,
        0,
        0,
        outW,
        outH
      );
      anatomy = analyzeCanvasAnatomy(out);
      const fData = octx.getImageData(0, 0, outW, outH).data;
      archetype = classifyArchetypeFastRGBA(fData, outW, 0, 0, outW, outH, anatomy);
    }
    finalCanvas = out;
    releaseCanvasMemory(work);
  } else {
    wctx.putImageData(im, 0, 0);
    anatomy = analyzeSubrectAnatomyFast(im.data, sw, 0, 0, sw, sh);
    archetype = classifyArchetypeFastRGBA(im.data, sw, 0, 0, sw, sh, anatomy);
  }

  bumpCanvasRevision(finalCanvas);

  return {
    canvas: finalCanvas,
    width: finalCanvas.width,
    height: finalCanvas.height,
    anatomy,
    archetype,
    strippedPaper,
    isolatedPrimary,
    cleanedPockets,
    boostedPencil,
    cropped: significantCrop,
    empty: false,
  };
}

// ============================================================================
// REVISION-SAFE RIG PACK CACHE (SYNC PEEK + WORKER ASYNC + LEGACY SYNC FALLBACK)
// ============================================================================

interface CachedRigEntry {
  w: number;
  h: number;
  rev: number;
  pack: RiggedCharacterPack;
}

interface InflightRigEntry {
  w: number;
  h: number;
  rev: number;
  promise: Promise<RiggedCharacterPack>;
}

export interface PrepareCharacterFromBlobOptions extends PrepareCharacterOptions {
  maxBytes?: number;
  maxPixels?: number;
  signal?: AbortSignal;
}

/**
 * Validated Blob-to-Character pipeline: verifies magic bytes & header bounds (`0 ms` bomb/XSS guard),
 * decodes onto a bounded canvas, executes 5-stage character extraction, and zeroes any superseded canvas.
 */
export async function prepareCharacterFromBlob(
  fileOrBlob: Blob,
  opts?: PrepareCharacterFromBlobOptions
): Promise<PreparedCharacterResult & { header: ValidatedImageHeader }> {
  const maxDim = Math.max(32, Math.min(4096, opts?.maxDim ?? 768));
  const header = await sniffAndValidateImageHeader(fileOrBlob, {
    maxBytes: opts?.maxBytes,
    maxDimension: DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
    maxPixels: opts?.maxPixels ?? DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
    signal: opts?.signal,
  });
  const decoded = await decodeValidatedImageToCanvas(fileOrBlob, {
    maxDimension: maxDim,
    maxBytes: opts?.maxBytes,
    maxPixels: opts?.maxPixels,
    signal: opts?.signal,
  } satisfies DecodeValidatedImageOptions);
  try {
    const prepared = prepareCharacterCanvas(decoded.canvas, { ...opts, maxDim });
    if (prepared.canvas !== decoded.canvas) {
      releaseCanvasMemory(decoded.canvas);
    }
    return { ...prepared, header };
  } catch (err) {
    releaseCanvasMemory(decoded.canvas);
    throw err;
  }
}

let _rigPackCache = new WeakMap<HTMLCanvasElement | ImageBitmap, CachedRigEntry>();
let _inflightRigPackCache = new WeakMap<HTMLCanvasElement | ImageBitmap, InflightRigEntry>();
let _rigCacheEpoch = 0;

function normalizeRigSourceToCanvas(source: HTMLCanvasElement | ImageBitmap): HTMLCanvasElement {
  const sw = Math.max(16, source.width || 16);
  const sh = Math.max(16, source.height || 16);
  if (
    sw > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    sh > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    sw * sh > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
  ) {
    throw new MediaIntakeError(
      'DIMENSIONS_EXCEEDED',
      'intakeErrDimensionsExceeded',
      `Rig source dimensions (${sw}x${sh}) exceed safe limit.`,
      { width: sw, height: sh }
    );
  }
  if (
    typeof HTMLCanvasElement !== 'undefined' &&
    source instanceof HTMLCanvasElement &&
    sw <= 2048 &&
    sh <= 2048
  ) {
    return source;
  }
  if (
    typeof HTMLCanvasElement === 'undefined' &&
    'getContext' in source &&
    typeof (source as HTMLCanvasElement).getContext === 'function' &&
    sw <= 2048 &&
    sh <= 2048
  ) {
    return source as HTMLCanvasElement;
  }
  const scale = Math.min(1, 768 / Math.max(sw, sh));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(32, Math.round(sw * scale));
  canvas.height = Math.max(32, Math.round(sh * scale));
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

export function peekCachedRigPack(
  source: HTMLCanvasElement | ImageBitmap | null | undefined
): RiggedCharacterPack | null {
  if (!source) return null;
  const sw = Math.max(16, source.width || 16);
  const sh = Math.max(16, source.height || 16);
  const rev = getCanvasRevision(source);
  const cached = _rigPackCache.get(source);
  if (cached && cached.w === sw && cached.h === sh && cached.rev === rev) {
    return cached.pack;
  }
  return null;
}

export async function ensureCachedRigPackAsync(
  source: HTMLCanvasElement | ImageBitmap,
  opts?: BuildRigPackOptions
): Promise<RiggedCharacterPack> {
  const hasCustomMeshOverrides = Boolean(opts?.creatureClass || opts?.meshOptions);
  const sw = Math.max(16, source.width || 16);
  const sh = Math.max(16, source.height || 16);
  const rev = getCanvasRevision(source);
  const epochSnap = _rigCacheEpoch;

  if (!hasCustomMeshOverrides) {
    const hit = peekCachedRigPack(source);
    if (hit) return hit;

    const inflight = _inflightRigPackCache.get(source);
    if (inflight && inflight.w === sw && inflight.h === sh && inflight.rev === rev) {
      return inflight.promise;
    }
  }

  const runPromise = (async (): Promise<RiggedCharacterPack> => {
    const canvas = normalizeRigSourceToCanvas(source);
    const anatomy = analyzeCanvasAnatomy(canvas);
    const pack = await buildRiggedCharacterPackAsync(canvas, anatomy, opts);
    if (!hasCustomMeshOverrides && _rigCacheEpoch === epochSnap) {
      const latestRev = getCanvasRevision(source);
      const storeRev = latestRev === rev ? rev : latestRev;
      _rigPackCache.set(source, { w: sw, h: sh, rev: storeRev, pack });
      if (canvas !== source) {
        _rigPackCache.set(canvas, {
          w: canvas.width,
          h: canvas.height,
          rev: getCanvasRevision(canvas),
          pack,
        });
      }
    }
    return pack;
  })();

  if (!hasCustomMeshOverrides) {
    _inflightRigPackCache.set(source, { w: sw, h: sh, rev, promise: runPromise });
    try {
      return await runPromise;
    } finally {
      if (_rigCacheEpoch === epochSnap) {
        const cur = _inflightRigPackCache.get(source);
        if (cur && cur.promise === runPromise) {
          _inflightRigPackCache.delete(source);
        }
      }
    }
  }

  return runPromise;
}

export function getOrBuildCachedRigPack(
  source: HTMLCanvasElement | ImageBitmap
): RiggedCharacterPack {
  const hit = peekCachedRigPack(source);
  if (hit) return hit;

  const sw = Math.max(16, source.width || 16);
  const sh = Math.max(16, source.height || 16);
  const rev = getCanvasRevision(source);
  const canvas = normalizeRigSourceToCanvas(source);
  const anatomy = analyzeCanvasAnatomy(canvas);
  const pack = buildRiggedCharacterPack(canvas, anatomy);
  _rigPackCache.set(source, { w: sw, h: sh, rev, pack });
  if (canvas !== source) {
    _rigPackCache.set(canvas, {
      w: canvas.width,
      h: canvas.height,
      rev: getCanvasRevision(canvas),
      pack,
    });
  }
  return pack;
}

/**
 * Purges WeakMap rig-pack caches and pooled BFS scratch typed-arrays across session transitions (`VETO-S2-12`).
 */
export function disposeCharacterIntakeCaches(): void {
  _rigCacheEpoch += 1;
  _rigPackCache = new WeakMap<HTMLCanvasElement | ImageBitmap, CachedRigEntry>();
  _inflightRigPackCache = new WeakMap<HTMLCanvasElement | ImageBitmap, InflightRigEntry>();
  _stripScratch = null;
  _isoScratch = null;
  _pocketScratch = null;
  _fastSubRgbaScratch = null;
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  disposeCharacterIntakeCaches();
});

export const MAX_GUIDED_PART_PINS = 32;

export interface GuidedPartPin {
  id?: string;
  partLabel: string;
  label?: string;
  xNorm: number;
  yNorm: number;
}

export type GuidedPartPinInput = Partial<GuidedPartPin> & {
  partLabel?: string;
  label?: string;
};

export interface GuidedLayerOrderPair {
  front: string;
  back: string;
}

export function normalizeGuidedPartPins(
  pins: readonly GuidedPartPinInput[] | null | undefined,
  maxPins = MAX_GUIDED_PART_PINS
): GuidedPartPin[] {
  if (!Array.isArray(pins) || pins.length === 0) return [];
  const cap = Math.max(0, Math.min(MAX_GUIDED_PART_PINS, Math.floor(maxPins)));
  const out: GuidedPartPin[] = [];
  for (let i = 0; i < pins.length && out.length < cap; i++) {
    const p = pins[i];
    if (!p) continue;
    const rawLabel =
      typeof p.partLabel === 'string' && p.partLabel.trim().length > 0
        ? p.partLabel
        : typeof p.label === 'string'
          ? p.label
          : '';
    const label = rawLabel.trim();
    if (!label) continue;
    const xRaw = typeof p.xNorm === 'number' && Number.isFinite(p.xNorm) ? p.xNorm : 0.5;
    const yRaw = typeof p.yNorm === 'number' && Number.isFinite(p.yNorm) ? p.yNorm : 0.5;
    out.push({
      ...(typeof p.id === 'string' && p.id.trim().length > 0 ? { id: p.id.trim() } : {}),
      partLabel: label,
      label,
      xNorm: Math.max(0, Math.min(1, xRaw)),
      yNorm: Math.max(0, Math.min(1, yRaw)),
    });
  }
  return out;
}

export function remapGuidedPartPinsToCropBounds(
  pins: readonly GuidedPartPinInput[] | null | undefined,
  bounds: ForegroundCropBounds,
  sourceWidth: number,
  sourceHeight: number
): GuidedPartPin[] {
  const normalized = normalizeGuidedPartPins(pins);
  if (normalized.length === 0 || bounds.empty || sourceWidth <= 0 || sourceHeight <= 0) {
    return normalized;
  }
  const cw = Math.max(1, bounds.cropW);
  const ch = Math.max(1, bounds.cropH);
  return normalized.map((p) => {
    const px = p.xNorm * sourceWidth;
    const py = p.yNorm * sourceHeight;
    return {
      ...(p.id ? { id: p.id } : {}),
      partLabel: p.partLabel,
      label: p.label ?? p.partLabel,
      xNorm: Math.max(0, Math.min(1, (px - bounds.cropX) / cw)),
      yNorm: Math.max(0, Math.min(1, (py - bounds.cropY) / ch)),
    };
  });
}

import type { DrawingAnatomy } from './cartoonMotionEngine';
import type { UniversalCreatureClass } from './conformingMeshEngine';

/**
 * INKTROPE V4.5 Zero-Click Auto-Rig Setup, Medial-Axis & Appendage Analyzer
 * -------------------------------------------------------------------------
 * Pure topological leaf module in `mesh-topology-core`:
 *  - ZERO static value imports (`import type` only -> Tarjan SCC === 0, 0 chunk cycles)
 *  - Exact L2 Felzenszwalb-Huttenlocher 1D/2D EDT on downsampled alpha (`maxDim <= 160`)
 *  - Ridge maxima + 1px 8-connected Zhang-Suen skeleton preserving endpoints & junctions
 *  - Automatic secondary soft appendages (`hair`, `cape`, `scarf`, `tail`, `ear`, `ribbon`)
 *    driven by canonical `SECONDARY_CHAIN_MATERIAL_PRESETS` (Single Source of Truth)
 *  - Rigid handheld prop detection, body collision capsules, joint limits,
 *    creature-accurate interactive pin specs, Rig Quality Score (`0..100`),
 *    and humanoid `DrawingAnatomy` landmark refinement.
 *  - Budget: <= 8 ms on 200x240, < 1.5 MB transient typed arrays, 0 <canvas> allocations.
 */

export type SecondaryChainMaterial = 'hair' | 'cape' | 'scarf' | 'tail' | 'ear' | 'ribbon';

/** Single Source of Truth (SSoT) imported downward by verletPhysics.ts (webgl-raster-core) */
export const SECONDARY_CHAIN_MATERIAL_PRESETS: Record<
  SecondaryChainMaterial,
  { stiffness: number; damping: number; gravityScale: number; mass: number }
> = {
  hair: { stiffness: 0.58, damping: 0.10, gravityScale: 0.85, mass: 0.70 },
  cape: { stiffness: 0.42, damping: 0.07, gravityScale: 1.00, mass: 1.25 },
  scarf: { stiffness: 0.35, damping: 0.06, gravityScale: 0.80, mass: 0.80 },
  tail: { stiffness: 0.72, damping: 0.12, gravityScale: 0.55, mass: 1.00 },
  ear: { stiffness: 0.80, damping: 0.15, gravityScale: 0.45, mass: 0.50 },
  ribbon: { stiffness: 0.28, damping: 0.05, gravityScale: 0.65, mass: 0.55 },
};

export interface AutoSecondaryChainSpec {
  id: string;
  material: SecondaryChainMaterial;
  /** Normalized 0..1 anchor UV attached to parent bone */
  anchorUV: { x: number; y: number };
  /** Normalized 0..1 rest tip UV */
  tipUV: { x: number; y: number };
  /** Bone index in active skeleton (SKIN_BONE_INDEX or creature bone index) */
  parentBoneIndex: number;
  nodeCount: number; // clamped 4..12
  segmentLengthNorm: number; // total chain length / nodeCount in normalized height units
  stiffness: number; // 0.15..0.98 (angular + distance stiffness)
  damping: number; // 0.02..0.28 velocity drag
  gravityScale: number; // 0.25..1.4
  mass: number; // 0.4..2.0
  /** Rest contour polygon UV width taper [rootHalfWidthNorm, tipHalfWidthNorm] */
  halfWidthNorm: [number, number];
}

export interface AutoPropSpec {
  side: 'left' | 'right';
  handBoneIndex: number;
  gripUV: { x: number; y: number };
  tipUV: { x: number; y: number };
  bboxNorm: { minU: number; minV: number; maxU: number; maxV: number };
  confidence: number; // 0..1
}

export interface AutoJointLimitSpec {
  boneIndex: number;
  minDeltaRad: number;
  maxDeltaRad: number;
  stiffness: number; // 0..1 resistance near anatomical limit
}

export interface AutoRigQualityMetrics {
  overallScore: number; // 0..100
  silhouetteContrast: number; // 0..1
  limbSeparation: number; // 0..1
  landmarkConfidence: number; // 0..1
  detectedCreatureClass: UniversalCreatureClass;
  creatureConfidence: number; // 0..1
  secondaryChainCount: number;
  rigidPropCount: number;
  warnings: ('low_contrast' | 'merged_limbs' | 'clipped_extremity' | 'tiny_silhouette')[];
}

export interface AutoRigReport {
  quality: AutoRigQualityMetrics;
  secondaryChains: AutoSecondaryChainSpec[];
  props: AutoPropSpec[];
  jointLimits: AutoJointLimitSpec[];
  recommendedPinSpecs: Array<{
    id: string;
    labelTr: string;
    labelEn: string;
    role: 'root' | 'head' | 'hand-l' | 'hand-r' | 'foot-l' | 'foot-r' | 'tail' | 'custom';
    x: number;
    y: number;
    boneIndex: number;
  }>;
  bodyCapsulesNorm: Array<{
    boneIndex: number;
    aUV: { x: number; y: number };
    bUV: { x: number; y: number };
    radiusNorm: number;
  }>;
}

export interface AnalyzeAutoRigOptions {
  anatomy?: DrawingAnatomy;
  creatureClass?: UniversalCreatureClass;
}

export interface AlphaMedialAxisField {
  gw: number;
  gh: number;
  mask: Uint8Array;
  dist: Float32Array;
  ridge: Uint8Array;
  skel: Uint8Array;
  opaqueCount: number;
  maxDist: number;
  coreIdx: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  endpoints: number[];
  junctions: number[];
  silhouetteContrast: number;
  touchedBorders: number;
}

const EDT_INF = 1e7;
const EDT_ENV_BOUND = 1e18;

const CREATURE_BONE_COUNTS: Record<UniversalCreatureClass, number> = {
  humanoid: 21,
  quadruped: 19,
  avian_winged: 16,
  aquatic_fish: 11,
  serpentine_tentacle: 16,
  biped_tailed: 24,
  amorphous_vehicle: 9,
};

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampUV(v: number): number {
  return v < 0.02 ? 0.02 : v > 0.98 ? 0.98 : v;
}

/**
 * Exact 1D squared Euclidean Distance Transform via lower envelope of parabolas
 * (Felzenszwalb & Huttenlocher, Theory of Computing 2012 — O(N) exact).
 */
function edt1d(
  f: Float64Array,
  n: number,
  d: Float64Array,
  v: Int32Array,
  z: Float64Array
): void {
  let k = 0;
  v[0] = 0;
  z[0] = -EDT_ENV_BOUND;
  z[1] = EDT_ENV_BOUND;

  for (let q = 1; q < n; q++) {
    const fq = f[q] + q * q;
    let vk = v[k];
    let s = (fq - (f[vk] + vk * vk)) / (2 * (q - vk));
    while (k > 0 && s <= z[k]) {
      k--;
      vk = v[k];
      s = (fq - (f[vk] + vk * vk)) / (2 * (q - vk));
    }
    if (s <= z[0]) {
      v[0] = q;
      z[0] = -EDT_ENV_BOUND;
      z[1] = EDT_ENV_BOUND;
      k = 0;
    } else {
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = EDT_ENV_BOUND;
    }
  }

  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const vk = v[k];
    const dx = q - vk;
    d[q] = dx * dx + f[vk];
  }
}

/**
 * Computes exact L2 Felzenszwalb 2D EDT, ridge maxima (`d >= 1.5`), and 1px 8-connected
 * Zhang-Suen medial skeleton preserving endpoints and junctions on downsampled alpha (`maxDim <= 160`).
 */
export function computeAlphaEdtAndSkeleton(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  maxDim = 160
): AlphaMedialAxisField {
  const safeMaxDim = Math.max(24, Math.min(160, Math.round(maxDim)));
  const scale = Math.min(1, safeMaxDim / Math.max(1, width, height));
  const gw = Math.max(16, Math.round(width * scale));
  const gh = Math.max(16, Math.round(height * scale));
  const N = gw * gh;

  const mask = new Uint8Array(N);
  const dist = new Float32Array(N);
  const ridge = new Uint8Array(N);
  const skel = new Uint8Array(N);

  if (width < 8 || height < 8 || rgba.length < width * height * 4) {
    return {
      gw,
      gh,
      mask,
      dist,
      ridge,
      skel,
      opaqueCount: 0,
      maxDist: 0,
      coreIdx: 0,
      minX: gw,
      maxX: 0,
      minY: gh,
      maxY: 0,
      endpoints: [],
      junctions: [],
      silhouetteContrast: 0.25,
      touchedBorders: 0,
    };
  }

  let opaqueCount = 0;
  let minX = gw;
  let maxX = -1;
  let minY = gh;
  let maxY = -1;
  let lumMin = 255;
  let lumMax = 0;
  let highAlphaCount = 0;

  for (let gy = 0; gy < gh; gy++) {
    const y0 = Math.floor((gy * height) / gh);
    const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * height) / gh));
    const midY = (y0 + y1) >> 1;
    for (let gx = 0; gx < gw; gx++) {
      const x0 = Math.floor((gx * width) / gw);
      const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * width) / gw));
      let cnt = 0;
      let aSum = 0;
      const total = (x1 - x0) * (y1 - y0);
      for (let y = y0; y < y1; y++) {
        const row = y * width;
        for (let x = x0; x < x1; x++) {
          const a = rgba[(row + x) * 4 + 3];
          if (a > 32) {
            cnt++;
            aSum += a;
          }
        }
      }
      const midO = (midY * width + ((x0 + x1) >> 1)) * 4;
      const midA = rgba[midO + 3];
      if (cnt > 0 && (cnt / total >= 0.25 || midA > 32)) {
        const idx = gy * gw + gx;
        mask[idx] = 1;
        skel[idx] = 1;
        opaqueCount++;
        if (gx < minX) minX = gx;
        if (gx > maxX) maxX = gx;
        if (gy < minY) minY = gy;
        if (gy > maxY) maxY = gy;

        const avgA = aSum / cnt;
        if (avgA > 180) highAlphaCount++;
        if (midA > 40) {
          const lum = 0.299 * rgba[midO] + 0.587 * rgba[midO + 1] + 0.114 * rgba[midO + 2];
          if (lum < lumMin) lumMin = lum;
          if (lum > lumMax) lumMax = lum;
        }
      }
    }
  }

  if (opaqueCount < 16 || maxX < minX || maxY < minY) {
    return {
      gw,
      gh,
      mask,
      dist,
      ridge,
      skel,
      opaqueCount,
      maxDist: 0,
      coreIdx: 0,
      minX: gw,
      maxX: 0,
      minY: gh,
      maxY: 0,
      endpoints: [],
      junctions: [],
      silhouetteContrast: 0.25,
      touchedBorders: 0,
    };
  }

  let touchedBorders = 0;
  if (minX <= 0) touchedBorders++;
  if (maxX >= gw - 1) touchedBorders++;
  if (minY <= 0) touchedBorders++;
  if (maxY >= gh - 1) touchedBorders++;

  const alphaSharpness = opaqueCount > 0 ? highAlphaCount / opaqueCount : 0;
  const lumContrast = clamp01((lumMax - lumMin) / 140);
  const silhouetteContrast = clamp01(0.65 * alphaSharpness + 0.35 * (0.4 + 0.6 * lumContrast));

  // Exact 2D L2 Felzenszwalb EDT with 1px virtual exterior ring
  const pw = gw + 2;
  const ph = gh + 2;
  const maxD = Math.max(pw, ph);
  const grid = new Float32Array(pw * ph);
  const fBuf = new Float64Array(maxD);
  const dBuf = new Float64Array(maxD);
  const vBuf = new Int32Array(maxD);
  const zBuf = new Float64Array(maxD + 2);

  for (let y = 0; y < gh; y++) {
    const mRow = y * gw;
    const gRow = (y + 1) * pw;
    for (let x = 0; x < gw; x++) {
      grid[gRow + x + 1] = mask[mRow + x] ? EDT_INF : 0;
    }
  }

  for (let x = 0; x < pw; x++) {
    for (let y = 0; y < ph; y++) {
      fBuf[y] = grid[y * pw + x];
    }
    edt1d(fBuf, ph, dBuf, vBuf, zBuf);
    for (let y = 0; y < ph; y++) {
      grid[y * pw + x] = dBuf[y];
    }
  }

  let maxDist = 0;
  let coreIdx = minY * gw + minX;
  for (let y = 0; y < gh; y++) {
    const gRow = (y + 1) * pw;
    for (let x = 0; x < pw; x++) {
      fBuf[x] = grid[gRow + x];
    }
    edt1d(fBuf, pw, dBuf, vBuf, zBuf);
    const outRow = y * gw;
    for (let x = 0; x < gw; x++) {
      const idx = outRow + x;
      if (!mask[idx]) continue;
      const euc = Math.sqrt(Math.max(0, dBuf[x + 1]));
      dist[idx] = euc;
      if (euc > maxDist) {
        maxDist = euc;
        coreIdx = idx;
      }
    }
  }

  // Ridge maxima (`d >= 1.5`)
  for (let y = minY; y <= maxY; y++) {
    const row = y * gw;
    for (let x = minX; x <= maxX; x++) {
      const idx = row + x;
      const d = dist[idx];
      if (d < 1.5) continue;
      const dL = x > 0 ? dist[idx - 1] : 0;
      const dR = x + 1 < gw ? dist[idx + 1] : 0;
      const dU = y > 0 ? dist[idx - gw] : 0;
      const dD = y + 1 < gh ? dist[idx + gw] : 0;
      const isH = d >= dL && d >= dR && (d > dL || d > dR || d >= 2.0);
      const isV = d >= dU && d >= dD && (d > dU || d > dD || d >= 2.0);
      if (isH || isV) ridge[idx] = 1;
    }
  }

  // Active foreground list for fast Zhang-Suen 8-connected thinning
  const fgList = new Int32Array(opaqueCount);
  let fgLen = 0;
  for (let y = minY; y <= maxY; y++) {
    const row = y * gw;
    for (let x = minX; x <= maxX; x++) {
      const idx = row + x;
      if (skel[idx]) fgList[fgLen++] = idx;
    }
  }

  const delBuf = new Int32Array(opaqueCount);
  const maxThinIter = Math.min(28, Math.max(6, Math.ceil(maxDist * 1.4)));
  for (let iter = 0; iter < maxThinIter && fgLen > 0; iter++) {
    let anyChanged = false;
    for (let sub = 0; sub < 2; sub++) {
      let delCount = 0;
      let nextFgLen = 0;
      for (let k = 0; k < fgLen; k++) {
        const idx = fgList[k];
        if (!skel[idx]) continue;
        const x = idx % gw;
        const y = (idx - x) / gw;
        if (x <= 0 || x >= gw - 1 || y <= 0 || y >= gh - 1) {
          fgList[nextFgLen++] = idx;
          continue;
        }
        const p2 = skel[idx - gw];
        const p3 = skel[idx - gw + 1];
        const p4 = skel[idx + 1];
        const p5 = skel[idx + gw + 1];
        const p6 = skel[idx + gw];
        const p7 = skel[idx + gw - 1];
        const p8 = skel[idx - 1];
        const p9 = skel[idx - gw - 1];

        const B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        if (B < 2 || B > 6) {
          fgList[nextFgLen++] = idx;
          continue;
        }

        let A = 0;
        if (p2 === 0 && p3 === 1) A++;
        if (p3 === 0 && p4 === 1) A++;
        if (p4 === 0 && p5 === 1) A++;
        if (p5 === 0 && p6 === 1) A++;
        if (p6 === 0 && p7 === 1) A++;
        if (p7 === 0 && p8 === 1) A++;
        if (p8 === 0 && p9 === 1) A++;
        if (p9 === 0 && p2 === 1) A++;
        if (A !== 1) {
          fgList[nextFgLen++] = idx;
          continue;
        }

        const cond =
          sub === 0
            ? p2 * p4 * p6 === 0 && p4 * p6 * p8 === 0
            : p2 * p4 * p8 === 0 && p2 * p6 * p8 === 0;
        if (cond) {
          delBuf[delCount++] = idx;
        } else {
          fgList[nextFgLen++] = idx;
        }
      }
      fgLen = nextFgLen;
      if (delCount > 0) {
        anyChanged = true;
        for (let d = 0; d < delCount; d++) {
          skel[delBuf[d]] = 0;
        }
      }
    }
    if (!anyChanged) break;
  }

  // Classify skeleton endpoints & junctions
  const endpoints: number[] = [];
  const junctions: number[] = [];
  for (let k = 0; k < fgLen; k++) {
    const idx = fgList[k];
    if (!skel[idx]) continue;
    const x = idx % gw;
    const y = (idx - x) / gw;
    let deg = 0;
    let trans = 0;
    const n2 = y > 0 ? skel[idx - gw] : 0;
    const n3 = y > 0 && x + 1 < gw ? skel[idx - gw + 1] : 0;
    const n4 = x + 1 < gw ? skel[idx + 1] : 0;
    const n5 = y + 1 < gh && x + 1 < gw ? skel[idx + gw + 1] : 0;
    const n6 = y + 1 < gh ? skel[idx + gw] : 0;
    const n7 = y + 1 < gh && x > 0 ? skel[idx + gw - 1] : 0;
    const n8 = x > 0 ? skel[idx - 1] : 0;
    const n9 = y > 0 && x > 0 ? skel[idx - gw - 1] : 0;

    deg = n2 + n3 + n4 + n5 + n6 + n7 + n8 + n9;
    if (n2 === 0 && n3 === 1) trans++;
    if (n3 === 0 && n4 === 1) trans++;
    if (n4 === 0 && n5 === 1) trans++;
    if (n5 === 0 && n6 === 1) trans++;
    if (n6 === 0 && n7 === 1) trans++;
    if (n7 === 0 && n8 === 1) trans++;
    if (n8 === 0 && n9 === 1) trans++;
    if (n9 === 0 && n2 === 1) trans++;

    if (deg <= 1) endpoints.push(idx);
    else if (trans >= 3 || deg >= 4) junctions.push(idx);
  }

  return {
    gw,
    gh,
    mask,
    dist,
    ridge,
    skel,
    opaqueCount,
    maxDist,
    coreIdx,
    minX,
    maxX,
    minY,
    maxY,
    endpoints,
    junctions,
    silhouetteContrast,
    touchedBorders,
  };
}

interface TracedBranch {
  tipIdx: number;
  anchorIdx: number;
  tipUV: { x: number; y: number };
  anchorUV: { x: number; y: number };
  lenNorm: number;
  avgWidthNorm: number;
  rootHalfW: number;
  tipHalfW: number;
}

const NBR8_DX = [0, 1, 1, 1, 0, -1, -1, -1];
const NBR8_DY = [-1, -1, 0, 1, 1, 1, 0, -1];

function traceSkeletonBranches(field: AlphaMedialAxisField): TracedBranch[] {
  const { gw, gh, skel, dist, endpoints, maxDist } = field;
  if (endpoints.length === 0) return [];
  const scaleNorm = 1 / Math.max(gw, gh);
  const coreStopDist = Math.max(2.0, maxDist * 0.72);
  const visited = new Uint8Array(gw * gh);
  const branches: TracedBranch[] = [];

  for (let ei = 0; ei < endpoints.length; ei++) {
    const start = endpoints[ei];
    let cur = start;
    let prev = -1;
    let steps = 0;
    let widthSum = dist[cur];
    let minD = dist[cur];
    let rootD = dist[cur];
    visited[cur] = 1;

    while (steps < 140) {
      const cx = cur % gw;
      const cy = (cur - cx) / gw;
      let nextIdx = -1;
      let deg = 0;
      for (let d = 0; d < 8; d++) {
        const nx = cx + NBR8_DX[d];
        const ny = cy + NBR8_DY[d];
        if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
        const ni = ny * gw + nx;
        if (!skel[ni]) continue;
        deg++;
        if (ni !== prev && !visited[ni]) {
          nextIdx = ni;
        }
      }
      if (steps > 2 && deg >= 3) break;
      if (steps > 4 && dist[cur] >= coreStopDist) break;
      if (nextIdx < 0) break;
      prev = cur;
      cur = nextIdx;
      visited[cur] = 1;
      steps++;
      const cd = dist[cur];
      widthSum += cd;
      rootD = cd;
      if (cd < minD) minD = cd;
    }

    if (steps < 3) continue;
    const tipX = start % gw;
    const tipY = (start - tipX) / gw;
    const ancX = cur % gw;
    const ancY = (cur - ancX) / gw;
    const tipUV = {
      x: clampUV(tipX / Math.max(1, gw - 1)),
      y: clampUV(tipY / Math.max(1, gh - 1)),
    };
    const anchorUV = {
      x: clampUV(ancX / Math.max(1, gw - 1)),
      y: clampUV(ancY / Math.max(1, gh - 1)),
    };
    const lenNorm = Math.hypot(tipUV.x - anchorUV.x, tipUV.y - anchorUV.y);
    if (lenNorm < 0.05) continue;

    branches.push({
      tipIdx: start,
      anchorIdx: cur,
      tipUV,
      anchorUV,
      lenNorm,
      avgWidthNorm: (2 * (widthSum / (steps + 1))) * scaleNorm,
      rootHalfW: Math.max(0.012, Math.min(0.14, rootD * scaleNorm)),
      tipHalfW: Math.max(0.006, Math.min(0.08, minD * scaleNorm)),
    });
  }

  return branches;
}

function measureBandMetrics(
  field: AlphaMedialAxisField,
  v0: number,
  v1: number
): { avgRuns: number; avgSpan: number; maxSpan: number } {
  const { gw, mask, minX, maxX, minY, maxY } = field;
  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const y0 = minY + Math.floor(v0 * bh);
  const y1 = Math.min(maxY, minY + Math.ceil(v1 * bh));
  let runsSum = 0;
  let rows = 0;
  let widthSum = 0;
  let maxSpan = 0;
  for (let y = y0; y <= y1; y++) {
    let inRun = false;
    let runs = 0;
    let rMin = maxX;
    let rMax = minX;
    const row = y * gw;
    for (let x = minX; x <= maxX; x++) {
      if (mask[row + x]) {
        if (!inRun) {
          runs++;
          inRun = true;
        }
        if (x < rMin) rMin = x;
        if (x > rMax) rMax = x;
      } else {
        inRun = false;
      }
    }
    if (runs > 0) {
      const span = (rMax - rMin + 1) / bw;
      runsSum += runs;
      widthSum += span;
      if (span > maxSpan) maxSpan = span;
      rows++;
    }
  }
  return {
    avgRuns: rows > 0 ? runsSum / rows : 1,
    avgSpan: rows > 0 ? widthSum / rows : 0.5,
    maxSpan,
  };
}

function classifyCreatureFromMedialField(
  field: AlphaMedialAxisField,
  anatomy?: DrawingAnatomy,
  explicitClass?: UniversalCreatureClass
): { creatureClass: UniversalCreatureClass; confidence: number } {
  if (explicitClass) return { creatureClass: explicitClass, confidence: 0.96 };
  if (field.opaqueCount < 24) return { creatureClass: 'amorphous_vehicle', confidence: 0.5 };

  const bw = Math.max(1, field.maxX - field.minX + 1);
  const bh = Math.max(1, field.maxY - field.minY + 1);
  const aspect = bw / bh;
  const fillRatio = field.opaqueCount / (bw * bh);

  const wingBand = measureBandMetrics(field, 0.16, 0.56);
  const upBand = measureBandMetrics(field, 0.15, 0.38);
  const midBand = measureBandMetrics(field, 0.42, 0.64);
  const hipBand = measureBandMetrics(field, 0.48, 0.74);
  const botBand = measureBandMetrics(field, 0.76, 0.94);

  const coreRatio = (2 * field.maxDist) / Math.max(bw, bh);

  if (
    (aspect > 2.55 && botBand.avgRuns <= 1.35) ||
    (aspect > 1.75 && botBand.avgRuns < 1.25 && fillRatio < 0.36) ||
    (coreRatio < 0.16 && field.endpoints.length <= 3 && aspect > 1.45)
  ) {
    return { creatureClass: 'serpentine_tentacle', confidence: 0.86 };
  }
  if (
    aspect > 1.18 &&
    wingBand.maxSpan > 0.84 &&
    botBand.avgSpan < 0.45 &&
    wingBand.maxSpan > wingBand.avgSpan * 0 &&
    wingBand.maxSpan > botBand.avgSpan * 1.95
  ) {
    return { creatureClass: 'avian_winged', confidence: 0.88 };
  }
  if (
    aspect > 1.38 &&
    botBand.avgRuns <= 1.35 &&
    botBand.avgSpan < 0.68 &&
    fillRatio >= 0.36 &&
    fillRatio <= 0.78
  ) {
    return { creatureClass: 'aquatic_fish', confidence: 0.80 };
  }
  if (aspect >= 1.15 && botBand.avgRuns >= 1.7) {
    return { creatureClass: 'quadruped', confidence: 0.90 };
  }
  if (!anatomy?.bipedal && botBand.avgRuns <= 1.25 && fillRatio > 0.56) {
    return { creatureClass: 'amorphous_vehicle', confidence: 0.82 };
  }
  if (
    (aspect >= 0.88 &&
      aspect < 1.28 &&
      botBand.avgRuns >= 1.8 &&
      midBand.avgSpan > 0.74 &&
      !anatomy?.bipedal) ||
    (aspect >= 0.66 &&
      aspect < 1.28 &&
      botBand.avgRuns >= 1.7 &&
      upBand.avgSpan < 0.58 &&
      hipBand.maxSpan > upBand.avgSpan * 1.55)
  ) {
    return { creatureClass: 'biped_tailed', confidence: 0.78 };
  }
  return { creatureClass: 'humanoid', confidence: anatomy?.bipedal ? 0.92 : 0.78 };
}

function medianBandWidthNorm(
  field: AlphaMedialAxisField,
  v0: number,
  v1: number
): number {
  const { gw, gh, mask, minY, maxY } = field;
  const yStart = Math.max(minY, Math.floor(v0 * (gh - 1)));
  const yEnd = Math.min(maxY, Math.ceil(v1 * (gh - 1)));
  const widths: number[] = [];
  for (let y = yStart; y <= yEnd; y++) {
    let lx = gw;
    let rx = -1;
    const row = y * gw;
    for (let x = 0; x < gw; x++) {
      if (mask[row + x]) {
        if (x < lx) lx = x;
        if (x > rx) rx = x;
      }
    }
    if (rx >= lx) {
      widths.push((rx - lx + 1) / gw);
    }
  }
  if (widths.length === 0) return 0.14;
  widths.sort((a, b) => a - b);
  return widths[widths.length >> 1];
}

function detectHeadOnRight(
  field: AlphaMedialAxisField,
  creatureClass: UniversalCreatureClass
): boolean {
  const { gw, gh, mask, dist, minX, maxX, minY, maxY } = field;
  if (maxX <= minX || maxY <= minY) return true;
  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const midX = (minX + maxX) * 0.5;

  if (creatureClass === 'aquatic_fish' || creatureClass === 'serpentine_tentacle') {
    const endW = Math.max(2, Math.floor(bw * 0.28));
    const leftEndX = Math.min(maxX, minX + endW);
    const rightStartX = Math.max(minX, maxX - endW);
    let leftMinY = gh;
    let leftMaxY = -1;
    let rightMinY = gh;
    let rightMaxY = -1;
    let leftMaxD = 0;
    let rightMaxD = 0;
    let leftDSum = 0;
    let rightDSum = 0;

    for (let y = minY; y <= maxY; y++) {
      const row = y * gw;
      for (let x = minX; x <= leftEndX; x++) {
        if (!mask[row + x]) continue;
        if (y < leftMinY) leftMinY = y;
        if (y > leftMaxY) leftMaxY = y;
        const d = dist[row + x];
        if (d > leftMaxD) leftMaxD = d;
        leftDSum += d;
      }
      for (let x = rightStartX; x <= maxX; x++) {
        if (!mask[row + x]) continue;
        if (y < rightMinY) rightMinY = y;
        if (y > rightMaxY) rightMaxY = y;
        const d = dist[row + x];
        if (d > rightMaxD) rightMaxD = d;
        rightDSum += d;
      }
    }

    if (creatureClass === 'aquatic_fish') {
      const leftSpanY = leftMaxY >= leftMinY ? leftMaxY - leftMinY + 1 : 0;
      const rightSpanY = rightMaxY >= rightMinY ? rightMaxY - rightMinY + 1 : 0;
      if (leftSpanY > rightSpanY * 1.2) return true;
      if (rightSpanY > leftSpanY * 1.2) return false;
    }
    if (Math.abs(rightMaxD - leftMaxD) >= 0.75) {
      return rightMaxD >= leftMaxD;
    }
    return rightDSum >= leftDSum;
  }

  const upperCutY = minY + bh * 0.45;
  let leftUpperMass = 0;
  let rightUpperMass = 0;
  for (let y = minY; y <= upperCutY && y <= maxY; y++) {
    const row = y * gw;
    for (let x = minX; x <= maxX; x++) {
      if (!mask[row + x]) continue;
      if (x < midX) leftUpperMass++;
      else rightUpperMass++;
    }
  }
  return rightUpperMass >= leftUpperMass;
}

function buildBodyCapsulesNorm(
  field: AlphaMedialAxisField,
  creatureClass: UniversalCreatureClass,
  anatomy?: DrawingAnatomy
): AutoRigReport['bodyCapsulesNorm'] {
  const minU = field.minX / Math.max(1, field.gw - 1);
  const maxU = field.maxX / Math.max(1, field.gw - 1);
  const minV = field.minY / Math.max(1, field.gh - 1);
  const maxV = field.maxY / Math.max(1, field.gh - 1);
  const cx = clampUV(anatomy?.centerX ?? (minU + maxU) * 0.5);
  const uSpan = Math.max(0.15, maxU - minU);
  const vSpan = Math.max(0.15, maxV - minV);
  const headOnRight = detectHeadOnRight(field, creatureClass);
  const uAt = (t: number) => (headOnRight ? minU + t * uSpan : maxU - t * uSpan);

  if (creatureClass === 'humanoid') {
    const headCx = clampUV(anatomy?.headCenterX ?? cx);
    const headCy = clampUV(anatomy?.headCenterY ?? minV + vSpan * 0.18);
    const headEndV = clampUV(anatomy?.headEndV ?? minV + vSpan * 0.34);
    const shoulderY = clampUV(anatomy?.shoulderY ?? headEndV + 0.04);
    const hipV = clampUV(anatomy?.hipV ?? minV + vSpan * 0.65);

    const headR = Math.max(0.04, Math.min(0.24, medianBandWidthNorm(field, minV, headEndV) * 0.48));
    const chestR = Math.max(0.05, Math.min(0.26, medianBandWidthNorm(field, shoulderY, (shoulderY + hipV) * 0.5) * 0.48));
    const pelvisR = Math.max(0.045, Math.min(0.24, medianBandWidthNorm(field, hipV - 0.05, hipV + 0.05) * 0.48));

    return [
      {
        boneIndex: 2,
        aUV: { x: headCx, y: clampUV(headCy - 0.05) },
        bUV: { x: headCx, y: headEndV },
        radiusNorm: headR,
      },
      {
        boneIndex: 1,
        aUV: { x: cx, y: shoulderY },
        bUV: { x: cx, y: clampUV((shoulderY + hipV) * 0.55) },
        radiusNorm: chestR,
      },
      {
        boneIndex: 0,
        aUV: { x: cx, y: clampUV(hipV - 0.04) },
        bUV: { x: cx, y: clampUV(hipV + 0.04) },
        radiusNorm: pelvisR,
      },
    ];
  }

  if (creatureClass === 'quadruped') {
    const bodyR = Math.max(0.05, Math.min(0.24, (field.maxDist / Math.max(field.gw, field.gh)) * 0.85));
    const headR = Math.max(0.045, bodyR * 0.82);
    return [
      {
        boneIndex: 4,
        aUV: { x: clampUV(uAt(0.88)), y: clampUV(minV + vSpan * 0.24) },
        bUV: { x: clampUV(uAt(0.94)), y: clampUV(minV + vSpan * 0.34) },
        radiusNorm: headR,
      },
      {
        boneIndex: 2,
        aUV: { x: clampUV(uAt(0.56)), y: clampUV(minV + vSpan * 0.44) },
        bUV: { x: clampUV(uAt(0.72)), y: clampUV(minV + vSpan * 0.44) },
        radiusNorm: bodyR,
      },
      {
        boneIndex: 0,
        aUV: { x: clampUV(uAt(0.26)), y: clampUV(minV + vSpan * 0.46) },
        bUV: { x: clampUV(uAt(0.44)), y: clampUV(minV + vSpan * 0.45) },
        radiusNorm: bodyR * 0.95,
      },
    ];
  }

  const headBone =
    creatureClass === 'avian_winged' ? 3 : creatureClass === 'biped_tailed' ? 2 : 0;
  const chestBone =
    creatureClass === 'avian_winged' || creatureClass === 'biped_tailed' ? 1 : 0;
  const pelvisBone = 0;
  const bodyR = Math.max(0.05, Math.min(0.26, (field.maxDist / Math.max(field.gw, field.gh)) * 0.88));
  const capHeadX = creatureClass === 'biped_tailed' ? clampUV(uAt(0.70)) : cx;
  const capBodyX = creatureClass === 'biped_tailed' ? clampUV(uAt(0.54)) : cx;

  return [
    {
      boneIndex: headBone,
      aUV: { x: capHeadX, y: clampUV(minV + vSpan * 0.14) },
      bUV: { x: capHeadX, y: clampUV(minV + vSpan * 0.26) },
      radiusNorm: Math.max(0.04, bodyR * 0.78),
    },
    {
      boneIndex: chestBone,
      aUV: { x: capBodyX, y: clampUV(minV + vSpan * 0.34) },
      bUV: { x: capBodyX, y: clampUV(minV + vSpan * 0.52) },
      radiusNorm: bodyR,
    },
    {
      boneIndex: pelvisBone,
      aUV: { x: capBodyX, y: clampUV(minV + vSpan * 0.55) },
      bUV: { x: capBodyX, y: clampUV(minV + vSpan * 0.68) },
      radiusNorm: bodyR * 0.95,
    },
  ];
}

function makeChainSpec(
  id: string,
  material: SecondaryChainMaterial,
  anchorUV: { x: number; y: number },
  tipUV: { x: number; y: number },
  parentBoneIndex: number,
  rootHW: number,
  tipHW: number
): AutoSecondaryChainSpec {
  const preset = SECONDARY_CHAIN_MATERIAL_PRESETS[material];
  const totalLen = Math.max(0.06, Math.hypot(tipUV.x - anchorUV.x, tipUV.y - anchorUV.y));
  const nodeCount = Math.max(4, Math.min(12, Math.round(totalLen * 30)));
  return {
    id,
    material,
    anchorUV: { x: clampUV(anchorUV.x), y: clampUV(anchorUV.y) },
    tipUV: { x: clampUV(tipUV.x), y: clampUV(tipUV.y) },
    parentBoneIndex,
    nodeCount,
    segmentLengthNorm: totalLen / nodeCount,
    stiffness: preset.stiffness,
    damping: preset.damping,
    gravityScale: preset.gravityScale,
    mass: preset.mass,
    halfWidthNorm: [
      Math.max(0.008, Math.min(0.14, rootHW)),
      Math.max(0.004, Math.min(0.09, tipHW)),
    ],
  };
}

function detectSecondaryChains(
  field: AlphaMedialAxisField,
  branches: TracedBranch[],
  creatureClass: UniversalCreatureClass,
  anatomy?: DrawingAnatomy
): AutoSecondaryChainSpec[] {
  const chains: AutoSecondaryChainSpec[] = [];
  const boneCount = CREATURE_BONE_COUNTS[creatureClass];
  const minU = field.minX / Math.max(1, field.gw - 1);
  const maxU = field.maxX / Math.max(1, field.gw - 1);
  const minV = field.minY / Math.max(1, field.gh - 1);
  const maxV = field.maxY / Math.max(1, field.gh - 1);
  const uSpan = Math.max(0.12, maxU - minU);
  const vSpan = Math.max(0.12, maxV - minV);
  const cx = anatomy?.centerX ?? (minU + maxU) * 0.5;
  const headCx = anatomy?.headCenterX ?? cx;
  const headCy = anatomy?.headCenterY ?? minV + vSpan * 0.20;
  const headEndV = anatomy?.headEndV ?? minV + vSpan * 0.36;
  const shoulderY = anatomy?.shoulderY ?? headEndV + 0.045;
  const hipV = anatomy?.hipV ?? minV + vSpan * 0.65;
  const headRadiusNorm = Math.max(0.055, medianBandWidthNorm(field, minV, headEndV) * 0.48);

  const pushUniqueChain = (spec: AutoSecondaryChainSpec) => {
    if (spec.parentBoneIndex < 0 || spec.parentBoneIndex >= boneCount) return;
    if (chains.length >= 6) return;
    for (let i = 0; i < chains.length; i++) {
      const c = chains[i];
      if (
        Math.hypot(c.tipUV.x - spec.tipUV.x, c.tipUV.y - spec.tipUV.y) < 0.065 &&
        Math.hypot(c.anchorUV.x - spec.anchorUV.x, c.anchorUV.y - spec.anchorUV.y) < 0.08
      ) {
        return;
      }
    }
    chains.push(spec);
  };

  if (creatureClass === 'humanoid') {
    const handLX = anatomy?.handLeftX ?? cx - 0.25;
    const handLY = anatomy?.handLeftY ?? 0.48;
    const handRX = anatomy?.handRightX ?? cx + 0.25;
    const handRY = anatomy?.handRightY ?? 0.48;
    const footLX = anatomy?.footLeftX ?? cx - 0.12;
    const footRX = anatomy?.footRightX ?? cx + 0.12;
    const groundV = anatomy?.groundV ?? maxV;

    // 1. Inspect skeleton branches for ears, hair, scarf, cape, tail, ribbon
    for (let i = 0; i < branches.length; i++) {
      const b = branches[i];
      const nearArmL = Math.hypot(b.tipUV.x - handLX, b.tipUV.y - handLY) < 0.09;
      const nearArmR = Math.hypot(b.tipUV.x - handRX, b.tipUV.y - handRY) < 0.09;
      const nearFootL = b.tipUV.y > groundV - 0.08 && Math.abs(b.tipUV.x - footLX) < 0.10;
      const nearFootR = b.tipUV.y > groundV - 0.08 && Math.abs(b.tipUV.x - footRX) < 0.10;
      if (nearArmL || nearArmR || nearFootL || nearFootR) continue;

      // Ear: upper head projecting upward above head crown
      if (
        b.anchorUV.y <= headCy + 0.03 &&
        b.tipUV.y < headCy - 0.05 &&
        b.tipUV.y < b.anchorUV.y - 0.04 &&
        b.avgWidthNorm < headRadiusNorm * 0.95
      ) {
        pushUniqueChain(
          makeChainSpec(`chain_ear_${i}`, 'ear', b.anchorUV, b.tipUV, 2, b.rootHalfW, b.tipHalfW)
        );
        continue;
      }

      // Hair / ponytail: anchored near head, extending sideways/back/down
      if (
        b.anchorUV.y <= headEndV + 0.04 &&
        Math.abs(b.anchorUV.x - headCx) <= headRadiusNorm * 1.65 &&
        b.lenNorm >= 0.08 &&
        b.avgWidthNorm <= headRadiusNorm * 1.25 &&
        (Math.abs(b.tipUV.x - headCx) > headRadiusNorm * 0.85 || b.tipUV.y > headCy + 0.05)
      ) {
        pushUniqueChain(
          makeChainSpec(`chain_hair_${i}`, 'hair', b.anchorUV, b.tipUV, 2, b.rootHalfW, b.tipHalfW)
        );
        continue;
      }

      // Scarf: anchored near neck/collar
      if (
        Math.abs(b.anchorUV.y - headEndV) <= 0.085 &&
        Math.abs(b.anchorUV.x - cx) <= 0.15 &&
        b.avgWidthNorm <= 0.085 &&
        b.lenNorm >= 0.075
      ) {
        pushUniqueChain(
          makeChainSpec(`chain_scarf_${i}`, 'scarf', b.anchorUV, b.tipUV, 12, b.rootHalfW, b.tipHalfW)
        );
        continue;
      }

      // Tail: anchored near hip/pelvis extending laterally
      if (
        b.anchorUV.y >= hipV - 0.14 &&
        b.anchorUV.y <= hipV + 0.14 &&
        Math.abs(b.tipUV.x - cx) > 0.14 &&
        b.tipUV.y < groundV - 0.08 &&
        b.lenNorm >= 0.09
      ) {
        pushUniqueChain(
          makeChainSpec(`chain_tail_${i}`, 'tail', b.anchorUV, b.tipUV, 0, b.rootHalfW, b.tipHalfW)
        );
        continue;
      }

      // Cape: anchored near shoulder/upper torso trailing downward behind torso
      if (
        b.anchorUV.y >= headEndV - 0.04 &&
        b.anchorUV.y <= shoulderY + 0.12 &&
        b.tipUV.y >= shoulderY + 0.16 &&
        b.lenNorm >= 0.15
      ) {
        pushUniqueChain(
          makeChainSpec(`chain_cape_${i}`, 'cape', b.anchorUV, b.tipUV, 1, b.rootHalfW, b.tipHalfW)
        );
        continue;
      }
    }

    // 2. Fallback silhouette lobe scan for hair ponytail & cape when Zhang-Suen merges them into torso
    const { gw, gh, mask } = field;
    const headTopY = Math.max(0, Math.floor((minV + 0.02) * (gh - 1)));
    const headBotY = Math.min(gh - 1, Math.ceil((headEndV + 0.08) * (gh - 1)));
    const headCoreHalfCols = Math.max(3, Math.round(headRadiusNorm * gw * 1.15));
    const headCenterCol = Math.round(headCx * (gw - 1));

    let hairLeftSumY = 0;
    let hairLeftCnt = 0;
    let hairLeftOuterX = gw;
    let hairLeftOuterY = headTopY;
    let hairRightSumY = 0;
    let hairRightCnt = 0;
    let hairRightOuterX = -1;
    let hairRightOuterY = headTopY;

    for (let y = headTopY; y <= headBotY; y++) {
      const row = y * gw;
      for (let x = 0; x < gw; x++) {
        if (!mask[row + x]) continue;
        if (x < headCenterCol - headCoreHalfCols) {
          hairLeftSumY += y;
          hairLeftCnt++;
          if (x < hairLeftOuterX) {
            hairLeftOuterX = x;
            hairLeftOuterY = y;
          }
        } else if (x > headCenterCol + headCoreHalfCols) {
          hairRightSumY += y;
          hairRightCnt++;
          if (x > hairRightOuterX) {
            hairRightOuterX = x;
            hairRightOuterY = y;
          }
        }
      }
    }

    const checkPonytailSide = (cnt: number, sumY: number, outerX: number, outerY: number, isLeft: boolean) => {
      if (cnt < 10) return;
      const tipU = outerX / Math.max(1, gw - 1);
      const tipV = outerY / Math.max(1, gh - 1);
      const meanV = sumY / cnt / Math.max(1, gh - 1);
      // Avoid confusing a raised hand with ponytail if tipV is above headCy and very far out horizontally
      if (Math.abs(tipU - headCx) < headRadiusNorm * 1.15) return;
      if (tipV > shoulderY + 0.10) return;
      const anchorU = isLeft ? headCx - headRadiusNorm * 0.78 : headCx + headRadiusNorm * 0.78;
      const anchorV = Math.min(headEndV, Math.max(minV + 0.05, meanV - 0.03));
      if (Math.hypot(tipU - anchorU, tipV - anchorV) < 0.07) return;
      pushUniqueChain(
        makeChainSpec(
          isLeft ? 'chain_hair_l' : 'chain_hair_r',
          'hair',
          { x: anchorU, y: anchorV },
          { x: tipU, y: tipV },
          2,
          0.035,
          0.015
        )
      );
    };

    if (!chains.some((c) => c.material === 'hair')) {
      if (hairLeftCnt >= hairRightCnt && hairLeftCnt >= 12) {
        checkPonytailSide(hairLeftCnt, hairLeftSumY, hairLeftOuterX, hairLeftOuterY, true);
      } else if (hairRightCnt >= 12) {
        checkPonytailSide(hairRightCnt, hairRightSumY, hairRightOuterX, hairRightOuterY, false);
      }
    }

    // Broad cape scan in shoulder..ground band (asymmetric wide trailing drape anchored on head/torso ridge!)
    if (!chains.some((c) => c.material === 'cape')) {
      const { gw, gh, mask, dist } = field;
      const headBandTop = Math.max(0, Math.floor((minV + 0.04) * (gh - 1)));
      const headBandBot = Math.min(gh - 1, Math.ceil((minV + vSpan * 0.28) * (gh - 1)));
      const cxCol = Math.round(cx * (gw - 1));
      let ridgeSumX = 0;
      let ridgeWeight = 0;
      for (let y = headBandTop; y <= headBandBot; y++) {
        let rowBestD = 0;
        const row = y * gw;
        for (let x = 0; x < gw; x++) {
          if (dist[row + x] > rowBestD) {
            rowBestD = dist[row + x];
          }
        }
        if (rowBestD >= 1.5) {
          let tieXSum = 0;
          let tieCnt = 0;
          let closestX = cxCol;
          let closestDist = Infinity;
          for (let x = 0; x < gw; x++) {
            if (dist[row + x] >= rowBestD - 0.25) {
              tieXSum += x;
              tieCnt++;
              const dc = Math.abs(x - cxCol);
              if (dc < closestDist) {
                closestDist = dc;
                closestX = x;
              }
            }
          }
          const pickX = tieCnt > 0 ? tieXSum / tieCnt : closestX;
          const w = rowBestD * rowBestD;
          ridgeSumX += pickX * w;
          ridgeWeight += w;
        }
      }
      const ridgeMidCol = ridgeWeight > 0 ? Math.round(ridgeSumX / ridgeWeight) : Math.round(cx * (gw - 1));
      const ridgeCx = ridgeMidCol / Math.max(1, gw - 1);

      const shRow = Math.max(0, Math.floor(shoulderY * (gh - 1)));
      const hipRow = Math.min(gh - 1, Math.ceil((hipV + 0.14) * (gh - 1)));
      let leftSpanSum = 0;
      let rightSpanSum = 0;
      let capeRows = 0;
      let maxLeftX = ridgeMidCol;
      let maxRightX = ridgeMidCol;
      let maxCapeY = shRow;
      for (let y = shRow; y <= hipRow; y++) {
        const row = y * gw;
        let lx = ridgeMidCol;
        let rx = ridgeMidCol;
        for (let x = 0; x < ridgeMidCol; x++) {
          if (mask[row + x]) {
            lx = x;
            break;
          }
        }
        for (let x = gw - 1; x > ridgeMidCol; x--) {
          if (mask[row + x]) {
            rx = x;
            break;
          }
        }
        leftSpanSum += ridgeMidCol - lx;
        rightSpanSum += rx - ridgeMidCol;
        if (lx < maxLeftX) {
          maxLeftX = lx;
          maxCapeY = Math.max(maxCapeY, y);
        }
        if (rx > maxRightX) {
          maxRightX = rx;
          maxCapeY = Math.max(maxCapeY, y);
        }
        capeRows++;
      }
      if (capeRows > 4) {
        const avgL = leftSpanSum / capeRows / gw;
        const avgR = rightSpanSum / capeRows / gw;
        const asym = Math.abs(avgL - avgR);
        if (asym > 0.085) {
          const onLeft = avgL > avgR;
          const tipU = (onLeft ? maxLeftX : maxRightX) / Math.max(1, gw - 1);
          const tipV = Math.max(hipV + 0.05, maxCapeY / Math.max(1, gh - 1));
          const anchorU = ridgeCx + (onLeft ? -0.06 : 0.06);
          pushUniqueChain(
            makeChainSpec('chain_cape_0', 'cape', { x: anchorU, y: shoulderY }, { x: tipU, y: tipV }, 1, 0.075, 0.045)
          );
        }
      }
    }
  } else {
    // Non-humanoid secondary appendages: tail & ears (respecting detected headOnRight orientation)
    const headOnRight = detectHeadOnRight(field, creatureClass);
    const uAt = (t: number) => (headOnRight ? minU + t * uSpan : maxU - t * uSpan);
    if (creatureClass === 'quadruped') {
      const tailBranch = branches.find((b) =>
        b.anchorUV.y <= minV + vSpan * 0.65 &&
        (headOnRight ? b.tipUV.x < minU + uSpan * 0.28 : b.tipUV.x > maxU - uSpan * 0.28)
      );
      if (tailBranch) {
        pushUniqueChain(
          makeChainSpec('chain_tail_0', 'tail', tailBranch.anchorUV, tailBranch.tipUV, 17, tailBranch.rootHalfW, tailBranch.tipHalfW)
        );
      } else {
        pushUniqueChain(
          makeChainSpec(
            'chain_tail_0',
            'tail',
            { x: uAt(0.20), y: minV + vSpan * 0.44 },
            { x: uAt(0.04), y: minV + vSpan * 0.28 },
            17,
            0.032,
            0.015
          )
        );
      }
    } else if (creatureClass === 'biped_tailed') {
      const tailBranch = branches.find((b) =>
        b.anchorUV.y >= minV + vSpan * 0.38 &&
        (headOnRight ? b.tipUV.x < minU + uSpan * 0.28 : b.tipUV.x > maxU - uSpan * 0.28)
      );
      if (tailBranch) {
        pushUniqueChain(
          makeChainSpec('chain_tail_0', 'tail', tailBranch.anchorUV, tailBranch.tipUV, 21, tailBranch.rootHalfW, tailBranch.tipHalfW)
        );
      } else {
        pushUniqueChain(
          makeChainSpec(
            'chain_tail_0',
            'tail',
            { x: uAt(0.46), y: minV + vSpan * 0.58 },
            { x: uAt(0.06), y: minV + vSpan * 0.56 },
            21,
            0.045,
            0.018
          )
        );
      }
    } else if (creatureClass === 'avian_winged') {
      pushUniqueChain(
        makeChainSpec(
          'chain_tail_0',
          'tail',
          { x: cx, y: minV + vSpan * 0.64 },
          { x: cx, y: minV + vSpan * 0.90 },
          14,
          0.032,
          0.016
        )
      );
    }
  }

  return chains;
}

function detectRigidProps(
  field: AlphaMedialAxisField,
  creatureClass: UniversalCreatureClass,
  anatomy?: DrawingAnatomy
): AutoPropSpec[] {
  const props: AutoPropSpec[] = [];
  if (creatureClass !== 'humanoid' && creatureClass !== 'biped_tailed') return props;

  const { gw, gh, mask, dist } = field;
  const cx = anatomy?.centerX ?? (field.minX + field.maxX) * 0.5 / Math.max(1, gw - 1);
  const shoulderY = anatomy?.shoulderY ?? 0.40;
  const hipV = anatomy?.hipV ?? 0.65;
  const groundV = anatomy?.groundV ?? 0.95;
  const footLX = anatomy?.footLeftX ?? cx - 0.12;
  const footRX = anatomy?.footRightX ?? cx + 0.12;

  const scanHandSide = (side: 'left' | 'right') => {
    const handX = side === 'left' ? (anatomy?.handLeftX ?? cx - 0.25) : (anatomy?.handRightX ?? cx + 0.25);
    const handY = side === 'left' ? (anatomy?.handLeftY ?? 0.52) : (anatomy?.handRightY ?? 0.52);
    // Do not misclassify legs or torso edges as handheld props
    if (Math.abs(handX - cx) < 0.16) return;
    const hx = Math.max(1, Math.min(gw - 2, Math.round(handX * (gw - 1))));
    const hy = Math.max(1, Math.min(gh - 2, Math.round(handY * (gh - 1))));

    const bandHalfX = Math.max(4, Math.round(gw * 0.08));
    const measureContiguousRowSpan = (y: number): { count: number; minX: number; maxX: number } => {
      const row = y * gw;
      let seedX = -1;
      for (let dx = 0; dx <= bandHalfX; dx++) {
        if (hx - dx >= 0 && mask[row + hx - dx]) {
          seedX = hx - dx;
          break;
        }
        if (hx + dx < gw && mask[row + hx + dx]) {
          seedX = hx + dx;
          break;
        }
      }
      if (seedX < 0) return { count: 0, minX: gw, maxX: -1 };
      let lx = seedX;
      while (lx > 0 && mask[row + lx - 1]) lx--;
      let rx = seedX;
      while (rx + 1 < gw && mask[row + rx + 1]) rx++;
      return { count: rx - lx + 1, minX: lx, maxX: rx };
    };

    // Check vertical shaft below or above hand (cane, sword, umbrella, staff)
    const maxShaftWidthPx = Math.max(4, Math.round(gw * 0.075));
    let shaftRowsDown = 0;
    let shaftWidthSumDown = 0;
    let downMaxY = hy;
    let downMinX = gw;
    let downMaxX = 0;
    for (let y = hy; y < gh; y++) {
      const sp = measureContiguousRowSpan(y);
      if (sp.count > 0 && sp.count <= maxShaftWidthPx) {
        shaftRowsDown++;
        shaftWidthSumDown += sp.count;
        downMaxY = y;
        if (sp.minX < downMinX) downMinX = sp.minX;
        if (sp.maxX > downMaxX) downMaxX = sp.maxX;
      } else if (shaftRowsDown > 3) {
        break;
      }
    }

    const downLenNorm = (downMaxY - hy) / Math.max(1, gh - 1);
    const downCenterU = ((downMinX + downMaxX) * 0.5) / Math.max(1, gw - 1);
    const overlapsLegCol =
      Math.abs(downCenterU - footLX) < 0.055 || Math.abs(downCenterU - footRX) < 0.055;
    if (shaftRowsDown >= Math.max(8, Math.round(gh * 0.14)) && downLenNorm >= 0.15 && !overlapsLegCol) {
      const gripV = clampUV(Math.min(handY, hipV + 0.04));
      const tipV = clampUV(downMaxY / Math.max(1, gh - 1));
      const handBoneIndex = side === 'left' ? 14 : 16;
      const avgW = shaftWidthSumDown / shaftRowsDown / gw;
      const conf = clamp01(0.65 + (downLenNorm - 0.15) * 1.2 - avgW * 2);
      props.push({
        side,
        handBoneIndex,
        gripUV: { x: clampUV(handX), y: gripV },
        tipUV: { x: clampUV(((downMinX + downMaxX) * 0.5) / Math.max(1, gw - 1)), y: tipV },
        bboxNorm: {
          minU: clamp01(downMinX / Math.max(1, gw - 1)),
          minV: Math.min(gripV, tipV),
          maxU: clamp01(downMaxX / Math.max(1, gw - 1)),
          maxV: Math.max(gripV, tipV),
        },
        confidence: conf,
      });
      return;
    }

    // Check upward shaft (raised sword / staff — must be thin <= maxShaftWidthPx across full contiguous span)
    let shaftRowsUp = 0;
    let upMinY = hy;
    let upMinX = gw;
    let upMaxX = 0;
    for (let y = hy; y >= 0; y--) {
      const sp = measureContiguousRowSpan(y);
      if (sp.count > 0 && sp.count <= maxShaftWidthPx) {
        shaftRowsUp++;
        upMinY = y;
        if (sp.minX < upMinX) upMinX = sp.minX;
        if (sp.maxX > upMaxX) upMaxX = sp.maxX;
      } else if (shaftRowsUp > 3) {
        break;
      }
    }
    const upLenNorm = (hy - upMinY) / Math.max(1, gh - 1);
    if (
      shaftRowsUp >= Math.max(8, Math.round(gh * 0.14)) &&
      upLenNorm >= 0.15 &&
      handY > shoulderY - 0.05 &&
      dist[hy * gw + hx] >= 1.0 &&
      groundV > 0.5
    ) {
      const tipV = clampUV(upMinY / Math.max(1, gh - 1));
      const gripV = clampUV(handY);
      props.push({
        side,
        handBoneIndex: side === 'left' ? 14 : 16,
        gripUV: { x: clampUV(handX), y: gripV },
        tipUV: { x: clampUV(((upMinX + upMaxX) * 0.5) / Math.max(1, gw - 1)), y: tipV },
        bboxNorm: {
          minU: clamp01(upMinX / Math.max(1, gw - 1)),
          minV: tipV,
          maxU: clamp01(upMaxX / Math.max(1, gw - 1)),
          maxV: gripV,
        },
        confidence: clamp01(0.65 + (upLenNorm - 0.15)),
      });
    }
  };

  scanHandSide('left');
  scanHandSide('right');
  return props;
}

function buildJointLimits(creatureClass: UniversalCreatureClass): AutoJointLimitSpec[] {
  const boneCount = CREATURE_BONE_COUNTS[creatureClass];
  const limits: AutoJointLimitSpec[] = [];
  if (creatureClass === 'humanoid') {
    const specs: Array<[number, number, number, number]> = [
      [0, -0.45, 0.45, 0.85],
      [1, -0.40, 0.40, 0.78],
      [2, -0.55, 0.55, 0.75],
      [3, -1.65, 1.65, 0.55],
      [4, -1.95, 0.35, 0.65],
      [5, -1.65, 1.65, 0.55],
      [6, -0.35, 1.95, 0.65],
      [7, -1.25, 1.15, 0.60],
      [8, -0.15, 1.95, 0.70],
      [9, -1.15, 1.25, 0.60],
      [10, -1.95, 0.15, 0.70],
      [12, -0.42, 0.42, 0.80],
    ];
    for (const [boneIndex, minDeltaRad, maxDeltaRad, stiffness] of specs) {
      limits.push({ boneIndex, minDeltaRad, maxDeltaRad, stiffness });
    }
    return limits;
  }

  for (let bi = 0; bi < boneCount; bi++) {
    const isRoot = bi === 0;
    limits.push({
      boneIndex: bi,
      minDeltaRad: isRoot ? -0.48 : -0.85,
      maxDeltaRad: isRoot ? 0.48 : 0.85,
      stiffness: isRoot ? 0.82 : 0.62,
    });
  }
  return limits;
}

function buildRecommendedPinSpecs(
  field: AlphaMedialAxisField,
  creatureClass: UniversalCreatureClass,
  anatomy?: DrawingAnatomy,
  chains?: AutoSecondaryChainSpec[]
): AutoRigReport['recommendedPinSpecs'] {
  const minU = field.minX / Math.max(1, field.gw - 1);
  const maxU = field.maxX / Math.max(1, field.gw - 1);
  const minV = field.minY / Math.max(1, field.gh - 1);
  const maxV = field.maxY / Math.max(1, field.gh - 1);
  const uSpan = Math.max(0.15, maxU - minU);
  const vSpan = Math.max(0.15, maxV - minV);
  const cx = (minU + maxU) * 0.5;
  const cy = (minV + maxV) * 0.5;
  const boneCount = CREATURE_BONE_COUNTS[creatureClass];

  const pins: AutoRigReport['recommendedPinSpecs'] = [];
  if (creatureClass === 'humanoid') {
    const a = anatomy;
    pins.push(
      {
        id: 'pin_root',
        labelTr: 'Gövde',
        labelEn: 'Torso',
        role: 'root',
        x: clampUV(a?.centerX ?? cx),
        y: clampUV(a ? (a.neckY + a.hipV) * 0.54 : cy),
        boneIndex: 0,
      },
      {
        id: 'pin_head',
        labelTr: 'Baş',
        labelEn: 'Head',
        role: 'head',
        x: clampUV(a?.headCenterX ?? cx),
        y: clampUV(a?.headCenterY ?? minV + vSpan * 0.2),
        boneIndex: 2,
      },
      {
        id: 'pin_hand_l',
        labelTr: 'Sol El',
        labelEn: 'Left Hand',
        role: 'hand-l',
        x: clampUV(a?.handLeftX ?? minU + uSpan * 0.15),
        y: clampUV(a?.handLeftY ?? minV + vSpan * 0.48),
        boneIndex: 4,
      },
      {
        id: 'pin_hand_r',
        labelTr: 'Sağ El',
        labelEn: 'Right Hand',
        role: 'hand-r',
        x: clampUV(a?.handRightX ?? maxU - uSpan * 0.15),
        y: clampUV(a?.handRightY ?? minV + vSpan * 0.48),
        boneIndex: 6,
      },
      {
        id: 'pin_foot_l',
        labelTr: 'Sol Ayak',
        labelEn: 'Left Foot',
        role: 'foot-l',
        x: clampUV(a?.footLeftX ?? cx - uSpan * 0.16),
        y: clampUV(a ? Math.min(0.92, a.groundV - 0.04) : maxV - 0.04),
        boneIndex: 8,
      },
      {
        id: 'pin_foot_r',
        labelTr: 'Sağ Ayak',
        labelEn: 'Right Foot',
        role: 'foot-r',
        x: clampUV(a?.footRightX ?? cx + uSpan * 0.16),
        y: clampUV(a ? Math.min(0.92, a.groundV - 0.04) : maxV - 0.04),
        boneIndex: 10,
      }
    );
    const tailChain = chains?.find((c) => c.material === 'tail');
    if (tailChain) {
      pins.push({
        id: 'pin_tail',
        labelTr: 'Kuyruk',
        labelEn: 'Tail',
        role: 'tail',
        x: tailChain.tipUV.x,
        y: tailChain.tipUV.y,
        boneIndex: 0,
      });
    }
    return pins;
  }

  const headOnRight = detectHeadOnRight(field, creatureClass);
  const uAt = (t: number) => (headOnRight ? minU + t * uSpan : maxU - t * uSpan);

  if (creatureClass === 'quadruped') {
    pins.push(
      { id: 'pin_root', labelTr: 'Gövde', labelEn: 'Body', role: 'root', x: clampUV(cx), y: clampUV(minV + vSpan * 0.46), boneIndex: 0 },
      { id: 'pin_head', labelTr: 'Baş', labelEn: 'Head', role: 'head', x: clampUV(uAt(0.92)), y: clampUV(minV + vSpan * 0.24), boneIndex: 4 },
      { id: 'pin_hand_l', labelTr: 'Ön Sol', labelEn: 'Front Left', role: 'hand-l', x: clampUV(uAt(0.68)), y: clampUV(maxV - 0.04), boneIndex: 7 },
      { id: 'pin_hand_r', labelTr: 'Ön Sağ', labelEn: 'Front Right', role: 'hand-r', x: clampUV(uAt(0.80)), y: clampUV(maxV - 0.04), boneIndex: 10 },
      { id: 'pin_foot_l', labelTr: 'Arka Sol', labelEn: 'Back Left', role: 'foot-l', x: clampUV(uAt(0.24)), y: clampUV(maxV - 0.04), boneIndex: 13 },
      { id: 'pin_foot_r', labelTr: 'Arka Sağ', labelEn: 'Back Right', role: 'foot-r', x: clampUV(uAt(0.36)), y: clampUV(maxV - 0.04), boneIndex: 16 },
      { id: 'pin_tail', labelTr: 'Kuyruk', labelEn: 'Tail', role: 'tail', x: clampUV(uAt(0.05)), y: clampUV(minV + vSpan * 0.28), boneIndex: 18 }
    );
  } else if (creatureClass === 'avian_winged') {
    pins.push(
      { id: 'pin_root', labelTr: 'Gövde', labelEn: 'Body', role: 'root', x: clampUV(cx), y: clampUV(minV + vSpan * 0.52), boneIndex: 0 },
      { id: 'pin_head', labelTr: 'Baş', labelEn: 'Head', role: 'head', x: clampUV(cx), y: clampUV(minV + vSpan * 0.16), boneIndex: 3 },
      { id: 'pin_hand_l', labelTr: 'Sol Kanat', labelEn: 'Left Wing', role: 'hand-l', x: clampUV(minU + uSpan * 0.06), y: clampUV(minV + vSpan * 0.28), boneIndex: 6 },
      { id: 'pin_hand_r', labelTr: 'Sağ Kanat', labelEn: 'Right Wing', role: 'hand-r', x: clampUV(maxU - uSpan * 0.06), y: clampUV(minV + vSpan * 0.28), boneIndex: 9 },
      { id: 'pin_foot_l', labelTr: 'Sol Pençe', labelEn: 'Left Foot', role: 'foot-l', x: clampUV(cx - uSpan * 0.12), y: clampUV(maxV - 0.04), boneIndex: 11 },
      { id: 'pin_foot_r', labelTr: 'Sağ Pençe', labelEn: 'Right Foot', role: 'foot-r', x: clampUV(cx + uSpan * 0.12), y: clampUV(maxV - 0.04), boneIndex: 13 },
      { id: 'pin_tail', labelTr: 'Kuyruk', labelEn: 'Tail', role: 'tail', x: clampUV(cx), y: clampUV(maxV - 0.06), boneIndex: 15 }
    );
  } else if (creatureClass === 'aquatic_fish') {
    pins.push(
      { id: 'pin_root', labelTr: 'Gövde', labelEn: 'Body', role: 'root', x: clampUV(cx), y: clampUV(cy), boneIndex: 2 },
      { id: 'pin_head', labelTr: 'Baş', labelEn: 'Head', role: 'head', x: clampUV(uAt(0.88)), y: clampUV(cy), boneIndex: 0 },
      { id: 'pin_hand_l', labelTr: 'Alt Yüzgeç', labelEn: 'Ventral Fin', role: 'hand-l', x: clampUV(uAt(0.56)), y: clampUV(minV + vSpan * 0.80), boneIndex: 6 },
      { id: 'pin_hand_r', labelTr: 'Üst Yüzgeç', labelEn: 'Dorsal Fin', role: 'hand-r', x: clampUV(uAt(0.44)), y: clampUV(minV + vSpan * 0.18), boneIndex: 8 },
      { id: 'pin_tail', labelTr: 'Kuyruk', labelEn: 'Tail Fin', role: 'tail', x: clampUV(uAt(0.05)), y: clampUV(cy), boneIndex: 5 }
    );
  } else if (creatureClass === 'serpentine_tentacle') {
    const isHoriz = uSpan >= vSpan;
    if (isHoriz) {
      pins.push(
        { id: 'pin_root', labelTr: 'Gövde', labelEn: 'Body', role: 'root', x: clampUV(cx), y: clampUV(cy), boneIndex: 6 },
        { id: 'pin_head', labelTr: 'Baş', labelEn: 'Head', role: 'head', x: clampUV(uAt(0.94)), y: clampUV(cy), boneIndex: 0 },
        { id: 'pin_mid', labelTr: 'Kıvrım', labelEn: 'Mid Coil', role: 'custom', x: clampUV(uAt(0.38)), y: clampUV(cy), boneIndex: 10 },
        { id: 'pin_tail', labelTr: 'Kuyruk', labelEn: 'Tail', role: 'tail', x: clampUV(uAt(0.06)), y: clampUV(cy), boneIndex: 15 }
      );
    } else {
      pins.push(
        { id: 'pin_root', labelTr: 'Gövde', labelEn: 'Body', role: 'root', x: clampUV(cx), y: clampUV(cy), boneIndex: 6 },
        { id: 'pin_head', labelTr: 'Baş', labelEn: 'Head', role: 'head', x: clampUV(cx), y: clampUV(minV + vSpan * 0.06), boneIndex: 0 },
        { id: 'pin_mid', labelTr: 'Kıvrım', labelEn: 'Mid Coil', role: 'custom', x: clampUV(cx), y: clampUV(minV + vSpan * 0.62), boneIndex: 10 },
        { id: 'pin_tail', labelTr: 'Kuyruk', labelEn: 'Tail', role: 'tail', x: clampUV(cx), y: clampUV(maxV - vSpan * 0.06), boneIndex: 15 }
      );
    }
  } else if (creatureClass === 'biped_tailed') {
    pins.push(
      { id: 'pin_root', labelTr: 'Gövde', labelEn: 'Body', role: 'root', x: clampUV(cx), y: clampUV(minV + vSpan * 0.50), boneIndex: 0 },
      { id: 'pin_head', labelTr: 'Baş', labelEn: 'Head', role: 'head', x: clampUV(uAt(0.70)), y: clampUV(minV + vSpan * 0.14), boneIndex: 2 },
      { id: 'pin_hand_l', labelTr: 'Sol El', labelEn: 'Left Hand', role: 'hand-l', x: clampUV(uAt(0.76)), y: clampUV(minV + vSpan * 0.48), boneIndex: 4 },
      { id: 'pin_hand_r', labelTr: 'Sağ El', labelEn: 'Right Hand', role: 'hand-r', x: clampUV(uAt(0.70)), y: clampUV(minV + vSpan * 0.50), boneIndex: 6 },
      { id: 'pin_foot_l', labelTr: 'Sol Ayak', labelEn: 'Left Foot', role: 'foot-l', x: clampUV(uAt(0.46)), y: clampUV(maxV - 0.04), boneIndex: 18 },
      { id: 'pin_foot_r', labelTr: 'Sağ Ayak', labelEn: 'Right Foot', role: 'foot-r', x: clampUV(uAt(0.60)), y: clampUV(maxV - 0.04), boneIndex: 20 },
      { id: 'pin_tail', labelTr: 'Kuyruk', labelEn: 'Tail', role: 'tail', x: clampUV(uAt(0.05)), y: clampUV(minV + vSpan * 0.56), boneIndex: 23 }
    );
  } else {
    pins.push(
      { id: 'pin_root', labelTr: 'Gövde', labelEn: 'Body', role: 'root', x: clampUV(cx), y: clampUV(cy), boneIndex: 0 },
      { id: 'pin_head', labelTr: 'Tepe', labelEn: 'Crown', role: 'head', x: clampUV(cx), y: clampUV(minV + vSpan * 0.16), boneIndex: 1 },
      { id: 'pin_foot_l', labelTr: 'Sol Alt', labelEn: 'Base Left', role: 'foot-l', x: clampUV(cx - uSpan * 0.28), y: clampUV(maxV - 0.06), boneIndex: 2 },
      { id: 'pin_foot_r', labelTr: 'Sağ Alt', labelEn: 'Base Right', role: 'foot-r', x: clampUV(cx + uSpan * 0.28), y: clampUV(maxV - 0.06), boneIndex: 4 }
    );
  }

  for (let i = 0; i < pins.length; i++) {
    pins[i].boneIndex = Math.max(0, Math.min(boneCount - 1, pins[i].boneIndex));
  }
  return pins;
}

/**
 * Runs complete topological EDT + medial-axis analysis on an RGBA character image
 * without DOM/canvas allocations (`<= 8 ms` on 200x240, `< 1.5 MB` transient buffers).
 */
export function analyzeAutoRigRGBA(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options?: AnalyzeAutoRigOptions
): AutoRigReport {
  const field = computeAlphaEdtAndSkeleton(rgba, width, height, 160);
  const { creatureClass, confidence: creatureConfidence } = classifyCreatureFromMedialField(
    field,
    options?.anatomy,
    options?.creatureClass
  );

  const branches = traceSkeletonBranches(field);
  const secondaryChains = detectSecondaryChains(field, branches, creatureClass, options?.anatomy);
  const props = detectRigidProps(field, creatureClass, options?.anatomy);
  const jointLimits = buildJointLimits(creatureClass);
  const recommendedPinSpecs = buildRecommendedPinSpecs(
    field,
    creatureClass,
    options?.anatomy,
    secondaryChains
  );
  const bodyCapsulesNorm = buildBodyCapsulesNorm(field, creatureClass, options?.anatomy);

  const bw = Math.max(1, field.maxX - field.minX + 1);
  const bh = Math.max(1, field.maxY - field.minY + 1);
  const spanNorm = Math.max(bw / Math.max(1, field.gw), bh / Math.max(1, field.gh));
  const areaNorm = field.opaqueCount / Math.max(1, field.gw * field.gh);

  // Measure limb separation from lower/mid band runs + branch count
  const botBand = measureBandMetrics(field, 0.74, 0.94);
  const midBand = measureBandMetrics(field, 0.38, 0.65);
  const branchBonus = Math.min(0.25, field.endpoints.length * 0.045);
  const gapScore =
    creatureClass === 'humanoid' || creatureClass === 'quadruped' || creatureClass === 'biped_tailed'
      ? clamp01(0.42 + (botBand.avgRuns - 1.0) * 0.35 + (midBand.avgRuns - 1.0) * 0.15 + branchBonus)
      : clamp01(0.62 + branchBonus + (field.endpoints.length >= 2 ? 0.18 : 0));

  const landmarkConfidence = clamp01(
    field.opaqueCount < 48
      ? 0.22
      : 0.48 + 0.32 * creatureConfidence + (field.maxDist >= 3 ? 0.15 : 0.05) + (branches.length >= 2 ? 0.05 : 0)
  );
  const silhouetteContrast = field.silhouetteContrast;
  const overallScore = Math.max(
    0,
    Math.min(
      100,
      Math.round(100 * (0.30 * silhouetteContrast + 0.35 * gapScore + 0.35 * landmarkConfidence))
    )
  );

  const warnings: AutoRigQualityMetrics['warnings'] = [];
  if (field.opaqueCount < 64 || spanNorm < 0.14 || areaNorm < 0.012) {
    warnings.push('tiny_silhouette');
  }
  if (silhouetteContrast < 0.42) {
    warnings.push('low_contrast');
  }
  if (
    (creatureClass === 'humanoid' || creatureClass === 'quadruped' || creatureClass === 'biped_tailed') &&
    botBand.avgRuns < 1.25 &&
    gapScore < 0.58
  ) {
    warnings.push('merged_limbs');
  }
  if (field.touchedBorders >= 2 && spanNorm > 0.85) {
    warnings.push('clipped_extremity');
  }

  return {
    quality: {
      overallScore,
      silhouetteContrast,
      limbSeparation: gapScore,
      landmarkConfidence,
      detectedCreatureClass: creatureClass,
      creatureConfidence,
      secondaryChainCount: secondaryChains.length,
      rigidPropCount: props.length,
      warnings,
    },
    secondaryChains,
    props,
    jointLimits,
    recommendedPinSpecs,
    bodyCapsulesNorm,
  };
}

/**
 * Refines humanoid `DrawingAnatomy` landmarks using EDT medial-axis core and appendage detection
 * (handling raised arms above headEndV, wide vertical props, and asymmetric billowing capes)
 * without altering `analyzeDrawingAnatomyFromPixels` deterministic contract.
 */
export function refineHumanoidAnatomyWithAutoRig(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  baseAnatomy: DrawingAnatomy,
  autoRig?: AutoRigReport
): DrawingAnatomy {
  const refined: DrawingAnatomy = { ...baseAnatomy };
  if (width < 12 || height < 12 || rgba.length < width * height * 4) return refined;

  const report = autoRig ?? analyzeAutoRigRGBA(rgba, width, height, { anatomy: baseAnatomy });
  const field = computeAlphaEdtAndSkeleton(rgba, width, height, 128);
  if (field.opaqueCount < 32) return refined;

  const { gw, gh, mask, dist, minX, maxX, minY, maxY } = field;
  const topV = minY / Math.max(1, gh - 1);
  const botV = maxY / Math.max(1, gh - 1);
  const spanV = Math.max(0.2, botV - topV);

  // 1. Torso & Head medial-axis ridge center (resists asymmetric capes pulling centerX sideways)
  const hasCape = report.secondaryChains.some((c) => c.material === 'cape');
  const headRow0 = Math.max(minY, Math.floor((topV + spanV * 0.06) * (gh - 1)));
  const headRow1 = Math.min(maxY, Math.ceil((refined.headEndV - 0.02) * (gh - 1)));
  const torsoRow0 = Math.max(minY, Math.floor(refined.shoulderY * (gh - 1)));
  const torsoRow1 = Math.min(maxY, Math.ceil(refined.hipV * (gh - 1)));

  let torsoWeightedX = 0;
  let torsoWeightSum = 0;
  for (let y = torsoRow0; y <= torsoRow1; y++) {
    let rowMaxD = 0;
    const row = y * gw;
    for (let x = minX; x <= maxX; x++) {
      const d = dist[row + x];
      if (d > rowMaxD) {
        rowMaxD = d;
      }
    }
    if (rowMaxD >= 1.5) {
      let tieSum = 0;
      let tieCnt = 0;
      for (let x = minX; x <= maxX; x++) {
        if (dist[row + x] >= rowMaxD - 0.25) {
          tieSum += x;
          tieCnt++;
        }
      }
      if (tieCnt > 0) {
        const w = rowMaxD * rowMaxD;
        torsoWeightedX += (tieSum / tieCnt / Math.max(1, gw - 1)) * w;
        torsoWeightSum += w;
      }
    }
  }

  let headWeightedX = 0;
  let headWeightSum = 0;
  for (let y = headRow0; y <= headRow1; y++) {
    let rowMaxD = 0;
    const row = y * gw;
    const xLo = Math.max(minX, Math.floor((refined.centerX - 0.24) * (gw - 1)));
    const xHi = Math.min(maxX, Math.ceil((refined.centerX + 0.24) * (gw - 1)));
    for (let x = xLo; x <= xHi; x++) {
      const d = dist[row + x];
      if (d > rowMaxD) {
        rowMaxD = d;
      }
    }
    if (rowMaxD >= 1.5) {
      let tieSum = 0;
      let tieCnt = 0;
      for (let x = xLo; x <= xHi; x++) {
        if (dist[row + x] >= rowMaxD - 0.25) {
          tieSum += x;
          tieCnt++;
        }
      }
      if (tieCnt > 0) {
        const w = rowMaxD * rowMaxD;
        headWeightedX += (tieSum / tieCnt / Math.max(1, gw - 1)) * w;
        headWeightSum += w;
      }
    }
  }

  if (hasCape && torsoWeightSum > 0) {
    const ridgeCx = Math.max(0.26, Math.min(0.74, torsoWeightedX / torsoWeightSum));
    refined.centerX = refined.centerX * 0.25 + ridgeCx * 0.75;
    if (headWeightSum > 0) {
      const ridgeHeadX = Math.max(0.26, Math.min(0.74, headWeightedX / headWeightSum));
      refined.headCenterX = ridgeHeadX;
      refined.neckX = ridgeHeadX;
      refined.mouthX = ridgeHeadX;
    }
    const shHalf = Math.max(0.10, Math.min(0.18, (refined.shoulderRightX - refined.shoulderLeftX) * 0.5));
    refined.shoulderLeftX = Math.max(0.16, refined.headCenterX - shHalf);
    refined.shoulderRightX = Math.min(0.84, refined.headCenterX + shHalf);
  }

  // 2. Raised Arms detection (upper zone above headEndV, outside head core)
  const headCoreHalfU = Math.max(0.14, medianBandWidthNorm(field, topV, refined.headEndV) * 0.55);
  const upperEndRow = Math.min(maxY, Math.ceil((refined.shoulderY + 0.02) * (gh - 1)));
  const leftHeadLimCol = Math.floor((refined.headCenterX - Math.min(0.20, headCoreHalfU)) * (gw - 1));
  const rightHeadLimCol = Math.ceil((refined.headCenterX + Math.min(0.20, headCoreHalfU)) * (gw - 1));

  let raisedLMinY = gh;
  let raisedLMinX = gw;
  let raisedLCnt = 0;
  let raisedRMinY = gh;
  let raisedRMaxX = -1;
  let raisedRCnt = 0;

  for (let y = minY; y <= upperEndRow; y++) {
    const row = y * gw;
    for (let x = minX; x < leftHeadLimCol; x++) {
      if (!mask[row + x]) continue;
      raisedLCnt++;
      if (y < raisedLMinY || (y === raisedLMinY && x < raisedLMinX)) {
        raisedLMinY = y;
        raisedLMinX = x;
      }
    }
    for (let x = rightHeadLimCol + 1; x <= maxX; x++) {
      if (!mask[row + x]) continue;
      raisedRCnt++;
      if (y < raisedRMinY || (y === raisedRMinY && x > raisedRMaxX)) {
        raisedRMinY = y;
        raisedRMaxX = x;
      }
    }
  }

  let raisedArmL = false;
  let raisedArmR = false;
  if (raisedLCnt >= 6 && raisedLMinY < upperEndRow - 3) {
    const ru = Math.max(0.05, Math.min(refined.centerX - 0.14, raisedLMinX / Math.max(1, gw - 1)));
    const rv = Math.max(topV + 0.02, Math.min(refined.handLeftY, raisedLMinY / Math.max(1, gh - 1)));
    refined.handLeftX = ru;
    refined.handLeftY = rv;
    raisedArmL = true;
  }
  if (raisedRCnt >= 6 && raisedRMinY < upperEndRow - 3) {
    const ru = Math.min(0.95, Math.max(refined.centerX + 0.14, raisedRMaxX / Math.max(1, gw - 1)));
    const rv = Math.max(topV + 0.02, Math.min(refined.handRightY, raisedRMinY / Math.max(1, gh - 1)));
    refined.handRightX = ru;
    refined.handRightY = rv;
    raisedArmR = true;
  }

  // 3. Wide vertical prop refinement: keep hand anchored at prop gripUV rather than distal shaft tip
  for (let i = 0; i < report.props.length; i++) {
    const p = report.props[i];
    if (p.confidence < 0.5) continue;
    if (p.side === 'left' && !raisedArmL) {
      refined.handLeftX = p.gripUV.x;
      refined.handLeftY = p.gripUV.y;
    } else if (p.side === 'right' && !raisedArmR) {
      refined.handRightX = p.gripUV.x;
      refined.handRightY = p.gripUV.y;
    }
  }

  return refined;
}

import type { EyeLandmarkSpec, FacialArchetypeProfile } from '../types/masterRig';
import { div255Exact, premultiplyRgbaBytes } from './renderParitySpec';
import { scopeEpochGuard } from './scopeEpochGuard';

export const EYE_INPAINT_MAX_ROI_PX = 96;
export const EYE_INPAINT_SCRATCH_BUDGET_BYTES = 480 * 1024;
export const AUX_ATLAS_GUTTER_PX = 4;

const ATLAS_EXTRUDE_PX = 2;
const SOR_OMEGA = 1.65;
const SOR_ITERS = [16, 10, 8] as const; // Coarsest L2 -> L1 -> Finest L0

const L0_MAX_N = EYE_INPAINT_MAX_ROI_PX * EYE_INPAINT_MAX_ROI_PX; // 9,216
const L1_MAX_DIM = EYE_INPAINT_MAX_ROI_PX >> 1; // 48
const L1_MAX_N = L1_MAX_DIM * L1_MAX_DIM; // 2,304
const L2_MAX_DIM = EYE_INPAINT_MAX_ROI_PX >> 2; // 24
const L2_MAX_N = L2_MAX_DIM * L2_MAX_DIM; // 576
const PYR_TOTAL_N = L0_MAX_N + L1_MAX_N + L2_MAX_N; // 12,096

// Bit flags for L0 maskBuf
const BIT_TRANSPARENT = 1 << 0;
const BIT_O_EYE = 1 << 1;
const BIT_M_IRIS_RAW = 1 << 2;
const BIT_CATCHLIGHT = 1 << 3;
const BIT_H_IRIS = 1 << 4;
const BIT_B_SCLERA = 1 << 5;
const BIT_SCLERA_INTERIOR = 1 << 6;
const BIT_IRIS_FINAL = 1 << 7;

export interface FaceAuxAtlasData {
  atlasPremulRgba: Uint8Array;
  atlasW: 256 | 512;
  atlasH: 128 | 256;
  /** [u0, v0, uScale, vScale] per eye slot (up to 4) */
  eyeIrisAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array];
  eyeScleraAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array];
  mouthCavAtlasRect: Float32Array;
  /** Normalized rest-UV bounding boxes [cx, cy, invW, invH] */
  eyeBoxL: Float32Array;
  eyeBoxR: Float32Array;
  mouthBoxRest: Float32Array;
  maxGazeShiftUV: { du: number; dv: number };
  hasScleraTiles: boolean;
  hasMouthCavityTile: boolean;
}

export interface EyeInpaintAndAtlasResult {
  auxAtlas: FaceAuxAtlasData;
  /** Scratch RGBA with irises (& Mod-D mouth) cleanly replaced by sclera/skin for normalMapEngine.ts */
  normalMapScratchRgba: Uint8ClampedArray;
  elapsedMs: number;
  peakScratchBytes: number;
  usedPatchMatch: boolean;
}

interface EyeInpaintScratchPool {
  uPyr0: Float32Array;
  uPyr1: Float32Array;
  uPyr2: Float32Array;
  maskBuf: Uint8Array;
  validBuf: Uint8Array;
  grainBuf: Int16Array;
  bfsQ: Uint16Array;
  nnfBuf: Uint16Array;
  tileWork: Uint8ClampedArray;
  byteLength: number;
}

let _scratchPool: EyeInpaintScratchPool | null = null;
let _purgeHooksRegistered = false;
const _madHist = new Uint16Array(256);

function ensurePurgeHooks(): void {
  if (_purgeHooksRegistered) return;
  _purgeHooksRegistered = true;
  scopeEpochGuard.registerSessionPurgeHook(() => {
    _scratchPool = null;
  });
  scopeEpochGuard.registerCanvasPurgeHook(() => {
    _scratchPool = null;
  });
}

ensurePurgeHooks();

function acquireScratchPool(): EyeInpaintScratchPool {
  ensurePurgeHooks();
  if (_scratchPool) return _scratchPool;

  const uPyr0 = new Float32Array(L0_MAX_N * 4); // 147,456 B
  const uPyr1 = new Float32Array(L1_MAX_N * 4); // 36,864 B
  const uPyr2 = new Float32Array(L2_MAX_N * 4); // 9,216 B
  const maskBuf = new Uint8Array(PYR_TOTAL_N); // 12,096 B
  const validBuf = new Uint8Array(PYR_TOTAL_N); // 12,096 B
  const grainBuf = new Int16Array(L0_MAX_N * 3); // 55,296 B
  const bfsQ = new Uint16Array(L0_MAX_N); // 18,432 B
  const nnfBuf = new Uint16Array(L0_MAX_N); // 18,432 B
  const tileWork = new Uint8ClampedArray(L0_MAX_N * 4); // 36,864 B

  const byteLength =
    uPyr0.byteLength +
    uPyr1.byteLength +
    uPyr2.byteLength +
    maskBuf.byteLength +
    validBuf.byteLength +
    grainBuf.byteLength +
    bfsQ.byteLength +
    nnfBuf.byteLength +
    tileWork.byteLength; // 346,752 B (338.625 KB < 480 KB)

  _scratchPool = {
    uPyr0,
    uPyr1,
    uPyr2,
    maskBuf,
    validBuf,
    grainBuf,
    bfsQ,
    nnfBuf,
    tileWork,
    byteLength,
  };
  return _scratchPool;
}

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function clampByte(v: number): number {
  return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
}

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v | 0;
}

function rgbLum(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function rgbSat(r: number, g: number, b: number): number {
  const mx = r > g ? (r > b ? r : b) : g > b ? g : b;
  const mn = r < g ? (r < b ? r : b) : g < b ? g : b;
  return mx - mn;
}

function colorDist3(
  r1: number,
  g1: number,
  b1: number,
  r2: number,
  g2: number,
  b2: number
): number {
  const dr = r1 - r2;
  const dg = g1 - g2;
  const db = b1 - b2;
  return Math.sqrt(dr * dr + dg * dg + db * db);
}

interface EyeRoiSpec {
  x0: number;
  y0: number;
  rawW: number;
  rawH: number;
  roiW: number;
  roiH: number;
  cxLocal: number;
  cyLocal: number;
  rxLocal: number;
  ryLocal: number;
}

function computeEyeRoi(
  eye: EyeLandmarkSpec,
  width: number,
  height: number
): EyeRoiSpec {
  const sMax = Math.max(1, width, height);
  const cxPx = eye.centerUV.x * width - 0.5;
  const cyPx = eye.centerUV.y * height - 0.5;
  const baseR = Math.max(3, eye.radiusIso * sMax);

  let minX = cxPx - baseR;
  let maxX = cxPx + baseR;
  let minY = cyPx - baseR;
  let maxY = cyPx + baseR;

  if (eye.ring8UV && eye.ring8UV.length >= 16) {
    for (let i = 0; i < 16; i += 2) {
      const px = eye.ring8UV[i] * width - 0.5;
      const py = eye.ring8UV[i + 1] * height - 0.5;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
  }

  const eyeW = Math.max(4, maxX - minX);
  const eyeH = Math.max(4, maxY - minY);
  const pad = Math.max(4, Math.ceil(Math.max(eyeW, eyeH) * 0.35));

  const x0 = clampInt(Math.floor(minX - pad), 0, Math.max(0, width - 1));
  const y0 = clampInt(Math.floor(minY - pad), 0, Math.max(0, height - 1));
  const x1 = clampInt(Math.ceil(maxX + pad), x0, Math.max(0, width - 1));
  const y1 = clampInt(Math.ceil(maxY + pad), y0, Math.max(0, height - 1));

  const rawW = Math.max(1, x1 - x0 + 1);
  const rawH = Math.max(1, y1 - y0 + 1);
  const scaleDown = Math.max(1, rawW / EYE_INPAINT_MAX_ROI_PX, rawH / EYE_INPAINT_MAX_ROI_PX);
  const roiW = Math.max(1, Math.min(EYE_INPAINT_MAX_ROI_PX, Math.round(rawW / scaleDown)));
  const roiH = Math.max(1, Math.min(EYE_INPAINT_MAX_ROI_PX, Math.round(rawH / scaleDown)));

  const scaleX = roiW / rawW;
  const scaleY = roiH / rawH;

  return {
    x0,
    y0,
    rawW,
    rawH,
    roiW,
    roiH,
    cxLocal: (cxPx - x0) * scaleX,
    cyLocal: (cyPx - y0) * scaleY,
    rxLocal: Math.max(1.5, eyeW * 0.5 * scaleX),
    ryLocal: Math.max(1.5, eyeH * 0.5 * scaleY),
  };
}

function packTileWithGutterPremul(
  straightRgba: Uint8ClampedArray | Uint8Array,
  srcW: number,
  srcH: number,
  atlas: Uint8Array,
  atlasW: number,
  atlasH: number,
  ax: number,
  ay: number,
  dstW: number,
  dstH: number,
  forceTransparent = false
): Float32Array {
  if (
    dstW <= 0 ||
    dstH <= 0 ||
    ax < AUX_ATLAS_GUTTER_PX ||
    ay < AUX_ATLAS_GUTTER_PX ||
    ax + dstW + AUX_ATLAS_GUTTER_PX > atlasW ||
    ay + dstH + AUX_ATLAS_GUTTER_PX > atlasH
  ) {
    return new Float32Array([0, 0, 0, 0]);
  }

  if (forceTransparent) {
    for (let dy = -AUX_ATLAS_GUTTER_PX; dy < dstH + AUX_ATLAS_GUTTER_PX; dy++) {
      const dstRow = (ay + dy) * atlasW;
      for (let dx = -AUX_ATLAS_GUTTER_PX; dx < dstW + AUX_ATLAS_GUTTER_PX; dx++) {
        const doff = (dstRow + ax + dx) * 4;
        atlas[doff] = 0;
        atlas[doff + 1] = 0;
        atlas[doff + 2] = 0;
        atlas[doff + 3] = 0;
      }
    }
    return new Float32Array([ax / atlasW, ay / atlasH, dstW / atlasW, dstH / atlasH]);
  }

  // Fill interior [0..dstW-1, 0..dstH-1] plus 2px clamp-extruded border ring (outer 2px stays [0,0,0,0])
  for (let dy = -ATLAS_EXTRUDE_PX; dy < dstH + ATLAS_EXTRUDE_PX; dy++) {
    const cy = dy < 0 ? 0 : dy >= dstH ? dstH - 1 : dy;
    const sy = Math.min(srcH - 1, Math.floor((cy * srcH) / dstH));
    const dstRow = (ay + dy) * atlasW;
    const srcRow = sy * srcW;

    for (let dx = -ATLAS_EXTRUDE_PX; dx < dstW + ATLAS_EXTRUDE_PX; dx++) {
      const cx = dx < 0 ? 0 : dx >= dstW ? dstW - 1 : dx;
      const sx = Math.min(srcW - 1, Math.floor((cx * srcW) / dstW));
      const so = (srcRow + sx) * 4;
      const doff = (dstRow + ax + dx) * 4;
      const a = straightRgba[so + 3];
      if (a === 0) {
        atlas[doff] = 0;
        atlas[doff + 1] = 0;
        atlas[doff + 2] = 0;
        atlas[doff + 3] = 0;
      } else if (a === 255) {
        atlas[doff] = straightRgba[so];
        atlas[doff + 1] = straightRgba[so + 1];
        atlas[doff + 2] = straightRgba[so + 2];
        atlas[doff + 3] = 255;
      } else {
        atlas[doff] = div255Exact(straightRgba[so] * a);
        atlas[doff + 1] = div255Exact(straightRgba[so + 1] * a);
        atlas[doff + 2] = div255Exact(straightRgba[so + 2] * a);
        atlas[doff + 3] = a;
      }
    }
  }

  return new Float32Array([ax / atlasW, ay / atlasH, dstW / atlasW, dstH / atlasH]);
}

function medianOfSorted(arr: number[]): number {
  if (arr.length === 0) return 0;
  arr.sort((a, b) => a - b);
  return arr[arr.length >> 1];
}

function runUpperLashTangentGuard(
  tileWork: Uint8ClampedArray,
  maskBuf: Uint8Array,
  roiW: number,
  roiH: number,
  roi: EyeRoiSpec,
  isTransparentSclera: boolean,
  isLedVisor: boolean
): void {
  if (isTransparentSclera || isLedVisor) return;

  const eyeMinX = clampInt(Math.floor(roi.cxLocal - roi.rxLocal * 1.15), 0, roiW - 1);
  const eyeMaxX = clampInt(Math.ceil(roi.cxLocal + roi.rxLocal * 1.15), eyeMinX, roiW - 1);
  const eyeSpanW = Math.max(4, eyeMaxX - eyeMinX + 1);
  const quarterL = eyeMinX + Math.floor(eyeSpanW * 0.2);
  const quarterR = eyeMinX + Math.ceil(eyeSpanW * 0.8);
  const upperMaxY = clampInt(Math.ceil(roi.cyLocal + roi.ryLocal * 0.15), 0, roiH - 1);
  const eyeTopMinY = clampInt(Math.floor(roi.cyLocal - roi.ryLocal * 1.35), 0, upperMaxY);

  const cornerThicknesses: number[] = [];
  let sumLeftX = 0;
  let sumLeftY = 0;
  let cntLeft = 0;
  let sumRightX = 0;
  let sumRightY = 0;
  let cntRight = 0;
  let midTopY = upperMaxY;
  let midCount = 0;
  let sumMidX = 0;
  let sumMidY = 0;

  for (let lx = eyeMinX; lx <= eyeMaxX; lx++) {
    let topDarkY = -1;
    let runLen = 0;
    for (let ly = eyeTopMinY; ly <= upperMaxY; ly++) {
      const idx = ly * roiW + lx;
      const o = idx * 4;
      const isDark = tileWork[o + 3] >= 120 && rgbLum(tileWork[o], tileWork[o + 1], tileWork[o + 2]) < 85;
      if (isDark) {
        if (topDarkY < 0) topDarkY = ly;
        runLen++;
      } else if (topDarkY >= 0) {
        break;
      }
    }
    if (topDarkY < 0) continue;

    if (lx <= quarterL) {
      cornerThicknesses.push(runLen);
      sumLeftX += lx;
      sumLeftY += topDarkY;
      cntLeft++;
    } else if (lx >= quarterR) {
      cornerThicknesses.push(runLen);
      sumRightX += lx;
      sumRightY += topDarkY;
      cntRight++;
    } else {
      sumMidX += lx;
      sumMidY += topDarkY;
      midCount++;
      if (topDarkY < midTopY) midTopY = topDarkY;
    }
  }

  const tTyp = Math.max(1.5, medianOfSorted(cornerThicknesses));
  const lashDepth = Math.ceil(tTyp);

  const p0x = cntLeft > 0 ? sumLeftX / cntLeft : eyeMinX;
  const p0y = cntLeft > 0 ? sumLeftY / cntLeft : roi.cyLocal - roi.ryLocal * 0.7;
  const p2x = cntRight > 0 ? sumRightX / cntRight : eyeMaxX;
  const p2y = cntRight > 0 ? sumRightY / cntRight : roi.cyLocal - roi.ryLocal * 0.7;
  const mX = midCount > 0 ? sumMidX / midCount : roi.cxLocal;
  const mY = midCount > 0 ? sumMidY / midCount : roi.cyLocal - roi.ryLocal;
  // Quadratic Bezier passing through (mX, mY) at t = 0.5
  const p1y = 2 * mY - 0.5 * (p0y + p2y);
  const p1x = mX;
  void p1x;

  const spanX = Math.max(1, p2x - p0x);

  for (let ly = eyeTopMinY; ly <= roiH - 1; ly++) {
    for (let lx = eyeMinX; lx <= eyeMaxX; lx++) {
      const idx = ly * roiW + lx;
      const o = idx * 4;
      if (tileWork[o + 3] < 120) continue;
      if (rgbLum(tileWork[o], tileWork[o + 1], tileWork[o + 2]) >= 85) continue;

      const t = Math.max(0, Math.min(1, (lx - p0x) / spanX));
      const yLashTop = (1 - t) * (1 - t) * p0y + 2 * (1 - t) * t * p1y + t * t * p2y;

      if (lx > quarterL && lx < quarterR) {
        // B13 §2.4: release dark pixels strictly below y_lash_top(x) + ceil(t_typ) into M_interior
        if (ly <= yLashTop + lashDepth && ly <= roi.cyLocal) {
          maskBuf[idx] |= BIT_O_EYE;
        }
      } else if (ly <= yLashTop + lashDepth + 1) {
        maskBuf[idx] |= BIT_O_EYE;
      }
    }
  }
}

function estimateScleraAndSkinColor(
  tileWork: Uint8ClampedArray,
  maskBuf: Uint8Array,
  roiW: number,
  roiH: number,
  roi: EyeRoiSpec,
  isLedVisor: boolean
): {
  scleraR: number;
  scleraG: number;
  scleraB: number;
  hasWhiteSclera: boolean;
  skinR: number;
  skinG: number;
  skinB: number;
} {
  let wR = 0;
  let wG = 0;
  let wB = 0;
  let wCnt = 0;

  let oR = 0;
  let oG = 0;
  let oB = 0;
  let oCnt = 0;

  for (let ly = 0; ly < roiH; ly++) {
    const dy = (ly - roi.cyLocal) / Math.max(1, roi.ryLocal);
    const dy2 = dy * dy;
    for (let lx = 0; lx < roiW; lx++) {
      const dx = (lx - roi.cxLocal) / Math.max(1, roi.rxLocal);
      const d2 = dx * dx + dy2;
      const idx = ly * roiW + lx;
      const o = idx * 4;
      const a = tileWork[o + 3];
      if (a < 100 || (maskBuf[idx] & BIT_O_EYE) !== 0) continue;

      const r = tileWork[o];
      const g = tileWork[o + 1];
      const b = tileWork[o + 2];
      const lum = rgbLum(r, g, b);
      const sat = rgbSat(r, g, b);

      if (d2 <= 0.9025 && !isLedVisor && lum > 205 && sat < 45) {
        wR += r;
        wG += g;
        wB += b;
        wCnt++;
      } else if (d2 >= 0.9025 && d2 <= 2.7225) {
        if (isLedVisor ? lum < 90 : lum >= 85) {
          oR += r;
          oG += g;
          oB += b;
          oCnt++;
        }
      }
    }
  }

  // Fallback outer sample across non-dark ROI border if ring had few pixels
  if (oCnt < 4) {
    for (let ly = 0; ly < roiH; ly++) {
      for (let lx = 0; lx < roiW; lx++) {
        if (lx !== 0 && lx !== roiW - 1 && ly !== 0 && ly !== roiH - 1) continue;
        const o = (ly * roiW + lx) * 4;
        if (tileWork[o + 3] < 100) continue;
        const lum = rgbLum(tileWork[o], tileWork[o + 1], tileWork[o + 2]);
        if (isLedVisor ? lum < 100 : lum >= 80) {
          oR += tileWork[o];
          oG += tileWork[o + 1];
          oB += tileWork[o + 2];
          oCnt++;
        }
      }
    }
  }

  const skinR = oCnt > 0 ? oR / oCnt : isLedVisor ? 22 : 240;
  const skinG = oCnt > 0 ? oG / oCnt : isLedVisor ? 28 : 206;
  const skinB = oCnt > 0 ? oB / oCnt : isLedVisor ? 40 : 182;

  const hasWhiteSclera = wCnt >= 6;
  return {
    scleraR: hasWhiteSclera ? wR / wCnt : skinR,
    scleraG: hasWhiteSclera ? wG / wCnt : skinG,
    scleraB: hasWhiteSclera ? wB / wCnt : skinB,
    hasWhiteSclera,
    skinR,
    skinG,
    skinB,
  };
}

function segmentIrisAndCatchlights(
  tileWork: Uint8ClampedArray,
  maskBuf: Uint8Array,
  validBuf: Uint8Array,
  bfsQ: Uint16Array,
  roiW: number,
  roiH: number,
  roi: EyeRoiSpec,
  eye: EyeLandmarkSpec,
  isTransparentSclera: boolean,
  isLedVisor: boolean,
  scleraInfo: ReturnType<typeof estimateScleraAndSkinColor>
): { irisArea: number; hasCatchlights: boolean } {
  const roiN = roiW * roiH;
  let rawCount = 0;

  for (let ly = 0; ly < roiH; ly++) {
    const dy = (ly - roi.cyLocal) / Math.max(1, roi.ryLocal);
    const dy2 = dy * dy;
    for (let lx = 0; lx < roiW; lx++) {
      const dx = (lx - roi.cxLocal) / Math.max(1, roi.rxLocal);
      if (dx * dx + dy2 > 1.1664) continue;

      const idx = ly * roiW + lx;
      if ((maskBuf[idx] & BIT_O_EYE) !== 0) continue;
      const o = idx * 4;
      const a = tileWork[o + 3];
      if (a < (isTransparentSclera ? 36 : 90)) continue;

      const r = tileWork[o];
      const g = tileWork[o + 1];
      const b = tileWork[o + 2];
      const lum = rgbLum(r, g, b);
      const sat = rgbSat(r, g, b);

      let isIris = false;
      if (isTransparentSclera) {
        isIris = lum < 155;
      } else if (isLedVisor) {
        isIris = lum > 90 || sat > 45;
      } else if (scleraInfo.hasWhiteSclera) {
        const distSclera = colorDist3(r, g, b, scleraInfo.scleraR, scleraInfo.scleraG, scleraInfo.scleraB);
        isIris = distSclera > 34 && !(lum > 235 && sat < 35);
      } else {
        const distSkin = colorDist3(r, g, b, scleraInfo.skinR, scleraInfo.skinG, scleraInfo.skinB);
        isIris = lum < 115 || distSkin > 42;
      }

      if (isIris) {
        maskBuf[idx] |= BIT_M_IRIS_RAW;
        rawCount++;
      }
    }
  }

  // Fallback if eye center pixel had no hits (e.g. tiny dot eye slightly offset)
  if (rawCount === 0 && !isTransparentSclera) {
    const cx = clampInt(Math.round(roi.cxLocal), 0, roiW - 1);
    const cy = clampInt(Math.round(roi.cyLocal), 0, roiH - 1);
    const idx = cy * roiW + cx;
    if ((maskBuf[idx] & BIT_TRANSPARENT) === 0) {
      maskBuf[idx] |= BIT_M_IRIS_RAW;
      rawCount = 1;
    }
  }

  // Guard 2B: Catchlight topological exclusion (sat < 35 && lum > 235, area <= 0.32 * irisArea, >= 55% rim-shared)
  let hasCatchlights = false;
  if (
    !isTransparentSclera &&
    !isLedVisor &&
    rawCount >= 8 &&
    (eye.visualKind === 'anime_multitone' || rawCount >= 24)
  ) {
    validBuf.fill(0, 0, roiN);
    const visited = validBuf;
    for (let start = 0; start < roiN; start++) {
      if (visited[start] || (maskBuf[start] & BIT_M_IRIS_RAW) !== 0) continue;
      const sx = start % roiW;
      const sy = (start - sx) / roiW;
      const dxN = (sx - roi.cxLocal) / Math.max(1, roi.rxLocal);
      const dyN = (sy - roi.cyLocal) / Math.max(1, roi.ryLocal);
      if (dxN * dxN + dyN * dyN > 1.0) continue;

      const o = start * 4;
      if (tileWork[o + 3] < 140) continue;
      if (rgbSat(tileWork[o], tileWork[o + 1], tileWork[o + 2]) >= 35) continue;
      if (rgbLum(tileWork[o], tileWork[o + 1], tileWork[o + 2]) <= 235) continue;

      let qh = 0;
      let qt = 0;
      bfsQ[qt++] = start;
      visited[start] = 1;

      let compArea = 0;
      let touchesBoundary = false;
      let rimTotal = 0;
      let rimSharedIris = 0;

      while (qh < qt) {
        const cur = bfsQ[qh++];
        compArea++;
        const cx = cur % roiW;
        const cy = (cur - cx) / roiW;
        if (cx === 0 || cx === roiW - 1 || cy === 0 || cy === roiH - 1) touchesBoundary = true;

        for (let k = 0; k < 4; k++) {
          const ni =
            k === 0
              ? cx > 0 ? cur - 1 : -1
              : k === 1
                ? cx + 1 < roiW ? cur + 1 : -1
                : k === 2
                  ? cy > 0 ? cur - roiW : -1
                  : cy + 1 < roiH ? cur + roiW : -1;
          if (ni < 0 || visited[ni]) continue;
          const no = ni * 4;
          const isBright =
            tileWork[no + 3] >= 140 &&
            rgbSat(tileWork[no], tileWork[no + 1], tileWork[no + 2]) < 35 &&
            rgbLum(tileWork[no], tileWork[no + 1], tileWork[no + 2]) > 235;
          if (isBright && (maskBuf[ni] & BIT_M_IRIS_RAW) === 0) {
            visited[ni] = 1;
            bfsQ[qt++] = ni;
          } else {
            rimTotal++;
            if ((maskBuf[ni] & BIT_M_IRIS_RAW) !== 0) {
              rimSharedIris++;
            }
          }
        }
      }

      if (
        !touchesBoundary &&
        compArea <= Math.max(1, rawCount * 0.32) &&
        rimTotal > 0 &&
        rimSharedIris / rimTotal >= 0.55
      ) {
        hasCatchlights = true;
        for (let k = 0; k < qt; k++) {
          maskBuf[bfsQ[k]] |= BIT_CATCHLIGHT;
        }
      }
    }
  }

  let finalIrisArea = 0;
  for (let i = 0; i < roiN; i++) {
    if ((maskBuf[i] & BIT_M_IRIS_RAW) !== 0 && (maskBuf[i] & BIT_CATCHLIGHT) === 0) {
      maskBuf[i] |= BIT_IRIS_FINAL;
      finalIrisArea++;
    }
  }

  return { irisArea: finalIrisArea, hasCatchlights };
}

function runPyramidalHarmonicSor(
  pool: EyeInpaintScratchPool,
  roiW: number,
  roiH: number,
  scleraR: number,
  scleraG: number,
  scleraB: number
): void {
  const roiN = roiW * roiH;
  const w1 = Math.max(1, (roiW + 1) >> 1);
  const h1 = Math.max(1, (roiH + 1) >> 1);
  const n1 = w1 * h1;
  const w2 = Math.max(1, (w1 + 1) >> 1);
  const h2 = Math.max(1, (h1 + 1) >> 1);
  const n2 = w2 * h2;

  const l1MaskOff = L0_MAX_N;
  const l2MaskOff = L0_MAX_N + L1_MAX_N;

  const { uPyr0, uPyr1, uPyr2, maskBuf, validBuf, tileWork } = pool;

  // Initialize L0
  for (let i = 0; i < roiN; i++) {
    const m = maskBuf[i];
    const o4 = i * 4;
    if ((m & BIT_B_SCLERA) !== 0) {
      validBuf[i] = 1;
      uPyr0[o4] = tileWork[o4];
      uPyr0[o4 + 1] = tileWork[o4 + 1];
      uPyr0[o4 + 2] = tileWork[o4 + 2];
      uPyr0[o4 + 3] = tileWork[o4 + 3];
    } else if ((m & BIT_H_IRIS) !== 0) {
      validBuf[i] = 0;
      uPyr0[o4] = scleraR;
      uPyr0[o4 + 1] = scleraG;
      uPyr0[o4 + 2] = scleraB;
      uPyr0[o4 + 3] = 255;
    } else {
      validBuf[i] = 0;
      uPyr0[o4] = 0;
      uPyr0[o4 + 1] = 0;
      uPyr0[o4 + 2] = 0;
      uPyr0[o4 + 3] = 0;
    }
  }

  // Downsample L0 -> L1 over M_valid = B_sclera U H_iris
  for (let y1 = 0; y1 < h1; y1++) {
    const sy0 = y1 * 2;
    for (let x1 = 0; x1 < w1; x1++) {
      const sx0 = x1 * 2;
      const dst = y1 * w1 + x1;
      let bSumR = 0, bSumG = 0, bSumB = 0, bSumA = 0, bCnt = 0;
      let hSumR = 0, hSumG = 0, hSumB = 0, hSumA = 0, hCnt = 0;

      for (let dy = 0; dy < 2; dy++) {
        const sy = sy0 + dy;
        if (sy >= roiH) continue;
        for (let dx = 0; dx < 2; dx++) {
          const sx = sx0 + dx;
          if (sx >= roiW) continue;
          const sIdx = sy * roiW + sx;
          const m = maskBuf[sIdx];
          if ((m & (BIT_B_SCLERA | BIT_H_IRIS)) === 0) continue;
          const so4 = sIdx * 4;
          if ((m & BIT_B_SCLERA) !== 0) {
            bSumR += uPyr0[so4];
            bSumG += uPyr0[so4 + 1];
            bSumB += uPyr0[so4 + 2];
            bSumA += uPyr0[so4 + 3];
            bCnt++;
          } else {
            hSumR += uPyr0[so4];
            hSumG += uPyr0[so4 + 1];
            hSumB += uPyr0[so4 + 2];
            hSumA += uPyr0[so4 + 3];
            hCnt++;
          }
        }
      }

      const d4 = dst * 4;
      if (bCnt > 0) {
        maskBuf[l1MaskOff + dst] = 1;
        validBuf[l1MaskOff + dst] = 1;
        uPyr1[d4] = bSumR / bCnt;
        uPyr1[d4 + 1] = bSumG / bCnt;
        uPyr1[d4 + 2] = bSumB / bCnt;
        uPyr1[d4 + 3] = bSumA / bCnt;
      } else if (hCnt > 0) {
        maskBuf[l1MaskOff + dst] = 1;
        validBuf[l1MaskOff + dst] = 0;
        uPyr1[d4] = hSumR / hCnt;
        uPyr1[d4 + 1] = hSumG / hCnt;
        uPyr1[d4 + 2] = hSumB / hCnt;
        uPyr1[d4 + 3] = hSumA / hCnt;
      } else {
        maskBuf[l1MaskOff + dst] = 0;
        validBuf[l1MaskOff + dst] = 0;
      }
    }
  }

  // Downsample L1 -> L2 over M_valid
  for (let y2 = 0; y2 < h2; y2++) {
    const sy0 = y2 * 2;
    for (let x2 = 0; x2 < w2; x2++) {
      const sx0 = x2 * 2;
      const dst = y2 * w2 + x2;
      let bSumR = 0, bSumG = 0, bSumB = 0, bSumA = 0, bCnt = 0;
      let hSumR = 0, hSumG = 0, hSumB = 0, hSumA = 0, hCnt = 0;

      for (let dy = 0; dy < 2; dy++) {
        const sy = sy0 + dy;
        if (sy >= h1) continue;
        for (let dx = 0; dx < 2; dx++) {
          const sx = sx0 + dx;
          if (sx >= w1) continue;
          const sIdx = sy * w1 + sx;
          if (!maskBuf[l1MaskOff + sIdx]) continue;
          const so4 = sIdx * 4;
          if (validBuf[l1MaskOff + sIdx]) {
            bSumR += uPyr1[so4];
            bSumG += uPyr1[so4 + 1];
            bSumB += uPyr1[so4 + 2];
            bSumA += uPyr1[so4 + 3];
            bCnt++;
          } else {
            hSumR += uPyr1[so4];
            hSumG += uPyr1[so4 + 1];
            hSumB += uPyr1[so4 + 2];
            hSumA += uPyr1[so4 + 3];
            hCnt++;
          }
        }
      }

      const d4 = dst * 4;
      if (bCnt > 0) {
        maskBuf[l2MaskOff + dst] = 1;
        validBuf[l2MaskOff + dst] = 1;
        uPyr2[d4] = bSumR / bCnt;
        uPyr2[d4 + 1] = bSumG / bCnt;
        uPyr2[d4 + 2] = bSumB / bCnt;
        uPyr2[d4 + 3] = bSumA / bCnt;
      } else if (hCnt > 0) {
        maskBuf[l2MaskOff + dst] = 1;
        validBuf[l2MaskOff + dst] = 0;
        uPyr2[d4] = hSumR / hCnt;
        uPyr2[d4 + 1] = hSumG / hCnt;
        uPyr2[d4 + 2] = hSumB / hCnt;
        uPyr2[d4 + 3] = hSumA / hCnt;
      } else {
        maskBuf[l2MaskOff + dst] = 0;
        validBuf[l2MaskOff + dst] = 0;
      }
    }
  }

  const runSorLevel = (
    u: Float32Array,
    w: number,
    h: number,
    mOff: number,
    iters: number,
    isL0: boolean
  ): void => {
    const oneMinusOmega = 1 - SOR_OMEGA;
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const i = row + x;
          if (validBuf[mOff + i]) continue;
          if (isL0) {
            if ((maskBuf[i] & BIT_H_IRIS) === 0) continue;
          } else {
            if (!maskBuf[mOff + i]) continue;
          }

          let sr = 0, sg = 0, sb = 0, sa = 0, cnt = 0;
          if (x > 0) {
            const ni = i - 1;
            const active = isL0
              ? (maskBuf[ni] & (BIT_B_SCLERA | BIT_H_IRIS)) !== 0
              : maskBuf[mOff + ni] !== 0;
            if (active) {
              const no = ni * 4;
              sr += u[no]; sg += u[no + 1]; sb += u[no + 2]; sa += u[no + 3]; cnt++;
            }
          }
          if (x + 1 < w) {
            const ni = i + 1;
            const active = isL0
              ? (maskBuf[ni] & (BIT_B_SCLERA | BIT_H_IRIS)) !== 0
              : maskBuf[mOff + ni] !== 0;
            if (active) {
              const no = ni * 4;
              sr += u[no]; sg += u[no + 1]; sb += u[no + 2]; sa += u[no + 3]; cnt++;
            }
          }
          if (y > 0) {
            const ni = i - w;
            const active = isL0
              ? (maskBuf[ni] & (BIT_B_SCLERA | BIT_H_IRIS)) !== 0
              : maskBuf[mOff + ni] !== 0;
            if (active) {
              const no = ni * 4;
              sr += u[no]; sg += u[no + 1]; sb += u[no + 2]; sa += u[no + 3]; cnt++;
            }
          }
          if (y + 1 < h) {
            const ni = i + w;
            const active = isL0
              ? (maskBuf[ni] & (BIT_B_SCLERA | BIT_H_IRIS)) !== 0
              : maskBuf[mOff + ni] !== 0;
            if (active) {
              const no = ni * 4;
              sr += u[no]; sg += u[no + 1]; sb += u[no + 2]; sa += u[no + 3]; cnt++;
            }
          }

          if (cnt > 0) {
            const invC = 1 / cnt;
            const o4 = i * 4;
            u[o4] = Math.max(0, Math.min(255, oneMinusOmega * u[o4] + SOR_OMEGA * sr * invC));
            u[o4 + 1] = Math.max(0, Math.min(255, oneMinusOmega * u[o4 + 1] + SOR_OMEGA * sg * invC));
            u[o4 + 2] = Math.max(0, Math.min(255, oneMinusOmega * u[o4 + 2] + SOR_OMEGA * sb * invC));
            u[o4 + 3] = Math.max(0, Math.min(255, oneMinusOmega * u[o4 + 3] + SOR_OMEGA * sa * invC));
          }
        }
      }
    }
  };

  const upsampleWarmStart = (
    coarse: Float32Array,
    cw: number,
    ch: number,
    cmOff: number,
    fine: Float32Array,
    fw: number,
    fh: number,
    fmOff: number,
    fineIsL0: boolean
  ): void => {
    for (let fy = 0; fy < fh; fy++) {
      const cyF = (fy + 0.5) * 0.5 - 0.5;
      const cy0 = clampInt(Math.floor(cyF), 0, ch - 1);
      const cy1 = clampInt(cy0 + 1, 0, ch - 1);
      const wy = Math.max(0, Math.min(1, cyF - cy0));
      for (let fx = 0; fx < fw; fx++) {
        const fi = fy * fw + fx;
        if (validBuf[fmOff + fi]) continue;
        if (fineIsL0) {
          if ((maskBuf[fi] & BIT_H_IRIS) === 0) continue;
        } else {
          if (!maskBuf[fmOff + fi]) continue;
        }

        const cxF = (fx + 0.5) * 0.5 - 0.5;
        const cx0 = clampInt(Math.floor(cxF), 0, cw - 1);
        const cx1 = clampInt(cx0 + 1, 0, cw - 1);
        const wx = Math.max(0, Math.min(1, cxF - cx0));
        const wx0 = 1 - wx;
        const wy0 = 1 - wy;

        const r0c = cy0 * cw;
        const r1c = cy1 * cw;
        const ci0 = r0c + cx0;
        const ci1 = r0c + cx1;
        const ci2 = r1c + cx0;
        const ci3 = r1c + cx1;

        let sr = 0, sg = 0, sb = 0, sa = 0, ws = 0;
        if (maskBuf[cmOff + ci0]) {
          const wt = wx0 * wy0;
          const co = ci0 * 4;
          sr += coarse[co] * wt; sg += coarse[co + 1] * wt; sb += coarse[co + 2] * wt; sa += coarse[co + 3] * wt; ws += wt;
        }
        if (maskBuf[cmOff + ci1]) {
          const wt = wx * wy0;
          const co = ci1 * 4;
          sr += coarse[co] * wt; sg += coarse[co + 1] * wt; sb += coarse[co + 2] * wt; sa += coarse[co + 3] * wt; ws += wt;
        }
        if (maskBuf[cmOff + ci2]) {
          const wt = wx0 * wy;
          const co = ci2 * 4;
          sr += coarse[co] * wt; sg += coarse[co + 1] * wt; sb += coarse[co + 2] * wt; sa += coarse[co + 3] * wt; ws += wt;
        }
        if (maskBuf[cmOff + ci3]) {
          const wt = wx * wy;
          const co = ci3 * 4;
          sr += coarse[co] * wt; sg += coarse[co + 1] * wt; sb += coarse[co + 2] * wt; sa += coarse[co + 3] * wt; ws += wt;
        }
        if (ws > 1e-6) {
          const fo = fi * 4;
          fine[fo] = sr / ws;
          fine[fo + 1] = sg / ws;
          fine[fo + 2] = sb / ws;
          fine[fo + 3] = sa / ws;
        }
      }
    }
  };

  void n2;
  void n1;
  runSorLevel(uPyr2, w2, h2, l2MaskOff, SOR_ITERS[0], false);
  upsampleWarmStart(uPyr2, w2, h2, l2MaskOff, uPyr1, w1, h1, l1MaskOff, false);
  runSorLevel(uPyr1, w1, h1, l1MaskOff, SOR_ITERS[1], false);
  upsampleWarmStart(uPyr1, w1, h1, l1MaskOff, uPyr0, roiW, roiH, 0, true);
  runSorLevel(uPyr0, roiW, roiH, 0, SOR_ITERS[2], true);
}

function patchCost5x5(
  uPyr0: Float32Array,
  maskBuf: Uint8Array,
  roiW: number,
  roiH: number,
  px: number,
  py: number,
  qx: number,
  qy: number,
  limit: number
): number {
  let cost = 0;
  for (let dy = -2; dy <= 2; dy += 2) {
    const npy = py + dy;
    const nqy = qy + dy;
    if (npy < 0 || npy >= roiH || nqy < 0 || nqy >= roiH) {
      cost += 1200;
      if (cost >= limit) return cost;
      continue;
    }
    const pRow = npy * roiW;
    const qRow = nqy * roiW;
    for (let dx = -2; dx <= 2; dx += 2) {
      const npx = px + dx;
      const nqx = qx + dx;
      if (npx < 0 || npx >= roiW || nqx < 0 || nqx >= roiW) {
        cost += 400;
        continue;
      }
      const qi = qRow + nqx;
      if ((maskBuf[qi] & (BIT_B_SCLERA | BIT_H_IRIS)) === 0) {
        cost += 400;
        continue;
      }
      const po4 = (pRow + npx) * 4;
      const qo4 = qi * 4;
      const dr = uPyr0[po4] - uPyr0[qo4];
      const dg = uPyr0[po4 + 1] - uPyr0[qo4 + 1];
      const db = uPyr0[po4 + 2] - uPyr0[qo4 + 2];
      cost += dr * dr + dg * dg + db * db;
    }
    if (cost >= limit) return cost;
  }
  return cost;
}

function runPatchMatchGrainSynthesis(
  pool: EyeInpaintScratchPool,
  roiW: number,
  roiH: number,
  profileGrainSigma: number,
  seedKey: number
): boolean {
  const roiN = roiW * roiH;
  const { uPyr0, maskBuf, grainBuf, nnfBuf, bfsQ } = pool;

  let srcCount = 0;
  let holeCount = 0;
  let minR = 255, maxR = 0;
  let minG = 255, maxG = 0;
  let minB = 255, maxB = 0;

  for (let i = 0; i < roiN; i++) {
    if ((maskBuf[i] & BIT_H_IRIS) !== 0) holeCount++;
    if ((maskBuf[i] & BIT_B_SCLERA) === 0) continue;

    const o4 = i * 4;
    const r = uPyr0[o4];
    const g = uPyr0[o4 + 1];
    const b = uPyr0[o4 + 2];
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
    if (g < minG) minG = g;
    if (g > maxG) maxG = g;
    if (b < minB) minB = b;
    if (b > maxB) maxB = b;

    const x = i % roiW;
    const y = (i - x) / roiW;
    const has4 =
      x > 0 &&
      x + 1 < roiW &&
      y > 0 &&
      y + 1 < roiH &&
      (maskBuf[i - 1] & BIT_B_SCLERA) !== 0 &&
      (maskBuf[i + 1] & BIT_B_SCLERA) !== 0 &&
      (maskBuf[i - roiW] & BIT_B_SCLERA) !== 0 &&
      (maskBuf[i + roiW] & BIT_B_SCLERA) !== 0;

    if (has4) {
      maskBuf[i] |= BIT_SCLERA_INTERIOR;
      bfsQ[srcCount++] = i;
    }
  }

  if (srcCount < 9 || holeCount === 0) {
    // Fallback to all B_sclera if interior is tiny
    srcCount = 0;
    for (let i = 0; i < roiN; i++) {
      if ((maskBuf[i] & BIT_B_SCLERA) !== 0) {
        maskBuf[i] |= BIT_SCLERA_INTERIOR;
        bfsQ[srcCount++] = i;
      }
    }
    if (srcCount < 6 || holeCount === 0) return false;
  }

  // Compute high-pass grain residual r(p) = I(p) - G_{3x3}(I)(p) on B_sclera_interior
  // Ignore sharp cel/AA borders (maxLum - minLum > 45) and measure MAD sigma (matching faceDecomposition)
  _madHist.fill(0);
  const madHist = _madHist;
  let flatCount = 0;
  for (let k = 0; k < srcCount; k++) {
    const idx = bfsQ[k];
    const x = idx % roiW;
    const y = (idx - x) / roiW;
    let sr = 0, sg = 0, sb = 0, wtSum = 0;
    let minL = 255, maxL = 0;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < 0 || ny >= roiH) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= roiW) continue;
        const ni = ny * roiW + nx;
        if ((maskBuf[ni] & BIT_B_SCLERA) === 0) continue;
        const wt = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
        const no4 = ni * 4;
        const nr = uPyr0[no4];
        const ng = uPyr0[no4 + 1];
        const nb = uPyr0[no4 + 2];
        const nl = 0.299 * nr + 0.587 * ng + 0.114 * nb;
        if (nl < minL) minL = nl;
        if (nl > maxL) maxL = nl;
        sr += nr * wt;
        sg += ng * wt;
        sb += nb * wt;
        wtSum += wt;
      }
    }
    const o4 = idx * 4;
    const dr = uPyr0[o4] - sr / Math.max(1, wtSum);
    const dg = uPyr0[o4 + 1] - sg / Math.max(1, wtSum);
    const db = uPyr0[o4 + 2] - sb / Math.max(1, wtSum);
    const gOff = idx * 3;
    grainBuf[gOff] = Math.max(-32000, Math.min(32000, Math.round(dr * 16)));
    grainBuf[gOff + 1] = Math.max(-32000, Math.min(32000, Math.round(dg * 16)));
    grainBuf[gOff + 2] = Math.max(-32000, Math.min(32000, Math.round(db * 16)));
    if (maxL - minL <= 45) {
      const absDLum = Math.abs(0.299 * dr + 0.587 * dg + 0.114 * db);
      const bin = Math.min(255, Math.round(absDLum * 4));
      madHist[bin]++;
      flatCount++;
    }
  }

  let measuredSigma = 0;
  if (flatCount >= 8) {
    const half = flatCount >> 1;
    let acc = 0;
    for (let b = 0; b < 256; b++) {
      acc += madHist[b];
      if (acc > half) {
        measuredSigma = (b * 0.25) * 1.4826;
        break;
      }
    }
  }
  if (profileGrainSigma <= 1.2 && measuredSigma <= 1.2) {
    return false;
  }

  // Compute tight bbox of H_iris
  let hMinX = roiW - 1, hMaxX = 0, hMinY = roiH - 1, hMaxY = 0;
  for (let y = 0; y < roiH; y++) {
    const row = y * roiW;
    for (let x = 0; x < roiW; x++) {
      if ((maskBuf[row + x] & BIT_H_IRIS) !== 0) {
        if (x < hMinX) hMinX = x;
        if (x > hMaxX) hMaxX = x;
        if (y < hMinY) hMinY = y;
        if (y > hMaxY) hMaxY = y;
      }
    }
  }

  // Deterministic Xorshift32 PRNG (inlined in hot loop for 0 closure overhead)
  let rngState = (seedKey ^ 0x9e3779b9) >>> 0 || 1;
  const errCache = pool.uPyr1; // Reuse L1 pyramid (9,216 floats) for zero-allocation bestErr cache

  // Initialize NNF for H_iris pixels
  for (let py = hMinY; py <= hMaxY; py++) {
    const row = py * roiW;
    for (let px = hMinX; px <= hMaxX; px++) {
      const i = row + px;
      if ((maskBuf[i] & BIT_H_IRIS) === 0) continue;
      rngState ^= rngState << 13;
      rngState ^= rngState >>> 17;
      rngState ^= rngState << 5;
      const pick = bfsQ[(rngState >>> 0) % srcCount];
      const qx = pick % roiW;
      const qy = (pick - qx) / roiW;
      nnfBuf[i] = (qx << 7) | qy;
      errCache[i] = -1;
    }
  }

  const maxRad = Math.min(4, Math.max(1, Math.max(roiW, roiH) >> 3));
  const effSigma = Math.max(measuredSigma, profileGrainSigma * 0.5);
  const convSearchErr = Math.max(200, effSigma * effSigma * 27);
  const convSkipErr = convSearchErr * 0.55;

  // 4-iteration deterministic 5x5 PatchMatch over tight H_iris bbox
  for (let iter = 0; iter < 4; iter++) {
    const forward = (iter & 1) === 0;
    const yStart = forward ? hMinY : hMaxY;
    const yEnd = forward ? hMaxY + 1 : hMinY - 1;
    const xStart = forward ? hMinX : hMaxX;
    const xEnd = forward ? hMaxX + 1 : hMinX - 1;
    const step = forward ? 1 : -1;

    for (let py = yStart; py !== yEnd; py += step) {
      const row = py * roiW;
      for (let px = xStart; px !== xEnd; px += step) {
        const pi = row + px;
        if ((maskBuf[pi] & BIT_H_IRIS) === 0) continue;

        const bestPack = nnfBuf[pi];
        let bestQx = bestPack >> 7;
        let bestQy = bestPack & 0x7f;
        let bestErr =
          errCache[pi] >= 0
            ? errCache[pi]
            : patchCost5x5(uPyr0, maskBuf, roiW, roiH, px, py, bestQx, bestQy, 1e12);
        if (bestErr <= convSkipErr) {
          errCache[pi] = bestErr;
          continue;
        }

        // Propagation along scan direction
        const hx = px - step;
        if (hx >= hMinX && hx <= hMaxX) {
          const hi = row + hx;
          if ((maskBuf[hi] & BIT_H_IRIS) !== 0) {
            const hPack = nnfBuf[hi];
            const candQx = (hPack >> 7) + step;
            const candQy = hPack & 0x7f;
            if (
              candQx >= 0 &&
              candQx < roiW &&
              (maskBuf[candQy * roiW + candQx] & BIT_SCLERA_INTERIOR) !== 0
            ) {
              const e = patchCost5x5(uPyr0, maskBuf, roiW, roiH, px, py, candQx, candQy, bestErr);
              if (e < bestErr) {
                bestErr = e;
                bestQx = candQx;
                bestQy = candQy;
              }
            }
          }
        }
        const vy = py - step;
        if (vy >= hMinY && vy <= hMaxY) {
          const vi = vy * roiW + px;
          if ((maskBuf[vi] & BIT_H_IRIS) !== 0) {
            const vPack = nnfBuf[vi];
            const candQx = vPack >> 7;
            const candQy = (vPack & 0x7f) + step;
            if (
              candQy >= 0 &&
              candQy < roiH &&
              (maskBuf[candQy * roiW + candQx] & BIT_SCLERA_INTERIOR) !== 0
            ) {
              const e = patchCost5x5(uPyr0, maskBuf, roiW, roiH, px, py, candQx, candQy, bestErr);
              if (e < bestErr) {
                bestErr = e;
                bestQx = candQx;
                bestQy = candQy;
              }
            }
          }
        }

        // Random search on first 2 sweeps when patch isn't already converged (4 full propagation sweeps)
        if (iter < 2 && bestErr > convSearchErr) {
          const startR = iter === 0 ? maxRad : Math.min(2, maxRad);
          for (let r = startR; r >= 1; r >>= 1) {
            rngState ^= rngState << 13;
            rngState ^= rngState >>> 17;
            rngState ^= rngState << 5;
            const rx = ((rngState >>> 0) / 4294967296) * 2 - 1;
            rngState ^= rngState << 13;
            rngState ^= rngState >>> 17;
            rngState ^= rngState << 5;
            const ry = ((rngState >>> 0) / 4294967296) * 2 - 1;
            const candQx = clampInt(Math.round(bestQx + rx * r), 0, roiW - 1);
            const candQy = clampInt(Math.round(bestQy + ry * r), 0, roiH - 1);
            if ((maskBuf[candQy * roiW + candQx] & BIT_SCLERA_INTERIOR) !== 0) {
              const e = patchCost5x5(uPyr0, maskBuf, roiW, roiH, px, py, candQx, candQy, bestErr);
              if (e < bestErr) {
                bestErr = e;
                bestQx = candQx;
                bestQy = candQy;
                if (bestErr <= convSearchErr) break;
              }
            }
          }
        }

        nnfBuf[pi] = (bestQx << 7) | bestQy;
        errCache[pi] = bestErr;
      }
    }
  }

  const clampLoR = Math.max(0, minR - 4);
  const clampHiR = Math.min(255, maxR + 4);
  const clampLoG = Math.max(0, minG - 4);
  const clampHiG = Math.min(255, maxG + 4);
  const clampLoB = Math.max(0, minB - 4);
  const clampHiB = Math.min(255, maxB + 4);

  for (let i = 0; i < roiN; i++) {
    if ((maskBuf[i] & BIT_H_IRIS) === 0) continue;
    const pack = nnfBuf[i];
    const qx = pack >> 7;
    const qy = pack & 0x7f;
    const qi = qy * roiW + qx;
    const gOff = qi * 3;
    const o4 = i * 4;
    uPyr0[o4] = Math.max(clampLoR, Math.min(clampHiR, uPyr0[o4] + grainBuf[gOff] / 16));
    uPyr0[o4 + 1] = Math.max(clampLoG, Math.min(clampHiG, uPyr0[o4 + 1] + grainBuf[gOff + 1] / 16));
    uPyr0[o4 + 2] = Math.max(clampLoB, Math.min(clampHiB, uPyr0[o4 + 2] + grainBuf[gOff + 2] / 16));
  }

  return true;
}

function buildIrisTileIntoWork(
  pool: EyeInpaintScratchPool,
  roiW: number,
  roiH: number,
  scleraR: number,
  scleraG: number,
  scleraB: number,
  isTransparentSclera: boolean,
  hasCatchlights: boolean
): void {
  const roiN = roiW * roiH;
  const { tileWork, maskBuf, uPyr0 } = pool;

  // Save original work pixels in uPyr0 temporarily? Wait: uPyr0 holds inpainted sclera!
  // Wait: tileWork STILL holds the original ROI pixels! We can compute iris straight RGBA in tileWork
  // after saving the iris fringe & catchlight fills, OR we write iris into tileWork in-place carefully!
  // Let's compute C_irisRim from interior BIT_IRIS_FINAL pixels first (read-only pass on tileWork).
  let rimR = 0, rimG = 0, rimB = 0, rimCnt = 0;
  for (let i = 0; i < roiN; i++) {
    if ((maskBuf[i] & BIT_IRIS_FINAL) === 0) continue;
    const o4 = i * 4;
    rimR += tileWork[o4];
    rimG += tileWork[o4 + 1];
    rimB += tileWork[o4 + 2];
    rimCnt++;
  }
  const irisRefR = rimCnt > 0 ? rimR / rimCnt : 24;
  const irisRefG = rimCnt > 0 ? rimG / rimCnt : 24;
  const irisRefB = rimCnt > 0 ? rimB / rimCnt : 28;
  const denom = Math.max(16, colorDist3(irisRefR, irisRefG, irisRefB, scleraR, scleraG, scleraB));

  // If catchlights were excluded inside the iris, fill them in uPyr0[0..roiN*4] scratch?
  // Wait: uPyr0 already finished serving normalMapScratchRgba? Not yet!
  // Let's write normalMapScratchRgba BEFORE touching uPyr0, OR store iris tile into tileWork directly!
  // If we fill catchlight pixels in tileWork from 4-adjacent BIT_IRIS_FINAL pixels first:
  if (hasCatchlights) {
    for (let pass = 0; pass < 3; pass++) {
      for (let y = 0; y < roiH; y++) {
        for (let x = 0; x < roiW; x++) {
          const i = y * roiW + x;
          if ((maskBuf[i] & BIT_CATCHLIGHT) === 0) continue;
          let sr = 0, sg = 0, sb = 0, cnt = 0;
          if (x > 0 && ((maskBuf[i - 1] & BIT_IRIS_FINAL) !== 0 || pass > 0)) {
            const no = (i - 1) * 4; sr += tileWork[no]; sg += tileWork[no + 1]; sb += tileWork[no + 2]; cnt++;
          }
          if (x + 1 < roiW && ((maskBuf[i + 1] & BIT_IRIS_FINAL) !== 0 || pass > 0)) {
            const no = (i + 1) * 4; sr += tileWork[no]; sg += tileWork[no + 1]; sb += tileWork[no + 2]; cnt++;
          }
          if (y > 0 && ((maskBuf[i - roiW] & BIT_IRIS_FINAL) !== 0 || pass > 0)) {
            const no = (i - roiW) * 4; sr += tileWork[no]; sg += tileWork[no + 1]; sb += tileWork[no + 2]; cnt++;
          }
          if (y + 1 < roiH && ((maskBuf[i + roiW] & BIT_IRIS_FINAL) !== 0 || pass > 0)) {
            const no = (i + roiW) * 4; sr += tileWork[no]; sg += tileWork[no + 1]; sb += tileWork[no + 2]; cnt++;
          }
          if (cnt > 0) {
            const o4 = i * 4;
            tileWork[o4] = Math.round(sr / cnt);
            tileWork[o4 + 1] = Math.round(sg / cnt);
            tileWork[o4 + 2] = Math.round(sb / cnt);
            tileWork[o4 + 3] = 255;
            maskBuf[i] |= BIT_IRIS_FINAL;
          }
        }
      }
    }
  }

  // Compute 1 px un-premultiplied iris fringe & clear non-iris pixels to [0, 0, 0, 0]
  // Note: read neighbor flags BEFORE modifying tileWork
  for (let y = 0; y < roiH; y++) {
    for (let x = 0; x < roiW; x++) {
      const i = y * roiW + x;
      const o4 = i * 4;
      const inIris = (maskBuf[i] & BIT_IRIS_FINAL) !== 0;

      let adjIris = false;
      let adjNonIris = false;
      if (x > 0) {
        if ((maskBuf[i - 1] & BIT_IRIS_FINAL) !== 0) adjIris = true;
        else adjNonIris = true;
      } else adjNonIris = true;
      if (x + 1 < roiW) {
        if ((maskBuf[i + 1] & BIT_IRIS_FINAL) !== 0) adjIris = true;
        else adjNonIris = true;
      } else adjNonIris = true;
      if (y > 0) {
        if ((maskBuf[i - roiW] & BIT_IRIS_FINAL) !== 0) adjIris = true;
        else adjNonIris = true;
      } else adjNonIris = true;
      if (y + 1 < roiH) {
        if ((maskBuf[i + roiW] & BIT_IRIS_FINAL) !== 0) adjIris = true;
        else adjNonIris = true;
      } else adjNonIris = true;

      if (isTransparentSclera) {
        if (!inIris) {
          tileWork[o4] = 0;
          tileWork[o4 + 1] = 0;
          tileWork[o4 + 2] = 0;
          tileWork[o4 + 3] = 0;
        }
        continue;
      }

      if (!inIris) {
        // 1 px outer fringe adjacent to iris (only if not O_eye lash and has partial iris blend)
        if (adjIris && (maskBuf[i] & BIT_O_EYE) === 0 && tileWork[o4 + 3] >= 90) {
          const r = tileWork[o4];
          const g = tileWork[o4 + 1];
          const b = tileWork[o4 + 2];
          const alphaIris = Math.max(0, Math.min(1, colorDist3(r, g, b, scleraR, scleraG, scleraB) / denom));
          if (alphaIris > 0.08 && alphaIris < 0.99) {
            const invA = 1 / alphaIris;
            tileWork[o4] = clampByte((r - (1 - alphaIris) * scleraR) * invA);
            tileWork[o4 + 1] = clampByte((g - (1 - alphaIris) * scleraG) * invA);
            tileWork[o4 + 2] = clampByte((b - (1 - alphaIris) * scleraB) * invA);
            tileWork[o4 + 3] = clampByte(alphaIris * 255);
            continue;
          }
        }
        tileWork[o4] = 0;
        tileWork[o4 + 1] = 0;
        tileWork[o4 + 2] = 0;
        tileWork[o4 + 3] = 0;
      } else if (adjNonIris) {
        // 1 px inner fringe of iris: un-mix RGB against C_sclera
        const r = tileWork[o4];
        const g = tileWork[o4 + 1];
        const b = tileWork[o4 + 2];
        const alphaIris = Math.max(0.15, Math.min(1, colorDist3(r, g, b, scleraR, scleraG, scleraB) / denom));
        if (alphaIris < 0.98) {
          const invA = 1 / alphaIris;
          tileWork[o4] = clampByte((r - (1 - alphaIris) * scleraR) * invA);
          tileWork[o4 + 1] = clampByte((g - (1 - alphaIris) * scleraG) * invA);
          tileWork[o4 + 2] = clampByte((b - (1 - alphaIris) * scleraB) * invA);
          tileWork[o4 + 3] = clampByte(alphaIris * tileWork[o4 + 3]);
        }
      }
    }
  }
  void uPyr0;
}

function writeScleraToNormalScratchAndTileWork(
  pool: EyeInpaintScratchPool,
  roi: EyeRoiSpec,
  normalScratch: Uint8ClampedArray,
  width: number,
  height: number,
  isTransparentSclera: boolean
): void {
  const { roiW, roiH, x0, y0, rawW, rawH } = roi;
  const { uPyr0, maskBuf, tileWork } = pool;

  // 1. Update normalMapScratchRgba for H_iris pixels (zero mutation of srcRgba!)
  if (rawW === roiW && rawH === roiH) {
    for (let ly = 0; ly < roiH; ly++) {
      const sy = y0 + ly;
      if (sy < 0 || sy >= height) continue;
      for (let lx = 0; lx < roiW; lx++) {
        const sx = x0 + lx;
        if (sx < 0 || sx >= width) continue;
        const idx = ly * roiW + lx;
        if ((maskBuf[idx] & BIT_H_IRIS) === 0) continue;
        const dstO = (sy * width + sx) * 4;
        if (isTransparentSclera) {
          normalScratch[dstO] = 0;
          normalScratch[dstO + 1] = 0;
          normalScratch[dstO + 2] = 0;
          normalScratch[dstO + 3] = 0;
        } else {
          const u4 = idx * 4;
          normalScratch[dstO] = clampByte(uPyr0[u4]);
          normalScratch[dstO + 1] = clampByte(uPyr0[u4 + 1]);
          normalScratch[dstO + 2] = clampByte(uPyr0[u4 + 2]);
          normalScratch[dstO + 3] = Math.max(normalScratch[dstO + 3], clampByte(uPyr0[u4 + 3]));
        }
      }
    }
  } else {
    // Downsampled ROI (>96 px) -> map back cleanly
    for (let ry = 0; ry < rawH; ry++) {
      const sy = y0 + ry;
      if (sy < 0 || sy >= height) continue;
      const ly = Math.min(roiH - 1, Math.floor((ry * roiH) / rawH));
      for (let rx = 0; rx < rawW; rx++) {
        const sx = x0 + rx;
        if (sx < 0 || sx >= width) continue;
        const lx = Math.min(roiW - 1, Math.floor((rx * roiW) / rawW));
        const idx = ly * roiW + lx;
        if ((maskBuf[idx] & BIT_H_IRIS) === 0) continue;
        const dstO = (sy * width + sx) * 4;
        if (isTransparentSclera) {
          normalScratch[dstO] = 0;
          normalScratch[dstO + 1] = 0;
          normalScratch[dstO + 2] = 0;
          normalScratch[dstO + 3] = 0;
        } else {
          const u4 = idx * 4;
          normalScratch[dstO] = clampByte(uPyr0[u4]);
          normalScratch[dstO + 1] = clampByte(uPyr0[u4 + 1]);
          normalScratch[dstO + 2] = clampByte(uPyr0[u4 + 2]);
          normalScratch[dstO + 3] = Math.max(normalScratch[dstO + 3], clampByte(uPyr0[u4 + 3]));
        }
      }
    }
  }

  // 2. Materialize clean SCLERA_k into tileWork
  const roiN = roiW * roiH;
  for (let i = 0; i < roiN; i++) {
    const o4 = i * 4;
    if (isTransparentSclera) {
      tileWork[o4] = 0;
      tileWork[o4 + 1] = 0;
      tileWork[o4 + 2] = 0;
      tileWork[o4 + 3] = 0;
    } else if ((maskBuf[i] & (BIT_B_SCLERA | BIT_H_IRIS)) !== 0) {
      tileWork[o4] = clampByte(uPyr0[o4]);
      tileWork[o4 + 1] = clampByte(uPyr0[o4 + 1]);
      tileWork[o4 + 2] = clampByte(uPyr0[o4 + 2]);
      tileWork[o4 + 3] = clampByte(uPyr0[o4 + 3]);
    }
  }
}

function buildMouthCavityTileIntoWork(
  pool: EyeInpaintScratchPool,
  srcRgba: Uint8ClampedArray,
  filledRgba: Uint8ClampedArray,
  width: number,
  height: number,
  profile: FacialArchetypeProfile,
  tileW: number,
  tileH: number,
  opts?: { customMouthCanvasRgba?: Map<string, { rgba: Uint8ClampedArray; w: number; h: number }> }
): { ok: boolean; w: number; h: number } {
  const mode = profile.mouthRealityMode;
  if (mode === 'C_none_or_occluded') {
    return { ok: false, w: 0, h: 0 };
  }

  // Mod D: Custom mouth sheet slot
  if (mode === 'D_custom_sheet' && opts?.customMouthCanvasRgba && opts.customMouthCanvasRgba.size > 0) {
    const preferredOrder = ['A', 'O', 'smile', 'E', 'U', 'closed'];
    let picked: { rgba: Uint8ClampedArray; w: number; h: number } | undefined;
    for (const k of preferredOrder) {
      const hit = opts.customMouthCanvasRgba.get(k);
      if (hit && hit.w > 0 && hit.h > 0 && hit.rgba.length >= hit.w * hit.h * 4) {
        picked = hit;
        break;
      }
    }
    if (!picked) {
      for (const hit of opts.customMouthCanvasRgba.values()) {
        if (hit && hit.w > 0 && hit.h > 0 && hit.rgba.length >= hit.w * hit.h * 4) {
          picked = hit;
          break;
        }
      }
    }
    if (picked) {
      const w = Math.min(EYE_INPAINT_MAX_ROI_PX, tileW);
      const h = Math.min(EYE_INPAINT_MAX_ROI_PX, tileH);
      const { tileWork } = pool;
      // Copy & normalize via premultiply-aware clamping, storing straight bytes for packTileWithGutterPremul
      for (let y = 0; y < h; y++) {
        const sy = Math.min(picked.h - 1, Math.floor((y * picked.h) / h));
        for (let x = 0; x < w; x++) {
          const sx = Math.min(picked.w - 1, Math.floor((x * picked.w) / w));
          const so = (sy * picked.w + sx) * 4;
          const do4 = (y * w + x) * 4;
          tileWork[do4] = picked.rgba[so];
          tileWork[do4 + 1] = picked.rgba[so + 1];
          tileWork[do4 + 2] = picked.rgba[so + 2];
          tileWork[do4 + 3] = picked.rgba[so + 3];
        }
      }
      return { ok: true, w, h };
    }
  }

  // Mod B: Extract M_cavityAndTongue sub-patch from srcRgba / filledRgba inside mouthBoxUV
  if (mode === 'B_open_cavity') {
    const boxW = Math.max(8, Math.round(width / Math.max(1e-4, profile.mouthBoxUV.invW)));
    const boxH = Math.max(8, Math.round(height / Math.max(1e-4, profile.mouthBoxUV.invH)));
    const cx = profile.mouthBoxUV.cx * width - 0.5;
    const cy = profile.mouthBoxUV.cy * height - 0.5;
    const x0 = clampInt(Math.floor(cx - boxW * 0.5), 0, Math.max(0, width - 1));
    const y0 = clampInt(Math.floor(cy - boxH * 0.5), 0, Math.max(0, height - 1));
    const x1 = clampInt(Math.ceil(cx + boxW * 0.5), x0, Math.max(0, width - 1));
    const y1 = clampInt(Math.ceil(cy + boxH * 0.5), y0, Math.max(0, height - 1));
    const rawW = Math.max(1, x1 - x0 + 1);
    const rawH = Math.max(1, y1 - y0 + 1);
    const w = Math.min(tileW, rawW);
    const h = Math.min(tileH, rawH);
    const { tileWork } = pool;
    for (let ly = 0; ly < h; ly++) {
      const sy = y0 + Math.min(rawH - 1, Math.floor((ly * rawH) / h));
      for (let lx = 0; lx < w; lx++) {
        const sx = x0 + Math.min(rawW - 1, Math.floor((lx * rawW) / w));
        const so = (sy * width + sx) * 4;
        const useFilled = filledRgba[so + 3] >= 24;
        const buf = useFilled ? filledRgba : srcRgba;
        const do4 = (ly * w + lx) * 4;
        tileWork[do4] = buf[so];
        tileWork[do4 + 1] = buf[so + 1];
        tileWork[do4 + 2] = buf[so + 2];
        tileWork[do4 + 3] = buf[so + 3];
      }
    }
    return { ok: true, w, h };
  }

  // Mod A / delicate_cel_slit: Procedural StyleMouthPalette gradient + optional grain
  const w = Math.min(EYE_INPAINT_MAX_ROI_PX, tileW);
  const h = Math.min(EYE_INPAINT_MAX_ROI_PX, tileH);
  const { tileWork } = pool;
  const cav = profile.stylePalette.cavityRgba;
  const tng = profile.stylePalette.tongueRgba;
  const tht = profile.stylePalette.teethRgba;
  const showTeeth =
    profile.capability.mouthCapability !== 'delicate_cel_slit' &&
    !profile.isTransparentLineart;
  const grainAmp = profile.grainSigma > 1.2 ? Math.min(10, profile.grainSigma * 1.1) : 0;

  for (let y = 0; y < h; y++) {
    const ny = (y + 0.5) / h; // 0 top -> 1 bottom
    for (let x = 0; x < w; x++) {
      const nx = ((x + 0.5) / w) * 2 - 1; // -1..1
      const o4 = (y * w + x) * 4;
      const inTongue = ny > 0.58 && nx * nx * 1.4 + ((ny - 0.92) / 0.36) ** 2 < 1.0;
      const inTeeth = showTeeth && ny < 0.22 && Math.abs(nx) < 0.72;

      let r: number;
      let g: number;
      let b: number;
      if (inTeeth) {
        r = tht[0];
        g = tht[1];
        b = tht[2];
      } else if (inTongue) {
        r = tng[0];
        g = tng[1];
        b = tng[2];
      } else {
        const shade = 0.78 + 0.22 * ny;
        r = cav[0] * shade;
        g = cav[1] * shade;
        b = cav[2] * shade;
      }

      if (grainAmp > 0) {
        const hash = (((x * 73856093) ^ (y * 19349663)) >>> 0) % 256;
        const delta = ((hash / 255) - 0.5) * 2 * grainAmp;
        r += delta;
        g += delta;
        b += delta;
      }

      tileWork[o4] = clampByte(r);
      tileWork[o4 + 1] = clampByte(g);
      tileWork[o4 + 2] = clampByte(b);
      tileWork[o4 + 3] = 255;
    }
  }
  return { ok: true, w, h };
}

function cleanModDMouthInNormalScratch(
  pool: EyeInpaintScratchPool,
  normalScratch: Uint8ClampedArray,
  width: number,
  height: number,
  profile: FacialArchetypeProfile
): void {
  if (profile.mouthRealityMode !== 'D_custom_sheet') return;

  const boxW = Math.max(6, Math.round(width / Math.max(1e-4, profile.mouthBoxUV.invW)));
  const boxH = Math.max(4, Math.round(height / Math.max(1e-4, profile.mouthBoxUV.invH)));
  const cx = profile.mouthBoxUV.cx * width - 0.5;
  const cy = profile.mouthBoxUV.cy * height - 0.5;

  const x0 = clampInt(Math.floor(cx - boxW * 0.5) - 3, 0, Math.max(0, width - 1));
  const y0 = clampInt(Math.floor(cy - boxH * 0.5) - 3, 0, Math.max(0, height - 1));
  const x1 = clampInt(Math.ceil(cx + boxW * 0.5) + 3, x0, Math.max(0, width - 1));
  const y1 = clampInt(Math.ceil(cy + boxH * 0.5) + 3, y0, Math.max(0, height - 1));

  const roiW = Math.min(EYE_INPAINT_MAX_ROI_PX, x1 - x0 + 1);
  const roiH = Math.min(EYE_INPAINT_MAX_ROI_PX, y1 - y0 + 1);
  if (roiW < 3 || roiH < 3) return;

  // Estimate border skin color
  let sR = 0, sG = 0, sB = 0, sCnt = 0;
  for (let ly = 0; ly < roiH; ly++) {
    for (let lx = 0; lx < roiW; lx++) {
      if (lx > 1 && lx < roiW - 2 && ly > 1 && ly < roiH - 2) continue;
      const o = ((y0 + ly) * width + (x0 + lx)) * 4;
      if (normalScratch[o + 3] >= 120 && rgbLum(normalScratch[o], normalScratch[o + 1], normalScratch[o + 2]) >= 85) {
        sR += normalScratch[o];
        sG += normalScratch[o + 1];
        sB += normalScratch[o + 2];
        sCnt++;
      }
    }
  }
  const skinR = sCnt > 0 ? sR / sCnt : 240;
  const skinG = sCnt > 0 ? sG / sCnt : 206;
  const skinB = sCnt > 0 ? sB / sCnt : 182;
  const skinLum = rgbLum(skinR, skinG, skinB);

  const { maskBuf, tileWork } = pool;
  const roiN = roiW * roiH;
  maskBuf.fill(0, 0, roiN);

  let holeCount = 0;
  for (let ly = 0; ly < roiH; ly++) {
    for (let lx = 0; lx < roiW; lx++) {
      const idx = ly * roiW + lx;
      const so = ((y0 + ly) * width + (x0 + lx)) * 4;
      const to = idx * 4;
      const r = normalScratch[so];
      const g = normalScratch[so + 1];
      const b = normalScratch[so + 2];
      const a = normalScratch[so + 3];
      tileWork[to] = r;
      tileWork[to + 1] = g;
      tileWork[to + 2] = b;
      tileWork[to + 3] = a;

      const isBorder = lx === 0 || lx === roiW - 1 || ly === 0 || ly === roiH - 1;
      const lum = rgbLum(r, g, b);
      const isStaticMouth =
        !isBorder &&
        a >= 36 &&
        (profile.isTransparentLineart ? lum < 160 : lum < Math.max(95, skinLum - 25));

      if (isStaticMouth) {
        maskBuf[idx] = BIT_H_IRIS;
        holeCount++;
      } else if (a >= 100 && lum >= 75) {
        maskBuf[idx] = BIT_B_SCLERA;
      }
    }
  }

  if (holeCount === 0) return;

  if (profile.isTransparentLineart) {
    for (let ly = 0; ly < roiH; ly++) {
      for (let lx = 0; lx < roiW; lx++) {
        if ((maskBuf[ly * roiW + lx] & BIT_H_IRIS) === 0) continue;
        const dstO = ((y0 + ly) * width + (x0 + lx)) * 4;
        normalScratch[dstO] = 0;
        normalScratch[dstO + 1] = 0;
        normalScratch[dstO + 2] = 0;
        normalScratch[dstO + 3] = 0;
      }
    }
    return;
  }

  runPyramidalHarmonicSor(pool, roiW, roiH, skinR, skinG, skinB);

  const { uPyr0 } = pool;
  for (let ly = 0; ly < roiH; ly++) {
    for (let lx = 0; lx < roiW; lx++) {
      const idx = ly * roiW + lx;
      if ((maskBuf[idx] & BIT_H_IRIS) === 0) continue;
      const u4 = idx * 4;
      const dstO = ((y0 + ly) * width + (x0 + lx)) * 4;
      normalScratch[dstO] = clampByte(uPyr0[u4]);
      normalScratch[dstO + 1] = clampByte(uPyr0[u4 + 1]);
      normalScratch[dstO + 2] = clampByte(uPyr0[u4 + 2]);
      normalScratch[dstO + 3] = Math.max(normalScratch[dstO + 3], clampByte(uPyr0[u4 + 3]));
    }
  }
}

export function buildEyeInpaintAndFaceAuxAtlas(
  srcRgba: Uint8ClampedArray,
  filledRgba: Uint8ClampedArray,
  width: number,
  height: number,
  profile: FacialArchetypeProfile,
  opts?: { customMouthCanvasRgba?: Map<string, { rgba: Uint8ClampedArray; w: number; h: number }> }
): EyeInpaintAndAtlasResult {
  const t0 = nowMs();
  const emptyRect = (): Float32Array => new Float32Array([0, 0, 0, 0]);

  const eyes = profile.eyes.slice(0, 4);
  const eyeCount = eyes.length;

  // Guard degenerate buffers
  const minBytes = Math.max(0, width * height * 4);
  if (width <= 0 || height <= 0 || srcRgba.length < minBytes) {
    const emptyAtlas = new Uint8Array(256 * 128 * 4);
    return {
      auxAtlas: {
        atlasPremulRgba: emptyAtlas,
        atlasW: 256,
        atlasH: 128,
        eyeIrisAtlasRect: [emptyRect(), emptyRect(), emptyRect(), emptyRect()],
        eyeScleraAtlasRect: [emptyRect(), emptyRect(), emptyRect(), emptyRect()],
        mouthCavAtlasRect: emptyRect(),
        eyeBoxL: emptyRect(),
        eyeBoxR: emptyRect(),
        mouthBoxRest: new Float32Array([
          profile.mouthBoxUV.cx,
          profile.mouthBoxUV.cy,
          profile.mouthBoxUV.invW,
          profile.mouthBoxUV.invH,
        ]),
        maxGazeShiftUV: { du: 0, dv: 0 },
        hasScleraTiles: false,
        hasMouthCavityTile: false,
      },
      normalMapScratchRgba: new Uint8ClampedArray(srcRgba),
      elapsedMs: nowMs() - t0,
      peakScratchBytes: 0,
      usedPatchMatch: false,
    };
  }

  // Acquire pooled scratch (< 480 KB)
  const pool = acquireScratchPool();
  const peakScratchBytes = pool.byteLength;

  // Non-mutating copy of srcRgba (u_tex remains 100% bit-identical)
  const normalMapScratchRgba = new Uint8ClampedArray(srcRgba);
  const safeFilled = filledRgba && filledRgba.length >= minBytes ? filledRgba : srcRgba;

  // Precompute eye ROIs & atlas size promotion check
  const rois: EyeRoiSpec[] = [];
  let maxEyeRoiPx = 0;
  for (let k = 0; k < eyeCount; k++) {
    const roi = computeEyeRoi(eyes[k], width, height);
    rois.push(roi);
    if (roi.roiW > maxEyeRoiPx) maxEyeRoiPx = roi.roiW;
    if (roi.roiH > maxEyeRoiPx) maxEyeRoiPx = roi.roiH;
  }

  const needsMouthTile = profile.mouthRealityMode !== 'C_none_or_occluded';
  const isModBOrD =
    profile.mouthRealityMode === 'B_open_cavity' ||
    profile.mouthRealityMode === 'D_custom_sheet' ||
    Boolean(opts?.customMouthCanvasRgba && opts.customMouthCanvasRgba.size > 0);

  const promote512 = maxEyeRoiPx > 56 || eyeCount >= 3 || isModBOrD;
  const atlasW: 256 | 512 = promote512 ? 512 : 256;
  const atlasH: 128 | 256 = promote512 ? 256 : 128;
  const atlasPremulRgba = new Uint8Array(atlasW * atlasH * 4);

  const eyeIrisAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array] = [
    emptyRect(),
    emptyRect(),
    emptyRect(),
    emptyRect(),
  ];
  const eyeScleraAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array] = [
    emptyRect(),
    emptyRect(),
    emptyRect(),
    emptyRect(),
  ];

  // Shelf packer with strict AUX_ATLAS_GUTTER_PX = 4 on all sides
  let shelfX = AUX_ATLAS_GUTTER_PX;
  let shelfY = AUX_ATLAS_GUTTER_PX;
  let shelfRowMaxH = 0;
  const allocSlot = (w: number, h: number): { ax: number; ay: number } | null => {
    const cw = Math.max(1, w);
    const ch = Math.max(1, h);
    if (shelfX + cw + AUX_ATLAS_GUTTER_PX > atlasW) {
      shelfX = AUX_ATLAS_GUTTER_PX;
      shelfY += shelfRowMaxH + AUX_ATLAS_GUTTER_PX * 2;
      shelfRowMaxH = 0;
    }
    if (shelfY + ch + AUX_ATLAS_GUTTER_PX > atlasH) {
      return null;
    }
    const ax = shelfX;
    const ay = shelfY;
    shelfX += cw + AUX_ATLAS_GUTTER_PX * 2;
    if (ch > shelfRowMaxH) shelfRowMaxH = ch;
    return { ax, ay };
  };

  let usedPatchMatch = false;
  let hasScleraTiles = false;

  for (let k = 0; k < eyeCount; k++) {
    const eye = eyes[k];
    const roi = rois[k];
    const { roiW, roiH, x0, y0, rawW, rawH } = roi;
    const roiN = roiW * roiH;

    pool.maskBuf.fill(0, 0, PYR_TOTAL_N);
    pool.validBuf.fill(0, 0, PYR_TOTAL_N);

    // Populate tileWork with ROI pixels & detect openHead transparent sclera
    let transInEye = 0;
    let nonInkInEye = 0;
    for (let ly = 0; ly < roiH; ly++) {
      const sy = y0 + Math.min(rawH - 1, Math.floor((ly * rawH) / roiH));
      const dyNorm = (ly - roi.cyLocal) / Math.max(1, roi.ryLocal);
      const dyNorm2 = dyNorm * dyNorm;
      for (let lx = 0; lx < roiW; lx++) {
        const sx = x0 + Math.min(rawW - 1, Math.floor((lx * rawW) / roiW));
        const so = (sy * width + sx) * 4;
        const idx = ly * roiW + lx;
        const to = idx * 4;

        const sa = srcRgba[so + 3];
        const fa = safeFilled[so + 3];
        const bothTrans = sa < 24 && fa < 24;
        if (bothTrans) {
          pool.maskBuf[idx] |= BIT_TRANSPARENT;
        }

        // Prefer filledRgba only if not transparent lineart and filled has opacity
        const useFilled = !profile.isTransparentLineart && fa >= 24 && sa < 24;
        const r = useFilled ? safeFilled[so] : srcRgba[so];
        const g = useFilled ? safeFilled[so + 1] : srcRgba[so + 1];
        const b = useFilled ? safeFilled[so + 2] : srcRgba[so + 2];
        const a = useFilled ? fa : sa;

        pool.tileWork[to] = r;
        pool.tileWork[to + 1] = g;
        pool.tileWork[to + 2] = b;
        pool.tileWork[to + 3] = a;

        const dxNorm = (lx - roi.cxLocal) / Math.max(1, roi.rxLocal);
        if (dxNorm * dxNorm + dyNorm2 <= 1.5625) {
          if (bothTrans) {
            nonInkInEye++;
            transInEye++;
          } else if (rgbLum(r, g, b) >= 95) {
            nonInkInEye++;
          }
        }
      }
    }

    const isTransparentSclera =
      profile.isTransparentLineart || (nonInkInEye > 0 && transInEye / nonInkInEye >= 0.5);
    const isLedVisor = eye.visualKind === 'led_visor';

    // 1. Upper-Lash / Iris Tangent Guard (B13 §2.4)
    runUpperLashTangentGuard(pool.tileWork, pool.maskBuf, roiW, roiH, roi, isTransparentSclera, isLedVisor);

    // 2. Estimate sclera & orbital skin color
    const scleraInfo = estimateScleraAndSkinColor(
      pool.tileWork,
      pool.maskBuf,
      roiW,
      roiH,
      roi,
      isLedVisor
    );
    const scleraR = isTransparentSclera ? 0 : scleraInfo.scleraR;
    const scleraG = isTransparentSclera ? 0 : scleraInfo.scleraG;
    const scleraB = isTransparentSclera ? 0 : scleraInfo.scleraB;

    // 3. Segment Iris + Catchlight Topological Exclusion (Guard 2B)
    const { hasCatchlights } = segmentIrisAndCatchlights(
      pool.tileWork,
      pool.maskBuf,
      pool.validBuf,
      pool.bfsQ,
      roiW,
      roiH,
      roi,
      eye,
      isTransparentSclera,
      isLedVisor,
      scleraInfo
    );

    // 4. Build H_iris hole (M_irisRaw U catchlights dilated 1 px, never entering O_eye)
    for (let y = 0; y < roiH; y++) {
      for (let x = 0; x < roiW; x++) {
        const i = y * roiW + x;
        if ((maskHasIrisOrCatchlight(pool.maskBuf[i])) && (pool.maskBuf[i] & BIT_O_EYE) === 0) {
          pool.maskBuf[i] |= BIT_H_IRIS;
          if (x > 0 && (pool.maskBuf[i - 1] & BIT_O_EYE) === 0) pool.maskBuf[i - 1] |= BIT_H_IRIS;
          if (x + 1 < roiW && (pool.maskBuf[i + 1] & BIT_O_EYE) === 0) pool.maskBuf[i + 1] |= BIT_H_IRIS;
          if (y > 0 && (pool.maskBuf[i - roiW] & BIT_O_EYE) === 0) pool.maskBuf[i - roiW] |= BIT_H_IRIS;
          if (y + 1 < roiH && (pool.maskBuf[i + roiW] & BIT_O_EYE) === 0) pool.maskBuf[i + roiW] |= BIT_H_IRIS;
        }
      }
    }

    // 5. Build B_sclera boundary excluding O_eye AND 4-adjacent pixels to O_eye
    let bScleraCount = 0;
    if (!isTransparentSclera) {
      for (let y = 0; y < roiH; y++) {
        for (let x = 0; x < roiW; x++) {
          const i = y * roiW + x;
          if ((pool.maskBuf[i] & (BIT_H_IRIS | BIT_O_EYE)) !== 0) continue;
          if (pool.tileWork[i * 4 + 3] < 24) continue;
          const adjOEye =
            (x > 0 && (pool.maskBuf[i - 1] & BIT_O_EYE) !== 0) ||
            (x + 1 < roiW && (pool.maskBuf[i + 1] & BIT_O_EYE) !== 0) ||
            (y > 0 && (pool.maskBuf[i - roiW] & BIT_O_EYE) !== 0) ||
            (y + 1 < roiH && (pool.maskBuf[i + roiW] & BIT_O_EYE) !== 0);
          if (adjOEye) continue;
          pool.maskBuf[i] |= BIT_B_SCLERA;
          bScleraCount++;
        }
      }

      // Fallback if dense lash occluded all immediate neighbors
      if (bScleraCount < 4) {
        for (let i = 0; i < roiN; i++) {
          if ((pool.maskBuf[i] & (BIT_H_IRIS | BIT_O_EYE)) !== 0) continue;
          if (pool.tileWork[i * 4 + 3] >= 48) {
            pool.maskBuf[i] |= BIT_B_SCLERA;
            bScleraCount++;
          }
        }
      }

      // 6. 3-level pyramidal harmonic SOR (omega = 1.65, iters = [16, 10, 8])
      runPyramidalHarmonicSor(pool, roiW, roiH, scleraR, scleraG, scleraB);

      // 7. Deterministic 5x5 PatchMatch grain-preserving synthesis when sigma_grain > 1.2
      const pmSeed = ((k + 1) * 2654435761) ^ (width * 73856093) ^ (height * 19349663);
      if (runPatchMatchGrainSynthesis(pool, roiW, roiH, profile.grainSigma, pmSeed)) {
        usedPatchMatch = true;
      }
    }

    // 8. Pack IRIS_k tile (preserving tileWork original RGBA -> 1px un-premultiplied fringe -> premul atlas)
    const irisDstW = Math.min(atlasW === 256 ? 56 : EYE_INPAINT_MAX_ROI_PX, roiW);
    const irisDstH = Math.min(atlasW === 256 ? 56 : EYE_INPAINT_MAX_ROI_PX, roiH);
    const irisSlot = allocSlot(irisDstW, irisDstH);

    // Temporarily snapshot tileWork into normalScratch? No, buildIrisTileIntoWork mutates tileWork,
    // while writeScleraToNormalScratchAndTileWork reads uPyr0 (not tileWork) and writes normalScratch + tileWork!
    // So if we run buildIrisTileIntoWork FIRST, pack IRIS_k, and THEN run writeScleraToNormalScratchAndTileWork,
    // both get 100% clean inputs with ZERO extra buffer!
    buildIrisTileIntoWork(
      pool,
      roiW,
      roiH,
      scleraR,
      scleraG,
      scleraB,
      isTransparentSclera,
      hasCatchlights
    );
    if (irisSlot) {
      eyeIrisAtlasRect[k] = packTileWithGutterPremul(
        pool.tileWork,
        roiW,
        roiH,
        atlasPremulRgba,
        atlasW,
        atlasH,
        irisSlot.ax,
        irisSlot.ay,
        irisDstW,
        irisDstH,
        false
      );
    }

    // 9. Update normalMapScratchRgba with clean sclera & materialize SCLERA_k into tileWork -> pack SCLERA_k
    writeScleraToNormalScratchAndTileWork(
      pool,
      roi,
      normalMapScratchRgba,
      width,
      height,
      isTransparentSclera
    );
    const scleraSlot = allocSlot(irisDstW, irisDstH);
    if (scleraSlot) {
      eyeScleraAtlasRect[k] = packTileWithGutterPremul(
        pool.tileWork,
        roiW,
        roiH,
        atlasPremulRgba,
        atlasW,
        atlasH,
        scleraSlot.ax,
        scleraSlot.ay,
        irisDstW,
        irisDstH,
        isTransparentSclera
      );
      hasScleraTiles = true;
    }
  }

  // Clean Mod D static mouth in normalMapScratchRgba (never mutates srcRgba)
  cleanModDMouthInNormalScratch(pool, normalMapScratchRgba, width, height, profile);

  // Pack MOUTH_CAVITY tile
  let mouthCavAtlasRect = emptyRect();
  let hasMouthCavityTile = false;
  if (needsMouthTile) {
    const availW = atlasW === 256 ? 96 : 84;
    const availH = atlasW === 256 ? 48 : 44;
    const mouthBuilt = buildMouthCavityTileIntoWork(
      pool,
      srcRgba,
      safeFilled,
      width,
      height,
      profile,
      availW,
      availH,
      opts
    );
    if (mouthBuilt.ok) {
      let slot = allocSlot(mouthBuilt.w, mouthBuilt.h);
      let mw = mouthBuilt.w;
      let mh = mouthBuilt.h;
      if (!slot) {
        // Fit into remaining bottom space if 4-eye + large tiles filled upper shelves
        const remH = Math.max(8, atlasH - (shelfY + AUX_ATLAS_GUTTER_PX * 2));
        const remW = Math.max(8, atlasW - AUX_ATLAS_GUTTER_PX * 2);
        mw = Math.min(mw, remW);
        mh = Math.min(mh, remH);
        slot = allocSlot(mw, mh);
      }
      if (slot) {
        // Ensure premultiplyRgbaBytes path produces identical premul semantics when needed
        const straightSlice = pool.tileWork.subarray(0, mouthBuilt.w * mouthBuilt.h * 4);
        void premultiplyRgbaBytes;
        mouthCavAtlasRect = packTileWithGutterPremul(
          straightSlice,
          mouthBuilt.w,
          mouthBuilt.h,
          atlasPremulRgba,
          atlasW,
          atlasH,
          slot.ax,
          slot.ay,
          mw,
          mh,
          false
        );
        hasMouthCavityTile = true;
      }
    }
  }

  const makeEyeBox = (roi: EyeRoiSpec | undefined): Float32Array => {
    if (!roi) return emptyRect();
    const cx = (roi.x0 + roi.rawW * 0.5) / width;
    const cy = (roi.y0 + roi.rawH * 0.5) / height;
    const invW = width / Math.max(1, roi.rawW);
    const invH = height / Math.max(1, roi.rawH);
    return new Float32Array([cx, cy, invW, invH]);
  };

  let maxDu = 0;
  let maxDv = 0;
  for (let i = 0; i < eyes.length; i++) {
    if (eyes[i].maxGazeShiftUV.du > maxDu) maxDu = eyes[i].maxGazeShiftUV.du;
    if (eyes[i].maxGazeShiftUV.dv > maxDv) maxDv = eyes[i].maxGazeShiftUV.dv;
  }

  return {
    auxAtlas: {
      atlasPremulRgba,
      atlasW,
      atlasH,
      eyeIrisAtlasRect,
      eyeScleraAtlasRect,
      mouthCavAtlasRect,
      eyeBoxL: makeEyeBox(rois[0]),
      eyeBoxR: makeEyeBox(rois[1]),
      mouthBoxRest: new Float32Array([
        profile.mouthBoxUV.cx,
        profile.mouthBoxUV.cy,
        profile.mouthBoxUV.invW,
        profile.mouthBoxUV.invH,
      ]),
      maxGazeShiftUV: { du: maxDu, dv: maxDv },
      hasScleraTiles,
      hasMouthCavityTile,
    },
    normalMapScratchRgba,
    elapsedMs: nowMs() - t0,
    peakScratchBytes,
    usedPatchMatch,
  };
}

function maskHasIrisOrCatchlight(m: number): boolean {
  return (m & (BIT_M_IRIS_RAW | BIT_CATCHLIGHT)) !== 0;
}

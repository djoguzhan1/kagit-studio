import type { CharacterViewAngle, RigViewSlot, ViewAnchors, ViewSourceKind } from '../types/masterRig';
import { defaultViewAnchors } from '../types/masterRig';
import {
  cleanClosedBodyPaperPocketsRGBA,
  sampleLocalPaperCeiling,
  stripPaperBackgroundBfsRGBA,
  type LocalPaperMap,
} from './characterIntakeEngine';
import {
  DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
  DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
  MediaIntakeError,
  decodeValidatedImageToCanvas,
  releaseCanvasMemory,
  sniffAndValidateImageHeader,
} from './mediaIntakeGate';

/**
 * INKTROPE V4 — 5-Line Anchor Calibration, A4 Multi-Pose Turnaround Slicer & Style-Lock Filter.
 *
 * Pure RGBA algorithms run identically in Node/Vitest and Browser Canvas:
 * 1. extractViewAnchorsRGBA: Measures 5 canonical calibration lines (headTop, eyeLine, shoulder, hip, sole)
 *    plus centerU so Front / Side / Back / 3-4 views match to 0.0 px height.
 * 2. alignViewToReferenceRGBA: Scales & translates any secondary view cleanly onto the reference 5-line frame
 *    without clipping bottom/right edge pixels or guillotining outstretched arms/wings (`0%` horizontal crop).
 * 3. splitMultiPoseSheetRGBA: Takes ONE A4 paper photo with 2–4 character poses (side-by-side, stacked, OR 2×2 grid),
 *    strips exterior & closed-pocket paper cleanly, clusters each pose, aligns every angle to 0.0 px with Front,
 *    and returns ready-to-rig slots.
 * 4. applyStyleLockFilterRGBA: Locks any optional AI-generated side guide strictly into the artist's
 *    original drawing color palette, ink darkness, and subtle paper tooth (zero plastic AI gloss).
 */

export interface ViewAnchorsExtended extends ViewAnchors {
  facingSign?: -1 | 0 | 1;
  refScaleRatio?: number;
  /** 12 normalized (u, v) facial landmarks (24 floats) for B18 turnaround correspondence */
  faceLandmarks?: Float32Array;
}

export interface SlicedPoseRGBA {
  angle: CharacterViewAngle;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  anchors: ViewAnchorsExtended;
  bbox: { x: number; y: number; w: number; h: number };
  facingSign?: -1 | 0 | 1;
  refScaleRatio?: number;
  faceLandmarks?: Float32Array;
}

export interface MultiPoseSliceResult {
  poses: SlicedPoseRGBA[];
  detectedCount: number;
  layout: 'horizontal' | 'grid2x2' | 'single';
}

interface HorizontalRun {
  start: number;
  end: number;
}

/**
 * Extracts horizontal opaque runs on row `y`, bridging 1-px AA/sketch gaps
 * while splitting strictly on gaps >= 2 px (`gapPx >= 2`).
 */
function extractRowRunsRGBA(
  rgba: Uint8ClampedArray,
  w: number,
  y: number,
  minX: number,
  maxX: number,
  alphaThresh = 36
): HorizontalRun[] {
  const runs: HorizontalRun[] = [];
  const rowOff = y * w;
  let inRun = false;
  let runStart = 0;
  let lastOpaque = -1;

  for (let x = minX; x <= maxX; x++) {
    if (rgba[(rowOff + x) * 4 + 3] > alphaThresh) {
      if (!inRun) {
        inRun = true;
        runStart = x;
      }
      lastOpaque = x;
    } else if (inRun && x - lastOpaque >= 2) {
      runs.push({ start: runStart, end: lastOpaque });
      inRun = false;
    }
  }
  if (inRun) {
    runs.push({ start: runStart, end: lastOpaque });
  }
  return runs;
}

function findCentralRun(runs: HorizontalRun[], targetX: number): HorizontalRun | null {
  if (runs.length === 0) return null;
  let best = runs[0];
  let bestDist = Infinity;
  for (let i = 0; i < runs.length; i++) {
    const r = runs[i];
    if (targetX >= r.start && targetX <= r.end) return r;
    const dist = targetX < r.start ? r.start - targetX : targetX - r.end;
    if (dist < bestDist) {
      bestDist = dist;
      best = r;
    }
  }
  return best;
}

function buildDefaultFaceLandmarks(anchors: ViewAnchors): Float32Array {
  const lm = new Float32Array(24);
  const cu = anchors.centerU;
  const crownV = anchors.headTopV;
  const eyeV = anchors.eyeLineV;
  const chinV = Math.min(anchors.shoulderV, crownV + Math.max(0.06, (eyeV - crownV) * 2.0));
  const hw = 0.08;
  const browV = crownV + (eyeV - crownV) * 0.68;
  const noseV = eyeV + (chinV - eyeV) * 0.42;
  const mouthV = eyeV + (chinV - eyeV) * 0.68;
  const notchV = eyeV + (chinV - eyeV) * 0.78;
  const jawV = eyeV + (chinV - eyeV) * 0.55;
  const pts: Array<[number, number]> = [
    [cu, crownV],
    [cu - hw * 0.38, browV],
    [cu + hw * 0.38, browV],
    [cu - hw * 0.38, eyeV],
    [cu + hw * 0.38, eyeV],
    [cu, noseV],
    [cu - hw * 0.26, mouthV],
    [cu, mouthV],
    [cu + hw * 0.26, mouthV],
    [cu, notchV],
    [cu, chinV],
    [cu + hw * 0.75, jawV],
  ];
  for (let i = 0; i < 12; i++) {
    lm[i * 2] = Math.max(0, Math.min(1, pts[i][0]));
    lm[i * 2 + 1] = Math.max(0, Math.min(1, pts[i][1]));
  }
  return lm;
}

/**
 * Extracts the 5 horizontal calibration lines (headTopV, eyeLineV, shoulderV, hipV, soleV),
 * medial spine centerU, facingSign, refScaleRatio, and 12-point faceLandmarks
 * from a transparent-background character RGBA buffer.
 */
export function extractViewAnchorsRGBA(
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): ViewAnchorsExtended {
  if (w < 8 || h < 8 || rgba.length < w * h * 4) {
    const def = defaultViewAnchors();
    return {
      ...def,
      facingSign: 0,
      refScaleRatio: 1,
      faceLandmarks: buildDefaultFaceLandmarks(def),
    };
  }

  let minY = h;
  let maxY = -1;
  let minX = w;
  let maxX = -1;
  let sumX = 0;
  let opaqueCount = 0;
  const rowWidth = new Float32Array(h);
  const rowMinX = new Int32Array(h).fill(w);
  const rowMaxX = new Int32Array(h).fill(-1);

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    let rMin = w;
    let rMax = -1;
    for (let x = 0; x < w; x++) {
      if (rgba[(rowOff + x) * 4 + 3] > 36) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (x < rMin) rMin = x;
        if (x > rMax) rMax = x;
        sumX += x;
        opaqueCount++;
      }
    }
    if (rMax >= rMin) {
      rowMinX[y] = rMin;
      rowMaxX[y] = rMax;
      rowWidth[y] = rMax - rMin + 1;
    }
  }

  if (opaqueCount < 16 || maxY <= minY + 4 || maxX < minX) {
    const def = defaultViewAnchors();
    return {
      ...def,
      facingSign: 0,
      refScaleRatio: 1,
      faceLandmarks: buildDefaultFaceLandmarks(def),
    };
  }

  const bodyH = Math.max(1, maxY - minY);
  const bodyW = Math.max(1, maxX - minX + 1);
  const headTopV = minY / h;
  const soleV = maxY / h;
  const globalCenterX = sumX / opaqueCount;

  // 1) Neck pinch detection (16%..38%, extending up to 46% for big-headed chibi if no lower widening yet)
  let neckRow = Math.round(minY + bodyH * 0.25);
  let minNeckW = Infinity;
  let neckMidX = globalCenterX;
  const neckStart = Math.max(minY + 1, Math.round(minY + bodyH * 0.16));
  const neckEndBase = Math.min(maxY - 1, Math.round(minY + bodyH * 0.38));
  const neckEndExt = Math.min(maxY - 1, Math.round(minY + bodyH * 0.46));

  const scanNeckBand = (yFrom: number, yTo: number) => {
    for (let y = yFrom; y <= yTo; y++) {
      if (rowMaxX[y] < rowMinX[y]) continue;
      const runs = extractRowRunsRGBA(rgba, w, y, rowMinX[y], rowMaxX[y], 36);
      const central = findCentralRun(runs, globalCenterX);
      if (!central) continue;
      const runW = central.end - central.start + 1;
      if (runW > 0 && runW < minNeckW) {
        minNeckW = runW;
        neckRow = y;
        neckMidX = (central.start + central.end) * 0.5;
      }
    }
  };
  scanNeckBand(neckStart, neckEndBase);
  if (neckRow >= neckEndBase - 1 && neckEndExt > neckEndBase) {
    scanNeckBand(neckEndBase + 1, neckEndExt);
  }
  const neckWidth = Number.isFinite(minNeckW) ? Math.max(2, minNeckW) : Math.max(2, bodyW * 0.25);

  // 2) Crotch-split hipV: scan [minY + 0.45*bodyH .. minY + 0.78*bodyH] for first sustained
  // transition from single-run torso to 2-run split legs (gapPx >= 2 inside middle [28%..72%] of row span).
  // Fall back to 0.59 only for unsplit / robed silhouettes.
  const hipScanStart = Math.max(neckRow + 2, Math.round(minY + bodyH * 0.45));
  const hipScanEnd = Math.min(maxY - 2, Math.round(minY + bodyH * 0.78));
  const minSustainRows = Math.max(2, Math.min(3, Math.round(bodyH * 0.02)));

  let sawUnsplitTorsoAbove = false;
  const preCheckStart = Math.max(neckRow + 1, Math.round(minY + bodyH * 0.36));
  for (let y = preCheckStart; y < hipScanStart; y++) {
    if (rowMaxX[y] < rowMinX[y]) continue;
    const rSpan = rowMaxX[y] - rowMinX[y] + 1;
    const midL = rowMinX[y] + rSpan * 0.28;
    const midR = rowMinX[y] + rSpan * 0.72;
    const runs = extractRowRunsRGBA(rgba, w, y, rowMinX[y], rowMaxX[y], 36);
    let hasCentralGap = false;
    for (let i = 0; i + 1 < runs.length; i++) {
      const gStart = runs[i].end + 1;
      const gEnd = runs[i + 1].start - 1;
      const gMid = (gStart + gEnd) * 0.5;
      if (gEnd - gStart + 1 >= 2 && gMid >= midL && gMid <= midR && Math.abs(gMid - neckMidX) <= bodyW * 0.28) {
        hasCentralGap = true;
        break;
      }
    }
    if (!hasCentralGap) {
      sawUnsplitTorsoAbove = true;
      break;
    }
  }

  let hipRow = Math.round(minY + bodyH * 0.59);
  let splitStreak = 0;
  let splitCandidateStart = -1;
  for (let y = hipScanStart; y <= hipScanEnd; y++) {
    if (rowMaxX[y] < rowMinX[y]) {
      splitStreak = 0;
      splitCandidateStart = -1;
      continue;
    }
    const rSpan = rowMaxX[y] - rowMinX[y] + 1;
    const midL = rowMinX[y] + rSpan * 0.28;
    const midR = rowMinX[y] + rSpan * 0.72;
    const runs = extractRowRunsRGBA(rgba, w, y, rowMinX[y], rowMaxX[y], 36);

    let hasLegSplit = false;
    for (let i = 0; i + 1 < runs.length; i++) {
      const r0 = runs[i];
      const r1 = runs[i + 1];
      const gStart = r0.end + 1;
      const gEnd = r1.start - 1;
      const gapPx = gEnd - gStart + 1;
      const gMid = (gStart + gEnd) * 0.5;
      const minLegW = bodyW >= 24 ? 2 : 1;
      if (
        gapPx >= 2 &&
        gMid >= midL &&
        gMid <= midR &&
        Math.abs(gMid - neckMidX) <= bodyW * 0.28 &&
        r0.end - r0.start + 1 >= minLegW &&
        r1.end - r1.start + 1 >= minLegW
      ) {
        hasLegSplit = true;
        break;
      }
    }

    if (hasLegSplit) {
      if (sawUnsplitTorsoAbove) {
        if (splitStreak === 0) splitCandidateStart = y;
        splitStreak++;
        if (splitStreak >= minSustainRows) {
          hipRow = splitCandidateStart;
          break;
        }
      }
    } else {
      sawUnsplitTorsoAbove = true;
      splitStreak = 0;
      splitCandidateStart = -1;
    }
  }
  const hipV = hipRow / h;

  // 3) Medial spine centerU: weighted horizontal centroid of the torso/neck core column
  // (y in [neckRow .. hipRow] within ±0.28 * bodyW of neck midpoint, immune to noses/capes/canes/backpacks).
  const coreHalfW = Math.min(0.28 * bodyW, Math.max(neckWidth * 0.95, bodyH * 0.09, 4));
  const coreX0 = Math.max(0, Math.floor(neckMidX - coreHalfW));
  const coreX1 = Math.min(w - 1, Math.ceil(neckMidX + coreHalfW));
  const coreY0 = Math.max(minY, neckRow);
  const coreY1 = Math.min(maxY, Math.max(coreY0 + 1, hipRow));

  let coreWeightedX = 0;
  let coreWeightSum = 0;
  for (let y = coreY0; y <= coreY1; y++) {
    const rowOff = y * w;
    for (let x = coreX0; x <= coreX1; x++) {
      if (rgba[(rowOff + x) * 4 + 3] > 36) {
        const prox = 1 - 0.35 * Math.min(1, Math.abs(x - neckMidX) / Math.max(1, coreHalfW));
        coreWeightedX += x * prox;
        coreWeightSum += prox;
      }
    }
  }
  const rawCenterU =
    coreWeightSum >= 4 ? coreWeightedX / (coreWeightSum * w) : sumX / (opaqueCount * w);
  const centerU = Math.max(0.12, Math.min(0.88, rawCenterU));
  const spinePx = centerU * w;

  // 4) Shoulder row: contiguous central torso run width around centerU
  // (ignoring outstretched arms beyond 1.65 * neckWidth).
  let shoulderRow = Math.min(maxY, Math.round(neckRow + bodyH * 0.08));
  let maxShoulderW = 0;
  const shEnd = Math.min(maxY - 1, Math.max(neckRow + 1, Math.min(hipRow, Math.round(minY + bodyH * 0.44))));
  const maxArmReach = 1.65 * neckWidth;
  for (let y = neckRow; y <= shEnd; y++) {
    if (rowMaxX[y] < rowMinX[y]) continue;
    const runs = extractRowRunsRGBA(rgba, w, y, rowMinX[y], rowMaxX[y], 36);
    const central = findCentralRun(runs, spinePx);
    if (!central) continue;
    const clampedL = Math.max(central.start, Math.round(spinePx - maxArmReach));
    const clampedR = Math.min(central.end, Math.round(spinePx + maxArmReach));
    const coreW = clampedR >= clampedL ? clampedR - clampedL + 1 : 0;
    if (coreW > maxShoulderW) {
      maxShoulderW = coreW;
      shoulderRow = y;
    }
  }
  const shoulderV = Math.max(
    headTopV + 0.14 * (bodyH / h),
    Math.min(headTopV + 0.44 * (bodyH / h), shoulderRow / h)
  );

  // Eye line sits roughly midway between crown and neck pinch
  const eyeLineV = Math.max(headTopV + 0.05 * (bodyH / h), (minY + (neckRow - minY) * 0.52) / h);

  // 5) Head width, facingSign (-1 | 0 | +1) & 12-point faceLandmarks
  let headW = 0;
  const headY0 = minY;
  const headY1 = Math.max(minY + 1, neckRow - 1);
  for (let y = headY0; y <= headY1; y++) {
    if (rowMaxX[y] >= rowMinX[y]) {
      const rw = rowMaxX[y] - rowMinX[y] + 1;
      if (rw > headW) headW = rw;
    }
  }
  if (headW < 4) headW = Math.max(4, neckWidth * 1.4);

  let asymSignedSum = 0;
  let asymSpanSum = 0;
  const faceBandY0 = Math.max(minY, Math.round(minY + 0.18 * (neckRow - minY)));
  const faceBandY1 = Math.max(faceBandY0, neckRow - 1);
  const footBandY0 = Math.max(minY, Math.round(minY + bodyH * 0.82));
  for (const [b0, b1] of [
    [faceBandY0, faceBandY1],
    [footBandY0, maxY],
  ] as Array<[number, number]>) {
    for (let y = b0; y <= b1; y++) {
      if (rowMaxX[y] < rowMinX[y]) continue;
      const extL = Math.max(0, spinePx - rowMinX[y]);
      const extR = Math.max(0, rowMaxX[y] - spinePx);
      asymSignedSum += extR - extL;
      asymSpanSum += extR + extL;
    }
  }
  const signedAsym = asymSpanSum > 0 ? asymSignedSum / asymSpanSum : 0;
  const facingSign: -1 | 0 | 1 =
    Math.abs(signedAsym) < 0.08 ? 0 : signedAsym > 0 ? 1 : -1;

  const faceLandmarks = new Float32Array(24);
  const crownV = headTopV;
  const chinV = neckRow / h;
  const eyeV = eyeLineV;
  const headHalfU = Math.max(0.03, (headW / w) * 0.5);
  const shift = facingSign * headHalfU * 0.35;
  const eyeSpan = facingSign === 0 ? headHalfU * 0.38 : headHalfU * 0.24;
  const mouthSpan = facingSign === 0 ? headHalfU * 0.26 : headHalfU * 0.16;
  const browV = crownV + (eyeV - crownV) * 0.68;
  const noseV = eyeV + (chinV - eyeV) * 0.42;
  const mouthV = eyeV + (chinV - eyeV) * 0.68;
  const notchV = eyeV + (chinV - eyeV) * 0.78;
  const jawV = eyeV + (chinV - eyeV) * 0.55;
  const noseU = centerU + facingSign * headHalfU * 0.72;
  const earU = facingSign === 0 ? centerU + headHalfU * 0.75 : centerU - facingSign * headHalfU * 0.68;

  const pts: Array<[number, number]> = [
    [centerU, crownV],
    [centerU + shift - eyeSpan, browV],
    [centerU + shift + eyeSpan, browV],
    [centerU + shift - eyeSpan, eyeV],
    [centerU + shift + eyeSpan, eyeV],
    [noseU, noseV],
    [centerU + shift - mouthSpan, mouthV],
    [centerU + shift, mouthV],
    [centerU + shift + mouthSpan, mouthV],
    [centerU + shift, notchV],
    [centerU + shift * 0.5, chinV],
    [earU, jawV],
  ];
  for (let i = 0; i < 12; i++) {
    faceLandmarks[i * 2] = Math.max(0, Math.min(1, pts[i][0]));
    faceLandmarks[i * 2 + 1] = Math.max(0, Math.min(1, pts[i][1]));
  }

  return {
    headTopV,
    eyeLineV,
    shoulderV,
    hipV,
    soleV,
    centerU,
    heightFrac: Math.max(0.1, (maxY - minY) / h),
    facingSign,
    refScaleRatio: 1,
    faceLandmarks,
  };
}

/**
 * Premultiplied 2× box downsample step used before bilinear resampling when `invScale > 1.75`
 * so 1–2 px hand-drawn ink lines never skip between sample rays on high-res scans.
 */
function boxDownsampleHalfPremultipliedRGBA(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number
): { rgba: Uint8ClampedArray; w: number; h: number } {
  const dstW = Math.max(8, Math.ceil(srcW * 0.5));
  const dstH = Math.max(8, Math.ceil(srcH * 0.5));
  const dst = new Uint8ClampedArray(dstW * dstH * 4);

  for (let dy = 0; dy < dstH; dy++) {
    const y0 = dy * 2;
    const y1 = Math.min(srcH - 1, y0 + 1);
    for (let dx = 0; dx < dstW; dx++) {
      const x0 = dx * 2;
      const x1 = Math.min(srcW - 1, x0 + 1);
      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;
      const a00 = src[i00 + 3];
      const a10 = src[i10 + 3];
      const a01 = src[i01 + 3];
      const a11 = src[i11 + 3];
      const aSum = a00 + a10 + a01 + a11;
      if (aSum === 0) continue;
      const o = (dy * dstW + dx) * 4;
      dst[o] = Math.round((src[i00] * a00 + src[i10] * a10 + src[i01] * a01 + src[i11] * a11) / aSum);
      dst[o + 1] = Math.round(
        (src[i00 + 1] * a00 + src[i10 + 1] * a10 + src[i01 + 1] * a01 + src[i11 + 1] * a11) / aSum
      );
      dst[o + 2] = Math.round(
        (src[i00 + 2] * a00 + src[i10 + 2] * a10 + src[i01 + 2] * a01 + src[i11 + 2] * a11) / aSum
      );
      dst[o + 3] = Math.round(aSum * 0.25);
    }
  }
  return { rgba: dst, w: dstW, h: dstH };
}

/**
 * Aligns a secondary view (Side / Back / 3-4) onto the exact 5-line vertical & horizontal frame
 * of the Front view so `headTopV` and `soleV` match to `0.0 px` during 360° 2.5D rotation:
 * - Preserves bottom row (`srcH - 1`) and right column (`srcW - 1`) without off-by-one erasure.
 * - Automatically widens `width >= outW` around `refAnchors.centerU` whenever wide T-poses, wings,
 *   tails, or quadruped bodies would horizontally overflow `outW` (`0%` horizontal guillotining while
 *   keeping vertical 5-line calibration exact to `0.0 px`).
 */
export function alignViewToReferenceRGBA(
  srcRgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  refAnchors: ViewAnchors,
  outW = srcW,
  outH = srcH
): { rgba: Uint8ClampedArray; width: number; height: number; anchors: ViewAnchorsExtended } {
  const safeOutW = Math.max(8, Math.round(outW));
  const safeOutH = Math.max(8, Math.round(outH));
  if (srcW < 1 || srcH < 1 || srcRgba.length < srcW * srcH * 4) {
    return {
      rgba: new Uint8ClampedArray(safeOutW * safeOutH * 4),
      width: safeOutW,
      height: safeOutH,
      anchors: {
        ...refAnchors,
        facingSign: 0,
        refScaleRatio: 1,
        faceLandmarks: buildDefaultFaceLandmarks(refAnchors),
      },
    };
  }

  let sampleRgba = srcRgba;
  let sampleW = srcW;
  let sampleH = srcH;

  const origAnchors = extractViewAnchorsRGBA(srcRgba, srcW, srcH);
  const origSpanPx = Math.max(8, (origAnchors.soleV - origAnchors.headTopV) * srcH);
  const refTopPx = refAnchors.headTopV * safeOutH;
  const refBotPx = refAnchors.soleV * safeOutH;
  const refSpanPx = Math.max(8, refBotPx - refTopPx);

  // Pre-filter high-resolution scans before resampling so thin ink strokes never alias
  let estInvScale = origSpanPx / refSpanPx;
  while (estInvScale > 1.85 && sampleW >= 32 && sampleH >= 32) {
    const half = boxDownsampleHalfPremultipliedRGBA(sampleRgba, sampleW, sampleH);
    sampleRgba = half.rgba;
    sampleW = half.w;
    sampleH = half.h;
    estInvScale *= 0.5;
  }

  const sxFactor = sampleW / srcW;
  const syFactor = sampleH / srcH;
  const srcTopPx = origAnchors.headTopV * srcH * syFactor;
  const srcBotPx = origAnchors.soleV * srcH * syFactor;
  const srcSpanPx = Math.max(4, srcBotPx - srcTopPx);
  const srcCenterPx = origAnchors.centerU * srcW * sxFactor;

  // Uniform isotropic vertical calibration scale so proportions NEVER squash or distort
  const scale = refSpanPx / srcSpanPx;
  const invScale = 1 / Math.max(0.05, scale);

  // Measure horizontal foreground span `[fgMinX, fgMaxX]` in `sampleRgba` to prevent horizontal guillotining
  let fgMinX = sampleW;
  let fgMaxX = -1;
  for (let y = 0; y < sampleH; y++) {
    const ro = y * sampleW;
    for (let x = 0; x < sampleW; x++) {
      if (sampleRgba[(ro + x) * 4 + 3] > 16) {
        if (x < fgMinX) fgMinX = x;
        if (x > fgMaxX) fgMaxX = x;
      }
    }
  }

  let finalOutW = safeOutW;
  const safeCenterU = Math.max(0.15, Math.min(0.85, refAnchors.centerU));
  if (fgMaxX >= fgMinX) {
    const rawExtLeft = Math.max(0, srcCenterPx - fgMinX) * scale;
    const rawExtRight = Math.max(0, fgMaxX - srcCenterPx) * scale;
    const availLeft = refAnchors.centerU * safeOutW;
    const availRight = (safeOutW - 1) - availLeft;
    if (rawExtLeft > availLeft + 1e-3 || rawExtRight > availRight + 1e-3) {
      const padPx = Math.max(2, Math.min(12, Math.round(safeOutW * 0.025)));
      const reqWLeft = Math.ceil((rawExtLeft + padPx) / safeCenterU);
      const reqWRight = Math.ceil((rawExtRight + padPx + 1) / (1 - safeCenterU));
      finalOutW = Math.min(safeOutW * 4, Math.max(safeOutW, reqWLeft, reqWRight));
    }
  }

  const refCenterPx = refAnchors.centerU * finalOutW;
  const out = new Uint8ClampedArray(finalOutW * safeOutH * 4);

  // Premultiplied bilinear sample inclusive of full `[0 .. sampleW - 1] × [0 .. sampleH - 1]` border pixels
  for (let dy = 0; dy < safeOutH; dy++) {
    const sy = srcTopPx + (dy - refTopPx) * invScale;
    if (sy < -0.5 || sy > sampleH - 0.5) continue;
    const clampedY = Math.max(0, Math.min(sampleH - 1, sy));
    const y0 = Math.floor(clampedY);
    const y1 = Math.min(sampleH - 1, y0 + 1);
    const fy = clampedY - y0;
    const wy0 = 1 - fy;
    const rowOut = dy * finalOutW;
    const r0 = y0 * sampleW;
    const r1 = y1 * sampleW;

    for (let dx = 0; dx < finalOutW; dx++) {
      const sx = srcCenterPx + (dx - refCenterPx) * invScale;
      if (sx < -0.5 || sx > sampleW - 0.5) continue;
      const clampedX = Math.max(0, Math.min(sampleW - 1, sx));
      const x0 = Math.floor(clampedX);
      const x1 = Math.min(sampleW - 1, x0 + 1);
      const fx = clampedX - x0;
      const wx0 = 1 - fx;

      const i00 = (r0 + x0) * 4;
      const i10 = (r0 + x1) * 4;
      const i01 = (r1 + x0) * 4;
      const i11 = (r1 + x1) * 4;

      const w00 = wx0 * wy0;
      const w10 = fx * wy0;
      const w01 = wx0 * fy;
      const w11 = fx * fy;

      const a00 = sampleRgba[i00 + 3];
      const a10 = sampleRgba[i10 + 3];
      const a01 = sampleRgba[i01 + 3];
      const a11 = sampleRgba[i11 + 3];
      const a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
      if (a < 8) continue;

      const pa00 = w00 * a00;
      const pa10 = w10 * a10;
      const pa01 = w01 * a01;
      const pa11 = w11 * a11;
      const paSum = Math.max(1e-4, pa00 + pa10 + pa01 + pa11);

      const o = (rowOut + dx) * 4;
      out[o] = Math.round(
        (sampleRgba[i00] * pa00 +
          sampleRgba[i10] * pa10 +
          sampleRgba[i01] * pa01 +
          sampleRgba[i11] * pa11) /
          paSum
      );
      out[o + 1] = Math.round(
        (sampleRgba[i00 + 1] * pa00 +
          sampleRgba[i10 + 1] * pa10 +
          sampleRgba[i01 + 1] * pa01 +
          sampleRgba[i11 + 1] * pa11) /
          paSum
      );
      out[o + 2] = Math.round(
        (sampleRgba[i00 + 2] * pa00 +
          sampleRgba[i10 + 2] * pa10 +
          sampleRgba[i01 + 2] * pa01 +
          sampleRgba[i11 + 2] * pa11) /
          paSum
      );
      out[o + 3] = Math.round(Math.max(0, Math.min(255, a)));
    }
  }

  const outAnchors = extractViewAnchorsRGBA(out, finalOutW, safeOutH);
  outAnchors.refScaleRatio = finalOutW / Math.max(1, safeOutW);
  return {
    rgba: out,
    width: finalOutW,
    height: safeOutH,
    anchors: outAnchors,
  };
}

export interface TurnaroundPoseClassification {
  angle: CharacterViewAngle;
  symmetry: number;
  aspectRatio: number;
  protrusionAsym: number;
  faceDetail: number;
  scores: Record<CharacterViewAngle, number>;
}

/**
 * Classifies a cropped character pose into `front` | `threeQuarter` | `side` | `back`
 * by measuring left-right silhouette mirror symmetry, aspect width, unilateral snout/toe
 * protrusion, and interior upper-head facial ink detail.
 */
export function classifyTurnaroundPoseAngleRGBA(
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): TurnaroundPoseClassification {
  const defaultScores: Record<CharacterViewAngle, number> = {
    front: 0.5,
    threeQuarter: 0.4,
    side: 0.3,
    back: 0.3,
  };
  if (w < 8 || h < 8) {
    return {
      angle: 'front',
      symmetry: 1,
      aspectRatio: 0.5,
      protrusionAsym: 0,
      faceDetail: 0,
      scores: defaultScores,
    };
  }

  let minX = w;
  let maxX = -1;
  let minY = h;
  let maxY = -1;
  let sumX = 0;
  let opaqueCnt = 0;
  const rowMin = new Int32Array(h).fill(w);
  const rowMax = new Int32Array(h).fill(-1);

  for (let y = 0; y < h; y++) {
    const ro = y * w;
    for (let x = 0; x < w; x++) {
      if (rgba[(ro + x) * 4 + 3] > 40) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (x < rowMin[y]) rowMin[y] = x;
        if (x > rowMax[y]) rowMax[y] = x;
        sumX += x;
        opaqueCnt++;
      }
    }
  }

  if (opaqueCnt < 16 || maxY <= minY + 4 || maxX <= minX + 2) {
    return {
      angle: 'front',
      symmetry: 1,
      aspectRatio: 0.5,
      protrusionAsym: 0,
      faceDetail: 0,
      scores: defaultScores,
    };
  }

  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const aspectRatio = bw / bh;
  const cx = sumX / opaqueCnt;

  // 1) Row-by-row mirror IoU around center of mass `cx`
  let symInter = 0;
  let symUnion = 0;
  for (let y = minY; y <= maxY; y++) {
    const ro = y * w;
    for (let x = minX; x <= maxX; x++) {
      const a1 = rgba[(ro + x) * 4 + 3] > 40;
      const mx = Math.round(2 * cx - x);
      const a2 = mx >= 0 && mx < w ? rgba[(ro + mx) * 4 + 3] > 40 : false;
      if (a1 || a2) {
        symUnion++;
        if (a1 && a2) symInter++;
      }
    }
  }
  const symmetry = symUnion > 0 ? symInter / symUnion : 1;

  // 2) Unilateral nose/snout & foot/toe overhang relative to mid-torso spine
  let torsoMidSum = 0;
  let torsoMidCnt = 0;
  const tY0 = Math.round(minY + bh * 0.35);
  const tY1 = Math.round(minY + bh * 0.62);
  for (let y = tY0; y <= tY1; y++) {
    if (rowMax[y] >= rowMin[y]) {
      torsoMidSum += (rowMin[y] + rowMax[y]) * 0.5;
      torsoMidCnt++;
    }
  }
  const spineX = torsoMidCnt > 0 ? torsoMidSum / torsoMidCnt : cx;

  let asymAccum = 0;
  let asymRows = 0;
  const checkBands: Array<[number, number]> = [
    [Math.round(minY + bh * 0.08), Math.round(minY + bh * 0.28)],
    [Math.round(minY + bh * 0.82), maxY],
  ];
  for (const [by0, by1] of checkBands) {
    for (let y = Math.max(minY, by0); y <= Math.min(maxY, by1); y++) {
      if (rowMax[y] < rowMin[y]) continue;
      const extL = Math.max(0, spineX - rowMin[y]);
      const extR = Math.max(0, rowMax[y] - spineX);
      const span = Math.max(1, extL + extR);
      asymAccum += Math.abs(extR - extL) / span;
      asymRows++;
    }
  }
  const protrusionAsym = asymRows > 0 ? asymAccum / asymRows : 0;

  // 3) Interior upper-head facial ink/eye contrast anchored to crownTop / neckRow (headEndV) / spineX
  const crownTop = minY;
  let headEndRow = Math.round(minY + bh * 0.25);
  let minHeadNeckW = Infinity;
  const neckScan0 = Math.max(minY + 1, Math.round(minY + bh * 0.16));
  const neckScan1 = Math.min(maxY - 1, Math.round(minY + bh * 0.38));
  const neckScanExt = Math.min(maxY - 1, Math.round(minY + bh * 0.46));
  for (let y = neckScan0; y <= neckScan1; y++) {
    if (rowMax[y] >= rowMin[y]) {
      const rw = rowMax[y] - rowMin[y] + 1;
      if (rw < minHeadNeckW) {
        minHeadNeckW = rw;
        headEndRow = y;
      }
    }
  }
  if (headEndRow >= neckScan1 - 1 && neckScanExt > neckScan1) {
    for (let y = neckScan1 + 1; y <= neckScanExt; y++) {
      if (rowMax[y] >= rowMin[y]) {
        const rw = rowMax[y] - rowMin[y] + 1;
        if (rw < minHeadNeckW) {
          minHeadNeckW = rw;
          headEndRow = y;
        }
      }
    }
  }
  let headW = 0;
  for (let y = crownTop; y <= Math.max(crownTop + 1, headEndRow - 1); y++) {
    if (rowMax[y] >= rowMin[y]) {
      const rw = rowMax[y] - rowMin[y] + 1;
      if (rw > headW) headW = rw;
    }
  }
  if (headW < 4) headW = Math.max(4, bw * 0.5);

  const fx0 = Math.max(0, Math.round(spineX - 0.22 * headW));
  const fx1 = Math.min(w - 1, Math.round(spineX + 0.22 * headW));
  const fy0 = Math.max(0, Math.round(crownTop + 0.18 * (headEndRow - crownTop)));
  const fy1 = Math.min(
    h - 1,
    Math.max(fy0 + 2, Math.min(headEndRow - 2, Math.round(crownTop + 0.84 * (headEndRow - crownTop))))
  );
  let faceCount = 0;
  let lumSum = 0;
  let lumSqSum = 0;
  let edgeTransitions = 0;
  for (let y = fy0; y <= fy1; y++) {
    const ro = y * w;
    let prevDark: boolean | null = null;
    for (let x = fx0; x <= fx1; x++) {
      const o = (ro + x) * 4;
      if (rgba[o + 3] <= 80) continue;
      const lum = (0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]) / 255;
      lumSum += lum;
      lumSqSum += lum * lum;
      faceCount++;
      const isDark = lum < 0.42;
      if (prevDark !== null && isDark !== prevDark) edgeTransitions++;
      prevDark = isDark;
    }
  }
  const lumVar =
    faceCount > 4 ? Math.max(0, lumSqSum / faceCount - (lumSum / faceCount) * (lumSum / faceCount)) : 0;
  const edgeDensity = faceCount > 4 ? edgeTransitions / faceCount : 0;
  const faceDetail = Math.min(1, Math.sqrt(lumVar) * 1.8 + edgeDensity * 1.4);

  const narrowProfileBoost =
    aspectRatio < 0.38 && protrusionAsym > 0.12
      ? Math.min(0.32, (0.38 - aspectRatio) * 1.1 + protrusionAsym * 0.65)
      : 0;
  const scores: Record<CharacterViewAngle, number> = {
    front:
      symmetry * 0.46 +
      Math.min(1, faceDetail * 1.8) * 0.38 +
      (1 - Math.min(1, protrusionAsym * 1.6)) * 0.16 -
      narrowProfileBoost * 0.75,
    back:
      symmetry * 0.50 +
      (1 - Math.min(1, faceDetail * 1.9)) * 0.36 +
      (1 - Math.min(1, protrusionAsym * 1.5)) * 0.14 -
      narrowProfileBoost * 0.85,
    side:
      (1 - symmetry) * 0.38 +
      Math.min(1, protrusionAsym * 2.2) * 0.38 +
      Math.max(0, 1 - aspectRatio / 0.62) * 0.24 +
      narrowProfileBoost,
    threeQuarter:
      Math.max(0, 1 - Math.abs(symmetry - 0.70) * 2.4) * 0.42 +
      Math.min(1, faceDetail * 1.6) * 0.30 +
      Math.max(0, 1 - Math.abs(protrusionAsym - 0.26) * 2.4) * 0.28,
  };

  let bestAngle: CharacterViewAngle = 'front';
  let bestScore = -Infinity;
  for (const ang of ['front', 'threeQuarter', 'side', 'back'] as CharacterViewAngle[]) {
    if (scores[ang] > bestScore) {
      bestScore = scores[ang];
      bestAngle = ang;
    }
  }

  return {
    angle: bestAngle,
    symmetry,
    aspectRatio,
    protrusionAsym,
    faceDetail,
    scores,
  };
}

function permuteAngles(arr: CharacterViewAngle[]): CharacterViewAngle[][] {
  if (arr.length <= 1) return [arr];
  const out: CharacterViewAngle[][] = [];
  for (let i = 0; i < arr.length; i++) {
    const rest = [...arr.slice(0, i), ...arr.slice(i + 1)];
    for (const sub of permuteAngles(rest)) {
      out.push([arr[i], ...sub]);
    }
  }
  return out;
}

function choosePermutationsOfSize(pool: CharacterViewAngle[], k: number): CharacterViewAngle[][] {
  if (k <= 0) return [[]];
  if (k >= pool.length) return permuteAngles(pool);
  const out: CharacterViewAngle[][] = [];
  for (let i = 0; i < pool.length; i++) {
    const rest = [...pool.slice(0, i), ...pool.slice(i + 1)];
    for (const sub of choosePermutationsOfSize(rest, k - 1)) {
      out.push([pool[i], ...sub]);
    }
  }
  return out;
}

function sliceLocalPaperMapForCrop(
  fullMap: LocalPaperMap,
  x0: number,
  y0: number,
  cw: number,
  ch: number
): LocalPaperMap {
  const gw = Math.max(4, Math.min(fullMap.gw, Math.round((cw / Math.max(1, fullMap.w)) * fullMap.gw) + 2));
  const gh = Math.max(4, Math.min(fullMap.gh, Math.round((ch / Math.max(1, fullMap.h)) * fullMap.gh) + 2));
  const values = new Float32Array(gw * gh);
  for (let gy = 0; gy < gh; gy++) {
    const sy = y0 + (gy / Math.max(1, gh - 1)) * Math.max(0, ch - 1);
    for (let gx = 0; gx < gw; gx++) {
      const sx = x0 + (gx / Math.max(1, gw - 1)) * Math.max(0, cw - 1);
      values[gy * gw + gx] = sampleLocalPaperCeiling(fullMap, sx, sy);
    }
  }
  return {
    gw,
    gh,
    w: cw,
    h: ch,
    values,
    borderMedianLum: fullMap.borderMedianLum,
    borderP10Lum: fullMap.borderP10Lum,
    borderSat: fullMap.borderSat,
  };
}

export function splitMultiPoseSheetRGBA(
  sheetRgba: Uint8ClampedArray,
  w: number,
  h: number,
  options?: { alreadyTransparent?: boolean; targetSize?: number }
): MultiPoseSliceResult {
  const targetSize = options?.targetSize ?? 384;
  if (w < 8 || h < 8 || sheetRgba.length < w * h * 4) {
    return { poses: [], detectedCount: 0, layout: 'single' };
  }

  // 1) Strip exterior paper background + closed armpit/leg paper pockets cleanly
  const clean = new Uint8ClampedArray(sheetRgba);
  const paperHolder: { map: LocalPaperMap | null } = { map: null };
  if (!options?.alreadyTransparent) {
    stripPaperBackgroundBfsRGBA(clean, w, h, paperHolder);
  }

  // 2) Downsample into coarse occupancy grid (~160px max side) inclusive of last row/column
  const scale = Math.min(1, 160 / Math.max(w, h));
  const gw = Math.max(16, Math.round(w * scale));
  const gh = Math.max(16, Math.round(h * scale));
  const occ = new Uint8Array(gw * gh);

  for (let y = 0; y < gh; y++) {
    const sy0 = Math.floor((y * h) / gh);
    const sy1 = y === gh - 1 ? h : Math.max(sy0 + 1, Math.floor(((y + 1) * h) / gh));
    for (let x = 0; x < gw; x++) {
      const sx0 = Math.floor((x * w) / gw);
      const sx1 = x === gw - 1 ? w : Math.max(sx0 + 1, Math.floor(((x + 1) * w) / gw));
      let hit = false;
      for (let sy = sy0; sy < sy1 && !hit; sy++) {
        const ro = sy * w;
        for (let sx = sx0; sx < sx1; sx++) {
          if (clean[(ro + sx) * 4 + 3] > 40) {
            hit = true;
            break;
          }
        }
      }
      if (hit) occ[y * gw + x] = 1;
    }
  }

  // Detect horizontal split gutter (e.g. 2×2 grid sheet) so `colOcc` is computed
  // independently per horizontal band and upper-row poses NEVER merge lower-row gutters.
  const rowOccCount = new Int32Array(gh);
  let fgMinY = gh;
  let fgMaxY = -1;
  let totalOccCells = 0;
  for (let y = 0; y < gh; y++) {
    let cnt = 0;
    const ro = y * gw;
    for (let x = 0; x < gw; x++) {
      if (occ[ro + x]) cnt++;
    }
    rowOccCount[y] = cnt;
    if (cnt > 0) {
      if (y < fgMinY) fgMinY = y;
      if (y > fgMaxY) fgMaxY = y;
      totalOccCells += cnt;
    }
  }

  let splitY = -1;
  if (fgMaxY > fgMinY + 6 && totalOccCells > 0) {
    const fgSpanY = fgMaxY - fgMinY;
    const midY0 = fgMinY + Math.floor(fgSpanY * 0.25);
    const midY1 = fgMinY + Math.ceil(fgSpanY * 0.75);
    let bestGapLen = 0;
    let bestGapMid = -1;
    let curGapStart = -1;
    for (let y = midY0; y <= midY1; y++) {
      if (rowOccCount[y] === 0) {
        if (curGapStart === -1) curGapStart = y;
      } else if (curGapStart !== -1) {
        const len = y - curGapStart;
        if (len > bestGapLen) {
          bestGapLen = len;
          bestGapMid = Math.floor((curGapStart + y - 1) * 0.5);
        }
        curGapStart = -1;
      }
    }
    if (curGapStart !== -1) {
      const len = midY1 + 1 - curGapStart;
      if (len > bestGapLen) {
        bestGapLen = len;
        bestGapMid = Math.floor((curGapStart + midY1) * 0.5);
      }
    }
    if (bestGapLen >= 2 && bestGapMid > fgMinY && bestGapMid < fgMaxY) {
      let topMass = 0;
      let botMass = 0;
      for (let y = 0; y < bestGapMid; y++) topMass += rowOccCount[y];
      for (let y = bestGapMid + 1; y < gh; y++) botMass += rowOccCount[y];
      if (topMass >= totalOccCells * 0.15 && botMass >= totalOccCells * 0.15) {
        splitY = bestGapMid;
      }
    }
  }

  const dil = new Uint8Array(gw * gh);
  const bands: Array<[number, number]> =
    splitY !== -1
      ? [
          [0, splitY - 1],
          [splitY + 1, gh - 1],
        ]
      : [[0, gh - 1]];

  for (const [bY0, bY1] of bands) {
    if (bY1 < bY0) continue;
    const bandColOcc = new Uint8Array(gw);
    for (let x = 0; x < gw; x++) {
      for (let y = bY0; y <= bY1; y++) {
        if (occ[y * gw + x]) {
          bandColOcc[x] = 1;
          break;
        }
      }
    }
    // Dilate vertically within the band (`dy in -1..1`) so hats/antennas stay attached,
    // and horizontally ONLY into columns that already carry foreground ink in this band.
    for (let y = bY0; y <= bY1; y++) {
      for (let x = 0; x < gw; x++) {
        if (!occ[y * gw + x]) continue;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < bY0 || ny > bY1) continue;
          dil[ny * gw + x] = 1;
          if (x > 0 && bandColOcc[x - 1]) dil[ny * gw + (x - 1)] = 1;
          if (x + 1 < gw && bandColOcc[x + 1]) dil[ny * gw + (x + 1)] = 1;
        }
      }
    }
  }

  // Connected components on dilated grid
  const compId = new Int32Array(gw * gh).fill(-1);
  interface CompBox {
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
    count: number;
  }
  const boxes: CompBox[] = [];
  const queue = new Int32Array(gw * gh);

  for (let i = 0; i < gw * gh; i++) {
    if (!dil[i] || compId[i] !== -1) continue;
    const id = boxes.length;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    compId[i] = id;
    let minX = gw;
    let maxX = 0;
    let minY = gh;
    let maxY = 0;
    let count = 0;

    while (head < tail) {
      const idx = queue[head++];
      const cx = idx % gw;
      const cy = (idx - cx) / gw;
      if (occ[idx]) {
        count++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;
      }

      if (cx > 0 && dil[idx - 1] && compId[idx - 1] === -1) {
        compId[idx - 1] = id;
        queue[tail++] = idx - 1;
      }
      if (cx + 1 < gw && dil[idx + 1] && compId[idx + 1] === -1) {
        compId[idx + 1] = id;
        queue[tail++] = idx + 1;
      }
      if (cy > 0 && dil[idx - gw] && compId[idx - gw] === -1) {
        compId[idx - gw] = id;
        queue[tail++] = idx - gw;
      }
      if (cy + 1 < gh && dil[idx + gw] && compId[idx + gw] === -1) {
        compId[idx + gw] = id;
        queue[tail++] = idx + gw;
      }
    }
    if (count > 0 && maxX >= minX && maxY >= minY) {
      boxes.push({ minX, maxX, minY, maxY, count });
    }
  }

  if (boxes.length === 0) {
    return { poses: [], detectedCount: 0, layout: 'single' };
  }

  // Keep substantial character clusters (preserving narrow side profiles while filtering tiny specks) & cap at 4 views
  boxes.sort((a, b) => b.count - a.count);
  const peakCount = boxes[0].count;
  const minClusterCells = Math.max(4, Math.min(12, Math.floor(peakCount * 0.25)));
  const kept = boxes
    .filter((b) => b.count >= Math.max(minClusterCells, peakCount * 0.09))
    .slice(0, 4);

  // Detect 2x2 grid vs vertical stack vs horizontal strip layout
  const cyVals = kept.map((b) => (b.minY + b.maxY) * 0.5);
  const cxVals = kept.map((b) => (b.minX + b.maxX) * 0.5);
  const minCy = Math.min(...cyVals);
  const maxCy = Math.max(...cyVals);
  const minCx = Math.min(...cxVals);
  const maxCx = Math.max(...cxVals);
  const isGrid2x2 = kept.length >= 3 && maxCy - minCy > gh * 0.30;
  const isVerticalStack2 = kept.length === 2 && maxCy - minCy > gh * 0.30 && maxCx - minCx < gw * 0.22;

  if (isGrid2x2) {
    const midY = (minCy + maxCy) * 0.5;
    kept.sort((a, b) => {
      const rowA = (a.minY + a.maxY) * 0.5 < midY ? 0 : 1;
      const rowB = (b.minY + b.maxY) * 0.5 < midY ? 0 : 1;
      if (rowA !== rowB) return rowA - rowB;
      return a.minX - b.minX;
    });
  } else if (isVerticalStack2) {
    kept.sort((a, b) => a.minY - b.minY);
  } else {
    kept.sort((a, b) => a.minX - b.minX);
  }

  const angleMapping: CharacterViewAngle[] =
    kept.length === 1
      ? ['front']
      : kept.length === 2
        ? ['front', 'side']
        : kept.length === 3
          ? ['front', 'side', 'back']
          : ['front', 'threeQuarter', 'side', 'back'];

  const rawSlots: Array<{
    angle: CharacterViewAngle;
    rgba: Uint8ClampedArray;
    w: number;
    h: number;
    bbox: { x: number; y: number; w: number; h: number };
  }> = [];

  for (let i = 0; i < kept.length; i++) {
    const b = kept[i];
    const padX = Math.max(4, Math.round((w / gw) * 1.5));
    const padY = Math.max(4, Math.round((h / gh) * 1.5));
    const x0 = Math.max(0, Math.min(w - 1, Math.floor((b.minX * w) / gw) - padX));
    const y0 = Math.max(0, Math.min(h - 1, Math.floor((b.minY * h) / gh) - padY));
    const x1 = Math.max(x0, Math.min(w - 1, Math.ceil(((b.maxX + 1) * w) / gw) - 1 + padX));
    const y1 = Math.max(y0, Math.min(h - 1, Math.ceil(((b.maxY + 1) * h) / gh) - 1 + padY));
    const cw = Math.max(1, Math.min(w - x0, x1 - x0 + 1));
    const ch = Math.max(1, Math.min(h - y0, y1 - y0 + 1));

    const crop = new Uint8ClampedArray(cw * ch * 4);
    for (let cy = 0; cy < ch; cy++) {
      const srcOff = ((y0 + cy) * w + x0) * 4;
      const dstOff = cy * cw * 4;
      crop.set(clean.subarray(srcOff, srcOff + cw * 4), dstOff);
    }

    if (!options?.alreadyTransparent && cw >= 24 && ch >= 24) {
      const cropPaperMap = paperHolder.map
        ? x0 === 0 && y0 === 0 && cw === w && ch === h
          ? paperHolder.map
          : sliceLocalPaperMapForCrop(paperHolder.map, x0, y0, cw, ch)
        : null;
      cleanClosedBodyPaperPocketsRGBA(crop, cw, ch, cropPaperMap);
    }

    rawSlots.push({
      angle: angleMapping[i],
      rgba: crop,
      w: cw,
      h: ch,
      bbox: { x: x0, y: y0, w: cw, h: ch },
    });
  }

  // Auto-classify each sliced pose's view angle via silhouette symmetry, nose/foot protrusion & face ink detail
  // whenever the sheet poses exhibit genuine visual view variation (preserving sheet reading order on identical silhouettes).
  if (rawSlots.length === 1) {
    const c0 = classifyTurnaroundPoseAngleRGBA(rawSlots[0].rgba, rawSlots[0].w, rawSlots[0].h);
    if (c0.symmetry < 0.64 && c0.protrusionAsym > 0.24 && c0.aspectRatio < 0.48 && c0.scores.side > c0.scores.front + 0.14) {
      rawSlots[0].angle = 'side';
    }
  } else if (rawSlots.length >= 2) {
    const cls = rawSlots.map((s) => classifyTurnaroundPoseAngleRGBA(s.rgba, s.w, s.h));
    const syms = cls.map((c) => c.symmetry);
    const faces = cls.map((c) => c.faceDetail);
    const ars = cls.map((c) => c.aspectRatio);
    const prots = cls.map((c) => c.protrusionAsym);
    const hasVisualDifferentiation =
      Math.max(...syms) - Math.min(...syms) > 0.12 ||
      Math.max(...faces) - Math.min(...faces) > 0.08 ||
      Math.max(...ars) - Math.min(...ars) > 0.10 ||
      Math.max(...prots) - Math.min(...prots) > 0.10;

    if (hasVisualDifferentiation) {
      const perms =
        rawSlots.length === 3
          ? choosePermutationsOfSize(['front', 'threeQuarter', 'side', 'back'], 3)
          : permuteAngles(angleMapping);
      let bestPerm = angleMapping;
      let bestTotal = -Infinity;
      for (const perm of perms) {
        let total = 0;
        for (let i = 0; i < perm.length; i++) {
          total += cls[i].scores[perm[i]] + (perm[i] === angleMapping[i] ? 0.04 : 0);
        }
        if (total > bestTotal) {
          bestTotal = total;
          bestPerm = perm;
        }
      }

      // If no front pose is detected (every pose favors threeQuarter/side/back over front,
      // and the sheet is not just featureless symmetric silhouettes where front vs back is indistinguishable),
      // don't clobber side/back/threeQuarter slots onto 'front'.
      const allNonFrontWinners = cls.every((c) => c.angle !== 'front');
      const isAmbiguousFeaturelessPair =
        cls.some((c) => c.symmetry >= 0.80 && c.faceDetail < 0.06) &&
        cls.every((c) => c.faceDetail < 0.08);
      if (rawSlots.length < 4 && allNonFrontWinners && !isAmbiguousFeaturelessPair) {
        const nonFrontPool: CharacterViewAngle[] = ['threeQuarter', 'side', 'back'];
        const nfPerms = permuteAngles(nonFrontPool).map((p) => p.slice(0, rawSlots.length));
        let bestNfPerm: CharacterViewAngle[] | null = null;
        let bestNfTotal = -Infinity;
        for (const perm of nfPerms) {
          let total = 0;
          for (let i = 0; i < perm.length; i++) {
            total += cls[i].scores[perm[i]];
          }
          if (total > bestNfTotal) {
            bestNfTotal = total;
            bestNfPerm = perm;
          }
        }
        if (bestNfPerm && bestNfTotal >= bestTotal - 0.06) {
          bestPerm = bestNfPerm;
        }
      }

      for (let i = 0; i < rawSlots.length; i++) {
        rawSlots[i].angle = bestPerm[i];
      }
    }
  }

  // Normalize the Front slot first into targetSize canvas with 8% vertical margin,
  // then align EVERY other slot strictly to Front's 5-line anchors (`0.0 px` height match, `0%` wing/arm guillotine).
  const canonicalRefAnchors: ViewAnchors = {
    headTopV: 0.08,
    eyeLineV: 0.19,
    shoulderV: 0.34,
    hipV: 0.60,
    soleV: 0.92,
    centerU: 0.5,
    heightFrac: 0.84,
  };

  const frontIdx = Math.max(
    0,
    rawSlots.findIndex((s) => s.angle === 'front')
  );
  const frontAligned = alignViewToReferenceRGBA(
    rawSlots[frontIdx].rgba,
    rawSlots[frontIdx].w,
    rawSlots[frontIdx].h,
    canonicalRefAnchors,
    targetSize,
    targetSize
  );

  const frontWidth = Math.max(1, frontAligned.width);
  const poses: SlicedPoseRGBA[] = [];
  for (let i = 0; i < rawSlots.length; i++) {
    if (i === frontIdx) {
      const anchors: ViewAnchorsExtended = { ...frontAligned.anchors, refScaleRatio: 1 };
      poses.push({
        angle: rawSlots[i].angle,
        rgba: frontAligned.rgba,
        width: frontAligned.width,
        height: frontAligned.height,
        anchors,
        bbox: rawSlots[i].bbox,
        facingSign: anchors.facingSign,
        refScaleRatio: 1,
        faceLandmarks: anchors.faceLandmarks,
      });
    } else {
      const aligned = alignViewToReferenceRGBA(
        rawSlots[i].rgba,
        rawSlots[i].w,
        rawSlots[i].h,
        frontAligned.anchors,
        targetSize,
        targetSize
      );
      const refScaleRatio = aligned.width / frontWidth;
      const anchors: ViewAnchorsExtended = { ...aligned.anchors, refScaleRatio };
      poses.push({
        angle: rawSlots[i].angle,
        rgba: aligned.rgba,
        width: aligned.width,
        height: aligned.height,
        anchors,
        bbox: rawSlots[i].bbox,
        facingSign: anchors.facingSign,
        refScaleRatio,
        faceLandmarks: anchors.faceLandmarks,
      });
    }
  }

  return {
    poses,
    detectedCount: poses.length,
    layout: kept.length <= 1 ? 'single' : isGrid2x2 ? 'grid2x2' : 'horizontal',
  };
}

const SRGB_TO_LINEAR_LUT = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    lut[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

function labForwardF(t: number): number {
  return t > 0.008856451679035631 ? Math.cbrt(t) : 7.787037037037037 * t + 16 / 116;
}

function labInverseF(t: number): number {
  return t > 0.20689655172413793 ? t * t * t : (t - 16 / 116) / 7.787037037037037;
}

function srgbToLabD65(rByte: number, gByte: number, bByte: number): [number, number, number] {
  const r = SRGB_TO_LINEAR_LUT[rByte];
  const g = SRGB_TO_LINEAR_LUT[gByte];
  const b = SRGB_TO_LINEAR_LUT[bByte];
  const X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const Y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
  const Z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;
  const fx = labForwardF(X);
  const fy = labForwardF(Y);
  const fz = labForwardF(Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function labD65ToSrgb(L: number, a: number, b: number): [number, number, number] {
  const fy = (L + 16) / 116;
  const fx = fy + a / 500;
  const fz = fy - b / 200;
  const X = 0.95047 * labInverseF(fx);
  const Y = labInverseF(fy);
  const Z = 1.08883 * labInverseF(fz);

  const rLin = Math.max(0, Math.min(1, 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z));
  const gLin = Math.max(0, Math.min(1, -0.969266 * X + 1.8760108 * Y + 0.041556 * Z));
  const bLin = Math.max(0, Math.min(1, 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z));

  const toByte = (lin: number) => {
    const s = lin <= 0.0031308 ? 12.92 * lin : 1.055 * Math.pow(lin, 1 / 2.4) - 0.055;
    return Math.max(0, Math.min(255, Math.round(s * 255)));
  };
  return [toByte(rLin), toByte(gLin), toByte(bLin)];
}

const LAB_QUANTILE_BINS = 64;

interface ChannelHistogram64 {
  cdf: Float64Array;
  minVal: Float64Array;
  maxVal: Float64Array;
  quantiles: Float64Array;
  domMin: number;
  domMax: number;
}

function buildChannelHistogram64(values: Float32Array, count: number, domMin: number, domMax: number): ChannelHistogram64 {
  const bins = LAB_QUANTILE_BINS;
  const counts = new Int32Array(bins);
  const minVal = new Float64Array(bins).fill(Infinity);
  const maxVal = new Float64Array(bins).fill(-Infinity);
  const invSpan = bins / Math.max(1e-6, domMax - domMin);

  for (let i = 0; i < count; i++) {
    const v = values[i];
    const b = Math.max(0, Math.min(bins - 1, Math.floor((v - domMin) * invSpan)));
    counts[b]++;
    if (v < minVal[b]) minVal[b] = v;
    if (v > maxVal[b]) maxVal[b] = v;
  }

  const cdf = new Float64Array(bins);
  let running = 0;
  const denom = Math.max(1, count);
  for (let b = 0; b < bins; b++) {
    running += counts[b];
    cdf[b] = running / denom;
    if (counts[b] === 0) {
      const center = domMin + ((b + 0.5) / bins) * (domMax - domMin);
      minVal[b] = center;
      maxVal[b] = center;
    }
  }

  const quantiles = new Float64Array(bins);
  let bPtr = 0;
  for (let q = 0; q < bins; q++) {
    const p = (q + 0.5) / bins;
    while (bPtr < bins - 1 && cdf[bPtr] < p) bPtr++;
    while (bPtr > 0 && counts[bPtr] === 0) bPtr--;
    const cdfPrev = bPtr === 0 ? 0 : cdf[bPtr - 1];
    const span = cdf[bPtr] - cdfPrev;
    const t = span > 1e-9 ? Math.max(0, Math.min(1, (p - cdfPrev) / span)) : 0.5;
    quantiles[q] = minVal[bPtr] + (maxVal[bPtr] - minVal[bPtr]) * t;
  }

  return { cdf, minVal, maxVal, quantiles, domMin, domMax };
}

function matchValueQuantile64(val: number, srcHist: ChannelHistogram64, refHist: ChannelHistogram64): number {
  const bins = LAB_QUANTILE_BINS;
  const invSpan = bins / Math.max(1e-6, srcHist.domMax - srcHist.domMin);
  const fIdx = Math.max(0, Math.min(bins - 1e-6, (val - srcHist.domMin) * invSpan));
  const b = Math.floor(fIdx);
  const frac = fIdx - b;
  const cdfPrev = b === 0 ? 0 : srcHist.cdf[b - 1];
  const cdfCurr = srcHist.cdf[b];
  // Map uniform spike inside a single bin to its median quantile 0.5
  const p =
    cdfPrev === 0 && cdfCurr >= 1 - 1e-9
      ? 0.5
      : Math.max(0, Math.min(1, cdfPrev + (cdfCurr - cdfPrev) * frac));

  const qPos = p * (bins - 1);
  const q0 = Math.floor(qPos);
  const q1 = Math.min(bins - 1, q0 + 1);
  const qt = qPos - q0;
  return refHist.quantiles[q0] + (refHist.quantiles[q1] - refHist.quantiles[q0]) * qt;
}

/**
 * Style-Lock Filter: Performs 64-bin CIELAB (L*, a*, b*) quantile CDF matching between
 * `aiRgba` opaque foreground pixels and `refRgba` (sRGB <-> XYZ <-> CIELAB D65),
 * blended by `strength` in [0, 1] with zero synthetic hash noise.
 */
export function applyStyleLockFilterRGBA(
  aiRgba: Uint8ClampedArray,
  aiW: number,
  aiH: number,
  refRgba: Uint8ClampedArray,
  refW: number,
  refH: number,
  strength = 0.78
): Uint8ClampedArray {
  const refTotal = refW * refH;
  const aiTotal = aiW * aiH;
  if (refTotal < 1 || aiTotal < 1 || refRgba.length < refTotal * 4 || aiRgba.length < aiTotal * 4) {
    return new Uint8ClampedArray(aiRgba);
  }

  const refStep = Math.max(1, Math.floor(refTotal / 16000));
  const maxRefSamples = Math.ceil(refTotal / refStep);
  const refL = new Float32Array(maxRefSamples);
  const refA = new Float32Array(maxRefSamples);
  const refB = new Float32Array(maxRefSamples);
  let refCount = 0;

  for (let i = 0; i < refTotal; i += refStep) {
    const o = i * 4;
    if (refRgba[o + 3] < 80) continue;
    const [L, a, b] = srgbToLabD65(refRgba[o], refRgba[o + 1], refRgba[o + 2]);
    refL[refCount] = L;
    refA[refCount] = a;
    refB[refCount] = b;
    refCount++;
  }

  if (refCount === 0) {
    for (let i = 0; i < refTotal; i += refStep) {
      const o = i * 4;
      if (refRgba[o + 3] < 16) continue;
      const [L, a, b] = srgbToLabD65(refRgba[o], refRgba[o + 1], refRgba[o + 2]);
      refL[refCount] = L;
      refA[refCount] = a;
      refB[refCount] = b;
      refCount++;
    }
  }

  if (refCount === 0) {
    return new Uint8ClampedArray(aiRgba);
  }

  const aiIndices = new Int32Array(aiTotal);
  const aiL = new Float32Array(aiTotal);
  const aiA = new Float32Array(aiTotal);
  const aiB = new Float32Array(aiTotal);
  let aiCount = 0;

  for (let i = 0; i < aiTotal; i++) {
    const o = i * 4;
    if (aiRgba[o + 3] < 16) continue;
    const [L, a, b] = srgbToLabD65(aiRgba[o], aiRgba[o + 1], aiRgba[o + 2]);
    aiIndices[aiCount] = i;
    aiL[aiCount] = L;
    aiA[aiCount] = a;
    aiB[aiCount] = b;
    aiCount++;
  }

  if (aiCount === 0) {
    return new Uint8ClampedArray(aiRgba);
  }

  const refHistL = buildChannelHistogram64(refL, refCount, 0, 100);
  const refHistA = buildChannelHistogram64(refA, refCount, -128, 127);
  const refHistB = buildChannelHistogram64(refB, refCount, -128, 127);

  const srcHistL = buildChannelHistogram64(aiL, aiCount, 0, 100);
  const srcHistA = buildChannelHistogram64(aiA, aiCount, -128, 127);
  const srcHistB = buildChannelHistogram64(aiB, aiCount, -128, 127);

  const out = new Uint8ClampedArray(aiRgba.length);
  const blend = Math.max(0, Math.min(1, strength));
  const keep = 1 - blend;

  for (let k = 0; k < aiCount; k++) {
    const idx = aiIndices[k];
    const o = idx * 4;
    const L0 = aiL[k];
    const a0 = aiA[k];
    const b0 = aiB[k];

    const Lm = matchValueQuantile64(L0, srcHistL, refHistL);
    const am = matchValueQuantile64(a0, srcHistA, refHistA);
    const bm = matchValueQuantile64(b0, srcHistB, refHistB);

    const LOut = L0 * keep + Lm * blend;
    const aOut = a0 * keep + am * blend;
    const bOut = b0 * keep + bm * blend;

    const [rOut, gOut, bOutRgb] = labD65ToSrgb(LOut, aOut, bOut);
    out[o] = rOut;
    out[o + 1] = gOut;
    out[o + 2] = bOutRgb;
    out[o + 3] = aiRgba[o + 3];
  }

  return out;
}

// ============================================================================
// BROWSER CANVAS CONVENIENCE HELPERS
// ============================================================================

export function rgbaToCanvas(rgba: Uint8ClampedArray, w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  if (ctx) {
    const img = ctx.createImageData(w, h);
    img.data.set(rgba);
    ctx.putImageData(img, 0, 0);
  }
  return c;
}

/**
 * Reads RGBA pixels from a bounded temporary CPU analysis canvas (`willReadFrequently: true` ONLY
 * on the disposable scratch surface, zeroed via `releaseCanvasMemory` — `VETO-S3-12`), preventing
 * `> 8192 px` / `> 25 MP` `getImageData` memory spikes and preserving caller GPU scene acceleration.
 */
function readBoundedCanvasRgba(
  srcCanvas: HTMLCanvasElement,
  maxAnalysisDim: number
): { data: Uint8ClampedArray; width: number; height: number } | null {
  if (!srcCanvas || srcCanvas.width <= 0 || srcCanvas.height <= 0) {
    return null;
  }
  const rawW = srcCanvas.width;
  const rawH = srcCanvas.height;
  if (
    rawW > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    rawH > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
    rawW * rawH > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
  ) {
    throw new MediaIntakeError(
      'DIMENSIONS_EXCEEDED',
      'intakeErrDimensionsExceeded',
      `Turnaround canvas dimensions (${rawW}x${rawH}) exceed safe limit.`,
      { width: rawW, height: rawH }
    );
  }

  const scale = Math.min(1, Math.max(16, maxAnalysisDim) / Math.max(1, rawW, rawH));
  const tw = Math.max(1, Math.round(rawW * scale));
  const th = Math.max(1, Math.round(rawH * scale));

  if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    const tmp = document.createElement('canvas');
    tmp.width = tw;
    tmp.height = th;
    try {
      const tctx = tmp.getContext('2d', { willReadFrequently: true });
      if (!tctx) return null;
      tctx.clearRect(0, 0, tw, th);
      tctx.drawImage(srcCanvas, 0, 0, tw, th);
      return {
        data: tctx.getImageData(0, 0, tw, th).data,
        width: tw,
        height: th,
      };
    } finally {
      releaseCanvasMemory(tmp);
    }
  }

  const fallbackCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  if (!fallbackCtx) return null;
  return {
    data: fallbackCtx.getImageData(0, 0, rawW, rawH).data,
    width: rawW,
    height: rawH,
  };
}

export function extractViewAnchorsFromCanvas(canvas: HTMLCanvasElement): ViewAnchors {
  if (!canvas || canvas.width < 8 || canvas.height < 8) return defaultViewAnchors();
  const sample = readBoundedCanvasRgba(canvas, 1024);
  if (!sample || sample.width < 8 || sample.height < 8) return defaultViewAnchors();
  return extractViewAnchorsRGBA(sample.data, sample.width, sample.height);
}

export function alignViewCanvasToReference(
  srcCanvas: HTMLCanvasElement,
  refAnchors: ViewAnchors,
  angle: CharacterViewAngle,
  source: ViewSourceKind,
  outSize = 512
): RigViewSlot {
  const safeOutSize = Math.max(32, Math.min(2048, Math.round(outSize)));
  const sample = readBoundedCanvasRgba(srcCanvas, 1536);
  if (!sample) {
    return {
      angle,
      dataUrl: srcCanvas.toDataURL('image/png'),
      source,
      anchors: refAnchors,
      width: srcCanvas.width,
      height: srcCanvas.height,
      createdAt: Date.now(),
    };
  }
  const aligned = alignViewToReferenceRGBA(
    sample.data,
    sample.width,
    sample.height,
    refAnchors,
    safeOutSize,
    safeOutSize
  );
  const outCanvas = rgbaToCanvas(aligned.rgba, aligned.width, aligned.height);
  let dataUrl = '';
  try {
    dataUrl = outCanvas.toDataURL('image/png');
  } finally {
    releaseCanvasMemory(outCanvas);
  }
  return {
    angle,
    dataUrl,
    source,
    anchors: aligned.anchors,
    width: aligned.width,
    height: aligned.height,
    createdAt: Date.now(),
    ...(aligned.anchors.facingSign !== undefined ? { facingSign: aligned.anchors.facingSign } : {}),
    ...(aligned.anchors.refScaleRatio !== undefined ? { refScaleRatio: aligned.anchors.refScaleRatio } : {}),
    ...(aligned.anchors.faceLandmarks !== undefined ? { faceLandmarks: aligned.anchors.faceLandmarks } : {}),
  } as RigViewSlot;
}

export function applyStyleLockToCanvas(
  aiCanvas: HTMLCanvasElement,
  refCanvas: HTMLCanvasElement,
  strength = 0.78
): HTMLCanvasElement {
  const aiSample = readBoundedCanvasRgba(aiCanvas, 1536);
  const refSample = readBoundedCanvasRgba(refCanvas, 1024);
  if (!aiSample || !refSample) return aiCanvas;
  const locked = applyStyleLockFilterRGBA(
    aiSample.data,
    aiSample.width,
    aiSample.height,
    refSample.data,
    refSample.width,
    refSample.height,
    strength
  );
  return rgbaToCanvas(locked, aiSample.width, aiSample.height);
}

export function splitMultiPoseSheetCanvas(
  sheetCanvas: HTMLCanvasElement,
  targetSize = 512
): { slots: RigViewSlot[]; layout: MultiPoseSliceResult['layout'] } {
  const safeTargetSize = Math.max(32, Math.min(2048, Math.round(targetSize)));
  const sample = readBoundedCanvasRgba(sheetCanvas, 2048);
  if (!sample) return { slots: [], layout: 'single' };
  const res = splitMultiPoseSheetRGBA(sample.data, sample.width, sample.height, {
    targetSize: safeTargetSize,
  });
  const now = Date.now();
  const slots: RigViewSlot[] = res.poses.map((p) => {
    const c = rgbaToCanvas(p.rgba, p.width, p.height);
    let dataUrl = '';
    try {
      dataUrl = c.toDataURL('image/png');
    } finally {
      releaseCanvasMemory(c);
    }
    return {
      angle: p.angle,
      dataUrl,
      source: 'multi_pose_sheet',
      anchors: p.anchors,
      width: p.width,
      height: p.height,
      createdAt: now,
      ...(p.facingSign !== undefined ? { facingSign: p.facingSign } : {}),
      ...(p.refScaleRatio !== undefined ? { refScaleRatio: p.refScaleRatio } : {}),
      ...(p.faceLandmarks !== undefined ? { faceLandmarks: p.faceLandmarks } : {}),
    } as RigViewSlot;
  });
  return { slots, layout: res.layout };
}

/**
 * Validated Blob-to-Turnaround pipeline: enforces `0 ms` header validation + `<= 2048 px` decode
 * before slicing an A4 multi-pose turnaround sheet, releasing temporary canvases in `finally`.
 */
export async function splitMultiPoseSheetBlob(
  fileOrBlob: Blob,
  targetSize = 512,
  opts?: { maxDimension?: number; maxBytes?: number; signal?: AbortSignal }
): Promise<{ slots: RigViewSlot[]; layout: MultiPoseSliceResult['layout'] }> {
  await sniffAndValidateImageHeader(fileOrBlob, {
    maxBytes: opts?.maxBytes,
    maxDimension: DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
    maxPixels: DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
    signal: opts?.signal,
  });
  const decoded = await decodeValidatedImageToCanvas(fileOrBlob, {
    maxDimension: Math.max(64, Math.min(2048, opts?.maxDimension ?? 2048)),
    maxBytes: opts?.maxBytes,
    signal: opts?.signal,
  });
  try {
    return splitMultiPoseSheetCanvas(decoded.canvas, targetSize);
  } finally {
    releaseCanvasMemory(decoded.canvas);
  }
}

const CANONICAL_ANGLE_ORDER: CharacterViewAngle[] = ['front', 'side', 'back', 'threeQuarter'];

/**
 * Locale-safe Turkish/ASCII stem normalizer:
 * Decomposes `'İ' -> 'I\u0307'`, `'Ö' -> 'O\u0308'`, `'Ş' -> 'S\u0327'`, `'Ğ' -> 'G\u0306'`, `'Ç' -> 'C\u0327'`
 * BEFORE stripping combining marks and converting `'ı' -> 'i'` and `.toLowerCase()`,
 * preventing JavaScript's `'İ'.toLowerCase() === 'i\u0307'` bug on `'KARAKTER_PROFİL.png'`.
 */
function normalizeTrFileHint(name: string): string {
  return name
    .replace(/\.[^.]+$/, '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/ı/g, 'i')
    .toLowerCase();
}

export function detectAngleHintFromName(name?: string): CharacterViewAngle | null {
  if (!name) return null;
  const stem = normalizeTrFileHint(name);
  if (
    /(^|[^a-z0-9])(3-4|3_4|34|three|quarter|threequarter|three-quarter|three_quarter|uc_ceyrek|uc-ceyrek|ucceyrek|ucdort|uc-dort|uc_dort|capraz|45deg|45)([^a-z0-9]|$)/.test(
      stem
    )
  ) {
    return 'threeQuarter';
  }
  if (/(^|[^a-z0-9])(back|arka|sirt|rear|180deg|180)([^a-z0-9]|$)/.test(stem)) {
    return 'back';
  }
  if (/(^|[^a-z0-9])(side|yan|profil|profile|sol|sag|left|right|90deg|90)([^a-z0-9]|$)/.test(stem)) {
    return 'side';
  }
  if (/(^|[^a-z0-9])(front|on|face|0deg)([^a-z0-9]|$)/.test(stem)) {
    return 'front';
  }
  return null;
}

function detectLateralSignFromName(name?: string): -1 | 0 | 1 {
  if (!name) return 0;
  const stem = normalizeTrFileHint(name);
  const isLeft = /(^|[^a-z0-9])(sol|left)([^a-z0-9]|$)/.test(stem);
  const isRight = /(^|[^a-z0-9])(sag|right)([^a-z0-9]|$)/.test(stem);
  if (isLeft && !isRight) return -1;
  if (isRight && !isLeft) return 1;
  return 0;
}

/**
 * Maps 1..4 user-selected image files to canonical 2.5D character angles
 * (front / side / back / threeQuarter) using Turkish/English filename hints first,
 * then filling remaining open slots cleanly in natural selection order.
 * Lateral pairs (`sol|left` + `sag|sağ|right`) both stay paired on `side` (`facingSign: -1 / +1`),
 * never spilling onto `back` or `front`.
 */
export function assignItemsToViewAngles<T extends { name?: string }>(
  items: T[],
  options?: { requireFront?: boolean; preferEmptyAngles?: CharacterViewAngle[] }
): Array<{ angle: CharacterViewAngle; item: T; facingSign?: -1 | 0 | 1 }> {
  const capped = items.slice(0, 4);
  if (capped.length === 0) return [];
  const requireFront = options?.requireFront ?? true;
  const fallbackOrder =
    options?.preferEmptyAngles && options.preferEmptyAngles.length > 0
      ? [
          ...options.preferEmptyAngles,
          ...CANONICAL_ANGLE_ORDER.filter((a) => !options.preferEmptyAngles!.includes(a)),
        ]
      : CANONICAL_ANGLE_ORDER;

  const assigned = new Map<CharacterViewAngle, Array<{ item: T; facingSign?: -1 | 0 | 1 }>>();
  const explicitAngles = new Set<CharacterViewAngle>();
  const leftovers: T[] = [];

  for (const item of capped) {
    const hint = detectAngleHintFromName(item.name);
    if (hint) {
      const lateral = hint === 'side' ? detectLateralSignFromName(item.name) : 0;
      const existing = assigned.get(hint);
      if (!existing) {
        assigned.set(hint, [
          lateral !== 0 ? { item, facingSign: lateral } : { item },
        ]);
        explicitAngles.add(hint);
      } else if (
        hint === 'side' &&
        lateral !== 0 &&
        existing.every((e) => e.facingSign !== lateral)
      ) {
        existing.push({ item, facingSign: lateral });
      } else {
        leftovers.push(item);
      }
    } else {
      leftovers.push(item);
    }
  }

  for (const item of leftovers) {
    const nextAngle = fallbackOrder.find((a) => !assigned.has(a));
    if (nextAngle) assigned.set(nextAngle, [{ item }]);
  }

  if (requireFront && !assigned.has('front') && assigned.size > 0) {
    // Only promote an unnamed leftover to 'front'; NEVER clobber explicit 'side'/'back'/'threeQuarter' slots!
    const leftoverKey = Array.from(assigned.keys()).find((k) => !explicitAngles.has(k));
    if (leftoverKey) {
      const leftoverEntries = assigned.get(leftoverKey)!;
      assigned.delete(leftoverKey);
      assigned.set('front', leftoverEntries);
    }
  }

  const out: Array<{ angle: CharacterViewAngle; item: T; facingSign?: -1 | 0 | 1 }> = [];
  for (const angle of CANONICAL_ANGLE_ORDER) {
    const entries = assigned.get(angle);
    if (entries) {
      for (const entry of entries) {
        out.push(
          entry.facingSign !== undefined
            ? { angle, item: entry.item, facingSign: entry.facingSign }
            : { angle, item: entry.item }
        );
      }
    }
  }
  return out;
}

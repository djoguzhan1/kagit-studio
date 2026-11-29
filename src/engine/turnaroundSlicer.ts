import type { CharacterViewAngle, RigViewSlot, ViewAnchors, ViewSourceKind } from '../types/masterRig';
import { defaultViewAnchors } from '../types/masterRig';
import {
  cleanClosedBodyPaperPocketsRGBA,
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

export interface SlicedPoseRGBA {
  angle: CharacterViewAngle;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  anchors: ViewAnchors;
  bbox: { x: number; y: number; w: number; h: number };
}

export interface MultiPoseSliceResult {
  poses: SlicedPoseRGBA[];
  detectedCount: number;
  layout: 'horizontal' | 'grid2x2' | 'single';
}

/**
 * Extracts the 5 horizontal calibration lines (headTopV, eyeLineV, shoulderV, hipV, soleV)
 * and horizontal center of mass (centerU) from a transparent-background character RGBA buffer.
 */
export function extractViewAnchorsRGBA(
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): ViewAnchors {
  if (w < 8 || h < 8) return defaultViewAnchors();

  let minY = h;
  let maxY = -1;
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

  if (opaqueCount < 16 || maxY <= minY + 4) return defaultViewAnchors();

  const bodyH = Math.max(1, maxY - minY);
  const headTopV = minY / h;
  const soleV = maxY / h;
  const centerU = Math.max(0.12, Math.min(0.88, sumX / (opaqueCount * w)));

  // Neck pinch / shoulder expansion detection in 16%..44% of body height
  let neckRow = Math.round(minY + bodyH * 0.25);
  let minNeckW = Infinity;
  const neckStart = Math.max(minY + 1, Math.round(minY + bodyH * 0.16));
  const neckEnd = Math.min(maxY - 1, Math.round(minY + bodyH * 0.36));
  for (let y = neckStart; y <= neckEnd; y++) {
    if (rowWidth[y] > 0 && rowWidth[y] < minNeckW) {
      minNeckW = rowWidth[y];
      neckRow = y;
    }
  }

  // Shoulder sits just below the neck pinch where width widens out
  let shoulderRow = Math.min(maxY, Math.round(neckRow + bodyH * 0.08));
  let maxShoulderW = 0;
  const shEnd = Math.min(maxY - 1, Math.round(minY + bodyH * 0.44));
  for (let y = neckRow; y <= shEnd; y++) {
    if (rowWidth[y] > maxShoulderW) {
      maxShoulderW = rowWidth[y];
      shoulderRow = y;
    }
  }
  const shoulderV = Math.max(headTopV + 0.14 * (bodyH / h), Math.min(headTopV + 0.44 * (bodyH / h), shoulderRow / h));

  // Eye line sits roughly midway between crown and neck pinch
  const eyeLineV = Math.max(headTopV + 0.05 * (bodyH / h), (minY + (neckRow - minY) * 0.52) / h);

  // Hip/waist line around 55%..66% of body height
  const hipV = (minY + bodyH * 0.59) / h;

  return {
    headTopV,
    eyeLineV,
    shoulderV,
    hipV,
    soleV,
    centerU,
    heightFrac: Math.max(0.1, (maxY - minY) / h),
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
): { rgba: Uint8ClampedArray; width: number; height: number; anchors: ViewAnchors } {
  const safeOutW = Math.max(8, Math.round(outW));
  const safeOutH = Math.max(8, Math.round(outH));
  if (srcW < 1 || srcH < 1 || srcRgba.length < srcW * srcH * 4) {
    return {
      rgba: new Uint8ClampedArray(safeOutW * safeOutH * 4),
      width: safeOutW,
      height: safeOutH,
      anchors: refAnchors,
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

  return {
    rgba: out,
    width: finalOutW,
    height: safeOutH,
    anchors: extractViewAnchorsRGBA(out, finalOutW, safeOutH),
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

  // 3) Interior upper-head facial ink/eye contrast (high in Front / 3-4, near-zero on solid/plain Back)
  const fx0 = Math.max(0, Math.round(cx - bw * 0.18));
  const fx1 = Math.min(w - 1, Math.round(cx + bw * 0.18));
  const fy0 = Math.max(0, Math.round(minY + bh * 0.06));
  const fy1 = Math.min(h - 1, Math.round(minY + bh * 0.23));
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

  // Detect empty vertical gutter columns so horizontal dilation never merges adjacent wide poses
  const colOcc = new Uint8Array(gw);
  for (let x = 0; x < gw; x++) {
    for (let y = 0; y < gh; y++) {
      if (occ[y * gw + x]) {
        colOcc[x] = 1;
        break;
      }
    }
  }

  // Dilate vertically (`dy in -1..1`) so hats/antennas stay attached to their own pose,
  // and horizontally ONLY into columns that already carry foreground ink (`colOcc[nx] === 1`).
  const dil = new Uint8Array(gw * gh);
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      if (!occ[y * gw + x]) continue;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= gh) continue;
        dil[ny * gw + x] = 1;
        if (x > 0 && colOcc[x - 1]) dil[ny * gw + (x - 1)] = 1;
        if (x + 1 < gw && colOcc[x + 1]) dil[ny * gw + (x + 1)] = 1;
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
      cleanClosedBodyPaperPocketsRGBA(crop, cw, ch, null);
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
  if (rawSlots.length >= 2) {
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
      const perms = permuteAngles(angleMapping);
      let bestPerm = angleMapping;
      let bestTotal = -Infinity;
      for (const perm of perms) {
        let total = 0;
        for (let i = 0; i < perm.length; i++) {
          total += cls[i].scores[perm[i]] + (perm[i] === angleMapping[i] ? 0.06 : 0);
        }
        if (total > bestTotal) {
          bestTotal = total;
          bestPerm = perm;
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

  const poses: SlicedPoseRGBA[] = [];
  for (let i = 0; i < rawSlots.length; i++) {
    if (i === frontIdx) {
      poses.push({
        angle: rawSlots[i].angle,
        rgba: frontAligned.rgba,
        width: frontAligned.width,
        height: frontAligned.height,
        anchors: frontAligned.anchors,
        bbox: rawSlots[i].bbox,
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
      poses.push({
        angle: rawSlots[i].angle,
        rgba: aligned.rgba,
        width: aligned.width,
        height: aligned.height,
        anchors: aligned.anchors,
        bbox: rawSlots[i].bbox,
      });
    }
  }

  return {
    poses,
    detectedCount: poses.length,
    layout: kept.length <= 1 ? 'single' : isGrid2x2 ? 'grid2x2' : 'horizontal',
  };
}

/**
 * Style-Lock Filter: Quantizes and harmonizes an optional AI-generated side guide
 * strictly to the artist's original drawing palette, ink darkness, and subtle paper grain
 * so it NEVER looks like glossy synthetic AI art beside the real hand-drawn front view.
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
  const buckets = new Map<number, { r: number; g: number; b: number; n: number }>();
  let darkestLuma = 255;
  let darkestR = 24;
  let darkestG = 24;
  let darkestB = 26;
  const refStep = Math.max(1, Math.floor((refW * refH) / 6000));

  for (let i = 0; i < refW * refH; i += refStep) {
    const o = i * 4;
    if (refRgba[o + 3] < 80) continue;
    const r = refRgba[o];
    const g = refRgba[o + 1];
    const b = refRgba[o + 2];
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    if (luma < darkestLuma) {
      darkestLuma = luma;
      darkestR = r;
      darkestG = g;
      darkestB = b;
    }
    const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
    const cur = buckets.get(key);
    if (cur) {
      cur.r += r;
      cur.g += g;
      cur.b += b;
      cur.n++;
    } else {
      buckets.set(key, { r, g, b, n: 1 });
    }
  }

  const palette = Array.from(buckets.values())
    .sort((a, b) => b.n - a.n)
    .slice(0, 28)
    .map((c) => ({
      r: c.r / c.n,
      g: c.g / c.n,
      b: c.b / c.n,
    }));

  if (palette.length === 0) {
    return new Uint8ClampedArray(aiRgba);
  }

  palette.push({ r: darkestR, g: darkestG, b: darkestB });

  const out = new Uint8ClampedArray(aiRgba.length);
  const blend = Math.max(0, Math.min(1, strength));
  const keep = 1 - blend;

  for (let y = 0; y < aiH; y++) {
    const row = y * aiW;
    for (let x = 0; x < aiW; x++) {
      const o = (row + x) * 4;
      const a = aiRgba[o + 3];
      if (a < 16) continue;
      const r = aiRgba[o];
      const g = aiRgba[o + 1];
      const b = aiRgba[o + 2];

      let bestIdx = 0;
      let bestDist = Infinity;
      for (let p = 0; p < palette.length; p++) {
        const dr = r - palette[p].r;
        const dg = g - palette[p].g;
        const db = b - palette[p].b;
        const d = dr * dr * 0.30 + dg * dg * 0.59 + db * db * 0.11;
        if (d < bestDist) {
          bestDist = d;
          bestIdx = p;
        }
      }

      const target = palette[bestIdx];
      const hash = (((x * 374761393 + y * 668265263) ^ 0x5bf03635) >>> 0) % 256;
      const grain = (hash / 255 - 0.5) * 7.0;

      out[o] = Math.max(0, Math.min(255, Math.round(r * keep + target.r * blend + grain)));
      out[o + 1] = Math.max(0, Math.min(255, Math.round(g * keep + target.g * blend + grain)));
      out[o + 2] = Math.max(0, Math.min(255, Math.round(b * keep + target.b * blend + grain)));
      out[o + 3] = a;
    }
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
  };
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
    };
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

function detectAngleHintFromName(name?: string): CharacterViewAngle | null {
  if (!name) return null;
  const stem = normalizeTrFileHint(name);
  if (
    /(^|[^a-z0-9])(3-4|3_4|34|three|quarter|uc_ceyrek|uc-ceyrek|ucceyrek|capraz|45deg|45)([^a-z0-9]|$)/.test(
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

/**
 * Maps 1..4 user-selected image files to canonical 2.5D character angles
 * (front / side / back / threeQuarter) using Turkish/English filename hints first,
 * then filling remaining open slots cleanly in natural selection order.
 */
export function assignItemsToViewAngles<T extends { name?: string }>(
  items: T[],
  options?: { requireFront?: boolean; preferEmptyAngles?: CharacterViewAngle[] }
): Array<{ angle: CharacterViewAngle; item: T }> {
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

  const assigned = new Map<CharacterViewAngle, T>();
  const leftovers: T[] = [];

  for (const item of capped) {
    const hint = detectAngleHintFromName(item.name);
    if (hint && !assigned.has(hint)) {
      assigned.set(hint, item);
    } else {
      leftovers.push(item);
    }
  }

  for (const item of leftovers) {
    const nextAngle = fallbackOrder.find((a) => !assigned.has(a));
    if (nextAngle) assigned.set(nextAngle, item);
  }

  if (requireFront && !assigned.has('front') && assigned.size > 0) {
    const firstKey = Array.from(assigned.keys())[0];
    const firstItem = assigned.get(firstKey)!;
    assigned.delete(firstKey);
    assigned.set('front', firstItem);
  }

  const out: Array<{ angle: CharacterViewAngle; item: T }> = [];
  for (const angle of CANONICAL_ANGLE_ORDER) {
    const item = assigned.get(angle);
    if (item) out.push({ angle, item });
  }
  return out;
}

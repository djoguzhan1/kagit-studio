import type {
  EyeCapability,
  EyeLandmarkSpec,
  FacePartRole,
  FacialArchetypeProfile,
  FacialCapability,
  HeadRigidityMode,
  MouthCapability,
  MouthRealityMode,
} from '../types/masterRig';
import type { DrawingAnatomy } from './cartoonMotionEngine';
import type { UniversalCreatureClass } from './conformingMeshEngine';

/**
 * INKTROPE Stage 1 Face Decomposition & A1–A10 Archetype Guard Engine (Tier-0 Pure Leaf).
 * ------------------------------------------------------------------------------------
 * 100% pure TypedArray math (ZERO static value imports, ZERO DOM/Canvas APIs).
 * Runs identically in browser Web Workers, Node/Vitest, Hetzner CX43, and Starter Pack CLI.
 */

export interface FacePslgLoop {
  role: FacePartRole;
  closed: boolean;
  pointsUV: Float32Array;
  isRigid?: boolean;
}

export interface FaceTopologyPlan {
  isTransparentLineart: boolean;
  headBoundsUV: {
    minU: number;
    minV: number;
    maxU: number;
    maxV: number;
    centerU: number;
    centerV: number;
  };
  pslgLoops: FacePslgLoop[];
  lipSlitPairsUV: Array<{ upper: { x: number; y: number }; lower: { x: number; y: number } }>;
  upperTeethBoxUV?: { minU: number; minV: number; maxU: number; maxV: number } | null;
  rigidAccessoryBoxesUV: Array<{
    minU: number;
    minV: number;
    maxU: number;
    maxV: number;
    kind: 'hat' | 'glasses' | 'horns';
  }>;
  bangsPolygonUV?: Float32Array | null;
  browOverlayLoopsUV: Float32Array[];
  hingePivotUV?: { x: number; y: number } | null;
  unclampedLowerJawRim: boolean;
}

interface BBoxPx {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

interface Component2D {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  cx: number;
  cy: number;
  area: number;
  perimeter: number;
  touchesBorder: boolean;
  meanLum: number;
  meanSat: number;
  maxLum: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v | 0;
}

function xToU(x: number, width: number): number {
  return clamp01((x + 0.5) / Math.max(1, width));
}

function yToV(y: number, height: number): number {
  return clamp01((y + 0.5) / Math.max(1, height));
}

function rgbLum(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function rgbSat(r: number, g: number, b: number): number {
  const mx = r > g ? (r > b ? r : b) : g > b ? g : b;
  const mn = r < g ? (r < b ? r : b) : g < b ? g : b;
  return mx - mn;
}

function srgbToLab(r: number, g: number, b: number): [number, number, number] {
  let sr = r / 255;
  let sg = g / 255;
  let sb = b / 255;
  sr = sr <= 0.04045 ? sr / 12.92 : Math.pow((sr + 0.055) / 1.055, 2.4);
  sg = sg <= 0.04045 ? sg / 12.92 : Math.pow((sg + 0.055) / 1.055, 2.4);
  sb = sb <= 0.04045 ? sb / 12.92 : Math.pow((sb + 0.055) / 1.055, 2.4);

  const x = (sr * 0.4124564 + sg * 0.3575761 + sb * 0.1804375) / 0.95047;
  const y = sr * 0.2126729 + sg * 0.7151522 + sb * 0.0721750;
  const z = (sr * 0.0193339 + sg * 0.1191920 + sb * 0.9503041) / 1.08883;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function deltaE76(
  r1: number,
  g1: number,
  b1: number,
  r2: number,
  g2: number,
  b2: number
): number {
  const [L1, a1, b1l] = srgbToLab(r1, g1, b1);
  const [L2, a2, b2l] = srgbToLab(r2, g2, b2);
  return Math.hypot(L1 - L2, a1 - a2, b1l - b2l);
}

function defaultHeadBoneIdxForClass(creatureClass: UniversalCreatureClass): number {
  switch (creatureClass) {
    case 'quadruped':
      return 4;
    case 'avian_winged':
      return 3;
    case 'aquatic_fish':
      return 0;
    case 'serpentine_tentacle':
      return 0;
    case 'biped_tailed':
      return 2;
    case 'amorphous_vehicle':
      return 1;
    default:
      return 2;
  }
}

/**
 * FC-09: Extracts all mesh vertex indices belonging to the head/jaw assembly strictly by bone weight:
 * `sum_{b in {headBoneIdx, jawBoneIdx}} w_{i,b} > 0.35`, NEVER `vertexRegion === 0`.
 */
export function extractHeadVertexIndicesByWeight(
  boneIndices: Uint8Array,
  boneWeights: Float32Array,
  vertexCount: number,
  headBoneIdx: number,
  jawBoneIdx = -1
): Uint32Array {
  const stride = 4;
  const maxV = Math.min(
    Math.max(0, vertexCount | 0),
    Math.floor(boneIndices.length / stride),
    Math.floor(boneWeights.length / stride)
  );
  const hits: number[] = [];
  for (let i = 0; i < maxV; i++) {
    const base = i * stride;
    let wSum = 0;
    for (let k = 0; k < stride; k++) {
      const b = boneIndices[base + k];
      if (b === headBoneIdx || (jawBoneIdx >= 0 && b === jawBoneIdx)) {
        wSum += boneWeights[base + k];
      }
    }
    if (wSum > 0.35) {
      hits.push(i);
    }
  }
  return new Uint32Array(hits);
}

function computeFigureBounds(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  alphaMin = 24
): BBoxPx {
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (rgba[(row + x) * 4 + 3] >= alphaMin) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) {
    return { minX: 0, minY: 0, maxX: Math.max(0, w - 1), maxY: Math.max(0, h - 1) };
  }
  return { minX, minY, maxX, maxY };
}

function computeGrainSigmaInBox(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  box: BBoxPx
): number {
  const x0 = Math.max(1, box.minX + 1);
  const x1 = Math.min(w - 2, box.maxX - 1);
  const y0 = Math.max(1, box.minY + 1);
  const y1 = Math.min(h - 2, box.maxY - 1);
  if (x1 <= x0 || y1 <= y0) return 0;

  const diffs: number[] = [];
  const step = x1 - x0 > 140 || y1 - y0 > 140 ? 2 : 1;

  for (let y = y0; y <= y1; y += step) {
    for (let x = x0; x <= x1; x += step) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 128) continue;
      let lumSum = 0;
      let minL = 255;
      let maxL = 0;
      let valid = true;
      for (let dy = -1; dy <= 1 && valid; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const no = ((y + dy) * w + (x + dx)) * 4;
          if (rgba[no + 3] < 128) {
            valid = false;
            break;
          }
          const l = rgbLum(rgba[no], rgba[no + 1], rgba[no + 2]);
          lumSum += l;
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
        }
      }
      if (!valid) continue;
      // Ignore sharp cel/anti-aliased borders so crisp outlines don't inflate paper grain
      if (maxL - minL > 65) continue;
      const centerL = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
      diffs.push(Math.abs(centerL - lumSum / 9));
    }
  }
  if (diffs.length <= 16) return 0;
  diffs.sort((a, b) => a - b);
  // 1.4826 * median absolute deviation resists sparse edge outliers while firing on textured/charcoal grain
  const med = diffs[diffs.length >> 1];
  const p75 = diffs[Math.floor(diffs.length * 0.75)];
  return Math.max(med * 1.4826, p75 * 1.05);
}

/**
 * Guard 9C: Pure 5x5 separable Gaussian smoothing (sigma = 1.2 px) inside head ROI when grainSigma > 6.5.
 * Never mutates `srcRgba`; returns an isolated ROI buffer `[roiW * roiH * 4]`.
 */
function smoothHeadRoiGaussianSigma12(
  srcRgba: Uint8ClampedArray,
  w: number,
  h: number,
  roi: BBoxPx
): { buf: Uint8ClampedArray; roiW: number; roiH: number } {
  const roiW = Math.max(1, roi.maxX - roi.minX + 1);
  const roiH = Math.max(1, roi.maxY - roi.minY + 1);
  // 5-tap normalized Gaussian weights for sigma = 1.2 px
  const k = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136];
  const tmp = new Float32Array(roiW * roiH * 4);
  const out = new Uint8ClampedArray(roiW * roiH * 4);

  for (let ly = 0; ly < roiH; ly++) {
    const sy = clampInt(roi.minY + ly, 0, h - 1);
    for (let lx = 0; lx < roiW; lx++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sa = 0;
      for (let d = -2; d <= 2; d++) {
        const sx = clampInt(roi.minX + lx + d, 0, w - 1);
        const o = (sy * w + sx) * 4;
        const wt = k[d + 2];
        sr += srcRgba[o] * wt;
        sg += srcRgba[o + 1] * wt;
        sb += srcRgba[o + 2] * wt;
        sa += srcRgba[o + 3] * wt;
      }
      const to = (ly * roiW + lx) * 4;
      tmp[to] = sr;
      tmp[to + 1] = sg;
      tmp[to + 2] = sb;
      tmp[to + 3] = sa;
    }
  }

  for (let ly = 0; ly < roiH; ly++) {
    for (let lx = 0; lx < roiW; lx++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sa = 0;
      for (let d = -2; d <= 2; d++) {
        const ny = clampInt(ly + d, 0, roiH - 1);
        const to = (ny * roiW + lx) * 4;
        const wt = k[d + 2];
        sr += tmp[to] * wt;
        sg += tmp[to + 1] * wt;
        sb += tmp[to + 2] * wt;
        sa += tmp[to + 3] * wt;
      }
      const oo = (ly * roiW + lx) * 4;
      out[oo] = Math.round(sr);
      out[oo + 1] = Math.round(sg);
      out[oo + 2] = Math.round(sb);
      out[oo + 3] = Math.round(sa);
    }
  }
  return { buf: out, roiW, roiH };
}

function resolveHeadRoi(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  anatomy: DrawingAnatomy,
  creatureClass: UniversalCreatureClass,
  figBox: BBoxPx
): BBoxPx {
  const figW = Math.max(8, figBox.maxX - figBox.minX + 1);
  const figH = Math.max(8, figBox.maxY - figBox.minY + 1);

  if (creatureClass === 'quadruped') {
    // Check anterior head mass on left vs right in upper 62% of figure
    const midX = (figBox.minX + figBox.maxX) * 0.5;
    const upperMaxY = figBox.minY + Math.round(figH * 0.62);
    let leftUpper = 0;
    let rightUpper = 0;
    let leftTopMinY = upperMaxY;
    let rightTopMinY = upperMaxY;
    for (let y = figBox.minY; y <= upperMaxY; y++) {
      for (let x = figBox.minX; x <= figBox.maxX; x++) {
        if (rgba[(y * w + x) * 4 + 3] < 36) continue;
        if (x < midX - figW * 0.12) {
          leftUpper++;
          if (y < leftTopMinY) leftTopMinY = y;
        } else if (x > midX + figW * 0.12) {
          rightUpper++;
          if (y < rightTopMinY) rightTopMinY = y;
        }
      }
    }
    const rightSide = rightUpper >= leftUpper || rightTopMinY < leftTopMinY;
    const x0 = rightSide
      ? clampInt(Math.floor(figBox.minX + figW * 0.54), 0, w - 1)
      : figBox.minX;
    const x1 = rightSide
      ? figBox.maxX
      : clampInt(Math.ceil(figBox.minX + figW * 0.46), 0, w - 1);
    const y0 = figBox.minY;
    const y1 = clampInt(Math.ceil(figBox.minY + figH * 0.62), y0 + 10, h - 1);
    return tightAlphaBox(rgba, w, h, { minX: x0, minY: y0, maxX: x1, maxY: y1 }, 36);
  }

  if (creatureClass === 'aquatic_fish') {
    const x0 = clampInt(Math.floor(figBox.minX + figW * 0.52), 0, w - 1);
    const x1 = figBox.maxX;
    const y0 = clampInt(Math.floor(figBox.minY + figH * 0.12), 0, h - 1);
    const y1 = clampInt(Math.ceil(figBox.minY + figH * 0.88), y0 + 10, h - 1);
    return tightAlphaBox(rgba, w, h, { minX: x0, minY: y0, maxX: x1, maxY: y1 }, 36);
  }

  if (creatureClass === 'avian_winged') {
    // Isolate central-upper head cranium + protruding beak without grabbing wide horizontal wings
    const crownMaxY = clampInt(Math.ceil(figBox.minY + figH * 0.24), figBox.minY + 6, h - 1);
    let sx = 0;
    let cnt = 0;
    for (let y = figBox.minY; y <= crownMaxY; y++) {
      for (let x = figBox.minX; x <= figBox.maxX; x++) {
        if (rgba[(y * w + x) * 4 + 3] >= 36) {
          sx += x;
          cnt++;
        }
      }
    }
    const crownCx = cnt > 0 ? sx / cnt : anatomy.headCenterX * w;
    const halfBand = Math.max(24, Math.round(figW * 0.28));
    const y0 = figBox.minY;
    const y1 = clampInt(Math.ceil(figBox.minY + figH * 0.44), y0 + 12, h - 1);
    const searchBox: BBoxPx = {
      minX: clampInt(Math.floor(crownCx - halfBand), 0, w - 1),
      minY: y0,
      maxX: clampInt(Math.ceil(crownCx + halfBand), 0, w - 1),
      maxY: y1,
    };
    return tightAlphaBox(rgba, w, h, searchBox, 36);
  }

  if (creatureClass === 'amorphous_vehicle') {
    const y1 = clampInt(Math.ceil(figBox.minY + figH * 0.65), figBox.minY + 12, h - 1);
    return tightAlphaBox(rgba, w, h, { minX: figBox.minX, minY: figBox.minY, maxX: figBox.maxX, maxY: y1 }, 24);
  }

  // Humanoid / biped_tailed: allow small chin extension below headEndV while measuring X-width above shoulders
  const rawHeadBotY = clampInt(
    Math.max(figBox.minY + 16, Math.ceil(anatomy.headEndV * h)),
    figBox.minY + 12,
    figBox.maxY
  );
  const headBotY = clampInt(
    Math.max(rawHeadBotY, Math.round((anatomy.headCenterY + 0.17) * h)),
    figBox.minY + 14,
    Math.min(figBox.maxY, rawHeadBotY + Math.round(h * 0.08))
  );
  const cxPx = anatomy.headCenterX * w;
  const maxHalfW = Math.max(18, Math.round(w * 0.25));
  const upperBandY1 = clampInt(
    Math.round(figBox.minY + (rawHeadBotY - figBox.minY) * 0.78),
    figBox.minY + 8,
    rawHeadBotY
  );
  // Measure true head width in upper band (excluding coat shoulders below chin)
  const upperBox = tightAlphaBox(
    rgba,
    w,
    h,
    {
      minX: clampInt(Math.floor(cxPx - maxHalfW), figBox.minX, figBox.maxX),
      minY: figBox.minY,
      maxX: clampInt(Math.ceil(cxPx + maxHalfW), figBox.minX, figBox.maxX),
      maxY: upperBandY1,
    },
    36
  );
  const headHalfW = Math.max(14, Math.round((upperBox.maxX - upperBox.minX + 1) * 0.56));
  const rawBox: BBoxPx = {
    minX: clampInt(Math.floor(cxPx - headHalfW), figBox.minX, figBox.maxX),
    minY: figBox.minY,
    maxX: clampInt(Math.ceil(cxPx + headHalfW), figBox.minX, figBox.maxX),
    maxY: headBotY,
  };
  return tightAlphaBox(rgba, w, h, rawBox, 36);
}

function tightAlphaBox(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  box: BBoxPx,
  alphaMin: number
): BBoxPx {
  let minX = box.maxX;
  let minY = box.maxY;
  let maxX = box.minX;
  let maxY = box.minY;
  let found = false;
  const bx0 = clampInt(box.minX, 0, w - 1);
  const bx1 = clampInt(box.maxX, 0, w - 1);
  const by0 = clampInt(box.minY, 0, h - 1);
  const by1 = clampInt(box.maxY, 0, h - 1);
  for (let y = by0; y <= by1; y++) {
    const row = y * w;
    for (let x = bx0; x <= bx1; x++) {
      if (rgba[(row + x) * 4 + 3] >= alphaMin) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        found = true;
      }
    }
  }
  return found ? { minX, minY, maxX, maxY } : { minX: bx0, minY: by0, maxX: bx1, maxY: by1 };
}

function detectRobedHumanoidFromRgba(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  anatomy: DrawingAnatomy,
  figBox: BBoxPx
): boolean {
  const aspect = w / Math.max(1, h);
  if (aspect > 1.15) return false;
  const figH = figBox.maxY - figBox.minY + 1;
  if (figH < 24) return false;

  const measureCentralSpan = (vStart: number, vEnd: number): { avgSpan: number; solidFrac: number } => {
    const y0 = clampInt(Math.floor(vStart * h), figBox.minY, figBox.maxY);
    const y1 = clampInt(Math.ceil(vEnd * h), y0, figBox.maxY);
    const midX = clampInt(Math.round(anatomy.centerX * w), figBox.minX, figBox.maxX);
    let spanSum = 0;
    let solidRows = 0;
    let rows = 0;
    for (let y = y0; y <= y1; y++) {
      // Find opaque start near midX, then expand left/right only across contiguous torso/dress (stop at arm air gap!)
      let seedX = -1;
      for (let dx = 0; dx <= 8 && seedX < 0; dx++) {
        if (midX + dx <= figBox.maxX && rgba[(y * w + midX + dx) * 4 + 3] >= 48) seedX = midX + dx;
        else if (midX - dx >= figBox.minX && rgba[(y * w + midX - dx) * 4 + 3] >= 48) seedX = midX - dx;
      }
      if (seedX < 0) continue;
      let rMin = seedX;
      let rMax = seedX;
      while (rMin > figBox.minX && rgba[(y * w + rMin - 1) * 4 + 3] >= 48) rMin--;
      while (rMax < figBox.maxX && rgba[(y * w + rMax + 1) * 4 + 3] >= 48) rMax++;
      rows++;
      spanSum += (rMax - rMin + 1) / w;
      if (rMax - rMin >= 6) solidRows++;
    }
    return {
      avgSpan: rows > 0 ? spanSum / rows : 0,
      solidFrac: rows > 0 ? solidRows / rows : 0,
    };
  };

  const waist = measureCentralSpan(Math.max(0.42, anatomy.hipV - 0.14), Math.min(0.66, anatomy.hipV - 0.02));
  const hem = measureCentralSpan(Math.max(0.68, anatomy.groundV - 0.18), Math.max(0.72, anatomy.groundV - 0.06));
  const flareRatio = hem.avgSpan / Math.max(0.05, waist.avgSpan);
  return flareRatio > 1.45 && hem.solidFrac >= 0.72 && waist.avgSpan > 0.06;
}

function measureHeadOpaqueRatio(
  filledRgba: Uint8ClampedArray,
  w: number,
  h: number,
  headBox: BBoxPx
): number {
  const rx = Math.max(4, (headBox.maxX - headBox.minX) * 0.45);
  const ry = Math.max(4, (headBox.maxY - headBox.minY) * 0.45);
  const cx = (headBox.minX + headBox.maxX) * 0.5;
  const cy = (headBox.minY + headBox.maxY) * 0.5;

  let inside = 0;
  let opaque = 0;
  for (let y = Math.max(0, headBox.minY); y <= Math.min(h - 1, headBox.maxY); y++) {
    const dy = (y - cy) / ry;
    for (let x = Math.max(0, headBox.minX); x <= Math.min(w - 1, headBox.maxX); x++) {
      const dx = (x - cx) / rx;
      if (dx * dx + dy * dy <= 1.0) {
        inside++;
        if (filledRgba[(y * w + x) * 4 + 3] > 36) opaque++;
      }
    }
  }
  return inside > 0 ? opaque / inside : 1;
}

function extractComponentsInBox(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  box: BBoxPx,
  predicate: (r: number, g: number, b: number, a: number, x: number, y: number) => boolean
): Component2D[] {
  const bw = Math.max(1, box.maxX - box.minX + 1);
  const bh = Math.max(1, box.maxY - box.minY + 1);
  const mask = new Uint8Array(bw * bh);
  for (let ly = 0; ly < bh; ly++) {
    const py = box.minY + ly;
    if (py < 0 || py >= h) continue;
    for (let lx = 0; lx < bw; lx++) {
      const px = box.minX + lx;
      if (px < 0 || px >= w) continue;
      const o = (py * w + px) * 4;
      if (predicate(rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3], px, py)) {
        mask[ly * bw + lx] = 1;
      }
    }
  }

  const vis = new Uint8Array(bw * bh);
  const queue = new Int32Array(bw * bh);
  const comps: Component2D[] = [];

  for (let ly = 0; ly < bh; ly++) {
    for (let lx = 0; lx < bw; lx++) {
      const start = ly * bw + lx;
      if (!mask[start] || vis[start]) continue;
      vis[start] = 1;
      let qh = 0;
      let qt = 0;
      queue[qt++] = start;

      let minX = box.minX + lx;
      let maxX = minX;
      let minY = box.minY + ly;
      let maxY = minY;
      let sx = 0;
      let sy = 0;
      let area = 0;
      let perim = 0;
      let lumSum = 0;
      let satSum = 0;
      let maxLum = 0;
      let touchesBorder = false;

      while (qh < qt) {
        const cur = queue[qh++];
        const clx = cur % bw;
        const cly = (cur - clx) / bw;
        const px = box.minX + clx;
        const py = box.minY + cly;
        if (clx === 0 || clx === bw - 1 || cly === 0 || cly === bh - 1) touchesBorder = true;

        const o = (py * w + px) * 4;
        const lum = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
        const sat = rgbSat(rgba[o], rgba[o + 1], rgba[o + 2]);
        lumSum += lum;
        satSum += sat;
        if (lum > maxLum) maxLum = lum;

        sx += px;
        sy += py;
        area++;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;

        // 4-connected perimeter edge count
        let cardEdge = 0;
        if (clx === 0 || !mask[cur - 1]) cardEdge++;
        if (clx === bw - 1 || !mask[cur + 1]) cardEdge++;
        if (cly === 0 || !mask[cur - bw]) cardEdge++;
        if (cly === bh - 1 || !mask[cur + bw]) cardEdge++;
        if (cardEdge > 0) perim += 1;

        for (let dy = -1; dy <= 1; dy++) {
          const nly = cly + dy;
          if (nly < 0 || nly >= bh) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nlx = clx + dx;
            if (nlx < 0 || nlx >= bw) continue;
            const ni = nly * bw + nlx;
            if (mask[ni] && !vis[ni]) {
              vis[ni] = 1;
              queue[qt++] = ni;
            }
          }
        }
      }

      comps.push({
        minX,
        minY,
        maxX,
        maxY,
        cx: sx / area,
        cy: sy / area,
        area,
        perimeter: Math.max(1, perim),
        touchesBorder,
        meanLum: lumSum / area,
        meanSat: satSum / area,
        maxLum,
      });
    }
  }
  return comps;
}

/**
 * Guard 3A helper: computes straight-edge ratio and sharp corner count (|theta| > 65 deg)
 * on the head core polygon contour.
 */
function analyzeHeadContourPolygon(
  rgba: Uint8ClampedArray,
  w: number,
  _h: number,
  box: BBoxPx
): { straightEdgeRatio: number; sharpCornerCount: number } {
  const bw = box.maxX - box.minX + 1;
  const bh = box.maxY - box.minY + 1;
  if (bw < 14 || bh < 14) return { straightEdgeRatio: 0, sharpCornerCount: 0 };

  // Trace ONLY genuine air-facing silhouette boundary pixels (left, top, right — excluding neck/jaw cut at bottom)
  // so an internal horizontal crop line at faceBox.maxY never produces fake rectangular corners!
  const pts: Array<{ x: number; y: number }> = [];
  const step = Math.max(1, Math.floor(Math.min(bw, bh) / 40));

  // Left wall (bottom -> top): only pixels bordering transparent air on the left
  for (let y = box.maxY - 2; y >= box.minY + 1; y -= step) {
    for (let x = box.minX; x <= box.maxX; x++) {
      if (rgba[(y * w + x) * 4 + 3] >= 64) {
        if (x === 0 || rgba[(y * w + x - 1) * 4 + 3] < 48) {
          pts.push({ x, y });
        }
        break;
      }
    }
  }
  // Top cap (left -> right): only pixels bordering transparent air above
  for (let x = box.minX + 1; x <= box.maxX - 1; x += step) {
    for (let y = box.minY; y <= box.maxY; y++) {
      if (rgba[(y * w + x) * 4 + 3] >= 64) {
        if (y === 0 || rgba[((y - 1) * w + x) * 4 + 3] < 48) {
          pts.push({ x, y });
        }
        break;
      }
    }
  }
  // Right wall (top -> bottom): only pixels bordering transparent air on the right
  for (let y = box.minY + 1; y <= box.maxY - 2; y += step) {
    for (let x = box.maxX; x >= box.minX; x--) {
      if (rgba[(y * w + x) * 4 + 3] >= 64) {
        if (x === w - 1 || rgba[(y * w + x + 1) * 4 + 3] < 48) {
          pts.push({ x, y });
        }
        break;
      }
    }
  }

  const clean: Array<{ x: number; y: number }> = [];
  for (const p of pts) {
    const prev = clean[clean.length - 1];
    if (!prev || Math.hypot(p.x - prev.x, p.y - prev.y) >= 1.5) {
      clean.push(p);
    }
  }
  if (clean.length < 8) return { straightEdgeRatio: 0, sharpCornerCount: 0 };

  const rdp = (arr: Array<{ x: number; y: number }>, eps: number): Array<{ x: number; y: number }> => {
    if (arr.length <= 2) return arr;
    const a = arr[0];
    const b = arr[arr.length - 1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    let maxD = -1;
    let idx = 0;
    for (let i = 1; i < arr.length - 1; i++) {
      const p = arr[i];
      const d =
        len > 1e-6
          ? Math.abs(dy * p.x - dx * p.y + b.x * a.y - b.y * a.x) / len
          : Math.hypot(p.x - a.x, p.y - a.y);
      if (d > maxD) {
        maxD = d;
        idx = i;
      }
    }
    if (maxD > eps) {
      const left = rdp(arr.slice(0, idx + 1), eps);
      const right = rdp(arr.slice(idx), eps);
      return left.slice(0, -1).concat(right);
    }
    return [a, b];
  };

  // Fine epsilon (~1.4 px) distinguishes true linear walls from smooth curved circles/ellipses
  const eps = Math.max(1.2, Math.min(2.2, Math.min(bw, bh) * 0.018));
  const poly = rdp(clean, eps);
  if (poly.length < 3) return { straightEdgeRatio: 0, sharpCornerCount: 0 };

  let totalLen = 0;
  let straightLen = 0;
  let sharpCornerCount = 0;
  const cornerThresholdRad = (65 * Math.PI) / 180;
  const minEdgeLen = Math.max(12, Math.min(bw, bh) * 0.28);

  for (let i = 0; i < poly.length - 1; i++) {
    const pCur = poly[i];
    const pNext = poly[i + 1];
    const v2x = pNext.x - pCur.x;
    const v2y = pNext.y - pCur.y;
    const l2 = Math.hypot(v2x, v2y);
    totalLen += l2;
    if (l2 >= minEdgeLen) {
      straightLen += l2;
    }
    if (i > 0) {
      const pPrev = poly[i - 1];
      const v1x = pCur.x - pPrev.x;
      const v1y = pCur.y - pPrev.y;
      const l1 = Math.hypot(v1x, v1y);
      if (l1 >= 8 && l2 >= 8) {
        const dot = (v1x * v2x + v1y * v2y) / (l1 * l2);
        const turn = Math.acos(Math.max(-1, Math.min(1, dot)));
        if (turn > cornerThresholdRad) {
          sharpCornerCount++;
        }
      }
    }
  }

  return {
    straightEdgeRatio: totalLen > 0 ? straightLen / totalLen : 0,
    sharpCornerCount,
  };
}

function makeRing8UV(
  cxPx: number,
  cyPx: number,
  rxPx: number,
  ryPx: number,
  width: number,
  height: number
): Float32Array {
  const ring = new Float32Array(16);
  for (let k = 0; k < 8; k++) {
    const a = (k * Math.PI) / 4;
    ring[k * 2] = xToU(cxPx + Math.cos(a) * rxPx, width);
    ring[k * 2 + 1] = yToV(cyPx + Math.sin(a) * ryPx, height);
  }
  return ring;
}

function estimateSkinColor(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  box: BBoxPx
): { r: number; g: number; b: number; lum: number; found: boolean } {
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];
  const x0 = clampInt(Math.round(box.minX + (box.maxX - box.minX) * 0.2), 0, w - 1);
  const x1 = clampInt(Math.round(box.maxX - (box.maxX - box.minX) * 0.2), 0, w - 1);
  const y0 = clampInt(Math.round(box.minY + (box.maxY - box.minY) * 0.25), 0, h - 1);
  const y1 = clampInt(Math.round(box.minY + (box.maxY - box.minY) * 0.85), 0, h - 1);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 160) continue;
      const lum = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
      if (lum > 118) {
        rs.push(rgba[o]);
        gs.push(rgba[o + 1]);
        bs.push(rgba[o + 2]);
      }
    }
  }
  if (rs.length < 8) return { r: 244, g: 214, b: 186, lum: 220, found: false };
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = rs.length >> 1;
  const r = rs[mid];
  const g = gs[mid];
  const b = bs[mid];
  return { r, g, b, lum: rgbLum(r, g, b), found: true };
}

function sampleInkPalette(
  srcRgba: Uint8ClampedArray,
  w: number,
  h: number,
  box: BBoxPx
): { inkRgba: [number, number, number, number]; inkWidthPx: number } {
  let sr = 0;
  let sg = 0;
  let sb = 0;
  let cnt = 0;
  for (let y = Math.max(0, box.minY); y <= Math.min(h - 1, box.maxY); y++) {
    for (let x = Math.max(0, box.minX); x <= Math.min(w - 1, box.maxX); x++) {
      const o = (y * w + x) * 4;
      if (srcRgba[o + 3] < 120) continue;
      const lum = rgbLum(srcRgba[o], srcRgba[o + 1], srcRgba[o + 2]);
      if (lum < 95) {
        sr += srcRgba[o];
        sg += srcRgba[o + 1];
        sb += srcRgba[o + 2];
        cnt++;
      }
    }
  }
  if (cnt === 0) return { inkRgba: [24, 24, 28, 255], inkWidthPx: 2.0 };
  return {
    inkRgba: [Math.round(sr / cnt), Math.round(sg / cnt), Math.round(sb / cnt), 255],
    inkWidthPx: Math.max(1.5, Math.min(4.0, Math.max(w, h) * 0.008)),
  };
}

function detectHatAndHornsBox(
  rgba: Uint8ClampedArray,
  w: number,
  _h: number,
  headBox: BBoxPx,
  skinColor: { r: number; g: number; b: number; lum: number; found: boolean }
): { hatBox: BBoxPx | null; hornsBox: BBoxPx | null; faceStartY: number } {
  const headH = Math.max(8, headBox.maxY - headBox.minY + 1);
  const headW = Math.max(8, headBox.maxX - headBox.minX + 1);
  if (!skinColor.found || headH < 18) {
    return { hatBox: null, hornsBox: null, faceStartY: headBox.minY };
  }

  // Classify each row in upper 70% of headBox as dark-band (brim/crown) or bright-skin face row.
  // Stop brim tracking once >= 4 bright-skin rows appear so a mustache/eyes lower down never count as a hat!
  const scanEnd = headBox.minY + Math.round(headH * 0.72);
  let lastBrimEnd = -1;
  let maxBrimSpan = 0;
  let brimRun = 0;
  let skinSeenRun = 0;

  for (let y = headBox.minY; y <= scanEnd; y++) {
    let darkPx = 0;
    let skinPx = 0;
    let totalPx = 0;
    let rMin = headBox.maxX;
    let rMax = headBox.minX;
    for (let x = headBox.minX; x <= headBox.maxX; x++) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 120) continue;
      totalPx++;
      if (x < rMin) rMin = x;
      if (x > rMax) rMax = x;
      const lum = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
      if (lum < 102) darkPx++;
      if (lum > 132 && deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], skinColor.r, skinColor.g, skinColor.b) < 30) {
        skinPx++;
      }
    }
    if (totalPx > 4 && skinPx / totalPx >= 0.45) {
      skinSeenRun++;
      if (skinSeenRun >= 4) break;
    } else {
      skinSeenRun = 0;
    }
    const rowW = rMax >= rMin ? rMax - rMin + 1 : 0;
    if (totalPx > 4 && darkPx / totalPx >= 0.62 && rowW >= headW * 0.40) {
      brimRun++;
      if (rowW > maxBrimSpan) maxBrimSpan = rowW;
      if (brimRun >= 3) lastBrimEnd = y + 1;
    } else {
      brimRun = 0;
    }
  }

  let skinTopY = -1;
  const searchSkinFrom = lastBrimEnd >= 0 ? lastBrimEnd : headBox.minY;
  for (let y = searchSkinFrom; y <= scanEnd; y++) {
    let skinPx = 0;
    let totalPx = 0;
    for (let x = headBox.minX; x <= headBox.maxX; x++) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 120) continue;
      totalPx++;
      const lum = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
      const dE = deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], skinColor.r, skinColor.g, skinColor.b);
      if (lum > 132 && dE < 30) skinPx++;
    }
    if (totalPx > 4 && skinPx / totalPx >= 0.30) {
      skinTopY = y;
      break;
    }
  }

  if (skinTopY < 0 || skinTopY - headBox.minY < Math.max(8, headH * 0.16)) {
    return { hatBox: null, hornsBox: null, faceStartY: headBox.minY };
  }

  // Verify the hat band immediately above skinTopY is genuinely wide (>= 0.42 * headW), not a thin robot antenna
  let hatMinX = headBox.maxX;
  let hatMaxX = headBox.minX;
  let darkCount = 0;
  let hornMinX = headBox.maxX;
  let hornMaxX = headBox.minX;
  let hornMinY = skinTopY;
  let hornMaxY = headBox.minY;
  let hornPx = 0;
  let opCount = 0;

  for (let y = headBox.minY; y < skinTopY; y++) {
    for (let x = headBox.minX; x <= headBox.maxX; x++) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 120) continue;
      opCount++;
      const lum = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
      const sat = rgbSat(rgba[o], rgba[o + 1], rgba[o + 2]);
      if (lum < 105 && sat < 45) {
        darkCount++;
        if (x < hatMinX) hatMinX = x;
        if (x > hatMaxX) hatMaxX = x;
      } else if (sat > 45 && lum > 110) {
        hornPx++;
        if (x < hornMinX) hornMinX = x;
        if (x > hornMaxX) hornMaxX = x;
        if (y < hornMinY) hornMinY = y;
        if (y > hornMaxY) hornMaxY = y;
      }
    }
  }

  if (
    opCount < 12 ||
    darkCount / opCount < 0.38 ||
    hatMaxX - hatMinX < headW * 0.42 ||
    maxBrimSpan < headW * 0.42
  ) {
    return { hatBox: null, hornsBox: null, faceStartY: headBox.minY };
  }

  const hatBox: BBoxPx = {
    minX: hatMinX,
    minY: headBox.minY,
    maxX: hatMaxX,
    maxY: skinTopY,
  };
  const hornsBox: BBoxPx | null =
    hornPx >= 10 && hornMaxX > hornMinX && hornMaxY > hornMinY
      ? { minX: hornMinX, minY: hornMinY, maxX: hornMaxX, maxY: hornMaxY }
      : null;

  return { hatBox, hornsBox, faceStartY: skinTopY };
}

function detectInnerJawBottomY(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  headBox: BBoxPx,
  faceStartY: number,
  skinColor: { r: number; g: number; b: number; lum: number; found: boolean }
): number {
  if (!skinColor.found) return headBox.maxY;
  const cx = Math.round((headBox.minX + headBox.maxX) * 0.5);
  // Sample wider central band (34% of head width) so dark mustache/open-mouth/visor in center doesn't hide cheek/jaw skin
  const halfScan = Math.max(6, Math.round((headBox.maxX - headBox.minX) * 0.32));
  let lastSkinY = faceStartY;
  let sawSkin = false;
  const maxScanY = Math.min(h - 1, headBox.maxY + Math.round(h * 0.08));
  let nonSkinStreak = 0;
  for (let y = faceStartY; y <= maxScanY; y++) {
    let skinCnt = 0;
    let opCnt = 0;
    for (let x = Math.max(0, cx - halfScan); x <= Math.min(w - 1, cx + halfScan); x++) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 120) continue;
      opCnt++;
      const dE = deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], skinColor.r, skinColor.g, skinColor.b);
      if (dE < 26) skinCnt++;
    }
    if (opCnt > 0 && skinCnt / opCnt >= 0.22) {
      lastSkinY = y;
      sawSkin = true;
      nonSkinStreak = 0;
    } else if (sawSkin && y > faceStartY + 12) {
      nonSkinStreak++;
      if (nonSkinStreak >= Math.max(8, Math.round((headBox.maxY - faceStartY) * 0.28))) {
        break;
      }
    }
  }
  return Math.max(faceStartY + 12, Math.min(maxScanY, lastSkinY + 2));
}

function detectGlassesAndEyes(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  faceBox: BBoxPx,
  rawHeadBox: BBoxPx,
  faceCx: number
): {
  eyewearType: 'none' | 'clear_glasses' | 'sunglasses';
  glassesBox: BBoxPx | null;
  innerL: BBoxPx | null;
  innerR: BBoxPx | null;
} {
  const fw = faceBox.maxX - faceBox.minX + 1;
  const fh = faceBox.maxY - faceBox.minY + 1;
  const rawH = rawHeadBox.maxY - rawHeadBox.minY + 1;
  const eyeBand: BBoxPx = {
    minX: faceBox.minX + 1,
    minY: faceBox.minY + Math.floor(fh * 0.06),
    maxX: faceBox.maxX - 1,
    maxY: Math.min(h - 1, Math.max(faceBox.minY + Math.ceil(fh * 0.56), rawHeadBox.minY + Math.ceil(rawH * 0.58))),
  };
  const darkComps = extractComponentsInBox(
    rgba,
    w,
    h,
    eyeBand,
    (r, g, b, a) => a >= 120 && rgbLum(r, g, b) < 88 && rgbSat(r, g, b) < 55
  );

  for (const c of darkComps) {
    // Reject components touching left/right outer silhouette edges or forehead top outline
    if (c.minX <= eyeBand.minX || c.maxX >= eyeBand.maxX || c.minY <= faceBox.minY + 2) continue;
    // Reject lower-face mouths (must lie in upper/mid face relative to head)
    if (c.cy > rawHeadBox.minY + rawH * 0.56 && c.cy > faceBox.minY + fh * 0.52) continue;
    const cw = c.maxX - c.minX + 1;
    const ch = c.maxY - c.minY + 1;
    if (cw >= fw * 0.88) continue;
    // Dual-lens glasses frame straddles midline and is wide (cw > 0.36 * fw) with two pockets
    if (
      c.minX < faceCx - fw * 0.14 &&
      c.maxX > faceCx + fw * 0.14 &&
      cw >= fw * 0.36 &&
      ch >= Math.max(6, fh * 0.12) &&
      ch <= fh * 0.45
    ) {
      // Sample left & right lens pocket interiors
      const leftPocket: BBoxPx = {
        minX: c.minX + Math.max(2, Math.round(cw * 0.08)),
        minY: c.minY + Math.max(2, Math.round(ch * 0.18)),
        maxX: Math.floor(faceCx - Math.max(2, cw * 0.08)),
        maxY: c.maxY - Math.max(2, Math.round(ch * 0.18)),
      };
      const rightPocket: BBoxPx = {
        minX: Math.ceil(faceCx + Math.max(2, cw * 0.08)),
        minY: c.minY + Math.max(2, Math.round(ch * 0.18)),
        maxX: c.maxX - Math.max(2, Math.round(cw * 0.08)),
        maxY: c.maxY - Math.max(2, Math.round(ch * 0.18)),
      };

      if (leftPocket.maxX <= leftPocket.minX + 2 || rightPocket.maxX <= rightPocket.minX + 2) {
        continue;
      }

      const measurePocketLums = (p: BBoxPx): { p75Lum: number; meanLum: number; count: number } => {
        const lums: number[] = [];
        let sum = 0;
        for (let y = p.minY; y <= p.maxY; y++) {
          for (let x = p.minX; x <= p.maxX; x++) {
            const o = (y * w + x) * 4;
            if (rgba[o + 3] < 80) continue;
            const l = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
            lums.push(l);
            sum += l;
          }
        }
        if (lums.length === 0) return { p75Lum: 0, meanLum: 0, count: 0 };
        lums.sort((a, b) => a - b);
        return {
          p75Lum: lums[Math.floor(lums.length * 0.75)],
          meanLum: sum / lums.length,
          count: lums.length,
        };
      };

      const lStat = measurePocketLums(leftPocket);
      const rStat = measurePocketLums(rightPocket);
      if (lStat.count >= 6 && rStat.count >= 6) {
        // Verify the midline bridge is narrow (<= 42% of lens height) and below the bridge is skin (not white teeth/tongue)
        let bridgeH = 0;
        let lowerMidTeethOrDark = 0;
        let lowerMidTotal = 0;
        const midX = Math.round(faceCx);
        for (let y = c.minY; y <= c.maxY; y++) {
          const o = (y * w + midX) * 4;
          const lum = rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]);
          const sat = rgbSat(rgba[o], rgba[o + 1], rgba[o + 2]);
          if (rgba[o + 3] >= 120 && lum < 88) bridgeH++;
          if (y >= c.minY + Math.ceil(ch * 0.48)) {
            lowerMidTotal++;
            if (rgba[o + 3] >= 120 && ((lum > 235 && sat < 25) || lum < 88)) {
              lowerMidTeethOrDark++;
            }
          }
        }
        if (bridgeH > 0 && bridgeH <= ch * 0.42 && (lowerMidTotal === 0 || lowerMidTeethOrDark / lowerMidTotal < 0.5)) {
          const avgLensLum = (lStat.p75Lum + rStat.p75Lum) * 0.5;
          const eyewearType: 'clear_glasses' | 'sunglasses' =
            avgLensLum < 105 ? 'sunglasses' : 'clear_glasses';
          return {
            eyewearType,
            glassesBox: { minX: c.minX, minY: c.minY, maxX: c.maxX, maxY: c.maxY },
            innerL: leftPocket,
            innerR: rightPocket,
          };
        }
      }
    }
  }
  return { eyewearType: 'none', glassesBox: null, innerL: null, innerR: null };
}

function detectBangsAndBrows(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  faceBox: BBoxPx,
  eyeRowApproxY: number,
  skinColor: { r: number; g: number; b: number; lum: number; found: boolean }
): {
  bangsPolygonUV: Float32Array | null;
  browOverlayLoopsUV: Float32Array[];
} {
  if (!skinColor.found) return { bangsPolygonUV: null, browOverlayLoopsUV: [] };
  const fw = faceBox.maxX - faceBox.minX + 1;
  const fh = faceBox.maxY - faceBox.minY + 1;
  if (fw < 16 || fh < 16) return { bangsPolygonUV: null, browOverlayLoopsUV: [] };

  // Check upper crown-connected hair pixels (dE > 22 from skin) reaching down near/across eyeRowApproxY
  const upperBox: BBoxPx = {
    minX: faceBox.minX,
    minY: faceBox.minY,
    maxX: faceBox.maxX,
    maxY: clampInt(Math.round(eyeRowApproxY + fh * 0.06), faceBox.minY + 4, faceBox.maxY),
  };

  // Sample crown color along top 15% of head/hair
  let hr = 0;
  let hg = 0;
  let hb = 0;
  let hCnt = 0;
  const crownEnd = faceBox.minY + Math.max(3, Math.round(fh * 0.14));
  for (let y = faceBox.minY; y <= crownEnd; y++) {
    for (let x = faceBox.minX; x <= faceBox.maxX; x++) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 140) continue;
      const dE = deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], skinColor.r, skinColor.g, skinColor.b);
      if (dE > 22) {
        hr += rgba[o];
        hg += rgba[o + 1];
        hb += rgba[o + 2];
        hCnt++;
      }
    }
  }
  if (hCnt < 12) return { bangsPolygonUV: null, browOverlayLoopsUV: [] };
  const hairR = hr / hCnt;
  const hairG = hg / hCnt;
  const hairB = hb / hCnt;

  const hairComps = extractComponentsInBox(
    rgba,
    w,
    h,
    upperBox,
    (r, g, b, a) =>
      a >= 140 &&
      deltaE76(r, g, b, skinColor.r, skinColor.g, skinColor.b) > 22 &&
      deltaE76(r, g, b, hairR, hairG, hairB) < 38
  );

  let bangsComp: Component2D | null = null;
  const faceMidX = Math.round((faceBox.minX + faceBox.maxX) * 0.5);
  const centerHalf = Math.max(4, Math.round(fw * 0.18));
  const minCenterThick = Math.max(5, Math.round(fh * 0.10));
  for (const c of hairComps) {
    const cw = c.maxX - c.minX + 1;
    // Must touch crown, reach brow/upper-eye zone, AND have real hair mass (>= 5px thick) across central forehead (not 2px outline!)
    if (
      c.minY <= faceBox.minY + Math.max(3, fh * 0.14) &&
      c.maxY >= eyeRowApproxY - fh * 0.08 &&
      cw >= fw * 0.45 &&
      c.area >= fw * 3
    ) {
      let thickCols = 0;
      let testedCols = 0;
      for (let x = Math.max(c.minX, faceMidX - centerHalf); x <= Math.min(c.maxX, faceMidX + centerHalf); x++) {
        testedCols++;
        let colHair = 0;
        let maxCenterY = c.minY;
        for (let y = c.minY; y <= Math.min(c.maxY, Math.round(eyeRowApproxY)); y++) {
          const o = (y * w + x) * 4;
          if (
            rgba[o + 3] >= 140 &&
            deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], skinColor.r, skinColor.g, skinColor.b) > 22
          ) {
            colHair++;
            if (y > maxCenterY) maxCenterY = y;
          }
        }
        if (colHair >= minCenterThick && maxCenterY >= eyeRowApproxY - fh * 0.10) thickCols++;
      }
      if (testedCols > 0 && thickCols / testedCols >= 0.45) {
        if (!bangsComp || c.area > bangsComp.area) bangsComp = c;
      }
    }
  }

  let bangsPolygonUV: Float32Array | null = null;
  if (bangsComp) {
    // Sample 8-point lower contour + top cap of bangs
    const pts: number[] = [];
    pts.push(xToU(bangsComp.minX, w), yToV(bangsComp.minY, h));
    pts.push(xToU(bangsComp.maxX, w), yToV(bangsComp.minY, h));
    const slices = 5;
    for (let s = slices; s >= 0; s--) {
      const sx = Math.round(bangsComp.minX + ((bangsComp.maxX - bangsComp.minX) * s) / slices);
      let botY = bangsComp.minY;
      for (let y = bangsComp.maxY; y >= bangsComp.minY; y--) {
        const o = (y * w + sx) * 4;
        if (
          rgba[o + 3] >= 140 &&
          deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], skinColor.r, skinColor.g, skinColor.b) > 22
        ) {
          botY = y;
          break;
        }
      }
      pts.push(xToU(sx, w), yToV(botY, h));
    }
    bangsPolygonUV = new Float32Array(pts);
  }

  // Isolated brow strokes above eyeRowApproxY (not touching bangsComp if any)
  const browOverlayLoopsUV: Float32Array[] = [];
  if (bangsComp) {
    const browBox: BBoxPx = {
      minX: faceBox.minX + Math.round(fw * 0.14),
      minY: faceBox.minY + Math.round(fh * 0.14),
      maxX: faceBox.maxX - Math.round(fw * 0.14),
      maxY: Math.max(faceBox.minY + 6, Math.round(eyeRowApproxY - fh * 0.06)),
    };
    const browComps = extractComponentsInBox(
      rgba,
      w,
      h,
      browBox,
      (r, g, b, a) => a >= 140 && rgbLum(r, g, b) < 110
    );
    for (const bc of browComps) {
      if (bc.touchesBorder) continue;
      const bw = bc.maxX - bc.minX + 1;
      const bh = bc.maxY - bc.minY + 1;
      if (bw >= 4 && bw <= fw * 0.35 && bh <= Math.max(5, fh * 0.08) && bw > bh * 1.4) {
        browOverlayLoopsUV.push(
          new Float32Array([
            xToU(bc.minX, w),
            yToV(bc.cy, h),
            xToU(bc.cx, w),
            yToV(bc.minY, h),
            xToU(bc.maxX, w),
            yToV(bc.cy, h),
          ])
        );
      }
    }
  }

  return { bangsPolygonUV, browOverlayLoopsUV };
}

function detectVisorAndLeds(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  faceBox: BBoxPx
): {
  visorBoxUV: { cx: number; cy: number; halfW: number; halfH: number; cornerR: number } | null;
  visorBoxPx: BBoxPx | null;
  leds: Component2D[];
} {
  const fw = faceBox.maxX - faceBox.minX + 1;
  const fh = faceBox.maxY - faceBox.minY + 1;
  const scanBox: BBoxPx = {
    minX: faceBox.minX + 2,
    minY: faceBox.minY + Math.floor(fh * 0.10),
    maxX: faceBox.maxX - 2,
    maxY: faceBox.minY + Math.ceil(fh * 0.72),
  };

  // Visor is a large dark interior region (L < 95) inside the head
  const darkComps = extractComponentsInBox(
    rgba,
    w,
    h,
    scanBox,
    (r, g, b, a) => a >= 160 && rgbLum(r, g, b) < 95
  );

  let bestVisor: Component2D | null = null;
  for (const c of darkComps) {
    if (c.touchesBorder) continue;
    const cw = c.maxX - c.minX + 1;
    const ch = c.maxY - c.minY + 1;
    const fillRatio = c.area / Math.max(1, cw * ch);
    if (cw >= fw * 0.32 && ch >= Math.max(8, fh * 0.14) && cw > ch * 1.15 && fillRatio > 0.42) {
      if (!bestVisor || c.area > bestVisor.area) bestVisor = c;
    }
  }
  if (!bestVisor) {
    return { visorBoxUV: null, visorBoxPx: null, leds: [] };
  }

  const visorBoxPx: BBoxPx = {
    minX: bestVisor.minX,
    minY: bestVisor.minY,
    maxX: bestVisor.maxX,
    maxY: bestVisor.maxY,
  };
  const visorBoxUV = {
    cx: xToU((bestVisor.minX + bestVisor.maxX) * 0.5, w),
    cy: yToV((bestVisor.minY + bestVisor.maxY) * 0.5, h),
    halfW: ((bestVisor.maxX - bestVisor.minX + 1) * 0.5) / Math.max(1, w),
    halfH: ((bestVisor.maxY - bestVisor.minY + 1) * 0.5) / Math.max(1, h),
    cornerR: Math.min(bestVisor.maxX - bestVisor.minX, bestVisor.maxY - bestVisor.minY) * 0.15 / Math.max(w, h),
  };

  // Guard 3B: Dual-polarity LED scan inside visorBoxUV (lum > 170 || sat > 65)
  const leds = extractComponentsInBox(
    rgba,
    w,
    h,
    visorBoxPx,
    (r, g, b, a) => a >= 140 && (rgbLum(r, g, b) > 170 || rgbSat(r, g, b) > 65)
  )
    .filter((c) => !c.touchesBorder && c.area >= 3)
    .sort((a, b) => a.cx - b.cx);

  return { visorBoxUV, visorBoxPx, leds };
}

/**
 * Detects anterior beak (A4) or snout (A5) protrusion & hinge pivot.
 */
function detectBeakOrSnout(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  headBox: BBoxPx,
  creatureClass: UniversalCreatureClass
): {
  beakProtrusionRatio: number;
  facingDir: 1 | -1;
  hingePivotUV: { x: number; y: number } | null;
  craniumBox: BBoxPx;
} {
  const hw = Math.max(8, headBox.maxX - headBox.minX + 1);
  const hh = Math.max(8, headBox.maxY - headBox.minY + 1);

  if (creatureClass !== 'avian_winged' && creatureClass !== 'quadruped') {
    return {
      beakProtrusionRatio: 0,
      facingDir: 1,
      hingePivotUV: null,
      craniumBox: headBox,
    };
  }

  // Find upper-crown cranium center X (where vertical thickness is maximum)
  let maxColH = 0;
  let bestColX = (headBox.minX + headBox.maxX) * 0.5;
  let colSumX = 0;
  let colCnt = 0;
  for (let x = headBox.minX; x <= headBox.maxX; x++) {
    let colH = 0;
    for (let y = headBox.minY; y <= headBox.maxY; y++) {
      if (rgba[(y * w + x) * 4 + 3] >= 48) colH++;
    }
    if (colH > maxColH) {
      maxColH = colH;
      bestColX = x;
      colSumX = x;
      colCnt = 1;
    } else if (colH >= maxColH * 0.85) {
      colSumX += x;
      colCnt++;
    }
  }
  const craniumCx = colCnt > 0 ? colSumX / colCnt : bestColX;
  const leftSpan = craniumCx - headBox.minX;
  const rightSpan = headBox.maxX - craniumCx;
  const facingDir: 1 | -1 = rightSpan >= leftSpan ? 1 : -1;
  const craniumHalfW = Math.min(leftSpan, rightSpan, hh * 0.62);
  const protrusionPx = Math.max(0, Math.max(leftSpan, rightSpan) - craniumHalfW);
  const beakProtrusionRatio = protrusionPx / Math.max(8, craniumHalfW * 2);

  const craniumBox: BBoxPx = {
    minX: clampInt(Math.round(craniumCx - craniumHalfW), headBox.minX, headBox.maxX),
    minY: headBox.minY,
    maxX: clampInt(Math.round(craniumCx + craniumHalfW), headBox.minX, headBox.maxX),
    maxY: headBox.maxY,
  };

  // Hinge pivot sits where the beak/snout meets the anterior cranium edge
  const hingeX =
    facingDir > 0
      ? clampInt(Math.round(craniumCx + craniumHalfW * 0.72), headBox.minX, headBox.maxX)
      : clampInt(Math.round(craniumCx - craniumHalfW * 0.72), headBox.minX, headBox.maxX);
  let hingeYSum = 0;
  let hingeYCnt = 0;
  const tipX = facingDir > 0 ? headBox.maxX - Math.round(hw * 0.12) : headBox.minX + Math.round(hw * 0.12);
  const scanX0 = Math.min(hingeX, tipX);
  const scanX1 = Math.max(hingeX, tipX);
  for (let y = headBox.minY; y <= headBox.maxY; y++) {
    for (let x = scanX0; x <= scanX1; x++) {
      if (rgba[(y * w + x) * 4 + 3] >= 64) {
        hingeYSum += y;
        hingeYCnt++;
      }
    }
  }
  const hingeY = hingeYCnt > 0 ? hingeYSum / hingeYCnt : (headBox.minY + headBox.maxY) * 0.55;

  return {
    beakProtrusionRatio,
    facingDir,
    hingePivotUV: { x: xToU(hingeX, w), y: yToV(hingeY, h) },
    craniumBox,
  };
}

function detectScarfOccluder(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  headBox: BBoxPx,
  chinY: number,
  skinColor: { r: number; g: number; b: number; lum: number; found: boolean }
): { hasScarf: boolean; coversMouth: boolean } {
  const hw = headBox.maxX - headBox.minX + 1;
  const hh = headBox.maxY - headBox.minY + 1;
  if (hw < 12 || hh < 12) return { hasScarf: false, coversMouth: false };

  // Scan central neck band around chinY .. chinY + 0.24*hh for saturated/distinct wrapped scarf
  // (central scan ignores side/back hair like A2 while reliably catching neck-wrapped scarves)
  const bandY0 = clampInt(Math.round(chinY - hh * 0.08), 0, h - 1);
  const bandY1 = clampInt(Math.round(chinY + hh * 0.24), bandY0, h - 1);
  const cx = Math.round((headBox.minX + headBox.maxX) * 0.5);
  const scanX0 = clampInt(cx - Math.round(hw * 0.22), headBox.minX, headBox.maxX);
  const scanX1 = clampInt(cx + Math.round(hw * 0.22), headBox.minX, headBox.maxX);
  let satPx = 0;
  let totPx = 0;
  let topScarfY = bandY1;
  let sr = 0;
  let sg = 0;
  let sb = 0;
  for (let y = bandY0; y <= bandY1; y++) {
    let rowSat = 0;
    let rowOp = 0;
    for (let x = scanX0; x <= scanX1; x++) {
      const o = (y * w + x) * 4;
      if (rgba[o + 3] < 140) continue;
      rowOp++;
      totPx++;
      const sat = rgbSat(rgba[o], rgba[o + 1], rgba[o + 2]);
      const dE = skinColor.found
        ? deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], skinColor.r, skinColor.g, skinColor.b)
        : sat;
      if (sat > 55 && dE > 28) {
        satPx++;
        rowSat++;
        sr += rgba[o];
        sg += rgba[o + 1];
        sb += rgba[o + 2];
      }
    }
    if (rowOp > 3 && rowSat / rowOp > 0.45 && y < topScarfY) {
      topScarfY = y;
    }
  }
  if (totPx <= 12 || satPx / totPx <= 0.32) {
    return { hasScarf: false, coversMouth: false };
  }
  const coversMouth = topScarfY <= chinY - Math.max(4, hh * 0.14);
  if (coversMouth) {
    return { hasScarf: true, coversMouth: true };
  }
  // If neck band does NOT cover mouth, ensure it's a distinct neck scarf (different color from torso flanks below) rather than a shirt/tunic
  const scR = sr / satPx;
  const scG = sg / satPx;
  const scB = sb / satPx;
  const torsoY = clampInt(Math.round(chinY + hh * 0.50), 0, h - 1);
  let flankDiff = 0;
  let flankTested = 0;
  for (const fx of [cx - Math.round(hw * 0.30), cx + Math.round(hw * 0.30)]) {
    if (fx < 0 || fx >= w) continue;
    const o = (torsoY * w + fx) * 4;
    if (rgba[o + 3] < 140) continue;
    if (rgbLum(rgba[o], rgba[o + 1], rgba[o + 2]) < 60) continue;
    flankTested++;
    if (deltaE76(rgba[o], rgba[o + 1], rgba[o + 2], scR, scG, scB) > 22) {
      flankDiff++;
    }
  }
  const hasScarf = flankTested > 0 && flankDiff > 0;
  return { hasScarf, coversMouth: false };
}

function detectMustacheAndMouth(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  faceBox: BBoxPx,
  eyeBottomY: number,
  chinY: number,
  isTransparentLineart: boolean,
  isRigidMechanical: boolean,
  skinColor: { r: number; g: number; b: number; lum: number; found: boolean },
  customMouthsPresent: boolean
): {
  occluderKind: 'none' | 'beard' | 'scarf' | 'mask' | 'mustache';
  mouthRealityMode: MouthRealityMode;
  mouthCapability: MouthCapability;
  mouthCenterUV: { x: number; y: number };
  mouthBoxUV: { cx: number; cy: number; invW: number; invH: number };
  upperTeethBoxPx: BBoxPx | null;
  mouthCavityBoxPx: BBoxPx | null;
  cavityRgba: [number, number, number, number];
  tongueRgba: [number, number, number, number];
  teethRgba: [number, number, number, number];
} {
  const fw = Math.max(8, faceBox.maxX - faceBox.minX + 1);
  const faceCx = (faceBox.minX + faceBox.maxX) * 0.5;
  const mouthZoneY0 = clampInt(Math.round(eyeBottomY + 2), faceBox.minY, chinY);
  const mouthZoneY1 = clampInt(
    Math.round(chinY - (isRigidMechanical ? 4 : 1)),
    mouthZoneY0,
    faceBox.maxY
  );

  const fallbackCenter = {
    x: xToU(faceCx, w),
    y: yToV((mouthZoneY0 + mouthZoneY1) * 0.5, h),
  };
  const fallbackBox = {
    cx: fallbackCenter.x,
    cy: fallbackCenter.y,
    invW: w / Math.max(8, fw * 0.34),
    invH: h / Math.max(4, (mouthZoneY1 - mouthZoneY0 + 1) * 0.55),
  };

  let occluderKind: 'none' | 'beard' | 'scarf' | 'mask' | 'mustache' = 'none';
  let scanY0 = mouthZoneY0;

  // Guard 1B: Detect wide horizontal dark mustache (w > 0.14 * faceW) above mouth slit
  if (!isTransparentLineart && !isRigidMechanical && mouthZoneY1 - mouthZoneY0 >= 8) {
    const musBox: BBoxPx = {
      minX: clampInt(Math.floor(faceCx - fw * 0.38), faceBox.minX + 1, faceBox.maxX - 1),
      minY: mouthZoneY0,
      maxX: clampInt(Math.ceil(faceCx + fw * 0.38), faceBox.minX + 1, faceBox.maxX - 1),
      maxY: clampInt(Math.floor(mouthZoneY0 + (mouthZoneY1 - mouthZoneY0) * 0.65), mouthZoneY0, mouthZoneY1),
    };
    const musComps = extractComponentsInBox(
      rgba,
      w,
      h,
      musBox,
      (r, g, b, a) => a >= 140 && rgbLum(r, g, b) < 110
    ).filter((c) => c.minX > musBox.minX && c.maxX < musBox.maxX);

    // Check either one wide midline-spanning mustache OR symmetric twin mustache halves at similar Y
    const wideSingle = musComps.find(
      (c) =>
        c.maxX - c.minX + 1 > fw * 0.14 &&
        Math.abs(c.cx - faceCx) < fw * 0.14 &&
        c.maxY - c.minY + 1 <= (chinY - eyeBottomY) * 0.48
    );
    const leftHalf = musComps.filter((c) => c.cx < faceCx && c.maxX >= faceCx - fw * 0.08);
    const rightHalf = musComps.filter((c) => c.cx > faceCx && c.minX <= faceCx + fw * 0.08);
    let twinMustacheMaxY = -1;
    if (wideSingle) {
      const hasMouthBelow = musComps.some(
        (other) => other !== wideSingle && other.minY > wideSingle.maxY && Math.abs(other.cx - faceCx) < fw * 0.18
      );
      const mh = wideSingle.maxY - wideSingle.minY + 1;
      const mw = wideSingle.maxX - wideSingle.minX + 1;
      if (hasMouthBelow || (mh >= 5 && mw > fw * 0.30 && wideSingle.maxY < chinY - 4)) {
        twinMustacheMaxY = wideSingle.maxY;
      }
    } else if (leftHalf.length > 0 && rightHalf.length > 0) {
      for (const l of leftHalf) {
        for (const r of rightHalf) {
          if (Math.abs(l.cy - r.cy) <= 4 && r.maxX - l.minX + 1 > fw * 0.22) {
            twinMustacheMaxY = Math.max(twinMustacheMaxY, l.maxY, r.maxY);
          }
        }
      }
    }
    if (twinMustacheMaxY > 0 && twinMustacheMaxY + 2 <= mouthZoneY1) {
      occluderKind = 'mustache';
      scanY0 = twinMustacheMaxY + 1;
    }
  }

  const mScanBox: BBoxPx = {
    minX: clampInt(Math.floor(faceCx - fw * 0.36), faceBox.minX + 1, faceBox.maxX - 1),
    minY: scanY0,
    maxX: clampInt(Math.ceil(faceCx + fw * 0.36), faceBox.minX + 1, faceBox.maxX - 1),
    maxY: mouthZoneY1,
  };
  if (mScanBox.maxX <= mScanBox.minX + 2 || mScanBox.maxY < mScanBox.minY) {
    return {
      occluderKind,
      mouthRealityMode: 'C_none_or_occluded',
      mouthCapability: 'C_none_or_occluded',
      mouthCenterUV: fallbackCenter,
      mouthBoxUV: fallbackBox,
      upperTeethBoxPx: null,
      mouthCavityBoxPx: null,
      cavityRgba: [48, 20, 26, 255],
      tongueRgba: [224, 108, 134, 255],
      teethRgba: [250, 250, 252, 255],
    };
  }

  const skinThreshold = skinColor.found ? Math.max(88, Math.min(155, skinColor.lum - 36)) : 120;
  const alphaGate = isTransparentLineart ? 36 : 110;

  // Guard 8A: Check for B_open_cavity (dark cavity + bright teeth lum>185, sat<45 and/or pink tongue)
  if (!isTransparentLineart && mScanBox.maxY - mScanBox.minY >= 6) {
    const darkCavComps = extractComponentsInBox(
      rgba,
      w,
      h,
      mScanBox,
      (r, g, b, a) => a >= 140 && rgbLum(r, g, b) < 92
    ).filter((c) => !c.touchesBorder);

    // Also include enclosed mouth interior (cavity + teeth + tongue combined!)
    const mouthInteriorComps = extractComponentsInBox(
      rgba,
      w,
      h,
      mScanBox,
      (r, g, b, a) => {
        if (a < 140) return false;
        const lum = rgbLum(r, g, b);
        const sat = rgbSat(r, g, b);
        const isDarkCav = lum < 92;
        const isTeeth = lum > 185 && sat < 45 && (!skinColor.found || deltaE76(r, g, b, skinColor.r, skinColor.g, skinColor.b) > 12);
        const isTongue =
          r > g + 45 &&
          r > b + 20 &&
          lum > 85 &&
          (!skinColor.found || deltaE76(r, g, b, skinColor.r, skinColor.g, skinColor.b) > 28);
        return isDarkCav || isTeeth || isTongue;
      }
    ).filter(
      (c) =>
        c.minX > mScanBox.minX &&
        c.maxX < mScanBox.maxX &&
        Math.abs(c.cx - faceCx) < fw * 0.24
    );

    const bestCav = mouthInteriorComps.sort((a, b) => b.area - a.area)[0];
    if (bestCav && bestCav.maxY - bestCav.minY + 1 >= 6 && bestCav.maxX - bestCav.minX + 1 >= 6) {
      let teethMinX = bestCav.maxX;
      let teethMaxX = bestCav.minX;
      let teethMinY = bestCav.maxY;
      let teethMaxY = bestCav.minY;
      let teethCnt = 0;
      let tr = 0;
      let tg = 0;
      let tb = 0;

      let tongueCnt = 0;
      let tongueMinY = bestCav.maxY;
      let tongueMaxY = bestCav.minY;
      let gr = 0;
      let gg = 0;
      let gb = 0;

      let cavCnt = 0;
      let cr = 0;
      let cg = 0;
      let cb = 0;

      for (let y = bestCav.minY; y <= bestCav.maxY; y++) {
        for (let x = bestCav.minX; x <= bestCav.maxX; x++) {
          const o = (y * w + x) * 4;
          if (rgba[o + 3] < 140) continue;
          const r = rgba[o];
          const g = rgba[o + 1];
          const b = rgba[o + 2];
          const lum = rgbLum(r, g, b);
          const sat = rgbSat(r, g, b);
          if (lum > 185 && sat < 45) {
            teethCnt++;
            tr += r;
            tg += g;
            tb += b;
            if (x < teethMinX) teethMinX = x;
            if (x > teethMaxX) teethMaxX = x;
            if (y < teethMinY) teethMinY = y;
            if (y > teethMaxY) teethMaxY = y;
          } else if (
            r > g + 45 &&
            r > b + 20 &&
            lum > 85 &&
            (!skinColor.found || deltaE76(r, g, b, skinColor.r, skinColor.g, skinColor.b) > 28)
          ) {
            tongueCnt++;
            gr += r;
            gg += g;
            gb += b;
            if (y < tongueMinY) tongueMinY = y;
            if (y > tongueMaxY) tongueMaxY = y;
          } else if (lum < 85) {
            cavCnt++;
            cr += r;
            cg += g;
            cb += b;
          }
        }
      }

      const cavH = bestCav.maxY - bestCav.minY + 1;
      const tongueH = tongueCnt > 0 ? tongueMaxY - tongueMinY + 1 : 0;
      const hasBOpenCavity =
        cavCnt >= 12 &&
        cavH >= 7 &&
        (teethCnt >= 8 || (tongueCnt >= Math.max(8, bestCav.area * 0.14) && tongueH >= 5));

      if (hasBOpenCavity) {
        const cw = bestCav.maxX - bestCav.minX + 1;
        const ch = bestCav.maxY - bestCav.minY + 1;
        return {
          occluderKind,
          mouthRealityMode: 'B_open_cavity',
          mouthCapability: 'B_open_cavity',
          mouthCenterUV: { x: xToU(bestCav.cx, w), y: yToV(bestCav.cy, h) },
          mouthBoxUV: {
            cx: xToU(bestCav.cx, w),
            cy: yToV(bestCav.cy, h),
            invW: w / Math.max(6, cw),
            invH: h / Math.max(6, ch),
          },
          upperTeethBoxPx:
            teethCnt >= 6
              ? { minX: teethMinX, minY: teethMinY, maxX: teethMaxX, maxY: teethMaxY }
              : null,
          mouthCavityBoxPx: {
            minX: bestCav.minX,
            minY: bestCav.minY,
            maxX: bestCav.maxX,
            maxY: bestCav.maxY,
          },
          cavityRgba:
            cavCnt > 0
              ? [Math.round(cr / cavCnt), Math.round(cg / cavCnt), Math.round(cb / cavCnt), 255]
              : [42, 18, 24, 255],
          tongueRgba:
            tongueCnt > 0
              ? [Math.round(gr / tongueCnt), Math.round(gg / tongueCnt), Math.round(gb / tongueCnt), 255]
              : [228, 112, 138, 255],
          teethRgba:
            teethCnt > 0
              ? [Math.round(tr / teethCnt), Math.round(tg / teethCnt), Math.round(tb / teethCnt), 255]
              : [250, 250, 252, 255],
        };
      }
      void darkCavComps;
    }
  }

  // Guard 1B / 2C / 5C: Closed line mouth detection
  const lineComps = extractComponentsInBox(
    rgba,
    w,
    h,
    mScanBox,
    (r, g, b, a) => {
      if (a <= alphaGate) return false;
      const lum = rgbLum(r, g, b);
      if (isTransparentLineart) return lum < 150;
      return lum < skinThreshold;
    }
  ).filter(
    (c) =>
      c.minX > mScanBox.minX &&
      c.maxX < mScanBox.maxX &&
      c.maxX - c.minX + 1 >= 3 &&
      Math.abs(c.cx - faceCx) <= fw * 0.25 &&
      c.maxY - c.minY + 1 <= Math.max(8, (chinY - eyeBottomY) * 0.55)
  );

  if (lineComps.length > 0) {
    // Prefer the lowest valid mouth line below mustache/nose
    lineComps.sort((a, b) => b.cy - a.cy || b.area - a.area);
    const mc = lineComps[0];
    const mw = mc.maxX - mc.minX + 1;
    const mh = mc.maxY - mc.minY + 1;

    if (isRigidMechanical) {
      const cap: MouthCapability = mw >= fw * 0.28 ? 'visor_eq_vent' : 'mech_jaw_plate';
      return {
        occluderKind,
        mouthRealityMode: 'A_closed_line',
        mouthCapability: cap,
        mouthCenterUV: { x: xToU(mc.cx, w), y: yToV(mc.cy, h) },
        mouthBoxUV: {
          cx: xToU(mc.cx, w),
          cy: yToV(mc.cy, h),
          invW: w / Math.max(4, mw),
          invH: h / Math.max(3, mh),
        },
        upperTeethBoxPx: null,
        mouthCavityBoxPx: { minX: mc.minX, minY: mc.minY, maxX: mc.maxX, maxY: mc.maxY },
        cavityRgba: [48, 20, 26, 255],
        tongueRgba: [224, 108, 134, 255],
        teethRgba: [250, 250, 252, 255],
      };
    }

    const mode: MouthRealityMode = customMouthsPresent ? 'D_custom_sheet' : 'A_closed_line';
    return {
      occluderKind,
      mouthRealityMode: mode,
      mouthCapability: mode,
      mouthCenterUV: { x: xToU(mc.cx, w), y: yToV(mc.cy, h) },
      mouthBoxUV: {
        cx: xToU(mc.cx, w),
        cy: yToV(mc.cy, h),
        invW: w / Math.max(4, mw),
        invH: h / Math.max(3, mh),
      },
      upperTeethBoxPx: null,
      mouthCavityBoxPx: { minX: mc.minX, minY: mc.minY, maxX: mc.maxX, maxY: mc.maxY },
      cavityRgba: [48, 20, 26, 255],
      tongueRgba: [224, 108, 134, 255],
      teethRgba: [250, 250, 252, 255],
    };
  }

  return {
    occluderKind,
    mouthRealityMode: customMouthsPresent ? 'D_custom_sheet' : 'C_none_or_occluded',
    mouthCapability: customMouthsPresent ? 'D_custom_sheet' : 'C_none_or_occluded',
    mouthCenterUV: fallbackCenter,
    mouthBoxUV: fallbackBox,
    upperTeethBoxPx: null,
    mouthCavityBoxPx: null,
    cavityRgba: [48, 20, 26, 255],
    tongueRgba: [224, 108, 134, 255],
    teethRgba: [250, 250, 252, 255],
  };
}

/**
 * Builds the canonical `FacialArchetypeProfile` from pure RGBA buffers and anatomy.
 * Enforces all A1–A10 archetype rules (`1A–10C`, `FC-08`, `FC-09`, `LM-03`).
 */
export function buildFacialArchetypeProfileRGBA(
  srcRgba: Uint8ClampedArray,
  filledRgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy,
  creatureClass: UniversalCreatureClass,
  opts?: { customMouthsPresent?: boolean; isRobedHumanoid?: boolean; headBoneIdx?: number }
): FacialArchetypeProfile {
  const sMax = Math.max(1, width, height);
  const headBoneIdx = opts?.headBoneIdx ?? defaultHeadBoneIdxForClass(creatureClass);
  const jawBoneIdx = -1;

  const figBox = computeFigureBounds(srcRgba, width, height, 24);
  const rawHeadBox = resolveHeadRoi(filledRgba, width, height, anatomy, creatureClass, figBox);
  const headOpaqueRatio = measureHeadOpaqueRatio(filledRgba, width, height, rawHeadBox);
  const isTransparentLineart = headOpaqueRatio < 0.22;

  const grainSigma = computeGrainSigmaInBox(srcRgba, width, height, rawHeadBox);

  // Guard 9C: When charcoal/textured grainSigma > 6.5, apply sigma=1.2px Gaussian inside head ROI only
  let workRgba = filledRgba;
  let workSrc = srcRgba;
  if (grainSigma > 6.5) {
    const smoothed = smoothHeadRoiGaussianSigma12(filledRgba, width, height, rawHeadBox);
    const copyFilled = new Uint8ClampedArray(filledRgba);
    for (let ly = 0; ly < smoothed.roiH; ly++) {
      const sy = rawHeadBox.minY + ly;
      if (sy < 0 || sy >= height) continue;
      for (let lx = 0; lx < smoothed.roiW; lx++) {
        const sx = rawHeadBox.minX + lx;
        if (sx < 0 || sx >= width) continue;
        const dstO = (sy * width + sx) * 4;
        const srcO = (ly * smoothed.roiW + lx) * 4;
        copyFilled[dstO] = smoothed.buf[srcO];
        copyFilled[dstO + 1] = smoothed.buf[srcO + 1];
        copyFilled[dstO + 2] = smoothed.buf[srcO + 2];
        copyFilled[dstO + 3] = smoothed.buf[srcO + 3];
      }
    }
    workRgba = copyFilled;
    workSrc = copyFilled;
  }

  const anatRobedFlag = (anatomy as { isRobedHumanoid?: boolean }).isRobedHumanoid;
  const isRobedHumanoid =
    opts?.isRobedHumanoid !== undefined
      ? opts.isRobedHumanoid
      : Boolean(anatRobedFlag) ||
        (creatureClass === 'humanoid' &&
          detectRobedHumanoidFromRgba(workRgba, width, height, anatomy, figBox));

  const skinColor = estimateSkinColor(workRgba, width, height, rawHeadBox);
  const { inkRgba, inkWidthPx } = sampleInkPalette(workSrc, width, height, rawHeadBox);

  // Guard 3A & 3B: Check dark visor + LED on rawHeadBox BEFORE hat check so robot antenna isn't mistaken for hat
  const preVisorInfo =
    creatureClass === 'humanoid' && !isTransparentLineart
      ? detectVisorAndLeds(workRgba, width, height, rawHeadBox)
      : { visorBoxUV: null, visorBoxPx: null, leds: [] };
  const hasPreVisorLed = preVisorInfo.visorBoxUV !== null && preVisorInfo.leds.length > 0;

  // Guard 1A: Detect hat/horns above face skin (skip if visor+LED already identifies robot)
  const { hatBox, faceStartY } =
    !hasPreVisorLed && (creatureClass === 'humanoid' || creatureClass === 'biped_tailed')
      ? detectHatAndHornsBox(workRgba, width, height, rawHeadBox, skinColor)
      : { hatBox: null, faceStartY: rawHeadBox.minY };

  // Guard 1C: Inner jaw bottom contour above collar (for visor robots, stop at bottom dark head chassis border below visor)
  let jawBotY =
    !hasPreVisorLed && (creatureClass === 'humanoid' || creatureClass === 'biped_tailed')
      ? detectInnerJawBottomY(workRgba, width, height, rawHeadBox, faceStartY, skinColor)
      : rawHeadBox.maxY;
  if (hasPreVisorLed && preVisorInfo.visorBoxPx) {
    const vBot = preVisorInfo.visorBoxPx.maxY;
    const hw = rawHeadBox.maxX - rawHeadBox.minX + 1;
    for (let y = vBot + 2; y <= rawHeadBox.maxY; y++) {
      let dark = 0;
      let op = 0;
      for (let x = rawHeadBox.minX; x <= rawHeadBox.maxX; x++) {
        const o = (y * width + x) * 4;
        if (workRgba[o + 3] < 120) continue;
        op++;
        if (rgbLum(workRgba[o], workRgba[o + 1], workRgba[o + 2]) < 80) dark++;
      }
      if (op >= hw * 0.5 && dark / op >= 0.72) {
        jawBotY = Math.max(vBot + 4, y - 1);
        break;
      }
    }
  }

  const faceBox: BBoxPx = {
    minX: rawHeadBox.minX,
    minY: faceStartY,
    maxX: rawHeadBox.maxX,
    maxY: Math.max(faceStartY + 10, jawBotY),
  };

  // Guard 3A & 3B: Robot detection (straight-edge polygon OR dark visor + LED)
  const visorInfo = hasPreVisorLed ? preVisorInfo : detectVisorAndLeds(workRgba, width, height, faceBox);
  const contourStats = analyzeHeadContourPolygon(workRgba, width, height, faceBox);
  const hasBoxyContour =
    !isTransparentLineart &&
    contourStats.straightEdgeRatio >= 0.55 &&
    contourStats.sharpCornerCount >= 3;
  const hasVisorWithLed = visorInfo.visorBoxUV !== null && visorInfo.leds.length > 0;
  const isRigidMechanical =
    creatureClass === 'humanoid' && (hasVisorWithLed || (hasBoxyContour && !hatBox));

  const rigidityMode: HeadRigidityMode = isRigidMechanical
    ? 'rigid_plate'
    : creatureClass === 'avian_winged' || creatureClass === 'quadruped'
      ? 'semi_rigid'
      : 'elastic';
  const cranialRigidity = rigidityMode === 'rigid_plate' ? 1.0 : rigidityMode === 'semi_rigid' ? 0.52 : 0.0;

  // Guard 4A / A5: Anterior beak/snout detection
  const beakInfo = detectBeakOrSnout(workRgba, width, height, rawHeadBox, creatureClass);
  const faceW = Math.max(8, faceBox.maxX - faceBox.minX + 1);
  const faceH = Math.max(8, faceBox.maxY - faceBox.minY + 1);
  const faceArea = faceW * faceH;
  const faceCx = (faceBox.minX + faceBox.maxX) * 0.5;

  // Guard 7A: Glasses & Scarf detection
  const eyewear = !isRigidMechanical && !isTransparentLineart && creatureClass === 'humanoid'
    ? detectGlassesAndEyes(workRgba, width, height, faceBox, rawHeadBox, faceCx)
    : { eyewearType: 'none' as const, glassesBox: null, innerL: null, innerR: null };

  const scarfInfo =
    creatureClass === 'humanoid' && !isRigidMechanical && !isTransparentLineart
      ? detectScarfOccluder(workRgba, width, height, rawHeadBox, jawBotY, skinColor)
      : { hasScarf: false, coversMouth: false };

  // Eye detection across archetypes
  const eyes: EyeLandmarkSpec[] = [];
  let eyeCapability: EyeCapability = 'none';
  let hasBangs = false;

  if (isRigidMechanical && visorInfo.leds.length > 0) {
    eyeCapability = 'led_visor';
    visorInfo.leds.forEach((led, idx) => {
      const rx = Math.max(2, (led.maxX - led.minX + 1) * 0.5);
      const ry = Math.max(2, (led.maxY - led.minY + 1) * 0.5);
      const placement: EyeLandmarkSpec['placement'] =
        visorInfo.leds.length === 1
          ? 'central'
          : led.cx < (visorInfo.visorBoxPx!.minX + visorInfo.visorBoxPx!.maxX) * 0.5
            ? 'frontal'
            : 'frontal';
      eyes.push({
        id: idx,
        centerUV: { x: xToU(led.cx, width), y: yToV(led.cy, height) },
        radiusIso: Math.max(rx, ry) / sMax,
        ring8UV: makeRing8UV(led.cx, led.cy, rx, ry, width, height),
        blinkAxisRad: 0,
        placement,
        visualKind: 'led_visor',
        maxGazeShiftUV: { du: (rx * 0.25) / width, dv: (ry * 0.2) / height },
        hasExistingBrow: false,
        hasExistingLidCrease: false,
      });
    });
  } else if (eyewear.eyewearType === 'sunglasses') {
    eyeCapability = 'none';
  } else if (eyewear.eyewearType === 'clear_glasses' && eyewear.innerL && eyewear.innerR) {
    eyeCapability = 'glasses_clear';
    const pockets = [eyewear.innerL, eyewear.innerR];
    pockets.forEach((pkt, idx) => {
      const darkDots = extractComponentsInBox(
        workRgba,
        width,
        height,
        pkt,
        (r, g, b, a) => a >= 140 && rgbLum(r, g, b) < 115
      ).sort((a, b) => b.area - a.area);
      const dot = darkDots[0];
      const cx = dot ? dot.cx : (pkt.minX + pkt.maxX) * 0.5;
      const cy = dot ? dot.cy : (pkt.minY + pkt.maxY) * 0.5;
      const rx = Math.max(2, (pkt.maxX - pkt.minX + 1) * 0.42);
      const ry = Math.max(2, (pkt.maxY - pkt.minY + 1) * 0.42);
      eyes.push({
        id: idx,
        centerUV: { x: xToU(cx, width), y: yToV(cy, height) },
        radiusIso: Math.max(rx, ry) / sMax,
        ring8UV: makeRing8UV(cx, cy, rx, ry, width, height),
        blinkAxisRad: 0,
        placement: 'frontal',
        visualKind: 'organic_sclera',
        maxGazeShiftUV: { du: Math.min(0.014, (rx * 0.35) / width), dv: Math.min(0.01, (ry * 0.25) / height) },
        hasExistingBrow: false,
        hasExistingLidCrease: false,
      });
    });
  } else if (creatureClass === 'avian_winged' || creatureClass === 'quadruped') {
    // Guard 4A & A5: Lateral/asymmetric eye scan inside craniumBox
    const cBox = beakInfo.craniumBox;
    const eyeScanBox: BBoxPx = {
      minX: cBox.minX + 2,
      minY: cBox.minY + Math.floor((cBox.maxY - cBox.minY) * 0.14),
      maxX: cBox.maxX - 2,
      maxY: cBox.minY + Math.ceil((cBox.maxY - cBox.minY) * 0.78),
    };
    const darkDots = extractComponentsInBox(
      workRgba,
      width,
      height,
      eyeScanBox,
      (r, g, b, a) => a >= 140 && rgbLum(r, g, b) < 95
    ).filter(
      (c) =>
        !c.touchesBorder &&
        c.area >= 3 &&
        c.area <= faceArea * 0.12 &&
        Math.max(c.maxX - c.minX + 1, c.maxY - c.minY + 1) <= faceW * 0.32
    );

    if (darkDots.length > 0) {
      darkDots.sort((a, b) => b.area - a.area);
      const primary = darkDots[0];
      const rx = Math.max(2.5, (primary.maxX - primary.minX + 1) * 0.65);
      const ry = Math.max(2.5, (primary.maxY - primary.minY + 1) * 0.65);
      const lateralPlacement: EyeLandmarkSpec['placement'] =
        beakInfo.facingDir > 0 ? 'lateral_right' : 'lateral_left';
      eyeCapability = 'standard_pair';
      eyes.push({
        id: 0,
        centerUV: { x: xToU(primary.cx, width), y: yToV(primary.cy, height) },
        radiusIso: Math.max(rx, ry) / sMax,
        ring8UV: makeRing8UV(primary.cx, primary.cy, rx, ry, width, height),
        blinkAxisRad: 0,
        placement: lateralPlacement,
        visualKind: 'organic_sclera',
        maxGazeShiftUV: { du: Math.min(0.012, (rx * 0.3) / width), dv: Math.min(0.01, (ry * 0.25) / height) },
        hasExistingBrow: false,
        hasExistingLidCrease: false,
      });
    }
  } else {
    // Humanoid / biped_tailed / amorphous_vehicle / cyclops / anime / stick figure
    const scanY0 = faceBox.minY + Math.floor(faceH * 0.08);
    const scanY1 = faceBox.minY + Math.ceil(faceH * 0.78);
    const eyeScanBox: BBoxPx = {
      minX: faceBox.minX + 2,
      minY: scanY0,
      maxX: faceBox.maxX - 2,
      maxY: Math.max(scanY0 + 6, scanY1),
    };
    const alphaMinEye = isTransparentLineart || width <= 200 ? 36 : 120;
    const maxEyeArea = Math.max(48, Math.round(faceArea * 0.18)); // Guard 2B: 0.18 * headArea

    // 1) Look for large multi-tone anime eyes (bright sclera > 220 with dark pupil/iris inside)
    const scleraComps = !isTransparentLineart
      ? extractComponentsInBox(
          workRgba,
          width,
          height,
          eyeScanBox,
          (r, g, b, a) =>
            a >= 140 &&
            rgbLum(r, g, b) > 224 &&
            rgbSat(r, g, b) < 35 &&
            (!skinColor.found || deltaE76(r, g, b, skinColor.r, skinColor.g, skinColor.b) > 10)
        ).filter(
          (c) =>
            c.minX > eyeScanBox.minX &&
            c.maxX < eyeScanBox.maxX &&
            c.area >= 18 &&
            c.area <= maxEyeArea
        )
      : [];

    // 2) Dark pupil/dot components
    const darkComps = extractComponentsInBox(
      workRgba,
      width,
      height,
      eyeScanBox,
      (r, g, b, a) => a >= alphaMinEye && rgbLum(r, g, b) < (isTransparentLineart ? 145 : 115)
    ).filter(
      (c) =>
        c.minX > eyeScanBox.minX &&
        c.maxX < eyeScanBox.maxX &&
        c.minY > eyeScanBox.minY &&
        c.area >= (width <= 200 || isTransparentLineart ? 2 : 3) &&
        c.area <= maxEyeArea &&
        c.maxX - c.minX + 1 <= faceW * 0.48 &&
        c.maxY - c.minY + 1 <= faceH * 0.48
    );

    // Guard 6A: Check for central Cyclops eye (4*pi*A/P^2 > 0.42 straddling faceCx)
    const checkCyclops = (): Component2D | null => {
      for (const c of [...scleraComps, ...darkComps]) {
        const cw = c.maxX - c.minX + 1;
        const ch = c.maxY - c.minY + 1;
        if (
          c.minX <= faceCx &&
          c.maxX >= faceCx &&
          Math.abs(c.cx - faceCx) <= faceW * 0.12 &&
          c.area >= 14 &&
          ch >= 5 &&
          cw / Math.max(1, ch) <= 2.2
        ) {
          const circularity = (4 * Math.PI * c.area) / (c.perimeter * c.perimeter);
          if (circularity > 0.42) {
            return c;
          }
        }
      }
      return null;
    };

    const cyclopsCand = checkCyclops();
    // Pair bilateral eye candidates (preferring dark pupils, falling back to sclera pair when bangs overlap iris/outline)
    const pairSearch = (cands: Component2D[]): { l: Component2D | null; r: Component2D | null } => {
      const lc = cands.filter((c) => c.cx < faceCx - Math.max(2, faceW * 0.04));
      const rc = cands.filter((c) => c.cx > faceCx + Math.max(2, faceW * 0.04));
      let bL: Component2D | null = null;
      let bR: Component2D | null = null;
      let bScore = Infinity;
      for (const l of lc) {
        for (const r of rc) {
          const sepU = (r.cx - l.cx) / width;
          const dyV = Math.abs(l.cy - r.cy) / height;
          if (sepU < 0.032 || dyV > 0.065) continue;
          const symErr = Math.abs((l.cx + r.cx) * 0.5 - faceCx) / faceW;
          if (symErr > 0.22) continue;
          const ratio = Math.max(l.area, r.area) / Math.max(1, Math.min(l.area, r.area));
          if (ratio > 4.5) continue;
          const relY = (0.5 * (l.cy + r.cy) - faceBox.minY) / faceH;
          if (relY > 0.72) continue;
          const score = dyV * 6 + symErr * 2 + Math.abs(relY - 0.36) * 2 - Math.min(l.area, r.area) * 0.002;
          if (score < bScore) {
            bScore = score;
            bL = l;
            bR = r;
          }
        }
      }
      return { l: bL, r: bR };
    };

    let { l: bestL, r: bestR } = pairSearch(darkComps);
    if ((!bestL || !bestR) && scleraComps.length >= 2) {
      const sp = pairSearch(scleraComps);
      if (sp.l && sp.r) {
        bestL = sp.l;
        bestR = sp.r;
      }
    }

    if (cyclopsCand && (!bestL || !bestR)) {
      // Guard 6A: Cyclops -> eyeCount === 1, forbid 2-eye fallback
      eyeCapability = 'cyclops';
      const rx = Math.max(3, (cyclopsCand.maxX - cyclopsCand.minX + 1) * 0.55);
      const ry = Math.max(3, (cyclopsCand.maxY - cyclopsCand.minY + 1) * 0.55);
      eyes.push({
        id: 0,
        centerUV: { x: xToU(cyclopsCand.cx, width), y: yToV(cyclopsCand.cy, height) },
        radiusIso: Math.max(rx, ry) / sMax,
        ring8UV: makeRing8UV(cyclopsCand.cx, cyclopsCand.cy, rx, ry, width, height),
        blinkAxisRad: 0,
        placement: 'central',
        visualKind: isTransparentLineart ? 'dot_ink' : 'organic_sclera',
        maxGazeShiftUV: { du: Math.min(0.015, (rx * 0.32) / width), dv: Math.min(0.012, (ry * 0.25) / height) },
        hasExistingBrow: false,
        hasExistingLidCrease: false,
      });
    } else if (bestL && bestR) {
      // Check if multi-eye (>= 3 distinct eye-like dots/circles in eye band)
      const validPairs = darkComps.filter(
        (c) =>
          Math.abs(c.cy - (bestL!.cy + bestR!.cy) * 0.5) <= faceH * 0.24 &&
          c.area >= Math.max(3, Math.min(bestL!.area, bestR!.area) * 0.35) &&
          c.maxX - c.minX + 1 <= faceW * 0.35
      );
      const multiEyeCands =
        validPairs.length >= 3 &&
        validPairs.every((c) => c.maxY - c.minY + 1 <= faceH * 0.32 && c.maxX - c.minX + 1 <= faceW * 0.28)
          ? validPairs
          : null;

      // Check if anime multi-tone (large sclera or colored iris + catchlight near bestL / bestR)
      const nearScleraL = scleraComps.find(
        (s) => bestL!.cx >= s.minX - 4 && bestL!.cx <= s.maxX + 4 && bestL!.cy >= s.minY - 4 && bestL!.cy <= s.maxY + 4
      );
      const nearScleraR = scleraComps.find(
        (s) => bestR!.cx >= s.minX - 4 && bestR!.cx <= s.maxX + 4 && bestR!.cy >= s.minY - 4 && bestR!.cy <= s.maxY + 4
      );
      const isAnimeEyes = Boolean(
        nearScleraL &&
          nearScleraR &&
          (nearScleraL.area >= faceArea * 0.035 ||
            nearScleraL.maxY - nearScleraL.minY + 1 >= faceH * 0.16)
      );

      if (isTransparentLineart) {
        eyeCapability = 'dot_ink';
      } else if (isAnimeEyes) {
        eyeCapability = 'anime_multitone';
      } else if (multiEyeCands && multiEyeCands.length >= 3 && scleraComps.length >= 3) {
        eyeCapability = 'multi_eye';
      } else {
        eyeCapability = 'standard_pair';
      }

      const selectedComps =
        eyeCapability === 'multi_eye' && multiEyeCands
          ? multiEyeCands
          : [nearScleraL ?? bestL, nearScleraR ?? bestR];

      const blinkAxisRad =
        selectedComps.length >= 2
          ? Math.atan2(selectedComps[1].cy - selectedComps[0].cy, selectedComps[1].cx - selectedComps[0].cx)
          : 0;

      selectedComps.forEach((ec, idx) => {
        const rx = Math.max(2, (ec.maxX - ec.minX + 1) * 0.55);
        const ry = Math.max(2, (ec.maxY - ec.minY + 1) * 0.55);
        eyes.push({
          id: idx,
          centerUV: { x: xToU(ec.cx, width), y: yToV(ec.cy, height) },
          radiusIso: Math.max(rx, ry) / sMax,
          ring8UV: makeRing8UV(ec.cx, ec.cy, rx, ry, width, height),
          blinkAxisRad,
          placement: 'frontal',
          visualKind:
            eyeCapability === 'dot_ink'
              ? 'dot_ink'
              : eyeCapability === 'anime_multitone'
                ? 'anime_multitone'
                : 'organic_sclera',
          maxGazeShiftUV: {
            du: Math.min(0.015, (rx * 0.35) / width),
            dv: Math.min(0.012, (ry * 0.25) / height),
          },
          hasExistingBrow: false,
          hasExistingLidCrease: false,
        });
      });

      const eyeMidY = 0.5 * (selectedComps[0].cy + selectedComps[1].cy);
      const bangsInfo = !isTransparentLineart
        ? detectBangsAndBrows(workRgba, width, height, faceBox, eyeMidY, skinColor)
        : { bangsPolygonUV: null, browOverlayLoopsUV: [] };
      hasBangs = bangsInfo.bangsPolygonUV !== null;
      if (hasBangs && !isAnimeEyes && eyes.length === 2) {
        // Check if catchlights / bangs indicate anime stylized
        const lEyeR = Math.max(
          selectedComps[0].maxY - selectedComps[0].minY + 1,
          selectedComps[1].maxY - selectedComps[1].minY + 1
        );
        if (lEyeR >= faceH * 0.16) {
          eyeCapability = 'anime_multitone';
          eyes.forEach((e) => {
            e.visualKind = 'anime_multitone';
          });
        }
      }
    }
  }

  // Mouth detection (respecting Guard 1B mustache, Guard 2C delicate cel slit, Guard 4B/A5 hinges, Guard 8A/8B open cavity, Guard 9A/7A scarf)
  const eyeBottomY =
    isRigidMechanical && visorInfo.visorBoxPx
      ? visorInfo.visorBoxPx.maxY + 1
      : eyes.length > 0
        ? Math.max(...eyes.map((e) => Math.round(e.centerUV.y * height + e.radiusIso * sMax * 0.95)))
        : Math.round(faceBox.minY + faceH * 0.44);

  let mouthInfo: ReturnType<typeof detectMustacheAndMouth>;
  if (creatureClass === 'avian_winged') {
    const pivot = beakInfo.hingePivotUV ?? { x: xToU(faceCx, width), y: yToV(faceBox.minY + faceH * 0.55, height) };
    mouthInfo = {
      occluderKind: 'none',
      mouthRealityMode: 'C_none_or_occluded',
      mouthCapability: 'beak_hinge',
      mouthCenterUV: pivot,
      mouthBoxUV: { cx: pivot.x, cy: pivot.y, invW: 12, invH: 18 },
      upperTeethBoxPx: null,
      mouthCavityBoxPx: null,
      cavityRgba: [48, 20, 26, 255],
      tongueRgba: [224, 108, 134, 255],
      teethRgba: [250, 250, 252, 255],
    };
  } else if (creatureClass === 'quadruped') {
    const pivot = beakInfo.hingePivotUV ?? { x: xToU(faceCx, width), y: yToV(faceBox.minY + faceH * 0.62, height) };
    mouthInfo = {
      occluderKind: 'none',
      mouthRealityMode: 'C_none_or_occluded',
      mouthCapability: 'muzzle_jaw_hinge',
      mouthCenterUV: pivot,
      mouthBoxUV: { cx: pivot.x, cy: pivot.y, invW: 12, invH: 18 },
      upperTeethBoxPx: null,
      mouthCavityBoxPx: null,
      cavityRgba: [48, 20, 26, 255],
      tongueRgba: [224, 108, 134, 255],
      teethRgba: [250, 250, 252, 255],
    };
  } else if (scarfInfo.coversMouth) {
    mouthInfo = {
      occluderKind: 'scarf',
      mouthRealityMode: 'C_none_or_occluded',
      mouthCapability: 'C_none_or_occluded',
      mouthCenterUV: { x: xToU(faceCx, width), y: yToV(jawBotY - faceH * 0.14, height) },
      mouthBoxUV: { cx: xToU(faceCx, width), cy: yToV(jawBotY - faceH * 0.14, height), invW: 12, invH: 20 },
      upperTeethBoxPx: null,
      mouthCavityBoxPx: null,
      cavityRgba: [48, 20, 26, 255],
      tongueRgba: [224, 108, 134, 255],
      teethRgba: [250, 250, 252, 255],
    };
  } else {
    mouthInfo = detectMustacheAndMouth(
      workRgba,
      width,
      height,
      faceBox,
      eyeBottomY,
      jawBotY,
      isTransparentLineart,
      isRigidMechanical,
      skinColor,
      Boolean(opts?.customMouthsPresent)
    );
    if (scarfInfo.hasScarf && mouthInfo.occluderKind === 'none') {
      mouthInfo.occluderKind = 'scarf';
    }
    // Guard 2C: Anime micro-mouth -> delicate_cel_slit
    if (
      eyeCapability === 'anime_multitone' &&
      mouthInfo.mouthRealityMode === 'A_closed_line' &&
      mouthInfo.mouthCavityBoxPx
    ) {
      const mH = mouthInfo.mouthCavityBoxPx.maxY - mouthInfo.mouthCavityBoxPx.minY + 1;
      const eyeH = eyes.length > 0 ? eyes[0].radiusIso * sMax * 2 : faceH * 0.25;
      if (mH <= eyeH * 0.42) {
        mouthInfo.mouthCapability = 'delicate_cel_slit';
      }
    }
  }

  // Guard 10B / 10C & FC-08: Strict capability & hasExplicitFace
  const hasExplicitFace =
    eyeCapability !== 'none' || mouthInfo.mouthCapability !== 'C_none_or_occluded';

  const capability: FacialCapability = {
    eyeCapability,
    mouthCapability: mouthInfo.mouthCapability,
    hasExplicitFace,
    eyeCount: eyes.length,
    allowSyntheticEyes: false,
    allowSyntheticMouth: false,
  };

  let archetypeTag: FacialArchetypeProfile['archetypeTag'];
  if (isRigidMechanical) {
    archetypeTag = 'robot_visor';
  } else if (isTransparentLineart) {
    archetypeTag = 'transparent_lineart';
  } else if (creatureClass === 'avian_winged') {
    archetypeTag = 'avian_beaked';
  } else if (creatureClass === 'quadruped') {
    archetypeTag = 'quadruped_snout';
  } else if (eyeCapability === 'cyclops') {
    archetypeTag = 'cyclops_single';
  } else if (eyeCapability === 'multi_eye') {
    archetypeTag = 'multi_eye';
  } else if (eyeCapability === 'anime_multitone' || hasBangs) {
    archetypeTag = 'anime_stylized';
  } else if (!hasExplicitFace) {
    archetypeTag = creatureClass === 'amorphous_vehicle' ? 'faceless_vehicle' : 'faceless_organic';
  } else {
    archetypeTag = 'humanoid_cel';
  }

  const eyeLSpec = eyes[0];
  const eyeRSpec = eyes[1] ?? eyes[0];
  const browLeftUV = eyeLSpec
    ? new Float32Array([
        clamp01(eyeLSpec.centerUV.x - eyeLSpec.radiusIso * 1.1),
        clamp01(eyeLSpec.centerUV.y - eyeLSpec.radiusIso * 1.45),
        eyeLSpec.centerUV.x,
        clamp01(eyeLSpec.centerUV.y - eyeLSpec.radiusIso * 1.65),
        clamp01(eyeLSpec.centerUV.x + eyeLSpec.radiusIso * 1.1),
        clamp01(eyeLSpec.centerUV.y - eyeLSpec.radiusIso * 1.45),
      ])
    : new Float32Array([
        clamp01(xToU(faceCx, width) - 0.08),
        clamp01(yToV(faceBox.minY + faceH * 0.25, height)),
        clamp01(xToU(faceCx, width) - 0.05),
        clamp01(yToV(faceBox.minY + faceH * 0.23, height)),
        clamp01(xToU(faceCx, width) - 0.02),
        clamp01(yToV(faceBox.minY + faceH * 0.25, height)),
      ]);

  const browRightUV = eyeRSpec
    ? new Float32Array([
        clamp01(eyeRSpec.centerUV.x - eyeRSpec.radiusIso * 1.1),
        clamp01(eyeRSpec.centerUV.y - eyeRSpec.radiusIso * 1.45),
        eyeRSpec.centerUV.x,
        clamp01(eyeRSpec.centerUV.y - eyeRSpec.radiusIso * 1.65),
        clamp01(eyeRSpec.centerUV.x + eyeRSpec.radiusIso * 1.1),
        clamp01(eyeRSpec.centerUV.y - eyeRSpec.radiusIso * 1.45),
      ])
    : new Float32Array([
        clamp01(xToU(faceCx, width) + 0.02),
        clamp01(yToV(faceBox.minY + faceH * 0.25, height)),
        clamp01(xToU(faceCx, width) + 0.05),
        clamp01(yToV(faceBox.minY + faceH * 0.23, height)),
        clamp01(xToU(faceCx, width) + 0.08),
        clamp01(yToV(faceBox.minY + faceH * 0.25, height)),
      ]);

  const backFill: [number, number, number, number] = isTransparentLineart
    ? [0, 0, 0, 0]
    : [skinColor.r, skinColor.g, skinColor.b, 255];

  return {
    archetypeTag,
    rigidityMode,
    cranialRigidity,
    isRigidMechanical,
    isTransparentLineart,
    isRobedHumanoid,
    capability,
    eyes,
    browLeftUV,
    browRightUV,
    mouthRealityMode: mouthInfo.mouthRealityMode,
    mouthCenterUV: mouthInfo.mouthCenterUV,
    mouthBoxUV: mouthInfo.mouthBoxUV,
    visorBoxUV: visorInfo.visorBoxUV,
    eyewearType: eyewear.eyewearType,
    occluderKind: mouthInfo.occluderKind,
    headBoneIdx,
    jawBoneIdx,
    headOpaqueRatio,
    grainSigma,
    stylePalette: {
      inkRgba,
      cavityRgba: mouthInfo.cavityRgba,
      tongueRgba: mouthInfo.tongueRgba,
      teethRgba: mouthInfo.teethRgba,
      backHeadFillRgba: backFill,
      inkWidthPx,
    },
  };
}

function boxToRectLoopUV(box: BBoxPx, w: number, h: number): Float32Array {
  const u0 = xToU(box.minX, w);
  const v0 = yToV(box.minY, h);
  const u1 = xToU(box.maxX, w);
  const v1 = yToV(box.maxY, h);
  return new Float32Array([u0, v0, u1, v0, u1, v1, u0, v1]);
}

/**
 * Generates Stage 1 CDT PSLG loops, lip-slit pairs, upper-teeth exclusion box,
 * rigid accessory masks (role = 4), bangs/brow overlays (role = 6, 7), and hinge pivots.
 */
export function planFaceTopologyForStage1(
  srcRgba: Uint8ClampedArray,
  width: number,
  height: number,
  profile: FacialArchetypeProfile,
  anatomy: DrawingAnatomy
): FaceTopologyPlan {
  const creatureClass: UniversalCreatureClass =
    profile.archetypeTag === 'avian_beaked'
      ? 'avian_winged'
      : profile.archetypeTag === 'quadruped_snout'
        ? 'quadruped'
        : profile.archetypeTag === 'faceless_vehicle'
          ? 'amorphous_vehicle'
          : 'humanoid';

  const figBox = computeFigureBounds(srcRgba, width, height, 24);
  const rawHeadBox = resolveHeadRoi(srcRgba, width, height, anatomy, creatureClass, figBox);
  const skinColor = estimateSkinColor(srcRgba, width, height, rawHeadBox);

  const { hatBox, hornsBox, faceStartY } =
    !profile.isRigidMechanical && creatureClass === 'humanoid'
      ? detectHatAndHornsBox(srcRgba, width, height, rawHeadBox, skinColor)
      : { hatBox: null, hornsBox: null, faceStartY: rawHeadBox.minY };

  const jawBotY =
    !profile.isRigidMechanical && creatureClass === 'humanoid'
      ? detectInnerJawBottomY(srcRgba, width, height, rawHeadBox, faceStartY, skinColor)
      : rawHeadBox.maxY;

  const faceBox: BBoxPx = {
    minX: rawHeadBox.minX,
    minY: faceStartY,
    maxX: rawHeadBox.maxX,
    maxY: Math.max(faceStartY + 10, jawBotY),
  };
  const faceCx = (faceBox.minX + faceBox.maxX) * 0.5;

  const headBoundsUV = {
    minU: xToU(rawHeadBox.minX, width),
    minV: yToV(rawHeadBox.minY, height),
    maxU: xToU(rawHeadBox.maxX, width),
    maxV: yToV(rawHeadBox.maxY, height),
    centerU: xToU((rawHeadBox.minX + rawHeadBox.maxX) * 0.5, width),
    centerV: yToV((rawHeadBox.minY + rawHeadBox.maxY) * 0.5, height),
  };

  const pslgLoops: FacePslgLoop[] = [];
  const rigidAccessoryBoxesUV: FaceTopologyPlan['rigidAccessoryBoxesUV'] = [];

  // Guard 1A: Hat & horns -> role = 4 (RIGID_ACCESSORY)
  if (hatBox) {
    rigidAccessoryBoxesUV.push({
      minU: xToU(hatBox.minX, width),
      minV: yToV(hatBox.minY, height),
      maxU: xToU(hatBox.maxX, width),
      maxV: yToV(hatBox.maxY, height),
      kind: 'hat',
    });
    pslgLoops.push({
      role: 4,
      closed: true,
      pointsUV: boxToRectLoopUV(hatBox, width, height),
      isRigid: true,
    });
  }
  if (hornsBox) {
    rigidAccessoryBoxesUV.push({
      minU: xToU(hornsBox.minX, width),
      minV: yToV(hornsBox.minY, height),
      maxU: xToU(hornsBox.maxX, width),
      maxV: yToV(hornsBox.maxY, height),
      kind: 'horns',
    });
    pslgLoops.push({
      role: 4,
      closed: true,
      pointsUV: boxToRectLoopUV(hornsBox, width, height),
      isRigid: true,
    });
  }

  // Guard 7A: Glasses frame -> role = 4 (RIGID_ACCESSORY)
  if (profile.eyewearType !== 'none') {
    const ew = detectGlassesAndEyes(srcRgba, width, height, faceBox, rawHeadBox, faceCx);
    if (ew.glassesBox) {
      rigidAccessoryBoxesUV.push({
        minU: xToU(ew.glassesBox.minX, width),
        minV: yToV(ew.glassesBox.minY, height),
        maxU: xToU(ew.glassesBox.maxX, width),
        maxV: yToV(ew.glassesBox.maxY, height),
        kind: 'glasses',
      });
      pslgLoops.push({
        role: 4,
        closed: true,
        pointsUV: boxToRectLoopUV(ew.glassesBox, width, height),
        isRigid: true,
      });
    }
  }

  // Eye socket PSLG loops (role = 1 EYE_SOCKET_L / role = 2 EYE_SOCKET_R)
  for (const eye of profile.eyes) {
    const role: FacePartRole = eye.id % 2 === 0 ? 1 : 2;
    pslgLoops.push({
      role,
      closed: true,
      pointsUV: new Float32Array(eye.ring8UV),
    });
  }

  // Guard 2A: Bangs (role = 6) & isolated brows (role = 7)
  let bangsPolygonUV: Float32Array | null = null;
  let browOverlayLoopsUV: Float32Array[] = [];
  if (
    !profile.isTransparentLineart &&
    !profile.isRigidMechanical &&
    profile.eyes.length > 0 &&
    creatureClass === 'humanoid'
  ) {
    const eyeMidY =
      profile.eyes.reduce((acc, e) => acc + e.centerUV.y * height, 0) / profile.eyes.length;
    const bb = detectBangsAndBrows(srcRgba, width, height, faceBox, eyeMidY, skinColor);
    bangsPolygonUV = bb.bangsPolygonUV;
    browOverlayLoopsUV = bb.browOverlayLoopsUV;
    if (bangsPolygonUV) {
      pslgLoops.push({ role: 6, closed: true, pointsUV: bangsPolygonUV });
    }
    for (const brow of browOverlayLoopsUV) {
      pslgLoops.push({ role: 7, closed: false, pointsUV: brow });
    }
  }

  // Mouth / Beak / Muzzle PSLG & Gamma_split lip slit pairs
  const lipSlitPairsUV: FaceTopologyPlan['lipSlitPairsUV'] = [];
  let upperTeethBoxUV: FaceTopologyPlan['upperTeethBoxUV'] = null;
  let hingePivotUV: FaceTopologyPlan['hingePivotUV'] = null;
  let unclampedLowerJawRim = false;

  if (
    profile.capability.mouthCapability === 'beak_hinge' ||
    profile.capability.mouthCapability === 'muzzle_jaw_hinge'
  ) {
    const beak = detectBeakOrSnout(srcRgba, width, height, rawHeadBox, creatureClass);
    hingePivotUV = beak.hingePivotUV;
    unclampedLowerJawRim = true;
    if (hingePivotUV) {
      const tipX = beak.facingDir > 0 ? rawHeadBox.maxX : rawHeadBox.minX;
      const tipU = xToU(tipX, width);
      const steps = 4;
      const pts: number[] = [];
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const u = hingePivotUV.x + (tipU - hingePivotUV.x) * t;
        const v = hingePivotUV.y + Math.sin(t * Math.PI) * (4 / Math.max(1, height));
        lipSlitPairsUV.push({ upper: { x: u, y: v }, lower: { x: u, y: v } });
        pts.push(u, v);
      }
      pslgLoops.push({ role: 3, closed: false, pointsUV: new Float32Array(pts) });
    }
  } else if (profile.mouthRealityMode === 'B_open_cavity') {
    const eyeBotY =
      profile.eyes.length > 0
        ? Math.max(...profile.eyes.map((e) => Math.round(e.centerUV.y * height + e.radiusIso * Math.max(width, height) * 0.95)))
        : Math.round(faceBox.minY + (faceBox.maxY - faceBox.minY) * 0.44);
    const mInfo = detectMustacheAndMouth(
      srcRgba,
      width,
      height,
      faceBox,
      eyeBotY,
      jawBotY,
      profile.isTransparentLineart,
      profile.isRigidMechanical,
      skinColor,
      false
    );
    if (mInfo.upperTeethBoxPx) {
      upperTeethBoxUV = {
        minU: xToU(mInfo.upperTeethBoxPx.minX, width),
        minV: yToV(mInfo.upperTeethBoxPx.minY, height),
        maxU: xToU(mInfo.upperTeethBoxPx.maxX, width),
        maxV: yToV(mInfo.upperTeethBoxPx.maxY, height),
      };
    }
    const cav = mInfo.mouthCavityBoxPx;
    if (cav) {
      pslgLoops.push({ role: 3, closed: true, pointsUV: boxToRectLoopUV(cav, width, height) });
      // Guard 8B: Gamma_split strictly BELOW upperTeethBoxUV.maxV (0 tooth splits!)
      const splitY = mInfo.upperTeethBoxPx
        ? Math.min(cav.maxY - 1, mInfo.upperTeethBoxPx.maxY + 1)
        : Math.round((cav.minY + cav.maxY) * 0.5);
      const splitV = yToV(splitY, height);
      const u0 = xToU(cav.minX + 1, width);
      const u1 = xToU(cav.maxX - 1, width);
      for (let s = 0; s <= 4; s++) {
        const u = u0 + ((u1 - u0) * s) / 4;
        lipSlitPairsUV.push({ upper: { x: u, y: splitV }, lower: { x: u, y: splitV } });
      }
    }
  } else if (
    profile.mouthRealityMode === 'A_closed_line' ||
    profile.mouthRealityMode === 'D_custom_sheet'
  ) {
    const halfW = 0.5 / Math.max(1e-4, profile.mouthBoxUV.invW);
    const u0 = clamp01(profile.mouthCenterUV.x - halfW);
    const u1 = clamp01(profile.mouthCenterUV.x + halfW);
    const v = profile.mouthCenterUV.y;
    const pts: number[] = [];
    for (let s = 0; s <= 4; s++) {
      const u = u0 + ((u1 - u0) * s) / 4;
      lipSlitPairsUV.push({ upper: { x: u, y: v }, lower: { x: u, y: v } });
      pts.push(u, v);
    }
    pslgLoops.push({ role: 3, closed: false, pointsUV: new Float32Array(pts) });
  }

  return {
    isTransparentLineart: profile.isTransparentLineart,
    headBoundsUV,
    pslgLoops,
    lipSlitPairsUV,
    upperTeethBoxUV,
    rigidAccessoryBoxesUV,
    bangsPolygonUV,
    browOverlayLoopsUV,
    hingePivotUV,
    unclampedLowerJawRim,
  };
}

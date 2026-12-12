/**
 * INKTROPE V3/V4 Full-Resolution Multi-Bone Directional & Texture-Preserving Socket Inpainting Engine
 * ---------------------------------------------------------------------------------------------------
 * Zero-blockiness, pattern-preserving socket backing behind shoulder (`2, 3 -> chest bone 1`),
 * hip/crotch (`4, 5 -> pelvis bone 0`), and collar/neck (`0 -> neck bone 12 / chest bone 1`)
 * articulation seams. Emits cropped multi-bone `subPatches`, a packed 4px-guttered (`2px` clamp
 * extrusion + `2px` transparent isolation) `SocketMiniAtlas`, and a zero-overhead lazy getter for
 * `socketOnlyRgba` so 0 bytes of full-canvas RGBA are allocated in production!
 */

export type SocketBoneRole = 'pelvis' | 'chest' | 'neck';

export interface SocketTopologyConfig {
  orientation: 'vertical' | 'horizontal';
  torsoRegionId: number;
  headRegionId: number | null;
  upperLimbRegions: number[];
  lowerLimbRegions: number[];
  pelvisBoneIdx: number;
  chestBoneIdx: number;
  neckBoneIdx: number | null;
}

const DEFAULT_HUMANOID_SOCKET_CONFIG: SocketTopologyConfig = {
  orientation: 'vertical',
  torsoRegionId: 1,
  headRegionId: 0,
  upperLimbRegions: [2, 3],
  lowerLimbRegions: [4, 5],
  pelvisBoneIdx: 0,
  chestBoneIdx: 1,
  neckBoneIdx: 12,
};

export interface SocketMiniAtlas {
  /** Packed RGBA8 strip texture with extruded 2px border + 2px transparent gutter (`4px` total) */
  atlasRgba: Uint8ClampedArray;
  atlasW: number;
  atlasH: number;
  gutterPx: number;
}

export interface SocketSubPatch {
  role: SocketBoneRole;
  /** Canonical anatomical parent bone index (0: pelvis, 1: chest, 12: neck) */
  boneIndex: number;
  /** Tight cropped source rectangle in [0..srcW, 0..srcH] */
  x: number;
  y: number;
  w: number;
  h: number;
  /** Cropped w * h * 4 RGBA buffer containing strictly this bone's socket pixels */
  rgba: Uint8ClampedArray;
  pixelCount: number;
  /** Optional packed interior origin inside `SocketMiniAtlas` (`[0..atlasW, 0..atlasH]`) */
  atlasX?: number;
  atlasY?: number;
}

export interface SocketInpaintResult {
  /** Unified transparent-except-socket patch RGBA (lazy-materialized on read; 0 bytes in production!) */
  socketOnlyRgba: Uint8ClampedArray;
  /** Tightly cropped multi-bone socket patches bound individually to pelvis(0), chest(1), neck(12) */
  subPatches: SocketSubPatch[];
  /** Packed 4px-guttered strip mini-atlas (~32 KB, -99% VRAM vs full-canvas RGBA) */
  miniAtlas?: SocketMiniAtlas;
  /** Number of pixels seamlessly filled behind occlusion sockets */
  inpaintedPixels: number;
  /** Breakdown of filled pixels by joint family for diagnostics & tests */
  armPixels: number;
  legPixels: number;
  neckPixels: number;
}

export const SOCKET_INK_GRAD_L_THRESHOLD = 26;
export const SOCKET_INTERIOR_INSET_PX = 2.0;

const ATLAS_EXTRUDE_PX = 2;
const ATLAS_TRANSPARENT_PAD_PX = 2;
export const ATLAS_GUTTER_PX = ATLAS_EXTRUDE_PX + ATLAS_TRANSPARENT_PAD_PX; // 4px total

function smoothstep01(t: number): number {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  return c * c * (3 - 2 * c);
}

function createLazySocketResult(
  fullByteLen: number,
  srcW: number,
  srcH: number,
  subPatches: SocketSubPatch[],
  miniAtlas: SocketMiniAtlas | undefined,
  inpaintedPixels: number,
  armPixels: number,
  legPixels: number,
  neckPixels: number
): SocketInpaintResult {
  let cachedFull: Uint8ClampedArray | null = null;
  const result = {
    subPatches,
    miniAtlas,
    inpaintedPixels,
    armPixels,
    legPixels,
    neckPixels,
  } as SocketInpaintResult;

  Object.defineProperty(result, 'socketOnlyRgba', {
    enumerable: true,
    configurable: true,
    get(): Uint8ClampedArray {
      if (cachedFull) return cachedFull;
      const safeLen = Math.max(0, srcW > 0 && srcH > 0 ? srcW * srcH * 4 : fullByteLen);
      const buf = new Uint8ClampedArray(safeLen);
      if (subPatches.length > 0 && srcW > 0 && srcH > 0 && buf.length >= srcW * srcH * 4) {
        for (let p = 0; p < subPatches.length; p++) {
          const sp = subPatches[p];
          const sRgba = sp.rgba;
          const pw = sp.w;
          const ph = sp.h;
          for (let ly = 0; ly < ph; ly++) {
            const dy = sp.y + ly;
            if (dy < 0 || dy >= srcH) continue;
            const dstRow = dy * srcW;
            const srcRow = ly * pw;
            for (let lx = 0; lx < pw; lx++) {
              const so = (srcRow + lx) * 4;
              const a = sRgba[so + 3];
              if (a === 0) continue;
              const dx = sp.x + lx;
              if (dx < 0 || dx >= srcW) continue;
              const doff = (dstRow + dx) * 4;
              buf[doff] = sRgba[so];
              buf[doff + 1] = sRgba[so + 1];
              buf[doff + 2] = sRgba[so + 2];
              buf[doff + 3] = a;
            }
          }
        }
      }
      cachedFull = buf;
      return buf;
    },
  });

  return result;
}

/**
 * Packs cropped `SocketSubPatch[]` into a single horizontal strip texture with a 4px gutter:
 *  - Inner 2px ring around each `[w × h]` patch extrudes/clamps nearest edge pixels (prevents bilinear bleed!)
 *  - Outer 2px ring stays strictly `[0, 0, 0, 0]` transparent (isolates adjacent patches cleanly!)
 */
function buildSocketMiniAtlas(subPatches: SocketSubPatch[]): SocketMiniAtlas | undefined {
  if (subPatches.length === 0) return undefined;

  let atlasW = 0;
  let atlasH = 0;
  for (let i = 0; i < subPatches.length; i++) {
    const sp = subPatches[i];
    sp.atlasX = atlasW + ATLAS_GUTTER_PX;
    sp.atlasY = ATLAS_GUTTER_PX;
    atlasW += sp.w + ATLAS_GUTTER_PX * 2;
    const cellH = sp.h + ATLAS_GUTTER_PX * 2;
    if (cellH > atlasH) atlasH = cellH;
  }

  const atlasRgba = new Uint8ClampedArray(atlasW * atlasH * 4);

  for (let i = 0; i < subPatches.length; i++) {
    const sp = subPatches[i];
    const ax = sp.atlasX!;
    const ay = sp.atlasY!;
    const pw = sp.w;
    const ph = sp.h;
    const src = sp.rgba;

    const cellW = pw + ATLAS_EXTRUDE_PX * 2;
    const cellH = ph + ATLAS_EXTRUDE_PX * 2;
    const cellN = cellW * cellH;
    const hasRgb = new Uint8Array(cellN);
    const bfsQ = new Int32Array(cellN);
    let qHead = 0;
    let qTail = 0;

    // 1. Copy opaque interior texels + direct clamp-extruded opaque edge texels into `[ax - 2 .. ax + pw + 1]`
    for (let dy = -ATLAS_EXTRUDE_PX; dy < ph + ATLAS_EXTRUDE_PX; dy++) {
      const sy = dy < 0 ? 0 : dy >= ph ? ph - 1 : dy;
      const dstY = ay + dy;
      const dstRow = dstY * atlasW;
      const srcRow = sy * pw;
      const cy = dy + ATLAS_EXTRUDE_PX;
      for (let dx = -ATLAS_EXTRUDE_PX; dx < pw + ATLAS_EXTRUDE_PX; dx++) {
        const sx = dx < 0 ? 0 : dx >= pw ? pw - 1 : dx;
        const so = (srcRow + sx) * 4;
        const a = src[so + 3];
        if (a === 0) continue;
        const doff = (dstRow + ax + dx) * 4;
        atlasRgba[doff] = src[so];
        atlasRgba[doff + 1] = src[so + 1];
        atlasRgba[doff + 2] = src[so + 2];
        atlasRgba[doff + 3] = a;
        const ci = cy * cellW + (dx + ATLAS_EXTRUDE_PX);
        hasRgb[ci] = 1;
        bfsQ[qTail++] = ci;
      }
    }

    // 2. Propagate nearest `a > 0` pixel's `(R, G, B)` (with `alpha = 0`) across ALL remaining `a === 0`
    //    pixels inside the patch & its `2px` (`ATLAS_EXTRUDE_PX`) guard ring -> ZERO `[0,0,0,0]` GL_LINEAR dark halo!
    //    (Outer `2px` ring of `ATLAS_GUTTER_PX = 4` remains untouched `[0, 0, 0, 0]`.)
    while (qHead < qTail) {
      const cur = bfsQ[qHead++];
      const cx = cur % cellW;
      const cy = (cur - cx) / cellW;
      const srcOff = ((ay + cy - ATLAS_EXTRUDE_PX) * atlasW + (ax + cx - ATLAS_EXTRUDE_PX)) * 4;
      const r = atlasRgba[srcOff];
      const g = atlasRgba[srcOff + 1];
      const b = atlasRgba[srcOff + 2];

      if (cx > 0 && !hasRgb[cur - 1]) {
        const ni = cur - 1;
        hasRgb[ni] = 1;
        const noff = ((ay + cy - ATLAS_EXTRUDE_PX) * atlasW + (ax + cx - 1 - ATLAS_EXTRUDE_PX)) * 4;
        atlasRgba[noff] = r;
        atlasRgba[noff + 1] = g;
        atlasRgba[noff + 2] = b;
        atlasRgba[noff + 3] = 0;
        bfsQ[qTail++] = ni;
      }
      if (cx + 1 < cellW && !hasRgb[cur + 1]) {
        const ni = cur + 1;
        hasRgb[ni] = 1;
        const noff = ((ay + cy - ATLAS_EXTRUDE_PX) * atlasW + (ax + cx + 1 - ATLAS_EXTRUDE_PX)) * 4;
        atlasRgba[noff] = r;
        atlasRgba[noff + 1] = g;
        atlasRgba[noff + 2] = b;
        atlasRgba[noff + 3] = 0;
        bfsQ[qTail++] = ni;
      }
      if (cy > 0 && !hasRgb[cur - cellW]) {
        const ni = cur - cellW;
        hasRgb[ni] = 1;
        const noff = ((ay + cy - 1 - ATLAS_EXTRUDE_PX) * atlasW + (ax + cx - ATLAS_EXTRUDE_PX)) * 4;
        atlasRgba[noff] = r;
        atlasRgba[noff + 1] = g;
        atlasRgba[noff + 2] = b;
        atlasRgba[noff + 3] = 0;
        bfsQ[qTail++] = ni;
      }
      if (cy + 1 < cellH && !hasRgb[cur + cellW]) {
        const ni = cur + cellW;
        hasRgb[ni] = 1;
        const noff = ((ay + cy + 1 - ATLAS_EXTRUDE_PX) * atlasW + (ax + cx - ATLAS_EXTRUDE_PX)) * 4;
        atlasRgba[noff] = r;
        atlasRgba[noff + 1] = g;
        atlasRgba[noff + 2] = b;
        atlasRgba[noff + 3] = 0;
        bfsQ[qTail++] = ni;
      }
    }
  }

  return {
    atlasRgba,
    atlasW,
    atlasH,
    gutterPx: ATLAS_GUTTER_PX,
  };
}

/**
 * Synthesizes native-resolution (`srcW × srcH`) directional torso-colored socket backing patches
 * behind limb & neck articulation seams (`arm_l=2, arm_r=3 -> chest[1]`, `leg_l=4, leg_r=5 -> pelvis[0]`,
 * `head/neck=0 -> neck[12]`) strictly within `marginPx` of torso (`reg === 1`), preserving horizontal
 * fabric stripes on shoulders and vertical fabric continuity on hips/collar while avoiding dark outline bleed!
 */
export function inpaintBehindLimbSocketsRGBA(
  srcRgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  topoRegion: Int8Array,
  topoOp: Uint8Array,
  topoW: number,
  topoH: number,
  marginPx = 14,
  socketConfig?: SocketTopologyConfig
): SocketInpaintResult {
  const cfg = socketConfig ?? DEFAULT_HUMANOID_SOCKET_CONFIG;
  const N = srcW * srcH;
  const expectedTopoLen = topoW * topoH;
  if (
    srcW < 16 ||
    srcH < 16 ||
    topoW < 8 ||
    topoH < 8 ||
    srcRgba.length < N * 4 ||
    topoRegion.length === 0 ||
    topoOp.length === 0
  ) {
    return createLazySocketResult(srcRgba.length, srcW, srcH, [], undefined, 0, 0, 0, 0);
  }

  // Validate & safely adapt mismatched topology buffer dimensions (never read out-of-bounds undefined -> Int8 0!)
  let effTopoW = topoW;
  let effTopoH = topoH;
  const minTopoBufLen = Math.min(topoRegion.length, topoOp.length);
  if (minTopoBufLen < expectedTopoLen) {
    const scale = Math.sqrt(minTopoBufLen / expectedTopoLen);
    const candW = Math.max(1, Math.floor(topoW * scale));
    const candH = Math.max(1, Math.floor(minTopoBufLen / candW));
    if (candW >= 4 && candH >= 4 && candW * candH <= minTopoBufLen) {
      effTopoW = candW;
      effTopoH = candH;
    } else {
      return createLazySocketResult(srcRgba.length, srcW, srcH, [], undefined, 0, 0, 0, 0);
    }
  }

  const getRegRole = (reg: number): number => {
    if (reg < 0) return 0;
    if (reg === cfg.torsoRegionId) return 1;
    if (cfg.headRegionId !== null && reg === cfg.headRegionId) return 4;
    for (let i = 0; i < cfg.upperLimbRegions.length; i++) {
      if (cfg.upperLimbRegions[i] === reg) return 2;
    }
    for (let i = 0; i < cfg.lowerLimbRegions.length; i++) {
      if (cfg.lowerLimbRegions[i] === reg) return 3;
    }
    return 0;
  };

  // 1. Estimate torso opacity ratio & fallback luminance statistics across topology torso texels
  let torsoLumSum = 0;
  let torsoCnt = 0;
  let torsoTopoTotal = 0;
  for (let ty = 0; ty < effTopoH; ty++) {
    const sy = Math.min(srcH - 1, Math.floor(((ty + 0.5) * srcH) / effTopoH));
    const tRow = ty * effTopoW;
    for (let tx = 0; tx < effTopoW; tx++) {
      const idx = tRow + tx;
      if (idx >= minTopoBufLen || !topoOp[idx] || topoRegion[idx] !== cfg.torsoRegionId) continue;
      torsoTopoTotal++;
      const sx = Math.min(srcW - 1, Math.floor(((tx + 0.5) * srcW) / effTopoW));
      const o = (sy * srcW + sx) * 4;
      if (srcRgba[o + 3] < 48) continue;
      const lum = 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
      torsoLumSum += lum;
      torsoCnt++;
    }
  }
  if (torsoCnt < 8) {
    return createLazySocketResult(srcRgba.length, srcW, srcH, [], undefined, 0, 0, 0, 0);
  }

  const avgTorsoOpaqueRatio = torsoTopoTotal > 0 ? torsoCnt / torsoTopoTotal : 0;

  // 2. Full-resolution bilinear region voting (weighting only `topoOp[ti] === 1`, 1px neighbor fallback if `a >= 24`)
  const pxReg = new Int8Array(N).fill(-1);
  let needsNearestFallback = false;

  for (let y = 0; y < srcH; y++) {
    const fy = ((y + 0.5) * effTopoH) / srcH - 0.5;
    const ty0 = Math.floor(fy);
    const wy = fy - ty0;
    const ty0c = ty0 < 0 ? 0 : ty0 >= effTopoH ? effTopoH - 1 : ty0;
    const ty1 = ty0 + 1;
    const ty1c = ty1 < 0 ? 0 : ty1 >= effTopoH ? effTopoH - 1 : ty1;
    const row = y * srcW;
    const tRow0 = ty0c * effTopoW;
    const tRow1 = ty1c * effTopoW;
    const wy0 = 1 - wy;

    for (let x = 0; x < srcW; x++) {
      const i = row + x;
      const o = i * 4;
      if (srcRgba[o + 3] < 24) continue;

      const fx = ((x + 0.5) * effTopoW) / srcW - 0.5;
      const tx0 = Math.floor(fx);
      const wx = fx - tx0;
      const tx0c = tx0 < 0 ? 0 : tx0 >= effTopoW ? effTopoW - 1 : tx0;
      const tx1 = tx0 + 1;
      const tx1c = tx1 < 0 ? 0 : tx1 >= effTopoW ? effTopoW - 1 : tx1;
      const wx0 = 1 - wx;

      let r0 = -1;
      let r1 = -1;
      let r2 = -1;
      let r3 = -1;
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;

      const ti00 = tRow0 + tx0c;
      if (ti00 < minTopoBufLen && topoOp[ti00] === 1) {
        const reg = topoRegion[ti00];
        if (reg >= 0) {
          r0 = reg;
          s0 += wx0 * wy0;
        }
      }

      const ti10 = tRow0 + tx1c;
      if (ti10 < minTopoBufLen && topoOp[ti10] === 1) {
        const reg = topoRegion[ti10];
        if (reg >= 0) {
          const w = wx * wy0;
          if (r0 === -1 || r0 === reg) {
            r0 = reg;
            s0 += w;
          } else if (r1 === -1 || r1 === reg) {
            r1 = reg;
            s1 += w;
          }
        }
      }

      const ti01 = tRow1 + tx0c;
      if (ti01 < minTopoBufLen && topoOp[ti01] === 1) {
        const reg = topoRegion[ti01];
        if (reg >= 0) {
          const w = wx0 * wy;
          if (r0 === -1 || r0 === reg) {
            r0 = reg;
            s0 += w;
          } else if (r1 === -1 || r1 === reg) {
            r1 = reg;
            s1 += w;
          } else if (r2 === -1 || r2 === reg) {
            r2 = reg;
            s2 += w;
          }
        }
      }

      const ti11 = tRow1 + tx1c;
      if (ti11 < minTopoBufLen && topoOp[ti11] === 1) {
        const reg = topoRegion[ti11];
        if (reg >= 0) {
          const w = wx * wy;
          if (r0 === -1 || r0 === reg) {
            r0 = reg;
            s0 += w;
          } else if (r1 === -1 || r1 === reg) {
            r1 = reg;
            s1 += w;
          } else if (r2 === -1 || r2 === reg) {
            r2 = reg;
            s2 += w;
          } else if (r3 === -1 || r3 === reg) {
            r3 = reg;
            s3 += w;
          }
        }
      }

      if (r0 >= 0) {
        let bestReg = r0;
        let bestScore = s0;
        if (r1 >= 0 && s1 > bestScore) {
          bestReg = r1;
          bestScore = s1;
        }
        if (r2 >= 0 && s2 > bestScore) {
          bestReg = r2;
          bestScore = s2;
        }
        if (r3 >= 0 && s3 > bestScore) {
          bestReg = r3;
        }
        pxReg[i] = bestReg;
      } else {
        needsNearestFallback = true;
      }
    }
  }

  // Fallback to nearest valid neighbor within 1 px if `a >= 24` and all 4 bilinear corners were air
  if (needsNearestFallback) {
    const pxRegSnap = pxReg.slice();
    for (let y = 0; y < srcH; y++) {
      const row = y * srcW;
      for (let x = 0; x < srcW; x++) {
        const i = row + x;
        if (pxRegSnap[i] >= 0 || srcRgba[i * 4 + 3] < 24) continue;
        let found = -1;
        // Prefer 4-axial neighbors (dist = 1 px) before 4-diagonal neighbors (dist = sqrt(2) px)
        if (x > 0 && pxRegSnap[i - 1] >= 0) found = pxRegSnap[i - 1];
        else if (x + 1 < srcW && pxRegSnap[i + 1] >= 0) found = pxRegSnap[i + 1];
        else if (y > 0 && pxRegSnap[i - srcW] >= 0) found = pxRegSnap[i - srcW];
        else if (y + 1 < srcH && pxRegSnap[i + srcW] >= 0) found = pxRegSnap[i + srcW];
        else if (x > 0 && y > 0 && pxRegSnap[i - srcW - 1] >= 0) found = pxRegSnap[i - srcW - 1];
        else if (x + 1 < srcW && y > 0 && pxRegSnap[i - srcW + 1] >= 0) found = pxRegSnap[i - srcW + 1];
        else if (x > 0 && y + 1 < srcH && pxRegSnap[i + srcW - 1] >= 0) found = pxRegSnap[i + srcW - 1];
        else if (x + 1 < srcW && y + 1 < srcH && pxRegSnap[i + srcW + 1] >= 0) found = pxRegSnap[i + srcW + 1];

        if (found < 0) {
          const fx = ((x + 0.5) * effTopoW) / srcW - 0.5;
          const fy = ((y + 0.5) * effTopoH) / srcH - 0.5;
          const rtx = Math.max(0, Math.min(effTopoW - 1, Math.round(fx)));
          const rty = Math.max(0, Math.min(effTopoH - 1, Math.round(fy)));
          let bestD2 = 1e9;
          for (let dy = -1; dy <= 1; dy++) {
            const ty = rty + dy;
            if (ty < 0 || ty >= effTopoH) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const tx = rtx + dx;
              if (tx < 0 || tx >= effTopoW) continue;
              const ti = ty * effTopoW + tx;
              if (ti < minTopoBufLen && topoOp[ti] === 1 && topoRegion[ti] >= 0) {
                const d2 = (tx - fx) * (tx - fx) + (ty - fy) * (ty - fy);
                if (d2 < bestD2) {
                  bestD2 = d2;
                  found = topoRegion[ti];
                }
              }
            }
          }
        }
        if (found >= 0) pxReg[i] = found;
      }
    }
  }

  // 3. Central-difference luminance & gradient `gradL(x, y)` across foreground (`a >= 48`) pixels
  const lumArr = new Float32Array(N);
  const fgMask = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const o = i * 4;
    if (srcRgba[o + 3] >= 48) {
      fgMask[i] = 1;
      lumArr[i] = 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
    }
  }

  const gradL = new Float32Array(N);
  for (let y = 0; y < srcH; y++) {
    const row = y * srcW;
    const hasUpRow = y > 0;
    const hasDnRow = y + 1 < srcH;
    for (let x = 0; x < srcW; x++) {
      const i = row + x;
      if (!fgMask[i]) continue;
      const lc = lumArr[i];
      const hasL = x > 0 && fgMask[i - 1] === 1;
      const hasR = x + 1 < srcW && fgMask[i + 1] === 1;
      const hasU = hasUpRow && fgMask[i - srcW] === 1;
      const hasD = hasDnRow && fgMask[i + srcW] === 1;
      const dx = hasL && hasR ? (lumArr[i + 1] - lumArr[i - 1]) * 0.5 : hasR ? lumArr[i + 1] - lc : hasL ? lc - lumArr[i - 1] : 0;
      const dy = hasU && hasD ? (lumArr[i + srcW] - lumArr[i - srcW]) * 0.5 : hasD ? lumArr[i + srcW] - lc : hasU ? lc - lumArr[i - srcW] : 0;
      gradL[i] = Math.hypot(dx, dy);
    }
  }

  // 4. Eroded-interior (3, 4) Chamfer distance `torsoInsetPx[i]` from non-torso, transparent (`a < 48`), or ink-edge (`gradL > 26`)
  const INSET_INF = 1e9;
  const inset34 = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    if (pxReg[i] !== cfg.torsoRegionId || !fgMask[i] || gradL[i] > SOCKET_INK_GRAD_L_THRESHOLD) {
      inset34[i] = 0;
    } else {
      inset34[i] = INSET_INF;
    }
  }

  for (let y = 0; y < srcH; y++) {
    const row = y * srcW;
    for (let x = 0; x < srcW; x++) {
      const i = row + x;
      let d = inset34[i];
      if (d === 0) continue;
      if (x > 0) {
        const nd = inset34[i - 1] + 3;
        if (nd < d) d = nd;
      }
      if (y > 0) {
        const up = i - srcW;
        const ndU = inset34[up] + 3;
        if (ndU < d) d = ndU;
        if (x > 0) {
          const ndUL = inset34[up - 1] + 4;
          if (ndUL < d) d = ndUL;
        }
        if (x + 1 < srcW) {
          const ndUR = inset34[up + 1] + 4;
          if (ndUR < d) d = ndUR;
        }
      }
      inset34[i] = d;
    }
  }

  for (let y = srcH - 1; y >= 0; y--) {
    const row = y * srcW;
    for (let x = srcW - 1; x >= 0; x--) {
      const i = row + x;
      let d = inset34[i];
      if (d === 0) continue;
      if (x + 1 < srcW) {
        const nd = inset34[i + 1] + 3;
        if (nd < d) d = nd;
      }
      if (y + 1 < srcH) {
        const dn = i + srcW;
        const ndD = inset34[dn] + 3;
        if (ndD < d) d = ndD;
        if (x + 1 < srcW) {
          const ndDR = inset34[dn + 1] + 4;
          if (ndDR < d) d = ndDR;
        }
        if (x > 0) {
          const ndDL = inset34[dn - 1] + 4;
          if (ndDL < d) d = ndDL;
        }
      }
      inset34[i] = d;
    }
  }

  // Seed clean interior torso colors directly into colR/G/B (`torsoInsetPx >= 2.0 && gradL <= 26`)
  const distPx = new Float32Array(N).fill(1e6);
  const colR = new Float32Array(N);
  const colG = new Float32Array(N);
  const colB = new Float32Array(N);
  let seedCount = 0;
  const primaryInset34Min = Math.round(SOCKET_INTERIOR_INSET_PX * 3);

  for (let i = 0; i < N; i++) {
    if (
      pxReg[i] === cfg.torsoRegionId &&
      fgMask[i] === 1 &&
      inset34[i] >= primaryInset34Min &&
      gradL[i] <= SOCKET_INK_GRAD_L_THRESHOLD
    ) {
      const o = i * 4;
      distPx[i] = 0;
      colR[i] = srcRgba[o];
      colG[i] = srcRgba[o + 1];
      colB[i] = srcRgba[o + 2];
      seedCount++;
    }
  }

  // Adaptive fallback 1 for ultra-thin (1-3 px) stick torsos: relax inset to >= 1.0 px while preserving gradL <= 26
  if (seedCount < 8) {
    for (let i = 0; i < N; i++) {
      if (distPx[i] === 0) continue;
      if (
        pxReg[i] === cfg.torsoRegionId &&
        fgMask[i] === 1 &&
        inset34[i] >= 3 &&
        gradL[i] <= SOCKET_INK_GRAD_L_THRESHOLD
      ) {
        const o = i * 4;
        distPx[i] = 0;
        colR[i] = srcRgba[o];
        colG[i] = srcRgba[o + 1];
        colB[i] = srcRgba[o + 2];
        seedCount++;
      }
    }
  }

  // Adaptive fallback 2 for 1 px solid lines: torso median RGB only if seedCount < 4
  if (seedCount < 4) {
    const histR = new Int32Array(256);
    const histG = new Int32Array(256);
    const histB = new Int32Array(256);
    let histCnt = 0;
    for (let i = 0; i < N; i++) {
      if (pxReg[i] === cfg.torsoRegionId && fgMask[i] === 1) {
        const o = i * 4;
        histR[srcRgba[o]]++;
        histG[srcRgba[o + 1]]++;
        histB[srcRgba[o + 2]]++;
        histCnt++;
      }
    }
    if (histCnt === 0) {
      for (let ty = 0; ty < effTopoH; ty++) {
        const sy = Math.min(srcH - 1, Math.floor(((ty + 0.5) * srcH) / effTopoH));
        const tRow = ty * effTopoW;
        for (let tx = 0; tx < effTopoW; tx++) {
          const idx = tRow + tx;
          if (idx >= minTopoBufLen || !topoOp[idx] || topoRegion[idx] !== cfg.torsoRegionId) continue;
          const sx = Math.min(srcW - 1, Math.floor(((tx + 0.5) * srcW) / effTopoW));
          const o = (sy * srcW + sx) * 4;
          if (srcRgba[o + 3] < 48) continue;
          histR[srcRgba[o]]++;
          histG[srcRgba[o + 1]]++;
          histB[srcRgba[o + 2]]++;
          histCnt++;
        }
      }
    }
    if (histCnt > 0) {
      const medianFromHist = (hist: Int32Array, total: number): number => {
        const half = (total - 1) >> 1;
        let acc = 0;
        for (let v = 0; v < 256; v++) {
          acc += hist[v];
          if (acc > half) return v;
        }
        return 0;
      };
      const medR = medianFromHist(histR, histCnt);
      const medG = medianFromHist(histG, histCnt);
      const medB = medianFromHist(histB, histCnt);
      for (let i = 0; i < N; i++) {
        if (pxReg[i] === cfg.torsoRegionId && fgMask[i] === 1) {
          distPx[i] = 0;
          colR[i] = medR;
          colG[i] = medG;
          colB[i] = medB;
          seedCount++;
        }
      }
    }
  }

  const armMargin = Math.max(4, Math.round(marginPx));
  const legMargin = Math.max(3, Math.min(10, Math.round(marginPx * 0.68)));
  const neckMargin = Math.max(3, Math.min(8, Math.round(marginPx * 0.55)));
  const maxBand = Math.max(armMargin, legMargin, neckMargin) + 3;

  // Identify narrow (<= 3 px) transparent armpit/collar gaps (`a < 24`) bridging closed solid torso to role in {2, 3, 4}
  const gapRole = new Int8Array(N);
  if (avgTorsoOpaqueRatio > 0.70) {
    const dirs = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
      [1, 1],
      [-1, 1],
      [1, -1],
      [-1, -1],
    ] as const;
    for (let y = 0; y < srcH; y++) {
      const row = y * srcW;
      for (let x = 0; x < srcW; x++) {
        const i = row + x;
        if (getRegRole(pxReg[i]) !== 1) continue;
        for (let d = 0; d < 8; d++) {
          const dx = dirs[d][0];
          const dy = dirs[d][1];
          const nx1 = x + dx;
          const ny1 = y + dy;
          if (nx1 < 0 || nx1 >= srcW || ny1 < 0 || ny1 >= srcH) continue;
          const ni1 = ny1 * srcW + nx1;
          if (srcRgba[ni1 * 4 + 3] >= 24 || getRegRole(pxReg[ni1]) !== 0) continue;

          let hitRole = 0;
          let gapLen = 0;
          for (let step = 1; step <= 4; step++) {
            const cx = x + dx * step;
            const cy = y + dy * step;
            if (cx < 0 || cx >= srcW || cy < 0 || cy >= srcH) break;
            const ci = cy * srcW + cx;
            const r = getRegRole(pxReg[ci]);
            if (srcRgba[ci * 4 + 3] < 24 && r === 0) {
              gapLen = step;
              continue;
            }
            if ((r === 2 || r === 3 || r === 4) && gapLen >= 1 && gapLen <= 3) {
              hitRole = r;
            }
            break;
          }
          if (hitRole !== 0) {
            for (let step = 1; step <= gapLen; step++) {
              const gi = (y + dy * step) * srcW + (x + dx * step);
              if (gapRole[gi] === 0) gapRole[gi] = hitRole;
            }
          }
        }
      }
    }
  }

  const canPropagateInto = (i: number): boolean => getRegRole(pxReg[i]) !== 0 || gapRole[i] !== 0;

  // Pass A: Left-to-right & right-to-left horizontal scanline continuation (stripeCost = 1.0, preserves 1px horizontal shirt stripes!)
  const stripeCost = 1.0;
  for (let y = 0; y < srcH; y++) {
    const row = y * srcW;
    for (let x = 1; x < srcW; x++) {
      const i = row + x;
      if (!canPropagateInto(i)) continue;
      const prev = i - 1;
      const nd = distPx[prev] + stripeCost;
      if (nd <= maxBand && nd < distPx[i] - 1e-5) {
        distPx[i] = nd;
        colR[i] = colR[prev];
        colG[i] = colG[prev];
        colB[i] = colB[prev];
      }
    }
    for (let x = srcW - 2; x >= 0; x--) {
      const i = row + x;
      if (!canPropagateInto(i)) continue;
      const next = i + 1;
      const nd = distPx[next] + stripeCost;
      if (nd <= maxBand && nd < distPx[i] - 1e-5) {
        distPx[i] = nd;
        colR[i] = colR[next];
        colG[i] = colG[next];
        colB[i] = colB[next];
      }
    }
  }

  // Pass B: Full 2-pass (3, 4) Chamfer distance transform scaled by 1/3 (axial = 1.0, diagonal = 4/3)
  const axialStep = 1.0;
  const diagStep = 4 / 3;
  // Forward pass: (-1,0), (-1,-1), (0,-1), (1,-1)
  for (let y = 0; y < srcH; y++) {
    const row = y * srcW;
    for (let x = 0; x < srcW; x++) {
      const i = row + x;
      if (!canPropagateInto(i)) continue;
      let bestD = distPx[i];
      let bestNb = -1;
      if (x > 0) {
        const nb = i - 1;
        const nd = distPx[nb] + axialStep;
        if (nd <= maxBand && nd < bestD - 1e-5) {
          bestD = nd;
          bestNb = nb;
        }
      }
      if (y > 0) {
        const up = i - srcW;
        const ndU = distPx[up] + axialStep;
        if (ndU <= maxBand && ndU < bestD - 1e-5) {
          bestD = ndU;
          bestNb = up;
        }
        if (x > 0) {
          const nb = up - 1;
          const nd = distPx[nb] + diagStep;
          if (nd <= maxBand && nd < bestD - 1e-5) {
            bestD = nd;
            bestNb = nb;
          }
        }
        if (x + 1 < srcW) {
          const nb = up + 1;
          const nd = distPx[nb] + diagStep;
          if (nd <= maxBand && nd < bestD - 1e-5) {
            bestD = nd;
            bestNb = nb;
          }
        }
      }
      if (bestNb >= 0) {
        distPx[i] = bestD;
        colR[i] = colR[bestNb];
        colG[i] = colG[bestNb];
        colB[i] = colB[bestNb];
      }
    }
  }
  // Backward pass: (+1,0), (+1,+1), (0,+1), (-1,+1)
  for (let y = srcH - 1; y >= 0; y--) {
    const row = y * srcW;
    for (let x = srcW - 1; x >= 0; x--) {
      const i = row + x;
      if (!canPropagateInto(i)) continue;
      let bestD = distPx[i];
      let bestNb = -1;
      if (x + 1 < srcW) {
        const nb = i + 1;
        const nd = distPx[nb] + axialStep;
        if (nd <= maxBand && nd < bestD - 1e-5) {
          bestD = nd;
          bestNb = nb;
        }
      }
      if (y + 1 < srcH) {
        const dn = i + srcW;
        const ndD = distPx[dn] + axialStep;
        if (ndD <= maxBand && ndD < bestD - 1e-5) {
          bestD = ndD;
          bestNb = dn;
        }
        if (x + 1 < srcW) {
          const nb = dn + 1;
          const nd = distPx[nb] + diagStep;
          if (nd <= maxBand && nd < bestD - 1e-5) {
            bestD = nd;
            bestNb = nb;
          }
        }
        if (x > 0) {
          const nb = dn - 1;
          const nd = distPx[nb] + diagStep;
          if (nd <= maxBand && nd < bestD - 1e-5) {
            bestD = nd;
            bestNb = nb;
          }
        }
      }
      if (bestNb >= 0) {
        distPx[i] = bestD;
        colR[i] = colR[bestNb];
        colG[i] = colG[bestNb];
        colB[i] = colB[bestNb];
      }
    }
  }

  let inpaintedPixels = 0;
  let armPixels = 0;
  let legPixels = 0;
  let neckPixels = 0;

  // Compute torso span (vertical + horizontal for quadruped front/rear search bands)
  let torsoTopY = srcH;
  let torsoBotY = 0;
  let torsoLeftX = srcW;
  let torsoRightX = 0;
  let upperSumX = 0;
  let upperCnt = 0;
  for (let y = 0; y < srcH; y++) {
    const row = y * srcW;
    for (let x = 0; x < srcW; x++) {
      const role = getRegRole(pxReg[row + x]);
      if (role === 1) {
        if (y < torsoTopY) torsoTopY = y;
        if (y > torsoBotY) torsoBotY = y;
        if (x < torsoLeftX) torsoLeftX = x;
        if (x > torsoRightX) torsoRightX = x;
      } else if (role === 2) {
        upperSumX += x;
        upperCnt++;
      }
    }
  }
  const torsoSpanY = Math.max(16, torsoBotY - torsoTopY);
  const torsoSpanX = Math.max(16, torsoRightX - torsoLeftX);
  const torsoMidX = (torsoLeftX + torsoRightX) * 0.5;
  const frontIsRight = upperCnt > 0 ? upperSumX / upperCnt >= torsoMidX : true;

  const armShoulderFadeStart = torsoTopY + torsoSpanY * 0.28;
  const armShoulderMaxY = torsoTopY + torsoSpanY * 0.44;
  const legHipMaxY = torsoBotY + torsoSpanY * 0.28;

  const horizFrontCutoffX = frontIsRight
    ? torsoLeftX + torsoSpanX * 0.35
    : torsoRightX - torsoSpanX * 0.35;
  const horizRearCutoffX = frontIsRight
    ? torsoRightX - torsoSpanX * 0.35
    : torsoLeftX + torsoSpanX * 0.35;
  const horizLegFadeStartY = torsoBotY - torsoSpanY * 0.12;
  const horizLegMaxY = torsoBotY + Math.max(armMargin, legMargin) * 1.35;

  // Per-bone bounding boxes & compact sparse hit records (avoids allocating full srcW*srcH*4 RGBA!)
  const minX = [srcW, srcW, srcW];
  const maxX = [-1, -1, -1];
  const minY = [srcH, srcH, srcH];
  const maxY = [-1, -1, -1];
  const hitIndices: number[] = [];
  const hitBuckets: number[] = [];
  const hitPackedRgba: number[] = [];

  for (let y = 0; y < srcH; y++) {
    const row = y * srcW;
    for (let x = 0; x < srcW; x++) {
      const i = row + x;
      const baseRole = getRegRole(pxReg[i]);
      const role = baseRole !== 0 ? baseRole : gapRole[i];
      if (role !== 2 && role !== 3 && role !== 4) continue;
      if (role === 4 && cfg.neckBoneIdx === null) continue;

      if (cfg.orientation === 'horizontal') {
        if (role === 2) {
          if (frontIsRight ? x < horizFrontCutoffX : x > horizFrontCutoffX) continue;
          if (y > horizLegMaxY) continue;
        } else if (role === 3) {
          if (frontIsRight ? x > horizRearCutoffX : x < horizRearCutoffX) continue;
          if (y > horizLegMaxY) continue;
        }
      } else {
        if (role === 2 && y > armShoulderMaxY) continue;
        if (role === 3 && y > legHipMaxY) continue;
      }

      const d = distPx[i];
      const maxD = role === 2 ? armMargin : role === 3 ? legMargin : neckMargin;
      if (d > maxD) continue;

      let bandAtten = 1.0;
      if (cfg.orientation === 'horizontal') {
        if ((role === 2 || role === 3) && y > horizLegFadeStartY) {
          bandAtten = smoothstep01(1 - (y - horizLegFadeStartY) / Math.max(4, horizLegMaxY - horizLegFadeStartY));
        }
      } else if (role === 2 && y > armShoulderFadeStart) {
        bandAtten = smoothstep01(1 - (y - armShoulderFadeStart) / Math.max(4, armShoulderMaxY - armShoulderFadeStart));
      }
      const tNorm = 1 - d / (maxD + 0.75);
      const alpha = Math.round(255 * Math.min(1, smoothstep01(tNorm) * 1.28) * bandAtten);
      if (alpha < 10) continue;

      let rSum = colR[i] * 0.68;
      let gSum = colG[i] * 0.68;
      let bSum = colB[i] * 0.68;
      let wSum = 0.68;
      if (y > 0 && distPx[i - srcW] <= maxD + 2) {
        rSum += colR[i - srcW] * 0.16;
        gSum += colG[i - srcW] * 0.16;
        bSum += colB[i - srcW] * 0.16;
        wSum += 0.16;
      }
      if (y + 1 < srcH && distPx[i + srcW] <= maxD + 2) {
        rSum += colR[i + srcW] * 0.16;
        gSum += colG[i + srcW] * 0.16;
        bSum += colB[i + srcW] * 0.16;
        wSum += 0.16;
      }

      const outR = Math.max(0, Math.min(255, Math.round(rSum / wSum)));
      const outG = Math.max(0, Math.min(255, Math.round(gSum / wSum)));
      const outB = Math.max(0, Math.min(255, Math.round(bSum / wSum)));

      inpaintedPixels++;
      let bucket = 1;
      if (role === 2) {
        armPixels++;
        bucket = 1;
      } else if (role === 3) {
        legPixels++;
        bucket = 0;
      } else {
        neckPixels++;
        bucket = 2;
      }

      hitIndices.push(i);
      hitBuckets.push(bucket);
      hitPackedRgba.push((outR & 0xff) | ((outG & 0xff) << 8) | ((outB & 0xff) << 16) | ((alpha & 0xff) << 24));

      if (x < minX[bucket]) minX[bucket] = x;
      if (x > maxX[bucket]) maxX[bucket] = x;
      if (y < minY[bucket]) minY[bucket] = y;
      if (y > maxY[bucket]) maxY[bucket] = y;
    }
  }

  const subPatches: SocketSubPatch[] = [];
  const roleDefs: Array<{ bucket: number; role: SocketBoneRole; boneIndex: number }> = [
    { bucket: 0, role: 'pelvis', boneIndex: cfg.pelvisBoneIdx },
    { bucket: 1, role: 'chest', boneIndex: cfg.chestBoneIdx },
  ];
  if (cfg.neckBoneIdx !== null) {
    roleDefs.push({ bucket: 2, role: 'neck', boneIndex: cfg.neckBoneIdx });
  }

  const patchByBucket: Array<SocketSubPatch | null> = [null, null, null];
  for (const def of roleDefs) {
    const b = def.bucket;
    if (maxX[b] < minX[b] || maxY[b] < minY[b]) continue;
    const x0 = Math.max(0, minX[b]);
    const y0 = Math.max(0, minY[b]);
    const x1 = Math.min(srcW - 1, maxX[b]);
    const y1 = Math.min(srcH - 1, maxY[b]);
    const pw = x1 - x0 + 1;
    const ph = y1 - y0 + 1;
    patchByBucket[b] = {
      role: def.role,
      boneIndex: def.boneIndex,
      x: x0,
      y: y0,
      w: pw,
      h: ph,
      rgba: new Uint8ClampedArray(pw * ph * 4),
      pixelCount: 0,
    };
  }

  for (let k = 0; k < hitIndices.length; k++) {
    const b = hitBuckets[k];
    const patch = patchByBucket[b];
    if (!patch) continue;
    const idx = hitIndices[k];
    const sx = idx % srcW;
    const sy = (idx - sx) / srcW;
    const doff = ((sy - patch.y) * patch.w + (sx - patch.x)) * 4;
    const packed = hitPackedRgba[k];
    patch.rgba[doff] = packed & 0xff;
    patch.rgba[doff + 1] = (packed >>> 8) & 0xff;
    patch.rgba[doff + 2] = (packed >>> 16) & 0xff;
    patch.rgba[doff + 3] = (packed >>> 24) & 0xff;
    patch.pixelCount++;
  }

  for (let b = 0; b < 3; b++) {
    const patch = patchByBucket[b];
    if (patch && patch.pixelCount > 0) {
      subPatches.push(patch);
    }
  }

  const miniAtlas = buildSocketMiniAtlas(subPatches);

  return createLazySocketResult(
    srcRgba.length,
    srcW,
    srcH,
    subPatches,
    miniAtlas,
    inpaintedPixels,
    armPixels,
    legPixels,
    neckPixels
  );
}

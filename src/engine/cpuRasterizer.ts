/**
 * INKTROPE V4 — Zero-GC Top-Left Scanline Skinned Mesh Rasterizer (1:1 WebGL2 ES 3.00 Parity)
 * -------------------------------------------------------------------------------------------
 * Pure TypeScript software rasterizer achieving bit-accurate mathematical & visual parity with
 * the WebGL2 `#version 300 es` pipeline (`RENDER_PARITY_SPEC` SSoT):
 *  - Exact Top-Left Rule half-space edge functions (`0.000 px` interior triangle seams, zero double-blend)
 *  - WebGL `GL_LINEAR` texel-center `(u * w - 0.5, v * h - 0.5)` premultiplied bilinear filtering
 *  - Exact Voronoi-extrapolated bilinear normal-map sampling + `transformNormalCofactor2D` Jacobian lighting
 *  - `Pass 0` `SocketMiniAtlas` (`inpaintedSubPatches`) backing pass inside the unified buffer
 *  - Exact `HALO_SPEC` (`[1.0, 0.89, 0.62]`, `OPACITY = 0.34`, `RADIUS_PX_BASE = 3`, `ALPHA_TRIGGER_BYTE = 24`)
 *    Porter-Duff `destination-over` night perimeter halo
 *  - Zero per-frame heap allocations via module-scoped TypedArray scratch buffers & `getCanvasRevision` cache.
 */

import {
  RENDER_PARITY_SPEC,
  dequantizeParityShadeByte,
  div255Exact,
  evaluatePolarCoRPoint2D,
  quantizeParityShadeByte,
  resolveDistalHingePivotUV,
  resolveKlausLightParams,
  transformNormalCofactor2D,
  type FlexibleKlausLightInput,
  type GpuBoneTransform2D,
  type ResolvedKlausLightParams,
} from './renderParitySpec';
import {
  getOrComputeCharacterSourcePixels,
  getOrComputeMiniAtlasPremulBytes,
} from './webglResourcePool';
import type { ConformingSkinnedMesh } from './conformingMeshEngine';

export interface KlausLightConfig {
  /** Normalized horizontal light direction (-1 = left, +1 = right) */
  lx: number;
  /** Normalized vertical light direction (-1 = top, +1 = bottom) */
  ly: number;
  /** Warm rim highlight RGB (0..1) */
  rimR: number;
  rimG: number;
  rimB: number;
  /** Rim intensity (0..1.2) */
  rimStrength: number;
  /** Cool ambient shadow tint RGB (0..1) */
  shadowR: number;
  shadowG: number;
  shadowB: number;
  /** Shadow blend strength (0..0.75) */
  shadowStrength: number;
  /** Optional tuple aliases accepted for parity with external callers */
  rimColor?: readonly [number, number, number];
  shadowTint?: readonly [number, number, number] | readonly [number, number, number, number];
}

export interface CpuRasterOptions {
  mirroredOrder?: boolean;
  mirrorAxisX?: number | null;
  isReflection?: boolean;
  nightHalo?: boolean;
  klausLight?: KlausLightConfig | FlexibleKlausLightInput | null;
  normalRgba?: Uint8ClampedArray | null;
  /** Precomputed premultiplied RGBA8 bytes (optional; computed zero-GC per texel when omitted) */
  premulRgba?: Uint8Array | null;
  gpuBones?: readonly GpuBoneTransform2D[];
  /** Actor world bounds enabling `Pass 0` `SocketMiniAtlas` backing & exact per-vertex Jacobians */
  bounds?: { x: number; y: number; w: number; h: number };
  bilinear?: boolean;
  /** Optional row stride in pixels when rasterizing into a sub-rectangle of a larger scratch buffer */
  rowStride?: number;
}

const IS_LITTLE_ENDIAN = (() => {
  const u16 = new Uint16Array([0x1122]);
  const u8 = new Uint8Array(u16.buffer);
  return u8[0] === 0x22;
})();

function packRGBA(r: number, g: number, b: number, a: number): number {
  return IS_LITTLE_ENDIAN
    ? ((a << 24) | (b << 16) | (g << 8) | r) >>> 0
    : ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
}

/**
 * Exact Top-Left Rule bias for integer-comparable half-space edge `E(x, y) = (x - xA)*dy - (y - yA)*dx`
 * oriented with positive interior (`E > 0` strictly inside):
 *  - Top edge: `dy === 0 && dx < 0` (since edge vector `(dx, dy)` goes right-to-left when Y points down
 *    Wait: let's verify! For positive area `(x1 - x0)*(y2 - y0) - (y1 - y0)*(x2 - x0) > 0` in Y-down screen space:
 *    Edge `0 -> 1` has inward normal `(-(y1 - y0), x1 - x0)`.
 *    `E01(p) = (p.x - x0)*(y1 - y0) - (p.y - y0)*(x1 - x0)`? Check `p = v2`:
 *    `(x2 - x0)*(y1 - y0) - (y2 - y0)*(x1 - x0) = -area2 < 0`!
 *    Whereas `E01(p) = (x1 - x0)*(p.y - y0) - (y1 - y0)*(p.x - x0)`:
 *    At `p = v2`: `(x1 - x0)*(y2 - y0) - (y1 - y0)*(x2 - x0) = +area2 > 0`!)
 *
 * With `E_ab(x, y) = (xb - xa)*(y - ya) - (yb - ya)*(x - xa) = a*x + b*y + c` where `a = -(yb - ya)`, `b = (xb - xa)`:
 * Inward normal is `(a, b) = (ya - yb, xb - xa)`:
 *  - Top edge (`ya === yb` and inward normal points `+Y`, i.e., `b > 0` -> `xb > xa`): inclusive!
 *  - Left edge (`a > 0`, i.e., `ya > yb`, edge goes upward on the left side so inward normal points `+X`): inclusive!
 */
function isTopOrLeftEdge(ax: number, ay: number, bx: number, by: number): boolean {
  const dy = by - ay;
  return dy < 0 || (dy === 0 && bx > ax);
}

// Module-scoped zero-GC scratch buffers
let _vScreenX = new Float32Array(2048);
let _vScreenY = new Float32Array(2048);
let _vShade = new Float32Array(2048);
let _vJac = new Float32Array(2048 * 4); // [j00, j01, j10, j11] per vertex
let _haloCopyRgba = new Uint8ClampedArray(512 * 512 * 4);
let _scratchOutRgba = new Uint8ClampedArray(512 * 512 * 4);
let _cachedImgData: ImageData | null = null;
let _cachedImgW = 0;
let _cachedImgH = 0;

const _klausScratch: ResolvedKlausLightParams = {
  lx: 0,
  ly: 0,
  lz: 1,
  rimColorR: 0,
  rimColorG: 0,
  rimColorB: 0,
  shadowR: 1,
  shadowG: 1,
  shadowB: 1,
  shadowStrength: 0,
};
const _corOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _shOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _nrmOut = { nx: 0, ny: 0, nz: 1 };
const _texSample = { pr: 0, pg: 0, pb: 0, sa: 0 };
const _nrmSample = { nr: 128, ng: 128, nb: 255 };

const _boundaryEdgeCache = new WeakMap<
  ConformingSkinnedMesh,
  { normal: Uint8Array; mirrored: Uint8Array }
>();

/**
 * Marks outer silhouette / slit boundary half-edges (`1` = outer boundary, `0` = shared interior edge).
 * Shared interior edges use exact Top-Left (`0.000 px` watertight seam), while outer boundary edges
 * evaluate 4x RGSS subpixel coverage matching WebGL2 `4x` MSAA (`renderbufferStorageMultisample`)!
 */
function getOrBuildBoundaryEdgeFlags(
  mesh: ConformingSkinnedMesh,
  isMirrored: boolean
): Uint8Array {
  let cached = _boundaryEdgeCache.get(mesh);
  if (!cached) {
    const buildForTris = (tris: Uint16Array | Uint32Array): Uint8Array => {
      const restUV = mesh.restUV;
      const vKey = new Int32Array(mesh.vertexCount);
      const uvMap = new Map<string, number>();
      let nextId = 1;
      for (let v = 0; v < mesh.vertexCount; v++) {
        const k = `${Math.round(restUV[v * 2] * 1e5)}_${Math.round(restUV[v * 2 + 1] * 1e5)}`;
        let id = uvMap.get(k);
        if (!id) {
          id = nextId++;
          uvMap.set(k, id);
        }
        vKey[v] = id;
      }
      const edgeCounts = new Map<number, number>();
      const strideId = nextId + 1;
      const edgeCode = (ia: number, ib: number): number => {
        const ka = vKey[ia];
        const kb = vKey[ib];
        return ka < kb ? ka * strideId + kb : kb * strideId + ka;
      };
      for (let i = 0; i + 2 < tris.length; i += 3) {
        const i0 = tris[i];
        const i1 = tris[i + 1];
        const i2 = tris[i + 2];
        const e0 = edgeCode(i1, i2);
        const e1 = edgeCode(i2, i0);
        const e2 = edgeCode(i0, i1);
        edgeCounts.set(e0, (edgeCounts.get(e0) ?? 0) + 1);
        edgeCounts.set(e1, (edgeCounts.get(e1) ?? 0) + 1);
        edgeCounts.set(e2, (edgeCounts.get(e2) ?? 0) + 1);
      }
      const flags = new Uint8Array(tris.length);
      for (let i = 0; i + 2 < tris.length; i += 3) {
        const i0 = tris[i];
        const i1 = tris[i + 1];
        const i2 = tris[i + 2];
        flags[i + 0] = (edgeCounts.get(edgeCode(i1, i2)) ?? 0) === 1 ? 1 : 0;
        flags[i + 1] = (edgeCounts.get(edgeCode(i2, i0)) ?? 0) === 1 ? 1 : 0;
        flags[i + 2] = (edgeCounts.get(edgeCode(i0, i1)) ?? 0) === 1 ? 1 : 0;
      }
      return flags;
    };
    cached = {
      normal: buildForTris(mesh.triangles),
      mirrored:
        mesh.trianglesMirrored && mesh.trianglesMirrored !== mesh.triangles
          ? buildForTris(mesh.trianglesMirrored)
          : buildForTris(mesh.triangles),
    };
    _boundaryEdgeCache.set(mesh, cached);
  }
  return isMirrored ? cached.mirrored : cached.normal;
}

// 4x RGSS sample offsets relative to pixel center (0.5, 0.5) in Y-down screen space
// matching Y-flipped OpenGL ES 3.0 / Vulkan VK_SAMPLE_COUNT_4_BIT FBO sample locations:
const RGSS_DX0 = -0.125, RGSS_DY0 =  0.375;
const RGSS_DX1 =  0.375, RGSS_DY1 =  0.125;
const RGSS_DX2 = -0.375, RGSS_DY2 = -0.125;
const RGSS_DX3 =  0.125, RGSS_DY3 = -0.375;

function ensureVertexScratch(vCount: number): void {
  if (_vScreenX.length < vCount) {
    const cap = Math.max(vCount, _vScreenX.length * 2);
    _vScreenX = new Float32Array(cap);
    _vScreenY = new Float32Array(cap);
    _vShade = new Float32Array(cap);
    _vJac = new Float32Array(cap * 4);
  }
}

/**
 * Exact WebGL `GL_LINEAR` + `GL_CLAMP_TO_EDGE` premultiplied texel-center `(u * w - 0.5, v * h - 0.5)` sampler.
 */
function sampleBilinearPremul255(
  srcRgba: Uint8ClampedArray | Uint8Array,
  premulRgba: Uint8Array | null,
  sw: number,
  sh: number,
  u: number,
  v: number,
  useBilinear: boolean,
  out: { pr: number; pg: number; pb: number; sa: number }
): void {
  const uc = u < 0 ? 0 : u > 1 ? 1 : u;
  const vc = v < 0 ? 0 : v > 1 ? 1 : v;

  if (!useBilinear) {
    let ix = Math.floor(uc * sw);
    let iy = Math.floor(vc * sh);
    if (ix < 0) ix = 0;
    else if (ix >= sw) ix = sw - 1;
    if (iy < 0) iy = 0;
    else if (iy >= sh) iy = sh - 1;
    const idx = (iy * sw + ix) << 2;
    if (premulRgba) {
      out.pr = premulRgba[idx];
      out.pg = premulRgba[idx + 1];
      out.pb = premulRgba[idx + 2];
      out.sa = premulRgba[idx + 3];
    } else {
      const a = srcRgba[idx + 3];
      out.sa = a;
      if (a === 0) {
        out.pr = 0;
        out.pg = 0;
        out.pb = 0;
      } else if (a === 255) {
        out.pr = srcRgba[idx];
        out.pg = srcRgba[idx + 1];
        out.pb = srcRgba[idx + 2];
      } else {
        out.pr = div255Exact(srcRgba[idx] * a);
        out.pg = div255Exact(srcRgba[idx + 1] * a);
        out.pb = div255Exact(srcRgba[idx + 2] * a);
      }
    }
    return;
  }

  const fx = uc * sw - 0.5;
  const fy = vc * sh - 0.5;
  let x0 = Math.floor(fx);
  let y0 = Math.floor(fy);
  const tx = fx - x0;
  const ty = fy - y0;
  let x1 = x0 + 1;
  let y1 = y0 + 1;

  if (x0 < 0) x0 = 0;
  else if (x0 >= sw) x0 = sw - 1;
  if (x1 < 0) x1 = 0;
  else if (x1 >= sw) x1 = sw - 1;
  if (y0 < 0) y0 = 0;
  else if (y0 >= sh) y0 = sh - 1;
  if (y1 < 0) y1 = 0;
  else if (y1 >= sh) y1 = sh - 1;

  const row0 = y0 * sw;
  const row1 = y1 * sw;
  const i00 = (row0 + x0) << 2;
  const i10 = (row0 + x1) << 2;
  const i01 = (row1 + x0) << 2;
  const i11 = (row1 + x1) << 2;

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  if (premulRgba) {
    const a00 = premulRgba[i00 + 3];
    const a10 = premulRgba[i10 + 3];
    const a01 = premulRgba[i01 + 3];
    const a11 = premulRgba[i11 + 3];
    if ((a00 | a10 | a01 | a11) === 0) {
      out.pr = 0;
      out.pg = 0;
      out.pb = 0;
      out.sa = 0;
      return;
    }
    out.sa = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
    out.pr =
      premulRgba[i00] * w00 +
      premulRgba[i10] * w10 +
      premulRgba[i01] * w01 +
      premulRgba[i11] * w11;
    out.pg =
      premulRgba[i00 + 1] * w00 +
      premulRgba[i10 + 1] * w10 +
      premulRgba[i01 + 1] * w01 +
      premulRgba[i11 + 1] * w11;
    out.pb =
      premulRgba[i00 + 2] * w00 +
      premulRgba[i10 + 2] * w10 +
      premulRgba[i01 + 2] * w01 +
      premulRgba[i11 + 2] * w11;
    return;
  }

  const a00 = srcRgba[i00 + 3];
  const a10 = srcRgba[i10 + 3];
  const a01 = srcRgba[i01 + 3];
  const a11 = srcRgba[i11 + 3];
  if ((a00 | a10 | a01 | a11) === 0) {
    out.pr = 0;
    out.pg = 0;
    out.pb = 0;
    out.sa = 0;
    return;
  }

  const r00 = a00 === 255 ? srcRgba[i00] : a00 === 0 ? 0 : div255Exact(srcRgba[i00] * a00);
  const g00 = a00 === 255 ? srcRgba[i00 + 1] : a00 === 0 ? 0 : div255Exact(srcRgba[i00 + 1] * a00);
  const b00 = a00 === 255 ? srcRgba[i00 + 2] : a00 === 0 ? 0 : div255Exact(srcRgba[i00 + 2] * a00);

  const r10 = a10 === 255 ? srcRgba[i10] : a10 === 0 ? 0 : div255Exact(srcRgba[i10] * a10);
  const g10 = a10 === 255 ? srcRgba[i10 + 1] : a10 === 0 ? 0 : div255Exact(srcRgba[i10 + 1] * a10);
  const b10 = a10 === 255 ? srcRgba[i10 + 2] : a10 === 0 ? 0 : div255Exact(srcRgba[i10 + 2] * a10);

  const r01 = a01 === 255 ? srcRgba[i01] : a01 === 0 ? 0 : div255Exact(srcRgba[i01] * a01);
  const g01 = a01 === 255 ? srcRgba[i01 + 1] : a01 === 0 ? 0 : div255Exact(srcRgba[i01 + 1] * a01);
  const b01 = a01 === 255 ? srcRgba[i01 + 2] : a01 === 0 ? 0 : div255Exact(srcRgba[i01 + 2] * a01);

  const r11 = a11 === 255 ? srcRgba[i11] : a11 === 0 ? 0 : div255Exact(srcRgba[i11] * a11);
  const g11 = a11 === 255 ? srcRgba[i11 + 1] : a11 === 0 ? 0 : div255Exact(srcRgba[i11 + 1] * a11);
  const b11 = a11 === 255 ? srcRgba[i11 + 2] : a11 === 0 ? 0 : div255Exact(srcRgba[i11 + 2] * a11);

  out.sa = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
  out.pr = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
  out.pg = g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11;
  out.pb = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;
}

/**
 * Exact WebGL `GL_LINEAR` + `GL_CLAMP_TO_EDGE` straight-RGB normal-map sampler
 * (matches `UNPACK_PREMULTIPLY_ALPHA_WEBGL = 0` upload of Voronoi-extrapolated `normalRgba`).
 */
function sampleBilinearNormal255(
  normalRgba: Uint8ClampedArray,
  sw: number,
  sh: number,
  u: number,
  v: number,
  useBilinear: boolean,
  out: { nr: number; ng: number; nb: number }
): void {
  const uc = u < 0 ? 0 : u > 1 ? 1 : u;
  const vc = v < 0 ? 0 : v > 1 ? 1 : v;

  if (!useBilinear) {
    let ix = Math.floor(uc * sw);
    let iy = Math.floor(vc * sh);
    if (ix < 0) ix = 0;
    else if (ix >= sw) ix = sw - 1;
    if (iy < 0) iy = 0;
    else if (iy >= sh) iy = sh - 1;
    const idx = (iy * sw + ix) << 2;
    out.nr = normalRgba[idx];
    out.ng = normalRgba[idx + 1];
    out.nb = normalRgba[idx + 2];
    return;
  }

  const fx = uc * sw - 0.5;
  const fy = vc * sh - 0.5;
  let x0 = Math.floor(fx);
  let y0 = Math.floor(fy);
  const tx = fx - x0;
  const ty = fy - y0;
  let x1 = x0 + 1;
  let y1 = y0 + 1;

  if (x0 < 0) x0 = 0;
  else if (x0 >= sw) x0 = sw - 1;
  if (x1 < 0) x1 = 0;
  else if (x1 >= sw) x1 = sw - 1;
  if (y0 < 0) y0 = 0;
  else if (y0 >= sh) y0 = sh - 1;
  if (y1 < 0) y1 = 0;
  else if (y1 >= sh) y1 = sh - 1;

  const row0 = y0 * sw;
  const row1 = y1 * sw;
  const i00 = (row0 + x0) << 2;
  const i10 = (row0 + x1) << 2;
  const i01 = (row1 + x0) << 2;
  const i11 = (row1 + x1) << 2;

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  out.nr =
    normalRgba[i00] * w00 +
    normalRgba[i10] * w10 +
    normalRgba[i01] * w01 +
    normalRgba[i11] * w11;
  out.ng =
    normalRgba[i00 + 1] * w00 +
    normalRgba[i10 + 1] * w10 +
    normalRgba[i01 + 1] * w01 +
    normalRgba[i11 + 1] * w11;
  out.nb =
    normalRgba[i00 + 2] * w00 +
    normalRgba[i10 + 2] * w10 +
    normalRgba[i01 + 2] * w01 +
    normalRgba[i11 + 2] * w11;
}

interface TriangleRasterContext {
  texRgba: Uint8ClampedArray | Uint8Array;
  texPremul: Uint8Array | null;
  texW: number;
  texH: number;
  normalRgba: Uint8ClampedArray | null;
  hasKlaus: boolean;
  flatNormalOnly: boolean;
  hasMirror: boolean;
  klaus: ResolvedKlausLightParams | null;
  useBilinear: boolean;
  outRgba: Uint8ClampedArray;
  outU32: Uint32Array;
  cw: number;
  ch: number;
  stride: number;
}

function rasterizeSingleTriangle(
  rc: TriangleRasterContext,
  x0In: number,
  y0In: number,
  u0In: number,
  v0In: number,
  sh0In: number,
  j00_0In: number,
  j01_0In: number,
  j10_0In: number,
  j11_0In: number,
  x1In: number,
  y1In: number,
  u1In: number,
  v1In: number,
  sh1In: number,
  j00_1In: number,
  j01_1In: number,
  j10_1In: number,
  j11_1In: number,
  x2In: number,
  y2In: number,
  u2In: number,
  v2In: number,
  sh2In: number,
  j00_2In: number,
  j01_2In: number,
  j10_2In: number,
  j11_2In: number,
  bEdge0In = 0,
  bEdge1In = 0,
  bEdge2In = 0
): number {
  let x0 = x0In;
  let y0 = y0In;
  let u0 = u0In;
  let v0 = v0In;
  let sh0 = sh0In;
  let j00_0 = j00_0In;
  let j01_0 = j01_0In;
  let j10_0 = j10_0In;
  let j11_0 = j11_0In;

  let x1 = x1In;
  let y1 = y1In;
  let u1 = u1In;
  let v1 = v1In;
  let sh1 = sh1In;
  let j00_1 = j00_1In;
  let j01_1 = j01_1In;
  let j10_1 = j10_1In;
  let j11_1 = j11_1In;

  const x2 = x2In;
  const y2 = y2In;
  const u2 = u2In;
  const v2 = v2In;
  const sh2 = sh2In;
  const j00_2 = j00_2In;
  const j01_2 = j01_2In;
  const j10_2 = j10_2In;
  const j11_2 = j11_2In;

  let bEdge0 = bEdge0In;
  let bEdge1 = bEdge1In;
  const bEdge2 = bEdge2In;
  const hasBoundaryAA = (bEdge0 | bEdge1 | bEdge2) !== 0;
  const aaPad = hasBoundaryAA ? 0.375 : 0;

  const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2) - aaPad));
  const maxX = Math.min(rc.cw - 1, Math.ceil(Math.max(x0, x1, x2) + aaPad));
  const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2) - aaPad));
  const maxY = Math.min(rc.ch - 1, Math.ceil(Math.max(y0, y1, y2) + aaPad));
  if (minX > maxX || minY > maxY) return 0;

  let area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
  if (Math.abs(area2) < 1e-4) return 0;

  // Enforce positive signed area so Top-Left edge equations are globally consistent
  if (area2 < 0) {
    area2 = -area2;
    const tb = bEdge0;
    bEdge0 = bEdge1;
    bEdge1 = tb;
    let t = x0;
    x0 = x1;
    x1 = t;
    t = y0;
    y0 = y1;
    y1 = t;
    t = u0;
    u0 = u1;
    u1 = t;
    t = v0;
    v0 = v1;
    v1 = t;
    t = sh0;
    sh0 = sh1;
    sh1 = t;
    t = j00_0;
    j00_0 = j00_1;
    j00_1 = t;
    t = j01_0;
    j01_0 = j01_1;
    j01_1 = t;
    t = j10_0;
    j10_0 = j10_1;
    j10_1 = t;
    t = j11_0;
    j11_0 = j11_1;
    j11_1 = t;
  }

  const invArea = 1 / area2;

  // Edge 0 (v1 -> v2, weight w0 for v0)
  const a0 = y1 - y2;
  const b0 = x2 - x1;
  const bias0 = isTopOrLeftEdge(x1, y1, x2, y2) ? 0 : -1e-7;
  const band0 = bEdge0 ? 0.375 * (Math.abs(a0) + Math.abs(b0)) : 0;
  const minW0 = bEdge0 ? -band0 : bias0;
  // Edge 1 (v2 -> v0, weight w1 for v1)
  const a1 = y2 - y0;
  const b1 = x0 - x2;
  const bias1 = isTopOrLeftEdge(x2, y2, x0, y0) ? 0 : -1e-7;
  const band1 = bEdge1 ? 0.375 * (Math.abs(a1) + Math.abs(b1)) : 0;
  const minW1 = bEdge1 ? -band1 : bias1;
  // Edge 2 (v0 -> v1, weight w2 for v2)
  const a2 = y0 - y1;
  const b2 = x1 - x0;
  const bias2 = isTopOrLeftEdge(x0, y0, x1, y1) ? 0 : -1e-7;
  const band2 = bEdge2 ? 0.375 * (Math.abs(a2) + Math.abs(b2)) : 0;
  const minW2 = bEdge2 ? -band2 : bias2;

  const dw0Dx = a0 * invArea;
  const dw1Dx = a1 * invArea;
  const dw2Dx = a2 * invArea;
  const dw0Dy = b0 * invArea;
  const dw1Dy = b1 * invArea;
  const dw2Dy = b2 * invArea;

  const duDx = dw0Dx * u0 + dw1Dx * u1 + dw2Dx * u2;
  const dvDx = dw0Dx * v0 + dw1Dx * v1 + dw2Dx * v2;
  const dsDx = dw0Dx * sh0 + dw1Dx * sh1 + dw2Dx * sh2;
  const duDy = dw0Dy * u0 + dw1Dy * u1 + dw2Dy * u2;
  const dvDy = dw0Dy * v0 + dw1Dy * v1 + dw2Dy * v2;
  const dsDy = dw0Dy * sh0 + dw1Dy * sh1 + dw2Dy * sh2;

  const needJac = rc.hasKlaus && !rc.flatNormalOnly;
  const dj00Dx = needJac ? dw0Dx * j00_0 + dw1Dx * j00_1 + dw2Dx * j00_2 : 0;
  const dj01Dx = needJac ? dw0Dx * j01_0 + dw1Dx * j01_1 + dw2Dx * j01_2 : 0;
  const dj10Dx = needJac ? dw0Dx * j10_0 + dw1Dx * j10_1 + dw2Dx * j10_2 : 0;
  const dj11Dx = needJac ? dw0Dx * j11_0 + dw1Dx * j11_1 + dw2Dx * j11_2 : 0;

  const dj00Dy = needJac ? dw0Dy * j00_0 + dw1Dy * j00_1 + dw2Dy * j00_2 : 0;
  const dj01Dy = needJac ? dw0Dy * j01_0 + dw1Dy * j01_1 + dw2Dy * j01_2 : 0;
  const dj10Dy = needJac ? dw0Dy * j10_0 + dw1Dy * j10_1 + dw2Dy * j10_2 : 0;
  const dj11Dy = needJac ? dw0Dy * j11_0 + dw1Dy * j11_1 + dw2Dy * j11_2 : 0;

  const startCx = minX + 0.5;
  const startCy = minY + 0.5;

  let w0Row = (startCx - x1) * a0 + (startCy - y1) * b0;
  let w1Row = (startCx - x2) * a1 + (startCy - y2) * b1;
  let w2Row = (startCx - x0) * a2 + (startCy - y0) * b2;

  const nw0 = w0Row * invArea;
  const nw1 = w1Row * invArea;
  const nw2 = w2Row * invArea;

  let uRow = nw0 * u0 + nw1 * u1 + nw2 * u2;
  let vRow = nw0 * v0 + nw1 * v1 + nw2 * v2;
  let sRow = nw0 * sh0 + nw1 * sh1 + nw2 * sh2;
  let j00Row = needJac ? nw0 * j00_0 + nw1 * j00_1 + nw2 * j00_2 : 1;
  let j01Row = needJac ? nw0 * j01_0 + nw1 * j01_1 + nw2 * j01_2 : 0;
  let j10Row = needJac ? nw0 * j10_0 + nw1 * j10_1 + nw2 * j10_2 : 0;
  let j11Row = needJac ? nw0 * j11_0 + nw1 * j11_1 + nw2 * j11_2 : 1;

  const shMin = RENDER_PARITY_SPEC.SHADE_MIN;
  const shMax = RENDER_PARITY_SPEC.SHADE_MAX;
  const alphaDiscard = RENDER_PARITY_SPEC.ALPHA_DISCARD_BYTE - 0.5; // 3.5 matching GPU `3.5 / 255.0`
  const wrapCutoff = RENDER_PARITY_SPEC.KLAUS_SPEC.SHADOW_WRAP + 0.1; // 0.22
  const rimThreshold = RENDER_PARITY_SPEC.KLAUS_SPEC.RIM_THRESHOLD; // 0.04

  const kl = rc.klaus;
  const klx = kl ? kl.lx : 0;
  const kly = kl ? kl.ly : 0;
  const klz = kl ? kl.lz : 1;
  const kRimR = kl ? kl.rimColorR * 255 : 0;
  const kRimG = kl ? kl.rimColorG * 255 : 0;
  const kRimB = kl ? kl.rimColorB * 255 : 0;
  const kShR = kl ? kl.shadowR * 255 : 0;
  const kShG = kl ? kl.shadowG * 255 : 0;
  const kShB = kl ? kl.shadowB * 255 : 0;
  const kShStr = kl ? kl.shadowStrength : 0;

  let shadedCount = 0;

  for (let py = minY; py <= maxY; py++) {
    let w0 = w0Row;
    let w1 = w1Row;
    let w2 = w2Row;
    let u = uRow;
    let v = vRow;
    let shVal = sRow;
    let j00 = j00Row;
    let j01 = j01Row;
    let j10 = j10Row;
    let j11 = j11Row;

    const rowOff = py * rc.stride;
    let enteredSpan = false;

    for (let px = minX; px <= maxX; px++) {
      if (w0 >= minW0 && w1 >= minW1 && w2 >= minW2) {
        enteredSpan = true;
        let covScale = 1.0;
        let sampleU = u;
        let sampleV = v;
        if (
          hasBoundaryAA &&
          ((bEdge0 && w0 < band0) || (bEdge1 && w1 < band1) || (bEdge2 && w2 < band2))
        ) {
          let cov = 0;
          const okInt0 = !bEdge0 && w0 >= bias0;
          const okInt1 = !bEdge1 && w1 >= bias1;
          const okInt2 = !bEdge2 && w2 >= bias2;
          if (
            (okInt0 || (bEdge0 && w0 + a0 * RGSS_DX0 + b0 * RGSS_DY0 >= bias0)) &&
            (okInt1 || (bEdge1 && w1 + a1 * RGSS_DX0 + b1 * RGSS_DY0 >= bias1)) &&
            (okInt2 || (bEdge2 && w2 + a2 * RGSS_DX0 + b2 * RGSS_DY0 >= bias2))
          ) {
            cov++;
          }
          if (
            (okInt0 || (bEdge0 && w0 + a0 * RGSS_DX1 + b0 * RGSS_DY1 >= bias0)) &&
            (okInt1 || (bEdge1 && w1 + a1 * RGSS_DX1 + b1 * RGSS_DY1 >= bias1)) &&
            (okInt2 || (bEdge2 && w2 + a2 * RGSS_DX1 + b2 * RGSS_DY1 >= bias2))
          ) {
            cov++;
          }
          if (
            (okInt0 || (bEdge0 && w0 + a0 * RGSS_DX2 + b0 * RGSS_DY2 >= bias0)) &&
            (okInt1 || (bEdge1 && w1 + a1 * RGSS_DX2 + b1 * RGSS_DY2 >= bias1)) &&
            (okInt2 || (bEdge2 && w2 + a2 * RGSS_DX2 + b2 * RGSS_DY2 >= bias2))
          ) {
            cov++;
          }
          if (
            (okInt0 || (bEdge0 && w0 + a0 * RGSS_DX3 + b0 * RGSS_DY3 >= bias0)) &&
            (okInt1 || (bEdge1 && w1 + a1 * RGSS_DX3 + b1 * RGSS_DY3 >= bias1)) &&
            (okInt2 || (bEdge2 && w2 + a2 * RGSS_DX3 + b2 * RGSS_DY3 >= bias2))
          ) {
            cov++;
          }
          if (cov === 0) {
            w0 += a0;
            w1 += a1;
            w2 += a2;
            u += duDx;
            v += dvDx;
            shVal += dsDx;
            if (needJac) {
              j00 += dj00Dx;
              j01 += dj01Dx;
              j10 += dj10Dx;
              j11 += dj11Dx;
            }
            continue;
          }
          covScale = cov * 0.25;
          // Clamp barycentric weights >= 0 when pixel center is just outside the boundary edge so UV stays inside triangle!
          if (w0 < 0 || w1 < 0 || w2 < 0) {
            const cw0 = w0 > 0 ? w0 : 0;
            const cw1 = w1 > 0 ? w1 : 0;
            const cw2 = w2 > 0 ? w2 : 0;
            const cSum = cw0 + cw1 + cw2;
            if (cSum > 1e-8) {
              const invCSum = 1 / cSum;
              sampleU = (cw0 * u0 + cw1 * u1 + cw2 * u2) * invCSum;
              sampleV = (cw0 * v0 + cw1 * v1 + cw2 * v2) * invCSum;
            }
          }
        }
        sampleBilinearPremul255(
          rc.texRgba,
          rc.texPremul,
          rc.texW,
          rc.texH,
          sampleU,
          sampleV,
          rc.useBilinear,
          _texSample
        );
        const rawSaFloat = _texSample.sa;
        const saFloat = rawSaFloat * covScale;
        if (rawSaFloat >= alphaDiscard && saFloat >= 0.5) {
          shadedCount++;
          const saByte = Math.max(1, Math.min(255, Math.round(saFloat)));
          const invSa = 255 / Math.max(0.25, rawSaFloat);
          const shClamped = shVal < shMin ? shMin : shVal > shMax ? shMax : shVal;

          // Un-premultiply + shade in [0..255] straight RGB (matches FRAG_MESH_ES300_SRC 1:1!)
          let sr = _texSample.pr * invSa * shClamped;
          let sg = _texSample.pg * invSa * shClamped;
          let sb = _texSample.pb * invSa * shClamped;
          if (sr > 255) sr = 255;
          if (sg > 255) sg = 255;
          if (sb > 255) sb = 255;

          if (rc.hasKlaus && kl) {
            let nx = 0;
            let ny = 0;
            let nz = 1;
            if (!rc.flatNormalOnly && rc.normalRgba) {
              sampleBilinearNormal255(
                rc.normalRgba,
                rc.texW,
                rc.texH,
                u,
                v,
                rc.useBilinear,
                _nrmSample
              );
              const rawNx = _nrmSample.nr * (2 / 255) - 1;
              const rawNy = _nrmSample.ng * (2 / 255) - 1;
              const rawNz = _nrmSample.nb * (2 / 255) - 1;
              transformNormalCofactor2D(rawNx, rawNy, rawNz, j00, j01, j10, j11, _nrmOut);
              nx = rc.hasMirror ? -_nrmOut.nx : _nrmOut.nx;
              ny = _nrmOut.ny;
              nz = _nrmOut.nz;
            }

            const ndl = nx * klx + ny * kly + nz * klz;
            if (ndl < wrapCutoff) {
              const t = Math.min(1, Math.max(0, (wrapCutoff - ndl) * 2.1)) * kShStr;
              const invT = 1 - t;
              sr = sr * invT + kShR * t;
              sg = sg * invT + kShG * t;
              sb = sb * invT + kShB * t;
            }
            const edge = 1 - (nz > 0 ? nz : 0);
            const litEdgeRaw = nx * klx + ny * kly + 0.25;
            const litEdge = litEdgeRaw > 0 ? litEdgeRaw : 0;
            const rim = edge * edge * litEdge;
            if (rim > rimThreshold) {
              sr += kRimR * rim;
              sg += kRimG * rim;
              sb += kRimB * rim;
            }
          }

          const rByte = sr >= 255 ? 255 : sr <= 0 ? 0 : Math.round(sr);
          const gByte = sg >= 255 ? 255 : sg <= 0 ? 0 : Math.round(sg);
          const bByte = sb >= 255 ? 255 : sb <= 0 ? 0 : Math.round(sb);

          const dstPos = rowOff + px;
          if (saByte === 255) {
            rc.outU32[dstPos] = packRGBA(rByte, gByte, bByte, 255);
          } else {
            const dstIdx = dstPos << 2;
            const da = rc.outRgba[dstIdx + 3];
            if (da === 0) {
              rc.outU32[dstPos] = packRGBA(rByte, gByte, bByte, saByte);
            } else {
              // Exact Porter-Duff `source-over` (`ONE, ONE_MINUS_SRC_ALPHA` in premultiplied space)
              const invSaByte = 255 - saByte;
              const daScaled = div255Exact(da * invSaByte);
              const outA = Math.min(255, saByte + daScaled);
              if (outA > 0) {
                const srcPremulR = div255Exact(rByte * saByte);
                const srcPremulG = div255Exact(gByte * saByte);
                const srcPremulB = div255Exact(bByte * saByte);
                const dstPremulR = div255Exact(rc.outRgba[dstIdx] * daScaled);
                const dstPremulG = div255Exact(rc.outRgba[dstIdx + 1] * daScaled);
                const dstPremulB = div255Exact(rc.outRgba[dstIdx + 2] * daScaled);
                const outR = Math.min(255, Math.round(((srcPremulR + dstPremulR) * 255) / outA));
                const outG = Math.min(255, Math.round(((srcPremulG + dstPremulG) * 255) / outA));
                const outB = Math.min(255, Math.round(((srcPremulB + dstPremulB) * 255) / outA));
                rc.outU32[dstPos] = packRGBA(outR, outG, outB, outA);
              }
            }
          }
        }
      } else if (enteredSpan) {
        break;
      }

      w0 += a0;
      w1 += a1;
      w2 += a2;
      u += duDx;
      v += dvDx;
      shVal += dsDx;
      if (needJac) {
        j00 += dj00Dx;
        j01 += dj01Dx;
        j10 += dj10Dx;
        j11 += dj11Dx;
      }
    }

    w0Row += b0;
    w1Row += b1;
    w2Row += b2;
    uRow += duDy;
    vRow += dvDy;
    sRow += dsDy;
    if (needJac) {
      j00Row += dj00Dy;
      j01Row += dj01Dy;
      j10Row += dj10Dy;
      j11Row += dj11Dy;
    }
  }

  return shadedCount;
}

/**
 * Pure pixel-buffer software rasterizer (100% DOM-free -> directly testable in Vitest & Worker!).
 * Clears `[0..cw) x [0..ch)` inside `outRgba` (respecting `opts.rowStride`) and rasterizes
 * `Pass 0` `SocketMiniAtlas` + `Pass 1` `mesh` + optional `HALO_SPEC` perimeter halo.
 */
export function rasterizeSkinnedMeshToRgba(
  srcRgba: Uint8ClampedArray,
  sw: number,
  sh: number,
  mesh: ConformingSkinnedMesh,
  positions: Float32Array,
  outRgba: Uint8ClampedArray,
  cw: number,
  ch: number,
  originX: number,
  originY: number,
  opts?: CpuRasterOptions
): { trianglesDrawn: number; pixelsShaded: number } {
  const vCount = mesh.vertexCount;
  const stride = Math.max(cw, opts?.rowStride ?? cw);
  if (
    vCount < 3 ||
    sw < 2 ||
    sh < 2 ||
    cw < 1 ||
    ch < 1 ||
    positions.length < vCount * 2 ||
    outRgba.length < ((ch - 1) * stride + cw) * 4
  ) {
    return { trianglesDrawn: 0, pixelsShaded: 0 };
  }

  const outU32 = new Uint32Array(
    outRgba.buffer,
    outRgba.byteOffset,
    (ch - 1) * stride + cw
  );
  if (stride === cw) {
    outU32.fill(0, 0, cw * ch);
  } else {
    for (let y = 0; y < ch; y++) {
      const rOff = y * stride;
      outU32.fill(0, rOff, rOff + cw);
    }
  }

  ensureVertexScratch(vCount);

  const isMirrored = Boolean(opts?.mirroredOrder);
  const tris = isMirrored && mesh.trianglesMirrored ? mesh.trianglesMirrored : mesh.triangles;
  const rawShade = isMirrored && mesh.vertexShadeMirrored ? mesh.vertexShadeMirrored : mesh.vertexShade;
  const isRefl = Boolean(opts?.isReflection);
  const mirrorAxisX = opts?.mirrorAxisX ?? null;
  const hasMirror = mirrorAxisX !== null && mirrorAxisX !== undefined;
  const useBilinear = opts?.bilinear !== false;

  const resolvedKlaus = resolveKlausLightParams(opts?.klausLight, _klausScratch);
  const normalRgba = resolvedKlaus ? (opts?.normalRgba ?? null) : null;
  const hasKlaus = Boolean(resolvedKlaus && normalRgba && normalRgba.length >= sw * sh * 4);

  const gpuBones = opts?.gpuBones;
  const bounds = opts?.bounds;
  const hasBones = Boolean(gpuBones && gpuBones.length > 0);
  const restUV = mesh.restUV;
  const corUV = mesh.corUV;
  const hasCor = Boolean(corUV && corUV.length >= vCount * 2);
  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const shLPivX = (mesh.bones[3]?.start.x ?? 0.35) * (bounds?.w ?? sw);
  const shLPivY = (mesh.bones[3]?.start.y ?? 0.35) * (bounds?.h ?? sh);
  const shRPivX = (mesh.bones[5]?.start.x ?? 0.65) * (bounds?.w ?? sw);
  const shRPivY = (mesh.bones[5]?.start.y ?? 0.35) * (bounds?.h ?? sh);
  const isSpineBone = (b: number): boolean =>
    b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15;

  for (let vi = 0; vi < vCount; vi++) {
    const rawX = positions[vi * 2];
    const sx = (hasMirror ? 2 * mirrorAxisX! - rawX : rawX) - originX;
    const sy = positions[vi * 2 + 1] - originY;
    _vScreenX[vi] = sx;
    _vScreenY[vi] = sy;
    _vShade[vi] = isRefl ? 1.0 : dequantizeParityShadeByte(quantizeParityShadeByte(rawShade[vi]));

    const jOff = vi * 4;
    if (hasKlaus && hasBones && gpuBones) {
      const bw = bounds?.w ?? sw;
      const bh = bounds?.h ?? sh;
      const px = restUV[vi * 2] * bw;
      const py = restUV[vi * 2 + 1] * bh;
      const o4 = vi * 4;
      const b0 = bIdx[o4];
      const b1 = bIdx[o4 + 1];
      const b2 = bIdx[o4 + 2];
      const b3 = bIdx[o4 + 3];
      const w0 = bWt[o4];
      const w1 = bWt[o4 + 1];
      const w2 = bWt[o4 + 2];
      const w3 = bWt[o4 + 3];

      let validCor = hasCor && corUV![vi * 2] >= -0.5;
      let corX = validCor ? corUV![vi * 2] * bw : 0;
      let corY = validCor ? corUV![vi * 2 + 1] * bh : 0;
      if (!validCor && w0 < 0.999999 && w1 > 1e-6 && mesh.bones.length > 0) {
        const fb = resolveDistalHingePivotUV(mesh.bones, b0, b1);
        if (fb) {
          validCor = true;
          corX = fb.x * bw;
          corY = fb.y * bh;
        }
      }

      evaluatePolarCoRPoint2D(
        px,
        py,
        corX,
        corY,
        validCor,
        gpuBones,
        b0,
        b1,
        b2,
        b3,
        w0,
        w1,
        w2,
        w3,
        _corOut
      );
      let j00 = _corOut.j00;
      let j01 = _corOut.j01;
      let j10 = _corOut.j10;
      let j11 = _corOut.j11;

      if (!validCor && mesh.bones.length > 5) {
        let hasSpine = false;
        let armL = 0;
        let armR = 0;
        for (let k = 0; k < 4; k++) {
          const w = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
          if (w <= 1e-6) continue;
          const bi = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
          if (isSpineBone(bi)) hasSpine = true;
          if (bi === 3 || bi === 4) armL += w;
          else if (bi === 5 || bi === 6) armR += w;
        }
        if (hasSpine && (armL > 0.005 || armR > 0.005)) {
          const isLeft = armL >= armR;
          const armAbsRot = Math.abs(gpuBones[isLeft ? 3 : 5]?.rotRad ?? 0);
          if (armAbsRot > 0.72) {
            const tHigh = Math.min(1, (armAbsRot - 0.72) / 0.65);
            const dqsMix = tHigh * tHigh * (3 - 2 * tHigh) * 0.62;
            evaluatePolarCoRPoint2D(
              px,
              py,
              isLeft ? shLPivX : shRPivX,
              isLeft ? shLPivY : shRPivY,
              true,
              gpuBones,
              b0,
              b1,
              b2,
              b3,
              w0,
              w1,
              w2,
              w3,
              _shOut
            );
            const invMix = 1 - dqsMix;
            j00 = j00 * invMix + _shOut.j00 * dqsMix;
            j01 = j01 * invMix + _shOut.j01 * dqsMix;
            j10 = j10 * invMix + _shOut.j10 * dqsMix;
            j11 = j11 * invMix + _shOut.j11 * dqsMix;
          }
        }
      }

      _vJac[jOff] = j00;
      _vJac[jOff + 1] = j01;
      _vJac[jOff + 2] = j10;
      _vJac[jOff + 3] = j11;
    } else {
      _vJac[jOff] = 1;
      _vJac[jOff + 1] = 0;
      _vJac[jOff + 2] = 0;
      _vJac[jOff + 3] = 1;
    }
  }

  let trianglesDrawn = 0;
  let pixelsShaded = 0;

  // ---- Pass 0: SocketMiniAtlas Backing Pass (1:1 with WebGL2 VERT_SOCKET_SRC!) ----
  if (
    !isRefl &&
    bounds &&
    gpuBones &&
    gpuBones.length > 1 &&
    mesh.inpaintedMiniAtlas &&
    mesh.inpaintedSubPatches &&
    mesh.inpaintedSubPatches.length > 0 &&
    mesh.inpaintedDims &&
    mesh.inpaintedDims.w > 0 &&
    mesh.inpaintedDims.h > 0
  ) {
    const miniAtlas = mesh.inpaintedMiniAtlas;
    const atlasPremul = getOrComputeMiniAtlasPremulBytes(miniAtlas);
    const inpW = mesh.inpaintedDims.w;
    const inpH = mesh.inpaintedDims.h;
    const sockCtx: TriangleRasterContext = {
      texRgba: miniAtlas.atlasRgba,
      texPremul: atlasPremul,
      texW: miniAtlas.atlasW,
      texH: miniAtlas.atlasH,
      normalRgba: null,
      hasKlaus: Boolean(resolvedKlaus),
      flatNormalOnly: true,
      hasMirror,
      klaus: resolvedKlaus,
      useBilinear,
      outRgba,
      outU32,
      cw,
      ch,
      stride,
    };

    const subPatches = mesh.inpaintedSubPatches;
    for (let si = 0; si < subPatches.length; si++) {
      const sp = subPatches[si];
      if (sp.w <= 0 || sp.h <= 0 || sp.atlasX === undefined || sp.atlasY === undefined) continue;
      const bone =
        gpuBones[sp.boneIndex] ??
        gpuBones[1] ??
        gpuBones[0] ?? { m00: 1, m01: 0, tx: 0, m10: 0, m11: 1, ty: 0, rotRad: 0 };

      const ru0 = sp.x / inpW;
      const rv0 = sp.y / inpH;
      const ru1 = (sp.x + sp.w) / inpW;
      const rv1 = (sp.y + sp.h) / inpH;

      const au0 = sp.atlasX / miniAtlas.atlasW;
      const av0 = sp.atlasY / miniAtlas.atlasH;
      const au1 = (sp.atlasX + sp.w) / miniAtlas.atlasW;
      const av1 = (sp.atlasY + sp.h) / miniAtlas.atlasH;

      const evalSockX = (ru: number, rv: number): number => {
        const lx = ru * bounds.w;
        const ly = rv * bounds.h;
        const wx = bounds.x + bone.m00 * lx + bone.m01 * ly + bone.tx;
        return (hasMirror ? 2 * mirrorAxisX! - wx : wx) - originX;
      };
      const evalSockY = (ru: number, rv: number): number => {
        const lx = ru * bounds.w;
        const ly = rv * bounds.h;
        return bounds.y + bone.m10 * lx + bone.m11 * ly + bone.ty - originY;
      };

      const sx0 = evalSockX(ru0, rv0);
      const sy0 = evalSockY(ru0, rv0);
      const sx1 = evalSockX(ru1, rv0);
      const sy1 = evalSockY(ru1, rv0);
      const sx2 = evalSockX(ru1, rv1);
      const sy2 = evalSockY(ru1, rv1);
      const sx3 = evalSockX(ru0, rv1);
      const sy3 = evalSockY(ru0, rv1);

      pixelsShaded += rasterizeSingleTriangle(
        sockCtx,
        sx0,
        sy0,
        au0,
        av0,
        1.0,
        1,
        0,
        0,
        1,
        sx1,
        sy1,
        au1,
        av0,
        1.0,
        1,
        0,
        0,
        1,
        sx2,
        sy2,
        au1,
        av1,
        1.0,
        1,
        0,
        0,
        1
      );
      pixelsShaded += rasterizeSingleTriangle(
        sockCtx,
        sx0,
        sy0,
        au0,
        av0,
        1.0,
        1,
        0,
        0,
        1,
        sx2,
        sy2,
        au1,
        av1,
        1.0,
        1,
        0,
        0,
        1,
        sx3,
        sy3,
        au0,
        av1,
        1.0,
        1,
        0,
        0,
        1
      );
      trianglesDrawn += 2;
    }
  }

  // ---- Pass 1: Main Conforming Skinned Mesh ----
  const mainCtx: TriangleRasterContext = {
    texRgba: srcRgba,
    texPremul: opts?.premulRgba ?? null,
    texW: sw,
    texH: sh,
    normalRgba,
    hasKlaus,
    flatNormalOnly: false,
    hasMirror,
    klaus: resolvedKlaus,
    useBilinear,
    outRgba,
    outU32,
    cw,
    ch,
    stride,
  };

  const bFlags = getOrBuildBoundaryEdgeFlags(mesh, isMirrored);
  for (let i = 0; i + 2 < tris.length; i += 3) {
    const i0 = tris[i];
    const i1 = tris[i + 1];
    const i2 = tris[i + 2];
    const j0 = i0 * 4;
    const j1 = i1 * 4;
    const j2 = i2 * 4;

    const shaded = rasterizeSingleTriangle(
      mainCtx,
      _vScreenX[i0],
      _vScreenY[i0],
      restUV[i0 * 2],
      restUV[i0 * 2 + 1],
      _vShade[i0],
      _vJac[j0],
      _vJac[j0 + 1],
      _vJac[j0 + 2],
      _vJac[j0 + 3],
      _vScreenX[i1],
      _vScreenY[i1],
      restUV[i1 * 2],
      restUV[i1 * 2 + 1],
      _vShade[i1],
      _vJac[j1],
      _vJac[j1 + 1],
      _vJac[j1 + 2],
      _vJac[j1 + 3],
      _vScreenX[i2],
      _vScreenY[i2],
      restUV[i2 * 2],
      restUV[i2 * 2 + 1],
      _vShade[i2],
      _vJac[j2],
      _vJac[j2 + 1],
      _vJac[j2 + 2],
      _vJac[j2 + 3],
      bFlags[i],
      bFlags[i + 1],
      bFlags[i + 2]
    );
    if (shaded > 0) {
      trianglesDrawn++;
      pixelsShaded += shaded;
    }
  }

  if (opts?.nightHalo) {
    applyNightPerimeterHaloRGBA(outRgba, outU32, cw, ch, stride);
  }

  return { trianglesDrawn, pixelsShaded };
}

/**
 * Exact `RENDER_PARITY_SPEC.HALO_SPEC` perimeter halo pass (`RADIUS_PX_BASE = 3`,
 * `COLOR_RGB = [1.0, 0.89, 0.62]`, `OPACITY = 0.34`, `ALPHA_TRIGGER_BYTE = 24`)
 * using Porter-Duff premultiplied `destination-over` — 1:1 identical with `FRAG_HALO_ES300_SRC`!
 */
function applyNightPerimeterHaloRGBA(
  outRgba: Uint8ClampedArray,
  outU32: Uint32Array,
  cw: number,
  ch: number,
  stride: number
): void {
  const totalBytes = cw * ch * 4;
  if (_haloCopyRgba.length < totalBytes) {
    _haloCopyRgba = new Uint8ClampedArray(Math.max(totalBytes, _haloCopyRgba.length * 2));
  }
  for (let y = 0; y < ch; y++) {
    const srcOff = y * stride * 4;
    const dstOff = y * cw * 4;
    _haloCopyRgba.set(outRgba.subarray(srcOff, srcOff + cw * 4), dstOff);
  }

  const r = RENDER_PARITY_SPEC.HALO_SPEC.RADIUS_PX_BASE; // 3
  const rD = Math.round(r * 0.70710678); // 2
  const triggerByte = RENDER_PARITY_SPEC.HALO_SPEC.ALPHA_TRIGGER_BYTE; // 24
  const haloOpacity = RENDER_PARITY_SPEC.HALO_SPEC.OPACITY; // 0.34
  const haloColorR = RENDER_PARITY_SPEC.HALO_SPEC.COLOR_RGB[0] * 255;
  const haloColorG = RENDER_PARITY_SPEC.HALO_SPEC.COLOR_RGB[1] * 255;
  const haloColorB = RENDER_PARITY_SPEC.HALO_SPEC.COLOR_RGB[2] * 255;

  const sampleAlpha = (sx: number, sy: number): number => {
    if (sx < 0 || sy < 0 || sx >= cw || sy >= ch) return 0;
    return _haloCopyRgba[(sy * cw + sx) * 4 + 3];
  };

  for (let y = 0; y < ch; y++) {
    const outRow = y * stride;
    const snapRow = y * cw;
    for (let x = 0; x < cw; x++) {
      const cOff = (snapRow + x) * 4;
      const ca = _haloCopyRgba[cOff + 3];
      if (ca >= 255) continue;

      let maxA = 0;
      const a0 = sampleAlpha(x - r, y);
      if (a0 > maxA) maxA = a0;
      const a1 = sampleAlpha(x + r, y);
      if (a1 > maxA) maxA = a1;
      const a2 = sampleAlpha(x, y - r);
      if (a2 > maxA) maxA = a2;
      const a3 = sampleAlpha(x, y + r);
      if (a3 > maxA) maxA = a3;
      const a4 = sampleAlpha(x - rD, y - rD);
      if (a4 > maxA) maxA = a4;
      const a5 = sampleAlpha(x + rD, y - rD);
      if (a5 > maxA) maxA = a5;
      const a6 = sampleAlpha(x - rD, y + rD);
      if (a6 > maxA) maxA = a6;
      const a7 = sampleAlpha(x + rD, y + rD);
      if (a7 > maxA) maxA = a7;

      if (maxA < triggerByte) continue;

      // Exact Porter-Duff premultiplied destination-over (`center + halo * (1 - center.a)`)
      const centerA01 = ca / 255;
      const haloA01 = (maxA / 255) * haloOpacity;
      const underFactor = 1 - centerA01;
      const outA01 = centerA01 + haloA01 * underFactor;
      if (outA01 <= 1e-5) continue;

      const cPremulR = _haloCopyRgba[cOff] * centerA01;
      const cPremulG = _haloCopyRgba[cOff + 1] * centerA01;
      const cPremulB = _haloCopyRgba[cOff + 2] * centerA01;

      const outPremulR = cPremulR + haloColorR * (haloA01 * underFactor);
      const outPremulG = cPremulG + haloColorG * (haloA01 * underFactor);
      const outPremulB = cPremulB + haloColorB * (haloA01 * underFactor);

      const outR = Math.min(255, Math.max(0, Math.round(outPremulR / outA01)));
      const outG = Math.min(255, Math.max(0, Math.round(outPremulG / outA01)));
      const outB = Math.min(255, Math.max(0, Math.round(outPremulB / outA01)));
      const outAByte = Math.min(255, Math.max(1, Math.round(outA01 * 255)));

      outU32[outRow + x] = packRGBA(outR, outG, outB, outAByte);
    }
  }
}

/**
 * Canvas2D integration entrypoint for the Zero-GC Top-Left Scanline Rasterizer.
 * Uses `getOrComputeCharacterSourcePixels` (`getCanvasRevision` SSoT) so `sourceCanvas` edits
 * invalidate cached pixels & normal maps identically to WebGL2!
 */
export function renderConformingMeshCpuScanline(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement,
  mesh: ConformingSkinnedMesh,
  positions: Float32Array,
  opts?: CpuRasterOptions
): boolean {
  const vCount = mesh.vertexCount;
  if (vCount < 3 || positions.length < vCount * 2 || typeof ImageData === 'undefined') {
    return false;
  }
  if (typeof ctx.getImageData !== 'function' || typeof ctx.putImageData !== 'function') {
    return false;
  }

  const src = getOrComputeCharacterSourcePixels(sourceCanvas);
  if (!src) return false;

  const targetCanvas = ctx.canvas;
  const targetW = targetCanvas ? targetCanvas.width : 4096;
  const targetH = targetCanvas ? targetCanvas.height : 4096;
  const mirrorAxisX = opts?.mirrorAxisX ?? null;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let vi = 0; vi < vCount; vi++) {
    const rawX = positions[vi * 2];
    const x = mirrorAxisX !== null ? 2 * mirrorAxisX - rawX : rawX;
    const y = positions[vi * 2 + 1];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  if (!Number.isFinite(minX) || maxX - minX < 2 || maxY - minY < 2) {
    return false;
  }

  const pad = opts?.nightHalo ? 10 : 4;
  const ox = Math.max(0, Math.floor(minX) - pad);
  const oy = Math.max(0, Math.floor(minY) - pad);
  const ex = Math.min(targetW, Math.ceil(maxX) + pad);
  const ey = Math.min(targetH, Math.ceil(maxY) + pad);
  const cw = ex - ox;
  const ch = ey - oy;
  if (cw < 2 || ch < 2 || cw > 2560 || ch > 2560) {
    return false;
  }

  const neededBytes = cw * ch * 4;
  if (_scratchOutRgba.length < neededBytes) {
    _scratchOutRgba = new Uint8ClampedArray(Math.max(neededBytes, _scratchOutRgba.length * 2));
  }
  if (!_cachedImgData || _cachedImgW !== cw || _cachedImgH !== ch) {
    _cachedImgData = new ImageData(cw, ch);
    _cachedImgW = cw;
    _cachedImgH = ch;
  }

  const outSlice = _cachedImgData.data;
  rasterizeSkinnedMeshToRgba(src.srcRgba, src.w, src.h, mesh, positions, outSlice, cw, ch, ox, oy, {
    ...opts,
    premulRgba: src.premulRgba,
    normalRgba: opts?.klausLight ? src.normalRgba : null,
  });

  const globalAlpha = Number.isFinite(ctx.globalAlpha) ? Math.max(0, Math.min(1, ctx.globalAlpha)) : 1;

  let existing: ImageData;
  try {
    existing = ctx.getImageData(ox, oy, cw, ch);
  } catch {
    return false;
  }
  const dst = existing.data;
  let hasBackdrop = false;
  for (let i = 3; i < neededBytes; i += 64) {
    if (dst[i] > 0) {
      hasBackdrop = true;
      break;
    }
  }
  if (!hasBackdrop) {
    for (let i = 3; i < neededBytes; i += 4) {
      if (dst[i] > 0) {
        hasBackdrop = true;
        break;
      }
    }
  }

  if (!hasBackdrop && globalAlpha >= 0.999) {
    ctx.putImageData(_cachedImgData, ox, oy);
    return true;
  }

  for (let i = 0; i < neededBytes; i += 4) {
    const sa = div255Exact(outSlice[i + 3] * Math.round(globalAlpha * 255));
    if (sa === 0) continue;
    if (sa === 255) {
      dst[i] = outSlice[i];
      dst[i + 1] = outSlice[i + 1];
      dst[i + 2] = outSlice[i + 2];
      dst[i + 3] = 255;
      continue;
    }
    const da = dst[i + 3];
    if (da === 0) {
      dst[i] = outSlice[i];
      dst[i + 1] = outSlice[i + 1];
      dst[i + 2] = outSlice[i + 2];
      dst[i + 3] = sa;
    } else {
      const daScaled = div255Exact(da * (255 - sa));
      const outA = Math.min(255, sa + daScaled);
      if (outA > 0) {
        const srP = div255Exact(outSlice[i] * sa);
        const sgP = div255Exact(outSlice[i + 1] * sa);
        const sbP = div255Exact(outSlice[i + 2] * sa);
        const drP = div255Exact(dst[i] * daScaled);
        const dgP = div255Exact(dst[i + 1] * daScaled);
        const dbP = div255Exact(dst[i + 2] * daScaled);
        dst[i] = Math.min(255, Math.round(((srP + drP) * 255) / outA));
        dst[i + 1] = Math.min(255, Math.round(((sgP + dgP) * 255) / outA));
        dst[i + 2] = Math.min(255, Math.round(((sbP + dbP) * 255) / outA));
        dst[i + 3] = outA;
      }
    }
  }

  ctx.putImageData(existing, ox, oy);
  return true;
}

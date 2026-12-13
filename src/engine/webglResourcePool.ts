/**
 * INKTROPE V4/Faz 2 — Atomic `GpuCharacterHandle` VRAM Pool, 36-Slot WeakRef LRU & FinalizationRegistry
 * -----------------------------------------------------------------------------------------------------
 * Manages per-character WebGL2 GPU resources as a single atomic unit (`GpuCharacterHandle`):
 *  - L1 (64 B/v: `loc 0..5, 8`) / L2 (80 B/v: `+ loc 6, 7`) + optional K=8 (`loc 9, 10`) static VBO
 *  - Conditional dynamic crease-untangle VBO (`loc 11` `a_untangleDelta` `vec2`, gated by `FR-02`)
 *  - Dual VAOs (`vaoNormal` + `vaoMirrored`) bound in O(1) via `gl.bindVertexArray` (`vertexAttribIPointer` on `loc 3, 4, 8, 10`)
 *  - Premultiplied `RGBA8` character color texture (`u_tex` `UNIT 0`, 100% unmodified `srcRgba`) +
 *    Voronoi-extrapolated 2.5D normal texture (`u_normalTex` `UNIT 1`, from iris/Mod-D-cleaned scratch or flat mechanical)
 *  - `u_faceMorphTex` (`RGBA16F` `UNIT 5`) + `u_faceAuxAtlas` (`RGBA8` `UNIT 8`, `256x128` or `512x256` premul)
 *  - Single `SocketMiniAtlas` texture + dedicated `vaoSocket` (`vboSocket`) for `Pass 0` socket backing
 *  - Deterministic reclamation via `FinalizationRegistry` (with zero back-reference to `mesh`!)
 *    + `MAX_GPU_CHARACTER_HANDLES = 36` LRU cap + explicit `trimIdleGpuCharacterHandles` /
 *      `trimIdleGpuCharacterHandlesByAgeMs`.
 */

import { computeDepthAndNormalRGBA } from './normalMapEngine';
import {
  CREASE_JOINT_PAIRS,
  RENDER_PARITY_SPEC,
  SQUASH_SPEC,
  evaluateCreaseVolumeBulge2D,
  evaluatePolarCoRPoint2D,
  getCanvasRevision,
  premultiplyRgbaBytes,
  quantizeParityShadeByte,
  resolveDistalHingePivotUV,
  unwrapAngleNear,
  type GpuBoneTransform2D,
} from './renderParitySpec';
import type { ConformingSkinnedMesh } from './conformingMeshEngine';
import type { FaceAuxAtlasData } from './eyeLayerInpaint';
import type { IboZSliceDescriptor } from './dynamicZLayering';

/** L1 interleaved static vertex stride (`loc 0..5, 8` = 64 bytes/vertex) */
export const STATIC_GPU_VERTEX_STRIDE_L1_BYTES = 64;
/** L2 interleaved static vertex stride (`loc 0..5, 8, 6, 7` = 80 bytes/vertex) */
export const STATIC_GPU_VERTEX_STRIDE_L2_BYTES = 80;
/** Optional K=8 secondary skinning extra stride (`loc 9 a_weights2` 16 B + `loc 10 a_joints2` 8 B = 24 B) */
export const STATIC_GPU_K8_EXTRA_BYTES = 24;
/** Canonical default static vertex stride (L1 64 bytes/vertex) */
export const STATIC_GPU_VERTEX_STRIDE_BYTES = STATIC_GPU_VERTEX_STRIDE_L1_BYTES;

/** Computes interleaved static VBO stride in bytes for `(isLevel2, useK8)` */
export function getStaticVertexStrideBytes(isLevel2 = false, useK8 = false): number {
  return (
    (isLevel2 ? STATIC_GPU_VERTEX_STRIDE_L2_BYTES : STATIC_GPU_VERTEX_STRIDE_L1_BYTES) +
    (useK8 ? STATIC_GPU_K8_EXTRA_BYTES : 0)
  );
}

/** Maximum resident character GPU handles before LRU eviction frees oldest VRAM allocations */
export const MAX_GPU_CHARACTER_HANDLES = 36;

/** Attribute locations shared across `#version 300 es` GPU skinning VAO layouts (12 <= 16 WebGL2 max) */
export const GPU_SKIN_ATTR = {
  REST_UV: 0,
  COR_UV: 1,
  WEIGHTS: 2,
  JOINTS: 3,
  REGION_FLAGS: 4,
  PSD_DATA: 5,
  SMOOTH_NORMAL: 6,
  RELIEF_META: 7,
  FACE_META: 8,
  WEIGHTS2: 9,
  JOINTS2: 10,
  UNTANGLE_DELTA: 11,
} as const;

/** Attribute locations for `Pass 0` `SocketMiniAtlas` VAO (`20 bytes/vertex`) */
export const SOCKET_ATLAS_ATTR = {
  REST_UV: 0,
  ATLAS_UV: 1,
  BONE_IDX: 2,
} as const;

export const SOCKET_VERTEX_STRIDE_BYTES = 20;

export interface CharacterSourcePixelOptions {
  /** Optional iris & Mod-D cleaned scratch RGBA used ONLY for `u_normalTex` (`FC-03`) */
  normalMapScratchRgba?: Uint8ClampedArray | null;
  /** When true, generates flat `[128, 128, 255, 255]` normals on opaque pixels (`A3` mechanical) */
  isRigidMechanical?: boolean;
}

export interface CachedCharacterSourcePixels {
  w: number;
  h: number;
  rev: number;
  /** Raw straight RGBA bytes from `sourceCanvas` (100% unmodified) */
  srcRgba: Uint8ClampedArray;
  /** Deterministic `div255Exact` premultiplied RGBA8 bytes shared by WebGL2 `u_tex` & CPU Scanline */
  premulRgba: Uint8Array;
  /** Voronoi-extrapolated straight RGB normal map (`alpha=0` exterior preserves contour RGB!) */
  normalRgba: Uint8ClampedArray;
}

const _sourcePixelsCache = new WeakMap<HTMLCanvasElement, CachedCharacterSourcePixels>();
const _mechanicalPixelsCache = new WeakMap<HTMLCanvasElement, CachedCharacterSourcePixels>();
const _scratchNormalCache = new WeakMap<
  Uint8ClampedArray,
  { w: number; h: number; rev: number; normalRgba: Uint8ClampedArray }
>();
const _miniAtlasPremulCache = new WeakMap<object, Uint8Array>();

function buildFlatMechanicalNormalRgba(
  srcRgba: Uint8ClampedArray,
  sw: number,
  sh: number
): Uint8ClampedArray {
  const totalBytes = sw * sh * 4;
  const out = new Uint8ClampedArray(totalBytes);
  const discardByte = RENDER_PARITY_SPEC.ALPHA_DISCARD_BYTE;
  for (let o = 0; o + 3 < totalBytes; o += 4) {
    out[o] = 128;
    out[o + 1] = 128;
    out[o + 2] = 255;
    out[o + 3] = srcRgba[o + 3] >= discardByte ? 255 : 0;
  }
  return out;
}

/**
 * Extracts and caches straight RGBA, deterministic premultiplied RGBA8 (`u_tex`), and 2.5D Voronoi
 * normal map (`u_normalTex`) for `sourceCanvas`, invalidating automatically whenever dimensions or
 * `getCanvasRevision` change.
 *
 * `FC-03`: `premulRgba` (`u_tex` `UNIT 0`) is ALWAYS built from 100% unmodified `srcRgba`, while
 * `normalRgba` (`u_normalTex` `UNIT 1`) uses `opts.normalMapScratchRgba` (when provided) or flat
 * `[128, 128, 255, 255]` on opaque pixels when `opts.isRigidMechanical` is true.
 */
export function getOrComputeCharacterSourcePixels(
  sourceCanvas: HTMLCanvasElement,
  opts?: CharacterSourcePixelOptions
): CachedCharacterSourcePixels | null {
  const sw = sourceCanvas.width | 0;
  const sh = sourceCanvas.height | 0;
  if (sw < 2 || sh < 2) return null;

  const rev = getCanvasRevision(sourceCanvas);
  let baseEntry = _sourcePixelsCache.get(sourceCanvas);

  if (!baseEntry || baseEntry.w !== sw || baseEntry.h !== sh || baseEntry.rev !== rev) {
    let sctx: CanvasRenderingContext2D | null = null;
    try {
      sctx =
        sourceCanvas.getContext('2d', { willReadFrequently: true }) ??
        sourceCanvas.getContext('2d');
    } catch {
      sctx = null;
    }
    if (!sctx || typeof sctx.getImageData !== 'function') return null;

    let srcRgba: Uint8ClampedArray;
    try {
      srcRgba = sctx.getImageData(0, 0, sw, sh).data;
    } catch {
      return null;
    }

    const premulRgba = premultiplyRgbaBytes(srcRgba);
    const hasCustomNormal =
      Boolean(opts?.isRigidMechanical) ||
      Boolean(opts?.normalMapScratchRgba && opts.normalMapScratchRgba.length >= sw * sh * 4);
    const normalRgba = hasCustomNormal
      ? new Uint8ClampedArray(0)
      : computeDepthAndNormalRGBA(srcRgba, sw, sh).normalRgba;

    baseEntry = {
      w: sw,
      h: sh,
      rev,
      srcRgba,
      premulRgba,
      normalRgba,
    };
    _sourcePixelsCache.set(sourceCanvas, baseEntry);
  }

  if (opts?.isRigidMechanical) {
    const mechCached = _mechanicalPixelsCache.get(sourceCanvas);
    if (mechCached && mechCached.w === sw && mechCached.h === sh && mechCached.rev === rev) {
      return mechCached;
    }
    const mechEntry: CachedCharacterSourcePixels = {
      w: sw,
      h: sh,
      rev,
      srcRgba: baseEntry.srcRgba,
      premulRgba: baseEntry.premulRgba,
      normalRgba: buildFlatMechanicalNormalRgba(baseEntry.srcRgba, sw, sh),
    };
    _mechanicalPixelsCache.set(sourceCanvas, mechEntry);
    return mechEntry;
  }

  const scratch = opts?.normalMapScratchRgba;
  if (scratch && scratch.length >= sw * sh * 4) {
    let cachedScratch = _scratchNormalCache.get(scratch);
    if (
      !cachedScratch ||
      cachedScratch.w !== sw ||
      cachedScratch.h !== sh ||
      cachedScratch.rev !== rev
    ) {
      const { normalRgba } = computeDepthAndNormalRGBA(scratch, sw, sh);
      cachedScratch = { w: sw, h: sh, rev, normalRgba };
      _scratchNormalCache.set(scratch, cachedScratch);
    }
    return {
      w: sw,
      h: sh,
      rev,
      srcRgba: baseEntry.srcRgba,
      premulRgba: baseEntry.premulRgba,
      normalRgba: cachedScratch.normalRgba,
    };
  }

  if (baseEntry.normalRgba.length < sw * sh * 4) {
    baseEntry = {
      ...baseEntry,
      normalRgba: computeDepthAndNormalRGBA(baseEntry.srcRgba, sw, sh).normalRgba,
    };
    _sourcePixelsCache.set(sourceCanvas, baseEntry);
  }
  return baseEntry;
}

export function getOrComputeMiniAtlasPremulBytes(
  atlasObj: { atlasRgba: Uint8ClampedArray; atlasW: number; atlasH: number }
): Uint8Array {
  let cached = _miniAtlasPremulCache.get(atlasObj);
  if (!cached) {
    cached = premultiplyRgbaBytes(atlasObj.atlasRgba);
    _miniAtlasPremulCache.set(atlasObj, cached);
  }
  return cached;
}

/**
 * Raw GL object token stored inside `FinalizationRegistry` and LRU records.
 * CRITICAL: Holds ZERO reference to `ConformingSkinnedMesh` or `HTMLCanvasElement`,
 * guaranteeing that `WeakMap` + `FinalizationRegistry` never prevent garbage collection!
 */
interface RawGlCleanupToken {
  gl: WebGL2RenderingContext;
  contextEpoch: number;
  disposed: boolean;
  texColor: WebGLTexture | null;
  texNormal: WebGLTexture | null;
  texSocketAtlas: WebGLTexture | null;
  texFaceMorph: WebGLTexture | null;
  texFaceAuxAtlas: WebGLTexture | null;
  vboStatic: WebGLBuffer | null;
  vboUntangle: WebGLBuffer | null;
  vboSocket: WebGLBuffer | null;
  iboNormal: WebGLBuffer | null;
  iboMirrored: WebGLBuffer | null;
  iboSocket: WebGLBuffer | null;
  vaoNormal: WebGLVertexArrayObject | null;
  vaoMirrored: WebGLVertexArrayObject | null;
  vaoSocket: WebGLVertexArrayObject | null;
}

export interface GpuCharacterHandle {
  readonly contextEpoch: number;
  sourceCanvas: HTMLCanvasElement;
  sourceW: number;
  sourceH: number;
  sourceRev: number;
  vertexCount: number;
  indexCount: number;
  indexType: number;
  socketIndexCount: number;
  isLevel2: boolean;
  useK8: boolean;
  staticVertexStrideBytes: number;
  shoulderPivotsUV: Float32Array; // [shLU, shLV, shRU, shRV]
  lastUsedFrame: number;
  lastUsedMs: number;
  untangleZeroed: boolean;
  faceMorphTexW: number;
  faceMorphTexH: number;
  faceMorphRowsPerChannel: number;
  faceAuxAtlasW: number;
  faceAuxAtlasH: number;
  faceAuxDirty: boolean;
  eyeIrisAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array];
  eyeScleraAtlasRect: [Float32Array, Float32Array, Float32Array, Float32Array];
  mouthCavAtlasRect: Float32Array;
  iboSliceOffsets?: IboZSliceDescriptor[];
  texColor: WebGLTexture;
  texNormal: WebGLTexture;
  texSocketAtlas: WebGLTexture | null;
  texFaceMorph: WebGLTexture | null;
  texFaceAuxAtlas: WebGLTexture | null;
  vboStatic: WebGLBuffer;
  vboUntangle: WebGLBuffer;
  vboSocket: WebGLBuffer | null;
  iboNormal: WebGLBuffer;
  iboMirrored: WebGLBuffer;
  iboSocket: WebGLBuffer | null;
  vaoNormal: WebGLVertexArrayObject;
  vaoMirrored: WebGLVertexArrayObject;
  vaoSocket: WebGLVertexArrayObject | null;
  /** Internal tracking for `u_normalTex` & `u_faceAuxAtlas` incremental sync */
  _normalScratchRef: Uint8ClampedArray | null;
  _isRigidMechanical: boolean;
  _faceAuxAtlasRef: FaceAuxAtlasData | null;
  /** Internal cleanup token shared with FinalizationRegistry */
  readonly _cleanup: RawGlCleanupToken;
}

interface LruSlot {
  meshRef: WeakRef<ConformingSkinnedMesh>;
  handle: GpuCharacterHandle;
}

let _activeEpochRef = 0;

function destroyRawGlToken(token: RawGlCleanupToken): void {
  if (token.disposed) return;
  token.disposed = true;
  const { gl } = token;
  // Skip delete calls on superseded lost contexts to avoid cross-epoch WebGL warnings
  if (token.contextEpoch !== _activeEpochRef) return;
  try {
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return;
    if (token.vaoNormal) gl.deleteVertexArray(token.vaoNormal);
    if (token.vaoMirrored) gl.deleteVertexArray(token.vaoMirrored);
    if (token.vaoSocket) gl.deleteVertexArray(token.vaoSocket);
    if (token.vboStatic) gl.deleteBuffer(token.vboStatic);
    if (token.vboUntangle) gl.deleteBuffer(token.vboUntangle);
    if (token.vboSocket) gl.deleteBuffer(token.vboSocket);
    if (token.iboNormal) gl.deleteBuffer(token.iboNormal);
    if (token.iboMirrored) gl.deleteBuffer(token.iboMirrored);
    if (token.iboSocket) gl.deleteBuffer(token.iboSocket);
    if (token.texColor) gl.deleteTexture(token.texColor);
    if (token.texNormal) gl.deleteTexture(token.texNormal);
    if (token.texSocketAtlas) gl.deleteTexture(token.texSocketAtlas);
    if (token.texFaceMorph) gl.deleteTexture(token.texFaceMorph);
    if (token.texFaceAuxAtlas) gl.deleteTexture(token.texFaceAuxAtlas);
  } catch {
    // Ignore context-loss teardown errors
  }
}

const _handleMap = new WeakMap<ConformingSkinnedMesh, GpuCharacterHandle>();
const _lruList: LruSlot[] = [];

const _finalizer: FinalizationRegistry<RawGlCleanupToken> | null =
  typeof FinalizationRegistry !== 'undefined'
    ? new FinalizationRegistry<RawGlCleanupToken>((token) => {
        destroyRawGlToken(token);
        for (let i = _lruList.length - 1; i >= 0; i--) {
          if (_lruList[i].handle._cleanup === token || _lruList[i].handle._cleanup.disposed) {
            _lruList.splice(i, 1);
          }
        }
      })
    : null;

export function syncResourcePoolContextEpoch(epoch: number): void {
  if (_activeEpochRef !== epoch) {
    // Mark all handles from older epochs disposed without calling GL deletes on lost handles
    for (let i = _lruList.length - 1; i >= 0; i--) {
      const slot = _lruList[i];
      if (slot.handle.contextEpoch !== epoch) {
        slot.handle._cleanup.disposed = true;
        const m = slot.meshRef.deref();
        if (m) {
          _handleMap.delete(m);
          _finalizer?.unregister(slot.handle._cleanup);
        }
        _lruList.splice(i, 1);
      }
    }
    _activeEpochRef = epoch;
  }
}

export function disposeGpuCharacterHandle(
  mesh: ConformingSkinnedMesh | undefined,
  handle: GpuCharacterHandle
): void {
  _finalizer?.unregister(handle._cleanup);
  destroyRawGlToken(handle._cleanup);
  if (mesh && _handleMap.get(mesh) === handle) {
    _handleMap.delete(mesh);
  }
  for (let i = _lruList.length - 1; i >= 0; i--) {
    if (_lruList[i].handle === handle || _lruList[i].handle._cleanup.disposed) {
      _lruList.splice(i, 1);
    }
  }
}

/**
 * Deterministically releases GPU character handles unused for more than `keepRecentFrames` frames
 * (pass `0` to release all currently cached character handles while preserving renderer shaders/FBO).
 */
export function trimIdleGpuCharacterHandles(
  currentFrame: number,
  keepRecentFrames = 0
): number {
  let freed = 0;
  for (let i = _lruList.length - 1; i >= 0; i--) {
    const slot = _lruList[i];
    const mesh = slot.meshRef.deref();
    if (!mesh || slot.handle._cleanup.disposed) {
      _finalizer?.unregister(slot.handle._cleanup);
      destroyRawGlToken(slot.handle._cleanup);
      _lruList.splice(i, 1);
      freed++;
      continue;
    }
    const ageFrames = currentFrame - slot.handle.lastUsedFrame;
    if (keepRecentFrames <= 0 || ageFrames > keepRecentFrames) {
      disposeGpuCharacterHandle(mesh, slot.handle);
      freed++;
    }
  }
  return freed;
}

/**
 * Deterministically releases GPU character handles idle for at least `maxIdleMs` milliseconds
 * (`maxIdleMs <= 0` immediately purges 100% of cached character GPU handles — `VETO-S3-11`, `VETO-S2-12`).
 */
export function trimIdleGpuCharacterHandlesByAgeMs(maxIdleMs = 2500): number {
  const now = Date.now();
  let freed = 0;
  for (let i = _lruList.length - 1; i >= 0; i--) {
    const slot = _lruList[i];
    const mesh = slot.meshRef.deref();
    if (!mesh || slot.handle._cleanup.disposed) {
      _finalizer?.unregister(slot.handle._cleanup);
      destroyRawGlToken(slot.handle._cleanup);
      _lruList.splice(i, 1);
      freed++;
      continue;
    }
    if (maxIdleMs <= 0 || now - slot.handle.lastUsedMs >= maxIdleMs) {
      disposeGpuCharacterHandle(mesh, slot.handle);
      freed++;
    }
  }
  return freed;
}

export function getActiveGpuCharacterHandleCount(): number {
  let live = 0;
  for (let i = _lruList.length - 1; i >= 0; i--) {
    const m = _lruList[i].meshRef.deref();
    if (!m || _lruList[i].handle._cleanup.disposed) {
      _lruList.splice(i, 1);
    } else {
      live++;
    }
  }
  return live;
}

function createRgba8TextureFromBytes(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
  bytes: Uint8Array | Uint8ClampedArray
): WebGLTexture | null {
  const tex = gl.createTexture();
  if (!tex) return null;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const view =
    bytes instanceof Uint8Array
      ? bytes
      : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, view);
  return tex;
}

function updateRgba8TextureFromBytes(
  gl: WebGL2RenderingContext,
  tex: WebGLTexture,
  width: number,
  height: number,
  bytes: Uint8Array | Uint8ClampedArray,
  sameDims: boolean
): void {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const view =
    bytes instanceof Uint8Array
      ? bytes
      : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (sameDims) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, view);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, view);
  }
}

export interface GpuCharacterHandleOptions {
  isLevel2?: boolean;
  useK8?: boolean;
  morphTexFloat32?: Float32Array | null;
  morphTexW?: number;
  morphTexH?: number;
  morphRowsPerChannel?: number;
}

function emptyRect(): Float32Array {
  return new Float32Array([0, 0, 0, 0]);
}

function copyRectInto(dst: Float32Array, src?: Float32Array | null): void {
  if (!src || src.length < 4) {
    dst[0] = 0;
    dst[1] = 0;
    dst[2] = 0;
    dst[3] = 0;
    return;
  }
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
  dst[3] = src[3];
}

/**
 * Builds an interleaved static GPU skinning VBO (`64 B/v` L1, `80 B/v` L2, `+ 24 B/v` optional K=8):
 *  - `loc 0` (`0..8`):   `a_restUV` (`vec2 f32`)
 *  - `loc 1` (`8..16`):  `a_corUV` (`vec2 f32`)
 *  - `loc 2` (`16..32`): `a_weights` (`vec4 f32`)
 *  - `loc 3` (`32..40`): `a_joints` (`uvec4 u16`, clamped `<= boneCount - 1`)
 *  - `loc 4` (`40..44`): `a_regionAndFlags` (`uvec4 u8`)
 *  - `loc 5` (`44..60`): `a_psdData` (`vec4 f32`: `[rEdtIso, signedBellWeight, nPerpRestX, nPerpRestY]`)
 *  - `loc 8` (`60..64`): `a_faceMeta` (`uvec2 u16`: `[headVertIdPlus1, facePartRole 0..7]`) — L1 ends @ `64 B`
 *  - `loc 6` (`64..76`, L2): `a_smoothNormal` (`vec3 f32`)
 *  - `loc 7` (`76..80`, L2): `a_reliefMeta` (`vec4 unorm8`: `[reliefZ, alphaFace, shadowBias, hullWidth]`) — L2 ends @ `80 B`
 *  - `loc 9` (`k8Base..+16`, K=8): `a_weights2` (`vec4 f32`)
 *  - `loc 10` (`k8Base+16..+24`, K=8): `a_joints2` (`uvec4 u16`, clamped `<= boneCount - 1`)
 */
export function buildStaticVertexBuffer(
  mesh: ConformingSkinnedMesh,
  isLevel2 = false,
  useK8 = false
): ArrayBuffer {
  const vCount = mesh.vertexCount;
  const stride = getStaticVertexStrideBytes(isLevel2, useK8);
  const raw = new ArrayBuffer(vCount * stride);
  const dv = new DataView(raw);

  const restUV = mesh.restUV;
  const corUV = mesh.corUV;
  const hasCor = Boolean(corUV && corUV.length >= vCount * 2);
  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const shN = mesh.vertexShade;
  const shM = mesh.vertexShadeMirrored ?? shN;
  const vReg = mesh.vertexRegion;
  const bones = mesh.bones;
  const maxJointIdx = bones && bones.length > 0 ? bones.length - 1 : 20;

  const psdData = mesh.psdDataFloat32;
  const hasPsd = Boolean(psdData && psdData.length >= vCount * 4);
  const faceMeta = mesh.faceMetaUint16;
  const hasFaceMeta = Boolean(faceMeta && faceMeta.length >= vCount * 2);

  const bIdx2 = mesh.boneIndices2;
  const bWt2 = mesh.boneWeights2;
  const hasK8Data = Boolean(
    useK8 && bIdx2 && bWt2 && bIdx2.length >= vCount * 4 && bWt2.length >= vCount * 4
  );
  const k8BaseOffset = isLevel2
    ? STATIC_GPU_VERTEX_STRIDE_L2_BYTES
    : STATIC_GPU_VERTEX_STRIDE_L1_BYTES;

  const isSpineBone = (b: number): boolean =>
    b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15;

  for (let vi = 0; vi < vCount; vi++) {
    const baseByte = vi * stride;
    const u2 = vi * 2;
    const u4 = vi * 4;

    const u = restUV[u2];
    const v = restUV[u2 + 1];
    const rawB0 = bIdx[u4];
    const rawB1 = bIdx[u4 + 1];
    const rawB2 = bIdx[u4 + 2];
    const rawB3 = bIdx[u4 + 3];
    const b0 = rawB0 < maxJointIdx ? rawB0 : maxJointIdx;
    const b1 = rawB1 < maxJointIdx ? rawB1 : maxJointIdx;
    const b2 = rawB2 < maxJointIdx ? rawB2 : maxJointIdx;
    const b3 = rawB3 < maxJointIdx ? rawB3 : maxJointIdx;
    const w0 = bWt[u4];
    const w1 = bWt[u4 + 1];
    const w2 = bWt[u4 + 2];
    const w3 = bWt[u4 + 3];

    let cU = hasCor ? corUV![u2] : -1;
    let cV = hasCor ? corUV![u2 + 1] : -1;
    let validCor = cU >= -0.5;
    if (!validCor && w0 < 0.999999 && w1 > 1e-6 && bones.length > 0) {
      const fb = resolveDistalHingePivotUV(bones, b0, b1);
      if (fb) {
        cU = fb.x;
        cV = fb.y;
        validCor = true;
      }
    }

    // Shoulder-pivot Polar CoR flag (0 = none, 1 = left shoulder, 2 = right shoulder)
    let shoulderFlag = 0;
    if (!validCor && bones.length > 5) {
      let hasSpine = false;
      let armL = 0;
      let armR = 0;
      for (let k = 0; k < 4; k++) {
        const bw = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
        if (bw <= 1e-6) continue;
        const bi = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
        if (isSpineBone(bi)) hasSpine = true;
        if (bi === 3 || bi === 4) armL += bw;
        else if (bi === 5 || bi === 6) armR += bw;
      }
      if (hasSpine && (armL > 0.005 || armR > 0.005)) {
        shoulderFlag = armL >= armR ? 1 : 2;
      }
    }

    // Offset 0..8: a_restUV (2 x float32)
    dv.setFloat32(baseByte + 0, u, true);
    dv.setFloat32(baseByte + 4, v, true);
    // Offset 8..16: a_corUV (2 x float32)
    dv.setFloat32(baseByte + 8, validCor ? cU : -1.0, true);
    dv.setFloat32(baseByte + 12, validCor ? cV : -1.0, true);
    // Offset 16..32: a_weights (4 x float32)
    dv.setFloat32(baseByte + 16, w0, true);
    dv.setFloat32(baseByte + 20, w1, true);
    dv.setFloat32(baseByte + 24, w2, true);
    dv.setFloat32(baseByte + 28, w3, true);
    // Offset 32..40: a_joints (4 x uint16, clamped <= boneCount - 1)
    dv.setUint16(baseByte + 32, b0 & 0xffff, true);
    dv.setUint16(baseByte + 34, b1 & 0xffff, true);
    dv.setUint16(baseByte + 36, b2 & 0xffff, true);
    dv.setUint16(baseByte + 38, b3 & 0xffff, true);
    // Offset 40..44: a_regionAndFlags (4 x uint8)
    dv.setUint8(baseByte + 40, (vReg ? vReg[vi] : 0) & 0xff);
    dv.setUint8(baseByte + 41, shoulderFlag & 0xff);
    dv.setUint8(baseByte + 42, quantizeParityShadeByte(shN ? shN[vi] : 1.0));
    dv.setUint8(baseByte + 43, quantizeParityShadeByte(shM ? shM[vi] : 1.0));

    // Offset 44..60: a_psdData (4 x float32)
    if (hasPsd) {
      dv.setFloat32(baseByte + 44, psdData![u4], true);
      dv.setFloat32(baseByte + 48, psdData![u4 + 1], true);
      dv.setFloat32(baseByte + 52, psdData![u4 + 2], true);
      dv.setFloat32(baseByte + 56, psdData![u4 + 3], true);
    } else {
      dv.setFloat32(baseByte + 44, 0, true);
      dv.setFloat32(baseByte + 48, 0, true);
      dv.setFloat32(baseByte + 52, 0, true);
      dv.setFloat32(baseByte + 56, 0, true);
    }

    // Offset 60..64: a_faceMeta (uvec2 u16: [headVertIdPlus1, facePartRole 0..7])
    const headVertIdPlus1 = hasFaceMeta ? faceMeta![u2] & 0xffff : 0;
    const facePartRole = hasFaceMeta ? Math.min(7, faceMeta![u2 + 1] & 0xffff) : 0;
    dv.setUint16(baseByte + 60, headVertIdPlus1, true);
    dv.setUint16(baseByte + 62, facePartRole, true);

    if (isLevel2) {
      // Offset 64..76: a_smoothNormal (vec3 f32)
      dv.setFloat32(baseByte + 64, 0, true);
      dv.setFloat32(baseByte + 68, 0, true);
      dv.setFloat32(baseByte + 72, 1, true);
      // Offset 76..80: a_reliefMeta (vec4 unorm8: [reliefZ, alphaFace, shadowBias, hullWidth])
      const isBackShell = facePartRole === 5;
      dv.setUint8(baseByte + 76, isBackShell ? 0 : 128);
      dv.setUint8(baseByte + 77, 255);
      dv.setUint8(baseByte + 78, 128);
      dv.setUint8(baseByte + 79, 128);
    }

    if (useK8) {
      const k8Off = baseByte + k8BaseOffset;
      if (hasK8Data) {
        const kb0 = bIdx2![u4];
        const kb1 = bIdx2![u4 + 1];
        const kb2 = bIdx2![u4 + 2];
        const kb3 = bIdx2![u4 + 3];
        dv.setFloat32(k8Off + 0, bWt2![u4], true);
        dv.setFloat32(k8Off + 4, bWt2![u4 + 1], true);
        dv.setFloat32(k8Off + 8, bWt2![u4 + 2], true);
        dv.setFloat32(k8Off + 12, bWt2![u4 + 3], true);
        dv.setUint16(k8Off + 16, (kb0 < maxJointIdx ? kb0 : maxJointIdx) & 0xffff, true);
        dv.setUint16(k8Off + 18, (kb1 < maxJointIdx ? kb1 : maxJointIdx) & 0xffff, true);
        dv.setUint16(k8Off + 20, (kb2 < maxJointIdx ? kb2 : maxJointIdx) & 0xffff, true);
        dv.setUint16(k8Off + 22, (kb3 < maxJointIdx ? kb3 : maxJointIdx) & 0xffff, true);
      } else {
        dv.setFloat32(k8Off + 0, 0, true);
        dv.setFloat32(k8Off + 4, 0, true);
        dv.setFloat32(k8Off + 8, 0, true);
        dv.setFloat32(k8Off + 12, 0, true);
        dv.setUint16(k8Off + 16, 0, true);
        dv.setUint16(k8Off + 18, 0, true);
        dv.setUint16(k8Off + 20, 0, true);
        dv.setUint16(k8Off + 22, 0, true);
      }
    }
  }

  return raw;
}

/** Backward-compatible wrapper returning L1 static vertex buffer (`buildStaticVertexBuffer(mesh)`) */
export function buildStatic44ByteVertexBuffer(mesh: ConformingSkinnedMesh): ArrayBuffer {
  return buildStaticVertexBuffer(mesh, false, false);
}

/**
 * Toggles conditional `loc 11` (`a_untangleDelta`) on an already-bound or specified VAO (`FR-02`).
 * When inactive (`false`), disables attrib array 11 and sets constant `(0, 0)`.
 */
export function setVaoUntangleAttributeActive(
  gl: WebGL2RenderingContext,
  vao: WebGLVertexArrayObject | null,
  vboUntangle: WebGLBuffer,
  active: boolean
): void {
  if (vao) gl.bindVertexArray(vao);
  if (active) {
    gl.bindBuffer(gl.ARRAY_BUFFER, vboUntangle);
    gl.enableVertexAttribArray(GPU_SKIN_ATTR.UNTANGLE_DELTA);
    gl.vertexAttribPointer(GPU_SKIN_ATTR.UNTANGLE_DELTA, 2, gl.FLOAT, false, 8, 0);
  } else {
    if (typeof gl.disableVertexAttribArray === 'function') {
      gl.disableVertexAttribArray(GPU_SKIN_ATTR.UNTANGLE_DELTA);
    }
    if (typeof gl.vertexAttrib2f === 'function') {
      gl.vertexAttrib2f(GPU_SKIN_ATTR.UNTANGLE_DELTA, 0, 0);
    }
  }
  if (vao) gl.bindVertexArray(null);
}

export function bindStaticGpuSkinVaoAttributes(
  gl: WebGL2RenderingContext,
  vao: WebGLVertexArrayObject,
  vboStatic: WebGLBuffer,
  vboUntangle: WebGLBuffer,
  ibo: WebGLBuffer,
  isLevel2 = false,
  useK8 = false,
  untangleActive = false
): void {
  const stride = getStaticVertexStrideBytes(isLevel2, useK8);
  gl.bindVertexArray(vao);

  gl.bindBuffer(gl.ARRAY_BUFFER, vboStatic);
  gl.enableVertexAttribArray(GPU_SKIN_ATTR.REST_UV);
  gl.vertexAttribPointer(GPU_SKIN_ATTR.REST_UV, 2, gl.FLOAT, false, stride, 0);

  gl.enableVertexAttribArray(GPU_SKIN_ATTR.COR_UV);
  gl.vertexAttribPointer(GPU_SKIN_ATTR.COR_UV, 2, gl.FLOAT, false, stride, 8);

  gl.enableVertexAttribArray(GPU_SKIN_ATTR.WEIGHTS);
  gl.vertexAttribPointer(GPU_SKIN_ATTR.WEIGHTS, 4, gl.FLOAT, false, stride, 16);

  // Integer attributes strictly bound via vertexAttribIPointer (`FC-04`)
  gl.enableVertexAttribArray(GPU_SKIN_ATTR.JOINTS);
  gl.vertexAttribIPointer(GPU_SKIN_ATTR.JOINTS, 4, gl.UNSIGNED_SHORT, stride, 32);

  gl.enableVertexAttribArray(GPU_SKIN_ATTR.REGION_FLAGS);
  gl.vertexAttribIPointer(GPU_SKIN_ATTR.REGION_FLAGS, 4, gl.UNSIGNED_BYTE, stride, 40);

  gl.enableVertexAttribArray(GPU_SKIN_ATTR.PSD_DATA);
  gl.vertexAttribPointer(GPU_SKIN_ATTR.PSD_DATA, 4, gl.FLOAT, false, stride, 44);

  gl.enableVertexAttribArray(GPU_SKIN_ATTR.FACE_META);
  gl.vertexAttribIPointer(GPU_SKIN_ATTR.FACE_META, 2, gl.UNSIGNED_SHORT, stride, 60);

  if (isLevel2) {
    gl.enableVertexAttribArray(GPU_SKIN_ATTR.SMOOTH_NORMAL);
    gl.vertexAttribPointer(GPU_SKIN_ATTR.SMOOTH_NORMAL, 3, gl.FLOAT, false, stride, 64);

    gl.enableVertexAttribArray(GPU_SKIN_ATTR.RELIEF_META);
    gl.vertexAttribPointer(GPU_SKIN_ATTR.RELIEF_META, 4, gl.UNSIGNED_BYTE, true, stride, 76);
  } else if (typeof gl.disableVertexAttribArray === 'function') {
    gl.disableVertexAttribArray(GPU_SKIN_ATTR.SMOOTH_NORMAL);
    gl.disableVertexAttribArray(GPU_SKIN_ATTR.RELIEF_META);
  }

  if (useK8) {
    const k8Base = isLevel2 ? STATIC_GPU_VERTEX_STRIDE_L2_BYTES : STATIC_GPU_VERTEX_STRIDE_L1_BYTES;
    gl.enableVertexAttribArray(GPU_SKIN_ATTR.WEIGHTS2);
    gl.vertexAttribPointer(GPU_SKIN_ATTR.WEIGHTS2, 4, gl.FLOAT, false, stride, k8Base);

    gl.enableVertexAttribArray(GPU_SKIN_ATTR.JOINTS2);
    gl.vertexAttribIPointer(GPU_SKIN_ATTR.JOINTS2, 4, gl.UNSIGNED_SHORT, stride, k8Base + 16);
  } else {
    if (typeof gl.disableVertexAttribArray === 'function') {
      gl.disableVertexAttribArray(GPU_SKIN_ATTR.WEIGHTS2);
      gl.disableVertexAttribArray(GPU_SKIN_ATTR.JOINTS2);
    }
    if (typeof gl.vertexAttrib4f === 'function') {
      gl.vertexAttrib4f(GPU_SKIN_ATTR.WEIGHTS2, 0, 0, 0, 0);
    }
    // WebGL2 Attribute 10 (`a_joints2`) Integer Attribute Init:
    // When useK8 is false, attribute 10 is disabled. The shader declares uvec4 a_joints2.
    // In WebGL2, if an integer attribute array is disabled and the current generic vertex attribute
    // is float (the default), glDrawElements raises GL_INVALID_OPERATION (1282).
    // Setting vertexAttribI4ui guarantees that generic attribute 10 is integer.
    if (typeof gl.vertexAttribI4ui === 'function') {
      gl.vertexAttribI4ui(GPU_SKIN_ATTR.JOINTS2, 0, 0, 0, 0);
    }
  }

  // Generic integer attribute defaults for all other integer attributes (FACE_META loc 8, JOINTS loc 3, REGION_FLAGS loc 4)
  if (typeof gl.vertexAttribI4ui === 'function') {
    gl.vertexAttribI4ui(GPU_SKIN_ATTR.FACE_META, 0, 0, 0, 0);
    gl.vertexAttribI4ui(GPU_SKIN_ATTR.JOINTS, 0, 0, 0, 0);
    gl.vertexAttribI4ui(GPU_SKIN_ATTR.REGION_FLAGS, 0, 0, 0, 0);
  }

  // Conditional `loc 11` (`a_untangleDelta`): bound at vboUntangle and disabled when inactive (`FR-02`)
  gl.bindBuffer(gl.ARRAY_BUFFER, vboUntangle);
  gl.vertexAttribPointer(GPU_SKIN_ATTR.UNTANGLE_DELTA, 2, gl.FLOAT, false, 8, 0);
  if (untangleActive) {
    gl.enableVertexAttribArray(GPU_SKIN_ATTR.UNTANGLE_DELTA);
  } else {
    if (typeof gl.disableVertexAttribArray === 'function') {
      gl.disableVertexAttribArray(GPU_SKIN_ATTR.UNTANGLE_DELTA);
    }
    if (typeof gl.vertexAttrib2f === 'function') {
      gl.vertexAttrib2f(GPU_SKIN_ATTR.UNTANGLE_DELTA, 0, 0);
    }
  }

  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bindVertexArray(null);
}

const GL_RGBA16F = 0x881a;

/**
 * Computes canonical `u_faceMorphTex` (`UNIT 5`) dimensions for `headVertexCount` (`FC-02`):
 * `texW = min(2048, max(2, N_head * 2))`, `rowsPerCh = ceil((N_head * 2) / 2048)`, `texH = 32 * rowsPerCh`.
 */
export function computeFaceMorphTextureDims(headVertexCount: number): {
  texW: number;
  rowsPerChannel: number;
  texH: number;
} {
  const nHead = Math.max(0, Math.floor(headVertexCount));
  const texW = Math.min(2048, Math.max(2, nHead * 2));
  const rowsPerChannel = Math.max(1, Math.ceil((Math.max(1, nHead) * 2) / 2048));
  const texH = 32 * rowsPerChannel;
  return { texW, rowsPerChannel, texH };
}

/**
 * Uploads or updates `u_faceMorphTex` (`RGBA16F`, `NEAREST`, `CLAMP_TO_EDGE`) on `handle.texFaceMorph`.
 */
export function syncGpuCharacterFaceMorphTexture(
  gl: WebGL2RenderingContext,
  handle: GpuCharacterHandle,
  morphTexFloat32: Float32Array,
  texW: number,
  texH: number,
  rowsPerChannel?: number
): WebGLTexture | null {
  if (handle._cleanup.disposed) return null;
  const w = Math.max(2, Math.floor(texW));
  const h = Math.max(32, Math.floor(texH));
  if (morphTexFloat32.length < w * h * 4) return null;

  let tex = handle.texFaceMorph;
  const isNew = !tex;
  if (!tex) {
    tex = gl.createTexture();
    if (!tex) return null;
    handle.texFaceMorph = tex;
    handle._cleanup.texFaceMorph = tex;
  }

  const rgba16f = (gl as unknown as { RGBA16F?: number }).RGBA16F ?? GL_RGBA16F;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  if (isNew) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }
  gl.texImage2D(gl.TEXTURE_2D, 0, rgba16f, w, h, 0, gl.RGBA, gl.FLOAT, morphTexFloat32);

  handle.faceMorphTexW = w;
  handle.faceMorphTexH = h;
  handle.faceMorphRowsPerChannel =
    rowsPerChannel !== undefined ? Math.max(1, Math.floor(rowsPerChannel)) : Math.max(1, Math.floor(h / 32));
  return tex;
}

function buildScleraAlphaZeroAtlasCopy(auxAtlas: FaceAuxAtlasData): Uint8Array {
  const copy = new Uint8Array(auxAtlas.atlasPremulRgba);
  const w = auxAtlas.atlasW;
  const h = auxAtlas.atlasH;
  for (let s = 0; s < auxAtlas.eyeScleraAtlasRect.length; s++) {
    const r = auxAtlas.eyeScleraAtlasRect[s];
    if (!r || r.length < 4 || r[2] <= 0 || r[3] <= 0) continue;
    const x0 = Math.max(0, Math.floor(r[0] * w) - 4);
    const y0 = Math.max(0, Math.floor(r[1] * h) - 4);
    const x1 = Math.min(w, Math.ceil((r[0] + r[2]) * w) + 4);
    const y1 = Math.min(h, Math.ceil((r[1] + r[3]) * h) + 4);
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const off = (row + x) * 4;
        copy[off] = 0;
        copy[off + 1] = 0;
        copy[off + 2] = 0;
        copy[off + 3] = 0;
      }
    }
  }
  return copy;
}

/**
 * Uploads or updates `u_faceAuxAtlas` (`RGBA8` premul `UNIT 8`, `UNPACK_PREMULTIPLY_ALPHA_WEBGL = 0`,
 * `LINEAR`, `CLAMP_TO_EDGE`, `256x128` or `512x256`) and syncs dynamic eye/mouth UV rects.
 * Preserves `alpha = 0` on sclera tiles when `!auxAtlas.hasScleraTiles` or `isTransparentLineart`.
 */
export function syncGpuCharacterFaceAuxAtlas(
  gl: WebGL2RenderingContext,
  handle: GpuCharacterHandle,
  auxAtlas: FaceAuxAtlasData,
  isTransparentLineart = false
): WebGLTexture | null {
  if (handle._cleanup.disposed) return null;
  const w = auxAtlas.atlasW;
  const h = auxAtlas.atlasH;
  if (w <= 0 || h <= 0 || auxAtlas.atlasPremulRgba.length < w * h * 4) return null;

  const suppressSclera = !auxAtlas.hasScleraTiles || isTransparentLineart;
  const uploadBytes = suppressSclera
    ? buildScleraAlphaZeroAtlasCopy(auxAtlas)
    : auxAtlas.atlasPremulRgba;

  let tex = handle.texFaceAuxAtlas;
  if (!tex) {
    tex = createRgba8TextureFromBytes(gl, w, h, uploadBytes);
    if (!tex) return null;
    handle.texFaceAuxAtlas = tex;
    handle._cleanup.texFaceAuxAtlas = tex;
  } else {
    const sameDims = handle.faceAuxAtlasW === w && handle.faceAuxAtlasH === h;
    updateRgba8TextureFromBytes(gl, tex, w, h, uploadBytes, sameDims);
  }

  handle.faceAuxAtlasW = w;
  handle.faceAuxAtlasH = h;
  handle.faceAuxDirty = false;
  handle._faceAuxAtlasRef = auxAtlas;
  for (let i = 0; i < 4; i++) {
    copyRectInto(handle.eyeIrisAtlasRect[i], auxAtlas.eyeIrisAtlasRect[i]);
    if (suppressSclera) {
      copyRectInto(handle.eyeScleraAtlasRect[i], null);
    } else {
      copyRectInto(handle.eyeScleraAtlasRect[i], auxAtlas.eyeScleraAtlasRect[i]);
    }
  }
  copyRectInto(handle.mouthCavAtlasRect, auxAtlas.mouthCavAtlasRect);
  return tex;
}

export function markGpuCharacterFaceAuxDirty(handle: GpuCharacterHandle): void {
  handle.faceAuxDirty = true;
}

/**
 * Updates `handle.iboSliceOffsets` (and optionally uploads dynamically Z-sorted IBO indices).
 */
export function syncGpuCharacterDynamicZOrder(
  gl: WebGL2RenderingContext | null,
  handle: GpuCharacterHandle,
  slices: readonly IboZSliceDescriptor[],
  sortedIndices?: Uint16Array | Uint32Array,
  useMirrored = false
): void {
  handle.iboSliceOffsets = slices.map((s) => ({ ...s }));
  if (gl && sortedIndices && sortedIndices.length > 0 && !handle._cleanup.disposed) {
    const targetIbo = useMirrored ? handle.iboMirrored : handle.iboNormal;
    const useU32 = handle.indexType === gl.UNSIGNED_INT || sortedIndices instanceof Uint32Array;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, targetIbo);
    gl.bufferData(
      gl.ELEMENT_ARRAY_BUFFER,
      useU32 && !(sortedIndices instanceof Uint32Array)
        ? new Uint32Array(sortedIndices)
        : sortedIndices,
      gl.DYNAMIC_DRAW
    );
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    handle.indexCount = sortedIndices.length;
  }
}

/**
 * Fetches or atomically creates the `GpuCharacterHandle` for `(mesh, sourceCanvas)` on `gl`.
 * Enforces `MAX_GPU_CHARACTER_HANDLES = 36` LRU cap and refreshes textures automatically
 * if `getCanvasRevision(sourceCanvas)` advances or `faceAuxDirty` is set.
 */
export function getOrCreateGpuCharacterHandle(
  gl: WebGL2RenderingContext,
  contextEpoch: number,
  currentFrame: number,
  sourceCanvas: HTMLCanvasElement,
  mesh: ConformingSkinnedMesh,
  opts?: GpuCharacterHandleOptions
): GpuCharacterHandle | null {
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return null;
  syncResourcePoolContextEpoch(contextEpoch);

  const normalScratch = mesh.normalMapScratchRgba ?? null;
  const isRigidMechanical = Boolean(mesh.isRigidMechanical);
  const srcPixels = getOrComputeCharacterSourcePixels(sourceCanvas, {
    normalMapScratchRgba: normalScratch,
    isRigidMechanical,
  });
  if (!srcPixels) return null;

  const isLevel2 = Boolean(opts?.isLevel2);
  const hasK8OnMesh = Boolean(
    mesh.boneIndices2 &&
      mesh.boneWeights2 &&
      mesh.boneIndices2.length >= mesh.vertexCount * 4 &&
      mesh.boneWeights2.length >= mesh.vertexCount * 4
  );
  const useK8 = Boolean(opts?.useK8 ?? hasK8OnMesh);
  const isTransparentLineart = mesh.facialProfile?.archetypeTag === 'transparent_lineart';

  const existing = _handleMap.get(mesh);
  if (existing && !existing._cleanup.disposed && existing.contextEpoch === contextEpoch) {
    existing.lastUsedFrame = currentFrame;
    existing.lastUsedMs = Date.now();

    // Touch LRU slot to MRU tail
    const idx = _lruList.findIndex((s) => s.handle === existing);
    if (idx >= 0 && idx < _lruList.length - 1) {
      const [slot] = _lruList.splice(idx, 1);
      _lruList.push(slot);
    }

    const normalModeChanged =
      existing._normalScratchRef !== normalScratch ||
      existing._isRigidMechanical !== isRigidMechanical;

    // Refresh color & normal textures in-place if sourceCanvas was edited (`bumpCanvasRevision`)
    if (
      existing.sourceCanvas !== sourceCanvas ||
      existing.sourceRev !== srcPixels.rev ||
      existing.sourceW !== srcPixels.w ||
      existing.sourceH !== srcPixels.h
    ) {
      const sameDims = existing.sourceW === srcPixels.w && existing.sourceH === srcPixels.h;
      updateRgba8TextureFromBytes(
        gl,
        existing.texColor,
        srcPixels.w,
        srcPixels.h,
        srcPixels.premulRgba,
        sameDims
      );
      updateRgba8TextureFromBytes(
        gl,
        existing.texNormal,
        srcPixels.w,
        srcPixels.h,
        srcPixels.normalRgba,
        sameDims
      );
      existing.sourceCanvas = sourceCanvas;
      existing.sourceW = srcPixels.w;
      existing.sourceH = srcPixels.h;
      existing.sourceRev = srcPixels.rev;
      existing._normalScratchRef = normalScratch;
      existing._isRigidMechanical = isRigidMechanical;
    } else if (normalModeChanged) {
      updateRgba8TextureFromBytes(
        gl,
        existing.texNormal,
        srcPixels.w,
        srcPixels.h,
        srcPixels.normalRgba,
        true
      );
      existing._normalScratchRef = normalScratch;
      existing._isRigidMechanical = isRigidMechanical;
    }

    // Upgrade static VBO/VAOs in-place if L1/L2 or K=8 layout changed
    if (existing.isLevel2 !== isLevel2 || existing.useK8 !== useK8) {
      const staticBytes = buildStaticVertexBuffer(mesh, isLevel2, useK8);
      gl.bindBuffer(gl.ARRAY_BUFFER, existing.vboStatic);
      gl.bufferData(gl.ARRAY_BUFFER, staticBytes, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      bindStaticGpuSkinVaoAttributes(
        gl,
        existing.vaoNormal,
        existing.vboStatic,
        existing.vboUntangle,
        existing.iboNormal,
        isLevel2,
        useK8,
        !existing.untangleZeroed
      );
      bindStaticGpuSkinVaoAttributes(
        gl,
        existing.vaoMirrored,
        existing.vboStatic,
        existing.vboUntangle,
        existing.iboMirrored,
        isLevel2,
        useK8,
        !existing.untangleZeroed
      );
      existing.isLevel2 = isLevel2;
      existing.useK8 = useK8;
      existing.staticVertexStrideBytes = getStaticVertexStrideBytes(isLevel2, useK8);
    }

    // Sync u_faceAuxAtlas if provided or marked dirty
    if (
      mesh.faceAuxAtlas &&
      (existing._faceAuxAtlasRef !== mesh.faceAuxAtlas || existing.faceAuxDirty)
    ) {
      syncGpuCharacterFaceAuxAtlas(gl, existing, mesh.faceAuxAtlas, isTransparentLineart);
    }

    // Sync u_faceMorphTex if caller supplied updated morphTexFloat32
    if (opts?.morphTexFloat32 && opts.morphTexW && opts.morphTexH) {
      syncGpuCharacterFaceMorphTexture(
        gl,
        existing,
        opts.morphTexFloat32,
        opts.morphTexW,
        opts.morphTexH,
        opts.morphRowsPerChannel
      );
    }

    return existing;
  }

  // Evict dead WeakRefs first, then oldest LRU handles if at capacity
  for (let i = _lruList.length - 1; i >= 0; i--) {
    const m = _lruList[i].meshRef.deref();
    if (!m || _lruList[i].handle._cleanup.disposed) {
      _finalizer?.unregister(_lruList[i].handle._cleanup);
      destroyRawGlToken(_lruList[i].handle._cleanup);
      _lruList.splice(i, 1);
    }
  }
  while (_lruList.length >= MAX_GPU_CHARACTER_HANDLES) {
    const oldest = _lruList.shift();
    if (!oldest) break;
    const oldMesh = oldest.meshRef.deref();
    disposeGpuCharacterHandle(oldMesh, oldest.handle);
  }

  const token: RawGlCleanupToken = {
    gl,
    contextEpoch,
    disposed: false,
    texColor: null,
    texNormal: null,
    texSocketAtlas: null,
    texFaceMorph: null,
    texFaceAuxAtlas: null,
    vboStatic: null,
    vboUntangle: null,
    vboSocket: null,
    iboNormal: null,
    iboMirrored: null,
    iboSocket: null,
    vaoNormal: null,
    vaoMirrored: null,
    vaoSocket: null,
  };

  try {
    const texColor = createRgba8TextureFromBytes(
      gl,
      srcPixels.w,
      srcPixels.h,
      srcPixels.premulRgba
    );
    const texNormal = createRgba8TextureFromBytes(
      gl,
      srcPixels.w,
      srcPixels.h,
      srcPixels.normalRgba
    );
    const vboStatic = gl.createBuffer();
    const vboUntangle = gl.createBuffer();
    const iboNormal = gl.createBuffer();
    const iboMirrored = gl.createBuffer();
    const vaoNormal = gl.createVertexArray();
    const vaoMirrored = gl.createVertexArray();

    token.texColor = texColor;
    token.texNormal = texNormal;
    token.vboStatic = vboStatic;
    token.vboUntangle = vboUntangle;
    token.iboNormal = iboNormal;
    token.iboMirrored = iboMirrored;
    token.vaoNormal = vaoNormal;
    token.vaoMirrored = vaoMirrored;

    if (
      !texColor ||
      !texNormal ||
      !vboStatic ||
      !vboUntangle ||
      !iboNormal ||
      !iboMirrored ||
      !vaoNormal ||
      !vaoMirrored
    ) {
      destroyRawGlToken(token);
      return null;
    }

    const staticBytes = buildStaticVertexBuffer(mesh, isLevel2, useK8);
    gl.bindBuffer(gl.ARRAY_BUFFER, vboStatic);
    gl.bufferData(gl.ARRAY_BUFFER, staticBytes, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, vboUntangle);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.vertexCount * 8, gl.DYNAMIC_DRAW);

    const trisNormal = mesh.triangles;
    const trisMirrored = mesh.trianglesMirrored ?? mesh.triangles;
    const useU32 = mesh.vertexCount > 65535 || trisNormal instanceof Uint32Array;
    const indexType = useU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iboNormal);
    gl.bufferData(
      gl.ELEMENT_ARRAY_BUFFER,
      useU32 && !(trisNormal instanceof Uint32Array)
        ? new Uint32Array(trisNormal)
        : trisNormal,
      gl.STATIC_DRAW
    );

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iboMirrored);
    gl.bufferData(
      gl.ELEMENT_ARRAY_BUFFER,
      useU32 && !(trisMirrored instanceof Uint32Array)
        ? new Uint32Array(trisMirrored)
        : trisMirrored,
      gl.STATIC_DRAW
    );

    bindStaticGpuSkinVaoAttributes(
      gl,
      vaoNormal,
      vboStatic,
      vboUntangle,
      iboNormal,
      isLevel2,
      useK8,
      false
    );
    bindStaticGpuSkinVaoAttributes(
      gl,
      vaoMirrored,
      vboStatic,
      vboUntangle,
      iboMirrored,
      isLevel2,
      useK8,
      false
    );

    // Optional Pass 0 SocketMiniAtlas texture + dedicated VAO (never mixes with a_corUV!)
    let socketIndexCount = 0;
    const miniAtlas = mesh.inpaintedMiniAtlas;
    const subPatches = mesh.inpaintedSubPatches;
    const inpDims = mesh.inpaintedDims;
    if (
      miniAtlas &&
      miniAtlas.atlasW > 0 &&
      miniAtlas.atlasH > 0 &&
      subPatches &&
      subPatches.length > 0 &&
      inpDims &&
      inpDims.w > 0 &&
      inpDims.h > 0
    ) {
      const atlasPremul = getOrComputeMiniAtlasPremulBytes(miniAtlas);
      const texSocketAtlas = createRgba8TextureFromBytes(
        gl,
        miniAtlas.atlasW,
        miniAtlas.atlasH,
        atlasPremul
      );
      const vboSocket = gl.createBuffer();
      const iboSocket = gl.createBuffer();
      const vaoSocket = gl.createVertexArray();

      if (texSocketAtlas && vboSocket && iboSocket && vaoSocket) {
        token.texSocketAtlas = texSocketAtlas;
        token.vboSocket = vboSocket;
        token.iboSocket = iboSocket;
        token.vaoSocket = vaoSocket;

        const validPatches = subPatches.filter(
          (sp) => sp.w > 0 && sp.h > 0 && sp.atlasX !== undefined && sp.atlasY !== undefined
        );
        if (validPatches.length > 0) {
          const quadCount = validPatches.length;
          const sockBuf = new ArrayBuffer(quadCount * 4 * SOCKET_VERTEX_STRIDE_BYTES);
          const sdv = new DataView(sockBuf);
          const sockIndices = new Uint16Array(quadCount * 6);

          for (let qi = 0; qi < quadCount; qi++) {
            const sp = validPatches[qi];
            const u0 = sp.x / inpDims.w;
            const v0 = sp.y / inpDims.h;
            const u1 = (sp.x + sp.w) / inpDims.w;
            const v1 = (sp.y + sp.h) / inpDims.h;

            const au0 = sp.atlasX! / miniAtlas.atlasW;
            const av0 = sp.atlasY! / miniAtlas.atlasH;
            const au1 = (sp.atlasX! + sp.w) / miniAtlas.atlasW;
            const av1 = (sp.atlasY! + sp.h) / miniAtlas.atlasH;
            const bIdxVal = Math.max(0, sp.boneIndex | 0);

            const corners: [number, number, number, number][] = [
              [u0, v0, au0, av0],
              [u1, v0, au1, av0],
              [u1, v1, au1, av1],
              [u0, v1, au0, av1],
            ];
            for (let c = 0; c < 4; c++) {
              const off = (qi * 4 + c) * SOCKET_VERTEX_STRIDE_BYTES;
              sdv.setFloat32(off + 0, corners[c][0], true);
              sdv.setFloat32(off + 4, corners[c][1], true);
              sdv.setFloat32(off + 8, corners[c][2], true);
              sdv.setFloat32(off + 12, corners[c][3], true);
              sdv.setUint32(off + 16, bIdxVal, true);
            }
            const vBase = qi * 4;
            const iBase = qi * 6;
            sockIndices[iBase + 0] = vBase + 0;
            sockIndices[iBase + 1] = vBase + 1;
            sockIndices[iBase + 2] = vBase + 2;
            sockIndices[iBase + 3] = vBase + 0;
            sockIndices[iBase + 4] = vBase + 2;
            sockIndices[iBase + 5] = vBase + 3;
          }

          gl.bindBuffer(gl.ARRAY_BUFFER, vboSocket);
          gl.bufferData(gl.ARRAY_BUFFER, sockBuf, gl.STATIC_DRAW);

          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iboSocket);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, sockIndices, gl.STATIC_DRAW);

          gl.bindVertexArray(vaoSocket);
          gl.bindBuffer(gl.ARRAY_BUFFER, vboSocket);
          gl.enableVertexAttribArray(SOCKET_ATLAS_ATTR.REST_UV);
          gl.vertexAttribPointer(
            SOCKET_ATLAS_ATTR.REST_UV,
            2,
            gl.FLOAT,
            false,
            SOCKET_VERTEX_STRIDE_BYTES,
            0
          );
          gl.enableVertexAttribArray(SOCKET_ATLAS_ATTR.ATLAS_UV);
          gl.vertexAttribPointer(
            SOCKET_ATLAS_ATTR.ATLAS_UV,
            2,
            gl.FLOAT,
            false,
            SOCKET_VERTEX_STRIDE_BYTES,
            8
          );
          gl.enableVertexAttribArray(SOCKET_ATLAS_ATTR.BONE_IDX);
          gl.vertexAttribIPointer(
            SOCKET_ATLAS_ATTR.BONE_IDX,
            1,
            gl.UNSIGNED_INT,
            SOCKET_VERTEX_STRIDE_BYTES,
            16
          );
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iboSocket);
          gl.bindVertexArray(null);

          socketIndexCount = quadCount * 6;
        }
      } else {
        // Release any partially created socket objects immediately so zero VRAM leaks
        if (vaoSocket) gl.deleteVertexArray(vaoSocket);
        if (vboSocket) gl.deleteBuffer(vboSocket);
        if (iboSocket) gl.deleteBuffer(iboSocket);
        if (texSocketAtlas) gl.deleteTexture(texSocketAtlas);
      }
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) {
      destroyRawGlToken(token);
      return null;
    }

    const shL = mesh.bones[3]?.start ?? { x: 0.35, y: 0.35 };
    const shR = mesh.bones[5]?.start ?? { x: 0.65, y: 0.35 };

    const handle: GpuCharacterHandle = {
      contextEpoch,
      sourceCanvas,
      sourceW: srcPixels.w,
      sourceH: srcPixels.h,
      sourceRev: srcPixels.rev,
      vertexCount: mesh.vertexCount,
      indexCount: trisNormal.length,
      indexType,
      socketIndexCount,
      isLevel2,
      useK8,
      staticVertexStrideBytes: getStaticVertexStrideBytes(isLevel2, useK8),
      shoulderPivotsUV: new Float32Array([shL.x, shL.y, shR.x, shR.y]),
      lastUsedFrame: currentFrame,
      lastUsedMs: Date.now(),
      untangleZeroed: true,
      faceMorphTexW: 0,
      faceMorphTexH: 0,
      faceMorphRowsPerChannel: 1,
      faceAuxAtlasW: 0,
      faceAuxAtlasH: 0,
      faceAuxDirty: false,
      eyeIrisAtlasRect: [emptyRect(), emptyRect(), emptyRect(), emptyRect()],
      eyeScleraAtlasRect: [emptyRect(), emptyRect(), emptyRect(), emptyRect()],
      mouthCavAtlasRect: emptyRect(),
      iboSliceOffsets: undefined,
      texColor,
      texNormal,
      texSocketAtlas: token.texSocketAtlas,
      texFaceMorph: null,
      texFaceAuxAtlas: null,
      vboStatic,
      vboUntangle,
      vboSocket: token.vboSocket,
      iboNormal,
      iboMirrored,
      iboSocket: token.iboSocket,
      vaoNormal,
      vaoMirrored,
      vaoSocket: token.vaoSocket,
      _normalScratchRef: normalScratch,
      _isRigidMechanical: isRigidMechanical,
      _faceAuxAtlasRef: null,
      _cleanup: token,
    };

    if (mesh.faceAuxAtlas) {
      syncGpuCharacterFaceAuxAtlas(gl, handle, mesh.faceAuxAtlas, isTransparentLineart);
    }
    if (opts?.morphTexFloat32 && opts.morphTexW && opts.morphTexH) {
      syncGpuCharacterFaceMorphTexture(
        gl,
        handle,
        opts.morphTexFloat32,
        opts.morphTexW,
        opts.morphTexH,
        opts.morphRowsPerChannel
      );
    }

    _handleMap.set(mesh, handle);
    _lruList.push({ meshRef: new WeakRef(mesh), handle });
    // Register `mesh` as target, `token` as heldValue, and `token` as unregisterToken (ZERO reference to `mesh` in `token`!)
    _finalizer?.register(mesh, token, token);
    return handle;
  } catch {
    destroyRawGlToken(token);
    return null;
  }
}

// ============================================================================
// Zero-GC Crease-Untangle Residual Helper for >120° Limb Folds (1:1 Parity!)
// ============================================================================

interface UntangleTopo {
  nbrOffsets: Uint32Array;
  nbrIndices: Uint32Array;
  twinOffsets: Uint32Array;
  twinMembers: Uint32Array;
  hasTwins: boolean;
  /** Flattened triangle vertex triples `[a0, b0, c0, ...]` restricted to crease joint bands (`FR-02`) */
  jointBandTriangles: Uint32Array;
}

const _untangleTopoCache = new WeakMap<ConformingSkinnedMesh, UntangleTopo>();
let _rawPosBuf = new Float32Array(2048);
let _untPosBuf = new Float32Array(2048);
let _deltaOutBuf = new Float32Array(2048);
let _untMask = new Uint8Array(1024);
let _untTmpX = new Float32Array(1024);
let _untTmpY = new Float32Array(1024);
const _corPtA = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _corPtB = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };

function isVertexInJointBand(
  vi: number,
  bIdx: Uint8Array,
  bWt: Float32Array,
  creaseJointData?: Float32Array | null
): boolean {
  const o4 = vi * 4;
  if (bWt[o4] < 0.995) return true;
  if (creaseJointData && creaseJointData.length > o4 && creaseJointData[o4] > 1e-4) return true;
  const b0 = bIdx[o4];
  const b1 = bIdx[o4 + 1];
  const b2 = bIdx[o4 + 2];
  const b3 = bIdx[o4 + 3];
  for (let k = 0; k < CREASE_JOINT_PAIRS.length; k++) {
    const p = CREASE_JOINT_PAIRS[k][0];
    const c = CREASE_JOINT_PAIRS[k][1];
    const hasP =
      b0 === p || (bWt[o4 + 1] > 1e-4 && b1 === p) || (bWt[o4 + 2] > 1e-4 && b2 === p) || (bWt[o4 + 3] > 1e-4 && b3 === p);
    const hasC =
      b0 === c || (bWt[o4 + 1] > 1e-4 && b1 === c) || (bWt[o4 + 2] > 1e-4 && b2 === c) || (bWt[o4 + 3] > 1e-4 && b3 === c);
    if (hasP && hasC) return true;
  }
  return false;
}

function isPairCreaseJoint(a: number, b: number): boolean {
  if (a === b) return false;
  for (let k = 0; k < CREASE_JOINT_PAIRS.length; k++) {
    const p = CREASE_JOINT_PAIRS[k][0];
    const c = CREASE_JOINT_PAIRS[k][1];
    if ((a === p && b === c) || (a === c && b === p)) return true;
  }
  return false;
}

function getOrBuildUntangleTopo(mesh: ConformingSkinnedMesh): UntangleTopo {
  let cached = _untangleTopoCache.get(mesh);
  if (cached) return cached;

  const vCount = mesh.vertexCount;
  const tris = mesh.triangles;
  const restUV = mesh.restUV;
  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const adjSets: Set<number>[] = Array.from({ length: vCount }, () => new Set<number>());

  const vertInBand = new Uint8Array(vCount);
  for (let v = 0; v < vCount; v++) {
    if (isVertexInJointBand(v, bIdx, bWt, mesh.creaseJointData)) {
      vertInBand[v] = 1;
    }
  }

  const bandTriIndices: number[] = [];
  for (let i = 0; i + 2 < tris.length; i += 3) {
    const a = tris[i];
    const b = tris[i + 1];
    const c = tris[i + 2];
    if (a < vCount && b < vCount && c < vCount) {
      if (a !== b) {
        adjSets[a].add(b);
        adjSets[b].add(a);
      }
      if (b !== c) {
        adjSets[b].add(c);
        adjSets[c].add(b);
      }
      if (c !== a) {
        adjSets[c].add(a);
        adjSets[a].add(c);
      }
      const touchesJointPair =
        vertInBand[a] === 1 ||
        vertInBand[b] === 1 ||
        vertInBand[c] === 1 ||
        isPairCreaseJoint(bIdx[a * 4], bIdx[b * 4]) ||
        isPairCreaseJoint(bIdx[b * 4], bIdx[c * 4]) ||
        isPairCreaseJoint(bIdx[c * 4], bIdx[a * 4]);
      if (touchesJointPair) {
        bandTriIndices.push(a, b, c);
      }
    }
  }

  const jointBandTriangles = new Uint32Array(bandTriIndices);

  const nbrOffsets = new Uint32Array(vCount + 1);
  let totalNbrs = 0;
  for (let v = 0; v < vCount; v++) {
    nbrOffsets[v] = totalNbrs;
    totalNbrs += adjSets[v].size;
  }
  nbrOffsets[vCount] = totalNbrs;
  const nbrIndices = new Uint32Array(totalNbrs);
  let cur = 0;
  for (let v = 0; v < vCount; v++) {
    for (const nb of adjSets[v]) nbrIndices[cur++] = nb;
  }

  const uvBuckets = new Map<string, number[]>();
  for (let v = 0; v < vCount; v++) {
    const k = `${Math.round(restUV[v * 2] * 1e5)}_${Math.round(restUV[v * 2 + 1] * 1e5)}`;
    let arr = uvBuckets.get(k);
    if (!arr) {
      arr = [];
      uvBuckets.set(k, arr);
    }
    arr.push(v);
  }
  const twinGroups: number[][] = [];
  for (const grp of uvBuckets.values()) {
    if (grp.length > 1) twinGroups.push(grp);
  }
  const twinOffsets = new Uint32Array(twinGroups.length + 1);
  let totalTwins = 0;
  for (let g = 0; g < twinGroups.length; g++) {
    twinOffsets[g] = totalTwins;
    totalTwins += twinGroups[g].length;
  }
  twinOffsets[twinGroups.length] = totalTwins;
  const twinMembers = new Uint32Array(totalTwins);
  let tCur = 0;
  for (const grp of twinGroups) {
    for (const m of grp) twinMembers[tCur++] = m;
  }

  cached = {
    nbrOffsets,
    nbrIndices,
    twinOffsets,
    twinMembers,
    hasTwins: twinGroups.length > 0,
    jointBandTriangles,
  };
  _untangleTopoCache.set(mesh, cached);
  return cached;
}

function syncTwins(topo: UntangleTopo, positions: Float32Array, mask: Uint8Array): void {
  if (!topo.hasTwins) return;
  const gCount = topo.twinOffsets.length - 1;
  for (let g = 0; g < gCount; g++) {
    const s = topo.twinOffsets[g];
    const e = topo.twinOffsets[g + 1];
    let touched = false;
    for (let k = s; k < e; k++) {
      if (mask[topo.twinMembers[k]]) {
        touched = true;
        break;
      }
    }
    if (!touched) continue;
    const v0 = topo.twinMembers[s];
    const x0 = positions[v0 * 2];
    const y0 = positions[v0 * 2 + 1];
    let sx = x0;
    let sy = y0;
    let cnt = 1;
    for (let k = s + 1; k < e; k++) {
      const vk = topo.twinMembers[k];
      if (Math.hypot(positions[vk * 2] - x0, positions[vk * 2 + 1] - y0) < 2.5) {
        sx += positions[vk * 2];
        sy += positions[vk * 2 + 1];
        cnt++;
      }
    }
    if (cnt > 1) {
      const mx = sx / cnt;
      const my = sy / cnt;
      for (let k = s; k < e; k++) {
        const vk = topo.twinMembers[k];
        if (Math.hypot(positions[vk * 2] - x0, positions[vk * 2 + 1] - y0) < 2.5) {
          positions[vk * 2] = mx;
          positions[vk * 2 + 1] = my;
        }
      }
    }
  }
}

const BONE_JOINT_PAIRS: readonly [number, number][] = [
  [1, 3],
  [3, 4],
  [4, 14],
  [1, 5],
  [5, 6],
  [6, 16],
  [0, 7],
  [7, 8],
  [8, 17],
  [17, 18],
  [0, 9],
  [9, 10],
  [10, 19],
  [19, 20],
  [12, 2],
];

const HIP_JOINT_PAIRS: readonly [number, number][] = [
  [0, 7],
  [0, 9],
];

export interface CreaseUntangleGateOptions {
  maxHipBendRad?: number;
  maxJointBendRad?: number;
  sqY?: number;
}

/**
 * Canonical `FR-02` Conditional Untangle Valve gate:
 * Returns `true` ONLY when hip bend > 1.48 rad (85°), joint bend > 2.35 rad (135°),
 * or squashY < 0.72. Normal poses return `false` (`0` CPU loops, `0 B/frame` upload).
 */
export function shouldRunCreaseUntangle(
  maxHipBendRad: number,
  maxJointBendRad: number,
  sqY: number
): boolean {
  const hip = Number.isFinite(maxHipBendRad) ? Math.abs(maxHipBendRad) : 0;
  const joint = Number.isFinite(maxJointBendRad) ? Math.abs(maxJointBendRad) : 0;
  const sY = Number.isFinite(sqY) ? sqY : 1;
  return (
    hip > SQUASH_SPEC.UNTANGLE_HIP_RAD ||
    joint > SQUASH_SPEC.UNTANGLE_BEND_RAD ||
    sY < SQUASH_SPEC.UNTANGLE_SQUASH_Y
  );
}

function inferHipBendRadFromBones(bones: readonly GpuBoneTransform2D[]): number {
  let maxHip = 0;
  for (let i = 0; i < HIP_JOINT_PAIRS.length; i++) {
    const [p, c] = HIP_JOINT_PAIRS[i];
    if (p < bones.length && c < bones.length && bones[p] && bones[c]) {
      const tp = bones[p].unwrappedRotRad ?? bones[p].rotRad;
      const tc = unwrapAngleNear(bones[c].unwrappedRotRad ?? bones[c].rotRad, tp);
      const d = Math.abs(tc - tp);
      if (d > maxHip) maxHip = d;
    }
  }
  return maxHip;
}

function inferJointBendRadFromBones(bones: readonly GpuBoneTransform2D[]): number {
  let maxBend = 0;
  for (let i = 0; i < BONE_JOINT_PAIRS.length; i++) {
    const [p, c] = BONE_JOINT_PAIRS[i];
    if (p < bones.length && c < bones.length && bones[p] && bones[c]) {
      const tp = bones[p].unwrappedRotRad ?? bones[p].rotRad;
      const tc = unwrapAngleNear(bones[c].unwrappedRotRad ?? bones[c].rotRad, tp);
      const d = Math.abs(tc - tp);
      if (d > maxBend) maxBend = d;
    }
  }
  for (let i = 0; i < CREASE_JOINT_PAIRS.length; i++) {
    const [p, c] = CREASE_JOINT_PAIRS[i];
    if (p < bones.length && c < bones.length && bones[p] && bones[c]) {
      const tp = bones[p].unwrappedRotRad ?? bones[p].rotRad;
      const tc = unwrapAngleNear(bones[c].unwrappedRotRad ?? bones[c].rotRad, tp);
      const d = Math.abs(tc - tp);
      if (d > maxBend) maxBend = d;
    }
  }
  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    if (b) {
      const a = Math.abs(b.unwrappedRotRad ?? b.rotRad);
      if (a > maxBend) maxBend = a;
    }
  }
  return maxBend;
}

function inferMinSqYFromBones(bones: readonly GpuBoneTransform2D[]): number {
  let minSqY = 1.0;
  const checkIndices = [0, 1, 11];
  for (let i = 0; i < checkIndices.length; i++) {
    const idx = checkIndices[i];
    const b = idx < bones.length ? bones[idx] : undefined;
    if (!b) continue;
    const sy =
      b.sy !== undefined && Number.isFinite(b.sy)
        ? b.sy
        : b.pyy !== undefined && Number.isFinite(b.pyy)
          ? Math.abs(b.pyy)
          : Math.hypot(b.m01, b.m11);
    if (Number.isFinite(sy) && sy > 1e-4 && sy < minSqY) {
      minSqY = sy;
    }
  }
  return minSqY;
}

/**
 * Checks whether any joint exhibits extreme flexion (`FR-02`: `maxHipBend > 1.48 || maxJointBend > 2.35 || sqY < 0.72`)
 * where concave crease triangles might invert; when gated off, returns `null` immediately with `0` CPU loops!
 * When active, restricts inversion scan & projection to `jointBandTriangles` (`[0,7], [0,9], [12,2]`, elbows, knees, shoulders)
 * and returns the zero-GC residual `(dx, dy)` view for `handle.vboUntangle`.
 */
export function computeCreaseUntangleDeltaIfFolded(
  mesh: ConformingSkinnedMesh,
  bones: readonly GpuBoneTransform2D[],
  bounds: { x: number; y: number; w: number; h: number },
  headParallax:
    | { ampPx: number; headCenterX: number; headCenterY: number; headEndV: number }
    | null
    | undefined,
  hatFollowPx: number,
  gateOpts?: CreaseUntangleGateOptions
): Float32Array | null {
  const maxHipBendRad =
    gateOpts?.maxHipBendRad !== undefined
      ? gateOpts.maxHipBendRad
      : inferHipBendRadFromBones(bones);
  const maxJointBendRad =
    gateOpts?.maxJointBendRad !== undefined
      ? gateOpts.maxJointBendRad
      : inferJointBendRadFromBones(bones);
  const sqY =
    gateOpts?.sqY !== undefined ? gateOpts.sqY : inferMinSqYFromBones(bones);

  if (!shouldRunCreaseUntangle(maxHipBendRad, maxJointBendRad, sqY)) {
    return null;
  }

  const vCount = mesh.vertexCount;
  if (vCount < 3 || mesh.triangles.length < 3) return null;

  const topo = getOrBuildUntangleTopo(mesh);
  const bandTris = topo.jointBandTriangles;
  if (bandTris.length < 3) return null;

  if (_rawPosBuf.length < vCount * 2) {
    const cap2 = Math.max(vCount * 2, _rawPosBuf.length * 2);
    _rawPosBuf = new Float32Array(cap2);
    _untPosBuf = new Float32Array(cap2);
    _deltaOutBuf = new Float32Array(cap2);
  }
  if (_untMask.length < vCount) {
    const cap1 = Math.max(vCount, _untMask.length * 2);
    _untMask = new Uint8Array(cap1);
    _untTmpX = new Float32Array(cap1);
    _untTmpY = new Float32Array(cap1);
  }

  const W = bounds.w;
  const H = bounds.h;
  const bx = bounds.x;
  const by = bounds.y;
  const restUV = mesh.restUV;
  const corUV = mesh.corUV;
  const hasCor = Boolean(corUV && corUV.length >= vCount * 2);
  const bIdx = mesh.boneIndices;
  const bWt = mesh.boneWeights;
  const shLPivX = (mesh.bones[3]?.start.x ?? 0.35) * W;
  const shLPivY = (mesh.bones[3]?.start.y ?? 0.35) * H;
  const shRPivX = (mesh.bones[5]?.start.x ?? 0.65) * W;
  const shRPivY = (mesh.bones[5]?.start.y ?? 0.35) * H;
  const headRot = bones[2]?.rotRad ?? 0;
  const ch = Math.cos(headRot);
  const sh = Math.sin(headRot);
  const faceAmp = headParallax?.ampPx ?? 0;
  const hcX = headParallax?.headCenterX ?? 0.5;
  const hcY = headParallax?.headCenterY ?? 0.2;
  const hEndV = headParallax?.headEndV ?? 0.36;

  const isSpine = (b: number): boolean =>
    b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15;

  for (let vi = 0; vi < vCount; vi++) {
    const u = restUV[vi * 2];
    const v = restUV[vi * 2 + 1];
    const px = u * W;
    const py = v * H;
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
    let corX = validCor ? corUV![vi * 2] * W : 0;
    let corY = validCor ? corUV![vi * 2 + 1] * H : 0;
    if (!validCor && w0 < 0.999999 && w1 > 1e-6 && mesh.bones.length > 0) {
      const fb = resolveDistalHingePivotUV(mesh.bones, b0, b1);
      if (fb) {
        validCor = true;
        corX = fb.x * W;
        corY = fb.y * H;
      }
    }

    evaluatePolarCoRPoint2D(
      px,
      py,
      corX,
      corY,
      validCor,
      bones,
      b0,
      b1,
      b2,
      b3,
      w0,
      w1,
      w2,
      w3,
      _corPtA
    );
    let localX = _corPtA.x;
    let localY = _corPtA.y;

    if (!validCor && bones.length > 5) {
      let hasSpine = false;
      let armL = 0;
      let armR = 0;
      for (let k = 0; k < 4; k++) {
        const bw = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
        if (bw <= 1e-6) continue;
        const bi = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
        if (isSpine(bi)) hasSpine = true;
        if (bi === 3 || bi === 4) armL += bw;
        else if (bi === 5 || bi === 6) armR += bw;
      }
      if (hasSpine && (armL > 0.005 || armR > 0.005)) {
        const isLeft = armL >= armR;
        const armAbsRot = Math.abs(bones[isLeft ? 3 : 5]?.rotRad ?? 0);
        if (armAbsRot > 0.72) {
          const tHigh = Math.min(1, (armAbsRot - 0.72) / 0.65);
          const dqsMix = tHigh * tHigh * (3 - 2 * tHigh) * 0.62;
          evaluatePolarCoRPoint2D(
            px,
            py,
            isLeft ? shLPivX : shRPivX,
            isLeft ? shLPivY : shRPivY,
            true,
            bones,
            b0,
            b1,
            b2,
            b3,
            w0,
            w1,
            w2,
            w3,
            _corPtB
          );
          localX = localX * (1 - dqsMix) + _corPtB.x * dqsMix;
          localY = localY * (1 - dqsMix) + _corPtB.y * dqsMix;
        }
      }
    }

    const headWt =
      (b0 === 2 ? w0 : 0) + (b1 === 2 ? w1 : 0) + (b2 === 2 ? w2 : 0) + (b3 === 2 ? w3 : 0);
    if (headWt > 1e-5) {
      if (Math.abs(faceAmp) > 1e-5) {
        const rx = Math.min(1, Math.abs(u - hcX) / 0.22);
        const ht = Math.max(0, Math.min(1, (rx - 0.25) / 0.75));
        const hMask = (1 - ht * ht * (3 - 2 * ht)) * (1 - 0.35 * rx * rx);
        const tt = Math.max(0, Math.min(1, (v - (hcY - 0.13)) / 0.08));
        const vTop = tt * tt * (3 - 2 * tt);
        const tb = Math.max(0, Math.min(1, (v - (hEndV - 0.055)) / 0.07));
        const vBot = 1 - tb * tb * (3 - 2 * tb);
        const depth = hMask * vTop * vBot;
        if (depth > 1e-5) {
          const shift = faceAmp * depth * headWt;
          localX += shift * ch;
          localY += shift * sh;
        }
      }
      if (Math.abs(hatFollowPx) > 0.15 && v < hcY - 0.05) {
        const crownT = Math.min(1, (hcY - 0.05 - v) / 0.14);
        const hShift = hatFollowPx * crownT * headWt;
        localX -= hShift * sh;
        localY += hShift * ch;
      }
    }

    const ox = bx + localX;
    const oy = by + localY;
    _rawPosBuf[vi * 2] = ox;
    _rawPosBuf[vi * 2 + 1] = oy;
    _untPosBuf[vi * 2] = ox;
    _untPosBuf[vi * 2 + 1] = oy;
  }

  const maxBulgeApplied = evaluateCreaseVolumeBulge2D(
    mesh.creaseJointData,
    bones,
    _untPosBuf,
    vCount,
    W,
    H,
    bIdx,
    restUV
  );

  let initialInv = 0;
  for (let i = 0; i + 2 < bandTris.length; i += 3) {
    const a = bandTris[i];
    const b = bandTris[i + 1];
    const c = bandTris[i + 2];
    const rArea =
      (restUV[b * 2] - restUV[a * 2]) * (restUV[c * 2 + 1] - restUV[a * 2 + 1]) -
      (restUV[b * 2 + 1] - restUV[a * 2 + 1]) * (restUV[c * 2] - restUV[a * 2]);
    if (Math.abs(rArea) < 1e-9) continue;
    const dArea =
      (_untPosBuf[b * 2] - _untPosBuf[a * 2]) * (_untPosBuf[c * 2 + 1] - _untPosBuf[a * 2 + 1]) -
      (_untPosBuf[b * 2 + 1] - _untPosBuf[a * 2 + 1]) * (_untPosBuf[c * 2] - _untPosBuf[a * 2]);
    if (rArea * dArea <= 1e-5) initialInv++;
  }
  if (initialInv === 0 && maxBulgeApplied <= 1e-4) return null;

  if (initialInv > 0) {
    _untMask.fill(0, 0, vCount);
    for (let i = 0; i + 2 < bandTris.length; i += 3) {
      const a = bandTris[i];
      const b = bandTris[i + 1];
      const c = bandTris[i + 2];
      const rArea =
        (restUV[b * 2] - restUV[a * 2]) * (restUV[c * 2 + 1] - restUV[a * 2 + 1]) -
        (restUV[b * 2 + 1] - restUV[a * 2 + 1]) * (restUV[c * 2] - restUV[a * 2]);
      if (Math.abs(rArea) < 1e-9) continue;
      const dArea =
        (_untPosBuf[b * 2] - _untPosBuf[a * 2]) * (_untPosBuf[c * 2 + 1] - _untPosBuf[a * 2 + 1]) -
        (_untPosBuf[b * 2 + 1] - _untPosBuf[a * 2 + 1]) * (_untPosBuf[c * 2] - _untPosBuf[a * 2]);
      if (rArea * dArea <= 1e-5) {
        _untMask[a] = 1;
        _untMask[b] = 1;
        _untMask[c] = 1;
      }
    }

    for (let lap = 0; lap < 2; lap++) {
      for (let v = 0; v < vCount; v++) {
        _untTmpX[v] = _untPosBuf[v * 2];
        _untTmpY[v] = _untPosBuf[v * 2 + 1];
      }
      for (let v = 0; v < vCount; v++) {
        if (!_untMask[v]) continue;
        const start = topo.nbrOffsets[v];
        const end = topo.nbrOffsets[v + 1];
        const deg = end - start;
        if (deg < 2) continue;
        const alpha = bWt[v * 4] < 0.995 ? 0.32 : 0.14;
        let sx = 0;
        let sy = 0;
        for (let k = start; k < end; k++) {
          const nb = topo.nbrIndices[k];
          sx += _untTmpX[nb];
          sy += _untTmpY[nb];
        }
        _untPosBuf[v * 2] = _untTmpX[v] * (1 - alpha) + (sx / deg) * alpha;
        _untPosBuf[v * 2 + 1] = _untTmpY[v] * (1 - alpha) + (sy / deg) * alpha;
      }
      syncTwins(topo, _untPosBuf, _untMask);
    }

    const areaScale = Math.max(1, W * H);
    for (let iter = 0; iter < 48; iter++) {
      let fixedInPass = 0;
      for (let i = 0; i + 2 < bandTris.length; i += 3) {
        const i0 = bandTris[i];
        const i1 = bandTris[i + 1];
        const i2 = bandTris[i + 2];
        const rArea =
          (restUV[i1 * 2] - restUV[i0 * 2]) * (restUV[i2 * 2 + 1] - restUV[i0 * 2 + 1]) -
          (restUV[i1 * 2 + 1] - restUV[i0 * 2 + 1]) * (restUV[i2 * 2] - restUV[i0 * 2]);
        if (Math.abs(rArea) < 1e-9) continue;
        const sgn = rArea > 0 ? 1 : -1;

        const x0 = _untPosBuf[i0 * 2];
        const y0 = _untPosBuf[i0 * 2 + 1];
        const x1 = _untPosBuf[i1 * 2];
        const y1 = _untPosBuf[i1 * 2 + 1];
        const x2 = _untPosBuf[i2 * 2];
        const y2 = _untPosBuf[i2 * 2 + 1];
        const dArea = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        const epsArea = Math.max(0.025, Math.abs(rArea) * areaScale * 0.035);
        if (sgn * dArea >= epsArea * 0.25) continue;

        fixedInPass++;
        _untMask[i0] = 1;
        _untMask[i1] = 1;
        _untMask[i2] = 1;

        const l01 = Math.hypot(x1 - x0, y1 - y0);
        const l12 = Math.hypot(x2 - x1, y2 - y1);
        const l20 = Math.hypot(x0 - x2, y0 - y2);

        let a = i0;
        let b = i1;
        let c = i2;
        let L = l01;
        if (l12 >= l01 && l12 >= l20) {
          a = i1;
          b = i2;
          c = i0;
          L = l12;
        } else if (l20 >= l01 && l20 >= l12) {
          a = i2;
          b = i0;
          c = i1;
          L = l20;
        }

        if (L < 1e-4) {
          const cx = (x0 + x1 + x2) / 3;
          const cy = (y0 + y1 + y2) / 3;
          const ruCx = (restUV[i0 * 2] + restUV[i1 * 2] + restUV[i2 * 2]) / 3;
          const rvCy = (restUV[i0 * 2 + 1] + restUV[i1 * 2 + 1] + restUV[i2 * 2 + 1]) / 3;
          _untPosBuf[i0 * 2] = cx + (restUV[i0 * 2] - ruCx) * W * 0.15;
          _untPosBuf[i0 * 2 + 1] = cy + (restUV[i0 * 2 + 1] - rvCy) * H * 0.15;
          _untPosBuf[i1 * 2] = cx + (restUV[i1 * 2] - ruCx) * W * 0.15;
          _untPosBuf[i1 * 2 + 1] = cy + (restUV[i1 * 2 + 1] - rvCy) * H * 0.15;
          _untPosBuf[i2 * 2] = cx + (restUV[i2 * 2] - ruCx) * W * 0.15;
          _untPosBuf[i2 * 2 + 1] = cy + (restUV[i2 * 2 + 1] - rvCy) * H * 0.15;
          continue;
        }

        const ex = _untPosBuf[b * 2] - _untPosBuf[a * 2];
        const ey = _untPosBuf[b * 2 + 1] - _untPosBuf[a * 2 + 1];
        const nx = (sgn * -ey) / L;
        const ny = (sgn * ex) / L;
        const curSignedArea = sgn * dArea;
        const deltaH = ((epsArea - curSignedArea) / L) * 1.06;

        const mA = bWt[a * 4] < 0.995 ? 1.0 : 0.35;
        const mB = bWt[b * 4] < 0.995 ? 1.0 : 0.35;
        const mC = bWt[c * 4] < 0.995 ? 1.0 : 0.35;
        const mAB = 0.5 * (mA + mB);
        const invSum = 1 / (mAB + mC);
        const wBase = mAB * invSum;
        const wApex = mC * invSum;

        _untPosBuf[a * 2] -= wBase * deltaH * nx;
        _untPosBuf[a * 2 + 1] -= wBase * deltaH * ny;
        _untPosBuf[b * 2] -= wBase * deltaH * nx;
        _untPosBuf[b * 2 + 1] -= wBase * deltaH * ny;
        _untPosBuf[c * 2] += wApex * deltaH * nx;
        _untPosBuf[c * 2 + 1] += wApex * deltaH * ny;
      }

      if (fixedInPass === 0) break;
      syncTwins(topo, _untPosBuf, _untMask);
    }
  }

  for (let vi = 0; vi < vCount; vi++) {
    const o2 = vi * 2;
    _deltaOutBuf[o2] = _untPosBuf[o2] - _rawPosBuf[o2];
    _deltaOutBuf[o2 + 1] = _untPosBuf[o2 + 1] - _rawPosBuf[o2 + 1];
  }
  return _deltaOutBuf.subarray(0, vCount * 2);
}

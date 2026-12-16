/**
 * Three.js WebGL2 Character 3D Runtime (`ThreeCharacter3DRuntime`) implementing
 * `Character3DRuntimePort` with atomic `fast_draft -> hero_3d` GLB hot-swap,
 * shared-geometry Cel + InvertedHull passes, half-res 24-bit Depth + World-Normal
 * Sobel G-Buffer pass, DQS (`<= 64` uniform + `> 64` RGBA32F palette), 3D Two-Bone IK,
 * ground foot-locking, volume-preserving Squash & Stretch, and 120 Hz Verlet ribbons.
 *
 * Phase 4 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/`).
 * Strict DAG invariant: imports `three`, `GLTFLoader`, leaf types/contracts,
 * `./threeDqsSolver`, and `./shaders/*` only. NEVER imports `studioModuleLoaders.ts`,
 * `useStudioStore.ts`, or `src/components/*`.
 */

import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type {
  CelBodyUniforms,
  InvertedHullUniforms,
  ModelMeta3D,
  SynthesisTier,
} from '../../types/rig3d';
import {
  validateZeroTemplateMeta,
  type Character3DRuntimePort,
} from './rig3dContracts';
import type { FacialActing3DFrame } from './facialActing3dEngine';
import {
  applyGroundFootLock,
  computeVolumePreservingSquashScale,
  createDualQuatPaletteTexture,
  createSmearVelocityTexture,
  packBoneMatricesToDualQuatArrays,
  solveTwoBoneIk3D,
  updateDualQuatPaletteTexture,
  updateSmearVelocityTexture,
  VerletRibbon3D,
  XPBDChainBank,
  type TwoBoneIkInput,
  type TwoBoneIkResult,
  type Vec3Tuple,
  type XPBDSecondaryChainSpec,
} from './threeDqsSolver';
import {
  applyCelUniformsPatch,
  createCelBodyMaterial,
  ensureHeadFrontAttribute,
  type CelBodyShaderMaterial,
} from './shaders/CelBodyMaterial';
import {
  applyInvertedHullUniformsPatch,
  createInvertedHullMaterial,
  ensureInkWeightAttribute,
  INVERTED_HULL_DEFAULTS,
  type InvertedHullShaderMaterial,
} from './shaders/InvertedHullMaterial';
import {
  estimateTextureBytes,
  SobelEdgePassController,
} from './shaders/SobelEdgePass';
import { fetchGlbArrayBuffer, isCacheableGlbUrl } from './glbAssetCache';

// ============================================================================
// CONSTANTS & PUBLIC INTERFACES
// ============================================================================

export const RUNTIME_MAX_DRAW_CALLS = 15;
export const RUNTIME_MAX_VRAM_MB = 84;

export interface GltfLoaderLike {
  loadAsync?: (url: string) => Promise<GLTF>;
  parseAsync?: (data: ArrayBuffer | string, path: string) => Promise<GLTF>;
  parse?: (
    data: ArrayBuffer | string,
    path: string,
    onLoad: (gltf: GLTF) => void,
    onError?: (err: unknown) => void
  ) => void;
}

export interface RenderPassToggles {
  cel: boolean;
  invertedHull: boolean;
  sobel: boolean;
}

export interface ThreeCharacter3DRuntimeOptions {
  gltfLoaderOverride?: GltfLoaderLike;
  headlessFallback?: boolean;
  viewportWidth?: number;
  viewportHeight?: number;
  dpr?: number;
}

export interface RuntimeBudgetTelemetry {
  drawCalls: number;
  maxDrawCalls: number;
  vramMb: number;
  maxVramMb: number;
  withinBudget: boolean;
  activeTier: SynthesisTier;
  vertexCount: number;
  boneCount: number;
  morphTargetCount: number;
  isHeadless: boolean;
}

export interface HotSwapResult {
  success: boolean;
  activeTier: SynthesisTier;
  disposedPrevAssets: boolean;
  error?: string;
}

export interface KinematicStepParams {
  armIk?: TwoBoneIkInput;
  legIk?: TwoBoneIkInput;
  footPos?: Vec3Tuple;
  lockedAnchorXZ?: [number, number] | null;
  stanceWeight01?: number;
  floorY?: number;
  squashSy?: number;
  minSy?: number;
  maxSy?: number;
  groundPivot?: Vec3Tuple;
  ribbonAnchor?: Vec3Tuple;
  windAccel?: Vec3Tuple;
  boneMatrices?: readonly (ArrayLike<number> | THREE.Matrix4)[];
}

export interface CustomGltfTextures {
  albedoTex: THREE.Texture | null;
  inkAoTex: THREE.Texture | null;
  materialCtrlTex: THREE.Texture | null;
  faceAtlasTex: THREE.Texture | null;
  materialControlMeta: Record<string, unknown> | null;
  faceAtlasMeta: Record<string, unknown> | null;
  faceMode?: 'real_3d' | 'artist_flat_locked' | null;
  secondaryChains: XPBDSecondaryChainSpec[];
}

export interface Stepped24FpsClockInput {
  tCamSec: number;
  envelopePhase?: 1 | 2 | 3 | 4 | 5;
  shotAction?: string;
  viseme?: string;
  eyeDartX?: number;
  eyeDartY?: number;
  headYawDeg?: number;
  inHitStop?: boolean;
  inSnapHold?: boolean;
}

export interface Stepped24FpsClockState {
  tPoseSec: number;
  prevPoseSec: number;
  steppedFps: 12 | 24;
  isOn1s: boolean;
  cadenceIntervalIndex: number;
  cacheKey: number;
  poseAdvanced: boolean;
  shouldComputeSmearVel: boolean;
  eyeDartLeadX: number;
  eyeDartLeadY: number;
  blinkBeforeTurnWeight: number;
}

export interface ComplementaryEyeGazeResult {
  boneYawRad: number;
  bonePitchRad: number;
  uvOffset: [number, number];
  boneFraction: number;
  uvFraction: number;
}

export interface NonOverlappingEyeLidWeights {
  blinkEff: number;
  wideEff: number;
  cheekLidRaise: number;
  lidUpperDown: number;
}

interface PassPrimitivePair {
  geometry: THREE.BufferGeometry;
  celMesh: THREE.Mesh;
  hullMesh: THREE.Mesh | null;
  celMaterial: CelBodyShaderMaterial;
  hullMaterial: InvertedHullShaderMaterial | null;
  paletteTex: THREE.Texture | null;
  skeleton: THREE.Skeleton | null;
}

interface SkeletonSmearState {
  smearVelTex: THREE.DataTexture;
  smearVelBuffer: Float32Array;
  prevBonePositions: Float32Array;
  currBonePositions: Float32Array;
}

interface CharacterAssetBundle {
  root: THREE.Group;
  pairs: PassPrimitivePair[];
  sharedGeometries: Set<THREE.BufferGeometry>;
  uniqueTextures: Set<THREE.Texture>;
  skeletons: THREE.Skeleton[];
  boneRestQuats: Map<THREE.Bone, THREE.Quaternion>;
  animations: THREE.AnimationClip[];
  mixer: THREE.AnimationMixer | null;
  activeAction: THREE.AnimationAction | null;
  dualQuatPaletteTex: THREE.DataTexture | null;
  dualQuatPaletteTexBySkeleton: Map<THREE.Skeleton, THREE.DataTexture>;
  smearVelTex: THREE.DataTexture | null;
  smearVelBuffer: Float32Array;
  smearBySkeleton: Map<THREE.Skeleton, SkeletonSmearState>;
  xpbdBank: XPBDChainBank;
  arcRibbonMesh: THREE.Mesh | null;
  arcRibbonGeom: THREE.BufferGeometry | null;
  arcRibbonMaterial: THREE.MeshBasicMaterial | null;
  customTextures: CustomGltfTextures;
  vertexCount: number;
  boneCount: number;
  morphTargetCount: number;
  orbitTargetY: number;
}

// ============================================================================
// INTERNAL HELPERS
// ============================================================================

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function isModelMeta3DLike(candidate: unknown): candidate is ModelMeta3D {
  if (!candidate || typeof candidate !== 'object') return false;
  const obj = candidate as Record<string, unknown>;
  return (
    obj.zeroTemplate !== undefined ||
    obj.meshStats !== undefined ||
    obj.skinning !== undefined ||
    obj.formatVersion === '1.0.0'
  );
}

function extractEmbeddedMeta(gltf: GLTF): ModelMeta3D | undefined {
  const assetExtras = (gltf.asset as { extras?: unknown } | undefined)?.extras;
  if (isModelMeta3DLike(assetExtras)) {
    return assetExtras;
  }
  const userExtras = (gltf.userData as { extras?: unknown } | undefined)?.extras;
  if (isModelMeta3DLike(userExtras)) {
    return userExtras;
  }
  return undefined;
}

function decodeDataUrlToArrayBuffer(url: string): ArrayBuffer | null {
  if (!url.startsWith('data:')) return null;
  const commaIdx = url.indexOf(',');
  if (commaIdx < 0) return null;
  const header = url.slice(5, commaIdx);
  const payload = url.slice(commaIdx + 1);
  if (/;base64/i.test(header)) {
    if (typeof atob === 'function') {
      const binStr = atob(payload);
      const bytes = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i++) {
        bytes[i] = binStr.charCodeAt(i);
      }
      return bytes.buffer;
    }
    const nodeBuffer = (
      globalThis as unknown as {
        Buffer?: { from: (data: string, enc: string) => Uint8Array };
      }
    ).Buffer;
    if (nodeBuffer) {
      const buf = nodeBuffer.from(payload, 'base64');
      return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
    }
    return null;
  }
  const decoded = decodeURIComponent(payload);
  const encoder = new TextEncoder();
  return encoder.encode(decoded).buffer;
}

/**
 * Ensures `geometry` has a `vec3` `aSmoothNormal` attribute:
 * - Strictly checks `uv1` and `uv2` for `itemSize === 3` (never misreads `VEC2` UVs as `N_smooth`).
 * - Falls back to computing area-weighted smoothed normals from `position` + `index`.
 */
function ensureSmoothNormalAttribute(geometry: THREE.BufferGeometry): void {
  const existing = geometry.getAttribute('aSmoothNormal');
  if (existing && existing.itemSize === 3) {
    return;
  }

  const posAttr = geometry.getAttribute('position');
  if (!posAttr) return;
  const vCount = posAttr.count;
  const normAttr = geometry.getAttribute('normal');

  const uv1 = geometry.getAttribute('uv1');
  const uv2 = geometry.getAttribute('uv2');
  const validSmoothSource =
    uv1 && uv1.itemSize === 3 && uv1.count === vCount
      ? uv1
      : uv2 && uv2.itemSize === 3 && uv2.count === vCount
        ? uv2
        : null;

  const smoothOut = new Float32Array(vCount * 3);

  if (validSmoothSource) {
    for (let i = 0; i < vCount; i++) {
      let x = validSmoothSource.getX(i);
      let y = validSmoothSource.getY(i);
      let z = validSmoothSource.getZ(i);
      const len = Math.hypot(x, y, z);
      if (len > 1e-6 && Number.isFinite(len)) {
        x /= len;
        y /= len;
        z /= len;
      } else if (normAttr && normAttr.count === vCount) {
        x = normAttr.getX(i);
        y = normAttr.getY(i);
        z = normAttr.getZ(i);
      } else {
        x = 0;
        y = 1;
        z = 0;
      }
      smoothOut[i * 3] = x;
      smoothOut[i * 3 + 1] = y;
      smoothOut[i * 3 + 2] = z;
    }
    geometry.setAttribute('aSmoothNormal', new THREE.Float32BufferAttribute(smoothOut, 3));
    return;
  }

  // Compute area-weighted vertex normals (and smooth across shared spatial positions)
  const index = geometry.getIndex();
  const triCount = index ? Math.floor(index.count / 3) : Math.floor(vCount / 3);

  for (let t = 0; t < triCount; t++) {
    const i0 = index ? index.getX(t * 3) : t * 3;
    const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
    if (i0 >= vCount || i1 >= vCount || i2 >= vCount) continue;

    const ax = posAttr.getX(i0);
    const ay = posAttr.getY(i0);
    const az = posAttr.getZ(i0);

    const e1x = posAttr.getX(i1) - ax;
    const e1y = posAttr.getY(i1) - ay;
    const e1z = posAttr.getZ(i1) - az;

    const e2x = posAttr.getX(i2) - ax;
    const e2y = posAttr.getY(i2) - ay;
    const e2z = posAttr.getZ(i2) - az;

    // Area-weighted face normal (2 * area * unitNormal)
    const fnx = e1y * e2z - e1z * e2y;
    const fny = e1z * e2x - e1x * e2z;
    const fnz = e1x * e2y - e1y * e2x;

    smoothOut[i0 * 3] += fnx;
    smoothOut[i0 * 3 + 1] += fny;
    smoothOut[i0 * 3 + 2] += fnz;

    smoothOut[i1 * 3] += fnx;
    smoothOut[i1 * 3 + 1] += fny;
    smoothOut[i1 * 3 + 2] += fnz;

    smoothOut[i2 * 3] += fnx;
    smoothOut[i2 * 3 + 1] += fny;
    smoothOut[i2 * 3 + 2] += fnz;
  }

  // Average normals for vertices sharing identical quantized positions (split seams)
  const posBucket = new Map<string, [number, number, number]>();
  for (let i = 0; i < vCount; i++) {
    const key = `${Math.round(posAttr.getX(i) * 1e4)},${Math.round(posAttr.getY(i) * 1e4)},${Math.round(posAttr.getZ(i) * 1e4)}`;
    const acc = posBucket.get(key);
    const nx = smoothOut[i * 3];
    const ny = smoothOut[i * 3 + 1];
    const nz = smoothOut[i * 3 + 2];
    if (acc) {
      acc[0] += nx;
      acc[1] += ny;
      acc[2] += nz;
    } else {
      posBucket.set(key, [nx, ny, nz]);
    }
  }

  for (let i = 0; i < vCount; i++) {
    const key = `${Math.round(posAttr.getX(i) * 1e4)},${Math.round(posAttr.getY(i) * 1e4)},${Math.round(posAttr.getZ(i) * 1e4)}`;
    const acc = posBucket.get(key);
    let nx = acc ? acc[0] : smoothOut[i * 3];
    let ny = acc ? acc[1] : smoothOut[i * 3 + 1];
    let nz = acc ? acc[2] : smoothOut[i * 3 + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-6 && Number.isFinite(len)) {
      nx /= len;
      ny /= len;
      nz /= len;
    } else if (normAttr && normAttr.count === vCount) {
      nx = normAttr.getX(i);
      ny = normAttr.getY(i);
      nz = normAttr.getZ(i);
    } else {
      nx = 0;
      ny = 1;
      nz = 0;
    }
    smoothOut[i * 3] = nx;
    smoothOut[i * 3 + 1] = ny;
    smoothOut[i * 3 + 2] = nz;
  }

  geometry.setAttribute('aSmoothNormal', new THREE.Float32BufferAttribute(smoothOut, 3));
}

/**
 * Ensures skinning attributes (`skinIndex`, `skinWeight`) exist on geometry so
 * `#version 300 es` DQS shaders always bind cleanly even for static/unskinned GLBs.
 */
function ensureSkinningAttributes(geometry: THREE.BufferGeometry): void {
  const posAttr = geometry.getAttribute('position');
  if (!posAttr) return;
  const vCount = posAttr.count;

  if (!geometry.getAttribute('skinIndex')) {
    geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(vCount * 4), 4));
  }
  if (!geometry.getAttribute('skinWeight')) {
    const weights = new Float32Array(vCount * 4);
    for (let i = 0; i < vCount; i++) {
      weights[i * 4] = 1.0;
    }
    geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weights, 4));
  }
  if (!geometry.getAttribute('uv')) {
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(vCount * 2), 2));
  }
}

function extractPaletteAndBaseColor(sourceMat: THREE.Material | THREE.Material[]): {
  paletteTex: THREE.Texture | null;
  baseColor: [number, number, number, number] | null;
} {
  const mat = Array.isArray(sourceMat) ? sourceMat[0] : sourceMat;
  if (!mat) return { paletteTex: null, baseColor: null };

  const anyMat = mat as unknown as {
    map?: THREE.Texture | null;
    color?: THREE.Color;
    opacity?: number;
  };
  const paletteTex = anyMat.map instanceof THREE.Texture ? anyMat.map : null;
  let baseColor: [number, number, number, number] | null = null;
  if (anyMat.color instanceof THREE.Color) {
    baseColor = [
      anyMat.color.r,
      anyMat.color.g,
      anyMat.color.b,
      typeof anyMat.opacity === 'number' && Number.isFinite(anyMat.opacity) ? anyMat.opacity : 1.0,
    ];
  }
  return { paletteTex, baseColor };
}

function syncMeshMorphTargetsFromSource(targetMesh: THREE.Mesh, sourceMesh: THREE.Mesh): void {
  targetMesh.updateMorphTargets();
  if (
    sourceMesh.morphTargetDictionary &&
    Object.keys(sourceMesh.morphTargetDictionary).length > 0
  ) {
    targetMesh.morphTargetDictionary = { ...sourceMesh.morphTargetDictionary };
  }
  const morphPos = targetMesh.geometry.morphAttributes.position;
  const targetCount = morphPos ? morphPos.length : 0;
  if (targetCount > 0) {
    if (!targetMesh.morphTargetInfluences || targetMesh.morphTargetInfluences.length !== targetCount) {
      targetMesh.morphTargetInfluences = new Array<number>(targetCount).fill(0);
    }
    if (sourceMesh.morphTargetInfluences) {
      for (let i = 0; i < Math.min(targetCount, sourceMesh.morphTargetInfluences.length); i++) {
        targetMesh.morphTargetInfluences[i] = sourceMesh.morphTargetInfluences[i];
      }
    }
    if (!targetMesh.morphTargetDictionary) {
      const dict: Record<string, number> = {};
      for (let i = 0; i < targetCount; i++) {
        const attrName = morphPos[i]?.name;
        dict[attrName && attrName.length > 0 ? attrName : `target_${i}`] = i;
      }
      targetMesh.morphTargetDictionary = dict;
    }
  }
}

export interface ParsedIrisSpec {
  irisRadiusXY: [number, number];
  pupilRadiusXY: [number, number] | null;
  eyeAspectRatio: number;
  eyeDepthRatio: number;
  pupilAspect: number;
  irisColor: [number, number, number] | null;
  limbusColor: [number, number, number] | null;
}

function srgbChannelToLinear(c: number): number {
  const s = clamp(c, 0, 1);
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

export function parseHexToLinearRgb(hex: unknown): [number, number, number] | null {
  if (typeof hex !== 'string') return null;
  const clean = hex.trim().replace(/^#/, '');
  let rByte: number;
  let gByte: number;
  let bByte: number;
  if (clean.length === 3) {
    rByte = parseInt(clean[0] + clean[0], 16);
    gByte = parseInt(clean[1] + clean[1], 16);
    bByte = parseInt(clean[2] + clean[2], 16);
  } else if (clean.length === 6 || clean.length === 8) {
    rByte = parseInt(clean.slice(0, 2), 16);
    gByte = parseInt(clean.slice(2, 4), 16);
    bByte = parseInt(clean.slice(4, 6), 16);
  } else {
    return null;
  }
  if (!Number.isFinite(rByte) || !Number.isFinite(gByte) || !Number.isFinite(bByte)) {
    return null;
  }
  return [
    srgbChannelToLinear(rByte / 255),
    srgbChannelToLinear(gByte / 255),
    srgbChannelToLinear(bByte / 255),
  ];
}

export function parseIrisSpecMetadata(raw: unknown): ParsedIrisSpec {
  const spec = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};

  const parsePair = (val: unknown): [number, number] | null => {
    if (!Array.isArray(val) || val.length < 2) return null;
    const x = Number(val[0]);
    const y = Number(val[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || x <= 0 || y <= 0) return null;
    return [x, y];
  };

  const pupilRadiusXY = parsePair(spec.pupilRadiusXY);
  const explicitIrisRadius = parsePair(spec.irisRadiusXY);
  const irisRadiusXY: [number, number] =
    explicitIrisRadius ??
    (pupilRadiusXY
      ? [clamp(pupilRadiusXY[0] * 2.2, 0.16, 0.48), clamp(pupilRadiusXY[1] * 2.2, 0.16, 0.48)]
      : [0.36, 0.36]);

  const rawAspect = Number(spec.eyeAspectRatio ?? spec.aspectRatio);
  const eyeAspectRatio =
    Number.isFinite(rawAspect) && rawAspect > 0
      ? rawAspect
      : explicitIrisRadius
        ? explicitIrisRadius[1] / Math.max(1e-4, explicitIrisRadius[0])
        : 1.0;

  const rawDepth = Number(spec.eyeDepthRatio);
  const eyeDepthRatio = Number.isFinite(rawDepth) && rawDepth > 0 ? rawDepth : 1.0;

  const rawPupilAspect = Number(spec.pupilAspect);
  const pupilAspect =
    Number.isFinite(rawPupilAspect) && rawPupilAspect > 0
      ? rawPupilAspect
      : pupilRadiusXY
        ? clamp(pupilRadiusXY[1] / Math.max(1e-4, pupilRadiusXY[0]), 0.25, 4.5)
        : spec.pupilShape === 'slit'
          ? 2.8
          : eyeAspectRatio;

  const parseLinearTuple = (val: unknown, hexFallback: unknown): [number, number, number] | null => {
    if (Array.isArray(val) && val.length >= 3) {
      const r = Number(val[0]);
      const g = Number(val[1]);
      const b = Number(val[2]);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return [clamp(r, 0, 1), clamp(g, 0, 1), clamp(b, 0, 1)];
      }
    }
    return parseHexToLinearRgb(hexFallback);
  };

  return {
    irisRadiusXY,
    pupilRadiusXY,
    eyeAspectRatio,
    eyeDepthRatio,
    pupilAspect,
    irisColor: parseLinearTuple(spec.irisColor, spec.irisColorHex),
    limbusColor: parseLinearTuple(spec.limbusColor, spec.limbusColorHex),
  };
}

function setUniformScalar(material: THREE.ShaderMaterial | null | undefined, key: string, value: unknown): void {
  const u = material?.uniforms?.[key];
  if (u) {
    u.value = value;
  }
}

function setUniformVec(
  material: THREE.ShaderMaterial | null | undefined,
  key: string,
  x: number,
  y: number,
  z?: number,
  w?: number
): void {
  const u = material?.uniforms?.[key];
  if (!u) return;
  const v = u.value as { set?: (...args: number[]) => void } | null;
  if (v && typeof v.set === 'function') {
    if (w !== undefined && z !== undefined) v.set(x, y, z, w);
    else if (z !== undefined) v.set(x, y, z);
    else v.set(x, y);
  } else {
    if (w !== undefined && z !== undefined) u.value = new THREE.Vector4(x, y, z, w);
    else if (z !== undefined) u.value = new THREE.Vector3(x, y, z);
    else u.value = new THREE.Vector2(x, y);
  }
}

function configureControlTexture(
  tex: THREE.Texture,
  colorSpace: THREE.ColorSpace,
  generateMipmaps: boolean
): THREE.Texture {
  tex.colorSpace = colorSpace;
  tex.generateMipmaps = generateMipmaps;
  tex.minFilter = generateMipmaps ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Resolves custom 3-Texture Split (`albedoTex`, `uInkAoTex`, `uMaterialCtrlTex`) and optional
 * `faceAtlasTex` from `gltf.asset.extras.materialControlMeta` / `faceAtlasMeta` via
 * `gltf.parser.getDependency('texture', idx)`.
 * Guarded on `typeof gltf.parser?.getDependency === 'function'` for mock GLTF compatibility (`S1-8`).
 */
export async function resolveCustomTexturesFromGltf(gltf: GLTF): Promise<CustomGltfTextures> {
  const assetExtras = (
    (gltf.asset as { extras?: Record<string, unknown> } | undefined)?.extras ??
    (gltf.userData as { extras?: Record<string, unknown> } | undefined)?.extras ??
    {}
  ) as Record<string, unknown>;

  const matMeta =
    assetExtras.materialControlMeta && typeof assetExtras.materialControlMeta === 'object'
      ? (assetExtras.materialControlMeta as Record<string, unknown>)
      : null;
  const faceMeta =
    assetExtras.faceAtlasMeta && typeof assetExtras.faceAtlasMeta === 'object'
      ? (assetExtras.faceAtlasMeta as Record<string, unknown>)
      : null;

  const rawChains =
    Array.isArray(assetExtras.secondaryChains)
      ? assetExtras.secondaryChains
      : Array.isArray((assetExtras.skeleton as { secondaryChains?: unknown[] } | undefined)?.secondaryChains)
        ? ((assetExtras.skeleton as { secondaryChains?: unknown[] }).secondaryChains ?? [])
        : [];
  const secondaryChains: XPBDSecondaryChainSpec[] = rawChains.filter(
    (c): c is XPBDSecondaryChainSpec => Boolean(c && typeof c === 'object')
  );

  const rawFaceMode = typeof assetExtras.faceMode === 'string' ? assetExtras.faceMode.trim().toLowerCase() : '';
  const faceMode: 'real_3d' | 'artist_flat_locked' | null =
    rawFaceMode === 'real_3d' || rawFaceMode === 'artist_flat_locked' ? rawFaceMode : null;

  const result: CustomGltfTextures = {
    albedoTex: null,
    inkAoTex: null,
    materialCtrlTex: null,
    faceAtlasTex: null,
    materialControlMeta: matMeta,
    faceAtlasMeta: faceMeta,
    faceMode,
    secondaryChains,
  };

  const parser = (gltf as unknown as {
    parser?: { getDependency?: (type: string, index: number) => Promise<unknown> };
  }).parser;

  if (!parser || typeof parser.getDependency !== 'function') {
    return result;
  }

  // Real Three.js GLTFParser uses ImageLoader / ImageBitmapLoader which requires DOM or createImageBitmap;
  // in Node headless tests without DOM/createImageBitmap, skip texture decode to avoid noisy console.error,
  // while still invoking custom/mocked parser.getDependency implementations.
  const isRealGltfParser = parser.constructor?.name === 'GLTFParser';
  const hasImageDecoder =
    typeof createImageBitmap === 'function' || typeof document !== 'undefined';
  if (isRealGltfParser && !hasImageDecoder) {
    return result;
  }

  const loadTex = async (indexVal: unknown): Promise<THREE.Texture | null> => {
    if (typeof indexVal !== 'number' || !Number.isInteger(indexVal) || indexVal < 0) {
      return null;
    }
    try {
      const dep = await parser.getDependency!('texture', indexVal);
      return dep instanceof THREE.Texture ? dep : null;
    } catch {
      return null;
    }
  };

  const [albedoTex, inkAoTex, materialCtrlTex, faceAtlasTex] = await Promise.all([
    matMeta ? loadTex(matMeta.albedoTextureIndex) : Promise.resolve(null),
    matMeta ? loadTex(matMeta.inkAoTextureIndex) : Promise.resolve(null),
    matMeta ? loadTex(matMeta.materialCtrlTextureIndex) : Promise.resolve(null),
    faceMeta ? loadTex(faceMeta.atlasTextureIndex) : Promise.resolve(null),
  ]);

  if (albedoTex) {
    result.albedoTex = configureControlTexture(albedoTex, THREE.SRGBColorSpace, true);
    result.albedoTex.anisotropy = 4;
  }
  if (inkAoTex) {
    result.inkAoTex = configureControlTexture(inkAoTex, THREE.NoColorSpace, false);
  }
  if (materialCtrlTex) {
    result.materialCtrlTex = configureControlTexture(materialCtrlTex, THREE.NoColorSpace, false);
  }
  if (faceAtlasTex) {
    result.faceAtlasTex = configureControlTexture(faceAtlasTex, THREE.SRGBColorSpace, false);
  }

  return result;
}

/**
 * Complementary Eye-Pupil Glide (`S2-1`, `S2-2`):
 * Splits total gaze 1.00x across `0.35 * c_sphere * min(1, r_z/r_y)` bone rotation
 * and `(1 - ...)` UV cornea glide with radial gaze clamping.
 */
export function computeComplementaryEyeGaze(
  yawNorm: number,
  pitchNorm: number,
  irisRadiusXY: [number, number] = [0.36, 0.36],
  eyeAspectRatio = 1.0,
  eyeDepthRatio = 1.0
): ComplementaryEyeGazeResult {
  const rawYaw = Number.isFinite(yawNorm) ? yawNorm : 0;
  const rawPitch = Number.isFinite(pitchNorm) ? pitchNorm : 0;
  const mag = Math.hypot(rawYaw, rawPitch);
  const safeYaw = mag > 1.0 ? rawYaw / mag : rawYaw;
  const safePitch = mag > 1.0 ? rawPitch / mag : rawPitch;

  const rhoE = Number.isFinite(eyeAspectRatio) && eyeAspectRatio > 0 ? eyeAspectRatio : 1.0;
  const cSphere = clamp(1.0 - Math.max(0, rhoE - 1.05) * 0.65, 0.0, 1.0);
  const depthRatio = clamp(Number.isFinite(eyeDepthRatio) ? eyeDepthRatio : 1.0, 0.0, 1.0);
  const boneFraction = 0.35 * cSphere * depthRatio;
  const uvFraction = 1.0 - boneFraction;

  const maxIrisR = Math.max(
    Number.isFinite(irisRadiusXY[0]) ? Math.abs(irisRadiusXY[0]) : 0.36,
    Number.isFinite(irisRadiusXY[1]) ? Math.abs(irisRadiusXY[1]) : 0.36
  );
  const maxUvOffset = Math.max(0.15, 0.96 - 0.65 * maxIrisR);
  const maxBoneGazeRad = THREE.MathUtils.degToRad(25);

  return {
    boneYawRad: safeYaw * maxBoneGazeRad * boneFraction,
    bonePitchRad: safePitch * maxBoneGazeRad * boneFraction,
    uvOffset: [safeYaw * maxUvOffset * uvFraction, -safePitch * maxUvOffset * uvFraction],
    boneFraction,
    uvFraction,
  };
}

/**
 * Non-Overlapping `eyeLidTrack` & Blink Coupling (`S2-3`):
 * Prevents `blink + cheekSquint` +45% overshoot and `blink + eyeWide` 50%-open conflict,
 * while driving dedicated `lidUpperDownL/R` for `0.35x` down-gaze upper-only tracking.
 */
export function computeNonOverlappingEyeLidWeights(
  rawBlink: number,
  rawWide: number,
  rawCheekSquint: number,
  downGaze01: number
): NonOverlappingEyeLidWeights {
  const blinkEff = clamp(Number.isFinite(rawBlink) ? rawBlink : 0, 0, 1);
  const safeWide = clamp(Number.isFinite(rawWide) ? rawWide : 0, 0, 1);
  const safeCheek = clamp(Number.isFinite(rawCheekSquint) ? rawCheekSquint : 0, 0, 1);
  const safeDown = clamp(Number.isFinite(downGaze01) ? downGaze01 : 0, 0, 1);

  return {
    blinkEff,
    wideEff: clamp(safeWide * (1 - blinkEff), 0, 1),
    cheekLidRaise: clamp(0.45 * safeCheek * (1 - blinkEff), 0, 0.45),
    lidUpperDown: clamp(0.35 * safeDown * (1 - blinkEff), 0, 0.35),
  };
}

/**
 * Adaptive 1s (24 Hz) / 2s (12 Hz) Stepped Clock for Disney 3D Animation (`§5.1`, `S3-05`):
 * - Switches to 1s (24 Hz) on envelope phases 2/3, fast actions, lip-sync plosives (`/P,B,M/`),
 *   ballistic eye darts (`|dX| > 0.18 || |dY| > 0.14`), and rapid head turns (`|dYaw| > 18 deg`).
 * - Applies `2/24 s` eye-dart lead and `1/24 s` blink-before-head-turn (`80/20` asymmetric).
 * - Signals deterministic `boneVel` recomputation over `[tPoseSec - 1/24, tPoseSec]` ONLY when
 *   `tPoseSec` advances and not `inHitStop` / static `inSnapHold`.
 */
export class Stepped24FpsClock {
  private prevPoseSec = 0;
  private lastEyeDartX = 0;
  private lastEyeDartY = 0;
  private lastHeadYawDeg = 0;
  private activeTurnStartSec: number | null = null;
  private lastCamSec = -1;

  public reset(): void {
    this.prevPoseSec = 0;
    this.lastEyeDartX = 0;
    this.lastEyeDartY = 0;
    this.lastHeadYawDeg = 0;
    this.activeTurnStartSec = null;
    this.lastCamSec = -1;
  }

  public step(input: Stepped24FpsClockInput): Stepped24FpsClockState {
    const tCamSec = Number.isFinite(input.tCamSec) ? Math.max(0, input.tCamSec) : 0;
    const eyeDartX = Number.isFinite(input.eyeDartX) ? (input.eyeDartX as number) : 0;
    const eyeDartY = Number.isFinite(input.eyeDartY) ? (input.eyeDartY as number) : 0;
    const headYawDeg = Number.isFinite(input.headYawDeg) ? (input.headYawDeg as number) : 0;

    const fastEnvelope = input.envelopePhase === 2 || input.envelopePhase === 3;
    const fastAction =
      input.shotAction === 'shock_take' ||
      input.shotAction === 'run' ||
      input.shotAction === 'jump-joy' ||
      input.shotAction === 'surprise';
    const isPlosive =
      typeof input.viseme === 'string' && /^(P|B|M|PBM|MBP|PP|BB|MM)$/i.test(input.viseme.trim());
    const ballisticEyeDart =
      Math.abs(eyeDartX - this.lastEyeDartX) > 0.18 ||
      Math.abs(eyeDartY - this.lastEyeDartY) > 0.14;
    const rapidHeadTurn = Math.abs(headYawDeg - this.lastHeadYawDeg) > 18;

    if (rapidHeadTurn) {
      this.activeTurnStartSec = Math.floor(tCamSec * 24 + 1e-9) / 24;
    }

    const isOn1s = Boolean(fastEnvelope || fastAction || isPlosive || ballisticEyeDart || rapidHeadTurn);
    const steppedFps: 12 | 24 = isOn1s ? 24 : 12;
    const cadenceIntervalIndex = Math.max(0, Math.floor(tCamSec * steppedFps + 1e-9));
    const quantizedPoseSec = cadenceIntervalIndex / steppedFps;
    const tPoseSec = input.inHitStop ? this.prevPoseSec : quantizedPoseSec;

    // 2/24s eye-dart lead & 1/24s blink-before-turn (asymmetric 80/20 open across k0+1..k0+3)
    let blinkBeforeTurnWeight = 0;
    if (this.activeTurnStartSec !== null) {
      const kRel = Math.round((tPoseSec - this.activeTurnStartSec) * 24);
      if (kRel === -1) blinkBeforeTurnWeight = 0.65;
      else if (kRel === 0) blinkBeforeTurnWeight = 1.0;
      else if (kRel === 1) blinkBeforeTurnWeight = 0.65;
      else if (kRel === 2) blinkBeforeTurnWeight = 0.25;
      else if (kRel === 3) blinkBeforeTurnWeight = 0.08;
      else if (kRel > 3 || kRel < -2) this.activeTurnStartSec = null;
    }

    const prevPose = this.prevPoseSec;
    const poseAdvanced =
      Math.abs(tPoseSec - prevPose) > 1e-6 && Math.abs(tCamSec - this.lastCamSec) > 1e-7;
    const shouldComputeSmearVel = !input.inHitStop && !input.inSnapHold && poseAdvanced;

    this.prevPoseSec = tPoseSec;
    this.lastCamSec = tCamSec;
    this.lastEyeDartX = eyeDartX;
    this.lastEyeDartY = eyeDartY;
    this.lastHeadYawDeg = headYawDeg;

    return {
      tPoseSec,
      prevPoseSec: prevPose,
      steppedFps,
      isOn1s,
      cadenceIntervalIndex,
      cacheKey: steppedFps * 65536 + cadenceIntervalIndex,
      poseAdvanced,
      shouldComputeSmearVel,
      eyeDartLeadX: eyeDartX,
      eyeDartLeadY: eyeDartY,
      blinkBeforeTurnWeight,
    };
  }
}

function toCamelCaseMorph(name: string): string {
  return name.length > 0 ? name[0].toLowerCase() + name.slice(1) : name;
}

function toPascalCaseMorph(name: string): string {
  return name.length > 0 ? name[0].toUpperCase() + name.slice(1) : name;
}

function buildMorphNameCandidates(name: string): string[] {
  const out = new Set<string>([
    name,
    name.toLowerCase(),
    toCamelCaseMorph(name),
    toPascalCaseMorph(name),
  ]);
  if (name.endsWith('L') && name.length > 1) {
    const left = `${name.slice(0, -1)}Left`;
    out.add(left);
    out.add(toCamelCaseMorph(left));
    out.add(toPascalCaseMorph(left));
  } else if (name.endsWith('R') && name.length > 1) {
    const right = `${name.slice(0, -1)}Right`;
    out.add(right);
    out.add(toCamelCaseMorph(right));
    out.add(toPascalCaseMorph(right));
  } else if (name.endsWith('Left') && name.length > 4) {
    const shortL = `${name.slice(0, -4)}L`;
    out.add(shortL);
    out.add(toCamelCaseMorph(shortL));
    out.add(toPascalCaseMorph(shortL));
  } else if (name.endsWith('Right') && name.length > 5) {
    const shortR = `${name.slice(0, -5)}R`;
    out.add(shortR);
    out.add(toCamelCaseMorph(shortR));
    out.add(toPascalCaseMorph(shortR));
  }
  return Array.from(out);
}

function pascalToSnake(name: string): string {
  return name
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .replace(/__+/g, '_')
    .toLowerCase();
}

function snakeToPascal(name: string): string {
  return name
    .split('_')
    .filter(Boolean)
    .map((part) => (part.length <= 2 ? part.toUpperCase() : part[0].toUpperCase() + part.slice(1)))
    .join('_');
}

function buildBoneNameCandidates(name: string): string[] {
  const out = new Set<string>([
    name,
    name.toLowerCase(),
    toCamelCaseMorph(name),
    toPascalCaseMorph(name),
    pascalToSnake(name),
    snakeToPascal(name),
  ]);
  if (name === 'Jaw' || name.toLowerCase() === 'jaw') {
    out.add('tmj_jaw');
  } else if (name.toLowerCase() === 'tmj_jaw') {
    out.add('Jaw');
  }
  // Category 2 canonical bone aliases (`PLAN_CAT2 §3.2`): Chest <-> Spine_03, LowerArm <-> ForeArm, Thigh/Shin <-> UpperLeg/LowerLeg
  const lower = name.toLowerCase();
  if (lower === 'chest') {
    out.add('Spine_03');
    out.add('spine_03');
  } else if (lower === 'spine_03') {
    out.add('Chest');
    out.add('chest');
  } else if (lower === 'lowerarm_l') {
    out.add('ForeArm_L');
  } else if (lower === 'forearm_l') {
    out.add('LowerArm_L');
  } else if (lower === 'lowerarm_r') {
    out.add('ForeArm_R');
  } else if (lower === 'forearm_r') {
    out.add('LowerArm_R');
  } else if (lower === 'thigh_l') {
    out.add('UpperLeg_L');
  } else if (lower === 'upperleg_l') {
    out.add('Thigh_L');
  } else if (lower === 'thigh_r') {
    out.add('UpperLeg_R');
  } else if (lower === 'upperleg_r') {
    out.add('Thigh_R');
  } else if (lower === 'shin_l') {
    out.add('LowerLeg_L');
  } else if (lower === 'lowerleg_l') {
    out.add('Shin_L');
  } else if (lower === 'shin_r') {
    out.add('LowerLeg_R');
  } else if (lower === 'lowerleg_r') {
    out.add('Shin_R');
  }
  return Array.from(out);
}

function disposeSourceMaterials(sourceScene: THREE.Object3D, keepTextures: Set<THREE.Texture>): void {
  sourceScene.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of mats) {
      if (!mat) continue;
      const anyMat = mat as unknown as Record<string, unknown>;
      for (const key of ['normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap', 'alphaMap']) {
        const tex = anyMat[key];
        if (tex instanceof THREE.Texture && !keepTextures.has(tex)) {
          tex.dispose();
        }
      }
      mat.dispose();
    }
  });
}

// ============================================================================
// RUNTIME IMPLEMENTATION
// ============================================================================

export class ThreeCharacter3DRuntime implements Character3DRuntimePort {
  private readonly options: ThreeCharacter3DRuntimeOptions;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly verletRibbon: VerletRibbon3D;

  private renderer: THREE.WebGLRenderer | null = null;
  private sobelController: SobelEdgePassController | null = null;
  private container: HTMLElement | null = null;
  private mountedCanvas: HTMLCanvasElement | null = null;
  private isHeadless = true;
  private disposed = false;

  private activeTier: SynthesisTier = 'fast_draft';
  private activeBundle: CharacterAssetBundle | null = null;

  private viewportWidth: number;
  private viewportHeight: number;
  private dpr: number;

  private orbitState = { yawDeg: 0, pitchDeg: 10, distance: 3.0 };
  private celUniformsState: Partial<CelBodyUniforms> = {};
  private hullUniformsState: Partial<InvertedHullUniforms> = {};
  private passToggles: RenderPassToggles = {
    cel: true,
    invertedHull: true,
    sobel: true,
  };
  private baseShadowColor: [number, number, number, number] = [0.18, 0.16, 0.24, 1.0];
  private ikArmReach: number | null = null;
  private squashScale: Vec3Tuple = [1, 1, 1];
  private groundPivot: Vec3Tuple = [0, 0, 0];
  private mirrored = false;
  private eyeGaze = { yawNorm: 0, pitchNorm: 0, pupilScale: 0 };
  private smearEnabled = false;
  private maxSmearSb = 0;
  private closeRangeSobelMode = false;
  private readonly steppedClock = new Stepped24FpsClock();
  private morphWeights = new Map<string, number>();
  private activeClipName: string | null = null;
  private activeClipLoop = true;

  private lastArmIkResult: TwoBoneIkResult | null = null;
  private lastLegIkResult: TwoBoneIkResult | null = null;
  private lastFootLockedPos: Vec3Tuple | null = null;

  // Reusable DQS & Smear scratch buffers (zero per-frame GC for both <=64 uniforms and 65..256 RGBA32F palette)
  private readonly dqsRotScratch = new Float32Array(64 * 4);
  private readonly dqsTransScratch = new Float32Array(64 * 4);
  private readonly dqsTexelScratch = new Float32Array(256 * 8);
  private readonly tmpWorldPosScratch = new THREE.Vector3();

  constructor(options: ThreeCharacter3DRuntimeOptions = {}) {
    this.options = options;
    this.viewportWidth =
      Number.isFinite(options.viewportWidth) && (options.viewportWidth as number) > 0
        ? Math.round(options.viewportWidth as number)
        : INVERTED_HULL_DEFAULTS.VIEWPORT_WIDTH_PX;
    this.viewportHeight =
      Number.isFinite(options.viewportHeight) && (options.viewportHeight as number) > 0
        ? Math.round(options.viewportHeight as number)
        : INVERTED_HULL_DEFAULTS.VIEWPORT_HEIGHT_PX;
    this.dpr =
      Number.isFinite(options.dpr) && (options.dpr as number) > 0
        ? Math.min(2, Math.max(1, options.dpr as number))
        : 1;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(
      38,
      this.viewportWidth / Math.max(1, this.viewportHeight),
      0.1,
      100
    );
    this.camera.layers.enable(0);
    this.camera.layers.enable(1);
    this.camera.layers.enable(2); // Layer-2 dry-brush arc ribbon (Pass 1 only, excluded from Pass 2 G-Buffer)
    this.updateCameraTransform();

    this.verletRibbon = new VerletRibbon3D(
      { nodeCount: 6, segmentLength: 0.14, floorY: 0.0, damping: 0.985, stiffness: 0.95 },
      [0, 1.4, 0]
    );

    this.sobelController = new SobelEdgePassController({
      width: this.viewportWidth,
      height: this.viewportHeight,
      dpr: this.dpr,
      cameraNear: this.camera.near,
      cameraFar: this.camera.far,
      normalThreshold: 1.5,
      depthThreshold: 0.08,
    });
  }

  /**
   * Initializes an offscreen WebGL2 renderer (alpha + premultipliedAlpha) for unified
   * Canvas2D compositing in `FilmDirectorStudio` (`S3-01`, `S3-02`), activating close-range
   * Sobel depth precision (`camera.far = 25`, `depthThreshold = 0.012`).
   */
  public async initOffscreen(): Promise<boolean> {
    if (this.disposed) return false;

    const canAttemptWebGL2 =
      !this.options.headlessFallback &&
      typeof document !== 'undefined' &&
      typeof document.createElement === 'function';

    if (canAttemptWebGL2) {
      try {
        if (!this.renderer) {
          const canvas = document.createElement('canvas');
          canvas.width = this.viewportWidth;
          canvas.height = this.viewportHeight;
          const gl2 =
            typeof canvas.getContext === 'function'
              ? canvas.getContext('webgl2', {
                  antialias: true,
                  alpha: true,
                  premultipliedAlpha: true,
                  preserveDrawingBuffer: true,
                })
              : null;

          if (gl2) {
            this.renderer = new THREE.WebGLRenderer({
              canvas,
              context: gl2 as WebGL2RenderingContext,
              antialias: true,
              powerPreference: 'high-performance',
              alpha: true,
              premultipliedAlpha: true,
            });
            this.renderer.outputColorSpace = THREE.SRGBColorSpace;
            this.renderer.setClearColor(0x000000, 0);
            this.renderer.setPixelRatio(this.dpr);
            this.renderer.setSize(this.viewportWidth, this.viewportHeight, false);
            this.mountedCanvas = this.renderer.domElement;
            this.isHeadless = false;
          } else {
            this.isHeadless = true;
          }
        } else {
          this.mountedCanvas = this.renderer.domElement;
          this.isHeadless = false;
        }
      } catch {
        this.renderer?.dispose();
        this.renderer = null;
        this.mountedCanvas = null;
        this.isHeadless = true;
      }
    } else {
      this.isHeadless = true;
    }

    this.setCloseRangeSobelMode(true);
    this.resize(this.viewportWidth, this.viewportHeight, this.dpr);
    return !this.isHeadless;
  }

  public getCanvas(): HTMLCanvasElement | null {
    return this.mountedCanvas;
  }

  public getWebGLRenderer(): THREE.WebGLRenderer | null {
    return this.renderer;
  }

  public getCamera(): THREE.PerspectiveCamera {
    return this.camera;
  }

  public getSteppedClock(): Stepped24FpsClock {
    return this.steppedClock;
  }

  public setCloseRangeSobelMode(enabled: boolean): void {
    if (this.disposed) return;
    this.closeRangeSobelMode = enabled;
    const targetFar = enabled ? 25 : 100;
    const targetDepthThresh = enabled ? 0.012 : 0.08;
    this.camera.far = targetFar;
    this.camera.updateProjectionMatrix();
    if (this.sobelController) {
      const ctrlAny = this.sobelController as unknown as {
        setCloseRangePrecision?: (cameraFar?: number, depthThreshold?: number) => void;
      };
      if (typeof ctrlAny.setCloseRangePrecision === 'function') {
        ctrlAny.setCloseRangePrecision(targetFar, targetDepthThresh);
      } else {
        this.sobelController.compositeMaterial.uniforms.uCameraFar.value = targetFar;
        this.sobelController.compositeMaterial.uniforms.uDepthThreshold.value = targetDepthThresh;
      }
    }
  }

  public async mount(container: HTMLElement): Promise<void> {
    if (this.disposed) return;

    // Idempotent mount on the same container
    if (this.container === container) {
      if (
        this.mountedCanvas &&
        typeof container.appendChild === 'function' &&
        this.mountedCanvas.parentElement !== container
      ) {
        container.appendChild(this.mountedCanvas);
      }
      return;
    }

    // Detach from any previous container cleanly before mounting to the new one
    if (this.container !== null) {
      this.unmount();
    }

    this.container = container;

    const containerAny = container as unknown as {
      clientWidth?: number;
      clientHeight?: number;
      appendChild?: (node: Node) => Node;
    };
    const nextW =
      typeof containerAny.clientWidth === 'number' && containerAny.clientWidth > 0
        ? containerAny.clientWidth
        : this.viewportWidth;
    const nextH =
      typeof containerAny.clientHeight === 'number' && containerAny.clientHeight > 0
        ? containerAny.clientHeight
        : this.viewportHeight;
    const winDpr =
      typeof window !== 'undefined' && typeof window.devicePixelRatio === 'number'
        ? window.devicePixelRatio
        : this.dpr;
    this.dpr = Math.min(2, Math.max(1, winDpr));

    const canAttemptWebGL2 =
      !this.options.headlessFallback &&
      typeof document !== 'undefined' &&
      typeof document.createElement === 'function';

    if (canAttemptWebGL2) {
      try {
        if (!this.renderer) {
          const canvas = document.createElement('canvas');
          const gl2 =
            typeof canvas.getContext === 'function'
              ? canvas.getContext('webgl2', { antialias: true, alpha: true })
              : null;

          if (gl2) {
            this.renderer = new THREE.WebGLRenderer({
              canvas,
              context: gl2 as WebGL2RenderingContext,
              antialias: true,
              powerPreference: 'high-performance',
              alpha: true,
            });
            this.renderer.setPixelRatio(this.dpr);
            this.renderer.setSize(nextW, nextH, false);
            this.mountedCanvas = this.renderer.domElement;
            this.isHeadless = false;
          } else {
            this.isHeadless = true;
          }
        } else {
          this.mountedCanvas = this.renderer.domElement;
          this.isHeadless = false;
        }

        if (
          this.mountedCanvas &&
          typeof containerAny.appendChild === 'function' &&
          this.mountedCanvas.parentElement !== container
        ) {
          containerAny.appendChild(this.mountedCanvas);
        }
      } catch {
        this.renderer?.dispose();
        this.renderer = null;
        this.mountedCanvas = null;
        this.isHeadless = true;
      }
    } else {
      this.isHeadless = true;
    }

    this.resize(nextW, nextH);
  }

  public unmount(): void {
    if (this.mountedCanvas && this.mountedCanvas.parentElement) {
      try {
        this.mountedCanvas.parentElement.removeChild(this.mountedCanvas);
      } catch {
        // Ignore DOM detach edge cases in mock environments
      }
    }
    this.container = null;
  }

  public async loadGlb(
    url: string,
    meta?: ModelMeta3D
  ): Promise<{ success: boolean; error?: string }> {
    const res = await this.hotSwapGlb(url, this.activeTier, meta);
    return res.success ? { success: true } : { success: false, error: res.error };
  }

  public async hotSwapGlb(
    url: string,
    tier: SynthesisTier,
    meta?: ModelMeta3D
  ): Promise<HotSwapResult> {
    if (this.disposed) {
      return {
        success: false,
        activeTier: this.activeTier,
        disposedPrevAssets: false,
        error: 'Runtime disposed',
      };
    }

    if (typeof url !== 'string' || url.trim().length === 0) {
      return {
        success: false,
        activeTier: this.activeTier,
        disposedPrevAssets: false,
        error: 'Invalid GLB URL',
      };
    }

    let incomingBundle: CharacterAssetBundle | null = null;
    try {
      const gltf = await this.parseGlbFromUrl(url);
      if (this.disposed) {
        return {
          success: false,
          activeTier: this.activeTier,
          disposedPrevAssets: false,
          error: 'Runtime disposed',
        };
      }

      const resolvedMeta = meta ?? extractEmbeddedMeta(gltf);
      if (resolvedMeta) {
        const metaValidation = validateZeroTemplateMeta(resolvedMeta);
        if (!metaValidation.valid) {
          return {
            success: false,
            activeTier: this.activeTier,
            disposedPrevAssets: false,
            error: metaValidation.reason ?? 'Zero-template metadata validation failed',
          };
        }
      }

      const customTextures = await resolveCustomTexturesFromGltf(gltf);
      if (this.disposed) {
        return {
          success: false,
          activeTier: this.activeTier,
          disposedPrevAssets: false,
          error: 'Runtime disposed',
        };
      }

      incomingBundle = this.buildAssetBundleFromGltf(gltf, customTextures);
      if (this.disposed) {
        this.disposeAssetBundle(incomingBundle);
        return {
          success: false,
          activeTier: this.activeTier,
          disposedPrevAssets: false,
          error: 'Runtime disposed',
        };
      }
      if (incomingBundle.pairs.length === 0) {
        this.disposeAssetBundle(incomingBundle);
        return {
          success: false,
          activeTier: this.activeTier,
          disposedPrevAssets: false,
          error: 'GLB contains no renderable mesh primitives',
        };
      }
    } catch (err) {
      if (incomingBundle) {
        this.disposeAssetBundle(incomingBundle);
      }
      return {
        success: false,
        activeTier: this.activeTier,
        disposedPrevAssets: false,
        error: err instanceof Error ? err.message : String(err),
      };
    }

    // Atomic swap: only mutate active scene state after incoming bundle is validated & built
    const prevBundle = this.activeBundle;
    if (prevBundle) {
      this.scene.remove(prevBundle.root);
    }

    this.activeBundle = incomingBundle;
    this.activeTier = tier;
    this.scene.add(incomingBundle.root);

    // Transfer runtime state (uniforms, morphs, animation, DQS, camera) onto incoming bundle
    this.applyStateToActiveBundle();
    this.syncDqsToActiveBundle();
    this.updateCameraTransform();

    let disposedPrevAssets = false;
    if (prevBundle) {
      this.disposeAssetBundle(prevBundle);
      disposedPrevAssets = true;
    }

    return {
      success: true,
      activeTier: this.activeTier,
      disposedPrevAssets,
    };
  }

  public setAnimation(clipName: string, loop = true): void {
    if (this.disposed) return;
    this.activeClipName = clipName;
    this.activeClipLoop = loop;

    const bundle = this.activeBundle;
    if (!bundle || !bundle.mixer) return;

    if (bundle.activeAction) {
      bundle.activeAction.stop();
      bundle.activeAction = null;
    }

    if (!clipName) return;

    const clip =
      bundle.animations.find((c) => c.name === clipName) ??
      THREE.AnimationClip.findByName(bundle.animations, clipName);
    if (!clip) return;

    const action = bundle.mixer.clipAction(clip);
    action.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
    action.clampWhenFinished = !loop;
    action.reset().play();
    bundle.activeAction = action;
  }

  public setMorphTargetWeight(name: string, weight: number): void {
    if (this.disposed) return;
    if (typeof name !== 'string' || name.length === 0) return;

    const clamped = Number.isFinite(weight) ? clamp(weight, 0, 1) : 0;
    this.morphWeights.set(name, clamped);

    const bundle = this.activeBundle;
    if (!bundle) return;

    this.applySingleMorphToBundle(bundle, name, clamped);

    const lower = name.toLowerCase();
    if (
      lower.includes('eyeblink') ||
      lower.includes('eyewide') ||
      lower.includes('cheeksquint') ||
      lower.includes('eyelook') ||
      lower.includes('lidupper') ||
      lower.includes('eyesquint') ||
      lower.includes('wink') ||
      lower.includes('jaw') ||
      lower.includes('mouth') ||
      lower.includes('smile') ||
      lower.includes('frown') ||
      lower.includes('brow')
    ) {
      this.applyFacialCouplingToBundle(bundle);
    }
  }

  /**
   * Phase 7A: Applies a complete co-articulated 3D facial acting frame (`FacialActing3DFrame`)
   * atomically across all 16 FACS morph targets (both Cel + InvertedHull meshes), Eye gaze,
   * Jaw/Tongue speech articulation, and subtle emotion Head/Chest/Shoulder attitude offsets.
   */
  public applyFacialActingFrame(frame: FacialActing3DFrame): void {
    if (this.disposed) return;
    const bundle = this.activeBundle;
    if (!bundle) return;

    for (const [name, rawW] of Object.entries(frame.morphWeights)) {
      const w = Number.isFinite(rawW) ? clamp(rawW, 0, 1) : 0;
      this.morphWeights.set(name, w);
      this.applySingleMorphToBundle(bundle, name, w);
    }

    this.eyeGaze.yawNorm = clamp(frame.eyeYawNorm, -1, 1);
    this.eyeGaze.pitchNorm = clamp(frame.eyePitchNorm, -1, 1);
    this.applyFacialCouplingToBundle(bundle);

    const applyRelEuler = (
      boneName: string,
      rx: number,
      ry: number,
      rz: number
    ): void => {
      const bone = this.findBundleBone(bundle, boneName);
      if (!bone) return;
      const rest = bundle.boneRestQuats.get(bone);
      if (rest) {
        bone.quaternion.copy(rest);
      }
      const qOff = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(
          Number.isFinite(rx) ? rx : 0,
          Number.isFinite(ry) ? ry : 0,
          Number.isFinite(rz) ? rz : 0,
          'YXZ'
        )
      );
      bone.quaternion.multiply(qOff).normalize();
    };

    applyRelEuler('Jaw', frame.jawPitchRad, 0, 0);
    applyRelEuler('Tongue_Base', frame.tongueBasePitchRad, 0, 0);
    applyRelEuler('Tongue_Apex', frame.tongueApexPitchRad, 0, 0);
    applyRelEuler('Head', frame.headAccentPitchRad, 0, frame.headAccentRollRad);
    applyRelEuler('Chest', frame.chestPitchRad, 0, 0);
    applyRelEuler('Shoulder_L', 0, 0, frame.shoulderLiftRad);
    applyRelEuler('Shoulder_R', 0, 0, -frame.shoulderLiftRad);

    bundle.root.updateMatrixWorld(true);
  }

  public setCelShadingUniforms(uniforms: Partial<CelBodyUniforms>): void {
    if (this.disposed) return;
    if (
      uniforms.uShadowColor &&
      uniforms.uShadowColor.every((v) => typeof v === 'number' && Number.isFinite(v))
    ) {
      this.baseShadowColor = [
        uniforms.uShadowColor[0],
        uniforms.uShadowColor[1],
        uniforms.uShadowColor[2],
        uniforms.uShadowColor[3],
      ];
    }
    this.celUniformsState = {
      ...this.celUniformsState,
      ...uniforms,
    };

    const bundle = this.activeBundle;
    if (!bundle) return;
    const effectivePatch: Partial<CelBodyUniforms> = this.passToggles.cel
      ? this.celUniformsState
      : { ...this.celUniformsState, uShadowColor: [1, 1, 1, 1] };
    for (const pair of bundle.pairs) {
      applyCelUniformsPatch(pair.celMaterial, effectivePatch);
    }
  }

  public setRenderPassToggles(toggles: Partial<RenderPassToggles>): void {
    if (this.disposed) return;
    this.passToggles = {
      cel: typeof toggles.cel === 'boolean' ? toggles.cel : this.passToggles.cel,
      invertedHull:
        typeof toggles.invertedHull === 'boolean'
          ? toggles.invertedHull
          : this.passToggles.invertedHull,
      sobel: typeof toggles.sobel === 'boolean' ? toggles.sobel : this.passToggles.sobel,
    };
    this.applyRenderPassTogglesToActiveState();
  }

  public getRenderPassToggles(): RenderPassToggles {
    return { ...this.passToggles };
  }

  public setIkArmReach(reach01: number | null): void {
    if (this.disposed) return;
    if (reach01 === null || !Number.isFinite(reach01)) {
      const hadIk = this.ikArmReach !== null;
      this.ikArmReach = null;
      if (hadIk && this.activeBundle) {
        this.restoreRestArmPose(this.activeBundle);
        this.activeBundle.root.updateMatrixWorld(true);
        this.syncDqsToActiveBundle();
      }
      return;
    }

    this.ikArmReach = clamp(reach01, 0, 1);
    if (this.activeBundle) {
      this.applyIkArmPoseOverride(this.activeBundle, this.ikArmReach);
      this.activeBundle.root.updateMatrixWorld(true);
      this.syncDqsToActiveBundle();
    }
  }

  public setInvertedHullUniforms(uniforms: Partial<InvertedHullUniforms>): void {
    if (this.disposed) return;
    this.hullUniformsState = {
      ...this.hullUniformsState,
      ...uniforms,
    };

    const bundle = this.activeBundle;
    if (!bundle) return;
    for (const pair of bundle.pairs) {
      if (!pair.hullMaterial) continue;
      applyInvertedHullUniformsPatch(pair.hullMaterial, {
        ...this.hullUniformsState,
        viewportWidth: this.viewportWidth,
        viewportHeight: this.viewportHeight,
      });
    }
  }

  public setCharacterMirror(mirrored: boolean): void {
    if (this.disposed) return;
    this.mirrored = Boolean(mirrored);
    this.applyMirrorToActiveBundle();
  }

  public setGroundPivot(pivot: Vec3Tuple): void {
    if (this.disposed) return;
    this.groundPivot = [
      Number.isFinite(pivot[0]) ? pivot[0] : 0,
      Number.isFinite(pivot[1]) ? pivot[1] : 0,
      Number.isFinite(pivot[2]) ? pivot[2] : 0,
    ];
    this.applySquashScaleToMaterials();
  }

  public setEyeGaze(yawNorm: number, pitchNorm: number, pupilScale = this.eyeGaze.pupilScale): void {
    if (this.disposed) return;
    this.eyeGaze = {
      yawNorm: Number.isFinite(yawNorm) ? clamp(yawNorm, -1, 1) : 0,
      pitchNorm: Number.isFinite(pitchNorm) ? clamp(pitchNorm, -1, 1) : 0,
      pupilScale: Number.isFinite(pupilScale) ? clamp(pupilScale, -0.4, 0.4) : 0,
    };
    if (this.activeBundle) {
      this.applyFacialCouplingToBundle(this.activeBundle);
      this.activeBundle.root.updateMatrixWorld(true);
      this.syncDqsToActiveBundle();
    }
  }

  /**
   * Advances `Stepped24FpsClock`, computes deterministic `boneVel` over `[tPoseSec - 1/24, tPoseSec]`
   * (held across 60 Hz refreshes, zero during `inHitStop` or static holds), updates `uSmearVelTex`,
   * and drives Layer-2 dry-brush arc ribbon when `max(s_b) > 0.35`.
   */
  public setSteppedPoseClock(input: Stepped24FpsClockInput): Stepped24FpsClockState {
    const state = this.steppedClock.step(input);
    if (this.disposed) return state;

    const bundle = this.activeBundle;
    if (!bundle) return state;

    if (input.inHitStop || input.inSnapHold) {
      this.zeroSmearVelocity(bundle);
      return state;
    }

    if (state.shouldComputeSmearVel) {
      this.computeDeterministicSmearVelocity(bundle, state.tPoseSec, state.isOn1s);
    }
    if (state.blinkBeforeTurnWeight > 0) {
      for (const side of ['Left', 'Right'] as const) {
        const rawBlink = this.morphWeights.get(`eyeBlink${side}`) ?? 0;
        this.applySingleMorphToBundle(
          bundle,
          `eyeBlink${side}`,
          Math.max(rawBlink, state.blinkBeforeTurnWeight)
        );
      }
      this.applyFacialCouplingToBundle(bundle, state.blinkBeforeTurnWeight);
    }
    return state;
  }

  public setCameraOrbit(yawDeg: number, pitchDeg: number, distance: number): void {
    if (this.disposed) return;
    this.orbitState = {
      yawDeg: Number.isFinite(yawDeg) ? yawDeg : this.orbitState.yawDeg,
      pitchDeg: Number.isFinite(pitchDeg) ? clamp(pitchDeg, -89, 89) : this.orbitState.pitchDeg,
      distance: Number.isFinite(distance) ? Math.max(0.1, distance) : this.orbitState.distance,
    };
    this.updateCameraTransform();
  }

  public resize(width: number, height: number, dprOverride?: number): void {
    if (this.disposed) return;
    const safeW = Number.isFinite(width) && width >= 1 ? Math.round(width) : this.viewportWidth;
    const safeH = Number.isFinite(height) && height >= 1 ? Math.round(height) : this.viewportHeight;

    if (typeof dprOverride === 'number' && Number.isFinite(dprOverride) && dprOverride > 0) {
      this.dpr = clamp(dprOverride, 0.5, 2);
    }

    this.viewportWidth = safeW;
    this.viewportHeight = safeH;

    this.camera.aspect = safeW / Math.max(1, safeH);
    this.camera.updateProjectionMatrix();

    if (this.renderer) {
      this.renderer.setPixelRatio(this.dpr);
      this.renderer.setSize(safeW, safeH, false);
    }
    if (this.sobelController) {
      this.sobelController.resize(safeW, safeH, this.dpr);
      if (this.closeRangeSobelMode) {
        this.camera.far = 25;
        this.camera.updateProjectionMatrix();
      }
    }
    if (this.activeBundle) {
      for (const pair of this.activeBundle.pairs) {
        if (!pair.hullMaterial) continue;
        applyInvertedHullUniformsPatch(pair.hullMaterial, {
          viewportWidth: safeW,
          viewportHeight: safeH,
        });
      }
    }
  }

  public renderFrame(dtSec = 1 / 60): void {
    if (this.disposed) return;
    const clampedDt = Number.isFinite(dtSec) ? clamp(dtSec, 0, 0.1) : 1 / 60;

    if (this.activeBundle) {
      if (this.activeBundle.mixer && clampedDt > 0) {
        this.activeBundle.mixer.update(clampedDt);
      }
      if (this.ikArmReach !== null) {
        this.applyIkArmPoseOverride(this.activeBundle, this.ikArmReach);
      }
      this.activeBundle.root.updateMatrixWorld(true);
      if (clampedDt > 0 && this.activeBundle.xpbdBank.getChainCount() > 0) {
        this.activeBundle.xpbdBank.step(clampedDt, this.squashScale, [0, 0, 0], this.groundPivot[1]);
      }
      this.syncDqsToActiveBundle();
    }

    if (!this.isHeadless && this.renderer && this.sobelController) {
      this.sobelController.render(this.renderer, this.scene, this.camera, null);
    }
  }

  public stepKinematics(dtSec: number, params: KinematicStepParams = {}): void {
    if (this.disposed) return;
    const clampedDt = Number.isFinite(dtSec) ? clamp(dtSec, 0, 0.25) : 1 / 60;

    if (params.armIk) {
      this.lastArmIkResult = solveTwoBoneIk3D(params.armIk);
    }
    if (params.legIk) {
      this.lastLegIkResult = solveTwoBoneIk3D(params.legIk);
    }
    if (params.footPos) {
      this.lastFootLockedPos = applyGroundFootLock(
        params.footPos,
        params.lockedAnchorXZ ?? null,
        params.stanceWeight01 ?? 1.0,
        params.floorY ?? 0.0
      );
    } else if (this.lastLegIkResult) {
      this.lastFootLockedPos = applyGroundFootLock(
        this.lastLegIkResult.endPos,
        params.lockedAnchorXZ ?? null,
        params.stanceWeight01 ?? 0.0,
        params.floorY ?? 0.0
      );
    }

    if (params.groundPivot) {
      this.groundPivot = [
        Number.isFinite(params.groundPivot[0]) ? params.groundPivot[0] : 0,
        Number.isFinite(params.groundPivot[1]) ? params.groundPivot[1] : 0,
        Number.isFinite(params.groundPivot[2]) ? params.groundPivot[2] : 0,
      ];
    }

    if (typeof params.squashSy === 'number') {
      this.squashScale = computeVolumePreservingSquashScale(
        params.squashSy,
        params.minSy,
        params.maxSy
      );
      this.applySquashScaleToMaterials();
    } else if (params.groundPivot) {
      this.applySquashScaleToMaterials();
    }

    this.verletRibbon.step(clampedDt, params.ribbonAnchor, params.windAccel);
    if (this.activeBundle && this.activeBundle.xpbdBank.getChainCount() > 0) {
      this.activeBundle.xpbdBank.step(
        clampedDt,
        this.squashScale,
        params.windAccel ?? [0, 0, 0],
        params.floorY ?? this.groundPivot[1]
      );
    }

    if (params.boneMatrices && params.boneMatrices.length > 0) {
      this.applyBoneMatricesToMaterials(params.boneMatrices);
    } else {
      if (this.activeBundle && this.ikArmReach !== null) {
        this.applyIkArmPoseOverride(this.activeBundle, this.ikArmReach);
        this.activeBundle.root.updateMatrixWorld(true);
      }
      this.syncDqsToActiveBundle();
    }
  }

  public getLastKinematicState(): {
    armIk: TwoBoneIkResult | null;
    legIk: TwoBoneIkResult | null;
    footLockedPos: Vec3Tuple | null;
    squashScale: Vec3Tuple;
    ribbonPositions: Vec3Tuple[];
  } {
    return {
      armIk: this.lastArmIkResult,
      legIk: this.lastLegIkResult,
      footLockedPos: this.lastFootLockedPos,
      squashScale: [...this.squashScale] as Vec3Tuple,
      ribbonPositions: this.verletRibbon.getPositions(),
    };
  }

  public getVramEstimateMb(): number {
    if (this.disposed) return 0;

    let totalBytes = 0;

    if (this.sobelController) {
      totalBytes += this.sobelController.getTotalRenderTargetVramBytes();
    }

    if (this.activeBundle) {
      for (const geom of this.activeBundle.sharedGeometries) {
        for (const attr of Object.values(geom.attributes)) {
          if (attr && attr.array) {
            totalBytes += attr.array.byteLength;
          }
        }
        if (geom.index && geom.index.array) {
          totalBytes += geom.index.array.byteLength;
        }
        for (const morphList of Object.values(geom.morphAttributes)) {
          if (!Array.isArray(morphList)) continue;
          for (const mAttr of morphList) {
            if (mAttr && mAttr.array) {
              totalBytes += mAttr.array.byteLength;
            }
          }
        }
      }

      for (const tex of this.activeBundle.uniqueTextures) {
        totalBytes += estimateTextureBytes(tex);
      }

      const seenDynTextures = new Set<THREE.DataTexture>();
      if (this.activeBundle.dualQuatPaletteTex) {
        seenDynTextures.add(this.activeBundle.dualQuatPaletteTex);
      }
      for (const tex of this.activeBundle.dualQuatPaletteTexBySkeleton.values()) {
        seenDynTextures.add(tex);
      }
      if (this.activeBundle.smearVelTex) {
        seenDynTextures.add(this.activeBundle.smearVelTex);
      }
      for (const smearState of this.activeBundle.smearBySkeleton.values()) {
        seenDynTextures.add(smearState.smearVelTex);
      }
      for (const dynTex of seenDynTextures) {
        totalBytes += estimateTextureBytes(dynTex);
      }
    }

    return Number((totalBytes / (1024 * 1024)).toFixed(4));
  }

  public getTelemetry(): RuntimeBudgetTelemetry {
    const bundle = this.activeBundle;
    const celCount = bundle ? bundle.pairs.length : 0;
    const hullCount = bundle ? bundle.pairs.filter((p) => p.hullMesh !== null).length : 0;
    const ribbonCall = bundle?.arcRibbonMesh?.visible ? 1 : 0;
    const sobelCompositeCall = celCount > 0 ? 1 : 0;
    const structuralDrawCalls =
      celCount > 0 ? celCount + hullCount + celCount + sobelCompositeCall + ribbonCall : 0;

    const sobelCalls = this.sobelController?.getLastRenderDrawCalls() ?? 0;

    const rendererCalls =
      !this.isHeadless && this.renderer && sobelCalls > 0
        ? sobelCalls
        : structuralDrawCalls;

    const drawCalls = this.disposed ? 0 : rendererCalls;
    const vramMb = this.getVramEstimateMb();

    return {
      drawCalls,
      maxDrawCalls: RUNTIME_MAX_DRAW_CALLS,
      vramMb,
      maxVramMb: RUNTIME_MAX_VRAM_MB,
      withinBudget: drawCalls <= RUNTIME_MAX_DRAW_CALLS && vramMb <= RUNTIME_MAX_VRAM_MB,
      activeTier: this.activeTier,
      vertexCount: bundle ? bundle.vertexCount : 0,
      boneCount: bundle ? bundle.boneCount : 0,
      morphTargetCount: bundle ? bundle.morphTargetCount : 0,
      isHeadless: this.isHeadless,
    };
  }

  public getActiveBundleDebugInfo(): {
    primitiveCount: number;
    sharedGeometryCount: number;
    activeMeshes: THREE.Mesh[];
    celMaterials: CelBodyShaderMaterial[];
    hullMaterials: InvertedHullShaderMaterial[];
    gbufferMaterial: THREE.ShaderMaterial | null;
    dualQuatPaletteTex: THREE.DataTexture | null;
    smearVelTex: THREE.DataTexture | null;
    xpbdChainCount: number;
    maxSmearSb: number;
  } {
    const bundle = this.activeBundle;
    if (!bundle) {
      return {
        primitiveCount: 0,
        sharedGeometryCount: 0,
        activeMeshes: [],
        celMaterials: [],
        hullMaterials: [],
        gbufferMaterial: this.sobelController?.gbufferMaterial ?? null,
        dualQuatPaletteTex: null,
        smearVelTex: null,
        xpbdChainCount: 0,
        maxSmearSb: this.maxSmearSb,
      };
    }
    return {
      primitiveCount: bundle.pairs.length,
      sharedGeometryCount: bundle.sharedGeometries.size,
      activeMeshes: bundle.pairs.flatMap((p) => (p.hullMesh ? [p.celMesh, p.hullMesh] : [p.celMesh])),
      celMaterials: bundle.pairs.map((p) => p.celMaterial),
      hullMaterials: bundle.pairs
        .map((p) => p.hullMaterial)
        .filter((m): m is InvertedHullShaderMaterial => m !== null),
      gbufferMaterial: this.sobelController?.gbufferMaterial ?? null,
      dualQuatPaletteTex: bundle.dualQuatPaletteTex,
      smearVelTex: bundle.smearVelTex,
      xpbdChainCount: bundle.xpbdBank.getChainCount(),
      maxSmearSb: this.maxSmearSb,
    };
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.unmount();

    if (this.activeBundle) {
      this.scene.remove(this.activeBundle.root);
      this.disposeAssetBundle(this.activeBundle);
      this.activeBundle = null;
    }

    if (this.sobelController) {
      this.sobelController.dispose();
      this.sobelController = null;
    }

    if (this.renderer) {
      if (typeof this.renderer.forceContextLoss === 'function') {
        try {
          this.renderer.forceContextLoss();
        } catch {
          // Ignore headless/mock renderer context-loss errors
        }
      }
      this.renderer.dispose();
      this.renderer = null;
    }

    this.mountedCanvas = null;
    this.morphWeights.clear();
  }

  // ==========================================================================
  // PRIVATE RUNTIME HELPERS
  // ==========================================================================

  private async parseGlbFromUrl(url: string): Promise<GLTF> {
    const loader: GltfLoaderLike = this.options.gltfLoaderOverride ?? new GLTFLoader();

    const dataBuf = decodeDataUrlToArrayBuffer(url);
    if (dataBuf) {
      if (typeof loader.parseAsync === 'function') {
        return await loader.parseAsync(dataBuf, '');
      }
      if (typeof loader.parse === 'function') {
        return await new Promise<GLTF>((resolve, reject) => {
          loader.parse!(dataBuf, '', resolve, reject);
        });
      }
    }

    if (
      isCacheableGlbUrl(url) &&
      typeof fetch === 'function' &&
      !this.options.gltfLoaderOverride?.loadAsync &&
      (typeof loader.parseAsync === 'function' || typeof loader.parse === 'function')
    ) {
      const cachedBuf = await fetchGlbArrayBuffer(url);
      if (typeof loader.parseAsync === 'function') {
        return await loader.parseAsync(cachedBuf, '');
      }
      return await new Promise<GLTF>((resolve, reject) => {
        loader.parse!(cachedBuf, '', resolve, reject);
      });
    }

    if (typeof loader.loadAsync === 'function') {
      return await loader.loadAsync(url);
    }

    throw new Error('GLTFLoader adapter lacks loadAsync/parseAsync');
  }

  private buildAssetBundleFromGltf(
    gltf: GLTF,
    customTextures: CustomGltfTextures = {
      albedoTex: null,
      inkAoTex: null,
      materialCtrlTex: null,
      faceAtlasTex: null,
      materialControlMeta: null,
      faceAtlasMeta: null,
      secondaryChains: [],
    }
  ): CharacterAssetBundle {
    const sourceRoot = gltf.scene ?? gltf.scenes?.[0];
    if (!sourceRoot) {
      throw new Error('GLTF asset has no scene');
    }

    sourceRoot.updateMatrixWorld(true);

    const bundleRoot = new THREE.Group();
    bundleRoot.name = 'KagitCharacter3DRoot';

    const pairs: PassPrimitivePair[] = [];
    const sharedGeometries = new Set<THREE.BufferGeometry>();
    const uniqueTextures = new Set<THREE.Texture>();
    const skeletonSet = new Set<THREE.Skeleton>();

    // Register resolved custom textures before disposeSourceMaterials() runs (`S1-8`)
    if (customTextures.albedoTex) uniqueTextures.add(customTextures.albedoTex);
    if (customTextures.inkAoTex) uniqueTextures.add(customTextures.inkAoTex);
    if (customTextures.materialCtrlTex) uniqueTextures.add(customTextures.materialCtrlTex);
    if (customTextures.faceAtlasTex) uniqueTextures.add(customTextures.faceAtlasTex);

    let totalVertices = 0;
    let maxMorphCount = 0;
    let maxBoneCount = 0;

    // Snapshot source meshes and bone roots before reparenting so ancestor world transforms
    // (e.g. Armature translation/scale) are preserved identically.
    const sourceMeshes: Array<{ mesh: THREE.Mesh; matrixWorld: THREE.Matrix4 }> = [];
    const boneRoots: Array<{ bone: THREE.Object3D; parent: THREE.Object3D | null }> = [];
    sourceRoot.traverse((obj) => {
      const bone = obj as THREE.Bone;
      if (bone.isBone && (!bone.parent || !(bone.parent as THREE.Bone).isBone)) {
        boneRoots.push({ bone, parent: bone.parent });
      }
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.geometry) {
        sourceMeshes.push({ mesh, matrixWorld: mesh.matrixWorld.clone() });
      }
    });

    const parentHolders = new Map<THREE.Object3D, THREE.Group>();
    const identityMat = new THREE.Matrix4();
    for (const { bone, parent } of boneRoots) {
      if (parent && !parent.matrixWorld.equals(identityMat)) {
        let holder = parentHolders.get(parent);
        if (!holder) {
          holder = new THREE.Group();
          holder.name = parent.name || 'ArmatureHolder';
          parent.matrixWorld.decompose(holder.position, holder.quaternion, holder.scale);
          bundleRoot.add(holder);
          parentHolders.set(parent, holder);
        }
        holder.add(bone);
      } else {
        bundleRoot.add(bone);
      }
    }

    const bbox = new THREE.Box3();
    const worldPos = new THREE.Vector3();
    const worldQuat = new THREE.Quaternion();
    const worldScale = new THREE.Vector3();

    const matMeta = customTextures.materialControlMeta;
    const faceMeta = customTextures.faceAtlasMeta;

    for (const { mesh: srcMesh, matrixWorld } of sourceMeshes) {
      const sharedGeom = srcMesh.geometry;
      sharedGeometries.add(sharedGeom);

      const disableHull =
        (srcMesh.userData as { disableInvertedHull?: boolean } | undefined)?.disableInvertedHull === true ||
        (srcMesh.parent?.userData as { disableInvertedHull?: boolean } | undefined)?.disableInvertedHull === true;
      const isFacialSubmesh = srcMesh.name === 'facial_eyes_mouth' || disableHull;

      ensureSmoothNormalAttribute(sharedGeom);
      ensureSkinningAttributes(sharedGeom);
      ensureInkWeightAttribute(sharedGeom, isFacialSubmesh ? 0.12 : 0.55);
      ensureHeadFrontAttribute(sharedGeom, isFacialSubmesh ? 0.60 : 0.0);

      const posAttr = sharedGeom.getAttribute('position');
      if (posAttr) {
        totalVertices += posAttr.count;
      }

      const morphPos = sharedGeom.morphAttributes.position;
      if (Array.isArray(morphPos)) {
        maxMorphCount = Math.max(maxMorphCount, morphPos.length);
      }

      const { paletteTex: extractedPaletteTex, baseColor } = extractPaletteAndBaseColor(srcMesh.material);
      const paletteTex = extractedPaletteTex ?? customTextures.albedoTex;
      if (paletteTex) {
        uniqueTextures.add(paletteTex);
      }

      const skinnedSrc = srcMesh as THREE.SkinnedMesh;
      const skeleton = skinnedSrc.isSkinnedMesh && skinnedSrc.skeleton ? skinnedSrc.skeleton : null;
      if (skeleton) {
        skeletonSet.add(skeleton);
        maxBoneCount = Math.max(maxBoneCount, skeleton.bones.length);
      }

      const useDqs = skeleton !== null && skeleton.bones.length > 0;
      const useDqsTex = skeleton !== null && skeleton.bones.length > 64;
      const boneCount = skeleton ? skeleton.bones.length : 0;

      // Pre-DQS uSquashScale kept neutral [1,1,1] (`S3-06`); post-DQS uPostSquashScale applied around uGroundPivot
      const celMaterial = createCelBodyMaterial({
        paletteTex,
        baseColor: baseColor ?? undefined,
        useDqs,
        useDqsTex,
        dqsBoneCount: boneCount,
        squashScale: [1, 1, 1],
      });

      // Bind 3-texture split, eye/teeth UV rects, face atlas & post-DQS squash uniforms if present
      if (customTextures.inkAoTex) {
        setUniformScalar(celMaterial, 'uInkAoTex', customTextures.inkAoTex);
        setUniformScalar(celMaterial, 'uHasInkAoTex', 1.0);
      }
      if (customTextures.materialCtrlTex) {
        setUniformScalar(celMaterial, 'uMaterialCtrlTex', customTextures.materialCtrlTex);
        setUniformScalar(celMaterial, 'uHasMaterialCtrlTex', 1.0);
      }
      const isReal3dFace = customTextures.faceMode === 'real_3d';
      if (customTextures.faceAtlasTex && !isReal3dFace) {
        setUniformScalar(celMaterial, 'uFaceAtlasTex', customTextures.faceAtlasTex);
        setUniformScalar(celMaterial, 'uHasFaceAtlasTex', 1.0);
      } else {
        setUniformScalar(celMaterial, 'uHasFaceAtlasTex', 0.0);
      }
      if (matMeta) {
        const setRect = (uName: string, raw: unknown) => {
          if (Array.isArray(raw) && raw.length >= 4) {
            setUniformVec(
              celMaterial,
              uName,
              Number(raw[0]) || 0,
              Number(raw[1]) || 0,
              Number(raw[2]) || 0,
              Number(raw[3]) || 0
            );
          }
        };
        setRect('uEyeUvRectL', matMeta.eyeUvRectL);
        setRect('uEyeUvRectR', matMeta.eyeUvRectR);
        setRect('uTeethUpperUvRect', matMeta.teethUpperUvRect ?? matMeta.teethUvRect);
        setRect('uTeethLowerUvRect', matMeta.teethLowerUvRect ?? matMeta.teethUvRect);
        if (matMeta.irisSpec && typeof matMeta.irisSpec === 'object') {
          const parsedIris = parseIrisSpecMetadata(matMeta.irisSpec);
          setUniformVec(
            celMaterial,
            'uIrisRadiusXY',
            parsedIris.irisRadiusXY[0],
            parsedIris.irisRadiusXY[1]
          );
          setUniformScalar(celMaterial, 'uPupilAspect', parsedIris.pupilAspect);
          if (parsedIris.irisColor) {
            setUniformVec(
              celMaterial,
              'uIrisColor',
              parsedIris.irisColor[0],
              parsedIris.irisColor[1],
              parsedIris.irisColor[2]
            );
          }
          if (parsedIris.limbusColor) {
            setUniformVec(
              celMaterial,
              'uLimbusColor',
              parsedIris.limbusColor[0],
              parsedIris.limbusColor[1],
              parsedIris.limbusColor[2]
            );
          }
        }
      }
      if (faceMeta) {
        const cols = Number(faceMeta.cols) || 5;
        const rows = Number(faceMeta.rows) || 2;
        const activeEyeCol = Number(faceMeta.activeEyeCol ?? 0) || 0;
        const activeMouthCol = Number(faceMeta.activeMouthCol ?? 0) || 0;
        const activeCol = Number(faceMeta.activeMouthCol ?? faceMeta.activeEyeCol ?? 0) || 0;
        // Track B artist_flat_locked: f01 resting neutral+rest sets w=0.0 so raw artist albedo renders untouched!
        const initWeight =
          customTextures.faceMode === 'artist_flat_locked' && activeEyeCol === 0 && activeMouthCol === 0
            ? 0.0
            : 1.0;
        setUniformVec(celMaterial, 'uFaceAtlasMeta', cols, rows, activeCol, initWeight);
        setUniformScalar(celMaterial, 'uFaceAtlasEyeCol', activeEyeCol);
        setUniformScalar(celMaterial, 'uFaceAtlasMouthCol', activeMouthCol);
        const setBounds = (uName: string, raw: unknown) => {
          if (Array.isArray(raw) && raw.length >= 4) {
            setUniformVec(
              celMaterial,
              uName,
              Number(raw[0]) || 0,
              Number(raw[1]) || 0,
              Number(raw[2]) || 0,
              Number(raw[3]) || 0
            );
          }
        };
        setBounds('uFaceAtlasUvBounds', faceMeta.uvBounds);
        setBounds('uFaceAtlasEyeBounds', faceMeta.eyeUvBounds);
        setBounds('uFaceAtlasMouthBounds', faceMeta.mouthUvBounds);
        if (Array.isArray(faceMeta.headCenter) && faceMeta.headCenter.length >= 3) {
          setUniformVec(
            celMaterial,
            'uHeadCenter',
            Number(faceMeta.headCenter[0]) || 0,
            Number(faceMeta.headCenter[1]) || 1.55,
            Number(faceMeta.headCenter[2]) || 0.02
          );
        }
        if (Array.isArray(faceMeta.headRadii) && faceMeta.headRadii.length >= 3) {
          setUniformVec(
            celMaterial,
            'uHeadRadii',
            Number(faceMeta.headRadii[0]) || 0.12,
            Number(faceMeta.headRadii[1]) || 0.14,
            Number(faceMeta.headRadii[2]) || 0.12
          );
        }
      }

      const hullMaterial = disableHull
        ? null
        : createInvertedHullMaterial({
            viewportWidth: this.viewportWidth,
            viewportHeight: this.viewportHeight,
            useDqs,
            useDqsTex,
            dqsBoneCount: boneCount,
            squashScale: [1, 1, 1],
          });

      let celMesh: THREE.Mesh;
      let hullMesh: THREE.Mesh | null = null;

      if (skeleton) {
        const celSkinned = new THREE.SkinnedMesh(sharedGeom, celMaterial);
        celSkinned.bind(skeleton, skinnedSrc.bindMatrix);
        celMesh = celSkinned;
        if (hullMaterial) {
          const hullSkinned = new THREE.SkinnedMesh(sharedGeom, hullMaterial);
          hullSkinned.bind(skeleton, skinnedSrc.bindMatrix);
          hullMesh = hullSkinned;
        }
      } else {
        celMesh = new THREE.Mesh(sharedGeom, celMaterial);
        if (hullMaterial) {
          hullMesh = new THREE.Mesh(sharedGeom, hullMaterial);
        }
      }

      celMesh.name = `${srcMesh.name || 'Character'}_CelBody`;
      celMesh.layers.set(0);

      matrixWorld.decompose(worldPos, worldQuat, worldScale);
      celMesh.position.copy(worldPos);
      celMesh.quaternion.copy(worldQuat);
      celMesh.scale.copy(worldScale);
      syncMeshMorphTargetsFromSource(celMesh, srcMesh);
      celMesh.frustumCulled = false;
      bundleRoot.add(celMesh);

      if (hullMesh) {
        hullMesh.name = `${srcMesh.name || 'Character'}_InvertedHull`;
        hullMesh.layers.set(1);
        hullMesh.position.copy(worldPos);
        hullMesh.quaternion.copy(worldQuat);
        hullMesh.scale.copy(worldScale);
        syncMeshMorphTargetsFromSource(hullMesh, srcMesh);
        hullMesh.frustumCulled = false;
        bundleRoot.add(hullMesh);
      }

      sharedGeom.computeBoundingBox();
      if (sharedGeom.boundingBox) {
        bbox.union(sharedGeom.boundingBox.clone().applyMatrix4(matrixWorld));
      }

      pairs.push({
        geometry: sharedGeom,
        celMesh,
        hullMesh,
        celMaterial,
        hullMaterial,
        paletteTex,
        skeleton,
      });
    }

    // Dispose unused source materials (retaining textures extracted into CelBodyMaterial + customTextures)
    disposeSourceMaterials(sourceRoot, uniqueTextures);

    const skeletons = Array.from(skeletonSet);
    const boneRestQuats = new Map<THREE.Bone, THREE.Quaternion>();
    for (const skel of skeletons) {
      for (const bone of skel.bones) {
        if (!boneRestQuats.has(bone)) {
          boneRestQuats.set(bone, bone.quaternion.clone());
        }
      }
    }
    const animations = Array.isArray(gltf.animations) ? [...gltf.animations] : [];
    const mixer = animations.length > 0 || skeletons.length > 0 ? new THREE.AnimationMixer(bundleRoot) : null;

    const dualQuatPaletteTexBySkeleton = new Map<THREE.Skeleton, THREE.DataTexture>();
    let dualQuatPaletteTex: THREE.DataTexture | null = null;
    for (const skel of skeletons) {
      if (skel.bones.length > 64) {
        const tex = createDualQuatPaletteTexture(skel.bones.length);
        dualQuatPaletteTexBySkeleton.set(skel, tex);
        if (!dualQuatPaletteTex) {
          dualQuatPaletteTex = tex;
        }
      }
    }

    const smearBySkeleton = new Map<THREE.Skeleton, SkeletonSmearState>();
    let smearVelTex: THREE.DataTexture | null = null;
    let smearVelBuffer = new Float32Array(Math.max(1, maxBoneCount) * 4);
    if (skeletons.length > 0) {
      for (let i = 0; i < skeletons.length; i++) {
        const skel = skeletons[i];
        const safeBones = Math.max(1, Math.min(256, skel.bones.length));
        const buf = new Float32Array(safeBones * 4);
        const tex = createSmearVelocityTexture(safeBones, buf);
        smearBySkeleton.set(skel, {
          smearVelTex: tex,
          smearVelBuffer: buf,
          prevBonePositions: new Float32Array(safeBones * 3),
          currBonePositions: new Float32Array(safeBones * 3),
        });
        if (i === 0) {
          smearVelTex = tex;
          smearVelBuffer = buf;
        }
      }
    } else {
      const safeSmearBones = Math.max(1, maxBoneCount);
      smearVelBuffer = new Float32Array(safeSmearBones * 4);
      smearVelTex = createSmearVelocityTexture(safeSmearBones, smearVelBuffer);
    }

    const xpbdBank = new XPBDChainBank();
    if (skeletons.length > 0) {
      bundleRoot.updateMatrixWorld(true);
      if (skeletons.length === 1) {
        xpbdBank.bindFromSkeleton(skeletons[0], customTextures.secondaryChains);
      } else {
        const uniqueBones: THREE.Bone[] = [];
        const seenBones = new Set<THREE.Bone>();
        for (const skel of skeletons) {
          for (const b of skel.bones) {
            if (!seenBones.has(b)) {
              seenBones.add(b);
              uniqueBones.push(b);
            }
          }
        }
        xpbdBank.bindFromSkeleton(
          { bones: uniqueBones } as unknown as THREE.Skeleton,
          customTextures.secondaryChains
        );
      }
    }

    // Layer-2 Dry-Brush Arc Ribbon (16 triangles, visible when max(s_b) > 0.35, excluded from Pass 2 G-Buffer)
    const arcRibbonGeom = new THREE.BufferGeometry();
    const ribbonVerts = new Float32Array(18 * 3);
    const ribbonIdx = new Uint16Array(16 * 3);
    for (let seg = 0; seg < 8; seg++) {
      const v0 = seg * 2;
      const v1 = v0 + 1;
      const v2 = v0 + 2;
      const v3 = v0 + 3;
      const tOff = seg * 6;
      ribbonIdx[tOff] = v0;
      ribbonIdx[tOff + 1] = v1;
      ribbonIdx[tOff + 2] = v2;
      ribbonIdx[tOff + 3] = v1;
      ribbonIdx[tOff + 4] = v3;
      ribbonIdx[tOff + 5] = v2;
    }
    arcRibbonGeom.setAttribute('position', new THREE.BufferAttribute(ribbonVerts, 3));
    arcRibbonGeom.setIndex(new THREE.BufferAttribute(ribbonIdx, 1));
    const arcRibbonMaterial = new THREE.MeshBasicMaterial({
      color: 0xfaf6ec,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const arcRibbonMesh = new THREE.Mesh(arcRibbonGeom, arcRibbonMaterial);
    arcRibbonMesh.name = 'SmearDryBrushArcRibbon';
    arcRibbonMesh.layers.set(2);
    arcRibbonMesh.visible = false;
    arcRibbonMesh.frustumCulled = false;
    bundleRoot.add(arcRibbonMesh);

    const center = new THREE.Vector3();
    if (!bbox.isEmpty()) {
      bbox.getCenter(center);
    }
    const orbitTargetY = Number.isFinite(center.y) ? center.y : 0;

    return {
      root: bundleRoot,
      pairs,
      sharedGeometries,
      uniqueTextures,
      skeletons,
      boneRestQuats,
      animations,
      mixer,
      activeAction: null,
      dualQuatPaletteTex,
      dualQuatPaletteTexBySkeleton,
      smearVelTex,
      smearVelBuffer,
      smearBySkeleton,
      xpbdBank,
      arcRibbonMesh,
      arcRibbonGeom,
      arcRibbonMaterial,
      customTextures,
      vertexCount: totalVertices,
      boneCount: maxBoneCount,
      morphTargetCount: maxMorphCount,
      orbitTargetY,
    };
  }

  private disposeAssetBundle(bundle: CharacterAssetBundle): void {
    if (bundle.activeAction) {
      bundle.activeAction.stop();
      bundle.activeAction = null;
    }
    if (bundle.mixer) {
      bundle.mixer.stopAllAction();
      bundle.mixer.uncacheRoot(bundle.root);
    }

    bundle.xpbdBank.clear();

    for (const pair of bundle.pairs) {
      pair.celMaterial.dispose();
      pair.hullMaterial?.dispose();
    }
    for (const geom of bundle.sharedGeometries) {
      geom.dispose();
    }
    for (const tex of bundle.uniqueTextures) {
      tex.dispose();
    }
    for (const skel of bundle.skeletons) {
      skel.dispose();
    }
    const disposedDynTextures = new Set<THREE.DataTexture>();
    const disposeOnce = (tex: THREE.DataTexture | null) => {
      if (tex && !disposedDynTextures.has(tex)) {
        disposedDynTextures.add(tex);
        tex.dispose();
      }
    };
    disposeOnce(bundle.dualQuatPaletteTex);
    bundle.dualQuatPaletteTex = null;
    for (const tex of bundle.dualQuatPaletteTexBySkeleton.values()) {
      disposeOnce(tex);
    }
    bundle.dualQuatPaletteTexBySkeleton.clear();
    disposeOnce(bundle.smearVelTex);
    bundle.smearVelTex = null;
    for (const smearState of bundle.smearBySkeleton.values()) {
      disposeOnce(smearState.smearVelTex);
    }
    bundle.smearBySkeleton.clear();
    if (bundle.arcRibbonGeom) {
      bundle.arcRibbonGeom.dispose();
      bundle.arcRibbonGeom = null;
    }
    if (bundle.arcRibbonMaterial) {
      bundle.arcRibbonMaterial.dispose();
      bundle.arcRibbonMaterial = null;
    }
  }

  private applyStateToActiveBundle(): void {
    const bundle = this.activeBundle;
    if (!bundle) return;

    for (const pair of bundle.pairs) {
      const celPatch: Partial<CelBodyUniforms> = this.passToggles.cel
        ? this.celUniformsState
        : { ...this.celUniformsState, uShadowColor: [1, 1, 1, 1] };
      if (Object.keys(celPatch).length > 0) {
        applyCelUniformsPatch(pair.celMaterial, celPatch);
      }
      if (pair.hullMesh && pair.hullMaterial) {
        pair.hullMesh.visible = this.passToggles.invertedHull;
        applyInvertedHullUniformsPatch(pair.hullMaterial, {
          ...this.hullUniformsState,
          viewportWidth: this.viewportWidth,
          viewportHeight: this.viewportHeight,
        });
      }
      const pairSkel = pair.skeleton ?? bundle.skeletons[0] ?? null;
      const pairSmearTex =
        (pairSkel ? bundle.smearBySkeleton.get(pairSkel)?.smearVelTex : null) ?? bundle.smearVelTex;
      setUniformScalar(pair.celMaterial, 'uSmearVelTex', pairSmearTex);
      setUniformScalar(pair.celMaterial, 'uEnableSmear', this.smearEnabled ? 1.0 : 0.0);
      if (pair.hullMaterial) {
        setUniformScalar(pair.hullMaterial, 'uSmearVelTex', pairSmearTex);
        setUniformScalar(pair.hullMaterial, 'uEnableSmear', this.smearEnabled ? 1.0 : 0.0);
      }
    }
    if (this.sobelController) {
      setUniformScalar(this.sobelController.gbufferMaterial, 'uSmearVelTex', bundle.smearVelTex);
      setUniformScalar(this.sobelController.gbufferMaterial, 'uEnableSmear', this.smearEnabled ? 1.0 : 0.0);
    }

    this.applyMirrorToActiveBundle();
    this.applyRenderPassTogglesToActiveState();
    this.applySquashScaleToMaterials();

    for (const [name, weight] of this.morphWeights.entries()) {
      this.applySingleMorphToBundle(bundle, name, weight);
    }
    this.applyFacialCouplingToBundle(bundle);

    if (this.activeClipName) {
      this.setAnimation(this.activeClipName, this.activeClipLoop);
    }

    if (this.ikArmReach !== null) {
      this.applyIkArmPoseOverride(bundle, this.ikArmReach);
      bundle.root.updateMatrixWorld(true);
    }
  }

  private applyMirrorToActiveBundle(): void {
    const bundle = this.activeBundle;
    const celSide = this.mirrored ? THREE.BackSide : THREE.FrontSide;
    const hullSide = this.mirrored ? THREE.FrontSide : THREE.BackSide;

    if (this.sobelController) {
      this.sobelController.gbufferMaterial.side = celSide;
    }
    if (!bundle) return;

    bundle.root.scale.x = this.mirrored ? -1 : 1;
    for (const pair of bundle.pairs) {
      pair.celMaterial.side = celSide;
      if (pair.hullMaterial) {
        pair.hullMaterial.side = hullSide;
      }
    }
  }

  private applySingleMorphToBundle(bundle: CharacterAssetBundle, name: string, weight: number): void {
    const candidates = buildMorphNameCandidates(name);
    for (const pair of bundle.pairs) {
      const meshes: THREE.Mesh[] = pair.hullMesh ? [pair.celMesh, pair.hullMesh] : [pair.celMesh];
      for (const mesh of meshes) {
        const dict = mesh.morphTargetDictionary;
        const influences = mesh.morphTargetInfluences;
        if (!dict || !influences) continue;

        let idx: number | undefined;
        for (const cand of candidates) {
          if (typeof dict[cand] === 'number') {
            idx = dict[cand];
            break;
          }
        }
        if (idx === undefined) {
          for (const key of Object.keys(dict)) {
            const keyLower = key.toLowerCase();
            if (candidates.some((c) => c.toLowerCase() === keyLower)) {
              idx = dict[key];
              break;
            }
          }
        }
        if (typeof idx === 'number' && idx >= 0 && idx < influences.length) {
          influences[idx] = weight;
        }
      }
    }
  }

  private applyFacialCouplingToBundle(
    bundle: CharacterAssetBundle,
    turnBlinkFloor = 0
  ): void {
    const getMorph = (names: string[]): number => {
      for (const n of names) {
        const val = this.morphWeights.get(n);
        if (typeof val === 'number' && Number.isFinite(val)) return val;
      }
      const lowerSet = new Set(names.map((n) => n.toLowerCase()));
      for (const [k, val] of this.morphWeights.entries()) {
        if (lowerSet.has(k.toLowerCase()) && Number.isFinite(val)) {
          return val;
        }
      }
      return 0;
    };

    const hasAnyMorph = (patterns: readonly string[]): boolean => {
      for (const key of this.morphWeights.keys()) {
        const lk = key.toLowerCase();
        if (patterns.some((p) => lk.includes(p))) return true;
      }
      return false;
    };

    const downGaze01 = clamp(-this.eyeGaze.pitchNorm, 0, 1);

    for (const side of ['Left', 'Right'] as const) {
      const short = side === 'Left' ? 'L' : 'R';
      const rawBlink = Math.max(
        turnBlinkFloor,
        getMorph([`eyeBlink${side}`, `EyeBlink${side}`, `eyeBlink${short}`])
      );
      const rawWide = getMorph([`eyeWide${side}`, `EyeWide${side}`, `eyeWide${short}`]);
      const rawCheek = getMorph([`cheekSquint${side}`, `CheekSquint${side}`, `cheekSquint${short}`]);

      const coupled = computeNonOverlappingEyeLidWeights(rawBlink, rawWide, rawCheek, downGaze01);

      this.applySingleMorphToBundle(bundle, `eyeBlink${side}`, coupled.blinkEff);
      this.applySingleMorphToBundle(bundle, `eyeWide${side}`, coupled.wideEff);
      this.applySingleMorphToBundle(bundle, `lidUpperDown${short}`, coupled.lidUpperDown);
      this.applySingleMorphToBundle(bundle, `lidUpperDown${side}`, coupled.lidUpperDown);

      if (rawCheek > 0 || this.morphWeights.has(`eyeSquint${side}`)) {
        const explicitSquint = getMorph([`eyeSquint${side}`, `EyeSquint${side}`]);
        this.applySingleMorphToBundle(
          bundle,
          `eyeSquint${side}`,
          Math.max(explicitSquint * (1 - coupled.blinkEff), coupled.cheekLidRaise)
        );
      }
    }

    // Complementary Eye-Pupil Glide (0.35 * c_sphere * min(1, r_z/r_y) bone + (1 - ...) UV)
    const parsedIris = parseIrisSpecMetadata(bundle.customTextures.materialControlMeta?.irisSpec);
    const gaze = computeComplementaryEyeGaze(
      this.eyeGaze.yawNorm,
      this.eyeGaze.pitchNorm,
      parsedIris.irisRadiusXY,
      parsedIris.eyeAspectRatio,
      parsedIris.eyeDepthRatio
    );

    for (const side of ['L', 'R'] as const) {
      const eyeBone = this.findBundleBone(bundle, `Eye_${side}`);
      if (eyeBone) {
        const rest = bundle.boneRestQuats.get(eyeBone);
        if (rest) {
          eyeBone.quaternion.copy(rest);
        }
        const qGaze = new THREE.Quaternion().setFromEuler(
          new THREE.Euler(-gaze.bonePitchRad, gaze.boneYawRad, 0, 'YXZ')
        );
        eyeBone.quaternion.multiply(qGaze).normalize();
      }
    }

    // 5x2 Face Atlas Row 0 (eyes) & Row 1 (mouth) live column resolution from facial morph weights
    const faceMeta = bundle.customTextures.faceAtlasMeta;
    const atlasCols = Math.max(1, Number(faceMeta?.cols ?? 5) || 5);
    const hasEyeMorph = turnBlinkFloor > 0 || hasAnyMorph(['eyeblink', 'eyewide', 'eyesquint', 'cheeksquint', 'wink']);
    const hasMouthMorph = hasAnyMorph(['jaw', 'mouth', 'smile', 'frown']);

    let activeEyeCol = clamp(Math.round(Number(faceMeta?.activeEyeCol ?? 0) || 0), 0, atlasCols - 1);
    if (hasEyeMorph) {
      const blinkL = Math.max(turnBlinkFloor, getMorph(['eyeBlinkLeft', 'eyeBlinkL']));
      const blinkR = Math.max(turnBlinkFloor, getMorph(['eyeBlinkRight', 'eyeBlinkR']));
      const winkVal = Math.max(
        getMorph(['wink', 'winkLeft', 'winkRight', 'eyeWink', 'eyeWinkLeft', 'eyeWinkRight']),
        Math.abs(blinkL - blinkR) >= 0.45 && Math.max(blinkL, blinkR) >= 0.55
          ? Math.max(blinkL, blinkR)
          : 0
      );
      const blinkAvg = (blinkL + blinkR) * 0.5;
      const eyeWide = Math.max(
        getMorph(['eyeWideLeft', 'eyeWideL']),
        getMorph(['eyeWideRight', 'eyeWideR'])
      );
      const squintMax = Math.max(
        getMorph(['eyeSquintLeft', 'eyeSquintL', 'cheekSquintLeft']),
        getMorph(['eyeSquintRight', 'eyeSquintR', 'cheekSquintRight'])
      );

      if (winkVal >= 0.45) {
        activeEyeCol = Math.min(3, atlasCols - 1);
      } else if (blinkAvg >= 0.65) {
        activeEyeCol = Math.min(2, atlasCols - 1);
      } else if (blinkAvg >= 0.15 || squintMax >= 0.35) {
        activeEyeCol = Math.min(1, atlasCols - 1);
      } else if (eyeWide >= 0.45) {
        activeEyeCol = Math.min(4, atlasCols - 1);
      } else {
        activeEyeCol = 0;
      }
    }

    let activeMouthCol = clamp(Math.round(Number(faceMeta?.activeMouthCol ?? 0) || 0), 0, atlasCols - 1);
    if (hasMouthMorph) {
      const jawOpen = getMorph(['jawOpen', 'mouthOpen']);
      const mouthSmile = Math.max(
        getMorph(['mouthSmile', 'mouthSmileLeft', 'mouthSmileL']),
        getMorph(['mouthSmileRight', 'mouthSmileR'])
      );
      const mouthRounded = Math.max(
        getMorph(['mouthO', 'mouthFunnel', 'mouthPucker']),
        getMorph(['mouthFrownLeft', 'mouthFrownRight'])
      );
      const mouthPress = Math.max(
        getMorph(['mouthPress', 'mouthPressLeft', 'mouthPressRight']),
        getMorph(['mouthClose'])
      );

      if (faceMeta?.mouthLayout === 'aeom_cat4') {
        // PLAN_CAT4 §4.2 Row 1 layout: 0=rest, 1=/A/ open, 2=/E/ smile, 3=/O/ round, 4=/M/ press
        if (mouthPress >= 0.40 && jawOpen < 0.25) {
          activeMouthCol = Math.min(4, atlasCols - 1);
        } else if (mouthRounded >= 0.40) {
          activeMouthCol = Math.min(3, atlasCols - 1);
        } else if (mouthSmile >= 0.35 && jawOpen < 0.45) {
          activeMouthCol = Math.min(2, atlasCols - 1);
        } else if (jawOpen >= 0.25) {
          activeMouthCol = Math.min(1, atlasCols - 1);
        } else {
          activeMouthCol = 0;
        }
      } else {
        if (mouthRounded >= 0.40) {
          activeMouthCol = Math.min(4, atlasCols - 1);
        } else if (jawOpen >= 0.58) {
          activeMouthCol = Math.min(3, atlasCols - 1);
        } else if (jawOpen >= 0.18) {
          activeMouthCol = Math.min(2, atlasCols - 1);
        } else if (mouthSmile >= 0.35) {
          activeMouthCol = Math.min(1, atlasCols - 1);
        } else {
          activeMouthCol = 0;
        }
      }
    }

    const isFlatLockedMode = bundle.customTextures.faceMode === 'artist_flat_locked';
    const hasNonZeroGaze = Math.abs(gaze.uvOffset[0]) > 1e-3 || Math.abs(gaze.uvOffset[1]) > 1e-3;
    const isNeutralRestF01 = activeEyeCol === 0 && activeMouthCol === 0 && !hasNonZeroGaze;

    for (const pair of bundle.pairs) {
      setUniformVec(pair.celMaterial, 'uEyeUvOffsetL', gaze.uvOffset[0], gaze.uvOffset[1]);
      setUniformVec(pair.celMaterial, 'uEyeUvOffsetR', gaze.uvOffset[0], gaze.uvOffset[1]);
      setUniformScalar(pair.celMaterial, 'uPupilScale', this.eyeGaze.pupilScale);
      setUniformScalar(pair.celMaterial, 'uFaceAtlasEyeCol', activeEyeCol);
      setUniformScalar(pair.celMaterial, 'uFaceAtlasMouthCol', activeMouthCol);
      const metaVec = pair.celMaterial.uniforms.uFaceAtlasMeta?.value;
      if (metaVec instanceof THREE.Vector4) {
        if (hasMouthMorph || hasEyeMorph) {
          metaVec.z = hasMouthMorph ? activeMouthCol : activeEyeCol;
        }
        if (isFlatLockedMode) {
          // Track B f01 bit-identical rest: bypass faceAtlasTex completely when neutral+rest+no gaze!
          metaVec.w = isNeutralRestF01 ? 0.0 : 1.0;
        }
      }
    }
  }

  private zeroSmearVelocity(bundle: CharacterAssetBundle): void {
    this.smearEnabled = false;
    this.maxSmearSb = 0;
    bundle.smearVelBuffer.fill(0);
    if (bundle.smearVelTex) {
      updateSmearVelocityTexture(bundle.smearVelTex, bundle.smearVelBuffer, Math.max(1, bundle.boneCount));
    }
    for (const [skel, smearState] of bundle.smearBySkeleton.entries()) {
      smearState.smearVelBuffer.fill(0);
      updateSmearVelocityTexture(
        smearState.smearVelTex,
        smearState.smearVelBuffer,
        Math.max(1, Math.min(256, skel.bones.length))
      );
    }
    if (bundle.arcRibbonMesh) {
      bundle.arcRibbonMesh.visible = false;
    }
    for (const pair of bundle.pairs) {
      setUniformScalar(pair.celMaterial, 'uEnableSmear', 0.0);
      if (pair.hullMaterial) setUniformScalar(pair.hullMaterial, 'uEnableSmear', 0.0);
    }
    if (this.sobelController) {
      setUniformScalar(this.sobelController.gbufferMaterial, 'uEnableSmear', 0.0);
    }
  }

  private computeDeterministicSmearVelocity(
    bundle: CharacterAssetBundle,
    tPoseSec: number,
    isOn1s: boolean
  ): void {
    if (bundle.skeletons.length === 0 || bundle.boneCount <= 0) {
      this.zeroSmearVelocity(bundle);
      return;
    }
    const dtPose = 1 / 24;
    const tPrev = Math.max(0, tPoseSec - dtPose);
    const hasMixerClip = Boolean(bundle.mixer && bundle.activeAction);

    // Deterministic [tPoseSec - 1/24, tPoseSec] sampling when mixer is bound across ALL skeletons
    if (hasMixerClip) {
      bundle.mixer!.setTime(tPrev);
      bundle.root.updateMatrixWorld(true);
      for (const skel of bundle.skeletons) {
        const smearState = bundle.smearBySkeleton.get(skel);
        if (!smearState) continue;
        const boneCount = Math.min(256, skel.bones.length);
        for (let i = 0; i < boneCount; i++) {
          skel.bones[i].getWorldPosition(this.tmpWorldPosScratch);
          smearState.prevBonePositions[i * 3] = this.tmpWorldPosScratch.x;
          smearState.prevBonePositions[i * 3 + 1] = this.tmpWorldPosScratch.y;
          smearState.prevBonePositions[i * 3 + 2] = this.tmpWorldPosScratch.z;
        }
      }

      bundle.mixer!.setTime(tPoseSec);
      bundle.root.updateMatrixWorld(true);
    } else {
      bundle.root.updateMatrixWorld(true);
    }

    let maxSb = 0;
    let fastestSpeed = 0;
    let fastestCx = 0;
    let fastestCy = 0;
    let fastestCz = 0;
    let fastestVx = 0;
    let fastestVy = 0;
    let fastestVz = 0;
    let hasFastest = false;

    for (const skel of bundle.skeletons) {
      const smearState = bundle.smearBySkeleton.get(skel);
      if (!smearState) continue;
      const boneCount = Math.min(256, skel.bones.length);

      for (let i = 0; i < boneCount; i++) {
        skel.bones[i].getWorldPosition(this.tmpWorldPosScratch);
        const cx = this.tmpWorldPosScratch.x;
        const cy = this.tmpWorldPosScratch.y;
        const cz = this.tmpWorldPosScratch.z;

        const px = smearState.prevBonePositions[i * 3];
        const py = smearState.prevBonePositions[i * 3 + 1];
        const pz = smearState.prevBonePositions[i * 3 + 2];

        smearState.currBonePositions[i * 3] = cx;
        smearState.currBonePositions[i * 3 + 1] = cy;
        smearState.currBonePositions[i * 3 + 2] = cz;

        const vx = (cx - px) / dtPose;
        const vy = (cy - py) / dtPose;
        const vz = (cz - pz) / dtPose;
        const speed = Math.hypot(vx, vy, vz);
        const sb = isOn1s ? clamp((speed - 0.6) / 3.5, 0, 1) : clamp((speed - 1.2) / 4.5, 0, 1);

        smearState.smearVelBuffer[i * 4] = vx;
        smearState.smearVelBuffer[i * 4 + 1] = vy;
        smearState.smearVelBuffer[i * 4 + 2] = vz;
        smearState.smearVelBuffer[i * 4 + 3] = sb;

        if (sb > maxSb) {
          maxSb = sb;
        }
        if (speed > fastestSpeed) {
          fastestSpeed = speed;
          fastestCx = cx;
          fastestCy = cy;
          fastestCz = cz;
          fastestVx = vx;
          fastestVy = vy;
          fastestVz = vz;
          hasFastest = true;
        }

        if (!hasMixerClip) {
          smearState.prevBonePositions[i * 3] = cx;
          smearState.prevBonePositions[i * 3 + 1] = cy;
          smearState.prevBonePositions[i * 3 + 2] = cz;
        }
      }

      updateSmearVelocityTexture(smearState.smearVelTex, smearState.smearVelBuffer, Math.max(1, boneCount));
    }

    this.smearEnabled = maxSb > 0.05;
    this.maxSmearSb = maxSb;

    const primarySmearTex =
      bundle.smearBySkeleton.get(bundle.skeletons[0])?.smearVelTex ?? bundle.smearVelTex;
    const enableFloat = this.smearEnabled ? 1.0 : 0.0;
    for (const pair of bundle.pairs) {
      const pairSkel = pair.skeleton ?? bundle.skeletons[0];
      const pairSmearTex = bundle.smearBySkeleton.get(pairSkel)?.smearVelTex ?? primarySmearTex;
      setUniformScalar(pair.celMaterial, 'uSmearVelTex', pairSmearTex);
      setUniformScalar(pair.celMaterial, 'uEnableSmear', enableFloat);
      if (pair.hullMaterial) {
        setUniformScalar(pair.hullMaterial, 'uSmearVelTex', pairSmearTex);
        setUniformScalar(pair.hullMaterial, 'uEnableSmear', enableFloat);
      }
    }
    if (this.sobelController) {
      setUniformScalar(this.sobelController.gbufferMaterial, 'uSmearVelTex', primarySmearTex);
      setUniformScalar(this.sobelController.gbufferMaterial, 'uEnableSmear', enableFloat);
    }

    // Update Layer-2 dry-brush arc ribbon when max(s_b) > 0.35 (`S3-08`)
    if (bundle.arcRibbonMesh && bundle.arcRibbonGeom) {
      if (maxSb > 0.35 && hasFastest && fastestSpeed > 1e-4) {
        const posAttr = bundle.arcRibbonGeom.getAttribute('position') as THREE.BufferAttribute;
        const arr = posAttr.array as Float32Array;
        const trailLen = clamp(fastestSpeed * 0.05, 0.08, 0.35);
        const dirX = -fastestVx / fastestSpeed;
        const dirY = -fastestVy / fastestSpeed;
        const dirZ = -fastestVz / fastestSpeed;

        for (let seg = 0; seg <= 8; seg++) {
          const u = seg / 8;
          const halfW = 0.018 * (1 - u * 0.85);
          const bx = fastestCx + dirX * trailLen * u;
          const by = fastestCy + dirY * trailLen * u + Math.sin(u * Math.PI) * 0.02;
          const bz = fastestCz + dirZ * trailLen * u;
          const v0 = seg * 2;
          const v1 = v0 + 1;
          arr[v0 * 3] = bx;
          arr[v0 * 3 + 1] = by + halfW;
          arr[v0 * 3 + 2] = bz;
          arr[v1 * 3] = bx;
          arr[v1 * 3 + 1] = by - halfW;
          arr[v1 * 3 + 2] = bz;
        }
        posAttr.needsUpdate = true;
        bundle.arcRibbonMesh.visible = true;
      } else {
        bundle.arcRibbonMesh.visible = false;
      }
    }
  }

  private applyRenderPassTogglesToActiveState(): void {
    if (this.sobelController) {
      this.sobelController.compositeMaterial.uniforms.uEdgeStrength.value =
        this.passToggles.sobel ? 1.0 : 0.0;
    }

    const bundle = this.activeBundle;
    if (!bundle) return;

    const targetShadowColor: [number, number, number, number] = this.passToggles.cel
      ? this.baseShadowColor
      : [1, 1, 1, 1];

    for (const pair of bundle.pairs) {
      applyCelUniformsPatch(pair.celMaterial, { uShadowColor: targetShadowColor });
      if (pair.hullMesh) {
        pair.hullMesh.visible = this.passToggles.invertedHull;
      }
    }
  }

  private findBundleBone(bundle: CharacterAssetBundle, name: string): THREE.Bone | null {
    const candidates = buildBoneNameCandidates(name);
    const lowerSet = new Set(candidates.map((c) => c.toLowerCase()));
    for (const skel of bundle.skeletons) {
      for (const bone of skel.bones) {
        if (candidates.includes(bone.name) || lowerSet.has(bone.name.toLowerCase())) {
          return bone;
        }
      }
    }
    return null;
  }

  private restoreRestArmPose(bundle: CharacterAssetBundle): void {
    const armBoneNames = [
      'UpperArm_L',
      'LowerArm_L',
      'Hand_L',
      'UpperArm_R',
      'LowerArm_R',
      'Hand_R',
    ];
    for (const name of armBoneNames) {
      const bone = this.findBundleBone(bundle, name);
      if (!bone) continue;
      const rest = bundle.boneRestQuats.get(bone);
      if (rest) {
        bone.quaternion.copy(rest);
      }
    }
  }

  private applyIkArmPoseOverride(bundle: CharacterAssetBundle, reach01: number): void {
    if (bundle.skeletons.length === 0) return;
    const t = clamp(reach01, 0, 1);

    const sides: Array<{ side: 'L' | 'R'; sign: number }> = [
      { side: 'L', sign: 1 },
      { side: 'R', sign: -1 },
    ];

    const vRoot = new THREE.Vector3();
    const vMidRest = new THREE.Vector3();
    const vEndRest = new THREE.Vector3();
    const vMidCurr = new THREE.Vector3();
    const vEndCurr = new THREE.Vector3();
    const qWorldRest = new THREE.Quaternion();
    const qParentWorld = new THREE.Quaternion();
    const qDelta = new THREE.Quaternion();
    const qTargetWorld = new THREE.Quaternion();

    for (const { side, sign } of sides) {
      const upperBone = this.findBundleBone(bundle, `UpperArm_${side}`);
      const lowerBone = this.findBundleBone(bundle, `LowerArm_${side}`);
      const handBone = this.findBundleBone(bundle, `Hand_${side}`);
      if (!upperBone || !lowerBone) continue;

      const restUpper = bundle.boneRestQuats.get(upperBone);
      const restLower = bundle.boneRestQuats.get(lowerBone);
      if (restUpper) upperBone.quaternion.copy(restUpper);
      if (restLower) lowerBone.quaternion.copy(restLower);
      bundle.root.updateMatrixWorld(true);

      upperBone.getWorldPosition(vRoot);
      lowerBone.getWorldPosition(vMidRest);
      if (handBone) {
        handBone.getWorldPosition(vEndRest);
      } else {
        vEndRest.copy(vMidRest).add(vMidRest.clone().sub(vRoot));
      }

      const upperLen = vRoot.distanceTo(vMidRest);
      const lowerLen = vMidRest.distanceTo(vEndRest);
      if (upperLen <= 1e-4 || lowerLen <= 1e-4) continue;

      const totalLen = upperLen + lowerLen;
      const rootPos: Vec3Tuple = [vRoot.x, vRoot.y, vRoot.z];
      const relaxedTarget: Vec3Tuple = [
        vRoot.x + sign * totalLen * 0.25,
        vRoot.y - totalLen * 0.72,
        vRoot.z + totalLen * 0.16,
      ];
      const extendedTarget: Vec3Tuple = [
        vRoot.x + sign * totalLen * 0.28,
        vRoot.y + totalLen * 0.28,
        vRoot.z + totalLen * 0.88,
      ];
      const targetPos: Vec3Tuple = [
        relaxedTarget[0] + (extendedTarget[0] - relaxedTarget[0]) * t,
        relaxedTarget[1] + (extendedTarget[1] - relaxedTarget[1]) * t,
        relaxedTarget[2] + (extendedTarget[2] - relaxedTarget[2]) * t,
      ];
      const polePos: Vec3Tuple = [
        vRoot.x + sign * 0.35,
        vRoot.y - 0.35,
        vRoot.z - 0.55,
      ];

      const ikRes = solveTwoBoneIk3D({
        rootPos,
        targetPos,
        polePos,
        upperLength: upperLen,
        lowerLength: lowerLen,
      });
      this.lastArmIkResult = ikRes;

      const restUpperDir = vMidRest.clone().sub(vRoot);
      if (restUpperDir.lengthSq() > 1e-8) {
        restUpperDir.normalize();
        const targetUpperDir = new THREE.Vector3(
          ikRes.midPos[0] - vRoot.x,
          ikRes.midPos[1] - vRoot.y,
          ikRes.midPos[2] - vRoot.z
        );
        if (targetUpperDir.lengthSq() > 1e-8) {
          targetUpperDir.normalize();
          qDelta.setFromUnitVectors(restUpperDir, targetUpperDir);
          upperBone.getWorldQuaternion(qWorldRest);
          qTargetWorld.copy(qDelta).multiply(qWorldRest);
          if (upperBone.parent) {
            upperBone.parent.getWorldQuaternion(qParentWorld);
            upperBone.quaternion.copy(qParentWorld.invert().multiply(qTargetWorld)).normalize();
          } else {
            upperBone.quaternion.copy(qTargetWorld).normalize();
          }
          upperBone.updateMatrixWorld(true);
        }
      }

      lowerBone.getWorldPosition(vMidCurr);
      if (handBone) {
        handBone.getWorldPosition(vEndCurr);
      } else {
        vEndCurr.copy(vMidCurr).add(vMidRest.clone().sub(vRoot));
      }

      const currLowerDir = vEndCurr.clone().sub(vMidCurr);
      if (currLowerDir.lengthSq() > 1e-8) {
        currLowerDir.normalize();
        const targetLowerDir = new THREE.Vector3(
          ikRes.endPos[0] - ikRes.midPos[0],
          ikRes.endPos[1] - ikRes.midPos[1],
          ikRes.endPos[2] - ikRes.midPos[2]
        );
        if (targetLowerDir.lengthSq() > 1e-8) {
          targetLowerDir.normalize();
          qDelta.setFromUnitVectors(currLowerDir, targetLowerDir);
          lowerBone.getWorldQuaternion(qWorldRest);
          qTargetWorld.copy(qDelta).multiply(qWorldRest);
          if (lowerBone.parent) {
            lowerBone.parent.getWorldQuaternion(qParentWorld);
            lowerBone.quaternion.copy(qParentWorld.invert().multiply(qTargetWorld)).normalize();
          } else {
            lowerBone.quaternion.copy(qTargetWorld).normalize();
          }
          lowerBone.updateMatrixWorld(true);
        }
      }
    }
  }

  private applySquashScaleToMaterials(): void {
    const [sx, sy, sz] = this.squashScale;
    const [px, py, pz] = this.groundPivot;
    if (this.sobelController) {
      // Keep pre-DQS uSquashScale neutral [1,1,1] (`S3-06`); apply post-DQS squash around uGroundPivot
      setUniformVec(this.sobelController.gbufferMaterial, 'uSquashScale', 1, 1, 1);
      setUniformVec(this.sobelController.gbufferMaterial, 'uPostSquashScale', sx, sy, sz);
      setUniformVec(this.sobelController.gbufferMaterial, 'uGroundPivot', px, py, pz);
    }
    if (!this.activeBundle) return;
    for (const pair of this.activeBundle.pairs) {
      setUniformVec(pair.celMaterial, 'uSquashScale', 1, 1, 1);
      setUniformVec(pair.celMaterial, 'uPostSquashScale', sx, sy, sz);
      setUniformVec(pair.celMaterial, 'uGroundPivot', px, py, pz);
      if (pair.hullMaterial) {
        setUniformVec(pair.hullMaterial, 'uSquashScale', 1, 1, 1);
        setUniformVec(pair.hullMaterial, 'uPostSquashScale', sx, sy, sz);
        setUniformVec(pair.hullMaterial, 'uGroundPivot', px, py, pz);
      }
    }
  }

  private syncDqsToActiveBundle(): void {
    const bundle = this.activeBundle;
    if (!bundle || bundle.skeletons.length === 0) {
      if (this.sobelController) {
        const gu = this.sobelController.gbufferMaterial.uniforms;
        gu.uUseDqs.value = 0.0;
        gu.uUseDqsTex.value = 0.0;
        gu.uDqsBoneCount.value = 0;
        gu.uDualQuatTex.value = null;
        setUniformScalar(this.sobelController.gbufferMaterial, 'uSmearVelTex', null);
        setUniformScalar(this.sobelController.gbufferMaterial, 'uEnableSmear', 0.0);
      }
      return;
    }

    const primarySkeleton = bundle.skeletons[0];
    for (const skel of bundle.skeletons) {
      skel.update();

      const boneMatrices: Float32Array[] = [];
      const rawMats = skel.boneMatrices;
      const boneCount = skel.bones.length;

      if (rawMats && rawMats.length >= boneCount * 16) {
        for (let i = 0; i < boneCount; i++) {
          boneMatrices.push(rawMats.subarray(i * 16, i * 16 + 16));
        }
      } else {
        for (let i = 0; i < boneCount; i++) {
          boneMatrices.push(new Float32Array(skel.bones[i].matrixWorld.elements));
        }
      }

      const packed = packBoneMatricesToDualQuatArrays(
        boneMatrices,
        this.dqsRotScratch,
        this.dqsTransScratch,
        this.dqsTexelScratch
      );

      let paletteTex = bundle.dualQuatPaletteTexBySkeleton.get(skel) ?? null;
      if (packed.useTextureFallback) {
        if (!paletteTex) {
          paletteTex = createDualQuatPaletteTexture(packed.boneCount, packed.rgba32fTexels);
          bundle.dualQuatPaletteTexBySkeleton.set(skel, paletteTex);
        } else {
          updateDualQuatPaletteTexture(paletteTex, packed.rgba32fTexels, packed.boneCount);
        }
        if (skel === primarySkeleton || !bundle.dualQuatPaletteTex) {
          bundle.dualQuatPaletteTex = paletteTex;
        }
      }

      const useDqsVal = packed.boneCount > 0 ? 1.0 : 0.0;
      const useTexVal = packed.useTextureFallback ? 1.0 : 0.0;
      const smearTex = bundle.smearBySkeleton.get(skel)?.smearVelTex ?? bundle.smearVelTex;
      const enableSmearVal = this.smearEnabled && smearTex ? 1.0 : 0.0;

      if (skel === primarySkeleton && this.sobelController) {
        const gu = this.sobelController.gbufferMaterial.uniforms;
        gu.u_dualQuatRot.value.set(packed.rot);
        gu.u_dualQuatTrans.value.set(packed.trans);
        gu.uUseDqs.value = useDqsVal;
        gu.uUseDqsTex.value = useTexVal;
        gu.uDqsBoneCount.value = packed.boneCount;
        gu.uDualQuatTex.value = paletteTex;
        setUniformScalar(this.sobelController.gbufferMaterial, 'uSmearVelTex', smearTex);
        setUniformScalar(this.sobelController.gbufferMaterial, 'uEnableSmear', enableSmearVal);
      }

      for (const pair of bundle.pairs) {
        const pairSkel = pair.skeleton ?? primarySkeleton;
        if (pairSkel !== skel) continue;

        const isSkinnedPair = pair.skeleton !== null;
        const mats = pair.hullMaterial
          ? [pair.celMaterial, pair.hullMaterial]
          : [pair.celMaterial];
        for (const mat of mats) {
          if (isSkinnedPair) {
            mat.uniforms.u_dualQuatRot.value.set(packed.rot);
            mat.uniforms.u_dualQuatTrans.value.set(packed.trans);
            mat.uniforms.uUseDqs.value = useDqsVal;
            mat.uniforms.uUseDqsTex.value = useTexVal;
            mat.uniforms.uDqsBoneCount.value = packed.boneCount;
            mat.uniforms.uDualQuatTex.value = paletteTex;
            setUniformScalar(mat, 'uSmearVelTex', smearTex);
            setUniformScalar(mat, 'uEnableSmear', enableSmearVal);
          } else {
            mat.uniforms.uUseDqs.value = 0.0;
            mat.uniforms.uUseDqsTex.value = 0.0;
            mat.uniforms.uDqsBoneCount.value = 0;
            mat.uniforms.uDualQuatTex.value = null;
            setUniformScalar(mat, 'uSmearVelTex', null);
            setUniformScalar(mat, 'uEnableSmear', 0.0);
          }
        }
      }
    }
  }

  private applyBoneMatricesToMaterials(
    matrices: readonly (ArrayLike<number> | THREE.Matrix4)[]
  ): void {
    const packed = packBoneMatricesToDualQuatArrays(
      matrices,
      this.dqsRotScratch,
      this.dqsTransScratch,
      this.dqsTexelScratch
    );

    const bundle = this.activeBundle;
    let paletteTex: THREE.DataTexture | null = bundle?.dualQuatPaletteTex ?? null;

    if (packed.useTextureFallback && bundle) {
      if (!paletteTex) {
        paletteTex = createDualQuatPaletteTexture(packed.boneCount, packed.rgba32fTexels);
        bundle.dualQuatPaletteTex = paletteTex;
      } else {
        updateDualQuatPaletteTexture(paletteTex, packed.rgba32fTexels, packed.boneCount);
      }
    }

    const useDqsVal = packed.boneCount > 0 ? 1.0 : 0.0;
    const useTexVal = packed.useTextureFallback ? 1.0 : 0.0;
    const smearTex = bundle?.smearVelTex ?? null;
    const enableSmearVal = this.smearEnabled && smearTex ? 1.0 : 0.0;

    if (this.sobelController) {
      const gu = this.sobelController.gbufferMaterial.uniforms;
      gu.u_dualQuatRot.value.set(packed.rot);
      gu.u_dualQuatTrans.value.set(packed.trans);
      gu.uUseDqs.value = useDqsVal;
      gu.uUseDqsTex.value = useTexVal;
      gu.uDqsBoneCount.value = packed.boneCount;
      gu.uDualQuatTex.value = paletteTex;
      setUniformScalar(this.sobelController.gbufferMaterial, 'uSmearVelTex', smearTex);
      setUniformScalar(this.sobelController.gbufferMaterial, 'uEnableSmear', enableSmearVal);
    }

    if (!bundle) return;

    for (const pair of bundle.pairs) {
      const mats = pair.hullMaterial
        ? [pair.celMaterial, pair.hullMaterial]
        : [pair.celMaterial];
      for (const mat of mats) {
        mat.uniforms.u_dualQuatRot.value.set(packed.rot);
        mat.uniforms.u_dualQuatTrans.value.set(packed.trans);
        mat.uniforms.uUseDqs.value = useDqsVal;
        mat.uniforms.uUseDqsTex.value = useTexVal;
        mat.uniforms.uDqsBoneCount.value = packed.boneCount;
        mat.uniforms.uDualQuatTex.value = paletteTex;
        setUniformScalar(mat, 'uSmearVelTex', smearTex);
        setUniformScalar(mat, 'uEnableSmear', enableSmearVal);
      }
    }
  }

  private updateCameraTransform(): void {
    const targetY = this.activeBundle ? this.activeBundle.orbitTargetY : 0;
    const yawRad = THREE.MathUtils.degToRad(this.orbitState.yawDeg);
    const phiRad = THREE.MathUtils.degToRad(90 - this.orbitState.pitchDeg);
    const dist = this.orbitState.distance;

    const x = dist * Math.sin(phiRad) * Math.sin(yawRad);
    const y = targetY + dist * Math.cos(phiRad);
    const z = dist * Math.sin(phiRad) * Math.cos(yawRad);

    this.camera.position.set(x, y, z);
    this.camera.lookAt(0, targetY, 0);
    this.camera.updateMatrixWorld();
  }
}

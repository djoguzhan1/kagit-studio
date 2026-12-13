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
import {
  applyGroundFootLock,
  computeVolumePreservingSquashScale,
  createDualQuatPaletteTexture,
  packBoneMatricesToDualQuatArrays,
  solveTwoBoneIk3D,
  updateDualQuatPaletteTexture,
  VerletRibbon3D,
  type TwoBoneIkInput,
  type TwoBoneIkResult,
  type Vec3Tuple,
} from './threeDqsSolver';
import {
  applyCelUniformsPatch,
  createCelBodyMaterial,
  type CelBodyShaderMaterial,
} from './shaders/CelBodyMaterial';
import {
  applyInvertedHullUniformsPatch,
  createInvertedHullMaterial,
  INVERTED_HULL_DEFAULTS,
  type InvertedHullShaderMaterial,
} from './shaders/InvertedHullMaterial';
import { SobelEdgePassController } from './shaders/SobelEdgePass';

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
  ribbonAnchor?: Vec3Tuple;
  windAccel?: Vec3Tuple;
  boneMatrices?: readonly (ArrayLike<number> | THREE.Matrix4)[];
}

interface PassPrimitivePair {
  geometry: THREE.BufferGeometry;
  celMesh: THREE.Mesh;
  hullMesh: THREE.Mesh;
  celMaterial: CelBodyShaderMaterial;
  hullMaterial: InvertedHullShaderMaterial;
  paletteTex: THREE.Texture | null;
  skeleton: THREE.Skeleton | null;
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

function estimateTextureBytes(tex: THREE.Texture): number {
  const img = tex.image as { width?: number; height?: number; data?: ArrayBufferView } | undefined;
  if (!img) return 0;
  if (img.data && typeof img.data.byteLength === 'number') {
    return img.data.byteLength;
  }
  const w = typeof img.width === 'number' && img.width > 0 ? img.width : 0;
  const h = typeof img.height === 'number' && img.height > 0 ? img.height : 0;
  const bpp = tex.type === THREE.FloatType ? 16 : 4;
  return w * h * bpp;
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
  private morphWeights = new Map<string, number>();
  private activeClipName: string | null = null;
  private activeClipLoop = true;

  private lastArmIkResult: TwoBoneIkResult | null = null;
  private lastLegIkResult: TwoBoneIkResult | null = null;
  private lastFootLockedPos: Vec3Tuple | null = null;

  // Reusable DQS scratch buffers for <= 64 uniform packing
  private readonly dqsRotScratch = new Float32Array(64 * 4);
  private readonly dqsTransScratch = new Float32Array(64 * 4);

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

      incomingBundle = this.buildAssetBundleFromGltf(gltf);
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

    for (const pair of bundle.pairs) {
      const meshes: THREE.Mesh[] = [pair.celMesh, pair.hullMesh];
      for (const mesh of meshes) {
        const dict = mesh.morphTargetDictionary;
        const influences = mesh.morphTargetInfluences;
        if (!dict || !influences) continue;
        const idx = dict[name];
        if (typeof idx === 'number' && idx >= 0 && idx < influences.length) {
          influences[idx] = clamped;
        }
      }
    }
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
      applyInvertedHullUniformsPatch(pair.hullMaterial, {
        ...this.hullUniformsState,
        viewportWidth: this.viewportWidth,
        viewportHeight: this.viewportHeight,
      });
    }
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

  public resize(width: number, height: number): void {
    if (this.disposed) return;
    const safeW = Number.isFinite(width) && width >= 1 ? Math.round(width) : this.viewportWidth;
    const safeH = Number.isFinite(height) && height >= 1 ? Math.round(height) : this.viewportHeight;

    this.viewportWidth = safeW;
    this.viewportHeight = safeH;

    this.camera.aspect = safeW / Math.max(1, safeH);
    this.camera.updateProjectionMatrix();

    if (this.renderer) {
      this.renderer.setSize(safeW, safeH, false);
    }
    if (this.sobelController) {
      this.sobelController.resize(safeW, safeH, this.dpr);
    }
    if (this.activeBundle) {
      for (const pair of this.activeBundle.pairs) {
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

    if (typeof params.squashSy === 'number') {
      this.squashScale = computeVolumePreservingSquashScale(
        params.squashSy,
        params.minSy,
        params.maxSy
      );
      this.applySquashScaleToMaterials();
    }

    this.verletRibbon.step(clampedDt, params.ribbonAnchor, params.windAccel);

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

      if (this.activeBundle.dualQuatPaletteTex) {
        totalBytes += estimateTextureBytes(this.activeBundle.dualQuatPaletteTex);
      }
    }

    return Number((totalBytes / (1024 * 1024)).toFixed(4));
  }

  public getTelemetry(): RuntimeBudgetTelemetry {
    const bundle = this.activeBundle;
    const primitiveCount = bundle ? bundle.pairs.length : 0;
    const structuralDrawCalls =
      primitiveCount > 0 ? primitiveCount * 3 + 1 : 0;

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
      };
    }
    return {
      primitiveCount: bundle.pairs.length,
      sharedGeometryCount: bundle.sharedGeometries.size,
      activeMeshes: bundle.pairs.flatMap((p) => [p.celMesh, p.hullMesh]),
      celMaterials: bundle.pairs.map((p) => p.celMaterial),
      hullMaterials: bundle.pairs.map((p) => p.hullMaterial),
      gbufferMaterial: this.sobelController?.gbufferMaterial ?? null,
      dualQuatPaletteTex: bundle.dualQuatPaletteTex,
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

    if (typeof loader.loadAsync === 'function') {
      return await loader.loadAsync(url);
    }

    throw new Error('GLTFLoader adapter lacks loadAsync/parseAsync');
  }

  private buildAssetBundleFromGltf(gltf: GLTF): CharacterAssetBundle {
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

    for (const { mesh: srcMesh, matrixWorld } of sourceMeshes) {
      const sharedGeom = srcMesh.geometry;
      sharedGeometries.add(sharedGeom);

      ensureSmoothNormalAttribute(sharedGeom);
      ensureSkinningAttributes(sharedGeom);

      const posAttr = sharedGeom.getAttribute('position');
      if (posAttr) {
        totalVertices += posAttr.count;
      }

      const morphPos = sharedGeom.morphAttributes.position;
      if (Array.isArray(morphPos)) {
        maxMorphCount = Math.max(maxMorphCount, morphPos.length);
      }

      const { paletteTex, baseColor } = extractPaletteAndBaseColor(srcMesh.material);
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

      const celMaterial = createCelBodyMaterial({
        paletteTex,
        baseColor: baseColor ?? undefined,
        useDqs,
        useDqsTex,
        dqsBoneCount: boneCount,
        squashScale: this.squashScale,
      });

      const hullMaterial = createInvertedHullMaterial({
        viewportWidth: this.viewportWidth,
        viewportHeight: this.viewportHeight,
        useDqs,
        useDqsTex,
        dqsBoneCount: boneCount,
        squashScale: this.squashScale,
      });

      let celMesh: THREE.Mesh;
      let hullMesh: THREE.Mesh;

      if (skeleton) {
        const celSkinned = new THREE.SkinnedMesh(sharedGeom, celMaterial);
        const hullSkinned = new THREE.SkinnedMesh(sharedGeom, hullMaterial);
        celSkinned.bind(skeleton, skinnedSrc.bindMatrix);
        hullSkinned.bind(skeleton, skinnedSrc.bindMatrix);
        celMesh = celSkinned;
        hullMesh = hullSkinned;
      } else {
        celMesh = new THREE.Mesh(sharedGeom, celMaterial);
        hullMesh = new THREE.Mesh(sharedGeom, hullMaterial);
      }

      celMesh.name = `${srcMesh.name || 'Character'}_CelBody`;
      hullMesh.name = `${srcMesh.name || 'Character'}_InvertedHull`;

      celMesh.layers.set(0);
      hullMesh.layers.set(1);

      matrixWorld.decompose(worldPos, worldQuat, worldScale);
      celMesh.position.copy(worldPos);
      celMesh.quaternion.copy(worldQuat);
      celMesh.scale.copy(worldScale);
      hullMesh.position.copy(worldPos);
      hullMesh.quaternion.copy(worldQuat);
      hullMesh.scale.copy(worldScale);

      syncMeshMorphTargetsFromSource(celMesh, srcMesh);
      syncMeshMorphTargetsFromSource(hullMesh, srcMesh);

      celMesh.frustumCulled = false;
      hullMesh.frustumCulled = false;

      bundleRoot.add(celMesh);
      bundleRoot.add(hullMesh);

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

    // Dispose unused source materials (retaining textures extracted into CelBodyMaterial)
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

    let dualQuatPaletteTex: THREE.DataTexture | null = null;
    if (maxBoneCount > 64) {
      dualQuatPaletteTex = createDualQuatPaletteTexture(maxBoneCount);
    }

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

    for (const pair of bundle.pairs) {
      pair.celMaterial.dispose();
      pair.hullMaterial.dispose();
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
    if (bundle.dualQuatPaletteTex) {
      bundle.dualQuatPaletteTex.dispose();
      bundle.dualQuatPaletteTex = null;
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
      pair.hullMesh.visible = this.passToggles.invertedHull;
      applyInvertedHullUniformsPatch(pair.hullMaterial, {
        ...this.hullUniformsState,
        viewportWidth: this.viewportWidth,
        viewportHeight: this.viewportHeight,
      });
    }

    this.applyRenderPassTogglesToActiveState();
    this.applySquashScaleToMaterials();

    for (const [name, weight] of this.morphWeights.entries()) {
      this.setMorphTargetWeight(name, weight);
    }

    if (this.activeClipName) {
      this.setAnimation(this.activeClipName, this.activeClipLoop);
    }

    if (this.ikArmReach !== null) {
      this.applyIkArmPoseOverride(bundle, this.ikArmReach);
      bundle.root.updateMatrixWorld(true);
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
      pair.hullMesh.visible = this.passToggles.invertedHull;
    }
  }

  private findBundleBone(bundle: CharacterAssetBundle, name: string): THREE.Bone | null {
    const targetLower = name.toLowerCase();
    for (const skel of bundle.skeletons) {
      for (const bone of skel.bones) {
        if (bone.name === name || bone.name.toLowerCase() === targetLower) {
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
    if (this.sobelController) {
      this.sobelController.gbufferMaterial.uniforms.uSquashScale.value.set(sx, sy, sz);
    }
    if (!this.activeBundle) return;
    for (const pair of this.activeBundle.pairs) {
      pair.celMaterial.uniforms.uSquashScale.value.set(sx, sy, sz);
      pair.hullMaterial.uniforms.uSquashScale.value.set(sx, sy, sz);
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
      }
      return;
    }

    const primarySkeleton = bundle.skeletons[0];
    primarySkeleton.update();

    const boneMatrices: Float32Array[] = [];
    const rawMats = primarySkeleton.boneMatrices;
    const boneCount = primarySkeleton.bones.length;

    if (rawMats && rawMats.length >= boneCount * 16) {
      for (let i = 0; i < boneCount; i++) {
        boneMatrices.push(rawMats.subarray(i * 16, i * 16 + 16));
      }
    } else {
      for (let i = 0; i < boneCount; i++) {
        boneMatrices.push(new Float32Array(primarySkeleton.bones[i].matrixWorld.elements));
      }
    }

    this.applyBoneMatricesToMaterials(boneMatrices);
  }

  private applyBoneMatricesToMaterials(
    matrices: readonly (ArrayLike<number> | THREE.Matrix4)[]
  ): void {
    const packed = packBoneMatricesToDualQuatArrays(
      matrices,
      this.dqsRotScratch,
      this.dqsTransScratch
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

    if (this.sobelController) {
      const gu = this.sobelController.gbufferMaterial.uniforms;
      gu.u_dualQuatRot.value.set(packed.rot);
      gu.u_dualQuatTrans.value.set(packed.trans);
      gu.uUseDqs.value = useDqsVal;
      gu.uUseDqsTex.value = useTexVal;
      gu.uDqsBoneCount.value = packed.boneCount;
      gu.uDualQuatTex.value = paletteTex;
    }

    if (!bundle) return;

    for (const pair of bundle.pairs) {
      const mats = [pair.celMaterial, pair.hullMaterial];
      for (const mat of mats) {
        mat.uniforms.u_dualQuatRot.value.set(packed.rot);
        mat.uniforms.u_dualQuatTrans.value.set(packed.trans);
        mat.uniforms.uUseDqs.value = useDqsVal;
        mat.uniforms.uUseDqsTex.value = useTexVal;
        mat.uniforms.uDqsBoneCount.value = packed.boneCount;
        mat.uniforms.uDualQuatTex.value = paletteTex;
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

/**
 * Screen-Space 3x3 Sobel Edge Pass over Half-Resolution World-Normal + 24-bit
 * Hardware Depth G-Buffer (`<= 16 MB` VRAM budget) for internal cel ink creases
 * (lip closure, palm creases, ear folds).
 *
 * Phase 4 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/shaders/`).
 * Strict DAG invariant: may import `three`, `src/types/rig3d.ts`, and `../threeDqsSolver`
 * only. NEVER imports `three3dRigRuntime.ts`, sibling shaders, stores, or UI components.
 */

import * as THREE from 'three';
import {
  DQS_GLSL_ES300_TRANSFORM_FN,
  DQS_GLSL_ES300_UNIFORMS,
  MAX_DQS_BONES,
  stripGlslVersionHeader,
  type Vec3Tuple,
} from '../threeDqsSolver';

// ============================================================================
// CONSTANTS & CPU SOBEL EVALUATOR (SPEC §4.4)
// ============================================================================

export const SOBEL_GX: readonly number[] = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
export const SOBEL_GY: readonly number[] = [-1, -2, -1, 0, 0, 0, 1, 2, 1];

export const SOBEL_MAX_DPR = 2;
export const SOBEL_DEFAULT_MAX_VRAM_BYTES = 16 * 1024 * 1024;
export const SOBEL_DEFAULT_INK_HEX = '#111116';

export interface SobelEdgeCpuResult {
  gradDepth: number;
  gradNormal: number;
  edgeStrength: number;
  isEdge: boolean;
}

/**
 * Exact 3x3 CPU Sobel kernel evaluator over depth and world-normal neighborhoods
 * for deterministic unit testing and threshold calibration.
 */
export function evaluateSobelEdge3x3Cpu(
  depth3x3: ArrayLike<number>,
  normals3x3: ArrayLike<Vec3Tuple>,
  depthThreshold = 0.04,
  normalThreshold = 0.45
): SobelEdgeCpuResult {
  const safeDepthThresh =
    Number.isFinite(depthThreshold) && depthThreshold > 1e-6 ? depthThreshold : 0.04;
  const safeNormalThresh =
    Number.isFinite(normalThreshold) && normalThreshold > 1e-6 ? normalThreshold : 0.45;

  let gxD = 0;
  let gyD = 0;
  let gxNx = 0;
  let gxNy = 0;
  let gxNz = 0;
  let gyNx = 0;
  let gyNy = 0;
  let gyNz = 0;

  for (let i = 0; i < 9; i++) {
    const dRaw = i < depth3x3.length ? depth3x3[i] : 0;
    const d = Number.isFinite(dRaw) ? dRaw : 0;

    const nRaw = i < normals3x3.length ? normals3x3[i] : ([0, 0, 1] as Vec3Tuple);
    const nx = nRaw && Number.isFinite(nRaw[0]) ? nRaw[0] : 0;
    const ny = nRaw && Number.isFinite(nRaw[1]) ? nRaw[1] : 0;
    const nz = nRaw && Number.isFinite(nRaw[2]) ? nRaw[2] : 1;

    const kx = SOBEL_GX[i];
    const ky = SOBEL_GY[i];

    gxD += kx * d;
    gyD += ky * d;

    gxNx += kx * nx;
    gxNy += kx * ny;
    gxNz += kx * nz;

    gyNx += ky * nx;
    gyNy += ky * ny;
    gyNz += ky * nz;
  }

  const gradDepth = Math.hypot(gxD, gyD);
  const gradNormal = Math.sqrt(
    gxNx * gxNx + gxNy * gxNy + gxNz * gxNz + gyNx * gyNx + gyNy * gyNy + gyNz * gyNz
  );

  const depthRatio = gradDepth / safeDepthThresh;
  const normalRatio = gradNormal / safeNormalThresh;
  const edgeStrength = Math.min(1, Math.max(0, Math.max(depthRatio, normalRatio)));
  const isEdge = gradDepth > safeDepthThresh || gradNormal > safeNormalThresh;

  return {
    gradDepth,
    gradNormal,
    edgeStrength,
    isEdge,
  };
}

function parseHexToRgba(hex: string): [number, number, number, number] {
  const fallback: [number, number, number, number] = [17 / 255, 17 / 255, 22 / 255, 1.0];
  if (typeof hex !== 'string') return fallback;
  const clean = hex.trim().replace(/^#/, '');
  if (clean.length === 6 || clean.length === 8) {
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    const a = clean.length === 8 ? parseInt(clean.slice(6, 8), 16) : 255;
    if (
      Number.isFinite(r) &&
      Number.isFinite(g) &&
      Number.isFinite(b) &&
      Number.isFinite(a)
    ) {
      return [r / 255, g / 255, b / 255, a / 255];
    }
  }
  return fallback;
}

// ============================================================================
// GLSL #version 300 es SHADERS (G-BUFFER + SOBEL COMPOSITE)
// ============================================================================

/**
 * Complete `#version 300 es` G-Buffer vertex shader with pre-DQS morph targets,
 * Squash & Stretch, and DQS skinning (`<= 64` uniform + `> 64` texture fallback).
 */
export const GBUFFER_VERTEX_ES300 = /* glsl */ `#version 300 es
#include <common>
#include <morphtarget_pars_vertex>

${DQS_GLSL_ES300_UNIFORMS}

out vec3 vWorldNormal;

${DQS_GLSL_ES300_TRANSFORM_FN}

void main() {
  vec3 transformed = vec3(position);
  vec3 objectNormal = vec3(normal);

  #include <morphnormal_vertex>
  #include <morphtarget_vertex>

  applyDqsSquashAndSkin(transformed, objectNormal);

  vec3 worldN = mat3(modelMatrix) * objectNormal;
  float wnLen = length(worldN);
  vWorldNormal = wnLen > 1e-6 ? worldN / wnLen : vec3(0.0, 1.0, 0.0);

  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(transformed, 1.0);
}
`;

/**
 * Complete `#version 300 es` G-Buffer fragment shader encoding world-space
 * normals (`N * 0.5 + 0.5`) into `RGBA8` (`UnsignedByteType`).
 */
export const GBUFFER_FRAGMENT_ES300 = /* glsl */ `#version 300 es
in vec3 vWorldNormal;

layout(location = 0) out vec4 fragColor;

void main() {
  float nLen = length(vWorldNormal);
  vec3 n = nLen > 1e-6 ? vWorldNormal / nLen : vec3(0.0, 1.0, 0.0);
  fragColor = vec4(n * 0.5 + 0.5, 1.0);
}
`;

/**
 * Complete `#version 300 es` fullscreen quad vertex shader for Sobel compositing.
 */
export const SOBEL_VERTEX_ES300 = /* glsl */ `#version 300 es
out vec2 vUv;

void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

/**
 * Complete `#version 300 es` fullscreen 3x3 Sobel composite fragment shader
 * sampling `uColorTex`, `uNormalTex`, and 24-bit `uDepthTex` (linearized via
 * `uCameraNear` / `uCameraFar`) to composite crisp `#111116` internal creases.
 */
export const SOBEL_FRAGMENT_ES300 = /* glsl */ `#version 300 es
in vec2 vUv;

uniform sampler2D uColorTex;
uniform sampler2D uNormalTex;
uniform sampler2D uDepthTex;
uniform vec2 uTexelSize;
uniform float uCameraNear;
uniform float uCameraFar;
uniform float uDepthThreshold;
uniform float uNormalThreshold;
uniform vec4 uInkColor;
uniform float uEdgeStrength;

layout(location = 0) out vec4 fragColor;

float linearizeDepth(float depthSample) {
  float zNdc = depthSample * 2.0 - 1.0;
  float nearP = max(uCameraNear, 1e-4);
  float farP = max(uCameraFar, nearP + 1e-3);
  float viewZ = (2.0 * nearP * farP) / max(farP + nearP - zNdc * (farP - nearP), 1e-5);
  return clamp((viewZ - nearP) / (farP - nearP), 0.0, 1.0);
}

vec3 decodeNormal(vec2 sampleUv) {
  return texture(uNormalTex, sampleUv).xyz * 2.0 - 1.0;
}

void sampleGbuffer(
  vec2 sampleUv,
  float centerDepth,
  vec3 centerNorm,
  out float outDepth,
  out vec3 outNorm
) {
  vec4 g = texture(uNormalTex, sampleUv);
  if (g.a < 0.5) {
    outDepth = centerDepth;
    outNorm = centerNorm;
  } else {
    outDepth = linearizeDepth(texture(uDepthTex, sampleUv).r);
    outNorm = g.xyz * 2.0 - 1.0;
  }
}

void main() {
  vec4 baseColor = texture(uColorTex, vUv);
  vec4 g11 = texture(uNormalTex, vUv);
  if (g11.a < 0.5) {
    fragColor = baseColor;
    return;
  }

  float d11 = linearizeDepth(texture(uDepthTex, vUv).r);
  vec3 n11 = g11.xyz * 2.0 - 1.0;

  vec2 dx = vec2(uTexelSize.x, 0.0);
  vec2 dy = vec2(0.0, uTexelSize.y);

  float d00, d10, d20, d01, d21, d02, d12, d22;
  vec3 n00, n10, n20, n01, n21, n02, n12, n22;
  sampleGbuffer(vUv - dx - dy, d11, n11, d00, n00);
  sampleGbuffer(vUv - dy,      d11, n11, d10, n10);
  sampleGbuffer(vUv + dx - dy, d11, n11, d20, n20);
  sampleGbuffer(vUv - dx,      d11, n11, d01, n01);
  sampleGbuffer(vUv + dx,      d11, n11, d21, n21);
  sampleGbuffer(vUv - dx + dy, d11, n11, d02, n02);
  sampleGbuffer(vUv + dy,      d11, n11, d12, n12);
  sampleGbuffer(vUv + dx + dy, d11, n11, d22, n22);

  float gxD = -d00 + d20 - 2.0 * d01 + 2.0 * d21 - d02 + d22;
  float gyD = -d00 - 2.0 * d10 - d20 + d02 + 2.0 * d12 + d22;
  float gradDepth = sqrt(gxD * gxD + gyD * gyD);

  vec3 gxN = -n00 + n20 - 2.0 * n01 + 2.0 * n21 - n02 + n22;
  vec3 gyN = -n00 - 2.0 * n10 - n20 + n02 + 2.0 * n12 + n22;
  float gradNormal = sqrt(dot(gxN, gxN) + dot(gyN, gyN));

  float safeDepthThresh = max(uDepthThreshold, 1e-5);
  float safeNormalThresh = max(uNormalThreshold, 1e-5);

  float depthMask = smoothstep(safeDepthThresh * 0.6, safeDepthThresh * 1.4, gradDepth);
  float normalMask = smoothstep(safeNormalThresh * 0.6, safeNormalThresh * 1.4, gradNormal);
  float edgeFactor = clamp(max(depthMask, normalMask) * uEdgeStrength, 0.0, 1.0);

  vec3 outRgb = mix(baseColor.rgb, uInkColor.rgb, edgeFactor);
  fragColor = vec4(outRgb, baseColor.a);
}
`;

// ============================================================================
// MATERIAL FACTORIES
// ============================================================================

export interface SobelGbufferMaterialOptions {
  useDqs?: boolean;
  useDqsTex?: boolean;
  dqsBoneCount?: number;
  dualQuatTex?: THREE.DataTexture | null;
  squashScale?: Vec3Tuple;
}

export interface SobelGbufferUniformMap {
  [uniform: string]: THREE.IUniform<unknown>;
  uSquashScale: THREE.IUniform<THREE.Vector3>;
  u_dualQuatRot: THREE.IUniform<Float32Array>;
  u_dualQuatTrans: THREE.IUniform<Float32Array>;
  uUseDqs: THREE.IUniform<number>;
  uDualQuatTex: THREE.IUniform<THREE.DataTexture | null>;
  uUseDqsTex: THREE.IUniform<number>;
  uDqsBoneCount: THREE.IUniform<number>;
}

export type SobelGbufferShaderMaterial = THREE.ShaderMaterial & {
  uniforms: SobelGbufferUniformMap;
};

function createIdentityDualQuatRotArray(): Float32Array {
  const arr = new Float32Array(MAX_DQS_BONES * 4);
  for (let i = 0; i < MAX_DQS_BONES; i++) {
    arr[i * 4 + 3] = 1;
  }
  return arr;
}

/**
 * Creates the DQS-skinned world-normal G-Buffer override material (`RGBA8`).
 */
export function createSobelGbufferMaterial(
  options: SobelGbufferMaterialOptions = {}
): SobelGbufferShaderMaterial {
  const squash = options.squashScale ?? [1, 1, 1];
  const uniforms: SobelGbufferUniformMap = {
    uSquashScale: { value: new THREE.Vector3(squash[0], squash[1], squash[2]) },
    u_dualQuatRot: { value: createIdentityDualQuatRotArray() },
    u_dualQuatTrans: { value: new Float32Array(MAX_DQS_BONES * 4) },
    uUseDqs: { value: options.useDqs === false ? 0.0 : 1.0 },
    uDualQuatTex: { value: options.dualQuatTex ?? null },
    uUseDqsTex: { value: options.useDqsTex ? 1.0 : 0.0 },
    uDqsBoneCount: { value: options.dqsBoneCount ?? 0 },
  };

  const material = new THREE.ShaderMaterial({
    name: 'SobelGbufferMaterial',
    glslVersion: THREE.GLSL3,
    vertexShader: stripGlslVersionHeader(GBUFFER_VERTEX_ES300),
    fragmentShader: stripGlslVersionHeader(GBUFFER_FRAGMENT_ES300),
    uniforms,
    side: THREE.FrontSide,
    toneMapped: false,
    lights: false,
  }) as SobelGbufferShaderMaterial;

  material.userData = {
    ...material.userData,
    pbrEnabled: false,
    shaderRole: 'sobel-gbuffer',
  };

  return material;
}

export interface SobelCompositeMaterialOptions {
  texelSize?: [number, number];
  cameraNear?: number;
  cameraFar?: number;
  depthThreshold?: number;
  normalThreshold?: number;
  inkColorHex?: string;
  edgeStrength?: number;
}

export interface SobelCompositeUniformMap {
  [uniform: string]: THREE.IUniform<unknown>;
  uColorTex: THREE.IUniform<THREE.Texture | null>;
  uNormalTex: THREE.IUniform<THREE.Texture | null>;
  uDepthTex: THREE.IUniform<THREE.Texture | null>;
  uTexelSize: THREE.IUniform<THREE.Vector2>;
  uCameraNear: THREE.IUniform<number>;
  uCameraFar: THREE.IUniform<number>;
  uDepthThreshold: THREE.IUniform<number>;
  uNormalThreshold: THREE.IUniform<number>;
  uInkColor: THREE.IUniform<THREE.Vector4>;
  uEdgeStrength: THREE.IUniform<number>;
}

export type SobelCompositeShaderMaterial = THREE.ShaderMaterial & {
  uniforms: SobelCompositeUniformMap;
};

/**
 * Creates the fullscreen 3x3 Sobel composite shader material sampling
 * `uColorTex`, `uNormalTex`, and 24-bit `uDepthTex`.
 */
export function createSobelCompositeMaterial(
  options: SobelCompositeMaterialOptions = {}
): SobelCompositeShaderMaterial {
  const texel = options.texelSize ?? [1 / 800, 1 / 450];
  const ink = parseHexToRgba(options.inkColorHex ?? SOBEL_DEFAULT_INK_HEX);

  const uniforms: SobelCompositeUniformMap = {
    uColorTex: { value: null },
    uNormalTex: { value: null },
    uDepthTex: { value: null },
    uTexelSize: { value: new THREE.Vector2(texel[0], texel[1]) },
    uCameraNear: { value: options.cameraNear ?? 0.1 },
    uCameraFar: { value: options.cameraFar ?? 100.0 },
    uDepthThreshold: { value: options.depthThreshold ?? 0.04 },
    uNormalThreshold: { value: options.normalThreshold ?? 0.45 },
    uInkColor: { value: new THREE.Vector4(ink[0], ink[1], ink[2], ink[3]) },
    uEdgeStrength: { value: options.edgeStrength ?? 1.0 },
  };

  const material = new THREE.ShaderMaterial({
    name: 'SobelCompositeMaterial',
    glslVersion: THREE.GLSL3,
    vertexShader: stripGlslVersionHeader(SOBEL_VERTEX_ES300),
    fragmentShader: stripGlslVersionHeader(SOBEL_FRAGMENT_ES300),
    uniforms,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
    lights: false,
  }) as SobelCompositeShaderMaterial;

  material.userData = {
    ...material.userData,
    pbrEnabled: false,
    shaderRole: 'sobel-composite',
  };

  return material;
}

// ============================================================================
// SOBEL EDGE PASS CONTROLLER
// ============================================================================

export interface SobelEdgePassOptions {
  width?: number;
  height?: number;
  dpr?: number;
  maxVramBytes?: number;
  cameraNear?: number;
  cameraFar?: number;
  depthThreshold?: number;
  normalThreshold?: number;
  inkColorHex?: string;
  edgeStrength?: number;
}

/**
 * Manages full-res `colorTarget` + half-res `gbufferTarget` (`RGBA8` world normals
 * + 24-bit `DepthTexture`), DPR cap (`<= 2`), and automatic G-Buffer scale-down
 * to enforce `<= 16 MB` Sobel G-Buffer VRAM budget.
 */
export class SobelEdgePassController {
  public readonly maxVramBytes: number;
  public readonly gbufferMaterial: SobelGbufferShaderMaterial;
  public readonly compositeMaterial: SobelCompositeShaderMaterial;

  public colorTarget: THREE.WebGLRenderTarget;
  public gbufferTarget: THREE.WebGLRenderTarget;

  private readonly fullscreenScene: THREE.Scene;
  private readonly fullscreenCamera: THREE.OrthographicCamera;
  private readonly quadGeometry: THREE.PlaneGeometry;
  private readonly quadMesh: THREE.Mesh;

  private logicalWidth = 1600;
  private logicalHeight = 900;
  private effectiveDpr = 1;
  private colorPixelWidth = 1600;
  private colorPixelHeight = 900;
  private gbufferPixelWidth = 800;
  private gbufferPixelHeight = 450;
  private lastRenderDrawCalls = 0;
  private disposed = false;

  constructor(options: SobelEdgePassOptions = {}) {
    this.maxVramBytes =
      Number.isFinite(options.maxVramBytes) && (options.maxVramBytes as number) > 0
        ? (options.maxVramBytes as number)
        : SOBEL_DEFAULT_MAX_VRAM_BYTES;

    this.gbufferMaterial = createSobelGbufferMaterial();
    this.compositeMaterial = createSobelCompositeMaterial({
      cameraNear: options.cameraNear,
      cameraFar: options.cameraFar,
      depthThreshold: options.depthThreshold,
      normalThreshold: options.normalThreshold,
      inkColorHex: options.inkColorHex,
      edgeStrength: options.edgeStrength,
    });

    const dims = this.computeTargetDimensions(
      options.width ?? 1600,
      options.height ?? 900,
      options.dpr ?? 1
    );
    this.logicalWidth = dims.logicalWidth;
    this.logicalHeight = dims.logicalHeight;
    this.effectiveDpr = dims.effectiveDpr;
    this.colorPixelWidth = dims.colorW;
    this.colorPixelHeight = dims.colorH;
    this.gbufferPixelWidth = dims.gW;
    this.gbufferPixelHeight = dims.gH;

    this.colorTarget = this.createColorTarget(dims.colorW, dims.colorH);
    this.gbufferTarget = this.createGbufferTarget(dims.gW, dims.gH);
    this.compositeMaterial.uniforms.uTexelSize.value.set(1 / dims.gW, 1 / dims.gH);

    this.fullscreenScene = new THREE.Scene();
    this.fullscreenCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quadGeometry = new THREE.PlaneGeometry(2, 2);
    this.quadMesh = new THREE.Mesh(this.quadGeometry, this.compositeMaterial);
    this.quadMesh.frustumCulled = false;
    this.fullscreenScene.add(this.quadMesh);
  }

  private computeTargetDimensions(
    width: number,
    height: number,
    dpr: number
  ): {
    logicalWidth: number;
    logicalHeight: number;
    effectiveDpr: number;
    colorW: number;
    colorH: number;
    gW: number;
    gH: number;
  } {
    const safeW = Number.isFinite(width) && width >= 1 ? Math.round(width) : 1600;
    const safeH = Number.isFinite(height) && height >= 1 ? Math.round(height) : 900;
    const safeDpr = Number.isFinite(dpr) ? Math.min(Math.max(1, dpr), SOBEL_MAX_DPR) : 1;

    const colorW = Math.max(1, Math.round(safeW * safeDpr));
    const colorH = Math.max(1, Math.round(safeH * safeDpr));

    let gW = Math.max(1, Math.floor(colorW * 0.5));
    let gH = Math.max(1, Math.floor(colorH * 0.5));

    // G-Buffer consumes 8 bytes/px: 4 B/px (RGBA8 normal) + 4 B/px (24-bit DepthTexture UnsignedIntType)
    const bytesPerPx = 8;
    const rawBytes = gW * gH * bytesPerPx;
    if (rawBytes > this.maxVramBytes) {
      const scale = Math.sqrt(this.maxVramBytes / rawBytes);
      gW = Math.max(1, Math.floor(gW * scale));
      gH = Math.max(1, Math.floor(gH * scale));
      while (gW * gH * bytesPerPx > this.maxVramBytes && (gW > 1 || gH > 1)) {
        if (gW >= gH && gW > 1) {
          gW -= 1;
        } else if (gH > 1) {
          gH -= 1;
        }
      }
    }

    return {
      logicalWidth: safeW,
      logicalHeight: safeH,
      effectiveDpr: safeDpr,
      colorW,
      colorH,
      gW,
      gH,
    };
  }

  private createColorTarget(width: number, height: number): THREE.WebGLRenderTarget {
    return new THREE.WebGLRenderTarget(width, height, {
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      stencilBuffer: false,
      generateMipmaps: false,
    });
  }

  private createGbufferTarget(width: number, height: number): THREE.WebGLRenderTarget {
    const depthTexture = new THREE.DepthTexture(
      width,
      height,
      THREE.UnsignedIntType,
      undefined,
      THREE.ClampToEdgeWrapping,
      THREE.ClampToEdgeWrapping,
      THREE.NearestFilter,
      THREE.NearestFilter,
      1,
      THREE.DepthFormat
    );
    depthTexture.format = THREE.DepthFormat;
    depthTexture.type = THREE.UnsignedIntType;
    depthTexture.generateMipmaps = false;

    return new THREE.WebGLRenderTarget(width, height, {
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      stencilBuffer: false,
      generateMipmaps: false,
      depthTexture,
    });
  }

  public getEffectiveDpr(): number {
    return this.effectiveDpr;
  }

  public getColorTargetDimensions(): { width: number; height: number } {
    return { width: this.colorPixelWidth, height: this.colorPixelHeight };
  }

  public getGbufferDimensions(): { width: number; height: number } {
    return { width: this.gbufferPixelWidth, height: this.gbufferPixelHeight };
  }

  /**
   * Estimates half-resolution G-Buffer VRAM usage in bytes:
   * `gW * gH * 4` (`RGBA8`) + `gW * gH * 4` (24-bit `DepthTexture` `UnsignedIntType`).
   */
  public estimateSobelVramBytes(): number {
    return this.gbufferPixelWidth * this.gbufferPixelHeight * 8;
  }

  /**
   * Estimates total VRAM usage in bytes across both `colorTarget` (`RGBA8` + depth)
   * and `gbufferTarget` (`RGBA8` + 24-bit `DepthTexture`).
   */
  public getTotalRenderTargetVramBytes(): number {
    const colorBytes = this.colorPixelWidth * this.colorPixelHeight * 8;
    return colorBytes + this.estimateSobelVramBytes();
  }

  /**
   * Resizes both `colorTarget` and half-res `gbufferTarget`, capping DPR at `<= 2`
   * and downscaling G-Buffer dimensions automatically if VRAM exceeds `maxVramBytes` (`16 MB`).
   */
  public resize(width: number, height: number, dpr = this.effectiveDpr): void {
    if (this.disposed) return;

    const dims = this.computeTargetDimensions(width, height, dpr);
    this.logicalWidth = dims.logicalWidth;
    this.logicalHeight = dims.logicalHeight;
    this.effectiveDpr = dims.effectiveDpr;

    if (dims.colorW !== this.colorPixelWidth || dims.colorH !== this.colorPixelHeight) {
      this.colorPixelWidth = dims.colorW;
      this.colorPixelHeight = dims.colorH;
      this.colorTarget.setSize(dims.colorW, dims.colorH);
    }

    if (dims.gW !== this.gbufferPixelWidth || dims.gH !== this.gbufferPixelHeight) {
      this.gbufferPixelWidth = dims.gW;
      this.gbufferPixelHeight = dims.gH;

      const prevDepth = this.gbufferTarget.depthTexture;
      this.gbufferTarget.dispose();
      prevDepth?.dispose();
      this.gbufferTarget = this.createGbufferTarget(dims.gW, dims.gH);
    }

    this.compositeMaterial.uniforms.uTexelSize.value.set(1 / dims.gW, 1 / dims.gH);
  }

  public getLogicalDimensions(): { width: number; height: number } {
    return { width: this.logicalWidth, height: this.logicalHeight };
  }

  /**
   * Returns total GPU draw calls accumulated across Pass 1 (Cel + Hull),
   * Pass 2 (Half-Res G-Buffer), and Pass 3 (Fullscreen Sobel Composite)
   * during the most recent `render()` call.
   */
  public getLastRenderDrawCalls(): number {
    return this.lastRenderDrawCalls;
  }

  /**
   * Executes the 3-step Sobel edge pass:
   * 1. Renders main cel + inverted hull scene into `colorTarget`
   * 2. Renders DQS world-normal + 24-bit depth G-Buffer into half-res `gbufferTarget` (layer 0 only)
   * 3. Composites 3x3 Sobel `#111116` internal creases onto `overrideTarget ?? null`
   */
  public render(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera,
    overrideTarget: THREE.WebGLRenderTarget | null = null
  ): void {
    if (this.disposed) return;

    const prevTarget = renderer.getRenderTarget();
    const prevOverrideMaterial = scene.overrideMaterial;
    const prevAutoClear = renderer.autoClear;
    const prevLayerMask = camera.layers.mask;
    const prevClearColor =
      typeof renderer.getClearColor === 'function'
        ? renderer.getClearColor(new THREE.Color())
        : null;
    const prevClearAlpha =
      typeof renderer.getClearAlpha === 'function' ? renderer.getClearAlpha() : 1;

    if (camera instanceof THREE.PerspectiveCamera || camera instanceof THREE.OrthographicCamera) {
      this.compositeMaterial.uniforms.uCameraNear.value = Math.max(1e-4, camera.near);
      this.compositeMaterial.uniforms.uCameraFar.value = Math.max(
        camera.near + 1e-3,
        camera.far
      );
    }

    const infoRender = renderer.info?.render;
    const autoReset = renderer.info?.autoReset !== false;
    let totalDrawCalls = 0;

    try {
      renderer.autoClear = true;

      // 1. Main cel + hull color pass
      renderer.setRenderTarget(this.colorTarget);
      renderer.clear(true, true, false);
      const callsBefore1 = autoReset ? 0 : (infoRender?.calls ?? 0);
      renderer.render(scene, camera);
      totalDrawCalls += Math.max(0, (infoRender?.calls ?? 0) - callsBefore1);

      // 2. Half-res World-Normal + 24-bit Depth G-Buffer pass (layer 0 only; excludes InvertedHull on layer 1)
      // Force clear alpha = 0 so background texels are unambiguously distinguished from geometry (alpha = 1).
      scene.overrideMaterial = this.gbufferMaterial;
      camera.layers.set(0);
      if (typeof renderer.setClearColor === 'function') {
        renderer.setClearColor(0x000000, 0);
      }
      renderer.setRenderTarget(this.gbufferTarget);
      renderer.clear(true, true, false);
      const callsBefore2 = autoReset ? 0 : (infoRender?.calls ?? 0);
      renderer.render(scene, camera);
      totalDrawCalls += Math.max(0, (infoRender?.calls ?? 0) - callsBefore2);
      camera.layers.mask = prevLayerMask;
      scene.overrideMaterial = prevOverrideMaterial;
      if (prevClearColor && typeof renderer.setClearColor === 'function') {
        renderer.setClearColor(prevClearColor, prevClearAlpha);
      }

      // 3. Fullscreen 3x3 Sobel composite pass
      this.compositeMaterial.uniforms.uColorTex.value = this.colorTarget.texture;
      this.compositeMaterial.uniforms.uNormalTex.value = this.gbufferTarget.texture;
      this.compositeMaterial.uniforms.uDepthTex.value = this.gbufferTarget.depthTexture ?? null;

      renderer.setRenderTarget(overrideTarget);
      renderer.clear(true, false, false);
      const callsBefore3 = autoReset ? 0 : (infoRender?.calls ?? 0);
      renderer.render(this.fullscreenScene, this.fullscreenCamera);
      totalDrawCalls += Math.max(0, (infoRender?.calls ?? 0) - callsBefore3);
      this.lastRenderDrawCalls = totalDrawCalls;
    } finally {
      if (prevClearColor && typeof renderer.setClearColor === 'function') {
        renderer.setClearColor(prevClearColor, prevClearAlpha);
      }
      camera.layers.mask = prevLayerMask;
      scene.overrideMaterial = prevOverrideMaterial;
      renderer.setRenderTarget(prevTarget);
      renderer.autoClear = prevAutoClear;
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.colorTarget.dispose();
    this.gbufferTarget.depthTexture?.dispose();
    this.gbufferTarget.dispose();
    this.gbufferMaterial.dispose();
    this.compositeMaterial.dispose();
    this.quadGeometry.dispose();
  }
}

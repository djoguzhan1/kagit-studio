/**
 * Screen-Space 3x3 Sobel Edge Pass v3 over Half-Resolution World-Normal + 24-bit
 * Hardware Depth G-Buffer (`<= 16 MiB` G-Buffer, `<= 56 MiB` total RT budget with
 * MSAA `4 -> 2 -> 0` governor & `SRGB8_ALPHA8` `colorTarget`).
 *
 * Phase 4/5 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/shaders/`).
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
// CONSTANTS & CPU SOBEL / VRAM EVALUATORS (SPEC §4.4, S1-2/3/4)
// ============================================================================

export const SOBEL_GX: readonly number[] = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
export const SOBEL_GY: readonly number[] = [-1, -2, -1, 0, 0, 0, 1, 2, 1];

export const SOBEL_MAX_DPR = 2;
export const SOBEL_DEFAULT_MAX_VRAM_BYTES = 16 * 1024 * 1024;
export const SOBEL_RT_BUDGET_BYTES = 56 * 1024 * 1024;
export const RT_BUDGET_BYTES = SOBEL_RT_BUDGET_BYTES;
export const SOBEL_DEFAULT_INK_HEX = '#111116';
export const SOBEL_DEFAULT_DEPTH_THRESHOLD = 0.06;
export const SOBEL_CLOSE_RANGE_DEPTH_THRESHOLD = 0.012;
export const SOBEL_CLOSE_RANGE_CAMERA_FAR = 25.0;

export interface SobelEdgeCpuResult {
  gradDepth: number;
  gradNormal: number;
  edgeStrength: number;
  isEdge: boolean;
}

/**
 * Estimates GPU texture VRAM bytes, accounting for the `4/3` mipmap pyramid
 * multiplier whenever `tex.generateMipmaps === true` (`S1-4` fix).
 */
export function estimateTextureBytes(tex: THREE.Texture): number {
  const img = tex.image as { width?: number; height?: number; data?: ArrayBufferView } | undefined;
  if (!img) return 0;
  const mipFactor = tex.generateMipmaps ? 4 / 3 : 1;
  if (img.data && typeof img.data.byteLength === 'number') {
    return Math.round(img.data.byteLength * mipFactor);
  }
  const w = typeof img.width === 'number' && img.width > 0 ? img.width : 0;
  const h = typeof img.height === 'number' && img.height > 0 ? img.height : 0;
  const bpp = tex.type === THREE.FloatType ? 16 : tex.type === THREE.HalfFloatType ? 8 : 4;
  return Math.round(w * h * bpp * mipFactor);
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
// GLSL #version 300 es SHADERS (G-BUFFER + SOBEL COMPOSITE v3)
// ============================================================================

/**
 * Complete `#version 300 es` G-Buffer vertex shader with pre-DQS morph targets,
 * DQS skinning (`<= 64` uniform + `> 64` texture fallback), `uSmearVelTex` smear
 * along `aSmoothNormal`, and post-DQS `uGroundPivot` Squash & Stretch.
 */
export const GBUFFER_VERTEX_ES300 = /* glsl */ `#version 300 es
#include <common>
#include <morphtarget_pars_vertex>

in vec3 aSmoothNormal;
in float aIsHeadFront;

${DQS_GLSL_ES300_UNIFORMS}

out vec3 vWorldNormal;
out float vIsHeadFront;

${DQS_GLSL_ES300_TRANSFORM_FN}

void main() {
  vec3 transformed = vec3(position);
  vec3 objectNormal = vec3(normal);
  vec3 smoothNormal = length(aSmoothNormal) > 1e-4 ? vec3(aSmoothNormal) : objectNormal;

  #include <morphnormal_vertex>
  #include <morphtarget_vertex>

  applyDqsSquashAndSkinWithSmoothNormal(transformed, objectNormal, smoothNormal);

  vec3 worldN = mat3(modelMatrix) * objectNormal;
  float wnLen = length(worldN);
  vWorldNormal = wnLen > 1e-6 ? worldN / wnLen : vec3(0.0, 1.0, 0.0);
  vIsHeadFront = clamp(aIsHeadFront, 0.0, 1.0);

  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(transformed, 1.0);
}
`;

/**
 * Complete `#version 300 es` G-Buffer fragment shader encoding world-space
 * normals (`N * 0.5 + 0.5`) into `RGBA8` (`UnsignedByteType`).
 * Encodes `vIsHeadFront` into alpha (`0.72` for front face, `1.0` for body; both > 0.5 fg gate).
 */
export const GBUFFER_FRAGMENT_ES300 = /* glsl */ `#version 300 es
in vec3 vWorldNormal;
in float vIsHeadFront;

layout(location = 0) out vec4 fragColor;

void main() {
  float nLen = length(vWorldNormal);
  vec3 n = nLen > 1e-6 ? vWorldNormal / nLen : vec3(0.0, 1.0, 0.0);
  // 0.60 = facial_eyes_mouth (Cat 4 real_3d eyeballs/eyelids/mouth), 0.72 = HeroBody face front, 1.0 = body
  float fgAlpha = (vIsHeadFront > 0.55 && vIsHeadFront < 0.65) ? 0.60 : (vIsHeadFront > 0.5 ? 0.72 : 1.0);
  fragColor = vec4(n * 0.5 + 0.5, fgAlpha);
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
 * Complete `#version 300 es` fullscreen 3x3 Sobel composite fragment shader:
 * - Samples linear PMA `uColorTex` (`SRGB8_ALPHA8`), `uNormalTex`, and 24-bit `uDepthTex`
 * - Converts sRGB `uInkColor` (`17/255`) via `srgbToLinearExact()` (`S1-2` fix)
 * - Halo-free colored inner ink (`dCol = length(cN - baseColor.rgb) < 0.18`,
 *   clamped `<= baseColor.rgb * 0.48 + 0.004`, forcing `outerInk` across silhouettes
 *   and high-contrast boundaries — `S1-3` fix)
 * - PMA ink mask `edgeFactor * smoothstep(0.0, 0.1, baseColor.a)` (`S3-01` fix)
 * - Single `linearToSrgbExact()` encode at composite output (`uOutputSrgb > 0.5`)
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
uniform float uOutputSrgb;

layout(location = 0) out vec4 fragColor;

vec3 srgbToLinearExact(vec3 c) {
  vec3 safe = clamp(c, 0.0, 1.0);
  vec3 lo = safe / 12.92;
  vec3 hi = pow((safe + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), safe));
}

vec3 linearToSrgbExact(vec3 c) {
  vec3 safe = max(c, vec3(0.0));
  vec3 lo = safe * 12.92;
  vec3 hi = 1.055 * pow(safe, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), safe));
}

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
  out vec3 outNorm,
  inout float hasBgNeighbor
) {
  vec4 g = texture(uNormalTex, sampleUv);
  if (g.a < 0.5) {
    outDepth = centerDepth;
    outNorm = centerNorm;
    hasBgNeighbor = 1.0;
  } else {
    outDepth = linearizeDepth(texture(uDepthTex, sampleUv).r);
    outNorm = g.xyz * 2.0 - 1.0;
  }
}

vec4 encodeCompositeOutput(vec3 premulLinearRgb, float alpha) {
  if (uOutputSrgb > 0.5) {
    vec3 straight = alpha > 1e-4 ? clamp(premulLinearRgb / alpha, 0.0, 1.0) : vec3(0.0);
    return vec4(linearToSrgbExact(straight) * alpha, alpha);
  }
  return vec4(premulLinearRgb, alpha);
}

void main() {
  vec4 baseColor = texture(uColorTex, vUv);
  vec4 g11 = texture(uNormalTex, vUv);
  if (g11.a < 0.5) {
    fragColor = encodeCompositeOutput(baseColor.rgb, baseColor.a);
    return;
  }

  float d11 = linearizeDepth(texture(uDepthTex, vUv).r);
  vec3 n11 = g11.xyz * 2.0 - 1.0;

  vec2 dx = vec2(uTexelSize.x, 0.0);
  vec2 dy = vec2(0.0, uTexelSize.y);

  float d00, d10, d20, d01, d21, d02, d12, d22;
  vec3 n00, n10, n20, n01, n21, n02, n12, n22;
  float hasBgNeighbor = 0.0;
  sampleGbuffer(vUv - dx - dy, d11, n11, d00, n00, hasBgNeighbor);
  sampleGbuffer(vUv - dy,      d11, n11, d10, n10, hasBgNeighbor);
  sampleGbuffer(vUv + dx - dy, d11, n11, d20, n20, hasBgNeighbor);
  sampleGbuffer(vUv - dx,      d11, n11, d01, n01, hasBgNeighbor);
  sampleGbuffer(vUv + dx,      d11, n11, d21, n21, hasBgNeighbor);
  sampleGbuffer(vUv - dx + dy, d11, n11, d02, n02, hasBgNeighbor);
  sampleGbuffer(vUv + dy,      d11, n11, d12, n12, hasBgNeighbor);
  sampleGbuffer(vUv + dx + dy, d11, n11, d22, n22, hasBgNeighbor);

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
  // Suppress noisy normal-ripple Sobel blotches on front-face paper/skin (g11.a ~= 0.72)
  // AND strongly attenuate internal normal/depth edges on Cat 4 facial_eyes_mouth (g11.a ~= 0.60), preserving outer silhouette!
  float isFacialSubmesh = (g11.a > 0.55 && g11.a < 0.66) ? 1.0 : 0.0;
  float isFrontFace = (g11.a > 0.55 && g11.a < 0.86) ? 1.0 : 0.0;
  normalMask *= mix(mix(1.0, 0.15, isFrontFace), 0.05, isFacialSubmesh);
  depthMask *= mix(1.0, mix(0.20, 1.0, hasBgNeighbor), isFacialSubmesh);
  float edgeFactor = clamp(max(depthMask, normalMask) * uEdgeStrength, 0.0, 1.0);

  // Halo-free colored inner ink vs #111116 outer ink (S1-3)
  vec3 outerInk = srgbToLinearExact(uInkColor.rgb);
  vec3 baseStraight = baseColor.a > 1e-4 ? baseColor.rgb / baseColor.a : vec3(0.0);

  vec4 cL = texture(uColorTex, vUv - dx);
  vec4 cR = texture(uColorTex, vUv + dx);
  vec4 cT = texture(uColorTex, vUv - dy);
  vec4 cB = texture(uColorTex, vUv + dy);

  vec3 innerSample = baseStraight;
  float maxContrast = 0.0;

  if (cL.a > 0.5) {
    float dCol = length(cL.rgb - baseColor.rgb);
    maxContrast = max(maxContrast, dCol);
    if (dCol < 0.18) innerSample = min(innerSample, cL.rgb / cL.a);
  }
  if (cR.a > 0.5) {
    float dCol = length(cR.rgb - baseColor.rgb);
    maxContrast = max(maxContrast, dCol);
    if (dCol < 0.18) innerSample = min(innerSample, cR.rgb / cR.a);
  }
  if (cT.a > 0.5) {
    float dCol = length(cT.rgb - baseColor.rgb);
    maxContrast = max(maxContrast, dCol);
    if (dCol < 0.18) innerSample = min(innerSample, cT.rgb / cT.a);
  }
  if (cB.a > 0.5) {
    float dCol = length(cB.rgb - baseColor.rgb);
    maxContrast = max(maxContrast, dCol);
    if (dCol < 0.18) innerSample = min(innerSample, cB.rgb / cB.a);
  }

  vec3 innerTint = pow(max(innerSample, vec3(1e-4)), vec3(1.15)) * 0.36;
  vec3 innerInk = min(innerTint, baseStraight * 0.48 + vec3(0.004));

  float gDRel = gradDepth / max(d11, 0.05);
  float depthJumpForce = smoothstep(0.055, 0.085, gDRel);
  float contrastForce = smoothstep(0.18, 0.45, maxContrast);
  float outerBlend = clamp(max(max(hasBgNeighbor, depthJumpForce), contrastForce), 0.0, 1.0);
  vec3 finalInk = mix(innerInk, outerInk, outerBlend);

  float inkMask = edgeFactor * smoothstep(0.0, 0.1, baseColor.a);
  vec3 outRgb = mix(baseColor.rgb, finalInk * baseColor.a, inkMask);
  fragColor = encodeCompositeOutput(outRgb, baseColor.a);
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
  smearVelTex?: THREE.DataTexture | null;
  enableSmear?: boolean;
  smearStrength?: number;
  squashScale?: Vec3Tuple;
  postSquashScale?: Vec3Tuple;
  groundPivot?: Vec3Tuple;
}

export interface SobelGbufferUniformMap {
  [uniform: string]: THREE.IUniform<unknown>;
  uSquashScale: THREE.IUniform<THREE.Vector3>;
  uPostSquashScale: THREE.IUniform<THREE.Vector3>;
  uGroundPivot: THREE.IUniform<THREE.Vector3>;
  u_dualQuatRot: THREE.IUniform<Float32Array>;
  u_dualQuatTrans: THREE.IUniform<Float32Array>;
  uUseDqs: THREE.IUniform<number>;
  uDualQuatTex: THREE.IUniform<THREE.DataTexture | null>;
  uUseDqsTex: THREE.IUniform<number>;
  uDqsBoneCount: THREE.IUniform<number>;
  uSmearVelTex: THREE.IUniform<THREE.DataTexture | null>;
  uEnableSmear: THREE.IUniform<number>;
  uSmearStrength: THREE.IUniform<number>;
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
  const postSquash = options.postSquashScale ?? [1, 1, 1];
  const groundPivot = options.groundPivot ?? [0, 0, 0];

  const uniforms: SobelGbufferUniformMap = {
    uSquashScale: { value: new THREE.Vector3(squash[0], squash[1], squash[2]) },
    uPostSquashScale: { value: new THREE.Vector3(postSquash[0], postSquash[1], postSquash[2]) },
    uGroundPivot: { value: new THREE.Vector3(groundPivot[0], groundPivot[1], groundPivot[2]) },
    u_dualQuatRot: { value: createIdentityDualQuatRotArray() },
    u_dualQuatTrans: { value: new Float32Array(MAX_DQS_BONES * 4) },
    uUseDqs: { value: options.useDqs === false ? 0.0 : 1.0 },
    uDualQuatTex: { value: options.dualQuatTex ?? null },
    uUseDqsTex: { value: options.useDqsTex ? 1.0 : 0.0 },
    uDqsBoneCount: { value: options.dqsBoneCount ?? 0 },
    uSmearVelTex: { value: options.smearVelTex ?? null },
    uEnableSmear: { value: options.enableSmear ? 1.0 : 0.0 },
    uSmearStrength: {
      value: Number.isFinite(options.smearStrength) ? (options.smearStrength as number) : 1.0,
    },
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
  outputSrgb?: boolean;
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
  uOutputSrgb: THREE.IUniform<number>;
}

export type SobelCompositeShaderMaterial = THREE.ShaderMaterial & {
  uniforms: SobelCompositeUniformMap;
};

/**
 * Creates the fullscreen 3x3 Sobel composite shader material sampling
 * `uColorTex`, `uNormalTex`, and 24-bit `uDepthTex`.
 * Preserves default `depthThreshold = 0.06` (`faz5:782` compat) while supporting
 * `0.012` / `cameraFar = 25` via options or `SobelEdgePassController.setCloseRangePrecision()`.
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
    uDepthThreshold: { value: options.depthThreshold ?? SOBEL_DEFAULT_DEPTH_THRESHOLD },
    uNormalThreshold: { value: options.normalThreshold ?? 0.85 },
    uInkColor: { value: new THREE.Vector4(ink[0], ink[1], ink[2], ink[3]) },
    uEdgeStrength: { value: options.edgeStrength ?? 1.0 },
    uOutputSrgb: { value: options.outputSrgb === false ? 0.0 : 1.0 },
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
    blending: THREE.NoBlending,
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
  rtBudgetBytes?: number;
  targetMsaaSamples?: 0 | 2 | 4;
  cameraNear?: number;
  cameraFar?: number;
  depthThreshold?: number;
  normalThreshold?: number;
  inkColorHex?: string;
  edgeStrength?: number;
  outputSrgb?: boolean;
}

/**
 * Manages full-res `SRGB8_ALPHA8` MSAA `colorTarget` (`samples: 4 -> 2 -> 0` governed under
 * `RT_BUDGET_BYTES = 56 MiB`) + half-res `gbufferTarget` (`RGBA8` world normals + 24-bit
 * `DepthTexture`, `samples: 0`, `<= 16 MiB`), DPR cap (`<= 2`), and automatic scale-down.
 */
export class SobelEdgePassController {
  public readonly maxVramBytes: number;
  public readonly rtBudgetBytes: number;
  public readonly gbufferMaterial: SobelGbufferShaderMaterial;
  public readonly compositeMaterial: SobelCompositeShaderMaterial;

  public colorTarget: THREE.WebGLRenderTarget;
  public gbufferTarget: THREE.WebGLRenderTarget;

  private readonly fullscreenScene: THREE.Scene;
  private readonly fullscreenCamera: THREE.OrthographicCamera;
  private readonly quadGeometry: THREE.PlaneGeometry;
  private readonly quadMesh: THREE.Mesh;
  private readonly requestedSamples: number;

  private logicalWidth = 1600;
  private logicalHeight = 900;
  private effectiveDpr = 1;
  private colorPixelWidth = 1600;
  private colorPixelHeight = 900;
  private colorTargetSamples = 0;
  private gbufferPixelWidth = 800;
  private gbufferPixelHeight = 450;
  private lastRenderDrawCalls = 0;
  private disposed = false;

  constructor(options: SobelEdgePassOptions = {}) {
    this.maxVramBytes =
      Number.isFinite(options.maxVramBytes) && (options.maxVramBytes as number) > 0
        ? (options.maxVramBytes as number)
        : SOBEL_DEFAULT_MAX_VRAM_BYTES;
    this.rtBudgetBytes =
      Number.isFinite(options.rtBudgetBytes) && (options.rtBudgetBytes as number) > 0
        ? (options.rtBudgetBytes as number)
        : SOBEL_RT_BUDGET_BYTES;
    this.requestedSamples = options.targetMsaaSamples ?? 4;

    this.gbufferMaterial = createSobelGbufferMaterial();
    this.compositeMaterial = createSobelCompositeMaterial({
      cameraNear: options.cameraNear,
      cameraFar: options.cameraFar,
      depthThreshold: options.depthThreshold,
      normalThreshold: options.normalThreshold,
      inkColorHex: options.inkColorHex,
      edgeStrength: options.edgeStrength,
      outputSrgb: options.outputSrgb,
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
    this.colorTargetSamples = dims.colorSamples;
    this.gbufferPixelWidth = dims.gW;
    this.gbufferPixelHeight = dims.gH;

    this.colorTarget = this.createColorTarget(dims.colorW, dims.colorH, dims.colorSamples);
    this.gbufferTarget = this.createGbufferTarget(dims.gW, dims.gH);
    this.compositeMaterial.uniforms.uTexelSize.value.set(1 / dims.gW, 1 / dims.gH);

    this.fullscreenScene = new THREE.Scene();
    this.fullscreenCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quadGeometry = new THREE.PlaneGeometry(2, 2);
    this.quadMesh = new THREE.Mesh(this.quadGeometry, this.compositeMaterial);
    this.quadMesh.frustumCulled = false;
    this.fullscreenScene.add(this.quadMesh);
  }

  private clampGbufferDims(gWIn: number, gHIn: number): { gW: number; gH: number } {
    let gW = Math.max(1, gWIn);
    let gH = Math.max(1, gHIn);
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
    return { gW, gH };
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
    colorSamples: number;
    gW: number;
    gH: number;
  } {
    const safeW = Number.isFinite(width) && width >= 1 ? Math.round(width) : 1600;
    const safeH = Number.isFinite(height) && height >= 1 ? Math.round(height) : 900;
    const safeDpr = Number.isFinite(dpr) ? Math.min(Math.max(1, dpr), SOBEL_MAX_DPR) : 1;

    let colorW = Math.max(1, Math.round(safeW * safeDpr));
    let colorH = Math.max(1, Math.round(safeH * safeDpr));
    let { gW, gH } = this.clampGbufferDims(Math.floor(colorW * 0.5), Math.floor(colorH * 0.5));

    // Govern MSAA samples (4 -> 2 -> 0) against total RT_BUDGET_BYTES (56 MiB)
    const sampleCandidates = [4, 2, 0].filter((s) => s <= this.requestedSamples);
    if (!sampleCandidates.includes(0)) sampleCandidates.push(0);

    let chosenSamples = 0;
    let fitFound = false;
    for (const s of sampleCandidates) {
      const colorBytesPerPx = 8 * (s > 0 ? s + 1 : 1);
      const totalBytes = colorW * colorH * colorBytesPerPx + gW * gH * 8;
      if (totalBytes <= this.rtBudgetBytes) {
        chosenSamples = s;
        fitFound = true;
        break;
      }
    }

    // If 0x MSAA still exceeds rtBudgetBytes (e.g. 4K/8K), downscale colorTarget + gbuffer proportionally
    if (!fitFound) {
      chosenSamples = 0;
      const gBytes = gW * gH * 8;
      const rawTotal = colorW * colorH * 8 + gBytes;
      if (rawTotal > this.rtBudgetBytes) {
        const scale = Math.sqrt(this.rtBudgetBytes / rawTotal);
        colorW = Math.max(1, Math.floor(colorW * scale));
        colorH = Math.max(1, Math.floor(colorH * scale));
        const clampedG = this.clampGbufferDims(Math.floor(colorW * 0.5), Math.floor(colorH * 0.5));
        gW = clampedG.gW;
        gH = clampedG.gH;

        while (colorW * colorH * 8 + gW * gH * 8 > this.rtBudgetBytes && (colorW > 1 || colorH > 1)) {
          if (colorW >= colorH && colorW > 1) {
            colorW -= 1;
          } else if (colorH > 1) {
            colorH -= 1;
          }
          const nextG = this.clampGbufferDims(Math.floor(colorW * 0.5), Math.floor(colorH * 0.5));
          gW = nextG.gW;
          gH = nextG.gH;
        }
      }
    }

    return {
      logicalWidth: safeW,
      logicalHeight: safeH,
      effectiveDpr: safeDpr,
      colorW,
      colorH,
      colorSamples: chosenSamples,
      gW,
      gH,
    };
  }

  private createColorTarget(
    width: number,
    height: number,
    samples: number
  ): THREE.WebGLRenderTarget {
    const target = new THREE.WebGLRenderTarget(width, height, {
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      colorSpace: THREE.SRGBColorSpace,
      samples,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    target.texture.colorSpace = THREE.SRGBColorSpace;
    return target;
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

  /**
   * Configures close-range 3D character depth precision (`cameraFar = 25, depthThreshold = 0.012`)
   * so `~0.2 m` limbs trigger crisp depth creases cleanly.
   */
  public setCloseRangePrecision(
    cameraFar = SOBEL_CLOSE_RANGE_CAMERA_FAR,
    depthThreshold = SOBEL_CLOSE_RANGE_DEPTH_THRESHOLD
  ): void {
    if (Number.isFinite(cameraFar) && cameraFar > 0.1) {
      this.compositeMaterial.uniforms.uCameraFar.value = cameraFar;
    }
    if (Number.isFinite(depthThreshold) && depthThreshold > 1e-5) {
      this.compositeMaterial.uniforms.uDepthThreshold.value = depthThreshold;
    }
  }

  public getEffectiveDpr(): number {
    return this.effectiveDpr;
  }

  public getColorTargetSamples(): number {
    return this.colorTargetSamples;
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
   * Estimates total VRAM usage in bytes across both MSAA `colorTarget`
   * (`8 * (samples > 0 ? samples + 1 : 1)` B/px) and half-res `gbufferTarget`.
   */
  public getTotalRenderTargetVramBytes(): number {
    const colorBytesPerPx = 8 * (this.colorTargetSamples > 0 ? this.colorTargetSamples + 1 : 1);
    const colorBytes = this.colorPixelWidth * this.colorPixelHeight * colorBytesPerPx;
    return colorBytes + this.estimateSobelVramBytes();
  }

  /**
   * Resizes both `colorTarget` (re-governing MSAA `4 -> 2 -> 0` under `56 MiB`) and
   * half-res `gbufferTarget` (`<= 16 MiB`), capping DPR at `<= 2`.
   */
  public resize(width: number, height: number, dpr = this.effectiveDpr): void {
    if (this.disposed) return;

    const dims = this.computeTargetDimensions(width, height, dpr);
    this.logicalWidth = dims.logicalWidth;
    this.logicalHeight = dims.logicalHeight;
    this.effectiveDpr = dims.effectiveDpr;

    if (
      dims.colorW !== this.colorPixelWidth ||
      dims.colorH !== this.colorPixelHeight ||
      dims.colorSamples !== this.colorTargetSamples
    ) {
      this.colorPixelWidth = dims.colorW;
      this.colorPixelHeight = dims.colorH;
      this.colorTargetSamples = dims.colorSamples;
      this.colorTarget.dispose();
      this.colorTarget = this.createColorTarget(dims.colorW, dims.colorH, dims.colorSamples);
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
   * 1. Renders main cel + inverted hull scene into MSAA `SRGB8_ALPHA8` `colorTarget` cleared `(0,0,0,0)`
   * 2. Renders DQS world-normal + 24-bit depth G-Buffer into half-res `gbufferTarget` (layer 0 only)
   * 3. Composites halo-free 3x3 Sobel internal creases onto `overrideTarget ?? null`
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

      // 1. Main cel + hull color pass into SRGB8_ALPHA8 MSAA target cleared (0,0,0,0)
      if (typeof renderer.setClearColor === 'function') {
        renderer.setClearColor(0x000000, 0);
      }
      renderer.setRenderTarget(this.colorTarget);
      renderer.clear(true, true, false);
      const callsBefore1 = autoReset ? 0 : (infoRender?.calls ?? 0);
      renderer.render(scene, camera);
      totalDrawCalls += Math.max(0, (infoRender?.calls ?? 0) - callsBefore1);

      // 2. Half-res World-Normal + 24-bit Depth G-Buffer pass (layer 0 only; excludes InvertedHull on layer 1 & Arc Ribbon on layer 2)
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

      // 3. Fullscreen 3x3 Sobel composite pass
      this.compositeMaterial.uniforms.uColorTex.value = this.colorTarget.texture;
      this.compositeMaterial.uniforms.uNormalTex.value = this.gbufferTarget.texture;
      this.compositeMaterial.uniforms.uDepthTex.value = this.gbufferTarget.depthTexture ?? null;

      if (typeof renderer.setClearColor === 'function') {
        renderer.setClearColor(0x000000, 0);
      }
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

/**
 * Backface Inverted-Hull Outline Material (`side: THREE.BackSide`) v3 with:
 * - `TEXCOORD_1` (`N_smooth` via `aSmoothNormal`) + Diagonal Projection Extrusion (`P[0][0]*nx, P[1][1]*ny`,
 *   100% immune to `camera.setViewOffset` off-axis skew)
 * - Per-vertex `in float aInkWeight` (`_INK_WEIGHT` / `ensureInkWeightAttribute(geom, 0.55)`)
 * - Perspective `deltaWorld` calibration + `uMinFeatureRadiusWorld` anti-inversion clamp
 * - `z_eye -> 0` singularity guard, pre-DQS morph targets, `uSmearVelTex` smear along `aSmoothNormal`,
 *   DQS skinning, and post-DQS `uGroundPivot` Squash & Stretch
 * - sRGB `uInkColor` CPU uniform (`17/255` `#111116`) converted via `srgbToLinearExact()` in GLSL + PMA output
 *
 * Phase 4/5 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/shaders/`).
 * Strict DAG invariant: may import `three`, `src/types/rig3d.ts`, and `../threeDqsSolver`
 * only. NEVER imports `three3dRigRuntime.ts`, sibling shaders, stores, or UI components.
 */

import * as THREE from 'three';
import type { InvertedHullUniforms } from '../../../types/rig3d';
import {
  DQS_GLSL_ES300_TRANSFORM_FN,
  DQS_GLSL_ES300_UNIFORMS,
  MAX_DQS_BONES,
  stripGlslVersionHeader,
  type Vec3Tuple,
} from '../threeDqsSolver';

// ============================================================================
// DEFAULTS & CPU EVALUATOR (SPEC §4.3)
// ============================================================================

export const INVERTED_HULL_DEFAULTS = {
  BASE_STROKE_PX: 1.8,
  MIN_STROKE_PX: 0.8,
  MAX_STROKE_PX: 2.4,
  INK_COLOR_HEX: '#111116',
  Z_NEAR: 0.1,
  VIEWPORT_WIDTH_PX: 1600,
  VIEWPORT_HEIGHT_PX: 900,
  FOCAL_LENGTH_MM: 50,
  REFERENCE_DISTANCE_M: 3.0,
  MIN_FEATURE_RADIUS_WORLD: 0.006,
  DEFAULT_INK_WEIGHT: 0.55,
} as const;

export interface InvertedHullStrokeResult {
  strokePx: number;
  clipped: boolean;
  nearClamped: boolean;
  worldExtrude: number;
}

export interface InvertedHullCalibratedResult extends InvertedHullStrokeResult {
  deltaWorld: number;
  featureClamped: boolean;
}

/**
 * Deterministic CPU evaluator for screen-space Inverted Hull stroke thickness
 * and `z_eye -> 0` singularity protection (`faz4:654-686` exact contract).
 */
export function evaluateInvertedHullStrokePx(
  zEye: number,
  focalLength: number = INVERTED_HULL_DEFAULTS.FOCAL_LENGTH_MM,
  viewportHeight: number = INVERTED_HULL_DEFAULTS.VIEWPORT_HEIGHT_PX,
  zNear: number = INVERTED_HULL_DEFAULTS.Z_NEAR,
  kBase: number = INVERTED_HULL_DEFAULTS.BASE_STROKE_PX,
  minPx: number = INVERTED_HULL_DEFAULTS.MIN_STROKE_PX,
  maxPx: number = INVERTED_HULL_DEFAULTS.MAX_STROKE_PX,
  cameraDistanceClamped = true
): InvertedHullStrokeResult {
  const finiteMin = Number.isFinite(minPx) ? minPx : INVERTED_HULL_DEFAULTS.MIN_STROKE_PX;
  const finiteMax = Number.isFinite(maxPx) ? maxPx : INVERTED_HULL_DEFAULTS.MAX_STROKE_PX;
  const safeMin = Math.max(0, Math.min(finiteMin, finiteMax));
  const safeMax = Math.max(safeMin, finiteMax);

  const safeFocal =
    Number.isFinite(focalLength) && focalLength > 1e-4
      ? focalLength
      : INVERTED_HULL_DEFAULTS.FOCAL_LENGTH_MM;
  const safeVh =
    Number.isFinite(viewportHeight) && viewportHeight > 1
      ? viewportHeight
      : INVERTED_HULL_DEFAULTS.VIEWPORT_HEIGHT_PX;
  const safeZNear =
    Number.isFinite(zNear) && zNear > 1e-4 ? zNear : INVERTED_HULL_DEFAULTS.Z_NEAR;
  const safeKBase =
    Number.isFinite(kBase) && kBase >= 0 ? kBase : INVERTED_HULL_DEFAULTS.BASE_STROKE_PX;

  if (!Number.isFinite(zEye) || zEye <= 0) {
    return {
      strokePx: 0,
      clipped: true,
      nearClamped: false,
      worldExtrude: 0,
    };
  }

  const denom = safeFocal * safeVh * 1e-3;

  if (zEye < safeZNear) {
    const strokePx = safeMin;
    const worldExtrude = (strokePx * safeZNear) / denom;
    return {
      strokePx,
      clipped: false,
      nearClamped: true,
      worldExtrude,
    };
  }

  const raw = safeKBase * (zEye / denom);
  const strokePx =
    cameraDistanceClamped !== false
      ? Math.min(safeMax, Math.max(safeMin, raw))
      : Math.max(0, raw);

  return {
    strokePx,
    clipped: false,
    nearClamped: false,
    worldExtrude: (strokePx * zEye) / denom,
  };
}

/**
 * Calibrated v3 perspective `deltaWorld` & `uMinFeatureRadiusWorld` CPU evaluator
 * matching `INVERTED_HULL_VERTEX_ES300` at reference camera distance (`3.0 m`).
 */
export function evaluateInvertedHullCalibratedStrokePx(opts: {
  zEye: number;
  projY?: number;
  viewportHeight?: number;
  zNear?: number;
  focalLength?: number;
  referenceDistance?: number;
  kBase?: number;
  minPx?: number;
  maxPx?: number;
  inkWeight?: number;
  minFeatureRadiusWorld?: number;
  cameraDistanceClamped?: boolean;
}): InvertedHullCalibratedResult {
  const zEye = opts.zEye;
  if (!Number.isFinite(zEye) || zEye <= 0) {
    return {
      strokePx: 0,
      clipped: true,
      nearClamped: false,
      worldExtrude: 0,
      deltaWorld: 0,
      featureClamped: false,
    };
  }

  const zNear =
    Number.isFinite(opts.zNear) && (opts.zNear as number) > 1e-4
      ? (opts.zNear as number)
      : INVERTED_HULL_DEFAULTS.Z_NEAR;
  const nearClamped = zEye < zNear;
  const zSafe = Math.max(zEye, zNear);
  const vh =
    Number.isFinite(opts.viewportHeight) && (opts.viewportHeight as number) > 1
      ? (opts.viewportHeight as number)
      : INVERTED_HULL_DEFAULTS.VIEWPORT_HEIGHT_PX;
  const focalSafe =
    Number.isFinite(opts.focalLength) && (opts.focalLength as number) > 1e-4
      ? (opts.focalLength as number)
      : INVERTED_HULL_DEFAULTS.FOCAL_LENGTH_MM;
  const refDist =
    Number.isFinite(opts.referenceDistance) && (opts.referenceDistance as number) > 0
      ? (opts.referenceDistance as number)
      : INVERTED_HULL_DEFAULTS.REFERENCE_DISTANCE_M;
  const projY =
    Number.isFinite(opts.projY) && Math.abs(opts.projY as number) > 1e-4
      ? Math.abs(opts.projY as number)
      : 1 / Math.tan((38 * Math.PI) / 360);
  const kBase =
    Number.isFinite(opts.kBase) && (opts.kBase as number) >= 0
      ? (opts.kBase as number)
      : INVERTED_HULL_DEFAULTS.BASE_STROKE_PX;
  const rawMin = Number.isFinite(opts.minPx) ? (opts.minPx as number) : INVERTED_HULL_DEFAULTS.MIN_STROKE_PX;
  const rawMax = Number.isFinite(opts.maxPx) ? (opts.maxPx as number) : INVERTED_HULL_DEFAULTS.MAX_STROKE_PX;
  const inkW = Number.isFinite(opts.inkWeight)
    ? (opts.inkWeight as number)
    : INVERTED_HULL_DEFAULTS.DEFAULT_INK_WEIGHT;
  const weightScale = Math.min(1.6, Math.max(0, inkW / INVERTED_HULL_DEFAULTS.DEFAULT_INK_WEIGHT));

  if (inkW <= 1e-3) {
    return {
      strokePx: 0,
      clipped: false,
      nearClamped,
      worldExtrude: 0,
      deltaWorld: 0,
      featureClamped: false,
    };
  }

  const fovFactor = Math.min(2.0, Math.max(0.5, projY / 2.9042));
  const denom = refDist * (focalSafe / 50.0) * fovFactor;
  const rawPx = kBase * (zSafe / Math.max(denom, 1e-4)) * weightScale;
  const safeMin = Math.max(0, Math.min(rawMin, rawMax)) * Math.min(weightScale, 1.0);
  const safeMax = Math.min(2.8, Math.max(safeMin, rawMax * Math.max(weightScale, 1.0)));

  let strokePx =
    opts.cameraDistanceClamped !== false
      ? Math.min(safeMax, Math.max(safeMin, rawPx))
      : Math.max(0, rawPx);

  let deltaWorld = ((2.0 * strokePx) / vh) * (zSafe / projY);
  const minFeat =
    Number.isFinite(opts.minFeatureRadiusWorld)
      ? Math.max(0, opts.minFeatureRadiusWorld as number)
      : INVERTED_HULL_DEFAULTS.MIN_FEATURE_RADIUS_WORLD;
  let featureClamped = false;

  if (minFeat > 0 && deltaWorld > minFeat * 0.85 && deltaWorld > 1e-6) {
    const scale = (minFeat * 0.85) / deltaWorld;
    strokePx *= scale;
    deltaWorld = minFeat * 0.85;
    featureClamped = true;
  }

  return {
    strokePx,
    clipped: false,
    nearClamped,
    worldExtrude: deltaWorld,
    deltaWorld,
    featureClamped,
  };
}

/**
 * Parses a hex color (`#RGB`, `#RRGGBB`, `#RRGGBBAA`) into normalized sRGB-range RGBA `[0..1]`.
 * Kept in sRGB on CPU for `faz4:705-753` compatibility; GLSL converts via `srgbToLinearExact()`.
 */
export function parseInkHexToRgba(hex: string): [number, number, number, number] {
  const fallback: [number, number, number, number] = [17 / 255, 17 / 255, 22 / 255, 1.0];
  if (typeof hex !== 'string') return fallback;

  const clean = hex.trim().replace(/^#/, '');
  if (clean.length === 3) {
    const r = parseInt(clean[0] + clean[0], 16);
    const g = parseInt(clean[1] + clean[1], 16);
    const b = parseInt(clean[2] + clean[2], 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r / 255, g / 255, b / 255, 1.0];
    }
    return fallback;
  }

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

/**
 * Ensures `aInkWeight` attribute (`float`, default `0.55`) exists on geometry so
 * legacy GLBs without `_INK_WEIGHT` never silently cull outlines (`0.0`).
 * Automatically aliases glTF-loaded `_ink_weight` when present.
 */
export function ensureInkWeightAttribute(
  geometry: THREE.BufferGeometry,
  defaultWeight: number = INVERTED_HULL_DEFAULTS.DEFAULT_INK_WEIGHT
): THREE.BufferAttribute | undefined {
  const existing = geometry.getAttribute('aInkWeight');
  if (existing && existing.itemSize === 1) {
    return existing as THREE.BufferAttribute;
  }

  const gltfAttr = geometry.getAttribute('_ink_weight');
  if (gltfAttr && gltfAttr.itemSize === 1) {
    geometry.setAttribute('aInkWeight', gltfAttr);
    return gltfAttr as THREE.BufferAttribute;
  }

  const posAttr = geometry.getAttribute('position');
  if (!posAttr) return undefined;

  const safeWeight = Number.isFinite(defaultWeight)
    ? Math.max(0, defaultWeight)
    : INVERTED_HULL_DEFAULTS.DEFAULT_INK_WEIGHT;
  const arr = new Float32Array(posAttr.count);
  arr.fill(safeWeight);
  const attr = new THREE.Float32BufferAttribute(arr, 1);
  geometry.setAttribute('aInkWeight', attr);
  return attr;
}

// ============================================================================
// GLSL #version 300 es SHADERS
// ============================================================================

/**
 * Complete `#version 300 es` vertex shader for Inverted Hull v3 backface outlines.
 * Reads `in vec3 aSmoothNormal` and `in float aInkWeight`, applies pre-DQS morph targets,
 * DQS + smear along `aSmoothNormal` + post-DQS `uGroundPivot` squash, uses diagonal
 * projection XY (`P[0][0]*nx, P[1][1]*ny`, immune to `setViewOffset` off-axis skew),
 * and enforces perspective `deltaWorld <= 0.85 * uMinFeatureRadiusWorld`.
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const INVERTED_HULL_VERTEX_ES300 = /* glsl */ `#version 300 es
#include <common>
#include <morphtarget_pars_vertex>

in vec3 aSmoothNormal;
in float aInkWeight;

${DQS_GLSL_ES300_UNIFORMS}

uniform float uStrokeWidthBasePx;
uniform float uMinStrokePx;
uniform float uMaxStrokePx;
uniform float uZNear;
uniform float uFocalLength;
uniform float uViewportHeight;
uniform vec2 uViewportSize;
uniform float uCameraDistanceClamped;
uniform float uMinFeatureRadiusWorld;
uniform float uReferenceDistance;

${DQS_GLSL_ES300_TRANSFORM_FN}

void main() {
  vec3 transformed = vec3(position);
  vec3 objectNormal = vec3(normal);
  vec3 smoothNormal = length(aSmoothNormal) > 1e-4 ? vec3(aSmoothNormal) : objectNormal;

  #include <morphnormal_vertex>
  #include <morphtarget_vertex>

  applyDqsSquashAndSkinWithSmoothNormal(transformed, objectNormal, smoothNormal);

  vec4 worldPos = modelMatrix * vec4(transformed, 1.0);
  vec4 viewPos = viewMatrix * worldPos;
  vec3 viewSmoothNormal = mat3(viewMatrix) * (mat3(modelMatrix) * smoothNormal);
  vec4 clipPos = projectionMatrix * viewPos;

  float zEye = -viewPos.z;
  float extrudePx = 0.0;

  if (zEye > 0.0 && aInkWeight > 1e-3) {
    float zSafe = max(zEye, max(uZNear, 1e-4));
    float vw = max(uViewportSize.x, 1.0);
    float vh = max(uViewportSize.y > 0.5 ? uViewportSize.y : uViewportHeight, 1.0);
    float focalSafe = max(uFocalLength, 1e-4);
    float projY = max(abs(projectionMatrix[1][1]), 1e-4);

    float weightScale = clamp(aInkWeight / 0.55, 0.0, 1.6);
    float fovFactor = clamp(projY / 2.9042, 0.5, 2.0);
    float refDist = uReferenceDistance > 0.0 ? uReferenceDistance : 3.0;
    float denom = max(refDist * (focalSafe / 50.0) * fovFactor, 1e-4);

    float rawPx = uStrokeWidthBasePx * (zSafe / denom) * weightScale;
    float safeMin = max(0.0, min(uMinStrokePx, uMaxStrokePx)) * min(weightScale, 1.0);
    float safeMax = min(2.8, max(safeMin, uMaxStrokePx * max(weightScale, 1.0)));

    float foldCos = (dot(objectNormal, objectNormal) > 1e-8 && dot(smoothNormal, smoothNormal) > 1e-8)
      ? clamp(dot(normalize(objectNormal), normalize(smoothNormal)), 0.0, 1.0)
      : 1.0;
    float foldAtten = smoothstep(0.05, 0.65, foldCos);

    extrudePx = uCameraDistanceClamped > 0.5
      ? clamp(rawPx, safeMin, safeMax)
      : max(0.0, rawPx);
    extrudePx *= foldAtten;

    // Perspective deltaWorld calibration against uMinFeatureRadiusWorld
    float deltaWorld = (2.0 * extrudePx / vh) * (zSafe / projY);
    if (uMinFeatureRadiusWorld > 0.0) {
      float maxWorld = uMinFeatureRadiusWorld * 0.85;
      if (deltaWorld > maxWorld && deltaWorld > 1e-6) {
        extrudePx *= maxWorld / deltaWorld;
      }
    }

    vec2 clipNormalXY = vec2(projectionMatrix[0][0] * viewSmoothNormal.x, projectionMatrix[1][1] * viewSmoothNormal.y);
    float nLen = length(clipNormalXY);
    vec2 dir = nLen > 1e-5 ? clipNormalXY / nLen : vec2(0.0);

    clipPos.xy += vec2(2.0 * extrudePx / vw, 2.0 * extrudePx / vh) * dir * clipPos.w;
  }

  gl_Position = clipPos;
}
`;

/**
 * Complete `#version 300 es` unlit solid ink fragment shader (`#111116`)
 * converting sRGB `uInkColor` (`17/255`) via `srgbToLinearExact()` into
 * Premultiplied Alpha linear output for `SRGB8_ALPHA8` render targets.
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const INVERTED_HULL_FRAGMENT_ES300 = /* glsl */ `#version 300 es
uniform vec4 uInkColor;
uniform float uOutputSrgb;

layout(location = 0) out vec4 fragColor;

vec3 srgbToLinearExact(vec3 c) {
  vec3 safe = clamp(c, 0.0, 1.0);
  vec3 lo = safe / 12.92;
  vec3 hi = pow((safe + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), safe));
}

void main() {
  vec3 inkLinear = srgbToLinearExact(uInkColor.rgb);
  vec3 outRgb = uOutputSrgb > 0.5 ? clamp(uInkColor.rgb, 0.0, 1.0) : inkLinear;
  float alpha = clamp(uInkColor.a, 0.0, 1.0);
  fragColor = vec4(outRgb * alpha, alpha);
}
`;

// ============================================================================
// MATERIAL FACTORY & UNIFORM PATCHER
// ============================================================================

export interface InvertedHullMaterialOptions {
  strokeWidthPx?: number;
  strokeClampPx?: [number, number];
  outlineColorHex?: string;
  inkColor?: [number, number, number, number];
  zNear?: number;
  focalLength?: number;
  referenceDistance?: number;
  minFeatureRadiusWorld?: number;
  viewportWidth?: number;
  viewportHeight?: number;
  cameraDistanceClamped?: boolean;
  outputSrgb?: boolean;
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

export interface InvertedHullShaderUniformMap {
  [uniform: string]: THREE.IUniform<unknown>;
  uStrokeWidthBasePx: THREE.IUniform<number>;
  uMinStrokePx: THREE.IUniform<number>;
  uMaxStrokePx: THREE.IUniform<number>;
  uZNear: THREE.IUniform<number>;
  uFocalLength: THREE.IUniform<number>;
  uReferenceDistance: THREE.IUniform<number>;
  uMinFeatureRadiusWorld: THREE.IUniform<number>;
  uViewportHeight: THREE.IUniform<number>;
  uViewportSize: THREE.IUniform<THREE.Vector2>;
  uCameraDistanceClamped: THREE.IUniform<number>;
  uInkColor: THREE.IUniform<THREE.Vector4>;
  uOutputSrgb: THREE.IUniform<number>;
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

export type InvertedHullShaderMaterial = THREE.ShaderMaterial & {
  uniforms: InvertedHullShaderUniformMap;
};

function createIdentityDualQuatRotArray(): Float32Array {
  const arr = new Float32Array(MAX_DQS_BONES * 4);
  for (let i = 0; i < MAX_DQS_BONES; i++) {
    arr[i * 4 + 3] = 1;
  }
  return arr;
}

/**
 * Creates a `THREE.BackSide` `GLSL3` `ShaderMaterial` for the Inverted Hull v3 outline pass.
 */
export function createInvertedHullMaterial(
  options: InvertedHullMaterialOptions = {}
): InvertedHullShaderMaterial {
  const clampPair = options.strokeClampPx ?? [
    INVERTED_HULL_DEFAULTS.MIN_STROKE_PX,
    INVERTED_HULL_DEFAULTS.MAX_STROKE_PX,
  ];
  const rawMin = Number.isFinite(clampPair[0]) ? clampPair[0] : INVERTED_HULL_DEFAULTS.MIN_STROKE_PX;
  const rawMax = Number.isFinite(clampPair[1]) ? clampPair[1] : INVERTED_HULL_DEFAULTS.MAX_STROKE_PX;
  const safeMin = Math.max(0, Math.min(rawMin, rawMax));
  const safeMax = Math.max(safeMin, rawMax);

  const vpW =
    Number.isFinite(options.viewportWidth) && (options.viewportWidth as number) > 1
      ? (options.viewportWidth as number)
      : INVERTED_HULL_DEFAULTS.VIEWPORT_WIDTH_PX;
  const vpH =
    Number.isFinite(options.viewportHeight) && (options.viewportHeight as number) > 1
      ? (options.viewportHeight as number)
      : INVERTED_HULL_DEFAULTS.VIEWPORT_HEIGHT_PX;

  const inkRgba =
    options.inkColor ??
    parseInkHexToRgba(options.outlineColorHex ?? INVERTED_HULL_DEFAULTS.INK_COLOR_HEX);

  const squash = options.squashScale ?? [1, 1, 1];
  const postSquash = options.postSquashScale ?? [1, 1, 1];
  const groundPivot = options.groundPivot ?? [0, 0, 0];

  const uniforms: InvertedHullShaderUniformMap = {
    uStrokeWidthBasePx: {
      value:
        Number.isFinite(options.strokeWidthPx) && (options.strokeWidthPx as number) >= 0
          ? (options.strokeWidthPx as number)
          : INVERTED_HULL_DEFAULTS.BASE_STROKE_PX,
    },
    uMinStrokePx: { value: safeMin },
    uMaxStrokePx: { value: safeMax },
    uZNear: {
      value:
        Number.isFinite(options.zNear) && (options.zNear as number) > 1e-4
          ? (options.zNear as number)
          : INVERTED_HULL_DEFAULTS.Z_NEAR,
    },
    uFocalLength: {
      value:
        Number.isFinite(options.focalLength) && (options.focalLength as number) > 1e-4
          ? (options.focalLength as number)
          : INVERTED_HULL_DEFAULTS.FOCAL_LENGTH_MM,
    },
    uReferenceDistance: {
      value:
        Number.isFinite(options.referenceDistance) && (options.referenceDistance as number) >= 0
          ? (options.referenceDistance as number)
          : INVERTED_HULL_DEFAULTS.REFERENCE_DISTANCE_M,
    },
    uMinFeatureRadiusWorld: {
      value:
        Number.isFinite(options.minFeatureRadiusWorld) && (options.minFeatureRadiusWorld as number) >= 0
          ? (options.minFeatureRadiusWorld as number)
          : INVERTED_HULL_DEFAULTS.MIN_FEATURE_RADIUS_WORLD,
    },
    uViewportHeight: { value: vpH },
    uViewportSize: { value: new THREE.Vector2(vpW, vpH) },
    uCameraDistanceClamped: { value: options.cameraDistanceClamped === false ? 0.0 : 1.0 },
    uInkColor: { value: new THREE.Vector4(inkRgba[0], inkRgba[1], inkRgba[2], inkRgba[3]) },
    uOutputSrgb: { value: options.outputSrgb ? 1.0 : 0.0 },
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
    name: 'InvertedHullMaterial',
    glslVersion: THREE.GLSL3,
    vertexShader: stripGlslVersionHeader(INVERTED_HULL_VERTEX_ES300),
    fragmentShader: stripGlslVersionHeader(INVERTED_HULL_FRAGMENT_ES300),
    uniforms,
    side: THREE.BackSide,
    depthWrite: true,
    depthTest: true,
    toneMapped: false,
    lights: false,
    premultipliedAlpha: true,
  }) as InvertedHullShaderMaterial;

  material.userData = {
    ...material.userData,
    pbrEnabled: false,
    shaderRole: 'inverted-hull',
  };

  return material;
}

/**
 * Patches `InvertedHullUniforms` (`uOutlineWidthPx` / `strokeWidthPx`,
 * `uOutlineClampPx` / `strokeClampPx`, `uOutlineColor` / `outlineColorHex`,
 * `cameraDistanceClamped`, `minFeatureRadiusWorld`) onto an existing `InvertedHullMaterial`.
 */
export function applyInvertedHullUniformsPatch(
  material: THREE.ShaderMaterial,
  patch: Partial<InvertedHullUniforms> & {
    viewportWidth?: number;
    viewportHeight?: number;
    minFeatureRadiusWorld?: number;
    referenceDistance?: number;
    outputSrgb?: boolean;
  }
): void {
  const u = material.uniforms;
  if (!u) return;

  const widthPx = patch.strokeWidthPx ?? patch.uOutlineWidthPx;
  if (typeof widthPx === 'number' && Number.isFinite(widthPx) && widthPx >= 0) {
    if (u.uStrokeWidthBasePx) {
      u.uStrokeWidthBasePx.value = widthPx;
    }
  }

  const clampPair = patch.strokeClampPx ?? patch.uOutlineClampPx;
  if (clampPair && Array.isArray(clampPair) && clampPair.length >= 2) {
    const a = Number.isFinite(clampPair[0]) ? clampPair[0] : INVERTED_HULL_DEFAULTS.MIN_STROKE_PX;
    const b = Number.isFinite(clampPair[1]) ? clampPair[1] : INVERTED_HULL_DEFAULTS.MAX_STROKE_PX;
    const safeMin = Math.max(0, Math.min(a, b));
    const safeMax = Math.max(safeMin, b);
    if (u.uMinStrokePx) u.uMinStrokePx.value = safeMin;
    if (u.uMaxStrokePx) u.uMaxStrokePx.value = safeMax;
  }

  if (patch.uOutlineColor) {
    const [r, g, b, a] = patch.uOutlineColor;
    if (
      Number.isFinite(r) &&
      Number.isFinite(g) &&
      Number.isFinite(b) &&
      Number.isFinite(a)
    ) {
      if (u.uInkColor?.value instanceof THREE.Vector4) {
        u.uInkColor.value.set(r, g, b, a);
      } else if (u.uInkColor) {
        u.uInkColor.value = new THREE.Vector4(r, g, b, a);
      }
    }
  } else if (typeof patch.outlineColorHex === 'string') {
    const [r, g, b, a] = parseInkHexToRgba(patch.outlineColorHex);
    if (u.uInkColor?.value instanceof THREE.Vector4) {
      u.uInkColor.value.set(r, g, b, a);
    } else if (u.uInkColor) {
      u.uInkColor.value = new THREE.Vector4(r, g, b, a);
    }
  }

  if (typeof patch.cameraDistanceClamped === 'boolean' && u.uCameraDistanceClamped) {
    u.uCameraDistanceClamped.value = patch.cameraDistanceClamped ? 1.0 : 0.0;
  }

  if (
    typeof patch.minFeatureRadiusWorld === 'number' &&
    Number.isFinite(patch.minFeatureRadiusWorld) &&
    patch.minFeatureRadiusWorld >= 0 &&
    u.uMinFeatureRadiusWorld
  ) {
    u.uMinFeatureRadiusWorld.value = patch.minFeatureRadiusWorld;
  }

  if (
    typeof patch.referenceDistance === 'number' &&
    Number.isFinite(patch.referenceDistance) &&
    patch.referenceDistance >= 0 &&
    u.uReferenceDistance
  ) {
    u.uReferenceDistance.value = patch.referenceDistance;
  }

  if (typeof patch.outputSrgb === 'boolean' && u.uOutputSrgb) {
    u.uOutputSrgb.value = patch.outputSrgb ? 1.0 : 0.0;
  }

  if (typeof patch.viewportWidth === 'number' || typeof patch.viewportHeight === 'number') {
    const currentSize =
      u.uViewportSize?.value instanceof THREE.Vector2
        ? u.uViewportSize.value
        : new THREE.Vector2(
            INVERTED_HULL_DEFAULTS.VIEWPORT_WIDTH_PX,
            INVERTED_HULL_DEFAULTS.VIEWPORT_HEIGHT_PX
          );
    const nextW =
      typeof patch.viewportWidth === 'number' &&
      Number.isFinite(patch.viewportWidth) &&
      patch.viewportWidth > 1
        ? patch.viewportWidth
        : currentSize.x;
    const nextH =
      typeof patch.viewportHeight === 'number' &&
      Number.isFinite(patch.viewportHeight) &&
      patch.viewportHeight > 1
        ? patch.viewportHeight
        : currentSize.y;
    if (u.uViewportSize?.value instanceof THREE.Vector2) {
      u.uViewportSize.value.set(nextW, nextH);
    }
    if (u.uViewportHeight) {
      u.uViewportHeight.value = nextH;
    }
  }
}

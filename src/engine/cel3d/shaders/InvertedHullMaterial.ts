/**
 * Backface Inverted-Hull Outline Material (`side: THREE.BackSide`) with
 * `TEXCOORD_1` (`N_smooth` via `aSmoothNormal`) extrusion, screen-space pixel
 * clamping (`[0.8, 2.4] px`), aspect-uniform NDC XY offset, `z_eye -> 0`
 * singularity guard, pre-DQS morph targets, Squash & Stretch, and DQS skinning.
 *
 * Phase 4 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/shaders/`).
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
} as const;

export interface InvertedHullStrokeResult {
  strokePx: number;
  clipped: boolean;
  nearClamped: boolean;
  worldExtrude: number;
}

/**
 * Deterministic CPU evaluator for screen-space Inverted Hull stroke thickness
 * and `z_eye -> 0` singularity protection.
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

  const denom = safeFocal * (safeVh / 1000);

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
 * Parses a hex color (`#RGB`, `#RRGGBB`, `#RRGGBBAA`) into normalized linear-range RGBA `[0..1]`.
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

// ============================================================================
// GLSL #version 300 es SHADERS
// ============================================================================

/**
 * Complete `#version 300 es` vertex shader for Inverted Hull backface outlines.
 * Reads `in vec3 aSmoothNormal` (falling back to `normal` when near-zero),
 * applies pre-DQS morph targets, `uSquashScale`, and DQS to both position and
 * smooth normal, guards `zEye <= 0` and zero-length `clipNormalXY`, and extrudes
 * uniformly in screen-space pixels via `uViewportSize`.
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const INVERTED_HULL_VERTEX_ES300 = /* glsl */ `#version 300 es
#include <common>
#include <morphtarget_pars_vertex>

in vec3 aSmoothNormal;

${DQS_GLSL_ES300_UNIFORMS}

uniform float uStrokeWidthBasePx;
uniform float uMinStrokePx;
uniform float uMaxStrokePx;
uniform float uZNear;
uniform float uFocalLength;
uniform float uViewportHeight;
uniform vec2 uViewportSize;
uniform float uCameraDistanceClamped;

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

  if (zEye > 0.0) {
    float zSafe = max(zEye, max(uZNear, 1e-4));
    float vw = max(uViewportSize.x, 1.0);
    float vh = max(uViewportSize.y > 0.5 ? uViewportSize.y : uViewportHeight, 1.0);
    float focalSafe = max(uFocalLength, 1e-4);

    float rawPx = uStrokeWidthBasePx * (zSafe / (focalSafe * (vh / 1000.0)));
    float safeMin = max(0.0, min(uMinStrokePx, uMaxStrokePx));
    float safeMax = max(safeMin, uMaxStrokePx);

    extrudePx = uCameraDistanceClamped > 0.5
      ? clamp(rawPx, safeMin, safeMax)
      : max(0.0, rawPx);

    vec2 clipNormalXY = (projectionMatrix * vec4(viewSmoothNormal, 0.0)).xy;
    float nLen = length(clipNormalXY);
    vec2 dir = nLen > 1e-5 ? clipNormalXY / nLen : vec2(0.0);

    clipPos.xy += vec2(2.0 * extrudePx / vw, 2.0 * extrudePx / vh) * dir * clipPos.w;
  }

  gl_Position = clipPos;
}
`;

/**
 * Complete `#version 300 es` unlit solid ink fragment shader (`#111116`).
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const INVERTED_HULL_FRAGMENT_ES300 = /* glsl */ `#version 300 es
uniform vec4 uInkColor;

layout(location = 0) out vec4 fragColor;

void main() {
  fragColor = uInkColor;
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
  viewportWidth?: number;
  viewportHeight?: number;
  cameraDistanceClamped?: boolean;
  useDqs?: boolean;
  useDqsTex?: boolean;
  dqsBoneCount?: number;
  dualQuatTex?: THREE.DataTexture | null;
  squashScale?: Vec3Tuple;
}

export interface InvertedHullShaderUniformMap {
  [uniform: string]: THREE.IUniform<unknown>;
  uStrokeWidthBasePx: THREE.IUniform<number>;
  uMinStrokePx: THREE.IUniform<number>;
  uMaxStrokePx: THREE.IUniform<number>;
  uZNear: THREE.IUniform<number>;
  uFocalLength: THREE.IUniform<number>;
  uViewportHeight: THREE.IUniform<number>;
  uViewportSize: THREE.IUniform<THREE.Vector2>;
  uCameraDistanceClamped: THREE.IUniform<number>;
  uInkColor: THREE.IUniform<THREE.Vector4>;
  uSquashScale: THREE.IUniform<THREE.Vector3>;
  u_dualQuatRot: THREE.IUniform<Float32Array>;
  u_dualQuatTrans: THREE.IUniform<Float32Array>;
  uUseDqs: THREE.IUniform<number>;
  uDualQuatTex: THREE.IUniform<THREE.DataTexture | null>;
  uUseDqsTex: THREE.IUniform<number>;
  uDqsBoneCount: THREE.IUniform<number>;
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
 * Creates a `THREE.BackSide` `GLSL3` `ShaderMaterial` for the Inverted Hull outline pass.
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
    uViewportHeight: { value: vpH },
    uViewportSize: { value: new THREE.Vector2(vpW, vpH) },
    uCameraDistanceClamped: { value: options.cameraDistanceClamped === false ? 0.0 : 1.0 },
    uInkColor: { value: new THREE.Vector4(inkRgba[0], inkRgba[1], inkRgba[2], inkRgba[3]) },
    uSquashScale: { value: new THREE.Vector3(squash[0], squash[1], squash[2]) },
    u_dualQuatRot: { value: createIdentityDualQuatRotArray() },
    u_dualQuatTrans: { value: new Float32Array(MAX_DQS_BONES * 4) },
    uUseDqs: { value: options.useDqs === false ? 0.0 : 1.0 },
    uDualQuatTex: { value: options.dualQuatTex ?? null },
    uUseDqsTex: { value: options.useDqsTex ? 1.0 : 0.0 },
    uDqsBoneCount: { value: options.dqsBoneCount ?? 0 },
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
 * `cameraDistanceClamped`) onto an existing `InvertedHullMaterial`.
 */
export function applyInvertedHullUniformsPatch(
  material: THREE.ShaderMaterial,
  patch: Partial<InvertedHullUniforms> & { viewportWidth?: number; viewportHeight?: number }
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

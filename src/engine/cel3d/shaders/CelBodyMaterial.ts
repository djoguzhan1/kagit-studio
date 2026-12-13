/**
 * Unlit 1D Quantized Cel Body Material (`PBR = 0.0`) with Dual-Quaternion Skinning (DQS)
 * and Pre-DQS Morph Targets.
 *
 * Phase 4 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/shaders/`).
 * Strict DAG invariant: may import `three`, `src/types/rig3d.ts`, and `../threeDqsSolver`
 * only. NEVER imports `three3dRigRuntime.ts`, sibling shaders, stores, or UI components.
 */

import * as THREE from 'three';
import type { CelBodyUniforms } from '../../../types/rig3d';
import {
  DQS_GLSL_ES300_TRANSFORM_FN,
  DQS_GLSL_ES300_UNIFORMS,
  MAX_DQS_BONES,
  stripGlslVersionHeader,
  type Vec3Tuple,
} from '../threeDqsSolver';

// ============================================================================
// CEL RAMP CONSTANTS & CPU EVALUATOR (SPEC §4.2)
// ============================================================================

export const CEL_RAMP_THRESHOLDS = {
  HIGHLIGHT: 0.85,
  MIDTONE: 0.65,
  CORE_SHADOW: 0.20,
} as const;

export const CEL_RAMP_LEVELS = {
  HIGHLIGHT: 1.00,
  MIDTONE: 0.65,
  SOFT_SHADOW: 0.35,
  CORE_SHADOW: 0.15,
} as const;

export type CelRampBand = 'highlight' | 'midtone' | 'soft_shadow' | 'core_shadow';

export interface CelStepRampThresholds {
  HIGHLIGHT: number;
  MIDTONE: number;
  CORE_SHADOW: number;
}

export interface CelStepRampLevels {
  HIGHLIGHT: number;
  MIDTONE: number;
  SOFT_SHADOW: number;
  CORE_SHADOW: number;
}

export interface CelStepRampResult {
  clampedNDotL: number;
  band: CelRampBand;
  level: number;
}

export const DEFAULT_KEY_LIGHT_DIR: Vec3Tuple = (() => {
  const x = 0.45;
  const y = 0.78;
  const z = 0.43;
  const len = Math.hypot(x, y, z);
  return [x / len, y / len, z / len];
})();

/**
 * Deterministic CPU evaluator matching the 4-band quantized Disney 2D cel step ramp
 * (`0.85 / 0.65 / 0.20` -> `1.00 / 0.65 / 0.35 / 0.15`).
 */
export function evaluateCelStepRamp(
  nDotL: number,
  thresholds: CelStepRampThresholds = CEL_RAMP_THRESHOLDS,
  levels: CelStepRampLevels = CEL_RAMP_LEVELS
): CelStepRampResult {
  const safeNDotL = Number.isFinite(nDotL) ? nDotL : 0;
  const clampedNDotL = Math.min(1, Math.max(0, safeNDotL));

  if (clampedNDotL >= thresholds.HIGHLIGHT) {
    return {
      clampedNDotL,
      band: 'highlight',
      level: levels.HIGHLIGHT,
    };
  }

  if (clampedNDotL >= thresholds.MIDTONE) {
    return {
      clampedNDotL,
      band: 'midtone',
      level: levels.MIDTONE,
    };
  }

  if (clampedNDotL >= thresholds.CORE_SHADOW) {
    return {
      clampedNDotL,
      band: 'soft_shadow',
      level: levels.SOFT_SHADOW,
    };
  }

  return {
    clampedNDotL,
    band: 'core_shadow',
    level: levels.CORE_SHADOW,
  };
}

// ============================================================================
// GLSL #version 300 es SHADERS
// ============================================================================

/**
 * Complete `#version 300 es` vertex shader for unlit Cel Body rendering.
 * Applies pre-DQS morph targets, anisotropic Squash & Stretch (`uSquashScale`),
 * and DQS skinning (`<= 64` uniform array + `> 64` RGBA32F `DataTexture` fallback).
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const CEL_BODY_VERTEX_ES300 = /* glsl */ `#version 300 es
#include <common>
#include <morphtarget_pars_vertex>

${DQS_GLSL_ES300_UNIFORMS}

out vec2 vUv;
out vec3 vWorldNormal;

${DQS_GLSL_ES300_TRANSFORM_FN}

void main() {
  vUv = uv;
  vec3 transformed = vec3(position);
  vec3 objectNormal = vec3(normal);

  #include <morphnormal_vertex>
  #include <morphtarget_vertex>

  applyDqsSquashAndSkin(transformed, objectNormal);

  vec4 worldPos = modelMatrix * vec4(transformed, 1.0);
  vec3 worldNorm = mat3(modelMatrix) * objectNormal;
  float wnLen = length(worldNorm);
  vWorldNormal = wnLen > 1e-6 ? worldNorm / wnLen : vec3(0.0, 1.0, 0.0);

  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
`;

/**
 * Complete `#version 300 es` fragment shader for pure unlit (`PBR = 0.0`)
 * 1D quantized Disney 2D cel shading.
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const CEL_BODY_FRAGMENT_ES300 = /* glsl */ `#version 300 es
in vec2 vUv;
in vec3 vWorldNormal;

uniform vec3 uKeyLightDir;
uniform sampler2D uPaletteTex;
uniform float uHasPaletteTex;
uniform float uCelSteps;
uniform vec4 uBaseColor;
uniform vec4 uShadowColor;
uniform float uStepHighlight;
uniform float uStepMidtone;
uniform float uStepCoreShadow;
uniform float uLevelHighlight;
uniform float uLevelMidtone;
uniform float uLevelSoftShadow;
uniform float uLevelCoreShadow;

layout(location = 0) out vec4 fragColor;

float evaluateQuantizedCelRamp(float nDotL) {
  if (uCelSteps <= 2.0) {
    return nDotL >= uStepMidtone ? uLevelHighlight : uLevelSoftShadow;
  }

  if (uCelSteps <= 3.5) {
    if (nDotL >= uStepHighlight) {
      return uLevelHighlight;
    }
    if (nDotL >= uStepMidtone) {
      return uLevelMidtone;
    }
    if (nDotL >= uStepCoreShadow) {
      return uLevelSoftShadow;
    }
    return uLevelCoreShadow;
  }

  float steps = clamp(floor(uCelSteps + 0.5), 4.0, 8.0);
  float bandIdx = min(steps - 1.0, floor(nDotL * steps));
  float t = bandIdx / max(steps - 1.0, 1.0);
  return mix(uLevelCoreShadow, uLevelHighlight, t);
}

void main() {
  float nLen = length(vWorldNormal);
  vec3 N = nLen > 1e-6 ? vWorldNormal / nLen : vec3(0.0, 1.0, 0.0);

  float lLen = length(uKeyLightDir);
  vec3 L = lLen > 1e-6 ? uKeyLightDir / lLen : vec3(0.4227, 0.7327, 0.4039);

  float nDotL = clamp(dot(N, L), 0.0, 1.0);
  float I_cel = evaluateQuantizedCelRamp(nDotL);

  vec4 texSample = uHasPaletteTex > 0.5 ? texture(uPaletteTex, vUv) : vec4(1.0);
  vec3 albedo = texSample.rgb * uBaseColor.rgb;
  float alpha = texSample.a * uBaseColor.a;

  // Pure unlit cel blend (PBR = 0.0): shadow regions tint toward uShadowColor;
  // full highlight (I_cel == 1.0) outputs pure albedo.
  vec3 shadedRgb = mix(albedo * uShadowColor.rgb, albedo, I_cel);
  fragColor = vec4(shadedRgb, alpha);
}
`;

// ============================================================================
// MATERIAL FACTORY & UNIFORM PATCHER
// ============================================================================

export interface CelBodyMaterialOptions {
  lightDirection?: Vec3Tuple;
  baseColor?: [number, number, number, number];
  shadowColor?: [number, number, number, number];
  celSteps?: number;
  paletteTex?: THREE.Texture | null;
  useDqs?: boolean;
  useDqsTex?: boolean;
  dqsBoneCount?: number;
  dualQuatTex?: THREE.DataTexture | null;
  squashScale?: Vec3Tuple;
  transparent?: boolean;
}

export interface CelBodyShaderUniformMap {
  [uniform: string]: THREE.IUniform<unknown>;
  uKeyLightDir: THREE.IUniform<THREE.Vector3>;
  uPaletteTex: THREE.IUniform<THREE.Texture | null>;
  uHasPaletteTex: THREE.IUniform<number>;
  uCelSteps: THREE.IUniform<number>;
  uBaseColor: THREE.IUniform<THREE.Vector4>;
  uShadowColor: THREE.IUniform<THREE.Vector4>;
  uStepHighlight: THREE.IUniform<number>;
  uStepMidtone: THREE.IUniform<number>;
  uStepCoreShadow: THREE.IUniform<number>;
  uLevelHighlight: THREE.IUniform<number>;
  uLevelMidtone: THREE.IUniform<number>;
  uLevelSoftShadow: THREE.IUniform<number>;
  uLevelCoreShadow: THREE.IUniform<number>;
  uSquashScale: THREE.IUniform<THREE.Vector3>;
  u_dualQuatRot: THREE.IUniform<Float32Array>;
  u_dualQuatTrans: THREE.IUniform<Float32Array>;
  uUseDqs: THREE.IUniform<number>;
  uDualQuatTex: THREE.IUniform<THREE.DataTexture | null>;
  uUseDqsTex: THREE.IUniform<number>;
  uDqsBoneCount: THREE.IUniform<number>;
}

export type CelBodyShaderMaterial = THREE.ShaderMaterial & {
  uniforms: CelBodyShaderUniformMap;
};

function createIdentityDualQuatRotArray(): Float32Array {
  const arr = new Float32Array(MAX_DQS_BONES * 4);
  for (let i = 0; i < MAX_DQS_BONES; i++) {
    arr[i * 4 + 3] = 1;
  }
  return arr;
}

function normalizeDirectionTuple(dir: Vec3Tuple | undefined): THREE.Vector3 {
  if (!dir) {
    return new THREE.Vector3(...DEFAULT_KEY_LIGHT_DIR);
  }
  const [x, y, z] = dir;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return new THREE.Vector3(...DEFAULT_KEY_LIGHT_DIR);
  }
  const len = Math.hypot(x, y, z);
  if (len <= 1e-6) {
    return new THREE.Vector3(...DEFAULT_KEY_LIGHT_DIR);
  }
  return new THREE.Vector3(x / len, y / len, z / len);
}

/**
 * Instantiates a pure unlit (`PBR = 0.0`, `toneMapped: false`, `lights: false`)
 * Three.js WebGL2 `GLSL3` `ShaderMaterial` for the Cel Body pass.
 */
export function createCelBodyMaterial(options: CelBodyMaterialOptions = {}): CelBodyShaderMaterial {
  const baseColor = options.baseColor ?? [1, 1, 1, 1];
  const shadowColor = options.shadowColor ?? [0.18, 0.16, 0.24, 1.0];
  const squash = options.squashScale ?? [1, 1, 1];
  const celSteps = Number.isFinite(options.celSteps)
    ? Math.max(1, options.celSteps as number)
    : 3;

  const uniforms: CelBodyShaderUniformMap = {
    uKeyLightDir: { value: normalizeDirectionTuple(options.lightDirection) },
    uPaletteTex: { value: options.paletteTex ?? null },
    uHasPaletteTex: { value: options.paletteTex ? 1.0 : 0.0 },
    uCelSteps: { value: celSteps },
    uBaseColor: { value: new THREE.Vector4(baseColor[0], baseColor[1], baseColor[2], baseColor[3]) },
    uShadowColor: {
      value: new THREE.Vector4(shadowColor[0], shadowColor[1], shadowColor[2], shadowColor[3]),
    },
    uStepHighlight: { value: CEL_RAMP_THRESHOLDS.HIGHLIGHT },
    uStepMidtone: { value: CEL_RAMP_THRESHOLDS.MIDTONE },
    uStepCoreShadow: { value: CEL_RAMP_THRESHOLDS.CORE_SHADOW },
    uLevelHighlight: { value: CEL_RAMP_LEVELS.HIGHLIGHT },
    uLevelMidtone: { value: CEL_RAMP_LEVELS.MIDTONE },
    uLevelSoftShadow: { value: CEL_RAMP_LEVELS.SOFT_SHADOW },
    uLevelCoreShadow: { value: CEL_RAMP_LEVELS.CORE_SHADOW },
    uSquashScale: { value: new THREE.Vector3(squash[0], squash[1], squash[2]) },
    u_dualQuatRot: { value: createIdentityDualQuatRotArray() },
    u_dualQuatTrans: { value: new Float32Array(MAX_DQS_BONES * 4) },
    uUseDqs: { value: options.useDqs === false ? 0.0 : 1.0 },
    uDualQuatTex: { value: options.dualQuatTex ?? null },
    uUseDqsTex: { value: options.useDqsTex ? 1.0 : 0.0 },
    uDqsBoneCount: { value: options.dqsBoneCount ?? 0 },
  };

  const material = new THREE.ShaderMaterial({
    name: 'CelBodyMaterial',
    glslVersion: THREE.GLSL3,
    vertexShader: stripGlslVersionHeader(CEL_BODY_VERTEX_ES300),
    fragmentShader: stripGlslVersionHeader(CEL_BODY_FRAGMENT_ES300),
    uniforms,
    toneMapped: false,
    lights: false,
    side: THREE.FrontSide,
    transparent: options.transparent ?? false,
  }) as CelBodyShaderMaterial;

  material.userData = {
    ...material.userData,
    pbrEnabled: false,
    pbrWeight: 0.0,
    shaderRole: 'cel-body',
  };

  return material;
}

/**
 * Patches `CelBodyUniforms` and optional `paletteTex` cleanly onto an existing
 * `CelBodyMaterial` `ShaderMaterial` instance.
 */
export function applyCelUniformsPatch(
  material: THREE.ShaderMaterial,
  patch: Partial<CelBodyUniforms> & { paletteTex?: THREE.Texture | null }
): void {
  const u = material.uniforms;
  if (!u) return;

  if (patch.uLightDirection) {
    const dir = normalizeDirectionTuple(patch.uLightDirection);
    if (u.uKeyLightDir?.value instanceof THREE.Vector3) {
      u.uKeyLightDir.value.copy(dir);
    } else if (u.uKeyLightDir) {
      u.uKeyLightDir.value = dir;
    }
  }

  if (patch.uBaseColor) {
    const [r, g, b, a] = patch.uBaseColor;
    if (
      Number.isFinite(r) &&
      Number.isFinite(g) &&
      Number.isFinite(b) &&
      Number.isFinite(a)
    ) {
      if (u.uBaseColor?.value instanceof THREE.Vector4) {
        u.uBaseColor.value.set(r, g, b, a);
      } else if (u.uBaseColor) {
        u.uBaseColor.value = new THREE.Vector4(r, g, b, a);
      }
    }
  }

  if (patch.uShadowColor) {
    const [r, g, b, a] = patch.uShadowColor;
    if (
      Number.isFinite(r) &&
      Number.isFinite(g) &&
      Number.isFinite(b) &&
      Number.isFinite(a)
    ) {
      if (u.uShadowColor?.value instanceof THREE.Vector4) {
        u.uShadowColor.value.set(r, g, b, a);
      } else if (u.uShadowColor) {
        u.uShadowColor.value = new THREE.Vector4(r, g, b, a);
      }
    }
  }

  if (typeof patch.uCelSteps === 'number' && Number.isFinite(patch.uCelSteps)) {
    if (u.uCelSteps) {
      u.uCelSteps.value = Math.max(1, patch.uCelSteps);
    }
  }

  if (patch.paletteTex !== undefined) {
    if (u.uPaletteTex) {
      u.uPaletteTex.value = patch.paletteTex;
    }
    if (u.uHasPaletteTex) {
      u.uHasPaletteTex.value = patch.paletteTex ? 1.0 : 0.0;
    }
  }
}

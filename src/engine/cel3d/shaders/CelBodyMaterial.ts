/**
 * Unlit 1D Quantized Cel Body Material (`PBR = 0.0`) v3 with:
 * - Dual-Quaternion Skinning (DQS) + Post-DQS `uGroundPivot` Squash + `uSmearVelTex` Smear
 * - Per-Material Shadow Hue-Shifting (`uMaterialCtrlTex` + `deriveFallbackMaterialCtrl`)
 * - Rest-Space Ellipsoidal Face-Plane Proxy (`0` extra vertex attrs, `dot > 1e-8` guarded)
 * - Shaped Terminator + Chromatic Warmth Scatter + Stepped Spec/SSS + Dual-Sided Rim
 * - Hoisted `fwidth()` Teeth UV Sulcus, Continuous Sclera/Iris/Pupil Rig & `5x2` Face Atlas
 * - Crisp `"Iro-Tore"` Ink-on-Top LAST (`uInkAoTex`) + Premultiplied Alpha Output
 * - Full `faz4` Compatibility Guard (`mix(albedo * uShadowColor.rgb, albedo, I_cel)`)
 *
 * Phase 4/5 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/shaders/`).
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

/**
 * Ensures `aIsHeadFront` attribute (`float`, default `0.0`) exists on geometry,
 * aliasing glTF-loaded `_is_head_front` (`_IS_HEAD_FRONT`) when present.
 */
export function ensureHeadFrontAttribute(
  geometry: THREE.BufferGeometry,
  defaultValue = 0.0
): THREE.BufferAttribute | undefined {
  const existing = geometry.getAttribute('aIsHeadFront');
  if (existing && existing.itemSize === 1) {
    return existing as THREE.BufferAttribute;
  }

  const gltfAttr = geometry.getAttribute('_is_head_front');
  if (gltfAttr && gltfAttr.itemSize === 1) {
    geometry.setAttribute('aIsHeadFront', gltfAttr);
    return gltfAttr as THREE.BufferAttribute;
  }

  const posAttr = geometry.getAttribute('position');
  if (!posAttr) return undefined;
  const arr = new Float32Array(posAttr.count);
  if (defaultValue !== 0) {
    arr.fill(Number.isFinite(defaultValue) ? defaultValue : 0.0);
  }
  const attr = new THREE.Float32BufferAttribute(arr, 1);
  geometry.setAttribute('aIsHeadFront', attr);
  return attr;
}

// ============================================================================
// GLSL #version 300 es SHADERS
// ============================================================================

/**
 * Complete `#version 300 es` vertex shader for unlit Cel Body v3 rendering.
 * Applies pre-DQS morph targets, DQS skinning (`<= 64` uniform array + `> 64`
 * `uDualQuatTex` fallback), `uSmearVelTex` trailing smear along `aSmoothNormal`,
 * post-DQS `uGroundPivot` Squash & Stretch, and rest-space ellipsoidal face-plane proxy.
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const CEL_BODY_VERTEX_ES300 = /* glsl */ `#version 300 es
#include <common>
#include <morphtarget_pars_vertex>

in vec3 aSmoothNormal;
in float aIsHeadFront;

${DQS_GLSL_ES300_UNIFORMS}

uniform vec3 uHeadCenter;
uniform vec3 uHeadRadii;
uniform vec4 uFaceAtlasUvBounds;
uniform vec4 uFaceAtlasEyeBounds;
uniform vec4 uFaceAtlasMouthBounds;

out vec2 vUv;
out vec3 vWorldNormal;
out vec3 vWorldPos;
out vec3 vViewDir;
out vec3 vFaceProxyNormal;
out float vFaceProxyWeight;
out float vIsHeadFront;
out vec2 vFaceAtlasLocalUv;
out vec2 vFaceAtlasEyeUv;
out vec2 vFaceAtlasMouthUv;

${DQS_GLSL_ES300_TRANSFORM_FN}

vec3 safeNormalizeCelV(vec3 v, vec3 fallback) {
  float d = dot(v, v);
  return d > 1e-8 ? v * inversesqrt(d) : fallback;
}

void main() {
  vUv = uv;
  vec3 transformed = vec3(position);
  vec3 objectNormal = vec3(normal);
  vec3 smoothNormal = length(aSmoothNormal) > 1e-4 ? vec3(aSmoothNormal) : objectNormal;

  #include <morphnormal_vertex>
  #include <morphtarget_vertex>

  // Rest-space ellipsoidal face-plane proxy (0 extra attributes, dot > 1e-8 guarded)
  vec3 safeHeadRadii = max(uHeadRadii, vec3(1e-4));
  vec3 relHead = (transformed - uHeadCenter) / safeHeadRadii;
  float headDist = length(relHead);
  vec3 nProxyLocal = safeNormalizeCelV(relHead, smoothNormal);
  float faceProxyMask = (headDist <= 1.15 && smoothNormal.z > -0.1)
    ? (1.0 - smoothstep(0.95, 1.15, headDist)) * smoothstep(-0.1, 0.08, smoothNormal.z)
    : 0.0;

  vIsHeadFront = aIsHeadFront;
  vFaceAtlasLocalUv = (uFaceAtlasUvBounds.z > uFaceAtlasUvBounds.x && uFaceAtlasUvBounds.w > uFaceAtlasUvBounds.y)
    ? (uv - uFaceAtlasUvBounds.xy) / max(uFaceAtlasUvBounds.zw - uFaceAtlasUvBounds.xy, vec2(1e-5))
    : vec2(relHead.x * 0.5 + 0.5, 0.5 - relHead.y * 0.5);
  vFaceAtlasEyeUv = (uFaceAtlasEyeBounds.z > uFaceAtlasEyeBounds.x && uFaceAtlasEyeBounds.w > uFaceAtlasEyeBounds.y)
    ? (uv - uFaceAtlasEyeBounds.xy) / max(uFaceAtlasEyeBounds.zw - uFaceAtlasEyeBounds.xy, vec2(1e-5))
    : vec2(-1.0);
  vFaceAtlasMouthUv = (uFaceAtlasMouthBounds.z > uFaceAtlasMouthBounds.x && uFaceAtlasMouthBounds.w > uFaceAtlasMouthBounds.y)
    ? (uv - uFaceAtlasMouthBounds.xy) / max(uFaceAtlasMouthBounds.zw - uFaceAtlasMouthBounds.xy, vec2(1e-5))
    : vec2(-1.0);

  vec4 dqsQ0 = vec4(0.0, 0.0, 0.0, 1.0);
  bool dqsValid = false;
  applyDqsSquashAndSkinWithSmoothNormalOutQ0(transformed, objectNormal, smoothNormal, dqsQ0, dqsValid);

  vec3 sqProxy = nProxyLocal / max(uSquashScale, vec3(1e-4));
  vec3 proxyRot = dqsValid
    ? dqsTransformNormal(safeNormalizeCelV(sqProxy, nProxyLocal), dqsQ0)
    : safeNormalizeCelV(sqProxy, nProxyLocal);
  vec3 proxyPost = proxyRot / max(uPostSquashScale, vec3(1e-4));
  vFaceProxyNormal = safeNormalizeCelV(mat3(modelMatrix) * proxyPost, vec3(0.0, 0.0, 1.0));
  vFaceProxyWeight = faceProxyMask;

  vec4 worldPos = modelMatrix * vec4(transformed, 1.0);
  vWorldPos = worldPos.xyz;
  vViewDir = cameraPosition - worldPos.xyz;

  vec3 worldNorm = mat3(modelMatrix) * objectNormal;
  vWorldNormal = safeNormalizeCelV(worldNorm, vec3(0.0, 1.0, 0.0));

  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
`;

/**
 * Complete `#version 300 es` fragment shader for pure unlit (`PBR = 0.0`)
 * v3 Disney/Anime 2D cel shading with:
 * - `faz4:586` compat guard (`uArtistCelStrength < 0.5 || uShadowColor >= 0.999`)
 * - Per-material shadow hue-shifting (`uMaterialCtrlTex` + `deriveFallbackMaterialCtrl`)
 * - Rest-space face proxy (`52%` gated on skin warmth `ctrl.r`)
 * - Teeth UV sulcus & continuous sclera/iris/limbus/pupil rig + `5x2` `faceAtlasTex`
 * - Cavity AO -> Cel + Terminator Warmth -> Stepped Spec/SSS -> Dual-Sided Rim -> Ink-on-Top LAST
 * - Premultiplied Alpha output (`vec4(shadedRgb * alpha, alpha)`)
 *
 * Pass through `stripGlslVersionHeader()` when constructing `THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 })`.
 */
export const CEL_BODY_FRAGMENT_ES300 = /* glsl */ `#version 300 es
in vec2 vUv;
in vec3 vWorldNormal;
in vec3 vWorldPos;
in vec3 vViewDir;
in vec3 vFaceProxyNormal;
in float vFaceProxyWeight;
in float vIsHeadFront;
in vec2 vFaceAtlasLocalUv;
in vec2 vFaceAtlasEyeUv;
in vec2 vFaceAtlasMouthUv;

uniform vec3 uKeyLightDir;
uniform vec3 uKeyLightColor;
uniform vec3 uRimColor;
uniform float uRimStrength;
uniform vec3 uPracticalLightDir;
uniform vec3 uPracticalLightColor;

uniform sampler2D uPaletteTex;
uniform float uHasPaletteTex;
uniform sampler2D uInkAoTex;
uniform float uHasInkAoTex;
uniform sampler2D uMaterialCtrlTex;
uniform float uHasMaterialCtrlTex;
uniform sampler2D uFaceAtlasTex;
uniform float uHasFaceAtlasTex;

uniform vec4 uFaceAtlasMeta; // (cols, rows, frameIndex, blend)
uniform vec4 uFaceAtlasEyeBounds;
uniform vec4 uFaceAtlasMouthBounds;
uniform float uFaceAtlasEyeCol;
uniform float uFaceAtlasMouthCol;
uniform vec4 uEyeUvRectL;
uniform vec4 uEyeUvRectR;
uniform vec2 uEyeUvOffsetL;
uniform vec2 uEyeUvOffsetR;
uniform vec2 uIrisRadiusXY;
uniform float uPupilScale;
uniform float uPupilAspect;
uniform vec3 uIrisColor;
uniform vec3 uLimbusColor;
uniform vec4 uTeethUpperUvRect;
uniform vec4 uTeethLowerUvRect;

uniform float uCelSteps;
uniform vec4 uBaseColor;
uniform vec4 uShadowColor;
uniform vec4 uInkColor;
uniform float uArtistCelStrength;
uniform float uTerminatorBias;
uniform float uOutputSrgb;

uniform float uStepHighlight;
uniform float uStepMidtone;
uniform float uStepCoreShadow;
uniform float uLevelHighlight;
uniform float uLevelMidtone;
uniform float uLevelSoftShadow;
uniform float uLevelCoreShadow;

layout(location = 0) out vec4 fragColor;

vec3 safeNormalizeCelF(vec3 v, vec3 fallback) {
  float d = dot(v, v);
  return d > 1e-8 ? v * inversesqrt(d) : fallback;
}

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

float evaluateAaCelRamp(float shapedDot, float aa) {
  float safeAa = max(aa, 0.008);
  if (uCelSteps <= 2.0) {
    float m = smoothstep(uStepMidtone - safeAa, uStepMidtone + safeAa, shapedDot);
    return mix(uLevelSoftShadow, uLevelHighlight, m);
  }
  if (uCelSteps <= 3.5) {
    float bCore = smoothstep(uStepCoreShadow - safeAa, uStepCoreShadow + safeAa, shapedDot);
    float bMid = smoothstep(uStepMidtone - safeAa, uStepMidtone + safeAa, shapedDot);
    float bHigh = smoothstep(uStepHighlight - safeAa, uStepHighlight + safeAa, shapedDot);
    float v = mix(uLevelCoreShadow, uLevelSoftShadow, bCore);
    v = mix(v, uLevelMidtone, bMid);
    v = mix(v, uLevelHighlight, bHigh);
    return v;
  }
  float steps = clamp(floor(uCelSteps + 0.5), 4.0, 8.0);
  float scaled = shapedDot * steps;
  float idx = floor(scaled);
  float frac = scaled - idx;
  float edge = smoothstep(1.0 - safeAa * steps, 1.0, frac);
  float bandIdx = min(steps - 1.0, idx + edge);
  return mix(uLevelCoreShadow, uLevelHighlight, bandIdx / max(steps - 1.0, 1.0));
}

vec4 deriveFallbackMaterialCtrl(vec3 albedo, float faceMask) {
  float yAlb = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
  float maxC = max(albedo.r, max(albedo.g, albedo.b));
  float minC = min(albedo.r, min(albedo.g, albedo.b));
  float chroma = maxC - minC;

  float isPeach = (albedo.r > albedo.g * 1.05 && albedo.g > albedo.b * 1.02 && yAlb > 0.20) ? 1.0 : 0.0;
  float skinSignal = clamp(max(faceMask * 0.85, isPeach), 0.0, 1.0);
  float isWhite = smoothstep(0.55, 0.75, yAlb) * (1.0 - smoothstep(0.08, 0.22, chroma));
  float isDark = 1.0 - smoothstep(0.015, 0.075, yAlb);

  vec4 ctrl = vec4(0.56, 0.65, 0.50, 0.52); // default midtone cloth
  ctrl = mix(ctrl, vec4(0.38, 0.68, 0.50, 0.42), isDark);
  ctrl = mix(ctrl, vec4(0.18, 0.22, 0.50, 0.50), isWhite);
  ctrl = mix(ctrl, vec4(0.90, 0.44, 0.50, 0.30), skinSignal * (1.0 - isWhite));
  return ctrl;
}

vec3 computeIroToreLinear(vec3 albedo) {
  float yAlb = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
  float warmness = clamp((albedo.r - albedo.b) * 2.2, 0.0, 1.0);
  vec3 warmInk = pow(max(albedo, vec3(1e-4)), vec3(1.18)) * vec3(0.36, 0.19, 0.14);
  vec3 coolInk = pow(max(albedo, vec3(1e-4)), vec3(1.12)) * vec3(0.22, 0.24, 0.32);
  vec3 tinted = mix(coolInk, warmInk, warmness);
  // Keep inner linework substantially darker than surrounding fill so it never blooms
  vec3 maxFloor = albedo * 0.44 + vec3(0.004);
  return clamp(min(tinted, maxFloor), vec3(0.004), mix(vec3(0.22), vec3(0.06), 1.0 - smoothstep(0.02, 0.25, yAlb)));
}

void applyTeethSulcus(vec2 uv, vec4 rect, vec2 uvDeriv, inout vec3 albedo, inout float inkSuppress) {
  if (rect.z <= rect.x || rect.w <= rect.y) return;
  if (uv.x < rect.x || uv.x > rect.z || uv.y < rect.y || uv.y > rect.w) return;

  vec2 rectSize = max(rect.zw - rect.xy, vec2(1e-5));
  vec2 localUv = (uv - rect.xy) / rectSize;
  float crownMask = smoothstep(0.12, 0.18, localUv.y);
  float crownCols = 6.0;
  float xScaled = localUv.x * crownCols;
  float seamDist = abs(fract(xScaled + 0.5) - 0.5) / crownCols;
  float pxU = max(uvDeriv.x / rectSize.x, 1e-4);
  float sulcusLine = (1.0 - smoothstep(0.010, 0.010 + pxU * 1.5, seamDist)) * crownMask;

  // Gingival shadow at gumline (localUv.y < 0.15), cool enamel on crowns
  vec3 gumTone = albedo * vec3(0.86, 0.58, 0.62);
  vec3 crownTone = mix(albedo, max(albedo, vec3(0.84, 0.86, 0.90)), 0.35);
  albedo = mix(gumTone, crownTone, crownMask);
  albedo = mix(albedo, albedo * vec3(0.68, 0.70, 0.78), sulcusLine * 0.48);
  inkSuppress = max(inkSuppress, 0.15 * crownMask);
}

void applyEyeRig(
  vec2 uv,
  vec4 rect,
  vec2 eyeOffset,
  vec2 uvDeriv,
  inout vec3 albedo,
  inout float corneaSpecBoost,
  inout float inkSuppress
) {
  if (rect.z <= rect.x || rect.w <= rect.y) return;
  if (uv.x < rect.x || uv.x > rect.z || uv.y < rect.y || uv.y > rect.w) return;

  vec2 rectSize = max(rect.zw - rect.xy, vec2(1e-5));
  vec2 eUv = ((uv - rect.xy) / rectSize) * 2.0 - 1.0;

  vec2 rIris = max(uIrisRadiusXY, vec2(0.05));
  float maxIrisR = max(rIris.x, rIris.y);
  float maxOffset = max(0.0, 0.96 - 0.65 * maxIrisR);
  float offLen = length(eyeOffset);
  vec2 clampedOffset = (offLen > maxOffset && offLen > 1e-6)
    ? eyeOffset * (maxOffset / offLen)
    : eyeOffset;

  vec2 p = eUv - clampedOffset;
  vec2 pIris = p / rIris;
  float irisDist = length(pIris);

  vec2 localPx = (uvDeriv / rectSize) * 2.0;
  float aa = max(length(localPx / rIris), 0.015);

  float irisMask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, irisDist);
  float limbusMask = smoothstep(0.78 - aa, 0.86 + aa, irisDist) * irisMask;

  float pScale = clamp(1.0 + clamp(uPupilScale, -0.4, 0.4), 0.5, 1.5);
  vec2 rPupil = rIris * (0.46 * pScale);
  vec2 pupilNorm = vec2(max(rPupil.x / max(uPupilAspect, 0.5), 0.02), max(rPupil.y, 0.02));
  float pupilDist = length(p / pupilNorm);
  float pupilMask = 1.0 - smoothstep(1.0 - aa * 1.5, 1.0 + aa * 1.5, pupilDist);

  vec2 catchPos = (p - vec2(-0.24 * rIris.x, 0.28 * rIris.y)) / max(rIris * 0.22, vec2(0.01));
  float catchMask = (1.0 - smoothstep(1.0 - aa * 2.0, 1.0 + aa * 2.0, length(catchPos))) * irisMask;

  // Sclera gradient + iris + dark limbus + pupil + cornea catchlight
  vec3 irisBase = mix(uIrisColor, uIrisColor * 1.35, clamp(0.5 - pIris.y * 0.5, 0.0, 1.0));
  vec3 eyeCol = albedo;
  eyeCol = mix(eyeCol, irisBase, irisMask);
  eyeCol = mix(eyeCol, uLimbusColor, limbusMask * 0.9);
  eyeCol = mix(eyeCol, vec3(0.008, 0.008, 0.012), pupilMask);
  eyeCol = mix(eyeCol, vec3(1.0), catchMask * 0.95);

  albedo = eyeCol;
  corneaSpecBoost = max(corneaSpecBoost, irisMask * 0.85);
  inkSuppress = max(inkSuppress, catchMask);
}

void main() {
  // Hoist all fwidth() derivative calls above any branches (WebGL2 rule)
  vec2 uvDeriv = fwidth(vUv);
  float uvPxWidth = max(uvDeriv.x, uvDeriv.y);

  vec4 ctrlInkAo = uHasInkAoTex > 0.5 ? texture(uInkAoTex, vUv) : vec4(0.0, 1.0, 0.0, 0.5);
  float rawInkMask = ctrlInkAo.r;
  float inkFw = fwidth(rawInkMask);

  vec3 N = safeNormalizeCelF(vWorldNormal, vec3(0.0, 1.0, 0.0));
  vec3 L = safeNormalizeCelF(uKeyLightDir, vec3(0.4227, 0.7327, 0.4039));
  vec3 V = safeNormalizeCelF(vViewDir, vec3(0.0, 0.0, 1.0));

  float rawDot = dot(N, L);
  float rawNDotL = clamp(rawDot, 0.0, 1.0);
  float rampFw = fwidth(rawDot);

  vec3 H = safeNormalizeCelF(L + V, L);
  float nDotH = max(dot(N, H), 0.0);
  float specFw = fwidth(nDotH);

  float fresnel = 1.0 - max(dot(N, V), 0.0);
  float rimFw = fwidth(fresnel);

  // Compatibility guard (faz4:586): preserve legacy unlit step ramp branch
  if (uArtistCelStrength < 0.5 || all(greaterThanEqual(uShadowColor.rgb, vec3(0.999)))) {
    float nDotL = rawNDotL;
    float I_cel = evaluateQuantizedCelRamp(nDotL);

    vec4 texSample = uHasPaletteTex > 0.5 ? texture(uPaletteTex, vUv) : vec4(1.0);
    vec3 albedo = texSample.rgb * uBaseColor.rgb;
    float alpha = texSample.a * uBaseColor.a;

    vec3 shadedRgb = mix(albedo * uShadowColor.rgb, albedo, I_cel);
    vec3 outRgb = uOutputSrgb > 0.5 ? linearToSrgbExact(shadedRgb) : shadedRgb;
    fragColor = vec4(outRgb * alpha, alpha);
    return;
  }

  // (1) Albedo + Teeth Sulcus + Eye Cornea/Pupil + 5x2 Face Atlas Composite
  vec4 texSample = uHasPaletteTex > 0.5 ? texture(uPaletteTex, vUv) : vec4(1.0);
  vec3 albedo = texSample.rgb * uBaseColor.rgb;
  float alpha = texSample.a * uBaseColor.a;

  if (uHasFaceAtlasTex > 0.5 && vIsHeadFront > 0.5) {
    float cols = max(uFaceAtlasMeta.x, 1.0);
    float rows = max(uFaceAtlasMeta.y, 1.0);
    float atlasWeight = clamp(uFaceAtlasMeta.w, 0.0, 1.0);
    bool hasEyeBounds = (uFaceAtlasEyeBounds.z > uFaceAtlasEyeBounds.x && uFaceAtlasEyeBounds.w > uFaceAtlasEyeBounds.y);
    bool hasMouthBounds = (uFaceAtlasMouthBounds.z > uFaceAtlasMouthBounds.x && uFaceAtlasMouthBounds.w > uFaceAtlasMouthBounds.y);

    if (hasEyeBounds || hasMouthBounds) {
      // Independent Row 0 (eyes) & Row 1 (mouth) compositing (flipY = false: row 0 is top [0, 1/rows])
      if (hasEyeBounds) {
        float inEye = (vFaceAtlasEyeUv.x >= 0.0 && vFaceAtlasEyeUv.x <= 1.0 &&
                       vFaceAtlasEyeUv.y >= 0.0 && vFaceAtlasEyeUv.y <= 1.0) ? 1.0 : 0.0;
        // Track B artist_flat_locked clamped micro-gaze shift (0 at neutral f01!)
        vec2 gazeShift = clamp(uEyeUvOffsetL, vec2(-0.08), vec2(0.08));
        vec2 eyeLocal = clamp(vFaceAtlasEyeUv - gazeShift, 0.0, 1.0);
        float eyeCol = clamp(floor(uFaceAtlasEyeCol + 0.5), 0.0, cols - 1.0);
        float eyeRow = 0.0;
        vec2 eyeTileUv = vec2((eyeCol + eyeLocal.x) / cols, (eyeRow + eyeLocal.y) / rows);
        vec4 eyeSample = texture(uFaceAtlasTex, eyeTileUv);
        albedo = mix(albedo, eyeSample.rgb, eyeSample.a * atlasWeight * inEye);
      }
      if (hasMouthBounds) {
        float inMouth = (vFaceAtlasMouthUv.x >= 0.0 && vFaceAtlasMouthUv.x <= 1.0 &&
                         vFaceAtlasMouthUv.y >= 0.0 && vFaceAtlasMouthUv.y <= 1.0) ? 1.0 : 0.0;
        vec2 mouthLocal = clamp(vFaceAtlasMouthUv, 0.0, 1.0);
        float mouthCol = clamp(floor(uFaceAtlasMouthCol + 0.5), 0.0, cols - 1.0);
        float mouthRow = min(1.0, rows - 1.0);
        vec2 mouthTileUv = vec2((mouthCol + mouthLocal.x) / cols, (mouthRow + mouthLocal.y) / rows);
        vec4 mouthSample = texture(uFaceAtlasTex, mouthTileUv);
        albedo = mix(albedo, mouthSample.rgb, mouthSample.a * atlasWeight * inMouth);
      }
    } else {
      vec2 localFuv = clamp(vFaceAtlasLocalUv, 0.0, 1.0);
      float inBounds = (vFaceAtlasLocalUv.x >= 0.0 && vFaceAtlasLocalUv.x <= 1.0 &&
                        vFaceAtlasLocalUv.y >= 0.0 && vFaceAtlasLocalUv.y <= 1.0) ? 1.0 : 0.0;
      float frameIdx = clamp(floor(uFaceAtlasMeta.z + 0.5), 0.0, cols * rows - 1.0);
      float col = mod(frameIdx, cols);
      float row = floor(frameIdx / cols);
      // flipY = false: row 0 is top [0.0, 1/rows]
      vec2 tileUv = vec2((col + localFuv.x) / cols, (row + localFuv.y) / rows);
      vec4 atlasSample = texture(uFaceAtlasTex, tileUv);
      float atlasBlend = atlasSample.a * atlasWeight * inBounds;
      albedo = mix(albedo, atlasSample.rgb, atlasBlend);
    }
  }

  float corneaSpecBoost = 0.0;
  float eyeInkSuppress = 0.0;
  applyTeethSulcus(vUv, uTeethUpperUvRect, uvDeriv, albedo, eyeInkSuppress);
  applyTeethSulcus(vUv, uTeethLowerUvRect, uvDeriv, albedo, eyeInkSuppress);
  applyEyeRig(vUv, uEyeUvRectL, uEyeUvOffsetL, uvDeriv, albedo, corneaSpecBoost, eyeInkSuppress);
  applyEyeRig(vUv, uEyeUvRectR, uEyeUvOffsetR, uvDeriv, albedo, corneaSpecBoost, eyeInkSuppress);

  // Per-material control texture or analytical fallback
  vec4 ctrl = uHasMaterialCtrlTex > 0.5
    ? texture(uMaterialCtrlTex, vUv)
    : deriveFallbackMaterialCtrl(albedo, vFaceProxyWeight);

  float yAlb = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
  float kDark = 1.0 - smoothstep(0.015, 0.075, yAlb);

  // Per-material shadow hue-shifting:
  // - Warm coral/terracotta for peach skin (high ctrl.r)
  // - Cool slate-lavender for white shirt/sclera/teeth (low ctrl.r)
  // - Highlight-preserving floor (>= 0.018 linear) for dark coats (#18181D)
  vec3 warmShadowTint = vec3(0.88, 0.54, 0.38);
  vec3 coolShadowTint = vec3(0.73, 0.76, 0.86);
  float warmthFactor = smoothstep(0.20, 0.85, ctrl.r);
  vec3 hueShiftMul = mix(coolShadowTint, warmShadowTint, warmthFactor);

  float shadowDepth = clamp(ctrl.g, 0.12, 0.85);
  vec3 shiftedShadow = albedo * mix(vec3(1.0), hueShiftMul, 0.88) * (1.0 - shadowDepth * 0.48);

  vec3 litAlbedo = mix(albedo, max(albedo * 1.12, vec3(0.018, 0.018, 0.022)), kDark);
  vec3 shadowAlbedo = mix(shiftedShadow, max(albedo * 0.62, vec3(0.010, 0.0105, 0.013)), kDark);

  // (2) Cavity AO toward shadowAlbedo (never muddy gray)
  float cavityAo = uHasInkAoTex > 0.5 ? ctrlInkAo.g : 1.0;
  float aoDarken = clamp((1.0 - cavityAo) * 0.65, 0.0, 0.75);
  vec3 aoLitAlbedo = mix(litAlbedo, shadowAlbedo, aoDarken);

  // (3) Rest-space ellipsoidal face-plane proxy (active for peach skin AND any front-face paper/cel color via vIsHeadFront)
  float skinGate = smoothstep(0.60, 0.85, ctrl.r) * (1.0 - kDark);
  float headFrontGate = smoothstep(0.35, 0.80, vIsHeadFront) * (1.0 - kDark);
  float proxyBlend = max(
    0.52 * clamp(vFaceProxyWeight, 0.0, 1.0) * skinGate,
    0.82 * headFrontGate
  );
  vec3 N_cel = safeNormalizeCelF(mix(N, safeNormalizeCelF(vFaceProxyNormal, N), proxyBlend), N);

  // Shaped terminator + chromatic warmth scatter band
  float celRawDot = dot(N_cel, L);
  float shapedDot = clamp(
    celRawDot + (ctrl.b - 0.5) * 0.50 + uTerminatorBias * (1.0 - abs(celRawDot)),
    0.0,
    1.0
  );
  float I_cel = evaluateAaCelRamp(shapedDot, rampFw);
  vec3 shadedRgb = mix(shadowAlbedo, aoLitAlbedo, I_cel) * uKeyLightColor;

  float termScatter = exp(-pow((shapedDot - uStepMidtone) / 0.045, 2.0));
  vec3 warmScatterColor = vec3(0.98, 0.42, 0.22);
  float skinScatterGate = smoothstep(0.68, 0.88, ctrl.r) * (1.0 - kDark);
  shadedRgb += warmScatterColor * (termScatter * 0.20 * skinScatterGate * uKeyLightColor);

  // (4) Stepped Specular, Backlit SSS & Dual-Sided Material-Modulated Rim
  float specMaskSigned = max(ctrl.a, corneaSpecBoost > 0.5 ? 0.85 : 0.0);
  float specStrength = smoothstep(0.55, 0.95, specMaskSigned);
  float specAa = max(specFw, 0.01);
  float specTier1 = smoothstep(0.90 - specAa, 0.90 + specAa, nDotH);
  float specTier2 = smoothstep(0.965 - specAa, 0.965 + specAa, nDotH);
  shadedRgb += uKeyLightColor * (specStrength * (0.28 * specTier1 + 0.50 * specTier2));

  float sssStrength = smoothstep(0.45, 0.05, ctrl.a) * (1.0 - corneaSpecBoost);
  float backLight = pow(clamp(dot(V, -L) * 0.5 + 0.5, 0.0, 1.0), 2.0);
  float sssMask = sssStrength * smoothstep(0.35, 0.85, fresnel) * (0.4 + 0.6 * backLight);
  shadedRgb += vec3(1.0, 0.46, 0.28) * (sssMask * 0.24 * (1.0 - kDark));

  // Dual-sided rim (0.55 + 0.45 g_key), kept subtle & matte on dark ink coats (0.20), suppressed on white paper (0.05)
  float rimAa = max(rimFw, 0.015);
  float rimBand = smoothstep(0.72 - rimAa, 0.72 + rimAa, fresnel);
  float g_key = clamp(rawDot * 0.5 + 0.5, 0.0, 1.0);
  float dualRimGate = 0.55 + 0.45 * g_key;
  float isWhiteShirt = smoothstep(0.65, 0.85, yAlb) * (1.0 - smoothstep(0.15, 0.45, ctrl.r));
  float matRimScale = mix(mix(0.28, 0.20, max(kDark, smoothstep(0.55, 0.80, ctrl.g))), 0.05, isWhiteShirt);
  shadedRgb += uRimColor * (rimBand * dualRimGate * matRimScale * uRimStrength);

  // Optional practical scene light contribution (lantern / glowing-letter / lightning)
  float practIntensity = max(uPracticalLightColor.r, max(uPracticalLightColor.g, uPracticalLightColor.b));
  if (practIntensity > 1e-4) {
    vec3 P = safeNormalizeCelF(uPracticalLightDir, L);
    float pDot = clamp(dot(N_cel, P), 0.0, 1.0);
    float pRamp = evaluateAaCelRamp(pDot, rampFw);
    float pRim = rimBand * (0.45 + 0.55 * clamp(dot(N, P) * 0.5 + 0.5, 0.0, 1.0));
    shadedRgb += uPracticalLightColor * (albedo * pRamp * 0.45 + pRim * 0.55);
  }

  // (5) LAST: Crisp fwidth Ink-on-Top ("Iro-Tore" tinted inner linework vs outer ink)
  if (uHasInkAoTex > 0.5) {
    float inkThresh = mix(0.42, 0.38, clamp(uvPxWidth * 120.0, 0.0, 1.0));
    float inkAa = max(inkFw, 0.04);
    float inkAlpha = smoothstep(inkThresh - inkAa, inkThresh + inkAa, rawInkMask) * (1.0 - eyeInkSuppress);
    vec3 outerInkLinear = srgbToLinearExact(uInkColor.rgb);
    vec3 lineRgb = mix(outerInkLinear, computeIroToreLinear(albedo), ctrlInkAo.b);
    shadedRgb = mix(shadedRgb, lineRgb, inkAlpha);
  }

  vec3 finalRgb = uOutputSrgb > 0.5 ? linearToSrgbExact(clamp(shadedRgb, 0.0, 1.0)) : shadedRgb;
  fragColor = vec4(finalRgb * alpha, alpha);
}
`;

// ============================================================================
// MATERIAL FACTORY & UNIFORM PATCHER
// ============================================================================

export interface CelBodyMaterialOptions {
  lightDirection?: Vec3Tuple;
  keyLightColor?: Vec3Tuple;
  rimColor?: Vec3Tuple;
  rimStrength?: number;
  practicalLightDir?: Vec3Tuple;
  practicalLightColor?: Vec3Tuple;
  baseColor?: [number, number, number, number];
  shadowColor?: [number, number, number, number];
  inkColor?: [number, number, number, number];
  celSteps?: number;
  paletteTex?: THREE.Texture | null;
  inkAoTex?: THREE.Texture | null;
  materialCtrlTex?: THREE.Texture | null;
  faceAtlasTex?: THREE.Texture | null;
  faceAtlasMeta?: [number, number, number, number];
  faceAtlasUvBounds?: [number, number, number, number];
  faceAtlasEyeBounds?: [number, number, number, number];
  faceAtlasMouthBounds?: [number, number, number, number];
  faceAtlasEyeCol?: number;
  faceAtlasMouthCol?: number;
  eyeUvRectL?: [number, number, number, number];
  eyeUvRectR?: [number, number, number, number];
  eyeUvOffsetL?: [number, number];
  eyeUvOffsetR?: [number, number];
  irisRadiusXY?: [number, number];
  pupilScale?: number;
  pupilAspect?: number;
  irisColor?: Vec3Tuple;
  limbusColor?: Vec3Tuple;
  teethUpperUvRect?: [number, number, number, number];
  teethLowerUvRect?: [number, number, number, number];
  headCenter?: Vec3Tuple;
  headRadii?: Vec3Tuple;
  artistCelStrength?: number;
  terminatorBias?: number;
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
  transparent?: boolean;
}

export interface CelBodyV3UniformPatch {
  paletteTex?: THREE.Texture | null;
  inkAoTex?: THREE.Texture | null;
  materialCtrlTex?: THREE.Texture | null;
  faceAtlasTex?: THREE.Texture | null;
  uKeyLightColor?: Vec3Tuple;
  uRimColor?: Vec3Tuple;
  uRimStrength?: number;
  uPracticalLightDir?: Vec3Tuple;
  uPracticalLightColor?: Vec3Tuple;
  uInkColor?: [number, number, number, number];
  uArtistCelStrength?: number;
  uTerminatorBias?: number;
  uOutputSrgb?: boolean | number;
  uFaceAtlasMeta?: [number, number, number, number];
  uFaceAtlasUvBounds?: [number, number, number, number];
  uFaceAtlasEyeBounds?: [number, number, number, number];
  uFaceAtlasMouthBounds?: [number, number, number, number];
  uFaceAtlasEyeCol?: number;
  uFaceAtlasMouthCol?: number;
  uEyeUvRectL?: [number, number, number, number];
  uEyeUvRectR?: [number, number, number, number];
  uEyeUvOffsetL?: [number, number];
  uEyeUvOffsetR?: [number, number];
  uEyeUvOffset?: [number, number];
  uIrisRadiusXY?: [number, number];
  uPupilScale?: number;
  uPupilAspect?: number;
  uIrisColor?: Vec3Tuple;
  uLimbusColor?: Vec3Tuple;
  uTeethUpperUvRect?: [number, number, number, number];
  uTeethLowerUvRect?: [number, number, number, number];
  uHeadCenter?: Vec3Tuple;
  uHeadRadii?: Vec3Tuple;
  uGroundPivot?: Vec3Tuple;
  uPostSquashScale?: Vec3Tuple;
  uSmearVelTex?: THREE.DataTexture | null;
  uEnableSmear?: boolean | number;
  uSmearStrength?: number;
}

export interface CelBodyShaderUniformMap {
  [uniform: string]: THREE.IUniform<unknown>;
  uKeyLightDir: THREE.IUniform<THREE.Vector3>;
  uKeyLightColor: THREE.IUniform<THREE.Vector3>;
  uRimColor: THREE.IUniform<THREE.Vector3>;
  uRimStrength: THREE.IUniform<number>;
  uPracticalLightDir: THREE.IUniform<THREE.Vector3>;
  uPracticalLightColor: THREE.IUniform<THREE.Vector3>;
  uPaletteTex: THREE.IUniform<THREE.Texture | null>;
  uHasPaletteTex: THREE.IUniform<number>;
  uInkAoTex: THREE.IUniform<THREE.Texture | null>;
  uHasInkAoTex: THREE.IUniform<number>;
  uMaterialCtrlTex: THREE.IUniform<THREE.Texture | null>;
  uHasMaterialCtrlTex: THREE.IUniform<number>;
  uFaceAtlasTex: THREE.IUniform<THREE.Texture | null>;
  uHasFaceAtlasTex: THREE.IUniform<number>;
  uFaceAtlasMeta: THREE.IUniform<THREE.Vector4>;
  uFaceAtlasUvBounds: THREE.IUniform<THREE.Vector4>;
  uFaceAtlasEyeBounds: THREE.IUniform<THREE.Vector4>;
  uFaceAtlasMouthBounds: THREE.IUniform<THREE.Vector4>;
  uFaceAtlasEyeCol: THREE.IUniform<number>;
  uFaceAtlasMouthCol: THREE.IUniform<number>;
  uEyeUvRectL: THREE.IUniform<THREE.Vector4>;
  uEyeUvRectR: THREE.IUniform<THREE.Vector4>;
  uEyeUvOffsetL: THREE.IUniform<THREE.Vector2>;
  uEyeUvOffsetR: THREE.IUniform<THREE.Vector2>;
  uIrisRadiusXY: THREE.IUniform<THREE.Vector2>;
  uPupilScale: THREE.IUniform<number>;
  uPupilAspect: THREE.IUniform<number>;
  uIrisColor: THREE.IUniform<THREE.Vector3>;
  uLimbusColor: THREE.IUniform<THREE.Vector3>;
  uTeethUpperUvRect: THREE.IUniform<THREE.Vector4>;
  uTeethLowerUvRect: THREE.IUniform<THREE.Vector4>;
  uHeadCenter: THREE.IUniform<THREE.Vector3>;
  uHeadRadii: THREE.IUniform<THREE.Vector3>;
  uCelSteps: THREE.IUniform<number>;
  uBaseColor: THREE.IUniform<THREE.Vector4>;
  uShadowColor: THREE.IUniform<THREE.Vector4>;
  uInkColor: THREE.IUniform<THREE.Vector4>;
  uArtistCelStrength: THREE.IUniform<number>;
  uTerminatorBias: THREE.IUniform<number>;
  uOutputSrgb: THREE.IUniform<number>;
  uStepHighlight: THREE.IUniform<number>;
  uStepMidtone: THREE.IUniform<number>;
  uStepCoreShadow: THREE.IUniform<number>;
  uLevelHighlight: THREE.IUniform<number>;
  uLevelMidtone: THREE.IUniform<number>;
  uLevelSoftShadow: THREE.IUniform<number>;
  uLevelCoreShadow: THREE.IUniform<number>;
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

function setVec3Uniform(uniform: THREE.IUniform<unknown> | undefined, v: Vec3Tuple): void {
  if (!uniform) return;
  const [x, y, z] = v;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;
  if (uniform.value instanceof THREE.Vector3) {
    uniform.value.set(x, y, z);
  } else {
    uniform.value = new THREE.Vector3(x, y, z);
  }
}

function setVec4Uniform(
  uniform: THREE.IUniform<unknown> | undefined,
  v: [number, number, number, number]
): void {
  if (!uniform) return;
  const [x, y, z, w] = v;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(w)) {
    return;
  }
  if (uniform.value instanceof THREE.Vector4) {
    uniform.value.set(x, y, z, w);
  } else {
    uniform.value = new THREE.Vector4(x, y, z, w);
  }
}

function setVec2Uniform(uniform: THREE.IUniform<unknown> | undefined, v: [number, number]): void {
  if (!uniform) return;
  const [x, y] = v;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return;
  if (uniform.value instanceof THREE.Vector2) {
    uniform.value.set(x, y);
  } else {
    uniform.value = new THREE.Vector2(x, y);
  }
}

/**
 * Instantiates a pure unlit (`PBR = 0.0`, `toneMapped: false`, `lights: false`)
 * Three.js WebGL2 `GLSL3` `ShaderMaterial` for the Cel Body v3 pass.
 */
export function createCelBodyMaterial(options: CelBodyMaterialOptions = {}): CelBodyShaderMaterial {
  const baseColor = options.baseColor ?? [1, 1, 1, 1];
  const shadowColor = options.shadowColor ?? [0.18, 0.16, 0.24, 1.0];
  const inkColor = options.inkColor ?? [17 / 255, 17 / 255, 22 / 255, 1.0];
  const squash = options.squashScale ?? [1, 1, 1];
  const postSquash = options.postSquashScale ?? [1, 1, 1];
  const groundPivot = options.groundPivot ?? [0, 0, 0];
  const celSteps = Number.isFinite(options.celSteps)
    ? Math.max(1, options.celSteps as number)
    : 3;

  const keyLightColor = options.keyLightColor ?? [1, 1, 1];
  const rimColor = options.rimColor ?? [1, 0.96, 0.9];
  const practicalLightColor = options.practicalLightColor ?? [0, 0, 0];
  const faceAtlasMeta = options.faceAtlasMeta ?? [5, 2, 0, 1];
  const faceAtlasUvBounds = options.faceAtlasUvBounds ?? [0, 0, 0, 0];
  const faceAtlasEyeBounds = options.faceAtlasEyeBounds ?? [0, 0, 0, 0];
  const faceAtlasMouthBounds = options.faceAtlasMouthBounds ?? [0, 0, 0, 0];
  const eyeUvRectL = options.eyeUvRectL ?? [0, 0, 0, 0];
  const eyeUvRectR = options.eyeUvRectR ?? [0, 0, 0, 0];
  const eyeUvOffsetL = options.eyeUvOffsetL ?? [0, 0];
  const eyeUvOffsetR = options.eyeUvOffsetR ?? [0, 0];
  const irisRadiusXY = options.irisRadiusXY ?? [0.36, 0.36];
  const irisColor = options.irisColor ?? [0.18, 0.22, 0.30];
  const limbusColor = options.limbusColor ?? [0.04, 0.04, 0.06];
  const teethUpperUvRect = options.teethUpperUvRect ?? [0, 0, 0, 0];
  const teethLowerUvRect = options.teethLowerUvRect ?? [0, 0, 0, 0];
  const headCenter = options.headCenter ?? [0, 1.55, 0.02];
  const headRadii = options.headRadii ?? [0.12, 0.14, 0.12];

  const uniforms: CelBodyShaderUniformMap = {
    uKeyLightDir: { value: normalizeDirectionTuple(options.lightDirection) },
    uKeyLightColor: { value: new THREE.Vector3(...keyLightColor) },
    uRimColor: { value: new THREE.Vector3(...rimColor) },
    uRimStrength: {
      value: Number.isFinite(options.rimStrength) ? (options.rimStrength as number) : 0.32,
    },
    uPracticalLightDir: { value: normalizeDirectionTuple(options.practicalLightDir ?? [0, 1, 0]) },
    uPracticalLightColor: { value: new THREE.Vector3(...practicalLightColor) },
    uPaletteTex: { value: options.paletteTex ?? null },
    uHasPaletteTex: { value: options.paletteTex ? 1.0 : 0.0 },
    uInkAoTex: { value: options.inkAoTex ?? null },
    uHasInkAoTex: { value: options.inkAoTex ? 1.0 : 0.0 },
    uMaterialCtrlTex: { value: options.materialCtrlTex ?? null },
    uHasMaterialCtrlTex: { value: options.materialCtrlTex ? 1.0 : 0.0 },
    uFaceAtlasTex: { value: options.faceAtlasTex ?? null },
    uHasFaceAtlasTex: { value: options.faceAtlasTex ? 1.0 : 0.0 },
    uFaceAtlasMeta: { value: new THREE.Vector4(...faceAtlasMeta) },
    uFaceAtlasUvBounds: { value: new THREE.Vector4(...faceAtlasUvBounds) },
    uFaceAtlasEyeBounds: { value: new THREE.Vector4(...faceAtlasEyeBounds) },
    uFaceAtlasMouthBounds: { value: new THREE.Vector4(...faceAtlasMouthBounds) },
    uFaceAtlasEyeCol: {
      value: Number.isFinite(options.faceAtlasEyeCol) ? Math.max(0, options.faceAtlasEyeCol as number) : 0,
    },
    uFaceAtlasMouthCol: {
      value: Number.isFinite(options.faceAtlasMouthCol) ? Math.max(0, options.faceAtlasMouthCol as number) : 0,
    },
    uEyeUvRectL: { value: new THREE.Vector4(...eyeUvRectL) },
    uEyeUvRectR: { value: new THREE.Vector4(...eyeUvRectR) },
    uEyeUvOffsetL: { value: new THREE.Vector2(...eyeUvOffsetL) },
    uEyeUvOffsetR: { value: new THREE.Vector2(...eyeUvOffsetR) },
    uIrisRadiusXY: { value: new THREE.Vector2(...irisRadiusXY) },
    uPupilScale: {
      value: Number.isFinite(options.pupilScale)
        ? Math.min(0.4, Math.max(-0.4, options.pupilScale as number))
        : 0.0,
    },
    uPupilAspect: {
      value:
        Number.isFinite(options.pupilAspect) && (options.pupilAspect as number) > 0
          ? (options.pupilAspect as number)
          : 1.0,
    },
    uIrisColor: { value: new THREE.Vector3(...irisColor) },
    uLimbusColor: { value: new THREE.Vector3(...limbusColor) },
    uTeethUpperUvRect: { value: new THREE.Vector4(...teethUpperUvRect) },
    uTeethLowerUvRect: { value: new THREE.Vector4(...teethLowerUvRect) },
    uHeadCenter: { value: new THREE.Vector3(...headCenter) },
    uHeadRadii: { value: new THREE.Vector3(...headRadii) },
    uCelSteps: { value: celSteps },
    uBaseColor: { value: new THREE.Vector4(baseColor[0], baseColor[1], baseColor[2], baseColor[3]) },
    uShadowColor: {
      value: new THREE.Vector4(shadowColor[0], shadowColor[1], shadowColor[2], shadowColor[3]),
    },
    uInkColor: { value: new THREE.Vector4(inkColor[0], inkColor[1], inkColor[2], inkColor[3]) },
    uArtistCelStrength: {
      value: Number.isFinite(options.artistCelStrength)
        ? (options.artistCelStrength as number)
        : 1.0,
    },
    uTerminatorBias: {
      value: Number.isFinite(options.terminatorBias) ? (options.terminatorBias as number) : 0.0,
    },
    uOutputSrgb: { value: options.outputSrgb ? 1.0 : 0.0 },
    uStepHighlight: { value: CEL_RAMP_THRESHOLDS.HIGHLIGHT },
    uStepMidtone: { value: CEL_RAMP_THRESHOLDS.MIDTONE },
    uStepCoreShadow: { value: CEL_RAMP_THRESHOLDS.CORE_SHADOW },
    uLevelHighlight: { value: CEL_RAMP_LEVELS.HIGHLIGHT },
    uLevelMidtone: { value: CEL_RAMP_LEVELS.MIDTONE },
    uLevelSoftShadow: { value: CEL_RAMP_LEVELS.SOFT_SHADOW },
    uLevelCoreShadow: { value: CEL_RAMP_LEVELS.CORE_SHADOW },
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
    name: 'CelBodyMaterial',
    glslVersion: THREE.GLSL3,
    vertexShader: stripGlslVersionHeader(CEL_BODY_VERTEX_ES300),
    fragmentShader: stripGlslVersionHeader(CEL_BODY_FRAGMENT_ES300),
    uniforms,
    toneMapped: false,
    lights: false,
    side: THREE.FrontSide,
    transparent: options.transparent ?? false,
    premultipliedAlpha: true,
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
 * Patches `CelBodyUniforms` and v3 textures/controls cleanly onto an existing
 * `CelBodyMaterial` `ShaderMaterial` instance.
 */
export function applyCelUniformsPatch(
  material: THREE.ShaderMaterial,
  patch: Partial<CelBodyUniforms> & CelBodyV3UniformPatch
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

  if (patch.uKeyLightColor) setVec3Uniform(u.uKeyLightColor, patch.uKeyLightColor);
  if (patch.uRimColor) setVec3Uniform(u.uRimColor, patch.uRimColor);
  if (typeof patch.uRimStrength === 'number' && Number.isFinite(patch.uRimStrength) && u.uRimStrength) {
    u.uRimStrength.value = Math.max(0, patch.uRimStrength);
  }
  if (patch.uPracticalLightDir) {
    const dir = normalizeDirectionTuple(patch.uPracticalLightDir);
    if (u.uPracticalLightDir?.value instanceof THREE.Vector3) {
      u.uPracticalLightDir.value.copy(dir);
    } else if (u.uPracticalLightDir) {
      u.uPracticalLightDir.value = dir;
    }
  }
  if (patch.uPracticalLightColor) setVec3Uniform(u.uPracticalLightColor, patch.uPracticalLightColor);

  if (patch.uBaseColor) setVec4Uniform(u.uBaseColor, patch.uBaseColor);
  if (patch.uShadowColor) setVec4Uniform(u.uShadowColor, patch.uShadowColor);
  if (patch.uInkColor) setVec4Uniform(u.uInkColor, patch.uInkColor);

  if (typeof patch.uCelSteps === 'number' && Number.isFinite(patch.uCelSteps) && u.uCelSteps) {
    u.uCelSteps.value = Math.max(1, patch.uCelSteps);
  }

  if (patch.paletteTex !== undefined) {
    if (u.uPaletteTex) u.uPaletteTex.value = patch.paletteTex;
    if (u.uHasPaletteTex) u.uHasPaletteTex.value = patch.paletteTex ? 1.0 : 0.0;
  }
  if (patch.inkAoTex !== undefined) {
    if (u.uInkAoTex) u.uInkAoTex.value = patch.inkAoTex;
    if (u.uHasInkAoTex) u.uHasInkAoTex.value = patch.inkAoTex ? 1.0 : 0.0;
  }
  if (patch.materialCtrlTex !== undefined) {
    if (u.uMaterialCtrlTex) u.uMaterialCtrlTex.value = patch.materialCtrlTex;
    if (u.uHasMaterialCtrlTex) u.uHasMaterialCtrlTex.value = patch.materialCtrlTex ? 1.0 : 0.0;
  }
  if (patch.faceAtlasTex !== undefined) {
    if (u.uFaceAtlasTex) u.uFaceAtlasTex.value = patch.faceAtlasTex;
    if (u.uHasFaceAtlasTex) u.uHasFaceAtlasTex.value = patch.faceAtlasTex ? 1.0 : 0.0;
  }

  if (
    typeof patch.uArtistCelStrength === 'number' &&
    Number.isFinite(patch.uArtistCelStrength) &&
    u.uArtistCelStrength
  ) {
    u.uArtistCelStrength.value = patch.uArtistCelStrength;
  }
  if (
    typeof patch.uTerminatorBias === 'number' &&
    Number.isFinite(patch.uTerminatorBias) &&
    u.uTerminatorBias
  ) {
    u.uTerminatorBias.value = patch.uTerminatorBias;
  }
  if (patch.uOutputSrgb !== undefined && u.uOutputSrgb) {
    u.uOutputSrgb.value =
      typeof patch.uOutputSrgb === 'boolean'
        ? patch.uOutputSrgb
          ? 1.0
          : 0.0
        : Number.isFinite(patch.uOutputSrgb)
          ? patch.uOutputSrgb
          : 0.0;
  }

  if (patch.uFaceAtlasMeta) setVec4Uniform(u.uFaceAtlasMeta, patch.uFaceAtlasMeta);
  if (patch.uFaceAtlasUvBounds) setVec4Uniform(u.uFaceAtlasUvBounds, patch.uFaceAtlasUvBounds);
  if (patch.uFaceAtlasEyeBounds) setVec4Uniform(u.uFaceAtlasEyeBounds, patch.uFaceAtlasEyeBounds);
  if (patch.uFaceAtlasMouthBounds) setVec4Uniform(u.uFaceAtlasMouthBounds, patch.uFaceAtlasMouthBounds);
  if (typeof patch.uFaceAtlasEyeCol === 'number' && Number.isFinite(patch.uFaceAtlasEyeCol) && u.uFaceAtlasEyeCol) {
    u.uFaceAtlasEyeCol.value = Math.max(0, patch.uFaceAtlasEyeCol);
  }
  if (typeof patch.uFaceAtlasMouthCol === 'number' && Number.isFinite(patch.uFaceAtlasMouthCol) && u.uFaceAtlasMouthCol) {
    u.uFaceAtlasMouthCol.value = Math.max(0, patch.uFaceAtlasMouthCol);
  }
  if (patch.uEyeUvRectL) setVec4Uniform(u.uEyeUvRectL, patch.uEyeUvRectL);
  if (patch.uEyeUvRectR) setVec4Uniform(u.uEyeUvRectR, patch.uEyeUvRectR);
  if (patch.uEyeUvOffset) {
    setVec2Uniform(u.uEyeUvOffsetL, patch.uEyeUvOffset);
    setVec2Uniform(u.uEyeUvOffsetR, patch.uEyeUvOffset);
  }
  if (patch.uEyeUvOffsetL) setVec2Uniform(u.uEyeUvOffsetL, patch.uEyeUvOffsetL);
  if (patch.uEyeUvOffsetR) setVec2Uniform(u.uEyeUvOffsetR, patch.uEyeUvOffsetR);
  if (patch.uIrisRadiusXY) setVec2Uniform(u.uIrisRadiusXY, patch.uIrisRadiusXY);
  if (typeof patch.uPupilScale === 'number' && Number.isFinite(patch.uPupilScale) && u.uPupilScale) {
    u.uPupilScale.value = Math.min(0.4, Math.max(-0.4, patch.uPupilScale));
  }
  if (
    typeof patch.uPupilAspect === 'number' &&
    Number.isFinite(patch.uPupilAspect) &&
    patch.uPupilAspect > 0 &&
    u.uPupilAspect
  ) {
    u.uPupilAspect.value = patch.uPupilAspect;
  }
  if (patch.uIrisColor) setVec3Uniform(u.uIrisColor, patch.uIrisColor);
  if (patch.uLimbusColor) setVec3Uniform(u.uLimbusColor, patch.uLimbusColor);
  if (patch.uTeethUpperUvRect) setVec4Uniform(u.uTeethUpperUvRect, patch.uTeethUpperUvRect);
  if (patch.uTeethLowerUvRect) setVec4Uniform(u.uTeethLowerUvRect, patch.uTeethLowerUvRect);
  if (patch.uHeadCenter) setVec3Uniform(u.uHeadCenter, patch.uHeadCenter);
  if (patch.uHeadRadii) setVec3Uniform(u.uHeadRadii, patch.uHeadRadii);
  if (patch.uGroundPivot) setVec3Uniform(u.uGroundPivot, patch.uGroundPivot);
  if (patch.uPostSquashScale) setVec3Uniform(u.uPostSquashScale, patch.uPostSquashScale);

  if (patch.uSmearVelTex !== undefined && u.uSmearVelTex) {
    u.uSmearVelTex.value = patch.uSmearVelTex;
  }
  if (patch.uEnableSmear !== undefined && u.uEnableSmear) {
    u.uEnableSmear.value =
      typeof patch.uEnableSmear === 'boolean'
        ? patch.uEnableSmear
          ? 1.0
          : 0.0
        : Number.isFinite(patch.uEnableSmear)
          ? patch.uEnableSmear
          : 0.0;
  }
  if (
    typeof patch.uSmearStrength === 'number' &&
    Number.isFinite(patch.uSmearStrength) &&
    u.uSmearStrength
  ) {
    u.uSmearStrength.value = patch.uSmearStrength;
  }
}

/**
 * INKTROPE V4/Faz 3 — Stream 3B: Level 2 Stylized Cel / Comic / Bas-Relief Pass (`#version 300 es`)
 * ---------------------------------------------------------------------------------------------------
 * Pure leaf-consumer module (unidirectional DAG: imports ONLY from `renderParitySpec`,
 * `facialActingEngine`, and `brushTextures`; ZERO imports from `webglSkinnedRenderer`,
 * `level1RelightingPass`, `film25dEngine`, `useStudioStore`, `exportEngine`, or `src/components/*`).
 *
 * Implements:
 *  1. Layer-Isolated 2.5D Bas-Relief (`B04 §3.1`, `FR-06`):
 *     - Consumes L2 `80 B/v` static VBO (`loc 6 a_smoothNormal`, `loc 7 a_reliefMeta`) & `b0..b4` UBOs.
 *     - Fixed per-region Z-layer offset (`arm_r < leg_r < torso < leg_l < head < arm_l`) +
 *       `0.02..0.05` `a_reliefZ` bas-relief delta (`0` torso-through-arm/head piercing, `0` ballooning).
 *     - `role = 5u (BACK_SHELL_HEAD)` carries `0` vertices in bas-relief mode.
 *  2. `transparent_lineart` `1px` Z-Prepass Bypass (`A6` Stick Figure):
 *     - Checks `(u_faceMetaInt.w & FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART) != 0u`.
 *     - Bypasses `alpha >= 0.5` Z-prepass cutout (`3.5/255` coverage + `depthMask(false)` + Painter's Order).
 *  3. Alpha-Gradient + Region-ID Outline Fusion (`FRAG_L2_OUTLINE_FUSION_ES300_SRC`):
 *     - Alpha-Gradient Sobel (`||∇alpha||`) + Region-ID discontinuity (`reg != reg_nbr`), ignoring `rawCrease`.
 *     - Artist-ink suppression (`0` double-inking) + OTS/ECU mip-bias ink guard (`-0.65` when `zoom >= 2.25`).
 *  4. Camera-Compensated Halftone (`zoomComp` in `[0.85, 1.5]`, `>= 4.0 px` pitch) & Analytic Anjyo Specular:
 *     - Analytic Anjyo tangent (`v_jacobian`) & true perspective view `V = normalize(u_camWorldPos - v_worldPos)`.
 *  5. Sphere Face Normal Projection (`n_z >= 0.35` guaranteed inside `faceEllipseMask`).
 *  6. `b4 PracticalLightsBlock` (`656 B`, `41 vec4`) quantized cel practicals `q_p = smoothstep(0.28, 0.34, ndl_p)`.
 */

import { GRAIN_TILE_SIZE } from './brushTextures';
import {
  FACE_ARCHETYPE_FLAG_IS_LED_VISOR,
  FACE_ARCHETYPE_FLAG_IS_RIGID_MECHANICAL,
  FACE_ARCHETYPE_FLAG_IS_SUNGLASSES,
  FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART,
  LID_MEET_Y_80_20,
} from './facialActingEngine';
import { RENDER_PARITY_SPEC, SMEAR_SPEC } from './renderParitySpec';

// ============================================================================
// Canonical Level 2 Constants, UBO Bindings & Stage-Scoped Texture Units
// ============================================================================

export const L2_BONE_UBO_BINDING = 0;
export const L2_PREV_BONE_UBO_BINDING = 1;
export const L2_SCENE_OPTICS_UBO_BINDING = 2;
export const L2_FACIAL_FRAME_UBO_BINDING = 3;
export const L2_PRACTICAL_LIGHTS_UBO_BINDING = 4;

export const L2_PRACTICAL_LIGHTS_BLOCK_VEC4S = 41;
export const L2_PRACTICAL_LIGHTS_BLOCK_BYTES = L2_PRACTICAL_LIGHTS_BLOCK_VEC4S * 16; // 656 B
export const L2_MAX_PRACTICAL_LIGHTS_PER_PIXEL = 3;
export const L2_MAX_TOTAL_LIGHTS_PER_PIXEL = 4; // 1 Klaus key + <= 3 practicals

export const L2_BAS_RELIEF_DELTA_MIN = 0.02;
export const L2_BAS_RELIEF_DELTA_MAX = 0.05;
export const L2_BAS_RELIEF_REGION_Z_STEP = 0.14;
export const L2_BACK_SHELL_HEAD_ROLE = 5;

export const L2_ALPHA_COVERAGE_DISCARD = RENDER_PARITY_SPEC.ALPHA_DISCARD_FLOAT; // 3.5 / 255.0
export const L2_ZPREPASS_ALPHA_CUTOUT = 0.5;

export const L2_HALFTONE_MIN_PITCH_PX = 4.0;
export const L2_HALFTONE_DEFAULT_PITCH_PX = 4.5;
export const L2_HALFTONE_ZOOM_COMP_MIN = 0.85;
export const L2_HALFTONE_ZOOM_COMP_MAX = 1.5;

export const L2_FACE_NORMAL_MIN_NZ = 0.35;
export const L2_OTS_ECU_ZOOM_THRESHOLD = 2.25;
export const L2_OTS_ECU_MIP_BIAS = -0.65;

export const L2_PRACTICAL_CEL_STEP_LO = 0.28;
export const L2_PRACTICAL_CEL_STEP_HI = 0.34;

/**
 * Canonical `conformingMeshEngine.ts` `vertexRegion` IDs ordered back-to-front:
 * `arm_r (3) < leg_r (5) < torso (1) < leg_l (4) < head (0) < arm_l (2)`
 */
export const L2_REGION_PAINTER_ORDER: readonly number[] = [3, 5, 1, 4, 0, 2] as const;

export const L2_PASS1_TEXTURE_UNITS = Object.freeze({
  u_tex: 0,
  u_normalTex: 1,
  u_texHeight: 2,
  u_horizonTexA: 3,
  u_horizonTexB: 4,
  u_faceMorphTex: 5,
  u_brushTex: 6,
  u_boneTex: 7,
  u_faceAuxAtlas: 8,
} as const);

export const L2_OUTLINE_FUSION_TEXTURE_UNITS = Object.freeze({
  u_resolveColorTex: 0,
  u_fgMetaTex: 1,
  u_tex: 2,
} as const);

// ============================================================================
// Pure CPU / Math Helpers (Deterministic, Zero-DOM, Gate G3 Verifiable)
// ============================================================================

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-6, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/**
 * `BACK_SHELL_HEAD` (`role = 5u`) carries strictly `0` vertices in Layer-Isolated Bas-Relief mode
 * (`B04 §3.1`, `B47:152`).
 */
export function getBackShellVertexCountForBasRelief(): number {
  return 0;
}

/**
 * Maps `conformingMeshEngine.ts` `vertexRegion` ID (`0=head, 1=torso, 2=arm_l, 3=arm_r, 4=leg_l, 5=leg_r`)
 * to strict monotonic Painter's rank `0..5`: `arm_r < leg_r < torso < leg_l < head < arm_l`.
 */
export function getBasReliefRegionPainterRank(regionId: number): number {
  switch (regionId | 0) {
    case 3: // arm_r
      return 0;
    case 5: // leg_r
      return 1;
    case 1: // torso
      return 2;
    case 4: // leg_l
      return 3;
    case 0: // head
      return 4;
    case 2: // arm_l
      return 5;
    default:
      return 2;
  }
}

function getFacePartSubOffsetForBasRelief(facePartRole: number): number {
  switch (facePartRole | 0) {
    case 3: // MOUTH_CAVITY
      return 0.0;
    case 0: // SKIN_SHELL
      return 0.005;
    case 1: // EYE_SOCKET_L
    case 2: // EYE_SOCKET_R
      return 0.01;
    case 6: // OVERLAY_BANGS
      return 0.015;
    case 7: // BROW_OVERLAY
      return 0.02;
    case 4: // RIGID_ACCESSORY
      return 0.025;
    case 5: // BACK_SHELL_HEAD
    default:
      return 0.0;
  }
}

/**
 * Computes Layer-Isolated 2.5D Bas-Relief Z (`zLayer + [0.02..0.05] reliefDelta + faceSubOffset`).
 * Since `L2_BAS_RELIEF_REGION_Z_STEP = 0.14 > 0.05 + 0.025 = 0.075`, `torso` can NEVER pierce `leg_l`,
 * `head`, or `arm_l`. When `isRigidMechanical` is true, locks `reliefDelta` to flat `0.02` (`0` distortion).
 */
export function computeLayerIsolatedBasReliefZ(
  regionId: number,
  reliefZNorm: number,
  facePartRole = 0,
  isRigidMechanical = false
): number {
  const rank = getBasReliefRegionPainterRank(regionId);
  const zLayer = rank * L2_BAS_RELIEF_REGION_Z_STEP;
  const r = Number.isFinite(reliefZNorm) ? clamp01(reliefZNorm) : 0.5;
  const reliefDelta = isRigidMechanical
    ? L2_BAS_RELIEF_DELTA_MIN
    : L2_BAS_RELIEF_DELTA_MIN + r * (L2_BAS_RELIEF_DELTA_MAX - L2_BAS_RELIEF_DELTA_MIN);
  const subOffset = getFacePartSubOffsetForBasRelief(facePartRole);
  return zLayer + reliefDelta + subOffset;
}

/**
 * Determines whether a fragment/draw should bypass standard `alpha >= 0.5` Z-prepass cutout
 * and instead render via `3.5 / 255.0` coverage with `depthMask(false)` + Painter's Order blending.
 * Preserves 100% of `1px` anti-aliased strokes (`alpha = 0.25`) on `A6` Stick Figure (`transparent_lineart`).
 */
export function shouldBypassAlphaCutoutZPrepass(archetypeFlags: number, alpha: number): boolean {
  const isTransparentLineart = (archetypeFlags & FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART) !== 0;
  if (!isTransparentLineart) return false;
  if (!Number.isFinite(alpha)) return false;
  return alpha >= L2_ALPHA_COVERAGE_DISCARD;
}

/**
 * OTS / ECU Mip-Bias Ink Guard (`B03 §4`): returns `-0.65` LOD bias when `cameraZoom >= 2.25`, else `0`.
 */
export function computeOtsEcuMipBias(cameraZoom: number): number {
  if (!Number.isFinite(cameraZoom)) return 0;
  return cameraZoom >= L2_OTS_ECU_ZOOM_THRESHOLD ? L2_OTS_ECU_MIP_BIAS : 0;
}

export interface OutlineFusionEvalParams {
  alphaSobelMag: number;
  regionDiscontinuity: boolean;
  localMinLuma: number;
  lineWeightPx?: number;
  cameraZoom?: number;
}

/**
 * Evaluates Alpha-Gradient (`||∇alpha||`) + Region-ID outline strength with Artist-Ink Suppression
 * (`0` double-inking where dark artist ink already exists) and OTS/ECU zoom crispness boost.
 */
export function computeOutlineFusionEdgeFactor(params: OutlineFusionEvalParams): number {
  const alphaEdge = smoothstep(0.14, 0.48, Math.max(0, params.alphaSobelMag));
  const regionEdge = params.regionDiscontinuity ? 1.0 : 0.0;
  const rawEdge = Math.max(alphaEdge, regionEdge * 0.92);

  const lineWeight =
    params.lineWeightPx !== undefined && Number.isFinite(params.lineWeightPx)
      ? Math.max(0.5, params.lineWeightPx)
      : 1.5;
  const minLuma = Number.isFinite(params.localMinLuma) ? clamp01(params.localMinLuma) : 1.0;

  // Artist-ink suppression: dark existing strokes (low luma) attenuate synthetic outline -> 0 double-inking
  const darkInkMask = smoothstep(0.42, 0.12, minLuma);
  const weightFactor = clamp(lineWeight / 1.5, 0.35, 1.0);
  const artistInkPresence = darkInkMask * weightFactor;
  const suppression = 1.0 - smoothstep(0.15, 0.65, artistInkPresence);

  const zoomBoost =
    params.cameraZoom !== undefined &&
    Number.isFinite(params.cameraZoom) &&
    params.cameraZoom >= L2_OTS_ECU_ZOOM_THRESHOLD
      ? 1.08
      : 1.0;

  return clamp01(rawEdge * suppression * zoomBoost);
}

export interface CameraCompensatedHalftoneResult {
  zoomComp: number;
  px: number;
  py: number;
  pitchPx: number;
}

/**
 * Computes Camera-Compensated Halftone coordinates anchored to `actorOriginPx` (`0` shower-door swim):
 * `zoomComp = clamp(sqrt(max(0.25, zoom)), 0.85, 1.5)`, `p_ht = (fragCoord - actorOriginPx) / zoomComp`,
 * with dot pitch strictly `>= 4.0 px` (`QG-09`, `VC-03`).
 */
export function computeCameraCompensatedHalftoneCoord(
  fragCoordX: number,
  fragCoordY: number,
  actorOriginPxX: number,
  actorOriginPxY: number,
  zoom: number,
  pitchPx = L2_HALFTONE_DEFAULT_PITCH_PX
): CameraCompensatedHalftoneResult {
  const safeZoom = Number.isFinite(zoom) ? zoom : 1.0;
  const zoomComp = clamp(
    Math.sqrt(Math.max(0.25, safeZoom)),
    L2_HALFTONE_ZOOM_COMP_MIN,
    L2_HALFTONE_ZOOM_COMP_MAX
  );
  const fx = Number.isFinite(fragCoordX) ? fragCoordX : 0;
  const fy = Number.isFinite(fragCoordY) ? fragCoordY : 0;
  const ox = Number.isFinite(actorOriginPxX) ? actorOriginPxX : 0;
  const oy = Number.isFinite(actorOriginPxY) ? actorOriginPxY : 0;
  const safePitch =
    Number.isFinite(pitchPx) && pitchPx >= L2_HALFTONE_MIN_PITCH_PX
      ? pitchPx
      : L2_HALFTONE_MIN_PITCH_PX;
  return {
    zoomComp,
    px: (fx - ox) / zoomComp,
    py: (fy - oy) / zoomComp,
    pitchPx: safePitch,
  };
}

export interface AnjyoTangentViewResult {
  tangent: [number, number, number];
  bitangent: [number, number, number];
  viewDir: [number, number, number];
}

/**
 * Evaluates Analytic Anjyo tangent (`t = normalize(vec3(J * [1, 0], 0))`), bitangent `b = n x t`,
 * and true perspective view vector `V = normalize(camWorldPos - worldPos)` (consistent with `P * V * M`).
 */
export function computeAnjyoTangentAndView(
  jac00: number,
  _jac01: number,
  jac10: number,
  _jac11: number,
  normal: readonly [number, number, number],
  worldPos: readonly [number, number, number],
  camWorldPos: readonly [number, number, number]
): AnjyoTangentViewResult {
  const txRaw = Number.isFinite(jac00) ? jac00 : 1;
  const tyRaw = Number.isFinite(jac10) ? jac10 : 0;
  const tLen = Math.hypot(txRaw, tyRaw);
  const tx = tLen > 1e-5 ? txRaw / tLen : 1;
  const ty = tLen > 1e-5 ? tyRaw / tLen : 0;
  const tangent: [number, number, number] = [tx, ty, 0];

  const nLen = Math.hypot(normal[0], normal[1], normal[2]);
  const nx = nLen > 1e-6 ? normal[0] / nLen : 0;
  const ny = nLen > 1e-6 ? normal[1] / nLen : 0;
  const nz = nLen > 1e-6 ? normal[2] / nLen : 1;

  // b = normalize(cross(n, t))
  const bxRaw = ny * 0 - nz * ty;
  const byRaw = nz * tx - nx * 0;
  const bzRaw = nx * ty - ny * tx;
  const bLen = Math.hypot(bxRaw, byRaw, bzRaw);
  const bitangent: [number, number, number] =
    bLen > 1e-6 ? [bxRaw / bLen, byRaw / bLen, bzRaw / bLen] : [0, 1, 0];

  const vxRaw = camWorldPos[0] - worldPos[0];
  const vyRaw = camWorldPos[1] - worldPos[1];
  const vzRaw = camWorldPos[2] - worldPos[2];
  const vLen = Math.hypot(vxRaw, vyRaw, vzRaw);
  const viewDir: [number, number, number] =
    vLen > 1e-6 ? [vxRaw / vLen, vyRaw / vLen, vzRaw / vLen] : [0, 0, 1];

  return { tangent, bitangent, viewDir };
}

/**
 * Sphere Face Normal Projection inside `faceEllipseMask` (`B04 §3.2`):
 * Guarantees `n_z >= 0.35` across the entire face when `alphaFace === 1` (`0` `c_z = 0` blackness).
 * `cranialCenterRadius` is `[centerU, centerV, radiusU, radiusV]`.
 */
export function computeSphereProxyFaceNormal(
  uv: readonly [number, number],
  cranialCenterRadius: readonly [number, number, number, number],
  surfaceNormal: readonly [number, number, number],
  alphaFace: number
): [number, number, number] {
  const sLen = Math.hypot(surfaceNormal[0], surfaceNormal[1], surfaceNormal[2]);
  const sx = sLen > 1e-6 ? surfaceNormal[0] / sLen : 0;
  const sy = sLen > 1e-6 ? surfaceNormal[1] / sLen : 0;
  const sz = sLen > 1e-6 ? surfaceNormal[2] / sLen : 1;

  const af = Number.isFinite(alphaFace) ? clamp01(alphaFace) : 0;
  if (af <= 0.01) {
    return [sx, sy, sz];
  }

  const cx = Number.isFinite(cranialCenterRadius[0]) ? cranialCenterRadius[0] : 0.5;
  const cy = Number.isFinite(cranialCenterRadius[1]) ? cranialCenterRadius[1] : 0.25;
  const rx = Math.max(1e-4, Number.isFinite(cranialCenterRadius[2]) ? cranialCenterRadius[2] : 0.15);
  const ry = Math.max(1e-4, Number.isFinite(cranialCenterRadius[3]) ? cranialCenterRadius[3] : 0.15);

  let fx = clamp((uv[0] - cx) / rx, -1, 1);
  let fy = clamp((uv[1] - cy) / ry, -1, 1);
  const r2 = fx * fx + fy * fy;
  if (r2 > 1.0) {
    const invR = 1.0 / Math.sqrt(r2);
    fx *= invR;
    fy *= invR;
  }

  const zSphere = Math.sqrt(Math.max(0.0, 1.0 - (fx * fx + fy * fy)));
  let px: number;
  let py: number;
  let pz: number;
  if (zSphere < L2_FACE_NORMAL_MIN_NZ) {
    pz = L2_FACE_NORMAL_MIN_NZ;
    const maxHoriz = Math.sqrt(1.0 - L2_FACE_NORMAL_MIN_NZ * L2_FACE_NORMAL_MIN_NZ);
    const hLen = Math.hypot(fx, fy);
    if (hLen > 1e-6) {
      const scale = maxHoriz / hLen;
      px = fx * scale;
      py = fy * scale;
    } else {
      px = 0;
      py = 0;
      pz = 1;
    }
  } else {
    px = fx;
    py = fy;
    pz = zSphere;
  }

  const mx = sx + (px - sx) * af;
  const my = sy + (py - sy) * af;
  const mz = sz + (pz - sz) * af;
  const mLen = Math.hypot(mx, my, mz);
  if (mLen <= 1e-6) {
    return [px, py, pz];
  }
  return [mx / mLen, my / mLen, mz / mLen];
}

/**
 * Evaluates quantized cel practical light ramp `q_p = smoothstep(0.28, 0.34, ndl_p)` (`b4` `PracticalLightsBlock`).
 */
export function evaluateQuantizedPracticalLight(ndl: number): number {
  if (!Number.isFinite(ndl)) return 0;
  return smoothstep(L2_PRACTICAL_CEL_STEP_LO, L2_PRACTICAL_CEL_STEP_HI, ndl);
}

// ============================================================================
// GLSL ES 3.00 (`#version 300 es`) Level 2 Shaders
// ============================================================================

const GLSL_PRACTICAL_LIGHTS_BLOCK = `
struct PracticalLightSlot {
  vec4 posRadius;      // xyz = world/local pos, w = radius
  vec4 colorIntensity; // rgb = color, w = intensity
  vec4 dirFalloff;     // xyz = dir, w = coneCosOrFalloff
  vec4 flagsAndShadow; // x = kind, y = softness, z = wetSpecGain, w = shadowIndex
};

layout(std140) uniform PracticalLightsBlock {
  vec4 u_lightMeta;            // [activePracticalCount, bounceR, bounceG, bounceB]
  vec4 u_fogParams;            // [fogDensity, fogStart, fogEnd, timeSec]
  vec4 u_fogColorKey;          // [fogR, fogG, fogB, fogKeyMix]
  vec4 u_actorHeadBubbles[6];  // [cx, cy, radius, weight]
  PracticalLightSlot u_lights[8];
};
`;

const GLSL_L2_SHARED_UBOS = `
layout(std140) uniform BoneBlock {
  vec4 u_boneData[320]; // 64 bones * 5 vec4
};

layout(std140) uniform PrevBoneBlock {
  vec4 u_prevBoneData[320]; // 64 bones * 5 vec4
};

layout(std140) uniform SceneOpticsBlock {
  mat4 u_viewProj;
  mat4 u_model;
  mat4 u_groundHomographyInv;
  vec4 u_cameraParams;      // [aspect, zoom, tiltRad, useSceneOptics]
  vec4 u_dofParams;         // [dofStrength, focusDist, maxBlurPx, nearCut]
  vec4 u_lightDir;
  vec4 u_bounds;            // [minX, minY, drawW, drawH]
  vec4 u_actorScaleMeta;    // [u_squashX, u_squashY, float(u_boneCount), float(u_stylizationMode)]
  vec4 u_keyColorAndBias;   // [keyR, keyG, keyB, shadowBias]
};

layout(std140) uniform FacialFrameBlock {
  vec4  u_morphWeightsPacked[8];
  vec4  u_gazeShiftUV;
  vec4  u_eyeBoxL;
  vec4  u_eyeBoxR;
  vec4  u_mouthBox;
  vec4  u_eyeIrisAtlasRect[4];
  vec4  u_eyeScleraAtlasRect[4];
  vec4  u_mouthCavAtlasRect;
  vec4  u_cranialSquash;    // [collarU, collarV, sx_head, sy_head]
  vec4  u_headTurnState;    // [psiEffRad, wrapCenterU, wrapCenterV, wrapRadiusU]
  vec4  u_cranialMeta;      // [headCenterV, headRadiusV, wrapRadiusV, wrapDepthScale]
  vec4  u_backHeadFillColor;
  vec4  u_visorBox;
  vec4  u_faceFxParams[2];
  uvec4 u_faceMetaInt;      // [rowsPerCh, eyeCount, mouthRealityMode, archetypeFlags]
  vec4  u_facialReserved[3];
};
`;

export const VERT_L2_BAS_RELIEF_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

layout(location = 0)  in vec2  a_restUV;
layout(location = 1)  in vec2  a_corUV;
layout(location = 2)  in vec4  a_weights;
layout(location = 3)  in uvec4 a_joints;
layout(location = 4)  in uvec4 a_regionAndFlags; // [regionId, shoulderFlag, shadeN, shadeM]
layout(location = 5)  in vec4  a_psdData;
layout(location = 6)  in vec3  a_smoothNormal;
layout(location = 7)  in vec4  a_reliefMeta;       // [reliefZ, alphaFace, shadowBias, hullWidth]
layout(location = 8)  in uvec2 a_faceMeta;         // [headVertIdPlus1, facePartRole 0..7]
layout(location = 9)  in vec4  a_weights2;
layout(location = 10) in uvec4 a_joints2;
layout(location = 11) in vec2  a_untangleDelta;

${GLSL_L2_SHARED_UBOS}
${GLSL_PRACTICAL_LIGHTS_BLOCK}

uniform sampler2D u_faceMorphTex; // UNIT 5 (RGBA16F, M=32)
uniform sampler2D u_boneTex;      // UNIT 7 (RGBA32F, B > 64 row-folded)

uniform vec2  u_origin;
uniform vec2  u_fboView;
uniform float u_fboScale;
uniform float u_hasMirror;
uniform float u_mirrorAxisX;
uniform float u_useMirroredShade;
uniform float u_isReflection;
uniform float u_hasUntangle;
uniform float u_useBoneTex;
uniform int   u_boneTexStride;
uniform int   u_boneRowBase;
uniform int   u_useK8;
uniform float u_hasFaceMorphTex;
uniform float u_smearEnv;
uniform vec4  u_shoulderPivots;
uniform vec4  u_headParallax;
uniform float u_hatFollowPx;

out vec2 v_uv;
out float v_shade;
out vec4 v_jacobian;
flat out uint v_faceRole;
flat out uint v_regionId;
out vec3 v_smoothNormal;
out vec4 v_reliefMeta;
out vec3 v_worldPos;
out vec2 v_velPx;

vec4 mulRowJac2x2(vec4 A, vec4 B) {
  return vec4(
    A.x * B.x + A.y * B.z,
    A.x * B.y + A.y * B.w,
    A.z * B.x + A.w * B.z,
    A.z * B.y + A.w * B.w
  );
}

float unwrapNear(float targetRad, float refRad) {
  float twoPi = 6.28318530718;
  float d = targetRad - refRad;
  d -= round(d / twoPi) * twoPi;
  return refRad + d;
}

vec4 fetchBoneSlot(int rowBase, uint b, int slot, bool isPrev, int prevStride) {
  if (u_useBoneTex < 0.5) {
    uint bi = min(b, 63u);
    uint idx = bi * 5u + uint(slot);
    return isPrev ? u_prevBoneData[idx] : u_boneData[idx];
  }
  int logicalRow = rowBase + int(b) + (isPrev ? prevStride : 0);
  ivec2 tc = ivec2((logicalRow >> 11) * 5 + slot, logicalRow & 2047);
  ivec2 texSz = textureSize(u_boneTex, 0);
  tc = clamp(tc, ivec2(0), max(ivec2(0), texSz - ivec2(1)));
  return texelFetch(u_boneTex, tc, 0);
}

vec2 evalPolarShearCoR(
  vec2 restPx,
  vec2 corPx,
  bool hasValidCor,
  bool isPrev,
  out vec4 outJac,
  out float outAvgTheta,
  out vec2 outScaleBar,
  out float outPairBendRad
) {
  float wSum = 0.0;
  vec2 lbsPos = vec2(0.0);
  vec2 lbsCor = vec2(0.0);
  vec4 jl = vec4(0.0);
  float thetaBar = 0.0;
  float pxxBar = 0.0;
  float pxyBar = 0.0;
  float pyyBar = 0.0;
  bool hasRefTheta = false;
  float refTheta = 0.0;
  float theta0 = 0.0;
  float theta1 = 0.0;
  bool hasTheta0 = false;
  bool hasTheta1 = false;
  uint maxBoneBound = uint(max(1, int(u_actorScaleMeta.z))) - 1u;

  int slotCount = (u_useK8 > 0) ? 8 : 4;
  for (int k = 0; k < 8; k++) {
    if (k >= slotCount) break;
    float w = 0.0;
    uint bi = 0u;
    if (k == 0) { w = a_weights.x; bi = a_joints.x; }
    else if (k == 1) { w = a_weights.y; bi = a_joints.y; }
    else if (k == 2) { w = a_weights.z; bi = a_joints.z; }
    else if (k == 3) { w = a_weights.w; bi = a_joints.w; }
    else if (k == 4) { w = a_weights2.x; bi = a_joints2.x; }
    else if (k == 5) { w = a_weights2.y; bi = a_joints2.y; }
    else if (k == 6) { w = a_weights2.z; bi = a_joints2.z; }
    else { w = a_weights2.w; bi = a_joints2.w; }

    if (w <= 1e-6) continue;
    bi = min(bi, maxBoneBound);

    vec4 s0 = fetchBoneSlot(u_boneRowBase, bi, 0, isPrev, u_boneTexStride);
    vec4 s1 = fetchBoneSlot(u_boneRowBase, bi, 1, isPrev, u_boneTexStride);
    vec4 s2 = fetchBoneSlot(u_boneRowBase, bi, 2, isPrev, u_boneTexStride);

    float theta = s2.w;
    if (!hasRefTheta) {
      hasRefTheta = true;
      refTheta = theta;
    } else {
      theta = unwrapNear(theta, refTheta);
    }
    if (k == 0) { theta0 = theta; hasTheta0 = true; }
    else if (k == 1) { theta1 = theta; hasTheta1 = true; }

    wSum += w;
    lbsPos += w * vec2(
      s0.x * restPx.x + s0.y * restPx.y + s1.x,
      s0.z * restPx.x + s0.w * restPx.y + s1.y
    );
    jl += w * s0;
    thetaBar += w * theta;
    pxxBar += w * s2.x;
    pxyBar += w * s2.y;
    pyyBar += w * s2.z;

    if (hasValidCor) {
      lbsCor += w * vec2(
        s0.x * corPx.x + s0.y * corPx.y + s1.x,
        s0.z * corPx.x + s0.w * corPx.y + s1.y
      );
    }
  }

  if (wSum <= 1e-6) {
    outJac = vec4(1.0, 0.0, 0.0, 1.0);
    outAvgTheta = 0.0;
    outScaleBar = vec2(1.0);
    outPairBendRad = 0.0;
    return restPx;
  }

  float invW = 1.0 / wSum;
  thetaBar *= invW;
  pxxBar *= invW;
  pxyBar *= invW;
  pyyBar *= invW;
  outScaleBar = vec2(abs(pxxBar), abs(pyyBar));

  if (hasTheta0 && hasTheta1) {
    float t1u = unwrapNear(theta1, theta0);
    outAvgTheta = 0.5 * (theta0 + t1u);
    outPairBendRad = abs(t1u - theta0);
  } else if (hasTheta0) {
    outAvgTheta = theta0;
    outPairBendRad = 0.0;
  } else {
    outAvgTheta = thetaBar;
    outPairBendRad = 0.0;
  }

  if (!hasValidCor) {
    outJac = jl * invW;
    return lbsPos * invW;
  }

  lbsCor *= invW;
  float c = cos(thetaBar);
  float s = sin(thetaBar);
  vec4 jb = vec4(
    c * pxxBar - s * pxyBar,
    c * pxyBar - s * pyyBar,
    s * pxxBar + c * pxyBar,
    s * pxyBar + c * pyyBar
  );
  vec2 d = restPx - corPx;
  outJac = jb;
  return lbsCor + vec2(jb.x * d.x + jb.y * d.y, jb.z * d.x + jb.w * d.y);
}

// Strict Painter's Order: arm_r (3) < leg_r (5) < torso (1) < leg_l (4) < head (0) < arm_l (2)
float getRegionZLayerOffset(uint regId) {
  float rank = 2.0;
  if (regId == 3u) rank = 0.0;
  else if (regId == 5u) rank = 1.0;
  else if (regId == 1u) rank = 2.0;
  else if (regId == 4u) rank = 3.0;
  else if (regId == 0u) rank = 4.0;
  else if (regId == 2u) rank = 5.0;
  return rank * ${L2_BAS_RELIEF_REGION_Z_STEP.toFixed(4)};
}

float getFaceSubLayerZOffset(uint role) {
  if (role == 3u) return 0.000;
  if (role == 0u) return 0.005;
  if (role == 1u || role == 2u) return 0.010;
  if (role == 6u) return 0.015;
  if (role == 7u) return 0.020;
  if (role == 4u) return 0.025;
  return 0.000;
}

void main() {
  float drawW = max(1.0, u_bounds.z);
  float drawH = max(1.0, u_bounds.w);
  float drawAspect = drawW / drawH;
  float invAspect = 1.0 / max(drawAspect, 1e-6);

  uint headVertIdPlus1 = a_faceMeta.x;
  uint role = min(a_faceMeta.y, 7u);
  uint regId = a_regionAndFlags.x;
  bool isRigidMechanical = (u_faceMetaInt.w & ${FACE_ARCHETYPE_FLAG_IS_RIGID_MECHANICAL}u) != 0u;

  // role == 5u (BACK_SHELL_HEAD) carries 0 vertices in Layer-Isolated Bas-Relief mode
  if (role == ${L2_BACK_SHELL_HEAD_ROLE}u) {
    v_uv = a_restUV;
    v_shade = 1.0;
    v_jacobian = vec4(1.0, 0.0, 0.0, 1.0);
    v_faceRole = role;
    v_regionId = regId;
    v_smoothNormal = vec3(0.0, 0.0, 1.0);
    v_reliefMeta = a_reliefMeta;
    v_worldPos = vec3(0.0);
    v_velPx = vec2(0.0);
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec2 faceUV = a_restUV;
  vec2 morphDeltaUV = vec2(0.0);
  vec4 jf = vec4(1.0, 0.0, 0.0, 1.0);

  if (headVertIdPlus1 > 0u && role != 4u && u_hasFaceMorphTex > 0.5 && u_faceMetaInt.x > 0u) {
    int headVid = int(headVertIdPlus1 - 1u);
    int rowsPerCh = int(u_faceMetaInt.x);
    int baseTex = headVid * 2;
    int col0 = baseTex & 2047;
    int col1 = (baseTex + 1) & 2047;
    int rowSub = baseTex >> 11;
    ivec2 mTexSz = textureSize(u_faceMorphTex, 0);

    vec2 accDelta = vec2(0.0);
    vec4 accJac = vec4(0.0);

    for (int g = 0; g < 8; g++) {
      vec4 w4 = u_morphWeightsPacked[g];
      for (int c = 0; c < 4; c++) {
        int m = g * 4 + c;
        if (role == 6u && m >= 15 && m <= 18) continue;
        if (role == 7u && !((m >= 21 && m <= 26) || m == 30 || m == 31)) continue;
        float am = (c == 0) ? w4.x : (c == 1) ? w4.y : (c == 2) ? w4.z : w4.w;
        if (am <= 1e-6) continue;

        int row = m * rowsPerCh + rowSub;
        ivec2 tc0 = clamp(ivec2(col0, row), ivec2(0), max(ivec2(0), mTexSz - ivec2(1)));
        ivec2 tc1 = clamp(ivec2(col1, row), ivec2(0), max(ivec2(0), mTexSz - ivec2(1)));
        vec4 t0 = texelFetch(u_faceMorphTex, tc0, 0);
        vec4 t1 = texelFetch(u_faceMorphTex, tc1, 0);

        accDelta += am * t0.xy;
        accJac += am * vec4(t0.z, t0.w, t1.x, t1.y);
      }
    }

    float pxD00 = accJac.x;
    float pxD01 = drawAspect * accJac.y;
    float pxD10 = invAspect * accJac.z;
    float pxD11 = accJac.w;
    float tr = pxD00 + pxD11;
    float detD = pxD00 * pxD11 - pxD01 * pxD10;
    float det1 = 1.0 + tr + detD;
    float dMin = 0.15;
    float morphDampScale = 1.0;

    if (det1 < dMin) {
      float a = detD;
      float b = tr;
      float cc = 1.0 - (dMin + 1e-6);
      float sClamp = 0.0;
      if (abs(a) <= 1e-9) {
        sClamp = (b < -1e-9) ? (-cc / b) : 0.0;
      } else {
        float disc = max(0.0, b * b - 4.0 * a * cc);
        float sq = sqrt(disc);
        sClamp = (b <= 0.0) ? ((2.0 * cc) / (-b + sq)) : ((-b - sq) / (2.0 * a));
      }
      morphDampScale = clamp(sClamp, 0.0, 1.0);
    }

    morphDeltaUV = accDelta * morphDampScale;
    faceUV += morphDeltaUV;
    jf = vec4(
      1.0 + pxD00 * morphDampScale,
      pxD01 * morphDampScale,
      pxD10 * morphDampScale,
      1.0 + pxD11 * morphDampScale
    );
  }

  vec4 jc = vec4(1.0, 0.0, 0.0, 1.0);
  if (role != 4u && !isRigidMechanical) {
    float collarU = u_cranialSquash.x;
    float collarV = u_cranialSquash.y;
    float sxHead = u_cranialSquash.z;
    float syHead = u_cranialSquash.w;
    if (abs(sxHead - 1.0) > 1e-6 || abs(syHead - 1.0) > 1e-6) {
      float headCenterV = u_cranialMeta.x;
      float headRadiusV = u_cranialMeta.y;
      float spanV = max(1e-4, 0.18 * (collarV - (headCenterV - headRadiusV)));
      float rawH = (collarV - faceUV.y) / spanV;
      if (rawH > 0.0) {
        float h = min(1.0, rawH);
        float mSkull = h * h * (3.0 - 2.0 * h);
        float sx = 1.0 + mSkull * (sxHead - 1.0);
        float sy = 1.0 + mSkull * (syHead - 1.0);
        float duCollar = faceUV.x - collarU;
        float dvCollar = faceUV.y - collarV;
        faceUV.x = collarU + sx * duCollar;
        faceUV.y = collarV + sy * dvCollar;
        jc.x = sx;
        if (rawH < 1.0) {
          float dmDv = (6.0 * h * (1.0 - h)) / -spanV;
          jc.y = drawAspect * (sxHead - 1.0) * dmDv * duCollar;
          jc.w = sy + (syHead - 1.0) * dmDv * dvCollar;
        } else {
          jc.w = sy;
        }
      }
    }
  }

  vec4 jw = vec4(1.0, 0.0, 0.0, 1.0);
  float psi = u_headTurnState.x;
  if (abs(psi) > 1e-4) {
    float cU = u_headTurnState.y;
    float cV = u_headTurnState.z;
    float rU = max(1e-4, u_headTurnState.w);
    float rV = max(1e-4, u_cranialMeta.z);
    float zScale = u_cranialMeta.w;
    float nrmX = (faceUV.x - cU) / rU;
    float nrmY = (faceUV.y - cV) / rV;
    float r2 = nrmX * nrmX + nrmY * nrmY;
    float cosPsi = cos(psi);
    float sinPsi = sin(psi);
    float zDome = 0.0;
    float dzdx = 0.0;
    if (r2 < 1.0) {
      float sq = sqrt(1.0 - r2);
      zDome = zScale * sq;
      dzdx = (-zScale * nrmX) / max(0.1, sq);
    }
    faceUV.x = cU + rU * (nrmX * cosPsi + zDome * sinPsi);
    jw.x = max(0.15, cosPsi + dzdx * sinPsi);
  }

  vec2 restPx = faceUV * vec2(drawW, drawH);
  bool validCor = a_corUV.x >= -0.5;
  vec2 corPx = validCor ? (a_corUV * vec2(drawW, drawH)) : vec2(0.0);

  vec4 jb;
  float avgTheta = 0.0;
  vec2 scaleBar = vec2(1.0);
  float pairBendRad = 0.0;
  vec2 localPos = evalPolarShearCoR(restPx, corPx, validCor, false, jb, avgTheta, scaleBar, pairBendRad);

  uint shFlag = a_regionAndFlags.y;
  if (!validCor && (shFlag == 1u || shFlag == 2u)) {
    uint armBi = (shFlag == 1u) ? 3u : 5u;
    float armAbsRot = abs(fetchBoneSlot(u_boneRowBase, armBi, 2, false, u_boneTexStride).w);
    if (armAbsRot > 0.72) {
      float tHigh = min(1.0, (armAbsRot - 0.72) / 0.65);
      float dqsMix = tHigh * tHigh * (3.0 - 2.0 * tHigh) * 0.62;
      vec2 shUV = (shFlag == 1u) ? u_shoulderPivots.xy : u_shoulderPivots.zw;
      vec4 shJac;
      float shAvgT;
      vec2 shScale;
      float shBend;
      vec2 shPos = evalPolarShearCoR(restPx, shUV * vec2(drawW, drawH), true, false, shJac, shAvgT, shScale, shBend);
      localPos = mix(localPos, shPos, dqsMix);
      jb = mix(jb, shJac, dqsMix);
    }
  }

  float rEdtIso = a_psdData.x;
  float signedBell = a_psdData.y;
  if (rEdtIso > 0.0 && abs(signedBell) > 1e-6 && pairBendRad > 0.35) {
    float tBend = min(1.0, (pairBendRad - 0.35) / 1.45);
    float bulgeScalar = tBend * tBend * (3.0 - 2.0 * tBend);
    float rEdtPx = rEdtIso * max(drawW, drawH);
    float ampPx = min(0.48 * rEdtPx, bulgeScalar * rEdtPx / clamp(scaleBar.y, 0.55, 1.45));
    float cosAvg = cos(avgTheta);
    float sinAvg = sin(avgTheta);
    vec2 nPerpCurr = vec2(
      a_psdData.z * cosAvg - a_psdData.w * sinAvg,
      a_psdData.z * sinAvg + a_psdData.w * cosAvg
    );
    localPos += nPerpCurr * (signedBell * ampPx);
  }

  vec2 worldPos2 = u_bounds.xy + localPos + a_untangleDelta * u_hasUntangle;
  if (u_hasMirror > 0.5) {
    worldPos2.x = 2.0 * u_mirrorAxisX - worldPos2.x;
  }

  // Previous-pose velocity for RT_Vel smear (FR-06)
  vec2 velPx = vec2(0.0);
  if (u_smearEnv > 0.001) {
    vec4 pJb;
    float pAvgT;
    vec2 pScale;
    float pBend;
    vec2 prevLocalPos = evalPolarShearCoR(restPx, corPx, validCor, true, pJb, pAvgT, pScale, pBend);
    vec2 prevWorldPos2 = u_bounds.xy + prevLocalPos + a_untangleDelta * u_hasUntangle;
    if (u_hasMirror > 0.5) {
      prevWorldPos2.x = 2.0 * u_mirrorAxisX - prevWorldPos2.x;
    }
    velPx = (worldPos2 - prevWorldPos2) * u_fboScale * u_smearEnv;
  }

  // Layer-Isolated 2.5D Bas-Relief Z (0.02..0.05 a_reliefZ + fixed Painter's Order zLayer)
  float reliefDelta = isRigidMechanical
    ? ${L2_BAS_RELIEF_DELTA_MIN.toFixed(3)}
    : (${L2_BAS_RELIEF_DELTA_MIN.toFixed(3)} + clamp(a_reliefMeta.x, 0.0, 1.0) * ${(L2_BAS_RELIEF_DELTA_MAX - L2_BAS_RELIEF_DELTA_MIN).toFixed(3)});
  float basReliefZ = getRegionZLayerOffset(regId) + reliefDelta + getFaceSubLayerZOffset(role);

  uint shadeByte = (u_useMirroredShade > 0.5) ? a_regionAndFlags.w : a_regionAndFlags.z;
  v_shade = (u_isReflection > 0.5) ? 1.0 : (0.72 + (float(shadeByte) / 255.0) * 0.40);
  v_uv = (role == 3u) ? (a_restUV + morphDeltaUV) : a_restUV;
  v_jacobian = mulRowJac2x2(jb, mulRowJac2x2(jw, mulRowJac2x2(jc, jf)));
  v_faceRole = role;
  v_regionId = regId;
  v_smoothNormal = isRigidMechanical ? vec3(0.0, 0.0, 1.0) : a_smoothNormal;
  v_reliefMeta = a_reliefMeta;
  v_worldPos = vec3(worldPos2, basReliefZ);
  v_velPx = velPx;

  if (u_cameraParams.w > 0.5) {
    gl_Position = u_viewProj * u_model * vec4(worldPos2, basReliefZ, 1.0);
  } else {
    vec2 localScreen = (worldPos2 - u_origin) * u_fboScale;
    float ndcX = (localScreen.x / u_fboView.x) * 2.0 - 1.0;
    float ndcY = 1.0 - (localScreen.y / u_fboView.y) * 2.0;
    float ndcZ = clamp(0.8 - basReliefZ, -0.95, 0.95);
    gl_Position = vec4(ndcX, ndcY, ndcZ, 1.0);
  }
}
`;

export const VERT_L2_QUAD_ES300_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_quad;
out vec2 v_quadUv;

void main() {
  v_quadUv = a_quad * 0.5 + 0.5;
  gl_Position = vec4(a_quad, 0.0, 1.0);
}
`;

/**
 * Pass 1a Z-Prepass Fragment Shader:
 * - Enforces `alpha >= 0.5` cutout for normal opaque characters.
 * - Bypasses `alpha >= 0.5` cutout when `isTransparentLineart` (`FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART`)
 *   is set, falling back to `3.5 / 255.0` coverage (`depthMask(false)` + Painter's Order on host)
 *   so `1px` anti-aliased strokes (`alpha = 0.25`) survive 100%.
 */
export const FRAG_L2_ZPREPASS_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

layout(std140) uniform FacialFrameBlock {
  vec4  u_morphWeightsPacked[8];
  vec4  u_gazeShiftUV;
  vec4  u_eyeBoxL;
  vec4  u_eyeBoxR;
  vec4  u_mouthBox;
  vec4  u_eyeIrisAtlasRect[4];
  vec4  u_eyeScleraAtlasRect[4];
  vec4  u_mouthCavAtlasRect;
  vec4  u_cranialSquash;
  vec4  u_headTurnState;
  vec4  u_cranialMeta;
  vec4  u_backHeadFillColor;
  vec4  u_visorBox;
  vec4  u_faceFxParams[2];
  uvec4 u_faceMetaInt;
  vec4  u_facialReserved[3];
};

uniform sampler2D u_tex; // UNIT 0

in vec2 v_uv;
flat in uint v_faceRole;

out vec4 fragDepthDummy;

void main() {
  if (v_faceRole == ${L2_BACK_SHELL_HEAD_ROLE}u) {
    discard;
  }
  bool isTransparentLineart = (u_faceMetaInt.w & ${FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART}u) != 0u;
  float alpha = texture(u_tex, v_uv).a;
  float cutoff = isTransparentLineart ? ${(3.5 / 255.0).toFixed(7)} : 0.5;
  if (alpha < cutoff) {
    discard;
  }
  fragDepthDummy = vec4(0.0, 0.0, 0.0, alpha);
}
`;

export const FRAG_L2_ACTOR_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

${GLSL_L2_SHARED_UBOS}
${GLSL_PRACTICAL_LIGHTS_BLOCK}

uniform sampler2D u_tex;          // UNIT 0
uniform sampler2D u_normalTex;    // UNIT 1
uniform sampler2D u_texHeight;    // UNIT 2
uniform sampler2D u_horizonTexA;  // UNIT 3
uniform sampler2D u_horizonTexB;  // UNIT 4
uniform sampler2D u_brushTex;     // UNIT 6 (TAM / halftone grain)
uniform sampler2D u_faceAuxAtlas; // UNIT 8

uniform float u_hasFaceAuxAtlas;
uniform float u_klausActive;
uniform float u_hasMirror;
uniform vec3  u_rimColor;
uniform vec4  u_shadowTint;
uniform vec3  u_camWorldPos;
uniform vec2  u_actorOriginPx;
uniform float u_halftonePitchPx;
uniform float u_halftoneStrength;
uniform float u_specularGain;
uniform float u_hasHeightMap;
uniform vec4  u_faceSphereRect;   // optional [cx, cy, rx, ry], fallback to FacialFrameBlock

in vec2 v_uv;
in float v_shade;
in vec4 v_jacobian;
flat in uint v_faceRole;
flat in uint v_regionId;
in vec3 v_smoothNormal;
in vec4 v_reliefMeta;
in vec3 v_worldPos;
in vec2 v_velPx;

layout(location = 0) out vec4 fragColor; // FBO_FG_Color
layout(location = 1) out vec4 outMeta;   // FBO_FG_Meta (Nx, Ny, H, regionId/255)
layout(location = 2) out vec4 outVel;    // RT_Vel (companded V_max = 160 px)

float visorSDF(vec2 uv, vec4 visorBox, float cornerR) {
  vec2 halfExt = max(vec2(1e-4), visorBox.zw);
  float r = clamp(cornerR, 0.0, min(halfExt.x, halfExt.y));
  vec2 q = abs(uv - visorBox.xy) - (halfExt - vec2(r));
  return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
  uint archFlags = u_faceMetaInt.w;
  bool isRigidMechanical    = (archFlags & ${FACE_ARCHETYPE_FLAG_IS_RIGID_MECHANICAL}u) != 0u;
  bool isTransparentLineart = (archFlags & ${FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART}u) != 0u;
  bool isSunglasses         = (archFlags & ${FACE_ARCHETYPE_FLAG_IS_SUNGLASSES}u) != 0u;
  bool isLedVisor           = (archFlags & ${FACE_ARCHETYPE_FLAG_IS_LED_VISOR}u) != 0u;
  bool hasScleraTiles       = (archFlags & 128u) != 0u;

  if (v_faceRole == ${L2_BACK_SHELL_HEAD_ROLE}u) {
    discard;
  }

  // OTS / ECU Mip-Bias Ink Guard (-0.65 when zoom >= 2.25)
  float mipBias = (u_cameraParams.y >= ${L2_OTS_ECU_ZOOM_THRESHOLD.toFixed(2)})
    ? ${L2_OTS_ECU_MIP_BIAS.toFixed(2)}
    : 0.0;
  vec4 c = texture(u_tex, v_uv, mipBias);

  if ((v_faceRole == 1u || v_faceRole == 2u) && u_hasFaceAuxAtlas > 0.5 && !isSunglasses) {
    vec4 eyeBox = (v_faceRole == 1u) ? u_eyeBoxL : u_eyeBoxR;
    if (eyeBox.z > 1e-4 && eyeBox.w > 1e-4) {
      vec2 localEyeUV = (v_uv - eyeBox.xy) * eyeBox.zw + 0.5;
      if (all(greaterThanEqual(localEyeUV, vec2(0.0))) && all(lessThanEqual(localEyeUV, vec2(1.0)))) {
        vec4 sclRect = (v_faceRole == 1u) ? u_eyeScleraAtlasRect[0] : u_eyeScleraAtlasRect[1];
        vec4 irisRect = (v_faceRole == 1u) ? u_eyeIrisAtlasRect[0] : u_eyeIrisAtlasRect[1];

        vec4 sclCol = vec4(0.0);
        if (!isTransparentLineart && hasScleraTiles && sclRect.z > 0.0 && sclRect.w > 0.0) {
          vec2 sclUV = sclRect.xy + clamp(localEyeUV, 0.0, 1.0) * sclRect.zw;
          sclCol = texture(u_faceAuxAtlas, sclUV);
        }

        vec2 shiftedUV = v_uv - u_gazeShiftUV.xy;
        vec2 localIris = ((shiftedUV - eyeBox.xy) * eyeBox.zw) / max(vec2(0.25), u_gazeShiftUV.zw) + 0.5;
        vec4 irisCol = vec4(0.0);
        if (
          irisRect.z > 0.0 &&
          irisRect.w > 0.0 &&
          all(greaterThanEqual(localIris, vec2(0.0))) &&
          all(lessThanEqual(localIris, vec2(1.0)))
        ) {
          vec2 irisUV = irisRect.xy + localIris * irisRect.zw;
          irisCol = texture(u_faceAuxAtlas, irisUV);
        }

        vec4 eyeComposite = irisCol + sclCol * (1.0 - irisCol.a);
        float blink = clamp((v_faceRole == 1u) ? u_faceFxParams[0].x : u_faceFxParams[0].y, 0.0, 1.0);
        float yMeet = ${LID_MEET_Y_80_20.toFixed(2)};
        float ey = (v_uv.y - eyeBox.y) * eyeBox.w * 2.0;
        float upperLidY = mix(-1.05, yMeet, blink);
        float lowerLidY = mix(1.05, yMeet, blink);

        if (blink > 0.01 && (ey < upperLidY || ey > lowerLidY)) {
          float seamDist = min(abs(ey - upperLidY), abs(ey - lowerLidY));
          if (isTransparentLineart) {
            eyeComposite = (seamDist < 0.14) ? vec4(0.07, 0.06, 0.06, 1.0) : vec4(0.0);
          } else {
            vec4 lidSkin = (u_backHeadFillColor.a > 0.05)
              ? vec4(u_backHeadFillColor.rgb * u_backHeadFillColor.a, u_backHeadFillColor.a)
              : c;
            if (seamDist < 0.10) {
              lidSkin = vec4(lidSkin.rgb * 0.35, lidSkin.a);
            }
            eyeComposite = lidSkin;
          }
        }
        c = eyeComposite;
      }
    }
  } else if (v_faceRole == 3u) {
    uint mouthMode = u_faceMetaInt.z;
    if (mouthMode == 2u) {
      discard;
    }
    if (u_hasFaceAuxAtlas > 0.5 && u_mouthCavAtlasRect.z > 0.0 && u_mouthCavAtlasRect.w > 0.0 && u_mouthBox.z > 1e-4 && u_mouthBox.w > 1e-4) {
      vec2 localMouthUV = (v_uv - u_mouthBox.xy) * u_mouthBox.zw + 0.5;
      vec2 mUV = u_mouthCavAtlasRect.xy + clamp(localMouthUV, 0.0, 1.0) * u_mouthCavAtlasRect.zw;
      c = texture(u_faceAuxAtlas, mUV);
    }
  }

  // Coverage threshold (3.5/255 preserves 1px transparent_lineart strokes at alpha=0.25)
  if (c.a < ${(3.5 / 255.0).toFixed(7)}) discard;

  if (isRigidMechanical && isLedVisor && u_visorBox.z > 1e-4 && u_visorBox.w > 1e-4) {
    float cornerR = u_faceFxParams[1].y;
    float dVisor = visorSDF(v_uv, u_visorBox, cornerR);
    if (dVisor <= 0.0) {
      vec2 nv = (v_uv - u_visorBox.xy) / max(vec2(1e-4), u_visorBox.zw);
      float blink = clamp((nv.x < 0.0) ? u_faceFxParams[0].x : u_faceFxParams[0].y, 0.0, 1.0);
      float eqEnergy = clamp(u_faceFxParams[0].w, 0.0, 1.0);
      if (nv.y < 0.25 && blink > 0.02) {
        float openHalf = max(0.06, (1.0 - blink) * 0.42);
        if (abs(nv.y + 0.22) > openHalf) {
          float atten = 0.22;
          c.rgb = c.rgb * atten + vec3(18.0 / 255.0, 22.0 / 255.0, 32.0 / 255.0) * ((1.0 - atten) * c.a);
        }
      } else if (nv.y >= 0.25 && eqEnergy > 0.02) {
        float phaseRaw = fract((nv.x + 0.7) * 3.5);
        if (abs(phaseRaw - 0.5) < 0.28 && abs(nv.y - 0.55) < eqEnergy * 0.35) {
          c.rgb = min(vec3(c.a), c.rgb * (1.0 + eqEnergy * 0.45));
        }
      }
    }
  }

  // Transform surface normal via Jacobian cofactor + smooth bas-relief normal blend
  vec3 rawN = isRigidMechanical
    ? vec3(0.0, 0.0, 1.0)
    : (texture(u_normalTex, v_uv).rgb * 2.0 - 1.0);
  float j00 = v_jacobian.x;
  float j01 = v_jacobian.y;
  float j10 = v_jacobian.z;
  float j11 = v_jacobian.w;
  float det = j00 * j11 - j01 * j10;
  float sgn = det < 0.0 ? -1.0 : 1.0;
  float rx = sgn * (j11 * rawN.x - j10 * rawN.y);
  float ry = sgn * (-j01 * rawN.x + j00 * rawN.y);
  float absDet = abs(det);
  float scaleAvg = max(0.25, sqrt(absDet > 1e-8 ? absDet : 1.0));
  float rz = rawN.z * scaleAvg;
  float nLenSq = rx * rx + ry * ry + rz * rz;
  vec3 nSurface = nLenSq > 1e-6 ? (vec3(rx, ry, rz) * inversesqrt(nLenSq)) : vec3(0.0, 0.0, 1.0);
  if (!isRigidMechanical && dot(v_smoothNormal, v_smoothNormal) > 0.1) {
    nSurface = normalize(mix(nSurface, normalize(v_smoothNormal), 0.35));
  }
  if (u_hasMirror > 0.5) {
    nSurface.x = -nSurface.x;
  }

  // Sphere Face Normal Projection inside faceEllipseMask (n_z >= 0.35 guaranteed)
  vec3 nFinal = nSurface;
  float alphaFace = clamp(v_reliefMeta.y, 0.0, 1.0);
  if (!isRigidMechanical && alphaFace > 0.01) {
    vec2 cranialCenter = (u_faceSphereRect.z > 1e-4 && u_faceSphereRect.w > 1e-4)
      ? u_faceSphereRect.xy
      : vec2(u_headTurnState.y, u_cranialMeta.x);
    vec2 cranialRadius = (u_faceSphereRect.z > 1e-4 && u_faceSphereRect.w > 1e-4)
      ? u_faceSphereRect.zw
      : max(vec2(1e-4), vec2(u_headTurnState.w, max(u_cranialMeta.y, u_cranialMeta.z)));
    vec2 fNorm = clamp((v_uv - cranialCenter) / cranialRadius, -1.0, 1.0);
    float fLen2 = dot(fNorm, fNorm);
    if (fLen2 > 1.0) {
      fNorm *= inversesqrt(fLen2);
    }
    float zSphere = sqrt(max(0.0, 1.0 - dot(fNorm, fNorm)));
    vec3 nProxy;
    if (zSphere < ${L2_FACE_NORMAL_MIN_NZ.toFixed(2)}) {
      float maxHoriz = sqrt(1.0 - ${L2_FACE_NORMAL_MIN_NZ.toFixed(2)} * ${L2_FACE_NORMAL_MIN_NZ.toFixed(2)});
      float hLen = length(fNorm);
      vec2 hDir = hLen > 1e-6 ? (fNorm / hLen) : vec2(0.0);
      nProxy = vec3(hDir * maxHoriz, ${L2_FACE_NORMAL_MIN_NZ.toFixed(2)});
    } else {
      nProxy = vec3(fNorm.x, fNorm.y, zSphere);
    }
    nFinal = normalize(mix(nSurface, nProxy, alphaFace));
  }

  float sh = clamp(v_shade, 0.72, 1.12);
  vec3 baseRgb = clamp((c.rgb / max(1e-4, c.a)) * sh, 0.0, 1.0);
  vec3 rgb = baseRgb;

  if (u_klausActive > 0.5 && !isTransparentLineart) {
    float lLenSq = dot(u_lightDir.xyz, u_lightDir.xyz);
    vec3 lightDir = lLenSq > 1e-6 ? (u_lightDir.xyz * inversesqrt(lLenSq)) : vec3(0.0, 0.0, 1.0);
    float ndl = dot(nFinal, lightDir);

    // Crisp Spider-Verse cel terminator + Camera-Compensated Halftone in shadow band
    float celTerm = smoothstep(0.14, 0.24, ndl);
    float coreBand = 1.0 - celTerm;
    if (coreBand > 0.01 && u_halftoneStrength > 0.001) {
      float zoomComp = clamp(sqrt(max(0.25, u_cameraParams.y)), ${L2_HALFTONE_ZOOM_COMP_MIN.toFixed(2)}, ${L2_HALFTONE_ZOOM_COMP_MAX.toFixed(2)});
      vec2 p_ht = (gl_FragCoord.xy - u_actorOriginPx) / zoomComp;
      float pitch = max(${L2_HALFTONE_MIN_PITCH_PX.toFixed(1)}, u_halftonePitchPx);
      // 45-deg rotated Ben-Day lattice with full shadow corner coverage
      vec2 rotHt = vec2(0.70710678 * (p_ht.x + p_ht.y), 0.70710678 * (p_ht.y - p_ht.x));
      vec2 cell = fract(rotHt / pitch) - 0.5;
      float rDot = clamp(coreBand * 0.62, 0.0, 0.58);
      float dotMask = 1.0 - smoothstep(rDot - 0.10, rDot + 0.06, length(cell));
      float tamHatch = texture(u_brushTex, p_ht / ${GRAIN_TILE_SIZE.toFixed(1)}).r;
      float htShade = clamp(mix(dotMask, tamHatch, 0.22) * coreBand * u_halftoneStrength * u_shadowTint.a, 0.0, 1.0);
      rgb = mix(rgb, u_shadowTint.rgb, htShade);
    } else if (ndl < 0.22) {
      float t = clamp((0.22 - ndl) * 2.1, 0.0, 1.0) * u_shadowTint.a;
      rgb = mix(rgb, u_shadowTint.rgb, t);
    }

    // Quantized b4 PracticalLightsBlock cel practicals (<= 3 practicals + 1 key = <= 4 lights/px)
    int pCount = min(${L2_MAX_PRACTICAL_LIGHTS_PER_PIXEL}, int(u_lightMeta.x + 0.5));
    for (int i = 0; i < ${L2_MAX_PRACTICAL_LIGHTS_PER_PIXEL}; i++) {
      if (i >= pCount) break;
      vec3 toLight = u_lights[i].posRadius.xyz - v_worldPos;
      float rad = max(1e-3, u_lights[i].posRadius.w);
      float dist2 = dot(toLight, toLight);
      float att = clamp(1.0 - dist2 / (rad * rad), 0.0, 1.0);
      att *= att;
      vec3 lp = dist2 > 1e-6 ? (toLight * inversesqrt(dist2)) : vec3(0.0, 0.0, 1.0);
      float ndl_p = max(0.0, dot(nFinal, lp));
      float q_p = smoothstep(${L2_PRACTICAL_CEL_STEP_LO.toFixed(2)}, ${L2_PRACTICAL_CEL_STEP_HI.toFixed(2)}, ndl_p);
      rgb += baseRgb * u_lights[i].colorIntensity.rgb * (u_lights[i].colorIntensity.w * att * q_p);
    }

    // Analytic Anjyo tangent (v_jacobian) & true perspective view V = normalize(u_camWorldPos - v_worldPos)
    if (!isRigidMechanical && u_specularGain > 0.001) {
      vec2 t2 = vec2(v_jacobian.x, v_jacobian.z);
      float tLen = length(t2);
      vec3 anjyoT = vec3(tLen > 1e-5 ? (t2 / tLen) : vec2(1.0, 0.0), 0.0);
      vec3 anjyoB = normalize(cross(nFinal, anjyoT));
      vec3 V = normalize(u_camWorldPos - v_worldPos);
      vec3 H = normalize(lightDir + V);
      float th = dot(anjyoT, H);
      float bh = dot(anjyoB, H);
      float anjyoSpec = smoothstep(0.68, 0.82, max(0.0, dot(nFinal, H)) * (1.0 - 0.35 * th * th) + 0.25 * max(0.0, 1.0 - bh * bh));
      rgb = clamp(rgb + u_keyColorAndBias.rgb * (anjyoSpec * u_specularGain * celTerm), 0.0, 1.0);
    }

    float edge = 1.0 - max(0.0, nFinal.z);
    float litEdge = max(0.0, nFinal.x * lightDir.x + nFinal.y * lightDir.y + 0.25);
    float rim = edge * edge * litEdge;
    if (rim > ${RENDER_PARITY_SPEC.KLAUS_SPEC.RIM_THRESHOLD.toFixed(2)}) {
      rgb = clamp(rgb + u_rimColor * rim, 0.0, 1.0);
    }
  }

  rgb = clamp(rgb, 0.0, 1.0);
  fragColor = vec4(rgb * c.a, c.a);

  float reliefH = u_hasHeightMap > 0.5
    ? texture(u_texHeight, v_uv).r
    : clamp(v_reliefMeta.x, 0.0, 1.0);
  outMeta = vec4(
    nFinal.x * 0.5 + 0.5,
    nFinal.y * 0.5 + 0.5,
    reliefH,
    float(v_regionId & 255u) / 255.0
  );

  float vmax = ${SMEAR_SPEC.MAX_VEL_PX.toFixed(1)};
  float vx = v_velPx.x;
  float vy = v_velPx.y;
  float cx = 0.5 + 0.5 * sign(vx) * sqrt(min(1.0, abs(vx) / vmax));
  float cy = 0.5 + 0.5 * sign(vy) * sqrt(min(1.0, abs(vy) / vmax));
  float vmag = clamp(length(v_velPx) / vmax, 0.0, 1.0);
  outVel = vec4(cx, cy, vmag, c.a);
}
`;

/**
 * Pass 1e Alpha-Gradient + Region-ID Outline Fusion (`FRAG_L2_OUTLINE_FUSION_ES300_SRC`):
 * - Exterior silhouette via continuous Alpha-Gradient Sobel (`||∇alpha||`)
 * - Interior limb overlaps via Region-ID discontinuity (`reg != reg_nbr`), ignoring `rawCrease` inside faces
 * - Artist-ink suppression (`0` double-inking)
 * - OTS/ECU Mip-Bias Ink Guard (`u_cameraParams.y >= 2.25` -> `-0.65` LOD bias)
 */
export const FRAG_L2_OUTLINE_FUSION_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

layout(std140) uniform SceneOpticsBlock {
  mat4 u_viewProj;
  mat4 u_model;
  mat4 u_groundHomographyInv;
  vec4 u_cameraParams;
  vec4 u_dofParams;
  vec4 u_lightDir;
  vec4 u_bounds;
  vec4 u_actorScaleMeta;
  vec4 u_keyColorAndBias;
};

uniform sampler2D u_resolveColorTex; // UNIT 0: resolved premul FG color + alpha
uniform sampler2D u_fgMetaTex;       // UNIT 1: (Nx, Ny, H, regionId/255)
uniform sampler2D u_tex;             // UNIT 2: optional source color for OTS/ECU mip-bias guard

uniform vec4  u_outlineColor;        // premul or straight RGB + max opacity in .a
uniform float u_styleLineWeightPx;   // StyleDNA.lineWeightPx
uniform float u_outlineWidthPx;      // synthetic outline width in px
uniform float u_hasSourceTex;

in vec2 v_quadUv;
out vec4 fragColor;

float fetchRegionId(vec2 uv) {
  return floor(texture(u_fgMetaTex, uv).a * 255.0 + 0.5);
}

float lumaOfPremul(vec4 c) {
  if (c.a < 1e-4) return 1.0;
  vec3 straight = c.rgb / c.a;
  return dot(straight, vec3(0.299, 0.587, 0.114));
}

void main() {
  vec4 center = texture(u_resolveColorTex, v_quadUv);
  ivec2 texSz = max(ivec2(1), textureSize(u_resolveColorTex, 0));
  vec2 px = vec2(max(1.0, u_outlineWidthPx)) / vec2(texSz);

  // 3x3 Alpha-Gradient Sobel (||nabla alpha||)
  float aTL = texture(u_resolveColorTex, v_quadUv + vec2(-px.x, -px.y)).a;
  float aT  = texture(u_resolveColorTex, v_quadUv + vec2(  0.0, -px.y)).a;
  float aTR = texture(u_resolveColorTex, v_quadUv + vec2( px.x, -px.y)).a;
  float aL  = texture(u_resolveColorTex, v_quadUv + vec2(-px.x,   0.0)).a;
  float aR  = texture(u_resolveColorTex, v_quadUv + vec2( px.x,   0.0)).a;
  float aBL = texture(u_resolveColorTex, v_quadUv + vec2(-px.x,  px.y)).a;
  float aB  = texture(u_resolveColorTex, v_quadUv + vec2(  0.0,  px.y)).a;
  float aBR = texture(u_resolveColorTex, v_quadUv + vec2( px.x,  px.y)).a;

  float gx = (aTR + 2.0 * aR + aBR) - (aTL + 2.0 * aL + aBL);
  float gy = (aBL + 2.0 * aB + aBR) - (aTL + 2.0 * aT + aTR);
  float alphaSobelMag = length(vec2(gx, gy));
  float alphaEdge = smoothstep(0.14, 0.48, alphaSobelMag);

  // Region-ID discontinuity (interior limb overlap without rawCrease face noise)
  float regC = fetchRegionId(v_quadUv);
  float regL = fetchRegionId(v_quadUv + vec2(-px.x, 0.0));
  float regR = fetchRegionId(v_quadUv + vec2( px.x, 0.0));
  float regT = fetchRegionId(v_quadUv + vec2(0.0, -px.y));
  float regB = fetchRegionId(v_quadUv + vec2(0.0,  px.y));

  bool hasRegEdge = (aL > 0.05 && abs(regC - regL) > 0.5)
                 || (aR > 0.05 && abs(regC - regR) > 0.5)
                 || (aT > 0.05 && abs(regC - regT) > 0.5)
                 || (aB > 0.05 && abs(regC - regB) > 0.5);
  float regionEdge = (center.a > 0.05 && hasRegEdge) ? 0.92 : 0.0;

  float rawEdge = max(alphaEdge, regionEdge);

  // OTS / ECU Mip-Bias Ink Guard (-0.65 when zoom >= 2.25)
  float mipBias = (u_cameraParams.y >= ${L2_OTS_ECU_ZOOM_THRESHOLD.toFixed(2)})
    ? ${L2_OTS_ECU_MIP_BIAS.toFixed(2)}
    : 0.0;
  vec4 inkSample = (u_hasSourceTex > 0.5) ? texture(u_tex, v_quadUv, mipBias) : center;
  vec4 cL = texture(u_resolveColorTex, v_quadUv + vec2(-px.x, 0.0));
  vec4 cR = texture(u_resolveColorTex, v_quadUv + vec2( px.x, 0.0));
  vec4 cT = texture(u_resolveColorTex, v_quadUv + vec2(0.0, -px.y));
  vec4 cB = texture(u_resolveColorTex, v_quadUv + vec2(0.0,  px.y));

  float minLocalLuma = min(
    min(lumaOfPremul(center), lumaOfPremul(inkSample)),
    min(min(lumaOfPremul(cL), lumaOfPremul(cR)), min(lumaOfPremul(cT), lumaOfPremul(cB)))
  );

  // Artist-ink suppression (0 double-inking)
  float darkInkMask = smoothstep(0.42, 0.12, minLocalLuma);
  float weightFactor = clamp(max(0.5, u_styleLineWeightPx) / 1.5, 0.35, 1.0);
  float artistInkPresence = darkInkMask * weightFactor;
  float suppression = 1.0 - smoothstep(0.15, 0.65, artistInkPresence);

  float edgeFactor = clamp(rawEdge * suppression * u_outlineColor.a, 0.0, 1.0);
  if (mipBias < -0.1) {
    // Subtle OTS/ECU screen-space crispness on raster ink
    vec3 sharpRgb = clamp(center.rgb + (center.rgb - 0.25 * (cL.rgb + cR.rgb + cT.rgb + cB.rgb)) * 0.28, vec3(0.0), vec3(center.a));
    center.rgb = sharpRgb;
  }

  vec3 outRgb = mix(center.rgb, u_outlineColor.rgb * max(center.a, edgeFactor), edgeFactor);
  float outA = max(center.a, edgeFactor);
  fragColor = vec4(min(outRgb, vec3(outA)), outA);
}
`;

// ============================================================================
// WebGL2 Program Compilation, UBO Binding & Lifecycle Management
// ============================================================================

export interface Level2ActorUniformLocations {
  uOrigin: WebGLUniformLocation | null;
  uFboView: WebGLUniformLocation | null;
  uFboScale: WebGLUniformLocation | null;
  uHasMirror: WebGLUniformLocation | null;
  uMirrorAxisX: WebGLUniformLocation | null;
  uUseMirroredShade: WebGLUniformLocation | null;
  uIsReflection: WebGLUniformLocation | null;
  uHasUntangle: WebGLUniformLocation | null;
  uUseBoneTex: WebGLUniformLocation | null;
  uBoneTexStride: WebGLUniformLocation | null;
  uBoneRowBase: WebGLUniformLocation | null;
  uUseK8: WebGLUniformLocation | null;
  uHasFaceMorphTex: WebGLUniformLocation | null;
  uSmearEnv: WebGLUniformLocation | null;
  uShoulderPivots: WebGLUniformLocation | null;
  uHeadParallax: WebGLUniformLocation | null;
  uHatFollowPx: WebGLUniformLocation | null;
  uTex: WebGLUniformLocation | null;
  uNormalTex: WebGLUniformLocation | null;
  uTexHeight: WebGLUniformLocation | null;
  uHorizonTexA: WebGLUniformLocation | null;
  uHorizonTexB: WebGLUniformLocation | null;
  uFaceMorphTex: WebGLUniformLocation | null;
  uBrushTex: WebGLUniformLocation | null;
  uBoneTex: WebGLUniformLocation | null;
  uFaceAuxAtlas: WebGLUniformLocation | null;
  uHasFaceAuxAtlas: WebGLUniformLocation | null;
  uKlausActive: WebGLUniformLocation | null;
  uRimColor: WebGLUniformLocation | null;
  uShadowTint: WebGLUniformLocation | null;
  uCamWorldPos: WebGLUniformLocation | null;
  uActorOriginPx: WebGLUniformLocation | null;
  uHalftonePitchPx: WebGLUniformLocation | null;
  uHalftoneStrength: WebGLUniformLocation | null;
  uSpecularGain: WebGLUniformLocation | null;
  uHasHeightMap: WebGLUniformLocation | null;
  uFaceSphereRect: WebGLUniformLocation | null;
}

export interface Level2OutlineUniformLocations {
  uResolveColorTex: WebGLUniformLocation | null;
  uFgMetaTex: WebGLUniformLocation | null;
  uTex: WebGLUniformLocation | null;
  uOutlineColor: WebGLUniformLocation | null;
  uStyleLineWeightPx: WebGLUniformLocation | null;
  uOutlineWidthPx: WebGLUniformLocation | null;
  uHasSourceTex: WebGLUniformLocation | null;
}

export interface Level2StylizationPrograms {
  zPrepassProg: WebGLProgram;
  actorProg: WebGLProgram;
  outlineFusionProg: WebGLProgram;
  zPrepassTexLoc: WebGLUniformLocation | null;
  actorU: Level2ActorUniformLocations;
  outlineU: Level2OutlineUniformLocations;
}

export interface Level2StylizationResources {
  programs: Level2StylizationPrograms;
  quadVbo: WebGLBuffer;
  quadVao: WebGLVertexArrayObject;
  brushGrainTex: WebGLTexture;
  dummyHeightTex: WebGLTexture;
  dummyHorizonTex: WebGLTexture;
  disposed: boolean;
}

function compileL2Shader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string
): WebGLShader | null {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

export function bindLevel2UboBlocks(gl: WebGL2RenderingContext, prog: WebGLProgram): void {
  if (
    typeof gl.getUniformBlockIndex !== 'function' ||
    typeof gl.uniformBlockBinding !== 'function'
  ) {
    return;
  }
  const invalid = gl.INVALID_INDEX ?? 0xffffffff;
  const b0 = gl.getUniformBlockIndex(prog, 'BoneBlock');
  if (b0 !== invalid) gl.uniformBlockBinding(prog, b0, L2_BONE_UBO_BINDING);
  const b1 = gl.getUniformBlockIndex(prog, 'PrevBoneBlock');
  if (b1 !== invalid) gl.uniformBlockBinding(prog, b1, L2_PREV_BONE_UBO_BINDING);
  const b2 = gl.getUniformBlockIndex(prog, 'SceneOpticsBlock');
  if (b2 !== invalid) gl.uniformBlockBinding(prog, b2, L2_SCENE_OPTICS_UBO_BINDING);
  const b3 = gl.getUniformBlockIndex(prog, 'FacialFrameBlock');
  if (b3 !== invalid) gl.uniformBlockBinding(prog, b3, L2_FACIAL_FRAME_UBO_BINDING);
  const b4 = gl.getUniformBlockIndex(prog, 'PracticalLightsBlock');
  if (b4 !== invalid) gl.uniformBlockBinding(prog, b4, L2_PRACTICAL_LIGHTS_UBO_BINDING);
}

function linkL2Program(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string
): WebGLProgram | null {
  const vs = compileL2Shader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileL2Shader(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  bindLevel2UboBlocks(gl, prog);
  return prog;
}

export function compileLevel2StylizationPrograms(
  gl: WebGL2RenderingContext
): Level2StylizationPrograms | null {
  if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return null;

  const zPrepassProg = linkL2Program(gl, VERT_L2_BAS_RELIEF_ES300_SRC, FRAG_L2_ZPREPASS_ES300_SRC);
  const actorProg = linkL2Program(gl, VERT_L2_BAS_RELIEF_ES300_SRC, FRAG_L2_ACTOR_ES300_SRC);
  const outlineFusionProg = linkL2Program(
    gl,
    VERT_L2_QUAD_ES300_SRC,
    FRAG_L2_OUTLINE_FUSION_ES300_SRC
  );

  if (!zPrepassProg || !actorProg || !outlineFusionProg) {
    if (zPrepassProg) gl.deleteProgram(zPrepassProg);
    if (actorProg) gl.deleteProgram(actorProg);
    if (outlineFusionProg) gl.deleteProgram(outlineFusionProg);
    return null;
  }

  return {
    zPrepassProg,
    actorProg,
    outlineFusionProg,
    zPrepassTexLoc: gl.getUniformLocation(zPrepassProg, 'u_tex'),
    actorU: {
      uOrigin: gl.getUniformLocation(actorProg, 'u_origin'),
      uFboView: gl.getUniformLocation(actorProg, 'u_fboView'),
      uFboScale: gl.getUniformLocation(actorProg, 'u_fboScale'),
      uHasMirror: gl.getUniformLocation(actorProg, 'u_hasMirror'),
      uMirrorAxisX: gl.getUniformLocation(actorProg, 'u_mirrorAxisX'),
      uUseMirroredShade: gl.getUniformLocation(actorProg, 'u_useMirroredShade'),
      uIsReflection: gl.getUniformLocation(actorProg, 'u_isReflection'),
      uHasUntangle: gl.getUniformLocation(actorProg, 'u_hasUntangle'),
      uUseBoneTex: gl.getUniformLocation(actorProg, 'u_useBoneTex'),
      uBoneTexStride: gl.getUniformLocation(actorProg, 'u_boneTexStride'),
      uBoneRowBase: gl.getUniformLocation(actorProg, 'u_boneRowBase'),
      uUseK8: gl.getUniformLocation(actorProg, 'u_useK8'),
      uHasFaceMorphTex: gl.getUniformLocation(actorProg, 'u_hasFaceMorphTex'),
      uSmearEnv: gl.getUniformLocation(actorProg, 'u_smearEnv'),
      uShoulderPivots: gl.getUniformLocation(actorProg, 'u_shoulderPivots'),
      uHeadParallax: gl.getUniformLocation(actorProg, 'u_headParallax'),
      uHatFollowPx: gl.getUniformLocation(actorProg, 'u_hatFollowPx'),
      uTex: gl.getUniformLocation(actorProg, 'u_tex'),
      uNormalTex: gl.getUniformLocation(actorProg, 'u_normalTex'),
      uTexHeight: gl.getUniformLocation(actorProg, 'u_texHeight'),
      uHorizonTexA: gl.getUniformLocation(actorProg, 'u_horizonTexA'),
      uHorizonTexB: gl.getUniformLocation(actorProg, 'u_horizonTexB'),
      uFaceMorphTex: gl.getUniformLocation(actorProg, 'u_faceMorphTex'),
      uBrushTex: gl.getUniformLocation(actorProg, 'u_brushTex'),
      uBoneTex: gl.getUniformLocation(actorProg, 'u_boneTex'),
      uFaceAuxAtlas: gl.getUniformLocation(actorProg, 'u_faceAuxAtlas'),
      uHasFaceAuxAtlas: gl.getUniformLocation(actorProg, 'u_hasFaceAuxAtlas'),
      uKlausActive: gl.getUniformLocation(actorProg, 'u_klausActive'),
      uRimColor: gl.getUniformLocation(actorProg, 'u_rimColor'),
      uShadowTint: gl.getUniformLocation(actorProg, 'u_shadowTint'),
      uCamWorldPos: gl.getUniformLocation(actorProg, 'u_camWorldPos'),
      uActorOriginPx: gl.getUniformLocation(actorProg, 'u_actorOriginPx'),
      uHalftonePitchPx: gl.getUniformLocation(actorProg, 'u_halftonePitchPx'),
      uHalftoneStrength: gl.getUniformLocation(actorProg, 'u_halftoneStrength'),
      uSpecularGain: gl.getUniformLocation(actorProg, 'u_specularGain'),
      uHasHeightMap: gl.getUniformLocation(actorProg, 'u_hasHeightMap'),
      uFaceSphereRect: gl.getUniformLocation(actorProg, 'u_faceSphereRect'),
    },
    outlineU: {
      uResolveColorTex: gl.getUniformLocation(outlineFusionProg, 'u_resolveColorTex'),
      uFgMetaTex: gl.getUniformLocation(outlineFusionProg, 'u_fgMetaTex'),
      uTex: gl.getUniformLocation(outlineFusionProg, 'u_tex'),
      uOutlineColor: gl.getUniformLocation(outlineFusionProg, 'u_outlineColor'),
      uStyleLineWeightPx: gl.getUniformLocation(outlineFusionProg, 'u_styleLineWeightPx'),
      uOutlineWidthPx: gl.getUniformLocation(outlineFusionProg, 'u_outlineWidthPx'),
      uHasSourceTex: gl.getUniformLocation(outlineFusionProg, 'u_hasSourceTex'),
    },
  };
}

function buildSeamlessBrushGrainBytes(size = GRAIN_TILE_SIZE): Uint8Array {
  const bytes = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let h = (x * 374761393 + y * 668265263) ^ 0x5bf03635;
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      const fine = ((h ^ (h >>> 16)) >>> 0) / 4294967295;
      const diag = 0.5 + 0.5 * Math.sin(((x + y) / size) * Math.PI * 16.0);
      bytes[y * size + x] = Math.round(clamp01(diag * 0.6 + fine * 0.4) * 255);
    }
  }
  return bytes;
}

export function createLevel2StylizationResources(
  gl: WebGL2RenderingContext
): Level2StylizationResources | null {
  const programs = compileLevel2StylizationPrograms(gl);
  if (!programs) return null;

  const quadVbo = gl.createBuffer();
  const quadVao = gl.createVertexArray();
  const brushGrainTex = gl.createTexture();
  const dummyHeightTex = gl.createTexture();
  const dummyHorizonTex = gl.createTexture();

  if (!quadVbo || !quadVao || !brushGrainTex || !dummyHeightTex || !dummyHorizonTex) {
    if (quadVbo) gl.deleteBuffer(quadVbo);
    if (quadVao) gl.deleteVertexArray(quadVao);
    if (brushGrainTex) gl.deleteTexture(brushGrainTex);
    if (dummyHeightTex) gl.deleteTexture(dummyHeightTex);
    if (dummyHorizonTex) gl.deleteTexture(dummyHorizonTex);
    gl.deleteProgram(programs.zPrepassProg);
    gl.deleteProgram(programs.actorProg);
    gl.deleteProgram(programs.outlineFusionProg);
    return null;
  }

  gl.bindVertexArray(quadVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  const r8 = (gl as unknown as { R8?: number }).R8 ?? gl.RGBA8;
  const red = (gl as unknown as { RED?: number }).RED ?? gl.RGBA;
  const useR8 = r8 !== gl.RGBA8 && red !== gl.RGBA;

  gl.bindTexture(gl.TEXTURE_2D, brushGrainTex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const grainBytes = buildSeamlessBrushGrainBytes(GRAIN_TILE_SIZE);
  if (useR8) {
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      r8,
      GRAIN_TILE_SIZE,
      GRAIN_TILE_SIZE,
      0,
      red,
      gl.UNSIGNED_BYTE,
      grainBytes
    );
  } else {
    const rgbaGrain = new Uint8Array(GRAIN_TILE_SIZE * GRAIN_TILE_SIZE * 4);
    for (let i = 0; i < grainBytes.length; i++) {
      const v = grainBytes[i];
      rgbaGrain[i * 4] = v;
      rgbaGrain[i * 4 + 1] = v;
      rgbaGrain[i * 4 + 2] = v;
      rgbaGrain[i * 4 + 3] = 255;
    }
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      GRAIN_TILE_SIZE,
      GRAIN_TILE_SIZE,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      rgbaGrain
    );
  }

  gl.bindTexture(gl.TEXTURE_2D, dummyHeightTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  if (useR8) {
    gl.texImage2D(gl.TEXTURE_2D, 0, r8, 1, 1, 0, red, gl.UNSIGNED_BYTE, new Uint8Array([255]));
  } else {
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255])
    );
  }

  gl.bindTexture(gl.TEXTURE_2D, dummyHorizonTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA8,
    1,
    1,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    new Uint8Array([0, 0, 0, 0])
  );
  gl.bindTexture(gl.TEXTURE_2D, null);

  return {
    programs,
    quadVbo,
    quadVao,
    brushGrainTex,
    dummyHeightTex,
    dummyHorizonTex,
    disposed: false,
  };
}

/**
 * Configures GL depth-mask / blending state for Pass 1a/1b:
 * When `FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART` is active (`A6` Stick Figure),
 * disables depth writes (`depthMask(false)`) and enables premultiplied Painter's Order alpha blending.
 * Returns `true` if Z-prepass cutout was bypassed.
 */
export function configureLevel2ZPrepassState(
  gl: WebGL2RenderingContext,
  archetypeFlags: number
): boolean {
  const bypass = (archetypeFlags & FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART) !== 0;
  if (bypass) {
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  } else {
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
  }
  return bypass;
}

export function disposeLevel2StylizationResources(
  gl: WebGL2RenderingContext,
  res: Level2StylizationResources | null | undefined
): void {
  if (!res || res.disposed) return;
  res.disposed = true;
  try {
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return;
    gl.deleteVertexArray(res.quadVao);
    gl.deleteBuffer(res.quadVbo);
    gl.deleteTexture(res.brushGrainTex);
    gl.deleteTexture(res.dummyHeightTex);
    gl.deleteTexture(res.dummyHorizonTex);
    gl.deleteProgram(res.programs.zPrepassProg);
    gl.deleteProgram(res.programs.actorProg);
    gl.deleteProgram(res.programs.outlineFusionProg);
  } catch {
    // Ignore context-loss teardown errors
  }
}

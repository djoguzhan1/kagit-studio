/**
 * INKTROPE V4/Faz 2 — Pure WebGL2 (`#version 300 es`) Dual-VAO, 4-Slot TBDR UBO Ring & MSAA FBO Renderer
 * ------------------------------------------------------------------------------------------------------
 * Hardware-accelerated character skinning, M=32 facial acting & 2.5D Klaus lighting pipeline:
 *  - Pure WebGL2 (`getContext('webgl2')` ONLY; zero WebGL1 probes or GLSL ES 1.00 shaders)
 *  - 4-Slot TBDR UBO Ring (`b0..b3`, aligned to `UNIFORM_BUFFER_OFFSET_ALIGNMENT` w/ orphan fallback):
 *     * `b0 BoneBlock` (64 bones * 5 vec4 = 5,120 B)
 *     * `b1 PrevBoneBlock` (64 bones * 5 vec4 = 5,120 B)
 *     * `b2 SceneOpticsBlock` (3 mat4 + 6 vec4 = 288 B, `FR-01`)
 *     * `b3 FacialFrameBlock` (128 floats = 512 B, `facialActingEngine.ts`)
 *  - `#version 300 es` `VERT_GPU_SKIN_ES300_SRC` (`loc 0..11`, `M=32` `u_faceMorphTex` `UNIT 5` w/
 *    `det(J_face) >= 0.15`, `p_collar` `u_cranialSquash`, `J_wrap`, `B > 64` 2D row-folded `u_boneTex`
 *    `UNIT 7`, Polar-Shear CoR, `avgTheta` PSD `FR-03`, `FR-02` `a_untangleDelta`, `mulRowJac2x2`, `K05`)
 *  - `#version 300 es` `FRAG_MESH_ES300_SRC` (`u_faceAuxAtlas` `UNIT 8` sclera/iris/`80/20` lid curtain
 *    `y_meet = +0.60`, `Mod A/B/D` mouth, `role 5` `BACK_SHELL_HEAD`, `visorSDF` CRT/`eq_vent`,
 *    `transparent_lineart` `alpha = 0` sclera, `transformNormalCofactor2D` Klaus lighting)
 *  - Constant `gl.frontFace(gl.CCW)` across both `vaoNormal` and `vaoMirrored`
 *  - `Pass 0` `SocketMiniAtlas` backing pass inside `<= 1024²` `RGBA8` MSAA renderbuffer FBO ->
 *    `gl.blitFramebuffer` -> `gl.invalidateFramebuffer` -> `HALO_SPEC` `texelFetch` composite
 *  - Exponential TDR cooldown recovery, `WEBGL_lose_context` resilience (`SINIF-A`), `2_500 ms` idle VRAM trim.
 */

import {
  RENDER_PARITY_SPEC,
  SMEAR_SPEC,
  decomposeBonePolar2D,
  decomposeBonePolarShear2D,
  dequantizeParityShadeByte,
  evaluatePolarCoRPoint2D,
  quantizeParityShadeByte,
  resolveDistalHingePivotUV,
  resolveKlausLightParams,
  type FlexibleKlausLightInput,
  type GpuBoneTransform2D,
  type PolarBoneDecomposition2D,
  type PolarShearBone2D,
  type ResolvedKlausLightParams,
} from './renderParitySpec';
import {
  LEVEL1_KAWASE_BASE_H,
  LEVEL1_KAWASE_BASE_W,
  LEVEL1_SHADOW_TEX_H,
  LEVEL1_SHADOW_TEX_W,
  PRACTICAL_LIGHTS_BLOCK_BYTES,
  PRACTICAL_LIGHTS_BLOCK_FLOATS,
  PRACTICAL_LIGHTS_BLOCK_VEC4S,
  PRACTICAL_LIGHTS_UBO_BINDING,
  createLevel1RelightingGraph,
  disposeLevel1RelightingGraph,
  packPracticalLightsBlock,
  packSceneOpticsBlock,
  reinhardSoftKneeDecode,
  reinhardSoftKneeEncode,
  renderLevel1Pass1Actors,
  renderLevel1Pass2ShadowsAndPuddles,
  renderLevel1Pass3SetAndKawase,
  renderLevel1Pass4LightWrapAndComposite,
  selectFboAttachmentFormatSpec,
  type ActorHeadBubble,
  type FboAttachmentFormatSpec,
  type Level1RelightingGraph,
  type PracticalLightEmitter,
  type PracticalLightsBlockInput,
  type SceneOpticsBlockInput,
} from './level1RelightingPass';
import {
  L2_OUTLINE_FUSION_TEXTURE_UNITS,
  L2_PASS1_TEXTURE_UNITS,
  bindLevel2UboBlocks,
  configureLevel2ZPrepassState,
  createLevel2StylizationResources,
  disposeLevel2StylizationResources,
  type Level2StylizationResources,
} from './level2StylizationPass';
import {
  GPU_SKIN_ATTR,
  computeCreaseUntangleDeltaIfFolded,
  getActiveGpuCharacterHandleCount,
  getOrCreateGpuCharacterHandle,
  setVaoUntangleAttributeActive,
  syncGpuCharacterDynamicZOrder,
  syncGpuCharacterFaceAuxAtlas,
  syncGpuCharacterFaceMorphTexture,
  syncResourcePoolContextEpoch,
  trimIdleGpuCharacterHandlesByAgeMs,
  type GpuCharacterHandle,
} from './webglResourcePool';
import {
  FACIAL_FRAME_BLOCK_BYTES,
  FACIAL_FRAME_BLOCK_FLOATS,
  FACE_ARCHETYPE_FLAG_IS_LED_VISOR,
  FACE_ARCHETYPE_FLAG_IS_RIGID_MECHANICAL,
  FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART,
  LID_MEET_Y_80_20,
} from './facialActingEngine';
import type { FaceBlendshapeBank } from './faceBlendshapeEngine';
import type { FaceAuxAtlasData } from './eyeLayerInpaint';
import type { IboZSliceDescriptor } from './dynamicZLayering';
import {
  renderConformingMeshCpuScanline,
  type KlausLightConfig,
} from './cpuRasterizer';
import {
  WEBGL2_RETRY_BASE_MS,
  computeWebGL2RetryCooldownMs,
  probeSoftwareRenderer,
  probeWebGL2Capabilities,
} from './deviceTierEngine';
import { scopeEpochGuard } from './scopeEpochGuard';
import type { ConformingSkinnedMesh } from './conformingMeshEngine';
import type { SocketSubPatch } from './socketInpaint';

export type { GpuBoneTransform2D };

export const MAX_GPU_SKIN_BONES = 64;
export const BONE_VEC4S_PER_BONE = 5;
export const BONE_FLOATS_PER_BONE = BONE_VEC4S_PER_BONE * 4; // 20 floats
export const BONE_BYTES_PER_BONE = BONE_FLOATS_PER_BONE * 4; // 80 bytes
export const BONE_BLOCK_FLOATS = MAX_GPU_SKIN_BONES * BONE_FLOATS_PER_BONE; // 1280 floats
export const BONE_BLOCK_BYTES = BONE_BLOCK_FLOATS * 4; // 5120 bytes
export const PREV_BONE_BLOCK_BYTES = BONE_BLOCK_BYTES; // 5120 bytes
export const SCENE_OPTICS_BLOCK_FLOATS = 72; // 3 mat4 (48) + 6 vec4 (24) = 72 floats
export const SCENE_OPTICS_BLOCK_BYTES = SCENE_OPTICS_BLOCK_FLOATS * 4; // 288 bytes (`FR-01`)
export { FACIAL_FRAME_BLOCK_FLOATS, FACIAL_FRAME_BLOCK_BYTES }; // 128 floats, 512 bytes
export const TBDR_UBO_RING_SLOTS = 4;

export const BONE_UBO_BINDING = 0;
export const PREV_BONE_UBO_BINDING = 1;
export const SCENE_OPTICS_UBO_BINDING = 2;
export const FACIAL_FRAME_UBO_BINDING = 3;
export {
  PRACTICAL_LIGHTS_UBO_BINDING,
  PRACTICAL_LIGHTS_BLOCK_BYTES,
  PRACTICAL_LIGHTS_BLOCK_FLOATS,
  PRACTICAL_LIGHTS_BLOCK_VEC4S,
  selectFboAttachmentFormatSpec,
  reinhardSoftKneeEncode,
  reinhardSoftKneeDecode,
  packPracticalLightsBlock,
  type FboAttachmentFormatSpec,
  type PracticalLightsBlockInput,
  type PracticalLightEmitter,
  type ActorHeadBubble,
  type SceneOpticsBlockInput,
};

/**
 * Locked stage-scoped texture unit map for `Pass 1b-Smear` (`FR-06`, `VC-01`).
 * Strictly `<= 2` units (`UNIT 0: u_actorBaseColorTex`, `UNIT 1: u_actorVelTex` / `u_tileMaxVelTex`).
 */
export const PASS1B_SMEAR_TEXTURE_UNITS = Object.freeze({
  ACTOR_BASE_COLOR: 0,
  ACTOR_VEL_OR_TILE_MAX: 1,
} as const);

/**
 * Locked stage-scoped texture unit map for `Pass 2a` Puddle Reflection (`FR-06`, `VC-01`).
 * Strictly `<= 2` units (`UNIT 0: u_bgPlaneAtlas`, `UNIT 1: u_fgColorTex`).
 */
export const PASS2A_PUDDLE_TEXTURE_UNITS = Object.freeze({
  BG_PLANE_ATLAS: 0,
  FG_COLOR: 1,
} as const);

/**
 * `Pass 2a` Puddle Reflection skip gate (`VC-03`): returns `true` (`0.0 ms` skip)
 * whenever `!hasPuddle && floorRoughnessMin >= 0.45`.
 */
export function shouldSkipPass2aPuddleReflection(
  hasPuddle: boolean,
  floorRoughnessMin: number
): boolean {
  if (hasPuddle) return false;
  if (!Number.isFinite(floorRoughnessMin)) return true;
  return floorRoughnessMin >= 0.45;
}

export interface SmearResetGateInput {
  actorId: string;
  shotId: string;
  hasMirror: boolean;
  dtSec: number;
  pelvisDeltaPx: number;
  actorDiagPx: number;
  inHitStop: boolean;
  inSnapHold: boolean;
  prevActorId?: string | null;
  prevShotId?: string | null;
  prevHasMirror?: boolean | null;
}

export interface SmearEnvelopeInput extends SmearResetGateInput {
  stepAgeMs: number;
  dashEnv?: number;
}

export interface SmearEnvelopeResult {
  resetPrevBoneBlock: boolean;
  smearEnv: number;
  eStep: number;
  eDash: number;
}

/**
 * `PrevBoneBlock (b1)` reset gate (`B47:90-92`, `Gate G3`):
 * Forces `PrevBoneBlock := BoneBlock` and `u_smearEnv = 0.0` whenever ANY of:
 *  - `actorId` or `shotId` changes
 *  - `facing` (`mirrorAxisX !== null`) flips
 *  - `Math.abs(dtSec) > SMEAR_SPEC.MAX_SCRUB_DT_SEC (0.15) || dtSec <= 0`
 *  - `pelvisDeltaPx > SMEAR_SPEC.CUT_RESET_DIAG_RATIO (0.45) * actorDiagPx`
 *  - `inHitStop || inSnapHold`
 */
export function shouldResetPrevBoneBlock(input: SmearResetGateInput): boolean {
  if (input.prevActorId !== undefined && input.prevActorId !== input.actorId) {
    return true;
  }
  if (input.prevShotId !== undefined && input.prevShotId !== input.shotId) {
    return true;
  }
  if (input.prevHasMirror !== undefined && input.prevHasMirror !== input.hasMirror) {
    return true;
  }
  if (
    !Number.isFinite(input.dtSec) ||
    Math.abs(input.dtSec) > SMEAR_SPEC.MAX_SCRUB_DT_SEC ||
    input.dtSec <= 0
  ) {
    return true;
  }
  if (
    Number.isFinite(input.actorDiagPx) &&
    input.actorDiagPx > 0 &&
    Number.isFinite(input.pelvisDeltaPx) &&
    input.pelvisDeltaPx > SMEAR_SPEC.CUT_RESET_DIAG_RATIO * input.actorDiagPx
  ) {
    return true;
  }
  if (input.inHitStop || input.inSnapHold) {
    return true;
  }
  return false;
}

/**
 * Evaluates `On 2s` (`12 Hz`) over `60 Hz` velocity smear envelope:
 * `e_step = stepAgeMs < 33.4 ? 1.0 - stepAgeMs / 33.4 : 0.0`, `u_smearEnv = max(e_step, e_dash)`,
 * gated to `0.0` with `PrevBoneBlock := BoneBlock` on any cut/scrub/hitStop/snapHold reset.
 */
export function computeVelocitySmearEnvelope(input: SmearEnvelopeInput): SmearEnvelopeResult {
  if (shouldResetPrevBoneBlock(input)) {
    return {
      resetPrevBoneBlock: true,
      smearEnv: 0.0,
      eStep: 0.0,
      eDash: 0.0,
    };
  }
  const eStep =
    Number.isFinite(input.stepAgeMs) &&
    input.stepAgeMs >= 0 &&
    input.stepAgeMs < SMEAR_SPEC.STEP_WINDOW_MS
      ? 1.0 - input.stepAgeMs / SMEAR_SPEC.STEP_WINDOW_MS
      : 0.0;
  const eDash =
    input.dashEnv !== undefined && Number.isFinite(input.dashEnv)
      ? Math.max(0, Math.min(1, input.dashEnv))
      : 0.0;
  return {
    resetPrevBoneBlock: false,
    smearEnv: Math.max(eStep, eDash),
    eStep,
    eDash,
  };
}

/**
 * Compands pixel velocity `(vx, vy)` into `[0, 1]` `RT_Vel.rg` + `RT_Vel.b` magnitude
 * using `V_max = SMEAR_SPEC.MAX_VEL_PX (160.0 px)`.
 */
export function compandVelocityPx(
  vx: number,
  vy: number
): { r: number; g: number; b: number } {
  const vmax = SMEAR_SPEC.MAX_VEL_PX;
  const sx = Number.isFinite(vx) ? vx : 0;
  const sy = Number.isFinite(vy) ? vy : 0;
  const r = 0.5 + 0.5 * Math.sign(sx) * Math.sqrt(Math.min(1.0, Math.abs(sx) / vmax));
  const g = 0.5 + 0.5 * Math.sign(sy) * Math.sqrt(Math.min(1.0, Math.abs(sy) / vmax));
  const b = Math.max(0, Math.min(1, Math.hypot(sx, sy) / vmax));
  return { r, g, b };
}

/**
 * Un-compands `RT_Vel.rg` `[0, 1]` back to pixel velocity `(vx, vy)` (`V_max = 160.0 px`).
 */
export function uncompandVelocityPx(r: number, g: number): { vx: number; vy: number } {
  const vmax = SMEAR_SPEC.MAX_VEL_PX;
  const dx = ((Number.isFinite(r) ? r : 0.5) - 0.5) * 2.0;
  const dy = ((Number.isFinite(g) ? g : 0.5) - 0.5) * 2.0;
  return {
    vx: Math.sign(dx) * (dx * dx) * vmax,
    vy: Math.sign(dy) * (dy * dy) * vmax,
  };
}

const GL_RGBA16F = 0x881a;
const GL_RGBA32F = 0x8814;
const GL_RG8 = 0x822b;
const GL_RG = 0x8227;
const GL_R8 = 0x8229;
const GL_RED = 0x1903;
const GL_HALF_FLOAT = 0x140b;
const GL_FRAMEBUFFER_COMPLETE = 0x8cd5;
const GL_COLOR_ATTACHMENT0 = 0x8ce0;
const GL_COLOR_ATTACHMENT1 = 0x8ce1;
const GL_COLOR_ATTACHMENT2 = 0x8ce2;
const GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT = 0x8a34;
const GL_CCW = 0x0901;
const GL_TEXTURE0 = 0x84c0;

const MAX_POOLED_FBO_DIM = 1024;
const DYN_VERTEX_FLOATS = 9; // [posX, posY, u, v, shade, j00, j01, j10, j11] = 36 bytes
const DYN_VERTEX_BYTES = DYN_VERTEX_FLOATS * 4;
const IDLE_VRAM_TRIM_MS = 2500;

export interface UboRingSlotLayout {
  alignment: number;
  offB0: number;
  offB1: number;
  offB2: number;
  offB3: number;
  offB4: number;
  slotStrideBytes: number;
  totalBytes: number;
}

export function alignUboOffset(sizeBytes: number, alignment: number): number {
  const align = Math.max(4, alignment | 0);
  return Math.ceil(sizeBytes / align) * align;
}

export function computeTbdrUboRingLayout(rawAlignment: number): UboRingSlotLayout {
  const alignment = Math.max(256, Number.isFinite(rawAlignment) ? rawAlignment | 0 : 256);
  const offB0 = 0;
  const offB1 = offB0 + alignUboOffset(BONE_BLOCK_BYTES, alignment);
  const offB2 = offB1 + alignUboOffset(PREV_BONE_BLOCK_BYTES, alignment);
  const offB3 = offB2 + alignUboOffset(SCENE_OPTICS_BLOCK_BYTES, alignment);
  const offB4 = offB3 + alignUboOffset(FACIAL_FRAME_BLOCK_BYTES, alignment);
  const slotStrideBytes = offB4 + alignUboOffset(PRACTICAL_LIGHTS_BLOCK_BYTES, alignment);
  return {
    alignment,
    offB0,
    offB1,
    offB2,
    offB3,
    offB4,
    slotStrideBytes,
    totalBytes: slotStrideBytes * TBDR_UBO_RING_SLOTS,
  };
}

export interface RenderSkinnedMeshOptions {
  mirroredOrder?: boolean;
  nightHalo?: boolean;
  isReflection?: boolean;
  mirrorAxisX?: number | null;
  klausLight?: KlausLightConfig | FlexibleKlausLightInput | null;
  headParallax?: {
    ampPx: number;
    headCenterX: number;
    headCenterY: number;
    headEndV: number;
  } | null;
  hatFollowPx?: number;
  gpuBones?: readonly GpuBoneTransform2D[];
  prevGpuBones?: readonly GpuBoneTransform2D[];
  bounds?: { x: number; y: number; w: number; h: number };
  forceCpuRaster?: boolean;
  /** Optional `FR-02` explicit bend/squash overrides gating `vboUntangle` (`0` CPU loops when false) */
  maxHipBendRad?: number;
  maxJointBendRad?: number;
  sqY?: number;
  /** Optional `512 B` (`128` floats) `FacialFrameBlock` from `facialActingEngine.ts` */
  facialFrameData?: Float32Array | null;
  /** Optional `M=32` `FaceBlendshapeBank` (`u_faceMorphTex`, `UNIT 5`) */
  faceMorphBank?: FaceBlendshapeBank | null;
  /** Optional `FaceAuxAtlasData` (`u_faceAuxAtlas`, `UNIT 8`) */
  faceAuxAtlas?: FaceAuxAtlasData | null;
  /** Optional `<= 14` dynamic Z-layering slices & sorted IBO indices */
  dynamicZSlices?: readonly IboZSliceDescriptor[] | null;
  dynamicZIndices?: Uint16Array | Uint32Array | null;
  /** Optional SceneOpticsBlock (`b2`) overrides */
  viewProjMatrix?: Float32Array | null;
  modelMatrix?: Float32Array | null;
  groundHomographyInv?: Float32Array | null;
  cameraParams?: readonly [number, number, number, number];
  dofParams?: readonly [number, number, number, number];
  keyColorAndBias?: readonly [number, number, number, number];
  squashX?: number;
  squashY?: number;
  stylizationMode?: number;
  isLevel2?: boolean;
  useK8?: boolean;
  /** Optional `PracticalLightsBlock` (`b4`, `656 B`) input */
  practicalLights?: PracticalLightsBlockInput | null;
  /** Optional smear envelope & `PrevBoneBlock` reset tracking metadata (`FR-06`) */
  actorId?: string;
  shotId?: string;
  dtSec?: number;
  stepAgeMs?: number;
  dashEnv?: number;
  inHitStop?: boolean;
  inSnapHold?: boolean;
  pelvisDeltaPx?: number;
  actorDiagPx?: number;
  /** Optional Z-bucket limb isolation filter (defaults to `'all'`) */
  layerFilter?: 'all' | 'arm_back' | 'body_no_arms' | 'arm_front';
  /** Optional explicit back-arm region ID (`2: arm_l`, `3: arm_r`) */
  backArmRegion?: 2 | 3;
}

// ============================================================================
// GLSL ES 3.00 (`#version 300 es`) Shaders — Zero WebGL1 / ES 1.00 Legacy!
// ============================================================================

export const VERT_GPU_SKIN_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

layout(location = 0)  in vec2  a_restUV;
layout(location = 1)  in vec2  a_corUV;
layout(location = 2)  in vec4  a_weights;
layout(location = 3)  in uvec4 a_joints;
layout(location = 4)  in uvec4 a_regionAndFlags;
layout(location = 5)  in vec4  a_psdData;
layout(location = 6)  in vec3  a_smoothNormal;
layout(location = 7)  in vec4  a_reliefMeta;
layout(location = 8)  in uvec2 a_faceMeta;
layout(location = 9)  in vec4  a_weights2;
layout(location = 10) in uvec4 a_joints2;
layout(location = 11) in vec2  a_untangleDelta;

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
  vec4 u_cameraParams;
  vec4 u_dofParams;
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

uniform sampler2D u_faceMorphTex; // UNIT 5 (RGBA16F, M=32)
uniform sampler2D u_boneTex;      // UNIT 7 (RGBA32F, B > 64 row-folded)

uniform vec2  u_origin;           // (ox, oy)
uniform vec2  u_fboView;          // (fboW, fboH)
uniform float u_fboScale;         // fboW / cw
uniform float u_hasMirror;        // 1.0 if mirrorAxisX active else 0.0
uniform float u_mirrorAxisX;
uniform float u_useMirroredShade;
uniform float u_isReflection;
uniform float u_hasUntangle;
uniform float u_useBoneTex;
uniform int   u_boneTexStride;
uniform int   u_boneRowBase;
uniform int   u_useK8;
uniform float u_hasFaceMorphTex;
uniform vec4  u_shoulderPivots;   // (shLU, shLV, shRU, shRV)
uniform vec4  u_headParallax;     // (ampPx, headCenterX, headCenterY, headEndV)
uniform float u_hatFollowPx;

out vec2 v_uv;
out float v_shade;
out vec4 v_jacobian;
flat out uint v_faceRole;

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

    vec4 s0 = fetchBoneSlot(u_boneRowBase, bi, 0, false, u_boneTexStride);
    vec4 s1 = fetchBoneSlot(u_boneRowBase, bi, 1, false, u_boneTexStride);
    vec4 s2 = fetchBoneSlot(u_boneRowBase, bi, 2, false, u_boneTexStride);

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

void main() {
  float drawW = max(1.0, u_bounds.z);
  float drawH = max(1.0, u_bounds.w);
  float drawAspect = drawW / drawH;
  float invAspect = 1.0 / max(drawAspect, 1e-6);

  uint headVertIdPlus1 = a_faceMeta.x;
  uint role = min(a_faceMeta.y, 7u);
  bool isRigidMechanical = (u_faceMetaInt.w & 2u) != 0u;

  vec2 faceUV = a_restUV;
  vec2 morphDeltaUV = vec2(0.0);
  vec4 jf = vec4(1.0, 0.0, 0.0, 1.0);

  // ---- Step 1: M=32 Face Morphs + det(jacFacePx) >= 0.15 (FR-05) ----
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

  // ---- Step 2: p_collar Analytic Cranial Squash (FR-04, FC-09) ----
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

  // ---- Step 3: J_wrap Single-View Ellipsoidal Wrap (FC-11) ----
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
    float xWrap = nrmX * cosPsi + zDome * sinPsi;
    faceUV.x = cU + rU * xWrap;
    float dxpdx = max(0.15, cosPsi + dzdx * sinPsi);
    jw.x = dxpdx;
  }

  // ---- Step 4: 4/8-Bone Polar-Shear CoR + avgTheta PSD + Untangle + J_tot ----
  vec2 restPx = faceUV * vec2(drawW, drawH);
  bool validCor = a_corUV.x >= -0.5;
  vec2 corPx = validCor ? (a_corUV * vec2(drawW, drawH)) : vec2(0.0);

  vec4 jb;
  float avgTheta = 0.0;
  vec2 scaleBar = vec2(1.0);
  float pairBendRad = 0.0;
  vec2 localPos = evalPolarShearCoR(restPx, corPx, validCor, jb, avgTheta, scaleBar, pairBendRad);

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
      vec2 shPos = evalPolarShearCoR(restPx, shUV * vec2(drawW, drawH), true, shJac, shAvgT, shScale, shBend);
      localPos = mix(localPos, shPos, dqsMix);
      jb = mix(jb, shJac, dqsMix);
    }
  }

  // Optional legacy headParallax / hatFollowPx compatibility
  float headWt = 0.0;
  if (a_joints.x == 2u) headWt += a_weights.x;
  if (a_joints.y == 2u) headWt += a_weights.y;
  if (a_joints.z == 2u) headWt += a_weights.z;
  if (a_joints.w == 2u) headWt += a_weights.w;
  if (headWt > 1e-5 && (abs(u_headParallax.x) > 1e-5 || abs(u_hatFollowPx) > 0.15)) {
    float headRot = fetchBoneSlot(u_boneRowBase, 2u, 2, false, u_boneTexStride).w;
    float ch = cos(headRot);
    float sh = sin(headRot);
    float ampPx = u_headParallax.x;
    float hcX = u_headParallax.y;
    float hcY = u_headParallax.z;
    float hEndV = u_headParallax.w;
    if (abs(ampPx) > 1e-5) {
      float rx = min(1.0, abs(a_restUV.x - hcX) / 0.22);
      float hMask = (1.0 - smoothstep(0.25, 1.0, rx)) * (1.0 - 0.35 * rx * rx);
      float vTop = smoothstep(hcY - 0.13, hcY - 0.05, a_restUV.y);
      float vBot = 1.0 - smoothstep(hEndV - 0.055, hEndV + 0.015, a_restUV.y);
      float depth = hMask * vTop * vBot;
      if (depth > 1e-5) {
        float shift = ampPx * depth * headWt;
        localPos += vec2(shift * ch, shift * sh);
      }
    }
    if (abs(u_hatFollowPx) > 0.15 && a_restUV.y < (hcY - 0.05)) {
      float crownT = min(1.0, (hcY - 0.05 - a_restUV.y) / 0.14);
      float hShift = u_hatFollowPx * crownT * headWt;
      localPos += vec2(-hShift * sh, hShift * ch);
    }
  }

  // avgTheta PSD radial volume bulge (FR-03)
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

  vec2 worldPos = u_bounds.xy + localPos + a_untangleDelta * u_hasUntangle;
  if (u_hasMirror > 0.5) {
    worldPos.x = 2.0 * u_mirrorAxisX - worldPos.x;
  }

  uint shadeByte = (u_useMirroredShade > 0.5) ? a_regionAndFlags.w : a_regionAndFlags.z;
  v_shade = (u_isReflection > 0.5) ? 1.0 : (0.72 + (float(shadeByte) / 255.0) * 0.40);
  // K05: 0.000 px skin UV swim (only MOUTH_CAVITY role == 3u shifts UV via morphDeltaUV)
  v_uv = (role == 3u) ? (a_restUV + morphDeltaUV) : a_restUV;
  v_jacobian = mulRowJac2x2(jb, mulRowJac2x2(jw, mulRowJac2x2(jc, jf)));
  v_faceRole = role;

  if (u_cameraParams.w > 0.5) {
    gl_Position = u_viewProj * u_model * vec4(worldPos, 0.0, 1.0);
  } else {
    vec2 localScreen = (worldPos - u_origin) * u_fboScale;
    float ndcX = (localScreen.x / u_fboView.x) * 2.0 - 1.0;
    float ndcY = 1.0 - (localScreen.y / u_fboView.y) * 2.0;
    gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
  }
}
`;

export const VERT_DYN_MESH_ES300_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in float a_shade;
layout(location = 3) in vec4 a_jacobian;

uniform vec2 u_fboView;
uniform float u_fboScale;

out vec2 v_uv;
out float v_shade;
out vec4 v_jacobian;
flat out uint v_faceRole;

void main() {
  v_uv = a_uv;
  v_shade = a_shade;
  v_jacobian = a_jacobian;
  v_faceRole = 0u;
  vec2 scaled = a_pos * u_fboScale;
  float ndcX = (scaled.x / u_fboView.x) * 2.0 - 1.0;
  float ndcY = 1.0 - (scaled.y / u_fboView.y) * 2.0;
  gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
}
`;

export const VERT_SOCKET_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 a_restUV;
layout(location = 1) in vec2 a_atlasUV;
layout(location = 2) in uint a_boneIdx;

layout(std140) uniform BoneBlock {
  vec4 u_boneData[320]; // 64 bones * 5 vec4
};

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

uniform vec2 u_origin;
uniform vec2 u_fboView;
uniform float u_fboScale;
uniform float u_hasMirror;
uniform float u_mirrorAxisX;

out vec2 v_uv;
out float v_shade;
out vec4 v_jacobian;
flat out uint v_faceRole;

void main() {
  uint bi = min(a_boneIdx, 63u);
  uint baseIdx = bi * 5u;
  vec4 s0 = u_boneData[baseIdx];
  vec4 s1 = u_boneData[baseIdx + 1u];

  vec2 restPx = a_restUV * u_bounds.zw;
  vec2 localPos = vec2(
    s0.x * restPx.x + s0.y * restPx.y + s1.x,
    s0.z * restPx.x + s0.w * restPx.y + s1.y
  );
  vec2 worldPos = u_bounds.xy + localPos;
  if (u_hasMirror > 0.5) {
    worldPos.x = 2.0 * u_mirrorAxisX - worldPos.x;
  }

  v_uv = a_atlasUV;
  v_shade = 1.0;
  v_jacobian = vec4(1.0, 0.0, 0.0, 1.0);
  v_faceRole = 0u;

  vec2 localScreen = (worldPos - u_origin) * u_fboScale;
  float ndcX = (localScreen.x / u_fboView.x) * 2.0 - 1.0;
  float ndcY = 1.0 - (localScreen.y / u_fboView.y) * 2.0;
  gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
}
`;

export const FRAG_MESH_ES300_SRC = `#version 300 es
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
  uvec4 u_faceMetaInt;      // [rowsPerCh, eyeCount, mouthRealityMode, archetypeFlags]
  vec4  u_facialReserved[3];
};

uniform sampler2D u_tex;          // UNIT 0
uniform sampler2D u_normalTex;    // UNIT 1
uniform sampler2D u_faceAuxAtlas; // UNIT 8
uniform float u_hasFaceAuxAtlas;
uniform float u_klausActive;
uniform float u_hasMirror;
uniform vec3 u_rimColor;
uniform vec4 u_shadowTint;

in vec2 v_uv;
in float v_shade;
in vec4 v_jacobian;
flat in uint v_faceRole;

out vec4 fragColor;

float visorSDF(vec2 uv, vec4 visorBox, float cornerR) {
  vec2 halfExt = max(vec2(1e-4), visorBox.zw);
  float r = clamp(cornerR, 0.0, min(halfExt.x, halfExt.y));
  vec2 q = abs(uv - visorBox.xy) - (halfExt - vec2(r));
  return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
  uint archFlags = u_faceMetaInt.w;
  bool isRigidMechanical   = (archFlags & 2u) != 0u;
  bool isTransparentLineart = (archFlags & 4u) != 0u;
  bool isSunglasses        = (archFlags & 8u) != 0u;
  bool isLedVisor          = (archFlags & 64u) != 0u;
  bool hasScleraTiles      = (archFlags & 128u) != 0u;

  vec4 c = texture(u_tex, v_uv);

  if (v_faceRole == 5u) {
    // role 5: BACK_SHELL_HEAD suppression via u_backHeadFillColor (0 opaque pixels on transparent_lineart!)
    if (isTransparentLineart || u_backHeadFillColor.a < (3.5 / 255.0)) {
      discard;
    }
    c = vec4(u_backHeadFillColor.rgb * u_backHeadFillColor.a, u_backHeadFillColor.a);
  } else if ((v_faceRole == 1u || v_faceRole == 2u) && u_hasFaceAuxAtlas > 0.5 && !isSunglasses) {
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

        // 80/20 asymmetric lid curtain (y_meet = +0.60, FR-12)
        float blink = clamp((v_faceRole == 1u) ? u_faceFxParams[0].x : u_faceFxParams[0].y, 0.0, 1.0);
        float yMeet = u_faceFxParams[0].z; // +0.60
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

  if (c.a < (3.5 / 255.0)) discard;

  if (isRigidMechanical && isLedVisor && u_visorBox.z > 1e-4 && u_visorBox.w > 1e-4) {
    float cornerR = u_faceFxParams[1].y;
    float dVisor = visorSDF(v_uv, u_visorBox, cornerR);
    if (dVisor <= 0.0) {
      vec2 nv = (v_uv - u_visorBox.xy) / max(vec2(1e-4), u_visorBox.zw);
      float blink = clamp((nv.x < 0.0) ? u_faceFxParams[0].x : u_faceFxParams[0].y, 0.0, 1.0);
      float eqEnergy = clamp(u_faceFxParams[0].w, 0.0, 1.0);
      if (nv.y < 0.25 && blink > 0.02) {
        float openHalf = max(0.06, (1.0 - blink) * 0.42);
        float distEyeCenter = abs(nv.y + 0.22);
        if (distEyeCenter > openHalf) {
          float atten = 0.22;
          c.rgb = c.rgb * atten + vec3(18.0 / 255.0, 22.0 / 255.0, 32.0 / 255.0) * ((1.0 - atten) * c.a);
        }
      } else if (nv.y >= 0.25 && eqEnergy > 0.02) {
        float phaseRaw = fract((nv.x + 0.7) * 3.5);
        float barPhase = abs(phaseRaw - 0.5);
        float barH = abs(nv.y - 0.55);
        if (barPhase < 0.28 && barH < eqEnergy * 0.35) {
          float boost = 1.0 + eqEnergy * 0.45;
          c.rgb = min(vec3(c.a), c.rgb * boost);
        }
      }
    }
  }

  float sh = clamp(v_shade, 0.72, 1.12);
  vec3 rgb = clamp((c.rgb / max(1e-4, c.a)) * sh, 0.0, 1.0);

  if (u_klausActive > 0.5) {
    vec3 rawN = texture(u_normalTex, v_uv).rgb * 2.0 - 1.0;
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
    vec3 n = nLenSq > 1e-6 ? (vec3(rx, ry, rz) * inversesqrt(nLenSq)) : vec3(0.0, 0.0, 1.0);
    if (u_hasMirror > 0.5) {
      n.x = -n.x;
    }

    float lLenSq = dot(u_lightDir.xyz, u_lightDir.xyz);
    vec3 lightDir = lLenSq > 1e-6 ? (u_lightDir.xyz * inversesqrt(lLenSq)) : vec3(0.0, 0.0, 1.0);

    float ndl = dot(n, lightDir);
    if (ndl < 0.22) {
      float t = clamp((0.22 - ndl) * 2.1, 0.0, 1.0) * u_shadowTint.a;
      rgb = mix(rgb, u_shadowTint.rgb, t);
    }

    float edge = 1.0 - max(0.0, n.z);
    float litEdge = max(0.0, n.x * lightDir.x + n.y * lightDir.y + 0.25);
    float rim = edge * edge * litEdge;
    if (rim > 0.04) {
      rgb = clamp(rgb + u_rimColor * rim, 0.0, 1.0);
    }
  }

  fragColor = vec4(rgb * c.a, c.a);
}
`;

export const VERT_COMPOSITE_ES300_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_quad;
out vec2 v_quadUv;

void main() {
  v_quadUv = a_quad * 0.5 + 0.5;
  gl_Position = vec4(a_quad, 0.0, 1.0);
}
`;

export const FRAG_COMPOSITE_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D u_fboTex;
uniform ivec2 u_viewSize;
uniform float u_useHalo;
uniform vec3 u_haloColor;
uniform float u_haloOpacity;

in vec2 v_quadUv;
out vec4 fragColor;

vec4 fetchSafe(ivec2 p) {
  if (p.x < 0 || p.y < 0 || p.x >= u_viewSize.x || p.y >= u_viewSize.y) {
    return vec4(0.0);
  }
  return texelFetch(u_fboTex, p, 0);
}

void main() {
  ivec2 p = ivec2(floor(v_quadUv * vec2(u_viewSize)));
  p = clamp(p, ivec2(0), u_viewSize - ivec2(1));
  vec4 center = fetchSafe(p);

  if (u_useHalo < 0.5 || center.a >= (254.5 / 255.0)) {
    fragColor = center;
    return;
  }

  float maxA = 0.0;
  maxA = max(maxA, fetchSafe(p + ivec2(-3,  0)).a);
  maxA = max(maxA, fetchSafe(p + ivec2( 3,  0)).a);
  maxA = max(maxA, fetchSafe(p + ivec2( 0, -3)).a);
  maxA = max(maxA, fetchSafe(p + ivec2( 0,  3)).a);
  maxA = max(maxA, fetchSafe(p + ivec2(-2, -2)).a);
  maxA = max(maxA, fetchSafe(p + ivec2( 2, -2)).a);
  maxA = max(maxA, fetchSafe(p + ivec2(-2,  2)).a);
  maxA = max(maxA, fetchSafe(p + ivec2( 2,  2)).a);

  if (maxA < (23.5 / 255.0)) {
    fragColor = center;
    return;
  }

  float haloA = maxA * u_haloOpacity;
  float underFactor = 1.0 - center.a;
  vec3 outRgb = center.rgb + u_haloColor * (haloA * underFactor);
  float outA = center.a + haloA * underFactor;
  fragColor = vec4(outRgb, outA);
}
`;

// ============================================================================
// Faz 3 Stream 3B — Pass 1 MRT (`RT_Vel`), `Pass 1b-Smear`, `Pass 2a` & `Pass 2c` Shaders
// ============================================================================

export const VERT_MRT_VEL_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

layout(location = 0)  in vec2  a_restUV;
layout(location = 1)  in vec2  a_corUV;
layout(location = 2)  in vec4  a_weights;
layout(location = 3)  in uvec4 a_joints;
layout(location = 4)  in uvec4 a_regionAndFlags;
layout(location = 5)  in vec4  a_psdData;
layout(location = 6)  in vec3  a_smoothNormal;
layout(location = 7)  in vec4  a_reliefMeta;
layout(location = 8)  in uvec2 a_faceMeta;
layout(location = 9)  in vec4  a_weights2;
layout(location = 10) in uvec4 a_joints2;
layout(location = 11) in vec2  a_untangleDelta;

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
  vec4 u_cameraParams;
  vec4 u_dofParams;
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
out vec2 v_velPx;
out vec3 v_worldPos;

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

void main() {
  float drawW = max(1.0, u_bounds.z);
  float drawH = max(1.0, u_bounds.w);
  float drawAspect = drawW / drawH;
  float invAspect = 1.0 / max(drawAspect, 1e-6);

  uint headVertIdPlus1 = a_faceMeta.x;
  uint role = min(a_faceMeta.y, 7u);
  bool isRigidMechanical = (u_faceMetaInt.w & 2u) != 0u;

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

  vec2 worldPos = u_bounds.xy + localPos + a_untangleDelta * u_hasUntangle;
  if (u_hasMirror > 0.5) {
    worldPos.x = 2.0 * u_mirrorAxisX - worldPos.x;
  }

  // Evaluate PrevBoneBlock (b1) velocity for RT_Vel smear (gated by u_smearEnv)
  vec2 velPx = vec2(0.0);
  if (u_smearEnv > 0.001) {
    vec4 pJb;
    float pAvgT;
    vec2 pScale;
    float pBend;
    vec2 prevLocalPos = evalPolarShearCoR(restPx, corPx, validCor, true, pJb, pAvgT, pScale, pBend);
    vec2 prevWorldPos = u_bounds.xy + prevLocalPos + a_untangleDelta * u_hasUntangle;
    if (u_hasMirror > 0.5) {
      prevWorldPos.x = 2.0 * u_mirrorAxisX - prevWorldPos.x;
    }
    velPx = (worldPos - prevWorldPos) * u_fboScale * u_smearEnv;
  }

  uint shadeByte = (u_useMirroredShade > 0.5) ? a_regionAndFlags.w : a_regionAndFlags.z;
  v_shade = (u_isReflection > 0.5) ? 1.0 : (0.72 + (float(shadeByte) / 255.0) * 0.40);
  v_uv = (role == 3u) ? (a_restUV + morphDeltaUV) : a_restUV;
  v_jacobian = mulRowJac2x2(jb, mulRowJac2x2(jw, mulRowJac2x2(jc, jf)));
  v_faceRole = role;
  v_regionId = a_regionAndFlags.x;
  v_smoothNormal = isRigidMechanical ? vec3(0.0, 0.0, 1.0) : a_smoothNormal;
  v_reliefMeta = a_reliefMeta;
  v_velPx = velPx;
  v_worldPos = vec3(worldPos, a_reliefMeta.x);

  if (u_cameraParams.w > 0.5) {
    gl_Position = u_viewProj * u_model * vec4(worldPos, 0.0, 1.0);
  } else {
    vec2 localScreen = (worldPos - u_origin) * u_fboScale;
    float ndcX = (localScreen.x / u_fboView.x) * 2.0 - 1.0;
    float ndcY = 1.0 - (localScreen.y / u_fboView.y) * 2.0;
    gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
  }
}
`;

export const FRAG_MRT_VEL_ES300_SRC = `#version 300 es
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

struct PracticalLightSlot {
  vec4 posAndRadius;
  vec4 colorAndIntensity;
  vec4 dirAndCone;
  vec4 kindAndMeta;
};

layout(std140) uniform PracticalLightsBlock {
  vec4 u_lightMeta;
  vec4 u_fogParams;
  vec4 u_fogColorKey;
  vec4 u_actorHeadBubbles[6];
  PracticalLightSlot u_lights[8];
};

uniform sampler2D u_tex;          // UNIT 0
uniform sampler2D u_normalTex;    // UNIT 1
uniform sampler2D u_faceAuxAtlas; // UNIT 8
uniform float u_hasFaceAuxAtlas;
uniform float u_klausActive;
uniform float u_hasMirror;
uniform float u_useSoftKnee;
uniform vec3  u_rimColor;
uniform vec4  u_shadowTint;

in vec2 v_uv;
in float v_shade;
in vec4 v_jacobian;
flat in uint v_faceRole;
flat in uint v_regionId;
in vec3 v_smoothNormal;
in vec4 v_reliefMeta;
in vec2 v_velPx;
in vec3 v_worldPos;

layout(location = 0) out vec4 o_fgColor; // FBO_FG_Color
layout(location = 1) out vec4 o_fgMeta;  // FBO_FG_Meta (Nx, Ny, H, regionId/255)
layout(location = 2) out vec4 o_vel;     // RT_Vel (companded V_max = 160 px)

vec3 reinhardSoftKnee(vec3 x) {
  vec3 c = max(x, vec3(0.0));
  vec3 knee = 0.8 + (0.2 * max(c - 0.8, vec3(0.0))) / (max(c - 0.8, vec3(0.0)) + 0.4);
  return mix(c, min(vec3(1.0), knee), step(vec3(0.8), c));
}

void main() {
  uint archFlags = u_faceMetaInt.w;
  bool isRigidMechanical    = (archFlags & 2u) != 0u;
  bool isTransparentLineart = (archFlags & 4u) != 0u;
  bool isSunglasses         = (archFlags & 8u) != 0u;
  bool hasScleraTiles       = (archFlags & 128u) != 0u;

  vec4 c = texture(u_tex, v_uv);

  if (v_faceRole == 5u) {
    if (isTransparentLineart || u_backHeadFillColor.a < (3.5 / 255.0)) discard;
    c = vec4(u_backHeadFillColor.rgb * u_backHeadFillColor.a, u_backHeadFillColor.a);
  } else if ((v_faceRole == 1u || v_faceRole == 2u) && u_hasFaceAuxAtlas > 0.5 && !isSunglasses) {
    vec4 eyeBox = (v_faceRole == 1u) ? u_eyeBoxL : u_eyeBoxR;
    if (eyeBox.z > 1e-4 && eyeBox.w > 1e-4) {
      vec2 localEyeUV = (v_uv - eyeBox.xy) * eyeBox.zw + 0.5;
      if (all(greaterThanEqual(localEyeUV, vec2(0.0))) && all(lessThanEqual(localEyeUV, vec2(1.0)))) {
        vec4 sclRect = (v_faceRole == 1u) ? u_eyeScleraAtlasRect[0] : u_eyeScleraAtlasRect[1];
        vec4 irisRect = (v_faceRole == 1u) ? u_eyeIrisAtlasRect[0] : u_eyeIrisAtlasRect[1];
        vec4 sclCol = vec4(0.0);
        if (!isTransparentLineart && hasScleraTiles && sclRect.z > 0.0 && sclRect.w > 0.0) {
          sclCol = texture(u_faceAuxAtlas, sclRect.xy + clamp(localEyeUV, 0.0, 1.0) * sclRect.zw);
        }
        vec2 shiftedUV = v_uv - u_gazeShiftUV.xy;
        vec2 localIris = ((shiftedUV - eyeBox.xy) * eyeBox.zw) / max(vec2(0.25), u_gazeShiftUV.zw) + 0.5;
        vec4 irisCol = vec4(0.0);
        if (irisRect.z > 0.0 && irisRect.w > 0.0 && all(greaterThanEqual(localIris, vec2(0.0))) && all(lessThanEqual(localIris, vec2(1.0)))) {
          irisCol = texture(u_faceAuxAtlas, irisRect.xy + localIris * irisRect.zw);
        }
        c = irisCol + sclCol * (1.0 - irisCol.a);
      }
    }
  } else if (v_faceRole == 3u) {
    if (u_faceMetaInt.z == 2u) discard;
    if (u_hasFaceAuxAtlas > 0.5 && u_mouthCavAtlasRect.z > 0.0 && u_mouthCavAtlasRect.w > 0.0 && u_mouthBox.z > 1e-4 && u_mouthBox.w > 1e-4) {
      vec2 localMouthUV = (v_uv - u_mouthBox.xy) * u_mouthBox.zw + 0.5;
      c = texture(u_faceAuxAtlas, u_mouthCavAtlasRect.xy + clamp(localMouthUV, 0.0, 1.0) * u_mouthCavAtlasRect.zw);
    }
  }

  if (c.a < (3.5 / 255.0)) discard;

  vec3 rawN = isRigidMechanical ? vec3(0.0, 0.0, 1.0) : (texture(u_normalTex, v_uv).rgb * 2.0 - 1.0);
  float det = v_jacobian.x * v_jacobian.w - v_jacobian.y * v_jacobian.z;
  float sgn = det < 0.0 ? -1.0 : 1.0;
  float rx = sgn * (v_jacobian.w * rawN.x - v_jacobian.z * rawN.y);
  float ry = sgn * (-v_jacobian.y * rawN.x + v_jacobian.x * rawN.y);
  float rz = rawN.z * max(0.25, sqrt(abs(det) > 1e-8 ? abs(det) : 1.0));
  float nLenSq = rx * rx + ry * ry + rz * rz;
  vec3 n = nLenSq > 1e-6 ? (vec3(rx, ry, rz) * inversesqrt(nLenSq)) : vec3(0.0, 0.0, 1.0);
  if (u_hasMirror > 0.5) n.x = -n.x;

  float sh = clamp(v_shade, 0.72, 1.12);
  vec3 rgb = clamp((c.rgb / max(1e-4, c.a)) * sh, 0.0, 1.0);

  if (u_klausActive > 0.5) {
    float lLenSq = dot(u_lightDir.xyz, u_lightDir.xyz);
    vec3 lightDir = lLenSq > 1e-6 ? (u_lightDir.xyz * inversesqrt(lLenSq)) : vec3(0.0, 0.0, 1.0);
    float ndl = dot(n, lightDir);
    if (ndl < 0.22) {
      float t = clamp((0.22 - ndl) * 2.1, 0.0, 1.0) * u_shadowTint.a;
      rgb = mix(rgb, u_shadowTint.rgb, t);
    }
    float edge = 1.0 - max(0.0, n.z);
    float litEdge = max(0.0, n.x * lightDir.x + n.y * lightDir.y + 0.25);
    float rim = edge * edge * litEdge;
    if (rim > 0.04) {
      rgb = clamp(rgb + u_rimColor * rim, 0.0, 1.0);
    }
  }

  if (u_useSoftKnee > 0.5) {
    rgb = reinhardSoftKnee(rgb);
  }

  o_fgColor = vec4(rgb * c.a, c.a);
  o_fgMeta = vec4(
    n.x * 0.5 + 0.5,
    n.y * 0.5 + 0.5,
    clamp(v_reliefMeta.x, 0.0, 1.0),
    float(v_regionId & 255u) / 255.0
  );

  // RT_Vel companded with V_max = SMEAR_SPEC.MAX_VEL_PX (160.0 px)
  float vmax = ${SMEAR_SPEC.MAX_VEL_PX.toFixed(1)};
  float vx = v_velPx.x;
  float vy = v_velPx.y;
  float cx = 0.5 + 0.5 * sign(vx) * sqrt(min(1.0, abs(vx) / vmax));
  float cy = 0.5 + 0.5 * sign(vy) * sqrt(min(1.0, abs(vy) / vmax));
  float vmag = clamp(length(v_velPx) / vmax, 0.0, 1.0);
  o_vel = vec4(cx, cy, vmag, c.a);
}
`;

export const VERT_SMEAR_QUAD_ES300_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_quad;
out vec2 v_quadUv;

void main() {
  v_quadUv = a_quad * 0.5 + 0.5;
  gl_Position = vec4(a_quad, 0.0, 1.0);
}
`;

export const FRAG_TILE_MAX_16X16_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D u_actorVelTex; // UNIT 1 (RT_Vel)

in vec2 v_quadUv;
out vec4 fragColor;

vec2 uncompandVel(vec2 enc) {
  vec2 d = (enc - 0.5) * 2.0;
  return sign(d) * (d * d) * ${SMEAR_SPEC.MAX_VEL_PX.toFixed(1)};
}

void main() {
  ivec2 srcSz = max(ivec2(1), textureSize(u_actorVelTex, 0));
  ivec2 tileBase = ivec2(floor(gl_FragCoord.xy)) * 16;
  vec4 best = vec4(0.5, 0.5, 0.0, 0.0);
  float bestLenSq = -1.0;

  for (int dy = 0; dy < 16; dy++) {
    int sy = tileBase.y + dy;
    if (sy >= srcSz.y) break;
    for (int dx = 0; dx < 16; dx++) {
      int sx = tileBase.x + dx;
      if (sx >= srcSz.x) break;
      vec4 s = texelFetch(u_actorVelTex, ivec2(sx, sy), 0);
      if (s.a <= (3.5 / 255.0) && s.b <= 1e-4) continue;
      vec2 v = uncompandVel(s.rg);
      float lenSq = dot(v, v);
      if (lenSq > bestLenSq) {
        bestLenSq = lenSq;
        best = s;
      }
    }
  }

  fragColor = best;
}
`;

export const FRAG_TILE_DILATE_3X3_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D u_tileMaxVelTex; // UNIT 1

in vec2 v_quadUv;
out vec4 fragColor;

vec2 uncompandVel(vec2 enc) {
  vec2 d = (enc - 0.5) * 2.0;
  return sign(d) * (d * d) * ${SMEAR_SPEC.MAX_VEL_PX.toFixed(1)};
}

void main() {
  ivec2 tileSz = max(ivec2(1), textureSize(u_tileMaxVelTex, 0));
  ivec2 center = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), tileSz - ivec2(1));
  vec4 best = texelFetch(u_tileMaxVelTex, center, 0);
  vec2 bestV = uncompandVel(best.rg);
  float bestLenSq = dot(bestV, bestV);

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) continue;
      ivec2 p = clamp(center + ivec2(dx, dy), ivec2(0), tileSz - ivec2(1));
      vec4 s = texelFetch(u_tileMaxVelTex, p, 0);
      vec2 v = uncompandVel(s.rg);
      float lenSq = dot(v, v);
      if (lenSq > bestLenSq) {
        bestLenSq = lenSq;
        best = s;
      }
    }
  }

  fragColor = best;
}
`;

export const FRAG_SMEAR_COMPOSITE_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D u_actorBaseColorTex; // UNIT 0 (FBO_FG_Color)
uniform sampler2D u_tileMaxVelTex;     // UNIT 1 (dilated Tile-Max or RT_Vel)
uniform float u_smearEnv;
uniform float u_velThresholdPx;

in vec2 v_quadUv;
out vec4 fragColor;

vec2 uncompandVel(vec2 enc) {
  vec2 d = (enc - 0.5) * 2.0;
  return sign(d) * (d * d) * ${SMEAR_SPEC.MAX_VEL_PX.toFixed(1)};
}

void main() {
  vec4 centerCol = texture(u_actorBaseColorTex, v_quadUv);
  if (u_smearEnv <= 0.001) {
    fragColor = centerCol;
    return;
  }

  vec4 velSample = texture(u_tileMaxVelTex, v_quadUv);
  vec2 velPx = uncompandVel(velSample.rg);
  float speedPx = length(velPx);
  float minThresh = max(${SMEAR_SPEC.VEL_THRESH_MIN_PX.toFixed(1)}, u_velThresholdPx);
  if (speedPx < minThresh) {
    fragColor = centerCol;
    return;
  }

  vec2 texSz = vec2(max(ivec2(1), textureSize(u_actorBaseColorTex, 0)));
  vec2 velDir = velPx / max(1e-4, speedPx);
  float streakLenPx = min(${SMEAR_SPEC.MAX_VEL_PX.toFixed(1)}, speedPx) * clamp(u_smearEnv, 0.0, 1.0);
  float gStreak = fract(sin(dot(floor(gl_FragCoord.xy), vec2(12.9898, 78.233))) * 43758.5453);
  float jitter = 0.85 + 0.30 * gStreak;

  vec4 accum = centerCol * 1.4;
  float wSum = 1.4;
  const int K_TAPS = ${SMEAR_SPEC.TAPS_GPU}; // K = 7 GPU taps
  for (int i = 1; i < K_TAPS; i++) {
    float t = float(i) / float(K_TAPS - 1);
    vec2 offsetUv = (-velDir * (t * streakLenPx * jitter)) / texSz;
    vec4 tap = texture(u_actorBaseColorTex, clamp(v_quadUv + offsetUv, vec2(0.0), vec2(1.0)));
    float w = (1.0 - t * 0.72) * (0.35 + 0.65 * step(0.015, tap.a));
    accum += tap * w;
    wSum += w;
  }

  vec4 outCol = accum / max(1e-4, wSum);
  outCol.rgb = min(outCol.rgb, vec3(outCol.a));
  fragColor = outCol;
}
`;

export const FRAG_PASS2A_PUDDLE_REFL_ES300_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;

uniform sampler2D u_bgPlaneAtlas; // UNIT 0
uniform sampler2D u_fgColorTex;   // UNIT 1
uniform float u_puddleY;
uniform float u_reflOpacity;

in vec2 v_quadUv;
out vec4 fragColor;

void main() {
  float dy = max(0.0, v_quadUv.y - u_puddleY);
  vec2 reflUv = vec2(v_quadUv.x, clamp(u_puddleY - dy, 0.0, 1.0));
  vec4 fgRefl = texture(u_fgColorTex, reflUv);
  vec4 bgRefl = texture(u_bgPlaneAtlas, reflUv);
  vec4 refl = fgRefl + bgRefl * (1.0 - fgRefl.a);
  float fade = clamp(1.0 - dy * 2.2, 0.0, 1.0) * clamp(u_reflOpacity, 0.0, 1.0);
  fragColor = vec4(refl.rgb * fade, refl.a * fade);
}
`;

export const FRAG_PASS2C_SHADOW_APPLY_ES300_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;

uniform sampler2D u_fgColorTex;         // UNIT 0
uniform sampler2D u_practicalShadowTex; // UNIT 1

in vec2 v_quadUv;
out vec4 fragColor;

void main() {
  vec4 fg = texture(u_fgColorTex, v_quadUv);
  if (fg.a < (3.5 / 255.0)) {
    fragColor = vec4(0.0);
    return;
  }
  vec2 sh = texture(u_practicalShadowTex, v_quadUv).rg;
  float litFactor = clamp(sh.g, 0.35, 1.0);
  fragColor = vec4(min(fg.rgb * litFactor, vec3(fg.a)), fg.a);
}
`;

// ============================================================================
// WebGL2 Renderer State, Cooldown Backoff & Context-Loss Recovery (`contextEpoch`)
// ============================================================================

interface KlausUniformLocations {
  uTex: WebGLUniformLocation | null;
  uNormalTex: WebGLUniformLocation | null;
  uFaceAuxAtlas: WebGLUniformLocation | null;
  uHasFaceAuxAtlas: WebGLUniformLocation | null;
  uKlausActive: WebGLUniformLocation | null;
  uHasMirror: WebGLUniformLocation | null;
  uRimColor: WebGLUniformLocation | null;
  uShadowTint: WebGLUniformLocation | null;
}

interface GlEpochResources {
  gpuSkinProg: WebGLProgram;
  dynMeshProg: WebGLProgram;
  socketProg: WebGLProgram;
  compProg: WebGLProgram;

  uboRing: WebGLBuffer;
  uboLayout: UboRingSlotLayout;
  uboRingCursor: number;
  uboDrawsInFrame: number;
  uboLastFrameId: number;

  quadVbo: WebGLBuffer;
  quadVao: WebGLVertexArrayObject;

  dynVbo: WebGLBuffer;
  dynVboCapBytes: number;
  dynIbo: WebGLBuffer;
  dynIboCapBytes: number;
  dynVao: WebGLVertexArrayObject;
  filterIbo?: WebGLBuffer | null;

  neutralNormalTex: WebGLTexture;
  dummyFaceMorphTex: WebGLTexture;
  dummyBoneTex: WebGLTexture;
  dummyFaceAuxTex: WebGLTexture;
  boneTex: WebGLTexture;
  boneTexW: number;
  boneTexH: number;

  msaaSamples: number;
  msaaFbo: WebGLFramebuffer | null;
  msaaColorRbo: WebGLRenderbuffer | null;
  resolveFbo: WebGLFramebuffer;
  resolveTex: WebGLTexture;
  fboAllocW: number;
  fboAllocH: number;

  skinU: {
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
    uFaceMorphTex: WebGLUniformLocation | null;
    uBoneTex: WebGLUniformLocation | null;
    uShoulderPivots: WebGLUniformLocation | null;
    uHeadParallax: WebGLUniformLocation | null;
    uHatFollowPx: WebGLUniformLocation | null;
    klaus: KlausUniformLocations;
  };
  dynU: {
    uFboView: WebGLUniformLocation | null;
    uFboScale: WebGLUniformLocation | null;
    klaus: KlausUniformLocations;
  };
  sockU: {
    uOrigin: WebGLUniformLocation | null;
    uFboView: WebGLUniformLocation | null;
    uFboScale: WebGLUniformLocation | null;
    uHasMirror: WebGLUniformLocation | null;
    uMirrorAxisX: WebGLUniformLocation | null;
    klaus: KlausUniformLocations;
  };
  compU: {
    uFboTex: WebGLUniformLocation | null;
    uViewSize: WebGLUniformLocation | null;
    uUseHalo: WebGLUniformLocation | null;
    uHaloColor: WebGLUniformLocation | null;
    uHaloOpacity: WebGLUniformLocation | null;
  };
  sceneGraph: SceneGraphPassResources | null;
}

interface WebGL2RendererMasterState {
  canvas: HTMLCanvasElement;
  gl: WebGL2RenderingContext;
  contextLost: boolean;
  contextEpoch: number;
  frameCounter: number;
  res: GlEpochResources | null;
}

let _masterState: WebGL2RendererMasterState | null = null;
let _webgl2ApiMissing = false;
let _glFailCount = 0;
let _glRetryAfterMs = 0;
let _visibilityHookInstalled = false;
let _idleTrimTimer: ReturnType<typeof setTimeout> | null = null;

const _boneUboScratchF32 = new Float32Array(BONE_BLOCK_FLOATS);
const _prevBoneUboScratchF32 = new Float32Array(BONE_BLOCK_FLOATS);
const _sceneOpticsScratchF32 = new Float32Array(SCENE_OPTICS_BLOCK_FLOATS);
const _facialFrameScratchF32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
const _facialFrameScratchU32 = new Uint32Array(
  _facialFrameScratchF32.buffer,
  _facialFrameScratchF32.byteOffset,
  FACIAL_FRAME_BLOCK_FLOATS
);
const _practicalLightsScratchF32 = new Float32Array(PRACTICAL_LIGHTS_BLOCK_FLOATS);
const DEFAULT_PRACTICAL_LIGHTS_INPUT: PracticalLightsBlockInput = {
  tier: 2,
  emitters: null,
};

interface ActorSmearPrevEntry {
  actorId: string;
  shotId: string;
  hasMirror: boolean;
  prevBones: GpuBoneTransform2D[];
}
const _actorSmearPrevMap = new Map<string, ActorSmearPrevEntry>();
const _sceneGraphSmearPrevMap = new Map<string, ActorSmearPrevEntry>();

let _boneTexScratchF32 = new Float32Array(128 * BONE_FLOATS_PER_BONE);
const _polarScratch: PolarBoneDecomposition2D = { sx: 1, sy: 1, theta: 0 };
const _polarShearScratch: PolarShearBone2D = {
  pxx: 1,
  pxy: 0,
  pyy: 1,
  theta: 0,
  restOx: 0,
  restOy: 0,
};
const _klausScratch: ResolvedKlausLightParams = {
  lx: 0,
  ly: 0,
  lz: 1,
  rimColorR: 0,
  rimColorG: 0,
  rimColorB: 0,
  shadowR: 1,
  shadowG: 1,
  shadowB: 1,
  shadowStrength: 0,
};
let _dynInterleavedF32 = new Float32Array(2048 * DYN_VERTEX_FLOATS);
const _dynCorOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _dynShOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };

function isDocumentHiddenSafe(): boolean {
  try {
    return typeof document !== 'undefined' && document.visibilityState === 'hidden';
  } catch {
    return false;
  }
}

function ensureRendererVisibilityListener(): void {
  if (_visibilityHookInstalled || typeof document === 'undefined') return;
  if (typeof document.addEventListener !== 'function') return;
  _visibilityHookInstalled = true;
  document.addEventListener(
    'visibilitychange',
    () => {
      if (!isDocumentHiddenSafe()) {
        _glFailCount = 0;
        _glRetryAfterMs = 0;
      }
    },
    false
  );
}

function recordGlInitFailure(): void {
  if (isDocumentHiddenSafe()) {
    // Hidden-tab failure MUST NOT increment exponential failure count
    _glRetryAfterMs = Date.now() + WEBGL2_RETRY_BASE_MS;
    return;
  }
  _glFailCount += 1;
  _glRetryAfterMs = Date.now() + computeWebGL2RetryCooldownMs(_glFailCount);
}

function clearGlCooldown(): void {
  _glFailCount = 0;
  _glRetryAfterMs = 0;
}

function scheduleIdleVramTrim(): void {
  if (_idleTrimTimer !== null) {
    clearTimeout(_idleTrimTimer);
  }
  _idleTrimTimer = setTimeout(() => {
    _idleTrimTimer = null;
    trimWebGLIdleBuffers(0);
  }, IDLE_VRAM_TRIM_MS);
  (_idleTrimTimer as unknown as { unref?: () => void })?.unref?.();
}

/**
 * Releases idle per-character GPU handles (`texColor`, `texNormal`, `texSocketAtlas`, VBOs, IBOs, VAOs).
 * - Default `maxIdleMs = 2500` frees handles unused for `>= 2500 ms` (and schedules a sweep if newer handles remain).
 * - `trimWebGLIdleBuffers(0)` immediately purges 100% of cached character GPU handles (`VETO-S3-11`, `VETO-S2-12`).
 */
export function trimWebGLIdleBuffers(maxIdleMs = 2500): number {
  if (maxIdleMs <= 0 && _idleTrimTimer !== null) {
    clearTimeout(_idleTrimTimer);
    _idleTrimTimer = null;
  }
  const freed = trimIdleGpuCharacterHandlesByAgeMs(maxIdleMs);
  if (maxIdleMs > 0 && _idleTrimTimer === null && getActiveGpuCharacterHandleCount() > 0) {
    scheduleIdleVramTrim();
  }
  return freed;
}

/**
 * Shrinks pooled MSAA/resolve FBO attachments, scene-graph Pass 1–4 MRTs (`FBO_FG_Color`,
 * `FBO_FG_Meta`, `RT_Vel`, `worldReflTex`, `texPracticalShadows`, `FBO_FG_Shadowed`,
 * `FBO_BG_Sharp`, `BG_Mip`, `FBO_SceneLit`) & shared offscreen WebGL2 canvas dimensions
 * when leaving 3D/skinned modes or purging an authenticated session, without destroying the
 * single shared WebGL2 context (`SINIF-A`).
 */
export function shrinkWebGLMasterBuffersFor2DMode(): void {
  disposeAllSceneGraphPassResources();
  const state = _masterState;
  if (!state) return;
  const { gl, res, canvas } = state;
  if (!res || state.contextLost || gl.isContextLost()) return;
  if (res.filterIbo) {
    try {
      gl.deleteBuffer(res.filterIbo);
    } catch {
      // Ignore context-loss cleanup exceptions
    }
    res.filterIbo = null;
  }
  if (res.sceneGraph) {
    disposeSceneGraphPassResources(gl, res.sceneGraph);
    res.sceneGraph = null;
  }
  if (res.fboAllocW <= 64 && res.fboAllocH <= 64 && canvas.width <= 64 && canvas.height <= 64) {
    return;
  }
  try {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, res.resolveTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 64, 64, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    if (res.msaaSamples >= 2 && res.msaaColorRbo) {
      gl.bindRenderbuffer(gl.RENDERBUFFER, res.msaaColorRbo);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, res.msaaSamples, gl.RGBA8, 64, 64);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    }
    res.fboAllocW = 64;
    res.fboAllocH = 64;
    canvas.width = 64;
    canvas.height = 64;
  } catch {
    // Ignore driver resize errors during context transition
  }
}

// Register canonical session & canvas purge hooks so logout/account switch immediately zeroes shared GPU pools (`VETO-S2-12`)
scopeEpochGuard.registerSessionPurgeHook(() => {
  _actorSmearPrevMap.clear();
  _sceneGraphSmearPrevMap.clear();
  trimWebGLIdleBuffers(0);
  shrinkWebGLMasterBuffersFor2DMode();
});

scopeEpochGuard.registerCanvasPurgeHook(() => {
  _actorSmearPrevMap.clear();
  _sceneGraphSmearPrevMap.clear();
  disposeAllSceneGraphPassResources();
});

export function resetWebGL2RendererForTests(): void {
  if (_idleTrimTimer !== null) {
    clearTimeout(_idleTrimTimer);
    _idleTrimTimer = null;
  }
  _actorSmearPrevMap.clear();
  _sceneGraphSmearPrevMap.clear();
  if (_masterState?.res?.filterIbo && !_masterState.contextLost) {
    try {
      if (!_masterState.gl.isContextLost()) {
        _masterState.gl.deleteBuffer(_masterState.res.filterIbo);
      }
    } catch {
      // Ignore context-loss cleanup exceptions
    }
    _masterState.res.filterIbo = null;
  }
  disposeAllSceneGraphPassResources();
  trimWebGLIdleBuffers(0);
  _webgl2ApiMissing = false;
  clearGlCooldown();
}

function compileEs300Shader(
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

function bindUboBlocks(gl: WebGL2RenderingContext, prog: WebGLProgram): void {
  if (
    typeof gl.getUniformBlockIndex !== 'function' ||
    typeof gl.uniformBlockBinding !== 'function'
  ) {
    return;
  }
  const invalid = gl.INVALID_INDEX ?? 0xffffffff;
  const b0 = gl.getUniformBlockIndex(prog, 'BoneBlock');
  if (b0 !== invalid) gl.uniformBlockBinding(prog, b0, BONE_UBO_BINDING);
  const b1 = gl.getUniformBlockIndex(prog, 'PrevBoneBlock');
  if (b1 !== invalid) gl.uniformBlockBinding(prog, b1, PREV_BONE_UBO_BINDING);
  const b2 = gl.getUniformBlockIndex(prog, 'SceneOpticsBlock');
  if (b2 !== invalid) gl.uniformBlockBinding(prog, b2, SCENE_OPTICS_UBO_BINDING);
  const b3 = gl.getUniformBlockIndex(prog, 'FacialFrameBlock');
  if (b3 !== invalid) gl.uniformBlockBinding(prog, b3, FACIAL_FRAME_UBO_BINDING);
  const b4 = gl.getUniformBlockIndex(prog, 'PracticalLightsBlock');
  if (b4 !== invalid) gl.uniformBlockBinding(prog, b4, PRACTICAL_LIGHTS_UBO_BINDING);
}

function linkEs300Program(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string,
  bindUbos: boolean
): WebGLProgram | null {
  const vs = compileEs300Shader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileEs300Shader(gl, gl.FRAGMENT_SHADER, fsSrc);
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
  if (bindUbos) {
    bindUboBlocks(gl, prog);
  }
  return prog;
}

function queryKlausUniforms(
  gl: WebGL2RenderingContext,
  prog: WebGLProgram
): KlausUniformLocations {
  return {
    uTex: gl.getUniformLocation(prog, 'u_tex'),
    uNormalTex: gl.getUniformLocation(prog, 'u_normalTex'),
    uFaceAuxAtlas: gl.getUniformLocation(prog, 'u_faceAuxAtlas'),
    uHasFaceAuxAtlas: gl.getUniformLocation(prog, 'u_hasFaceAuxAtlas'),
    uKlausActive: gl.getUniformLocation(prog, 'u_klausActive'),
    uHasMirror: gl.getUniformLocation(prog, 'u_hasMirror'),
    uRimColor: gl.getUniformLocation(prog, 'u_rimColor'),
    uShadowTint: gl.getUniformLocation(prog, 'u_shadowTint'),
  };
}

function destroyPartialEpochResources(
  gl: WebGL2RenderingContext,
  partial: {
    gpuSkinProg?: WebGLProgram | null;
    dynMeshProg?: WebGLProgram | null;
    socketProg?: WebGLProgram | null;
    compProg?: WebGLProgram | null;
    uboRing?: WebGLBuffer | null;
    quadVbo?: WebGLBuffer | null;
    quadVao?: WebGLVertexArrayObject | null;
    dynVbo?: WebGLBuffer | null;
    dynIbo?: WebGLBuffer | null;
    dynVao?: WebGLVertexArrayObject | null;
    filterIbo?: WebGLBuffer | null;
    neutralNormalTex?: WebGLTexture | null;
    dummyFaceMorphTex?: WebGLTexture | null;
    dummyBoneTex?: WebGLTexture | null;
    dummyFaceAuxTex?: WebGLTexture | null;
    boneTex?: WebGLTexture | null;
    msaaFbo?: WebGLFramebuffer | null;
    msaaColorRbo?: WebGLRenderbuffer | null;
    resolveFbo?: WebGLFramebuffer | null;
    resolveTex?: WebGLTexture | null;
  }
): void {
  try {
    if (gl.isContextLost()) return;
    if (partial.quadVao) gl.deleteVertexArray(partial.quadVao);
    if (partial.dynVao) gl.deleteVertexArray(partial.dynVao);
    if (partial.uboRing) gl.deleteBuffer(partial.uboRing);
    if (partial.quadVbo) gl.deleteBuffer(partial.quadVbo);
    if (partial.dynVbo) gl.deleteBuffer(partial.dynVbo);
    if (partial.dynIbo) gl.deleteBuffer(partial.dynIbo);
    if (partial.filterIbo) gl.deleteBuffer(partial.filterIbo);
    if (partial.msaaFbo) gl.deleteFramebuffer(partial.msaaFbo);
    if (partial.msaaColorRbo) gl.deleteRenderbuffer(partial.msaaColorRbo);
    if (partial.resolveFbo) gl.deleteFramebuffer(partial.resolveFbo);
    if (partial.neutralNormalTex) gl.deleteTexture(partial.neutralNormalTex);
    if (partial.dummyFaceMorphTex) gl.deleteTexture(partial.dummyFaceMorphTex);
    if (partial.dummyBoneTex) gl.deleteTexture(partial.dummyBoneTex);
    if (partial.dummyFaceAuxTex) gl.deleteTexture(partial.dummyFaceAuxTex);
    if (partial.boneTex) gl.deleteTexture(partial.boneTex);
    if (partial.resolveTex) gl.deleteTexture(partial.resolveTex);
    if (partial.gpuSkinProg) gl.deleteProgram(partial.gpuSkinProg);
    if (partial.dynMeshProg) gl.deleteProgram(partial.dynMeshProg);
    if (partial.socketProg) gl.deleteProgram(partial.socketProg);
    if (partial.compProg) gl.deleteProgram(partial.compProg);
  } catch {
    // Ignore context-loss cleanup exceptions
  }
}

function buildEpochResources(gl: WebGL2RenderingContext): GlEpochResources | null {
  if (gl.isContextLost()) return null;

  // Drain any stale GL error flags prior to health check
  try {
    gl.getError();
  } catch {
    return null;
  }

  // WebGL2 generic integer attribute initialization:
  // Initialize generic integer attributes (especially GPU_SKIN_ATTR.JOINTS2 loc 10 and FACE_META loc 8)
  // to avoid GL_INVALID_OPERATION 1282 when drawing shaders expecting integer attributes with disabled arrays.
  if (typeof gl.vertexAttribI4ui === 'function') {
    gl.vertexAttribI4ui(GPU_SKIN_ATTR.JOINTS2, 0, 0, 0, 0);
    gl.vertexAttribI4ui(GPU_SKIN_ATTR.FACE_META, 0, 0, 0, 0);
    gl.vertexAttribI4ui(GPU_SKIN_ATTR.JOINTS, 0, 0, 0, 0);
    gl.vertexAttribI4ui(GPU_SKIN_ATTR.REGION_FLAGS, 0, 0, 0, 0);
  }
  if (typeof gl.vertexAttrib4f === 'function') {
    gl.vertexAttrib4f(GPU_SKIN_ATTR.WEIGHTS2, 0, 0, 0, 0);
  }

  const gpuSkinProg = linkEs300Program(gl, VERT_GPU_SKIN_ES300_SRC, FRAG_MESH_ES300_SRC, true);
  const dynMeshProg = linkEs300Program(gl, VERT_DYN_MESH_ES300_SRC, FRAG_MESH_ES300_SRC, true);
  const socketProg = linkEs300Program(gl, VERT_SOCKET_ES300_SRC, FRAG_MESH_ES300_SRC, true);
  const compProg = linkEs300Program(
    gl,
    VERT_COMPOSITE_ES300_SRC,
    FRAG_COMPOSITE_ES300_SRC,
    false
  );

  if (!gpuSkinProg || !dynMeshProg || !socketProg || !compProg) {
    destroyPartialEpochResources(gl, { gpuSkinProg, dynMeshProg, socketProg, compProg });
    return null;
  }

  const uboRing = gl.createBuffer();
  const quadVbo = gl.createBuffer();
  const quadVao = gl.createVertexArray();
  const dynVbo = gl.createBuffer();
  const dynIbo = gl.createBuffer();
  const dynVao = gl.createVertexArray();
  const neutralNormalTex = gl.createTexture();
  const dummyFaceMorphTex = gl.createTexture();
  const dummyBoneTex = gl.createTexture();
  const dummyFaceAuxTex = gl.createTexture();
  const boneTex = gl.createTexture();
  const resolveFbo = gl.createFramebuffer();
  const resolveTex = gl.createTexture();

  if (
    !uboRing ||
    !quadVbo ||
    !quadVao ||
    !dynVbo ||
    !dynIbo ||
    !dynVao ||
    !neutralNormalTex ||
    !dummyFaceMorphTex ||
    !dummyBoneTex ||
    !dummyFaceAuxTex ||
    !boneTex ||
    !resolveFbo ||
    !resolveTex
  ) {
    destroyPartialEpochResources(gl, {
      gpuSkinProg,
      dynMeshProg,
      socketProg,
      compProg,
      uboRing,
      quadVbo,
      quadVao,
      dynVbo,
      dynIbo,
      dynVao,
      neutralNormalTex,
      dummyFaceMorphTex,
      dummyBoneTex,
      dummyFaceAuxTex,
      boneTex,
      resolveFbo,
      resolveTex,
    });
    return null;
  }

  try {
    const alignParam =
      gl.getParameter(
        (gl as unknown as { UNIFORM_BUFFER_OFFSET_ALIGNMENT?: number })
          .UNIFORM_BUFFER_OFFSET_ALIGNMENT ?? GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT
      ) ?? 256;
    const uboLayout = computeTbdrUboRingLayout(Number(alignParam));

    // Initialize 4-slot TBDR UBO ring (`b0..b4`)
    gl.bindBuffer(gl.UNIFORM_BUFFER, uboRing);
    gl.bufferData(gl.UNIFORM_BUFFER, uboLayout.totalBytes, gl.DYNAMIC_DRAW);
    if (typeof gl.bindBufferRange === 'function') {
      gl.bindBufferRange(gl.UNIFORM_BUFFER, BONE_UBO_BINDING, uboRing, uboLayout.offB0, BONE_BLOCK_BYTES);
      gl.bindBufferRange(
        gl.UNIFORM_BUFFER,
        PREV_BONE_UBO_BINDING,
        uboRing,
        uboLayout.offB1,
        PREV_BONE_BLOCK_BYTES
      );
      gl.bindBufferRange(
        gl.UNIFORM_BUFFER,
        SCENE_OPTICS_UBO_BINDING,
        uboRing,
        uboLayout.offB2,
        SCENE_OPTICS_BLOCK_BYTES
      );
      gl.bindBufferRange(
        gl.UNIFORM_BUFFER,
        FACIAL_FRAME_UBO_BINDING,
        uboRing,
        uboLayout.offB3,
        FACIAL_FRAME_BLOCK_BYTES
      );
      gl.bindBufferRange(
        gl.UNIFORM_BUFFER,
        PRACTICAL_LIGHTS_UBO_BINDING,
        uboRing,
        uboLayout.offB4,
        PRACTICAL_LIGHTS_BLOCK_BYTES
      );
    } else {
      gl.bindBufferBase(gl.UNIFORM_BUFFER, BONE_UBO_BINDING, uboRing);
    }
    gl.bindBuffer(gl.UNIFORM_BUFFER, null);

    // Fullscreen quad VAO
    gl.bindVertexArray(quadVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.bindVertexArray(null);

    // Dynamic mesh VAO (`renderConformingMeshWebGL` with `gl.bufferSubData`)
    const initDynVerts = 2048;
    const initDynCapBytes = initDynVerts * DYN_VERTEX_BYTES;
    const initDynIboBytes = 8192 * 2;
    gl.bindVertexArray(dynVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, dynVbo);
    gl.bufferData(gl.ARRAY_BUFFER, initDynCapBytes, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, DYN_VERTEX_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, DYN_VERTEX_BYTES, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, DYN_VERTEX_BYTES, 16);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, DYN_VERTEX_BYTES, 20);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, dynIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, initDynIboBytes, gl.DYNAMIC_DRAW);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    // 1x1 neutral normal texture `[128, 128, 255, 255]` for flat-normal socket pass
    gl.bindTexture(gl.TEXTURE_2D, neutralNormalTex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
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
      new Uint8Array([128, 128, 255, 255])
    );

    // 1x1 dummy FaceMorphTex (RGBA16F, NEAREST) for unbound frames
    const rgba16f = (gl as unknown as { RGBA16F?: number }).RGBA16F ?? GL_RGBA16F;
    gl.bindTexture(gl.TEXTURE_2D, dummyFaceMorphTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, rgba16f, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(4));

    // 5x1 dummy BoneTex (RGBA32F, NEAREST) + dynamic boneTex
    const rgba32f = (gl as unknown as { RGBA32F?: number }).RGBA32F ?? GL_RGBA32F;
    for (const bt of [dummyBoneTex, boneTex]) {
      gl.bindTexture(gl.TEXTURE_2D, bt);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, rgba32f, 5, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(20));
    }

    // 1x1 dummy FaceAuxAtlas (RGBA8, LINEAR)
    gl.bindTexture(gl.TEXTURE_2D, dummyFaceAuxTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    gl.bindTexture(gl.TEXTURE_2D, null);

    const maxSamplesParam = Number(gl.getParameter(gl.MAX_SAMPLES) ?? 0) | 0;
    const msaaSamples = maxSamplesParam >= 4 ? 4 : maxSamplesParam >= 2 ? 2 : 0;
    const msaaFbo = msaaSamples >= 2 ? gl.createFramebuffer() : null;
    const msaaColorRbo = msaaSamples >= 2 ? gl.createRenderbuffer() : null;

    if (gl.isContextLost() || gl.getError() === gl.OUT_OF_MEMORY) {
      destroyPartialEpochResources(gl, {
        gpuSkinProg,
        dynMeshProg,
        socketProg,
        compProg,
        uboRing,
        quadVbo,
        quadVao,
        dynVbo,
        dynIbo,
        dynVao,
        neutralNormalTex,
        dummyFaceMorphTex,
        dummyBoneTex,
        dummyFaceAuxTex,
        boneTex,
        msaaFbo,
        msaaColorRbo,
        resolveFbo,
        resolveTex,
      });
      return null;
    }

    return {
      gpuSkinProg,
      dynMeshProg,
      socketProg,
      compProg,
      uboRing,
      uboLayout,
      uboRingCursor: 0,
      uboDrawsInFrame: 0,
      uboLastFrameId: -1,
      quadVbo,
      quadVao,
      dynVbo,
      dynVboCapBytes: initDynCapBytes,
      dynIbo,
      dynIboCapBytes: initDynIboBytes,
      dynVao,
      filterIbo: null,
      neutralNormalTex,
      dummyFaceMorphTex,
      dummyBoneTex,
      dummyFaceAuxTex,
      boneTex,
      boneTexW: 5,
      boneTexH: 1,
      msaaSamples: msaaFbo && msaaColorRbo ? msaaSamples : 0,
      msaaFbo,
      msaaColorRbo,
      resolveFbo,
      resolveTex,
      fboAllocW: 0,
      fboAllocH: 0,
      skinU: {
        uOrigin: gl.getUniformLocation(gpuSkinProg, 'u_origin'),
        uFboView: gl.getUniformLocation(gpuSkinProg, 'u_fboView'),
        uFboScale: gl.getUniformLocation(gpuSkinProg, 'u_fboScale'),
        uHasMirror: gl.getUniformLocation(gpuSkinProg, 'u_hasMirror'),
        uMirrorAxisX: gl.getUniformLocation(gpuSkinProg, 'u_mirrorAxisX'),
        uUseMirroredShade: gl.getUniformLocation(gpuSkinProg, 'u_useMirroredShade'),
        uIsReflection: gl.getUniformLocation(gpuSkinProg, 'u_isReflection'),
        uHasUntangle: gl.getUniformLocation(gpuSkinProg, 'u_hasUntangle'),
        uUseBoneTex: gl.getUniformLocation(gpuSkinProg, 'u_useBoneTex'),
        uBoneTexStride: gl.getUniformLocation(gpuSkinProg, 'u_boneTexStride'),
        uBoneRowBase: gl.getUniformLocation(gpuSkinProg, 'u_boneRowBase'),
        uUseK8: gl.getUniformLocation(gpuSkinProg, 'u_useK8'),
        uHasFaceMorphTex: gl.getUniformLocation(gpuSkinProg, 'u_hasFaceMorphTex'),
        uFaceMorphTex: gl.getUniformLocation(gpuSkinProg, 'u_faceMorphTex'),
        uBoneTex: gl.getUniformLocation(gpuSkinProg, 'u_boneTex'),
        uShoulderPivots: gl.getUniformLocation(gpuSkinProg, 'u_shoulderPivots'),
        uHeadParallax: gl.getUniformLocation(gpuSkinProg, 'u_headParallax'),
        uHatFollowPx: gl.getUniformLocation(gpuSkinProg, 'u_hatFollowPx'),
        klaus: queryKlausUniforms(gl, gpuSkinProg),
      },
      dynU: {
        uFboView: gl.getUniformLocation(dynMeshProg, 'u_fboView'),
        uFboScale: gl.getUniformLocation(dynMeshProg, 'u_fboScale'),
        klaus: queryKlausUniforms(gl, dynMeshProg),
      },
      sockU: {
        uOrigin: gl.getUniformLocation(socketProg, 'u_origin'),
        uFboView: gl.getUniformLocation(socketProg, 'u_fboView'),
        uFboScale: gl.getUniformLocation(socketProg, 'u_fboScale'),
        uHasMirror: gl.getUniformLocation(socketProg, 'u_hasMirror'),
        uMirrorAxisX: gl.getUniformLocation(socketProg, 'u_mirrorAxisX'),
        klaus: queryKlausUniforms(gl, socketProg),
      },
      compU: {
        uFboTex: gl.getUniformLocation(compProg, 'u_fboTex'),
        uViewSize: gl.getUniformLocation(compProg, 'u_viewSize'),
        uUseHalo: gl.getUniformLocation(compProg, 'u_useHalo'),
        uHaloColor: gl.getUniformLocation(compProg, 'u_haloColor'),
        uHaloOpacity: gl.getUniformLocation(compProg, 'u_haloOpacity'),
      },
      sceneGraph: null,
    };
  } catch {
    destroyPartialEpochResources(gl, {
      gpuSkinProg,
      dynMeshProg,
      socketProg,
      compProg,
      uboRing,
      quadVbo,
      quadVao,
      dynVbo,
      dynIbo,
      dynVao,
      neutralNormalTex,
      dummyFaceMorphTex,
      dummyBoneTex,
      dummyFaceAuxTex,
      boneTex,
      resolveFbo,
      resolveTex,
    });
    return null;
  }
}

function getReadyWebGL2State(): WebGL2RendererMasterState | null {
  if (typeof document === 'undefined') return null;

  // Permanent CPU fallback ONLY when the WebGL2 API genuinely does not exist in this runtime
  if (typeof WebGL2RenderingContext === 'undefined') {
    _webgl2ApiMissing = true;
    return null;
  }
  if (_webgl2ApiMissing) return null;

  ensureRendererVisibilityListener();

  if (!_masterState) {
    if (Date.now() < _glRetryAfterMs) {
      return null;
    }

    // Run 1x1 capability probe BEFORE creating `_masterState.gl` so `_masterState.gl` remains
    // the sole active renderer context (never clobbered by a subsequent probe context!).
    probeWebGL2Capabilities();

    try {
      const canvas = document.createElement('canvas');
      canvas.width = 512;
      canvas.height = 512;
      const gl = canvas.getContext('webgl2', {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
        powerPreference: 'high-performance',
      }) as WebGL2RenderingContext | null;

      if (!gl || gl.isContextLost()) {
        canvas.width = 0;
        canvas.height = 0;
        recordGlInitFailure();
        return null;
      }

      const initialRes = buildEpochResources(gl);
      if (!initialRes) {
        const lose = gl.getExtension('WEBGL_lose_context');
        lose?.loseContext();
        canvas.width = 0;
        canvas.height = 0;
        recordGlInitFailure();
        return null;
      }

      const master: WebGL2RendererMasterState = {
        canvas,
        gl,
        contextLost: false,
        contextEpoch: 1,
        frameCounter: 0,
        res: initialRes,
      };

      canvas.addEventListener(
        'webglcontextlost',
        (ev) => {
          ev.preventDefault();
          master.contextLost = true;
          master.res = null;
        },
        false
      );

      canvas.addEventListener(
        'webglcontextrestored',
        () => {
          if (master.gl.isContextLost()) {
            master.contextLost = true;
            master.res = null;
            return;
          }
          master.contextEpoch += 1;
          syncResourcePoolContextEpoch(master.contextEpoch);
          const rebuilt = buildEpochResources(master.gl);
          if (!rebuilt) {
            master.contextLost = false;
            master.res = null;
            recordGlInitFailure();
            return;
          }
          master.contextLost = false;
          master.res = rebuilt;
          clearGlCooldown();
        },
        false
      );

      syncResourcePoolContextEpoch(master.contextEpoch);
      clearGlCooldown();
      _masterState = master;
    } catch {
      recordGlInitFailure();
      return null;
    }
  }

  const state = _masterState;
  if (!state) return null;

  if (state.gl.isContextLost()) {
    state.contextLost = true;
    state.res = null;
    return null;
  }

  // Lazy recovery with exponential cooldown guard (`VETO-S1-09`: zero 60 FPS shader-compile spin!)
  if (state.contextLost || !state.res) {
    if (Date.now() < _glRetryAfterMs) {
      return null;
    }
    state.contextEpoch += 1;
    syncResourcePoolContextEpoch(state.contextEpoch);
    const rebuilt = buildEpochResources(state.gl);
    if (!rebuilt) {
      state.contextLost = false;
      state.res = null;
      recordGlInitFailure();
      return null;
    }
    state.contextLost = false;
    state.res = rebuilt;
    clearGlCooldown();
  }

  return state;
}

function ensurePooledFboCapacity(
  gl: WebGL2RenderingContext,
  res: GlEpochResources,
  reqW: number,
  reqH: number
): boolean {
  const clampedW = Math.min(MAX_POOLED_FBO_DIM, Math.max(64, reqW));
  const clampedH = Math.min(MAX_POOLED_FBO_DIM, Math.max(64, reqH));

  if (clampedW <= res.fboAllocW && clampedH <= res.fboAllocH) {
    return true;
  }

  const nextPow2 = (v: number): number => {
    let p = 256;
    while (p < v && p < MAX_POOLED_FBO_DIM) p <<= 1;
    return Math.min(MAX_POOLED_FBO_DIM, Math.max(p, v));
  };

  const allocW = Math.max(res.fboAllocW, nextPow2(clampedW));
  const allocH = Math.max(res.fboAllocH, nextPow2(clampedH));

  // Configure single-sample RGBA8 resolve texture FBO (`<= 1024 x 1024`)
  gl.bindTexture(gl.TEXTURE_2D, res.resolveTex);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA8,
    allocW,
    allocH,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    null
  );
  gl.bindFramebuffer(gl.FRAMEBUFFER, res.resolveFbo);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    gl.COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    res.resolveTex,
    0
  );
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return false;
  }

  // Configure MSAA renderbuffer FBO (`RGBA8 <= 1024 x 1024`)
  if (res.msaaSamples >= 2 && res.msaaFbo && res.msaaColorRbo) {
    gl.bindRenderbuffer(gl.RENDERBUFFER, res.msaaColorRbo);
    gl.renderbufferStorageMultisample(
      gl.RENDERBUFFER,
      res.msaaSamples,
      gl.RGBA8,
      allocW,
      allocH
    );
    gl.bindFramebuffer(gl.FRAMEBUFFER, res.msaaFbo);
    gl.framebufferRenderbuffer(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.RENDERBUFFER,
      res.msaaColorRbo
    );
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      // Gracefully fall back to single-sample resolveFbo if MSAA allocation fails
      res.msaaSamples = 0;
    }
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);
  }

  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  res.fboAllocW = allocW;
  res.fboAllocH = allocH;
  return true;
}

function packBoneArrayTo5Vec4(
  bones: readonly GpuBoneTransform2D[] | undefined,
  outF32: Float32Array,
  maxBones: number
): void {
  const count = bones ? Math.min(maxBones, bones.length) : 0;
  for (let b = 0; b < maxBones; b++) {
    const off = b * BONE_FLOATS_PER_BONE;
    const gb = b < count ? bones![b] : undefined;
    if (gb) {
      const pol = decomposeBonePolar2D(gb, _polarScratch);
      const ps = decomposeBonePolarShear2D(gb, pol.theta, _polarShearScratch);
      // slot 0: [m00, m01, m10, m11]
      outF32[off + 0] = gb.m00;
      outF32[off + 1] = gb.m01;
      outF32[off + 2] = gb.m10;
      outF32[off + 3] = gb.m11;
      // slot 1: [tx, ty, restOx, restOy]
      outF32[off + 4] = gb.tx;
      outF32[off + 5] = gb.ty;
      outF32[off + 6] = ps.restOx;
      outF32[off + 7] = ps.restOy;
      // slot 2: [pxx, pxy, pyy, thetaUnwrapped]
      outF32[off + 8] = ps.pxx;
      outF32[off + 9] = ps.pxy;
      outF32[off + 10] = ps.pyy;
      outF32[off + 11] = ps.theta;
      // slot 3: [sx, sy, bendDeltaRad, parentIdx]
      outF32[off + 12] = pol.sx;
      outF32[off + 13] = pol.sy;
      outF32[off + 14] = Number.isFinite(gb.rotRad) ? gb.rotRad : ps.theta;
      outF32[off + 15] = -1;
      // slot 4: [smearVx, smearVy, smearShear, smearTaper] (Faz 3)
      outF32[off + 16] = 0;
      outF32[off + 17] = 0;
      outF32[off + 18] = 0;
      outF32[off + 19] = 0;
    } else {
      outF32[off + 0] = 1;
      outF32[off + 1] = 0;
      outF32[off + 2] = 0;
      outF32[off + 3] = 1;

      outF32[off + 4] = 0;
      outF32[off + 5] = 0;
      outF32[off + 6] = 0;
      outF32[off + 7] = 0;

      outF32[off + 8] = 1;
      outF32[off + 9] = 0;
      outF32[off + 10] = 1;
      outF32[off + 11] = 0;

      outF32[off + 12] = 1;
      outF32[off + 13] = 1;
      outF32[off + 14] = 0;
      outF32[off + 15] = -1;

      outF32[off + 16] = 0;
      outF32[off + 17] = 0;
      outF32[off + 18] = 0;
      outF32[off + 19] = 0;
    }
  }
}

function writeMat4OrIdentity(
  dst: Float32Array,
  offset: number,
  src: Float32Array | null | undefined
): void {
  if (src && src.length >= 16) {
    dst.set(src.subarray(0, 16), offset);
    return;
  }
  dst.fill(0, offset, offset + 16);
  dst[offset + 0] = 1;
  dst[offset + 5] = 1;
  dst[offset + 10] = 1;
  dst[offset + 15] = 1;
}

function writeVec4OrDefault(
  dst: Float32Array,
  offset: number,
  src: readonly [number, number, number, number] | undefined,
  d0: number,
  d1: number,
  d2: number,
  d3: number
): void {
  if (src) {
    dst[offset + 0] = src[0];
    dst[offset + 1] = src[1];
    dst[offset + 2] = src[2];
    dst[offset + 3] = src[3];
  } else {
    dst[offset + 0] = d0;
    dst[offset + 1] = d1;
    dst[offset + 2] = d2;
    dst[offset + 3] = d3;
  }
}

function populateSceneOpticsScratch(
  bounds: { x: number; y: number; w: number; h: number } | undefined,
  boneCount: number,
  klausResolved: ResolvedKlausLightParams | null,
  opts?: RenderSkinnedMeshOptions
): void {
  writeMat4OrIdentity(_sceneOpticsScratchF32, 0, opts?.viewProjMatrix);
  writeMat4OrIdentity(_sceneOpticsScratchF32, 16, opts?.modelMatrix);
  writeMat4OrIdentity(_sceneOpticsScratchF32, 32, opts?.groundHomographyInv);
  writeVec4OrDefault(_sceneOpticsScratchF32, 48, opts?.cameraParams, 0, 0, 1, 0);
  writeVec4OrDefault(_sceneOpticsScratchF32, 52, opts?.dofParams, 0, 0, 0, 0);
  if (klausResolved) {
    _sceneOpticsScratchF32[56] = klausResolved.lx;
    _sceneOpticsScratchF32[57] = klausResolved.ly;
    _sceneOpticsScratchF32[58] = klausResolved.lz;
    _sceneOpticsScratchF32[59] = 0;
  } else {
    _sceneOpticsScratchF32[56] = 0;
    _sceneOpticsScratchF32[57] = 0;
    _sceneOpticsScratchF32[58] = 1;
    _sceneOpticsScratchF32[59] = 0;
  }
  _sceneOpticsScratchF32[60] = bounds ? bounds.x : 0;
  _sceneOpticsScratchF32[61] = bounds ? bounds.y : 0;
  _sceneOpticsScratchF32[62] = bounds ? bounds.w : 1;
  _sceneOpticsScratchF32[63] = bounds ? bounds.h : 1;
  _sceneOpticsScratchF32[64] = opts?.squashX ?? 1;
  _sceneOpticsScratchF32[65] = opts?.squashY ?? 1;
  _sceneOpticsScratchF32[66] = Math.max(1, boneCount);
  _sceneOpticsScratchF32[67] = opts?.stylizationMode ?? 0;
  writeVec4OrDefault(_sceneOpticsScratchF32, 68, opts?.keyColorAndBias, 1, 1, 1, 0);
}

function populateFacialFrameScratch(
  handle: GpuCharacterHandle,
  mesh: ConformingSkinnedMesh,
  opts?: RenderSkinnedMeshOptions
): void {
  const src = opts?.facialFrameData;
  if (src && src.length >= FACIAL_FRAME_BLOCK_FLOATS) {
    _facialFrameScratchF32.set(src.subarray(0, FACIAL_FRAME_BLOCK_FLOATS));
    // Ensure dynamic iris/sclera/mouth rects from handle are present if caller passed zeroed rects
    if (
      handle.texFaceAuxAtlas &&
      _facialFrameScratchF32[48 + 2] === 0 &&
      handle.eyeIrisAtlasRect[0][2] > 0
    ) {
      for (let i = 0; i < 4; i++) {
        _facialFrameScratchF32.set(handle.eyeIrisAtlasRect[i], 48 + i * 4);
        _facialFrameScratchF32.set(handle.eyeScleraAtlasRect[i], 64 + i * 4);
      }
      if (_facialFrameScratchF32[82] === 0 && handle.mouthCavAtlasRect[2] > 0) {
        _facialFrameScratchF32.set(handle.mouthCavAtlasRect, 80);
      }
    }
    return;
  }

  _facialFrameScratchF32.fill(0);
  // Default identity squash / gaze / lid meet
  _facialFrameScratchF32[34] = 1; // irisSquashX
  _facialFrameScratchF32[35] = 1; // irisSquashY
  _facialFrameScratchF32[84] = 0.5; // collarU
  _facialFrameScratchF32[85] = 0.35; // collarV
  _facialFrameScratchF32[86] = 1; // sxHead
  _facialFrameScratchF32[87] = 1; // syHead
  _facialFrameScratchF32[92] = 0.2; // headCenterV
  _facialFrameScratchF32[93] = 0.14; // headRadiusV
  _facialFrameScratchF32[94] = 0.14; // wrapRadiusV
  _facialFrameScratchF32[95] = 1; // wrapDepthScale
  _facialFrameScratchF32[106] = LID_MEET_Y_80_20; // +0.60
  _facialFrameScratchF32[110] = 1; // szHead

  for (let i = 0; i < 4; i++) {
    _facialFrameScratchF32.set(handle.eyeIrisAtlasRect[i], 48 + i * 4);
    _facialFrameScratchF32.set(handle.eyeScleraAtlasRect[i], 64 + i * 4);
  }
  _facialFrameScratchF32.set(handle.mouthCavAtlasRect, 80);

  if (mesh.facialProfile) {
    const bg = mesh.facialProfile.stylePalette.backHeadFillRgba;
    if (!mesh.facialProfile.isTransparentLineart) {
      _facialFrameScratchF32[96] = bg[0] / 255;
      _facialFrameScratchF32[97] = bg[1] / 255;
      _facialFrameScratchF32[98] = bg[2] / 255;
      _facialFrameScratchF32[99] = bg[3] / 255;
    }
    const vb = mesh.facialProfile.visorBoxUV;
    if (vb) {
      _facialFrameScratchF32[100] = vb.cx;
      _facialFrameScratchF32[101] = vb.cy;
      _facialFrameScratchF32[102] = vb.halfW;
      _facialFrameScratchF32[103] = vb.halfH;
      _facialFrameScratchF32[109] = vb.cornerR;
    }
  }

  let archFlags = 0;
  if (mesh.isRigidMechanical || mesh.facialProfile?.isRigidMechanical) {
    archFlags |= FACE_ARCHETYPE_FLAG_IS_RIGID_MECHANICAL;
  }
  if (mesh.facialProfile?.isTransparentLineart) {
    archFlags |= FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART;
  }
  if (
    mesh.facialProfile?.capability.eyeCapability === 'led_visor' ||
    mesh.facialProfile?.archetypeTag === 'robot_visor'
  ) {
    archFlags |= FACE_ARCHETYPE_FLAG_IS_LED_VISOR;
  }
  _facialFrameScratchU32[112] = Math.max(1, handle.faceMorphRowsPerChannel);
  _facialFrameScratchU32[113] = mesh.facialProfile?.eyes.length ?? 0;
  _facialFrameScratchU32[114] = 0;
  _facialFrameScratchU32[115] = archFlags >>> 0;
}

function uploadTbdrUboRingSlot(
  gl: WebGL2RenderingContext,
  res: GlEpochResources,
  frameCounter: number,
  gpuBones: readonly GpuBoneTransform2D[] | undefined,
  prevGpuBones: readonly GpuBoneTransform2D[] | undefined,
  bounds: { x: number; y: number; w: number; h: number } | undefined,
  klausResolved: ResolvedKlausLightParams | null,
  handle: GpuCharacterHandle,
  mesh: ConformingSkinnedMesh,
  opts?: RenderSkinnedMeshOptions
): void {
  packBoneArrayTo5Vec4(gpuBones, _boneUboScratchF32, MAX_GPU_SKIN_BONES);
  packBoneArrayTo5Vec4(prevGpuBones ?? gpuBones, _prevBoneUboScratchF32, MAX_GPU_SKIN_BONES);
  populateSceneOpticsScratch(bounds, gpuBones?.length ?? 1, klausResolved, opts);
  populateFacialFrameScratch(handle, mesh, opts);
  packPracticalLightsBlock(
    opts?.practicalLights ?? DEFAULT_PRACTICAL_LIGHTS_INPUT,
    _practicalLightsScratchF32
  );

  if (res.uboLastFrameId !== frameCounter) {
    res.uboLastFrameId = frameCounter;
    res.uboDrawsInFrame = 0;
  }

  const slot = res.uboRingCursor;
  res.uboRingCursor = (res.uboRingCursor + 1) % TBDR_UBO_RING_SLOTS;

  gl.bindBuffer(gl.UNIFORM_BUFFER, res.uboRing);
  if (res.uboDrawsInFrame >= TBDR_UBO_RING_SLOTS) {
    // Orphan fallback when > 4 actor draws occur within a single frame
    gl.bufferData(gl.UNIFORM_BUFFER, res.uboLayout.totalBytes, gl.DYNAMIC_DRAW);
    res.uboDrawsInFrame = 0;
  }
  res.uboDrawsInFrame += 1;

  const base = slot * res.uboLayout.slotStrideBytes;
  gl.bufferSubData(gl.UNIFORM_BUFFER, base + res.uboLayout.offB0, _boneUboScratchF32);
  gl.bufferSubData(gl.UNIFORM_BUFFER, base + res.uboLayout.offB1, _prevBoneUboScratchF32);
  gl.bufferSubData(gl.UNIFORM_BUFFER, base + res.uboLayout.offB2, _sceneOpticsScratchF32);
  gl.bufferSubData(gl.UNIFORM_BUFFER, base + res.uboLayout.offB3, _facialFrameScratchF32);
  gl.bufferSubData(gl.UNIFORM_BUFFER, base + res.uboLayout.offB4, _practicalLightsScratchF32);

  if (typeof gl.bindBufferRange === 'function') {
    gl.bindBufferRange(
      gl.UNIFORM_BUFFER,
      BONE_UBO_BINDING,
      res.uboRing,
      base + res.uboLayout.offB0,
      BONE_BLOCK_BYTES
    );
    gl.bindBufferRange(
      gl.UNIFORM_BUFFER,
      PREV_BONE_UBO_BINDING,
      res.uboRing,
      base + res.uboLayout.offB1,
      PREV_BONE_BLOCK_BYTES
    );
    gl.bindBufferRange(
      gl.UNIFORM_BUFFER,
      SCENE_OPTICS_UBO_BINDING,
      res.uboRing,
      base + res.uboLayout.offB2,
      SCENE_OPTICS_BLOCK_BYTES
    );
    gl.bindBufferRange(
      gl.UNIFORM_BUFFER,
      FACIAL_FRAME_UBO_BINDING,
      res.uboRing,
      base + res.uboLayout.offB3,
      FACIAL_FRAME_BLOCK_BYTES
    );
    gl.bindBufferRange(
      gl.UNIFORM_BUFFER,
      PRACTICAL_LIGHTS_UBO_BINDING,
      res.uboRing,
      base + res.uboLayout.offB4,
      PRACTICAL_LIGHTS_BLOCK_BYTES
    );
  } else {
    gl.bindBufferBase(gl.UNIFORM_BUFFER, BONE_UBO_BINDING, res.uboRing);
  }
  gl.bindBuffer(gl.UNIFORM_BUFFER, null);
}

function syncBoneTextureIfNeeded(
  gl: WebGL2RenderingContext,
  res: GlEpochResources,
  gpuBones: readonly GpuBoneTransform2D[],
  prevGpuBones?: readonly GpuBoneTransform2D[]
): { useBoneTex: boolean; stride: number } {
  if (gpuBones.length <= MAX_GPU_SKIN_BONES) {
    return { useBoneTex: false, stride: 0 };
  }

  const stride = gpuBones.length;
  const hasPrev = Boolean(prevGpuBones && prevGpuBones.length > 0);
  const totalRows = stride * (hasPrev ? 2 : 1);
  const cols = Math.max(1, Math.ceil(totalRows / 2048));
  const texW = 5 * cols;
  const texH = Math.min(2048, totalRows);

  const neededFloats = texW * texH * 4;
  if (_boneTexScratchF32.length < neededFloats) {
    _boneTexScratchF32 = new Float32Array(neededFloats);
  }
  _boneTexScratchF32.fill(0, 0, neededFloats);

  const writeList = (list: readonly GpuBoneTransform2D[], rowOffset: number) => {
    for (let b = 0; b < stride; b++) {
      const gb = b < list.length ? list[b] : undefined;
      const logicalRow = rowOffset + b;
      const xBase = (logicalRow >> 11) * 5;
      const y = logicalRow & 2047;
      const baseOff = (y * texW + xBase) * 4;
      if (gb) {
        const pol = decomposeBonePolar2D(gb, _polarScratch);
        const ps = decomposeBonePolarShear2D(gb, pol.theta, _polarShearScratch);
        _boneTexScratchF32[baseOff + 0] = gb.m00;
        _boneTexScratchF32[baseOff + 1] = gb.m01;
        _boneTexScratchF32[baseOff + 2] = gb.m10;
        _boneTexScratchF32[baseOff + 3] = gb.m11;

        _boneTexScratchF32[baseOff + 4] = gb.tx;
        _boneTexScratchF32[baseOff + 5] = gb.ty;
        _boneTexScratchF32[baseOff + 6] = ps.restOx;
        _boneTexScratchF32[baseOff + 7] = ps.restOy;

        _boneTexScratchF32[baseOff + 8] = ps.pxx;
        _boneTexScratchF32[baseOff + 9] = ps.pxy;
        _boneTexScratchF32[baseOff + 10] = ps.pyy;
        _boneTexScratchF32[baseOff + 11] = ps.theta;

        _boneTexScratchF32[baseOff + 12] = pol.sx;
        _boneTexScratchF32[baseOff + 13] = pol.sy;
        _boneTexScratchF32[baseOff + 14] = Number.isFinite(gb.rotRad) ? gb.rotRad : ps.theta;
        _boneTexScratchF32[baseOff + 15] = -1;
      } else {
        _boneTexScratchF32[baseOff + 0] = 1;
        _boneTexScratchF32[baseOff + 3] = 1;
        _boneTexScratchF32[baseOff + 8] = 1;
        _boneTexScratchF32[baseOff + 10] = 1;
        _boneTexScratchF32[baseOff + 12] = 1;
        _boneTexScratchF32[baseOff + 13] = 1;
        _boneTexScratchF32[baseOff + 15] = -1;
      }
    }
  };

  writeList(gpuBones, 0);
  if (hasPrev && prevGpuBones) {
    writeList(prevGpuBones, stride);
  }

  const rgba32f = (gl as unknown as { RGBA32F?: number }).RGBA32F ?? GL_RGBA32F;
  gl.bindTexture(gl.TEXTURE_2D, res.boneTex);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    rgba32f,
    texW,
    texH,
    0,
    gl.RGBA,
    gl.FLOAT,
    _boneTexScratchF32.subarray(0, neededFloats)
  );
  gl.bindTexture(gl.TEXTURE_2D, null);
  res.boneTexW = texW;
  res.boneTexH = texH;
  return { useBoneTex: true, stride };
}

function bindKlausAndTextures(
  gl: WebGL2RenderingContext,
  res: GlEpochResources,
  u: KlausUniformLocations,
  texColor: WebGLTexture,
  texNormal: WebGLTexture,
  texFaceAuxAtlas: WebGLTexture | null,
  klausResolved: ResolvedKlausLightParams | null,
  hasMirror: boolean
): void {
  const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
  gl.activeTexture(tex0);
  gl.bindTexture(gl.TEXTURE_2D, texColor);
  gl.uniform1i(u.uTex, 0);

  gl.activeTexture(gl.TEXTURE1 ?? tex0 + 1);
  gl.bindTexture(gl.TEXTURE_2D, texNormal);
  gl.uniform1i(u.uNormalTex, 1);

  gl.activeTexture((gl as unknown as { TEXTURE8?: number }).TEXTURE8 ?? tex0 + 8);
  gl.bindTexture(gl.TEXTURE_2D, texFaceAuxAtlas ?? res.dummyFaceAuxTex);
  gl.uniform1i(u.uFaceAuxAtlas, 8);
  gl.uniform1f(u.uHasFaceAuxAtlas, texFaceAuxAtlas ? 1.0 : 0.0);

  gl.uniform1f(u.uHasMirror, hasMirror ? 1.0 : 0.0);

  if (klausResolved) {
    gl.uniform1f(u.uKlausActive, 1.0);
    gl.uniform3f(
      u.uRimColor,
      klausResolved.rimColorR,
      klausResolved.rimColorG,
      klausResolved.rimColorB
    );
    gl.uniform4f(
      u.uShadowTint,
      klausResolved.shadowR,
      klausResolved.shadowG,
      klausResolved.shadowB,
      klausResolved.shadowStrength
    );
  } else {
    gl.uniform1f(u.uKlausActive, 0.0);
  }
}

function beginFboCharacterRender(
  state: WebGL2RendererMasterState,
  res: GlEpochResources,
  cw: number,
  ch: number
): { fboW: number; fboH: number; fboScale: number; bufH: number; usedMsaa: boolean } | null {
  const { gl, canvas } = state;
  const maxSide = Math.max(cw, ch);
  const fboScale = maxSide > MAX_POOLED_FBO_DIM ? MAX_POOLED_FBO_DIM / maxSide : 1.0;
  const fboW = Math.max(2, Math.min(MAX_POOLED_FBO_DIM, Math.round(cw * fboScale)));
  const fboH = Math.max(2, Math.min(MAX_POOLED_FBO_DIM, Math.round(ch * fboScale)));

  if (!ensurePooledFboCapacity(gl, res, fboW, fboH)) return null;

  if (canvas.width < fboW || canvas.height < fboH) {
    const grow = (cur: number, req: number): number => {
      let n = Math.max(512, cur);
      while (n < req) n = Math.min(MAX_POOLED_FBO_DIM, n * 2);
      return Math.max(req, n);
    };
    canvas.width = grow(canvas.width, fboW);
    canvas.height = grow(canvas.height, fboH);
  }
  const bufH = canvas.height;

  const usedMsaa = res.msaaSamples >= 2 && Boolean(res.msaaFbo);
  const targetFbo = usedMsaa ? res.msaaFbo : res.resolveFbo;
  gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
  gl.viewport(0, 0, fboW, fboH);
  gl.enable(gl.SCISSOR_TEST);
  gl.scissor(0, 0, fboW, fboH);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.disable(gl.SCISSOR_TEST);

  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
  // Lock constant gl.frontFace(gl.CCW) on both vaoNormal and vaoMirrored
  if (typeof gl.frontFace === 'function') {
    gl.frontFace(gl.CCW ?? GL_CCW);
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  return { fboW, fboH, fboScale, bufH, usedMsaa };
}

function renderPass0SocketMiniAtlas(
  gl: WebGL2RenderingContext,
  res: GlEpochResources,
  handle: GpuCharacterHandle,
  ox: number,
  oy: number,
  fboW: number,
  fboH: number,
  fboScale: number,
  mirrorAxisX: number | null,
  klausResolved: ResolvedKlausLightParams | null
): void {
  if (
    handle.socketIndexCount <= 0 ||
    !handle.vaoSocket ||
    !handle.texSocketAtlas
  ) {
    return;
  }

  const hasMirror = mirrorAxisX !== null && mirrorAxisX !== undefined;
  gl.useProgram(res.socketProg);
  gl.uniform2f(res.sockU.uOrigin, ox, oy);
  gl.uniform2f(res.sockU.uFboView, fboW, fboH);
  gl.uniform1f(res.sockU.uFboScale, fboScale);
  gl.uniform1f(res.sockU.uHasMirror, hasMirror ? 1.0 : 0.0);
  gl.uniform1f(res.sockU.uMirrorAxisX, hasMirror ? mirrorAxisX! : 0.0);

  bindKlausAndTextures(
    gl,
    res,
    res.sockU.klaus,
    handle.texSocketAtlas,
    res.neutralNormalTex,
    null,
    klausResolved,
    hasMirror
  );

  gl.bindVertexArray(handle.vaoSocket);
  gl.drawElements(gl.TRIANGLES, handle.socketIndexCount, gl.UNSIGNED_SHORT, 0);
  gl.bindVertexArray(null);
}

function finishFboResolveAndBlitTo2D(
  ctx: CanvasRenderingContext2D,
  state: WebGL2RendererMasterState,
  res: GlEpochResources,
  fboW: number,
  fboH: number,
  bufH: number,
  ox: number,
  oy: number,
  cw: number,
  ch: number,
  useHalo: boolean,
  usedMsaa: boolean
): boolean {
  const { gl, canvas } = state;

  // Step 1: Resolve MSAA renderbuffer FBO -> single-sample `resolveFbo` + `invalidateFramebuffer`!
  if (usedMsaa && res.msaaFbo) {
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, res.msaaFbo);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, res.resolveFbo);
    gl.blitFramebuffer(
      0,
      0,
      fboW,
      fboH,
      0,
      0,
      fboW,
      fboH,
      gl.COLOR_BUFFER_BIT,
      gl.NEAREST
    );
    gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.COLOR_ATTACHMENT0]);
  }

  // Step 2: Composite `resolveTex` onto default backbuffer `(0, bufH - fboH, fboW, fboH)` (zero double-alpha!)
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, bufH - fboH, fboW, fboH);
  gl.enable(gl.SCISSOR_TEST);
  gl.scissor(0, bufH - fboH, fboW, fboH);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.disable(gl.SCISSOR_TEST);
  gl.disable(gl.BLEND);

  gl.useProgram(res.compProg);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, res.resolveTex);
  gl.uniform1i(res.compU.uFboTex, 0);
  gl.uniform2i(res.compU.uViewSize, fboW, fboH);
  gl.uniform1f(res.compU.uUseHalo, useHalo ? 1.0 : 0.0);
  gl.uniform3f(
    res.compU.uHaloColor,
    RENDER_PARITY_SPEC.HALO_SPEC.COLOR_RGB[0],
    RENDER_PARITY_SPEC.HALO_SPEC.COLOR_RGB[1],
    RENDER_PARITY_SPEC.HALO_SPEC.COLOR_RGB[2]
  );
  gl.uniform1f(res.compU.uHaloOpacity, RENDER_PARITY_SPEC.HALO_SPEC.OPACITY);

  gl.bindVertexArray(res.quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);

  const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
  gl.activeTexture((gl as unknown as { TEXTURE8?: number }).TEXTURE8 ?? tex0 + 8);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.activeTexture((gl as unknown as { TEXTURE7?: number }).TEXTURE7 ?? tex0 + 7);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.activeTexture((gl as unknown as { TEXTURE5?: number }).TEXTURE5 ?? tex0 + 5);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.activeTexture(gl.TEXTURE1 ?? tex0 + 1);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.activeTexture(tex0);
  gl.bindTexture(gl.TEXTURE_2D, null);

  // CRITICAL: Guard `gl.isContextLost()` BEFORE `ctx.drawImage(canvas, ...)` so mid-frame TDR
  // neither blits blank pixels nor double-renders CPU fallback over an already-blitted 2D canvas!
  if (gl.isContextLost()) {
    state.contextLost = true;
    state.res = null;
    return false;
  }

  ctx.drawImage(canvas, 0, 0, fboW, fboH, ox, oy, cw, ch);
  scheduleIdleVramTrim();
  return true;
}

/**
 * Exposes the shared master WebGL2 FBO targets (`resolveFbo`, `resolveTex`, `msaaFbo`)
 * for multi-actor single-FBO compositing (`B46:222`). Returns `null` when WebGL2 is unready.
 */
export function getWebGL2MasterRenderTargets(): {
  gl: WebGL2RenderingContext;
  canvas: HTMLCanvasElement;
  resolveFbo: WebGLFramebuffer;
  resolveTex: WebGLTexture;
  msaaFbo: WebGLFramebuffer | null;
  msaaSamples: number;
  fboAllocW: number;
  fboAllocH: number;
} | null {
  const state = _masterState;
  if (!state || state.contextLost || !state.res || state.gl.isContextLost()) {
    return null;
  }
  const { gl, canvas, res } = state;
  return {
    gl,
    canvas,
    resolveFbo: res.resolveFbo,
    resolveTex: res.resolveTex,
    msaaFbo: res.msaaFbo,
    msaaSamples: res.msaaSamples,
    fboAllocW: res.fboAllocW,
    fboAllocH: res.fboAllocH,
  };
}

type LayerFilterMode = 'all' | 'arm_back' | 'body_no_arms' | 'arm_front';

interface FilteredLayerCacheEntry {
  trisRef: Uint16Array | Uint32Array;
  vRegRef: Uint8Array;
  indices: Uint16Array | Uint32Array;
  indicesU32: Uint32Array | null;
  isContiguous: boolean;
  contiguousStart: number;
  contiguousCount: number;
}

const _layerFilterIboCache = new WeakMap<
  ConformingSkinnedMesh,
  Map<string, FilteredLayerCacheEntry>
>();

export function matchesLayerFilterDomReg(
  domReg: number,
  layerFilter: Exclude<LayerFilterMode, 'all'>,
  backReg: 2 | 3,
  frontReg: 2 | 3,
  r0?: number,
  r1?: number,
  r2?: number
): boolean {
  if (layerFilter === 'arm_back') return domReg === backReg;
  if (layerFilter === 'arm_front') return domReg === frontReg;
  // For 'body_no_arms': ensure stick-figures and thin lineart don't drop body triangles touching limb vertices
  if (r0 !== undefined && r1 !== undefined && r2 !== undefined) {
    const hasBodyVert =
      (r0 !== 2 && r0 !== 3) || (r1 !== 2 && r1 !== 3) || (r2 !== 2 && r2 !== 3);
    if (hasBodyVert && (r0 !== r1 || r0 !== r2 || r1 !== r2)) {
      return true;
    }
  }
  return domReg !== 2 && domReg !== 3;
}

function getFilteredLayerIndices(
  mesh: ConformingSkinnedMesh,
  isMirrored: boolean,
  layerFilter: Exclude<LayerFilterMode, 'all'>,
  backArmRegion?: 2 | 3
): FilteredLayerCacheEntry {
  const tris = isMirrored && mesh.trianglesMirrored ? mesh.trianglesMirrored : mesh.triangles;
  const vReg = mesh.vertexRegion!;
  const backReg: 2 | 3 = backArmRegion ?? (isMirrored ? 2 : 3);
  const frontReg: 2 | 3 = backReg === 2 ? 3 : 2;
  const cacheKey = `${isMirrored ? 1 : 0}_${backReg}_${layerFilter}`;

  let byKey = _layerFilterIboCache.get(mesh);
  if (!byKey) {
    byKey = new Map();
    _layerFilterIboCache.set(mesh, byKey);
  }

  const cached = byKey.get(cacheKey);
  if (cached && cached.trisRef === tris && cached.vRegRef === vReg) {
    return cached;
  }

  const triCount = (tris.length / 3) | 0;
  let firstMatchTri = -1;
  let lastMatchTri = -1;
  let matchedTriCount = 0;
  let hasGap = false;

  for (let t = 0; t < triCount; t++) {
    const off = t * 3;
    const i0 = tris[off];
    const i1 = tris[off + 1];
    const i2 = tris[off + 2];
    const r0 = vReg[i0];
    const r1 = vReg[i1];
    const r2 = vReg[i2];
    const domReg = r0 === r1 || r0 === r2 ? r0 : r1 === r2 ? r1 : r0;
    if (matchesLayerFilterDomReg(domReg, layerFilter, backReg, frontReg, r0, r1, r2)) {
      if (firstMatchTri === -1) {
        firstMatchTri = t;
      } else if (t !== lastMatchTri + 1) {
        hasGap = true;
      }
      lastMatchTri = t;
      matchedTriCount++;
    }
  }

  const isU32Src = tris instanceof Uint32Array;
  const indices = isU32Src
    ? new Uint32Array(matchedTriCount * 3)
    : new Uint16Array(matchedTriCount * 3);

  if (matchedTriCount > 0) {
    if (!hasGap) {
      indices.set(tris.subarray(firstMatchTri * 3, (firstMatchTri + matchedTriCount) * 3));
    } else {
      let dst = 0;
      for (let t = 0; t < triCount; t++) {
        const off = t * 3;
        const i0 = tris[off];
        const i1 = tris[off + 1];
        const i2 = tris[off + 2];
        const r0 = vReg[i0];
        const r1 = vReg[i1];
        const r2 = vReg[i2];
        const domReg = r0 === r1 || r0 === r2 ? r0 : r1 === r2 ? r1 : r0;
        if (matchesLayerFilterDomReg(domReg, layerFilter, backReg, frontReg, r0, r1, r2)) {
          indices[dst++] = i0;
          indices[dst++] = i1;
          indices[dst++] = i2;
        }
      }
    }
  }

  const entry: FilteredLayerCacheEntry = {
    trisRef: tris,
    vRegRef: vReg,
    indices,
    indicesU32: isU32Src ? (indices as Uint32Array) : null,
    isContiguous: !hasGap,
    contiguousStart: firstMatchTri >= 0 ? firstMatchTri * 3 : 0,
    contiguousCount: matchedTriCount * 3,
  };
  byKey.set(cacheKey, entry);
  return entry;
}

function drawMeshElementsWithLayerFilter(
  gl: WebGL2RenderingContext,
  mesh: ConformingSkinnedMesh,
  handle: GpuCharacterHandle,
  isMirrored: boolean,
  layerFilter: LayerFilterMode | undefined,
  backArmRegion: 2 | 3 | undefined,
  getFilterIbo: () => WebGLBuffer | null,
  setFilterIbo: (buf: WebGLBuffer) => void,
  allowDynamicSlices: boolean
): void {
  if (
    !layerFilter ||
    layerFilter === 'all' ||
    !mesh.vertexRegion ||
    mesh.vertexRegion.length < mesh.vertexCount
  ) {
    if (allowDynamicSlices && handle.iboSliceOffsets && handle.iboSliceOffsets.length > 0) {
      const elemBytes = handle.indexType === gl.UNSIGNED_INT ? 4 : 2;
      const sliceLim = Math.min(14, handle.iboSliceOffsets.length);
      for (let si = 0; si < sliceLim; si++) {
        const sl = handle.iboSliceOffsets[si];
        if (sl.indexCount > 0) {
          gl.drawElements(
            gl.TRIANGLES,
            sl.indexCount,
            handle.indexType,
            sl.startIndex * elemBytes
          );
        }
      }
    } else {
      gl.drawElements(gl.TRIANGLES, handle.indexCount, handle.indexType, 0);
    }
    return;
  }

  const entry = getFilteredLayerIndices(mesh, isMirrored, layerFilter, backArmRegion);
  if (entry.indices.length === 0) return;

  const hasDynamicSlices = Boolean(handle.iboSliceOffsets && handle.iboSliceOffsets.length > 0);
  if (entry.isContiguous && !hasDynamicSlices) {
    const elemBytes = handle.indexType === gl.UNSIGNED_INT ? 4 : 2;
    gl.drawElements(
      gl.TRIANGLES,
      entry.contiguousCount,
      handle.indexType,
      entry.contiguousStart * elemBytes
    );
    return;
  }

  let filterIbo = getFilterIbo();
  if (!filterIbo) {
    filterIbo = gl.createBuffer();
    if (!filterIbo) return;
    setFilterIbo(filterIbo);
  }
  const useU32 = handle.indexType === gl.UNSIGNED_INT || entry.indices instanceof Uint32Array;
  const uploadArr =
    useU32 && !(entry.indices instanceof Uint32Array)
      ? (entry.indicesU32 ?? (entry.indicesU32 = new Uint32Array(entry.indices)))
      : entry.indices;

  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, filterIbo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, uploadArr, gl.DYNAMIC_DRAW);
  gl.drawElements(gl.TRIANGLES, entry.indices.length, handle.indexType, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, isMirrored ? handle.iboMirrored : handle.iboNormal);
}

// ============================================================================
// Primary Public APIs
// ============================================================================

/**
 * Hardware WebGL2 `#version 300 es` GPU Vertex-Shader Skinning (`renderConformingMeshWebGLGpuSkinned`).
 * Zero per-vertex CPU skinning, 64B/80B static VBO + Dual VAOs (`vaoNormal`, `vaoMirrored`),
 * 4-slot TBDR UBO ring (`b0..b3`), `u_faceMorphTex` (`UNIT 5`), `u_boneTex` (`UNIT 7`),
 * `u_faceAuxAtlas` (`UNIT 8`), `Pass 0` `SocketMiniAtlas`, and `RGBA8 <= 1024²` MSAA FBO.
 */
export function renderConformingMeshWebGLGpuSkinned(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement,
  mesh: ConformingSkinnedMesh,
  gpuBones: readonly GpuBoneTransform2D[],
  bounds: { x: number; y: number; w: number; h: number },
  screenBbox: { minX: number; minY: number; maxX: number; maxY: number },
  opts?: RenderSkinnedMeshOptions
): boolean {
  if (mesh.vertexCount < 3 || gpuBones.length === 0) return false;

  const state = getReadyWebGL2State();
  if (!state || !state.res) return false;
  const { gl, res } = state;

  try {
    state.frameCounter += 1;
    const bank = opts?.faceMorphBank ?? null;
    const handle = getOrCreateGpuCharacterHandle(
      gl,
      state.contextEpoch,
      state.frameCounter,
      sourceCanvas,
      mesh,
      {
        isLevel2: opts?.isLevel2,
        useK8: opts?.useK8,
      }
    );
    if (!handle) return false;

    if (
      bank &&
      bank.headVertexCount > 0 &&
      (!handle.texFaceMorph ||
        handle.faceMorphTexW !== bank.texW ||
        handle.faceMorphTexH !== bank.texH)
    ) {
      syncGpuCharacterFaceMorphTexture(
        gl,
        handle,
        bank.morphTexFloat32,
        bank.texW,
        bank.texH,
        bank.rowsPerChannel
      );
    }

    const auxAtlas = opts?.faceAuxAtlas ?? mesh.faceAuxAtlas ?? null;
    if (
      auxAtlas &&
      (!handle.texFaceAuxAtlas || handle._faceAuxAtlasRef !== auxAtlas || handle.faceAuxDirty)
    ) {
      const isTransLineart = Boolean(mesh.facialProfile?.archetypeTag === 'transparent_lineart');
      syncGpuCharacterFaceAuxAtlas(gl, handle, auxAtlas, isTransLineart);
    }

    const isMirrored = Boolean(opts?.mirroredOrder);
    if (opts?.dynamicZSlices && opts.dynamicZSlices.length > 0) {
      syncGpuCharacterDynamicZOrder(
        gl,
        handle,
        opts.dynamicZSlices,
        opts.dynamicZIndices ?? undefined,
        isMirrored
      );
    }

    const targetCanvas = ctx.canvas;
    const targetW = targetCanvas ? targetCanvas.width : 4096;
    const targetH = targetCanvas ? targetCanvas.height : 4096;

    const mirrorAxisX = opts?.mirrorAxisX ?? null;
    const hasMirror = mirrorAxisX !== null && mirrorAxisX !== undefined;

    let sMinX = screenBbox.minX;
    let sMaxX = screenBbox.maxX;
    if (hasMirror && mirrorAxisX !== null) {
      const mirMinX = 2 * mirrorAxisX - screenBbox.maxX;
      const mirMaxX = 2 * mirrorAxisX - screenBbox.minX;
      sMinX = Math.min(sMinX, mirMinX);
      sMaxX = Math.max(sMaxX, mirMaxX);
    }

    const useHalo = Boolean(opts?.nightHalo);
    const pad = useHalo ? 10 : 4;
    const ox = Math.max(0, Math.floor(sMinX) - pad);
    const oy = Math.max(0, Math.floor(screenBbox.minY) - pad);
    const ex = Math.min(targetW, Math.ceil(sMaxX) + pad);
    const ey = Math.min(targetH, Math.ceil(screenBbox.maxY) + pad);
    const cw = ex - ox;
    const ch = ey - oy;
    if (cw < 2 || ch < 2 || cw > 4096 || ch > 4096) return false;

    const fboSetup = beginFboCharacterRender(state, res, cw, ch);
    if (!fboSetup) return false;
    const { fboW, fboH, fboScale, bufH, usedMsaa } = fboSetup;

    const klausResolved = resolveKlausLightParams(opts?.klausLight, _klausScratch);

    let effectivePrevBones = opts?.prevGpuBones;
    if (opts?.actorId !== undefined) {
      const prevEntry = _actorSmearPrevMap.get(opts.actorId);
      const envRes = computeVelocitySmearEnvelope({
        actorId: opts.actorId,
        shotId: opts.shotId ?? 'default',
        hasMirror,
        dtSec: opts.dtSec ?? 1 / 60,
        pelvisDeltaPx: opts.pelvisDeltaPx ?? 0,
        actorDiagPx: opts.actorDiagPx ?? Math.hypot(bounds.w, bounds.h),
        inHitStop: Boolean(opts.inHitStop),
        inSnapHold: Boolean(opts.inSnapHold),
        stepAgeMs: opts.stepAgeMs ?? SMEAR_SPEC.STEP_WINDOW_MS,
        dashEnv: opts.dashEnv,
        prevActorId: prevEntry?.actorId,
        prevShotId: prevEntry?.shotId,
        prevHasMirror: prevEntry?.hasMirror,
      });
      if (envRes.resetPrevBoneBlock) {
        effectivePrevBones = gpuBones;
      } else if (!effectivePrevBones && prevEntry) {
        effectivePrevBones = prevEntry.prevBones;
      }
      _actorSmearPrevMap.set(opts.actorId, {
        actorId: opts.actorId,
        shotId: opts.shotId ?? 'default',
        hasMirror,
        prevBones: gpuBones.map((b) => ({ ...b })),
      });
    }

    uploadTbdrUboRingSlot(
      gl,
      res,
      state.frameCounter,
      gpuBones,
      effectivePrevBones,
      bounds,
      klausResolved,
      handle,
      mesh,
      opts
    );
    const boneTexInfo = syncBoneTextureIfNeeded(gl, res, gpuBones, effectivePrevBones);

    const isRefl = Boolean(opts?.isReflection);
    const layerFilter = opts?.layerFilter ?? 'all';
    const isArmOnly = layerFilter === 'arm_back' || layerFilter === 'arm_front';

    // Pass 0: SocketMiniAtlas backing pass inside MSAA FBO
    if (!isRefl && !isArmOnly && gpuBones.length > 1) {
      renderPass0SocketMiniAtlas(
        gl,
        res,
        handle,
        ox,
        oy,
        fboW,
        fboH,
        fboScale,
        mirrorAxisX,
        klausResolved
      );
    }

    // FR-02 Conditional Untangle Gate (`0` CPU loops & `0 B/frame` upload in normal poses!)
    const hp = opts?.headParallax ?? null;
    const hatPx = opts?.hatFollowPx ?? 0;
    const untangleDelta = computeCreaseUntangleDeltaIfFolded(
      mesh,
      gpuBones,
      bounds,
      hp,
      hatPx,
      {
        maxHipBendRad: opts?.maxHipBendRad,
        maxJointBendRad: opts?.maxJointBendRad,
        sqY: opts?.sqY,
      }
    );
    let hasUntangle = 0.0;
    if (untangleDelta) {
      gl.bindBuffer(gl.ARRAY_BUFFER, handle.vboUntangle);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, untangleDelta);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      if (handle.untangleZeroed) {
        setVaoUntangleAttributeActive(gl, handle.vaoNormal, handle.vboUntangle, true);
        setVaoUntangleAttributeActive(gl, handle.vaoMirrored, handle.vboUntangle, true);
        handle.untangleZeroed = false;
      }
      hasUntangle = 1.0;
    } else if (!handle.untangleZeroed) {
      setVaoUntangleAttributeActive(gl, handle.vaoNormal, handle.vboUntangle, false);
      setVaoUntangleAttributeActive(gl, handle.vaoMirrored, handle.vboUntangle, false);
      handle.untangleZeroed = true;
    }

    // Pass 1: Hardware GPU Vertex-Shader Skinning via Dual VAO (`vaoNormal` / `vaoMirrored`)
    gl.useProgram(res.gpuSkinProg);
    gl.uniform2f(res.skinU.uOrigin, ox, oy);
    gl.uniform2f(res.skinU.uFboView, fboW, fboH);
    gl.uniform1f(res.skinU.uFboScale, fboScale);
    gl.uniform1f(res.skinU.uHasMirror, hasMirror ? 1.0 : 0.0);
    gl.uniform1f(res.skinU.uMirrorAxisX, hasMirror ? mirrorAxisX! : 0.0);
    gl.uniform1f(res.skinU.uUseMirroredShade, isMirrored ? 1.0 : 0.0);
    gl.uniform1f(res.skinU.uIsReflection, isRefl ? 1.0 : 0.0);
    gl.uniform1f(res.skinU.uHasUntangle, hasUntangle);
    gl.uniform1f(res.skinU.uUseBoneTex, boneTexInfo.useBoneTex ? 1.0 : 0.0);
    gl.uniform1i(res.skinU.uBoneTexStride, boneTexInfo.stride);
    gl.uniform1i(res.skinU.uBoneRowBase, 0);
    gl.uniform1i(res.skinU.uUseK8, handle.useK8 ? 1 : 0);
    gl.uniform1f(res.skinU.uHasFaceMorphTex, handle.texFaceMorph ? 1.0 : 0.0);
    gl.uniform4fv(res.skinU.uShoulderPivots, handle.shoulderPivotsUV);
    gl.uniform4f(
      res.skinU.uHeadParallax,
      hp ? hp.ampPx : 0.0,
      hp ? hp.headCenterX : 0.5,
      hp ? hp.headCenterY : 0.2,
      hp ? hp.headEndV : 0.36
    );
    gl.uniform1f(res.skinU.uHatFollowPx, hatPx);

    const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
    gl.activeTexture((gl as unknown as { TEXTURE5?: number }).TEXTURE5 ?? tex0 + 5);
    gl.bindTexture(gl.TEXTURE_2D, handle.texFaceMorph ?? res.dummyFaceMorphTex);
    gl.uniform1i(res.skinU.uFaceMorphTex, 5);

    gl.activeTexture((gl as unknown as { TEXTURE7?: number }).TEXTURE7 ?? tex0 + 7);
    gl.bindTexture(gl.TEXTURE_2D, boneTexInfo.useBoneTex ? res.boneTex : res.dummyBoneTex);
    gl.uniform1i(res.skinU.uBoneTex, 7);

    bindKlausAndTextures(
      gl,
      res,
      res.skinU.klaus,
      handle.texColor,
      handle.texNormal,
      handle.texFaceAuxAtlas,
      klausResolved,
      hasMirror
    );

    if (typeof gl.frontFace === 'function') {
      gl.frontFace(gl.CCW ?? GL_CCW);
    }
    gl.bindVertexArray(isMirrored ? handle.vaoMirrored : handle.vaoNormal);
    drawMeshElementsWithLayerFilter(
      gl,
      mesh,
      handle,
      isMirrored,
      layerFilter,
      opts?.backArmRegion,
      () => res.filterIbo ?? null,
      (buf) => {
        res.filterIbo = buf;
      },
      true
    );
    gl.bindVertexArray(null);

    return finishFboResolveAndBlitTo2D(
      ctx,
      state,
      res,
      fboW,
      fboH,
      bufH,
      ox,
      oy,
      cw,
      ch,
      useHalo,
      usedMsaa
    );
  } catch {
    return false;
  }
}

/**
 * Dynamic WebGL2 `#version 300 es` Mesh Renderer (`renderConformingMeshWebGL`) for ARAP /
 * pre-evaluated vertex streams. Uses VAO + `gl.bufferSubData` capacity growth and shares the
 * exact same `GpuCharacterHandle` textures, `Pass 0` `SocketMiniAtlas`, cofactor normal lighting,
 * and `RGBA8 <= 1024²` MSAA FBO pipeline as `renderConformingMeshWebGLGpuSkinned`.
 */
export function renderConformingMeshWebGL(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement,
  mesh: ConformingSkinnedMesh,
  positions: Float32Array,
  opts?: RenderSkinnedMeshOptions
): boolean {
  const vCount = mesh.vertexCount;
  if (vCount < 3 || positions.length < vCount * 2) return false;

  const state = getReadyWebGL2State();
  if (!state || !state.res) return false;
  const { gl, res } = state;

  try {
    state.frameCounter += 1;
    const handle = getOrCreateGpuCharacterHandle(
      gl,
      state.contextEpoch,
      state.frameCounter,
      sourceCanvas,
      mesh
    );
    if (!handle) return false;

    const mirrorAxisX = opts?.mirrorAxisX ?? null;
    const hasMirror = mirrorAxisX !== null && mirrorAxisX !== undefined;

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let vi = 0; vi < vCount; vi++) {
      const rawX = positions[vi * 2];
      const x = hasMirror ? 2 * mirrorAxisX! - rawX : rawX;
      const y = positions[vi * 2 + 1];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
    if (!Number.isFinite(minX) || maxX - minX < 2 || maxY - minY < 2) {
      return false;
    }

    const targetCanvas = ctx.canvas;
    const targetW = targetCanvas ? targetCanvas.width : 4096;
    const targetH = targetCanvas ? targetCanvas.height : 4096;

    const useHalo = Boolean(opts?.nightHalo);
    const pad = useHalo ? 10 : 4;
    const ox = Math.max(0, Math.floor(minX) - pad);
    const oy = Math.max(0, Math.floor(minY) - pad);
    const ex = Math.min(targetW, Math.ceil(maxX) + pad);
    const ey = Math.min(targetH, Math.ceil(maxY) + pad);
    const cw = ex - ox;
    const ch = ey - oy;
    if (cw < 2 || ch < 2 || cw > 4096 || ch > 4096) return false;

    const fboSetup = beginFboCharacterRender(state, res, cw, ch);
    if (!fboSetup) return false;
    const { fboW, fboH, fboScale, bufH, usedMsaa } = fboSetup;

    const isMirrored = Boolean(opts?.mirroredOrder);
    const isRefl = Boolean(opts?.isReflection);
    const layerFilter = opts?.layerFilter ?? 'all';
    const isArmOnly = layerFilter === 'arm_back' || layerFilter === 'arm_front';
    const gpuBones = opts?.gpuBones;
    const bounds = opts?.bounds;
    const klausResolved = resolveKlausLightParams(opts?.klausLight, _klausScratch);

    uploadTbdrUboRingSlot(
      gl,
      res,
      state.frameCounter,
      gpuBones,
      opts?.prevGpuBones,
      bounds,
      klausResolved,
      handle,
      mesh,
      opts
    );

    // Pass 0: SocketMiniAtlas backing pass when `gpuBones` and `bounds` are supplied
    if (!isRefl && !isArmOnly && gpuBones && gpuBones.length > 1 && bounds) {
      renderPass0SocketMiniAtlas(
        gl,
        res,
        handle,
        ox,
        oy,
        fboW,
        fboH,
        fboScale,
        mirrorAxisX,
        klausResolved
      );
    }

    const neededFloats = vCount * DYN_VERTEX_FLOATS;
    if (_dynInterleavedF32.length < neededFloats) {
      _dynInterleavedF32 = new Float32Array(Math.max(neededFloats, _dynInterleavedF32.length * 2));
    }

    const restUV = mesh.restUV;
    const corUV = mesh.corUV;
    const hasCor = Boolean(corUV && corUV.length >= vCount * 2);
    const bIdx = mesh.boneIndices;
    const bWt = mesh.boneWeights;
    const rawShade =
      isMirrored && mesh.vertexShadeMirrored ? mesh.vertexShadeMirrored : mesh.vertexShade;
    const hasKlaus = Boolean(opts?.klausLight);
    const hasBones = Boolean(hasKlaus && gpuBones && gpuBones.length > 0);
    const bw = bounds?.w ?? handle.sourceW;
    const bh = bounds?.h ?? handle.sourceH;
    const shLPivX = (mesh.bones[3]?.start.x ?? 0.35) * bw;
    const shLPivY = (mesh.bones[3]?.start.y ?? 0.35) * bh;
    const shRPivX = (mesh.bones[5]?.start.x ?? 0.65) * bw;
    const shRPivY = (mesh.bones[5]?.start.y ?? 0.35) * bh;
    const isSpineBone = (b: number): boolean =>
      b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15;

    for (let vi = 0; vi < vCount; vi++) {
      const rawX = positions[vi * 2];
      const sx = (hasMirror ? 2 * mirrorAxisX! - rawX : rawX) - ox;
      const sy = positions[vi * 2 + 1] - oy;
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      const shVal = isRefl
        ? 1.0
        : dequantizeParityShadeByte(quantizeParityShadeByte(rawShade[vi]));

      let j00 = 1;
      let j01 = 0;
      let j10 = 0;
      let j11 = 1;

      if (hasBones && gpuBones) {
        const px = u * bw;
        const py = v * bh;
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
        let corX = validCor ? corUV![vi * 2] * bw : 0;
        let corY = validCor ? corUV![vi * 2 + 1] * bh : 0;
        if (!validCor && w0 < 0.999999 && w1 > 1e-6 && mesh.bones.length > 0) {
          const fb = resolveDistalHingePivotUV(mesh.bones, b0, b1);
          if (fb) {
            validCor = true;
            corX = fb.x * bw;
            corY = fb.y * bh;
          }
        }

        evaluatePolarCoRPoint2D(
          px,
          py,
          corX,
          corY,
          validCor,
          gpuBones,
          b0,
          b1,
          b2,
          b3,
          w0,
          w1,
          w2,
          w3,
          _dynCorOut
        );
        j00 = _dynCorOut.j00;
        j01 = _dynCorOut.j01;
        j10 = _dynCorOut.j10;
        j11 = _dynCorOut.j11;

        if (!validCor && mesh.bones.length > 5) {
          let hasSpine = false;
          let armL = 0;
          let armR = 0;
          for (let k = 0; k < 4; k++) {
            const w = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
            if (w <= 1e-6) continue;
            const bi = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
            if (isSpineBone(bi)) hasSpine = true;
            if (bi === 3 || bi === 4) armL += w;
            else if (bi === 5 || bi === 6) armR += w;
          }
          if (hasSpine && (armL > 0.005 || armR > 0.005)) {
            const isLeft = armL >= armR;
            const armAbsRot = Math.abs(gpuBones[isLeft ? 3 : 5]?.rotRad ?? 0);
            if (armAbsRot > 0.72) {
              const tHigh = Math.min(1, (armAbsRot - 0.72) / 0.65);
              const dqsMix = tHigh * tHigh * (3 - 2 * tHigh) * 0.62;
              evaluatePolarCoRPoint2D(
                px,
                py,
                isLeft ? shLPivX : shRPivX,
                isLeft ? shLPivY : shRPivY,
                true,
                gpuBones,
                b0,
                b1,
                b2,
                b3,
                w0,
                w1,
                w2,
                w3,
                _dynShOut
              );
              const invMix = 1 - dqsMix;
              j00 = j00 * invMix + _dynShOut.j00 * dqsMix;
              j01 = j01 * invMix + _dynShOut.j01 * dqsMix;
              j10 = j10 * invMix + _dynShOut.j10 * dqsMix;
              j11 = j11 * invMix + _dynShOut.j11 * dqsMix;
            }
          }
        }
      }

      const off = vi * DYN_VERTEX_FLOATS;
      _dynInterleavedF32[off + 0] = sx;
      _dynInterleavedF32[off + 1] = sy;
      _dynInterleavedF32[off + 2] = u;
      _dynInterleavedF32[off + 3] = v;
      _dynInterleavedF32[off + 4] = shVal;
      _dynInterleavedF32[off + 5] = j00;
      _dynInterleavedF32[off + 6] = j01;
      _dynInterleavedF32[off + 7] = j10;
      _dynInterleavedF32[off + 8] = j11;
    }

    const vboView = _dynInterleavedF32.subarray(0, neededFloats);
    const vboBytes = vboView.byteLength;
    gl.bindBuffer(gl.ARRAY_BUFFER, res.dynVbo);
    if (vboBytes > res.dynVboCapBytes) {
      const nextCap = Math.max(vboBytes, res.dynVboCapBytes * 2);
      gl.bufferData(gl.ARRAY_BUFFER, nextCap, gl.DYNAMIC_DRAW);
      res.dynVboCapBytes = nextCap;
    }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, vboView);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    const fullTris = isMirrored && mesh.trianglesMirrored ? mesh.trianglesMirrored : mesh.triangles;
    const tris =
      layerFilter !== 'all' && mesh.vertexRegion && mesh.vertexRegion.length >= vCount
        ? getFilteredLayerIndices(mesh, isMirrored, layerFilter, opts?.backArmRegion).indices
        : fullTris;
    if (tris.length > 0) {
      const useU32 = vCount > 65535 || tris instanceof Uint32Array;
      const idxArray =
        useU32 && !(tris instanceof Uint32Array) ? new Uint32Array(tris) : tris;
      const iboBytes = idxArray.byteLength;

      gl.useProgram(res.dynMeshProg);
      gl.uniform2f(res.dynU.uFboView, fboW, fboH);
      gl.uniform1f(res.dynU.uFboScale, fboScale);

      bindKlausAndTextures(
        gl,
        res,
        res.dynU.klaus,
        handle.texColor,
        handle.texNormal,
        handle.texFaceAuxAtlas,
        klausResolved,
        hasMirror
      );

      gl.bindVertexArray(res.dynVao);
      if (iboBytes > res.dynIboCapBytes) {
        const nextIboCap = Math.max(iboBytes, res.dynIboCapBytes * 2);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.dynIbo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, nextIboCap, gl.DYNAMIC_DRAW);
        res.dynIboCapBytes = nextIboCap;
      }
      gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, 0, idxArray);
      gl.drawElements(
        gl.TRIANGLES,
        tris.length,
        useU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
        0
      );
      gl.bindVertexArray(null);
    }

    return finishFboResolveAndBlitTo2D(
      ctx,
      state,
      res,
      fboW,
      fboH,
      bufH,
      ox,
      oy,
      cw,
      ch,
      useHalo,
      usedMsaa
    );
  } catch {
    return false;
  }
}

/**
 * Automatic backend dispatcher:
 *  - Hardware WebGL2 GPU -> `renderConformingMeshWebGL` (`#version 300 es`)
 *  - Software Renderer / CPU Forced / WebGL Context Lost -> `renderConformingMeshCpuScanline`
 *  - Mocked / Minimal 2D Context Fallback -> `renderConformingMeshLegacyClip2D`
 */
export function renderConformingMeshAuto(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement,
  mesh: ConformingSkinnedMesh,
  positions: Float32Array,
  opts?: RenderSkinnedMeshOptions
): void {
  const preferWebGL = !opts?.forceCpuRaster && !probeSoftwareRenderer();
  if (preferWebGL && renderConformingMeshWebGL(ctx, sourceCanvas, mesh, positions, opts)) {
    return;
  }
  if (renderConformingMeshCpuScanline(ctx, sourceCanvas, mesh, positions, opts)) {
    return;
  }
  renderConformingMeshLegacyClip2D(ctx, sourceCanvas, mesh, positions, opts);
}

export function renderConformingMeshCanvas2D(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement,
  mesh: ConformingSkinnedMesh,
  positions: Float32Array,
  opts?: RenderSkinnedMeshOptions
): void {
  if (renderConformingMeshCpuScanline(ctx, sourceCanvas, mesh, positions, opts)) {
    return;
  }
  renderConformingMeshLegacyClip2D(ctx, sourceCanvas, mesh, positions, opts);
}

// ============================================================================
// Socket World-Point & Canvas2D Backing Helpers (Preserved for Unit Tests & Legacy Clip Fallback)
// ============================================================================

const _socketCanvasCache = new WeakMap<object, HTMLCanvasElement>();
const _klausSocketCache = new WeakMap<
  HTMLCanvasElement,
  { key: string; canvas: HTMLCanvasElement }
>();

function getOrBuildSocketPatchCanvas(
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): HTMLCanvasElement | null {
  if (typeof document === 'undefined' || w < 1 || h < 1 || rgba.length < w * h * 4) return null;
  let c = _socketCanvasCache.get(rgba);
  if (c && c.width === w && c.height === h) return c;
  c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const pctx = c.getContext('2d');
  if (!pctx) return null;
  const img = pctx.createImageData(w, h);
  img.data.set(rgba.subarray(0, w * h * 4));
  pctx.putImageData(img, 0, 0);
  _socketCanvasCache.set(rgba, c);
  return c;
}

function getKlausLitSocketPatchCanvas(
  patchCanvas: HTMLCanvasElement,
  klausLight?: KlausLightConfig | FlexibleKlausLightInput | null
): HTMLCanvasElement {
  const resolved = resolveKlausLightParams(klausLight, _klausScratch);
  if (!resolved || resolved.shadowStrength <= 0.01) return patchCanvas;

  const ndl = resolved.lz;
  const wrapCutoff = RENDER_PARITY_SPEC.KLAUS_SPEC.SHADOW_WRAP + 0.1;
  if (ndl >= wrapCutoff) return patchCanvas;

  const t = Math.min(1, Math.max(0, (wrapCutoff - ndl) * 2.1)) * resolved.shadowStrength;
  if (t <= 0.005) return patchCanvas;

  const sr = Math.round(resolved.shadowR * 255);
  const sg = Math.round(resolved.shadowG * 255);
  const sb = Math.round(resolved.shadowB * 255);
  const key = `${sr}_${sg}_${sb}_${t.toFixed(3)}`;

  const cached = _klausSocketCache.get(patchCanvas);
  if (cached && cached.key === key) return cached.canvas;

  const c = cached?.canvas ?? document.createElement('canvas');
  c.width = patchCanvas.width;
  c.height = patchCanvas.height;
  const lctx = c.getContext('2d');
  if (!lctx) return patchCanvas;
  lctx.clearRect(0, 0, c.width, c.height);
  lctx.globalCompositeOperation = 'source-over';
  lctx.globalAlpha = 1;
  lctx.drawImage(patchCanvas, 0, 0);
  lctx.globalCompositeOperation = 'source-atop';
  lctx.fillStyle = `rgb(${sr}, ${sg}, ${sb})`;
  lctx.globalAlpha = t;
  lctx.fillRect(0, 0, c.width, c.height);
  lctx.globalAlpha = 1;
  lctx.globalCompositeOperation = 'source-over';

  _klausSocketCache.set(patchCanvas, { key, canvas: c });
  return c;
}

export function evaluateSocketSubPatchWorldPoint(
  sub: SocketSubPatch,
  bones: readonly GpuBoneTransform2D[],
  bounds: { x: number; y: number; w: number; h: number },
  uNorm: number,
  vNorm: number,
  mirrorAxisX?: number | null
): { x: number; y: number } {
  const b =
    bones[sub.boneIndex] ??
    bones[1] ??
    bones[0] ?? { m00: 1, m01: 0, tx: 0, m10: 0, m11: 1, ty: 0, rotRad: 0 };
  const lx = uNorm * bounds.w;
  const ly = vNorm * bounds.h;
  const rawX = bounds.x + (b.m00 * lx + b.m01 * ly + b.tx);
  const y = bounds.y + (b.m10 * lx + b.m11 * ly + b.ty);
  const x = mirrorAxisX !== null && mirrorAxisX !== undefined ? 2 * mirrorAxisX - rawX : rawX;
  return { x, y };
}

export function drawInpaintedSocketBackingPass(
  ctx: CanvasRenderingContext2D,
  mesh: ConformingSkinnedMesh,
  bonesOrChest: readonly GpuBoneTransform2D[] | GpuBoneTransform2D | undefined,
  bounds: { x: number; y: number; w: number; h: number },
  mirrorAxisX?: number | null,
  klausLight?: KlausLightConfig | FlexibleKlausLightInput | null
): boolean {
  if (!mesh.inpaintedDims || !bonesOrChest) return false;
  const srcW = mesh.inpaintedDims.w;
  const srcH = mesh.inpaintedDims.h;
  if (srcW < 8 || srcH < 8) return false;

  const isArray = Array.isArray(bonesOrChest);
  const boneList: readonly GpuBoneTransform2D[] | null = isArray
    ? (bonesOrChest as readonly GpuBoneTransform2D[])
    : null;
  const fallbackBone: GpuBoneTransform2D | undefined = isArray
    ? boneList![1] ?? boneList![0]
    : (bonesOrChest as GpuBoneTransform2D);

  if (
    !fallbackBone ||
    !Number.isFinite(fallbackBone.m00) ||
    !Number.isFinite(fallbackBone.m11) ||
    !Number.isFinite(fallbackBone.tx) ||
    !Number.isFinite(fallbackBone.ty)
  ) {
    return false;
  }

  if (
    mesh.inpaintedSubPatches &&
    mesh.inpaintedSubPatches.length > 0 &&
    boneList &&
    boneList.length > 0
  ) {
    let drewAny = false;
    for (const sub of mesh.inpaintedSubPatches) {
      const subCanvas = getOrBuildSocketPatchCanvas(sub.rgba, sub.w, sub.h);
      if (!subCanvas) continue;
      const bone = boneList[sub.boneIndex] ?? fallbackBone;
      if (!Number.isFinite(bone.m00) || !Number.isFinite(bone.tx)) continue;

      const litCanvas = getKlausLitSocketPatchCanvas(subCanvas, klausLight);
      const rx = (sub.x / srcW) * bounds.w;
      const ry = (sub.y / srcH) * bounds.h;
      const rw = (sub.w / srcW) * bounds.w;
      const rh = (sub.h / srcH) * bounds.h;

      ctx.save();
      if (mirrorAxisX !== null && mirrorAxisX !== undefined) {
        ctx.translate(2 * mirrorAxisX, 0);
        ctx.scale(-1, 1);
      }
      ctx.translate(bounds.x, bounds.y);
      ctx.transform(bone.m00, bone.m10, bone.m01, bone.m11, bone.tx, bone.ty);
      ctx.drawImage(litCanvas, rx, ry, rw, rh);
      ctx.restore();
      drewAny = true;
    }
    if (drewAny) return true;
  }

  if (!mesh.inpaintedSocketOnlyRgba) return false;
  const basePatch = getOrBuildSocketPatchCanvas(mesh.inpaintedSocketOnlyRgba, srcW, srcH);
  if (!basePatch) return false;

  const patchCanvas = getKlausLitSocketPatchCanvas(basePatch, klausLight);
  ctx.save();
  if (mirrorAxisX !== null && mirrorAxisX !== undefined) {
    ctx.translate(2 * mirrorAxisX, 0);
    ctx.scale(-1, 1);
  }
  ctx.translate(bounds.x, bounds.y);
  ctx.transform(
    fallbackBone.m00,
    fallbackBone.m10,
    fallbackBone.m01,
    fallbackBone.m11,
    fallbackBone.tx,
    fallbackBone.ty
  );
  ctx.drawImage(patchCanvas, 0, 0, bounds.w, bounds.h);
  ctx.restore();
  return true;
}

function renderConformingMeshLegacyClip2D(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement,
  mesh: ConformingSkinnedMesh,
  positions: Float32Array,
  opts?: RenderSkinnedMeshOptions
): void {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  if (sw < 2 || sh < 2 || mesh.vertexCount < 3) return;

  const layerFilter = opts?.layerFilter ?? 'all';
  const isArmOnly = layerFilter === 'arm_back' || layerFilter === 'arm_front';

  if (!isArmOnly && !opts?.isReflection && opts?.gpuBones && opts.gpuBones.length > 1 && opts?.bounds) {
    drawInpaintedSocketBackingPass(
      ctx,
      mesh,
      opts.gpuBones,
      opts.bounds,
      opts.mirrorAxisX,
      opts.klausLight
    );
  }

  const isMirrored = Boolean(opts?.mirroredOrder);
  const tris =
    isMirrored && mesh.trianglesMirrored ? mesh.trianglesMirrored : mesh.triangles;
  const uv = mesh.restUV;
  const mirrorAxisX = opts?.mirrorAxisX ?? null;
  const vReg =
    layerFilter !== 'all' && mesh.vertexRegion && mesh.vertexRegion.length >= mesh.vertexCount
      ? mesh.vertexRegion
      : null;
  const backReg: 2 | 3 = opts?.backArmRegion ?? (isMirrored ? 2 : 3);
  const frontReg: 2 | 3 = backReg === 2 ? 3 : 2;

  for (let i = 0; i + 2 < tris.length; i += 3) {
    const i0 = tris[i];
    const i1 = tris[i + 1];
    const i2 = tris[i + 2];

    if (vReg) {
      const r0 = vReg[i0];
      const r1 = vReg[i1];
      const r2 = vReg[i2];
      const domReg = r0 === r1 || r0 === r2 ? r0 : r1 === r2 ? r1 : r0;
      if (layerFilter === 'arm_back') {
        if (domReg !== backReg) continue;
      } else if (layerFilter === 'arm_front') {
        if (domReg !== frontReg) continue;
      } else if (layerFilter === 'body_no_arms') {
        if (domReg === 2 || domReg === 3) continue;
      }
    }

    const sx0 = uv[i0 * 2] * sw;
    const sy0 = uv[i0 * 2 + 1] * sh;
    const sx1 = uv[i1 * 2] * sw;
    const sy1 = uv[i1 * 2 + 1] * sh;
    const sx2 = uv[i2 * 2] * sw;
    const sy2 = uv[i2 * 2 + 1] * sh;

    const rawDx0 = positions[i0 * 2];
    const rawDx1 = positions[i1 * 2];
    const rawDx2 = positions[i2 * 2];
    const dx0 = mirrorAxisX !== null ? 2 * mirrorAxisX - rawDx0 : rawDx0;
    const dy0 = positions[i0 * 2 + 1];
    const dx1 = mirrorAxisX !== null ? 2 * mirrorAxisX - rawDx1 : rawDx1;
    const dy1 = positions[i1 * 2 + 1];
    const dx2 = mirrorAxisX !== null ? 2 * mirrorAxisX - rawDx2 : rawDx2;
    const dy2 = positions[i2 * 2 + 1];

    const denom = sx0 * (sy1 - sy2) + sx1 * (sy2 - sy0) + sx2 * (sy0 - sy1);
    if (Math.abs(denom) < 1e-4) continue;

    const cx = (dx0 + dx1 + dx2) / 3;
    const cy = (dy0 + dy1 + dy2) / 3;
    const expand = (px: number, py: number): [number, number] => {
      const vx = px - cx;
      const vy = py - cy;
      const len = Math.hypot(vx, vy) || 1;
      return [px + (vx / len) * 0.45, py + (vy / len) * 0.45];
    };
    const [ex0, ey0] = expand(dx0, dy0);
    const [ex1, ey1] = expand(dx1, dy1);
    const [ex2, ey2] = expand(dx2, dy2);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(ex0, ey0);
    ctx.lineTo(ex1, ey1);
    ctx.lineTo(ex2, ey2);
    ctx.closePath();
    ctx.clip();

    const a = (dx0 * (sy1 - sy2) + dx1 * (sy2 - sy0) + dx2 * (sy0 - sy1)) / denom;
    const b = (dy0 * (sy1 - sy2) + dy1 * (sy2 - sy0) + dy2 * (sy0 - sy1)) / denom;
    const c = (dx0 * (sx2 - sx1) + dx1 * (sx0 - sx2) + dx2 * (sx1 - sx0)) / denom;
    const d = (dy0 * (sx2 - sx1) + dy1 * (sx0 - sx2) + dy2 * (sx1 - sx0)) / denom;
    const e =
      (dx0 * (sx1 * sy2 - sx2 * sy1) +
        dx1 * (sx2 * sy0 - sx0 * sy2) +
        dx2 * (sx0 * sy1 - sx1 * sy0)) /
      denom;
    const f =
      (dy0 * (sx1 * sy2 - sx2 * sy1) +
        dy1 * (sx2 * sy0 - sx0 * sy2) +
        dy2 * (sx0 * sy1 - sx1 * sy0)) /
      denom;

    ctx.transform(a, b, c, d, e, f);
    ctx.drawImage(sourceCanvas, 0, 0);
    ctx.restore();
  }
}

/** Backward-compatible / canonical alias for `renderConformingMeshWebGLGpuSkinned`. */
export const renderSkinnedMeshWithWebGL2 = renderConformingMeshWebGLGpuSkinned;

// ============================================================================
// Faz 3 Stream 3B — Scene-Graph Pass 1–4 Orchestration (`Pass 1b-Smear`, `Pass 2a..4`)
// ============================================================================

export interface SceneGraphPassResources {
  width: number;
  height: number;
  tileGridW: number;
  tileGridH: number;
  reflW: number;
  reflH: number;
  formatSpec: FboAttachmentFormatSpec;
  disposed: boolean;
  quadVao: WebGLVertexArrayObject;
  quadVbo: WebGLBuffer;
  pass1MrtFbo: WebGLFramebuffer;
  tileMaxFbo: WebGLFramebuffer;
  tileDilateFbo: WebGLFramebuffer;
  smearCompFbo: WebGLFramebuffer;
  puddleReflFbo: WebGLFramebuffer;
  shadowApplyFbo: WebGLFramebuffer;
  outlineFbo: WebGLFramebuffer;
  fgColorTex: WebGLTexture;
  fgMetaTex: WebGLTexture;
  rtVelTex: WebGLTexture;
  tileMaxVelTex: WebGLTexture;
  tileDilatedVelTex: WebGLTexture;
  fgSmearedTex: WebGLTexture;
  worldReflTex: WebGLTexture;
  texPracticalShadows: WebGLTexture;
  fgShadowedTex: WebGLTexture;
  fgOutlinedTex: WebGLTexture;
  bgSharpTex: WebGLTexture;
  bgDepthTex: WebGLTexture;
  occMaskTex: WebGLTexture;
  shaftsTex: WebGLTexture;
  bgMipTex: WebGLTexture;
  fgAlphaMipTex: WebGLTexture;
  sceneLitTex: WebGLTexture;
  mrtVelProg: WebGLProgram;
  tileMaxProg: WebGLProgram;
  tileDilateProg: WebGLProgram;
  smearCompProg: WebGLProgram;
  puddleReflProg: WebGLProgram;
  shadowApplyProg: WebGLProgram;
  mrtUboRing: WebGLBuffer | null;
  mrtUboLayout: UboRingSlotLayout | null;
  mrtFilterIbo?: WebGLBuffer | null;
  mrtNeutralNormalTex: WebGLTexture | null;
  mrtDummyFaceMorphTex: WebGLTexture | null;
  mrtDummyBoneTex: WebGLTexture | null;
  mrtDummyFaceAuxTex: WebGLTexture | null;
  level1Graph: Level1RelightingGraph | null;
  level2Res: Level2StylizationResources | null;
}

const _activeSceneGraphs = new Set<{
  gl: WebGL2RenderingContext;
  sg: SceneGraphPassResources;
}>();

function allocSgTex(
  gl: WebGL2RenderingContext,
  internalFormat: number,
  w: number,
  h: number,
  format: number,
  type: number,
  linear = true
): WebGLTexture | null {
  const tex = gl.createTexture();
  if (!tex) return null;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const filter = linear ? gl.LINEAR : gl.NEAREST;
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

function attachAndVerifyFbo(
  gl: WebGL2RenderingContext,
  fbo: WebGLFramebuffer,
  attachments: readonly WebGLTexture[],
  fallbackToRgba8?: () => void
): boolean {
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  const drawBufs: number[] = [];
  for (let i = 0; i < attachments.length; i++) {
    const att = GL_COLOR_ATTACHMENT0 + i;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, att, gl.TEXTURE_2D, attachments[i], 0);
    drawBufs.push(att);
  }
  if (typeof gl.drawBuffers === 'function') {
    gl.drawBuffers(drawBufs);
  }
  const complete = gl.FRAMEBUFFER_COMPLETE ?? GL_FRAMEBUFFER_COMPLETE;
  if (typeof gl.checkFramebufferStatus === 'function') {
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== complete) {
      if (fallbackToRgba8) {
        fallbackToRgba8();
        for (let i = 0; i < attachments.length; i++) {
          gl.framebufferTexture2D(
            gl.FRAMEBUFFER,
            GL_COLOR_ATTACHMENT0 + i,
            gl.TEXTURE_2D,
            attachments[i],
            0
          );
        }
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== complete) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          return false;
        }
      } else {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return false;
      }
    }
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return true;
}

export function createSceneGraphPassResources(
  gl: WebGL2RenderingContext,
  opts?: { width?: number; height?: number; hasFloatFbo?: boolean; enableLevel2?: boolean }
): SceneGraphPassResources | null {
  if (!gl || (typeof gl.isContextLost === 'function' && gl.isContextLost())) return null;

  const width = Math.max(64, Math.min(2048, (opts?.width ?? 1280) | 0));
  const height = Math.max(64, Math.min(2048, (opts?.height ?? 720) | 0));
  const tileGridW = Math.max(1, Math.ceil(width / 16));
  const tileGridH = Math.max(1, Math.ceil(height / 16));
  const reflW = Math.max(32, width >> 1);
  const reflH = Math.max(32, height >> 1);

  const hasFloatFbo =
    opts?.hasFloatFbo !== undefined ? opts.hasFloatFbo : probeWebGL2Capabilities().hasFloatFbo;
  const formatSpec = selectFboAttachmentFormatSpec(hasFloatFbo);

  const mrtVelProg = linkEs300Program(gl, VERT_MRT_VEL_ES300_SRC, FRAG_MRT_VEL_ES300_SRC, true);
  const tileMaxProg = linkEs300Program(
    gl,
    VERT_SMEAR_QUAD_ES300_SRC,
    FRAG_TILE_MAX_16X16_ES300_SRC,
    false
  );
  const tileDilateProg = linkEs300Program(
    gl,
    VERT_SMEAR_QUAD_ES300_SRC,
    FRAG_TILE_DILATE_3X3_ES300_SRC,
    false
  );
  const smearCompProg = linkEs300Program(
    gl,
    VERT_SMEAR_QUAD_ES300_SRC,
    FRAG_SMEAR_COMPOSITE_ES300_SRC,
    false
  );
  const puddleReflProg = linkEs300Program(
    gl,
    VERT_SMEAR_QUAD_ES300_SRC,
    FRAG_PASS2A_PUDDLE_REFL_ES300_SRC,
    false
  );
  const shadowApplyProg = linkEs300Program(
    gl,
    VERT_SMEAR_QUAD_ES300_SRC,
    FRAG_PASS2C_SHADOW_APPLY_ES300_SRC,
    false
  );

  if (
    !mrtVelProg ||
    !tileMaxProg ||
    !tileDilateProg ||
    !smearCompProg ||
    !puddleReflProg ||
    !shadowApplyProg
  ) {
    if (mrtVelProg) gl.deleteProgram(mrtVelProg);
    if (tileMaxProg) gl.deleteProgram(tileMaxProg);
    if (tileDilateProg) gl.deleteProgram(tileDilateProg);
    if (smearCompProg) gl.deleteProgram(smearCompProg);
    if (puddleReflProg) gl.deleteProgram(puddleReflProg);
    if (shadowApplyProg) gl.deleteProgram(shadowApplyProg);
    return null;
  }

  const level1Graph = createLevel1RelightingGraph(gl, {
    width,
    height,
    hasFloatFbo: formatSpec.hasFloatFbo,
  });
  const level2Res = opts?.enableLevel2 !== false ? createLevel2StylizationResources(gl) : null;
  if (level2Res) {
    bindLevel2UboBlocks(gl, level2Res.programs.actorProg);
  }

  const glAny = gl as unknown as Record<string, number | undefined>;
  const rgbaInternal = formatSpec.hasFloatFbo ? (glAny.RGBA16F ?? GL_RGBA16F) : gl.RGBA8;
  const rgbaType = formatSpec.hasFloatFbo
    ? (glAny.HALF_FLOAT ?? GL_HALF_FLOAT)
    : gl.UNSIGNED_BYTE;
  const rg8Internal = glAny.RG8 ?? GL_RG8;
  const rgFormat = glAny.RG ?? GL_RG;
  const r8Internal = glAny.R8 ?? GL_R8;
  const redFormat = glAny.RED ?? GL_RED;

  const quadVao = gl.createVertexArray();
  const quadVbo = gl.createBuffer();
  const pass1MrtFbo = gl.createFramebuffer();
  const tileMaxFbo = gl.createFramebuffer();
  const tileDilateFbo = gl.createFramebuffer();
  const smearCompFbo = gl.createFramebuffer();
  const puddleReflFbo = gl.createFramebuffer();
  const shadowApplyFbo = gl.createFramebuffer();
  const outlineFbo = gl.createFramebuffer();

  const fgColorTex =
    level1Graph?.fgColorTex ?? allocSgTex(gl, rgbaInternal, width, height, gl.RGBA, rgbaType);
  const fgMetaTex =
    level1Graph?.fgMetaTex ?? allocSgTex(gl, rgbaInternal, width, height, gl.RGBA, rgbaType);
  const rtVelTex = allocSgTex(gl, gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, false);
  const tileMaxVelTex = allocSgTex(
    gl,
    gl.RGBA8,
    tileGridW,
    tileGridH,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    false
  );
  const tileDilatedVelTex = allocSgTex(
    gl,
    gl.RGBA8,
    tileGridW,
    tileGridH,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    false
  );
  const fgSmearedTex = allocSgTex(gl, rgbaInternal, width, height, gl.RGBA, rgbaType);
  const worldReflTex = allocSgTex(gl, gl.RGBA8, reflW, reflH, gl.RGBA, gl.UNSIGNED_BYTE);
  const texPracticalShadows =
    level1Graph?.practicalShadowTex ??
    allocSgTex(
      gl,
      rg8Internal,
      LEVEL1_SHADOW_TEX_W,
      LEVEL1_SHADOW_TEX_H,
      rgFormat,
      gl.UNSIGNED_BYTE
    );
  const fgShadowedTex =
    level1Graph?.fgShadowedTex ?? allocSgTex(gl, rgbaInternal, width, height, gl.RGBA, rgbaType);
  const fgOutlinedTex = allocSgTex(gl, rgbaInternal, width, height, gl.RGBA, rgbaType);
  const bgSharpTex =
    level1Graph?.bgSharpTex ?? allocSgTex(gl, rgbaInternal, width, height, gl.RGBA, rgbaType);
  const bgDepthTex = allocSgTex(
    gl,
    formatSpec.hasFloatFbo ? (glAny.R16F ?? r8Internal) : r8Internal,
    width,
    height,
    redFormat,
    formatSpec.hasFloatFbo ? (glAny.HALF_FLOAT ?? GL_HALF_FLOAT) : gl.UNSIGNED_BYTE,
    false
  );
  const occMaskTex = allocSgTex(
    gl,
    r8Internal,
    LEVEL1_KAWASE_BASE_W,
    LEVEL1_KAWASE_BASE_H,
    redFormat,
    gl.UNSIGNED_BYTE
  );
  const shaftsTex =
    level1Graph?.shaftsTex ??
    allocSgTex(
      gl,
      gl.RGBA8,
      LEVEL1_KAWASE_BASE_W,
      LEVEL1_KAWASE_BASE_H,
      gl.RGBA,
      gl.UNSIGNED_BYTE
    );
  const bgMipTex =
    level1Graph?.bgMipTex ??
    allocSgTex(gl, rgbaInternal, LEVEL1_KAWASE_BASE_W, LEVEL1_KAWASE_BASE_H, gl.RGBA, rgbaType);
  const fgAlphaMipTex =
    level1Graph?.fgAlphaMipTex ??
    allocSgTex(
      gl,
      r8Internal,
      LEVEL1_KAWASE_BASE_W,
      LEVEL1_KAWASE_BASE_H,
      redFormat,
      gl.UNSIGNED_BYTE
    );
  const sceneLitTex =
    level1Graph?.sceneLitTex ?? allocSgTex(gl, rgbaInternal, width, height, gl.RGBA, rgbaType);

  if (
    !quadVao ||
    !quadVbo ||
    !pass1MrtFbo ||
    !tileMaxFbo ||
    !tileDilateFbo ||
    !smearCompFbo ||
    !puddleReflFbo ||
    !shadowApplyFbo ||
    !outlineFbo ||
    !fgColorTex ||
    !fgMetaTex ||
    !rtVelTex ||
    !tileMaxVelTex ||
    !tileDilatedVelTex ||
    !fgSmearedTex ||
    !worldReflTex ||
    !texPracticalShadows ||
    !fgShadowedTex ||
    !fgOutlinedTex ||
    !bgSharpTex ||
    !bgDepthTex ||
    !occMaskTex ||
    !shaftsTex ||
    !bgMipTex ||
    !fgAlphaMipTex ||
    !sceneLitTex
  ) {
    if (level1Graph) disposeLevel1RelightingGraph(gl, level1Graph);
    if (level2Res) disposeLevel2StylizationResources(gl, level2Res);
    gl.deleteProgram(mrtVelProg);
    gl.deleteProgram(tileMaxProg);
    gl.deleteProgram(tileDilateProg);
    gl.deleteProgram(smearCompProg);
    gl.deleteProgram(puddleReflProg);
    gl.deleteProgram(shadowApplyProg);
    if (quadVao) gl.deleteVertexArray(quadVao);
    if (quadVbo) gl.deleteBuffer(quadVbo);
    for (const fb of [
      pass1MrtFbo,
      tileMaxFbo,
      tileDilateFbo,
      smearCompFbo,
      puddleReflFbo,
      shadowApplyFbo,
      outlineFbo,
    ]) {
      if (fb) gl.deleteFramebuffer(fb);
    }
    for (const tex of [
      rtVelTex,
      tileMaxVelTex,
      tileDilatedVelTex,
      fgSmearedTex,
      worldReflTex,
      fgOutlinedTex,
      bgDepthTex,
      occMaskTex,
    ]) {
      if (tex) gl.deleteTexture(tex);
    }
    if (!level1Graph) {
      for (const tex of [
        fgColorTex,
        fgMetaTex,
        texPracticalShadows,
        fgShadowedTex,
        bgSharpTex,
        shaftsTex,
        bgMipTex,
        fgAlphaMipTex,
        sceneLitTex,
      ]) {
        if (tex) gl.deleteTexture(tex);
      }
    }
    return null;
  }

  gl.bindVertexArray(quadVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  // Verify FBO completeness with deterministic RGBA8 fallback if MRT/float/RG8 fails
  const fallbackMrtToRgba8 = () => {
    for (const tex of [fgColorTex, fgMetaTex, rtVelTex]) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  };
  attachAndVerifyFbo(
    gl,
    pass1MrtFbo,
    [fgColorTex, fgMetaTex, rtVelTex],
    fallbackMrtToRgba8
  );
  attachAndVerifyFbo(gl, tileMaxFbo, [tileMaxVelTex]);
  attachAndVerifyFbo(gl, tileDilateFbo, [tileDilatedVelTex]);
  attachAndVerifyFbo(gl, smearCompFbo, [fgSmearedTex], () => {
    gl.bindTexture(gl.TEXTURE_2D, fgSmearedTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  });
  attachAndVerifyFbo(gl, puddleReflFbo, [worldReflTex]);
  attachAndVerifyFbo(gl, shadowApplyFbo, [fgShadowedTex], () => {
    gl.bindTexture(gl.TEXTURE_2D, fgShadowedTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  });
  attachAndVerifyFbo(gl, outlineFbo, [fgOutlinedTex], () => {
    gl.bindTexture(gl.TEXTURE_2D, fgOutlinedTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  });

  const sg: SceneGraphPassResources = {
    width,
    height,
    tileGridW,
    tileGridH,
    reflW,
    reflH,
    formatSpec,
    disposed: false,
    quadVao,
    quadVbo,
    pass1MrtFbo,
    tileMaxFbo,
    tileDilateFbo,
    smearCompFbo,
    puddleReflFbo,
    shadowApplyFbo,
    outlineFbo,
    fgColorTex,
    fgMetaTex,
    rtVelTex,
    tileMaxVelTex,
    tileDilatedVelTex,
    fgSmearedTex,
    worldReflTex,
    texPracticalShadows,
    fgShadowedTex,
    fgOutlinedTex,
    bgSharpTex,
    bgDepthTex,
    occMaskTex,
    shaftsTex,
    bgMipTex,
    fgAlphaMipTex,
    sceneLitTex,
    mrtVelProg,
    tileMaxProg,
    tileDilateProg,
    smearCompProg,
    puddleReflProg,
    shadowApplyProg,
    mrtUboRing: null,
    mrtUboLayout: null,
    mrtFilterIbo: null,
    mrtNeutralNormalTex: null,
    mrtDummyFaceMorphTex: null,
    mrtDummyBoneTex: null,
    mrtDummyFaceAuxTex: null,
    level1Graph,
    level2Res,
  };

  _activeSceneGraphs.add({ gl, sg });
  return sg;
}

export function disposeSceneGraphPassResources(
  gl: WebGL2RenderingContext,
  sg?: SceneGraphPassResources | null
): void {
  if (!sg || sg.disposed) return;
  sg.disposed = true;
  for (const entry of _activeSceneGraphs) {
    if (entry.sg === sg) {
      _activeSceneGraphs.delete(entry);
      break;
    }
  }
  try {
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return;
    if (sg.level1Graph) {
      disposeLevel1RelightingGraph(gl, sg.level1Graph);
    }
    if (sg.level2Res) {
      disposeLevel2StylizationResources(gl, sg.level2Res);
    }
    gl.deleteProgram(sg.mrtVelProg);
    gl.deleteProgram(sg.tileMaxProg);
    gl.deleteProgram(sg.tileDilateProg);
    gl.deleteProgram(sg.smearCompProg);
    gl.deleteProgram(sg.puddleReflProg);
    gl.deleteProgram(sg.shadowApplyProg);
    gl.deleteVertexArray(sg.quadVao);
    gl.deleteBuffer(sg.quadVbo);
    if (sg.mrtUboRing) gl.deleteBuffer(sg.mrtUboRing);
    if (sg.mrtFilterIbo) {
      gl.deleteBuffer(sg.mrtFilterIbo);
      sg.mrtFilterIbo = null;
    }
    gl.deleteFramebuffer(sg.pass1MrtFbo);
    gl.deleteFramebuffer(sg.tileMaxFbo);
    gl.deleteFramebuffer(sg.tileDilateFbo);
    gl.deleteFramebuffer(sg.smearCompFbo);
    gl.deleteFramebuffer(sg.puddleReflFbo);
    gl.deleteFramebuffer(sg.shadowApplyFbo);
    gl.deleteFramebuffer(sg.outlineFbo);
    for (const tex of [
      sg.rtVelTex,
      sg.tileMaxVelTex,
      sg.tileDilatedVelTex,
      sg.fgSmearedTex,
      sg.worldReflTex,
      sg.fgOutlinedTex,
      sg.bgDepthTex,
      sg.occMaskTex,
      sg.mrtNeutralNormalTex,
      sg.mrtDummyFaceMorphTex,
      sg.mrtDummyBoneTex,
      sg.mrtDummyFaceAuxTex,
    ]) {
      if (tex) gl.deleteTexture(tex);
    }
    if (!sg.level1Graph) {
      for (const tex of [
        sg.fgColorTex,
        sg.fgMetaTex,
        sg.texPracticalShadows,
        sg.fgShadowedTex,
        sg.bgSharpTex,
        sg.shaftsTex,
        sg.bgMipTex,
        sg.fgAlphaMipTex,
        sg.sceneLitTex,
      ]) {
        gl.deleteTexture(tex);
      }
    }
  } catch {
    // Ignore GL cleanup errors during context loss teardown
  }
}

export function disposeAllSceneGraphPassResources(): void {
  const entries = Array.from(_activeSceneGraphs);
  _activeSceneGraphs.clear();
  for (const entry of entries) {
    disposeSceneGraphPassResources(entry.gl, entry.sg);
  }
}

export interface Pass1bSmearResult {
  applied: boolean;
  activeFgTex: WebGLTexture;
  boundUnits: typeof PASS1B_SMEAR_TEXTURE_UNITS;
}

/**
 * `Pass 1b-Smear`: `16x16` `Tile-Max` -> `3x3` `Tile-Dilate` -> `7-tap` `FRAG_SMEAR_COMPOSITE_ES300_SRC`
 * using locked `FR-06` texture units (`0: u_actorBaseColorTex`, `1: u_actorVelTex` / `u_tileMaxVelTex`).
 */
export function renderPass1bSmear(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources,
  opts?: { smearEnv?: number; velThresholdPx?: number; targetFbo?: WebGLFramebuffer | null }
): Pass1bSmearResult {
  const smearEnv = opts?.smearEnv ?? 0;
  if (sg.disposed || smearEnv <= 0.001) {
    return {
      applied: false,
      activeFgTex: sg.fgColorTex,
      boundUnits: PASS1B_SMEAR_TEXTURE_UNITS,
    };
  }

  const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
  gl.disable(gl.BLEND);

  // Step 1: 16x16 Tile-Max downsample (UNIT 1: u_actorVelTex)
  gl.bindFramebuffer(gl.FRAMEBUFFER, sg.tileMaxFbo);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    GL_COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    sg.tileMaxVelTex,
    0
  );
  gl.viewport(0, 0, sg.tileGridW, sg.tileGridH);
  gl.useProgram(sg.tileMaxProg);
  gl.activeTexture(tex0 + PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_VEL_OR_TILE_MAX);
  gl.bindTexture(gl.TEXTURE_2D, sg.rtVelTex);
  const uActorVel = gl.getUniformLocation(sg.tileMaxProg, 'u_actorVelTex');
  if (uActorVel) gl.uniform1i(uActorVel, PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_VEL_OR_TILE_MAX);
  gl.bindVertexArray(sg.quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // Step 2: 3x3 Tile-Dilate (UNIT 1: u_tileMaxVelTex)
  gl.bindFramebuffer(gl.FRAMEBUFFER, sg.tileDilateFbo);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    GL_COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    sg.tileDilatedVelTex,
    0
  );
  gl.viewport(0, 0, sg.tileGridW, sg.tileGridH);
  gl.useProgram(sg.tileDilateProg);
  gl.activeTexture(tex0 + PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_VEL_OR_TILE_MAX);
  gl.bindTexture(gl.TEXTURE_2D, sg.tileMaxVelTex);
  const uTileMax1 = gl.getUniformLocation(sg.tileDilateProg, 'u_tileMaxVelTex');
  if (uTileMax1) gl.uniform1i(uTileMax1, PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_VEL_OR_TILE_MAX);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // Step 3: 7-tap Directional Smear Composite (UNIT 0: u_actorBaseColorTex, UNIT 1: u_tileMaxVelTex)
  const targetFbo = opts?.targetFbo !== undefined ? opts.targetFbo : sg.smearCompFbo;
  gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
  if (targetFbo === sg.smearCompFbo) {
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      GL_COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      sg.fgSmearedTex,
      0
    );
  }
  gl.viewport(0, 0, sg.width, sg.height);
  gl.useProgram(sg.smearCompProg);
  gl.activeTexture(tex0 + PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_BASE_COLOR);
  gl.bindTexture(gl.TEXTURE_2D, sg.fgColorTex);
  const uBase = gl.getUniformLocation(sg.smearCompProg, 'u_actorBaseColorTex');
  if (uBase) gl.uniform1i(uBase, PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_BASE_COLOR);

  gl.activeTexture(tex0 + PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_VEL_OR_TILE_MAX);
  gl.bindTexture(gl.TEXTURE_2D, sg.tileDilatedVelTex);
  const uTileMax2 = gl.getUniformLocation(sg.smearCompProg, 'u_tileMaxVelTex');
  if (uTileMax2) gl.uniform1i(uTileMax2, PASS1B_SMEAR_TEXTURE_UNITS.ACTOR_VEL_OR_TILE_MAX);

  const uEnv = gl.getUniformLocation(sg.smearCompProg, 'u_smearEnv');
  const uThresh = gl.getUniformLocation(sg.smearCompProg, 'u_velThresholdPx');
  if (uEnv) gl.uniform1f(uEnv, smearEnv);
  if (uThresh) gl.uniform1f(uThresh, opts?.velThresholdPx ?? SMEAR_SPEC.VEL_THRESH_MIN_PX);

  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  return {
    applied: true,
    activeFgTex: sg.fgSmearedTex,
    boundUnits: PASS1B_SMEAR_TEXTURE_UNITS,
  };
}

export interface Pass2aPuddleReflectionResult {
  skipped: boolean;
  worldReflTex: WebGLTexture;
  boundUnits: typeof PASS2A_PUDDLE_TEXTURE_UNITS;
}

/**
 * `Pass 2a` Puddle Reflection (`FR-06` locked units: `UNIT 0: u_bgPlaneAtlas`, `UNIT 1: u_fgColorTex`).
 * Returns `{ skipped: true }` in `0.0 ms` when `!hasPuddle && floorRoughnessMin >= 0.45` (`VC-03`).
 */
export function renderPass2aPuddleReflection(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources,
  opts: {
    hasPuddle: boolean;
    floorRoughnessMin: number;
    bgPlaneAtlasTex?: WebGLTexture | null;
    fgColorTex?: WebGLTexture | null;
    puddleY?: number;
    reflOpacity?: number;
  }
): Pass2aPuddleReflectionResult {
  if (
    sg.disposed ||
    shouldSkipPass2aPuddleReflection(opts.hasPuddle, opts.floorRoughnessMin)
  ) {
    return {
      skipped: true,
      worldReflTex: sg.worldReflTex,
      boundUnits: PASS2A_PUDDLE_TEXTURE_UNITS,
    };
  }

  const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
  gl.bindFramebuffer(gl.FRAMEBUFFER, sg.puddleReflFbo);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    GL_COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    sg.worldReflTex,
    0
  );
  gl.viewport(0, 0, sg.reflW, sg.reflH);
  gl.disable(gl.BLEND);

  gl.useProgram(sg.puddleReflProg);
  gl.activeTexture(tex0 + PASS2A_PUDDLE_TEXTURE_UNITS.BG_PLANE_ATLAS);
  gl.bindTexture(gl.TEXTURE_2D, opts.bgPlaneAtlasTex ?? sg.bgSharpTex);
  const uBg = gl.getUniformLocation(sg.puddleReflProg, 'u_bgPlaneAtlas');
  if (uBg) gl.uniform1i(uBg, PASS2A_PUDDLE_TEXTURE_UNITS.BG_PLANE_ATLAS);

  gl.activeTexture(tex0 + PASS2A_PUDDLE_TEXTURE_UNITS.FG_COLOR);
  gl.bindTexture(gl.TEXTURE_2D, opts.fgColorTex ?? sg.fgColorTex);
  const uFg = gl.getUniformLocation(sg.puddleReflProg, 'u_fgColorTex');
  if (uFg) gl.uniform1i(uFg, PASS2A_PUDDLE_TEXTURE_UNITS.FG_COLOR);

  const uPuddleY = gl.getUniformLocation(sg.puddleReflProg, 'u_puddleY');
  const uReflOp = gl.getUniformLocation(sg.puddleReflProg, 'u_reflOpacity');
  if (uPuddleY) gl.uniform1f(uPuddleY, opts.puddleY ?? 0.72);
  if (uReflOp) gl.uniform1f(uReflOp, opts.reflOpacity ?? 0.55);

  gl.bindVertexArray(sg.quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  return {
    skipped: false,
    worldReflTex: sg.worldReflTex,
    boundUnits: PASS2A_PUDDLE_TEXTURE_UNITS,
  };
}

/**
 * `Pass 2b/2c`: Practical + Blinn ground shadows (`+l_x` `K20/K21` via `level1RelightingPass.ts`)
 * -> `960x540 RG8` `texPracticalShadows` -> `FBO_FG_Shadowed`.
 */
export function renderPass2bcShadows(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources,
  opts?: {
    activeFgTex?: WebGLTexture | null;
    groundY?: number;
    shadowLengthScale?: number;
  }
): WebGLTexture {
  if (sg.disposed) return sg.fgShadowedTex;
  if (sg.level1Graph) {
    renderLevel1Pass2ShadowsAndPuddles(gl, sg.level1Graph, {
      groundY: opts?.groundY,
      shadowLengthScale: opts?.shadowLengthScale,
    });
  }

  const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
  gl.bindFramebuffer(gl.FRAMEBUFFER, sg.shadowApplyFbo);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    GL_COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    sg.fgShadowedTex,
    0
  );
  gl.viewport(0, 0, sg.width, sg.height);
  gl.disable(gl.BLEND);

  gl.useProgram(sg.shadowApplyProg);
  gl.activeTexture(tex0);
  gl.bindTexture(gl.TEXTURE_2D, opts?.activeFgTex ?? sg.fgColorTex);
  const uFg = gl.getUniformLocation(sg.shadowApplyProg, 'u_fgColorTex');
  if (uFg) gl.uniform1i(uFg, 0);

  gl.activeTexture(tex0 + 1);
  gl.bindTexture(gl.TEXTURE_2D, sg.texPracticalShadows);
  const uSh = gl.getUniformLocation(sg.shadowApplyProg, 'u_practicalShadowTex');
  if (uSh) gl.uniform1i(uSh, 1);

  gl.bindVertexArray(sg.quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  return sg.fgShadowedTex;
}

/**
 * `Pass 3`: Set + 4-Level Dual Kawase bounce downsample/upsample via `level1RelightingPass.ts`.
 */
export function renderPass3SetAndKawase(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources,
  opts?: { bgTex?: WebGLTexture | null }
): WebGLTexture {
  if (!sg.disposed && sg.level1Graph) {
    renderLevel1Pass3SetAndKawase(gl, sg.level1Graph, {
      bgTex: opts?.bgTex ?? sg.bgSharpTex,
    });
  }
  return sg.bgMipTex;
}

/**
 * `Pass 4`: Optional Level 2 Alpha-Gradient + Region-ID outline fusion (`level2StylizationPass.ts`)
 * into intermediate `sg.outlineFbo` (`sg.fgOutlinedTex`), followed by `K17` Light-Wrap + composite
 * (`level1RelightingPass.ts`) as the FINAL draw into `compositeFbo` (`FBO_SceneLit`).
 */
export function renderPass4Composite(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources,
  opts?: {
    targetFbo?: WebGLFramebuffer | null;
    activeFgTex?: WebGLTexture | null;
    wrapStrength?: number;
    minLumaGap?: number;
    bounceRgb?: readonly [number, number, number];
    stylizationMode?: number;
    outlineColor?: readonly [number, number, number, number];
    styleLineWeightPx?: number;
    outlineWidthPx?: number;
  }
): WebGLTexture {
  if (sg.disposed) return sg.sceneLitTex;

  let fgForLightWrap: WebGLTexture | null = opts?.activeFgTex ?? null;

  if ((opts?.stylizationMode ?? 0) >= 2 && sg.level2Res && !sg.level2Res.disposed) {
    const l2 = sg.level2Res;
    const outProg = l2.programs.outlineFusionProg;
    const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;

    gl.bindFramebuffer(gl.FRAMEBUFFER, sg.outlineFbo);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      GL_COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      sg.fgOutlinedTex,
      0
    );
    gl.viewport(0, 0, sg.width, sg.height);
    gl.disable(gl.BLEND);
    gl.useProgram(outProg);

    gl.activeTexture(tex0 + L2_OUTLINE_FUSION_TEXTURE_UNITS.u_resolveColorTex);
    gl.bindTexture(gl.TEXTURE_2D, opts?.activeFgTex ?? sg.fgShadowedTex);
    if (l2.programs.outlineU.uResolveColorTex) {
      gl.uniform1i(
        l2.programs.outlineU.uResolveColorTex,
        L2_OUTLINE_FUSION_TEXTURE_UNITS.u_resolveColorTex
      );
    }

    gl.activeTexture(tex0 + L2_OUTLINE_FUSION_TEXTURE_UNITS.u_fgMetaTex);
    gl.bindTexture(gl.TEXTURE_2D, sg.fgMetaTex);
    if (l2.programs.outlineU.uFgMetaTex) {
      gl.uniform1i(l2.programs.outlineU.uFgMetaTex, L2_OUTLINE_FUSION_TEXTURE_UNITS.u_fgMetaTex);
    }

    gl.activeTexture(tex0 + L2_OUTLINE_FUSION_TEXTURE_UNITS.u_tex);
    gl.bindTexture(gl.TEXTURE_2D, sg.fgColorTex);
    if (l2.programs.outlineU.uTex) {
      gl.uniform1i(l2.programs.outlineU.uTex, L2_OUTLINE_FUSION_TEXTURE_UNITS.u_tex);
    }

    const oc = opts?.outlineColor ?? [0.06, 0.05, 0.06, 1.0];
    if (l2.programs.outlineU.uOutlineColor) {
      gl.uniform4f(l2.programs.outlineU.uOutlineColor, oc[0], oc[1], oc[2], oc[3]);
    }
    if (l2.programs.outlineU.uStyleLineWeightPx) {
      gl.uniform1f(l2.programs.outlineU.uStyleLineWeightPx, opts?.styleLineWeightPx ?? 1.5);
    }
    if (l2.programs.outlineU.uOutlineWidthPx) {
      gl.uniform1f(l2.programs.outlineU.uOutlineWidthPx, opts?.outlineWidthPx ?? 1.5);
    }
    if (l2.programs.outlineU.uHasSourceTex) {
      gl.uniform1f(l2.programs.outlineU.uHasSourceTex, 1.0);
    }

    gl.bindVertexArray(l2.quadVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    fgForLightWrap = sg.fgOutlinedTex;
  }

  if (sg.level1Graph) {
    const prevFgColorTex = sg.level1Graph.fgColorTex;
    if (fgForLightWrap) {
      sg.level1Graph.fgColorTex = fgForLightWrap;
    }
    try {
      renderLevel1Pass4LightWrapAndComposite(gl, sg.level1Graph, {
        targetFbo: opts?.targetFbo,
        wrapStrength: opts?.wrapStrength,
        minLumaGap: opts?.minLumaGap,
        bounceRgb: opts?.bounceRgb,
      });
    } finally {
      sg.level1Graph.fgColorTex = prevFgColorTex;
    }
  }

  return sg.sceneLitTex;
}

export interface SceneGraphActorDrawDescriptor {
  sourceCanvas: HTMLCanvasElement;
  mesh: ConformingSkinnedMesh;
  gpuBones: readonly GpuBoneTransform2D[];
  prevGpuBones?: readonly GpuBoneTransform2D[];
  bounds: { x: number; y: number; w: number; h: number };
  opts?: RenderSkinnedMeshOptions;
}

export interface SceneGraphPass1To4Input {
  actorId: string;
  shotId: string;
  hasMirror?: boolean;
  dtSec?: number;
  stepAgeMs?: number;
  dashEnv?: number;
  inHitStop?: boolean;
  inSnapHold?: boolean;
  pelvisDeltaPx?: number;
  actorDiagPx?: number;
  hasPuddle?: boolean;
  floorRoughnessMin?: number;
  puddleY?: number;
  reflOpacity?: number;
  groundY?: number;
  shadowLengthScale?: number;
  stylizationMode?: number;
  archetypeFlags?: number;
  wrapStrength?: number;
  minLumaGap?: number;
  sceneOptics?: SceneOpticsBlockInput;
  practicalLights?: PracticalLightsBlockInput;
  bgPlaneAtlasTex?: WebGLTexture | null;
  targetFbo?: WebGLFramebuffer | null;
  actorTex?: WebGLTexture | null;
  actorNormalTex?: WebGLTexture | null;
  actorDraws?: readonly SceneGraphActorDrawDescriptor[];
  preserveExistingPass1Mrt?: boolean;
}

export interface SceneGraphPass1To4Result {
  ok: boolean;
  formatSpec: FboAttachmentFormatSpec;
  smearEnv: number;
  resetPrevBoneBlock: boolean;
  smear: Pass1bSmearResult;
  pass2a: Pass2aPuddleReflectionResult;
  fgColorTex: WebGLTexture;
  fgMetaTex: WebGLTexture;
  rtVelTex: WebGLTexture;
  worldReflTex: WebGLTexture;
  texPracticalShadows: WebGLTexture;
  fgShadowedTex: WebGLTexture;
  bgMipTex: WebGLTexture;
  sceneLitTex: WebGLTexture;
}

function ensureSceneGraphMrtUboAndDummies(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources
): boolean {
  if (!sg.mrtUboRing || !sg.mrtUboLayout) {
    const alignParam =
      gl.getParameter(
        (gl as unknown as { UNIFORM_BUFFER_OFFSET_ALIGNMENT?: number })
          .UNIFORM_BUFFER_OFFSET_ALIGNMENT ?? GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT
      ) ?? 256;
    const layout = computeTbdrUboRingLayout(Number(alignParam));
    const ubo = gl.createBuffer();
    if (!ubo) return false;
    gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
    gl.bufferData(gl.UNIFORM_BUFFER, layout.totalBytes, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.UNIFORM_BUFFER, null);
    sg.mrtUboRing = ubo;
    sg.mrtUboLayout = layout;
  }
  if (!sg.mrtNeutralNormalTex) {
    const tex = gl.createTexture();
    if (tex) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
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
        new Uint8Array([128, 128, 255, 255])
      );
      sg.mrtNeutralNormalTex = tex;
    }
  }
  if (!sg.mrtDummyFaceMorphTex) {
    const rgba16f = (gl as unknown as { RGBA16F?: number }).RGBA16F ?? GL_RGBA16F;
    const tex = gl.createTexture();
    if (tex) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, rgba16f, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(4));
      sg.mrtDummyFaceMorphTex = tex;
    }
  }
  if (!sg.mrtDummyBoneTex) {
    const rgba32f = (gl as unknown as { RGBA32F?: number }).RGBA32F ?? GL_RGBA32F;
    const tex = gl.createTexture();
    if (tex) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, rgba32f, 5, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(20));
      sg.mrtDummyBoneTex = tex;
    }
  }
  if (!sg.mrtDummyFaceAuxTex) {
    const tex = gl.createTexture();
    if (tex) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
      sg.mrtDummyFaceAuxTex = tex;
    }
  }
  gl.bindTexture(gl.TEXTURE_2D, null);
  return true;
}

function renderSceneGraphActorDrawsMrt(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources,
  input: SceneGraphPass1To4Input,
  draws: readonly SceneGraphActorDrawDescriptor[],
  smearEnv: number,
  resetPrevBoneBlock: boolean,
  prevEntry: ActorSmearPrevEntry | undefined
): void {
  if (!ensureSceneGraphMrtUboAndDummies(gl, sg) || !sg.mrtUboRing || !sg.mrtUboLayout) return;

  const isLevel2 = (input.stylizationMode ?? 0) >= 2 && Boolean(sg.level2Res && !sg.level2Res.disposed);
  const prog = isLevel2 ? sg.level2Res!.programs.actorProg : sg.mrtVelProg;
  const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
  const epoch = _masterState?.contextEpoch ?? 1;
  const frameId = (_masterState?.frameCounter ?? 0) + 1;

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  if (typeof gl.frontFace === 'function') {
    gl.frontFace(gl.CCW ?? GL_CCW);
  }
  gl.useProgram(prog);

  for (let di = 0; di < draws.length; di++) {
    const d = draws[di];
    if (!d || d.mesh.vertexCount < 3 || d.gpuBones.length === 0) continue;
    const handle = getOrCreateGpuCharacterHandle(
      gl,
      epoch,
      frameId,
      d.sourceCanvas,
      d.mesh,
      { isLevel2, useK8: d.opts?.useK8 }
    );
    if (!handle) continue;

    const effectivePrevBones = resetPrevBoneBlock
      ? d.gpuBones
      : d.prevGpuBones ?? d.opts?.prevGpuBones ?? (prevEntry && prevEntry.prevBones.length > 0 ? prevEntry.prevBones : d.gpuBones);

    const klausResolved = resolveKlausLightParams(d.opts?.klausLight, _klausScratch);
    packBoneArrayTo5Vec4(d.gpuBones, _boneUboScratchF32, MAX_GPU_SKIN_BONES);
    packBoneArrayTo5Vec4(effectivePrevBones, _prevBoneUboScratchF32, MAX_GPU_SKIN_BONES);
    populateSceneOpticsScratch(d.bounds, d.gpuBones.length, klausResolved, {
      ...d.opts,
      stylizationMode: input.stylizationMode ?? d.opts?.stylizationMode,
    });
    populateFacialFrameScratch(handle, d.mesh, d.opts);
    packPracticalLightsBlock(
      input.practicalLights ?? d.opts?.practicalLights ?? DEFAULT_PRACTICAL_LIGHTS_INPUT,
      _practicalLightsScratchF32
    );

    const slot = di % TBDR_UBO_RING_SLOTS;
    const base = slot * sg.mrtUboLayout.slotStrideBytes;
    gl.bindBuffer(gl.UNIFORM_BUFFER, sg.mrtUboRing);
    if (di > 0 && slot === 0) {
      gl.bufferData(gl.UNIFORM_BUFFER, sg.mrtUboLayout.totalBytes, gl.DYNAMIC_DRAW);
    }
    gl.bufferSubData(gl.UNIFORM_BUFFER, base + sg.mrtUboLayout.offB0, _boneUboScratchF32);
    gl.bufferSubData(gl.UNIFORM_BUFFER, base + sg.mrtUboLayout.offB1, _prevBoneUboScratchF32);
    gl.bufferSubData(gl.UNIFORM_BUFFER, base + sg.mrtUboLayout.offB2, _sceneOpticsScratchF32);
    gl.bufferSubData(gl.UNIFORM_BUFFER, base + sg.mrtUboLayout.offB3, _facialFrameScratchF32);
    gl.bufferSubData(gl.UNIFORM_BUFFER, base + sg.mrtUboLayout.offB4, _practicalLightsScratchF32);
    if (typeof gl.bindBufferRange === 'function') {
      gl.bindBufferRange(gl.UNIFORM_BUFFER, BONE_UBO_BINDING, sg.mrtUboRing, base + sg.mrtUboLayout.offB0, BONE_BLOCK_BYTES);
      gl.bindBufferRange(gl.UNIFORM_BUFFER, PREV_BONE_UBO_BINDING, sg.mrtUboRing, base + sg.mrtUboLayout.offB1, PREV_BONE_BLOCK_BYTES);
      gl.bindBufferRange(gl.UNIFORM_BUFFER, SCENE_OPTICS_UBO_BINDING, sg.mrtUboRing, base + sg.mrtUboLayout.offB2, SCENE_OPTICS_BLOCK_BYTES);
      gl.bindBufferRange(gl.UNIFORM_BUFFER, FACIAL_FRAME_UBO_BINDING, sg.mrtUboRing, base + sg.mrtUboLayout.offB3, FACIAL_FRAME_BLOCK_BYTES);
      gl.bindBufferRange(gl.UNIFORM_BUFFER, PRACTICAL_LIGHTS_UBO_BINDING, sg.mrtUboRing, base + sg.mrtUboLayout.offB4, PRACTICAL_LIGHTS_BLOCK_BYTES);
    }
    gl.bindBuffer(gl.UNIFORM_BUFFER, null);

    const mirrorAxisX = d.opts?.mirrorAxisX ?? null;
    const hasMirror = mirrorAxisX !== null && mirrorAxisX !== undefined;
    const isMirrored = Boolean(d.opts?.mirroredOrder);

    const uOrigin = gl.getUniformLocation(prog, 'u_origin');
    const uFboView = gl.getUniformLocation(prog, 'u_fboView');
    const uFboScale = gl.getUniformLocation(prog, 'u_fboScale');
    const uHasMirror = gl.getUniformLocation(prog, 'u_hasMirror');
    const uMirrorAxisX = gl.getUniformLocation(prog, 'u_mirrorAxisX');
    const uUseMirroredShade = gl.getUniformLocation(prog, 'u_useMirroredShade');
    const uSmearEnv = gl.getUniformLocation(prog, 'u_smearEnv');
    const uUseSoftKnee = gl.getUniformLocation(prog, 'u_useSoftKnee');
    const uKlausActive = gl.getUniformLocation(prog, 'u_klausActive');
    const uTex = gl.getUniformLocation(prog, 'u_tex');
    const uNormalTex = gl.getUniformLocation(prog, 'u_normalTex');
    const uFaceMorphTex = gl.getUniformLocation(prog, 'u_faceMorphTex');
    const uBoneTex = gl.getUniformLocation(prog, 'u_boneTex');
    const uFaceAuxAtlas = gl.getUniformLocation(prog, 'u_faceAuxAtlas');
    const uHasFaceAuxAtlas = gl.getUniformLocation(prog, 'u_hasFaceAuxAtlas');
    const uHasFaceMorphTex = gl.getUniformLocation(prog, 'u_hasFaceMorphTex');
    const uUseBoneTex = gl.getUniformLocation(prog, 'u_useBoneTex');
    const uUseK8 = gl.getUniformLocation(prog, 'u_useK8');

    if (uOrigin) gl.uniform2f(uOrigin, 0, 0);
    if (uFboView) gl.uniform2f(uFboView, sg.width, sg.height);
    if (uFboScale) gl.uniform1f(uFboScale, 1.0);
    if (uHasMirror) gl.uniform1f(uHasMirror, hasMirror ? 1.0 : 0.0);
    if (uMirrorAxisX) gl.uniform1f(uMirrorAxisX, hasMirror ? mirrorAxisX! : 0.0);
    if (uUseMirroredShade) gl.uniform1f(uUseMirroredShade, isMirrored ? 1.0 : 0.0);
    if (uSmearEnv) gl.uniform1f(uSmearEnv, smearEnv);
    if (uUseSoftKnee) gl.uniform1f(uUseSoftKnee, sg.formatSpec.needsSoftKneeEncode ? 1.0 : 0.0);
    if (uKlausActive) gl.uniform1f(uKlausActive, klausResolved ? 1.0 : 0.0);
    if (uHasFaceAuxAtlas) gl.uniform1f(uHasFaceAuxAtlas, handle.texFaceAuxAtlas ? 1.0 : 0.0);
    if (uHasFaceMorphTex) gl.uniform1f(uHasFaceMorphTex, handle.texFaceMorph ? 1.0 : 0.0);
    if (uUseBoneTex) gl.uniform1f(uUseBoneTex, 0.0);
    if (uUseK8) gl.uniform1i(uUseK8, handle.useK8 ? 1 : 0);

    gl.activeTexture(tex0);
    gl.bindTexture(gl.TEXTURE_2D, handle.texColor);
    if (uTex) gl.uniform1i(uTex, 0);

    gl.activeTexture(tex0 + 1);
    gl.bindTexture(gl.TEXTURE_2D, handle.texNormal ?? sg.mrtNeutralNormalTex);
    if (uNormalTex) gl.uniform1i(uNormalTex, 1);

    gl.activeTexture(tex0 + 5);
    gl.bindTexture(gl.TEXTURE_2D, handle.texFaceMorph ?? sg.mrtDummyFaceMorphTex);
    if (uFaceMorphTex) gl.uniform1i(uFaceMorphTex, 5);

    gl.activeTexture(tex0 + 7);
    gl.bindTexture(gl.TEXTURE_2D, sg.mrtDummyBoneTex);
    if (uBoneTex) gl.uniform1i(uBoneTex, 7);

    gl.activeTexture(tex0 + 8);
    gl.bindTexture(gl.TEXTURE_2D, handle.texFaceAuxAtlas ?? sg.mrtDummyFaceAuxTex);
    if (uFaceAuxAtlas) gl.uniform1i(uFaceAuxAtlas, 8);

    gl.bindVertexArray(isMirrored ? handle.vaoMirrored : handle.vaoNormal);
    drawMeshElementsWithLayerFilter(
      gl,
      d.mesh,
      handle,
      isMirrored,
      d.opts?.layerFilter,
      d.opts?.backArmRegion,
      () => sg.mrtFilterIbo ?? null,
      (buf) => {
        sg.mrtFilterIbo = buf;
      },
      false
    );
    gl.bindVertexArray(null);
  }
}

/**
 * Full Scene-Graph Pass 1–4 Orchestration (`Pass 1 MRT` -> `Pass 1b-Smear` -> `Pass 2a` ->
 * `Pass 2b/2c` -> `Pass 3` -> `Pass 4`), delegating Level 1 / Level 2 shading & `K17` Light-Wrap
 * to `level1RelightingPass.ts` and `level2StylizationPass.ts` with `!hasFloatFbo` fallback.
 */
export function renderSceneGraphPass1To4(
  gl: WebGL2RenderingContext,
  sg: SceneGraphPassResources,
  input: SceneGraphPass1To4Input
): SceneGraphPass1To4Result {
  const prevEntry = _sceneGraphSmearPrevMap.get(input.actorId);
  const envResult = computeVelocitySmearEnvelope({
    actorId: input.actorId,
    shotId: input.shotId,
    hasMirror: Boolean(input.hasMirror),
    dtSec: input.dtSec ?? 1 / 60,
    pelvisDeltaPx: input.pelvisDeltaPx ?? 0,
    actorDiagPx: input.actorDiagPx ?? Math.hypot(sg.width, sg.height),
    inHitStop: Boolean(input.inHitStop),
    inSnapHold: Boolean(input.inSnapHold),
    stepAgeMs: input.stepAgeMs ?? SMEAR_SPEC.STEP_WINDOW_MS,
    dashEnv: input.dashEnv ?? 0,
    prevActorId: prevEntry?.actorId,
    prevShotId: prevEntry?.shotId,
    prevHasMirror: prevEntry?.hasMirror,
  });

  const nextPrevBones =
    input.actorDraws && input.actorDraws.length > 0 && input.actorDraws[0].gpuBones.length > 0
      ? input.actorDraws[0].gpuBones.map((b) => ({ ...b }))
      : prevEntry?.prevBones ?? [];

  _sceneGraphSmearPrevMap.set(input.actorId, {
    actorId: input.actorId,
    shotId: input.shotId,
    hasMirror: Boolean(input.hasMirror),
    prevBones: nextPrevBones,
  });

  // Upload SceneOpticsBlock (b2) and PracticalLightsBlock (b4) into level1Graph UBOs if present
  if (sg.level1Graph && !sg.level1Graph.disposed) {
    if (input.sceneOptics) {
      packSceneOpticsBlock(input.sceneOptics, _sceneOpticsScratchF32);
      gl.bindBuffer(gl.UNIFORM_BUFFER, sg.level1Graph.sceneOpticsUbo);
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, _sceneOpticsScratchF32);
      gl.bindBufferBase(gl.UNIFORM_BUFFER, SCENE_OPTICS_UBO_BINDING, sg.level1Graph.sceneOpticsUbo);
    }
    if (input.practicalLights) {
      packPracticalLightsBlock(input.practicalLights, _practicalLightsScratchF32);
      gl.bindBuffer(gl.UNIFORM_BUFFER, sg.level1Graph.practicalLightsUbo);
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, _practicalLightsScratchF32);
      gl.bindBufferBase(
        gl.UNIFORM_BUFFER,
        PRACTICAL_LIGHTS_UBO_BINDING,
        sg.level1Graph.practicalLightsUbo
      );
    }
    gl.bindBuffer(gl.UNIFORM_BUFFER, null);
  }

  // Pass 1 MRT setup (FBO_FG_Color, FBO_FG_Meta, RT_Vel)
  if ((input.stylizationMode ?? 0) >= 2 && sg.level2Res && !sg.level2Res.disposed) {
    configureLevel2ZPrepassState(gl, input.archetypeFlags ?? 0);
    const tex0 = gl.TEXTURE0 ?? GL_TEXTURE0;
    gl.activeTexture(tex0 + L2_PASS1_TEXTURE_UNITS.u_brushTex);
    gl.bindTexture(gl.TEXTURE_2D, sg.level2Res.brushGrainTex);
  }

  const hasActorDraws = Boolean(input.actorDraws && input.actorDraws.length > 0);
  if (hasActorDraws) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, sg.pass1MrtFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, GL_COLOR_ATTACHMENT0, gl.TEXTURE_2D, sg.fgColorTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, GL_COLOR_ATTACHMENT1, gl.TEXTURE_2D, sg.fgMetaTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, GL_COLOR_ATTACHMENT2, gl.TEXTURE_2D, sg.rtVelTex, 0);
    if (typeof gl.drawBuffers === 'function') {
      gl.drawBuffers([GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2]);
    }
    gl.viewport(0, 0, sg.width, sg.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    renderSceneGraphActorDrawsMrt(
      gl,
      sg,
      input,
      input.actorDraws!,
      envResult.smearEnv,
      envResult.resetPrevBoneBlock,
      prevEntry
    );
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  } else if (input.actorTex && sg.level1Graph && !sg.level1Graph.disposed) {
    renderLevel1Pass1Actors(gl, sg.level1Graph, {
      actorKey: `${input.actorId}:${input.shotId}`,
      sceneOptics: input.sceneOptics ?? { bounds: { x: 0, y: 0, w: sg.width, h: sg.height } },
      practicalLights: input.practicalLights ?? DEFAULT_PRACTICAL_LIGHTS_INPUT,
      actorTex: input.actorTex,
      normalTex: input.actorNormalTex ?? sg.level1Graph.dummyRgbaZeroTex,
    });
  } else if (!input.preserveExistingPass1Mrt) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, sg.pass1MrtFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, GL_COLOR_ATTACHMENT0, gl.TEXTURE_2D, sg.fgColorTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, GL_COLOR_ATTACHMENT1, gl.TEXTURE_2D, sg.fgMetaTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, GL_COLOR_ATTACHMENT2, gl.TEXTURE_2D, sg.rtVelTex, 0);
    if (typeof gl.drawBuffers === 'function') {
      gl.drawBuffers([GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2]);
    }
    gl.viewport(0, 0, sg.width, sg.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // Pass 1b-Smear
  const velThresh = Math.max(
    SMEAR_SPEC.VEL_THRESH_MIN_PX,
    (input.actorDiagPx ?? 0) * SMEAR_SPEC.VEL_THRESH_ACTOR_RATIO
  );
  const smear = renderPass1bSmear(gl, sg, {
    smearEnv: envResult.smearEnv,
    velThresholdPx: velThresh,
  });

  // Pass 2a Puddle Reflection (0.0 ms skip when !hasPuddle && floorRoughnessMin >= 0.45)
  const pass2a = renderPass2aPuddleReflection(gl, sg, {
    hasPuddle: Boolean(input.hasPuddle),
    floorRoughnessMin: input.floorRoughnessMin ?? 1.0,
    bgPlaneAtlasTex: input.bgPlaneAtlasTex ?? sg.bgSharpTex,
    fgColorTex: smear.activeFgTex,
    puddleY: input.puddleY,
    reflOpacity: input.reflOpacity,
  });

  // Pass 2b/2c Practical + Blinn Ground Shadows
  const shadowedFgTex = renderPass2bcShadows(gl, sg, {
    activeFgTex: smear.activeFgTex,
    groundY: input.groundY,
    shadowLengthScale: input.shadowLengthScale,
  });

  // Pass 3 Set & Dual Kawase
  renderPass3SetAndKawase(gl, sg, {
    bgTex: input.bgPlaneAtlasTex ?? sg.bgSharpTex,
  });

  // Pass 4 K17 Light-Wrap + Composite (with Level 2 outline into intermediate outlineFbo before L1_LIGHTWRAP)
  renderPass4Composite(gl, sg, {
    targetFbo: input.targetFbo,
    activeFgTex: shadowedFgTex,
    wrapStrength: input.wrapStrength,
    minLumaGap: input.minLumaGap,
    bounceRgb: input.practicalLights?.bounceRgb ?? undefined,
    stylizationMode: input.stylizationMode,
  });

  return {
    ok: !sg.disposed,
    formatSpec: sg.formatSpec,
    smearEnv: envResult.smearEnv,
    resetPrevBoneBlock: envResult.resetPrevBoneBlock,
    smear,
    pass2a,
    fgColorTex: sg.fgColorTex,
    fgMetaTex: sg.fgMetaTex,
    rtVelTex: sg.rtVelTex,
    worldReflTex: sg.worldReflTex,
    texPracticalShadows: sg.texPracticalShadows,
    fgShadowedTex: sg.fgShadowedTex,
    bgMipTex: sg.bgMipTex,
    sceneLitTex: sg.sceneLitTex,
  };
}

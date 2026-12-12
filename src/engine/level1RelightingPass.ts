/**
 * INKTROPE V4/Faz 3 — Level 1 Relighting Pass (256² Height/Horizon, b4 PracticalLightsBlock 656 B,
 * K17 Premultiplied Light-Wrap, Dual Kawase Bounce, On-2s Cache & K20/K21 Blinn Ground Shadow)
 * ------------------------------------------------------------------------------------------------
 * Strict Unidirectional DAG: imports ONLY leaf engines (`normalMapEngine`, `brushTextures`,
 * `renderParitySpec`, `deviceTierEngine`, `scopeEpochGuard`).
 */

import {
  buildHeightAndHorizonMaps256,
  type HeightAndHorizonMaps256,
  type NormalMapOptions,
} from './normalMapEngine';
import { getGraphiteGrainR8Bytes, getPaperToothR8Bytes } from './brushTextures';
import {
  RENDER_PARITY_SPEC,
  resolveKlausLightParams,
  type FlexibleKlausLightInput,
} from './renderParitySpec';
import { probeWebGL2Capabilities, type DeviceTier } from './deviceTierEngine';
import { scopeEpochGuard } from './scopeEpochGuard';

// ============================================================================
// Canonical UBO Contracts (`FR-01`, `FR-13`, `b2 = 288 B`, `b4 = 656 B`)
// ============================================================================

export const SCENE_OPTICS_UBO_BINDING = 2;
export const SCENE_OPTICS_BLOCK_FLOATS = 72; // 3 mat4 (48) + 6 vec4 (24) = 72 floats
export const SCENE_OPTICS_BLOCK_BYTES = SCENE_OPTICS_BLOCK_FLOATS * 4; // 288 B

export const PRACTICAL_LIGHTS_UBO_BINDING = 4;
export const MAX_PRACTICAL_LIGHT_SLOTS = 8;
export const MAX_ACTOR_HEAD_BUBBLES = 6;
export const PRACTICAL_LIGHTS_BLOCK_VEC4S = 41; // 3 header vec4 + 6 head bubbles + 8 * 4 slot vec4
export const PRACTICAL_LIGHTS_BLOCK_FLOATS = PRACTICAL_LIGHTS_BLOCK_VEC4S * 4; // 164 floats
export const PRACTICAL_LIGHTS_BLOCK_BYTES = PRACTICAL_LIGHTS_BLOCK_FLOATS * 4; // 656 B

export const PRACTICAL_LIGHT_LIMIT_BY_TIER: Record<DeviceTier, 0 | 2 | 3> = {
  0: 0,
  1: 2,
  2: 3,
};

export const LEVEL1_SHADOW_TEX_W = 960;
export const LEVEL1_SHADOW_TEX_H = 540;
export const LEVEL1_KAWASE_BASE_W = 480;
export const LEVEL1_KAWASE_BASE_H = 270;
export const LEVEL1_FIGURE_GROUND_LUMA_MIN = 0.18;

export const LEVEL1_PASS1_TEXTURE_UNITS = Object.freeze({
  TEX: 0,
  NORMAL: 1,
  HEIGHT: 2,
  HORIZON_A: 3,
  HORIZON_B: 4,
  BRUSH: 6,
} as const);

export const LEVEL1_PASS4_TEXTURE_UNITS = Object.freeze({
  FG_SHADOWED: 0,
  FG_META: 1,
  BG_SHARP: 2,
  BG_MIP: 3,
  FG_ALPHA_MIP: 4,
  SHAFTS: 5,
} as const);

export type PracticalLightKind =
  | 'streetlamp'
  | 'prop_lantern'
  | 'neon_sign'
  | 'campfire'
  | 'lightning'
  | 'stage_spot';

const PRACTICAL_KIND_CODE: Record<PracticalLightKind, number> = {
  streetlamp: 0,
  prop_lantern: 1,
  neon_sign: 2,
  campfire: 3,
  lightning: 4,
  stage_spot: 5,
};

export interface SceneOpticsBlockInput {
  viewProjMatrix?: ArrayLike<number> | null;
  modelMatrix?: ArrayLike<number> | null;
  groundHomographyInv?: ArrayLike<number> | null;
  cameraParams?: readonly [number, number, number, number] | null;
  dofParams?: readonly [number, number, number, number] | null;
  klausLight?: FlexibleKlausLightInput | null;
  lightDir?: readonly [number, number, number, number] | null;
  groundY?: number;
  bounds?: { x: number; y: number; w: number; h: number } | null;
  squashX?: number;
  squashY?: number;
  boneCount?: number;
  stylizationMode?: number;
  keyColorAndBias?: readonly [number, number, number, number] | null;
}

export interface PracticalLightEmitter {
  id?: string;
  kind?: PracticalLightKind;
  x: number;
  y: number;
  z?: number;
  radius: number;
  colorR?: number;
  colorG?: number;
  colorB?: number;
  color?: readonly [number, number, number];
  intensity: number;
  viewAttenuation?: number;
  dirX?: number;
  dirY?: number;
  dirZ?: number;
  coneCos?: number;
  falloffPow?: number;
  flicker?: number;
}

export interface ActorHeadBubble {
  x: number;
  y: number;
  radius: number;
  strength?: number;
}

export interface PracticalLightsBlockInput {
  tier: DeviceTier;
  emitters?: readonly PracticalLightEmitter[] | null;
  maxActiveOverride?: number;
  bounceRgb?: readonly [number, number, number] | null;
  fogParams?: readonly [number, number, number, number] | null;
  fogColorKey?: readonly [number, number, number, number] | null;
  actorHeadBubbles?: readonly ActorHeadBubble[] | null;
}

function writeMat4(dst: Float32Array, offset: number, src: ArrayLike<number> | null | undefined): void {
  if (src && src.length >= 16) {
    for (let i = 0; i < 16; i++) {
      const v = Number(src[i]);
      dst[offset + i] = Number.isFinite(v) ? v : i % 5 === 0 ? 1 : 0;
    }
    return;
  }
  dst.fill(0, offset, offset + 16);
  dst[offset + 0] = 1;
  dst[offset + 5] = 1;
  dst[offset + 10] = 1;
  dst[offset + 15] = 1;
}

function writeVec4(
  dst: Float32Array,
  offset: number,
  src: readonly [number, number, number, number] | null | undefined,
  d0: number,
  d1: number,
  d2: number,
  d3: number
): void {
  if (src) {
    dst[offset + 0] = Number.isFinite(src[0]) ? src[0] : d0;
    dst[offset + 1] = Number.isFinite(src[1]) ? src[1] : d1;
    dst[offset + 2] = Number.isFinite(src[2]) ? src[2] : d2;
    dst[offset + 3] = Number.isFinite(src[3]) ? src[3] : d3;
  } else {
    dst[offset + 0] = d0;
    dst[offset + 1] = d1;
    dst[offset + 2] = d2;
    dst[offset + 3] = d3;
  }
}

/**
 * Packs `SceneOpticsBlock` (`b2`, `288 B` = `72` floats = `3 mat4 + 6 vec4`).
 */
export function packSceneOpticsBlock(
  input: SceneOpticsBlockInput,
  out: Float32Array = new Float32Array(SCENE_OPTICS_BLOCK_FLOATS)
): Float32Array {
  writeMat4(out, 0, input.viewProjMatrix);
  writeMat4(out, 16, input.modelMatrix);
  writeMat4(out, 32, input.groundHomographyInv);
  writeVec4(out, 48, input.cameraParams, 0, 0, 1, 0);
  writeVec4(out, 52, input.dofParams, 0, 0, 0, 0);

  if (input.lightDir) {
    writeVec4(out, 56, input.lightDir, 0, 0, 1, input.groundY ?? 0);
  } else {
    const klaus = resolveKlausLightParams(input.klausLight);
    if (klaus) {
      out[56] = klaus.lx;
      out[57] = klaus.ly;
      out[58] = klaus.lz;
      out[59] = Number.isFinite(input.groundY) ? Number(input.groundY) : 0;
    } else {
      out[56] = 0;
      out[57] = 0;
      out[58] = 1;
      out[59] = Number.isFinite(input.groundY) ? Number(input.groundY) : 0;
    }
  }

  const b = input.bounds;
  out[60] = b && Number.isFinite(b.x) ? b.x : 0;
  out[61] = b && Number.isFinite(b.y) ? b.y : 0;
  out[62] = b && Number.isFinite(b.w) && b.w > 0 ? b.w : 1;
  out[63] = b && Number.isFinite(b.h) && b.h > 0 ? b.h : 1;

  out[64] = Number.isFinite(input.squashX) ? Number(input.squashX) : 1;
  out[65] = Number.isFinite(input.squashY) ? Number(input.squashY) : 1;
  out[66] = Math.max(1, Number.isFinite(input.boneCount) ? Number(input.boneCount) : 1);
  out[67] = Number.isFinite(input.stylizationMode) ? Number(input.stylizationMode) : 0;

  writeVec4(out, 68, input.keyColorAndBias, 1, 1, 1, 0);
  return out;
}

/**
 * Packs `PracticalLightsBlock` (`b4`, `656 B` = `41 vec4` = `164` floats).
 * Sorts emitters by `intensity * viewAttenuation` descending and clamps `u_lightMeta.x`
 * by tier (`0` Tier 0, `<= 2` Tier 1, `<= 3` Tier 2 -> strictly `<= 4` total lights/px incl. Klaus key).
 */
export function packPracticalLightsBlock(
  input: PracticalLightsBlockInput,
  out: Float32Array = new Float32Array(PRACTICAL_LIGHTS_BLOCK_FLOATS)
): Float32Array {
  out.fill(0);

  const tierCap = PRACTICAL_LIGHT_LIMIT_BY_TIER[input.tier] ?? 0;
  const maxAllowed =
    input.maxActiveOverride !== undefined && Number.isFinite(input.maxActiveOverride)
      ? Math.max(0, Math.min(tierCap, Math.floor(input.maxActiveOverride)))
      : tierCap;

  const validEmitters: Array<{ emitter: PracticalLightEmitter; score: number }> = [];
  if (input.emitters) {
    for (let i = 0; i < input.emitters.length; i++) {
      const e = input.emitters[i];
      if (!e) continue;
      const intensity = Number.isFinite(e.intensity) ? Math.max(0, e.intensity) : 0;
      const viewAtten =
        e.viewAttenuation !== undefined && Number.isFinite(e.viewAttenuation)
          ? Math.max(0, e.viewAttenuation)
          : 1;
      const score = intensity * viewAtten;
      if (score <= 0) continue;
      validEmitters.push({ emitter: e, score });
    }
  }

  validEmitters.sort((a, b) => b.score - a.score);
  const activeCount = Math.min(maxAllowed, validEmitters.length);

  // vec4[0]: u_lightMeta = [activePracticalCount, bounceR, bounceG, bounceB]
  out[0] = activeCount;
  out[1] = input.bounceRgb ? Number(input.bounceRgb[0]) || 0 : 0;
  out[2] = input.bounceRgb ? Number(input.bounceRgb[1]) || 0 : 0;
  out[3] = input.bounceRgb ? Number(input.bounceRgb[2]) || 0 : 0;

  // vec4[1]: u_fogParams = [fogNear, fogFar, fogDensity, fogHeightFalloff]
  writeVec4(out, 4, input.fogParams, 0.2, 1.0, 0.0, 0.0);

  // vec4[2]: u_fogColorKey = [fogR, fogG, fogB, keyStrength]
  writeVec4(out, 8, input.fogColorKey, 0.72, 0.78, 0.88, 1.0);

  // vec4[3..8]: u_actorHeadBubbles[6]
  if (input.actorHeadBubbles) {
    const bubbleCount = Math.min(MAX_ACTOR_HEAD_BUBBLES, input.actorHeadBubbles.length);
    for (let i = 0; i < bubbleCount; i++) {
      const b = input.actorHeadBubbles[i];
      if (!b) continue;
      const base = 12 + i * 4;
      out[base + 0] = Number.isFinite(b.x) ? b.x : 0;
      out[base + 1] = Number.isFinite(b.y) ? b.y : 0;
      out[base + 2] = Number.isFinite(b.radius) ? Math.max(0, b.radius) : 0;
      out[base + 3] = Number.isFinite(b.strength) ? Number(b.strength) : 1;
    }
  }

  // vec4[9..40]: PracticalLightSlot u_lights[8] (4 vec4 each = 16 floats)
  const slotCount = Math.min(MAX_PRACTICAL_LIGHT_SLOTS, validEmitters.length);
  for (let i = 0; i < slotCount; i++) {
    const e = validEmitters[i].emitter;
    const base = 36 + i * 16;
    const radius = Number.isFinite(e.radius) && e.radius > 1e-3 ? e.radius : 120;
    const r = e.color ? Number(e.color[0]) : Number(e.colorR ?? 1);
    const g = e.color ? Number(e.color[1]) : Number(e.colorG ?? 0.85);
    const b = e.color ? Number(e.color[2]) : Number(e.colorB ?? 0.65);
    const intensity = Number.isFinite(e.intensity) ? Math.max(0, e.intensity) : 0;
    const viewAtten =
      e.viewAttenuation !== undefined && Number.isFinite(e.viewAttenuation)
        ? Math.max(0, e.viewAttenuation)
        : 1;

    out[base + 0] = Number.isFinite(e.x) ? e.x : 0;
    out[base + 1] = Number.isFinite(e.y) ? e.y : 0;
    out[base + 2] = Number.isFinite(e.z) ? Number(e.z) : 0;
    out[base + 3] = radius;

    out[base + 4] = Number.isFinite(r) ? r : 1;
    out[base + 5] = Number.isFinite(g) ? g : 0.85;
    out[base + 6] = Number.isFinite(b) ? b : 0.65;
    out[base + 7] = intensity;

    out[base + 8] = Number.isFinite(e.dirX) ? Number(e.dirX) : 0;
    out[base + 9] = Number.isFinite(e.dirY) ? Number(e.dirY) : 1;
    out[base + 10] = Number.isFinite(e.dirZ) ? Number(e.dirZ) : 0;
    out[base + 11] = Number.isFinite(e.coneCos) ? Number(e.coneCos) : -1;

    out[base + 12] = e.kind ? (PRACTICAL_KIND_CODE[e.kind] ?? 0) : 0;
    out[base + 13] = Number.isFinite(e.falloffPow) ? Number(e.falloffPow) : 2.0;
    out[base + 14] = Number.isFinite(e.flicker) ? Number(e.flicker) : 0;
    out[base + 15] = viewAtten;
  }

  return out;
}

// ============================================================================
// `!hasFloatFbo` (`K16`, `FR-10`) Attachment Format Selection & Soft-Knee HDR
// ============================================================================

export type FboColorFormatName = 'RGBA16F' | 'RGBA8';
export type FboRgFormatName = 'RG16F' | 'RG8';
export type FboRFormatName = 'R16F' | 'R8';

export interface FboAttachmentFormatSpec {
  readonly hasFloatFbo: boolean;
  readonly colorFormat: FboColorFormatName;
  readonly metaFormat: FboColorFormatName;
  readonly bgSharpFormat: FboColorFormatName;
  readonly sceneLitFormat: FboColorFormatName;
  readonly cocFormat: FboRgFormatName;
  readonly depthFormat: FboRFormatName;
  readonly practicalShadowFormat: 'RG8';
  readonly fgAlphaMipFormat: 'R8';
  readonly needsSoftKneeEncode: boolean;
}

export function selectFboAttachmentFormatSpec(hasFloatFbo: boolean): FboAttachmentFormatSpec {
  if (hasFloatFbo) {
    return Object.freeze({
      hasFloatFbo: true,
      colorFormat: 'RGBA16F',
      metaFormat: 'RGBA16F',
      bgSharpFormat: 'RGBA16F',
      sceneLitFormat: 'RGBA16F',
      cocFormat: 'RG16F',
      depthFormat: 'R16F',
      practicalShadowFormat: 'RG8',
      fgAlphaMipFormat: 'R8',
      needsSoftKneeEncode: false,
    });
  }
  return Object.freeze({
    hasFloatFbo: false,
    colorFormat: 'RGBA8',
    metaFormat: 'RGBA8',
    bgSharpFormat: 'RGBA8',
    sceneLitFormat: 'RGBA8',
    cocFormat: 'RG8',
    depthFormat: 'R8',
    practicalShadowFormat: 'RG8',
    fgAlphaMipFormat: 'R8',
    needsSoftKneeEncode: true,
  });
}

export function reinhardSoftKneeEncode(hdrValue: number): number {
  const x = Math.max(0, Number.isFinite(hdrValue) ? hdrValue : 0);
  if (x <= 0.8) return x;
  const excess = x - 0.8;
  return Math.min(1, 0.8 + (0.2 * excess) / (excess + 0.4));
}

export function reinhardSoftKneeDecode(encoded: number): number {
  const y = Math.max(0, Math.min(0.999, Number.isFinite(encoded) ? encoded : 0));
  if (y <= 0.8) return y;
  const k = (y - 0.8) / 0.2;
  return 0.8 + (0.4 * k) / Math.max(1e-4, 1 - k);
}

// ============================================================================
// `On 2s` Actor FBO Cache + Speech/Blink/Gaze Invalidation (`FC-11`, `B46:222`)
// ============================================================================

export interface Level1ActorCacheKeyInput {
  actorId: string;
  shotId: string;
  poseTimeKey: number | string;
  quantizedFaceMorphHash: string | number;
}

export interface Level1ActorCacheEntry {
  key: string;
  actorId: string;
  shotId: string;
  poseTimeKey: number | string;
  quantizedFaceMorphHash: string | number;
  lastUpdatedMs: number;
  fboWidth: number;
  fboHeight: number;
}

export interface Level1ActorCacheEvalState {
  key: string;
  mouthOpen: number;
  blink: number;
  deltaGaze: number;
}

export function buildLevel1ActorCacheKey(input: Level1ActorCacheKeyInput): string {
  return `${input.actorId}:${input.shotId}:${input.poseTimeKey}:${input.quantizedFaceMorphHash}`;
}

export function shouldInvalidateLevel1ActorCache(
  entry: Level1ActorCacheEntry | null | undefined,
  state: Level1ActorCacheEvalState
): boolean {
  if (!entry) return true;
  if (entry.key !== state.key) return true;
  if (state.mouthOpen > 0.02) return true;
  if (state.blink > 0.02) return true;
  if (Math.abs(state.deltaGaze) > 0.005) return true;
  return false;
}

// ============================================================================
// CPU Parity Helpers (`K17` Premul Light-Wrap, `K20/K21` Blinn Shadow Shear)
// ============================================================================

export interface K17LightWrapPixelInput {
  fgR: number;
  fgG: number;
  fgB: number;
  fgA: number;
  bgMipR: number;
  bgMipG: number;
  bgMipB: number;
  bgSharpR: number;
  bgSharpG: number;
  bgSharpB: number;
  fgAlphaMip?: number;
  shaftR?: number;
  shaftG?: number;
  shaftB?: number;
  bounceR?: number;
  bounceG?: number;
  bounceB?: number;
  wrapStrength?: number;
  minLumaGap?: number;
}

export interface K17LightWrapPixelOutput {
  r: number;
  g: number;
  b: number;
  a: number;
  lumaActor: number;
  lumaBg: number;
  lumaSeparation: number;
}

function rec709Luma(r: number, g: number, b: number): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/**
 * Deterministic CPU parity evaluator for `FRAG_L1_LIGHTWRAP_ES300_SRC` (`K17` premultiplied
 * Light-Wrap clamping `out.rgb <= vec3(out.a)` + `|L_actor - L_bg| >= 0.18` figure-ground guard).
 */
export function evaluateK17LightWrapPixel(input: K17LightWrapPixelInput): K17LightWrapPixelOutput {
  const a = Math.max(0, Math.min(1, input.fgA));
  if (a <= RENDER_PARITY_SPEC.ALPHA_DISCARD_FLOAT) {
    const lumaBg = rec709Luma(input.bgSharpR, input.bgSharpG, input.bgSharpB);
    return { r: 0, g: 0, b: 0, a: 0, lumaActor: 0, lumaBg, lumaSeparation: lumaBg };
  }

  // Strictly enforce premultiplied input invariant
  const fgR = Math.min(a, Math.max(0, input.fgR));
  const fgG = Math.min(a, Math.max(0, input.fgG));
  const fgB = Math.min(a, Math.max(0, input.fgB));

  const fgAlphaMip = Math.max(0, Math.min(1, input.fgAlphaMip ?? 0.5));
  const edgeMask = Math.max(0, 1 - fgAlphaMip);
  const wrapW = Math.max(0, input.wrapStrength ?? 0.42) * edgeMask;

  let wrapR = Math.max(0, input.bgMipR) * wrapW * a;
  let wrapG = Math.max(0, input.bgMipG) * wrapW * a;
  let wrapB = Math.max(0, input.bgMipB) * wrapW * a;

  const headRoomR = Math.max(0, a - fgR);
  const headRoomG = Math.max(0, a - fgG);
  const headRoomB = Math.max(0, a - fgB);

  wrapR = Math.min(wrapR, headRoomR);
  wrapG = Math.min(wrapG, headRoomG);
  wrapB = Math.min(wrapB, headRoomB);

  const bounceR = Math.max(0, input.bounceR ?? 0) * a * 0.25;
  const bounceG = Math.max(0, input.bounceG ?? 0) * a * 0.25;
  const bounceB = Math.max(0, input.bounceB ?? 0) * a * 0.25;

  const shaftR = Math.max(0, input.shaftR ?? 0) * 0.22 * a;
  const shaftG = Math.max(0, input.shaftG ?? 0) * 0.22 * a;
  const shaftB = Math.max(0, input.shaftB ?? 0) * 0.22 * a;

  let outR = Math.min(a, fgR + wrapR + bounceR + shaftR);
  let outG = Math.min(a, fgG + wrapG + bounceG + shaftG);
  let outB = Math.min(a, fgB + wrapB + bounceB + shaftB);

  // Figure-ground luma guard (`|L_actor - L_bg| >= 0.18`)
  const lumaBg = rec709Luma(
    Math.max(0, Math.min(1, input.bgSharpR)),
    Math.max(0, Math.min(1, input.bgSharpG)),
    Math.max(0, Math.min(1, input.bgSharpB))
  );
  const invA = 1 / Math.max(1e-4, a);
  let straightR = outR * invA;
  let straightG = outG * invA;
  let straightB = outB * invA;
  let lumaActor = rec709Luma(straightR, straightG, straightB);
  const minGap = input.minLumaGap ?? LEVEL1_FIGURE_GROUND_LUMA_MIN;
  const diff = lumaActor - lumaBg;

  if (Math.abs(diff) < minGap) {
    const pushUp = lumaBg < 0.55;
    const targetLuma = pushUp
      ? Math.min(1, lumaBg + minGap)
      : Math.max(0, lumaBg - minGap);
    const delta = targetLuma - lumaActor;
    straightR = Math.max(0, Math.min(1, straightR + delta));
    straightG = Math.max(0, Math.min(1, straightG + delta));
    straightB = Math.max(0, Math.min(1, straightB + delta));
    lumaActor = rec709Luma(straightR, straightG, straightB);
    outR = Math.min(a, straightR * a);
    outG = Math.min(a, straightG * a);
    outB = Math.min(a, straightB * a);
  }

  // Final K17 premultiplied clamp: RGB <= Alpha
  outR = Math.min(a, Math.max(0, outR));
  outG = Math.min(a, Math.max(0, outG));
  outB = Math.min(a, Math.max(0, outB));

  return {
    r: outR,
    g: outG,
    b: outB,
    a,
    lumaActor,
    lumaBg,
    lumaSeparation: Math.abs(lumaActor - lumaBg),
  };
}

/**
 * `K20` (`+l_x` planar cast) + `K21` (`y <= L_y - 0.05` clamp) Blinn ground shadow projection.
 */
export function computeBlinnShadowShear(
  pointX: number,
  pointY: number,
  lightDirX: number,
  lightDirY: number,
  groundY: number
): { x: number; y: number; clampedLy: number; heightAboveGround: number } {
  const clampedLy = Math.min(groundY - 0.05, lightDirY);
  const heightAboveGround = Math.max(0, groundY - pointY);
  const denom = Math.max(0.05, Math.abs(groundY - clampedLy));
  const shearX = (lightDirX / denom) * heightAboveGround;
  return {
    x: pointX + shearX,
    y: groundY,
    clampedLy,
    heightAboveGround,
  };
}

// ============================================================================
// Pure WebGL2 `#version 300 es` Shaders (`VC-01`, `FR-01`, `FR-10`, `FR-13`, `K17`, `K20/K21`)
// ============================================================================

export const VERT_L1_QUAD_ES300_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_quad;
out vec2 v_uv;

void main() {
  v_uv = a_quad * 0.5 + 0.5;
  gl_Position = vec4(a_quad, 0.0, 1.0);
}
`;

export const FRAG_L1_ACTOR_ES300_SRC = `#version 300 es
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

struct PracticalLightSlot {
  vec4 posAndRadius;
  vec4 colorAndIntensity;
  vec4 dirAndCone;
  vec4 kindAndMeta;
};

layout(std140) uniform PracticalLightsBlock {
  vec4 u_lightMeta;            // [activePracticalCount, bounceR, bounceG, bounceB]
  vec4 u_fogParams;
  vec4 u_fogColorKey;
  vec4 u_actorHeadBubbles[6];
  PracticalLightSlot u_lights[8];
};

uniform sampler2D u_tex;         // UNIT 0
uniform sampler2D u_normalTex;   // UNIT 1
uniform sampler2D u_texHeight;   // UNIT 2
uniform sampler2D u_horizonTexA; // UNIT 3
uniform sampler2D u_horizonTexB; // UNIT 4
uniform sampler2D u_brushTex;    // UNIT 6

uniform float u_hasHorizon;
uniform float u_useSoftKnee;
uniform float u_roughness;
uniform vec2  u_worldActorOrigin;

in vec2 v_uv;

layout(location = 0) out vec4 o_fgColor;
layout(location = 1) out vec4 o_fgMeta;

vec3 reinhardSoftKnee(vec3 x) {
  vec3 c = max(x, vec3(0.0));
  vec3 knee = 0.8 + (0.2 * max(c - 0.8, vec3(0.0))) / (max(c - 0.8, vec3(0.0)) + 0.4);
  return mix(c, min(vec3(1.0), knee), step(vec3(0.8), c));
}

float karisAttenuation(float dist, float radius) {
  float r = max(1e-3, radius);
  float d2 = (dist * dist) / (r * r);
  float num = clamp(1.0 - d2 * d2, 0.0, 1.0);
  return (num * num) / (dist * dist * 0.0001 + 1.0);
}

void main() {
  vec4 c = texture(u_tex, v_uv);
  if (c.a < (3.5 / 255.0)) discard;

  vec3 straight = clamp(c.rgb / max(1e-4, c.a), 0.0, 1.0);
  vec3 nRaw = texture(u_normalTex, v_uv).rgb * 2.0 - 1.0;
  float nLenSq = dot(nRaw, nRaw);
  vec3 n = nLenSq > 1e-6 ? nRaw * inversesqrt(nLenSq) : vec3(0.0, 0.0, 1.0);

  vec3 keyDir = normalize(vec3(u_lightDir.xy, max(0.25, u_lightDir.z)));
  float keyNdl = max(0.0, (dot(n, keyDir) + 0.12) / 1.12);

  float horizonOcc = 1.0;
  if (u_hasHorizon > 0.5) {
    float h = texture(u_texHeight, v_uv).r;
    vec4 hA = texture(u_horizonTexA, v_uv);
    vec4 hB = texture(u_horizonTexB, v_uv);
    float avgHor = (dot(hA, vec4(0.25)) + dot(hB, vec4(0.25))) * 0.5;
    horizonOcc = clamp(1.0 - max(0.0, avgHor - h) * 0.65, 0.35, 1.0);
  }

  vec3 totalLight = u_keyColorAndBias.rgb * keyNdl * horizonOcc + vec3(0.18);
  vec2 worldPx = u_worldActorOrigin + v_uv * u_bounds.zw;

  // Hard <= 4 lights/px invariant: 1 Klaus key + up to 3 active practical emitters
  int pCount = min(3, int(u_lightMeta.x + 0.5));
  for (int i = 0; i < 3; i++) {
    if (i >= pCount) break;
    PracticalLightSlot slot = u_lights[i];
    vec2 toLight = slot.posAndRadius.xy - worldPx;
    float dist = length(toLight);
    vec3 lDir = normalize(vec3(toLight, max(16.0, slot.posAndRadius.w * 0.25)));
    float atten = karisAttenuation(dist, slot.posAndRadius.w) * slot.kindAndMeta.w;
    float wrapNdl = max(0.0, (dot(n, lDir) + 0.15) / 1.15);
    float spec = 0.0;
    if (u_roughness < 0.45) {
      vec3 halfVec = normalize(lDir + vec3(0.0, 0.0, 1.0));
      spec = pow(max(0.0, dot(n, halfVec)), 24.0) * (0.45 - u_roughness) * 1.4;
    }
    totalLight += slot.colorAndIntensity.rgb * slot.colorAndIntensity.w * atten * (wrapNdl + spec);
  }

  float grain = texture(u_brushTex, v_uv * 4.0).r;
  vec3 lit = straight * totalLight * (0.94 + 0.06 * grain);
  if (u_useSoftKnee > 0.5) {
    lit = reinhardSoftKnee(lit);
  }

  o_fgColor = vec4(lit * c.a, c.a);
  o_fgMeta = vec4(n * 0.5 + 0.5, clamp(u_roughness, 0.0, 1.0));
}
`;

export const FRAG_L1_SHADOW_BLINN_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;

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

uniform sampler2D u_actorAlphaTex; // UNIT 0
uniform vec2 u_groundPlaneRange;   // [groundY, shadowLengthScale]

in vec2 v_uv;
out vec4 fragColor;

void main() {
  // K21: clamp light Y <= groundY - 0.05 to avoid inverted/singular Blinn shear
  float groundY = u_groundPlaneRange.x;
  float clampedLy = min(groundY - 0.05, u_lightDir.y);
  float heightAbove = max(0.0, 1.0 - v_uv.y);
  float denom = max(0.05, abs(groundY - clampedLy));
  // K20: +l_x planar shadow shear parity with film25dEngine.ts
  float shearU = (u_lightDir.x / denom) * heightAbove * u_groundPlaneRange.y;
  vec2 sampleUv = clamp(vec2(v_uv.x - shearU, v_uv.y), 0.0, 1.0);

  float actorA = texture(u_actorAlphaTex, sampleUv).a;
  float capsuleAO = smoothstep(0.0, 0.25, 1.0 - abs(v_uv.y - 0.85));
  float shadowMask = clamp(max(actorA * 0.85, capsuleAO * 0.35), 0.0, 1.0);

  // Overwrite 1.0 into 960x540 RG8 texPracticalShadows (zero double-blend)
  fragColor = vec4(shadowMask, 1.0 - shadowMask * 0.5, 0.0, 1.0);
}
`;

export const FRAG_DUAL_KAWASE_DOWN_ES300_SRC = `#version 300 es
precision highp float;

uniform sampler2D u_srcTex; // UNIT 0
uniform vec2 u_halfPixel;
uniform float u_extractAlphaToRed;

in vec2 v_uv;
out vec4 fragColor;

void main() {
  vec4 sum = texture(u_srcTex, v_uv) * 4.0;
  sum += texture(u_srcTex, v_uv - u_halfPixel);
  sum += texture(u_srcTex, v_uv + u_halfPixel);
  sum += texture(u_srcTex, v_uv + vec2(u_halfPixel.x, -u_halfPixel.y));
  sum += texture(u_srcTex, v_uv - vec2(u_halfPixel.x, -u_halfPixel.y));
  vec4 res = sum * 0.125;
  if (u_extractAlphaToRed > 0.5) {
    fragColor = vec4(res.a, res.a, res.a, 1.0);
  } else {
    fragColor = res;
  }
}
`;

export const FRAG_DUAL_KAWASE_UP_ES300_SRC = `#version 300 es
precision highp float;

uniform sampler2D u_srcTex; // UNIT 0
uniform vec2 u_halfPixel;

in vec2 v_uv;
out vec4 fragColor;

void main() {
  vec4 sum = vec4(0.0);
  sum += texture(u_srcTex, v_uv + vec2(-u_halfPixel.x * 2.0, 0.0));
  sum += texture(u_srcTex, v_uv + vec2(-u_halfPixel.x, u_halfPixel.y)) * 2.0;
  sum += texture(u_srcTex, v_uv + vec2(0.0, u_halfPixel.y * 2.0));
  sum += texture(u_srcTex, v_uv + vec2(u_halfPixel.x, u_halfPixel.y)) * 2.0;
  sum += texture(u_srcTex, v_uv + vec2(u_halfPixel.x * 2.0, 0.0));
  sum += texture(u_srcTex, v_uv + vec2(u_halfPixel.x, -u_halfPixel.y)) * 2.0;
  sum += texture(u_srcTex, v_uv + vec2(0.0, -u_halfPixel.y * 2.0));
  sum += texture(u_srcTex, v_uv + vec2(-u_halfPixel.x, -u_halfPixel.y)) * 2.0;
  fragColor = sum / 12.0;
}
`;

export const FRAG_L1_LIGHTWRAP_ES300_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;

uniform sampler2D u_fgShadowedTex; // UNIT 0
uniform sampler2D u_fgMetaTex;     // UNIT 1
uniform sampler2D u_bgSharpTex;    // UNIT 2
uniform sampler2D u_bgMipTex;      // UNIT 3 (BG_Mip3)
uniform sampler2D u_fgAlphaMipTex; // UNIT 4 (FG_AlphaMip3)
uniform sampler2D u_shaftsTex;     // UNIT 5

uniform float u_wrapStrength;
uniform float u_minLumaGap;
uniform vec3  u_bounceColor;

in vec2 v_uv;
out vec4 fragColor;

float rec709Luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  vec4 fg = texture(u_fgShadowedTex, v_uv);
  vec4 bgSharp = texture(u_bgSharpTex, v_uv);
  if (fg.a < (3.5 / 255.0)) {
    fragColor = bgSharp;
    return;
  }

  vec4 meta = texture(u_fgMetaTex, v_uv);
  vec3 bgMip = texture(u_bgMipTex, v_uv).rgb;
  float fgAlphaMip = texture(u_fgAlphaMipTex, v_uv).r;
  vec3 shafts = texture(u_shaftsTex, v_uv).rgb;

  float edgeWeight = max(0.0, 1.0 - fgAlphaMip);
  float wrapWeight = max(0.0, u_wrapStrength) * edgeWeight * (1.0 - meta.a * 0.25);
  vec3 wrapRgb = max(vec3(0.0), bgMip) * wrapWeight * fg.a;
  wrapRgb = min(wrapRgb, max(vec3(0.0), vec3(fg.a) - fg.rgb));

  vec3 bounceRgb = max(vec3(0.0), u_bounceColor) * fg.a * 0.25;
  vec3 shaftRgb = max(vec3(0.0), shafts) * 0.22 * fg.a;
  vec3 outRgb = min(vec3(fg.a), fg.rgb + wrapRgb + bounceRgb + shaftRgb);

  // Figure-ground luma guard: |L_actor - L_bg| >= 0.18
  float lumaBg = rec709Luma(clamp(bgSharp.rgb, 0.0, 1.0));
  vec3 straight = clamp(outRgb / max(1e-4, fg.a), 0.0, 1.0);
  float lumaActor = rec709Luma(straight);
  float minGap = max(0.18, u_minLumaGap);
  if (abs(lumaActor - lumaBg) < minGap) {
    float targetLuma = (lumaBg < 0.55) ? min(1.0, lumaBg + minGap) : max(0.0, lumaBg - minGap);
    float delta = targetLuma - lumaActor;
    straight = clamp(straight + vec3(delta), 0.0, 1.0);
    outRgb = min(vec3(fg.a), straight * fg.a);
  }

  // Strict K17 premultiplied clamp: out.rgb <= vec3(out.a)
  outRgb = min(outRgb, vec3(fg.a));
  vec3 compRgb = outRgb + bgSharp.rgb * (1.0 - fg.a);
  float compA = fg.a + bgSharp.a * (1.0 - fg.a);
  fragColor = vec4(min(compRgb, vec3(max(compA, fg.a))), max(compA, fg.a));
}
`;

// ============================================================================
// WebGL2 Runtime Graph API (`create / renderPass1..4 / dispose` + `scopeEpochGuard`)
// ============================================================================

export const MAX_HORIZON_CACHE_ENTRIES = 16;

export interface Level1HorizonCacheEntry {
  maps: HeightAndHorizonMaps256;
  heightTex: WebGLTexture | null;
  horizonTexA: WebGLTexture | null;
  horizonTexB: WebGLTexture | null;
}

export interface Level1RelightingGraph {
  width: number;
  height: number;
  formatSpec: FboAttachmentFormatSpec;
  disposed: boolean;
  quadVao: WebGLVertexArrayObject;
  quadVbo: WebGLBuffer;
  sceneOpticsUbo: WebGLBuffer;
  practicalLightsUbo: WebGLBuffer;
  actorProg: WebGLProgram;
  shadowProg: WebGLProgram;
  kawaseDownProg: WebGLProgram;
  kawaseUpProg: WebGLProgram;
  lightWrapProg: WebGLProgram;
  actorU: {
    uTex: WebGLUniformLocation | null;
    uNormalTex: WebGLUniformLocation | null;
    uTexHeight: WebGLUniformLocation | null;
    uHorizonTexA: WebGLUniformLocation | null;
    uHorizonTexB: WebGLUniformLocation | null;
    uBrushTex: WebGLUniformLocation | null;
    uHasHorizon: WebGLUniformLocation | null;
    uUseSoftKnee: WebGLUniformLocation | null;
    uRoughness: WebGLUniformLocation | null;
    uWorldActorOrigin: WebGLUniformLocation | null;
  };
  shadowU: {
    uActorAlphaTex: WebGLUniformLocation | null;
    uGroundPlaneRange: WebGLUniformLocation | null;
  };
  kawaseDownU: {
    uSrcTex: WebGLUniformLocation | null;
    uHalfPixel: WebGLUniformLocation | null;
    uExtractAlphaToRed: WebGLUniformLocation | null;
  };
  kawaseUpU: {
    uSrcTex: WebGLUniformLocation | null;
    uHalfPixel: WebGLUniformLocation | null;
  };
  lightWrapU: {
    uFgShadowedTex: WebGLUniformLocation | null;
    uFgMetaTex: WebGLUniformLocation | null;
    uBgSharpTex: WebGLUniformLocation | null;
    uBgMipTex: WebGLUniformLocation | null;
    uFgAlphaMipTex: WebGLUniformLocation | null;
    uShaftsTex: WebGLUniformLocation | null;
    uWrapStrength: WebGLUniformLocation | null;
    uMinLumaGap: WebGLUniformLocation | null;
    uBounceColor: WebGLUniformLocation | null;
  };
  fgColorTex: WebGLTexture;
  fgMetaTex: WebGLTexture;
  fgShadowedTex: WebGLTexture;
  practicalShadowTex: WebGLTexture;
  bgSharpTex: WebGLTexture;
  bgMipTex: WebGLTexture;
  bgMipDownTex2: WebGLTexture;
  bgMipDownTex3: WebGLTexture;
  bgMipDownTex4: WebGLTexture;
  fgAlphaMipTex: WebGLTexture;
  fgAlphaMipDownTex2: WebGLTexture;
  fgAlphaMipDownTex3: WebGLTexture;
  fgAlphaMipDownTex4: WebGLTexture;
  shaftsTex: WebGLTexture;
  sceneLitTex: WebGLTexture;
  dummyR8Tex: WebGLTexture;
  dummyRgbaZeroTex: WebGLTexture;
  brushGrainTex: WebGLTexture;
  paperToothTex: WebGLTexture;
  pass1Fbo: WebGLFramebuffer;
  shadowFbo: WebGLFramebuffer;
  kawaseFbo: WebGLFramebuffer;
  compositeFbo: WebGLFramebuffer;
  actorCache: Map<string, Level1ActorCacheEntry>;
  horizonCache: Map<string, Level1HorizonCacheEntry>;
}

const _activeGraphs = new Set<{ gl: WebGL2RenderingContext; graph: Level1RelightingGraph }>();

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

function linkProgram(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string
): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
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
  if (
    typeof gl.getUniformBlockIndex === 'function' &&
    typeof gl.uniformBlockBinding === 'function'
  ) {
    const invalid = gl.INVALID_INDEX ?? 0xffffffff;
    const b2 = gl.getUniformBlockIndex(prog, 'SceneOpticsBlock');
    if (b2 !== invalid) gl.uniformBlockBinding(prog, b2, SCENE_OPTICS_UBO_BINDING);
    const b4 = gl.getUniformBlockIndex(prog, 'PracticalLightsBlock');
    if (b4 !== invalid) gl.uniformBlockBinding(prog, b4, PRACTICAL_LIGHTS_UBO_BINDING);
  }
  return prog;
}

function allocTexture2D(
  gl: WebGL2RenderingContext,
  internalFormat: number,
  w: number,
  h: number,
  format: number,
  type: number,
  data: ArrayBufferView | null,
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
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

export function createLevel1RelightingGraph(
  gl: WebGL2RenderingContext,
  opts?: { width?: number; height?: number; hasFloatFbo?: boolean }
): Level1RelightingGraph | null {
  if (!gl || (typeof gl.isContextLost === 'function' && gl.isContextLost())) return null;
  const width = Math.max(64, Math.min(2048, (opts?.width ?? 1280) | 0));
  const height = Math.max(64, Math.min(2048, (opts?.height ?? 720) | 0));
  const hasFloatFbo =
    opts?.hasFloatFbo !== undefined ? opts.hasFloatFbo : probeWebGL2Capabilities().hasFloatFbo;
  const formatSpec = selectFboAttachmentFormatSpec(hasFloatFbo);

  const actorProg = linkProgram(gl, VERT_L1_QUAD_ES300_SRC, FRAG_L1_ACTOR_ES300_SRC);
  const shadowProg = linkProgram(gl, VERT_L1_QUAD_ES300_SRC, FRAG_L1_SHADOW_BLINN_ES300_SRC);
  const kawaseDownProg = linkProgram(gl, VERT_L1_QUAD_ES300_SRC, FRAG_DUAL_KAWASE_DOWN_ES300_SRC);
  const kawaseUpProg = linkProgram(gl, VERT_L1_QUAD_ES300_SRC, FRAG_DUAL_KAWASE_UP_ES300_SRC);
  const lightWrapProg = linkProgram(gl, VERT_L1_QUAD_ES300_SRC, FRAG_L1_LIGHTWRAP_ES300_SRC);
  if (!actorProg || !shadowProg || !kawaseDownProg || !kawaseUpProg || !lightWrapProg) {
    if (actorProg) gl.deleteProgram(actorProg);
    if (shadowProg) gl.deleteProgram(shadowProg);
    if (kawaseDownProg) gl.deleteProgram(kawaseDownProg);
    if (kawaseUpProg) gl.deleteProgram(kawaseUpProg);
    if (lightWrapProg) gl.deleteProgram(lightWrapProg);
    return null;
  }

  const quadVao = gl.createVertexArray();
  const quadVbo = gl.createBuffer();
  const sceneOpticsUbo = gl.createBuffer();
  const practicalLightsUbo = gl.createBuffer();
  const pass1Fbo = gl.createFramebuffer();
  const shadowFbo = gl.createFramebuffer();
  const kawaseFbo = gl.createFramebuffer();
  const compositeFbo = gl.createFramebuffer();

  const rgbaInternal = formatSpec.hasFloatFbo ? gl.RGBA16F : gl.RGBA8;
  const rgbaType = formatSpec.hasFloatFbo ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
  const fgColorTex = allocTexture2D(gl, rgbaInternal, width, height, gl.RGBA, rgbaType, null);
  const fgMetaTex = allocTexture2D(gl, rgbaInternal, width, height, gl.RGBA, rgbaType, null);
  const fgShadowedTex = allocTexture2D(gl, rgbaInternal, width, height, gl.RGBA, rgbaType, null);
  const bgSharpTex = allocTexture2D(gl, rgbaInternal, width, height, gl.RGBA, rgbaType, null);
  const sceneLitTex = allocTexture2D(gl, rgbaInternal, width, height, gl.RGBA, rgbaType, null);
  const practicalShadowTex = allocTexture2D(
    gl,
    gl.RG8,
    LEVEL1_SHADOW_TEX_W,
    LEVEL1_SHADOW_TEX_H,
    gl.RG,
    gl.UNSIGNED_BYTE,
    null
  );
  const bgMipTex = allocTexture2D(
    gl,
    rgbaInternal,
    LEVEL1_KAWASE_BASE_W,
    LEVEL1_KAWASE_BASE_H,
    gl.RGBA,
    rgbaType,
    null
  );
  const bgMipDownTex2 = allocTexture2D(
    gl,
    rgbaInternal,
    LEVEL1_KAWASE_BASE_W >> 1,
    LEVEL1_KAWASE_BASE_H >> 1,
    gl.RGBA,
    rgbaType,
    null
  );
  const bgMipDownTex3 = allocTexture2D(
    gl,
    rgbaInternal,
    LEVEL1_KAWASE_BASE_W >> 2,
    Math.max(1, LEVEL1_KAWASE_BASE_H >> 2),
    gl.RGBA,
    rgbaType,
    null
  );
  const bgMipDownTex4 = allocTexture2D(
    gl,
    rgbaInternal,
    LEVEL1_KAWASE_BASE_W >> 3,
    Math.max(1, LEVEL1_KAWASE_BASE_H >> 3),
    gl.RGBA,
    rgbaType,
    null
  );
  const fgAlphaMipTex = allocTexture2D(
    gl,
    gl.R8,
    LEVEL1_KAWASE_BASE_W,
    LEVEL1_KAWASE_BASE_H,
    gl.RED,
    gl.UNSIGNED_BYTE,
    null
  );
  const fgAlphaMipDownTex2 = allocTexture2D(
    gl,
    gl.R8,
    LEVEL1_KAWASE_BASE_W >> 1,
    LEVEL1_KAWASE_BASE_H >> 1,
    gl.RED,
    gl.UNSIGNED_BYTE,
    null
  );
  const fgAlphaMipDownTex3 = allocTexture2D(
    gl,
    gl.R8,
    LEVEL1_KAWASE_BASE_W >> 2,
    Math.max(1, LEVEL1_KAWASE_BASE_H >> 2),
    gl.RED,
    gl.UNSIGNED_BYTE,
    null
  );
  const fgAlphaMipDownTex4 = allocTexture2D(
    gl,
    gl.R8,
    LEVEL1_KAWASE_BASE_W >> 3,
    Math.max(1, LEVEL1_KAWASE_BASE_H >> 3),
    gl.RED,
    gl.UNSIGNED_BYTE,
    null
  );
  const shaftsTex = allocTexture2D(
    gl,
    gl.RGBA8,
    Math.max(64, width >> 2),
    Math.max(64, height >> 2),
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    null
  );
  const dummyR8Tex = allocTexture2D(gl, gl.R8, 1, 1, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([255]), false);
  const dummyRgbaZeroTex = allocTexture2D(
    gl,
    gl.RGBA8,
    1,
    1,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    new Uint8Array([0, 0, 0, 0]),
    false
  );
  const brushGrainTex = allocTexture2D(
    gl,
    gl.R8,
    128,
    128,
    gl.RED,
    gl.UNSIGNED_BYTE,
    getGraphiteGrainR8Bytes(128)
  );
  const paperToothTex = allocTexture2D(
    gl,
    gl.R8,
    128,
    128,
    gl.RED,
    gl.UNSIGNED_BYTE,
    getPaperToothR8Bytes(128)
  );

  if (
    !quadVao ||
    !quadVbo ||
    !sceneOpticsUbo ||
    !practicalLightsUbo ||
    !pass1Fbo ||
    !shadowFbo ||
    !kawaseFbo ||
    !compositeFbo ||
    !fgColorTex ||
    !fgMetaTex ||
    !fgShadowedTex ||
    !bgSharpTex ||
    !sceneLitTex ||
    !practicalShadowTex ||
    !bgMipTex ||
    !bgMipDownTex2 ||
    !bgMipDownTex3 ||
    !bgMipDownTex4 ||
    !fgAlphaMipTex ||
    !fgAlphaMipDownTex2 ||
    !fgAlphaMipDownTex3 ||
    !fgAlphaMipDownTex4 ||
    !shaftsTex ||
    !dummyR8Tex ||
    !dummyRgbaZeroTex ||
    !brushGrainTex ||
    !paperToothTex
  ) {
    gl.deleteProgram(actorProg);
    gl.deleteProgram(shadowProg);
    gl.deleteProgram(kawaseDownProg);
    gl.deleteProgram(kawaseUpProg);
    gl.deleteProgram(lightWrapProg);
    if (quadVao) gl.deleteVertexArray(quadVao);
    if (quadVbo) gl.deleteBuffer(quadVbo);
    if (sceneOpticsUbo) gl.deleteBuffer(sceneOpticsUbo);
    if (practicalLightsUbo) gl.deleteBuffer(practicalLightsUbo);
    if (pass1Fbo) gl.deleteFramebuffer(pass1Fbo);
    if (shadowFbo) gl.deleteFramebuffer(shadowFbo);
    if (kawaseFbo) gl.deleteFramebuffer(kawaseFbo);
    if (compositeFbo) gl.deleteFramebuffer(compositeFbo);
    for (const tex of [
      fgColorTex,
      fgMetaTex,
      fgShadowedTex,
      bgSharpTex,
      sceneLitTex,
      practicalShadowTex,
      bgMipTex,
      bgMipDownTex2,
      bgMipDownTex3,
      bgMipDownTex4,
      fgAlphaMipTex,
      fgAlphaMipDownTex2,
      fgAlphaMipDownTex3,
      fgAlphaMipDownTex4,
      shaftsTex,
      dummyR8Tex,
      dummyRgbaZeroTex,
      brushGrainTex,
      paperToothTex,
    ]) {
      if (tex) gl.deleteTexture(tex);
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

  gl.bindBuffer(gl.UNIFORM_BUFFER, sceneOpticsUbo);
  gl.bufferData(gl.UNIFORM_BUFFER, SCENE_OPTICS_BLOCK_BYTES, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.UNIFORM_BUFFER, practicalLightsUbo);
  gl.bufferData(gl.UNIFORM_BUFFER, PRACTICAL_LIGHTS_BLOCK_BYTES, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.UNIFORM_BUFFER, null);

  const actorU = {
    uTex: gl.getUniformLocation(actorProg, 'u_tex'),
    uNormalTex: gl.getUniformLocation(actorProg, 'u_normalTex'),
    uTexHeight: gl.getUniformLocation(actorProg, 'u_texHeight'),
    uHorizonTexA: gl.getUniformLocation(actorProg, 'u_horizonTexA'),
    uHorizonTexB: gl.getUniformLocation(actorProg, 'u_horizonTexB'),
    uBrushTex: gl.getUniformLocation(actorProg, 'u_brushTex'),
    uHasHorizon: gl.getUniformLocation(actorProg, 'u_hasHorizon'),
    uUseSoftKnee: gl.getUniformLocation(actorProg, 'u_useSoftKnee'),
    uRoughness: gl.getUniformLocation(actorProg, 'u_roughness'),
    uWorldActorOrigin: gl.getUniformLocation(actorProg, 'u_worldActorOrigin'),
  };
  const shadowU = {
    uActorAlphaTex: gl.getUniformLocation(shadowProg, 'u_actorAlphaTex'),
    uGroundPlaneRange: gl.getUniformLocation(shadowProg, 'u_groundPlaneRange'),
  };
  const kawaseDownU = {
    uSrcTex: gl.getUniformLocation(kawaseDownProg, 'u_srcTex'),
    uHalfPixel: gl.getUniformLocation(kawaseDownProg, 'u_halfPixel'),
    uExtractAlphaToRed: gl.getUniformLocation(kawaseDownProg, 'u_extractAlphaToRed'),
  };
  const kawaseUpU = {
    uSrcTex: gl.getUniformLocation(kawaseUpProg, 'u_srcTex'),
    uHalfPixel: gl.getUniformLocation(kawaseUpProg, 'u_halfPixel'),
  };
  const lightWrapU = {
    uFgShadowedTex: gl.getUniformLocation(lightWrapProg, 'u_fgShadowedTex'),
    uFgMetaTex: gl.getUniformLocation(lightWrapProg, 'u_fgMetaTex'),
    uBgSharpTex: gl.getUniformLocation(lightWrapProg, 'u_bgSharpTex'),
    uBgMipTex: gl.getUniformLocation(lightWrapProg, 'u_bgMipTex'),
    uFgAlphaMipTex: gl.getUniformLocation(lightWrapProg, 'u_fgAlphaMipTex'),
    uShaftsTex: gl.getUniformLocation(lightWrapProg, 'u_shaftsTex'),
    uWrapStrength: gl.getUniformLocation(lightWrapProg, 'u_wrapStrength'),
    uMinLumaGap: gl.getUniformLocation(lightWrapProg, 'u_minLumaGap'),
    uBounceColor: gl.getUniformLocation(lightWrapProg, 'u_bounceColor'),
  };

  const graph: Level1RelightingGraph = {
    width,
    height,
    formatSpec,
    disposed: false,
    quadVao,
    quadVbo,
    sceneOpticsUbo,
    practicalLightsUbo,
    actorProg,
    shadowProg,
    kawaseDownProg,
    kawaseUpProg,
    lightWrapProg,
    actorU,
    shadowU,
    kawaseDownU,
    kawaseUpU,
    lightWrapU,
    fgColorTex,
    fgMetaTex,
    fgShadowedTex,
    practicalShadowTex,
    bgSharpTex,
    bgMipTex,
    bgMipDownTex2,
    bgMipDownTex3,
    bgMipDownTex4,
    fgAlphaMipTex,
    fgAlphaMipDownTex2,
    fgAlphaMipDownTex3,
    fgAlphaMipDownTex4,
    shaftsTex,
    sceneLitTex,
    dummyR8Tex,
    dummyRgbaZeroTex,
    brushGrainTex,
    paperToothTex,
    pass1Fbo,
    shadowFbo,
    kawaseFbo,
    compositeFbo,
    actorCache: new Map(),
    horizonCache: new Map(),
  };

  _activeGraphs.add({ gl, graph });
  return graph;
}

export interface Level1Pass1ActorParams {
  actorKey: string;
  sceneOptics: SceneOpticsBlockInput;
  practicalLights: PracticalLightsBlockInput;
  actorTex: WebGLTexture;
  normalTex: WebGLTexture;
  sourceRgba?: Uint8ClampedArray;
  sourceW?: number;
  sourceH?: number;
  normalOpts?: NormalMapOptions;
  hasMultiPart?: boolean;
  roughness?: number;
}

const _sceneOpticsScratch = new Float32Array(SCENE_OPTICS_BLOCK_FLOATS);
const _practicalLightsScratch = new Float32Array(PRACTICAL_LIGHTS_BLOCK_FLOATS);

function deleteHorizonCacheEntryTextures(
  gl: WebGL2RenderingContext,
  entry: Level1HorizonCacheEntry | undefined
): void {
  if (!entry) return;
  try {
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return;
    if (entry.heightTex) gl.deleteTexture(entry.heightTex);
    if (entry.horizonTexA) gl.deleteTexture(entry.horizonTexA);
    if (entry.horizonTexB) gl.deleteTexture(entry.horizonTexB);
  } catch {
    // Ignore GL deletion errors during context loss teardown
  }
  entry.heightTex = null;
  entry.horizonTexA = null;
  entry.horizonTexB = null;
}

export function renderLevel1Pass1Actors(
  gl: WebGL2RenderingContext,
  graph: Level1RelightingGraph,
  params: Level1Pass1ActorParams
): void {
  if (graph.disposed) return;

  packSceneOpticsBlock(params.sceneOptics, _sceneOpticsScratch);
  packPracticalLightsBlock(params.practicalLights, _practicalLightsScratch);

  gl.bindBuffer(gl.UNIFORM_BUFFER, graph.sceneOpticsUbo);
  gl.bufferSubData(gl.UNIFORM_BUFFER, 0, _sceneOpticsScratch);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, SCENE_OPTICS_UBO_BINDING, graph.sceneOpticsUbo);

  gl.bindBuffer(gl.UNIFORM_BUFFER, graph.practicalLightsUbo);
  gl.bufferSubData(gl.UNIFORM_BUFFER, 0, _practicalLightsScratch);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, PRACTICAL_LIGHTS_UBO_BINDING, graph.practicalLightsUbo);
  gl.bindBuffer(gl.UNIFORM_BUFFER, null);

  let horizonEntry: Level1HorizonCacheEntry | null = null;
  if (
    params.hasMultiPart &&
    params.practicalLights.tier >= 1 &&
    params.sourceRgba &&
    params.sourceW &&
    params.sourceH
  ) {
    const existing = graph.horizonCache.get(params.actorKey) ?? null;
    if (existing) {
      // Touch LRU order
      graph.horizonCache.delete(params.actorKey);
      graph.horizonCache.set(params.actorKey, existing);
      horizonEntry = existing;
    } else {
      const built = buildHeightAndHorizonMaps256(
        params.sourceRgba,
        params.sourceW,
        params.sourceH,
        params.normalOpts
      );
      if (built) {
        while (graph.horizonCache.size >= MAX_HORIZON_CACHE_ENTRIES) {
          const oldestKey = graph.horizonCache.keys().next().value;
          if (oldestKey === undefined) break;
          const evicted = graph.horizonCache.get(oldestKey);
          graph.horizonCache.delete(oldestKey);
          deleteHorizonCacheEntryTextures(gl, evicted);
        }
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        const heightTex = allocTexture2D(
          gl,
          gl.R8,
          built.width,
          built.height,
          gl.RED,
          gl.UNSIGNED_BYTE,
          built.heightR8,
          true
        );
        const horizonTexA = allocTexture2D(
          gl,
          gl.RGBA8,
          built.width,
          built.height,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          built.horizonA,
          true
        );
        const horizonTexB = allocTexture2D(
          gl,
          gl.RGBA8,
          built.width,
          built.height,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          built.horizonB,
          true
        );
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);

        const created: Level1HorizonCacheEntry = {
          maps: built,
          heightTex,
          horizonTexA,
          horizonTexB,
        };
        if (!heightTex || !horizonTexA || !horizonTexB) {
          deleteHorizonCacheEntryTextures(gl, created);
        } else {
          graph.horizonCache.set(params.actorKey, created);
          horizonEntry = created;
        }
      }
    }
  }

  const hasRealHorizon = Boolean(
    horizonEntry &&
      horizonEntry.heightTex &&
      horizonEntry.horizonTexA &&
      horizonEntry.horizonTexB
  );

  gl.bindFramebuffer(gl.FRAMEBUFFER, graph.pass1Fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, graph.fgColorTex, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, graph.fgMetaTex, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  gl.viewport(0, 0, graph.width, graph.height);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);

  gl.useProgram(graph.actorProg);
  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS1_TEXTURE_UNITS.TEX);
  gl.bindTexture(gl.TEXTURE_2D, params.actorTex);
  if (graph.actorU.uTex) gl.uniform1i(graph.actorU.uTex, LEVEL1_PASS1_TEXTURE_UNITS.TEX);

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS1_TEXTURE_UNITS.NORMAL);
  gl.bindTexture(gl.TEXTURE_2D, params.normalTex);
  if (graph.actorU.uNormalTex) {
    gl.uniform1i(graph.actorU.uNormalTex, LEVEL1_PASS1_TEXTURE_UNITS.NORMAL);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS1_TEXTURE_UNITS.HEIGHT);
  gl.bindTexture(gl.TEXTURE_2D, hasRealHorizon ? horizonEntry!.heightTex! : graph.dummyR8Tex);
  if (graph.actorU.uTexHeight) {
    gl.uniform1i(graph.actorU.uTexHeight, LEVEL1_PASS1_TEXTURE_UNITS.HEIGHT);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_A);
  gl.bindTexture(
    gl.TEXTURE_2D,
    hasRealHorizon ? horizonEntry!.horizonTexA! : graph.dummyRgbaZeroTex
  );
  if (graph.actorU.uHorizonTexA) {
    gl.uniform1i(graph.actorU.uHorizonTexA, LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_A);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_B);
  gl.bindTexture(
    gl.TEXTURE_2D,
    hasRealHorizon ? horizonEntry!.horizonTexB! : graph.dummyRgbaZeroTex
  );
  if (graph.actorU.uHorizonTexB) {
    gl.uniform1i(graph.actorU.uHorizonTexB, LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_B);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS1_TEXTURE_UNITS.BRUSH);
  gl.bindTexture(gl.TEXTURE_2D, graph.brushGrainTex);
  if (graph.actorU.uBrushTex) {
    gl.uniform1i(graph.actorU.uBrushTex, LEVEL1_PASS1_TEXTURE_UNITS.BRUSH);
  }

  if (graph.actorU.uHasHorizon) gl.uniform1f(graph.actorU.uHasHorizon, hasRealHorizon ? 1 : 0);
  if (graph.actorU.uUseSoftKnee) {
    gl.uniform1f(graph.actorU.uUseSoftKnee, graph.formatSpec.needsSoftKneeEncode ? 1 : 0);
  }
  if (graph.actorU.uRoughness) gl.uniform1f(graph.actorU.uRoughness, params.roughness ?? 0.65);
  if (graph.actorU.uWorldActorOrigin) {
    const b = params.sceneOptics.bounds;
    gl.uniform2f(graph.actorU.uWorldActorOrigin, b?.x ?? 0, b?.y ?? 0);
  }

  gl.bindVertexArray(graph.quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

export function renderLevel1Pass2ShadowsAndPuddles(
  gl: WebGL2RenderingContext,
  graph: Level1RelightingGraph,
  opts?: { groundY?: number; shadowLengthScale?: number }
): void {
  if (graph.disposed) return;

  gl.bindFramebuffer(gl.FRAMEBUFFER, graph.shadowFbo);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    gl.COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    graph.practicalShadowTex,
    0
  );
  gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
  gl.viewport(0, 0, LEVEL1_SHADOW_TEX_W, LEVEL1_SHADOW_TEX_H);
  gl.disable(gl.BLEND);

  gl.useProgram(graph.shadowProg);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, graph.fgColorTex);
  if (graph.shadowU.uActorAlphaTex) {
    gl.uniform1i(graph.shadowU.uActorAlphaTex, 0);
  }
  if (graph.shadowU.uGroundPlaneRange) {
    gl.uniform2f(
      graph.shadowU.uGroundPlaneRange,
      opts?.groundY ?? 0.85,
      opts?.shadowLengthScale ?? 0.22
    );
  }

  gl.bindVertexArray(graph.quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

function runDualKawaseStep(
  gl: WebGL2RenderingContext,
  prog: WebGLProgram,
  uSrcTex: WebGLUniformLocation | null,
  uHalfPixel: WebGLUniformLocation | null,
  uExtractAlphaToRed: WebGLUniformLocation | null,
  srcTex: WebGLTexture,
  dstTex: WebGLTexture,
  dstW: number,
  dstH: number,
  extractAlphaToRed: number
): void {
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dstTex, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
  gl.viewport(0, 0, dstW, dstH);
  gl.useProgram(prog);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, srcTex);
  if (uSrcTex) gl.uniform1i(uSrcTex, 0);
  if (uHalfPixel) gl.uniform2f(uHalfPixel, 0.5 / Math.max(1, dstW), 0.5 / Math.max(1, dstH));
  if (uExtractAlphaToRed) gl.uniform1f(uExtractAlphaToRed, extractAlphaToRed);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

export function renderLevel1Pass3SetAndKawase(
  gl: WebGL2RenderingContext,
  graph: Level1RelightingGraph,
  opts?: { bgTex?: WebGLTexture | null }
): void {
  if (graph.disposed) return;

  const w1 = LEVEL1_KAWASE_BASE_W;
  const h1 = LEVEL1_KAWASE_BASE_H;
  const w2 = Math.max(1, w1 >> 1);
  const h2 = Math.max(1, h1 >> 1);
  const w3 = Math.max(1, w1 >> 2);
  const h3 = Math.max(1, h1 >> 2);
  const w4 = Math.max(1, w1 >> 3);
  const h4 = Math.max(1, h1 >> 3);

  gl.bindFramebuffer(gl.FRAMEBUFFER, graph.kawaseFbo);
  gl.bindVertexArray(graph.quadVao);

  // 1) BG Dual Kawase 4-level downsample + upsample -> bgMipTex
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    opts?.bgTex ?? graph.bgSharpTex,
    graph.bgMipTex,
    w1,
    h1,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    graph.bgMipTex,
    graph.bgMipDownTex2,
    w2,
    h2,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    graph.bgMipDownTex2,
    graph.bgMipDownTex3,
    w3,
    h3,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    graph.bgMipDownTex3,
    graph.bgMipDownTex4,
    w4,
    h4,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseUpProg,
    graph.kawaseUpU.uSrcTex,
    graph.kawaseUpU.uHalfPixel,
    null,
    graph.bgMipDownTex4,
    graph.bgMipDownTex3,
    w3,
    h3,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseUpProg,
    graph.kawaseUpU.uSrcTex,
    graph.kawaseUpU.uHalfPixel,
    null,
    graph.bgMipDownTex3,
    graph.bgMipDownTex2,
    w2,
    h2,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseUpProg,
    graph.kawaseUpU.uSrcTex,
    graph.kawaseUpU.uHalfPixel,
    null,
    graph.bgMipDownTex2,
    graph.bgMipTex,
    w1,
    h1,
    0
  );

  // 2) FG Alpha Dual Kawase 4-level downsample + upsample -> fgAlphaMipTex (R8)
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    graph.fgColorTex,
    graph.fgAlphaMipTex,
    w1,
    h1,
    1
  );
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    graph.fgAlphaMipTex,
    graph.fgAlphaMipDownTex2,
    w2,
    h2,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    graph.fgAlphaMipDownTex2,
    graph.fgAlphaMipDownTex3,
    w3,
    h3,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseDownProg,
    graph.kawaseDownU.uSrcTex,
    graph.kawaseDownU.uHalfPixel,
    graph.kawaseDownU.uExtractAlphaToRed,
    graph.fgAlphaMipDownTex3,
    graph.fgAlphaMipDownTex4,
    w4,
    h4,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseUpProg,
    graph.kawaseUpU.uSrcTex,
    graph.kawaseUpU.uHalfPixel,
    null,
    graph.fgAlphaMipDownTex4,
    graph.fgAlphaMipDownTex3,
    w3,
    h3,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseUpProg,
    graph.kawaseUpU.uSrcTex,
    graph.kawaseUpU.uHalfPixel,
    null,
    graph.fgAlphaMipDownTex3,
    graph.fgAlphaMipDownTex2,
    w2,
    h2,
    0
  );
  runDualKawaseStep(
    gl,
    graph.kawaseUpProg,
    graph.kawaseUpU.uSrcTex,
    graph.kawaseUpU.uHalfPixel,
    null,
    graph.fgAlphaMipDownTex2,
    graph.fgAlphaMipTex,
    w1,
    h1,
    0
  );

  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

export function renderLevel1Pass4LightWrapAndComposite(
  gl: WebGL2RenderingContext,
  graph: Level1RelightingGraph,
  opts?: {
    targetFbo?: WebGLFramebuffer | null;
    wrapStrength?: number;
    minLumaGap?: number;
    bounceRgb?: readonly [number, number, number];
  }
): void {
  if (graph.disposed) return;

  const targetFbo = opts?.targetFbo !== undefined ? opts.targetFbo : graph.compositeFbo;
  gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
  if (targetFbo === graph.compositeFbo) {
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      graph.sceneLitTex,
      0
    );
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
  }
  gl.viewport(0, 0, graph.width, graph.height);

  gl.useProgram(graph.lightWrapProg);
  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS4_TEXTURE_UNITS.FG_SHADOWED);
  gl.bindTexture(gl.TEXTURE_2D, graph.fgColorTex);
  if (graph.lightWrapU.uFgShadowedTex) {
    gl.uniform1i(graph.lightWrapU.uFgShadowedTex, LEVEL1_PASS4_TEXTURE_UNITS.FG_SHADOWED);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS4_TEXTURE_UNITS.FG_META);
  gl.bindTexture(gl.TEXTURE_2D, graph.fgMetaTex);
  if (graph.lightWrapU.uFgMetaTex) {
    gl.uniform1i(graph.lightWrapU.uFgMetaTex, LEVEL1_PASS4_TEXTURE_UNITS.FG_META);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS4_TEXTURE_UNITS.BG_SHARP);
  gl.bindTexture(gl.TEXTURE_2D, graph.bgSharpTex);
  if (graph.lightWrapU.uBgSharpTex) {
    gl.uniform1i(graph.lightWrapU.uBgSharpTex, LEVEL1_PASS4_TEXTURE_UNITS.BG_SHARP);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS4_TEXTURE_UNITS.BG_MIP);
  gl.bindTexture(gl.TEXTURE_2D, graph.bgMipTex);
  if (graph.lightWrapU.uBgMipTex) {
    gl.uniform1i(graph.lightWrapU.uBgMipTex, LEVEL1_PASS4_TEXTURE_UNITS.BG_MIP);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS4_TEXTURE_UNITS.FG_ALPHA_MIP);
  gl.bindTexture(gl.TEXTURE_2D, graph.fgAlphaMipTex);
  if (graph.lightWrapU.uFgAlphaMipTex) {
    gl.uniform1i(graph.lightWrapU.uFgAlphaMipTex, LEVEL1_PASS4_TEXTURE_UNITS.FG_ALPHA_MIP);
  }

  gl.activeTexture(gl.TEXTURE0 + LEVEL1_PASS4_TEXTURE_UNITS.SHAFTS);
  gl.bindTexture(gl.TEXTURE_2D, graph.shaftsTex);
  if (graph.lightWrapU.uShaftsTex) {
    gl.uniform1i(graph.lightWrapU.uShaftsTex, LEVEL1_PASS4_TEXTURE_UNITS.SHAFTS);
  }

  if (graph.lightWrapU.uWrapStrength) {
    gl.uniform1f(graph.lightWrapU.uWrapStrength, opts?.wrapStrength ?? 0.42);
  }
  if (graph.lightWrapU.uMinLumaGap) {
    gl.uniform1f(graph.lightWrapU.uMinLumaGap, opts?.minLumaGap ?? LEVEL1_FIGURE_GROUND_LUMA_MIN);
  }
  if (graph.lightWrapU.uBounceColor) {
    const b = opts?.bounceRgb ?? [0, 0, 0];
    gl.uniform3f(graph.lightWrapU.uBounceColor, b[0], b[1], b[2]);
  }

  gl.bindVertexArray(graph.quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

export function disposeLevel1RelightingGraph(
  gl: WebGL2RenderingContext,
  graph?: Level1RelightingGraph | null
): void {
  if (!graph || graph.disposed) return;
  graph.disposed = true;
  graph.actorCache.clear();
  for (const hEntry of graph.horizonCache.values()) {
    deleteHorizonCacheEntryTextures(gl, hEntry);
  }
  graph.horizonCache.clear();

  for (const entry of _activeGraphs) {
    if (entry.graph === graph) {
      _activeGraphs.delete(entry);
      break;
    }
  }

  try {
    if (typeof gl.isContextLost === 'function' && gl.isContextLost()) return;
    gl.deleteProgram(graph.actorProg);
    gl.deleteProgram(graph.shadowProg);
    gl.deleteProgram(graph.kawaseDownProg);
    gl.deleteProgram(graph.kawaseUpProg);
    gl.deleteProgram(graph.lightWrapProg);
    gl.deleteVertexArray(graph.quadVao);
    gl.deleteBuffer(graph.quadVbo);
    gl.deleteBuffer(graph.sceneOpticsUbo);
    gl.deleteBuffer(graph.practicalLightsUbo);
    gl.deleteFramebuffer(graph.pass1Fbo);
    gl.deleteFramebuffer(graph.shadowFbo);
    gl.deleteFramebuffer(graph.kawaseFbo);
    gl.deleteFramebuffer(graph.compositeFbo);
    for (const tex of [
      graph.fgColorTex,
      graph.fgMetaTex,
      graph.fgShadowedTex,
      graph.practicalShadowTex,
      graph.bgSharpTex,
      graph.bgMipTex,
      graph.bgMipDownTex2,
      graph.bgMipDownTex3,
      graph.bgMipDownTex4,
      graph.fgAlphaMipTex,
      graph.fgAlphaMipDownTex2,
      graph.fgAlphaMipDownTex3,
      graph.fgAlphaMipDownTex4,
      graph.shaftsTex,
      graph.sceneLitTex,
      graph.dummyR8Tex,
      graph.dummyRgbaZeroTex,
      graph.brushGrainTex,
      graph.paperToothTex,
    ]) {
      gl.deleteTexture(tex);
    }
  } catch {
    // Ignore GL deletion errors during context loss teardown
  }
}

export function disposeAllLevel1RelightingGraphs(): void {
  const entries = Array.from(_activeGraphs);
  _activeGraphs.clear();
  for (const entry of entries) {
    disposeLevel1RelightingGraph(entry.gl, entry.graph);
  }
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  disposeAllLevel1RelightingGraphs();
});

scopeEpochGuard.registerCanvasPurgeHook(() => {
  disposeAllLevel1RelightingGraphs();
});

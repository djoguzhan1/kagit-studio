/**
 * INKTROPE V4 — Pure WebGL2 (`#version 300 es`) Dual-VAO, `std140` UBO & MSAA FBO Renderer
 * ----------------------------------------------------------------------------------------
 * Hardware-accelerated character skinning & 2.5D Klaus lighting pipeline:
 *  - Pure WebGL2 (`getContext('webgl2')` ONLY; zero WebGL1 probes or GLSL ES 1.00 shaders)
 *  - `#version 300 es` shaders with O(1) `uvec4 a_joints` UBO indexing (`BoneBlock`, 24 bones)
 *  - Unwrapped `so(2)` + Positive Polar `R(theta_bar) * S_bar * (p_rest - p_cor)` CoR skinning
 *    with exact `transformNormalCofactor2D` Jacobian normals (`0.000000 px` single-bone continuity)
 *  - 44-byte static interleaved VBO + Dual VAOs (`vaoNormal`, `vaoMirrored`) via `webglResourcePool`
 *  - Dynamic WebGL2 mesh renderer (`renderConformingMeshWebGL`) with VAO + `gl.bufferSubData`
 *  - `Pass 0` `SocketMiniAtlas` backing pass inside `<= 1024²` `RGBA8` MSAA renderbuffer FBO ->
 *    `gl.blitFramebuffer` -> `gl.invalidateFramebuffer` -> `HALO_SPEC` `texelFetch` composite
 *  - Exponential TDR cooldown recovery (`1.5s -> 3s -> 6s -> 12s -> 15s max`), `5x` single-context
 *    `WEBGL_lose_context` resilience (`SINIF-A`), `2_500 ms` idle VRAM trim, and session purge hook.
 */

import {
  RENDER_PARITY_SPEC,
  decomposeBonePolar2D,
  dequantizeParityShadeByte,
  evaluatePolarCoRPoint2D,
  quantizeParityShadeByte,
  resolveDistalHingePivotUV,
  resolveKlausLightParams,
  type FlexibleKlausLightInput,
  type GpuBoneTransform2D,
  type PolarBoneDecomposition2D,
  type ResolvedKlausLightParams,
} from './renderParitySpec';
import {
  computeCreaseUntangleDeltaIfFolded,
  getActiveGpuCharacterHandleCount,
  getOrCreateGpuCharacterHandle,
  syncResourcePoolContextEpoch,
  trimIdleGpuCharacterHandlesByAgeMs,
  type GpuCharacterHandle,
} from './webglResourcePool';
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

export const MAX_GPU_SKIN_BONES = 24;
const BONE_UBO_FLOATS = MAX_GPU_SKIN_BONES * 12; // 24 * 3 * vec4 = 288 floats (1152 bytes)
const BONE_UBO_BINDING = 0;
const MAX_POOLED_FBO_DIM = 1024;
const DYN_VERTEX_FLOATS = 9; // [posX, posY, u, v, shade, j00, j01, j10, j11] = 36 bytes
const DYN_VERTEX_BYTES = DYN_VERTEX_FLOATS * 4;
const IDLE_VRAM_TRIM_MS = 2500;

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
  bounds?: { x: number; y: number; w: number; h: number };
  forceCpuRaster?: boolean;
}

// ============================================================================
// GLSL ES 3.00 (`#version 300 es`) Shaders — Zero WebGL1 / ES 1.00 Legacy!
// ============================================================================

const VERT_GPU_SKIN_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 a_restUV;
layout(location = 1) in vec2 a_corUV;
layout(location = 2) in vec4 a_weights;
layout(location = 3) in uvec4 a_joints;
layout(location = 4) in uvec4 a_regionAndFlags;
layout(location = 5) in vec2 a_untangleDelta;

layout(std140) uniform BoneBlock {
  vec4 u_boneData[72];
};

uniform vec4 u_bounds;          // (bx, by, bw, bh)
uniform vec2 u_origin;          // (ox, oy)
uniform vec2 u_fboView;         // (fboW, fboH)
uniform float u_fboScale;       // fboW / cw
uniform float u_hasMirror;      // 1.0 if mirrorAxisX active else 0.0
uniform float u_mirrorAxisX;
uniform float u_useMirroredShade;
uniform float u_isReflection;
uniform float u_hasUntangle;
uniform vec4 u_shoulderPivots;  // (shLU, shLV, shRU, shRV)
uniform vec4 u_headParallax;    // (ampPx, headCenterX, headCenterY, headEndV)
uniform float u_hatFollowPx;

out vec2 v_uv;
out float v_shade;
out vec4 v_jacobian;

vec2 evalPolarCoR(vec2 restPx, vec2 corPx, bool hasValidCor, out vec4 outJac) {
  float wSum = 0.0;
  vec2 lbsPos = vec2(0.0);
  vec2 lbsCor = vec2(0.0);
  vec4 jac = vec4(0.0);
  float thetaBar = 0.0;
  float sxBar = 0.0;
  float syBar = 0.0;

  for (int k = 0; k < 4; k++) {
    float w = a_weights[k];
    if (w <= 1e-6) continue;
    uint bi = min(a_joints[k], 23u);
    uint baseIdx = bi * 3u;
    vec4 r0 = u_boneData[baseIdx];
    vec4 r1 = u_boneData[baseIdx + 1u];
    vec4 r2 = u_boneData[baseIdx + 2u];

    wSum += w;
    lbsPos += w * vec2(
      r0.x * restPx.x + r0.y * restPx.y + r0.z,
      r1.x * restPx.x + r1.y * restPx.y + r1.z
    );
    jac += w * vec4(r0.x, r0.y, r1.x, r1.y);

    if (hasValidCor) {
      lbsCor += w * vec2(
        r0.x * corPx.x + r0.y * corPx.y + r0.z,
        r1.x * corPx.x + r1.y * corPx.y + r1.z
      );
      thetaBar += w * r0.w;
      sxBar += w * r1.w;
      syBar += w * r2.x;
    }
  }

  if (wSum <= 1e-6) {
    outJac = vec4(1.0, 0.0, 0.0, 1.0);
    return restPx;
  }

  float invW = 1.0 / wSum;
  lbsPos *= invW;
  jac *= invW;

  if (!hasValidCor || (a_weights.x * invW) >= 0.999999) {
    outJac = jac;
    return lbsPos;
  }

  lbsCor *= invW;
  thetaBar *= invW;
  sxBar *= invW;
  syBar *= invW;

  float c = cos(thetaBar);
  float s = sin(thetaBar);
  float dx = (restPx.x - corPx.x) * sxBar;
  float dy = (restPx.y - corPx.y) * syBar;

  outJac = vec4(c * sxBar, -s * syBar, s * sxBar, c * syBar);
  return lbsCor + vec2(c * dx - s * dy, s * dx + c * dy);
}

void main() {
  vec2 restPx = a_restUV * u_bounds.zw;
  bool validCor = a_corUV.x >= -0.5;
  vec2 corPx = validCor ? (a_corUV * u_bounds.zw) : vec2(0.0);

  vec4 jac;
  vec2 localPos = evalPolarCoR(restPx, corPx, validCor, jac);

  uint shFlag = a_regionAndFlags.y;
  if (shFlag == 1u || shFlag == 2u) {
    uint armBi = (shFlag == 1u) ? 3u : 5u;
    float armAbsRot = abs(u_boneData[armBi * 3u + 2u].y);
    if (armAbsRot > 0.72) {
      float tHigh = min(1.0, (armAbsRot - 0.72) / 0.65);
      float dqsMix = tHigh * tHigh * (3.0 - 2.0 * tHigh) * 0.62;
      vec2 shUV = (shFlag == 1u) ? u_shoulderPivots.xy : u_shoulderPivots.zw;
      vec4 shJac;
      vec2 shPos = evalPolarCoR(restPx, shUV * u_bounds.zw, true, shJac);
      localPos = mix(localPos, shPos, dqsMix);
      jac = mix(jac, shJac, dqsMix);
    }
  }

  float headWt = 0.0;
  if (a_joints.x == 2u) headWt += a_weights.x;
  if (a_joints.y == 2u) headWt += a_weights.y;
  if (a_joints.z == 2u) headWt += a_weights.z;
  if (a_joints.w == 2u) headWt += a_weights.w;

  if (headWt > 1e-5) {
    float headRot = u_boneData[2u * 3u + 2u].y;
    float ch = cos(headRot);
    float sh = sin(headRot);
    float ampPx = u_headParallax.x;
    float hcX = u_headParallax.y;
    float hcY = u_headParallax.z;
    float hEndV = u_headParallax.w;

    if (abs(ampPx) > 1e-5 && a_restUV.y >= (hcY - 0.08) && a_restUV.y <= (hEndV - 0.02)) {
      float rx = abs(a_restUV.x - hcX) / 0.16;
      if (rx < 1.0) {
        float depth = sqrt(max(0.0, 1.0 - rx * rx));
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

  vec2 worldPos = u_bounds.xy + localPos + a_untangleDelta * u_hasUntangle;
  if (u_hasMirror > 0.5) {
    worldPos.x = 2.0 * u_mirrorAxisX - worldPos.x;
  }

  uint shadeByte = (u_useMirroredShade > 0.5) ? a_regionAndFlags.w : a_regionAndFlags.z;
  v_shade = (u_isReflection > 0.5) ? 1.0 : (0.72 + (float(shadeByte) / 255.0) * 0.40);
  v_uv = a_restUV;
  v_jacobian = jac;

  vec2 localScreen = (worldPos - u_origin) * u_fboScale;
  float ndcX = (localScreen.x / u_fboView.x) * 2.0 - 1.0;
  float ndcY = 1.0 - (localScreen.y / u_fboView.y) * 2.0;
  gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
}
`;

const VERT_DYN_MESH_ES300_SRC = `#version 300 es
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

void main() {
  v_uv = a_uv;
  v_shade = a_shade;
  v_jacobian = a_jacobian;
  vec2 scaled = a_pos * u_fboScale;
  float ndcX = (scaled.x / u_fboView.x) * 2.0 - 1.0;
  float ndcY = 1.0 - (scaled.y / u_fboView.y) * 2.0;
  gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
}
`;

const VERT_SOCKET_ES300_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 a_restUV;
layout(location = 1) in vec2 a_atlasUV;
layout(location = 2) in uint a_boneIdx;

layout(std140) uniform BoneBlock {
  vec4 u_boneData[72];
};

uniform vec4 u_bounds;
uniform vec2 u_origin;
uniform vec2 u_fboView;
uniform float u_fboScale;
uniform float u_hasMirror;
uniform float u_mirrorAxisX;

out vec2 v_uv;
out float v_shade;
out vec4 v_jacobian;

void main() {
  uint bi = min(a_boneIdx, 23u);
  uint baseIdx = bi * 3u;
  vec4 r0 = u_boneData[baseIdx];
  vec4 r1 = u_boneData[baseIdx + 1u];

  vec2 restPx = a_restUV * u_bounds.zw;
  vec2 localPos = vec2(
    r0.x * restPx.x + r0.y * restPx.y + r0.z,
    r1.x * restPx.x + r1.y * restPx.y + r1.z
  );
  vec2 worldPos = u_bounds.xy + localPos;
  if (u_hasMirror > 0.5) {
    worldPos.x = 2.0 * u_mirrorAxisX - worldPos.x;
  }

  v_uv = a_atlasUV;
  v_shade = 1.0;
  v_jacobian = vec4(1.0, 0.0, 0.0, 1.0);

  vec2 localScreen = (worldPos - u_origin) * u_fboScale;
  float ndcX = (localScreen.x / u_fboView.x) * 2.0 - 1.0;
  float ndcY = 1.0 - (localScreen.y / u_fboView.y) * 2.0;
  gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
}
`;

const FRAG_MESH_ES300_SRC = `#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform sampler2D u_normalTex;
uniform float u_klausActive;
uniform float u_hasMirror;
uniform vec3 u_lightDir;
uniform vec3 u_rimColor;
uniform vec4 u_shadowTint;

in vec2 v_uv;
in float v_shade;
in vec4 v_jacobian;

out vec4 fragColor;

void main() {
  vec4 c = texture(u_tex, v_uv);
  if (c.a < (3.5 / 255.0)) discard;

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

    float ndl = dot(n, u_lightDir);
    if (ndl < 0.22) {
      float t = clamp((0.22 - ndl) * 2.1, 0.0, 1.0) * u_shadowTint.a;
      rgb = mix(rgb, u_shadowTint.rgb, t);
    }

    float edge = 1.0 - max(0.0, n.z);
    float litEdge = max(0.0, n.x * u_lightDir.x + n.y * u_lightDir.y + 0.25);
    float rim = edge * edge * litEdge;
    if (rim > 0.04) {
      rgb = clamp(rgb + u_rimColor * rim, 0.0, 1.0);
    }
  }

  fragColor = vec4(rgb * c.a, c.a);
}
`;

const VERT_COMPOSITE_ES300_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_quad;
out vec2 v_quadUv;

void main() {
  v_quadUv = a_quad * 0.5 + 0.5;
  gl_Position = vec4(a_quad, 0.0, 1.0);
}
`;

const FRAG_COMPOSITE_ES300_SRC = `#version 300 es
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
// WebGL2 Renderer State, Cooldown Backoff & Context-Loss Recovery (`contextEpoch`)
// ============================================================================

interface KlausUniformLocations {
  uTex: WebGLUniformLocation | null;
  uNormalTex: WebGLUniformLocation | null;
  uKlausActive: WebGLUniformLocation | null;
  uHasMirror: WebGLUniformLocation | null;
  uLightDir: WebGLUniformLocation | null;
  uRimColor: WebGLUniformLocation | null;
  uShadowTint: WebGLUniformLocation | null;
}

interface GlEpochResources {
  gpuSkinProg: WebGLProgram;
  dynMeshProg: WebGLProgram;
  socketProg: WebGLProgram;
  compProg: WebGLProgram;

  uboBones: WebGLBuffer;
  quadVbo: WebGLBuffer;
  quadVao: WebGLVertexArrayObject;

  dynVbo: WebGLBuffer;
  dynVboCapBytes: number;
  dynIbo: WebGLBuffer;
  dynIboCapBytes: number;
  dynVao: WebGLVertexArrayObject;

  neutralNormalTex: WebGLTexture;

  msaaSamples: number;
  msaaFbo: WebGLFramebuffer | null;
  msaaColorRbo: WebGLRenderbuffer | null;
  resolveFbo: WebGLFramebuffer;
  resolveTex: WebGLTexture;
  fboAllocW: number;
  fboAllocH: number;

  skinU: {
    uBounds: WebGLUniformLocation | null;
    uOrigin: WebGLUniformLocation | null;
    uFboView: WebGLUniformLocation | null;
    uFboScale: WebGLUniformLocation | null;
    uHasMirror: WebGLUniformLocation | null;
    uMirrorAxisX: WebGLUniformLocation | null;
    uUseMirroredShade: WebGLUniformLocation | null;
    uIsReflection: WebGLUniformLocation | null;
    uHasUntangle: WebGLUniformLocation | null;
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
    uBounds: WebGLUniformLocation | null;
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

const _uboScratchF32 = new Float32Array(BONE_UBO_FLOATS);
const _polarScratch: PolarBoneDecomposition2D = { sx: 1, sy: 1, theta: 0 };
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
 * Shrinks pooled MSAA/resolve FBO attachments & shared offscreen WebGL2 canvas dimensions
 * when leaving 3D/skinned modes or purging an authenticated session, without destroying the
 * single shared WebGL2 context (`SINIF-A`).
 */
export function shrinkWebGLMasterBuffersFor2DMode(): void {
  const state = _masterState;
  if (!state) return;
  const { gl, res, canvas } = state;
  if (!res || state.contextLost || gl.isContextLost()) return;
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

// Register canonical session purge hook so logout/account switch immediately zeroes shared GPU pools (`VETO-S2-12`)
scopeEpochGuard.registerSessionPurgeHook(() => {
  trimWebGLIdleBuffers(0);
  shrinkWebGLMasterBuffersFor2DMode();
});

export function resetWebGL2RendererForTests(): void {
  if (_idleTrimTimer !== null) {
    clearTimeout(_idleTrimTimer);
    _idleTrimTimer = null;
  }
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

function linkEs300Program(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string,
  bindBoneBlock: boolean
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
  if (bindBoneBlock) {
    const blk = gl.getUniformBlockIndex(prog, 'BoneBlock');
    if (blk !== gl.INVALID_INDEX) {
      gl.uniformBlockBinding(prog, blk, BONE_UBO_BINDING);
    }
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
    uKlausActive: gl.getUniformLocation(prog, 'u_klausActive'),
    uHasMirror: gl.getUniformLocation(prog, 'u_hasMirror'),
    uLightDir: gl.getUniformLocation(prog, 'u_lightDir'),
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
    uboBones?: WebGLBuffer | null;
    quadVbo?: WebGLBuffer | null;
    quadVao?: WebGLVertexArrayObject | null;
    dynVbo?: WebGLBuffer | null;
    dynIbo?: WebGLBuffer | null;
    dynVao?: WebGLVertexArrayObject | null;
    neutralNormalTex?: WebGLTexture | null;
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
    if (partial.uboBones) gl.deleteBuffer(partial.uboBones);
    if (partial.quadVbo) gl.deleteBuffer(partial.quadVbo);
    if (partial.dynVbo) gl.deleteBuffer(partial.dynVbo);
    if (partial.dynIbo) gl.deleteBuffer(partial.dynIbo);
    if (partial.msaaFbo) gl.deleteFramebuffer(partial.msaaFbo);
    if (partial.msaaColorRbo) gl.deleteRenderbuffer(partial.msaaColorRbo);
    if (partial.resolveFbo) gl.deleteFramebuffer(partial.resolveFbo);
    if (partial.neutralNormalTex) gl.deleteTexture(partial.neutralNormalTex);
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

  const gpuSkinProg = linkEs300Program(gl, VERT_GPU_SKIN_ES300_SRC, FRAG_MESH_ES300_SRC, true);
  const dynMeshProg = linkEs300Program(gl, VERT_DYN_MESH_ES300_SRC, FRAG_MESH_ES300_SRC, false);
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

  const uboBones = gl.createBuffer();
  const quadVbo = gl.createBuffer();
  const quadVao = gl.createVertexArray();
  const dynVbo = gl.createBuffer();
  const dynIbo = gl.createBuffer();
  const dynVao = gl.createVertexArray();
  const neutralNormalTex = gl.createTexture();
  const resolveFbo = gl.createFramebuffer();
  const resolveTex = gl.createTexture();

  if (
    !uboBones ||
    !quadVbo ||
    !quadVao ||
    !dynVbo ||
    !dynIbo ||
    !dynVao ||
    !neutralNormalTex ||
    !resolveFbo ||
    !resolveTex
  ) {
    destroyPartialEpochResources(gl, {
      gpuSkinProg,
      dynMeshProg,
      socketProg,
      compProg,
      uboBones,
      quadVbo,
      quadVao,
      dynVbo,
      dynIbo,
      dynVao,
      neutralNormalTex,
      resolveFbo,
      resolveTex,
    });
    return null;
  }

  try {
    // Initialize BoneBlock UBO (1152 bytes)
    gl.bindBuffer(gl.UNIFORM_BUFFER, uboBones);
    gl.bufferData(gl.UNIFORM_BUFFER, BONE_UBO_FLOATS * 4, gl.DYNAMIC_DRAW);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, BONE_UBO_BINDING, uboBones);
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
        uboBones,
        quadVbo,
        quadVao,
        dynVbo,
        dynIbo,
        dynVao,
        neutralNormalTex,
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
      uboBones,
      quadVbo,
      quadVao,
      dynVbo,
      dynVboCapBytes: initDynCapBytes,
      dynIbo,
      dynIboCapBytes: initDynIboBytes,
      dynVao,
      neutralNormalTex,
      msaaSamples: msaaFbo && msaaColorRbo ? msaaSamples : 0,
      msaaFbo,
      msaaColorRbo,
      resolveFbo,
      resolveTex,
      fboAllocW: 0,
      fboAllocH: 0,
      skinU: {
        uBounds: gl.getUniformLocation(gpuSkinProg, 'u_bounds'),
        uOrigin: gl.getUniformLocation(gpuSkinProg, 'u_origin'),
        uFboView: gl.getUniformLocation(gpuSkinProg, 'u_fboView'),
        uFboScale: gl.getUniformLocation(gpuSkinProg, 'u_fboScale'),
        uHasMirror: gl.getUniformLocation(gpuSkinProg, 'u_hasMirror'),
        uMirrorAxisX: gl.getUniformLocation(gpuSkinProg, 'u_mirrorAxisX'),
        uUseMirroredShade: gl.getUniformLocation(gpuSkinProg, 'u_useMirroredShade'),
        uIsReflection: gl.getUniformLocation(gpuSkinProg, 'u_isReflection'),
        uHasUntangle: gl.getUniformLocation(gpuSkinProg, 'u_hasUntangle'),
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
        uBounds: gl.getUniformLocation(socketProg, 'u_bounds'),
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
    };
  } catch {
    destroyPartialEpochResources(gl, {
      gpuSkinProg,
      dynMeshProg,
      socketProg,
      compProg,
      uboBones,
      quadVbo,
      quadVao,
      dynVbo,
      dynIbo,
      dynVao,
      neutralNormalTex,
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

function uploadBonesToUbo(
  gl: WebGL2RenderingContext,
  ubo: WebGLBuffer,
  bones: readonly GpuBoneTransform2D[]
): void {
  const count = Math.min(MAX_GPU_SKIN_BONES, bones.length);
  for (let b = 0; b < MAX_GPU_SKIN_BONES; b++) {
    const off = b * 12;
    if (b < count && bones[b]) {
      const gb = bones[b];
      const pol = decomposeBonePolar2D(gb, _polarScratch);
      _uboScratchF32[off + 0] = gb.m00;
      _uboScratchF32[off + 1] = gb.m01;
      _uboScratchF32[off + 2] = gb.tx;
      _uboScratchF32[off + 3] = pol.theta;

      _uboScratchF32[off + 4] = gb.m10;
      _uboScratchF32[off + 5] = gb.m11;
      _uboScratchF32[off + 6] = gb.ty;
      _uboScratchF32[off + 7] = pol.sx;

      _uboScratchF32[off + 8] = pol.sy;
      _uboScratchF32[off + 9] = Number.isFinite(gb.rotRad) ? gb.rotRad : pol.theta;
      _uboScratchF32[off + 10] = 0;
      _uboScratchF32[off + 11] = 0;
    } else {
      _uboScratchF32[off + 0] = 1;
      _uboScratchF32[off + 1] = 0;
      _uboScratchF32[off + 2] = 0;
      _uboScratchF32[off + 3] = 0;

      _uboScratchF32[off + 4] = 0;
      _uboScratchF32[off + 5] = 1;
      _uboScratchF32[off + 6] = 0;
      _uboScratchF32[off + 7] = 1;

      _uboScratchF32[off + 8] = 1;
      _uboScratchF32[off + 9] = 0;
      _uboScratchF32[off + 10] = 0;
      _uboScratchF32[off + 11] = 0;
    }
  }

  gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
  gl.bufferSubData(gl.UNIFORM_BUFFER, 0, _uboScratchF32);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, BONE_UBO_BINDING, ubo);
  gl.bindBuffer(gl.UNIFORM_BUFFER, null);
}

function bindKlausAndTextures(
  gl: WebGL2RenderingContext,
  u: KlausUniformLocations,
  texColor: WebGLTexture,
  texNormal: WebGLTexture,
  klausInput: KlausLightConfig | FlexibleKlausLightInput | null | undefined,
  hasMirror: boolean
): void {
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, texColor);
  gl.uniform1i(u.uTex, 0);

  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, texNormal);
  gl.uniform1i(u.uNormalTex, 1);

  gl.uniform1f(u.uHasMirror, hasMirror ? 1.0 : 0.0);

  const resolved = resolveKlausLightParams(klausInput, _klausScratch);
  if (resolved) {
    gl.uniform1f(u.uKlausActive, 1.0);
    gl.uniform3f(u.uLightDir, resolved.lx, resolved.ly, resolved.lz);
    gl.uniform3f(u.uRimColor, resolved.rimColorR, resolved.rimColorG, resolved.rimColorB);
    gl.uniform4f(
      u.uShadowTint,
      resolved.shadowR,
      resolved.shadowG,
      resolved.shadowB,
      resolved.shadowStrength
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
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  return { fboW, fboH, fboScale, bufH, usedMsaa };
}

function renderPass0SocketMiniAtlas(
  gl: WebGL2RenderingContext,
  res: GlEpochResources,
  handle: GpuCharacterHandle,
  bounds: { x: number; y: number; w: number; h: number },
  ox: number,
  oy: number,
  fboW: number,
  fboH: number,
  fboScale: number,
  mirrorAxisX: number | null,
  klausLight: KlausLightConfig | FlexibleKlausLightInput | null | undefined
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
  gl.uniform4f(res.sockU.uBounds, bounds.x, bounds.y, bounds.w, bounds.h);
  gl.uniform2f(res.sockU.uOrigin, ox, oy);
  gl.uniform2f(res.sockU.uFboView, fboW, fboH);
  gl.uniform1f(res.sockU.uFboScale, fboScale);
  gl.uniform1f(res.sockU.uHasMirror, hasMirror ? 1.0 : 0.0);
  gl.uniform1f(res.sockU.uMirrorAxisX, hasMirror ? mirrorAxisX! : 0.0);

  bindKlausAndTextures(
    gl,
    res.sockU.klaus,
    handle.texSocketAtlas,
    res.neutralNormalTex,
    klausLight,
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

  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.activeTexture(gl.TEXTURE0);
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

// ============================================================================
// Primary Public APIs
// ============================================================================

/**
 * Hardware WebGL2 `#version 300 es` GPU Vertex-Shader Skinning (`renderConformingMeshWebGLGpuSkinned`).
 * Zero per-vertex CPU skinning, 44-byte static VBO + Dual VAOs (`vaoNormal`, `vaoMirrored`),
 * `std140` `BoneBlock` UBO, `Pass 0` `SocketMiniAtlas`, and `RGBA8 <= 1024²` MSAA FBO.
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
    const handle = getOrCreateGpuCharacterHandle(
      gl,
      state.contextEpoch,
      state.frameCounter,
      sourceCanvas,
      mesh
    );
    if (!handle) return false;

    const targetCanvas = ctx.canvas;
    const targetW = targetCanvas ? targetCanvas.width : 4096;
    const targetH = targetCanvas ? targetCanvas.height : 4096;

    const useHalo = Boolean(opts?.nightHalo);
    const pad = useHalo ? 10 : 4;
    const ox = Math.max(0, Math.floor(screenBbox.minX) - pad);
    const oy = Math.max(0, Math.floor(screenBbox.minY) - pad);
    const ex = Math.min(targetW, Math.ceil(screenBbox.maxX) + pad);
    const ey = Math.min(targetH, Math.ceil(screenBbox.maxY) + pad);
    const cw = ex - ox;
    const ch = ey - oy;
    if (cw < 2 || ch < 2 || cw > 4096 || ch > 4096) return false;

    const fboSetup = beginFboCharacterRender(state, res, cw, ch);
    if (!fboSetup) return false;
    const { fboW, fboH, fboScale, bufH, usedMsaa } = fboSetup;

    uploadBonesToUbo(gl, res.uboBones, gpuBones);

    const mirrorAxisX = opts?.mirrorAxisX ?? null;
    const hasMirror = mirrorAxisX !== null && mirrorAxisX !== undefined;
    const isMirrored = Boolean(opts?.mirroredOrder);
    const isRefl = Boolean(opts?.isReflection);

    // Pass 0: SocketMiniAtlas backing pass inside MSAA FBO
    if (!isRefl && gpuBones.length > 1) {
      renderPass0SocketMiniAtlas(
        gl,
        res,
        handle,
        bounds,
        ox,
        oy,
        fboW,
        fboH,
        fboScale,
        mirrorAxisX,
        opts?.klausLight
      );
    }

    // Check optional >120° crease-untangle residual (`null` in 99% of poses!)
    const hp = opts?.headParallax ?? null;
    const hatPx = opts?.hatFollowPx ?? 0;
    const untangleDelta = computeCreaseUntangleDeltaIfFolded(
      mesh,
      gpuBones,
      bounds,
      hp,
      hatPx
    );
    let hasUntangle = 0.0;
    if (untangleDelta) {
      gl.bindBuffer(gl.ARRAY_BUFFER, handle.vboUntangle);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, untangleDelta);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      handle.untangleZeroed = false;
      hasUntangle = 1.0;
    }

    // Pass 1: Hardware GPU Vertex-Shader Skinning via Dual VAO (`vaoNormal` / `vaoMirrored`)
    gl.useProgram(res.gpuSkinProg);
    gl.uniform4f(res.skinU.uBounds, bounds.x, bounds.y, bounds.w, bounds.h);
    gl.uniform2f(res.skinU.uOrigin, ox, oy);
    gl.uniform2f(res.skinU.uFboView, fboW, fboH);
    gl.uniform1f(res.skinU.uFboScale, fboScale);
    gl.uniform1f(res.skinU.uHasMirror, hasMirror ? 1.0 : 0.0);
    gl.uniform1f(res.skinU.uMirrorAxisX, hasMirror ? mirrorAxisX! : 0.0);
    gl.uniform1f(res.skinU.uUseMirroredShade, isMirrored ? 1.0 : 0.0);
    gl.uniform1f(res.skinU.uIsReflection, isRefl ? 1.0 : 0.0);
    gl.uniform1f(res.skinU.uHasUntangle, hasUntangle);
    gl.uniform4fv(res.skinU.uShoulderPivots, handle.shoulderPivotsUV);
    gl.uniform4f(
      res.skinU.uHeadParallax,
      hp ? hp.ampPx : 0.0,
      hp ? hp.headCenterX : 0.5,
      hp ? hp.headCenterY : 0.2,
      hp ? hp.headEndV : 0.36
    );
    gl.uniform1f(res.skinU.uHatFollowPx, hatPx);

    bindKlausAndTextures(
      gl,
      res.skinU.klaus,
      handle.texColor,
      handle.texNormal,
      opts?.klausLight,
      hasMirror
    );

    gl.bindVertexArray(isMirrored ? handle.vaoMirrored : handle.vaoNormal);
    gl.drawElements(gl.TRIANGLES, handle.indexCount, handle.indexType, 0);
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
    const gpuBones = opts?.gpuBones;
    const bounds = opts?.bounds;

    // Pass 0: SocketMiniAtlas backing pass when `gpuBones` and `bounds` are supplied
    if (!isRefl && gpuBones && gpuBones.length > 1 && bounds) {
      uploadBonesToUbo(gl, res.uboBones, gpuBones);
      renderPass0SocketMiniAtlas(
        gl,
        res,
        handle,
        bounds,
        ox,
        oy,
        fboW,
        fboH,
        fboScale,
        mirrorAxisX,
        opts?.klausLight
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

    const tris = isMirrored && mesh.trianglesMirrored ? mesh.trianglesMirrored : mesh.triangles;
    const useU32 = vCount > 65535 || tris instanceof Uint32Array;
    const idxArray =
      useU32 && !(tris instanceof Uint32Array) ? new Uint32Array(tris) : tris;
    const iboBytes = idxArray.byteLength;

    gl.useProgram(res.dynMeshProg);
    gl.uniform2f(res.dynU.uFboView, fboW, fboH);
    gl.uniform1f(res.dynU.uFboScale, fboScale);

    bindKlausAndTextures(
      gl,
      res.dynU.klaus,
      handle.texColor,
      handle.texNormal,
      opts?.klausLight,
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

  if (!opts?.isReflection && opts?.gpuBones && opts.gpuBones.length > 1 && opts?.bounds) {
    drawInpaintedSocketBackingPass(
      ctx,
      mesh,
      opts.gpuBones,
      opts.bounds,
      opts.mirrorAxisX,
      opts.klausLight
    );
  }

  const tris =
    opts?.mirroredOrder && mesh.trianglesMirrored ? mesh.trianglesMirrored : mesh.triangles;
  const uv = mesh.restUV;
  const mirrorAxisX = opts?.mirrorAxisX ?? null;

  for (let i = 0; i + 2 < tris.length; i += 3) {
    const i0 = tris[i];
    const i1 = tris[i + 1];
    const i2 = tris[i + 2];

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

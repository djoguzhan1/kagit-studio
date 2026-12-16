/**
 * Dual-Quaternion Skinning (DQS), 3D Analytic Two-Bone IK, Ground Foot-Lock,
 * Volume-Preserving Squash & Stretch, 120 Hz Verlet Ribbon, and Zero-GC SoA
 * `XPBDChainBank` Secondary Physics.
 *
 * Phase 4 + Holistic 99% Upgrade (Client Three.js WebGL2 Runtime — `src/engine/cel3d/`).
 * Quaternion convention: [x, y, z, w] matching THREE.Quaternion and
 * `validateDqsDualQuat` in `./rig3dContracts.ts`.
 *
 * Strict DAG invariant: may import `three` and leaf types only; NEVER imports
 * `./shaders/*`, `./three3dRigRuntime.ts`, stores, or UI components.
 */

import * as THREE from 'three';

// ============================================================================
// CONSTANTS & TYPES (SPEC §4.1)
// ============================================================================

/** Canonical uniform array capacity for Dual-Quaternion bone palette. */
export const MAX_DQS_BONES = 64;

/** RGBA32F DataTexture capacity for hero skeletons with > 64 bones (~84+ bones). */
export const MAX_DQS_TEXTURE_BONES = 256;

/** Maximum reach ratio for analytic 3D Two-Bone IK to prevent extension jitter. */
export const TWO_BONE_IK_MAX_REACH_RATIO = 0.98;

/** Fixed substep frequency (Hz) for Verlet ribbon secondary physics. */
export const VERLET_FIXED_SUBSTEP_HZ = 120;

/** Fixed substep duration (seconds) for Verlet ribbon secondary physics. */
export const VERLET_FIXED_DT = 1 / VERLET_FIXED_SUBSTEP_HZ;

/** Maximum clamped delta-time / accumulator cap (seconds) against tab backgrounding. */
export const VERLET_MAX_ACCUM_DT = 0.25;

/** Hard cap on fixed substeps executed within a single `step()` call. */
export const VERLET_MAX_SUBSTEPS_PER_CALL = 32;

export type Vec3Tuple = [number, number, number];
export type QuatTuple = [number, number, number, number];

export interface DualQuaternionPair {
  /** Unit rotation quaternion [x, y, z, w]. */
  real: QuatTuple;
  /** Translation dual quaternion [x, y, z, w], strictly orthogonal to `real`. */
  dual: QuatTuple;
}

export interface PackedDualQuatBuffers {
  rot: Float32Array;
  trans: Float32Array;
  boneCount: number;
  useTextureFallback: boolean;
  rgba32fTexels: Float32Array;
}

export interface TwoBoneIkInput {
  rootPos: Vec3Tuple;
  targetPos: Vec3Tuple;
  polePos: Vec3Tuple;
  upperLength: number;
  lowerLength: number;
  maxReachRatio?: number;
}

export interface TwoBoneIkResult {
  midPos: Vec3Tuple;
  endPos: Vec3Tuple;
  clamped: boolean;
  reachRatio: number;
  upperAngleRad: number;
  lowerAngleRad: number;
}

export interface VerletNode3D {
  x: number;
  y: number;
  z: number;
  px: number;
  py: number;
  pz: number;
  invMass: number;
}

export interface VerletRibbonConfig {
  nodeCount: number;
  segmentLength: number;
  gravityY?: number;
  damping?: number;
  stiffness?: number;
  floorY?: number;
  substepsPerStep?: number;
}

// ============================================================================
// GLSL #version 300 es DQS SHADER SNIPPETS & HELPERS
// ============================================================================

/**
 * Strips leading `#version 300 es` line when passing ES 3.00 shader strings to
 * `new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, ... })` (Three.js
 * automatically prepends `#version 300 es`).
 */
export function stripGlslVersionHeader(src: string): string {
  return src.replace(/^\s*#version\s+300\s+es\s*\r?\n?/, '');
}

/**
 * Shared GLSL ES 3.00 DQS uniform & skinning attribute declarations.
 * Uses `in vec4 skinIndex;` (never `uvec4`) because Three.js binds `JOINTS_0`
 * via floating-point `gl.vertexAttribPointer(..., gl.UNSIGNED_SHORT, false, ...)`.
 */
export const DQS_GLSL_ES300_UNIFORMS = /* glsl */ `
#ifndef USE_SKINNING
in vec4 skinIndex;
in vec4 skinWeight;
#endif

uniform vec4 u_dualQuatRot[64];
uniform vec4 u_dualQuatTrans[64];
uniform sampler2D uDualQuatTex;
uniform float uUseDqs;
uniform float uUseDqsTex;
uniform int uDqsBoneCount;
uniform vec3 uSquashScale;
uniform vec3 uPostSquashScale;
uniform vec3 uGroundPivot;
uniform sampler2D uSmearVelTex;
uniform float uEnableSmear;
uniform float uSmearStrength;
`.trim();

/**
 * Shared GLSL ES 3.00 Dual-Quaternion Skinning transform functions:
 * - Supports both <= 64 uniform array path and > 64 RGBA32F `DataTexture` fallback.
 * - Enforces argmax(w) antipodal sign protection (`dot(q_i, q_0) < 0.0`).
 * - Normalizes blended real/dual pair and projects orthogonality (`qd -= q0 * dot(q0, qd)`).
 * - Supports trailing smear along welded `aSmoothNormal` via `1 x boneCount` `uSmearVelTex`.
 * - Applies character-space squash post-DQS around `uGroundPivot` (`uPostSquashScale`)
 *   while keeping pre-DQS `uSquashScale` neutral `[1,1,1]` so bone pivots never shear.
 */
export const DQS_GLSL_ES300_TRANSFORM_FN = /* glsl */ `
void fetchDualQuat(int j, out vec4 qr, out vec4 qd) {
  if (uUseDqsTex > 0.5) {
    int maxIdx = max(uDqsBoneCount - 1, 0);
    int safeIdx = clamp(j, 0, maxIdx);
    qr = texelFetch(uDualQuatTex, ivec2(0, safeIdx), 0);
    qd = texelFetch(uDualQuatTex, ivec2(1, safeIdx), 0);
  } else {
    int safeIdx = clamp(j, 0, 63);
    qr = u_dualQuatRot[safeIdx];
    qd = u_dualQuatTrans[safeIdx];
  }
}

void computeBlendedDualQuat(out vec4 q0, out vec4 qd, out bool hasValidBlend) {
  q0 = vec4(0.0, 0.0, 0.0, 1.0);
  qd = vec4(0.0);
  hasValidBlend = false;

  if (uUseDqs <= 0.5) {
    return;
  }

  ivec4 jIdx = ivec4(
    int(skinIndex.x + 0.5),
    int(skinIndex.y + 0.5),
    int(skinIndex.z + 0.5),
    int(skinIndex.w + 0.5)
  );
  vec4 w = max(skinWeight, vec4(0.0));
  float wSum = w.x + w.y + w.z + w.w;
  if (wSum <= 1e-6) {
    return;
  }

  vec4 q0r, q0d, q1r, q1d, q2r, q2d, q3r, q3d;
  fetchDualQuat(jIdx.x, q0r, q0d);
  fetchDualQuat(jIdx.y, q1r, q1d);
  fetchDualQuat(jIdx.z, q2r, q2d);
  fetchDualQuat(jIdx.w, q3r, q3d);

  // S2-4 / S3-07: argmax_{i in 0..3} w_i antipodal hemisphere anchor
  vec4 q_0 = q0r;
  float maxW = w.x;
  if (w.y > maxW) {
    maxW = w.y;
    q_0 = q1r;
  }
  if (w.z > maxW) {
    maxW = w.z;
    q_0 = q2r;
  }
  if (w.w > maxW) {
    q_0 = q3r;
  }

  if (dot(q0r, q_0) < 0.0) { q0r = -q0r; q0d = -q0d; }
  if (dot(q1r, q_0) < 0.0) { q1r = -q1r; q1d = -q1d; }
  if (dot(q2r, q_0) < 0.0) { q2r = -q2r; q2d = -q2d; }
  if (dot(q3r, q_0) < 0.0) { q3r = -q3r; q3d = -q3d; }

  vec4 blendReal = q0r * w.x + q1r * w.y + q2r * w.z + q3r * w.w;
  vec4 blendDual = q0d * w.x + q1d * w.y + q2d * w.z + q3d * w.w;

  float realLen = length(blendReal);
  if (realLen <= 1e-6) {
    return;
  }

  float invLen = 1.0 / realLen;
  q0 = blendReal * invLen;
  qd = blendDual * invLen;
  qd -= q0 * dot(q0, qd);
  hasValidBlend = true;
}

vec3 dqsTransformPoint(vec3 v, vec4 q0, vec4 qd) {
  return v
    + 2.0 * cross(q0.xyz, cross(q0.xyz, v) + q0.w * v)
    + 2.0 * (q0.w * qd.xyz - qd.w * q0.xyz + cross(q0.xyz, qd.xyz));
}

vec3 dqsTransformNormal(vec3 n, vec4 q0) {
  vec3 rotated = n + 2.0 * cross(q0.xyz, cross(q0.xyz, n) + q0.w * n);
  float nLen = length(rotated);
  return nLen > 1e-6 ? rotated / nLen : vec3(0.0, 1.0, 0.0);
}

void fetchBlendedSmearVelocity(out vec3 vel, out float smearAmt) {
  vel = vec3(0.0);
  smearAmt = 0.0;
  if (uEnableSmear <= 0.5 || uDqsBoneCount <= 0) {
    return;
  }
  vec4 w = max(skinWeight, vec4(0.0));
  float wSum = w.x + w.y + w.z + w.w;
  if (wSum <= 1e-6) {
    return;
  }
  w /= wSum;

  int maxIdx = max(uDqsBoneCount - 1, 0);
  int j0 = clamp(int(skinIndex.x + 0.5), 0, maxIdx);
  int j1 = clamp(int(skinIndex.y + 0.5), 0, maxIdx);
  int j2 = clamp(int(skinIndex.z + 0.5), 0, maxIdx);
  int j3 = clamp(int(skinIndex.w + 0.5), 0, maxIdx);

  vec4 s0 = texelFetch(uSmearVelTex, ivec2(0, j0), 0);
  vec4 s1 = texelFetch(uSmearVelTex, ivec2(0, j1), 0);
  vec4 s2 = texelFetch(uSmearVelTex, ivec2(0, j2), 0);
  vec4 s3 = texelFetch(uSmearVelTex, ivec2(0, j3), 0);

  vec4 blended = s0 * w.x + s1 * w.y + s2 * w.z + s3 * w.w;
  vel = blended.xyz;
  smearAmt = clamp(blended.w, 0.0, 1.0);
}

void applyTrailingSmear(inout vec3 pos, vec3 postDqsSmoothNorm) {
  if (uEnableSmear <= 0.5) {
    return;
  }
  vec3 vel;
  float smearAmt;
  fetchBlendedSmearVelocity(vel, smearAmt);
  float speed = length(vel);
  if (speed <= 1e-5 || smearAmt <= 1e-4) {
    return;
  }
  vec3 vDir = vel / speed;
  float nLen = length(postDqsSmoothNorm);
  vec3 sNorm = nLen > 1e-6 ? postDqsSmoothNorm / nLen : -vDir;
  float trailAlign = max(0.0, dot(sNorm, -vDir));
  float strength = uSmearStrength > 1e-4 ? uSmearStrength : 1.0;
  float stretchM = clamp(speed * smearAmt * pow(trailAlign, 1.5) * 0.035 * strength, 0.0, 0.22);
  pos += sNorm * stretchM;
}

vec3 resolvePostDqsSquash() {
  return dot(uPostSquashScale, uPostSquashScale) > 1e-8
    ? max(uPostSquashScale, vec3(1e-4))
    : vec3(1.0);
}

void applyDqsSquashAndSkin(inout vec3 localPos, inout vec3 localNorm) {
  vec3 preSquash = dot(uSquashScale, uSquashScale) > 1e-8
    ? max(uSquashScale, vec3(1e-4))
    : vec3(1.0);
  localPos *= preSquash;
  vec3 invSquashNorm = localNorm / preSquash;
  float normLen = length(invSquashNorm);
  localNorm = normLen > 1e-6 ? invSquashNorm / normLen : vec3(0.0, 1.0, 0.0);

  vec4 q0;
  vec4 qd;
  bool valid;
  computeBlendedDualQuat(q0, qd, valid);
  if (valid) {
    localPos = dqsTransformPoint(localPos, q0, qd);
    localNorm = dqsTransformNormal(localNorm, q0);
  }

  applyTrailingSmear(localPos, localNorm);

  vec3 postSquash = resolvePostDqsSquash();
  localPos = uGroundPivot + postSquash * (localPos - uGroundPivot);
  vec3 postInvNorm = localNorm / postSquash;
  float postLen = length(postInvNorm);
  localNorm = postLen > 1e-6 ? postInvNorm / postLen : vec3(0.0, 1.0, 0.0);
}

void applyDqsSquashAndSkinWithSmoothNormalOutQ0(
  inout vec3 localPos,
  inout vec3 localNorm,
  inout vec3 smoothNorm,
  out vec4 outQ0,
  out bool outValid
) {
  vec3 preSquash = dot(uSquashScale, uSquashScale) > 1e-8
    ? max(uSquashScale, vec3(1e-4))
    : vec3(1.0);
  localPos *= preSquash;

  vec3 scaledNorm = localNorm / preSquash;
  float nLen = length(scaledNorm);
  localNorm = nLen > 1e-6 ? scaledNorm / nLen : vec3(0.0, 1.0, 0.0);

  vec3 scaledSmooth = smoothNorm / preSquash;
  float sLen = length(scaledSmooth);
  smoothNorm = sLen > 1e-6 ? scaledSmooth / sLen : localNorm;

  vec4 qd;
  computeBlendedDualQuat(outQ0, qd, outValid);
  if (outValid) {
    localPos = dqsTransformPoint(localPos, outQ0, qd);
    localNorm = dqsTransformNormal(localNorm, outQ0);
    smoothNorm = dqsTransformNormal(smoothNorm, outQ0);
  }

  applyTrailingSmear(localPos, smoothNorm);

  vec3 postSquash = resolvePostDqsSquash();
  localPos = uGroundPivot + postSquash * (localPos - uGroundPivot);

  vec3 postInvNorm = localNorm / postSquash;
  float postNLen = length(postInvNorm);
  localNorm = postNLen > 1e-6 ? postInvNorm / postNLen : vec3(0.0, 1.0, 0.0);

  vec3 postInvSmooth = smoothNorm / postSquash;
  float postSLen = length(postInvSmooth);
  smoothNorm = postSLen > 1e-6 ? postInvSmooth / postSLen : localNorm;
}

void applyDqsSquashAndSkinWithSmoothNormal(
  inout vec3 localPos,
  inout vec3 localNorm,
  inout vec3 smoothNorm
) {
  vec4 q0;
  bool valid;
  applyDqsSquashAndSkinWithSmoothNormalOutQ0(localPos, localNorm, smoothNorm, q0, valid);
}
`.trim();

/**
 * Complete `#version 300 es` DQS vertex shader with pre-DQS morph-target hooks,
 * Squash & Stretch, 64-bone uniform array + >64-bone texture fallback, and
 * antipodal protection. Pass through `stripGlslVersionHeader()` for Three.js `GLSL3`.
 */
export const DQS_VERTEX_SHADER_ES300 = /* glsl */ `#version 300 es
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
  vWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
`;

// ============================================================================
// CPU / GPU EQUIVALENT DQS MATH
// ============================================================================

const IDENTITY_DUAL_QUAT: DualQuaternionPair = {
  real: [0, 0, 0, 1],
  dual: [0, 0, 0, 0],
};

function cloneIdentityDualQuat(): DualQuaternionPair {
  return {
    real: [0, 0, 0, 1],
    dual: [0, 0, 0, 0],
  };
}

/**
 * Converts a 4x4 column-major transform matrix (ArrayLike<number> or THREE.Matrix4)
 * into a strictly valid unit DualQuaternionPair `[x, y, z, w]`.
 *
 * Performs Gram-Schmidt column orthonormalization on the upper-left 3x3 basis
 * to strip uniform/anisotropic scale and shear so `||real|| === 1.0` and
 * `dot(real, dual) === 0.0` always pass `validateDqsDualQuat`.
 */
export function mat4ToDualQuat(m: ArrayLike<number> | THREE.Matrix4): DualQuaternionPair {
  const e = m instanceof THREE.Matrix4 ? m.elements : m;
  if (!e || e.length < 16) {
    return cloneIdentityDualQuat();
  }

  for (let i = 0; i < 16; i++) {
    if (!Number.isFinite(e[i])) {
      return cloneIdentityDualQuat();
    }
  }

  // Column 0 (X axis)
  let x0 = e[0];
  let x1 = e[1];
  let x2 = e[2];
  const xLen = Math.hypot(x0, x1, x2);
  if (xLen <= 1e-8) {
    return cloneIdentityDualQuat();
  }
  x0 /= xLen;
  x1 /= xLen;
  x2 /= xLen;

  // Column 1 (Y axis) orthogonalized against X
  let y0 = e[4];
  let y1 = e[5];
  let y2 = e[6];
  const dotXY = x0 * y0 + x1 * y1 + x2 * y2;
  y0 -= dotXY * x0;
  y1 -= dotXY * x1;
  y2 -= dotXY * x2;
  const yLen = Math.hypot(y0, y1, y2);
  if (yLen <= 1e-8) {
    // Construct deterministic orthogonal Y axis
    if (Math.abs(x0) < 0.9) {
      y0 = 0;
      y1 = x2;
      y2 = -x1;
    } else {
      y0 = -x2;
      y1 = 0;
      y2 = x0;
    }
    const fbLen = Math.hypot(y0, y1, y2);
    if (fbLen <= 1e-8) {
      return cloneIdentityDualQuat();
    }
    y0 /= fbLen;
    y1 /= fbLen;
    y2 /= fbLen;
  } else {
    y0 /= yLen;
    y1 /= yLen;
    y2 /= yLen;
  }

  // Column 2 (Z axis = X cross Y) guarantees det(R) = +1 (SO(3))
  const z0 = x1 * y2 - x2 * y1;
  const z1 = x2 * y0 - x0 * y2;
  const z2 = x0 * y1 - x1 * y0;

  // Orthonormal 3x3 entries: column-major m_ij = basis_j[i]
  const m00 = x0, m01 = y0, m02 = z0;
  const m10 = x1, m11 = y1, m12 = z1;
  const m20 = x2, m21 = y2, m22 = z2;

  // Shepperd's method: SO(3) rotation matrix -> quaternion [x, y, z, w]
  const trace = m00 + m11 + m22;
  let qx: number;
  let qy: number;
  let qz: number;
  let qw: number;

  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (m21 - m12) * s;
    qy = (m02 - m20) * s;
    qz = (m10 - m01) * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }

  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen <= 1e-8 || !Number.isFinite(qLen)) {
    return cloneIdentityDualQuat();
  }
  qx /= qLen;
  qy /= qLen;
  qz /= qLen;
  qw /= qLen;

  // Translation t = (e[12], e[13], e[14])
  const tx = e[12];
  const ty = e[13];
  const tz = e[14];

  // Dual part: q_d = 0.5 * (t_pure * q_0)
  let dx = 0.5 * (tx * qw + ty * qz - tz * qy);
  let dy = 0.5 * (-tx * qz + ty * qw + tz * qx);
  let dz = 0.5 * (tx * qy - ty * qx + tz * qw);
  let dw = -0.5 * (tx * qx + ty * qy + tz * qz);

  // Project out residual non-orthogonality
  const dot = qx * dx + qy * dy + qz * dz + qw * dw;
  dx -= qx * dot;
  dy -= qy * dot;
  dz -= qz * dot;
  dw -= qw * dot;

  return {
    real: [qx, qy, qz, qw],
    dual: [dx, dy, dz, dw],
  };
}

/**
 * Packs an array of bone skinning matrices into GPU uniform arrays (`<= 64` bones)
 * and an `RGBA32F` texel buffer (`2 x boneCount` layout) for `> 64`-bone hero rigs.
 */
export function packBoneMatricesToDualQuatArrays(
  matrices: readonly (ArrayLike<number> | THREE.Matrix4)[],
  outRot?: Float32Array,
  outTrans?: Float32Array,
  outTexels?: Float32Array
): PackedDualQuatBuffers {
  const boneCount = matrices.length;
  const requiredUniformLen = MAX_DQS_BONES * 4;
  const rot = outRot && outRot.length >= requiredUniformLen ? outRot : new Float32Array(requiredUniformLen);
  const trans = outTrans && outTrans.length >= requiredUniformLen ? outTrans : new Float32Array(requiredUniformLen);

  // Initialize uniform slots to safe identity dual quaternions
  for (let b = 0; b < MAX_DQS_BONES; b++) {
    const off = b * 4;
    rot[off] = 0;
    rot[off + 1] = 0;
    rot[off + 2] = 0;
    rot[off + 3] = 1;
    trans[off] = 0;
    trans[off + 1] = 0;
    trans[off + 2] = 0;
    trans[off + 3] = 0;
  }

  const texHeight = Math.max(1, boneCount);
  const requiredTexLen = texHeight * 8;
  const rgba32fTexels =
    outTexels && outTexels.length >= requiredTexLen
      ? outTexels.subarray(0, requiredTexLen)
      : new Float32Array(requiredTexLen);

  if (boneCount === 0) {
    rgba32fTexels[0] = 0;
    rgba32fTexels[1] = 0;
    rgba32fTexels[2] = 0;
    rgba32fTexels[3] = 1; // identity real w at (0, 0)
    rgba32fTexels[4] = 0;
    rgba32fTexels[5] = 0;
    rgba32fTexels[6] = 0;
    rgba32fTexels[7] = 0;
  }

  for (let i = 0; i < boneCount; i++) {
    const dq = mat4ToDualQuat(matrices[i]);
    if (i < MAX_DQS_BONES) {
      const uOff = i * 4;
      rot[uOff] = dq.real[0];
      rot[uOff + 1] = dq.real[1];
      rot[uOff + 2] = dq.real[2];
      rot[uOff + 3] = dq.real[3];

      trans[uOff] = dq.dual[0];
      trans[uOff + 1] = dq.dual[1];
      trans[uOff + 2] = dq.dual[2];
      trans[uOff + 3] = dq.dual[3];
    }

    const tOff = i * 8;
    rgba32fTexels[tOff] = dq.real[0];
    rgba32fTexels[tOff + 1] = dq.real[1];
    rgba32fTexels[tOff + 2] = dq.real[2];
    rgba32fTexels[tOff + 3] = dq.real[3];

    rgba32fTexels[tOff + 4] = dq.dual[0];
    rgba32fTexels[tOff + 5] = dq.dual[1];
    rgba32fTexels[tOff + 6] = dq.dual[2];
    rgba32fTexels[tOff + 7] = dq.dual[3];
  }

  return {
    rot,
    trans,
    boneCount,
    useTextureFallback: boneCount > MAX_DQS_BONES,
    rgba32fTexels,
  };
}

/**
 * Allocates a `2 x boneCount` `RGBA32F` `THREE.DataTexture` for DQS bone palettes.
 * Column 0 = `real` quaternion, Column 1 = `dual` quaternion.
 */
export function createDualQuatPaletteTexture(
  boneCount: number,
  texels?: Float32Array
): THREE.DataTexture {
  const safeCount = Math.max(1, Math.floor(Number.isFinite(boneCount) ? boneCount : 1));
  const expectedLen = safeCount * 8;

  let data: Float32Array;
  if (texels && texels.length === expectedLen) {
    data = texels;
  } else {
    data = new Float32Array(expectedLen);
    for (let i = 0; i < safeCount; i++) {
      data[i * 8 + 3] = 1; // identity w
    }
    if (texels && texels.length > 0) {
      data.set(texels.subarray(0, Math.min(texels.length, expectedLen)));
    }
  }

  const texture = new THREE.DataTexture(
    data,
    2,
    safeCount,
    THREE.RGBAFormat,
    THREE.FloatType
  );
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.generateMipmaps = false;
  texture.flipY = false;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Updates an existing `2 x boneCount` `RGBA32F` DQS palette texture in place when
 * dimensions match, or reallocates its backing image buffer if bone count grew.
 */
export function updateDualQuatPaletteTexture(
  texture: THREE.DataTexture,
  texels: Float32Array,
  boneCount: number
): THREE.DataTexture {
  const safeCount = Math.max(1, Math.floor(Number.isFinite(boneCount) ? boneCount : 1));
  const expectedLen = safeCount * 8;
  const img = texture.image as { data: Float32Array | null; width: number; height: number };

  if (img.width === 2 && img.height === safeCount && img.data && img.data.length === expectedLen) {
    if (texels.length >= expectedLen) {
      img.data.set(texels.subarray(0, expectedLen));
    } else {
      img.data.set(texels);
    }
  } else {
    const nextData = new Float32Array(expectedLen);
    nextData.set(texels.subarray(0, Math.min(texels.length, expectedLen)));
    texture.image = { data: nextData, width: 2, height: safeCount } as THREE.DataTexture['image'];
  }

  texture.needsUpdate = true;
  return texture;
}

/**
 * Allocates a `1 x boneCount` `RGBA32F` `THREE.DataTexture` (`<= 4 KB` for 256 bones)
 * storing per-bone trailing smear velocity `[vx, vy, vz, s_b]` for ALL `1..256` bone rigs.
 */
export function createSmearVelocityTexture(
  boneCount: number,
  texels?: Float32Array
): THREE.DataTexture {
  const safeCount = Math.max(
    1,
    Math.min(MAX_DQS_TEXTURE_BONES, Math.floor(Number.isFinite(boneCount) ? boneCount : 1))
  );
  const expectedLen = safeCount * 4;
  const data = new Float32Array(expectedLen);
  if (texels && texels.length > 0) {
    data.set(texels.subarray(0, Math.min(texels.length, expectedLen)));
  }

  const texture = new THREE.DataTexture(
    data,
    1,
    safeCount,
    THREE.RGBAFormat,
    THREE.FloatType
  );
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.generateMipmaps = false;
  texture.flipY = false;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Updates an existing `1 x boneCount` `RGBA32F` smear velocity texture in place
 * or reallocates when bone count changes.
 */
export function updateSmearVelocityTexture(
  texture: THREE.DataTexture,
  texels: Float32Array,
  boneCount: number
): THREE.DataTexture {
  const safeCount = Math.max(
    1,
    Math.min(MAX_DQS_TEXTURE_BONES, Math.floor(Number.isFinite(boneCount) ? boneCount : 1))
  );
  const expectedLen = safeCount * 4;
  const img = texture.image as { data: Float32Array | null; width: number; height: number };

  if (img.width === 1 && img.height === safeCount && img.data && img.data.length === expectedLen) {
    img.data.fill(0);
    img.data.set(texels.subarray(0, Math.min(texels.length, expectedLen)));
  } else {
    const nextData = new Float32Array(expectedLen);
    nextData.set(texels.subarray(0, Math.min(texels.length, expectedLen)));
    texture.image = { data: nextData, width: 1, height: safeCount } as THREE.DataTexture['image'];
  }

  texture.needsUpdate = true;
  return texture;
}

/**
 * Blends dual quaternions with optional antipodal hemisphere alignment (`dot(q_i, q_ref) < 0`),
 * using `r = argmax_{i} w_i` to match the GLSL vertex shader 1:1.
 */
export function blendDualQuatsAntipodal(
  dqs: readonly DualQuaternionPair[],
  weights: readonly number[],
  enableAntipodal = true
): { blended: DualQuaternionPair; norm: number; antipodalFlipped: boolean } {
  const count = Math.min(dqs.length, weights.length);
  if (count === 0) {
    return {
      blended: cloneIdentityDualQuat(),
      norm: 1,
      antipodalFlipped: false,
    };
  }

  let refIndex = -1;
  let maxW = 0;
  for (let i = 0; i < count; i++) {
    const w = weights[i];
    if (Number.isFinite(w) && w > maxW) {
      maxW = w;
      refIndex = i;
    }
  }

  if (refIndex < 0) {
    return {
      blended: cloneIdentityDualQuat(),
      norm: 1,
      antipodalFlipped: false,
    };
  }

  const qRef = dqs[refIndex].real;
  let rx = 0, ry = 0, rz = 0, rw = 0;
  let dx = 0, dy = 0, dz = 0, dw = 0;
  let antipodalFlipped = false;

  for (let i = 0; i < count; i++) {
    const w = weights[i];
    if (!Number.isFinite(w) || w <= 0) continue;

    const qr = dqs[i].real;
    const qd = dqs[i].dual;
    const dotRef = qr[0] * qRef[0] + qr[1] * qRef[1] + qr[2] * qRef[2] + qr[3] * qRef[3];

    let sign = 1;
    if (enableAntipodal && dotRef < 0) {
      sign = -1;
      antipodalFlipped = true;
    }

    const sw = sign * w;
    rx += qr[0] * sw;
    ry += qr[1] * sw;
    rz += qr[2] * sw;
    rw += qr[3] * sw;

    dx += qd[0] * sw;
    dy += qd[1] * sw;
    dz += qd[2] * sw;
    dw += qd[3] * sw;
  }

  const norm = Math.hypot(rx, ry, rz, rw);
  if (norm <= 1e-8 || !Number.isFinite(norm)) {
    return {
      blended: cloneIdentityDualQuat(),
      norm: Number.isFinite(norm) ? norm : 0,
      antipodalFlipped,
    };
  }

  const invLen = 1 / norm;
  const q0x = rx * invLen;
  const q0y = ry * invLen;
  const q0z = rz * invLen;
  const q0w = rw * invLen;

  let qdx = dx * invLen;
  let qdy = dy * invLen;
  let qdz = dz * invLen;
  let qdw = dw * invLen;

  const dot0d = q0x * qdx + q0y * qdy + q0z * qdz + q0w * qdw;
  qdx -= q0x * dot0d;
  qdy -= q0y * dot0d;
  qdz -= q0z * dot0d;
  qdw -= q0w * dot0d;

  return {
    blended: {
      real: [q0x, q0y, q0z, q0w],
      dual: [qdx, qdy, qdz, qdw],
    },
    norm,
    antipodalFlipped,
  };
}

/** Transforms a 3D point by a normalized DualQuaternionPair (exact match to GLSL `dqsTransformPoint`). */
export function transformPointByDualQuat(p: Vec3Tuple, dq: DualQuaternionPair): Vec3Tuple {
  const [qx, qy, qz, qw] = dq.real;
  const [dx, dy, dz, dw] = dq.dual;
  const [vx, vy, vz] = p;

  const c1x = qy * vz - qz * vy + qw * vx;
  const c1y = qz * vx - qx * vz + qw * vy;
  const c1z = qx * vy - qy * vx + qw * vz;

  const rx = vx + 2 * (qy * c1z - qz * c1y);
  const ry = vy + 2 * (qz * c1x - qx * c1z);
  const rz = vz + 2 * (qx * c1y - qy * c1x);

  const tx = 2 * (qw * dx - dw * qx + (qy * dz - qz * dy));
  const ty = 2 * (qw * dy - dw * qy + (qz * dx - qx * dz));
  const tz = 2 * (qw * dz - dw * qz + (qx * dy - qy * dx));

  return [rx + tx, ry + ty, rz + tz];
}

/** Rotates & normalizes a 3D normal by a DualQuaternionPair (exact match to GLSL `dqsTransformNormal`). */
export function transformNormalByDualQuat(n: Vec3Tuple, dq: DualQuaternionPair): Vec3Tuple {
  const [qx, qy, qz, qw] = dq.real;
  const [nx, ny, nz] = n;

  const c1x = qy * nz - qz * ny + qw * nx;
  const c1y = qz * nx - qx * nz + qw * ny;
  const c1z = qx * ny - qy * nx + qw * nz;

  const rx = nx + 2 * (qy * c1z - qz * c1y);
  const ry = ny + 2 * (qz * c1x - qx * c1z);
  const rz = nz + 2 * (qx * c1y - qy * c1x);

  const len = Math.hypot(rx, ry, rz);
  if (len <= 1e-8) return [0, 1, 0];
  return [rx / len, ry / len, rz / len];
}

/**
 * CPU counterpart to `applyDqsSquashAndSkin` in GLSL for 1:1 vertex skinning parity tests.
 * Applies character-space squash post-DQS around optional `groundPivot` (`S3-06`).
 */
export function skinVertexDqsCpu(
  position: Vec3Tuple,
  normal: Vec3Tuple,
  joints: [number, number, number, number],
  weights: [number, number, number, number],
  boneDqs: readonly DualQuaternionPair[],
  squashScale: Vec3Tuple = [1, 1, 1],
  groundPivot: Vec3Tuple = [0, 0, 0]
): { position: Vec3Tuple; normal: Vec3Tuple } {
  const safePivot: Vec3Tuple = [
    Number.isFinite(groundPivot[0]) ? groundPivot[0] : 0,
    Number.isFinite(groundPivot[1]) ? groundPivot[1] : 0,
    Number.isFinite(groundPivot[2]) ? groundPivot[2] : 0,
  ];
  const sx = Number.isFinite(squashScale[0]) ? Math.max(squashScale[0], 1e-4) : 1;
  const sy = Number.isFinite(squashScale[1]) ? Math.max(squashScale[1], 1e-4) : 1;
  const sz = Number.isFinite(squashScale[2]) ? Math.max(squashScale[2], 1e-4) : 1;

  let pos: Vec3Tuple = [position[0], position[1], position[2]];
  let norm: Vec3Tuple = [normal[0], normal[1], normal[2]];

  if (boneDqs.length > 0) {
    const maxIdx = boneDqs.length - 1;
    const clampIdx = (idx: number) => Math.max(0, Math.min(maxIdx, Math.round(idx)));
    const dqs: DualQuaternionPair[] = [
      boneDqs[clampIdx(joints[0])] ?? IDENTITY_DUAL_QUAT,
      boneDqs[clampIdx(joints[1])] ?? IDENTITY_DUAL_QUAT,
      boneDqs[clampIdx(joints[2])] ?? IDENTITY_DUAL_QUAT,
      boneDqs[clampIdx(joints[3])] ?? IDENTITY_DUAL_QUAT,
    ];
    const { blended } = blendDualQuatsAntipodal(dqs, weights, true);
    pos = transformPointByDualQuat(pos, blended);
    norm = transformNormalByDualQuat(norm, blended);
  }

  const squashedPos: Vec3Tuple = [
    safePivot[0] + (pos[0] - safePivot[0]) * sx,
    safePivot[1] + (pos[1] - safePivot[1]) * sy,
    safePivot[2] + (pos[2] - safePivot[2]) * sz,
  ];
  const snx = norm[0] / sx;
  const sny = norm[1] / sy;
  const snz = norm[2] / sz;
  const sLen = Math.hypot(snx, sny, snz);
  const squashedNorm: Vec3Tuple = sLen > 1e-6 ? [snx / sLen, sny / sLen, snz / sLen] : [0, 1, 0];

  return {
    position: squashedPos,
    normal: squashedNorm,
  };
}

// ============================================================================
// KINEMATICS & SECONDARY PHYSICS
// ============================================================================

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function sanitizeVec3(v: Vec3Tuple | undefined, fallback: Vec3Tuple): Vec3Tuple {
  if (!v) return [fallback[0], fallback[1], fallback[2]];
  return [
    Number.isFinite(v[0]) ? v[0] : fallback[0],
    Number.isFinite(v[1]) ? v[1] : fallback[1],
    Number.isFinite(v[2]) ? v[2] : fallback[2],
  ];
}

/**
 * Analytic 3D Two-Bone IK solver with Gram-Schmidt pole vector alignment,
 * collinearity fallback, `maxReachRatio = 0.98` extension clamping, and
 * `target == root` singularity protection.
 */
export function solveTwoBoneIk3D(input: TwoBoneIkInput): TwoBoneIkResult {
  const rootPos = sanitizeVec3(input.rootPos, [0, 0, 0]);
  const targetPos = sanitizeVec3(input.targetPos, rootPos);
  const polePos = sanitizeVec3(input.polePos, [rootPos[0], rootPos[1], rootPos[2] + 1]);
  const L1 = Math.max(1e-5, Math.abs(Number.isFinite(input.upperLength) ? input.upperLength : 1));
  const L2 = Math.max(1e-5, Math.abs(Number.isFinite(input.lowerLength) ? input.lowerLength : 1));
  const rawRatio = input.maxReachRatio ?? TWO_BONE_IK_MAX_REACH_RATIO;
  const maxReachRatio = clamp(Number.isFinite(rawRatio) ? rawRatio : TWO_BONE_IK_MAX_REACH_RATIO, 0.01, 1.0);

  const totalLen = L1 + L2;
  const maxReach = totalLen * maxReachRatio;
  let minReach = Math.abs(L1 - L2) + 1e-4;
  if (minReach > maxReach) {
    minReach = maxReach * 0.5;
  }

  const dx = targetPos[0] - rootPos[0];
  const dy = targetPos[1] - rootPos[1];
  const dz = targetPos[2] - rootPos[2];
  const rawDist = Math.hypot(dx, dy, dz);

  // Direction from root toward target (with singularity fallback when target == root)
  let ax: number;
  let ay: number;
  let az: number;
  if (Number.isFinite(rawDist) && rawDist > 1e-6) {
    ax = dx / rawDist;
    ay = dy / rawDist;
    az = dz / rawDist;
  } else {
    const px = polePos[0] - rootPos[0];
    const py = polePos[1] - rootPos[1];
    const pz = polePos[2] - rootPos[2];
    const pLen = Math.hypot(px, py, pz);
    if (Number.isFinite(pLen) && pLen > 1e-6) {
      ax = px / pLen;
      ay = py / pLen;
      az = pz / pLen;
    } else {
      ax = 0;
      ay = -1;
      az = 0;
    }
  }

  const safeRawDist = Number.isFinite(rawDist) ? rawDist : maxReach;
  const clamped = !Number.isFinite(rawDist) || safeRawDist > maxReach || safeRawDist < minReach;
  const d = clamp(safeRawDist, minReach, maxReach);
  const reachRatio = d / totalLen;

  // Law of cosines for upper bone angle relative to root->target axis
  const cosUpper = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
  const upperAngleRad = Math.acos(cosUpper);
  const sinUpper = Math.sqrt(Math.max(0, 1 - cosUpper * cosUpper));

  // Interior angle & flexion bend angle at mid joint
  const cosInterior = clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1);
  const lowerAngleRad = Math.PI - Math.acos(cosInterior);

  // Gram-Schmidt projection of pole vector onto plane perpendicular to axis
  const pvx = polePos[0] - rootPos[0];
  const pvy = polePos[1] - rootPos[1];
  const pvz = polePos[2] - rootPos[2];
  const dotPA = pvx * ax + pvy * ay + pvz * az;
  let bx = pvx - dotPA * ax;
  let by = pvy - dotPA * ay;
  let bz = pvz - dotPA * az;
  let bLen = Math.hypot(bx, by, bz);

  if (bLen <= 1e-6) {
    // Collinearity fallback: cross axis with non-parallel reference axis
    const refX = Math.abs(az) < 0.9 ? 0 : 1;
    const refY = 0;
    const refZ = Math.abs(az) < 0.9 ? 1 : 0;
    bx = ay * refZ - az * refY;
    by = az * refX - ax * refZ;
    bz = ax * refY - ay * refX;
    bLen = Math.hypot(bx, by, bz);
  }

  if (bLen > 1e-8) {
    bx /= bLen;
    by /= bLen;
    bz /= bLen;
  } else {
    bx = 0;
    by = 0;
    bz = 1;
  }

  const midPos: Vec3Tuple = [
    rootPos[0] + ax * (L1 * cosUpper) + bx * (L1 * sinUpper),
    rootPos[1] + ay * (L1 * cosUpper) + by * (L1 * sinUpper),
    rootPos[2] + az * (L1 * cosUpper) + bz * (L1 * sinUpper),
  ];

  const endPos: Vec3Tuple = [
    rootPos[0] + ax * d,
    rootPos[1] + ay * d,
    rootPos[2] + az * d,
  ];

  return {
    midPos,
    endPos,
    clamped,
    reachRatio,
    upperAngleRad,
    lowerAngleRad,
  };
}

/**
 * Ground Foot-Locking constraint:
 * Enforces `y >= floorY` (default `0.0`) and blends horizontal `(x, z)` toward
 * `lockedAnchorXZ` during the stance phase (`stanceWeight01` in `[0, 1]`).
 */
export function applyGroundFootLock(
  footPos: Vec3Tuple,
  lockedAnchorXZ: [number, number] | null,
  stanceWeight01: number,
  floorY = 0.0
): Vec3Tuple {
  const w = clamp(Number.isFinite(stanceWeight01) ? stanceWeight01 : 0, 0, 1);
  const safeFloorY = Number.isFinite(floorY) ? floorY : 0.0;

  const anchorXValid = lockedAnchorXZ !== null && lockedAnchorXZ !== undefined && Number.isFinite(lockedAnchorXZ[0]);
  const anchorZValid = lockedAnchorXZ !== null && lockedAnchorXZ !== undefined && Number.isFinite(lockedAnchorXZ[1]);

  const fx = Number.isFinite(footPos?.[0]) ? footPos[0] : (anchorXValid ? lockedAnchorXZ![0] : 0);
  const fy = Number.isFinite(footPos?.[1]) ? footPos[1] : safeFloorY;
  const fz = Number.isFinite(footPos?.[2]) ? footPos[2] : (anchorZValid ? lockedAnchorXZ![1] : 0);

  const ax = anchorXValid ? lockedAnchorXZ![0] : fx;
  const az = anchorZValid ? lockedAnchorXZ![1] : fz;

  const x = w === 1 ? ax : w === 0 ? fx : fx * (1 - w) + ax * w;
  const z = w === 1 ? az : w === 0 ? fz : fz * (1 - w) + az * w;
  const y = Math.max(safeFloorY, fy);
  return [x, y, z];
}

/**
 * Computes volume-preserving Squash & Stretch scale `[sx, syClamped, sz]`
 * satisfying `sx = sz = 1 / Math.sqrt(syClamped)` and `sx * syClamped * sz === 1`.
 */
export function computeVolumePreservingSquashScale(
  sy: number,
  minSy = 0.5,
  maxSy = 2.0
): Vec3Tuple {
  const safeMin = Math.max(0.1, Number.isFinite(minSy) ? minSy : 0.5);
  const safeMax = Math.max(safeMin, Number.isFinite(maxSy) ? maxSy : 2.0);
  const syFinite = Number.isFinite(sy) ? sy : 1.0;
  const syClamped = clamp(syFinite, safeMin, safeMax);
  const lateral = 1 / Math.sqrt(syClamped);
  return [lateral, syClamped, lateral];
}

/**
 * Lightweight 120 Hz fixed-substep 3D Verlet/XPBD ribbon chain for hair, scarf,
 * ear tips, and tail secondary follow-through physics.
 */
export class VerletRibbon3D {
  public readonly config: Required<VerletRibbonConfig>;
  private nodes: VerletNode3D[] = [];
  private anchor: Vec3Tuple;
  private accumulator = 0;
  private totalSubstepsExecuted = 0;

  constructor(config: VerletRibbonConfig, anchorPos: Vec3Tuple = [0, 1, 0]) {
    const nodeCount = Math.max(2, Math.floor(Number.isFinite(config.nodeCount) ? config.nodeCount : 6));
    const segmentLength = Math.max(1e-4, Number.isFinite(config.segmentLength) ? config.segmentLength : 0.15);
    this.config = {
      nodeCount,
      segmentLength,
      gravityY: Number.isFinite(config.gravityY) ? config.gravityY! : -9.81,
      damping: clamp(Number.isFinite(config.damping) ? config.damping! : 0.985, 0, 1),
      stiffness: clamp(Number.isFinite(config.stiffness) ? config.stiffness! : 0.95, 0.01, 1),
      floorY: Number.isFinite(config.floorY) ? config.floorY! : 0.0,
      substepsPerStep: Math.max(1, Math.floor(Number.isFinite(config.substepsPerStep) ? config.substepsPerStep! : 4)),
    };
    this.anchor = [anchorPos[0], anchorPos[1], anchorPos[2]];
    this.reset(this.anchor);
  }

  public reset(anchorPos: Vec3Tuple = this.anchor): void {
    this.anchor = [anchorPos[0], anchorPos[1], anchorPos[2]];
    this.accumulator = 0;
    this.totalSubstepsExecuted = 0;
    this.nodes = [];

    for (let i = 0; i < this.config.nodeCount; i++) {
      const x = this.anchor[0];
      const y = Math.max(this.config.floorY, this.anchor[1] - i * this.config.segmentLength);
      const z = this.anchor[2];
      this.nodes.push({
        x,
        y,
        z,
        px: x,
        py: y,
        pz: z,
        invMass: i === 0 ? 0 : 1,
      });
    }
  }

  public setAnchor(anchorPos: Vec3Tuple): void {
    this.anchor = [anchorPos[0], anchorPos[1], anchorPos[2]];
    if (this.nodes.length > 0) {
      const root = this.nodes[0];
      root.x = anchorPos[0];
      root.y = anchorPos[1];
      root.z = anchorPos[2];
      root.px = anchorPos[0];
      root.py = anchorPos[1];
      root.pz = anchorPos[2];
    }
  }

  public getNodes(): readonly VerletNode3D[] {
    return this.nodes;
  }

  public getPositions(): Vec3Tuple[] {
    return this.nodes.map((n) => [n.x, n.y, n.z]);
  }

  public getTotalSubstepsExecuted(): number {
    return this.totalSubstepsExecuted;
  }

  /**
   * Advances the Verlet chain using a deterministic 120 Hz fixed-timestep accumulator.
   * Clamps `dtSec` with `VERLET_MAX_ACCUM_DT = 0.25` and `VERLET_MAX_SUBSTEPS_PER_CALL = 32`
   * to prevent tab-backgrounding CPU stalls.
   */
  public step(
    dtSec: number,
    anchorPos?: Vec3Tuple,
    windAccel: Vec3Tuple = [0, 0, 0]
  ): number {
    if (anchorPos) {
      this.setAnchor(anchorPos);
    }
    if (!Number.isFinite(dtSec) || dtSec <= 0) {
      return 0;
    }

    const clampedDt = Math.min(dtSec, VERLET_MAX_ACCUM_DT);
    this.accumulator = Math.min(this.accumulator + clampedDt, VERLET_MAX_ACCUM_DT);

    let substeps = 0;
    const epsilon = 1e-12;
    while (this.accumulator + epsilon >= VERLET_FIXED_DT && substeps < VERLET_MAX_SUBSTEPS_PER_CALL) {
      this.accumulator = Math.max(0, this.accumulator - VERLET_FIXED_DT);
      this.integrateFixedSubstep(windAccel);
      substeps++;
      this.totalSubstepsExecuted++;
    }

    return substeps;
  }

  private integrateFixedSubstep(windAccel: Vec3Tuple): void {
    const dtSq = VERLET_FIXED_DT * VERLET_FIXED_DT;
    const ax = Number.isFinite(windAccel[0]) ? windAccel[0] : 0;
    const ay = this.config.gravityY + (Number.isFinite(windAccel[1]) ? windAccel[1] : 0);
    const az = Number.isFinite(windAccel[2]) ? windAccel[2] : 0;
    const damping = this.config.damping;
    const floorY = this.config.floorY;

    // Root node pinned to anchor
    const root = this.nodes[0];
    root.x = this.anchor[0];
    root.y = this.anchor[1];
    root.z = this.anchor[2];
    root.px = root.x;
    root.py = root.y;
    root.pz = root.z;

    // Verlet integration for free nodes
    for (let i = 1; i < this.nodes.length; i++) {
      const n = this.nodes[i];
      const vx = (n.x - n.px) * damping;
      const vy = (n.y - n.py) * damping;
      const vz = (n.z - n.pz) * damping;

      n.px = n.x;
      n.py = n.y;
      n.pz = n.z;

      n.x += vx + ax * dtSq;
      n.y += vy + ay * dtSq;
      n.z += vz + az * dtSq;
    }

    // Distance & floor constraint relaxation
    const restLen = this.config.segmentLength;
    const stiffness = this.config.stiffness;
    const iters = this.config.substepsPerStep;

    for (let iter = 0; iter < iters; iter++) {
      root.x = this.anchor[0];
      root.y = this.anchor[1];
      root.z = this.anchor[2];

      for (let i = 0; i < this.nodes.length - 1; i++) {
        const a = this.nodes[i];
        const b = this.nodes[i + 1];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const dist = Math.hypot(dx, dy, dz);
        if (dist <= 1e-8) {
          b.y -= restLen;
          continue;
        }

        const wSum = a.invMass + b.invMass;
        if (wSum <= 0) continue;

        const diff = ((dist - restLen) / dist) * stiffness;
        const corrX = dx * diff;
        const corrY = dy * diff;
        const corrZ = dz * diff;

        const wa = a.invMass / wSum;
        const wb = b.invMass / wSum;

        a.x += corrX * wa;
        a.y += corrY * wa;
        a.z += corrZ * wa;

        b.x -= corrX * wb;
        b.y -= corrY * wb;
        b.z -= corrZ * wb;
      }

      for (let i = 1; i < this.nodes.length; i++) {
        if (this.nodes[i].y < floorY) {
          this.nodes[i].y = floorY;
        }
      }
    }
  }
}

// ============================================================================
// XPBD SECONDARY PHYSICS CHAIN BANK (SoA ZERO-GC, 120 Hz, N_sub = 4)
// ============================================================================

export const XPBD_FIXED_SUBSTEP_HZ = 120;
export const XPBD_SUBSTEPS_PER_STEP = 4;
export const XPBD_FIXED_DT = 1 / XPBD_FIXED_SUBSTEP_HZ;

export interface XPBDSecondaryChainSpec {
  chainName: string;
  boneIds?: readonly string[];
  radiiMm?: number | readonly number[];
  stiffness?: number;
  damping?: number;
  gravityScale?: number;
}

interface XPBDChainMeta {
  name: string;
  bones: THREE.Bone[];
  parents: (THREE.Object3D | null)[];
  restLocalQuats: THREE.Quaternion[];
  restWorldQuats: THREE.Quaternion[];
  restWorldDirs: THREE.Vector3[];
  nodeOffset: number;
  nodeCount: number; // K bones + 1 virtual tip node
  edgeOffset: number;
  edgeCount: number; // K edges
  damping: number;
  gravityScale: number;
  compliance: number;
}

interface XPBDCapsuleCache {
  boneA: THREE.Bone;
  boneB: THREE.Bone;
  baseRadius: number;
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  effectiveRadius: number;
}

const SECONDARY_CHAIN_PREFIX_RE = /^(CoatTail|Cape|HatBrim|Hair|Ear|Tail)(?:_|$)/i;

function computeChainGroupKey(boneName: string): string | null {
  const m = SECONDARY_CHAIN_PREFIX_RE.exec(boneName);
  if (!m) return null;
  // Strip trailing numeric segment (_01, _02, _1, etc.) so multi-bone chains group together
  return boneName.replace(/(?:_\d+)+$/, '');
}

/**
 * Zero-GC Structure-of-Arrays (SoA) XPBD secondary physics solver (`120 Hz`, `N_sub = 4`).
 * - Caches all bone references & rest orientations once on GLB load (`bindFromSkeleton`).
 * - Appends a virtual tip node per chain so even 1-bone chains orient cleanly.
 * - Resets Lagrange multipliers `lambda_d` at the start of every substep (`N_sub = 4`).
 * - Inflates body/leg capsule radii by `r * max(sx, sy, sz)` for squash-and-stretch safety.
 * - Smoothly filters anchor step velocity across 12 Hz pose holds (`0` cloth popping).
 * - Updates bone transforms sequentially down each chain via `bone.updateMatrixWorld(false)`.
 */
export class XPBDChainBank {
  private chains: XPBDChainMeta[] = [];
  private capsules: XPBDCapsuleCache[] = [];

  // SoA Node Buffers (Zero-GC after bindFromSkeleton)
  private nodeCount = 0;
  private px = new Float32Array(0);
  private py = new Float32Array(0);
  private pz = new Float32Array(0);
  private ox = new Float32Array(0);
  private oy = new Float32Array(0);
  private oz = new Float32Array(0);
  private vx = new Float32Array(0);
  private vy = new Float32Array(0);
  private vz = new Float32Array(0);
  private invMass = new Float32Array(0);
  private nodeRadius = new Float32Array(0);

  // SoA Edge Buffers
  private edgeCount = 0;
  private restLen = new Float32Array(0);
  private lambdaD = new Float32Array(0);
  private edgeCompliance = new Float32Array(0);

  // SoA Per-Chain Smooth Anchor Filter Buffers
  private anchorTargetX = new Float32Array(0);
  private anchorTargetY = new Float32Array(0);
  private anchorTargetZ = new Float32Array(0);
  private anchorFilteredX = new Float32Array(0);
  private anchorFilteredY = new Float32Array(0);
  private anchorFilteredZ = new Float32Array(0);

  private accumulator = 0;
  private totalSubstepsExecuted = 0;
  private lastLambdaResets = 0;

  // Pre-allocated scratch math objects (zero per-frame heap allocations)
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpQuatParent = new THREE.Quaternion();
  private readonly tmpQuatWorld = new THREE.Quaternion();
  private readonly tmpQuatDelta = new THREE.Quaternion();

  public getChainCount(): number {
    return this.chains.length;
  }

  public getNodeCount(): number {
    return this.nodeCount;
  }

  public getEdgeCount(): number {
    return this.edgeCount;
  }

  public getTotalSubstepsExecuted(): number {
    return this.totalSubstepsExecuted;
  }

  public getLastLambdaResets(): number {
    return this.lastLambdaResets;
  }

  public getCapsuleRadii(): number[] {
    return this.capsules.map((c) => c.effectiveRadius);
  }

  public getNodePositions(chainIdx = 0): Vec3Tuple[] {
    const chain = this.chains[chainIdx];
    if (!chain) return [];
    const out: Vec3Tuple[] = [];
    for (let i = 0; i < chain.nodeCount; i++) {
      const idx = chain.nodeOffset + i;
      out.push([this.px[idx], this.py[idx], this.pz[idx]]);
    }
    return out;
  }

  public clear(): void {
    this.chains = [];
    this.capsules = [];
    this.nodeCount = 0;
    this.edgeCount = 0;
    this.accumulator = 0;
    this.totalSubstepsExecuted = 0;
    this.lastLambdaResets = 0;
  }

  /**
   * Caches bone references, builds virtual tip nodes, allocates SoA buffers once on GLB load,
   * and caches body/leg collision capsules.
   */
  public bindFromSkeleton(
    skeleton: THREE.Skeleton | null | undefined,
    specs?: readonly XPBDSecondaryChainSpec[]
  ): number {
    this.clear();
    if (!skeleton || !Array.isArray(skeleton.bones) || skeleton.bones.length === 0) {
      return 0;
    }

    const bones = skeleton.bones;
    const boneByLookup = new Map<string, THREE.Bone>();
    for (const b of bones) {
      boneByLookup.set(b.name, b);
      boneByLookup.set(b.name.toLowerCase(), b);
      boneByLookup.set(`bone_${b.name}`.toLowerCase(), b);
    }

    const resolveBone = (id: string): THREE.Bone | undefined =>
      boneByLookup.get(id) ?? boneByLookup.get(id.toLowerCase());

    const rawGroups: Array<{
      name: string;
      bones: THREE.Bone[];
      stiffness: number;
      damping: number;
      gravityScale: number;
      radiiM: number[];
    }> = [];

    if (specs && specs.length > 0) {
      for (const spec of specs) {
        const matchedBones: THREE.Bone[] = [];
        if (Array.isArray(spec.boneIds)) {
          for (const id of spec.boneIds) {
            const b = resolveBone(id);
            if (b && !matchedBones.includes(b)) {
              matchedBones.push(b);
            }
          }
        }
        if (matchedBones.length === 0) continue;
        const radiiArr = Array.isArray(spec.radiiMm)
          ? spec.radiiMm.map((r) => clamp((Number.isFinite(r) ? r : 18) * 0.001, 0.004, 0.25))
          : [
              clamp(
                (typeof spec.radiiMm === 'number' && Number.isFinite(spec.radiiMm) ? spec.radiiMm : 18) *
                  0.001,
                0.004,
                0.25
              ),
            ];
        rawGroups.push({
          name: spec.chainName || matchedBones[0].name,
          bones: matchedBones,
          stiffness: clamp(spec.stiffness ?? 0.92, 0.05, 1.0),
          damping: clamp(spec.damping ?? 0.96, 0.5, 0.999),
          gravityScale: Number.isFinite(spec.gravityScale) ? (spec.gravityScale as number) : 1.0,
          radiiM: radiiArr,
        });
      }
    } else {
      const autoMap = new Map<string, THREE.Bone[]>();
      for (const b of bones) {
        const key = computeChainGroupKey(b.name);
        if (!key) continue;
        const list = autoMap.get(key) ?? [];
        list.push(b);
        autoMap.set(key, list);
      }
      for (const [key, list] of autoMap.entries()) {
        // Order parent -> child via ancestor depth
        const sorted = [...list].sort((a, b) => {
          const depth = (node: THREE.Object3D | null): number => {
            let d = 0;
            let cur = node;
            while (cur) {
              d++;
              cur = cur.parent;
            }
            return d;
          };
          return depth(a) - depth(b);
        });
        rawGroups.push({
          name: key,
          bones: sorted,
          stiffness: 0.92,
          damping: 0.96,
          gravityScale: 1.0,
          radiiM: [0.018],
        });
      }
    }

    if (rawGroups.length === 0) {
      return 0;
    }

    // Count total SoA nodes & edges (each K-bone chain gets K + 1 nodes with virtual tip)
    let totalNodes = 0;
    let totalEdges = 0;
    for (const grp of rawGroups) {
      totalNodes += grp.bones.length + 1;
      totalEdges += grp.bones.length;
    }

    this.nodeCount = totalNodes;
    this.edgeCount = totalEdges;
    this.px = new Float32Array(totalNodes);
    this.py = new Float32Array(totalNodes);
    this.pz = new Float32Array(totalNodes);
    this.ox = new Float32Array(totalNodes);
    this.oy = new Float32Array(totalNodes);
    this.oz = new Float32Array(totalNodes);
    this.vx = new Float32Array(totalNodes);
    this.vy = new Float32Array(totalNodes);
    this.vz = new Float32Array(totalNodes);
    this.invMass = new Float32Array(totalNodes);
    this.nodeRadius = new Float32Array(totalNodes);

    this.restLen = new Float32Array(totalEdges);
    this.lambdaD = new Float32Array(totalEdges);
    this.edgeCompliance = new Float32Array(totalEdges);

    const chainCount = rawGroups.length;
    this.anchorTargetX = new Float32Array(chainCount);
    this.anchorTargetY = new Float32Array(chainCount);
    this.anchorTargetZ = new Float32Array(chainCount);
    this.anchorFilteredX = new Float32Array(chainCount);
    this.anchorFilteredY = new Float32Array(chainCount);
    this.anchorFilteredZ = new Float32Array(chainCount);

    let nCursor = 0;
    let eCursor = 0;

    for (let c = 0; c < rawGroups.length; c++) {
      const grp = rawGroups[c];
      const k = grp.bones.length;
      const nCount = k + 1;
      const eCount = k;

      const parents: (THREE.Object3D | null)[] = [];
      const restLocalQuats: THREE.Quaternion[] = [];
      const restWorldQuats: THREE.Quaternion[] = [];
      const restWorldDirs: THREE.Vector3[] = [];

      // Compliance inversely mapped from stiffness (stiffness 1 -> ~1e-6, stiffness 0.1 -> ~1e-2)
      const compliance = Math.max(1e-7, (1.0 - grp.stiffness) * 0.01);

      for (let i = 0; i < k; i++) {
        const bone = grp.bones[i];
        parents.push(bone.parent);
        restLocalQuats.push(bone.quaternion.clone());
        const wq = new THREE.Quaternion();
        bone.getWorldQuaternion(wq);
        restWorldQuats.push(wq);
        bone.getWorldPosition(this.tmpVecA);
        const nIdx = nCursor + i;
        this.px[nIdx] = this.tmpVecA.x;
        this.py[nIdx] = this.tmpVecA.y;
        this.pz[nIdx] = this.tmpVecA.z;
        this.ox[nIdx] = this.tmpVecA.x;
        this.oy[nIdx] = this.tmpVecA.y;
        this.oz[nIdx] = this.tmpVecA.z;
        this.invMass[nIdx] = i === 0 ? 0.0 : 1.0;
        this.nodeRadius[nIdx] = grp.radiiM[Math.min(i, grp.radiiM.length - 1)] ?? 0.018;
      }

      // Compute segment lengths & append virtual tip node (nCursor + k)
      for (let i = 0; i < k; i++) {
        const idxA = nCursor + i;
        if (i < k - 1) {
          const idxB = nCursor + i + 1;
          this.tmpDir.set(
            this.px[idxB] - this.px[idxA],
            this.py[idxB] - this.py[idxA],
            this.pz[idxB] - this.pz[idxA]
          );
        } else {
          // Virtual tip direction: extend along previous segment or bone local -Y
          if (k >= 2) {
            const prevIdx = nCursor + k - 2;
            this.tmpDir.set(
              this.px[idxA] - this.px[prevIdx],
              this.py[idxA] - this.py[prevIdx],
              this.pz[idxA] - this.pz[prevIdx]
            );
          } else {
            this.tmpDir.set(0, -0.14, -0.02);
            grp.bones[0].getWorldQuaternion(this.tmpQuatWorld);
            this.tmpDir.applyQuaternion(this.tmpQuatWorld);
          }
        }
        let segLen = this.tmpDir.length();
        if (!Number.isFinite(segLen) || segLen < 0.02) {
          segLen = 0.12;
          this.tmpDir.set(0, -segLen, 0);
        }
        const unitDir = this.tmpDir.clone().divideScalar(segLen);
        restWorldDirs.push(unitDir);

        const eIdx = eCursor + i;
        this.restLen[eIdx] = segLen;
        this.edgeCompliance[eIdx] = compliance;

        if (i === k - 1) {
          const tipIdx = nCursor + k;
          const tipX = this.px[idxA] + unitDir.x * segLen;
          const tipY = this.py[idxA] + unitDir.y * segLen;
          const tipZ = this.pz[idxA] + unitDir.z * segLen;
          this.px[tipIdx] = tipX;
          this.py[tipIdx] = tipY;
          this.pz[tipIdx] = tipZ;
          this.ox[tipIdx] = tipX;
          this.oy[tipIdx] = tipY;
          this.oz[tipIdx] = tipZ;
          this.invMass[tipIdx] = 1.0;
          this.nodeRadius[tipIdx] = this.nodeRadius[idxA];
        }
      }

      this.anchorTargetX[c] = this.px[nCursor];
      this.anchorTargetY[c] = this.py[nCursor];
      this.anchorTargetZ[c] = this.pz[nCursor];
      this.anchorFilteredX[c] = this.px[nCursor];
      this.anchorFilteredY[c] = this.py[nCursor];
      this.anchorFilteredZ[c] = this.pz[nCursor];

      this.chains.push({
        name: grp.name,
        bones: grp.bones,
        parents,
        restLocalQuats,
        restWorldQuats,
        restWorldDirs,
        nodeOffset: nCursor,
        nodeCount: nCount,
        edgeOffset: eCursor,
        edgeCount: eCount,
        damping: grp.damping,
        gravityScale: grp.gravityScale,
        compliance,
      });

      nCursor += nCount;
      eCursor += eCount;
    }

    // Cache body & leg collision capsules
    const capsulePairs: Array<[string, string, number]> = [
      ['Root', 'Chest', 0.14],
      ['Spine', 'Chest', 0.14],
      ['Thigh_L', 'Shin_L', 0.068],
      ['Shin_L', 'Foot_L', 0.052],
      ['Thigh_R', 'Shin_R', 0.068],
      ['Shin_R', 'Foot_R', 0.052],
    ];
    for (const [aName, bName, radius] of capsulePairs) {
      const boneA = resolveBone(aName);
      const boneB = resolveBone(bName);
      if (boneA && boneB) {
        this.capsules.push({
          boneA,
          boneB,
          baseRadius: radius,
          ax: 0,
          ay: 0,
          az: 0,
          bx: 0,
          by: 0,
          bz: 0,
          effectiveRadius: radius,
        });
      }
    }

    return this.chains.length;
  }

  public resetToRest(): void {
    for (let c = 0; c < this.chains.length; c++) {
      const chain = this.chains[c];
      for (let i = 0; i < chain.bones.length; i++) {
        chain.bones[i].quaternion.copy(chain.restLocalQuats[i]);
        chain.bones[i].updateMatrixWorld(false);
        chain.bones[i].getWorldPosition(this.tmpVecA);
        const idx = chain.nodeOffset + i;
        this.px[idx] = this.tmpVecA.x;
        this.py[idx] = this.tmpVecA.y;
        this.pz[idx] = this.tmpVecA.z;
        this.ox[idx] = this.tmpVecA.x;
        this.oy[idx] = this.tmpVecA.y;
        this.oz[idx] = this.tmpVecA.z;
        this.vx[idx] = 0;
        this.vy[idx] = 0;
        this.vz[idx] = 0;
      }
      const lastBoneIdx = chain.nodeOffset + chain.bones.length - 1;
      const tipIdx = chain.nodeOffset + chain.bones.length;
      const lastLen = this.restLen[chain.edgeOffset + chain.edgeCount - 1] ?? 0.12;
      const dir = chain.restWorldDirs[chain.restWorldDirs.length - 1];
      this.px[tipIdx] = this.px[lastBoneIdx] + (dir ? dir.x * lastLen : 0);
      this.py[tipIdx] = this.py[lastBoneIdx] + (dir ? dir.y * lastLen : -lastLen);
      this.pz[tipIdx] = this.pz[lastBoneIdx] + (dir ? dir.z * lastLen : 0);
      this.ox[tipIdx] = this.px[tipIdx];
      this.oy[tipIdx] = this.py[tipIdx];
      this.oz[tipIdx] = this.pz[tipIdx];
      this.vx[tipIdx] = 0;
      this.vy[tipIdx] = 0;
      this.vz[tipIdx] = 0;

      this.anchorTargetX[c] = this.px[chain.nodeOffset];
      this.anchorTargetY[c] = this.py[chain.nodeOffset];
      this.anchorTargetZ[c] = this.pz[chain.nodeOffset];
      this.anchorFilteredX[c] = this.px[chain.nodeOffset];
      this.anchorFilteredY[c] = this.py[chain.nodeOffset];
      this.anchorFilteredZ[c] = this.pz[chain.nodeOffset];
    }
    this.accumulator = 0;
  }

  /**
   * Advances XPBD chains at 120 Hz with `N_sub = 4` substeps per tick (`0` GC allocations).
   */
  public step(
    dtSec: number,
    squashScale: Vec3Tuple = [1, 1, 1],
    windAccel: Vec3Tuple = [0, 0, 0],
    floorY = 0.0
  ): number {
    if (this.chains.length === 0 || !Number.isFinite(dtSec) || dtSec <= 0) {
      return 0;
    }

    // Update target anchors and inflated body/leg collision capsules from current skeleton state
    const sx = Number.isFinite(squashScale[0]) ? Math.abs(squashScale[0]) : 1;
    const sy = Number.isFinite(squashScale[1]) ? Math.abs(squashScale[1]) : 1;
    const sz = Number.isFinite(squashScale[2]) ? Math.abs(squashScale[2]) : 1;
    const maxScale = Math.max(1.0, sx, sy, sz);

    for (let c = 0; c < this.chains.length; c++) {
      const rootBone = this.chains[c].bones[0];
      rootBone.getWorldPosition(this.tmpVecA);
      this.anchorTargetX[c] = this.tmpVecA.x;
      this.anchorTargetY[c] = this.tmpVecA.y;
      this.anchorTargetZ[c] = this.tmpVecA.z;
    }

    for (let k = 0; k < this.capsules.length; k++) {
      const cap = this.capsules[k];
      cap.boneA.getWorldPosition(this.tmpVecA);
      cap.boneB.getWorldPosition(this.tmpVecB);
      cap.ax = this.tmpVecA.x;
      cap.ay = this.tmpVecA.y;
      cap.az = this.tmpVecA.z;
      cap.bx = this.tmpVecB.x;
      cap.by = this.tmpVecB.y;
      cap.bz = this.tmpVecB.z;
      cap.effectiveRadius = cap.baseRadius * maxScale;
    }

    const clampedDt = Math.min(dtSec, VERLET_MAX_ACCUM_DT);
    this.accumulator = Math.min(this.accumulator + clampedDt, VERLET_MAX_ACCUM_DT);

    const wx = Number.isFinite(windAccel[0]) ? windAccel[0] : 0;
    const wy = Number.isFinite(windAccel[1]) ? windAccel[1] : 0;
    const wz = Number.isFinite(windAccel[2]) ? windAccel[2] : 0;
    const safeFloorY = Number.isFinite(floorY) ? floorY : 0.0;

    let ticks = 0;
    const epsilon = 1e-12;
    const dtSub = XPBD_FIXED_DT / XPBD_SUBSTEPS_PER_STEP;
    const dtSubSq = dtSub * dtSub;
    const anchorFilterAlpha = 1.0 - Math.exp(-32.0 * dtSub);
    const maxAnchorStep = 2.8 * dtSub;

    while (this.accumulator + epsilon >= XPBD_FIXED_DT && ticks < VERLET_MAX_SUBSTEPS_PER_CALL) {
      this.accumulator = Math.max(0, this.accumulator - XPBD_FIXED_DT);

      for (let sub = 0; sub < XPBD_SUBSTEPS_PER_STEP; sub++) {
        // 1. Reset Lagrange multipliers lambda_d each substep
        this.lambdaD.fill(0);
        this.lastLambdaResets++;

        for (let c = 0; c < this.chains.length; c++) {
          const chain = this.chains[c];
          const rootIdx = chain.nodeOffset;

          // 2. Smooth anchor step velocity filter across 12 Hz holds (prevents cloth popping)
          const dxA = (this.anchorTargetX[c] - this.anchorFilteredX[c]) * anchorFilterAlpha;
          const dyA = (this.anchorTargetY[c] - this.anchorFilteredY[c]) * anchorFilterAlpha;
          const dzA = (this.anchorTargetZ[c] - this.anchorFilteredZ[c]) * anchorFilterAlpha;
          const dLenA = Math.hypot(dxA, dyA, dzA);
          if (dLenA > maxAnchorStep && dLenA > 1e-8) {
            const s = maxAnchorStep / dLenA;
            this.anchorFilteredX[c] += dxA * s;
            this.anchorFilteredY[c] += dyA * s;
            this.anchorFilteredZ[c] += dzA * s;
          } else {
            this.anchorFilteredX[c] += dxA;
            this.anchorFilteredY[c] += dyA;
            this.anchorFilteredZ[c] += dzA;
          }

          this.ox[rootIdx] = this.px[rootIdx];
          this.oy[rootIdx] = this.py[rootIdx];
          this.oz[rootIdx] = this.pz[rootIdx];
          this.px[rootIdx] = this.anchorFilteredX[c];
          this.py[rootIdx] = this.anchorFilteredY[c];
          this.pz[rootIdx] = this.anchorFilteredZ[c];

          const gy = -9.81 * chain.gravityScale + wy;

          // 3. Explicit prediction for free nodes
          for (let i = 1; i < chain.nodeCount; i++) {
            const idx = chain.nodeOffset + i;
            this.ox[idx] = this.px[idx];
            this.oy[idx] = this.py[idx];
            this.oz[idx] = this.pz[idx];

            const im = this.invMass[idx];
            this.vx[idx] = this.vx[idx] * chain.damping + wx * im * dtSub;
            this.vy[idx] = this.vy[idx] * chain.damping + gy * im * dtSub;
            this.vz[idx] = this.vz[idx] * chain.damping + wz * im * dtSub;

            this.px[idx] += this.vx[idx] * dtSub;
            this.py[idx] += this.vy[idx] * dtSub;
            this.pz[idx] += this.vz[idx] * dtSub;
          }

          // 4. XPBD distance constraints (zero-GC SoA)
          for (let e = 0; e < chain.edgeCount; e++) {
            const edgeIdx = chain.edgeOffset + e;
            const idxA = chain.nodeOffset + e;
            const idxB = idxA + 1;
            const wA = this.invMass[idxA];
            const wB = this.invMass[idxB];
            const wSum = wA + wB;
            if (wSum <= 0) continue;

            const dx = this.px[idxB] - this.px[idxA];
            const dy = this.py[idxB] - this.py[idxA];
            const dz = this.pz[idxB] - this.pz[idxA];
            const dist = Math.hypot(dx, dy, dz);
            const rest = this.restLen[edgeIdx];
            if (dist <= 1e-8) {
              this.py[idxB] -= rest;
              continue;
            }

            const C = dist - rest;
            const alphaTilde = this.edgeCompliance[edgeIdx] / dtSubSq;
            const dLambda = (-C - alphaTilde * this.lambdaD[edgeIdx]) / (wSum + alphaTilde);
            this.lambdaD[edgeIdx] += dLambda;

            const corr = dLambda / dist;
            if (wA > 0) {
              this.px[idxA] -= dx * corr * wA;
              this.py[idxA] -= dy * corr * wA;
              this.pz[idxA] -= dz * corr * wA;
            }
            if (wB > 0) {
              this.px[idxB] += dx * corr * wB;
              this.py[idxB] += dy * corr * wB;
              this.pz[idxB] += dz * corr * wB;
            }
          }

          // 5. Floor + inflated torso/leg capsule collision resolution
          for (let i = 1; i < chain.nodeCount; i++) {
            const idx = chain.nodeOffset + i;
            const rNode = this.nodeRadius[idx];
            if (this.py[idx] < safeFloorY + rNode) {
              this.py[idx] = safeFloorY + rNode;
            }

            for (let k = 0; k < this.capsules.length; k++) {
              const cap = this.capsules[k];
              const minSep = cap.effectiveRadius + rNode;
              const abx = cap.bx - cap.ax;
              const aby = cap.by - cap.ay;
              const abz = cap.bz - cap.az;
              const abLenSq = abx * abx + aby * aby + abz * abz;
              const tProj =
                abLenSq > 1e-8
                  ? clamp(
                      ((this.px[idx] - cap.ax) * abx +
                        (this.py[idx] - cap.ay) * aby +
                        (this.pz[idx] - cap.az) * abz) /
                        abLenSq,
                      0,
                      1
                    )
                  : 0;
              const cx = cap.ax + abx * tProj;
              const cy = cap.ay + aby * tProj;
              const cz = cap.az + abz * tProj;
              const rx = this.px[idx] - cx;
              const ry = this.py[idx] - cy;
              const rz = this.pz[idx] - cz;
              const rDist = Math.hypot(rx, ry, rz);
              if (rDist < minSep) {
                if (rDist > 1e-6) {
                  const push = (minSep - rDist) / rDist;
                  this.px[idx] += rx * push;
                  this.py[idx] += ry * push;
                  this.pz[idx] += rz * push;
                } else {
                  this.pz[idx] += minSep;
                }
              }
            }
          }

          // 6. Velocity update from constrained position delta
          for (let i = 1; i < chain.nodeCount; i++) {
            const idx = chain.nodeOffset + i;
            this.vx[idx] = (this.px[idx] - this.ox[idx]) / dtSub;
            this.vy[idx] = (this.py[idx] - this.oy[idx]) / dtSub;
            this.vz[idx] = (this.pz[idx] - this.oz[idx]) / dtSub;
          }
        }
      }

      ticks++;
      this.totalSubstepsExecuted++;
    }

    // Write back simulated orientations sequentially down each chain (`bone.updateMatrixWorld(false)`)
    if (ticks > 0) {
      for (let c = 0; c < this.chains.length; c++) {
        const chain = this.chains[c];
        for (let i = 0; i < chain.bones.length; i++) {
          const bone = chain.bones[i];
          const idxA = chain.nodeOffset + i;
          const idxB = idxA + 1;
          this.tmpDir.set(
            this.px[idxB] - this.px[idxA],
            this.py[idxB] - this.py[idxA],
            this.pz[idxB] - this.pz[idxA]
          );
          const dLen = this.tmpDir.length();
          if (dLen > 1e-6) {
            this.tmpDir.divideScalar(dLen);
            this.tmpQuatDelta.setFromUnitVectors(chain.restWorldDirs[i], this.tmpDir);
            this.tmpQuatWorld.copy(this.tmpQuatDelta).multiply(chain.restWorldQuats[i]);
            const parent = chain.parents[i];
            if (parent) {
              parent.getWorldQuaternion(this.tmpQuatParent);
              bone.quaternion
                .copy(this.tmpQuatParent.invert().multiply(this.tmpQuatWorld))
                .normalize();
            } else {
              bone.quaternion.copy(this.tmpQuatWorld).normalize();
            }
          }
          bone.updateMatrixWorld(false);
        }
      }
    }

    return ticks;
  }
}

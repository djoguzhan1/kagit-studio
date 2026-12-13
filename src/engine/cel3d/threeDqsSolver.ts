/**
 * Dual-Quaternion Skinning (DQS), 3D Analytic Two-Bone IK, Ground Foot-Lock,
 * Volume-Preserving Squash & Stretch, and 120 Hz Verlet Ribbon Secondary Physics.
 *
 * Phase 4 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/`).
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
`.trim();

/**
 * Shared GLSL ES 3.00 Dual-Quaternion Skinning transform functions:
 * - Supports both <= 64 uniform array path and > 64 RGBA32F `DataTexture` fallback.
 * - Applies pre-DQS anisotropic Squash & Stretch (`uSquashScale`).
 * - Enforces antipodal sign protection (`dot(q_i, q_0) < 0.0`).
 * - Normalizes blended real/dual pair and projects orthogonality (`qd -= q0 * dot(q0, qd)`).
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

  vec4 q_0 = vec4(0.0, 0.0, 0.0, 1.0);
  if (w.x > 0.0) {
    q_0 = q0r;
  } else if (w.y > 0.0) {
    q_0 = q1r;
  } else if (w.z > 0.0) {
    q_0 = q2r;
  } else if (w.w > 0.0) {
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

void applyDqsSquashAndSkin(inout vec3 localPos, inout vec3 localNorm) {
  localPos *= uSquashScale;
  vec3 invSquashNorm = localNorm / max(uSquashScale, vec3(1e-4));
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
}

void applyDqsSquashAndSkinWithSmoothNormal(
  inout vec3 localPos,
  inout vec3 localNorm,
  inout vec3 smoothNorm
) {
  localPos *= uSquashScale;
  vec3 safeSquash = max(uSquashScale, vec3(1e-4));

  vec3 scaledNorm = localNorm / safeSquash;
  float nLen = length(scaledNorm);
  localNorm = nLen > 1e-6 ? scaledNorm / nLen : vec3(0.0, 1.0, 0.0);

  vec3 scaledSmooth = smoothNorm / safeSquash;
  float sLen = length(scaledSmooth);
  smoothNorm = sLen > 1e-6 ? scaledSmooth / sLen : localNorm;

  vec4 q0;
  vec4 qd;
  bool valid;
  computeBlendedDualQuat(q0, qd, valid);
  if (valid) {
    localPos = dqsTransformPoint(localPos, q0, qd);
    localNorm = dqsTransformNormal(localNorm, q0);
    smoothNorm = dqsTransformNormal(smoothNorm, q0);
  }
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
  outTrans?: Float32Array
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
  const rgba32fTexels = new Float32Array(texHeight * 8);

  if (boneCount === 0) {
    rgba32fTexels[3] = 1; // identity real w at (0, 0)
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
 * Blends dual quaternions with optional antipodal hemisphere alignment (`dot(q_i, q_ref) < 0`),
 * mirroring the GLSL vertex shader 1:1.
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
  for (let i = 0; i < count; i++) {
    const w = weights[i];
    if (Number.isFinite(w) && w > 0) {
      refIndex = i;
      break;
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
 */
export function skinVertexDqsCpu(
  position: Vec3Tuple,
  normal: Vec3Tuple,
  joints: [number, number, number, number],
  weights: [number, number, number, number],
  boneDqs: readonly DualQuaternionPair[],
  squashScale: Vec3Tuple = [1, 1, 1]
): { position: Vec3Tuple; normal: Vec3Tuple } {
  const localPos: Vec3Tuple = [
    position[0] * squashScale[0],
    position[1] * squashScale[1],
    position[2] * squashScale[2],
  ];

  const invSx = 1 / Math.max(squashScale[0], 1e-4);
  const invSy = 1 / Math.max(squashScale[1], 1e-4);
  const invSz = 1 / Math.max(squashScale[2], 1e-4);
  const snx = normal[0] * invSx;
  const sny = normal[1] * invSy;
  const snz = normal[2] * invSz;
  const sLen = Math.hypot(snx, sny, snz);
  const localNorm: Vec3Tuple = sLen > 1e-6 ? [snx / sLen, sny / sLen, snz / sLen] : [0, 1, 0];

  if (boneDqs.length === 0) {
    return { position: localPos, normal: localNorm };
  }

  const maxIdx = boneDqs.length - 1;
  const clampIdx = (idx: number) => Math.max(0, Math.min(maxIdx, Math.round(idx)));
  const dqs: DualQuaternionPair[] = [
    boneDqs[clampIdx(joints[0])] ?? IDENTITY_DUAL_QUAT,
    boneDqs[clampIdx(joints[1])] ?? IDENTITY_DUAL_QUAT,
    boneDqs[clampIdx(joints[2])] ?? IDENTITY_DUAL_QUAT,
    boneDqs[clampIdx(joints[3])] ?? IDENTITY_DUAL_QUAT,
  ];

  const { blended } = blendDualQuatsAntipodal(dqs, weights, true);
  return {
    position: transformPointByDualQuat(localPos, blended),
    normal: transformNormalByDualQuat(localNorm, blended),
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

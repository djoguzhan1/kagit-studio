/**
 * Pure Mathematical Invariant Validators & Client Port Interface for 3D Rig Pipeline.
 *
 * Part of Phase 1 (Strangler Fig 3D Rig Migration).
 * Contains:
 * 1. Zero-Template metadata validator
 * 2. Bone weight normalization validator (sum = 1.0 +/- 1e-6, max 4 per vertex, non-negative)
 * 3. Dual-Quaternion Skinning validator (unit real quaternion, dot(q0, qd) == 0)
 * 4. Cleft separation validator (>= 3.0 mm)
 * 5. Monthly budget circuit breaker validator (warn at 2080 TL, hard stop at 2601 TL)
 * 6. Character3DRuntimePort interface (pure Three.js decoupled port)
 */

import {
  BUCCAL_POCKET_MIN_DEPTH_MM,
  type CelBodyUniforms,
  type InvertedHullUniforms,
  type ModelMeta3D,
} from '../../types/rig3d';

export { BUCCAL_POCKET_MIN_DEPTH_MM };

export const RIG_GPU_BUDGET_WARN_TL = 2080;
export const RIG_GPU_BUDGET_CAP_TL = 2601;

export interface ValidationResult {
  valid: boolean;
  reason?: string;
}

export interface WeightsValidationResult extends ValidationResult {
  sum?: number;
}

export interface BudgetValidationResult {
  allowed: boolean;
  warning: boolean;
  currentSpendTl: number;
  remainingTl: number;
  reason?: string;
}

/**
 * Validates 3D model metadata against Disney / @hat_rigs zero-template invariants.
 */
export function validateZeroTemplateMeta(meta: ModelMeta3D): ValidationResult {
  if (!meta || typeof meta !== 'object') {
    return { valid: false, reason: 'Invalid or null metadata object' };
  }

  if (meta.zeroTemplate === false) {
    return {
      valid: false,
      reason: 'Zero-template violation: model was not generated dynamically without a base mesh',
    };
  }

  if (!meta.meshStats || typeof meta.meshStats !== 'object') {
    return { valid: false, reason: 'Missing meshStats in model metadata' };
  }

  if (meta.meshStats.isWatertight !== true) {
    return { valid: false, reason: 'Mesh is not watertight (manifold boundary invariant failed)' };
  }

  if (typeof meta.meshStats.deformZoneQuadPercent !== 'number' || meta.meshStats.deformZoneQuadPercent < 99.0) {
    return {
      valid: false,
      reason: `Deformation zone quad percentage (${meta.meshStats.deformZoneQuadPercent}%) below 99.0% invariant threshold`,
    };
  }

  if (meta.skeleton?.has10Fingers === true) {
    if (typeof meta.meshStats.cleftSeparationMm !== 'number' || meta.meshStats.cleftSeparationMm < 3.0) {
      return {
        valid: false,
        reason: `Finger cleft separation (${meta.meshStats.cleftSeparationMm} mm) below required 3.0 mm minimum`,
      };
    }
  }

  if (
    meta.meshStats.hasBuccalPocket === true &&
    typeof meta.meshStats.buccalPocketDepthMm === 'number'
  ) {
    if (
      !Number.isFinite(meta.meshStats.buccalPocketDepthMm) ||
      meta.meshStats.buccalPocketDepthMm < BUCCAL_POCKET_MIN_DEPTH_MM
    ) {
      return {
        valid: false,
        reason: `Buccal pocket depth (${meta.meshStats.buccalPocketDepthMm} mm) below required ${BUCCAL_POCKET_MIN_DEPTH_MM} mm minimum`,
      };
    }
  }

  if (Array.isArray(meta.partPins) && meta.partPins.length > 32) {
    return {
      valid: false,
      reason: `Part pins count (${meta.partPins.length}) exceeds maximum of 32`,
    };
  }

  if (!meta.skinning || typeof meta.skinning !== 'object') {
    return { valid: false, reason: 'Missing skinning config in model metadata' };
  }

  if (meta.skinning.method !== 'DualQuaternionSkinning') {
    return {
      valid: false,
      reason: `Invalid skinning method: ${meta.skinning.method}. Expected DualQuaternionSkinning to prevent volume collapse`,
    };
  }

  if (meta.skinning.weightsNormalized !== true) {
    return { valid: false, reason: 'Skinning weights are not flagged as normalized' };
  }

  return { valid: true };
}

/**
 * Validates that vertex bone influence weights are non-negative, multiple of 4,
 * and sum to 1.0 within tolerance.
 */
export function validateBoneWeightsNormalized(
  weights: number[] | Float32Array,
  tolerance = 1e-6
): WeightsValidationResult {
  if (!weights || typeof (weights as any).length !== 'number') {
    return { valid: false, reason: 'Weights array is null or undefined' };
  }

  const len = weights.length;
  if (len === 0) {
    return { valid: false, reason: 'Weights array cannot be empty' };
  }

  if (len % 4 !== 0) {
    return {
      valid: false,
      reason: `Weights array length (${len}) must be a multiple of 4 (maximum 4 bone influences per vertex)`,
    };
  }

  let lastSum = 1.0;
  const vertexCount = len / 4;

  for (let v = 0; v < vertexCount; v++) {
    const offset = v * 4;
    let sum = 0;

    for (let i = 0; i < 4; i++) {
      const w = weights[offset + i];
      if (typeof w !== 'number' || !Number.isFinite(w)) {
        return { valid: false, reason: `Non-finite weight detected at index ${offset + i}: ${w}` };
      }
      if (w < -tolerance) {
        return { valid: false, reason: `Negative bone weight detected at index ${offset + i}: ${w}` };
      }
      sum += w;
    }

    if (Math.abs(sum - 1.0) > tolerance) {
      return {
        valid: false,
        reason: `Vertex ${v} bone weights sum to ${sum}, exceeding tolerance (${tolerance}) from 1.0`,
        sum,
      };
    }
    lastSum = sum;
  }

  return { valid: true, sum: lastSum };
}

/**
 * Validates Dual-Quaternion Skinning (DQS) representation:
 * 1. Unit real quaternion: ||q0|| = 1.0 +/- tolerance
 * 2. Orthogonality condition: q0 . qd = 0.0 +/- tolerance
 */
export function validateDqsDualQuat(
  realQuat: [number, number, number, number] | number[] | Float32Array,
  dualQuat: [number, number, number, number] | number[] | Float32Array,
  tolerance = 1e-4
): ValidationResult {
  if (!Array.isArray(realQuat) && !(realQuat instanceof Float32Array)) {
    return { valid: false, reason: 'Real quaternion must be a 4-element array' };
  }
  if (!Array.isArray(dualQuat) && !(dualQuat instanceof Float32Array)) {
    return { valid: false, reason: 'Dual quaternion must be a 4-element array' };
  }
  if (realQuat.length !== 4 || dualQuat.length !== 4) {
    return { valid: false, reason: 'Both real and dual quaternions must have length 4' };
  }

  for (let i = 0; i < 4; i++) {
    if (!Number.isFinite(realQuat[i]) || !Number.isFinite(dualQuat[i])) {
      return { valid: false, reason: `Quaternion elements must be finite numbers at index ${i}` };
    }
  }

  const normSq =
    realQuat[0] * realQuat[0] +
    realQuat[1] * realQuat[1] +
    realQuat[2] * realQuat[2] +
    realQuat[3] * realQuat[3];

  if (normSq <= 0) {
    return { valid: false, reason: 'Real quaternion is a zero vector' };
  }

  const norm = Math.sqrt(normSq);
  if (Math.abs(norm - 1.0) > tolerance) {
    return {
      valid: false,
      reason: `Real quaternion is not unit norm (|${norm} - 1.0| = ${Math.abs(norm - 1.0)} > ${tolerance})`,
    };
  }

  const dot =
    realQuat[0] * dualQuat[0] +
    realQuat[1] * dualQuat[1] +
    realQuat[2] * dualQuat[2] +
    realQuat[3] * dualQuat[3];

  if (Math.abs(dot) > tolerance) {
    return {
      valid: false,
      reason: `Dual quaternion orthogonality condition violated: dot product is ${dot} (tolerance ${tolerance})`,
    };
  }

  return { valid: true };
}

/**
 * Validates inter-digital finger cleft separation in millimeters.
 * Prevents mitten-hand and sticky-finger topological bridge defects (min 3.0 mm).
 */
export function validateCleftSeparationMm(cleftMm: number, minMm = 3.0): ValidationResult {
  if (typeof cleftMm !== 'number' || !Number.isFinite(cleftMm)) {
    return { valid: false, reason: 'Cleft separation must be a finite number' };
  }

  if (cleftMm <= 0) {
    return { valid: false, reason: 'Cleft separation must be a positive number' };
  }

  if (cleftMm < minMm) {
    return {
      valid: false,
      reason: `Cleft separation ${cleftMm} mm is below required ${minMm} mm minimum (mitten hand / sticky fingers risk)`,
    };
  }

  return { valid: true };
}

/**
 * Validates budget circuit breaker for serverless GPU jobs.
 * Warn at warnTl (default: 2080 TL, 80%), hard-stop at capTl (default: 2601 TL, 100%).
 */
export function validateBudgetCircuitBreaker(
  currentSpendTl: number,
  nextJobCostTl = 0.35,
  capTl = RIG_GPU_BUDGET_CAP_TL,
  warnTl = RIG_GPU_BUDGET_WARN_TL
): BudgetValidationResult {
  const spent = Number.isFinite(currentSpendTl) ? Math.max(0, currentSpendTl) : 0;
  const cost = Number.isFinite(nextJobCostTl) ? Math.max(0, nextJobCostTl) : 0.35;
  const projected = spent + cost;
  const remainingTl = Math.max(0, capTl - spent);
  const warning = spent >= warnTl;

  if (projected > capTl) {
    return {
      allowed: false,
      warning: true,
      currentSpendTl: spent,
      remainingTl,
      reason: `GPU monthly budget cap reached (${capTl} TL)`,
    };
  }

  if (warning) {
    return {
      allowed: true,
      warning: true,
      currentSpendTl: spent,
      remainingTl,
      reason: `GPU monthly budget warning threshold reached (${warnTl} TL)`,
    };
  }

  return {
    allowed: true,
    warning: false,
    currentSpendTl: spent,
    remainingTl,
  };
}

/**
 * Pure client runtime port interface decoupled from Three.js implementation.
 * To be implemented by ThreeCharacter3DRuntime in Phase 4.
 */
export interface Character3DRuntimePort {
  /** Mount runtime canvas onto container element */
  mount(container: HTMLElement): Promise<void>;
  /** Unmount from container and clean up runtime instances */
  unmount(): void;
  /** Load GLB model asset and optional metadata */
  loadGlb(url: string, meta?: ModelMeta3D): Promise<{ success: boolean; error?: string }>;
  /** Play or stop skeletal animation clip */
  setAnimation(clipName: string, loop?: boolean): void;
  /** Set blendshape / morph target influence weight (0..1) */
  setMorphTargetWeight(name: string, weight: number): void;
  /** Update cel shading ramp parameters */
  setCelShadingUniforms(uniforms: Partial<CelBodyUniforms>): void;
  /** Update inverted hull outline parameters */
  setInvertedHullUniforms(uniforms: Partial<InvertedHullUniforms>): void;
  /** Update camera orbit spherical coordinates */
  setCameraOrbit(yawDeg: number, pitchDeg: number, distance: number): void;
  /** Resize viewport dimensions */
  resize(width: number, height: number): void;
  /** Trigger a single render frame */
  renderFrame(): void;
  /** Estimate peak client VRAM consumption in MB */
  getVramEstimateMb(): number;
  /** Fully dispose GPU buffers and memory */
  dispose(): void;
}

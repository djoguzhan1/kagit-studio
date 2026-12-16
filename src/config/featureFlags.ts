/**
 * Feature Flags & Budget Circuit Breaker Configuration for Kagit Studio.
 * 
 * Phase 6 Production Release: 3D Rig Engine is the sole canonical default (USE_3D_RIG: true).
 * Monthly serverless GPU cap (2601 TL) and total platform cap (3000 TL) remain strictly enforced.
 */

export interface FeatureFlags {
  /** Determines if the 3D rig engine is enabled (Phase 6 production default: true) */
  USE_3D_RIG: boolean;
  /** Monthly serverless GPU hard cap in TL (Mode A Pure Serverless: 2601 TL @ 51.20 TL/USD) */
  GPU_MONTHLY_CAP_TL: number;
  /** Monthly serverless GPU early warning threshold in TL (80% = 2080 TL) */
  GPU_WARN_TL: number;
  /** Total monthly platform infrastructure budget cap in TL */
  TOTAL_MONTHLY_CAP_TL: number;
  /** Default synthesis tier ('fast_draft' | 'hero_3d') */
  DEFAULT_SYNTHESIS_TIER: 'fast_draft' | 'hero_3d';
  /** Whether GPU job dispatch is permitted */
  ALLOW_GPU_DISPATCH: boolean;
  /** Debug & visualization mode for 3D rig pipeline */
  DEBUG_3D_RIG: boolean;
}

export const DEFAULT_FEATURE_FLAGS: Readonly<FeatureFlags> = Object.freeze({
  USE_3D_RIG: true,
  GPU_MONTHLY_CAP_TL: 2601,
  GPU_WARN_TL: 2080,
  TOTAL_MONTHLY_CAP_TL: 3000,
  DEFAULT_SYNTHESIS_TIER: 'fast_draft',
  ALLOW_GPU_DISPATCH: true,
  DEBUG_3D_RIG: false,
});

let activeFeatureFlags: FeatureFlags = { ...DEFAULT_FEATURE_FLAGS };

/**
 * FEATURE_FLAGS proxy provides direct object property access (e.g. FEATURE_FLAGS.USE_3D_RIG)
 * while reflecting active overrides during runtime or testing.
 */
export const FEATURE_FLAGS: Readonly<FeatureFlags> = new Proxy({} as FeatureFlags, {
  get(_target, prop: string | symbol) {
    if (typeof prop === 'string' && prop in activeFeatureFlags) {
      return activeFeatureFlags[prop as keyof FeatureFlags];
    }
    return (DEFAULT_FEATURE_FLAGS as any)[prop];
  },
  has(_target, prop: string | symbol) {
    return prop in activeFeatureFlags || prop in DEFAULT_FEATURE_FLAGS;
  },
  ownKeys(_target) {
    return Reflect.ownKeys(activeFeatureFlags);
  },
  getOwnPropertyDescriptor(_target, prop) {
    return {
      configurable: true,
      enumerable: true,
      value: (activeFeatureFlags as any)[prop],
      writable: false,
    };
  },
});

/**
 * Returns a readonly copy of the current active feature flag state.
 */
export function getFeatureFlags(): Readonly<FeatureFlags> {
  return Object.freeze({ ...activeFeatureFlags });
}

/**
 * Applies partial overrides to the active feature flag state (used in testing or canary overrides).
 */
export function setFeatureFlagOverride(overrides: Partial<FeatureFlags>): void {
  activeFeatureFlags = {
    ...activeFeatureFlags,
    ...overrides,
  };
}

/**
 * Resets all feature flags to their canonical frozen defaults.
 */
export function resetFeatureFlags(): void {
  activeFeatureFlags = { ...DEFAULT_FEATURE_FLAGS };
}

/**
 * Checks whether the 3D rig engine is active.
 * Defaults to false throughout Phase 1-4.
 */
export function is3dRigEnabled(): boolean {
  return activeFeatureFlags.USE_3D_RIG;
}

export interface GpuDispatchDecision {
  allowed: boolean;
  warning: boolean;
  reason?: string;
}

/**
 * Evaluates whether a GPU job can be dispatched under the monthly budget circuit breaker.
 * Hard stop at GPU_MONTHLY_CAP_TL (2601 TL default).
 * Warning at GPU_WARN_TL (2080 TL default).
 */
export function canDispatchGpuJob(
  currentMonthSpentTl: number,
  estimatedCostTl: number = 0
): GpuDispatchDecision {
  const flags = getFeatureFlags();
  if (!flags.ALLOW_GPU_DISPATCH) {
    return {
      allowed: false,
      warning: false,
      reason: 'GPU dispatch is disabled by feature flag',
    };
  }

  const spent = Number.isFinite(currentMonthSpentTl) ? Math.max(0, currentMonthSpentTl) : 0;
  const cost = Number.isFinite(estimatedCostTl) ? Math.max(0, estimatedCostTl) : 0;
  const projected = spent + cost;
  const warning = spent >= flags.GPU_WARN_TL;

  if (projected > flags.GPU_MONTHLY_CAP_TL) {
    return {
      allowed: false,
      warning: true,
      reason: `GPU monthly budget cap reached (${flags.GPU_MONTHLY_CAP_TL} TL)`,
    };
  }

  return {
    allowed: true,
    warning,
    ...(warning ? { reason: `GPU monthly budget warning threshold reached (${flags.GPU_WARN_TL} TL)` } : {}),
  };
}

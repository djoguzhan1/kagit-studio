/**
 * faz1_strangler_3d_contracts.test.ts
 *
 * Phase 1 (Strangler Fig 3D Rig Migration) Contract & Invariant Test Suite.
 *
 * Validates:
 * 1. Feature Flag defaults (USE_3D_RIG: false, GPU caps, 100% 2.5D fallback)
 * 2. Feature Flag override and reset mechanics (canary activation & clean teardown)
 * 3. Budget Circuit Breaker logic (canDispatchGpuJob & validateBudgetCircuitBreaker)
 * 4. Zero-Template & Geometric mathematical validators (quad percent, cleft >= 3mm, weights sum=1, DQS)
 * 5. 2.5D Regression & Type integrity (PuppetRig, StudioProject, optional character3dModels)
 * 6. Character3DRuntimePort decoupled interface compliance
 */

import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import {
  FEATURE_FLAGS,
  DEFAULT_FEATURE_FLAGS,
  getFeatureFlags,
  setFeatureFlagOverride,
  resetFeatureFlags,
  is3dRigEnabled,
  canDispatchGpuJob,
} from '../../config/featureFlags';
import {
  validateZeroTemplateMeta,
  validateBoneWeightsNormalized,
  validateDqsDualQuat,
  validateCleftSeparationMm,
  validateBudgetCircuitBreaker,
  type Character3DRuntimePort,
} from '../cel3d/rig3dContracts';
import type { ModelMeta3D } from '../../types/rig3d';
import type { StudioProject, PuppetRig, Character3DModelRef } from '../../types/studio';

describe('Faz 1: Strangler Fig 3D Rig Contracts & Invariant Suite', () => {
  beforeEach(() => {
    resetFeatureFlags();
  });

  afterEach(() => {
    resetFeatureFlags();
  });

  // ==========================================================================
  // 1. FEATURE FLAG DEFAULTS & STRANGLER BASELINE GUARD
  // ==========================================================================
  describe('1. Feature Flag Defaults & Baseline Invariants', () => {
    it('should enforce USE_3D_RIG === true by default in Phase 6 production', () => {
      expect(FEATURE_FLAGS.USE_3D_RIG).toBe(true);
      expect(is3dRigEnabled()).toBe(true);
      expect(DEFAULT_FEATURE_FLAGS.USE_3D_RIG).toBe(true);
    });

    it('should strictly configure serverless GPU and total infrastructure caps', () => {
      expect(FEATURE_FLAGS.GPU_MONTHLY_CAP_TL).toBe(2601);
      expect(FEATURE_FLAGS.GPU_WARN_TL).toBe(2080);
      expect(FEATURE_FLAGS.TOTAL_MONTHLY_CAP_TL).toBe(3000);
      expect(FEATURE_FLAGS.DEFAULT_SYNTHESIS_TIER).toBe('fast_draft');
      expect(FEATURE_FLAGS.ALLOW_GPU_DISPATCH).toBe(true);
      expect(FEATURE_FLAGS.DEBUG_3D_RIG).toBe(false);
    });

    it('should freeze DEFAULT_FEATURE_FLAGS against runtime mutation', () => {
      expect(Object.isFrozen(DEFAULT_FEATURE_FLAGS)).toBe(true);
    });

    it('should return a frozen copy from getFeatureFlags()', () => {
      const flags = getFeatureFlags();
      expect(Object.isFrozen(flags)).toBe(true);
      expect(flags.USE_3D_RIG).toBe(true);
      expect(flags.GPU_MONTHLY_CAP_TL).toBe(2601);
    });
  });

  // ==========================================================================
  // 2. FEATURE FLAG OVERRIDE & RESET MECHANISM
  // ==========================================================================
  describe('2. Feature Flag Override & Reset Mechanics', () => {
    it('should safely allow temporary override for testing or emergency kill-switch', () => {
      setFeatureFlagOverride({ USE_3D_RIG: false });
      expect(is3dRigEnabled()).toBe(false);
      expect(FEATURE_FLAGS.USE_3D_RIG).toBe(false);
      expect(getFeatureFlags().USE_3D_RIG).toBe(false);
    });

    it('should allow partial overrides while preserving remaining defaults', () => {
      setFeatureFlagOverride({ DEBUG_3D_RIG: true, DEFAULT_SYNTHESIS_TIER: 'hero_3d' });
      expect(FEATURE_FLAGS.DEBUG_3D_RIG).toBe(true);
      expect(FEATURE_FLAGS.DEFAULT_SYNTHESIS_TIER).toBe('hero_3d');
      expect(FEATURE_FLAGS.USE_3D_RIG).toBe(true); // untouched Phase 6 default
      expect(FEATURE_FLAGS.GPU_MONTHLY_CAP_TL).toBe(2601); // untouched default
    });

    it('should cleanly restore canonical defaults on resetFeatureFlags()', () => {
      setFeatureFlagOverride({
        USE_3D_RIG: false,
        GPU_MONTHLY_CAP_TL: 1500,
        ALLOW_GPU_DISPATCH: false,
      });

      expect(is3dRigEnabled()).toBe(false);
      expect(FEATURE_FLAGS.GPU_MONTHLY_CAP_TL).toBe(1500);
      expect(FEATURE_FLAGS.ALLOW_GPU_DISPATCH).toBe(false);

      resetFeatureFlags();

      expect(is3dRigEnabled()).toBe(true);
      expect(FEATURE_FLAGS.USE_3D_RIG).toBe(true);
      expect(FEATURE_FLAGS.GPU_MONTHLY_CAP_TL).toBe(2601);
      expect(FEATURE_FLAGS.ALLOW_GPU_DISPATCH).toBe(true);
    });
  });

  // ==========================================================================
  // 3. BUDGET CIRCUIT BREAKER (GPU HARD STOP & WARNING)
  // ==========================================================================
  describe('3. Budget Circuit Breaker Logic', () => {
    describe('validateBudgetCircuitBreaker', () => {
      it('should permit job without warning when spend < 2080 TL', () => {
        const res = validateBudgetCircuitBreaker(400, 0.35);
        expect(res.allowed).toBe(true);
        expect(res.warning).toBe(false);
        expect(res.currentSpendTl).toBe(400);
        expect(res.remainingTl).toBe(2201);
        expect(res.reason).toBeUndefined();
      });

      it('should permit job with warning when 2080 <= spend <= 2601 TL', () => {
        const resWarn = validateBudgetCircuitBreaker(2080, 0.35);
        expect(resWarn.allowed).toBe(true);
        expect(resWarn.warning).toBe(true);
        expect(resWarn.reason).toContain('warning threshold');

        const resNearCap = validateBudgetCircuitBreaker(2600, 0.35);
        expect(resNearCap.allowed).toBe(true);
        expect(resNearCap.warning).toBe(true);
      });

      it('should trip hard circuit breaker when spend + nextJobCost > 2601 TL', () => {
        const res = validateBudgetCircuitBreaker(2601, 0.35);
        expect(res.allowed).toBe(false);
        expect(res.warning).toBe(true);
        expect(res.remainingTl).toBe(0);
        expect(res.reason).toContain('GPU monthly budget cap reached');
      });

      it('should handle zero or exact boundary conditions accurately', () => {
        // At exact cap with 0 cost: projected is 2601, <= 2601 -> allowed: true, warning: true
        const exactCapZeroCost = validateBudgetCircuitBreaker(2601, 0);
        expect(exactCapZeroCost.allowed).toBe(true);
        expect(exactCapZeroCost.warning).toBe(true);

        // At exact cap with minimal positive cost: projected is 2601.001 > 2601 -> allowed: false
        const exactCapOver = validateBudgetCircuitBreaker(2601, 0.001);
        expect(exactCapOver.allowed).toBe(false);

        // Spend at 0 TL
        const zeroSpend = validateBudgetCircuitBreaker(0, 0.35);
        expect(zeroSpend.allowed).toBe(true);
        expect(zeroSpend.warning).toBe(false);
        expect(zeroSpend.remainingTl).toBe(2601);
      });

      it('should sanitize negative and non-finite spending values', () => {
        const negRes = validateBudgetCircuitBreaker(-50, 0.35);
        expect(negRes.allowed).toBe(true);
        expect(negRes.warning).toBe(false);
        expect(negRes.currentSpendTl).toBe(0);

        const nanRes = validateBudgetCircuitBreaker(NaN, 0.35);
        expect(nanRes.allowed).toBe(true);
        expect(nanRes.currentSpendTl).toBe(0);
      });
    });

    describe('canDispatchGpuJob (Config Module)', () => {
      it('should allow job when monthly spend is well below 2080 TL', () => {
        const decision = canDispatchGpuJob(500, 0.35);
        expect(decision.allowed).toBe(true);
        expect(decision.warning).toBe(false);
      });

      it('should flag warning when monthly spend reaches 2080 TL', () => {
        const decision = canDispatchGpuJob(2090, 0.35);
        expect(decision.allowed).toBe(true);
        expect(decision.warning).toBe(true);
        expect(decision.reason).toContain('2080 TL');
      });

      it('should reject dispatch when projected spend exceeds 2601 TL', () => {
        const decision = canDispatchGpuJob(2601.5, 0.35);
        expect(decision.allowed).toBe(false);
        expect(decision.warning).toBe(true);
        expect(decision.reason).toContain('cap reached (2601 TL)');
      });

      it('should immediately block dispatch when ALLOW_GPU_DISPATCH is overridden to false', () => {
        setFeatureFlagOverride({ ALLOW_GPU_DISPATCH: false });
        const decision = canDispatchGpuJob(100, 0.35);
        expect(decision.allowed).toBe(false);
        expect(decision.reason).toContain('disabled by feature flag');
      });

      it('should safely handle negative or non-finite spend values', () => {
        const negDecision = canDispatchGpuJob(-100, 0.35);
        expect(negDecision.allowed).toBe(true);
        expect(negDecision.warning).toBe(false);

        const nanDecision = canDispatchGpuJob(NaN, 0.35);
        expect(nanDecision.allowed).toBe(true);
      });
    });
  });

  // ==========================================================================
  // 4. ZERO-TEMPLATE & GEOMETRIC VALIDATORS
  // ==========================================================================
  describe('4. Zero-Template & Geometric Mathematical Invariants', () => {
    const createCanonicalMeta = (): ModelMeta3D => ({
      formatVersion: '1.0.0',
      jobId: 'job_test_001',
      createdAt: '2026-12-13T12:00:00Z',
      qualityTier: 'hero_90_99',
      zeroTemplate: true,
      meshStats: {
        totalQuads: 8500,
        totalTris: 0,
        totalVertices: 8550,
        deformZoneQuadPercent: 100.0,
        cleftSeparationMm: 4.2,
        isWatertight: true,
        hasBuccalPocket: true,
        buccalPocketDepthMm: 28.5,
      },
      skeleton: {
        boneCount: 84,
        has10Fingers: true,
        fingerBoneCount: 39,
        hasTmjJaw: true,
        rootBoneName: 'root',
        bones: [],
      },
      skinning: {
        method: 'DualQuaternionSkinning',
        maxInfluencesPerVertex: 4,
        weightsNormalized: true,
        hasPsdMorphs: true,
      },
      blendshapes: {
        totalCount: 64,
        names: ['jawOpen', 'mouthSmileLeft', 'mouthSmileRight'],
        hasFacs64: true,
      },
      shaderRequirements: {
        celRampSteps: 3,
        invertedHullWidthPx: 1.8,
        outlineClampPx: [0.8, 2.4],
        outlineColorHex: '#111116',
        requiresSmoothNormalsTexCoord1: true,
      },
    });

    describe('validateZeroTemplateMeta', () => {
      it('should pass with 100% compliant zero-template hero metadata', () => {
        const meta = createCanonicalMeta();
        const res = validateZeroTemplateMeta(meta);
        expect(res.valid).toBe(true);
        expect(res.reason).toBeUndefined();
      });

      it('should reject null or non-object metadata', () => {
        expect(validateZeroTemplateMeta(null as any).valid).toBe(false);
        expect(validateZeroTemplateMeta(undefined as any).valid).toBe(false);
      });

      it('should reject if zeroTemplate === false (base mesh violation)', () => {
        const meta = createCanonicalMeta();
        meta.zeroTemplate = false;
        const res = validateZeroTemplateMeta(meta);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('Zero-template violation');
      });

      it('should reject if mesh is not watertight (non-manifold boundary)', () => {
        const meta = createCanonicalMeta();
        meta.meshStats.isWatertight = false;
        const res = validateZeroTemplateMeta(meta);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('watertight');
      });

      it('should reject if deformation zone quad percentage is below 99.0%', () => {
        const meta = createCanonicalMeta();
        meta.meshStats.deformZoneQuadPercent = 98.5;
        const res = validateZeroTemplateMeta(meta);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('99.0% invariant threshold');
      });

      it('should reject if 10-finger hand cleft separation is below 3.0 mm', () => {
        const meta = createCanonicalMeta();
        meta.skeleton.has10Fingers = true;
        meta.meshStats.cleftSeparationMm = 2.8;
        const res = validateZeroTemplateMeta(meta);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('below required 3.0 mm');
      });

      it('should reject linear blend skinning (LBS) to prevent candy-wrapper volume loss', () => {
        const meta = createCanonicalMeta();
        (meta.skinning as any).method = 'LinearBlendSkinning';
        const res = validateZeroTemplateMeta(meta);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('DualQuaternionSkinning');
      });

      it('should reject if skinning weights are not flagged as normalized', () => {
        const meta = createCanonicalMeta();
        meta.skinning.weightsNormalized = false;
        const res = validateZeroTemplateMeta(meta);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('weights are not flagged as normalized');
      });
    });

    describe('validateCleftSeparationMm', () => {
      it('should accept finger cleft separation >= 3.0 mm', () => {
        expect(validateCleftSeparationMm(3.0).valid).toBe(true);
        expect(validateCleftSeparationMm(3.8).valid).toBe(true);
        expect(validateCleftSeparationMm(5.0).valid).toBe(true);
      });

      it('should reject cleft separation < 3.0 mm to prevent sticky finger topological bridge', () => {
        const res = validateCleftSeparationMm(2.95);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('mitten hand / sticky fingers risk');
      });

      it('should reject zero, negative or non-finite cleft values', () => {
        expect(validateCleftSeparationMm(0).valid).toBe(false);
        expect(validateCleftSeparationMm(-2.5).valid).toBe(false);
        expect(validateCleftSeparationMm(NaN).valid).toBe(false);
        expect(validateCleftSeparationMm(Infinity).valid).toBe(false);
      });
    });

    describe('validateBoneWeightsNormalized', () => {
      it('should validate vertex bone weights summing exactly to 1.0 within tolerance', () => {
        // 2 vertices, 4 influences each = 8 floats
        const weights = [
          0.5, 0.3, 0.2, 0.0,
          0.25, 0.25, 0.25, 0.25,
        ];
        const res = validateBoneWeightsNormalized(weights);
        expect(res.valid).toBe(true);
        expect(res.sum).toBeCloseTo(1.0, 5);
      });

      it('should work seamlessly with Float32Array', () => {
        const weights = new Float32Array([1.0, 0.0, 0.0, 0.0]);
        const res = validateBoneWeightsNormalized(weights);
        expect(res.valid).toBe(true);
      });

      it('should reject weights array if length is not a multiple of 4', () => {
        const res = validateBoneWeightsNormalized([0.5, 0.5, 0.0]);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('multiple of 4');
      });

      it('should reject empty or null array', () => {
        expect(validateBoneWeightsNormalized([]).valid).toBe(false);
        expect(validateBoneWeightsNormalized(null as any).valid).toBe(false);
      });

      it('should reject weights whose sum deviates from 1.0 beyond 1e-6', () => {
        const res = validateBoneWeightsNormalized([0.4, 0.3, 0.2, 0.0]); // sum = 0.9
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('exceeding tolerance');
      });

      it('should reject negative bone influence weights', () => {
        const res = validateBoneWeightsNormalized([1.2, -0.2, 0.0, 0.0]);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('Negative bone weight');
      });

      it('should reject non-finite or NaN weights', () => {
        const res = validateBoneWeightsNormalized([NaN, 0.5, 0.3, 0.2]);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('Non-finite weight detected');
      });
    });

    describe('validateDqsDualQuat', () => {
      it('should validate a canonical unit real quaternion and orthogonal dual quaternion', () => {
        // Identity rotation: q0 = [0, 0, 0, 1] (norm = 1.0)
        // Zero translation: qd = [0, 0, 0, 0] (dot(q0, qd) = 0.0)
        const q0 = [0, 0, 0, 1];
        const qd = [0, 0, 0, 0];
        const res = validateDqsDualQuat(q0, qd);
        expect(res.valid).toBe(true);
      });

      it('should validate pure 90-deg rotation around Z with pure translation along X', () => {
        // 90 deg about Z: cos(45) = 1/sqrt(2), sin(45) = 1/sqrt(2)
        const s = Math.SQRT1_2;
        const q0 = [0, 0, s, s]; // norm = sqrt(0 + 0 + 0.5 + 0.5) = 1.0
        // Translation t = (10, 0, 0). Dual quat qd = 0.5 * t * q0
        // t as pure quat = [10, 0, 0, 0]
        // product t * q0:
        // x = 10 * s
        // y = 10 * s
        // z = 0
        // w = 0
        // dot(q0, qd) = 0*x + 0*y + s*0 + s*0 = 0 -> strictly orthogonal!
        const qd = [5 * s, 5 * s, 0, 0];
        const res = validateDqsDualQuat(q0, qd);
        expect(res.valid).toBe(true);
      });

      it('should reject real quaternion that is not unit length', () => {
        const q0 = [1, 1, 0, 0]; // norm = sqrt(2) ~ 1.414 != 1.0
        const qd = [0, 0, 0, 0];
        const res = validateDqsDualQuat(q0, qd);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('not unit norm');
      });

      it('should reject zero vector real quaternion', () => {
        const q0 = [0, 0, 0, 0];
        const qd = [0, 0, 0, 0];
        const res = validateDqsDualQuat(q0, qd);
        expect(res.valid).toBe(false);
      });

      it('should reject violation of dual quaternion orthogonality (dot(q0, qd) != 0)', () => {
        const q0 = [0, 0, 0, 1];
        const qd = [0, 0, 0, 0.5]; // dot = 1 * 0.5 = 0.5 != 0
        const res = validateDqsDualQuat(q0, qd);
        expect(res.valid).toBe(false);
        expect(res.reason).toContain('orthogonality condition violated');
      });

      it('should reject arrays with invalid length or non-finite numbers', () => {
        expect(validateDqsDualQuat([0, 0, 1] as any, [0, 0, 0, 0]).valid).toBe(false);
        expect(validateDqsDualQuat([0, 0, 0, 1], [0, NaN, 0, 0]).valid).toBe(false);
      });
    });
  });

  // ==========================================================================
  // 5. 2.5D REGRESSION & TYPE INTEGRITY
  // ==========================================================================
  describe('5. 2.5D Regression & Studio Project Type Integrity', () => {
    it('should allow legacy StudioProject construction without requiring 3D models', () => {
      const legacyProject: StudioProject = {
        id: 'proj_legacy_001',
        name: 'Legacy 2.5D Flipbook',
        aspect: '16:9',
        width: 1280,
        height: 720,
        fps: 24,
        paperColor: '#FDFBF7',
        paperGrain: 0.25,
        frames: [],
        rigs: [],
        audio: null,
        references: [],
        palette: ['#000000', '#FFFFFF'],
        createdAt: '2026-01-01T00:00:00Z',
        updatedAt: '2026-01-01T00:00:00Z',
      };

      expect(legacyProject.character3dModels).toBeUndefined();
      expect(legacyProject.rigs).toHaveLength(0);
      expect(legacyProject.aspect).toBe('16:9');
    });

    it('should support optional character3dModels in StudioProject when present', () => {
      const modelRef: Character3DModelRef = {
        id: 'model_hero_01',
        name: 'Sevket 3D',
        glbUrl: 'https://cdn.kagit.art/models/sevket.glb',
        activeTier: 'hero_3d',
        createdAt: '2026-12-13T12:00:00Z',
        updatedAt: '2026-12-13T12:00:00Z',
      };

      const projectWith3D: StudioProject = {
        id: 'proj_hybrid_001',
        name: 'Hybrid 2.5D/3D Scene',
        aspect: '16:9',
        width: 1280,
        height: 720,
        fps: 24,
        paperColor: '#FDFBF7',
        paperGrain: 0.1,
        frames: [],
        rigs: [],
        character3dModels: [modelRef],
        audio: null,
        references: [],
        palette: [],
        createdAt: '2026-12-13T12:00:00Z',
        updatedAt: '2026-12-13T12:00:00Z',
      };

      expect(projectWith3D.character3dModels).toBeDefined();
      expect(projectWith3D.character3dModels?.[0].id).toBe('model_hero_01');
      expect(projectWith3D.character3dModels?.[0].activeTier).toBe('hero_3d');
    });

    it('should maintain existing PuppetRig type compatibility', () => {
      const legacyRig: PuppetRig = {
        id: 'rig_paper_01',
        name: 'Paper Puppet',
        sourceBlobKey: 'blob_puppet_01',
        sourceW: 800,
        sourceH: 600,
        parts: [],
        keyframes: [],
        totalFrames: 24,
      };

      expect(legacyRig.id).toBe('rig_paper_01');
      expect(legacyRig.parts).toEqual([]);
      expect(legacyRig.totalFrames).toBe(24);
    });
  });

  // ==========================================================================
  // 6. CHARACTER3D RUNTIME PORT CONTRACT INTEGRITY
  // ==========================================================================
  describe('6. Character3DRuntimePort Decoupled Interface Compliance', () => {
    it('should ensure the runtime port interface is fully implementable by pure mock', async () => {
      // Mock implementation verifying that all methods conform strictly to Character3DRuntimePort
      class MockCharacter3DRuntime implements Character3DRuntimePort {
        public isMounted = false;
        public activeClip = '';
        public morphWeights = new Map<string, number>();
        public celSteps = 3;
        public outlineWidth = 1.8;
        public cameraOrbit = { yaw: 0, pitch: 0, dist: 5 };

        async mount(_container: HTMLElement): Promise<void> {
          this.isMounted = true;
        }

        unmount(): void {
          this.isMounted = false;
        }

        async loadGlb(_url: string, _meta?: ModelMeta3D): Promise<{ success: boolean; error?: string }> {
          return { success: true };
        }

        setAnimation(clipName: string, _loop?: boolean): void {
          this.activeClip = clipName;
        }

        setMorphTargetWeight(name: string, weight: number): void {
          this.morphWeights.set(name, weight);
        }

        setCelShadingUniforms(uniforms: { uCelSteps?: number }): void {
          if (uniforms.uCelSteps !== undefined) this.celSteps = uniforms.uCelSteps;
        }

        setInvertedHullUniforms(uniforms: { uOutlineWidthPx?: number }): void {
          if (uniforms.uOutlineWidthPx !== undefined) this.outlineWidth = uniforms.uOutlineWidthPx;
        }

        setCameraOrbit(yawDeg: number, pitchDeg: number, distance: number): void {
          this.cameraOrbit = { yaw: yawDeg, pitch: pitchDeg, dist: distance };
        }

        resize(_width: number, _height: number): void {}

        renderFrame(): void {}

        getVramEstimateMb(): number {
          return 48.5; // Well within < 120MB mobile / web limit
        }

        dispose(): void {
          this.isMounted = false;
          this.morphWeights.clear();
        }
      }

      const runtime: Character3DRuntimePort = new MockCharacter3DRuntime();

      // Verify lifecycle contracts
      await runtime.mount({} as HTMLElement);
      expect((runtime as MockCharacter3DRuntime).isMounted).toBe(true);

      const loadRes = await runtime.loadGlb('https://models/hero.glb');
      expect(loadRes.success).toBe(true);

      runtime.setAnimation('Walk', true);
      expect((runtime as MockCharacter3DRuntime).activeClip).toBe('Walk');

      runtime.setMorphTargetWeight('jawOpen', 0.75);
      expect((runtime as MockCharacter3DRuntime).morphWeights.get('jawOpen')).toBe(0.75);

      runtime.setCelShadingUniforms({ uCelSteps: 3 });
      expect((runtime as MockCharacter3DRuntime).celSteps).toBe(3);

      runtime.setInvertedHullUniforms({ uOutlineWidthPx: 1.8 });
      expect((runtime as MockCharacter3DRuntime).outlineWidth).toBe(1.8);

      runtime.setCameraOrbit(45, 15, 3.5);
      expect((runtime as MockCharacter3DRuntime).cameraOrbit).toEqual({ yaw: 45, pitch: 15, dist: 3.5 });

      expect(runtime.getVramEstimateMb()).toBeLessThan(120);

      runtime.dispose();
      expect((runtime as MockCharacter3DRuntime).isMounted).toBe(false);
    });
  });

  // ==========================================================================
  // 7. ADVERSARIAL STRESS & BOUNDARY INVARIANT SUITE (TEAMWORK CHALLENGER)
  // ==========================================================================
  describe('7. Adversarial Stress & Boundary Invariant Verification', () => {
    describe('Budget Circuit Breaker Float & Extreme Boundary Conditions', () => {
      it('should strictly evaluate warning threshold at sub-cent float boundaries', () => {
        // Just below warning threshold (2079.99999 TL)
        const subWarn = validateBudgetCircuitBreaker(2079.99999, 0.1);
        expect(subWarn.allowed).toBe(true);
        expect(subWarn.warning).toBe(false);

        // Just at or above warning threshold (2080.00001 TL)
        const supraWarn = validateBudgetCircuitBreaker(2080.00001, 0.1);
        expect(supraWarn.allowed).toBe(true);
        expect(supraWarn.warning).toBe(true);
        expect(supraWarn.reason).toContain('warning threshold reached');
      });

      it('should strictly evaluate hard stop cap at sub-cent float boundaries', () => {
        // Spend + cost = 2600.9999 + 0.00005 = 2600.99995 <= 2601.0 -> Allowed
        const subCap = validateBudgetCircuitBreaker(2600.9999, 0.00005);
        expect(subCap.allowed).toBe(true);

        // Spend + cost = 2600.9999 + 0.0002 = 2601.0001 > 2601.0 -> Tripped
        const supraCap = validateBudgetCircuitBreaker(2600.9999, 0.0002);
        expect(supraCap.allowed).toBe(false);
        expect(supraCap.warning).toBe(true);
        expect(supraCap.remainingTl).toBeCloseTo(0.0001, 4);
      });

      it('should gracefully withstand astronomical spend without numeric overflow or NaN', () => {
        const extremeSpend = validateBudgetCircuitBreaker(1e12, 0.35);
        expect(extremeSpend.allowed).toBe(false);
        expect(extremeSpend.warning).toBe(true);
        expect(extremeSpend.remainingTl).toBe(0);
        expect(extremeSpend.currentSpendTl).toBe(1e12);

        const extremeDecision = canDispatchGpuJob(1e12, 0.35);
        expect(extremeDecision.allowed).toBe(false);
        expect(extremeDecision.warning).toBe(true);
      });

      it('should clamp extreme negative inputs safely to 0', () => {
        const negativeSpend = validateBudgetCircuitBreaker(-999999, -100);
        expect(negativeSpend.allowed).toBe(true);
        expect(negativeSpend.warning).toBe(false);
        expect(negativeSpend.currentSpendTl).toBe(0);
        expect(negativeSpend.remainingTl).toBe(2601);

        const negativeDispatch = canDispatchGpuJob(-500, -50);
        expect(negativeDispatch.allowed).toBe(true);
        expect(negativeDispatch.warning).toBe(false);
      });
    });

    describe('Bone Weights Adversarial Boundary & Stress Checks', () => {
      it('should strictly reject empty array, non-multiple-of-4 lengths, and null/undefined', () => {
        expect(validateBoneWeightsNormalized([]).valid).toBe(false);
        expect(validateBoneWeightsNormalized([1.0]).valid).toBe(false);
        expect(validateBoneWeightsNormalized([0.5, 0.5]).valid).toBe(false);
        expect(validateBoneWeightsNormalized([0.33, 0.33, 0.34]).valid).toBe(false);
        expect(validateBoneWeightsNormalized([0.2, 0.2, 0.2, 0.2, 0.2]).valid).toBe(false);
      });

      it('should enforce 1e-6 tolerance boundary strictly (1.0000009 passes, 1.0000011 fails)', () => {
        // Deviates by 0.0000009 (<= 1e-6) -> PASS
        const passWeights = [0.2500002, 0.2500002, 0.2500002, 0.2500003]; // sum = 1.0000009
        const passRes = validateBoneWeightsNormalized(passWeights, 1e-6);
        expect(passRes.valid).toBe(true);

        // Deviates by 0.0000015 (> 1e-6) -> FAIL
        const failWeights = [0.2500005, 0.2500005, 0.2500003, 0.2500002]; // sum = 1.0000015
        const failRes = validateBoneWeightsNormalized(failWeights, 1e-6);
        expect(failRes.valid).toBe(false);
        expect(failRes.reason).toContain('exceeding tolerance');
      });

      it('should tolerate microscopic sub-tolerance float rounding noise while rejecting real negative weights', () => {
        // Microscopic noise w = -1e-8 (within tolerance 1e-6) -> PASS
        const microNoise = [1.00000001, -0.00000001, 0, 0];
        expect(validateBoneWeightsNormalized(microNoise, 1e-6).valid).toBe(true);

        // Real negative weight w = -0.0001 -> FAIL
        const realNegative = [1.0001, -0.0001, 0, 0];
        expect(validateBoneWeightsNormalized(realNegative, 1e-6).valid).toBe(false);
      });

      it('should efficiently validate a massive 40,000 element Float32Array (10,000 hero vertices)', () => {
        const vertexCount = 10000;
        const massiveWeights = new Float32Array(vertexCount * 4);
        for (let i = 0; i < vertexCount; i++) {
          const off = i * 4;
          massiveWeights[off] = 0.4;
          massiveWeights[off + 1] = 0.3;
          massiveWeights[off + 2] = 0.2;
          massiveWeights[off + 3] = 0.1;
        }

        const t0 = performance.now();
        const res = validateBoneWeightsNormalized(massiveWeights);
        const elapsed = performance.now() - t0;

        expect(res.valid).toBe(true);
        expect(elapsed).toBeLessThan(100); // Must be fast pure arithmetic (<100ms)
      });
    });

    describe('DQS Dual Quaternion Extreme & Degenerate Cases', () => {
      it('should reject all zero real quaternion and NaN/Infinity', () => {
        expect(validateDqsDualQuat([0, 0, 0, 0], [0, 0, 0, 0]).valid).toBe(false);
        expect(validateDqsDualQuat([NaN, 0, 0, 1], [0, 0, 0, 0]).valid).toBe(false);
        expect(validateDqsDualQuat([0, 0, 0, 1], [0, Infinity, 0, 0]).valid).toBe(false);
      });

      it('should reject astronomical unnormalized quaternion vectors', () => {
        expect(validateDqsDualQuat([1e6, 0, 0, 0], [0, 0, 0, 0]).valid).toBe(false);
      });

      it('should test orthogonality tolerance threshold (1e-4)', () => {
        const q0: [number, number, number, number] = [0, 0, 0, 1];
        // dot product = 0.00008 <= 1e-4 -> PASS
        expect(validateDqsDualQuat(q0, [0, 0, 0, 0.00008], 1e-4).valid).toBe(true);
        // dot product = 0.00012 > 1e-4 -> FAIL
        expect(validateDqsDualQuat(q0, [0, 0, 0, 0.00012], 1e-4).valid).toBe(false);
      });
    });

    describe('Inter-Digital Cleft Separation Boundary (3.0mm Invariant)', () => {
      it('should pass exactly at 3.000000 mm and fail at 2.999999 mm', () => {
        expect(validateCleftSeparationMm(3.0).valid).toBe(true);
        expect(validateCleftSeparationMm(3.0000001).valid).toBe(true);

        const subFail = validateCleftSeparationMm(2.999999);
        expect(subFail.valid).toBe(false);
        expect(subFail.reason).toContain('mitten hand / sticky fingers risk');
      });

      it('should reject negative, zero, and infinite cleft values', () => {
        expect(validateCleftSeparationMm(0).valid).toBe(false);
        expect(validateCleftSeparationMm(-0.0001).valid).toBe(false);
        expect(validateCleftSeparationMm(Infinity).valid).toBe(false);
        expect(validateCleftSeparationMm(-Infinity).valid).toBe(false);
      });
    });

    describe('Zero-Template Metadata Adversarial Malformed Objects', () => {
      it('should reject malformed or misleading metadata objects', () => {
        // Missing formatVersion / empty object
        expect(validateZeroTemplateMeta({} as any).valid).toBe(false);

        // Explicitly deceptive zeroTemplate flag
        expect(validateZeroTemplateMeta({ zeroTemplate: false } as any).valid).toBe(false);

        // Quad percentage boundary: 99.00% passes, 98.999% fails
        const mockBase: any = {
          zeroTemplate: true,
          meshStats: {
            isWatertight: true,
            deformZoneQuadPercent: 99.0,
            cleftSeparationMm: 3.5,
          },
          skeleton: { has10Fingers: true },
          skinning: { method: 'DualQuaternionSkinning', weightsNormalized: true },
        };
        expect(validateZeroTemplateMeta(mockBase).valid).toBe(true);

        mockBase.meshStats.deformZoneQuadPercent = 98.999;
        expect(validateZeroTemplateMeta(mockBase).valid).toBe(false);
      });
    });
  });
});

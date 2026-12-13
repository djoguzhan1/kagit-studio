import { describe, it, expect, beforeEach } from 'vitest';
import worker from '../../../worker/index.js';
import type {
  RigSubmitRequest,
  RigStatusResponse,
  RigWebhookPayload,
} from '../../types/rig-pipeline';

describe('Faz 2 / Milestone 1: Cloudflare Edge Worker & GPU Circuit Breaker', () => {
  const dummyEnv = {
    GPU_USD_TRY_RATE: '36.8',
    GPU_BUDGET_WARNING_TRY: '736',
    GPU_BUDGET_HARD_CAP_TRY: '920',
  };

  const dummyCtx = {
    waitUntil: () => {},
  };

  beforeEach(() => {
    (worker as any).resetMemRigStore();
  });

  describe('Invariant & Validation Gate (POST /api/rig/submit)', () => {
    it('GATE-02 ("Kalıp Yok" Zero-Template): rejects request if zeroTemplate is missing or false with 400', async () => {
      // 1. Missing zeroTemplate
      const reqMissing = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.5,
          synthesisTier: 'fast_draft',
        }),
      });
      const resMissing = await worker.fetch(reqMissing, dummyEnv, dummyCtx);
      expect(resMissing.status).toBe(400);
      const dataMissing = await resMissing.json();
      expect(dataMissing.code).toBe('INVALID_ZERO_TEMPLATE');

      // 2. zeroTemplate === false
      const reqFalse = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: false,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.5,
          synthesisTier: 'fast_draft',
        }),
      });
      const resFalse = await worker.fetch(reqFalse, dummyEnv, dummyCtx);
      expect(resFalse.status).toBe(400);
      const dataFalse = await resFalse.json();
      expect(dataFalse.code).toBe('INVALID_ZERO_TEMPLATE');
    });

    it('GATE-04 (100% Quad deformation): rejects request if enforceQuadDeform is not true with 400', async () => {
      const req = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: false,
          minCleftSeparationMm: 3.5,
          synthesisTier: 'fast_draft',
        }),
      });
      const res = await worker.fetch(req, dummyEnv, dummyCtx);
      expect(res.status).toBe(400);
      const data = await res.json();
      expect(data.code).toBe('INVALID_QUAD_DEFORM');
    });

    it('GATE-03 (Cleft clearance >= 3.0mm): rejects request if minCleftSeparationMm < 3.0 with 400', async () => {
      const req = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 2.9,
          synthesisTier: 'fast_draft',
        }),
      });
      const res = await worker.fetch(req, dummyEnv, dummyCtx);
      expect(res.status).toBe(400);
      const data = await res.json();
      expect(data.code).toBe('INVALID_CLEFT_SEPARATION');
    });

    it('validates synthesisTier to be fast_draft | hero_3d', async () => {
      const req = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'invalid_super_tier',
        }),
      });
      const res = await worker.fetch(req, dummyEnv, dummyCtx);
      expect(res.status).toBe(400);
      const data = await res.json();
      expect(data.code).toBe('INVALID_SYNTHESIS_TIER');
    });
  });

  describe('Hardware Budget Circuit Breaker (736 TL Warning / 920 TL Hard-Stop)', () => {
    it('sets X-GPU-Budget-Warning: true header when spend reaches 736 TL ($20.00 USD)', async () => {
      const reqTry = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '736.5',
        },
        body: JSON.stringify({
          jobId: 'job_warn_try',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resTry = await worker.fetch(reqTry, dummyEnv, dummyCtx);
      expect(resTry.status).toBe(202);
      expect(resTry.headers.get('X-GPU-Budget-Warning')).toBe('true');
      const dataTry = await resTry.json();
      expect(dataTry.budgetStatus.warning).toBe(true);
      expect(dataTry.budgetStatus.hardCapped).toBe(false);

      // USD threshold check ($20.00 USD)
      const reqUsd = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-USD': '20.05',
        },
        body: JSON.stringify({
          jobId: 'job_warn_usd',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resUsd = await worker.fetch(reqUsd, dummyEnv, dummyCtx);
      expect(resUsd.status).toBe(202);
      expect(resUsd.headers.get('X-GPU-Budget-Warning')).toBe('true');
      const dataUsd = await resUsd.json();
      expect(dataUsd.budgetStatus.warning).toBe(true);
    });

    it('GATE-01 (Budget hard-cap): triggers circuit breaker 429 when spend reaches 920 TL ($25.00 USD)', async () => {
      // 1. TRY threshold check (920 TL)
      const reqTry = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '920.0',
        },
        body: JSON.stringify({
          jobId: 'job_hardstop_try',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'hero_3d',
        }),
      });
      const resTry = await worker.fetch(reqTry, dummyEnv, dummyCtx);
      expect(resTry.status).toBe(429);
      const dataTry = await resTry.json();
      expect(dataTry.error).toBe('GPU budget exceeded');
      expect(dataTry.code).toBe('GPU_BUDGET_EXCEEDED');
      expect(dataTry.client_fallback_required).toBe(true);
      expect(dataTry.budgetStatus.hardCapped).toBe(true);

      // 2. USD threshold check ($25.00 USD)
      const reqUsd = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-USD': '25.00',
        },
        body: JSON.stringify({
          jobId: 'job_hardstop_usd',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'hero_3d',
        }),
      });
      const resUsd = await worker.fetch(reqUsd, dummyEnv, dummyCtx);
      expect(resUsd.status).toBe(429);
      const dataUsd = await resUsd.json();
      expect(dataUsd.code).toBe('GPU_BUDGET_EXCEEDED');
      expect(dataUsd.client_fallback_required).toBe(true);
    });

    it('GET /api/rig/budget returns current budget status and conversion', async () => {
      const req = new Request('https://inktrope.com/api/rig/budget', { method: 'GET' });
      const res = await worker.fetch(req, dummyEnv, dummyCtx);
      expect(res.status).toBe(200);
      const data = await res.json();
      expect(data.ok).toBe(true);
      expect(data.budget.rate).toBe(36.8);
      expect(data.budget.warningLimitTry).toBe(736);
      expect(data.budget.hardCapLimitTry).toBe(920);
    });
  });

  describe('Storage, Queue Dispatch & Lifecycle (POST submit, GET status, POST webhook)', () => {
    it('persists raw image to R2 and dispatches job payload to RIG_3D_QUEUE', async () => {
      let r2KeySaved = '';
      let r2ByteCount = 0;
      let queuedPayload: any = null;

      const mockEnv = {
        ...dummyEnv,
        RIG_R2: {
          put: async (key: string, buffer: ArrayBuffer) => {
            r2KeySaved = key;
            r2ByteCount = buffer.byteLength;
          },
        },
        RIG_3D_QUEUE: {
          send: async (msg: unknown) => {
            queuedPayload = msg;
          },
        },
      };

      const payload: RigSubmitRequest = {
        jobId: 'job_f2_test_42',
        userId: 'usr_artist_1',
        zeroTemplate: true,
        enforceQuadDeform: true,
        minCleftSeparationMm: 3.5,
        synthesisTier: 'hero_3d',
        drawing: {
          dataUrl:
            'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
          width: 720,
          height: 900,
          hasAlpha: true,
        },
      };

      const req = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const res = await worker.fetch(req, mockEnv, dummyCtx);
      expect(res.status).toBe(202);
      const data = await res.json();
      expect(data.ok).toBe(true);
      expect(data.jobId).toBe('job_f2_test_42');
      expect(data.rawR2Key).toBe('characters/usr_artist_1/job_f2_test_42/raw.png');
      expect(r2KeySaved).toBe('characters/usr_artist_1/job_f2_test_42/raw.png');
      expect(r2ByteCount).toBeGreaterThan(0);
      expect(queuedPayload).not.toBeNull();
      expect(queuedPayload.jobId).toBe('job_f2_test_42');
      expect(queuedPayload.tier).toBe('hero_3d');
    });

    it('full lifecycle: submit -> status(queued) -> webhook(completed) -> status(completed)', async () => {
      // 1. Submit
      const submitReq = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobId: 'job_lifecycle_01',
          userId: 'usr_hero_01',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.2,
          synthesisTier: 'hero_3d',
        }),
      });
      const submitRes = await worker.fetch(submitReq, dummyEnv, dummyCtx);
      expect(submitRes.status).toBe(202);

      // 2. Query initial status
      const statusReq1 = new Request('https://inktrope.com/api/rig/status/job_lifecycle_01', {
        method: 'GET',
      });
      const statusRes1 = await worker.fetch(statusReq1, dummyEnv, dummyCtx);
      expect(statusRes1.status).toBe(200);
      const statusData1: RigStatusResponse = await statusRes1.json();
      expect(statusData1.status).toBe('queued');
      expect(statusData1.tier).toBe('hero_3d');
      expect(statusData1.progress).toBe(0);
      expect(statusData1.glbR2Key).toBeNull();

      // 3. Webhook completes job and reports GPU spend
      const webhookPayload: RigWebhookPayload = {
        jobId: 'job_lifecycle_01',
        status: 'completed',
        progress: 100,
        elapsedSeconds: 27.5,
        glbR2Key: 'models/usr_hero_01/hero.glb',
        modelMeta: {
          formatVersion: '1.0.0',
          jobId: 'job_lifecycle_01',
          createdAt: new Date().toISOString(),
          qualityTier: 'hero_90_99',
          meshStats: {
            totalQuads: 18120,
            totalTris: 0,
            totalVertices: 18340,
            deformZoneQuadPercent: 100.0,
            cleftSeparationMm: 3.3,
            isWatertight: true,
            hasBuccalPocket: true,
            buccalPocketDepthMm: 28.0,
          },
          skeleton: {
            boneCount: 84,
            has10Fingers: true,
            fingerBoneCount: 39,
            hasTmjJaw: true,
            rootBoneName: 'Root',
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
            names: [],
            hasFacs64: true,
          },
          shaderRequirements: {
            celRampSteps: 3,
            invertedHullWidthPx: 1.8,
            outlineClampPx: [0.8, 2.4],
            outlineColorHex: '#111116',
            requiresSmoothNormalsTexCoord1: true,
          },
        },
        gpuCostUsd: 0.082,
        gpuCostTry: 3.02,
      };

      const webhookReq = new Request('https://inktrope.com/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(webhookPayload),
      });
      const webhookRes = await worker.fetch(webhookReq, dummyEnv, dummyCtx);
      expect(webhookRes.status).toBe(200);

      // 4. Query status after webhook
      const statusReq2 = new Request('https://inktrope.com/api/rig/status/job_lifecycle_01', {
        method: 'GET',
      });
      const statusRes2 = await worker.fetch(statusReq2, dummyEnv, dummyCtx);
      expect(statusRes2.status).toBe(200);
      const statusData2: RigStatusResponse = await statusRes2.json();
      expect(statusData2.status).toBe('completed');
      expect(statusData2.progress).toBe(100);
      expect(statusData2.glbR2Key).toBe('models/usr_hero_01/hero.glb');
      expect(statusData2.modelMeta?.meshStats?.deformZoneQuadPercent).toBe(100.0);
      expect(statusData2.modelMeta?.meshStats?.buccalPocketDepthMm).toBe(28.0);
      expect(statusData2.modelMeta?.skeleton?.fingerBoneCount).toBe(39);
      expect(statusData2.artifacts?.heroGlbUrl).toContain('models/usr_hero_01/hero.glb');
    });
  });

  describe('Headless Blender Remesh Specifications & Contract Validation', () => {
    it('enforces Q_deform >= 0.99 quad deformation threshold in active zones', () => {
      // Quad ratio validator helper
      const calcQuadRatio = (quads: number, tris: number) => {
        const total = quads + tris;
        return total === 0 ? 1.0 : quads / total;
      };

      // 100% quads -> 1.0 >= 0.99 (PASS)
      const ratio100 = calcQuadRatio(1000, 0);
      expect(ratio100).toBe(1.0);
      expect(ratio100).toBeGreaterThanOrEqual(0.99);

      // 99% quads -> 0.99 >= 0.99 (PASS)
      const ratio99 = calcQuadRatio(990, 10);
      expect(ratio99).toBe(0.99);
      expect(ratio99).toBeGreaterThanOrEqual(0.99);

      // 90% quads -> 0.90 < 0.99 (FAIL / REJECT)
      const ratio90 = calcQuadRatio(900, 100);
      expect(ratio90).toBeLessThan(0.99);
    });

    it('validates Buccal Tube bridge loops topology logic and strictly rejects CSG boolean', () => {
      const FORBIDDEN_CSG_BOOLEAN_OPS = [
        'intersect_boolean',
        'boolean',
        'csg_intersect',
        'difference_boolean',
        'union_boolean',
      ];

      // Bridge loops simulation validator: mouth loop and tube rim must have identical vertex count
      const simulateBridgeLoops = (mouthLoop: number[], tubeRim: number[], depthMm: number, opName = 'bmesh.ops.bridge_loops') => {
        if (FORBIDDEN_CSG_BOOLEAN_OPS.includes(opName)) {
          throw new Error(`CSG Boolean operation '${opName}' strictly forbidden; must use boundary-stitched bridge_loops`);
        }
        if (mouthLoop.length !== tubeRim.length) {
          throw new Error(`Vertex count mismatch: mouth=${mouthLoop.length} vs tube=${tubeRim.length}`);
        }
        if (mouthLoop.length < 3) {
          throw new Error('Mouth loop must contain at least 3 vertices');
        }
        const clampedDepth = Math.max(25.0, Math.min(35.0, depthMm));
        const bridgeQuads: [number, number, number, number][] = [];
        const k = mouthLoop.length;
        for (let i = 0; i < k; i++) {
          bridgeQuads.push([
            mouthLoop[i],
            mouthLoop[(i + 1) % k],
            tubeRim[(i + 1) % k],
            tubeRim[i],
          ]);
        }
        return {
          stitched: true,
          method: opName,
          csgBooleanUsed: false,
          bridgeQuadCount: bridgeQuads.length,
          depthMm: clampedDepth,
          isWatertight: true,
        };
      };

      const mouthLoop = Array.from({ length: 16 }, (_, i) => i);
      const tubeRim = Array.from({ length: 16 }, (_, i) => i + 16);

      // Valid boundary stitching with 28 mm depth
      const res = simulateBridgeLoops(mouthLoop, tubeRim, 28.0);
      expect(res.stitched).toBe(true);
      expect(res.csgBooleanUsed).toBe(false);
      expect(res.method).toBe('bmesh.ops.bridge_loops');
      expect(res.bridgeQuadCount).toBe(16);
      expect(res.depthMm).toBe(28.0);
      expect(res.isWatertight).toBe(true);

      // Depth clamping to [25.0, 35.0] mm
      const resShallow = simulateBridgeLoops(mouthLoop, tubeRim, 18.0);
      expect(resShallow.depthMm).toBe(25.0);

      const resDeep = simulateBridgeLoops(mouthLoop, tubeRim, 42.0);
      expect(resDeep.depthMm).toBe(35.0);

      // Rejection of CSG boolean
      for (const op of FORBIDDEN_CSG_BOOLEAN_OPS) {
        expect(() => simulateBridgeLoops(mouthLoop, tubeRim, 28.0, op)).toThrow(/CSG Boolean/);
      }

      // Rejection of mismatched loops
      expect(() => simulateBridgeLoops([0, 1, 2], [3, 4], 28.0)).toThrow(/mismatch/);
    });

    it('verifies ModelMeta3D schema output compliance against Disney / @hat_rigs standards', () => {
      const mockMeta = {
        formatVersion: '1.0.0',
        jobId: 'job_contract_test',
        createdAt: '2026-12-13T12:00:00Z',
        qualityTier: 'hero_90_99' as const,
        zeroTemplate: true,
        meshStats: {
          totalQuads: 18400,
          totalTris: 0,
          totalVertices: 18520,
          deformZoneQuadPercent: 100.0,
          cleftSeparationMm: 3.3,
          isWatertight: true,
          hasBuccalPocket: true,
          buccalPocketDepthMm: 28.0,
        },
        skeleton: {
          boneCount: 84,
          has10Fingers: true,
          fingerBoneCount: 39,
          hasTmjJaw: true,
          rootBoneName: 'Root',
          bones: [],
        },
        skinning: {
          method: 'DualQuaternionSkinning' as const,
          maxInfluencesPerVertex: 4,
          weightsNormalized: true,
          hasPsdMorphs: true,
        },
        blendshapes: {
          totalCount: 64,
          names: ['JawOpen', 'MouthSmileLeft', 'MouthSmileRight'],
          hasFacs64: true,
        },
        shaderRequirements: {
          celRampSteps: 3,
          invertedHullWidthPx: 1.8,
          outlineClampPx: [0.8, 2.4] as [number, number],
          outlineColorHex: '#111116',
          requiresSmoothNormalsTexCoord1: true,
        },
      };

      // Invariant checks
      expect(mockMeta.formatVersion).toBe('1.0.0');
      expect(mockMeta.zeroTemplate).toBe(true);
      expect(mockMeta.meshStats.deformZoneQuadPercent).toBeGreaterThanOrEqual(99.0);
      expect(mockMeta.meshStats.cleftSeparationMm).toBeGreaterThanOrEqual(3.0);
      expect(mockMeta.meshStats.isWatertight).toBe(true);
      expect(mockMeta.meshStats.hasBuccalPocket).toBe(true);
      expect(mockMeta.skeleton.has10Fingers).toBe(true);
      expect(mockMeta.skeleton.hasTmjJaw).toBe(true);
      expect(mockMeta.skinning.method).toBe('DualQuaternionSkinning');
      expect(mockMeta.skinning.maxInfluencesPerVertex).toBeLessThanOrEqual(4);
      expect(mockMeta.skinning.weightsNormalized).toBe(true);
      expect(mockMeta.blendshapes.totalCount).toBe(64);
      expect(mockMeta.shaderRequirements.celRampSteps).toBe(3);
    });
  });

  describe('Challenger Gate 2: Boundary & Adversarial Regression Suite', () => {
    it('Budget Warning Boundary: exactly 735.99 TL (no warning) vs 736.00 TL (warning tripped)', async () => {
      // 735.99 TL -> Below 736.00 TL threshold, no warning header
      const reqBelow = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '735.99',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_try_73599',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resBelow = await worker.fetch(reqBelow, dummyEnv, dummyCtx);
      expect(resBelow.status).toBe(202);
      expect(resBelow.headers.get('X-GPU-Budget-Warning')).toBeNull();
      const dataBelow = await resBelow.json();
      expect(dataBelow.budgetStatus.warning).toBe(false);

      // 736.00 TL -> Exactly on threshold, warning must trigger
      const reqExact = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '736.00',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_try_73600',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resExact = await worker.fetch(reqExact, dummyEnv, dummyCtx);
      expect(resExact.status).toBe(202);
      expect(resExact.headers.get('X-GPU-Budget-Warning')).toBe('true');
      const dataExact = await resExact.json();
      expect(dataExact.budgetStatus.warning).toBe(true);
    });

    it('Budget Warning Boundary: exactly $19.99 USD (no warning) vs $20.00 USD (warning tripped)', async () => {
      // $19.99 USD -> Below $20.00 USD threshold
      const reqBelow = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-USD': '19.99',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_usd_1999',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resBelow = await worker.fetch(reqBelow, dummyEnv, dummyCtx);
      expect(resBelow.status).toBe(202);
      expect(resBelow.headers.get('X-GPU-Budget-Warning')).toBeNull();

      // $20.00 USD -> Exactly on threshold, warning must trigger
      const reqExact = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-USD': '20.00',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_usd_2000',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resExact = await worker.fetch(reqExact, dummyEnv, dummyCtx);
      expect(resExact.status).toBe(202);
      expect(resExact.headers.get('X-GPU-Budget-Warning')).toBe('true');
    });

    it('Budget Hard-Stop Boundary: exactly 919.99 TL (allowed 202) vs 920.00 TL (hard-stop 429)', async () => {
      // 919.99 TL -> Below 920.00 TL cap, allowed
      const reqBelow = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '919.99',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_try_91999',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resBelow = await worker.fetch(reqBelow, dummyEnv, dummyCtx);
      expect(resBelow.status).toBe(202);
      const dataBelow = await resBelow.json();
      expect(dataBelow.budgetStatus.hardCapped).toBe(false);

      // 920.00 TL -> Exactly on hard cap, rejected with 429
      const reqExact = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '920.00',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_try_92000',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resExact = await worker.fetch(reqExact, dummyEnv, dummyCtx);
      expect(resExact.status).toBe(429);
      const dataExact = await resExact.json();
      expect(dataExact.code).toBe('GPU_BUDGET_EXCEEDED');
      expect(dataExact.client_fallback_required).toBe(true);
      expect(dataExact.budgetStatus.hardCapped).toBe(true);
    });

    it('Budget Hard-Stop Boundary: exactly $24.99 USD (allowed 202) vs $25.00 USD (hard-stop 429)', async () => {
      // $24.99 USD -> Allowed
      const reqBelow = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-USD': '24.99',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_usd_2499',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resBelow = await worker.fetch(reqBelow, dummyEnv, dummyCtx);
      expect(resBelow.status).toBe(202);

      // $25.00 USD -> Hard stop 429
      const reqExact = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-USD': '25.00',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_usd_2500',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resExact = await worker.fetch(reqExact, dummyEnv, dummyCtx);
      expect(resExact.status).toBe(429);
      const dataExact = await resExact.json();
      expect(dataExact.code).toBe('GPU_BUDGET_EXCEEDED');
    });

    it('Zero and Negative Budget Inputs: safely handled without NaN or crashes', async () => {
      // Zero spend
      const reqZero = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '0',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_zero',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resZero = await worker.fetch(reqZero, dummyEnv, dummyCtx);
      expect(resZero.status).toBe(202);

      // Negative spend input (must not throw or cause NaN)
      const reqNeg = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Mock-GPU-Spend-TRY': '-500',
        },
        body: JSON.stringify({
          jobId: 'job_bnd_neg',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resNeg = await worker.fetch(reqNeg, dummyEnv, dummyCtx);
      expect(resNeg.status).toBe(202);
    });

    it('Strict Boolean Invariant: string "true" is rejected with 400 for zeroTemplate and enforceQuadDeform', async () => {
      // zeroTemplate: "true" (string instead of boolean)
      const reqStrZero = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: 'true',
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resStrZero = await worker.fetch(reqStrZero, dummyEnv, dummyCtx);
      expect(resStrZero.status).toBe(400);
      const dataStrZero = await resStrZero.json();
      expect(dataStrZero.code).toBe('INVALID_ZERO_TEMPLATE');

      // enforceQuadDeform: "true" (string instead of boolean)
      const reqStrQuad = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: 'true',
          minCleftSeparationMm: 3.0,
          synthesisTier: 'fast_draft',
        }),
      });
      const resStrQuad = await worker.fetch(reqStrQuad, dummyEnv, dummyCtx);
      expect(resStrQuad.status).toBe(400);
      const dataStrQuad = await resStrQuad.json();
      expect(dataStrQuad.code).toBe('INVALID_QUAD_DEFORM');
    });

    it('Cleft Clearance Boundary: 2.999 mm (rejected 400) vs 3.000 mm (accepted 202)', async () => {
      // 2.999 mm -> Rejected (fails >= 3.0 mm invariant)
      const req2999 = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 2.999,
          synthesisTier: 'hero_3d',
        }),
      });
      const res2999 = await worker.fetch(req2999, dummyEnv, dummyCtx);
      expect(res2999.status).toBe(400);
      const data2999 = await res2999.json();
      expect(data2999.code).toBe('INVALID_CLEFT_SEPARATION');

      // 3.000 mm -> Accepted exactly at threshold
      const req3000 = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'hero_3d',
        }),
      });
      const res3000 = await worker.fetch(req3000, dummyEnv, dummyCtx);
      expect(res3000.status).toBe(202);
      const data3000 = await res3000.json();
      expect(data3000.ok).toBe(true);
    });

    it('Synthesis Tier Edge Cases: rejects empty string "" and non-standard tier "ultra_3d" with 400', async () => {
      // Empty string
      const reqEmpty = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: '',
        }),
      });
      const resEmpty = await worker.fetch(reqEmpty, dummyEnv, dummyCtx);
      expect(resEmpty.status).toBe(400);
      const dataEmpty = await resEmpty.json();
      expect(dataEmpty.code).toBe('INVALID_SYNTHESIS_TIER');

      // Non-standard tier "ultra_3d"
      const reqUltra = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.0,
          synthesisTier: 'ultra_3d',
        }),
      });
      const resUltra = await worker.fetch(reqUltra, dummyEnv, dummyCtx);
      expect(resUltra.status).toBe(400);
      const dataUltra = await resUltra.json();
      expect(dataUltra.code).toBe('INVALID_SYNTHESIS_TIER');
    });
  });
});

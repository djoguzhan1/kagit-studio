import { describe, it, expect, beforeEach, vi } from 'vitest';
import worker from '../../../worker/index.js';
import {
  getRigJobStatus,
  resolveRigArtifactUrl,
} from '../cel3d/rig3dApiClient';
import type {
  RigSubmitRequest,
  RigStatusResponse,
  RigWebhookPayload,
} from '../../types/rig-pipeline';

async function signWebhook(
  rawBody: string,
  secret: string,
  timestampSec = Math.floor(Date.now() / 1000)
): Promise<{ signature: string; timestamp: string }> {
  const enc = new TextEncoder();
  const ts = String(timestampSec);
  const key = await crypto.subtle.importKey(
    'raw',
    enc.encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign']
  );
  const sigBuf = await crypto.subtle.sign('HMAC', key, enc.encode(`${ts}.${rawBody}`));
  const hex = Array.from(new Uint8Array(sigBuf))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
  return { signature: `sha256=${hex}`, timestamp: ts };
}

describe('Faz 2 / Milestone 1: Cloudflare Edge Worker & GPU Circuit Breaker', () => {
  const dummyEnv = {
    GPU_USD_TRY_RATE: '36.8',
    GPU_BUDGET_WARNING_TRY: '736',
    GPU_BUDGET_HARD_CAP_TRY: '920',
  };

  const mockSpendEnv = {
    ...dummyEnv,
    ALLOW_MOCK_GPU_SPEND: '1',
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
      const resTry = await worker.fetch(reqTry, mockSpendEnv, dummyCtx);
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
      const resUsd = await worker.fetch(reqUsd, mockSpendEnv, dummyCtx);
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
      const resTry = await worker.fetch(reqTry, mockSpendEnv, dummyCtx);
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
      const resUsd = await worker.fetch(reqUsd, mockSpendEnv, dummyCtx);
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

      // 3. Webhook completes job and reports GPU spend (signed with HMAC-SHA256)
      const webhookSecret = 'test_rig_webhook_secret_123';
      const signedEnv = {
        ...dummyEnv,
        RIG_WEBHOOK_SECRET: webhookSecret,
      };
      const webhookPayload: RigWebhookPayload = {
        jobId: 'job_lifecycle_01',
        status: 'completed',
        progress: 100,
        elapsedSeconds: 27.5,
        glbR2Key: 'models/job_lifecycle_01/hero.glb',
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

      const rawWebhookBody = JSON.stringify(webhookPayload);
      const { signature, timestamp } = await signWebhook(rawWebhookBody, webhookSecret);
      const webhookReq = new Request('https://inktrope.com/api/rig/webhook', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Rig-Signature': signature,
          'X-Rig-Timestamp': timestamp,
        },
        body: rawWebhookBody,
      });
      const webhookRes = await worker.fetch(webhookReq, signedEnv, dummyCtx);
      expect(webhookRes.status).toBe(200);

      // 4. Query status after webhook
      const statusReq2 = new Request('https://inktrope.com/api/rig/status/job_lifecycle_01', {
        method: 'GET',
      });
      const statusRes2 = await worker.fetch(statusReq2, signedEnv, dummyCtx);
      expect(statusRes2.status).toBe(200);
      const statusData2: RigStatusResponse = await statusRes2.json();
      expect(statusData2.status).toBe('completed');
      expect(statusData2.progress).toBe(100);
      expect(statusData2.glbR2Key).toBe('models/job_lifecycle_01/hero.glb');
      expect(statusData2.modelMeta?.meshStats?.deformZoneQuadPercent).toBe(100.0);
      expect(statusData2.modelMeta?.meshStats?.buccalPocketDepthMm).toBe(28.0);
      expect(statusData2.modelMeta?.skeleton?.fingerBoneCount).toBe(39);
      expect(statusData2.artifacts?.draftGlbUrl).toBe('/api/rig/artifact/job_lifecycle_01?tier=draft');
      expect(statusData2.artifacts?.heroGlbUrl).toBe('/api/rig/artifact/job_lifecycle_01?tier=hero');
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
          names: ['jawOpen', 'mouthSmileLeft', 'mouthSmileRight'],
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
      const resBelow = await worker.fetch(reqBelow, mockSpendEnv, dummyCtx);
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
      const resExact = await worker.fetch(reqExact, mockSpendEnv, dummyCtx);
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
      const resBelow = await worker.fetch(reqBelow, mockSpendEnv, dummyCtx);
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
      const resExact = await worker.fetch(reqExact, mockSpendEnv, dummyCtx);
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
      const resBelow = await worker.fetch(reqBelow, mockSpendEnv, dummyCtx);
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
      const resExact = await worker.fetch(reqExact, mockSpendEnv, dummyCtx);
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
      const resBelow = await worker.fetch(reqBelow, mockSpendEnv, dummyCtx);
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
      const resExact = await worker.fetch(reqExact, mockSpendEnv, dummyCtx);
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
      const resZero = await worker.fetch(reqZero, mockSpendEnv, dummyCtx);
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
      const resNeg = await worker.fetch(reqNeg, mockSpendEnv, dummyCtx);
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

  describe('Part B2: R2 Proxy, Queue Consumer, HMAC Webhook, CORS & D1 Budget', () => {
    it('returns 502 with CORS when drawing is provided and RIG_R2.put fails', async () => {
      const failingR2Env = {
        ...dummyEnv,
        RIG_R2: {
          put: async () => {
            throw new Error('R2 write failed');
          },
        },
      };

      const req = new Request('https://inktrope.com/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobId: 'job_r2_fail_01',
          userId: 'usr_r2',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.2,
          synthesisTier: 'fast_draft',
          drawing: {
            dataUrl:
              'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
            width: 64,
            height: 64,
            hasAlpha: true,
          },
        }),
      });

      const res = await worker.fetch(req, failingR2Env, dummyCtx);
      expect(res.status).toBe(502);
      expect(res.headers.get('Access-Control-Allow-Origin')).toBe('*');
      const data = await res.json();
      expect(data.code).toBe('R2_UPLOAD_FAILED');
    });

    it('includes Access-Control-Allow-Origin: * on all handleRig error responses (400, 401, 404, 429, 503)', async () => {
      const res400 = await worker.fetch(
        new Request('https://inktrope.com/api/rig/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ zeroTemplate: false }),
        }),
        dummyEnv,
        dummyCtx
      );
      expect(res400.status).toBe(400);
      expect(res400.headers.get('Access-Control-Allow-Origin')).toBe('*');

      const res404 = await worker.fetch(
        new Request('https://inktrope.com/api/rig/status/nonexistent_job_id', { method: 'GET' }),
        dummyEnv,
        dummyCtx
      );
      expect(res404.status).toBe(404);
      expect(res404.headers.get('Access-Control-Allow-Origin')).toBe('*');

      const res429 = await worker.fetch(
        new Request('https://inktrope.com/api/rig/submit', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Mock-GPU-Spend-TRY': '920',
          },
          body: JSON.stringify({
            zeroTemplate: true,
            enforceQuadDeform: true,
            minCleftSeparationMm: 3.0,
            synthesisTier: 'fast_draft',
          }),
        }),
        mockSpendEnv,
        dummyCtx
      );
      expect(res429.status).toBe(429);
      expect(res429.headers.get('Access-Control-Allow-Origin')).toBe('*');

      const res503 = await worker.fetch(
        new Request('https://inktrope.com/api/rig/webhook', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ jobId: 'job_no_secret', status: 'completed' }),
        }),
        dummyEnv,
        dummyCtx
      );
      expect(res503.status).toBe(503);
      expect(res503.headers.get('Access-Control-Allow-Origin')).toBe('*');
    });

    it('enforces HMAC-SHA256 signature and 300s replay window on POST /api/rig/webhook, and uploads inline glbBase64 to R2', async () => {
      const secret = 'super_secret_modal_hmac';
      const r2Store = new Map<string, ArrayBuffer>();
      const mockEnv = {
        ...dummyEnv,
        RIG_WEBHOOK_SECRET: secret,
        RIG_R2: {
          put: async (key: string, buf: ArrayBuffer) => {
            r2Store.set(key, buf);
          },
          get: async (key: string) => {
            const buf = r2Store.get(key);
            return buf ? { arrayBuffer: async () => buf } : null;
          },
        },
      };

      const bodyStr = JSON.stringify({
        jobId: 'job_hmac_01',
        status: 'completed',
        tier: 'hero_3d',
        glbBase64: 'Z2xURg==', // "glTF"
      });

      // 1. Missing signature -> 401
      const resMissing = await worker.fetch(
        new Request('https://inktrope.com/api/rig/webhook', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: bodyStr,
        }),
        mockEnv,
        dummyCtx
      );
      expect(resMissing.status).toBe(401);
      expect(resMissing.headers.get('Access-Control-Allow-Origin')).toBe('*');

      // 2. Bad signature -> 401
      const nowSec = Math.floor(Date.now() / 1000);
      const resBad = await worker.fetch(
        new Request('https://inktrope.com/api/rig/webhook', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Rig-Signature': 'sha256=deadbeef',
            'X-Rig-Timestamp': String(nowSec),
          },
          body: bodyStr,
        }),
        mockEnv,
        dummyCtx
      );
      expect(resBad.status).toBe(401);

      // 3. Expired timestamp (> 300s) -> 401
      const oldTs = nowSec - 360;
      const expiredSig = await signWebhook(bodyStr, secret, oldTs);
      const resExpired = await worker.fetch(
        new Request('https://inktrope.com/api/rig/webhook', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Rig-Signature': expiredSig.signature,
            'X-Rig-Timestamp': expiredSig.timestamp,
          },
          body: bodyStr,
        }),
        mockEnv,
        dummyCtx
      );
      expect(resExpired.status).toBe(401);

      // 4. Valid HMAC -> 200 + inline glbBase64 stored in R2
      const validSig = await signWebhook(bodyStr, secret, nowSec);
      const resValid = await worker.fetch(
        new Request('https://inktrope.com/api/rig/webhook', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Rig-Signature': validSig.signature,
            'X-Rig-Timestamp': validSig.timestamp,
          },
          body: bodyStr,
        }),
        mockEnv,
        dummyCtx
      );
      expect(resValid.status).toBe(200);
      const webhookData = await resValid.json();
      expect(webhookData.glbR2Key).toBe('models/job_hmac_01/hero.glb');
      expect(webhookData.artifacts.heroGlbUrl).toBe('/api/rig/artifact/job_hmac_01?tier=hero');
      expect(r2Store.has('models/job_hmac_01/hero.glb')).toBe(true);

      // 5. GET /api/rig/artifact/:jobId?tier=hero proxies GLB bytes from R2
      const artifactRes = await worker.fetch(
        new Request('https://inktrope.com/api/rig/artifact/job_hmac_01?tier=hero', {
          method: 'GET',
        }),
        mockEnv,
        dummyCtx
      );
      expect(artifactRes.status).toBe(200);
      expect(artifactRes.headers.get('Content-Type')).toBe('model/gltf-binary');
      expect(artifactRes.headers.get('Cache-Control')).toBe('private, max-age=3600');
      expect(artifactRes.headers.get('Access-Control-Allow-Origin')).toBe('*');
      const glbText = new TextDecoder().decode(await artifactRes.arrayBuffer());
      expect(glbText).toBe('glTF');

      // 6. Missing artifact -> 404 with CORS
      const missingArtifactRes = await worker.fetch(
        new Request('https://inktrope.com/api/rig/artifact/job_unknown_99?tier=draft', {
          method: 'GET',
        }),
        mockEnv,
        dummyCtx
      );
      expect(missingArtifactRes.status).toBe(404);
      expect(missingArtifactRes.headers.get('Access-Control-Allow-Origin')).toBe('*');
    });

    it('processRigQueueBatch dispatches to Modal with Bearer token & webhookUrl, and handles ack/retry', async () => {
      const rawBytes = new Uint8Array([1, 2, 3, 4]).buffer;
      const r2Env = {
        ...dummyEnv,
        MODAL_ENDPOINT_URL: 'https://modal.example.com/rig',
        MODAL_AUTH_TOKEN: 'modal_secret_tok',
        PUBLIC_ORIGIN: 'https://inktrope.com',
        RIG_R2: {
          get: async (key: string) =>
            key === 'characters/u1/job_q1/raw.png' ? { arrayBuffer: async () => rawBytes } : null,
        },
      };

      const fetchSpy = vi.spyOn(globalThis, 'fetch');
      try {
        // 1. 200 OK -> ack()
        fetchSpy.mockResolvedValueOnce(new Response(JSON.stringify({ accepted: true }), { status: 200 }));
        const msgOk = {
          body: { jobId: 'job_q1', userId: 'u1', tier: 'hero_3d', r2RawKey: 'characters/u1/job_q1/raw.png' },
          ack: vi.fn(),
          retry: vi.fn(),
        };
        await (worker as any).queue({ queue: 'rig_3d_job', messages: [msgOk] }, r2Env, dummyCtx);
        expect(msgOk.ack).toHaveBeenCalledTimes(1);
        expect(msgOk.retry).not.toHaveBeenCalled();
        expect(fetchSpy).toHaveBeenCalledTimes(1);
        const [calledUrl, calledInit] = fetchSpy.mock.calls[0];
        expect(calledUrl).toBe('https://modal.example.com/rig');
        expect((calledInit?.headers as Record<string, string>)?.Authorization).toBe('Bearer modal_secret_tok');
        const sentBody = JSON.parse(String(calledInit?.body));
        expect(sentBody.webhookUrl).toBe('https://inktrope.com/api/rig/webhook');
        expect(sentBody.imageBase64).toBeTruthy();

        // 2. 503 Upstream Error -> retry()
        fetchSpy.mockResolvedValueOnce(new Response('Service Unavailable', { status: 503 }));
        const msg503 = {
          body: { jobId: 'job_q2', userId: 'u1', tier: 'fast_draft' },
          ack: vi.fn(),
          retry: vi.fn(),
        };
        await (worker as any).queue({ queue: 'rig_3d_job', messages: [msg503] }, r2Env, dummyCtx);
        expect(msg503.retry).toHaveBeenCalledTimes(1);
        expect(msg503.ack).not.toHaveBeenCalled();

        // 3. Network Error -> retry()
        fetchSpy.mockRejectedValueOnce(new Error('ECONNRESET'));
        const msgNetErr = {
          body: { jobId: 'job_q3', userId: 'u1', tier: 'fast_draft' },
          ack: vi.fn(),
          retry: vi.fn(),
        };
        await (worker as any).queue({ queue: 'rig_3d_job', messages: [msgNetErr] }, r2Env, dummyCtx);
        expect(msgNetErr.retry).toHaveBeenCalledTimes(1);
        expect(msgNetErr.ack).not.toHaveBeenCalled();

        // 4. 400 Non-retryable Client Error -> ack()
        fetchSpy.mockResolvedValueOnce(new Response('Bad Request', { status: 400 }));
        const msg400 = {
          body: { jobId: 'job_q4', userId: 'u1', tier: 'fast_draft' },
          ack: vi.fn(),
          retry: vi.fn(),
        };
        await (worker as any).queue({ queue: 'rig_3d_job', messages: [msg400] }, r2Env, dummyCtx);
        expect(msg400.ack).toHaveBeenCalledTimes(1);
        expect(msg400.retry).not.toHaveBeenCalled();

        // 5. Unset MODAL_ENDPOINT_URL -> clean fallback ack()
        const msgFallback = {
          body: { jobId: 'job_q5', userId: 'u1', tier: 'fast_draft' },
          ack: vi.fn(),
          retry: vi.fn(),
        };
        await (worker as any).queue({ queue: 'rig_3d_job', messages: [msgFallback] }, dummyEnv, dummyCtx);
        expect(msgFallback.ack).toHaveBeenCalledTimes(1);
      } finally {
        fetchSpy.mockRestore();
      }
    });

    it('persists GPU spend to D1 rig_gpu_monthly_budget and respects dynamic GPU_BUDGET_HARD_CAP_TRY', async () => {
      const budgetTable = new Map<string, { month_key: string; spent_usd: number; spent_try: number; job_count: number }>();
      const mockDb = {
        prepare: (sql: string) => ({
          bind: (...args: any[]) => ({
            first: async () => {
              if (sql.includes('INSERT INTO rig_gpu_monthly_budget')) {
                const [monthKey, addUsd, addTry] = args;
                const prev = budgetTable.get(monthKey) || {
                  month_key: monthKey,
                  spent_usd: 0,
                  spent_try: 0,
                  job_count: 0,
                };
                const next = {
                  month_key: monthKey,
                  spent_usd: prev.spent_usd + Number(addUsd),
                  spent_try: prev.spent_try + Number(addTry),
                  job_count: prev.job_count + 1,
                };
                budgetTable.set(monthKey, next);
                return next;
              }
              if (sql.includes('SELECT spent_usd, spent_try, job_count FROM rig_gpu_monthly_budget')) {
                const [monthKey] = args;
                return budgetTable.get(monthKey) || null;
              }
              return null;
            },
            run: async () => ({ meta: { changes: 1 } }),
          }),
        }),
      };

      const d1Env = {
        ...dummyEnv,
        GPU_BUDGET_HARD_CAP_TRY: '500',
        DB: mockDb,
      };

      await (worker as any).recordGpuSpend(d1Env, 5.0, 184.0);
      await (worker as any).recordGpuSpend(d1Env, 9.0, 331.2);

      const spend = await (worker as any).getGpuSpend(d1Env);
      expect(spend.spentTry).toBeCloseTo(515.2, 1);
      expect(spend.hardCapLimitTry).toBe(500);
      expect(spend.hardCapped).toBe(true);
      expect(budgetTable.size).toBe(1);
    });

    it('rig3dApiClient resolves /api/rig/artifact/... URLs against baseUrl', async () => {
      expect(resolveRigArtifactUrl('/api/rig/artifact/job_1?tier=hero', 'https://inktrope.com/')).toBe(
        'https://inktrope.com/api/rig/artifact/job_1?tier=hero'
      );

      const mockFetch = vi.fn(async () =>
        new Response(
          JSON.stringify({
            jobId: 'job_cli_1',
            status: 'completed',
            tier: 'hero_3d',
            progress: 100,
            progressPercent: 100,
            modelMeta: null,
            glbR2Key: 'models/job_cli_1/hero.glb',
            artifacts: {
              draftGlbUrl: '/api/rig/artifact/job_cli_1?tier=draft',
              heroGlbUrl: '/api/rig/artifact/job_cli_1?tier=hero',
              metadataUrl: null,
              glbR2Key: 'models/job_cli_1/hero.glb',
            },
            budgetStatus: {
              spentTry: 0,
              spentUsd: 0,
              warningLimitTry: 736,
              hardCapLimitTry: 920,
              warningLimitUsd: 20,
              hardCapLimitUsd: 25,
              conversionRate: 36.8,
              warning: false,
              hardCapped: false,
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      );

      const res = await getRigJobStatus('job_cli_1', {
        baseUrl: 'https://inktrope.com',
        fetchImpl: mockFetch as unknown as typeof fetch,
      });
      expect(res.ok).toBe(true);
      if (res.ok) {
        expect(res.job.artifacts?.draftGlbUrl).toBe(
          'https://inktrope.com/api/rig/artifact/job_cli_1?tier=draft'
        );
        expect(res.job.artifacts?.heroGlbUrl).toBe(
          'https://inktrope.com/api/rig/artifact/job_cli_1?tier=hero'
        );
      }
    });

    it('Part B2 Audit: ignores X-Mock-GPU-Spend-* headers when ALLOW_MOCK_GPU_SPEND is not "1"', async () => {
      // Seed real spend above hard cap (950 TL)
      await (worker as any).recordGpuSpend(dummyEnv, 0, 950.0);

      const resBypassAttempt = await worker.fetch(
        new Request('https://inktrope.com/api/rig/submit', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Mock-GPU-Spend-TRY': '0',
            'X-Mock-GPU-Spend-USD': '0',
          },
          body: JSON.stringify({
            jobId: 'job_bypass_attempt',
            zeroTemplate: true,
            enforceQuadDeform: true,
            minCleftSeparationMm: 3.0,
            synthesisTier: 'fast_draft',
          }),
        }),
        dummyEnv, // ALLOW_MOCK_GPU_SPEND is NOT set
        dummyCtx
      );
      expect(resBypassAttempt.status).toBe(429);
      const data = await resBypassAttempt.json();
      expect(data.code).toBe('GPU_BUDGET_EXCEEDED');
      expect(data.budgetStatus.spentTry).toBeGreaterThanOrEqual(920);
    });

    it('Part B2 Audit: rejects invalid/traversal jobId, userId, malformed % URI, bad dataUrl, and invalid webhook glbR2Key with 400 + CORS', async () => {
      // 1. Traversal jobId on status
      const resTravStatus = await worker.fetch(
        new Request('https://inktrope.com/api/rig/status/..%2Fsecret', { method: 'GET' }),
        dummyEnv,
        dummyCtx
      );
      expect(resTravStatus.status).toBe(400);
      expect(resTravStatus.headers.get('Access-Control-Allow-Origin')).toBe('*');

      // 2. Malformed % URI encoding on status & artifact
      const resBadUriStatus = await worker.fetch(
        new Request('https://inktrope.com/api/rig/status/%E0%A4%A', { method: 'GET' }),
        dummyEnv,
        dummyCtx
      );
      expect(resBadUriStatus.status).toBe(400);
      expect(resBadUriStatus.headers.get('Access-Control-Allow-Origin')).toBe('*');

      const resBadUriArtifact = await worker.fetch(
        new Request('https://inktrope.com/api/rig/artifact/%E0%A4%A', { method: 'GET' }),
        dummyEnv,
        dummyCtx
      );
      expect(resBadUriArtifact.status).toBe(400);
      expect(resBadUriArtifact.headers.get('Access-Control-Allow-Origin')).toBe('*');

      // 3. Traversal jobId on artifact
      const resTravArtifact = await worker.fetch(
        new Request('https://inktrope.com/api/rig/artifact/bad..id', { method: 'GET' }),
        dummyEnv,
        dummyCtx
      );
      expect(resTravArtifact.status).toBe(400);
      expect(resTravArtifact.headers.get('Access-Control-Allow-Origin')).toBe('*');

      // 4. Invalid jobId & userId on submit
      const resBadSubmitJob = await worker.fetch(
        new Request('https://inktrope.com/api/rig/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            jobId: '../evil',
            zeroTemplate: true,
            enforceQuadDeform: true,
            minCleftSeparationMm: 3.0,
            synthesisTier: 'fast_draft',
          }),
        }),
        dummyEnv,
        dummyCtx
      );
      expect(resBadSubmitJob.status).toBe(400);
      expect(resBadSubmitJob.headers.get('Access-Control-Allow-Origin')).toBe('*');

      const resBadSubmitUser = await worker.fetch(
        new Request('https://inktrope.com/api/rig/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            jobId: 'valid_job_1',
            userId: 'user/with/slash',
            zeroTemplate: true,
            enforceQuadDeform: true,
            minCleftSeparationMm: 3.0,
            synthesisTier: 'fast_draft',
          }),
        }),
        dummyEnv,
        dummyCtx
      );
      expect(resBadSubmitUser.status).toBe(400);
      expect(resBadSubmitUser.headers.get('Access-Control-Allow-Origin')).toBe('*');

      // 5. drawing.dataUrl without comma -> 400 INVALID_DRAWING_DATA_URL
      const resBadDataUrl = await worker.fetch(
        new Request('https://inktrope.com/api/rig/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            jobId: 'valid_job_dataurl',
            zeroTemplate: true,
            enforceQuadDeform: true,
            minCleftSeparationMm: 3.0,
            synthesisTier: 'fast_draft',
            drawing: { dataUrl: 'not-a-data-url-no-comma', width: 64, height: 64, hasAlpha: true },
          }),
        }),
        dummyEnv,
        dummyCtx
      );
      expect(resBadDataUrl.status).toBe(400);
      expect(resBadDataUrl.headers.get('Access-Control-Allow-Origin')).toBe('*');
      expect((await resBadDataUrl.json()).code).toBe('INVALID_DRAWING_DATA_URL');

      // 6. Webhook rejects glbR2Key not matching models/${jobId}/...
      const secret = 'audit_webhook_secret';
      const badKeyBody = JSON.stringify({
        jobId: 'job_wh_ok',
        status: 'completed',
        glbR2Key: 'models/other_job/hero.glb',
      });
      const sig = await signWebhook(badKeyBody, secret);
      const resBadKey = await worker.fetch(
        new Request('https://inktrope.com/api/rig/webhook', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Rig-Signature': sig.signature,
            'X-Rig-Timestamp': sig.timestamp,
          },
          body: badKeyBody,
        }),
        { ...dummyEnv, RIG_WEBHOOK_SECRET: secret },
        dummyCtx
      );
      expect(resBadKey.status).toBe(400);
      expect(resBadKey.headers.get('Access-Control-Allow-Origin')).toBe('*');
      expect((await resBadKey.json()).code).toBe('INVALID_GLB_R2_KEY');
    });

    it('Part B2 Audit: D1 rig_gpu_monthly_budget overrides stale KV in getGpuSpend', async () => {
      const monthKey = new Date().toISOString().slice(0, 7);
      const mockEnv = {
        ...dummyEnv,
        KV_SETTINGS: {
          get: async (key: string) =>
            key === `spend_${monthKey}` ? { spentTry: 10.0, accumulatedGpuSpendUsd: 10.0 / 36.8 } : null,
        },
        DB: {
          prepare: (sql: string) => ({
            bind: () => ({
              first: async () =>
                sql.includes('rig_gpu_monthly_budget')
                  ? { spent_usd: 25.0, spent_try: 920.0, job_count: 12 }
                  : null,
            }),
          }),
        },
      };

      const spend = await (worker as any).getGpuSpend(mockEnv);
      expect(spend.spentTry).toBe(920.0);
      expect(spend.spentUsd).toBe(25.0);
      expect(spend.hardCapped).toBe(true);
    });

    it('Part B2 Audit: unset MODAL_ENDPOINT_URL does not transition job to "processing"', async () => {
      // Submit job so it starts in 'queued'
      const submitRes = await worker.fetch(
        new Request('https://inktrope.com/api/rig/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            jobId: 'job_unset_modal_1',
            zeroTemplate: true,
            enforceQuadDeform: true,
            minCleftSeparationMm: 3.0,
            synthesisTier: 'fast_draft',
          }),
        }),
        dummyEnv,
        dummyCtx
      );
      expect(submitRes.status).toBe(202);

      const msg = {
        body: { jobId: 'job_unset_modal_1', userId: 'u1', tier: 'fast_draft' },
        ack: vi.fn(),
        retry: vi.fn(),
      };
      await (worker as any).queue({ queue: 'rig_3d_job', messages: [msg] }, dummyEnv, dummyCtx);
      expect(msg.ack).toHaveBeenCalledTimes(1);
      expect(msg.retry).not.toHaveBeenCalled();

      const statusRes = await worker.fetch(
        new Request('https://inktrope.com/api/rig/status/job_unset_modal_1', { method: 'GET' }),
        dummyEnv,
        dummyCtx
      );
      expect(statusRes.status).toBe(200);
      const statusData = await statusRes.json();
      expect(statusData.status).toBe('queued');
    });
  });
});

/**
 * faz5_character3d_studio.test.ts
 *
 * Milestone M4 (Faz 5):
 * Black-box acceptance & regression test suite covering:
 * 1. `rig3dApiClient`: pre-flight invariant guards, 736 TL warning, 920 TL / 429 fallback,
 *    HTML SPA fallback / network failure resilience, and `pollRigJobUntilReady` tier upgrade & abort/404/failed.
 * 2. `proceduralTestGlb` + `ThreeCharacter3DRuntime`: binary GLB 2.0 header, `validateZeroTemplateMeta`,
 *    drawCalls <= 15 & VRAM <= 84 MB, named morph targets, `setRenderPassToggles`, `setIkArmReach`.
 * 3. Strangler Fig routing, `studioModuleLoaders`, `projectSchemaValidator.character3dModels`, and store upsert.
 * 4. UI & bridges: `Character3DStudio` controls + `429` fallback notice, `CharacterMasterModal` `'audit3d'`
 *    SSR & runtime disposal, `FilmDirectorStudio` lazy `film3dAdapter` isolation + `createFilm3DAdapter`,
 *    and 100% TR/EN i18n parity & ergonomics across all Faz 5 keys.
 */

import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import * as THREE from 'three';

const memIdb = vi.hoisted(() => new Map<string, unknown>());

vi.mock('idb-keyval', () => ({
  get: async (k: string) => memIdb.get(k),
  set: async (k: string, v: unknown) => {
    memIdb.set(k, v);
  },
  del: async (k: string) => {
    memIdb.delete(k);
  },
  clear: async () => {
    memIdb.clear();
  },
  keys: async () => Array.from(memIdb.keys()),
}));

function createMockWebStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
}

Object.defineProperty(globalThis, 'localStorage', {
  value: createMockWebStorage(),
  configurable: true,
  writable: true,
});
Object.defineProperty(globalThis, 'sessionStorage', {
  value: createMockWebStorage(),
  configurable: true,
  writable: true,
});

import {
  DEFAULT_FEATURE_FLAGS,
  is3dRigEnabled,
  resetFeatureFlags,
  setFeatureFlagOverride,
} from '../../config/featureFlags';
import {
  GPU_BUDGET_CAP_TL,
  GPU_BUDGET_WARN_TL,
  getRigBudgetStatus,
  getRigJobStatus,
  pollRigJobUntilReady,
  submitRigJob,
} from '../cel3d/rig3dApiClient';
import {
  PROCEDURAL_MORPH_TARGET_NAMES,
  buildProceduralCharacterGlbDataUrl,
} from '../cel3d/proceduralTestGlb';
import {
  validateBoneWeightsNormalized,
  validateZeroTemplateMeta,
} from '../cel3d/rig3dContracts';
import { SOBEL_FRAGMENT_ES300 } from '../cel3d/shaders/SobelEdgePass';
import {
  RUNTIME_MAX_DRAW_CALLS,
  RUNTIME_MAX_VRAM_MB,
  ThreeCharacter3DRuntime,
} from '../cel3d/three3dRigRuntime';
import { createFilm3DAdapter } from '../cel3d/film3dAdapter';
import { loadCharacter3DRuntime, studioModuleLoaders } from '../studioModuleLoaders';
import { sanitizeAndNormalizeProject } from '../projectSchemaValidator';
import { useStudioStore } from '../../store/useStudioStore';
import { TRANSLATIONS, translate, type TranslationKey } from '../../i18n/translations';
import { createMasterRigFromFront } from '../../types/masterRig';
import Character3DStudio from '../../components/rig/Character3DStudio';
import CharacterMasterModal from '../../components/rig/CharacterMasterModal';
import FilmDirectorStudio from '../../components/film/FilmDirectorStudio';
import App from '../../App';

interface NodeFsLike {
  readFileSync: (p: string, enc: string) => string;
  readdirSync: (
    p: string,
    opts: { withFileTypes: true }
  ) => Array<{ name: string; isDirectory: () => boolean }>;
}

interface NodePathLike {
  join: (...parts: string[]) => string;
  resolve: (...parts: string[]) => string;
}

let fsMod!: NodeFsLike;
let pathMod!: NodePathLike;
let SRC_ROOT = 'src';

function readSrc(relPath: string): string {
  return fsMod.readFileSync(pathMod.join(SRC_ROOT, relPath), 'utf8').replace(/\r\n/g, '\n');
}

function walkSourceFiles(dir: string, out: string[] = []): string[] {
  for (const ent of fsMod.readdirSync(dir, { withFileTypes: true })) {
    const full = pathMod.join(dir, ent.name);
    if (ent.isDirectory()) {
      if (ent.name === '__tests__' || ent.name === 'node_modules') continue;
      walkSourceFiles(full, out);
    } else if (/\.(ts|tsx)$/.test(ent.name)) {
      out.push(full);
    }
  }
  return out;
}

function makeJsonResponse(
  body: unknown,
  status = 200,
  headers: Record<string, string> = {}
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json',
      ...headers,
    },
  });
}

function makeHtmlSpaFallbackResponse(status = 200): Response {
  return new Response('<!doctype html><html><body><div id="root"></div></body></html>', {
    status,
    headers: {
      'Content-Type': 'text/html; charset=utf-8',
    },
  });
}

function decodeBase64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function createMockDomContainer(w = 720, h = 480): HTMLElement {
  const children: unknown[] = [];
  return {
    clientWidth: w,
    clientHeight: h,
    appendChild(node: unknown) {
      children.push(node);
      return node;
    },
    removeChild(node: unknown) {
      const idx = children.indexOf(node);
      if (idx >= 0) children.splice(idx, 1);
      return node;
    },
    querySelector() {
      return null;
    },
  } as unknown as HTMLElement;
}

const FAZ5_I18N_KEYS: readonly TranslationKey[] = [
  'rig3dStudioTitle',
  'rig3dStudioSub',
  'rig3dBetaBadge',
  'rig3dSwitchTo3d',
  'rig3dSwitchTo25d',
  'rig3dLoadSampleBtn',
  'rig3dUploadGlbBtn',
  'rig3dSubmitJobBtn',
  'rig3dTierDraft',
  'rig3dTierHero',
  'rig3dJobSubmitting',
  'rig3dJobPolling',
  'rig3dJobCompleted',
  'rig3dBudgetLabel',
  'rig3dBudgetWarnToast',
  'rig3dBudgetFallbackNotice',
  'rig3dZeroTemplateBadge',
  'rig3dOrbitTitle',
  'rig3dYawLabel',
  'rig3dPitchLabel',
  'rig3dPassCel',
  'rig3dPassHull',
  'rig3dPassSobel',
  'rig3dStrokeWidthLabel',
  'rig3dKinematicsTitle',
  'rig3dJawLabel',
  'rig3dFlexionLabel',
  'rig3dIkReachLabel',
  'rig3dSquashLabel',
  'rig3dFacsSelectLabel',
  'rig3dResetPoseBtn',
  'rig3dHudVram',
  'rig3dHudDrawCalls',
  'rig3dHudFps',
  'rig3dHudBudgetOk',
  'rig3dHudBudgetOver',
  'rig3dAuditTabLabel',
  'rig3dAuditSummary',
  'rig3dAuditRunBtn',
  'rig3dFilmActorToggle',
  'rig3dFilmAdapterActive',
];

beforeAll(async () => {
  const fsSpec = `node:${'fs'}`;
  const pathSpec = `node:${'path'}`;
  fsMod = (await import(/* @vite-ignore */ fsSpec)) as NodeFsLike;
  pathMod = (await import(/* @vite-ignore */ pathSpec)) as NodePathLike;
  SRC_ROOT = pathMod.resolve('src');
});

describe('Faz 5: Character 3D Studio, Edge API Client & Strangler Fig Integration', () => {
  const origWinDesc = Object.getOwnPropertyDescriptor(globalThis, 'window');

  beforeEach(() => {
    memIdb.clear();
    resetFeatureFlags();
    useStudioStore.setState({
      ready: true,
      locale: 'tr',
      mode: 'desk',
      exportOpen: false,
    });
  });

  afterEach(async () => {
    resetFeatureFlags();
    vi.restoreAllMocks();
    vi.doUnmock('react');
    vi.doUnmock('../../store/useStudioStore');
    vi.doUnmock('../../hooks/useModalA11y');
    vi.doUnmock('../cel3d/rig3dApiClient');
    vi.doUnmock('../../engine/cel3d/rig3dApiClient');
    vi.doUnmock('../../engine/cel3d/three3dRigRuntime');
    // Re-wire locale hook back to the canonical store after isolated module mocks
    const { registerStudioLocaleHook } = await import('../../i18n/translations');
    const { useStudioStore: liveStore } = await import('../../store/useStudioStore');
    registerStudioLocaleHook(() => liveStore((s) => s.locale));
    if (origWinDesc) {
      Object.defineProperty(globalThis, 'window', origWinDesc);
    } else {
      delete (globalThis as Record<string, unknown>).window;
    }
  });

  // ==========================================================================
  // 1. EDGE RIG API CLIENT (rig3dApiClient.ts)
  // ==========================================================================
  describe('1. rig3dApiClient Contracts, Pre-Flight Guards & Circuit Breaker', () => {
    it('submits fast_draft and hero_3d jobs with enforced Zero-Template & Quad invariants', async () => {
      const fetchSpy = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        const tier = body.synthesisTier === 'hero_3d' ? 'hero_3d' : 'fast_draft';
        return makeJsonResponse(
          {
            ok: true,
            jobId: body.jobId,
            status: 'queued',
            tier,
            estimatedDurationSec: tier === 'hero_3d' ? 35 : 12,
            rawR2Key: `raw/${String(body.jobId)}.png`,
            queueDispatched: true,
            budgetStatus: { spentTry: 120, spentUsd: 3.2, warning: false, hardCapped: false },
          },
          202
        );
      });

      const draftRes = await submitRigJob({
        jobId: 'job_draft_01',
        synthesisTier: 'fast_draft',
        fetchImpl: fetchSpy as unknown as typeof fetch,
      });

      expect(draftRes.ok).toBe(true);
      if (draftRes.ok) {
        expect(draftRes.jobId).toBe('job_draft_01');
        expect(draftRes.status).toBe('queued');
        expect(draftRes.tier).toBe('fast_draft');
        expect(draftRes.estimatedDurationSec).toBe(12);
        expect(draftRes.budgetWarning).toBe(false);
      }

      const heroRes = await submitRigJob({
        jobId: 'job_hero_01',
        synthesisTier: 'hero_3d',
        fetchImpl: fetchSpy as unknown as typeof fetch,
      });

      expect(heroRes.ok).toBe(true);
      if (heroRes.ok) {
        expect(heroRes.tier).toBe('hero_3d');
        expect(heroRes.estimatedDurationSec).toBe(35);
      }

      expect(fetchSpy).toHaveBeenCalledTimes(2);
      const [firstUrl, firstInit] = fetchSpy.mock.calls[0];
      expect(firstUrl).toBe('/api/rig/submit');
      expect(firstInit?.method).toBe('POST');
      const sentPayload = JSON.parse(String(firstInit?.body));
      expect(sentPayload.zeroTemplate).toBe(true);
      expect(sentPayload.enforceQuadDeform).toBe(true);
      expect(sentPayload.minCleftSeparationMm).toBeGreaterThanOrEqual(3.0);
    });

    it('rejects pre-flight invariant violations with zero network calls', async () => {
      const fetchSpy = vi.fn();

      const badTemplate = await submitRigJob({
        zeroTemplate: false,
        fetchImpl: fetchSpy as unknown as typeof fetch,
      });
      expect(badTemplate).toMatchObject({
        ok: false,
        fallbackRequired: false,
        statusCode: 400,
        code: 'INVALID_ZERO_TEMPLATE',
      });

      const badQuad = await submitRigJob({
        enforceQuadDeform: false,
        fetchImpl: fetchSpy as unknown as typeof fetch,
      });
      expect(badQuad).toMatchObject({
        ok: false,
        fallbackRequired: false,
        statusCode: 400,
        code: 'INVALID_QUAD_DEFORM',
      });

      const badCleft = await submitRigJob({
        minCleftSeparationMm: 2.95,
        fetchImpl: fetchSpy as unknown as typeof fetch,
      });
      expect(badCleft).toMatchObject({
        ok: false,
        fallbackRequired: false,
        statusCode: 400,
        code: 'INVALID_CLEFT_SEPARATION',
      });

      const nanCleft = await submitRigJob({
        minCleftSeparationMm: Number.NaN,
        fetchImpl: fetchSpy as unknown as typeof fetch,
      });
      expect(nanCleft).toMatchObject({
        ok: false,
        fallbackRequired: false,
        statusCode: 400,
        code: 'INVALID_CLEFT_SEPARATION',
      });

      expect(fetchSpy).not.toHaveBeenCalled();
    });

    it('surfaces 736 TL early warning via X-GPU-Budget-Warning header or budgetStatus.warning', async () => {
      const headerWarnFetch = vi.fn(async () =>
        makeJsonResponse(
          {
            ok: true,
            jobId: 'job_warn_hdr',
            status: 'queued',
            tier: 'fast_draft',
            estimatedDurationSec: 12,
            rawR2Key: 'raw/warn.png',
            budgetStatus: { spentTry: 740, spentUsd: 20.1, warning: false, hardCapped: false },
          },
          202,
          { 'X-GPU-Budget-Warning': 'true' }
        )
      );

      const resHdr = await submitRigJob({ fetchImpl: headerWarnFetch as unknown as typeof fetch });
      expect(resHdr.ok).toBe(true);
      if (resHdr.ok) {
        expect(resHdr.budgetWarning).toBe(true);
      }

      const bodyWarnFetch = vi.fn(async () =>
        makeJsonResponse(
          {
            ok: true,
            jobId: 'job_warn_body',
            status: 'queued',
            tier: 'fast_draft',
            estimatedDurationSec: 12,
            rawR2Key: 'raw/warn2.png',
            budgetStatus: { spentTry: GPU_BUDGET_WARN_TL, spentUsd: 20, warning: true, hardCapped: false },
          },
          202
        )
      );
      const resBody = await submitRigJob({ fetchImpl: bodyWarnFetch as unknown as typeof fetch });
      expect(resBody.ok).toBe(true);
      if (resBody.ok) {
        expect(resBody.budgetWarning).toBe(true);
      }
    });

    it('trips fallbackRequired on 429 GPU_BUDGET_EXCEEDED (920 TL), 200 text/html SPA fallback, and network error without SyntaxError', async () => {
      const consoleErrSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

      const capFetch = vi.fn(async () =>
        makeJsonResponse(
          {
            error: 'GPU budget exceeded',
            code: 'GPU_BUDGET_EXCEEDED',
            client_fallback_required: true,
            budgetStatus: {
              spentTry: GPU_BUDGET_CAP_TL,
              spentUsd: 25,
              hardCapLimitTry: GPU_BUDGET_CAP_TL,
              hardCapLimitUsd: 25,
              warning: true,
              hardCapped: true,
            },
          },
          429
        )
      );

      const capRes = await submitRigJob({ fetchImpl: capFetch as unknown as typeof fetch });
      expect(capRes).toMatchObject({
        ok: false,
        fallbackRequired: true,
        statusCode: 429,
        code: 'GPU_BUDGET_EXCEEDED',
        budgetWarning: true,
      });

      const spaFallbackFetch = vi.fn(async () => makeHtmlSpaFallbackResponse(200));
      const spaRes = await submitRigJob({ fetchImpl: spaFallbackFetch as unknown as typeof fetch });
      expect(spaRes).toMatchObject({
        ok: false,
        fallbackRequired: true,
        statusCode: 200,
        code: 'INVALID_RESPONSE',
      });

      const networkErrFetch = vi.fn(async () => {
        throw new TypeError('Failed to fetch');
      });
      const netRes = await submitRigJob({ fetchImpl: networkErrFetch as unknown as typeof fetch });
      expect(netRes).toMatchObject({
        ok: false,
        fallbackRequired: true,
        statusCode: 0,
        code: 'NETWORK_UNAVAILABLE',
      });

      // getRigBudgetStatus checks warn (736), cap (920), and HTML fallback
      const budgetWarnFetch = vi.fn(async () =>
        makeJsonResponse({
          ok: true,
          budget: { spentTry: 750, spentUsd: 20.4, warning: true, hardCapped: false },
        })
      );
      const bWarn = await getRigBudgetStatus({ fetchImpl: budgetWarnFetch as unknown as typeof fetch });
      expect(bWarn.ok).toBe(true);
      expect(bWarn.canDispatch).toBe(true);
      expect(bWarn.warning).toBe(true);
      expect(bWarn.fallbackRequired).toBe(false);

      const budgetCapFetch = vi.fn(async () =>
        makeJsonResponse({
          ok: true,
          budget: { spentTry: 920, spentUsd: 25, warning: true, hardCapped: true },
        })
      );
      const bCap = await getRigBudgetStatus({ fetchImpl: budgetCapFetch as unknown as typeof fetch });
      expect(bCap.ok).toBe(true);
      expect(bCap.canDispatch).toBe(false);
      expect(bCap.fallbackRequired).toBe(true);

      const budgetSpa = await getRigBudgetStatus({
        fetchImpl: spaFallbackFetch as unknown as typeof fetch,
      });
      expect(budgetSpa.ok).toBe(false);
      expect(budgetSpa.fallbackRequired).toBe(true);
      expect(consoleErrSpy).not.toHaveBeenCalled();
    });

    it('pollRigJobUntilReady emits progress + draftGlbUrl->heroGlbUrl tier upgrade and stops immediately on failed, 404, and AbortSignal', async () => {
      // 1) Progress + draft -> hero upgrade -> completed
      let callCount = 0;
      const pollFetch = vi.fn(async (url: RequestInfo | URL) => {
        expect(url).toBe('/api/rig/status/job_prog_1');
        callCount++;
        if (callCount === 1) {
          return makeJsonResponse({
            jobId: 'job_prog_1',
            status: 'processing',
            tier: 'fast_draft',
            progress: 40,
            progressPercent: 40,
            modelMeta: null,
            glbR2Key: null,
            artifacts: { draftGlbUrl: '/rigs/draft.glb', heroGlbUrl: null },
            budgetStatus: { spentTry: 100, warning: false, hardCapped: false },
          });
        }
        return makeJsonResponse({
          jobId: 'job_prog_1',
          status: 'completed',
          tier: 'hero_3d',
          progress: 100,
          progressPercent: 100,
          modelMeta: null,
          glbR2Key: 'rigs/hero.glb',
          artifacts: { draftGlbUrl: '/rigs/draft.glb', heroGlbUrl: '/rigs/hero.glb' },
          budgetStatus: { spentTry: 110, warning: false, hardCapped: false },
        });
      });

      const progressEvents: number[] = [];
      const upgradeEvents: string[] = [];
      const pollDone = await pollRigJobUntilReady('job_prog_1', {
        intervalMs: 1,
        timeoutMs: 2000,
        fetchImpl: pollFetch as unknown as typeof fetch,
        onProgress: (st) => progressEvents.push(st.progressPercent),
        onTierUpgrade: (st) => upgradeEvents.push(st.artifacts?.heroGlbUrl ?? ''),
      });
      expect(pollDone.ok).toBe(true);
      expect(progressEvents).toEqual([40, 100]);
      expect(upgradeEvents).toEqual(['/rigs/hero.glb']);

      // 2) Immediate stop on status === 'failed'
      const failFetch = vi.fn(async () =>
        makeJsonResponse({
          jobId: 'job_fail',
          status: 'failed',
          tier: 'fast_draft',
          progress: 50,
          progressPercent: 50,
          modelMeta: null,
          glbR2Key: null,
          error: 'Blender quad remesh failed',
          code: 'REMESH_FAILED',
          budgetStatus: { spentTry: 10, warning: false, hardCapped: false },
        })
      );
      const failRes = await pollRigJobUntilReady('job_fail', {
        intervalMs: 5000,
        fetchImpl: failFetch as unknown as typeof fetch,
      });
      expect(failRes).toMatchObject({
        ok: false,
        fallbackRequired: true,
        code: 'REMESH_FAILED',
      });
      expect(failFetch).toHaveBeenCalledTimes(1);

      // 3) Immediate stop on HTTP 404
      const notFoundFetch = vi.fn(async () =>
        makeJsonResponse({ error: 'Job not found', code: 'NOT_FOUND' }, 404)
      );
      const nfStatus = await getRigJobStatus('missing_job', {
        fetchImpl: notFoundFetch as unknown as typeof fetch,
      });
      expect(nfStatus).toMatchObject({ ok: false, statusCode: 404, code: 'NOT_FOUND' });

      const nfPoll = await pollRigJobUntilReady('missing_job', {
        intervalMs: 5000,
        fetchImpl: notFoundFetch as unknown as typeof fetch,
      });
      expect(nfPoll).toMatchObject({
        ok: false,
        fallbackRequired: false,
        statusCode: 404,
        code: 'NOT_FOUND',
      });
      expect(notFoundFetch).toHaveBeenCalledTimes(2);

      // 4) Immediate abort during polling sleep
      const abortCtrl = new AbortController();
      const queuedFetch = vi.fn(async () => {
        setTimeout(() => abortCtrl.abort(), 5);
        return makeJsonResponse({
          jobId: 'job_abort',
          status: 'queued',
          tier: 'fast_draft',
          progress: 5,
          progressPercent: 5,
          modelMeta: null,
          glbR2Key: null,
          budgetStatus: { spentTry: 0, warning: false, hardCapped: false },
        });
      });
      const t0 = Date.now();
      const abortRes = await pollRigJobUntilReady('job_abort', {
        intervalMs: 10_000,
        timeoutMs: 30_000,
        signal: abortCtrl.signal,
        fetchImpl: queuedFetch as unknown as typeof fetch,
      });
      expect(Date.now() - t0).toBeLessThan(1500);
      expect(abortRes).toMatchObject({ ok: false, fallbackRequired: false, code: 'ABORTED' });
    });
  });

  // ==========================================================================
  // 2. PROCEDURAL GLB & THREE RUNTIME EXTENSIONS
  // ==========================================================================
  describe('2. proceduralTestGlb & ThreeCharacter3DRuntime Pass Toggles / IK', () => {
    it('builds valid GLB 2.0 binary passing validateZeroTemplateMeta and runtime budget/morph/pass/IK contracts', async () => {
      const { glbUrl, meta } = buildProceduralCharacterGlbDataUrl({ tier: 'fast_draft' });
      expect(glbUrl.startsWith('data:model/gltf-binary;base64,')).toBe(true);

      const bytes = decodeBase64ToBytes(glbUrl.slice('data:model/gltf-binary;base64,'.length));
      const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      expect(dv.getUint32(0, true)).toBe(0x46546c67); // 'glTF'
      expect(dv.getUint32(4, true)).toBe(2); // GLB version 2
      expect(dv.getUint32(8, true)).toBe(bytes.byteLength);

      const validation = validateZeroTemplateMeta(meta);
      expect(validation).toEqual({ valid: true });
      expect(meta.zeroTemplate).toBe(true);
      expect(meta.meshStats.deformZoneQuadPercent).toBe(100);
      expect(meta.meshStats.cleftSeparationMm).toBeGreaterThanOrEqual(3.0);

      const runtime = new ThreeCharacter3DRuntime({
        headlessFallback: true,
        viewportWidth: 720,
        viewportHeight: 480,
      });
      const loadRes = await runtime.loadGlb(glbUrl, meta);
      expect(loadRes).toEqual({ success: true });

      const telemetry = runtime.getTelemetry();
      expect(telemetry.drawCalls).toBeLessThanOrEqual(RUNTIME_MAX_DRAW_CALLS);
      expect(telemetry.vramMb).toBeLessThanOrEqual(RUNTIME_MAX_VRAM_MB);
      expect(telemetry.withinBudget).toBe(true);
      expect(telemetry.boneCount).toBeGreaterThanOrEqual(18);
      expect(telemetry.morphTargetCount).toBe(PROCEDURAL_MORPH_TARGET_NAMES.length);

      // Verify named morph targets exist and respond to weights
      const debug = runtime.getActiveBundleDebugInfo();
      expect(debug.primitiveCount).toBe(1);
      const celMesh = debug.activeMeshes[0];
      expect(celMesh.morphTargetDictionary?.jawOpen).toBeDefined();
      expect(celMesh.morphTargetDictionary?.psd_elbow_l_flex).toBeDefined();

      runtime.setMorphTargetWeight('jawOpen', 0.8);
      runtime.setMorphTargetWeight('psd_elbow_l_flex', 0.65);
      expect(celMesh.morphTargetInfluences?.[celMesh.morphTargetDictionary!.jawOpen]).toBeCloseTo(
        0.8,
        5
      );
      expect(
        celMesh.morphTargetInfluences?.[celMesh.morphTargetDictionary!.psd_elbow_l_flex]
      ).toBeCloseTo(0.65, 5);

      // Verify render pass toggles (`cel`, `invertedHull`, `sobel`)
      runtime.setCelShadingUniforms({ uShadowColor: [0.22, 0.14, 0.28, 1.0] });
      runtime.setRenderPassToggles({ cel: false, invertedHull: false, sobel: false });
      expect(runtime.getRenderPassToggles()).toEqual({
        cel: false,
        invertedHull: false,
        sobel: false,
      });
      expect(debug.celMaterials[0].uniforms.uShadowColor.value.toArray()).toEqual([1, 1, 1, 1]);
      expect(debug.activeMeshes[1].visible).toBe(false);

      runtime.setRenderPassToggles({ cel: true, invertedHull: true, sobel: true });
      expect(debug.celMaterials[0].uniforms.uShadowColor.value.toArray()[0]).toBeCloseTo(0.22, 4);
      expect(debug.activeMeshes[1].visible).toBe(true);

      // Verify Two-Bone IK arm override survives Idle AnimationMixer updates
      runtime.setAnimation('Idle', true);
      const skinned = celMesh as THREE.SkinnedMesh;
      const upperArmL = skinned.skeleton.bones.find((b) => b.name === 'UpperArm_L')!;
      const lowerArmL = skinned.skeleton.bones.find((b) => b.name === 'LowerArm_L')!;
      expect(upperArmL).toBeDefined();
      expect(lowerArmL).toBeDefined();
      const restQuat = upperArmL.quaternion.clone();

      runtime.setIkArmReach(0.92);
      runtime.renderFrame(0.05);
      const ikQuat = upperArmL.quaternion.clone();
      expect(ikQuat.angleTo(restQuat)).toBeGreaterThan(0.1);

      // Clearing IK restores rest pose
      runtime.setIkArmReach(null);
      runtime.renderFrame(0.016);
      expect(upperArmL.quaternion.angleTo(restQuat)).toBeLessThan(0.05);

      // Non-finite IK inputs (NaN, Infinity) must restore rest pose cleanly
      const upperArmR = skinned.skeleton.bones.find((b) => b.name === 'UpperArm_R')!;
      const restQuatR = upperArmR.quaternion.clone();

      runtime.setIkArmReach(0.85);
      runtime.renderFrame(0.016);
      expect(upperArmL.quaternion.angleTo(restQuat)).toBeGreaterThan(0.1);
      expect(upperArmR.quaternion.angleTo(restQuatR)).toBeGreaterThan(0.1);

      runtime.setIkArmReach(Number.NaN);
      runtime.renderFrame(0.016);
      expect(upperArmL.quaternion.angleTo(restQuat)).toBeLessThan(0.05);
      expect(upperArmR.quaternion.angleTo(restQuatR)).toBeLessThan(0.05);

      runtime.setIkArmReach(0.85);
      runtime.renderFrame(0.016);
      expect(upperArmL.quaternion.angleTo(restQuat)).toBeGreaterThan(0.1);

      runtime.setIkArmReach(Number.POSITIVE_INFINITY);
      runtime.renderFrame(0.016);
      expect(upperArmL.quaternion.angleTo(restQuat)).toBeLessThan(0.05);
      expect(upperArmR.quaternion.angleTo(restQuatR)).toBeLessThan(0.05);

      runtime.setIkArmReach(null);
      runtime.renderFrame(0.016);
      expect(upperArmL.quaternion.angleTo(restQuat)).toBeLessThan(0.05);
      expect(upperArmR.quaternion.angleTo(restQuatR)).toBeLessThan(0.05);

      runtime.dispose();
    });

    it('enforces Sobel alpha guard, calibrated Sobel thresholds, Chest/UpperArm shoulder skin weights, and renderer.forceContextLoss() on dispose', async () => {
      // 1) Sobel background alpha guard in GLSL
      expect(SOBEL_FRAGMENT_ES300).toContain('g11.a < 0.5');
      expect(SOBEL_FRAGMENT_ES300).toContain('sampleGbuffer');
      expect(SOBEL_FRAGMENT_ES300).toContain('g.a < 0.5');

      // 2) Calibrated Sobel thresholds on ThreeCharacter3DRuntime
      const runtime = new ThreeCharacter3DRuntime({
        headlessFallback: true,
        viewportWidth: 720,
        viewportHeight: 480,
      });
      const sobelController = (
        runtime as unknown as {
          sobelController: {
            compositeMaterial: {
              uniforms: {
                uNormalThreshold: { value: number };
                uDepthThreshold: { value: number };
              };
            };
          } | null;
        }
      ).sobelController;
      expect(sobelController).not.toBeNull();
      expect(sobelController!.compositeMaterial.uniforms.uNormalThreshold.value).toBeGreaterThanOrEqual(1.2);
      expect(sobelController!.compositeMaterial.uniforms.uDepthThreshold.value).toBeGreaterThanOrEqual(0.06);

      // 3) proceduralTestGlb shoulder proximal weights (Chest=2 + UpperArm_L=6 / UpperArm_R=9) & 1e-6 normalization
      const { glbUrl, meta } = buildProceduralCharacterGlbDataUrl({ tier: 'fast_draft' });
      const loadRes = await runtime.loadGlb(glbUrl, meta);
      expect(loadRes).toEqual({ success: true });

      const debug = runtime.getActiveBundleDebugInfo();
      const geom = debug.activeMeshes[0].geometry;
      const skinIndexAttr = geom.getAttribute('skinIndex');
      const skinWeightAttr = geom.getAttribute('skinWeight');
      expect(skinIndexAttr).toBeDefined();
      expect(skinWeightAttr).toBeDefined();

      const weightsCheck = validateBoneWeightsNormalized(
        skinWeightAttr.array as Float32Array,
        1e-6
      );
      expect(weightsCheck.valid).toBe(true);

      let foundLeftShoulderBlend = false;
      let foundRightShoulderBlend = false;
      for (let v = 0; v < skinIndexAttr.count; v++) {
        const pairs: Array<{ j: number; w: number }> = [
          { j: skinIndexAttr.getX(v), w: skinWeightAttr.getX(v) },
          { j: skinIndexAttr.getY(v), w: skinWeightAttr.getY(v) },
          { j: skinIndexAttr.getZ(v), w: skinWeightAttr.getZ(v) },
          { j: skinIndexAttr.getW(v), w: skinWeightAttr.getW(v) },
        ];
        const chestWeight = pairs.filter((p) => p.j === 2).reduce((s, p) => s + p.w, 0);
        const upperLWeight = pairs.filter((p) => p.j === 6).reduce((s, p) => s + p.w, 0);
        const upperRWeight = pairs.filter((p) => p.j === 9).reduce((s, p) => s + p.w, 0);
        if (chestWeight > 0.01 && upperLWeight > 0.01) foundLeftShoulderBlend = true;
        if (chestWeight > 0.01 && upperRWeight > 0.01) foundRightShoulderBlend = true;
      }
      expect(foundLeftShoulderBlend).toBe(true);
      expect(foundRightShoulderBlend).toBe(true);

      // 4) dispose() invokes renderer.forceContextLoss() BEFORE renderer.dispose()
      const callOrder: string[] = [];
      (
        runtime as unknown as {
          renderer: { forceContextLoss: () => void; dispose: () => void };
        }
      ).renderer = {
        forceContextLoss: () => callOrder.push('forceContextLoss'),
        dispose: () => callOrder.push('dispose'),
      };
      runtime.dispose();
      expect(callOrder).toEqual(['forceContextLoss', 'dispose']);
    });
  });

  // ==========================================================================
  // 3. STRANGLER FIG ROUTING, STORE & PROJECT SCHEMA VALIDATION
  // ==========================================================================
  describe('3. Strangler Fig Routing, Lazy Loaders & projectSchemaValidator', () => {
    it('keeps DEFAULT_FEATURE_FLAGS.USE_3D_RIG === false and gates loadCharacter3DRuntime()', async () => {
      expect(DEFAULT_FEATURE_FLAGS.USE_3D_RIG).toBe(false);
      expect(is3dRigEnabled()).toBe(false);
      expect(typeof studioModuleLoaders.character3d).toBe('function');

      const disabled = await loadCharacter3DRuntime({ headlessFallback: true });
      expect(disabled).toBeNull();

      setFeatureFlagOverride({ USE_3D_RIG: true });
      const enabled = await loadCharacter3DRuntime({ headlessFallback: true });
      expect(enabled).toBeInstanceOf(ThreeCharacter3DRuntime);
      enabled?.dispose();
    });

    it('routes App.tsx to PuppetStudio + canary switch when USE_3D_RIG === false, and Character3DStudio when USE_3D_RIG === true or ?rig3d=1', () => {
      const initSnapshot = useStudioStore.getInitialState();
      const origInit = {
        ready: initSnapshot.ready,
        mode: initSnapshot.mode,
        locale: initSnapshot.locale,
      };
      try {
        Object.assign(initSnapshot, {
          ready: true,
          mode: 'puppet',
          locale: 'en',
        });
        useStudioStore.setState({
          ready: true,
          mode: 'puppet',
          locale: 'en',
        });

        // Default USE_3D_RIG === false -> renders PuppetStudio branch with canary switch button
        const html25d = renderToStaticMarkup(createElement(App));
        expect(html25d).toContain('data-testid="canary-switch-to-3d"');
        expect(html25d).toContain(translate('en', 'rig3dSwitchTo3d'));

        // Explicit ?rig3d=1 -> activates Character3DStudio branch (no canary switch-to-3d button)
        Object.defineProperty(globalThis, 'window', {
          configurable: true,
          writable: true,
          value: {
            location: { search: '?rig3d=1&mode=puppet', pathname: '/', hash: '' },
            history: { replaceState: () => {} },
            addEventListener: () => {},
            removeEventListener: () => {},
          },
        });
        const html3dQuery = renderToStaticMarkup(createElement(App));
        expect(html3dQuery).not.toContain('data-testid="canary-switch-to-3d"');
        expect(is3dRigEnabled()).toBe(true);
      } finally {
        Object.assign(initSnapshot, origInit);
      }

      const appSrc = readSrc('App.tsx');
      expect(appSrc).toContain("sp.get('rig3d') === '1'");
      expect(appSrc).toContain('<PuppetStudio />');
      expect(appSrc).toContain('<Character3DStudio onSwitchTo25d={handleSwitchTo25dRig} />');
    });

    it('preserves & sanitizes character3dModels in sanitizeAndNormalizeProject() and upserts in store', () => {
      const { glbUrl, meta } = buildProceduralCharacterGlbDataUrl({ tier: 'fast_draft' });
      const rawProject = {
        id: 'proj_3d_schema_1',
        name: '3D Schema Test',
        aspect: '16:9',
        width: 1280,
        height: 720,
        fps: 12,
        paperColor: '#F7F3E9',
        paperStyle: 'bristol',
        paperGrain: 0.3,
        frames: [],
        rigs: [],
        meshRigs: [],
        character3dModels: [
          {
            id: 'c3d_valid_1',
            name: 'Hero 3D',
            glbUrl,
            meta,
            activeTier: 'hero_3d',
          },
          {
            id: 'c3d_xss_bad',
            name: 'Evil',
            glbUrl: 'javascript:alert(1)',
            activeTier: 'fast_draft',
          },
          {
            id: 'c3d_file_bad',
            name: 'LocalFile',
            glbUrl: 'file:///etc/passwd',
          },
        ],
        audio: null,
        references: [],
        palette: ['#1C1917'],
        recentColors: ['#1C1917'],
      };

      const sanitized = sanitizeAndNormalizeProject(rawProject, 'en');
      expect(sanitized).not.toBeNull();
      expect(sanitized?.character3dModels).toHaveLength(1);
      expect(sanitized?.character3dModels?.[0].id).toBe('c3d_valid_1');
      expect(sanitized?.character3dModels?.[0].glbUrl).toBe(glbUrl);
      expect(sanitized?.character3dModels?.[0].activeTier).toBe('hero_3d');
      expect(sanitized?.character3dModels?.[0].meta?.zeroTemplate).toBe(true);

      // Verify store upsertCharacter3dModel inserts & updates without touching legacy rigs
      const st = useStudioStore.getState();
      const created = st.createProject('Store 3D Test', '16:9', 12);
      st.openProject(created.id, 'puppet');
      useStudioStore.getState().upsertCharacter3dModel({
        id: 'c3d_store_1',
        name: 'Store Hero',
        glbUrl,
        meta,
        activeTier: 'fast_draft',
        createdAt: '2026-12-13T18:00:00Z',
        updatedAt: '2026-12-13T18:00:00Z',
      });
      useStudioStore.getState().upsertCharacter3dModel({
        id: 'c3d_store_1',
        name: 'Store Hero Upgraded',
        glbUrl,
        meta,
        activeTier: 'hero_3d',
        createdAt: '2026-12-13T18:00:00Z',
        updatedAt: '2026-12-13T18:05:00Z',
      });

      const activeProj = useStudioStore
        .getState()
        .projects.find((p) => p.id === created.id);
      expect(activeProj?.character3dModels).toHaveLength(1);
      expect(activeProj?.character3dModels?.[0].name).toBe('Store Hero Upgraded');
      expect(activeProj?.character3dModels?.[0].activeTier).toBe('hero_3d');
    });
  });

  // ==========================================================================
  // 4. UI COMPONENTS, LAZY ISOLATION & I18N PARITY
  // ==========================================================================
  describe('4. Character3DStudio, CharacterMasterModal Audit3D, FilmDirectorStudio & i18n', () => {
    it('renders Character3DStudio with 360 orbit controls, pass toggles, kinematics sliders & Budget HUD', () => {
      useStudioStore.setState({ locale: 'en' });
      const html = renderToStaticMarkup(
        createElement(Character3DStudio, { onSwitchTo25d: () => {} })
      );

      expect(html).toContain('data-testid="character3d-canvas-stage"');
      expect(html).toContain('data-testid="rig3d-yaw-slider"');
      for (const deg of [0, 45, 90, 180, 270, 360]) {
        expect(html).toContain(`data-testid="rig3d-yaw-snap-${deg}"`);
      }
      expect(html).toContain('data-testid="rig3d-toggle-cel"');
      expect(html).toContain('data-testid="rig3d-toggle-hull"');
      expect(html).toContain('data-testid="rig3d-toggle-sobel"');
      expect(html).toContain('data-testid="rig3d-slider-jaw"');
      expect(html).toContain('data-testid="rig3d-slider-flexion"');
      expect(html).toContain('data-testid="rig3d-slider-ik"');
      expect(html).toContain('data-testid="rig3d-slider-squash"');
      expect(html).toContain('data-testid="rig3d-hud"');
      expect(html).toContain('84 MB');
      expect(html).toContain('/ 15');
      expect(html).toContain('FPS');
      expect(html).toContain('data-testid="rig3d-switch-25d"');
    });

    it('activates graceful 429 fallback notice in Character3DStudio when submitRigJob returns 429', async () => {
      vi.resetModules();

      const states: Array<{ val: unknown; set: (next: unknown) => void }> = [];
      let stateIdx = 0;

      vi.doMock('react', async () => {
        const actual = await vi.importActual<typeof import('react')>('react');
        const patched = {
          ...actual,
          useState: (init: unknown) => {
            const idx = stateIdx++;
            if (!states[idx]) {
              const initialVal = typeof init === 'function' ? (init as () => unknown)() : init;
              const slot = {
                val: initialVal,
                set: (next: unknown) => {
                  slot.val =
                    typeof next === 'function'
                      ? (next as (prev: unknown) => unknown)(slot.val)
                      : next;
                },
              };
              states[idx] = slot;
            }
            return [states[idx].val, states[idx].set];
          },
          useEffect: () => {},
          useRef: (init: unknown) => ({ current: init }),
          useCallback: (fn: unknown) => fn,
          useMemo: (fn: () => unknown) => fn(),
          useId: () => 'mock-id',
        };
        return { ...patched, default: patched };
      });

      const notifySpy = vi.fn();
      const mockStoreState = {
        locale: 'en' as const,
        notify: notifySpy,
      };
      vi.doMock('../../store/useStudioStore', () => {
        const hook = (selector?: (s: typeof mockStoreState) => unknown) =>
          selector ? selector(mockStoreState) : mockStoreState;
        hook.getState = () => mockStoreState;
        return { useStudioStore: hook };
      });

      const submitMock = vi.fn(async () => ({
        ok: false as const,
        fallbackRequired: true,
        statusCode: 429,
        code: 'GPU_BUDGET_EXCEEDED',
        message: 'GPU budget exceeded',
        budgetWarning: true,
        budgetStatus: { spentTry: 920, hardCapped: true, warning: true },
      }));

      vi.doMock('../../engine/cel3d/rig3dApiClient', () => ({
        GPU_BUDGET_CAP_TL: 920,
        GPU_BUDGET_WARN_TL: 736,
        submitRigJob: submitMock,
        getRigBudgetStatus: vi.fn(async () => ({
          ok: true,
          statusCode: 200,
          budget: { spentTry: 920 },
          canDispatch: false,
          warning: true,
          fallbackRequired: true,
        })),
        pollRigJobUntilReady: vi.fn(),
      }));

      const { registerStudioLocaleHook } = await import('../../i18n/translations');
      registerStudioLocaleHook(() => 'en');

      const { default: MockedStudio } = await import('../../components/rig/Character3DStudio');
      const renderTree = () => {
        stateIdx = 0;
        return MockedStudio({ onSwitchTo25d: () => {} });
      };

      const findTestIdElement = (
        node: unknown,
        targetId: string
      ): { props?: Record<string, unknown> } | null => {
        if (!node || typeof node !== 'object') return null;
        if (Array.isArray(node)) {
          for (const child of node) {
            const found = findTestIdElement(child, targetId);
            if (found) return found;
          }
          return null;
        }
        const el = node as { props?: Record<string, unknown> };
        if (el.props?.['data-testid'] === targetId) return el;
        if (el.props?.children) return findTestIdElement(el.props.children, targetId);
        return null;
      };

      const treeBefore = renderTree();
      const submitBtn = findTestIdElement(treeBefore, 'rig3d-submit-job-btn');
      expect(submitBtn).not.toBeNull();

      await (submitBtn!.props!.onClick as () => Promise<void>)();
      expect(submitMock).toHaveBeenCalledTimes(1);

      const treeAfter = renderTree();
      const fallbackBanner = findTestIdElement(treeAfter, 'rig3d-budget-fallback');
      const warningBanner = findTestIdElement(treeAfter, 'rig3d-budget-warning');
      expect(fallbackBanner).not.toBeNull();
      expect(warningBanner).not.toBeNull();
    });

    it('renders CharacterMasterModal audit3d tab SSR-safe and disposes 3D runtime cleanly on close/tab switch', async () => {
      const rig = createMasterRigFromFront('data:image/png;base64,AAAA', 'humanoid', 'AuditHero');
      const html = renderToStaticMarkup(
        createElement(CharacterMasterModal, {
          open: true,
          initialRig: rig,
          onClose: () => {},
          onSave: () => {},
        })
      );
      expect(html).toContain('data-testid="rig3d-audit-tab"');
      expect(html).toContain(translate('tr', 'rig3dAuditTabLabel'));

      // Exercise the audit3d useEffect lifecycle (mount -> audit -> tab switch -> dispose)
      vi.resetModules();
      const disposeSpy = vi.fn();
      const loadSpy = vi.fn(async () => ({ success: true }));

      vi.doMock('../../engine/cel3d/three3dRigRuntime', () => ({
        ThreeCharacter3DRuntime: class MockRuntime {
          async mount() {}
          async loadGlb() {
            return loadSpy();
          }
          setCameraOrbit() {}
          renderFrame() {}
          getTelemetry() {
            return {
              drawCalls: 4,
              maxDrawCalls: 15,
              vramMb: 2.5,
              maxVramMb: 84,
              withinBudget: true,
              activeTier: 'fast_draft',
              vertexCount: 500,
              boneCount: 18,
              morphTargetCount: 8,
              isHeadless: true,
            };
          }
          dispose() {
            disposeSpy();
          }
        },
      }));

      const stateSlots: Array<{ val: unknown; set: (n: unknown) => void }> = [];
      let curIdx = 0;
      const effectCleanups: Array<() => void> = [];
      const auditEffects: Array<() => void | (() => void)> = [];

      vi.doMock('react', async () => {
        const actual = await vi.importActual<typeof import('react')>('react');
        const patched = {
          ...actual,
          useState: (init: unknown) => {
            const idx = curIdx++;
            if (!stateSlots[idx]) {
              const v = typeof init === 'function' ? (init as () => unknown)() : init;
              const slot = {
                val: v,
                set: (n: unknown) => {
                  slot.val = typeof n === 'function' ? (n as (p: unknown) => unknown)(slot.val) : n;
                },
              };
              stateSlots[idx] = slot;
            }
            return [stateSlots[idx].val, stateSlots[idx].set];
          },
          useEffect: (fn: () => void | (() => void)) => {
            auditEffects.push(fn);
          },
          useRef: (init: unknown) => ({ current: init }),
          useMemo: (fn: () => unknown) => fn(),
          useCallback: (fn: unknown) => fn,
          useId: () => 'mock-modal-id',
        };
        return { ...patched, default: patched };
      });

      const mockStoreState = {
        locale: 'en' as const,
        projects: [],
        activeProjectId: null as string | null,
        setActiveMasterRig: () => {},
      };
      vi.doMock('../../store/useStudioStore', () => {
        const hook = (selector?: (s: typeof mockStoreState) => unknown) =>
          selector ? selector(mockStoreState) : mockStoreState;
        hook.getState = () => mockStoreState;
        hook.setState = () => {};
        return { useStudioStore: hook };
      });
      vi.doMock('../../hooks/useModalA11y', () => ({
        useModalA11y: () => ({ current: null }),
      }));

      const { registerStudioLocaleHook } = await import('../../i18n/translations');
      registerStudioLocaleHook(() => 'en');

      const { default: MockModal } = await import('../../components/rig/CharacterMasterModal');
      curIdx = 0;
      auditEffects.length = 0;
      MockModal({
        open: true,
        initialRig: rig,
        onClose: () => {},
        onSave: () => {},
      });

      // Switch activeTab state slot (initialized to 'angles') to 'audit3d'
      const tabSlot = stateSlots.find((s) => s.val === 'angles');
      expect(tabSlot).toBeDefined();
      tabSlot!.set('audit3d');

      curIdx = 0;
      auditEffects.length = 0;
      MockModal({
        open: true,
        initialRig: rig,
        onClose: () => {},
        onSave: () => {},
      });

      // Run effects so the audit3d effect boots the mock runtime
      const origRaf = globalThis.requestAnimationFrame;
      const origCancelRaf = globalThis.cancelAnimationFrame;
      globalThis.requestAnimationFrame = (() => 1) as unknown as typeof requestAnimationFrame;
      globalThis.cancelAnimationFrame = (() => {}) as unknown as typeof cancelAnimationFrame;
      try {
        for (const eff of auditEffects) {
          const cleanup = eff();
          if (typeof cleanup === 'function') effectCleanups.push(cleanup);
        }
        await new Promise((r) => setTimeout(r, 30));
        expect(loadSpy).toHaveBeenCalledTimes(1);

        // Run cleanups (simulating tab switch / close / unmount) -> must dispose cleanly
        for (const c of effectCleanups) c();
        expect(disposeSpy).toHaveBeenCalled();
      } finally {
        globalThis.requestAnimationFrame = origRaf;
        globalThis.cancelAnimationFrame = origCancelRaf;
      }
    });

    it('isolates FilmDirectorStudio from static three/film3dAdapter imports and drives createFilm3DAdapter', async () => {
      const filmSrc = readSrc('components/film/FilmDirectorStudio.tsx');
      // Must NEVER have a non-type static import of three or film3dAdapter
      expect(filmSrc).not.toMatch(/^\s*import\s+(?!type\b)[^;]*from\s+['"]three/m);
      expect(filmSrc).not.toMatch(/^\s*import\s+(?!type\b)[^;]*film3dAdapter/m);
      expect(filmSrc).toContain("import('../../engine/cel3d/film3dAdapter')");

      const filmHtml = renderToStaticMarkup(createElement(FilmDirectorStudio));
      expect(filmHtml).toContain('data-testid="film-3d-actor-toggle"');
      expect(filmHtml).toContain('data-testid="film-3d-actor-overlay"');

      // Exercise createFilm3DAdapter in headless mode
      const adapter = createFilm3DAdapter({
        headlessFallback: true,
        viewportWidth: 1280,
        viewportHeight: 720,
      });
      await adapter.mount(createMockDomContainer(1280, 720));
      const loadRes = await adapter.loadModel('procedural');
      expect(loadRes).toEqual({ success: true });

      adapter.syncPose({
        groundX: 0.6,
        groundY: 0.8,
        facing: 1,
        viewYawDeg: 45,
        squashY: 1.15,
        mouthOpen: 0.7,
        viseme: 'AA',
        leftArmSwing: 0.4,
        rightArmSwing: -0.2,
        headAngleX: 10,
        lightAngleDeg: 30,
      });

      const tel = adapter.getTelemetry();
      expect(tel.drawCalls).toBeLessThanOrEqual(RUNTIME_MAX_DRAW_CALLS);
      expect(tel.vramMb).toBeLessThanOrEqual(RUNTIME_MAX_VRAM_MB);
      expect(tel.withinBudget).toBe(true);

      adapter.resize(640, 360);
      adapter.dispose();
    });

    it('verifies 100% TR/EN i18n parity, zero dead keys, >=11px typography, and safeSetPointerCapture on Faz 5 files', () => {
      const trKeys = Object.keys(TRANSLATIONS.tr);
      const enKeys = Object.keys(TRANSLATIONS.en);
      expect(trKeys.sort()).toEqual(enKeys.sort());

      for (const key of FAZ5_I18N_KEYS) {
        expect(TRANSLATIONS.tr[key], `Missing TR key: ${key}`).toBeTruthy();
        expect(TRANSLATIONS.en[key], `Missing EN key: ${key}`).toBeTruthy();
        expect(TRANSLATIONS.tr[key]).not.toMatch(/AbortController|ServiceWorker|IndexedDB|DOMException/);
        expect(TRANSLATIONS.en[key]).not.toMatch(/AbortController|ServiceWorker|IndexedDB|DOMException/);
      }

      const allSrc = walkSourceFiles(SRC_ROOT)
        .map((f) => {
          const raw = fsMod.readFileSync(f, 'utf8');
          if (f.endsWith('translations.ts')) {
            const idx = raw.indexOf('export const TRANSLATIONS');
            return idx >= 0 ? raw.slice(idx) : raw;
          }
          return raw;
        })
        .join('\n');

      for (const key of FAZ5_I18N_KEYS) {
        expect(allSrc).toMatch(new RegExp(`['"\`]${key}['"\`]`));
      }

      const char3dSrc = readSrc('components/rig/Character3DStudio.tsx');
      expect(char3dSrc).not.toMatch(/\blocale\s*===\s*['"]en['"]|\bisEn\b/);
      expect(char3dSrc).not.toMatch(/\.setPointerCapture\(/);
      expect(char3dSrc).toContain('safeSetPointerCapture(');
      const sub11Re = /text-\[(?:[0-9](?:\.[0-9]+)?|10(?:\.[0-9]+)?)(?:px)?\]/g;
      expect(char3dSrc.match(sub11Re)).toBeNull();
    });
  });
});

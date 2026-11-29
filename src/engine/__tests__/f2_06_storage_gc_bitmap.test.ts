import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

type IdbOp = 'get' | 'set' | 'del' | 'clear' | 'keys';

const idbHarness = vi.hoisted(() => {
  const store = new Map<string, unknown>();
  let faultHook: ((op: IdbOp, key?: string, value?: unknown) => void) | null = null;
  return {
    store,
    setFaultHook(fn: ((op: IdbOp, key?: string, value?: unknown) => void) | null) {
      faultHook = fn;
    },
    invokeFault(op: IdbOp, key?: string, value?: unknown) {
      if (faultHook) {
        faultHook(op, key, value);
      }
    },
    reset() {
      store.clear();
      faultHook = null;
    },
  };
});

vi.mock('idb-keyval', () => ({
  get: async (k: string) => {
    idbHarness.invokeFault('get', k);
    return idbHarness.store.get(k);
  },
  set: async (k: string, v: unknown) => {
    idbHarness.invokeFault('set', k, v);
    idbHarness.store.set(k, v);
  },
  del: async (k: string) => {
    idbHarness.invokeFault('del', k);
    idbHarness.store.delete(k);
  },
  clear: async () => {
    idbHarness.invokeFault('clear');
    idbHarness.store.clear();
  },
  keys: async () => {
    idbHarness.invokeFault('keys');
    return Array.from(idbHarness.store.keys());
  },
}));

import {
  KeyedBitmapLeaseBag,
  clearSessionSecretsOnly,
  drainRamMirrorToIdb,
  getQuarantinedProjects,
  getStorageHealth,
  loadAllProjectsForScope,
  loadBlobForScope,
  resetStorageEngineForTests,
  saveAllProjectsForScope,
  saveBlobForExactScope,
  setActiveStorageScope,
  subscribeStorageHealth,
  sweepUnreferencedBlobs,
  withTransientBlobLease,
} from '../db';
import {
  partitionAndSanitizeProjects,
  sanitizeMasterRigDataUrls,
} from '../projectSchemaValidator';
import { StudioCanvasEngine } from '../canvasEngine';
import { scopeEpochGuard } from '../scopeEpochGuard';
import type {
  BrushSettings,
  CelFrame,
  FieldGuideConfig,
  OnionSkinConfig,
  StorageHealthSnapshot,
  StudioProject,
} from '../../types/studio';
import type { CharacterMasterRig } from '../../types/masterRig';
import { defaultViewAnchors } from '../../types/masterRig';

function createDomError(name: string, message: string): Error {
  const err = new Error(message);
  err.name = name;
  return err;
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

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

function makeProjectFixture(
  id: string,
  name: string,
  overrides: Partial<StudioProject> = {}
): StudioProject {
  const now = '2026-11-28T12:00:00.000Z';
  return {
    id,
    name,
    aspect: '16:9',
    width: 1280,
    height: 720,
    fps: 12,
    paperColor: '#F7F3E9',
    paperStyle: 'bristol',
    paperGrain: 0.3,
    frames: [
      {
        id: `${id}_f0`,
        hold: 1,
        thumbKey: null,
        layers: [
          {
            id: `${id}_l0`,
            name: 'Mürekkep',
            role: 'ink',
            visible: true,
            locked: false,
            opacity: 1,
            blendMode: 'multiply',
            blobKey: null,
          },
        ],
      },
    ],
    rigs: [],
    meshRigs: [],
    audio: null,
    references: [],
    palette: ['#1C1917', '#E54D2E'],
    createdAt: now,
    updatedAt: now,
    ...overrides,
  };
}

function make8BytePngDataUrl(): string {
  const png8 = bytesToBase64(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  return `data:image/png;base64,${png8}`;
}

function makeBombPngDataUrl(width: number, height: number): string {
  const buf = new ArrayBuffer(33);
  const u8 = new Uint8Array(buf);
  const view = new DataView(buf);
  u8.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  view.setUint32(8, 13, false);
  u8.set([0x49, 0x48, 0x44, 0x52], 12); // "IHDR"
  view.setUint32(16, width, false);
  view.setUint32(20, height, false);
  u8[24] = 8;
  u8[25] = 6;
  return `data:image/png;base64,${bytesToBase64(u8)}`;
}

describe('F2-06 QA-0 Adversarial Chaos Suite 1 — Storage Dual-Mode, Schema Quarantine, GC & Bitmap Leases', () => {
  const origSessionStorage = globalThis.sessionStorage;
  const origLocalStorage = globalThis.localStorage;
  const origCreateImageBitmap = globalThis.createImageBitmap;
  const origDocument = globalThis.document;
  const origRaf = globalThis.requestAnimationFrame;
  const origCaf = globalThis.cancelAnimationFrame;

  beforeEach(() => {
    idbHarness.reset();
    scopeEpochGuard.resetForTests('guest');
    resetStorageEngineForTests();
    Object.defineProperty(globalThis, 'sessionStorage', {
      value: createMockWebStorage(),
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'localStorage', {
      value: createMockWebStorage(),
      configurable: true,
      writable: true,
    });
  });

  afterEach(() => {
    idbHarness.reset();
    resetStorageEngineForTests();
    Object.defineProperty(globalThis, 'sessionStorage', {
      value: origSessionStorage,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'localStorage', {
      value: origLocalStorage,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'createImageBitmap', {
      value: origCreateImageBitmap,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'document', {
      value: origDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'requestAnimationFrame', {
      value: origRaf,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'cancelAnimationFrame', {
      value: origCaf,
      configurable: true,
      writable: true,
    });
  });

  it('1. survives IDB SecurityError / QuotaExceededError / AbortError with 0% data loss via RAM mirror & emits StorageHealthSnapshot', async () => {
    const snapshots: StorageHealthSnapshot[] = [];
    const unsub = subscribeStorageHealth((s) => snapshots.push(s));

    try {
      const scope = 'usr_chaos_1';
      setActiveStorageScope(scope);

      // Phase A: SecurityError on blob write & read -> RAM mirror serves exact bytes
      idbHarness.setFaultHook(() => {
        throw createDomError('SecurityError', 'Access to IndexedDB is denied in this context');
      });

      const payloadBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4, 99]);
      const savedKey = await saveBlobForExactScope(
        scope,
        new Blob([payloadBytes], { type: 'image/png' }),
        'blob_sec_1'
      );
      expect(savedKey).toBe('blob_sec_1');

      const healthAfterSecurity = getStorageHealth(scope);
      expect(healthAfterSecurity.mode).toBe('memory-fallback');
      expect(healthAfterSecurity.reason).toBe('security-restricted');
      expect(healthAfterSecurity.unsavedRamMirrorActive).toBe(true);
      expect(healthAfterSecurity.pendingBlobCount).toBe(1);

      const loadedFromMirror = await loadBlobForScope(scope, 'blob_sec_1');
      expect(loadedFromMirror).not.toBeNull();
      expect(new Uint8Array(await loadedFromMirror!.arrayBuffer())).toEqual(payloadBytes);

      // Phase B: QuotaExceededError on project save -> RAM mirror preserves project list
      idbHarness.setFaultHook((op) => {
        if (op === 'set') {
          throw createDomError('QuotaExceededError', 'The quota has been exceeded.');
        }
      });

      const proj = makeProjectFixture('prj_quota_1', 'Kota Test Defteri', {
        backgroundBlobKey: 'blob_sec_1',
      });
      await saveAllProjectsForScope(scope, [proj]);

      const healthAfterQuota = getStorageHealth(scope);
      expect(healthAfterQuota.mode).toBe('memory-fallback');
      expect(healthAfterQuota.reason).toBe('quota-exceeded');
      expect(healthAfterQuota.dirtyProjectCount).toBe(1);

      // Phase C: AbortError on IDB read -> unflushed RAM mirror STILL returns project with 0% loss (`VETO-S1-01`)
      idbHarness.setFaultHook(() => {
        throw createDomError('AbortError', 'Transaction aborted unexpectedly');
      });

      const loadedProjects = await loadAllProjectsForScope(scope);
      expect(loadedProjects).toHaveLength(1);
      expect(loadedProjects[0].id).toBe('prj_quota_1');
      expect(loadedProjects[0].backgroundBlobKey).toBe('blob_sec_1');

      expect(snapshots.some((s) => s.mode === 'memory-fallback')).toBe(true);
    } finally {
      unsub();
    }
  });

  it('2. drainRamMirrorToIdb keeps memory-fallback & dirty flags active if 2nd pending blob fails, and restores idb mode only when 100% drained (VETO-S1-02)', async () => {
    const scope = 'usr_drain';
    setActiveStorageScope(scope);

    // Force initial writes into RAM mirror
    idbHarness.setFaultHook(() => {
      throw createDomError('QuotaExceededError', 'Disk full');
    });

    const bytes1 = new Uint8Array([10, 20, 30, 40]);
    const bytes2 = new Uint8Array([50, 60, 70, 80, 90]);
    await saveBlobForExactScope(scope, new Blob([bytes1], { type: 'image/png' }), 'blob_d1');
    await saveBlobForExactScope(scope, new Blob([bytes2], { type: 'image/png' }), 'blob_d2');
    await saveAllProjectsForScope(scope, [makeProjectFixture('prj_d1', 'Drain Proj')]);

    expect(getStorageHealth(scope).pendingBlobCount).toBe(2);
    expect(getStorageHealth(scope).mode).toBe('memory-fallback');

    // Allow 1st blob write (`blob_d1`) to succeed, then fail on 2nd blob (`blob_d2`)!
    let setCallsDuringDrain = 0;
    idbHarness.setFaultHook((op) => {
      if (op === 'set') {
        setCallsDuringDrain += 1;
        if (setCallsDuringDrain >= 2) {
          throw createDomError('AbortError', 'Mid-drain transaction aborted on 2nd blob');
        }
      }
    });

    const partialDrainOk = await drainRamMirrorToIdb(scope);
    expect(partialDrainOk).toBe(false);

    // CRITICAL VETO-S1-02 invariant: mode MUST remain memory-fallback & unsavedRamMirrorActive MUST remain true!
    const midHealth = getStorageHealth(scope);
    expect(midHealth.mode).toBe('memory-fallback');
    expect(midHealth.unsavedRamMirrorActive).toBe(true);
    expect(midHealth.pendingBlobCount).toBe(1);
    expect(midHealth.dirtyProjectCount).toBe(1);

    // 2nd blob must still be intact in RAM mirror despite IDB not having it yet
    expect(idbHarness.store.has(`kagit:u:${scope}:blob:blob_d1`)).toBe(true);
    expect(idbHarness.store.has(`kagit:u:${scope}:blob:blob_d2`)).toBe(false);
    const stillReadable = await loadBlobForScope(scope, 'blob_d2');
    expect(new Uint8Array(await stillReadable!.arrayBuffer())).toEqual(bytes2);

    // Lift IDB fault -> full drain must flush remaining blob + project and return to healthy 'idb' mode
    idbHarness.setFaultHook(null);
    const fullDrainOk = await drainRamMirrorToIdb(scope);
    expect(fullDrainOk).toBe(true);

    const recoveredHealth = getStorageHealth(scope);
    expect(recoveredHealth.mode).toBe('idb');
    expect(recoveredHealth.reason).toBe('healthy');
    expect(recoveredHealth.unsavedRamMirrorActive).toBe(false);
    expect(recoveredHealth.pendingBlobCount).toBe(0);
    expect(recoveredHealth.dirtyProjectCount).toBe(0);

    expect(idbHarness.store.has(`kagit:u:${scope}:blob:blob_d2`)).toBe(true);
    const diskProjects = await loadAllProjectsForScope(scope);
    expect(diskProjects.map((p) => p.id)).toEqual(['prj_d1']);
  });

  it('3. partitionAndSanitizeProjects quarantines corrupt entries while preserving valid & 0-frame (frames: []) projects, and sanitizeMasterRigDataUrls strips SVG/HTTPS/pixel-bombs (VETO-S3-06, VETO-S2-08)', async () => {
    const validGood = makeProjectFixture('prj_valid_full', 'Sağlam Proje');
    const validZeroFrames: StudioProject = {
      ...makeProjectFixture('prj_zero_frames', 'Boş Defter'),
      frames: [],
      scenes: undefined,
    };
    const corruptEntry = {
      id: 'prj_corrupt_schema',
      name: 'Bozuk Şema',
      frames: 'NOT_AN_ARRAY_AT_ALL',
      nested: { layerBlobKey: 'blob_quarantine_protected' },
    };

    const partitioned = partitionAndSanitizeProjects([
      validGood,
      corruptEntry,
      validZeroFrames,
      'RAW_CORRUPT_STRING',
    ]);

    expect(partitioned.valid.map((p) => p.id)).toEqual(['prj_valid_full', 'prj_zero_frames']);
    expect(partitioned.valid.find((p) => p.id === 'prj_zero_frames')?.frames).toEqual([]);
    expect(partitioned.quarantined).toHaveLength(2);
    expect(partitioned.quarantined[0].id).toBe('prj_corrupt_schema');
    expect(partitioned.quarantined[0].extractedBlobKeys).toContain('blob_quarantine_protected');

    // Verify loadAllProjectsForScope records quarantine and protects quarantined blobs during GC
    const scope = 'usr_quarantine';
    idbHarness.store.set(`kagit:u:${scope}:projects:v1`, [validZeroFrames, corruptEntry]);
    await saveBlobForExactScope(
      scope,
      new Blob([new Uint8Array([1, 2, 3])], { type: 'image/png' }),
      'blob_quarantine_protected'
    );
    const loaded = await loadAllProjectsForScope(scope);
    expect(loaded.map((p) => p.id)).toEqual(['prj_zero_frames']);
    expect(getQuarantinedProjects(scope)).toHaveLength(1);

    const sweptWithQuarantine = await sweepUnreferencedBlobs(loaded, { scope });
    expect(sweptWithQuarantine).toBe(0);
    expect(await loadBlobForScope(scope, 'blob_quarantine_protected')).not.toBeNull();

    // Verify sanitizeMasterRigDataUrls strips SVG XSS, external HTTPS tracker, and >4096px raster bomb
    const validPngUrl = make8BytePngDataUrl();
    const svgDataUrl = `data:image/svg+xml;base64,${bytesToBase64(new TextEncoder().encode('<svg onload="alert(1)"/>'))}`;
    const bombPngUrl = makeBombPngDataUrl(8192, 8192);

    const dirtyRig = {
      id: 'rig_xss_test',
      name: 'Test Karakter',
      creatureClass: 'humanoid',
      sourceDataUrl: 'https://evil.tracker/p.png',
      sourceBlobKey: '../traversal/evil',
      updatedAt: Date.now(),
      views: {
        front: {
          angle: 'front',
          dataUrl: svgDataUrl,
          blobKey: 'blob_front_safe',
          source: 'original_drawing',
          anchors: defaultViewAnchors(),
          width: 512,
          height: 512,
          createdAt: Date.now(),
        },
        side: {
          angle: 'side',
          dataUrl: validPngUrl,
          blobKey: 'blob_side_safe',
          source: 'original_drawing',
          anchors: defaultViewAnchors(),
          width: 512,
          height: 512,
          createdAt: Date.now(),
        },
        back: {
          angle: 'back',
          dataUrl: bombPngUrl,
          source: 'original_drawing',
          anchors: defaultViewAnchors(),
          width: 99999,
          height: 99999,
          createdAt: Date.now(),
        },
      },
      faceSprites: {
        autoInkStyle: true,
        mouths: {
          closed: validPngUrl,
          A: svgDataUrl,
          O: 'https://evil.tracker/p.png',
        },
        eyes: {
          neutral: 'https://evil.tracker/p.png',
          happy: validPngUrl,
        },
        mouthBlobKeys: {
          closed: 'blob_mouth_closed',
          A: '../bad/key',
        },
        eyeBlobKeys: {
          happy: 'blob_eye_happy',
        },
      },
    } as unknown as CharacterMasterRig;

    const cleanRig = sanitizeMasterRigDataUrls(dirtyRig)!;
    expect(cleanRig).toBeDefined();
    expect((cleanRig as unknown as { sourceDataUrl?: string }).sourceDataUrl).toBeUndefined();
    expect((cleanRig as unknown as { sourceBlobKey?: string }).sourceBlobKey).toBeUndefined();
    expect(cleanRig.views.front?.dataUrl).toBe('');
    expect(cleanRig.views.front?.blobKey).toBe('blob_front_safe');
    expect(cleanRig.views.side?.dataUrl).toBe(validPngUrl);
    expect(cleanRig.views.back?.dataUrl).toBe('');
    expect(cleanRig.faceSprites?.mouths?.A).toBeUndefined();
    expect(cleanRig.faceSprites?.mouths?.O).toBeUndefined();
    expect(cleanRig.faceSprites?.mouths?.closed).toBe(validPngUrl);
    expect(cleanRig.faceSprites?.eyes?.neutral).toBeUndefined();
    expect(cleanRig.faceSprites?.eyes?.happy).toBe(validPngUrl);
    expect(cleanRig.faceSprites?.mouthBlobKeys?.closed).toBe('blob_mouth_closed');
    expect(cleanRig.faceSprites?.mouthBlobKeys?.A).toBeUndefined();
    expect(cleanRig.faceSprites?.eyeBlobKeys?.happy).toBe('blob_eye_happy');
  });

  it('4. sweepUnreferencedBlobs protects fg.actors[1].masterRig + extraProtectedKeys, and withTransientBlobLease rolls back newly created blobs on mid-pipeline throw', async () => {
    const scope = 'usr_gc_lease';
    setActiveStorageScope(scope);

    const protectedBlobIds = [
      'blob_actor0_src',
      'blob_actor1_view_front',
      'blob_actor1_view_threeq',
      'blob_actor1_mouth_O',
      'blob_actor1_eye_angry',
      'blob_undo_deleted_frame',
    ];
    const orphanBlobIds = ['blob_orphan_stale_1', 'blob_orphan_stale_2'];

    for (const key of [...protectedBlobIds, ...orphanBlobIds]) {
      await saveBlobForExactScope(
        scope,
        new Blob([new Uint8Array([key.length, 0xaa, 0x55])], { type: 'image/png' }),
        key
      );
    }

    const actor0 = {
      id: 'act_0',
      name: 'Başrol',
      sourceBlobKey: 'blob_actor0_src',
      sourceW: 512,
      sourceH: 512,
      styleDna: {
        palette: ['#1C1917'],
        inkColor: '#1C1917',
        accentColor: '#E54D2E',
        warmTemp: 0,
        contrast: 0.7,
        lineWeightPx: 3,
        styleTag: 'ink-watercolor' as const,
      },
      rigidHeadEndY: 0.35,
      secondaryPhysics: true,
      decomposed: null,
    };

    const actor1WithMasterRig = {
      ...actor0,
      id: 'act_1',
      name: 'İkinci Oyuncu',
      sourceBlobKey: null,
      masterRig: {
        id: 'mrig_cast_2',
        name: 'Yan Karakter 360',
        creatureClass: 'humanoid' as const,
        updatedAt: Date.now(),
        views: {
          front: {
            angle: 'front' as const,
            dataUrl: '',
            blobKey: 'blob_actor1_view_front',
            source: 'original_drawing' as const,
            anchors: defaultViewAnchors(),
            width: 512,
            height: 512,
            createdAt: Date.now(),
          },
          threeQuarter: {
            angle: 'threeQuarter' as const,
            dataUrl: '',
            blobKey: 'blob_actor1_view_threeq',
            source: 'original_drawing' as const,
            anchors: defaultViewAnchors(),
            width: 512,
            height: 512,
            createdAt: Date.now(),
          },
        },
        faceSprites: {
          autoInkStyle: true,
          mouthBlobKeys: { O: 'blob_actor1_mouth_O' },
          eyeBlobKeys: { angry: 'blob_actor1_eye_angry' },
        },
      },
    };

    const project = makeProjectFixture('prj_film_cast', 'Çoklu Oyuncu Sahnesi', {
      filmGraph: {
        version: '2.5d-v1',
        prompt: 'Test sahnesi',
        actor: actor0,
        actors: [actor0, actor1WithMasterRig],
        world: {
          presetId: 'cozy-desk',
          customBgBlobKey: null,
          decomposedBg: null,
          horizonY: 0.56,
          weather: 'clear',
          weatherIntensity: 0,
          windStrength: 0,
          timeOfDay: 'day',
          lightAngleDeg: 22,
        },
        shots: [],
        foleyEnabled: true,
        musicBedEnabled: false,
      } as unknown as StudioProject['filmGraph'],
    });

    const removedCount = await sweepUnreferencedBlobs([project], {
      scope,
      extraProtectedKeys: ['blob_undo_deleted_frame'],
    });
    expect(removedCount).toBe(2);

    for (const keepKey of protectedBlobIds) {
      expect(await loadBlobForScope(scope, keepKey)).not.toBeNull();
    }
    for (const goneKey of orphanBlobIds) {
      expect(await loadBlobForScope(scope, goneKey)).toBeNull();
    }

    // Multi-step `withTransientBlobLease`: protects blobs during mid-flight sweep, and deletes newly leased blobs on error!
    let leakedKeyA = '';
    let leakedKeyB = '';
    await expect(
      withTransientBlobLease(
        async (lease) => {
          leakedKeyA = await lease.saveLeasedBlob(
            new Blob([new Uint8Array([1, 2, 3, 4])], { type: 'image/png' }),
            'blob_transient_step1'
          );
          leakedKeyB = await lease.saveLeasedBlob(
            new Blob([new Uint8Array([5, 6, 7, 8])], { type: 'image/png' }),
            'blob_transient_step2'
          );
          // Concurrent GC while lease is active MUST NOT sweep leased blobs
          const midSweepRemoved = await sweepUnreferencedBlobs([project], {
            scope,
            extraProtectedKeys: ['blob_undo_deleted_frame'],
          });
          expect(midSweepRemoved).toBe(0);
          expect(await loadBlobForScope(scope, leakedKeyA)).not.toBeNull();

          throw new Error('Simulated multi-part rig decode failure at step 3');
        },
        { scope }
      )
    ).rejects.toThrow(/Simulated multi-part rig decode failure/);

    // Both transient blobs MUST be rolled back automatically, while pre-existing project blobs stay untouched!
    expect(await loadBlobForScope(scope, leakedKeyA)).toBeNull();
    expect(await loadBlobForScope(scope, leakedKeyB)).toBeNull();
    expect(await loadBlobForScope(scope, 'blob_actor1_view_front')).not.toBeNull();
  });

  it('5. clearSessionSecretsOnly wipes sessionStorage/localStorage BYOK key (U2-04) & KeyedBitmapLeaseBag closes released ImageBitmaps on retainOnlyKeys and dispose (VETO-S1-10)', async () => {
    const scope = 'usr_bitmap_bag';
    setActiveStorageScope(scope);

    sessionStorage.setItem('inktrope:byok-gemini-key', 'AIzaSy_SUPER_SECRET_SESSION');
    localStorage.setItem('inktrope:byok-gemini-key', 'AIzaSy_SUPER_SECRET_LOCAL');
    sessionStorage.setItem('kagit:session-seal:v1', scope);

    const closedBitmaps: string[] = [];
    let decodeSeq = 0;

    Object.defineProperty(globalThis, 'createImageBitmap', {
      value: vi.fn(async () => {
        const tag = `bmp_${++decodeSeq}`;
        return {
          width: 64,
          height: 64,
          close: vi.fn(() => {
            closedBitmaps.push(tag);
          }),
        } as unknown as ImageBitmap;
      }),
      configurable: true,
      writable: true,
    });

    await saveBlobForExactScope(scope, new Blob([new Uint8Array([1, 2, 3])], { type: 'image/png' }), 'k_keep');
    await saveBlobForExactScope(scope, new Blob([new Uint8Array([4, 5, 6])], { type: 'image/png' }), 'k_drop1');
    await saveBlobForExactScope(scope, new Blob([new Uint8Array([7, 8, 9])], { type: 'image/png' }), 'k_drop2');

    const bag = new KeyedBitmapLeaseBag({ detachedCloseDelayMs: 0 });
    const bmpKeepA = await bag.acquireKey('k_keep');
    const bmpKeepB = await bag.acquireKey('k_keep'); // Must deduplicate to exact same lease!
    const bmpDrop1 = await bag.acquireKey('k_drop1');
    const bmpDrop2 = await bag.acquireKey('k_drop2');

    expect(bmpKeepA).not.toBeNull();
    expect(bmpKeepA).toBe(bmpKeepB);
    expect(bmpDrop1).not.toBeNull();
    expect(bmpDrop2).not.toBeNull();
    expect(bag.size).toBe(3);
    expect(closedBitmaps).toHaveLength(0);

    // `retainOnlyKeys(['k_keep'])` must immediately release & close `k_drop1` (`bmp_2`) and `k_drop2` (`bmp_3`)
    bag.retainOnlyKeys(['k_keep']);
    expect(bag.size).toBe(1);
    expect(closedBitmaps).toEqual(['bmp_2', 'bmp_3']);

    // `clearSessionSecretsOnly` must wipe BYOK secrets in BOTH sessionStorage & localStorage AND dispose open bags!
    await clearSessionSecretsOnly({ nextScope: 'guest' });

    expect(sessionStorage.getItem('inktrope:byok-gemini-key')).toBeNull();
    expect(localStorage.getItem('inktrope:byok-gemini-key')).toBeNull();
    expect(sessionStorage.getItem('kagit:session-seal:v1')).toBeNull();
    expect(bag.isDisposed).toBe(true);
    expect(bag.size).toBe(0);
    expect(closedBitmaps).toEqual(['bmp_2', 'bmp_3', 'bmp_1']);
  });

  it('6. [DBT-KAPI2B-01] StudioCanvasEngine switches #001 -> #002 -> #001 -> #002 with multiply Mürekkep Onion-Skin under strict InvalidStateError 0-dim drawImage guard with 0 exceptions', async () => {
    const scope = 'guest';
    setActiveStorageScope(scope);

    const W = 64;
    const H = 64;

    class StrictPixelCanvas {
      private _w: number;
      private _h: number;
      public pixels: Uint8ClampedArray;
      private readonly ctxObj: Record<string, unknown>;

      constructor(w = W, h = H) {
        this._w = w;
        this._h = h;
        this.pixels = new Uint8ClampedArray(Math.max(1, w) * Math.max(1, h) * 4);
        this.ctxObj = this.createCtx();
      }

      get width(): number {
        return this._w;
      }
      set width(v: number) {
        this._w = v;
        this.pixels = new Uint8ClampedArray(Math.max(0, v) * Math.max(0, this._h) * 4);
      }
      get height(): number {
        return this._h;
      }
      set height(v: number) {
        this._h = v;
        this.pixels = new Uint8ClampedArray(Math.max(0, this._w) * Math.max(0, v) * 4);
      }

      getContext(kind: string): unknown {
        return kind === '2d' ? this.ctxObj : null;
      }

      private createCtx(): Record<string, unknown> {
        let globalAlpha = 1;
        let globalCompositeOperation = 'source-over';
        let fillStyle: unknown = '#000000';
        let strokeStyle: unknown = '#000000';
        let lineWidth = 1;
        const stateStack: Array<[number, string, unknown, unknown, number]> = [];

        return {
          canvas: this,
          get globalAlpha() {
            return globalAlpha;
          },
          set globalAlpha(v: number) {
            globalAlpha = v;
          },
          get globalCompositeOperation() {
            return globalCompositeOperation;
          },
          set globalCompositeOperation(v: string) {
            globalCompositeOperation = v;
          },
          get fillStyle() {
            return fillStyle;
          },
          set fillStyle(v: unknown) {
            fillStyle = v;
          },
          get strokeStyle() {
            return strokeStyle;
          },
          set strokeStyle(v: unknown) {
            strokeStyle = v;
          },
          get lineWidth() {
            return lineWidth;
          },
          set lineWidth(v: number) {
            lineWidth = v;
          },
          save: () => {
            stateStack.push([globalAlpha, globalCompositeOperation, fillStyle, strokeStyle, lineWidth]);
          },
          restore: () => {
            const top = stateStack.pop();
            if (top) {
              [globalAlpha, globalCompositeOperation, fillStyle, strokeStyle, lineWidth] = top;
            }
          },
          clearRect: () => {
            this.pixels.fill(0);
          },
          fillRect: () => {},
          strokeRect: () => {},
          beginPath: () => {},
          closePath: () => {},
          moveTo: () => {},
          lineTo: () => {},
          arc: () => {},
          ellipse: () => {},
          rect: () => {},
          roundRect: () => {},
          fill: () => {},
          stroke: () => {},
          clip: () => {},
          translate: () => {},
          rotate: () => {},
          scale: () => {},
          transform: () => {},
          setLineDash: () => {},
          fillText: () => {},
          measureText: (t: string) => ({ width: t.length * 6 }),
          createPattern: () => '#000000',
          createLinearGradient: () => ({ addColorStop: () => {} }),
          createRadialGradient: () => ({ addColorStop: () => {} }),
          createImageData: (cw: number, ch: number) => ({
            width: cw,
            height: ch,
            data: new Uint8ClampedArray(cw * ch * 4),
          }),
          getImageData: (_x: number, _y: number, cw: number, ch: number) => ({
            width: cw,
            height: ch,
            data:
              this.pixels.length === cw * ch * 4
                ? new Uint8ClampedArray(this.pixels)
                : new Uint8ClampedArray(cw * ch * 4),
          }),
          putImageData: (img: { data: Uint8ClampedArray }) => {
            if (img.data.length === this.pixels.length) {
              this.pixels.set(img.data);
            }
          },
          drawImage: (src: { width?: number; height?: number; pixels?: Uint8ClampedArray }) => {
            if (!src || (src.width ?? 0) <= 0 || (src.height ?? 0) <= 0) {
              throw new DOMException(
                "Failed to execute 'drawImage' on 'CanvasRenderingContext2D': The image argument is a canvas element with a width or height of 0.",
                'InvalidStateError'
              );
            }
            if (src.pixels && src.pixels.length === this.pixels.length) {
              this.pixels.set(src.pixels);
            }
          },
        };
      }
    }

    Object.defineProperty(globalThis, 'document', {
      value: {
        createElement: (tag: string) => {
          expect(tag).toBe('canvas');
          return new StrictPixelCanvas(W, H) as unknown as HTMLCanvasElement;
        },
      },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'requestAnimationFrame', {
      value: () => 1,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'cancelAnimationFrame', {
      value: () => {},
      configurable: true,
      writable: true,
    });

    // Build opaque scanned paper + dark ink Center bitmaps so `convertMultiplySourceToTransparentCanvas`
    // executes full luminance keying AND stores `clean` in `multiplyTransparentCache` WeakMap!
    const makeMultiplyBitmap = (inkR: number): ImageBitmap => {
      const px = new Uint8ClampedArray(W * H * 4);
      for (let i = 0; i < px.length; i += 4) {
        px[i] = 248;
        px[i + 1] = 245;
        px[i + 2] = 238;
        px[i + 3] = 255;
      }
      // Draw a solid dark ink block in the middle
      for (let y = 20; y < 44; y++) {
        for (let x = 20; x < 44; x++) {
          const o = (y * W + x) * 4;
          px[o] = inkR;
          px[o + 1] = 18;
          px[o + 2] = 16;
          px[o + 3] = 255;
        }
      }
      return {
        width: W,
        height: H,
        pixels: px,
        close: () => {},
      } as unknown as ImageBitmap;
    };

    const bmpMap: Record<number, ImageBitmap> = {
      1: makeMultiplyBitmap(22),
      2: makeMultiplyBitmap(35),
    };
    Object.defineProperty(globalThis, 'createImageBitmap', {
      value: vi.fn(async (blob: Blob) => {
        const marker = new Uint8Array(await blob.arrayBuffer())[0];
        return bmpMap[marker] ?? bmpMap[1];
      }),
      configurable: true,
      writable: true,
    });

    await saveBlobForExactScope(scope, new Blob([new Uint8Array([1, 9, 9])], { type: 'image/png' }), 'blob_f1_ink');
    await saveBlobForExactScope(scope, new Blob([new Uint8Array([2, 8, 8])], { type: 'image/png' }), 'blob_f2_ink');

    const frame1: CelFrame = {
      id: 'frame_001',
      hold: 1,
      thumbKey: null,
      layers: [
        {
          id: 'layer_ink_001',
          name: 'Mürekkep',
          role: 'ink',
          visible: true,
          locked: false,
          opacity: 1,
          blendMode: 'multiply',
          blobKey: 'blob_f1_ink',
        },
      ],
    };
    const frame2: CelFrame = {
      id: 'frame_002',
      hold: 1,
      thumbKey: null,
      layers: [
        {
          id: 'layer_ink_002',
          name: 'Mürekkep',
          role: 'ink',
          visible: true,
          locked: false,
          opacity: 1,
          blendMode: 'multiply',
          blobKey: 'blob_f2_ink',
        },
      ],
    };

    const brush: BrushSettings = {
      tool: 'gpen',
      shapeKind: 'line',
      color: '#1C1917',
      size: 6,
      opacity: 1,
      stabilizer: 0.4,
      pressureEnabled: true,
      palmRejection: false,
      symmetryX: false,
      bucketReferenceInk: true,
      bucketGapClose: 2,
    };
    const onion: OnionSkinConfig = {
      enabled: true,
      prevCount: 2,
      nextCount: 2,
      opacity: 0.38,
      colored: true,
    };
    const guides: FieldGuideConfig = {
      enabled: false,
      thirds: false,
      safeFrame: false,
      centerCross: false,
      underlay: 'none',
      underlayOpacity: 0.3,
      vp1: { x: 0.25, y: 0.5 },
      vp2: { x: 0.75, y: 0.5 },
    };

    const displayCanvas = document.createElement('canvas');
    const engine = new StudioCanvasEngine(displayCanvas, W, H, '#F7F3E9', brush, onion, guides);

    const hasLoadedInk = (layerId: string): boolean => {
      const lc = engine.getLayerCanvas(layerId) as unknown as StrictPixelCanvas | undefined;
      if (!lc || lc.width !== W || lc.height !== H) return false;
      const centerIdx = (32 * W + 32) * 4;
      return lc.pixels[centerIdx + 3] === 255 && lc.pixels[centerIdx] < 50;
    };

    try {
      // Hop 1: #001 active, #002 in nextFrames Onion-Skin
      await engine.loadFrame(frame1, 'layer_ink_001', [], [frame2], 0);
      engine.render();
      expect(engine.getLoadedFrameId()).toBe('frame_001');
      expect(hasLoadedInk('layer_ink_001')).toBe(true);

      // Hop 2: #001 -> #002 (#001 in prevFrames Onion-Skin)
      await engine.loadFrame(frame2, 'layer_ink_002', [frame1], [], 1);
      engine.render();
      expect(engine.getLoadedFrameId()).toBe('frame_002');
      expect(hasLoadedInk('layer_ink_002')).toBe(true);

      // Hop 3: #002 -> #001 (`multiplyTransparentCache` WeakMap hit on `frame2` MUST still have non-zero width/height!)
      await engine.loadFrame(frame1, 'layer_ink_001', [], [frame2], 0);
      engine.render();
      expect(engine.getLoadedFrameId()).toBe('frame_001');
      expect(hasLoadedInk('layer_ink_001')).toBe(true);

      // Hop 4: #001 -> #002 (`multiplyTransparentCache` WeakMap hit on `frame1` MUST still have non-zero width/height!)
      await engine.loadFrame(frame2, 'layer_ink_002', [frame1], [], 1);
      engine.render();
      expect(engine.getLoadedFrameId()).toBe('frame_002');
      expect(hasLoadedInk('layer_ink_002')).toBe(true);
    } finally {
      engine.dispose();
    }
  });
});

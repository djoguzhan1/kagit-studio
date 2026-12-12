import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const memIdb = vi.hoisted(() => new Map<string, unknown>());

vi.mock('idb-keyval', () => ({
  get: async (k: string) => memIdb.get(k),
  set: async (k: string, v: unknown) => {
    memIdb.set(k, v);
  },
  setMany: async (entries: [string, unknown][]) => {
    for (const [k, v] of entries) memIdb.set(k, v);
  },
  del: async (k: string) => {
    memIdb.delete(k);
  },
  delMany: async (keys: string[]) => {
    for (const k of keys) memIdb.delete(k);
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

function makePixelCanvas(w: number, h: number, paintStickman = false) {
  const buf = new Uint8ClampedArray(w * h * 4);
  if (paintStickman) {
    for (let y = Math.floor(h * 0.15); y <= Math.floor(h * 0.85); y++) {
      for (let x = Math.floor(w * 0.35); x <= Math.floor(w * 0.65); x++) {
        const o = (y * w + x) * 4;
        buf[o] = 24;
        buf[o + 1] = 22;
        buf[o + 2] = 20;
        buf[o + 3] = 255;
      }
    }
  }
  let cw = w;
  let ch = h;
  let currentBuf = buf;
  let lastFillText = '';
  const recordedFillTexts: string[] = [];

  const canvasObj = {
    get width() {
      return cw;
    },
    set width(v: number) {
      cw = Math.max(0, Math.floor(v));
      currentBuf = cw === 0 || ch === 0 ? new Uint8ClampedArray(0) : new Uint8ClampedArray(cw * ch * 4);
    },
    get height() {
      return ch;
    },
    set height(v: number) {
      ch = Math.max(0, Math.floor(v));
      currentBuf = cw === 0 || ch === 0 ? new Uint8ClampedArray(0) : new Uint8ClampedArray(cw * ch * 4);
    },
    getContext: () => ({
      save: () => {},
      restore: () => {},
      translate: () => {},
      rotate: () => {},
      scale: () => {},
      clearRect: () => currentBuf.fill(0),
      fillRect: () => {},
      beginPath: () => {},
      roundRect: () => {},
      rect: () => {},
      clip: () => {},
      arc: () => {},
      ellipse: () => {},
      moveTo: () => {},
      lineTo: () => {},
      quadraticCurveTo: () => {},
      bezierCurveTo: () => {},
      arcTo: () => {},
      closePath: () => {},
      setLineDash: () => {},
      strokeRect: () => {},
      stroke: () => {},
      fill: () => {},
      fillText: (txt: string) => {
        lastFillText = txt;
        recordedFillTexts.push(txt);
      },
      strokeText: () => {},
      measureText: (txt: string) => ({ width: (txt?.length || 1) * 7 }),
      createLinearGradient: () => ({ addColorStop: () => {} }),
      createRadialGradient: () => ({ addColorStop: () => {} }),
      drawImage: () => {},
      getImageData: (_x = 0, _y = 0, rw = cw, rh = ch) => ({
        width: rw,
        height: rh,
        data: currentBuf.length === rw * rh * 4 ? currentBuf : new Uint8ClampedArray(Math.max(1, rw) * Math.max(1, rh) * 4),
      }),
      createImageData: (rw: number, rh: number) => ({
        width: rw,
        height: rh,
        data: new Uint8ClampedArray(Math.max(1, rw) * Math.max(1, rh) * 4),
      }),
      putImageData: () => {},
    }),
    toBlob: (cb: (b: Blob | null) => void, mime = 'image/png') => {
      cb(new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4])], { type: mime }));
    },
    toDataURL: () => 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/',
    __getFillTexts: () => recordedFillTexts,
    __getLastFillText: () => lastFillText,
  };
  return canvasObj;
}

import {
  cancelPendingPersistenceTimers,
  hasPendingDeskSketch,
  hasProjectDrawableContent,
  hasNonStarterUserFrames,
  isStarterFrameSet,
  registerCanvasFlusher,
  registerPendingDeskSketchHandler,
  useStudioStore,
} from '../../store/useStudioStore';
import {
  loadAllProjectsForScope,
  loadLocalTombstones,
  markProjectDirtyInTab,
  resetStorageEngineForTests,
  saveAllProjectsForScope,
  saveBlobForExactScope,
  setActiveStorageScope,
} from '../db';
import {
  resetCloudSyncMemo,
  syncUserVault,
  type CloudUser,
} from '../cloudSync';
import {
  exportAnimatedGif,
  exportBeforeAfterReel,
  exportPngSequenceZip,
  exportPrintableFlipbookPdf,
  exportSpriteSheetZip,
  exportVideoWithAudio,
} from '../exportEngine';
import { createProjectShareLink } from '../portableVaultArchive';
import { encodeFramesToMp4WebCodecs } from '../videoExportEngine';
import {
  localizeAiHttpFailure,
  requestAiDirectedFilm,
  requestAiSideProfileGuide,
} from '../aiStudioClient';
import { createStarterFlipbookShellProject } from '../starterFlipbookShell';
import { hydrateStarterFlipbookProject } from '../starterFlipbook';
import { compileDirectorPromptToFilmGraph } from '../film25dEngine';
import { scopeEpochGuard } from '../scopeEpochGuard';
import { translate } from '../../i18n/translations';
import { createMasterRigFromFront } from '../../types/masterRig';
import worker from '../../../worker/index.js';
import type { StudioProject } from '../../types/studio';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function makeUserProject(id: string, name: string, blobKey: string | null = 'ink_blob_1'): StudioProject {
  const now = '2026-12-10T10:00:00.000Z';
  const scId = `${id}_sc0`;
  const frame = {
    id: `${id}_f0`,
    hold: 1,
    thumbKey: null,
    note: '',
    layers: [
      {
        id: `${id}_l0`,
        name: 'Mürekkep',
        role: 'ink' as const,
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'multiply' as const,
        blobKey,
      },
    ],
  };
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
    isUntouchedStarterDemo: false,
    frames: [frame],
    scenes: [
      {
        id: scId,
        name: 'Sahne 1',
        frames: [frame],
        backgroundBlobKey: null,
        backgroundParallax: 0.35,
        cameraKeyframes: [],
        atmosphere: 'none',
      },
    ],
    activeSceneId: scId,
    rigs: [],
    meshRigs: [],
    audio: null,
    references: [],
    palette: ['#1C1917', '#E54D2E'],
    createdAt: now,
    updatedAt: now,
  };
}

describe('Audit Track 3 — Store Desk/Multi-Scene Integrity, Cloud Sync Races, Empty Exports & AI Resilience', () => {
  const origDocument = globalThis.document;
  const origFetch = globalThis.fetch;
  const origVideoEncoder = (globalThis as Record<string, unknown>).VideoEncoder;
  const origVideoFrame = (globalThis as Record<string, unknown>).VideoFrame;
  const origEncodedVideoChunk = (globalThis as Record<string, unknown>).EncodedVideoChunk;
  const origImage = (globalThis as Record<string, unknown>).Image;

  const createdCanvases: Array<ReturnType<typeof makePixelCanvas>> = [];

  beforeEach(() => {
    createdCanvases.length = 0;
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
    registerPendingDeskSketchHandler(null);
    memIdb.clear();
    localStorage.clear();
    sessionStorage.clear();
    resetCloudSyncMemo();
    scopeEpochGuard.resetForTests('guest');
    resetStorageEngineForTests();
    setActiveStorageScope('guest');

    Object.defineProperty(globalThis, 'document', {
      value: {
        documentElement: {
          getAttribute: () => 'tr',
          setAttribute: () => {},
        },
        body: {
          appendChild: () => {},
          removeChild: () => {},
        },
        createElement: (tag: string) => {
          if (tag === 'a') {
            return {
              href: '',
              download: '',
              style: {},
              click: () => {},
              remove: () => {},
            };
          }
          expect(tag).toBe('canvas');
          const c = makePixelCanvas(128, 128, false);
          createdCanvases.push(c);
          return c;
        },
      },
      configurable: true,
      writable: true,
    });

    useStudioStore.setState({
      ready: true,
      mode: 'desk',
      locale: 'tr',
      cloudUser: null,
      cloudSyncStatus: 'guest',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      projects: [],
      activeProjectId: null,
      activeFrameIndex: 0,
      activeLayerId: null,
      activeMasterRig: null,
      loopRange: null,
      lastDeletedFrame: null,
      toast: null,
    });
  });

  afterEach(() => {
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
    registerPendingDeskSketchHandler(null);
    vi.useRealTimers();
    vi.restoreAllMocks();
    Object.defineProperty(globalThis, 'document', {
      value: origDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: origFetch,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoEncoder', {
      value: origVideoEncoder,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoFrame', {
      value: origVideoFrame,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'EncodedVideoChunk', {
      value: origEncodedVideoChunk,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'Image', {
      value: origImage,
      configurable: true,
      writable: true,
    });
  });

  it('1a. pending desk sketch bridge commits desk art before sample-demo check when setMode leaves desk', async () => {
    const starter = createStarterFlipbookShellProject();
    useStudioStore.setState({
      projects: [starter],
      activeProjectId: starter.id,
      mode: 'desk',
    });

    const spySamplePuppet = vi.spyOn(useStudioStore.getState(), 'openSampleMeshPuppetDemo');
    expect(hasPendingDeskSketch()).toBe(false);

    const sketchCanvas = makePixelCanvas(160, 160, true) as unknown as HTMLCanvasElement;
    const handlerCalls: string[] = [];
    registerPendingDeskSketchHandler(async (dest) => {
      handlerCalls.push(dest);
      await useStudioStore.getState().commitDeskSketchToStudio(sketchCanvas, 'puppet', 'Masa Çizimim');
      return true;
    });
    expect(hasPendingDeskSketch()).toBe(true);

    useStudioStore.getState().setMode('puppet');
    expect(useStudioStore.getState().mode).toBe('puppet');

    await vi.waitFor(() => {
      const p = useStudioStore.getState().projects.find((x) => x.name === 'Masa Çizimim');
      expect(p).toBeDefined();
      expect((p?.meshRigs ?? []).length).toBe(1);
    });

    expect(handlerCalls).toEqual(['puppet']);
    expect(spySamplePuppet).not.toHaveBeenCalled();
  });

  it('1b. setMode("puppet"|"film") protects drawn frames & activeMasterRig from Sample Baron overwrite', async () => {
    const userDraw = makeUserProject('prj_user_draw_guard', 'Çizim Defterim', 'blob_ink_1');
    useStudioStore.setState({
      projects: [userDraw],
      activeProjectId: userDraw.id,
      mode: 'draw',
    });

    const spySamplePuppet = vi.spyOn(useStudioStore.getState(), 'openSampleMeshPuppetDemo');
    const spySampleFilm = vi.spyOn(useStudioStore.getState(), 'openFilmDirectorDemo');

    useStudioStore.getState().setMode('puppet');
    useStudioStore.getState().setMode('film');
    await new Promise((r) => setTimeout(r, 20));

    expect(spySamplePuppet).not.toHaveBeenCalled();
    expect(spySampleFilm).not.toHaveBeenCalled();

    // Also guarded when activeMasterRig is set on an otherwise blank project
    const blank = useStudioStore.getState().createProject('Turnaround Proj', '16:9', 12);
    const master = createMasterRigFromFront('data:image/png;base64,AAAA', 'humanoid', 'Hero');
    useStudioStore.setState({
      activeProjectId: blank.id,
      activeMasterRig: master,
      mode: 'draw',
    });

    useStudioStore.getState().setMode('puppet');
    useStudioStore.getState().setMode('film');
    await new Promise((r) => setTimeout(r, 20));

    expect(spySamplePuppet).not.toHaveBeenCalled();
    expect(spySampleFilm).not.toHaveBeenCalled();
  });

  it('1c. commitDeskSketchToStudio preserves activeMasterRig and existing filmGraph shots/world', async () => {
    const master = createMasterRigFromFront('data:image/png;base64,AAAA', 'quadruped', 'Dört Ayaklı');
    master.views.side = {
      angle: 'side',
      source: 'original_drawing',
      dataUrl: 'data:image/png;base64,BBBB',
      width: 256,
      height: 256,
      anchors: master.views.front!.anchors,
      createdAt: Date.now(),
    };

    const starter = createStarterFlipbookShellProject();
    useStudioStore.setState({
      projects: [starter],
      activeProjectId: starter.id,
      activeMasterRig: master,
      mode: 'desk',
    });

    const sketchA = makePixelCanvas(160, 160, true) as unknown as HTMLCanvasElement;
    await useStudioStore.getState().commitDeskSketchToStudio(sketchA, 'puppet', 'Turnaround Kukla');
    const createdProj = useStudioStore.getState().projects.find((p) => p.name === 'Turnaround Kukla')!;
    expect(createdProj.masterRig?.id).toBe(master.id);
    expect(createdProj.masterRig?.views.side?.dataUrl).toBe('data:image/png;base64,BBBB');
    expect(createdProj.filmGraph?.actor.masterRig?.id).toBe(master.id);

    // Existing project with custom filmGraph shots & world -> destination 'film' preserves shots/world and replaces lead actor!
    const customGraph = compileDirectorPromptToFilmGraph('Gün batımı tepesinde koş.');
    customGraph.world = { ...customGraph.world, setId: 'moonlit-forest', weather: 'snow' };
    const existingShotId = customGraph.shots[0].id;
    const existingShotTitle = customGraph.shots[0].title;
    const existingProj: StudioProject = {
      ...makeUserProject('prj_existing_film', 'Özel Filmim', 'blob_draw_keep'),
      filmGraph: customGraph,
    };
    useStudioStore.setState({
      projects: [existingProj],
      activeProjectId: existingProj.id,
      activeMasterRig: master,
      mode: 'desk',
    });

    const sketchB = makePixelCanvas(160, 160, true) as unknown as HTMLCanvasElement;
    await useStudioStore.getState().commitDeskSketchToStudio(sketchB, 'film', 'Yeni Başrol');
    const updatedProj = useStudioStore.getState().projects.find((p) => p.id === existingProj.id)!;
    expect(updatedProj.filmGraph?.world.setId).toBe('moonlit-forest');
    expect(updatedProj.filmGraph?.world.weather).toBe('snow');
    expect(updatedProj.filmGraph?.shots).toHaveLength(customGraph.shots.length);
    expect(updatedProj.filmGraph?.shots[0].id).toBe(existingShotId);
    expect(updatedProj.filmGraph?.shots[0].title).toBe(existingShotTitle);
    expect(updatedProj.filmGraph?.actor.id).toBe(customGraph.actor.id);
    expect(updatedProj.filmGraph?.actor.name).toBe('Yeni Başrol');
    expect(updatedProj.filmGraph?.actor.sourceBlobKey).toBeTruthy();
    expect(updatedProj.masterRig?.id).toBe(master.id);
  });

  it('1d. isStarterFrameSet marks drawing on Frame 1 of default project (shell & hydrated) as user art immediately without renaming', async () => {
    const shell = createStarterFlipbookShellProject();
    expect(isStarterFrameSet(shell)).toBe(true);
    expect(hasNonStarterUserFrames(shell)).toBe(false);

    useStudioStore.setState({
      projects: [shell],
      activeProjectId: shell.id,
      activeFrameIndex: 0,
      activeLayerId: shell.frames[0].layers[2].id,
      mode: 'draw',
    });

    // Draw pixels on Frame 1 of cold starter shell (same millisecond, no rename!)
    useStudioStore
      .getState()
      .updateLayerBlobAndThumb(shell.frames[0].id, shell.frames[0].layers[2].id, 'user_blob_f0', 'user_thumb_f0');
    const afterShellDraw = useStudioStore.getState().projects[0];
    expect(afterShellDraw.name).toBe('Kağıt Uçak & Rüzgar');
    expect(isStarterFrameSet(afterShellDraw)).toBe(false);
    expect(hasNonStarterUserFrames(afterShellDraw)).toBe(true);

    // Also on a hydrated starter project: drawing on Frame 1 within same ms marks it as user art immediately!
    const hydrated = await hydrateStarterFlipbookProject(createStarterFlipbookShellProject());
    expect(isStarterFrameSet(hydrated)).toBe(true);
    useStudioStore.setState({ projects: [hydrated], activeProjectId: hydrated.id });
    useStudioStore
      .getState()
      .updateLayerBlobAndThumb(
        hydrated.frames[0].id,
        hydrated.frames[0].layers[2].id,
        'user_blob_after_hyd',
        'user_thumb_after_hyd'
      );
    const afterHydratedDraw = useStudioStore.getState().projects[0];
    expect(isStarterFrameSet(afterHydratedDraw)).toBe(false);
    expect(hasNonStarterUserFrames(afterHydratedDraw)).toBe(true);
  });

  it('2. multi-scene deleteFrame flushes canvas & clamps loopRange; undoDeleteFrame aborts honestly when scene deleted; deleteScene preserves active scene when deleting another scene', async () => {
    const proj = useStudioStore.getState().createProject('Multi Scene Integrity', '16:9', 12);
    await useStudioStore.getState().addFrameAfterCurrent(false);
    await useStudioStore.getState().addFrameAfterCurrent(false);
    const pWith3Frames = useStudioStore.getState().projects.find((x) => x.id === proj.id)!;
    const sc1Id = pWith3Frames.activeSceneId!;
    const frame1Id = pWith3Frames.frames[1].id;
    const frame1InkId = pWith3Frames.frames[1].layers.find((l) => l.role === 'ink')!.id;

    useStudioStore.getState().selectFrame(1);
    useStudioStore.getState().setLoopRange({ start: 1, end: 2 });

    // Register canvas flusher that writes newly flushed blob on frame 1 right before deletion
    let flushedCount = 0;
    registerCanvasFlusher(async () => {
      await new Promise((r) => setTimeout(r, 10));
      flushedCount += 1;
      useStudioStore
        .getState()
        .updateLayerBlobAndThumb(frame1Id, frame1InkId, 'flushed_blob_f1', 'flushed_thumb_f1');
    });

    await useStudioStore.getState().deleteFrame(1);
    expect(flushedCount).toBe(1);
    const afterDelState = useStudioStore.getState();
    expect(afterDelState.lastDeletedFrame?.sceneId).toBe(sc1Id);
    expect(afterDelState.lastDeletedFrame?.frame.layers.find((l) => l.id === frame1InkId)?.blobKey).toBe(
      'flushed_blob_f1'
    );
    expect(afterDelState.loopRange).toEqual({ start: 1, end: 1 });
    registerCanvasFlusher(null);

    // Add Scene 2 (becomes active), switch back to Scene 1, set activeFrameIndex=1 & loopRange={start:0,end:1}, then delete NON-active Scene 2!
    useStudioStore.getState().addScene('Sahne 2');
    const sc2Id = useStudioStore.getState().projects[0].activeSceneId!;
    useStudioStore.getState().selectScene(sc1Id);
    useStudioStore.getState().selectFrame(1);
    const keptLayerId = useStudioStore.getState().activeLayerId;
    useStudioStore.getState().setLoopRange({ start: 0, end: 1 });

    useStudioStore.getState().deleteScene(sc2Id);
    const afterNonActiveDelete = useStudioStore.getState();
    expect(afterNonActiveDelete.projects[0].activeSceneId).toBe(sc1Id);
    expect(afterNonActiveDelete.activeFrameIndex).toBe(1);
    expect(afterNonActiveDelete.activeLayerId).toBe(keptLayerId);
    expect(afterNonActiveDelete.loopRange).toEqual({ start: 0, end: 1 });

    // Re-add Scene 2, delete frame in Scene 1, switch to Scene 2, delete Scene 1, then call undoDeleteFrame -> MUST NOT update Scene 2 or claim restore!
    useStudioStore.getState().selectScene(sc1Id);
    await useStudioStore.getState().deleteFrame(0);
    expect(useStudioStore.getState().lastDeletedFrame?.sceneId).toBe(sc1Id);

    useStudioStore.getState().addScene('Sahne 2B');
    const sc2bId = useStudioStore.getState().projects[0].activeSceneId!;
    useStudioStore.getState().deleteScene(sc1Id);
    useStudioStore.setState({ toast: null });

    // Even if a stale lastDeletedFrame pointed to deleted sc1Id, undoDeleteFrame MUST abort honestly!
    useStudioStore.setState({
      lastDeletedFrame: {
        projectId: proj.id,
        sceneId: sc1Id,
        index: 0,
        frame: pWith3Frames.frames[0],
      },
    });
    useStudioStore.getState().undoDeleteFrame();

    const afterAbortedUndo = useStudioStore.getState();
    const sc2b = afterAbortedUndo.projects[0].scenes!.find((s) => s.id === sc2bId)!;
    expect(sc2b.frames).toHaveLength(1);
    expect(afterAbortedUndo.lastDeletedFrame).toBeNull();
    expect(afterAbortedUndo.toast?.message ?? '').not.toBe(translate('tr', 'xsheetFrameRestoredToast'));
  });

  it('3a-b. syncCloudNow enforces single-flight and preserves mid-sync drawing edits & newly created projects', async () => {
    const uid = 'usr_sync_race';
    const user: CloudUser = {
      id: uid,
      email: 'sync@kagit.studio',
      name: 'Sync Artist',
      avatarUrl: null,
      hasGoogle: false,
      hasPassword: true,
      createdAt: Date.now(),
    };
    scopeEpochGuard.advanceAuthScope(uid);
    setActiveStorageScope(uid);
    await saveBlobForExactScope(uid, new Blob([new Uint8Array([1, 2, 3, 4])], { type: 'image/png' }), 'blob_a');
    await saveBlobForExactScope(uid, new Blob([new Uint8Array([5, 6, 7, 8])], { type: 'image/png' }), 'blob_live_edit');

    const projA = makeUserProject('prj_a', 'Proje A', 'blob_a');
    const remoteB = makeUserProject('prj_remote_b', 'Uzak Proje B', 'blob_a');
    await saveAllProjectsForScope(uid, [projA]);
    useStudioStore.setState({
      cloudUser: user,
      projects: [projA],
      activeProjectId: projA.id,
      activeFrameIndex: 0,
      activeLayerId: projA.frames[0].layers[0].id,
      cloudSyncStatus: 'idle',
    });

    let resolveRemoteGet!: (r: Response) => void;
    let getCalls = 0;
    globalThis.fetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      if (url === '/api/cloud/projects' && method === 'GET') {
        getCalls += 1;
        return new Promise<Response>((resolve) => {
          resolveRemoteGet = resolve;
        });
      }
      return Promise.resolve(jsonResponse({ ok: true }));
    });

    // Launch two concurrent syncCloudNow calls -> single-flight must issue only 1 GET!
    const p1 = useStudioStore.getState().syncCloudNow(true);
    const p2 = useStudioStore.getState().syncCloudNow(false);

    await vi.waitFor(() => expect(getCalls).toBe(1));

    // Mutate projA AND create a brand new project locally WHILE syncUserVault is paused on network!
    useStudioStore
      .getState()
      .updateLayerBlobAndThumb(projA.frames[0].id, projA.frames[0].layers[0].id, 'blob_live_edit', 'thumb_live');
    const createdMidSync = useStudioStore.getState().createProject('Yeni Mid-Sync', '16:9', 12);
    useStudioStore.getState().openProject(projA.id, 'draw');

    resolveRemoteGet(
      jsonResponse({
        projects: [
          { id: projA.id, project: projA },
          { id: remoteB.id, project: remoteB },
        ],
        tombstones: [],
        blobKeys: ['blob_a'],
        totalBlobBytes: 4,
      })
    );

    await Promise.all([p1, p2]);
    expect(getCalls).toBe(1);

    const finalState = useStudioStore.getState();
    const finalProjA = finalState.projects.find((p) => p.id === projA.id)!;
    // Live mid-sync edit MUST NOT be overwritten by stale pre-network projA snapshot!
    expect(finalProjA.frames[0].layers[0].blobKey).toBe('blob_live_edit');
    expect(finalState.projects.some((p) => p.id === remoteB.id)).toBe(true);
    expect(finalState.projects.some((p) => p.id === createdMidSync.id)).toBe(true);
    // Single-flight upgraded notifyRequested from second non-silent call -> toast shown cleanly!
    expect(finalState.toast).not.toBeNull();
  });

  it('3c. partial Step-3 upload failure commits changedLocally fork/downloads in syncCloudNow & leaves 0 orphan tombstones when ok:false', async () => {
    const uid = 'usr_partial_fail';
    const user: CloudUser = {
      id: uid,
      email: 'partial@kagit.studio',
      name: 'Partial User',
      avatarUrl: null,
      hasGoogle: false,
      hasPassword: true,
      createdAt: Date.now(),
    };
    scopeEpochGuard.advanceAuthScope(uid);
    setActiveStorageScope(uid);
    await saveBlobForExactScope(
      uid,
      new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])], { type: 'image/png' }),
      'blob_dirty_fork'
    );

    const offlineProj = makeUserProject('prj_tomb_offline', 'Çevrimdışı Çizim', 'blob_dirty_fork');
    await saveAllProjectsForScope(uid, [offlineProj]);
    markProjectDirtyInTab(offlineProj.id, uid);

    // Step 1 succeeds (GET returns tombstone for prj_tomb_offline + a new remote project), Step 3 PUT /blobs fails with 500!
    const remoteNew = makeUserProject('prj_remote_new', 'Uzak Yeni', null);
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      if (url === '/api/cloud/projects' && method === 'GET') {
        return jsonResponse({
          projects: [{ id: remoteNew.id, project: remoteNew }],
          tombstones: [{ id: offlineProj.id, deletedAt: '2026-12-10T11:00:00.000Z' }],
          blobKeys: [],
          totalBlobBytes: 0,
        });
      }
      if (url.startsWith('/api/cloud/blobs/') && method === 'PUT') {
        return jsonResponse({ error: 'Server error' }, 500);
      }
      return jsonResponse({ ok: true });
    });

    // First verify standalone syncUserVault returning ok:false leaves ZERO orphan tombstones in IDB!
    const standaloneRes = await syncUserVault(uid, [offlineProj], { locale: 'tr' });
    expect(standaloneRes.ok).toBe(false);
    expect(standaloneRes.changedLocally).toBe(true);
    expect(standaloneRes.forkedOfflineCopies).toBe(1);
    const tombsAfterStandaloneFail = await loadLocalTombstones(uid);
    expect(tombsAfterStandaloneFail).toEqual([]);

    // Now run via syncCloudNow -> even though ok:false, changedLocally (fork + remoteNew) IS committed to store & IDB!
    useStudioStore.setState({
      cloudUser: user,
      projects: [offlineProj],
      activeProjectId: offlineProj.id,
      cloudSyncStatus: 'idle',
    });
    await useStudioStore.getState().syncCloudNow(true);

    const st = useStudioStore.getState();
    expect(st.projects.some((p) => p.name.includes('(Çevrimdışı Kopya)'))).toBe(true);
    expect(st.projects.some((p) => p.id === remoteNew.id)).toBe(true);
    const disk = await loadAllProjectsForScope(uid);
    expect(disk.some((p) => p.name.includes('(Çevrimdışı Kopya)'))).toBe(true);
    expect(disk.some((p) => p.id === remoteNew.id)).toBe(true);
    expect(await loadLocalTombstones(uid)).toEqual([]);
  });

  it('4a-d. empty blank project exports & share link reject with exportErrEmptyFrames; short clip renders Kağıt Seal & releases share canvases', async () => {
    const blank = makeUserProject('prj_blank_export', 'Boş Defter', null);
    expect(hasProjectDrawableContent(blank)).toBe(false);

    const blankWithRigOnly: StudioProject = {
      ...blank,
      meshRigs: [
        {
          id: 'm1',
          name: 'Kukla',
          sourceBlobKey: 'rig_blob',
          sourceW: 100,
          sourceH: 100,
          pins: [],
          frames: [],
          totalFrames: 1,
          lineBoil: 0,
        },
      ],
    };
    expect(hasProjectDrawableContent(blankWithRigOnly, blankWithRigOnly.frames)).toBe(false);

    const drawable = makeUserProject('prj_has_ink', 'Çizimli', 'ink_blob_1');
    expect(hasProjectDrawableContent(drawable)).toBe(true);
    const withBgOnly: StudioProject = { ...blank, backgroundBlobKey: 'bg_1' };
    expect(hasProjectDrawableContent(withBgOnly)).toBe(true);

    const emptyErrTr = translate('tr', 'exportErrEmptyFrames');
    await expect(
      exportVideoWithAudio(blank, { hideRoughBlue: false, scale: 1, locale: 'tr' })
    ).rejects.toThrow(emptyErrTr);
    await expect(exportBeforeAfterReel(blank, undefined, true, 'native', { locale: 'tr' })).rejects.toThrow(
      emptyErrTr
    );
    await expect(exportAnimatedGif(blank, { hideRoughBlue: false, locale: 'tr' })).rejects.toThrow(emptyErrTr);
    await expect(
      exportPngSequenceZip(blank, { hideRoughBlue: false, transparentBg: false, locale: 'tr' })
    ).rejects.toThrow(emptyErrTr);
    await expect(
      exportSpriteSheetZip(blank, { hideRoughBlue: false, transparentBg: false, locale: 'tr' })
    ).rejects.toThrow(emptyErrTr);
    await expect(exportPrintableFlipbookPdf(blank, { hideRoughBlue: false, locale: 'tr' })).rejects.toThrow(
      emptyErrTr
    );
    await expect(createProjectShareLink(blank)).rejects.toThrow(emptyErrTr);

    // 4c. Short 1-exposure clip with includeSeal: true passes effectiveEncodedFrames (>=6) & renders Kağıt Seal!
    await saveBlobForExactScope(
      'guest',
      new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])], { type: 'image/png' }),
      'ink_blob_1'
    );

    class MockEncodedVideoChunk {
      public readonly type: 'key' | 'delta';
      public readonly timestamp: number;
      public readonly duration: number;
      public readonly byteLength: number;
      private readonly raw: Uint8Array;
      constructor(init: { type: 'key' | 'delta'; timestamp: number; duration: number; data: Uint8Array }) {
        this.type = init.type;
        this.timestamp = init.timestamp;
        this.duration = init.duration;
        this.raw = init.data;
        this.byteLength = init.data.byteLength;
      }
      copyTo(dest: ArrayBufferView | ArrayBuffer) {
        const view =
          dest instanceof ArrayBuffer
            ? new Uint8Array(dest)
            : new Uint8Array(dest.buffer, dest.byteOffset, dest.byteLength);
        view.set(this.raw.subarray(0, view.byteLength));
      }
    }

    let encodedFrames = 0;
    class MockVideoEncoder {
      private output: EncodedVideoChunkOutputCallback;
      public state: 'unconfigured' | 'configured' | 'closed' = 'unconfigured';
      public encodeQueueSize = 0;
      public ondequeue: (() => void) | null = null;
      constructor(init: { output: EncodedVideoChunkOutputCallback }) {
        this.output = init.output;
      }
      static async isConfigSupported(cfg: VideoEncoderConfig) {
        return { supported: true, config: cfg };
      }
      configure() {
        this.state = 'configured';
      }
      encode(_frame: unknown, opts?: { keyFrame?: boolean }) {
        encodedFrames += 1;
        this.output(
          new MockEncodedVideoChunk({
            type: opts?.keyFrame ? 'key' : 'delta',
            timestamp: 0,
            duration: 83_333,
            data: new Uint8Array(64).fill(0xab),
          }) as unknown as EncodedVideoChunk,
          {
            decoderConfig: {
              codec: 'avc1.64001f',
              description: new Uint8Array([1, 0x64, 0, 0x1f, 0xff, 0xe1, 0, 4, 0x67, 0x64, 0, 0x1f, 1, 0, 2, 0x68, 0xeb]),
            },
          }
        );
      }
      async flush() {}
      close() {
        this.state = 'closed';
      }
    }

    Object.defineProperty(globalThis, 'EncodedVideoChunk', {
      value: MockEncodedVideoChunk,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoEncoder', {
      value: MockVideoEncoder,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoFrame', {
      value: class {
        close() {}
      },
      configurable: true,
      writable: true,
    });

    const videoRes = await exportVideoWithAudio(drawable, {
      hideRoughBlue: false,
      scale: 0.5,
      includeSeal: true,
      locale: 'tr',
    });
    expect(videoRes.mimeType).toBe('video/mp4');
    expect(encodedFrames).toBeGreaterThanOrEqual(6);
    const sealTexts = createdCanvases.flatMap((c) => c.__getFillTexts());
    expect(sealTexts).toContain('INKTROPE');
    expect(sealTexts).toContain('STUDIO');

    // Also test waitForEncoderDrain when encoder lacks addEventListener and drains via ondequeue
    let drainedViaOnDequeue = false;
    class QueueVideoEncoder extends MockVideoEncoder {
      encode(frame: unknown, opts?: { keyFrame?: boolean }) {
        super.encode(frame, opts);
        this.encodeQueueSize = 8;
        setTimeout(() => {
          this.encodeQueueSize = 0;
          drainedViaOnDequeue = true;
          this.ondequeue?.();
        }, 5);
      }
    }
    Object.defineProperty(globalThis, 'VideoEncoder', {
      value: QueueVideoEncoder,
      configurable: true,
      writable: true,
    });
    const backpressureMp4 = await encodeFramesToMp4WebCodecs({
      width: 320,
      height: 180,
      fps: 12,
      totalFrames: 2,
      drawFrame: () => {},
    });
    expect(backpressureMp4).not.toBeNull();
    expect(drainedViaOnDequeue).toBe(true);

    // 4d. createProjectShareLink releases every temporary rendered canvas (width === 0, height === 0)!
    createdCanvases.length = 0;
    globalThis.fetch = vi.fn(async () => jsonResponse({ id: 'abc12345' }));
    const shareUrl = await createProjectShareLink(drawable);
    expect(shareUrl).toContain('?s=abc12345');
    expect(createdCanvases.length).toBeGreaterThan(0);
    for (const c of createdCanvases) {
      expect(c.width).toBe(0);
      expect(c.height).toBe(0);
    }
  });

  it('5a-c. Worker uses gemini-2.5-flash, bounds /api/ai/side-guide with 14s timeout & 503/504 structured JSON, and localizes EN/TR client errors', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });

    // 5a. /api/ai/direct-film BYOK hits gemini-2.5-flash (NOT gemini-3.8-flash-lite!)
    let seenGeminiUrl = '';
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      seenGeminiUrl = String(input);
      return jsonResponse({
        candidates: [
          {
            content: {
              parts: [
                {
                  text: JSON.stringify({
                    title: 'Rainy Walk',
                    shots: [
                      {
                        title: 'Shot 1',
                        durationSec: 3,
                        scene: 'night-city',
                        camera: 'wide',
                        transition: 'cut',
                        primaryActorId: 'actor-1',
                        narration: 'Steps in the rain.',
                        actorTracks: [
                          {
                            actorId: 'actor-1',
                            action: 'walk-natural',
                            emotion: 'happy',
                            startX: 0.2,
                            endX: 0.6,
                            groundY: 0.8,
                            viewYawDeg: 0,
                            lookAtActorId: null,
                            dialogue: 'Hello!',
                          },
                        ],
                      },
                    ],
                  }),
                },
              ],
            },
          },
        ],
      });
    });

    const directByokReq = new Request('https://inktrope.com/api/ai/direct-film', {
      method: 'POST',
      headers: {
        Origin: 'https://inktrope.com',
        'Content-Type': 'application/json',
        'X-User-Gemini-Key': 'AIzaSy_Valid_Test_Key_123456',
      },
      body: JSON.stringify({ prompt: 'Rainy street hero walk', locale: 'en' }),
    });
    const directRes = await worker.fetch(directByokReq, {}, {});
    expect(directRes.status).toBe(200);
    expect(seenGeminiUrl).toContain('gemini-2.5-flash');
    expect(seenGeminiUrl).not.toContain('3.8-flash-lite');

    // 5b. /api/ai/side-guide timeout (14,000ms) & runtime error return 504 ai_timeout / 503 ai_unavailable (never 500!)
    const validPng =
      'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAYAAADED76LAAAAGklEQVR42mNgGAWjYBSMglEwCkbBKBgFAwYAABgAAf///x8AAAAASUVORK5CYII=';

    const makeSideReq = (extraHeaders: Record<string, string> = {}) =>
      new Request('https://inktrope.com/api/ai/side-guide', {
        method: 'POST',
        headers: {
          Origin: 'https://inktrope.com',
          'Content-Type': 'application/json',
          ...extraHeaders,
        },
        body: JSON.stringify({
          imageDataUrl: validPng,
          targetAngle: 'side',
          creatureClass: 'humanoid',
          locale: 'en',
        }),
      });

    // Workers AI runtime throw -> 503 ai_unavailable
    const resThrows = await worker.fetch(
      makeSideReq(),
      {
        AI: {
          run: async () => {
            throw new Error('Workers GPU crashed');
          },
        },
      },
      {}
    );
    expect(resThrows.status).toBe(503);
    expect(await resThrows.json()).toMatchObject({ ok: false, code: 'ai_unavailable' });

    // Workers AI hang -> 504 ai_timeout at 14,000ms
    let aiRunStarted!: () => void;
    const aiRunStartedPromise = new Promise<void>((r) => {
      aiRunStarted = r;
    });
    const resHangPromise = worker.fetch(
      makeSideReq(),
      {
        AI: {
          run: () => {
            aiRunStarted();
            return new Promise(() => {});
          },
        },
      },
      {}
    );
    await aiRunStartedPromise;
    await vi.advanceTimersByTimeAsync(14_100);
    const resHang = await resHangPromise;
    expect(resHang.status).toBe(504);
    expect(await resHang.json()).toMatchObject({ ok: false, code: 'ai_timeout' });

    // BYOK hang -> 504 ai_timeout at 14,000ms
    let byokFetchStarted!: () => void;
    const byokFetchStartedPromise = new Promise<void>((r) => {
      byokFetchStarted = r;
    });
    globalThis.fetch = vi.fn(() => {
      byokFetchStarted();
      return new Promise<Response>(() => {});
    });
    const byokHangPromise = worker.fetch(
      makeSideReq({ 'X-User-Gemini-Key': 'AIzaSy_Valid_Test_Key_123456' }),
      {},
      {}
    );
    await byokFetchStartedPromise;
    await vi.advanceTimersByTimeAsync(14_100);
    const byokHangRes = await byokHangPromise;
    expect(byokHangRes.status).toBe(504);
    expect(await byokHangRes.json()).toMatchObject({ ok: false, code: 'ai_timeout' });

    vi.useRealTimers();

    // 5c. localizeAiHttpFailure + aiStudioClient NEVER leak Turkish strings into EN UI!
    const cases: Array<[number, { code?: string; error?: string }]> = [
      [429, { code: 'daily_limit', error: 'Günlük AI taslak hakkı doldu!' }],
      [429, { code: 'budget_capped', error: 'Günlük AI taslak hakkı doldu!' }],
      [503, { code: 'ai_unavailable', error: 'AI taslak servisi şu an çevrimdışı.' }],
      [504, { code: 'ai_timeout', error: 'AI taslak isteği zaman aşımına uğradı.' }],
      [502, { code: 'byok_error', error: 'Kişisel yapay zekâ görsel anahtarı yanıt vermedi.' }],
      [400, { code: 'invalid_image', error: 'Geçerli bir karakter görseli gerekli.' }],
      [500, { error: 'Türkçe beklenmeyen hata mesajı' }],
    ];
    for (const [status, body] of cases) {
      const enOut = localizeAiHttpFailure(status, body, 'en');
      expect(enOut.error).not.toMatch(/[çğıöşüÇĞİÖŞÜ]|taslak|gerekli|çevrimdışı|doldu|yanıt/i);
      expect(enOut.error.length).toBeGreaterThan(5);

      const trOut = localizeAiHttpFailure(status, body, 'tr');
      expect(trOut.error.length).toBeGreaterThan(5);
    }

    // Also test requestAiSideProfileGuide & requestAiDirectedFilm end-to-end in EN
    Object.defineProperty(globalThis, 'Image', {
      value: class {
        naturalWidth = 64;
        naturalHeight = 64;
        onload: (() => void) | null = null;
        onerror: (() => void) | null = null;
        set src(_v: string) {
          queueMicrotask(() => this.onload?.());
        }
      },
      configurable: true,
      writable: true,
    });

    globalThis.fetch = vi.fn(async () =>
      jsonResponse({ ok: false, code: 'daily_limit', error: 'Günlük AI taslak hakkı doldu!' }, 429)
    );
    const sideEn = await requestAiSideProfileGuide({
      frontDataUrl: validPng,
      creatureClass: 'humanoid',
      targetAngle: 'side',
      locale: 'en',
    });
    expect(sideEn.ok).toBe(false);
    expect(sideEn.error).toBe(translate('en', 'v4AiLimitNotice'));
    expect(sideEn.error).not.toMatch(/[çğıöşüÇĞİÖŞÜ]/);

    globalThis.fetch = vi.fn(async () =>
      jsonResponse({ ok: false, code: 'ai_timeout', error: 'Zaman aşımı!' }, 504)
    );
    const filmEn = await requestAiDirectedFilm({
      prompt: 'Walk in rain',
      locale: 'en',
      actors: [{ id: 'a1', name: 'Hero', creatureClass: 'humanoid', viewCount: 1 }],
    });
    expect(filmEn.ok).toBe(false);
    expect(filmEn.error).toBe(translate('en', 'workerErrTimeout'));
  });
});

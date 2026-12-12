import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

const memIdb = vi.hoisted(() => new Map<string, unknown>());
const idbControl = vi.hoisted(() => ({
  stallSet: false,
}));

vi.mock('idb-keyval', () => ({
  get: async (k: string) => memIdb.get(k),
  set: async (k: string, v: unknown) => {
    if (idbControl.stallSet) {
      return await new Promise<void>(() => {});
    }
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

function makePixelCanvas(w: number, h: number, paintStickman = false): HTMLCanvasElement {
  const buf = new Uint8ClampedArray(w * h * 4);
  if (paintStickman) {
    const paintDot = (cx: number, cy: number, r: number) => {
      for (let y = Math.max(0, Math.floor(cy - r)); y <= Math.min(h - 1, Math.ceil(cy + r)); y++) {
        for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(w - 1, Math.ceil(cx + r)); x++) {
          if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) {
            const o = (y * w + x) * 4;
            buf[o] = 24;
            buf[o + 1] = 22;
            buf[o + 2] = 20;
            buf[o + 3] = 255;
          }
        }
      }
    };
    const paintRect = (x0: number, y0: number, x1: number, y1: number) => {
      for (let y = Math.max(0, y0); y <= Math.min(h - 1, y1); y++) {
        for (let x = Math.max(0, x0); x <= Math.min(w - 1, x1); x++) {
          const o = (y * w + x) * 4;
          buf[o] = 24;
          buf[o + 1] = 22;
          buf[o + 2] = 20;
          buf[o + 3] = 255;
        }
      }
    };
    // Head, torso, arms, and two straight legs
    paintDot(w * 0.5, h * 0.24, Math.min(w, h) * 0.11);
    paintRect(Math.round(w * 0.44), Math.round(h * 0.35), Math.round(w * 0.56), Math.round(h * 0.62));
    paintRect(Math.round(w * 0.3), Math.round(w * 0.38), Math.round(w * 0.7), Math.round(h * 0.43));
    paintRect(Math.round(w * 0.44), Math.round(h * 0.62), Math.round(w * 0.48), Math.round(h * 0.88));
    paintRect(Math.round(w * 0.52), Math.round(h * 0.62), Math.round(w * 0.56), Math.round(h * 0.88));
  }

  let cw = w;
  let ch = h;
  let currentBuf = buf;

  const canvasObj = {
    get width() {
      return cw;
    },
    set width(v: number) {
      cw = Math.max(0, Math.floor(v));
      if (cw === 0 || ch === 0) {
        currentBuf = new Uint8ClampedArray(0);
      } else if (currentBuf.length !== cw * ch * 4) {
        currentBuf = new Uint8ClampedArray(cw * ch * 4);
      }
    },
    get height() {
      return ch;
    },
    set height(v: number) {
      ch = Math.max(0, Math.floor(v));
      if (cw === 0 || ch === 0) {
        currentBuf = new Uint8ClampedArray(0);
      } else if (currentBuf.length !== cw * ch * 4) {
        currentBuf = new Uint8ClampedArray(cw * ch * 4);
      }
    },
    getContext: () => ({
      save: () => {},
      restore: () => {},
      clearRect: () => currentBuf.fill(0),
      fillRect: () => {},
      beginPath: () => {},
      arc: () => {},
      ellipse: () => {},
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      fill: () => {},
      drawImage: (
        src: { __getRaw?: () => { w: number; h: number; data: Uint8ClampedArray } },
        ...args: number[]
      ) => {
        if (!src || typeof src.__getRaw !== 'function') return;
        const raw = src.__getRaw();
        if (raw.w <= 0 || raw.h <= 0 || cw <= 0 || ch <= 0) return;
        let sx = 0;
        let sy = 0;
        let sw = raw.w;
        let sh = raw.h;
        let dx = 0;
        let dy = 0;
        let dw = cw;
        let dh = ch;
        if (args.length === 2) {
          [dx, dy] = args;
          dw = raw.w;
          dh = raw.h;
        } else if (args.length === 4) {
          [dx, dy, dw, dh] = args;
        } else if (args.length === 8) {
          [sx, sy, sw, sh, dx, dy, dw, dh] = args;
        }
        for (let y = 0; y < Math.max(0, Math.round(dh)); y++) {
          const ty = Math.round(dy) + y;
          if (ty < 0 || ty >= ch) continue;
          const srcY = Math.min(raw.h - 1, Math.max(0, Math.floor(sy + (y / Math.max(1, dh)) * sh)));
          for (let x = 0; x < Math.max(0, Math.round(dw)); x++) {
            const tx = Math.round(dx) + x;
            if (tx < 0 || tx >= cw) continue;
            const srcX = Math.min(raw.w - 1, Math.max(0, Math.floor(sx + (x / Math.max(1, dw)) * sw)));
            const so = (srcY * raw.w + srcX) * 4;
            const doff = (ty * cw + tx) * 4;
            currentBuf[doff] = raw.data[so];
            currentBuf[doff + 1] = raw.data[so + 1];
            currentBuf[doff + 2] = raw.data[so + 2];
            currentBuf[doff + 3] = raw.data[so + 3];
          }
        }
      },
      getImageData: (x = 0, y = 0, rw = cw, rh = ch) => {
        const out = new Uint8ClampedArray(Math.max(1, rw) * Math.max(1, rh) * 4);
        for (let row = 0; row < rh; row++) {
          for (let col = 0; col < rw; col++) {
            const sx = x + col;
            const sy = y + row;
            if (sx < 0 || sy < 0 || sx >= cw || sy >= ch) continue;
            const so = (sy * cw + sx) * 4;
            const doff = (row * rw + col) * 4;
            out[doff] = currentBuf[so];
            out[doff + 1] = currentBuf[so + 1];
            out[doff + 2] = currentBuf[so + 2];
            out[doff + 3] = currentBuf[so + 3];
          }
        }
        return { width: rw, height: rh, data: out };
      },
      createImageData: (rw: number, rh: number) => ({
        width: rw,
        height: rh,
        data: new Uint8ClampedArray(Math.max(1, rw) * Math.max(1, rh) * 4),
      }),
      putImageData: (img: { width: number; height: number; data: Uint8ClampedArray }, ox = 0, oy = 0) => {
        for (let row = 0; row < img.height; row++) {
          const ty = oy + row;
          if (ty < 0 || ty >= ch) continue;
          for (let col = 0; col < img.width; col++) {
            const tx = ox + col;
            if (tx < 0 || tx >= cw) continue;
            const so = (row * img.width + col) * 4;
            const doff = (ty * cw + tx) * 4;
            currentBuf[doff] = img.data[so];
            currentBuf[doff + 1] = img.data[so + 1];
            currentBuf[doff + 2] = img.data[so + 2];
            currentBuf[doff + 3] = img.data[so + 3];
          }
        }
      },
    }),
    toBlob: (cb: (b: Blob | null) => void, mime = 'image/png') => {
      cb(new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])], { type: mime }));
    },
    __getRaw: () => ({ w: cw, h: ch, data: currentBuf }),
  };

  return canvasObj as unknown as HTMLCanvasElement;
}

import {
  cancelPendingPersistenceTimers,
  flushScheduledPersistNow,
  hasNonStarterUserFrames,
  hasUserArtworkForStudio,
  isSampleHeroMeshRig,
  isStarterFrameSet,
  pickPreferredMeshRig,
  registerCanvasFlusher,
  useStudioStore,
} from '../../store/useStudioStore';
import {
  createStarterFlipbookShellProject,
  STARTER_NOTES_16,
} from '../starterFlipbookShell';
import { resetStorageEngineForTests, setActiveStorageScope } from '../db';
import { scopeEpochGuard } from '../scopeEpochGuard';
import { requestAiDirectedFilm } from '../aiStudioClient';
import { compileDirectorPromptToFilmGraph, DEFAULT_STYLE_DNA } from '../film25dEngine';
import { encodeFramesToMp4WebCodecs } from '../videoExportEngine';
import worker from '../../../worker/index.js';
import type { MeshWarpRig, StudioProject } from '../../types/studio';
import type { FilmProjectGraph } from '../../types/film';

function makeUserProjectWithDrawFrames(id: string): StudioProject {
  const now = '2026-12-11T08:00:00.000Z';
  const scId = `${id}_sc0`;
  const frame = {
    id: `${id}_f0`,
    hold: 1,
    thumbKey: 'thumb_user_0',
    note: 'Sahne Çizimim',
    layers: [
      {
        id: `${id}_l_ink`,
        name: 'Mürekkep',
        role: 'ink' as const,
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'multiply' as const,
        blobKey: 'user_draw_ink_keep',
      },
    ],
  };
  return {
    id,
    name: 'Özel Çizgi Filmim',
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

describe('Defect 4 — Drawn Character Sync, Starter Filtering, Bounded Film Compiler & Export Fallbacks', () => {
  const origDocument = globalThis.document;
  const origFetch = globalThis.fetch;
  const origVideoEncoder = (globalThis as Record<string, unknown>).VideoEncoder;
  const origVideoFrame = (globalThis as Record<string, unknown>).VideoFrame;
  const origEncodedVideoChunk = (globalThis as Record<string, unknown>).EncodedVideoChunk;
  const origAudioEncoder = (globalThis as Record<string, unknown>).AudioEncoder;
  const origAudioData = (globalThis as Record<string, unknown>).AudioData;

  beforeEach(() => {
    idbControl.stallSet = false;
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
    memIdb.clear();
    localStorage.clear();
    sessionStorage.clear();
    scopeEpochGuard.resetForTests('guest');
    resetStorageEngineForTests();
    setActiveStorageScope('guest');

    Object.defineProperty(globalThis, 'document', {
      value: {
        createElement: (tag: string) => {
          expect(tag).toBe('canvas');
          return makePixelCanvas(128, 128, false);
        },
      },
      configurable: true,
      writable: true,
    });

    useStudioStore.setState({
      ready: true,
      mode: 'desk',
      projects: [],
      activeProjectId: null,
      activeFrameIndex: 0,
      activeLayerId: null,
      toast: null,
    });
  });

  afterEach(() => {
    idbControl.stallSet = false;
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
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
    Object.defineProperty(globalThis, 'AudioEncoder', {
      value: origAudioEncoder,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'AudioData', {
      value: origAudioData,
      configurable: true,
      writable: true,
    });
  });

  it('1. commitDeskSketchToStudio("film") creates clean synced project with matching meshRigs & filmGraph, and film <-> puppet never falls back to Şapkalı Baron', async () => {
    const starter = createStarterFlipbookShellProject();
    useStudioStore.setState({
      projects: [starter],
      activeProjectId: starter.id,
      mode: 'desk',
    });

    const sketchCanvas = makePixelCanvas(160, 160, true);
    await useStudioStore.getState().commitDeskSketchToStudio(sketchCanvas, 'film', 'Kahraman Çizim');

    const stAfterFilm = useStudioStore.getState();
    expect(stAfterFilm.mode).toBe('film');
    const activeProj = stAfterFilm.projects.find((p) => p.id === stAfterFilm.activeProjectId)!;
    expect(activeProj).toBeDefined();
    expect(activeProj.id).not.toBe(starter.id);
    expect(activeProj.isUntouchedStarterDemo).toBe(false);
    expect(isStarterFrameSet(activeProj)).toBe(false);

    const filmBlobKey = activeProj.filmGraph?.actor?.sourceBlobKey;
    expect(filmBlobKey).toBeTruthy();
    expect(activeProj.meshRigs ?? []).toHaveLength(1);
    expect(activeProj.meshRigs![0].sourceBlobKey).toBe(filmBlobKey);
    expect(isSampleHeroMeshRig(activeProj.meshRigs![0])).toBe(false);

    // Switching to 'puppet' keeps the user's synced rig (never Şapkalı Baron!)
    useStudioStore.getState().setMode('puppet');
    await new Promise<void>((r) => setTimeout(r, 30));
    const stAfterPuppet = useStudioStore.getState();
    expect(stAfterPuppet.mode).toBe('puppet');
    const puppetProj = stAfterPuppet.projects.find((p) => p.id === activeProj.id)!;
    expect(puppetProj.meshRigs ?? []).toHaveLength(1);
    expect(puppetProj.meshRigs![0].sourceBlobKey).toBe(filmBlobKey);
    expect((puppetProj.meshRigs ?? []).some(isSampleHeroMeshRig)).toBe(false);
  });

  it('2. commitDeskSketchToStudio("puppet") preserves existing user Draw frames while syncing meshRigs and filmGraph.actor', async () => {
    const userProj = makeUserProjectWithDrawFrames('prj_user_draw_1');
    useStudioStore.setState({
      projects: [userProj],
      activeProjectId: userProj.id,
      mode: 'desk',
    });

    const sketchCanvas = makePixelCanvas(140, 140, true);
    await useStudioStore.getState().commitDeskSketchToStudio(sketchCanvas, 'puppet', 'Kuklam');

    const st = useStudioStore.getState();
    expect(st.mode).toBe('puppet');
    const updated = st.projects.find((p) => p.id === userProj.id)!;
    // Existing Draw frames MUST NOT be wiped!
    expect(updated.frames).toHaveLength(1);
    expect(updated.frames[0].layers[0].blobKey).toBe('user_draw_ink_keep');
    expect(updated.meshRigs ?? []).toHaveLength(1);
    expect(updated.meshRigs![0].sourceBlobKey).toBeTruthy();
    expect(updated.filmGraph?.actor?.sourceBlobKey).toBe(updated.meshRigs![0].sourceBlobKey);
  });

  it('3. setMode("puppet" <-> "film") & startTour seed synced actor/rig from each other and never overwrite user character with Şapkalı Baron', async () => {
    // Case A: project has filmGraph.actor.sourceBlobKey and empty meshRigs -> setMode('puppet') seeds MeshWarpRig
    const filmGraphOnly: FilmProjectGraph = {
      ...compileDirectorPromptToFilmGraph('Yağmurlu sokakta yürür.'),
      actor: {
        id: 'act_sync_1',
        name: 'Çizim Kahramanım',
        sourceBlobKey: 'blob_user_film_1',
        sourceW: 320,
        sourceH: 480,
        styleDna: DEFAULT_STYLE_DNA,
        rigidHeadEndY: 0.3,
        secondaryPhysics: false,
        creatureClass: 'humanoid',
      },
    };
    const projA: StudioProject = {
      ...makeUserProjectWithDrawFrames('prj_film_to_puppet'),
      filmGraph: filmGraphOnly,
      meshRigs: [],
    };
    useStudioStore.setState({
      projects: [projA],
      activeProjectId: projA.id,
      mode: 'film',
    });

    useStudioStore.getState().setMode('puppet');
    await vi.waitFor(() => {
      const p = useStudioStore.getState().projects.find((x) => x.id === projA.id)!;
      expect((p.meshRigs ?? []).length).toBeGreaterThan(0);
    });
    const syncedProjA = useStudioStore.getState().projects.find((x) => x.id === projA.id)!;
    expect(syncedProjA.meshRigs![0].sourceBlobKey).toBe('blob_user_film_1');
    expect(isSampleHeroMeshRig(syncedProjA.meshRigs![0])).toBe(false);

    // Case B: project has meshRigs[0].sourceBlobKey and no filmGraph -> setMode('film') seeds FilmProjectGraph
    const userRig: MeshWarpRig = {
      id: 'mrg_user_only_1',
      name: 'Kuklam',
      sourceBlobKey: 'blob_user_puppet_1',
      sourceW: 360,
      sourceH: 500,
      pins: [
        { id: 'p_root', label: 'Kök', role: 'root', x: 0.5, y: 0.55 },
        { id: 'p_head', label: 'Baş', role: 'head', x: 0.5, y: 0.2 },
      ],
      frames: [{ p_root: { dx: 0, dy: 0 }, p_head: { dx: 0, dy: 0 } }],
      totalFrames: 1,
      lineBoil: 0.25,
      autoBlink: true,
      creatureClass: 'humanoid',
    };
    const projB: StudioProject = {
      ...makeUserProjectWithDrawFrames('prj_puppet_to_film'),
      meshRigs: [userRig],
      filmGraph: undefined,
    };
    useStudioStore.setState({
      projects: [projB],
      activeProjectId: projB.id,
      mode: 'puppet',
    });

    useStudioStore.getState().setMode('film');
    await vi.waitFor(() => {
      const p = useStudioStore.getState().projects.find((x) => x.id === projB.id)!;
      expect(p.filmGraph).toBeDefined();
    });
    const syncedProjB = useStudioStore.getState().projects.find((x) => x.id === projB.id)!;
    expect(syncedProjB.filmGraph?.actor.sourceBlobKey).toBe('blob_user_puppet_1');

    // Case C: startTour('puppet') & startTour('film') must NOT overwrite active user character with Şapkalı Baron
    await useStudioStore.getState().startTour('puppet');
    const afterTourPuppet = useStudioStore.getState().projects.find((x) => x.id === projB.id)!;
    expect(afterTourPuppet.meshRigs ?? []).toHaveLength(1);
    expect(afterTourPuppet.meshRigs![0].sourceBlobKey).toBe('blob_user_puppet_1');
    expect((afterTourPuppet.meshRigs ?? []).some(isSampleHeroMeshRig)).toBe(false);

    await useStudioStore.getState().startTour('film');
    const afterTourFilm = useStudioStore.getState().projects.find((x) => x.id === projB.id)!;
    expect(afterTourFilm.filmGraph?.actor.sourceBlobKey).toBe('blob_user_puppet_1');
  });

  it('4. flushScheduledPersistNow is bounded by 1200ms timeout when IDB stalls', async () => {
    vi.useFakeTimers();
    idbControl.stallSet = true;

    const proj = makeUserProjectWithDrawFrames('prj_stall_1');
    useStudioStore.setState({ projects: [proj], activeProjectId: proj.id });

    let resolved = false;
    const flushPromise = flushScheduledPersistNow({ timeoutMs: 1_200 }).then(() => {
      resolved = true;
    });

    await vi.advanceTimersByTimeAsync(1_100);
    expect(resolved).toBe(false);

    await vi.advanceTimersByTimeAsync(150);
    await flushPromise;
    expect(resolved).toBe(true);
  });

  it('5. requestAiDirectedFilm & worker /api/ai/direct-film enforce bounded timeouts and fall back to multi-shot local film', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });

    // Client timeoutMs: 4500ms settles cleanly without hanging 25s
    globalThis.fetch = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        const sig = init?.signal;
        if (sig?.aborted) {
          reject(new DOMException('Aborted', 'AbortError'));
          return;
        }
        sig?.addEventListener('abort', () => {
          reject(new DOMException('Aborted', 'AbortError'));
        });
      });
    });
    let clientSettled = false;
    const aiPromise = requestAiDirectedFilm({
      prompt:
        'Karakter yağmurlu sokakta yürür. Parlayan mektubu görünce şaşırır. Yakın planda gülümser.',
      locale: 'tr',
      actors: [{ id: 'a1', name: 'Kahraman', creatureClass: 'humanoid', viewCount: 1 }],
      timeoutMs: 4_500,
    }).then((res) => {
      clientSettled = true;
      return res;
    });

    await vi.advanceTimersByTimeAsync(4_400);
    expect(clientSettled).toBe(false);
    await vi.advanceTimersByTimeAsync(200);
    const aiRes = await aiPromise;
    expect(aiRes.ok).toBe(false);
    expect(aiRes.code).toBe('network_fallback');

    // Local compiler produces 3 distinct playable shots from 3-sentence prompt
    const localGraph = compileDirectorPromptToFilmGraph(
      'Karakter yağmurlu sokakta yürür. Parlayan mektubu görünce şaşırır. Yakın planda gülümser.'
    );
    expect(localGraph.shots).toHaveLength(3);

    // Worker /api/ai/direct-film 5000ms Promise.race watchdog around env.AI.run
    const req = new Request('https://inktrope.com/api/ai/direct-film', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: 'https://inktrope.com',
      },
      body: JSON.stringify({
        prompt: 'Karakter ormanda yürür ve el sallar.',
        locale: 'tr',
        actors: [{ id: 'a1', name: 'Kahraman', creatureClass: 'humanoid', viewCount: 1 }],
      }),
    });
    let markAiStarted!: () => void;
    const aiStarted = new Promise<void>((resolve) => {
      markAiStarted = resolve;
    });
    const env = {
      AI: {
        run: vi.fn(() => {
          markAiStarted();
          return new Promise(() => {});
        }),
      },
    };
    const workerPromise = worker.fetch(req, env, {
      waitUntil: () => {},
      passThroughOnException: () => {},
    });
    await aiStarted;
    await vi.advanceTimersByTimeAsync(5_050);
    const workerRes = await workerPromise;
    expect(workerRes.status).toBe(200);
    const workerJson = (await workerRes.json()) as {
      ok: boolean;
      code?: string;
      fallback?: boolean;
    };
    expect(workerJson.ok).toBe(false);
    expect(workerJson.code).toBe('local_fallback');
    expect(workerJson.fallback).toBe(true);
  });

  it('6. hasDrawnCel / starter demo filtering rejects Kağıt Uçak & Rüzgar frames while honoring user art & synced filmGraph.actor', () => {
    const shell = createStarterFlipbookShellProject();
    expect(isStarterFrameSet(shell)).toBe(true);
    expect(hasNonStarterUserFrames(shell)).toBe(false);
    expect(hasUserArtworkForStudio(shell)).toBe(false);

    // Even if hydrated with blobs and isUntouchedStarterDemo toggled false by opening a demo,
    // untouched Kağıt Uçak & Rüzgar 16-frame set MUST still be filtered as starter frames!
    const hydratedStarter: StudioProject = {
      ...shell,
      isUntouchedStarterDemo: false,
      starterPendingHydration: false,
      frames: STARTER_NOTES_16.map((note, idx) => ({
        id: `hf_${idx}`,
        hold: 1,
        note,
        thumbKey: `ht_${idx}`,
        layers: [
          {
            id: `hl_${idx}`,
            name: 'Mürekkep',
            role: 'ink',
            visible: true,
            locked: false,
            opacity: 1,
            blendMode: 'multiply',
            blobKey: `starter_ink_${idx}`,
          },
        ],
      })),
    };
    expect(isStarterFrameSet(hydratedStarter)).toBe(true);
    expect(hasNonStarterUserFrames(hydratedStarter)).toBe(false);
    expect(hasUserArtworkForStudio(hydratedStarter)).toBe(false);

    // Adding a user filmGraph.actor.sourceBlobKey enables Çizimim / hasUserArtworkForStudio
    const withUserActor: StudioProject = {
      ...hydratedStarter,
      filmGraph: {
        ...compileDirectorPromptToFilmGraph('Ormanda yürür.'),
        actor: {
          id: 'act_u',
          name: 'Benim Çizimim',
          sourceBlobKey: 'blob_my_sketch',
          sourceW: 300,
          sourceH: 400,
          styleDna: DEFAULT_STYLE_DNA,
          rigidHeadEndY: 0.3,
          secondaryPhysics: false,
        },
      },
    };
    expect(hasUserArtworkForStudio(withUserActor)).toBe(true);

    // Non-starter user Draw project enables both hasNonStarterUserFrames and hasUserArtworkForStudio
    const userDraw = makeUserProjectWithDrawFrames('prj_user_art');
    expect(isStarterFrameSet(userDraw)).toBe(false);
    expect(hasNonStarterUserFrames(userDraw)).toBe(true);
    expect(hasUserArtworkForStudio(userDraw)).toBe(true);

    // Rig selection prioritizes user rig over Şapkalı Baron
    const baronRig: MeshWarpRig = {
      id: 'mrg_baron',
      name: 'Şapkalı Baron (Hazır Kukla)',
      sourceBlobKey: 'blob_baron',
      sourceW: 500,
      sourceH: 600,
      pins: [],
      frames: [],
      totalFrames: 24,
      lineBoil: 0.3,
    };
    const userRig: MeshWarpRig = {
      ...baronRig,
      id: 'mrg_user',
      name: 'Canlı Çizimim',
      sourceBlobKey: 'blob_user',
    };
    expect(pickPreferredMeshRig([baronRig, userRig])?.id).toBe('mrg_user');
  });

  it('7. encodeFramesToMp4WebCodecs returns null when H.264 unsupported and degrades to silent MP4 when AudioEncoder fails', async () => {
    // Part A: VideoEncoder.isConfigSupported returns false -> null (triggers MediaRecorder WebM fallback)
    class UnsupportedH264VideoEncoder {
      static async isConfigSupported(cfg: VideoEncoderConfig) {
        return { supported: false, config: cfg };
      }
    }
    Object.defineProperty(globalThis, 'VideoEncoder', {
      value: UnsupportedH264VideoEncoder,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoFrame', {
      value: class {},
      configurable: true,
      writable: true,
    });

    const nullFallback = await encodeFramesToMp4WebCodecs({
      width: 640,
      height: 360,
      fps: 12,
      totalFrames: 6,
      drawFrame: () => {},
    });
    expect(nullFallback).toBeNull();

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

    // Part B: VideoEncoder supported, AudioEncoder throws on configure -> degrades cleanly to valid silent MP4!
    class WorkingVideoEncoder {
      private output: EncodedVideoChunkOutputCallback;
      public state: 'unconfigured' | 'configured' | 'closed' = 'unconfigured';
      public encodeQueueSize = 0;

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
        const fakeData = new Uint8Array(64).fill(0xab);
        const chunk = new MockEncodedVideoChunk({
          type: opts?.keyFrame ? 'key' : 'delta',
          timestamp: 0,
          duration: 83_333,
          data: fakeData,
        }) as unknown as EncodedVideoChunk;
        this.output(chunk, {
          decoderConfig: {
            codec: 'avc1.64001f',
            description: new Uint8Array([1, 0x64, 0, 0x1f, 0xff, 0xe1, 0, 4, 0x67, 0x64, 0, 0x1f, 1, 0, 2, 0x68, 0xeb]),
          },
        });
      }
      async flush() {}
      close() {
        this.state = 'closed';
      }
      addEventListener() {}
      removeEventListener() {}
    }

    class FailingAudioEncoder {
      static async isConfigSupported(cfg: AudioEncoderConfig) {
        return { supported: true, config: cfg };
      }
      configure() {
        throw new Error('NotSupportedError: AudioEncoder runtime configure failed');
      }
      close() {}
    }

    Object.defineProperty(globalThis, 'EncodedVideoChunk', {
      value: MockEncodedVideoChunk,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoEncoder', {
      value: WorkingVideoEncoder,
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
    Object.defineProperty(globalThis, 'AudioEncoder', {
      value: FailingAudioEncoder,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'AudioData', {
      value: class {
        close() {}
      },
      configurable: true,
      writable: true,
    });

    const fakeAudioBuffer = {
      numberOfChannels: 1,
      sampleRate: 48_000,
      duration: 0.5,
      length: 24_000,
      getChannelData: () => new Float32Array(24_000),
    } as unknown as AudioBuffer;

    const silentMp4 = await encodeFramesToMp4WebCodecs({
      width: 640,
      height: 360,
      fps: 12,
      totalFrames: 6,
      audioBuffer: fakeAudioBuffer,
      drawFrame: () => {},
    });

    expect(silentMp4).not.toBeNull();
    expect(silentMp4!.type).toBe('video/mp4');
    expect(silentMp4!.size).toBeGreaterThanOrEqual(256);
  });

  it('8. [REGRESSION] openProject(id, "film" | "puppet") & setMode("film") seed synced user actor/rig without falling back to Şapkalı Baron', async () => {
    const userRig: MeshWarpRig = {
      id: 'mrg_open_proj_1',
      name: 'Kendi Kuklam',
      sourceBlobKey: 'blob_open_proj_user_rig',
      sourceW: 380,
      sourceH: 520,
      pins: [
        { id: 'p_root', label: 'Kök', role: 'root', x: 0.5, y: 0.55 },
        { id: 'p_head', label: 'Baş', role: 'head', x: 0.5, y: 0.2 },
      ],
      frames: [{ p_root: { dx: 0, dy: 0 }, p_head: { dx: 0, dy: 0 } }],
      totalFrames: 1,
      lineBoil: 0.25,
      autoBlink: true,
      creatureClass: 'humanoid',
    };
    const projFromPuppet: StudioProject = {
      ...makeUserProjectWithDrawFrames('prj_open_direct_film'),
      meshRigs: [userRig],
      filmGraph: undefined,
    };
    const projFromFilm: StudioProject = {
      ...makeUserProjectWithDrawFrames('prj_open_direct_puppet'),
      meshRigs: [],
      filmGraph: {
        ...compileDirectorPromptToFilmGraph('Gün batımında yürür.'),
        actor: {
          id: 'act_open_direct_1',
          name: 'Film Kahramanım',
          sourceBlobKey: 'blob_open_proj_user_film',
          sourceW: 360,
          sourceH: 480,
          styleDna: DEFAULT_STYLE_DNA,
          rigidHeadEndY: 0.31,
          secondaryPhysics: false,
          creatureClass: 'humanoid',
        },
      },
    };

    useStudioStore.setState({
      projects: [projFromPuppet, projFromFilm],
      activeProjectId: projFromPuppet.id,
      mode: 'desk',
    });

    // Opening directly into 'film' on a user-rigged project seeds filmGraph from userRig (never Şapkalı Baron!)
    useStudioStore.getState().openProject(projFromPuppet.id, 'film');
    expect(useStudioStore.getState().mode).toBe('film');
    await vi.waitFor(() => {
      const p = useStudioStore.getState().projects.find((x) => x.id === projFromPuppet.id)!;
      expect(p.filmGraph).toBeDefined();
    });
    const openedFilmProj = useStudioStore
      .getState()
      .projects.find((x) => x.id === projFromPuppet.id)!;
    expect(openedFilmProj.filmGraph?.actor.sourceBlobKey).toBe('blob_open_proj_user_rig');

    // Opening directly into 'puppet' on a project with filmGraph.actor seeds meshRigs (never Şapkalı Baron!)
    useStudioStore.getState().openProject(projFromFilm.id, 'puppet');
    expect(useStudioStore.getState().mode).toBe('puppet');
    await vi.waitFor(() => {
      const p = useStudioStore.getState().projects.find((x) => x.id === projFromFilm.id)!;
      expect((p.meshRigs ?? []).length).toBeGreaterThan(0);
    });
    const openedPuppetProj = useStudioStore
      .getState()
      .projects.find((x) => x.id === projFromFilm.id)!;
    expect(openedPuppetProj.meshRigs![0].sourceBlobKey).toBe('blob_open_proj_user_film');
    expect((openedPuppetProj.meshRigs ?? []).some(isSampleHeroMeshRig)).toBe(false);

    // Switching via setMode('film') on a user-rigged project without filmGraph also seeds user actor
    const projSetModeFilm: StudioProject = {
      ...makeUserProjectWithDrawFrames('prj_setmode_direct_film'),
      meshRigs: [{ ...userRig, id: 'mrg_setmode_2', sourceBlobKey: 'blob_setmode_user_2' }],
      filmGraph: undefined,
    };
    useStudioStore.setState({
      projects: [projSetModeFilm],
      activeProjectId: projSetModeFilm.id,
      mode: 'puppet',
    });
    useStudioStore.getState().setMode('film');
    await vi.waitFor(() => {
      const p = useStudioStore.getState().projects.find((x) => x.id === projSetModeFilm.id)!;
      expect(p.filmGraph).toBeDefined();
    });
    const setModeFilmProj = useStudioStore
      .getState()
      .projects.find((x) => x.id === projSetModeFilm.id)!;
    expect(setModeFilmProj.filmGraph?.actor.sourceBlobKey).toBe('blob_setmode_user_2');
  });
});

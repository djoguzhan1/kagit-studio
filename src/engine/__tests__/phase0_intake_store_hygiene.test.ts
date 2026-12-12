import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

const fsSpec = `node:${'fs'}`;
const pathSpec = `node:${'path'}`;
const nodeFs = ((await import(/* @vite-ignore */ fsSpec)) as {
  default?: { readFileSync: (filePath: string, encoding: 'utf8') => string };
  readFileSync: (filePath: string, encoding: 'utf8') => string;
});
const nodePath = ((await import(/* @vite-ignore */ pathSpec)) as {
  default?: { resolve: (...segments: string[]) => string };
  resolve: (...segments: string[]) => string;
});
const fs = nodeFs.default ?? nodeFs;
const path = nodePath.default ?? nodePath;

const memIdb = vi.hoisted(() => new Map<string, unknown>());
const bitmapCalls = vi.hoisted(() => ({
  keys: [] as string[],
}));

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

vi.mock('../db', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../db')>();
  return {
    ...actual,
    getBlobBitmap: async (key: string | null | undefined) => {
      if (key) bitmapCalls.keys.push(key);
      return await actual.getBlobBitmap(key);
    },
  };
});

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

const bcBus = new Map<string, Set<MockBroadcastChannel>>();
class MockBroadcastChannel {
  public readonly name: string;
  public onmessage: ((ev: MessageEvent) => void) | null = null;
  private closed = false;

  constructor(name: string) {
    this.name = name;
    if (!bcBus.has(name)) bcBus.set(name, new Set());
    bcBus.get(name)!.add(this);
  }

  postMessage(data: unknown) {
    if (this.closed) return;
    for (const peer of bcBus.get(this.name) ?? []) {
      if (peer !== this && !peer.closed) {
        peer.onmessage?.({ data } as MessageEvent);
      }
    }
  }

  close() {
    this.closed = true;
    bcBus.get(this.name)?.delete(this);
  }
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
Object.defineProperty(globalThis, 'BroadcastChannel', {
  value: MockBroadcastChannel,
  configurable: true,
  writable: true,
});

import {
  cleanClosedBodyPaperPocketsRGBA,
  computeTightForegroundBoundsRGBA,
  isolatePrimarySubjectRGBA,
  mergeOptionalServerSegmentationMaskRGBA,
  prepareCharacterCanvas,
  stripPaperBackgroundBfsRGBA,
  type LocalPaperMap,
  type PaperPocketDebugInfo,
} from '../characterIntakeEngine';
import { resetCloudSyncMemo, type CloudUser } from '../cloudSync';
import { resetStorageEngineForTests } from '../db';
import { scopeEpochGuard } from '../scopeEpochGuard';
import {
  cancelPendingPersistenceTimers,
  enqueueSerializedCanvasFlush,
  getThumbRenderSeqSizeForTests,
  registerCanvasFlusher,
  scheduleSerializedCanvasFlush,
  useStudioStore,
} from '../../store/useStudioStore';
import type { StudioMode, StudioProject } from '../../types/studio';
import { build180x220StressVariant, buildArchetypeFixture } from './helpers/archetypeFixtures';

function fillRectRgba(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number,
  a = 255
) {
  const ix0 = Math.max(0, Math.floor(x0));
  const ix1 = Math.min(w - 1, Math.ceil(x1));
  const iy0 = Math.max(0, Math.floor(y0));
  const iy1 = Math.min(h - 1, Math.ceil(y1));
  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      const o = (y * w + x) * 4;
      data[o] = r;
      data[o + 1] = g;
      data[o + 2] = b;
      data[o + 3] = a;
    }
  }
}

function installMinimalDomCanvasStub() {
  class StubImageData {
    data: Uint8ClampedArray;
    width: number;
    height: number;
    constructor(dataOrW: Uint8ClampedArray | number, wOrH: number, hOpt?: number) {
      if (typeof dataOrW === 'number') {
        this.width = dataOrW;
        this.height = wOrH;
        this.data = new Uint8ClampedArray(this.width * this.height * 4);
      } else {
        this.data = dataOrW;
        this.width = wOrH;
        this.height = hOpt ?? Math.floor(dataOrW.length / (4 * Math.max(1, wOrH)));
      }
    }
  }

  class StubCanvas {
    width = 128;
    height = 128;
    _buf = new Uint8ClampedArray(128 * 128 * 4);
    private ensureBuf() {
      const need = Math.max(1, this.width) * Math.max(1, this.height) * 4;
      if (this._buf.length !== need) {
        this._buf = new Uint8ClampedArray(need);
      }
    }
    getContext() {
      this.ensureBuf();
      const self = this;
      return {
        canvas: self,
        fillStyle: '#000000',
        strokeStyle: '#000000',
        lineWidth: 1,
        lineCap: 'round',
        lineJoin: 'round',
        globalAlpha: 1,
        globalCompositeOperation: 'source-over',
        save() {},
        restore() {},
        beginPath() {},
        closePath() {},
        moveTo() {},
        lineTo() {},
        arc() {},
        rect() {},
        clip() {},
        fill() {},
        stroke() {},
        translate() {},
        scale() {},
        rotate() {},
        fillRect() {},
        strokeRect() {},
        clearRect() {
          self._buf.fill(0);
        },
        createLinearGradient() {
          return { addColorStop() {} };
        },
        createRadialGradient() {
          return { addColorStop() {} };
        },
        createPattern() {
          return {};
        },
        createImageData(w: number, h: number) {
          return new StubImageData(w, h);
        },
        getImageData(sx = 0, sy = 0, sw = self.width, sh = self.height) {
          self.ensureBuf();
          const out = new Uint8ClampedArray(sw * sh * 4);
          for (let y = 0; y < sh; y++) {
            const yy = sy + y;
            if (yy < 0 || yy >= self.height) continue;
            for (let x = 0; x < sw; x++) {
              const xx = sx + x;
              if (xx < 0 || xx >= self.width) continue;
              const so = (yy * self.width + xx) * 4;
              const doff = (y * sw + x) * 4;
              out[doff] = self._buf[so];
              out[doff + 1] = self._buf[so + 1];
              out[doff + 2] = self._buf[so + 2];
              out[doff + 3] = self._buf[so + 3];
            }
          }
          return new StubImageData(out, sw, sh);
        },
        putImageData(img: StubImageData, dx = 0, dy = 0) {
          self.ensureBuf();
          for (let y = 0; y < img.height; y++) {
            const ty = dy + y;
            if (ty < 0 || ty >= self.height) continue;
            for (let x = 0; x < img.width; x++) {
              const tx = dx + x;
              if (tx < 0 || tx >= self.width) continue;
              const so = (y * img.width + x) * 4;
              const doff = (ty * self.width + tx) * 4;
              self._buf[doff] = img.data[so];
              self._buf[doff + 1] = img.data[so + 1];
              self._buf[doff + 2] = img.data[so + 2];
              self._buf[doff + 3] = img.data[so + 3];
            }
          }
        },
        drawImage(src: StubCanvas, sx = 0, sy = 0, sw?: number, sh?: number, dx = 0, dy = 0, dw?: number, dh?: number) {
          self.ensureBuf();
          if (!src || !src._buf) return;
          const srcW = src.width;
          const srcH = src.height;
          const useSx = sw === undefined ? 0 : sx;
          const useSy = sw === undefined ? 0 : sy;
          const useSw = sw === undefined ? srcW : sw;
          const useSh = sw === undefined ? srcH : (sh ?? srcH);
          const useDx = sw === undefined ? sx : dx;
          const useDy = sw === undefined ? sy : dy;
          const cw = Math.max(1, Math.round(dw ?? useSw));
          const ch = Math.max(1, Math.round(dh ?? useSh));
          for (let y = 0; y < ch; y++) {
            const ty = Math.round(useDy + y);
            const rsy = Math.min(srcH - 1, Math.max(0, Math.floor(useSy + (y / ch) * useSh)));
            if (ty < 0 || ty >= self.height) continue;
            for (let x = 0; x < cw; x++) {
              const tx = Math.round(useDx + x);
              const rsx = Math.min(srcW - 1, Math.max(0, Math.floor(useSx + (x / cw) * useSw)));
              if (tx < 0 || tx >= self.width) continue;
              const so = (rsy * srcW + rsx) * 4;
              const doff = (ty * self.width + tx) * 4;
              if (src._buf[so + 3] > 0) {
                self._buf[doff] = src._buf[so];
                self._buf[doff + 1] = src._buf[so + 1];
                self._buf[doff + 2] = src._buf[so + 2];
                self._buf[doff + 3] = src._buf[so + 3];
              }
            }
          }
        },
        toDataURL() {
          return 'data:image/png;base64,AA==';
        },
      };
    }
    toBlob(cb: (b: Blob | null) => void, type = 'image/png') {
      cb(new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], { type }));
    }
  }

  Object.defineProperty(globalThis, 'ImageData', {
    value: StubImageData,
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, 'document', {
    value: {
      createElement: (tag: string) => (tag === 'canvas' ? new StubCanvas() : {}),
    },
    configurable: true,
    writable: true,
  });
}

function makeTestProject(id: string): StudioProject {
  const now = '2026-12-11T10:00:00.000Z';
  const scId = `${id}_sc0`;
  const frame0 = {
    id: `${id}_f0`,
    hold: 1,
    thumbKey: null,
    layers: [
      {
        id: `${id}_l0`,
        name: 'Mürekkep',
        role: 'ink' as const,
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'multiply' as const,
        blobKey: null,
      },
    ],
  };
  const frame1 = {
    id: `${id}_f1`,
    hold: 1,
    thumbKey: null,
    layers: [
      {
        id: `${id}_l1`,
        name: 'Mürekkep',
        role: 'ink' as const,
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'multiply' as const,
        blobKey: null,
      },
    ],
  };
  return {
    id,
    name: 'Test Project',
    aspect: '16:9',
    width: 1280,
    height: 720,
    fps: 12,
    paperColor: '#F7F3E9',
    paperStyle: 'bristol',
    paperGrain: 0.3,
    isUntouchedStarterDemo: false,
    frames: [frame0, frame1],
    scenes: [
      {
        id: scId,
        name: 'Sahne 1',
        frames: [frame0, frame1],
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

describe('Phase 0 Intake, Store & Scope Guard Hygiene (A009)', () => {
  const origDocument = (globalThis as Record<string, unknown>).document;
  const origImageData = (globalThis as Record<string, unknown>).ImageData;
  const origFetch = globalThis.fetch;

  beforeEach(() => {
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
    memIdb.clear();
    bitmapCalls.keys.length = 0;
    localStorage.clear();
    sessionStorage.clear();
    resetCloudSyncMemo();
    scopeEpochGuard.resetForTests('guest');
    resetStorageEngineForTests();
    useStudioStore.setState({
      ready: true,
      mode: 'draw',
      cloudUser: null,
      cloudSyncStatus: 'guest',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      projects: [],
      activeProjectId: null,
      activeFrameIndex: 0,
      activeLayerId: null,
      isPlaying: false,
      playbackFrameIndex: null,
      toast: null,
    });
  });

  afterEach(async () => {
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
    await enqueueSerializedCanvasFlush().catch(() => {});
    vi.useRealTimers();
    vi.restoreAllMocks();
    localStorage.clear();
    sessionStorage.clear();
    memIdb.clear();
    scopeEpochGuard.resetForTests('guest');
    Object.defineProperty(globalThis, 'document', {
      value: origDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'ImageData', {
      value: origImageData,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: origFetch,
      configurable: true,
      writable: true,
    });
  });

  it('1. rejects false-positive ruled notebook detection on white paper with wide wings/skirts & protects blue-pen strokes over blue rules (A003)', () => {
    // (a) Wide wings/skirt extending into outer 22% margins on clean white paper (A4 & A7)
    for (const id of ['A4_bird_beak', 'A7_flowing_dress'] as const) {
      const fx = buildArchetypeFixture(id);
      const onWhite = fx.makeOnPaperVariant!('white');
      const stripped = stripPaperBackgroundBfsRGBA(onWhite, fx.width, fx.height);
      expect(stripped).toBe(true);
      // Outer paper corners stripped
      expect(onWhite[(2 * fx.width + 2) * 4 + 3]).toBe(0);
      // Verify wide wing/skirt pixels in outer 22% bands remain opaque (0 ruled-line leak!)
      let leftBandOpaque = 0;
      let rightBandOpaque = 0;
      const leftBound = Math.floor(fx.width * 0.22);
      const rightBound = Math.floor(fx.width * 0.78);
      for (let y = 0; y < fx.height; y++) {
        for (let x = 0; x < fx.width; x++) {
          const origA = fx.rgba[(y * fx.width + x) * 4 + 3];
          const newA = onWhite[(y * fx.width + x) * 4 + 3];
          if (origA > 200) {
            if (x < leftBound && newA > 200) leftBandOpaque++;
            if (x > rightBound && newA > 200) rightBandOpaque++;
          }
        }
      }
      expect(leftBandOpaque).toBeGreaterThan(20);
      expect(rightBandOpaque).toBeGreaterThan(20);
    }

    // (b) Blue ballpoint pen character drawn directly over periodic blue notebook rules
    const w = 140;
    const h = 160;
    const rgba = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(rgba, w, h, 0, 0, w - 1, h - 1, 250, 248, 244, 255);
    // Periodic horizontal blue ruled lines every 16 px (RGB 185, 205, 232)
    for (let ry = 16; ry < h - 8; ry += 16) {
      fillRectRgba(rgba, w, h, 0, ry, w - 1, ry, 185, 205, 232, 255);
    }
    // Closed character box in blue ballpoint pen (RGB 40, 85, 205, 3px stroke) with white interior
    fillRectRgba(rgba, w, h, 42, 30, 98, 126, 40, 85, 205, 255);
    fillRectRgba(rgba, w, h, 45, 33, 95, 123, 250, 248, 244, 255);
    // Re-draw rules across the white interior too (simulating drawing on ruled notebook)
    for (let ry = 32; ry <= 112; ry += 16) {
      fillRectRgba(rgba, w, h, 45, ry, 95, ry, 185, 205, 232, 255);
    }

    const strippedBlue = stripPaperBackgroundBfsRGBA(rgba, w, h);
    expect(strippedBlue).toBe(true);
    // Exterior blue ruled lines outside character MUST be stripped
    expect(rgba[(16 * w + 8) * 4 + 3]).toBe(0);
    expect(rgba[(64 * w + 12) * 4 + 3]).toBe(0);
    // 100% of blue-pen vertical strokes (even right where horizontal blue rules cross at y=48,64,80,96!) MUST survive
    for (const ry of [32, 48, 64, 80, 96, 112]) {
      expect(rgba[(ry * w + 43) * 4 + 3]).toBeGreaterThan(200);
      expect(rgba[(ry * w + 97) * 4 + 3]).toBeGreaterThan(200);
    }
    // Interior of closed blue-pen character MUST remain opaque (0 BFS leak through crossing rules!)
    expect(rgba[(72 * w + 70) * 4 + 3]).toBe(255);
  });

  it('2. preserves light/white garments (0% hole rate) and pale pants/pastel coats under Stage 2B-1/2B-2 guards (A003)', () => {
    const w = 140;
    const h = 180;
    const rgba = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(rgba, w, h, 0, 0, w - 1, h - 1, 250, 248, 244, 255);

    // Subtle floor drop shadow under character (tested for Stage 2B-1 safety)
    fillRectRgba(rgba, w, h, 38, 162, 102, 168, 224, 220, 214, 255);

    // Head (closed dark outline + white face)
    fillRectRgba(rgba, w, h, 54, 14, 86, 46, 22, 20, 20, 255);
    fillRectRgba(rgba, w, h, 57, 17, 83, 43, 248, 232, 214, 255);

    // Wide white shirt + flowing white skirt extending outside narrow center collar rect
    // (cyNorm spans 0.30..0.75, pocketW = 54 >= bw * 0.28)
    fillRectRgba(rgba, w, h, 42, 46, 98, 128, 24, 22, 22, 255);
    fillRectRgba(rgba, w, h, 45, 49, 95, 125, 252, 251, 249, 255);

    // Pastel coat left lapel/panel (inside closed dark outline)
    fillRectRgba(rgba, w, h, 46, 52, 60, 102, 198, 220, 238, 255);

    // Pale pants legs (closed dark outline)
    fillRectRgba(rgba, w, h, 48, 128, 66, 162, 24, 22, 22, 255);
    fillRectRgba(rgba, w, h, 51, 130, 63, 159, 228, 230, 236, 255);
    fillRectRgba(rgba, w, h, 74, 128, 92, 162, 24, 22, 22, 255);
    fillRectRgba(rgba, w, h, 77, 130, 89, 159, 228, 230, 236, 255);

    const paperHolder: { map: LocalPaperMap | null } = { map: null };
    const stripped = stripPaperBackgroundBfsRGBA(rgba, w, h, paperHolder);
    expect(stripped).toBe(true);

    let afterStripHoles = 0;
    for (let y = 52; y <= 122; y++) {
      for (let x = 62; x <= 93; x++) {
        if (rgba[(y * w + x) * 4 + 3] < 240) afterStripHoles++;
      }
    }
    expect(afterStripHoles).toBe(0);

    const pocketDebug: PaperPocketDebugInfo[] = [];
    cleanClosedBodyPaperPocketsRGBA(rgba, w, h, paperHolder.map, pocketDebug);

    // Exterior corners & exterior drop shadow stripped
    expect(rgba[(4 * w + 4) * 4 + 3]).toBe(0);
    expect(rgba[(165 * w + 40) * 4 + 3]).toBe(0);

    // 0% white garment holes across white shirt & wide white skirt (well below cyNorm >= 0.46)
    let shirtAndSkirtTotal = 0;
    let shirtAndSkirtHoles = 0;
    for (let y = 52; y <= 122; y++) {
      for (let x = 62; x <= 93; x++) {
        shirtAndSkirtTotal++;
        if (rgba[(y * w + x) * 4 + 3] < 240) shirtAndSkirtHoles++;
      }
    }
    expect(shirtAndSkirtTotal).toBeGreaterThan(1500);
    expect(shirtAndSkirtHoles).toBe(0);

    // 0% erosion on pastel coat and pale pants
    expect(rgba[(75 * w + 53) * 4 + 3]).toBe(255);
    expect(rgba[(145 * w + 57) * 4 + 3]).toBe(255);
    expect(rgba[(145 * w + 83) * 4 + 3]).toBe(255);

    // Non-vacuous open-armed black-outlined (avgWallLum < 58) white shirt/apron
    // (0.28 <= pocketW/bw < 0.56, cyNorm >= 0.46, maxYNorm < 0.82, thinAirBorderRatio <= 0.12)
    // paired with a closed between-legs pocket that must still be cleared
    const w2 = 160;
    const h2 = 180;
    const shirtRgba = new Uint8ClampedArray(w2 * h2 * 4);
    fillRectRgba(shirtRgba, w2, h2, 0, 0, w2 - 1, h2 - 1, 250, 248, 244, 255);
    // Head
    fillRectRgba(shirtRgba, w2, h2, 64, 14, 96, 46, 22, 20, 20, 255);
    fillRectRgba(shirtRgba, w2, h2, 67, 17, 93, 43, 248, 232, 214, 255);
    // Outstretched horizontal arms
    fillRectRgba(shirtRgba, w2, h2, 20, 50, 52, 64, 22, 20, 20, 255);
    fillRectRgba(shirtRgba, w2, h2, 108, 50, 140, 64, 22, 20, 20, 255);
    // Torso/apron black outline (7px thick walls) & white shirt/apron interior
    fillRectRgba(shirtRgba, w2, h2, 52, 46, 108, 124, 22, 20, 20, 255);
    fillRectRgba(shirtRgba, w2, h2, 59, 80, 101, 116, 252, 251, 249, 255);
    // Legs with touching boots at bottom forming a closed between-legs pocket
    fillRectRgba(shirtRgba, w2, h2, 56, 124, 74, 166, 22, 20, 20, 255);
    fillRectRgba(shirtRgba, w2, h2, 86, 124, 104, 166, 22, 20, 20, 255);
    fillRectRgba(shirtRgba, w2, h2, 74, 158, 86, 166, 22, 20, 20, 255);

    const shirtPaperHolder: { map: LocalPaperMap | null } = { map: null };
    expect(stripPaperBackgroundBfsRGBA(shirtRgba, w2, h2, shirtPaperHolder)).toBe(true);
    const shirtDebug: PaperPocketDebugInfo[] = [];
    cleanClosedBodyPaperPocketsRGBA(shirtRgba, w2, h2, shirtPaperHolder.map, shirtDebug);

    expect(shirtRgba[(4 * w2 + 4) * 4 + 3]).toBe(0);
    const preservedShirtPocket = shirtDebug.find(
      (entry) =>
        entry.reason === 'light-garment' &&
        entry.cleared === false &&
        entry.thinAirBorderRatio <= 0.12 &&
        entry.cyNorm >= 0.46 &&
        entry.maxYNorm < 0.82
    );
    expect(preservedShirtPocket).toBeDefined();

    for (let y = 80; y <= 116; y++) {
      for (let x = 59; x <= 101; x++) {
        expect(shirtRgba[(y * w2 + x) * 4 + 3]).toBe(255);
      }
    }
    expect(shirtRgba[(144 * w2 + 80) * 4 + 3]).toBe(0);
  });

  it('3. preserves soft charcoal/watercolor alpha edges, textured desk removal, detached thin props & 1px stick bounds (A003)', () => {
    // (a) Soft-alpha A10 watercolor/charcoal edges preserved without relLum > 0.84 deletion
    const a10 = buildArchetypeFixture('A10_watercolor_faceless');
    const softRgba = new Uint8ClampedArray(a10.width * a10.height * 4);
    // Paper perimeter around canvas + A10 soft-alpha pixels inside (with light border tint pixels 30 < a < 245)
    fillRectRgba(softRgba, a10.width, a10.height, 0, 0, a10.width - 1, a10.height - 1, 250, 248, 244, 255);
    let softEdgeCountBefore = 0;
    for (let y = 18; y < a10.height - 18; y++) {
      for (let x = 18; x < a10.width - 18; x++) {
        const o = (y * a10.width + x) * 4;
        const a = a10.rgba[o + 3];
        if (a > 0) {
          // Make soft-alpha rim pixels light enough to fail `relLum > 0.84` if guard were missing
          softRgba[o] = a < 200 ? 222 : a10.rgba[o];
          softRgba[o + 1] = a < 200 ? 224 : a10.rgba[o + 1];
          softRgba[o + 2] = a < 200 ? 230 : a10.rgba[o + 2];
          softRgba[o + 3] = a;
          if (a > 30 && a < 245) softEdgeCountBefore++;
        }
      }
    }
    expect(softEdgeCountBefore).toBeGreaterThan(500);
    expect(stripPaperBackgroundBfsRGBA(softRgba, a10.width, a10.height)).toBe(true);
    let softEdgeCountAfter = 0;
    for (let i = 0; i < softRgba.length; i += 4) {
      const a = softRgba[i + 3];
      if (a > 30 && a < 245) softEdgeCountAfter++;
    }
    expect(softEdgeCountAfter).toBeGreaterThanOrEqual(softEdgeCountBefore * 0.9);
    expect(softRgba[(2 * a10.width + 2) * 4 + 3]).toBe(0);

    // (b) Textured warm wood-grain desk border around paper strips cleanly via CIELAB
    const a1 = buildArchetypeFixture('A1_baron_synth');
    const wood = a1.makeOnPaperVariant!('wood-desk');
    expect(stripPaperBackgroundBfsRGBA(wood, a1.width, a1.height)).toBe(true);
    expect(wood[(3 * a1.width + 3) * 4 + 3]).toBe(0);
    expect(wood[(3 * a1.width + (a1.width - 4)) * 4 + 3]).toBe(0);

    // (c) Detached thin cane/antenna in spiralMargin survives isolatePrimarySubjectRGBA while 1:1 binder ring prunes
    const isoW = 140;
    const isoH = 160;
    const iso = new Uint8ClampedArray(isoW * isoH * 4);
    fillRectRgba(iso, isoW, isoH, 32, 24, 108, 138, 30, 30, 34, 255); // primary body
    // Detached thin vertical cane inside right spiralMargin (x=132..133, y=52..120, aspect >= 30, dist > 14)
    fillRectRgba(iso, isoW, isoH, 132, 52, 133, 120, 24, 22, 22, 255);
    // Compact ~1:1 binder ring inside left spiralMargin (x=2..7, y=40..45)
    fillRectRgba(iso, isoW, isoH, 2, 40, 7, 45, 90, 90, 95, 255);
    isolatePrimarySubjectRGBA(iso, isoW, isoH);
    expect(iso[(80 * isoW + 132) * 4 + 3]).toBe(255);
    expect(iso[(42 * isoW + 4) * 4 + 3]).toBe(0);

    // (d) 1 px stick figure bounds preserved under subsampling + 180x220 stress variant
    const stickStress = build180x220StressVariant('A6_stick_open_head');
    const stickBounds = computeTightForegroundBoundsRGBA(
      stickStress.rgba,
      stickStress.width,
      stickStress.height
    );
    expect(stickBounds.empty).toBe(false);

    installMinimalDomCanvasStub();
    const sw = 320;
    const sh = 240;
    const stickCanvas = document.createElement('canvas') as unknown as HTMLCanvasElement;
    stickCanvas.width = sw;
    stickCanvas.height = sh;
    const sctx = stickCanvas.getContext('2d')!;
    const im = sctx.createImageData(sw, sh);
    // Check 1px arms & legs span (vertical 1px cuffs + horizontal 1px span + valid left/right legs)
    fillRectRgba(im.data, sw, sh, 150, 22, 170, 42, 18, 18, 20, 255);
    fillRectRgba(im.data, sw, sh, 160, 42, 160, 140, 18, 18, 20, 255);
    fillRectRgba(im.data, sw, sh, 91, 78, 229, 78, 18, 18, 20, 255);
    fillRectRgba(im.data, sw, sh, 91, 78, 91, 96, 18, 18, 20, 255);
    fillRectRgba(im.data, sw, sh, 229, 78, 229, 96, 18, 18, 20, 255);
    fillRectRgba(im.data, sw, sh, 135, 140, 137, 218, 18, 18, 20, 255);
    fillRectRgba(im.data, sw, sh, 183, 140, 185, 218, 18, 18, 20, 255);
    sctx.putImageData(im, 0, 0);

    const prepared = prepareCharacterCanvas(stickCanvas, { stripPaper: false });
    expect(prepared.empty).toBe(false);
    const outData = prepared.canvas.getContext('2d')!.getImageData(0, 0, prepared.width, prepared.height).data;
    const outBounds = computeTightForegroundBoundsRGBA(outData, prepared.width, prepared.height);
    expect(outBounds.empty).toBe(false);
    // 1px arms & legs span must not be truncated by subsampling
    expect(outBounds.maxX - outBounds.minX).toBeGreaterThanOrEqual(130);
    expect(outBounds.maxY - outBounds.minY).toBeGreaterThanOrEqual(185);
  });

  it('4. merges optional CX43 /api/boost/segment mask cleanly while keeping 100% local fallback (A003)', () => {
    const w = 40;
    const h = 40;
    const localRgba = new Uint8ClampedArray(w * h * 4);
    // Primary character ink + interior fill at x=12..28, y=10..30
    fillRectRgba(localRgba, w, h, 12, 10, 28, 30, 20, 20, 24, 255);
    fillRectRgba(localRgba, w, h, 14, 12, 26, 28, 220, 180, 140, 255);
    // Exterior photo clutter at corner x=2..5, y=2..5
    fillRectRgba(localRgba, w, h, 2, 2, 5, 5, 190, 185, 175, 255);

    // Server mask covers x=13..27, y=11..29 (1px inside outer dark ink border, testing 2px dilation ink retention!)
    const mw = 20;
    const mh = 20;
    const serverMask = new Uint8ClampedArray(mw * mh * 4);
    fillRectRgba(serverMask, mw, mh, 7, 6, 13, 14, 255, 255, 255, 255);

    const ok = mergeOptionalServerSegmentationMaskRGBA(localRgba, w, h, {
      serverMaskRgba: serverMask,
      maskWidth: mw,
      maskHeight: mh,
    });
    expect(ok).toBe(true);
    // Exterior clutter stripped completely
    expect(localRgba[(3 * w + 3) * 4 + 3]).toBe(0);
    // Sharp dark ink stroke 1px outside mask edge (within 2px dilation) retained 100%
    expect(localRgba[(20 * w + 12) * 4 + 3]).toBe(255);
    // Invalid input safely falls back with false and zero mutations
    expect(
      mergeOptionalServerSegmentationMaskRGBA(localRgba, w, h, {
        serverMaskRgba: new Uint8ClampedArray(0),
        maskWidth: 0,
        maskHeight: 0,
      })
    ).toBe(false);
  });

  it('5. verifies zero fire-and-forget void flushActiveCanvasNow() calls & FIFO serialized flush queue ordering (A004)', async () => {
    const storeSourcePath = path.resolve('src/store/useStudioStore.ts');
    const storeSource = fs.readFileSync(storeSourcePath, 'utf8');
    const voidFlushMatches = storeSource.match(/void\s+flushActiveCanvasNow\s*\(/g) ?? [];
    expect(voidFlushMatches).toHaveLength(0);

    const proj = makeTestProject('proj_fifo');
    useStudioStore.setState({
      projects: [proj],
      activeProjectId: proj.id,
      activeFrameIndex: 0,
      activeLayerId: proj.frames[0].layers[0].id,
      mode: 'draw',
      isPlaying: false,
    });

    const events: string[] = [];
    let callNum = 0;
    let activeCount = 0;
    let maxConcurrent = 0;

    registerCanvasFlusher(async () => {
      const id = ++callNum;
      activeCount += 1;
      maxConcurrent = Math.max(maxConcurrent, activeCount);
      events.push(`enter:${id}`);
      await new Promise((r) => setTimeout(r, 15));
      events.push(`exit:${id}`);
      activeCount -= 1;
    });

    // Fire 3 rapid transitions (setMode from 'draw'->'puppet', setPlaying(true), selectFrame(1))
    useStudioStore.getState().setMode('puppet');
    useStudioStore.getState().setPlaying(true);
    useStudioStore.getState().selectFrame(1);

    // Drain the FIFO queue
    const tailRes = await enqueueSerializedCanvasFlush();
    expect(tailRes.ok).toBe(true);
    expect(maxConcurrent).toBe(1);
    expect(events.slice(0, 6)).toEqual([
      'enter:1',
      'exit:1',
      'enter:2',
      'exit:2',
      'enter:3',
      'exit:3',
    ]);

    // Also verify scheduleSerializedCanvasFlush respects stale ScopeEpochTicket
    const ticket = scopeEpochGuard.issueTicket('scope');
    scopeEpochGuard.advanceAuthScope('usr_next');
    const preCount = callNum;
    let settledCalled = false;
    scheduleSerializedCanvasFlush({
      ticket,
      onSettled: (res) => {
        settledCalled = res.ok;
      },
    });
    await enqueueSerializedCanvasFlush();
    expect(settledCalled).toBe(true);
    // Stale ticket skipped flusher invocation while non-stale drain ran once
    expect(callNum).toBe(preCount + 1);
  });

  it('6. commits Desk sketch to "paper" with zero 1-frame "draw" flash, purges _thumbRenderSeq, and prewarms decomposed/masterRig keys (A004)', async () => {
    installMinimalDomCanvasStub();

    useStudioStore.setState({ mode: 'desk', projects: [], activeProjectId: null });
    const navEpochBefore = scopeEpochGuard.getSnapshot().navEpoch;

    const modeHistory: StudioMode[] = [];
    const unsub = useStudioStore.subscribe((st, prev) => {
      if (st.mode !== prev.mode) {
        modeHistory.push(st.mode);
      }
    });

    const mockSketchCanvas = document.createElement('canvas') as unknown as HTMLCanvasElement;
    mockSketchCanvas.width = 320;
    mockSketchCanvas.height = 180;

    await useStudioStore.getState().commitDeskSketchToStudio(mockSketchCanvas, 'paper', 'Paper Sketch');
    unsub();

    // Direct 'desk' -> 'paper' transition with 0 'draw' flashes & single navEpoch advance
    expect(modeHistory).toEqual(['paper']);
    expect(useStudioStore.getState().mode).toBe('paper');
    expect(scopeEpochGuard.getSnapshot().navEpoch).toBe(navEpochBefore + 1);

    // Verify prewarmProjectBitmapsInBackground warms masterRig.views.* & decomposed.* keys
    const richProj = makeTestProject('proj_prewarm');
    richProj.masterRig = {
      id: 'mr_1',
      name: 'Baron',
      creatureClass: 'humanoid',
      views: {
        front: {
          angle: 'front',
          dataUrl: '',
          blobKey: 'warm_master_front',
          source: 'original_drawing',
          width: 100,
          height: 100,
          createdAt: Date.now(),
          anchors: {
            headTopV: 0.1,
            eyeLineV: 0.2,
            shoulderV: 0.35,
            hipV: 0.6,
            soleV: 0.95,
            centerU: 0.5,
            heightFrac: 0.85,
          },
        },
        side: {
          angle: 'side',
          dataUrl: '',
          blobKey: 'warm_master_side',
          source: 'original_drawing',
          width: 100,
          height: 100,
          createdAt: Date.now(),
          anchors: {
            headTopV: 0.1,
            eyeLineV: 0.2,
            shoulderV: 0.35,
            hipV: 0.6,
            soleV: 0.95,
            centerU: 0.5,
            heightFrac: 0.85,
          },
        },
      },
      updatedAt: Date.now(),
    };
    richProj.filmGraph = {
      id: 'fg_1',
      title: 'Film',
      fps: 12,
      world: {
        presetId: 'studio',
        horizonY: 0.72,
        skyTop: '#111',
        skyBottom: '#222',
        groundTop: '#333',
        groundBottom: '#444',
        atmosphere: 'none',
        customBgBlobKey: 'warm_world_bg',
        decomposedBg: {
          depthBlobKey: 'warm_world_depth',
          planes: [{ id: 'pl0', label: 'Mid', blobKey: 'warm_world_plane0', depth: 0.5, parallax: 0.3 }],
        },
      },
      actor: {
        id: 'act_1',
        name: 'Actor 1',
        sourceBlobKey: 'warm_actor_src',
        decomposed: {
          depthBlobKey: 'warm_actor_depth',
          normalBlobKey: 'warm_actor_normal',
          parts: [{ id: 'pt0', name: 'Torso', blobKey: 'warm_actor_part0', x: 0, y: 0, w: 50, h: 50 }],
        },
      },
      shots: [],
    } as unknown as StudioProject['filmGraph'];

    useStudioStore.setState({
      projects: [richProj],
      activeProjectId: richProj.id,
      activeFrameIndex: 0,
      activeLayerId: richProj.frames[0].layers[0].id,
      mode: 'draw',
    });

    bitmapCalls.keys.length = 0;
    useStudioStore.getState().setFilmExportOpen(true);
    await new Promise((r) => setTimeout(r, 20));
    expect(bitmapCalls.keys).toContain('warm_master_front');
    expect(bitmapCalls.keys).toContain('warm_master_side');
    expect(bitmapCalls.keys).toContain('warm_actor_src');
    expect(bitmapCalls.keys).toContain('warm_actor_depth');
    expect(bitmapCalls.keys).toContain('warm_actor_normal');
    expect(bitmapCalls.keys).toContain('warm_actor_part0');
    expect(bitmapCalls.keys).toContain('warm_world_bg');
    expect(bitmapCalls.keys).toContain('warm_world_depth');
    expect(bitmapCalls.keys).toContain('warm_world_plane0');

    // Also verify puppet prewarm collects masterRig.views.*
    richProj.meshRigs = [
      {
        id: 'mesh_1',
        name: 'Mesh',
        sourceBlobKey: 'warm_mesh_src',
        width: 100,
        height: 100,
        pins: [],
        keyframes: [],
        totalFrames: 24,
      },
    ] as unknown as StudioProject['meshRigs'];
    useStudioStore.setState({ projects: [richProj] });
    bitmapCalls.keys.length = 0;
    useStudioStore.getState().setPuppetExportOpen(true);
    await new Promise((r) => setTimeout(r, 20));
    expect(bitmapCalls.keys).toContain('warm_master_front');
    expect(bitmapCalls.keys).toContain('warm_mesh_src');

    // Exercise scheduleFrameThumbRefresh non-vacuously with document.createElement('canvas') stub
    // and verify _thumbRenderSeq cleans up to 0 on completion AND on scopeEpochGuard.runSessionPurgeHooks
    useStudioStore.getState().updateLayerInCurrentFrame(richProj.frames[0].layers[0].id, {
      visible: false,
    });
    expect(getThumbRenderSeqSizeForTests()).toBeGreaterThanOrEqual(1);
    for (let i = 0; i < 40 && getThumbRenderSeqSizeForTests() > 0; i++) {
      await new Promise((r) => setTimeout(r, 25));
    }
    expect(getThumbRenderSeqSizeForTests()).toBe(0);

    // Trigger another refresh and immediately purge via session purge hooks
    useStudioStore.getState().updateLayerInCurrentFrame(richProj.frames[0].layers[0].id, {
      visible: true,
    });
    await scopeEpochGuard.runSessionPurgeHooks('guest', 'usr_purge_check');
    expect(getThumbRenderSeqSizeForTests()).toBe(0);
  });

  it('7. guards bootstrap authSettlementPromise with _activeBootRunId & tests scopeEpochGuard registerCanvasPurgeHook fault isolation (A004, A005)', async () => {
    // (a) Delayed /api/auth/me resolution superseded by signOutAccount() -> completeCloudSignIn MUST NOT run
    let resolveAuthMe!: (res: Response) => void;
    const authMePending = new Promise<Response>((resolve) => {
      resolveAuthMe = resolve;
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: vi.fn((url: unknown) => {
        if (String(url).includes('/api/auth/me')) {
          return authMePending;
        }
        return Promise.resolve(
          new Response(JSON.stringify({ ok: true }), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          })
        );
      }),
      configurable: true,
      writable: true,
    });

    const completeSpy = vi.spyOn(useStudioStore.getState(), 'completeCloudSignIn');
    await useStudioStore.getState().bootstrap();

    // Even when cloudUser is still null, signOutAccount() advances _activeBootRunId before returning!
    await useStudioStore.getState().signOutAccount();

    const staleUser: CloudUser = {
      id: 'usr_stale_boot',
      email: 'stale@kagit.studio',
      name: 'Stale',
      avatarUrl: null,
      hasGoogle: false,
      hasPassword: true,
      createdAt: Date.now(),
    };
    resolveAuthMe(
      new Response(JSON.stringify({ user: staleUser, googleEnabled: true }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    await new Promise((r) => setTimeout(r, 30));

    expect(completeSpy).not.toHaveBeenCalled();
    expect(useStudioStore.getState().cloudUser).toBeNull();

    // (b) scopeEpochGuard.registerCanvasPurgeHook fault isolation & auth-scope cascade
    const hookLog: string[] = [];
    const countsBefore = scopeEpochGuard.getPurgeHookCounts();
    const unreg1 = scopeEpochGuard.registerCanvasPurgeHook((ctx) => {
      hookLog.push(`h1:${ctx.reason}`);
    });
    const unreg2 = scopeEpochGuard.registerCanvasPurgeHook(() => {
      hookLog.push('h2:throws');
      throw new Error('simulated GPU cache purge failure');
    });
    const unreg3 = scopeEpochGuard.registerCanvasPurgeHook(async (ctx) => {
      await Promise.resolve();
      hookLog.push(`h3:${ctx.reason}`);
    });

    try {
      expect(scopeEpochGuard.getPurgeHookCounts().canvas).toBe(countsBefore.canvas + 3);
      await expect(scopeEpochGuard.runCanvasPurgeHooks('phase-teardown')).resolves.toBeUndefined();
      expect(hookLog).toContain('h1:phase-teardown');
      expect(hookLog).toContain('h2:throws');
      expect(hookLog).toContain('h3:phase-teardown');

      hookLog.length = 0;
      await expect(scopeEpochGuard.runSessionPurgeHooks('guest', 'usr_next')).resolves.toBeUndefined();
      expect(hookLog).toContain('h1:auth-scope');
      expect(hookLog).toContain('h3:auth-scope');
    } finally {
      unreg1();
      unreg2();
      unreg3();
    }
    expect(scopeEpochGuard.getPurgeHookCounts().canvas).toBe(countsBefore.canvas);
  });

  it('8. leaves already-transparent Draw Desk canvas with white robe hem touching bottom edge untouched (A003 Probe 3)', () => {
    const w = 200;
    const h = 200;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // White robe torso + full-width bottom hem touching bottom edge (20/64 opaque samples on bottom, 44/64 transparent elsewhere)
    fillRectRgba(rgba, w, h, 70, 50, 130, 199, 252, 250, 248, 255);
    fillRectRgba(rgba, w, h, 0, 180, 199, 199, 252, 250, 248, 255);

    const stripped = stripPaperBackgroundBfsRGBA(rgba, w, h);
    expect(stripped).toBe(false);
    expect(rgba[(120 * w + 100) * 4 + 3]).toBe(255);
    expect(rgba[(190 * w + 20) * 4 + 3]).toBe(255);
  });
});

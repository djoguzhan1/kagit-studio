import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  bindStaticGpuSkinVaoAttributes,
  GPU_SKIN_ATTR,
  STATIC_GPU_VERTEX_STRIDE_L1_BYTES,
  STATIC_GPU_VERTEX_STRIDE_L2_BYTES,
} from '../webglResourcePool';
import {
  buildHumanoidMeshAsync,
  cancelRigChannel,
  terminateRigWorkerNow,
} from '../rigWorkerClient';
import { defaultDrawingAnatomy } from '../cartoonMotionEngine';
import {
  autoSplitCanvasToPuppetParts,
  computeRigWorldGeometry,
  renderPuppetFrame,
} from '../puppetEngine';
import type { PuppetRig } from '../../types/studio';
import type { TransientBlobLeaseContext } from '../db';

// ============================================================================
// PROBE 1: WebGL2 Location 10, Dynamic useK8 Toggling & Attribute Conformance
// ============================================================================

interface MockGlLog {
  enabledAttribs: number[];
  disabledAttribs: number[];
  vertexAttribPointers: Array<{
    index: number;
    size: number;
    type: number;
    normalized: boolean;
    stride: number;
    offset: number;
  }>;
  vertexAttribIPointers: Array<{
    index: number;
    size: number;
    type: number;
    stride: number;
    offset: number;
  }>;
  vertexAttribI4uiCalls: Array<{
    index: number;
    x: number;
    y: number;
    z: number;
    w: number;
  }>;
  vertexAttrib4fCalls: Array<{
    index: number;
    x: number;
    y: number;
    z: number;
    w: number;
  }>;
  boundVaos: unknown[];
}

function createChallengerMockWebGL2(): { gl: WebGL2RenderingContext; log: MockGlLog } {
  const log: MockGlLog = {
    enabledAttribs: [],
    disabledAttribs: [],
    vertexAttribPointers: [],
    vertexAttribIPointers: [],
    vertexAttribI4uiCalls: [],
    vertexAttrib4fCalls: [],
    boundVaos: [],
  };

  const enabledSet = new Set<number>();

  const gl = {
    FLOAT: 0x1406,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_BYTE: 0x1401,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,

    bindVertexArray: vi.fn((vao: unknown) => {
      log.boundVaos.push(vao);
    }),
    bindBuffer: vi.fn(),
    enableVertexAttribArray: vi.fn((idx: number) => {
      enabledSet.add(idx);
      log.enabledAttribs.push(idx);
    }),
    disableVertexAttribArray: vi.fn((idx: number) => {
      enabledSet.delete(idx);
      log.disabledAttribs.push(idx);
    }),
    vertexAttribPointer: vi.fn(
      (index: number, size: number, type: number, normalized: boolean, stride: number, offset: number) => {
        log.vertexAttribPointers.push({ index, size, type, normalized, stride, offset });
      }
    ),
    vertexAttribIPointer: vi.fn(
      (index: number, size: number, type: number, stride: number, offset: number) => {
        log.vertexAttribIPointers.push({ index, size, type, stride, offset });
      }
    ),
    vertexAttribI4ui: vi.fn((index: number, x: number, y: number, z: number, w: number) => {
      log.vertexAttribI4uiCalls.push({ index, x, y, z, w });
    }),
    vertexAttrib2f: vi.fn(),
    vertexAttrib4f: vi.fn((index: number, x: number, y: number, z: number, w: number) => {
      log.vertexAttrib4fCalls.push({ index, x, y, z, w });
    }),
  } as unknown as WebGL2RenderingContext;

  return { gl, log };
}

describe('Challenger Probe 1: WebGL2 Dynamic useK8 Toggling & Attribute Conformance', () => {
  const mockVao = { id: 'test_vao' } as unknown as WebGLVertexArrayObject;
  const mockVboStatic = { id: 'test_vbo_static' } as unknown as WebGLBuffer;
  const mockVboUntangle = { id: 'test_vbo_untangle' } as unknown as WebGLBuffer;
  const mockIbo = { id: 'test_ibo' } as unknown as WebGLBuffer;

  it('1.1. dynamic toggling (false -> true -> false -> true) maintains strictly valid attribute types', () => {
    const { gl, log } = createChallengerMockWebGL2();

    const sequence = [false, true, false, true, false];

    for (let i = 0; i < sequence.length; i++) {
      const useK8 = sequence[i];
      bindStaticGpuSkinVaoAttributes(
        gl,
        mockVao,
        mockVboStatic,
        mockVboUntangle,
        mockIbo,
        false, // isLevel2
        useK8,
        false  // untangleActive
      );

      // Regardless of iteration, all integer generic attributes (8, 3, 4) must always be set
      const faceMetaCalls = log.vertexAttribI4uiCalls.filter((c) => c.index === GPU_SKIN_ATTR.FACE_META);
      expect(faceMetaCalls.length).toBe(i + 1);

      if (useK8) {
        // When useK8 is true, JOINTS2 (10) must be bound via vertexAttribIPointer (UNSIGNED_SHORT)
        const latestJoints2IPointer = [...log.vertexAttribIPointers].reverse().find(
          (p) => p.index === GPU_SKIN_ATTR.JOINTS2
        );
        expect(latestJoints2IPointer).toBeDefined();
        expect(latestJoints2IPointer?.type).toBe(gl.UNSIGNED_SHORT);
        expect(latestJoints2IPointer?.offset).toBe(STATIC_GPU_VERTEX_STRIDE_L1_BYTES + 16);

        // WEIGHTS2 (9) must be bound via vertexAttribPointer (FLOAT)
        const latestWeights2Pointer = [...log.vertexAttribPointers].reverse().find(
          (p) => p.index === GPU_SKIN_ATTR.WEIGHTS2
        );
        expect(latestWeights2Pointer).toBeDefined();
        expect(latestWeights2Pointer?.type).toBe(gl.FLOAT);
      } else {
        // When useK8 is false, JOINTS2 (10) must be disabled and vertexAttribI4ui(10, 0, 0, 0, 0) called
        expect(log.disabledAttribs).toContain(GPU_SKIN_ATTR.JOINTS2);
        expect(log.disabledAttribs).toContain(GPU_SKIN_ATTR.WEIGHTS2);

        const latestJoints2I4ui = [...log.vertexAttribI4uiCalls].reverse().find(
          (c) => c.index === GPU_SKIN_ATTR.JOINTS2
        );
        expect(latestJoints2I4ui).toBeDefined();
        expect(latestJoints2I4ui).toEqual({ index: 10, x: 0, y: 0, z: 0, w: 0 });

        const latestWeights2Float = [...log.vertexAttrib4fCalls].reverse().find(
          (c) => c.index === GPU_SKIN_ATTR.WEIGHTS2
        );
        expect(latestWeights2Float).toBeDefined();
        expect(latestWeights2Float).toEqual({ index: 9, x: 0, y: 0, z: 0, w: 0 });
      }
    }
  });

  it('1.2. Level2 stride calculation aligns correctly when useK8 toggles', () => {
    const { gl, log } = createChallengerMockWebGL2();

    // With isLevel2 = true and useK8 = true
    bindStaticGpuSkinVaoAttributes(
      gl,
      mockVao,
      mockVboStatic,
      mockVboUntangle,
      mockIbo,
      true, // isLevel2
      true, // useK8
      false
    );

    const joints2L2 = log.vertexAttribIPointers.find((p) => p.index === GPU_SKIN_ATTR.JOINTS2);
    expect(joints2L2?.offset).toBe(STATIC_GPU_VERTEX_STRIDE_L2_BYTES + 16);
    expect(joints2L2?.stride).toBe(STATIC_GPU_VERTEX_STRIDE_L2_BYTES + 24);
  });
});

// ============================================================================
// PROBE 2: RigWorker Heavy Concurrent Aborts, Tab Switches & Race Conditions
// ============================================================================

describe('Challenger Probe 2: RigWorker Heavy Concurrency & Race Condition Resilience', () => {
  const origWindow = (globalThis as Record<string, unknown>).window;
  const origWorker = (globalThis as Record<string, unknown>).Worker;
  const origDocument = (globalThis as Record<string, unknown>).document;

  beforeEach(() => {
    terminateRigWorkerNow();
  });

  afterEach(() => {
    terminateRigWorkerNow();
    if (origWindow !== undefined) {
      Object.defineProperty(globalThis, 'window', { value: origWindow, configurable: true, writable: true });
    } else {
      delete (globalThis as Record<string, unknown>).window;
    }
    if (origWorker !== undefined) {
      Object.defineProperty(globalThis, 'Worker', { value: origWorker, configurable: true, writable: true });
    } else {
      delete (globalThis as Record<string, unknown>).Worker;
    }
    if (origDocument !== undefined) {
      Object.defineProperty(globalThis, 'document', { value: origDocument, configurable: true, writable: true });
    } else {
      delete (globalThis as Record<string, unknown>).document;
    }
  });

  it('2.1. 50 concurrent requests with rapid cancellations, abortions, and channel overrides settle cleanly without unhandled rejection', async () => {
    class DynamicWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;

      postMessage(data: { id: number }) {
        setTimeout(() => {
          this.onmessage?.({
            data: {
              id: data.id,
              ok: true,
              mesh: {
                id: `mesh_${data.id}`,
                creatureClass: 'humanoid',
                vertices: new Float32Array(32),
                indices: new Uint16Array(12),
                bounds: { minX: 0, minY: 0, maxX: 64, maxY: 64 },
                bones: [],
                totalVertices: 4,
                totalTriangles: 2,
              },
              elapsedMs: 2.0,
            },
          } as MessageEvent);
        }, 5);
      }

      terminate() {}
    }

    Object.defineProperty(globalThis, 'window', { value: globalThis, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'Worker', { value: DynamicWorkerMock, configurable: true, writable: true });

    const dummyRgba = new Uint8ClampedArray(64 * 64 * 4).fill(255);
    const anat = defaultDrawingAnatomy();

    const unhandledRejections: unknown[] = [];
    const rejectionHandler = (evt: PromiseRejectionEvent | unknown) => {
      unhandledRejections.push(evt);
    };
    const proc = (globalThis as Record<string, unknown>).process as {
      on?: (event: string, handler: (err: unknown) => void) => void;
      off?: (event: string, handler: (err: unknown) => void) => void;
    } | undefined;
    if (proc && typeof proc.on === 'function') {
      proc.on('unhandledRejection', rejectionHandler);
    }

    const promises: Promise<unknown>[] = [];
    const abortControllers: AbortController[] = [];

    // Fire 50 concurrent jobs across 5 channels
    for (let i = 0; i < 50; i++) {
      const ch = `channel_${i % 5}`;
      const ac = new AbortController();
      abortControllers.push(ac);

      const p = buildHumanoidMeshAsync(dummyRgba, 64, 64, anat, undefined, {
        channelKey: ch,
        signal: ac.signal,
      }).catch((err) => {
        return { aborted: true, err };
      });

      promises.push(p);

      if (i % 3 === 0) {
        ac.abort();
      }
      if (i % 7 === 0) {
        cancelRigChannel(ch);
      }
      if (i === 25) {
        terminateRigWorkerNow();
      }
    }

    const results = await Promise.all(promises);
    expect(results.length).toBe(50);

    if (proc && typeof proc.off === 'function') {
      proc.off('unhandledRejection', rejectionHandler);
    }

    // Zero unhandled rejections escaped!
    expect(unhandledRejections.length).toBe(0);

    // After all chaotic aborts, worker client must NOT be permanently locked out
    terminateRigWorkerNow();
    const cleanJob = await buildHumanoidMeshAsync(dummyRgba, 64, 64, anat);
    expect(cleanJob).not.toBeNull();
    expect(cleanJob?.creatureClass).toBe('humanoid');
  });
});

// ============================================================================
// PROBE 3: PuppetEngine Extreme Limb Rotations (+90°, -90°) & Boundary Canvas
// ============================================================================

/** Lightweight software Canvas + 2D shim for running DOM canvas pipelines in Node Vitest */
function installChallengerCanvasEnv<T>(fn: () => Promise<T> | T): Promise<T> | T {
  const prevDoc = (globalThis as Record<string, unknown>).document;
  const prevImgData = (globalThis as Record<string, unknown>).ImageData;
  const prevHtmlCanvas = (globalThis as Record<string, unknown>).HTMLCanvasElement;

  class MockImageData {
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

  class MockCanvas {
    width = 160;
    height = 160;
    _buf = new Uint8ClampedArray(160 * 160 * 4);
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
        fillStyle: '#000',
        strokeStyle: '#000',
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
        stroke() {},
        fill() {},
        fillRect() {},
        clearRect() {},
        clip() {},
        drawImage() {},
        getImageData: (x: number, y: number, w: number, h: number) => {
          self.ensureBuf();
          const out = new Uint8ClampedArray(w * h * 4);
          for (let row = 0; row < h; row++) {
            const sy = y + row;
            if (sy < 0 || sy >= self.height) continue;
            for (let col = 0; col < w; col++) {
              const sx = x + col;
              if (sx < 0 || sx >= self.width) continue;
              const sIdx = (sy * self.width + sx) * 4;
              const dIdx = (row * w + col) * 4;
              out[dIdx] = self._buf[sIdx];
              out[dIdx + 1] = self._buf[sIdx + 1];
              out[dIdx + 2] = self._buf[sIdx + 2];
              out[dIdx + 3] = self._buf[sIdx + 3];
            }
          }
          return new MockImageData(out, w, h);
        },
        putImageData: (img: MockImageData, x: number, y: number) => {
          self.ensureBuf();
          for (let row = 0; row < img.height; row++) {
            const dy = y + row;
            if (dy < 0 || dy >= self.height) continue;
            for (let col = 0; col < img.width; col++) {
              const dx = x + col;
              if (dx < 0 || dx >= self.width) continue;
              const sIdx = (row * img.width + col) * 4;
              const dIdx = (dy * self.width + dx) * 4;
              self._buf[dIdx] = img.data[sIdx];
              self._buf[dIdx + 1] = img.data[sIdx + 1];
              self._buf[dIdx + 2] = img.data[sIdx + 2];
              self._buf[dIdx + 3] = img.data[sIdx + 3];
            }
          }
        },
        createImageData: (w: number, h: number) => new MockImageData(w, h),
      };
    }
    toBlob(cb: (b: Blob) => void) {
      cb(new Blob([this._buf], { type: 'image/png' }));
    }
  }

  const mockDoc = {
    createElement: (tag: string) => {
      if (tag === 'canvas') return new MockCanvas();
      return {};
    },
  };

  (globalThis as Record<string, unknown>).document = mockDoc;
  (globalThis as Record<string, unknown>).ImageData = MockImageData;
  (globalThis as Record<string, unknown>).HTMLCanvasElement = MockCanvas;

  try {
    const res = fn();
    if (res && typeof (res as Promise<unknown>).then === 'function') {
      return (res as Promise<T>).finally(() => {
        if (prevDoc !== undefined) {
          (globalThis as Record<string, unknown>).document = prevDoc;
        } else {
          delete (globalThis as Record<string, unknown>).document;
        }
        if (prevImgData !== undefined) {
          (globalThis as Record<string, unknown>).ImageData = prevImgData;
        } else {
          delete (globalThis as Record<string, unknown>).ImageData;
        }
        if (prevHtmlCanvas !== undefined) {
          (globalThis as Record<string, unknown>).HTMLCanvasElement = prevHtmlCanvas;
        } else {
          delete (globalThis as Record<string, unknown>).HTMLCanvasElement;
        }
      });
    }
    return res;
  } finally {
    if (prevDoc !== undefined) {
      (globalThis as Record<string, unknown>).document = prevDoc;
    } else {
      delete (globalThis as Record<string, unknown>).document;
    }
    if (prevImgData !== undefined) {
      (globalThis as Record<string, unknown>).ImageData = prevImgData;
    } else {
      delete (globalThis as Record<string, unknown>).ImageData;
    }
    if (prevHtmlCanvas !== undefined) {
      (globalThis as Record<string, unknown>).HTMLCanvasElement = prevHtmlCanvas;
    } else {
      delete (globalThis as Record<string, unknown>).HTMLCanvasElement;
    }
  }
}

describe('Challenger Probe 3: Puppet Joint Cap & Extreme Limb Rotations (+90°, -90°)', () => {
  function makeMockPuppetRig(): PuppetRig {
    return {
      id: 'rig_challenger',
      name: 'ChallengerRig',
      sourceBlobKey: 'blob_src',
      sourceW: 200,
      sourceH: 300,
      totalFrames: 10,
      parts: [
        {
          id: 'root_torso',
          name: 'Gövde',
          parentId: null,
          blobKey: 'blob_torso',
          x: 50,
          y: 80,
          w: 100,
          h: 140,
          pivotX: 50,
          pivotY: 70,
          zIndex: 1,
        },
        {
          id: 'limb_arm_l',
          name: 'Sol Kol',
          parentId: 'root_torso',
          blobKey: 'blob_arm_l',
          x: 20,
          y: 90,
          w: 40,
          h: 80,
          pivotX: 30,
          pivotY: 10,
          zIndex: 2,
        },
        {
          id: 'limb_leg_r',
          name: 'Sağ Bacak',
          parentId: 'root_torso',
          blobKey: 'blob_leg_r',
          x: 110,
          y: 200,
          w: 40,
          h: 90,
          pivotX: 20,
          pivotY: 12,
          zIndex: 0,
        },
      ],
      keyframes: [],
    };
  }

  function createMock2DContext(): { ctx: CanvasRenderingContext2D; transforms: number[][] } {
    const transforms: number[][] = [];
    const ctx = {
      save: vi.fn(),
      restore: vi.fn(),
      transform: vi.fn((m0: number, m1: number, m2: number, m3: number, m4: number, m5: number) => {
        transforms.push([m0, m1, m2, m3, m4, m5]);
      }),
      drawImage: vi.fn(),
      fillRect: vi.fn(),
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      clip: vi.fn(),
      getImageData: vi.fn(() => ({
        data: new Uint8ClampedArray(17 * 17 * 4).fill(255),
        width: 17,
        height: 17,
      })),
      createImageData: vi.fn((w: number, h: number) => ({
        data: new Uint8ClampedArray(w * h * 4),
        width: w,
        height: h,
      })),
      putImageData: vi.fn(),
    } as unknown as CanvasRenderingContext2D;

    return { ctx, transforms };
  }

  it('3.1. extreme limb rotation angles (+90°, -90°, +180°, -180°) produce strictly finite matrices and invariant pivots', () => {
    const rig = makeMockPuppetRig();
    const extremeAnglesDeg = [90, -90, 180, -180, 360, -720];

    for (const angle of extremeAnglesDeg) {
      rig.keyframes = [
        {
          id: 'kf_0',
          frame: 0,
          easing: 'linear',
          transforms: {
            limb_arm_l: { dx: 0, dy: 0, rotation: angle, scaleX: 1, scaleY: 1 },
            limb_leg_r: { dx: 0, dy: 0, rotation: -angle, scaleX: 1, scaleY: 1 },
          },
        },
      ];

      const geom = computeRigWorldGeometry(rig, 0, 400, 600);
      expect(geom.fitScale).toBeGreaterThan(0);
      expect(Number.isFinite(geom.fitScale)).toBe(true);

      for (const [, boneGeom] of geom.joints.entries()) {
        expect(Number.isFinite(boneGeom.pivotX)).toBe(true);
        expect(Number.isFinite(boneGeom.pivotY)).toBe(true);
        expect(Number.isFinite(boneGeom.centerX)).toBe(true);
        expect(Number.isFinite(boneGeom.centerY)).toBe(true);
        expect(Number.isFinite(boneGeom.worldRotationRad)).toBe(true);
      }
    }
  });

  it('3.2. renderPuppetFrame executes cleanly with 0 exceptions under extreme limb rotation (+90° / -90°)', async () => {
    const rig = makeMockPuppetRig();
    rig.keyframes = [
      {
        id: 'kf_0',
        frame: 0,
        easing: 'linear',
        transforms: {
          limb_arm_l: { dx: 0, dy: 0, rotation: 90, scaleX: 1, scaleY: 1 },
          limb_leg_r: { dx: 0, dy: 0, rotation: -90, scaleX: 1, scaleY: 1 },
        },
      },
    ];

    const { ctx, transforms } = createMock2DContext();
    const dummyBitmap = {} as CanvasImageSource;
    const partBitmaps = new Map<string, CanvasImageSource>([
      ['blob_torso', dummyBitmap],
      ['blob_arm_l', dummyBitmap],
      ['blob_leg_r', dummyBitmap],
    ]);

    await expect(
      renderPuppetFrame(ctx, rig, 0, 400, 600, { partBitmaps })
    ).resolves.not.toThrow();

    // Verify all applied transform matrix values are valid finite real numbers
    expect(transforms.length).toBeGreaterThanOrEqual(3);
    for (const mat of transforms) {
      for (const val of mat) {
        expect(Number.isFinite(val)).toBe(true);
        expect(Number.isNaN(val)).toBe(false);
      }
    }
  });

  it('3.3. autoSplitCanvasToPuppetParts handles transparent / boundary input gracefully in canvas environment', async () => {
    await installChallengerCanvasEnv(async () => {
      const sw = 100;
      const sh = 120;
      const srcCanvas = document.createElement('canvas');
      srcCanvas.width = sw;
      srcCanvas.height = sh;

      let blobSeq = 0;
      const saveLeasedBlob = async () => `blob_challenger_${++blobSeq}`;
      const fakeLease: TransientBlobLeaseContext = {
        scope: 'guest',
        saveLeasedBlob,
        leaseBlob: saveLeasedBlob,
        pinExistingKey: () => {},
        commit: () => {},
      };

      // Even if canvas is blank/zero, autoSplit safely completes without unhandled exceptions
      const parts = await autoSplitCanvasToPuppetParts(srcCanvas, 'tr', { lease: fakeLease });
      expect(Array.isArray(parts)).toBe(true);
    });
  });
});

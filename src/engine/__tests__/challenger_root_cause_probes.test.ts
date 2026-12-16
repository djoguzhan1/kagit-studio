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


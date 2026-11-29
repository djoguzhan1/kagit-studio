import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  WEBGL2_RETRY_BASE_MS,
  probeWebGL2Capabilities,
  resetAdaptiveTierForTests,
} from '../deviceTierEngine';
import {
  resetWebGL2RendererForTests,
  shrinkWebGLMasterBuffersFor2DMode,
  trimWebGLIdleBuffers,
} from '../webglSkinnedRenderer';
import {
  getActiveGpuCharacterHandleCount,
  getOrCreateGpuCharacterHandle,
  syncResourcePoolContextEpoch,
  trimIdleGpuCharacterHandlesByAgeMs,
} from '../webglResourcePool';
import {
  RIG_WORKER_WATCHDOG_MS,
  buildSilhouetteMeshAsync,
  cancelRigChannel,
  computeDepthAndNormalAsync,
  terminateRigWorkerNow,
} from '../rigWorkerClient';
import {
  runGifEncode,
  runPaperProcess,
  runSmartFloodFill,
  terminatePaperWorkerNow,
} from '../paperWorkerClient';
import {
  ExportCancelledError,
  encodeFramesToMp4WebCodecs,
  isExportCancelledError,
} from '../videoExportEngine';
import {
  MediaCaptureError,
  acquireManagedUserMedia,
  getActiveManagedMediaLeaseCount,
  purgeAllManagedMediaLeases,
} from '../mediaCaptureGuard';
import { scopeEpochGuard } from '../scopeEpochGuard';
import type { ConformingSkinnedMesh } from '../conformingMeshEngine';

function createMockGlContext(opts?: { lost?: boolean; renderer?: string }) {
  let lost = Boolean(opts?.lost);
  let deletedTextures = 0;
  let deletedBuffers = 0;
  let deletedVaos = 0;
  const UNMASKED_RENDERER = 0x9246;

  const gl = {
    RENDERER: 0x1f01,
    MAX_SAMPLES: 0x8d57,
    MAX_TEXTURE_SIZE: 0x0d33,
    TEXTURE_2D: 0x0de1,
    RGBA8: 0x8058,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    FLOAT: 0x1406,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    CLAMP_TO_EDGE: 0x812f,
    LINEAR: 0x2601,
    NEAREST: 0x2600,
    UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
    UNPACK_ALIGNMENT: 0x0cf5,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    INVALID_INDEX: 0xffffffff,
    OUT_OF_MEMORY: 0x0505,
    FRAMEBUFFER: 0x8d40,
    RENDERBUFFER: 0x8d41,
    isContextLost: () => lost,
    setLost: (v: boolean) => {
      lost = v;
    },
    getStats: () => ({ deletedTextures, deletedBuffers, deletedVaos }),
    getError: () => 0,
    getExtension: (name: string) => {
      if (name === 'WEBGL_debug_renderer_info') {
        return { UNMASKED_RENDERER_WEBGL: UNMASKED_RENDERER };
      }
      if (name === 'WEBGL_lose_context') {
        return { loseContext: () => {} };
      }
      return null;
    },
    getParameter: (pname: number) => {
      if (pname === UNMASKED_RENDERER || pname === 0x1f01) {
        return opts?.renderer ?? 'ANGLE (Apple, Apple M3 Pro, OpenGL 4.1)';
      }
      if (pname === 0x8d57) return 4;
      if (pname === 0x0d33) return 8192;
      return 0;
    },
    createTexture: () => ({ kind: 'tex' }),
    deleteTexture: () => {
      deletedTextures += 1;
    },
    bindTexture: () => {},
    pixelStorei: () => {},
    texParameteri: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    createBuffer: () => ({ kind: 'buf' }),
    deleteBuffer: () => {
      deletedBuffers += 1;
    },
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    createVertexArray: () => ({ kind: 'vao' }),
    deleteVertexArray: () => {
      deletedVaos += 1;
    },
    bindVertexArray: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribIPointer: () => {},
    createFramebuffer: () => ({ kind: 'fbo' }),
    deleteFramebuffer: () => {},
    bindFramebuffer: () => {},
    createRenderbuffer: () => ({ kind: 'rbo' }),
    deleteRenderbuffer: () => {},
    bindRenderbuffer: () => {},
    renderbufferStorageMultisample: () => {},
    createShader: () => ({ kind: 'sh' }),
    deleteShader: () => {},
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    createProgram: () => ({ kind: 'prog' }),
    deleteProgram: () => {},
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    getUniformBlockIndex: () => 0,
    uniformBlockBinding: () => {},
    getUniformLocation: () => ({ kind: 'uloc' }),
  };

  return gl;
}

describe('F2-06 QA-0 Adversarial Chaos Suite 2 — WebGL2 Recovery/Trim, Worker Coalescing/Copy-Safety, MP4 Cancel & Capture Guard', () => {
  const origDocument = globalThis.document;
  const origWindow = globalThis.window;
  const origWorker = globalThis.Worker;
  const origNavigator = globalThis.navigator;
  const origWebGL2 = (globalThis as Record<string, unknown>).WebGL2RenderingContext;
  const origVideoEncoder = (globalThis as Record<string, unknown>).VideoEncoder;
  const origVideoFrame = (globalThis as Record<string, unknown>).VideoFrame;

  beforeEach(() => {
    scopeEpochGuard.resetForTests('guest');
    purgeAllManagedMediaLeases();
    terminateRigWorkerNow();
    terminatePaperWorkerNow();
    resetAdaptiveTierForTests();
    resetWebGL2RendererForTests();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    purgeAllManagedMediaLeases();
    terminateRigWorkerNow();
    terminatePaperWorkerNow();
    resetAdaptiveTierForTests();
    resetWebGL2RendererForTests();

    Object.defineProperty(globalThis, 'document', {
      value: origDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'window', {
      value: origWindow,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'Worker', {
      value: origWorker,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'navigator', {
      value: origNavigator,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'WebGL2RenderingContext', {
      value: origWebGL2,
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
  });

  it('1. avoids permanent WebGL2 lockout on hidden-tab or transient TDR failures, recovers after cooldown/visibility, and trims 100% of GPU handles on session purge (VETO-S1-09, VETO-S3-11, VETO-S2-12)', async () => {
    let visibilityState: 'hidden' | 'visible' = 'hidden';
    let allowGlContext = false;
    let getContextCalls = 0;
    const docListeners = new Map<string, Set<() => void>>();
    const mockGl = createMockGlContext();

    class FakeWebGL2RenderingContext {}
    Object.defineProperty(globalThis, 'WebGL2RenderingContext', {
      value: FakeWebGL2RenderingContext,
      configurable: true,
      writable: true,
    });

    Object.defineProperty(globalThis, 'document', {
      value: {
        get visibilityState() {
          return visibilityState;
        },
        addEventListener(evt: string, fn: () => void) {
          if (!docListeners.has(evt)) docListeners.set(evt, new Set());
          docListeners.get(evt)!.add(fn);
        },
        removeEventListener(evt: string, fn: () => void) {
          docListeners.get(evt)?.delete(fn);
        },
        createElement(tag: string) {
          expect(tag).toBe('canvas');
          let cw = 16;
          let ch = 16;
          return {
            get width() {
              return cw;
            },
            set width(v: number) {
              cw = v;
            },
            get height() {
              return ch;
            },
            set height(v: number) {
              ch = v;
            },
            addEventListener() {},
            getContext(kind: string) {
              if (kind === 'webgl2') {
                getContextCalls += 1;
                return allowGlContext ? (mockGl as unknown as WebGL2RenderingContext) : null;
              }
              if (kind === '2d') {
                const rgba = new Uint8ClampedArray(Math.max(1, cw) * Math.max(1, ch) * 4);
                rgba.fill(200);
                return {
                  getImageData: () => ({ width: cw, height: ch, data: rgba }),
                };
              }
              return null;
            },
          };
        },
      },
      configurable: true,
      writable: true,
    });

    let fakeNow = 1_000_000;
    vi.spyOn(Date, 'now').mockImplementation(() => fakeNow);

    // 6 failures while tab is hidden MUST NOT permanently latch CPU-only mode or escalate backoff beyond base!
    for (let i = 0; i < 6; i++) {
      const snap = probeWebGL2Capabilities();
      expect(snap.supported).toBe(false);
      fakeNow += WEBGL2_RETRY_BASE_MS + 10;
    }

    // Tab becomes visible & GPU driver recovers -> immediate recovery without waiting 15s backoff!
    visibilityState = 'visible';
    allowGlContext = true;
    for (const fn of docListeners.get('visibilitychange') ?? []) {
      fn();
    }

    const recoveredSnap = probeWebGL2Capabilities();
    expect(recoveredSnap.supported).toBe(true);
    expect(recoveredSnap.softwareRenderer).toBe(false);

    // Also verify visible transient TDR cooldown (`1500ms` suppresses spin, then recovers cleanly)
    resetAdaptiveTierForTests();
    allowGlContext = false;
    const beforeCalls = getContextCalls;
    expect(probeWebGL2Capabilities().supported).toBe(false);
    expect(getContextCalls).toBe(beforeCalls + 1);

    // Within 1500ms cooldown window, repeated calls MUST NOT spin `canvas.getContext('webgl2')`!
    fakeNow += 400;
    allowGlContext = true;
    expect(probeWebGL2Capabilities().supported).toBe(false);
    expect(getContextCalls).toBe(beforeCalls + 1);

    // Past cooldown window -> succeeds and caches hardware capability!
    fakeNow += WEBGL2_RETRY_BASE_MS + 50;
    expect(probeWebGL2Capabilities().supported).toBe(true);

    // Populate a live GpuCharacterHandle at frame 0 (`ageFrames === 0`) and verify session purge frees 100% of VRAM!
    syncResourcePoolContextEpoch(1);
    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = 32;
    srcCanvas.height = 32;
    const dummyMesh: ConformingSkinnedMesh = {
      vertexCount: 4,
      restUV: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
      triangles: new Uint16Array([0, 1, 2, 0, 2, 3]),
      boneIndices: new Uint16Array(16),
      boneWeights: new Float32Array([
        1, 0, 0, 0,
        1, 0, 0, 0,
        1, 0, 0, 0,
        1, 0, 0, 0,
      ]),
      vertexShade: new Float32Array([1, 1, 1, 1]),
      bones: [],
    } as unknown as ConformingSkinnedMesh;

    const handle = getOrCreateGpuCharacterHandle(
      mockGl as unknown as WebGL2RenderingContext,
      1,
      0,
      srcCanvas,
      dummyMesh
    );
    expect(handle).not.toBeNull();
    expect(getActiveGpuCharacterHandleCount()).toBe(1);

    // Trigger session purge (`VETO-S2-12` & `VETO-S3-11`: calls `trimWebGLIdleBuffers(0)` -> `trimIdleGpuCharacterHandlesByAgeMs(0)`)
    await scopeEpochGuard.runSessionPurgeHooks('usr_gpu_a', 'guest');
    shrinkWebGLMasterBuffersFor2DMode();

    expect(getActiveGpuCharacterHandleCount()).toBe(0);
    expect(mockGl.getStats().deletedTextures).toBeGreaterThanOrEqual(2);
    expect(mockGl.getStats().deletedBuffers).toBeGreaterThanOrEqual(4);
    expect(mockGl.getStats().deletedVaos).toBeGreaterThanOrEqual(2);
    expect(trimIdleGpuCharacterHandlesByAgeMs(0)).toBe(0);
    expect(trimWebGLIdleBuffers(0)).toBe(0);
    expect(RIG_WORKER_WATCHDOG_MS).toBe(8_000);
  });

  it('2. rigWorkerClient coalesces 60Hz channel updates without killing the warm Worker, and paperWorkerClient snapshots input buffers synchronously at call-time (VETO-S1-08)', async () => {
    let rigSpawnCount = 0;
    let rigTerminateCount = 0;
    const pendingWorkerReplies: Array<() => void> = [];
    const postedPaperInputs: Uint8ClampedArray[] = [];

    class MockControlledWorker {
      public onmessage: ((ev: MessageEvent) => void) | null = null;
      public onerror: ((ev: ErrorEvent) => void) | null = null;
      public onmessageerror: (() => void) | null = null;
      private readonly isRig: boolean;

      constructor(url: URL | string) {
        this.isRig = String(url).includes('rigWorker');
        if (this.isRig) rigSpawnCount += 1;
      }

      postMessage(data: Record<string, unknown>) {
        if (this.isRig) {
          const id = data.id as number;
          const w = (data.width as number) || 4;
          const h = (data.height as number) || 4;
          pendingWorkerReplies.push(() => {
            const bytes = w * h * 4;
            this.onmessage?.({
              data: {
                id,
                ok: true,
                depthBuffer: new ArrayBuffer(bytes),
                normalBuffer: new ArrayBuffer(bytes),
                mesh: { vertexCount: 4 },
              },
            } as MessageEvent);
          });
          return;
        }

        // PaperWorker message: record the exact pixel bytes received by Worker
        const payload = data.payload as Record<string, unknown>;
        if (payload?.rgba instanceof Uint8ClampedArray) {
          postedPaperInputs.push(new Uint8ClampedArray(payload.rgba));
        } else if (payload?.targetRgba instanceof Uint8ClampedArray) {
          postedPaperInputs.push(new Uint8ClampedArray(payload.targetRgba));
        }
        pendingWorkerReplies.push(() => {
          const type = data.type as string;
          const id = data.id as number;
          if (type === 'paper') {
            const p = payload as { rgba: Uint8ClampedArray; width: number; height: number };
            this.onmessage?.({
              data: {
                id,
                ok: true,
                result: {
                  rgba: new Uint8ClampedArray(p.rgba),
                  warpedOriginalRgba: new Uint8ClampedArray(p.rgba),
                  width: p.width,
                  height: p.height,
                  centroidX: 0.5,
                  centroidY: 0.5,
                },
              },
            } as MessageEvent);
          } else if (type === 'fill') {
            const p = payload as { targetRgba: Uint8ClampedArray };
            this.onmessage?.({
              data: { id, ok: true, result: { rgba: new Uint8ClampedArray(p.targetRgba) } },
            } as MessageEvent);
          }
        });
      }

      terminate() {
        if (this.isRig) rigTerminateCount += 1;
      }
    }

    Object.defineProperty(globalThis, 'window', {
      value: globalThis,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'Worker', {
      value: MockControlledWorker,
      configurable: true,
      writable: true,
    });

    const sampleRgba = new Uint8ClampedArray(4 * 4 * 4).fill(128);

    // Fire 6 rapid updates on the SAME `channelKey: 'drag:arm'` while job #1 is in-flight!
    const p1 = computeDepthAndNormalAsync(sampleRgba, 4, 4, { channelKey: 'drag:arm' });
    const p2 = computeDepthAndNormalAsync(sampleRgba, 4, 4, { channelKey: 'drag:arm' });
    const p3 = computeDepthAndNormalAsync(sampleRgba, 4, 4, { channelKey: 'drag:arm' });
    const p4 = computeDepthAndNormalAsync(sampleRgba, 4, 4, { channelKey: 'drag:arm' });
    const p5 = computeDepthAndNormalAsync(sampleRgba, 4, 4, { channelKey: 'drag:arm' });
    const p6 = computeDepthAndNormalAsync(sampleRgba, 4, 4, { channelKey: 'drag:arm' });

    // Superseded jobs p1..p5 reject with AbortError, and `worker.terminate()` is NEVER called!
    await expect(p1).rejects.toMatchObject({ name: 'AbortError' });
    await expect(p2).rejects.toMatchObject({ name: 'AbortError' });
    await expect(p3).rejects.toMatchObject({ name: 'AbortError' });
    await expect(p4).rejects.toMatchObject({ name: 'AbortError' });
    await expect(p5).rejects.toMatchObject({ name: 'AbortError' });
    expect(rigSpawnCount).toBe(1);
    expect(rigTerminateCount).toBe(0);

    // Finish in-flight job #1 on the warm Worker -> p6 is immediately dispatched onto the SAME Worker!
    expect(pendingWorkerReplies).toHaveLength(1);
    pendingWorkerReplies.shift()!();
    expect(pendingWorkerReplies).toHaveLength(1);
    pendingWorkerReplies.shift()!();

    const finalRes = await p6;
    expect(finalRes.normalRgba.length).toBe(64);
    expect(rigSpawnCount).toBe(1);
    expect(rigTerminateCount).toBe(0);

    // Explicit `cancelRigChannel` on an in-flight request ALSO settles caller without terminating the warm Worker!
    const pCancel = buildSilhouetteMeshAsync(sampleRgba, 4, 4, { channelKey: 'drag:cancel' });
    cancelRigChannel('drag:cancel');
    await expect(pCancel).rejects.toMatchObject({ name: 'AbortError' });
    expect(rigTerminateCount).toBe(0);
    pendingWorkerReplies.shift()?.();

    // PaperWorker input buffer copy-safety: mutate caller's buffer synchronously while queued behind job 1!
    const bufJob1 = new Uint8ClampedArray(16).fill(11);
    const bufJob2 = new Uint8ClampedArray(16).fill(222);

    const job1Promise = runSmartFloodFill({
      targetRgba: bufJob1,
      width: 2,
      height: 2,
      startX: 0,
      startY: 0,
      fillColor: [255, 0, 0, 255],
      tolerance: 10,
      expandPx: 0,
      gapClosePx: 0,
    });
    const job2Promise = runPaperProcess({
      rgba: bufJob2,
      width: 2,
      height: 2,
      corners: [
        { x: 0, y: 0 },
        { x: 2, y: 0 },
        { x: 2, y: 2 },
        { x: 0, y: 2 },
      ],
      outWidth: 2,
      outHeight: 2,
      transparentBg: true,
      preserveColor: false,
      sensitivity: 0.5,
      inkStrength: 0.8,
      stripBluePencil: false,
      stripRedPencil: false,
    });

    // Mutate BOTH caller buffers to 0x00 immediately before the Worker even dequeues job 2!
    bufJob1.fill(0);
    bufJob2.fill(0);

    pendingWorkerReplies.shift()!(); // settles job 1 and dispatches job 2
    pendingWorkerReplies.shift()!(); // settles job 2

    const [res1, res2] = await Promise.all([job1Promise, job2Promise]);
    expect(res1[0]).toBe(11);
    expect(res2.rgba[0]).toBe(222);
    expect(postedPaperInputs[0][0]).toBe(11);
    expect(postedPaperInputs[1][0]).toBe(222);

    // Aborting `runGifEncode` rejects with AbortError and NEVER falls back to synchronous UI-thread GIF encoding!
    const gifAbort = new AbortController();
    const gifPromise = runGifEncode(
      {
        width: 4,
        height: 4,
        delayCs: 8,
        frames: [{ rgba: new Uint8ClampedArray(64).fill(255), hold: 1 }],
      },
      { signal: gifAbort.signal }
    );
    gifAbort.abort();
    await expect(gifPromise).rejects.toMatchObject({ name: 'AbortError' });
  });

  it('3. videoExportEngine returns null when WebCodecs is missing, throws on 0 frames, and throws ExportCancelledError (never null!) on signal.abort() or shouldAbort() (VETO-S3-08)', async () => {
    Object.defineProperty(globalThis, 'VideoEncoder', {
      value: undefined,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoFrame', {
      value: undefined,
      configurable: true,
      writable: true,
    });

    // Rule A: Missing WebCodecs returns `null` cleanly
    const missingRes = await encodeFramesToMp4WebCodecs({
      width: 640,
      height: 360,
      fps: 12,
      totalFrames: 4,
      drawFrame: () => {},
    });
    expect(missingRes).toBeNull();

    // Rule C: 0 frames rejects explicitly (never returns null)
    await expect(
      encodeFramesToMp4WebCodecs({
        width: 640,
        height: 360,
        fps: 12,
        totalFrames: 0,
        drawFrame: () => {},
      })
    ).rejects.toThrow(/exportErrEmptyFrames/);

    // Rule B (pre-aborted signal even when WebCodecs is missing!): MUST throw ExportCancelledError, NOT null!
    const preAborted = new AbortController();
    preAborted.abort();
    await expect(
      encodeFramesToMp4WebCodecs({
        width: 640,
        height: 360,
        fps: 12,
        totalFrames: 4,
        drawFrame: () => {},
        signal: preAborted.signal,
      })
    ).rejects.toSatisfy((err: unknown) => isExportCancelledError(err) && err instanceof ExportCancelledError);

    // Rule B (mid-encode `signal.abort()` & `shouldAbort() === true` with WebCodecs active):
    // MUST throw ExportCancelledError (never null!) and close VideoEncoder cleanly!
    let encoderClosedCount = 0;
    class MockVideoEncoder {
      public state: 'unconfigured' | 'configured' | 'closed' = 'unconfigured';
      public encodeQueueSize = 0;
      static async isConfigSupported(cfg: VideoEncoderConfig) {
        return { supported: true, config: cfg };
      }
      configure() {
        this.state = 'configured';
      }
      encode() {}
      async flush() {}
      close() {
        this.state = 'closed';
        encoderClosedCount += 1;
      }
      addEventListener() {}
      removeEventListener() {}
    }

    class MockVideoFrame {
      close() {}
    }

    Object.defineProperty(globalThis, 'VideoEncoder', {
      value: MockVideoEncoder,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'VideoFrame', {
      value: MockVideoFrame,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'document', {
      value: {
        createElement: () => ({
          width: 640,
          height: 360,
          getContext: () => ({ fillRect() {}, clearRect() {} }),
        }),
      },
      configurable: true,
      writable: true,
    });

    const midController = new AbortController();
    let drawnFrames = 0;
    await expect(
      encodeFramesToMp4WebCodecs({
        width: 640,
        height: 360,
        fps: 12,
        totalFrames: 10,
        signal: midController.signal,
        drawFrame: () => {
          drawnFrames += 1;
          if (drawnFrames === 2) {
            midController.abort();
          }
        },
      })
    ).rejects.toSatisfy((err: unknown) => isExportCancelledError(err));
    expect(encoderClosedCount).toBe(1);

    let drawnViaShouldAbort = 0;
    await expect(
      encodeFramesToMp4WebCodecs({
        width: 640,
        height: 360,
        fps: 12,
        totalFrames: 8,
        shouldAbort: () => drawnViaShouldAbort >= 2,
        drawFrame: () => {
          drawnViaShouldAbort += 1;
        },
      })
    ).rejects.toSatisfy((err: unknown) => isExportCancelledError(err));
    expect(encoderClosedCount).toBe(2);
  });

  it('4. acquireManagedUserMedia immediately stops all late-resolving hardware tracks when aborted while pending (liveTracks === 0)', async () => {
    const createFakeStream = () => {
      const listeners = new Map<string, Set<() => void>>();
      const makeTrack = (kind: 'audio' | 'video') => {
        let state: 'live' | 'ended' = 'live';
        let stopCalls = 0;
        return {
          kind,
          get readyState() {
            return state;
          },
          get stopCalls() {
            return stopCalls;
          },
          stop() {
            stopCalls += 1;
            state = 'ended';
          },
          addEventListener(evt: string, fn: () => void) {
            if (!listeners.has(`${kind}:${evt}`)) listeners.set(`${kind}:${evt}`, new Set());
            listeners.get(`${kind}:${evt}`)!.add(fn);
          },
          removeEventListener(evt: string, fn: () => void) {
            listeners.get(`${kind}:${evt}`)?.delete(fn);
          },
          emitUnexpectedEnded() {
            state = 'ended';
            for (const fn of listeners.get(`${kind}:ended`) ?? []) {
              fn();
            }
          },
        };
      };
      const audioTrack = makeTrack('audio');
      const videoTrack = makeTrack('video');
      const tracks = [audioTrack, videoTrack];
      return {
        stream: {
          getTracks: () => tracks,
        } as unknown as MediaStream,
        tracks,
      };
    };

    let resolvePendingPrompt!: (s: MediaStream) => void;
    Object.defineProperty(globalThis, 'navigator', {
      value: {
        mediaDevices: {
          getUserMedia: vi.fn(
            () =>
              new Promise<MediaStream>((resolve) => {
                resolvePendingPrompt = resolve;
              })
          ),
        },
      },
      configurable: true,
      writable: true,
    });

    const abortCtrl = new AbortController();
    const pendingLeasePromise = acquireManagedUserMedia(
      { audio: true, video: true },
      { signal: abortCtrl.signal }
    );

    // User cancels/unmounts BEFORE browser permission dialog resolves
    abortCtrl.abort();
    await expect(pendingLeasePromise).rejects.toSatisfy(
      (err: unknown) => err instanceof MediaCaptureError && err.kind === 'aborted'
    );

    // Browser OS permission prompt resolves 25ms AFTER abort -> tracks MUST be stopped on the spot!
    const lateHardware = createFakeStream();
    resolvePendingPrompt(lateHardware.stream);
    await new Promise<void>((r) => setTimeout(r, 10));

    const liveTracks = lateHardware.tracks.filter((t) => t.readyState === 'live').length;
    expect(liveTracks).toBe(0);
    expect(lateHardware.tracks[0].stopCalls).toBe(1);
    expect(lateHardware.tracks[1].stopCalls).toBe(1);
    expect(getActiveManagedMediaLeaseCount()).toBe(0);

    // Also verify active lease hot-unplug callback vs intentional `release()`
    const activeHardware = createFakeStream();
    (navigator.mediaDevices.getUserMedia as ReturnType<typeof vi.fn>).mockResolvedValueOnce(
      activeHardware.stream
    );

    let unexpectedEnds = 0;
    const lease = await acquireManagedUserMedia(
      { audio: true, video: true },
      { onHardwareTrackEnded: () => (unexpectedEnds += 1) }
    );
    expect(getActiveManagedMediaLeaseCount()).toBe(1);

    // Simulate USB mic unplug on track 0 -> sibling video track is ALSO stopped and callback fires once
    activeHardware.tracks[0].emitUnexpectedEnded();
    expect(unexpectedEnds).toBe(1);
    expect(lease.isReleased).toBe(true);
    expect(activeHardware.tracks.filter((t) => t.readyState === 'live')).toHaveLength(0);
    expect(getActiveManagedMediaLeaseCount()).toBe(0);
  });
});

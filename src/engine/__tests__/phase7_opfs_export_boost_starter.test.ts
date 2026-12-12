import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  IOS_JETSAM_LIMIT_BYTES,
  OPFS_MEMORY_CEILING_BYTES,
  OpfsStreamingWriter,
  attachOpfsWriterWorkerHandlers,
  type OpfsAccessHandleLike,
  type OpfsFinalizeResult,
  type OpfsWriterStats,
  type OpfsWriterWorkerRequest,
  type OpfsWriterWorkerResponse,
  type WorkerMessageScopeLike,
} from '../opfsWriterWorker';
import {
  ExportCancelledError,
  SAFARI_MIN_NATIVE_MUX_VERSION,
  detectSafariVersion,
  exportVideoStreamed,
  muxVideoAudioForSafari,
} from '../videoExportEngine';
import {
  BOOST_POLL_TIMEOUT_MS,
  BOOST_RECIPE_MAX_BYTES,
  buildBoostMultipartFormData,
  prepareBoostRecipePayload,
  submitAndPollBoostRender,
  uploadBoostAssetMultipart,
} from '../boostClient';
import {
  STARTER_PACK_BASE_PATH,
  clearStarterPackCache,
  loadStarterPackAsset,
  loadStarterPackManifest,
  preloadStarterPackEssentials,
} from '../starterPackLoader';
import { exportVideoWithBoostOrLocal } from '../exportEngine';

function createMockOpfsHandle() {
  const writes: Array<{ data: Uint8Array; at?: number }> = [];
  let flushCalls = 0;
  let closed = false;

  const handle: OpfsAccessHandleLike & { getFile(): Promise<Blob> } = {
    write(buffer: BufferSource | Uint8Array, options?: { at?: number }) {
      const view =
        buffer instanceof Uint8Array
          ? new Uint8Array(buffer)
          : ArrayBuffer.isView(buffer)
            ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
            : new Uint8Array(buffer);
      const copy = new Uint8Array(view.byteLength);
      copy.set(view);
      writes.push({ data: copy, at: options?.at });
      return copy.byteLength;
    },
    flush() {
      flushCalls += 1;
    },
    close() {
      closed = true;
    },
    async getFile(): Promise<Blob> {
      let totalSize = 0;
      let cursor = 0;
      for (const w of writes) {
        const start = w.at ?? cursor;
        const end = start + w.data.byteLength;
        if (end > totalSize) totalSize = end;
        cursor = end;
      }
      const writtenBytes = new Uint8Array(totalSize);
      cursor = 0;
      for (const w of writes) {
        const start = w.at ?? cursor;
        writtenBytes.set(w.data, start);
        cursor = start + w.data.byteLength;
      }
      return new Blob([writtenBytes]);
    },
  };

  return {
    handle,
    writes,
    get flushCalls() {
      return flushCalls;
    },
    get closed() {
      return closed;
    },
  };
}

function makeJsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('Phase 7: OPFS Streaming Writer, Safari Mux, Boost Client, Starter Pack & E2E Export', () => {
  beforeEach(() => {
    clearStarterPackCache();
  });

  describe('1. OPFS Streaming Writer (opfsWriterWorker)', () => {
    it('enforces 150 MiB memory ceiling strictly below 260 MiB iOS Jetsam limit', () => {
      expect(OPFS_MEMORY_CEILING_BYTES).toBe(150 * 1024 * 1024);
      expect(IOS_JETSAM_LIMIT_BYTES).toBe(260 * 1024 * 1024);
      expect(OPFS_MEMORY_CEILING_BYTES).toBeLessThan(IOS_JETSAM_LIMIT_BYTES);
    });

    it('flushes sequentially to mock OpfsAccessHandleLike, bounds peakBufferedBytes, and finalizes accurately', async () => {
      const mock = createMockOpfsHandle();
      const writer = new OpfsStreamingWriter();
      const flushThresholdBytes = 1024;
      const maxMemoryBytes = 4096;

      await writer.init('test-stream.mp4', {
        handle: mock.handle,
        flushThresholdBytes,
        maxMemoryBytes,
      });

      const chunkA = new Uint8Array(600).fill(0x11);
      const chunkB = new Uint8Array(600).fill(0x22);
      const chunkC = new Uint8Array(1500).fill(0x33);
      const chunkD = new Uint8Array(300).fill(0x44);

      await writer.writeChunk(chunkA);
      await writer.writeChunk(chunkB);
      await writer.writeChunk(chunkC);
      await writer.writeChunk(chunkD);

      const finalized = await writer.finalize();

      expect(finalized.usedOpfs).toBe(true);
      expect(finalized.totalBytesWritten).toBe(600 + 600 + 1500 + 300);
      expect(finalized.flushCount).toBeGreaterThan(0);
      expect(finalized.peakBufferedBytes).toBeLessThanOrEqual(maxMemoryBytes);
      expect(mock.closed).toBe(true);
      expect(mock.flushCalls).toBe(1);

      const writtenTotal = mock.writes.reduce((sum, w) => sum + w.data.byteLength, 0);
      expect(writtenTotal).toBe(finalized.totalBytesWritten);

      const fileBlob = await mock.handle.getFile();
      expect(fileBlob.size).toBe(finalized.totalBytesWritten);
    });

    it('abort() clears buffers, closes handle safely, and rejects subsequent writes', async () => {
      const mock = createMockOpfsHandle();
      const writer = new OpfsStreamingWriter();

      await writer.init('aborted-stream.mp4', {
        handle: mock.handle,
        flushThresholdBytes: 4096,
      });

      await writer.writeChunk(new Uint8Array(512).fill(0xaa));
      await writer.abort();

      expect(mock.closed).toBe(true);
      await expect(writer.writeChunk(new Uint8Array(64))).rejects.toThrow();
    });
  });

  describe('2. Safari <26 Mux & Streamed Export (videoExportEngine)', () => {
    it('detectSafariVersion classifies Safari 18/25, Safari 26+, Chrome, and Edge correctly', () => {
      expect(SAFARI_MIN_NATIVE_MUX_VERSION).toBe(26);

      const safari18 = detectSafariVersion(
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15'
      );
      expect(safari18).toEqual({
        isSafari: true,
        majorVersion: 18,
        requiresServerMux: true,
      });

      const safari25 = detectSafariVersion(
        'Mozilla/5.0 (iPhone; CPU iPhone OS 19_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/25.0 Mobile/15E148 Safari/604.1'
      );
      expect(safari25).toEqual({
        isSafari: true,
        majorVersion: 25,
        requiresServerMux: true,
      });

      const safari26 = detectSafariVersion(
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 16_0) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15'
      );
      expect(safari26).toEqual({
        isSafari: true,
        majorVersion: 26,
        requiresServerMux: false,
      });

      const chrome = detectSafariVersion(
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
      );
      expect(chrome).toEqual({
        isSafari: false,
        majorVersion: null,
        requiresServerMux: false,
      });

      const edge = detectSafariVersion(
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0'
      );
      expect(edge).toEqual({
        isSafari: false,
        majorVersion: null,
        requiresServerMux: false,
      });
    });

    it('muxVideoAudioForSafari routes Safari <26 to serverMuxUrl and falls back locally when offline', async () => {
      const safari18Ua =
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15';
      const inputChunk = new Uint8Array([0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70]);
      const muxedBytes = new Uint8Array(512).fill(0x55);

      const okFetch = vi.fn<typeof fetch>(async () => {
        return new Response(muxedBytes, {
          status: 200,
          headers: { 'Content-Type': 'video/mp4' },
        });
      });

      const serverResult = await muxVideoAudioForSafari({
        videoChunks: [inputChunk],
        width: 1280,
        height: 720,
        fps: 24,
        userAgent: safari18Ua,
        serverMuxUrl: 'https://mux.example.com/api/mux',
        fetchFn: okFetch,
      });

      expect(okFetch).toHaveBeenCalledTimes(1);
      expect(serverResult.mode).toBe('safari-server-mux');
      expect(serverResult.blob.size).toBe(muxedBytes.byteLength);
      expect(serverResult.peakMemoryBytes).toBeLessThanOrEqual(OPFS_MEMORY_CEILING_BYTES);

      const offlineFetch = vi.fn<typeof fetch>(async () => {
        throw new Error('Network offline');
      });

      const fallbackResult = await muxVideoAudioForSafari({
        videoChunks: [inputChunk],
        width: 1280,
        height: 720,
        fps: 24,
        userAgent: safari18Ua,
        serverMuxUrl: 'https://mux.example.com/api/mux',
        fetchFn: offlineFetch,
      });

      expect(fallbackResult.mode).toBe('local-mp4-mux');
      expect(fallbackResult.blob.size).toBe(inputChunk.byteLength);
      expect(fallbackResult.bytesWritten).toBe(inputChunk.byteLength);
    });

    it('exportVideoStreamed streams frames sequentially through OpfsStreamingWriter, reports progress, and respects AbortSignal', async () => {
      const mockOpfs = createMockOpfsHandle();
      const progressEvents: number[] = [];

      const streamed = await exportVideoStreamed({
        frameCount: 4,
        width: 640,
        height: 360,
        fps: 24,
        opfsHandle: mockOpfs.handle,
        renderFrame: (idx) => new Uint8Array(256).fill(idx + 1),
        onProgress: (p) => progressEvents.push(p),
      });

      expect(streamed.frameCount).toBe(4);
      expect(streamed.totalBytesWritten).toBe(4 * 256);
      expect(streamed.peakMemoryBytes).toBeLessThanOrEqual(OPFS_MEMORY_CEILING_BYTES);
      expect(streamed.blob.size).toBe(4 * 256);
      expect(progressEvents).toEqual([0.25, 0.5, 0.75, 1]);
      expect(mockOpfs.closed).toBe(true);

      const controller = new AbortController();
      await expect(
        exportVideoStreamed({
          frameCount: 5,
          width: 640,
          height: 360,
          fps: 24,
          signal: controller.signal,
          renderFrame: (idx) => {
            if (idx === 1) {
              controller.abort();
            }
            return new Uint8Array(128);
          },
        })
      ).rejects.toThrow(ExportCancelledError);
    });
  });

  describe('3. /boost Client (boostClient)', () => {
    it('enforces 2 MiB recipe ceiling, rejects non-serializable recipes, and exposes 210s poll timeout', () => {
      expect(BOOST_RECIPE_MAX_BYTES).toBe(2 * 1024 * 1024);
      expect(BOOST_POLL_TIMEOUT_MS).toBe(210_000);

      const small = prepareBoostRecipePayload({ project: 'demo', frames: 12 });
      expect(small.ok).toBe(true);
      if (small.ok) {
        expect(small.byteLength).toBeLessThanOrEqual(BOOST_RECIPE_MAX_BYTES);
      }

      const oversizedString = 'a'.repeat(BOOST_RECIPE_MAX_BYTES + 1);
      const tooLarge = prepareBoostRecipePayload({ blob: oversizedString });
      expect(tooLarge).toEqual({
        ok: false,
        byteLength: expect.any(Number),
        maxBytes: BOOST_RECIPE_MAX_BYTES,
        error: 'RECIPE_TOO_LARGE',
      });
      expect(tooLarge.byteLength).toBeGreaterThan(BOOST_RECIPE_MAX_BYTES);

      const circular: Record<string, unknown> = {};
      circular.self = circular;
      const nonSerializable = prepareBoostRecipePayload(circular);
      expect(nonSerializable).toEqual({
        ok: false,
        byteLength: 0,
        maxBytes: BOOST_RECIPE_MAX_BYTES,
        error: 'RECIPE_NOT_SERIALIZABLE',
      });
    });

    it('buildBoostMultipartFormData and uploadBoostAssetMultipart include recipe, audio, and assets', async () => {
      const audioBytes = new Uint8Array([1, 2, 3, 4]);
      const mascotBytes = new Uint8Array([5, 6, 7, 8]);

      const built = buildBoostMultipartFormData({
        recipe: { id: 'r1', fps: 24 },
        audio: audioBytes,
        audioFilename: 'voice.wav',
        assets: { 'hero.png': mascotBytes },
      });

      expect(built.formData.get('recipe')).toBeInstanceOf(Blob);
      expect(built.formData.get('audio')).toBeInstanceOf(Blob);
      expect(built.formData.get('hero.png')).toBeInstanceOf(Blob);

      let capturedUrl = '';
      let capturedBody: BodyInit | null | undefined;
      const mockFetch = vi.fn<typeof fetch>(async (input, init) => {
        capturedUrl = String(input);
        capturedBody = init?.body;
        return makeJsonResponse({ jobId: 'job-upload-1', status: 'queued' }, 200);
      });

      const uploaded = await uploadBoostAssetMultipart({
        baseUrl: 'https://boost.example.com/',
        recipe: { id: 'r1' },
        audio: audioBytes,
        assets: { 'hero.png': mascotBytes },
        fetchFn: mockFetch,
      });

      expect(uploaded.ok).toBe(true);
      expect(capturedUrl).toBe('https://boost.example.com/api/boost/render-multipart');
      expect(capturedBody).toBeInstanceOf(FormData);
    });

    it('submitAndPollBoostRender handles HTTP 200 local-webcodecs fallback, polling completion, and 210s timeout', async () => {
      // 1. HTTP 200 fallback signal
      const fallbackFetch = vi.fn<typeof fetch>(async () =>
        makeJsonResponse({ fallback: 'local-webcodecs', reason: 'worker_busy' }, 200)
      );
      const fallbackRes = await submitAndPollBoostRender({
        recipe: { fps: 24 },
        fetchFn: fallbackFetch,
      });
      expect(fallbackRes.status).toBe('fallback');
      if (fallbackRes.status === 'fallback') {
        expect(fallbackRes.fallback).toBe('local-webcodecs');
      }

      // 2. Poll until completed
      let pollStep = 0;
      const pollFetch = vi.fn<typeof fetch>(async (input) => {
        const url = String(input);
        if (url.endsWith('/api/boost/render')) {
          return makeJsonResponse({ jobId: 'job-42', status: 'queued' }, 200);
        }
        pollStep += 1;
        if (pollStep === 1) {
          return makeJsonResponse({ jobId: 'job-42', status: 'processing', progress: 0.5 }, 200);
        }
        return makeJsonResponse(
          {
            jobId: 'job-42',
            status: 'completed',
            outputUrl: 'https://cdn.example.com/renders/job-42.mp4',
            sha256: 'deadbeef',
          },
          200
        );
      });

      const completedRes = await submitAndPollBoostRender({
        recipe: { fps: 24 },
        fetchFn: pollFetch,
        sleepFn: async () => {},
      });
      expect(completedRes).toMatchObject({
        status: 'completed',
        jobId: 'job-42',
        outputUrl: 'https://cdn.example.com/renders/job-42.mp4',
        sha256: 'deadbeef',
      });

      // 3. Timeout cleanly when elapsed >= 210_000 ms
      let clockMs = 1_000;
      const timeoutFetch = vi.fn<typeof fetch>(async (input) => {
        const url = String(input);
        if (url.endsWith('/api/boost/render')) {
          return makeJsonResponse({ jobId: 'job-slow', status: 'queued' }, 200);
        }
        return makeJsonResponse({ jobId: 'job-slow', status: 'processing', progress: 0.2 }, 200);
      });

      const timeoutRes = await submitAndPollBoostRender({
        recipe: { fps: 24 },
        fetchFn: timeoutFetch,
        nowFn: () => clockMs,
        sleepFn: async () => {
          clockMs += BOOST_POLL_TIMEOUT_MS;
        },
      });
      expect(timeoutRes.status).toBe('timeout');
      if (timeoutRes.status === 'timeout') {
        expect(timeoutRes.elapsedMs).toBeGreaterThanOrEqual(BOOST_POLL_TIMEOUT_MS);
        expect(timeoutRes.pollTimeoutMs).toBe(BOOST_POLL_TIMEOUT_MS);
      }
    });
  });

  describe('4. /starter-pack/v1/ Loader (starterPackLoader)', () => {
    it('loads and caches valid remote manifest, and falls back to embedded-fallback when offline or HTTP non-200', async () => {
      expect(STARTER_PACK_BASE_PATH).toBe('/starter-pack/v1/');

      const remoteManifest = {
        schemaVersion: 1,
        packId: 'remote-pack',
        version: '1.2.0',
        characters: [
          {
            id: 'horned-baron',
            name: 'Şapkalı Baron',
            kind: 'humanoid',
            assetPath: 'characters/horned-baron.png',
            essential: true,
          },
        ],
        worlds: [
          {
            id: 'rainy',
            name: 'Yağmurlu Gece',
            essential: true,
          },
        ],
        audio: [],
      };

      const okFetch = vi.fn<typeof fetch>(async () => makeJsonResponse(remoteManifest, 200));

      const first = await loadStarterPackManifest({
        baseUrl: 'https://assets.example.com/',
        fetchFn: okFetch,
      });
      expect(first.source).toBe('remote-starter-pack');
      expect(first.manifest.packId).toBe('remote-pack');
      expect(okFetch).toHaveBeenCalledTimes(1);

      const second = await loadStarterPackManifest({
        baseUrl: 'https://assets.example.com',
        fetchFn: okFetch,
      });
      expect(second.source).toBe('remote-starter-pack');
      expect(okFetch).toHaveBeenCalledTimes(1);

      clearStarterPackCache();

      const errorFetch = vi.fn<typeof fetch>(async () => makeJsonResponse({ error: 'nope' }, 503));
      const fallbackFromHttp = await loadStarterPackManifest({ fetchFn: errorFetch });
      expect(fallbackFromHttp.source).toBe('embedded-fallback');
      expect(fallbackFromHttp.manifest.schemaVersion).toBe(1);
      expect(fallbackFromHttp.manifest.characters.length).toBeGreaterThan(0);
      expect(fallbackFromHttp.manifest.worlds.length).toBeGreaterThan(0);

      clearStarterPackCache();

      const offlineFetch = vi.fn<typeof fetch>(async () => {
        throw new Error('Offline');
      });
      const preloaded = await preloadStarterPackEssentials({ fetchFn: offlineFetch });
      expect(preloaded.source).toBe('embedded-fallback');
      expect(preloaded.manifest.characters.length).toBeGreaterThan(0);
    });

    it('blocks single & double-encoded path traversal, caches valid relative assets, and resets on clearStarterPackCache()', async () => {
      const dummyFetch = vi.fn<typeof fetch>(
        async () => new Response(new Uint8Array([10, 20, 30, 40]), { status: 200 })
      );

      await expect(
        loadStarterPackAsset('../secret.txt', { fetchFn: dummyFetch })
      ).rejects.toThrow();
      await expect(
        loadStarterPackAsset('%252e%252e%252fsecret.txt', { fetchFn: dummyFetch })
      ).rejects.toThrow();
      await expect(
        loadStarterPackAsset('https://evil.com/payload.png', { fetchFn: dummyFetch })
      ).rejects.toThrow();
      await expect(
        loadStarterPackAsset('javascript:alert(1)', { fetchFn: dummyFetch })
      ).rejects.toThrow();
      expect(dummyFetch).not.toHaveBeenCalled();

      const firstLoad = await loadStarterPackAsset('characters/horned-baron.png', {
        fetchFn: dummyFetch,
      });
      expect(firstLoad.fromCache).toBe(false);
      expect(firstLoad.url).toBe('/starter-pack/v1/characters/horned-baron.png');
      expect(Array.from(firstLoad.bytes)).toEqual([10, 20, 30, 40]);

      const cachedLoad = await loadStarterPackAsset('characters/horned-baron.png', {
        fetchFn: dummyFetch,
      });
      expect(cachedLoad.fromCache).toBe(true);
      expect(dummyFetch).toHaveBeenCalledTimes(1);

      clearStarterPackCache();

      const reloaded = await loadStarterPackAsset('characters/horned-baron.png', {
        fetchFn: dummyFetch,
      });
      expect(reloaded.fromCache).toBe(false);
      expect(dummyFetch).toHaveBeenCalledTimes(2);
    });
  });

  describe('5. End-to-End exportVideoWithBoostOrLocal (exportEngine)', () => {
    it('downgrades seamlessly to local exportVideoStreamed when /boost returns HTTP 200 { fallback: "local-webcodecs" }', async () => {
      const mockOpfs = createMockOpfsHandle();
      const boostFallbackFetch = vi.fn<typeof fetch>(async () =>
        makeJsonResponse({ fallback: 'local-webcodecs', reason: 'cloud_queue_full' }, 200)
      );

      const result = await exportVideoWithBoostOrLocal({
        recipe: { version: 1, fps: 24, frames: 3 },
        frameCount: 3,
        width: 640,
        height: 360,
        fps: 24,
        filename: 'baron-e2e.mp4',
        fetchFn: boostFallbackFetch,
        opfsHandle: mockOpfs.handle,
        renderFrame: (idx) => new Uint8Array(512).fill(idx + 1),
      });

      expect(boostFallbackFetch).toHaveBeenCalledTimes(1);
      expect(result.source).toBe('local-streamed');
      expect(result.mode).toBe('local-mp4-mux');
      expect(result.fallbackReason).toBe('cloud_queue_full');
      expect(result.blob).toBeInstanceOf(Blob);
      expect(result.blob?.size).toBe(3 * 512);
      expect(result.totalBytesWritten).toBe(3 * 512);
      expect(result.peakMemoryBytes).toBeLessThanOrEqual(OPFS_MEMORY_CEILING_BYTES);
      expect(mockOpfs.closed).toBe(true);
    });
  });

  describe('6. Faz 7 A-to-Z Audit Regression Tests', () => {
    it('attachOpfsWriterWorkerHandlers executes full message protocol (init, writeChunk, getStats, finalize, getFinalizedFile, abort)', async () => {
      const waiters = new Map<string | number, (res: OpfsWriterWorkerResponse) => void>();
      const scope: WorkerMessageScopeLike = {
        onmessage: null,
        postMessage(message: OpfsWriterWorkerResponse) {
          if (message.id !== undefined) {
            const resolve = waiters.get(message.id);
            if (resolve) {
              waiters.delete(message.id);
              resolve(message);
            }
          }
        },
      };

      const attached = attachOpfsWriterWorkerHandlers(scope);
      expect(attached).toBe(true);
      expect(typeof scope.onmessage).toBe('function');

      const send = (req: OpfsWriterWorkerRequest): Promise<OpfsWriterWorkerResponse> =>
        new Promise((resolve) => {
          waiters.set(req.id!, resolve);
          scope.onmessage!({ data: req } as MessageEvent<OpfsWriterWorkerRequest>);
        });

      const initRes = await send({
        id: 'req-init',
        type: 'init',
        filename: 'worker-protocol.mp4',
      });
      expect(initRes).toEqual({ id: 'req-init', type: 'init', ok: true });

      const chunk1 = new Uint8Array([1, 2, 3, 4]);
      const chunk2 = new Uint8Array([5, 6, 7, 8, 9]);

      const write1Res = await send({ id: 'req-w1', type: 'writeChunk', chunk: chunk1 });
      expect(write1Res.ok).toBe(true);
      expect((write1Res.result as OpfsWriterStats).totalBytesWritten).toBe(4);

      const write2Res = await send({ id: 'req-w2', type: 'writeChunk', chunk: chunk2 });
      expect(write2Res.ok).toBe(true);
      expect((write2Res.result as OpfsWriterStats).totalBytesWritten).toBe(9);

      const statsRes = await send({ id: 'req-stats', type: 'getStats' });
      expect(statsRes.ok).toBe(true);
      expect((statsRes.result as OpfsWriterStats).totalBytesWritten).toBe(9);

      const finRes = await send({ id: 'req-fin', type: 'finalize' });
      expect(finRes.ok).toBe(true);
      const finalized = finRes.result as OpfsFinalizeResult;
      expect(finalized.filename).toBe('worker-protocol.mp4');
      expect(finalized.totalBytesWritten).toBe(9);

      const fileRes = await send({ id: 'req-file', type: 'getFinalizedFile' });
      expect(fileRes.ok).toBe(true);
      const fileBlob = fileRes.result as Blob;
      expect(fileBlob).toBeInstanceOf(Blob);
      expect(fileBlob.size).toBe(9);
      const readBack = new Uint8Array(await fileBlob.arrayBuffer());
      expect(Array.from(readBack)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);

      const abortRes = await send({ id: 'req-abort', type: 'abort' });
      expect(abortRes).toEqual({ id: 'req-abort', type: 'abort', ok: true });

      const afterAbortFileRes = await send({ id: 'req-file-2', type: 'getFinalizedFile' });
      expect(afterAbortFileRes.ok).toBe(true);
      expect(afterAbortFileRes.result).toBeNull();
    });

    it('exportVideoStreamed falls back cleanly via writer.getFinalizedFile() when navigator.storage.getDirectory rejects at runtime', async () => {
      const getDirectoryMock = vi.fn(async () => {
        throw new DOMException('OPFS unavailable in incognito/quota mode', 'QuotaExceededError');
      });

      vi.stubGlobal('navigator', {
        storage: {
          getDirectory: getDirectoryMock,
        },
      });

      try {
        const result = await exportVideoStreamed({
          frameCount: 3,
          width: 640,
          height: 360,
          fps: 24,
          renderFrame: (idx) => new Uint8Array([idx + 10, idx + 20, idx + 30, idx + 40]),
        });

        expect(getDirectoryMock).toHaveBeenCalledTimes(1);
        expect(result.totalBytesWritten).toBe(12);
        expect(result.blob).toBeInstanceOf(Blob);
        expect(result.blob.size).toBe(12);

        const bytes = new Uint8Array(await result.blob.arrayBuffer());
        expect(Array.from(bytes)).toEqual([
          10, 20, 30, 40,
          11, 21, 31, 41,
          12, 22, 32, 42,
        ]);
      } finally {
        vi.unstubAllGlobals();
      }
    });

    it('exportEngine Path 0 / streamed export does NOT route non-Safari Chrome exports to serverMuxUrl when requiresServerMux is false', async () => {
      const chromeUa =
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
      expect(detectSafariVersion(chromeUa).requiresServerMux).toBe(false);

      const mockOpfs = createMockOpfsHandle();
      const calledUrls: string[] = [];
      const fetchSpy = vi.fn<typeof fetch>(async (input) => {
        const url = String(input);
        calledUrls.push(url);
        if (url.endsWith('/api/boost/render')) {
          return makeJsonResponse({ fallback: 'local-webcodecs', reason: 'use_local' }, 200);
        }
        throw new Error(`Unexpected serverMuxUrl call: ${url}`);
      });

      const streamed = await exportVideoStreamed({
        frameCount: 2,
        width: 640,
        height: 360,
        fps: 24,
        userAgent: chromeUa,
        serverMuxUrl: 'https://mux.example.com/api/mux',
        fetchFn: fetchSpy,
        opfsHandle: mockOpfs.handle,
        renderFrame: (idx) => new Uint8Array(64).fill(idx + 1),
      });

      expect(fetchSpy).not.toHaveBeenCalled();
      expect(streamed.mode).toBe('local-mp4-mux');
      expect(streamed.blob.size).toBe(128);

      const mockOpfsE2e = createMockOpfsHandle();
      const e2eResult = await exportVideoWithBoostOrLocal({
        recipe: { version: 1, fps: 24, frames: 2 },
        frameCount: 2,
        width: 640,
        height: 360,
        fps: 24,
        userAgent: chromeUa,
        serverMuxUrl: 'https://mux.example.com/api/mux',
        fetchFn: fetchSpy,
        opfsHandle: mockOpfsE2e.handle,
        renderFrame: (idx) => new Uint8Array(64).fill(idx + 2),
      });

      expect(calledUrls).toEqual(['/api/boost/render']);
      expect(e2eResult.source).toBe('local-streamed');
      expect(e2eResult.mode).toBe('local-mp4-mux');
      expect(e2eResult.blob?.size).toBe(128);
    });
  });
});

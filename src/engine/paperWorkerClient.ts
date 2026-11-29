import { scopeEpochGuard } from './scopeEpochGuard';
import type {
  AutoCornerParams,
  FloodFillParams,
  GifEncodeParams,
  GridSliceParams,
  PaperProcessParams,
  QuadCorners,
} from './paperWorker';

/**
 * Single-Flight FIFO, Watchdog-Protected, Idle-Reclaiming Client for `paperWorker.ts` (`VETO-S1-08`).
 * - Strictly `1 in-flight` FIFO execution so a hung/timed-out job never kills innocent concurrent ops.
 * - Call-time synchronous pixel snapshots (`slice()`) guarantee zero `Detached ArrayBuffer` or
 *   mutated canvas buffer races even while queued.
 * - Zero auto-retry and ZERO main-thread synchronous GIF fallback on timeout, abort, or browser
 *   Worker failure (eliminating 15–20s UI thread freezes on heavy GIF encodes).
 * - Automatically terminates idle Worker after `45_000 ms` and purges pending jobs on session switch.
 */

export const PAPER_WORKER_OP_TIMEOUT_MS = 10_000;
const GIF_MIN_TIMEOUT_MS = 15_000;
const GIF_MAX_TIMEOUT_MS = 60_000;
const GIF_MS_PER_FRAME = 450;
const PAPER_WORKER_IDLE_MS = 45_000;
const MAX_CONSECUTIVE_FAILURES = 3;
const FAILURE_COOLDOWN_MS = 5_000;

type PaperJobType = 'paper' | 'auto-corners' | 'fill' | 'grid-slice' | 'gif';

interface QueuedPaperJob {
  id: number;
  type: PaperJobType;
  timeoutMs: number;
  signal?: AbortSignal;
  buildMessage: () => { payload: unknown; transfers: Transferable[] };
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
  cleanupAbort?: () => void;
  settled: boolean;
}

let workerInstance: Worker | null = null;
let workerUnsupported = false;
let consecutiveFailures = 0;
let cooldownUntil = 0;
let idleTimer: ReturnType<typeof setTimeout> | null = null;
let watchdogTimer: ReturnType<typeof setTimeout> | null = null;
let seq = 1;
let inFlightJob: QueuedPaperJob | null = null;
const fifoQueue: QueuedPaperJob[] = [];

function makeAbortError(): Error {
  const err = new Error('PaperWorker request aborted');
  err.name = 'AbortError';
  return err;
}

function makeWorkerTimeoutError(): Error {
  const err = new Error('workerErrTimeout');
  err.name = 'TimeoutError';
  return err;
}

function isAbortOrTimeoutError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  return (
    err.name === 'AbortError' ||
    err.name === 'TimeoutError' ||
    err.message === 'workerErrTimeout'
  );
}

function clampGifTimeoutMs(frameCount: number): number {
  const scaled = Math.max(1, frameCount) * GIF_MS_PER_FRAME;
  return Math.max(GIF_MIN_TIMEOUT_MS, Math.min(GIF_MAX_TIMEOUT_MS, scaled));
}

function clearIdleTimer(): void {
  if (idleTimer !== null) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
}

function clearWatchdogTimer(): void {
  if (watchdogTimer !== null) {
    clearTimeout(watchdogTimer);
    watchdogTimer = null;
  }
}

function settleResolve(job: QueuedPaperJob, val: unknown): void {
  if (job.settled) return;
  job.settled = true;
  job.cleanupAbort?.();
  job.cleanupAbort = undefined;
  job.resolve(val);
}

function settleReject(job: QueuedPaperJob, err: Error): void {
  if (job.settled) return;
  job.settled = true;
  job.cleanupAbort?.();
  job.cleanupAbort = undefined;
  job.reject(err);
}

function scheduleIdleTerminate(): void {
  clearIdleTimer();
  if (!workerInstance || inFlightJob !== null || fifoQueue.length > 0) return;
  idleTimer = setTimeout(() => {
    idleTimer = null;
    if (inFlightJob === null && fifoQueue.length === 0) {
      terminatePaperWorkerNow();
    }
  }, PAPER_WORKER_IDLE_MS);
  (idleTimer as unknown as { unref?: () => void }).unref?.();
}

function disposeWorker(w: Worker | null): void {
  if (!w) return;
  w.onmessage = null;
  w.onerror = null;
  w.onmessageerror = null;
  try {
    w.terminate();
  } catch {
    // ignore terminate failure
  }
}

/** Explicitly terminates the idle or active PaperWorker instance (auto-respawns on next request) */
export function terminatePaperWorkerNow(): void {
  clearIdleTimer();
  clearWatchdogTimer();
  const prev = workerInstance;
  workerInstance = null;
  disposeWorker(prev);

  if (inFlightJob) {
    const active = inFlightJob;
    inFlightJob = null;
    settleReject(
      active,
      active.signal?.aborted ? makeAbortError() : new Error('PaperWorker terminated')
    );
  }
  while (fifoQueue.length > 0) {
    const queued = fifoQueue.shift()!;
    settleReject(
      queued,
      queued.signal?.aborted ? makeAbortError() : new Error('PaperWorker terminated')
    );
  }
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  while (fifoQueue.length > 0) {
    const queued = fifoQueue.shift()!;
    settleReject(queued, makeAbortError());
  }
  if (inFlightJob) {
    const active = inFlightJob;
    inFlightJob = null;
    settleReject(active, makeAbortError());
  }
  terminatePaperWorkerNow();
});

function armWatchdog(activeWorker: Worker, job: QueuedPaperJob): void {
  clearWatchdogTimer();
  watchdogTimer = setTimeout(() => {
    watchdogTimer = null;
    if (inFlightJob !== job) return;
    if (workerInstance === activeWorker) {
      workerInstance = null;
    }
    clearIdleTimer();
    disposeWorker(activeWorker);
    inFlightJob = null;

    // Timeout does NOT increment `consecutiveFailures` and NEVER retries or falls back to UI thread
    settleReject(job, job.signal?.aborted ? makeAbortError() : makeWorkerTimeoutError());
    pumpFifoQueue();
  }, job.timeoutMs);
  (watchdogTimer as unknown as { unref?: () => void }).unref?.();
}

function handleWorkerCrash(crashed: Worker, message: string): void {
  if (workerInstance === crashed) {
    workerInstance = null;
  }
  clearIdleTimer();
  clearWatchdogTimer();
  disposeWorker(crashed);

  consecutiveFailures++;
  if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
    cooldownUntil = Date.now() + FAILURE_COOLDOWN_MS;
  }

  if (inFlightJob) {
    const active = inFlightJob;
    inFlightJob = null;
    settleReject(active, active.signal?.aborted ? makeAbortError() : new Error(message));
  }

  if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
    while (fifoQueue.length > 0) {
      const queued = fifoQueue.shift()!;
      settleReject(queued, queued.signal?.aborted ? makeAbortError() : new Error(message));
    }
    return;
  }

  pumpFifoQueue();
}

function getOrSpawnWorker(): Worker | null {
  if (workerUnsupported || typeof Worker === 'undefined' || typeof window === 'undefined') {
    return null;
  }
  if (cooldownUntil > 0) {
    if (Date.now() < cooldownUntil) {
      return null;
    }
    cooldownUntil = 0;
    consecutiveFailures = 0;
  }
  if (workerInstance) return workerInstance;

  try {
    const w = new Worker(new URL('./paperWorker.ts', import.meta.url), {
      type: 'module',
    });
    w.onmessage = (e: MessageEvent) => {
      const { id, ok, result, error } = (e.data ?? {}) as {
        id: number;
        ok: boolean;
        result?: unknown;
        error?: string;
      };
      if (ok) {
        consecutiveFailures = 0;
      }
      const active = inFlightJob;
      if (!active || active.id !== id) {
        if (!inFlightJob && fifoQueue.length === 0) scheduleIdleTerminate();
        return;
      }
      clearWatchdogTimer();
      inFlightJob = null;

      if (active.signal?.aborted) {
        settleReject(active, makeAbortError());
      } else if (ok) {
        settleResolve(active, result);
      } else {
        settleReject(active, new Error(error ?? 'İşlem başarısız'));
      }
      pumpFifoQueue();
    };
    w.onerror = (err) => {
      handleWorkerCrash(w, err?.message || 'Worker hatası');
    };
    w.onmessageerror = () => {
      handleWorkerCrash(w, 'Worker mesaj ayrıştırma hatası');
    };
    workerInstance = w;
    return w;
  } catch {
    consecutiveFailures++;
    if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
      workerUnsupported = true;
    } else {
      cooldownUntil = Date.now() + FAILURE_COOLDOWN_MS;
    }
    return null;
  }
}

function pumpFifoQueue(): void {
  if (inFlightJob !== null) return;
  if (fifoQueue.length === 0) {
    scheduleIdleTerminate();
    return;
  }

  clearIdleTimer();
  const worker = getOrSpawnWorker();
  if (!worker) {
    while (fifoQueue.length > 0) {
      const job = fifoQueue.shift()!;
      settleReject(
        job,
        job.signal?.aborted ? makeAbortError() : new Error('PaperWorker unavailable')
      );
    }
    return;
  }

  while (fifoQueue.length > 0) {
    const next = fifoQueue.shift()!;
    if (next.settled || next.signal?.aborted) {
      settleReject(next, makeAbortError());
      continue;
    }
    inFlightJob = next;
    try {
      const { payload, transfers } = next.buildMessage();
      armWatchdog(worker, next);
      worker.postMessage({ id: next.id, type: next.type, payload }, transfers);
      return;
    } catch (postErr) {
      clearWatchdogTimer();
      inFlightJob = null;
      settleReject(next, postErr instanceof Error ? postErr : new Error(String(postErr)));
    }
  }

  scheduleIdleTerminate();
}

function enqueueSingleFlightPaperJob<T>(
  type: PaperJobType,
  timeoutMs: number,
  buildMessage: () => { payload: unknown; transfers: Transferable[] },
  opts?: { signal?: AbortSignal }
): Promise<T> {
  if (opts?.signal?.aborted) {
    return Promise.reject(makeAbortError());
  }

  const id = seq++;
  return new Promise<T>((resolve, reject) => {
    if (opts?.signal?.aborted) {
      reject(makeAbortError());
      return;
    }

    const job: QueuedPaperJob = {
      id,
      type,
      timeoutMs,
      signal: opts?.signal,
      buildMessage,
      resolve: (v) => resolve(v as T),
      reject,
      settled: false,
    };

    if (opts?.signal) {
      const sig = opts.signal;
      const onAbort = () => {
        const qIdx = fifoQueue.indexOf(job);
        if (qIdx >= 0) {
          fifoQueue.splice(qIdx, 1);
          settleReject(job, makeAbortError());
          if (!inFlightJob && fifoQueue.length === 0) {
            scheduleIdleTerminate();
          }
          return;
        }
        if (inFlightJob === job) {
          clearWatchdogTimer();
          inFlightJob = null;
          // Heavy `gif-encode` is single-flight: terminating immediately frees CPU & 8 MiB LZW
          // without harming any queued job (queued jobs have not been posted yet!).
          if (type === 'gif' || fifoQueue.length === 0) {
            const activeW = workerInstance;
            workerInstance = null;
            disposeWorker(activeW);
          }
          settleReject(job, makeAbortError());
          pumpFifoQueue();
        }
      };
      sig.addEventListener('abort', onAbort, { once: true });
      job.cleanupAbort = () => sig.removeEventListener('abort', onAbort);
    }

    fifoQueue.push(job);
    pumpFifoQueue();
  });
}

async function runInteractiveOpWithFallback<T>(
  type: Exclude<PaperJobType, 'gif'>,
  buildMessage: () => { payload: unknown; transfers: Transferable[] },
  fallback: () => Promise<T>,
  opts?: { signal?: AbortSignal }
): Promise<T> {
  if (opts?.signal?.aborted) {
    throw makeAbortError();
  }

  const worker = getOrSpawnWorker();
  if (!worker) {
    return fallback();
  }

  try {
    return await enqueueSingleFlightPaperJob<T>(
      type,
      PAPER_WORKER_OP_TIMEOUT_MS,
      buildMessage,
      opts
    );
  } catch (err) {
    // NEVER retry or fall back to main thread on explicit abort or watchdog timeout (`VETO-S1-08`)!
    if (isAbortOrTimeoutError(err)) {
      throw err;
    }
    if (opts?.signal?.aborted) {
      throw makeAbortError();
    }
    return fallback();
  }
}

export async function runPaperProcess(
  params: PaperProcessParams,
  opts?: { signal?: AbortSignal }
): Promise<{
  rgba: Uint8ClampedArray;
  warpedOriginalRgba: Uint8ClampedArray;
  width: number;
  height: number;
  centroidX: number;
  centroidY: number;
}> {
  if (opts?.signal?.aborted) throw makeAbortError();
  // Call-time copy prevents caller buffer mutation/detachment while waiting in FIFO queue
  const rgbaSnapshot = params.rgba.slice();
  const safeParams: PaperProcessParams = { ...params, rgba: rgbaSnapshot };

  return runInteractiveOpWithFallback(
    'paper',
    () => {
      const xferCopy = rgbaSnapshot.slice();
      return { payload: { ...safeParams, rgba: xferCopy }, transfers: [xferCopy.buffer] };
    },
    async () => {
      if (opts?.signal?.aborted) throw makeAbortError();
      const { processPaperScan } = await import('./paperWorker');
      return processPaperScan(safeParams);
    },
    opts
  );
}

export async function runAutoDetectCorners(
  params: AutoCornerParams,
  opts?: { signal?: AbortSignal }
): Promise<QuadCorners> {
  if (opts?.signal?.aborted) throw makeAbortError();
  const rgbaSnapshot = params.rgba.slice();
  const safeParams: AutoCornerParams = { ...params, rgba: rgbaSnapshot };

  const res = await runInteractiveOpWithFallback<{ corners: QuadCorners }>(
    'auto-corners',
    () => {
      const xferCopy = rgbaSnapshot.slice();
      return { payload: { ...safeParams, rgba: xferCopy }, transfers: [xferCopy.buffer] };
    },
    async () => {
      if (opts?.signal?.aborted) throw makeAbortError();
      const { detectPaperCorners } = await import('./paperWorker');
      return { corners: detectPaperCorners(safeParams) };
    },
    opts
  );
  return res.corners;
}

export async function runSmartFloodFill(
  params: FloodFillParams,
  opts?: { signal?: AbortSignal }
): Promise<Uint8ClampedArray> {
  if (opts?.signal?.aborted) throw makeAbortError();
  const targetSnapshot = params.targetRgba.slice();
  const barrierSnapshot = params.barrierRgba ? params.barrierRgba.slice() : undefined;
  const safeParams: FloodFillParams = {
    ...params,
    targetRgba: targetSnapshot,
    barrierRgba: barrierSnapshot,
  };

  const res = await runInteractiveOpWithFallback<{ rgba: Uint8ClampedArray }>(
    'fill',
    () => {
      const targetXfer = targetSnapshot.slice();
      const barrierXfer = barrierSnapshot ? barrierSnapshot.slice() : undefined;
      const transfers: Transferable[] = [targetXfer.buffer];
      if (barrierXfer) transfers.push(barrierXfer.buffer);
      return {
        payload: { ...safeParams, targetRgba: targetXfer, barrierRgba: barrierXfer },
        transfers,
      };
    },
    async () => {
      if (opts?.signal?.aborted) throw makeAbortError();
      const { smartFloodFill } = await import('./paperWorker');
      return { rgba: smartFloodFill(safeParams) };
    },
    opts
  );
  return res.rgba;
}

export async function runGridSlice(
  params: GridSliceParams,
  opts?: { signal?: AbortSignal }
): Promise<Uint8ClampedArray[]> {
  if (opts?.signal?.aborted) throw makeAbortError();
  const rgbaSnapshot = params.rgba.slice();
  const safeParams: GridSliceParams = { ...params, rgba: rgbaSnapshot };

  const res = await runInteractiveOpWithFallback<{ cells: Uint8ClampedArray[] }>(
    'grid-slice',
    () => {
      const xferCopy = rgbaSnapshot.slice();
      return { payload: { ...safeParams, rgba: xferCopy }, transfers: [xferCopy.buffer] };
    },
    async () => {
      if (opts?.signal?.aborted) throw makeAbortError();
      const { sliceGridCells } = await import('./paperWorker');
      return { cells: sliceGridCells(safeParams) };
    },
    opts
  );
  return res.cells;
}

export async function runGifEncode(
  params: GifEncodeParams,
  opts?: { signal?: AbortSignal }
): Promise<Blob> {
  if (opts?.signal?.aborted) {
    throw makeAbortError();
  }
  if (
    !params.frames ||
    params.frames.length === 0 ||
    !Number.isFinite(params.width) ||
    !Number.isFinite(params.height) ||
    params.width <= 0 ||
    params.height <= 0
  ) {
    throw new Error('exportErrEmptyFrames');
  }

  // Headless Node/Vitest environment (no browser Worker API): direct pure-JS execution
  if (typeof Worker === 'undefined' || typeof window === 'undefined') {
    const { encodeGif89a } = await import('./paperWorker');
    if (opts?.signal?.aborted) throw makeAbortError();
    const bytes = encodeGif89a(params);
    const exactBuf =
      bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
        ? (bytes.buffer as ArrayBuffer)
        : (bytes.slice().buffer as ArrayBuffer);
    return new Blob([exactBuf], { type: 'image/gif' });
  }

  // Browser path: snapshot frames synchronously at call-time, run strictly inside FIFO Worker,
  // and NEVER fall back to synchronous main-thread GIF encoding (`VETO-S1-08` zero UI freeze!).
  const clonedFrames = params.frames.map((f) => ({
    rgba: f.rgba.slice(),
    hold: f.hold,
  }));
  const timeoutMs = clampGifTimeoutMs(clonedFrames.length);

  const res = await enqueueSingleFlightPaperJob<{ bytes: Uint8Array }>(
    'gif',
    timeoutMs,
    () => {
      const transfers = clonedFrames.map((f) => f.rgba.buffer);
      return {
        payload: {
          width: params.width,
          height: params.height,
          delayCs: params.delayCs,
          frames: clonedFrames,
        } satisfies GifEncodeParams,
        transfers,
      };
    },
    opts
  );

  const exactBytes =
    res.bytes.byteOffset === 0 && res.bytes.byteLength === res.bytes.buffer.byteLength
      ? (res.bytes.buffer as ArrayBuffer)
      : (res.bytes.slice().buffer as ArrayBuffer);
  return new Blob([exactBytes], { type: 'image/gif' });
}

import type {
  AutoCornerParams,
  FloodFillParams,
  GifEncodeParams,
  GridSliceParams,
  PaperProcessParams,
  QuadCorners,
} from './paperWorker';

/**
 * Self-Healing, Idle-Reclaiming Client for `paperWorker.ts`.
 * - Zero static value imports of `./paperWorker` (`import type` only; main-thread fallback loads
 *   lazily via `await import('./paperWorker')` only in Node/Vitest or when Worker fails).
 * - Recovers cleanly from `onerror` / `onmessageerror` by terminating the broken Worker and
 *   respawning on subsequent requests (`consecutiveFailures` + temporary cooldown).
 * - Automatically calls `terminate()` after `45_000 ms` of inactivity so background heap drops to 0 MB.
 * - Supports optional `AbortSignal` per call with automatic listener cleanup.
 */

const PAPER_WORKER_IDLE_MS = 45_000;
const MAX_CONSECUTIVE_FAILURES = 3;
const FAILURE_COOLDOWN_MS = 5_000;

interface PendingPaperRequest {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
  cleanupAbort?: () => void;
}

let workerInstance: Worker | null = null;
let workerUnsupported = false;
let consecutiveFailures = 0;
let cooldownUntil = 0;
let idleTimer: ReturnType<typeof setTimeout> | null = null;
let seq = 1;
const pending = new Map<number, PendingPaperRequest>();

function makeAbortError(): Error {
  const err = new Error('PaperWorker request aborted');
  err.name = 'AbortError';
  return err;
}

function clearIdleTimer(): void {
  if (idleTimer !== null) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
}

function scheduleIdleTerminate(): void {
  clearIdleTimer();
  if (!workerInstance || pending.size > 0) return;
  idleTimer = setTimeout(() => {
    idleTimer = null;
    if (pending.size === 0) {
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
  const prev = workerInstance;
  workerInstance = null;
  disposeWorker(prev);
  if (pending.size > 0) {
    const entries = Array.from(pending.values());
    pending.clear();
    for (const p of entries) {
      p.cleanupAbort?.();
      p.reject(new Error('PaperWorker terminated'));
    }
  }
}

function handleWorkerCrash(crashed: Worker, message: string): void {
  if (workerInstance === crashed) {
    workerInstance = null;
  }
  clearIdleTimer();
  disposeWorker(crashed);

  consecutiveFailures++;
  if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
    cooldownUntil = Date.now() + FAILURE_COOLDOWN_MS;
  }

  const entries = Array.from(pending.values());
  pending.clear();
  for (const p of entries) {
    p.cleanupAbort?.();
    p.reject(new Error(message));
  }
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
      const { id, ok, result, error } = e.data as {
        id: number;
        ok: boolean;
        result?: unknown;
        error?: string;
      };
      if (ok) {
        consecutiveFailures = 0;
      }
      const entry = pending.get(id);
      if (!entry) {
        if (pending.size === 0) scheduleIdleTerminate();
        return;
      }
      pending.delete(id);
      entry.cleanupAbort?.();
      if (pending.size === 0) {
        scheduleIdleTerminate();
      }
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error ?? 'İşlem başarısız'));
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

async function callWorkerWithFallback<T>(
  type: 'paper' | 'auto-corners' | 'fill' | 'grid-slice' | 'gif',
  buildPayload: () => { payload: unknown; transfers: Transferable[] },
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

  clearIdleTimer();
  const id = seq++;

  try {
    return await new Promise<T>((resolve, reject) => {
      if (opts?.signal?.aborted) {
        if (pending.size === 0) scheduleIdleTerminate();
        reject(makeAbortError());
        return;
      }

      const entry: PendingPaperRequest = {
        resolve: (v) => resolve(v as T),
        reject,
      };

      if (opts?.signal) {
        const sig = opts.signal;
        const onAbort = () => {
          const existing = pending.get(id);
          if (!existing) return;
          pending.delete(id);
          existing.cleanupAbort = undefined;
          if (pending.size === 0) {
            scheduleIdleTerminate();
          }
          reject(makeAbortError());
        };
        sig.addEventListener('abort', onAbort, { once: true });
        entry.cleanupAbort = () => sig.removeEventListener('abort', onAbort);
      }

      pending.set(id, entry);
      try {
        const { payload, transfers } = buildPayload();
        worker.postMessage({ id, type, payload }, transfers);
      } catch (postErr) {
        pending.delete(id);
        entry.cleanupAbort?.();
        if (pending.size === 0) scheduleIdleTerminate();
        reject(postErr instanceof Error ? postErr : new Error(String(postErr)));
      }
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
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
  return callWorkerWithFallback(
    'paper',
    () => {
      const copy = new Uint8ClampedArray(params.rgba);
      return { payload: { ...params, rgba: copy }, transfers: [copy.buffer] };
    },
    async () => {
      const { processPaperScan } = await import('./paperWorker');
      return processPaperScan(params);
    },
    opts
  );
}

export async function runAutoDetectCorners(
  params: AutoCornerParams,
  opts?: { signal?: AbortSignal }
): Promise<QuadCorners> {
  const res = await callWorkerWithFallback<{ corners: QuadCorners }>(
    'auto-corners',
    () => {
      const copy = new Uint8ClampedArray(params.rgba);
      return { payload: { ...params, rgba: copy }, transfers: [copy.buffer] };
    },
    async () => {
      const { detectPaperCorners } = await import('./paperWorker');
      return { corners: detectPaperCorners(params) };
    },
    opts
  );
  return res.corners;
}

export async function runSmartFloodFill(
  params: FloodFillParams,
  opts?: { signal?: AbortSignal }
): Promise<Uint8ClampedArray> {
  const res = await callWorkerWithFallback<{ rgba: Uint8ClampedArray }>(
    'fill',
    () => {
      const targetCopy = new Uint8ClampedArray(params.targetRgba);
      const barrierCopy = params.barrierRgba ? new Uint8ClampedArray(params.barrierRgba) : undefined;
      const transfers: Transferable[] = [targetCopy.buffer];
      if (barrierCopy) transfers.push(barrierCopy.buffer);
      return {
        payload: { ...params, targetRgba: targetCopy, barrierRgba: barrierCopy },
        transfers,
      };
    },
    async () => {
      const { smartFloodFill } = await import('./paperWorker');
      return { rgba: smartFloodFill(params) };
    },
    opts
  );
  return res.rgba;
}

export async function runGridSlice(
  params: GridSliceParams,
  opts?: { signal?: AbortSignal }
): Promise<Uint8ClampedArray[]> {
  const res = await callWorkerWithFallback<{ cells: Uint8ClampedArray[] }>(
    'grid-slice',
    () => {
      const copy = new Uint8ClampedArray(params.rgba);
      return { payload: { ...params, rgba: copy }, transfers: [copy.buffer] };
    },
    async () => {
      const { sliceGridCells } = await import('./paperWorker');
      return { cells: sliceGridCells(params) };
    },
    opts
  );
  return res.cells;
}

export async function runGifEncode(
  params: GifEncodeParams,
  opts?: { signal?: AbortSignal }
): Promise<Blob> {
  const res = await callWorkerWithFallback<{ bytes: Uint8Array }>(
    'gif',
    () => {
      const clonedFrames = params.frames.map((f) => ({
        rgba: new Uint8ClampedArray(f.rgba),
        hold: f.hold,
      }));
      const transfers = clonedFrames.map((f) => f.rgba.buffer);
      return { payload: { ...params, frames: clonedFrames }, transfers };
    },
    async () => {
      const { encodeGif89a } = await import('./paperWorker');
      return { bytes: encodeGif89a(params) };
    },
    opts
  );
  const exactBytes =
    res.bytes.byteOffset === 0 && res.bytes.byteLength === res.bytes.buffer.byteLength
      ? (res.bytes.buffer as ArrayBuffer)
      : (res.bytes.slice().buffer as ArrayBuffer);
  return new Blob([exactBytes], { type: 'image/gif' });
}

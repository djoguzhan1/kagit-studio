import { scopeEpochGuard } from './scopeEpochGuard';
import type { AutoRigReport } from './autoRigSetupEngine';
import type { DrawingAnatomy } from './cartoonMotionEngine';
import type {
  ConformingMeshBuildOptions,
  ConformingSkinnedMesh,
  UniversalCreatureClass,
} from './conformingMeshEngine';
import type {
  RigWorkerFullPackPayload,
  RigWorkerRequest,
  RigWorkerResponse,
} from './rigWorker';
import type { ReheatRegionResult, Stage5QualityReport } from './rigQualityGate';

/**
 * Non-Preemptive, Livelock-Free, Watchdog-Protected Client Queue for INKTROPE V4 Rig Web Worker.
 * - Zero static value imports of heavy rigging engines (`import type` only; main-thread fallbacks
 *   are loaded lazily via dynamic `await import(...)` only when `Worker` is unavailable or fails).
 * - Non-preemptive channel coalescing (`VETO-S1-08`): During `60 Hz` pin/skeleton dragging on the
 *   same `channelKey`, the currently running `inFlightByChannel` Worker job is NEVER killed via
 *   `worker.terminate()`; intermediate unstarted updates coalesce into `pendingLatestByChannel`
 *   and execute immediately on the already-warm Worker as soon as the active frame finishes.
 * - True hang protection: Only if a single in-flight job fails to respond within `8_000 ms`
 *   (`RIG_WORKER_WATCHDOG_MS`), or `onerror`/`onmessageerror` fires, is the Worker terminated
 *   and cleanly respawned.
 * - Call-time synchronous pixel snapshots (`rgba.slice()`) prevent mutated/detached buffer races.
 * - Purges queued jobs on session/account transitions via `scopeEpochGuard.registerSessionPurgeHook`.
 */

export const RIG_WORKER_WATCHDOG_MS = 8_000;
const RIG_WORKER_IDLE_MS = 45_000;
const MAX_CONSECUTIVE_FAILURES = 3;
const FAILURE_COOLDOWN_MS = 5_000;
const MAX_RIG_WORKER_DIM = 8_192;
const MAX_MAIN_THREAD_FALLBACK_DIM = 4_096;
const MAX_LATEST_CHANNEL_ENTRIES = 64;

interface QueuedRigJob {
  id: number;
  channelKey?: string;
  signal?: AbortSignal;
  buildRequest: () => { req: RigWorkerRequest; transfer: Transferable[] };
  resolve: (res: RigWorkerResponse) => void;
  reject: (err: Error) => void;
  cleanupAbort?: () => void;
  cancelled: boolean;
  settled: boolean;
}

let _worker: Worker | null = null;
let _workerUnsupported = false;
let _consecutiveFailures = 0;
let _cooldownUntil = 0;
let _isTerminating = false;
let _idleTimer: ReturnType<typeof setTimeout> | null = null;
let _watchdogTimer: ReturnType<typeof setTimeout> | null = null;
let _nextId = 1;
let _inFlightJob: QueuedRigJob | null = null;

/** Tracks currently executing job by `channelKey` (at most 1 in-flight job on the Worker). */
const inFlightByChannel = new Map<string, QueuedRigJob>();
/** Single-slot latest coalesced waiting job per `channelKey` (`O(1)` 60 Hz coalescing). */
const pendingLatestByChannel = new Map<string, QueuedRigJob>();
/** Fair FIFO dispatch queue containing unchanneled jobs and at most one entry per `channelKey`. */
const _queue: QueuedRigJob[] = [];
const _latestChannelReqId = new Map<string, number>();

function recordLatestChannelReqId(channelKey: string, id: number): void {
  _latestChannelReqId.delete(channelKey);
  _latestChannelReqId.set(channelKey, id);
  if (_latestChannelReqId.size > MAX_LATEST_CHANNEL_ENTRIES) {
    for (const oldKey of _latestChannelReqId.keys()) {
      if (_latestChannelReqId.size <= MAX_LATEST_CHANNEL_ENTRIES) break;
      if (!inFlightByChannel.has(oldKey) && !pendingLatestByChannel.has(oldKey)) {
        _latestChannelReqId.delete(oldKey);
      }
    }
    while (_latestChannelReqId.size > MAX_LATEST_CHANNEL_ENTRIES) {
      const oldest = _latestChannelReqId.keys().next().value;
      if (oldest === undefined) break;
      _latestChannelReqId.delete(oldest);
    }
  }
}

function makeAbortError(): Error {
  const err = new Error('RigWorker request superseded or cancelled');
  err.name = 'AbortError';
  return err;
}

export function isAbortOrNavigationalFailure(reasonOrError: unknown): boolean {
  if (!reasonOrError) return false;
  if (typeof reasonOrError === 'string') {
    const s = reasonOrError.toLowerCase();
    return (
      s.includes('err_aborted') ||
      s.includes('status: 0') ||
      s.includes('status 0') ||
      s.includes('abort') ||
      s.includes('cancel') ||
      s.includes('terminate') ||
      s.includes('interrupted') ||
      s.includes('navigation') ||
      s.includes('navigating')
    );
  }
  if (typeof reasonOrError === 'object') {
    const err = reasonOrError as Record<string, unknown>;
    if (err.name === 'AbortError') return true;
    if (err.status === 0 || err.statusCode === 0) return true;
    if (typeof err.message === 'string' && isAbortOrNavigationalFailure(err.message)) return true;
  }
  return false;
}

function isTabHiddenOrNavigating(): boolean {
  if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
    return true;
  }
  return false;
}

if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      _cooldownUntil = 0;
    }
  });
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
    err.message === 'workerErrTimeout' ||
    isAbortOrNavigationalFailure(err)
  );
}

function clearIdleTimer(): void {
  if (_idleTimer !== null) {
    clearTimeout(_idleTimer);
    _idleTimer = null;
  }
}

function clearWatchdogTimer(): void {
  if (_watchdogTimer !== null) {
    clearTimeout(_watchdogTimer);
    _watchdogTimer = null;
  }
}

function scheduleIdleTerminate(): void {
  clearIdleTimer();
  if (!_worker || _inFlightJob || _queue.length > 0) return;
  _idleTimer = setTimeout(() => {
    _idleTimer = null;
    if (!_inFlightJob && _queue.length === 0) {
      terminateRigWorkerNow();
    }
  }, RIG_WORKER_IDLE_MS);
  (_idleTimer as unknown as { unref?: () => void }).unref?.();
}

function settleJobResolve(job: QueuedRigJob, res: RigWorkerResponse): void {
  if (job.settled) return;
  job.settled = true;
  job.cleanupAbort?.();
  job.cleanupAbort = undefined;
  job.resolve(res);
}

function settleJobReject(job: QueuedRigJob, err: Error): void {
  if (job.settled) return;
  job.settled = true;
  job.cleanupAbort?.();
  job.cleanupAbort = undefined;
  job.reject(err);
}

function clearInFlightTracking(job: QueuedRigJob | null): void {
  clearWatchdogTimer();
  if (job?.channelKey && inFlightByChannel.get(job.channelKey) === job) {
    inFlightByChannel.delete(job.channelKey);
  }
  if (_inFlightJob === job) {
    _inFlightJob = null;
  }
}

function removeJobFromPendingQueue(job: QueuedRigJob): boolean {
  if (job.channelKey && pendingLatestByChannel.get(job.channelKey) === job) {
    pendingLatestByChannel.delete(job.channelKey);
  }
  const idx = _queue.indexOf(job);
  if (idx >= 0) {
    _queue.splice(idx, 1);
    return true;
  }
  return false;
}

function drainAndRejectPendingQueue(makeErr: (job: QueuedRigJob) => Error): void {
  pendingLatestByChannel.clear();
  while (_queue.length > 0) {
    const queued = _queue.shift()!;
    queued.cancelled = true;
    settleJobReject(queued, makeErr(queued));
  }
}

function disposeWorkerHandle(w: Worker | null): void {
  if (!w) return;
  w.onmessage = null;
  w.onerror = null;
  w.onmessageerror = null;
  try {
    w.terminate();
  } catch {
    // ignore terminate errors
  }
}

/** Explicitly terminates the idle or active RigWorker instance (auto-respawns on next request) */
export function terminateRigWorkerNow(): void {
  _isTerminating = true;
  try {
    clearIdleTimer();
    clearWatchdogTimer();
    const prev = _worker;
    _worker = null;
    disposeWorkerHandle(prev);
    if (_inFlightJob) {
      const cur = _inFlightJob;
      cur.cancelled = true;
      clearInFlightTracking(cur);
      settleJobReject(cur, makeAbortError());
    }
  } finally {
    _isTerminating = false;
  }
}

function armInFlightWatchdog(activeWorker: Worker, job: QueuedRigJob): void {
  clearWatchdogTimer();
  _watchdogTimer = setTimeout(() => {
    _watchdogTimer = null;
    if (_inFlightJob !== job) return;
    if (_worker === activeWorker) {
      _worker = null;
    }
    clearIdleTimer();
    disposeWorkerHandle(activeWorker);
    clearInFlightTracking(job);

    const aborted =
      job.cancelled ||
      Boolean(job.signal?.aborted) ||
      Boolean(job.channelKey && (_latestChannelReqId.get(job.channelKey) ?? 0) > job.id);
    // Watchdog timeouts do NOT increment `_consecutiveFailures` (prevents permanent fallback lockup)
    settleJobReject(job, aborted ? makeAbortError() : makeWorkerTimeoutError());
    pumpQueue();
  }, RIG_WORKER_WATCHDOG_MS);
  (_watchdogTimer as unknown as { unref?: () => void }).unref?.();
}

function handleWorkerCrash(
  crashedWorker: Worker,
  reason: string,
  errEvent?: Event | ErrorEvent
): void {
  if (_worker === crashedWorker) {
    _worker = null;
  }
  clearIdleTimer();
  clearWatchdogTimer();
  disposeWorkerHandle(crashedWorker);

  const curJob = _inFlightJob;
  const jobCancelledOrAborted = curJob
    ? curJob.cancelled ||
      Boolean(curJob.signal?.aborted) ||
      Boolean(curJob.channelKey && (_latestChannelReqId.get(curJob.channelKey) ?? 0) > curJob.id)
    : false;

  const isIntentionalOrNav =
    _isTerminating ||
    jobCancelledOrAborted ||
    isTabHiddenOrNavigating() ||
    isAbortOrNavigationalFailure(reason) ||
    Boolean(errEvent && 'error' in errEvent && isAbortOrNavigationalFailure(errEvent.error));

  if (!isIntentionalOrNav) {
    _consecutiveFailures++;
    if (_consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
      _cooldownUntil = Date.now() + FAILURE_COOLDOWN_MS;
      _workerUnsupported = true;
    }
  }

  if (curJob) {
    clearInFlightTracking(curJob);
    settleJobReject(curJob, isIntentionalOrNav ? makeAbortError() : new Error(reason));
  }

  if (_consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
    drainAndRejectPendingQueue((queued) => {
      const aborted =
        queued.cancelled ||
        Boolean(queued.signal?.aborted) ||
        Boolean(queued.channelKey && (_latestChannelReqId.get(queued.channelKey) ?? 0) > queued.id);
      return aborted ? makeAbortError() : new Error(reason);
    });
    return;
  }

  pumpQueue();
}

function getOrSpawnRigWorker(): Worker | null {
  if (_workerUnsupported || typeof Worker === 'undefined' || typeof window === 'undefined') {
    return null;
  }
  if (_cooldownUntil > 0) {
    if (Date.now() < _cooldownUntil) {
      return null;
    }
    _cooldownUntil = 0;
    _consecutiveFailures = 0;
  }
  if (_worker) return _worker;

  try {
    const w = new Worker(new URL('./rigWorker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (evt: MessageEvent<RigWorkerResponse>) => {
      const res = evt.data;
      if (res && res.ok) {
        _consecutiveFailures = 0;
      }
      const active = _inFlightJob;
      if (active && res && active.id === res.id) {
        clearInFlightTracking(active);
        const superseded =
          active.cancelled ||
          Boolean(active.signal?.aborted) ||
          Boolean(active.channelKey && (_latestChannelReqId.get(active.channelKey) ?? 0) > active.id);
        if (superseded) {
          settleJobReject(active, makeAbortError());
        } else {
          settleJobResolve(active, res);
        }
      }
      // Immediately dispatch any coalesced `pendingLatestByChannel` job onto the warm Worker!
      pumpQueue();
    };
    w.onerror = (evt: ErrorEvent | Event) => {
      const msg = ('message' in evt && evt.message) ? evt.message : '';
      const errObj = ('error' in evt && evt.error) ? evt.error : null;
      const reason = msg || (errObj instanceof Error ? errObj.message : '') || 'RigWorker runtime error';
      handleWorkerCrash(w, reason, evt);
    };
    w.onmessageerror = () => {
      handleWorkerCrash(w, 'RigWorker structured clone deserialization error');
    };
    _worker = w;
    return w;
  } catch (err) {
    const isNavOrCancel =
      _isTerminating ||
      isTabHiddenOrNavigating() ||
      isAbortOrNavigationalFailure(err);

    if (!isNavOrCancel) {
      _consecutiveFailures++;
      if (_consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
        _workerUnsupported = true;
      } else {
        _cooldownUntil = Date.now() + FAILURE_COOLDOWN_MS;
      }
    }
    return null;
  }
}

function pumpQueue(): void {
  if (_inFlightJob) return;
  if (_queue.length === 0) {
    scheduleIdleTerminate();
    return;
  }

  clearIdleTimer();
  const worker = getOrSpawnRigWorker();
  if (!worker) {
    drainAndRejectPendingQueue((job) =>
      job.cancelled || Boolean(job.signal?.aborted)
        ? makeAbortError()
        : new Error('RigWorker unavailable')
    );
    return;
  }

  while (_queue.length > 0) {
    const next = _queue.shift()!;
    if (next.channelKey && pendingLatestByChannel.get(next.channelKey) === next) {
      pendingLatestByChannel.delete(next.channelKey);
    }
    if (next.cancelled || next.signal?.aborted) {
      settleJobReject(next, makeAbortError());
      continue;
    }
    if (next.channelKey && (_latestChannelReqId.get(next.channelKey) ?? 0) > next.id) {
      settleJobReject(next, makeAbortError());
      continue;
    }
    _inFlightJob = next;
    if (next.channelKey) {
      inFlightByChannel.set(next.channelKey, next);
    }
    try {
      const { req, transfer } = next.buildRequest();
      armInFlightWatchdog(worker, next);
      worker.postMessage(req, transfer);
      return;
    } catch (err) {
      clearInFlightTracking(next);
      settleJobReject(next, err instanceof Error ? err : new Error(String(err)));
    }
  }

  scheduleIdleTerminate();
}

/**
 * Cancels queued or superseded rig worker requests matching `channelKey` WITHOUT killing
 * the running Worker (`VETO-S1-08` non-preemptive guarantee).
 */
export function cancelRigChannel(channelKey: string): void {
  const bumpId = _nextId++;
  recordLatestChannelReqId(channelKey, bumpId);

  const pendingJob = pendingLatestByChannel.get(channelKey);
  if (pendingJob) {
    removeJobFromPendingQueue(pendingJob);
    pendingJob.cancelled = true;
    settleJobReject(pendingJob, makeAbortError());
  }
  for (let i = _queue.length - 1; i >= 0; i--) {
    if (_queue[i].channelKey === channelKey) {
      const [removed] = _queue.splice(i, 1);
      removed.cancelled = true;
      settleJobReject(removed, makeAbortError());
    }
  }

  const activeOnChannel = inFlightByChannel.get(channelKey);
  if (activeOnChannel) {
    activeOnChannel.cancelled = true;
    // Settle caller promise immediately while allowing the warm Worker to finish in-flight frame naturally!
    settleJobReject(activeOnChannel, makeAbortError());
  } else if (_inFlightJob && _inFlightJob.channelKey === channelKey) {
    _inFlightJob.cancelled = true;
    settleJobReject(_inFlightJob, makeAbortError());
  }

  if (!_inFlightJob && _queue.length === 0) {
    scheduleIdleTerminate();
  }
}

function purgePendingRigJobsOnSessionChange(): void {
  _latestChannelReqId.clear();
  drainAndRejectPendingQueue(() => makeAbortError());
  if (_inFlightJob) {
    const active = _inFlightJob;
    active.cancelled = true;
    clearInFlightTracking(active);
    settleJobReject(active, makeAbortError());
  }
  inFlightByChannel.clear();
  terminateRigWorkerNow();
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  purgePendingRigJobsOnSessionChange();
});

function enqueueWorkerRequest(
  buildRequest: (id: number) => { req: RigWorkerRequest; transfer: Transferable[] },
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<RigWorkerResponse> {
  if (opts?.signal?.aborted) {
    return Promise.reject(makeAbortError());
  }

  const id = _nextId++;
  const channelKey = opts?.channelKey;

  return new Promise<RigWorkerResponse>((resolve, reject) => {
    if (opts?.signal?.aborted) {
      reject(makeAbortError());
      return;
    }

    const job: QueuedRigJob = {
      id,
      channelKey,
      signal: opts?.signal,
      buildRequest: () => buildRequest(id),
      resolve,
      reject,
      cancelled: false,
      settled: false,
    };

    if (opts?.signal) {
      const sig = opts.signal;
      const onAbort = () => {
        job.cancelled = true;
        if (removeJobFromPendingQueue(job)) {
          settleJobReject(job, makeAbortError());
          if (!_inFlightJob && _queue.length === 0) {
            scheduleIdleTerminate();
          }
          return;
        }
        // Job is currently in-flight: settle caller immediately WITHOUT calling `worker.terminate()`!
        if (_inFlightJob === job) {
          settleJobReject(job, makeAbortError());
        }
      };
      sig.addEventListener('abort', onAbort, { once: true });
      job.cleanupAbort = () => sig.removeEventListener('abort', onAbort);
    }

    if (channelKey) {
      recordLatestChannelReqId(channelKey, id);

      // Mark any in-flight job on the same channel as superseded WITHOUT terminating the warm Worker!
      const runningSameChannel = inFlightByChannel.get(channelKey);
      if (runningSameChannel) {
        runningSameChannel.cancelled = true;
        settleJobReject(runningSameChannel, makeAbortError());
      }

      // Single-slot pending coalescing: replace older unstarted job in-place (`0` queue bloat!)
      const existingPending = pendingLatestByChannel.get(channelKey);
      if (existingPending) {
        existingPending.cancelled = true;
        const qIdx = _queue.indexOf(existingPending);
        if (qIdx >= 0) {
          _queue[qIdx] = job;
        } else {
          _queue.push(job);
        }
        pendingLatestByChannel.set(channelKey, job);
        settleJobReject(existingPending, makeAbortError());
        pumpQueue();
        return;
      }

      pendingLatestByChannel.set(channelKey, job);
    }

    _queue.push(job);
    pumpQueue();
  });
}

async function fallbackFullRigPackOnMainThread(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy,
  opts?: {
    creatureClass?: UniversalCreatureClass;
    meshOptions?: ConformingMeshBuildOptions;
    signal?: AbortSignal;
  }
): Promise<RigWorkerFullPackPayload> {
  if (opts?.signal?.aborted) throw makeAbortError();
  const [{ prepareRigPackBaseRGBA, resolveCreatureClassFromBaseRGBA }, conformingMod] =
    await Promise.all([import('./skeletonSkinEngine'), import('./conformingMeshEngine')]);
  if (opts?.signal?.aborted) throw makeAbortError();

  const base = prepareRigPackBaseRGBA(rgba, width, height, anatomy);
  const creatureClass = resolveCreatureClassFromBaseRGBA(base, opts?.creatureClass);
  const skinnedMesh =
    creatureClass === 'humanoid'
      ? conformingMod.buildConformingSkinnedMeshRGBA(
          base.filledRgba,
          base.sw,
          base.sh,
          base.anatomy,
          opts?.meshOptions
        )
      : (await import('./universalCreatureRig')).buildUniversalCreatureMeshRGBA(
          base.filledRgba,
          base.sw,
          base.sh,
          base.anatomy,
          creatureClass,
          opts?.meshOptions
        );
  const silhouetteMesh =
    skinnedMesh ??
    conformingMod.buildSilhouetteConformingMeshRGBA(base.filledRgba, base.sw, base.sh);

  return {
    base,
    creatureClass,
    skinnedMesh,
    silhouetteMesh,
  };
}

export async function buildFullRigPackInWorkerAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy,
  opts?: {
    creatureClass?: UniversalCreatureClass;
    meshOptions?: ConformingMeshBuildOptions;
    channelKey?: string;
    signal?: AbortSignal;
  }
): Promise<RigWorkerFullPackPayload | null> {
  if (opts?.signal?.aborted) {
    throw makeAbortError();
  }
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return null;
  }
  const expectedLen = Math.floor(width) * Math.floor(height) * 4;
  if (rgba.length < expectedLen) {
    return null;
  }
  // Synchronous call-time snapshot (`VETO-S1-08` Clause 3: never read mutated/detached caller buffer later!)
  const snapshotRgba = rgba.slice(0, expectedLen);

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return null;
    }
    return fallbackFullRigPackOnMainThread(snapshotRgba, width, height, anatomy, opts);
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const xferCopy = snapshotRgba.slice();
        const req: RigWorkerRequest = {
          id,
          kind: 'build-full-pack',
          width,
          height,
          rgbaBuffer: xferCopy.buffer,
          anatomy,
          creatureClass: opts?.creatureClass,
          meshOptions: opts?.meshOptions,
        };
        return { req, transfer: [xferCopy.buffer] };
      },
      { channelKey: opts?.channelKey, signal: opts?.signal }
    );
    if (res.ok && res.fullPack) {
      return res.fullPack;
    }
    return null;
  } catch (err) {
    if (isAbortOrTimeoutError(err)) {
      throw err;
    }
    return null;
  }
}

export async function buildHumanoidMeshAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy,
  meshOptions?: ConformingMeshBuildOptions,
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<ConformingSkinnedMesh | null> {
  if (opts?.signal?.aborted) throw makeAbortError();
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return null;
  }
  const expectedLen = Math.floor(width) * Math.floor(height) * 4;
  if (rgba.length < expectedLen) return null;
  const snapshotRgba = rgba.slice(0, expectedLen);

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return null;
    }
    const { buildConformingSkinnedMeshRGBA } = await import('./conformingMeshEngine');
    return buildConformingSkinnedMeshRGBA(snapshotRgba, width, height, anatomy, meshOptions);
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const xferCopy = snapshotRgba.slice();
        const req: RigWorkerRequest = {
          id,
          kind: 'build-humanoid-mesh',
          width,
          height,
          rgbaBuffer: xferCopy.buffer,
          anatomy,
          meshOptions,
        };
        return { req, transfer: [xferCopy.buffer] };
      },
      opts
    );
    if (res.ok) return res.mesh ?? null;
    return null;
  } catch (err) {
    if (isAbortOrTimeoutError(err)) throw err;
    return null;
  }
}

export async function buildCreatureMeshAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  anatomy: DrawingAnatomy,
  creatureClass: UniversalCreatureClass,
  meshOptions?: ConformingMeshBuildOptions,
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<ConformingSkinnedMesh | null> {
  if (opts?.signal?.aborted) throw makeAbortError();
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return null;
  }
  const expectedLen = Math.floor(width) * Math.floor(height) * 4;
  if (rgba.length < expectedLen) return null;
  const snapshotRgba = rgba.slice(0, expectedLen);

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return null;
    }
    const { buildUniversalCreatureMeshRGBA } = await import('./universalCreatureRig');
    return buildUniversalCreatureMeshRGBA(
      snapshotRgba,
      width,
      height,
      anatomy,
      creatureClass,
      meshOptions
    );
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const xferCopy = snapshotRgba.slice();
        const req: RigWorkerRequest = {
          id,
          kind: 'build-creature-mesh',
          width,
          height,
          rgbaBuffer: xferCopy.buffer,
          anatomy,
          creatureClass,
          meshOptions,
        };
        return { req, transfer: [xferCopy.buffer] };
      },
      opts
    );
    if (res.ok) return res.mesh ?? null;
    return null;
  } catch (err) {
    if (isAbortOrTimeoutError(err)) throw err;
    return null;
  }
}

export async function buildSilhouetteMeshAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<ConformingSkinnedMesh | null> {
  if (opts?.signal?.aborted) throw makeAbortError();
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return null;
  }
  const expectedLen = Math.floor(width) * Math.floor(height) * 4;
  if (rgba.length < expectedLen) return null;
  const snapshotRgba = rgba.slice(0, expectedLen);

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return null;
    }
    const { buildSilhouetteConformingMeshRGBA } = await import('./conformingMeshEngine');
    return buildSilhouetteConformingMeshRGBA(snapshotRgba, width, height);
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const xferCopy = snapshotRgba.slice();
        const req: RigWorkerRequest = {
          id,
          kind: 'build-silhouette-mesh',
          width,
          height,
          rgbaBuffer: xferCopy.buffer,
        };
        return { req, transfer: [xferCopy.buffer] };
      },
      opts
    );
    if (res.ok) return res.mesh ?? null;
    return null;
  } catch (err) {
    if (isAbortOrTimeoutError(err)) throw err;
    return null;
  }
}

export async function computeDepthAndNormalAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<{ depthRgba: Uint8ClampedArray; normalRgba: Uint8ClampedArray }> {
  if (opts?.signal?.aborted) throw makeAbortError();
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return { depthRgba: new Uint8ClampedArray(0), normalRgba: new Uint8ClampedArray(0) };
  }
  const expectedLen = Math.floor(width) * Math.floor(height) * 4;
  if (rgba.length < expectedLen) {
    return { depthRgba: new Uint8ClampedArray(0), normalRgba: new Uint8ClampedArray(0) };
  }
  const snapshotRgba = rgba.slice(0, expectedLen);

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return { depthRgba: new Uint8ClampedArray(0), normalRgba: new Uint8ClampedArray(0) };
    }
    const { computeDepthAndNormalRGBA } = await import('./normalMapEngine');
    return computeDepthAndNormalRGBA(snapshotRgba, width, height);
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const xferCopy = snapshotRgba.slice();
        const req: RigWorkerRequest = {
          id,
          kind: 'compute-normals',
          width,
          height,
          rgbaBuffer: xferCopy.buffer,
        };
        return { req, transfer: [xferCopy.buffer] };
      },
      opts
    );
    if (res.ok && res.depthBuffer && res.normalBuffer) {
      return {
        depthRgba: new Uint8ClampedArray(res.depthBuffer),
        normalRgba: new Uint8ClampedArray(res.normalBuffer),
      };
    }
    return { depthRgba: new Uint8ClampedArray(0), normalRgba: new Uint8ClampedArray(0) };
  } catch (err) {
    if (isAbortOrTimeoutError(err)) throw err;
    return { depthRgba: new Uint8ClampedArray(0), normalRgba: new Uint8ClampedArray(0) };
  }
}

export async function analyzeAutoRigAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  opts?: {
    anatomy?: DrawingAnatomy;
    creatureClass?: UniversalCreatureClass;
    channelKey?: string;
    signal?: AbortSignal;
  }
): Promise<AutoRigReport | null> {
  if (opts?.signal?.aborted) throw makeAbortError();
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return null;
  }
  const expectedLen = Math.floor(width) * Math.floor(height) * 4;
  if (rgba.length < expectedLen) return null;
  const snapshotRgba = rgba.slice(0, expectedLen);

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return null;
    }
    const { analyzeAutoRigRGBA } = await import('./autoRigSetupEngine');
    return analyzeAutoRigRGBA(snapshotRgba, width, height, {
      anatomy: opts?.anatomy,
      creatureClass: opts?.creatureClass,
    });
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const xferCopy = snapshotRgba.slice();
        const req: RigWorkerRequest = {
          id,
          kind: 'analyze-auto-rig',
          width,
          height,
          rgbaBuffer: xferCopy.buffer,
          anatomy: opts?.anatomy,
          creatureClass: opts?.creatureClass,
        };
        return { req, transfer: [xferCopy.buffer] };
      },
      { channelKey: opts?.channelKey, signal: opts?.signal }
    );
    if (res.ok && res.autoRigReport) return res.autoRigReport;
    return null;
  } catch (err) {
    if (isAbortOrTimeoutError(err)) throw err;
    return null;
  }
}

export async function runStage5QualityGateAsync(
  mesh: ConformingSkinnedMesh,
  width: number,
  height: number,
  opts?: { autoReheat?: boolean; channelKey?: string; signal?: AbortSignal }
): Promise<Stage5QualityReport | null> {
  if (opts?.signal?.aborted) throw makeAbortError();
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return null;
  }

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return null;
    }
    const { evaluateStage5RigQualityGate } = await import('./rigQualityGate');
    return evaluateStage5RigQualityGate(mesh, {
      width,
      height,
      autoReheat: opts?.autoReheat ?? true,
    });
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const empty = new ArrayBuffer(0);
        const req: RigWorkerRequest = {
          id,
          kind: 'run-quality-gate',
          width,
          height,
          rgbaBuffer: empty,
          mesh,
          autoReheat: opts?.autoReheat ?? true,
        };
        return { req, transfer: [] };
      },
      { channelKey: opts?.channelKey, signal: opts?.signal }
    );
    return res.qualityGateReport ?? null;
  } catch (err) {
    if (isAbortOrTimeoutError(err)) throw err;
    return null;
  }
}

export async function reheatMeshRegionAsync(
  mesh: ConformingSkinnedMesh,
  badVertices: Uint32Array,
  width: number,
  height: number,
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<ReheatRegionResult | null> {
  if (opts?.signal?.aborted) throw makeAbortError();
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    width > MAX_RIG_WORKER_DIM ||
    height > MAX_RIG_WORKER_DIM
  ) {
    return null;
  }

  const worker = getOrSpawnRigWorker();
  if (!worker) {
    if (width > MAX_MAIN_THREAD_FALLBACK_DIM || height > MAX_MAIN_THREAD_FALLBACK_DIM) {
      return null;
    }
    const { reheatMeshRegionSPD } = await import('./rigQualityGate');
    return reheatMeshRegionSPD(mesh, badVertices);
  }

  try {
    const bvCopy = badVertices.slice();
    const res = await enqueueWorkerRequest(
      (id) => {
        const req: RigWorkerRequest = {
          id,
          kind: 'reheat-region',
          width,
          height,
          rgbaBuffer: new ArrayBuffer(0),
          mesh,
          badVerticesBuffer: bvCopy.buffer,
        };
        return { req, transfer: [bvCopy.buffer] };
      },
      { channelKey: opts?.channelKey, signal: opts?.signal }
    );
    return res.ok ? (res.reheatResult ?? null) : null;
  } catch (err) {
    if (isAbortOrTimeoutError(err)) throw err;
    return null;
  }
}

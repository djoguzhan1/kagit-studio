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

/**
 * Cancellable, Self-Healing, Idle-Reclaiming Client Queue for INKTROPE V4 Rig Web Worker.
 * - Zero static value imports of heavy rigging engines (`import type` only; main-thread fallbacks
 *   are loaded lazily via dynamic `await import(...)` only if Worker execution is unavailable or fails).
 * - Self-healing crash recovery (`consecutiveFailures` with temporary cooldown instead of permanent lockup).
 * - `AbortSignal` listener cleanup + `channelKey` superseding.
 * - Automatic `45_000 ms` idle `terminate()` to reclaim background Worker heap & JIT memory.
 */

const RIG_WORKER_IDLE_MS = 45_000;
const MAX_CONSECUTIVE_FAILURES = 3;
const FAILURE_COOLDOWN_MS = 5_000;

interface QueuedRigJob {
  id: number;
  channelKey?: string;
  signal?: AbortSignal;
  buildRequest: () => { req: RigWorkerRequest; transfer: Transferable[] };
  resolve: (res: RigWorkerResponse) => void;
  reject: (err: Error) => void;
  cleanupAbort?: () => void;
  cancelled: boolean;
}

let _worker: Worker | null = null;
let _workerUnsupported = false;
let _consecutiveFailures = 0;
let _cooldownUntil = 0;
let _idleTimer: ReturnType<typeof setTimeout> | null = null;
let _nextId = 1;
let _inFlightJob: QueuedRigJob | null = null;
const _queue: QueuedRigJob[] = [];
const _latestChannelReqId = new Map<string, number>();

function makeAbortError(): Error {
  const err = new Error('RigWorker request superseded or cancelled');
  err.name = 'AbortError';
  return err;
}

function clearIdleTimer(): void {
  if (_idleTimer !== null) {
    clearTimeout(_idleTimer);
    _idleTimer = null;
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
  job.cleanupAbort?.();
  job.cleanupAbort = undefined;
  job.resolve(res);
}

function settleJobReject(job: QueuedRigJob, err: Error): void {
  job.cleanupAbort?.();
  job.cleanupAbort = undefined;
  job.reject(err);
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
  clearIdleTimer();
  const prev = _worker;
  _worker = null;
  disposeWorkerHandle(prev);
  if (_inFlightJob) {
    const cur = _inFlightJob;
    _inFlightJob = null;
    settleJobReject(
      cur,
      cur.cancelled || cur.signal?.aborted ? makeAbortError() : new Error('RigWorker terminated')
    );
  }
}

function handleWorkerCrash(crashedWorker: Worker, reason: string): void {
  if (_worker === crashedWorker) {
    _worker = null;
  }
  clearIdleTimer();
  disposeWorkerHandle(crashedWorker);

  _consecutiveFailures++;
  if (_consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
    _cooldownUntil = Date.now() + FAILURE_COOLDOWN_MS;
  }

  if (_inFlightJob) {
    const cur = _inFlightJob;
    _inFlightJob = null;
    const aborted =
      cur.cancelled ||
      Boolean(cur.signal?.aborted) ||
      Boolean(cur.channelKey && (_latestChannelReqId.get(cur.channelKey) ?? 0) > cur.id);
    settleJobReject(cur, aborted ? makeAbortError() : new Error(reason));
  }

  if (_consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
    while (_queue.length > 0) {
      const queued = _queue.shift()!;
      const aborted =
        queued.cancelled ||
        Boolean(queued.signal?.aborted) ||
        Boolean(queued.channelKey && (_latestChannelReqId.get(queued.channelKey) ?? 0) > queued.id);
      settleJobReject(queued, aborted ? makeAbortError() : new Error(reason));
    }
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
      if (active && active.id === res.id) {
        _inFlightJob = null;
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
      pumpQueue();
    };
    w.onerror = (evt) => {
      handleWorkerCrash(w, evt?.message || 'RigWorker runtime error');
    };
    w.onmessageerror = () => {
      handleWorkerCrash(w, 'RigWorker structured clone deserialization error');
    };
    _worker = w;
    return w;
  } catch {
    _consecutiveFailures++;
    if (_consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
      _workerUnsupported = true;
    } else {
      _cooldownUntil = Date.now() + FAILURE_COOLDOWN_MS;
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
    while (_queue.length > 0) {
      const job = _queue.shift()!;
      const aborted = job.cancelled || Boolean(job.signal?.aborted);
      settleJobReject(job, aborted ? makeAbortError() : new Error('RigWorker unavailable'));
    }
    return;
  }

  while (_queue.length > 0) {
    const next = _queue.shift()!;
    if (next.cancelled || next.signal?.aborted) {
      settleJobReject(next, makeAbortError());
      continue;
    }
    if (next.channelKey && (_latestChannelReqId.get(next.channelKey) ?? 0) > next.id) {
      settleJobReject(next, makeAbortError());
      continue;
    }
    _inFlightJob = next;
    try {
      const { req, transfer } = next.buildRequest();
      worker.postMessage(req, transfer);
      return;
    } catch (err) {
      _inFlightJob = null;
      settleJobReject(next, err instanceof Error ? err : new Error(String(err)));
    }
  }

  scheduleIdleTerminate();
}

/** Cancels any queued or in-flight rig worker requests matching `channelKey` */
export function cancelRigChannel(channelKey: string): void {
  const bumpId = _nextId++;
  _latestChannelReqId.set(channelKey, bumpId);
  for (let i = _queue.length - 1; i >= 0; i--) {
    if (_queue[i].channelKey === channelKey) {
      const [removed] = _queue.splice(i, 1);
      removed.cancelled = true;
      settleJobReject(removed, makeAbortError());
    }
  }
  if (_inFlightJob && _inFlightJob.channelKey === channelKey) {
    _inFlightJob.cancelled = true;
  }
  if (!_inFlightJob && _queue.length === 0) {
    scheduleIdleTerminate();
  }
}

function enqueueWorkerRequest(
  buildRequest: (id: number) => { req: RigWorkerRequest; transfer: Transferable[] },
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<RigWorkerResponse> {
  const id = _nextId++;
  const channelKey = opts?.channelKey;
  if (channelKey) {
    _latestChannelReqId.set(channelKey, id);
    // Drop any unstarted older jobs on the same channel immediately!
    for (let i = _queue.length - 1; i >= 0; i--) {
      if (_queue[i].channelKey === channelKey) {
        const [stale] = _queue.splice(i, 1);
        stale.cancelled = true;
        settleJobReject(stale, makeAbortError());
      }
    }
    if (_inFlightJob && _inFlightJob.channelKey === channelKey) {
      _inFlightJob.cancelled = true;
    }
  }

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
    };
    if (opts?.signal) {
      const sig = opts.signal;
      const onAbort = () => {
        job.cancelled = true;
        const qIdx = _queue.indexOf(job);
        if (qIdx >= 0) {
          _queue.splice(qIdx, 1);
          settleJobReject(job, makeAbortError());
          if (!_inFlightJob && _queue.length === 0) {
            scheduleIdleTerminate();
          }
        }
      };
      sig.addEventListener('abort', onAbort, { once: true });
      job.cleanupAbort = () => sig.removeEventListener('abort', onAbort);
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
  const worker = getOrSpawnRigWorker();
  if (!worker) {
    return fallbackFullRigPackOnMainThread(rgba, width, height, anatomy, opts);
  }

  try {
    const res = await enqueueWorkerRequest(
      (id) => {
        const copy = new Uint8ClampedArray(rgba);
        const req: RigWorkerRequest = {
          id,
          kind: 'build-full-pack',
          width,
          height,
          rgbaBuffer: copy.buffer,
          anatomy,
          creatureClass: opts?.creatureClass,
          meshOptions: opts?.meshOptions,
        };
        return { req, transfer: [copy.buffer] };
      },
      { channelKey: opts?.channelKey, signal: opts?.signal }
    );
    if (res.ok && res.fullPack) {
      return res.fullPack;
    }
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw err;
    }
  }
  return fallbackFullRigPackOnMainThread(rgba, width, height, anatomy, opts);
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
  const worker = getOrSpawnRigWorker();
  if (worker) {
    try {
      const res = await enqueueWorkerRequest(
        (id) => {
          const copy = new Uint8ClampedArray(rgba);
          const req: RigWorkerRequest = {
            id,
            kind: 'build-humanoid-mesh',
            width,
            height,
            rgbaBuffer: copy.buffer,
            anatomy,
            meshOptions,
          };
          return { req, transfer: [copy.buffer] };
        },
        opts
      );
      if (res.ok) return res.mesh ?? null;
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') throw err;
    }
  }
  const { buildConformingSkinnedMeshRGBA } = await import('./conformingMeshEngine');
  return buildConformingSkinnedMeshRGBA(rgba, width, height, anatomy, meshOptions);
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
  const worker = getOrSpawnRigWorker();
  if (worker) {
    try {
      const res = await enqueueWorkerRequest(
        (id) => {
          const copy = new Uint8ClampedArray(rgba);
          const req: RigWorkerRequest = {
            id,
            kind: 'build-creature-mesh',
            width,
            height,
            rgbaBuffer: copy.buffer,
            anatomy,
            creatureClass,
            meshOptions,
          };
          return { req, transfer: [copy.buffer] };
        },
        opts
      );
      if (res.ok) return res.mesh ?? null;
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') throw err;
    }
  }
  const { buildUniversalCreatureMeshRGBA } = await import('./universalCreatureRig');
  return buildUniversalCreatureMeshRGBA(rgba, width, height, anatomy, creatureClass, meshOptions);
}

export async function buildSilhouetteMeshAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<ConformingSkinnedMesh | null> {
  if (opts?.signal?.aborted) throw makeAbortError();
  const worker = getOrSpawnRigWorker();
  if (worker) {
    try {
      const res = await enqueueWorkerRequest(
        (id) => {
          const copy = new Uint8ClampedArray(rgba);
          const req: RigWorkerRequest = {
            id,
            kind: 'build-silhouette-mesh',
            width,
            height,
            rgbaBuffer: copy.buffer,
          };
          return { req, transfer: [copy.buffer] };
        },
        opts
      );
      if (res.ok) return res.mesh ?? null;
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') throw err;
    }
  }
  const { buildSilhouetteConformingMeshRGBA } = await import('./conformingMeshEngine');
  return buildSilhouetteConformingMeshRGBA(rgba, width, height);
}

export async function computeDepthAndNormalAsync(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  opts?: { channelKey?: string; signal?: AbortSignal }
): Promise<{ depthRgba: Uint8ClampedArray; normalRgba: Uint8ClampedArray }> {
  if (opts?.signal?.aborted) throw makeAbortError();
  const worker = getOrSpawnRigWorker();
  if (worker) {
    try {
      const res = await enqueueWorkerRequest(
        (id) => {
          const copy = new Uint8ClampedArray(rgba);
          const req: RigWorkerRequest = {
            id,
            kind: 'compute-normals',
            width,
            height,
            rgbaBuffer: copy.buffer,
          };
          return { req, transfer: [copy.buffer] };
        },
        opts
      );
      if (res.ok && res.depthBuffer && res.normalBuffer) {
        return {
          depthRgba: new Uint8ClampedArray(res.depthBuffer),
          normalRgba: new Uint8ClampedArray(res.normalBuffer),
        };
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') throw err;
    }
  }
  const { computeDepthAndNormalRGBA } = await import('./normalMapEngine');
  return computeDepthAndNormalRGBA(rgba, width, height);
}

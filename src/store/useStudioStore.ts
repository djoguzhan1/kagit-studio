import { create } from 'zustand';
import {
  ASPECT_DIMENSIONS,
  toUserVaultScope,
  type AspectPreset,
  type AudioTrackData,
  type BrushSettings,
  type CameraKeyframe,
  type CelFrame,
  type CelLayer,
  type Character3DModelRef,
  type ExportPrewarmTarget,
  type FieldGuideConfig,
  type GoogleOAuthLinkPromptState,
  type LayerRole,
  type MeshWarpRig,
  type OnionSkinConfig,
  type PuppetRig,
  type ReferenceItem,
  type SceneAtmosphereId,
  type StorageHealthSnapshot,
  type StudioLocale,
  type StudioMode,
  type StudioProject,
  type StudioScene,
  type StudioTheme,
  type VaultScope,
} from '../types/studio';
import type { FilmActor, FilmProjectGraph } from '../types/film';
import type { CharacterMasterRig } from '../types/masterRig';
import {
  canvasToPngBlob,
  canvasToWebpOrJpegBlob,
  clearScopedStorage,
  clearSessionSecretsOnly,
  collectAllReferencedBlobKeys,
  drainRamMirrorToIdb,
  getActiveStorageScope,
  getBlobBitmap,
  getStorageHealth,
  isBlobDirtyForScope,
  isProjectDirtyLocally,
  loadAllProjectsForScope,
  loadBlobForScope,
  loadGuestBlob,
  loadGuestProjectsOnly,
  loadLocalTombstones,
  makeId,
  markProjectDirtyInTab,
  recordLocalTombstone,
  requestPersistentStorage,
  saveAllProjectsForScope,
  saveBlobForExactScope,
  setActiveStorageScope,
  StorageQuotaError,
  subscribeStorageHealth,
  sweepUnreferencedBlobs,
  withTransientBlobLease,
} from '../engine/db';
import {
  claimCleanGoogleOAuthAccount,
  confirmGoogleOAuthLinkExisting,
  deleteCloudAccount,
  deleteCloudProject,
  dismissGoogleOAuthLinkChallenge,
  fetchAuthMe,
  fetchGoogleOAuthLinkStatus,
  getRememberedGoogleEnabled,
  isProjectSyncedInCloudMemo,
  isStarterDemoProject,
  logoutAccount,
  markSessionUnsealedOnLocalWipe,
  pushLocalChangesToCloud,
  resetCloudSyncMemo,
  syncUserVault,
  type CloudSyncStatus,
  type CloudUser,
} from '../engine/cloudSync';
import {
  scopeEpochGuard,
  StaleScopeEpochError,
  type ScopeEpochTicket,
} from '../engine/scopeEpochGuard';
import {
  computeProjectsDigest,
  publishTabSyncMessage,
  registerTabFlushResponder,
  requestOtherTabsFlush,
  subscribeTabSync,
  withCrossTabSyncLock,
} from '../engine/tabSyncChannel';
import {
  createBounceExerciseProject,
  createStarterFlipbookShellProject,
  hydrateStarterFlipbookProject,
} from '../engine/starterFlipbook';
import {
  isUntouchedStarterProject,
  STARTER_NOTES_16,
} from '../engine/starterFlipbookShell';
import {
  SAMPLE_HERO_NAME_EN,
  SAMPLE_HERO_NAME_TR,
} from '../engine/sampleHeroAsset';
import { soundEngine } from '../engine/soundEngine';
import {
  applyDocumentLocale,
  registerStudioLocaleHook,
  translate,
  translateFmt,
  type TranslationKey,
} from '../i18n/translations';
import { timelapseRecorder } from '../engine/timelapseRecorder';
import { loadTourProgress, saveTourProgress } from '../engine/tourConfig';
import {
  loadPerformancePref,
  savePerformancePref,
  type PerformancePref,
} from '../engine/deviceTierEngine';

export interface CanvasFlushResult {
  ok: boolean;
  timedOut?: boolean;
  error?: unknown;
}

export interface CanvasActivityState {
  busy: boolean;
  dirty?: boolean;
  projectId: string | null;
  frameId: string | null;
}

export interface SignOutAccountOptions {
  forceDiscard?: boolean;
  checkUnsynced?: boolean;
}

export type PendingDeskSketchHandler = (
  destination: 'draw' | 'paper' | 'puppet' | 'film'
) => Promise<boolean> | boolean;

export interface DeletedFrameEntry {
  projectId: string;
  sceneId: string;
  index: number;
  frame: CelFrame;
}

let registeredCanvasFlusher: (() => Promise<void>) | null = null;
let inFlightCanvasFlush: Promise<void> | null = null;
let registeredCanvasActivityProbe: (() => CanvasActivityState) | null = null;
let registeredPendingDeskSketchHandler: PendingDeskSketchHandler | null = null;
let _runningPendingDeskSketch = false;
let _pendingDeskModeToken = 0;
let _inFlightCloudSync: {
  key: string;
  promise: Promise<void>;
  notifyRequested: boolean;
} | null = null;
let _exportReqToken = 0;
let _activeBootRunId = 0;
let _inExplicitAuthTransition = false;
let _applyingExternalTabSync = false;
let _lastSyncedTabDigest = '';
const _thumbRenderSeq = new Map<string, number>();
const exportPrewarmBarriers = new Map<ExportPrewarmTarget, () => Promise<void>>();

let persistTimer: ReturnType<typeof setTimeout> | null = null;
let pendingPersistTicket: ScopeEpochTicket | null = null;
let cloudSyncTimer: ReturnType<typeof setTimeout> | null = null;

/** Registers Desk InstantAliveStage pending-sketch handler so header/card mode switches auto-commit desk art */
export function registerPendingDeskSketchHandler(fn: PendingDeskSketchHandler | null): void {
  registeredPendingDeskSketchHandler = fn;
}

/** Returns true when a Desk sketch handler is currently registered */
export function hasPendingDeskSketch(): boolean {
  return registeredPendingDeskSketchHandler !== null;
}

function nextMonotonicIso(prevIso?: string): string {
  const nowMs = Date.now();
  const prevMs = prevIso ? Date.parse(prevIso) : NaN;
  const targetMs = Number.isFinite(prevMs) && prevMs >= nowMs ? prevMs + 1 : nowMs;
  return new Date(targetMs).toISOString();
}

/** Monotonic navigation epoch incremented on every mode/project/auth transition to guard async races */
export function getNavigationEpoch(): number {
  return scopeEpochGuard.getSnapshot().navEpoch;
}

/** Registers an optional async pre-warm barrier for Draw / Puppet / Film export modals */
export function registerExportPrewarmBarrier(
  target: ExportPrewarmTarget,
  fn: (() => Promise<void>) | null
): void {
  if (fn) {
    exportPrewarmBarriers.set(target, fn);
  } else {
    exportPrewarmBarriers.delete(target);
  }
}

/** Registers an optional live stroke/canvas-dirty probe from `DrawingStage` (`VETO-S1-07`) */
export function registerCanvasActivityProbe(
  fn: (() => CanvasActivityState) | null
): void {
  registeredCanvasActivityProbe = fn;
}

export function isCanvasDirtyOrDrawing(): CanvasActivityState {
  if (registeredCanvasActivityProbe) {
    try {
      return registeredCanvasActivityProbe();
    } catch {
      // fall through
    }
  }
  const st = useStudioStore.getState();
  const activeProj = st.projects.find((p) => p.id === st.activeProjectId);
  const activeFrame = activeProj?.frames[st.activeFrameIndex];
  const flushing = inFlightCanvasFlush !== null;
  return {
    busy: flushing,
    dirty: flushing,
    projectId: st.activeProjectId,
    frameId: activeFrame?.id ?? null,
  };
}

function collectMasterRigBlobKeys(
  rig: CharacterMasterRig | null | undefined,
  keysToWarm: Set<string>
): void {
  if (!rig) return;
  const views = rig.views;
  if (views) {
    for (const angle of ['front', 'threeQuarter', 'side', 'back'] as const) {
      const slot = views[angle];
      if (slot?.blobKey) keysToWarm.add(slot.blobKey);
    }
  }
  const mouthKeys = rig.faceSprites?.mouthBlobKeys;
  if (mouthKeys) {
    for (const k of Object.values(mouthKeys)) {
      if (k) keysToWarm.add(k);
    }
  }
  const eyeKeys = rig.faceSprites?.eyeBlobKeys;
  if (eyeKeys) {
    for (const k of Object.values(eyeKeys)) {
      if (k) keysToWarm.add(k);
    }
  }
}

function collectFilmActorBlobKeys(
  actor: FilmActor | null | undefined,
  keysToWarm: Set<string>
): void {
  if (!actor) return;
  if (actor.sourceBlobKey) keysToWarm.add(actor.sourceBlobKey);
  collectMasterRigBlobKeys(actor.masterRig, keysToWarm);
  const dec = actor.decomposed;
  if (dec) {
    if (dec.depthBlobKey) keysToWarm.add(dec.depthBlobKey);
    if (dec.normalBlobKey) keysToWarm.add(dec.normalBlobKey);
    for (const pt of dec.parts ?? []) {
      if (pt?.blobKey) keysToWarm.add(pt.blobKey);
    }
  }
}

function prewarmProjectBitmapsInBackground(
  proj: StudioProject | undefined,
  target: ExportPrewarmTarget
): void {
  if (!proj) return;
  const keysToWarm = new Set<string>();
  if (target === 'draw') {
    if (proj.backgroundBlobKey) keysToWarm.add(proj.backgroundBlobKey);
    for (const f of proj.frames.slice(0, 24)) {
      for (const l of f.layers) {
        if (l.visible && l.blobKey) keysToWarm.add(l.blobKey);
      }
    }
  } else if (target === 'puppet') {
    collectMasterRigBlobKeys(proj.masterRig, keysToWarm);
    for (const mr of proj.meshRigs ?? []) {
      if (mr.sourceBlobKey) keysToWarm.add(mr.sourceBlobKey);
    }
    for (const r of proj.rigs ?? []) {
      if (r.sourceBlobKey) keysToWarm.add(r.sourceBlobKey);
      for (const pt of r.parts) {
        if (pt.blobKey) keysToWarm.add(pt.blobKey);
      }
    }
  } else if (target === 'film') {
    collectMasterRigBlobKeys(proj.masterRig, keysToWarm);
    if (proj.filmGraph) {
      collectFilmActorBlobKeys(proj.filmGraph.actor, keysToWarm);
      for (const a of proj.filmGraph.actors ?? []) {
        collectFilmActorBlobKeys(a, keysToWarm);
      }
      const world = proj.filmGraph.world;
      if (world) {
        if (world.customBgBlobKey) keysToWarm.add(world.customBgBlobKey);
        if (world.decomposedBg?.depthBlobKey) keysToWarm.add(world.decomposedBg.depthBlobKey);
        for (const pl of world.decomposedBg?.planes ?? []) {
          if (pl?.blobKey) keysToWarm.add(pl.blobKey);
        }
      }
    }
  }
  for (const k of keysToWarm) {
    void getBlobBitmap(k).catch(() => {});
  }
}

export async function awaitExportPrewarmBarrier(target?: ExportPrewarmTarget): Promise<void> {
  const tasks: Promise<unknown>[] = [
    flushActiveCanvasNow(),
    useStudioStore.getState().ensureStarterProjectHydrated(),
  ];
  if (target) {
    const fn = exportPrewarmBarriers.get(target);
    if (fn) tasks.push(fn().catch(() => {}));
  } else {
    for (const fn of exportPrewarmBarriers.values()) {
      tasks.push(fn().catch(() => {}));
    }
  }
  await Promise.all(tasks).catch(() => {});
}

function triggerIdleWebGLTrimFor2DMode(mode: StudioMode): void {
  if (mode === 'draw' || mode === 'paper' || mode === 'desk') {
    void import('../engine/webglSkinnedRenderer')
      .then((m) => {
        const mod = m as {
          shrinkWebGLMasterBuffersFor2DMode?: () => void;
          trimWebGLIdleBuffers?: (maxAgeFrames?: number) => void;
        };
        if (mode === 'draw' || mode === 'paper') {
          mod.shrinkWebGLMasterBuffersFor2DMode?.();
        }
        mod.trimWebGLIdleBuffers?.(0);
      })
      .catch(() => {});
  }
}

/** Registers active DrawWorkspace canvas flusher so frame/scene/play/export actions NEVER lose the last stroke */
export function registerCanvasFlusher(fn: (() => Promise<void>) | null): void {
  registeredCanvasFlusher = fn;
}

let flushQueueTail: Promise<CanvasFlushResult> = Promise.resolve({ ok: true });
let activeFlushQueueDepth = 0;

async function executeSingleCanvasFlushNow(opts?: {
  timeoutMs?: number;
}): Promise<CanvasFlushResult> {
  if (!registeredCanvasFlusher && !inFlightCanvasFlush) {
    return { ok: true };
  }
  const timeoutMs = opts?.timeoutMs ?? 2_500;
  const invokeFlusherSafely = (): Promise<void> => {
    if (!registeredCanvasFlusher) return Promise.resolve();
    try {
      return Promise.resolve(registeredCanvasFlusher());
    } catch (syncErr) {
      return Promise.reject(syncErr);
    }
  };
  const currentRun = inFlightCanvasFlush
    ? inFlightCanvasFlush.catch(() => undefined).then(invokeFlusherSafely)
    : invokeFlusherSafely();
  const settledChain = currentRun
    .then(
      () => undefined,
      () => undefined
    )
    .finally(() => {
      if (inFlightCanvasFlush === settledChain) {
        inFlightCanvasFlush = null;
      }
    });
  inFlightCanvasFlush = settledChain;

  let timer: ReturnType<typeof setTimeout> | null = null;
  try {
    await Promise.race([
      currentRun,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error('CANVAS_FLUSH_TIMEOUT')), timeoutMs);
      }),
    ]);
    return { ok: true };
  } catch (err) {
    const timedOut = (err as Error | undefined)?.message === 'CANVAS_FLUSH_TIMEOUT';
    if (timedOut && inFlightCanvasFlush === settledChain) {
      inFlightCanvasFlush = null;
    }
    return { ok: false, timedOut, error: err };
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
  }
}

function enqueueCanvasFlushInternal(opts?: {
  timeoutMs?: number;
  ticket?: ScopeEpochTicket;
  onSettled?: (res: CanvasFlushResult) => void;
}): Promise<CanvasFlushResult> {
  if (opts?.ticket && !opts.ticket.isCurrentScope()) {
    const skipped: CanvasFlushResult = { ok: true };
    if (opts.onSettled) {
      try {
        opts.onSettled(skipped);
      } catch {
        // Fault-isolated callback
      }
    }
    return Promise.resolve(skipped);
  }

  const hadFlusherAtEnqueue = registeredCanvasFlusher !== null;
  if (!hadFlusherAtEnqueue && !inFlightCanvasFlush && activeFlushQueueDepth === 0) {
    const okRes: CanvasFlushResult = { ok: true };
    if (opts?.onSettled) {
      try {
        opts.onSettled(okRes);
      } catch {
        // Fault-isolated callback
      }
    }
    return Promise.resolve(okRes);
  }

  if (activeFlushQueueDepth === 0 && !inFlightCanvasFlush) {
    activeFlushQueueDepth += 1;
    let flushPromise: Promise<CanvasFlushResult>;
    try {
      flushPromise = executeSingleCanvasFlushNow({ timeoutMs: opts?.timeoutMs });
    } catch (syncErr) {
      flushPromise = Promise.resolve({ ok: false, error: syncErr });
    }
    const run = flushPromise
      .then((res): CanvasFlushResult => {
        try {
          opts?.onSettled?.(res);
        } catch {
          // Fault-isolated callback
        }
        return res;
      })
      .finally(() => {
        activeFlushQueueDepth = Math.max(0, activeFlushQueueDepth - 1);
      });
    flushQueueTail = run.catch((): CanvasFlushResult => ({ ok: false }));
    return run;
  }

  activeFlushQueueDepth += 1;
  const run = flushQueueTail
    .catch((): CanvasFlushResult => ({ ok: false }))
    .then(async (): Promise<CanvasFlushResult> => {
      if (opts?.ticket && !opts.ticket.isCurrentScope()) {
        const skipped: CanvasFlushResult = { ok: true };
        try {
          opts.onSettled?.(skipped);
        } catch {
          // Fault-isolated callback
        }
        return skipped;
      }
      if (!hadFlusherAtEnqueue && !inFlightCanvasFlush) {
        const skipped: CanvasFlushResult = { ok: true };
        try {
          opts?.onSettled?.(skipped);
        } catch {
          // Fault-isolated callback
        }
        return skipped;
      }
      const res = await executeSingleCanvasFlushNow({ timeoutMs: opts?.timeoutMs });
      try {
        opts?.onSettled?.(res);
      } catch {
        // Fault-isolated callback
      }
      return res;
    })
    .finally(() => {
      activeFlushQueueDepth = Math.max(0, activeFlushQueueDepth - 1);
    });
  flushQueueTail = run.catch((): CanvasFlushResult => ({ ok: false }));
  return run;
}

/**
 * Fault-isolated, non-poisoning active canvas flush bounded by a hard `2_500 ms` timeout (`VETO-S1-04`).
 * Serialized on `flushQueueTail` and never throws/rejects so callers
 * (`scheduleSerializedCanvasFlush()` or `await flushActiveCanvasNow()`)
 * can never stall transitions or emit `UnhandledRejection`.
 */
export function flushActiveCanvasNow(opts?: {
  timeoutMs?: number;
}): Promise<CanvasFlushResult> {
  return enqueueCanvasFlushInternal({ timeoutMs: opts?.timeoutMs });
}

export function enqueueSerializedCanvasFlush(opts?: {
  timeoutMs?: number;
  ticket?: ScopeEpochTicket;
  onSettled?: (res: CanvasFlushResult) => void;
}): Promise<CanvasFlushResult> {
  return enqueueCanvasFlushInternal(opts);
}

export function scheduleSerializedCanvasFlush(opts?: {
  timeoutMs?: number;
  ticket?: ScopeEpochTicket;
  onSettled?: (res: CanvasFlushResult) => void;
}): void {
  void enqueueSerializedCanvasFlush(opts).catch(() => {});
}

export function cancelPendingPersistenceTimers(): void {
  if (persistTimer !== null) {
    clearTimeout(persistTimer);
    persistTimer = null;
  }
  pendingPersistTicket = null;
  if (cloudSyncTimer !== null) {
    clearTimeout(cloudSyncTimer);
    cloudSyncTimer = null;
  }
}

/**
 * Flushes any queued 180ms `schedulePersist` write to its exact captured `ScopeEpochTicket.activeScope`
 * BEFORE switching auth scopes or closing the page (`VETO-S1-05`).
 */
async function flushPendingPersistBeforeTransition(): Promise<void> {
  const ticket = pendingPersistTicket;
  if (persistTimer !== null) {
    clearTimeout(persistTimer);
    persistTimer = null;
  }
  pendingPersistTicket = null;
  if (!ticket || !ticket.isCurrentVault()) {
    return;
  }
  const liveProjects = useStudioStore.getState().projects;
  try {
    await saveAllProjectsForScope(ticket.activeScope, liveProjects, {
      vaultGeneration: ticket.vaultGeneration,
    });
    broadcastProjectsUpdatedIfChanged(ticket.activeScope, liveProjects);
  } catch {
    // RAM mirror inside db.ts preserves unsaved projects on failure
  }
}

export async function flushScheduledPersistNow(opts?: {
  timeoutMs?: number;
}): Promise<void> {
  const timeoutMs = Math.max(50, opts?.timeoutMs ?? 1_200);
  const runPersist = (): Promise<void> => {
    if (persistTimer !== null && pendingPersistTicket) {
      return flushPendingPersistBeforeTransition();
    }
    const scope = getActiveStorageScope();
    const snap = scopeEpochGuard.getSnapshot();
    return saveAllProjectsForScope(scope, useStudioStore.getState().projects, {
      vaultGeneration: snap.vaultGeneration,
    }).catch(() => {});
  };

  let timer: ReturnType<typeof setTimeout> | null = null;
  try {
    await Promise.race([
      runPersist(),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
      }),
    ]);
  } catch {
    // RAM mirror inside db.ts preserves unsaved projects on failure or timeout
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
  }
}

if (typeof window !== 'undefined') {
  const onPageLeave = () => {
    scheduleSerializedCanvasFlush({
      timeoutMs: 800,
      onSettled: () => {
        void flushScheduledPersistNow();
      },
    });
  };
  window.addEventListener('pagehide', onPageLeave);
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') {
        onPageLeave();
      }
    });
  }
}

/** Pure helpers to keep 2D camera keyframe indices synced when frames are inserted, deleted, or reordered */
export function shiftCameraKeyframesOnInsert(
  keyframes: CameraKeyframe[] | undefined,
  insertAt: number
): CameraKeyframe[] {
  if (!keyframes || keyframes.length === 0) return [];
  return keyframes
    .map((kf) => (kf.frame >= insertAt ? { ...kf, frame: kf.frame + 1 } : kf))
    .sort((a, b) => a.frame - b.frame);
}

export function shiftCameraKeyframesOnDelete(
  keyframes: CameraKeyframe[] | undefined,
  deletedIndex: number
): CameraKeyframe[] {
  if (!keyframes || keyframes.length === 0) return [];
  return keyframes
    .filter((kf) => kf.frame !== deletedIndex)
    .map((kf) => (kf.frame > deletedIndex ? { ...kf, frame: kf.frame - 1 } : kf))
    .sort((a, b) => a.frame - b.frame);
}

export function shiftCameraKeyframesOnMove(
  keyframes: CameraKeyframe[] | undefined,
  fromIndex: number,
  toIndex: number
): CameraKeyframe[] {
  if (!keyframes || keyframes.length === 0 || fromIndex === toIndex) return keyframes ?? [];
  return keyframes
    .map((kf) => {
      if (kf.frame === fromIndex) return { ...kf, frame: toIndex };
      if (fromIndex < toIndex && kf.frame > fromIndex && kf.frame <= toIndex) {
        return { ...kf, frame: kf.frame - 1 };
      }
      if (fromIndex > toIndex && kf.frame >= toIndex && kf.frame < fromIndex) {
        return { ...kf, frame: kf.frame + 1 };
      }
      return kf;
    })
    .sort((a, b) => a.frame - b.frame);
}

export interface ToastNotice {
  id: string;
  message: string;
  tone: 'ok' | 'error' | 'info';
}

const PREFS_KEY = 'kagit:ui-prefs:v1';

interface UiPrefs {
  theme: StudioTheme;
  locale: StudioLocale;
  soundEnabled: boolean;
  lightboxDim: number;
}

function loadUiPrefs(): UiPrefs {
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(PREFS_KEY);
      if (raw) {
        const p = JSON.parse(raw) as Partial<UiPrefs>;
        return {
          theme: p.theme === 'day' ? 'day' : 'night',
          locale: p.locale === 'tr' ? 'tr' : p.locale ? 'en' : 'tr',
          soundEnabled: p.soundEnabled ?? true,
          lightboxDim: typeof p.lightboxDim === 'number' ? p.lightboxDim : 1,
        };
      }
    }
  } catch {
    // ignore restricted localStorage
  }
  return { theme: 'night', locale: 'tr', soundEnabled: true, lightboxDim: 1 };
}

function saveUiPrefs(prefs: UiPrefs): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
    }
  } catch {
    // ignore
  }
}

function collectProtectedUndoBlobKeys(
  entry: {
    projectId: string;
    sceneId?: string;
    index: number;
    frame: CelFrame;
  } | null
): string[] {
  if (!entry || !entry.frame) return [];
  const keys: string[] = [];
  if (entry.frame.thumbKey) keys.push(entry.frame.thumbKey);
  if (entry.frame.paperOriginalBlobKey) keys.push(entry.frame.paperOriginalBlobKey);
  for (const l of entry.frame.layers || []) {
    if (l?.blobKey) keys.push(l.blobKey);
  }
  return keys;
}

function broadcastProjectsUpdatedIfChanged(
  scope: VaultScope,
  projects: StudioProject[]
): void {
  if (_applyingExternalTabSync) return;
  const digest = computeProjectsDigest(projects);
  if (digest === _lastSyncedTabDigest) return;
  _lastSyncedTabDigest = digest;
  publishTabSyncMessage({
    type: 'PROJECTS_UPDATED',
    scope,
    digest,
    updatedProjectIds: projects.map((p) => p.id),
  });
}

function scheduleCloudPush(originTicket?: ScopeEpochTicket): void {
  if (_applyingExternalTabSync) return;
  const state = useStudioStore.getState();
  const user = state.cloudUser;
  if (!user) return;

  const ticket = originTicket ?? scopeEpochGuard.issueTicket('scope');
  if (ticket.activeScope !== user.id) return;

  if (cloudSyncTimer !== null) clearTimeout(cloudSyncTimer);
  cloudSyncTimer = setTimeout(() => {
    cloudSyncTimer = null;
    if (!ticket.isCurrentScope()) return;
    const curState = useStudioStore.getState();
    if (!curState.cloudUser || curState.cloudUser.id !== user.id) return;

    const uid = curState.cloudUser.id;
    void withCrossTabSyncLock(
      `cloud-push:${uid}`,
      async () => {
        if (!ticket.isCurrentScope()) return;
        useStudioStore.setState({
          cloudSyncStatus: 'syncing',
          cloudSyncErrorKey: null,
          cloudSyncErrorMessage: null,
        });

        const liveProjects = useStudioStore.getState().projects;
        const pushRes = await pushLocalChangesToCloud(uid, liveProjects, {
          signal: ticket.signal,
        });

        if (!ticket.isCurrentScope() || useStudioStore.getState().cloudUser?.id !== uid) {
          return;
        }

        if (pushRes.ok) {
          useStudioStore.setState({
            cloudSyncStatus: 'synced',
            cloudLastSyncedAt: Date.now(),
            cloudSyncErrorKey: null,
            cloudSyncErrorMessage: null,
          });
        } else {
          const loc = useStudioStore.getState().locale;
          const errKey = pushRes.errorKey ?? 'cloudErrServerGeneric';
          useStudioStore.setState({
            cloudSyncStatus: pushRes.status,
            cloudSyncErrorKey: errKey,
            cloudSyncErrorMessage: translate(loc, errKey),
          });
        }
      },
      { ifAvailable: true }
    ).catch(() => {
      if (ticket.isCurrentScope() && useStudioStore.getState().cloudUser?.id === user.id) {
        const loc = useStudioStore.getState().locale;
        useStudioStore.setState({
          cloudSyncStatus: 'offline-pending',
          cloudSyncErrorKey: 'cloudErrNetworkOffline',
          cloudSyncErrorMessage: translate(loc, 'cloudErrNetworkOffline'),
        });
      }
    });
  }, 1_400);
}

/**
 * Scope- & generation-sealed debounced persistence (`VETO-S1-05`, `VETO-S3-08`):
 * - Preserves exact `(_hintProjects?: StudioProject[]) => void` call signature across all call-sites.
 * - Never captures a stale `projects` array closure; reads live `useStudioStore.getState().projects`
 *   when firing and writes strictly to `ticket.activeScope` only if `ticket.isCurrentVault()` holds.
 */
function schedulePersist(hintProjects?: StudioProject[]): void {
  if (_applyingExternalTabSync) return;

  const ticket = scopeEpochGuard.issueTicket('scope');
  pendingPersistTicket = ticket;

  // Track modified non-starter projects in this tab so multi-tab disk merge & clock-skew protection know what changed
  const prevById = new Map(
    useStudioStore.getState().projects.map((p) => [p.id, p.updatedAt])
  );
  if (hintProjects) {
    for (const p of hintProjects) {
      if (isStarterDemoProject(p)) continue;
      if (!prevById.has(p.id) || prevById.get(p.id) !== p.updatedAt) {
        markProjectDirtyInTab(p.id, ticket.activeScope);
      }
    }
  } else {
    const activePid = useStudioStore.getState().activeProjectId;
    if (activePid) {
      markProjectDirtyInTab(activePid, ticket.activeScope);
    }
  }

  if (persistTimer !== null) {
    clearTimeout(persistTimer);
  }

  persistTimer = setTimeout(() => {
    persistTimer = null;
    if (pendingPersistTicket === ticket) {
      pendingPersistTicket = null;
    }
    if (!ticket.isCurrentVault()) {
      return;
    }

    const liveProjects = useStudioStore.getState().projects;
    void saveAllProjectsForScope(ticket.activeScope, liveProjects, {
      vaultGeneration: ticket.vaultGeneration,
    })
      .then(() => {
        if (!ticket.isCurrentVault()) return;
        broadcastProjectsUpdatedIfChanged(ticket.activeScope, liveProjects);
        scheduleCloudPush(ticket);
      })
      .catch((err) => {
        if (err instanceof StorageQuotaError && ticket.isCurrentScope()) {
          const loc = useStudioStore.getState().locale;
          useStudioStore
            .getState()
            .notify(translate(loc, 'storageQuotaExceededDesc'), 'error');
        }
      });
  }, 180);
}

function createBlankFrame(): CelFrame {
  return {
    id: makeId('frm'),
    hold: 1,
    thumbKey: null,
    note: '',
    cameraShake: 0,
    layers: [
      {
        id: makeId('lyr'),
        name: 'Eskiz (Mavi)',
        role: 'rough',
        visible: true,
        locked: false,
        opacity: 0.75,
        blendMode: 'source-over',
        blobKey: null,
      },
      {
        id: makeId('lyr'),
        name: 'Boya',
        role: 'color',
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'source-over',
        blobKey: null,
      },
      {
        id: makeId('lyr'),
        name: 'Mürekkep',
        role: 'ink',
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'multiply',
        blobKey: null,
      },
    ],
  };
}

function buildBlankProjectRecord(
  name: string,
  aspect: AspectPreset,
  fps: StudioProject['fps'],
  locale: StudioLocale
): { project: StudioProject; inkLayerId: string } {
  const dim = ASPECT_DIMENSIONS[aspect];
  const now = new Date().toISOString();
  const firstFrame = createBlankFrame();
  const scId = makeId('scn');
  const scene: StudioScene = {
    id: scId,
    name: 'Sahne 1',
    frames: [firstFrame],
    backgroundBlobKey: null,
    backgroundParallax: 0.35,
    cameraKeyframes: [],
    atmosphere: 'none',
  };
  const defaultTitle = translate(locale, 'deskNewAnimationName');
  const project: StudioProject = {
    id: makeId('prj'),
    name: name.trim() || defaultTitle,
    aspect,
    width: dim.w,
    height: dim.h,
    fps,
    paperColor: '#F7F3E9',
    paperStyle: 'bristol',
    paperGrain: 0.32,
    isUntouchedStarterDemo: false,
    frames: [firstFrame],
    scenes: [scene],
    activeSceneId: scId,
    backgroundBlobKey: null,
    backgroundParallax: 0.35,
    cameraKeyframes: [],
    atmosphere: 'none',
    rigs: [],
    meshRigs: [],
    audio: null,
    references: [],
    palette: [
      '#1C1917',
      '#E54D2E',
      '#2563EB',
      '#D99B26',
      '#16A34A',
      '#8B5E3C',
      '#EFE6D5',
    ],
    recentColors: ['#1C1917', '#E54D2E', '#2563EB', '#D99B26'],
    createdAt: now,
    updatedAt: now,
  };
  const inkLayer =
    firstFrame.layers.find((l) => l.role === 'ink') ?? firstFrame.layers[0];
  return { project, inkLayerId: inkLayer.id };
}

export function isSampleHeroMeshRig(rig: MeshWarpRig | null | undefined): boolean {
  if (!rig) return false;
  const name = (rig.name || '').trim();
  return (
    name === `${SAMPLE_HERO_NAME_TR} (Hazır Kukla)` ||
    name === `${SAMPLE_HERO_NAME_EN} (Preset Puppet)` ||
    name === SAMPLE_HERO_NAME_TR ||
    name === SAMPLE_HERO_NAME_EN
  );
}

export function pickPreferredMeshRig(
  rigs: MeshWarpRig[] | null | undefined
): MeshWarpRig | null {
  if (!rigs || rigs.length === 0) return null;
  return rigs.find((r) => !isSampleHeroMeshRig(r)) ?? rigs[0] ?? null;
}

export function isStarterFrameSet(project: StudioProject | null | undefined): boolean {
  if (!project) return false;
  if (isUntouchedStarterProject(project)) return true;
  if (project.starterPendingHydration) {
    return (
      !project.backgroundBlobKey &&
      (project.scenes?.length ?? 1) <= 1 &&
      !project.frames.some(
        (f) =>
          Boolean(f.paperOriginalBlobKey) ||
          (f.cameraShake ?? 0) > 0 ||
          f.layers.some((l) => Boolean(l.blobKey))
      )
    );
  }
  const isStarterName =
    project.name === 'Kağıt Uçak & Rüzgar' || project.name === 'Paper Plane & Wind';
  if (!isStarterName) return false;
  if (project.backgroundBlobKey || (project.scenes?.length ?? 1) > 1) return false;
  if (
    project.createdAt &&
    project.updatedAt &&
    project.updatedAt !== project.createdAt
  ) {
    return false;
  }
  if (
    project.frames.length !== STARTER_NOTES_16.length ||
    !project.frames.every(
      (f, idx) =>
        f.hold === 1 &&
        !f.paperOriginalBlobKey &&
        !(f.cameraShake && f.cameraShake > 0) &&
        (f.note ?? '') === STARTER_NOTES_16[idx]
    )
  ) {
    return false;
  }
  const framesWithBlobs = project.frames.filter((f) =>
    f.layers.some((l) => Boolean(l.blobKey))
  ).length;
  return framesWithBlobs === 0 || framesWithBlobs === STARTER_NOTES_16.length;
}

export function hasNonStarterUserFrames(project: StudioProject | null | undefined): boolean {
  if (!project) return false;
  if (isStarterFrameSet(project)) return false;
  return project.frames.some((f) => f.layers.some((l) => Boolean(l.blobKey)));
}

/**
 * Returns true iff the project (or explicit `frames` subset) contains drawable pixel content:
 * at least one non-null layer `blobKey`, `paperOriginalBlobKey`, or scene/project `backgroundBlobKey`.
 */
export function hasProjectDrawableContent(
  project: StudioProject | null | undefined,
  frames?: StudioProject['frames']
): boolean {
  if (!project) return false;
  if (project.backgroundBlobKey) return true;
  if (!frames && (project.scenes ?? []).some((sc) => Boolean(sc?.backgroundBlobKey))) {
    return true;
  }
  const checkedFrames =
    frames ??
    (project.scenes && project.scenes.length > 0
      ? project.scenes.flatMap((sc) => (Array.isArray(sc?.frames) ? sc.frames : []))
      : project.frames);
  if (!Array.isArray(checkedFrames) || checkedFrames.length === 0) return false;
  return checkedFrames.some((f) => {
    if (!f) return false;
    if ((f as { backgroundBlobKey?: string | null }).backgroundBlobKey) return true;
    if (f.paperOriginalBlobKey) return true;
    return Array.isArray(f.layers) && f.layers.some((l) => Boolean(l?.blobKey));
  });
}

export function hasUserArtworkForStudio(project: StudioProject | null | undefined): boolean {
  if (!project) return false;
  if (hasNonStarterUserFrames(project)) return true;
  if (project.filmGraph?.actor?.sourceBlobKey) return true;
  if ((project.meshRigs ?? []).some((r) => Boolean(r.sourceBlobKey) && !isSampleHeroMeshRig(r))) {
    return true;
  }
  return false;
}

function hasAnyUserCharacterForProject(project: StudioProject | null | undefined): boolean {
  if (!project) return false;
  if (project.masterRig) return true;
  if (project.filmGraph?.actor?.sourceBlobKey) return true;
  if ((project.meshRigs ?? []).some((r) => Boolean(r.sourceBlobKey) && !isSampleHeroMeshRig(r))) {
    return true;
  }
  if ((project.rigs ?? []).length > 0) return true;
  return hasNonStarterUserFrames(project);
}

async function buildSyncedMeshRigFromFilmActor(
  actor: FilmActor,
  fallbackTitle: string
): Promise<MeshWarpRig | null> {
  if (!actor.sourceBlobKey) return null;
  const [
    { createMeshPinsFromAutoRigReport, createPinTemplate, generateMeshPresetFrames },
    { analyzeAutoRigRGBA },
    { analyzeCanvasAnatomy },
  ] = await Promise.all([
    import('../engine/meshWarpEngine'),
    import('../engine/autoRigSetupEngine'),
    import('../engine/cartoonMotionEngine'),
  ]);

  const bmp = await getBlobBitmap(actor.sourceBlobKey).catch(() => null);
  const totalFrames = 24;
  if (bmp && typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    const cw = Math.max(32, bmp.width || actor.sourceW || 512);
    const ch = Math.max(32, bmp.height || actor.sourceH || 512);
    c.width = cw;
    c.height = ch;
    try {
      const ctx = c.getContext('2d', { willReadFrequently: true }) ?? c.getContext('2d');
      if (ctx) {
        ctx.drawImage(bmp, 0, 0, cw, ch);
        const rgba = ctx.getImageData(0, 0, cw, ch).data;
        const anatomy = analyzeCanvasAnatomy(c);
        const report = analyzeAutoRigRGBA(rgba, cw, ch, {
          anatomy,
          creatureClass: actor.creatureClass,
        });
        const detectedClass = actor.creatureClass ?? report.quality.detectedCreatureClass;
        const pins = createMeshPinsFromAutoRigReport(report, anatomy);
        const frames = generateMeshPresetFrames(pins, totalFrames, 'breathe', detectedClass);
        return {
          id: makeId('mrg'),
          name: actor.name || fallbackTitle,
          sourceBlobKey: actor.sourceBlobKey,
          sourceW: cw,
          sourceH: ch,
          pins,
          frames,
          totalFrames,
          lineBoil: 0.35,
          mouthPos: {
            x: Number(anatomy.mouthX.toFixed(3)),
            y: Number(anatomy.mouthY.toFixed(3)),
            scale: Number(anatomy.mouthScale.toFixed(2)),
          },
          autoBlink: true,
          creatureClass: detectedClass,
          autoRigSummary: {
            score: report.quality.overallScore,
            secondaryChainCount: report.quality.secondaryChainCount,
            rigidPropCount: report.quality.rigidPropCount,
          },
        };
      }
    } finally {
      c.width = 0;
      c.height = 0;
    }
  }

  const detectedClass = actor.creatureClass ?? 'humanoid';
  const tpl =
    detectedClass === 'quadruped'
      ? 'creature'
      : detectedClass === 'amorphous_vehicle'
        ? 'simple'
        : 'humanoid';
  const pins = createPinTemplate(tpl);
  const frames = generateMeshPresetFrames(pins, totalFrames, 'breathe', detectedClass);
  const mouthY = Number(Math.max(0.14, Math.min(0.45, (actor.rigidHeadEndY || 0.34) * 0.72)).toFixed(3));
  return {
    id: makeId('mrg'),
    name: actor.name || fallbackTitle,
    sourceBlobKey: actor.sourceBlobKey,
    sourceW: actor.sourceW || 512,
    sourceH: actor.sourceH || 512,
    pins,
    frames,
    totalFrames,
    lineBoil: 0.35,
    mouthPos: { x: 0.5, y: mouthY, scale: 1 },
    autoBlink: true,
    creatureClass: detectedClass,
  };
}

async function buildSyncedFilmGraphFromMeshRig(
  rig: MeshWarpRig,
  fallbackTitle: string,
  existingGraph?: FilmProjectGraph
): Promise<FilmProjectGraph | null> {
  if (!rig.sourceBlobKey) return null;
  const [
    {
      compileDirectorPromptToFilmGraph,
      DEFAULT_STYLE_DNA,
      DIRECTOR_PRESETS,
      extractStyleDNAFromPixels,
    },
    { analyzeCanvasAnatomy },
  ] = await Promise.all([
    import('../engine/film25dEngine'),
    import('../engine/cartoonMotionEngine'),
  ]);

  let styleDna = DEFAULT_STYLE_DNA;
  let rigidHeadEndY = 0.32;
  const headPin = rig.pins.find((p) => p.role === 'head');
  if (headPin) {
    rigidHeadEndY = Math.max(0.18, Math.min(0.55, headPin.y + 0.14));
  }

  const bmp = await getBlobBitmap(rig.sourceBlobKey).catch(() => null);
  if (bmp && typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    const cw = Math.max(32, bmp.width || rig.sourceW || 512);
    const ch = Math.max(32, bmp.height || rig.sourceH || 512);
    c.width = cw;
    c.height = ch;
    try {
      const ctx = c.getContext('2d', { willReadFrequently: true }) ?? c.getContext('2d');
      if (ctx) {
        ctx.drawImage(bmp, 0, 0, cw, ch);
        const rgba = ctx.getImageData(0, 0, cw, ch).data;
        styleDna = extractStyleDNAFromPixels(rgba, cw, ch);
        const anatomy = analyzeCanvasAnatomy(c);
        rigidHeadEndY = anatomy.headEndV;
      }
    } finally {
      c.width = 0;
      c.height = 0;
    }
  }

  const actor: FilmActor = {
    id: existingGraph?.actor?.id ?? makeId('act'),
    name: rig.name || fallbackTitle,
    sourceBlobKey: rig.sourceBlobKey,
    sourceW: rig.sourceW || 512,
    sourceH: rig.sourceH || 512,
    styleDna,
    rigidHeadEndY,
    secondaryPhysics: false,
    creatureClass: rig.creatureClass,
    decomposed: null,
  };

  if (existingGraph) {
    const nextActors = existingGraph.actors
      ? existingGraph.actors.map((a, idx) =>
          idx === 0 || a.id === existingGraph.actor.id ? actor : a
        )
      : undefined;
    return {
      ...existingGraph,
      actor,
      ...(nextActors ? { actors: nextActors } : {}),
    };
  }

  return compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt, actor);
}

const _inFlightMeshSeedByProj = new Map<string, Promise<void>>();
const _inFlightFilmSeedByProj = new Map<string, Promise<void>>();

async function seedMeshRigFromFilmActor(projectId: string): Promise<void> {
  const existingJob = _inFlightMeshSeedByProj.get(projectId);
  if (existingJob) return existingJob;

  const job = (async () => {
    try {
      const ticket = scopeEpochGuard.issueTicket('nav');
      const st = useStudioStore.getState();
      const proj = st.projects.find((p) => p.id === projectId);
      const actor = proj?.filmGraph?.actor;
      if (!proj || !actor?.sourceBlobKey) return;
      if ((proj.meshRigs ?? []).some((r) => !isSampleHeroMeshRig(r))) return;

      const syncedRig = await buildSyncedMeshRigFromFilmActor(
        actor,
        translate(st.locale, 'storeMyLiveSketchName')
      );
      if (!syncedRig || !ticket.isCurrentScope() || !ticket.isCurrentNav()) return;

      const latest = useStudioStore.getState().projects.find((p) => p.id === projectId);
      if (!latest || !latest.filmGraph?.actor?.sourceBlobKey) return;
      if ((latest.meshRigs ?? []).some((r) => !isSampleHeroMeshRig(r))) return;

      markProjectDirtyInTab(projectId, ticket.activeScope);
      const nextProjects = useStudioStore.getState().projects.map((p) =>
        p.id === projectId
          ? {
              ...p,
              isUntouchedStarterDemo: false,
              meshRigs: [syncedRig, ...(p.meshRigs ?? []).filter((r) => !isSampleHeroMeshRig(r))],
              updatedAt: new Date().toISOString(),
            }
          : p
      );
      schedulePersist(nextProjects);
      useStudioStore.setState({ projects: nextProjects });
    } catch {
      // Non-fatal: stage stays usable
    } finally {
      _inFlightMeshSeedByProj.delete(projectId);
    }
  })();

  _inFlightMeshSeedByProj.set(projectId, job);
  return job;
}

async function seedFilmGraphFromMeshRig(
  projectId: string,
  preferredRig?: MeshWarpRig | null,
  existingGraph?: FilmProjectGraph
): Promise<void> {
  const existingJob = _inFlightFilmSeedByProj.get(projectId);
  if (existingJob) return existingJob;

  const job = (async () => {
    try {
      const ticket = scopeEpochGuard.issueTicket('nav');
      const st = useStudioStore.getState();
      const proj = st.projects.find((p) => p.id === projectId);
      if (!proj) return;
      const rig = preferredRig ?? pickPreferredMeshRig(proj.meshRigs);
      if (!rig?.sourceBlobKey) return;

      const syncedGraph = await buildSyncedFilmGraphFromMeshRig(
        rig,
        translate(st.locale, 'storeMyLiveSketchName'),
        existingGraph
      );
      if (!syncedGraph || !ticket.isCurrentScope() || !ticket.isCurrentNav()) return;

      const latest = useStudioStore.getState().projects.find((p) => p.id === projectId);
      if (!latest) return;
      if (latest.filmGraph && latest.filmGraph.actor?.sourceBlobKey) return;

      markProjectDirtyInTab(projectId, ticket.activeScope);
      const nextProjects = useStudioStore.getState().projects.map((p) =>
        p.id === projectId
          ? {
              ...p,
              isUntouchedStarterDemo: false,
              filmGraph: syncedGraph,
              updatedAt: new Date().toISOString(),
            }
          : p
      );
      schedulePersist(nextProjects);
      useStudioStore.setState({ projects: nextProjects });
    } catch {
      // Non-fatal: stage stays usable
    } finally {
      _inFlightFilmSeedByProj.delete(projectId);
    }
  })();

  _inFlightFilmSeedByProj.set(projectId, job);
  return job;
}

/** Ensures every loaded legacy or new project has a consistent scenes[] array & activeSceneId */
function normalizeProject(p: StudioProject): StudioProject {
  if (p.scenes && p.scenes.length > 0) {
    const activeSc = p.scenes.find((s) => s.id === p.activeSceneId) ?? p.scenes[0];
    return {
      ...p,
      paperStyle: p.paperStyle ?? 'bristol',
      meshRigs: p.meshRigs ?? [],
      recentColors: p.recentColors ?? p.palette.slice(0, 6),
      activeSceneId: activeSc.id,
      frames: activeSc.frames,
      backgroundBlobKey: activeSc.backgroundBlobKey ?? p.backgroundBlobKey ?? null,
      backgroundParallax: activeSc.backgroundParallax ?? p.backgroundParallax ?? 0.35,
      cameraKeyframes: activeSc.cameraKeyframes ?? p.cameraKeyframes ?? [],
      atmosphere: activeSc.atmosphere ?? p.atmosphere ?? 'none',
    };
  }
  const scId = makeId('scn');
  const firstScene: StudioScene = {
    id: scId,
    name: 'Sahne 1',
    frames: p.frames.length > 0 ? p.frames : [createBlankFrame()],
    backgroundBlobKey: p.backgroundBlobKey ?? null,
    backgroundParallax: p.backgroundParallax ?? 0.35,
    cameraKeyframes: p.cameraKeyframes ?? [],
    atmosphere: p.atmosphere ?? 'none',
  };
  return {
    ...p,
    paperStyle: p.paperStyle ?? 'bristol',
    meshRigs: p.meshRigs ?? [],
    recentColors: p.recentColors ?? p.palette.slice(0, 6),
    scenes: [firstScene],
    activeSceneId: scId,
    frames: firstScene.frames,
    backgroundBlobKey: firstScene.backgroundBlobKey,
    backgroundParallax: firstScene.backgroundParallax,
    cameraKeyframes: firstScene.cameraKeyframes,
    atmosphere: firstScene.atmosphere,
  };
}

/** Updates a specific scene by ID (or the active scene when `sceneId` is omitted) and stamps `isUntouchedStarterDemo: false` */
function patchSceneById(
  proj: StudioProject,
  targetSceneId: string | undefined,
  updater: (scene: StudioScene) => StudioScene
): StudioProject {
  const norm = normalizeProject(proj);
  const resolvedSceneId = targetSceneId ?? norm.activeSceneId;
  const scenes = (norm.scenes ?? []).map((sc) =>
    sc.id === resolvedSceneId ? updater(sc) : sc
  );
  const active = scenes.find((s) => s.id === norm.activeSceneId) ?? scenes[0];
  return {
    ...norm,
    isUntouchedStarterDemo: false,
    scenes,
    frames: active.frames,
    backgroundBlobKey: active.backgroundBlobKey ?? null,
    backgroundParallax: active.backgroundParallax ?? 0.35,
    cameraKeyframes: active.cameraKeyframes ?? [],
    atmosphere: active.atmosphere ?? 'none',
    updatedAt: nextMonotonicIso(norm.updatedAt),
  };
}

function patchActiveScene(
  proj: StudioProject,
  updater: (scene: StudioScene) => StudioScene
): StudioProject {
  return patchSceneById(proj, undefined, updater);
}

export function getThumbRenderSeqSizeForTests(): number {
  return _thumbRenderSeq.size;
}

/**
 * Monotonic, fault-isolated async frame thumbnail refresher (`U5-06` IIFE race fix).
 * Coalesces rapid layer visibility/order/delete edits per `frameId` without clobbering newer edits.
 */
function scheduleFrameThumbRefresh(
  projectId: string,
  sceneId: string | undefined,
  frameId: string,
  hideRoughBlue = false
): void {
  if (typeof document === 'undefined') return;
  const ticket = scopeEpochGuard.issueTicket('scope');
  const prevSeq = _thumbRenderSeq.get(frameId) ?? 0;
  if (_thumbRenderSeq.size > 256) {
    _thumbRenderSeq.clear();
  }
  const nextSeq = prevSeq + 1;
  _thumbRenderSeq.set(frameId, nextSeq);

  void (async () => {
    try {
      const curState = useStudioStore.getState();
      const curProj = curState.projects.find((p) => p.id === projectId);
      if (!curProj) return;
      const norm = normalizeProject(curProj);
      const targetSc =
        (norm.scenes ?? []).find((sc) => (sceneId ? sc.id === sceneId : sc.id === norm.activeSceneId)) ??
        norm.scenes?.[0];
      const curFrame = targetSc?.frames.find((f) => f.id === frameId);
      if (!curFrame) return;

      const { renderFrameComposite } = await import('../engine/frameComposite');
      if (!ticket.isCurrentScope() || _thumbRenderSeq.get(frameId) !== nextSeq) return;

      const tw = 512;
      const th = Math.max(180, Math.round((curProj.height / curProj.width) * tw));
      const tc = await renderFrameComposite(curProj, curFrame, {
        width: tw,
        height: th,
        hideRoughBlue,
      });
      if (!ticket.isCurrentScope() || _thumbRenderSeq.get(frameId) !== nextSeq) {
        tc.width = 0;
        tc.height = 0;
        return;
      }

      const tb = await canvasToWebpOrJpegBlob(tc, 0.86).catch(() => null);
      tc.width = 0;
      tc.height = 0;
      if (!tb || !ticket.isCurrentScope() || _thumbRenderSeq.get(frameId) !== nextSeq) return;

      const newThumbKey = await saveBlobForExactScope(
        ticket.activeScope,
        tb,
        curFrame.thumbKey ?? undefined
      );
      if (!ticket.isCurrentScope() || _thumbRenderSeq.get(frameId) !== nextSeq) return;

      let changed = false;
      const updated = useStudioStore.getState().projects.map((proj) => {
        if (proj.id !== projectId) return proj;
        const latestNorm = normalizeProject(proj);
        const scenes = (latestNorm.scenes ?? []).map((sc) => {
          if (sceneId && sc.id !== sceneId) return sc;
          return {
            ...sc,
            frames: sc.frames.map((f) => {
              if (f.id !== frameId) return f;
              changed = true;
              return { ...f, thumbKey: newThumbKey };
            }),
          };
        });
        const active = scenes.find((s) => s.id === latestNorm.activeSceneId) ?? scenes[0];
        return { ...latestNorm, scenes, frames: active.frames };
      });

      if (changed && ticket.isCurrentScope()) {
        schedulePersist(updated);
        useStudioStore.setState({ projects: updated });
      }
    } catch {
      // Fault-isolated: thumbnail refresh errors never crash UI or produce UnhandledRejection
    } finally {
      if (_thumbRenderSeq.get(frameId) === nextSeq) {
        _thumbRenderSeq.delete(frameId);
      }
    }
  })();
}

/**
 * Merges incoming sibling-tab project updates while strictly protecting any `(projectId, frameId)`
 * currently being drawn on in this tab (`VETO-S1-07`).
 */
function mergeIncomingTabProjectsSafely(
  currentProjects: StudioProject[],
  incomingProjects: StudioProject[],
  activity: CanvasActivityState
): StudioProject[] {
  const normalizedIncoming = incomingProjects.map(normalizeProject);
  if (!activity.busy || !activity.projectId) {
    return normalizedIncoming;
  }

  const busyLocalProj = currentProjects.find((p) => p.id === activity.projectId);
  if (!busyLocalProj) {
    return normalizedIncoming;
  }

  const localNorm = normalizeProject(busyLocalProj);
  const busyFrameId = activity.frameId;
  const incomingHasBusyProj = normalizedIncoming.some((p) => p.id === localNorm.id);
  if (!incomingHasBusyProj) {
    return [localNorm, ...normalizedIncoming];
  }

  return normalizedIncoming.map((incProj) => {
    if (incProj.id !== localNorm.id) return incProj;
    if (!busyFrameId) return localNorm;

    const localScenesById = new Map((localNorm.scenes ?? []).map((s) => [s.id, s]));
    const mergedScenes = (incProj.scenes ?? []).map((incSc) => {
      const locSc = localScenesById.get(incSc.id);
      if (!locSc) return incSc;
      const localBusyFrame = locSc.frames.find((f) => f.id === busyFrameId);
      if (!localBusyFrame) return incSc;
      const hasFrame = incSc.frames.some((f) => f.id === busyFrameId);
      const nextFrames = hasFrame
        ? incSc.frames.map((f) => (f.id === busyFrameId ? localBusyFrame : f))
        : [...incSc.frames, localBusyFrame];
      return { ...incSc, frames: nextFrames };
    });

    const activeSc =
      mergedScenes.find((s) => s.id === localNorm.activeSceneId) ??
      mergedScenes[0] ??
      incProj.scenes?.[0];
    return {
      ...incProj,
      activeSceneId: activeSc?.id ?? incProj.activeSceneId,
      scenes: mergedScenes,
      frames: activeSc ? activeSc.frames : incProj.frames,
    };
  });
}

export interface StudioState {
  ready: boolean;
  projects: StudioProject[];
  activeProjectId: string | null;
  activeFrameIndex: number;
  activeLayerId: string | null;
  mode: StudioMode;
  exportOpen: boolean;
  filmExportOpen: boolean;
  puppetExportOpen: boolean;
  exportPrewarming: boolean;
  pendingSamplePaper: boolean;

  // Living Studio Guide & 10s Overview Show
  activeTourMode: StudioMode | null;
  overviewShowOpen: boolean;
  completedTours: StudioMode[];
  guideSeen: boolean;

  // Legal/Privacy Center, Storage Health & Adaptive Device Performance Tier
  legalOpen: boolean;
  legalTab: 'privacy' | 'terms' | 'storage' | 'perf';
  performancePref: PerformancePref;
  storageHealth: StorageHealthSnapshot;
  storageBannerDismissed: boolean;
  dismissStorageBanner: () => void;
  retryStoragePersistNow: () => Promise<boolean>;

  // Optional Cloud Account, Honest Sync State, Safe Sign-Out Guard & OAuth Branch-C Prompt
  cloudUser: CloudUser | null;
  googleAuthEnabled: boolean;
  cloudApiAvailable: boolean;
  cloudSyncStatus: CloudSyncStatus;
  cloudSyncErrorKey: TranslationKey | null;
  cloudSyncErrorMessage: string | null;
  cloudLastSyncedAt: number | null;
  cloudBlobBytes: number;
  accountModalOpen: boolean;
  guestImportableCount: number;
  signOutGuardOpen: boolean;
  oauthLinkPrompt: GoogleOAuthLinkPromptState | null;

  theme: StudioTheme;
  locale: StudioLocale;
  soundEnabled: boolean;
  lightboxDim: number;
  zenMode: boolean;
  rightRailTab: 'layers' | 'table' | 'camera';
  autoSwitchedLayer: { fromId: string; toId: string } | null;

  brush: BrushSettings;
  onion: OnionSkinConfig;
  guides: FieldGuideConfig;

  isPlaying: boolean;
  playbackFrameIndex: number | null;
  loopPlayback: boolean;
  loopRange: { start: number; end: number } | null;
  toast: ToastNotice | null;

  // Lifecycle
  bootstrap: () => Promise<void>;
  notify: (message: string, tone?: 'ok' | 'error' | 'info') => void;
  clearToast: () => void;

  // UI & Theme
  setTheme: (theme: StudioTheme) => void;
  setLocale: (locale: StudioLocale) => void;
  toggleSound: () => void;
  setLightboxDim: (val: number) => void;
  toggleZenMode: () => void;
  setZenMode: (zen: boolean) => void;
  setRightRailTab: (tab: 'layers' | 'table' | 'camera') => void;
  setMode: (mode: StudioMode) => void;
  setExportOpen: (open: boolean) => void;
  setFilmExportOpen: (open: boolean) => void;
  setPuppetExportOpen: (open: boolean) => void;
  clearPendingSamplePaper: () => void;

  // Living Studio Guide Actions
  startTour: (targetMode?: StudioMode) => Promise<void>;
  stopTour: () => void;
  completeTour: (mode: StudioMode) => void;
  resetTourProgress: () => void;
  setOverviewShowOpen: (open: boolean) => void;
  markGuideSeen: () => void;

  // Legal & Device Performance Actions
  openLegal: (tab?: 'privacy' | 'terms' | 'storage' | 'perf') => void;
  closeLegal: () => void;
  setPerformancePref: (pref: PerformancePref) => void;

  // Cloud Account & Isolated Vault Actions
  openAccountModal: () => void;
  closeAccountModal: () => void;
  closeSignOutGuard: () => void;
  hasUnsyncedCloudChanges: () => boolean;
  requestSafeSignOut: () => Promise<'signed-out' | 'guard-opened'>;
  downloadEmergencyBackupZip: () => Promise<boolean>;
  dismissOAuthLinkPrompt: () => void;
  submitOAuthLinkExistingPassword: (password: string) => Promise<void>;
  submitOAuthClaimCleanVault: () => Promise<void>;
  completeCloudSignIn: (user: CloudUser, googleEnabled?: boolean) => Promise<void>;
  syncCloudNow: (silent?: boolean) => Promise<void>;
  importGuestProjectsToAccount: () => Promise<number>;
  signOutAccount: (opts?: SignOutAccountOptions) => Promise<void>;
  permanentlyDeleteAccount: () => Promise<void>;

  // Brush / Onion / Guides
  updateBrush: (patch: Partial<BrushSettings>) => void;
  updateOnion: (patch: Partial<OnionSkinConfig>) => void;
  updateGuides: (patch: Partial<FieldGuideConfig>) => void;

  // Playback
  setPlaying: (playing: boolean) => void;
  setPlaybackFrameIndex: (index: number | null) => void;
  toggleLoop: () => void;
  setLoopRange: (range: { start: number; end: number } | null) => void;

  // Projects & Multi-Scene
  createProject: (name: string, aspect: AspectPreset, fps: 8 | 12 | 15 | 24) => StudioProject;
  openOrCreateBlankProject: (
    name: string,
    aspect: AspectPreset,
    fps: 8 | 12 | 15 | 24
  ) => StudioProject;
  openProject: (id: string, targetMode?: StudioMode) => void;
  importProject: (project: StudioProject) => void;
  deleteProject: (id: string) => Promise<void>;
  renameProject: (id: string, name: string) => void;
  updateProjectSettings: (
    patch: Partial<
      Pick<StudioProject, 'fps' | 'paperColor' | 'paperStyle' | 'paperGrain' | 'palette'>
    >
  ) => void;

  // 1-Click Starter Experiences
  openSamplePaperDemo: () => void;
  openSampleMeshPuppetDemo: () => Promise<void>;
  openBounceExerciseTemplate: () => Promise<void>;
  openFilmDirectorDemo: () => Promise<void>;
  commitDeskSketchToProject: (
    sketchCanvas: HTMLCanvasElement,
    frameIndex: number
  ) => Promise<void>;
  commitDeskSketchToStudio: (
    sketchCanvas: HTMLCanvasElement,
    destination: 'draw' | 'paper' | 'puppet' | 'film',
    title?: string
  ) => Promise<void>;
  updateFilmGraph: (filmGraph: FilmProjectGraph) => void;

  // Multi-Scene Sequencer
  addScene: (name?: string) => void;
  selectScene: (sceneId: string) => void;
  deleteScene: (sceneId: string) => void;
  renameScene: (sceneId: string, name: string) => void;

  // Fixed Background, 2D Cinematic Camera & Atmosphere
  setSceneBackground: (blobKey: string | null) => void;
  setBackgroundParallax: (val: number) => void;
  upsertCameraKeyframe: (kf: CameraKeyframe) => void;
  clearCameraKeyframes: () => void;
  setFrameCameraShake: (frameIndex: number, strength: number) => void;
  setSceneAtmosphere: (atmosphere: SceneAtmosphereId) => void;

  // Frames & Layers
  selectFrame: (index: number) => void;
  selectLayer: (layerId: string) => void;
  addFrameAfterCurrent: (copyCurrent?: boolean) => Promise<void>;
  addImportedPaperFrames: (
    blobs: {
      blob: Blob;
      thumbBlob: Blob;
      transparentBg: boolean;
      paperOriginalBlob?: Blob | null;
    }[]
  ) => Promise<void>;
  lastDeletedFrame: DeletedFrameEntry | null;
  deleteFrame: (
    index: number,
    opts?: { cleanFrameSnapshot?: CelFrame }
  ) => Promise<void> | void;
  undoDeleteFrame: () => void;
  setFrameHold: (index: number, hold: number) => void;
  updateFrameNote: (index: number, note: string) => void;
  moveFrame: (fromIndex: number, toIndex: number) => void;
  updateLayerBlobAndThumb: (
    frameId: string,
    layerId: string,
    layerBlobKey: string,
    thumbKey: string,
    targetProjectId?: string,
    targetSceneId?: string
  ) => void;
  addLayerToCurrentFrame: (name: string, role: LayerRole) => void;
  updateLayerInCurrentFrame: (layerId: string, patch: Partial<CelLayer>) => void;
  moveLayerInCurrentFrame: (layerId: string, direction: 'up' | 'down') => void;
  deleteLayerInCurrentFrame: (layerId: string) => void;

  // Rigs (Both 2D Mesh Warp & Classic Cutout FK) / Audio / References
  upsertRig: (rig: PuppetRig) => void;
  deleteRig: (rigId: string) => void;
  upsertMeshRig: (rig: MeshWarpRig) => void;
  deleteMeshRig: (rigId: string) => void;
  upsertCharacter3dModel: (model: Character3DModelRef) => void;
  bakeCanvasesToFrames: (canvases: HTMLCanvasElement[], replace: boolean) => Promise<void>;
  bakeRenderedShotToFrames: (
    count: number,
    renderFrame: (ctx: CanvasRenderingContext2D, frameIndex: number, w: number, h: number) => void,
    options?: {
      replace?: boolean;
      notePrefix?: string;
      layerName?: string;
      topLayerName?: string;
      onProgress?: (done: number, total: number) => void;
      signal?: AbortSignal;
    }
  ) => Promise<number>;
  setAudioTrack: (audio: AudioTrackData | null) => void;
  updateAudioTrack: (patch: Partial<AudioTrackData>) => void;
  addReference: (item: ReferenceItem) => void;
  deleteReference: (id: string) => void;
  /** Shared V4 360° 2.5D multi-view character rig carried across Desk, Puppet & Film studios */
  activeMasterRig: CharacterMasterRig | null;
  setActiveMasterRig: (rig: CharacterMasterRig | null) => void;
  ensureStarterProjectHydrated: () => Promise<void>;
}

const initialPrefs = loadUiPrefs();
const initialTour = loadTourProgress();
soundEngine.setEnabled(initialPrefs.soundEnabled);
if (typeof document !== 'undefined') {
  document.documentElement.setAttribute('data-theme', initialPrefs.theme);
  applyDocumentLocale(initialPrefs.locale);
}

let starterHydrationPromise: Promise<void> | null = null;
let _suppressNextAuthBroadcast = false;

export const useStudioStore = create<StudioState>((set, get) => {
  const syncOrMaybeOpenSampleForMode = (
    targetMode: StudioMode,
    project: StudioProject | undefined
  ): void => {
    if (!project) return;
    const hasActiveMaster = Boolean(get().activeMasterRig) || Boolean(project.masterRig);
    if (targetMode === 'puppet') {
      const hasUserMeshRig = (project.meshRigs ?? []).some((r) => !isSampleHeroMeshRig(r));
      const hasAnyRig = (project.meshRigs?.length ?? 0) > 0 || (project.rigs?.length ?? 0) > 0;
      if (!hasUserMeshRig && project.filmGraph?.actor?.sourceBlobKey) {
        void seedMeshRigFromFilmActor(project.id);
      } else if (!hasAnyRig && !hasAnyUserCharacterForProject(project) && !hasActiveMaster) {
        void get().openSampleMeshPuppetDemo();
      }
    } else if (targetMode === 'film') {
      const preferredRig = pickPreferredMeshRig(project.meshRigs);
      if (!project.filmGraph) {
        if (preferredRig?.sourceBlobKey) {
          void seedFilmGraphFromMeshRig(project.id, preferredRig);
        } else if (!hasAnyUserCharacterForProject(project) && !hasActiveMaster) {
          void get().openFilmDirectorDemo();
        }
      } else if (
        !project.filmGraph.actor?.sourceBlobKey &&
        preferredRig?.sourceBlobKey &&
        !isSampleHeroMeshRig(preferredRig)
      ) {
        void seedFilmGraphFromMeshRig(project.id, preferredRig, project.filmGraph);
      }
    }
  };

  return {
  ready: false,
  projects: [],
  activeProjectId: null,
  activeFrameIndex: 0,
  activeLayerId: null,
  mode: 'desk',
  exportOpen: false,
  filmExportOpen: false,
  puppetExportOpen: false,
  exportPrewarming: false,
  pendingSamplePaper: false,

  activeTourMode: null,
  overviewShowOpen: false,
  completedTours: initialTour.completed,
  guideSeen: initialTour.guideSeen,

  legalOpen: false,
  legalTab: 'privacy',
  performancePref: loadPerformancePref(),
  storageHealth: getStorageHealth(),
  storageBannerDismissed: false,
  dismissStorageBanner: () => set({ storageBannerDismissed: true }),
  retryStoragePersistNow: async () => {
    try {
      await flushActiveCanvasNow();
      const scope = getActiveStorageScope();
      const drained = await drainRamMirrorToIdb(scope);
      if (drained) {
        await saveAllProjectsForScope(scope, get().projects);
        set({ storageHealth: getStorageHealth(scope), storageBannerDismissed: false });
        get().notify(translate(get().locale, 'storageRecoveredToast'), 'ok');
        return true;
      }
      set({ storageHealth: getStorageHealth(scope) });
      return false;
    } catch {
      return false;
    }
  },

  cloudUser: null,
  googleAuthEnabled: getRememberedGoogleEnabled(),
  cloudApiAvailable: false,
  cloudSyncStatus: 'guest',
  cloudSyncErrorKey: null,
  cloudSyncErrorMessage: null,
  cloudLastSyncedAt: null,
  cloudBlobBytes: 0,
  accountModalOpen: false,
  guestImportableCount: 0,
  signOutGuardOpen: false,
  oauthLinkPrompt: null,

  activeMasterRig: null,
  setActiveMasterRig: (rig) => set({ activeMasterRig: rig }),

  ensureStarterProjectHydrated: async () => {
    try {
      const pending = get().projects.find((p) => p.starterPendingHydration);
      if (!pending) return;
      if (starterHydrationPromise) return await starterHydrationPromise;
      const ticket = scopeEpochGuard.issueTicket('scope');
      const shellLayerIds = new Set<string>();
      for (const f of pending.frames) {
        for (const l of f.layers) {
          shellLayerIds.add(l.id);
        }
      }
      starterHydrationPromise = (async () => {
        try {
          const hydrated = normalizeProject(await hydrateStarterFlipbookProject(pending));
          if (!ticket.isCurrentScope()) return;

          const mergeIntoPending = (
            projects: StudioProject[]
          ): {
            nextProjects: StudioProject[];
            updated: boolean;
            framesReplaced: boolean;
            mergedProject: StudioProject | null;
          } => {
            let updated = false;
            let framesReplaced = false;
            let mergedProject: StudioProject | null = null;
            const nextProjects = projects.map((p) => {
              if (p.id !== pending.id || !p.starterPendingHydration) return p;
              updated = true;
              for (const f of p.frames) {
                for (const l of f.layers) {
                  shellLayerIds.add(l.id);
                }
              }
              const hasUserFrames = p.frames.some((f) =>
                f.layers.some((l) => Boolean(l.blobKey))
              );
              if (hasUserFrames) {
                mergedProject = {
                  ...p,
                  starterPendingHydration: false,
                };
                return mergedProject;
              }
              framesReplaced = true;
              const hydratedPrimaryScenes = (hydrated.scenes ?? []).map((sc, idx) =>
                idx === 0
                  ? {
                      ...sc,
                      backgroundBlobKey: p.backgroundBlobKey ?? sc.backgroundBlobKey ?? null,
                      backgroundParallax: p.backgroundParallax ?? sc.backgroundParallax ?? 0.35,
                      cameraKeyframes: p.cameraKeyframes ?? sc.cameraKeyframes ?? [],
                      atmosphere: p.atmosphere ?? sc.atmosphere ?? 'none',
                    }
                  : sc
              );
              const extraScenes = (p.scenes ?? []).slice(1);
              const mergedScenes =
                hydratedPrimaryScenes.length > 0
                  ? [...hydratedPrimaryScenes, ...extraScenes]
                  : p.scenes;
              mergedProject = {
                ...p,
                frames: hydrated.frames,
                scenes: mergedScenes,
                activeSceneId: hydrated.activeSceneId ?? p.activeSceneId,
                starterPendingHydration: false,
                updatedAt: p.isUntouchedStarterDemo === false ? p.updatedAt : hydrated.updatedAt,
              };
              return mergedProject;
            });
            return { nextProjects, updated, framesReplaced, mergedProject };
          };

          const preSave = mergeIntoPending(get().projects);
          if (!preSave.updated) return;
          await saveAllProjectsForScope(ticket.activeScope, preSave.nextProjects, {
            vaultGeneration: ticket.vaultGeneration,
          });
          if (!ticket.isCurrentScope()) return;

          set((s) => {
            const latest = mergeIntoPending(s.projects);
            if (!latest.updated || !latest.mergedProject) return s;
            const isCurrent = s.activeProjectId === pending.id;
            if (!isCurrent) {
              return { projects: latest.nextProjects };
            }
            const curLayerId = s.activeLayerId;
            const shouldUpdateLayer =
              !curLayerId || (latest.framesReplaced && shellLayerIds.has(curLayerId));
            if (!shouldUpdateLayer) {
              return { projects: latest.nextProjects };
            }
            const inkLyr =
              latest.mergedProject.frames[0]?.layers.find((l) => l.role === 'ink') ??
              latest.mergedProject.frames[0]?.layers[0];
            return {
              projects: latest.nextProjects,
              activeLayerId: inkLyr?.id ?? null,
            };
          });
        } catch {
          // Non-fatal: synchronous starter shell remains usable even if canvas/IDB hydration fails
        } finally {
          starterHydrationPromise = null;
        }
      })();
      await starterHydrationPromise;
    } catch {
      // Never reject public store action (`ORG-VETO-03`)
    }
  },

  theme: initialPrefs.theme,
  locale: initialPrefs.locale,
  soundEnabled: initialPrefs.soundEnabled,
  lightboxDim: initialPrefs.lightboxDim,
  zenMode: false,
  rightRailTab: 'layers',
  autoSwitchedLayer: null,

  brush: {
    tool: 'gpen',
    shapeKind: 'line',
    color: '#1C1917',
    size: 5,
    opacity: 1,
    stabilizer: 0.42,
    pressureEnabled: true,
    palmRejection: false,
    symmetryX: false,
    bucketReferenceInk: true,
    bucketGapClose: 2,
  },
  onion: {
    enabled: true,
    prevCount: 2,
    nextCount: 1,
    opacity: 0.34,
    colored: true,
  },
  guides: {
    enabled: false,
    thirds: true,
    safeFrame: true,
    centerCross: true,
    underlay: 'none',
    underlayOpacity: 0.34,
    vp1: { x: 0.5, y: 0.44 },
    vp2: { x: 0.86, y: 0.44 },
  },

  isPlaying: false,
  playbackFrameIndex: null,
  loopPlayback: true,
  loopRange: null,
  lastDeletedFrame: null,
  toast: null,

  bootstrap: async () => {
    try {
      const myBootRunId = ++_activeBootRunId;
      scopeEpochGuard.advanceAuthScope('guest');
      const bootTicket = scopeEpochGuard.issueTicket('nav');
      let expectedNavEpoch = bootTicket.navEpoch;
      void requestPersistentStorage().catch(() => false);
      setActiveStorageScope('guest');

      let initialMode: StudioMode = 'desk';
      let authStatusParam: string | null = null;
      let authErrorParam: string | null = null;
      const initialHref = typeof window !== 'undefined' ? window.location.href : '';
      const hasSharedLinkOnBoot =
        typeof window !== 'undefined' &&
        (window.location.search.includes('s=') ||
          window.location.hash.startsWith('#inktrope-snap=') ||
          window.location.hash.startsWith('#share='));

      if (typeof window !== 'undefined' && window.location.search) {
        try {
          const sp = new URLSearchParams(window.location.search);
          authStatusParam = sp.get('auth');
          authErrorParam = sp.get('auth_error');
          const modeParam = sp.get('mode');
          if (
            modeParam === 'draw' ||
            modeParam === 'paper' ||
            modeParam === 'puppet' ||
            modeParam === 'film'
          ) {
            initialMode = modeParam;
          }
          if (authStatusParam || authErrorParam || modeParam) {
            sp.delete('auth');
            sp.delete('auth_error');
            sp.delete('mode');
            const clean = sp.toString();
            const nextUrl = `${window.location.pathname}${clean ? `?${clean}` : ''}${window.location.hash}`;
            window.history.replaceState({}, '', nextUrl);
          }
        } catch {
          // ignore URL parse error
        }
      }

      let projects: StudioProject[] = [];
      try {
        projects = (await loadAllProjectsForScope('guest')).map(normalizeProject);
      } catch {
        projects = [];
      }

      let createdShell = false;
      if (projects.length === 0) {
        const starter = normalizeProject(createStarterFlipbookShellProject());
        projects = [starter];
        createdShell = true;
      } else {
        void sweepUnreferencedBlobs(projects, {
          scope: 'guest',
          extraProtectedKeys: collectProtectedUndoBlobKeys(get().lastDeletedFrame),
        }).catch(() => {});
      }

      _lastSyncedTabDigest = computeProjectsDigest(projects);
      const first = projects[0];
      const inkLayer =
        first?.frames[0]?.layers.find((l) => l.role === 'ink') ?? first?.frames[0]?.layers[0];
      timelapseRecorder.setProject(first?.id ?? null);

      const bootStillCurrent = bootTicket.isCurrentNav();
      const healthSnap = getStorageHealth('guest');

      set({
        ready: true,
        ...(bootStillCurrent ? { mode: initialMode } : {}),
        projects,
        activeProjectId: first?.id ?? null,
        activeFrameIndex: 0,
        activeLayerId: inkLayer?.id ?? null,
        storageHealth: healthSnap,
      });

      if (healthSnap.quarantinedCount > 0) {
        get().notify(
          translateFmt(get().locale, 'storageQuarantineNotice', {
            count: healthSnap.quarantinedCount,
          }),
          'info'
        );
      }

      if (createdShell && initialMode !== 'desk') {
        void get().ensureStarterProjectHydrated();
      }

      if (bootStillCurrent && (initialMode === 'puppet' || initialMode === 'film')) {
        syncOrMaybeOpenSampleForMode(initialMode, first);
      }

      const bootAuthTicket = scopeEpochGuard.issueTicket('scope');

      // Google OAuth Branch-C Link Prompt (`/?auth=link_prompt`)
      if (authStatusParam === 'link_prompt') {
        void fetchGoogleOAuthLinkStatus()
          .then((promptState) => {
            if (myBootRunId !== _activeBootRunId || !bootAuthTicket.isCurrentScope()) return;
            if (promptState.pending) {
              set({
                oauthLinkPrompt: promptState,
                accountModalOpen: true,
              });
            }
          })
          .catch(() => {});
      }

      // Non-blocking first-party cloud session check (respecting Session Seal, `/?auth=ok` & `/?auth=link_prompt`)
      const authSettlementPromise = fetchAuthMe({
        isOAuthCallback: authStatusParam === 'ok',
        preserveOAuthLinkChallenge: authStatusParam === 'link_prompt',
      })
        .then(async (res) => {
          if (myBootRunId !== _activeBootRunId || !bootAuthTicket.isCurrentScope()) return;
          set({
            googleAuthEnabled: res.googleEnabled,
            cloudApiAvailable: res.apiAvailable,
          });
          if (authErrorParam) {
            const loc = get().locale;
            const msgMap: Record<string, string> = {
              google_not_configured: translate(loc, 'storeGooglePendingErr'),
              google_cancelled: translate(loc, 'storeGoogleCancelledErr'),
              google_state_invalid: translate(loc, 'storeGoogleExpiredErr'),
            };
            get().notify(
              msgMap[authErrorParam] || translate(loc, 'storeGoogleFailedErr'),
              'error'
            );
          }
          if (res.user) {
            const authEpochBefore = scopeEpochGuard.getSnapshot().authEpoch;
            await get().completeCloudSignIn(res.user, res.googleEnabled);
            if (myBootRunId !== _activeBootRunId) return;
            const authAdvances = scopeEpochGuard.getSnapshot().authEpoch - authEpochBefore;
            if (authAdvances > 0) {
              expectedNavEpoch += authAdvances;
            }
            if (authStatusParam === 'ok') {
              get().notify(
                translateFmt(get().locale, 'storeGoogleSignedInToast', {
                  email: res.user.email,
                }),
                'ok'
              );
            }
          }
        })
        .catch(() => {});

      // VETO-S1-03: Sequence `?s=` / `#inktrope-snap=` AFTER bounded (`<=2500ms`) auth settlement
      // so shared blobs write into the settled scope and never clobber user interaction!
      if (hasSharedLinkOnBoot) {
        const postSettlementNavEpoch = () => scopeEpochGuard.getSnapshot().navEpoch;
        void (async () => {
          if (myBootRunId !== _activeBootRunId) return;
          let settleTimer: ReturnType<typeof setTimeout> | null = null;
          try {
            await Promise.race([
              authSettlementPromise,
              new Promise<void>((resolve) => {
                settleTimer = setTimeout(resolve, 2_500);
              }),
            ]);
          } finally {
            if (settleTimer !== null) clearTimeout(settleTimer);
          }

          if (myBootRunId !== _activeBootRunId) return;

          try {
            const { getBootSharedSnapshotOnce } = await import('../engine/portableVaultArchive');
            const shared = await getBootSharedSnapshotOnce(initialHref);
            if (myBootRunId !== _activeBootRunId) return;
            if (shared?.kind === 'project') {
              const userInteracted =
                postSettlementNavEpoch() !== expectedNavEpoch ||
                isCanvasDirtyOrDrawing().busy;

              if (!userInteracted) {
                get().importProject(shared.project);
                get().notify(translate(get().locale, 'shareProjectLoadedToast'), 'ok');
              } else {
                // Insert into drawer without hijacking active canvas or mode!
                const normShared = normalizeProject(shared.project);
                const mergedList = [
                  normShared,
                  ...get().projects.filter((p) => p.id !== normShared.id),
                ];
                schedulePersist(mergedList);
                set({ projects: mergedList });
                get().notify(translate(get().locale, 'cloudBootSharedBackgroundToast'), 'info');
              }

              try {
                const u = new URL(window.location.href);
                u.searchParams.delete('s');
                if (
                  u.hash.startsWith('#inktrope-snap=') ||
                  u.hash.startsWith('#share=')
                ) {
                  u.hash = '';
                }
                window.history.replaceState({}, '', `${u.pathname}${u.search}${u.hash}`);
              } catch {
                // ignore URL cleanup error
              }
            }
          } catch {
            get().notify(translate(get().locale, 'shareErrInvalidLink'), 'error');
          }
        })();
      }
    } catch {
      // Ultimate lock-up safeguard (`/?mode=draw` & corrupt IDB / SecurityError): ALWAYS reach `ready: true`!
      const fallbackStarter = normalizeProject(createStarterFlipbookShellProject());
      const inkLayer =
        fallbackStarter.frames[0]?.layers.find((l) => l.role === 'ink') ??
        fallbackStarter.frames[0]?.layers[0] ??
        null;
      set({
        ready: true,
        projects: [fallbackStarter],
        activeProjectId: fallbackStarter.id,
        activeFrameIndex: 0,
        activeLayerId: inkLayer?.id ?? null,
        storageHealth: getStorageHealth('guest'),
      });
    }
  },

  openAccountModal: () => set({ accountModalOpen: true }),
  closeAccountModal: () => set({ accountModalOpen: false, signOutGuardOpen: false }),
  closeSignOutGuard: () => set({ signOutGuardOpen: false }),

  hasUnsyncedCloudChanges: () => {
    const st = get();
    const user = st.cloudUser;
    if (!user) return false;

    if (
      persistTimer !== null ||
      cloudSyncTimer !== null ||
      inFlightCanvasFlush !== null ||
      isCanvasDirtyOrDrawing().busy
    ) {
      return true;
    }

    const health = getStorageHealth(user.id);
    if (health.mode === 'memory-fallback' || Boolean(health.unsavedRamMirrorActive)) {
      return true;
    }

    if (
      st.cloudSyncStatus === 'offline' ||
      st.cloudSyncStatus === 'offline-pending' ||
      st.cloudSyncStatus === 'auth-expired' ||
      st.cloudSyncStatus === 'quota-exceeded' ||
      st.cloudSyncStatus === 'error'
    ) {
      const nonStarter = st.projects.filter((p) => !isStarterDemoProject(p));
      if (nonStarter.length > 0) return true;
    }

    for (const proj of st.projects) {
      if (isStarterDemoProject(proj)) continue;
      if (isProjectDirtyLocally(user.id, proj.id)) return true;
      if (!isProjectSyncedInCloudMemo(user.id, proj.id, proj.updatedAt)) return true;
      const refs = collectAllReferencedBlobKeys([proj]);
      for (const k of refs) {
        if (isBlobDirtyForScope(user.id, k)) return true;
      }
    }

    return false;
  },

  requestSafeSignOut: async () => {
    const user = get().cloudUser;
    if (!user) return 'signed-out';
    await get().signOutAccount({ checkUnsynced: true });
    return get().cloudUser ? 'guard-opened' : 'signed-out';
  },

  downloadEmergencyBackupZip: async () => {
    try {
      await flushActiveCanvasNow();
      await flushScheduledPersistNow();
      const st = get();
      const scope = getActiveStorageScope();
      if (st.projects.length === 0 && st.storageHealth.quarantinedCount === 0) {
        return false;
      }
      const { exportEmergencyStudioBackupZip } = await import('../engine/portableVaultArchive');
      await exportEmergencyStudioBackupZip({
        scope,
        projects: st.projects,
      });
      return true;
    } catch {
      return false;
    }
  },

  dismissOAuthLinkPrompt: () => {
    const hadPrompt = get().oauthLinkPrompt !== null;
    set({ oauthLinkPrompt: null });
    if (hadPrompt && !get().cloudUser) {
      void dismissGoogleOAuthLinkChallenge();
    }
  },

  submitOAuthLinkExistingPassword: async (password) => {
    const res = await confirmGoogleOAuthLinkExisting(password);
    set({ oauthLinkPrompt: null });
    await get().completeCloudSignIn(res.user, res.googleEnabled);
  },

  submitOAuthClaimCleanVault: async () => {
    const res = await claimCleanGoogleOAuthAccount();
    set({ oauthLinkPrompt: null });
    await get().completeCloudSignIn(res.user, res.googleEnabled);
  },

  completeCloudSignIn: async (user, googleEnabled) => {
    try {
      const prevScope = getActiveStorageScope();
      await flushActiveCanvasNow();
      await flushPendingPersistBeforeTransition();
      cancelPendingPersistenceTimers();

      // Count non-starter guest projects currently on this device BEFORE switching scope (`UZMAN-2` 16-frame fix!)
      const guestProjects = (await loadGuestProjectsOnly()).map(normalizeProject);
      const importableGuest = guestProjects.filter((p) => !isStarterDemoProject(p));

      if (prevScope !== user.id) {
        await scopeEpochGuard.runSessionPurgeHooks(prevScope, user.id);
      }

      // Seal scope & advance auth epoch so any in-flight guest tasks abort cleanly
      scopeEpochGuard.advanceAuthScope(user.id);
      const signInTicket = scopeEpochGuard.issueTicket('scope');
      setActiveStorageScope(user.id);

      let scopedLocal = (await loadAllProjectsForScope(user.id)).map(normalizeProject);

      set((s) => ({
        cloudUser: user,
        googleAuthEnabled: googleEnabled ?? s.googleAuthEnabled,
        cloudApiAvailable: true,
        cloudSyncStatus: 'syncing',
        cloudSyncErrorKey: null,
        cloudSyncErrorMessage: null,
        signOutGuardOpen: false,
        oauthLinkPrompt: null,
        guestImportableCount: importableGuest.length,
        storageHealth: getStorageHealth(user.id),
      }));

      if (!_suppressNextAuthBroadcast && prevScope !== user.id) {
        publishTabSyncMessage({
          type: 'AUTH_SCOPE_CHANGED',
          prevScope,
          nextScope: user.id,
          userId: user.id,
          reason: prevScope === 'guest' ? 'login' : 'session_switched',
        });
      }

      const syncRes = await syncUserVault(user.id, scopedLocal, {
        signal: signInTicket.signal,
        locale: get().locale,
      });

      if (!signInTicket.isCurrentScope()) return;

      let finalProjects = syncRes.mergedProjects.map(normalizeProject);
      if (finalProjects.length === 0) {
        const starter = normalizeProject(createStarterFlipbookShellProject());
        finalProjects = [starter];
      }

      await saveAllProjectsForScope(user.id, finalProjects, {
        vaultGeneration: signInTicket.vaultGeneration,
      });
      if (!signInTicket.isCurrentScope()) return;

      _lastSyncedTabDigest = computeProjectsDigest(finalProjects);
      const first = finalProjects[0];
      const inkLayer =
        first?.frames[0]?.layers.find((l) => l.role === 'ink') ??
        first?.frames[0]?.layers[0] ??
        null;
      timelapseRecorder.setProject(first?.id ?? null);

      const errKey = syncRes.ok ? null : syncRes.errorKey ?? 'cloudErrServerGeneric';
      const errMsg = errKey ? translate(get().locale, errKey) : null;

      set({
        projects: finalProjects,
        activeProjectId: first?.id ?? null,
        activeFrameIndex: 0,
        activeLayerId: inkLayer?.id ?? null,
        cloudSyncStatus: syncRes.status,
        cloudSyncErrorKey: errKey,
        cloudSyncErrorMessage: errMsg,
        cloudLastSyncedAt: syncRes.ok ? Date.now() : get().cloudLastSyncedAt,
        cloudBlobBytes: syncRes.totalBlobBytes,
        storageHealth: getStorageHealth(user.id),
        isPlaying: false,
        playbackFrameIndex: null,
      });

      if (first?.starterPendingHydration && get().mode !== 'desk') {
        void get().ensureStarterProjectHydrated();
      }
      if (syncRes.forkedOfflineCopies > 0) {
        get().notify(translate(get().locale, 'cloudStatusConflictRecovered'), 'info');
      }
    } catch {
      const curUser = get().cloudUser;
      if (curUser && curUser.id === user.id) {
        const loc = get().locale;
        set({
          cloudSyncStatus: 'offline-pending',
          cloudSyncErrorKey: 'cloudErrNetworkOffline',
          cloudSyncErrorMessage: translate(loc, 'cloudErrNetworkOffline'),
        });
      }
    }
  },

  syncCloudNow: async (silent = false) => {
    const user = get().cloudUser;
    if (!user) return;
    const ticket = scopeEpochGuard.issueTicket('scope');
    if (ticket.activeScope !== user.id) return;

    const flightKey = `${user.id}:${ticket.authEpoch}`;
    if (_inFlightCloudSync && _inFlightCloudSync.key === flightKey) {
      if (!silent) _inFlightCloudSync.notifyRequested = true;
      await _inFlightCloudSync.promise;
      return;
    }

    const flightState = {
      key: flightKey,
      notifyRequested: !silent,
      promise: Promise.resolve(),
    };

    const runSync = (async () => {
      try {
        await flushActiveCanvasNow();
        await flushPendingPersistBeforeTransition();
        if (!ticket.isCurrentScope() || get().cloudUser?.id !== user.id) return;

        set({
          cloudSyncStatus: 'syncing',
          cloudSyncErrorKey: null,
          cloudSyncErrorMessage: null,
        });

        const preSyncProjects = get().projects;
        const preById = new Map(preSyncProjects.map((p) => [p.id, p]));
        const preDigestById = new Map(
          preSyncProjects.map((p) => [p.id, computeProjectsDigest([p])])
        );

        const syncRes = await syncUserVault(user.id, preSyncProjects, {
          signal: ticket.signal,
          locale: get().locale,
        });

        if (!ticket.isCurrentScope() || get().cloudUser?.id !== user.id) return;

        const liveProjects = get().projects;
        const liveById = new Map(liveProjects.map((p) => [p.id, p]));
        const mergedNormalized = syncRes.mergedProjects.map(normalizeProject);
        const mergedIds = new Set<string>();
        const mergedFinal: StudioProject[] = [];
        let midSyncLocalMutation = false;

        for (const mp of mergedNormalized) {
          if (preById.has(mp.id) && !liveById.has(mp.id)) {
            // Deleted locally while network sync was in flight -> do not resurrect
            midSyncLocalMutation = true;
            continue;
          }
          const live = liveById.get(mp.id);
          const pre = preById.get(mp.id);
          const liveChangedDuringSync = Boolean(
            live &&
              pre &&
              live !== pre &&
              (live.updatedAt !== pre.updatedAt ||
                computeProjectsDigest([live]) !== preDigestById.get(mp.id))
          );
          if (liveChangedDuringSync && live) {
            markProjectDirtyInTab(live.id, user.id);
            midSyncLocalMutation = true;
            mergedIds.add(live.id);
            mergedFinal.push(normalizeProject(live));
          } else {
            if (!pre && !live && syncRes.forkedOfflineCopies > 0) {
              markProjectDirtyInTab(mp.id, user.id);
            }
            mergedIds.add(mp.id);
            mergedFinal.push(mp);
          }
        }

        const newlyCreatedLive: StudioProject[] = [];
        for (const live of liveProjects) {
          if (!preById.has(live.id) && !mergedIds.has(live.id)) {
            markProjectDirtyInTab(live.id, user.id);
            midSyncLocalMutation = true;
            newlyCreatedLive.push(normalizeProject(live));
          }
        }

        const finalProjects = [...newlyCreatedLive, ...mergedFinal];

        if (syncRes.changedLocally || midSyncLocalMutation) {
          await saveAllProjectsForScope(user.id, finalProjects, {
            vaultGeneration: ticket.vaultGeneration,
          });
          if (!ticket.isCurrentScope() || get().cloudUser?.id !== user.id) return;
          _lastSyncedTabDigest = computeProjectsDigest(finalProjects);
          broadcastProjectsUpdatedIfChanged(user.id, finalProjects);

          const curState = get();
          const curActive = curState.activeProjectId;
          const resolvedActive =
            finalProjects.find((p) => p.id === curActive) ?? finalProjects[0] ?? null;
          const clampedFrameIdx = resolvedActive
            ? Math.max(0, Math.min(resolvedActive.frames.length - 1, curState.activeFrameIndex))
            : 0;
          const activeFrame = resolvedActive?.frames[clampedFrameIdx];
          const layerStillValid = Boolean(
            curState.activeLayerId &&
              activeFrame?.layers.some((l) => l.id === curState.activeLayerId)
          );
          const fallbackLayer =
            activeFrame?.layers.find((l) => l.role === 'ink') ??
            activeFrame?.layers[0] ??
            null;
          set({
            projects: finalProjects,
            activeProjectId: resolvedActive?.id ?? null,
            activeFrameIndex: resolvedActive?.id === curActive ? clampedFrameIdx : 0,
            activeLayerId: layerStillValid ? curState.activeLayerId : fallbackLayer?.id ?? null,
          });
        }

        if (!syncRes.ok) {
          const loc = get().locale;
          const errKey: TranslationKey = syncRes.errorKey ?? 'storeVaultSyncFailedToast';
          const errMsg = translate(loc, errKey);
          set({
            cloudSyncStatus: syncRes.status,
            cloudSyncErrorKey: errKey,
            cloudSyncErrorMessage: errMsg,
            ...(syncRes.totalBlobBytes > 0 ? { cloudBlobBytes: syncRes.totalBlobBytes } : {}),
          });
          if (flightState.notifyRequested) {
            if (syncRes.forkedOfflineCopies > 0 && syncRes.changedLocally) {
              get().notify(translate(loc, 'cloudStatusConflictRecovered'), 'info');
            } else {
              get().notify(errMsg, 'error');
            }
          }
          return;
        }

        if (midSyncLocalMutation) {
          set({
            cloudSyncStatus: 'offline-pending',
            cloudSyncErrorKey: null,
            cloudSyncErrorMessage: null,
            cloudBlobBytes: syncRes.totalBlobBytes,
          });
          scheduleCloudPush(ticket);
        } else {
          set({
            cloudSyncStatus: syncRes.status,
            cloudSyncErrorKey: null,
            cloudSyncErrorMessage: null,
            cloudLastSyncedAt: Date.now(),
            cloudBlobBytes: syncRes.totalBlobBytes,
          });
        }
        if (flightState.notifyRequested) {
          const msgKey: TranslationKey =
            syncRes.forkedOfflineCopies > 0
              ? 'cloudStatusConflictRecovered'
              : 'storeVaultSyncedToast';
          get().notify(translate(get().locale, msgKey), 'ok');
        }
      } catch {
        if (!ticket.isCurrentScope() || get().cloudUser?.id !== user.id) return;
        const loc = get().locale;
        const errMsg = translate(loc, 'cloudErrNetworkOffline');
        set({
          cloudSyncStatus: 'offline-pending',
          cloudSyncErrorKey: 'cloudErrNetworkOffline',
          cloudSyncErrorMessage: errMsg,
        });
        if (flightState.notifyRequested) {
          get().notify(errMsg, 'error');
        }
      } finally {
        if (_inFlightCloudSync === flightState) {
          _inFlightCloudSync = null;
        }
      }
    })();

    flightState.promise = runSync;
    _inFlightCloudSync = flightState;
    await runSync;
  },

  importGuestProjectsToAccount: async () => {
    try {
      const user = get().cloudUser;
      if (!user) return 0;
      const ticket = scopeEpochGuard.issueTicket('scope');
      if (ticket.activeScope !== user.id) return 0;

      const guestProjects = (await loadGuestProjectsOnly()).map(normalizeProject);
      const importable = guestProjects.filter((p) => !isStarterDemoProject(p));
      if (importable.length === 0) {
        set({ guestImportableCount: 0 });
        return 0;
      }

      const existingIds = new Set(get().projects.map((p) => p.id));
      const toAdd: StudioProject[] = [];
      const guestBlobKeys = collectAllReferencedBlobKeys(importable);

      for (const key of guestBlobKeys) {
        const blob = await loadGuestBlob(key);
        if (blob) {
          await saveBlobForExactScope(user.id, blob, key);
        }
      }
      if (!ticket.isCurrentScope()) return 0;

      const nowIso = new Date().toISOString();
      for (const gp of importable) {
        if (existingIds.has(gp.id)) continue;
        toAdd.push({ ...gp, isUntouchedStarterDemo: false, updatedAt: nowIso });
      }

      if (toAdd.length > 0) {
        for (const p of toAdd) markProjectDirtyInTab(p.id, user.id);
        const next = [...toAdd, ...get().projects];
        await saveAllProjectsForScope(user.id, next, {
          vaultGeneration: ticket.vaultGeneration,
        });
        if (!ticket.isCurrentScope()) return 0;
        set({ projects: next, guestImportableCount: 0 });
        broadcastProjectsUpdatedIfChanged(user.id, next);
        await get().syncCloudNow(true);
      } else {
        set({ guestImportableCount: 0 });
      }

      get().notify(
        translateFmt(get().locale, 'storeGuestImportedToast', { count: toAdd.length }),
        'ok'
      );
      return toAdd.length;
    } catch {
      return 0;
    }
  },

  signOutAccount: async (opts) => {
    try {
      ++_activeBootRunId;
      const user = get().cloudUser;
      if (!user) {
        set({ signOutGuardOpen: false });
        return;
      }
      const forceDiscard = opts?.forceDiscard === true;

      if (!forceDiscard) {
        const flushRes = await flushActiveCanvasNow();
        await flushPendingPersistBeforeTransition();
        const tabAck = await requestOtherTabsFlush(250, user.id);

        if (get().cloudUser?.id !== user.id) return;

        const nonStarterProjects = get().projects.filter((p) => !isStarterDemoProject(p));
        const localTombstones = await loadLocalTombstones(user.id);
        const health = getStorageHealth(user.id);
        const hasPotentialUnsyncedWork =
          nonStarterProjects.length > 0 ||
          localTombstones.length > 0 ||
          health.mode === 'memory-fallback' ||
          Boolean(health.unsavedRamMirrorActive) ||
          !flushRes.ok ||
          tabAck.anyHasUnsyncedCanvas;

        if (hasPotentialUnsyncedWork) {
          const pushRes = await pushLocalChangesToCloud(user.id, get().projects);
          if (get().cloudUser?.id !== user.id) return;

          if (!pushRes.ok || !flushRes.ok || tabAck.anyHasUnsyncedCanvas) {
            const loc = get().locale;
            const errKey: TranslationKey =
              !flushRes.ok || tabAck.anyHasUnsyncedCanvas
                ? 'cloudMultiTabDirtyWarning'
                : pushRes.errorKey ?? 'cloudErrServerGeneric';
            const errMsg = translate(loc, errKey);
            set({
              cloudSyncStatus: pushRes.ok ? 'offline-pending' : pushRes.status,
              cloudSyncErrorKey: errKey,
              cloudSyncErrorMessage: errMsg,
              signOutGuardOpen: true,
              accountModalOpen: true,
            });
            get().notify(translate(loc, 'cloudSignOutGuardTitle'), 'error');
            return;
          }
        }
      }

      cancelPendingPersistenceTimers();
      ++_exportReqToken;
      scopeEpochGuard.advanceAuthScope('guest');

      resetCloudSyncMemo(user.id);
      _inExplicitAuthTransition = true;
      try {
        await clearSessionSecretsOnly({ nextScope: 'guest' });
      } finally {
        _inExplicitAuthTransition = false;
      }
      await logoutAccount();
      await clearScopedStorage(user.id);
      setActiveStorageScope('guest');

      let guestProjects = (await loadAllProjectsForScope('guest')).map(normalizeProject);
      if (guestProjects.length === 0) {
        const starter = normalizeProject(createStarterFlipbookShellProject());
        guestProjects = [starter];
      }
      _lastSyncedTabDigest = computeProjectsDigest(guestProjects);

      const first = guestProjects[0];
      const inkLayer =
        first?.frames[0]?.layers.find((l) => l.role === 'ink') ??
        first?.frames[0]?.layers[0] ??
        null;
      timelapseRecorder.setProject(null);
      timelapseRecorder.setProject(first?.id ?? null);
      triggerIdleWebGLTrimFor2DMode('desk');

      set({
        cloudUser: null,
        googleAuthEnabled: getRememberedGoogleEnabled(),
        cloudSyncStatus: 'guest',
        cloudSyncErrorKey: null,
        cloudSyncErrorMessage: null,
        cloudLastSyncedAt: null,
        cloudBlobBytes: 0,
        guestImportableCount: 0,
        signOutGuardOpen: false,
        oauthLinkPrompt: null,
        accountModalOpen: false,
        exportOpen: false,
        filmExportOpen: false,
        puppetExportOpen: false,
        exportPrewarming: false,
        activeTourMode: null,
        activeMasterRig: null,
        lastDeletedFrame: null,
        mode: 'desk',
        projects: guestProjects,
        activeProjectId: first?.id ?? null,
        activeFrameIndex: 0,
        activeLayerId: inkLayer?.id ?? null,
        storageHealth: getStorageHealth('guest'),
        isPlaying: false,
        playbackFrameIndex: null,
      });

      if (!_suppressNextAuthBroadcast) {
        publishTabSyncMessage({
          type: 'AUTH_SCOPE_CHANGED',
          prevScope: user.id,
          nextScope: 'guest',
          userId: null,
          reason: 'logout',
        });
      }

      get().notify(translate(get().locale, 'storeSignedOutToast'), 'info');
    } catch {
      // Never leak unhandled rejection
    }
  },

  permanentlyDeleteAccount: async () => {
    const user = get().cloudUser;
    if (!user) return;

    await deleteCloudAccount(user.id);

    cancelPendingPersistenceTimers();
    ++_exportReqToken;
    scopeEpochGuard.advanceAuthScope('guest');

    resetCloudSyncMemo(user.id);
    _inExplicitAuthTransition = true;
    try {
      await clearSessionSecretsOnly({ nextScope: 'guest' });
    } finally {
      _inExplicitAuthTransition = false;
    }
    await clearScopedStorage(user.id);
    setActiveStorageScope('guest');

    let guestProjects = (await loadAllProjectsForScope('guest')).map(normalizeProject);
    if (guestProjects.length === 0) {
      const starter = normalizeProject(createStarterFlipbookShellProject());
      guestProjects = [starter];
    }
    _lastSyncedTabDigest = computeProjectsDigest(guestProjects);

    const first = guestProjects[0];
    const inkLayer =
      first?.frames[0]?.layers.find((l) => l.role === 'ink') ??
      first?.frames[0]?.layers[0] ??
      null;
    timelapseRecorder.setProject(null);
    timelapseRecorder.setProject(first?.id ?? null);
    triggerIdleWebGLTrimFor2DMode('desk');

    set({
      cloudUser: null,
      cloudSyncStatus: 'guest',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      cloudLastSyncedAt: null,
      cloudBlobBytes: 0,
      guestImportableCount: 0,
      signOutGuardOpen: false,
      oauthLinkPrompt: null,
      accountModalOpen: false,
      exportOpen: false,
      filmExportOpen: false,
      puppetExportOpen: false,
      exportPrewarming: false,
      activeTourMode: null,
      activeMasterRig: null,
      lastDeletedFrame: null,
      mode: 'desk',
      projects: guestProjects,
      activeProjectId: first?.id ?? null,
      activeFrameIndex: 0,
      activeLayerId: inkLayer?.id ?? null,
      storageHealth: getStorageHealth('guest'),
      isPlaying: false,
      playbackFrameIndex: null,
    });

    publishTabSyncMessage({
      type: 'AUTH_SCOPE_CHANGED',
      prevScope: user.id,
      nextScope: 'guest',
      userId: null,
      reason: 'account_deleted',
    });

    get().notify(translate(get().locale, 'storeDeletedAccountToast'), 'info');
  },

  notify: (message, tone = 'ok') => {
    const id = makeId('tst');
    set({ toast: { id, message, tone } });
    setTimeout(() => {
      if (get().toast?.id === id) set({ toast: null });
    }, 3200);
  },

  clearToast: () => set({ toast: null }),

  setTheme: (theme) => {
    if (typeof document !== 'undefined') {
      document.documentElement.setAttribute('data-theme', theme);
    }
    const { locale, soundEnabled, lightboxDim } = get();
    saveUiPrefs({ theme, locale, soundEnabled, lightboxDim });
    set({ theme });
  },

  setLocale: (locale) => {
    applyDocumentLocale(locale);
    const { theme, soundEnabled, lightboxDim, cloudSyncErrorKey } = get();
    saveUiPrefs({ theme, locale, soundEnabled, lightboxDim });
    set({
      locale,
      cloudSyncErrorMessage: cloudSyncErrorKey ? translate(locale, cloudSyncErrorKey) : null,
    });
  },

  toggleSound: () => {
    const next = !get().soundEnabled;
    soundEngine.setEnabled(next);
    if (next) soundEngine.toggle(true);
    const { theme, locale, lightboxDim } = get();
    saveUiPrefs({ theme, locale, soundEnabled: next, lightboxDim });
    set({ soundEnabled: next });
  },

  setLightboxDim: (val) => {
    const clamped = Math.max(0.35, Math.min(1, val));
    const { theme, locale, soundEnabled } = get();
    saveUiPrefs({ theme, locale, soundEnabled, lightboxDim: clamped });
    set({ lightboxDim: clamped });
  },

  toggleZenMode: () => set((s) => ({ zenMode: !s.zenMode })),
  setZenMode: (zen) => set({ zenMode: zen }),
  setRightRailTab: (tab) => set({ rightRailTab: tab }),

  setMode: (mode) => {
    const prevMode = get().mode;
    scopeEpochGuard.advanceNavigation();
    ++_exportReqToken;
    const modeToken = ++_pendingDeskModeToken;
    if (prevMode === 'draw' && mode !== 'draw') {
      scheduleSerializedCanvasFlush();
    }
    triggerIdleWebGLTrimFor2DMode(mode);

    let pendingCommitPromise: Promise<boolean> | null = null;
    let syncCommitted = false;

    if (
      prevMode === 'desk' &&
      mode !== 'desk' &&
      !_runningPendingDeskSketch &&
      registeredPendingDeskSketchHandler
    ) {
      const deskHandler = registeredPendingDeskSketchHandler;
      _runningPendingDeskSketch = true;
      try {
        const maybePromise = deskHandler(mode);
        if (
          maybePromise &&
          typeof (maybePromise as Promise<boolean>).then === 'function'
        ) {
          pendingCommitPromise = (maybePromise as Promise<boolean>).catch(() => false);
        } else {
          syncCommitted = Boolean(maybePromise);
        }
      } catch {
        syncCommitted = false;
      } finally {
        _runningPendingDeskSketch = false;
      }
    }

    const active = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
    if (mode !== 'desk' && !pendingCommitPromise && !syncCommitted && active?.starterPendingHydration) {
      void get().ensureStarterProjectHydrated();
    }
    set({
      mode,
      activeProjectId: active?.id ?? get().activeProjectId,
      isPlaying: false,
      playbackFrameIndex: null,
      exportPrewarming: false,
      filmExportOpen: false,
      puppetExportOpen: false,
      zenMode: mode === 'draw' ? get().zenMode : false,
    });

    if (pendingCommitPromise) {
      const entryAuthEpoch = scopeEpochGuard.getSnapshot().authEpoch;
      void pendingCommitPromise.then((committed) => {
        if (
          _pendingDeskModeToken !== modeToken ||
          scopeEpochGuard.getSnapshot().authEpoch !== entryAuthEpoch ||
          get().mode !== mode
        ) {
          return;
        }
        const latestActive =
          get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
        if (!committed && mode !== 'desk' && latestActive?.starterPendingHydration) {
          void get().ensureStarterProjectHydrated();
        }
        syncOrMaybeOpenSampleForMode(mode, latestActive);
      });
      return;
    }

    syncOrMaybeOpenSampleForMode(mode, active);
  },

  setExportOpen: (open) => {
    const reqToken = ++_exportReqToken;
    if (!open) {
      set({
        exportOpen: false,
        exportPrewarming: false,
        isPlaying: false,
        playbackFrameIndex: null,
      });
      return;
    }
    const reqEpoch = getNavigationEpoch();
    const active = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
    const drawBarrier = exportPrewarmBarriers.get('draw');
    const needsAsyncBarrier = Boolean(
      registeredCanvasFlusher || active?.starterPendingHydration || drawBarrier
    );
    prewarmProjectBitmapsInBackground(active, 'draw');
    if (needsAsyncBarrier) {
      set({ isPlaying: false, playbackFrameIndex: null, exportPrewarming: true });
      void Promise.all([
        flushActiveCanvasNow(),
        get().ensureStarterProjectHydrated(),
        drawBarrier ? drawBarrier().catch(() => {}) : Promise.resolve(),
      ])
        .catch(() => {})
        .then(() => {
          if (_exportReqToken === reqToken && getNavigationEpoch() === reqEpoch) {
            set({ exportOpen: true, exportPrewarming: false });
          }
        });
      return;
    }
    set({ exportOpen: true, exportPrewarming: false, isPlaying: false, playbackFrameIndex: null });
  },

  setFilmExportOpen: (open) => {
    const reqToken = ++_exportReqToken;
    if (!open) {
      set({ filmExportOpen: false, exportPrewarming: false });
      return;
    }
    const reqEpoch = getNavigationEpoch();
    const active = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
    prewarmProjectBitmapsInBackground(active, 'film');
    const filmBarrier = exportPrewarmBarriers.get('film');
    if (filmBarrier) {
      set({ exportPrewarming: true });
      void filmBarrier()
        .catch(() => {})
        .then(() => {
          if (_exportReqToken === reqToken && getNavigationEpoch() === reqEpoch) {
            set({ filmExportOpen: true, exportPrewarming: false });
          }
        });
      return;
    }
    set({ filmExportOpen: true, exportPrewarming: false });
  },

  setPuppetExportOpen: (open) => {
    const reqToken = ++_exportReqToken;
    if (!open) {
      set({ puppetExportOpen: false, exportPrewarming: false });
      return;
    }
    const active = get().projects.find((p) => p.id === get().activeProjectId);
    const hasAnyRig = (active?.meshRigs?.length ?? 0) > 0 || (active?.rigs?.length ?? 0) > 0;
    if (!hasAnyRig) {
      get().notify(translate(get().locale, 'puppetNeedRigBeforeExport'), 'info');
      set({ puppetExportOpen: false, exportPrewarming: false });
      return;
    }
    const reqEpoch = getNavigationEpoch();
    prewarmProjectBitmapsInBackground(active, 'puppet');
    const puppetBarrier = exportPrewarmBarriers.get('puppet');
    if (puppetBarrier) {
      set({ exportPrewarming: true });
      void puppetBarrier()
        .catch(() => {})
        .then(() => {
          if (_exportReqToken === reqToken && getNavigationEpoch() === reqEpoch) {
            set({ puppetExportOpen: true, exportPrewarming: false });
          }
        });
      return;
    }
    set({ puppetExportOpen: true, exportPrewarming: false });
  },

  clearPendingSamplePaper: () => set({ pendingSamplePaper: false }),

  startTour: async (targetMode) => {
    try {
      scopeEpochGuard.advanceNavigation();
      const ticket = scopeEpochGuard.issueTicket('nav');
      await flushActiveCanvasNow();
      if (!ticket.isCurrentNav()) return;

      const dest = targetMode ?? get().mode;
      const prev = get();
      saveTourProgress({ completed: prev.completedTours, guideSeen: true });
      set({
        activeTourMode: null,
        overviewShowOpen: false,
        guideSeen: true,
        exportOpen: false,
        filmExportOpen: false,
        puppetExportOpen: false,
        exportPrewarming: false,
        zenMode: false,
        isPlaying: false,
        playbackFrameIndex: null,
        toast: null,
      });

      if (dest === 'desk') {
        if (get().mode !== 'desk') get().setMode('desk');
      } else if (dest === 'puppet') {
        const cur = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
        const hasUserRig =
          (cur?.meshRigs ?? []).some((r) => !isSampleHeroMeshRig(r)) ||
          (cur?.rigs?.length ?? 0) > 0;
        if (hasUserRig || (cur?.meshRigs?.length ?? 0) > 0) {
          if (get().mode !== 'puppet') get().setMode('puppet');
        } else if (cur?.filmGraph?.actor?.sourceBlobKey) {
          if (get().mode !== 'puppet') get().setMode('puppet');
          await seedMeshRigFromFilmActor(cur.id);
          if (get().mode !== 'puppet') return;
        } else if (hasNonStarterUserFrames(cur)) {
          if (get().mode !== 'puppet') get().setMode('puppet');
        } else {
          await get().openSampleMeshPuppetDemo();
          if (get().mode !== 'puppet') return;
        }
      } else if (dest === 'film') {
        const cur = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
        const preferredRig = pickPreferredMeshRig(cur?.meshRigs);
        if (cur?.filmGraph?.actor?.sourceBlobKey) {
          if (get().mode !== 'film') get().setMode('film');
        } else if (preferredRig?.sourceBlobKey && !isSampleHeroMeshRig(preferredRig)) {
          if (get().mode !== 'film') get().setMode('film');
          await seedFilmGraphFromMeshRig(cur.id, preferredRig, cur?.filmGraph ?? undefined);
          if (get().mode !== 'film') return;
        } else if (cur?.filmGraph || hasNonStarterUserFrames(cur)) {
          if (get().mode !== 'film') get().setMode('film');
        } else {
          await get().openFilmDirectorDemo();
          if (get().mode !== 'film') return;
        }
      } else if (dest === 'paper') {
        const cur = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
        if (cur) {
          if (get().mode !== 'paper') get().openProject(cur.id, 'paper');
        } else {
          get().openSamplePaperDemo();
        }
      } else if (dest === 'draw') {
        const cur = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
        if (cur) {
          if (get().mode !== 'draw') get().openProject(cur.id, 'draw');
        } else {
          get().openOrCreateBlankProject('', '16:9', 12);
        }
      }
      set({ activeTourMode: dest, zenMode: false, toast: null });
    } catch {
      // Never reject public store action (`ORG-VETO-03`)
    }
  },

  stopTour: () => set({ activeTourMode: null }),

  completeTour: (finishedMode) => {
    const cur = get();
    const nextCompleted = Array.from(new Set([...cur.completedTours, finishedMode]));
    saveTourProgress({ completed: nextCompleted, guideSeen: true });
    set({
      activeTourMode: cur.activeTourMode === finishedMode ? null : cur.activeTourMode,
      completedTours: nextCompleted,
      guideSeen: true,
    });
  },

  resetTourProgress: () => {
    saveTourProgress({ completed: [], guideSeen: true });
    set({ completedTours: [], guideSeen: true });
  },

  setOverviewShowOpen: (open) => {
    if (open) {
      saveTourProgress({ completed: get().completedTours, guideSeen: true });
      set({ overviewShowOpen: true, activeTourMode: null, guideSeen: true });
    } else {
      set({ overviewShowOpen: false });
    }
  },

  markGuideSeen: () => {
    if (get().guideSeen) return;
    saveTourProgress({ completed: get().completedTours, guideSeen: true });
    set({ guideSeen: true });
  },

  openLegal: (tab = 'privacy') => {
    set({ legalOpen: true, legalTab: tab, overviewShowOpen: false, activeTourMode: null });
  },

  closeLegal: () => set({ legalOpen: false }),

  setPerformancePref: (pref) => {
    savePerformancePref(pref);
    set({ performancePref: pref });
  },

  updateBrush: (patch) => {
    const cur = get();
    const nextBrush = { ...cur.brush, ...patch };
    let nextActiveLayerId = cur.activeLayerId;
    let nextAutoSwitched = cur.autoSwitchedLayer;
    let autoToast: string | null = null;

    if (patch.tool && patch.tool !== cur.brush.tool && cur.mode === 'draw' && cur.activeProjectId) {
      const proj = cur.projects.find((p) => p.id === cur.activeProjectId);
      const frame = proj?.frames[cur.activeFrameIndex];
      const curLayer = frame?.layers.find((l) => l.id === cur.activeLayerId);
      if (frame && curLayer) {
        if (patch.tool === 'blue-rough' && curLayer.role !== 'rough') {
          const rough = frame.layers.find((l) => l.role === 'rough' && l.visible && !l.locked);
          if (rough) {
            nextActiveLayerId = rough.id;
            nextAutoSwitched = {
              fromId: cur.autoSwitchedLayer?.fromId ?? curLayer.id,
              toId: rough.id,
            };
            autoToast = translate(cur.locale, 'storeSwitchedRoughToast');
          }
        } else if (
          patch.tool === 'bucket' &&
          nextBrush.bucketReferenceInk &&
          curLayer.role === 'ink'
        ) {
          const colorLayer = frame.layers.find((l) => l.role === 'color' && l.visible && !l.locked);
          if (colorLayer) {
            nextActiveLayerId = colorLayer.id;
            nextAutoSwitched = {
              fromId: cur.autoSwitchedLayer?.fromId ?? curLayer.id,
              toId: colorLayer.id,
            };
            autoToast = translate(cur.locale, 'storeSwitchedColorToast');
          }
        } else if (
          (patch.tool === 'gpen' ||
            patch.tool === 'pencil' ||
            patch.tool === 'dry-brush' ||
            patch.tool === 'screentone' ||
            patch.tool === 'marker' ||
            patch.tool === 'shape') &&
          cur.autoSwitchedLayer &&
          cur.activeLayerId === cur.autoSwitchedLayer.toId
        ) {
          const origin = frame.layers.find(
            (l) => l.id === cur.autoSwitchedLayer!.fromId && l.visible && !l.locked
          );
          if (origin) {
            nextActiveLayerId = origin.id;
          }
          nextAutoSwitched = null;
        }
      }
    }

    if (patch.color && cur.activeProjectId) {
      const colorUp = patch.color.toUpperCase();
      const nextProjects = cur.projects.map((p) => {
        if (p.id !== cur.activeProjectId) return p;
        const prevRecent = p.recentColors ?? [];
        const merged = [colorUp, ...prevRecent.filter((c) => c.toUpperCase() !== colorUp)].slice(
          0,
          8
        );
        return { ...p, recentColors: merged };
      });
      schedulePersist(nextProjects);
      set({
        brush: nextBrush,
        projects: nextProjects,
        activeLayerId: nextActiveLayerId,
        autoSwitchedLayer: nextAutoSwitched,
      });
    } else {
      set({
        brush: nextBrush,
        activeLayerId: nextActiveLayerId,
        autoSwitchedLayer: nextAutoSwitched,
      });
    }
    if (autoToast) {
      get().notify(autoToast, 'info');
    }
  },

  updateOnion: (patch) => set((s) => ({ onion: { ...s.onion, ...patch } })),
  updateGuides: (patch) => set((s) => ({ guides: { ...s.guides, ...patch } })),

  setPlaying: (playing) => {
    if (playing) {
      scheduleSerializedCanvasFlush();
      set({ isPlaying: true, playbackFrameIndex: get().activeFrameIndex });
    } else {
      set({ isPlaying: false, playbackFrameIndex: null });
    }
  },
  setPlaybackFrameIndex: (index) => set({ playbackFrameIndex: index }),
  toggleLoop: () => set((s) => ({ loopPlayback: !s.loopPlayback })),
  setLoopRange: (range) => set({ loopRange: range }),

  createProject: (name, aspect, fps) => {
    scopeEpochGuard.advanceNavigation();
    scheduleSerializedCanvasFlush();
    const { project, inkLayerId } = buildBlankProjectRecord(
      name,
      aspect,
      fps,
      get().locale
    );

    markProjectDirtyInTab(project.id);
    const next = [project, ...get().projects];
    schedulePersist(next);
    timelapseRecorder.setProject(project.id);
    set({
      projects: next,
      activeProjectId: project.id,
      activeFrameIndex: 0,
      activeLayerId: inkLayerId,
      autoSwitchedLayer: null,
      loopRange: null,
      mode: 'draw',
      isPlaying: false,
      playbackFrameIndex: null,
    });
    return project;
  },

  openOrCreateBlankProject: (name, aspect, fps) => {
    const customName = name.trim();
    if (!customName) {
      const reusable = get().projects.find((p) => {
        const isDefaultName = p.name === 'Yeni Çizgi Film' || p.name === 'New Animation';
        const singleScene = !p.scenes || p.scenes.length <= 1;
        const singleBlankFrame =
          p.frames.length === 1 &&
          p.frames[0].layers.every((l) => !l.blobKey) &&
          !p.frames[0].note;
        return (
          isDefaultName &&
          singleScene &&
          singleBlankFrame &&
          !p.audio &&
          !p.backgroundBlobKey &&
          p.aspect === aspect &&
          p.fps === fps
        );
      });
      if (reusable) {
        get().openProject(reusable.id, 'draw');
        return reusable;
      }
    }
    return get().createProject(name, aspect, fps);
  },

  openProject: (id, targetMode = 'draw') => {
    if (get().activeProjectId !== id) {
      scheduleSerializedCanvasFlush();
    }
    const p = get().projects.find((x) => x.id === id);
    if (!p) return;
    scopeEpochGuard.advanceNavigation();
    triggerIdleWebGLTrimFor2DMode(targetMode);
    timelapseRecorder.setProject(p.id);
    const ink = p.frames[0]?.layers.find((l) => l.role === 'ink') ?? p.frames[0]?.layers[0] ?? null;
    set({
      activeProjectId: p.id,
      activeFrameIndex: 0,
      activeLayerId: ink?.id ?? null,
      autoSwitchedLayer: null,
      loopRange: null,
      mode: targetMode,
      isPlaying: false,
      playbackFrameIndex: null,
    });
    if (targetMode === 'puppet' || targetMode === 'film') {
      syncOrMaybeOpenSampleForMode(targetMode, p);
    }
  },

  importProject: (project) => {
    scopeEpochGuard.advanceNavigation();
    triggerIdleWebGLTrimFor2DMode('draw');
    scheduleSerializedCanvasFlush();
    const norm = { ...normalizeProject(project), isUntouchedStarterDemo: false };
    markProjectDirtyInTab(norm.id);
    const next = [norm, ...get().projects.filter((p) => p.id !== norm.id)];
    schedulePersist(next);
    timelapseRecorder.setProject(norm.id);
    const ink = norm.frames[0]?.layers.find((l) => l.role === 'ink') ?? norm.frames[0]?.layers[0];
    set({
      projects: next,
      activeProjectId: norm.id,
      activeFrameIndex: 0,
      activeLayerId: ink?.id ?? null,
      autoSwitchedLayer: null,
      loopRange: null,
      mode: 'draw',
      isPlaying: false,
      playbackFrameIndex: null,
    });
  },

  deleteProject: async (id) => {
    try {
      // U5-01 Zombie Resurrection Fix: cancel any queued 180ms persistTimer & bump vaultGeneration FIRST!
      if (persistTimer !== null) {
        clearTimeout(persistTimer);
        persistTimer = null;
      }
      pendingPersistTicket = null;
      const nextVaultGen = scopeEpochGuard.bumpVaultGeneration();
      const targetScope = getActiveStorageScope();
      const deletedAt = new Date().toISOString();

      let deletedActive = false;
      let nextProjectsSnapshot: StudioProject[] = [];

      set((s) => {
        const remaining = s.projects.filter((p) => p.id !== id);
        nextProjectsSnapshot = remaining;
        deletedActive = s.activeProjectId === id;
        const fallback = remaining[0] ?? null;
        if (deletedActive) {
          scopeEpochGuard.advanceNavigation();
          timelapseRecorder.setProject(fallback?.id ?? null);
        } else {
          scopeEpochGuard.advanceScene();
        }
        const fallbackInk =
          fallback?.frames[0]?.layers.find((l) => l.role === 'ink') ??
          fallback?.frames[0]?.layers[0] ??
          null;
        return {
          projects: remaining,
          activeProjectId: deletedActive ? fallback?.id ?? null : s.activeProjectId,
          activeFrameIndex: deletedActive ? 0 : s.activeFrameIndex,
          activeLayerId: deletedActive ? fallbackInk?.id ?? null : s.activeLayerId,
          lastDeletedFrame: s.lastDeletedFrame?.projectId === id ? null : s.lastDeletedFrame,
          autoSwitchedLayer: null,
          loopRange: null,
          isPlaying: false,
          playbackFrameIndex: null,
          mode: deletedActive ? 'desk' : s.mode,
        };
      });

      await recordLocalTombstone(targetScope, id, deletedAt);
      const currentLiveFiltered = get().projects.filter((p) => p.id !== id);
      await saveAllProjectsForScope(
        targetScope,
        currentLiveFiltered.length > 0 ? currentLiveFiltered : nextProjectsSnapshot,
        {
          replaceExact: true,
          vaultGeneration: nextVaultGen,
        }
      );

      _lastSyncedTabDigest = computeProjectsDigest(get().projects);
      publishTabSyncMessage({
        type: 'PROJECT_DELETED',
        scope: targetScope,
        projectId: id,
        deletedAt,
      });

      void sweepUnreferencedBlobs(get().projects, {
        scope: targetScope,
        extraProtectedKeys: collectProtectedUndoBlobKeys(get().lastDeletedFrame),
      }).catch(() => {});

      const user = get().cloudUser;
      if (user && user.id === targetScope) {
        const delRes = await deleteCloudProject(user.id, id);
        if (!delRes.ok && get().cloudUser?.id === user.id) {
          const loc = get().locale;
          const errKey = delRes.errorKey ?? 'cloudErrNetworkOffline';
          set({
            cloudSyncStatus: delRes.status,
            cloudSyncErrorKey: errKey,
            cloudSyncErrorMessage: translate(loc, errKey),
          });
        }
      }
    } catch {
      // Never leak UnhandledRejection (`ORG-VETO-03`)
    }
  },

  renameProject: (id, name) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    markProjectDirtyInTab(id);
    const next = get().projects.map((p) =>
      p.id === id
        ? {
            ...p,
            name: trimmed,
            isUntouchedStarterDemo: false,
            updatedAt: new Date().toISOString(),
          }
        : p
    );
    schedulePersist(next);
    set({ projects: next });
  },

  updateProjectSettings: (patch) => {
    const pid = get().activeProjectId;
    if (!pid) return;
    markProjectDirtyInTab(pid);
    const next = get().projects.map((p) =>
      p.id === pid
        ? {
            ...p,
            ...patch,
            isUntouchedStarterDemo: false,
            updatedAt: new Date().toISOString(),
          }
        : p
    );
    schedulePersist(next);
    set({ projects: next });
  },

  openSamplePaperDemo: () => {
    let target = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
    if (!target) {
      target = get().createProject(translate(get().locale, 'storeSamplePaperName'), '16:9', 12);
    }
    scopeEpochGuard.advanceNavigation();
    triggerIdleWebGLTrimFor2DMode('paper');
    set({
      activeProjectId: target.id,
      mode: 'paper',
      pendingSamplePaper: true,
      isPlaying: false,
    });
  },

  openSampleMeshPuppetDemo: async () => {
    try {
      scopeEpochGuard.advanceNavigation();
      let ticket = scopeEpochGuard.issueTicket('nav');
      await flushActiveCanvasNow();
      if (!ticket.isCurrentNav()) return;

      let target = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
      if (!target) {
        const title = translate(get().locale, 'storeMyLivePuppetName');
        target = get().createProject(title, '16:9', 12);
        ticket = scopeEpochGuard.issueTicket('nav');
      }
      const hasAnyRig = (target.meshRigs?.length ?? 0) > 0;
      if (!hasAnyRig) {
        const { createSampleMeshWarpRig } = await import('../engine/starterPresets');
        if (!ticket.isCurrentNav()) return;
        const sampleRig = await createSampleMeshWarpRig();
        if (!ticket.isCurrentNav()) return;

        const latestTarget = get().projects.find((p) => p.id === target!.id);
        if (!latestTarget) return;
        const alreadyRigged = (latestTarget.meshRigs?.length ?? 0) > 0;
        const nextProjects = alreadyRigged
          ? get().projects
          : get().projects.map((p) =>
              p.id === target!.id
                ? {
                    ...p,
                    isUntouchedStarterDemo: false,
                    meshRigs: [sampleRig, ...(p.meshRigs ?? [])],
                    updatedAt: new Date().toISOString(),
                  }
                : p
            );
        if (!alreadyRigged) {
          schedulePersist(nextProjects);
        }
        set({
          projects: nextProjects,
          activeProjectId: target.id,
          mode: 'puppet',
          isPlaying: false,
        });
        get().notify(translate(get().locale, 'storeLivePuppetReadyToast'));
      } else if (ticket.isCurrentNav()) {
        set({ activeProjectId: target.id, mode: 'puppet', isPlaying: false });
      }
    } catch {
      // Never reject public store action (`ORG-VETO-03`)
    }
  },

  openBounceExerciseTemplate: async () => {
    try {
      scopeEpochGuard.advanceNavigation();
      const ticket = scopeEpochGuard.issueTicket('nav');
      const locale = get().locale;
      const title = translate(locale, 'storeBounceDrillName');
      const existing = get().projects.find((p) => p.name === title);
      if (existing) {
        triggerIdleWebGLTrimFor2DMode('draw');
        const ink =
          existing.frames[0]?.layers.find((l) => l.role === 'ink') ?? existing.frames[0]?.layers[0];
        set((s) => ({
          activeProjectId: existing.id,
          activeFrameIndex: 0,
          activeLayerId: ink?.id ?? null,
          mode: 'draw',
          isPlaying: false,
          guides: { ...s.guides, enabled: true, underlay: 'bounce' },
        }));
        return;
      }

      const drill = {
        ...normalizeProject(await createBounceExerciseProject(title)),
        isUntouchedStarterDemo: false,
      };
      if (!ticket.isCurrentNav()) return;
      triggerIdleWebGLTrimFor2DMode('draw');
      markProjectDirtyInTab(drill.id, ticket.activeScope);
      const next = [drill, ...get().projects];
      schedulePersist(next);
      const ink = drill.frames[0]?.layers.find((l) => l.role === 'ink') ?? drill.frames[0]?.layers[0];
      set((s) => ({
        projects: next,
        activeProjectId: drill.id,
        activeFrameIndex: 0,
        activeLayerId: ink?.id ?? null,
        loopRange: null,
        mode: 'draw',
        isPlaying: false,
        guides: { ...s.guides, enabled: true, underlay: 'bounce' },
      }));
      get().notify(translate(locale, 'storeBounceGuideToast'));
    } catch {
      // Never reject public store action (`ORG-VETO-03`)
    }
  },

  openFilmDirectorDemo: async () => {
    try {
      scopeEpochGuard.advanceNavigation();
      let ticket = scopeEpochGuard.issueTicket('nav');
      await flushActiveCanvasNow();
      if (!ticket.isCurrentNav()) return;

      let target = get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
      if (!target) {
        const title = translate(get().locale, 'storeMyShortFilmName');
        target = get().createProject(title, '16:9', 12);
        ticket = scopeEpochGuard.issueTicket('nav');
      }
      if (!target.filmGraph) {
        const { compileDirectorPromptToFilmGraph, DIRECTOR_PRESETS } = await import(
          '../engine/film25dEngine'
        );
        if (!ticket.isCurrentNav()) return;
        const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
        const latestTarget = get().projects.find((p) => p.id === target!.id);
        if (!latestTarget) return;
        const nextProjects = latestTarget.filmGraph
          ? get().projects
          : get().projects.map((p) =>
              p.id === target!.id
                ? {
                    ...p,
                    isUntouchedStarterDemo: false,
                    filmGraph: graph,
                    updatedAt: new Date().toISOString(),
                  }
                : p
            );
        if (!latestTarget.filmGraph) {
          schedulePersist(nextProjects);
        }
        set({ projects: nextProjects, activeProjectId: target.id, mode: 'film', isPlaying: false });
      } else if (ticket.isCurrentNav()) {
        set({ activeProjectId: target.id, mode: 'film', isPlaying: false });
      }
    } catch {
      // Never reject public store action (`ORG-VETO-03`)
    }
  },

  updateFilmGraph: (filmGraph) => {
    const pid = get().activeProjectId;
    if (!pid) return;
    markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((p) =>
      p.id === pid
        ? {
            ...p,
            isUntouchedStarterDemo: false,
            filmGraph,
            updatedAt: new Date().toISOString(),
          }
        : p
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  commitDeskSketchToProject: async (sketchCanvas, frameIndex) => {
    try {
      let target = get().projects[0];
      if (!target) {
        target = get().createProject(translate(get().locale, 'storeFirstSketchName'), '16:9', 12);
      }
      scopeEpochGuard.advanceNavigation();
      const ticket = scopeEpochGuard.issueTicket('nav');
      const targetPid = target.id;
      const targetNorm = normalizeProject(target);
      const targetSid = targetNorm.activeSceneId;
      const safeIdx = Math.max(0, Math.min(targetNorm.frames.length - 1, frameIndex));
      const frame = targetNorm.frames[safeIdx];
      const inkLayer =
        frame?.layers.find((l) => l.role === 'ink') ?? frame?.layers[frame.layers.length - 1];
      if (!frame || !inkLayer) return;

      await withTransientBlobLease(
        async (lease) => {
          const comp = document.createElement('canvas');
          comp.width = targetNorm.width;
          comp.height = targetNorm.height;
          const ctx = comp.getContext('2d')!;
          if (inkLayer.blobKey) {
            const existingBmp = await getBlobBitmap(inkLayer.blobKey);
            if (!ticket.isCurrentNav()) {
              comp.width = 0;
              comp.height = 0;
              throw new StaleScopeEpochError(
                ticket.activeScope,
                ticket.authEpoch,
                scopeEpochGuard.getSnapshot().activeScope,
                scopeEpochGuard.getSnapshot().authEpoch
              );
            }
            if (existingBmp) ctx.drawImage(existingBmp, 0, 0, targetNorm.width, targetNorm.height);
          }
          ctx.drawImage(sketchCanvas, 0, 0, targetNorm.width, targetNorm.height);

          const newInkKey = await lease.saveLeasedBlob(await canvasToPngBlob(comp));
          if (!ticket.isCurrentNav()) {
            comp.width = 0;
            comp.height = 0;
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          const thumb = document.createElement('canvas');
          thumb.width = 512;
          thumb.height = Math.max(144, Math.round((targetNorm.height / targetNorm.width) * 512));
          const tctx = thumb.getContext('2d')!;
          tctx.fillStyle = targetNorm.paperColor || '#F7F3E9';
          tctx.fillRect(0, 0, thumb.width, thumb.height);
          for (const l of frame.layers) {
            if (!l.visible) continue;
            if (l.id === inkLayer.id) {
              tctx.save();
              tctx.globalAlpha = l.opacity;
              tctx.drawImage(comp, 0, 0, thumb.width, thumb.height);
              tctx.restore();
            } else if (l.blobKey) {
              const bmp = await getBlobBitmap(l.blobKey);
              if (bmp) {
                tctx.save();
                tctx.globalAlpha = l.opacity;
                tctx.drawImage(bmp, 0, 0, thumb.width, thumb.height);
                tctx.restore();
              }
            }
          }
          comp.width = 0;
          comp.height = 0;

          const newThumbKey = await lease.saveLeasedBlob(await canvasToWebpOrJpegBlob(thumb, 0.88));
          thumb.width = 0;
          thumb.height = 0;

          // U5-06 Fix: If navigation or auth epoch changed, rollback leased blobs & abort ALL state mutation!
          if (!ticket.isCurrentNav()) {
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          lease.commit();
          markProjectDirtyInTab(targetPid, ticket.activeScope);

          const nextProjects = get().projects.map((p) => {
            if (p.id !== targetPid) return p;
            return patchSceneById(p, targetSid, (sc) => ({
              ...sc,
              frames: sc.frames.map((f, idx) =>
                idx !== safeIdx
                  ? f
                  : {
                      ...f,
                      thumbKey: newThumbKey,
                      layers: f.layers.map((l) =>
                        l.id === inkLayer.id ? { ...l, blobKey: newInkKey } : l
                      ),
                    }
              ),
            }));
          });
          schedulePersist(nextProjects);
          triggerIdleWebGLTrimFor2DMode('draw');
          set({
            projects: nextProjects,
            activeProjectId: targetPid,
            activeFrameIndex: safeIdx,
            activeLayerId: inkLayer.id,
            mode: 'draw',
            isPlaying: false,
          });
          get().notify(
            translateFmt(get().locale, 'storeInkedFrameToast', { num: safeIdx + 1 })
          );
        },
        { scope: ticket.activeScope, rollbackOnError: true }
      );
    } catch {
      // Cancelled epoch or storage failure cleanly rolled back (`0` UnhandledRejection)
    }
  },

  commitDeskSketchToStudio: async (sketchCanvas, destination, title) => {
    try {
      const locale = get().locale;
      const defaultTitle = title?.trim() || translate(locale, 'storeMyLiveSketchName');
      const curMaster = get().activeMasterRig;

      scopeEpochGuard.advanceNavigation();
      const ticket = scopeEpochGuard.issueTicket('nav');

      if (destination === 'draw' || destination === 'paper') {
        const dim = ASPECT_DIMENSIONS['16:9'];
        await withTransientBlobLease(
          async (lease) => {
            const comp = document.createElement('canvas');
            comp.width = dim.w;
            comp.height = dim.h;
            comp.getContext('2d')!.drawImage(sketchCanvas, 0, 0, dim.w, dim.h);
            const inkKey = await lease.saveLeasedBlob(await canvasToPngBlob(comp));

            if (!ticket.isCurrentNav()) {
              comp.width = 0;
              comp.height = 0;
              throw new StaleScopeEpochError(
                ticket.activeScope,
                ticket.authEpoch,
                scopeEpochGuard.getSnapshot().activeScope,
                scopeEpochGuard.getSnapshot().authEpoch
              );
            }

            const thumb = document.createElement('canvas');
            thumb.width = 512;
            thumb.height = Math.max(144, Math.round((dim.h / dim.w) * 512));
            const tctx = thumb.getContext('2d')!;
            tctx.fillStyle = '#F7F3E9';
            tctx.fillRect(0, 0, thumb.width, thumb.height);
            tctx.drawImage(comp, 0, 0, thumb.width, thumb.height);
            comp.width = 0;
            comp.height = 0;
            const thumbKey = await lease.saveLeasedBlob(await canvasToWebpOrJpegBlob(thumb, 0.88));
            thumb.width = 0;
            thumb.height = 0;

            if (!ticket.isCurrentNav()) {
              throw new StaleScopeEpochError(
                ticket.activeScope,
                ticket.authEpoch,
                scopeEpochGuard.getSnapshot().activeScope,
                scopeEpochGuard.getSnapshot().authEpoch
              );
            }

            lease.commit();
            const { project: blankProj, inkLayerId } = buildBlankProjectRecord(
              defaultTitle,
              '16:9',
              12,
              locale
            );
            const patchedProject: StudioProject = {
              ...patchActiveScene(blankProj, (sc) => ({
                ...sc,
                frames: sc.frames.map((f, idx) =>
                  idx !== 0
                    ? f
                    : {
                        ...f,
                        thumbKey,
                        layers: f.layers.map((l) =>
                          l.id === inkLayerId ? { ...l, blobKey: inkKey } : l
                        ),
                      }
                ),
              })),
              ...(curMaster ? { masterRig: curMaster } : {}),
            };
            markProjectDirtyInTab(patchedProject.id, ticket.activeScope);
            const nextProjects = [patchedProject, ...get().projects];
            timelapseRecorder.setProject(patchedProject.id);
            schedulePersist(nextProjects);
            triggerIdleWebGLTrimFor2DMode(destination);
            set({
              projects: nextProjects,
              activeProjectId: patchedProject.id,
              activeFrameIndex: 0,
              activeLayerId: inkLayerId,
              autoSwitchedLayer: null,
              loopRange: null,
              mode: destination,
              isPlaying: false,
              playbackFrameIndex: null,
            });
            get().notify(translate(locale, 'storeOpenedDrawToast'));
          },
          { scope: ticket.activeScope, rollbackOnError: true }
        );
        return;
      }

      await withTransientBlobLease(
        async (lease) => {
          const { prepareCharacterCanvas } = await import('../engine/characterIntakeEngine');
          if (!ticket.isCurrentNav()) {
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          const prepared = prepareCharacterCanvas(sketchCanvas, {
            maxDim: 768,
            stripPaper: false,
          });
          const cropped = prepared.canvas;
          const anatomy = prepared.anatomy;
          const blobKey = await lease.saveLeasedBlob(await canvasToPngBlob(cropped));

          if (!ticket.isCurrentNav()) {
            cropped.width = 0;
            cropped.height = 0;
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          const [
            { createMeshPinsFromAutoRigReport, generateMeshPresetFrames },
            { analyzeAutoRigRGBA },
            { compileDirectorPromptToFilmGraph, DIRECTOR_PRESETS, extractStyleDNAFromPixels },
          ] = await Promise.all([
            import('../engine/meshWarpEngine'),
            import('../engine/autoRigSetupEngine'),
            import('../engine/film25dEngine'),
          ]);
          if (!ticket.isCurrentNav()) {
            cropped.width = 0;
            cropped.height = 0;
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          const cw = cropped.width;
          const ch = cropped.height;
          const cctx =
            cropped.getContext('2d', { willReadFrequently: true }) ?? cropped.getContext('2d');
          const rgba = cctx
            ? cctx.getImageData(0, 0, cw, ch).data
            : new Uint8ClampedArray(cw * ch * 4);
          const report = analyzeAutoRigRGBA(rgba, cw, ch, { anatomy });
          const detectedClass = report.quality.detectedCreatureClass;
          const pins = createMeshPinsFromAutoRigReport(report, anatomy);
          const totalFrames = 24;
          const rigFrames = generateMeshPresetFrames(
            pins,
            totalFrames,
            destination === 'puppet' ? 'dance' : 'breathe',
            detectedClass
          );
          const syncedRig: MeshWarpRig = {
            id: makeId('mrg'),
            name: defaultTitle,
            sourceBlobKey: blobKey,
            sourceW: cw,
            sourceH: ch,
            pins,
            frames: rigFrames,
            totalFrames,
            lineBoil: 0.35,
            mouthPos: {
              x: Number(anatomy.mouthX.toFixed(3)),
              y: Number(anatomy.mouthY.toFixed(3)),
              scale: Number(anatomy.mouthScale.toFixed(2)),
            },
            autoBlink: true,
            creatureClass: detectedClass,
            autoRigSummary: {
              score: report.quality.overallScore,
              secondaryChainCount: report.quality.secondaryChainCount,
              rigidPropCount: report.quality.rigidPropCount,
            },
          };

          const styleDna = extractStyleDNAFromPixels(rgba, cw, ch);
          const syncedActor: FilmActor = {
            id: makeId('act'),
            name: defaultTitle,
            sourceBlobKey: blobKey,
            sourceW: cw,
            sourceH: ch,
            styleDna,
            rigidHeadEndY: anatomy.headEndV,
            secondaryPhysics: false,
            creatureClass: detectedClass,
            decomposed: null,
            ...(curMaster ? { masterRig: curMaster } : {}),
          };
          const baseGraph = compileDirectorPromptToFilmGraph(
            DIRECTOR_PRESETS[0].prompt,
            syncedActor
          );
          cropped.width = 0;
          cropped.height = 0;

          if (!ticket.isCurrentNav()) {
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          const existingTarget =
            get().projects.find((p) => p.id === get().activeProjectId) ?? get().projects[0];
          const shouldCreateFresh =
            !existingTarget ||
            isUntouchedStarterProject(existingTarget) ||
            existingTarget.isUntouchedStarterDemo !== false ||
            isStarterFrameSet(existingTarget);

          lease.commit();

          if (shouldCreateFresh) {
            const { project: fresh, inkLayerId } = buildBlankProjectRecord(
              defaultTitle,
              '16:9',
              12,
              locale
            );
            const populated: StudioProject = {
              ...fresh,
              isUntouchedStarterDemo: false,
              meshRigs: [syncedRig],
              filmGraph: baseGraph,
              ...(curMaster ? { masterRig: curMaster } : {}),
            };
            markProjectDirtyInTab(populated.id, ticket.activeScope);
            const nextProjects = [populated, ...get().projects];
            schedulePersist(nextProjects);
            timelapseRecorder.setProject(populated.id);
            set({
              projects: nextProjects,
              activeProjectId: populated.id,
              activeFrameIndex: 0,
              activeLayerId: inkLayerId,
              autoSwitchedLayer: null,
              loopRange: null,
              mode: destination,
              isPlaying: false,
              playbackFrameIndex: null,
            });
          } else {
            markProjectDirtyInTab(existingTarget.id, ticket.activeScope);
            const nextProjects = get().projects.map((p) => {
              if (p.id !== existingTarget.id) return p;
              const nonSampleRigs = (p.meshRigs ?? []).filter((r) => !isSampleHeroMeshRig(r));
              let nextFilmGraph: FilmProjectGraph = baseGraph;
              if (
                p.filmGraph &&
                (destination === 'puppet' ||
                  (destination === 'film' &&
                    ((p.filmGraph.shots?.length ?? 0) > 0 || Boolean(p.filmGraph.world))))
              ) {
                const keptMaster = curMaster ?? p.filmGraph.actor?.masterRig;
                const keptActor: FilmActor = {
                  ...syncedActor,
                  id: p.filmGraph.actor.id,
                  ...(keptMaster ? { masterRig: keptMaster } : {}),
                };
                const nextActors = p.filmGraph.actors
                  ? p.filmGraph.actors.map((a, idx) =>
                      idx === 0 || a.id === p.filmGraph!.actor.id ? keptActor : a
                    )
                  : undefined;
                nextFilmGraph = {
                  ...p.filmGraph,
                  actor: keptActor,
                  ...(nextActors ? { actors: nextActors } : {}),
                };
              }
              return {
                ...p,
                isUntouchedStarterDemo: false,
                meshRigs: [syncedRig, ...nonSampleRigs],
                filmGraph: nextFilmGraph,
                ...(curMaster ? { masterRig: curMaster } : {}),
                updatedAt: nextMonotonicIso(p.updatedAt),
              };
            });
            schedulePersist(nextProjects);
            set({
              projects: nextProjects,
              activeProjectId: existingTarget.id,
              mode: destination,
              isPlaying: false,
            });
          }
          get().notify(
            translate(
              locale,
              destination === 'puppet' ? 'storeOpenedPuppetToast' : 'storeOpenedFilmToast'
            )
          );
          return;
        },
        { scope: ticket.activeScope, rollbackOnError: true }
      );
    } catch {
      // Cancelled epoch or storage error rolled back cleanly (`0` UnhandledRejection)
    }
  },

  addScene: (name) => {
    scopeEpochGuard.advanceScene();
    scheduleSerializedCanvasFlush();
    const pid = get().activeProjectId;
    const p = get().projects.find((x) => x.id === pid);
    if (!p || !pid) return;
    markProjectDirtyInTab(pid);
    const norm = normalizeProject(p);
    const scList = norm.scenes ?? [];
    const newFrame = createBlankFrame();
    const prefix = translate(get().locale, 'storeSceneWord');
    const newSc: StudioScene = {
      id: makeId('scn'),
      name: name?.trim() || `${prefix} ${scList.length + 1}`,
      frames: [newFrame],
      backgroundBlobKey: null,
      backgroundParallax: 0.35,
      cameraKeyframes: [],
      atmosphere: 'none',
    };
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...norm,
            isUntouchedStarterDemo: false,
            scenes: [...scList, newSc],
            activeSceneId: newSc.id,
            frames: newSc.frames,
            backgroundBlobKey: null,
            cameraKeyframes: [],
            atmosphere: 'none' as SceneAtmosphereId,
            updatedAt: new Date().toISOString(),
          }
        : proj
    );
    schedulePersist(nextProjects);
    const ink = newFrame.layers.find((l) => l.role === 'ink') ?? newFrame.layers[0];
    set({
      projects: nextProjects,
      activeFrameIndex: 0,
      activeLayerId: ink.id,
      autoSwitchedLayer: null,
      loopRange: null,
      isPlaying: false,
      playbackFrameIndex: null,
    });
  },

  selectScene: (sceneId) => {
    scopeEpochGuard.advanceScene();
    scheduleSerializedCanvasFlush();
    const pid = get().activeProjectId;
    const p = get().projects.find((x) => x.id === pid);
    if (!p) return;
    const norm = normalizeProject(p);
    const target = (norm.scenes ?? []).find((s) => s.id === sceneId);
    if (!target) return;

    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...norm,
            activeSceneId: target.id,
            frames: target.frames,
            backgroundBlobKey: target.backgroundBlobKey ?? null,
            backgroundParallax: target.backgroundParallax ?? 0.35,
            cameraKeyframes: target.cameraKeyframes ?? [],
            atmosphere: target.atmosphere ?? 'none',
          }
        : proj
    );
    schedulePersist(nextProjects);
    const ink =
      target.frames[0]?.layers.find((l) => l.role === 'ink') ?? target.frames[0]?.layers[0];
    set({
      projects: nextProjects,
      activeFrameIndex: 0,
      activeLayerId: ink?.id ?? null,
      autoSwitchedLayer: null,
      loopRange: null,
      isPlaying: false,
      playbackFrameIndex: null,
    });
  },

  deleteScene: (sceneId) => {
    const pid = get().activeProjectId;
    const p = get().projects.find((x) => x.id === pid);
    if (!p || !pid) return;
    const norm = normalizeProject(p);
    const scList = norm.scenes ?? [];
    if (scList.length <= 1 || !scList.some((s) => s.id === sceneId)) return;

    const deletingActiveScene = norm.activeSceneId === sceneId;
    if (deletingActiveScene) {
      scopeEpochGuard.advanceScene();
      scheduleSerializedCanvasFlush();
    }

    markProjectDirtyInTab(pid);
    const remaining = scList.filter((s) => s.id !== sceneId);
    const active = remaining.find((s) => s.id === norm.activeSceneId) ?? remaining[0];
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...norm,
            isUntouchedStarterDemo: false,
            scenes: remaining,
            activeSceneId: active.id,
            frames: active.frames,
            backgroundBlobKey: active.backgroundBlobKey ?? null,
            backgroundParallax: active.backgroundParallax ?? 0.35,
            cameraKeyframes: active.cameraKeyframes ?? [],
            atmosphere: active.atmosphere ?? 'none',
            updatedAt: nextMonotonicIso(norm.updatedAt),
          }
        : proj
    );
    schedulePersist(nextProjects);

    const curLastDeleted = get().lastDeletedFrame;
    const clearedLastDeleted =
      curLastDeleted && curLastDeleted.projectId === pid && curLastDeleted.sceneId === sceneId
        ? { lastDeletedFrame: null }
        : {};

    if (!deletingActiveScene) {
      set({
        projects: nextProjects,
        ...clearedLastDeleted,
      });
      return;
    }

    const nextInk =
      active.frames[0]?.layers.find((l) => l.role === 'ink') ?? active.frames[0]?.layers[0] ?? null;
    set({
      projects: nextProjects,
      activeFrameIndex: 0,
      activeLayerId: nextInk?.id ?? null,
      autoSwitchedLayer: null,
      loopRange: null,
      isPlaying: false,
      playbackFrameIndex: null,
      ...clearedLastDeleted,
    });
  },

  renameScene: (sceneId, name) => {
    const pid = get().activeProjectId;
    if (!pid || !name.trim()) return;
    markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      const norm = normalizeProject(proj);
      return {
        ...norm,
        isUntouchedStarterDemo: false,
        scenes: (norm.scenes ?? []).map((s) =>
          s.id === sceneId ? { ...s, name: name.trim() } : s
        ),
        updatedAt: new Date().toISOString(),
      };
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  setSceneBackground: (blobKey) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({ ...sc, backgroundBlobKey: blobKey }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  setBackgroundParallax: (val) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const clamped = Math.max(0, Math.min(1, val));
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({ ...sc, backgroundParallax: clamped }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  upsertCameraKeyframe: (kf) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => {
            const list = [...(sc.cameraKeyframes ?? [])];
            const idx = list.findIndex((k) => k.frame === kf.frame);
            if (idx >= 0) list[idx] = kf;
            else list.push(kf);
            list.sort((a, b) => a.frame - b.frame);
            return { ...sc, cameraKeyframes: list };
          })
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  clearCameraKeyframes: () => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({ ...sc, cameraKeyframes: [] }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  setFrameCameraShake: (frameIndex, strength) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({
            ...sc,
            frames: sc.frames.map((f, i) =>
              i === frameIndex ? { ...f, cameraShake: Math.max(0, Math.min(3, strength)) } : f
            ),
          }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  setSceneAtmosphere: (atmosphere) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({ ...sc, atmosphere }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  selectFrame: (index) => {
    const curState = get();
    const p = curState.projects.find((x) => x.id === curState.activeProjectId);
    if (!p || p.frames.length === 0) return;
    const clamped = Math.max(0, Math.min(p.frames.length - 1, index));
    if (clamped !== curState.activeFrameIndex) {
      scheduleSerializedCanvasFlush();
    }
    const currentLayerId = curState.activeLayerId;
    const prevFrame = p.frames[curState.activeFrameIndex];
    const prevRole = prevFrame?.layers.find((l) => l.id === currentLayerId)?.role ?? 'ink';
    const nextFrame = p.frames[clamped];
    const matchedLayer =
      nextFrame.layers.find((l) => l.role === prevRole) ??
      nextFrame.layers.find((l) => l.role === 'ink') ??
      nextFrame.layers[0];
    set({
      activeFrameIndex: clamped,
      activeLayerId: matchedLayer?.id ?? null,
      autoSwitchedLayer: null,
    });
  },

  selectLayer: (layerId) => set({ activeLayerId: layerId, autoSwitchedLayer: null }),

  addFrameAfterCurrent: async (copyCurrent = false) => {
    try {
      const ticket = scopeEpochGuard.issueTicket('scene');
      const entryState = get();
      const entryRawProj = entryState.projects.find((x) => x.id === entryState.activeProjectId);
      if (!entryRawProj) return;
      const entryNormProj = normalizeProject(entryRawProj);
      const targetPid = entryNormProj.id;
      const targetSid = entryNormProj.activeSceneId;
      const capturedFrameIndex = entryState.activeFrameIndex;
      const capturedLayerId = entryState.activeLayerId;

      await flushActiveCanvasNow();
      if (!ticket.isCurrentScope()) return;

      const postFlushRaw = get().projects.find((x) => x.id === targetPid);
      if (!postFlushRaw) return;
      const normProj = normalizeProject(postFlushRaw);
      const targetSceneObj =
        (normProj.scenes ?? []).find((sc) => sc.id === targetSid) ?? normProj.scenes?.[0];
      const sceneFrames = targetSceneObj?.frames ?? normProj.frames;
      const prevFrame = sceneFrames[Math.min(capturedFrameIndex, Math.max(0, sceneFrames.length - 1))];
      const anchorFrameId = prevFrame?.id ?? null;
      const prevRole = prevFrame?.layers.find((l) => l.id === capturedLayerId)?.role ?? 'ink';

      let newFrame: CelFrame;
      if (copyCurrent && prevFrame) {
        const src = prevFrame;
        newFrame = await withTransientBlobLease(
          async (lease) => {
            const clonedLayers: CelLayer[] = [];
            for (const l of src.layers) {
              let newBlobKey: string | null = null;
              if (l.blobKey) {
                const b = await loadBlobForScope(ticket.activeScope, l.blobKey);
                if (!ticket.isCurrentScope()) {
                  throw new StaleScopeEpochError(
                    ticket.activeScope,
                    ticket.authEpoch,
                    scopeEpochGuard.getSnapshot().activeScope,
                    scopeEpochGuard.getSnapshot().authEpoch
                  );
                }
                if (b) {
                  newBlobKey = await lease.saveLeasedBlob(b);
                }
              }
              clonedLayers.push({ ...l, id: makeId('lyr'), blobKey: newBlobKey });
            }

            let newThumbKey: string | null = null;
            if (src.thumbKey) {
              const tb = await loadBlobForScope(ticket.activeScope, src.thumbKey);
              if (!ticket.isCurrentScope()) {
                throw new StaleScopeEpochError(
                  ticket.activeScope,
                  ticket.authEpoch,
                  scopeEpochGuard.getSnapshot().activeScope,
                  scopeEpochGuard.getSnapshot().authEpoch
                );
              }
              if (tb) {
                newThumbKey = await lease.saveLeasedBlob(tb);
              }
            }

            if (!ticket.isCurrentScope()) {
              throw new StaleScopeEpochError(
                ticket.activeScope,
                ticket.authEpoch,
                scopeEpochGuard.getSnapshot().activeScope,
                scopeEpochGuard.getSnapshot().authEpoch
              );
            }

            lease.commit();
            return {
              id: makeId('frm'),
              hold: src.hold,
              layers: clonedLayers,
              thumbKey: newThumbKey,
              note: src.note,
              cameraShake: 0,
            };
          },
          { scope: ticket.activeScope, rollbackOnError: true }
        );
      } else {
        newFrame = createBlankFrame();
      }

      if (!ticket.isCurrentScope()) return;

      // U5-05 Scene Leak Fix: Always insert into the captured `(targetPid, targetSid)` scene,
      // never into a different scene the user switched to mid-clone!
      let resolvedInsertAt = Math.min(sceneFrames.length, capturedFrameIndex + 1);
      markProjectDirtyInTab(targetPid, ticket.activeScope);

      const nextProjects = get().projects.map((proj) => {
        if (proj.id !== targetPid) return proj;
        return patchSceneById(proj, targetSid, (sc) => {
          const frames = [...sc.frames];
          const anchorIdx = anchorFrameId
            ? frames.findIndex((f) => f.id === anchorFrameId)
            : -1;
          const insIdx =
            anchorIdx >= 0
              ? anchorIdx + 1
              : Math.min(frames.length, capturedFrameIndex + 1);
          resolvedInsertAt = insIdx;
          frames.splice(insIdx, 0, newFrame);
          return {
            ...sc,
            frames,
            cameraKeyframes: shiftCameraKeyframesOnInsert(sc.cameraKeyframes, insIdx),
          };
        });
      });

      schedulePersist(nextProjects);
      const matched =
        newFrame.layers.find((l) => l.role === prevRole) ??
        newFrame.layers.find((l) => l.role === 'ink') ??
        newFrame.layers[0];

      const updatedProj = nextProjects.find((p) => p.id === targetPid);
      const stillOnTargetScene =
        ticket.isCurrentScene() &&
        get().activeProjectId === targetPid &&
        updatedProj?.activeSceneId === targetSid;

      set({
        projects: nextProjects,
        ...(stillOnTargetScene
          ? {
              activeFrameIndex: resolvedInsertAt,
              activeLayerId: matched.id,
              autoSwitchedLayer: null,
            }
          : {}),
      });
    } catch (err) {
      if (err instanceof StorageQuotaError) {
        get().notify(translate(get().locale, 'storageQuotaExceededDesc'), 'error');
      }
    }
  },

  addImportedPaperFrames: async (items) => {
    try {
      if (!items || items.length === 0) return;
      const pid = get().activeProjectId;
      let targetProject = get().projects.find((x) => x.id === pid);
      if (!targetProject) {
        targetProject = get().createProject(
          translate(get().locale, 'storePaperAnimName'),
          '16:9',
          12
        );
      }

      const ticket = scopeEpochGuard.issueTicket('nav');
      const targetPid = targetProject.id;
      const targetSid = normalizeProject(targetProject).activeSceneId;

      const newFrames = await withTransientBlobLease(
        async (lease) => {
          const built: CelFrame[] = [];
          for (const item of items) {
            if (!ticket.isCurrentScope()) {
              throw new StaleScopeEpochError(
                ticket.activeScope,
                ticket.authEpoch,
                scopeEpochGuard.getSnapshot().activeScope,
                scopeEpochGuard.getSnapshot().authEpoch
              );
            }
            const paperBlobKey = await lease.saveLeasedBlob(item.blob);
            const thumbKey = await lease.saveLeasedBlob(item.thumbBlob);
            const origKey = item.paperOriginalBlob
              ? await lease.saveLeasedBlob(item.paperOriginalBlob)
              : null;

            built.push({
              id: makeId('frm'),
              hold: 1,
              thumbKey,
              paperOriginalBlobKey: origKey,
              note: 'Kağıt taraması',
              cameraShake: 0,
              layers: [
                {
                  id: makeId('lyr'),
                  name: 'Boya',
                  role: 'color',
                  visible: true,
                  locked: false,
                  opacity: 1,
                  blendMode: 'source-over',
                  blobKey: null,
                },
                {
                  id: makeId('lyr'),
                  name: 'Kağıt Mürekkebi',
                  role: 'ink',
                  visible: true,
                  locked: false,
                  opacity: 1,
                  blendMode: item.transparentBg ? 'source-over' : 'multiply',
                  blobKey: paperBlobKey,
                },
              ],
            });
          }

          if (!ticket.isCurrentScope()) {
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          lease.commit();
          return built;
        },
        { scope: ticket.activeScope, rollbackOnError: true }
      );

      if (!ticket.isCurrentScope()) return;

      // U5-04 Fix: Read LIVE `sc.frames` (never stale `targetProject.frames`!) and never hijack `activeProjectId` if user navigated away!
      let jumpIndex = 0;
      let targetFrame: CelFrame = newFrames[0];
      markProjectDirtyInTab(targetPid, ticket.activeScope);

      const nextProjects = get().projects.map((proj) => {
        if (proj.id !== targetPid) return proj;
        return patchSceneById(proj, targetSid, (sc) => {
          const isSingleBlank =
            sc.frames.length === 1 &&
            sc.frames[0].layers.every((l) => !l.blobKey) &&
            !sc.frames[0].note;
          const mergedFrames = isSingleBlank ? newFrames : [...sc.frames, ...newFrames];
          jumpIndex = isSingleBlank ? 0 : sc.frames.length;
          targetFrame = mergedFrames[jumpIndex] ?? newFrames[0];
          return { ...sc, frames: mergedFrames };
        });
      });

      schedulePersist(nextProjects);
      const colorLayer =
        targetFrame.layers.find((l) => l.role === 'color') ?? targetFrame.layers[0];
      const shouldUpdateFocus =
        ticket.isCurrentNav() && get().activeProjectId === targetPid;

      set({
        projects: nextProjects,
        ...(shouldUpdateFocus
          ? {
              activeProjectId: targetPid,
              activeFrameIndex: jumpIndex,
              activeLayerId: colorLayer.id,
            }
          : {}),
      });
    } catch (err) {
      if (err instanceof StorageQuotaError) {
        get().notify(translate(get().locale, 'storageQuotaExceededDesc'), 'error');
      }
    }
  },

  deleteFrame: (index, opts) => {
    const adjustLoopRangeOnDelete = (
      range: { start: number; end: number } | null,
      deletedIndex: number,
      nextFrameCount: number
    ): { start: number; end: number } | null => {
      if (!range || nextFrameCount <= 1) return null;
      const s = Math.min(range.start, range.end);
      const e = Math.max(range.start, range.end);
      if (deletedIndex === s && deletedIndex === e) return null;
      let nextStart = s;
      let nextEnd = e;
      if (deletedIndex < s) {
        nextStart = s - 1;
        nextEnd = e - 1;
      } else if (deletedIndex >= s && deletedIndex <= e) {
        nextEnd = e - 1;
      }
      nextStart = Math.max(0, Math.min(nextFrameCount - 1, nextStart));
      nextEnd = Math.max(0, Math.min(nextFrameCount - 1, nextEnd));
      return nextEnd < nextStart ? null : { start: nextStart, end: nextEnd };
    };

    const executeDelete = (
      targetPid: string,
      targetSceneId: string,
      targetFrameId: string | null,
      cleanSnapshot?: CelFrame
    ) => {
      const liveProj = get().projects.find((x) => x.id === targetPid);
      if (!liveProj) return;
      const norm = normalizeProject(liveProj);
      if (norm.activeSceneId !== targetSceneId) return;
      const resolvedIdx =
        targetFrameId !== null ? norm.frames.findIndex((f) => f.id === targetFrameId) : index;
      const finalIdx = resolvedIdx >= 0 ? resolvedIdx : index;
      if (norm.frames.length <= 1 || finalIdx < 0 || finalIdx >= norm.frames.length) return;

      markProjectDirtyInTab(targetPid);
      const deletedFrame = cleanSnapshot ?? norm.frames[finalIdx];
      const curActiveIdx = Math.max(0, Math.min(norm.frames.length - 1, get().activeFrameIndex));
      const prevFrame = norm.frames[curActiveIdx];
      const prevRole = prevFrame?.layers.find((l) => l.id === get().activeLayerId)?.role ?? 'ink';

      const nextFrames = norm.frames.filter((_, i) => i !== finalIdx);
      let nextIdx = curActiveIdx;
      if (curActiveIdx === finalIdx) {
        nextIdx = Math.min(finalIdx, nextFrames.length - 1);
      } else if (curActiveIdx > finalIdx) {
        nextIdx = curActiveIdx - 1;
      }
      nextIdx = Math.max(0, Math.min(nextFrames.length - 1, nextIdx));

      const nextProjects = get().projects.map((proj) =>
        proj.id === targetPid
          ? patchSceneById(proj, targetSceneId, (sc) => ({
              ...sc,
              frames: nextFrames,
              cameraKeyframes: shiftCameraKeyframesOnDelete(sc.cameraKeyframes, finalIdx),
            }))
          : proj
      );
      schedulePersist(nextProjects);
      const matched =
        nextFrames[nextIdx].layers.find((l) => l.role === prevRole) ??
        nextFrames[nextIdx].layers.find((l) => l.role === 'ink') ??
        nextFrames[nextIdx].layers[0];
      set({
        projects: nextProjects,
        activeFrameIndex: nextIdx,
        activeLayerId: matched.id,
        autoSwitchedLayer: null,
        loopRange: adjustLoopRangeOnDelete(get().loopRange, finalIdx, nextFrames.length),
        lastDeletedFrame: {
          projectId: norm.id,
          sceneId: norm.activeSceneId!,
          index: finalIdx,
          frame: deletedFrame,
        },
      });
    };

    const pid = get().activeProjectId;
    const p = get().projects.find((x) => x.id === pid);
    if (!p || !pid) return;
    const normEntry = normalizeProject(p);
    if (normEntry.frames.length <= 1 || index < 0 || index >= normEntry.frames.length) return;
    const targetSceneId = normEntry.activeSceneId!;
    const targetFrameId = normEntry.frames[index]?.id ?? null;

    if (opts?.cleanFrameSnapshot || (!registeredCanvasFlusher && !inFlightCanvasFlush)) {
      executeDelete(pid, targetSceneId, targetFrameId, opts?.cleanFrameSnapshot);
      return;
    }

    const ticket = scopeEpochGuard.issueTicket('scene');
    return flushActiveCanvasNow()
      .catch(() => ({ ok: false }))
      .then(() => {
        if (!ticket.isCurrentScene()) return;
        executeDelete(pid, targetSceneId, targetFrameId);
      });
  },

  undoDeleteFrame: () => {
    const entry = get().lastDeletedFrame;
    if (!entry) return;
    const curPid = get().activeProjectId;
    const p = get().projects.find((x) => x.id === entry.projectId);
    if (!p) {
      set({ lastDeletedFrame: null });
      return;
    }
    const norm = normalizeProject(p);
    const targetScene = (norm.scenes ?? []).find((sc) => sc.id === entry.sceneId);
    if (!targetScene) {
      // Target scene no longer exists -> abort honestly without mutating another scene or claiming restore!
      set({ lastDeletedFrame: null });
      return;
    }
    if (curPid !== entry.projectId) {
      return;
    }

    const switchingScenes = norm.activeSceneId !== entry.sceneId;
    if (switchingScenes) {
      scopeEpochGuard.advanceScene();
    }
    scheduleSerializedCanvasFlush();
    markProjectDirtyInTab(entry.projectId);

    const prevFrame = switchingScenes
      ? targetScene.frames[0]
      : norm.frames[get().activeFrameIndex];
    const prevRole = prevFrame?.layers.find((l) => l.id === get().activeLayerId)?.role ?? 'ink';

    let restoredIndex = 0;
    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== entry.projectId) return proj;
      const baseProj = switchingScenes
        ? {
            ...norm,
            activeSceneId: targetScene.id,
            frames: targetScene.frames,
            backgroundBlobKey: targetScene.backgroundBlobKey ?? null,
            backgroundParallax: targetScene.backgroundParallax ?? 0.35,
            cameraKeyframes: targetScene.cameraKeyframes ?? [],
            atmosphere: targetScene.atmosphere ?? 'none',
          }
        : norm;
      return patchSceneById(baseProj, entry.sceneId, (sc) => {
        const insertAt = Math.max(0, Math.min(sc.frames.length, entry.index));
        restoredIndex = insertAt;
        const frames = [...sc.frames];
        frames.splice(insertAt, 0, entry.frame);
        return {
          ...sc,
          frames,
          cameraKeyframes: shiftCameraKeyframesOnInsert(sc.cameraKeyframes, insertAt),
        };
      });
    });

    schedulePersist(nextProjects);
    const updatedProj = nextProjects.find((x) => x.id === entry.projectId);
    const restoredScene = updatedProj?.scenes?.find((s) => s.id === entry.sceneId);
    const restoredFrame = restoredScene?.frames[restoredIndex] ?? entry.frame;
    const matched =
      restoredFrame.layers.find((l) => l.role === prevRole) ??
      restoredFrame.layers.find((l) => l.role === 'ink') ??
      restoredFrame.layers[0];
    const curLoop = get().loopRange;
    const nextLoop = switchingScenes
      ? null
      : curLoop && restoredIndex <= Math.max(curLoop.start, curLoop.end)
        ? {
            start: restoredIndex <= curLoop.start ? curLoop.start + 1 : curLoop.start,
            end: curLoop.end + 1,
          }
        : curLoop;
    set({
      projects: nextProjects,
      activeFrameIndex: restoredIndex,
      activeLayerId: matched?.id ?? null,
      autoSwitchedLayer: null,
      loopRange: nextLoop,
      lastDeletedFrame: null,
      ...(switchingScenes ? { isPlaying: false, playbackFrameIndex: null } : {}),
    });
    get().notify(translate(get().locale, 'xsheetFrameRestoredToast'), 'info');
  },

  setFrameHold: (index, hold) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const clamped = Math.max(1, Math.min(24, Math.round(hold)));
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({
            ...sc,
            frames: sc.frames.map((f, i) => (i === index ? { ...f, hold: clamped } : f)),
          }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  updateFrameNote: (index, note) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({
            ...sc,
            frames: sc.frames.map((f, i) => (i === index ? { ...f, note } : f)),
          }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  moveFrame: (fromIndex, toIndex) => {
    scheduleSerializedCanvasFlush();
    const pid = get().activeProjectId;
    const p = get().projects.find((x) => x.id === pid);
    if (!p || !pid || fromIndex === toIndex) return;
    if (fromIndex < 0 || fromIndex >= p.frames.length || toIndex < 0 || toIndex >= p.frames.length) {
      return;
    }
    markProjectDirtyInTab(pid);

    const prevFrame = p.frames[get().activeFrameIndex];
    const prevRole = prevFrame?.layers.find((l) => l.id === get().activeLayerId)?.role ?? 'ink';

    const nextFrames = [...p.frames];
    const [moved] = nextFrames.splice(fromIndex, 1);
    nextFrames.splice(toIndex, 0, moved);

    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({
            ...sc,
            frames: nextFrames,
            cameraKeyframes: shiftCameraKeyframesOnMove(sc.cameraKeyframes, fromIndex, toIndex),
          }))
        : proj
    );
    schedulePersist(nextProjects);
    const targetFrame = nextFrames[toIndex];
    const matched =
      targetFrame.layers.find((l) => l.role === prevRole) ??
      targetFrame.layers.find((l) => l.role === 'ink') ??
      targetFrame.layers[0];
    set({
      projects: nextProjects,
      activeFrameIndex: toIndex,
      activeLayerId: matched?.id ?? null,
      autoSwitchedLayer: null,
    });
  },

  updateLayerBlobAndThumb: (
    frameId,
    layerId,
    layerBlobKey,
    thumbKey,
    targetProjectId,
    targetSceneId
  ) => {
    const pid = targetProjectId ?? get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const patchFrameList = (frames: CelFrame[]) =>
      frames.map((f) =>
        f.id !== frameId
          ? f
          : {
              ...f,
              thumbKey,
              layers: f.layers.map((l) => (l.id === layerId ? { ...l, blobKey: layerBlobKey } : l)),
            }
      );

    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      const norm = normalizeProject(proj);
      const scenes = (norm.scenes ?? []).map((sc) => {
        if (targetSceneId && sc.id !== targetSceneId) return sc;
        return { ...sc, frames: patchFrameList(sc.frames) };
      });
      const active = scenes.find((s) => s.id === norm.activeSceneId) ?? scenes[0];
      return {
        ...norm,
        isUntouchedStarterDemo: false,
        scenes,
        frames: active.frames,
        updatedAt: nextMonotonicIso(norm.updatedAt),
      };
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  addLayerToCurrentFrame: (name, role) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const fIdx = get().activeFrameIndex;
    const newLayer: CelLayer = {
      id: makeId('lyr'),
      name,
      role,
      visible: true,
      locked: false,
      opacity: role === 'rough' ? 0.75 : 1,
      blendMode: role === 'ink' ? 'multiply' : 'source-over',
      blobKey: null,
    };
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? patchActiveScene(proj, (sc) => ({
            ...sc,
            frames: sc.frames.map((f, i) =>
              i === fIdx ? { ...f, layers: [...f.layers, newLayer] } : f
            ),
          }))
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects, activeLayerId: newLayer.id, autoSwitchedLayer: null });
  },

  updateLayerInCurrentFrame: (layerId, patch) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const fIdx = get().activeFrameIndex;
    let changedVisuals = false;
    let targetFrameId: string | null = null;
    let targetSceneId: string | undefined;

    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      targetSceneId = proj.activeSceneId;
      return patchActiveScene(proj, (sc) => ({
        ...sc,
        frames: sc.frames.map((f, i) => {
          if (i !== fIdx) return f;
          targetFrameId = f.id;
          if (
            patch.visible !== undefined ||
            patch.opacity !== undefined ||
            patch.blendMode !== undefined
          ) {
            changedVisuals = true;
          }
          return {
            ...f,
            layers: f.layers.map((l) => (l.id === layerId ? { ...l, ...patch } : l)),
          };
        }),
      }));
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects });

    if (changedVisuals && pid && targetFrameId) {
      scheduleFrameThumbRefresh(pid, targetSceneId, targetFrameId, false);
    }
  },

  moveLayerInCurrentFrame: (layerId, direction) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const fIdx = get().activeFrameIndex;
    let targetFrameId: string | null = null;
    let targetSceneId: string | undefined;
    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      targetSceneId = proj.activeSceneId;
      return patchActiveScene(proj, (sc) => ({
        ...sc,
        frames: sc.frames.map((f, i) => {
          if (i !== fIdx) return f;
          const idx = f.layers.findIndex((l) => l.id === layerId);
          if (idx < 0) return f;
          const targetIdx = direction === 'up' ? idx + 1 : idx - 1;
          if (targetIdx < 0 || targetIdx >= f.layers.length) return f;
          targetFrameId = f.id;
          const nextLayers = [...f.layers];
          const [moved] = nextLayers.splice(idx, 1);
          nextLayers.splice(targetIdx, 0, moved);
          return { ...f, layers: nextLayers };
        }),
      }));
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects });

    if (pid && targetFrameId) {
      scheduleFrameThumbRefresh(pid, targetSceneId, targetFrameId, false);
    }
  },

  deleteLayerInCurrentFrame: (layerId) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const fIdx = get().activeFrameIndex;
    let nextActive: string | null = get().activeLayerId;
    let targetFrameId: string | null = null;
    let targetSceneId: string | undefined;

    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      targetSceneId = proj.activeSceneId;
      return patchActiveScene(proj, (sc) => ({
        ...sc,
        frames: sc.frames.map((f, i) => {
          if (i !== fIdx || f.layers.length <= 1) return f;
          targetFrameId = f.id;
          const remaining = f.layers.filter((l) => l.id !== layerId);
          if (nextActive === layerId) nextActive = remaining[remaining.length - 1].id;
          return { ...f, layers: remaining };
        }),
      }));
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects, activeLayerId: nextActive, autoSwitchedLayer: null });

    if (pid && targetFrameId) {
      scheduleFrameThumbRefresh(pid, targetSceneId, targetFrameId, false);
    }
  },

  upsertRig: (rig) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      const exists = proj.rigs.some((r) => r.id === rig.id);
      const rigs = exists ? proj.rigs.map((r) => (r.id === rig.id ? rig : r)) : [...proj.rigs, rig];
      return {
        ...proj,
        isUntouchedStarterDemo: false,
        rigs,
        updatedAt: new Date().toISOString(),
      };
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  deleteRig: (rigId) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...proj,
            isUntouchedStarterDemo: false,
            rigs: proj.rigs.filter((r) => r.id !== rigId),
            updatedAt: new Date().toISOString(),
          }
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  upsertMeshRig: (rig) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      const list = proj.meshRigs ?? [];
      const exists = list.some((r) => r.id === rig.id);
      const meshRigs = exists ? list.map((r) => (r.id === rig.id ? rig : r)) : [rig, ...list];
      return {
        ...proj,
        isUntouchedStarterDemo: false,
        meshRigs,
        updatedAt: new Date().toISOString(),
      };
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  deleteMeshRig: (rigId) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...proj,
            isUntouchedStarterDemo: false,
            meshRigs: (proj.meshRigs ?? []).filter((r) => r.id !== rigId),
            updatedAt: new Date().toISOString(),
          }
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  upsertCharacter3dModel: (model) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) => {
      if (proj.id !== pid) return proj;
      const list = proj.character3dModels ?? [];
      const exists = list.some((m) => m.id === model.id);
      const character3dModels = exists
        ? list.map((m) => (m.id === model.id ? model : m))
        : [model, ...list];
      return {
        ...proj,
        isUntouchedStarterDemo: false,
        character3dModels,
        updatedAt: nextMonotonicIso(proj.updatedAt),
      };
    });
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  bakeCanvasesToFrames: async (canvases, replace) => {
    try {
      const pid = get().activeProjectId;
      const rawProj = get().projects.find((x) => x.id === pid);
      if (!rawProj || !pid || canvases.length === 0) return;

      const normProj = normalizeProject(rawProj);
      const targetSid = normProj.activeSceneId;
      const ticket = scopeEpochGuard.issueTicket('nav');

      const newFrames = await withTransientBlobLease(
        async (lease) => {
          const built: CelFrame[] = [];
          const tw = 512;
          const th = Math.max(180, Math.round((normProj.height / normProj.width) * tw));
          const tc = document.createElement('canvas');
          tc.width = tw;
          tc.height = th;
          const tctx = tc.getContext('2d')!;

          try {
            for (let i = 0; i < canvases.length; i++) {
              if (!ticket.isCurrentScope()) {
                throw new StaleScopeEpochError(
                  ticket.activeScope,
                  ticket.authEpoch,
                  scopeEpochGuard.getSnapshot().activeScope,
                  scopeEpochGuard.getSnapshot().authEpoch
                );
              }

              const c = canvases[i];
              const pngBlob = await new Promise<Blob>((resolve, reject) =>
                c.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encode failed'))), 'image/png')
              );
              if (!ticket.isCurrentScope()) {
                throw new StaleScopeEpochError(
                  ticket.activeScope,
                  ticket.authEpoch,
                  scopeEpochGuard.getSnapshot().activeScope,
                  scopeEpochGuard.getSnapshot().authEpoch
                );
              }
              const inkKey = await lease.saveLeasedBlob(pngBlob);

              tctx.fillStyle = normProj.paperColor;
              tctx.fillRect(0, 0, tw, th);
              tctx.drawImage(c, 0, 0, tw, th);
              const thumbKey = await lease.saveLeasedBlob(await canvasToWebpOrJpegBlob(tc, 0.86));

              built.push({
                id: makeId('frm'),
                hold: 1,
                thumbKey,
                note: `Canlı Kukla #${i + 1}`,
                cameraShake: 0,
                layers: [
                  {
                    id: makeId('lyr'),
                    name: 'Kukla Katmanı',
                    role: 'paper',
                    visible: true,
                    locked: false,
                    opacity: 1,
                    blendMode: 'source-over',
                    blobKey: inkKey,
                  },
                  {
                    id: makeId('lyr'),
                    name: 'Üst Çizim (Efekt)',
                    role: 'ink',
                    visible: true,
                    locked: false,
                    opacity: 1,
                    blendMode: 'source-over',
                    blobKey: null,
                  },
                ],
              });
            }
          } finally {
            tc.width = 0;
            tc.height = 0;
          }

          if (!ticket.isCurrentScope()) {
            throw new StaleScopeEpochError(
              ticket.activeScope,
              ticket.authEpoch,
              scopeEpochGuard.getSnapshot().activeScope,
              scopeEpochGuard.getSnapshot().authEpoch
            );
          }

          lease.commit();
          return built;
        },
        { scope: ticket.activeScope, rollbackOnError: true }
      );

      if (!ticket.isCurrentScope()) return;

      // U5-03 Fix: Merge against LIVE `sc.frames` (preserving concurrent note/frame edits!)
      // and NEVER hijack `mode: 'draw'` if the user navigated away (`ticket.isCurrentNav() === false`)!
      let jumpIndex = 0;
      let targetFrame: CelFrame = newFrames[0];
      markProjectDirtyInTab(pid, ticket.activeScope);

      const nextProjects = get().projects.map((proj) => {
        if (proj.id !== pid) return proj;
        return patchSceneById(proj, targetSid, (sc) => {
          const nextFrames = replace ? newFrames : [...sc.frames, ...newFrames];
          jumpIndex = replace ? 0 : sc.frames.length;
          targetFrame = nextFrames[jumpIndex] ?? newFrames[0];
          return { ...sc, frames: nextFrames };
        });
      });

      schedulePersist(nextProjects);
      const ink =
        targetFrame.layers.find((l) => l.role === 'ink') ?? targetFrame.layers[0];

      if (ticket.isCurrentNav()) {
        triggerIdleWebGLTrimFor2DMode('draw');
        set({
          projects: nextProjects,
          activeProjectId: pid,
          activeFrameIndex: jumpIndex,
          activeLayerId: ink.id,
          mode: 'draw',
        });
      } else {
        set({ projects: nextProjects });
      }
    } catch (err) {
      if (err instanceof StorageQuotaError) {
        get().notify(translate(get().locale, 'storageQuotaExceededDesc'), 'error');
      }
    }
  },

  bakeRenderedShotToFrames: async (count, renderFrame, options) => {
    try {
      const pid = get().activeProjectId;
      const rawProj = get().projects.find((x) => x.id === pid);
      if (!rawProj || !pid || count <= 0) return 0;

      const normProj = normalizeProject(rawProj);
      const targetSid = normProj.activeSceneId;
      const ticket = scopeEpochGuard.issueTicket('nav');

      const locale = get().locale;
      const replace = options?.replace ?? false;
      const notePrefix = options?.notePrefix ?? translate(locale, 'storeFilmShotNotePrefix');
      const layerName = options?.layerName ?? translate(locale, 'filmLayerSceneName');
      const topLayerName =
        options?.topLayerName ?? translate(locale, 'filmLayerTopEffects');

      const newFrames = await withTransientBlobLease(
        async (lease) => {
          const workCanvas = document.createElement('canvas');
          workCanvas.width = normProj.width;
          workCanvas.height = normProj.height;
          const wctx = workCanvas.getContext('2d')!;

          const tw = 384;
          const th = Math.max(144, Math.round((normProj.height / normProj.width) * tw));
          const thumbCanvas = document.createElement('canvas');
          thumbCanvas.width = tw;
          thumbCanvas.height = th;
          const tctx = thumbCanvas.getContext('2d')!;

          const built: CelFrame[] = [];
          try {
            for (let i = 0; i < count; i++) {
              if (!ticket.isCurrentScope() || options?.signal?.aborted) {
                throw new DOMException('Bake cancelled', 'AbortError');
              }

              wctx.clearRect(0, 0, normProj.width, normProj.height);
              renderFrame(wctx, i, normProj.width, normProj.height);

              const frameBlob = await canvasToWebpOrJpegBlob(workCanvas, 0.92);
              if (!ticket.isCurrentScope() || options?.signal?.aborted) {
                throw new DOMException('Bake cancelled', 'AbortError');
              }
              const frameKey = await lease.saveLeasedBlob(frameBlob);

              tctx.fillStyle = normProj.paperColor;
              tctx.fillRect(0, 0, tw, th);
              tctx.drawImage(workCanvas, 0, 0, tw, th);
              const thumbKey = await lease.saveLeasedBlob(
                await canvasToWebpOrJpegBlob(thumbCanvas, 0.82)
              );

              built.push({
                id: makeId('frm'),
                hold: 1,
                thumbKey,
                note: `${notePrefix} · #${i + 1}`,
                cameraShake: 0,
                layers: [
                  {
                    id: makeId('lyr'),
                    name: layerName,
                    role: 'paper',
                    visible: true,
                    locked: false,
                    opacity: 1,
                    blendMode: 'source-over',
                    blobKey: frameKey,
                  },
                  {
                    id: makeId('lyr'),
                    name: topLayerName,
                    role: 'ink',
                    visible: true,
                    locked: false,
                    opacity: 1,
                    blendMode: 'source-over',
                    blobKey: null,
                  },
                ],
              });

              options?.onProgress?.(i + 1, count);
              await new Promise<void>((resolve) => setTimeout(resolve, 0));
            }
          } finally {
            workCanvas.width = 0;
            workCanvas.height = 0;
            thumbCanvas.width = 0;
            thumbCanvas.height = 0;
          }

          if (!ticket.isCurrentScope() || options?.signal?.aborted) {
            throw new DOMException('Bake cancelled', 'AbortError');
          }

          lease.commit();
          return built;
        },
        { scope: ticket.activeScope, rollbackOnError: true }
      );

      if (!ticket.isCurrentScope()) return 0;
      const latestP = get().projects.find((x) => x.id === pid);
      if (!latestP) return 0;

      // U5-02 Fix: Merge against LIVE `sc.frames` and NEVER hijack `mode: 'draw'` if user navigated away!
      let jumpIndex = 0;
      let targetFrame: CelFrame = newFrames[0];
      markProjectDirtyInTab(pid, ticket.activeScope);

      const nextProjects = get().projects.map((proj) => {
        if (proj.id !== pid) return proj;
        return patchSceneById(proj, targetSid, (sc) => {
          const nextFrames = replace ? newFrames : [...sc.frames, ...newFrames];
          jumpIndex = replace ? 0 : sc.frames.length;
          targetFrame = nextFrames[jumpIndex] ?? newFrames[0];
          return { ...sc, frames: nextFrames };
        });
      });

      schedulePersist(nextProjects);
      const ink =
        targetFrame.layers.find((l) => l.role === 'ink') ?? targetFrame.layers[0];

      if (ticket.isCurrentNav()) {
        triggerIdleWebGLTrimFor2DMode('draw');
        set({
          projects: nextProjects,
          activeProjectId: pid,
          activeFrameIndex: jumpIndex,
          activeLayerId: ink.id,
          filmExportOpen: false,
          mode: 'draw',
        });
      } else {
        set({
          projects: nextProjects,
          filmExportOpen: false,
        });
      }
      return newFrames.length;
    } catch (err) {
      if (err instanceof StorageQuotaError) {
        get().notify(translate(get().locale, 'storageQuotaExceededDesc'), 'error');
      }
      return 0;
    }
  },

  setAudioTrack: (audio) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...proj,
            isUntouchedStarterDemo: false,
            audio,
            updatedAt: new Date().toISOString(),
          }
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  updateAudioTrack: (patch) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid && proj.audio
        ? {
            ...proj,
            isUntouchedStarterDemo: false,
            audio: { ...proj.audio, ...patch },
            updatedAt: new Date().toISOString(),
          }
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  addReference: (item) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...proj,
            isUntouchedStarterDemo: false,
            references: [...proj.references, item],
            updatedAt: new Date().toISOString(),
          }
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },

  deleteReference: (id) => {
    const pid = get().activeProjectId;
    if (pid) markProjectDirtyInTab(pid);
    const nextProjects = get().projects.map((proj) =>
      proj.id === pid
        ? {
            ...proj,
            isUntouchedStarterDemo: false,
            references: proj.references.filter((r) => r.id !== id),
            updatedAt: new Date().toISOString(),
          }
        : proj
    );
    schedulePersist(nextProjects);
    set({ projects: nextProjects });
  },
  };
});

registerStudioLocaleHook(() => useStudioStore((s) => s.locale));

// Keep Store `storageHealth` reactive to `db.ts` RAM-mirror / quota / quarantine events (`Tarjan SCC = 0` upward subscription)
subscribeStorageHealth((snapshot) => {
  const prev = useStudioStore.getState().storageHealth;
  const resetDismissed =
    prev.mode === 'idb' && snapshot.mode === 'memory-fallback'
      ? { storageBannerDismissed: false }
      : {};
  useStudioStore.setState({
    storageHealth: snapshot,
    ...resetDismissed,
  });
});

// Purge transient Store / GPU / runtime caches whenever `clearSessionSecretsOnly` or `clearAllLocalStudioData` fires
scopeEpochGuard.registerSessionPurgeHook((prevScope, nextScope) => {
  _thumbRenderSeq.clear();
  cancelPendingPersistenceTimers();
  timelapseRecorder.setProject(null);

  void import('../engine/webglSkinnedRenderer')
    .then((m) => {
      const mod = m as {
        shrinkWebGLMasterBuffersFor2DMode?: () => void;
        trimWebGLIdleBuffers?: (maxAgeFrames?: number) => void;
      };
      mod.shrinkWebGLMasterBuffersFor2DMode?.();
      mod.trimWebGLIdleBuffers?.(0);
    })
    .catch(() => {});

  void import('../engine/viewRigBlender')
    .then((m) => m.disposeMasterRigRuntimeCache?.())
    .catch(() => {});

  void import('../engine/characterIntakeEngine')
    .then((m) => m.disposeCharacterIntakeCaches?.())
    .catch(() => {});

  // If `clearAllLocalStudioData()` or direct guest wipe ran, seal logout unconditionally regardless of `curState.cloudUser` (`VETO-S2-10`)
  if (nextScope === 'guest' && !_inExplicitAuthTransition) {
    markSessionUnsealedOnLocalWipe();
  }
  const curState = useStudioStore.getState();
  if (nextScope === 'guest' && !_inExplicitAuthTransition && curState.cloudUser) {
    useStudioStore.setState({
      cloudUser: null,
      cloudSyncStatus: 'guest',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      signOutGuardOpen: false,
      oauthLinkPrompt: null,
      activeMasterRig: null,
      lastDeletedFrame: null,
    });
    publishTabSyncMessage({
      type: 'AUTH_SCOPE_CHANGED',
      prevScope,
      nextScope: 'guest',
      userId: null,
      reason: 'kvkk_cleared',
    });
  } else {
    useStudioStore.setState({
      activeMasterRig: null,
      lastDeletedFrame: null,
    });
  }
});

scopeEpochGuard.registerCanvasPurgeHook(() => {
  _thumbRenderSeq.clear();
});

// Register cross-tab flush responder (`REQUEST_TABS_FLUSH` -> `TAB_FLUSH_ACK`, `VETO-S1-07`)
registerTabFlushResponder(async ({ scope }) => {
  if (toUserVaultScope(scope) !== getActiveStorageScope()) {
    return { flushed: true, hasUnsyncedCanvas: false, busyProjectId: null, busyFrameId: null };
  }
  const activity = isCanvasDirtyOrDrawing();
  const flushRes = await flushActiveCanvasNow({ timeoutMs: 180 });
  await flushPendingPersistBeforeTransition();
  const health = getStorageHealth(scope);
  return {
    flushed: flushRes.ok,
    hasUnsyncedCanvas: !flushRes.ok || Boolean(health.unsavedRamMirrorActive),
    busyProjectId: activity.projectId,
    busyFrameId: activity.frameId,
  };
});

// Subscribe to cross-tab auth & project mutations (`VETO-S1-06`, `VETO-S1-07`, `VETO-S2-12`)
subscribeTabSync((msg) => {
  if (msg.type === 'AUTH_SCOPE_CHANGED') {
    const curScope = getActiveStorageScope();
    if (msg.nextScope === curScope) return;

    void (async () => {
      cancelPendingPersistenceTimers();
      ++_exportReqToken;
      scopeEpochGuard.advanceAuthScope(msg.nextScope);

      if (msg.nextScope === 'guest') {
        const memoScopeToClear =
          msg.prevScope !== 'guest'
            ? msg.prevScope
            : curScope !== 'guest'
              ? curScope
              : undefined;
        if (memoScopeToClear) {
          resetCloudSyncMemo(memoScopeToClear);
        }
        _inExplicitAuthTransition = true;
        try {
          await clearSessionSecretsOnly({ nextScope: 'guest' });
        } finally {
          _inExplicitAuthTransition = false;
        }
        setActiveStorageScope('guest');

        let guestProjects = (await loadAllProjectsForScope('guest')).map(normalizeProject);
        if (guestProjects.length === 0) {
          guestProjects = [normalizeProject(createStarterFlipbookShellProject())];
        }
        _lastSyncedTabDigest = computeProjectsDigest(guestProjects);
        const first = guestProjects[0];
        const inkLayer =
          first?.frames[0]?.layers.find((l) => l.role === 'ink') ??
          first?.frames[0]?.layers[0] ??
          null;
        timelapseRecorder.setProject(first?.id ?? null);
        triggerIdleWebGLTrimFor2DMode('desk');

        useStudioStore.setState({
          cloudUser: null,
          cloudSyncStatus: 'guest',
          cloudSyncErrorKey: null,
          cloudSyncErrorMessage: null,
          cloudLastSyncedAt: null,
          cloudBlobBytes: 0,
          guestImportableCount: 0,
          signOutGuardOpen: false,
          oauthLinkPrompt: null,
          accountModalOpen: false,
          exportOpen: false,
          filmExportOpen: false,
          puppetExportOpen: false,
          exportPrewarming: false,
          activeTourMode: null,
          activeMasterRig: null,
          lastDeletedFrame: null,
          mode: 'desk',
          projects: guestProjects,
          activeProjectId: first?.id ?? null,
          activeFrameIndex: 0,
          activeLayerId: inkLayer?.id ?? null,
          storageHealth: getStorageHealth('guest'),
          isPlaying: false,
          playbackFrameIndex: null,
        });

        const loc = useStudioStore.getState().locale;
        useStudioStore.getState().notify(translate(loc, 'cloudMultiTabSwitchedToast'), 'info');
      } else {
        // Sibling tab signed into an account -> adopt the authenticated session without rebroadcasting
        await clearSessionSecretsOnly({ nextScope: msg.nextScope });
        const me = await fetchAuthMe({ isOAuthCallback: true });
        if (me.user && me.user.id === msg.nextScope) {
          _suppressNextAuthBroadcast = true;
          try {
            await useStudioStore.getState().completeCloudSignIn(me.user, me.googleEnabled);
          } finally {
            _suppressNextAuthBroadcast = false;
          }
          const loc = useStudioStore.getState().locale;
          useStudioStore.getState().notify(translate(loc, 'cloudMultiTabSwitchedToast'), 'info');
        }
      }
    })().catch(() => {});
    return;
  }

  if (msg.type === 'PROJECTS_UPDATED' || msg.type === 'PROJECT_DELETED') {
    const curScope = getActiveStorageScope();
    if (toUserVaultScope(msg.scope) !== curScope) return;
    if (msg.type === 'PROJECTS_UPDATED' && msg.digest === _lastSyncedTabDigest) return;

    void (async () => {
      const diskProjects = await loadAllProjectsForScope(curScope);
      if (getActiveStorageScope() !== curScope) return;

      const filteredDisk =
        msg.type === 'PROJECT_DELETED'
          ? diskProjects.filter((p) => p.id !== msg.projectId)
          : diskProjects;

      const nextDigest = computeProjectsDigest(filteredDisk);
      const curState = useStudioStore.getState();
      if (nextDigest === computeProjectsDigest(curState.projects)) {
        _lastSyncedTabDigest = nextDigest;
        return;
      }

      _applyingExternalTabSync = true;
      try {
        const activity = isCanvasDirtyOrDrawing();
        let merged = mergeIncomingTabProjectsSafely(curState.projects, filteredDisk, activity);
        if (merged.length === 0) {
          merged = [normalizeProject(createStarterFlipbookShellProject())];
        }
        _lastSyncedTabDigest = computeProjectsDigest(merged);

        const activeExists = merged.find((p) => p.id === curState.activeProjectId);
        const resolvedActive = activeExists ?? merged[0] ?? null;
        const clampedFrameIdx = resolvedActive
          ? Math.max(0, Math.min(resolvedActive.frames.length - 1, curState.activeFrameIndex))
          : 0;
        const activeFrame = resolvedActive?.frames[clampedFrameIdx];
        const layerStillExists = activeFrame?.layers.some((l) => l.id === curState.activeLayerId);
        const fallbackLayer =
          activeFrame?.layers.find((l) => l.role === 'ink') ?? activeFrame?.layers[0] ?? null;

        useStudioStore.setState({
          projects: merged,
          activeProjectId: resolvedActive?.id ?? null,
          activeFrameIndex: activeExists ? clampedFrameIdx : 0,
          activeLayerId:
            activeExists && layerStillExists
              ? curState.activeLayerId
              : fallbackLayer?.id ?? null,
          ...(msg.type === 'PROJECT_DELETED' && curState.activeProjectId === msg.projectId
            ? { mode: 'desk' as StudioMode, isPlaying: false, playbackFrameIndex: null }
            : {}),
        });
      } finally {
        _applyingExternalTabSync = false;
      }
    })().catch(() => {});
  }
});

import { create } from 'zustand';
import {
  toUserVaultScope,
  type GoogleOAuthLinkPromptState,
  type InktropeActor,
  type StorageHealthSnapshot,
  type StudioLocale,
  type StudioTheme,
  type VaultScope,
} from '../types/studio';
import type {
  DrawingSourceKind,
  StrataEngineCapabilities,
  StrataEngineHealth,
  StrataSceneDraft,
} from '../engine-slot/types';
import { getStrataEngineSlot, subscribeStrataEngineSlot } from '../engine-slot';
import {
  clearGuestStorageAfterMigration,
  clearScopedStorage,
  clearSessionSecretsOnly,
  collectAllReferencedBlobKeys,
  drainRamMirrorToIdb,
  getActiveStorageScope,
  getStorageHealth,
  isActorDirtyLocally,
  loadAllActorsForScope,
  loadBlobForScope,
  loadGuestActorsOnly,
  loadGuestBlob,
  loadLocalTombstones,
  makeId,
  markActorDirtyInTab,
  recordLocalTombstone,
  requestPersistentStorage,
  saveAllActorsForScope,
  saveBlobForExactScope,
  setActiveStorageScope,
  StorageQuotaError,
  subscribeStorageHealth,
  sweepUnreferencedBlobs,
  withTransientBlobLease,
} from '../platform/db';
import {
  claimCleanGoogleOAuthAccount,
  confirmGoogleOAuthLinkExisting,
  deleteCloudAccount,
  deleteCloudActor,
  dismissGoogleOAuthLinkChallenge,
  fetchAuthMe,
  getRememberedGoogleEnabled,
  isActorSyncedInCloudMemo,
  logoutAccount,
  markSessionUnsealedOnLocalWipe,
  pushLocalChangesToCloud,
  resetCloudSyncMemo,
  syncUserVault,
  type CloudSyncStatus,
  type CloudUser,
} from '../platform/cloudSync';
import {
  scopeEpochGuard,
  StaleScopeEpochError,
  type ScopeEpochTicket,
} from '../platform/scopeEpochGuard';
import {
  computeProjectsDigest,
  publishTabSyncMessage,
  registerTabFlushResponder,
  requestOtherTabsFlush,
  subscribeTabSync,
  withCrossTabSyncLock,
} from '../platform/tabSyncChannel';
import {
  CANONICAL_UI_PREFS_KEY,
  migrateLegacyWebStorageOnce,
  readLegacyLocaleFallback,
} from '../platform/legacyStorageMigration';
import {
  applyDocumentLocale,
  registerStudioLocaleHook,
  translate,
  translateFmt,
  type TranslationKey,
} from '../i18n/translations';
import {
  decodeValidatedImageToCanvas,
  DEFAULT_CLOUD_SAFE_MAX_BYTES,
  encodeCanvasToCloudSafeBlob,
  isMediaIntakeAbortError,
  mediaErrorToTranslationKey,
  releaseCanvasMemory,
  sniffAndValidateImageHeader,
} from '../platform/mediaIntakeGate';
import {
  getSampleHeroAssetUrl,
  SAMPLE_HERO_NAME_EN,
  SAMPLE_HERO_NAME_TR,
} from '../platform/sampleHeroAsset';
import {
  createDefaultGateStates,
  createDefaultSceneDraft,
  collectActorBlobKeys,
  sanitizeRasterDataUrl,
} from '../platform/actorSchemaValidator';
import {
  decodeAudioBlobSafely,
  DEFAULT_MAX_AUDIO_BLOB_BYTES,
  DEFAULT_MAX_AUDIO_DURATION_SEC,
  sniffAndValidateAudioBlob,
} from '../platform/mediaAudioGate';
import {
  publishActorShowcaseShare,
} from '../platform/shareCodec';

export type AppSurface = 'showcase' | 'cast' | 'studio' | 'share';
export type LegalTab = 'privacy' | 'terms' | 'storage';

export interface ToastNotice {
  id: string;
  message: string;
  tone: 'ok' | 'error' | 'info';
}

export interface SignOutAccountOptions {
  forceDiscard?: boolean;
  checkUnsynced?: boolean;
}

interface UiPrefs {
  theme: StudioTheme;
  locale: StudioLocale;
}

let persistTimer: ReturnType<typeof setTimeout> | null = null;
let pendingPersistTicket: ScopeEpochTicket | null = null;
let cloudSyncTimer: ReturnType<typeof setTimeout> | null = null;
let toastTimer: ReturnType<typeof setTimeout> | null = null;
let _activeBootRunId = 0;
let _activeEngineHealthRunId = 0;
let _applyingExternalTabSync = false;
let _lastSyncedTabDigest = '';
let _tabSyncUnsub: (() => void) | null = null;
let _tabFlushUnsub: (() => void) | null = null;
let _storageHealthUnsub: (() => void) | null = null;

function loadUiPrefs(): UiPrefs {
  const migration = migrateLegacyWebStorageOnce();
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(CANONICAL_UI_PREFS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<UiPrefs>;
        return {
          theme: parsed.theme === 'paper' ? 'paper' : 'cinema',
          locale: parsed.locale === 'en' ? 'en' : 'tr',
        };
      }
    }
  } catch {
    // ignore restricted storage
  }
  const fallbackLocale = migration.migratedLocale ?? readLegacyLocaleFallback() ?? 'tr';
  return { theme: 'cinema', locale: fallbackLocale };
}

function saveUiPrefs(prefs: UiPrefs): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(CANONICAL_UI_PREFS_KEY, JSON.stringify(prefs));
    }
  } catch {
    // ignore restricted storage
  }
}

function applyDocumentTheme(theme: StudioTheme): void {
  if (typeof document === 'undefined') return;
  try {
    document.documentElement.setAttribute('data-theme', theme);
  } catch {
    // ignore
  }
}

function nextMonotonicIso(prevIso?: string): string {
  const nowMs = Date.now();
  const prevMs = prevIso ? Date.parse(prevIso) : NaN;
  const targetMs = Number.isFinite(prevMs) && prevMs >= nowMs ? prevMs + 1 : nowMs;
  return new Date(targetMs).toISOString();
}

function broadcastActorsUpdatedIfChanged(scope: VaultScope, actors: InktropeActor[]): void {
  if (_applyingExternalTabSync) return;
  const digest = computeProjectsDigest(actors);
  if (digest === _lastSyncedTabDigest) return;
  _lastSyncedTabDigest = digest;
  publishTabSyncMessage({
    type: 'PROJECTS_UPDATED',
    scope,
    digest,
    updatedProjectIds: actors.map((a) => a.id),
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

        const liveActors = useStudioStore.getState().actors;
        const pushRes = await pushLocalChangesToCloud(uid, liveActors, {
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

function schedulePersist(hintActors?: InktropeActor[]): void {
  if (_applyingExternalTabSync) return;

  const ticket = scopeEpochGuard.issueTicket('scope');
  pendingPersistTicket = ticket;

  const prevById = new Map(useStudioStore.getState().actors.map((a) => [a.id, a.updatedAt]));
  if (hintActors) {
    for (const a of hintActors) {
      if (!prevById.has(a.id) || prevById.get(a.id) !== a.updatedAt) {
        markActorDirtyInTab(a.id, ticket.activeScope);
      }
    }
  } else {
    const activeAid = useStudioStore.getState().activeActorId;
    if (activeAid) markActorDirtyInTab(activeAid, ticket.activeScope);
  }

  if (persistTimer !== null) clearTimeout(persistTimer);
  persistTimer = setTimeout(() => {
    persistTimer = null;
    if (pendingPersistTicket === ticket) {
      pendingPersistTicket = null;
    }
    if (!ticket.isCurrentVault()) return;

    const liveActors = useStudioStore.getState().actors;
    void saveAllActorsForScope(ticket.activeScope, liveActors, {
      vaultGeneration: ticket.vaultGeneration,
    })
      .then(() => {
        if (!ticket.isCurrentVault()) return;
        broadcastActorsUpdatedIfChanged(ticket.activeScope, liveActors);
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

async function flushPendingPersistBeforeTransition(): Promise<void> {
  const ticket = pendingPersistTicket;
  if (persistTimer !== null) {
    clearTimeout(persistTimer);
    persistTimer = null;
  }
  pendingPersistTicket = null;
  if (!ticket || !ticket.isCurrentVault()) return;
  const liveActors = useStudioStore.getState().actors;
  try {
    await saveAllActorsForScope(ticket.activeScope, liveActors, {
      vaultGeneration: ticket.vaultGeneration,
    });
    broadcastActorsUpdatedIfChanged(ticket.activeScope, liveActors);
  } catch {
    // RAM mirror in db.ts preserves unsaved actors on failure
  }
}

export async function flushScheduledPersistNow(opts?: { timeoutMs?: number }): Promise<void> {
  const timeoutMs = Math.max(50, opts?.timeoutMs ?? 1_200);
  const runPersist = (): Promise<void> => {
    if (persistTimer !== null && pendingPersistTicket) {
      return flushPendingPersistBeforeTransition();
    }
    const scope = getActiveStorageScope();
    const snap = scopeEpochGuard.getSnapshot();
    return saveAllActorsForScope(scope, useStudioStore.getState().actors, {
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
    // ignore
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

export interface ActorShareResult {
  url: string;
  shareId: string | null;
  offlineFallback: boolean;
}

export interface AttachedSpeechAudioResult {
  audioBlobKey: string;
  durationSec: number;
  mime: string;
}

export interface StudioState {
  ready: boolean;
  actors: InktropeActor[];
  activeActorId: string | null;
  activeSurface: AppSurface;
  activeShareId: string | null;
  theme: StudioTheme;
  locale: StudioLocale;
  accountModalOpen: boolean;
  legalModalOpen: boolean;
  legalTab: LegalTab;
  signOutGuardOpen: boolean;
  oauthLinkPrompt: GoogleOAuthLinkPromptState | null;
  cloudUser: CloudUser | null;
  cloudSyncStatus: CloudSyncStatus;
  cloudSyncErrorKey: TranslationKey | null;
  cloudSyncErrorMessage: string | null;
  cloudLastSyncedAt: number | null;
  cloudBlobBytes: number;
  googleAuthEnabled: boolean;
  guestImportableCount: number;
  storageHealth: StorageHealthSnapshot;
  storageBannerDismissed: boolean;
  engineCapabilities: StrataEngineCapabilities;
  engineHealth: StrataEngineHealth | null;
  toast: ToastNotice | null;

  bootstrap: (opts?: { initialAuthParam?: string | null }) => Promise<void>;
  refreshEngineStatus: () => Promise<void>;
  setSurface: (surface: AppSurface, shareId?: string | null) => void;
  setActiveActor: (actorId: string | null) => void;
  openActorStudio: (actorId: string) => void;
  intakeDrawingFile: (
    file: Blob | File,
    sourceKind?: Exclude<DrawingSourceKind, 'sample'>,
    explicitName?: string
  ) => Promise<InktropeActor>;
  loadSampleActor: () => Promise<InktropeActor>;
  createActorFromBlob: (input: {
    name: string;
    sourceKind: InktropeActor['sourceKind'];
    blob: Blob;
    width: number;
    height: number;
  }) => Promise<InktropeActor>;
  addActor: (actor: InktropeActor) => void;
  renameActor: (actorId: string, name: string) => void;
  deleteActor: (actorId: string) => Promise<void>;
  updateActorSceneDraft: (actorId: string, patch: Partial<StrataSceneDraft>) => void;
  attachSceneSpeechAudio: (
    actorId: string,
    file: Blob | File
  ) => Promise<AttachedSpeechAudioResult>;
  shareActorShowcase: (actorId: string) => Promise<ActorShareResult>;
  exportVaultBackup: () => Promise<{ filename: string; actorCount: number }>;
  importVaultBackup: (file: File | Blob) => Promise<number>;
  setTheme: (theme: StudioTheme) => void;
  toggleTheme: () => void;
  setLocale: (locale: StudioLocale) => void;
  toggleLocale: () => void;
  openAccountModal: () => void;
  closeAccountModal: () => void;
  openLegal: (tab?: LegalTab) => void;
  closeLegal: () => void;
  closeSignOutGuard: () => void;
  hasUnsyncedCloudChanges: () => boolean;
  completeCloudSignIn: (user: CloudUser, googleEnabled: boolean) => Promise<void>;
  importGuestProjectsToAccount: () => Promise<number>;
  syncCloudNow: () => Promise<void>;
  signOutAccount: (opts?: SignOutAccountOptions) => Promise<{ blockedByUnsynced?: boolean }>;
  permanentlyDeleteAccount: () => Promise<void>;
  dismissOAuthLinkPrompt: () => void;
  submitOAuthLinkExistingPassword: (password: string) => Promise<void>;
  submitOAuthClaimCleanVault: () => Promise<void>;
  dismissStorageBanner: () => void;
  retryStoragePersistNow: () => Promise<void>;
  downloadEmergencyBackupZip: () => Promise<void>;
  notify: (message: string, tone?: ToastNotice['tone']) => void;
  clearToast: () => void;
}

const initialPrefs = loadUiPrefs();
applyDocumentLocale(initialPrefs.locale);
applyDocumentTheme(initialPrefs.theme);

async function commitNewActorBlobWithTicket(
  ticket: ScopeEpochTicket,
  get: () => StudioState,
  set: (partial: Partial<StudioState>) => void,
  input: {
    name: string;
    sourceKind: InktropeActor['sourceKind'];
    blob: Blob;
    width: number;
    height: number;
  }
): Promise<InktropeActor> {
  const scope = ticket.activeScope;
  ticket.assertCurrentScope();
  return await withTransientBlobLease(
    async (lease) => {
      const sourceBlobKey = await lease.saveLeasedBlob(input.blob);
      ticket.assertCurrentScope();
      const now = new Date().toISOString();
      const actor: InktropeActor = {
        id: makeId('act'),
        schemaVersion: 2,
        name: input.name.trim().slice(0, 120) || translate(get().locale, 'actorDefaultName'),
        sourceKind: input.sourceKind,
        sourceBlobKey,
        width: input.width,
        height: input.height,
        gateStates: createDefaultGateStates(),
        gate0: null,
        gate1: null,
        gate2: null,
        sceneDraft: createDefaultSceneDraft(),
        createdAt: now,
        updatedAt: now,
      };
      const nextActors = [actor, ...get().actors];
      markActorDirtyInTab(actor.id, scope);
      set({ actors: nextActors, activeActorId: actor.id });
      lease.commit();
      schedulePersist(nextActors);
      return actor;
    },
    { scope, rollbackOnError: true }
  );
}

export const useStudioStore = create<StudioState>((set, get) => ({
  ready: false,
  actors: [],
  activeActorId: null,
  activeSurface: 'showcase',
  activeShareId: null,
  theme: initialPrefs.theme,
  locale: initialPrefs.locale,
  accountModalOpen: false,
  legalModalOpen: false,
  legalTab: 'privacy',
  signOutGuardOpen: false,
  oauthLinkPrompt: null,
  cloudUser: null,
  cloudSyncStatus: 'guest',
  cloudSyncErrorKey: null,
  cloudSyncErrorMessage: null,
  cloudLastSyncedAt: null,
  cloudBlobBytes: 0,
  googleAuthEnabled: getRememberedGoogleEnabled(),
  guestImportableCount: 0,
  storageHealth: getStorageHealth('guest'),
  storageBannerDismissed: false,
  engineCapabilities: getStrataEngineSlot().getCapabilities(),
  engineHealth: null,
  toast: null,

  refreshEngineStatus: async () => {
    const runId = ++_activeEngineHealthRunId;
    const slot = getStrataEngineSlot();
    const capabilities = slot.getCapabilities();
    set({ engineCapabilities: capabilities });
    try {
      const health = await slot.getHealth();
      if (getStrataEngineSlot() !== slot || runId !== _activeEngineHealthRunId) return;
      set({ engineCapabilities: capabilities, engineHealth: health });
    } catch {
      if (getStrataEngineSlot() !== slot || runId !== _activeEngineHealthRunId) return;
      set({
        engineCapabilities: capabilities,
        engineHealth: {
          engineId: slot.engineId,
          version: slot.version,
          connectionState: 'degraded',
          checkedAt: new Date().toISOString(),
        },
      });
    }
  },

  bootstrap: async (opts) => {
    const bootRunId = ++_activeBootRunId;
    migrateLegacyWebStorageOnce();
    void get().refreshEngineStatus();

    if (!_storageHealthUnsub) {
      _storageHealthUnsub = subscribeStorageHealth((snap) => {
        set({ storageHealth: snap });
      });
    }

    if (!_tabSyncUnsub) {
      _tabSyncUnsub = subscribeTabSync((env) => {
        if (env.type === 'PROJECTS_UPDATED') {
          const curScope = getActiveStorageScope();
          if (toUserVaultScope(env.scope) !== curScope) return;
          if (env.digest === _lastSyncedTabDigest) return;
          _lastSyncedTabDigest = env.digest;
          _applyingExternalTabSync = true;
          void loadAllActorsForScope(curScope)
            .then((reloaded) => {
              const curActive = get().activeActorId;
              const nextActive =
                curActive && reloaded.some((a) => a.id === curActive)
                  ? curActive
                  : reloaded[0]?.id ?? null;
              set({ actors: reloaded, activeActorId: nextActive });
            })
            .finally(() => {
              _applyingExternalTabSync = false;
            });
        } else if (env.type === 'AUTH_SCOPE_CHANGED') {
          void get().bootstrap();
        }
      });
    }

    if (!_tabFlushUnsub) {
      _tabFlushUnsub = registerTabFlushResponder(async () => {
        await flushScheduledPersistNow();
        return { flushed: true, hasUnsyncedCanvas: false };
      });
    }

    void requestPersistentStorage();

    let effectiveAuthParam: string | null = opts?.initialAuthParam ?? null;
    if (
      effectiveAuthParam === null &&
      typeof window !== 'undefined' &&
      Boolean(window.location?.search)
    ) {
      try {
        effectiveAuthParam = new URLSearchParams(window.location.search).get('auth');
      } catch {
        effectiveAuthParam = null;
      }
    }
    const isOAuthCallback =
      effectiveAuthParam === 'ok' || effectiveAuthParam === 'link_prompt';
    const preserveOAuthLinkChallenge = effectiveAuthParam === 'link_prompt';

    const startAuthEpoch = scopeEpochGuard.getSnapshot().authEpoch;
    const authRes = await fetchAuthMe({
      isOAuthCallback,
      preserveOAuthLinkChallenge,
    });
    if (bootRunId !== _activeBootRunId) return;
    if (scopeEpochGuard.getSnapshot().authEpoch !== startAuthEpoch) return;

    const targetScope: VaultScope = authRes.user ? toUserVaultScope(authRes.user.id) : 'guest';
    const currentScope = getActiveStorageScope();
    const scopeChanged = targetScope !== currentScope;

    if (scopeChanged) {
      scopeEpochGuard.advanceAuthScope(targetScope);
      setActiveStorageScope(targetScope);
    }

    const postScopeAuthEpoch = scopeEpochGuard.getSnapshot().authEpoch;
    const localActors = await loadAllActorsForScope(targetScope);
    if (bootRunId !== _activeBootRunId) return;
    if (scopeEpochGuard.getSnapshot().authEpoch !== postScopeAuthEpoch) return;
    if (getActiveStorageScope() !== targetScope) return;

    const localTombstones = scopeChanged ? [] : await loadLocalTombstones(targetScope);
    if (bootRunId !== _activeBootRunId) return;
    if (scopeEpochGuard.getSnapshot().authEpoch !== postScopeAuthEpoch) return;
    if (getActiveStorageScope() !== targetScope) return;

    const guestCount = authRes.user ? (await loadGuestActorsOnly()).length : 0;
    if (bootRunId !== _activeBootRunId) return;
    if (scopeEpochGuard.getSnapshot().authEpoch !== postScopeAuthEpoch) return;
    if (getActiveStorageScope() !== targetScope) return;

    let mergedActors: InktropeActor[];
    if (scopeChanged) {
      mergedActors = localActors;
    } else {
      const tombstoneIds = new Set(localTombstones.map((tb) => tb.id));
      const inMemoryActors = get().actors;
      const inMemoryById = new Map(inMemoryActors.map((a) => [a.id, a]));
      const localIds = new Set(localActors.map((a) => a.id));
      const wasReady = get().ready;

      // Preserve actors added in memory while bootstrap() was in flight
      const inMemoryOnly = inMemoryActors.filter((ma) => {
        if (localIds.has(ma.id) || tombstoneIds.has(ma.id)) return false;
        return (
          isActorDirtyLocally(targetScope, ma.id) ||
          !wasReady ||
          (pendingPersistTicket !== null && pendingPersistTicket.activeScope === targetScope)
        );
      });

      const resolvedLocal: InktropeActor[] = [];
      for (const la of localActors) {
        if (tombstoneIds.has(la.id)) continue;
        const ma = inMemoryById.get(la.id);
        if (!ma) {
          resolvedLocal.push(la);
          continue;
        }
        const memMs = Date.parse(ma.updatedAt || '');
        const diskMs = Date.parse(la.updatedAt || '');
        const keepMem =
          isActorDirtyLocally(targetScope, la.id) ||
          (Number.isFinite(memMs) && Number.isFinite(diskMs) && memMs > diskMs);
        resolvedLocal.push(keepMem ? ma : la);
      }

      mergedActors = [...inMemoryOnly, ...resolvedLocal];
    }

    const prevActive = scopeChanged ? null : get().activeActorId;
    const nextActiveId =
      prevActive && mergedActors.some((a) => a.id === prevActive)
        ? prevActive
        : mergedActors[0]?.id ?? null;

    set({
      ready: true,
      actors: mergedActors,
      activeActorId: nextActiveId,
      cloudUser: authRes.user,
      googleAuthEnabled: authRes.googleEnabled,
      guestImportableCount: guestCount,
      cloudSyncStatus: authRes.user ? 'idle' : 'guest',
      storageHealth: getStorageHealth(targetScope),
    });

    if (authRes.user) {
      await get().syncCloudNow();
    }
  },

  setSurface: (surface, shareId = null) => {
    scopeEpochGuard.advanceNavigation();
    set({ activeSurface: surface, activeShareId: shareId ?? null });
  },

  setActiveActor: (actorId) => {
    set({ activeActorId: actorId });
  },

  openActorStudio: (actorId) => {
    scopeEpochGuard.advanceNavigation();
    set({ activeActorId: actorId, activeSurface: 'studio', activeShareId: null });
  },

  intakeDrawingFile: async (file, sourceKind = 'digital-file', explicitName) => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    const header = await sniffAndValidateImageHeader(file, { signal: ticket.signal });
    ticket.assertCurrentScope();
    const decoded = await decodeValidatedImageToCanvas(file, {
      preserveAlpha: true,
      signal: ticket.signal,
    });
    let blobToSave: Blob;
    try {
      ticket.assertCurrentScope();
      if (file.size <= DEFAULT_CLOUD_SAFE_MAX_BYTES) {
        blobToSave =
          file.type === header.mime ? file : new Blob([file], { type: header.mime });
      } else {
        const encoded = await encodeCanvasToCloudSafeBlob(decoded.canvas, {
          hasAlpha: decoded.hasAlpha,
          maxBytes: DEFAULT_CLOUD_SAFE_MAX_BYTES,
          signal: ticket.signal,
        });
        ticket.assertCurrentScope();
        blobToSave = encoded.blob;
      }
    } finally {
      releaseCanvasMemory(decoded.canvas);
    }

    ticket.assertCurrentScope();
    const rawFileName =
      explicitName ??
      (typeof (file as File).name === 'string'
        ? (file as File).name
            .replace(/\.[a-z0-9]{1,8}$/i, '')
            .replace(/[_-]+/g, ' ')
            .replace(/\s+/g, ' ')
            .trim()
        : '');
    const defaultLabel =
      sourceKind === 'paper-photo'
        ? translate(get().locale, 'dropzonePaperPhotoDefaultName')
        : translate(get().locale, 'actorDefaultName');
    const actorName = rawFileName.slice(0, 60) || defaultLabel;

    return await commitNewActorBlobWithTicket(ticket, get, set, {
      name: actorName,
      sourceKind,
      blob: blobToSave,
      width: decoded.originalWidth || decoded.width,
      height: decoded.originalHeight || decoded.height,
    });
  },

  loadSampleActor: async () => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    const loc = get().locale;
    const response = await fetch(getSampleHeroAssetUrl(), { signal: ticket.signal });
    ticket.assertCurrentScope();
    if (!response.ok) {
      throw new Error(translate(loc, 'dropzoneSampleLoadErr'));
    }
    const sampleBlob = await response.blob();
    ticket.assertCurrentScope();
    const header = await sniffAndValidateImageHeader(sampleBlob, { signal: ticket.signal });
    ticket.assertCurrentScope();
    const decoded = await decodeValidatedImageToCanvas(sampleBlob, {
      preserveAlpha: true,
      signal: ticket.signal,
    });
    let blobToSave: Blob;
    try {
      ticket.assertCurrentScope();
      blobToSave =
        sampleBlob.type === header.mime
          ? sampleBlob
          : new Blob([sampleBlob], { type: header.mime });
    } finally {
      releaseCanvasMemory(decoded.canvas);
    }

    ticket.assertCurrentScope();
    const sampleName = loc === 'en' ? SAMPLE_HERO_NAME_EN : SAMPLE_HERO_NAME_TR;
    return await commitNewActorBlobWithTicket(ticket, get, set, {
      name: sampleName,
      sourceKind: 'sample',
      blob: blobToSave,
      width: decoded.originalWidth || decoded.width,
      height: decoded.originalHeight || decoded.height,
    });
  },

  exportVaultBackup: async () => {
    const loc = get().locale;
    const actors = get().actors;
    if (actors.length === 0) {
      get().notify(translate(loc, 'castBackupEmptyToast'), 'info');
      return { filename: '', actorCount: 0 };
    }
    const { exportEmergencyStudioBackupZip } = await import('../platform/portableVaultArchive');
    const res = await exportEmergencyStudioBackupZip({
      actors,
      scope: getActiveStorageScope(),
      filenamePrefix: 'inktrope_kadrom',
    });
    const toastKey: TranslationKey =
      res.actorCount === 1 ? 'castBackupExportedOneToast' : 'castBackupExportedManyToast';
    get().notify(translateFmt(loc, toastKey, { count: res.actorCount }), 'ok');
    return { filename: res.filename, actorCount: res.actorCount };
  },

  importVaultBackup: async (file) => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    const scope = ticket.activeScope;
    const loc = get().locale;
    try {
      const { importPortableVaultActorsZip } = await import('../platform/portableVaultArchive');
      if (!ticket.isCurrentScope()) return 0;
      const imported = await importPortableVaultActorsZip(file, loc, { scope, ticket });
      if (!ticket.isCurrentScope()) return 0;
      const nextActors = [...imported, ...get().actors];
      for (const a of imported) {
        markActorDirtyInTab(a.id, scope);
      }
      set({ actors: nextActors, activeActorId: imported[0]?.id ?? get().activeActorId });
      schedulePersist(nextActors);
      const toastKey: TranslationKey =
        imported.length === 1 ? 'castBackupImportedOneToast' : 'castBackupImportedManyToast';
      get().notify(translateFmt(loc, toastKey, { count: imported.length }), 'ok');
      return imported.length;
    } catch (err) {
      if (
        err instanceof StaleScopeEpochError ||
        isMediaIntakeAbortError(err) ||
        !ticket.isCurrentScope()
      ) {
        return 0;
      }
      const fallback = translate(loc, mediaErrorToTranslationKey(err));
      const msg =
        err instanceof Error && err.message && err.message.trim()
          ? err.message
          : fallback;
      get().notify(msg, 'error');
      throw err;
    }
  },

  createActorFromBlob: async (input) => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    return await commitNewActorBlobWithTicket(ticket, get, set, input);
  },

  addActor: (actor) => {
    const scope = getActiveStorageScope();
    const nextActors = [actor, ...get().actors.filter((a) => a.id !== actor.id)];
    markActorDirtyInTab(actor.id, scope);
    set({ actors: nextActors, activeActorId: actor.id });
    schedulePersist(nextActors);
  },

  renameActor: (actorId, name) => {
    const clean = name.trim().slice(0, 120);
    if (!clean) return;
    const scope = getActiveStorageScope();
    const nextActors = get().actors.map((a) =>
      a.id === actorId ? { ...a, name: clean, updatedAt: nextMonotonicIso(a.updatedAt) } : a
    );
    markActorDirtyInTab(actorId, scope);
    set({ actors: nextActors });
    schedulePersist(nextActors);
  },

  deleteActor: async (actorId) => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    const scope = ticket.activeScope;
    const initialNext = get().actors.filter((a) => a.id !== actorId);
    const curActive = get().activeActorId;
    const initialNextActive =
      curActive === actorId ? initialNext[0]?.id ?? null : curActive;
    set({ actors: initialNext, activeActorId: initialNextActive });

    await recordLocalTombstone(scope, actorId);
    if (!ticket.isCurrentScope()) return;

    const freshActors = get().actors.filter((a) => a.id !== actorId);
    const freshActive = get().activeActorId;
    if (freshActors.length !== get().actors.length || freshActive === actorId) {
      set({
        actors: freshActors,
        activeActorId: freshActive === actorId ? freshActors[0]?.id ?? null : freshActive,
      });
    }

    await saveAllActorsForScope(scope, freshActors, {
      replaceExact: true,
      vaultGeneration: ticket.vaultGeneration,
    });
    if (!ticket.isCurrentScope()) return;

    const gcActors = get().actors.filter((a) => a.id !== actorId);
    await sweepUnreferencedBlobs(gcActors, { scope }).catch(() => 0);
    if (!ticket.isCurrentScope()) return;

    broadcastActorsUpdatedIfChanged(scope, gcActors);
    if (ticket.isCurrentScope() && get().cloudUser?.id === scope) {
      await deleteCloudActor(scope, actorId).catch(() => {});
    }
  },

  updateActorSceneDraft: (actorId, patch) => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    if (!ticket.isCurrentScope()) return;
    const current = get().actors;
    if (!current.some((a) => a.id === actorId)) return;
    const scope = ticket.activeScope;
    const nextActors = current.map((a) =>
      a.id === actorId
        ? {
            ...a,
            sceneDraft: { ...a.sceneDraft, ...patch },
            updatedAt: nextMonotonicIso(a.updatedAt),
          }
        : a
    );
    markActorDirtyInTab(actorId, scope);
    set({ actors: nextActors });
    schedulePersist(nextActors);
  },

  attachSceneSpeechAudio: async (actorId, file) => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    const loc = get().locale;
    if (!get().actors.some((a) => a.id === actorId)) {
      throw new Error(translate(loc, 'studioMissingTitle'));
    }

    const header = await sniffAndValidateAudioBlob(file, {
      maxBytes: DEFAULT_MAX_AUDIO_BLOB_BYTES,
      signal: ticket.signal,
    });
    ticket.assertCurrentScope();

    let durationSec = 0;
    if (header.mime === 'audio/wav') {
      const decoded = await decodeAudioBlobSafely(file, {
        maxBytes: DEFAULT_MAX_AUDIO_BLOB_BYTES,
        maxDurationSec: DEFAULT_MAX_AUDIO_DURATION_SEC,
        signal: ticket.signal,
      });
      ticket.assertCurrentScope();
      durationSec = Number.isFinite(decoded.durationSec)
        ? Math.max(0, Math.min(DEFAULT_MAX_AUDIO_DURATION_SEC, decoded.durationSec))
        : 0;
    }

    const normalizedBlob =
      file.type === header.mime ? file : new Blob([file], { type: header.mime });

    return await withTransientBlobLease(
      async (lease) => {
        const audioBlobKey = await lease.saveLeasedBlob(normalizedBlob);
        ticket.assertCurrentScope();
        const curActors = get().actors;
        if (!curActors.some((a) => a.id === actorId)) {
          throw new Error(translate(get().locale, 'studioMissingTitle'));
        }
        const nextActors = curActors.map((a) =>
          a.id === actorId
            ? {
                ...a,
                sceneDraft: {
                  ...a.sceneDraft,
                  speech: {
                    kind: 'audio' as const,
                    audioBlobKey,
                    durationSec,
                  },
                },
                updatedAt: nextMonotonicIso(a.updatedAt),
              }
            : a
        );
        markActorDirtyInTab(actorId, ticket.activeScope);
        set({ actors: nextActors });
        lease.commit();
        schedulePersist(nextActors);
        return { audioBlobKey, durationSec, mime: header.mime };
      },
      { scope: ticket.activeScope, rollbackOnError: true }
    );
  },

  shareActorShowcase: async (actorId) => {
    const ticket = scopeEpochGuard.issueTicket('scope');
    const loc = get().locale;
    const actor = get().actors.find((a) => a.id === actorId);
    if (!actor) {
      throw new Error(translate(loc, 'studioMissingTitle'));
    }

    let sourceImageDataUrl: string | undefined;
    if (actor.sourceBlobKey) {
      const blob = await loadBlobForScope(ticket.activeScope, actor.sourceBlobKey);
      ticket.assertCurrentScope();
      if (blob && blob.size > 0) {
        let shareBlob: Blob = blob;
        if (blob.size > 260_000 && typeof document !== 'undefined') {
          try {
            const decoded = await decodeValidatedImageToCanvas(blob, {
              preserveAlpha: true,
              maxDimension: 960,
              signal: ticket.signal,
            });
            try {
              const encoded = await encodeCanvasToCloudSafeBlob(decoded.canvas, {
                hasAlpha: decoded.hasAlpha,
                maxBytes: 240_000,
                signal: ticket.signal,
              });
              shareBlob = encoded.blob;
            } finally {
              releaseCanvasMemory(decoded.canvas);
            }
          } catch {
            // Keep original blob only when still small enough for share payload limit
            if (blob.size > 340_000) {
              shareBlob = new Blob([]);
            }
          }
        }
        ticket.assertCurrentScope();
        if (shareBlob.size > 0 && shareBlob.size <= 340_000) {
          const buf = new Uint8Array(await shareBlob.arrayBuffer());
          ticket.assertCurrentScope();
          let binary = '';
          const chunk = 0x8000;
          for (let i = 0; i < buf.length; i += chunk) {
            binary += String.fromCharCode(...buf.subarray(i, i + chunk));
          }
          const mime =
            shareBlob.type === 'image/jpeg' ||
            shareBlob.type === 'image/webp' ||
            shareBlob.type === 'image/png'
              ? shareBlob.type
              : 'image/png';
          const candidate = `data:${mime};base64,${btoa(binary)}`;
          sourceImageDataUrl = sanitizeRasterDataUrl(candidate) ?? undefined;
        }
      }
    }

    ticket.assertCurrentScope();
    const speechText =
      actor.sceneDraft.speech.kind === 'text' ? actor.sceneDraft.speech.text : undefined;

    let result: ActorShareResult;
    try {
      result = await publishActorShowcaseShare(
        {
          actorName: actor.name,
          sourceKind: actor.sourceKind,
          ...(sourceImageDataUrl ? { sourceImageDataUrl } : {}),
          width: actor.width,
          height: actor.height,
          gateStates: actor.gateStates,
          scenePreset: actor.sceneDraft.activePreset,
          ...(speechText ? { speechText } : {}),
          createdAt: new Date().toISOString(),
        },
        { signal: ticket.signal }
      );
    } catch (err) {
      ticket.assertCurrentScope();
      throw err;
    }
    ticket.assertCurrentScope();
    return result;
  },

  setTheme: (theme) => {
    applyDocumentTheme(theme);
    saveUiPrefs({ theme, locale: get().locale });
    set({ theme });
  },

  toggleTheme: () => {
    get().setTheme(get().theme === 'paper' ? 'cinema' : 'paper');
  },

  setLocale: (locale) => {
    applyDocumentLocale(locale);
    saveUiPrefs({ theme: get().theme, locale });
    set({ locale });
  },

  toggleLocale: () => {
    get().setLocale(get().locale === 'tr' ? 'en' : 'tr');
  },

  openAccountModal: () => set({ accountModalOpen: true }),
  closeAccountModal: () => set({ accountModalOpen: false, signOutGuardOpen: false }),
  openLegal: (tab = 'privacy') => set({ legalModalOpen: true, legalTab: tab }),
  closeLegal: () => set({ legalModalOpen: false }),
  closeSignOutGuard: () => set({ signOutGuardOpen: false }),

  hasUnsyncedCloudChanges: () => {
    const user = get().cloudUser;
    if (!user) return false;
    const status = get().cloudSyncStatus;
    if (
      status === 'offline-pending' ||
      status === 'auth-expired' ||
      status === 'quota-exceeded' ||
      status === 'error'
    ) {
      return true;
    }
    return get().actors.some(
      (a) =>
        isActorDirtyLocally(user.id, a.id) ||
        !isActorSyncedInCloudMemo(user.id, a.id, a.updatedAt)
    );
  },

  completeCloudSignIn: async (user, googleEnabled) => {
    await flushScheduledPersistNow();
    const prevScope = getActiveStorageScope();
    const nextScope = toUserVaultScope(user.id);
    scopeEpochGuard.advanceAuthScope(nextScope);
    await scopeEpochGuard.runSessionPurgeHooks(prevScope, nextScope);
    setActiveStorageScope(nextScope);

    const localActors = await loadAllActorsForScope(nextScope);
    const guestActors = await loadGuestActorsOnly();

    set({
      cloudUser: user,
      googleAuthEnabled: googleEnabled,
      actors: localActors,
      activeActorId: localActors[0]?.id ?? null,
      guestImportableCount: guestActors.length,
      oauthLinkPrompt: null,
      signOutGuardOpen: false,
      cloudSyncStatus: 'idle',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      storageHealth: getStorageHealth(nextScope),
    });

    publishTabSyncMessage({
      type: 'AUTH_SCOPE_CHANGED',
      prevScope,
      nextScope,
      userId: user.id,
      reason: 'login',
    });

    await get().syncCloudNow();
  },

  importGuestProjectsToAccount: async () => {
    const user = get().cloudUser;
    if (!user) return 0;
    const userScope = toUserVaultScope(user.id);
    const guestActors = await loadGuestActorsOnly();
    if (guestActors.length === 0) {
      set({ guestImportableCount: 0 });
      return 0;
    }

    const existingIds = new Set(get().actors.map((a) => a.id));
    const existingUserBlobKeys = collectAllReferencedBlobKeys(get().actors);
    const globalGuestToUserKeyMap = new Map<string, string>();
    const imported: InktropeActor[] = [];

    for (const ga of guestActors) {
      const idCollides = existingIds.has(ga.id);
      let nextId = ga.id;
      if (idCollides) {
        do {
          nextId = makeId('act');
        } while (existingIds.has(nextId));
      }
      existingIds.add(nextId);

      const actorKeyMap = new Map<string, string>();
      const refKeys = collectActorBlobKeys(ga);
      for (const oldKey of refKeys) {
        if (globalGuestToUserKeyMap.has(oldKey)) {
          actorKeyMap.set(oldKey, globalGuestToUserKeyMap.get(oldKey)!);
          continue;
        }
        const blob = await loadGuestBlob(oldKey);
        const collidesInUser =
          existingUserBlobKeys.has(oldKey) ||
          (await loadBlobForScope(userScope, oldKey)) !== null;

        if (blob) {
          let targetKey = idCollides || collidesInUser ? makeId('blob') : oldKey;
          while (
            existingUserBlobKeys.has(targetKey) ||
            (await loadBlobForScope(userScope, targetKey)) !== null
          ) {
            targetKey = makeId('blob');
          }
          await saveBlobForExactScope(userScope, blob, targetKey);
          existingUserBlobKeys.add(targetKey);
          globalGuestToUserKeyMap.set(oldKey, targetKey);
          actorKeyMap.set(oldKey, targetKey);
        } else if (collidesInUser) {
          // Do not link imported actor to an unrelated member blob on key collision
          globalGuestToUserKeyMap.set(oldKey, '');
          actorKeyMap.set(oldKey, '');
        }
      }

      const remapOrNull = (oldKey: string | null | undefined): string | null => {
        if (!oldKey) return null;
        if (!actorKeyMap.has(oldKey)) return oldKey;
        const mapped = actorKeyMap.get(oldKey)!;
        return mapped ? mapped : null;
      };

      const sourceBlobKey = remapOrNull(ga.sourceBlobKey);

      let gate0 = ga.gate0;
      if (gate0) {
        const cleanedFrontBlobKey = remapOrNull(gate0.cleanedFrontBlobKey);
        if (!cleanedFrontBlobKey) {
          gate0 = null;
        } else {
          const maybeLegacySrc = (gate0 as { sourceBlobKey?: string | null }).sourceBlobKey;
          gate0 = {
            ...gate0,
            cleanedFrontBlobKey,
            ...(maybeLegacySrc !== undefined
              ? { sourceBlobKey: remapOrNull(maybeLegacySrc) }
              : {}),
          };
        }
      }

      let gate1 = ga.gate1;
      if (gate1) {
        let missingCollision = false;
        const views = { ...gate1.views };
        for (const [k, v] of Object.entries(views) as Array<[keyof typeof views, string]>) {
          const mapped = remapOrNull(v);
          if (!mapped) {
            missingCollision = true;
            break;
          }
          views[k] = mapped;
        }
        const expressions = { ...gate1.expressions };
        if (!missingCollision) {
          for (const [k, v] of Object.entries(expressions) as Array<
            [keyof typeof expressions, string]
          >) {
            const mapped = remapOrNull(v);
            if (!mapped) {
              missingCollision = true;
              break;
            }
            expressions[k] = mapped;
          }
        }
        gate1 = missingCollision ? null : { ...gate1, views, expressions };
      }

      let gate2 = ga.gate2;
      if (gate2) {
        let missingCollision = false;
        const layers = gate2.layers.map((layer) => {
          const mapped = remapOrNull(layer.pngBlobKey);
          if (!mapped) {
            missingCollision = true;
            return layer;
          }
          return { ...layer, pngBlobKey: mapped };
        });
        gate2 = missingCollision ? null : { ...gate2, layers };
      }

      let sceneDraft = ga.sceneDraft;
      if (sceneDraft.speech.kind === 'audio') {
        const audioBlobKey = remapOrNull(sceneDraft.speech.audioBlobKey);
        sceneDraft = {
          ...sceneDraft,
          speech: audioBlobKey ? { ...sceneDraft.speech, audioBlobKey } : { kind: 'none' },
        };
      }

      const copy: InktropeActor = {
        ...ga,
        id: nextId,
        sourceBlobKey,
        gate0,
        gate1,
        gate2,
        sceneDraft,
        updatedAt: nextMonotonicIso(ga.updatedAt),
      };
      markActorDirtyInTab(copy.id, userScope);
      imported.push(copy);
    }

    const nextActors = [...imported, ...get().actors];
    await saveAllActorsForScope(userScope, nextActors);
    const unsavedRamMirror = Boolean(getStorageHealth(userScope).unsavedRamMirrorActive);
    if (!unsavedRamMirror) {
      await clearGuestStorageAfterMigration(guestActors.map((a) => a.id));
    }
    set({
      actors: nextActors,
      activeActorId: imported[0]?.id ?? get().activeActorId,
      guestImportableCount: unsavedRamMirror ? guestActors.length : 0,
    });

    await get().syncCloudNow();
    if (get().cloudUser?.id !== user.id) return imported.length;
    const afterStatus = get().cloudSyncStatus;
    if (afterStatus === 'synced') {
      get().notify(translate(get().locale, 'cloudStatusSynced'), 'ok');
    } else if (get().cloudSyncErrorKey) {
      get().notify(translate(get().locale, get().cloudSyncErrorKey!), 'info');
    } else if (afterStatus === 'offline' || afterStatus === 'offline-pending') {
      get().notify(translate(get().locale, 'cloudStatusOfflinePending'), 'info');
    } else {
      get().notify(translate(get().locale, 'cloudStatusError'), 'info');
    }
    return imported.length;
  },

  syncCloudNow: async () => {
    const user = get().cloudUser;
    if (!user) return;
    const ticket = scopeEpochGuard.issueTicket('scope');
    set({ cloudSyncStatus: 'syncing', cloudSyncErrorKey: null, cloudSyncErrorMessage: null });

    const res = await syncUserVault(user.id, get().actors, {
      signal: ticket.signal,
      locale: get().locale,
    });
    if (!ticket.isCurrentScope() || get().cloudUser?.id !== user.id) return;

    if (res.ok) {
      if (res.changedLocally) {
        await saveAllActorsForScope(user.id, res.mergedActors, { replaceExact: true });
      }
      const curActive = get().activeActorId;
      const nextActive =
        curActive && res.mergedActors.some((a) => a.id === curActive)
          ? curActive
          : res.mergedActors[0]?.id ?? null;
      set({
        actors: res.mergedActors,
        activeActorId: nextActive,
        cloudSyncStatus: res.status,
        cloudLastSyncedAt: Date.now(),
        cloudBlobBytes: res.totalBlobBytes,
        cloudSyncErrorKey: null,
        cloudSyncErrorMessage: null,
      });
    } else {
      const errKey = res.errorKey ?? 'cloudErrServerGeneric';
      set({
        cloudSyncStatus: res.status,
        cloudSyncErrorKey: errKey,
        cloudSyncErrorMessage: translate(get().locale, errKey),
      });
    }
  },

  signOutAccount: async (opts) => {
    const user = get().cloudUser;
    if (!user) return { blockedByUnsynced: false };

    if (opts?.checkUnsynced && !opts?.forceDiscard && get().hasUnsyncedCloudChanges()) {
      set({ signOutGuardOpen: true });
      return { blockedByUnsynced: true };
    }

    await requestOtherTabsFlush(250, user.id).catch(() => {});
    await flushScheduledPersistNow();
    cancelPendingPersistenceTimers();

    const prevScope = toUserVaultScope(user.id);
    await logoutAccount();
    resetCloudSyncMemo(user.id);
    scopeEpochGuard.advanceAuthScope('guest');
    await clearSessionSecretsOnly({ prevScope, nextScope: 'guest' });
    await clearScopedStorage(prevScope);
    setActiveStorageScope('guest');

    const guestActors = await loadAllActorsForScope('guest');
    set({
      cloudUser: null,
      cloudSyncStatus: 'guest',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      cloudLastSyncedAt: null,
      cloudBlobBytes: 0,
      guestImportableCount: 0,
      signOutGuardOpen: false,
      actors: guestActors,
      activeActorId: guestActors[0]?.id ?? null,
      storageHealth: getStorageHealth('guest'),
    });

    publishTabSyncMessage({
      type: 'AUTH_SCOPE_CHANGED',
      prevScope,
      nextScope: 'guest',
      userId: null,
      reason: 'logout',
    });

    return { blockedByUnsynced: false };
  },

  permanentlyDeleteAccount: async () => {
    const user = get().cloudUser;
    if (!user) return;
    const prevScope = toUserVaultScope(user.id);
    await deleteCloudAccount(user.id);
    cancelPendingPersistenceTimers();
    resetCloudSyncMemo();
    markSessionUnsealedOnLocalWipe();
    scopeEpochGuard.advanceAuthScope('guest');
    await clearSessionSecretsOnly({ prevScope, nextScope: 'guest' });
    await clearScopedStorage(prevScope);
    setActiveStorageScope('guest');

    const guestActors = await loadAllActorsForScope('guest');
    set({
      cloudUser: null,
      cloudSyncStatus: 'guest',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      cloudLastSyncedAt: null,
      cloudBlobBytes: 0,
      guestImportableCount: 0,
      signOutGuardOpen: false,
      accountModalOpen: false,
      actors: guestActors,
      activeActorId: guestActors[0]?.id ?? null,
      storageHealth: getStorageHealth('guest'),
    });
    publishTabSyncMessage({
      type: 'AUTH_SCOPE_CHANGED',
      prevScope,
      nextScope: 'guest',
      userId: null,
      reason: 'account_deleted',
    });
  },

  dismissOAuthLinkPrompt: () => {
    set({ oauthLinkPrompt: null });
    void dismissGoogleOAuthLinkChallenge();
  },

  submitOAuthLinkExistingPassword: async (password) => {
    const res = await confirmGoogleOAuthLinkExisting(password);
    await get().completeCloudSignIn(res.user, res.googleEnabled);
  },

  submitOAuthClaimCleanVault: async () => {
    const res = await claimCleanGoogleOAuthAccount();
    await get().completeCloudSignIn(res.user, res.googleEnabled);
  },

  dismissStorageBanner: () => set({ storageBannerDismissed: true }),

  retryStoragePersistNow: async () => {
    const drained = await drainRamMirrorToIdb(getActiveStorageScope());
    set({ storageHealth: getStorageHealth(getActiveStorageScope()) });
    if (drained) {
      get().notify(translate(get().locale, 'storageRecoveredToast'), 'ok');
    }
  },

  downloadEmergencyBackupZip: async () => {
    const { exportEmergencyStudioBackupZip } = await import('../platform/portableVaultArchive');
    await exportEmergencyStudioBackupZip({
      actors: get().actors,
      scope: getActiveStorageScope(),
    });
  },

  notify: (message, tone = 'info') => {
    if (toastTimer !== null) clearTimeout(toastTimer);
    set({ toast: { id: makeId('tst'), message, tone } });
    toastTimer = setTimeout(() => {
      toastTimer = null;
      set({ toast: null });
    }, 3_200);
  },

  clearToast: () => {
    if (toastTimer !== null) {
      clearTimeout(toastTimer);
      toastTimer = null;
    }
    set({ toast: null });
  },
}));

// Keep store engine snapshot synchronously synced whenever the slot adapter is swapped/reset
subscribeStrataEngineSlot((adapter) => {
  _activeEngineHealthRunId += 1;
  useStudioStore.setState({
    engineCapabilities: adapter.getCapabilities(),
    engineHealth: null,
  });
  void useStudioStore.getState().refreshEngineStatus();
});

// Register live locale reader so `useT()` / `translate()` stay synced across the app
registerStudioLocaleHook(() => useStudioStore.getState().locale);

// Ensure pending state flushes best-effort on page hide
if (typeof window !== 'undefined') {
  const onPageLeave = () => {
    void flushScheduledPersistNow({ timeoutMs: 800 });
  };
  window.addEventListener('pagehide', onPageLeave);
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') onPageLeave();
    });
  }
}

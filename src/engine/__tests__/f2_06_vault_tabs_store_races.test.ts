import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

const memIdb = vi.hoisted(() => new Map<string, unknown>());
const starterHydrationHook = vi.hoisted(() => ({
  impl: null as null | ((shell: StudioProject) => Promise<StudioProject>),
}));

vi.mock('idb-keyval', () => ({
  get: async (k: string) => memIdb.get(k),
  set: async (k: string, v: unknown) => {
    memIdb.set(k, v);
  },
  del: async (k: string) => {
    memIdb.delete(k);
  },
  clear: async () => {
    memIdb.clear();
  },
  keys: async () => Array.from(memIdb.keys()),
}));

vi.mock('../starterFlipbook', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../starterFlipbook')>();
  return {
    ...actual,
    hydrateStarterFlipbookProject: async (shell: StudioProject) => {
      if (starterHydrationHook.impl) {
        return await starterHydrationHook.impl(shell);
      }
      return await actual.hydrateStarterFlipbookProject(shell);
    },
  };
});

function createMockWebStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
}

const bcBus = new Map<string, Set<MockBroadcastChannel>>();
class MockBroadcastChannel {
  public readonly name: string;
  public onmessage: ((ev: MessageEvent) => void) | null = null;
  private closed = false;

  constructor(name: string) {
    this.name = name;
    if (!bcBus.has(name)) bcBus.set(name, new Set());
    bcBus.get(name)!.add(this);
  }

  postMessage(data: unknown) {
    if (this.closed) return;
    for (const peer of bcBus.get(this.name) ?? []) {
      if (peer !== this && !peer.closed) {
        peer.onmessage?.({ data } as MessageEvent);
      }
    }
  }

  close() {
    this.closed = true;
    bcBus.get(this.name)?.delete(this);
  }
}

Object.defineProperty(globalThis, 'localStorage', {
  value: createMockWebStorage(),
  configurable: true,
  writable: true,
});
Object.defineProperty(globalThis, 'sessionStorage', {
  value: createMockWebStorage(),
  configurable: true,
  writable: true,
});
Object.defineProperty(globalThis, 'BroadcastChannel', {
  value: MockBroadcastChannel,
  configurable: true,
  writable: true,
});

import {
  clearAllLocalStudioData,
  clearSessionSecretsOnly,
  loadAllProjectsForScope,
  loadLocalTombstones,
  markProjectDirtyInTab,
  resetStorageEngineForTests,
  saveAllProjectsForScope,
  saveBlobForExactScope,
  setActiveStorageScope,
} from '../db';
import {
  PENDING_LOGOUT_STORAGE_KEY,
  SEAL_MIGRATED_STORAGE_KEY,
  SESSION_SEAL_STORAGE_KEY,
  fetchAuthMe,
  getStampedSessionSealUserId,
  hasPendingLogoutSeal,
  logoutAccount,
  pushLocalChangesToCloud,
  resetCloudSyncMemo,
  stampSessionSeal,
  syncUserVault,
  type CloudUser,
} from '../cloudSync';
import {
  TAB_SYNC_CHANNEL_NAME,
  getCurrentTabId,
  publishTabSyncMessage,
  resetTabSyncChannelForTests,
  subscribeTabSync,
  type TabSyncEnvelope,
} from '../tabSyncChannel';
import { scopeEpochGuard } from '../scopeEpochGuard';
import { createStarterFlipbookShellProject } from '../starterFlipbookShell';
import {
  cancelPendingPersistenceTimers,
  flushActiveCanvasNow,
  registerCanvasFlusher,
  useStudioStore,
} from '../../store/useStudioStore';
import type { MeshWarpRig, StudioProject } from '../../types/studio';
import type { FilmProjectGraph } from '../../types/film';

function makeUserProject(id: string, name: string, layerBlobKey: string | null = null): StudioProject {
  const now = '2026-11-28T15:00:00.000Z';
  const scId = `${id}_sc0`;
  const frame = {
    id: `${id}_f0`,
    hold: 1,
    thumbKey: null,
    layers: [
      {
        id: `${id}_l0`,
        name: 'Mürekkep',
        role: 'ink' as const,
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'multiply' as const,
        blobKey: layerBlobKey,
      },
    ],
  };
  return {
    id,
    name,
    aspect: '16:9',
    width: 1280,
    height: 720,
    fps: 12,
    paperColor: '#F7F3E9',
    paperStyle: 'bristol',
    paperGrain: 0.3,
    isUntouchedStarterDemo: false,
    frames: [frame],
    scenes: [
      {
        id: scId,
        name: 'Sahne 1',
        frames: [frame],
        backgroundBlobKey: null,
        backgroundParallax: 0.35,
        cameraKeyframes: [],
        atmosphere: 'none',
      },
    ],
    activeSceneId: scId,
    rigs: [],
    meshRigs: [],
    audio: null,
    references: [],
    palette: ['#1C1917', '#E54D2E'],
    createdAt: now,
    updatedAt: now,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('F2-06 QA-0 Adversarial Chaos Suite 3 — Cloud Status Honesty, Session Seal, Delete Race, Offline Fork & Tab Echo', () => {
  const origFetch = globalThis.fetch;

  beforeEach(() => {
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
    memIdb.clear();
    localStorage.clear();
    sessionStorage.clear();
    resetCloudSyncMemo();
    scopeEpochGuard.resetForTests('guest');
    resetStorageEngineForTests();
    useStudioStore.setState({
      ready: true,
      cloudUser: null,
      cloudSyncStatus: 'guest',
      cloudSyncErrorKey: null,
      cloudSyncErrorMessage: null,
      projects: [],
      activeProjectId: null,
      toast: null,
    });
  });

  afterEach(() => {
    cancelPendingPersistenceTimers();
    registerCanvasFlusher(null);
    vi.useRealTimers();
    vi.restoreAllMocks();
    Object.defineProperty(globalThis, 'fetch', {
      value: origFetch,
      configurable: true,
      writable: true,
    });
  });

  it('1. pushLocalChangesToCloud & useStudioStore never report fake synced on 401, 413, 409, network failure (0 "Failed to fetch" leak), or missing local blob', async () => {
    const uid = 'usr_honest_1';
    const user: CloudUser = {
      id: uid,
      email: 'artist@kagit.studio',
      name: 'Sanatçı',
      avatarUrl: null,
      hasGoogle: false,
      hasPassword: true,
      createdAt: Date.now(),
    };

    scopeEpochGuard.advanceAuthScope(uid);
    setActiveStorageScope(uid);
    await saveBlobForExactScope(
      uid,
      new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])], {
        type: 'image/png',
      }),
      'blob_ok'
    );

    const proj = makeUserProject('prj_push_1', 'Dürüst Senkron', 'blob_ok');
    markProjectDirtyInTab(proj.id, uid);

    // (a) 401 Unauthorized -> 'auth-expired'
    globalThis.fetch = vi.fn(async () => jsonResponse({ error: 'Expired' }, 401));
    const res401 = await pushLocalChangesToCloud(uid, [proj]);
    expect(res401.ok).toBe(false);
    expect(res401.status).toBe('auth-expired');
    expect(res401.code).toBe('auth_expired');

    // (b) 413 Payload Too Large -> 'quota-exceeded'
    resetCloudSyncMemo(uid);
    globalThis.fetch = vi.fn(async () =>
      jsonResponse({ error: 'Quota full', code: 'quota_exceeded' }, 413)
    );
    const res413 = await pushLocalChangesToCloud(uid, [proj]);
    expect(res413.ok).toBe(false);
    expect(res413.status).toBe('quota-exceeded');
    expect(res413.code).toBe('quota_exceeded');

    // (c) 409 Session Mismatch -> 'conflict-recovered'
    resetCloudSyncMemo(uid);
    globalThis.fetch = vi.fn(async () =>
      jsonResponse({ error: 'Session mismatch', code: 'session_user_mismatch' }, 409)
    );
    const res409 = await pushLocalChangesToCloud(uid, [proj]);
    expect(res409.ok).toBe(false);
    expect(res409.status).toBe('conflict-recovered');
    expect(res409.code).toBe('session_mismatch');

    // (d) Network failure (`TypeError: Failed to fetch`) -> 'offline-pending' & zero raw "Failed to fetch" leak in Store!
    resetCloudSyncMemo(uid);
    globalThis.fetch = vi.fn(async () => {
      throw new TypeError('Failed to fetch');
    });
    const resOffline = await pushLocalChangesToCloud(uid, [proj]);
    expect(resOffline.ok).toBe(false);
    expect(resOffline.status).toBe('offline-pending');
    expect(resOffline.code).toBe('offline');

    useStudioStore.setState({
      cloudUser: user,
      projects: [proj],
      activeProjectId: proj.id,
      cloudSyncStatus: 'synced',
    });
    await useStudioStore.getState().syncCloudNow(false);
    const stAfterNetFail = useStudioStore.getState();
    expect(stAfterNetFail.cloudSyncStatus).toBe('offline-pending');
    expect(stAfterNetFail.cloudSyncErrorMessage ?? '').not.toMatch(/failed to fetch/i);
    expect(stAfterNetFail.toast?.message ?? '').not.toMatch(/failed to fetch/i);

    // (e) Missing local referenced blob -> 'error' (`missing_referenced_blob`), NEVER 'synced'!
    resetCloudSyncMemo(uid);
    globalThis.fetch = vi.fn(async () => jsonResponse({ ok: true }, 200));
    const projWithMissingBlob = makeUserProject(
      'prj_missing_blob',
      'Eksik Blob',
      'blob_ghost_missing_999'
    );
    const resMissing = await pushLocalChangesToCloud(uid, [projWithMissingBlob]);
    expect(resMissing.ok).toBe(false);
    expect(resMissing.status).toBe('error');
    expect(resMissing.code).toBe('missing_referenced_blob');
    expect(resMissing.missingBlobKeys).toEqual(['blob_ghost_missing_999']);
  });

  it('2. kagit:session-seal:v1 & pending-logout prevent stale /api/auth/me 200 resurrection after offline logout, sibling-tab logout, or KVKK local wipe (VETO-S2-10, VETO-S2-12)', async () => {
    const uid = 'usr_seal_77';
    stampSessionSeal(uid);
    expect(localStorage.getItem(SESSION_SEAL_STORAGE_KEY)).toBe(uid);
    expect(getStampedSessionSealUserId()).toBe(uid);

    // Phase A: Same-tab offline logout (`POST /api/auth/logout` throws network error)
    globalThis.fetch = vi.fn(async () => {
      throw new TypeError('Failed to fetch');
    });

    const logoutRes = await logoutAccount();
    expect(logoutRes.clearedRemotely).toBe(false);
    expect(getStampedSessionSealUserId()).toBeNull();
    expect(hasPendingLogoutSeal()).toBe(true);
    expect(localStorage.getItem(PENDING_LOGOUT_STORAGE_KEY)).toBe('1');

    // Device reconnects; server STILL holds stale HttpOnly cookie and would return `200 { user }` on `/api/auth/me`!
    const seenRequests: Array<{ url: string; method: string; headers?: HeadersInit }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      seenRequests.push({ url, method, headers: init?.headers });
      if (url === '/api/auth/me') {
        return jsonResponse({
          user: {
            id: uid,
            email: 'ghost@kagit.studio',
            name: 'Hortlayan Hesap',
            avatarUrl: null,
            hasGoogle: false,
            hasPassword: true,
            createdAt: 1,
          },
          googleEnabled: true,
        });
      }
      if (url === '/api/auth/logout' && method === 'POST') {
        return jsonResponse({ ok: true });
      }
      return jsonResponse({ ok: true });
    });

    const meAfterOfflineLogout = await fetchAuthMe();
    expect(meAfterOfflineLogout.user).toBeNull();

    // Flush microtasks so background POST /api/auth/logout settles
    await new Promise<void>((r) => setTimeout(r, 20));
    expect(seenRequests.some((r) => r.url === '/api/auth/me')).toBe(false);
    const logoutCall = seenRequests.find(
      (r) => r.url === '/api/auth/logout' && r.method === 'POST'
    );
    expect(logoutCall).toBeDefined();
    expect(hasPendingLogoutSeal()).toBe(false);

    // Phase B: Even after pending-logout flag is cleared, `kagit:seal-migrated:v1 = '1'` with missing session-seal STILL blocks resurrection!
    seenRequests.length = 0;
    const meSecondBoot = await fetchAuthMe();
    expect(meSecondBoot.user).toBeNull();
    await new Promise<void>((r) => setTimeout(r, 20));
    expect(seenRequests.some((r) => r.url === '/api/auth/logout' && r.method === 'POST')).toBe(
      true
    );

    // Phase C: Sibling-tab logout (`AUTH_SCOPE_CHANGED -> clearSessionSecretsOnly({ nextScope: 'guest' })`):
    // Tab B booted signed-in (`stampSessionSeal(uid)`), then Tab A logged out in shared `localStorage`!
    stampSessionSeal(uid);
    localStorage.removeItem(SESSION_SEAL_STORAGE_KEY);
    await clearSessionSecretsOnly({ nextScope: 'guest' });
    expect(getStampedSessionSealUserId()).toBeNull();

    // Phase D: KVKK `clearAllLocalStudioData()` MUST clear in-memory + WebStorage session seal and block resurrection (`VETO-S2-10`)!
    stampSessionSeal(uid);
    await clearAllLocalStudioData();
    expect(getStampedSessionSealUserId()).toBeNull();
    const meAfterKvkkWipe = await fetchAuthMe();
    expect(meAfterKvkkWipe.user).toBeNull();
  });

  it('3. deleteProject cancels pending 180ms schedulePersist timer and bumps vaultGeneration so deleted project never resurrects after 250ms (U5-01)', async () => {
    setActiveStorageScope('guest');
    scopeEpochGuard.resetForTests('guest');

    const prjZombie = useStudioStore.getState().createProject('Silinecek Defter', '16:9', 12);
    const prjSurvivor = useStudioStore.getState().createProject('Kalacak Defter', '16:9', 12);

    // Flush initial creation, then trigger a fresh debounced `schedulePersist` (180ms timer) right before deleting `prjZombie`!
    useStudioStore.getState().openProject(prjZombie.id, 'draw');
    useStudioStore.getState().updateBrush({ color: '#E54D2E' }); // Arms 180ms `schedulePersist` timer!

    // Immediately delete `prjZombie` while the 180ms timer is armed in flight!
    await useStudioStore.getState().deleteProject(prjZombie.id);

    // Wait 260ms (> 180ms schedulePersist window) to prove zero zombie write-back occurs!
    await new Promise<void>((r) => setTimeout(r, 260));

    const liveIds = useStudioStore.getState().projects.map((p) => p.id);
    expect(liveIds).not.toContain(prjZombie.id);
    expect(liveIds).toContain(prjSurvivor.id);

    const diskProjects = await loadAllProjectsForScope('guest');
    expect(diskProjects.map((p) => p.id)).not.toContain(prjZombie.id);
    expect(diskProjects.map((p) => p.id)).toContain(prjSurvivor.id);

    const tombstones = await loadLocalTombstones('guest');
    expect(tombstones.some((t) => t.id === prjZombie.id)).toBe(true);
  });

  it('4. syncUserVault rescues locally-dirty offline project as "(Çevrimdışı Kopya)" instead of deleting it when server returns a tombstone (VETO-S2-04)', async () => {
    const uid = 'usr_fork_guard';
    scopeEpochGuard.advanceAuthScope(uid);
    setActiveStorageScope(uid);

    await saveBlobForExactScope(
      uid,
      new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])], {
        type: 'image/png',
      }),
      'blob_offline_ink'
    );

    const offlineEditedProj = makeUserProject(
      'prj_remote_tombstoned',
      'Gece Çizimi',
      'blob_offline_ink'
    );
    await saveAllProjectsForScope(uid, [offlineEditedProj]);
    markProjectDirtyInTab(offlineEditedProj.id, uid);

    const putProjectIds: string[] = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url === '/api/cloud/projects' && method === 'GET') {
        return jsonResponse({
          projects: [],
          tombstones: [
            {
              id: 'prj_remote_tombstoned',
              deletedAt: '2026-11-28T16:30:00.000Z',
            },
          ],
          blobKeys: ['blob_offline_ink'],
          totalBlobBytes: 8,
        });
      }
      if (url.startsWith('/api/cloud/blobs/') && method === 'PUT') {
        return jsonResponse({ ok: true });
      }
      if (url.startsWith('/api/cloud/projects/') && method === 'PUT') {
        putProjectIds.push(decodeURIComponent(url.split('/').pop()!));
        return jsonResponse({ ok: true, serverUpdatedAt: '2026-11-28T16:31:00.000Z' });
      }
      if (url.startsWith('/api/cloud/projects/') && method === 'DELETE') {
        return jsonResponse({ ok: true });
      }
      return jsonResponse({ ok: true });
    });

    const syncRes = await syncUserVault(uid, [offlineEditedProj], { locale: 'tr' });

    expect(syncRes.ok).toBe(true);
    expect(syncRes.status).toBe('conflict-recovered');
    expect(syncRes.forkedOfflineCopies).toBe(1);
    expect(syncRes.mergedProjects).toHaveLength(1);

    const rescued = syncRes.mergedProjects[0];
    expect(rescued.id).not.toBe('prj_remote_tombstoned');
    expect(rescued.name).toContain('(Çevrimdışı Kopya)');
    expect(rescued.frames[0].layers[0].blobKey).toBe('blob_offline_ink');
    expect(putProjectIds).toContain(rescued.id);
  });

  it('5. isolates wedged flushActiveCanvasNow at 2500ms without poisoning subsequent flushes (VETO-S1-04) & suppresses tabSyncChannel msgId/self echoes (VETO-S1-06)', async () => {
    vi.useFakeTimers();

    // Register a permanently wedged canvas flusher
    registerCanvasFlusher(() => new Promise<void>(() => {}));
    const hungFlushPromise = flushActiveCanvasNow(); // default 2500ms bound

    await vi.advanceTimersByTimeAsync(2_500);
    const hungResult = await hungFlushPromise;
    expect(hungResult.ok).toBe(false);
    expect(hungResult.timedOut).toBe(true);

    // Replace with a healthy flusher -> `inFlightCanvasFlush` MUST NOT be poisoned by the prior hang!
    let healthyCalls = 0;
    registerCanvasFlusher(async () => {
      healthyCalls += 1;
    });
    const healthyResult = await flushActiveCanvasNow();
    expect(healthyResult.ok).toBe(true);
    expect(healthyCalls).toBe(1);
    registerCanvasFlusher(null);

    vi.useRealTimers();

    // Verify `tabSyncChannel` suppresses self-echoes (`senderTabId === getCurrentTabId()`) and duplicate `msgId` replays!
    resetTabSyncChannelForTests();
    const receivedEnvelopes: TabSyncEnvelope[] = [];
    const unsub = subscribeTabSync((env) => receivedEnvelopes.push(env));

    const peerChannel = new MockBroadcastChannel(TAB_SYNC_CHANNEL_NAME);
    try {
      // 1) Self-echo with our own `senderTabId` must be ignored
      const ownEnv = publishTabSyncMessage({
        type: 'PROJECTS_UPDATED',
        scope: 'guest',
        digest: 'p1:t1',
      });
      expect(ownEnv).not.toBeNull();
      peerChannel.postMessage(ownEnv);
      expect(receivedEnvelopes).toHaveLength(0);

      // 2) Genuine sibling tab message arrives once; replaying the identical `msgId` is suppressed!
      const siblingEnvelope: TabSyncEnvelope = {
        type: 'PROJECTS_UPDATED',
        scope: 'guest',
        digest: 'p2:t2',
        msgId: 'msg_sibling_unique_001',
        senderTabId: `sibling_of_${getCurrentTabId()}`,
        sentAt: Date.now(),
      };
      peerChannel.postMessage(siblingEnvelope);
      peerChannel.postMessage(siblingEnvelope); // Duplicate `msgId` replay!
      peerChannel.postMessage({ ...siblingEnvelope }); // Third replay!

      expect(receivedEnvelopes).toHaveLength(1);
      expect(receivedEnvelopes[0].msgId).toBe('msg_sibling_unique_001');
    } finally {
      peerChannel.close();
      unsub();
    }
  });

  it('6. [TICKET-QA2-KAPI2B-01 & 02] fetchAuthMe({ preserveOAuthLinkChallenge: true }) never sends background POST /api/auth/logout and unsealed guest reloads preserve googleEnabled: true + apiAvailable: true', async () => {
    const calls: Array<{
      url: string;
      method: string;
      credentials?: RequestCredentials;
      headers?: Record<string, string>;
    }> = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      const hdrs: Record<string, string> = {};
      if (init?.headers) {
        new Headers(init.headers).forEach((v, k) => {
          hdrs[k.toLowerCase()] = v;
        });
      }
      calls.push({ url, method, credentials: init?.credentials, headers: hdrs });

      if (url === '/api/auth/me') {
        return jsonResponse({
          user:
            init?.credentials === 'omit'
              ? null
              : {
                  id: 'usr_stale_sid',
                  email: 'stale@kagit.studio',
                  name: 'Eski Çerez',
                  avatarUrl: null,
                  hasGoogle: true,
                  hasPassword: true,
                  createdAt: 1,
                },
          googleEnabled: true,
        });
      }
      if (url === '/api/auth/logout' && method === 'POST') {
        return jsonResponse({ ok: true, googleEnabled: true });
      }
      return jsonResponse({ ok: true });
    });

    // Part A (`TICKET-QA2-KAPI2B-01`): Unsealed guest returning from `/?auth=link_prompt` (`sealMigrated === '1'`, `sealedUid === null`)
    localStorage.setItem(SEAL_MIGRATED_STORAGE_KEY, '1');
    localStorage.removeItem(SESSION_SEAL_STORAGE_KEY);
    localStorage.removeItem(PENDING_LOGOUT_STORAGE_KEY);

    const linkPromptRes = await fetchAuthMe({ preserveOAuthLinkChallenge: true });
    await new Promise<void>((r) => setTimeout(r, 20));

    // MUST NOT send POST /api/auth/logout (preserving `inktrope_oauth_link` challenge cookie!)
    expect(calls.filter((c) => c.url === '/api/auth/logout')).toHaveLength(0);
    // Probes `/api/auth/me` with `credentials: 'omit'` so stale `inktrope_sid` never resurrects!
    const meCall = calls.find((c) => c.url === '/api/auth/me');
    expect(meCall).toBeDefined();
    expect(meCall!.credentials).toBe('omit');
    expect(linkPromptRes).toEqual({
      user: null,
      googleEnabled: true,
      apiAvailable: true,
    });

    // Part B (`TICKET-QA2-KAPI2B-02`): Unsealed guest page reload (`sealMigrated === '1'`, `sealedUid === null`)
    // MUST preserve `googleEnabled: true` AND `apiAvailable: true` across reloads!
    calls.length = 0;
    const guestReload1 = await fetchAuthMe();
    expect(guestReload1).toEqual({
      user: null,
      googleEnabled: true,
      apiAvailable: true,
    });

    const guestReload2 = await fetchAuthMe();
    expect(guestReload2).toEqual({
      user: null,
      googleEnabled: true,
      apiAvailable: true,
    });

    // Any background cookie sweep on unsealed guest reload also carries `X-Preserve-OAuth-Link: '1'`
    const sweepLogoutCalls = calls.filter((c) => c.url === '/api/auth/logout');
    expect(sweepLogoutCalls.length).toBeGreaterThanOrEqual(1);
    expect(
      sweepLogoutCalls.every((c) => c.headers?.['x-preserve-oauth-link'] === '1')
    ).toBe(true);
  });

  it('7. [REGRESSION] ensureStarterProjectHydrated preserves concurrent and pre-existing meshRigs, filmGraph, isUntouchedStarterDemo: false, and user frames on a cold starter shell while clearing starterPendingHydration', async () => {
    setActiveStorageScope('guest');
    scopeEpochGuard.resetForTests('guest');

    const customRig: MeshWarpRig = {
      id: 'mrg_cold_race_1',
      name: 'Kukla Kahraman',
      sourceBlobKey: 'blob_rig_hero_1',
      sourceW: 480,
      sourceH: 640,
      pins: [
        { id: 'pin_root', label: 'Kök', role: 'root', x: 0.5, y: 0.5 },
        { id: 'pin_head', label: 'Baş', role: 'head', x: 0.5, y: 0.2 },
      ],
      frames: [{ pin_root: { dx: 0, dy: 0 }, pin_head: { dx: 0.02, dy: -0.01 } }],
      totalFrames: 1,
      lineBoil: 0.35,
      autoBlink: true,
      creatureClass: 'humanoid',
      autoRigSummary: { score: 94, secondaryChainCount: 1, rigidPropCount: 0 },
    };

    const customFilmGraph: FilmProjectGraph = {
      version: '2.5d-v1',
      prompt: 'Yağmurlu sokakta yürüyen kahraman.',
      actor: {
        id: 'act_cold_race_1',
        name: 'Kahraman',
        sourceBlobKey: 'blob_film_actor_1',
        sourceW: 480,
        sourceH: 640,
        styleDna: {
          palette: ['#1C1917', '#E54D2E'],
          inkColor: '#1C1917',
          accentColor: '#E54D2E',
          warmTemp: 0.2,
          contrast: 0.75,
          lineWeightPx: 3,
          styleTag: 'ink-watercolor',
        },
        rigidHeadEndY: 0.28,
        secondaryPhysics: true,
        creatureClass: 'humanoid',
      },
      world: {
        setId: 'rainy-alley',
        customBgBlobKey: null,
        horizonY: 0.58,
        weather: 'rain',
        weatherIntensity: 0.6,
        windStrength: 0.2,
        klausLighting: true,
        cinemaGrade: true,
        lightAngleDeg: -35,
        harmonizeToStyleDna: true,
      },
      shots: [
        {
          id: 'shot_1',
          title: 'Sahne 1',
          durationSec: 2.5,
          framing: 'medium',
          timingMode: 'on2s-12fps',
          action: 'walk-hero',
          emotion: 'determined',
          prop: 'lantern',
          headAngleX: 5,
          motionPath: [
            { x: 0.25, y: 0.75 },
            { x: 0.65, y: 0.75 },
          ],
          lookAt: null,
          dialogue: 'Devam edelim.',
          lightningAtSec: null,
          camera: {
            fromX: 0,
            fromY: 0,
            fromZoom: 1,
            toX: 0.04,
            toY: 0,
            toZoom: 1.12,
            tiltDeg: 0,
            dofStrength: 0.3,
            handheld: 0.1,
          },
          transition: 'cut',
        },
      ],
      foleyEnabled: true,
      musicBedEnabled: true,
    };

    const makeHydratedStarter = (shell: StudioProject): StudioProject => {
      const hydratedFrames = shell.frames.map((f, idx) => ({
        ...f,
        id: `${shell.id}_hf_${idx}`,
        thumbKey: idx === 0 ? `hydrated_thumb_${idx}` : null,
        layers: f.layers.map((l) => ({
          ...l,
          id: `${l.id}_hyd`,
          blobKey: l.role === 'ink' ? `hydrated_ink_${idx}` : l.blobKey,
        })),
      }));
      return {
        ...shell,
        frames: hydratedFrames,
        scenes: [
          {
            id: shell.scenes?.[0]?.id ?? `${shell.id}_sc`,
            name: 'Sahne 1 · Tepe',
            frames: hydratedFrames,
            backgroundBlobKey: null,
            backgroundParallax: 0.35,
            cameraKeyframes: [],
            atmosphere: 'none',
          },
        ],
        meshRigs: [],
        filmGraph: undefined,
        rigs: [],
        starterPendingHydration: false,
        isUntouchedStarterDemo: true,
        updatedAt: '2026-11-28T00:00:00.000Z',
      };
    };

    try {
      // Phase A: Concurrent race — `ensureStarterProjectHydrated()` is in flight while the user
      // attaches `meshRigs` (`upsertMeshRig`) and `filmGraph` (`updateFilmGraph`) and marks
      // `isUntouchedStarterDemo: false` on the cold starter shell.
      const shellA = createStarterFlipbookShellProject();
      expect(shellA.starterPendingHydration).toBe(true);
      expect(shellA.isUntouchedStarterDemo).toBe(true);

      const initialInkLayerId = shellA.frames[0].layers.find((l) => l.role === 'ink')!.id;
      useStudioStore.setState({
        projects: [shellA],
        activeProjectId: shellA.id,
        activeLayerId: initialInkLayerId,
        mode: 'desk',
      });

      let resolveHydration!: (p: StudioProject) => void;
      starterHydrationHook.impl = () =>
        new Promise<StudioProject>((resolve) => {
          resolveHydration = resolve;
        });

      const hydrationPromise = useStudioStore.getState().ensureStarterProjectHydrated();
      // Allow async boundary to enter `hydrateStarterFlipbookProject`
      await Promise.resolve();

      // Mutate cold starter shell while hydration is still resolving
      useStudioStore.getState().upsertMeshRig(customRig);
      useStudioStore.getState().updateFilmGraph(customFilmGraph);

      const midRaceProj = useStudioStore.getState().projects[0];
      expect(midRaceProj.isUntouchedStarterDemo).toBe(false);
      expect(midRaceProj.meshRigs).toEqual([customRig]);
      expect(midRaceProj.filmGraph).toEqual(customFilmGraph);
      const userEditTimestamp = midRaceProj.updatedAt;

      // Resolve starter hydration with empty `meshRigs: []`, `filmGraph: undefined`, `isUntouchedStarterDemo: true`
      resolveHydration(makeHydratedStarter(shellA));
      await hydrationPromise;

      const storeAfterA = useStudioStore.getState();
      const projAfterA = storeAfterA.projects.find((p) => p.id === shellA.id)!;
      expect(projAfterA.starterPendingHydration).toBe(false);
      expect(projAfterA.isUntouchedStarterDemo).toBe(false);
      expect(projAfterA.meshRigs).toEqual([customRig]);
      expect(projAfterA.filmGraph).toEqual(customFilmGraph);
      expect(projAfterA.updatedAt).toBe(userEditTimestamp);
      expect(projAfterA.frames[0].layers.find((l) => l.role === 'ink')?.blobKey).toBe('hydrated_ink_0');
      expect(storeAfterA.activeLayerId).toBe(
        projAfterA.frames[0].layers.find((l) => l.role === 'ink')?.id
      );

      const diskAfterA = await loadAllProjectsForScope('guest');
      const diskProjA = diskAfterA.find((p) => p.id === shellA.id)!;
      expect(diskProjA.starterPendingHydration).toBe(false);
      expect(diskProjA.isUntouchedStarterDemo).toBe(false);
      expect(diskProjA.meshRigs).toEqual([customRig]);
      expect(diskProjA.filmGraph).toMatchObject({
        version: customFilmGraph.version,
        prompt: customFilmGraph.prompt,
        actor: {
          id: customFilmGraph.actor.id,
          name: customFilmGraph.actor.name,
          sourceBlobKey: customFilmGraph.actor.sourceBlobKey,
        },
        world: {
          setId: customFilmGraph.world.setId,
          weather: customFilmGraph.world.weather,
        },
      });
      expect(diskProjA.filmGraph?.shots).toHaveLength(1);
      expect(diskProjA.filmGraph?.shots[0].id).toBe('shot_1');

      // Phase B: Pre-existing user frames + meshRigs + filmGraph on a `starterPendingHydration: true` shell
      // before `ensureStarterProjectHydrated()` runs — user frames & rigs must BOTH stay 100% intact.
      const shellB = createStarterFlipbookShellProject();
      const userInkLayerB = shellB.frames[0].layers.find((l) => l.role === 'ink')!;
      userInkLayerB.blobKey = 'user_drawn_ink_blob_1';
      shellB.isUntouchedStarterDemo = false;
      shellB.meshRigs = [customRig];
      shellB.filmGraph = customFilmGraph;

      useStudioStore.setState({
        projects: [shellB],
        activeProjectId: shellB.id,
        activeLayerId: userInkLayerB.id,
        mode: 'puppet',
      });

      starterHydrationHook.impl = async (shell) => makeHydratedStarter(shell);
      await useStudioStore.getState().ensureStarterProjectHydrated();

      const storeAfterB = useStudioStore.getState();
      const projAfterB = storeAfterB.projects.find((p) => p.id === shellB.id)!;
      expect(projAfterB.starterPendingHydration).toBe(false);
      expect(projAfterB.isUntouchedStarterDemo).toBe(false);
      expect(projAfterB.meshRigs).toEqual([customRig]);
      expect(projAfterB.filmGraph).toEqual(customFilmGraph);
      expect(projAfterB.frames[0].layers.find((l) => l.role === 'ink')?.blobKey).toBe(
        'user_drawn_ink_blob_1'
      );
      expect(storeAfterB.activeLayerId).toBe(userInkLayerB.id);

      const diskAfterB = await loadAllProjectsForScope('guest');
      const diskProjB = diskAfterB.find((p) => p.id === shellB.id)!;
      expect(diskProjB.starterPendingHydration).toBe(false);
      expect(diskProjB.isUntouchedStarterDemo).toBe(false);
      expect(diskProjB.meshRigs).toEqual([customRig]);
      expect(diskProjB.filmGraph).toMatchObject({
        version: customFilmGraph.version,
        prompt: customFilmGraph.prompt,
        actor: {
          id: customFilmGraph.actor.id,
          name: customFilmGraph.actor.name,
          sourceBlobKey: customFilmGraph.actor.sourceBlobKey,
        },
        world: {
          setId: customFilmGraph.world.setId,
          weather: customFilmGraph.world.weather,
        },
      });
      expect(diskProjB.filmGraph?.shots).toHaveLength(1);
      expect(diskProjB.filmGraph?.shots[0].id).toBe('shot_1');
    } finally {
      starterHydrationHook.impl = null;
    }
  });
});

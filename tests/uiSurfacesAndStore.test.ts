import fs from 'node:fs';
import path from 'node:path';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// Zustand v5 `useSyncExternalStore` reads `api.getInitialState()` in React 19 `renderToStaticMarkup`.
// For SSR static-markup tests, read live `store.getState()` without altering production code.
vi.mock('zustand', async (importOriginal) => {
  const actual = await importOriginal<typeof import('zustand')>();
  return {
    ...actual,
    create: (initializer: unknown) => {
      const store = (actual.create as (fn: unknown) => { getState: () => unknown })(initializer);
      return Object.assign(
        (selector?: (s: unknown) => unknown) =>
          selector ? selector(store.getState()) : store.getState(),
        store
      );
    },
  };
});
import worker from '../worker/index.js';
import { buildAppPath, resolveAppRoute, resolveNextHistoryUrl } from '../src/App';
import { ShowcaseHome } from '../src/components/showcase/ShowcaseHome';
import { HeroXRayStage } from '../src/components/showcase/HeroXRayStage';
import CastRosterView from '../src/components/cast/CastRosterView';
import ActorStudioView from '../src/components/studio/ActorStudioView';
import { CharacterSheetTab } from '../src/components/studio/CharacterSheetTab';
import { LiveActorXRayTab } from '../src/components/studio/LiveActorXRayTab';
import { SceneDirectorTab } from '../src/components/studio/SceneDirectorTab';
import ShareShowcaseView from '../src/components/share/ShareShowcaseView';
import { SwUpdateBanner } from '../src/components/layout/SwUpdateBanner';
import {
  cancelPendingPersistenceTimers,
  useStudioStore,
} from '../src/store/useStudioStore';
import {
  createDefaultGateStates,
  createDefaultSceneDraft,
} from '../src/platform/actorSchemaValidator';
import {
  decodeActorShowcaseToken,
  encodeActorShowcaseToken,
  fetchShareShowcaseResult,
  publishActorShowcaseShare,
  type ActorShowcaseSnapshot,
} from '../src/platform/shareCodec';
import {
  fetchAuthMe,
  markSessionUnsealedOnLocalWipe,
  PENDING_LOGOUT_STORAGE_KEY,
  resetCloudSyncMemo,
  SEAL_MIGRATED_STORAGE_KEY,
  SESSION_SEAL_STORAGE_KEY,
} from '../src/platform/cloudSync';
import { resetDbStateForTests, setActiveStorageScope } from '../src/platform/db';
import {
  scopeEpochGuard,
  StaleScopeEpochError,
} from '../src/platform/scopeEpochGuard';
import { deflateRawSync } from '../src/platform/zipBuilder';
import {
  getStrataEngineSlot,
  resetStrataEngineSlot,
  StrataEngineNotConnectedError,
} from '../src/engine-slot';
import type { InktropeActor, StudioLocale } from '../src/types/studio';

// Canonical Bölüm 1.2 forbidden user-copy patterns (self-contained so Vitest does not re-run i18n suite)
const CASE_SENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
  /(?<![\p{L}\p{N}_])USE_3D_RIG(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])BYOK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])MULTIPLY(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])TMJ(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])IK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])PSD(?![\p{L}\p{N}_])/u,
];

const CASE_INSENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
  /(?<![\p{L}\p{N}_])k[aâ]ğ[ıiIİ]t\s*studio(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kag[ıiIİ]t[\s-]*studio(?![\p{L}\p{N}_])/iu,
  /\.kag[ıiIİ]t(?:\.z[ıiIİ]p|25d)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])2601\s*TL(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])A4\s*(?:defter|flipbook|taray[ıiIİ]c[ıiIİ]|cep|k[aâ][gğ][ıiIİ]t\s*tarama)\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])flipbooks?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:soğan\s*zar\p{L}*|onion\s*skins?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kare\s*kare\s*[çc][ıiIİ]z\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])k[aâ]ğ[ıiIİ]t\s*kamera\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])paper\s*cameras?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])7\s*(?:evrensel\s*)?yarat[ıiIİ]k\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kukla\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])talking\s*puppets?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])mini\s*films?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])1\s*[–-]\s*6\s*(?:oyuncu\p{L}*|actors?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])AI\s*Helpers?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:GLBs?|glTF|QuadriFlow|TRELLIS(?:\.2)?|TripoSG|MV-Adapter|SAM-?2(?:\.1)?|DINOv3)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:DQS|Dual\s*Quaternion|ARAP|XPBD|Verlet|CDT|Delaunay|Biharmonic|FFD|FACS|PSD\s*Morph)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:psd_[a-z0-9_]+)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:blendshapes?|vert(?:ex|ices)|voxels?|non-?manifold|watertight|subsurf|sobel|inverted\s*hulls?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:WebGL2?|VRAM|draw\s*calls?|scanlines?|rasterizers?|shaders?|UV\s*atlas|Poisson|Laplacian|Pl[üu]cker|albedo)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:skinning|weight\s*maps?|pin\s*layouts?|bone\s*chains?|visemes?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])rig(?:s|ged|ging)?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:FPS|G-?Pen|X-?Sheet|mesh(?:es)?|keyframes?|sprite\s*sheets?|WebM|ProRes)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])16\s*:\s*9(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])kement\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])tutma\s*:?\s*[×x]\s*\d+(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:Gemini\s*API|API\s*Key|APIs?|OAuth2?|Cloudflare|Workers\s*AI|Modal\s*GPU|RunPod|Hetzner|Neurons)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:IndexedDB|OPFS|localStorage|sessionStorage|Service\s*Worker|BroadcastChannel|DOMException|AbortController|SQLite|ChunkLoadError)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:CORS|CSRF|PBKDF2|PKCE|Base64(?:URL)?|MIME|SVGs?|XSS|JSONB?)(?![\p{L}\p{N}_])/iu,
];

function findForbiddenCopyMatches(text: string): RegExp[] {
  const trLower = text.normalize('NFC').toLocaleLowerCase('tr-TR');
  const hits: RegExp[] = [];
  for (const pat of CASE_SENSITIVE_FORBIDDEN_PATTERNS) {
    if (pat.test(text)) hits.push(pat);
  }
  for (const pat of CASE_INSENSITIVE_FORBIDDEN_PATTERNS) {
    if (pat.test(text) || pat.test(trLower)) hits.push(pat);
  }
  return hits;
}

const ORIGIN = 'https://inktrope.com';
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;

function makeMinimalPngBytes(width = 8, height = 8): Uint8Array {
  const bytes = new Uint8Array([
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, width, 0x00, 0x00, 0x00, height,
    0x08, 0x06, 0x00, 0x00, 0x00,
    0x1f, 0x15, 0xc4, 0x89,
    0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54,
    0x78, 0x9c, 0x63, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01,
    0x0d, 0x0a, 0x2d, 0xb4,
    0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
    0xae, 0x42, 0x60, 0x82,
  ]);
  return bytes;
}

function makeMinimalPngDataUrl(): string {
  const b = makeMinimalPngBytes();
  let bin = '';
  for (let i = 0; i < b.length; i++) bin += String.fromCharCode(b[i]);
  return `data:image/png;base64,${btoa(bin)}`;
}

function makeMinimalWavBlob(sampleRate = 8000, durationSec = 0.5): Blob {
  const frameCount = Math.floor(sampleRate * durationSec);
  const dataSize = frameCount * 2;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);
  for (let i = 0; i < frameCount; i++) {
    const val = Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 12000);
    view.setInt16(44 + i * 2, val, true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}

function extractVisibleText(html: string): string {
  return html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#x27;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

function makeSampleActor(overrides?: Partial<InktropeActor>): InktropeActor {
  const now = '2026-12-26T12:00:00.000Z';
  return {
    id: 'act_baron_p5',
    schemaVersion: 2,
    name: 'Şapkalı Baron',
    sourceKind: 'sample',
    sourceBlobKey: 'blob_baron_p5',
    width: 1024,
    height: 1024,
    gateStates: createDefaultGateStates(),
    gate0: null,
    gate1: null,
    gate2: null,
    sceneDraft: createDefaultSceneDraft(),
    createdAt: now,
    updatedAt: now,
    ...overrides,
  };
}

interface MockSharedRow {
  id: string;
  kind: string;
  payload_b64: string;
  mime_type: string;
  byte_size: number;
  ip_hash: string;
  created_at: number;
  expires_at: number;
}

class MockShareD1 {
  shared = new Map<string, MockSharedRow>();
  rateLimits = new Map<string, { hit_count: number; reset_at: number }>();

  prepare(rawSql: string) {
    const sql = rawSql.replace(/\s+/g, ' ').trim();
    const self = this;
    const makeStmt = (p: unknown[]) => ({
      bind(...next: unknown[]) {
        return makeStmt(next);
      },
      async first() {
        if (sql.startsWith('INSERT INTO edge_rate_limits')) {
          const [key, resetAt, nowMs] = p as [string, number, number];
          const prev = self.rateLimits.get(key);
          if (!prev || prev.reset_at <= nowMs) {
            const next = { hit_count: 1, reset_at: resetAt };
            self.rateLimits.set(key, next);
            return next;
          }
          prev.hit_count += 1;
          return prev;
        }
        if (sql === 'SELECT COUNT(*) as cnt FROM shared_snapshots WHERE ip_hash = ? AND created_at > ?') {
          const [ipHash, since] = p as [string, number];
          let cnt = 0;
          for (const row of self.shared.values()) {
            if (row.ip_hash === ipHash && row.created_at > since) cnt += 1;
          }
          return { cnt };
        }
        if (sql.startsWith('SELECT id, kind, payload_b64, mime_type, byte_size, expires_at FROM shared_snapshots WHERE id = ?')) {
          return self.shared.get(String(p[0])) ?? null;
        }
        return null;
      },
      async all() {
        return { results: [] };
      },
      async run() {
        if (sql.startsWith('CREATE TABLE IF NOT EXISTS shared_snapshots')) {
          return { success: true };
        }
        if (sql.startsWith('DELETE FROM shared_snapshots WHERE expires_at < ?')) {
          const now = Number(p[0]);
          for (const [k, row] of self.shared.entries()) {
            if (row.expires_at < now) self.shared.delete(k);
          }
          return { success: true };
        }
        if (sql.startsWith('INSERT INTO shared_snapshots (')) {
          const [id, kind, payload_b64, mime_type, byte_size, ip_hash, created_at, expires_at] =
            p as [string, string, string, string, number, string, number, number];
          self.shared.set(id, {
            id,
            kind,
            payload_b64,
            mime_type,
            byte_size,
            ip_hash,
            created_at,
            expires_at,
          });
          return { success: true };
        }
        return { success: true };
      },
    });
    return makeStmt([]);
  }
}

describe('Paket P5 — UI Surfaces, Single Source of Truth, Drafts, Routing & Share Round-Trip', () => {
  beforeEach(() => {
    cancelPendingPersistenceTimers();
    resetStrataEngineSlot();
    useStudioStore.setState({
      ready: true,
      actors: [],
      activeActorId: null,
      activeSurface: 'showcase',
      activeShareId: null,
      theme: 'cinema',
      locale: 'tr',
      cloudUser: null,
      cloudSyncStatus: 'guest',
      toast: null,
      engineCapabilities: getStrataEngineSlot().getCapabilities(),
      engineHealth: null,
    });
  });

  afterEach(() => {
    cancelPendingPersistenceTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('preserves activeActorId and actors across showcase, cast, studio, and all 3 tabs (#35)', async () => {
    const pngBlob = new Blob([makeMinimalPngBytes()], { type: 'image/png' });
    const created = await useStudioStore.getState().createActorFromBlob({
      name: 'Deniz',
      sourceKind: 'digital-file',
      blob: pngBlob,
      width: 512,
      height: 512,
    });

    expect(useStudioStore.getState().activeActorId).toBe(created.id);
    expect(useStudioStore.getState().actors).toHaveLength(1);

    useStudioStore.getState().openActorStudio(created.id);
    expect(useStudioStore.getState().activeSurface).toBe('studio');
    expect(useStudioStore.getState().activeActorId).toBe(created.id);

    // Render all 3 tabs without mutating or losing activeActorId
    const sheetHtml = renderToStaticMarkup(
      React.createElement(ActorStudioView, {
        actorId: created.id,
        initialTab: 'sheet',
        initialPreviewUrl: 'blob:mock-preview',
      })
    );
    const xrayHtml = renderToStaticMarkup(
      React.createElement(ActorStudioView, {
        actorId: created.id,
        initialTab: 'xray',
        initialXRayOn: true,
        initialPreviewUrl: 'blob:mock-preview',
      })
    );
    const sceneHtml = renderToStaticMarkup(
      React.createElement(ActorStudioView, {
        actorId: created.id,
        initialTab: 'scene',
        initialPreviewUrl: 'blob:mock-preview',
      })
    );
    expect(sheetHtml).toContain('Deniz');
    expect(xrayHtml).toContain('Deniz');
    expect(sceneHtml).toContain('Deniz');

    useStudioStore.getState().setSurface('cast');
    expect(useStudioStore.getState().activeActorId).toBe(created.id);
    expect(useStudioStore.getState().actors[0].id).toBe(created.id);

    useStudioStore.getState().setSurface('showcase');
    expect(useStudioStore.getState().activeActorId).toBe(created.id);
    expect(useStudioStore.getState().actors).toHaveLength(1);
  });

  it('renders all 4 surfaces and all 3 studio tabs cleanly in TR and EN with zero jargon and no fake X-Ray sliders/bones', () => {
    const actor = makeSampleActor({
      sceneDraft: {
        activePreset: 'wave',
        speech: { kind: 'text', text: 'Merhaba!', locale: 'tr' },
        autoBlink: true,
        eyeFollowEnabled: true,
        eyeTargetNormalized: { x: 0.82, y: 0.5 },
        clips: [{ id: 'clip_1', preset: 'wave', startSec: 0, durationSec: 8 }],
      },
    });
    const sampleSnapshot: ActorShowcaseSnapshot = {
      v: 2,
      kind: 'actor-showcase',
      actorName: actor.name,
      sourceKind: 'sample',
      sourceImageDataUrl: makeMinimalPngDataUrl(),
      width: actor.width,
      height: actor.height,
      gateStates: actor.gateStates,
      scenePreset: 'wave',
      speechText: 'Merhaba!',
      createdAt: actor.createdAt,
    };

    const noop = () => {};
    const locales: readonly StudioLocale[] = ['tr', 'en'];

    for (const locale of locales) {
      useStudioStore.setState({
        locale,
        actors: [actor],
        activeActorId: actor.id,
      });

      const views: Array<[string, string]> = [
        ['ShowcaseHome', renderToStaticMarkup(React.createElement(ShowcaseHome))],
        ['CastRosterView', renderToStaticMarkup(React.createElement(CastRosterView))],
        [
          'ActorStudioView:missing',
          renderToStaticMarkup(
            React.createElement(ActorStudioView, { missingActorId: 'act_unknown' })
          ),
        ],
        [
          'CharacterSheetTab',
          renderToStaticMarkup(
            React.createElement(CharacterSheetTab, {
              actor,
              previewUrl: 'blob:test',
              previewMissing: false,
              shareResult: {
                url: 'https://inktrope.com/s/AbCdEf123456',
                shareId: 'AbCdEf123456',
                offlineFallback: false,
              },
              onShareResult: noop,
              onOpenShare: noop,
            })
          ),
        ],
        [
          'LiveActorXRayTab:off',
          renderToStaticMarkup(
            React.createElement(LiveActorXRayTab, {
              actor,
              previewUrl: 'blob:test',
              previewMissing: false,
              defaultXRayOn: false,
            })
          ),
        ],
        [
          'LiveActorXRayTab:on',
          renderToStaticMarkup(
            React.createElement(LiveActorXRayTab, {
              actor,
              previewUrl: 'blob:test',
              previewMissing: false,
              defaultXRayOn: true,
            })
          ),
        ],
        [
          'SceneDirectorTab',
          renderToStaticMarkup(
            React.createElement(SceneDirectorTab, {
              actor,
              previewUrl: 'blob:test',
              previewMissing: false,
              shareResult: null,
              onShareResult: noop,
              onOpenShare: noop,
            })
          ),
        ],
        [
          'ShareShowcaseView:loading',
          renderToStaticMarkup(
            React.createElement(ShareShowcaseView, { initialStatus: 'loading' })
          ),
        ],
        [
          'ShareShowcaseView:not-found',
          renderToStaticMarkup(
            React.createElement(ShareShowcaseView, { initialStatus: 'not-found' })
          ),
        ],
        [
          'ShareShowcaseView:invalid',
          renderToStaticMarkup(
            React.createElement(ShareShowcaseView, { initialStatus: 'invalid' })
          ),
        ],
        [
          'ShareShowcaseView:error',
          renderToStaticMarkup(
            React.createElement(ShareShowcaseView, {
              shareId: 'AbCdEf123456',
              initialStatus: 'error',
            })
          ),
        ],
        [
          'ShareShowcaseView:ok:sheet',
          renderToStaticMarkup(
            React.createElement(ShareShowcaseView, {
              initialSnapshot: sampleSnapshot,
              initialCompareView: 'sheet',
            })
          ),
        ],
        [
          'ShareShowcaseView:ok:xray',
          renderToStaticMarkup(
            React.createElement(ShareShowcaseView, {
              initialSnapshot: sampleSnapshot,
              initialCompareView: 'xray',
            })
          ),
        ],
        [
          'ShareShowcaseView:ok:scene',
          renderToStaticMarkup(
            React.createElement(ShareShowcaseView, {
              initialSnapshot: sampleSnapshot,
              initialCompareView: 'scene',
            })
          ),
        ],
      ];

      for (const [label, html] of views) {
        expect(html.length, `${locale}:${label}`).toBeGreaterThan(50);
        const visibleText = extractVisibleText(html);
        const hits = findForbiddenCopyMatches(visibleText);
        expect(hits, `Forbidden jargon in ${locale}:${label} -> "${visibleText}"`).toEqual([]);
      }

      // Verify locale actually rendered (TR vs EN) across all surfaces
      const showcaseHtml = views.find(([name]) => name === 'ShowcaseHome')![1];
      expect(showcaseHtml).toContain(
        locale === 'tr' ? 'Çizgin sende kalsın.' : 'Keep your line.'
      );
      const castHtml = views.find(([name]) => name === 'CastRosterView')![1];
      expect(castHtml).toContain(locale === 'tr' ? 'Kadrom' : 'My Cast');
      expect(castHtml).toContain(locale === 'tr' ? 'Paylaş' : 'Share');
      expect(castHtml).toContain(actor.name);

      // Verify X-Ray ON has ZERO sliders, ZERO fake bone SVGs, and ALL 8 layer slots + eye tracking
      const xrayOnHtml = views.find(([name]) => name === 'LiveActorXRayTab:on')![1];
      expect(xrayOnHtml).not.toMatch(/type="range"/i);
      expect(xrayOnHtml).not.toMatch(/<line\b/i);
      expect(xrayOnHtml).not.toMatch(/bone|skeleton-joint|rig-node/i);
      expect(xrayOnHtml).toContain('role="switch"');
      expect(xrayOnHtml).toContain('aria-checked="true"');
      expect(xrayOnHtml).toContain('data-xray-layer="backHair"');
      expect(xrayOnHtml).toContain('data-xray-layer="leftLeg"');
      expect(xrayOnHtml).toContain('data-xray-layer="rightLeg"');
      expect(xrayOnHtml).toContain('data-xray-layer="torso"');
      expect(xrayOnHtml).toContain('data-xray-layer="leftArm"');
      expect(xrayOnHtml).toContain('data-xray-layer="rightArm"');
      expect(xrayOnHtml).toContain('data-xray-layer="head"');
      expect(xrayOnHtml).toContain('data-xray-layer="heldProp"');
      expect(xrayOnHtml).toContain('data-xray-eye-slot="true"');

      // Verify Character Sheet has all 5 angle slots and 4 expression slots
      const sheetHtml = views.find(([name]) => name === 'CharacterSheetTab')![1];
      expect(sheetHtml).toContain(locale === 'tr' ? 'Karakter Açıları' : 'Character Angles');
      for (const angle of ['front', 'threeQuarterLeft', 'threeQuarterRight', 'profile90', 'back180']) {
        expect(sheetHtml).toContain(`data-angle-slot="${angle}"`);
      }
      for (const expr of ['blink', 'talk', 'mouthO', 'mouthClosed']) {
        expect(sheetHtml).toContain(`data-expression-slot="${expr}"`);
      }

      // Verify Scene Director has NO fake progress bar
      const sceneHtml = views.find(([name]) => name === 'SceneDirectorTab')![1];
      expect(sceneHtml).not.toMatch(/<progress\b|role="progressbar"/i);
      expect(sceneHtml).toContain('00:00 / 00:08');
      expect(sceneHtml).toContain('placeholder:text-ink-muted');
      expect(sceneHtml).toContain(locale === 'tr' ? 'Sade Zaman Şeridi' : 'Simple Timeline');

      // Verify Share Showcase OK includes primary CTA and slider
      const shareOkHtml = views.find(([name]) => name === 'ShareShowcaseView:ok:scene')![1];
      expect(shareOkHtml).toContain('role="slider"');
      expect(shareOkHtml).toContain(
        locale === 'tr' ? 'Kendi çizimini canlandır →' : 'Animate your own drawing →'
      );
    }
  });

  it('persists Gate-3 sceneDraft updates & validated WAV audio and blocks fake MP4 exports when disconnected', async () => {
    const actor = makeSampleActor();
    useStudioStore.getState().addActor(actor);

    useStudioStore.getState().updateActorSceneDraft(actor.id, {
      activePreset: 'turn360',
      speech: { kind: 'text', text: 'Selam dünya', locale: 'tr' },
      autoBlink: false,
      eyeFollowEnabled: true,
      eyeTargetNormalized: { x: 0.25, y: 0.75 },
      clips: [{ id: 'clip_main', preset: 'turn360', startSec: 0, durationSec: 12 }],
    });

    // Switch surfaces to confirm draft survives navigation
    useStudioStore.getState().setSurface('cast');
    useStudioStore.getState().setSurface('showcase');
    useStudioStore.getState().openActorStudio(actor.id);

    const saved = useStudioStore.getState().actors.find((a) => a.id === actor.id)!;
    expect(saved.sceneDraft.activePreset).toBe('turn360');
    expect(saved.sceneDraft.speech).toEqual({
      kind: 'text',
      text: 'Selam dünya',
      locale: 'tr',
    });
    expect(saved.sceneDraft.autoBlink).toBe(false);
    expect(saved.sceneDraft.eyeTargetNormalized).toEqual({ x: 0.25, y: 0.75 });
    expect(saved.sceneDraft.clips[0].durationSec).toBe(12);

    // Real WAV audio attaches cleanly and records true duration
    const wavRes = await useStudioStore
      .getState()
      .attachSceneSpeechAudio(actor.id, makeMinimalWavBlob(8000, 0.5));
    expect(wavRes.mime).toBe('audio/wav');
    expect(wavRes.durationSec).toBeCloseTo(0.5, 2);
    expect(useStudioStore.getState().actors[0].sceneDraft.speech).toEqual({
      kind: 'audio',
      audioBlobKey: wavRes.audioBlobKey,
      durationSec: wavRes.durationSec,
    });

    // SVG / fake audio markup is rejected honestly
    await expect(
      useStudioStore
        .getState()
        .attachSceneSpeechAudio(
          actor.id,
          new Blob(['<svg xmlns="http://www.w3.org/2000/svg"></svg>'], { type: 'audio/wav' })
        )
    ).rejects.toThrow();

    // Disconnected engine strictly throws ENGINE_NOT_CONNECTED (0 fake MP4!)
    const slot = getStrataEngineSlot();
    expect(slot.getCapabilities().connectionState).toBe('disconnected');
    expect(slot.getCapabilities().supportedExports).toEqual([]);
    await expect(
      slot.renderGate3Export({
        actorId: actor.id,
        gate2: {
          gate: 'gate2',
          actorId: actor.id,
          rigPackageUri: 'strata://disconnected',
          layers: [],
          torsoBackFilled: true,
          xraySummary: {
            requiredLayerCount: 7,
            hasHeldPropLayer: false,
            layerCount: 7,
            triangleCount: 2048,
            boneCount: 46,
            hasSpringPhysics: true,
            weightModel: 'biharmonic',
            hasVolumeCages: false,
            volumeCageRoles: [],
            hasEyeAimBox: true,
          },
          completedAt: actor.createdAt,
        },
        scene: saved.sceneDraft,
        format: 'mp4',
        aiUsagePercent: 0,
        renderBackend: 'deterministic-cpu',
      })
    ).rejects.toBeInstanceOf(StrataEngineNotConnectedError);
  });

  it('resolves /, /cast, /studio/:id, /s/:id and redirects legacy /?s=<id> -> /s/<id>', () => {
    expect(resolveAppRoute('/')).toEqual({
      surface: 'showcase',
      actorId: null,
      shareId: null,
      redirectPath: null,
    });
    expect(resolveAppRoute('/cast/')).toEqual({
      surface: 'cast',
      actorId: null,
      shareId: null,
      redirectPath: null,
    });
    expect(resolveAppRoute('/studio/act%2042')).toEqual({
      surface: 'studio',
      actorId: 'act 42',
      shareId: null,
      redirectPath: null,
    });
    expect(resolveAppRoute('/s/AbCdEf123456')).toEqual({
      surface: 'share',
      actorId: null,
      shareId: 'AbCdEf123456',
      redirectPath: null,
    });
    expect(resolveAppRoute('/', '?s=AbCdEf123456')).toEqual({
      surface: 'share',
      actorId: null,
      shareId: 'AbCdEf123456',
      redirectPath: '/s/AbCdEf123456',
    });

    const token = encodeActorShowcaseToken({
      actorName: 'HashBaron',
      sourceKind: 'sample',
      width: 512,
      height: 512,
      gateStates: createDefaultGateStates(),
      createdAt: '2026-12-26T12:00:00.000Z',
    });
    expect(resolveAppRoute('/', '', `#inktrope=${token}`)).toEqual({
      surface: 'share',
      actorId: null,
      shareId: null,
      redirectPath: null,
    });
    expect(decodeActorShowcaseToken(`#inktrope=${token}`)?.actorName).toBe('HashBaron');

    expect(buildAppPath('showcase', null)).toBe('/');
    expect(buildAppPath('cast', null)).toBe('/cast');
    expect(buildAppPath('studio', 'act 42')).toBe('/studio/act%2042');
    expect(buildAppPath('share', null, 'AbCdEf123456')).toBe('/s/AbCdEf123456');
  });

  it('completes a real end-to-end POST -> GET round-trip through worker/index.js handleShare with dotless Base64URL actor-showcase payload', async () => {
    const db = new MockShareD1();
    const env = { DB: db };
    const ctx = { waitUntil: vi.fn() };
    const capturedPosts: Array<{ kind?: unknown; mimeType?: unknown; payloadB64?: unknown }> = [];

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL, init?: RequestInit) => {
        const urlStr = String(input);
        const fullUrl = urlStr.startsWith('http') ? urlStr : `${ORIGIN}${urlStr}`;
        if (init?.method === 'POST' && fullUrl.endsWith('/api/share')) {
          capturedPosts.push(JSON.parse(String(init.body || '{}')));
        }
        const headers = new Headers(init?.headers);
        if (init?.method === 'POST' && !headers.has('Origin')) {
          headers.set('Origin', ORIGIN);
        }
        headers.set('CF-Connecting-IP', '203.0.113.55');
        const request = new Request(fullUrl, { ...init, headers });
        return await worker.fetch(request, env, ctx);
      })
    );

    const pngBlob = new Blob([makeMinimalPngBytes()], { type: 'image/png' });
    const actor = await useStudioStore.getState().createActorFromBlob({
      name: 'Şapkalı Baron',
      sourceKind: 'sample',
      blob: pngBlob,
      width: 512,
      height: 512,
    });
    useStudioStore.getState().updateActorSceneDraft(actor.id, {
      activePreset: 'wave',
      speech: { kind: 'text', text: 'Merhaba!', locale: 'tr' },
    });

    const shareRes = await useStudioStore.getState().shareActorShowcase(actor.id);
    expect(shareRes.offlineFallback).toBe(false);
    expect(shareRes.shareId).toMatch(/^[A-Za-z0-9_-]{6,32}$/);
    expect(shareRes.url).toContain(`/s/${shareRes.shareId}`);

    expect(capturedPosts).toHaveLength(1);
    expect(capturedPosts[0].kind).toBe('actor-showcase');
    expect(capturedPosts[0].mimeType).toBe('application/x-inktrope-actor-showcase');
    expect(typeof capturedPosts[0].payloadB64).toBe('string');
    expect(capturedPosts[0].payloadB64 as string).toMatch(BASE64URL_RE);
    expect(capturedPosts[0].payloadB64 as string).not.toContain('.');

    // Round-trip GET /api/share/:id
    const fetched = await fetchShareShowcaseResult(shareRes.shareId!);
    expect(fetched.status).toBe('ok');
    if (fetched.status === 'ok') {
      expect(fetched.sourceKind).toBe('actor-showcase');
      expect(fetched.snapshot.actorName).toBe('Şapkalı Baron');
      expect(fetched.snapshot.scenePreset).toBe('wave');
      expect(fetched.snapshot.speechText).toBe('Merhaba!');
      expect(fetched.snapshot.sourceImageDataUrl).toMatch(/^data:image\/png;base64,/);
    }

    // Unknown ID yields honest not-found status
    const missing = await fetchShareShowcaseResult('MissingId999');
    expect(missing.status).toBe('not-found');
  });

  it('keeps SwUpdateBanner in top flow (shrink-0, never fixed bottom)', () => {
    const html = renderToStaticMarkup(
      React.createElement(SwUpdateBanner, {
        reloading: false,
        onReload: () => {},
        onDismiss: () => {},
      })
    );
    expect(html).toContain('shrink-0');
    expect(html).not.toMatch(/fixed\s+bottom-|bottom-\d+/);
    expect(html).toContain('min-h-[44px]');
  });

  it('aborts fetchShareShowcaseResult via external AbortSignal and cleans up listener (P5-D1)', async () => {
    // 1. Pre-aborted signal rejects immediately without calling fetch
    const preCtrl = new AbortController();
    preCtrl.abort();
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);

    await expect(
      fetchShareShowcaseResult('AbCdEf123456', { signal: preCtrl.signal })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(fetchSpy).not.toHaveBeenCalled();

    // 2. In-flight abort propagates to fetch signal and removes external abort listener
    const ctrl = new AbortController();
    const removeListenerSpy = vi.spyOn(ctrl.signal, 'removeEventListener');
    let capturedSignal: AbortSignal | undefined;

    vi.stubGlobal(
      'fetch',
      vi.fn((_input: string | URL, init?: RequestInit) => {
        capturedSignal = init?.signal ?? undefined;
        return new Promise<Response>((_resolve, reject) => {
          capturedSignal?.addEventListener(
            'abort',
            () => {
              const err = new Error('Aborted');
              err.name = 'AbortError';
              reject(err);
            },
            { once: true }
          );
        });
      })
    );

    const pending = fetchShareShowcaseResult('AbCdEf123456', { signal: ctrl.signal });
    expect(capturedSignal?.aborted).toBe(false);
    ctrl.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(capturedSignal?.aborted).toBe(true);
    expect(removeListenerSpy).toHaveBeenCalledWith('abort', expect.any(Function));
  });

  it('decodes backward-compatible project and stage-image share payloads and renders ShareShowcaseView cleanly (P5-D7)', async () => {
    const encodeLegacy = (obj: Record<string, unknown>) => {
      const jsonBytes = new TextEncoder().encode(JSON.stringify(obj));
      const deflated = deflateRawSync(jsonBytes);
      let bin = '';
      for (let i = 0; i < deflated.length; i++) bin += String.fromCharCode(deflated[i]);
      return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
    };

    const projectPayloadB64 = encodeLegacy({
      name: 'Eski Proje Oyuncusu',
      imageDataUrl: makeMinimalPngDataUrl(),
      width: 640,
      height: 480,
      createdAt: '2026-12-20T10:00:00.000Z',
    });
    const stagePayloadB64 = encodeLegacy({
      title: 'Eski Sahne Karesi',
      stageImageDataUrl: makeMinimalPngDataUrl(),
      width: 800,
      height: 600,
      createdAt: '2026-12-21T10:00:00.000Z',
    });

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL) => {
        const url = String(input);
        if (url.endsWith('/ProjectOld01')) {
          return new Response(
            JSON.stringify({ kind: 'project', payloadB64: projectPayloadB64 }),
            { status: 200, headers: { 'Content-Type': 'application/json' } }
          );
        }
        return new Response(
          JSON.stringify({ kind: 'stage-image', payloadB64: stagePayloadB64 }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      })
    );

    const projectRes = await fetchShareShowcaseResult('ProjectOld01');
    expect(projectRes.status).toBe('ok');
    if (projectRes.status === 'ok') {
      expect(projectRes.sourceKind).toBe('project');
      expect(projectRes.snapshot.actorName).toBe('Eski Proje Oyuncusu');
      expect(projectRes.snapshot.sourceImageDataUrl).toMatch(/^data:image\/png;base64,/);

      const html = renderToStaticMarkup(
        React.createElement(ShareShowcaseView, {
          initialSnapshot: projectRes.snapshot,
          initialSourceKind: projectRes.sourceKind,
          initialCompareView: 'sheet',
        })
      );
      expect(html).toContain('Eski Proje Oyuncusu');
      expect(html).toContain('Bu eski sürüm paylaşım bağlantısı');
      expect(findForbiddenCopyMatches(extractVisibleText(html))).toEqual([]);
    }

    const stageRes = await fetchShareShowcaseResult('StageImgOld2');
    expect(stageRes.status).toBe('ok');
    if (stageRes.status === 'ok') {
      expect(stageRes.sourceKind).toBe('stage-image');
      expect(stageRes.snapshot.actorName).toBe('Eski Sahne Karesi');
      expect(stageRes.snapshot.sourceImageDataUrl).toMatch(/^data:image\/png;base64,/);

      const html = renderToStaticMarkup(
        React.createElement(ShareShowcaseView, {
          initialSnapshot: stageRes.snapshot,
          initialSourceKind: stageRes.sourceKind,
          initialCompareView: 'xray',
        })
      );
      expect(html).toContain('Eski Sahne Karesi');
      expect(html).toContain('Bu eski sürüm paylaşım bağlantısı');
      expect(findForbiddenCopyMatches(extractVisibleText(html))).toEqual([]);
    }
  });

  it('rejects shareActorShowcase on post-await scope change and aborts outgoing fetch signal (P5-D2)', async () => {
    scopeEpochGuard.resetForTests('guest');
    const actor = makeSampleActor({ id: 'act_scope_share', sourceBlobKey: null });
    useStudioStore.getState().addActor(actor);

    // 1. In-flight abort + StaleScopeEpochError when auth scope changes during POST /api/share
    let capturedSignal: AbortSignal | undefined;
    let resolveFetch!: (res: Response) => void;
    vi.stubGlobal(
      'fetch',
      vi.fn((_input: string | URL, init?: RequestInit) => {
        capturedSignal = init?.signal ?? undefined;
        return new Promise<Response>((resolve) => {
          resolveFetch = resolve;
        });
      })
    );

    const sharePromise = useStudioStore.getState().shareActorShowcase(actor.id);
    await Promise.resolve();
    expect(capturedSignal).toBeDefined();
    expect(capturedSignal?.aborted).toBe(false);

    scopeEpochGuard.advanceAuthScope('user_switched_scope');
    expect(capturedSignal?.aborted).toBe(true);

    // Even if fetch ignores abort and resolves after scope change, post-await guard must reject
    resolveFetch(
      new Response(JSON.stringify({ id: 'ShouldBeRejected1' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    await expect(sharePromise).rejects.toBeInstanceOf(StaleScopeEpochError);

    // 2. Direct publishActorShowcaseShare rejects with AbortError on pre-aborted signal
    const abortedCtrl = new AbortController();
    abortedCtrl.abort();
    await expect(
      publishActorShowcaseShare(
        {
          actorName: 'Aborted',
          sourceKind: 'sample',
          width: 512,
          height: 512,
          gateStates: createDefaultGateStates(),
          createdAt: '2026-12-26T12:00:00.000Z',
        },
        { signal: abortedCtrl.signal }
      )
    ).rejects.toMatchObject({ name: 'AbortError' });

    scopeEpochGuard.resetForTests('guest');
  });

  it('enforces ActorStudioView key={actor.id}, ShareShowcaseView tabpanel/focus-visible/8 layers, hash cleanup, and calm copy (P5-D2..D7)', () => {
    const actor = makeSampleActor();
    useStudioStore.setState({
      locale: 'tr',
      actors: [actor],
      activeActorId: actor.id,
    });

    // 1. ActorStudioView wires key={actor.id} to all 3 tabs
    const studioSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/studio/ActorStudioView.tsx'),
      'utf8'
    );
    expect(studioSrc).toMatch(/<CharacterSheetTab[\s\S]*?key=\{actor\.id\}/);
    expect(studioSrc).toMatch(/<LiveActorXRayTab[\s\S]*?key=\{actor\.id\}/);
    expect(studioSrc).toMatch(/<SceneDirectorTab[\s\S]*?key=\{actor\.id\}/);
    expect(studioSrc).toContain('tabRefs.current[nextId]?.focus()');

    // 2. ShareShowcaseView ARIA tablist/tabpanel, roving tabindex, focus-visible ring, and all 8 X-Ray layers
    const snap: ActorShowcaseSnapshot = {
      v: 2,
      kind: 'actor-showcase',
      actorName: actor.name,
      sourceKind: 'sample',
      sourceImageDataUrl: makeMinimalPngDataUrl(),
      width: 512,
      height: 512,
      gateStates: createDefaultGateStates(),
      scenePreset: 'wave',
      createdAt: actor.createdAt,
    };
    const shareXrayHtml = renderToStaticMarkup(
      React.createElement(ShareShowcaseView, {
        initialSnapshot: snap,
        initialCompareView: 'xray',
      })
    );
    expect(shareXrayHtml).toContain('role="tablist"');
    expect(shareXrayHtml).toContain('role="tabpanel"');
    expect(shareXrayHtml).toContain('id="share-compare-tab-xray"');
    expect(shareXrayHtml).toContain('aria-controls="share-compare-panel-xray"');
    expect(shareXrayHtml).toContain('aria-labelledby="share-compare-tab-xray"');
    expect(shareXrayHtml).toContain('tabindex="0"');
    expect(shareXrayHtml).toContain('tabindex="-1"');
    expect(shareXrayHtml).toContain('focus-visible:ring-2');
    expect(shareXrayHtml).toContain('focus-visible:ring-accent-sketch');
    expect(shareXrayHtml).toContain('focus-visible:ring-offset-2');
    for (const label of [
      'Arka Saç',
      'Sol Bacak',
      'Sağ Bacak',
      'Gövde',
      'Sol Kol',
      'Sağ Kol',
      'Baş',
      'Elindeki Nesne',
    ]) {
      expect(shareXrayHtml).toContain(label);
    }

    // 3. OFF switches use high-contrast bg-ink-muted thumb & border-ink-muted track
    const xrayOffHtml = renderToStaticMarkup(
      React.createElement(LiveActorXRayTab, {
        actor,
        previewUrl: 'blob:test',
        previewMissing: false,
        defaultXRayOn: false,
      })
    );
    expect(xrayOffHtml).toContain('border-ink-muted bg-subtle');
    expect(xrayOffHtml).toContain('bg-ink-muted');

    // 4. Calm copy: studioReadySlotHint appears only ONCE and repeated "Hazır yuva" spam is gone (P6-D9)
    const sheetHtml = renderToStaticMarkup(
      React.createElement(CharacterSheetTab, {
        actor,
        previewUrl: 'blob:test',
        previewMissing: false,
        shareResult: null,
        onShareResult: () => {},
        onOpenShare: () => {},
      })
    );
    const xrayOnHtml = renderToStaticMarkup(
      React.createElement(LiveActorXRayTab, {
        actor,
        previewUrl: 'blob:test',
        previewMissing: false,
        defaultXRayOn: true,
      })
    );
    const fullHint = 'STRATA 2.5D motor bağlantısına hazır';
    expect(sheetHtml.split(fullHint).length - 1).toBe(1);
    expect(xrayOnHtml.split(fullHint).length - 1).toBe(1);
    expect(sheetHtml).not.toContain('Hazır yuva');
    expect(xrayOnHtml).not.toContain('Hazır yuva');

    // 5. Legacy #inktrope= / #kagit= share hash is stripped on navigation to /, /cast, /studio/:id
    expect(
      resolveNextHistoryUrl({
        surface: 'showcase',
        activeActorId: null,
        activeShareId: null,
        currentPathname: '/',
        currentSearch: '',
        currentHash: '#inktrope=abc123',
      })
    ).toBe('/');
    expect(
      resolveNextHistoryUrl({
        surface: 'cast',
        activeActorId: null,
        activeShareId: null,
        currentPathname: '/',
        currentSearch: '',
        currentHash: '#inktrope=abc123',
      })
    ).toBe('/cast');
    expect(
      resolveNextHistoryUrl({
        surface: 'studio',
        activeActorId: 'act_1',
        activeShareId: null,
        currentPathname: '/',
        currentSearch: '',
        currentHash: '#kagit=legacy123',
      })
    ).toBe('/studio/act_1');
  });

  it('enforces P6-D5/D6/D7/D8/D10 fixes: separated share sheet groups, zero-padding clip panes, LegalPolicyModal ARIA tabs, and App.tsx auth/popstate order', () => {
    const actor = makeSampleActor();
    useStudioStore.setState({
      locale: 'tr',
      actors: [actor],
      activeActorId: actor.id,
      legalModalOpen: true,
      legalTab: 'privacy',
    });

    // 1. P6-D8: ShareShowcaseView separates 5 angles & 4 expressions cleanly, uses outer clip panes with zero padding/border, single-line stamp
    const snap: ActorShowcaseSnapshot = {
      v: 2,
      kind: 'actor-showcase',
      actorName: actor.name,
      sourceKind: 'sample',
      sourceImageDataUrl: makeMinimalPngDataUrl(),
      width: 512,
      height: 512,
      gateStates: createDefaultGateStates(),
      scenePreset: 'wave',
      createdAt: actor.createdAt,
    };
    const shareSheetHtml = renderToStaticMarkup(
      React.createElement(ShareShowcaseView, {
        initialSnapshot: snap,
        initialCompareView: 'sheet',
      })
    );
    expect(shareSheetHtml).toContain('Karakter Açıları');
    expect(shareSheetHtml).toContain('Yüz İfadeleri');
    expect(shareSheetHtml).toContain('data-share-pane="left"');
    expect(shareSheetHtml).toContain('data-share-pane="right"');
    expect(shareSheetHtml).toContain('whitespace-nowrap');
    expect(shareSheetHtml).toContain('ink-lightbox-plate');
    // Outer clipping panes must not carry horizontal padding (`pr-7`/`pl-7`) or dashed frame border
    expect(shareSheetHtml).not.toMatch(/data-share-pane="left"[^>]*pr-\d/);
    expect(shareSheetHtml).not.toMatch(/data-share-pane="right"[^>]*pl-\d/);
    expect(shareSheetHtml).not.toMatch(/data-share-pane="right"[^>]*sketch-guide-frame/);

    // All 5 angles AND all 4 expressions appear cleanly under separate headings
    for (const label of [
      'Ön',
      '3/4 Sol',
      '3/4 Sağ',
      '90° Profil',
      '180° Arka',
      'Göz Kırpma',
      'Konuşma',
      'O Harfi',
      'Kapalı Ağız',
    ]) {
      expect(shareSheetHtml).toContain(label);
    }

    // 2. P6-D7: LiveActorXRayTab & CharacterSheetTab wrap transparent ink preview in ink-lightbox-plate
    const xrayHtml = renderToStaticMarkup(
      React.createElement(LiveActorXRayTab, {
        actor,
        previewUrl: 'blob:test',
        previewMissing: false,
        defaultXRayOn: true,
      })
    );
    expect(xrayHtml).toContain('ink-lightbox-plate');
    expect(xrayHtml).not.toContain('opacity-70');

    // 3. P6-D5 & Showcase balance: DrawingDropzone expands to max-w-2xl, ShowcaseHome balances headings
    const dropzoneSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/showcase/DrawingDropzone.tsx'),
      'utf8'
    );
    expect(dropzoneSrc).toContain('max-w-2xl');
    const showcaseSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/showcase/ShowcaseHome.tsx'),
      'utf8'
    );
    expect(showcaseSrc).toContain('[text-wrap:balance]');

    // 4. P6-D6: App.tsx renders toast in normal flow (never sticky h-0 overflow-visible)
    const appSrc = fs.readFileSync(path.join(process.cwd(), 'src/App.tsx'), 'utf8');
    expect(appSrc).toContain('data-toast-bar="true"');
    expect(appSrc).not.toContain('top-[calc(4rem+1px)] z-50 h-0');

    // 5. P6-D10 / P6-R1: App.tsx captures initialAuthParam into a ref BEFORE replaceState AND guards !ready in popstate
    const authReadIdx = appSrc.indexOf(
      "initialAuthParamRef.current = new URLSearchParams(window.location.search).get('auth')"
    );
    const replaceStateIdx = appSrc.indexOf('window.history.replaceState({}, \'\', initialRoute.redirectPath)');
    const bootstrapCallIdx = appSrc.indexOf('void bootstrap({ initialAuthParam });');
    expect(authReadIdx).toBeGreaterThan(-1);
    expect(replaceStateIdx).toBeGreaterThan(-1);
    expect(bootstrapCallIdx).toBeGreaterThan(-1);
    expect(authReadIdx).toBeLessThan(replaceStateIdx);
    expect(replaceStateIdx).toBeLessThan(bootstrapCallIdx);
    expect(appSrc).toMatch(/if\s*\(!liveState\.ready\)\s*\{\s*pendingRouteActorIdRef\.current\s*=\s*parsed\.actorId;/);

    // 6. P6-D10: LegalPolicyModal implements WAI-ARIA roving tabindex & ArrowLeft/Right/Home/End focus
    const legalSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/legal/LegalPolicyModal.tsx'),
      'utf8'
    );
    expect(legalSrc).toContain('tabIndex={active ? 0 : -1}');
    expect(legalSrc).toContain("e.key === 'ArrowRight'");
    expect(legalSrc).toContain("e.key === 'ArrowLeft'");
    expect(legalSrc).toContain("e.key === 'Home'");
    expect(legalSrc).toContain("e.key === 'End'");
    expect(legalSrc).toContain('tabRefs.current[nextId]?.focus()');

    // 7. Combined /?s=<id>&auth=ok route resolves share target cleanly
    expect(resolveAppRoute('/', '?s=ShareId123&auth=ok', '')).toEqual({
      surface: 'share',
      actorId: null,
      shareId: 'ShareId123',
      redirectPath: '/s/ShareId123',
    });

    useStudioStore.setState({ legalModalOpen: false });
  });

  it('P6-R1: preserves ?auth=ok session & ?auth=link_prompt credentials:omit after replaceState wipes window.location.search', async () => {
    const createMemoryStorage = (): Storage => {
      const map = new Map<string, string>();
      return {
        get length() {
          return map.size;
        },
        clear: () => map.clear(),
        getItem: (k) => (map.has(k) ? map.get(k)! : null),
        key: (i) => Array.from(map.keys())[i] ?? null,
        removeItem: (k) => {
          map.delete(k);
        },
        setItem: (k, v) => {
          map.set(k, String(v));
        },
      };
    };

    const createMutableWindow = (initialHref: string) => {
      const loc = new URL(initialHref, 'https://inktrope.com');
      const win = {
        location: {
          get pathname() {
            return loc.pathname;
          },
          get search() {
            return loc.search;
          },
          get hash() {
            return loc.hash;
          },
        },
        history: {
          replaceState: (_state: unknown, _title: string, nextUrl?: string | URL | null) => {
            if (typeof nextUrl === 'string' || nextUrl instanceof URL) {
              const updated = new URL(String(nextUrl), 'https://inktrope.com');
              loc.pathname = updated.pathname;
              loc.search = updated.search;
              loc.hash = updated.hash;
            }
          },
          pushState: () => {},
        },
        addEventListener: () => {},
        removeEventListener: () => {},
      };
      return win;
    };

    const oauthUser = {
      id: 'usr_oauth_ok',
      email: 'artist@example.com',
      name: 'Ada',
      avatarUrl: null,
      hasGoogle: true,
      hasPassword: false,
      createdAt: 1735200000000,
    };

    const recordFetch = () => {
      const calls: Array<{ url: string; method: string; credentials?: RequestCredentials }> = [];
      const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method ?? 'GET';
        calls.push({ url, method, credentials: init?.credentials });
        if (url === '/api/auth/logout') {
          return new Response(JSON.stringify({ ok: true, googleEnabled: true }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          });
        }
        if (url === '/api/auth/me') {
          return new Response(
            JSON.stringify({ user: oauthUser, googleEnabled: true }),
            {
              status: 200,
              headers: { 'content-type': 'application/json' },
            }
          );
        }
        if (url === '/api/cloud/projects') {
          return new Response(
            JSON.stringify({
              projects: [],
              tombstones: [],
              blobKeys: [],
              totalBlobBytes: 0,
            }),
            {
              status: 200,
              headers: { 'content-type': 'application/json' },
            }
          );
        }
        return new Response(JSON.stringify({}), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      });
      return { calls, fn };
    };

    const resetEnv = () => {
      cancelPendingPersistenceTimers();
      resetCloudSyncMemo();
      resetDbStateForTests();
      scopeEpochGuard.resetForTests('guest');
      setActiveStorageScope('guest');
      useStudioStore.setState({
        ready: false,
        actors: [],
        activeActorId: null,
        cloudUser: null,
        cloudSyncStatus: 'guest',
        googleAuthEnabled: false,
        guestImportableCount: 0,
      });
    };

    // Scenario 1a: /?s=ShareId123&auth=ok with pendingLogout=1 after replaceState clears search
    {
      const ls = createMemoryStorage();
      const win = createMutableWindow('/?s=ShareId123&auth=ok');
      const { calls, fn } = recordFetch();
      vi.stubGlobal('localStorage', ls);
      vi.stubGlobal('window', win);
      vi.stubGlobal('fetch', fn);
      resetEnv();
      markSessionUnsealedOnLocalWipe();
      expect(ls.getItem(PENDING_LOGOUT_STORAGE_KEY)).toBe('1');
      expect(ls.getItem(SEAL_MIGRATED_STORAGE_KEY)).toBe('1');

      const capturedAuth = new URLSearchParams(win.location.search).get('auth');
      const route = resolveAppRoute(win.location.pathname, win.location.search, win.location.hash);
      win.history.replaceState({}, '', route.redirectPath);
      expect(win.location.pathname).toBe('/s/ShareId123');
      expect(win.location.search).toBe('');

      await useStudioStore.getState().bootstrap({ initialAuthParam: capturedAuth });

      expect(calls.filter((c) => c.url === '/api/auth/logout')).toHaveLength(0);
      const meCall = calls.find((c) => c.url === '/api/auth/me');
      expect(meCall).toMatchObject({ method: 'GET', credentials: 'same-origin' });
      expect(useStudioStore.getState().cloudUser?.id).toBe('usr_oauth_ok');
      expect(ls.getItem(SESSION_SEAL_STORAGE_KEY)).toBe('usr_oauth_ok');
      expect(ls.getItem(PENDING_LOGOUT_STORAGE_KEY)).toBeNull();
    }

    // Scenario 1b: /?s=ShareId123&auth=ok with (!sealedUid && sealMigrated=1) and no pendingLogout
    {
      const ls = createMemoryStorage();
      const win = createMutableWindow('/?s=ShareId123&auth=ok');
      const { calls, fn } = recordFetch();
      vi.stubGlobal('localStorage', ls);
      vi.stubGlobal('window', win);
      vi.stubGlobal('fetch', fn);
      resetEnv();
      markSessionUnsealedOnLocalWipe();
      ls.removeItem(PENDING_LOGOUT_STORAGE_KEY);
      expect(ls.getItem(SESSION_SEAL_STORAGE_KEY)).toBeNull();
      expect(ls.getItem(SEAL_MIGRATED_STORAGE_KEY)).toBe('1');

      const route = resolveAppRoute(win.location.pathname, win.location.search, win.location.hash);
      win.history.replaceState({}, '', route.redirectPath);
      expect(win.location.search).toBe('');

      await useStudioStore.getState().bootstrap({ initialAuthParam: 'ok' });

      expect(calls.filter((c) => c.url === '/api/auth/logout')).toHaveLength(0);
      expect(calls.find((c) => c.url === '/api/auth/me')).toMatchObject({
        method: 'GET',
        credentials: 'same-origin',
      });
      expect(useStudioStore.getState().cloudUser?.id).toBe('usr_oauth_ok');
    }

    // Scenario 1c: direct fetchAuthMe({ isOAuthCallback: true, preserveOAuthLinkChallenge: false })
    {
      const ls = createMemoryStorage();
      const win = createMutableWindow('/s/ShareId123');
      const { calls, fn } = recordFetch();
      vi.stubGlobal('localStorage', ls);
      vi.stubGlobal('window', win);
      vi.stubGlobal('fetch', fn);
      resetEnv();
      markSessionUnsealedOnLocalWipe();

      const res = await fetchAuthMe({
        isOAuthCallback: true,
        preserveOAuthLinkChallenge: false,
      });

      expect(calls.filter((c) => c.url === '/api/auth/logout')).toHaveLength(0);
      expect(calls.find((c) => c.url === '/api/auth/me')).toMatchObject({
        method: 'GET',
        credentials: 'same-origin',
      });
      expect(res.user?.id).toBe('usr_oauth_ok');
    }

    // Scenario 1 negative control: without initialAuthParam after replaceState, pendingLogout flushes & drops session
    {
      const ls = createMemoryStorage();
      const win = createMutableWindow('/s/ShareId123');
      const { calls, fn } = recordFetch();
      vi.stubGlobal('localStorage', ls);
      vi.stubGlobal('window', win);
      vi.stubGlobal('fetch', fn);
      resetEnv();
      markSessionUnsealedOnLocalWipe();

      await useStudioStore.getState().bootstrap();

      expect(calls.filter((c) => c.url === '/api/auth/logout')).toHaveLength(1);
      expect(calls.filter((c) => c.url === '/api/auth/me')).toHaveLength(0);
      expect(useStudioStore.getState().cloudUser).toBeNull();
    }

    // Scenario 2a: /?s=ShareId123&auth=link_prompt after replaceState clears search -> bootstrap uses credentials: 'omit' and does not logout
    {
      const ls = createMemoryStorage();
      const win = createMutableWindow('/?s=ShareId123&auth=link_prompt');
      const { calls, fn } = recordFetch();
      vi.stubGlobal('localStorage', ls);
      vi.stubGlobal('window', win);
      vi.stubGlobal('fetch', fn);
      resetEnv();
      markSessionUnsealedOnLocalWipe();

      const capturedAuth = new URLSearchParams(win.location.search).get('auth');
      const route = resolveAppRoute(win.location.pathname, win.location.search, win.location.hash);
      win.history.replaceState({}, '', route.redirectPath);
      expect(win.location.pathname).toBe('/s/ShareId123');
      expect(win.location.search).toBe('');

      await useStudioStore.getState().bootstrap({ initialAuthParam: capturedAuth });

      expect(calls.filter((c) => c.url === '/api/auth/logout')).toHaveLength(0);
      expect(calls.find((c) => c.url === '/api/auth/me')).toMatchObject({
        method: 'GET',
        credentials: 'omit',
      });
      expect(useStudioStore.getState().cloudUser).toBeNull();
    }

    // Scenario 2b: direct fetchAuthMe({ isOAuthCallback: true, preserveOAuthLinkChallenge: true })
    {
      const ls = createMemoryStorage();
      const win = createMutableWindow('/s/ShareId123');
      const { calls, fn } = recordFetch();
      vi.stubGlobal('localStorage', ls);
      vi.stubGlobal('window', win);
      vi.stubGlobal('fetch', fn);
      resetEnv();
      markSessionUnsealedOnLocalWipe();

      const res = await fetchAuthMe({
        isOAuthCallback: true,
        preserveOAuthLinkChallenge: true,
      });

      expect(calls.filter((c) => c.url === '/api/auth/logout')).toHaveLength(0);
      expect(calls.find((c) => c.url === '/api/auth/me')).toMatchObject({
        method: 'GET',
        credentials: 'omit',
      });
      expect(res.user).toBeNull();
      expect(res.apiAvailable).toBe(true);
    }
  });

  it('P6-R1: App.tsx preserves initialAuthParam across replaceState and React StrictMode double-mount', async () => {
    const runStrictModeMount = async (initialHref: string) => {
      const refs: Array<{ current: unknown }> = [];
      const states: unknown[] = [];
      const effects: Array<() => void | (() => void)> = [];
      let refCursor = 0;
      let stateCursor = 0;

      const loc = new URL(initialHref, 'https://inktrope.com');
      const fetchedUrls: string[] = [];
      const win = {
        location: {
          get pathname() {
            return loc.pathname;
          },
          get search() {
            return loc.search;
          },
          get hash() {
            return loc.hash;
          },
        },
        history: {
          replaceState: (_state: unknown, _title: string, nextUrl?: string | URL | null) => {
            if (typeof nextUrl === 'string' || nextUrl instanceof URL) {
              const updated = new URL(String(nextUrl), 'https://inktrope.com');
              loc.pathname = updated.pathname;
              loc.search = updated.search;
              loc.hash = updated.hash;
            }
          },
          pushState: () => {},
        },
        addEventListener: () => {},
        removeEventListener: () => {},
      };

      const bootstrapSpy = vi.fn(async () => {});
      const openAccountModalSpy = vi.fn();
      const setSurfaceSpy = vi.fn();
      const setActiveActorSpy = vi.fn();

      vi.resetModules();
      vi.doMock('react', async (importOriginal) => {
        const actual = await importOriginal<typeof import('react')>();
        return {
          ...actual,
          useRef: (init: unknown) => {
            const idx = refCursor++;
            if (!(idx in refs)) refs[idx] = { current: init };
            return refs[idx];
          },
          useState: (init: unknown) => {
            const idx = stateCursor++;
            if (!(idx in states)) {
              states[idx] = typeof init === 'function' ? (init as () => unknown)() : init;
            }
            const setState = (next: unknown) => {
              states[idx] =
                typeof next === 'function' ? (next as (prev: unknown) => unknown)(states[idx]) : next;
            };
            return [states[idx], setState];
          },
          useCallback: (fn: unknown) => fn,
          useEffect: (fn: () => void | (() => void)) => {
            effects.push(fn);
          },
        };
      });

      vi.stubGlobal('window', win);
      vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
        cb(0);
        return 0;
      });
      vi.stubGlobal(
        'fetch',
        vi.fn(async (input: RequestInfo | URL) => {
          fetchedUrls.push(String(input));
          return new Response(
            JSON.stringify({ pending: false, hasExistingProjects: false, expiresInSec: 0 }),
            { status: 200, headers: { 'content-type': 'application/json' } }
          );
        })
      );

      try {
        const { default: FreshApp } = await import('../src/App');
        const { useStudioStore: freshStore } = await import('../src/store/useStudioStore');
        freshStore.setState({
          bootstrap: bootstrapSpy,
          openAccountModal: openAccountModalSpy,
          setSurface: setSurfaceSpy,
          setActiveActor: setActiveActorSpy,
        });

        // StrictMode Mount 1
        refCursor = 0;
        stateCursor = 0;
        effects.length = 0;
        FreshApp();
        const cleanups1 = effects.map((eff) => eff());
        const searchAfterMount1 = win.location.search;
        const pathAfterMount1 = win.location.pathname;

        // StrictMode simulated Unmount 1
        for (const cleanup of cleanups1) {
          if (typeof cleanup === 'function') cleanup();
        }

        // StrictMode Mount 2 (reuses the exact same `refs` array)
        refCursor = 0;
        stateCursor = 0;
        effects.length = 0;
        FreshApp();
        const cleanups2 = effects.map((eff) => eff());
        for (const cleanup of cleanups2) {
          if (typeof cleanup === 'function') cleanup();
        }

        // Allow microtasks from fetchGoogleOAuthLinkStatus to settle
        await Promise.resolve();

        return {
          pathAfterMount1,
          searchAfterMount1,
          bootstrapCalls: bootstrapSpy.mock.calls,
          openAccountModalCalls: openAccountModalSpy.mock.calls.length,
          setSurfaceCalls: setSurfaceSpy.mock.calls,
          fetchedUrls,
        };
      } finally {
        vi.doUnmock('react');
        vi.resetModules();
      }
    };

    const okRun = await runStrictModeMount('/?s=ShareId123&auth=ok');
    expect(okRun.pathAfterMount1).toBe('/s/ShareId123');
    expect(okRun.searchAfterMount1).toBe('');
    expect(okRun.bootstrapCalls).toEqual([
      [{ initialAuthParam: 'ok' }],
      [{ initialAuthParam: 'ok' }],
    ]);
    expect(okRun.openAccountModalCalls).toBe(0);
    expect(okRun.fetchedUrls).toContain('/api/auth/google/link-status');

    const linkRun = await runStrictModeMount('/?s=ShareId123&auth=link_prompt');
    expect(linkRun.pathAfterMount1).toBe('/s/ShareId123');
    expect(linkRun.searchAfterMount1).toBe('');
    expect(linkRun.bootstrapCalls).toEqual([
      [{ initialAuthParam: 'link_prompt' }],
      [{ initialAuthParam: 'link_prompt' }],
    ]);
    expect(linkRun.openAccountModalCalls).toBe(2);
    expect(linkRun.fetchedUrls).toContain('/api/auth/google/link-status');
  });

  it('V2-2: HeroXRayStage honors honesty lock, exact SVG X-Ray filter/coords, 4 modes, and zero jargon', () => {
    const locales: readonly StudioLocale[] = ['tr', 'en'];
    const cageIds = [
      'cage-horn-l',
      'cage-horn-r',
      'cage-head',
      'cage-torso',
      'cage-pelvis',
      'cage-arm-l',
      'cage-arm-r',
      'cage-cane',
    ];

    for (const locale of locales) {
      useStudioStore.setState({ locale });
      const expectedStamp =
        locale === 'tr'
          ? 'Örnek Vitrin · STRATA 2.5D Önizleme'
          : 'Sample Showcase · STRATA 2.5D Preview';

      for (const mode of ['drawing', 'sheet', 'xray', 'stage'] as const) {
        const html = renderToStaticMarkup(
          React.createElement(HeroXRayStage, { initialMode: mode })
        );
        expect(html).toContain(expectedStamp);
        expect(html).toContain('sample-hero.png?v=3');
        expect(html).toContain('role="tablist"');
        expect(html).toContain('role="tabpanel"');
        expect(html).toContain(locale === 'tr' ? '01 Çizim' : '01 Drawing');
        expect(html).toContain(locale === 'tr' ? '02 Sayfa' : '02 Sheet');
        expect(html).toContain('03 X-Ray');
        expect(html).toContain(locale === 'tr' ? '04 %0 AI' : '04 0% AI');
        expect(
          findForbiddenCopyMatches(extractVisibleText(html)),
          `Forbidden copy in HeroXRayStage ${locale}:${mode}`
        ).toEqual([]);

        if (mode === 'xray') {
          expect(html).toContain('id="baron-xray-filter"');
          expect(html).toContain('<feColorMatrix');
          expect(html).toContain('role="slider"');
          expect(html).toContain('aria-valuenow="46"');
          expect(html).toContain('aria-valuemin="0"');
          expect(html).toContain('aria-valuemax="100"');
          expect(html).toContain('bg-xray-stage');
          expect(html).toContain('bg-xray-green-hi');
          expect(html).toContain('data-hero-pane="left"');
          expect(html).toContain('data-hero-pane="right"');
          expect(html).toContain('data-layer="surface-grid"');
          expect(html).toContain('data-layer="volume-cages"');
          expect(html).toContain('data-layer="motion-chain"');
          expect(html).toContain('data-layer="eye-track"');
          for (const cageId of cageIds) {
            expect(html).toContain(`id="${cageId}"`);
          }
          // 17 surface triangles inside surface-grid
          const gridMatch = html.match(/data-layer="surface-grid"[\s\S]*?<\/g><g data-layer="volume-cages"/);
          expect(gridMatch).not.toBeNull();
          expect((gridMatch![0].match(/<polygon\b/g) ?? []).length).toBe(17);
          // 3 opaque left-hand fingers + cane tip y=642
          expect(html).toContain('x2="109" y2="384"');
          expect(html).toContain('x2="119" y2="386"');
          expect(html).toContain('x2="125" y2="390"');
          expect(html).toContain('x2="496" y2="642"');
        }

        if (mode === 'stage') {
          expect(html).toContain('data-stage-eye-dots="true"');
          expect(html).toContain('data-eye-dot="left" cx="285.5" cy="110"');
          expect(html).toContain('data-eye-dot="right" cx="322" cy="110"');
          expect(html).toContain('data-stage-strata-badge="true"');
          expect(html).toContain(
            locale === 'tr'
              ? 'STRATA 2.5D motor bağlantısına hazır'
              : 'Ready for STRATA 2.5D engine connection'
          );
          expect(html).toContain('bg-xray-stage');
          expect(html).toContain('text-xray-purple-hi');
          expect(html).toContain('text-xray-green-hi');
          expect(html).not.toContain('data-layer="eye-track"');
        }
      }

      const showcaseHtml = renderToStaticMarkup(React.createElement(ShowcaseHome));
      expect(showcaseHtml).toContain(expectedStamp);
      expect(showcaseHtml).toContain('AI Video');
      expect(showcaseHtml).toContain(locale === 'tr' ? 'Klasik Kurulum' : 'Classic Setup');
      expect(showcaseHtml).toContain('Inktrope STRATA 2.5D');
      expect(showcaseHtml).toContain(locale === 'tr' ? "Şapkalı Baron&#x27;u Aç" : 'Open Horned Baron');
      expect(showcaseHtml).not.toContain(
        locale === 'tr' ? '4 Adımda Çizimden Sahneye' : 'From Sketch to Stage in 4 Steps'
      );
    }

    // Strict honesty lock: HeroXRayStage must NEVER be imported into Studio surfaces
    const studioSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/studio/ActorStudioView.tsx'),
      'utf8'
    );
    const liveXraySrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/studio/LiveActorXRayTab.tsx'),
      'utf8'
    );
    expect(studioSrc).not.toContain('HeroXRayStage');
    expect(liveXraySrc).not.toContain('HeroXRayStage');

    // DrawingDropzone camera container uses true bg-black (no white flash in cinema mode)
    const dropzoneSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/showcase/DrawingDropzone.tsx'),
      'utf8'
    );
    expect(dropzoneSrc).toContain('rounded-2xl border border-line bg-black');
    expect(dropzoneSrc).not.toContain('rounded-2xl border border-line bg-ink-primary');
  });

  it('V2-3: enforces pro split studio workbench, obsidian share showcase, and zero HeroXRayStage leakage', () => {
    const studioSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/studio/ActorStudioView.tsx'),
      'utf8'
    );
    const sheetSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/studio/CharacterSheetTab.tsx'),
      'utf8'
    );
    const xraySrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/studio/LiveActorXRayTab.tsx'),
      'utf8'
    );
    const sceneSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/studio/SceneDirectorTab.tsx'),
      'utf8'
    );
    const shareSrc = fs.readFileSync(
      path.join(process.cwd(), 'src/components/share/ShareShowcaseView.tsx'),
      'utf8'
    );

    // Zero fake engine import in ALL Studio & Share surfaces
    for (const [name, src] of [
      ['ActorStudioView', studioSrc],
      ['CharacterSheetTab', sheetSrc],
      ['LiveActorXRayTab', xraySrc],
      ['SceneDirectorTab', sceneSrc],
      ['ShareShowcaseView', shareSrc],
    ] as const) {
      expect(src, `${name} must never import HeroXRayStage`).not.toContain('HeroXRayStage');
    }

    // Pro Full-Screen Studio Dock & Obsidian Split Viewports
    expect(studioSrc).toContain('max-w-[1360px]');
    expect(studioSrc).toContain('studio-glass');
    expect(studioSrc).toContain('min-h-[56px]');
    expect(sheetSrc).toContain('xray-stage-surface');
    expect(sheetSrc).toContain('crop-marks');
    expect(sheetSrc).toContain('lg:w-[360px]');
    expect(xraySrc).toContain('xray-stage-surface');
    expect(xraySrc).toContain('crop-marks');
    expect(xraySrc).toContain('lg:w-[360px]');
    expect(sceneSrc).toContain('xray-stage-surface');
    expect(sceneSrc).toContain('crop-marks');
    expect(sceneSrc).toContain('lg:w-[360px]');

    // Obsidian Share Showcase with glowing gradient divider and max-w-[1120px]
    expect(shareSrc).toContain('max-w-[1120px]');
    expect(shareSrc).toContain('studio-glass');
    expect(shareSrc).toContain('crop-marks');
    expect(shareSrc).toContain('xray-stage-surface');
    expect(shareSrc).toContain('from-[#C084FC] via-[#4ADE80] to-[#A855F7]');
    expect(shareSrc).toContain('focus-visible:ring-offset-2');
    expect(shareSrc).toContain('bg-cel-plate');
  });
});

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import worker, { anonymizeAiLedgerForDeletedUser } from '../worker/index.js';

const ORIGIN = 'https://inktrope.com';

interface UserRow {
  id: string;
  email: string;
  name: string;
  avatar_url: string | null;
  password_hash: string | null;
  google_sub: string | null;
  email_verified: number;
  created_at: number;
  updated_at: number;
}

interface SessionRow {
  id: string;
  user_id: string;
  expires_at: number;
  created_at: number;
  user_agent: string;
}

interface ProjectRow {
  id: string;
  user_id: string;
  name: string;
  updated_at: string;
  meta_json: string;
}

interface BlobRow {
  user_id: string;
  blob_key: string;
  chunk_index: number;
  total_chunks: number;
  mime_type: string;
  byte_size: number;
  data_b64: string;
  updated_at: number;
}

interface TombstoneRow {
  user_id: string;
  project_id: string;
  deleted_at: string;
}

interface OAuthChallengeRow {
  id: string;
  existing_user_id: string;
  google_sub: string;
  email: string;
  name: string | null;
  avatar_url: string | null;
  token_hash: string;
  attempts: number;
  expires_at: string;
  created_at: string;
}

interface SharedRow {
  id: string;
  kind: string;
  payload_b64: string;
  mime_type: string;
  byte_size: number;
  ip_hash: string;
  created_at: number;
  expires_at: number;
}

interface RateLimitRow {
  bucket_key: string;
  hit_count: number;
  reset_at: number;
}

interface LedgerRow {
  id: number;
  actor_key: string;
  cost_usd: number;
}

class MockD1Database {
  users = new Map<string, UserRow>();
  sessions = new Map<string, SessionRow>();
  projects: ProjectRow[] = [];
  blobs: BlobRow[] = [];
  tombstones: TombstoneRow[] = [];
  oauthChallenges = new Map<string, OAuthChallengeRow>();
  shared = new Map<string, SharedRow>();
  rateLimits = new Map<string, RateLimitRow>();
  aiLedger: LedgerRow[] = [];

  private normalizeSql(sql: string): string {
    return sql.replace(/\s+/g, ' ').trim();
  }

  prepare(rawSql: string) {
    const sql = this.normalizeSql(rawSql);
    const db = this;
    const makeStmt = (params: unknown[]) => ({
      __sql: sql,
      __params: params,
      bind(...nextParams: unknown[]) {
        return makeStmt(nextParams);
      },
      async first() {
        return db.execFirst(sql, params);
      },
      async all() {
        return { results: db.execAll(sql, params) };
      },
      async run() {
        db.execRun(sql, params);
        return { success: true };
      },
    });
    return makeStmt([]);
  }

  async batch(stmts: Array<{ run(): Promise<unknown> }>) {
    const results = [];
    for (const stmt of stmts) {
      results.push(await stmt.run());
    }
    return results;
  }

  private execFirst(sql: string, p: unknown[]): Record<string, unknown> | null {
    if (sql.startsWith('SELECT u.id, u.email, u.name')) {
      const [tokenHash, now] = p as [string, number];
      const sess = this.sessions.get(tokenHash);
      if (!sess || sess.expires_at <= now) return null;
      const u = this.users.get(sess.user_id);
      if (!u) return null;
      return { ...u, session_id: sess.id };
    }
    if (sql === 'SELECT id FROM users WHERE email = ? LIMIT 1') {
      const email = String(p[0]);
      for (const u of this.users.values()) {
        if (u.email === email) return { id: u.id };
      }
      return null;
    }
    if (sql === 'SELECT id FROM users WHERE google_sub = ? LIMIT 1') {
      const sub = String(p[0]);
      for (const u of this.users.values()) {
        if (u.google_sub === sub) return { id: u.id };
      }
      return null;
    }
    if (sql.startsWith('SELECT id, email, name, avatar_url, password_hash, google_sub, created_at FROM users WHERE email = ?')) {
      const email = String(p[0]);
      for (const u of this.users.values()) {
        if (u.email === email) return { ...u };
      }
      return null;
    }
    if (sql === 'SELECT email_verified FROM users WHERE id = ? LIMIT 1') {
      const u = this.users.get(String(p[0]));
      return u ? { email_verified: u.email_verified } : null;
    }
    if (sql === 'SELECT email_verified, google_sub FROM users WHERE id = ? LIMIT 1') {
      const u = this.users.get(String(p[0]));
      return u ? { email_verified: u.email_verified, google_sub: u.google_sub } : null;
    }
    if (sql === 'SELECT 1 FROM projects WHERE user_id = ? AND id = ? LIMIT 1') {
      const [uid, pid] = p as [string, string];
      return this.projects.some((r) => r.user_id === uid && r.id === pid) ? { 1: 1 } : null;
    }
    if (sql === 'SELECT COUNT(*) AS cnt FROM projects WHERE user_id = ?') {
      const uid = String(p[0]);
      return { cnt: this.projects.filter((r) => r.user_id === uid).length };
    }
    if (sql === 'SELECT 1 FROM project_blobs WHERE user_id = ? AND blob_key = ? AND chunk_index = 0 LIMIT 1') {
      const [uid, key] = p as [string, string];
      return this.blobs.some((b) => b.user_id === uid && b.blob_key === key && b.chunk_index === 0)
        ? { 1: 1 }
        : null;
    }
    if (sql === 'SELECT COUNT(*) AS cnt FROM project_blobs WHERE user_id = ? AND chunk_index = 0') {
      const uid = String(p[0]);
      return { cnt: this.blobs.filter((b) => b.user_id === uid && b.chunk_index === 0).length };
    }
    if (sql.startsWith('SELECT id, existing_user_id, google_sub, email, name, avatar_url, token_hash, attempts, expires_at, created_at FROM oauth_link_challenges')) {
      const row = this.oauthChallenges.get(String(p[0]));
      return row ? { ...row } : null;
    }
    if (sql.startsWith('INSERT INTO edge_rate_limits')) {
      const [bucketKey, newResetAt, nowMs] = p as [string, number, number];
      const existing = this.rateLimits.get(bucketKey);
      if (!existing || existing.reset_at <= nowMs) {
        const next = { bucket_key: bucketKey, hit_count: 1, reset_at: newResetAt };
        this.rateLimits.set(bucketKey, next);
        return { hit_count: next.hit_count, reset_at: next.reset_at };
      }
      existing.hit_count += 1;
      return { hit_count: existing.hit_count, reset_at: existing.reset_at };
    }
    if (sql === 'SELECT COUNT(*) as cnt FROM shared_snapshots WHERE ip_hash = ? AND created_at > ?') {
      const [ipHash, since] = p as [string, number];
      let cnt = 0;
      for (const s of this.shared.values()) {
        if (s.ip_hash === ipHash && s.created_at > since) cnt += 1;
      }
      return { cnt };
    }
    if (sql.startsWith('SELECT id, kind, payload_b64, mime_type, byte_size, expires_at FROM shared_snapshots WHERE id = ?')) {
      const row = this.shared.get(String(p[0]));
      return row ? { ...row } : null;
    }
    throw new Error(`Unhandled mock D1 SQL (first): ${sql}`);
  }

  private execAll(sql: string, p: unknown[]): Array<Record<string, unknown>> {
    if (sql.startsWith('SELECT id, name, updated_at, meta_json FROM projects WHERE user_id = ?')) {
      const [uid, limit] = p as [string, number];
      return this.projects
        .filter((r) => r.user_id === uid)
        .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
        .slice(0, limit)
        .map((r) => ({ ...r }));
    }
    if (sql === 'SELECT DISTINCT blob_key, byte_size FROM project_blobs WHERE user_id = ? AND chunk_index = 0') {
      const uid = String(p[0]);
      return this.blobs
        .filter((b) => b.user_id === uid && b.chunk_index === 0)
        .map((b) => ({ blob_key: b.blob_key, byte_size: b.byte_size }));
    }
    if (sql === 'SELECT DISTINCT blob_key FROM project_blobs WHERE user_id = ? AND chunk_index = 0') {
      const uid = String(p[0]);
      const keys = new Set(this.blobs.filter((b) => b.user_id === uid && b.chunk_index === 0).map((b) => b.blob_key));
      return Array.from(keys).map((blob_key) => ({ blob_key }));
    }
    if (sql === 'SELECT DISTINCT blob_key FROM project_blobs WHERE user_id = ?') {
      const uid = String(p[0]);
      const keys = new Set(this.blobs.filter((b) => b.user_id === uid).map((b) => b.blob_key));
      return Array.from(keys).map((blob_key) => ({ blob_key }));
    }
    if (sql.startsWith('SELECT project_id, deleted_at FROM project_tombstones WHERE user_id = ?')) {
      const uid = String(p[0]);
      return this.tombstones
        .filter((t) => t.user_id === uid)
        .sort((a, b) => b.deleted_at.localeCompare(a.deleted_at))
        .map((t) => ({ ...t }));
    }
    if (sql.startsWith('SELECT chunk_index, mime_type, byte_size, data_b64 FROM project_blobs WHERE user_id = ? AND blob_key = ?')) {
      const [uid, key] = p as [string, string];
      return this.blobs
        .filter((b) => b.user_id === uid && b.blob_key === key)
        .sort((a, b) => a.chunk_index - b.chunk_index)
        .map((b) => ({
          chunk_index: b.chunk_index,
          mime_type: b.mime_type,
          byte_size: b.byte_size,
          data_b64: b.data_b64,
        }));
    }
    throw new Error(`Unhandled mock D1 SQL (all): ${sql}`);
  }

  private execRun(sql: string, p: unknown[]): void {
    if (sql.startsWith('CREATE TABLE IF NOT EXISTS shared_snapshots')) return;
    if (sql.startsWith('INSERT INTO users (')) {
      if (sql.includes('VALUES (?, ?, ?, NULL, ?, NULL, ?, ?)')) {
        const [id, email, name, password_hash, created_at, updated_at] = p as [
          string,
          string,
          string,
          string,
          number,
          number,
        ];
        this.users.set(id, {
          id,
          email,
          name,
          avatar_url: null,
          password_hash,
          google_sub: null,
          email_verified: 0,
          created_at,
          updated_at,
        });
        return;
      }
      if (sql.includes('VALUES (?, ?, ?, ?, NULL, ?, ?, ?)')) {
        const [id, email, name, avatar_url, google_sub, created_at, updated_at] = p as [
          string,
          string,
          string,
          string | null,
          string,
          number,
          number,
        ];
        this.users.set(id, {
          id,
          email,
          name,
          avatar_url,
          password_hash: null,
          google_sub,
          email_verified: 0,
          created_at,
          updated_at,
        });
        return;
      }
      throw new Error(`Unhandled INSERT INTO users variant: ${sql}`);
    }
    if (sql === 'UPDATE users SET name = ?, avatar_url = ?, updated_at = ? WHERE id = ?') {
      const [name, avatar, updated, id] = p as [string, string | null, number, string];
      const u = this.users.get(id);
      if (u) {
        u.name = name;
        u.avatar_url = avatar;
        u.updated_at = updated;
      }
      return;
    }
    if (sql === 'UPDATE users SET google_sub = ?, avatar_url = COALESCE(avatar_url, ?), updated_at = ? WHERE id = ?') {
      const [sub, avatar, updated, id] = p as [string, string | null, number, string];
      const u = this.users.get(id);
      if (u) {
        u.google_sub = sub;
        u.avatar_url = u.avatar_url ?? avatar;
        u.updated_at = updated;
      }
      return;
    }
    if (sql === 'UPDATE users SET email_verified = 1 WHERE id = ?') {
      const u = this.users.get(String(p[0]));
      if (u) u.email_verified = 1;
      return;
    }
    if (sql.startsWith('INSERT INTO sessions (')) {
      const [id, user_id, expires_at, created_at, user_agent] = p as [string, string, number, number, string];
      this.sessions.set(id, { id, user_id, expires_at, created_at, user_agent });
      return;
    }
    if (sql === 'DELETE FROM sessions WHERE expires_at < ?') {
      const now = Number(p[0]);
      for (const [k, s] of this.sessions.entries()) {
        if (s.expires_at < now) this.sessions.delete(k);
      }
      return;
    }
    if (sql === 'DELETE FROM sessions WHERE id = ?') {
      this.sessions.delete(String(p[0]));
      return;
    }
    if (sql === 'DELETE FROM sessions WHERE user_id = ?') {
      const uid = String(p[0]);
      for (const [k, s] of this.sessions.entries()) {
        if (s.user_id === uid) this.sessions.delete(k);
      }
      return;
    }
    if (sql === 'DELETE FROM users WHERE id = ?') {
      this.users.delete(String(p[0]));
      return;
    }
    if (sql.startsWith('INSERT INTO projects (')) {
      const [id, user_id, name, updated_at, meta_json] = p as [string, string, string, string, string];
      const idx = this.projects.findIndex((r) => r.user_id === user_id && r.id === id);
      const next: ProjectRow = { id, user_id, name, updated_at, meta_json };
      if (idx >= 0) this.projects[idx] = next;
      else this.projects.push(next);
      return;
    }
    if (sql === 'DELETE FROM projects WHERE user_id = ? AND id = ?') {
      const [uid, pid] = p as [string, string];
      this.projects = this.projects.filter((r) => !(r.user_id === uid && r.id === pid));
      return;
    }
    if (sql === 'DELETE FROM projects WHERE user_id = ?') {
      const uid = String(p[0]);
      this.projects = this.projects.filter((r) => r.user_id !== uid);
      return;
    }
    if (sql === 'DELETE FROM project_blobs WHERE user_id = ? AND blob_key = ?') {
      const [uid, key] = p as [string, string];
      this.blobs = this.blobs.filter((b) => !(b.user_id === uid && b.blob_key === key));
      return;
    }
    if (sql === 'DELETE FROM project_blobs WHERE user_id = ?') {
      const uid = String(p[0]);
      this.blobs = this.blobs.filter((b) => b.user_id !== uid);
      return;
    }
    if (sql.startsWith('INSERT INTO project_blobs (')) {
      const [user_id, blob_key, chunk_index, total_chunks, mime_type, byte_size, data_b64, updated_at] =
        p as [string, string, number, number, string, number, string, number];
      this.blobs.push({ user_id, blob_key, chunk_index, total_chunks, mime_type, byte_size, data_b64, updated_at });
      return;
    }
    if (sql === 'INSERT OR REPLACE INTO project_tombstones (user_id, project_id, deleted_at) VALUES (?, ?, ?)') {
      const [user_id, project_id, deleted_at] = p as [string, string, string];
      this.tombstones = this.tombstones.filter((t) => !(t.user_id === user_id && t.project_id === project_id));
      this.tombstones.push({ user_id, project_id, deleted_at });
      return;
    }
    if (sql === 'DELETE FROM project_tombstones WHERE user_id = ? AND project_id = ?') {
      const [uid, pid] = p as [string, string];
      this.tombstones = this.tombstones.filter((t) => !(t.user_id === uid && t.project_id === pid));
      return;
    }
    if (sql === 'DELETE FROM project_tombstones WHERE user_id = ? AND deleted_at < ?') {
      const [uid, cutoff] = p as [string, string];
      this.tombstones = this.tombstones.filter((t) => !(t.user_id === uid && t.deleted_at < cutoff));
      return;
    }
    if (sql === 'DELETE FROM project_tombstones WHERE user_id = ?') {
      const uid = String(p[0]);
      this.tombstones = this.tombstones.filter((t) => t.user_id !== uid);
      return;
    }
    if (sql === 'DELETE FROM oauth_link_challenges WHERE expires_at <= ? OR existing_user_id = ?') {
      const [nowIso, uid] = p as [string, string];
      for (const [k, row] of this.oauthChallenges.entries()) {
        if (row.expires_at <= nowIso || row.existing_user_id === uid) this.oauthChallenges.delete(k);
      }
      return;
    }
    if (sql === 'DELETE FROM oauth_link_challenges WHERE existing_user_id = ?') {
      const uid = String(p[0]);
      for (const [k, row] of this.oauthChallenges.entries()) {
        if (row.existing_user_id === uid) this.oauthChallenges.delete(k);
      }
      return;
    }
    if (sql === 'DELETE FROM oauth_link_challenges WHERE id = ?') {
      this.oauthChallenges.delete(String(p[0]));
      return;
    }
    if (sql.startsWith('INSERT INTO oauth_link_challenges (')) {
      const [id, existing_user_id, google_sub, email, name, avatar_url, token_hash, expires_at, created_at] =
        p as [string, string, string, string, string | null, string | null, string, string, string];
      this.oauthChallenges.set(id, {
        id,
        existing_user_id,
        google_sub,
        email,
        name,
        avatar_url,
        token_hash,
        attempts: 0,
        expires_at,
        created_at,
      });
      return;
    }
    if (sql === 'UPDATE oauth_link_challenges SET attempts = attempts + 1 WHERE id = ?') {
      const row = this.oauthChallenges.get(String(p[0]));
      if (row) row.attempts += 1;
      return;
    }
    if (sql === 'UPDATE ai_usage_ledger SET actor_key = ? WHERE actor_key = ?') {
      const [nextKey, prevKey] = p as [string, string];
      for (const r of this.aiLedger) {
        if (r.actor_key === prevKey) r.actor_key = nextKey;
      }
      return;
    }
    if (sql === 'DELETE FROM edge_rate_limits WHERE reset_at <= ?') {
      const nowMs = Number(p[0]);
      for (const [k, r] of this.rateLimits.entries()) {
        if (r.reset_at <= nowMs) this.rateLimits.delete(k);
      }
      return;
    }
    if (sql === 'DELETE FROM shared_snapshots WHERE expires_at < ?') {
      const now = Number(p[0]);
      for (const [k, s] of this.shared.entries()) {
        if (s.expires_at < now) this.shared.delete(k);
      }
      return;
    }
    if (sql.startsWith('INSERT INTO shared_snapshots (')) {
      const [id, kind, payload_b64, mime_type, byte_size, ip_hash, created_at, expires_at] =
        p as [string, string, string, string, number, string, number, number];
      this.shared.set(id, { id, kind, payload_b64, mime_type, byte_size, ip_hash, created_at, expires_at });
      return;
    }
    throw new Error(`Unhandled mock D1 SQL (run): ${sql}`);
  }
}

function getSetCookies(res: Response): string[] {
  const anyHeaders = res.headers as unknown as { getSetCookie?: () => string[] };
  if (typeof anyHeaders.getSetCookie === 'function') {
    return anyHeaders.getSetCookie();
  }
  const single = res.headers.get('Set-Cookie');
  return single ? [single] : [];
}

function extractCookieValue(res: Response, name: string): string | null {
  for (const sc of getSetCookies(res)) {
    const first = sc.split(';')[0]?.trim() || '';
    if (first.startsWith(`${name}=`)) {
      return first.slice(name.length + 1);
    }
  }
  return null;
}

function makePngBytes(width = 8, height = 8): Uint8Array {
  const buf = new Uint8Array(33);
  buf.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  const dv = new DataView(buf.buffer);
  dv.setUint32(8, 13, false);
  buf.set([0x49, 0x48, 0x44, 0x52], 12);
  dv.setUint32(16, width, false);
  dv.setUint32(20, height, false);
  buf[24] = 8;
  buf[25] = 6;
  return buf;
}

function createEnv(db: MockD1Database) {
  let assetsCalls = 0;
  const env = {
    DB: db,
    GOOGLE_CLIENT_ID: 'test-google-client-id',
    GOOGLE_CLIENT_SECRET: 'test-google-client-secret',
    AI_LEDGER_SALT: 'fixed-kvkk-salt-2026',
    ASSETS: {
      fetch: vi.fn(async () => {
        assetsCalls += 1;
        return new Response('<!doctype html><html><body>SPA</body></html>', {
          status: 200,
          headers: { 'Content-Type': 'text/html; charset=utf-8' },
        });
      }),
    },
  };
  return { env, getAssetsCalls: () => assetsCalls };
}

const mockCtx = { waitUntil: vi.fn() };

function req(
  path: string,
  init: RequestInit = {},
  extraHeaders: Record<string, string> = {}
): Request {
  const headers = new Headers(init.headers);
  if (init.method && init.method !== 'GET' && !headers.has('Origin')) {
    headers.set('Origin', ORIGIN);
  }
  for (const [k, v] of Object.entries(extraHeaders)) {
    headers.set(k, v);
  }
  return new Request(`${ORIGIN}${path}`, { ...init, headers });
}

describe('worker/index.js — Auth, 3-Branch OAuth, KVKK, Cloud Vault, Share & Engine Slot', () => {
  let db: MockD1Database;
  let env: ReturnType<typeof createEnv>['env'];
  let getAssetsCalls: () => number;

  beforeEach(() => {
    db = new MockD1Database();
    const created = createEnv(db);
    env = created.env;
    getAssetsCalls = created.getAssetsCalls;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('removes queue() and scheduled() exports and aligns wrangler.jsonc', () => {
    expect((worker as Record<string, unknown>).queue).toBeUndefined();
    expect((worker as Record<string, unknown>).scheduled).toBeUndefined();
    expect(typeof worker.fetch).toBe('function');

    const wranglerRaw = readFileSync(resolve(process.cwd(), 'wrangler.jsonc'), 'utf8');
    const wrangler = JSON.parse(wranglerRaw);
    expect(wrangler.name).toBe('inktrope');
    expect(wrangler.assets.run_worker_first).toEqual(['/api', '/api/*']);
    expect(wrangler.d1_databases[0].binding).toBe('DB');
    expect(wrangler.d1_databases[0].database_name).toBe('inktrope-db');
    expect(wrangler.r2_buckets).toBeUndefined();
    expect(wrangler.queues).toBeUndefined();
    expect(wrangler.triggers).toBeUndefined();
    expect(wrangler.ai).toBeUndefined();
    expect(wrangler.vars).toBeUndefined();
  });

  it('returns 404 JSON (never 200 HTML) for bare /api and all removed legacy /api/* routes', async () => {
    const paths = [
      '/api',
      '/api/',
      '/api/ai/status',
      '/api/boost/submit',
      '/api/rig/submit',
      '/api/mux/safari',
      '/api/does-not-exist',
    ];
    for (const p of paths) {
      const res = await worker.fetch(req(p, { method: 'GET' }), env, mockCtx);
      expect(res.status, p).toBe(404);
      expect(res.headers.get('Content-Type')).toContain('application/json');
      const body = await res.json();
      expect(body).toEqual({ ok: false, error: 'Bulunamadı' });
    }
    expect(getAssetsCalls()).toBe(0);

    // Non-API SPA routes still fall through to env.ASSETS
    const spaRes = await worker.fetch(req('/cast', { method: 'GET' }), env, mockCtx);
    expect(spaRes.status).toBe(200);
    expect(spaRes.headers.get('Content-Type')).toContain('text/html');
    expect(getAssetsCalls()).toBe(1);
  });

  it('serves honest disconnected empty STRATA 2.5D slot on /api/engine/*', async () => {
    const statusRes = await worker.fetch(req('/api/engine/status'), env, mockCtx);
    expect(statusRes.status).toBe(200);
    const statusBody = await statusRes.json();
    expect(statusBody.ok).toBe(true);
    expect(statusBody.engine).toBe('STRATA-2.5D');
    expect(statusBody.status).toBe('disconnected');
    expect(statusBody.connected).toBe(false);
    expect(statusBody.gates).toEqual({ gate0: false, gate1: false, gate2: false, gate3: false });

    for (const [method, path] of [
      ['GET', '/api/engine'],
      ['POST', '/api/engine/status'],
      ['POST', '/api/engine/gate0'],
      ['POST', '/api/engine/gate3/export'],
      ['GET', '/api/engine/jobs/abc123'],
    ] as const) {
      const res = await worker.fetch(req(path, { method }), env, mockCtx);
      expect(res.status, `${method} ${path}`).toBe(501);
      const body = await res.json();
      expect(body.ok).toBe(false);
      expect(body.code).toBe('STRATA_ENGINE_NOT_CONNECTED');
      expect(body.engine).toBe('STRATA-2.5D');
      expect(body.status).toBe('disconnected');
    }
    expect(getAssetsCalls()).toBe(0);
  });

  it('handles register/login/me/logout and KVKK account deletion with stable AI_LEDGER_SALT anonymization', async () => {
    // Register rejects cross-origin
    const badOrigin = await worker.fetch(
      req(
        '/api/auth/register',
        {
          method: 'POST',
          headers: { Origin: 'https://evil.example', 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: 'a@example.com', password: 'Password123!' }),
        }
      ),
      env,
      mockCtx
    );
    expect(badOrigin.status).toBe(403);

    const regRes = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'artist@example.com', password: 'Password123!', name: 'Deniz' }),
      }),
      env,
      mockCtx
    );
    expect(regRes.status).toBe(201);
    const sid = extractCookieValue(regRes, 'inktrope_sid');
    expect(sid).toBeTruthy();
    const setCookieHeader = getSetCookies(regRes).join(' ');
    expect(setCookieHeader).toContain('HttpOnly');
    expect(setCookieHeader).toContain('SameSite=Lax');
    expect(setCookieHeader).toContain('Secure');
    const { user } = await regRes.json();

    // Seed historical ai_usage_ledger row for this user
    db.aiLedger.push({ id: 1, actor_key: `u:${user.id}`, cost_usd: 0.25 });

    // /api/auth/me returns user
    const meRes = await worker.fetch(
      req('/api/auth/me', {}, { Cookie: `inktrope_sid=${sid}` }),
      env,
      mockCtx
    );
    expect(meRes.status).toBe(200);
    expect((await meRes.json()).user.id).toBe(user.id);

    // Wrong password rejected
    const badLogin = await worker.fetch(
      req('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'artist@example.com', password: 'WrongPassword!' }),
      }),
      env,
      mockCtx
    );
    expect(badLogin.status).toBe(401);

    // Correct login issues fresh session
    const loginRes = await worker.fetch(
      req('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'artist@example.com', password: 'Password123!' }),
      }),
      env,
      mockCtx
    );
    expect(loginRes.status).toBe(200);
    const sid2 = extractCookieValue(loginRes, 'inktrope_sid')!;

    // Logout removes session
    const logoutRes = await worker.fetch(
      req('/api/auth/logout', { method: 'POST' }, { Cookie: `inktrope_sid=${sid}` }),
      env,
      mockCtx
    );
    expect(logoutRes.status).toBe(200);
    const meAfterLogout = await worker.fetch(
      req('/api/auth/me', {}, { Cookie: `inktrope_sid=${sid}` }),
      env,
      mockCtx
    );
    expect((await meAfterLogout.json()).user).toBeNull();

    // KVKK DELETE /api/auth/account anonymizes ledger with AI_LEDGER_SALT (never deletes row!)
    const expectedDigest = createHash('sha256')
      .update(`deleted:${user.id}:${env.AI_LEDGER_SALT}`)
      .digest('hex');
    const expectedAnon = `deleted:${expectedDigest.slice(0, 24)}`;

    const delRes = await worker.fetch(
      req(
        '/api/auth/account',
        { method: 'DELETE' },
        { Cookie: `inktrope_sid=${sid2}`, 'X-Expected-User-Id': user.id }
      ),
      env,
      mockCtx
    );
    expect(delRes.status).toBe(200);
    expect(db.users.has(user.id)).toBe(false);
    expect(db.aiLedger).toHaveLength(1);
    expect(db.aiLedger[0].actor_key).toBe(expectedAnon);
    expect(await anonymizeAiLedgerForDeletedUser(env, user.id)).toBe(expectedAnon);
  });

  it('supports 3-branch Google OAuth with PKCE (Branch A, Branch B, Branch C link-existing)', async () => {
    const startRes = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    expect(startRes.status).toBe(302);
    const loc = new URL(startRes.headers.get('Location')!);
    expect(loc.hostname).toBe('accounts.google.com');
    expect(loc.searchParams.get('code_challenge_method')).toBe('S256');
    const state = loc.searchParams.get('state')!;
    const oauthCookie = extractCookieValue(startRes, 'inktrope_oauth')!;

    // Seed existing user with vault data (Branch C!)
    const regRes = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'branchc@example.com', password: 'StrongPassword9!', name: 'Ece' }),
      }),
      env,
      mockCtx
    );
    const sid = extractCookieValue(regRes, 'inktrope_sid')!;
    const regUser = (await regRes.json()).user;
    await worker.fetch(
      req(
        '/api/cloud/projects/act_keep_1',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ project: { id: 'act_keep_1', name: 'Baron' } }),
        },
        { Cookie: `inktrope_sid=${sid}` }
      ),
      env,
      mockCtx
    );

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string | URL) => {
        const s = String(url);
        if (s.includes('oauth2.googleapis.com/token')) {
          return new Response(JSON.stringify({ access_token: 'tok_google' }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            sub: 'google-sub-123',
            email: 'branchc@example.com',
            email_verified: true,
            name: 'Ece Google',
          }),
          { status: 200 }
        );
      })
    );

    // Branch C redirect to link_prompt without wiping password_hash
    const cbRes = await worker.fetch(
      req(`/api/auth/google/callback?code=abc&state=${state}`, {}, { Cookie: `inktrope_oauth=${oauthCookie}` }),
      env,
      mockCtx
    );
    expect(cbRes.status).toBe(302);
    expect(cbRes.headers.get('Location')).toBe(`${ORIGIN}/?auth=link_prompt`);
    const linkCookie = extractCookieValue(cbRes, 'inktrope_oauth_link')!;
    expect(linkCookie).toBeTruthy();

    const linkStatusRes = await worker.fetch(
      req('/api/auth/google/link-status', {}, { Cookie: `inktrope_oauth_link=${linkCookie}` }),
      env,
      mockCtx
    );
    const linkStatus = await linkStatusRes.json();
    expect(linkStatus.pending).toBe(true);
    expect(linkStatus.emailHint).toContain('***@example.com');

    // Wrong password decrements attempts
    const badLink = await worker.fetch(
      req(
        '/api/auth/google/link-existing',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ password: 'nope' }),
        },
        { Cookie: `inktrope_oauth_link=${linkCookie}` }
      ),
      env,
      mockCtx
    );
    expect(badLink.status).toBe(401);
    expect((await badLink.json()).remainingAttempts).toBe(4);

    // Correct password links google_sub, preserves password_hash, wipes old session
    const okLink = await worker.fetch(
      req(
        '/api/auth/google/link-existing',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ password: 'StrongPassword9!' }),
        },
        { Cookie: `inktrope_oauth_link=${linkCookie}` }
      ),
      env,
      mockCtx
    );
    expect(okLink.status).toBe(200);
    const linked = (await okLink.json()).user;
    expect(linked.id).toBe(regUser.id);
    expect(linked.hasGoogle).toBe(true);
    expect(linked.hasPassword).toBe(true);
    const oldMe = await worker.fetch(req('/api/auth/me', {}, { Cookie: `inktrope_sid=${sid}` }), env, mockCtx);
    expect((await oldMe.json()).user).toBeNull();
  });

  it('supports Google OAuth Branch A (active session link), Branch B (empty unverified shadow replacement), and claim-clean with AI_LEDGER_SALT preservation', async () => {
    // --- Branch A: existing password user already signed in links Google without losing password_hash ---
    const regA = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'brancha@example.com', password: 'PasswordA123!', name: 'Ali' }),
      }),
      env,
      mockCtx
    );
    const sidA = extractCookieValue(regA, 'inktrope_sid')!;
    const userA = (await regA.json()).user;

    const startA = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    const stateA = new URL(startA.headers.get('Location')!).searchParams.get('state')!;
    const oauthCookieA = extractCookieValue(startA, 'inktrope_oauth')!;

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string | URL) => {
        if (String(url).includes('oauth2.googleapis.com/token')) {
          return new Response(JSON.stringify({ access_token: 'tok_a' }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            sub: 'google-sub-a',
            email: 'brancha@example.com',
            email_verified: true,
            name: 'Ali Google',
          }),
          { status: 200 }
        );
      })
    );

    const cbA = await worker.fetch(
      req(
        `/api/auth/google/callback?code=c1&state=${stateA}`,
        {},
        { Cookie: `inktrope_oauth=${oauthCookieA}; inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(cbA.status).toBe(302);
    expect(cbA.headers.get('Location')).toBe(`${ORIGIN}/?auth=ok`);
    const storedA = db.users.get(userA.id)!;
    expect(storedA.google_sub).toBe('google-sub-a');
    expect(storedA.password_hash).toBeTruthy();

    // --- Branch B: empty unverified shadow pre-registration gets replaced cleanly + ledger anonymized ---
    const regB = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'branchb@example.com', password: 'PasswordB123!', name: 'Gölge' }),
      }),
      env,
      mockCtx
    );
    const shadowB = (await regB.json()).user;
    db.aiLedger.push({ id: 20, actor_key: `u:${shadowB.id}`, cost_usd: 0.1 });

    const startB = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    const stateB = new URL(startB.headers.get('Location')!).searchParams.get('state')!;
    const oauthCookieB = extractCookieValue(startB, 'inktrope_oauth')!;

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string | URL) => {
        if (String(url).includes('oauth2.googleapis.com/token')) {
          return new Response(JSON.stringify({ access_token: 'tok_b' }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            sub: 'google-sub-b',
            email: 'branchb@example.com',
            email_verified: true,
            name: 'Real Owner',
          }),
          { status: 200 }
        );
      })
    );

    const cbB = await worker.fetch(
      req(`/api/auth/google/callback?code=c2&state=${stateB}`, {}, { Cookie: `inktrope_oauth=${oauthCookieB}` }),
      env,
      mockCtx
    );
    expect(cbB.status).toBe(302);
    expect(cbB.headers.get('Location')).toBe(`${ORIGIN}/?auth=ok`);
    expect(db.users.has(shadowB.id)).toBe(false);
    const expectedAnonB = `deleted:${createHash('sha256')
      .update(`deleted:${shadowB.id}:${env.AI_LEDGER_SALT}`)
      .digest('hex')
      .slice(0, 24)}`;
    expect(db.aiLedger.find((r) => r.id === 20)?.actor_key).toBe(expectedAnonB);

    // --- claim-clean on unverified Branch-C account evicts squatter safely & preserves ledger ---
    const regSq = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'squatter@example.com', password: 'PasswordS123!' }),
      }),
      env,
      mockCtx
    );
    const sidSq = extractCookieValue(regSq, 'inktrope_sid')!;
    const sqUser = (await regSq.json()).user;
    db.aiLedger.push({ id: 30, actor_key: `u:${sqUser.id}`, cost_usd: 0.5 });
    await worker.fetch(
      req(
        '/api/cloud/projects/act_sq_1',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ project: { id: 'act_sq_1', name: 'Spam' } }),
        },
        { Cookie: `inktrope_sid=${sidSq}` }
      ),
      env,
      mockCtx
    );

    const startSq = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    const stateSq = new URL(startSq.headers.get('Location')!).searchParams.get('state')!;
    const oauthCookieSq = extractCookieValue(startSq, 'inktrope_oauth')!;

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string | URL) => {
        if (String(url).includes('oauth2.googleapis.com/token')) {
          return new Response(JSON.stringify({ access_token: 'tok_sq' }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            sub: 'google-sub-real',
            email: 'squatter@example.com',
            email_verified: true,
            name: 'True Owner',
          }),
          { status: 200 }
        );
      })
    );

    const cbSq = await worker.fetch(
      req(`/api/auth/google/callback?code=c3&state=${stateSq}`, {}, { Cookie: `inktrope_oauth=${oauthCookieSq}` }),
      env,
      mockCtx
    );
    expect(cbSq.headers.get('Location')).toBe(`${ORIGIN}/?auth=link_prompt`);
    const linkCookieSq = extractCookieValue(cbSq, 'inktrope_oauth_link')!;

    const claimRes = await worker.fetch(
      req(
        '/api/auth/google/claim-clean',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ confirmClean: true }),
        },
        { Cookie: `inktrope_oauth_link=${linkCookieSq}` }
      ),
      env,
      mockCtx
    );
    expect(claimRes.status).toBe(200);
    const claimBody = await claimRes.json();
    expect(claimBody.cleanVault).toBe(true);
    expect(claimBody.user.id).not.toBe(sqUser.id);
    expect(db.users.has(sqUser.id)).toBe(false);
    const expectedAnonSq = `deleted:${createHash('sha256')
      .update(`deleted:${sqUser.id}:${env.AI_LEDGER_SALT}`)
      .digest('hex')
      .slice(0, 24)}`;
    expect(db.aiLedger.find((r) => r.id === 30)?.actor_key).toBe(expectedAnonSq);
  });

  it('enforces Cloud Vault isolation, X-Expected-User-Id 409, 10-MIME sandbox, GC, tombstones, and 50 oyuncu limit', async () => {
    const regA = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'a@vault.test', password: 'Password123!' }),
      }),
      env,
      mockCtx
    );
    const sidA = extractCookieValue(regA, 'inktrope_sid')!;
    const userA = (await regA.json()).user;

    const regB = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'b@vault.test', password: 'Password123!' }),
      }),
      env,
      mockCtx
    );
    const sidB = extractCookieValue(regB, 'inktrope_sid')!;

    // X-Expected-User-Id mismatch -> 409 without leaking actualUserId
    const mismatchRes = await worker.fetch(
      req(
        '/api/cloud/projects',
        { method: 'GET' },
        { Cookie: `inktrope_sid=${sidA}`, 'X-Expected-User-Id': 'usr_other' }
      ),
      env,
      mockCtx
    );
    expect(mismatchRes.status).toBe(409);
    const mismatchBody = await mismatchRes.json();
    expect(mismatchBody.code).toBe('session_user_mismatch');
    expect(JSON.stringify(mismatchBody)).not.toContain(userA.id);

    // Put 50 actors (first with empty name defaults to 'Oyuncu')
    for (let i = 0; i < 50; i++) {
      const id = `act_${String(i).padStart(3, '0')}`;
      const putRes = await worker.fetch(
        req(
          `/api/cloud/projects/${id}`,
          {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ project: { id, name: i === 0 ? '' : `Oyuncu ${i}` } }),
          },
          { Cookie: `inktrope_sid=${sidA}` }
        ),
        env,
        mockCtx
      );
      expect(putRes.status).toBe(200);
    }

    // 51st actor hits 50 oyuncu limit (never 'defter')
    const limitRes = await worker.fetch(
      req(
        '/api/cloud/projects/act_050',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ project: { id: 'act_050', name: 'Fazla' } }),
        },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(limitRes.status).toBe(409);
    const limitBody = await limitRes.json();
    expect(limitBody.error).toContain('50 oyuncu');
    expect(limitBody.error.toLowerCase()).not.toContain('defter');

    // User A sees default name 'Oyuncu'; User B sees 0 actors (strict isolation)
    const listA = await (
      await worker.fetch(req('/api/cloud/projects', {}, { Cookie: `inktrope_sid=${sidA}` }), env, mockCtx)
    ).json();
    expect(listA.projects.find((p: { id: string }) => p.id === 'act_000').name).toBe('Oyuncu');
    const listB = await (
      await worker.fetch(req('/api/cloud/projects', {}, { Cookie: `inktrope_sid=${sidB}` }), env, mockCtx)
    ).json();
    expect(listB.projects).toHaveLength(0);

    // Delete creates tombstone; re-PUT clears tombstone
    await worker.fetch(
      req('/api/cloud/projects/act_001', { method: 'DELETE' }, { Cookie: `inktrope_sid=${sidA}` }),
      env,
      mockCtx
    );
    const afterDel = await (
      await worker.fetch(req('/api/cloud/projects', {}, { Cookie: `inktrope_sid=${sidA}` }), env, mockCtx)
    ).json();
    expect(afterDel.tombstones.some((t: { id: string }) => t.id === 'act_001')).toBe(true);

    await worker.fetch(
      req(
        '/api/cloud/projects/act_001',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ project: { id: 'act_001', name: 'Geri Döndü' } }),
        },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    const afterRecreate = await (
      await worker.fetch(req('/api/cloud/projects', {}, { Cookie: `inktrope_sid=${sidA}` }), env, mockCtx)
    ).json();
    expect(afterRecreate.tombstones.some((t: { id: string }) => t.id === 'act_001')).toBe(false);

    // Blob 10-MIME sandbox: PNG accepted, SVG/XSS and video/mp4 rejected
    const pngBytes = makePngBytes();
    const putPng = await worker.fetch(
      req(
        '/api/cloud/blobs/blob_keep',
        { method: 'PUT', headers: { 'Content-Type': 'image/png' }, body: pngBytes },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(putPng.status).toBe(200);
    await worker.fetch(
      req(
        '/api/cloud/blobs/blob_orphan',
        { method: 'PUT', headers: { 'Content-Type': 'image/png' }, body: pngBytes },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    await worker.fetch(
      req(
        '/api/cloud/blobs/blob_user_b',
        { method: 'PUT', headers: { 'Content-Type': 'image/png' }, body: pngBytes },
        { Cookie: `inktrope_sid=${sidB}` }
      ),
      env,
      mockCtx
    );

    const svgReject = await worker.fetch(
      req(
        '/api/cloud/blobs/blob_svg',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'image/png' },
          body: new TextEncoder().encode('<svg xmlns="http://www.w3.org/2000/svg"></svg>'),
        },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(svgReject.status).toBe(415);

    const vidReject = await worker.fetch(
      req(
        '/api/cloud/blobs/blob_vid',
        { method: 'PUT', headers: { 'Content-Type': 'video/mp4' }, body: new Uint8Array([1, 2, 3, 4]) },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(vidReject.status).toBe(415);

    const getBlobA = await worker.fetch(
      req('/api/cloud/blobs/blob_keep', {}, { Cookie: `inktrope_sid=${sidA}` }),
      env,
      mockCtx
    );
    expect(getBlobA.status).toBe(200);
    expect(getBlobA.headers.get('Content-Security-Policy')).toContain('sandbox');
    expect(getBlobA.headers.get('X-Content-Type-Options')).toBe('nosniff');

    // User B cannot fetch User A blob
    const getBlobCross = await worker.fetch(
      req('/api/cloud/blobs/blob_keep', {}, { Cookie: `inktrope_sid=${sidB}` }),
      env,
      mockCtx
    );
    expect(getBlobCross.status).toBe(404);

    // GC deletes only User A's orphaned blob
    const gcRes = await worker.fetch(
      req(
        '/api/cloud/blobs/gc',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ activeKeys: ['blob_keep'] }),
        },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(gcRes.status).toBe(200);
    expect((await gcRes.json()).removed).toBe(1);
    expect((await worker.fetch(req('/api/cloud/blobs/blob_orphan', {}, { Cookie: `inktrope_sid=${sidA}` }), env, mockCtx)).status).toBe(404);
    expect((await worker.fetch(req('/api/cloud/blobs/blob_keep', {}, { Cookie: `inktrope_sid=${sidA}` }), env, mockCtx)).status).toBe(200);
    expect((await worker.fetch(req('/api/cloud/blobs/blob_user_b', {}, { Cookie: `inktrope_sid=${sidB}` }), env, mockCtx)).status).toBe(200);
  });

  it('supports actor-showcase and legacy share kinds, guards proto/BASE64URL, and enforces 15/hr/IP limit', async () => {
    const validPayload = 'eJwLycgsVgAAAxEBQg';
    const ipHeaders = { 'CF-Connecting-IP': '198.51.100.42' };

    // 1. actor-showcase + application/x-inktrope-actor-showcase (shareCodec.ts contract)
    const scPost = await worker.fetch(
      req(
        '/api/share',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            kind: 'actor-showcase',
            payloadB64: validPayload,
            mimeType: 'application/x-inktrope-actor-showcase',
          }),
        },
        ipHeaders
      ),
      env,
      mockCtx
    );
    expect(scPost.status).toBe(201);
    const scId = (await scPost.json()).id;
    const scGet = await worker.fetch(req(`/api/share/${scId}`, {}, ipHeaders), env, mockCtx);
    expect(scGet.status).toBe(200);
    const scBody = await scGet.json();
    expect(scBody.kind).toBe('actor-showcase');
    expect(scBody.mimeType).toBe('application/x-inktrope-actor-showcase');
    expect(scBody.payloadB64).toBe(validPayload);

    // 2. actor-showcase + application/x-inktrope-snapshot (Master Plan 6.2 contract)
    const scSnapPost = await worker.fetch(
      req(
        '/api/share',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            kind: 'actor-showcase',
            payloadB64: validPayload,
            mimeType: 'application/x-inktrope-snapshot',
          }),
        },
        ipHeaders
      ),
      env,
      mockCtx
    );
    expect(scSnapPost.status).toBe(201);
    const scSnapBody = await (
      await worker.fetch(req(`/api/share/${(await scSnapPost.json()).id}`, {}, ipHeaders), env, mockCtx)
    ).json();
    expect(scSnapBody.kind).toBe('actor-showcase');
    expect(scSnapBody.mimeType).toBe('application/x-inktrope-snapshot');

    // 3. Backward-compat project & stage-image
    for (const kind of ['project', 'stage-image']) {
      const pRes = await worker.fetch(
        req(
          '/api/share',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ kind, payloadB64: validPayload }),
          },
          ipHeaders
        ),
        env,
        mockCtx
      );
      expect(pRes.status).toBe(201);
      const gBody = await (
        await worker.fetch(req(`/api/share/${(await pRes.json()).id}`, {}, ipHeaders), env, mockCtx)
      ).json();
      expect(gBody.kind).toBe(kind);
    }

    // 4. Guards: __proto__, dotted BASE64URL, invalid kind/mimeType
    const protoRes = await worker.fetch(
      req(
        '/api/share',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: `{"kind":"actor-showcase","payloadB64":"${validPayload}","__proto__":{"polluted":true}}`,
        },
        ipHeaders
      ),
      env,
      mockCtx
    );
    expect(protoRes.status).toBe(400);

    const dottedRes = await worker.fetch(
      req(
        '/api/share',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ kind: 'actor-showcase', payloadB64: 'z.eJwLycgsVgAAAxEBQg' }),
        },
        ipHeaders
      ),
      env,
      mockCtx
    );
    expect(dottedRes.status).toBe(400);

    const badKindRes = await worker.fetch(
      req(
        '/api/share',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ kind: 'unknown-kind', payloadB64: validPayload }),
        },
        ipHeaders
      ),
      env,
      mockCtx
    );
    expect(badKindRes.status).toBe(400);

    // 5. Rate limit: 4 already succeeded above from same IP -> next 11 succeed (total 15), 16th returns 429
    for (let i = 0; i < 11; i++) {
      const okRes = await worker.fetch(
        req(
          '/api/share',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ kind: 'actor-showcase', payloadB64: validPayload }),
          },
          ipHeaders
        ),
        env,
        mockCtx
      );
      expect(okRes.status, `share #${i + 5}`).toBe(201);
    }
    const limitedRes = await worker.fetch(
      req(
        '/api/share',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ kind: 'actor-showcase', payloadB64: validPayload }),
        },
        ipHeaders
      ),
      env,
      mockCtx
    );
    expect(limitedRes.status).toBe(429);
  });

  it('enforces all 10 canonical MIMEs, blocks video smuggling / bombs / executables, and round-trips multi-chunk blobs', async () => {
    const reg = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'mime@vault.test', password: 'Password123!' }),
      }),
      env,
      mockCtx
    );
    const sid = extractCookieValue(reg, 'inktrope_sid')!;
    const ascii = (s: string) => Array.from(new TextEncoder().encode(s));

    const makeJpeg = (width: number, height: number): Uint8Array => {
      const buf = new Uint8Array([
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10,
        ...ascii('JFIF'), 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
        0xff, 0xc0, 0x00, 0x0b, 0x08,
        (height >> 8) & 0xff, height & 0xff,
        (width >> 8) & 0xff, width & 0xff,
        0x01, 0x01, 0x11, 0x00,
        0xff, 0xd9,
      ]);
      return buf;
    };

    const makeWebpVp8l = (width: number, height: number): Uint8Array => {
      const bits = ((width - 1) & 0x3fff) | (((height - 1) & 0x3fff) << 14);
      const buf = new Uint8Array(25);
      buf.set(ascii('RIFF'), 0);
      new DataView(buf.buffer).setUint32(4, 17, true);
      buf.set(ascii('WEBP'), 8);
      buf.set(ascii('VP8L'), 12);
      new DataView(buf.buffer).setUint32(16, 5, true);
      buf[20] = 0x2f;
      new DataView(buf.buffer).setUint32(21, bits, true);
      return buf;
    };

    const makeWav = (): Uint8Array => {
      const buf = new Uint8Array(20);
      buf.set(ascii('RIFF'), 0);
      new DataView(buf.buffer).setUint32(4, 12, true);
      buf.set(ascii('WAVE'), 8);
      buf.set(ascii('fmt '), 12);
      return buf;
    };

    const makeFtypBox = (majorBrand: string, compatBrands: string[], extraBox?: { type: string; body: string }): Uint8Array => {
      const ftypLen = 16 + compatBrands.length * 4;
      const extraLen = extraBox ? 8 + extraBox.body.length : 0;
      const buf = new Uint8Array(ftypLen + extraLen);
      const dv = new DataView(buf.buffer);
      dv.setUint32(0, ftypLen, false);
      buf.set(ascii('ftyp'), 4);
      buf.set(ascii(majorBrand.padEnd(4, ' ').slice(0, 4)), 8);
      dv.setUint32(12, 0, false);
      compatBrands.forEach((b, idx) => {
        buf.set(ascii(b.padEnd(4, ' ').slice(0, 4)), 16 + idx * 4);
      });
      if (extraBox) {
        dv.setUint32(ftypLen, extraLen, false);
        buf.set(ascii(extraBox.type), ftypLen + 4);
        buf.set(ascii(extraBox.body), ftypLen + 8);
      }
      return buf;
    };

    const validSamples: Array<{ key: string; mime: string; bytes: Uint8Array }> = [
      { key: 'mime_jpeg', mime: 'image/jpeg', bytes: makeJpeg(16, 16) },
      { key: 'mime_webp', mime: 'image/webp', bytes: makeWebpVp8l(16, 16) },
      { key: 'mime_wav', mime: 'audio/wav', bytes: makeWav() },
      {
        key: 'mime_mp3',
        mime: 'audio/mpeg',
        bytes: new Uint8Array([0x49, 0x44, 0x33, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
      },
      {
        key: 'mime_ogg',
        mime: 'audio/ogg',
        bytes: new Uint8Array([0x4f, 0x67, 0x67, 0x53, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00]),
      },
      {
        key: 'mime_webm',
        mime: 'audio/webm',
        bytes: new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x86, ...ascii('A_OPUS')]),
      },
      {
        key: 'mime_m4a',
        mime: 'audio/mp4',
        bytes: makeFtypBox('M4A ', ['M4A ', 'isom'], { type: 'moov', body: 'sounmp4a0000' }),
      },
      {
        key: 'mime_flac',
        mime: 'audio/flac',
        bytes: new Uint8Array([0x66, 0x4c, 0x61, 0x43, 0x00, 0x00, 0x00, 0x22]),
      },
      {
        key: 'mime_aac',
        mime: 'audio/aac',
        bytes: new Uint8Array([0xff, 0xf1, 0x50, 0x80, 0x00, 0x1f, 0xfc]),
      },
    ];

    for (const sample of validSamples) {
      const putRes = await worker.fetch(
        req(
          `/api/cloud/blobs/${sample.key}`,
          { method: 'PUT', headers: { 'Content-Type': sample.mime }, body: sample.bytes },
          { Cookie: `inktrope_sid=${sid}` }
        ),
        env,
        mockCtx
      );
      expect(putRes.status, sample.mime).toBe(200);
      const putBody = await putRes.json();
      expect(putBody.mimeType, sample.mime).toBe(sample.mime);

      const getRes = await worker.fetch(
        req(`/api/cloud/blobs/${sample.key}`, {}, { Cookie: `inktrope_sid=${sid}` }),
        env,
        mockCtx
      );
      expect(getRes.status, `GET ${sample.mime}`).toBe(200);
      expect(getRes.headers.get('Content-Type')).toBe(sample.mime);
      const gotBytes = new Uint8Array(await getRes.arrayBuffer());
      expect(Array.from(gotBytes)).toEqual(Array.from(sample.bytes));
    }

    const rejectedSamples: Array<{ key: string; mime: string; bytes: Uint8Array; code: string }> = [
      {
        key: 'bad_webm_vp9',
        mime: 'audio/webm',
        bytes: new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x86, ...ascii('V_VP9')]),
        code: 'video_not_allowed_in_vault',
      },
      {
        key: 'bad_mp4_avc1',
        mime: 'audio/mp4',
        bytes: makeFtypBox('M4A ', ['M4A ', 'avc1']),
        code: 'video_not_allowed_in_vault',
      },
      {
        key: 'bad_mp4_vide',
        mime: 'audio/mp4',
        bytes: makeFtypBox('M4A ', ['isom'], { type: 'moov', body: 'trakvide0000' }),
        code: 'video_not_allowed_in_vault',
      },
      {
        key: 'bad_heic',
        mime: 'application/octet-stream',
        bytes: makeFtypBox('heic', ['mif1']),
        code: 'unsupported_ftyp_brand',
      },
      {
        key: 'bad_avif',
        mime: 'image/png',
        bytes: makeFtypBox('avif', ['mif1']),
        code: 'unsupported_ftyp_brand',
      },
      {
        key: 'bad_png_bomb',
        mime: 'image/png',
        bytes: makePngBytes(8193, 10),
        code: 'dimensions_exceeded',
      },
      {
        key: 'bad_jpeg_bomb',
        mime: 'image/jpeg',
        bytes: makeJpeg(8193, 10),
        code: 'dimensions_exceeded',
      },
      {
        key: 'bad_wasm',
        mime: 'application/octet-stream',
        bytes: new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]),
        code: 'forbidden_container_signature',
      },
      {
        key: 'bad_mz',
        mime: 'image/png',
        bytes: new Uint8Array([0x4d, 0x5a, 0x90, 0x00, 0x03, 0x00]),
        code: 'forbidden_container_signature',
      },
      {
        key: 'bad_pk',
        mime: 'image/png',
        bytes: new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x14, 0x00]),
        code: 'forbidden_container_signature',
      },
      {
        key: 'bad_pdf',
        mime: 'application/octet-stream',
        bytes: new Uint8Array([...ascii('%PDF-1.7')]),
        code: 'forbidden_container_signature',
      },
    ];

    for (const bad of rejectedSamples) {
      const res = await worker.fetch(
        req(
          `/api/cloud/blobs/${bad.key}`,
          { method: 'PUT', headers: { 'Content-Type': bad.mime }, body: bad.bytes },
          { Cookie: `inktrope_sid=${sid}` }
        ),
        env,
        mockCtx
      );
      expect(res.status, bad.key).toBe(415);
      const body = await res.json();
      expect(body.code, bad.key).toBe(bad.code);
    }

    // Multi-chunk round-trip (> 210_000 bytes -> 3 chunks)
    const largePng = new Uint8Array(430_000);
    largePng.set(makePngBytes(32, 32), 0);
    for (let i = 33; i < largePng.byteLength; i++) {
      largePng[i] = (i * 37 + 13) & 0xff;
    }
    const putLarge = await worker.fetch(
      req(
        '/api/cloud/blobs/blob_multichunk_png',
        { method: 'PUT', headers: { 'Content-Type': 'image/png' }, body: largePng },
        { Cookie: `inktrope_sid=${sid}` }
      ),
      env,
      mockCtx
    );
    expect(putLarge.status).toBe(200);
    const putLargeBody = await putLarge.json();
    expect(putLargeBody.chunks).toBe(3);
    expect(putLargeBody.byteSize).toBe(430_000);

    const getLarge = await worker.fetch(
      req('/api/cloud/blobs/blob_multichunk_png', {}, { Cookie: `inktrope_sid=${sid}` }),
      env,
      mockCtx
    );
    expect(getLarge.status).toBe(200);
    const roundTripped = new Uint8Array(await getLarge.arrayBuffer());
    expect(roundTripped.byteLength).toBe(largePng.byteLength);
    expect(createHash('sha256').update(roundTripped).digest('hex')).toBe(
      createHash('sha256').update(largePng).digest('hex')
    );
  });

  it('enforces auth & OAuth edge security branches (lockout, claim-clean 409, account DELETE 409, callback errors, rate limits)', async () => {
    // 1. link-existing 5-attempt lockout -> 429
    const regLock = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'lock@example.com', password: 'CorrectPassword1!' }),
      }),
      env,
      mockCtx
    );
    const lockSid = extractCookieValue(regLock, 'inktrope_sid')!;
    const lockUser = (await regLock.json()).user;
    await worker.fetch(
      req(
        '/api/cloud/projects/act_lock_1',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ project: { id: 'act_lock_1', name: 'Kilit' } }),
        },
        { Cookie: `inktrope_sid=${lockSid}` }
      ),
      env,
      mockCtx
    );

    const startLock = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    const stateLock = new URL(startLock.headers.get('Location')!).searchParams.get('state')!;
    const oauthLock = extractCookieValue(startLock, 'inktrope_oauth')!;

    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string | URL) =>
        String(u).includes('oauth2.googleapis.com/token')
          ? new Response(JSON.stringify({ access_token: 'tok_lock' }), { status: 200 })
          : new Response(
              JSON.stringify({
                sub: 'google-sub-lock',
                email: 'lock@example.com',
                email_verified: true,
                name: 'Lock',
              }),
              { status: 200 }
            )
      )
    );

    const cbLock = await worker.fetch(
      req(`/api/auth/google/callback?code=c&state=${stateLock}`, {}, { Cookie: `inktrope_oauth=${oauthLock}` }),
      env,
      mockCtx
    );
    const linkCookieLock = extractCookieValue(cbLock, 'inktrope_oauth_link')!;
    for (let attempt = 1; attempt <= 4; attempt++) {
      const r = await worker.fetch(
        req(
          '/api/auth/google/link-existing',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ password: 'wrong' }),
          },
          { Cookie: `inktrope_oauth_link=${linkCookieLock}` }
        ),
        env,
        mockCtx
      );
      expect(r.status, `attempt ${attempt}`).toBe(401);
      expect((await r.json()).remainingAttempts).toBe(5 - attempt);
    }
    const fifth = await worker.fetch(
      req(
        '/api/auth/google/link-existing',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ password: 'wrong' }),
        },
        { Cookie: `inktrope_oauth_link=${linkCookieLock}` }
      ),
      env,
      mockCtx
    );
    expect(fifth.status).toBe(429);
    expect((await fifth.json()).code).toBe('challenge_locked');

    // 2. claim-clean on verified account -> 409 (account preserved)
    db.users.get(lockUser.id)!.email_verified = 1;
    const startVer = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    const stateVer = new URL(startVer.headers.get('Location')!).searchParams.get('state')!;
    const oauthVer = extractCookieValue(startVer, 'inktrope_oauth')!;
    const cbVer = await worker.fetch(
      req(`/api/auth/google/callback?code=c&state=${stateVer}`, {}, { Cookie: `inktrope_oauth=${oauthVer}` }),
      env,
      mockCtx
    );
    const linkCookieVer = extractCookieValue(cbVer, 'inktrope_oauth_link')!;
    const claimDenied = await worker.fetch(
      req(
        '/api/auth/google/claim-clean',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ confirmClean: true }),
        },
        { Cookie: `inktrope_oauth_link=${linkCookieVer}` }
      ),
      env,
      mockCtx
    );
    expect(claimDenied.status).toBe(409);
    expect((await claimDenied.json()).code).toBe('verified_account_requires_password');
    expect(db.users.has(lockUser.id)).toBe(true);

    // 3. DELETE /api/auth/account X-Expected-User-Id mismatch -> 409 (account preserved, no uid leak)
    const delMismatch = await worker.fetch(
      req(
        '/api/auth/account',
        { method: 'DELETE' },
        { Cookie: `inktrope_sid=${lockSid}`, 'X-Expected-User-Id': 'usr_wrong_tab' }
      ),
      env,
      mockCtx
    );
    expect(delMismatch.status).toBe(409);
    const delMismatchBody = await delMismatch.json();
    expect(delMismatchBody.code).toBe('session_user_mismatch');
    expect(JSON.stringify(delMismatchBody)).not.toContain(lockUser.id);
    expect(db.users.has(lockUser.id)).toBe(true);

    // 4. google/callback invalid state, unverified email, google_account_conflict
    const badStateCb = await worker.fetch(
      req(`/api/auth/google/callback?code=c&state=forged`, {}, { Cookie: `inktrope_oauth=${oauthVer}` }),
      env,
      mockCtx
    );
    expect(badStateCb.status).toBe(302);
    expect(badStateCb.headers.get('Location')).toBe(`${ORIGIN}/?auth_error=google_state_invalid`);

    const startUnver = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    const stateUnver = new URL(startUnver.headers.get('Location')!).searchParams.get('state')!;
    const oauthUnver = extractCookieValue(startUnver, 'inktrope_oauth')!;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string | URL) =>
        String(u).includes('oauth2.googleapis.com/token')
          ? new Response(JSON.stringify({ access_token: 'tok_u' }), { status: 200 })
          : new Response(
              JSON.stringify({ sub: 'sub-unver', email: 'unver@example.com', email_verified: false }),
              { status: 200 }
            )
      )
    );
    const unverCb = await worker.fetch(
      req(`/api/auth/google/callback?code=c&state=${stateUnver}`, {}, { Cookie: `inktrope_oauth=${oauthUnver}` }),
      env,
      mockCtx
    );
    expect(unverCb.status).toBe(302);
    expect(unverCb.headers.get('Location')).toBe(`${ORIGIN}/?auth_error=google_email_unverified`);

    db.users.get(lockUser.id)!.google_sub = 'google-sub-existing-owner';
    const startConf = await worker.fetch(req('/api/auth/google/start'), env, mockCtx);
    const stateConf = new URL(startConf.headers.get('Location')!).searchParams.get('state')!;
    const oauthConf = extractCookieValue(startConf, 'inktrope_oauth')!;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (u: string | URL) =>
        String(u).includes('oauth2.googleapis.com/token')
          ? new Response(JSON.stringify({ access_token: 'tok_cf' }), { status: 200 })
          : new Response(
              JSON.stringify({ sub: 'google-sub-attacker', email: 'lock@example.com', email_verified: true }),
              { status: 200 }
            )
      )
    );
    const confCb = await worker.fetch(
      req(`/api/auth/google/callback?code=c&state=${stateConf}`, {}, { Cookie: `inktrope_oauth=${oauthConf}` }),
      env,
      mockCtx
    );
    expect(confCb.status).toBe(302);
    expect(confCb.headers.get('Location')).toBe(`${ORIGIN}/?auth_error=google_account_conflict`);

    // 5. register rate limit (5/hr/IP -> 6th returns 429)
    const regIp = { 'CF-Connecting-IP': '203.0.113.55' };
    for (let i = 0; i < 5; i++) {
      const r = await worker.fetch(
        req(
          '/api/auth/register',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email: `rl${i}@example.com`, password: 'Password123!' }),
          },
          regIp
        ),
        env,
        mockCtx
      );
      expect(r.status, `reg #${i + 1}`).toBe(201);
    }
    const regLimited = await worker.fetch(
      req(
        '/api/auth/register',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: 'rl5@example.com', password: 'Password123!' }),
        },
        regIp
      ),
      env,
      mockCtx
    );
    expect(regLimited.status).toBe(429);

    // 6. login rate limit (12/10m/IP+email -> 13th returns 429)
    const loginIp = { 'CF-Connecting-IP': '203.0.113.66' };
    for (let i = 0; i < 12; i++) {
      const r = await worker.fetch(
        req(
          '/api/auth/login',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email: 'lock@example.com', password: 'WrongPassword!' }),
          },
          loginIp
        ),
        env,
        mockCtx
      );
      expect(r.status, `login #${i + 1}`).toBe(401);
    }
    const loginLimited = await worker.fetch(
      req(
        '/api/auth/login',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: 'lock@example.com', password: 'WrongPassword!' }),
        },
        loginIp
      ),
      env,
      mockCtx
    );
    expect(loginLimited.status).toBe(429);
  });

  it('enforces Cloud Vault GC >80 batching, corrupt chunk 409, cross-user DELETE isolation, and cross-origin write 403', async () => {
    const regA = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'vaulta@example.com', password: 'Password123!' }),
      }),
      env,
      mockCtx
    );
    const sidA = extractCookieValue(regA, 'inktrope_sid')!;
    const userA = (await regA.json()).user;

    const regB = await worker.fetch(
      req('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'vaultb@example.com', password: 'Password123!' }),
      }),
      env,
      mockCtx
    );
    const sidB = extractCookieValue(regB, 'inktrope_sid')!;

    // 1. Cross-origin Cloud Vault write rejections -> 403
    const evilWrites: Array<[string, RequestInit]> = [
      [
        '/api/cloud/projects/act_xorig',
        {
          method: 'PUT',
          headers: { Origin: 'https://evil.example', 'Content-Type': 'application/json' },
          body: JSON.stringify({ project: { id: 'act_xorig', name: 'Evil' } }),
        },
      ],
      [
        '/api/cloud/projects/act_xorig',
        { method: 'DELETE', headers: { Origin: 'https://evil.example' } },
      ],
      [
        '/api/cloud/blobs/blob_xorig',
        { method: 'PUT', headers: { Origin: 'https://evil.example', 'Content-Type': 'image/png' }, body: makePngBytes() },
      ],
      [
        '/api/cloud/blobs/gc',
        {
          method: 'POST',
          headers: { Origin: 'https://evil.example', 'Content-Type': 'application/json' },
          body: JSON.stringify({ activeKeys: [] }),
        },
      ],
    ];
    for (const [path, init] of evilWrites) {
      const r = await worker.fetch(req(path, init, { Cookie: `inktrope_sid=${sidA}` }), env, mockCtx);
      expect(r.status, `${init.method} ${path}`).toBe(403);
    }

    // 2. Cross-user DELETE /api/cloud/projects/:id isolation
    await worker.fetch(
      req(
        '/api/cloud/projects/act_iso_keep',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ project: { id: 'act_iso_keep', name: 'A-Owned' } }),
        },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    const delByB = await worker.fetch(
      req('/api/cloud/projects/act_iso_keep', { method: 'DELETE' }, { Cookie: `inktrope_sid=${sidB}` }),
      env,
      mockCtx
    );
    expect(delByB.status).toBe(200);
    const listAAfter = await (
      await worker.fetch(req('/api/cloud/projects', {}, { Cookie: `inktrope_sid=${sidA}` }), env, mockCtx)
    ).json();
    expect(listAAfter.projects.some((p: { id: string }) => p.id === 'act_iso_keep')).toBe(true);
    expect(listAAfter.tombstones).toHaveLength(0);

    // 3. GET /api/cloud/blobs/:key corrupt/missing chunk -> 409
    const twoChunkPng = new Uint8Array(250_000);
    twoChunkPng.set(makePngBytes(16, 16), 0);
    const putTwo = await worker.fetch(
      req(
        '/api/cloud/blobs/blob_corrupt_me',
        { method: 'PUT', headers: { 'Content-Type': 'image/png' }, body: twoChunkPng },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(putTwo.status).toBe(200);
    db.blobs = db.blobs.filter(
      (b) => !(b.user_id === userA.id && b.blob_key === 'blob_corrupt_me' && b.chunk_index === 1)
    );
    const getMissingChunk = await worker.fetch(
      req('/api/cloud/blobs/blob_corrupt_me', {}, { Cookie: `inktrope_sid=${sidA}` }),
      env,
      mockCtx
    );
    expect(getMissingChunk.status).toBe(409);
    expect((await getMissingChunk.json()).code).toBe('corrupt_blob_chunks');

    // Size mismatch corruption -> 409
    db.blobs.push({
      user_id: userA.id,
      blob_key: 'blob_corrupt_me',
      chunk_index: 1,
      total_chunks: 2,
      mime_type: 'image/png',
      byte_size: 250_000,
      data_b64: 'AAAA',
      updated_at: Date.now(),
    });
    const getBadSize = await worker.fetch(
      req('/api/cloud/blobs/blob_corrupt_me', {}, { Cookie: `inktrope_sid=${sidA}` }),
      env,
      mockCtx
    );
    expect(getBadSize.status).toBe(409);
    expect((await getBadSize.json()).code).toBe('corrupt_blob_size');

    // 4. blobs/gc >80 keys batching (<= 80 statements per D1 batch call)
    db.blobs = [];
    for (let i = 0; i < 95; i++) {
      db.blobs.push({
        user_id: userA.id,
        blob_key: `orphan_${String(i).padStart(3, '0')}`,
        chunk_index: 0,
        total_chunks: 1,
        mime_type: 'image/png',
        byte_size: 33,
        data_b64: 'AAAA',
        updated_at: Date.now(),
      });
    }
    db.blobs.push({
      user_id: userA.id,
      blob_key: 'keep_alive_1',
      chunk_index: 0,
      total_chunks: 1,
      mime_type: 'image/png',
      byte_size: 33,
      data_b64: 'AAAA',
      updated_at: Date.now(),
    });

    const batchSizes: number[] = [];
    const origBatch = db.batch.bind(db);
    vi.spyOn(db, 'batch').mockImplementation(async (stmts) => {
      batchSizes.push(stmts.length);
      return origBatch(stmts);
    });

    const gcRes = await worker.fetch(
      req(
        '/api/cloud/blobs/gc',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ activeKeys: ['keep_alive_1'] }),
        },
        { Cookie: `inktrope_sid=${sidA}` }
      ),
      env,
      mockCtx
    );
    expect(gcRes.status).toBe(200);
    expect((await gcRes.json()).removed).toBe(95);
    expect(batchSizes).toEqual([80, 15]);
    expect(db.blobs.map((b) => b.blob_key)).toEqual(['keep_alive_1']);
  });

  it('enforces share security edges (403, expired 404, malformed %E0%A4%A 400, 429 GET rate limit, 413, 400 mime) and POST 404 JSON on removed routes', async () => {
    const validPayload = 'eJwLycgsVgAAAxEBQg';

    // 1. Cross-origin POST /api/share -> 403
    const crossOriginShare = await worker.fetch(
      req('/api/share', {
        method: 'POST',
        headers: { Origin: 'https://evil.example', 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind: 'actor-showcase', payloadB64: validPayload }),
      }),
      env,
      mockCtx
    );
    expect(crossOriginShare.status).toBe(403);

    const crossSiteFetch = await worker.fetch(
      req('/api/share', {
        method: 'POST',
        headers: { 'Sec-Fetch-Site': 'cross-site', 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind: 'actor-showcase', payloadB64: validPayload }),
      }),
      env,
      mockCtx
    );
    expect(crossSiteFetch.status).toBe(403);

    // 2. Oversized payload -> 413
    const oversized = await worker.fetch(
      req('/api/share', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind: 'actor-showcase', payloadB64: 'A'.repeat(524_289) }),
      }),
      env,
      mockCtx
    );
    expect(oversized.status).toBe(413);

    // 3. Disallowed mimeType -> 400
    const badMime = await worker.fetch(
      req('/api/share', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          kind: 'actor-showcase',
          payloadB64: validPayload,
          mimeType: 'text/html',
        }),
      }),
      env,
      mockCtx
    );
    expect(badMime.status).toBe(400);

    // 4. Malformed / invalid share IDs -> 400 (specifically %E0%A4%A MUST NOT 500 — P2-D4!)
    for (const badId of ['%E0%A4%A', 'short', 'bad!chars']) {
      const r = await worker.fetch(req(`/api/share/${badId}`), env, mockCtx);
      expect(r.status, badId).toBe(400);
      expect(r.headers.get('Content-Type')).toContain('application/json');
    }

    // 5. Expired share -> 404
    db.shared.set('expired12345', {
      id: 'expired12345',
      kind: 'actor-showcase',
      payload_b64: validPayload,
      mime_type: 'application/x-inktrope-actor-showcase',
      byte_size: 14,
      ip_hash: 'deadbeef',
      created_at: Date.now() - 10_000,
      expires_at: Date.now() - 1_000,
    });
    const expiredRes = await worker.fetch(req('/api/share/expired12345'), env, mockCtx);
    expect(expiredRes.status).toBe(404);

    // 6. GET /api/share/:id rate limit (120 / 10m / IP -> 121st returns 429)
    db.shared.set('validshare01', {
      id: 'validshare01',
      kind: 'actor-showcase',
      payload_b64: validPayload,
      mime_type: 'application/x-inktrope-actor-showcase',
      byte_size: 14,
      ip_hash: 'deadbeef',
      created_at: Date.now(),
      expires_at: Date.now() + 60_000,
    });
    const getIp = { 'CF-Connecting-IP': '198.51.100.99' };
    for (let i = 0; i < 120; i++) {
      const r = await worker.fetch(req('/api/share/validshare01', {}, getIp), env, mockCtx);
      expect(r.status, `share GET #${i + 1}`).toBe(200);
    }
    const getLimited = await worker.fetch(req('/api/share/validshare01', {}, getIp), env, mockCtx);
    expect(getLimited.status).toBe(429);

    // 7. POST method on removed legacy paths -> strict 404 JSON (never 200 HTML)
    for (const removed of [
      '/api/ai/status',
      '/api/ai/generate',
      '/api/boost/submit',
      '/api/rig/submit',
      '/api/rig/jobs/123',
      '/api/mux/safari',
    ]) {
      const r = await worker.fetch(req(removed, { method: 'POST' }), env, mockCtx);
      expect(r.status, `POST ${removed}`).toBe(404);
      expect(r.headers.get('Content-Type')).toContain('application/json');
      expect(await r.json()).toEqual({ ok: false, error: 'Bulunamadı' });
    }
    expect(getAssetsCalls()).toBe(0);
  });
});

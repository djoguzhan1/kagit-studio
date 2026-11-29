import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest';
import { deflateRawSync } from '../zipBuilder';
import worker from '../../../worker/index.js';

// ============================================================================
// REAL RELATIONAL SQLITE 3.40+ D1 ENGINE (EXECUTES REAL migrations/0001..0004.sql!)
// Uses dynamic Node builtin loader so browser-mode `tsc --noEmit` requires zero `@types/node`.
// ============================================================================

interface NodeChildProc {
  stdin: { write(chunk: string): boolean };
  stdout: unknown;
  kill(signal?: string): boolean;
}

interface NodeChildProcessMod {
  spawn(
    cmd: string,
    args: string[],
    opts: { stdio: [string, string, string]; env: Record<string, string> }
  ): NodeChildProc;
}

interface NodeFsMod {
  readFileSync(path: string, enc: string): string;
}

interface NodePathMod {
  resolve(...segments: string[]): string;
}

interface NodeReadlineMod {
  createInterface(opts: { input: unknown }): {
    on(event: 'line', cb: (line: string) => void): void;
  };
}

async function dynamicImport<T>(spec: string): Promise<T> {
  return (await import(/* @vite-ignore */ spec)) as T;
}

const PYTHON_SQLITE_DAEMON = `
import json, sqlite3, sys

conn = sqlite3.connect(":memory:", isolation_level=None)
conn.row_factory = sqlite3.Row
conn.execute("PRAGMA foreign_keys = ON")

def row_to_dict(row):
    if row is None:
        return None
    return {k: row[k] for k in row.keys()}

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    req = json.loads(raw_line)
    req_id = req["id"]
    op = req["op"]
    try:
        if op == "exec_script":
            conn.executescript(req["sql"])
            conn.execute("PRAGMA foreign_keys = ON")
            resp = {"id": req_id, "ok": True, "result": True}
        elif op == "first":
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(req["sql"], req.get("params", []))
                row = cur.fetchone()
                conn.commit()
                resp = {"id": req_id, "ok": True, "result": row_to_dict(row)}
            except Exception:
                conn.rollback()
                raise
        elif op == "all":
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(req["sql"], req.get("params", []))
                rows = [row_to_dict(r) for r in cur.fetchall()]
                changes = conn.total_changes
                conn.commit()
                resp = {"id": req_id, "ok": True, "result": {"results": rows, "success": True, "meta": {"changes": changes}}}
            except Exception:
                conn.rollback()
                raise
        elif op == "run":
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                before = conn.total_changes
                cur.execute(req["sql"], req.get("params", []))
                rows = [row_to_dict(r) for r in cur.fetchall()] if cur.description else []
                changes = conn.total_changes - before
                last_id = cur.lastrowid
                conn.commit()
                resp = {"id": req_id, "ok": True, "result": {"results": rows, "success": True, "meta": {"changes": changes, "last_row_id": last_id}}}
            except Exception:
                conn.rollback()
                raise
        elif op == "batch":
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            out = []
            try:
                for item in req["statements"]:
                    before = conn.total_changes
                    cur.execute(item["sql"], item.get("params", []))
                    rows = [row_to_dict(r) for r in cur.fetchall()] if cur.description else []
                    changes = conn.total_changes - before
                    out.append({"results": rows, "success": True, "meta": {"changes": changes}})
                conn.commit()
                resp = {"id": req_id, "ok": True, "result": out}
            except Exception:
                conn.rollback()
                raise
        else:
            raise ValueError(f"Unknown op: {op}")
    except Exception as exc:
        resp = {"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
`;

class RealSqliteD1Database {
  private proc!: NodeChildProc;
  private fsMod!: NodeFsMod;
  private pathMod!: NodePathMod;
  private nextId = 1;
  private pending = new Map<
    number,
    { resolve: (val: unknown) => void; reject: (err: Error) => void }
  >();

  async init(): Promise<void> {
    const [cpMod, fsMod, pathMod, rlMod] = await Promise.all([
      dynamicImport<NodeChildProcessMod>('node:child_process'),
      dynamicImport<NodeFsMod>('node:fs'),
      dynamicImport<NodePathMod>('node:path'),
      dynamicImport<NodeReadlineMod>('node:readline'),
    ]);
    this.fsMod = fsMod;
    this.pathMod = pathMod;

    const hostEnv =
      ((globalThis as unknown as { process?: { env?: Record<string, string> } }).process?.env) ?? {};

    this.proc = cpMod.spawn('python3', ['-u', '-c', PYTHON_SQLITE_DAEMON], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...hostEnv, PYTHONDONTWRITEBYTECODE: '1' },
    });

    const rl = rlMod.createInterface({ input: this.proc.stdout });
    rl.on('line', (line: string) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line) as {
        id: number;
        ok: boolean;
        result?: unknown;
        error?: string;
      };
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(new Error(msg.error || 'SQLite D1 error'));
      }
    });

    const cwd =
      ((globalThis as unknown as { process?: { cwd?: () => string } }).process?.cwd?.()) ?? '.';
    const migDir = this.pathMod.resolve(cwd, 'migrations');
    await this.execMigrations([
      this.pathMod.resolve(migDir, '0001_init.sql'),
      this.pathMod.resolve(migDir, '0002_ai_budget_and_cache.sql'),
      this.pathMod.resolve(migDir, '0003_shared_links.sql'),
      this.pathMod.resolve(migDir, '0004_f206_hardening.sql'),
    ]);
  }

  private rpc<T = unknown>(payload: Record<string, unknown>): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolvePromise, rejectPromise) => {
      this.pending.set(id, {
        resolve: (v) => resolvePromise(v as T),
        reject: rejectPromise,
      });
      this.proc.stdin.write(JSON.stringify({ id, ...payload }) + '\n');
    });
  }

  async execMigrations(sqlFiles: string[]): Promise<void> {
    for (const filePath of sqlFiles) {
      const sql = this.fsMod.readFileSync(filePath, 'utf8');
      await this.rpc({ op: 'exec_script', sql });
    }
  }

  async resetAllData(): Promise<void> {
    await this.rpc({
      op: 'exec_script',
      sql: `
        DELETE FROM oauth_link_challenges;
        DELETE FROM edge_rate_limits;
        DELETE FROM project_tombstones;
        DELETE FROM shared_snapshots;
        DELETE FROM ai_turnaround_cache;
        DELETE FROM ai_usage_ledger;
        DELETE FROM project_blobs;
        DELETE FROM projects;
        DELETE FROM sessions;
        DELETE FROM users;
      `,
    });
  }

  prepare(sql: string) {
    const makeBound = (params: unknown[]) => ({
      sql,
      params,
      bind: (...more: unknown[]) => makeBound(more),
      first: async <T = Record<string, unknown>>(colName?: string): Promise<T | null> => {
        const row = await this.rpc<Record<string, unknown> | null>({
          op: 'first',
          sql,
          params,
        });
        if (!row) return null;
        if (colName) return (row[colName] as T) ?? null;
        return row as T;
      },
      all: async <T = Record<string, unknown>>() => {
        return this.rpc<{ results: T[]; success: boolean; meta: Record<string, unknown> }>({
          op: 'all',
          sql,
          params,
        });
      },
      run: async () => {
        return this.rpc<{ results: unknown[]; success: boolean; meta: Record<string, unknown> }>({
          op: 'run',
          sql,
          params,
        });
      },
    });
    return makeBound([]);
  }

  async batch(statements: Array<{ sql: string; params: unknown[] }>) {
    return this.rpc<unknown[]>({
      op: 'batch',
      statements: statements.map((s) => ({ sql: s.sql, params: s.params })),
    });
  }

  close(): void {
    this.proc?.kill('SIGTERM');
  }
}

// ============================================================================
// BINARY PAYLOAD & COOKIE HELPERS
// ============================================================================

function toBodyArrayBuffer(u8: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(u8.byteLength);
  copy.set(u8);
  return copy.buffer;
}

function parseSetCookies(res: Response): Record<string, string> {
  const out: Record<string, string> = {};
  const headersAny = res.headers as unknown as { getSetCookie?: () => string[] };
  const rawList =
    typeof headersAny.getSetCookie === 'function'
      ? headersAny.getSetCookie()
      : (res.headers.get('set-cookie') || '').split(/,(?=\s*[A-Za-z0-9_-]+=)/);

  for (const item of rawList) {
    if (!item) continue;
    const firstPair = item.split(';')[0]?.trim();
    if (!firstPair) continue;
    const eq = firstPair.indexOf('=');
    if (eq > 0) {
      out[firstPair.slice(0, eq).trim()] = firstPair.slice(eq + 1).trim();
    }
  }
  return out;
}

function buildAdobeXmpJpegBytes(): Uint8Array {
  const xmp = new TextEncoder().encode(
    'http://ns.adobe.com/xap/1.0/\0<?xpacket begin="\uFEFF" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta><rdf:RDF><rdf:Description/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
  );
  const segLen = 2 + xmp.byteLength;
  const out = new Uint8Array(2 + 2 + segLen + 19 + 4);
  let p = 0;
  out[p++] = 0xff;
  out[p++] = 0xd8;
  out[p++] = 0xff;
  out[p++] = 0xe1;
  out[p++] = (segLen >>> 8) & 0xff;
  out[p++] = segLen & 0xff;
  out.set(xmp, p);
  p += xmp.byteLength;
  out.set(
    [
      0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x20, 0x00, 0x20, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11,
      0x01, 0x03, 0x11, 0x01,
    ],
    p
  );
  p += 19;
  out.set([0xff, 0xd9, 0x00, 0x00], p);
  return out.subarray(0, p + 2);
}

function buildValidMiniPngDataUrl(): string {
  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdrData = new Uint8Array([0, 0, 0, 8, 0, 0, 0, 8, 8, 6, 0, 0, 0]);
  const raw = new Uint8Array(8 * (1 + 8 * 4));
  const rawDeflated = deflateRawSync(raw);

  let s1 = 1;
  let s2 = 0;
  for (let i = 0; i < raw.byteLength; i++) {
    s1 = (s1 + raw[i]) % 65521;
    s2 = (s2 + s1) % 65521;
  }
  const adler = ((s2 << 16) | s1) >>> 0;
  const idatData = new Uint8Array(2 + rawDeflated.byteLength + 4);
  idatData[0] = 0x78;
  idatData[1] = 0x9c;
  idatData.set(rawDeflated, 2);
  new DataView(idatData.buffer).setUint32(2 + rawDeflated.byteLength, adler);

  const crcTab = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTab[i] = c >>> 0;
  }
  const crc = (b: Uint8Array) => {
    let c = 0xffffffff;
    for (let i = 0; i < b.byteLength; i++) c = crcTab[(c ^ b[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const mk = (t: string, d: Uint8Array) => {
    const c = new Uint8Array(12 + d.byteLength);
    const dv = new DataView(c.buffer);
    dv.setUint32(0, d.byteLength);
    for (let i = 0; i < 4; i++) c[4 + i] = t.charCodeAt(i);
    c.set(d, 8);
    dv.setUint32(8 + d.byteLength, crc(c.subarray(4, 8 + d.byteLength)));
    return c;
  };
  const ihdr = mk('IHDR', ihdrData);
  const idat = mk('IDAT', idatData);
  const iend = mk('IEND', new Uint8Array(0));
  const full = new Uint8Array(sig.byteLength + ihdr.byteLength + idat.byteLength + iend.byteLength);
  full.set(sig, 0);
  full.set(ihdr, sig.byteLength);
  full.set(idat, sig.byteLength + ihdr.byteLength);
  full.set(iend, sig.byteLength + ihdr.byteLength + idat.byteLength);

  let bin = '';
  for (let i = 0; i < full.byteLength; i++) bin += String.fromCharCode(full[i]);
  return `data:image/png;base64,${btoa(bin)}`;
}

// ============================================================================
// TEST HARNESS SETUP
// ============================================================================

let d1: RealSqliteD1Database;
const ORIGIN = 'https://inktrope.com';

const ctxStub = {
  waitUntil: (p: Promise<unknown>) => {
    void p.catch(() => {});
  },
};

function makeEnv(extra?: Record<string, unknown>) {
  return {
    DB: d1,
    GOOGLE_CLIENT_ID: 'test-google-client-id.apps.googleusercontent.com',
    GOOGLE_CLIENT_SECRET: 'test-google-client-secret',
    AI: {
      run: async (model: string) => {
        if (String(model).includes('flux') || String(model).includes('klein')) {
          return { image: buildValidMiniPngDataUrl().split(',')[1] };
        }
        if (String(model).includes('llama-3.2-11b-vision')) {
          return {
            response: JSON.stringify({
              head: 'Yuvarlak kafa',
              torso: 'Kırmızı atkılı gövde',
              limbs: 'İnce kollar ve bacaklar',
              tip: 'Yandan silüeti koru',
            }),
          };
        }
        return {
          response: {
            title: 'Test Sahnesi',
            shots: [
              {
                title: 'Plan 1',
                durationSec: 3.0,
                scene: 'meadow',
                camera: 'wide',
                transition: 'cut',
                primaryActorId: 'actor-1',
                narration: 'Başlangıç',
                actorTracks: [
                  {
                    actorId: 'actor-1',
                    action: 'walk-natural',
                    emotion: 'happy',
                    startX: 0.25,
                    endX: 0.55,
                    groundY: 0.8,
                    viewYawDeg: 0,
                    lookAtActorId: null,
                    dialogue: 'Merhaba!',
                  },
                ],
              },
            ],
          },
        };
      },
    },
    ...extra,
  };
}

async function callWorker(
  path: string,
  init: RequestInit & { cookie?: string; ip?: string } = {},
  envOverride?: Record<string, unknown>
): Promise<Response> {
  const headers = new Headers(init.headers || {});
  if (!headers.has('Origin') && init.method && init.method !== 'GET') {
    headers.set('Origin', ORIGIN);
  }
  if (init.cookie) {
    headers.set('Cookie', init.cookie);
  }
  headers.set('CF-Connecting-IP', init.ip || '203.0.113.42');

  const req = new Request(`${ORIGIN}${path}`, {
    ...init,
    headers,
  });
  return worker.fetch(req, makeEnv(envOverride), ctxStub);
}

beforeAll(async () => {
  d1 = new RealSqliteD1Database();
  await d1.init();
});

afterAll(() => {
  d1?.close();
});

beforeEach(async () => {
  await d1.resetAllData();
  vi.restoreAllMocks();
});

// ============================================================================
// ATTACK 1 (`U3-01`): GOOGLE OAUTH PRE-ACCOUNT TAKEOVER (EMPTY SQUATTER vs VAULT LINK PROMPT)
// ============================================================================

describe('F2-06 Real SQLite D1 — Attack 1 (U3-01 Google OAuth Pre-Account Takeover Defense)', () => {
  function mockGoogleOAuthUpstream(profile: {
    sub: string;
    email: string;
    email_verified: boolean;
    name: string;
  }) {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const urlStr = typeof input === 'string' ? input : (input as Request).url;
      if (urlStr === 'https://oauth2.googleapis.com/token') {
        return new Response(JSON.stringify({ access_token: 'goog_access_tok_123' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (urlStr === 'https://openidconnect.googleapis.com/v1/userinfo') {
        return new Response(JSON.stringify(profile), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      throw new Error(`Unexpected external fetch: ${urlStr}`);
    });
  }

  async function startGoogleFlowAndExtractState(): Promise<{ state: string; oauthCookie: string }> {
    const startRes = await callWorker('/api/auth/google/start', { method: 'GET' });
    expect(startRes.status).toBe(302);
    const redirectLoc = new URL(startRes.headers.get('Location')!);
    const state = redirectLoc.searchParams.get('state')!;
    expect(state.length).toBeGreaterThan(10);
    expect(redirectLoc.searchParams.get('code_challenge_method')).toBe('S256');
    const cookies = parseSetCookies(startRes);
    expect(cookies.inktrope_oauth).toBeTruthy();
    return { state, oauthCookie: `inktrope_oauth=${cookies.inktrope_oauth}` };
  }

  it('(a) Empty shadow squatter vault: wipes attacker session & password, attacker cookie gets 401 on cloud routes', async () => {
    const regRes = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: 'victim@example.com',
        password: 'AttackerPassword99!',
        name: 'Squatter',
      }),
      ip: '198.51.100.10',
    });
    expect(regRes.status).toBe(201);
    const attackerSid = parseSetCookies(regRes).inktrope_sid;
    expect(attackerSid).toBeTruthy();
    const attackerUser = ((await regRes.json()) as { user: { id: string } }).user;

    mockGoogleOAuthUpstream({
      sub: 'google_sub_victim_verified_001',
      email: 'victim@example.com',
      email_verified: true,
      name: 'Real Victim',
    });
    const { state, oauthCookie } = await startGoogleFlowAndExtractState();
    const cbRes = await callWorker(
      `/api/auth/google/callback?code=valid_code_1&state=${encodeURIComponent(state)}`,
      { method: 'GET', cookie: oauthCookie, ip: '203.0.113.77' }
    );
    expect(cbRes.status).toBe(302);
    expect(cbRes.headers.get('Location')).toBe(`${ORIGIN}/?auth=ok`);

    const victimSid = parseSetCookies(cbRes).inktrope_sid;
    expect(victimSid).toBeTruthy();
    expect(victimSid).not.toBe(attackerSid);

    const attackerProbe = await callWorker('/api/cloud/projects', {
      method: 'GET',
      cookie: `inktrope_sid=${attackerSid}`,
    });
    expect(attackerProbe.status).toBe(401);

    const attackerPwLogin = await callWorker('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: 'victim@example.com', password: 'AttackerPassword99!' }),
      ip: '198.51.100.11',
    });
    expect(attackerPwLogin.status).toBe(401);

    const dbUser = await d1
      .prepare(`SELECT id, password_hash, google_sub, email_verified FROM users WHERE email = ?`)
      .bind('victim@example.com')
      .first<{
        id: string;
        password_hash: string | null;
        google_sub: string;
        email_verified: number;
      }>();
    expect(dbUser).not.toBeNull();
    expect(dbUser!.id).not.toBe(attackerUser.id);
    expect(dbUser!.password_hash).toBeNull();
    expect(dbUser!.google_sub).toBe('google_sub_victim_verified_001');
    expect(dbUser!.email_verified).toBe(1);
  });

  it('(b) Non-empty vault: preserves password_hash, redirects 302 /?auth=link_prompt, rejects wrong password (401), and links on right password', async () => {
    const regRes = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: 'artist@example.com',
        password: 'ArtistSecretPassword!42',
        name: 'Original Artist',
      }),
      ip: '198.51.100.20',
    });
    expect(regRes.status).toBe(201);
    const origSid = parseSetCookies(regRes).inktrope_sid;
    const origUserId = ((await regRes.json()) as { user: { id: string } }).user.id;

    const putProj = await callWorker('/api/cloud/projects/prj_existing_1', {
      method: 'PUT',
      cookie: `inktrope_sid=${origSid}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Önemli Defterim',
        project: { id: 'prj_existing_1', name: 'Önemli Defterim', frames: [] },
        blobKeys: [],
      }),
    });
    expect(putProj.status).toBe(200);

    mockGoogleOAuthUpstream({
      sub: 'google_sub_artist_999',
      email: 'artist@example.com',
      email_verified: true,
      name: 'Artist Google',
    });
    const { state, oauthCookie } = await startGoogleFlowAndExtractState();
    const cbRes = await callWorker(
      `/api/auth/google/callback?code=valid_code_2&state=${encodeURIComponent(state)}`,
      { method: 'GET', cookie: oauthCookie, ip: '203.0.113.88' }
    );

    expect(cbRes.status).toBe(302);
    expect(cbRes.headers.get('Location')).toBe(`${ORIGIN}/?auth=link_prompt`);
    const cbCookies = parseSetCookies(cbRes);
    expect(cbCookies.inktrope_oauth_link).toBeTruthy();
    expect(cbCookies.inktrope_sid).toBeUndefined();

    const beforeLinkRow = await d1
      .prepare(`SELECT password_hash, google_sub FROM users WHERE id = ?`)
      .bind(origUserId)
      .first<{ password_hash: string | null; google_sub: string | null }>();
    expect(beforeLinkRow?.password_hash).toBeTruthy();
    expect(beforeLinkRow?.google_sub).toBeNull();

    const wrongLinkRes = await callWorker('/api/auth/google/link-existing', {
      method: 'POST',
      cookie: `inktrope_oauth_link=${cbCookies.inktrope_oauth_link}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: 'WrongPassword123!' }),
    });
    expect(wrongLinkRes.status).toBe(401);

    const rightLinkRes = await callWorker('/api/auth/google/link-existing', {
      method: 'POST',
      cookie: `inktrope_oauth_link=${cbCookies.inktrope_oauth_link}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: 'ArtistSecretPassword!42' }),
    });
    expect(rightLinkRes.status).toBe(200);
    const linkedSid = parseSetCookies(rightLinkRes).inktrope_sid;
    expect(linkedSid).toBeTruthy();

    const oldSessionCheck = await callWorker('/api/cloud/projects', {
      method: 'GET',
      cookie: `inktrope_sid=${origSid}`,
    });
    expect(oldSessionCheck.status).toBe(401);

    const newSessionCheck = await callWorker('/api/cloud/projects', {
      method: 'GET',
      cookie: `inktrope_sid=${linkedSid}`,
    });
    expect(newSessionCheck.status).toBe(200);
    const listJson = (await newSessionCheck.json()) as { projects: Array<{ id: string }> };
    expect(listJson.projects.map((p) => p.id)).toEqual(['prj_existing_1']);
  });

  it('(c) Squatter planted a trap project: victim chooses /api/auth/google/claim-clean to evict squatter vault and claim clean account', async () => {
    const regSquatter = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: 'trapped@example.com',
        password: 'SquatterTrapPassword!9',
        name: 'Trap Squatter',
      }),
      ip: '198.51.100.30',
    });
    expect(regSquatter.status).toBe(201);
    const squatterSid = parseSetCookies(regSquatter).inktrope_sid;

    // Squatter plants a trap project so vaultCount > 0
    await callWorker('/api/cloud/projects/prj_trap_payload', {
      method: 'PUT',
      cookie: `inktrope_sid=${squatterSid}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Trap',
        project: { id: 'prj_trap_payload', name: 'Trap', frames: [] },
        blobKeys: [],
      }),
    });

    mockGoogleOAuthUpstream({
      sub: 'google_sub_trapped_victim_777',
      email: 'trapped@example.com',
      email_verified: true,
      name: 'Clean Victim',
    });
    const { state, oauthCookie } = await startGoogleFlowAndExtractState();
    const cbRes = await callWorker(
      `/api/auth/google/callback?code=valid_code_3&state=${encodeURIComponent(state)}`,
      { method: 'GET', cookie: oauthCookie, ip: '203.0.113.99' }
    );
    expect(cbRes.status).toBe(302);
    expect(cbRes.headers.get('Location')).toBe(`${ORIGIN}/?auth=link_prompt`);
    const linkCookie = parseSetCookies(cbRes).inktrope_oauth_link;

    const claimRes = await callWorker('/api/auth/google/claim-clean', {
      method: 'POST',
      cookie: `inktrope_oauth_link=${linkCookie}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirmClean: true }),
    });
    expect(claimRes.status).toBe(200);
    const cleanSid = parseSetCookies(claimRes).inktrope_sid;

    // Squatter session is dead (401) and victim starts with 0 projects (trap project purged!)
    const squatterCheck = await callWorker('/api/cloud/projects', {
      method: 'GET',
      cookie: `inktrope_sid=${squatterSid}`,
    });
    expect(squatterCheck.status).toBe(401);

    const cleanVault = await callWorker('/api/cloud/projects', {
      method: 'GET',
      cookie: `inktrope_sid=${cleanSid}`,
    });
    expect(cleanVault.status).toBe(200);
    const cleanJson = (await cleanVault.json()) as { projects: unknown[] };
    expect(cleanJson.projects).toEqual([]);
  });
});

// ============================================================================
// ATTACK 2 (`VETO-S2-03`): $19.00 MONTHLY AI SPEND RESET LOOP VIA ACCOUNT DELETION
// ============================================================================

describe('F2-06 Real SQLite D1 — Attack 2 (VETO-S2-03 $19.00 Monthly Hard Cap Survives Account Deletion)', () => {
  it('anonymizes ai_usage_ledger on DELETE /api/auth/account instead of deleting spend, blocking $19.00 cap bypass across new accounts', async () => {
    const nowIso = new Date().toISOString();
    const dayKey = nowIso.slice(0, 10);
    const monthKey = nowIso.slice(0, 7);

    await d1
      .prepare(
        `INSERT INTO ai_usage_ledger (day_key, month_key, actor_key, feature, model, neurons, cost_usd, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .bind(
        dayKey,
        monthKey,
        'u:usr_baseline_community',
        'side_guide',
        '@cf/meta/llama-3.2-11b-vision-instruct',
        15_000,
        18.975,
        Date.now() - 5_000
      )
      .run();

    const reg1 = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: 'loop1@example.com',
        password: 'LoopPassword123!',
        name: 'Loop 1',
      }),
      ip: '192.0.2.11',
    });
    expect(reg1.status).toBe(201);
    const sid1 = parseSetCookies(reg1).inktrope_sid;
    const uid1 = ((await reg1.json()) as { user: { id: string } }).user.id;

    const frontDataUrl = buildValidMiniPngDataUrl();
    const aiSpend1 = await callWorker('/api/ai/side-guide', {
      method: 'POST',
      cookie: `inktrope_sid=${sid1}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageDataUrl: frontDataUrl,
        targetAngle: 'side',
        creatureClass: 'humanoid',
        locale: 'tr',
      }),
      ip: '192.0.2.11',
    });
    expect(aiSpend1.status).toBe(200);

    const delRes = await callWorker('/api/auth/account', {
      method: 'DELETE',
      cookie: `inktrope_sid=${sid1}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirmDelete: true }),
      ip: '192.0.2.11',
    });
    expect(delRes.status).toBe(200);

    const deletedUserRow = await d1
      .prepare(`SELECT id FROM users WHERE id = ?`)
      .bind(uid1)
      .first();
    expect(deletedUserRow).toBeNull();

    const rawPiiLeak = await d1
      .prepare(`SELECT COUNT(*) AS cnt FROM ai_usage_ledger WHERE actor_key = ?`)
      .bind(`u:${uid1}`)
      .first<{ cnt: number }>();
    expect(Number(rawPiiLeak?.cnt || 0)).toBe(0);

    const anonymizedRow = await d1
      .prepare(
        `SELECT actor_key, cost_usd FROM ai_usage_ledger WHERE actor_key LIKE 'deleted:%' LIMIT 1`
      )
      .first<{ actor_key: string; cost_usd: number }>();
    expect(anonymizedRow).not.toBeNull();
    expect(anonymizedRow!.actor_key).toMatch(/^deleted:[0-9a-f]{24}$/);
    expect(anonymizedRow!.actor_key).not.toContain(uid1);
    expect(Number(anonymizedRow!.cost_usd)).toBeGreaterThan(0.015);

    const reg2 = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: 'loop2@example.com',
        password: 'LoopPassword123!',
        name: 'Loop 2',
      }),
      ip: '192.0.2.22',
    });
    expect(reg2.status).toBe(201);
    const sid2 = parseSetCookies(reg2).inktrope_sid;

    const blockedSpend = await callWorker('/api/ai/side-guide', {
      method: 'POST',
      cookie: `inktrope_sid=${sid2}`,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageDataUrl: frontDataUrl,
        targetAngle: 'back',
        creatureClass: 'humanoid',
        locale: 'tr',
      }),
      ip: '192.0.2.22',
    });
    expect(blockedSpend.status).toBe(429);
    const blockedJson = (await blockedSpend.json()) as { ok: boolean; code: string };
    expect(blockedJson.ok).toBe(false);
    expect(blockedJson.code).toBe('budget_capped');

    const sumRow = await d1
      .prepare(
        `SELECT COALESCE(SUM(cost_usd), 0) AS total_usd FROM ai_usage_ledger WHERE month_key = ?`
      )
      .bind(monthKey)
      .first<{ total_usd: number }>();
    expect(Number(sumRow?.total_usd)).toBeLessThanOrEqual(19.0);
    expect(Number(sumRow?.total_usd)).toBeGreaterThan(18.98);
  });
});

// ============================================================================
// ATTACK 3 (`U3-02`): MULTI-TAB `X-Expected-User-Id` 409 ZERO-LEAK & LOGOUT EXEMPTION
// ============================================================================

describe('F2-06 Real SQLite D1 — Attack 3 (U3-02 Multi-Tab X-Expected-User-Id 409 Zero-PII & Logout)', () => {
  it('rejects cross-tab Alice->Bob mutation with 409, writes 0 rows to Bob vault, leaks 0 trace of Bob identity, and allows logout (200)', async () => {
    const regAlice = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: 'alice.secret@example.com',
        password: 'AlicePassword123!',
        name: 'Alice',
      }),
      ip: '198.51.100.51',
    });
    const aliceUser = ((await regAlice.json()) as { user: { id: string; email: string } }).user;

    const regBob = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: 'bob.private@example.com',
        password: 'BobPassword12345!',
        name: 'Bob Private',
      }),
      ip: '198.51.100.52',
    });
    const bobSid = parseSetCookies(regBob).inktrope_sid;
    const bobUser = ((await regBob.json()) as { user: { id: string; email: string } }).user;

    const conflictRes = await callWorker('/api/cloud/projects/prj_tab_collision', {
      method: 'PUT',
      cookie: `inktrope_sid=${bobSid}`,
      headers: {
        'Content-Type': 'application/json',
        'X-Expected-User-Id': aliceUser.id,
      },
      body: JSON.stringify({
        name: 'Alice Çizimi',
        project: { id: 'prj_tab_collision', name: 'Alice Çizimi', frames: [] },
        blobKeys: [],
      }),
    });

    expect(conflictRes.status).toBe(409);
    const raw409Text = await conflictRes.text();
    expect(raw409Text).not.toContain(bobUser.id);
    expect(raw409Text).not.toContain(bobUser.email);
    expect(raw409Text).not.toContain('bob.private');
    expect(raw409Text).not.toContain('Bob Private');

    const bobProjCount = await d1
      .prepare(`SELECT COUNT(*) AS cnt FROM projects WHERE user_id = ?`)
      .bind(bobUser.id)
      .first<{ cnt: number }>();
    expect(Number(bobProjCount?.cnt || 0)).toBe(0);

    const logoutRes = await callWorker('/api/auth/logout', {
      method: 'POST',
      cookie: `inktrope_sid=${bobSid}`,
      headers: { 'X-Expected-User-Id': aliceUser.id },
    });
    expect(logoutRes.status).toBe(200);
    const clearedCookies = parseSetCookies(logoutRes);
    expect(clearedCookies.inktrope_sid).toBe('');
  });
});

// ============================================================================
// ATTACK 4 (`U3-03`) & TOMBSTONES: `/api/cloud/blobs` 10-MIME GATE, `CSP: sandbox`, & `project_tombstones`
// ============================================================================

describe('F2-06 Real SQLite D1 — Attack 4 (U3-03 10-MIME Cloud Blob Gate, CSP Sandbox & Tombstones)', () => {
  async function registerAuthenticatedArtist(): Promise<{ sid: string; uid: string }> {
    const res = await callWorker('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: `vault_${Date.now()}@example.com`,
        password: 'VaultPassword123!',
        name: 'Vault Tester',
      }),
      ip: '203.0.113.199',
    });
    expect(res.status).toBe(201);
    const sid = parseSetCookies(res).inktrope_sid;
    const uid = ((await res.json()) as { user: { id: string } }).user.id;
    return { sid, uid };
  }

  it('rejects real_xss.svg, text/html, and ftypheic with 415 while accepting Adobe XMP JPEG, audio/flac, audio/aac (0xFF 0xF1), and audio/webm;codecs=opus with CSP sandbox headers', async () => {
    const { sid } = await registerAuthenticatedArtist();
    const cookie = `inktrope_sid=${sid}`;

    const svgXss = new TextEncoder().encode(
      '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"/>'
    );
    const htmlXss = new TextEncoder().encode('<!DOCTYPE html><script>alert(1)</script>');
    const heicBytes = new Uint8Array([
      0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63, 0x00, 0x00, 0x00,
      0x00, 0x6d, 0x69, 0x66, 0x31, 0x68, 0x65, 0x69, 0x63,
    ]);

    for (const [key, bytes, declaredMime] of [
      ['blob_xss_svg', svgXss, 'image/png'],
      ['blob_xss_html', htmlXss, 'text/html'],
      ['blob_heic_img', heicBytes, 'image/heic'],
    ] as const) {
      const r = await callWorker(`/api/cloud/blobs/${key}`, {
        method: 'PUT',
        cookie,
        headers: { 'Content-Type': declaredMime },
        body: toBodyArrayBuffer(bytes),
      });
      expect(r.status).toBe(415);
    }

    const xmpJpeg = buildAdobeXmpJpegBytes();
    const flacBytes = new Uint8Array([0x66, 0x4c, 0x61, 0x43, 0x00, 0x00, 0x00, 0x22, 0x10, 0x00]);
    const adtsAacBytes = new Uint8Array([0xff, 0xf1, 0x50, 0x80, 0x02, 0x1f, 0xfc, 0xde, 0x04]);
    const webmOpusBytes = new Uint8Array([
      0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x86, 0x81, 0x01, 0x42, 0x82, 0x84, 0x77, 0x65, 0x62,
      0x6d,
    ]);

    const allowedUploads: Array<{
      key: string;
      bytes: Uint8Array;
      declared: string;
      expectedStoredMime: string;
    }> = [
      {
        key: 'blob_xmp_jpeg',
        bytes: xmpJpeg,
        declared: 'image/jpeg',
        expectedStoredMime: 'image/jpeg',
      },
      {
        key: 'blob_flac_1',
        bytes: flacBytes,
        declared: 'audio/flac',
        expectedStoredMime: 'audio/flac',
      },
      {
        key: 'blob_aac_1',
        bytes: adtsAacBytes,
        declared: 'audio/aac',
        expectedStoredMime: 'audio/aac',
      },
      {
        key: 'blob_webm_opus',
        bytes: webmOpusBytes,
        declared: 'audio/webm;codecs=opus',
        expectedStoredMime: 'audio/webm',
      },
    ];

    for (const item of allowedUploads) {
      const putRes = await callWorker(`/api/cloud/blobs/${item.key}`, {
        method: 'PUT',
        cookie,
        headers: { 'Content-Type': item.declared },
        body: toBodyArrayBuffer(item.bytes),
      });
      expect(putRes.status).toBe(200);

      const getRes = await callWorker(`/api/cloud/blobs/${item.key}`, {
        method: 'GET',
        cookie,
      });
      expect(getRes.status).toBe(200);
      expect(getRes.headers.get('Content-Type')).toBe(item.expectedStoredMime);
      expect(getRes.headers.get('Content-Security-Policy')).toContain('sandbox');
      expect(getRes.headers.get('X-Content-Type-Options')).toBe('nosniff');
      expect(getRes.headers.get('Content-Disposition')).toContain('attachment');

      const downloaded = new Uint8Array(await getRes.arrayBuffer());
      expect(downloaded).toEqual(item.bytes);
    }
  });

  it('records deleted projects in GET /api/cloud/projects tombstones array and clears tombstone when re-PUT', async () => {
    const { sid } = await registerAuthenticatedArtist();
    const cookie = `inktrope_sid=${sid}`;

    const put1 = await callWorker('/api/cloud/projects/prj_tomb_cycle', {
      method: 'PUT',
      cookie,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Silinecek Defter',
        project: { id: 'prj_tomb_cycle', name: 'Silinecek Defter', frames: [] },
        blobKeys: [],
      }),
    });
    expect(put1.status).toBe(200);

    const del1 = await callWorker('/api/cloud/projects/prj_tomb_cycle', {
      method: 'DELETE',
      cookie,
    });
    expect(del1.status).toBe(200);

    const listAfterDel = await callWorker('/api/cloud/projects', {
      method: 'GET',
      cookie,
    });
    expect(listAfterDel.status).toBe(200);
    const delPayload = (await listAfterDel.json()) as {
      projects: Array<{ id: string }>;
      tombstones: Array<{ id: string; deletedAt: string }>;
    };
    expect(delPayload.projects).toEqual([]);
    expect(delPayload.tombstones.some((t) => t.id === 'prj_tomb_cycle')).toBe(true);

    const put2 = await callWorker('/api/cloud/projects/prj_tomb_cycle', {
      method: 'PUT',
      cookie,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Geri Gelen Defter',
        project: { id: 'prj_tomb_cycle', name: 'Geri Gelen Defter', frames: [] },
        blobKeys: [],
      }),
    });
    expect(put2.status).toBe(200);

    const listAfterRePut = await callWorker('/api/cloud/projects', {
      method: 'GET',
      cookie,
    });
    const rePutPayload = (await listAfterRePut.json()) as {
      projects: Array<{ id: string }>;
      tombstones: Array<{ id: string }>;
    };
    expect(rePutPayload.projects.map((p) => p.id)).toEqual(['prj_tomb_cycle']);
    expect(rePutPayload.tombstones.some((t) => t.id === 'prj_tomb_cycle')).toBe(false);
  });
});

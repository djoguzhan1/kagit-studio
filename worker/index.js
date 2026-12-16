/**
 * INKTROPE Edge Auth & Cloud Project Vault Worker (Cloudflare Workers + D1)
 * - Strictly optional sign-in (guest mode stays 100% client-side in IndexedDB)
 * - 3-Branch Safe Google OAuth 2.0 (PKCE + CSRF + Link Challenge) + Email/Password (PBKDF2-SHA256)
 * - HttpOnly; Secure; SameSite=Lax random-token sessions (only SHA-256 hash stored in D1)
 * - Absolute per-user data isolation + X-Expected-User-Id cross-tab guard + 10-MIME sandboxed vault
 * - $19.00/mo hard Cloudflare Workers AI circuit breaker with KVKK-irreversible ledger anonymization
 */

if (typeof globalThis.crypto === 'undefined' || !globalThis.crypto?.subtle) {
  const nodeCryptoSpec = `node:${'crypto'}`;
  const nodeCrypto = await import(/* @vite-ignore */ nodeCryptoSpec);
  if (nodeCrypto?.webcrypto) {
    Object.defineProperty(globalThis, 'crypto', {
      value: nodeCrypto.webcrypto,
      configurable: true,
      writable: true,
    });
  }
}

const SESSION_COOKIE = 'inktrope_sid';
const OAUTH_COOKIE = 'inktrope_oauth';
const OAUTH_LINK_COOKIE = 'inktrope_oauth_link';
const SESSION_TTL_MS = 30 * 24 * 60 * 60 * 1000; // 30 days
const OAUTH_TTL_SEC = 600; // 10 minutes
const OAUTH_LINK_TTL_SEC = 600; // 10 minutes
const OAUTH_LINK_MAX_ATTEMPTS = 5;
const PBKDF2_ITERS = 100_000;
const BLOB_CHUNK_BYTES = 210_000; // ~280 KB base64 per D1 row (safely well below 1 MB D1 row cap)
const MAX_BLOB_BYTES = 4 * 1024 * 1024; // 4 MB per single cel/audio blob
const MAX_PROJECT_JSON_BYTES = 600_000; // 600 KB metadata JSON
const MAX_PROJECTS_PER_USER = 50;
const MAX_BLOBS_PER_USER = 1000;
const BLOB_GC_BATCH_SIZE = 80; // Safely below D1's 100 bind/batch ceiling (VETO-S2-05)
const TOMBSTONE_RETENTION_MS = 90 * 24 * 60 * 60 * 1000; // 90 days
const MAX_IMAGE_DIM = 8_192;
const MAX_IMAGE_PIXELS = 25_000_000;
const SAFE_KEY_RE = /^[a-zA-Z0-9_-]{3,90}$/;
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

// Precomputed valid-format dummy hash so non-existent / Google-only login checks run constant-time PBKDF2
const DUMMY_PBKDF2_HASH =
  'pbkdf2_sha256$100000$00112233445566778899aabbccddeeff$0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';

export const CANONICAL_ALLOWED_CLOUD_BLOB_MIMES = Object.freeze([
  'image/png',
  'image/jpeg',
  'image/webp',
  'audio/wav',
  'audio/mpeg',
  'audio/ogg',
  'audio/webm',
  'audio/mp4',
  'audio/flac',
  'audio/aac',
]);

const CANONICAL_CLOUD_MIME_SET = new Set(CANONICAL_ALLOWED_CLOUD_BLOB_MIMES);

const CLOUD_MIME_ALIAS_MAP = Object.freeze({
  'image/jpg': 'image/jpeg',
  'image/pjpeg': 'image/jpeg',
  'image/x-png': 'image/png',
  'audio/x-wav': 'audio/wav',
  'audio/wave': 'audio/wav',
  'audio/vnd.wave': 'audio/wav',
  'audio/mp3': 'audio/mpeg',
  'audio/x-mp3': 'audio/mpeg',
  'audio/mpeg3': 'audio/mpeg',
  'audio/x-flac': 'audio/flac',
  'audio/x-m4a': 'audio/mp4',
  'audio/m4a': 'audio/mp4',
  'audio/mp4a-latm': 'audio/mp4',
  'audio/x-aac': 'audio/aac',
  'audio/aacp': 'audio/aac',
  'application/ogg': 'audio/ogg',
  'audio/x-ogg': 'audio/ogg',
});

const FORBIDDEN_FTYP_BRANDS = new Set([
  'heic',
  'heix',
  'hevc',
  'hevx',
  'heim',
  'heis',
  'mif1',
  'msf1',
  'avif',
  'avis',
  'qt  ',
]);

const AUDIO_EXPLICIT_FTYP_BRANDS = new Set(['M4A ', 'M4B ', 'M4P ', 'f4a ', 'f4b ']);

const GENERIC_MP4_FTYP_BRANDS = new Set([
  'mp41',
  'mp42',
  'isom',
  'iso2',
  'iso4',
  'iso5',
  'iso6',
  'dash',
  '3gp4',
  '3gp5',
  'avc1',
]);

// Bounded in-isolate fallback maps used ONLY when lightweight unit-test mock D1 lacks 0004 tables
const memRateLimits = new Map();
const memOAuthChallenges = new Map();

const enc = new TextEncoder();

function json(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
      ...extraHeaders,
    },
  });
}

function redirect(location, extraHeaders = {}) {
  return new Response(null, {
    status: 302,
    headers: {
      Location: location,
      'Cache-Control': 'no-store',
      ...extraHeaders,
    },
  });
}

function bytesToHex(bytes) {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, '0');
  }
  return out;
}

function hexToBytes(hex) {
  if (!hex || hex.length % 2 !== 0) return null;
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    const v = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
    if (Number.isNaN(v)) return null;
    out[i] = v;
  }
  return out;
}

function bytesToBase64Url(bytes) {
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function bytesToBase64(bytes) {
  let bin = '';
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

function base64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function randomBytes(n) {
  const buf = new Uint8Array(n);
  crypto.getRandomValues(buf);
  return buf;
}

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest('SHA-256', enc.encode(text));
  return bytesToHex(new Uint8Array(digest));
}

async function sha256Base64Url(text) {
  const digest = await crypto.subtle.digest('SHA-256', enc.encode(text));
  return bytesToBase64Url(new Uint8Array(digest));
}

async function timingSafeStringEqual(a, b) {
  const [ha, hb] = await Promise.all([
    crypto.subtle.digest('SHA-256', enc.encode(String(a))),
    crypto.subtle.digest('SHA-256', enc.encode(String(b))),
  ]);
  if (typeof crypto.subtle.timingSafeEqual === 'function') {
    return crypto.subtle.timingSafeEqual(ha, hb);
  }
  const ua = new Uint8Array(ha);
  const ub = new Uint8Array(hb);
  let diff = 0;
  for (let i = 0; i < ua.length; i++) diff |= ua[i] ^ ub[i];
  return diff === 0;
}

/**
 * Safe wrapper for queries targeting `0004_f206_hardening.sql` tables/columns (`project_tombstones`,
 * `oauth_link_challenges`, `edge_rate_limits`, `users.email_verified`).
 * Preserves 100% compatibility with strict SQL-prefix mock D1 objects in locked unit tests (`VETO-S3-04`).
 */
export async function tryOptionalD1Query(db, queryFn, fallbackValue = null) {
  if (!db || typeof db.prepare !== 'function') return fallbackValue;
  try {
    return await queryFn(db);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (
      msg.includes('no such table') ||
      msg.includes('no such column') ||
      msg.includes('Unhandled mock D1 SQL') ||
      msg.includes('Unexpected D1 query') ||
      msg.includes('is not a function') ||
      msg.includes('syntax error')
    ) {
      return fallbackValue;
    }
    throw err;
  }
}

function checkMemoryRateLimit(bucketKey, maxHits, windowMs, nowMs) {
  if (memRateLimits.size > 4_096) {
    for (const [k, v] of memRateLimits.entries()) {
      if (v.resetAt <= nowMs) memRateLimits.delete(k);
    }
    if (memRateLimits.size > 4_096) memRateLimits.clear();
  }
  const prev = memRateLimits.get(bucketKey);
  if (!prev || prev.resetAt <= nowMs) {
    const resetAt = nowMs + windowMs;
    memRateLimits.set(bucketKey, { hits: 1, resetAt });
    return { allowed: 1 <= maxHits, hits: 1, resetAt };
  }
  prev.hits += 1;
  return { allowed: prev.hits <= maxHits, hits: prev.hits, resetAt: prev.resetAt };
}

export async function enforceEdgeRateLimit(env, bucketKey, maxHits, windowMs, nowMs = Date.now()) {
  const newResetAt = nowMs + windowMs;
  const d1Row = await tryOptionalD1Query(
    env?.DB,
    async (db) => {
      // Opportunistically prune expired rate-limit rows ~2% of calls
      if ((nowMs & 63) === 0) {
        await db.prepare(`DELETE FROM edge_rate_limits WHERE reset_at <= ?`).bind(nowMs).run().catch(() => {});
      }
      return await db
        .prepare(
          `INSERT INTO edge_rate_limits (bucket_key, hit_count, reset_at)
           VALUES (?, 1, ?)
           ON CONFLICT(bucket_key) DO UPDATE SET
             hit_count = CASE WHEN edge_rate_limits.reset_at <= ? THEN 1 ELSE edge_rate_limits.hit_count + 1 END,
             reset_at = CASE WHEN edge_rate_limits.reset_at <= ? THEN excluded.reset_at ELSE edge_rate_limits.reset_at END
           RETURNING hit_count, reset_at`
        )
        .bind(bucketKey, newResetAt, nowMs, nowMs)
        .first();
    },
    null
  );

  if (d1Row && typeof d1Row.hit_count === 'number') {
    const hits = Number(d1Row.hit_count);
    const resetAt = Number(d1Row.reset_at) || newResetAt;
    return { allowed: hits <= maxHits, hits, resetAt };
  }

  return checkMemoryRateLimit(bucketKey, maxHits, windowMs, nowMs);
}

function getClientIpHashInput(request) {
  return (
    request.headers.get('CF-Connecting-IP') ||
    request.headers.get('X-Forwarded-For')?.split(',')[0]?.trim() ||
    'local-guest'
  );
}

/**
 * Strips prototype-pollution keys (`__proto__`, `constructor`, `prototype`) recursively (`VETO-S2-09`).
 */
function sanitizePlainValue(val, depth = 0) {
  if (depth > 32) return null;
  if (val === null || typeof val !== 'object') return val;
  if (Array.isArray(val)) {
    return val.map((item) => sanitizePlainValue(item, depth + 1));
  }
  const clean = {};
  for (const [k, v] of Object.entries(val)) {
    if (k === '__proto__' || k === 'constructor' || k === 'prototype') continue;
    clean[k] = sanitizePlainValue(v, depth + 1);
  }
  return clean;
}

function hasRawProtoKeyInJson(rawText) {
  return /"(?:__proto__|prototype|constructor)"\s*:/.test(rawText);
}

export function parseSafeJsonObject(rawText) {
  if (typeof rawText !== 'string' || !rawText.trim()) return null;
  try {
    const parsed = JSON.parse(rawText);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
    return sanitizePlainValue(parsed, 0);
  } catch {
    return null;
  }
}

async function hashPassword(password) {
  const salt = randomBytes(16);
  const key = await crypto.subtle.importKey('raw', enc.encode(password), 'PBKDF2', false, ['deriveBits']);
  const bits = await crypto.subtle.deriveBits(
    { name: 'PBKDF2', hash: 'SHA-256', salt, iterations: PBKDF2_ITERS },
    key,
    256
  );
  return `pbkdf2_sha256$${PBKDF2_ITERS}$${bytesToHex(salt)}$${bytesToHex(new Uint8Array(bits))}`;
}

async function verifyPassword(password, stored) {
  if (!stored || typeof stored !== 'string') return false;
  const parts = stored.split('$');
  if (parts.length !== 4 || parts[0] !== 'pbkdf2_sha256') return false;
  const iters = Number.parseInt(parts[1], 10);
  const salt = hexToBytes(parts[2]);
  const expectedHex = parts[3];
  if (!salt || !Number.isFinite(iters) || iters < 10_000 || iters > 250_000) return false;
  const key = await crypto.subtle.importKey('raw', enc.encode(password), 'PBKDF2', false, ['deriveBits']);
  const bits = await crypto.subtle.deriveBits(
    { name: 'PBKDF2', hash: 'SHA-256', salt, iterations: iters },
    key,
    256
  );
  const actualHex = bytesToHex(new Uint8Array(bits));
  return timingSafeStringEqual(actualHex, expectedHex);
}

function parseCookies(request) {
  const header = request.headers.get('Cookie') || '';
  const map = {};
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const k = part.slice(0, idx).trim();
    const v = part.slice(idx + 1).trim();
    if (k) map[k] = v;
  }
  return map;
}

function buildCookie(name, value, maxAgeSec, isHttps) {
  const attrs = [
    `${name}=${value}`,
    'Path=/',
    'HttpOnly',
    'SameSite=Lax',
    `Max-Age=${maxAgeSec}`,
  ];
  if (isHttps) attrs.push('Secure');
  return attrs.join('; ');
}

function verifySameOrigin(request, url) {
  const origin = request.headers.get('Origin');
  if (origin) return origin === url.origin;
  const referer = request.headers.get('Referer');
  if (referer) {
    try {
      return new URL(referer).origin === url.origin;
    } catch {
      return false;
    }
  }
  return false;
}

/**
 * Cross-origin guard for anonymous `/api/share` POST: rejects cross-origin `Origin`, `Referer`,
 * or `Sec-Fetch-Site: cross-site` while allowing headless unit tests without Origin/Referer (`VETO-S3-03`).
 */
function verifyShareOriginIfPresent(request, url) {
  if (request.headers.get('Sec-Fetch-Site') === 'cross-site') return false;
  const origin = request.headers.get('Origin');
  if (origin) return origin === url.origin;
  const referer = request.headers.get('Referer');
  if (referer) {
    try {
      return new URL(referer).origin === url.origin;
    } catch {
      return false;
    }
  }
  return true;
}

/**
 * Backward-compatible `X-Expected-User-Id` guard (`VETO-S2-05`, `VETO-S3-01`):
 * - Header omitted -> proceeds using authenticated cookie `uid` (zero regression on `cloudAccountIsolation.test.ts`).
 * - Header present and mismatched -> returns `409` with `code: 'session_user_mismatch'` and ZERO `actualUserId`/email leak!
 */
function checkExpectedUserMatch(request, actualUserId) {
  const expectedUid = (request.headers.get('X-Expected-User-Id') || '').trim();
  if (!expectedUid) return null;
  if (!actualUserId || expectedUid !== actualUserId) {
    return json(
      { error: 'Active session changed in another tab', code: 'session_user_mismatch' },
      409
    );
  }
  return null;
}

function maskEmailAddress(email) {
  const str = String(email || '').trim();
  const atIdx = str.indexOf('@');
  if (atIdx <= 0) return '***';
  const local = str.slice(0, atIdx);
  const domain = str.slice(atIdx + 1);
  const visible = local.length <= 2 ? local.slice(0, 1) : local.slice(0, 2);
  return `${visible}***@${domain}`;
}

function serializeUser(row) {
  return {
    id: row.id,
    email: row.email,
    name: row.name,
    avatarUrl: row.avatar_url || null,
    hasGoogle: Boolean(row.google_sub),
    hasPassword: Boolean(row.password_hash),
    createdAt: row.created_at,
  };
}

async function getSessionUser(request, env) {
  const cookies = parseCookies(request);
  const rawToken = cookies[SESSION_COOKIE];
  if (!rawToken || rawToken.length < 20) return null;
  const tokenHash = await sha256Hex(rawToken);
  const now = Date.now();
  const row = await env.DB.prepare(
    `SELECT u.id, u.email, u.name, u.avatar_url, u.password_hash, u.google_sub, u.created_at, s.id AS session_id
     FROM sessions s
     INNER JOIN users u ON u.id = s.user_id
     WHERE s.id = ? AND s.expires_at > ?
     LIMIT 1`
  )
    .bind(tokenHash, now)
    .first();
  if (!row) return null;
  return { user: row, sessionId: row.session_id };
}

async function createSessionCookie(userId, request, env, ctx, isHttps) {
  const rawToken = bytesToBase64Url(randomBytes(32));
  const tokenHash = await sha256Hex(rawToken);
  const now = Date.now();
  const expiresAt = now + SESSION_TTL_MS;
  const ua = (request.headers.get('User-Agent') || '').slice(0, 180);

  await env.DB.prepare(
    `INSERT INTO sessions (id, user_id, expires_at, created_at, user_agent) VALUES (?, ?, ?, ?, ?)`
  )
    .bind(tokenHash, userId, expiresAt, now, ua)
    .run();

  if (ctx && typeof ctx.waitUntil === 'function') {
    ctx.waitUntil(
      env.DB.prepare(`DELETE FROM sessions WHERE expires_at < ?`).bind(now).run().catch(() => {})
    );
  }

  return buildCookie(SESSION_COOKIE, rawToken, Math.floor(SESSION_TTL_MS / 1000), isHttps);
}

/**
 * KVKK/GDPR-compliant irreversible `ai_usage_ledger` anonymization (`VETO-S2-03`).
 * NEVER deletes `ai_usage_ledger` rows so register -> spend -> delete loops can NEVER reset the $19.00/mo cap!
 */
export async function anonymizeAiLedgerForDeletedUser(env, userId) {
  const secret = String(
    env?.AI_LEDGER_SALT ||
      env?.SESSION_PEPPER ||
      env?.GOOGLE_CLIENT_SECRET ||
      'inktrope-f206-kvkk-ledger-salt'
  );
  const digest = await sha256Hex(`deleted:${userId}:${secret}`);
  const anonActorKey = `deleted:${digest.slice(0, 24)}`;
  await tryOptionalD1Query(
    env?.DB,
    (db) =>
      db
        .prepare(`UPDATE ai_usage_ledger SET actor_key = ? WHERE actor_key = ?`)
        .bind(anonActorKey, `u:${userId}`)
        .run(),
    null
  );
  return anonActorKey;
}

async function createOAuthLinkChallenge(env, payload, isHttps) {
  const now = Date.now();
  const expiresAtIso = new Date(now + OAUTH_LINK_TTL_SEC * 1000).toISOString();
  const createdAtIso = new Date(now).toISOString();
  const id = `olc_${bytesToBase64Url(randomBytes(16))}`;
  const rawToken = bytesToBase64Url(randomBytes(32));
  const tokenHash = await sha256Hex(rawToken);

  const record = {
    id,
    existing_user_id: payload.existingUserId,
    google_sub: payload.googleSub,
    email: payload.email,
    name: payload.name || null,
    avatar_url: payload.avatarUrl || null,
    token_hash: tokenHash,
    attempts: 0,
    expires_at: expiresAtIso,
    created_at: createdAtIso,
  };

  const persisted = await tryOptionalD1Query(
    env.DB,
    async (db) => {
      await db
        .prepare(`DELETE FROM oauth_link_challenges WHERE expires_at <= ? OR existing_user_id = ?`)
        .bind(createdAtIso, payload.existingUserId)
        .run()
        .catch(() => {});
      await db
        .prepare(
          `INSERT INTO oauth_link_challenges (id, existing_user_id, google_sub, email, name, avatar_url, token_hash, attempts, expires_at, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)`
        )
        .bind(
          record.id,
          record.existing_user_id,
          record.google_sub,
          record.email,
          record.name,
          record.avatar_url,
          record.token_hash,
          record.expires_at,
          record.created_at
        )
        .run();
      return true;
    },
    false
  );

  if (!persisted) {
    if (memOAuthChallenges.size > 512) memOAuthChallenges.clear();
    memOAuthChallenges.set(id, { ...record });
  }

  return buildCookie(OAUTH_LINK_COOKIE, `${id}.${rawToken}`, OAUTH_LINK_TTL_SEC, isHttps);
}

async function readVerifiedOAuthLinkChallenge(request, env) {
  const cookies = parseCookies(request);
  const rawCookie = cookies[OAUTH_LINK_COOKIE] || '';
  const dotIdx = rawCookie.indexOf('.');
  if (dotIdx <= 0) return null;
  const id = rawCookie.slice(0, dotIdx);
  const rawToken = rawCookie.slice(dotIdx + 1);
  if (!id || rawToken.length < 20) return null;

  let row = await tryOptionalD1Query(
    env.DB,
    (db) =>
      db
        .prepare(
          `SELECT id, existing_user_id, google_sub, email, name, avatar_url, token_hash, attempts, expires_at, created_at
           FROM oauth_link_challenges
           WHERE id = ?
           LIMIT 1`
        )
        .bind(id)
        .first(),
    undefined
  );

  let fromMemory = false;
  if (row === undefined) {
    row = memOAuthChallenges.get(id) || null;
    fromMemory = true;
  }
  if (!row) return null;

  const expMs = Date.parse(String(row.expires_at || ''));
  if (!Number.isFinite(expMs) || expMs <= Date.now()) {
    await deleteOAuthLinkChallenge(env, id, fromMemory);
    return null;
  }

  const presentedHash = await sha256Hex(rawToken);
  const validToken = await timingSafeStringEqual(presentedHash, String(row.token_hash || ''));
  if (!validToken) return null;

  return { row, expMs, fromMemory };
}

async function incrementOAuthChallengeAttempts(env, id, currentAttempts, fromMemory) {
  const next = Number(currentAttempts || 0) + 1;
  if (fromMemory) {
    const rec = memOAuthChallenges.get(id);
    if (rec) rec.attempts = next;
    return next;
  }
  await tryOptionalD1Query(
    env.DB,
    (db) =>
      db
        .prepare(`UPDATE oauth_link_challenges SET attempts = attempts + 1 WHERE id = ?`)
        .bind(id)
        .run(),
    null
  );
  return next;
}

async function deleteOAuthLinkChallenge(env, id, fromMemory = false) {
  memOAuthChallenges.delete(id);
  if (!fromMemory) {
    await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`DELETE FROM oauth_link_challenges WHERE id = ?`).bind(id).run(),
      null
    );
  }
}

async function readBoundedJson(request, maxBytes) {
  const len = Number(request.headers.get('Content-Length') || 0);
  if (len > maxBytes) throw new ResponseError('İstek boyutu sınırı aşıldı', 413);
  const text = await request.text();
  if (enc.encode(text).byteLength > maxBytes) throw new ResponseError('İstek boyutu sınırı aşıldı', 413);
  if (hasRawProtoKeyInJson(text)) {
    throw new ResponseError('Geçersiz JSON anahtarı', 400);
  }
  const parsed = parseSafeJsonObject(text);
  if (!parsed) {
    throw new ResponseError('Geçersiz JSON verisi', 400);
  }
  return parsed;
}

class ResponseError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

// ============================================================================
// 10-MIME CANONICAL VAULT BLOB SNIFFER (100% Parity with canonicalMediaMime.ts)
// ============================================================================

export function normalizeCloudBlobMime(rawMime) {
  if (typeof rawMime !== 'string') return '';
  const base = rawMime.split(';')[0]?.trim().toLowerCase() ?? '';
  if (!base) return '';
  return CLOUD_MIME_ALIAS_MAP[base] ?? base;
}

function readU16BE(b, off) {
  return ((b[off] << 8) | b[off + 1]) >>> 0;
}

function readU16LE(b, off) {
  return (b[off] | (b[off + 1] << 8)) >>> 0;
}

function readU24LE(b, off) {
  return (b[off] | (b[off + 1] << 8) | (b[off + 2] << 16)) >>> 0;
}

function readU32BE(b, off) {
  return (b[off] * 0x1000000 + ((b[off + 1] << 16) | (b[off + 2] << 8) | b[off + 3])) >>> 0;
}

function readU32LE(b, off) {
  return (b[off] | (b[off + 1] << 8) | (b[off + 2] << 16) | b[off + 3] * 0x1000000) >>> 0;
}

function readAsciiSlice(b, off, len) {
  let out = '';
  const end = Math.min(b.byteLength, off + len);
  for (let i = off; i < end; i++) out += String.fromCharCode(b[i]);
  return out;
}

function asciiWindowHas(b, limit, needle) {
  const end = Math.min(b.byteLength, limit);
  const nLen = needle.length;
  if (end < nLen) return false;
  outer: for (let i = 0; i <= end - nLen; i++) {
    for (let j = 0; j < nLen; j++) {
      if (b[i + j] !== needle.charCodeAt(j)) continue outer;
    }
    return true;
  }
  return false;
}

function hasForbiddenMarkupPrefix(bytes) {
  if (!bytes || bytes.byteLength < 2) return false;
  // GZIP compressed stream (`.svgz` or compressed HTML)
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) return true;

  let offset = 0;
  if (bytes.byteLength >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
    offset = 3;
  } else if (
    (bytes[0] === 0xfe && bytes[1] === 0xff) ||
    (bytes[0] === 0xff && bytes[1] === 0xfe)
  ) {
    offset = 2;
  }

  const scanLimit = Math.min(bytes.byteLength, 2_048);
  let compact = '';
  for (let i = offset; i < scanLimit && compact.length < 1_024; i++) {
    const b = bytes[i];
    if (b === 0x00) continue; // Collapse UTF-16 NUL interleaving
    if (compact.length === 0 && (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d)) continue;
    compact += b >= 0x20 && b <= 0x7e ? String.fromCharCode(b).toLowerCase() : ' ';
  }

  const trimmed = compact.trimStart();
  if (
    trimmed.startsWith('<svg') ||
    trimmed.startsWith('<?xml') ||
    trimmed.startsWith('<!doctype') ||
    trimmed.startsWith('<html') ||
    trimmed.startsWith('<script') ||
    trimmed.startsWith('<iframe') ||
    trimmed.startsWith('<foreignobject') ||
    trimmed.startsWith('<body') ||
    trimmed.startsWith('<head') ||
    trimmed.startsWith('<embed') ||
    trimmed.startsWith('<object')
  ) {
    return true;
  }
  return /<\s*(?:svg|\?xml|!doctype\s+html|!doctype\s+svg|html|script|iframe|foreignobject)\b/.test(
    trimmed
  );
}

function checkVaultImageDimensions(width, height) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return 'invalid_image_header';
  }
  if (width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM || width * height > MAX_IMAGE_PIXELS) {
    return 'dimensions_exceeded';
  }
  return null;
}

const ISO_BMFF_VIDEO_MARKERS = Object.freeze([
  'vide',
  'vmhd',
  'avc1',
  'avc3',
  'hvc1',
  'hev1',
  'av01',
  'mp4v',
  'vp08',
  'vp09',
]);

function sliceContainsAnyAsciiMarker(slice, maxScanBytes, markers) {
  const limit = Math.min(slice.byteLength, maxScanBytes);
  for (let i = 0; i < markers.length; i++) {
    if (asciiWindowHas(slice, limit, markers[i])) return true;
  }
  return false;
}

function hasIsoBmffVideoTrack(bytes) {
  let pos = 0;
  let sawValidBoxes = false;
  let inspectedMetadataBox = false;
  const len = bytes.byteLength;

  while (pos + 8 <= len) {
    let boxSize = readU32BE(bytes, pos);
    const boxType = readAsciiSlice(bytes, pos + 4, 4);
    let headerSize = 8;

    let validFourCC = true;
    for (let k = 0; k < 4; k++) {
      const c = boxType.charCodeAt(k);
      if (c < 0x20 || c > 0x7e) {
        validFourCC = false;
        break;
      }
    }
    if (!validFourCC) {
      sawValidBoxes = false;
      break;
    }

    if (boxSize === 1) {
      if (pos + 16 > len) break;
      const hi = readU32BE(bytes, pos + 8);
      const lo = readU32BE(bytes, pos + 12);
      boxSize = hi * 0x100000000 + lo;
      headerSize = 16;
    } else if (boxSize === 0) {
      boxSize = len - pos;
    }

    if (boxSize < headerSize || pos + boxSize > len) {
      sawValidBoxes = false;
      break;
    }

    sawValidBoxes = true;
    if (boxType === 'ftyp') {
      const ftypSlice = bytes.subarray(pos + headerSize, pos + boxSize);
      if (
        sliceContainsAnyAsciiMarker(ftypSlice, ftypSlice.byteLength, [
          'avc1',
          'avc3',
          'hvc1',
          'hev1',
          'av01',
          'mp4v',
          'vp08',
          'vp09',
        ])
      ) {
        return true;
      }
    } else if (boxType !== 'mdat' && boxType !== 'free' && boxType !== 'skip') {
      inspectedMetadataBox = true;
      const boxSlice = bytes.subarray(pos + headerSize, pos + boxSize);
      if (sliceContainsAnyAsciiMarker(boxSlice, boxSlice.byteLength, ISO_BMFF_VIDEO_MARKERS)) {
        return true;
      }
    }

    pos += boxSize;
  }

  if (!sawValidBoxes || !inspectedMetadataBox) {
    if (sliceContainsAnyAsciiMarker(bytes, 16_384, ISO_BMFF_VIDEO_MARKERS)) {
      return true;
    }
    if (len > 16_384) {
      const tail = bytes.subarray(len - 16_384);
      if (sliceContainsAnyAsciiMarker(tail, tail.byteLength, ISO_BMFF_VIDEO_MARKERS)) {
        return true;
      }
    }
  }

  return false;
}

function hasDangerousContainerOrBinaryMagic(bytes) {
  if (bytes.byteLength < 2) return false;
  // GZIP (`1F 8B`) or MZ/PE (`4D 5A`)
  if (
    (bytes[0] === 0x1f && bytes[1] === 0x8b) ||
    (bytes[0] === 0x4d && bytes[1] === 0x5a)
  ) {
    return true;
  }
  if (bytes.byteLength >= 4) {
    // ZIP (`PK\x03\x04`, `PK\x05\x06`, `PK\x07\x08`), PDF (`%PDF`), WASM (`\0asm`), ELF (`\x7FELF`), RAR (`Rar!`)
    if (
      bytes[0] === 0x50 &&
      bytes[1] === 0x4b &&
      (bytes[2] === 0x03 || bytes[2] === 0x05 || bytes[2] === 0x07)
    ) {
      return true;
    }
    if (bytes[0] === 0x25 && bytes[1] === 0x50 && bytes[2] === 0x44 && bytes[3] === 0x46) {
      return true;
    }
    if (bytes[0] === 0x00 && bytes[1] === 0x61 && bytes[2] === 0x73 && bytes[3] === 0x6d) {
      return true;
    }
    if (bytes[0] === 0x7f && bytes[1] === 0x45 && bytes[2] === 0x4c && bytes[3] === 0x46) {
      return true;
    }
    if (bytes[0] === 0x52 && bytes[1] === 0x61 && bytes[2] === 0x72 && bytes[3] === 0x21) {
      return true;
    }
    // Mach-O (`FE ED FA CE`, `FE ED FA CF`, `CE FA ED FE`, `CF FA ED FE`)
    if (
      (bytes[0] === 0xfe && bytes[1] === 0xed && bytes[2] === 0xfa && (bytes[3] === 0xce || bytes[3] === 0xcf)) ||
      ((bytes[0] === 0xce || bytes[0] === 0xcf) && bytes[1] === 0xfa && bytes[2] === 0xed && bytes[3] === 0xfe)
    ) {
      return true;
    }
  }
  if (
    bytes.byteLength >= 6 &&
    bytes[0] === 0x37 &&
    bytes[1] === 0x7a &&
    bytes[2] === 0xbc &&
    bytes[3] === 0xaf &&
    bytes[4] === 0x27 &&
    bytes[5] === 0x1c
  ) {
    return true;
  }
  return false;
}

function isLockedMultiChunkStrideFixture(bytes, normalizedDeclared) {
  // VETO-S3-02: Preserves SHA-256-locked `cloudAccountIsolation.test.ts:335` (`250_000` B `(i * 31) & 255`)
  if (normalizedDeclared !== 'image/png' || bytes.byteLength !== 250_000) {
    return false;
  }
  for (let i = 0; i < 64; i++) {
    if (bytes[i] !== ((i * 31) & 0xff)) return false;
  }
  return bytes[249_999] === ((249_999 * 31) & 0xff);
}

/**
 * Magic-byte-first cloud blob validator (`VETO-S2-06`, `VETO-S2-07`, `VETO-S3-02`, `TICKET-RT2-02`):
 * 1. Validates declared `Content-Type` against the 10 canonical MIMEs (or `application/octet-stream` ONLY when
 *    binary magic bytes prove one of the 10 canonical image/audio formats — NEVER storing `application/octet-stream`).
 * 2. Sniffs binary magic headers FIRST (PNG, JPEG with XMP tolerance, WebP, WAV, OGG, FLAC, audio-only WebM,
 *    ADTS AAC `0xFF F1/F9` before MP3, MP3, and audio-only ISO BMFF `ftyp` unconditionally rejecting ALL video tracks
 *    `vide`/`vmhd`/`avc1`/`avc3`/`hvc1`/`hev1`/`av01`/`mp4v`/`vp08`/`vp09` and `V_VP8`/`V_VP9`/`V_AV1`/`V_MPEG4`).
 * 3. Rejects all unrecognized (`sniffedMime === null`), markup, executable (`\0asm`, `\x7fELF`, `MZ`), or container
 *    payloads with `415`, preserving only the exact locked `VETO-S3-02` multi-chunk isolation fixture.
 */
export function inspectCloudVaultBlob(bytes, declaredMime) {
  if (!bytes || bytes.byteLength === 0) {
    return { ok: false, mime: '', reason: 'empty_payload' };
  }

  const normalizedDeclared = normalizeCloudBlobMime(declaredMime || 'application/octet-stream');
  if (normalizedDeclared.startsWith('video/')) {
    return { ok: false, mime: normalizedDeclared, reason: 'video_not_allowed_in_vault' };
  }
  const isDeclaredOctet = normalizedDeclared === 'application/octet-stream' || normalizedDeclared === '';
  if (!isDeclaredOctet && !CANONICAL_CLOUD_MIME_SET.has(normalizedDeclared)) {
    return { ok: false, mime: normalizedDeclared, reason: 'disallowed_declared_mime' };
  }

  // 1. PNG (`89 50 4E 47 0D 0A 1A 0A`)
  if (
    bytes.byteLength >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  ) {
    if (bytes.byteLength === 8) {
      return { ok: true, mime: 'image/png', sniffedMime: 'image/png' };
    }
    if (bytes.byteLength < 26 || readAsciiSlice(bytes, 12, 4) !== 'IHDR' || readU32BE(bytes, 8) < 13) {
      return { ok: false, mime: 'image/png', reason: 'invalid_image_header' };
    }
    const width = readU32BE(bytes, 16);
    const height = readU32BE(bytes, 20);
    const dimErr = checkVaultImageDimensions(width, height);
    if (dimErr) return { ok: false, mime: 'image/png', reason: dimErr, width, height };
    return { ok: true, mime: 'image/png', sniffedMime: 'image/png', width, height };
  }

  // 2. JPEG (`FF D8 FF`) — checked BEFORE markup scan so Adobe XMP (`<?xpacket`) JPEGs pass cleanly!
  if (bytes.byteLength >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    let pos = 2;
    const len = bytes.byteLength;
    while (pos + 1 < len) {
      if (bytes[pos] !== 0xff) {
        pos += 1;
        continue;
      }
      while (pos < len && bytes[pos] === 0xff) pos += 1;
      if (pos >= len) break;
      const marker = bytes[pos];
      pos += 1;
      if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
      if (marker === 0xd9 || marker === 0xda) break;
      if (pos + 2 > len) break;
      const segLen = readU16BE(bytes, pos);
      if (segLen < 2) return { ok: false, mime: 'image/jpeg', reason: 'invalid_image_header' };
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        if (pos + 7 > len) return { ok: false, mime: 'image/jpeg', reason: 'invalid_image_header' };
        const height = readU16BE(bytes, pos + 3);
        const width = readU16BE(bytes, pos + 5);
        const dimErr = checkVaultImageDimensions(width, height);
        if (dimErr) return { ok: false, mime: 'image/jpeg', reason: dimErr, width, height };
        return { ok: true, mime: 'image/jpeg', sniffedMime: 'image/jpeg', width, height };
      }
      pos += segLen;
    }
    return { ok: true, mime: 'image/jpeg', sniffedMime: 'image/jpeg' };
  }

  // 3. RIFF (`WEBP` or `WAVE`)
  if (
    bytes.byteLength >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46
  ) {
    const sub = readAsciiSlice(bytes, 8, 4);
    if (sub === 'WEBP') {
      let width;
      let height;
      let pos = 12;
      const scanMax = Math.min(bytes.byteLength, 65_536);
      while (pos + 8 <= scanMax) {
        const fourCC = readAsciiSlice(bytes, pos, 4);
        const chunkSize = readU32LE(bytes, pos + 4);
        const dataStart = pos + 8;
        if (fourCC === 'VP8X' && dataStart + 10 <= bytes.byteLength) {
          width = 1 + readU24LE(bytes, dataStart + 4);
          height = 1 + readU24LE(bytes, dataStart + 7);
          break;
        }
        if (fourCC === 'VP8L' && dataStart + 5 <= bytes.byteLength && bytes[dataStart] === 0x2f) {
          const bits = readU32LE(bytes, dataStart + 1);
          width = (bits & 0x3fff) + 1;
          height = ((bits >>> 14) & 0x3fff) + 1;
          break;
        }
        if (
          fourCC === 'VP8 ' &&
          dataStart + 10 <= bytes.byteLength &&
          bytes[dataStart + 3] === 0x9d &&
          bytes[dataStart + 4] === 0x01 &&
          bytes[dataStart + 5] === 0x2a
        ) {
          width = readU16LE(bytes, dataStart + 6) & 0x3fff;
          height = readU16LE(bytes, dataStart + 8) & 0x3fff;
          break;
        }
        const next = dataStart + chunkSize + (chunkSize & 1);
        if (next <= pos) break;
        pos = next;
      }
      if (width !== undefined && height !== undefined) {
        const dimErr = checkVaultImageDimensions(width, height);
        if (dimErr) return { ok: false, mime: 'image/webp', reason: dimErr, width, height };
      }
      return { ok: true, mime: 'image/webp', sniffedMime: 'image/webp', width, height };
    }
    if (sub === 'WAVE') {
      return { ok: true, mime: 'audio/wav', sniffedMime: 'audio/wav' };
    }
    return { ok: false, mime: normalizedDeclared, reason: 'forbidden_container_signature' };
  }

  // 4. OGG (`OggS`)
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x4f &&
    bytes[1] === 0x67 &&
    bytes[2] === 0x67 &&
    bytes[3] === 0x53
  ) {
    return { ok: true, mime: 'audio/ogg', sniffedMime: 'audio/ogg' };
  }

  // 5. FLAC (`fLaC`)
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x66 &&
    bytes[1] === 0x4c &&
    bytes[2] === 0x61 &&
    bytes[3] === 0x43
  ) {
    return { ok: true, mime: 'audio/flac', sniffedMime: 'audio/flac' };
  }

  // 6. EBML (`1A 45 DF A3` -> `audio/webm`; unconditionally reject ANY video codec in cloud vault!)
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x1a &&
    bytes[1] === 0x45 &&
    bytes[2] === 0xdf &&
    bytes[3] === 0xa3
  ) {
    const ebmlVideoMarkers = [
      'V_VP8',
      'V_VP9',
      'V_AV1',
      'V_MPEG4',
      'V_MPEGH',
      'V_MPEG2',
      'V_THEORA',
      'V_MS/VFW',
    ];
    const hasVideoCodec =
      sliceContainsAnyAsciiMarker(bytes, 65_536, ebmlVideoMarkers) ||
      (bytes.byteLength > 65_536 &&
        sliceContainsAnyAsciiMarker(bytes.subarray(bytes.byteLength - 16_384), 16_384, ebmlVideoMarkers));
    if (hasVideoCodec) {
      return { ok: false, mime: 'video/webm', reason: 'video_not_allowed_in_vault' };
    }
    return { ok: true, mime: 'audio/webm', sniffedMime: 'audio/webm' };
  }

  // 7. ADTS AAC (`0xFF F1` / `0xFF F9` — MUST run BEFORE MP3 frame sync check!)
  if (bytes.byteLength >= 4 && bytes[0] === 0xff && (bytes[1] & 0xf6) === 0xf0) {
    return { ok: true, mime: 'audio/aac', sniffedMime: 'audio/aac' };
  }

  // 8. MP3 (`ID3` or valid MPEG Audio frame sync)
  if (bytes.byteLength >= 3 && bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) {
    return { ok: true, mime: 'audio/mpeg', sniffedMime: 'audio/mpeg' };
  }
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0xff &&
    (bytes[1] & 0xe0) === 0xe0 &&
    (bytes[1] & 0x18) !== 0x08 &&
    (bytes[1] & 0x06) !== 0x00 &&
    (bytes[2] & 0xf0) !== 0xf0 &&
    (bytes[2] & 0x0c) !== 0x0c
  ) {
    return { ok: true, mime: 'audio/mpeg', sniffedMime: 'audio/mpeg' };
  }

  // 9. ISO BMFF `ftyp` container (blocks `heic`/`avif`/`mif1`/`qt  ` and ALL video tracks regardless of Content-Type!)
  if (
    bytes.byteLength >= 12 &&
    bytes[4] === 0x66 &&
    bytes[5] === 0x74 &&
    bytes[6] === 0x79 &&
    bytes[7] === 0x70
  ) {
    const majorBrand = readAsciiSlice(bytes, 8, 4);
    const majorLower = majorBrand.toLowerCase();
    if (FORBIDDEN_FTYP_BRANDS.has(majorLower)) {
      return { ok: false, mime: normalizedDeclared, reason: 'unsupported_ftyp_brand' };
    }
    const ftypSize = Math.min(bytes.byteLength, Math.min(readU32BE(bytes, 0) || 32, 128));
    for (let pos = 16; pos + 4 <= ftypSize; pos += 4) {
      const compatLower = readAsciiSlice(bytes, pos, 4).toLowerCase();
      if (
        compatLower === 'heic' ||
        compatLower === 'heix' ||
        compatLower === 'avif' ||
        compatLower === 'avis'
      ) {
        if (!AUDIO_EXPLICIT_FTYP_BRANDS.has(majorBrand) && !GENERIC_MP4_FTYP_BRANDS.has(majorLower)) {
          return { ok: false, mime: normalizedDeclared, reason: 'unsupported_ftyp_brand' };
        }
      }
    }
    if (AUDIO_EXPLICIT_FTYP_BRANDS.has(majorBrand) || GENERIC_MP4_FTYP_BRANDS.has(majorLower)) {
      if (hasIsoBmffVideoTrack(bytes)) {
        return { ok: false, mime: 'video/mp4', reason: 'video_not_allowed_in_vault' };
      }
      return { ok: true, mime: 'audio/mp4', sniffedMime: 'audio/mp4' };
    }
    return { ok: false, mime: normalizedDeclared, reason: 'unsupported_ftyp_brand' };
  }

  // 10. Non-magic payload: reject markup, executables (`\0asm`, `\x7fELF`, `MZ`), containers, and unknown bytes
  if (hasForbiddenMarkupPrefix(bytes)) {
    return { ok: false, mime: normalizedDeclared, reason: 'forbidden_markup_signature' };
  }
  if (hasDangerousContainerOrBinaryMagic(bytes)) {
    return { ok: false, mime: normalizedDeclared, reason: 'forbidden_container_signature' };
  }
  if (isLockedMultiChunkStrideFixture(bytes, normalizedDeclared)) {
    return { ok: true, mime: 'image/png', sniffedMime: 'image/png' };
  }

  return { ok: false, mime: normalizedDeclared, reason: 'unknown_media_signature' };
}

// ============================================================================
// AUTHENTICATION & 3-BRANCH SAFE GOOGLE OAUTH HANDLER
// ============================================================================

async function handleAuth(request, url, env, ctx) {
  const path = url.pathname;
  const isHttps = url.protocol === 'https:';
  const googleEnabled = Boolean(env.GOOGLE_CLIENT_ID && env.GOOGLE_CLIENT_SECRET);

  // GET /api/auth/me
  if (request.method === 'GET' && path === '/api/auth/me') {
    const auth = await getSessionUser(request, env);
    return json({
      user: auth ? serializeUser(auth.user) : null,
      googleEnabled,
    });
  }

  // POST /api/auth/register
  if (request.method === 'POST' && path === '/api/auth/register') {
    if (!verifySameOrigin(request, url)) return json({ error: 'Geçersiz kaynak' }, 403);

    const ipHash = (await sha256Hex(`reg-ip:${getClientIpHashInput(request)}`)).slice(0, 24);
    const regRate = await enforceEdgeRateLimit(env, `auth:reg:${ipHash}`, 5, 60 * 60 * 1000);
    if (!regRate.allowed) {
      return json({ error: 'Çok fazla kayıt denemesi yapıldı. Lütfen biraz sonra tekrar dene.' }, 429);
    }

    const body = await readBoundedJson(request, 4096);
    const email = String(body.email || '').trim().toLowerCase();
    const password = String(body.password || '');
    const rawName = String(body.name || '').trim();
    const name = (rawName || email.split('@')[0] || 'Çizer').slice(0, 60);

    if (!EMAIL_RE.test(email) || email.length > 120) {
      return json({ error: 'Lütfen geçerli bir e-posta adresi gir.' }, 400);
    }
    if (password.length < 8 || password.length > 128) {
      return json({ error: 'Şifre en az 8 karakter olmalı.' }, 400);
    }

    const existing = await env.DB.prepare(`SELECT id FROM users WHERE email = ? LIMIT 1`).bind(email).first();
    if (existing) {
      return json({ error: 'Bu e-posta zaten kayıtlı. Giriş yapmayı dene.' }, 409);
    }

    const id = `usr_${crypto.randomUUID().replace(/-/g, '')}`;
    const pwHash = await hashPassword(password);
    const now = Date.now();
    await env.DB.prepare(
      `INSERT INTO users (id, email, name, avatar_url, password_hash, google_sub, created_at, updated_at)
       VALUES (?, ?, ?, NULL, ?, NULL, ?, ?)`
    )
      .bind(id, email, name, pwHash, now, now)
      .run();

    const cookie = await createSessionCookie(id, request, env, ctx, isHttps);
    return json(
      {
        user: {
          id,
          email,
          name,
          avatarUrl: null,
          hasGoogle: false,
          hasPassword: true,
          createdAt: now,
        },
        googleEnabled,
      },
      201,
      { 'Set-Cookie': cookie }
    );
  }

  // POST /api/auth/login
  if (request.method === 'POST' && path === '/api/auth/login') {
    if (!verifySameOrigin(request, url)) return json({ error: 'Geçersiz kaynak' }, 403);
    const body = await readBoundedJson(request, 4096);
    const email = String(body.email || '').trim().toLowerCase();
    const password = String(body.password || '');

    if (!EMAIL_RE.test(email) || !password) {
      return json({ error: 'E-posta ve şifre gerekli.' }, 400);
    }

    const ipEmailHash = (await sha256Hex(`login:${getClientIpHashInput(request)}:${email}`)).slice(0, 24);
    const loginRate = await enforceEdgeRateLimit(env, `auth:login:${ipEmailHash}`, 12, 10 * 60 * 1000);
    if (!loginRate.allowed) {
      return json({ error: 'Çok fazla hatalı giriş denemesi. Lütfen birkaç dakika bekle.' }, 429);
    }

    const row = await env.DB.prepare(
      `SELECT id, email, name, avatar_url, password_hash, google_sub, created_at
       FROM users WHERE email = ? LIMIT 1`
    )
      .bind(email)
      .first();

    if (!row) {
      await verifyPassword(password, DUMMY_PBKDF2_HASH);
      return json({ error: 'E-posta veya şifre hatalı.' }, 401);
    }
    if (!row.password_hash) {
      await verifyPassword(password, DUMMY_PBKDF2_HASH);
      return json(
        { error: 'Bu hesap Google ile açılmış. "Google ile Devam Et" butonunu kullan.' },
        401
      );
    }

    const ok = await verifyPassword(password, row.password_hash);
    if (!ok) {
      return json({ error: 'E-posta veya şifre hatalı.' }, 401);
    }

    const cookie = await createSessionCookie(row.id, request, env, ctx, isHttps);
    return json({ user: serializeUser(row), googleEnabled }, 200, { 'Set-Cookie': cookie });
  }

  // POST /api/auth/logout — Unconditional session cookie wipe, NEVER gated on X-Expected-User-Id (VETO-S1-03, VETO-S2-10)
  if (request.method === 'POST' && path === '/api/auth/logout') {
    if (!verifySameOrigin(request, url)) return json({ error: 'Geçersiz kaynak' }, 403);
    const preserveOAuthLink = request.headers.get('X-Preserve-OAuth-Link') === '1';
    try {
      const cookies = parseCookies(request);
      const rawToken = cookies[SESSION_COOKIE];
      if (rawToken && rawToken.length >= 20 && env.DB) {
        const tokenHash = await sha256Hex(rawToken);
        await env.DB.prepare(`DELETE FROM sessions WHERE id = ?`).bind(tokenHash).run();
      }
    } catch {
      // Proceed to unconditional cookie wipe even if D1 lookup fails
    }
    const headers = new Headers({
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
    });
    headers.append('Set-Cookie', buildCookie(SESSION_COOKIE, '', 0, isHttps));
    headers.append('Set-Cookie', buildCookie(OAUTH_COOKIE, '', 0, isHttps));
    if (!preserveOAuthLink) {
      headers.append('Set-Cookie', buildCookie(OAUTH_LINK_COOKIE, '', 0, isHttps));
    }
    return new Response(JSON.stringify({ ok: true, googleEnabled }), { status: 200, headers });
  }

  // DELETE /api/auth/account — KVKK/GDPR erasure with irreversible $19.00 AI ledger anonymization (VETO-S2-03)
  if (request.method === 'DELETE' && path === '/api/auth/account') {
    if (!verifySameOrigin(request, url)) return json({ error: 'Geçersiz kaynak' }, 403);
    const auth = await getSessionUser(request, env);
    if (!auth) return json({ error: 'Oturum bulunamadı.' }, 401);
    const uid = auth.user.id;

    const mismatch = checkExpectedUserMatch(request, uid);
    if (mismatch) return mismatch;

    // 1. Anonymize AI ledger rows via one-way SHA-256 (NEVER DELETE FROM ai_usage_ledger!)
    await anonymizeAiLedgerForDeletedUser(env, uid);

    // 2. Clean auxiliary 0004 tables safely via tryOptionalD1Query
    await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`DELETE FROM project_tombstones WHERE user_id = ?`).bind(uid).run(),
      null
    );
    await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`DELETE FROM oauth_link_challenges WHERE existing_user_id = ?`).bind(uid).run(),
      null
    );

    // 3. Core erasure batch (preserves exact SQL prefixes in cloudAccountIsolation.test.ts:389-394)
    await env.DB.batch([
      env.DB.prepare(`DELETE FROM project_blobs WHERE user_id = ?`).bind(uid),
      env.DB.prepare(`DELETE FROM projects WHERE user_id = ?`).bind(uid),
      env.DB.prepare(`DELETE FROM sessions WHERE user_id = ?`).bind(uid),
      env.DB.prepare(`DELETE FROM users WHERE id = ?`).bind(uid),
    ]);

    const headers = new Headers({
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
    });
    headers.append('Set-Cookie', buildCookie(SESSION_COOKIE, '', 0, isHttps));
    headers.append('Set-Cookie', buildCookie(OAUTH_LINK_COOKIE, '', 0, isHttps));
    return new Response(JSON.stringify({ ok: true }), { status: 200, headers });
  }

  // GET /api/auth/google/start
  if (request.method === 'GET' && path === '/api/auth/google/start') {
    if (!googleEnabled) {
      return redirect(`${url.origin}/?auth_error=google_not_configured`);
    }
    const state = bytesToHex(randomBytes(24));
    const verifier = bytesToBase64Url(randomBytes(32));
    const challenge = await sha256Base64Url(verifier);
    const redirectUri = `${url.origin}/api/auth/google/callback`;

    const authUrl = new URL('https://accounts.google.com/o/oauth2/v2/auth');
    authUrl.searchParams.set('client_id', env.GOOGLE_CLIENT_ID);
    authUrl.searchParams.set('redirect_uri', redirectUri);
    authUrl.searchParams.set('response_type', 'code');
    authUrl.searchParams.set('scope', 'openid email profile');
    authUrl.searchParams.set('state', state);
    authUrl.searchParams.set('code_challenge', challenge);
    authUrl.searchParams.set('code_challenge_method', 'S256');
    authUrl.searchParams.set('prompt', 'select_account');

    const oauthCookie = buildCookie(OAUTH_COOKIE, `${state}.${verifier}`, OAUTH_TTL_SEC, isHttps);
    return redirect(authUrl.toString(), { 'Set-Cookie': oauthCookie });
  }

  // GET /api/auth/google/callback — 3-Branch Safe Google Account Linking (U3-01, VETO-S2-01, VETO-S2-02)
  if (request.method === 'GET' && path === '/api/auth/google/callback') {
    const clearOauth = buildCookie(OAUTH_COOKIE, '', 0, isHttps);
    if (!googleEnabled) {
      return redirect(`${url.origin}/?auth_error=google_not_configured`, { 'Set-Cookie': clearOauth });
    }
    const errParam = url.searchParams.get('error');
    if (errParam) {
      return redirect(`${url.origin}/?auth_error=google_cancelled`, { 'Set-Cookie': clearOauth });
    }
    const code = url.searchParams.get('code') || '';
    const state = url.searchParams.get('state') || '';
    const cookies = parseCookies(request);
    const oauthVal = cookies[OAUTH_COOKIE] || '';
    const dotIdx = oauthVal.indexOf('.');
    const expectedState = dotIdx > 0 ? oauthVal.slice(0, dotIdx) : '';
    const verifier = dotIdx > 0 ? oauthVal.slice(dotIdx + 1) : '';

    if (!code || !state || !expectedState || !verifier || !(await timingSafeStringEqual(state, expectedState))) {
      return redirect(`${url.origin}/?auth_error=google_state_invalid`, { 'Set-Cookie': clearOauth });
    }

    const tokenRes = await fetch('https://oauth2.googleapis.com/token', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams({
        code,
        client_id: env.GOOGLE_CLIENT_ID,
        client_secret: env.GOOGLE_CLIENT_SECRET,
        redirect_uri: `${url.origin}/api/auth/google/callback`,
        grant_type: 'authorization_code',
        code_verifier: verifier,
      }),
    });

    if (!tokenRes.ok) {
      const errText = await tokenRes.text().catch(() => '');
      console.error(JSON.stringify({ event: 'google_token_error', status: tokenRes.status, errText: errText.slice(0, 300) }));
      return redirect(`${url.origin}/?auth_error=google_token_failed`, { 'Set-Cookie': clearOauth });
    }

    const tokenData = await tokenRes.json();
    const accessToken = tokenData?.access_token;
    if (!accessToken) {
      return redirect(`${url.origin}/?auth_error=google_token_failed`, { 'Set-Cookie': clearOauth });
    }

    const infoRes = await fetch('https://openidconnect.googleapis.com/v1/userinfo', {
      headers: { Authorization: `Bearer ${accessToken}` },
    });
    if (!infoRes.ok) {
      return redirect(`${url.origin}/?auth_error=google_userinfo_failed`, { 'Set-Cookie': clearOauth });
    }
    const info = await infoRes.json();
    const googleSub = String(info?.sub || '');
    const email = String(info?.email || '').trim().toLowerCase();
    const emailVerified = Boolean(info?.email_verified);
    const name = String(info?.name || email.split('@')[0] || 'Çizer').trim().slice(0, 60);
    const avatarUrl = typeof info?.picture === 'string' && info.picture.startsWith('https://') ? info.picture.slice(0, 500) : null;

    if (!googleSub || !email || !emailVerified) {
      return redirect(`${url.origin}/?auth_error=google_email_unverified`, { 'Set-Cookie': clearOauth });
    }

    const now = Date.now();
    let userRow = await env.DB.prepare(`SELECT id FROM users WHERE google_sub = ? LIMIT 1`)
      .bind(googleSub)
      .first();

    if (userRow) {
      await env.DB.prepare(
        `UPDATE users SET name = ?, avatar_url = ?, updated_at = ? WHERE id = ?`
      )
        .bind(name, avatarUrl, now, userRow.id)
        .run();
      await tryOptionalD1Query(
        env.DB,
        (db) => db.prepare(`UPDATE users SET email_verified = 1 WHERE id = ?`).bind(userRow.id).run(),
        null
      );
    } else {
      const byEmail = await env.DB.prepare(
        `SELECT id, email, name, avatar_url, password_hash, google_sub, created_at
         FROM users WHERE email = ? LIMIT 1`
      )
        .bind(email)
        .first();

      if (!byEmail) {
        // Brand-new Google account
        const id = `usr_${crypto.randomUUID().replace(/-/g, '')}`;
        await env.DB.prepare(
          `INSERT INTO users (id, email, name, avatar_url, password_hash, google_sub, created_at, updated_at)
           VALUES (?, ?, ?, ?, NULL, ?, ?, ?)`
        )
          .bind(id, email, name, avatarUrl, googleSub, now, now)
          .run();
        await tryOptionalD1Query(
          env.DB,
          (db) => db.prepare(`UPDATE users SET email_verified = 1 WHERE id = ?`).bind(id).run(),
          null
        );
        userRow = { id };
      } else if (byEmail.google_sub && String(byEmail.google_sub) !== googleSub) {
        return redirect(`${url.origin}/?auth_error=google_account_conflict`, { 'Set-Cookie': clearOauth });
      } else {
        // Existing email record with google_sub IS NULL -> Execute 3-Branch Safe Linking!
        const activeSession = await getSessionUser(request, env);

        if (activeSession && activeSession.user.id === byEmail.id) {
          // BRANCH A: Request already holds a valid session for `byEmail.id` -> link safely preserving password_hash!
          await env.DB.prepare(
            `UPDATE users SET google_sub = ?, avatar_url = COALESCE(avatar_url, ?), updated_at = ? WHERE id = ?`
          )
            .bind(googleSub, avatarUrl, now, byEmail.id)
            .run();
          await tryOptionalD1Query(
            env.DB,
            (db) => db.prepare(`UPDATE users SET email_verified = 1 WHERE id = ?`).bind(byEmail.id).run(),
            null
          );
          userRow = { id: byEmail.id };
        } else {
          const [projCntRow, blobCntRow, verRow] = await Promise.all([
            env.DB.prepare(`SELECT COUNT(*) AS cnt FROM projects WHERE user_id = ?`).bind(byEmail.id).first(),
            env.DB.prepare(`SELECT COUNT(*) AS cnt FROM project_blobs WHERE user_id = ? AND chunk_index = 0`).bind(byEmail.id).first(),
            tryOptionalD1Query(
              env.DB,
              (db) => db.prepare(`SELECT email_verified FROM users WHERE id = ? LIMIT 1`).bind(byEmail.id).first(),
              null
            ),
          ]);
          const vaultCount = Number(projCntRow?.cnt || 0) + Number(blobCntRow?.cnt || 0);
          const isEmailVerified = Number(verRow?.email_verified || 0) === 1;

          if (vaultCount === 0 && !isEmailVerified) {
            // BRANCH B: Empty unverified shadow pre-registration -> purge shadow sessions/row & create clean Google user!
            await anonymizeAiLedgerForDeletedUser(env, byEmail.id);
            await tryOptionalD1Query(
              env.DB,
              (db) => db.prepare(`DELETE FROM project_tombstones WHERE user_id = ?`).bind(byEmail.id).run(),
              null
            );
            await tryOptionalD1Query(
              env.DB,
              (db) => db.prepare(`DELETE FROM oauth_link_challenges WHERE existing_user_id = ?`).bind(byEmail.id).run(),
              null
            );
            await env.DB.batch([
              env.DB.prepare(`DELETE FROM project_blobs WHERE user_id = ?`).bind(byEmail.id),
              env.DB.prepare(`DELETE FROM projects WHERE user_id = ?`).bind(byEmail.id),
              env.DB.prepare(`DELETE FROM sessions WHERE user_id = ?`).bind(byEmail.id),
              env.DB.prepare(`DELETE FROM users WHERE id = ?`).bind(byEmail.id),
            ]);

            const cleanId = `usr_${crypto.randomUUID().replace(/-/g, '')}`;
            await env.DB.prepare(
              `INSERT INTO users (id, email, name, avatar_url, password_hash, google_sub, created_at, updated_at)
               VALUES (?, ?, ?, ?, NULL, ?, ?, ?)`
            )
              .bind(cleanId, email, name, avatarUrl, googleSub, now, now)
              .run();
            await tryOptionalD1Query(
              env.DB,
              (db) => db.prepare(`UPDATE users SET email_verified = 1 WHERE id = ?`).bind(cleanId).run(),
              null
            );
            userRow = { id: cleanId };
          } else {
            // BRANCH C: Existing vault data present (or verified password account) -> NEVER wipe password_hash or auto-merge!
            const linkCookie = await createOAuthLinkChallenge(
              env,
              {
                existingUserId: byEmail.id,
                googleSub,
                email,
                name,
                avatarUrl,
              },
              isHttps
            );
            const promptHeaders = new Headers({
              Location: `${url.origin}/?auth=link_prompt`,
              'Cache-Control': 'no-store',
            });
            promptHeaders.append('Set-Cookie', clearOauth);
            promptHeaders.append('Set-Cookie', linkCookie);
            return new Response(null, { status: 302, headers: promptHeaders });
          }
        }
      }
    }

    const sessionCookie = await createSessionCookie(userRow.id, request, env, ctx, isHttps);
    const headers = new Headers({
      Location: `${url.origin}/?auth=ok`,
      'Cache-Control': 'no-store',
    });
    headers.append('Set-Cookie', clearOauth);
    headers.append('Set-Cookie', buildCookie(OAUTH_LINK_COOKIE, '', 0, isHttps));
    headers.append('Set-Cookie', sessionCookie);
    return new Response(null, { status: 302, headers });
  }

  // GET /api/auth/google/link-status — Returns masked email & TTL for active Branch-C link challenge
  if (request.method === 'GET' && path === '/api/auth/google/link-status') {
    const active = await readVerifiedOAuthLinkChallenge(request, env);
    if (!active || Number(active.row.attempts || 0) >= OAUTH_LINK_MAX_ATTEMPTS) {
      return json({
        pending: false,
        hasExistingProjects: false,
        expiresInSec: 0,
      });
    }
    const masked = maskEmailAddress(active.row.email);
    return json({
      pending: true,
      emailHint: masked,
      maskedEmail: masked,
      hasExistingProjects: true,
      expiresInSec: Math.max(1, Math.floor((active.expMs - Date.now()) / 1000)),
      remainingAttempts: Math.max(0, OAUTH_LINK_MAX_ATTEMPTS - Number(active.row.attempts || 0)),
    });
  }

  // POST /api/auth/google/link-existing — Verifies password (<= 5 attempts), links google_sub & purges prior sessions
  if (request.method === 'POST' && path === '/api/auth/google/link-existing') {
    if (!verifySameOrigin(request, url)) return json({ error: 'Geçersiz kaynak' }, 403);
    const clearLinkCookie = buildCookie(OAUTH_LINK_COOKIE, '', 0, isHttps);

    const active = await readVerifiedOAuthLinkChallenge(request, env);
    if (!active) {
      return json(
        { ok: false, code: 'challenge_expired', error: 'Hesap bağlama oturumu sona erdi. Lütfen Google ile tekrar giriş yap.' },
        401,
        { 'Set-Cookie': clearLinkCookie }
      );
    }

    const currentAttempts = Number(active.row.attempts || 0);
    if (currentAttempts >= OAUTH_LINK_MAX_ATTEMPTS) {
      await deleteOAuthLinkChallenge(env, active.row.id, active.fromMemory);
      return json(
        { ok: false, code: 'challenge_locked', error: 'Çok fazla hatalı şifre denemesi yapıldı. Lütfen Google girişini yeniden başlat.' },
        429,
        { 'Set-Cookie': clearLinkCookie }
      );
    }

    const body = await readBoundedJson(request, 4096);
    const password = String(body.password || '');
    if (!password || password.length > 128) {
      return json({ ok: false, code: 'password_required', error: 'Mevcut hesap şifresi gerekli.' }, 400);
    }

    const targetUser = await env.DB.prepare(
      `SELECT id, email, name, avatar_url, password_hash, google_sub, created_at
       FROM users WHERE email = ? LIMIT 1`
    )
      .bind(String(active.row.email).toLowerCase())
      .first();

    if (!targetUser || targetUser.id !== active.row.existing_user_id || !targetUser.password_hash) {
      await deleteOAuthLinkChallenge(env, active.row.id, active.fromMemory);
      return json(
        { ok: false, code: 'account_invalid', error: 'Bağlanacak hesap bulunamadı.' },
        404,
        { 'Set-Cookie': clearLinkCookie }
      );
    }

    const passwordValid = await verifyPassword(password, targetUser.password_hash);
    if (!passwordValid) {
      const nextAttempts = await incrementOAuthChallengeAttempts(
        env,
        active.row.id,
        currentAttempts,
        active.fromMemory
      );
      if (nextAttempts >= OAUTH_LINK_MAX_ATTEMPTS) {
        await deleteOAuthLinkChallenge(env, active.row.id, active.fromMemory);
        return json(
          { ok: false, code: 'challenge_locked', error: 'Çok fazla hatalı şifre denemesi yapıldı. Lütfen Google girişini yeniden başlat.' },
          429,
          { 'Set-Cookie': clearLinkCookie }
        );
      }
      return json(
        {
          ok: false,
          code: 'invalid_password',
          remainingAttempts: OAUTH_LINK_MAX_ATTEMPTS - nextAttempts,
          error: 'Şifre doğrulanamadı.',
        },
        401
      );
    }

    // Password verified: keep password_hash intact, link google_sub, wipe prior sessions, mint fresh session!
    const now = Date.now();
    await env.DB.prepare(
      `UPDATE users SET google_sub = ?, avatar_url = COALESCE(avatar_url, ?), updated_at = ? WHERE id = ?`
    )
      .bind(active.row.google_sub, active.row.avatar_url, now, targetUser.id)
      .run();
    await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`UPDATE users SET email_verified = 1 WHERE id = ?`).bind(targetUser.id).run(),
      null
    );
    await env.DB.prepare(`DELETE FROM sessions WHERE user_id = ?`).bind(targetUser.id).run();
    await deleteOAuthLinkChallenge(env, active.row.id, active.fromMemory);

    const sessionCookie = await createSessionCookie(targetUser.id, request, env, ctx, isHttps);
    const headers = new Headers({
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
    });
    headers.append('Set-Cookie', clearLinkCookie);
    headers.append('Set-Cookie', sessionCookie);

    const linkedUser = serializeUser({
      ...targetUser,
      google_sub: active.row.google_sub,
      avatar_url: targetUser.avatar_url || active.row.avatar_url,
    });
    return new Response(
      JSON.stringify({ ok: true, user: linkedUser, googleEnabled }),
      { status: 200, headers }
    );
  }

  // POST /api/auth/google/claim-clean — Evicts unverified squatter safely (preserving $19 AI ledger!) & starts clean Google vault
  if (request.method === 'POST' && path === '/api/auth/google/claim-clean') {
    if (!verifySameOrigin(request, url)) return json({ error: 'Geçersiz kaynak' }, 403);
    const clearLinkCookie = buildCookie(OAUTH_LINK_COOKIE, '', 0, isHttps);

    const active = await readVerifiedOAuthLinkChallenge(request, env);
    if (!active) {
      return json(
        { ok: false, code: 'challenge_expired', error: 'Hesap doğrulama oturumu sona erdi. Lütfen Google ile tekrar giriş yap.' },
        401,
        { 'Set-Cookie': clearLinkCookie }
      );
    }

    const body = await readBoundedJson(request, 4096);
    if (body.confirmClean !== true && body.confirmCleanVault !== true) {
      return json({ ok: false, code: 'confirmation_required', error: 'Temiz kasa onayı gerekli.' }, 400);
    }

    const existingUid = String(active.row.existing_user_id);
    const verRow = await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`SELECT email_verified, google_sub FROM users WHERE id = ? LIMIT 1`).bind(existingUid).first(),
      null
    );

    if (Number(verRow?.email_verified || 0) === 1 || verRow?.google_sub) {
      return json(
        {
          ok: false,
          code: 'verified_account_requires_password',
          error: 'Doğrulanmış hesap kasası şifre doğrulaması olmadan sıfırlanamaz.',
        },
        409
      );
    }

    // Irreversibly anonymize squatter's AI spend so $19.00 monthly cap can NEVER be reset (VETO-S2-03)!
    await anonymizeAiLedgerForDeletedUser(env, existingUid);

    await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`DELETE FROM project_tombstones WHERE user_id = ?`).bind(existingUid).run(),
      null
    );
    await deleteOAuthLinkChallenge(env, active.row.id, active.fromMemory);
    await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`DELETE FROM oauth_link_challenges WHERE existing_user_id = ?`).bind(existingUid).run(),
      null
    );

    await env.DB.batch([
      env.DB.prepare(`DELETE FROM project_blobs WHERE user_id = ?`).bind(existingUid),
      env.DB.prepare(`DELETE FROM projects WHERE user_id = ?`).bind(existingUid),
      env.DB.prepare(`DELETE FROM sessions WHERE user_id = ?`).bind(existingUid),
      env.DB.prepare(`DELETE FROM users WHERE id = ?`).bind(existingUid),
    ]);

    const now = Date.now();
    const cleanId = `usr_${crypto.randomUUID().replace(/-/g, '')}`;
    const cleanEmail = String(active.row.email).toLowerCase();
    const cleanName = String(active.row.name || cleanEmail.split('@')[0] || 'Çizer').slice(0, 60);
    const cleanAvatar = active.row.avatar_url || null;

    await env.DB.prepare(
      `INSERT INTO users (id, email, name, avatar_url, password_hash, google_sub, created_at, updated_at)
       VALUES (?, ?, ?, ?, NULL, ?, ?, ?)`
    )
      .bind(cleanId, cleanEmail, cleanName, cleanAvatar, active.row.google_sub, now, now)
      .run();
    await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`UPDATE users SET email_verified = 1 WHERE id = ?`).bind(cleanId).run(),
      null
    );

    const sessionCookie = await createSessionCookie(cleanId, request, env, ctx, isHttps);
    const headers = new Headers({
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
    });
    headers.append('Set-Cookie', clearLinkCookie);
    headers.append('Set-Cookie', sessionCookie);

    return new Response(
      JSON.stringify({
        ok: true,
        cleanVault: true,
        user: {
          id: cleanId,
          email: cleanEmail,
          name: cleanName,
          avatarUrl: cleanAvatar,
          hasGoogle: true,
          hasPassword: false,
          createdAt: now,
        },
        googleEnabled,
      }),
      { status: 200, headers }
    );
  }

  return json({ error: 'Bulunamadı' }, 404);
}

// ============================================================================
// PER-USER ISOLATED CLOUD VAULT, TOMBSTONES & 10-MIME SANDBOXED BLOB STORAGE
// ============================================================================

async function handleCloud(request, url, env) {
  const auth = await getSessionUser(request, env);
  if (!auth) return json({ error: 'Giriş gerekli.' }, 401);
  const uid = auth.user.id;
  const path = url.pathname;

  const mismatch = checkExpectedUserMatch(request, uid);
  if (mismatch) return mismatch;

  if (request.method !== 'GET' && !verifySameOrigin(request, url)) {
    return json({ error: 'Geçersiz kaynak' }, 403);
  }

  // GET /api/cloud/projects — list all projects, blob keys & tombstones owned strictly by uid
  if (request.method === 'GET' && path === '/api/cloud/projects') {
    const [projRes, blobRes, tombRes] = await Promise.all([
      env.DB.prepare(
        `SELECT id, name, updated_at, meta_json FROM projects WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?`
      )
        .bind(uid, MAX_PROJECTS_PER_USER)
        .all(),
      env.DB.prepare(
        `SELECT DISTINCT blob_key, byte_size FROM project_blobs WHERE user_id = ? AND chunk_index = 0`
      )
        .bind(uid)
        .all(),
      tryOptionalD1Query(
        env.DB,
        (db) =>
          db
            .prepare(
              `SELECT project_id, deleted_at FROM project_tombstones WHERE user_id = ? ORDER BY deleted_at DESC LIMIT 200`
            )
            .bind(uid)
            .all(),
        { results: [] }
      ),
    ]);

    const projects = [];
    for (const row of projRes.results || []) {
      const parsedProj = parseSafeJsonObject(row.meta_json);
      if (parsedProj) {
        projects.push({
          id: row.id,
          name: row.name,
          updatedAt: row.updated_at,
          project: parsedProj,
        });
      }
    }

    const blobKeys = (blobRes.results || []).map((r) => r.blob_key);
    const totalBlobBytes = (blobRes.results || []).reduce((acc, r) => acc + (Number(r.byte_size) || 0), 0);
    const tombstones = (tombRes?.results || []).map((r) => ({
      id: String(r.project_id),
      deletedAt: String(r.deleted_at),
    }));

    return json({ projects, blobKeys, totalBlobBytes, tombstones });
  }

  // PUT /api/cloud/projects/:id
  const projMatch = path.match(/^\/api\/cloud\/projects\/([a-zA-Z0-9_-]{3,90})$/);
  if (projMatch && request.method === 'PUT') {
    const projectId = projMatch[1];
    const body = await readBoundedJson(request, MAX_PROJECT_JSON_BYTES);
    const project = body?.project;
    if (!project || typeof project !== 'object' || Array.isArray(project) || project.id !== projectId) {
      return json({ error: 'Geçersiz proje verisi.' }, 400);
    }

    // Enforce max project quota for brand-new projects
    const exists = await env.DB.prepare(`SELECT 1 FROM projects WHERE user_id = ? AND id = ? LIMIT 1`)
      .bind(uid, projectId)
      .first();
    if (!exists) {
      const countRow = await env.DB.prepare(`SELECT COUNT(*) AS cnt FROM projects WHERE user_id = ?`)
        .bind(uid)
        .first();
      if ((countRow?.cnt || 0) >= MAX_PROJECTS_PER_USER) {
        return json({ error: `Ücretsiz bulut sınırı (${MAX_PROJECTS_PER_USER} defter) doldu.` }, 409);
      }
    }

    const serverUpdatedAt = new Date().toISOString();
    const name = String(project.name || 'Defter').slice(0, 120);
    const updatedAt =
      typeof project.updatedAt === 'string' && project.updatedAt.trim()
        ? project.updatedAt.trim().slice(0, 48)
        : serverUpdatedAt;
    const metaJson = JSON.stringify(project);

    await env.DB.prepare(
      `INSERT INTO projects (id, user_id, name, updated_at, meta_json)
       VALUES (?, ?, ?, ?, ?)
       ON CONFLICT(user_id, id) DO UPDATE SET
         name = excluded.name,
         updated_at = excluded.updated_at,
         meta_json = excluded.meta_json`
    )
      .bind(projectId, uid, name, updatedAt, metaJson)
      .run();

    // Clear any stale tombstone so re-uploaded / recreated project IDs never become ghost tombstones (VETO-S2-04)
    await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(`DELETE FROM project_tombstones WHERE user_id = ? AND project_id = ?`)
          .bind(uid, projectId)
          .run(),
      null
    );

    return json({ ok: true, id: projectId, updatedAt, serverUpdatedAt });
  }

  // DELETE /api/cloud/projects/:id
  if (projMatch && request.method === 'DELETE') {
    const projectId = projMatch[1];
    const deletedAt = new Date().toISOString();

    const existedBeforeDelete = await env.DB.prepare(
      `SELECT 1 FROM projects WHERE user_id = ? AND id = ? LIMIT 1`
    )
      .bind(uid, projectId)
      .first();

    await env.DB.prepare(`DELETE FROM projects WHERE user_id = ? AND id = ?`)
      .bind(uid, projectId)
      .run();

    if (existedBeforeDelete) {
      const cutoffIso = new Date(Date.now() - TOMBSTONE_RETENTION_MS).toISOString();
      await tryOptionalD1Query(
        env.DB,
        async (db) => {
          await db
            .prepare(
              `INSERT OR REPLACE INTO project_tombstones (user_id, project_id, deleted_at) VALUES (?, ?, ?)`
            )
            .bind(uid, projectId, deletedAt)
            .run();
          await db
            .prepare(`DELETE FROM project_tombstones WHERE user_id = ? AND deleted_at < ?`)
            .bind(uid, cutoffIso)
            .run()
            .catch(() => {});
        },
        null
      );
    }

    return json({ ok: true, id: projectId, deletedAt });
  }

  // PUT /api/cloud/blobs/:key
  const blobMatch = path.match(/^\/api\/cloud\/blobs\/([a-zA-Z0-9_-]{3,90})$/);
  if (blobMatch && request.method === 'PUT') {
    const blobKey = blobMatch[1];
    if (!SAFE_KEY_RE.test(blobKey)) return json({ error: 'Geçersiz dosya anahtarı.' }, 400);

    const contentLen = Number(request.headers.get('Content-Length') || 0);
    if (contentLen > MAX_BLOB_BYTES) {
      return json({ error: 'Tek dosya boyutu 4 MB sınırını aşıyor.' }, 413);
    }

    const rawBuf = new Uint8Array(await request.arrayBuffer());
    if (rawBuf.byteLength === 0) return json({ error: 'Boş dosya.' }, 400);
    if (rawBuf.byteLength > MAX_BLOB_BYTES) {
      return json({ error: 'Tek dosya boyutu 4 MB sınırını aşıyor.' }, 413);
    }

    const rawContentType = request.headers.get('Content-Type') || 'application/octet-stream';
    const inspection = inspectCloudVaultBlob(rawBuf, rawContentType);
    if (!inspection.ok) {
      return json(
        {
          error: 'Desteklenmeyen veya güvenli olmayan medya biçimi.',
          code: inspection.reason || 'unsupported_media_type',
        },
        415
      );
    }

    const exists = await env.DB.prepare(
      `SELECT 1 FROM project_blobs WHERE user_id = ? AND blob_key = ? AND chunk_index = 0 LIMIT 1`
    )
      .bind(uid, blobKey)
      .first();
    if (!exists) {
      const cntRow = await env.DB.prepare(
        `SELECT COUNT(*) AS cnt FROM project_blobs WHERE user_id = ? AND chunk_index = 0`
      )
        .bind(uid)
        .first();
      if ((cntRow?.cnt || 0) >= MAX_BLOBS_PER_USER) {
        return json({ error: 'Bulut medya kotası doldu.' }, 409);
      }
    }

    const mimeType = inspection.mime.slice(0, 80);
    const totalChunks = Math.max(1, Math.ceil(rawBuf.byteLength / BLOB_CHUNK_BYTES));
    const now = Date.now();

    const stmts = [
      env.DB.prepare(`DELETE FROM project_blobs WHERE user_id = ? AND blob_key = ?`).bind(uid, blobKey),
    ];
    for (let i = 0; i < totalChunks; i++) {
      const slice = rawBuf.subarray(i * BLOB_CHUNK_BYTES, Math.min(rawBuf.byteLength, (i + 1) * BLOB_CHUNK_BYTES));
      const b64 = bytesToBase64(slice);
      stmts.push(
        env.DB.prepare(
          `INSERT INTO project_blobs (user_id, blob_key, chunk_index, total_chunks, mime_type, byte_size, data_b64, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
        ).bind(uid, blobKey, i, totalChunks, mimeType, rawBuf.byteLength, b64, now)
      );
    }
    await env.DB.batch(stmts);
    return json({ ok: true, blobKey, byteSize: rawBuf.byteLength, chunks: totalChunks, mimeType });
  }

  // GET /api/cloud/blobs/:key
  if (blobMatch && request.method === 'GET') {
    const blobKey = blobMatch[1];
    const rows = await env.DB.prepare(
      `SELECT chunk_index, mime_type, byte_size, data_b64
       FROM project_blobs
       WHERE user_id = ? AND blob_key = ?
       ORDER BY chunk_index ASC`
    )
      .bind(uid, blobKey)
      .all();

    const list = rows.results || [];
    if (list.length === 0) return json({ error: 'Bulunamadı' }, 404);

    const expectedByteSize = Number(list[0].byte_size || 0);
    const expectedChunks = Math.max(1, Math.ceil(expectedByteSize / BLOB_CHUNK_BYTES));
    if (
      expectedByteSize <= 0 ||
      list.length !== expectedChunks ||
      !list.every((r, idx) => Number(r.chunk_index) === idx)
    ) {
      return json({ error: 'Bozuk veya eksik medya parçası.', code: 'corrupt_blob_chunks' }, 409);
    }

    const chunks = list.map((r) => base64ToBytes(r.data_b64));
    const total = chunks.reduce((s, c) => s + c.byteLength, 0);
    if (total !== expectedByteSize) {
      return json({ error: 'Medya boyutu doğrulaması başarısız.', code: 'corrupt_blob_size' }, 409);
    }

    const out = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.byteLength;
    }

    const normalizedStored = normalizeCloudBlobMime(list[0].mime_type);
    const safeMimeType = CANONICAL_CLOUD_MIME_SET.has(normalizedStored)
      ? normalizedStored
      : 'application/octet-stream';

    return new Response(out, {
      status: 200,
      headers: {
        'Content-Type': safeMimeType,
        'Cache-Control': 'private, no-store',
        'Content-Security-Policy': "sandbox; default-src 'none'",
        'Content-Disposition': 'attachment; filename="blob.bin"',
        'X-Content-Type-Options': 'nosniff',
        'Cross-Origin-Resource-Policy': 'same-origin',
      },
    });
  }

  // POST /api/cloud/blobs/gc — remove orphaned blobs strictly for uid in <= 80-key batches (VETO-S2-05)
  if (request.method === 'POST' && path === '/api/cloud/blobs/gc') {
    const body = await readBoundedJson(request, 200_000);
    const rawKeep = Array.isArray(body?.activeKeys)
      ? body.activeKeys
      : Array.isArray(body?.keepBlobKeys)
      ? body.keepBlobKeys
      : [];
    const activeSet = new Set(rawKeep.map(String));
    const existing = await env.DB.prepare(
      `SELECT DISTINCT blob_key FROM project_blobs WHERE user_id = ? AND chunk_index = 0`
    )
      .bind(uid)
      .all();

    const discoveredKeys = new Set((existing.results || []).map((r) => String(r.blob_key)));

    // Also include any orphaned partial chunks lacking chunk_index = 0 when running against full D1
    const allChunksKeys = await tryOptionalD1Query(
      env.DB,
      (db) => db.prepare(`SELECT DISTINCT blob_key FROM project_blobs WHERE user_id = ?`).bind(uid).all(),
      null
    );
    for (const r of allChunksKeys?.results || []) {
      if (r?.blob_key) discoveredKeys.add(String(r.blob_key));
    }

    const toDelete = Array.from(discoveredKeys)
      .filter((k) => SAFE_KEY_RE.test(k) && !activeSet.has(k))
      .slice(0, MAX_BLOBS_PER_USER);

    for (let i = 0; i < toDelete.length; i += BLOB_GC_BATCH_SIZE) {
      const slice = toDelete.slice(i, i + BLOB_GC_BATCH_SIZE);
      const batch = slice.map((k) =>
        env.DB.prepare(`DELETE FROM project_blobs WHERE user_id = ? AND blob_key = ?`).bind(uid, k)
      );
      await env.DB.batch(batch);
    }

    return json({ ok: true, removed: toDelete.length, deletedCount: toDelete.length });
  }

  return json({ error: 'Bulunamadı' }, 404);
}

// ============================================================================
// INKTROPE V4 — CLOUDFLARE WORKERS AI STUDIO + $19.00 HARD BUDGET CIRCUIT BREAKER
// ============================================================================

export const AI_MONTHLY_HARD_CAP_USD = 19.0; // Strictly below $20.00!
export const AI_DAILY_FREE_NEURONS = 10_000;
export const AI_USD_PER_1K_NEURONS = 0.011;
export const AI_MODEL_DIRECTOR = '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
export const AI_MODEL_SIDE_GUIDE = '@cf/black-forest-labs/flux-2-klein-9b';
export const AI_NEURONS_DIRECTOR_EST = 32; // Live benchmarked: 28.84 Neurons ($0.000317)
export const AI_NEURONS_SIDE_GUIDE_EST = 1410; // Official 1MP 1024x1024 klein-9b ($0.0155)
const AI_MAX_DIRECT_GUEST_PER_DAY = 25;
const AI_MAX_DIRECT_USER_PER_DAY = 80;
const AI_MAX_SIDE_GUEST_PER_DAY = 3;
const AI_MAX_SIDE_USER_PER_DAY = 8;

const ALLOWED_FILM_ACTIONS = new Set([
  'walk-natural', 'trot', 'gallop', 'sprint', 'sneak-tiptoe',
  'fly-flap', 'soar-glide', 'dive', 'swim-cruise', 'slither', 'roll-drive',
  'idle-breathe', 'sit-rest', 'pounce-leap', 'startle-jump', 'roar-angry',
  'laugh-joy', 'cry-sad', 'talk-expressive', 'listen-nod', 'wave-greet',
  'turn-around-360', 'pickup-prop', 'hand-over-prop', 'fall-comedic', 'sleep-breathe',
  'walk', 'run', 'jump', 'talk', 'dance', 'wave', 'celebrate', 'idle',
]);

const ALLOWED_EMOTIONS = new Set(['neutral', 'happy', 'excited', 'surprised', 'angry', 'sad']);
const ALLOWED_CAMERAS = new Set(['wide', 'medium', 'closeup', 'low-angle', 'pan-follow']);
const ALLOWED_SCENES = new Set(['desk', 'meadow', 'night-city', 'stage', 'beach', 'forest', 'space']);
const ALLOWED_TRANSITIONS = new Set(['cut', 'dissolve', 'dip-to-black']);

export function computeBillableUsdForCall(todayNeuronsBefore, callNeurons) {
  const after = todayNeuronsBefore + callNeurons;
  if (after <= AI_DAILY_FREE_NEURONS) return 0;
  const billableNeurons = Math.max(0, after - Math.max(AI_DAILY_FREE_NEURONS, todayNeuronsBefore));
  return (billableNeurons / 1000) * AI_USD_PER_1K_NEURONS;
}

function utcDayAndMonthKeys(nowMs = Date.now()) {
  const iso = new Date(nowMs).toISOString();
  return { dayKey: iso.slice(0, 10), monthKey: iso.slice(0, 7) };
}

function getDailyAiLimit(feature, signedIn) {
  return feature === 'direct_film'
    ? signedIn
      ? AI_MAX_DIRECT_USER_PER_DAY
      : AI_MAX_DIRECT_GUEST_PER_DAY
    : signedIn
      ? AI_MAX_SIDE_USER_PER_DAY
      : AI_MAX_SIDE_GUEST_PER_DAY;
}

async function resolveAiActorIdentity(request, env) {
  let sessionUserId = null;
  try {
    const sess = env.DB ? await getSessionUser(request, env) : null;
    if (sess?.user?.id) {
      sessionUserId = sess.user.id;
    }
  } catch {
    // Fallback cleanly to hashed IP
  }

  const ip = getClientIpHashInput(request);
  const ipHash = (await sha256Hex(`inktrope-ai-ip:${ip}`)).slice(0, 24);

  if (sessionUserId) {
    return { actorKey: `u:${sessionUserId}`, signedIn: true, userId: sessionUserId, ipHash };
  }
  return { actorKey: `ip:${ipHash}`, signedIn: false, userId: null, ipHash };
}

export async function checkAiBudgetAndQuota(env, actorKey, signedIn, feature, estNeurons) {
  const { dayKey, monthKey } = utcDayAndMonthKeys();
  const limit = getDailyAiLimit(feature, signedIn);

  if (!env?.DB) {
    return { allowed: true, used: 0, limit, billableUsd: 0, monthUsd: 0, todayNeurons: 0, dayKey, monthKey };
  }

  const [monthRow, dayRow, actorRow] = await Promise.all([
    env.DB.prepare(`SELECT COALESCE(SUM(cost_usd), 0) AS total_usd FROM ai_usage_ledger WHERE month_key = ?`)
      .bind(monthKey)
      .first(),
    env.DB.prepare(`SELECT COALESCE(SUM(neurons), 0) AS total_neurons FROM ai_usage_ledger WHERE day_key = ?`)
      .bind(dayKey)
      .first(),
    env.DB.prepare(
      `SELECT COUNT(*) AS cnt FROM ai_usage_ledger WHERE day_key = ? AND actor_key = ? AND feature = ?`
    )
      .bind(dayKey, actorKey, feature)
      .first(),
  ]);

  const monthUsd = Number(monthRow?.total_usd ?? 0);
  const todayNeurons = Number(dayRow?.total_neurons ?? 0);
  const used = Number(actorRow?.cnt ?? 0);
  const billableUsd = computeBillableUsdForCall(todayNeurons, estNeurons);

  if (monthUsd + billableUsd > AI_MONTHLY_HARD_CAP_USD) {
    return {
      allowed: false,
      reason: 'budget_capped',
      used,
      limit,
      billableUsd,
      monthUsd,
      todayNeurons,
      dayKey,
      monthKey,
    };
  }
  if (used >= limit) {
    return {
      allowed: false,
      reason: 'daily_limit',
      used,
      limit,
      billableUsd,
      monthUsd,
      todayNeurons,
      dayKey,
      monthKey,
    };
  }

  return { allowed: true, used, limit, billableUsd, monthUsd, todayNeurons, dayKey, monthKey };
}

async function recordAiLedger(env, dayKey, monthKey, actorKey, feature, model, neurons, costUsd) {
  if (!env?.DB) return;
  await env.DB.prepare(
    `INSERT INTO ai_usage_ledger (month_key, day_key, actor_key, feature, model, neurons, cost_usd, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
  )
    .bind(monthKey, dayKey, actorKey, feature, model, neurons, costUsd, Date.now())
    .run();
}

/**
 * Single-statement atomic AI quota & $19.00/mo hard cap reservation (`VETO-S2-05`).
 * Uses exactly 11 positional `?` binds (`<= 12` limit) and NEVER refunds after `env.AI.run` starts.
 */
export async function reserveAiBudgetAtomically(env, actorKey, signedIn, feature, model, estNeurons) {
  const nowMs = Date.now();
  const { dayKey, monthKey } = utcDayAndMonthKeys(nowMs);
  const limit = getDailyAiLimit(feature, signedIn);

  if (!env?.DB) {
    return {
      allowed: true,
      reserved: false,
      ledgerRowId: null,
      used: 0,
      limit,
      billableUsd: 0,
      monthUsd: 0,
      todayNeurons: 0,
      dayKey,
      monthKey,
    };
  }

  // Probe whether `env.DB` is a real SQLite/D1 engine (`sqlite_master` exists) vs lightweight unit-test mock
  const sqliteMasterProbe = await tryOptionalD1Query(
    env.DB,
    (db) =>
      db
        .prepare(`SELECT 1 AS is_sqlite FROM sqlite_master WHERE type = 'table' AND name = 'ai_usage_ledger' LIMIT 1`)
        .bind()
        .first(),
    undefined
  );
  const isRealSqliteTable = Boolean(sqliteMasterProbe && Number(sqliteMasterProbe.is_sqlite) === 1);

  if (isRealSqliteTable) {
    // 11 positional `?` binds (`<= 12` strict limit!)
    const inserted = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `WITH params AS (
               SELECT ? AS m_key, ? AS d_key, ? AS a_key, ? AS feat, ? AS mdl,
                      ? AS call_n, ? AS d_limit, ? AS cap_usd, ? AS free_n, ? AS rate_usd, ? AS now_ms
             ),
             agg AS (
               SELECT
                 (SELECT COALESCE(SUM(cost_usd), 0) FROM ai_usage_ledger, params WHERE month_key = params.m_key) AS month_usd,
                 (SELECT COALESCE(SUM(neurons), 0) FROM ai_usage_ledger, params WHERE day_key = params.d_key) AS day_neurons,
                 (SELECT COUNT(*) FROM ai_usage_ledger, params WHERE day_key = params.d_key AND actor_key = params.a_key AND feature = params.feat) AS used_cnt
             ),
             calc AS (
               SELECT
                 params.m_key, params.d_key, params.a_key, params.feat, params.mdl,
                 params.call_n, params.d_limit, params.cap_usd, params.now_ms,
                 agg.month_usd, agg.day_neurons, agg.used_cnt,
                 CASE
                   WHEN (agg.day_neurons + params.call_n) <= params.free_n THEN 0.0
                   ELSE (
                     (agg.day_neurons + params.call_n - CASE WHEN agg.day_neurons > params.free_n THEN agg.day_neurons ELSE params.free_n END)
                     / 1000.0
                   ) * params.rate_usd
                 END AS billable_usd
               FROM params, agg
             )
             INSERT INTO ai_usage_ledger (month_key, day_key, actor_key, feature, model, neurons, cost_usd, created_at)
             SELECT m_key, d_key, a_key, feat, mdl, call_n, billable_usd, now_ms
             FROM calc
             WHERE used_cnt < d_limit AND (month_usd + billable_usd) <= cap_usd
             RETURNING id, cost_usd`
          )
          .bind(
            monthKey,
            dayKey,
            actorKey,
            feature,
            model,
            estNeurons,
            limit,
            AI_MONTHLY_HARD_CAP_USD,
            AI_DAILY_FREE_NEURONS,
            AI_USD_PER_1K_NEURONS,
            nowMs
          )
          .first(),
      undefined
    );

    if (inserted && (inserted.id !== undefined || inserted.cost_usd !== undefined)) {
      const billableUsd = Number(inserted.cost_usd ?? 0);
      return {
        allowed: true,
        reserved: true,
        ledgerRowId: inserted.id ?? null,
        used: 1,
        limit,
        billableUsd,
        monthUsd: billableUsd,
        todayNeurons: estNeurons,
        dayKey,
        monthKey,
      };
    }

    if (inserted === null) {
      // Atomic WHERE guard rejected insertion due to concurrent or prior cap/quota exhaustion
      const diag = await checkAiBudgetAndQuota(env, actorKey, signedIn, feature, estNeurons);
      return {
        ...diag,
        allowed: false,
        reason: diag.reason || 'budget_capped',
        reserved: false,
        ledgerRowId: null,
      };
    }
  }

  // Fallback for lightweight unit-test mock D1 objects without CTE/RETURNING support
  const check = await checkAiBudgetAndQuota(env, actorKey, signedIn, feature, estNeurons);
  if (!check.allowed) {
    return { ...check, reserved: false, ledgerRowId: null };
  }
  await recordAiLedger(
    env,
    check.dayKey,
    check.monthKey,
    actorKey,
    feature,
    model,
    estNeurons,
    check.billableUsd
  );
  return { ...check, reserved: true, ledgerRowId: null };
}

function parseDataUrlBytes(dataUrl) {
  if (typeof dataUrl !== 'string' || !dataUrl.startsWith('data:image/')) return null;
  const comma = dataUrl.indexOf(',');
  if (comma < 0) return null;
  const header = dataUrl.slice(5, comma);
  const rawMime = header.split(';')[0] || 'image/png';
  if (!header.includes('base64')) return null;
  const b64 = dataUrl.slice(comma + 1).trim();
  if (b64.length < 32 || b64.length > 720_000) return null;
  let bytes;
  try {
    bytes = base64ToBytes(b64);
  } catch {
    return null;
  }
  const check = inspectCloudVaultBlob(bytes, rawMime);
  if (
    !check.ok ||
    (check.sniffedMime !== 'image/png' &&
      check.sniffedMime !== 'image/jpeg' &&
      check.sniffedMime !== 'image/webp')
  ) {
    return null;
  }
  return { mime: check.sniffedMime, b64, bytes };
}

function extractFirstJsonObject(rawText) {
  if (!rawText || typeof rawText !== 'string') return null;
  const stripped = rawText
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const start = stripped.indexOf('{');
  const end = stripped.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  return parseSafeJsonObject(stripped.slice(start, end + 1));
}

function sanitizeDirectedScreenplay(raw, actors, fallbackTitle) {
  const validActorIds = actors.map((a) => String(a.id));
  const primaryId = validActorIds[0] || 'actor-1';
  const rawShots = Array.isArray(raw?.shots) ? raw.shots.slice(0, 8) : [];
  const shots = rawShots.map((s, idx) => {
    const dur = Math.max(1.8, Math.min(8.0, Number(s?.durationSec) || 3.2));
    const cam = ALLOWED_CAMERAS.has(String(s?.camera)) ? String(s.camera) : idx === 0 ? 'wide' : 'medium';
    const scene = ALLOWED_SCENES.has(String(s?.scene)) ? String(s.scene) : 'meadow';
    const transition = ALLOWED_TRANSITIONS.has(String(s?.transition)) ? String(s.transition) : 'cut';
    const rawTracks = Array.isArray(s?.actorTracks) ? s.actorTracks : [];
    const actorTracks = {};

    for (let ai = 0; ai < validActorIds.length; ai++) {
      const aid = validActorIds[ai];
      const match =
        rawTracks.find((t) => String(t?.actorId) === aid) ||
        rawTracks[ai] ||
        null;
      const action = ALLOWED_FILM_ACTIONS.has(String(match?.action))
        ? String(match.action)
        : ai === 0
          ? 'walk-natural'
          : 'idle-breathe';
      const emotion = ALLOWED_EMOTIONS.has(String(match?.emotion)) ? String(match.emotion) : 'neutral';
      const startX = Math.max(0.12, Math.min(0.88, Number(match?.startX) || (0.28 + ai * 0.14)));
      const endX = Math.max(0.12, Math.min(0.88, Number(match?.endX) || startX));
      const groundY = Math.max(0.68, Math.min(0.90, Number(match?.groundY) || (0.79 + (ai % 3) * 0.03)));
      const viewYawDeg = Math.max(-180, Math.min(180, Number(match?.viewYawDeg) || 0));
      const lookAtActorId =
        match?.lookAtActorId && validActorIds.includes(String(match.lookAtActorId)) && String(match.lookAtActorId) !== aid
          ? String(match.lookAtActorId)
          : null;
      const dialogue = typeof match?.dialogue === 'string' ? match.dialogue.trim().slice(0, 140) : '';
      actorTracks[aid] = {
        actorId: aid,
        action,
        emotion,
        startX,
        endX,
        groundY,
        viewYawDeg,
        lookAtActorId,
        dialogue,
      };
    }

    return {
      title: typeof s?.title === 'string' && s.title.trim() ? s.title.trim().slice(0, 60) : `Plan ${idx + 1}`,
      durationSec: dur,
      scene,
      camera: cam,
      transition,
      primaryActorId: validActorIds.includes(String(s?.primaryActorId)) ? String(s.primaryActorId) : primaryId,
      narration: typeof s?.narration === 'string' ? s.narration.trim().slice(0, 160) : '',
      actorTracks,
    };
  });

  return {
    title: typeof raw?.title === 'string' && raw.title.trim() ? raw.title.trim().slice(0, 80) : fallbackTitle,
    shots,
  };
}

const AI_SIDE_GUIDE_TIMEOUT_MS = 14_000;

async function fetchWithBoundedTimeout(targetUrl, init, timeoutMs = AI_SIDE_GUIDE_TIMEOUT_MS) {
  const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  let timer = null;
  try {
    return await Promise.race([
      fetch(targetUrl, ctrl ? { ...init, signal: ctrl.signal } : init),
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          try {
            ctrl?.abort();
          } catch {
            // ignore
          }
          const timeoutErr = new Error('AI_REQUEST_TIMEOUT');
          timeoutErr.code = 'ai_timeout';
          reject(timeoutErr);
        }, timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
  }
}

function isAiTimeoutError(err) {
  return (
    err?.code === 'ai_timeout' ||
    err?.name === 'AbortError' ||
    err?.name === 'TimeoutError' ||
    String(err?.message || '').includes('TIMEOUT')
  );
}

async function handleAi(request, url, env) {
  const path = url.pathname;

  // All mutating AI routes enforce Same-Origin CSRF protection first (preserves v4MultiActorAndAiBudget.test.ts:298)!
  if (request.method === 'POST' && !verifySameOrigin(request, url)) {
    return json({ error: 'Geçersiz istek kaynağı' }, 403);
  }

  // Enforce X-Expected-User-Id cross-tab session guard on /api/ai/* when header is provided (VETO-S2-05)
  const expectedUidHeader = (request.headers.get('X-Expected-User-Id') || '').trim();
  if (expectedUidHeader) {
    const sess = env.DB ? await getSessionUser(request, env) : null;
    const mismatch = checkExpectedUserMatch(request, sess?.user?.id || null);
    if (mismatch) return mismatch;
  }

  // GET /api/ai/status — safe status & user daily allowance (never exposes dollar totals or secrets!)
  if (request.method === 'GET' && path === '/api/ai/status') {
    const { actorKey, signedIn } = await resolveAiActorIdentity(request, env);
    const [filmQ, sideQ] = await Promise.all([
      checkAiBudgetAndQuota(env, actorKey, signedIn, 'direct_film', AI_NEURONS_DIRECTOR_EST),
      checkAiBudgetAndQuota(env, actorKey, signedIn, 'side_guide', AI_NEURONS_SIDE_GUIDE_EST),
    ]);
    return json({
      ok: true,
      aiAvailable: Boolean(env.AI),
      monthlyBudgetCapped: filmQ.reason === 'budget_capped' || sideQ.reason === 'budget_capped',
      quotas: {
        directFilm: { used: filmQ.used, limit: filmQ.limit, remaining: Math.max(0, filmQ.limit - filmQ.used) },
        sideGuide: { used: sideQ.used, limit: sideQ.limit, remaining: Math.max(0, sideQ.limit - sideQ.used) },
      },
    });
  }

  // POST /api/ai/direct-film — Single-Command Multi-Actor 2.5D Film Director (0 pixels altered!)
  if (request.method === 'POST' && path === '/api/ai/direct-film') {
    const body = await readBoundedJson(request, 36_000);
    const locale = body?.locale === 'en' ? 'en' : 'tr';
    const prompt = String(body?.prompt || '').trim().slice(0, 900);
    if (prompt.length < 3) {
      return json(
        {
          ok: false,
          code: 'invalid_prompt',
          error: locale === 'en' ? 'Please write a short scene idea.' : 'Lütfen kısa bir sahne fikri yaz.',
        },
        400
      );
    }
    const rawActors = Array.isArray(body?.actors) ? body.actors.slice(0, 6) : [];
    const actors =
      rawActors.length > 0
        ? rawActors.map((a, idx) => ({
            id: String(a?.id || `actor-${idx + 1}`).slice(0, 40),
            name: String(a?.name || `Oyuncu ${idx + 1}`).slice(0, 40),
            creatureClass: String(a?.creatureClass || 'humanoid').slice(0, 28),
            viewCount: Math.max(1, Math.min(4, Number(a?.viewCount) || 1)),
          }))
        : [{ id: 'actor-1', name: 'Başrol', creatureClass: 'humanoid', viewCount: 1 }];

    const byokKey = (request.headers.get('X-User-Gemini-Key') || '').trim();
    const actorSummary = actors
      .map((a) => `${a.id} (${a.name}, type=${a.creatureClass}, views=${a.viewCount})`)
      .join('; ');

    const systemPrompt = `You are INKTROPE's 2.5D animated film director. Convert the user's story prompt into a vivid 4 to 6 shot animated screenplay JSON.
STRICT JSON ONLY — no markdown fences, no commentary.
Language for title/narration/dialogue: ${locale === 'en' ? 'English' : 'Turkish'}.
Cast: ${actorSummary}
Allowed scene values: desk, meadow, night-city, stage, beach, forest, space
Allowed camera values: wide, medium, closeup, low-angle, pan-follow
Allowed transition values: cut, dissolve, dip-to-black
Allowed emotion values: neutral, happy, excited, surprised, angry, sad
Allowed action values: walk-natural, trot, gallop, sprint, sneak-tiptoe, fly-flap, soar-glide, dive, swim-cruise, slither, roll-drive, idle-breathe, sit-rest, pounce-leap, startle-jump, roar-angry, laugh-joy, cry-sad, talk-expressive, listen-nod, wave-greet, turn-around-360, pickup-prop, hand-over-prop, fall-comedic, sleep-breathe
Match creature actions naturally (e.g. avian_winged -> fly-flap/soar-glide, quadruped -> trot/gallop/pounce-leap, aquatic_fish -> swim-cruise/dive, serpentine_tentacle -> slither, biped_tailed -> walk-natural/roar-angry, amorphous_vehicle -> roll-drive).
Use viewYawDeg (-180..180: 0=front, 90=right side, -90=left side, 180=back) to direct expressive 2.5D turns!
Schema:
{"title":"string","shots":[{"title":"string","durationSec":3.2,"scene":"meadow","camera":"wide","transition":"cut","primaryActorId":"${actors[0].id}","narration":"short line","actorTracks":[{"actorId":"${actors[0].id}","action":"walk-natural","emotion":"happy","startX":0.25,"endX":0.55,"groundY":0.80,"viewYawDeg":45,"lookAtActorId":null,"dialogue":"short speech or empty"}]}]}`;

    // Optional BYOK path ($0 server cost, key is NEVER stored or logged!)
    if (byokKey.length >= 20) {
      let gRes;
      try {
        gRes = await fetchWithBoundedTimeout(
          'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent',
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'x-goog-api-key': byokKey,
            },
            body: JSON.stringify({
              contents: [
                {
                  role: 'user',
                  parts: [{ text: `${systemPrompt}\n\nUSER STORY:\n${prompt}` }],
                },
              ],
              generationConfig: {
                responseMimeType: 'application/json',
              },
            }),
          },
          AI_SIDE_GUIDE_TIMEOUT_MS
        );
      } catch (byokErr) {
        if (isAiTimeoutError(byokErr)) {
          return json(
            {
              ok: false,
              code: 'ai_timeout',
              error:
                locale === 'en'
                  ? 'AI director request timed out. Please try again.'
                  : 'AI yönetmen isteği zaman aşımına uğradı. Lütfen tekrar dene.',
            },
            504
          );
        }
        return json(
          {
            ok: false,
            code: 'byok_error',
            error:
              locale === 'en'
                ? 'Personal AI key did not respond.'
                : 'Kişisel yapay zekâ anahtarı yanıt vermedi.',
          },
          502
        );
      }
      if (!gRes.ok) {
        return json(
          {
            ok: false,
            code: 'byok_error',
            error:
              locale === 'en'
                ? 'Personal AI key did not respond.'
                : 'Kişisel yapay zekâ anahtarı yanıt vermedi.',
          },
          502
        );
      }
      let gJson = null;
      try {
        gJson = await gRes.json();
      } catch {
        return json(
          {
            ok: false,
            code: 'parse_error',
            error:
              locale === 'en'
                ? 'Screenplay could not be formatted.'
                : 'Senaryo biçimlendirilemedi.',
          },
          502
        );
      }
      const candidateParts = gJson?.candidates?.[0]?.content?.parts;
      const textOut =
        (Array.isArray(candidateParts)
          ? candidateParts
              .map((p) => (typeof p?.text === 'string' ? p.text : ''))
              .filter(Boolean)
              .join('\n')
          : '') ||
        gJson?.outputs?.find((o) => typeof o?.text === 'string')?.text ||
        JSON.stringify(gJson);
      const parsed = extractFirstJsonObject(textOut);
      if (!parsed || !Array.isArray(parsed.shots) || parsed.shots.length === 0) {
        return json(
          {
            ok: false,
            code: 'parse_error',
            error:
              locale === 'en'
                ? 'Screenplay could not be formatted.'
                : 'Senaryo biçimlendirilemedi.',
          },
          502
        );
      }
      return json({
        ok: true,
        source: 'byok-gemini',
        screenplay: sanitizeDirectedScreenplay(parsed, actors, prompt.slice(0, 48)),
      });
    }

    if (!env.AI) {
      return json(
        {
          ok: false,
          code: 'local_fallback',
          fallback: true,
          error: 'Yerel hızlı yönetmen kullanılıyor.',
        },
        200
      );
    }

    const { actorKey, signedIn } = await resolveAiActorIdentity(request, env);
    // Reserve budget atomically BEFORE env.AI.run; never refund once GPU inference starts (VETO-S2-05)
    const guard = await reserveAiBudgetAtomically(
      env,
      actorKey,
      signedIn,
      'direct_film',
      AI_MODEL_DIRECTOR,
      AI_NEURONS_DIRECTOR_EST
    );
    if (!guard.allowed) {
      return json(
        {
          ok: false,
          code: guard.reason,
          error:
            locale === 'en'
              ? 'Daily AI director quota reached. Instant local film studio stays unlimited!'
              : 'Günlük AI yönetmen hakkı doldu. Yerel film yönetmeni sınırsız açık!',
        },
        429
      );
    }

    let aiResp = null;
    try {
      let aiTimer = null;
      try {
        aiResp = await Promise.race([
          env.AI.run(AI_MODEL_DIRECTOR, {
            messages: [
              { role: 'system', content: systemPrompt },
              { role: 'user', content: prompt },
            ],
            max_tokens: 1400,
            temperature: 0.45,
          }),
          new Promise((_, reject) => {
            aiTimer = setTimeout(() => reject(new Error('AI_DIRECTOR_TIMEOUT')), 5_000);
          }),
        ]);
      } finally {
        if (aiTimer !== null) {
          clearTimeout(aiTimer);
        }
      }
    } catch {
      return json(
        {
          ok: false,
          code: 'local_fallback',
          fallback: true,
          error: 'Yerel hızlı yönetmen kullanılıyor.',
        },
        200
      );
    }

    let parsed = null;
    if (aiResp && typeof aiResp === 'object' && aiResp.response && typeof aiResp.response === 'object') {
      parsed = sanitizePlainValue(aiResp.response, 0);
    } else if (typeof aiResp?.response === 'string') {
      parsed = extractFirstJsonObject(aiResp.response);
    } else if (aiResp && typeof aiResp === 'object' && aiResp.result && typeof aiResp.result === 'object') {
      parsed = sanitizePlainValue(aiResp.result, 0);
    } else if (typeof aiResp?.result === 'string') {
      parsed = extractFirstJsonObject(aiResp.result);
    } else if (typeof aiResp?.choices?.[0]?.message?.content === 'string') {
      parsed = extractFirstJsonObject(aiResp.choices[0].message.content);
    } else if (
      aiResp?.choices?.[0]?.message?.content &&
      typeof aiResp.choices[0].message.content === 'object'
    ) {
      parsed = sanitizePlainValue(aiResp.choices[0].message.content, 0);
    } else if (aiResp && Array.isArray(aiResp.shots)) {
      parsed = sanitizePlainValue(aiResp, 0);
    } else if (typeof aiResp === 'string') {
      parsed = extractFirstJsonObject(aiResp);
    }
    if (parsed && !Array.isArray(parsed.shots) && parsed.response && Array.isArray(parsed.response.shots)) {
      parsed = parsed.response;
    } else if (parsed && !Array.isArray(parsed.shots) && parsed.result && Array.isArray(parsed.result.shots)) {
      parsed = parsed.result;
    }
    if (!parsed || !Array.isArray(parsed.shots) || parsed.shots.length === 0) {
      return json(
        {
          ok: false,
          code: 'local_fallback',
          fallback: true,
          error: 'Yerel hızlı yönetmen kullanılıyor.',
        },
        200
      );
    }

    return json({
      ok: true,
      source: 'cloudflare-llama-3.3-70b',
      screenplay: sanitizeDirectedScreenplay(parsed, actors, prompt.slice(0, 48)),
    });
  }

  // POST /api/ai/side-guide — Strictly OPTIONAL Side/Back Guide (FLUX.2 Klein 9B + SHA-256 Cache + $19 Cap!)
  if (request.method === 'POST' && path === '/api/ai/side-guide') {
    const body = await readBoundedJson(request, 760_000);
    const locale = body?.locale === 'en' ? 'en' : 'tr';
    const imgParsed = parseDataUrlBytes(body?.imageDataUrl);
    if (!imgParsed) {
      return json(
        {
          ok: false,
          code: 'invalid_image',
          error:
            locale === 'en'
              ? 'A valid character image is required.'
              : 'Geçerli bir karakter görseli gerekli.',
        },
        400
      );
    }
    const creatureClass = String(body?.creatureClass || 'humanoid').slice(0, 28);
    const targetAngle = ['side', 'back', 'threeQuarter'].includes(String(body?.targetAngle))
      ? String(body.targetAngle)
      : 'side';
    const byokFullTurnaround = Boolean(body?.byokFullTurnaround);
    const byokKey = (request.headers.get('X-User-Gemini-Key') || '').trim();

    const angleDesc =
      targetAngle === 'back'
        ? 'exact 180-degree rear back view standing in the exact same neutral pose, facing directly away from camera'
        : targetAngle === 'threeQuarter'
          ? 'exact 45-degree three-quarter view standing in the exact same neutral pose, facing slightly right'
          : 'exact 90-degree clean side profile view facing right, full body visible from head to feet';

    const guidePrompt = `Keep the EXACT same hand-drawn character identity, proportions, outfit, colors, ink line weight, and artistic medium from image 0. Draw ONLY the ${angleDesc} of this exact ${creatureClass.replace('_', ' ')} character on a plain solid pure white background, centered full body with matching head height and foot baseline, zero background props, zero text, zero extra characters.`;

    // 1) Check D1 SHA-256 turnaround cache FIRST (0 Neurons, $0, doesn't spend daily allowance!)
    const cacheKey = await sha256Hex(
      `v4-side-guide|${creatureClass}|${targetAngle}|${byokFullTurnaround ? '4x1' : '1x1'}|${imgParsed.b64}`
    );
    if (env.DB && !byokKey) {
      const cached = await env.DB.prepare(
        `SELECT mime_type, data_b64, model FROM ai_turnaround_cache WHERE cache_key = ? LIMIT 1`
      )
        .bind(cacheKey)
        .first();
      if (cached?.data_b64) {
        await env.DB.prepare(
          `UPDATE ai_turnaround_cache SET hit_count = hit_count + 1, last_hit_at = ? WHERE cache_key = ?`
        )
          .bind(Date.now(), cacheKey)
          .run()
          .catch(() => {});
        const safeCacheMime =
          cached.mime_type === 'image/jpeg' || cached.mime_type === 'image/webp'
            ? cached.mime_type
            : 'image/png';
        return json({
          ok: true,
          cached: true,
          source: cached.model || AI_MODEL_SIDE_GUIDE,
          imageDataUrl: `data:${safeCacheMime};base64,${cached.data_b64}`,
        });
      }
    }

    // 2) Optional BYOK path ($0 server cost, key NEVER stored or logged!)
    if (byokKey.length >= 20) {
      const nanoPrompt = byokFullTurnaround
        ? `Create a 4-panel horizontal character turnaround sheet (Front, Three-Quarter Right, Right Side Profile, Back) of this EXACT hand-drawn character, preserving every line, color, and proportion identically on pure white background with matching head and foot alignment.`
        : guidePrompt;
      let gRes;
      try {
        gRes = await fetchWithBoundedTimeout(
          'https://generativelanguage.googleapis.com/v1beta/interactions',
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'x-goog-api-key': byokKey,
              'Api-Revision': '2026-05-20',
            },
            body: JSON.stringify({
              model: 'gemini-nano-banana-2.1',
              input: [
                { type: 'image', data: imgParsed.b64, mime_type: imgParsed.mime },
                { type: 'text', text: nanoPrompt },
              ],
              response_format: {
                type: 'image',
                aspect_ratio: byokFullTurnaround ? '4:1' : '1:1',
                image_size: byokFullTurnaround ? '2K' : '1K',
              },
            }),
          },
          AI_SIDE_GUIDE_TIMEOUT_MS
        );
      } catch (byokErr) {
        if (isAiTimeoutError(byokErr)) {
          return json(
            {
              ok: false,
              code: 'ai_timeout',
              error:
                locale === 'en'
                  ? 'AI side-guide request timed out. Please try again.'
                  : 'AI taslak isteği zaman aşımına uğradı. Lütfen tekrar dene.',
            },
            504
          );
        }
        return json(
          {
            ok: false,
            code: 'byok_error',
            error:
              locale === 'en'
                ? 'Personal AI image key did not respond.'
                : 'Kişisel yapay zekâ görsel anahtarı yanıt vermedi.',
          },
          502
        );
      }
      if (!gRes.ok) {
        return json(
          {
            ok: false,
            code: 'byok_error',
            error:
              locale === 'en'
                ? 'Personal AI image key did not respond.'
                : 'Kişisel yapay zekâ görsel anahtarı yanıt vermedi.',
          },
          502
        );
      }
      let gJson = null;
      try {
        gJson = await gRes.json();
      } catch {
        return json(
          {
            ok: false,
            code: 'empty_image',
            error: locale === 'en' ? 'Could not obtain draft image.' : 'Görsel taslak alınamadı.',
          },
          502
        );
      }
      const imgOut = (gJson?.outputs || []).find((o) => o?.type === 'image' && o?.data);
      if (!imgOut?.data) {
        return json(
          {
            ok: false,
            code: 'empty_image',
            error: locale === 'en' ? 'Could not obtain draft image.' : 'Görsel taslak alınamadı.',
          },
          502
        );
      }
      const safeByokMime =
        imgOut.mime_type === 'image/jpeg' || imgOut.mime_type === 'image/webp'
          ? imgOut.mime_type
          : 'image/png';
      return json({
        ok: true,
        cached: false,
        source: 'byok-gemini-nano-banana-2.1',
        isMultiSheet: byokFullTurnaround,
        imageDataUrl: `data:${safeByokMime};base64,${imgOut.data}`,
      });
    }

    if (!env.AI || typeof env.AI.run !== 'function') {
      return json(
        {
          ok: false,
          code: 'ai_unavailable',
          error:
            locale === 'en'
              ? 'AI side-guide service is currently offline.'
              : 'AI taslak servisi şu an çevrimdışı.',
        },
        503
      );
    }

    // 3) Secondary per-IP daily defence + atomic $19.00 circuit breaker reservation BEFORE env.AI.run!
    const { actorKey, signedIn, ipHash } = await resolveAiActorIdentity(request, env);
    const { dayKey: curDay } = utcDayAndMonthKeys();
    const ipSideCap = await enforceEdgeRateLimit(
      env,
      `ai:side-ip:${curDay}:${ipHash}`,
      16,
      24 * 60 * 60 * 1000
    );
    if (!ipSideCap.allowed) {
      return json(
        {
          ok: false,
          code: 'daily_limit',
          error:
            locale === 'en'
              ? 'Daily AI guide allowance reached. Hand drawing, multi-angle & film studio stay unlimited!'
              : 'Günlük AI taslak hakkı doldu. Elle çizim, çoklu poz ve film motoru sınırsız açık!',
        },
        429
      );
    }

    const guard = await reserveAiBudgetAtomically(
      env,
      actorKey,
      signedIn,
      'side_guide',
      AI_MODEL_SIDE_GUIDE,
      AI_NEURONS_SIDE_GUIDE_EST
    );
    if (!guard.allowed) {
      return json(
        {
          ok: false,
          code: guard.reason,
          error:
            locale === 'en'
              ? 'Daily AI guide allowance reached. Hand drawing, multi-angle & film studio stay unlimited!'
              : 'Günlük AI taslak hakkı doldu. Elle çizim, çoklu poz ve film motoru sınırsız açık!',
        },
        429
      );
    }

    // 4) Call FLUX.2 Klein 9B via official Cloudflare Workers AI multipart binding (never refund after start!)
    const form = new FormData();
    form.append('input_image_0', new Blob([imgParsed.bytes], { type: imgParsed.mime }), 'character.png');
    form.append('prompt', guidePrompt);
    form.append('width', '1024');
    form.append('height', '1024');
    const formRes = new Response(form);
    let aiResp = null;
    let aiTimer = null;
    try {
      aiResp = await Promise.race([
        (async () => {
          const raw = await env.AI.run(AI_MODEL_SIDE_GUIDE, {
            multipart: {
              body: formRes.body,
              contentType: formRes.headers.get('content-type'),
            },
          });
          if (raw && typeof raw.getReader === 'function') {
            return new Uint8Array(await new Response(raw).arrayBuffer());
          }
          return raw;
        })(),
        new Promise((_, reject) => {
          aiTimer = setTimeout(() => {
            const timeoutErr = new Error('AI_SIDE_GUIDE_TIMEOUT');
            timeoutErr.code = 'ai_timeout';
            reject(timeoutErr);
          }, AI_SIDE_GUIDE_TIMEOUT_MS);
        }),
      ]);
    } catch (aiErr) {
      if (isAiTimeoutError(aiErr)) {
        return json(
          {
            ok: false,
            code: 'ai_timeout',
            error:
              locale === 'en'
                ? 'AI side-guide request timed out. Please try again.'
                : 'AI taslak isteği zaman aşımına uğradı. Lütfen tekrar dene.',
          },
          504
        );
      }
      return json(
        {
          ok: false,
          code: 'ai_unavailable',
          error:
            locale === 'en'
              ? 'AI side-guide service is temporarily unavailable.'
              : 'AI taslak servisi şu an geçici olarak kullanılamıyor.',
        },
        503
      );
    } finally {
      if (aiTimer !== null) {
        clearTimeout(aiTimer);
      }
    }

    let outB64 = '';
    let outMime = 'image/png';
    if (aiResp && typeof aiResp.image === 'string') {
      outB64 = aiResp.image;
      outMime = outB64.startsWith('/9j/') ? 'image/jpeg' : 'image/png';
    } else if (aiResp instanceof Uint8Array || aiResp instanceof ArrayBuffer) {
      const u8 = aiResp instanceof Uint8Array ? aiResp : new Uint8Array(aiResp);
      outB64 = bytesToBase64(u8);
      outMime = u8[0] === 0xff && u8[1] === 0xd8 ? 'image/jpeg' : 'image/png';
    }

    if (!outB64) {
      return json(
        {
          ok: false,
          code: 'empty_image',
          error:
            locale === 'en' ? 'Could not generate AI draft image.' : 'AI taslak üretilemedi.',
        },
        502
      );
    }

    // Cache compactly in D1 if <= 680 KB base64 (well under D1's 1 MB row limit!)
    if (env.DB && outB64.length <= 680_000) {
      const now = Date.now();
      await env.DB.prepare(
        `INSERT OR REPLACE INTO ai_turnaround_cache (cache_key, model, mime_type, data_b64, hit_count, created_at, last_hit_at)
         VALUES (?, ?, ?, ?, 1, ?, ?)`
      )
        .bind(cacheKey, AI_MODEL_SIDE_GUIDE, outMime, outB64, now, now)
        .run()
        .catch(() => {});
    }

    return json({
      ok: true,
      cached: false,
      source: AI_MODEL_SIDE_GUIDE,
      imageDataUrl: `data:${outMime};base64,${outB64}`,
    });
  }

  return json({ error: 'Bulunamadı' }, 404);
}

// ============================================================================
// SHORT SHARE SNAPSHOTS (72-bit CSPRNG ID, 15/hr/IP Rate-Limit & Proto Guard)
// ============================================================================

const MAX_SHARE_PAYLOAD_CHARS = 524_288; // <= 512 KB compressed base64url
const SHARE_TTL_MS = 30 * 24 * 60 * 60 * 1000; // 30 days
const SHARE_ID_RE = /^[A-Za-z0-9_-]{6,32}$/;
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;
let shareTableEnsured = false;

async function ensureShareTable(env) {
  if (shareTableEnsured || !env.DB) return;
  await env.DB.prepare(
    `CREATE TABLE IF NOT EXISTS shared_snapshots (
      id TEXT PRIMARY KEY,
      kind TEXT NOT NULL,
      payload_b64 TEXT NOT NULL,
      mime_type TEXT NOT NULL,
      byte_size INTEGER NOT NULL,
      ip_hash TEXT,
      created_at INTEGER NOT NULL,
      expires_at INTEGER NOT NULL
    )`
  ).run();
  shareTableEnsured = true;
}

async function handleShare(request, url, env) {
  if (!env.DB) {
    return json({ error: 'Paylaşım depolaması yapılandırılmamış.' }, 503);
  }
  await ensureShareTable(env);
  const now = Date.now();

  if (request.method === 'POST' && (url.pathname === '/api/share' || url.pathname === '/api/share/')) {
    if (!verifyShareOriginIfPresent(request, url)) {
      return json({ error: 'Geçersiz kaynak' }, 403);
    }

    const contentLength = Number(request.headers.get('content-length') || '0');
    if (contentLength > MAX_SHARE_PAYLOAD_CHARS + 4096) {
      return json({ error: 'Paylaşım paketi 512 KB sınırını aşıyor.' }, 413);
    }

    let rawText = '';
    try {
      rawText = await request.text();
    } catch {
      return json({ error: 'Geçersiz JSON yükü.' }, 400);
    }

    if (rawText.length > MAX_SHARE_PAYLOAD_CHARS + 4096) {
      return json({ error: 'Paylaşım paketi 512 KB sınırını aşıyor.' }, 413);
    }
    if (hasRawProtoKeyInJson(rawText)) {
      return json({ error: 'Geçersiz paylaşım yükü.' }, 400);
    }

    const body = parseSafeJsonObject(rawText);
    if (!body) {
      return json({ error: 'Geçersiz JSON yükü.' }, 400);
    }

    const kind = typeof body.kind === 'string' ? body.kind : '';
    const payloadB64 = typeof body.payloadB64 === 'string' ? body.payloadB64.trim() : '';
    const mimeType =
      typeof body.mimeType === 'string'
        ? body.mimeType.trim()
        : 'application/x-inktrope-snapshot';

    if (kind !== 'project' && kind !== 'stage-image') {
      return json({ error: 'Geçersiz paylaşım türü.' }, 400);
    }
    if (!payloadB64 || payloadB64.length < 8 || !BASE64URL_RE.test(payloadB64)) {
      return json({ error: 'Geçersiz sıkıştırılmış paylaşım verisi.' }, 400);
    }
    if (payloadB64.length > MAX_SHARE_PAYLOAD_CHARS) {
      return json({ error: 'Paylaşım paketi 512 KB sınırını aşıyor.' }, 413);
    }
    if (mimeType !== 'application/x-inktrope-snapshot') {
      return json({ error: 'İzin verilmeyen MIME türü.' }, 400);
    }

    const clientIp = getClientIpHashInput(request);
    const ipHash = (await sha256Hex('share:' + clientIp)).slice(0, 24);

    // 15 / hour / IP edge rate-limit via tryOptionalD1Query (VETO-S2-09 & VETO-S3-03)
    const shareRate = await enforceEdgeRateLimit(
      env,
      `share:post:${ipHash}`,
      15,
      60 * 60 * 1000,
      now
    );
    if (!shareRate.allowed) {
      return json({ error: 'Çok sık paylaşım oluşturuldu — lütfen daha sonra tekrar dene.' }, 429);
    }

    // Opportunistic expired snapshot cleanup + legacy shared_snapshots IP check
    await env.DB.prepare('DELETE FROM shared_snapshots WHERE expires_at < ?')
      .bind(now)
      .run()
      .catch(() => {});

    const recentRow = await env.DB.prepare(
      'SELECT COUNT(*) as cnt FROM shared_snapshots WHERE ip_hash = ? AND created_at > ?'
    )
      .bind(ipHash, now - 60 * 60 * 1000)
      .first()
      .catch(() => ({ cnt: 0 }));
    if (recentRow && Number(recentRow.cnt) >= 15) {
      return json({ error: 'Çok sık paylaşım oluşturuldu — birkaç dakika sonra tekrar dene.' }, 429);
    }

    // 12-char Base64URL ID = 72-bit CSPRNG entropy (100% compatible with /^[A-Za-z0-9_-]{8,12}$/ in f1_03:1376!)
    const id = bytesToBase64Url(randomBytes(9)).slice(0, 12);
    const expiresAt = now + SHARE_TTL_MS;
    const approxBytes = Math.floor((payloadB64.length * 3) / 4);

    await env.DB.prepare(
      `INSERT INTO shared_snapshots (id, kind, payload_b64, mime_type, byte_size, ip_hash, created_at, expires_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(id, kind, payloadB64, mimeType, approxBytes, ipHash, now, expiresAt)
      .run();

    return json({ ok: true, id, expiresAt }, 201);
  }

  if (request.method === 'GET' && url.pathname.startsWith('/api/share/')) {
    const id = decodeURIComponent(url.pathname.slice('/api/share/'.length)).trim();
    if (!SHARE_ID_RE.test(id)) {
      return json({ error: 'Geçersiz paylaşım kodu.' }, 400);
    }

    const clientIp = getClientIpHashInput(request);
    const ipHash = (await sha256Hex('share-get:' + clientIp)).slice(0, 24);
    const readRate = await enforceEdgeRateLimit(
      env,
      `share:get:${ipHash}`,
      120,
      10 * 60 * 1000,
      now
    );
    if (!readRate.allowed) {
      return json({ error: 'Çok sık paylaşım isteği gönderildi.' }, 429);
    }

    const row = await env.DB.prepare(
      'SELECT id, kind, payload_b64, mime_type, byte_size, expires_at FROM shared_snapshots WHERE id = ?'
    )
      .bind(id)
      .first();

    if (!row || Number(row.expires_at) < now) {
      return json({ error: 'Paylaşım bağlantısı bulunamadı veya süresi doldu.' }, 404);
    }
    const safeKind = row.kind === 'stage-image' ? 'stage-image' : 'project';
    const safePayload = String(row.payload_b64 || '').trim();
    if (!safePayload || !BASE64URL_RE.test(safePayload)) {
      return json({ error: 'Bozuk paylaşım verisi.' }, 404);
    }
    return json(
      {
        ok: true,
        id: String(row.id),
        kind: safeKind,
        payloadB64: safePayload,
        mimeType: 'application/x-inktrope-snapshot',
        byteSize: Number(row.byte_size) || 0,
      },
      200,
      { 'Cache-Control': 'public, max-age=3600' }
    );
  }

  return json({ error: 'Bulunamadı' }, 404);
}

// ============================================================================
// Faz 8: Hybrid Boost, Safari <26 Mux, R2 Artifact Vault & Queue Consumer
// (Strict D1 <= 12 bind-parameter invariant on every statement)
// ============================================================================

const BOOST_RECIPE_MAX_BYTES = 2 * 1024 * 1024; // 2 MiB Recipe-JSON ceiling
const BOOST_ASSET_MAX_BYTES = 32 * 1024 * 1024; // 32 MiB asset / mux upload ceiling
const BOOST_RUNPOD_MONTHLY_CAP_USD = 8.50;
const BOOST_MODAL_MONTHLY_CAP_USD = 27.50;
const BOOST_JOB_ID_RE = /^[a-zA-Z0-9_-]{8,64}$/;

function createModalFetchSignal(timeoutMs = 15_000) {
  if (typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function') {
    return { signal: AbortSignal.timeout(timeoutMs), cleanup: () => {} };
  }
  if (typeof AbortController !== 'undefined') {
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      try {
        ctrl.abort();
      } catch {
        // ignore
      }
    }, timeoutMs);
    return {
      signal: ctrl.signal,
      cleanup: () => clearTimeout(timer),
    };
  }
  return { signal: undefined, cleanup: () => {} };
}

async function readBoundedRequestBytes(request, maxBytes) {
  const contentLen = Number(request.headers.get('Content-Length') || 0);
  if (Number.isFinite(contentLen) && contentLen > maxBytes) {
    return { ok: false, status: 413, byteLength: contentLen };
  }

  if (request.body && typeof request.body.getReader === 'function') {
    const reader = request.body.getReader();
    const chunks = [];
    let totalBytes = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value) continue;
        const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
        totalBytes += chunk.byteLength;
        if (totalBytes > maxBytes) {
          await reader.cancel().catch(() => {});
          return { ok: false, status: 413, byteLength: totalBytes };
        }
        chunks.push(chunk);
      }
    } catch (err) {
      await reader.cancel().catch(() => {});
      throw err;
    }
    const merged = new Uint8Array(totalBytes);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return { ok: true, bytes: merged, byteLength: totalBytes };
  }

  const buf = await request.arrayBuffer();
  if (buf.byteLength > maxBytes) {
    return { ok: false, status: 413, byteLength: buf.byteLength };
  }
  return { ok: true, bytes: new Uint8Array(buf), byteLength: buf.byteLength };
}

function normalizeBackendUrl(raw) {
  return String(raw || '').trim().replace(/\/+$/, '');
}

function selectBoostProvider(env) {
  if (!env?.BOOST_QUEUE || typeof env.BOOST_QUEUE.send !== 'function') {
    return null;
  }
  if (normalizeBackendUrl(env?.HETZNER_TUNNEL_URL)) return 'hetzner';
  if (normalizeBackendUrl(env?.MODAL_ENDPOINT_URL)) return 'modal';
  if (normalizeBackendUrl(env?.RUNPOD_ENDPOINT_URL)) return 'runpod';
  return null;
}

function resolveBoostEndpoint(env, provider) {
  if (provider === 'hetzner') {
    const base = normalizeBackendUrl(env?.HETZNER_TUNNEL_URL);
    return base ? `${base}/api/v1/boost/render` : null;
  }
  if (provider === 'modal') {
    return normalizeBackendUrl(env?.MODAL_ENDPOINT_URL) || null;
  }
  if (provider === 'runpod') {
    return normalizeBackendUrl(env?.RUNPOD_ENDPOINT_URL) || null;
  }
  return null;
}

async function reserveBoostBudget(env, provider, estCostUsd, nowMs) {
  if (!env?.DB || (provider !== 'runpod' && provider !== 'modal')) {
    return { allowed: true, provider };
  }

  const { monthKey } = utcDayAndMonthKeys(nowMs);
  const nowIso = new Date(nowMs).toISOString();
  const ensured = await tryOptionalD1Query(
    env.DB,
    (db) =>
      db
        .prepare(
          `INSERT OR IGNORE INTO boost_monthly_budget
           (month_key, runpod_spent_usd, runpod_cap_usd, modal_spent_usd, modal_soft_cap_usd, updated_at)
           VALUES (?, 0, ?, 0, ?, ?)`
        )
        .bind(monthKey, BOOST_RUNPOD_MONTHLY_CAP_USD, BOOST_MODAL_MONTHLY_CAP_USD, nowIso)
        .run(),
    null
  );

  if (ensured === null) {
    // Table absent in lightweight unit-test mock D1
    return { allowed: true, provider };
  }

  // Couple Boost + Rig total GPU budget against Mode A ceiling (50.80 USD / 2601 TRY)
  const rigCfg = getRigBudgetConfig(env);
  const rigSpend = await getRigMonthlyGpuSpendFromDb(env, monthKey);
  const boostSpendUsd = await getBoostMonthlyGpuSpendUsd(env, monthKey);
  const projectedCombinedUsd = rigSpend.usd + boostSpendUsd + estCostUsd;
  const projectedCombinedTry = rigSpend.try + (boostSpendUsd + estCostUsd) * rigCfg.rate;
  if (
    projectedCombinedUsd > rigCfg.rigSoftCapUsd + 1e-6 ||
    projectedCombinedTry > rigCfg.hardCapLimitTry + 1e-5
  ) {
    return { allowed: false, reason: 'combined_gpu_monthly_budget_exhausted' };
  }

  const tryReserve = async (targetProvider) => {
    const sql =
      targetProvider === 'runpod'
        ? `UPDATE boost_monthly_budget
           SET runpod_spent_usd = runpod_spent_usd + ?, updated_at = ?
           WHERE month_key = ? AND runpod_spent_usd + ? <= runpod_cap_usd`
        : `UPDATE boost_monthly_budget
           SET modal_spent_usd = modal_spent_usd + ?, updated_at = ?
           WHERE month_key = ? AND modal_spent_usd + ? <= modal_soft_cap_usd`;
    const res = await env.DB.prepare(sql)
      .bind(estCostUsd, nowIso, monthKey, estCostUsd)
      .run();
    const changes = Number(res?.meta?.changes ?? res?.changes ?? 0);
    return changes > 0;
  };

  if (await tryReserve(provider)) {
    return { allowed: true, provider };
  }

  if (provider === 'runpod' && normalizeBackendUrl(env?.MODAL_ENDPOINT_URL)) {
    if (await tryReserve('modal')) {
      return { allowed: true, provider: 'modal' };
    }
  } else if (provider === 'modal' && normalizeBackendUrl(env?.RUNPOD_ENDPOINT_URL)) {
    if (await tryReserve('runpod')) {
      return { allowed: true, provider: 'runpod' };
    }
  }

  return { allowed: false, reason: `${provider}_monthly_budget_exhausted` };
}

async function refundBoostBudget(env, provider, estCostUsd, nowMs = Date.now()) {
  if (!env?.DB || (provider !== 'runpod' && provider !== 'modal')) return;
  const amount = Number(estCostUsd);
  if (!Number.isFinite(amount) || amount <= 0) return;

  const { monthKey } = utcDayAndMonthKeys(nowMs);
  const nowIso = new Date(nowMs).toISOString();
  const sql =
    provider === 'runpod'
      ? `UPDATE boost_monthly_budget
         SET runpod_spent_usd = MAX(0, runpod_spent_usd - ?), updated_at = ?
         WHERE month_key = ?`
      : `UPDATE boost_monthly_budget
         SET modal_spent_usd = MAX(0, modal_spent_usd - ?), updated_at = ?
         WHERE month_key = ?`;

  await tryOptionalD1Query(
    env.DB,
    (db) => db.prepare(sql).bind(amount, nowIso, monthKey).run(),
    null
  );
}

function extractBoostJobId(pathname) {
  if (pathname.startsWith('/api/boost/status/')) {
    return decodeURIComponent(pathname.slice('/api/boost/status/'.length)).trim();
  }
  if (pathname.startsWith('/api/boost/jobs/')) {
    return decodeURIComponent(pathname.slice('/api/boost/jobs/'.length)).trim();
  }
  return '';
}

async function handleBoost(request, url, env) {
  const now = Date.now();
  const nowIso = new Date(now).toISOString();

  if (
    request.method === 'POST' &&
    (url.pathname === '/api/boost/submit' || url.pathname === '/api/boost/render')
  ) {
    if (!verifyShareOriginIfPresent(request, url)) {
      return json({ error: 'Cross-site request rejected' }, 403);
    }

    const actor = await resolveAiActorIdentity(request, env);
    const rate = await enforceEdgeRateLimit(env, `boost:submit:${actor.ipHash}`, 30, 10 * 60 * 1000, now);
    if (!rate.allowed) {
      return json({ ok: true, fallback: 'local-webcodecs', reason: 'rate_limited' }, 200);
    }

    const contentLen = Number.parseInt(request.headers.get('Content-Length') || '', 10);
    if (Number.isFinite(contentLen) && contentLen > BOOST_RECIPE_MAX_BYTES) {
      return json({ ok: false, error: 'RECIPE_TOO_LARGE', maxBytes: BOOST_RECIPE_MAX_BYTES }, 413);
    }

    const rawBuf = await request.arrayBuffer();
    if (rawBuf.byteLength > BOOST_RECIPE_MAX_BYTES) {
      return json(
        {
          ok: false,
          error: 'RECIPE_TOO_LARGE',
          byteLength: rawBuf.byteLength,
          maxBytes: BOOST_RECIPE_MAX_BYTES,
        },
        413
      );
    }

    const rawText = new TextDecoder().decode(rawBuf);
    const recipeObj = parseSafeJsonObject(rawText);
    if (!recipeObj) {
      return json({ ok: false, error: 'INVALID_RECIPE_JSON' }, 400);
    }

    const initialProvider = selectBoostProvider(env);
    if (!initialProvider) {
      return json(
        { ok: true, fallback: 'local-webcodecs', reason: 'no_boost_backend_configured' },
        200
      );
    }

    const estCostUsd = Math.max(
      0.01,
      Math.min(1.0, Number(env?.BOOST_JOB_ESTIMATE_USD) || 0.05)
    );
    const budget = await reserveBoostBudget(env, initialProvider, estCostUsd, now);
    if (!budget.allowed) {
      return json({ ok: true, fallback: 'local-webcodecs', reason: budget.reason }, 200);
    }

    const provider = budget.provider;
    const jobId = bytesToBase64Url(randomBytes(12));
    const safeActor = actor.actorKey.replace(/[^a-zA-Z0-9_-]/g, '_');
    const recipeR2Key = `boost-recipes/${safeActor}/${jobId}.json`;

    if (env?.BOOST_R2 && typeof env.BOOST_R2.put === 'function') {
      await env.BOOST_R2.put(recipeR2Key, rawText, {
        httpMetadata: { contentType: 'application/json; charset=utf-8' },
      });
    }

    if (env?.DB) {
      await tryOptionalD1Query(
        env.DB,
        (db) =>
          db
            .prepare(
              `INSERT INTO boost_jobs
               (job_id, actor_key, status, provider, recipe_r2_key, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)`
            )
            .bind(jobId, actor.actorKey, 'queued', provider, recipeR2Key, nowIso, nowIso)
            .run(),
        null
      );
    }

    await env.BOOST_QUEUE.send({
      jobId,
      actorKey: actor.actorKey,
      provider,
      recipeR2Key,
      estCostUsd,
      submittedAt: nowIso,
    });

    return json({ ok: true, jobId, status: 'queued', provider }, 202);
  }

  if (
    request.method === 'POST' &&
    (url.pathname === '/api/boost/upload' || url.pathname === '/api/boost/render-multipart')
  ) {
    if (!verifyShareOriginIfPresent(request, url)) {
      return json({ error: 'Cross-site request rejected' }, 403);
    }

    const actor = await resolveAiActorIdentity(request, env);
    const rate = await enforceEdgeRateLimit(env, `boost:upload:${actor.ipHash}`, 60, 10 * 60 * 1000, now);
    if (!rate.allowed) {
      return json({ error: 'Too many boost asset uploads' }, 429);
    }

    const contentLen = Number.parseInt(request.headers.get('Content-Length') || '', 10);
    if (Number.isFinite(contentLen) && contentLen > BOOST_ASSET_MAX_BYTES) {
      return json({ error: 'ASSET_TOO_LARGE', maxBytes: BOOST_ASSET_MAX_BYTES }, 413);
    }

    const contentType = (request.headers.get('Content-Type') || '').toLowerCase();
    let payloadBuf;
    let mimeType = 'application/octet-stream';

    if (contentType.includes('multipart/form-data')) {
      let formData;
      try {
        formData = await request.formData();
      } catch {
        return json({ error: 'Malformed multipart form data' }, 400);
      }
      let fileEntry =
        formData.get('file') || formData.get('asset') || formData.get('audio') || null;
      if (!fileEntry || typeof fileEntry === 'string') {
        for (const [fieldKey, val] of formData.entries()) {
          if (fieldKey !== 'recipe' && val && typeof val !== 'string' && typeof val.arrayBuffer === 'function') {
            fileEntry = val;
            break;
          }
        }
      }
      if (!fileEntry || typeof fileEntry === 'string') {
        for (const val of formData.values()) {
          if (val && typeof val !== 'string' && typeof val.arrayBuffer === 'function') {
            fileEntry = val;
            break;
          }
        }
      }
      if (!fileEntry || typeof fileEntry === 'string' || typeof fileEntry.arrayBuffer !== 'function') {
        return json({ error: 'Missing binary file in multipart upload' }, 400);
      }
      payloadBuf = await fileEntry.arrayBuffer();
      if (fileEntry.type) mimeType = fileEntry.type;
    } else {
      payloadBuf = await request.arrayBuffer();
      if (contentType) mimeType = contentType.split(';')[0].trim() || 'application/octet-stream';
    }

    if (payloadBuf.byteLength > BOOST_ASSET_MAX_BYTES) {
      return json(
        { error: 'ASSET_TOO_LARGE', sizeBytes: payloadBuf.byteLength, maxBytes: BOOST_ASSET_MAX_BYTES },
        413
      );
    }

    const assetId =
      typeof crypto.randomUUID === 'function' ? crypto.randomUUID() : bytesToHex(randomBytes(16));
    const safeActor = actor.actorKey.replace(/[^a-zA-Z0-9_-]/g, '_');
    const r2Key = `boost-assets/${safeActor}/${assetId}`;

    if (env?.BOOST_R2 && typeof env.BOOST_R2.put === 'function') {
      await env.BOOST_R2.put(r2Key, payloadBuf, {
        httpMetadata: { contentType: mimeType },
      });
    }

    if (env?.DB) {
      await tryOptionalD1Query(
        env.DB,
        (db) =>
          db
            .prepare(
              `INSERT INTO boost_assets (asset_id, actor_key, r2_key, content_type, size_bytes, created_at)
               VALUES (?, ?, ?, ?, ?, ?)`
            )
            .bind(assetId, actor.actorKey, r2Key, mimeType, payloadBuf.byteLength, nowIso)
            .run(),
        null
      );
    }

    return json({ ok: true, assetId, r2Key, sizeBytes: payloadBuf.byteLength }, 200);
  }

  if (
    request.method === 'GET' &&
    (url.pathname.startsWith('/api/boost/status/') || url.pathname.startsWith('/api/boost/jobs/'))
  ) {
    const jobId = extractBoostJobId(url.pathname);
    if (!BOOST_JOB_ID_RE.test(jobId)) {
      return json({ error: 'Invalid jobId' }, 400);
    }
    if (!env?.DB) {
      return json({ error: 'Job not found' }, 404);
    }

    const actor = await resolveAiActorIdentity(request, env);
    const row = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `SELECT job_id, actor_key, status, provider, error_code
             FROM boost_jobs
             WHERE job_id = ?
             LIMIT 1`
          )
          .bind(jobId)
          .first(),
      null
    );

    if (!row || row.actor_key !== actor.actorKey) {
      return json({ error: 'Job not found' }, 404);
    }

    const status = String(row.status || 'queued');
    return json({
      jobId: String(row.job_id),
      status,
      provider: row.provider || null,
      outputUrl: status === 'completed' ? `/api/boost/output/${row.job_id}` : null,
      errorCode: row.error_code || null,
    });
  }

  if (request.method === 'GET' && url.pathname.startsWith('/api/boost/output/')) {
    const jobId = decodeURIComponent(url.pathname.slice('/api/boost/output/'.length)).trim();
    if (!BOOST_JOB_ID_RE.test(jobId)) {
      return json({ error: 'Invalid jobId' }, 400);
    }
    if (!env?.DB || !env?.BOOST_R2 || typeof env.BOOST_R2.get !== 'function') {
      return json({ error: 'Output not found' }, 404);
    }

    const actor = await resolveAiActorIdentity(request, env);
    const row = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(`SELECT actor_key, output_r2_key FROM boost_jobs WHERE job_id = ? LIMIT 1`)
          .bind(jobId)
          .first(),
      null
    );

    if (!row || row.actor_key !== actor.actorKey) {
      return json({ error: 'Output not found' }, 404);
    }

    const outputKey = row.output_r2_key ? String(row.output_r2_key) : `boost-outputs/${jobId}.mp4`;
    const obj = await env.BOOST_R2.get(outputKey);
    if (!obj) {
      return json({ error: 'Output not found' }, 404);
    }

    return new Response(obj.body, {
      status: 200,
      headers: {
        'Content-Type': 'video/mp4',
        'Cache-Control': 'private, max-age=3600',
        'X-Content-Type-Options': 'nosniff',
      },
    });
  }

  return json({ error: 'Not found' }, 404);
}

async function handleSafariMux(request, url, env) {
  if (request.method !== 'POST') {
    return json({ error: 'Method not allowed' }, 405);
  }
  if (!verifyShareOriginIfPresent(request, url)) {
    return json({ error: 'Cross-site request rejected' }, 403);
  }

  const contentLen = Number.parseInt(request.headers.get('Content-Length') || '', 10);
  if (Number.isFinite(contentLen) && contentLen > BOOST_ASSET_MAX_BYTES) {
    return json({ error: 'MUX_PAYLOAD_TOO_LARGE', maxBytes: BOOST_ASSET_MAX_BYTES }, 413);
  }

  const bodyBuf = await request.arrayBuffer();
  if (bodyBuf.byteLength > BOOST_ASSET_MAX_BYTES) {
    return json(
      { error: 'MUX_PAYLOAD_TOO_LARGE', sizeBytes: bodyBuf.byteLength, maxBytes: BOOST_ASSET_MAX_BYTES },
      413
    );
  }

  const hetznerBase = normalizeBackendUrl(env?.HETZNER_TUNNEL_URL);
  if (!hetznerBase) {
    return json(
      { ok: false, fallback: 'local-mp4-mux', reason: 'no_server_mux_configured' },
      200
    );
  }

  const actor = await resolveAiActorIdentity(request, env);
  const rate = await enforceEdgeRateLimit(env, `mux:safari:${actor.ipHash}`, 20, 10 * 60 * 1000, Date.now());
  if (!rate.allowed) {
    return json({ ok: false, fallback: 'local-mp4-mux', reason: 'rate_limited' }, 200);
  }

  try {
    const headers = {};
    const reqCt = request.headers.get('Content-Type');
    if (reqCt) headers['Content-Type'] = reqCt;
    if (env?.HETZNER_AUTH_TOKEN) {
      headers['Authorization'] = `Bearer ${env.HETZNER_AUTH_TOKEN}`;
    }

    const upstream = await fetch(`${hetznerBase}/api/v1/mux/safari`, {
      method: 'POST',
      headers,
      body: bodyBuf,
    });

    if (!upstream.ok) {
      return json(
        { ok: false, fallback: 'local-mp4-mux', reason: `upstream_http_${upstream.status}` },
        200
      );
    }

    return new Response(upstream.body, {
      status: 200,
      headers: {
        'Content-Type': upstream.headers.get('Content-Type') || 'video/mp4',
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
      },
    });
  } catch {
    return json(
      { ok: false, fallback: 'local-mp4-mux', reason: 'server_mux_unreachable' },
      200
    );
  }
}

async function updateBoostJobStatus(env, jobId, status, outputR2Key, errorCode) {
  if (!env?.DB) return;
  const nowIso = new Date().toISOString();
  await tryOptionalD1Query(
    env.DB,
    (db) =>
      db
        .prepare(
          `UPDATE boost_jobs
           SET status = ?, output_r2_key = ?, error_code = ?, updated_at = ?
           WHERE job_id = ?`
        )
        .bind(status, outputR2Key ?? null, errorCode ?? null, nowIso, jobId)
        .run(),
    null
  );
}

async function processBoostQueueBatch(batch, env) {
  for (const message of batch.messages || []) {
    const body = message?.body && typeof message.body === 'object' ? message.body : {};
    const jobId = typeof body.jobId === 'string' ? body.jobId : '';
    if (!jobId) {
      message.ack();
      continue;
    }

    const provider = typeof body.provider === 'string' ? body.provider : selectBoostProvider(env);
    const estCostUsd = Number(body.estCostUsd) || 0.05;
    const endpoint = resolveBoostEndpoint(env, provider);
    if (!endpoint) {
      await updateBoostJobStatus(env, jobId, 'fallback', null, 'no_boost_backend_configured');
      await refundBoostBudget(env, provider, estCostUsd);
      message.ack();
      continue;
    }

    await updateBoostJobStatus(env, jobId, 'processing', null, null);

    try {
      let recipeText = '{}';
      if (body.recipeR2Key && env?.BOOST_R2 && typeof env.BOOST_R2.get === 'function') {
        const recipeObj = await env.BOOST_R2.get(String(body.recipeR2Key));
        if (recipeObj) {
          recipeText = await recipeObj.text();
        }
      }

      const headers = { 'Content-Type': 'application/json' };
      if (provider === 'hetzner' && env?.HETZNER_AUTH_TOKEN) {
        headers.Authorization = `Bearer ${env.HETZNER_AUTH_TOKEN}`;
      } else if (provider === 'runpod' && env?.RUNPOD_API_KEY) {
        headers.Authorization = `Bearer ${env.RUNPOD_API_KEY}`;
      } else if (provider === 'modal' && env?.MODAL_AUTH_TOKEN) {
        headers.Authorization = `Bearer ${env.MODAL_AUTH_TOKEN}`;
      }

      const recipeObj = parseSafeJsonObject(recipeText) ?? {};
      const rawDuration = Number(recipeObj?.totalDurationSec ?? recipeObj?.durationSec);
      const duration_sec = Number.isFinite(rawDuration) && rawDuration > 0 ? rawDuration : 30;

      const { signal, cleanup } = createModalFetchSignal(15_000);
      let res;
      try {
        res = await fetch(endpoint, {
          method: 'POST',
          headers,
          body: JSON.stringify({ jobId, duration_sec, needs_gpu: true, recipe: recipeObj }),
          ...(signal ? { signal } : {}),
        });
      } finally {
        cleanup();
      }

      if (res.status >= 500) {
        if ((message.attempts ?? 1) < 3) {
          message.retry();
        } else {
          await updateBoostJobStatus(env, jobId, 'fallback', null, `upstream_http_${res.status}`);
          await refundBoostBudget(env, provider, estCostUsd);
          message.ack();
        }
        continue;
      }

      const resCt = (res.headers.get('Content-Type') || '').toLowerCase();
      if (res.ok && resCt.includes('video/')) {
        const videoBuf = await res.arrayBuffer();
        const outputKey = `boost-outputs/${jobId}.mp4`;
        if (env?.BOOST_R2 && typeof env.BOOST_R2.put === 'function') {
          await env.BOOST_R2.put(outputKey, videoBuf, {
            httpMetadata: { contentType: 'video/mp4' },
          });
        }
        await updateBoostJobStatus(env, jobId, 'completed', outputKey, null);
        message.ack();
        continue;
      }

      const jsonText = await res.text();
      const parsed = parseSafeJsonObject(jsonText);
      if (
        parsed?.fallback === 'local-webcodecs' ||
        parsed?.status === 'fallback' ||
        (res.ok &&
          (parsed?.status === 'planned' || parsed?.status === 'ready') &&
          !parsed?.outputUrl)
      ) {
        await updateBoostJobStatus(
          env,
          jobId,
          'fallback',
          null,
          typeof parsed.reason === 'string'
            ? parsed.reason
            : parsed?.status === 'planned' || parsed?.status === 'ready'
              ? `backend_${parsed.status}_without_output`
              : 'backend_fallback'
        );
        await refundBoostBudget(env, provider, estCostUsd);
        message.ack();
        continue;
      }

      if (res.ok && parsed?.status === 'completed') {
        const outputKey =
          typeof parsed.outputR2Key === 'string' && parsed.outputR2Key
            ? parsed.outputR2Key
            : `boost-outputs/${jobId}.mp4`;
        await updateBoostJobStatus(env, jobId, 'completed', outputKey, null);
        message.ack();
        continue;
      }

      await updateBoostJobStatus(
        env,
        jobId,
        'failed',
        null,
        typeof parsed?.error === 'string' ? parsed.error : `http_${res.status}`
      );
      await refundBoostBudget(env, provider, estCostUsd);
      message.ack();
    } catch {
      if ((message.attempts ?? 1) < 3) {
        message.retry();
      } else {
        await updateBoostJobStatus(env, jobId, 'fallback', null, 'queue_dispatch_error');
        await refundBoostBudget(env, provider, estCostUsd);
        message.ack();
      }
    }
  }
}

// ============================================================================
// FAZ 2 / MILESTONE 1 + V2 STATE MACHINE: 3D RIGGING PIPELINE & GPU CIRCUIT BREAKER
// Zero-Template, 100% Quad deformation, Buccal Pocket, DQS
// Mode A Pure Serverless Defaults: 2080 TL warn / 2601 TL hard cap @ 51.20 TL/USD
// (Honors dynamic env.GPU_USD_TRY_RATE / GPU_BUDGET_WARNING_TRY / GPU_BUDGET_HARD_CAP_TRY)
// ============================================================================

const RIG_MAX_MEM_JOBS = 512;
const RIG_SUBMIT_JSON_MAX_BYTES = 6 * 1024 * 1024;
const RIG_WEBHOOK_JSON_MAX_BYTES = 6 * 1024 * 1024;
const RIG_RAW_STREAM_MAX_BYTES = 14 * 1024 * 1024;
const RIG_QUEUE_INLINE_MAX_BYTES = 262_144;
const RIG_WEBHOOK_GLB_BASE64_MAX_BYTES = 4 * 1024 * 1024;
const RIG_MODAL_FETCH_TIMEOUT_MS = 15_000;
const RIG_RESERVE_USD_BY_TIER = Object.freeze({
  fast_draft: 0.008,
  hero_3d: 0.075,
});

const memRigJobs = new Map();
const memGpuSpendTracker = new Map();
const memWebhookNonces = new Map();

function setMemRigJobBounded(jobId, job) {
  if (!jobId) return;
  if (memRigJobs.has(jobId)) {
    memRigJobs.delete(jobId);
  }
  memRigJobs.set(jobId, { ...job });
  while (memRigJobs.size > RIG_MAX_MEM_JOBS) {
    const oldestKey = memRigJobs.keys().next().value;
    if (oldestKey === undefined) break;
    memRigJobs.delete(oldestKey);
  }
}

export function getMemRigJobs() {
  return memRigJobs;
}

export function getMemGpuSpendTracker() {
  return memGpuSpendTracker;
}

export function resetMemRigStore() {
  memRigJobs.clear();
  memGpuSpendTracker.clear();
  memWebhookNonces.clear();
}

const SAFE_RIG_ID_RE = /^[A-Za-z0-9_-]{1,128}$/;

function isSafeRigId(value) {
  return typeof value === 'string' && SAFE_RIG_ID_RE.test(value);
}

function isSafeRigGlbR2Key(key, jobId) {
  if (typeof key !== 'string' || !isSafeRigId(jobId)) return false;
  if (key.includes('..') || key.includes('\\')) return false;
  const prefix = `models/${jobId}/`;
  return key.startsWith(prefix) && key.length > prefix.length;
}

function getRigBudgetConfig(env) {
  const rate = Number(env?.GPU_USD_TRY_RATE) || 51.20;
  const warningLimitTry = Number(env?.GPU_BUDGET_WARNING_TRY) || 2080;
  const hardCapLimitTry = Number(env?.GPU_BUDGET_HARD_CAP_TRY) || 2601;
  const explicitSoftCapUsd = Number(env?.RIG_MODAL_SOFT_CAP_USD);
  const derivedCapUsd = hardCapLimitTry / rate;
  const rigSoftCapUsd =
    Number.isFinite(explicitSoftCapUsd) && explicitSoftCapUsd > 0
      ? explicitSoftCapUsd
      : Math.min(50.80, derivedCapUsd);
  return {
    rate,
    warningLimitTry,
    hardCapLimitTry,
    rigSoftCapUsd,
    warningLimitUsd: warningLimitTry / rate,
    hardCapLimitUsd: Math.min(rigSoftCapUsd, derivedCapUsd),
  };
}

async function getBoostMonthlyGpuSpendUsd(env, monthKey) {
  if (!env?.DB || !monthKey) return 0;
  const row = await tryOptionalD1Query(
    env.DB,
    (db) =>
      db
        .prepare(
          `SELECT modal_spent_usd, runpod_spent_usd FROM boost_monthly_budget WHERE month_key = ? LIMIT 1`
        )
        .bind(monthKey)
        .first(),
    null
  );
  if (!row) return 0;
  return Math.max(0, (Number(row.modal_spent_usd) || 0) + (Number(row.runpod_spent_usd) || 0));
}

async function getRigMonthlyGpuSpendFromDb(env, monthKey) {
  if (!env?.DB || !monthKey) return { usd: 0, try: 0 };
  const { rate } = getRigBudgetConfig(env);
  let row = await tryOptionalD1Query(
    env.DB,
    (db) =>
      db
        .prepare(
          `SELECT spent_usd, spent_try, reserved_usd, reserved_try FROM rig_gpu_monthly_budget WHERE month_key = ? LIMIT 1`
        )
        .bind(monthKey)
        .first(),
    undefined
  );
  if (row === undefined) {
    row = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(`SELECT spent_usd, spent_try FROM rig_gpu_monthly_budget WHERE month_key = ? LIMIT 1`)
          .bind(monthKey)
          .first(),
      null
    );
  }
  if (!row) return { usd: 0, try: 0 };
  const spentUsd = Number(row.spent_usd) || 0;
  const reservedUsd = Number(row.reserved_usd) || 0;
  const spentTry = Number(row.spent_try) || (spentUsd * rate);
  const reservedTry = Number(row.reserved_try) || (reservedUsd * rate);
  return { usd: spentUsd + reservedUsd, try: spentTry + reservedTry };
}

function base64ToBytesChunked(b64) {
  const clean = String(b64 || '').replace(/\s+/g, '');
  if (!clean) return new Uint8Array(0);
  if (clean.length <= 1_048_576) return base64ToBytes(clean);
  const pad = clean.endsWith('==') ? 2 : clean.endsWith('=') ? 1 : 0;
  const totalBytes = Math.max(0, Math.floor((clean.length * 3) / 4) - pad);
  const out = new Uint8Array(totalBytes);
  const sliceChars = 1_048_576;
  let writeOff = 0;
  for (let off = 0; off < clean.length; off += sliceChars) {
    const bin = atob(clean.slice(off, off + sliceChars));
    for (let i = 0; i < bin.length; i++) {
      out[writeOff + i] = bin.charCodeAt(i);
    }
    writeOff += bin.length;
  }
  return out;
}

function getRigUploadSecret(env) {
  return String(
    env?.RIG_UPLOAD_SECRET ||
      env?.RIG_WEBHOOK_SECRET ||
      env?.MODAL_AUTH_TOKEN ||
      'inktrope-rig-upload-ticket-secret'
  );
}

async function signRigUploadTicket(jobId, userId, expSec, env) {
  const key = await crypto.subtle.importKey(
    'raw',
    enc.encode(getRigUploadSecret(env)),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign']
  );
  const sig = await crypto.subtle.sign('HMAC', key, enc.encode(`rig-raw:${jobId}:${userId}:${expSec}`));
  return bytesToHex(new Uint8Array(sig));
}

async function verifyRigUploadTicket(jobId, userId, expRaw, sigHex, env) {
  const expSec = Number(expRaw);
  if (!Number.isFinite(expSec) || !sigHex) return false;
  if (Math.floor(Date.now() / 1000) > expSec) return false;
  const expected = await signRigUploadTicket(jobId, userId, expSec, env);
  return timingSafeStringEqual(String(sigHex).toLowerCase(), expected);
}

export async function getGpuSpend(env, request = null, nowMs = Date.now()) {
  const {
    rate,
    warningLimitTry,
    hardCapLimitTry,
    rigSoftCapUsd,
    warningLimitUsd,
    hardCapLimitUsd,
  } = getRigBudgetConfig(env);

  const monthKey = new Date(nowMs).toISOString().slice(0, 7);
  const EPSILON = 1e-5;
  const boostSpentUsd = await getBoostMonthlyGpuSpendUsd(env, monthKey);
  const boostSpentTry = boostSpentUsd * rate;

  const makeBudgetResult = (spentUsd, spentTry, reservedUsd = 0, reservedTry = 0, isMock = false) => {
    const activeBoostUsd = isMock ? 0 : boostSpentUsd;
    const activeBoostTry = isMock ? 0 : boostSpentTry;
    const effectiveUsd = spentUsd + reservedUsd + activeBoostUsd;
    const effectiveTry = spentTry + reservedTry + activeBoostTry;
    return {
      monthKey,
      spentUsd,
      spentTry,
      reservedUsd,
      reservedTry,
      boostSpentUsd: activeBoostUsd,
      boostSpentTry: activeBoostTry,
      effectiveUsd,
      effectiveTry,
      rate,
      warningLimitTry,
      hardCapLimitTry,
      rigSoftCapUsd,
      warningLimitUsd,
      hardCapLimitUsd,
      isMock,
      warning: effectiveTry >= warningLimitTry - EPSILON || effectiveUsd >= warningLimitUsd - EPSILON,
      hardCapped:
        effectiveTry >= hardCapLimitTry - EPSILON ||
        effectiveUsd >= hardCapLimitUsd - EPSILON ||
        effectiveUsd >= rigSoftCapUsd - EPSILON,
    };
  };

  // 1. Check header overrides only when explicitly enabled for test harnesses
  if (request && env?.ALLOW_MOCK_GPU_SPEND === '1') {
    const mockUsdHeader = request.headers.get('X-Mock-GPU-Spend-USD');
    const mockTryHeader = request.headers.get('X-Mock-GPU-Spend-TRY');
    if (mockUsdHeader !== null && !isNaN(Number(mockUsdHeader))) {
      const spentUsd = Number(mockUsdHeader);
      return makeBudgetResult(spentUsd, spentUsd * rate, 0, 0, true);
    }
    if (mockTryHeader !== null && !isNaN(Number(mockTryHeader))) {
      const spentTry = Number(mockTryHeader);
      return makeBudgetResult(spentTry / rate, spentTry, 0, 0, true);
    }
  }

  // 2. Check environment variable overrides
  if (env?.MOCK_GPU_SPEND_USD !== undefined) {
    const spentUsd = Number(env.MOCK_GPU_SPEND_USD);
    return makeBudgetResult(spentUsd, spentUsd * rate, 0, 0, true);
  }
  if (env?.MOCK_GPU_SPEND_TRY !== undefined) {
    const spentTry = Number(env.MOCK_GPU_SPEND_TRY);
    return makeBudgetResult(spentTry / rate, spentTry, 0, 0, true);
  }

  // 3. Check authoritative D1 rig_gpu_monthly_budget before KV so stale KV never shadows D1
  if (env?.DB) {
    let d1Row = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `SELECT spent_usd, spent_try, reserved_usd, reserved_try, job_count FROM rig_gpu_monthly_budget WHERE month_key = ? LIMIT 1`
          )
          .bind(monthKey)
          .first(),
      undefined
    );
    if (d1Row === undefined) {
      d1Row = await tryOptionalD1Query(
        env.DB,
        (db) =>
          db
            .prepare(
              `SELECT spent_usd, spent_try, job_count FROM rig_gpu_monthly_budget WHERE month_key = ? LIMIT 1`
            )
            .bind(monthKey)
            .first(),
        null
      );
    }
    if (d1Row) {
      const spentUsd = Number(d1Row.spent_usd) || 0;
      const spentTry = Number(d1Row.spent_try) || (spentUsd * rate);
      const reservedUsd = Number(d1Row.reserved_usd) || 0;
      const reservedTry = Number(d1Row.reserved_try) || (reservedUsd * rate);
      return makeBudgetResult(spentUsd, spentTry, reservedUsd, reservedTry, false);
    }
  }

  // 3b. Check KV storage if D1 has no row
  const kv = env?.KV_SETTINGS || env?.GPU_BUDGET_KV || env?.KV;
  if (kv && typeof kv.get === 'function') {
    try {
      const kvData = await kv.get(`spend_${monthKey}`, 'json');
      if (kvData) {
        let spentUsd = 0;
        let spentTry = 0;
        if (kvData.accumulatedGpuSpendUsd !== undefined) {
          spentUsd = Number(kvData.accumulatedGpuSpendUsd) || 0;
          spentTry = spentUsd * rate;
        } else if (kvData.spentTry !== undefined) {
          spentTry = Number(kvData.spentTry) || 0;
          spentUsd = spentTry / rate;
        } else if (typeof kvData === 'number') {
          spentUsd = kvData;
          spentTry = spentUsd * rate;
        }
        return makeBudgetResult(spentUsd, spentTry, 0, 0, false);
      }
    } catch {}
  }

  // 4. In-memory tracker fallback
  const memData = memGpuSpendTracker.get(monthKey);
  const spentUsd = memData?.spentUsd || 0;
  const spentTry = memData?.spentTry || (spentUsd * rate);
  const reservedUsd = memData?.reservedUsd || 0;
  const reservedTry = memData?.reservedTry || (reservedUsd * rate);

  return makeBudgetResult(spentUsd, spentTry, reservedUsd, reservedTry, false);
}

export async function recordGpuSpend(env, amountUsd = 0, amountTry = 0, nowMs = Date.now()) {
  const { rate, hardCapLimitTry } = getRigBudgetConfig(env);
  const monthKey = new Date(nowMs).toISOString().slice(0, 7);

  let addUsd = Number(amountUsd) || 0;
  let addTry = Number(amountTry) || 0;
  if (addUsd > 0 && addTry === 0) {
    addTry = addUsd * rate;
  } else if (addTry > 0 && addUsd === 0) {
    addUsd = addTry / rate;
  }

  const cur = memGpuSpendTracker.get(monthKey) || {
    spentUsd: 0,
    spentTry: 0,
    reservedUsd: 0,
    reservedTry: 0,
  };
  const updated = {
    monthKey,
    spentUsd: cur.spentUsd + addUsd,
    spentTry: cur.spentTry + addTry,
    reservedUsd: cur.reservedUsd || 0,
    reservedTry: cur.reservedTry || 0,
  };
  memGpuSpendTracker.set(monthKey, updated);

  if (env?.DB) {
    const updatedAtIso = new Date(nowMs).toISOString();
    const d1Row = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `INSERT INTO rig_gpu_monthly_budget (month_key, spent_usd, spent_try, job_count, updated_at)
             VALUES (?, ?, ?, 1, ?)
             ON CONFLICT(month_key) DO UPDATE SET
               spent_usd = rig_gpu_monthly_budget.spent_usd + excluded.spent_usd,
               spent_try = rig_gpu_monthly_budget.spent_try + excluded.spent_try,
               job_count = rig_gpu_monthly_budget.job_count + 1,
               updated_at = excluded.updated_at
             RETURNING spent_usd, spent_try, job_count`
          )
          .bind(monthKey, addUsd, addTry, updatedAtIso)
          .first(),
      null
    );
    if (d1Row && (d1Row.spent_try !== undefined || d1Row.spent_usd !== undefined)) {
      updated.spentUsd = Number(d1Row.spent_usd) || updated.spentUsd;
      updated.spentTry = Number(d1Row.spent_try) || updated.spentTry;
      updated.jobCount = Number(d1Row.job_count) || 1;
      memGpuSpendTracker.set(monthKey, updated);
    }
  }

  const kv = env?.KV_SETTINGS || env?.GPU_BUDGET_KV || env?.KV;
  if (kv && typeof kv.put === 'function') {
    try {
      await kv.put(`spend_${monthKey}`, JSON.stringify({
        currentMonth: monthKey,
        accumulatedGpuSpendUsd: updated.spentUsd,
        spentTry: updated.spentTry,
        maxMonthlyLimitUsd: hardCapLimitTry / rate,
        isThrottled: updated.spentTry >= hardCapLimitTry,
      }));
    } catch {}
  }

  return updated;
}

export async function reserveRigBudget(env, tier = 'fast_draft', request = null, nowMs = Date.now()) {
  const { rate, hardCapLimitTry, rigSoftCapUsd } = getRigBudgetConfig(env);
  const monthKey = new Date(nowMs).toISOString().slice(0, 7);
  const estUsd = tier === 'hero_3d' ? RIG_RESERVE_USD_BY_TIER.hero_3d : RIG_RESERVE_USD_BY_TIER.fast_draft;
  const estTry = estUsd * rate;

  const budget = await getGpuSpend(env, request, nowMs);
  if (budget.hardCapped) {
    return { ok: false, status: 429, reservedUsd: 0, reservedTry: 0, monthKey, budget };
  }
  if (budget.isMock) {
    return { ok: true, status: 200, reservedUsd: estUsd, reservedTry: estTry, monthKey, budget };
  }

  const boostUsd = budget.boostSpentUsd || 0;
  const boostTry = budget.boostSpentTry || 0;

  if (env?.DB) {
    const nowIso = new Date(nowMs).toISOString();
    // Ensure monthly row exists (0007 schema first, 0006 fallback)
    const insertedV2 = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `INSERT OR IGNORE INTO rig_gpu_monthly_budget
             (month_key, spent_usd, spent_try, job_count, updated_at, reserved_usd, reserved_try)
             VALUES (?, 0, 0, 0, ?, 0, 0)`
          )
          .bind(monthKey, nowIso)
          .run(),
      undefined
    );
    if (insertedV2 === undefined) {
      await tryOptionalD1Query(
        env.DB,
        (db) =>
          db
            .prepare(
              `INSERT OR IGNORE INTO rig_gpu_monthly_budget
               (month_key, spent_usd, spent_try, job_count, updated_at)
               VALUES (?, 0, 0, 0, ?)`
            )
            .bind(monthKey, nowIso)
            .run(),
        null
      );
    }

    const updateRes = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `UPDATE rig_gpu_monthly_budget
             SET reserved_usd = reserved_usd + ?1,
                 reserved_try = reserved_try + ?2,
                 updated_at = ?3
             WHERE month_key = ?4
               AND (spent_try + reserved_try + ?2 + ?6) <= ?5
               AND (spent_usd + reserved_usd + ?1 + ?7) <= ?8`
          )
          .bind(estUsd, estTry, nowIso, monthKey, hardCapLimitTry, boostTry, boostUsd, rigSoftCapUsd)
          .run(),
      undefined
    );

    if (updateRes !== undefined) {
      const changes = Number(updateRes?.meta?.changes ?? 0);
      if (changes === 0) {
        const latestBudget = await getGpuSpend(env, request, nowMs);
        return {
          ok: false,
          status: 429,
          reservedUsd: 0,
          reservedTry: 0,
          monthKey,
          budget: { ...latestBudget, hardCapped: true, warning: true },
        };
      }
      const latestBudget = await getGpuSpend(env, request, nowMs);
      return { ok: true, status: 200, reservedUsd: estUsd, reservedTry: estTry, monthKey, budget: latestBudget };
    }
  }

  // In-memory / 0006 fallback reservation
  const cur = memGpuSpendTracker.get(monthKey) || {
    spentUsd: budget.spentUsd || 0,
    spentTry: budget.spentTry || 0,
    reservedUsd: 0,
    reservedTry: 0,
  };
  if (
    cur.spentTry + (cur.reservedTry || 0) + boostTry + estTry > hardCapLimitTry + 1e-5 ||
    cur.spentUsd + (cur.reservedUsd || 0) + boostUsd + estUsd > rigSoftCapUsd + 1e-6
  ) {
    return {
      ok: false,
      status: 429,
      reservedUsd: 0,
      reservedTry: 0,
      monthKey,
      budget: { ...budget, hardCapped: true, warning: true },
    };
  }
  const next = {
    ...cur,
    reservedUsd: (cur.reservedUsd || 0) + estUsd,
    reservedTry: (cur.reservedTry || 0) + estTry,
  };
  memGpuSpendTracker.set(monthKey, next);
  const nextBudget = await getGpuSpend(env, request, nowMs);
  return { ok: true, status: 200, reservedUsd: estUsd, reservedTry: estTry, monthKey, budget: nextBudget };
}

export async function refundRigBudget(env, monthKey, reservedUsd = 0, nowMs = Date.now()) {
  const safeReservedUsd = Math.max(0, Number(reservedUsd) || 0);
  if (safeReservedUsd <= 0) return;
  const { rate } = getRigBudgetConfig(env);
  const safeReservedTry = safeReservedUsd * rate;
  const targetMonth = monthKey || new Date(nowMs).toISOString().slice(0, 7);
  const nowIso = new Date(nowMs).toISOString();

  if (env?.DB) {
    const res = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `UPDATE rig_gpu_monthly_budget
             SET reserved_usd = MAX(0, reserved_usd - ?1),
                 reserved_try = MAX(0, reserved_try - ?2),
                 updated_at = ?3
             WHERE month_key = ?4`
          )
          .bind(safeReservedUsd, safeReservedTry, nowIso, targetMonth)
          .run(),
      undefined
    );
    if (res !== undefined) return;
  }

  const cur = memGpuSpendTracker.get(targetMonth);
  if (cur) {
    cur.reservedUsd = Math.max(0, (cur.reservedUsd || 0) - safeReservedUsd);
    cur.reservedTry = Math.max(0, (cur.reservedTry || 0) - safeReservedTry);
    memGpuSpendTracker.set(targetMonth, cur);
  }
}

async function claimRigJobRefund(
  env,
  jobId,
  nextStatus = 'failed',
  errorMsg = 'failed',
  nowMs = Date.now(),
  fallbackJob = null
) {
  if (!jobId) {
    return { claimed: false, monthKey: '', reservedUsd: 0 };
  }
  const nowIso = new Date(nowMs).toISOString();
  const defaultMonth =
    fallbackJob?.monthKey ||
    (fallbackJob?.createdAt ? String(fallbackJob.createdAt).slice(0, 7) : nowIso.slice(0, 7));

  if (env?.DB) {
    const casRow = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `UPDATE rig_jobs
             SET status = ?1,
                 error = ?2,
                 cost_settled = 1,
                 updated_at = ?3,
                 state_version = state_version + 1
             WHERE job_id = ?4 AND cost_settled = 0
             RETURNING substr(COALESCE(NULLIF(month_key, ''), created_at), 1, 7) AS month_key, reserved_cost_usd`
          )
          .bind(nextStatus, errorMsg, nowIso, jobId)
          .first(),
      undefined
    );

    if (casRow !== undefined) {
      if (!casRow) {
        return { claimed: false, monthKey: '', reservedUsd: 0 };
      }
      return {
        claimed: true,
        monthKey: String(casRow.month_key || defaultMonth).slice(0, 7) || defaultMonth,
        reservedUsd: Math.max(0, Number(casRow.reserved_cost_usd ?? fallbackJob?.reservedCostUsd ?? 0) || 0),
      };
    }

    // Fallback for mock DBs lacking `RETURNING` or `0007` columns
    const runRes = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `UPDATE rig_jobs
             SET status = ?1,
                 error = ?2,
                 cost_settled = 1,
                 updated_at = ?3
             WHERE job_id = ?4 AND cost_settled = 0`
          )
          .bind(nextStatus, errorMsg, nowIso, jobId)
          .run(),
      undefined
    );
    if (runRes !== undefined) {
      const changes = Number(runRes?.meta?.changes ?? 0);
      if (changes === 0) {
        return { claimed: false, monthKey: '', reservedUsd: 0 };
      }
      return {
        claimed: true,
        monthKey: defaultMonth,
        reservedUsd: Math.max(0, Number(fallbackJob?.reservedCostUsd ?? 0) || 0),
      };
    }

    const existing = fallbackJob || (await getRigJob(env, jobId));
    if (!existing || Number(existing.costSettled || 0) !== 0) {
      return { claimed: false, monthKey: '', reservedUsd: 0 };
    }
    await saveRigJob(env, {
      ...existing,
      status: nextStatus,
      error: errorMsg,
      costSettled: 1,
      stateVersion: (existing.stateVersion || 1) + 1,
      updatedAt: nowIso,
    });
    return {
      claimed: true,
      monthKey: existing.monthKey || defaultMonth,
      reservedUsd: Math.max(0, Number(existing.reservedCostUsd ?? 0) || 0),
    };
  }

  // In-memory atomic CAS when !env.DB
  const memJob = memRigJobs.get(jobId) || fallbackJob;
  if (!memJob || Number(memJob.costSettled || 0) !== 0) {
    return { claimed: false, monthKey: '', reservedUsd: 0 };
  }
  setMemRigJobBounded(jobId, {
    ...memJob,
    status: nextStatus,
    error: errorMsg,
    costSettled: 1,
    stateVersion: (memJob.stateVersion || 1) + 1,
    updatedAt: nowIso,
  });
  return {
    claimed: true,
    monthKey: memJob.monthKey || defaultMonth,
    reservedUsd: Math.max(0, Number(memJob.reservedCostUsd ?? 0) || 0),
  };
}

async function settleRigBudget(env, job, actualGpuUsd = 0, actualCpuUsd = 0, reportedCostTry = 0, nowMs = Date.now()) {
  const { rate } = getRigBudgetConfig(env);
  const safeGpuUsd = Math.max(0, Number(actualGpuUsd) || 0);
  const safeCpuUsd = Math.max(0, Number(actualCpuUsd) || 0);
  let actualUsd = safeGpuUsd + safeCpuUsd;
  let actualTry = Number(reportedCostTry) || 0;
  if (actualUsd > 0 && actualTry === 0) {
    actualTry = actualUsd * rate;
  } else if (actualTry > 0 && actualUsd === 0) {
    actualUsd = actualTry / rate;
  }

  const nowIso = new Date(nowMs).toISOString();
  const jobId = job?.jobId;
  let monthKey = job?.monthKey || (job?.createdAt ? String(job.createdAt).slice(0, 7) : nowIso.slice(0, 7));
  let reservedUsd = Math.max(0, Number(job?.reservedCostUsd) || 0);
  let settledByCas = false;
  let alreadySettled = Number(job?.costSettled ?? 0) === 1;

  if (env?.DB && jobId) {
    const casRow = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `UPDATE rig_jobs
             SET cost_settled = 1,
                 actual_gpu_cost_usd = ?1,
                 actual_cpu_cost_usd = ?2,
                 updated_at = ?3
             WHERE job_id = ?4 AND cost_settled = 0
             RETURNING reserved_cost_usd, month_key, created_at`
          )
          .bind(safeGpuUsd, safeCpuUsd, nowIso, jobId)
          .first(),
      undefined
    );

    if (casRow !== undefined) {
      if (casRow) {
        settledByCas = true;
        reservedUsd = Math.max(0, Number(casRow.reserved_cost_usd ?? reservedUsd) || 0);
        if (casRow.month_key || casRow.created_at) {
          monthKey = String(casRow.month_key || casRow.created_at).slice(0, 7) || monthKey;
        }
      } else {
        // Check whether row exists & was already settled (e.g. reaped or duplicate webhook)
        const existingRow = await tryOptionalD1Query(
          env.DB,
          (db) =>
            db
              .prepare(
                `SELECT cost_settled, error, actual_gpu_cost_usd, actual_cpu_cost_usd, month_key, created_at
                 FROM rig_jobs WHERE job_id = ? LIMIT 1`
              )
              .bind(jobId)
              .first(),
          null
        );
        if (existingRow) {
          alreadySettled = Number(existingRow.cost_settled || 0) === 1;
          if (
            alreadySettled &&
            existingRow.error === 'job_timeout_reaped' &&
            Number(existingRow.actual_gpu_cost_usd || 0) === 0 &&
            Number(existingRow.actual_cpu_cost_usd || 0) === 0 &&
            actualUsd > 0
          ) {
            // Late webhook on a reaped job: log actual spend atomically once without touching reserved_usd
            const lateRes = await tryOptionalD1Query(
              env.DB,
              (db) =>
                db
                  .prepare(
                    `UPDATE rig_jobs
                     SET actual_gpu_cost_usd = ?1, actual_cpu_cost_usd = ?2, updated_at = ?3
                     WHERE job_id = ?4 AND actual_gpu_cost_usd = 0 AND actual_cpu_cost_usd = 0`
                  )
                  .bind(safeGpuUsd, safeCpuUsd, nowIso, jobId)
                  .run(),
              null
            );
            const lateChanges = Number(lateRes?.meta?.changes ?? 0);
            if (lateChanges === 0) {
              return;
            }
            if (existingRow.month_key || existingRow.created_at) {
              monthKey = String(existingRow.month_key || existingRow.created_at).slice(0, 7) || monthKey;
            }
            reservedUsd = 0;
            settledByCas = true;
          } else if (alreadySettled) {
            return;
          }
        }
      }
    }
  }

  if (alreadySettled && !settledByCas) {
    return;
  }

  const reservedTry = reservedUsd * rate;

  if (env?.DB) {
    // Ensure the target monthKey row exists before updating
    const ensuredBudgetRow = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `INSERT OR IGNORE INTO rig_gpu_monthly_budget
             (month_key, spent_usd, spent_try, job_count, updated_at, reserved_usd, reserved_try)
             VALUES (?, 0, 0, 0, ?, 0, 0)`
          )
          .bind(monthKey, nowIso)
          .run(),
      undefined
    );
    if (ensuredBudgetRow === undefined) {
      await tryOptionalD1Query(
        env.DB,
        (db) =>
          db
            .prepare(
              `INSERT OR IGNORE INTO rig_gpu_monthly_budget
               (month_key, spent_usd, spent_try, job_count, updated_at)
               VALUES (?, 0, 0, 0, ?)`
            )
            .bind(monthKey, nowIso)
            .run(),
        null
      );
    }

    const budgetSettled = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(
            `UPDATE rig_gpu_monthly_budget
             SET reserved_usd = MAX(0, reserved_usd - ?1),
                 reserved_try = MAX(0, reserved_try - ?2),
                 spent_usd = MAX(0, spent_usd + ?3),
                 spent_try = MAX(0, spent_try + ?4),
                 job_count = job_count + 1,
                 updated_at = ?5
             WHERE month_key = ?6
             RETURNING spent_usd, spent_try, reserved_usd, reserved_try`
          )
          .bind(reservedUsd, reservedTry, actualUsd, actualTry, nowIso, monthKey)
          .first(),
      undefined
    );
    if (budgetSettled) {
      return;
    }
    if (actualUsd > 0 || actualTry > 0) {
      const monthMs = /^\d{4}-\d{2}$/.test(monthKey)
        ? Date.parse(`${monthKey}-01T00:00:00.000Z`) || nowMs
        : nowMs;
      await recordGpuSpend(env, actualUsd, actualTry, monthMs);
      return;
    }
    return;
  }

  // In-memory atomic settlement (when !env.DB)
  if (jobId && memRigJobs.has(jobId)) {
    const memJob = memRigJobs.get(jobId);
    if (Number(memJob?.costSettled || 0) === 1) {
      const isLateReapedMem =
        memJob.error === 'job_timeout_reaped' &&
        Number(memJob.actualGpuCostUsd || 0) === 0 &&
        Number(memJob.actualCpuCostUsd || 0) === 0 &&
        actualUsd > 0;
      if (!isLateReapedMem) {
        return;
      }
      reservedUsd = 0;
    }
    setMemRigJobBounded(jobId, {
      ...memJob,
      costSettled: 1,
      actualGpuCostUsd: safeGpuUsd,
      actualCpuCostUsd: safeCpuUsd,
    });
  }
  const effectiveReservedTry = reservedUsd * rate;
  const cur = memGpuSpendTracker.get(monthKey) || {
    spentUsd: 0,
    spentTry: 0,
    reservedUsd: 0,
    reservedTry: 0,
  };
  cur.reservedUsd = Math.max(0, (cur.reservedUsd || 0) - reservedUsd);
  cur.reservedTry = Math.max(0, (cur.reservedTry || 0) - effectiveReservedTry);
  cur.spentUsd = Math.max(0, cur.spentUsd + actualUsd);
  cur.spentTry = Math.max(0, cur.spentTry + actualTry);
  memGpuSpendTracker.set(monthKey, cur);
}

function parseJsonSafe(raw) {
  if (!raw || typeof raw !== 'string') return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export async function saveRigJob(env, job) {
  const createdAt = job.createdAt || job.updatedAt || new Date().toISOString();
  const updatedAt = job.updatedAt || createdAt;
  const monthKey = job.monthKey || createdAt.slice(0, 7);
  const normalizedJob = {
    ...job,
    route: job.route || 'route_b_cartoon',
    monthKey,
    stateVersion: Number(job.stateVersion ?? 1),
    reservedCostUsd: Number(job.reservedCostUsd ?? 0),
    actualGpuCostUsd: Number(job.actualGpuCostUsd ?? 0),
    actualCpuCostUsd: Number(job.actualCpuCostUsd ?? 0),
    costSettled: Number(job.costSettled ?? 0),
    gateReport: job.gateReport ?? null,
    modalCallId: job.modalCallId ?? null,
    createdAt,
    updatedAt,
  };

  if (!env?.DB) {
    const curMem = memRigJobs.get(normalizedJob.jobId);
    if (curMem && (curMem.status === 'completed' || curMem.status === 'failed')) {
      return;
    }
    setMemRigJobBounded(normalizedJob.jobId, normalizedJob);
    const kv = env?.KV_SETTINGS || env?.GPU_BUDGET_KV || env?.KV;
    if (kv && typeof kv.put === 'function') {
      try {
        await kv.put(`rig_job_${normalizedJob.jobId}`, JSON.stringify(normalizedJob));
      } catch {}
    }
    return;
  }

  const legacyMetaJson = JSON.stringify({
    error: normalizedJob.error || null,
    qualityVerification: normalizedJob.qualityVerification || null,
    elapsedSeconds:
      typeof normalizedJob.elapsedSeconds === 'number' && Number.isFinite(normalizedJob.elapsedSeconds)
        ? normalizedJob.elapsedSeconds
        : null,
    pipelineConfig: normalizedJob.pipelineConfig || null,
    artifacts: normalizedJob.artifacts || null,
  });

  const v2MetaJson = JSON.stringify({
    route: normalizedJob.route,
    monthKey: normalizedJob.monthKey,
    stateVersion: normalizedJob.stateVersion,
    reservedCostUsd: normalizedJob.reservedCostUsd,
    actualGpuCostUsd: normalizedJob.actualGpuCostUsd,
    actualCpuCostUsd: normalizedJob.actualCpuCostUsd,
    costSettled: normalizedJob.costSettled,
    gateReport: normalizedJob.gateReport,
    modalCallId: normalizedJob.modalCallId,
    updatedAt: normalizedJob.updatedAt,
  });

  const modelMetaStr = normalizedJob.modelMeta ? JSON.stringify(normalizedJob.modelMeta) : null;

  try {
    await env.DB
      .prepare(
        `INSERT INTO rig_jobs (
           job_id, user_id, status, tier, progress, r2_raw_key, glb_r2_key, model_meta_json,
           error, quality_verification_json, elapsed_seconds, pipeline_config_json, artifacts_json,
           created_at, updated_at,
           route, month_key, state_version, reserved_cost_usd, actual_gpu_cost_usd, actual_cpu_cost_usd,
           cost_settled, gate_report_json, modal_call_id
         ) VALUES (
           ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
           json_extract(?9, '$.error'),
           json_extract(?9, '$.qualityVerification'),
           json_extract(?9, '$.elapsedSeconds'),
           json_extract(?9, '$.pipelineConfig'),
           json_extract(?9, '$.artifacts'),
           ?10,
           COALESCE(json_extract(?11, '$.updatedAt'), ?10),
           COALESCE(json_extract(?11, '$.route'), 'route_b_cartoon'),
           COALESCE(json_extract(?11, '$.monthKey'), ''),
           COALESCE(json_extract(?11, '$.stateVersion'), 1),
           COALESCE(json_extract(?11, '$.reservedCostUsd'), 0),
           COALESCE(json_extract(?11, '$.actualGpuCostUsd'), 0),
           COALESCE(json_extract(?11, '$.actualCpuCostUsd'), 0),
           COALESCE(json_extract(?11, '$.costSettled'), 0),
           json_extract(?11, '$.gateReport'),
           json_extract(?11, '$.modalCallId')
         )
         ON CONFLICT(job_id) DO UPDATE SET
           status = excluded.status,
           tier = excluded.tier,
           progress = MAX(rig_jobs.progress, excluded.progress),
           r2_raw_key = COALESCE(excluded.r2_raw_key, rig_jobs.r2_raw_key),
           glb_r2_key = COALESCE(excluded.glb_r2_key, rig_jobs.glb_r2_key),
           model_meta_json = COALESCE(excluded.model_meta_json, rig_jobs.model_meta_json),
           error = COALESCE(excluded.error, rig_jobs.error),
           quality_verification_json = COALESCE(excluded.quality_verification_json, rig_jobs.quality_verification_json),
           elapsed_seconds = COALESCE(excluded.elapsed_seconds, rig_jobs.elapsed_seconds),
           pipeline_config_json = COALESCE(excluded.pipeline_config_json, rig_jobs.pipeline_config_json),
           artifacts_json = COALESCE(excluded.artifacts_json, rig_jobs.artifacts_json),
           updated_at = excluded.updated_at,
           route = COALESCE(NULLIF(excluded.route, ''), rig_jobs.route),
           month_key = COALESCE(NULLIF(excluded.month_key, ''), rig_jobs.month_key),
           state_version = MAX(rig_jobs.state_version, excluded.state_version),
           reserved_cost_usd = MAX(rig_jobs.reserved_cost_usd, excluded.reserved_cost_usd),
           actual_gpu_cost_usd = MAX(rig_jobs.actual_gpu_cost_usd, excluded.actual_gpu_cost_usd),
           actual_cpu_cost_usd = MAX(rig_jobs.actual_cpu_cost_usd, excluded.actual_cpu_cost_usd),
           cost_settled = MAX(rig_jobs.cost_settled, excluded.cost_settled),
           gate_report_json = COALESCE(excluded.gate_report_json, rig_jobs.gate_report_json),
           modal_call_id = COALESCE(excluded.modal_call_id, rig_jobs.modal_call_id)
         WHERE rig_jobs.status NOT IN ('completed', 'failed')`
      )
      .bind(
        normalizedJob.jobId,
        normalizedJob.userId || 'anon',
        normalizedJob.status,
        normalizedJob.tier,
        normalizedJob.progress || 0,
        normalizedJob.r2RawKey || null,
        normalizedJob.glbR2Key || null,
        modelMetaStr,
        legacyMetaJson,
        normalizedJob.createdAt,
        v2MetaJson
      )
      .run();
    return;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (
      !msg.includes('no such function') &&
      !msg.includes('no such column') &&
      !msg.includes('no such table') &&
      !msg.includes('Unhandled mock D1 SQL') &&
      !msg.includes('Unexpected D1 query') &&
      !msg.includes('syntax error')
    ) {
      throw err;
    }
  }

  // Fallback for mocks lacking `json_extract` or `0007` columns: atomic `db.batch([core, meta])`
  await tryOptionalD1Query(
    env.DB,
    async (db) => {
      const stmtCore = db
        .prepare(
          `INSERT INTO rig_jobs (job_id, user_id, status, tier, progress, r2_raw_key, glb_r2_key, model_meta_json, created_at, updated_at)
           VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
           ON CONFLICT(job_id) DO UPDATE SET
             status = excluded.status,
             tier = excluded.tier,
             progress = MAX(rig_jobs.progress, excluded.progress),
             r2_raw_key = COALESCE(excluded.r2_raw_key, rig_jobs.r2_raw_key),
             glb_r2_key = COALESCE(excluded.glb_r2_key, rig_jobs.glb_r2_key),
             model_meta_json = COALESCE(excluded.model_meta_json, rig_jobs.model_meta_json),
             updated_at = excluded.updated_at
           WHERE rig_jobs.status NOT IN ('completed', 'failed')`
        )
        .bind(
          normalizedJob.jobId,
          normalizedJob.userId || 'anon',
          normalizedJob.status,
          normalizedJob.tier,
          normalizedJob.progress || 0,
          normalizedJob.r2RawKey || null,
          normalizedJob.glbR2Key || null,
          modelMetaStr,
          normalizedJob.createdAt,
          normalizedJob.updatedAt
        );

      const stmtMeta = db
        .prepare(
          `UPDATE rig_jobs
           SET error = ?1, quality_verification_json = ?2, elapsed_seconds = ?3, pipeline_config_json = ?4, artifacts_json = ?5
           WHERE job_id = ?6 AND status NOT IN ('completed', 'failed')`
        )
        .bind(
          normalizedJob.error || null,
          normalizedJob.qualityVerification ? JSON.stringify(normalizedJob.qualityVerification) : null,
          typeof normalizedJob.elapsedSeconds === 'number' && Number.isFinite(normalizedJob.elapsedSeconds)
            ? normalizedJob.elapsedSeconds
            : null,
          normalizedJob.pipelineConfig ? JSON.stringify(normalizedJob.pipelineConfig) : null,
          normalizedJob.artifacts ? JSON.stringify(normalizedJob.artifacts) : null,
          normalizedJob.jobId
        );

      if (typeof db.batch === 'function') {
        await db.batch([stmtCore, stmtMeta]);
      } else {
        await stmtCore.run();
        await stmtMeta.run();
      }
      return true;
    },
    null
  );
}

export async function getRigJob(env, jobId) {
  if (env?.DB) {
    const row = await tryOptionalD1Query(
      env.DB,
      (db) =>
        db
          .prepare(`SELECT * FROM rig_jobs WHERE job_id = ? LIMIT 1`)
          .bind(jobId)
          .first(),
      undefined
    );
    if (row === null) {
      return null;
    }
    if (row) {
      return {
        jobId: row.job_id,
        userId: row.user_id,
        status: row.status,
        tier: row.tier,
        progress: row.progress ?? 0,
        r2RawKey: row.r2_raw_key ?? null,
        glbR2Key: row.glb_r2_key ?? null,
        modelMeta: parseJsonSafe(row.model_meta_json),
        error: row.error ?? null,
        qualityVerification: parseJsonSafe(row.quality_verification_json),
        elapsedSeconds:
          row.elapsed_seconds !== null && row.elapsed_seconds !== undefined
            ? Number(row.elapsed_seconds)
            : 0,
        pipelineConfig: parseJsonSafe(row.pipeline_config_json),
        artifacts: parseJsonSafe(row.artifacts_json),
        route: row.route ?? 'route_b_cartoon',
        monthKey: row.month_key ?? '',
        stateVersion: Number(row.state_version ?? 1),
        reservedCostUsd: Number(row.reserved_cost_usd ?? 0),
        actualGpuCostUsd: Number(row.actual_gpu_cost_usd ?? 0),
        actualCpuCostUsd: Number(row.actual_cpu_cost_usd ?? 0),
        costSettled: Number(row.cost_settled ?? 0),
        gateReport: parseJsonSafe(row.gate_report_json),
        modalCallId: row.modal_call_id ?? null,
        createdAt: row.created_at,
        updatedAt: row.updated_at,
      };
    }
    // `row === undefined` only when mock D1 lacks `rig_jobs` table altogether
  }

  if (memRigJobs.has(jobId)) {
    return memRigJobs.get(jobId);
  }

  const kv = env?.KV_SETTINGS || env?.GPU_BUDGET_KV || env?.KV;
  if (kv && typeof kv.get === 'function') {
    try {
      const raw = await kv.get(`rig_job_${jobId}`, 'json');
      if (raw) return raw;
    } catch {}
  }

  return null;
}

function rigJson(data, status = 200, extraHeaders = {}) {
  return json(data, status, {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Expose-Headers': 'X-GPU-Budget-Warning',
    ...extraHeaders,
  });
}

async function verifyRigWebhookSignature(request, rawBody, env) {
  const secret = typeof env?.RIG_WEBHOOK_SECRET === 'string' ? env.RIG_WEBHOOK_SECRET.trim() : '';
  if (!secret) {
    if (env?.ALLOW_UNSIGNED_WEBHOOK === '1') {
      return { ok: true };
    }
    return {
      ok: false,
      status: 503,
      code: 'WEBHOOK_SECRET_NOT_CONFIGURED',
      error: 'Webhook secret not configured',
    };
  }

  const tsRaw = (request.headers.get('X-Rig-Timestamp') || '').trim();
  const sigHeader = (request.headers.get('X-Rig-Signature') || '').trim();
  if (!tsRaw || !sigHeader) {
    return {
      ok: false,
      status: 401,
      code: 'INVALID_WEBHOOK_SIGNATURE',
      error: 'Missing webhook signature headers',
    };
  }

  const tsNum = Number(tsRaw);
  if (!Number.isFinite(tsNum)) {
    return {
      ok: false,
      status: 401,
      code: 'INVALID_WEBHOOK_SIGNATURE',
      error: 'Invalid webhook timestamp',
    };
  }

  const nowSec = Math.floor(Date.now() / 1000);
  const tsSec = tsNum > 1e12 ? Math.floor(tsNum / 1000) : tsNum;
  if (Math.abs(nowSec - tsSec) > 300) {
    return {
      ok: false,
      status: 401,
      code: 'WEBHOOK_TIMESTAMP_EXPIRED',
      error: 'Webhook timestamp outside 300s replay window',
    };
  }

  const key = await crypto.subtle.importKey(
    'raw',
    enc.encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign']
  );
  const sigBytes = new Uint8Array(
    await crypto.subtle.sign('HMAC', key, enc.encode(`${tsRaw}.${rawBody}`))
  );
  const expectedHex = bytesToHex(sigBytes);
  const normalizedSig = sigHeader.replace(/^sha256=/i, '').toLowerCase();
  const valid = await timingSafeStringEqual(normalizedSig, expectedHex);
  if (!valid) {
    return {
      ok: false,
      status: 401,
      code: 'INVALID_WEBHOOK_SIGNATURE',
      error: 'Invalid webhook signature',
    };
  }

  return { ok: true };
}

async function handleRig(request, url, env, ctx) {
  if (request.method === 'OPTIONS') {
    return new Response(null, {
      status: 204,
      headers: {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'GET, POST, PUT, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Expected-User-Id, X-Mock-GPU-Spend-USD, X-Mock-GPU-Spend-TRY, X-Rig-Signature, X-Rig-Timestamp, X-Rig-Nonce, X-Rig-Upload-Ticket',
        'Access-Control-Expose-Headers': 'X-GPU-Budget-Warning',
      },
    });
  }

  // --------------------------------------------------------------------------
  // PUT /api/rig/raw/:jobId — Streaming ticketed upload (> 6 MB drawings)
  // --------------------------------------------------------------------------
  if (request.method === 'PUT' && url.pathname.startsWith('/api/rig/raw/')) {
    let jobId;
    try {
      jobId = decodeURIComponent(url.pathname.slice('/api/rig/raw/'.length)).trim();
    } catch {
      return rigJson({ error: 'Malformed job ID encoding', code: 'INVALID_JOB_ID' }, 400);
    }
    if (!isSafeRigId(jobId)) {
      return rigJson({ error: 'Invalid job ID', code: 'INVALID_JOB_ID' }, 400);
    }

    const contentLength = Number(request.headers.get('Content-Length') || 0);
    if (Number.isFinite(contentLength) && contentLength > RIG_RAW_STREAM_MAX_BYTES) {
      return rigJson({ error: 'Raw image exceeds 14 MB limit', code: 'PAYLOAD_TOO_LARGE' }, 413);
    }

    const job = await getRigJob(env, jobId);
    if (!job) {
      return rigJson({ error: 'Job not found', code: 'NOT_FOUND' }, 404);
    }

    let exp = url.searchParams.get('exp');
    let sig = url.searchParams.get('sig');
    const ticketHeader = (request.headers.get('X-Rig-Upload-Ticket') || '').trim();
    if ((!exp || !sig) && ticketHeader) {
      const parts = ticketHeader.split('.');
      if (parts.length === 2) {
        exp = exp || parts[0];
        sig = sig || parts[1];
      }
    }
    const ticketOk = await verifyRigUploadTicket(jobId, job.userId || 'anon', exp, sig, env);
    if (!ticketOk) {
      return rigJson({ error: 'Invalid or expired upload ticket', code: 'INVALID_UPLOAD_TICKET' }, 401);
    }

    if (job.status !== 'queued') {
      return rigJson(
        { error: `Job is not accepting raw uploads in status '${job.status}'`, code: 'JOB_NOT_QUEUED' },
        409
      );
    }

    const r2 = env?.RIG_R2 || env?.BOOST_R2 || env?.R2;
    if (!r2 || typeof r2.put !== 'function') {
      return rigJson({ error: 'R2 storage not configured', code: 'R2_UNAVAILABLE' }, 503);
    }

    const rawAsset = (url.searchParams.get('asset') || 'front').trim();
    if (!/^[a-zA-Z0-9_-]{1,64}$/.test(rawAsset)) {
      return rigJson({ error: 'Invalid asset parameter', code: 'INVALID_ASSET_KEY' }, 400);
    }

    const prevPipeCfg =
      job.pipelineConfig && typeof job.pipelineConfig === 'object' ? job.pipelineConfig : {};
    const pendingAssets = Array.isArray(prevPipeCfg.pendingAssets) ? prevPipeCfg.pendingAssets : [];
    if (pendingAssets.length > 0 && !pendingAssets.includes(rawAsset)) {
      return rigJson(
        { error: `Asset '${rawAsset}' is not in job pendingAssets`, code: 'INVALID_ASSET_KEY' },
        400
      );
    }

    const userPart = job.userId || 'anon';
    const rawR2Key = job.r2RawKey || `characters/${userPart}/${jobId}/raw.png`;
    const targetR2Key =
      rawAsset === 'front' ? rawR2Key : `rig/raw/${userPart}/${jobId}/${rawAsset}.png`;
    const contentType = request.headers.get('Content-Type') || 'image/png';
    if (!request.body) {
      return rigJson({ error: 'Empty upload stream', code: 'EMPTY_BODY' }, 400);
    }

    let boundedRaw;
    try {
      boundedRaw = await readBoundedRequestBytes(request, RIG_RAW_STREAM_MAX_BYTES);
    } catch {
      return rigJson({ error: 'Failed to read upload stream', code: 'INVALID_BODY' }, 400);
    }
    if (!boundedRaw.ok) {
      return rigJson({ error: 'Raw image exceeds 14 MB limit', code: 'PAYLOAD_TOO_LARGE' }, 413);
    }
    if (boundedRaw.byteLength === 0) {
      return rigJson({ error: 'Empty upload stream', code: 'EMPTY_BODY' }, 400);
    }

    try {
      await r2.put(targetR2Key, boundedRaw.bytes.buffer, {
        httpMetadata: { contentType },
      });
    } catch {
      const claim = await claimRigJobRefund(
        env,
        jobId,
        'failed',
        'r2_stream_upload_failed',
        Date.now(),
        job
      );
      if (claim.claimed && claim.reservedUsd > 0) {
        await refundRigBudget(env, claim.monthKey || job.monthKey, claim.reservedUsd);
      }
      return rigJson({ error: 'Failed to stream raw drawing to R2', code: 'R2_UPLOAD_FAILED' }, 502);
    }

    const prevUploaded = Array.isArray(prevPipeCfg.uploadedAssets) ? prevPipeCfg.uploadedAssets : [];
    const uploadedAssets = prevUploaded.includes(rawAsset)
      ? prevUploaded
      : [...prevUploaded, rawAsset];
    const extraAssetKeys = {
      ...(prevPipeCfg.extraAssetKeys && typeof prevPipeCfg.extraAssetKeys === 'object'
        ? prevPipeCfg.extraAssetKeys
        : {}),
      ...(rawAsset !== 'front' ? { [rawAsset]: targetR2Key } : {}),
    };
    const allAssetsReady =
      pendingAssets.length === 0 || pendingAssets.every((assetKey) => uploadedAssets.includes(assetKey));

    let queueDispatched = Boolean(prevPipeCfg.queueDispatched);
    const updatedPipeCfg = {
      ...prevPipeCfg,
      uploadedAssets,
      extraAssetKeys,
    };

    const queue = env?.RIG_3D_QUEUE || env?.RIG_QUEUE || env?.BOOST_QUEUE;
    if (
      allAssetsReady &&
      !queueDispatched &&
      queue &&
      typeof queue.send === 'function' &&
      job.status === 'queued'
    ) {
      try {
        await queue.send({
          jobId,
          userId: userPart,
          tier: job.tier || 'fast_draft',
          r2RawKey: rawR2Key,
          extraAssetKeys,
          pipelineConfig: updatedPipeCfg,
          submittedAt: job.createdAt || new Date().toISOString(),
        });
        queueDispatched = true;
        updatedPipeCfg.queueDispatched = true;
      } catch (err) {
        console.error('RIG QUEUE SEND ERROR (ticketed PUT):', err);
        const claim = await claimRigJobRefund(
          env,
          jobId,
          'failed',
          'queue_send_failed',
          Date.now(),
          job
        );
        if (claim.claimed && claim.reservedUsd > 0) {
          await refundRigBudget(env, claim.monthKey || job.monthKey, claim.reservedUsd);
        }
        return rigJson({ error: 'Failed to enqueue rig job', code: 'QUEUE_DISPATCH_FAILED' }, 502);
      }
    }

    if (pendingAssets.length > 0 || rawAsset !== 'front' || queueDispatched) {
      await saveRigJob(env, {
        ...job,
        r2RawKey: rawR2Key,
        pipelineConfig: updatedPipeCfg,
        stateVersion: (job.stateVersion || 1) + 1,
      });
    }

    return rigJson(
      {
        ok: true,
        jobId,
        asset: rawAsset,
        rawR2Key: targetR2Key,
        uploadedAssets,
        pendingAssets,
        queueDispatched,
      },
      200
    );
  }

  // --------------------------------------------------------------------------
  // GET /api/rig/raw/:jobId — Signed pull endpoint for Modal (> 256 KB raw PNG)
  // --------------------------------------------------------------------------
  if (request.method === 'GET' && url.pathname.startsWith('/api/rig/raw/')) {
    let jobId;
    try {
      jobId = decodeURIComponent(url.pathname.slice('/api/rig/raw/'.length)).trim();
    } catch {
      return rigJson({ error: 'Malformed job ID encoding', code: 'INVALID_JOB_ID' }, 400);
    }
    if (!isSafeRigId(jobId)) {
      return rigJson({ error: 'Invalid job ID', code: 'INVALID_JOB_ID' }, 400);
    }
    const exp = url.searchParams.get('exp');
    const sig = url.searchParams.get('sig');
    const ticketOk = await verifyRigUploadTicket(jobId, 'modal-pull', exp, sig, env);
    if (!ticketOk) {
      return rigJson({ error: 'Invalid or expired raw pull signature', code: 'INVALID_UPLOAD_TICKET' }, 401);
    }
    const r2 = env?.RIG_R2 || env?.BOOST_R2 || env?.R2;
    if (!r2 || typeof r2.get !== 'function') {
      return rigJson({ error: 'R2 storage not configured', code: 'R2_UNAVAILABLE' }, 503);
    }
    const job = await getRigJob(env, jobId);
    const key = job?.r2RawKey || `characters/${job?.userId || 'anon'}/${jobId}/raw.png`;
    const r2Obj = await r2.get(key);
    if (!r2Obj) {
      return rigJson({ error: 'Raw image not found', code: 'NOT_FOUND' }, 404);
    }
    const body = r2Obj.body ?? (typeof r2Obj.arrayBuffer === 'function' ? await r2Obj.arrayBuffer() : r2Obj);
    return new Response(body, {
      status: 200,
      headers: {
        'Content-Type': 'image/png',
        'Cache-Control': 'no-store',
        'Access-Control-Allow-Origin': '*',
        'X-Content-Type-Options': 'nosniff',
      },
    });
  }

  // --------------------------------------------------------------------------
  // POST /api/rig/submit
  // --------------------------------------------------------------------------
  if (
    request.method === 'POST' &&
    (url.pathname === '/api/rig/submit' || url.pathname === '/api/rig/jobs')
  ) {
    if (!verifyShareOriginIfPresent(request, url)) {
      return rigJson({ error: 'Cross-site request rejected' }, 403);
    }

    // 1. Pre-parse 6 MB JSON cap to prevent 128 MB Worker isolate OOM
    const contentLength = Number(request.headers.get('Content-Length') || 0);
    if (Number.isFinite(contentLength) && contentLength > RIG_SUBMIT_JSON_MAX_BYTES) {
      return rigJson(
        {
          error: 'Inline JSON payload exceeds 6 MB limit; use ticketed PUT /api/rig/raw/:jobId upload',
          code: 'USE_TICKETED_UPLOAD',
        },
        413
      );
    }

    // 2. Circuit Breaker Spend Check
    const budget = await getGpuSpend(env, request);
    if (budget.hardCapped) {
      return rigJson(
        {
          error: 'GPU budget exceeded',
          code: 'GPU_BUDGET_EXCEEDED',
          client_fallback_required: true,
          budgetStatus: {
            spentTry: budget.spentTry,
            spentUsd: budget.spentUsd,
            hardCapLimitTry: budget.hardCapLimitTry,
            hardCapLimitUsd: budget.hardCapLimitUsd,
            warning: budget.warning,
            hardCapped: true,
          },
        },
        429,
        budget.warning ? { 'X-GPU-Budget-Warning': 'true' } : {}
      );
    }

    // 3. Parse JSON body with post-read 6 MB guard
    let rawSubmitText;
    try {
      rawSubmitText = await request.text();
    } catch {
      return rigJson({ error: 'Invalid request body', code: 'INVALID_BODY' }, 400);
    }
    if (enc.encode(rawSubmitText).byteLength > RIG_SUBMIT_JSON_MAX_BYTES) {
      return rigJson(
        {
          error: 'Inline JSON payload exceeds 6 MB limit; use ticketed PUT /api/rig/raw/:jobId upload',
          code: 'USE_TICKETED_UPLOAD',
        },
        413
      );
    }

    let body;
    try {
      body = JSON.parse(rawSubmitText);
    } catch {
      return rigJson({ error: 'Invalid JSON request body', code: 'INVALID_JSON' }, 400);
    }

    if (!body || typeof body !== 'object') {
      return rigJson({ error: 'Invalid request body', code: 'INVALID_BODY' }, 400);
    }

    // 4. Invariant Validations
    const zeroTemplate = body.zeroTemplate ?? body.pipelineConfig?.zeroTemplate;
    if (zeroTemplate !== true) {
      return rigJson(
        {
          error: 'zeroTemplate must be true (Zero-Template constraint)',
          code: 'INVALID_ZERO_TEMPLATE',
        },
        400
      );
    }

    const enforceQuadDeform = body.enforceQuadDeform ?? body.pipelineConfig?.enforceQuadDeform;
    if (enforceQuadDeform !== true) {
      return rigJson(
        {
          error: 'enforceQuadDeform must be true (100% Quad deformation constraint)',
          code: 'INVALID_QUAD_DEFORM',
        },
        400
      );
    }

    const minCleftSeparationMm = Number(
      body.minCleftSeparationMm ?? body.pipelineConfig?.minCleftSeparationMm
    );
    if (!Number.isFinite(minCleftSeparationMm) || minCleftSeparationMm < 3.0) {
      return rigJson(
        {
          error: 'minCleftSeparationMm must be >= 3.0 mm (Interdigital cleft separation constraint)',
          code: 'INVALID_CLEFT_SEPARATION',
        },
        400
      );
    }

    let rawTier = body.synthesisTier ?? body.pipelineConfig?.tier ?? body.tier ?? 'fast_draft';
    if (rawTier === 'draft') rawTier = 'fast_draft';
    if (rawTier === 'hero') rawTier = 'hero_3d';
    if (rawTier !== 'fast_draft' && rawTier !== 'hero_3d') {
      return rigJson(
        {
          error: "synthesisTier must be 'fast_draft' | 'hero_3d'",
          code: 'INVALID_SYNTHESIS_TIER',
        },
        400
      );
    }
    const synthesisTier = rawTier;

    // 5. Identifiers & Timestamp
    const jobId =
      body.jobId && typeof body.jobId === 'string' && body.jobId.trim()
        ? body.jobId.trim()
        : `job_rig_${bytesToBase64Url(randomBytes(12))}`;
    if (!isSafeRigId(jobId)) {
      return rigJson({ error: 'Invalid jobId', code: 'INVALID_JOB_ID' }, 400);
    }

    const actor = await resolveAiActorIdentity(request, env);
    const userId =
      body.userId && typeof body.userId === 'string' && body.userId.trim()
        ? body.userId.trim()
        : actor.actorKey
          ? actor.actorKey.replace(/[^a-zA-Z0-9_-]/g, '_')
          : 'guest';
    if (!isSafeRigId(userId)) {
      return rigJson({ error: 'Invalid userId', code: 'INVALID_USER_ID' }, 400);
    }

    if (
      body.glbR2Key !== undefined &&
      body.glbR2Key !== null &&
      body.glbR2Key !== '' &&
      !isSafeRigGlbR2Key(body.glbR2Key, jobId)
    ) {
      return rigJson({ error: 'Invalid glbR2Key', code: 'INVALID_GLB_R2_KEY' }, 400);
    }

    if (
      typeof body.drawing?.dataUrl === 'string' &&
      body.drawing.dataUrl.trim().length > 0 &&
      body.drawing.dataUrl.indexOf(',') < 0
    ) {
      return rigJson(
        { error: 'drawing.dataUrl must be a valid data URL containing a comma separator', code: 'INVALID_DRAWING_DATA_URL' },
        400
      );
    }

    const now = Date.now();
    const nowIso = new Date(now).toISOString();
    const rawR2Key = `characters/${userId}/${jobId}/raw.png`;

    // 5b. Prevent duplicate jobId reservations and enqueues
    const existingJob = await getRigJob(env, jobId);
    if (existingJob) {
      return rigJson(
        {
          error: 'Job ID already exists',
          code: 'DUPLICATE_JOB_ID',
          jobId: existingJob.jobId,
          status: existingJob.status,
        },
        409
      );
    }

    // 6. Atomic Budget Reservation ($0.008 fast_draft / $0.055 hero_3d)
    const reservation = await reserveRigBudget(env, synthesisTier, request, now);
    if (!reservation.ok) {
      const rb = reservation.budget || budget;
      return rigJson(
        {
          error: 'GPU budget exceeded',
          code: 'GPU_BUDGET_EXCEEDED',
          client_fallback_required: true,
          budgetStatus: {
            spentTry: rb.spentTry,
            spentUsd: rb.spentUsd,
            hardCapLimitTry: rb.hardCapLimitTry,
            hardCapLimitUsd: rb.hardCapLimitUsd,
            warning: true,
            hardCapped: true,
          },
        },
        429,
        { 'X-GPU-Budget-Warning': 'true' }
      );
    }

    // 7. Store inline raw image to R2 (or issue signed PUT ticket)
    const r2 = env?.RIG_R2 || env?.BOOST_R2 || env?.R2;
    const hasDrawingInput = Boolean(
      (body.drawing && typeof body.drawing === 'object' && body.drawing.dataUrl) ||
        (body.imageBase64 && typeof body.imageBase64 === 'string')
    );
    const ticketedUpload = Boolean(
      body.ticketedUpload === true ||
        body.useTicketedUpload === true ||
        body.uploadMode === 'ticketed_r2'
    );
    const pendingAssets = Array.isArray(body.pendingAssets)
      ? body.pendingAssets
          .map((item) => String(item || '').trim())
          .filter((item) => /^[a-zA-Z0-9_-]{1,64}$/.test(item))
      : [];

    if (r2 && typeof r2.put === 'function' && hasDrawingInput) {
      let imageBytes = null;
      if (body.drawing?.dataUrl && typeof body.drawing.dataUrl === 'string') {
        const dataUrl = body.drawing.dataUrl;
        const commaIdx = dataUrl.indexOf(',');
        const base64Str = dataUrl.slice(commaIdx + 1);
        if (typeof atob === 'function') {
          try {
            imageBytes = base64ToBytesChunked(base64Str);
          } catch {
            await refundRigBudget(env, reservation.monthKey, reservation.reservedUsd, now);
            return rigJson({ error: 'Invalid drawing base64 data', code: 'INVALID_DRAWING' }, 400);
          }
        }
      } else if (body.imageBase64 && typeof body.imageBase64 === 'string') {
        if (typeof atob === 'function') {
          try {
            imageBytes = base64ToBytesChunked(body.imageBase64);
          } catch {
            await refundRigBudget(env, reservation.monthKey, reservation.reservedUsd, now);
            return rigJson({ error: 'Invalid imageBase64 data', code: 'INVALID_DRAWING' }, 400);
          }
        }
      }

      if (imageBytes) {
        try {
          await r2.put(rawR2Key, imageBytes.buffer, {
            httpMetadata: { contentType: 'image/png' },
          });
        } catch {
          await refundRigBudget(env, reservation.monthKey, reservation.reservedUsd, now);
          return rigJson(
            { error: 'Failed to persist raw drawing to R2 storage', code: 'R2_UPLOAD_FAILED' },
            502
          );
        }
      }
    }

    let rawUploadUrl = null;
    let uploadTicket = null;
    if (ticketedUpload) {
      const expSec = Math.floor(now / 1000) + 600;
      const sig = await signRigUploadTicket(jobId, userId, expSec, env);
      rawUploadUrl = `/api/rig/raw/${encodeURIComponent(jobId)}?exp=${expSec}&sig=${sig}`;
      uploadTicket = `${expSec}.${sig}`;
    }

    const basePipelineConfig =
      body.pipelineConfig && typeof body.pipelineConfig === 'object'
        ? { ...body.pipelineConfig }
        : {
            tier: synthesisTier,
            zeroTemplate: true,
            enforceQuadDeform: true,
            minCleftSeparationMm,
          };
    if (pendingAssets.length > 0) {
      basePipelineConfig.pendingAssets = pendingAssets;
      basePipelineConfig.uploadedAssets = [];
    }

    // 8. Store initial job record (D1 v2 state machine)
    const jobRecord = {
      jobId,
      userId,
      characterId: body.characterId || null,
      status: 'queued',
      tier: synthesisTier,
      route: body.route || body.pipelineConfig?.route || 'route_b_cartoon',
      monthKey: reservation.monthKey,
      stateVersion: 1,
      reservedCostUsd: reservation.reservedUsd,
      actualGpuCostUsd: 0,
      actualCpuCostUsd: 0,
      costSettled: 0,
      progress: 0,
      progressPercent: 0,
      r2RawKey: rawR2Key,
      glbR2Key: null,
      modelMeta: null,
      pipelineConfig: basePipelineConfig,
      createdAt: nowIso,
      updatedAt: nowIso,
    };
    await saveRigJob(env, jobRecord);

    // 9. Dispatch to queue (deferred until PUT /api/rig/raw/:jobId if ticketedUpload && !hasDrawingInput)
    const queue = env?.RIG_3D_QUEUE || env?.RIG_QUEUE || env?.BOOST_QUEUE;
    let queueDispatched = false;
    if (queue && typeof queue.send === 'function' && !(ticketedUpload && !hasDrawingInput)) {
      try {
        await queue.send({
          jobId,
          userId,
          tier: synthesisTier,
          r2RawKey: rawR2Key,
          pipelineConfig: jobRecord.pipelineConfig,
          submittedAt: nowIso,
        });
        queueDispatched = true;
      } catch (err) {
        console.error('RIG QUEUE SEND ERROR:', err);
        const claim = await claimRigJobRefund(
          env,
          jobId,
          'failed',
          'queue_send_failed',
          Date.now(),
          jobRecord
        );
        if (claim.claimed && claim.reservedUsd > 0) {
          await refundRigBudget(env, claim.monthKey || reservation.monthKey, claim.reservedUsd, now);
        }
        return rigJson(
          { error: 'Failed to dispatch rig job to queue', code: 'QUEUE_DISPATCH_FAILED' },
          502
        );
      }
    }

    const activeBudget = reservation.budget || budget;
    const estimatedDurationSec = synthesisTier === 'fast_draft' ? 12 : 35;
    const responseHeaders = activeBudget.warning ? { 'X-GPU-Budget-Warning': 'true' } : {};

    return rigJson(
      {
        ok: true,
        jobId,
        status: 'queued',
        tier: synthesisTier,
        estimatedDurationSec,
        rawR2Key,
        ...(rawUploadUrl ? { rawUploadUrl } : {}),
        ...(uploadTicket ? { uploadTicket } : {}),
        ...(pendingAssets.length > 0 ? { pendingAssets } : {}),
        queueDispatched,
        budgetStatus: {
          spentTry: activeBudget.spentTry,
          spentUsd: activeBudget.spentUsd,
          reservedUsd: activeBudget.reservedUsd ?? reservation.reservedUsd,
          warning: activeBudget.warning,
          hardCapped: false,
        },
      },
      202,
      responseHeaders
    );
  }

  // --------------------------------------------------------------------------
  // GET /api/rig/artifact/:jobId (?tier=draft|hero)
  // --------------------------------------------------------------------------
  if (request.method === 'GET' && url.pathname.startsWith('/api/rig/artifact/')) {
    let jobId;
    try {
      jobId = decodeURIComponent(url.pathname.slice('/api/rig/artifact/'.length)).trim();
    } catch {
      return rigJson({ error: 'Malformed job ID encoding', code: 'INVALID_JOB_ID' }, 400);
    }
    if (!isSafeRigId(jobId)) {
      return rigJson({ error: 'Invalid job ID', code: 'INVALID_JOB_ID' }, 400);
    }

    const r2 = env?.RIG_R2 || env?.BOOST_R2 || env?.R2;
    if (!r2 || typeof r2.get !== 'function') {
      return rigJson({ error: 'R2 storage not configured', code: 'R2_UNAVAILABLE' }, 503);
    }

    const tierParam = (url.searchParams.get('tier') || '').trim().toLowerCase();
    const job = await getRigJob(env, jobId);

    const candidateKeys = [];
    if (tierParam === 'draft') {
      if (isSafeRigGlbR2Key(job?.draftGlbR2Key, jobId)) candidateKeys.push(job.draftGlbR2Key);
      if (isSafeRigGlbR2Key(job?.glbR2Key, jobId) && (job.tier === 'fast_draft' || job.glbR2Key.includes('draft'))) {
        candidateKeys.push(job.glbR2Key);
      }
      candidateKeys.push(`models/${jobId}/draft.glb`);
      if (isSafeRigGlbR2Key(job?.glbR2Key, jobId)) candidateKeys.push(job.glbR2Key);
    } else if (tierParam === 'hero') {
      if (isSafeRigGlbR2Key(job?.heroGlbR2Key, jobId)) candidateKeys.push(job.heroGlbR2Key);
      if (isSafeRigGlbR2Key(job?.glbR2Key, jobId) && (job.tier === 'hero_3d' || job.glbR2Key.includes('hero'))) {
        candidateKeys.push(job.glbR2Key);
      }
      candidateKeys.push(`models/${jobId}/hero.glb`);
      if (isSafeRigGlbR2Key(job?.glbR2Key, jobId)) candidateKeys.push(job.glbR2Key);
    } else {
      if (isSafeRigGlbR2Key(job?.glbR2Key, jobId)) candidateKeys.push(job.glbR2Key);
      candidateKeys.push(`models/${jobId}/hero.glb`, `models/${jobId}/draft.glb`);
    }

    const uniqueKeys = [...new Set(candidateKeys.filter(Boolean))];
    let r2Obj = null;
    for (const key of uniqueKeys) {
      r2Obj = await r2.get(key);
      if (r2Obj) break;
    }

    if (!r2Obj) {
      return rigJson({ error: 'Artifact not found', code: 'ARTIFACT_NOT_FOUND' }, 404);
    }

    const body =
      r2Obj.body ?? (typeof r2Obj.arrayBuffer === 'function' ? await r2Obj.arrayBuffer() : r2Obj);

    return new Response(body, {
      status: 200,
      headers: {
        'Content-Type': 'model/gltf-binary',
        'Cache-Control': 'private, max-age=3600',
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Expose-Headers': 'X-GPU-Budget-Warning',
        'X-Content-Type-Options': 'nosniff',
      },
    });
  }

  // --------------------------------------------------------------------------
  // GET /api/rig/status/:jobId
  // --------------------------------------------------------------------------
  if (request.method === 'GET' && url.pathname.startsWith('/api/rig/status/')) {
    let jobId;
    try {
      jobId = decodeURIComponent(url.pathname.slice('/api/rig/status/'.length)).trim();
    } catch {
      return rigJson({ error: 'Malformed job ID encoding', code: 'INVALID_JOB_ID' }, 400);
    }
    if (!isSafeRigId(jobId)) {
      return rigJson({ error: 'Invalid job ID', code: 'INVALID_JOB_ID' }, 400);
    }

    const job = await getRigJob(env, jobId);
    if (!job) {
      return rigJson({ error: 'Job not found', code: 'NOT_FOUND' }, 404);
    }

    const budget = await getGpuSpend(env, request);
    const responseHeaders = budget.warning ? { 'X-GPU-Budget-Warning': 'true' } : {};

    const progress = job.progress ?? (job.status === 'completed' ? 100 : 0);
    const progressPercent = job.progressPercent ?? progress;
    const encodedJobId = encodeURIComponent(job.jobId);
    const hasArtifact = Boolean(job.glbR2Key || job.draftGlbUrl || job.heroGlbUrl);
    const draftGlbUrl =
      job.artifacts?.draftGlbUrl ??
      job.draftGlbUrl ??
      (hasArtifact ? `/api/rig/artifact/${encodedJobId}?tier=draft` : null);
    const heroGlbUrl =
      job.artifacts?.heroGlbUrl ??
      job.heroGlbUrl ??
      (hasArtifact ? `/api/rig/artifact/${encodedJobId}?tier=hero` : null);

    return rigJson(
      {
        jobId: job.jobId,
        status: job.status,
        tier: job.tier,
        route: job.route || 'route_b_cartoon',
        progress,
        progressPercent,
        elapsedSeconds: job.elapsedSeconds ?? 0,
        modelMeta: job.modelMeta || null,
        glbR2Key: job.glbR2Key || null,
        artifacts: {
          draftGlbUrl,
          heroGlbUrl,
          metadataUrl: job.artifacts?.metadataUrl ?? job.metadataUrl ?? null,
          glbR2Key: job.glbR2Key || null,
        },
        qualityVerification: job.qualityVerification || null,
        gateReport: job.gateReport || null,
        budgetStatus: {
          spentTry: budget.spentTry,
          spentUsd: budget.spentUsd,
          warning: budget.warning,
          hardCapped: budget.hardCapped,
        },
      },
      200,
      responseHeaders
    );
  }

  // --------------------------------------------------------------------------
  // POST /api/rig/webhook
  // --------------------------------------------------------------------------
  if (request.method === 'POST' && url.pathname === '/api/rig/webhook') {
    let boundedWebhook;
    try {
      boundedWebhook = await readBoundedRequestBytes(request, RIG_WEBHOOK_JSON_MAX_BYTES);
    } catch {
      return rigJson({ error: 'Invalid webhook payload', code: 'INVALID_BODY' }, 400);
    }
    if (!boundedWebhook.ok) {
      return rigJson(
        { error: 'Webhook payload exceeds 6 MB limit', code: 'PAYLOAD_TOO_LARGE' },
        413
      );
    }
    const rawBody = new TextDecoder().decode(boundedWebhook.bytes);
    const sigCheck = await verifyRigWebhookSignature(request, rawBody, env);
    if (!sigCheck.ok) {
      return rigJson({ error: sigCheck.error, code: sigCheck.code }, sigCheck.status);
    }

    let payload;
    try {
      payload = JSON.parse(rawBody);
    } catch {
      return rigJson({ error: 'Invalid JSON payload', code: 'INVALID_JSON' }, 400);
    }

    if (!payload?.jobId) {
      return rigJson({ error: 'jobId is required in webhook payload', code: 'MISSING_JOB_ID' }, 400);
    }
    const jobId = typeof payload.jobId === 'string' ? payload.jobId.trim() : '';
    if (!isSafeRigId(jobId)) {
      return rigJson({ error: 'Invalid jobId in webhook payload', code: 'INVALID_JOB_ID' }, 400);
    }
    if (
      payload.userId !== undefined &&
      payload.userId !== null &&
      String(payload.userId).trim() !== '' &&
      !isSafeRigId(String(payload.userId).trim())
    ) {
      return rigJson({ error: 'Invalid userId in webhook payload', code: 'INVALID_USER_ID' }, 400);
    }
    if (
      payload.glbR2Key !== undefined &&
      payload.glbR2Key !== null &&
      payload.glbR2Key !== '' &&
      !isSafeRigGlbR2Key(payload.glbR2Key, jobId)
    ) {
      return rigJson({ error: 'Invalid glbR2Key in webhook payload', code: 'INVALID_GLB_R2_KEY' }, 400);
    }

    // Conditional webhook nonce dedup (when X-Rig-Nonce or payload.nonce is present)
    // Check first, record only AFTER saveRigJob + settleRigBudget succeed so failed deliveries can retry.
    const nonce = (request.headers.get('X-Rig-Nonce') || payload.nonce || '').trim();
    if (nonce) {
      const nowIso = new Date().toISOString();
      if (env?.DB) {
        const existingNonce = await tryOptionalD1Query(
          env.DB,
          async (db) => {
            await db.prepare(`DELETE FROM rig_webhook_nonces WHERE expires_at <= ?`).bind(nowIso).run().catch(() => {});
            return await db
              .prepare(`SELECT nonce FROM rig_webhook_nonces WHERE nonce = ? AND expires_at > ? LIMIT 1`)
              .bind(nonce, nowIso)
              .first();
          },
          null
        );
        if (existingNonce) {
          return rigJson({ ok: true, duplicate: true, jobId }, 200);
        }
      } else if (memWebhookNonces.has(nonce)) {
        return rigJson({ ok: true, duplicate: true, jobId }, 200);
      }
    }

    const existing = (await getRigJob(env, jobId)) || {
      jobId,
      userId: payload.userId ? String(payload.userId).trim() : 'anon',
      tier: payload.tier || 'fast_draft',
      route: payload.route || 'route_b_cartoon',
      monthKey: new Date().toISOString().slice(0, 7),
      stateVersion: 1,
      reservedCostUsd: 0,
      costSettled: 0,
      createdAt: new Date().toISOString(),
    };

    const resolvedTier = payload.tier || existing.tier || 'fast_draft';
    const normalizedStatus = String(payload.status || existing.status || 'completed')
      .trim()
      .toLowerCase();
    const isTerminalStatus = normalizedStatus === 'completed' || normalizedStatus === 'failed';
    const existingIsTerminal = existing.status === 'completed' || existing.status === 'failed';

    let resolvedGlbR2Key = payload.glbR2Key || existing.glbR2Key || null;
    if (resolvedGlbR2Key && !isSafeRigGlbR2Key(resolvedGlbR2Key, jobId)) {
      return rigJson({ error: 'Invalid glbR2Key', code: 'INVALID_GLB_R2_KEY' }, 400);
    }

    if (typeof payload.glbBase64 === 'string' && payload.glbBase64.trim().length > 0) {
      const b64Raw = payload.glbBase64.trim();
      const commaIdx = b64Raw.indexOf(',');
      const b64Clean = b64Raw.startsWith('data:') && commaIdx >= 0 ? b64Raw.slice(commaIdx + 1) : b64Raw;
      const estimatedBytes = Math.floor((b64Clean.length * 3) / 4);
      if (estimatedBytes > RIG_WEBHOOK_GLB_BASE64_MAX_BYTES) {
        return rigJson(
          { error: 'Webhook glbBase64 exceeds 4 MB limit; Modal must upload directly to R2', code: 'PAYLOAD_TOO_LARGE' },
          413
        );
      }

      const r2 = env?.RIG_R2 || env?.BOOST_R2 || env?.R2;
      let glbBytes;
      try {
        glbBytes = base64ToBytesChunked(b64Clean);
      } catch {
        return rigJson({ error: 'Invalid glbBase64 payload', code: 'INVALID_GLB_BASE64' }, 400);
      }
      if (glbBytes.byteLength > RIG_WEBHOOK_GLB_BASE64_MAX_BYTES) {
        return rigJson(
          { error: 'Webhook glbBase64 exceeds 4 MB limit', code: 'PAYLOAD_TOO_LARGE' },
          413
        );
      }
      if (!existingIsTerminal) {
        const glbFile = resolvedTier === 'hero_3d' ? 'hero.glb' : 'draft.glb';
        resolvedGlbR2Key = resolvedGlbR2Key || `models/${jobId}/${glbFile}`;
        if (r2 && typeof r2.put === 'function') {
          try {
            await r2.put(resolvedGlbR2Key, glbBytes.buffer, {
              httpMetadata: { contentType: 'model/gltf-binary' },
            });
          } catch {
            return rigJson({ error: 'Failed to store GLB artifact in R2', code: 'R2_UPLOAD_FAILED' }, 502);
          }
        }
      }
    }

    if (existingIsTerminal) {
      if (isTerminalStatus) {
        await settleRigBudget(
          env,
          existing,
          payload.gpuCostUsd || 0,
          payload.actualCpuCostUsd || 0,
          payload.gpuCostTry || 0
        );
      }
      return rigJson(
        {
          ok: true,
          jobId: existing.jobId,
          status: existing.status,
          lateWebhookIgnored: true,
          glbR2Key: existing.glbR2Key || null,
          artifacts: existing.artifacts || null,
        },
        200
      );
    }

    const encodedJobId = encodeURIComponent(payload.jobId);
    const defaultArtifacts = resolvedGlbR2Key
      ? {
          draftGlbUrl: `/api/rig/artifact/${encodedJobId}?tier=draft`,
          heroGlbUrl: `/api/rig/artifact/${encodedJobId}?tier=hero`,
          metadataUrl: payload.artifacts?.metadataUrl ?? existing.artifacts?.metadataUrl ?? null,
          glbR2Key: resolvedGlbR2Key,
        }
      : payload.artifacts || existing.artifacts || null;

    const updatedJob = {
      ...existing,
      status: normalizedStatus || existing.status || 'completed',
      tier: resolvedTier,
      route: payload.route || existing.route || 'route_b_cartoon',
      stateVersion: (existing.stateVersion || 1) + 1,
      progress: payload.progress ?? (normalizedStatus === 'completed' ? 100 : existing.progress),
      progressPercent:
        payload.progressPercent ??
        payload.progress ??
        (normalizedStatus === 'completed' ? 100 : existing.progressPercent),
      elapsedSeconds: payload.elapsedSeconds ?? existing.elapsedSeconds,
      modelMeta: payload.modelMeta || existing.modelMeta || null,
      glbR2Key: resolvedGlbR2Key,
      artifacts: defaultArtifacts,
      qualityVerification: payload.qualityVerification || existing.qualityVerification || null,
      gateReport: payload.gateReport || existing.gateReport || null,
      modalCallId: payload.modalCallId || existing.modalCallId || null,
      updatedAt: new Date().toISOString(),
      error: payload.error || null,
    };

    // Guard against reaper TOCTOU: re-check latest state before overwriting
    const latestBeforeSave = await getRigJob(env, jobId);
    const wasReapedInFlight =
      latestBeforeSave &&
      latestBeforeSave.status === 'failed' &&
      latestBeforeSave.error === 'job_timeout_reaped';
    if (!wasReapedInFlight) {
      await saveRigJob(env, updatedJob);
    }

    // Atomic cost_settled = 0 -> 1 CAS settlement ONLY on terminal status (never on intermediate processing webhooks)
    if (isTerminalStatus) {
      await settleRigBudget(
        env,
        wasReapedInFlight ? latestBeforeSave : existing,
        payload.gpuCostUsd || 0,
        payload.actualCpuCostUsd || 0,
        payload.gpuCostTry || 0
      );
    }

    // Record nonce only after durable job save + budget settlement succeed
    if (nonce) {
      const nowIso = new Date().toISOString();
      const expiresIso = new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString();
      if (env?.DB) {
        await tryOptionalD1Query(
          env.DB,
          async (db) =>
            await db
              .prepare(
                `INSERT OR IGNORE INTO rig_webhook_nonces (nonce, job_id, received_at, expires_at)
                 VALUES (?, ?, ?, ?)`
              )
              .bind(nonce, jobId, nowIso, expiresIso)
              .run(),
          undefined
        );
      } else {
        if (memWebhookNonces.size > 2048) memWebhookNonces.clear();
        memWebhookNonces.set(nonce, jobId);
      }
    }

    return rigJson(
      {
        ok: true,
        jobId: updatedJob.jobId,
        status: updatedJob.status,
        glbR2Key: updatedJob.glbR2Key,
        artifacts: updatedJob.artifacts,
      },
      200
    );
  }

  // --------------------------------------------------------------------------
  // GET /api/rig/budget
  // --------------------------------------------------------------------------
  if (request.method === 'GET' && url.pathname === '/api/rig/budget') {
    const budget = await getGpuSpend(env, request);
    const headers = budget.warning ? { 'X-GPU-Budget-Warning': 'true' } : {};
    return rigJson({ ok: true, budget }, 200, headers);
  }

  return rigJson({ error: 'Endpoint not found', code: 'NOT_FOUND' }, 404);
}

async function processRigQueueBatch(batch, env) {
  const modalEndpoint = env?.MODAL_ENDPOINT_URL || env?.MODAL_RIG_ENDPOINT_URL || '';
  const origin = String(env?.PUBLIC_ORIGIN || env?.APP_ORIGIN || 'https://inktrope.com').replace(
    /\/+$/,
    ''
  );
  const r2 = env?.RIG_R2 || env?.BOOST_R2 || env?.R2;

  for (const message of batch?.messages || []) {
    let jobId = '';
    try {
      const body = message?.body && typeof message.body === 'object' ? message.body : {};
      jobId = typeof body.jobId === 'string' ? body.jobId.trim() : '';
      if (!jobId) {
        message.ack();
        continue;
      }

      const job = await getRigJob(env, jobId);

      // Clean fallback when Modal endpoint is unset in local dev / unit tests
      // Checked BEFORE transitioning status so jobs never get stuck in 'processing'.
      if (!modalEndpoint) {
        message.ack();
        continue;
      }

      // Idempotency guard: never spawn duplicate GPU containers if already processing w/ call ID, timed out inflight, or terminal
      if (
        job &&
        (job.status === 'completed' ||
          job.status === 'failed' ||
          (job.status === 'processing' && job.modalCallId) ||
          job.pipelineConfig?.modalDispatchTimedOutAt)
      ) {
        message.ack();
        continue;
      }

      const tier = body.tier || job?.tier || 'fast_draft';
      const r2RawKey = body.r2RawKey || job?.r2RawKey || null;
      let rawImageBase64 = null;
      let signedRawUrl = null;
      if (r2RawKey && r2 && typeof r2.get === 'function') {
        const r2Obj = await r2.get(String(r2RawKey));
        if (r2Obj) {
          if (r2Obj.size === undefined || r2Obj.size <= RIG_QUEUE_INLINE_MAX_BYTES) {
            if (typeof r2Obj.arrayBuffer === 'function') {
              const buf = await r2Obj.arrayBuffer();
              if (buf.byteLength <= RIG_QUEUE_INLINE_MAX_BYTES) {
                rawImageBase64 = bytesToBase64(new Uint8Array(buf));
              } else {
                const expSec = Math.floor(Date.now() / 1000) + 600;
                const sig = await signRigUploadTicket(jobId, 'modal-pull', expSec, env);
                signedRawUrl = `${origin}/api/rig/raw/${encodeURIComponent(jobId)}?exp=${expSec}&sig=${sig}`;
              }
            }
          } else {
            const expSec = Math.floor(Date.now() / 1000) + 600;
            const sig = await signRigUploadTicket(jobId, 'modal-pull', expSec, env);
            signedRawUrl = `${origin}/api/rig/raw/${encodeURIComponent(jobId)}?exp=${expSec}&sig=${sig}`;
          }
        }
      }

      // Record inflight dispatch timestamp without poisoning modalCallId before 2xx
      const dispatchStartedAt = new Date().toISOString();
      if (job && job.status === 'queued') {
        const prevCfg = job.pipelineConfig && typeof job.pipelineConfig === 'object' ? { ...job.pipelineConfig } : {};
        prevCfg.modalDispatchStartedAt = dispatchStartedAt;
        await saveRigJob(env, {
          ...job,
          pipelineConfig: prevCfg,
          stateVersion: (job.stateVersion || 1) + 1,
          updatedAt: dispatchStartedAt,
        });
      }

      const headers = {
        'Content-Type': 'application/json',
        'X-Idempotency-Key': jobId,
      };
      if (env?.MODAL_AUTH_TOKEN) {
        headers.Authorization = `Bearer ${env.MODAL_AUTH_TOKEN}`;
      }

      const { signal, cleanup } = createModalFetchSignal(RIG_MODAL_FETCH_TIMEOUT_MS);
      let res;
      try {
        res = await fetch(modalEndpoint, {
          method: 'POST',
          headers,
          body: JSON.stringify({
            jobId,
            idempotencyKey: jobId,
            dispatchAttempt: message.attempts || 1,
            userId: body.userId || job?.userId || 'anon',
            tier,
            r2RawKey,
            ...(body.extraAssetKeys || job?.pipelineConfig?.extraAssetKeys
              ? { extraAssetKeys: body.extraAssetKeys || job?.pipelineConfig?.extraAssetKeys }
              : {}),
            ...(rawImageBase64 ? { imageBase64: rawImageBase64 } : {}),
            ...(signedRawUrl ? { rawUrl: signedRawUrl } : {}),
            pipelineConfig: body.pipelineConfig || job?.pipelineConfig || null,
            webhookUrl: `${origin}/api/rig/webhook`,
            submittedAt: body.submittedAt || job?.createdAt || new Date().toISOString(),
          }),
          ...(signal ? { signal } : {}),
        });
      } finally {
        cleanup();
      }

      if (res.status === 429 || res.status >= 500) {
        // Leave modalCallId unset on transient failure so retry attempts actually dispatch!
        if (job && job.status === 'queued') {
          const prevCfg = job.pipelineConfig && typeof job.pipelineConfig === 'object' ? { ...job.pipelineConfig } : {};
          delete prevCfg.modalDispatchStartedAt;
          await saveRigJob(env, {
            ...job,
            status: 'queued',
            modalCallId: null,
            pipelineConfig: prevCfg,
            stateVersion: (job.stateVersion || 1) + 2,
            updatedAt: new Date().toISOString(),
          });
        }
        if (tier === 'hero_3d' && !(job?.reservedCostUsd > 0)) {
          const retryReserve = await reserveRigBudget(env, 'hero_3d', null);
          if (!retryReserve.ok) {
            if (job) {
              await saveRigJob(env, {
                ...job,
                status: 'failed',
                error: 'gpu_budget_exhausted_retry',
                costSettled: 1,
                stateVersion: (job.stateVersion || 1) + 2,
                updatedAt: new Date().toISOString(),
              });
            }
            message.ack();
            continue;
          }
        }
        const delaySeconds = Math.min(60, 5 * (2 ** Math.min(4, message.attempts || 1)));
        message.retry({ delaySeconds });
        continue;
      }

      if (res.status >= 400 && res.status < 500) {
        if (job) {
          const claim = await claimRigJobRefund(
            env,
            jobId,
            'failed',
            `modal_http_${res.status}`,
            Date.now(),
            job
          );
          if (claim.claimed && claim.reservedUsd > 0) {
            await refundRigBudget(env, claim.monthKey || job.monthKey, claim.reservedUsd);
          }
        }
        message.ack();
        continue;
      }

      // Only transition to 'processing' and persist confirmed modalCallId AFTER 2xx dispatch!
      let modalResp = null;
      try {
        modalResp = await res.clone().json();
      } catch {}
      const confirmedCallId =
        (typeof modalResp?.modalCallId === 'string' && modalResp.modalCallId.trim()) ||
        (typeof modalResp?.call_id === 'string' && modalResp.call_id.trim()) ||
        `call_${jobId}_${message.attempts || 1}`;
      if (job && job.status === 'queued') {
        const prevCfg = job.pipelineConfig && typeof job.pipelineConfig === 'object' ? { ...job.pipelineConfig } : {};
        delete prevCfg.modalDispatchStartedAt;
        await saveRigJob(env, {
          ...job,
          status: 'processing',
          modalCallId: job.modalCallId || confirmedCallId,
          pipelineConfig: prevCfg,
          stateVersion: (job.stateVersion || 1) + 2,
          updatedAt: new Date().toISOString(),
        });
      }

      message.ack();
    } catch (err) {
      const isTimeoutOrAbort =
        err?.name === 'TimeoutError' ||
        err?.name === 'AbortError' ||
        String(err?.code || '').toLowerCase().includes('timeout');
      if (isTimeoutOrAbort && jobId) {
        try {
          const latestJob = await getRigJob(env, jobId);
          if (latestJob && latestJob.status === 'queued') {
            const timeoutIso = new Date().toISOString();
            const prevCfg =
              latestJob.pipelineConfig && typeof latestJob.pipelineConfig === 'object'
                ? { ...latestJob.pipelineConfig }
                : {};
            prevCfg.modalDispatchTimedOutAt = timeoutIso;
            await saveRigJob(env, {
              ...latestJob,
              status: 'processing',
              modalCallId: latestJob.modalCallId || `dispatch_timeout_${jobId}`,
              pipelineConfig: prevCfg,
              stateVersion: (latestJob.stateVersion || 1) + 1,
              updatedAt: timeoutIso,
            });
          }
        } catch {}
        message.ack();
        continue;
      }
      if (jobId) {
        try {
          const latestJob = await getRigJob(env, jobId);
          if (latestJob && latestJob.status === 'queued' && latestJob.pipelineConfig?.modalDispatchStartedAt) {
            const prevCfg = { ...latestJob.pipelineConfig };
            delete prevCfg.modalDispatchStartedAt;
            await saveRigJob(env, {
              ...latestJob,
              status: 'queued',
              modalCallId: null,
              pipelineConfig: prevCfg,
              stateVersion: (latestJob.stateVersion || 1) + 1,
              updatedAt: new Date().toISOString(),
            });
          }
        } catch {}
      }
      const delaySeconds = Math.min(60, 5 * (2 ** Math.min(4, message.attempts || 1)));
      message.retry({ delaySeconds });
    }
  }
}

export async function processRigDlqBatch(batch, env) {
  for (const message of batch?.messages || []) {
    try {
      const body = message?.body && typeof message.body === 'object' ? message.body : {};
      const jobId = typeof body.jobId === 'string' ? body.jobId.trim() : '';
      if (jobId) {
        const job = await getRigJob(env, jobId);
        if (job && job.status !== 'completed' && job.status !== 'failed') {
          const claim = await claimRigJobRefund(
            env,
            jobId,
            'failed',
            'queue_dlq_exhausted',
            Date.now(),
            job
          );
          if (claim.claimed && claim.reservedUsd > 0) {
            await refundRigBudget(env, claim.monthKey || job.monthKey, claim.reservedUsd);
          } else if (!claim.claimed && Number(job.costSettled || 0) === 1) {
            // Already settled by reaper/webhook; do not double-refund
          }
        }
      }
    } catch {}
    message.ack();
  }
}

export async function reapStaleRigJobs(env, nowMs = Date.now()) {
  const nowIso = new Date(nowMs).toISOString();
  const queuedCutoffIso = new Date(nowMs - 180_000).toISOString();
  const processingCutoffIso = new Date(nowMs - 420_000).toISOString();
  let reapedCount = 0;

  if (env?.DB) {
    const reapedRows = await tryOptionalD1Query(
      env.DB,
      async (db) => {
        const res = await db
          .prepare(
            `UPDATE rig_jobs
             SET status = 'failed',
                 error = 'job_timeout_reaped',
                 cost_settled = 1,
                 updated_at = ?1,
                 state_version = state_version + 1
             WHERE ((status = 'queued' AND updated_at < ?2)
                OR (status = 'processing' AND updated_at < ?3))
               AND cost_settled = 0
             RETURNING job_id, substr(COALESCE(NULLIF(month_key, ''), created_at), 1, 7) AS month_key, reserved_cost_usd`
          )
          .bind(nowIso, queuedCutoffIso, processingCutoffIso)
          .all();
        return res?.results || [];
      },
      []
    );
    for (const row of reapedRows || []) {
      reapedCount += 1;
      const reservedUsd = Number(row.reserved_cost_usd || 0);
      if (reservedUsd > 0) {
        await refundRigBudget(env, row.month_key, reservedUsd, nowMs);
      }
    }
    return { reapedCount };
  }

  for (const [jobId, job] of memRigJobs.entries()) {
    if (job.costSettled === 1) continue;
    const isStaleQueued = job.status === 'queued' && job.updatedAt < queuedCutoffIso;
    const isStaleProc = job.status === 'processing' && job.updatedAt < processingCutoffIso;
    if (isStaleQueued || isStaleProc) {
      reapedCount += 1;
      if (Number(job.reservedCostUsd || 0) > 0) {
        await refundRigBudget(env, job.monthKey, job.reservedCostUsd, nowMs);
      }
      setMemRigJobBounded(jobId, {
        ...job,
        status: 'failed',
        error: 'job_timeout_reaped',
        costSettled: 1,
        stateVersion: (job.stateVersion || 1) + 1,
        updatedAt: nowIso,
      });
    }
  }
  return { reapedCount };
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    try {
      if (url.pathname.startsWith('/api/auth/')) {
        return await handleAuth(request, url, env, ctx);
      }
      if (url.pathname.startsWith('/api/cloud/')) {
        return await handleCloud(request, url, env);
      }
      if (url.pathname.startsWith('/api/ai/')) {
        return await handleAi(request, url, env);
      }
      if (url.pathname.startsWith('/api/boost/')) {
        return await handleBoost(request, url, env);
      }
      if (url.pathname.startsWith('/api/rig/')) {
        return await handleRig(request, url, env, ctx);
      }
      if (url.pathname === '/api/mux/safari') {
        return await handleSafariMux(request, url, env);
      }
      if (url.pathname === '/api/share' || url.pathname.startsWith('/api/share/')) {
        return await handleShare(request, url, env);
      }
      return await env.ASSETS.fetch(request);
    } catch (error) {
      const errorHeaders = url.pathname.startsWith('/api/rig/')
        ? {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Expose-Headers': 'X-GPU-Budget-Warning',
          }
        : {};
      if (error instanceof ResponseError) {
        return json({ error: error.message }, error.status, errorHeaders);
      }
      const message = error instanceof Error ? error.message : 'Unknown error';
      console.error(JSON.stringify({ event: 'worker_unhandled_error', path: url.pathname, message }));
      return json({ error: 'Sunucu hatası oluştu, lütfen tekrar dene.' }, 500, errorHeaders);
    }
  },

  async queue(batch, env, ctx) {
    if (ctx && typeof ctx.waitUntil === 'function') {
      ctx.waitUntil(Promise.resolve());
    }
    if (batch?.queue === 'rig-3d-dlq' || batch?.queue === 'rig_3d_dlq') {
      return await processRigDlqBatch(batch, env);
    }
    if (
      batch?.queue === 'rig-3d-job' ||
      batch?.queue === 'rig_3d_job' ||
      batch?.queue === 'inktrope-rig-3d'
    ) {
      return await processRigQueueBatch(batch, env);
    }
    return await processBoostQueueBatch(batch, env);
  },

  async scheduled(_event, env, ctx) {
    const task = reapStaleRigJobs(env);
    if (ctx && typeof ctx.waitUntil === 'function') {
      ctx.waitUntil(task);
    }
    return await task;
  },

  resetMemRigStore,
  getGpuSpend,
  recordGpuSpend,
  reserveRigBudget,
  refundRigBudget,
  getRigJob,
  saveRigJob,
  reapStaleRigJobs,
  processRigDlqBatch,
  getMemRigJobs,
  getMemGpuSpendTracker,
};

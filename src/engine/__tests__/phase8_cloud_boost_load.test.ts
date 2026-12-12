import { beforeAll, describe, expect, it, vi } from 'vitest';
import worker from '../../../worker/index.js';
import {
  BOOST_RECIPE_MAX_BYTES,
  prepareBoostRecipePayload,
  submitAndPollBoostRender,
} from '../boostClient';
import { exportVideoWithBoostOrLocal } from '../exportEngine';
import {
  RECIPE_JSON_MAX_BYTES,
  compileMultiSceneDirectorPlan,
  type MultiSceneSpecInput,
} from '../multiSceneDirector';
import type { OpfsAccessHandleLike } from '../opfsWriterWorker';

interface NodeFsLike {
  readFileSync: (path: string, encoding: string) => string;
}

interface NodePathLike {
  join: (...parts: string[]) => string;
  resolve: (...parts: string[]) => string;
}

let fsMod!: NodeFsLike;
let pathMod!: NodePathLike;
let REPO_ROOT = '.';

beforeAll(async () => {
  const fsSpec = `node:${'fs'}`;
  const pathSpec = `node:${'path'}`;
  fsMod = (await import(/* @vite-ignore */ fsSpec)) as NodeFsLike;
  pathMod = (await import(/* @vite-ignore */ pathSpec)) as NodePathLike;
  REPO_ROOT = pathMod.resolve('.');
});

function countBindArgumentsInSource(source: string): Array<{ line: number; argCount: number; snippet: string }> {
  const results: Array<{ line: number; argCount: number; snippet: string }> = [];
  let idx = 0;

  while (idx < source.length) {
    const matchIdx = source.indexOf('.bind(', idx);
    if (matchIdx === -1) break;

    const line = source.slice(0, matchIdx).split('\n').length;
    let cursor = matchIdx + '.bind('.length;
    let depth = 1;
    let argCount = 0;
    let hasTokens = false;
    let quote: string | null = null;

    while (cursor < source.length && depth > 0) {
      const ch = source[cursor];
      const prev = cursor > 0 ? source[cursor - 1] : '';

      if (quote) {
        if (ch === quote && prev !== '\\') {
          quote = null;
        }
      } else if (ch === "'" || ch === '"' || ch === '`') {
        quote = ch;
        hasTokens = true;
      } else if (ch === '(' || ch === '[' || ch === '{') {
        depth += 1;
        hasTokens = true;
      } else if (ch === ')' || ch === ']' || ch === '}') {
        depth -= 1;
        if (depth === 0) {
          if (hasTokens) argCount += 1;
          break;
        }
      } else if (ch === ',' && depth === 1) {
        argCount += 1;
        hasTokens = false;
      } else if (!/\s/.test(ch)) {
        hasTokens = true;
      }
      cursor += 1;
    }

    results.push({
      line,
      argCount,
      snippet: source.slice(matchIdx, Math.min(source.length, cursor + 1)).replace(/\s+/g, ' ').slice(0, 100),
    });
    idx = cursor + 1;
  }

  return results;
}

interface BoostJobRow {
  job_id: string;
  actor_key: string;
  status: string;
  provider: string;
  recipe_r2_key: string | null;
  output_r2_key: string | null;
  error_code: string | null;
  created_at: string;
  updated_at: string;
}

interface BoostBudgetRow {
  month_key: string;
  runpod_spent_usd: number;
  runpod_cap_usd: number;
  modal_spent_usd: number;
  modal_soft_cap_usd: number;
  updated_at: string;
}

interface BoostAssetRow {
  asset_id: string;
  actor_key: string;
  r2_key: string;
  content_type: string;
  size_bytes: number;
  created_at: string;
}

function createMockD1() {
  const boostJobs = new Map<string, BoostJobRow>();
  const boostBudget = new Map<string, BoostBudgetRow>();
  const boostAssets = new Map<string, BoostAssetRow>();
  const rateLimits = new Map<string, { hit_count: number; reset_at: number }>();
  const bindCounts: number[] = [];

  const db = {
    boostJobs,
    boostBudget,
    boostAssets,
    rateLimits,
    bindCounts,
    prepare(sql: string) {
      let args: unknown[] = [];
      const stmt = {
        bind(...params: unknown[]) {
          args = params;
          bindCounts.push(params.length);
          return stmt;
        },
        async run() {
          const normalized = sql.replace(/\s+/g, ' ').trim();

          if (normalized.startsWith('DELETE FROM edge_rate_limits')) {
            const cutoff = Number(args[0]);
            for (const [k, v] of rateLimits.entries()) {
              if (v.reset_at <= cutoff) rateLimits.delete(k);
            }
            return { meta: { changes: 0 } };
          }

          if (
            normalized.startsWith(
              'INSERT OR IGNORE INTO boost_monthly_budget (month_key, runpod_spent_usd, runpod_cap_usd, modal_spent_usd, modal_soft_cap_usd, updated_at)'
            )
          ) {
            const [monthKey, runpodCap, modalSoftCap, updatedAt] = args as [
              string,
              number,
              number,
              string,
            ];
            if (!boostBudget.has(monthKey)) {
              boostBudget.set(monthKey, {
                month_key: monthKey,
                runpod_spent_usd: 0,
                runpod_cap_usd: Number(runpodCap),
                modal_spent_usd: 0,
                modal_soft_cap_usd: Number(modalSoftCap),
                updated_at: String(updatedAt),
              });
              return { meta: { changes: 1 } };
            }
            return { meta: { changes: 0 } };
          }

          if (
            normalized.startsWith(
              'UPDATE boost_monthly_budget SET runpod_spent_usd = runpod_spent_usd + ?'
            )
          ) {
            const [estCost, updatedAt, monthKey, estCheck] = args as [number, string, string, number];
            const row = boostBudget.get(monthKey);
            if (!row) return { meta: { changes: 0 } };
            if (row.runpod_spent_usd + Number(estCheck) <= row.runpod_cap_usd + 1e-9) {
              row.runpod_spent_usd = Number((row.runpod_spent_usd + Number(estCost)).toFixed(6));
              row.updated_at = String(updatedAt);
              return { meta: { changes: 1 } };
            }
            return { meta: { changes: 0 } };
          }

          if (
            normalized.startsWith(
              'UPDATE boost_monthly_budget SET modal_spent_usd = modal_spent_usd + ?'
            )
          ) {
            const [estCost, updatedAt, monthKey, estCheck] = args as [number, string, string, number];
            const row = boostBudget.get(monthKey);
            if (!row) return { meta: { changes: 0 } };
            if (row.modal_spent_usd + Number(estCheck) <= row.modal_soft_cap_usd + 1e-9) {
              row.modal_spent_usd = Number((row.modal_spent_usd + Number(estCost)).toFixed(6));
              row.updated_at = String(updatedAt);
              return { meta: { changes: 1 } };
            }
            return { meta: { changes: 0 } };
          }

          if (
            normalized.startsWith(
              'UPDATE boost_monthly_budget SET runpod_spent_usd = MAX(0, runpod_spent_usd - ?)'
            )
          ) {
            const [amount, updatedAt, monthKey] = args as [number, string, string];
            const row = boostBudget.get(monthKey);
            if (!row) return { meta: { changes: 0 } };
            row.runpod_spent_usd = Number(Math.max(0, row.runpod_spent_usd - Number(amount)).toFixed(6));
            row.updated_at = String(updatedAt);
            return { meta: { changes: 1 } };
          }

          if (
            normalized.startsWith(
              'UPDATE boost_monthly_budget SET modal_spent_usd = MAX(0, modal_spent_usd - ?)'
            )
          ) {
            const [amount, updatedAt, monthKey] = args as [number, string, string];
            const row = boostBudget.get(monthKey);
            if (!row) return { meta: { changes: 0 } };
            row.modal_spent_usd = Number(Math.max(0, row.modal_spent_usd - Number(amount)).toFixed(6));
            row.updated_at = String(updatedAt);
            return { meta: { changes: 1 } };
          }

          if (
            normalized.startsWith(
              'INSERT INTO boost_jobs (job_id, actor_key, status, provider, recipe_r2_key, created_at, updated_at)'
            )
          ) {
            const [jobId, actorKey, status, provider, recipeR2Key, createdAt, updatedAt] = args as [
              string,
              string,
              string,
              string,
              string,
              string,
              string,
            ];
            boostJobs.set(jobId, {
              job_id: jobId,
              actor_key: actorKey,
              status,
              provider,
              recipe_r2_key: recipeR2Key,
              output_r2_key: null,
              error_code: null,
              created_at: String(createdAt),
              updated_at: String(updatedAt),
            });
            return { meta: { changes: 1 } };
          }

          if (normalized.startsWith('UPDATE boost_jobs SET status')) {
            const [status, outputR2Key, errorCode, updatedAt, jobId] = args as [
              string,
              string | null,
              string | null,
              string,
              string,
            ];
            const row = boostJobs.get(jobId);
            if (!row) return { meta: { changes: 0 } };
            row.status = status;
            if (outputR2Key !== null) row.output_r2_key = outputR2Key;
            row.error_code = errorCode;
            row.updated_at = String(updatedAt);
            return { meta: { changes: 1 } };
          }

          if (
            normalized.startsWith(
              'INSERT INTO boost_assets (asset_id, actor_key, r2_key, content_type, size_bytes, created_at)'
            )
          ) {
            const [assetId, actorKey, r2Key, contentType, sizeBytes, createdAt] = args as [
              string,
              string,
              string,
              string,
              number,
              string,
            ];
            boostAssets.set(assetId, {
              asset_id: assetId,
              actor_key: actorKey,
              r2_key: r2Key,
              content_type: contentType,
              size_bytes: Number(sizeBytes),
              created_at: String(createdAt),
            });
            return { meta: { changes: 1 } };
          }

          return { meta: { changes: 0 } };
        },
        async first() {
          const normalized = sql.replace(/\s+/g, ' ').trim();

          if (normalized.startsWith('INSERT INTO edge_rate_limits')) {
            const [bucketKey, newResetAt, nowMs] = args as [string, number, number];
            const existing = rateLimits.get(bucketKey);
            if (!existing || existing.reset_at <= Number(nowMs)) {
              const row = { hit_count: 1, reset_at: Number(newResetAt) };
              rateLimits.set(bucketKey, row);
              return row;
            }
            existing.hit_count += 1;
            return { ...existing };
          }

          if (normalized.includes('FROM boost_jobs WHERE job_id = ?')) {
            const jobId = String(args[0]);
            const row = boostJobs.get(jobId);
            return row ? { ...row } : null;
          }

          return null;
        },
      };
      return stmt;
    },
  };

  return db;
}

function createMockR2() {
  const objects = new Map<string, { bytes: Uint8Array; contentType: string }>();

  return {
    objects,
    async put(
      key: string,
      value: string | ArrayBuffer | ArrayBufferView,
      opts?: { httpMetadata?: { contentType?: string } }
    ) {
      let bytes: Uint8Array;
      if (typeof value === 'string') {
        bytes = new TextEncoder().encode(value);
      } else if (ArrayBuffer.isView(value)) {
        bytes = new Uint8Array(value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength));
      } else {
        bytes = new Uint8Array(value.slice(0));
      }
      objects.set(key, {
        bytes,
        contentType: opts?.httpMetadata?.contentType ?? 'application/octet-stream',
      });
    },
    async get(key: string) {
      const entry = objects.get(key);
      if (!entry) return null;
      return {
        body: entry.bytes,
        httpMetadata: { contentType: entry.contentType },
        async text() {
          return new TextDecoder().decode(entry.bytes);
        },
        async arrayBuffer() {
          return entry.bytes.buffer.slice(entry.bytes.byteOffset, entry.bytes.byteOffset + entry.bytes.byteLength);
        },
      };
    },
  };
}

function createMockQueue() {
  const messages: Array<{
    id: string;
    body: unknown;
    attempts: number;
    ack: ReturnType<typeof vi.fn>;
    retry: ReturnType<typeof vi.fn>;
  }> = [];

  return {
    messages,
    async send(body: unknown) {
      messages.push({
        id: `qmsg-${messages.length + 1}`,
        body,
        attempts: 1,
        ack: vi.fn(),
        retry: vi.fn(),
      });
    },
  };
}

function createMockOpfsHandle(): OpfsAccessHandleLike & { getFile(): Promise<Blob> } {
  const chunks: Uint8Array[] = [];
  return {
    write(buffer: BufferSource | Uint8Array) {
      const view =
        buffer instanceof Uint8Array
          ? new Uint8Array(buffer)
          : ArrayBuffer.isView(buffer)
            ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
            : new Uint8Array(buffer);
      chunks.push(view);
      return view.byteLength;
    },
    flush() {},
    close() {},
    async getFile() {
      const total = chunks.reduce((s, c) => s + c.byteLength, 0);
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return new Blob([out]);
    },
  };
}

describe('Phase 8: Cloud Boost Infrastructure, Worker Queue, 10x10 Contract & Concurrent Load', () => {
  describe('1. wrangler.jsonc, 0005_boost_and_render_jobs.sql & D1 bind safety', () => {
    it('verifies wrangler.jsonc bindings, observability, and budget vars', () => {
      const raw = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'wrangler.jsonc'), 'utf8');
      const config = JSON.parse(raw) as {
        d1_databases: Array<{ binding: string; database_name: string }>;
        r2_buckets: Array<{ binding: string; bucket_name: string }>;
        queues: {
          producers: Array<{ binding: string; queue: string }>;
          consumers: Array<{ queue: string; max_batch_size: number; max_retries: number }>;
        };
        ai: { binding: string };
        observability: { enabled: boolean; traces?: { enabled: boolean } };
        vars: Record<string, string>;
      };

      expect(config.r2_buckets).toEqual(
        expect.arrayContaining([
          expect.objectContaining({ binding: 'BOOST_R2', bucket_name: 'inktrope-boost-artifacts' }),
        ])
      );
      expect(config.queues.producers).toEqual(
        expect.arrayContaining([
          expect.objectContaining({ binding: 'BOOST_QUEUE', queue: 'inktrope-boost-render' }),
        ])
      );
      expect(config.queues.consumers).toEqual(
        expect.arrayContaining([
          expect.objectContaining({ queue: 'inktrope-boost-render' }),
        ])
      );
      expect(config.d1_databases).toEqual(
        expect.arrayContaining([expect.objectContaining({ binding: 'DB' })])
      );
      expect(config.ai).toEqual({ binding: 'AI' });
      expect(config.observability.enabled).toBe(true);
      expect(config.observability.traces?.enabled).toBe(true);

      expect(config.vars.MODAL_SOFT_CAP_USD).toBe('27.50');
      expect(config.vars.MODAL_MAX_L4_GPUS).toBe('10');
      expect(config.vars.RUNPOD_MONTHLY_CAP_USD).toBe('8.50');
      expect(config.vars.HETZNER_MONTHLY_EUR).toBe('16.49');
    });

    it('verifies 0005_boost_and_render_jobs.sql schema and asserts every .bind(...) in worker/index.js has <= 12 args', () => {
      const sql = fsMod.readFileSync(
        pathMod.join(REPO_ROOT, 'migrations/0005_boost_and_render_jobs.sql'),
        'utf8'
      );
      expect(sql).toContain('CREATE TABLE IF NOT EXISTS boost_jobs');
      expect(sql).toContain('CREATE TABLE IF NOT EXISTS boost_monthly_budget');
      expect(sql).toContain('CREATE TABLE IF NOT EXISTS boost_assets');

      const workerSrc = fsMod.readFileSync(pathMod.join(REPO_ROOT, 'worker/index.js'), 'utf8');
      const bindCalls = countBindArgumentsInSource(workerSrc);
      expect(bindCalls.length).toBeGreaterThan(0);

      for (const call of bindCalls) {
        expect(
          call.argCount,
          `Line ${call.line} exceeded 12 bind args: ${call.snippet}`
        ).toBeLessThanOrEqual(12);
      }
    });
  });

  describe('2. Worker /api/boost/*, /api/mux/safari & queue() consumer', () => {
    it('handles POST /api/boost/submit (413 >2 MiB, HTTP 200 fallback when backend or BOOST_QUEUE missing, 202 queued when configured)', async () => {
      const db = createMockD1();
      const r2 = createMockR2();
      const queue = createMockQueue();

      // 1. > 2 MiB returns 413
      const oversizedPayload = JSON.stringify({ pad: 'x'.repeat(BOOST_RECIPE_MAX_BYTES + 128) });
      const oversizedRes = await worker.fetch(
        new Request('https://inktrope.com/api/boost/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.1' },
          body: oversizedPayload,
        }),
        { DB: db, BOOST_R2: r2 },
        { waitUntil: vi.fn() }
      );
      expect(oversizedRes.status).toBe(413);
      const oversizedJson = (await oversizedRes.json()) as { error: string };
      expect(oversizedJson.error).toBe('RECIPE_TOO_LARGE');

      // 2a. Missing backend URL (even with BOOST_QUEUE present) returns HTTP 200 fallback without enqueueing
      const missingUrlRes = await worker.fetch(
        new Request('https://inktrope.com/api/boost/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.2' },
          body: JSON.stringify({ fps: 24, frames: 12 }),
        }),
        { DB: db, BOOST_R2: r2, BOOST_QUEUE: queue },
        { waitUntil: vi.fn() }
      );
      expect(missingUrlRes.status).toBe(200);
      expect((await missingUrlRes.json()) as { fallback: string; reason: string }).toMatchObject({
        fallback: 'local-webcodecs',
        reason: 'no_boost_backend_configured',
      });
      expect(queue.messages.length).toBe(0);

      // 2b. Missing BOOST_QUEUE (even with HETZNER_TUNNEL_URL present) returns HTTP 200 fallback without enqueueing
      const missingQueueRes = await worker.fetch(
        new Request('https://inktrope.com/api/boost/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.3' },
          body: JSON.stringify({ fps: 24, frames: 12 }),
        }),
        { DB: db, BOOST_R2: r2, HETZNER_TUNNEL_URL: 'https://hetzner-render.example.com' },
        { waitUntil: vi.fn() }
      );
      expect(missingQueueRes.status).toBe(200);
      expect((await missingQueueRes.json()) as { fallback: string; reason: string }).toMatchObject({
        fallback: 'local-webcodecs',
        reason: 'no_boost_backend_configured',
      });

      // 3. Configured backend (HETZNER_TUNNEL_URL + BOOST_QUEUE) stores recipe in R2, inserts D1 row (<= 12 binds), enqueues, returns 202
      const configuredRes = await worker.fetch(
        new Request('https://inktrope.com/api/boost/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.4' },
          body: JSON.stringify({ fps: 24, frames: 24 }),
        }),
        {
          DB: db,
          BOOST_R2: r2,
          BOOST_QUEUE: queue,
          HETZNER_TUNNEL_URL: 'https://hetzner-render.example.com',
        },
        { waitUntil: vi.fn() }
      );
      expect(configuredRes.status).toBe(202);
      const configuredJson = (await configuredRes.json()) as {
        ok: boolean;
        jobId: string;
        status: string;
        provider: string;
      };
      expect(configuredJson.ok).toBe(true);
      expect(configuredJson.status).toBe('queued');
      expect(configuredJson.provider).toBe('hetzner');
      expect(queue.messages.length).toBe(1);
      expect(db.boostJobs.has(configuredJson.jobId)).toBe(true);
      for (const cnt of db.bindCounts) {
        expect(cnt).toBeLessThanOrEqual(12);
      }

      const jobRow = db.boostJobs.get(configuredJson.jobId)!;
      expect(r2.objects.has(jobRow.recipe_r2_key!)).toBe(true);
    });

    it('supports boostClient route aliases, actor_key isolation, malformed multipart 400, Safari mux 32 MiB 413, and queue budget refunds', async () => {
      const db = createMockD1();
      const r2 = createMockR2();
      const queue = createMockQueue();
      const env = {
        DB: db,
        BOOST_R2: r2,
        BOOST_QUEUE: queue,
        MODAL_ENDPOINT_URL: 'https://modal.example.com/render',
        HETZNER_TUNNEL_URL: 'https://hetzner-render.example.com',
        HETZNER_AUTH_TOKEN: 'secret-token',
      };

      const ownerHeaders = { 'CF-Connecting-IP': '198.51.100.10' };
      const otherActorHeaders = { 'CF-Connecting-IP': '198.51.100.99' };

      // 1. Upload via /api/boost/render-multipart alias & verify malformed multipart returns 400
      const malformedUploadRes = await worker.fetch(
        new Request('https://inktrope.com/api/boost/render-multipart', {
          method: 'POST',
          headers: {
            'Content-Type': 'multipart/form-data; boundary=----broken',
            ...ownerHeaders,
          },
          body: 'not-valid-multipart-payload',
        }),
        env,
        { waitUntil: vi.fn() }
      );
      expect(malformedUploadRes.status).toBe(400);

      const assetBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4]);
      const uploadRes = await worker.fetch(
        new Request('https://inktrope.com/api/boost/render-multipart', {
          method: 'POST',
          headers: {
            'Content-Type': 'image/png',
            ...ownerHeaders,
          },
          body: assetBytes,
        }),
        env,
        { waitUntil: vi.fn() }
      );
      expect(uploadRes.status).toBe(200);
      const uploadJson = (await uploadRes.json()) as {
        ok: boolean;
        assetId: string;
        r2Key: string;
        sizeBytes: number;
      };
      expect(uploadJson.ok).toBe(true);
      expect(uploadJson.sizeBytes).toBe(assetBytes.byteLength);
      expect(r2.objects.has(uploadJson.r2Key)).toBe(true);
      expect(db.boostAssets.get(uploadJson.assetId)?.content_type).toBe('image/png');

      // 2. Submit via /api/boost/render alias
      const submitRes = await worker.fetch(
        new Request('https://inktrope.com/api/boost/render', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...ownerHeaders },
          body: JSON.stringify({ title: 'queue-test', fps: 24 }),
        }),
        env,
        { waitUntil: vi.fn() }
      );
      expect(submitRes.status).toBe(202);
      const { jobId } = (await submitRes.json()) as { jobId: string };

      // 3. Status via /api/boost/jobs/:jobId alias (owner sees 200, different actor gets 404)
      const ownerStatusRes = await worker.fetch(
        new Request(`https://inktrope.com/api/boost/jobs/${jobId}`, { headers: ownerHeaders }),
        env,
        { waitUntil: vi.fn() }
      );
      expect(ownerStatusRes.status).toBe(200);
      expect((await ownerStatusRes.json()) as { status: string }).toMatchObject({
        jobId,
        status: 'queued',
        outputUrl: null,
      });

      const otherStatusRes = await worker.fetch(
        new Request(`https://inktrope.com/api/boost/jobs/${jobId}`, { headers: otherActorHeaders }),
        env,
        { waitUntil: vi.fn() }
      );
      expect(otherStatusRes.status).toBe(404);

      // 4. Process queue batch with mocked upstream render + safari mux fetch
      const renderedMp4 = new Uint8Array([0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 9, 9]);
      const muxedMp4 = new Uint8Array([0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 7, 7]);
      const originalFetch = globalThis.fetch;

      const upstreamFetchMock = vi.fn<typeof fetch>(async (input) => {
        const u = String(input);
        if (u.endsWith('/api/v1/boost/render')) {
          return new Response(renderedMp4, {
            status: 200,
            headers: { 'Content-Type': 'video/mp4' },
          });
        }
        if (u.endsWith('/api/v1/mux/safari')) {
          return new Response(muxedMp4, {
            status: 200,
            headers: { 'Content-Type': 'video/mp4' },
          });
        }
        throw new Error(`Unexpected upstream URL: ${u}`);
      });

      vi.stubGlobal('fetch', upstreamFetchMock);
      try {
        await (worker as unknown as { queue: (b: unknown, e: unknown, c: unknown) => Promise<void> }).queue(
          { messages: queue.messages },
          env,
          { waitUntil: vi.fn() }
        );
        expect(queue.messages[0].ack).toHaveBeenCalledTimes(1);

        // 5. Status after queue -> completed
        const doneStatusRes = await worker.fetch(
          new Request(`https://inktrope.com/api/boost/status/${jobId}`, { headers: ownerHeaders }),
          env,
          { waitUntil: vi.fn() }
        );
        expect(doneStatusRes.status).toBe(200);
        expect((await doneStatusRes.json()) as { status: string; outputUrl: string }).toMatchObject({
          jobId,
          status: 'completed',
          outputUrl: `/api/boost/output/${jobId}`,
        });

        // 6. Output download from R2 (owner 200, different actor 404)
        const otherOutputRes = await worker.fetch(
          new Request(`https://inktrope.com/api/boost/output/${jobId}`, { headers: otherActorHeaders }),
          env,
          { waitUntil: vi.fn() }
        );
        expect(otherOutputRes.status).toBe(404);

        const outputRes = await worker.fetch(
          new Request(`https://inktrope.com/api/boost/output/${jobId}`, { headers: ownerHeaders }),
          env,
          { waitUntil: vi.fn() }
        );
        expect(outputRes.status).toBe(200);
        expect(outputRes.headers.get('Content-Type')).toBe('video/mp4');
        const downloadedBytes = new Uint8Array(await outputRes.arrayBuffer());
        expect(Array.from(downloadedBytes)).toEqual(Array.from(renderedMp4));

        // 7. POST /api/mux/safari (configured) + 32 MiB oversize 413
        const safariMuxRes = await worker.fetch(
          new Request('https://inktrope.com/api/mux/safari', {
            method: 'POST',
            headers: { 'Content-Type': 'application/octet-stream', 'CF-Connecting-IP': '198.51.100.11' },
            body: new Uint8Array([1, 2, 3]),
          }),
          env,
          { waitUntil: vi.fn() }
        );
        expect(safariMuxRes.status).toBe(200);
        expect(safariMuxRes.headers.get('Content-Type')).toBe('video/mp4');
        expect(Array.from(new Uint8Array(await safariMuxRes.arrayBuffer()))).toEqual(
          Array.from(muxedMp4)
        );

        const oversizeMuxRes = await worker.fetch(
          new Request('https://inktrope.com/api/mux/safari', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/octet-stream',
              'Content-Length': String(32 * 1024 * 1024 + 1),
              'CF-Connecting-IP': '198.51.100.11',
            },
            body: new Uint8Array([1]),
          }),
          env,
          { waitUntil: vi.fn() }
        );
        expect(oversizeMuxRes.status).toBe(413);
      } finally {
        vi.stubGlobal('fetch', originalFetch);
      }

      // 8. Budget refund on queue-time 'fallback' and 'failed'
      const refundQueue = createMockQueue();
      const runpodEnv = {
        DB: db,
        BOOST_R2: r2,
        BOOST_QUEUE: refundQueue,
        RUNPOD_ENDPOINT_URL: 'https://api.runpod.ai/v2/mock/runsync',
        BOOST_JOB_ESTIMATE_USD: '0.25',
      };

      const sub1 = await worker.fetch(
        new Request('https://inktrope.com/api/boost/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.30' },
          body: JSON.stringify({ test: 'refund-fallback' }),
        }),
        runpodEnv,
        { waitUntil: vi.fn() }
      );
      const sub2 = await worker.fetch(
        new Request('https://inktrope.com/api/boost/submit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.31' },
          body: JSON.stringify({ test: 'refund-failed' }),
        }),
        runpodEnv,
        { waitUntil: vi.fn() }
      );
      expect(sub1.status).toBe(202);
      expect(sub2.status).toBe(202);

      const budgetBefore = Array.from(db.boostBudget.values())[0];
      expect(budgetBefore.runpod_spent_usd).toBeCloseTo(0.5, 4);

      let callNum = 0;
      vi.stubGlobal(
        'fetch',
        vi.fn<typeof fetch>(async () => {
          callNum += 1;
          if (callNum === 1) {
            return new Response(JSON.stringify({ fallback: 'local-webcodecs', reason: 'gpu_busy' }), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            });
          }
          return new Response(JSON.stringify({ error: 'RENDER_CRASHED' }), {
            status: 422,
            headers: { 'Content-Type': 'application/json' },
          });
        })
      );

      try {
        await (worker as unknown as { queue: (b: unknown, e: unknown, c: unknown) => Promise<void> }).queue(
          { messages: refundQueue.messages },
          runpodEnv,
          { waitUntil: vi.fn() }
        );
      } finally {
        vi.stubGlobal('fetch', originalFetch);
      }

      const budgetAfter = Array.from(db.boostBudget.values())[0];
      expect(budgetAfter.runpod_spent_usd).toBeCloseTo(0, 4);
    });
  });

  describe('3. 10x10 E2E Contract (10 scenes x 10 shots = 100 shots, 180s duration)', () => {
    it('compiles a 10x10 (100-shot, 180s) MultiSceneDirectorPlan <= 2 MiB and runs submitAndPollBoostRender / exportVideoWithBoostOrLocal against worker.fetch', async () => {
      const specs: MultiSceneSpecInput[] = Array.from({ length: 10 }, (_, sIdx) => ({
        sceneId: `scene-${sIdx + 1}`,
        title: `Scene ${sIdx + 1}`,
        durationSec: 18,
        shots: Array.from({ length: 10 }, (__, shIdx) => ({
          id: `s${sIdx + 1}-sh${shIdx + 1}`,
          title: `Shot ${shIdx + 1}`,
          durationSec: 1.8,
          prompt: `Scene ${sIdx + 1} shot ${shIdx + 1} action beat`,
        })),
      }));

      const plan = compileMultiSceneDirectorPlan(specs, {
        title: '10x10 Animated Short (180s)',
      });

      expect(plan.scenes).toHaveLength(10);
      const totalShots = plan.scenes.reduce((acc, s) => acc + s.shots.length, 0);
      expect(totalShots).toBe(100);
      expect(plan.totalDurationSec).toBeCloseTo(180, 1);
      expect(plan.estimatedRecipeBytes).toBeLessThanOrEqual(RECIPE_JSON_MAX_BYTES);

      const prepared = prepareBoostRecipePayload(plan as unknown as Record<string, unknown>);
      expect(prepared.ok).toBe(true);
      if (prepared.ok) {
        expect(prepared.byteLength).toBeLessThanOrEqual(BOOST_RECIPE_MAX_BYTES);
      }

      const db = createMockD1();
      const r2 = createMockR2();

      // Direct worker.fetch using native /api/boost/render route alias
      const workerFetch: typeof fetch = async (input, init) => {
        const rawUrl = String(input);
        const fullUrl = rawUrl.startsWith('/') ? `https://inktrope.com${rawUrl}` : rawUrl;
        const headers = new Headers(init?.headers);
        headers.set('CF-Connecting-IP', '198.51.100.77');
        return await worker.fetch(
          new Request(fullUrl, {
            method: init?.method ?? 'GET',
            headers,
            body: init?.body,
          }),
          { DB: db, BOOST_R2: r2 },
          { waitUntil: vi.fn() }
        );
      };

      const boostRes = await submitAndPollBoostRender({
        recipe: plan as unknown as Record<string, unknown>,
        fetchFn: workerFetch,
      });
      expect(boostRes.status).toBe('fallback');
      if (boostRes.status === 'fallback') {
        expect(boostRes.fallback).toBe('local-webcodecs');
      }

      const mockOpfs = createMockOpfsHandle();
      const e2eRes = await exportVideoWithBoostOrLocal({
        recipe: plan as unknown as Record<string, unknown>,
        frameCount: 4,
        width: 1280,
        height: 720,
        fps: 24,
        fetchFn: workerFetch,
        opfsHandle: mockOpfs,
        renderFrame: (idx) => new Uint8Array(256).fill(idx + 1),
      });

      expect(e2eRes.source).toBe('local-streamed');
      expect(e2eRes.recipeBytes).toBeLessThanOrEqual(BOOST_RECIPE_MAX_BYTES);
      expect(e2eRes.blob).toBeInstanceOf(Blob);
      expect(e2eRes.blob?.size).toBe(4 * 256);
    });
  });

  describe('4. 100-500 Concurrent Users Load Test (250 concurrent + 500 burst)', () => {
    it('enforces atomic $8.50 RunPod cap across 250 concurrent requests and a 500-request burst with zero unhandled rejections', async () => {
      const db = createMockD1();
      const r2 = createMockR2();
      const queue = createMockQueue();

      const env = {
        DB: db,
        BOOST_R2: r2,
        BOOST_QUEUE: queue,
        RUNPOD_ENDPOINT_URL: 'https://api.runpod.ai/v2/mock/runsync',
        BOOST_JOB_ESTIMATE_USD: '0.05', // $8.50 / $0.05 = 170 max jobs
      };

      const sendConcurrentBatch = async (count: number, ipOffset: number) => {
        const requests = Array.from({ length: count }, (_, i) =>
          worker.fetch(
            new Request('https://inktrope.com/api/boost/submit', {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'CF-Connecting-IP': `203.0.113.${(i + ipOffset) % 250}.${Math.floor((i + ipOffset) / 250) + 1}`,
              },
              body: JSON.stringify({ batch: ipOffset, userIndex: i, fps: 24 }),
            }),
            env,
            { waitUntil: vi.fn() }
          )
        );
        return await Promise.all(requests);
      };

      // Wave 1: 250 concurrent users
      const wave1Responses = await sendConcurrentBatch(250, 0);
      expect(wave1Responses).toHaveLength(250);

      let wave1Accepted = 0;
      let wave1Fallback = 0;
      for (const res of wave1Responses) {
        const body = (await res.json()) as { fallback?: string; status?: string; reason?: string };
        if (res.status === 202 && body.status === 'queued') {
          wave1Accepted += 1;
        } else if (res.status === 200 && body.fallback === 'local-webcodecs') {
          wave1Fallback += 1;
        } else {
          throw new Error(`Unexpected response in wave 1: HTTP ${res.status} ${JSON.stringify(body)}`);
        }
      }

      expect(wave1Accepted).toBe(170);
      expect(wave1Fallback).toBe(80);

      // Wave 2: 500 concurrent burst after budget is exhausted
      const wave2Responses = await sendConcurrentBatch(500, 1000);
      expect(wave2Responses).toHaveLength(500);

      let wave2Accepted = 0;
      let wave2Fallback = 0;
      for (const res of wave2Responses) {
        const body = (await res.json()) as { fallback?: string; reason?: string };
        if (res.status === 202) {
          wave2Accepted += 1;
        } else if (res.status === 200 && body.fallback === 'local-webcodecs') {
          wave2Fallback += 1;
        } else {
          throw new Error(`Unexpected response in wave 2: HTTP ${res.status} ${JSON.stringify(body)}`);
        }
      }

      expect(wave2Accepted).toBe(0);
      expect(wave2Fallback).toBe(500);

      // Verify strict atomic RunPod spend <= $8.50
      const budgetRows = Array.from(db.boostBudget.values());
      expect(budgetRows).toHaveLength(1);
      expect(budgetRows[0].runpod_spent_usd).toBeLessThanOrEqual(8.5);
      expect(budgetRows[0].runpod_spent_usd).toBeCloseTo(8.5, 4);
      expect(db.boostJobs.size).toBe(170);
      expect(queue.messages.length).toBe(170);
    });
  });
});

import { describe, expect, it, vi } from 'vitest';
import * as workerMod from '../../../worker/index.js';

interface WorkerRigExports {
  default: {
    fetch: (request: Request, env: unknown, ctx?: unknown) => Promise<Response>;
    queue: (batch: unknown, env: unknown, ctx?: unknown) => Promise<unknown>;
  };
  getRigJob: (env: unknown, jobId: string) => Promise<Record<string, unknown> | null>;
  saveRigJob: (env: unknown, job: Record<string, unknown>) => Promise<void>;
  reserveRigBudget: (
    env: unknown,
    tier?: string,
    request?: Request | null,
    nowMs?: number
  ) => Promise<{ ok: boolean; status: number; reservedUsd: number; reservedTry: number; monthKey: string; budget: Record<string, unknown> }>;
  processRigDlqBatch: (batch: unknown, env: unknown) => Promise<void>;
  reapStaleRigJobs: (env: unknown, nowMs?: number) => Promise<{ reapedCount: number }>;
}

const typedWorkerMod = workerMod as unknown as WorkerRigExports;
const worker = typedWorkerMod.default;
const { getRigJob, processRigDlqBatch, reapStaleRigJobs, reserveRigBudget, saveRigJob } = typedWorkerMod;

interface MockD1Options {
  failJsonExtract?: boolean;
  initialJobs?: Array<Record<string, unknown>>;
  initialBudget?: Record<string, { spent_usd: number; spent_try: number; reserved_usd: number; reserved_try: number }>;
  initialBoostBudget?: Record<string, { modal_spent_usd: number; runpod_spent_usd: number }>;
}

function createStatefulMockDb(opts: MockD1Options = {}) {
  const jobs = new Map<string, Record<string, unknown>>();
  for (const j of opts.initialJobs || []) {
    jobs.set(String(j.job_id), { ...j });
  }
  const budget = new Map<string, { spent_usd: number; spent_try: number; reserved_usd: number; reserved_try: number; job_count: number }>();
  if (opts.initialBudget) {
    for (const [k, v] of Object.entries(opts.initialBudget)) {
      budget.set(k, { ...v, job_count: 0 });
    }
  }
  const boostBudget = new Map<string, { modal_spent_usd: number; runpod_spent_usd: number }>();
  if (opts.initialBoostBudget) {
    for (const [k, v] of Object.entries(opts.initialBoostBudget)) {
      boostBudget.set(k, { ...v });
    }
  }
  const nonces = new Set<string>();
  const recordedBinds: number[] = [];

  const runStatement = async (sql: string, args: unknown[]) => {
    recordedBinds.push(args.length);
    const norm = sql.replace(/\s+/g, ' ').trim();

    if (norm.startsWith('SELECT * FROM rig_jobs WHERE job_id = ?')) {
      return { firstResult: jobs.get(String(args[0])) || null };
    }

    if (norm.includes('INSERT INTO rig_jobs')) {
      if (opts.failJsonExtract && norm.includes('json_extract')) {
        throw new Error('no such function: json_extract');
      }
      if (norm.includes('json_extract(?9')) {
        const legacy = JSON.parse(String(args[8] || '{}'));
        const v2 = JSON.parse(String(args[10] || '{}'));
        const jobId = String(args[0]);
        const existing = jobs.get(jobId);
        if (existing && (existing.status === 'completed' || existing.status === 'failed')) {
          return { meta: { changes: 0 } };
        }
        jobs.set(jobId, {
          job_id: jobId,
          user_id: args[1],
          status: args[2],
          tier: args[3],
          progress: Math.max(Number(existing?.progress || 0), Number(args[4] || 0)),
          r2_raw_key: args[5] ?? existing?.r2_raw_key ?? null,
          glb_r2_key: args[6] ?? existing?.glb_r2_key ?? null,
          model_meta_json: args[7] ?? existing?.model_meta_json ?? null,
          error: legacy.error ?? existing?.error ?? null,
          quality_verification_json: legacy.qualityVerification
            ? JSON.stringify(legacy.qualityVerification)
            : (existing?.quality_verification_json ?? null),
          elapsed_seconds: legacy.elapsedSeconds ?? existing?.elapsed_seconds ?? null,
          pipeline_config_json: legacy.pipelineConfig
            ? JSON.stringify(legacy.pipelineConfig)
            : (existing?.pipeline_config_json ?? null),
          artifacts_json: legacy.artifacts
            ? JSON.stringify(legacy.artifacts)
            : (existing?.artifacts_json ?? null),
          created_at: existing?.created_at ?? args[9],
          updated_at: v2.updatedAt || args[9],
          route: v2.route || existing?.route || 'route_b_cartoon',
          month_key: v2.monthKey || existing?.month_key || '',
          state_version: Math.max(Number(existing?.state_version || 1), Number(v2.stateVersion || 1)),
          reserved_cost_usd: Math.max(Number(existing?.reserved_cost_usd || 0), Number(v2.reservedCostUsd || 0)),
          actual_gpu_cost_usd: Number(v2.actualGpuCostUsd ?? existing?.actual_gpu_cost_usd ?? 0),
          actual_cpu_cost_usd: Number(v2.actualCpuCostUsd ?? existing?.actual_cpu_cost_usd ?? 0),
          cost_settled: Math.max(Number(existing?.cost_settled || 0), Number(v2.costSettled || 0)),
          gate_report_json: v2.gateReport ? JSON.stringify(v2.gateReport) : (existing?.gate_report_json ?? null),
          modal_call_id: v2.modalCallId ?? existing?.modal_call_id ?? null,
        });
        return { meta: { changes: 1 } };
      }
      // Core batch statement fallback
      const jobId = String(args[0]);
      const existing = jobs.get(jobId);
      if (existing && (existing.status === 'completed' || existing.status === 'failed')) {
        return { meta: { changes: 0 } };
      }
      jobs.set(jobId, {
        ...(existing || {}),
        job_id: jobId,
        user_id: args[1],
        status: args[2],
        tier: args[3],
        progress: Number(args[4] || 0),
        r2_raw_key: args[5],
        glb_r2_key: args[6],
        model_meta_json: args[7],
        created_at: existing?.created_at ?? args[8],
        updated_at: args[9],
      });
      return { meta: { changes: 1 } };
    }

    if (norm.startsWith('UPDATE rig_jobs SET error = ?1')) {
      const jobId = String(args[5]);
      const existing = jobs.get(jobId);
      if (existing && existing.status !== 'completed' && existing.status !== 'failed') {
        Object.assign(existing, {
          error: args[0],
          quality_verification_json: args[1],
          elapsed_seconds: args[2],
          pipeline_config_json: args[3],
          artifacts_json: args[4],
        });
      }
      return { meta: { changes: 1 } };
    }

    if (norm.startsWith('UPDATE rig_jobs SET route =')) {
      const jobId = String(args[8]);
      const existing = jobs.get(jobId);
      if (existing && existing.status !== 'completed' && existing.status !== 'failed') {
        Object.assign(existing, {
          route: args[0],
          month_key: args[1],
          state_version: Math.max(Number(existing.state_version || 1), Number(args[2] || 1)),
          reserved_cost_usd: Math.max(Number(existing.reserved_cost_usd || 0), Number(args[3] || 0)),
          actual_gpu_cost_usd: Number(args[4] || 0),
          actual_cpu_cost_usd: Number(args[5] || 0),
          cost_settled: Math.max(Number(existing.cost_settled || 0), Number(args[6] || 0)),
          modal_call_id: args[7] ?? existing.modal_call_id ?? null,
        });
      }
      return { meta: { changes: 1 } };
    }

    if (norm.startsWith('INSERT OR IGNORE INTO rig_gpu_monthly_budget')) {
      const mk = String(args[0]);
      if (!budget.has(mk)) {
        budget.set(mk, { spent_usd: 0, spent_try: 0, reserved_usd: 0, reserved_try: 0, job_count: 0 });
      }
      return { meta: { changes: 1 } };
    }

    if (norm.startsWith('SELECT modal_spent_usd, runpod_spent_usd FROM boost_monthly_budget')) {
      const mk = String(args[0]);
      return { firstResult: boostBudget.get(mk) || null };
    }

    if (norm.startsWith('SELECT spent_usd, spent_try')) {
      const mk = String(args[0]);
      const row = budget.get(mk) || null;
      return { firstResult: row };
    }

    if (norm.includes('UPDATE rig_gpu_monthly_budget SET reserved_usd = reserved_usd + ?1')) {
      const estUsd = Number(args[0]);
      const estTry = Number(args[1]);
      const mk = String(args[3]);
      const capTry = Number(args[4]);
      const boostTry = Number(args[5] || 0);
      const boostUsd = Number(args[6] || 0);
      const softCapUsd = Number(args[7] || Infinity);
      const row = budget.get(mk);
      if (
        !row ||
        row.spent_try + row.reserved_try + boostTry + estTry > capTry + 1e-5 ||
        row.spent_usd + row.reserved_usd + boostUsd + estUsd > softCapUsd + 1e-6
      ) {
        return { meta: { changes: 0 } };
      }
      row.reserved_usd += estUsd;
      row.reserved_try += estTry;
      return { meta: { changes: 1 } };
    }

    if (norm.includes('UPDATE rig_gpu_monthly_budget SET reserved_usd = MAX(0, reserved_usd - ?1)')) {
      if (norm.includes('spent_usd = MAX(0, spent_usd + ?3)')) {
        const refUsd = Number(args[0]);
        const refTry = Number(args[1]);
        const actUsd = Number(args[2]);
        const actTry = Number(args[3]);
        const mk = String(args[5]);
        const row = budget.get(mk);
        if (!row) return { firstResult: null, meta: { changes: 0 } };
        row.reserved_usd = Math.max(0, row.reserved_usd - refUsd);
        row.reserved_try = Math.max(0, row.reserved_try - refTry);
        row.spent_usd = Math.max(0, row.spent_usd + actUsd);
        row.spent_try = Math.max(0, row.spent_try + actTry);
        row.job_count = (row.job_count || 0) + 1;
        return { firstResult: { ...row }, meta: { changes: 1 } };
      }
      const refUsd = Number(args[0]);
      const refTry = Number(args[1]);
      const mk = String(args[3]);
      const row = budget.get(mk);
      if (row) {
        row.reserved_usd = Math.max(0, row.reserved_usd - refUsd);
        row.reserved_try = Math.max(0, row.reserved_try - refTry);
      }
      return { meta: { changes: 1 } };
    }

    if (norm.startsWith('SELECT cost_settled, error, actual_gpu_cost_usd, actual_cpu_cost_usd')) {
      const jobId = String(args[0]);
      const row = jobs.get(jobId);
      return { firstResult: row ? { ...row } : null };
    }

    if (norm.includes('UPDATE rig_jobs SET actual_gpu_cost_usd = ?1, actual_cpu_cost_usd = ?2')) {
      const gpuUsd = Number(args[0]);
      const cpuUsd = Number(args[1]);
      const updatedIso = String(args[2]);
      const jobId = String(args[3]);
      const row = jobs.get(jobId);
      if (!row || Number(row.actual_gpu_cost_usd || 0) !== 0 || Number(row.actual_cpu_cost_usd || 0) !== 0) {
        return { meta: { changes: 0 } };
      }
      row.actual_gpu_cost_usd = gpuUsd;
      row.actual_cpu_cost_usd = cpuUsd;
      row.updated_at = updatedIso;
      return { meta: { changes: 1 } };
    }

    if (norm.includes('UPDATE rig_jobs SET status = ?1, error = ?2, cost_settled = 1')) {
      const nextStatus = String(args[0]);
      const errMsg = args[1];
      const updatedIso = String(args[2]);
      const jobId = String(args[3]);
      const row = jobs.get(jobId);
      if (!row || Number(row.cost_settled || 0) !== 0) {
        return { firstResult: null, meta: { changes: 0 } };
      }
      row.status = nextStatus;
      row.error = errMsg;
      row.cost_settled = 1;
      row.updated_at = updatedIso;
      row.state_version = Number(row.state_version || 1) + 1;
      return {
        firstResult: {
          month_key: String(row.month_key || String(row.created_at || '')).slice(0, 7),
          reserved_cost_usd: row.reserved_cost_usd || 0,
        },
        meta: { changes: 1 },
      };
    }

    if (norm.includes('UPDATE rig_jobs SET cost_settled = 1, actual_gpu_cost_usd = ?1')) {
      const gpuUsd = Number(args[0]);
      const cpuUsd = Number(args[1]);
      const updatedIso = String(args[2]);
      const jobId = String(args[3]);
      const row = jobs.get(jobId);
      if (!row || Number(row.cost_settled || 0) !== 0) {
        return { firstResult: null, meta: { changes: 0 } };
      }
      row.cost_settled = 1;
      row.actual_gpu_cost_usd = gpuUsd;
      row.actual_cpu_cost_usd = cpuUsd;
      row.updated_at = updatedIso;
      return {
        firstResult: {
          reserved_cost_usd: row.reserved_cost_usd || 0,
          month_key: row.month_key || '',
          created_at: row.created_at || '',
        },
        meta: { changes: 1 },
      };
    }

    if (norm.includes('UPDATE rig_jobs SET status = \'failed\', error = \'job_timeout_reaped\'')) {
      const nowIso = String(args[0]);
      const qCutoff = String(args[1]);
      const pCutoff = String(args[2]);
      const results: Array<Record<string, unknown>> = [];
      for (const row of jobs.values()) {
        if (Number(row.cost_settled || 0) !== 0) continue;
        const staleQ = row.status === 'queued' && String(row.updated_at) < qCutoff;
        const staleP = row.status === 'processing' && String(row.updated_at) < pCutoff;
        if (staleQ || staleP) {
          row.status = 'failed';
          row.error = 'job_timeout_reaped';
          row.cost_settled = 1;
          row.updated_at = nowIso;
          row.state_version = Number(row.state_version || 1) + 1;
          results.push({
            job_id: row.job_id,
            month_key: String(row.month_key || String(row.created_at || '')).slice(0, 7),
            reserved_cost_usd: row.reserved_cost_usd || 0,
          });
        }
      }
      return { results, meta: { changes: results.length } };
    }

    if (norm.includes('INSERT OR IGNORE INTO rig_webhook_nonces')) {
      const nonce = String(args[0]);
      if (nonces.has(nonce)) return { meta: { changes: 0 } };
      nonces.add(nonce);
      return { meta: { changes: 1 } };
    }

    if (norm.includes('SET cost_settled = 1')) {
      const jobId = String(args[args.length - 1]);
      const row = jobs.get(jobId);
      if (!row || Number(row.cost_settled || 0) !== 0) {
        return { meta: { changes: 0 } };
      }
      row.cost_settled = 1;
      return { meta: { changes: 1 } };
    }

    return { meta: { changes: 1 }, results: [] };
  };

  return {
    jobs,
    budget,
    recordedBinds,
    prepare(sql: string) {
      let args: unknown[] = [];
      return {
        bind(...b: unknown[]) {
          args = b;
          return this;
        },
        async first() {
          const r = await runStatement(sql, args);
          return r.firstResult ?? null;
        },
        async run() {
          return runStatement(sql, args);
        },
        async all() {
          return runStatement(sql, args);
        },
      };
    },
    async batch(stmts: Array<{ run: () => Promise<unknown> }>) {
      const out = [];
      for (const s of stmts) out.push(await s.run());
      return out;
    },
  };
}

describe('Worker D1 0007 State Machine, Budget Reservation, Streaming Upload & Reaper', () => {
  it('getRigJob reads D1-first even on cold isolate without memRigJobs entry', async () => {
    const db = createStatefulMockDb({
      initialJobs: [
        {
          job_id: 'rig_cold_1',
          user_id: 'usr_1',
          status: 'processing',
          tier: 'hero_3d',
          progress: 65,
          route: 'route_b_cartoon',
          month_key: '2026-12',
          state_version: 3,
          reserved_cost_usd: 0.055,
          cost_settled: 0,
          modal_call_id: 'fc_123',
          created_at: '2026-12-14T00:00:00.000Z',
          updated_at: '2026-12-14T00:00:10.000Z',
        },
      ],
    });
    const job = await getRigJob({ DB: db }, 'rig_cold_1');
    expect(job).not.toBeNull();
    expect(job!.route).toBe('route_b_cartoon');
    expect(job!.stateVersion).toBe(3);
    expect(job!.reservedCostUsd).toBeCloseTo(0.055, 6);
    expect(job!.modalCallId).toBe('fc_123');
  });

  it('saveRigJob stays <= 11 bind params, preserves terminal CAS, and falls back to batch', async () => {
    const db = createStatefulMockDb();
    await saveRigJob(
      { DB: db },
      {
        jobId: 'rig_bind_1',
        userId: 'usr_1',
        status: 'completed',
        tier: 'fast_draft',
        progress: 100,
        route: 'route_a_stick_line',
        monthKey: '2026-12',
        stateVersion: 2,
        reservedCostUsd: 0.008,
        costSettled: 1,
      }
    );
    expect(Math.max(...db.recordedBinds)).toBeLessThanOrEqual(11);

    // Stale downgrade to processing must NOT overwrite terminal completed state
    await saveRigJob(
      { DB: db },
      { jobId: 'rig_bind_1', userId: 'usr_1', status: 'processing', tier: 'fast_draft', progress: 40 }
    );
    const after = await getRigJob({ DB: db }, 'rig_bind_1');
    expect(after!.status).toBe('completed');
    expect(after!.progress).toBe(100);

    // Mock D1 without json_extract falls back cleanly to db.batch
    const noJsonDb = createStatefulMockDb({ failJsonExtract: true });
    await saveRigJob(
      { DB: noJsonDb },
      { jobId: 'rig_batch_1', userId: 'usr_2', status: 'queued', tier: 'hero_3d', progress: 10, error: 'none' }
    );
    expect(noJsonDb.jobs.get('rig_batch_1')?.status).toBe('queued');
    expect(noJsonDb.jobs.get('rig_batch_1')?.error).toBe('none');
  });

  it('reserveRigBudget enforces Mode A 2601 TRY atomic conditional cap and 429 fail-closed', async () => {
    const nowMs = Date.UTC(2026, 11, 14);
    const db = createStatefulMockDb({
      initialBudget: {
        '2026-12': {
          spent_usd: 50.7,
          spent_try: 50.7 * 51.2, // 2595.84 TRY
          reserved_usd: 0,
          reserved_try: 0,
        },
      },
    });
    const env = { DB: db, GPU_USD_TRY_RATE: '51.20', GPU_BUDGET_HARD_CAP_TRY: '2601' };

    // fast_draft ($0.008 = 0.4096 TL) fits inside remaining 5.16 TL headroom
    const okDraft = await reserveRigBudget(env, 'fast_draft', null, nowMs);
    expect(okDraft.ok).toBe(true);
    expect(okDraft.reservedUsd).toBe(0.008);

    // hero_3d ($0.055 = 2.816 TL) fits once, then second hero_3d exceeds 2601 -> 429
    const okHero = await reserveRigBudget(env, 'hero_3d', null, nowMs);
    expect(okHero.ok).toBe(true);

    const overHero = await reserveRigBudget(env, 'hero_3d', null, nowMs);
    expect(overHero.ok).toBe(false);
    expect(overHero.status).toBe(429);
  });

  it('POST /api/rig/submit rejects >6MB pre-parse with 413 USE_TICKETED_UPLOAD & PUT streams to R2', async () => {
    const db = createStatefulMockDb();
    const r2Store = new Map<string, Uint8Array>();
    const env = {
      DB: db,
      JWT_SECRET: 'test_secret_123456',
      RIG_R2: {
        async put(key: string, val: unknown) {
          if (val instanceof ArrayBuffer) {
            r2Store.set(key, new Uint8Array(val));
          } else if (typeof val === 'string') {
            r2Store.set(key, new TextEncoder().encode(val));
          } else if (val && typeof (val as ReadableStream).getReader === 'function') {
            const buf = await new Response(val as ReadableStream).arrayBuffer();
            r2Store.set(key, new Uint8Array(buf));
          } else {
            r2Store.set(key, new Uint8Array([1, 2, 3, 4]));
          }
        },
        async get(key: string) {
          const data = r2Store.get(key);
          if (!data) return null;
          return { size: data.byteLength, arrayBuffer: async () => data.buffer };
        },
      },
      RIG_QUEUE: { async send() {} },
    };

    const bigBody = '{"imageBase64":"' + 'A'.repeat(6 * 1024 * 1024 + 64) + '"}';
    const res413 = await worker.fetch(
      new Request('https://kagit.test/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-user-id': 'usr_big' },
        body: bigBody,
      }),
      env,
      {}
    );
    expect(res413.status).toBe(413);
    const json413 = (await res413.json()) as Record<string, unknown>;
    expect(json413.code).toBe('USE_TICKETED_UPLOAD');

    // Request ticketed upload session
    const ticketRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-user-id': 'usr_big' },
        body: JSON.stringify({
          ticketedUpload: true,
          tier: 'fast_draft',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.2,
        }),
      }),
      env,
      {}
    );
    expect(ticketRes.status).toBe(202);
    const ticketJson = (await ticketRes.json()) as Record<string, unknown>;
    expect(String(ticketJson.rawUploadUrl)).toMatch(/\/api\/rig\/raw\/job_rig_/);

    // CORS exposes PUT method
    const optRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/raw/rig_123', { method: 'OPTIONS' }),
      env,
      {}
    );
    expect(optRes.headers.get('Access-Control-Allow-Methods')).toContain('PUT');

    // Ticketed PUT upload with raw octet-stream succeeds
    const putReq = new Request(`https://kagit.test${ticketJson.rawUploadUrl}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    });
    const putRes = await worker.fetch(putReq, env, {});
    expect(putRes.status).toBe(200);
    expect(r2Store.size).toBe(1);
  });

  it('processRigQueueBatch enforces idempotency guard and exponential backoff on 500', async () => {
    const db = createStatefulMockDb({
      initialJobs: [
        {
          job_id: 'rig_dup',
          user_id: 'u1',
          status: 'processing',
          tier: 'fast_draft',
          progress: 50,
          modal_call_id: 'call_already_running',
          created_at: '2026-12-14T00:00:00.000Z',
          updated_at: '2026-12-14T00:00:00.000Z',
        },
        {
          job_id: 'rig_retry',
          user_id: 'u1',
          status: 'queued',
          tier: 'fast_draft',
          progress: 5,
          r2_raw_key: 'rig/raw/u1/rig_retry.png',
          created_at: '2026-12-14T00:00:00.000Z',
          updated_at: '2026-12-14T00:00:00.000Z',
        },
      ],
    });
    const fetchSpy = vi.fn(async () => new Response('Modal 503', { status: 503 }));
    const origFetch = globalThis.fetch;
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    try {
      const dupMsg = { body: { jobId: 'rig_dup', userId: 'u1', tier: 'fast_draft' }, ack: vi.fn(), retry: vi.fn() };
      const retryMsg = {
        body: { jobId: 'rig_retry', userId: 'u1', tier: 'fast_draft', r2RawKey: 'rig/raw/u1/rig_retry.png' },
        attempts: 2,
        ack: vi.fn(),
        retry: vi.fn(),
      };
      const env = {
        DB: db,
        MODAL_ENDPOINT_URL: 'https://modal.example.com/submit',
        RIG_INTERNAL_SECRET: 'sec_123',
        RIG_R2: {
          async get() {
            return { size: 4, arrayBuffer: async () => new Uint8Array([1, 2, 3, 4]).buffer };
          },
        },
      };

      await worker.queue({ queue: 'rig-3d-job', messages: [dupMsg, retryMsg] }, env, { waitUntil() {} });
      expect(dupMsg.ack).toHaveBeenCalledTimes(1);
      expect(retryMsg.retry).toHaveBeenCalledWith({ delaySeconds: 20 });
      // Only rig_retry called Modal; rig_dup skipped due to active modal_call_id
      expect(fetchSpy).toHaveBeenCalledTimes(1);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('reapStaleRigJobs & processRigDlqBatch settle and refund expired reservations', async () => {
    const nowMs = Date.UTC(2026, 11, 14, 12, 0, 0);
    const staleIso = new Date(nowMs - 400_000).toISOString();
    const db = createStatefulMockDb({
      initialBudget: {
        '2026-12': { spent_usd: 0, spent_try: 0, reserved_usd: 0.063, reserved_try: 0.063 * 51.2 },
      },
      initialJobs: [
        {
          job_id: 'rig_stale_q',
          user_id: 'u1',
          status: 'queued',
          tier: 'hero_3d',
          progress: 5,
          month_key: '2026-12',
          reserved_cost_usd: 0.055,
          cost_settled: 0,
          created_at: staleIso,
          updated_at: staleIso,
        },
        {
          job_id: 'rig_dlq_1',
          user_id: 'u2',
          status: 'processing',
          tier: 'fast_draft',
          progress: 20,
          month_key: '2026-12',
          reserved_cost_usd: 0.008,
          cost_settled: 0,
          created_at: new Date(nowMs - 10_000).toISOString(),
          updated_at: new Date(nowMs - 10_000).toISOString(),
        },
      ],
    });
    const env = { DB: db, GPU_USD_TRY_RATE: '51.20', GPU_BUDGET_HARD_CAP_TRY: '2601' };

    const reaped = await reapStaleRigJobs(env, nowMs);
    expect(reaped.reapedCount).toBe(1);
    expect(db.jobs.get('rig_stale_q')?.error).toBe('job_timeout_reaped');
    expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0.008, 6);

    const dlqMsg = { body: { jobId: 'rig_dlq_1' }, ack: vi.fn() };
    await processRigDlqBatch({ messages: [dlqMsg] }, env);
    expect(dlqMsg.ack).toHaveBeenCalledTimes(1);
    expect(db.jobs.get('rig_dlq_1')?.error).toBe('queue_dlq_exhausted');
    expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0, 6);
  });

  it('2-attempt queue retry does not poison modal_call_id before 2xx dispatch', async () => {
    const db = createStatefulMockDb({
      initialJobs: [
        {
          job_id: 'rig_two_try',
          user_id: 'u1',
          status: 'queued',
          tier: 'fast_draft',
          progress: 5,
          r2_raw_key: 'rig/raw/u1/rig_two_try.png',
          modal_call_id: null,
          created_at: '2026-12-14T00:00:00.000Z',
          updated_at: '2026-12-14T00:00:00.000Z',
        },
      ],
    });
    let callCount = 0;
    const fetchSpy = vi.fn(async () => {
      callCount += 1;
      if (callCount === 1) {
        return new Response('Transient 503', { status: 503 });
      }
      return new Response(JSON.stringify({ accepted: true, modalCallId: 'fc_confirmed_2' }), {
        status: 202,
        headers: { 'Content-Type': 'application/json' },
      });
    });
    const origFetch = globalThis.fetch;
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    try {
      const env = {
        DB: db,
        MODAL_ENDPOINT_URL: 'https://modal.example.com/submit',
        RIG_R2: {
          async get() {
            return { size: 4, arrayBuffer: async () => new Uint8Array([1, 2, 3, 4]).buffer };
          },
        },
      };

      const msg1 = { body: { jobId: 'rig_two_try', userId: 'u1', tier: 'fast_draft' }, attempts: 1, ack: vi.fn(), retry: vi.fn() };
      await worker.queue({ queue: 'rig-3d-job', messages: [msg1] }, env, { waitUntil() {} });
      expect(msg1.retry).toHaveBeenCalledWith({ delaySeconds: 10 });
      expect(msg1.ack).not.toHaveBeenCalled();
      expect(db.jobs.get('rig_two_try')?.status).toBe('queued');
      expect(db.jobs.get('rig_two_try')?.modal_call_id).toBeNull();

      // Attempt 2 must ACTUALLY call Modal and only then set modal_call_id
      const msg2 = { body: { jobId: 'rig_two_try', userId: 'u1', tier: 'fast_draft' }, attempts: 2, ack: vi.fn(), retry: vi.fn() };
      await worker.queue({ queue: 'rig-3d-job', messages: [msg2] }, env, { waitUntil() {} });
      expect(fetchSpy).toHaveBeenCalledTimes(2);
      expect(msg2.ack).toHaveBeenCalledTimes(1);
      expect(db.jobs.get('rig_two_try')?.status).toBe('processing');
      expect(db.jobs.get('rig_two_try')?.modal_call_id).toBe('fc_confirmed_2');
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('supports uploadMode=ticketed_r2 multi-asset PUT (?asset=front & ?asset=view_180) with X-Rig-Upload-Ticket', async () => {
    const db = createStatefulMockDb();
    const r2Store = new Map<string, Uint8Array>();
    const queuedMessages: Array<Record<string, unknown>> = [];
    const env = {
      DB: db,
      JWT_SECRET: 'test_secret_123456',
      RIG_R2: {
        async put(key: string, val: unknown) {
          const buf = val instanceof ArrayBuffer ? val : await new Response(val as ReadableStream).arrayBuffer();
          r2Store.set(key, new Uint8Array(buf));
        },
      },
      RIG_QUEUE: {
        async send(msg: Record<string, unknown>) {
          queuedMessages.push(msg);
        },
      },
    };

    const optRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/raw/rig_x', { method: 'OPTIONS' }),
      env,
      {}
    );
    expect(optRes.headers.get('Access-Control-Allow-Headers')).toContain('X-Rig-Upload-Ticket');

    const submitRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-user-id': 'usr_multi' },
        body: JSON.stringify({
          uploadMode: 'ticketed_r2',
          pendingAssets: ['front', 'view_180'],
          tier: 'hero_3d',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.2,
        }),
      }),
      env,
      {}
    );
    expect(submitRes.status).toBe(202);
    const submitJson = (await submitRes.json()) as Record<string, unknown>;
    expect(submitJson.uploadTicket).toBeTruthy();
    expect(submitJson.queueDispatched).toBe(false);
    const basePutPath = String(submitJson.rawUploadUrl).split('?')[0];

    // Upload 1: front via X-Rig-Upload-Ticket header -> should NOT enqueue yet
    const putFront = await worker.fetch(
      new Request(`https://kagit.test${basePutPath}?asset=front`, {
        method: 'PUT',
        headers: {
          'Content-Type': 'image/png',
          'X-Rig-Upload-Ticket': String(submitJson.uploadTicket),
        },
        body: new Uint8Array([1, 2, 3, 4]),
      }),
      env,
      {}
    );
    expect(putFront.status).toBe(200);
    const frontJson = (await putFront.json()) as Record<string, unknown>;
    expect(frontJson.queueDispatched).toBe(false);
    expect(queuedMessages.length).toBe(0);

    // Upload 2: view_180 -> completes pendingAssets and enqueues once!
    const putView180 = await worker.fetch(
      new Request(`https://kagit.test${basePutPath}?asset=view_180`, {
        method: 'PUT',
        headers: {
          'Content-Type': 'image/png',
          'X-Rig-Upload-Ticket': String(submitJson.uploadTicket),
        },
        body: new Uint8Array([5, 6, 7, 8]),
      }),
      env,
      {}
    );
    expect(putView180.status).toBe(200);
    const viewJson = (await putView180.json()) as Record<string, unknown>;
    expect(viewJson.queueDispatched).toBe(true);
    expect(queuedMessages.length).toBe(1);
    expect(String(queuedMessages[0].extraAssetKeys && (queuedMessages[0].extraAssetKeys as Record<string, string>).view_180)).toContain(
      '/view_180.png'
    );
  });

  it('prevents nonceless duplicate webhook from double-settling memGpuSpendTracker when !env.DB', async () => {
    const jobId = `job_rig_mem_dup_${Date.now()}`;
    const env = { ALLOW_UNSIGNED_WEBHOOK: '1' };

    const submitRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-user-id': 'usr_mem' },
        body: JSON.stringify({
          jobId,
          tier: 'fast_draft',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.2,
          drawingBase64: 'iVBORw0KGgo=',
        }),
      }),
      env,
      {}
    );
    expect(submitRes.status).toBe(202);
    const beforeMem = await getRigJob(env, jobId);
    expect(beforeMem!.costSettled).toBe(0);

    const whBody = JSON.stringify({
      jobId,
      status: 'completed',
      tier: 'fast_draft',
      gpuCostUsd: 0.012,
      actualCpuCostUsd: 0.002,
    });
    const w1 = await worker.fetch(
      new Request('https://kagit.test/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: whBody,
      }),
      env,
      {}
    );
    expect(w1.status).toBe(200);
    const afterFirst = await getRigJob(env, jobId);
    expect(afterFirst!.costSettled).toBe(1);

    const budgetBeforeDup = await worker.fetch(new Request('https://kagit.test/api/rig/budget', { method: 'GET' }), env, {});
    const spentAfterFirst = (((await budgetBeforeDup.json()) as { budget: { spentUsd: number } }).budget).spentUsd;

    // Duplicate webhook WITHOUT X-Rig-Nonce
    const w2 = await worker.fetch(
      new Request('https://kagit.test/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: whBody,
      }),
      env,
      {}
    );
    expect(w2.status).toBe(200);
    const budgetAfterDup = await worker.fetch(new Request('https://kagit.test/api/rig/budget', { method: 'GET' }), env, {});
    const spentAfterDup = (((await budgetAfterDup.json()) as { budget: { spentUsd: number } }).budget).spentUsd;
    expect(spentAfterDup).toBeGreaterThan(0);
    expect(spentAfterDup).toBeCloseTo(spentAfterFirst, 6);
  });

  it('intermediate { status: "processing", progress: 50 } webhook does NOT settle cost_settled = 1; terminal completed webhook settles full GPU+CPU cost', async () => {
    const db = createStatefulMockDb({
      initialBudget: {
        '2026-12': { spent_usd: 0, spent_try: 0, reserved_usd: 0.055, reserved_try: 0.055 * 51.2 },
      },
      initialJobs: [
        {
          job_id: 'job_prog_bug',
          user_id: 'u1',
          status: 'processing',
          tier: 'hero_3d',
          progress: 10,
          month_key: '2026-12',
          reserved_cost_usd: 0.055,
          actual_gpu_cost_usd: 0,
          actual_cpu_cost_usd: 0,
          cost_settled: 0,
          created_at: '2026-12-14T00:00:00.000Z',
          updated_at: '2026-12-14T00:00:00.000Z',
        },
      ],
    });
    const env = { DB: db, ALLOW_UNSIGNED_WEBHOOK: '1', GPU_USD_TRY_RATE: '51.20' };

    const progRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jobId: 'job_prog_bug', status: 'processing', progress: 50 }),
      }),
      env,
      {}
    );
    expect(progRes.status).toBe(200);
    expect(db.jobs.get('job_prog_bug')?.cost_settled).toBe(0);
    expect(db.jobs.get('job_prog_bug')?.progress).toBe(50);
    expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0.055, 6);
    expect(db.budget.get('2026-12')?.spent_usd).toBe(0);

    const doneRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobId: 'job_prog_bug',
          status: 'completed',
          gpuCostUsd: 0.045,
          actualCpuCostUsd: 0.005,
        }),
      }),
      env,
      {}
    );
    expect(doneRes.status).toBe(200);
    expect(db.jobs.get('job_prog_bug')?.cost_settled).toBe(1);
    expect(db.jobs.get('job_prog_bug')?.actual_gpu_cost_usd).toBeCloseTo(0.045, 6);
    expect(db.jobs.get('job_prog_bug')?.actual_cpu_cost_usd).toBeCloseTo(0.005, 6);
    expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0, 6);
    expect(db.budget.get('2026-12')?.spent_usd).toBeCloseTo(0.05, 6);
  });

  it('late reaped Route A (gpu=0, cpu>0) webhook logs once without double-counting or writing orphan R2 GLB, and ensures missing monthKey row', async () => {
    const r2PutSpy = vi.fn(async () => {});
    const db = createStatefulMockDb({
      // Intentionally omit '2026-11' budget row to verify monthKey row creation!
      initialJobs: [
        {
          job_id: 'job_reaped_route_a',
          user_id: 'u1',
          status: 'failed',
          error: 'job_timeout_reaped',
          tier: 'fast_draft',
          route: 'route_a_stick_line',
          month_key: '2026-11',
          reserved_cost_usd: 0.008,
          actual_gpu_cost_usd: 0,
          actual_cpu_cost_usd: 0,
          cost_settled: 1,
          created_at: '2026-11-30T23:55:00.000Z',
          updated_at: '2026-11-30T23:59:59.000Z',
        },
      ],
    });
    const env = {
      DB: db,
      ALLOW_UNSIGNED_WEBHOOK: '1',
      GPU_USD_TRY_RATE: '51.20',
      RIG_R2: { put: r2PutSpy },
    };

    const lateBody = JSON.stringify({
      jobId: 'job_reaped_route_a',
      status: 'completed',
      gpuCostUsd: 0,
      actualCpuCostUsd: 0.001,
      glbBase64: 'Z2xURg==',
    });

    // First late webhook (no nonce): logs cpuCostUsd once, skips orphan R2 put, ensures '2026-11' row
    const w1 = await worker.fetch(
      new Request('https://kagit.test/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: lateBody,
      }),
      env,
      {}
    );
    expect(w1.status).toBe(200);
    expect(r2PutSpy).not.toHaveBeenCalled();
    expect(db.jobs.get('job_reaped_route_a')?.status).toBe('failed');
    expect(db.jobs.get('job_reaped_route_a')?.actual_cpu_cost_usd).toBeCloseTo(0.001, 6);
    expect(db.budget.get('2026-11')?.spent_usd).toBeCloseTo(0.001, 6);

    // Second duplicate late webhook (no nonce): MUST NOT double-count actualCpuCostUsd!
    const w2 = await worker.fetch(
      new Request('https://kagit.test/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: lateBody,
      }),
      env,
      {}
    );
    expect(w2.status).toBe(200);
    expect(r2PutSpy).not.toHaveBeenCalled();
    expect(db.budget.get('2026-11')?.spent_usd).toBeCloseTo(0.001, 6);
  });

  it('duplicate jobId on POST /api/rig/submit returns 409 DUPLICATE_JOB_ID without double-reserving or double-enqueueing', async () => {
    const db = createStatefulMockDb();
    const queueSendSpy = vi.fn(async () => {});
    const env = {
      DB: db,
      RIG_3D_QUEUE: { send: queueSendSpy },
      GPU_USD_TRY_RATE: '51.20',
      GPU_BUDGET_HARD_CAP_TRY: '2601',
    };
    const submitPayload = {
      jobId: 'job_dup_submit_1',
      userId: 'usr_dup',
      tier: 'hero_3d',
      zeroTemplate: true,
      enforceQuadDeform: true,
      minCleftSeparationMm: 3.2,
    };

    const res1 = await worker.fetch(
      new Request('https://kagit.test/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(submitPayload),
      }),
      env,
      {}
    );
    expect(res1.status).toBe(202);
    expect(queueSendSpy).toHaveBeenCalledTimes(1);
    const monthKey = new Date().toISOString().slice(0, 7);
    expect(db.budget.get(monthKey)?.reserved_usd).toBeCloseTo(0.075, 6);

    const res2 = await worker.fetch(
      new Request('https://kagit.test/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(submitPayload),
      }),
      env,
      {}
    );
    expect(res2.status).toBe(409);
    const json2 = (await res2.json()) as Record<string, unknown>;
    expect(json2.code).toBe('DUPLICATE_JOB_ID');
    expect(queueSendSpy).toHaveBeenCalledTimes(1);
    expect(db.budget.get(monthKey)?.reserved_usd).toBeCloseTo(0.075, 6);
  });

  it('processRigQueueBatch attaches AbortSignal to Modal fetch and prevents retry double-spawn on AbortError/TimeoutError', async () => {
    const db = createStatefulMockDb({
      initialJobs: [
        {
          job_id: 'rig_timeout_1',
          user_id: 'u1',
          status: 'queued',
          tier: 'fast_draft',
          progress: 5,
          modal_call_id: null,
          created_at: '2026-12-14T00:00:00.000Z',
          updated_at: '2026-12-14T00:00:00.000Z',
        },
      ],
    });
    const capturedSignals: unknown[] = [];
    const fetchSpy = vi.fn(async (_url: unknown, init?: RequestInit) => {
      capturedSignals.push(init?.signal);
      const err = new Error('The operation timed out');
      err.name = 'TimeoutError';
      throw err;
    });
    const origFetch = globalThis.fetch;
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    try {
      const env = { DB: db, MODAL_ENDPOINT_URL: 'https://modal.example.com/submit' };
      const msg1 = { body: { jobId: 'rig_timeout_1', userId: 'u1', tier: 'fast_draft' }, attempts: 1, ack: vi.fn(), retry: vi.fn() };
      await worker.queue({ queue: 'rig-3d-job', messages: [msg1] }, env, { waitUntil() {} });

      expect(fetchSpy).toHaveBeenCalledTimes(1);
      expect(capturedSignals[0]).toBeInstanceOf(AbortSignal);
      expect(msg1.ack).toHaveBeenCalledTimes(1);
      expect(msg1.retry).not.toHaveBeenCalled();
      expect(db.jobs.get('rig_timeout_1')?.status).toBe('processing');

      // Duplicate delivery must NOT double-spawn Modal
      const msg2 = { body: { jobId: 'rig_timeout_1', userId: 'u1', tier: 'fast_draft' }, attempts: 2, ack: vi.fn(), retry: vi.fn() };
      await worker.queue({ queue: 'rig-3d-job', messages: [msg2] }, env, { waitUntil() {} });
      expect(fetchSpy).toHaveBeenCalledTimes(1);
      expect(msg2.ack).toHaveBeenCalledTimes(1);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('reserveRigBudget enforces RIG_MODAL_SOFT_CAP_USD = 50.80 and couples Boost + Rig monthly spend', async () => {
    const nowMs = Date.UTC(2026, 11, 14);
    const dbSoft = createStatefulMockDb({
      initialBudget: {
        '2026-12': {
          spent_usd: 50.79,
          spent_try: 50.79 * 51.2, // 2600.448 < 2601 TRY, but +0.055 USD = 50.845 > 50.80 USD
          reserved_usd: 0,
          reserved_try: 0,
        },
      },
    });
    const envSoft = {
      DB: dbSoft,
      GPU_USD_TRY_RATE: '51.20',
      GPU_BUDGET_HARD_CAP_TRY: '5000',
      RIG_MODAL_SOFT_CAP_USD: '50.80',
    };
    const overSoft = await reserveRigBudget(envSoft, 'hero_3d', null, nowMs);
    expect(overSoft.ok).toBe(false);
    expect(overSoft.status).toBe(429);

    // Coupled Boost + Rig check: 27.50 Boost + 23.29 Rig = 50.79 USD -> hero_3d (+0.055 = 50.845 > 50.80) rejected!
    const dbCoupled = createStatefulMockDb({
      initialBudget: {
        '2026-12': {
          spent_usd: 23.29,
          spent_try: 23.29 * 51.2,
          reserved_usd: 0,
          reserved_try: 0,
        },
      },
      initialBoostBudget: {
        '2026-12': {
          modal_spent_usd: 20.0,
          runpod_spent_usd: 7.5,
        },
      },
    });
    const envCoupled = {
      DB: dbCoupled,
      GPU_USD_TRY_RATE: '51.20',
      GPU_BUDGET_HARD_CAP_TRY: '2601',
      RIG_MODAL_SOFT_CAP_USD: '50.80',
    };
    const coupledBlocked = await reserveRigBudget(envCoupled, 'hero_3d', null, nowMs);
    expect(coupledBlocked.ok).toBe(false);
    expect(coupledBlocked.status).toBe(429);
  });

  it('atomic CAS refund in DLQ and 4xx queue handler prevents double-refund when raced with reaper', async () => {
    const nowMs = Date.UTC(2026, 11, 14, 12, 0, 0);
    const staleIso = new Date(nowMs - 460_000).toISOString();
    const active380sIso = new Date(nowMs - 380_000).toISOString();
    const db = createStatefulMockDb({
      initialBudget: {
        '2026-12': { spent_usd: 0, spent_try: 0, reserved_usd: 0.063, reserved_try: 0.063 * 51.2 },
      },
      initialJobs: [
        {
          job_id: 'rig_race_dlq',
          user_id: 'u1',
          status: 'processing',
          tier: 'hero_3d',
          month_key: '2026-12',
          reserved_cost_usd: 0.055,
          cost_settled: 0,
          created_at: staleIso,
          updated_at: staleIso,
        },
        {
          job_id: 'rig_active_380s',
          user_id: 'u3',
          status: 'processing',
          tier: 'hero_3d',
          month_key: '2026-12',
          reserved_cost_usd: 0.0,
          cost_settled: 0,
          created_at: active380sIso,
          updated_at: active380sIso,
        },
        {
          job_id: 'rig_4xx_1',
          user_id: 'u2',
          status: 'queued',
          tier: 'fast_draft',
          month_key: '2026-12',
          reserved_cost_usd: 0.008,
          cost_settled: 0,
          created_at: new Date(nowMs - 10_000).toISOString(),
          updated_at: new Date(nowMs - 10_000).toISOString(),
        },
      ],
    });
    const env = { DB: db, GPU_USD_TRY_RATE: '51.20', GPU_BUDGET_HARD_CAP_TRY: '2601' };

    // Reaper wins CAS for rig_race_dlq and refunds 0.055 -> remaining reserved_usd = 0.008
    const reaped = await reapStaleRigJobs(env, nowMs);
    expect(reaped.reapedCount).toBe(1);
    expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0.008, 6);

    // DLQ processes rig_race_dlq -> CAS fails (already settled), MUST NOT refund 0.055 again!
    const dlqMsg = { body: { jobId: 'rig_race_dlq' }, ack: vi.fn() };
    await processRigDlqBatch({ messages: [dlqMsg] }, env);
    expect(dlqMsg.ack).toHaveBeenCalledTimes(1);
    expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0.008, 6);

    // 4xx non-429 in queue handler refunds 0.008 atomically once -> reserved_usd = 0
    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn(async () => new Response('Unprocessable', { status: 422 })) as unknown as typeof fetch;
    try {
      const msg422 = { body: { jobId: 'rig_4xx_1', userId: 'u2', tier: 'fast_draft' }, ack: vi.fn(), retry: vi.fn() };
      await worker.queue(
        { queue: 'rig-3d-job', messages: [msg422] },
        { ...env, MODAL_ENDPOINT_URL: 'https://modal.example.com/submit' },
        { waitUntil() {} }
      );
      expect(msg422.ack).toHaveBeenCalledTimes(1);
      expect(db.jobs.get('rig_4xx_1')?.status).toBe('failed');
      expect(db.jobs.get('rig_4xx_1')?.cost_settled).toBe(1);
      expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0, 6);

      // Re-running DLQ on rig_4xx_1 does not double-refund
      const dlq422 = { body: { jobId: 'rig_4xx_1' }, ack: vi.fn() };
      await processRigDlqBatch({ messages: [dlq422] }, env);
      expect(db.budget.get('2026-12')?.reserved_usd).toBeCloseTo(0, 6);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('hardens PUT /api/rig/raw/:jobId (queued-only, pendingAssets allowlist, 14MB stream cap, preserved updatedAt) and webhook 6MB cap', async () => {
    const db = createStatefulMockDb();
    const r2Store = new Map<string, Uint8Array>();
    const env = {
      DB: db,
      JWT_SECRET: 'test_secret_123456',
      ALLOW_UNSIGNED_WEBHOOK: '1',
      RIG_R2: {
        async put(key: string, val: unknown) {
          const buf = val instanceof ArrayBuffer ? val : await new Response(val as ReadableStream).arrayBuffer();
          r2Store.set(key, new Uint8Array(buf));
        },
      },
      RIG_QUEUE: { async send() {} },
    };

    const sub = await worker.fetch(
      new Request('https://kagit.test/api/rig/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-user-id': 'usr_put_hard' },
        body: JSON.stringify({
          jobId: 'job_put_hard_1',
          uploadMode: 'ticketed_r2',
          pendingAssets: ['front', 'view_180'],
          tier: 'fast_draft',
          zeroTemplate: true,
          enforceQuadDeform: true,
          minCleftSeparationMm: 3.2,
        }),
      }),
      env,
      {}
    );
    expect(sub.status).toBe(202);
    const subJson = (await sub.json()) as { rawUploadUrl: string; uploadTicket: string };
    const basePutPath = subJson.rawUploadUrl.split('?')[0];
    const initialUpdatedAt = db.jobs.get('job_put_hard_1')?.updated_at;

    // 1. Disallowed asset key -> 400 INVALID_ASSET_KEY
    const badAssetRes = await worker.fetch(
      new Request(`https://kagit.test${basePutPath}?asset=evil_extra`, {
        method: 'PUT',
        headers: { 'Content-Type': 'image/png', 'X-Rig-Upload-Ticket': subJson.uploadTicket },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
      {}
    );
    expect(badAssetRes.status).toBe(400);

    // 2. Streaming >14MB without Content-Length -> 413 PAYLOAD_TOO_LARGE
    const over14MbStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new Uint8Array(8 * 1024 * 1024));
        controller.enqueue(new Uint8Array(7 * 1024 * 1024));
        controller.close();
      },
    });
    const overPutRes = await worker.fetch(
      new Request(`https://kagit.test${basePutPath}?asset=front`, {
        method: 'PUT',
        headers: { 'Content-Type': 'image/png', 'X-Rig-Upload-Ticket': subJson.uploadTicket },
        body: over14MbStream,
        duplex: 'half',
      } as RequestInit),
      env,
      {}
    );
    expect(overPutRes.status).toBe(413);

    // 3. Valid PUT preserves updatedAt (so 180s queued reaper TTL is not postponed)
    const okPutRes = await worker.fetch(
      new Request(`https://kagit.test${basePutPath}?asset=front`, {
        method: 'PUT',
        headers: { 'Content-Type': 'image/png', 'X-Rig-Upload-Ticket': subJson.uploadTicket },
        body: new Uint8Array([1, 2, 3, 4]),
      }),
      env,
      {}
    );
    expect(okPutRes.status).toBe(200);
    expect(db.jobs.get('job_put_hard_1')?.updated_at).toBe(initialUpdatedAt);

    // 4. Non-queued job rejects PUT with 409 JOB_NOT_QUEUED
    db.jobs.get('job_put_hard_1')!.status = 'processing';
    const nonQueuedRes = await worker.fetch(
      new Request(`https://kagit.test${basePutPath}?asset=view_180`, {
        method: 'PUT',
        headers: { 'Content-Type': 'image/png', 'X-Rig-Upload-Ticket': subJson.uploadTicket },
        body: new Uint8Array([5, 6, 7, 8]),
      }),
      env,
      {}
    );
    expect(nonQueuedRes.status).toBe(409);

    // 5. Webhook >6MB pre-parse cap -> 413 PAYLOAD_TOO_LARGE
    const bigWebhookBody = '{"jobId":"job_put_hard_1","pad":"' + 'X'.repeat(6 * 1024 * 1024 + 64) + '"}';
    const bigWhRes = await worker.fetch(
      new Request('https://kagit.test/api/rig/webhook', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: bigWebhookBody,
      }),
      env,
      {}
    );
    expect(bigWhRes.status).toBe(413);
  });
});

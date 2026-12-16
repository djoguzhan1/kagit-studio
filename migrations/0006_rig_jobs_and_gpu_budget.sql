-- INKTROPE / Kagit Studio — 3D Rig Jobs & Monthly GPU Budget Ledger (Cloudflare D1)
-- Supports worker/index.js saveRigJob / getRigJob and recordGpuSpend / getGpuSpend.

CREATE TABLE IF NOT EXISTS rig_jobs (
  job_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT 'anon',
  status TEXT NOT NULL DEFAULT 'queued',
  tier TEXT NOT NULL DEFAULT 'fast_draft',
  progress INTEGER NOT NULL DEFAULT 0,
  r2_raw_key TEXT,
  glb_r2_key TEXT,
  model_meta_json TEXT,
  error TEXT,
  quality_verification_json TEXT,
  elapsed_seconds REAL,
  pipeline_config_json TEXT,
  artifacts_json TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rig_jobs_user_created
  ON rig_jobs(user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_rig_jobs_status
  ON rig_jobs(status);

CREATE TABLE IF NOT EXISTS rig_gpu_monthly_budget (
  month_key TEXT PRIMARY KEY,
  spent_usd REAL NOT NULL DEFAULT 0,
  spent_try REAL NOT NULL DEFAULT 0,
  job_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);

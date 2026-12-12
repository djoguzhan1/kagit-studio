-- INKTROPE V4 — Boost & Render Jobs, Monthly Provider Budget & R2 Asset Ledger (Cloudflare D1)
-- Backward compatible with migrations 0001 through 0004.

CREATE TABLE IF NOT EXISTS boost_jobs (
  job_id TEXT PRIMARY KEY,
  user_id TEXT,
  actor_key TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued',
  provider TEXT NOT NULL DEFAULT 'hetzner-cx43',
  mode TEXT NOT NULL DEFAULT 'boost',
  recipe_r2_key TEXT,
  output_r2_key TEXT,
  duration_sec REAL NOT NULL DEFAULT 0,
  estimated_cost_usd REAL NOT NULL DEFAULT 0,
  error_code TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_boost_jobs_actor_created
  ON boost_jobs(actor_key, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_boost_jobs_status
  ON boost_jobs(status);

CREATE TABLE IF NOT EXISTS boost_monthly_budget (
  month_key TEXT PRIMARY KEY,
  runpod_spent_usd REAL NOT NULL DEFAULT 0,
  runpod_cap_usd REAL NOT NULL DEFAULT 8.50,
  modal_spent_usd REAL NOT NULL DEFAULT 0,
  modal_soft_cap_usd REAL NOT NULL DEFAULT 27.50,
  modal_jobs_count INTEGER NOT NULL DEFAULT 0,
  hetzner_jobs_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS boost_assets (
  asset_id TEXT PRIMARY KEY,
  job_id TEXT,
  actor_key TEXT NOT NULL,
  r2_key TEXT NOT NULL,
  content_type TEXT NOT NULL,
  size_bytes INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_boost_assets_job
  ON boost_assets(job_id);

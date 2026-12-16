-- INKTROPE / Kagit Studio — 3D Rig Jobs v2 State Machine, Budget Reservation & Webhook Nonce Dedup (Cloudflare D1)
-- Extends 0006_rig_jobs_and_gpu_budget.sql.

ALTER TABLE rig_jobs ADD COLUMN route TEXT NOT NULL DEFAULT 'route_b_cartoon';
ALTER TABLE rig_jobs ADD COLUMN month_key TEXT NOT NULL DEFAULT '';
ALTER TABLE rig_jobs ADD COLUMN state_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE rig_jobs ADD COLUMN reserved_cost_usd REAL NOT NULL DEFAULT 0;
ALTER TABLE rig_jobs ADD COLUMN actual_gpu_cost_usd REAL NOT NULL DEFAULT 0;
ALTER TABLE rig_jobs ADD COLUMN actual_cpu_cost_usd REAL NOT NULL DEFAULT 0;
ALTER TABLE rig_jobs ADD COLUMN cost_settled INTEGER NOT NULL DEFAULT 0;
ALTER TABLE rig_jobs ADD COLUMN gate_report_json TEXT;
ALTER TABLE rig_jobs ADD COLUMN modal_call_id TEXT;

CREATE INDEX IF NOT EXISTS idx_rig_jobs_status_updated
  ON rig_jobs(status, updated_at, cost_settled);

ALTER TABLE rig_gpu_monthly_budget ADD COLUMN reserved_usd REAL NOT NULL DEFAULT 0;
ALTER TABLE rig_gpu_monthly_budget ADD COLUMN reserved_try REAL NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS rig_webhook_nonces (
  nonce TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  received_at TEXT NOT NULL,
  expires_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rig_webhook_nonces_expires
  ON rig_webhook_nonces(expires_at);

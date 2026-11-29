-- INKTROPE F2-06 Edge Vault, 3-Branch Google OAuth, Tombstone Sync & Rate-Limit Hardening (Cloudflare D1)
-- Preserves 100% backward compatibility with 0001_init.sql, 0002_ai_budget_and_cache.sql, and 0003_shared_links.sql.

ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0;
UPDATE users SET email_verified = 1 WHERE google_sub IS NOT NULL;

CREATE TABLE IF NOT EXISTS project_tombstones (
  user_id TEXT NOT NULL,
  project_id TEXT NOT NULL,
  deleted_at TEXT NOT NULL,
  PRIMARY KEY (user_id, project_id)
);

CREATE INDEX IF NOT EXISTS idx_project_tombstones_user_del
  ON project_tombstones(user_id, deleted_at DESC);

CREATE TABLE IF NOT EXISTS oauth_link_challenges (
  id TEXT PRIMARY KEY,
  existing_user_id TEXT NOT NULL,
  google_sub TEXT NOT NULL,
  email TEXT NOT NULL,
  name TEXT,
  avatar_url TEXT,
  token_hash TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_oauth_link_challenges_exp
  ON oauth_link_challenges(expires_at);

CREATE INDEX IF NOT EXISTS idx_oauth_link_challenges_user
  ON oauth_link_challenges(existing_user_id);

CREATE TABLE IF NOT EXISTS edge_rate_limits (
  bucket_key TEXT PRIMARY KEY,
  hit_count INTEGER NOT NULL DEFAULT 1,
  reset_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edge_rate_limits_reset
  ON edge_rate_limits(reset_at);

CREATE INDEX IF NOT EXISTS idx_ai_ledger_actor
  ON ai_usage_ledger(actor_key);

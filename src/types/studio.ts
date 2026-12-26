import type {
  DrawingSourceKind,
  StrataGate0Output,
  StrataGate1Output,
  StrataGate2Output,
  StrataGateId,
  StrataGateState,
  StrataSceneDraft,
} from '../engine-slot/types';

export type StudioTheme = 'paper' | 'cinema';

export type StudioLocale = 'tr' | 'en';

/**
 * Per-account isolated local vault scope matching `db.ts` (`'guest'` or raw `userId`, e.g. `'usr_...'`).
 */
export type VaultScope = 'guest' | string;

/**
 * Normalizes a user identifier into the canonical `VaultScope` used by `db.ts`
 * (`'guest'` when signed out/empty; raw `userId` such as `'usr_abc'` when signed in,
 * stripping any accidental `'user:'` prefix so `inktrope:u:${scope}:...` keys never double-prefix).
 */
export function toUserVaultScope(userId: string | null | undefined): VaultScope {
  if (typeof userId !== 'string') return 'guest';
  const trimmed = userId.trim();
  if (!trimmed || trimmed === 'guest') return 'guest';
  if (trimmed.startsWith('user:')) {
    const bare = trimmed.slice(5).trim();
    return bare || 'guest';
  }
  return trimmed;
}

export function isGuestVaultScope(scope: VaultScope | null | undefined): scope is 'guest' {
  return !scope || scope === 'guest';
}

export type StorageMode = 'idb' | 'memory-fallback';

export type StorageHealthReason =
  | 'healthy'
  | 'quota-exceeded'
  | 'idb-unavailable'
  | 'idb-corrupt'
  | 'security-restricted'
  | 'write-failed'
  | (string & {});

export interface StorageHealthSnapshot {
  mode: StorageMode;
  scope: VaultScope;
  reason: StorageHealthReason | null;
  dirtyProjectCount: number;
  pendingBlobCount: number;
  quarantinedCount: number;
  unsavedRamMirrorActive?: boolean;
  updatedAt: string;
}

export interface QuarantinedProjectSummary {
  id: string;
  name: string;
  reason: string;
  quarantinedAt: string;
  rawBytesLength: number;
}

export interface LocalProjectTombstone {
  id: string;
  deletedAt: string;
}

export type CloudSyncStatus =
  | 'guest'
  | 'idle'
  | 'syncing'
  | 'synced'
  | 'offline'
  | 'offline-pending'
  | 'auth-expired'
  | 'quota-exceeded'
  | 'conflict-recovered'
  | 'error';

export type CloudSyncDetailedStatus = CloudSyncStatus;

export interface CloudSyncState {
  status: CloudSyncStatus;
  lastSyncedAt?: string | null;
  errorMessage?: string | null;
  dirtyProjectCount?: number;
  pendingLogout?: boolean;
}

export interface CloudApiSessionMismatch409 {
  error: string;
  code: 'session_user_mismatch' | 'account_mismatch';
}

export interface GoogleOAuthLinkPromptState {
  pending: boolean;
  emailHint?: string;
  hasExistingProjects?: boolean;
  expiresInSec?: number;
}

/** Canonical Inktrope Actor data model (Single Source of Truth across all 4 surfaces). */
export interface InktropeActor {
  readonly id: string;
  readonly schemaVersion: 2;
  readonly name: string;
  readonly sourceKind: DrawingSourceKind;
  readonly sourceBlobKey: string | null;
  readonly width: number;
  readonly height: number;
  readonly gateStates: Readonly<Record<StrataGateId, StrataGateState>>;
  readonly gate0: StrataGate0Output | null;
  readonly gate1: StrataGate1Output | null;
  readonly gate2: StrataGate2Output | null;
  readonly sceneDraft: StrataSceneDraft;
  readonly legacyPreserved?: boolean;
  readonly createdAt: string;
  readonly updatedAt: string;
}

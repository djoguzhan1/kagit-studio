export const CANONICAL_ALLOWED_CLOUD_BLOB_MIMES: readonly [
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
];

export type CanonicalCloudBlobMime = (typeof CANONICAL_ALLOWED_CLOUD_BLOB_MIMES)[number];

export interface CloudBlobInspectionResult {
  ok: boolean;
  mime: string;
  sniffedMime?: string | null;
  reason?:
    | 'empty_payload'
    | 'disallowed_declared_mime'
    | 'dimensions_exceeded'
    | 'invalid_image_header'
    | 'unsupported_ftyp_brand'
    | 'video_not_allowed_in_vault'
    | 'forbidden_markup_signature'
    | 'forbidden_container_signature'
    | 'unknown_media_signature';
  width?: number;
  height?: number;
}

export interface InktropeWorkerEnv {
  DB?: unknown;
  ASSETS?: { fetch(request: Request): Promise<Response> };
  GOOGLE_CLIENT_ID?: string;
  GOOGLE_CLIENT_SECRET?: string;
  /** Preserved for stable KVKK SHA-256 anonymization of historical ai_usage_ledger rows. */
  AI_LEDGER_SALT?: string;
  SESSION_PEPPER?: string;
}

export interface StrataEngineSlotStatusResponse {
  ok: true;
  engine: 'STRATA-2.5D';
  status: 'disconnected';
  connected: false;
  gates: {
    gate0: false;
    gate1: false;
    gate2: false;
    gate3: false;
  };
  message: string;
}

export interface StrataEngineSlotUnavailableResponse {
  ok: false;
  code: 'STRATA_ENGINE_NOT_CONNECTED';
  engine: 'STRATA-2.5D';
  status: 'disconnected';
  error: string;
}

export function handleEngineSlot(request: Request, url: URL): Response;

export function anonymizeAiLedgerForDeletedUser(
  env: InktropeWorkerEnv | unknown,
  userId: string
): Promise<string>;

export function tryOptionalD1Query<T>(
  db: unknown,
  queryFn: (db: any) => Promise<T>,
  fallbackValue?: T
): Promise<T>;

export function enforceEdgeRateLimit(
  env: InktropeWorkerEnv | unknown,
  bucketKey: string,
  maxHits: number,
  windowMs: number,
  nowMs?: number
): Promise<{ allowed: boolean; hits: number; resetAt: number }>;

export function normalizeCloudBlobMime(rawMime?: string | null): string;

export function inspectCloudVaultBlob(
  bytes: Uint8Array,
  declaredMime?: string | null
): CloudBlobInspectionResult;

export function parseSafeJsonObject(rawText: string): Record<string, unknown> | null;

declare const workerDefault: {
  fetch(request: Request, env: InktropeWorkerEnv | unknown, ctx: unknown): Promise<Response>;
};
export default workerDefault;

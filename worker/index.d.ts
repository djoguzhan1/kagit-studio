export const AI_MONTHLY_HARD_CAP_USD: number;
export const AI_DAILY_FREE_NEURONS: number;
export const AI_USD_PER_1K_NEURONS: number;
export const AI_MODEL_DIRECTOR: string;
export const AI_MODEL_SIDE_GUIDE: string;
export const AI_NEURONS_DIRECTOR_EST: number;
export const AI_NEURONS_SIDE_GUIDE_EST: number;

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
    | 'forbidden_container_signature';
  width?: number;
  height?: number;
}

export interface AiBudgetQuotaResult {
  allowed: boolean;
  reason?: 'budget_capped' | 'daily_limit';
  used: number;
  limit: number;
  billableUsd: number;
  monthUsd: number;
  todayNeurons: number;
  dayKey: string;
  monthKey: string;
}

export interface AiAtomicReservationResult extends AiBudgetQuotaResult {
  reserved: boolean;
  ledgerRowId?: number | null;
}

export function computeBillableUsdForCall(todayNeuronsBefore: number, callNeurons: number): number;

export function checkAiBudgetAndQuota(
  env: unknown,
  actorKey: string,
  signedIn: boolean,
  feature: 'direct_film' | 'side_guide',
  estNeurons: number
): Promise<AiBudgetQuotaResult>;

export function reserveAiBudgetAtomically(
  env: unknown,
  actorKey: string,
  signedIn: boolean,
  feature: 'direct_film' | 'side_guide',
  model: string,
  estNeurons: number
): Promise<AiAtomicReservationResult>;

export function anonymizeAiLedgerForDeletedUser(
  env: unknown,
  userId: string
): Promise<string>;

export function tryOptionalD1Query<T>(
  db: unknown,
  queryFn: (db: any) => Promise<T>,
  fallbackValue?: T
): Promise<T>;

export function enforceEdgeRateLimit(
  env: unknown,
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
  fetch(request: Request, env: unknown, ctx: unknown): Promise<Response>;
};
export default workerDefault;

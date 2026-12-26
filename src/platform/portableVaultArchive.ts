import type {
  InktropeActor,
  QuarantinedProjectSummary,
  StudioLocale,
  VaultScope,
} from '../types/studio';
import {
  CANONICAL_ALLOWED_MEDIA_MIMES,
  isCanonicalAllowedMediaMime,
  normalizeDeclaredMediaMime,
  type CanonicalAllowedMediaMime,
} from './canonicalMediaMime';
import {
  ArchiveValidationError,
  MAX_ARCHIVE_COMPRESSED_BYTES,
  parseSafeJson,
  preflightVerifyZipCentralDir,
  toLocalizedArchiveError,
  validateArchiveEntryBlob,
  validateZipFilePreflight,
} from './archiveValidator';
import {
  buildZipBlob,
  estimateZipTotalSize,
  extractZipEntries,
  writeZipChunks,
  type ZipEntryInput,
} from './zipBuilder';
import {
  collectAllReferencedBlobKeys,
  getActiveStorageScope,
  loadAllActorsForScope,
  loadBlob,
  loadBlobForScope,
  loadQuarantineRecords,
  makeId,
  withTransientBlobLease,
} from './db';
import {
  adaptLegacyStudioProjectToActor,
  collectActorBlobKeys,
  partitionAndSanitizeActors,
  sanitizeBlobKeyOrNull,
} from './actorSchemaValidator';
import {
  LEGACY_ARCHIVE_FORMAT_ID,
  readLegacyLocaleFallback,
} from './legacyStorageMigration';
import { OpfsStreamingWriter, type OpfsStreamingWriterOptions } from './opfsWriterWorker';
import type { ScopeEpochTicket } from './scopeEpochGuard';

/**
 * Portable `.inktrope.zip` Vault Archive (`src/platform/portableVaultArchive.ts`).
 * - Writes strictly `format: 'inktrope-backup-v3'`.
 * - Reads legacy backup archives seamlessly via `LEGACY_ARCHIVE_FORMAT_ID`.
 * - Streams archives larger than `8 MiB` through bounded-memory `OpfsStreamingWriter`.
 * - Atomic `withTransientBlobLease` rollback ensures 0 orphan blobs on corrupt imports.
 */

export const CURRENT_ARCHIVE_FORMAT_ID = 'inktrope-backup-v3' as const;
export const OPFS_STREAMING_THRESHOLD_BYTES = 8 * 1024 * 1024; // 8 MiB
export const SAFE_IMPORT_MIMES: ReadonlySet<string> = new Set<string>(
  CANONICAL_ALLOWED_MEDIA_MIMES
);

export type ProgressCallback = (label: string, percent: number) => void;

export function sanitizeImportMime(
  rawMime: string | undefined | null,
  fallback: CanonicalAllowedMediaMime = 'image/png'
): CanonicalAllowedMediaMime {
  const normalized = normalizeDeclaredMediaMime(rawMime);
  return isCanonicalAllowedMediaMime(normalized) ? normalized : fallback;
}

function resolveFallbackLocale(explicit?: StudioLocale): StudioLocale {
  if (explicit === 'tr' || explicit === 'en') return explicit;
  try {
    if (typeof document !== 'undefined' && document.documentElement?.lang === 'en') {
      return 'en';
    }
  } catch {
    // ignore
  }
  return readLegacyLocaleFallback() ?? 'tr';
}

function sanitizeArchiveFilename(name: string, fallback = 'inktrope_oyuncu'): string {
  const cleaned = (name || fallback)
    .replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_')
    .replace(/_+/g, '_')
    .replace(/^_|_$/g, '')
    .slice(0, 60);
  return cleaned || fallback;
}

export function triggerArchiveDownload(blob: Blob, filename: string): void {
  if (
    typeof document === 'undefined' ||
    typeof URL === 'undefined' ||
    typeof URL.createObjectURL !== 'function'
  ) {
    return;
  }
  const url = URL.createObjectURL(blob);
  try {
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    if (document.body && typeof document.body.appendChild === 'function') {
      document.body.appendChild(a);
    }
    if (typeof a.click === 'function') {
      a.click();
    }
    if (document.body && typeof document.body.removeChild === 'function') {
      try {
        document.body.removeChild(a);
      } catch {
        // ignore detached mock node
      }
    }
  } finally {
    const timer = setTimeout(() => {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // ignore
      }
    }, 1500);
    if (typeof (timer as unknown as { unref?: () => void })?.unref === 'function') {
      (timer as unknown as { unref: () => void }).unref();
    }
  }
}

export async function finalizeZipBlobWithStreamingGuard(
  entries: ZipEntryInput[],
  filename: string,
  streamingThresholdBytes = OPFS_STREAMING_THRESHOLD_BYTES,
  writerOptions?: OpfsStreamingWriterOptions
): Promise<{ blob: Blob; usedStreamingWriter: boolean }> {
  const estimatedSize = estimateZipTotalSize(entries);
  if (estimatedSize <= streamingThresholdBytes) {
    return { blob: buildZipBlob(entries), usedStreamingWriter: false };
  }

  const writer = new OpfsStreamingWriter();
  try {
    await writer.init(filename, writerOptions);
    await writeZipChunks(entries, (chunk) => writer.writeChunk(chunk));
    await writer.finalize();
    const streamedFile = await writer.getFinalizedFile();
    if (!streamedFile) {
      throw new Error('OpfsStreamingWriter finalized without producing an output archive.');
    }
    return {
      blob:
        streamedFile.type === 'application/zip'
          ? streamedFile
          : streamedFile.slice(0, streamedFile.size, 'application/zip'),
      usedStreamingWriter: true,
    };
  } catch (err) {
    await writer.abort().catch(() => {});
    throw err;
  }
}

export async function exportPortableBackupZip(
  actor: InktropeActor,
  onProgress?: ProgressCallback,
  opts?: { skipDownload?: boolean; streamingThresholdBytes?: number }
): Promise<{ filename: string; blob: Blob; mimeType: string; usedStreamingWriter: boolean }> {
  const blobKeys = collectActorBlobKeys(actor);
  const entries: ZipEntryInput[] = [];
  const mimeMap: Record<string, string> = {};
  const keysArr = Array.from(blobKeys);

  for (let i = 0; i < keysArr.length; i++) {
    const safeKey = sanitizeBlobKeyOrNull(keysArr[i]);
    if (!safeKey) continue;
    const blob = await loadBlob(safeKey);
    if (!blob) continue;
    mimeMap[safeKey] = sanitizeImportMime(blob.type || 'image/png', 'image/png');
    entries.push({
      name: `blobs/${safeKey}`,
      data: new Uint8Array(await blob.arrayBuffer()),
    });
    onProgress?.(
      `Medya yedekleniyor (${i + 1}/${keysArr.length})`,
      Math.round(((i + 1) / Math.max(1, keysArr.length)) * 85)
    );
  }

  const manifest = JSON.stringify(
    {
      format: CURRENT_ARCHIVE_FORMAT_ID,
      exportedAt: new Date().toISOString(),
      actor,
      mimeMap,
    },
    null,
    2
  );
  entries.unshift({ name: 'manifest.json', data: new TextEncoder().encode(manifest) });

  const filename = `${sanitizeArchiveFilename(actor.name)}.inktrope.zip`;
  const { blob: zipBlob, usedStreamingWriter } = await finalizeZipBlobWithStreamingGuard(
    entries,
    filename,
    opts?.streamingThresholdBytes
  );
  if (!opts?.skipDownload) {
    triggerArchiveDownload(zipBlob, filename);
  }
  onProgress?.('Yedek indirildi!', 100);
  return { filename, blob: zipBlob, mimeType: 'application/zip', usedStreamingWriter };
}

export interface EmergencyBackupOptions {
  actors?: InktropeActor[];
  scope?: VaultScope;
  filenamePrefix?: string;
  skipDownload?: boolean;
  streamingThresholdBytes?: number;
  onProgress?: ProgressCallback;
}

export interface EmergencyBackupResult {
  filename: string;
  blob: Blob;
  mimeType: string;
  actorCount: number;
  blobCount: number;
  usedStreamingWriter: boolean;
}

export async function exportEmergencyStudioBackupZip(
  optsOrActors?: EmergencyBackupOptions | InktropeActor[]
): Promise<EmergencyBackupResult> {
  const opts: EmergencyBackupOptions = Array.isArray(optsOrActors)
    ? { actors: optsOrActors }
    : optsOrActors ?? {};

  const targetScope = opts.scope ?? getActiveStorageScope();
  const actors = opts.actors ?? (await loadAllActorsForScope(targetScope).catch(() => []));
  const quarantined = await loadQuarantineRecords(targetScope).catch(() => []);

  const blobKeys = collectAllReferencedBlobKeys(actors);
  for (const q of quarantined) {
    for (const k of q.extractedBlobKeys) {
      const cleanKey = sanitizeBlobKeyOrNull(k);
      if (cleanKey) blobKeys.add(cleanKey);
    }
  }

  const entries: ZipEntryInput[] = [];
  const mimeMap: Record<string, string> = {};
  const keysArr = Array.from(blobKeys);
  let packedBlobs = 0;

  for (let i = 0; i < keysArr.length; i++) {
    const safeKey = sanitizeBlobKeyOrNull(keysArr[i]);
    if (!safeKey) continue;
    const blob = await loadBlobForScope(targetScope, safeKey);
    if (!blob) continue;
    mimeMap[safeKey] = sanitizeImportMime(blob.type || 'image/png', 'image/png');
    entries.push({
      name: `blobs/${safeKey}`,
      data: new Uint8Array(await blob.arrayBuffer()),
    });
    packedBlobs += 1;
    opts.onProgress?.(
      `Acil yedek hazırlanıyor (${i + 1}/${keysArr.length})`,
      Math.round(((i + 1) / Math.max(1, keysArr.length)) * 85)
    );
  }

  const quarantineSummaries: QuarantinedProjectSummary[] = quarantined.map((q) => ({
    id: q.id,
    name: q.name,
    reason: q.reason,
    quarantinedAt: q.quarantinedAt,
    rawBytesLength: q.rawBytesLength,
  }));

  const manifestObj = {
    format: CURRENT_ARCHIVE_FORMAT_ID,
    emergencyVault: true,
    exportedAt: new Date().toISOString(),
    scope: targetScope,
    ...(actors[0] ? { actor: actors[0] } : {}),
    actors,
    ...(quarantineSummaries.length > 0 ? { quarantined: quarantineSummaries } : {}),
    mimeMap,
  };

  entries.unshift({
    name: 'manifest.json',
    data: new TextEncoder().encode(JSON.stringify(manifestObj, null, 2)),
  });

  if (quarantined.length > 0) {
    entries.push({
      name: 'quarantine_diagnostics.json',
      data: new TextEncoder().encode(JSON.stringify(quarantined, null, 2)),
    });
  }

  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const prefix = sanitizeArchiveFilename(opts.filenamePrefix || 'inktrope_acil_yedek');
  const filename = `${prefix}_${stamp}.inktrope.zip`;

  const { blob: zipBlob, usedStreamingWriter } = await finalizeZipBlobWithStreamingGuard(
    entries,
    filename,
    opts.streamingThresholdBytes
  );

  if (!opts.skipDownload) {
    triggerArchiveDownload(zipBlob, filename);
  }
  opts.onProgress?.('Acil yedek indirildi!', 100);

  return {
    filename,
    blob: zipBlob,
    mimeType: 'application/zip',
    actorCount: actors.length,
    blobCount: packedBlobs,
    usedStreamingWriter,
  };
}

interface ParsedVaultManifest {
  format?: unknown;
  actor?: unknown;
  actors?: unknown[];
  project?: unknown;
  projects?: unknown[];
  mimeMap?: Record<string, string>;
}

const ACCEPTED_ARCHIVE_FORMATS = new Set<string>([
  CURRENT_ARCHIVE_FORMAT_ID,
  LEGACY_ARCHIVE_FORMAT_ID,
]);

async function parseAndValidateBackupArchive(
  file: File | Blob
): Promise<{ entries: Map<string, Uint8Array>; manifest: ParsedVaultManifest }> {
  validateZipFilePreflight(file, MAX_ARCHIVE_COMPRESSED_BYTES);
  const bytes = new Uint8Array(await file.arrayBuffer());
  preflightVerifyZipCentralDir(bytes);
  const entries = extractZipEntries(bytes);

  const manifestBytes = entries.get('manifest.json');
  if (!manifestBytes || manifestBytes.byteLength === 0) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Missing manifest.json in backup archive'
    );
  }

  let manifestText: string;
  try {
    manifestText = new TextDecoder('utf-8', { fatal: true }).decode(manifestBytes);
  } catch {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Invalid UTF-8 in manifest.json'
    );
  }

  const manifest = parseSafeJson<ParsedVaultManifest>(manifestText, {
    maxBytes: 24 * 1024 * 1024,
    maxDepth: 32,
  });

  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Malformed backup manifest root'
    );
  }

  if (
    typeof manifest.format !== 'string' ||
    manifest.format.trim().length === 0 ||
    !ACCEPTED_ARCHIVE_FORMATS.has(manifest.format)
  ) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      `Unsupported or missing backup format: ${String(manifest.format ?? '')}`
    );
  }

  const rawMimeMap =
    manifest.mimeMap && typeof manifest.mimeMap === 'object' && !Array.isArray(manifest.mimeMap)
      ? manifest.mimeMap
      : undefined;

  for (const [entryPath, entryBytes] of entries.entries()) {
    if (entryPath === 'manifest.json' || entryPath === 'quarantine_diagnostics.json') continue;
    if (entryPath.startsWith('blobs/')) {
      const rawKey = entryPath.slice('blobs/'.length);
      if (!sanitizeBlobKeyOrNull(rawKey)) {
        throw new ArchiveValidationError(
          'UNSAFE_CONTENT',
          'archiveErrUnsafeContent',
          `Invalid blob key in archive: ${entryPath}`
        );
      }
      validateArchiveEntryBlob(entryPath, entryBytes, rawMimeMap?.[rawKey]);
    } else {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        `Unexpected file entry in backup archive: ${entryPath}`
      );
    }
  }

  return { entries, manifest };
}

async function remapSingleActorWithEntries(
  cleanActor: InktropeActor,
  entries: Map<string, Uint8Array>,
  mimeMap: Record<string, string> | undefined,
  saveFn: (blob: Blob, freshKey: string) => Promise<string>,
  sharedKeyMap: Map<string, string>
): Promise<InktropeActor> {
  const remap = async (
    oldKey: string | null | undefined,
    kind: 'image' | 'audio' = 'image'
  ): Promise<string | null> => {
    const safeOldKey = sanitizeBlobKeyOrNull(oldKey);
    if (!safeOldKey) return null;
    if (sharedKeyMap.has(safeOldKey)) {
      return sharedKeyMap.get(safeOldKey)!;
    }

    const entryPath = `blobs/${safeOldKey}`;
    const raw = entries.get(entryPath);
    if (!raw) return null;

    const validated = validateArchiveEntryBlob(entryPath, raw, mimeMap?.[safeOldKey], {
      defaultKind: kind,
    });

    const copy = new Uint8Array(raw.byteLength);
    copy.set(raw);
    const freshKey = makeId('blob');
    const savedKey = await saveFn(new Blob([copy], { type: validated.safeMime }), freshKey);
    sharedKeyMap.set(safeOldKey, savedKey);
    return savedKey;
  };

  const sourceBlobKey = await remap(cleanActor.sourceBlobKey, 'image');

  let gate0 = cleanActor.gate0;
  if (gate0) {
    const cleanedFrontBlobKey = await remap(gate0.cleanedFrontBlobKey, 'image');
    gate0 = cleanedFrontBlobKey ? { ...gate0, cleanedFrontBlobKey } : null;
  }

  let gate1 = cleanActor.gate1;
  if (gate1) {
    const views = { ...gate1.views };
    for (const [k, v] of Object.entries(views) as Array<[keyof typeof views, string]>) {
      views[k] = (await remap(v, 'image')) ?? v;
    }
    const expressions = { ...gate1.expressions };
    for (const [k, v] of Object.entries(expressions) as Array<
      [keyof typeof expressions, string]
    >) {
      expressions[k] = (await remap(v, 'image')) ?? v;
    }
    gate1 = { ...gate1, views, expressions };
  }

  let gate2 = cleanActor.gate2;
  if (gate2) {
    const layers = await Promise.all(
      gate2.layers.map(async (layer) => ({
        ...layer,
        pngBlobKey: (await remap(layer.pngBlobKey, 'image')) ?? layer.pngBlobKey,
      }))
    );
    gate2 = { ...gate2, layers };
  }

  let sceneDraft = cleanActor.sceneDraft;
  if (sceneDraft.speech.kind === 'audio') {
    const audioBlobKey = await remap(sceneDraft.speech.audioBlobKey, 'audio');
    sceneDraft = {
      ...sceneDraft,
      speech: audioBlobKey
        ? { ...sceneDraft.speech, audioBlobKey }
        : { kind: 'none' },
    };
  }

  return {
    ...cleanActor,
    id: makeId('act'),
    sourceBlobKey,
    gate0,
    gate1,
    gate2,
    sceneDraft,
    updatedAt: new Date().toISOString(),
  };
}

/**
 * Restores a single `.inktrope.zip` (`inktrope-backup-v3`) or legacy backup (`LEGACY_ARCHIVE_FORMAT_ID`)
 * into an `InktropeActor` with atomic `withTransientBlobLease` rollback.
 */
export async function importPortableBackupZip(
  file: File | Blob,
  locale?: StudioLocale
): Promise<InktropeActor> {
  const loc = resolveFallbackLocale(locale);
  try {
    const { entries, manifest } = await parseAndValidateBackupArchive(file);
    const candidateRaw =
      manifest.actor ??
      (Array.isArray(manifest.actors) && manifest.actors.length > 0 ? manifest.actors[0] : null) ??
      manifest.project ??
      (Array.isArray(manifest.projects) && manifest.projects.length > 0
        ? manifest.projects[0]
        : null);

    const cleanActor = adaptLegacyStudioProjectToActor(candidateRaw, loc);
    if (!cleanActor) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Backup manifest does not contain a valid actor'
      );
    }

    const rawMimeMap =
      manifest.mimeMap && typeof manifest.mimeMap === 'object' && !Array.isArray(manifest.mimeMap)
        ? manifest.mimeMap
        : undefined;

    return await withTransientBlobLease(
      async (lease) => {
        const sharedKeyMap = new Map<string, string>();
        const restored = await remapSingleActorWithEntries(
          cleanActor,
          entries,
          rawMimeMap,
          (blob, freshKey) => lease.saveLeasedBlob(blob, freshKey),
          sharedKeyMap
        );
        lease.commit();
        return restored;
      },
      { rollbackOnError: true }
    );
  } catch (err) {
    throw toLocalizedArchiveError(err, loc);
  }
}

/**
 * Restores all valid `InktropeActor` entries from a multi-actor `.inktrope.zip` or legacy backup.
 */
export async function importPortableVaultActorsZip(
  file: File | Blob,
  locale?: StudioLocale,
  opts?: { scope?: VaultScope; ticket?: ScopeEpochTicket }
): Promise<InktropeActor[]> {
  const loc = resolveFallbackLocale(locale);
  try {
    const { entries, manifest } = await parseAndValidateBackupArchive(file);
    opts?.ticket?.assertCurrentScope();
    const rawList = Array.isArray(manifest.actors)
      ? manifest.actors
      : manifest.actor
        ? [manifest.actor]
        : Array.isArray(manifest.projects)
          ? manifest.projects
          : manifest.project
            ? [manifest.project]
            : [];

    const { valid } = partitionAndSanitizeActors(rawList, loc);
    if (valid.length === 0) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'No valid actors found in backup archive'
      );
    }

    const rawMimeMap =
      manifest.mimeMap && typeof manifest.mimeMap === 'object' && !Array.isArray(manifest.mimeMap)
        ? manifest.mimeMap
        : undefined;

    return await withTransientBlobLease(
      async (lease) => {
        const sharedKeyMap = new Map<string, string>();
        const restoredList: InktropeActor[] = [];
        for (const cleanActor of valid) {
          opts?.ticket?.assertCurrentScope();
          restoredList.push(
            await remapSingleActorWithEntries(
              cleanActor,
              entries,
              rawMimeMap,
              (blob, freshKey) => lease.saveLeasedBlob(blob, freshKey),
              sharedKeyMap
            )
          );
        }
        opts?.ticket?.assertCurrentScope();
        lease.commit();
        return restoredList;
      },
      { scope: opts?.scope ?? opts?.ticket?.activeScope, rollbackOnError: true }
    );
  } catch (err) {
    if (err && typeof err === 'object' && (err as { name?: unknown }).name === 'StaleScopeEpochError') {
      throw err;
    }
    throw toLocalizedArchiveError(err, loc);
  }
}

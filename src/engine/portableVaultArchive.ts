import type {
  AspectPreset,
  CelFrame,
  PaperStyleId,
  QuarantinedProjectSummary,
  StudioLocale,
  StudioProject,
  VaultScope,
} from '../types/studio';
import type { FilmActor } from '../types/film';
import {
  VIEW_ANGLE_ORDER,
  type CharacterMasterRig,
  type CharacterViewAngle,
  type CustomEyeKey,
  type CustomMouthKey,
  type RigViewSlot,
} from '../types/masterRig';
import type { StagePropId } from './shareCodec';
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
  deflateRawSync,
  extractZipEntries,
  inflateRawSync,
  type ZipEntryInput,
} from './zipBuilder';
import {
  canvasToPngBlob,
  canvasToWebpOrJpegBlob,
  collectAllReferencedBlobKeys,
  getActiveStorageScope,
  loadAllProjectsForScope,
  loadBlob,
  loadBlobForScope,
  loadQuarantineRecords,
  makeId,
  withBitmapLeaseScope,
  withTransientBlobLease,
} from './db';
import {
  collectMasterRigBlobKeys,
  partitionAndSanitizeProjects,
  sanitizeAndNormalizeProject,
  sanitizeBlobKeyOrNull,
  sanitizeMasterRigDataUrls,
  sanitizeRasterDataUrl,
} from './projectSchemaValidator';
import { renderFrameComposite } from './frameComposite';
import { translate } from '../i18n/translations';

/**
 * Canonical Portable Vault Backup & Share Snapshot Engine (`src/engine/portableVaultArchive.ts`, Rank 3).
 * - Zero `useStudioStore` or `exportEngine` imports (`Tarjan SCC = 0`).
 * - Full `CharacterMasterRig` (`project.masterRig` + `filmGraph.actor(s).masterRig`) packaging & safe remapping.
 * - Transactional rollback via `withTransientBlobLease` (`0` orphan blobs on corrupt archives or share links).
 * - Canonical `/` root share URLs (`https://origin/?s=...` & `https://origin/#inktrope-snap=...`).
 */

export type ProgressCallback = (label: string, percent: number) => void;

export const SAFE_IMPORT_MIMES: ReadonlySet<string> = new Set<string>(
  CANONICAL_ALLOWED_MEDIA_MIMES
);

const VALID_MOUTH_KEYS: readonly CustomMouthKey[] = ['closed', 'A', 'E', 'O', 'U', 'smile'];
const VALID_EYE_KEYS: readonly CustomEyeKey[] = ['neutral', 'happy', 'surprised', 'angry'];
const VALID_STAGE_MODES = new Set(['dance', 'talk', 'film', 'pull']);
const VALID_STAGE_MOODS = new Set(['natural', 'joy', 'cool', 'sneak', 'sprint']);
const VALID_STAGE_WORLDS = new Set(['rainy', 'meadow', 'space', 'concert', 'escape']);
const VALID_STAGE_PROPS = new Set<StagePropId>(['none', 'umbrella', 'cape', 'ball']);

export function sanitizeImportMime(
  rawMime: string | undefined | null,
  fallback: CanonicalAllowedMediaMime = 'image/png'
): CanonicalAllowedMediaMime {
  const normalized = normalizeDeclaredMediaMime(rawMime);
  if (isCanonicalAllowedMediaMime(normalized)) {
    return normalized;
  }
  return fallback;
}

function resolveFallbackLocale(explicit?: StudioLocale): StudioLocale {
  if (explicit === 'tr' || explicit === 'en') return explicit;
  try {
    if (typeof document !== 'undefined' && document.documentElement?.lang === 'en') {
      return 'en';
    }
    if (typeof localStorage !== 'undefined') {
      const uiRaw = localStorage.getItem('kagit:ui-prefs:v1');
      if (uiRaw && uiRaw.includes('"en"')) {
        return 'en';
      }
      const raw = localStorage.getItem('kagit:prefs:v1');
      if (raw && raw.includes('"en"')) {
        return 'en';
      }
    }
  } catch {
    // ignore restricted storage / non-DOM runtimes
  }
  return 'tr';
}

function sanitizeArchiveFilename(name: string, fallback = 'inktrope_proje'): string {
  const cleaned = (name || fallback)
    .replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_')
    .replace(/_+/g, '_')
    .replace(/^_|_$/g, '')
    .slice(0, 60);
  return cleaned || fallback;
}

export function triggerArchiveDownload(blob: Blob, filename: string): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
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

function collectProjectAndMasterRigBlobKeys(projects: StudioProject[], out?: Set<string>): Set<string> {
  const keys = collectAllReferencedBlobKeys(projects);
  const target = out ?? new Set<string>();
  for (const k of keys) target.add(k);

  for (const proj of projects) {
    collectMasterRigBlobKeys(proj.masterRig, target);
    if (proj.filmGraph) {
      collectMasterRigBlobKeys(proj.filmGraph.actor?.masterRig, target);
      if (Array.isArray(proj.filmGraph.actors)) {
        for (const castActor of proj.filmGraph.actors) {
          collectMasterRigBlobKeys(castActor?.masterRig, target);
        }
      }
    }
  }
  return target;
}

/**
 * Sanitizes inline `dataUrl` fields and remaps every `blobKey` inside a `CharacterMasterRig`
 * (`sourceBlobKey`, `views.*.blobKey`, `faceSprites.mouthBlobKeys[*]`, `faceSprites.eyeBlobKeys[*]`).
 */
export async function remapMasterRigBlobs(
  rig: CharacterMasterRig | null | undefined,
  remapFn: (oldKey: string | null | undefined, kind?: 'image' | 'audio') => Promise<string | null>
): Promise<CharacterMasterRig | undefined> {
  const sanitized = sanitizeMasterRigDataUrls(rig);
  if (!sanitized) return undefined;

  const rawSanitized = sanitized as CharacterMasterRig & {
    sourceBlobKey?: string | null;
    sourceDataUrl?: string;
  };

  const nextViews: Partial<Record<CharacterViewAngle, RigViewSlot>> = {};
  for (const angle of VIEW_ANGLE_ORDER) {
    const slot = sanitized.views[angle];
    if (!slot) continue;
    const remappedSlotKey = slot.blobKey ? await remapFn(slot.blobKey, 'image') : null;
    nextViews[angle] = {
      ...slot,
      ...(slot.blobKey !== undefined ? { blobKey: remappedSlotKey } : {}),
    };
  }

  let nextFace = sanitized.faceSprites;
  if (sanitized.faceSprites) {
    const fs = sanitized.faceSprites;
    const mouthBlobKeys: Partial<Record<CustomMouthKey, string>> = {};
    if (fs.mouthBlobKeys) {
      for (const mk of VALID_MOUTH_KEYS) {
        const mapped = await remapFn(fs.mouthBlobKeys[mk], 'image');
        if (mapped) mouthBlobKeys[mk] = mapped;
      }
    }

    const eyeBlobKeys: Partial<Record<CustomEyeKey, string>> = {};
    if (fs.eyeBlobKeys) {
      for (const ek of VALID_EYE_KEYS) {
        const mapped = await remapFn(fs.eyeBlobKeys[ek], 'image');
        if (mapped) eyeBlobKeys[ek] = mapped;
      }
    }

    nextFace = {
      autoInkStyle: fs.autoInkStyle,
      ...(fs.mouths && Object.keys(fs.mouths).length > 0 ? { mouths: fs.mouths } : {}),
      ...(fs.eyes && Object.keys(fs.eyes).length > 0 ? { eyes: fs.eyes } : {}),
      ...(Object.keys(mouthBlobKeys).length > 0 ? { mouthBlobKeys } : {}),
      ...(Object.keys(eyeBlobKeys).length > 0 ? { eyeBlobKeys } : {}),
    };
  }

  const out: CharacterMasterRig & { sourceBlobKey?: string | null; sourceDataUrl?: string } = {
    ...sanitized,
    id: makeId('mstr'),
    views: nextViews,
    ...(nextFace ? { faceSprites: nextFace } : {}),
  };

  if ('sourceBlobKey' in rawSanitized && rawSanitized.sourceBlobKey) {
    out.sourceBlobKey = await remapFn(rawSanitized.sourceBlobKey, 'image');
  }

  return out;
}

/**
 * Exports a single `StudioProject` into a self-contained `.inktrope.zip` binary backup archive
 * including all multi-scene frames, backgrounds, FK/mesh rigs, 360° `MasterRig` views/sprites,
 * 1..6 Film cast actors, audio tracks, and reference images.
 */
export async function exportPortableBackupZip(
  project: StudioProject,
  onProgress?: ProgressCallback
): Promise<{ filename: string; blob: Blob; mimeType: string }> {
  const blobKeys = collectProjectAndMasterRigBlobKeys([project]);

  const entries: ZipEntryInput[] = [];
  const mimeMap: Record<string, string> = {};
  const keysArr = Array.from(blobKeys);

  for (let i = 0; i < keysArr.length; i++) {
    const key = keysArr[i];
    const safeKey = sanitizeBlobKeyOrNull(key);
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
      format: 'kagit-backup-v2',
      exportedAt: new Date().toISOString(),
      project,
      mimeMap,
    },
    null,
    2
  );
  entries.unshift({ name: 'manifest.json', data: new TextEncoder().encode(manifest) });

  const zipBlob = buildZipBlob(entries);
  const filename = `${sanitizeArchiveFilename(project.name)}.inktrope.zip`;
  triggerArchiveDownload(zipBlob, filename);
  onProgress?.('Yedek indirildi!', 100);
  return { filename, blob: zipBlob, mimeType: 'application/zip' };
}

export interface EmergencyBackupOptions {
  projects?: StudioProject[];
  scope?: VaultScope;
  filenamePrefix?: string;
  skipDownload?: boolean;
  onProgress?: ProgressCallback;
}

export interface EmergencyBackupResult {
  filename: string;
  blob: Blob;
  mimeType: string;
  projectCount: number;
  blobCount: number;
}

/**
 * Exports all projects (including unflushed RAM-mirror drawings and quarantined project diagnostics)
 * in the target vault scope into a single emergency `.inktrope.zip` archive (`StorageHealthBanner` & `signOutAccount`).
 */
export async function exportEmergencyStudioBackupZip(
  optsOrProjects?: EmergencyBackupOptions | StudioProject[]
): Promise<EmergencyBackupResult> {
  const opts: EmergencyBackupOptions = Array.isArray(optsOrProjects)
    ? { projects: optsOrProjects }
    : optsOrProjects ?? {};

  const targetScope = opts.scope ?? getActiveStorageScope();
  const projects =
    opts.projects ?? (await loadAllProjectsForScope(targetScope).catch(() => []));
  const quarantined = await loadQuarantineRecords(targetScope).catch(() => []);

  const blobKeys = collectProjectAndMasterRigBlobKeys(projects);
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
    format: 'kagit-backup-v2',
    emergencyVault: true,
    exportedAt: new Date().toISOString(),
    scope: targetScope,
    ...(projects[0] ? { project: projects[0] } : {}),
    projects,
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

  const zipBlob = buildZipBlob(entries);
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const prefix = sanitizeArchiveFilename(opts.filenamePrefix || 'inktrope_acil_yedek');
  const filename = `${prefix}_${stamp}.inktrope.zip`;

  if (!opts.skipDownload) {
    triggerArchiveDownload(zipBlob, filename);
  }
  opts.onProgress?.('Acil yedek indirildi!', 100);

  return {
    filename,
    blob: zipBlob,
    mimeType: 'application/zip',
    projectCount: projects.length,
    blobCount: packedBlobs,
  };
}

async function remapSingleSanitizedProjectWithEntries(
  cleanProj: StudioProject,
  entries: Map<string, Uint8Array>,
  mimeMap: Record<string, string> | undefined,
  saveFn: (blob: Blob, freshKey: string) => Promise<string>,
  sharedKeyMap: Map<string, string>
): Promise<StudioProject> {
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

    const validated = validateArchiveEntryBlob(
      entryPath,
      raw,
      mimeMap?.[safeOldKey],
      { defaultKind: kind }
    );

    const copy = new Uint8Array(raw.byteLength);
    copy.set(raw);
    const freshKey = makeId('blob');
    const savedKey = await saveFn(new Blob([copy], { type: validated.safeMime }), freshKey);
    sharedKeyMap.set(safeOldKey, savedKey);
    return savedKey;
  };

  const remapFrames = async (frames: CelFrame[]): Promise<CelFrame[]> =>
    Promise.all(
      frames.map(async (f) => ({
        ...f,
        id: makeId('frm'),
        thumbKey: await remap(f.thumbKey, 'image'),
        paperOriginalBlobKey: await remap(f.paperOriginalBlobKey, 'image'),
        layers: await Promise.all(
          f.layers.map(async (l) => ({
            ...l,
            id: makeId('lyr'),
            blobKey: await remap(l.blobKey, 'image'),
          }))
        ),
      }))
    );

  const remapFilmActor = async (actor: FilmActor): Promise<FilmActor> => {
    const remappedMasterRig = await remapMasterRigBlobs(actor.masterRig, remap);
    return {
      ...actor,
      ...(remappedMasterRig ? { masterRig: remappedMasterRig } : {}),
      sourceBlobKey: await remap(actor.sourceBlobKey, 'image'),
      decomposed: actor.decomposed
        ? {
            ...actor.decomposed,
            depthBlobKey: await remap(actor.decomposed.depthBlobKey, 'image'),
            normalBlobKey: await remap(actor.decomposed.normalBlobKey, 'image'),
            parts: await Promise.all(
              actor.decomposed.parts.map(async (pt) => ({
                ...pt,
                blobKey: (await remap(pt.blobKey, 'image')) ?? '',
              }))
            ),
          }
        : actor.decomposed ?? null,
    };
  };

  const newScenes = cleanProj.scenes
    ? await Promise.all(
        cleanProj.scenes.map(async (sc) => ({
          ...sc,
          id: makeId('scn'),
          backgroundBlobKey: await remap(sc.backgroundBlobKey, 'image'),
          frames: await remapFrames(sc.frames),
        }))
      )
    : undefined;

  const newFrames = newScenes?.[0]?.frames ?? (await remapFrames(cleanProj.frames));

  const newRigs = await Promise.all(
    (cleanProj.rigs ?? []).map(async (r) => ({
      ...r,
      id: makeId('rig'),
      sourceBlobKey: (await remap(r.sourceBlobKey, 'image')) ?? '',
      parts: await Promise.all(
        r.parts.map(async (p) => ({
          ...p,
          blobKey: (await remap(p.blobKey, 'image')) ?? '',
        }))
      ),
    }))
  );

  const newMeshRigs = await Promise.all(
    (cleanProj.meshRigs ?? []).map(async (mr) => ({
      ...mr,
      id: makeId('mrg'),
      sourceBlobKey: (await remap(mr.sourceBlobKey, 'image')) ?? '',
    }))
  );

  const newMasterRig = await remapMasterRigBlobs(cleanProj.masterRig, remap);

  const newAudio = cleanProj.audio
    ? {
        ...cleanProj.audio,
        id: makeId('aud'),
        blobKey: (await remap(cleanProj.audio.blobKey, 'audio')) ?? '',
      }
    : null;

  const newRefs = await Promise.all(
    (cleanProj.references ?? []).map(async (ref) => ({
      ...ref,
      id: makeId('ref'),
      blobKey: (await remap(ref.blobKey, 'image')) ?? '',
    }))
  );

  let newFilmGraph = cleanProj.filmGraph;
  if (cleanProj.filmGraph) {
    const remappedPrimary = await remapFilmActor(cleanProj.filmGraph.actor);
    let remappedActors: FilmActor[] | undefined;
    if (cleanProj.filmGraph.actors && cleanProj.filmGraph.actors.length > 0) {
      remappedActors = await Promise.all(
        cleanProj.filmGraph.actors.map(async (a, idx) =>
          idx === 0 && a.id === cleanProj.filmGraph!.actor.id
            ? remappedPrimary
            : remapFilmActor(a)
        )
      );
    }
    newFilmGraph = {
      ...cleanProj.filmGraph,
      actor: remappedPrimary,
      ...(remappedActors ? { actors: remappedActors } : {}),
      world: {
        ...cleanProj.filmGraph.world,
        customBgBlobKey: await remap(cleanProj.filmGraph.world.customBgBlobKey, 'image'),
        decomposedBg: cleanProj.filmGraph.world.decomposedBg
          ? {
              ...cleanProj.filmGraph.world.decomposedBg,
              depthBlobKey: await remap(
                cleanProj.filmGraph.world.decomposedBg.depthBlobKey,
                'image'
              ),
              planes: await Promise.all(
                cleanProj.filmGraph.world.decomposedBg.planes.map(async (pl) => ({
                  ...pl,
                  blobKey: (await remap(pl.blobKey, 'image')) ?? '',
                }))
              ),
            }
          : cleanProj.filmGraph.world.decomposedBg ?? null,
      },
      shots: await Promise.all(
        cleanProj.filmGraph.shots.map(async (sh) => ({
          ...sh,
          id: makeId('sht'),
          voiceTrack: sh.voiceTrack
            ? {
                ...sh.voiceTrack,
                audioBlobKey: (await remap(sh.voiceTrack.audioBlobKey, 'audio')) ?? '',
              }
            : sh.voiceTrack ?? null,
        }))
      ),
    };
  }

  const now = new Date().toISOString();
  return {
    ...cleanProj,
    id: makeId('prj'),
    name: `${cleanProj.name}`,
    frames: newFrames,
    scenes: newScenes,
    activeSceneId: newScenes?.[0]?.id,
    backgroundBlobKey:
      newScenes?.[0]?.backgroundBlobKey ?? (await remap(cleanProj.backgroundBlobKey, 'image')),
    rigs: newRigs,
    meshRigs: newMeshRigs,
    ...(newMasterRig ? { masterRig: newMasterRig } : {}),
    audio: newAudio && newAudio.blobKey ? newAudio : null,
    references: newRefs.filter((r) => Boolean(r.blobKey)),
    filmGraph: newFilmGraph,
    updatedAt: now,
  };
}

interface ParsedVaultManifest {
  format?: unknown;
  project?: unknown;
  projects?: unknown[];
  mimeMap?: Record<string, string>;
}

async function parseAndValidateBackupArchive(
  file: File | Blob,
  loc: StudioLocale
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

  // Pre-validate EVERY `blobs/*` binary entry inside the archive so unreferenced malicious blobs cannot sneak through
  const rawMimeMap =
    manifest.mimeMap && typeof manifest.mimeMap === 'object' && !Array.isArray(manifest.mimeMap)
      ? manifest.mimeMap
      : undefined;

  for (const [entryPath, entryBytes] of entries.entries()) {
    if (entryPath === 'manifest.json' || entryPath === 'quarantine_diagnostics.json') {
      continue;
    }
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

  void loc;
  return { entries, manifest };
}

/**
 * Restores a `.inktrope.zip` / `.kagit.zip` project backup with:
 * - O(1) preflight (`<= 260 MB`),
 * - EOCD Central Directory + `seenLocalOffsets` + streaming `250 MB` / `32 MB` zip-bomb defense,
 * - Prototype-safe `parseSafeJson` + `sanitizeAndNormalizeProject` + `MasterRig` `dataUrl` hygiene,
 * - Pure-byte `validateArchiveEntryBlob` on every blob,
 * - Atomic `withTransientBlobLease` rollback (`0` orphan blobs on mid-archive error!).
 */
export async function importPortableBackupZip(
  file: File | Blob,
  locale?: StudioLocale
): Promise<StudioProject> {
  const loc = resolveFallbackLocale(locale);
  try {
    const { entries, manifest } = await parseAndValidateBackupArchive(file, loc);
    const candidateRaw =
      manifest.project ??
      (Array.isArray(manifest.projects) && manifest.projects.length > 0
        ? manifest.projects[0]
        : null);

    if (
      !candidateRaw ||
      typeof candidateRaw !== 'object' ||
      Array.isArray(candidateRaw) ||
      !Array.isArray((candidateRaw as { frames?: unknown }).frames)
    ) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Backup manifest does not contain a valid project'
      );
    }

    const cleanProj = sanitizeAndNormalizeProject(candidateRaw, loc);
    if (!cleanProj) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Project schema validation failed during archive import'
      );
    }

    const rawMimeMap =
      manifest.mimeMap && typeof manifest.mimeMap === 'object' && !Array.isArray(manifest.mimeMap)
        ? manifest.mimeMap
        : undefined;

    return await withTransientBlobLease(
      async (lease) => {
        const sharedKeyMap = new Map<string, string>();
        const restored = await remapSingleSanitizedProjectWithEntries(
          cleanProj,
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
 * Restores all valid `StudioProject` notebooks from a multi-project emergency `.inktrope.zip` archive
 * under a single atomic `withTransientBlobLease`.
 */
export async function importPortableVaultProjectsZip(
  file: File | Blob,
  locale?: StudioLocale
): Promise<StudioProject[]> {
  const loc = resolveFallbackLocale(locale);
  try {
    const { entries, manifest } = await parseAndValidateBackupArchive(file, loc);
    const rawList = Array.isArray(manifest.projects)
      ? manifest.projects
      : manifest.project
        ? [manifest.project]
        : [];

    const { valid } = partitionAndSanitizeProjects(rawList, loc);
    if (valid.length === 0) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'No valid notebooks found in backup archive'
      );
    }

    const rawMimeMap =
      manifest.mimeMap && typeof manifest.mimeMap === 'object' && !Array.isArray(manifest.mimeMap)
        ? manifest.mimeMap
        : undefined;

    return await withTransientBlobLease(
      async (lease) => {
        const sharedKeyMap = new Map<string, string>();
        const restoredList: StudioProject[] = [];
        for (const cleanProj of valid) {
          restoredList.push(
            await remapSingleSanitizedProjectWithEntries(
              cleanProj,
              entries,
              rawMimeMap,
              (blob, freshKey) => lease.saveLeasedBlob(blob, freshKey),
              sharedKeyMap
            )
          );
        }
        lease.commit();
        return restoredList;
      },
      { rollbackOnError: true }
    );
  } catch (err) {
    throw toLocalizedArchiveError(err, loc);
  }
}

// ============================================================================
// SHORT PROJECT & RASTER CHARACTER SHARE SNAPSHOTS (`/api/share` + Offline `#inktrope-snap=`)
// ============================================================================

function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function base64UrlToBytes(b64u: string): Uint8Array {
  if (!b64u || !/^[A-Za-z0-9\-_+/=]+$/.test(b64u)) {
    throw new Error('Malformed Base64URL payload');
  }
  if (b64u.length % 4 === 1) {
    throw new Error('Invalid Base64URL length');
  }
  const padded =
    b64u.replace(/-/g, '+').replace(/_/g, '/') + '==='.slice((b64u.length + 3) % 4);
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function blobToBase64Url(blob: Blob): Promise<string> {
  return bytesToBase64Url(new Uint8Array(await blob.arrayBuffer()));
}

export interface SerializedProjectSnapshot {
  v: 1;
  kind: 'project';
  name: string;
  aspect: AspectPreset;
  width: number;
  height: number;
  fps: 8 | 12 | 15 | 24;
  paperColor: string;
  paperStyle?: PaperStyleId;
  frames: {
    hold: number;
    note?: string;
    mime: string;
    dataB64u: string;
  }[];
}

export interface SerializedStageImageSnapshot {
  v: 1;
  kind: 'stage-image';
  mime: string;
  dataB64u: string;
  mode: 'dance' | 'talk' | 'film' | 'pull';
  mood: 'natural' | 'joy' | 'cool' | 'sneak' | 'sprint';
  world: 'rainy' | 'meadow' | 'space' | 'concert' | 'escape';
  prop?: StagePropId;
  voiceLine?: string;
}

type SerializedShareSnapshot = SerializedProjectSnapshot | SerializedStageImageSnapshot;

function getCanonicalShareRootUrl(): URL {
  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'https://inktrope.com';
  return new URL('/', origin);
}

/**
 * Publishes a compressed share snapshot to `/api/share` when available (`<= 490 KB`),
 * ALWAYS anchoring generated URLs to the canonical root `/` (`https://origin/?s=...` or
 * `https://origin/#inktrope-snap=...`) so sub-routes like `/about` or `/guide` never pollute share links!
 */
export async function publishSharePayload(
  kind: 'project' | 'stage-image',
  payloadB64u: string
): Promise<string> {
  const rootUrl = getCanonicalShareRootUrl();

  if (typeof fetch === 'function' && payloadB64u.length <= 490_000) {
    try {
      const res = await fetch('/api/share', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          kind,
          payloadB64: payloadB64u,
          mimeType: 'application/x-inktrope-snapshot',
        }),
      });
      if (res.ok) {
        const json = (await res.json()) as { id?: unknown };
        if (typeof json.id === 'string' && /^[A-Za-z0-9_-]{6,32}$/.test(json.id)) {
          const shortUrl = new URL('/', rootUrl.origin);
          shortUrl.searchParams.set('s', json.id);
          return shortUrl.toString();
        }
      }
    } catch {
      // Offline / static server fallback below
    }
  }

  return `${rootUrl.origin}/#inktrope-snap=${payloadB64u}`;
}

/** Creates a 1-click shareable URL for any multi-frame `StudioProject` */
export async function createProjectShareLink(project: StudioProject): Promise<string> {
  const hasDrawable =
    Boolean(project.backgroundBlobKey) ||
    (Array.isArray(project.frames) &&
      project.frames.some(
        (f) =>
          Boolean(f) &&
          (Boolean((f as { backgroundBlobKey?: string | null }).backgroundBlobKey) ||
            Boolean(f.paperOriginalBlobKey) ||
            (Array.isArray(f.layers) && f.layers.some((l) => Boolean(l?.blobKey))))
      ));
  if (!Array.isArray(project.frames) || project.frames.length === 0 || !hasDrawable) {
    throw new Error(translate(resolveFallbackLocale(), 'exportErrEmptyFrames'));
  }

  const maxFrames = Math.min(24, project.frames.length);
  const maxDim = maxFrames > 12 ? 320 : maxFrames > 6 ? 400 : 520;
  const webpQ = maxFrames > 10 ? 0.68 : 0.78;
  const scale = Math.min(1, maxDim / Math.max(1, project.width, project.height));
  const cw = Math.max(64, Math.round(project.width * scale));
  const ch = Math.max(64, Math.round(project.height * scale));

  const framesOut: SerializedProjectSnapshot['frames'] = [];
  for (let i = 0; i < maxFrames; i++) {
    const f = project.frames[i];
    const c = await renderFrameComposite(project, f, {
      width: cw,
      height: ch,
      hideRoughBlue: false,
      transparentBg: true,
      frameIndexInScene: i,
    });
    let blob: Blob;
    try {
      blob = await canvasToWebpOrJpegBlob(c, webpQ).catch(() => canvasToPngBlob(c));
    } finally {
      try {
        c.width = 0;
        c.height = 0;
      } catch {
        // ignore non-DOM test mocks
      }
    }
    framesOut.push({
      hold: Math.max(1, f.hold),
      note: f.note,
      mime: sanitizeImportMime(blob.type || 'image/webp', 'image/png'),
      dataB64u: await blobToBase64Url(blob),
    });
  }

  const snap: SerializedProjectSnapshot = {
    v: 1,
    kind: 'project',
    name: project.name,
    aspect: project.aspect,
    width: project.width,
    height: project.height,
    fps: project.fps,
    paperColor: project.paperColor,
    paperStyle: project.paperStyle,
    frames: framesOut,
  };

  const rawJson = new TextEncoder().encode(JSON.stringify(snap));
  const compressed = deflateRawSync(rawJson);
  const payloadB64u = bytesToBase64Url(compressed);
  return publishSharePayload('project', payloadB64u);
}

/** Creates a 1-click shareable URL for an uploaded PNG/paper character on `InstantAliveStage` */
export async function createStageImageShareLink(opts: {
  canvas: HTMLCanvasElement;
  mode: SerializedStageImageSnapshot['mode'];
  mood: SerializedStageImageSnapshot['mood'];
  world: SerializedStageImageSnapshot['world'];
  prop?: StagePropId;
  voiceLine?: string;
}): Promise<string> {
  const maxDim = 480;
  const scale = Math.min(1, maxDim / Math.max(1, opts.canvas.width, opts.canvas.height));
  const w = Math.max(32, Math.round(opts.canvas.width * scale));
  const h = Math.max(32, Math.round(opts.canvas.height * scale));
  const tmp = document.createElement('canvas');
  tmp.width = w;
  tmp.height = h;
  let blob: Blob;
  try {
    tmp.getContext('2d')!.drawImage(opts.canvas, 0, 0, w, h);

    blob = await new Promise<Blob>((resolve, reject) => {
      tmp.toBlob(
        (b) => {
          if (b) return resolve(b);
          tmp.toBlob(
            (png) => (png ? resolve(png) : reject(new Error('PNG failed'))),
            'image/png'
          );
        },
        'image/webp',
        0.84
      );
    });
  } finally {
    try {
      tmp.width = 0;
      tmp.height = 0;
    } catch {
      // ignore non-DOM test mocks
    }
  }

  const snap: SerializedStageImageSnapshot = {
    v: 1,
    kind: 'stage-image',
    mime: sanitizeImportMime(blob.type || 'image/png', 'image/png'),
    dataB64u: await blobToBase64Url(blob),
    mode: opts.mode,
    mood: opts.mood,
    world: opts.world,
    prop: opts.prop,
    voiceLine: opts.voiceLine?.slice(0, 120),
  };

  const rawJson = new TextEncoder().encode(JSON.stringify(snap));
  const compressed = deflateRawSync(rawJson);
  const payloadB64u = bytesToBase64Url(compressed);
  return publishSharePayload('stage-image', payloadB64u);
}

export type ResolvedSharedSnapshot =
  | { kind: 'project'; project: StudioProject }
  | {
      kind: 'stage-image';
      dataUrl: string;
      snapshot: SerializedStageImageSnapshot;
    };

const MAX_SHARED_SNAPSHOT_B64_CHARS = 1_400_000;
const MAX_SHARED_SNAPSHOT_INFLATED_BYTES = 8 * 1024 * 1024;

/** Decodes either `?s=<shortId>` (via `/api/share/:id`) or `#inktrope-snap=<b64u>` safely */
export async function resolveSharedSnapshotFromLocation(
  href?: string
): Promise<ResolvedSharedSnapshot | null> {
  try {
    const urlStr = href ?? (typeof window !== 'undefined' ? window.location.href : '');
    if (!urlStr) return null;
    const u = new URL(urlStr, 'https://inktrope.com');
    const shortId = u.searchParams.get('s');
    let payloadB64u: string | null = null;

    if (shortId && /^[A-Za-z0-9_-]{6,32}$/.test(shortId) && typeof fetch === 'function') {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 6_000);
      if (typeof (timer as unknown as { unref?: () => void })?.unref === 'function') {
        (timer as unknown as { unref: () => void }).unref();
      }
      try {
        const res = await fetch(`/api/share/${encodeURIComponent(shortId)}`, {
          signal: ctrl.signal,
        });
        if (res.ok) {
          const json = parseSafeJson<{ payloadB64?: unknown }>(await res.text(), {
            maxBytes: 2 * 1024 * 1024,
            maxDepth: 8,
          });
          if (typeof json?.payloadB64 === 'string') {
            payloadB64u = json.payloadB64.trim();
          }
        }
      } finally {
        clearTimeout(timer);
      }
    } else if (u.hash.startsWith('#inktrope-snap=')) {
      payloadB64u = u.hash.slice('#inktrope-snap='.length).trim();
    }

    if (!payloadB64u || payloadB64u.length > MAX_SHARED_SNAPSHOT_B64_CHARS) {
      return null;
    }

    const compressedBytes = base64UrlToBytes(payloadB64u);
    const inflated = inflateRawSync(compressedBytes, MAX_SHARED_SNAPSHOT_INFLATED_BYTES);
    const jsonText = new TextDecoder('utf-8', { fatal: true }).decode(inflated);
    const parsed = parseSafeJson<SerializedShareSnapshot>(jsonText, {
      maxBytes: MAX_SHARED_SNAPSHOT_INFLATED_BYTES,
      maxDepth: 24,
    });

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed) || parsed.v !== 1) {
      return null;
    }

    if (parsed.kind === 'stage-image') {
      if (typeof parsed.dataB64u !== 'string' || !parsed.dataB64u) return null;
      const rawBytes = base64UrlToBytes(parsed.dataB64u);
      const validated = validateArchiveEntryBlob('blobs/shared_stage', rawBytes, parsed.mime, {
        defaultKind: 'image',
        maxDimension: 4_096,
        maxPixels: 4_096 * 4_096,
      });
      if (validated.kind !== 'image') return null;

      let bin = '';
      const chunk = 0x8000;
      for (let i = 0; i < rawBytes.length; i += chunk) {
        bin += String.fromCharCode(...rawBytes.subarray(i, i + chunk));
      }
      const candidateDataUrl = `data:${validated.safeMime};base64,${btoa(bin)}`;
      const safeDataUrl = sanitizeRasterDataUrl(candidateDataUrl);
      if (!safeDataUrl) return null;

      const cleanSnap: SerializedStageImageSnapshot = {
        v: 1,
        kind: 'stage-image',
        mime: validated.safeMime,
        dataB64u: parsed.dataB64u,
        mode: VALID_STAGE_MODES.has(parsed.mode) ? parsed.mode : 'film',
        mood: VALID_STAGE_MOODS.has(parsed.mood) ? parsed.mood : 'joy',
        world: VALID_STAGE_WORLDS.has(parsed.world) ? parsed.world : 'rainy',
        prop: parsed.prop && VALID_STAGE_PROPS.has(parsed.prop) ? parsed.prop : 'none',
        ...(typeof parsed.voiceLine === 'string'
          ? { voiceLine: parsed.voiceLine.slice(0, 120) }
          : {}),
      };
      return { kind: 'stage-image', dataUrl: safeDataUrl, snapshot: cleanSnap };
    }

    if (parsed.kind === 'project' && Array.isArray(parsed.frames) && parsed.frames.length > 0) {
      const width = Math.max(
        128,
        Math.min(2560, Math.round(Number(parsed.width) || 1280))
      );
      const height = Math.max(
        128,
        Math.min(2560, Math.round(Number(parsed.height) || 720))
      );
      const paperColor =
        typeof parsed.paperColor === 'string' && /^#[0-9A-Fa-f]{6}$/.test(parsed.paperColor)
          ? parsed.paperColor
          : '#FAF6EE';

      return await withTransientBlobLease(
        async (lease) => {
          const frames: CelFrame[] = [];
          const boundedFrames = parsed.frames.slice(0, 48);

          for (let i = 0; i < boundedFrames.length; i++) {
            const sf = boundedFrames[i];
            if (!sf || typeof sf !== 'object' || typeof sf.dataB64u !== 'string') {
              throw new Error('Malformed shared project frame');
            }
            const raw = base64UrlToBytes(sf.dataB64u);
            const validated = validateArchiveEntryBlob(
              `blobs/shared_frame_${i}`,
              raw,
              sf.mime,
              { defaultKind: 'image' }
            );
            if (validated.kind !== 'image') {
              throw new Error('Invalid non-image shared frame payload');
            }

            const copy = new Uint8Array(raw.byteLength);
            copy.set(raw);
            const layerBlob = new Blob([copy], { type: validated.safeMime });
            const layerKey = await lease.saveLeasedBlob(layerBlob, makeId('blob'));

            let thumbKey: string | null = layerKey;
            if (typeof document !== 'undefined') {
              await withBitmapLeaseScope(async (bmpScope) => {
                const bmp = await bmpScope.acquire(layerKey);
                if (!bmp) return;
                const tc = document.createElement('canvas');
                tc.width = 512;
                tc.height = Math.max(180, Math.round((height / width) * 512));
                const tctx = tc.getContext('2d');
                if (!tctx) return;
                tctx.fillStyle = paperColor;
                tctx.fillRect(0, 0, tc.width, tc.height);
                tctx.drawImage(bmp, 0, 0, tc.width, tc.height);
                const tb = await canvasToWebpOrJpegBlob(tc, 0.85).catch(() => null);
                if (tb) {
                  thumbKey = await lease.saveLeasedBlob(tb, makeId('blob'));
                }
              });
            }

            const holdVal = Number(sf.hold);
            frames.push({
              id: makeId('frm'),
              hold: Math.max(
                1,
                Math.min(24, Number.isFinite(holdVal) ? Math.round(holdVal) : 1)
              ),
              note: typeof sf.note === 'string' ? sf.note.slice(0, 80) : undefined,
              thumbKey,
              layers: [
                {
                  id: makeId('lyr'),
                  name: 'Boya',
                  role: 'color',
                  visible: true,
                  locked: false,
                  opacity: 1,
                  blendMode: 'source-over',
                  blobKey: null,
                },
                {
                  id: makeId('lyr'),
                  name: 'Mürekkep',
                  role: 'ink',
                  visible: true,
                  locked: false,
                  opacity: 1,
                  blendMode: 'source-over',
                  blobKey: layerKey,
                },
              ],
            });
          }

          const sceneId = makeId('scn');
          const now = new Date().toISOString();
          const fps: 8 | 12 | 15 | 24 =
            parsed.fps === 8 || parsed.fps === 12 || parsed.fps === 15 || parsed.fps === 24
              ? parsed.fps
              : 12;
          const aspect: AspectPreset =
            parsed.aspect === '16:9' ||
            parsed.aspect === '9:16' ||
            parsed.aspect === '1:1' ||
            parsed.aspect === '4:3'
              ? parsed.aspect
              : '16:9';
          const paperStyle: PaperStyleId =
            parsed.paperStyle === 'bristol' ||
            parsed.paperStyle === 'grid' ||
            parsed.paperStyle === 'lined' ||
            parsed.paperStyle === 'kraft' ||
            parsed.paperStyle === 'acme12'
              ? parsed.paperStyle
              : 'bristol';

          const rawCandidateProject: StudioProject = {
            id: makeId('prj'),
            name: String(parsed.name || 'Paylaşılan Çizgi Film').slice(0, 80),
            aspect,
            width,
            height,
            fps,
            paperColor,
            paperStyle,
            paperGrain: 0.25,
            frames,
            scenes: [
              {
                id: sceneId,
                name: 'Sahne 1',
                frames,
                backgroundBlobKey: null,
                backgroundParallax: 0.35,
                cameraKeyframes: [],
                atmosphere: 'none',
              },
            ],
            activeSceneId: sceneId,
            rigs: [],
            meshRigs: [],
            audio: null,
            references: [],
            palette: ['#1C1917', '#E54D2E', '#2563EB', '#D99B26', '#16A34A', '#FAF6EE'],
            createdAt: now,
            updatedAt: now,
          };

          const sanitizedProject =
            sanitizeAndNormalizeProject(rawCandidateProject) ?? rawCandidateProject;
          lease.commit();
          return { kind: 'project', project: sanitizedProject };
        },
        { rollbackOnError: true }
      );
    }

    return null;
  } catch {
    return null;
  }
}

let bootSnapshotHrefKey: string | null = null;
let bootSnapshotInFlight: Promise<ResolvedSharedSnapshot | null> | null = null;

/**
 * Single-flight boot snapshot resolver (`VETO-S1-03`): guarantees React StrictMode double-mounts
 * or concurrent `bootstrap()` passes resolve `?s=` / `#inktrope-snap=` at most once per boot href.
 */
export function getBootSharedSnapshotOnce(
  initialHref?: string
): Promise<ResolvedSharedSnapshot | null> {
  const resolvedHref =
    initialHref ?? (typeof window !== 'undefined' ? window.location.href : '');
  if (!resolvedHref) {
    return Promise.resolve(null);
  }
  if (bootSnapshotInFlight && bootSnapshotHrefKey === resolvedHref) {
    return bootSnapshotInFlight;
  }
  bootSnapshotHrefKey = resolvedHref;
  bootSnapshotInFlight = resolveSharedSnapshotFromLocation(resolvedHref);
  return bootSnapshotInFlight;
}

export function resetBootSharedSnapshotForTests(): void {
  bootSnapshotHrefKey = null;
  bootSnapshotInFlight = null;
}

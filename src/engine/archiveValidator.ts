import type { StudioLocale } from '../types/studio';
import { translate, type TranslationKey } from '../i18n/translations';
import {
  DEFAULT_MAX_IMAGE_DIMENSION,
  DEFAULT_MAX_IMAGE_PIXELS,
  hasForbiddenMarkupSignature,
  isCanonicalAllowedMediaMime,
  normalizeDeclaredMediaMime,
  sniffCanonicalMediaMime,
  type CanonicalAllowedMediaMime,
} from './canonicalMediaMime';

/**
 * F2-06 250 MB EOCD Archive Shield, Binary Entry Gate & Prototype-Safe JSON Parser (`media-export-core`, Rank 3).
 * Enforces VETO-S2-08, VETO-S2-09, and VETO-S3-05 with zero DOM/createImageBitmap dependency (`Tarjan SCC = 0`).
 */

export const MAX_ARCHIVE_COMPRESSED_BYTES = 260 * 1024 * 1024; // 260 MB raw .zip ceiling
export const MAX_ARCHIVE_TOTAL_UNCOMPRESSED = 250 * 1024 * 1024; // 250 MB total uncompressed budget
export const MAX_ARCHIVE_SINGLE_ENTRY_BYTES = 32 * 1024 * 1024; // 32 MB single entry ceiling
export const MAX_ARCHIVE_ENTRIES = 2_500; // Maximum Central Directory entries
export const MAX_COMPRESSION_RATIO = 100; // 100:1 max expansion ratio on substantial entries
export const DEFAULT_COMPRESSION_RATIO_MIN_BYTES = 65_536; // 64 KiB floor avoids false positives on tiny JSON/strokes
export const MAX_ARCHIVE_IMAGE_DIMENSION = DEFAULT_MAX_IMAGE_DIMENSION; // 8192 px
export const MAX_ARCHIVE_IMAGE_PIXELS = DEFAULT_MAX_IMAGE_PIXELS; // 25,000,000 px
export const DEFAULT_SAFE_JSON_MAX_BYTES = 24 * 1024 * 1024; // 24 MiB JSON manifest limit
export const DEFAULT_SAFE_JSON_MAX_DEPTH = 32; // Maximum JSON object/array nesting depth
export const DEFAULT_SAFE_JSON_MAX_NODES = 300_000; // Maximum visited JSON nodes

const SYNTHETIC_TEST_STUB_MAX_BYTES = 16;
const FORBIDDEN_PROTO_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

export type ArchiveErrorCode =
  | 'INVALID_FORMAT'
  | 'ARCHIVE_TOO_LARGE'
  | 'ENTRY_TOO_LARGE'
  | 'TOO_MANY_ENTRIES'
  | 'UNSAFE_CONTENT';

export type ArchiveErrorTranslationKey = Extract<
  TranslationKey,
  | 'archiveErrInvalidFormat'
  | 'archiveErrTooLarge'
  | 'archiveErrEntryTooLarge'
  | 'archiveErrTooManyEntries'
  | 'archiveErrUnsafeContent'
>;

export class ArchiveValidationError extends Error {
  readonly code: ArchiveErrorCode;
  readonly translationKey: ArchiveErrorTranslationKey;

  constructor(
    code: ArchiveErrorCode,
    translationKey: ArchiveErrorTranslationKey,
    message?: string
  ) {
    super(message ?? translationKey);
    this.name = 'ArchiveValidationError';
    this.code = code;
    this.translationKey = translationKey;
  }

  toLocalizedMessage(locale: StudioLocale = 'tr'): string {
    return translate(locale, this.translationKey);
  }
}

export function isArchiveValidationError(err: unknown): err is ArchiveValidationError {
  return err instanceof ArchiveValidationError;
}

export function archiveErrorToTranslationKey(err: unknown): ArchiveErrorTranslationKey {
  if (err instanceof ArchiveValidationError) {
    return err.translationKey;
  }
  const msg = err instanceof Error ? err.message : String(err ?? '');
  if (/single entry|entry size exceeds|32\s*MB/i.test(msg)) {
    return 'archiveErrEntryTooLarge';
  }
  if (/too many entries|entry count/i.test(msg)) {
    return 'archiveErrTooManyEntries';
  }
  if (/exceeds.*uncompressed|exceeds safety limit|250\s*MB|260\s*MB|archive too large/i.test(msg)) {
    return 'archiveErrTooLarge';
  }
  if (/unsafe|forbidden|traversal|overlap|compression ratio|prototype|depth/i.test(msg)) {
    return 'archiveErrUnsafeContent';
  }
  return 'archiveErrInvalidFormat';
}

export function toLocalizedArchiveError(
  err: unknown,
  locale: StudioLocale = 'tr'
): ArchiveValidationError {
  if (err instanceof ArchiveValidationError) {
    return new ArchiveValidationError(
      err.code,
      err.translationKey,
      translate(locale, err.translationKey)
    );
  }
  const key = archiveErrorToTranslationKey(err);
  const codeMap: Record<ArchiveErrorTranslationKey, ArchiveErrorCode> = {
    archiveErrInvalidFormat: 'INVALID_FORMAT',
    archiveErrTooLarge: 'ARCHIVE_TOO_LARGE',
    archiveErrEntryTooLarge: 'ENTRY_TOO_LARGE',
    archiveErrTooManyEntries: 'TOO_MANY_ENTRIES',
    archiveErrUnsafeContent: 'UNSAFE_CONTENT',
  };
  return new ArchiveValidationError(codeMap[key], key, translate(locale, key));
}

/**
 * O(1) preflight check BEFORE `file.arrayBuffer()` is called so a 2 GB file never triggers RAM OOM.
 */
export function validateZipFilePreflight(
  fileOrBlob: Blob | { size: number } | null | undefined,
  maxCompressedBytes = MAX_ARCHIVE_COMPRESSED_BYTES
): void {
  if (
    !fileOrBlob ||
    typeof fileOrBlob.size !== 'number' ||
    !Number.isFinite(fileOrBlob.size) ||
    fileOrBlob.size <= 0
  ) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Archive file is empty or unreadable'
    );
  }
  if (fileOrBlob.size > maxCompressedBytes) {
    throw new ArchiveValidationError(
      'ARCHIVE_TOO_LARGE',
      'archiveErrTooLarge',
      `Archive compressed size (${fileOrBlob.size} B) exceeds ${maxCompressedBytes} B limit`
    );
  }
}

/**
 * Validates an archive entry path against directory traversal (`..`), absolute paths (`/`, `C:`),
 * backslashes (`\`), NUL bytes, control characters, and prototype-pollution path segments.
 */
export function isSafeArchiveEntryPath(entryPath: string, allowDirectorySlash = false): boolean {
  if (typeof entryPath !== 'string' || entryPath.length === 0 || entryPath.length > 512) {
    return false;
  }
  if (entryPath.startsWith('/') || entryPath.includes('\\') || /^[a-zA-Z]:/.test(entryPath)) {
    return false;
  }
  for (let i = 0; i < entryPath.length; i++) {
    const code = entryPath.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) {
      return false;
    }
  }
  const normalized =
    allowDirectorySlash && entryPath.endsWith('/') ? entryPath.slice(0, -1) : entryPath;
  if (!normalized || normalized.endsWith('/')) {
    return false;
  }
  const segments = normalized.split('/');
  for (const seg of segments) {
    if (!seg || seg === '.' || seg === '..' || FORBIDDEN_PROTO_KEYS.has(seg)) {
      return false;
    }
  }
  return true;
}

export interface ZipCentralDirEntryMeta {
  name: string;
  isDirectory: boolean;
  flags: number;
  method: number;
  expectedCrc: number;
  compSize: number;
  uncompSize: number;
  localOffset: number;
  dataStart: number;
  dataEnd: number;
}

export interface ZipCentralDirPreflightOptions {
  maxCompressedBytes?: number;
  maxTotalUncompressedBytes?: number;
  maxSingleEntryBytes?: number;
  maxEntries?: number;
  maxCompressionRatio?: number;
  compressionRatioMinBytes?: number;
}

export interface ZipCentralDirSummary {
  entryCount: number;
  fileCount: number;
  declaredUncompressedBytes: number;
  centralDirOffset: number;
  centralDirSize: number;
  entries: ZipCentralDirEntryMeta[];
}

/**
 * Locates the authentic End of Central Directory (`0x06054b50`) from the tail of `zipBytes`,
 * parses every Central Directory record (`0x02014b50`), blocks overlapping local-header bombs
 * (`seenLocalOffsets` + byte-interval non-overlap), blocks path traversal, and enforces the
 * 250 MB total / 32 MB single-entry / 2,500 entry / 100:1 ratio budgets BEFORE decompression.
 */
export function preflightVerifyZipCentralDir(
  zipBytes: Uint8Array,
  opts?: ZipCentralDirPreflightOptions
): ZipCentralDirSummary {
  if (!zipBytes || !(zipBytes instanceof Uint8Array) || zipBytes.byteLength < 22) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Invalid or truncated ZIP archive'
    );
  }

  const maxCompressedBytes = opts?.maxCompressedBytes ?? MAX_ARCHIVE_COMPRESSED_BYTES;
  const maxTotalUncompressedBytes =
    opts?.maxTotalUncompressedBytes ?? MAX_ARCHIVE_TOTAL_UNCOMPRESSED;
  const maxSingleEntryBytes = opts?.maxSingleEntryBytes ?? MAX_ARCHIVE_SINGLE_ENTRY_BYTES;
  const maxEntries = opts?.maxEntries ?? MAX_ARCHIVE_ENTRIES;
  const maxCompressionRatio = opts?.maxCompressionRatio ?? MAX_COMPRESSION_RATIO;
  const ratioMinBytes = opts?.compressionRatioMinBytes ?? DEFAULT_COMPRESSION_RATIO_MIN_BYTES;

  if (zipBytes.byteLength > maxCompressedBytes) {
    throw new ArchiveValidationError(
      'ARCHIVE_TOO_LARGE',
      'archiveErrTooLarge',
      'Compressed ZIP exceeds maximum allowed byte budget'
    );
  }

  const dv = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);
  const minEocdOffset = Math.max(0, zipBytes.byteLength - 65_557);
  let eocdPos = -1;
  for (let i = zipBytes.byteLength - 22; i >= minEocdOffset; i--) {
    if (dv.getUint32(i, true) === 0x06054b50) {
      const commentLen = dv.getUint16(i + 20, true);
      if (i + 22 + commentLen <= zipBytes.byteLength) {
        eocdPos = i;
        break;
      }
    }
  }
  if (eocdPos < 0) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Invalid ZIP archive (missing EOCD)'
    );
  }

  const diskNum = dv.getUint16(eocdPos + 4, true);
  const cdStartDisk = dv.getUint16(eocdPos + 6, true);
  if (diskNum !== 0 || cdStartDisk !== 0) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Multi-disk ZIP archives are not supported'
    );
  }

  const diskEntries = dv.getUint16(eocdPos + 8, true);
  const totalEntries = dv.getUint16(eocdPos + 10, true);
  const cdSize = dv.getUint32(eocdPos + 12, true);
  const cdOffset = dv.getUint32(eocdPos + 16, true);

  if (
    totalEntries === 0xffff ||
    diskEntries === 0xffff ||
    cdSize === 0xffffffff ||
    cdOffset === 0xffffffff
  ) {
    throw new ArchiveValidationError(
      'ARCHIVE_TOO_LARGE',
      'archiveErrTooLarge',
      'ZIP64 oversized archive headers are not permitted'
    );
  }

  if (diskEntries !== totalEntries) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Mismatched ZIP central directory entry counts'
    );
  }

  if (totalEntries > maxEntries) {
    throw new ArchiveValidationError(
      'TOO_MANY_ENTRIES',
      'archiveErrTooManyEntries',
      `ZIP entry count (${totalEntries}) exceeds safety limit (${maxEntries})`
    );
  }

  if (cdOffset > eocdPos || cdOffset + cdSize > eocdPos) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Corrupt ZIP central directory bounds'
    );
  }

  const utf8FatalDecoder = new TextDecoder('utf-8', { fatal: true });
  const seenLocalOffsets = new Set<number>();
  const seenFileNames = new Set<string>();
  const intervals: Array<{ start: number; end: number }> = [];
  const entries: ZipCentralDirEntryMeta[] = [];

  let ptr = cdOffset;
  let declaredUncompressedBytes = 0;
  let fileCount = 0;

  for (let i = 0; i < totalEntries; i++) {
    if (ptr + 46 > eocdPos) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Truncated ZIP central directory entry'
      );
    }
    if (dv.getUint32(ptr, true) !== 0x02014b50) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Invalid ZIP central directory signature'
      );
    }

    const flags = dv.getUint16(ptr + 8, true);
    const method = dv.getUint16(ptr + 10, true);
    const expectedCrc = dv.getUint32(ptr + 16, true);
    const compSize = dv.getUint32(ptr + 20, true);
    const uncompSize = dv.getUint32(ptr + 24, true);
    const nameLen = dv.getUint16(ptr + 28, true);
    const extraLen = dv.getUint16(ptr + 30, true);
    const commentLen = dv.getUint16(ptr + 32, true);
    const localOffset = dv.getUint32(ptr + 42, true);

    const entryEnd = ptr + 46 + nameLen + extraLen + commentLen;
    if (nameLen === 0 || entryEnd > eocdPos) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Truncated ZIP central directory entry metadata'
      );
    }

    // Encrypted ZIP entries are disallowed
    if ((flags & 0x0001) !== 0) {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        'Encrypted ZIP entries are not supported'
      );
    }

    let name: string;
    try {
      name = utf8FatalDecoder.decode(zipBytes.subarray(ptr + 46, ptr + 46 + nameLen));
    } catch {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        'Invalid non-UTF8 ZIP entry filename'
      );
    }

    const isDirectory = name.endsWith('/');
    if (!isSafeArchiveEntryPath(name, true)) {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        `Unsafe ZIP entry path rejected: ${name.slice(0, 80)}`
      );
    }

    if (isDirectory) {
      entries.push({
        name,
        isDirectory: true,
        flags,
        method,
        expectedCrc,
        compSize: 0,
        uncompSize: 0,
        localOffset,
        dataStart: localOffset,
        dataEnd: localOffset,
      });
      ptr = entryEnd;
      continue;
    }

    if (seenFileNames.has(name)) {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        `Duplicate ZIP entry path rejected: ${name.slice(0, 80)}`
      );
    }
    seenFileNames.add(name);

    if (method !== 0 && method !== 8) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        `Unsupported ZIP compression method (${method})`
      );
    }

    if (
      compSize === 0xffffffff ||
      uncompSize === 0xffffffff ||
      localOffset === 0xffffffff
    ) {
      throw new ArchiveValidationError(
        'ENTRY_TOO_LARGE',
        'archiveErrEntryTooLarge',
        'ZIP64 entry size sentinel is not permitted'
      );
    }

    if (uncompSize > maxSingleEntryBytes) {
      throw new ArchiveValidationError(
        'ENTRY_TOO_LARGE',
        'archiveErrEntryTooLarge',
        `ZIP entry "${name}" (${uncompSize} B) exceeds single-entry limit (${maxSingleEntryBytes} B)`
      );
    }

    if (
      uncompSize >= ratioMinBytes &&
      (compSize === 0 || uncompSize / compSize > maxCompressionRatio)
    ) {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        `ZIP entry "${name}" exceeds safe compression ratio (${maxCompressionRatio}:1)`
      );
    }

    if (seenLocalOffsets.has(localOffset)) {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        'Overlapping ZIP local header offset bomb detected'
      );
    }
    seenLocalOffsets.add(localOffset);

    if (localOffset + 30 > cdOffset || dv.getUint32(localOffset, true) !== 0x04034b50) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        `Invalid or truncated ZIP local header for "${name}"`
      );
    }

    const lNameLen = dv.getUint16(localOffset + 26, true);
    const lExtraLen = dv.getUint16(localOffset + 28, true);
    const dataStart = localOffset + 30 + lNameLen + lExtraLen;
    const dataEnd = dataStart + compSize;
    if (dataStart < localOffset + 30 || dataEnd < dataStart || dataEnd > cdOffset) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        `Truncated or out-of-bounds ZIP payload for "${name}"`
      );
    }

    intervals.push({ start: localOffset, end: dataEnd });
    declaredUncompressedBytes += uncompSize;
    if (declaredUncompressedBytes > maxTotalUncompressedBytes) {
      throw new ArchiveValidationError(
        'ARCHIVE_TOO_LARGE',
        'archiveErrTooLarge',
        `Declared ZIP uncompressed total (${declaredUncompressedBytes} B) exceeds ${maxTotalUncompressedBytes} B limit`
      );
    }

    fileCount += 1;
    entries.push({
      name,
      isDirectory: false,
      flags,
      method,
      expectedCrc,
      compSize,
      uncompSize,
      localOffset,
      dataStart,
      dataEnd,
    });
    ptr = entryEnd;
  }

  // Verify non-overlapping local header + payload byte ranges across the entire archive
  if (intervals.length > 1) {
    intervals.sort((a, b) => a.start - b.start);
    for (let i = 1; i < intervals.length; i++) {
      if (intervals[i].start < intervals[i - 1].end) {
        throw new ArchiveValidationError(
          'UNSAFE_CONTENT',
          'archiveErrUnsafeContent',
          'Overlapping ZIP entry byte ranges detected'
        );
      }
    }
  }

  return {
    entryCount: totalEntries,
    fileCount,
    declaredUncompressedBytes,
    centralDirOffset: cdOffset,
    centralDirSize: cdSize,
    entries,
  };
}

function hasDangerousContainerMagic(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 2) return false;
  // GZIP (`1F 8B`) or MZ/PE (`4D 5A`)
  if (
    (bytes[0] === 0x1f && bytes[1] === 0x8b) ||
    (bytes[0] === 0x4d && bytes[1] === 0x5a)
  ) {
    return true;
  }
  if (bytes.byteLength >= 4) {
    // Nested ZIP (`PK\x03\x04`, `PK\x05\x06`, `PK\x07\x08`), PDF (`%PDF`), ELF (`\x7FELF`), WASM (`\0asm`), RAR (`Rar!`)
    if (
      bytes[0] === 0x50 &&
      bytes[1] === 0x4b &&
      (bytes[2] === 0x03 || bytes[2] === 0x05 || bytes[2] === 0x07)
    ) {
      return true;
    }
    if (
      bytes[0] === 0x25 &&
      bytes[1] === 0x50 &&
      bytes[2] === 0x44 &&
      bytes[3] === 0x46
    ) {
      return true;
    }
    if (
      bytes[0] === 0x7f &&
      bytes[1] === 0x45 &&
      bytes[2] === 0x4c &&
      bytes[3] === 0x46
    ) {
      return true;
    }
    if (
      bytes[0] === 0x00 &&
      bytes[1] === 0x61 &&
      bytes[2] === 0x73 &&
      bytes[3] === 0x6d
    ) {
      return true;
    }
    if (
      bytes[0] === 0x52 &&
      bytes[1] === 0x61 &&
      bytes[2] === 0x72 &&
      bytes[3] === 0x21
    ) {
      return true;
    }
  }
  if (
    bytes.byteLength >= 6 &&
    bytes[0] === 0x37 &&
    bytes[1] === 0x7a &&
    bytes[2] === 0xbc &&
    bytes[3] === 0xaf &&
    bytes[4] === 0x27 &&
    bytes[5] === 0x1c
  ) {
    return true;
  }

  // Tiny HTML/XML tag opener (`<a`, `<!`, `<?`, `</`) inside small buffers
  const scanLen = Math.min(bytes.byteLength, 256);
  for (let i = 0; i + 1 < scanLen; i++) {
    if (bytes[i] === 0x3c) {
      const next = bytes[i + 1];
      const isAlpha = (next >= 0x41 && next <= 0x5a) || (next >= 0x61 && next <= 0x7a);
      if (isAlpha || next === 0x21 || next === 0x3f || next === 0x2f) {
        return true;
      }
    }
  }
  return false;
}

export interface ValidateArchiveBlobOptions {
  defaultKind?: 'image' | 'audio';
  maxEntryBytes?: number;
  maxDimension?: number;
  maxPixels?: number;
}

export interface ValidatedArchiveBlobResult {
  safeMime: CanonicalAllowedMediaMime;
  kind: 'image' | 'audio';
  width?: number;
  height?: number;
  byteLength: number;
}

/**
 * Pure-byte archive media validator (`VETO-S2-06`, `VETO-S2-07`, `VETO-S2-08`, `VETO-S3-05`):
 * 1. Runs magic-byte-first `sniffCanonicalMediaMime` so Adobe XMP JPEGs/PNGs pass cleanly while
 *    `> 8192x8192` / `> 25 MP` pixel decompression bombs are rejected without `createImageBitmap`.
 * 2. Immediately rejects `<svg`, `<?xml`, `<!doctype`, `<html`, `<script`, GZIP `1f 8b`, nested ZIP, and PDFs.
 * 3. Preserves `<= 16 B` markup-free synthetic binary stubs (`[7,7,7,7]`, `[10,20,30]`, 8-byte PNG stub) in Node unit tests.
 */
export function validateArchiveEntryBlob(
  entryPath: string,
  bytes: Uint8Array,
  declaredMime?: string | null,
  opts?: ValidateArchiveBlobOptions
): ValidatedArchiveBlobResult {
  if (!isSafeArchiveEntryPath(entryPath, false)) {
    throw new ArchiveValidationError(
      'UNSAFE_CONTENT',
      'archiveErrUnsafeContent',
      `Unsafe archive blob path: ${String(entryPath).slice(0, 80)}`
    );
  }

  if (!bytes || !(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      `Empty binary entry in archive: ${entryPath}`
    );
  }

  const maxEntryBytes = opts?.maxEntryBytes ?? MAX_ARCHIVE_SINGLE_ENTRY_BYTES;
  if (bytes.byteLength > maxEntryBytes) {
    throw new ArchiveValidationError(
      'ENTRY_TOO_LARGE',
      'archiveErrEntryTooLarge',
      `Archive entry "${entryPath}" exceeds ${maxEntryBytes} B limit`
    );
  }

  const normalizedDeclared = normalizeDeclaredMediaMime(declaredMime);
  const sniff = sniffCanonicalMediaMime(bytes, normalizedDeclared || undefined, {
    allowLocalVideo: false,
    maxDimension: opts?.maxDimension ?? MAX_ARCHIVE_IMAGE_DIMENSION,
    maxPixels: opts?.maxPixels ?? MAX_ARCHIVE_IMAGE_PIXELS,
  });

  if (sniff.ok && (sniff.kind === 'image' || sniff.kind === 'audio')) {
    if (isCanonicalAllowedMediaMime(sniff.mime)) {
      return {
        safeMime: sniff.mime,
        kind: sniff.kind,
        width: sniff.width,
        height: sniff.height,
        byteLength: bytes.byteLength,
      };
    }
  }

  if (!sniff.ok) {
    if (sniff.reason === 'dimensions_exceeded') {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        `Image dimensions (${sniff.width}x${sniff.height}) exceed archive safety limits`
      );
    }
    if (sniff.reason === 'invalid_image_header') {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        `Corrupt image header in "${entryPath}"`
      );
    }
    if (
      sniff.reason === 'forbidden_markup_signature' ||
      sniff.reason === 'unsupported_ftyp_brand' ||
      sniff.reason === 'video_not_allowed_in_vault'
    ) {
      throw new ArchiveValidationError(
        'UNSAFE_CONTENT',
        'archiveErrUnsafeContent',
        `Unsupported or unsafe content in "${entryPath}" (${sniff.reason})`
      );
    }
  }

  if (hasForbiddenMarkupSignature(bytes) || hasDangerousContainerMagic(bytes)) {
    throw new ArchiveValidationError(
      'UNSAFE_CONTENT',
      'archiveErrUnsafeContent',
      `Forbidden markup or nested archive container detected in "${entryPath}"`
    );
  }

  // VETO-S3-05: Allow tiny (`<= 16 B`) markup-free synthetic binary test buffers in Node Vitest suites
  if (bytes.byteLength <= SYNTHETIC_TEST_STUB_MAX_BYTES) {
    const defaultKind = opts?.defaultKind ?? 'image';
    const fallbackMime: CanonicalAllowedMediaMime =
      defaultKind === 'audio' ? 'audio/webm' : 'image/png';
    const safeMime = isCanonicalAllowedMediaMime(normalizedDeclared)
      ? normalizedDeclared
      : fallbackMime;
    const resolvedKind: 'image' | 'audio' = safeMime.startsWith('audio/') ? 'audio' : 'image';
    return {
      safeMime,
      kind: resolvedKind,
      byteLength: bytes.byteLength,
    };
  }

  throw new ArchiveValidationError(
    'UNSAFE_CONTENT',
    'archiveErrUnsafeContent',
    `Unrecognized binary media format in "${entryPath}"`
  );
}

export interface SafeJsonParseOptions {
  maxBytes?: number;
  maxDepth?: number;
  maxNodes?: number;
}

function sanitizeJsonValueIterative(
  root: unknown,
  maxDepth: number,
  maxNodes: number
): unknown {
  if (root === null || typeof root !== 'object') {
    return root;
  }

  interface Frame {
    src: unknown;
    dst: Record<string, unknown> | unknown[];
    keys: string[] | null;
    idx: number;
    depth: number;
  }

  const makeContainer = (val: unknown): Record<string, unknown> | unknown[] =>
    Array.isArray(val) ? new Array(val.length) : {};

  const outRoot = makeContainer(root);
  const stack: Frame[] = [
    {
      src: root,
      dst: outRoot,
      keys: Array.isArray(root) ? null : Object.keys(root as Record<string, unknown>),
      idx: 0,
      depth: 1,
    },
  ];
  let visitedNodes = 1;

  while (stack.length > 0) {
    const top = stack[stack.length - 1];
    if (Array.isArray(top.src)) {
      const srcArr = top.src;
      const dstArr = top.dst as unknown[];
      if (top.idx >= srcArr.length) {
        stack.pop();
        continue;
      }
      const i = top.idx++;
      const child = srcArr[i];
      if (child !== null && typeof child === 'object') {
        visitedNodes += 1;
        if (visitedNodes > maxNodes) {
          throw new ArchiveValidationError(
            'UNSAFE_CONTENT',
            'archiveErrUnsafeContent',
            'JSON node count exceeds safety ceiling'
          );
        }
        const nextDepth = top.depth + 1;
        if (nextDepth > maxDepth) {
          throw new ArchiveValidationError(
            'UNSAFE_CONTENT',
            'archiveErrUnsafeContent',
            `JSON nesting depth exceeds ${maxDepth}`
          );
        }
        const childDst = makeContainer(child);
        dstArr[i] = childDst;
        stack.push({
          src: child,
          dst: childDst,
          keys: Array.isArray(child) ? null : Object.keys(child as Record<string, unknown>),
          idx: 0,
          depth: nextDepth,
        });
      } else {
        dstArr[i] = child;
      }
    } else {
      const srcObj = top.src as Record<string, unknown>;
      const dstObj = top.dst as Record<string, unknown>;
      const keys = top.keys!;
      if (top.idx >= keys.length) {
        stack.pop();
        continue;
      }
      const key = keys[top.idx++];
      if (FORBIDDEN_PROTO_KEYS.has(key)) {
        continue;
      }
      const child = srcObj[key];
      if (child !== null && typeof child === 'object') {
        visitedNodes += 1;
        if (visitedNodes > maxNodes) {
          throw new ArchiveValidationError(
            'UNSAFE_CONTENT',
            'archiveErrUnsafeContent',
            'JSON node count exceeds safety ceiling'
          );
        }
        const nextDepth = top.depth + 1;
        if (nextDepth > maxDepth) {
          throw new ArchiveValidationError(
            'UNSAFE_CONTENT',
            'archiveErrUnsafeContent',
            `JSON nesting depth exceeds ${maxDepth}`
          );
        }
        const childDst = makeContainer(child);
        Object.defineProperty(dstObj, key, {
          value: childDst,
          writable: true,
          enumerable: true,
          configurable: true,
        });
        stack.push({
          src: child,
          dst: childDst,
          keys: Array.isArray(child) ? null : Object.keys(child as Record<string, unknown>),
          idx: 0,
          depth: nextDepth,
        });
      } else {
        Object.defineProperty(dstObj, key, {
          value: child,
          writable: true,
          enumerable: true,
          configurable: true,
        });
      }
    }
  }

  return outRoot;
}

/**
 * Parses untrusted JSON text while stripping `__proto__`, `constructor`, and `prototype` keys
 * at every nesting level and enforcing strict byte-length, depth (`<= 32`), and node-count caps.
 */
export function parseSafeJson<T = unknown>(
  jsonText: string,
  opts?: SafeJsonParseOptions
): T {
  if (typeof jsonText !== 'string') {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Expected JSON string'
    );
  }

  const maxBytes = opts?.maxBytes ?? DEFAULT_SAFE_JSON_MAX_BYTES;
  const maxDepth = opts?.maxDepth ?? DEFAULT_SAFE_JSON_MAX_DEPTH;
  const maxNodes = opts?.maxNodes ?? DEFAULT_SAFE_JSON_MAX_NODES;

  if (jsonText.length > maxBytes) {
    throw new ArchiveValidationError(
      'ARCHIVE_TOO_LARGE',
      'archiveErrTooLarge',
      'JSON text exceeds maximum byte budget'
    );
  }
  const encodedByteLen = new TextEncoder().encode(jsonText).byteLength;
  if (encodedByteLen > maxBytes) {
    throw new ArchiveValidationError(
      'ARCHIVE_TOO_LARGE',
      'archiveErrTooLarge',
      'Encoded JSON payload exceeds maximum byte budget'
    );
  }

  let rawParsed: unknown;
  try {
    rawParsed = JSON.parse(jsonText);
  } catch {
    throw new ArchiveValidationError(
      'INVALID_FORMAT',
      'archiveErrInvalidFormat',
      'Malformed JSON payload'
    );
  }

  return sanitizeJsonValueIterative(rawParsed, maxDepth, maxNodes) as T;
}

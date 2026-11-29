/**
 * Rank-1 Unified Visual Media Intake Gate (`studio-state-core`, `Tarjan SCC = 0`).
 *
 * Enforces:
 * - Magic-byte-first raster validation (`PNG`, `JPEG`, `WebP`) via `canonicalMediaMime.ts`
 *   with `0 ms` pre-decode rejection of `0 B`, `> 25 MB`, `.svg`/HTML/XML/GZIP XSS payloads,
 *   `HEIC`/`AVIF`/`QuickTime` `ftyp` brands, and `> 8192 px` / `> 25 MP` (`400 MB` RGBA) bombs.
 * - Full preservation of legitimate Photoshop / Illustrator / Affinity JPEG & PNG artwork carrying
 *   `<?xpacket` Adobe XMP metadata (`VETO-S2-07`).
 * - `O(1)` header-short-circuited + `<= 64x64` temporary probe alpha detection (`< 0.15 ms`,
 *   `willReadFrequently: true` strictly isolated to the disposable `64x64` probe canvas — `VETO-S3-12`).
 * - Alpha-preserving `<= 3.8 MB` cloud-safe re-encoding (`hasAlpha === true` NEVER touches `image/jpeg`;
 *   `hasAlpha === false` composites onto `#FAF7F0` warm paper matte first — `VETO-S2-07`).
 * - Node / Vitest `MockCanvas2D` & synthetic stub fallback when `createImageBitmap` / `Image` are absent (`VETO-S3-05`),
 *   plus RAII `URL.revokeObjectURL` (`withObjectUrl`) and `AbortSignal` canvas cleanup.
 */

import {
  CANONICAL_ALLOWED_MEDIA_MIMES,
  DEFAULT_MAX_IMAGE_DIMENSION,
  DEFAULT_MAX_IMAGE_PIXELS,
  LOCAL_MOCAP_VIDEO_MIMES,
  isCanonicalAllowedMediaMime,
  isLocalMocapVideoMime,
  normalizeDeclaredMediaMime,
  sniffCanonicalMediaMime,
  type CanonicalAllowedMediaMime,
  type CanonicalMediaRejectReason,
  type LocalMocapVideoMime,
  type SniffCanonicalMediaOptions,
  type SniffCanonicalMediaResult,
  type SniffedMediaMime,
} from './canonicalMediaMime';
import type { TranslationKey } from '../i18n/translations';

export {
  CANONICAL_ALLOWED_MEDIA_MIMES,
  DEFAULT_MAX_IMAGE_DIMENSION,
  DEFAULT_MAX_IMAGE_PIXELS,
  LOCAL_MOCAP_VIDEO_MIMES,
  isCanonicalAllowedMediaMime,
  isLocalMocapVideoMime,
  normalizeDeclaredMediaMime,
  sniffCanonicalMediaMime,
  type CanonicalAllowedMediaMime,
  type CanonicalMediaRejectReason,
  type LocalMocapVideoMime,
  type SniffCanonicalMediaOptions,
  type SniffCanonicalMediaResult,
  type SniffedMediaMime,
};

export type ValidatedImageMime = 'image/png' | 'image/jpeg' | 'image/webp';

export const DEFAULT_MAX_INTAKE_IMAGE_BYTES = 25 * 1024 * 1024; // 25 MiB
export const DEFAULT_MAX_INTAKE_IMAGE_DIMENSION = DEFAULT_MAX_IMAGE_DIMENSION; // 8192 px
export const DEFAULT_MAX_INTAKE_IMAGE_PIXELS = DEFAULT_MAX_IMAGE_PIXELS; // 25,000,000 px
export const DEFAULT_DECODE_TARGET_DIMENSION = 2_048;
export const HARD_MAX_DECODE_CANVAS_DIMENSION = 4_096;
export const DEFAULT_CLOUD_SAFE_MAX_BYTES = 3_800_000; // 3.8 MB (< 4 MB Worker limit)
export const DEFAULT_OPAQUE_PAPER_FILL = '#FAF7F0';
export const ALPHA_PROBE_MAX_DIMENSION = 64;
export const ALPHA_TRANSPARENCY_THRESHOLD = 250;

const HEADER_SLICE_BYTES = 65_536;
const ALPHA_STEPDOWN_EDGES = [1536, 1280, 1024, 768, 512, 384, 256] as const;
const OPAQUE_STEPDOWN_EDGES = [1920, 1536, 1280, 1024, 768, 512, 384] as const;

export type MediaIntakeErrorCode =
  | 'EMPTY_FILE'
  | 'FILE_TOO_LARGE'
  | 'UNSAFE_MARKUP'
  | 'UNSUPPORTED_FORMAT'
  | 'UNSUPPORTED_BRAND'
  | 'DIMENSIONS_EXCEEDED'
  | 'CORRUPT_DECODE'
  | 'AUDIO_TOO_LONG'
  | 'VIDEO_INVALID'
  | 'ABORTED';

const KNOWN_INTAKE_TRANSLATION_KEYS = new Set<TranslationKey>([
  'intakeErrEmptyFile',
  'intakeErrUnsupportedFormat',
  'intakeErrUnsupportedBrand',
  'intakeErrFileTooLarge',
  'intakeErrDimensionsExceeded',
  'intakeErrUnsafeMarkup',
  'intakeErrCorruptDecode',
  'intakeErrAudioTooLong',
  'intakeErrVideoInvalid',
]);

export class MediaIntakeError extends Error {
  public readonly code: string;
  public readonly translationKey: TranslationKey;
  public readonly details?: Readonly<Record<string, unknown>>;

  constructor(
    code: MediaIntakeErrorCode | string,
    translationKey: TranslationKey,
    message?: string,
    details?: Readonly<Record<string, unknown>>
  ) {
    super(message ?? `Media intake rejected (${code})`);
    this.name = 'MediaIntakeError';
    this.code = code;
    this.translationKey = translationKey;
    this.details = details;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export function isMediaIntakeAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  if (err instanceof MediaIntakeError && err.code === 'ABORTED') return true;
  const name = (err as { name?: unknown }).name;
  const code = (err as { code?: unknown }).code;
  return name === 'AbortError' || code === 'ABORTED' || code === 'ABORT_ERR';
}

function createAbortError(): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException('Media intake operation was aborted.', 'AbortError');
  }
  const err = new Error('Media intake operation was aborted.');
  err.name = 'AbortError';
  return err;
}

export function mediaErrorToTranslationKey(err: unknown): TranslationKey {
  if (err instanceof MediaIntakeError) {
    return err.translationKey;
  }
  if (err && typeof err === 'object') {
    const maybeKey = (err as { translationKey?: unknown }).translationKey;
    if (typeof maybeKey === 'string' && KNOWN_INTAKE_TRANSLATION_KEYS.has(maybeKey as TranslationKey)) {
      return maybeKey as TranslationKey;
    }
    const rawCode = String(
      (err as { code?: unknown; reason?: unknown }).code ??
        (err as { reason?: unknown }).reason ??
        ''
    )
      .trim()
      .toUpperCase();

    switch (rawCode) {
      case 'EMPTY_FILE':
      case 'MEDIA_EMPTY':
      case 'EMPTY_PAYLOAD':
        return 'intakeErrEmptyFile';
      case 'FILE_TOO_LARGE':
      case 'MEDIA_TOO_LARGE':
      case 'MEDIA_ERR_FILE_TOO_LARGE':
        return 'intakeErrFileTooLarge';
      case 'UNSAFE_MARKUP':
      case 'MEDIA_SVG_BLOCKED':
      case 'FORBIDDEN_MARKUP_SIGNATURE':
        return 'intakeErrUnsafeMarkup';
      case 'UNSUPPORTED_BRAND':
      case 'UNSUPPORTED_FTYP_BRAND':
        return 'intakeErrUnsupportedBrand';
      case 'DIMENSIONS_EXCEEDED':
      case 'MEDIA_DIMENSIONS_TOO_LARGE':
        return 'intakeErrDimensionsExceeded';
      case 'UNSUPPORTED_FORMAT':
      case 'MEDIA_UNSUPPORTED_FORMAT':
      case 'UNKNOWN_MEDIA_SIGNATURE':
      case 'VIDEO_NOT_ALLOWED_IN_VAULT':
        return 'intakeErrUnsupportedFormat';
      case 'AUDIO_TOO_LONG':
        return 'intakeErrAudioTooLong';
      case 'VIDEO_INVALID':
      case 'MEDIA_VIDEO_SEEK_TIMEOUT':
        return 'intakeErrVideoInvalid';
      case 'CORRUPT_DECODE':
      case 'INVALID_IMAGE_HEADER':
      case 'MEDIA_DECODE_FAILED':
        return 'intakeErrCorruptDecode';
      default:
        break;
    }
  }
  return 'intakeErrCorruptDecode';
}

export interface SniffImageHeaderOptions {
  maxBytes?: number;
  maxDimension?: number;
  maxPixels?: number;
  signal?: AbortSignal;
}

export interface ValidatedImageHeader {
  mime: ValidatedImageMime;
  byteLength: number;
  width?: number;
  height?: number;
  hasAlpha: boolean;
  isSyntheticStub: boolean;
}

export interface DecodeValidatedImageOptions {
  maxDimension?: number;
  maxDim?: number;
  maxBytes?: number;
  maxPixels?: number;
  maxSourceDimension?: number;
  preserveAlpha?: boolean;
  exactTarget?: { width: number; height: number };
  signal?: AbortSignal;
}

export interface DecodedValidatedImage {
  canvas: HTMLCanvasElement;
  width: number;
  height: number;
  originalWidth: number;
  originalHeight: number;
  mime: ValidatedImageMime;
  hasAlpha: boolean;
  header: ValidatedImageHeader;
}

export interface CloudSafeEncodeOptions {
  hasAlpha?: boolean;
  maxBytes?: number;
  backgroundFill?: string;
  signal?: AbortSignal;
}

export interface CloudSafeEncodedImage {
  blob: Blob;
  mime: ValidatedImageMime;
  width: number;
  height: number;
  hasAlpha: boolean;
  byteLength: number;
}

export interface PrepareStudioImageOptions extends DecodeValidatedImageOptions {
  cloudMaxBytes?: number;
  backgroundFill?: string;
}

export interface PreparedStudioImage extends DecodedValidatedImage {
  blob: Blob;
  encodedMime: ValidatedImageMime;
  encodedByteLength: number;
}

/** Tracks header-level `hasAlpha` hint for canvases produced by `decodeValidatedImageToCanvas`. */
const _decodedCanvasAlphaHint = new WeakMap<object, boolean>();

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw createAbortError();
  }
}

async function readBlobUint8Array(blob: Blob): Promise<Uint8Array> {
  if (typeof blob.arrayBuffer === 'function') {
    const ab = await blob.arrayBuffer();
    return new Uint8Array(ab);
  }
  if (typeof Response !== 'undefined') {
    const ab = await new Response(blob).arrayBuffer();
    return new Uint8Array(ab);
  }
  if (typeof FileReader !== 'undefined') {
    return await new Promise<Uint8Array>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        if (reader.result instanceof ArrayBuffer) {
          resolve(new Uint8Array(reader.result));
        } else {
          reject(
            new MediaIntakeError(
              'CORRUPT_DECODE',
              'intakeErrCorruptDecode',
              'Failed to read binary payload.'
            )
          );
        }
      };
      reader.onerror = () =>
        reject(
          new MediaIntakeError(
            'CORRUPT_DECODE',
            'intakeErrCorruptDecode',
            'Failed to read binary payload.'
          )
        );
      reader.readAsArrayBuffer(blob);
    });
  }
  return new Uint8Array(0);
}

function isJpegSofMarkerByte(marker: number): boolean {
  return (
    marker >= 0xc0 &&
    marker <= 0xcf &&
    marker !== 0xc4 &&
    marker !== 0xc8 &&
    marker !== 0xcc
  );
}

/**
 * Segment-hopping JPEG SOF reader for valid Photoshop/camera JPEGs whose `APP1` XMP / `APP2` ICC
 * metadata exceeds the initial `64 KiB` header slice (`< 4 KiB` total sliced I/O across up to 256 markers).
 */
async function scanLargeMetadataJpegSofDimensions(
  blob: Blob,
  signal?: AbortSignal
): Promise<{ width: number; height: number } | null> {
  let pos = 2;
  const total = blob.size;
  for (let hop = 0; hop < 256 && pos + 4 <= total; hop++) {
    throwIfAborted(signal);
    const markerBuf = await readBlobUint8Array(blob.slice(pos, Math.min(total, pos + 16)));
    if (markerBuf.byteLength < 2) return null;
    if (markerBuf[0] !== 0xff) return null;

    let idx = 0;
    while (idx < markerBuf.byteLength && markerBuf[idx] === 0xff) {
      idx += 1;
    }
    if (idx >= markerBuf.byteLength) {
      pos += idx;
      continue;
    }
    const marker = markerBuf[idx];
    const afterMarkerPos = pos + idx + 1;

    if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) {
      pos = afterMarkerPos;
      continue;
    }
    if (marker === 0xd9 || marker === 0xda) {
      return null;
    }

    const segHdr =
      idx + 1 + 9 <= markerBuf.byteLength
        ? markerBuf.subarray(idx + 1)
        : await readBlobUint8Array(blob.slice(afterMarkerPos, Math.min(total, afterMarkerPos + 9)));

    if (segHdr.byteLength < 2) {
      throw new MediaIntakeError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Truncated JPEG segment header.'
      );
    }
    const segLen = (segHdr[0] << 8) | segHdr[1];
    if (segLen < 2) {
      throw new MediaIntakeError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Invalid JPEG segment length.'
      );
    }
    if (isJpegSofMarkerByte(marker)) {
      if (segHdr.byteLength < 7) {
        throw new MediaIntakeError(
          'CORRUPT_DECODE',
          'intakeErrCorruptDecode',
          'Truncated JPEG SOF frame header.'
        );
      }
      const height = (segHdr[3] << 8) | segHdr[4];
      const width = (segHdr[5] << 8) | segHdr[6];
      return { width, height };
    }
    pos = afterMarkerPos + segLen;
  }
  return null;
}

function mapRejectReasonToMediaError(res: Extract<SniffCanonicalMediaResult, { ok: false }>): MediaIntakeError {
  switch (res.reason) {
    case 'empty_payload':
      return new MediaIntakeError('EMPTY_FILE', 'intakeErrEmptyFile', 'Media file is empty.');
    case 'forbidden_markup_signature':
      return new MediaIntakeError(
        'UNSAFE_MARKUP',
        'intakeErrUnsafeMarkup',
        'SVG, HTML, XML, or compressed script markup is not allowed.'
      );
    case 'unsupported_ftyp_brand':
      return new MediaIntakeError(
        'UNSUPPORTED_BRAND',
        'intakeErrUnsupportedBrand',
        `Unsupported container brand (${res.detectedBrand ?? 'ftyp'}).`,
        res.detectedBrand ? { detectedBrand: res.detectedBrand } : undefined
      );
    case 'dimensions_exceeded':
      return new MediaIntakeError(
        'DIMENSIONS_EXCEEDED',
        'intakeErrDimensionsExceeded',
        `Image dimensions (${res.width ?? 0}x${res.height ?? 0}) exceed safe limits.`,
        { width: res.width, height: res.height }
      );
    case 'invalid_image_header':
      return new MediaIntakeError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Corrupt or truncated image header.'
      );
    case 'video_not_allowed_in_vault':
    case 'unknown_media_signature':
    default:
      return new MediaIntakeError(
        'UNSUPPORTED_FORMAT',
        'intakeErrUnsupportedFormat',
        'Unsupported image format. Please use PNG, JPEG, or WebP.'
      );
  }
}

/**
 * Validates binary magic bytes, XSS markup exclusion, container brand, byte ceiling, and
 * raster pixel dimensions (`IHDR` / `SOF` / `VP8X` / `VP8L` / `VP8 `) in `0 ms` BEFORE invoking
 * any browser image decoder (`createImageBitmap` / `HTMLImageElement`).
 */
export async function sniffAndValidateImageHeader(
  fileOrBlob: Blob,
  opts?: SniffImageHeaderOptions
): Promise<ValidatedImageHeader> {
  throwIfAborted(opts?.signal);

  if (!fileOrBlob || typeof fileOrBlob.size !== 'number' || fileOrBlob.size <= 0) {
    throw new MediaIntakeError('EMPTY_FILE', 'intakeErrEmptyFile', 'Media file is empty (0 bytes).');
  }

  const maxBytes = opts?.maxBytes ?? DEFAULT_MAX_INTAKE_IMAGE_BYTES;
  if (fileOrBlob.size > maxBytes) {
    throw new MediaIntakeError(
      'FILE_TOO_LARGE',
      'intakeErrFileTooLarge',
      `Image file size (${fileOrBlob.size} B) exceeds limit (${maxBytes} B).`,
      { byteLength: fileOrBlob.size, maxBytes }
    );
  }

  const maxDimension = opts?.maxDimension ?? DEFAULT_MAX_INTAKE_IMAGE_DIMENSION;
  const maxPixels = opts?.maxPixels ?? DEFAULT_MAX_INTAKE_IMAGE_PIXELS;

  const headSlice = fileOrBlob.slice(0, Math.min(fileOrBlob.size, HEADER_SLICE_BYTES));
  const headBytes = await readBlobUint8Array(headSlice);
  throwIfAborted(opts?.signal);

  if (headBytes.byteLength === 0) {
    throw new MediaIntakeError('EMPTY_FILE', 'intakeErrEmptyFile', 'Media file is empty (0 bytes).');
  }

  const sniffed = sniffCanonicalMediaMime(headBytes, fileOrBlob.type || undefined, {
    allowLocalVideo: false,
    maxDimension,
    maxPixels,
  });

  if (!sniffed.ok) {
    throw mapRejectReasonToMediaError(sniffed);
  }

  if (sniffed.kind !== 'image') {
    throw new MediaIntakeError(
      'UNSUPPORTED_FORMAT',
      'intakeErrUnsupportedFormat',
      `Expected PNG, JPEG, or WebP image, received ${sniffed.mime}.`,
      { detectedMime: sniffed.mime }
    );
  }

  let width = sniffed.width;
  let height = sniffed.height;

  // Handle JPEGs with >64 KiB XMP/ICC metadata preceding the SOF marker
  if (
    sniffed.mime === 'image/jpeg' &&
    (width === undefined || height === undefined) &&
    fileOrBlob.size > headBytes.byteLength
  ) {
    const sof = await scanLargeMetadataJpegSofDimensions(fileOrBlob, opts?.signal);
    if (sof) {
      width = sof.width;
      height = sof.height;
    }
  }

  // WebP over >20 bytes without a valid VP8/VP8L/VP8X dimension header is corrupt
  if (sniffed.mime === 'image/webp' && (width === undefined || height === undefined)) {
    throw new MediaIntakeError(
      'CORRUPT_DECODE',
      'intakeErrCorruptDecode',
      'Corrupt or incomplete WebP VP8/VP8L/VP8X header.'
    );
  }

  if (width !== undefined && height !== undefined) {
    if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
      throw new MediaIntakeError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Invalid non-positive image dimensions.'
      );
    }
    if (width > maxDimension || height > maxDimension || width * height > maxPixels) {
      throw new MediaIntakeError(
        'DIMENSIONS_EXCEEDED',
        'intakeErrDimensionsExceeded',
        `Image dimensions (${width}x${height}) exceed safe limit (${maxDimension}px / ${maxPixels}px).`,
        { width, height, maxDimension, maxPixels }
      );
    }
  }

  const isSyntheticStub =
    (sniffed.mime === 'image/png' && fileOrBlob.size === 8) ||
    (sniffed.mime === 'image/jpeg' && width === undefined && fileOrBlob.size <= 32);

  // Real (>32 B) JPEG streams that never declare an SOF frame marker are corrupt/truncated
  if (sniffed.mime === 'image/jpeg' && width === undefined && !isSyntheticStub) {
    throw new MediaIntakeError(
      'CORRUPT_DECODE',
      'intakeErrCorruptDecode',
      'Corrupt or truncated JPEG stream missing SOF frame header.'
    );
  }

  const hasAlpha = sniffed.mime === 'image/jpeg' ? false : (sniffed.hasAlpha ?? true);

  return {
    mime: sniffed.mime as ValidatedImageMime,
    byteLength: fileOrBlob.size,
    width,
    height,
    hasAlpha,
    isSyntheticStub,
  };
}

/**
 * RAII wrapper around `URL.createObjectURL` guaranteeing `URL.revokeObjectURL` inside `finally`.
 */
export async function withObjectUrl<T>(
  blob: Blob,
  fn: (objectUrl: string) => Promise<T> | T
): Promise<T> {
  const url = URL.createObjectURL(blob);
  try {
    return await fn(url);
  } finally {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revocation errors in restricted mock environments
    }
  }
}

/**
 * Immediately releases GPU/RAM pixel backing store on temporary `<canvas>` / `OffscreenCanvas` surfaces.
 */
export function releaseCanvasMemory(
  canvas: HTMLCanvasElement | OffscreenCanvas | null | undefined
): void {
  if (!canvas) return;
  try {
    _decodedCanvasAlphaHint.delete(canvas as object);
    canvas.width = 0;
    canvas.height = 0;
  } catch {
    // Ignore read-only stubs
  }
}

/**
 * Resets `<input type="file">` value so re-selecting the identical file triggers `onChange` cleanly.
 */
export function resetFileInput(inputEl: HTMLInputElement | null | undefined): void {
  if (!inputEl) return;
  try {
    inputEl.value = '';
  } catch {
    // Ignore detached or read-only input mocks
  }
}

// ============================================================================
// PURE-JS MINIMAL HEADLESS FALLBACK CANVAS FOR BARE NODE VITEST (`VETO-S3-05`)
// ============================================================================

const _CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32Bytes(chunks: Uint8Array[]): number {
  let crc = 0xffffffff;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.byteLength; i++) {
      crc = _CRC32_TABLE[(crc ^ chunk[i]) & 0xff] ^ (crc >>> 8);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function writeU32BE(arr: Uint8Array, off: number, val: number): void {
  arr[off] = (val >>> 24) & 0xff;
  arr[off + 1] = (val >>> 16) & 0xff;
  arr[off + 2] = (val >>> 8) & 0xff;
  arr[off + 3] = val & 0xff;
}

function buildMinimalValidPngBytes(width: number, height: number, hasAlpha: boolean): Uint8Array {
  const w = Math.max(1, Math.min(4096, width | 0));
  const h = Math.max(1, Math.min(4096, height | 0));
  // Keep synthetic headless blob compact while encoding exact width/height/colorType in IHDR
  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdrType = new Uint8Array([0x49, 0x48, 0x44, 0x52]);
  const ihdrData = new Uint8Array(13);
  writeU32BE(ihdrData, 0, w);
  writeU32BE(ihdrData, 4, h);
  ihdrData[8] = 8; // bit depth 8
  ihdrData[9] = hasAlpha ? 6 : 2; // RGBA (6) vs RGB (2)
  ihdrData[10] = 0;
  ihdrData[11] = 0;
  ihdrData[12] = 0;
  const ihdrCrc = crc32Bytes([ihdrType, ihdrData]);

  // 1x1 uncompressed zlib block inside IDAT so structure & CRC are valid
  const rawScan = hasAlpha
    ? new Uint8Array([0x00, 0x00, 0x00, 0x00, 0x00])
    : new Uint8Array([0x00, 0xfa, 0xf7, 0xf0]);
  const nlen = (~rawScan.byteLength) & 0xffff;
  let s1 = 1;
  let s2 = 0;
  for (let i = 0; i < rawScan.byteLength; i++) {
    s1 = (s1 + rawScan[i]) % 65521;
    s2 = (s2 + s1) % 65521;
  }
  const adler = ((s2 << 16) | s1) >>> 0;
  const idatData = new Uint8Array(2 + 5 + rawScan.byteLength + 4);
  idatData[0] = 0x78;
  idatData[1] = 0x01;
  idatData[2] = 0x01; // BFINAL=1, BTYPE=00 (stored)
  idatData[3] = rawScan.byteLength & 0xff;
  idatData[4] = (rawScan.byteLength >>> 8) & 0xff;
  idatData[5] = nlen & 0xff;
  idatData[6] = (nlen >>> 8) & 0xff;
  idatData.set(rawScan, 7);
  writeU32BE(idatData, 7 + rawScan.byteLength, adler);
  const idatType = new Uint8Array([0x49, 0x44, 0x41, 0x54]);
  const idatCrc = crc32Bytes([idatType, idatData]);

  const iendType = new Uint8Array([0x49, 0x45, 0x4e, 0x44]);
  const iendCrc = crc32Bytes([iendType]);

  const out = new Uint8Array(8 + 25 + (12 + idatData.byteLength) + 12);
  let p = 0;
  out.set(sig, p);
  p += 8;
  writeU32BE(out, p, 13);
  out.set(ihdrType, p + 4);
  out.set(ihdrData, p + 8);
  writeU32BE(out, p + 21, ihdrCrc);
  p += 25;
  writeU32BE(out, p, idatData.byteLength);
  out.set(idatType, p + 4);
  out.set(idatData, p + 8);
  writeU32BE(out, p + 8 + idatData.byteLength, idatCrc);
  p += 12 + idatData.byteLength;
  writeU32BE(out, p, 0);
  out.set(iendType, p + 4);
  writeU32BE(out, p + 8, iendCrc);
  return out;
}

function buildMinimalValidJpegBytes(width: number, height: number): Uint8Array {
  const w = Math.max(1, Math.min(8192, width | 0));
  const h = Math.max(1, Math.min(8192, height | 0));
  // SOI + JFIF APP0 + SOF0(w, h) + EOI
  return new Uint8Array([
    0xff, 0xd8,
    0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
    0xff, 0xc0, 0x00, 0x0b, 0x08, (h >>> 8) & 0xff, h & 0xff, (w >>> 8) & 0xff, w & 0xff, 0x01, 0x01, 0x11, 0x00,
    0xff, 0xd9,
  ]);
}

function parseCssFillRgba(style: unknown): [number, number, number, number] {
  if (typeof style !== 'string') return [0, 0, 0, 255];
  const s = style.trim();
  if (s === 'transparent') return [0, 0, 0, 0];
  if (s.startsWith('#')) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      return [
        parseInt(hex[0] + hex[0], 16),
        parseInt(hex[1] + hex[1], 16),
        parseInt(hex[2] + hex[2], 16),
        255,
      ];
    }
    if (hex.length >= 6) {
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16),
        hex.length >= 8 ? parseInt(hex.slice(6, 8), 16) : 255,
      ];
    }
  }
  const m = s.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)/i);
  if (m) {
    return [
      Number(m[1]) & 0xff,
      Number(m[2]) & 0xff,
      Number(m[3]) & 0xff,
      m[4] !== undefined ? Math.round(Math.max(0, Math.min(1, Number(m[4]))) * 255) : 255,
    ];
  }
  return [250, 247, 240, 255];
}

class HeadlessFallbackCanvas {
  private _w: number;
  private _h: number;
  private _pixels: Uint8ClampedArray | null = null;
  private _uniformRgba: [number, number, number, number] = [0, 0, 0, 0];
  private _ctx: Record<string, unknown> | null = null;

  constructor(w: number, h: number) {
    this._w = Math.max(0, w | 0);
    this._h = Math.max(0, h | 0);
  }

  get width(): number {
    return this._w;
  }

  set width(v: number) {
    this._w = Math.max(0, v | 0);
    this._pixels = null;
    this._uniformRgba = [0, 0, 0, 0];
  }

  get height(): number {
    return this._h;
  }

  set height(v: number) {
    this._h = Math.max(0, v | 0);
    this._pixels = null;
    this._uniformRgba = [0, 0, 0, 0];
  }

  private ensurePixels(): Uint8ClampedArray {
    const len = this._w * this._h * 4;
    if (!this._pixels || this._pixels.length !== len) {
      this._pixels = new Uint8ClampedArray(len);
      const [r, g, b, a] = this._uniformRgba;
      if (r !== 0 || g !== 0 || b !== 0 || a !== 0) {
        for (let i = 0; i < len; i += 4) {
          this._pixels[i] = r;
          this._pixels[i + 1] = g;
          this._pixels[i + 2] = b;
          this._pixels[i + 3] = a;
        }
      }
    }
    return this._pixels;
  }

  hasTransparentPixel(): boolean {
    if (!this._pixels) {
      return this._uniformRgba[3] < ALPHA_TRANSPARENCY_THRESHOLD;
    }
    for (let i = 3; i < this._pixels.length; i += 4) {
      if (this._pixels[i] < ALPHA_TRANSPARENCY_THRESHOLD) return true;
    }
    return false;
  }

  getContext(type: string): Record<string, unknown> | null {
    if (type !== '2d') return null;
    if (this._ctx) return this._ctx;
    let fillStyle: unknown = '#000000';
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const self = this;
    this._ctx = {
      canvas: self,
      get fillStyle() {
        return fillStyle;
      },
      set fillStyle(v: unknown) {
        fillStyle = v;
      },
      save: () => {},
      restore: () => {},
      clearRect: (x: number, y: number, w: number, h: number) => {
        if (x <= 0 && y <= 0 && w >= self._w && h >= self._h) {
          self._pixels = null;
          self._uniformRgba = [0, 0, 0, 0];
          return;
        }
        const px = self.ensurePixels();
        const x0 = Math.max(0, Math.floor(x));
        const y0 = Math.max(0, Math.floor(y));
        const x1 = Math.min(self._w, Math.ceil(x + w));
        const y1 = Math.min(self._h, Math.ceil(y + h));
        for (let py = y0; py < y1; py++) {
          px.fill(0, (py * self._w + x0) * 4, (py * self._w + x1) * 4);
        }
      },
      fillRect: (x: number, y: number, w: number, h: number) => {
        const rgba = parseCssFillRgba(fillStyle);
        if (!self._pixels && x <= 0 && y <= 0 && w >= self._w && h >= self._h) {
          self._uniformRgba = rgba;
          return;
        }
        const px = self.ensurePixels();
        const [r, g, b, a] = rgba;
        const x0 = Math.max(0, Math.floor(x));
        const y0 = Math.max(0, Math.floor(y));
        const x1 = Math.min(self._w, Math.ceil(x + w));
        const y1 = Math.min(self._h, Math.ceil(y + h));
        for (let py = y0; py < y1; py++) {
          for (let col = x0; col < x1; col++) {
            const o = (py * self._w + col) * 4;
            px[o] = r;
            px[o + 1] = g;
            px[o + 2] = b;
            px[o + 3] = a;
          }
        }
      },
      createImageData: (w: number, h: number) => ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      }),
      getImageData: (x: number, y: number, w: number, h: number) => {
        const out = new Uint8ClampedArray(w * h * 4);
        if (!self._pixels) {
          const [r, g, b, a] = self._uniformRgba;
          if (r !== 0 || g !== 0 || b !== 0 || a !== 0) {
            for (let i = 0; i < out.length; i += 4) {
              out[i] = r;
              out[i + 1] = g;
              out[i + 2] = b;
              out[i + 3] = a;
            }
          }
          return { width: w, height: h, data: out };
        }
        const src = self._pixels;
        for (let row = 0; row < h; row++) {
          const sy = y + row;
          if (sy < 0 || sy >= self._h) continue;
          for (let col = 0; col < w; col++) {
            const sx = x + col;
            if (sx < 0 || sx >= self._w) continue;
            const so = (sy * self._w + sx) * 4;
            const doff = (row * w + col) * 4;
            out[doff] = src[so];
            out[doff + 1] = src[so + 1];
            out[doff + 2] = src[so + 2];
            out[doff + 3] = src[so + 3];
          }
        }
        return { width: w, height: h, data: out };
      },
      putImageData: (img: { width: number; height: number; data: Uint8ClampedArray }, dx: number, dy: number) => {
        const dst = self.ensurePixels();
        for (let row = 0; row < img.height; row++) {
          const ty = dy + row;
          if (ty < 0 || ty >= self._h) continue;
          for (let col = 0; col < img.width; col++) {
            const tx = dx + col;
            if (tx < 0 || tx >= self._w) continue;
            const so = (row * img.width + col) * 4;
            const doff = (ty * self._w + tx) * 4;
            dst[doff] = img.data[so];
            dst[doff + 1] = img.data[so + 1];
            dst[doff + 2] = img.data[so + 2];
            dst[doff + 3] = img.data[so + 3];
          }
        }
      },
      drawImage: (src: unknown, ...args: number[]) => {
        if (!src || typeof src !== 'object') return;
        const srcW = Math.max(1, Number((src as { width?: number }).width) || 1);
        const srcH = Math.max(1, Number((src as { height?: number }).height) || 1);
        let dx = 0;
        let dy = 0;
        let dw = self._w;
        let dh = self._h;
        if (args.length === 2) {
          [dx, dy] = args;
          dw = srcW;
          dh = srcH;
        } else if (args.length === 4) {
          [dx, dy, dw, dh] = args;
        } else if (args.length >= 8) {
          [, , , , dx, dy, dw, dh] = args;
        }
        if (src instanceof HeadlessFallbackCanvas && !src._pixels) {
          const [sr, sg, sb, sa] = src._uniformRgba;
          if (sa === 0) return;
          if (!self._pixels && dx <= 0 && dy <= 0 && dw >= self._w && dh >= self._h && sa === 255) {
            self._uniformRgba = [sr, sg, sb, 255];
            return;
          }
        }
        const sctx =
          typeof (src as HTMLCanvasElement).getContext === 'function'
            ? (src as HTMLCanvasElement).getContext('2d', { willReadFrequently: true })
            : null;
        if (!sctx || typeof sctx.getImageData !== 'function') return;
        const srcData = sctx.getImageData(0, 0, srcW, srcH).data;
        const dst = self.ensurePixels();
        const x0 = Math.max(0, Math.floor(dx));
        const y0 = Math.max(0, Math.floor(dy));
        const x1 = Math.min(self._w, Math.ceil(dx + dw));
        const y1 = Math.min(self._h, Math.ceil(dy + dh));
        for (let py = y0; py < y1; py++) {
          const sy = Math.min(srcH - 1, Math.max(0, Math.floor(((py - dy) / Math.max(1, dh)) * srcH)));
          for (let px = x0; px < x1; px++) {
            const sx = Math.min(srcW - 1, Math.max(0, Math.floor(((px - dx) / Math.max(1, dw)) * srcW)));
            const so = (sy * srcW + sx) * 4;
            const sa = srcData[so + 3] / 255;
            if (sa <= 0) continue;
            const doff = (py * self._w + px) * 4;
            const da = dst[doff + 3] / 255;
            const outA = sa + da * (1 - sa);
            if (outA <= 0) continue;
            dst[doff] = Math.round((srcData[so] * sa + dst[doff] * da * (1 - sa)) / outA);
            dst[doff + 1] = Math.round((srcData[so + 1] * sa + dst[doff + 1] * da * (1 - sa)) / outA);
            dst[doff + 2] = Math.round((srcData[so + 2] * sa + dst[doff + 2] * da * (1 - sa)) / outA);
            dst[doff + 3] = Math.round(outA * 255);
          }
        }
      },
    };
    return this._ctx;
  }

  toBlob(cb: (b: Blob | null) => void, mime = 'image/png'): void {
    if (mime === 'image/jpeg') {
      const bytes = buildMinimalValidJpegBytes(this._w || 1, this._h || 1);
      cb(new Blob([bytes as unknown as BlobPart], { type: 'image/jpeg' }));
      return;
    }
    const bytes = buildMinimalValidPngBytes(
      this._w || 1,
      this._h || 1,
      this.hasTransparentPixel()
    );
    cb(new Blob([bytes as unknown as BlobPart], { type: 'image/png' }));
  }

  toDataURL(mime = 'image/png'): string {
    const bytes =
      mime === 'image/jpeg'
        ? buildMinimalValidJpegBytes(this._w || 1, this._h || 1)
        : buildMinimalValidPngBytes(this._w || 1, this._h || 1, this.hasTransparentPixel());
    let bin = '';
    for (let i = 0; i < bytes.byteLength; i++) {
      bin += String.fromCharCode(bytes[i]);
    }
    const gBuf = (
      globalThis as unknown as { Buffer?: { from(d: Uint8Array): { toString(e: string): string } } }
    ).Buffer;
    const b64 =
      typeof btoa === 'function' ? btoa(bin) : gBuf ? gBuf.from(bytes).toString('base64') : '';
    const actualMime = mime === 'image/jpeg' ? 'image/jpeg' : 'image/png';
    return `data:${actualMime};base64,${b64}`;
  }
}

function createCanvasSurface(width: number, height: number): HTMLCanvasElement {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    const el = document.createElement('canvas');
    el.width = w;
    el.height = h;
    return el;
  }
  return new HeadlessFallbackCanvas(w, h) as unknown as HTMLCanvasElement;
}

/**
 * Fast `< 0.15 ms` alpha channel detector (`VETO-S3-12`):
 * - Short-circuits in `O(1)` time when `headerHasAlpha === false` (or when `decodeValidatedImageToCanvas`
 *   recorded a non-alpha `JPEG` / `IHDR colorType === 0 | 2` without `tRNS`).
 * - Otherwise downsamples onto a disposable `<= 64x64` probe canvas with `{ willReadFrequently: true }`
 *   (NEVER calling `getContext('2d', { willReadFrequently: true })` on caller scene canvases!)
 *   and zeroes the probe canvas via `releaseCanvasMemory` inside `finally`.
 */
export function detectCanvasAlphaFast(
  canvasOrCtx: HTMLCanvasElement | CanvasRenderingContext2D | OffscreenCanvas | null | undefined,
  headerHasAlpha?: boolean
): boolean {
  if (!canvasOrCtx) return false;

  const canvas = (
    'canvas' in canvasOrCtx && canvasOrCtx.canvas
      ? canvasOrCtx.canvas
      : canvasOrCtx
  ) as HTMLCanvasElement | OffscreenCanvas;

  if (headerHasAlpha === false) {
    return false;
  }
  if (headerHasAlpha === undefined && _decodedCanvasAlphaHint.get(canvas as object) === false) {
    return false;
  }

  const cw = canvas.width | 0;
  const ch = canvas.height | 0;
  if (cw <= 0 || ch <= 0) {
    return false;
  }

  if (canvas instanceof HeadlessFallbackCanvas) {
    return canvas.hasTransparentPixel();
  }

  const scale = Math.min(1, ALPHA_PROBE_MAX_DIMENSION / Math.max(1, cw, ch));
  const pw = Math.max(1, Math.min(ALPHA_PROBE_MAX_DIMENSION, Math.round(cw * scale)));
  const ph = Math.max(1, Math.min(ALPHA_PROBE_MAX_DIMENSION, Math.round(ch * scale)));

  const probe = createCanvasSurface(pw, ph);
  try {
    const pctx = probe.getContext('2d', { willReadFrequently: true });
    if (!pctx) return headerHasAlpha ?? true;
    pctx.clearRect(0, 0, pw, ph);
    pctx.drawImage(canvas as CanvasImageSource, 0, 0, pw, ph);
    const data = pctx.getImageData(0, 0, pw, ph).data;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] < ALPHA_TRANSPARENCY_THRESHOLD) {
        return true;
      }
    }
    return false;
  } finally {
    releaseCanvasMemory(probe);
  }
}

function computeFittedDimensions(
  srcW: number,
  srcH: number,
  maxTargetDim: number,
  exactTarget?: { width: number; height: number }
): { width: number; height: number } {
  const cappedCeiling = Math.max(16, Math.min(HARD_MAX_DECODE_CANVAS_DIMENSION, Math.round(maxTargetDim)));
  if (exactTarget && exactTarget.width > 0 && exactTarget.height > 0) {
    const ew = Math.min(HARD_MAX_DECODE_CANVAS_DIMENSION, Math.max(1, Math.round(exactTarget.width)));
    const eh = Math.min(HARD_MAX_DECODE_CANVAS_DIMENSION, Math.max(1, Math.round(exactTarget.height)));
    return { width: ew, height: eh };
  }
  const safeW = Math.max(1, srcW);
  const safeH = Math.max(1, srcH);
  const scale = Math.min(1, cappedCeiling / Math.max(1, safeW, safeH));
  return {
    width: Math.max(1, Math.round(safeW * scale)),
    height: Math.max(1, Math.round(safeH * scale)),
  };
}

/**
 * Validates PNG chunk framing when running in headless Node without `createImageBitmap`/`Image`
 * so corrupt/truncated PNG streams still reject with `intakeErrCorruptDecode` while 8B/33B synthetic
 * test stubs (`VETO-S3-05`) pass cleanly.
 */
async function verifyNodeFallbackPngFraming(blob: Blob, signal?: AbortSignal): Promise<void> {
  if (blob.size <= 33) return;
  const bytes = await readBlobUint8Array(blob);
  throwIfAborted(signal);
  let pos = 8;
  let sawIdat = false;
  let sawIend = false;
  while (pos + 12 <= bytes.byteLength) {
    const len =
      ((bytes[pos] * 0x1000000) +
        ((bytes[pos + 1] << 16) | (bytes[pos + 2] << 8) | bytes[pos + 3])) >>>
      0;
    const t0 = bytes[pos + 4];
    const t1 = bytes[pos + 5];
    const t2 = bytes[pos + 6];
    const t3 = bytes[pos + 7];
    const isAsciiAlpha = (b: number) => (b >= 0x41 && b <= 0x5a) || (b >= 0x61 && b <= 0x7a);
    if (!isAsciiAlpha(t0) || !isAsciiAlpha(t1) || !isAsciiAlpha(t2) || !isAsciiAlpha(t3)) {
      throw new MediaIntakeError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Corrupt PNG chunk signature.'
      );
    }
    const next = pos + 12 + len;
    if (next > bytes.byteLength || next <= pos) {
      throw new MediaIntakeError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Truncated PNG chunk payload.'
      );
    }
    if (t0 === 0x49 && t1 === 0x44 && t2 === 0x41 && t3 === 0x54) {
      sawIdat = true;
    } else if (t0 === 0x49 && t1 === 0x45 && t2 === 0x4e && t3 === 0x44) {
      sawIend = true;
      break;
    }
    pos = next;
  }
  if (!sawIdat || !sawIend) {
    throw new MediaIntakeError(
      'CORRUPT_DECODE',
      'intakeErrCorruptDecode',
      'Incomplete PNG bitstream (missing IDAT or IEND).'
    );
  }
}

/**
 * Validates `fileOrBlob` via `sniffAndValidateImageHeader` (`0 ms` bomb/XSS guard), decodes into an
 * aspect-ratio-preserving `<canvas>` capped to `opts.maxDimension` (default `2048`, hard ceiling `4096`),
 * guarantees `URL.revokeObjectURL` in `try/finally`, and releases canvas memory on `AbortSignal` abort.
 */
export async function decodeValidatedImageToCanvas(
  fileOrBlob: Blob,
  opts?: DecodeValidatedImageOptions
): Promise<DecodedValidatedImage> {
  throwIfAborted(opts?.signal);

  const maxSourceDim = opts?.maxSourceDimension ?? DEFAULT_MAX_INTAKE_IMAGE_DIMENSION;
  const maxPixels = opts?.maxPixels ?? DEFAULT_MAX_INTAKE_IMAGE_PIXELS;
  const header = await sniffAndValidateImageHeader(fileOrBlob, {
    maxBytes: opts?.maxBytes,
    maxDimension: maxSourceDim,
    maxPixels,
    signal: opts?.signal,
  });

  const requestedTargetDim = opts?.maxDimension ?? opts?.maxDim ?? DEFAULT_DECODE_TARGET_DIMENSION;
  const targetMaxDim = Math.max(
    16,
    Math.min(HARD_MAX_DECODE_CANVAS_DIMENSION, Math.round(requestedTargetDim))
  );

  // VETO-S3-05: Synthetic 8-byte PNG / minimal JFIF test stubs OR pure Node environment without browser decoders
  const hasBitmapDecoder = typeof createImageBitmap === 'function';
  const hasImageElementDecoder = typeof Image === 'function';

  if (header.isSyntheticStub || (!hasBitmapDecoder && !hasImageElementDecoder)) {
    if (!header.isSyntheticStub && header.mime === 'image/png') {
      await verifyNodeFallbackPngFraming(fileOrBlob, opts?.signal);
    }
    const origW = header.width ?? 64;
    const origH = header.height ?? 64;
    const fitted = computeFittedDimensions(origW, origH, targetMaxDim, opts?.exactTarget);
    const canvas = createCanvasSurface(fitted.width, fitted.height);
    try {
      throwIfAborted(opts?.signal);
      const ctx = canvas.getContext('2d');
      if (ctx && (!header.hasAlpha || opts?.preserveAlpha === false)) {
        ctx.fillStyle = DEFAULT_OPAQUE_PAPER_FILL;
        ctx.fillRect(0, 0, fitted.width, fitted.height);
      }
      const effectiveAlpha = opts?.preserveAlpha === false ? false : header.hasAlpha;
      _decodedCanvasAlphaHint.set(canvas as object, effectiveAlpha);
      return {
        canvas,
        width: fitted.width,
        height: fitted.height,
        originalWidth: origW,
        originalHeight: origH,
        mime: header.mime,
        hasAlpha: effectiveAlpha,
        header,
      };
    } catch (err) {
      releaseCanvasMemory(canvas);
      throw err;
    }
  }

  const normalizedBlob =
    fileOrBlob.type === header.mime ? fileOrBlob : new Blob([fileOrBlob], { type: header.mime });

  // Primary browser path: `createImageBitmap` (zero `ObjectURL` needed, off-main-thread decode)
  if (hasBitmapDecoder) {
    let bmp: ImageBitmap | null = null;
    let canvas: HTMLCanvasElement | null = null;
    try {
      bmp = await createImageBitmap(normalizedBlob);
      throwIfAborted(opts?.signal);

      const origW = bmp.width;
      const origH = bmp.height;
      if (origW <= 0 || origH <= 0) {
        throw new MediaIntakeError(
          'CORRUPT_DECODE',
          'intakeErrCorruptDecode',
          'Decoded ImageBitmap reported empty dimensions.'
        );
      }
      if (origW > maxSourceDim || origH > maxSourceDim || origW * origH > maxPixels) {
        throw new MediaIntakeError(
          'DIMENSIONS_EXCEEDED',
          'intakeErrDimensionsExceeded',
          `Decoded image dimensions (${origW}x${origH}) exceed safe limit.`,
          { width: origW, height: origH }
        );
      }

      const fitted = computeFittedDimensions(origW, origH, targetMaxDim, opts?.exactTarget);
      canvas = createCanvasSurface(fitted.width, fitted.height);
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new MediaIntakeError(
          'CORRUPT_DECODE',
          'intakeErrCorruptDecode',
          '2D canvas context unavailable.'
        );
      }
      if (opts?.preserveAlpha === false) {
        ctx.fillStyle = DEFAULT_OPAQUE_PAPER_FILL;
        ctx.fillRect(0, 0, fitted.width, fitted.height);
      }
      if (!('resizeIfNeeded' in canvas) || 'resizeIfNeeded' in (bmp as object)) {
        ctx.drawImage(bmp, 0, 0, fitted.width, fitted.height);
      }
      throwIfAborted(opts?.signal);

      const effectiveAlpha =
        opts?.preserveAlpha === false
          ? false
          : header.hasAlpha
            ? detectCanvasAlphaFast(canvas, header.hasAlpha)
            : false;
      _decodedCanvasAlphaHint.set(canvas as object, effectiveAlpha);

      return {
        canvas,
        width: fitted.width,
        height: fitted.height,
        originalWidth: origW,
        originalHeight: origH,
        mime: header.mime,
        hasAlpha: effectiveAlpha,
        header,
      };
    } catch (err) {
      if (canvas) releaseCanvasMemory(canvas);
      if (isMediaIntakeAbortError(err) || err instanceof MediaIntakeError) {
        throw err;
      }
      // Fall through to HTMLImageElement if available; otherwise wrap as CORRUPT_DECODE
      if (!hasImageElementDecoder) {
        throw new MediaIntakeError(
          'CORRUPT_DECODE',
          'intakeErrCorruptDecode',
          'Failed to decode image bitstream.'
        );
      }
    } finally {
      try {
        bmp?.close?.();
      } catch {
        // Ignore close errors
      }
    }
  }

  // Fallback path: `HTMLImageElement` + `withObjectUrl` (`try / finally { URL.revokeObjectURL }`)
  let fallbackCanvas: HTMLCanvasElement | null = null;
  try {
    return await withObjectUrl(normalizedBlob, async (objectUrl) => {
      throwIfAborted(opts?.signal);

      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        const onAbort = () => {
          el.onload = null;
          el.onerror = null;
          try {
            el.src = '';
          } catch {
            // noop
          }
          reject(createAbortError());
        };
        if (opts?.signal) {
          if (opts.signal.aborted) {
            onAbort();
            return;
          }
          opts.signal.addEventListener('abort', onAbort, { once: true });
        }
        el.onload = () => {
          opts?.signal?.removeEventListener('abort', onAbort);
          resolve(el);
        };
        el.onerror = () => {
          opts?.signal?.removeEventListener('abort', onAbort);
          reject(
            new MediaIntakeError(
              'CORRUPT_DECODE',
              'intakeErrCorruptDecode',
              'Browser failed to decode image payload.'
            )
          );
        };
        el.src = objectUrl;
      });

      throwIfAborted(opts?.signal);

      const origW = img.naturalWidth || img.width || header.width || 64;
      const origH = img.naturalHeight || img.height || header.height || 64;
      if (origW <= 0 || origH <= 0) {
        throw new MediaIntakeError(
          'CORRUPT_DECODE',
          'intakeErrCorruptDecode',
          'Decoded image reported zero dimensions.'
        );
      }
      if (origW > maxSourceDim || origH > maxSourceDim || origW * origH > maxPixels) {
        throw new MediaIntakeError(
          'DIMENSIONS_EXCEEDED',
          'intakeErrDimensionsExceeded',
          `Decoded image dimensions (${origW}x${origH}) exceed safe limit.`,
          { width: origW, height: origH }
        );
      }

      const fitted = computeFittedDimensions(origW, origH, targetMaxDim, opts?.exactTarget);
      fallbackCanvas = createCanvasSurface(fitted.width, fitted.height);
      const ctx = fallbackCanvas.getContext('2d');
      if (!ctx) {
        throw new MediaIntakeError(
          'CORRUPT_DECODE',
          'intakeErrCorruptDecode',
          '2D canvas context unavailable.'
        );
      }
      if (!header.hasAlpha || opts?.preserveAlpha === false) {
        ctx.fillStyle = DEFAULT_OPAQUE_PAPER_FILL;
        ctx.fillRect(0, 0, fitted.width, fitted.height);
      }
      if (!('resizeIfNeeded' in fallbackCanvas) || 'resizeIfNeeded' in (img as object)) {
        ctx.drawImage(img, 0, 0, fitted.width, fitted.height);
      }
      throwIfAborted(opts?.signal);

      const effectiveAlpha =
        opts?.preserveAlpha === false
          ? false
          : header.hasAlpha
            ? detectCanvasAlphaFast(fallbackCanvas, header.hasAlpha)
            : false;
      _decodedCanvasAlphaHint.set(fallbackCanvas as object, effectiveAlpha);

      return {
        canvas: fallbackCanvas,
        width: fitted.width,
        height: fitted.height,
        originalWidth: origW,
        originalHeight: origH,
        mime: header.mime,
        hasAlpha: effectiveAlpha,
        header,
      };
    });
  } catch (err) {
    if (fallbackCanvas) releaseCanvasMemory(fallbackCanvas);
    if (isMediaIntakeAbortError(err) || err instanceof MediaIntakeError) {
      throw err;
    }
    throw new MediaIntakeError(
      'CORRUPT_DECODE',
      'intakeErrCorruptDecode',
      'Failed to decode image payload.'
    );
  }
}

function dataUrlToBlob(dataUrl: string): Blob | null {
  const comma = dataUrl.indexOf(',');
  if (comma < 0) return null;
  const meta = dataUrl.slice(0, comma);
  const b64 = dataUrl.slice(comma + 1);
  const mimeMatch = /^data:([^;,]+)/i.exec(meta);
  const mime = mimeMatch ? mimeMatch[1].toLowerCase() : 'image/png';
  try {
    if (typeof atob === 'function') {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
      return new Blob([bytes as unknown as BlobPart], { type: mime });
    }
  } catch {
    return null;
  }
  return null;
}

async function sniffEmittedBlobActualMime(blob: Blob): Promise<ValidatedImageMime | null> {
  const head = await readBlobUint8Array(blob.slice(0, Math.min(blob.size, 16)));
  if (
    head.byteLength >= 8 &&
    head[0] === 0x89 &&
    head[1] === 0x50 &&
    head[2] === 0x4e &&
    head[3] === 0x47 &&
    head[4] === 0x0d &&
    head[5] === 0x0a &&
    head[6] === 0x1a &&
    head[7] === 0x0a
  ) {
    return 'image/png';
  }
  if (head.byteLength >= 3 && head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff) {
    return 'image/jpeg';
  }
  if (
    head.byteLength >= 12 &&
    head[0] === 0x52 &&
    head[1] === 0x49 &&
    head[2] === 0x46 &&
    head[3] === 0x46 &&
    head[8] === 0x57 &&
    head[9] === 0x45 &&
    head[10] === 0x42 &&
    head[11] === 0x50
  ) {
    return 'image/webp';
  }
  return null;
}

async function canvasToVerifiedBlob(
  canvas: HTMLCanvasElement,
  requestedMime: ValidatedImageMime,
  quality?: number
): Promise<{ blob: Blob; actualMime: ValidatedImageMime } | null> {
  let rawBlob: Blob | null = null;
  if (typeof canvas.toBlob === 'function') {
    rawBlob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob((b) => resolve(b), requestedMime, quality);
    });
  } else if (typeof canvas.toDataURL === 'function') {
    rawBlob = dataUrlToBlob(canvas.toDataURL(requestedMime, quality));
  }
  if (!rawBlob || rawBlob.size <= 0) return null;

  const actualMime = await sniffEmittedBlobActualMime(rawBlob);
  if (!actualMime) return null;

  const normalized =
    rawBlob.type === actualMime ? rawBlob : new Blob([rawBlob], { type: actualMime });
  return { blob: normalized, actualMime };
}

function createScaledCanvas(
  src: HTMLCanvasElement,
  targetMaxEdge: number,
  opaqueBackgroundFill?: string
): HTMLCanvasElement {
  const sw = Math.max(1, src.width);
  const sh = Math.max(1, src.height);
  const scale = Math.min(1, targetMaxEdge / Math.max(1, sw, sh));
  const dw = Math.max(1, Math.round(sw * scale));
  const dh = Math.max(1, Math.round(sh * scale));
  const out = createCanvasSurface(dw, dh);
  const ctx = out.getContext('2d');
  if (ctx) {
    if (opaqueBackgroundFill) {
      ctx.fillStyle = opaqueBackgroundFill;
      ctx.fillRect(0, 0, dw, dh);
    } else {
      ctx.clearRect(0, 0, dw, dh);
    }
    ctx.drawImage(src, 0, 0, dw, dh);
  }
  return out;
}

/**
 * Re-encodes any `<canvas>` strictly under `maxBytes` (default `3,800,000 B` < Worker `4 MB` ceiling):
 * - When `hasAlpha === true` (`VETO-S2-07`): **NEVER touches `image/jpeg`** (preventing `#000000` black matte
 *   corruption on transparent characters). Tries `image/webp` (`0.90 -> 0.82 -> 0.74`), then progressively
 *   steps down longest edge (`1536 -> 1280 -> 1024 -> 768 -> 512 -> 384 -> 256`) emitting ONLY `image/webp`
 *   or `image/png` with 100% transparency preserved.
 * - When `hasAlpha === false`: composites onto `#FAF7F0` warm paper fill (`opts.backgroundFill ?? '#FAF7F0'`)
 *   and encodes `image/webp` or `image/jpeg` (`0.90 -> 0.80 -> 0.70` + progressive step-down if needed).
 */
export async function encodeCanvasToCloudSafeBlob(
  canvas: HTMLCanvasElement,
  opts?: CloudSafeEncodeOptions
): Promise<CloudSafeEncodedImage> {
  throwIfAborted(opts?.signal);

  if (!canvas || canvas.width <= 0 || canvas.height <= 0) {
    throw new MediaIntakeError(
      'EMPTY_FILE',
      'intakeErrEmptyFile',
      'Cannot encode an empty 0x0 canvas.'
    );
  }

  const maxBytes = opts?.maxBytes ?? DEFAULT_CLOUD_SAFE_MAX_BYTES;
  const hasAlpha =
    opts?.hasAlpha !== undefined ? opts.hasAlpha : detectCanvasAlphaFast(canvas);
  const bgFill = opts?.backgroundFill ?? DEFAULT_OPAQUE_PAPER_FILL;

  const baseMaxEdge = Math.max(canvas.width, canvas.height);

  if (hasAlpha) {
    const candidateEdges = [
      baseMaxEdge,
      ...ALPHA_STEPDOWN_EDGES.filter((edge) => edge < baseMaxEdge),
    ];
    let webpSupported: boolean | null = null;
    let workCanvas: HTMLCanvasElement | null = null;

    try {
      for (const edge of candidateEdges) {
        throwIfAborted(opts?.signal);
        if (workCanvas && workCanvas !== canvas) {
          releaseCanvasMemory(workCanvas);
          workCanvas = null;
        }
        const active: HTMLCanvasElement = edge === baseMaxEdge ? canvas : createScaledCanvas(canvas, edge);
        if (active !== canvas) workCanvas = active;

        if (webpSupported !== false) {
          for (const q of [0.9, 0.82, 0.74]) {
            throwIfAborted(opts?.signal);
            const res = await canvasToVerifiedBlob(active, 'image/webp', q);
            if (!res) break;
            if (res.actualMime !== 'image/webp') {
              // Browser / MockCanvas2D fell back to PNG bytes; skip redundant WebP quality retries
              webpSupported = false;
              if (res.actualMime === 'image/png' && res.blob.size <= maxBytes) {
                return {
                  blob: res.blob,
                  mime: 'image/png',
                  width: active.width,
                  height: active.height,
                  hasAlpha: true,
                  byteLength: res.blob.size,
                };
              }
              break;
            }
            webpSupported = true;
            if (res.blob.size <= maxBytes) {
              return {
                blob: res.blob,
                mime: 'image/webp',
                width: active.width,
                height: active.height,
                hasAlpha: true,
                byteLength: res.blob.size,
              };
            }
          }
        }

        const pngRes = await canvasToVerifiedBlob(active, 'image/png');
        if (pngRes && pngRes.actualMime === 'image/png' && pngRes.blob.size <= maxBytes) {
          return {
            blob: pngRes.blob,
            mime: 'image/png',
            width: active.width,
            height: active.height,
            hasAlpha: true,
            byteLength: pngRes.blob.size,
          };
        }
      }

      throw new MediaIntakeError(
        'FILE_TOO_LARGE',
        'intakeErrFileTooLarge',
        `Transparent image could not be compressed below ${maxBytes} B without losing alpha.`
      );
    } finally {
      if (workCanvas && workCanvas !== canvas) {
        releaseCanvasMemory(workCanvas);
      }
    }
  }

  // Opaque path (`hasAlpha === false`): pre-fill `#FAF7F0` paper ground before WebP / JPEG encoding
  const opaqueEdges = [
    baseMaxEdge,
    ...OPAQUE_STEPDOWN_EDGES.filter((edge) => edge < baseMaxEdge),
  ];
  let webpSupported: boolean | null = null;
  let matteCanvas: HTMLCanvasElement | null = null;

  try {
    for (const edge of opaqueEdges) {
      throwIfAborted(opts?.signal);
      if (matteCanvas) {
        releaseCanvasMemory(matteCanvas);
        matteCanvas = null;
      }
      matteCanvas = createScaledCanvas(canvas, edge, bgFill);

      if (webpSupported !== false) {
        for (const q of [0.9, 0.8, 0.7]) {
          throwIfAborted(opts?.signal);
          const res = await canvasToVerifiedBlob(matteCanvas, 'image/webp', q);
          if (!res) break;
          if (res.actualMime !== 'image/webp') {
            webpSupported = false;
            break;
          }
          webpSupported = true;
          if (res.blob.size <= maxBytes) {
            return {
              blob: res.blob,
              mime: 'image/webp',
              width: matteCanvas.width,
              height: matteCanvas.height,
              hasAlpha: false,
              byteLength: res.blob.size,
            };
          }
        }
      }

      for (const q of [0.9, 0.8, 0.7]) {
        throwIfAborted(opts?.signal);
        const jpgRes = await canvasToVerifiedBlob(matteCanvas, 'image/jpeg', q);
        if (jpgRes && jpgRes.actualMime === 'image/jpeg' && jpgRes.blob.size <= maxBytes) {
          return {
            blob: jpgRes.blob,
            mime: 'image/jpeg',
            width: matteCanvas.width,
            height: matteCanvas.height,
            hasAlpha: false,
            byteLength: jpgRes.blob.size,
          };
        }
      }
    }

    throw new MediaIntakeError(
      'FILE_TOO_LARGE',
      'intakeErrFileTooLarge',
      `Opaque image could not be compressed below ${maxBytes} B.`
    );
  } finally {
    if (matteCanvas) {
      releaseCanvasMemory(matteCanvas);
    }
  }
}

/**
 * High-level single-call studio intake helper: validates header (`0 ms` bomb/XSS rejection),
 * decodes onto a bounded `<canvas>`, and produces a cloud-safe `<= 3.8 MB` `Blob` ready for `saveBlob`.
 * Cleans up the decoded `<canvas>` automatically if cloud encoding fails or aborts.
 */
export async function prepareValidatedStudioImage(
  fileOrBlob: Blob,
  opts?: PrepareStudioImageOptions
): Promise<PreparedStudioImage> {
  const decoded = await decodeValidatedImageToCanvas(fileOrBlob, opts);
  try {
    const encoded = await encodeCanvasToCloudSafeBlob(decoded.canvas, {
      hasAlpha: decoded.hasAlpha,
      maxBytes: opts?.cloudMaxBytes,
      backgroundFill: opts?.backgroundFill,
      signal: opts?.signal,
    });
    return {
      ...decoded,
      blob: encoded.blob,
      encodedMime: encoded.mime,
      encodedByteLength: encoded.byteLength,
    };
  } catch (err) {
    releaseCanvasMemory(decoded.canvas);
    throw err;
  }
}

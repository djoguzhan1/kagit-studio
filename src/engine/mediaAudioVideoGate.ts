/**
 * Rank-2 Unified Audio & Local Video Intake, PCM Hygiene & Safe Video Seek Gate
 * (`audio-mocap-core`, `Tarjan SCC = 0`).
 *
 * Enforces:
 * - Magic-byte-first audio validation (`WAV`, `MP3`, `OGG`, `WebM`, `MP4/M4A`, `FLAC`, `AAC`)
 *   via `canonicalMediaMime.ts` (`allowLocalVideo: false`), rejecting `0 B`, `> 50 MB`,
 *   `.svg`/HTML/XML XSS payloads, `HEIC`/`AVIF`/`QuickTime` `ftyp` brands, and non-audio files.
 * - Magic-byte-first local mocap video validation (`video/mp4`, `video/webm` ONLY) via
 *   `canonicalMediaMime.ts` (`allowLocalVideo: true`, `<= 120 MB`), including non-faststart MP4
 *   tail `moov` inspection and strict rejection of image or audio-only containers.
 * - `24-bit` / `32-bit` / `16-bit` / `8-bit` / IEEE Float + `WAVE_FORMAT_EXTENSIBLE` WAV decoding,
 *   `NaN`/`±Infinity` PCM zeroing + `[-1, 1]` clamping (`sanitizePcmFloat32Samples`), and
 *   timeout-guarded (`10_000 ms`) + duration-bounded (`300 s`) `decodeAudioBlobSafely`.
 * - Deterministic `1_500 ms` timeout + `AbortSignal` + `Infinity`/`NaN` duration-hardened
 *   `seekVideoFrameSafely` with 100% listener and timer cleanup in `finally`.
 *
 * STRICT TOPOLOGY RULE: Zero imports from `useStudioStore` or `src/components/*`.
 */

import {
  LOCAL_MOCAP_VIDEO_MIMES,
  sniffCanonicalMediaMime,
  type CanonicalMediaRejectReason,
  type LocalMocapVideoMime,
} from './canonicalMediaMime';
import type { TranslationKey } from '../i18n/translations';

export type ValidatedAudioMime =
  | 'audio/wav'
  | 'audio/mpeg'
  | 'audio/ogg'
  | 'audio/webm'
  | 'audio/mp4'
  | 'audio/flac'
  | 'audio/aac';

export type ValidatedLocalVideoMime = LocalMocapVideoMime;

export const VALIDATED_AUDIO_MIMES: readonly ValidatedAudioMime[] = Object.freeze([
  'audio/wav',
  'audio/mpeg',
  'audio/ogg',
  'audio/webm',
  'audio/mp4',
  'audio/flac',
  'audio/aac',
]);

const VALIDATED_AUDIO_MIME_SET: ReadonlySet<string> = new Set<string>(VALIDATED_AUDIO_MIMES);
const VALIDATED_LOCAL_VIDEO_MIME_SET: ReadonlySet<string> = new Set<string>(LOCAL_MOCAP_VIDEO_MIMES);

export const DEFAULT_MAX_AUDIO_BLOB_BYTES = 50 * 1024 * 1024; // 50 MiB
export const DEFAULT_MAX_LOCAL_VIDEO_BLOB_BYTES = 120 * 1024 * 1024; // 120 MiB
export const DEFAULT_MAX_AUDIO_DURATION_SEC = 300; // 5 minutes
export const DEFAULT_AUDIO_DECODE_TIMEOUT_MS = 10_000; // 10 seconds
export const DEFAULT_VIDEO_SEEK_TIMEOUT_MS = 1_500; // 1.5 seconds
export const DEFAULT_VIDEO_METADATA_TIMEOUT_MS = 8_000; // 8 seconds
export const MAX_SAFE_VIDEO_SOURCE_DIMENSION = 16_384;

const HEADER_PROBE_SLICE_BYTES = 65_536;

export type MediaAudioVideoErrorCode =
  | 'EMPTY_FILE'
  | 'FILE_TOO_LARGE'
  | 'UNSAFE_MARKUP'
  | 'UNSUPPORTED_FORMAT'
  | 'UNSUPPORTED_BRAND'
  | 'DIMENSIONS_EXCEEDED'
  | 'CORRUPT_DECODE'
  | 'AUDIO_TOO_LONG'
  | 'VIDEO_INVALID'
  | 'DECODE_TIMEOUT'
  | 'SEEK_TIMEOUT'
  | 'ABORTED';

const KNOWN_AV_TRANSLATION_KEYS = new Set<TranslationKey>([
  'intakeErrEmptyFile',
  'intakeErrUnsupportedFormat',
  'intakeErrUnsupportedBrand',
  'intakeErrFileTooLarge',
  'intakeErrDimensionsExceeded',
  'intakeErrUnsafeMarkup',
  'intakeErrCorruptDecode',
  'intakeErrAudioTooLong',
  'intakeErrVideoInvalid',
  'micErrPermissionDenied',
  'micErrNotFound',
  'micErrBusy',
]);

export class MediaAudioVideoError extends Error {
  public readonly code: MediaAudioVideoErrorCode | string;
  public readonly translationKey: TranslationKey;
  public readonly details?: Readonly<Record<string, unknown>>;

  constructor(
    code: MediaAudioVideoErrorCode | string,
    translationKey: TranslationKey,
    message?: string,
    details?: Readonly<Record<string, unknown>>
  ) {
    super(message ?? `Audio/video intake rejected (${code})`);
    this.name = 'MediaAudioVideoError';
    this.code = code;
    this.translationKey = translationKey;
    this.details = details;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export function isMediaAudioVideoAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  if (err instanceof MediaAudioVideoError && err.code === 'ABORTED') return true;
  const name = (err as { name?: unknown }).name;
  const code = (err as { code?: unknown }).code;
  return name === 'AbortError' || code === 'ABORTED' || code === 'ABORT_ERR';
}

function createAbortError(message = 'Audio/video operation was aborted.'): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException(message, 'AbortError');
  }
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

export function audioVideoErrorToTranslationKey(err: unknown): TranslationKey {
  if (err instanceof MediaAudioVideoError) {
    return err.translationKey;
  }
  if (err && typeof err === 'object') {
    const maybeKey = (err as { translationKey?: unknown }).translationKey;
    if (typeof maybeKey === 'string' && KNOWN_AV_TRANSLATION_KEYS.has(maybeKey as TranslationKey)) {
      return maybeKey as TranslationKey;
    }

    const errName = String((err as { name?: unknown }).name ?? '').trim();
    if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError' || errName === 'SecurityError') {
      return 'micErrPermissionDenied';
    }
    if (errName === 'NotFoundError' || errName === 'DevicesNotFoundError' || errName === 'OverconstrainedError') {
      return 'micErrNotFound';
    }
    if (errName === 'NotReadableError' || errName === 'TrackStartError') {
      return 'micErrBusy';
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
      case 'SEEK_TIMEOUT':
      case 'MEDIA_VIDEO_SEEK_TIMEOUT':
        return 'intakeErrVideoInvalid';
      case 'PERMISSION_DENIED':
        return 'micErrPermissionDenied';
      case 'DEVICE_NOT_FOUND':
      case 'OVERCONSTRAINED':
        return 'micErrNotFound';
      case 'HARDWARE_BUSY':
        return 'micErrBusy';
      case 'CORRUPT_DECODE':
      case 'DECODE_TIMEOUT':
      case 'MEDIA_DECODE_FAILED':
      case 'INVALID_IMAGE_HEADER':
      default:
        break;
    }
  }
  return 'intakeErrCorruptDecode';
}

function mapRejectReasonToError(
  reason: CanonicalMediaRejectReason,
  context: 'audio' | 'video',
  detectedBrand?: string
): MediaAudioVideoError {
  switch (reason) {
    case 'empty_payload':
      return new MediaAudioVideoError('EMPTY_FILE', 'intakeErrEmptyFile', 'Media file is empty.');
    case 'forbidden_markup_signature':
      return new MediaAudioVideoError(
        'UNSAFE_MARKUP',
        'intakeErrUnsafeMarkup',
        'Markup or script payload blocked by magic-byte gate.'
      );
    case 'unsupported_ftyp_brand':
      return new MediaAudioVideoError(
        'UNSUPPORTED_BRAND',
        'intakeErrUnsupportedBrand',
        `Unsupported ISO-BMFF container brand (${detectedBrand ?? 'unknown'}).`,
        detectedBrand ? { detectedBrand } : undefined
      );
    case 'dimensions_exceeded':
      return new MediaAudioVideoError(
        'DIMENSIONS_EXCEEDED',
        'intakeErrDimensionsExceeded',
        'Media dimensions exceed the safety ceiling.'
      );
    case 'video_not_allowed_in_vault':
    case 'unknown_media_signature':
    case 'invalid_image_header':
      return new MediaAudioVideoError(
        'UNSUPPORTED_FORMAT',
        'intakeErrUnsupportedFormat',
        `Unsupported ${context} media signature (${reason}).`
      );
    default:
      return new MediaAudioVideoError(
        context === 'video' ? 'VIDEO_INVALID' : 'CORRUPT_DECODE',
        context === 'video' ? 'intakeErrVideoInvalid' : 'intakeErrCorruptDecode',
        `Rejected ${context} header.`
      );
  }
}

async function readBlobSliceBytes(
  blob: Blob,
  start: number,
  end: number,
  signal?: AbortSignal
): Promise<Uint8Array> {
  if (signal?.aborted) throw createAbortError();
  const clampedStart = Math.max(0, Math.min(blob.size, start));
  const clampedEnd = Math.max(clampedStart, Math.min(blob.size, end));
  const slice = blob.slice(clampedStart, clampedEnd);

  if (typeof slice.arrayBuffer === 'function') {
    const buf = await slice.arrayBuffer();
    if (signal?.aborted) throw createAbortError();
    return new Uint8Array(buf);
  }

  if (typeof FileReader !== 'undefined') {
    const buf = await new Promise<ArrayBuffer>((resolve, reject) => {
      const reader = new FileReader();
      const onAbort = () => {
        try {
          reader.abort();
        } catch {
          // ignore
        }
        reject(createAbortError());
      };
      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener('abort', onAbort, { once: true });
      }
      reader.onload = () => {
        signal?.removeEventListener('abort', onAbort);
        resolve(reader.result instanceof ArrayBuffer ? reader.result : new ArrayBuffer(0));
      };
      reader.onerror = () => {
        signal?.removeEventListener('abort', onAbort);
        reject(
          new MediaAudioVideoError(
            'CORRUPT_DECODE',
            'intakeErrCorruptDecode',
            'Failed to read media file bytes.'
          )
        );
      };
      reader.readAsArrayBuffer(slice);
    });
    return new Uint8Array(buf);
  }

  throw new MediaAudioVideoError(
    'CORRUPT_DECODE',
    'intakeErrCorruptDecode',
    'Blob byte reader is unavailable in this environment.'
  );
}

function containsAsciiToken(bytes: Uint8Array, token: string): boolean {
  const tLen = token.length;
  if (tLen === 0 || bytes.length < tLen) return false;
  const c0 = token.charCodeAt(0);
  const limit = bytes.length - tLen;
  for (let i = 0; i <= limit; i++) {
    if (bytes[i] !== c0) continue;
    let matched = true;
    for (let j = 1; j < tLen; j++) {
      if (bytes[i + j] !== token.charCodeAt(j)) {
        matched = false;
        break;
      }
    }
    if (matched) return true;
  }
  return false;
}

export interface SniffAudioOptions {
  maxBytes?: number;
  signal?: AbortSignal;
}

export interface ValidatedAudioHeader {
  mime: ValidatedAudioMime;
  byteLength: number;
}

export async function sniffAndValidateAudioBlob(
  fileOrBlob: Blob,
  opts?: SniffAudioOptions
): Promise<ValidatedAudioHeader> {
  if (opts?.signal?.aborted) throw createAbortError();

  if (!fileOrBlob || typeof fileOrBlob.size !== 'number' || fileOrBlob.size <= 0) {
    throw new MediaAudioVideoError('EMPTY_FILE', 'intakeErrEmptyFile', 'Audio file is 0 bytes.');
  }

  const maxBytes =
    typeof opts?.maxBytes === 'number' && opts.maxBytes > 0
      ? Math.floor(opts.maxBytes)
      : DEFAULT_MAX_AUDIO_BLOB_BYTES;

  if (fileOrBlob.size > maxBytes) {
    throw new MediaAudioVideoError(
      'FILE_TOO_LARGE',
      'intakeErrFileTooLarge',
      `Audio file size (${fileOrBlob.size} B) exceeds limit (${maxBytes} B).`,
      { byteLength: fileOrBlob.size, maxBytes }
    );
  }

  const headerBytes = await readBlobSliceBytes(
    fileOrBlob,
    0,
    HEADER_PROBE_SLICE_BYTES,
    opts?.signal
  );

  const res = sniffCanonicalMediaMime(headerBytes, fileOrBlob.type, {
    allowLocalVideo: false,
  });

  if (!res.ok) {
    throw mapRejectReasonToError(res.reason, 'audio', res.detectedBrand);
  }

  if (res.kind !== 'audio' || !VALIDATED_AUDIO_MIME_SET.has(res.mime)) {
    throw new MediaAudioVideoError(
      'UNSUPPORTED_FORMAT',
      'intakeErrUnsupportedFormat',
      `Expected a supported audio file, detected "${res.mime}".`,
      { detectedMime: res.mime, detectedKind: res.kind }
    );
  }

  return {
    mime: res.mime as ValidatedAudioMime,
    byteLength: fileOrBlob.size,
  };
}

export interface SniffLocalVideoOptions {
  maxBytes?: number;
  signal?: AbortSignal;
}

export interface ValidatedLocalVideoHeader {
  mime: ValidatedLocalVideoMime;
  byteLength: number;
}

export async function sniffAndValidateLocalVideoBlob(
  fileOrBlob: Blob,
  opts?: SniffLocalVideoOptions
): Promise<ValidatedLocalVideoHeader> {
  if (opts?.signal?.aborted) throw createAbortError();

  if (!fileOrBlob || typeof fileOrBlob.size !== 'number' || fileOrBlob.size <= 0) {
    throw new MediaAudioVideoError('EMPTY_FILE', 'intakeErrEmptyFile', 'Video file is 0 bytes.');
  }

  const maxBytes =
    typeof opts?.maxBytes === 'number' && opts.maxBytes > 0
      ? Math.floor(opts.maxBytes)
      : DEFAULT_MAX_LOCAL_VIDEO_BLOB_BYTES;

  if (fileOrBlob.size > maxBytes) {
    throw new MediaAudioVideoError(
      'FILE_TOO_LARGE',
      'intakeErrFileTooLarge',
      `Video file size (${fileOrBlob.size} B) exceeds limit (${maxBytes} B).`,
      { byteLength: fileOrBlob.size, maxBytes }
    );
  }

  const headerBytes = await readBlobSliceBytes(
    fileOrBlob,
    0,
    HEADER_PROBE_SLICE_BYTES,
    opts?.signal
  );

  let res = sniffCanonicalMediaMime(headerBytes, fileOrBlob.type, {
    allowLocalVideo: true,
  });

  // Handle valid non-faststart MP4 recordings whose `moov` / `vide` box sits at the tail of the file
  // when `fileOrBlob.type` was left blank by OS/file picker.
  if (res.ok && res.mime === 'audio/mp4' && fileOrBlob.size > HEADER_PROBE_SLICE_BYTES) {
    const tailStart = Math.max(0, fileOrBlob.size - HEADER_PROBE_SLICE_BYTES);
    const tailBytes = await readBlobSliceBytes(fileOrBlob, tailStart, fileOrBlob.size, opts?.signal);
    const hasTailVideoTrack =
      containsAsciiToken(tailBytes, 'vide') ||
      containsAsciiToken(tailBytes, 'avc1') ||
      containsAsciiToken(tailBytes, 'hev1') ||
      containsAsciiToken(tailBytes, 'hvc1') ||
      containsAsciiToken(tailBytes, 'vp09') ||
      containsAsciiToken(tailBytes, 'av01');
    if (hasTailVideoTrack) {
      res = sniffCanonicalMediaMime(headerBytes, 'video/mp4', {
        allowLocalVideo: true,
      });
    }
  }

  if (!res.ok) {
    throw mapRejectReasonToError(res.reason, 'video', res.detectedBrand);
  }

  if (res.kind === 'image') {
    throw new MediaAudioVideoError(
      'UNSUPPORTED_FORMAT',
      'intakeErrUnsupportedFormat',
      `Image file ("${res.mime}") cannot be loaded as a reference video.`
    );
  }

  if (res.kind !== 'video' || !VALIDATED_LOCAL_VIDEO_MIME_SET.has(res.mime)) {
    throw new MediaAudioVideoError(
      'VIDEO_INVALID',
      'intakeErrVideoInvalid',
      `File ("${res.mime}") does not contain a supported MP4 or WebM video stream.`
    );
  }

  return {
    mime: res.mime as ValidatedLocalVideoMime,
    byteLength: fileOrBlob.size,
  };
}

export interface SanitizedPcmResult {
  samples: Float32Array;
  hadNonFinite: boolean;
  peakAbs: number;
}

/**
 * Scrubs `NaN` and `±Infinity` to `0` and clamps finite PCM samples cleanly into `[-1, 1]`.
 * Prevents WebAudio BiquadFilter / DynamicsCompressor state explosions and `rmsPerFrame: [null]` JSON corruption.
 */
export function sanitizePcmFloat32Samples(samples: Float32Array): SanitizedPcmResult {
  if (!(samples instanceof Float32Array)) {
    return {
      samples: new Float32Array(0),
      hadNonFinite: false,
      peakAbs: 0,
    };
  }

  let hadNonFinite = false;
  let peakAbs = 0;

  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      samples[i] = 0;
      hadNonFinite = true;
      continue;
    }
    const clamped = v < -1 ? -1 : v > 1 ? 1 : v === 0 ? 0 : v;
    if (clamped !== v) {
      samples[i] = clamped;
    }
    const abs = Math.abs(clamped);
    if (abs > peakAbs) {
      peakAbs = abs;
    }
  }

  return {
    samples,
    hadNonFinite,
    peakAbs,
  };
}

export interface DecodedWavPcmResult {
  pcm: Float32Array;
  channels: Float32Array[];
  sampleRate: number;
  numberOfChannels: number;
  durationSec: number;
  bitsPerSample: number;
  hadNonFinite: boolean;
  peakAbs: number;
}

/**
 * Full-precision RIFF/WAVE PCM & IEEE-Float decoder supporting `8-bit`, `16-bit`, `24-bit`,
 * `32-bit` integer PCM, `32-bit` / `64-bit` IEEE float, and `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`).
 * Returns `null` if the buffer is not a PCM/Float WAV (allowing WebAudio fallback for ADPCM/compressed WAV).
 * Throws `MediaAudioVideoError('AUDIO_TOO_LONG', 'intakeErrAudioTooLong')` if `maxDurationSec` is exceeded.
 */
export function decodeWavPcmSafely(
  buf: ArrayBuffer,
  opts?: { maxDurationSec?: number }
): DecodedWavPcmResult | null {
  if (!buf || buf.byteLength < 44) return null;
  const view = new DataView(buf);
  const riff = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3)
  );
  const wave = String.fromCharCode(
    view.getUint8(8),
    view.getUint8(9),
    view.getUint8(10),
    view.getUint8(11)
  );
  if (riff !== 'RIFF' || wave !== 'WAVE') return null;

  let offset = 12;
  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let foundFmt = false;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buf.byteLength) {
    const id = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const sz = view.getUint32(offset + 4, true);
    const payloadStart = offset + 8;

    if (id === 'fmt ') {
      if (sz < 16 || payloadStart + 16 > buf.byteLength) return null;
      const rawFmt = view.getUint16(payloadStart, true);
      numChannels = view.getUint16(payloadStart + 2, true);
      sampleRate = view.getUint32(payloadStart + 4, true);
      bitsPerSample = view.getUint16(payloadStart + 14, true);

      if (rawFmt === 0xfffe) {
        // WAVE_FORMAT_EXTENSIBLE: SubFormat GUID begins at byte 24 of fmt payload
        if (sz >= 40 && payloadStart + 26 <= buf.byteLength) {
          audioFormat = view.getUint16(payloadStart + 24, true);
          const validBits = view.getUint16(payloadStart + 18, true);
          if (bitsPerSample === 0 && validBits > 0) {
            bitsPerSample = validBits;
          }
        } else {
          return null;
        }
      } else {
        audioFormat = rawFmt;
      }
      foundFmt = true;
    } else if (id === 'data') {
      dataOffset = payloadStart;
      dataSize = Math.min(sz, Math.max(0, buf.byteLength - dataOffset));
      break;
    }

    const paddedStep = 8 + sz + (sz % 2);
    if (paddedStep <= 0 || offset + paddedStep > buf.byteLength) {
      break;
    }
    offset += paddedStep;
  }

  if (!foundFmt || dataOffset < 0 || dataSize <= 0) return null;
  if (!Number.isFinite(sampleRate) || sampleRate < 4_000 || sampleRate > 384_000) return null;
  if (numChannels < 1 || numChannels > 16) return null;

  const isPcmInt =
    audioFormat === 1 &&
    (bitsPerSample === 8 || bitsPerSample === 16 || bitsPerSample === 24 || bitsPerSample === 32);
  const isIeeeFloat = audioFormat === 3 && (bitsPerSample === 32 || bitsPerSample === 64);
  if (!isPcmInt && !isIeeeFloat) {
    return null;
  }

  const bytesPerSample = bitsPerSample >> 3;
  const frameStride = bytesPerSample * numChannels;
  if (frameStride <= 0) return null;
  const frameCount = Math.floor(dataSize / frameStride);
  if (frameCount <= 0) return null;

  const durationSec = frameCount / sampleRate;
  if (
    typeof opts?.maxDurationSec === 'number' &&
    opts.maxDurationSec > 0 &&
    durationSec > opts.maxDurationSec
  ) {
    throw new MediaAudioVideoError(
      'AUDIO_TOO_LONG',
      'intakeErrAudioTooLong',
      `WAV duration (${durationSec.toFixed(1)}s) exceeds limit (${opts.maxDurationSec}s).`,
      { durationSec, maxDurationSec: opts.maxDurationSec }
    );
  }

  const outChannelCount = Math.min(2, numChannels);
  const channels: Float32Array[] = Array.from(
    { length: outChannelCount },
    () => new Float32Array(frameCount)
  );
  const mono = outChannelCount === 1 ? channels[0] : new Float32Array(frameCount);

  const readSample = (bytePos: number): number => {
    if (audioFormat === 1) {
      if (bitsPerSample === 16) {
        return view.getInt16(bytePos, true) / 32768;
      }
      if (bitsPerSample === 24) {
        const b0 = view.getUint8(bytePos);
        const b1 = view.getUint8(bytePos + 1);
        const b2 = view.getUint8(bytePos + 2);
        const signed24 = ((b0 | (b1 << 8) | (b2 << 16)) << 8) >> 8;
        return signed24 / 8388608;
      }
      if (bitsPerSample === 32) {
        return view.getInt32(bytePos, true) / 2147483648;
      }
      return (view.getUint8(bytePos) - 128) / 128;
    }
    if (bitsPerSample === 64) {
      return view.getFloat64(bytePos, true);
    }
    return view.getFloat32(bytePos, true);
  };

  for (let i = 0; i < frameCount; i++) {
    const basePos = dataOffset + i * frameStride;
    let sum = 0;
    for (let c = 0; c < numChannels; c++) {
      const s = readSample(basePos + c * bytesPerSample);
      if (c < outChannelCount) {
        channels[c][i] = s;
      }
      sum += Number.isFinite(s) ? s : 0;
    }
    if (outChannelCount > 1) {
      mono[i] = sum / numChannels;
    }
  }

  let hadNonFinite = false;
  let peakAbs = 0;
  for (let c = 0; c < channels.length; c++) {
    const res = sanitizePcmFloat32Samples(channels[c]);
    if (res.hadNonFinite) hadNonFinite = true;
    if (res.peakAbs > peakAbs) peakAbs = res.peakAbs;
  }
  if (outChannelCount > 1) {
    const monoRes = sanitizePcmFloat32Samples(mono);
    if (monoRes.hadNonFinite) hadNonFinite = true;
    if (monoRes.peakAbs > peakAbs) peakAbs = monoRes.peakAbs;
  }

  return {
    pcm: mono,
    channels,
    sampleRate,
    numberOfChannels: outChannelCount,
    durationSec,
    bitsPerSample,
    hadNonFinite,
    peakAbs,
  };
}

async function raceWithTimeoutAndAbort<T>(
  work: () => Promise<T>,
  timeoutMs: number,
  timeoutErrorFactory: () => Error,
  signal?: AbortSignal
): Promise<T> {
  if (signal?.aborted) {
    throw createAbortError();
  }

  let timer: ReturnType<typeof setTimeout> | null = null;
  let onAbort: (() => void) | null = null;

  const raceGuards = new Promise<never>((_, reject) => {
    if (signal) {
      onAbort = () => reject(createAbortError());
      signal.addEventListener('abort', onAbort, { once: true });
    }
    if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
      timer = setTimeout(() => {
        reject(timeoutErrorFactory());
      }, timeoutMs);
    }
  });

  try {
    return await Promise.race([work(), raceGuards]);
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
    if (signal && onAbort) {
      signal.removeEventListener('abort', onAbort);
    }
  }
}

function createAudioBufferFromChannelsIfSupported(
  channels: Float32Array[],
  sampleRate: number
): AudioBuffer | null {
  if (channels.length === 0 || channels[0].length === 0) return null;
  const g = globalThis as unknown as {
    AudioBuffer?: new (opts: {
      length: number;
      numberOfChannels: number;
      sampleRate: number;
    }) => AudioBuffer;
    OfflineAudioContext?: typeof OfflineAudioContext;
    webkitOfflineAudioContext?: typeof OfflineAudioContext;
  };

  if (typeof g.AudioBuffer === 'function') {
    try {
      const ab = new g.AudioBuffer({
        length: channels[0].length,
        numberOfChannels: channels.length,
        sampleRate,
      });
      for (let c = 0; c < channels.length; c++) {
        ab.getChannelData(c).set(channels[c]);
      }
      return ab;
    } catch {
      // fall through to OfflineAudioContext
    }
  }

  const OfflineAC = g.OfflineAudioContext ?? g.webkitOfflineAudioContext;
  if (typeof OfflineAC === 'function') {
    try {
      const ctx = new OfflineAC(channels.length, channels[0].length, sampleRate);
      const ab = ctx.createBuffer(channels.length, channels[0].length, sampleRate);
      for (let c = 0; c < channels.length; c++) {
        ab.getChannelData(c).set(channels[c]);
      }
      return ab;
    } catch {
      return null;
    }
  }

  return null;
}

export interface DecodeAudioSafelyOptions {
  maxBytes?: number;
  maxDurationSec?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface DecodedSafeAudio {
  pcm: Float32Array;
  channels: Float32Array[];
  audioBuffer: AudioBuffer | null;
  sampleRate: number;
  durationSec: number;
  numberOfChannels: number;
  mime: ValidatedAudioMime;
  hadNonFinite: boolean;
  peakAbs: number;
}

/**
 * Validates magic bytes first (`sniffAndValidateAudioBlob`), then decodes `24-bit`/`16-bit`/float WAV
 * or browser WebAudio containers inside a strict timeout (`10_000 ms` default) + `AbortSignal` +
 * `sanitizePcmFloat32Samples` + `maxDurationSec` (`300 s` default) boundary.
 * Never leaks uncaught exceptions or hardware AudioContext instances.
 */
export async function decodeAudioBlobSafely(
  fileOrBlob: Blob,
  opts?: DecodeAudioSafelyOptions
): Promise<DecodedSafeAudio> {
  const startedAt = Date.now();
  const timeoutMs =
    typeof opts?.timeoutMs === 'number' && opts.timeoutMs > 0
      ? opts.timeoutMs
      : DEFAULT_AUDIO_DECODE_TIMEOUT_MS;
  const maxDurationSec =
    typeof opts?.maxDurationSec === 'number' && opts.maxDurationSec > 0
      ? opts.maxDurationSec
      : DEFAULT_MAX_AUDIO_DURATION_SEC;

  const header = await sniffAndValidateAudioBlob(fileOrBlob, {
    maxBytes: opts?.maxBytes,
    signal: opts?.signal,
  });

  const remainingForRead = Math.max(250, timeoutMs - (Date.now() - startedAt));
  const rawBytes = await raceWithTimeoutAndAbort(
    () => readBlobSliceBytes(fileOrBlob, 0, fileOrBlob.size, opts?.signal),
    remainingForRead,
    () =>
      new MediaAudioVideoError(
        'DECODE_TIMEOUT',
        'intakeErrCorruptDecode',
        `Reading audio bytes timed out after ${timeoutMs}ms.`
      ),
    opts?.signal
  );

  const arrayBuffer =
    rawBytes.byteOffset === 0 && rawBytes.byteLength === rawBytes.buffer.byteLength
      ? (rawBytes.buffer as ArrayBuffer)
      : rawBytes.slice().buffer;

  if (header.mime === 'audio/wav') {
    const wavDecoded = decodeWavPcmSafely(arrayBuffer, { maxDurationSec });
    if (wavDecoded) {
      const audioBuffer = createAudioBufferFromChannelsIfSupported(
        wavDecoded.channels,
        wavDecoded.sampleRate
      );
      return {
        pcm: wavDecoded.pcm,
        channels: wavDecoded.channels,
        audioBuffer,
        sampleRate: wavDecoded.sampleRate,
        durationSec: wavDecoded.durationSec,
        numberOfChannels: wavDecoded.numberOfChannels,
        mime: header.mime,
        hadNonFinite: wavDecoded.hadNonFinite,
        peakAbs: wavDecoded.peakAbs,
      };
    }
  }

  const g = globalThis as unknown as {
    OfflineAudioContext?: typeof OfflineAudioContext;
    webkitOfflineAudioContext?: typeof OfflineAudioContext;
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };
  const OfflineAC = g.OfflineAudioContext ?? g.webkitOfflineAudioContext;
  const LiveAC = g.AudioContext ?? g.webkitAudioContext;

  let liveCtxToClose: AudioContext | null = null;
  let decodeTarget: BaseAudioContext | null = null;

  try {
    if (typeof OfflineAC === 'function') {
      // OfflineAudioContext decodes containers without opening OS audio hardware or triggering autoplay warnings!
      decodeTarget = new OfflineAC(1, 1, 44_100);
    } else if (typeof LiveAC === 'function') {
      liveCtxToClose = new LiveAC();
      decodeTarget = liveCtxToClose;
    }
  } catch {
    decodeTarget = null;
  }

  if (!decodeTarget || typeof decodeTarget.decodeAudioData !== 'function') {
    throw new MediaAudioVideoError(
      'CORRUPT_DECODE',
      'intakeErrCorruptDecode',
      'Audio decoder is unavailable or WAV structure is damaged.'
    );
  }

  try {
    const remainingForDecode = Math.max(250, timeoutMs - (Date.now() - startedAt));
    const audioBuf = await raceWithTimeoutAndAbort(
      async () => {
        try {
          return await decodeTarget!.decodeAudioData(arrayBuffer.slice(0));
        } catch (err) {
          if (isMediaAudioVideoAbortError(err) || err instanceof MediaAudioVideoError) {
            throw err;
          }
          throw new MediaAudioVideoError(
            'CORRUPT_DECODE',
            'intakeErrCorruptDecode',
            err instanceof Error ? err.message : 'Browser failed to decode audio payload.'
          );
        }
      },
      remainingForDecode,
      () =>
        new MediaAudioVideoError(
          'DECODE_TIMEOUT',
          'intakeErrCorruptDecode',
          `Audio decode timed out after ${timeoutMs}ms.`
        ),
      opts?.signal
    );

    if (
      !audioBuf ||
      !Number.isFinite(audioBuf.sampleRate) ||
      audioBuf.sampleRate <= 0 ||
      audioBuf.length <= 0 ||
      audioBuf.numberOfChannels <= 0
    ) {
      throw new MediaAudioVideoError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Decoded AudioBuffer is empty or invalid.'
      );
    }

    const durationSec = Number.isFinite(audioBuf.duration)
      ? audioBuf.duration
      : audioBuf.length / audioBuf.sampleRate;

    if (!Number.isFinite(durationSec) || durationSec <= 0) {
      throw new MediaAudioVideoError(
        'CORRUPT_DECODE',
        'intakeErrCorruptDecode',
        'Decoded audio duration is non-positive.'
      );
    }

    if (durationSec > maxDurationSec) {
      throw new MediaAudioVideoError(
        'AUDIO_TOO_LONG',
        'intakeErrAudioTooLong',
        `Audio duration (${durationSec.toFixed(1)}s) exceeds limit (${maxDurationSec}s).`,
        { durationSec, maxDurationSec }
      );
    }

    const outChannelCount = Math.min(2, audioBuf.numberOfChannels);
    const channels: Float32Array[] = [];
    let hadNonFinite = false;
    let peakAbs = 0;

    for (let c = 0; c < outChannelCount; c++) {
      const rawCh = audioBuf.getChannelData(c);
      const copy = new Float32Array(rawCh);
      const sanitized = sanitizePcmFloat32Samples(copy);
      if (sanitized.hadNonFinite) hadNonFinite = true;
      if (sanitized.peakAbs > peakAbs) peakAbs = sanitized.peakAbs;
      try {
        rawCh.set(copy);
      } catch {
        // Ignore if mock AudioBuffer returns a frozen view
      }
      channels.push(copy);
    }

    let mono: Float32Array;
    if (outChannelCount === 1) {
      mono = channels[0];
    } else {
      const len = channels[0].length;
      mono = new Float32Array(len);
      const ch0 = channels[0];
      const ch1 = channels[1];
      for (let i = 0; i < len; i++) {
        mono[i] = (ch0[i] + ch1[i]) * 0.5;
      }
      const monoSanitized = sanitizePcmFloat32Samples(mono);
      if (monoSanitized.hadNonFinite) hadNonFinite = true;
      if (monoSanitized.peakAbs > peakAbs) peakAbs = monoSanitized.peakAbs;
    }

    return {
      pcm: mono,
      channels,
      audioBuffer: audioBuf,
      sampleRate: audioBuf.sampleRate,
      durationSec,
      numberOfChannels: outChannelCount,
      mime: header.mime,
      hadNonFinite,
      peakAbs,
    };
  } finally {
    if (liveCtxToClose && typeof liveCtxToClose.close === 'function') {
      void liveCtxToClose.close().catch(() => {});
    }
  }
}

/**
 * Resolves a finite positive duration (seconds) for an `<video>` element, safely handling
 * `Infinity` or `NaN` durations produced by unindexed `MediaRecorder` WebM streams via `video.seekable`.
 */
export function resolveSafeVideoDurationSec(
  video: HTMLVideoElement,
  fallbackSec = 3.0,
  maxSec = 15.0
): number {
  const clampDur = (d: number) => Math.max(0.2, Math.min(maxSec, d));

  if (Number.isFinite(video.duration) && video.duration > 0) {
    return clampDur(video.duration);
  }

  try {
    if (video.seekable && typeof video.seekable.length === 'number' && video.seekable.length > 0) {
      const end = video.seekable.end(video.seekable.length - 1);
      if (Number.isFinite(end) && end > 0) {
        return clampDur(end);
      }
    }
  } catch {
    // Ignore TimeRanges access errors on mock elements
  }

  return clampDur(fallbackSec);
}

export interface VideoFrameGuardOptions {
  timeoutMs?: number;
  signal?: AbortSignal;
}

/**
 * Waits for `<video>` `loadedmetadata` with timeout (`8_000 ms` default), `AbortSignal`, and
 * strict post-metadata verification (`!video.error`, `videoWidth > 0`, `videoHeight > 0`).
 */
export async function waitForVideoMetadataSafely(
  video: HTMLVideoElement,
  opts?: VideoFrameGuardOptions
): Promise<void> {
  if (opts?.signal?.aborted) {
    throw createAbortError();
  }
  if (!video || video.error != null) {
    throw new MediaAudioVideoError(
      'VIDEO_INVALID',
      'intakeErrVideoInvalid',
      'Video element is missing or already in an error state.'
    );
  }

  const timeoutMs =
    typeof opts?.timeoutMs === 'number' && opts.timeoutMs > 0
      ? opts.timeoutMs
      : DEFAULT_VIDEO_METADATA_TIMEOUT_MS;

  const verifyLoadedDimensions = () => {
    if (video.error != null || !(video.videoWidth > 0) || !(video.videoHeight > 0)) {
      throw new MediaAudioVideoError(
        'VIDEO_INVALID',
        'intakeErrVideoInvalid',
        'Video contains no decodable picture dimensions (audio-only or unsupported video codec).'
      );
    }
    if (
      video.videoWidth > MAX_SAFE_VIDEO_SOURCE_DIMENSION ||
      video.videoHeight > MAX_SAFE_VIDEO_SOURCE_DIMENSION
    ) {
      throw new MediaAudioVideoError(
        'DIMENSIONS_EXCEEDED',
        'intakeErrDimensionsExceeded',
        `Video dimensions (${video.videoWidth}x${video.videoHeight}) exceed safety ceiling.`
      );
    }
  };

  if (typeof video.readyState === 'number' && video.readyState >= 1) {
    verifyLoadedDimensions();
    return;
  }

  await new Promise<void>((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const cleanup = () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      video.removeEventListener('loadedmetadata', onLoadedMetadata);
      video.removeEventListener('error', onError);
      opts?.signal?.removeEventListener('abort', onAbort);
    };

    const finishResolve = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };

    const finishReject = (err: Error) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };

    function onLoadedMetadata() {
      finishResolve();
    }

    function onError() {
      finishReject(
        new MediaAudioVideoError(
          'VIDEO_INVALID',
          'intakeErrVideoInvalid',
          'Browser failed to parse video metadata.'
        )
      );
    }

    function onAbort() {
      finishReject(createAbortError());
    }

    video.addEventListener('loadedmetadata', onLoadedMetadata);
    video.addEventListener('error', onError);
    if (opts?.signal) {
      if (opts.signal.aborted) {
        finishReject(createAbortError());
        return;
      }
      opts.signal.addEventListener('abort', onAbort, { once: true });
    }

    timer = setTimeout(() => {
      finishReject(
        new MediaAudioVideoError(
          'VIDEO_INVALID',
          'intakeErrVideoInvalid',
          `Loading video metadata timed out after ${timeoutMs}ms.`
        )
      );
    }, timeoutMs);
  });

  verifyLoadedDimensions();
}

/**
 * Seeks an `HTMLVideoElement` to `timeSec` safely:
 * - Immediately throws `MediaAudioVideoError(..., 'intakeErrVideoInvalid')` if `video.error` is set
 *   or `video.videoWidth === 0 || video.videoHeight === 0`.
 * - Safely resolves target timestamp when `video.duration` is `Infinity` or `NaN` (via `video.seekable`
 *   bounds or finite clamped target; rejects unseekable `NaN`-duration streams).
 * - Races `seeked`, `error`, and `AbortSignal` against `timeoutMs` (`1_500 ms` default) and cleans up
 *   100% of `removeEventListener` + `clearTimeout` in `finally`.
 */
export async function seekVideoFrameSafely(
  video: HTMLVideoElement,
  timeSec: number,
  opts?: VideoFrameGuardOptions
): Promise<void> {
  if (opts?.signal?.aborted) {
    throw createAbortError();
  }

  if (!video || video.error != null || !(video.videoWidth > 0) || !(video.videoHeight > 0)) {
    throw new MediaAudioVideoError(
      'VIDEO_INVALID',
      'intakeErrVideoInvalid',
      'Cannot seek video: active media error or zero video dimensions.'
    );
  }

  const timeoutMs =
    typeof opts?.timeoutMs === 'number' && opts.timeoutMs > 0
      ? opts.timeoutMs
      : DEFAULT_VIDEO_SEEK_TIMEOUT_MS;

  const requestedSec = Number.isFinite(timeSec) ? Math.max(0, timeSec) : 0;
  let safeTargetSec = requestedSec;

  if (Number.isFinite(video.duration) && video.duration > 0) {
    safeTargetSec = Math.max(0, Math.min(requestedSec, Math.max(0, video.duration - 0.001)));
  } else if (Number.isNaN(video.duration)) {
    let seekableEnd = NaN;
    let seekableStart = 0;
    try {
      if (video.seekable && video.seekable.length > 0) {
        seekableStart = video.seekable.start(0);
        seekableEnd = video.seekable.end(video.seekable.length - 1);
      }
    } catch {
      seekableEnd = NaN;
    }
    if (Number.isFinite(seekableEnd) && seekableEnd > 0) {
      const lo = Number.isFinite(seekableStart) ? Math.max(0, seekableStart) : 0;
      safeTargetSec = Math.max(lo, Math.min(requestedSec, Math.max(lo, seekableEnd - 0.001)));
    } else {
      throw new MediaAudioVideoError(
        'VIDEO_INVALID',
        'intakeErrVideoInvalid',
        'Video stream duration is NaN and exposes no seekable range.'
      );
    }
  } else {
    // `video.duration === Infinity` (e.g., MediaRecorder WebM without cue duration header)
    let clampedBySeekable = false;
    try {
      if (video.seekable && video.seekable.length > 0) {
        const start = video.seekable.start(0);
        const end = video.seekable.end(video.seekable.length - 1);
        if (Number.isFinite(end) && end > 0) {
          const lo = Number.isFinite(start) ? Math.max(0, start) : 0;
          safeTargetSec = Math.max(lo, Math.min(requestedSec, Math.max(lo, end - 0.001)));
          clampedBySeekable = true;
        }
      }
    } catch {
      clampedBySeekable = false;
    }
    if (!clampedBySeekable) {
      safeTargetSec = Math.max(0, Math.min(300, requestedSec));
    }
  }

  // Fast-path when already positioned on the exact decoded frame without an active seek
  if (
    typeof video.readyState === 'number' &&
    video.readyState >= 2 &&
    !video.seeking &&
    Math.abs((video.currentTime || 0) - safeTargetSec) < 1e-5
  ) {
    return;
  }

  let onSeeked: (() => void) | null = null;
  let onError: (() => void) | null = null;
  let onAbort: (() => void) | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;

  try {
    await new Promise<void>((resolve, reject) => {
      let settled = false;

      onSeeked = () => {
        if (settled) return;
        settled = true;
        if (video.error != null || !(video.videoWidth > 0) || !(video.videoHeight > 0)) {
          reject(
            new MediaAudioVideoError(
              'VIDEO_INVALID',
              'intakeErrVideoInvalid',
              'Video frame became invalid after seek.'
            )
          );
          return;
        }
        resolve();
      };

      onError = () => {
        if (settled) return;
        settled = true;
        reject(
          new MediaAudioVideoError(
            'VIDEO_INVALID',
            'intakeErrVideoInvalid',
            'Video decoder emitted an error while seeking.'
          )
        );
      };

      onAbort = () => {
        if (settled) return;
        settled = true;
        reject(createAbortError());
      };

      video.addEventListener('seeked', onSeeked);
      video.addEventListener('error', onError);

      if (opts?.signal) {
        if (opts.signal.aborted) {
          settled = true;
          reject(createAbortError());
          return;
        }
        opts.signal.addEventListener('abort', onAbort, { once: true });
      }

      timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        reject(
          new MediaAudioVideoError(
            'SEEK_TIMEOUT',
            'intakeErrVideoInvalid',
            `Seeking video frame at ${safeTargetSec.toFixed(3)}s timed out after ${timeoutMs}ms.`
          )
        );
      }, timeoutMs);

      try {
        video.currentTime = safeTargetSec;
      } catch (err) {
        if (!settled) {
          settled = true;
          reject(
            new MediaAudioVideoError(
              'VIDEO_INVALID',
              'intakeErrVideoInvalid',
              err instanceof Error ? err.message : 'Failed to assign video.currentTime.'
            )
          );
        }
      }
    });
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
    if (onSeeked) {
      video.removeEventListener('seeked', onSeeked);
    }
    if (onError) {
      video.removeEventListener('error', onError);
    }
    if (opts?.signal && onAbort) {
      opts.signal.removeEventListener('abort', onAbort);
    }
  }
}

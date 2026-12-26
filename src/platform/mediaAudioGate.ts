/**
 * Gate-3 Unified Audio Intake & PCM Hygiene Gate (`src/platform/mediaAudioGate.ts`).
 * - Magic-byte-first audio validation (`WAV`, `MP3`, `OGG`, `WebM`, `MP4/M4A`, `FLAC`, `AAC`)
 *   via `canonicalMediaMime.ts`, rejecting `0 B`, `> 50 MB`, markup XSS, and video containers.
 * - Full-precision `8/16/24/32-bit` PCM, `32/64-bit` Float, and `WAVE_FORMAT_EXTENSIBLE` WAV decode
 *   with `NaN`/`±Infinity` scrubbing & `[-1, 1]` clamping.
 * - Legacy local mocap video seek logic has been removed completely.
 */

import {
  sniffCanonicalMediaMime,
  type CanonicalMediaRejectReason,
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

export const DEFAULT_MAX_AUDIO_BLOB_BYTES = 50 * 1024 * 1024; // 50 MiB
export const DEFAULT_MAX_AUDIO_DURATION_SEC = 300; // 5 minutes
export const DEFAULT_AUDIO_DECODE_TIMEOUT_MS = 10_000; // 10 seconds

const HEADER_PROBE_SLICE_BYTES = 65_536;

export type MediaAudioErrorCode =
  | 'EMPTY_FILE'
  | 'FILE_TOO_LARGE'
  | 'UNSAFE_MARKUP'
  | 'UNSUPPORTED_FORMAT'
  | 'UNSUPPORTED_BRAND'
  | 'CORRUPT_DECODE'
  | 'AUDIO_TOO_LONG'
  | 'DECODE_TIMEOUT'
  | 'ABORTED';

const KNOWN_AUDIO_TRANSLATION_KEYS = new Set<TranslationKey>([
  'intakeErrEmptyFile',
  'intakeErrUnsupportedFormat',
  'intakeErrUnsupportedBrand',
  'intakeErrFileTooLarge',
  'intakeErrUnsafeMarkup',
  'intakeErrCorruptDecode',
  'intakeErrAudioTooLong',
  'micErrPermissionDenied',
  'micErrNotFound',
  'micErrBusy',
]);

export class MediaAudioError extends Error {
  public readonly code: MediaAudioErrorCode | string;
  public readonly translationKey: TranslationKey;
  public readonly details?: Readonly<Record<string, unknown>>;

  constructor(
    code: MediaAudioErrorCode | string,
    translationKey: TranslationKey,
    message?: string,
    details?: Readonly<Record<string, unknown>>
  ) {
    super(message ?? `Audio intake rejected (${code})`);
    this.name = 'MediaAudioError';
    this.code = code;
    this.translationKey = translationKey;
    this.details = details;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export function isMediaAudioAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  if (err instanceof MediaAudioError && err.code === 'ABORTED') return true;
  const name = (err as { name?: unknown }).name;
  const code = (err as { code?: unknown }).code;
  return name === 'AbortError' || code === 'ABORTED' || code === 'ABORT_ERR';
}

function createAbortError(message = 'Audio operation was aborted.'): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException(message, 'AbortError');
  }
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

export function audioErrorToTranslationKey(err: unknown): TranslationKey {
  if (err instanceof MediaAudioError) return err.translationKey;
  if (err && typeof err === 'object') {
    const maybeKey = (err as { translationKey?: unknown }).translationKey;
    if (
      typeof maybeKey === 'string' &&
      KNOWN_AUDIO_TRANSLATION_KEYS.has(maybeKey as TranslationKey)
    ) {
      return maybeKey as TranslationKey;
    }
    const errName = String((err as { name?: unknown }).name ?? '').trim();
    if (
      errName === 'NotAllowedError' ||
      errName === 'PermissionDeniedError' ||
      errName === 'SecurityError'
    ) {
      return 'micErrPermissionDenied';
    }
    if (
      errName === 'NotFoundError' ||
      errName === 'DevicesNotFoundError' ||
      errName === 'OverconstrainedError'
    ) {
      return 'micErrNotFound';
    }
    if (errName === 'NotReadableError' || errName === 'TrackStartError') {
      return 'micErrBusy';
    }
  }
  return 'intakeErrCorruptDecode';
}

function mapRejectReasonToError(
  reason: CanonicalMediaRejectReason,
  detectedBrand?: string
): MediaAudioError {
  switch (reason) {
    case 'empty_payload':
      return new MediaAudioError('EMPTY_FILE', 'intakeErrEmptyFile', 'Audio file is empty.');
    case 'forbidden_markup_signature':
      return new MediaAudioError(
        'UNSAFE_MARKUP',
        'intakeErrUnsafeMarkup',
        'Markup or script payload blocked by magic-byte gate.'
      );
    case 'unsupported_ftyp_brand':
      return new MediaAudioError(
        'UNSUPPORTED_BRAND',
        'intakeErrUnsupportedBrand',
        `Unsupported container brand (${detectedBrand ?? 'unknown'}).`,
        detectedBrand ? { detectedBrand } : undefined
      );
    case 'video_not_allowed_in_vault':
    case 'unknown_media_signature':
    case 'invalid_image_header':
    case 'dimensions_exceeded':
    default:
      return new MediaAudioError(
        'UNSUPPORTED_FORMAT',
        'intakeErrUnsupportedFormat',
        `Unsupported audio media signature (${reason}).`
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

  throw new MediaAudioError(
    'CORRUPT_DECODE',
    'intakeErrCorruptDecode',
    'Blob byte reader is unavailable in this environment.'
  );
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
    throw new MediaAudioError('EMPTY_FILE', 'intakeErrEmptyFile', 'Audio file is 0 bytes.');
  }

  const maxBytes =
    typeof opts?.maxBytes === 'number' && opts.maxBytes > 0
      ? Math.floor(opts.maxBytes)
      : DEFAULT_MAX_AUDIO_BLOB_BYTES;

  if (fileOrBlob.size > maxBytes) {
    throw new MediaAudioError(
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

  const res = sniffCanonicalMediaMime(headerBytes, fileOrBlob.type);
  if (!res.ok) {
    throw mapRejectReasonToError(res.reason, res.detectedBrand);
  }

  if (res.kind !== 'audio' || !VALIDATED_AUDIO_MIME_SET.has(res.mime)) {
    throw new MediaAudioError(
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

export interface SanitizedPcmResult {
  samples: Float32Array;
  hadNonFinite: boolean;
  peakAbs: number;
}

export function sanitizePcmFloat32Samples(samples: Float32Array): SanitizedPcmResult {
  if (!(samples instanceof Float32Array)) {
    return { samples: new Float32Array(0), hadNonFinite: false, peakAbs: 0 };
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
    if (clamped !== v) samples[i] = clamped;
    const abs = Math.abs(clamped);
    if (abs > peakAbs) peakAbs = abs;
  }

  return { samples, hadNonFinite, peakAbs };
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
        if (sz >= 40 && payloadStart + 26 <= buf.byteLength) {
          audioFormat = view.getUint16(payloadStart + 24, true);
          const validBits = view.getUint16(payloadStart + 18, true);
          if (bitsPerSample === 0 && validBits > 0) bitsPerSample = validBits;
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
    if (paddedStep <= 0 || offset + paddedStep > buf.byteLength) break;
    offset += paddedStep;
  }

  if (!foundFmt || dataOffset < 0 || dataSize <= 0) return null;
  if (!Number.isFinite(sampleRate) || sampleRate < 4_000 || sampleRate > 384_000) return null;
  if (numChannels < 1 || numChannels > 16) return null;

  const isPcmInt =
    audioFormat === 1 &&
    (bitsPerSample === 8 || bitsPerSample === 16 || bitsPerSample === 24 || bitsPerSample === 32);
  const isIeeeFloat = audioFormat === 3 && (bitsPerSample === 32 || bitsPerSample === 64);
  if (!isPcmInt && !isIeeeFloat) return null;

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
    throw new MediaAudioError(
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
      if (bitsPerSample === 16) return view.getInt16(bytePos, true) / 32768;
      if (bitsPerSample === 24) {
        const b0 = view.getUint8(bytePos);
        const b1 = view.getUint8(bytePos + 1);
        const b2 = view.getUint8(bytePos + 2);
        const signed24 = ((b0 | (b1 << 8) | (b2 << 16)) << 8) >> 8;
        return signed24 / 8388608;
      }
      if (bitsPerSample === 32) return view.getInt32(bytePos, true) / 2147483648;
      return (view.getUint8(bytePos) - 128) / 128;
    }
    return bitsPerSample === 64 ? view.getFloat64(bytePos, true) : view.getFloat32(bytePos, true);
  };

  for (let i = 0; i < frameCount; i++) {
    const basePos = dataOffset + i * frameStride;
    let sum = 0;
    for (let c = 0; c < numChannels; c++) {
      const s = readSample(basePos + c * bytesPerSample);
      if (c < outChannelCount) channels[c][i] = s;
      sum += Number.isFinite(s) ? s : 0;
    }
    if (outChannelCount > 1) mono[i] = sum / numChannels;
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
  if (signal?.aborted) throw createAbortError();
  let timer: ReturnType<typeof setTimeout> | null = null;
  let onAbort: (() => void) | null = null;

  const raceGuards = new Promise<never>((_, reject) => {
    if (signal) {
      onAbort = () => reject(createAbortError());
      signal.addEventListener('abort', onAbort, { once: true });
    }
    if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
      timer = setTimeout(() => reject(timeoutErrorFactory()), timeoutMs);
    }
  });

  try {
    return await Promise.race([work(), raceGuards]);
  } finally {
    if (timer !== null) clearTimeout(timer);
    if (signal && onAbort) signal.removeEventListener('abort', onAbort);
  }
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
  sampleRate: number;
  durationSec: number;
  numberOfChannels: number;
  mime: ValidatedAudioMime;
  hadNonFinite: boolean;
  peakAbs: number;
}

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
      new MediaAudioError(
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
      return {
        pcm: wavDecoded.pcm,
        channels: wavDecoded.channels,
        sampleRate: wavDecoded.sampleRate,
        durationSec: wavDecoded.durationSec,
        numberOfChannels: wavDecoded.numberOfChannels,
        mime: header.mime,
        hadNonFinite: wavDecoded.hadNonFinite,
        peakAbs: wavDecoded.peakAbs,
      };
    }
  }

  throw new MediaAudioError(
    'CORRUPT_DECODE',
    'intakeErrCorruptDecode',
    'Audio decoder is unavailable or WAV structure is damaged.'
  );
}

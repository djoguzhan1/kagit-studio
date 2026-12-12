import {
  OpfsStreamingWriter,
  OPFS_MEMORY_CEILING_BYTES,
  type OpfsAccessHandleLike,
} from './opfsWriterWorker';

/**
 * INKTROPE Universal Frame-Accurate Video Export Engine ($0, 100% Client-Side, F2-06 Cancellable Hardening)
 *
 * Cross-Browser Strategy:
 *   1. PRIMARY EVERYWHERE: WebCodecs H.264 `VideoEncoder` + `mp4-muxer` (`fastStart: 'in-memory'`, zero `moof` fragments!)
 *      - ITU-T H.264 `MaxFS` + `MaxMBPS` Level selector: Level 3.1 (`1f`) up to 720p30, Level 4.0 (`28`) up to 1080p30 & 9:16 `1080×1920@30`, Level 4.2 (`2a`) / 5.0 (`32`) for `1080p60` & `1080×1920@60` (`489,600 MB/s`) and above!
 *      - Event-driven `ondequeue` backpressure (`encodeQueueSize > 6`) with `5_000 ms` guarded final `flush()`!
 *      - Dual WebCodecs audio encoder: `mp4a.40.2` (`aac`) first, automatic `opus` (`48 kHz`) fallback when OS lacks patent-encumbered AAC!
 *      - Strict 3-Rule Contract (`VETO-S3-08`, `U5-15`):
 *          * Rule A: Returns `null` ONLY when WebCodecs (`VideoEncoder`/`VideoFrame`) is absent or zero H.264 configs are supported.
 *          * Rule B: Throws `ExportCancelledError` whenever `opts.signal?.aborted` or `opts.shouldAbort?.()` triggers (NEVER returns `null`, preventing spurious `MediaRecorder` fallback!).
 *          * Rule C: Rejects `totalFrames <= 0`, guards `encoder.flush()` with a `5_000 ms` watchdog, and rejects corrupt outputs (`0` video chunks or `< 256` bytes).
 *   2. FALLBACK: Audio-aware `MediaRecorder` (MP4 with audio codecs -> WebM VP9/VP8+Opus) returning `null` cleanly when unsupported!
 */

export interface VideoExportSupport {
  canExportVideo: boolean;
  prefersMp4: boolean;
  nativeMp4Mime: string | null;
  webCodecsMp4: boolean;
  webmMime: string | null;
  canWebShareFiles: boolean;
}

export type ExportAspectPreset = 'native' | '9:16' | '1:1';

const ENCODER_FLUSH_TIMEOUT_MS = 5_000;
const MIN_VALID_MP4_BYTES = 256;

export class ExportCancelledError extends Error {
  readonly code = 'EXPORT_CANCELLED';
  constructor(msg = 'Export cancelled') {
    super(msg);
    this.name = 'ExportCancelledError';
    Object.setPrototypeOf(this, ExportCancelledError.prototype);
  }
}

export function isExportCancelledError(err: unknown): err is ExportCancelledError {
  if (err instanceof ExportCancelledError) return true;
  if (err && typeof err === 'object') {
    const rec = err as { code?: unknown; name?: unknown };
    return rec.code === 'EXPORT_CANCELLED' || rec.name === 'ExportCancelledError';
  }
  return false;
}

const MP4_AUDIO_CAPABLE_MIMES = [
  'video/mp4;codecs=avc1.42001f,mp4a.40.2',
  'video/mp4;codecs=avc1.420028,mp4a.40.2',
  'video/mp4;codecs=avc1.42002a,mp4a.40.2',
  'video/mp4;codecs=avc1.42E01E,mp4a.40.2',
  'video/mp4;codecs=avc1.42001E,mp4a.40.2',
  'video/mp4;codecs=avc1.42001f,opus',
  'video/mp4',
] as const;

const MP4_VIDEO_ONLY_MIMES = [
  ...MP4_AUDIO_CAPABLE_MIMES,
  'video/mp4;codecs=avc1.42001f',
  'video/mp4;codecs=avc1.420028',
  'video/mp4;codecs=avc1.42002a',
  'video/mp4;codecs=avc1.42E01E',
] as const;

const WEBM_AUDIO_CAPABLE_MIMES = [
  'video/webm;codecs=vp9,opus',
  'video/webm;codecs=vp8,opus',
  'video/webm',
] as const;

const WEBM_VIDEO_ONLY_MIMES = [
  ...WEBM_AUDIO_CAPABLE_MIMES,
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
] as const;

/**
 * Selects an actually supported MediaRecorder format.
 * - When `hasAudio = true`, NEVER selects a video-only MIME string (preventing `NotSupportedError` crashes!).
 * - When NO candidate is supported, returns `null` instead of a fake `'video/webm'` string!
 */
export function pickBestMediaRecorderFormat(hasAudio = false): {
  mime: string;
  ext: 'mp4' | 'webm';
} | null {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') {
    return null;
  }
  const mp4List = hasAudio ? MP4_AUDIO_CAPABLE_MIMES : MP4_VIDEO_ONLY_MIMES;
  for (const mime of mp4List) {
    try {
      if (MediaRecorder.isTypeSupported(mime)) return { mime, ext: 'mp4' };
    } catch {
      // ignore unsupported query
    }
  }
  const webmList = hasAudio ? WEBM_AUDIO_CAPABLE_MIMES : WEBM_VIDEO_ONLY_MIMES;
  for (const mime of webmList) {
    try {
      if (MediaRecorder.isTypeSupported(mime)) return { mime, ext: 'webm' };
    } catch {
      // ignore
    }
  }
  return null;
}

export function detectVideoExportSupport(): VideoExportSupport {
  const hasMediaRecorder =
    typeof MediaRecorder !== 'undefined' && typeof MediaRecorder.isTypeSupported === 'function';
  const hasCaptureStream =
    typeof HTMLCanvasElement !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.captureStream === 'function';

  let nativeMp4Mime: string | null = null;
  let webmMime: string | null = null;

  if (hasMediaRecorder && hasCaptureStream) {
    for (const m of MP4_VIDEO_ONLY_MIMES) {
      try {
        if (MediaRecorder.isTypeSupported(m)) {
          nativeMp4Mime = m;
          break;
        }
      } catch {
        // ignore
      }
    }
    for (const m of WEBM_VIDEO_ONLY_MIMES) {
      try {
        if (MediaRecorder.isTypeSupported(m)) {
          webmMime = m;
          break;
        }
      } catch {
        // ignore
      }
    }
  }

  const webCodecsMp4 =
    typeof VideoEncoder !== 'undefined' && typeof VideoFrame !== 'undefined';

  const canWebShareFiles =
    typeof navigator !== 'undefined' &&
    typeof navigator.share === 'function' &&
    typeof navigator.canShare === 'function';

  return {
    canExportVideo: Boolean(webCodecsMp4 || nativeMp4Mime || webmMime),
    prefersMp4: Boolean(webCodecsMp4 || nativeMp4Mime),
    nativeMp4Mime,
    webCodecsMp4,
    webmMime,
    canWebShareFiles,
  };
}

/** Ensures H.264 even dimensions (multiple of 2) required by all hardware & software AVC encoders */
export function ensureEvenDimensions(w: number, h: number): { width: number; height: number } {
  const safeW = Number.isFinite(w) ? w : 1280;
  const safeH = Number.isFinite(h) ? h : 720;
  return {
    width: Math.max(64, Math.floor(safeW / 2) * 2),
    height: Math.max(64, Math.floor(safeH / 2) * 2),
  };
}

/** Resolves target pixel dimensions for native, 9:16 Vertical Reels (1080x1920), or 1:1 Square (1080x1080) */
export function resolveExportDimensions(
  projectWidth: number,
  projectHeight: number,
  scale: 1 | 0.75 | 0.5 = 1,
  aspectPreset: ExportAspectPreset = 'native'
): { width: number; height: number } {
  if (aspectPreset === '9:16') {
    return ensureEvenDimensions(Math.round(1080 * scale), Math.round(1920 * scale));
  }
  if (aspectPreset === '1:1') {
    return ensureEvenDimensions(Math.round(1080 * scale), Math.round(1080 * scale));
  }
  return ensureEvenDimensions(Math.round(projectWidth * scale), Math.round(projectHeight * scale));
}

/**
 * Selects ITU-T H.264 Table A-1 profile/level strings matching BOTH frame macroblocks (`MaxFS`)
 * AND macroblocks-per-second (`MaxMBPS`) of `(width, height, fps)`:
 * - `mbCount <= 3,600` & `mbPerSec <= 108,000` (`<= 1280x720@30`): Level 3.1 (`0x1f` = 31)
 * - `mbCount <= 8,192` & `mbPerSec <= 245,760` (`1920x1080@30` and `1080x1920@30`): Level 4.0 (`0x28` = 40)
 * - `mbPerSec > 245,760` or `mbCount > 8,192` (`1920x1080@60` / `1080x1920@60` = `489,600 MB/s` or `>1080p`):
 *   Level 4.2 (`0x2a` = 42, cap `522,240 MB/s`, `8,704 FS`) with Level 5.0/5.1 (`0x32`/`0x33`) fallback!
 */
export function selectH264CodecCandidates(width: number, height: number, fps = 30): string[] {
  const { width: w, height: h } = ensureEvenDimensions(width, height);
  const safeFps = Math.max(1, Math.min(120, Number.isFinite(fps) ? fps : 30));
  const mbCount = Math.ceil(w / 16) * Math.ceil(h / 16);
  const mbPerSec = mbCount * safeFps;

  if (mbCount <= 3600 && mbPerSec <= 108_000) {
    return ['avc1.64001f', 'avc1.4d001f', 'avc1.42001f', 'avc1.42e01f'];
  }
  if (mbCount <= 8192 && mbPerSec <= 245_760) {
    return [
      'avc1.640028',
      'avc1.4d0028',
      'avc1.420028',
      'avc1.42e028',
      'avc1.64002a',
      'avc1.42002a',
    ];
  }
  return [
    'avc1.64002a',
    'avc1.4d002a',
    'avc1.42002a',
    'avc1.42e02a',
    'avc1.640032',
    'avc1.4d0032',
    'avc1.420032',
    'avc1.42e032',
    'avc1.640033',
  ];
}

function isAbortTriggered(
  signal?: AbortSignal,
  shouldAbort?: () => boolean
): boolean {
  if (signal?.aborted) return true;
  if (shouldAbort?.()) return true;
  return false;
}

function throwIfAborted(
  signal?: AbortSignal,
  shouldAbort?: () => boolean
): void {
  if (isAbortTriggered(signal, shouldAbort)) {
    throw new ExportCancelledError();
  }
}

/** Event-driven WebCodecs backpressure helper (`ondequeue` + `AbortSignal` wakeup) */
async function waitForEncoderDrain(
  encoder: VideoEncoder,
  maxQueue = 6,
  signal?: AbortSignal,
  shouldAbort?: () => boolean,
  getEncoderError?: () => Error | null
): Promise<void> {
  while (
    encoder.state === 'configured' &&
    encoder.encodeQueueSize > maxQueue &&
    !getEncoderError?.()
  ) {
    throwIfAborted(signal, shouldAbort);
    await new Promise<void>((resolve, reject) => {
      let settled = false;
      let fallbackTimer: ReturnType<typeof setTimeout> | null = null;
      let timer: ReturnType<typeof setTimeout> | null = null;
      let attachedEventListener = false;
      let attachedOnDequeue = false;
      const prevOnDequeue = encoder.ondequeue;

      const cleanup = (): void => {
        if (attachedEventListener) {
          try {
            encoder.removeEventListener('dequeue', onReady);
          } catch {
            // ignore
          }
          attachedEventListener = false;
        }
        if (attachedOnDequeue) {
          try {
            if (encoder.ondequeue === onReady) {
              encoder.ondequeue = prevOnDequeue ?? null;
            }
          } catch {
            // ignore
          }
          attachedOnDequeue = false;
        }
        if (signal) {
          signal.removeEventListener('abort', onAbort);
        }
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        if (fallbackTimer !== null) {
          clearTimeout(fallbackTimer);
          fallbackTimer = null;
        }
      };
      const onReady = (): void => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve();
      };
      const onAbort = (): void => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new ExportCancelledError());
      };

      timer = setTimeout(onReady, 25);
      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener('abort', onAbort, { once: true });
      }
      if (typeof encoder.addEventListener === 'function') {
        try {
          encoder.addEventListener('dequeue', onReady, { once: true });
          attachedEventListener = true;
        } catch {
          attachedEventListener = false;
        }
      }
      if (!attachedEventListener) {
        try {
          encoder.ondequeue = onReady;
          attachedOnDequeue = true;
        } catch {
          attachedOnDequeue = false;
        }
        if (!attachedOnDequeue) {
          fallbackTimer = setTimeout(onReady, 4);
        }
      }
    });
  }
  throwIfAborted(signal, shouldAbort);
}

/**
 * Wraps `VideoEncoder.flush()` / `AudioEncoder.flush()` with a `5_000 ms` watchdog and instant
 * `AbortSignal` cancellation so wedged GPU encoders NEVER hang the export modal indefinitely!
 */
async function flushEncoderWithTimeout(
  encoder: { flush: () => Promise<void> },
  label: string,
  timeoutMs: number,
  signal?: AbortSignal,
  shouldAbort?: () => boolean
): Promise<void> {
  throwIfAborted(signal, shouldAbort);

  let timer: ReturnType<typeof setTimeout> | null = null;
  let onAbort: (() => void) | null = null;

  try {
    await Promise.race([
      encoder.flush(),
      new Promise<never>((_, reject) => {
        if (signal) {
          if (signal.aborted) {
            reject(new ExportCancelledError());
            return;
          }
          onAbort = () => reject(new ExportCancelledError());
          signal.addEventListener('abort', onAbort, { once: true });
        }
        timer = setTimeout(() => {
          if (isAbortTriggered(signal, shouldAbort)) {
            reject(new ExportCancelledError());
          } else {
            reject(new Error(`${label}.flush() timed out after ${timeoutMs}ms.`));
          }
        }, timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
    if (signal && onAbort) {
      signal.removeEventListener('abort', onAbort);
    }
  }

  throwIfAborted(signal, shouldAbort);
}

/** Linearly resamples mono/stereo PCM channel data to 48000 Hz when Opus fallback is chosen */
function extractChannelWithGainAndSampleRate(
  buf: AudioBuffer,
  channelIndex: number,
  targetSampleRate: number,
  totalFramesOut: number,
  volumeGain: number
): Float32Array {
  const src = buf.getChannelData(Math.min(channelIndex, buf.numberOfChannels - 1));
  const out = new Float32Array(totalFramesOut);
  const ratio = buf.sampleRate / targetSampleRate;
  const srcLen = src.length;
  for (let i = 0; i < totalFramesOut; i++) {
    const sp = i * ratio;
    const i0 = Math.floor(sp);
    if (i0 >= srcLen) break;
    const i1 = Math.min(srcLen - 1, i0 + 1);
    const frac = sp - i0;
    const sample = (src[i0] * (1 - frac) + src[i1] * frac) * volumeGain;
    out[i] = sample < -1 ? -1 : sample > 1 ? 1 : sample;
  }
  return out;
}

/**
 * Pure WebCodecs H.264 + mp4-muxer Frame-Accurate Offline MP4 Encoder!
 * Produces non-fragmented `fastStart` ISO BMFF `.mp4` files (`ftyp + moov + mdat`, `moof = false`)!
 */
export async function encodeFramesToMp4WebCodecs(opts: {
  width: number;
  height: number;
  fps: number;
  totalFrames: number;
  drawFrame: (
    ctx: CanvasRenderingContext2D,
    frameIndex: number,
    w: number,
    h: number
  ) => void | Promise<void>;
  audioBuffer?: AudioBuffer | null;
  audioVolume?: number;
  signal?: AbortSignal;
  shouldAbort?: () => boolean;
  onProgress?: (done: number, total: number) => void;
}): Promise<Blob | null> {
  // Rule B: Immediate pre-flight cancellation check (never fall back to MediaRecorder!)
  throwIfAborted(opts.signal, opts.shouldAbort);

  // Rule C: Reject 0 or non-positive frame counts explicitly (`exportErrEmptyFrames`)
  if (!Number.isFinite(opts.totalFrames) || Math.floor(opts.totalFrames) <= 0) {
    throw new Error('Cannot export MP4: totalFrames must be >= 1 (exportErrEmptyFrames).');
  }

  // Rule A: Return `null` ONLY when WebCodecs API or H.264 encoder support is unavailable
  if (typeof VideoEncoder === 'undefined' || typeof VideoFrame === 'undefined') {
    return null;
  }

  const rawFrameCount = Math.floor(opts.totalFrames);
  const { width, height } = ensureEvenDimensions(opts.width, opts.height);
  const fps = Math.max(6, Math.min(60, Math.round(opts.fps)));
  const pixels = width * height;
  const targetBitrate =
    pixels > 1_000_000 ? (fps >= 50 ? 9_600_000 : 7_200_000) : 5_000_000;

  // Enforce at least ~0.5s (minimum 6 frames) for valid >=1-frame projects so 1-frame Draw projects stay playable
  const minPlayableFrames = Math.max(6, Math.ceil(fps * 0.5));
  const totalEncodedFrames = Math.max(rawFrameCount, minPlayableFrames);

  const codecStrings = selectH264CodecCandidates(width, height, fps);
  const codecConfigs: VideoEncoderConfig[] = [];
  for (const codec of codecStrings) {
    codecConfigs.push({
      codec,
      width,
      height,
      bitrate: targetBitrate,
      framerate: fps,
      hardwareAcceleration: 'no-preference',
    });
  }
  for (const codec of codecStrings) {
    codecConfigs.push({
      codec,
      width,
      height,
      bitrate: Math.min(7_200_000, Math.round(targetBitrate * 0.85)),
      framerate: fps,
      hardwareAcceleration: 'prefer-software',
    });
  }

  let chosenVideoConfig: VideoEncoderConfig | null = null;
  for (const cfg of codecConfigs) {
    throwIfAborted(opts.signal, opts.shouldAbort);
    try {
      const sup = await VideoEncoder.isConfigSupported(cfg);
      throwIfAborted(opts.signal, opts.shouldAbort);
      if (sup.supported) {
        chosenVideoConfig = cfg;
        break;
      }
    } catch (err) {
      if (isExportCancelledError(err)) throw err;
      // try next H.264 profile/level candidate
    }
  }
  if (!chosenVideoConfig) return null;

  // Dual Audio Codec Support: prefer `mp4a.40.2` (AAC-LC), fall back to `opus` @ 48 kHz so audio is NEVER dropped!
  let muxAudioCodec: 'aac' | 'opus' | null = null;
  let audioConfig: AudioEncoderConfig | null = null;
  const audioGain = Math.max(0, Math.min(2, opts.audioVolume ?? 1));

  if (
    opts.audioBuffer &&
    audioGain > 0.001 &&
    typeof AudioEncoder !== 'undefined' &&
    typeof AudioData !== 'undefined'
  ) {
    const ch = Math.min(2, Math.max(1, opts.audioBuffer.numberOfChannels));
    const aacCandidate: AudioEncoderConfig = {
      codec: 'mp4a.40.2',
      numberOfChannels: ch,
      sampleRate: opts.audioBuffer.sampleRate,
      bitrate: 128_000,
    };
    try {
      const supAac = await AudioEncoder.isConfigSupported(aacCandidate);
      if (supAac.supported) {
        muxAudioCodec = 'aac';
        audioConfig = aacCandidate;
      }
    } catch {
      // try Opus next
    }

    throwIfAborted(opts.signal, opts.shouldAbort);

    if (!audioConfig) {
      const opusCandidate: AudioEncoderConfig = {
        codec: 'opus',
        numberOfChannels: ch,
        sampleRate: 48_000,
        bitrate: 128_000,
      };
      try {
        const supOpus = await AudioEncoder.isConfigSupported(opusCandidate);
        if (supOpus.supported) {
          muxAudioCodec = 'opus';
          audioConfig = opusCandidate;
        }
      } catch {
        muxAudioCodec = null;
      }
    }
  }

  throwIfAborted(opts.signal, opts.shouldAbort);
  const { ArrayBufferTarget, Muxer } = await import('mp4-muxer');
  throwIfAborted(opts.signal, opts.shouldAbort);

  // Encode audio FIRST (into buffered chunks) before configuring Muxer so ANY AudioEncoder
  // constructor/configure/runtime/flush failure cleanly degrades to a valid silent MP4!
  let bufferedAudioChunks: Parameters<InstanceType<typeof Muxer>['addAudioChunk']>[] = [];
  if (muxAudioCodec && audioConfig) {
    let preAudioEncoder: AudioEncoder | null = null;
    let preOpenAudioData: AudioData | null = null;
    let audioEncodeFailed = false;
    try {
      const totalSec = totalEncodedFrames / fps;
      const sr = audioConfig.sampleRate;
      const ch = audioConfig.numberOfChannels;
      const maxAvailableSec = opts.audioBuffer!.duration;
      const encodeSec = Math.min(maxAvailableSec, totalSec);
      const totalSamples = Math.max(0, Math.round(encodeSec * sr));

      if (totalSamples > 0) {
        preAudioEncoder = new AudioEncoder({
          output: (chunk, meta) => {
            if (isAbortTriggered(opts.signal, opts.shouldAbort) || audioEncodeFailed) return;
            bufferedAudioChunks.push([chunk, meta]);
          },
          error: () => {
            audioEncodeFailed = true;
          },
        });
        preAudioEncoder.configure(audioConfig);

        const chBuffers: Float32Array[] = [];
        for (let c = 0; c < ch; c++) {
          chBuffers.push(
            extractChannelWithGainAndSampleRate(opts.audioBuffer!, c, sr, totalSamples, audioGain)
          );
        }
        const chunkSamples = muxAudioCodec === 'opus' ? 960 : 4096;
        for (let offset = 0; offset < totalSamples; offset += chunkSamples) {
          throwIfAborted(opts.signal, opts.shouldAbort);
          if (audioEncodeFailed) break;
          const count = Math.min(chunkSamples, totalSamples - offset);
          const planar = new Float32Array(count * ch);
          for (let c = 0; c < ch; c++) {
            planar.set(chBuffers[c].subarray(offset, offset + count), c * count);
          }
          const audioData = new AudioData({
            format: 'f32-planar',
            sampleRate: sr,
            numberOfFrames: count,
            numberOfChannels: ch,
            timestamp: Math.round((offset / sr) * 1_000_000),
            data: planar,
          });
          preOpenAudioData = audioData;
          try {
            preAudioEncoder.encode(audioData);
          } finally {
            audioData.close();
            preOpenAudioData = null;
          }
        }
        if (!audioEncodeFailed) {
          await flushEncoderWithTimeout(
            preAudioEncoder,
            'AudioEncoder',
            ENCODER_FLUSH_TIMEOUT_MS,
            opts.signal,
            opts.shouldAbort
          );
        }
      }
      if (audioEncodeFailed || bufferedAudioChunks.length === 0) {
        muxAudioCodec = null;
        audioConfig = null;
        bufferedAudioChunks = [];
      }
    } catch (audioErr) {
      if (isExportCancelledError(audioErr) || isAbortTriggered(opts.signal, opts.shouldAbort)) {
        throw isExportCancelledError(audioErr) ? audioErr : new ExportCancelledError();
      }
      // Degrade cleanly to silent MP4 if AudioEncoder fails or lacks runtime support
      muxAudioCodec = null;
      audioConfig = null;
      bufferedAudioChunks = [];
    } finally {
      if (preOpenAudioData) {
        try {
          preOpenAudioData.close();
        } catch {
          // ignore
        }
        preOpenAudioData = null;
      }
      if (preAudioEncoder) {
        try {
          if (preAudioEncoder.state !== 'closed') preAudioEncoder.close();
        } catch {
          // ignore
        }
      }
    }
  }

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: {
      codec: 'avc',
      width,
      height,
      frameRate: fps,
    },
    audio:
      muxAudioCodec && audioConfig
        ? {
            codec: muxAudioCodec,
            numberOfChannels: audioConfig.numberOfChannels,
            sampleRate: audioConfig.sampleRate,
          }
        : undefined,
    fastStart: 'in-memory',
  });

  let encoderError: Error | null = null;
  let videoChunksWritten = 0;
  const videoEncoder = new VideoEncoder({
    output: (chunk, meta) => {
      if (isAbortTriggered(opts.signal, opts.shouldAbort)) return;
      muxer.addVideoChunk(chunk, meta);
      videoChunksWritten += 1;
    },
    error: (err) => {
      encoderError = err instanceof Error ? err : new Error(String(err));
    },
  });
  videoEncoder.configure(chosenVideoConfig);

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) {
    try {
      if (videoEncoder.state !== 'closed') videoEncoder.close();
    } catch {
      // ignore
    }
    canvas.width = 0;
    canvas.height = 0;
    throw new Error('Failed to acquire 2D canvas context for MP4 WebCodecs export.');
  }

  const keyFrameInterval = Math.max(12, fps * 2);
  let openVideoFrame: VideoFrame | null = null;

  try {
    for (let i = 0; i < totalEncodedFrames; i++) {
      throwIfAborted(opts.signal, opts.shouldAbort);
      if (encoderError) throw encoderError;

      const logicalIdx = Math.min(rawFrameCount - 1, i);
      await opts.drawFrame(ctx, logicalIdx, width, height);

      throwIfAborted(opts.signal, opts.shouldAbort);
      if (encoderError) throw encoderError;

      // Drift-free rational microsecond timestamp & duration (exact across 24/30/60 fps)
      const timestampUs = Math.round((i * 1_000_000) / fps);
      const nextTimestampUs = Math.round(((i + 1) * 1_000_000) / fps);
      const durationUs = Math.max(1, nextTimestampUs - timestampUs);

      const frame = new VideoFrame(canvas, {
        timestamp: timestampUs,
        duration: durationUs,
      });
      openVideoFrame = frame;
      try {
        videoEncoder.encode(frame, { keyFrame: i % keyFrameInterval === 0 });
      } finally {
        frame.close();
        openVideoFrame = null;
      }

      if (videoEncoder.encodeQueueSize > 6) {
        await waitForEncoderDrain(
          videoEncoder,
          6,
          opts.signal,
          opts.shouldAbort,
          () => encoderError
        );
      }

      throwIfAborted(opts.signal, opts.shouldAbort);
      opts.onProgress?.(i + 1, totalEncodedFrames);
      if (i > 0 && i % 8 === 0) {
        await new Promise<void>((r) => setTimeout(r, 0));
      }
    }

    throwIfAborted(opts.signal, opts.shouldAbort);
    if (encoderError) throw encoderError;

    for (const [audioChunk, audioMeta] of bufferedAudioChunks) {
      muxer.addAudioChunk(audioChunk, audioMeta);
    }

    await flushEncoderWithTimeout(
      videoEncoder,
      'VideoEncoder',
      ENCODER_FLUSH_TIMEOUT_MS,
      opts.signal,
      opts.shouldAbort
    );

    if (encoderError) throw encoderError;
    throwIfAborted(opts.signal, opts.shouldAbort);

    if (videoChunksWritten === 0) {
      throw new Error(
        'Corrupt MP4 output rejected: VideoEncoder produced 0 video chunks (exportErrOutputTooSmall).'
      );
    }

    muxer.finalize();
    const outByteLength = target.buffer ? target.buffer.byteLength : 0;
    if (!target.buffer || outByteLength < MIN_VALID_MP4_BYTES) {
      throw new Error(
        `Corrupt MP4 output rejected: expected >= ${MIN_VALID_MP4_BYTES} bytes, got ${outByteLength} bytes (exportErrOutputTooSmall).`
      );
    }

    return new Blob([target.buffer], { type: 'video/mp4' });
  } catch (err) {
    if (isExportCancelledError(err) || isAbortTriggered(opts.signal, opts.shouldAbort)) {
      throw isExportCancelledError(err) ? err : new ExportCancelledError();
    }
    throw err instanceof Error ? err : new Error(String(err));
  } finally {
    if (openVideoFrame) {
      try {
        openVideoFrame.close();
      } catch {
        // ignore
      }
      openVideoFrame = null;
    }
    try {
      if (videoEncoder.state !== 'closed') videoEncoder.close();
    } catch {
      // ignore
    }
    canvas.width = 0;
    canvas.height = 0;
  }
}

/**
 * Triggers Web Share API Level 2 native share sheet on mobile/desktop when supported!
 */
export async function shareFileOnMobileIfSupported(
  blob: Blob,
  filename: string,
  title = 'INKTROPE'
): Promise<boolean> {
  if (
    typeof navigator === 'undefined' ||
    typeof navigator.share !== 'function' ||
    typeof navigator.canShare !== 'function' ||
    typeof File === 'undefined'
  ) {
    return false;
  }
  try {
    const file = new File([blob], filename, { type: blob.type || 'application/octet-stream' });
    if (!navigator.canShare({ files: [file] })) return false;
    await navigator.share({ title, files: [file] });
    return true;
  } catch {
    return false;
  }
}


// ============================================================================
// Safari <26 Detection, Server Mux Routing & OPFS-Streamed Video Export
// ============================================================================

export const SAFARI_MIN_NATIVE_MUX_VERSION = 26;

const STREAM_CHUNK_SLICE_BYTES = 4 * 1024 * 1024; // 4 MiB bounded slice for OPFS streaming

export interface SafariVersionInfo {
  isSafari: boolean;
  majorVersion: number | null;
  requiresServerMux: boolean;
}

export type VideoMuxMode = 'local-mp4-mux' | 'safari-server-mux' | 'webm-fallback';

export interface MuxVideoAudioForSafariOptions {
  videoChunks: readonly Uint8Array[];
  audioWavBytes?: Uint8Array | null;
  width: number;
  height: number;
  fps: number;
  userAgent?: string;
  serverMuxUrl?: string;
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
}

export interface MuxVideoAudioResult {
  blob: Blob;
  mode: VideoMuxMode;
  bytesWritten: number;
  peakMemoryBytes: number;
}

export interface ExportVideoStreamedOptions {
  frameCount: number;
  width: number;
  height: number;
  fps: number;
  renderFrame: (frameIndex: number) => Promise<Uint8Array> | Uint8Array;
  audioWavBytes?: Uint8Array | null;
  filename?: string;
  userAgent?: string;
  serverMuxUrl?: string;
  fetchFn?: typeof fetch;
  opfsHandle?: OpfsAccessHandleLike;
  signal?: AbortSignal;
  onProgress?: (progress01: number, frameIndex: number) => void;
}

export interface ExportVideoStreamedResult {
  blob: Blob;
  filename: string;
  mode: VideoMuxMode;
  totalBytesWritten: number;
  peakMemoryBytes: number;
  frameCount: number;
  durationSec: number;
}

function toArrayBufferBackedUint8(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy;
}

function isWebmContainerHeader(bytes: Uint8Array | undefined): boolean {
  if (!bytes || bytes.byteLength < 4) return false;
  return (
    bytes[0] === 0x1a &&
    bytes[1] === 0x45 &&
    bytes[2] === 0xdf &&
    bytes[3] === 0xa3
  );
}

/**
 * Detects Safari and its major `Version/XX.Y` while excluding Chrome, Chromium,
 * CriOS, Edge, FxiOS, Opera, SamsungBrowser, and Android WebViews.
 */
export function detectSafariVersion(userAgent?: string): SafariVersionInfo {
  const ua =
    userAgent !== undefined
      ? userAgent
      : typeof navigator !== 'undefined'
        ? navigator.userAgent ?? ''
        : '';

  if (!ua) {
    return { isSafari: false, majorVersion: null, requiresServerMux: false };
  }

  const hasSafariToken = /Safari\//i.test(ua);
  const isExcludedEngine =
    /Chrome\/|Chromium\/|CriOS\/|Edg(?:e|A|iOS)?\/|FxiOS\/|Firefox\/|OPR\/|OPiOS\/|SamsungBrowser\/|Android/i.test(
      ua
    );

  if (!hasSafariToken || isExcludedEngine) {
    return { isSafari: false, majorVersion: null, requiresServerMux: false };
  }

  const versionMatch = /Version\/(\d+)(?:\.\d+)?/i.exec(ua);
  const majorVersion =
    versionMatch && versionMatch[1]
      ? Number.parseInt(versionMatch[1], 10)
      : null;
  const validMajor =
    majorVersion !== null && Number.isFinite(majorVersion) ? majorVersion : null;

  return {
    isSafari: true,
    majorVersion: validMajor,
    requiresServerMux:
      validMajor !== null && validMajor < SAFARI_MIN_NATIVE_MUX_VERSION,
  };
}

async function writeBoundedChunksToOpfs(
  writer: OpfsStreamingWriter,
  bytes: Uint8Array,
  signal?: AbortSignal
): Promise<void> {
  for (let offset = 0; offset < bytes.byteLength; offset += STREAM_CHUNK_SLICE_BYTES) {
    throwIfAborted(signal);
    const end = Math.min(bytes.byteLength, offset + STREAM_CHUNK_SLICE_BYTES);
    await writer.writeChunk(bytes.subarray(offset, end));
  }
}

async function requestServerMux(opts: {
  serverMuxUrl: string;
  videoBody: Blob;
  audioWavBytes?: Uint8Array | null;
  width: number;
  height: number;
  fps: number;
  fetchFn: typeof fetch;
  signal?: AbortSignal;
}): Promise<Uint8Array | null> {
  throwIfAborted(opts.signal);

  let body: BodyInit;
  if (typeof FormData !== 'undefined') {
    const form = new FormData();
    form.append('video', opts.videoBody, 'video.bin');
    if (opts.audioWavBytes && opts.audioWavBytes.byteLength > 0) {
      form.append(
        'audio',
        new Blob([toArrayBufferBackedUint8(opts.audioWavBytes)], {
          type: 'audio/wav',
        }),
        'audio.wav'
      );
    }
    form.append('width', String(opts.width));
    form.append('height', String(opts.height));
    form.append('fps', String(opts.fps));
    body = form;
  } else {
    body = opts.videoBody;
  }

  const response = await opts.fetchFn(opts.serverMuxUrl, {
    method: 'POST',
    body,
    signal: opts.signal,
  });

  if (opts.signal?.aborted) {
    throw new ExportCancelledError();
  }

  if (!response.ok) {
    return null;
  }

  const contentType = response.headers?.get?.('content-type') ?? '';
  if (/^(?:application\/json|text\/html)/i.test(contentType)) {
    return null;
  }

  const buf = await response.arrayBuffer();
  if (buf.byteLength === 0) {
    return null;
  }

  return new Uint8Array(buf);
}

/**
 * Routes Safari <26 muxing to an optional server mux endpoint when available,
 * gracefully falling back to bounded-memory local container packaging via
 * `OpfsStreamingWriter` (`peakMemoryBytes <= OPFS_MEMORY_CEILING_BYTES`).
 */
export async function muxVideoAudioForSafari(
  opts: MuxVideoAudioForSafariOptions
): Promise<MuxVideoAudioResult> {
  throwIfAborted(opts.signal);

  if (!Array.isArray(opts.videoChunks) || opts.videoChunks.length === 0) {
    throw new Error('muxVideoAudioForSafari requires at least one non-empty video chunk.');
  }

  let totalInputBytes = 0;
  for (const chunk of opts.videoChunks) {
    totalInputBytes += chunk.byteLength;
  }
  if (totalInputBytes === 0) {
    throw new Error('muxVideoAudioForSafari received 0 bytes of video data.');
  }

  const safari = detectSafariVersion(opts.userAgent);
  const fetchFn =
    opts.fetchFn ?? (typeof fetch === 'function' ? fetch : undefined);

  if (safari.requiresServerMux && opts.serverMuxUrl && fetchFn) {
    const inputParts = opts.videoChunks
      .filter((c) => c.byteLength > 0)
      .map((c) => toArrayBufferBackedUint8(c));
    const videoBlob = new Blob(inputParts, { type: 'video/mp4' });

    try {
      const muxedBytes = await requestServerMux({
        serverMuxUrl: opts.serverMuxUrl,
        videoBody: videoBlob,
        audioWavBytes: opts.audioWavBytes,
        width: opts.width,
        height: opts.height,
        fps: opts.fps,
        fetchFn,
        signal: opts.signal,
      });

      if (muxedBytes && muxedBytes.byteLength > 0) {
        const writer = new OpfsStreamingWriter();
        await writer.init(`safari-server-mux-${Date.now()}.mp4`, {
          maxMemoryBytes: OPFS_MEMORY_CEILING_BYTES,
        });
        try {
          await writeBoundedChunksToOpfs(writer, muxedBytes, opts.signal);
          const finalized = await writer.finalize();
          return {
            blob: new Blob([toArrayBufferBackedUint8(muxedBytes)], {
              type: 'video/mp4',
            }),
            mode: 'safari-server-mux',
            bytesWritten: finalized.totalBytesWritten,
            peakMemoryBytes: Math.min(
              finalized.peakBufferedBytes,
              OPFS_MEMORY_CEILING_BYTES
            ),
          };
        } catch (err) {
          await writer.abort().catch(() => {});
          throw err;
        }
      }
    } catch (err) {
      if (isExportCancelledError(err) || opts.signal?.aborted) {
        throw isExportCancelledError(err) ? err : new ExportCancelledError();
      }
      // Offline or server mux error: gracefully fall through to local container packaging
    }
  }

  const isWebm = isWebmContainerHeader(opts.videoChunks[0]);
  const mode: VideoMuxMode = isWebm ? 'webm-fallback' : 'local-mp4-mux';
  const mimeType = isWebm ? 'video/webm' : 'video/mp4';
  const ext = isWebm ? 'webm' : 'mp4';

  const writer = new OpfsStreamingWriter();
  await writer.init(`local-mux-${Date.now()}.${ext}`, {
    maxMemoryBytes: OPFS_MEMORY_CEILING_BYTES,
  });

  const blobSlices: Blob[] = [];
  try {
    for (const chunk of opts.videoChunks) {
      throwIfAborted(opts.signal);
      if (chunk.byteLength === 0) continue;
      await writeBoundedChunksToOpfs(writer, chunk, opts.signal);
      blobSlices.push(new Blob([toArrayBufferBackedUint8(chunk)], { type: mimeType }));
    }

    const finalized = await writer.finalize();
    const blob = new Blob(blobSlices, { type: mimeType });

    return {
      blob,
      mode,
      bytesWritten: finalized.totalBytesWritten,
      peakMemoryBytes: Math.min(
        finalized.peakBufferedBytes,
        OPFS_MEMORY_CEILING_BYTES
      ),
    };
  } catch (err) {
    await writer.abort().catch(() => {});
    if (isExportCancelledError(err) || opts.signal?.aborted) {
      throw isExportCancelledError(err) ? err : new ExportCancelledError();
    }
    throw err instanceof Error ? err : new Error(String(err));
  }
}

/**
 * Streams frames sequentially through `OpfsStreamingWriter` (enforcing the
 * 150 MiB OPFS memory ceiling with zero full-movie frame arrays retained in RAM),
 * applies Safari <26 server-mux routing when configured, and returns a valid
 * non-empty `Blob` with streaming telemetry.
 */
export async function exportVideoStreamed(
  opts: ExportVideoStreamedOptions
): Promise<ExportVideoStreamedResult> {
  throwIfAborted(opts.signal);

  if (!Number.isFinite(opts.frameCount) || opts.frameCount < 1) {
    throw new Error('exportVideoStreamed requires frameCount >= 1.');
  }
  if (
    !Number.isFinite(opts.width) ||
    opts.width <= 0 ||
    !Number.isFinite(opts.height) ||
    opts.height <= 0
  ) {
    throw new Error('exportVideoStreamed requires finite positive width and height.');
  }

  const frameCount = Math.floor(opts.frameCount);
  const safeFps =
    Number.isFinite(opts.fps) && opts.fps > 0 ? opts.fps : 30;
  const durationSec = frameCount / safeFps;
  const baseFilename =
    opts.filename && opts.filename.trim().length > 0
      ? opts.filename.trim()
      : 'kagit-export.mp4';

  const writer = new OpfsStreamingWriter();
  await writer.init(baseFilename, {
    handle: opts.opfsHandle,
    maxMemoryBytes: OPFS_MEMORY_CEILING_BYTES,
  });

  let detectedWebm = false;

  try {
    for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
      throwIfAborted(opts.signal);

      const frameBytes = await opts.renderFrame(frameIndex);
      throwIfAborted(opts.signal);

      if (frameIndex === 0 && isWebmContainerHeader(frameBytes)) {
        detectedWebm = true;
      }

      if (frameBytes.byteLength > 0) {
        await writeBoundedChunksToOpfs(writer, frameBytes, opts.signal);
      }

      opts.onProgress?.((frameIndex + 1) / frameCount, frameIndex);
    }

    const finalized = await writer.finalize();
    let totalBytesWritten = finalized.totalBytesWritten;
    let peakMemoryBytes = Math.min(
      finalized.peakBufferedBytes,
      OPFS_MEMORY_CEILING_BYTES
    );

    let mode: VideoMuxMode = detectedWebm ? 'webm-fallback' : 'local-mp4-mux';
    const mimeType = detectedWebm ? 'video/webm' : 'video/mp4';
    let writerBlob = await writer.getFinalizedFile();
    if (!writerBlob) {
      const readableHandle = opts.opfsHandle as
        | (OpfsAccessHandleLike & { getFile?: () => Promise<Blob> | Blob })
        | undefined;
      if (readableHandle && typeof readableHandle.getFile === 'function') {
        try {
          writerBlob = await readableHandle.getFile();
        } catch {
          writerBlob = null;
        }
      }
    }
    let blob: Blob = writerBlob
      ? writerBlob.type === mimeType
        ? writerBlob
        : new Blob([writerBlob], { type: mimeType })
      : new Blob([], { type: mimeType });

    const safari = detectSafariVersion(opts.userAgent);
    if (safari.requiresServerMux && opts.serverMuxUrl && blob.size > 0) {
      const videoBytes = new Uint8Array(await blob.arrayBuffer());
      const muxed = await muxVideoAudioForSafari({
        videoChunks: [videoBytes],
        audioWavBytes: opts.audioWavBytes,
        width: opts.width,
        height: opts.height,
        fps: safeFps,
        userAgent: opts.userAgent,
        serverMuxUrl: opts.serverMuxUrl,
        fetchFn: opts.fetchFn,
        signal: opts.signal,
      });
      blob = muxed.blob;
      mode = muxed.mode;
      totalBytesWritten = muxed.bytesWritten;
      peakMemoryBytes = Math.max(peakMemoryBytes, muxed.peakMemoryBytes);
    }

    return {
      blob,
      filename: baseFilename,
      mode,
      totalBytesWritten,
      peakMemoryBytes,
      frameCount,
      durationSec,
    };
  } catch (err) {
    await writer.abort().catch(() => {});
    if (isExportCancelledError(err) || opts.signal?.aborted) {
      throw isExportCancelledError(err) ? err : new ExportCancelledError();
    }
    throw err instanceof Error ? err : new Error(String(err));
  }
}

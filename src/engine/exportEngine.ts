import type {
  CelFrame,
  StudioLocale,
  StudioProject,
  StudioScene,
} from '../types/studio';
import {
  canvasToPngBlob,
  getBlobBitmap,
  loadBlob,
} from './db';
import {
  buildZipBlob,
  type ZipEntryInput,
} from './zipBuilder';
import { runGifEncode } from './paperWorkerClient';
import { renderFrameComposite } from './frameComposite';
import {
  ExportCancelledError,
  SAFARI_MIN_NATIVE_MUX_VERSION,
  detectSafariVersion,
  detectVideoExportSupport,
  encodeFramesToMp4WebCodecs,
  exportVideoStreamed,
  isExportCancelledError,
  muxVideoAudioForSafari,
  pickBestMediaRecorderFormat,
  resolveExportDimensions,
  type ExportAspectPreset,
  type ExportVideoStreamedOptions,
  type ExportVideoStreamedResult,
  type MuxVideoAudioForSafariOptions,
  type MuxVideoAudioResult,
  type SafariVersionInfo,
  type VideoMuxMode,
} from './videoExportEngine';
import {
  OpfsStreamingWriter,
  OPFS_MEMORY_CEILING_BYTES,
  type OpfsAccessHandleLike,
} from './opfsWriterWorker';
import {
  BOOST_POLL_TIMEOUT_MS,
  BOOST_RECIPE_MAX_BYTES,
  prepareBoostRecipePayload,
  submitAndPollBoostRender,
  type BoostBinaryAsset,
  type BoostJobProgress,
  type BoostRecipeInput,
  type BoostRenderResult,
  type FetchLike,
} from './boostClient';
import {
  loadStarterPackManifest,
  preloadStarterPackEssentials,
  type LoadStarterPackManifestOptions,
  type LoadStarterPackManifestResult,
  type PreloadStarterPackEssentialsResult,
  type StarterPackManifest,
} from './starterPackLoader';
import { renderAudioTrackOffline } from './audioEngine';
import { translate, type TranslationKey } from '../i18n/translations';
import { hasProjectDrawableContent, useStudioStore } from '../store/useStudioStore';
import {
  SAFE_IMPORT_MIMES,
  createProjectShareLink,
  createStageImageShareLink,
  exportEmergencyStudioBackupZip,
  exportPortableBackupZip as canonicalExportPortableBackupZip,
  getBootSharedSnapshotOnce,
  importPortableBackupZip,
  importPortableVaultProjectsZip,
  publishSharePayload,
  remapMasterRigBlobs,
  resetBootSharedSnapshotForTests,
  resolveSharedSnapshotFromLocation,
  sanitizeImportMime,
  triggerArchiveDownload,
  type EmergencyBackupOptions,
  type EmergencyBackupResult,
  type ProgressCallback,
  type ResolvedSharedSnapshot,
  type SerializedProjectSnapshot,
  type SerializedStageImageSnapshot,
} from './portableVaultArchive';

export {
  BOOST_POLL_TIMEOUT_MS,
  BOOST_RECIPE_MAX_BYTES,
  ExportCancelledError,
  OPFS_MEMORY_CEILING_BYTES,
  OpfsStreamingWriter,
  SAFARI_MIN_NATIVE_MUX_VERSION,
  SAFE_IMPORT_MIMES,
  detectSafariVersion,
  exportVideoStreamed,
  loadStarterPackManifest,
  muxVideoAudioForSafari,
  preloadStarterPackEssentials,
  prepareBoostRecipePayload,
  submitAndPollBoostRender,
  createProjectShareLink,
  createStageImageShareLink,
  exportEmergencyStudioBackupZip,
  getBootSharedSnapshotOnce,
  importPortableBackupZip,
  importPortableVaultProjectsZip,
  isExportCancelledError,
  publishSharePayload,
  remapMasterRigBlobs,
  renderFrameComposite,
  resetBootSharedSnapshotForTests,
  resolveSharedSnapshotFromLocation,
  sanitizeImportMime,
  triggerArchiveDownload,
  type EmergencyBackupOptions,
  type EmergencyBackupResult,
  type ProgressCallback,
  type ResolvedSharedSnapshot,
  type SerializedProjectSnapshot,
  type SerializedStageImageSnapshot,
  type BoostBinaryAsset,
  type BoostJobProgress,
  type BoostRecipeInput,
  type BoostRenderResult,
  type ExportVideoStreamedOptions,
  type ExportVideoStreamedResult,
  type LoadStarterPackManifestOptions,
  type LoadStarterPackManifestResult,
  type MuxVideoAudioForSafariOptions,
  type MuxVideoAudioResult,
  type OpfsAccessHandleLike,
  type PreloadStarterPackEssentialsResult,
  type SafariVersionInfo,
  type StarterPackManifest,
  type VideoMuxMode,
};

/** Canonical alias for single-click project share URL generation (`portableVaultArchive`) */
export const createShareUrlForProject = createProjectShareLink;

/** Legacy archive error translation key registry preserved for backward compatibility */
export const LEGACY_BACKUP_ERROR_KEYS: Readonly<Record<string, TranslationKey>> = Object.freeze({
  INVALID_FORMAT: 'backupInvalidErr',
  ARCHIVE_TOO_LARGE: 'backupTooLargeErr',
  CORRUPT_DATA: 'backupCorruptDataErr',
});

const MIN_VALID_EXPORT_BYTES = 256;

export interface ExportCancellationOptions {
  signal?: AbortSignal;
  shouldAbort?: () => boolean;
}

function getActiveLocale(explicit?: StudioLocale): StudioLocale {
  if (explicit) return explicit;
  try {
    return useStudioStore.getState().locale;
  } catch {
    return 'tr';
  }
}

function isAbortRequested(signal?: AbortSignal, shouldAbort?: () => boolean): boolean {
  return Boolean(signal?.aborted || shouldAbort?.());
}

function throwIfExportAborted(
  signal?: AbortSignal,
  shouldAbort?: () => boolean,
  locale?: StudioLocale
): void {
  if (isAbortRequested(signal, shouldAbort)) {
    throw new ExportCancelledError(translate(getActiveLocale(locale), 'exportCancelledToast'));
  }
}

function assertNonEmptyExportBlob(
  blob: Blob | null | undefined,
  locale?: StudioLocale,
  minBytes = MIN_VALID_EXPORT_BYTES
): Blob {
  if (!blob || !(blob instanceof Blob) || blob.size < minBytes) {
    throw new Error(translate(getActiveLocale(locale), 'exportErrOutputTooSmall'));
  }
  return blob;
}

function zeroCanvas(canvas: HTMLCanvasElement | null | undefined): void {
  if (!canvas) return;
  try {
    canvas.width = 0;
    canvas.height = 0;
  } catch {
    // ignore non-DOM test mocks
  }
}

function sleepAbortable(
  ms: number,
  signal?: AbortSignal,
  shouldAbort?: () => boolean,
  locale?: StudioLocale
): Promise<void> {
  throwIfExportAborted(signal, shouldAbort, locale);
  return new Promise<void>((resolve, reject) => {
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(new ExportCancelledError(translate(getActiveLocale(locale), 'exportCancelledToast')));
    };
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      if (signal) signal.removeEventListener('abort', onAbort);
      if (isAbortRequested(signal, shouldAbort)) {
        reject(new ExportCancelledError(translate(getActiveLocale(locale), 'exportCancelledToast')));
      } else {
        resolve();
      }
    }, Math.max(0, ms));
    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }
  });
}

function isAbortLikeError(err: unknown): boolean {
  if (isExportCancelledError(err)) return true;
  if (err && typeof err === 'object' && 'name' in err) {
    return (err as { name?: unknown }).name === 'AbortError';
  }
  return false;
}

function raceWithAbort<T>(
  promise: Promise<T>,
  signal?: AbortSignal,
  shouldAbort?: () => boolean,
  locale?: StudioLocale
): Promise<T> {
  const makeCancelErr = () =>
    new ExportCancelledError(translate(getActiveLocale(locale), 'exportCancelledToast'));
  if (isAbortRequested(signal, shouldAbort)) {
    promise.catch(() => undefined);
    return Promise.reject(makeCancelErr());
  }
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      reject(makeCancelErr());
    };
    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }
    promise.then(
      (val) => {
        if (settled) return;
        settled = true;
        if (signal) signal.removeEventListener('abort', onAbort);
        if (isAbortRequested(signal, shouldAbort)) {
          reject(makeCancelErr());
        } else {
          resolve(val);
        }
      },
      (err) => {
        if (settled) return;
        settled = true;
        if (signal) signal.removeEventListener('abort', onAbort);
        if (isAbortLikeError(err) || isAbortRequested(signal, shouldAbort)) {
          reject(isExportCancelledError(err) ? err : makeCancelErr());
        } else {
          reject(err);
        }
      }
    );
  });
}

/**
 * Draws an artisanal traditional vermilion red artist's seal stamp ("INKTROPE")
 * in the bottom-right corner of the closing frames of exported videos/Reels.
 */
export function drawKagitSealStamp(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  alpha = 0.9
): void {
  if (alpha <= 0.01) return;
  const scale = Math.max(0.65, Math.min(1.4, Math.min(width, height) / 720));
  const pad = Math.round(22 * scale);
  const boxW = Math.round(112 * scale);
  const boxH = Math.round(36 * scale);
  const x = width - boxW - pad;
  const y = height - boxH - pad;

  ctx.save();
  ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
  ctx.translate(x + boxW / 2, y + boxH / 2);
  ctx.rotate(-0.045);

  ctx.fillStyle = 'rgba(247, 243, 233, 0.9)';
  ctx.beginPath();
  ctx.roundRect(-boxW / 2, -boxH / 2, boxW, boxH, 6 * scale);
  ctx.fill();

  ctx.strokeStyle = '#C9381C';
  ctx.lineWidth = 2.6 * scale;
  ctx.beginPath();
  ctx.roundRect(
    -boxW / 2 + 2 * scale,
    -boxH / 2 + 2 * scale,
    boxW - 4 * scale,
    boxH - 4 * scale,
    4 * scale
  );
  ctx.stroke();

  ctx.fillStyle = '#C9381C';
  ctx.font = `800 ${Math.round(13.5 * scale)}px "Plus Jakarta Sans", system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('INKTROPE', 0, -2 * scale);

  ctx.font = `700 ${Math.round(7.5 * scale)}px "JetBrains Mono", monospace`;
  ctx.fillText('STUDIO', 0, 10 * scale);
  ctx.restore();
}

function sanitizeName(name: string): string {
  return (name || 'inktrope_proje')
    .replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_')
    .slice(0, 60);
}

export function triggerDownload(blob: Blob, filename: string): void {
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

/** Collects flattened (scene, frame, frameIdxInScene) pairs for single-scene or full-movie export */
function collectRenderItems(
  project: StudioProject,
  allScenes = false
): { scene: StudioScene; frame: CelFrame; indexInScene: number }[] {
  const scenes: StudioScene[] =
    allScenes && project.scenes && project.scenes.length > 0
      ? project.scenes
      : [
          {
            id: project.activeSceneId ?? 'active',
            name: 'Aktif Sahne',
            frames: project.frames,
            backgroundBlobKey: project.backgroundBlobKey ?? null,
            backgroundParallax: project.backgroundParallax ?? 0.35,
            cameraKeyframes: project.cameraKeyframes ?? [],
            atmosphere: project.atmosphere ?? 'none',
          },
        ];

  const items: { scene: StudioScene; frame: CelFrame; indexInScene: number }[] = [];
  for (let s = 0; s < scenes.length; s++) {
    const scene = scenes[s];
    if (!Array.isArray(scene.frames)) continue;
    for (let i = 0; i < scene.frames.length; i++) {
      items.push({ scene, frame: scene.frames[i], indexInScene: i });
    }
  }
  return items;
}

function assertHasDrawableExportItems(
  project: StudioProject,
  items: { scene: StudioScene; frame: CelFrame; indexInScene: number }[],
  allScenes: boolean,
  loc: StudioLocale
): void {
  if (items.length === 0) {
    throw new Error(translate(loc, 'exportErrEmptyFrames'));
  }
  const hasContent =
    hasProjectDrawableContent(
      project,
      items.map((it) => it.frame)
    ) ||
    (allScenes && items.some((it) => Boolean(it.scene.backgroundBlobKey)));
  if (!hasContent) {
    throw new Error(translate(loc, 'exportErrEmptyFrames'));
  }
}

/**
 * 1. Real Video Export (WebCodecs H.264 fastStart MP4 primary path, MediaRecorder fallback ONLY when WebCodecs unavailable)
 * - O(1) Streaming Frame Composition (< 35 MB RAM even on 200+ frame HD movies!)
 * - OfflineAudioContext sample-accurate `volume` + `voiceEffect` (`chipmunk`/`giant`/`robot`)
 * - Optional 1-click 9:16 Reels (`1080x1920`) & 1:1 Square (`1080x1080`) framing
 * - Enforces `VETO-S3-08` (never falls back to `MediaRecorder` on `ExportCancelledError`) & `VETO-S3-10` (`>= 256 B` lock)
 */
function encodeAudioBufferToPcm16WavBytes(audioBuffer: AudioBuffer): Uint8Array {
  const numChannels = Math.max(1, Math.min(2, audioBuffer.numberOfChannels | 0));
  const sampleRate = Math.max(8000, Math.round(audioBuffer.sampleRate || 48_000));
  const numFrames = Math.max(0, audioBuffer.length | 0);
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataBytes = numFrames * blockAlign;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);

  const channels: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch++) {
    channels.push(audioBuffer.getChannelData(ch));
  }

  let writeOffset = 44;
  for (let i = 0; i < numFrames; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const sample = channels[ch][i] ?? 0;
      const clamped = Number.isFinite(sample) ? Math.max(-1, Math.min(1, sample)) : 0;
      const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
      view.setInt16(writeOffset, int16, true);
      writeOffset += 2;
    }
  }

  return new Uint8Array(buffer);
}

function createLinkedAbortController(
  signal?: AbortSignal,
  shouldAbort?: () => boolean
): { controller: AbortController; cleanup: () => void } {
  const controller = new AbortController();
  const onParentAbort = () => {
    if (!controller.signal.aborted) {
      controller.abort(signal?.reason);
    }
  };

  if (signal?.aborted || shouldAbort?.()) {
    controller.abort(signal?.reason);
  } else if (signal) {
    signal.addEventListener('abort', onParentAbort, { once: true });
  }

  let pollId: ReturnType<typeof setInterval> | null = null;
  if (shouldAbort && !controller.signal.aborted) {
    pollId = setInterval(() => {
      if (shouldAbort() && !controller.signal.aborted) {
        controller.abort();
      }
    }, 50);
  }

  const cleanup = () => {
    if (signal) {
      signal.removeEventListener('abort', onParentAbort);
    }
    if (pollId !== null) {
      clearInterval(pollId);
      pollId = null;
    }
  };

  return { controller, cleanup };
}

export async function exportVideoWithAudio(
  project: StudioProject,
  options: {
    hideRoughBlue: boolean;
    scale: 1 | 0.75 | 0.5;
    aspectPreset?: ExportAspectPreset;
    allScenes?: boolean;
    includeSeal?: boolean;
    locale?: StudioLocale;
    signal?: AbortSignal;
    shouldAbort?: () => boolean;
    onProgress?: ProgressCallback;
    useOpfsStream?: boolean;
    userAgent?: string;
    serverMuxUrl?: string;
    opfsHandle?: OpfsAccessHandleLike;
  }
): Promise<{ filename: string; mimeType: string; blob: Blob }> {
  const loc = getActiveLocale(options.locale);
  throwIfExportAborted(options.signal, options.shouldAbort, loc);

  const aspectPreset = options.aspectPreset ?? 'native';
  const { width: w, height: h } = resolveExportDimensions(
    project.width,
    project.height,
    options.scale,
    aspectPreset
  );

  const allScenes = options.allScenes ?? false;
  const items = collectRenderItems(project, allScenes);
  assertHasDrawableExportItems(project, items, allScenes, loc);

  const exposureToItemIdx: number[] = [];
  for (let i = 0; i < items.length; i++) {
    const hold = Math.max(1, items[i].frame.hold);
    for (let k = 0; k < hold; k++) {
      exposureToItemIdx.push(i);
    }
  }
  if (exposureToItemIdx.length === 0) {
    throw new Error(translate(loc, 'exportErrEmptyFrames'));
  }

  const encodeFps = Math.max(6, Math.min(60, Math.round(project.fps)));
  const totalExposures = exposureToItemIdx.length;
  const minPlayableFrames = Math.max(6, Math.ceil(encodeFps * 0.5));
  const effectiveEncodedFrames = Math.max(totalExposures, minPlayableFrames);
  const sealFrames = options.includeSeal
    ? Math.min(effectiveEncodedFrames, Math.max(3, Math.round(encodeFps * 0.45)))
    : 0;
  const sealStartIdx = Math.max(0, effectiveEncodedFrames - sealFrames);

  let cachedItemIdx = -1;
  let cachedItemCanvas: HTMLCanvasElement | null = null;
  const getCompositeForExposure = async (exposureIdx: number): Promise<HTMLCanvasElement> => {
    throwIfExportAborted(options.signal, options.shouldAbort, loc);
    const clampedIdx = Math.max(0, Math.min(exposureToItemIdx.length - 1, exposureIdx));
    const itemIdx = exposureToItemIdx[clampedIdx];
    if (itemIdx === cachedItemIdx && cachedItemCanvas) {
      return cachedItemCanvas;
    }
    if (cachedItemCanvas) {
      zeroCanvas(cachedItemCanvas);
      cachedItemCanvas = null;
    }
    const it = items[itemIdx];
    const rendered = await renderFrameComposite(project, it.frame, {
      width: w,
      height: h,
      hideRoughBlue: options.hideRoughBlue,
      scene: it.scene,
      frameIndexInScene: it.indexInScene,
    });
    if (isAbortRequested(options.signal, options.shouldAbort)) {
      zeroCanvas(rendered);
      throw new ExportCancelledError(translate(loc, 'exportCancelledToast'));
    }
    cachedItemCanvas = rendered;
    cachedItemIdx = itemIdx;
    return cachedItemCanvas;
  };

  options.onProgress?.(translate(loc, 'exportPreparing'), 10);

  let audioCtx: AudioContext | null = null;
  let audioDestStream: MediaStream | null = null;
  let processedAudio: AudioBuffer | null = null;
  let canvas: HTMLCanvasElement | null = null;
  let videoStream: MediaStream | null = null;
  let combinedStream: MediaStream | null = null;
  let audioSource: AudioBufferSourceNode | null = null;
  let recorder: MediaRecorder | null = null;

  try {
    if (project.audio && !project.audio.muted && project.audio.volume > 0.001) {
      const audioBlob = await loadBlob(project.audio.blobKey);
      throwIfExportAborted(options.signal, options.shouldAbort, loc);
      if (audioBlob) {
        const AC =
          typeof window !== 'undefined'
            ? window.AudioContext ||
              (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
            : undefined;
        if (AC) {
          audioCtx = new AC();
          const rawDecoded = await audioCtx
            .decodeAudioData((await audioBlob.arrayBuffer()).slice(0))
            .catch(() => null);
          throwIfExportAborted(options.signal, options.shouldAbort, loc);
          if (rawDecoded) {
            const clipDurationSec = effectiveEncodedFrames / encodeFps;
            processedAudio = await renderAudioTrackOffline({
              sourceBuffer: rawDecoded,
              durationSec: clipDurationSec,
              volume: project.audio.volume,
              voiceEffect: project.audio.voiceEffect ?? 'natural',
              loop: false,
            }).catch(() => rawDecoded);
            throwIfExportAborted(options.signal, options.shouldAbort, loc);
          }
        }
      }
    }

    const support = detectVideoExportSupport();
    const safariInfo = detectSafariVersion(options.userAgent);
    const aspectTag =
      aspectPreset === '9:16' ? '_9x16' : aspectPreset === '1:1' ? '_1x1' : '';
    const suffix = `${options.allScenes ? 'tam_film' : `${project.fps}fps`}${aspectTag}`;

    // PATH 0 (SAFARI <26 SERVER MUX): Only route PNG frames to server mux when Safari <26 requires
    // server-side muxing and `serverMuxUrl` is provided; non-Safari browsers proceed to WebCodecs/MediaRecorder.
    if (Boolean(options.serverMuxUrl) && safariInfo.requiresServerMux) {
      const filename = `${sanitizeName(project.name)}_${suffix}.mp4`;
      const audioWavBytes = processedAudio
        ? encodeAudioBufferToPcm16WavBytes(processedAudio)
        : null;
      const linkedAbort = createLinkedAbortController(options.signal, options.shouldAbort);
      try {
        const streamed = await exportVideoStreamed({
          frameCount: effectiveEncodedFrames,
          width: w,
          height: h,
          fps: encodeFps,
          audioWavBytes,
          filename,
          userAgent: options.userAgent,
          serverMuxUrl: options.serverMuxUrl,
          opfsHandle: options.opfsHandle,
          signal: linkedAbort.controller.signal,
          renderFrame: async (frameIdx) => {
            throwIfExportAborted(options.signal, options.shouldAbort, loc);
            const frameCanvas = await getCompositeForExposure(frameIdx);
            if (options.includeSeal && frameIdx >= sealStartIdx) {
              const sealCtx = frameCanvas.getContext('2d');
              if (sealCtx) {
                const progress = (frameIdx - sealStartIdx + 1) / Math.max(1, sealFrames);
                drawKagitSealStamp(sealCtx, w, h, Math.min(0.92, progress * 1.4));
              }
            }
            const pngBlob = await canvasToPngBlob(frameCanvas).catch(() => null);
            if (pngBlob) {
              return new Uint8Array(await pngBlob.arrayBuffer());
            }
            const fctx = frameCanvas.getContext('2d');
            const imgData = fctx?.getImageData(0, 0, frameCanvas.width || w, frameCanvas.height || h);
            return imgData ? new Uint8Array(imgData.data.buffer) : new Uint8Array(0);
          },
          onProgress: (progress01) => {
            if (isAbortRequested(options.signal, options.shouldAbort)) {
              linkedAbort.controller.abort();
              throw new ExportCancelledError(translate(loc, 'exportCancelledToast'));
            }
            options.onProgress?.(
              `MP4 (${Math.round(progress01 * 100)}%)`,
              16 + Math.round(progress01 * 80)
            );
          },
        });
        throwIfExportAborted(options.signal, options.shouldAbort, loc);
        const validStreamed = assertNonEmptyExportBlob(streamed.blob, loc, MIN_VALID_EXPORT_BYTES);
        triggerDownload(validStreamed, streamed.filename);
        options.onProgress?.('MP4!', 100);
        return {
          filename: streamed.filename,
          mimeType: validStreamed.type || 'video/mp4',
          blob: validStreamed,
        };
      } finally {
        linkedAbort.cleanup();
      }
    }

    // PATH 1 (PRIMARY UNIVERSAL REAL MP4): Always prefer offline WebCodecs H.264 + mp4-muxer (`fastStart`, `moof = false`)!
    if (support.webCodecsMp4) {
      let mp4Blob: Blob | null = null;
      try {
        mp4Blob = await encodeFramesToMp4WebCodecs({
          width: w,
          height: h,
          fps: encodeFps,
          totalFrames: effectiveEncodedFrames,
          audioBuffer: processedAudio,
          audioVolume: 1,
          signal: options.signal,
          shouldAbort: options.shouldAbort,
          drawFrame: async (fctx, i, fw, fh) => {
            throwIfExportAborted(options.signal, options.shouldAbort, loc);
            const frameCanvas = await getCompositeForExposure(i);
            fctx.drawImage(frameCanvas, 0, 0, fw, fh);
            if (options.includeSeal && i >= sealStartIdx) {
              const progress = (i - sealStartIdx + 1) / Math.max(1, sealFrames);
              drawKagitSealStamp(fctx, fw, fh, Math.min(0.92, progress * 1.4));
            }
          },
          onProgress: (done, total) => {
            throwIfExportAborted(options.signal, options.shouldAbort, loc);
            options.onProgress?.(
              `MP4 (${done}/${total})`,
              16 + Math.round((done / Math.max(1, total)) * 80)
            );
          },
        });
      } catch (err) {
        // VETO-S3-08: NEVER fall back to MediaRecorder when user cancelled or encoder threw!
        if (isAbortLikeError(err) || isAbortRequested(options.signal, options.shouldAbort)) {
          throw isExportCancelledError(err)
            ? err
            : new ExportCancelledError(translate(loc, 'exportCancelledToast'));
        }
        throw err;
      }

      if (mp4Blob !== null) {
        throwIfExportAborted(options.signal, options.shouldAbort, loc);
        const validMp4 = assertNonEmptyExportBlob(mp4Blob, loc, MIN_VALID_EXPORT_BYTES);
        const filename = `${sanitizeName(project.name)}_${suffix}.mp4`;
        triggerDownload(validMp4, filename);
        options.onProgress?.('MP4!', 100);
        return { filename, mimeType: 'video/mp4', blob: validMp4 };
      }
    }

    // PATH 2: Hardened Audio-Aware MediaRecorder Fallback (ONLY when WebCodecs returned `null` because unsupported)
    throwIfExportAborted(options.signal, options.shouldAbort, loc);

    const hasAudio = Boolean(processedAudio && project.audio && !project.audio.muted);
    canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { alpha: false })!;

    const chosen = pickBestMediaRecorderFormat(hasAudio);
    if (!chosen || typeof canvas.captureStream !== 'function') {
      throw new Error(translate(loc, 'exportWebViewFallbackToast'));
    }

    videoStream = canvas.captureStream(project.fps);
    combinedStream = new MediaStream(videoStream.getVideoTracks());

    if (audioCtx && processedAudio && hasAudio) {
      const dest = audioCtx.createMediaStreamDestination();
      audioDestStream = dest.stream;
      audioSource = audioCtx.createBufferSource();
      audioSource.buffer = processedAudio;
      audioSource.connect(dest);
      dest.stream.getAudioTracks().forEach((t) => combinedStream!.addTrack(t));
    }

    recorder = new MediaRecorder(combinedStream, {
      mimeType: chosen.mime,
      videoBitsPerSecond: 6_000_000,
    });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };
    const stopped = new Promise<void>((resolve, reject) => {
      recorder!.onstop = () => resolve();
      recorder!.onerror = () => reject(new Error(translate(loc, 'exportFailed')));
    });

    recorder.start();
    if (audioSource) audioSource.start(0);

    const frameDurationMs = 1000 / project.fps;
    const startMs = performance.now();

    for (let i = 0; i < effectiveEncodedFrames; i++) {
      throwIfExportAborted(options.signal, options.shouldAbort, loc);
      const frameCanvas = await getCompositeForExposure(i);
      ctx.drawImage(frameCanvas, 0, 0, w, h);
      if (options.includeSeal && i >= sealStartIdx) {
        const progress = (i - sealStartIdx + 1) / Math.max(1, sealFrames);
        drawKagitSealStamp(ctx, w, h, Math.min(0.92, progress * 1.4));
      }
      options.onProgress?.(
        `(${i + 1}/${effectiveEncodedFrames})`,
        16 + Math.round(((i + 1) / effectiveEncodedFrames) * 80)
      );
      const targetTime = startMs + (i + 1) * frameDurationMs;
      const wait = Math.max(0, targetTime - performance.now());
      await sleepAbortable(wait, options.signal, options.shouldAbort, loc);
    }

    if (recorder.state !== 'inactive') {
      recorder.stop();
    }
    await stopped;
    throwIfExportAborted(options.signal, options.shouldAbort, loc);

    const blob = assertNonEmptyExportBlob(
      new Blob(chunks, { type: chosen.mime }),
      loc,
      MIN_VALID_EXPORT_BYTES
    );
    const filename = `${sanitizeName(project.name)}_${suffix}.${chosen.ext}`;
    triggerDownload(blob, filename);
    options.onProgress?.('100%', 100);
    return { filename, mimeType: chosen.mime, blob };
  } finally {
    if (recorder && recorder.state !== 'inactive') {
      try {
        recorder.stop();
      } catch {
        // ignore
      }
    }
    if (audioSource) {
      try {
        audioSource.stop();
      } catch {
        // already finished
      }
      try {
        audioSource.disconnect();
      } catch {
        // ignore
      }
    }
    if (audioDestStream) {
      audioDestStream.getTracks().forEach((t) => t.stop());
    }
    if (combinedStream) {
      combinedStream.getTracks().forEach((t) => t.stop());
    }
    if (videoStream) {
      videoStream.getTracks().forEach((t) => t.stop());
    }
    if (audioCtx) {
      await audioCtx.close().catch(() => {});
    }
    zeroCanvas(canvas);
    zeroCanvas(cachedItemCanvas);
    cachedItemCanvas = null;
  }
}

/**
 * 1B. Shareable "Before / After" Reels Clip (Paper Photo OR Blue Rough -> Final Colored Cel Wipe!)
 * Respects `frame.hold` timing, enforces `AbortSignal` / `ExportCancelledError` (`VETO-S3-08`), and `< 256 B` output guard!
 */
export async function exportBeforeAfterReel(
  project: StudioProject,
  onProgress?: ProgressCallback,
  includeSeal = true,
  aspectPreset: ExportAspectPreset = 'native',
  cancelOpts?: ExportCancellationOptions & { locale?: StudioLocale }
): Promise<{ filename: string; blob: Blob; mimeType: string }> {
  const loc = getActiveLocale(cancelOpts?.locale);
  const signal = cancelOpts?.signal;
  const shouldAbort = cancelOpts?.shouldAbort;
  throwIfExportAborted(signal, shouldAbort, loc);

  const frames = project.frames;
  if (!Array.isArray(frames) || frames.length === 0 || !hasProjectDrawableContent(project, frames)) {
    throw new Error(translate(loc, 'exportErrEmptyFrames'));
  }

  const baseScale: 1 | 0.75 | 0.5 = project.width > 1280 ? 0.75 : 1;
  const { width: w, height: h } = resolveExportDimensions(
    Math.min(960, project.width),
    Math.round((project.height / Math.max(1, project.width)) * Math.min(960, project.width)),
    baseScale,
    aspectPreset
  );

  const pairs: { before: HTMLCanvasElement; after: HTMLCanvasElement; hold: number }[] = [];
  let canvas: HTMLCanvasElement | null = null;
  let stream: MediaStream | null = null;
  let recorder: MediaRecorder | null = null;

  try {
    for (let i = 0; i < frames.length; i++) {
      throwIfExportAborted(signal, shouldAbort, loc);
      const f = frames[i];
      const before = document.createElement('canvas');
      before.width = w;
      before.height = h;
      const bctx = before.getContext('2d')!;
      bctx.fillStyle = '#EAE0CC';
      bctx.fillRect(0, 0, w, h);

      if (f.paperOriginalBlobKey) {
        const origBmp = await getBlobBitmap(f.paperOriginalBlobKey);
        if (origBmp) {
          const s = Math.min(w / Math.max(1, origBmp.width), h / Math.max(1, origBmp.height));
          const dw = Math.round(origBmp.width * s);
          const dh = Math.round(origBmp.height * s);
          bctx.drawImage(origBmp, Math.round((w - dw) / 2), Math.round((h - dh) / 2), dw, dh);
        }
      } else {
        const roughOnlyProject: StudioProject = {
          ...project,
          backgroundBlobKey: null,
        };
        const roughFrame: CelFrame = {
          ...f,
          layers: f.layers.filter((l) => l.role !== 'color'),
        };
        const rc = await renderFrameComposite(roughOnlyProject, roughFrame, {
          width: w,
          height: h,
          hideRoughBlue: false,
          frameIndexInScene: i,
        });
        try {
          bctx.drawImage(rc, 0, 0, w, h);
        } finally {
          zeroCanvas(rc);
        }
      }

      throwIfExportAborted(signal, shouldAbort, loc);
      const after = await renderFrameComposite(project, f, {
        width: w,
        height: h,
        hideRoughBlue: true,
        frameIndexInScene: i,
      });
      pairs.push({ before, after, hold: Math.max(1, f.hold) });
      onProgress?.(
        `(${i + 1}/${frames.length})`,
        Math.round(((i + 1) / frames.length) * 38)
      );
    }

    const singlePassIndices: number[] = [];
    for (let i = 0; i < pairs.length; i++) {
      for (let k = 0; k < pairs[i].hold; k++) singlePassIndices.push(i);
    }
    if (singlePassIndices.length === 0) {
      throw new Error(translate(loc, 'exportErrEmptyFrames'));
    }

    const totalSteps = Math.max(24, singlePassIndices.length * 2);
    const sealSteps = Math.max(4, Math.round(project.fps * 0.45));

    const renderWipeStep = (ctx: CanvasRenderingContext2D, s: number, cw: number, ch: number) => {
      const pairIdx = singlePassIndices[s % singlePassIndices.length];
      const pair = pairs[pairIdx];
      const t = s / Math.max(1, totalSteps - 1);
      const splitX = Math.round(t * cw);

      ctx.drawImage(pair.after, 0, 0, cw, ch);
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitX, 0, cw - splitX, ch);
      ctx.clip();
      ctx.drawImage(pair.before, 0, 0, cw, ch);
      ctx.restore();

      ctx.strokeStyle = '#E54D2E';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, ch);
      ctx.stroke();

      if (includeSeal && s >= totalSteps - sealSteps) {
        const p = (s - (totalSteps - sealSteps) + 1) / sealSteps;
        drawKagitSealStamp(ctx, cw, ch, Math.min(0.92, p * 1.4));
      }
    };

    const support = detectVideoExportSupport();
    if (support.webCodecsMp4) {
      let mp4Blob: Blob | null = null;
      try {
        mp4Blob = await encodeFramesToMp4WebCodecs({
          width: w,
          height: h,
          fps: project.fps,
          totalFrames: totalSteps,
          signal,
          shouldAbort,
          drawFrame: (fctx, s, fw, fh) => {
            throwIfExportAborted(signal, shouldAbort, loc);
            renderWipeStep(fctx, Math.min(s, totalSteps - 1), fw, fh);
          },
          onProgress: (done, total) => {
            throwIfExportAborted(signal, shouldAbort, loc);
            onProgress?.(
              `MP4 (${done}/${total})`,
              40 + Math.round((done / Math.max(1, total)) * 56)
            );
          },
        });
      } catch (err) {
        // VETO-S3-08: Never fall back to MediaRecorder when user cancelled!
        if (isAbortLikeError(err) || isAbortRequested(signal, shouldAbort)) {
          throw isExportCancelledError(err)
            ? err
            : new ExportCancelledError(translate(loc, 'exportCancelledToast'));
        }
        throw err;
      }

      if (mp4Blob !== null) {
        throwIfExportAborted(signal, shouldAbort, loc);
        const validMp4 = assertNonEmptyExportBlob(mp4Blob, loc, MIN_VALID_EXPORT_BYTES);
        const filename = `${sanitizeName(project.name)}_donusum_klip.mp4`;
        triggerDownload(validMp4, filename);
        onProgress?.('100%', 100);
        return { filename, blob: validMp4, mimeType: 'video/mp4' };
      }
    }

    throwIfExportAborted(signal, shouldAbort, loc);

    canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { alpha: false })!;

    const chosen = pickBestMediaRecorderFormat(false);
    if (!chosen || typeof canvas.captureStream !== 'function') {
      throw new Error(translate(loc, 'exportWebViewFallbackToast'));
    }
    const mime = chosen.mime;
    stream = canvas.captureStream(project.fps);
    recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 4_500_000 });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };
    const done = new Promise<Blob>((resolve, reject) => {
      recorder!.onstop = () => resolve(new Blob(chunks, { type: mime }));
      recorder!.onerror = () => reject(new Error(translate(loc, 'exportFailed')));
    });

    recorder.start(100);
    const frameMs = Math.max(40, Math.round(1000 / project.fps));

    for (let s = 0; s < totalSteps; s++) {
      throwIfExportAborted(signal, shouldAbort, loc);
      renderWipeStep(ctx, s, w, h);
      onProgress?.(
        `(${s + 1}/${totalSteps})`,
        42 + Math.round(((s + 1) / totalSteps) * 54)
      );
      await sleepAbortable(frameMs, signal, shouldAbort, loc);
    }

    if (recorder.state !== 'inactive') {
      recorder.stop();
    }
    const rawOut = await done;
    throwIfExportAborted(signal, shouldAbort, loc);
    const outBlob = assertNonEmptyExportBlob(rawOut, loc, MIN_VALID_EXPORT_BYTES);

    const filename = `${sanitizeName(project.name)}_donusum_klip.${chosen.ext}`;
    triggerDownload(outBlob, filename);
    onProgress?.('100%', 100);
    return { filename, blob: outBlob, mimeType: mime };
  } finally {
    if (recorder && recorder.state !== 'inactive') {
      try {
        recorder.stop();
      } catch {
        // ignore
      }
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
    zeroCanvas(canvas);
    for (const p of pairs) {
      zeroCanvas(p.before);
      zeroCanvas(p.after);
    }
  }
}

/**
 * 2. Real Adaptive Median-Cut 256-Color Animated GIF via Web Worker (`AbortSignal` & `< 256 B` hardened)
 */
export async function exportAnimatedGif(
  project: StudioProject,
  options: {
    hideRoughBlue: boolean;
    maxWidth?: number;
    aspectPreset?: ExportAspectPreset;
    allScenes?: boolean;
    locale?: StudioLocale;
    signal?: AbortSignal;
    shouldAbort?: () => boolean;
    onProgress?: ProgressCallback;
  }
): Promise<{ filename: string; blob: Blob; mimeType: string }> {
  const loc = getActiveLocale(options.locale);
  throwIfExportAborted(options.signal, options.shouldAbort, loc);

  const allScenes = options.allScenes ?? false;
  const items = collectRenderItems(project, allScenes);
  assertHasDrawableExportItems(project, items, allScenes, loc);

  const maxW = options.maxWidth ?? 640;
  const rawTarget = resolveExportDimensions(
    project.width,
    project.height,
    1,
    options.aspectPreset ?? 'native'
  );
  const scale = Math.min(1, maxW / Math.max(rawTarget.width, rawTarget.height * 0.6));
  const w = Math.max(64, Math.round(rawTarget.width * scale));
  const h = Math.max(64, Math.round(rawTarget.height * scale));

  const gifFrames: { rgba: Uint8ClampedArray; hold: number }[] = [];
  for (let i = 0; i < items.length; i++) {
    throwIfExportAborted(options.signal, options.shouldAbort, loc);
    const it = items[i];
    const c = await renderFrameComposite(project, it.frame, {
      width: w,
      height: h,
      hideRoughBlue: options.hideRoughBlue,
      scene: it.scene,
      frameIndexInScene: it.indexInScene,
    });
    try {
      const rgba = c.getContext('2d')!.getImageData(0, 0, w, h).data;
      gifFrames.push({ rgba, hold: Math.max(1, it.frame.hold) });
    } finally {
      zeroCanvas(c);
    }
    options.onProgress?.(
      `GIF (${i + 1}/${items.length})`,
      Math.round(((i + 1) / items.length) * 55)
    );
  }

  throwIfExportAborted(options.signal, options.shouldAbort, loc);
  options.onProgress?.('GIF…', 70);
  const delayCs = Math.max(2, Math.round(100 / project.fps));
  const rawGif = await raceWithAbort(
    runGifEncode(
      { width: w, height: h, delayCs, frames: gifFrames },
      { signal: options.signal }
    ),
    options.signal,
    options.shouldAbort,
    loc
  );
  throwIfExportAborted(options.signal, options.shouldAbort, loc);

  const gifBlob = assertNonEmptyExportBlob(rawGif, loc, MIN_VALID_EXPORT_BYTES);
  const filename = `${sanitizeName(project.name)}.gif`;
  triggerDownload(gifBlob, filename);
  options.onProgress?.('100%', 100);
  return { filename, blob: gifBlob, mimeType: 'image/gif' };
}

/**
 * 3. Single-File ZIP PNG Sequence (`AbortSignal`, `0`-frame & `< 256 B` hardened)
 */
export async function exportPngSequenceZip(
  project: StudioProject,
  options: {
    hideRoughBlue: boolean;
    transparentBg: boolean;
    allScenes?: boolean;
    locale?: StudioLocale;
    signal?: AbortSignal;
    shouldAbort?: () => boolean;
    onProgress?: ProgressCallback;
  }
): Promise<{ filename: string; blob: Blob; mimeType: string }> {
  const loc = getActiveLocale(options.locale);
  throwIfExportAborted(options.signal, options.shouldAbort, loc);

  const allScenes = options.allScenes ?? false;
  const items = collectRenderItems(project, allScenes);
  assertHasDrawableExportItems(project, items, allScenes, loc);

  const entries: ZipEntryInput[] = [];
  const base = sanitizeName(project.name);

  for (let i = 0; i < items.length; i++) {
    throwIfExportAborted(options.signal, options.shouldAbort, loc);
    const it = items[i];
    const c = await renderFrameComposite(project, it.frame, {
      hideRoughBlue: options.hideRoughBlue,
      transparentBg: options.transparentBg,
      scene: it.scene,
      frameIndexInScene: it.indexInScene,
    });
    let pngBytes: Uint8Array;
    try {
      const png = await canvasToPngBlob(c);
      pngBytes = new Uint8Array(await png.arrayBuffer());
    } finally {
      zeroCanvas(c);
    }
    entries.push({
      name: `${base}_${String(i + 1).padStart(4, '0')}.png`,
      data: pngBytes,
    });
    options.onProgress?.(
      `PNG (${i + 1}/${items.length})`,
      Math.round(((i + 1) / items.length) * 90)
    );
  }

  throwIfExportAborted(options.signal, options.shouldAbort, loc);
  const zipBlob = assertNonEmptyExportBlob(buildZipBlob(entries), loc, MIN_VALID_EXPORT_BYTES);
  const filename = `${base}_png_dizisi.zip`;
  triggerDownload(zipBlob, filename);
  options.onProgress?.('100%', 100);
  return { filename, blob: zipBlob, mimeType: 'application/zip' };
}

/**
 * 4. Game-Engine Sprite Sheet (PNG Atlas + JSON metadata inside one ZIP)
 */
export async function exportSpriteSheetZip(
  project: StudioProject,
  options: {
    hideRoughBlue: boolean;
    transparentBg: boolean;
    cellWidth?: number;
    allScenes?: boolean;
    locale?: StudioLocale;
    signal?: AbortSignal;
    shouldAbort?: () => boolean;
    onProgress?: ProgressCallback;
  }
): Promise<{ filename: string; blob: Blob; mimeType: string }> {
  const loc = getActiveLocale(options.locale);
  throwIfExportAborted(options.signal, options.shouldAbort, loc);

  const allScenes = options.allScenes ?? false;
  const items = collectRenderItems(project, allScenes);
  assertHasDrawableExportItems(project, items, allScenes, loc);
  const count = items.length;

  const cellW = options.cellWidth ?? Math.min(512, project.width);
  const cellH = Math.max(16, Math.round((project.height / Math.max(1, project.width)) * cellW));
  const cols = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / cols);

  const sheet = document.createElement('canvas');
  sheet.width = cols * cellW;
  sheet.height = rows * cellH;
  const sctx = sheet.getContext('2d')!;

  const metaFrames: { frame: number; x: number; y: number; w: number; h: number; hold: number }[] = [];

  try {
    for (let i = 0; i < count; i++) {
      throwIfExportAborted(options.signal, options.shouldAbort, loc);
      const it = items[i];
      const c = await renderFrameComposite(project, it.frame, {
        width: cellW,
        height: cellH,
        hideRoughBlue: options.hideRoughBlue,
        transparentBg: options.transparentBg,
        scene: it.scene,
        frameIndexInScene: it.indexInScene,
      });
      try {
        const col = i % cols;
        const row = Math.floor(i / cols);
        sctx.drawImage(c, col * cellW, row * cellH);
        metaFrames.push({
          frame: i,
          x: col * cellW,
          y: row * cellH,
          w: cellW,
          h: cellH,
          hold: it.frame.hold,
        });
      } finally {
        zeroCanvas(c);
      }
      options.onProgress?.(
        `Sprite (${i + 1}/${count})`,
        Math.round(((i + 1) / count) * 85)
      );
    }

    throwIfExportAborted(options.signal, options.shouldAbort, loc);
    const pngBlob = await canvasToPngBlob(sheet);
    throwIfExportAborted(options.signal, options.shouldAbort, loc);

    const base = sanitizeName(project.name);
    const metaJson = JSON.stringify(
      {
        studio: 'INKTROPE Animation Studio',
        name: project.name,
        fps: project.fps,
        columns: cols,
        rows,
        cellSize: { width: cellW, height: cellH },
        sheetSize: { width: sheet.width, height: sheet.height },
        frames: metaFrames,
      },
      null,
      2
    );

    const zipBlob = assertNonEmptyExportBlob(
      buildZipBlob([
        { name: `${base}_spritesheet.png`, data: new Uint8Array(await pngBlob.arrayBuffer()) },
        { name: `${base}_spritesheet.json`, data: new TextEncoder().encode(metaJson) },
      ]),
      loc,
      MIN_VALID_EXPORT_BYTES
    );

    const filename = `${base}_spritesheet.zip`;
    triggerDownload(zipBlob, filename);
    options.onProgress?.('100%', 100);
    return { filename, blob: zipBlob, mimeType: 'application/zip' };
  } finally {
    zeroCanvas(sheet);
  }
}

/**
 * 5. Printable A4 Pocket Flipbook PDF (with Turkish glyphs, `frame.hold` fidelity, `AbortSignal` & `0x0` canvas cleanup)
 */
export async function exportPrintableFlipbookPdf(
  project: StudioProject,
  options: {
    hideRoughBlue: boolean;
    allScenes?: boolean;
    locale?: StudioLocale;
    signal?: AbortSignal;
    shouldAbort?: () => boolean;
    onProgress?: ProgressCallback;
  }
): Promise<{ filename: string; blob: Blob; mimeType: string }> {
  const loc = getActiveLocale(options.locale);
  throwIfExportAborted(options.signal, options.shouldAbort, loc);

  const allScenes = options.allScenes ?? false;
  const items = collectRenderItems(project, allScenes);
  assertHasDrawableExportItems(project, items, allScenes, loc);

  const canvases: HTMLCanvasElement[] = [];
  const holds: number[] = [];

  try {
    for (let i = 0; i < items.length; i++) {
      throwIfExportAborted(options.signal, options.shouldAbort, loc);
      const it = items[i];
      const targetW = Math.min(800, project.width);
      const targetH = Math.max(16, Math.round((project.height / Math.max(1, project.width)) * targetW));
      const c = await renderFrameComposite(project, it.frame, {
        width: targetW,
        height: targetH,
        hideRoughBlue: options.hideRoughBlue,
        scene: it.scene,
        frameIndexInScene: it.indexInScene,
      });
      canvases.push(c);
      holds.push(Math.max(1, it.frame.hold));
      options.onProgress?.(
        `PDF (${i + 1}/${items.length})`,
        Math.round(((i + 1) / items.length) * 75)
      );
    }

    throwIfExportAborted(options.signal, options.shouldAbort, loc);
    options.onProgress?.('PDF…', 88);
    const { generateFlipbookPdfBlob } = await import('./flipbookPdf');
    const rawPdf = await generateFlipbookPdfBlob(canvases, project.name, project.fps, {
      holds,
      locale: loc,
      signal: options.signal,
      shouldAbort: options.shouldAbort,
    });
    throwIfExportAborted(options.signal, options.shouldAbort, loc);

    const pdfBlob = assertNonEmptyExportBlob(rawPdf, loc, MIN_VALID_EXPORT_BYTES);
    const filename = `${sanitizeName(project.name)}_A4_flipbook.pdf`;
    triggerDownload(pdfBlob, filename);
    options.onProgress?.('100%', 100);
    return { filename, blob: pdfBlob, mimeType: 'application/pdf' };
  } finally {
    for (const c of canvases) {
      zeroCanvas(c);
    }
  }
}

/**
 * 6. Canonical Portable Single-File Project Backup (`.inktrope.zip`)
 * Delegates 100% to `portableVaultArchive.exportPortableBackupZip` (including `MasterRig` packaging)
 * while adding optional `AbortSignal` / `shouldAbort` cancellation and `< 256 B` output verification.
 */
export async function exportPortableBackupZip(
  project: StudioProject,
  onProgress?: ProgressCallback,
  cancelOpts?: ExportCancellationOptions & { locale?: StudioLocale }
): Promise<{ filename: string; blob: Blob; mimeType: string }> {
  const loc = getActiveLocale(cancelOpts?.locale);
  throwIfExportAborted(cancelOpts?.signal, cancelOpts?.shouldAbort, loc);

  const guardedProgress: ProgressCallback = (label, pct) => {
    throwIfExportAborted(cancelOpts?.signal, cancelOpts?.shouldAbort, loc);
    onProgress?.(label, pct);
  };

  const res = await canonicalExportPortableBackupZip(project, guardedProgress);
  throwIfExportAborted(cancelOpts?.signal, cancelOpts?.shouldAbort, loc);
  assertNonEmptyExportBlob(res.blob, loc, MIN_VALID_EXPORT_BYTES);
  return res;
}


export interface ExportVideoWithBoostOrLocalOptions {
  recipe: BoostRecipeInput;
  frameCount: number;
  width: number;
  height: number;
  fps: number;
  renderFrame?: (frameIndex: number) => Promise<Uint8Array> | Uint8Array;
  audioWavBytes?: Uint8Array | null;
  assets?: Record<string, BoostBinaryAsset | null | undefined>;
  filename?: string;
  baseUrl?: string;
  serverMuxUrl?: string;
  userAgent?: string;
  headers?: Record<string, string>;
  fetchFn?: FetchLike;
  opfsHandle?: OpfsAccessHandleLike;
  pollTimeoutMs?: number;
  pollIntervalMs?: number;
  maxRecipeBytes?: number;
  compactRecipe?: boolean;
  signal?: AbortSignal;
  shouldAbort?: () => boolean;
  onProgress?: ProgressCallback;
  onBoostProgress?: (progress: BoostJobProgress) => void;
}

export interface ExportVideoWithBoostOrLocalResult {
  source: 'cloud-boost' | 'local-streamed';
  mode: 'cloud-boost' | VideoMuxMode;
  filename: string;
  blob?: Blob;
  outputUrl?: string;
  jobId?: string;
  sha256?: string;
  recipeBytes: number;
  totalBytesWritten?: number;
  peakMemoryBytes?: number;
  frameCount: number;
  durationSec: number;
  fallbackReason?: string;
}

/**
 * Faz 7 Unified Cloud-Boost + Local OPFS-Streamed Video Export:
 * - Submits the FilmProjectGraph / Recipe-JSON (<= 2 MiB ceiling) via `submitAndPollBoostRender`
 *   with a 210s poll window.
 * - Automatically downgrades to local `exportVideoStreamed` (`OpfsStreamingWriter` <= 150 MiB +
 *   Safari <26 mux routing) whenever the server returns `{ fallback: 'local-webcodecs' }`,
 *   times out, or is offline/unavailable.
 */
export async function exportVideoWithBoostOrLocal(
  options: ExportVideoWithBoostOrLocalOptions
): Promise<ExportVideoWithBoostOrLocalResult> {
  throwIfExportAborted(options.signal, options.shouldAbort);

  if (!Number.isFinite(options.frameCount) || options.frameCount < 1) {
    throw new Error('exportVideoWithBoostOrLocal requires a finite frameCount >= 1.');
  }

  const safeFps = Number.isFinite(options.fps) && options.fps > 0 ? options.fps : 30;
  const frameCount = Math.floor(options.frameCount);
  const durationSec = frameCount / safeFps;
  const filename =
    options.filename && options.filename.trim().length > 0
      ? options.filename.trim()
      : 'kagit-boost-export.mp4';

  const linkedAbort = createLinkedAbortController(options.signal, options.shouldAbort);
  const effectiveSignal = linkedAbort.controller.signal;

  try {
    const boostResult = await submitAndPollBoostRender({
      recipe: options.recipe,
      baseUrl: options.baseUrl,
      audio: options.audioWavBytes ?? null,
      audioFilename: options.audioWavBytes ? 'audio.wav' : undefined,
      assets: options.assets,
      headers: options.headers,
      signal: effectiveSignal,
      fetchFn: options.fetchFn,
      pollTimeoutMs: options.pollTimeoutMs ?? BOOST_POLL_TIMEOUT_MS,
      pollIntervalMs: options.pollIntervalMs,
      maxRecipeBytes: options.maxRecipeBytes ?? BOOST_RECIPE_MAX_BYTES,
      compactRecipe: options.compactRecipe,
      onProgress: (progress) => {
        if (isAbortRequested(options.signal, options.shouldAbort)) {
          linkedAbort.controller.abort();
        }
        options.onBoostProgress?.(progress);
        if (typeof progress.progress === 'number') {
          options.onProgress?.(
            `Cloud Boost (${progress.status})`,
            Math.max(0, Math.min(100, Math.round(progress.progress * 100)))
          );
        }
      },
    });

    throwIfExportAborted(effectiveSignal, options.shouldAbort);

    if (boostResult.status === 'completed') {
      let fetchedBlob: Blob | undefined;
      const fetchImpl = options.fetchFn ?? (typeof fetch === 'function' ? fetch : undefined);
      if (fetchImpl && boostResult.outputUrl) {
        try {
          const res = await fetchImpl(boostResult.outputUrl, { signal: effectiveSignal });
          throwIfExportAborted(effectiveSignal, options.shouldAbort);
          if (res.ok) {
            const buf = await res.arrayBuffer();
            throwIfExportAborted(effectiveSignal, options.shouldAbort);
            if (buf.byteLength > 0) {
              fetchedBlob = new Blob([buf], { type: 'video/mp4' });
            }
          }
        } catch (err) {
          if (
            isAbortLikeError(err) ||
            isAbortRequested(effectiveSignal, options.shouldAbort)
          ) {
            throw isExportCancelledError(err) ? err : new ExportCancelledError();
          }
          // Keep outputUrl when remote output is cross-origin or fetched separately by caller
        }
      }

      return {
        source: 'cloud-boost',
        mode: 'cloud-boost',
        filename,
        blob: fetchedBlob,
        outputUrl: boostResult.outputUrl,
        jobId: boostResult.jobId,
        sha256: boostResult.sha256,
        recipeBytes: boostResult.recipeBytes,
        frameCount,
        durationSec,
      };
    }

    if (!options.renderFrame) {
      throw new Error(
        'exportVideoWithBoostOrLocal: renderFrame callback is required when falling back to local streamed export.'
      );
    }

    const renderFrame = options.renderFrame;
    const localResult = await exportVideoStreamed({
      frameCount,
      width: options.width,
      height: options.height,
      fps: safeFps,
      renderFrame: (frameIndex) => {
        if (isAbortRequested(effectiveSignal, options.shouldAbort)) {
          linkedAbort.controller.abort();
          throw new ExportCancelledError();
        }
        return renderFrame(frameIndex);
      },
      audioWavBytes: options.audioWavBytes,
      filename,
      userAgent: options.userAgent,
      serverMuxUrl: options.serverMuxUrl,
      fetchFn: options.fetchFn as typeof fetch | undefined,
      opfsHandle: options.opfsHandle,
      signal: effectiveSignal,
      onProgress: (progress01) => {
        if (isAbortRequested(effectiveSignal, options.shouldAbort)) {
          linkedAbort.controller.abort();
          throw new ExportCancelledError();
        }
        options.onProgress?.('Local Streamed Export', Math.round(progress01 * 100));
      },
    });

    const fallbackReason =
      boostResult.status === 'fallback'
        ? boostResult.reason
        : boostResult.status === 'failed'
          ? boostResult.reason ?? boostResult.error
          : 'timeout';

    return {
      source: 'local-streamed',
      mode: localResult.mode,
      filename: localResult.filename,
      blob: localResult.blob,
      recipeBytes: boostResult.recipeBytes,
      totalBytesWritten: localResult.totalBytesWritten,
      peakMemoryBytes: localResult.peakMemoryBytes,
      frameCount: localResult.frameCount,
      durationSec: localResult.durationSec,
      fallbackReason,
    };
  } finally {
    linkedAbort.cleanup();
  }
}

import { scopeEpochGuard } from './scopeEpochGuard';
import {
  ExportCancelledError,
  detectVideoExportSupport,
  encodeFramesToMp4WebCodecs,
  isExportCancelledError,
  pickBestMediaRecorderFormat,
} from './videoExportEngine';

/**
 * Ultra-lightweight 480p Drawing Process Timelapse Recorder (`VETO-S2-12` Session-Purge Hardened).
 * - Keeps up to 120 compressed JPEG stroke snapshots (~3-4 MB RAM max).
 * - Encodes a frame-accurate fastStart H.264 MP4 process video via WebCodecs (with MediaRecorder fallback
 *   ONLY when WebCodecs is unsupported — NEVER on `ExportCancelledError`, `VETO-S3-08`).
 * - Registers a `scopeEpochGuard.registerSessionPurgeHook` so sign-out, account switch, or KVKK erasure
 *   immediately wipes all in-memory stroke blobs and invalidates any in-flight `toBlob` capture so Alice's
 *   drawing history can NEVER leak into Bob's vault!
 */
const MAX_SNAPSHOTS = 120;
const MIN_VALID_TIMELAPSE_BYTES = 256;

export interface TimelapseExportOptions {
  signal?: AbortSignal;
  shouldAbort?: () => boolean;
  skipDownload?: boolean;
}

function throwIfTimelapseAborted(
  signal?: AbortSignal,
  shouldAbort?: () => boolean
): void {
  if (signal?.aborted || shouldAbort?.()) {
    throw new ExportCancelledError();
  }
}

function sleepAbortable(
  ms: number,
  signal?: AbortSignal,
  shouldAbort?: () => boolean
): Promise<void> {
  throwIfTimelapseAborted(signal, shouldAbort);
  return new Promise<void>((resolve, reject) => {
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(new ExportCancelledError());
    };
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      if (signal) signal.removeEventListener('abort', onAbort);
      if (signal?.aborted || shouldAbort?.()) {
        reject(new ExportCancelledError());
      } else {
        resolve();
      }
    }, Math.max(0, ms));
    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }
  });
}

class DrawingTimelapseRecorder {
  private projectId: string | null = null;
  private snapshots: Blob[] = [];
  private targetW = 640;
  private targetH = 360;
  private tempCanvas: HTMLCanvasElement | null = null;
  private purgeGeneration = 0;
  private activeExportAbort: AbortController | null = null;

  public setProject(projectId: string | null): void {
    if (projectId !== this.projectId) {
      this.purgeGeneration += 1;
      this.projectId = projectId;
      this.snapshots = [];
      this.releaseTempCanvas();
    }
  }

  public getProjectId(): string | null {
    return this.projectId;
  }

  public getCount(): number {
    return this.snapshots.length;
  }

  public clear(): void {
    this.purgeGeneration += 1;
    this.snapshots = [];
    this.releaseTempCanvas();
  }

  /**
   * Immediate cross-account / sign-out / KVKK wipe (`VETO-S2-12`):
   * Aborts any running timelapse export, invalidates in-flight `captureCanvas` callbacks,
   * clears `projectId` + `snapshots`, and zeroes `tempCanvas` (`0x0`).
   */
  public purgeSession(): void {
    this.purgeGeneration += 1;
    if (this.activeExportAbort && !this.activeExportAbort.signal.aborted) {
      try {
        this.activeExportAbort.abort(new ExportCancelledError());
      } catch {
        // ignore abort listener errors
      }
    }
    this.activeExportAbort = null;
    this.projectId = null;
    this.snapshots.length = 0;
    this.snapshots = [];
    this.releaseTempCanvas();
  }

  private releaseTempCanvas(): void {
    if (this.tempCanvas) {
      try {
        this.tempCanvas.width = 0;
        this.tempCanvas.height = 0;
      } catch {
        // ignore non-DOM stubs
      }
      this.tempCanvas = null;
    }
  }

  public async captureCanvas(source: HTMLCanvasElement): Promise<void> {
    if (typeof document === 'undefined' || source.width === 0 || source.height === 0) return;

    const capturedGen = this.purgeGeneration;
    const capturedProjectId = this.projectId;
    const scopeTicket = scopeEpochGuard.captureTicket('scope');

    const aspect = source.height / source.width;
    this.targetW = 640;
    this.targetH = Math.max(240, Math.floor((this.targetW * aspect) / 2) * 2);
    if (!this.tempCanvas) this.tempCanvas = document.createElement('canvas');
    this.tempCanvas.width = this.targetW;
    this.tempCanvas.height = this.targetH;
    const ctx = this.tempCanvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(source, 0, 0, this.targetW, this.targetH);

    const canvasRef = this.tempCanvas;
    const blob = await new Promise<Blob | null>((resolve) =>
      canvasRef.toBlob((b) => resolve(b), 'image/jpeg', 0.78)
    );
    if (!blob || blob.size === 0) return;

    // Drop late-resolving stroke snapshot if session scope or active project changed mid-encode!
    if (
      this.purgeGeneration !== capturedGen ||
      this.projectId !== capturedProjectId ||
      !scopeTicket.isCurrentScope()
    ) {
      return;
    }

    if (this.snapshots.length >= MAX_SNAPSHOTS) {
      this.snapshots = this.snapshots.filter((_, idx) => idx % 2 === 0 || idx > MAX_SNAPSHOTS - 16);
    }
    this.snapshots.push(blob);
  }

  public async exportVideo(
    projectName: string,
    onProgress?: (label: string, pct: number) => void,
    options?: TimelapseExportOptions
  ): Promise<{ filename: string; blob: Blob; mimeType: string }> {
    throwIfTimelapseAborted(options?.signal, options?.shouldAbort);

    if (this.snapshots.length < 2) {
      throw new Error('Timelapse requires at least 2 stroke snapshots.');
    }

    const sessionCtrl = new AbortController();
    this.activeExportAbort = sessionCtrl;
    const forwardAbort = () => {
      if (!sessionCtrl.signal.aborted) {
        sessionCtrl.abort(new ExportCancelledError());
      }
    };
    if (options?.signal) {
      if (options.signal.aborted) forwardAbort();
      else options.signal.addEventListener('abort', forwardAbort, { once: true });
    }
    const combinedShouldAbort = () =>
      Boolean(sessionCtrl.signal.aborted || options?.signal?.aborted || options?.shouldAbort?.());

    const snapshotsCopy = this.snapshots.slice();
    const exportW = this.targetW;
    const exportH = this.targetH;
    const safeBase = projectName.replace(/[^\w\u00C0-\u024F-]+/g, '_') || 'inktrope';
    const support = detectVideoExportSupport();

    try {
      // Primary Path: Frame-accurate WebCodecs H.264 MP4 (`fastStart`, zero `moof` fragments!)
      if (support.webCodecsMp4) {
        const fps = 24;
        const holdPerSnap = Math.max(1, Math.min(4, Math.round(72 / snapshotsCopy.length)));
        const finalHold = 18; // ~0.75s hold on completed artwork
        const totalFrames = snapshotsCopy.length * holdPerSnap + finalHold;

        let cachedSnapIdx = -1;
        let cachedBmp: ImageBitmap | null = null;

        try {
          const mp4Blob = await encodeFramesToMp4WebCodecs({
            width: exportW,
            height: exportH,
            fps,
            totalFrames,
            signal: sessionCtrl.signal,
            shouldAbort: combinedShouldAbort,
            onProgress: (done, total) => {
              throwIfTimelapseAborted(sessionCtrl.signal, combinedShouldAbort);
              onProgress?.(`MP4 (${done}/${total})`, Math.round((done / total) * 94));
            },
            drawFrame: async (fctx, i, fw, fh) => {
              throwIfTimelapseAborted(sessionCtrl.signal, combinedShouldAbort);
              const snapIdx = Math.min(
                snapshotsCopy.length - 1,
                Math.floor(i / holdPerSnap)
              );
              if (snapIdx !== cachedSnapIdx) {
                if (cachedBmp) cachedBmp.close();
                cachedBmp = await createImageBitmap(snapshotsCopy[snapIdx]);
                cachedSnapIdx = snapIdx;
              }
              if (cachedBmp) {
                fctx.drawImage(cachedBmp, 0, 0, fw, fh);
              }
            },
          });

          if (mp4Blob !== null) {
            throwIfTimelapseAborted(sessionCtrl.signal, combinedShouldAbort);
            if (mp4Blob.size < MIN_VALID_TIMELAPSE_BYTES) {
              throw new Error('Timelapse output is empty or truncated.');
            }
            const filename = `${safeBase}_timelapse.mp4`;
            if (!options?.skipDownload) {
              this.triggerBlobDownload(mp4Blob, filename);
            }
            onProgress?.('MP4!', 100);
            return { filename, blob: mp4Blob, mimeType: 'video/mp4' };
          }
        } catch (err) {
          // VETO-S3-08: NEVER fall back to MediaRecorder when cancelled!
          if (isExportCancelledError(err) || combinedShouldAbort()) {
            throw isExportCancelledError(err) ? err : new ExportCancelledError();
          }
          throw err;
        } finally {
          if (cachedBmp) {
            try {
              (cachedBmp as ImageBitmap).close();
            } catch {
              // ignore already closed
            }
            cachedBmp = null;
          }
        }
      }

      throwIfTimelapseAborted(sessionCtrl.signal, combinedShouldAbort);

      // Fallback Path (ONLY when WebCodecs is unavailable): MediaRecorder prioritizing MP4 BEFORE WebM
      const chosen = pickBestMediaRecorderFormat(false);
      if (!chosen || typeof document === 'undefined') {
        throw new Error('Video recording is not supported in this browser.');
      }

      const c = document.createElement('canvas');
      c.width = exportW;
      c.height = exportH;
      const ctx = c.getContext('2d')!;

      let stream: MediaStream | null = null;
      let recorder: MediaRecorder | null = null;

      try {
        stream = c.captureStream(24);
        recorder = new MediaRecorder(stream, {
          mimeType: chosen.mime,
          videoBitsPerSecond: 2_800_000,
        });
        const chunks: Blob[] = [];
        recorder.ondataavailable = (e) => {
          if (e.data.size > 0) chunks.push(e.data);
        };

        const done = new Promise<Blob>((resolve, reject) => {
          recorder!.onstop = () => resolve(new Blob(chunks, { type: chosen.mime }));
          recorder!.onerror = () => reject(new Error('MediaRecorder error during timelapse export.'));
        });

        recorder.start(100);
        const stepMs = Math.max(45, Math.min(180, Math.round(7000 / snapshotsCopy.length)));

        for (let i = 0; i < snapshotsCopy.length; i++) {
          throwIfTimelapseAborted(sessionCtrl.signal, combinedShouldAbort);
          onProgress?.(
            `${i + 1}/${snapshotsCopy.length}`,
            Math.round(((i + 1) / snapshotsCopy.length) * 90)
          );
          const bmp = await createImageBitmap(snapshotsCopy[i]);
          try {
            ctx.drawImage(bmp, 0, 0, c.width, c.height);
          } finally {
            bmp.close();
          }
          await sleepAbortable(stepMs, sessionCtrl.signal, combinedShouldAbort);
        }
        await sleepAbortable(900, sessionCtrl.signal, combinedShouldAbort);
        if (recorder.state !== 'inactive') {
          recorder.stop();
        }
        const outBlob = await done;
        throwIfTimelapseAborted(sessionCtrl.signal, combinedShouldAbort);
        if (outBlob.size < MIN_VALID_TIMELAPSE_BYTES) {
          throw new Error('Timelapse output is empty or truncated.');
        }
        onProgress?.('100%', 100);

        const filename = `${safeBase}_timelapse.${chosen.ext}`;
        if (!options?.skipDownload) {
          this.triggerBlobDownload(outBlob, filename);
        }
        return { filename, blob: outBlob, mimeType: chosen.mime };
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
        c.width = 0;
        c.height = 0;
      }
    } finally {
      if (options?.signal) {
        options.signal.removeEventListener('abort', forwardAbort);
      }
      if (this.activeExportAbort === sessionCtrl) {
        this.activeExportAbort = null;
      }
    }
  }

  private triggerBlobDownload(blob: Blob, filename: string): void {
    if (typeof document === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
      return;
    }
    const url = URL.createObjectURL(blob);
    try {
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body?.appendChild?.(a);
      a.click?.();
      a.remove?.();
    } finally {
      const timer = setTimeout(() => {
        try {
          URL.revokeObjectURL(url);
        } catch {
          // ignore
        }
      }, 4000);
      if (typeof (timer as unknown as { unref?: () => void })?.unref === 'function') {
        (timer as unknown as { unref: () => void }).unref();
      }
    }
  }
}

export const timelapseRecorder = new DrawingTimelapseRecorder();

// VETO-S2-12: Automatically purge RAM timelapse snapshots on sign-out, account switch, or KVKK erasure!
scopeEpochGuard.registerSessionPurgeHook(() => {
  timelapseRecorder.purgeSession();
});

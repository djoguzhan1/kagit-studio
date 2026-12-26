import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';
import {
  AlertCircle,
  Camera,
  Loader2,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import type { InktropeActor } from '../../types/studio';
import { useStudioStore } from '../../store/useStudioStore';
import { useT, useTFmt } from '../../i18n/translations';
import {
  isMediaIntakeAbortError,
  MediaIntakeError,
  releaseCanvasMemory,
  resetFileInput,
} from '../../platform/mediaIntakeGate';
import { StaleScopeEpochError } from '../../platform/scopeEpochGuard';
import {
  acquireManagedUserMedia,
  classifyMediaCaptureError,
  mediaFailureToTranslationKey,
  type ManagedMediaLease,
} from '../../platform/mediaCaptureGuard';
import { AtelierButton } from '../ui/AtelierButton';

type DropzoneBusyMode = 'none' | 'file' | 'sample' | 'camera-opening' | 'camera-capturing';

export interface DrawingDropzoneProps {
  id?: string;
  compact?: boolean;
  variant?: 'default' | 'hero';
  showSampleButton?: boolean;
  onActorCreated?: (actor: InktropeActor) => void;
}

/**
 * Single primary drawing invitation (`DrawingDropzone.tsx`).
 * Runs genuine `mediaIntakeGate` validation + original blob persistence only:
 * zero fake cleanup, zero fake AI preview, zero fake progress percentages.
 */
export function DrawingDropzone({
  id,
  compact = false,
  variant = 'default',
  showSampleButton = true,
  onActorCreated,
}: DrawingDropzoneProps) {
  const { intakeDrawingFile, loadSampleActor, notify } = useStudioStore();
  const t = useT();
  const tf = useTFmt();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const cameraLeaseRef = useRef<ManagedMediaLease | null>(null);
  const cameraAbortRef = useRef<AbortController | null>(null);
  const captureTokenRef = useRef(0);
  const busyModeRef = useRef<DropzoneBusyMode>('none');
  const dragDepthRef = useRef(0);
  const mountedRef = useRef(true);

  const [dragActive, setDragActive] = useState(false);
  const [busyMode, setBusyModeState] = useState<DropzoneBusyMode>('none');
  const [cameraOpen, setCameraOpen] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  const getBusyMode = useCallback((): DropzoneBusyMode => busyModeRef.current, []);

  const setBusyMode = useCallback((next: DropzoneBusyMode) => {
    busyModeRef.current = next;
    if (mountedRef.current) {
      setBusyModeState(next);
    }
  }, []);

  const stopCameraSafely = useCallback(
    (opts?: { invalidateCapture?: boolean }) => {
      const invalidateCapture = opts?.invalidateCapture !== false;
      if (invalidateCapture) {
        captureTokenRef.current += 1;
        if (busyModeRef.current === 'camera-capturing') {
          setBusyMode('none');
        }
      }
      cameraAbortRef.current?.abort();
      cameraAbortRef.current = null;
      if (cameraLeaseRef.current) {
        cameraLeaseRef.current.release();
        cameraLeaseRef.current = null;
      }
      if (videoRef.current) {
        try {
          videoRef.current.srcObject = null;
        } catch {
          // ignore detached video nodes
        }
      }
      if (mountedRef.current) {
        setCameraOpen(false);
      }
    },
    [setBusyMode]
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stopCameraSafely();
    };
  }, [stopCameraSafely]);

  useEffect(() => {
    if (!cameraOpen) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        stopCameraSafely();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [cameraOpen, stopCameraSafely]);

  const handleIngestFile = useCallback(
    async (
      file: File | Blob,
      sourceKind: 'digital-file' | 'paper-photo',
      opts?: { allowFromCamera?: boolean }
    ) => {
      if (!mountedRef.current) return;
      const allowFromCamera = Boolean(opts?.allowFromCamera);
      if (
        busyModeRef.current !== 'none' &&
        !(allowFromCamera && busyModeRef.current === 'camera-capturing')
      ) {
        return;
      }
      setErrorText(null);
      setBusyMode('file');
      try {
        const actor = await intakeDrawingFile(file, sourceKind);
        if (!mountedRef.current) return;
        notify(tf('dropzoneAddedToast', { name: actor.name }), 'ok');
        onActorCreated?.(actor);
      } catch (err) {
        if (!mountedRef.current) return;
        if (err instanceof StaleScopeEpochError || isMediaIntakeAbortError(err)) {
          return;
        }
        if (err instanceof MediaIntakeError) {
          setErrorText(t(err.translationKey));
        } else {
          setErrorText(t('dropzoneErrSaveFailed'));
        }
      } finally {
        if (mountedRef.current) {
          setBusyMode('none');
        }
      }
    },
    [intakeDrawingFile, notify, onActorCreated, setBusyMode, t, tf]
  );

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    resetFileInput(e.target);
    if (!file) return;
    void handleIngestFile(file, 'digital-file');
  };

  const hasDraggedFiles = (e: DragEvent<HTMLDivElement>): boolean =>
    Boolean(e.dataTransfer?.types && Array.from(e.dataTransfer.types).includes('Files'));

  const handleDragEnter = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!hasDraggedFiles(e)) return;
    dragDepthRef.current += 1;
    setDragActive(true);
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!hasDraggedFiles(e)) {
      if (e.dataTransfer) {
        e.dataTransfer.dropEffect = 'none';
      }
      return;
    }
    if (e.dataTransfer) {
      e.dataTransfer.dropEffect = 'copy';
    }
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (dragDepthRef.current === 0) return;
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setDragActive(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current = 0;
    setDragActive(false);
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    void handleIngestFile(file, 'digital-file');
  };

  const handleTrySample = async () => {
    if (busyModeRef.current !== 'none') return;
    setErrorText(null);
    setBusyMode('sample');
    try {
      const actor = await loadSampleActor();
      if (!mountedRef.current) return;
      notify(tf('dropzoneAddedToast', { name: actor.name }), 'ok');
      onActorCreated?.(actor);
    } catch (err) {
      if (!mountedRef.current) return;
      if (err instanceof StaleScopeEpochError || isMediaIntakeAbortError(err)) {
        return;
      }
      if (err instanceof MediaIntakeError) {
        setErrorText(t(err.translationKey));
      } else {
        setErrorText(t('dropzoneSampleLoadErr'));
      }
    } finally {
      if (mountedRef.current) {
        setBusyMode('none');
      }
    }
  };

  const handleOpenCamera = async () => {
    if (busyModeRef.current !== 'none') return;
    stopCameraSafely();
    setErrorText(null);
    setBusyMode('camera-opening');
    const ac = new AbortController();
    cameraAbortRef.current = ac;
    try {
      const lease = await acquireManagedUserMedia(
        { video: { facingMode: { ideal: 'environment' } }, audio: false },
        {
          signal: ac.signal,
          bindNavEpoch: true,
          onHardwareTrackEnded: () => {
            stopCameraSafely();
            if (mountedRef.current) {
              setErrorText(t('camErrBusy'));
            }
          },
        }
      );
      if (!mountedRef.current || ac.signal.aborted) {
        lease.release();
        return;
      }
      cameraLeaseRef.current = lease;
      setCameraOpen(true);
      requestAnimationFrame(() => {
        if (videoRef.current && cameraLeaseRef.current === lease) {
          videoRef.current.srcObject = lease.stream;
          void videoRef.current.play().catch(() => undefined);
        }
      });
    } catch (err) {
      if (!mountedRef.current) return;
      const kind = classifyMediaCaptureError(err);
      if (kind !== 'aborted') {
        setErrorText(t(mediaFailureToTranslationKey(kind, 'camera')));
      }
    } finally {
      if (mountedRef.current && getBusyMode() === 'camera-opening') {
        setBusyMode('none');
      }
    }
  };

  const handleCaptureCameraFrame = async () => {
    if (busyModeRef.current !== 'none') return;
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setErrorText(t('camErrBusy'));
      return;
    }
    const myToken = ++captureTokenRef.current;
    setBusyMode('camera-capturing');
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    let handedOff = false;
    try {
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        if (mountedRef.current && captureTokenRef.current === myToken) {
          setErrorText(t('dropzoneErrSaveFailed'));
        }
        return;
      }
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const pngBlob = await new Promise<Blob | null>((resolve, reject) => {
        try {
          canvas.toBlob((b) => resolve(b), 'image/png');
        } catch (err) {
          reject(err);
        }
      });
      if (!mountedRef.current || captureTokenRef.current !== myToken) {
        return;
      }
      if (!pngBlob || pngBlob.size <= 0) {
        setErrorText(t('dropzoneErrSaveFailed'));
        return;
      }
      stopCameraSafely({ invalidateCapture: false });
      const capturedName = `${t('dropzonePaperPhotoDefaultName')}.png`;
      const file = new File([pngBlob], capturedName, { type: 'image/png' });
      handedOff = true;
      await handleIngestFile(file, 'paper-photo', { allowFromCamera: true });
    } catch {
      if (mountedRef.current && captureTokenRef.current === myToken && !handedOff) {
        setErrorText(t('dropzoneErrSaveFailed'));
      }
    } finally {
      releaseCanvasMemory(canvas);
      if (
        !handedOff &&
        mountedRef.current &&
        getBusyMode() === 'camera-capturing' &&
        captureTokenRef.current === myToken
      ) {
        setBusyMode('none');
      }
    }
  };

  const isBusy = busyMode !== 'none';
  const isHero = variant === 'hero';

  return (
    <div id={id} className="w-full space-y-3">
      <div
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        data-drag-active={dragActive ? 'true' : 'false'}
        className={`w-full transition-colors ${
          isHero
            ? 'studio-glass sketch-guide-frame rounded-2xl p-4 sm:p-5'
            : `sketch-guide-frame rounded-3xl ${
                compact ? 'px-5 py-6 sm:px-7 sm:py-7' : 'px-6 py-8 sm:px-10 sm:py-10'
              }`
        } ${dragActive ? '!border-accent-sketch bg-accent-sketch/10' : ''}`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          onChange={handleFileInputChange}
          className="sr-only"
          aria-hidden="true"
          tabIndex={-1}
        />

        {cameraOpen ? (
          <div className="mx-auto flex max-w-lg flex-col items-center gap-4 text-center">
            <div className="relative w-full overflow-hidden rounded-2xl border border-line bg-black">
              <video
                ref={videoRef}
                playsInline
                muted
                autoPlay
                aria-label={t('dropzoneCameraPreviewAria')}
                className="aspect-[4/3] w-full object-cover"
              />
            </div>
            <p className="text-xs font-medium text-ink-muted">{t('dropzoneCameraHint')}</p>
            <div className="flex flex-wrap items-center justify-center gap-2.5">
              <AtelierButton
                variant="primary"
                size="md"
                disabled={busyMode === 'camera-capturing'}
                onClick={() => void handleCaptureCameraFrame()}
              >
                <Camera className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{t('dropzoneCameraCaptureBtn')}</span>
              </AtelierButton>
              <AtelierButton variant="secondary" size="md" onClick={() => stopCameraSafely()}>
                <X className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{t('dropzoneCameraCancelBtn')}</span>
              </AtelierButton>
            </div>
          </div>
        ) : isHero ? (
          <div className="mx-auto flex w-full max-w-2xl flex-col gap-3.5 text-left">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-accent-sketch/40 bg-paper text-accent-sketch">
                {isBusy ? (
                  <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
                ) : (
                  <Upload className="h-5 w-5" aria-hidden="true" />
                )}
              </div>
              <div className="min-w-0 space-y-0.5">
                <h2 className="text-base font-extrabold tracking-tight text-ink-primary">
                  {dragActive ? t('dropzoneDragActive') : t('dropzoneHeading')}
                </h2>
                <p className="text-xs leading-relaxed text-ink-muted">
                  {busyMode === 'file' || busyMode === 'sample'
                    ? t('dropzoneValidating')
                    : busyMode === 'camera-opening'
                      ? t('dropzoneCameraOpen')
                      : t('dropzoneSub')}
                </p>
              </div>
            </div>

            <div className="flex w-full flex-col gap-2.5">
              <AtelierButton
                variant="primary"
                size="lg"
                fullWidth
                disabled={isBusy}
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{t('dropzonePickFileBtn')}</span>
              </AtelierButton>

              <div
                className={`grid grid-cols-1 gap-2.5 ${
                  showSampleButton ? 'sm:grid-cols-2' : ''
                }`}
              >
                <AtelierButton
                  variant="secondary"
                  size="md"
                  fullWidth
                  disabled={isBusy}
                  onClick={() => void handleOpenCamera()}
                >
                  <Camera className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
                  <span>{t('dropzoneTakePhotoBtn')}</span>
                </AtelierButton>

                {showSampleButton && (
                  <AtelierButton
                    variant="sketch"
                    size="md"
                    fullWidth
                    disabled={isBusy}
                    onClick={() => void handleTrySample()}
                  >
                    <Sparkles className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
                    <span>{t('dropzoneTrySampleBtn')}</span>
                  </AtelierButton>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="mx-auto flex w-full max-w-2xl flex-col items-center gap-4 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-accent-sketch/40 bg-paper text-accent-sketch">
              {isBusy ? (
                <Loader2 className="h-6 w-6 animate-spin" aria-hidden="true" />
              ) : (
                <Upload className="h-6 w-6" aria-hidden="true" />
              )}
            </div>

            <div className="space-y-1.5">
              <h2
                className={`font-extrabold tracking-tight text-ink-primary ${
                  compact ? 'text-lg sm:text-xl' : 'text-xl sm:text-2xl'
                }`}
              >
                {dragActive ? t('dropzoneDragActive') : t('dropzoneHeading')}
              </h2>
              <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
                {busyMode === 'file' || busyMode === 'sample'
                  ? t('dropzoneValidating')
                  : busyMode === 'camera-opening'
                    ? t('dropzoneCameraOpen')
                    : t('dropzoneSub')}
              </p>
            </div>

            <div className="flex w-full flex-wrap items-center justify-center gap-2.5 pt-1">
              <AtelierButton
                variant="primary"
                size={compact ? 'md' : 'lg'}
                disabled={isBusy}
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{t('dropzonePickFileBtn')}</span>
              </AtelierButton>

              <AtelierButton
                variant="secondary"
                size={compact ? 'md' : 'lg'}
                disabled={isBusy}
                onClick={() => void handleOpenCamera()}
              >
                <Camera className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
                <span>{t('dropzoneTakePhotoBtn')}</span>
              </AtelierButton>

              {showSampleButton && (
                <AtelierButton
                  variant="sketch"
                  size={compact ? 'md' : 'lg'}
                  disabled={isBusy}
                  onClick={() => void handleTrySample()}
                >
                  <Sparkles className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
                  <span>{t('dropzoneTrySampleBtn')}</span>
                </AtelierButton>
              )}
            </div>
          </div>
        )}
      </div>

      {errorText && (
        <div
          role="alert"
          aria-live="assertive"
          className="atelier-pop-in flex items-start justify-between gap-3 rounded-2xl border border-accent-vermilion/60 bg-accent-vermilion/10 px-4 py-3 text-left text-ink-primary"
        >
          <div className="flex min-w-0 items-start gap-2.5">
            <AlertCircle
              className="mt-0.5 h-4 w-4 shrink-0 text-ink-primary"
              aria-hidden="true"
            />
            <p className="text-xs font-semibold leading-relaxed text-ink-primary">{errorText}</p>
          </div>
          <button
            type="button"
            onClick={() => setErrorText(null)}
            aria-label={t('dropzoneErrorDismissAria')}
            className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-xl text-ink-primary transition-colors hover:bg-paper/70"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      )}
    </div>
  );
}

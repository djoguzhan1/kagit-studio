import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  FlipHorizontal2,
  Grid,
  Images,
  Mic,
  RefreshCw,
  Scan,
  Sliders,
  Sparkles,
  Timer,
  Trash2,
  Upload,
} from 'lucide-react';
import { useStudioStore } from '../../store/useStudioStore';
import { KeycapButton } from '../ui/KeycapButton';
import { IrisCameraIcon, OnionLayersIcon } from '../ui/AnimatedStudioIcons';
import { runAutoDetectCorners, runGridSlice, runPaperProcess } from '../../engine/paperWorkerClient';
import type { QuadCorners } from '../../engine/paperWorker';
import { generateSampleA4PaperFile } from '../../engine/starterPresets';
import { canvasToPngBlob, canvasToWebpOrJpegBlob } from '../../engine/db';
import {
  DEFAULT_MAX_INTAKE_IMAGE_BYTES,
  DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
  MediaIntakeError,
  isMediaIntakeAbortError,
  mediaErrorToTranslationKey,
  prepareValidatedStudioImage,
  releaseCanvasMemory,
  resetFileInput,
} from '../../engine/mediaIntakeGate';
import {
  acquireManagedUserMedia,
  classifyMediaCaptureError,
  mediaFailureToTranslationKey,
  stopMediaStreamSafely,
  type ManagedMediaLease,
  type MediaFailureKind,
} from '../../engine/mediaCaptureGuard';
import { scopeEpochGuard } from '../../engine/scopeEpochGuard';
import { soundEngine } from '../../engine/soundEngine';
import { useT, useTFmt, type TranslationKey } from '../../i18n/translations';
import { safeSetPointerCapture } from '../../utils/pointerCapture';

const GRID_PRESETS: ReadonlyArray<{
  id: '1x1' | '2x2' | '3x2' | '4x2' | '3x3';
  cols: number;
  rows: number;
  labelKey: TranslationKey;
}> = [
  { id: '1x1', cols: 1, rows: 1, labelKey: 'paperGrid1x1' },
  { id: '2x2', cols: 2, rows: 2, labelKey: 'paperGrid2x2' },
  { id: '3x2', cols: 3, rows: 2, labelKey: 'paperGrid3x2' },
  { id: '4x2', cols: 4, rows: 2, labelKey: 'paperGrid4x2' },
  { id: '3x3', cols: 3, rows: 3, labelKey: 'paperGrid3x3' },
];

const DEFAULT_CORNERS: QuadCorners = [
  { x: 0.04, y: 0.04 },
  { x: 0.96, y: 0.04 },
  { x: 0.96, y: 0.96 },
  { x: 0.04, y: 0.96 },
];

const MAX_BATCH_PHOTOS = 50;
const PAPER_SCAN_DECODE_MAX_DIM = 2048;

interface QueuedPhoto {
  id: string;
  file: File;
  name: string;
  previewUrl: string;
  corners: QuadCorners;
}

function cloneCorners(c: QuadCorners): QuadCorners {
  return [
    { x: c[0].x, y: c[0].y },
    { x: c[1].x, y: c[1].y },
    { x: c[2].x, y: c[2].y },
    { x: c[3].x, y: c[3].y },
  ];
}

export function samplePaperCornerColor(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  fallbackColor: string
): string {
  if (w <= 0 || h <= 0 || rgba.length < w * h * 4) return fallbackColor;
  const corners: ReadonlyArray<[number, number]> = [
    [0, 0],
    [w - 1, 0],
    [0, h - 1],
    [w - 1, h - 1],
  ];
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let count = 0;
  for (const [cx, cy] of corners) {
    const idx = (cy * w + cx) * 4;
    if (rgba[idx + 3] >= 128) {
      rSum += rgba[idx];
      gSum += rgba[idx + 1];
      bSum += rgba[idx + 2];
      count++;
    }
  }
  if (count === 0) return fallbackColor;
  return `rgb(${Math.round(rSum / count)}, ${Math.round(gSum / count)}, ${Math.round(bSum / count)})`;
}

function isPaperWorkerAbortError(err: unknown): boolean {
  if (isMediaIntakeAbortError(err)) return true;
  if (err instanceof Error && err.name === 'AbortError') return true;
  return false;
}

function isPaperWorkerTimeoutError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  return err.name === 'TimeoutError' || err.message === 'workerErrTimeout';
}

function resolvePaperCameraFailureKey(kind: MediaFailureKind): TranslationKey {
  if (kind === 'unsupported') return 'paperErrNoCam';
  if (kind === 'unknown') return 'paperErrCamDenied';
  return mediaFailureToTranslationKey(kind, 'camera');
}

function resolvePaperClapMicFailureKey(kind: MediaFailureKind): TranslationKey {
  if (kind === 'unknown') return 'paperErrClapMic';
  return mediaFailureToTranslationKey(kind, 'mic');
}

function resolvePaperIntakeErrorKey(err: unknown): TranslationKey {
  if (
    err instanceof MediaIntakeError &&
    (err.code === 'FILE_TOO_LARGE' || err.code === 'DIMENSIONS_EXCEEDED')
  ) {
    return 'paperImageTooLargeErr';
  }
  const mapped = mediaErrorToTranslationKey(err);
  if (mapped === 'intakeErrFileTooLarge' || mapped === 'intakeErrDimensionsExceeded') {
    return 'paperImageTooLargeErr';
  }
  return mapped;
}

export default function PaperCameraStudio() {
  const {
    projects,
    activeProjectId,
    locale,
    pendingSamplePaper,
    clearPendingSamplePaper,
    addImportedPaperFrames,
    setMode,
    notify,
  } = useStudioStore();
  const t = useT();
  const tf = useTFmt();
  const tRef = useRef(t);
  tRef.current = t;
  const tfRef = useRef(tf);
  tfRef.current = tf;
  const notifyRef = useRef(notify);
  notifyRef.current = notify;
  const project = projects.find((p) => p.id === activeProjectId);

  const [tab, setTab] = useState<'camera' | 'scan'>('camera');
  const [gridPresetId, setGridPresetId] = useState<(typeof GRID_PRESETS)[number]['id']>('1x1');
  const activeGrid = GRID_PRESETS.find((g) => g.id === gridPresetId) ?? GRID_PRESETS[0];

  // Shared Paper Ink Extraction Parameters
  const [transparentBg, setTransparentBg] = useState(true);
  const [preserveColor, setPreserveColor] = useState(false);
  const [sensitivity, setSensitivity] = useState(64);
  const [inkStrength, setInkStrength] = useState(60);
  const [stripBluePencil, setStripBluePencil] = useState(true);
  const [stripRedPencil, setStripRedPencil] = useState(false);
  const [autoRegister, setAutoRegister] = useState(true);
  const [paperProfile, setPaperProfile] = useState<'pencil' | 'ink' | 'color'>('pencil');
  const [showFineTune, setShowFineTune] = useState(false);

  const applyPaperProfile = (profile: 'pencil' | 'ink' | 'color') => {
    soundEngine.click(1.06);
    setPaperProfile(profile);
    if (profile === 'pencil') {
      setTransparentBg(true);
      setPreserveColor(false);
      setSensitivity(68);
      setInkStrength(58);
      setStripBluePencil(true);
      setStripRedPencil(false);
    } else if (profile === 'ink') {
      setTransparentBg(true);
      setPreserveColor(false);
      setSensitivity(56);
      setInkStrength(82);
      setStripBluePencil(true);
      setStripRedPencil(false);
    } else {
      setTransparentBg(true);
      setPreserveColor(true);
      setSensitivity(64);
      setInkStrength(50);
      setStripBluePencil(false);
      setStripRedPencil(false);
    }
  };

  // Camera + Hands-Free Clap/Audio Trigger State (Protected by `acquireManagedUserMedia`)
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cameraLeaseRef = useRef<ManagedMediaLease | null>(null);
  const cameraAbortRef = useRef<AbortController | null>(null);
  const clapLeaseRef = useRef<ManagedMediaLease | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [mirrorCamera, setMirrorCamera] = useState(false);
  const [cameraOnion, setCameraOnion] = useState(true);
  const [cameraOnionOpacity, setCameraOnionOpacity] = useState(0.4);
  const [lastCapturePreview, setLastCapturePreview] = useState<string | null>(null);
  const lastCapturePreviewRef = useRef<string | null>(null);
  const [captureCount, setCaptureCount] = useState(0);
  const [timerSec, setTimerSec] = useState<0 | 3 | 5>(0);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [capturing, setCapturing] = useState(false);

  const [clapTrigger, setClapTrigger] = useState(false);
  const [micVuLevel, setMicVuLevel] = useState(0);
  const lastClapTimeRef = useRef(0);

  // Scanner + Auto-Corner + Before/After Split Curtain State
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cornerCanvasRef = useRef<HTMLCanvasElement>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement>(null);
  const [queue, setQueue] = useState<QueuedPhoto[]>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [corners, setCorners] = useState<QuadCorners>(DEFAULT_CORNERS);
  const [draggingCorner, setDraggingCorner] = useState<number | null>(null);
  const [splitPct, setSplitPct] = useState(50);
  const [detectingCorners, setDetectingCorners] = useState(false);
  const [processingBatch, setProcessingBatch] = useState(false);
  const [batchProgress, setBatchProgress] = useState('');
  const loadedSourceImgRef = useRef<HTMLImageElement | null>(null);
  const latestScanResultRef = useRef<{
    cleaned: HTMLCanvasElement;
    original: HTMLCanvasElement;
  } | null>(null);

  // Lifecycle, ObjectURL Registry & Worker AbortController Refs
  const mountedRef = useRef(true);
  const scanReqSeqRef = useRef(0);
  const scanAbortRef = useRef<AbortController | null>(null);
  const workerOpsAbortRef = useRef<AbortController | null>(null);
  const intakeAbortRef = useRef<AbortController | null>(null);
  const previewUrlMapRef = useRef<Map<string, string>>(new Map());
  const cornerRafRef = useRef<number>(0);
  const cameraSessionRef = useRef(0);
  const countdownTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const tabRef = useRef(tab);
  tabRef.current = tab;

  const getWorkerOpsSignal = useCallback((): AbortSignal => {
    if (!workerOpsAbortRef.current || workerOpsAbortRef.current.signal.aborted) {
      workerOpsAbortRef.current = new AbortController();
    }
    return workerOpsAbortRef.current.signal;
  }, []);

  const getIntakeSignal = useCallback((): AbortSignal => {
    if (!intakeAbortRef.current || intakeAbortRef.current.signal.aborted) {
      intakeAbortRef.current = new AbortController();
    }
    return intakeAbortRef.current.signal;
  }, []);

  const registerQueuePreviewUrl = useCallback((id: string, blob: Blob): string => {
    const prev = previewUrlMapRef.current.get(id);
    if (prev) {
      try {
        URL.revokeObjectURL(prev);
      } catch {
        // ignore
      }
    }
    const url = URL.createObjectURL(blob);
    previewUrlMapRef.current.set(id, url);
    return url;
  }, []);

  const revokeQueuePreviewUrl = useCallback((id: string, fallbackUrl?: string) => {
    const tracked = previewUrlMapRef.current.get(id);
    if (tracked) {
      previewUrlMapRef.current.delete(id);
      try {
        URL.revokeObjectURL(tracked);
      } catch {
        // ignore
      }
    }
    if (fallbackUrl && fallbackUrl !== tracked) {
      try {
        URL.revokeObjectURL(fallbackUrl);
      } catch {
        // ignore
      }
    }
  }, []);

  const revokeAllQueuePreviewUrls = useCallback(() => {
    for (const url of previewUrlMapRef.current.values()) {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // ignore
      }
    }
    previewUrlMapRef.current.clear();
  }, []);

  const releaseLatestScanPair = useCallback(() => {
    const prev = latestScanResultRef.current;
    latestScanResultRef.current = null;
    if (prev) {
      releaseCanvasMemory(prev.cleaned);
      releaseCanvasMemory(prev.original);
    }
  }, []);

  const clearCountdownTimer = useCallback(() => {
    if (countdownTimerRef.current !== null) {
      clearInterval(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
  }, []);

  const stopCamera = useCallback(() => {
    cameraSessionRef.current++;
    if (countdownTimerRef.current !== null) {
      clearInterval(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
    cameraAbortRef.current?.abort();
    cameraAbortRef.current = null;
    if (cameraLeaseRef.current) {
      cameraLeaseRef.current.release();
      cameraLeaseRef.current = null;
    }
    if (streamRef.current) {
      stopMediaStreamSafely(streamRef.current);
      streamRef.current = null;
    }
    if (videoRef.current) {
      try {
        videoRef.current.pause();
      } catch {
        // ignore pause failure
      }
      videoRef.current.srcObject = null;
    }
    if (mountedRef.current) {
      setCountdown(null);
      setCameraActive(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    workerOpsAbortRef.current = new AbortController();
    intakeAbortRef.current = new AbortController();
    return () => {
      mountedRef.current = false;
      scanReqSeqRef.current++;
      scanAbortRef.current?.abort();
      scanAbortRef.current = null;
      workerOpsAbortRef.current?.abort();
      workerOpsAbortRef.current = null;
      intakeAbortRef.current?.abort();
      intakeAbortRef.current = null;
      if (cornerRafRef.current) {
        cancelAnimationFrame(cornerRafRef.current);
        cornerRafRef.current = 0;
      }
      clearCountdownTimer();
      cameraSessionRef.current++;
      cameraAbortRef.current?.abort();
      cameraAbortRef.current = null;
      cameraLeaseRef.current?.release();
      cameraLeaseRef.current = null;
      clapLeaseRef.current?.release();
      clapLeaseRef.current = null;
      if (streamRef.current) {
        stopMediaStreamSafely(streamRef.current);
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      releaseLatestScanPair();
      if (lastCapturePreviewRef.current) {
        try {
          URL.revokeObjectURL(lastCapturePreviewRef.current);
        } catch {
          // ignore
        }
        lastCapturePreviewRef.current = null;
      }
    };
  }, [clearCountdownTimer, releaseLatestScanPair]);

  const startCamera = useCallback(async () => {
    stopCamera();
    const sessionId = ++cameraSessionRef.current;
    const camAbort = new AbortController();
    cameraAbortRef.current = camAbort;
    setCameraError(null);

    try {
      const lease = await acquireManagedUserMedia(
        {
          video: {
            facingMode,
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        },
        {
          signal: camAbort.signal,
          bindNavEpoch: true,
          onHardwareTrackEnded: () => {
            if (!mountedRef.current || cameraSessionRef.current !== sessionId) return;
            stopCamera();
            const msg = tRef.current(mediaFailureToTranslationKey('disconnected', 'camera'));
            setCameraError(msg);
            notifyRef.current(msg, 'info');
          },
        }
      );

      if (
        !mountedRef.current ||
        cameraSessionRef.current !== sessionId ||
        tabRef.current !== 'camera' ||
        camAbort.signal.aborted
      ) {
        lease.release();
        return;
      }

      cameraLeaseRef.current = lease;
      streamRef.current = lease.stream;

      if (videoRef.current) {
        videoRef.current.srcObject = lease.stream;
        await videoRef.current.play();
        if (
          !mountedRef.current ||
          cameraSessionRef.current !== sessionId ||
          tabRef.current !== 'camera' ||
          camAbort.signal.aborted
        ) {
          lease.release();
          if (cameraLeaseRef.current === lease) cameraLeaseRef.current = null;
          if (streamRef.current === lease.stream) streamRef.current = null;
          if (videoRef.current) videoRef.current.srcObject = null;
          return;
        }
      }
      setCameraActive(true);
    } catch (err) {
      const failureKind = classifyMediaCaptureError(err);
      if (failureKind === 'aborted') return;
      if (mountedRef.current && cameraSessionRef.current === sessionId) {
        setCameraError(tRef.current(resolvePaperCameraFailureKey(failureKind)));
      }
    }
  }, [facingMode, stopCamera]);

  useEffect(() => {
    if (tab === 'camera') {
      void startCamera();
    } else {
      stopCamera();
      setClapTrigger(false);
    }
    return () => stopCamera();
  }, [tab, startCamera, stopCamera]);

  useEffect(() => {
    lastCapturePreviewRef.current = lastCapturePreview;
    return () => {
      if (lastCapturePreview) {
        try {
          URL.revokeObjectURL(lastCapturePreview);
        } catch {
          // ignore
        }
      }
    };
  }, [lastCapturePreview]);

  const captureLiveFrame = useCallback(async () => {
    if (!videoRef.current || !project || capturing) return;
    const video = videoRef.current;
    if (video.videoWidth === 0 || video.videoHeight === 0) return;

    const signal = getWorkerOpsSignal();
    const navTicket = scopeEpochGuard.captureTicket('nav');
    setCapturing(true);
    soundEngine.shutter();

    let src: HTMLCanvasElement | null = null;
    let outCanvas: HTMLCanvasElement | null = null;
    let tc: HTMLCanvasElement | null = null;
    let origCanvas: HTMLCanvasElement | null = null;

    try {
      src = document.createElement('canvas');
      src.width = project.width;
      src.height = project.height;
      const sctx = src.getContext('2d')!;
      if (mirrorCamera) {
        sctx.translate(src.width, 0);
        sctx.scale(-1, 1);
      }
      const scale = Math.max(src.width / video.videoWidth, src.height / video.videoHeight);
      const dw = video.videoWidth * scale;
      const dh = video.videoHeight * scale;
      sctx.drawImage(video, (src.width - dw) / 2, (src.height - dh) / 2, dw, dh);

      const srcW = src.width;
      const srcH = src.height;
      const rgba = sctx.getImageData(0, 0, srcW, srcH).data;
      releaseCanvasMemory(src);
      src = null;

      const processed = await runPaperProcess(
        {
          width: srcW,
          height: srcH,
          rgba,
          corners: DEFAULT_CORNERS,
          outWidth: project.width,
          outHeight: project.height,
          transparentBg,
          preserveColor,
          sensitivity,
          inkStrength,
          stripBluePencil,
          stripRedPencil,
        },
        { signal }
      );
      if (!mountedRef.current || signal.aborted || !navTicket.isCurrentScope()) return;

      outCanvas = document.createElement('canvas');
      outCanvas.width = processed.width;
      outCanvas.height = processed.height;
      outCanvas
        .getContext('2d')!
        .putImageData(
          new ImageData(new Uint8ClampedArray(processed.rgba), processed.width, processed.height),
          0,
          0
        );

      const blob = await canvasToPngBlob(outCanvas);
      const tw = 512;
      const th = Math.max(180, Math.round((project.height / project.width) * tw));
      tc = document.createElement('canvas');
      tc.width = tw;
      tc.height = th;
      const tctx = tc.getContext('2d')!;
      tctx.fillStyle = project.paperColor;
      tctx.fillRect(0, 0, tw, th);
      tctx.drawImage(outCanvas, 0, 0, tw, th);
      releaseCanvasMemory(outCanvas);
      outCanvas = null;

      const thumbBlob = await canvasToWebpOrJpegBlob(tc, 0.86);
      releaseCanvasMemory(tc);
      tc = null;

      origCanvas = document.createElement('canvas');
      origCanvas.width = processed.width;
      origCanvas.height = processed.height;
      origCanvas
        .getContext('2d')!
        .putImageData(
          new ImageData(
            new Uint8ClampedArray(processed.warpedOriginalRgba),
            processed.width,
            processed.height
          ),
          0,
          0
        );
      const paperOriginalBlob = await canvasToWebpOrJpegBlob(origCanvas, 0.82);
      releaseCanvasMemory(origCanvas);
      origCanvas = null;

      if (!mountedRef.current || signal.aborted || !navTicket.isCurrentScope()) return;
      await addImportedPaperFrames([{ blob, thumbBlob, transparentBg, paperOriginalBlob }]);
      if (!mountedRef.current || !navTicket.isCurrentScope()) return;

      const previewUrl = URL.createObjectURL(blob);
      setLastCapturePreview((prev) => {
        if (prev) {
          try {
            URL.revokeObjectURL(prev);
          } catch {
            // ignore
          }
        }
        return previewUrl;
      });
      setCaptureCount((c) => c + 1);
      notifyRef.current(tfRef.current('paperFrameCapturedToast', { count: captureCount + 1 }));
    } catch (err) {
      if (isPaperWorkerAbortError(err)) return;
      if (mountedRef.current) {
        const msg = isPaperWorkerTimeoutError(err)
          ? tRef.current('workerErrTimeout')
          : tRef.current('paperErrCapture');
        notifyRef.current(msg, 'error');
      }
    } finally {
      releaseCanvasMemory(src);
      releaseCanvasMemory(outCanvas);
      releaseCanvasMemory(tc);
      releaseCanvasMemory(origCanvas);
      if (mountedRef.current) {
        setCapturing(false);
      }
    }
  }, [
    project,
    capturing,
    getWorkerOpsSignal,
    mirrorCamera,
    transparentBg,
    preserveColor,
    sensitivity,
    inkStrength,
    stripBluePencil,
    stripRedPencil,
    addImportedPaperFrames,
    captureCount,
  ]);

  const triggerCapture = useCallback(() => {
    if (timerSec === 0) {
      void captureLiveFrame();
      return;
    }
    clearCountdownTimer();
    setCountdown(timerSec);
    let remaining = timerSec;
    const iv = setInterval(() => {
      if (!mountedRef.current || tabRef.current !== 'camera') {
        clearInterval(iv);
        if (countdownTimerRef.current === iv) countdownTimerRef.current = null;
        return;
      }
      remaining--;
      soundEngine.click(1.2);
      if (remaining <= 0) {
        clearInterval(iv);
        if (countdownTimerRef.current === iv) countdownTimerRef.current = null;
        setCountdown(null);
        void captureLiveFrame();
      } else {
        setCountdown(remaining);
      }
    }, 1000);
    countdownTimerRef.current = iv;
  }, [timerSec, captureLiveFrame, clearCountdownTimer]);

  const triggerCaptureRef = useRef(triggerCapture);
  triggerCaptureRef.current = triggerCapture;

  // Hands-free Spacebar shutter shortcut when camera is live
  useEffect(() => {
    if (tab !== 'camera' || !cameraActive) return;
    const onKey = (e: KeyboardEvent) => {
      if (typeof document !== 'undefined' && document.querySelector('[role="dialog"][aria-modal="true"]')) {
        return;
      }
      const targetEl = e.target as HTMLElement | null;
      if (
        targetEl &&
        (targetEl.tagName === 'INPUT' ||
          targetEl.tagName === 'TEXTAREA' ||
          targetEl.tagName === 'SELECT' ||
          targetEl.isContentEditable)
      ) {
        return;
      }
      if (e.code === 'Space' && !e.repeat) {
        e.preventDefault();
        triggerCaptureRef.current();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tab, cameraActive]);

  // Hands-Free Acoustic Clap / Snap Trigger via `acquireManagedUserMedia` + Web Audio AnalyserNode
  useEffect(() => {
    if (!clapTrigger || !cameraActive || tab !== 'camera') {
      setMicVuLevel(0);
      return;
    }
    let cancelled = false;
    const clapAbort = new AbortController();
    let micLease: ManagedMediaLease | null = null;
    let srcNode: MediaStreamAudioSourceNode | null = null;
    let analyserNode: AnalyserNode | null = null;
    let audioCtx: AudioContext | null = null;
    let raf = 0;

    const run = async () => {
      try {
        micLease = await acquireManagedUserMedia(
          { audio: true, video: false },
          {
            signal: clapAbort.signal,
            bindNavEpoch: true,
            onHardwareTrackEnded: () => {
              if (cancelled || !mountedRef.current) return;
              cancelled = true;
              cancelAnimationFrame(raf);
              setMicVuLevel(0);
              setClapTrigger(false);
              notifyRef.current(
                tRef.current(mediaFailureToTranslationKey('disconnected', 'mic')),
                'info'
              );
            },
          }
        );

        if (cancelled || !mountedRef.current || tabRef.current !== 'camera' || clapAbort.signal.aborted) {
          micLease.release();
          micLease = null;
          return;
        }
        clapLeaseRef.current = micLease;

        const AC =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
        if (!AC) {
          micLease.release();
          micLease = null;
          clapLeaseRef.current = null;
          if (mountedRef.current) {
            setClapTrigger(false);
            notifyRef.current(tRef.current('micErrNotFound'), 'error');
          }
          return;
        }

        audioCtx = new AC();
        srcNode = audioCtx.createMediaStreamSource(micLease.stream);
        analyserNode = audioCtx.createAnalyser();
        analyserNode.fftSize = 512;
        srcNode.connect(analyserNode);
        const buf = new Float32Array(analyserNode.fftSize);

        const poll = () => {
          if (cancelled || !mountedRef.current || !analyserNode) return;
          analyserNode.getFloatTimeDomainData(buf);
          let peak = 0;
          for (let i = 0; i < buf.length; i++) {
            const v = Math.abs(buf[i]);
            if (v > peak) peak = v;
          }
          setMicVuLevel(Math.min(1, peak * 2.5));
          const now = performance.now();
          if (peak > 0.34 && now - lastClapTimeRef.current > 1500) {
            lastClapTimeRef.current = now;
            triggerCaptureRef.current();
          }
          raf = requestAnimationFrame(poll);
        };
        raf = requestAnimationFrame(poll);
      } catch (err) {
        micLease?.release();
        micLease = null;
        if (clapLeaseRef.current) {
          clapLeaseRef.current.release();
          clapLeaseRef.current = null;
        }
        const kind = classifyMediaCaptureError(err);
        if (mountedRef.current) {
          setMicVuLevel(0);
          setClapTrigger(false);
          if (kind !== 'aborted') {
            notifyRef.current(tRef.current(resolvePaperClapMicFailureKey(kind)), 'error');
          }
        }
      }
    };

    void run();
    return () => {
      cancelled = true;
      clapAbort.abort();
      cancelAnimationFrame(raf);
      try {
        srcNode?.disconnect();
        analyserNode?.disconnect();
      } catch {
        // ignore
      }
      if (micLease) {
        micLease.release();
        if (clapLeaseRef.current === micLease) clapLeaseRef.current = null;
        micLease = null;
      }
      if (audioCtx && audioCtx.state !== 'closed') {
        void audioCtx.close().catch(() => {});
      }
    };
  }, [clapTrigger, cameraActive, tab]);

  // Draw Before / After Split Curtain on Preview Canvas
  const drawSplitComparison = useCallback(() => {
    const prevCanvas = previewCanvasRef.current;
    const pair = latestScanResultRef.current;
    if (!prevCanvas || !pair || !project) return;
    const { cleaned, original } = pair;
    const w = cleaned.width;
    const h = cleaned.height;
    if (w <= 0 || h <= 0) return;
    prevCanvas.width = w;
    prevCanvas.height = h;
    const ctx = prevCanvas.getContext('2d')!;
    const splitX = Math.round((splitPct / 100) * w);

    ctx.drawImage(original, 0, 0);

    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, w - splitX, h);
    ctx.clip();
    ctx.fillStyle = project.paperColor;
    ctx.fillRect(splitX, 0, w - splitX, h);
    ctx.drawImage(cleaned, 0, 0);
    ctx.restore();

    ctx.strokeStyle = '#E54D2E';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, h);
    ctx.stroke();

    ctx.fillStyle = '#E54D2E';
    ctx.beginPath();
    ctx.arc(splitX, h / 2, 11, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#F7F3E9';
    ctx.lineWidth = 2;
    ctx.stroke();

    if (activeGrid.cols > 1 || activeGrid.rows > 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(37, 99, 235, 0.78)';
      ctx.lineWidth = 2;
      ctx.setLineDash([7, 5]);
      for (let c = 1; c < activeGrid.cols; c++) {
        const gx = Math.round((c / activeGrid.cols) * w);
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }
      for (let r = 1; r < activeGrid.rows; r++) {
        const gy = Math.round((r / activeGrid.rows) * h);
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }
      ctx.restore();
    }

    ctx.font = 'bold 11px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(22,21,19,0.78)';
    ctx.fillRect(8, 8, 72, 20);
    ctx.fillRect(w - 94, 8, 86, 20);
    ctx.fillStyle = '#F7F3E9';
    ctx.fillText(tRef.current('paperBeforeCanvas'), 15, 22);
    ctx.fillText(tRef.current('paperAfterCanvas'), w - 88, 22);
  }, [splitPct, project, activeGrid, locale]);

  const drawSplitComparisonRef = useRef(drawSplitComparison);
  drawSplitComparisonRef.current = drawSplitComparison;

  useEffect(() => {
    drawSplitComparison();
  }, [drawSplitComparison]);

  const redrawCornerOverlay = useCallback(() => {
    const canvas = cornerCanvasRef.current;
    const img = loadedSourceImgRef.current;
    if (!canvas || !img || img.naturalWidth <= 0 || img.naturalHeight <= 0) return;
    const maxW = 540;
    const scale = Math.min(1, maxW / img.naturalWidth);
    const w = Math.max(1, Math.round(img.naturalWidth * scale));
    const h = Math.max(1, Math.round(img.naturalHeight * scale));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(img, 0, 0, w, h);

    ctx.strokeStyle = '#E54D2E';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    corners.forEach((pt, idx) => {
      const px = pt.x * w;
      const py = pt.y * h;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.stroke();

    corners.forEach((pt, idx) => {
      const px = pt.x * w;
      const py = pt.y * h;
      ctx.fillStyle = draggingCorner === idx ? '#D99B26' : '#E54D2E';
      ctx.beginPath();
      ctx.arc(px, py, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#F7F3E9';
      ctx.lineWidth = 2.5;
      ctx.stroke();
    });
  }, [corners, draggingCorner]);

  const refreshScanPreview = useCallback(async () => {
    const img = loadedSourceImgRef.current;
    if (!img || !project || img.naturalWidth <= 0 || img.naturalHeight <= 0) return;
    const reqId = ++scanReqSeqRef.current;
    scanAbortRef.current?.abort();
    const abortCtrl = new AbortController();
    scanAbortRef.current = abortCtrl;

    const pw = 640;
    const ph = Math.max(1, Math.round((project.height / project.width) * pw));
    const srcC = document.createElement('canvas');
    const srcScale = Math.min(1, 960 / Math.max(1, img.naturalWidth, img.naturalHeight));
    const srcW = Math.max(1, Math.round(img.naturalWidth * srcScale));
    const srcH = Math.max(1, Math.round(img.naturalHeight * srcScale));
    srcC.width = srcW;
    srcC.height = srcH;

    let rgba: Uint8ClampedArray;
    try {
      const sctx = srcC.getContext('2d')!;
      sctx.drawImage(img, 0, 0, srcW, srcH);
      rgba = sctx.getImageData(0, 0, srcW, srcH).data;
    } finally {
      releaseCanvasMemory(srcC);
    }

    let res: Awaited<ReturnType<typeof runPaperProcess>>;
    try {
      res = await runPaperProcess(
        {
          width: srcW,
          height: srcH,
          rgba,
          corners,
          outWidth: pw,
          outHeight: ph,
          transparentBg,
          preserveColor,
          sensitivity,
          inkStrength,
          stripBluePencil,
          stripRedPencil,
        },
        { signal: abortCtrl.signal }
      );
    } catch {
      return;
    }
    if (!mountedRef.current || reqId !== scanReqSeqRef.current || abortCtrl.signal.aborted) return;

    const cleaned = document.createElement('canvas');
    cleaned.width = pw;
    cleaned.height = ph;
    cleaned
      .getContext('2d')!
      .putImageData(new ImageData(new Uint8ClampedArray(res.rgba), pw, ph), 0, 0);

    const original = document.createElement('canvas');
    original.width = pw;
    original.height = ph;
    original
      .getContext('2d')!
      .putImageData(new ImageData(new Uint8ClampedArray(res.warpedOriginalRgba), pw, ph), 0, 0);

    releaseLatestScanPair();
    latestScanResultRef.current = { cleaned, original };
    drawSplitComparisonRef.current();
  }, [
    project,
    corners,
    transparentBg,
    preserveColor,
    sensitivity,
    inkStrength,
    stripBluePencil,
    stripRedPencil,
    releaseLatestScanPair,
  ]);

  const handleAutoDetectPaper = async () => {
    const img = loadedSourceImgRef.current;
    if (!img || detectingCorners || img.naturalWidth <= 0 || img.naturalHeight <= 0) return;
    const signal = getWorkerOpsSignal();
    setDetectingCorners(true);
    let c: HTMLCanvasElement | null = null;
    try {
      const scale = Math.min(1, 480 / Math.max(1, img.naturalWidth, img.naturalHeight));
      const w = Math.max(1, Math.round(img.naturalWidth * scale));
      const h = Math.max(1, Math.round(img.naturalHeight * scale));
      c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d')!;
      ctx.drawImage(img, 0, 0, w, h);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      releaseCanvasMemory(c);
      c = null;

      const detected = await runAutoDetectCorners({ width: w, height: h, rgba }, { signal });
      if (!mountedRef.current || signal.aborted) return;
      setCorners(detected);
      setQueue((prev) =>
        prev.map((q, idx) => (idx === selectedIdx ? { ...q, corners: cloneCorners(detected) } : q))
      );
      notify(t('paperAutoAlignedToast'));
    } catch (err) {
      if (!isPaperWorkerAbortError(err) && isPaperWorkerTimeoutError(err) && mountedRef.current) {
        notify(t('workerErrTimeout'), 'error');
      }
    } finally {
      releaseCanvasMemory(c);
      if (mountedRef.current) setDetectingCorners(false);
    }
  };

  const currentPhoto = queue[selectedIdx];
  const queueRef = useRef<QueuedPhoto[]>(queue);
  queueRef.current = queue;

  useEffect(() => {
    return () => {
      for (const item of queueRef.current) {
        revokeQueuePreviewUrl(item.id, item.previewUrl);
      }
      revokeAllQueuePreviewUrls();
    };
  }, [revokeAllQueuePreviewUrls, revokeQueuePreviewUrl]);

  const currentPhotoId = currentPhoto?.id ?? null;
  useEffect(() => {
    if (!currentPhoto) {
      loadedSourceImgRef.current = null;
      releaseLatestScanPair();
      return;
    }
    let cancelled = false;
    setCorners(cloneCorners(currentPhoto.corners));
    const img = new Image();
    img.onload = () => {
      if (cancelled || !mountedRef.current) return;
      loadedSourceImgRef.current = img;
      redrawCornerOverlay();
      void refreshScanPreview();
    };
    img.onerror = () => {
      if (cancelled || !mountedRef.current) return;
      loadedSourceImgRef.current = null;
      releaseLatestScanPair();
      notifyRef.current(tRef.current('intakeErrCorruptDecode'), 'error');
    };
    img.src = currentPhoto.previewUrl;
    return () => {
      cancelled = true;
      img.onload = null;
      img.onerror = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentPhotoId]);

  useEffect(() => {
    if (cornerRafRef.current) {
      cancelAnimationFrame(cornerRafRef.current);
    }
    cornerRafRef.current = requestAnimationFrame(() => {
      cornerRafRef.current = 0;
      if (mountedRef.current) {
        redrawCornerOverlay();
      }
    });
    const timer = setTimeout(() => {
      void refreshScanPreview();
    }, 90);
    return () => {
      if (cornerRafRef.current) {
        cancelAnimationFrame(cornerRafRef.current);
        cornerRafRef.current = 0;
      }
      clearTimeout(timer);
    };
  }, [redrawCornerOverlay, refreshScanPreview]);

  /**
   * Unified Multi-Page Intake Pipeline (`<input type="file" multiple>` + `onDrop`) with:
   * - 100% pre-decode SVG/HTML/XML/GZIP XSS blocking (`prepareValidatedStudioImage`),
   * - Re-encoded sanitized raster `Blob`s (no raw polyglot file ever reaches `URL.createObjectURL` or IDB),
   * - Batch Isolation (Partial Recovery): e.g. 3 valid photos + 1 `0 B`/`<svg>`/corrupt file imports
   *   the 3 healthy pages cleanly and reports a zero-jargon warning for the skipped file!
   */
  const ingestPaperPhotoFiles = useCallback(
    async (rawFiles: File[]) => {
      const files = rawFiles.slice(0, MAX_BATCH_PHOTOS);
      if (files.length === 0) return;

      const intakeSignal = getIntakeSignal();
      const accepted: QueuedPhoto[] = [];
      let rejectedCount = 0;
      let firstRejectKey: TranslationKey | null = null;
      const batchStamp = Date.now();

      for (let i = 0; i < files.length; i++) {
        if (!mountedRef.current || intakeSignal.aborted) break;
        const file = files[i];
        let decodedCanvas: HTMLCanvasElement | null = null;
        try {
          const prepared = await prepareValidatedStudioImage(file, {
            maxDimension: PAPER_SCAN_DECODE_MAX_DIM,
            maxBytes: DEFAULT_MAX_INTAKE_IMAGE_BYTES,
            maxPixels: DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
            preserveAlpha: false,
            signal: intakeSignal,
          });
          decodedCanvas = prepared.canvas;
          releaseCanvasMemory(decodedCanvas);
          decodedCanvas = null;

          if (!mountedRef.current || intakeSignal.aborted) break;

          const id = `${batchStamp}_${i}`;
          const ext =
            prepared.encodedMime === 'image/png'
              ? 'png'
              : prepared.encodedMime === 'image/webp'
                ? 'webp'
                : 'jpg';
          const baseStem = (file.name || `scan_${i + 1}`).replace(/\.[^.]+$/, '') || `scan_${i + 1}`;
          const safeFile = new File([prepared.blob], `${baseStem}.${ext}`, {
            type: prepared.encodedMime,
          });
          const previewUrl = registerQueuePreviewUrl(id, safeFile);

          accepted.push({
            id,
            file: safeFile,
            name: file.name || safeFile.name,
            previewUrl,
            corners: cloneCorners(DEFAULT_CORNERS),
          });
        } catch (err) {
          releaseCanvasMemory(decodedCanvas);
          if (isPaperWorkerAbortError(err)) break;
          rejectedCount++;
          firstRejectKey ??= resolvePaperIntakeErrorKey(err);
        }
      }

      if (!mountedRef.current || intakeSignal.aborted) {
        for (const item of accepted) {
          revokeQueuePreviewUrl(item.id, item.previewUrl);
        }
        return;
      }

      if (accepted.length === 0) {
        if (rejectedCount > 0 && firstRejectKey) {
          notifyRef.current(
            firstRejectKey === 'paperImageTooLargeErr'
              ? tRef.current('paperImageTooLargeErr')
              : tRef.current(firstRejectKey),
            'error'
          );
        }
        return;
      }

      setQueue((prev) => [...prev, ...accepted]);
      setTab('scan');

      if (rejectedCount > 0 && firstRejectKey) {
        notifyRef.current(`${tRef.current(firstRejectKey)} (${rejectedCount})`, 'info');
      }
    },
    [getIntakeSignal, registerQueuePreviewUrl, revokeQueuePreviewUrl]
  );

  const handleFilesSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []);
    resetFileInput(e.currentTarget);
    resetFileInput(fileInputRef.current);
    if (files.length === 0) return;
    await ingestPaperPhotoFiles(files);
  };

  const handleStageDrop = useCallback(
    (e: React.DragEvent<HTMLElement>) => {
      e.preventDefault();
      e.stopPropagation();
      const files = Array.from(e.dataTransfer?.files ?? []);
      if (files.length === 0) return;
      void ingestPaperPhotoFiles(files);
    },
    [ingestPaperPhotoFiles]
  );

  const handleCornerPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ny = (e.clientY - rect.top) / Math.max(1, rect.height);
    let closest = -1;
    let bestDist = 0.09;
    corners.forEach((pt, idx) => {
      const d = Math.hypot(pt.x - nx, pt.y - ny);
      if (d < bestDist) {
        bestDist = d;
        closest = idx;
      }
    });
    if (closest >= 0) {
      safeSetPointerCapture(e.currentTarget, e.pointerId);
      setDraggingCorner(closest);
    }
  };

  const handleCornerPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingCorner === null) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ny = Math.max(0.01, Math.min(0.99, (e.clientY - rect.top) / Math.max(1, rect.height)));
    setCorners((prev) => {
      const copy = [...prev] as QuadCorners;
      copy[draggingCorner] = { x: nx, y: ny };
      setQueue((qPrev) =>
        qPrev.map((q, idx) => (idx === selectedIdx ? { ...q, corners: cloneCorners(copy) } : q))
      );
      return copy;
    });
  };

  const handleApplyCornersToAll = () => {
    const activeCopy = cloneCorners(corners);
    setQueue((prev) => prev.map((q) => ({ ...q, corners: cloneCorners(activeCopy) })));
    soundEngine.click(1.08);
    notify(t('paperAutoAlignedToast'));
  };

  const handleLoadSampleA4 = useCallback(async () => {
    try {
      const sampleFile = await generateSampleA4PaperFile();
      if (!mountedRef.current) return;
      const sampleCorners: QuadCorners = [
        { x: 0.078, y: 0.07 },
        { x: 0.922, y: 0.07 },
        { x: 0.922, y: 0.922 },
        { x: 0.078, y: 0.922 },
      ];
      const id = `sample_${Date.now()}`;
      setQueue((prev) => {
        for (const p of prev) {
          revokeQueuePreviewUrl(p.id, p.previewUrl);
        }
        const previewUrl = registerQueuePreviewUrl(id, sampleFile);
        return [
          {
            id,
            file: sampleFile,
            name: sampleFile.name,
            previewUrl,
            corners: cloneCorners(sampleCorners),
          },
        ];
      });
      setSelectedIdx(0);
      setTab('scan');
      setGridPresetId('2x2');
      setCorners(sampleCorners);
      notifyRef.current(tRef.current('paperSampleLoadedToast'));
    } catch {
      if (mountedRef.current) {
        notifyRef.current(tRef.current('paperErrSampleA4'), 'error');
      }
    }
  }, [registerQueuePreviewUrl, revokeQueuePreviewUrl]);

  useEffect(() => {
    if (pendingSamplePaper) {
      clearPendingSamplePaper();
      void handleLoadSampleA4();
    }
  }, [pendingSamplePaper, clearPendingSamplePaper, handleLoadSampleA4]);

  const handleBatchImportToTimeline = async () => {
    if (!project || queue.length === 0 || processingBatch) return;
    const signal = getWorkerOpsSignal();
    const navTicket = scopeEpochGuard.captureTicket('nav');
    setProcessingBatch(true);

    try {
      const importedItems: {
        blob: Blob;
        thumbBlob: Blob;
        transparentBg: boolean;
        paperOriginalBlob?: Blob | null;
      }[] = [];
      let refCentroid: { x: number; y: number } | null = null;
      let skippedPages = 0;
      let firstPageErrKey: TranslationKey | null = null;

      for (let i = 0; i < queue.length; i++) {
        if (!mountedRef.current || signal.aborted || !navTicket.isCurrentScope()) {
          return;
        }
        const pageItem = queue[i];
        setBatchProgress(tf('paperBatchProgress', { cur: i + 1, total: queue.length, name: pageItem.name }));

        let decodedCanvas: HTMLCanvasElement | null = null;
        try {
          const decoded = await prepareValidatedStudioImage(pageItem.file, {
            maxDimension: 1920,
            maxBytes: DEFAULT_MAX_INTAKE_IMAGE_BYTES,
            maxPixels: DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
            preserveAlpha: false,
            signal,
          });
          decodedCanvas = decoded.canvas;
          const sw = decodedCanvas.width;
          const sh = decodedCanvas.height;
          const rgba = decodedCanvas.getContext('2d')!.getImageData(0, 0, sw, sh).data;
          releaseCanvasMemory(decodedCanvas);
          decodedCanvas = null;

          const isGridMode = activeGrid.cols > 1 || activeGrid.rows > 1;
          const warpW = isGridMode ? Math.min(1600, project.width * 2) : project.width;
          const warpH = isGridMode ? Math.min(1200, project.height * 2) : project.height;

          const res = await runPaperProcess(
            {
              width: sw,
              height: sh,
              rgba,
              corners: pageItem.corners ?? corners,
              outWidth: warpW,
              outHeight: warpH,
              transparentBg,
              preserveColor,
              sensitivity,
              inkStrength,
              stripBluePencil,
              stripRedPencil,
            },
            { signal }
          );

          if (!mountedRef.current || signal.aborted || !navTicket.isCurrentScope()) {
            return;
          }

          if (isGridMode) {
            const slicingPrefix = locale === 'tr' ? 'A4 Izgara kesiliyor' : 'Slicing A4 Grid';
            const slicingUnit = locale === 'tr' ? 'kare' : 'frames';
            setBatchProgress(
              `${slicingPrefix} (${activeGrid.cols}×${activeGrid.rows} = ${
                activeGrid.cols * activeGrid.rows
              } ${slicingUnit})…`
            );
            const [cleanedCells, origCells] = await Promise.all([
              runGridSlice(
                {
                  width: res.width,
                  height: res.height,
                  rgba: res.rgba,
                  cols: activeGrid.cols,
                  rows: activeGrid.rows,
                  outWidth: project.width,
                  outHeight: project.height,
                  autoCenter: autoRegister,
                  transparentBg,
                },
                { signal }
              ),
              runGridSlice(
                {
                  width: res.width,
                  height: res.height,
                  rgba: res.warpedOriginalRgba,
                  cols: activeGrid.cols,
                  rows: activeGrid.rows,
                  outWidth: project.width,
                  outHeight: project.height,
                  autoCenter: false,
                  transparentBg: false,
                },
                { signal }
              ),
            ]);

            for (let ci = 0; ci < cleanedCells.length; ci++) {
              let cellC: HTMLCanvasElement | null = null;
              let origC: HTMLCanvasElement | null = null;
              let tc: HTMLCanvasElement | null = null;
              try {
                cellC = document.createElement('canvas');
                cellC.width = project.width;
                cellC.height = project.height;
                cellC
                  .getContext('2d')!
                  .putImageData(
                    new ImageData(
                      new Uint8ClampedArray(cleanedCells[ci]),
                      project.width,
                      project.height
                    ),
                    0,
                    0
                  );
                const blob = await canvasToPngBlob(cellC);

                origC = document.createElement('canvas');
                origC.width = project.width;
                origC.height = project.height;
                origC
                  .getContext('2d')!
                  .putImageData(
                    new ImageData(
                      new Uint8ClampedArray(origCells[ci]),
                      project.width,
                      project.height
                    ),
                    0,
                    0
                  );
                const paperOriginalBlob = await canvasToWebpOrJpegBlob(origC, 0.8);
                releaseCanvasMemory(origC);
                origC = null;

                const tw = 512;
                const th = Math.max(180, Math.round((project.height / project.width) * tw));
                tc = document.createElement('canvas');
                tc.width = tw;
                tc.height = th;
                const tctx = tc.getContext('2d')!;
                tctx.fillStyle = project.paperColor;
                tctx.fillRect(0, 0, tw, th);
                tctx.drawImage(cellC, 0, 0, tw, th);
                releaseCanvasMemory(cellC);
                cellC = null;

                const thumbBlob = await canvasToWebpOrJpegBlob(tc, 0.86);
                releaseCanvasMemory(tc);
                tc = null;

                importedItems.push({ blob, thumbBlob, transparentBg, paperOriginalBlob });
              } finally {
                releaseCanvasMemory(cellC);
                releaseCanvasMemory(origC);
                releaseCanvasMemory(tc);
              }
            }
            continue;
          }

          let shiftX = 0;
          let shiftY = 0;
          if (autoRegister) {
            if (!refCentroid) {
              refCentroid = { x: res.centroidX, y: res.centroidY };
            } else {
              shiftX = Math.max(-45, Math.min(45, Math.round((refCentroid.x - res.centroidX) * 0.45)));
              shiftY = Math.max(-45, Math.min(45, Math.round((refCentroid.y - res.centroidY) * 0.45)));
            }
          }

          let outC: HTMLCanvasElement | null = null;
          let tmp: HTMLCanvasElement | null = null;
          let origC: HTMLCanvasElement | null = null;
          let origTmp: HTMLCanvasElement | null = null;
          let tc: HTMLCanvasElement | null = null;
          try {
            outC = document.createElement('canvas');
            outC.width = project.width;
            outC.height = project.height;
            const octx = outC.getContext('2d')!;
            if (!transparentBg) {
              octx.fillStyle = samplePaperCornerColor(
                res.rgba,
                res.width,
                res.height,
                project.paperColor
              );
              octx.fillRect(0, 0, outC.width, outC.height);
            }
            tmp = document.createElement('canvas');
            tmp.width = res.width;
            tmp.height = res.height;
            tmp.getContext('2d')!.putImageData(
              new ImageData(new Uint8ClampedArray(res.rgba), res.width, res.height),
              0,
              0
            );
            octx.drawImage(tmp, shiftX, shiftY);
            releaseCanvasMemory(tmp);
            tmp = null;

            const blob = await canvasToPngBlob(outC);

            origC = document.createElement('canvas');
            origC.width = project.width;
            origC.height = project.height;
            const origCtx = origC.getContext('2d')!;
            origCtx.fillStyle = samplePaperCornerColor(
              res.warpedOriginalRgba,
              res.width,
              res.height,
              project.paperColor
            );
            origCtx.fillRect(0, 0, origC.width, origC.height);
            origTmp = document.createElement('canvas');
            origTmp.width = res.width;
            origTmp.height = res.height;
            origTmp
              .getContext('2d')!
              .putImageData(
                new ImageData(new Uint8ClampedArray(res.warpedOriginalRgba), res.width, res.height),
                0,
                0
              );
            origCtx.drawImage(origTmp, shiftX, shiftY);
            releaseCanvasMemory(origTmp);
            origTmp = null;
            const paperOriginalBlob = await canvasToWebpOrJpegBlob(origC, 0.8);
            releaseCanvasMemory(origC);
            origC = null;

            const tw = 512;
            const th = Math.max(180, Math.round((project.height / project.width) * tw));
            tc = document.createElement('canvas');
            tc.width = tw;
            tc.height = th;
            const tctx = tc.getContext('2d')!;
            tctx.fillStyle = project.paperColor;
            tctx.fillRect(0, 0, tw, th);
            tctx.drawImage(outC, 0, 0, tw, th);
            releaseCanvasMemory(outC);
            outC = null;

            const thumbBlob = await canvasToWebpOrJpegBlob(tc, 0.86);
            releaseCanvasMemory(tc);
            tc = null;

            importedItems.push({ blob, thumbBlob, transparentBg, paperOriginalBlob });
          } finally {
            releaseCanvasMemory(outC);
            releaseCanvasMemory(tmp);
            releaseCanvasMemory(origC);
            releaseCanvasMemory(origTmp);
            releaseCanvasMemory(tc);
          }
        } catch (pageErr) {
          releaseCanvasMemory(decodedCanvas);
          if (isPaperWorkerAbortError(pageErr)) return;
          skippedPages++;
          firstPageErrKey ??= isPaperWorkerTimeoutError(pageErr)
            ? 'workerErrTimeout'
            : resolvePaperIntakeErrorKey(pageErr);
        }
      }

      if (!mountedRef.current || signal.aborted || !navTicket.isCurrentScope()) return;

      if (importedItems.length === 0) {
        notify(t(firstPageErrKey ?? 'paperErrImport'), 'error');
        return;
      }

      await addImportedPaperFrames(importedItems);
      if (!mountedRef.current || !navTicket.isCurrentScope()) return;

      for (const q of queue) {
        revokeQueuePreviewUrl(q.id, q.previewUrl);
      }
      revokeAllQueuePreviewUrls();
      releaseLatestScanPair();
      setQueue([]);
      setSelectedIdx(0);

      if (skippedPages > 0 && firstPageErrKey) {
        notify(
          `${tf('paperImportedCelToast', { count: importedItems.length })} · ${t(firstPageErrKey)}`,
          'info'
        );
      } else {
        notify(tf('paperImportedCelToast', { count: importedItems.length }));
      }

      if (navTicket.isCurrentNav()) {
        setMode('draw');
      }
    } catch (err) {
      if (!isPaperWorkerAbortError(err) && mountedRef.current) {
        const msg = isPaperWorkerTimeoutError(err) ? t('workerErrTimeout') : t('paperErrImport');
        notify(msg, 'error');
      }
    } finally {
      if (mountedRef.current) {
        setProcessingBatch(false);
        setBatchProgress('');
      }
    }
  };

  if (!project) return null;

  return (
    <div className="flex-1 overflow-y-auto desk-surface-mat p-3 sm:p-5">
      <div className="max-w-6xl mx-auto space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 p-1 rounded-xl console-well border border-desk-border">
            <KeycapButton
              size="sm"
              variant={tab === 'camera' ? 'vermilion' : 'graphite'}
              pressed={tab === 'camera'}
              led={tab === 'camera' ? 'vermilion' : 'off'}
              ledPulse={tab === 'camera'}
              onClick={() => setTab('camera')}
            >
              <IrisCameraIcon className="w-3.5 h-3.5" />
              {t('paperTabCamera')}
            </KeycapButton>
            <KeycapButton
              size="sm"
              variant={tab === 'scan' ? 'ivory' : 'graphite'}
              pressed={tab === 'scan'}
              led={tab === 'scan' ? 'amber' : 'off'}
              onClick={() => setTab('scan')}
            >
              <Images className="w-3.5 h-3.5" />
              {t('paperTabScan')}
            </KeycapButton>
          </div>

          <KeycapButton
            size="sm"
            variant="ivory"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload className="w-3.5 h-3.5" />
            {t('paperPickPhotos')}
          </KeycapButton>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => void handleFilesSelected(e)}
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Main Stage */}
          <div
            data-tour="paper-stage"
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleStageDrop}
            className="lg:col-span-8 rounded-3xl bg-desk-surface border border-desk-border p-4 shadow-xl space-y-4"
          >
            {tab === 'camera' ? (
              <>
                <div className="relative aspect-video rounded-2xl overflow-hidden bg-black border border-desk-border flex items-center justify-center">
                  <video
                    ref={videoRef}
                    playsInline
                    muted
                    className={`w-full h-full object-cover ${mirrorCamera ? '-scale-x-100' : ''} ${
                      cameraActive ? '' : 'hidden'
                    }`}
                  />

                  {cameraActive && cameraOnion && lastCapturePreview && (
                    <img
                      src={lastCapturePreview}
                      alt={t('paperOnionAlt')}
                      className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                      style={{
                        opacity: cameraOnionOpacity,
                        filter: 'sepia(1) hue-rotate(-50deg) saturate(6)',
                      }}
                    />
                  )}

                  {cameraActive && (
                    <div className="absolute inset-4 border border-dashed border-white/30 rounded-lg pointer-events-none">
                      <div className="absolute top-2 left-1/2 -translate-x-1/2 flex gap-5 opacity-60">
                        <span className="w-2.5 h-2.5 rounded-full border border-white" />
                        <span className="w-7 h-2.5 rounded-full border border-white" />
                        <span className="w-2.5 h-2.5 rounded-full border border-white" />
                      </div>
                    </div>
                  )}

                  {countdown !== null && (
                    <div className="absolute inset-0 bg-black/45 flex items-center justify-center">
                      <span className="font-mono text-7xl font-extrabold text-[#F7F3E9]">
                        {countdown}
                      </span>
                    </div>
                  )}

                  {!cameraActive && (
                    <div className="p-8 text-center max-w-md space-y-4">
                      <IrisCameraIcon className="w-10 h-10 text-ink-vermilion mx-auto opacity-85" />
                      <p className="text-sm text-desk-muted leading-relaxed">
                        {cameraError ?? t('paperCameraStarting')}
                      </p>
                      <div className="flex flex-wrap justify-center gap-2">
                        <KeycapButton size="sm" variant="ivory" onClick={() => void startCamera()}>
                          <RefreshCw className="w-3.5 h-3.5" />
                          {t('paperRetryCamera')}
                        </KeycapButton>
                        <KeycapButton
                          size="sm"
                          variant="vermilion"
                          onClick={() => fileInputRef.current?.click()}
                        >
                          <Upload className="w-3.5 h-3.5" />
                          {t('paperUploadPhoto')}
                        </KeycapButton>
                        <KeycapButton
                          data-tour="paper-sample"
                          size="sm"
                          variant="brass"
                          onClick={() => void handleLoadSampleA4()}
                        >
                          <Sparkles className="w-3.5 h-3.5" />
                          {t('paperTrySampleA4')}
                        </KeycapButton>
                      </div>
                    </div>
                  )}
                </div>

                {/* Tactile Camera Shutter + Clap Trigger Console */}
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <KeycapButton
                      size="sm"
                      led={cameraOnion ? 'vermilion' : 'off'}
                      pressed={cameraOnion}
                      sound="toggle"
                      onClick={() => setCameraOnion((v) => !v)}
                    >
                      <OnionLayersIcon className="w-4 h-4" />
                      {t('paperOnionLabel')}
                    </KeycapButton>
                    {cameraOnion && (
                      <input
                        type="range"
                        min={0.1}
                        max={0.8}
                        step={0.05}
                        value={cameraOnionOpacity}
                        onChange={(e) => setCameraOnionOpacity(Number(e.target.value))}
                        className="studio-fader w-16"
                      />
                    )}
                    <KeycapButton
                      size="sm"
                      led={clapTrigger ? 'emerald' : 'off'}
                      ledPulse={clapTrigger}
                      pressed={clapTrigger}
                      sound="toggle"
                      onClick={() => setClapTrigger((v) => !v)}
                      title={t('paperClapTitle')}
                    >
                      <Mic className="w-3.5 h-3.5" />
                      <span>{t('paperClapLabel')}</span>
                    </KeycapButton>
                    {clapTrigger && (
                      <div className="w-12 h-2 rounded-full console-well overflow-hidden border border-desk-border">
                        <div
                          className="h-full bg-ink-emerald transition-all duration-75"
                          style={{ width: `${Math.round(micVuLevel * 100)}%` }}
                        />
                      </div>
                    )}
                    <KeycapButton
                      size="sm"
                      onClick={() =>
                        setFacingMode((f) => (f === 'environment' ? 'user' : 'environment'))
                      }
                      title={t('paperFlipCamTitle')}
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                    </KeycapButton>
                    <KeycapButton
                      size="sm"
                      led={mirrorCamera ? 'amber' : 'off'}
                      pressed={mirrorCamera}
                      onClick={() => setMirrorCamera((v) => !v)}
                      title={t('paperMirrorTitle')}
                    >
                      <FlipHorizontal2 className="w-3.5 h-3.5" />
                    </KeycapButton>
                    <KeycapButton
                      size="sm"
                      led={timerSec > 0 ? 'amber' : 'off'}
                      onClick={() => setTimerSec((tm) => (tm === 0 ? 3 : tm === 3 ? 5 : 0))}
                    >
                      <Timer className="w-3.5 h-3.5" />
                      <span className="font-mono">
                        {timerSec === 0 ? t('paperTimerInstant') : `${timerSec}s`}
                      </span>
                    </KeycapButton>
                  </div>

                  <KeycapButton
                    data-tour="paper-commit"
                    size="lg"
                    variant="vermilion"
                    socket
                    sound="none"
                    disabled={!cameraActive || capturing || countdown !== null}
                    onClick={triggerCapture}
                    shortcut="Space"
                  >
                    <IrisCameraIcon className="w-4 h-4" />
                    {capturing ? t('paperCaptureBusy') : t('paperCaptureBtn')}
                  </KeycapButton>
                </div>
              </>
            ) : (
              <>
                {queue.length === 0 ? (
                  <div
                    onClick={() => fileInputRef.current?.click()}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={handleStageDrop}
                    className="aspect-video rounded-2xl console-well border-2 border-dashed border-desk-border hover:border-ink-vermilion cursor-pointer flex flex-col items-center justify-center gap-3 p-8 text-center transition-colors"
                  >
                    <Upload className="w-10 h-10 text-ink-vermilion" />
                    <div>
                      <h3 className="font-bold text-base text-desk-text">{t('paperDropTitle')}</h3>
                      <p className="text-xs text-desk-muted mt-1 max-w-md">{t('paperDropDesc')}</p>
                    </div>
                    <div
                      onClick={(e) => e.stopPropagation()}
                      className="pt-1 flex flex-wrap justify-center gap-2"
                    >
                      <KeycapButton
                        data-tour="paper-sample"
                        size="sm"
                        variant="brass"
                        onClick={() => void handleLoadSampleA4()}
                      >
                        <Sparkles className="w-3.5 h-3.5" />
                        {t('paperTrySampleA4Long')}
                      </KeycapButton>
                    </div>
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div>
                        <div className="flex items-center justify-between mb-1.5 gap-2">
                          <span className="font-mono text-[11px] uppercase tracking-wider text-desk-muted">
                            {t('paperStep1Corners')}
                          </span>
                          <div className="flex items-center gap-2">
                            <KeycapButton
                              size="sm"
                              variant="brass"
                              disabled={detectingCorners}
                              onClick={() => void handleAutoDetectPaper()}
                              className="px-2 py-0.5 text-[11px]"
                            >
                              <Scan className="w-3 h-3" />
                              {t('paperAutoFind')}
                            </KeycapButton>
                            {queue.length > 1 && (
                              <button
                                type="button"
                                onClick={handleApplyCornersToAll}
                                className="font-mono text-[11px] text-ink-brass hover:underline"
                              >
                                {t('paperApplyCornersAllBtn')}
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => {
                                const def = cloneCorners(DEFAULT_CORNERS);
                                setCorners(def);
                                setQueue((prev) =>
                                  prev.map((q, idx) =>
                                    idx === selectedIdx ? { ...q, corners: cloneCorners(def) } : q
                                  )
                                );
                              }}
                              className="font-mono text-[11px] text-ink-vermilion hover:underline"
                            >
                              {t('paperReset')}
                            </button>
                          </div>
                        </div>
                        <div className="rounded-xl overflow-hidden console-well border border-desk-border flex items-center justify-center bg-black/30">
                          <canvas
                            ref={cornerCanvasRef}
                            onPointerDown={handleCornerPointerDown}
                            onPointerMove={handleCornerPointerMove}
                            onPointerUp={() => setDraggingCorner(null)}
                            onPointerCancel={() => setDraggingCorner(null)}
                            className="max-w-full max-h-[300px] touch-none cursor-move"
                          />
                        </div>
                      </div>

                      <div>
                        <div className="flex items-center justify-between mb-1.5">
                          <span className="font-mono text-[11px] uppercase tracking-wider text-desk-muted">
                            {t('paperStep2Wipe')}
                          </span>
                          <span className="font-mono text-[11px] text-ink-brass">
                            {splitPct}%
                          </span>
                        </div>
                        <div className="rounded-xl overflow-hidden console-well border border-desk-border flex items-center justify-center">
                          <canvas
                            ref={previewCanvasRef}
                            onPointerMove={(e) => {
                              if (e.buttons === 1) {
                                const r = e.currentTarget.getBoundingClientRect();
                                setSplitPct(
                                  Math.max(
                                    0,
                                    Math.min(100, Math.round(((e.clientX - r.left) / Math.max(1, r.width)) * 100))
                                  )
                                );
                              }
                            }}
                            onPointerDown={(e) => {
                              const r = e.currentTarget.getBoundingClientRect();
                              setSplitPct(
                                Math.max(
                                  0,
                                  Math.min(100, Math.round(((e.clientX - r.left) / Math.max(1, r.width)) * 100))
                                )
                              );
                            }}
                            className="max-w-full max-h-[224px] object-contain cursor-ew-resize touch-none"
                          />
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          value={splitPct}
                          onChange={(e) => setSplitPct(Number(e.target.value))}
                          className="studio-fader w-full mt-2"
                          aria-label={t('paperStep2Wipe')}
                        />
                      </div>
                    </div>

                    <div className="flex items-center gap-2 overflow-x-auto pb-1">
                      {queue.map((item, idx) => (
                        <div
                          key={item.id}
                          onClick={() => setSelectedIdx(idx)}
                          className={`relative shrink-0 w-20 h-14 rounded-lg overflow-hidden border cursor-pointer ${
                            idx === selectedIdx
                              ? 'border-ink-vermilion ring-2 ring-ink-vermilion/40'
                              : 'border-desk-border opacity-75 hover:opacity-100'
                          }`}
                        >
                          <img
                            src={item.previewUrl}
                            alt={item.name}
                            className="w-full h-full object-cover"
                          />
                          <span className="absolute top-0.5 left-0.5 px-1 rounded bg-black/70 font-mono text-[11px] text-white">
                            {idx + 1}
                          </span>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              revokeQueuePreviewUrl(item.id, item.previewUrl);
                              setQueue((prev) => {
                                const remaining = prev.filter((q) => q.id !== item.id);
                                setSelectedIdx((curIdx) =>
                                  remaining.length === 0
                                    ? 0
                                    : Math.max(0, Math.min(curIdx, remaining.length - 1))
                                );
                                return remaining;
                              });
                            }}
                            className="absolute top-0.5 right-0.5 p-0.5 rounded bg-black/70 text-white hover:text-ink-vermilion"
                          >
                            <Trash2 className="w-2.5 h-2.5" />
                          </button>
                        </div>
                      ))}
                    </div>

                    {/* A4 Multi-Frame Grid-Slice Selector */}
                    <div className="rounded-2xl console-well border border-desk-border p-3 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[11px] uppercase tracking-wider text-ink-blue flex items-center gap-1.5">
                        <Grid className="w-3.5 h-3.5" />
                        {t('paperGridTitle')}
                      </span>
                      <div className="flex flex-wrap gap-1">
                        {GRID_PRESETS.map((gp) => (
                          <button
                            key={gp.id}
                            type="button"
                            onClick={() => setGridPresetId(gp.id)}
                            className={`px-2 py-1 rounded-lg font-mono text-[11px] border transition-colors ${
                              gridPresetId === gp.id
                                ? 'bg-ink-blue/20 border-ink-blue text-desk-text font-bold'
                                : 'border-desk-border text-desk-muted hover:text-desk-text'
                            }`}
                          >
                            {t(gp.labelKey)}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-3 pt-1">
                      <span className="font-mono text-xs text-desk-muted">
                        {batchProgress ||
                          `${queue.length * activeGrid.cols * activeGrid.rows} ${t('paperReadyCount')}`}
                      </span>
                      <KeycapButton
                        data-tour="paper-commit"
                        size="lg"
                        variant="vermilion"
                        socket
                        disabled={processingBatch}
                        onClick={() => void handleBatchImportToTimeline()}
                      >
                        <Check className="w-4 h-4" />
                        {processingBatch
                          ? t('paperProcessing')
                          : `${queue.length * activeGrid.cols * activeGrid.rows} · ${t('paperCommitFrames')}`}
                      </KeycapButton>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>

          {/* Right Clean Profile & Fine-Tune Rack */}
          <aside className="lg:col-span-4 lg:sticky lg:top-0 rounded-3xl bg-desk-surface border border-desk-border p-4 shadow-xl space-y-3.5">
            <div className="flex items-center gap-2 border-b border-desk-border pb-3">
              <Sliders className="w-4 h-4 text-ink-brass" />
              <div>
                <h3 className="text-sm font-bold text-desk-text">{t('paperProfileTitle')}</h3>
                <p className="font-mono text-[11px] text-desk-muted">{t('paperProfileSub')}</p>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  { id: 'pencil', label: t('paperProfPencil') },
                  { id: 'ink', label: t('paperProfInk') },
                  { id: 'color', label: t('paperProfColor') },
                ] as const
              ).map((pf) => (
                <button
                  key={pf.id}
                  type="button"
                  onClick={() => applyPaperProfile(pf.id)}
                  className={`py-2 px-1.5 rounded-xl border text-[11px] font-bold transition-colors ${
                    paperProfile === pf.id
                      ? 'bg-desk-panel border-ink-brass text-desk-text shadow-sm'
                      : 'console-well border-desk-border text-desk-muted hover:text-desk-text'
                  }`}
                >
                  {pf.label}
                </button>
              ))}
            </div>

            <KeycapButton
              size="sm"
              led={autoRegister ? 'emerald' : 'off'}
              pressed={autoRegister}
              sound="toggle"
              onClick={() => setAutoRegister((v) => !v)}
              className="w-full justify-between"
            >
              <span>{t('paperAutoAlign')}</span>
              <span className="font-mono text-[11px]">{autoRegister ? t('paperOn') : t('paperOff')}</span>
            </KeycapButton>

            <div className="rounded-2xl console-well border border-desk-border overflow-hidden">
              <button
                type="button"
                onClick={() => {
                  soundEngine.click(1.02);
                  setShowFineTune((v) => !v);
                }}
                aria-expanded={showFineTune}
                className="w-full px-3.5 py-2.5 flex items-center justify-between font-mono text-[11px] uppercase tracking-wider text-desk-muted hover:text-desk-text transition-colors"
              >
                <span className="flex items-center gap-1.5">
                  <Sliders className="w-3.5 h-3.5 text-ink-brass" />
                  {t('paperFineTune')} ({sensitivity}% ·{' '}
                  {stripBluePencil ? t('paperBlueStripShort') : t('paperNaturalShort')})
                </span>
                <ChevronDown
                  className={`w-3.5 h-3.5 transition-transform ${showFineTune ? 'rotate-180' : ''}`}
                />
              </button>

              {showFineTune && (
                <div className="px-3.5 pb-3.5 pt-2 border-t border-desk-border space-y-3">
                  <div className="grid grid-cols-2 gap-2">
                    <KeycapButton
                      size="sm"
                      led={transparentBg ? 'emerald' : 'off'}
                      pressed={transparentBg}
                      sound="toggle"
                      onClick={() => setTransparentBg((v) => !v)}
                    >
                      {t('paperTransparentCel')}
                    </KeycapButton>
                    <KeycapButton
                      size="sm"
                      led={preserveColor ? 'amber' : 'off'}
                      pressed={preserveColor}
                      sound="toggle"
                      onClick={() => setPreserveColor((v) => !v)}
                    >
                      {t('paperKeepColor')}
                    </KeycapButton>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <KeycapButton
                      size="sm"
                      variant={stripBluePencil ? 'blue' : 'graphite'}
                      led={stripBluePencil ? 'blue' : 'off'}
                      pressed={stripBluePencil}
                      sound="toggle"
                      onClick={() => setStripBluePencil((v) => !v)}
                    >
                      {t('paperStripBlue')}
                    </KeycapButton>
                    <KeycapButton
                      size="sm"
                      led={stripRedPencil ? 'vermilion' : 'off'}
                      pressed={stripRedPencil}
                      sound="toggle"
                      onClick={() => setStripRedPencil((v) => !v)}
                    >
                      {t('paperStripRed')}
                    </KeycapButton>
                  </div>

                  <div>
                    <div className="flex justify-between font-mono text-[11px] text-desk-muted mb-1">
                      <span>{t('paperSensitivity')}</span>
                      <span className="text-desk-text">{sensitivity}%</span>
                    </div>
                    <input
                      type="range"
                      min={15}
                      max={95}
                      value={sensitivity}
                      onChange={(e) => setSensitivity(Number(e.target.value))}
                      className="studio-fader w-full"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between font-mono text-[11px] text-desk-muted mb-1">
                      <span>{t('paperInkDarkness')}</span>
                      <span className="text-desk-text">{inkStrength}%</span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={100}
                      value={inkStrength}
                      onChange={(e) => setInkStrength(Number(e.target.value))}
                      className="studio-fader w-full"
                    />
                  </div>
                </div>
              )}
            </div>

            {captureCount > 0 && (
              <KeycapButton
                size="md"
                variant="brass"
                onClick={() => setMode('draw')}
                className="w-full"
              >
                {t('paperReturnDraw')} ({captureCount} {t('paperAddedSuffix')})
              </KeycapButton>
            )}
          </aside>
        </div>
      </div>
    </div>
  );
}

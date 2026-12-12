import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Archive,
  BookOpen,
  Check,
  Clock,
  Copy,
  FileArchive,
  Film,
  Grid,
  Image as ImageIcon,
  Link2,
  Share2,
  Smartphone,
  Sparkles,
  X,
} from 'lucide-react';
import type { CelFrame, CelLayer, StudioProject } from '../../types/studio';
import { flushActiveCanvasNow, useStudioStore } from '../../store/useStudioStore';
import {
  ExportCancelledError,
  createProjectShareLink,
  exportAnimatedGif,
  exportBeforeAfterReel,
  exportPngSequenceZip,
  exportPortableBackupZip,
  exportPrintableFlipbookPdf,
  exportSpriteSheetZip,
  exportVideoWithAudio,
  isExportCancelledError,
} from '../../engine/exportEngine';
import {
  resolveExportDimensions,
  shareFileOnMobileIfSupported,
  type ExportAspectPreset,
} from '../../engine/videoExportEngine';
import { isArchiveValidationError } from '../../engine/archiveValidator';
import { isChunkLoadError } from '../../engine/lazyWithRetry';
import { timelapseRecorder } from '../../engine/timelapseRecorder';
import { BlobImage, KeycapButton } from '../ui/KeycapButton';
import { ModalErrorBoundary } from '../ui/ModalErrorBoundary';
import { ToggleLeverSwitch } from '../ui/Studio3DControls';
import { TrayExportIcon } from '../ui/AnimatedStudioIcons';
import { PocketFlipbook3DPreview } from '../ui/PocketFlipbook3DPreview';
import { localizeProjectName, useT } from '../../i18n/translations';
import { useModalA11y } from '../../hooks/useModalA11y';

interface LastExportedArtifact {
  filename: string;
  blob: Blob;
  mimeType: string;
  objectUrl?: string;
}

const RAW_TECHNICAL_ERR_REGEX =
  /failed to fetch|networkerror|load failed|typeerror|referenceerror|syntaxerror|domexception|notsupportederror|encodingerror|invalidstateerror|securityerror|operationerror|out of memory|abortcontroller|chunkloaderror|quotaexceeded|indexeddb|videoencoder|audioencoder|webcodecs/i;

export function framesHaveDrawableContent(
  frames: ReadonlyArray<CelFrame> | undefined | null
): boolean {
  if (!Array.isArray(frames)) return false;
  return frames.some(
    (f: CelFrame) =>
      Boolean((f as { backgroundBlobKey?: string | null })?.backgroundBlobKey) ||
      (Array.isArray(f?.layers) && f.layers.some((l: CelLayer) => Boolean(l?.blobKey)))
  );
}

export function projectHasDrawableContent(
  proj: StudioProject | null | undefined,
  includeAllScenes: boolean
): boolean {
  if (!proj) return false;
  if (includeAllScenes && Array.isArray(proj.scenes) && proj.scenes.length > 0) {
    return proj.scenes.some(
      (s) => Boolean(s?.backgroundBlobKey) || framesHaveDrawableContent(s?.frames)
    );
  }
  if (proj.backgroundBlobKey) return true;
  return framesHaveDrawableContent(proj.frames);
}

export default function ExportModal() {
  const { projects, activeProjectId, exportOpen, setExportOpen, notify } = useStudioStore();
  const t = useT();
  const locale = useStudioStore((st) => st.locale);
  const project = projects.find((p) => p.id === activeProjectId);

  const [hideRoughBlue, setHideRoughBlue] = useState(true);
  const [transparentPng, setTransparentPng] = useState(false);
  const [includeSeal, setIncludeSeal] = useState(true);
  const [show3DFlipbook, setShow3DFlipbook] = useState(false);
  const [allScenes, setAllScenes] = useState(true);
  const [videoScale, setVideoScale] = useState<1 | 0.75 | 0.5>(1);
  const [aspectPreset, setAspectPreset] = useState<ExportAspectPreset>('native');
  const [busy, setBusy] = useState(false);
  const [shareBusy, setShareBusy] = useState(false);
  const [shareUrl, setShareUrl] = useState<string | null>(null);
  const [shareCopiedOk, setShareCopiedOk] = useState(false);
  const [lastExported, setLastExported] = useState<LastExportedArtifact | null>(null);
  const [progressLabel, setProgressLabel] = useState('');
  const [progressPct, setProgressPct] = useState(0);

  const exportAbortRef = useRef<AbortController | null>(null);
  const lastArtifactUrlRef = useRef<string | null>(null);

  const revokePartialArtifactUrl = useCallback(() => {
    if (lastArtifactUrlRef.current) {
      try {
        URL.revokeObjectURL(lastArtifactUrlRef.current);
      } catch {
        // ignore
      }
      lastArtifactUrlRef.current = null;
    }
  }, []);

  const cancelActiveExport = useCallback(() => {
    const ctrl = exportAbortRef.current;
    if (ctrl && !ctrl.signal.aborted) {
      try {
        ctrl.abort(new ExportCancelledError(t('exportCancelledToast')));
      } catch {
        // ignore
      }
    }
    exportAbortRef.current = null;
    revokePartialArtifactUrl();
    setProgressPct(0);
    setProgressLabel('');
  }, [revokePartialArtifactUrl, t]);

  const handleCloseOrCancel = useCallback(() => {
    if (busy) {
      cancelActiveExport();
      return;
    }
    if (!shareBusy) {
      setExportOpen(false);
    }
  }, [busy, shareBusy, cancelActiveExport, setExportOpen]);

  const dialogRef = useModalA11y<HTMLDivElement>({
    open: exportOpen,
    onClose: handleCloseOrCancel,
    closeDisabled: false,
    modal: true,
  });

  useEffect(() => {
    if (!exportOpen) {
      cancelActiveExport();
      setLastExported(null);
      setShareUrl(null);
      setShareCopiedOk(false);
      setShow3DFlipbook(false);
      return;
    }
    void flushActiveCanvasNow({ timeoutMs: 1_500 }).catch(() => {});
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        if (busy) {
          cancelActiveExport();
        } else if (!shareBusy) {
          setExportOpen(false);
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [exportOpen, busy, shareBusy, cancelActiveExport, setExportOpen]);

  useEffect(() => {
    revokePartialArtifactUrl();
    setLastExported(null);
    setShareUrl(null);
    setShareCopiedOk(false);
    setShow3DFlipbook(false);
  }, [project?.id, revokePartialArtifactUrl]);

  useEffect(
    () => () => {
      cancelActiveExport();
    },
    [cancelActiveExport]
  );

  if (!exportOpen || !project) return null;

  const sceneCount = project.scenes?.length ?? 1;
  const activeFramesList =
    allScenes && project.scenes && project.scenes.length > 0
      ? project.scenes.flatMap((s) => (Array.isArray(s?.frames) ? s.frames : []))
      : Array.isArray(project.frames)
        ? project.frames
        : [];
  const hasDrawableContent = projectHasDrawableContent(project, allScenes);
  const hasDrawableShareContent = projectHasDrawableContent(project, false);

  const totalExposures = activeFramesList.reduce((s, f) => s + Math.max(1, f.hold), 0);
  const durationSec = (totalExposures / project.fps).toFixed(2);
  const cardsPerA4 = project.width / Math.max(1, project.height) >= 1.3 ? 10 : 8;
  const a4Pages = Math.max(1, Math.ceil(totalExposures / cardsPerA4));
  const resolvedDims = resolveExportDimensions(
    project.width,
    project.height,
    videoScale,
    aspectPreset
  );
  const outW = resolvedDims.width;
  const outH = resolvedDims.height;
  const timelapseSteps = timelapseRecorder.getCount();
  const canWebShareUrl =
    typeof navigator !== 'undefined' && typeof navigator.share === 'function';

  const getFreshProject = (): StudioProject => {
    const st = useStudioStore.getState();
    return st.projects.find((p) => p.id === st.activeProjectId) ?? project;
  };

  const resolveLocalizedExportError = (err: unknown): string => {
    if (isArchiveValidationError(err)) {
      return t(err.translationKey);
    }
    if (isChunkLoadError(err)) {
      return t('errChunkOfflineDesc');
    }
    const rawMsg = err instanceof Error ? err.message : String(err ?? '');
    if (/timed out|timeout/i.test(rawMsg)) {
      return t('workerErrTimeout');
    }
    if (/totalFrames|emptyFrames/i.test(rawMsg)) {
      return t('exportErrEmptyFrames');
    }
    if (/truncated|outputTooSmall|<\s*256/i.test(rawMsg)) {
      return t('exportErrOutputTooSmall');
    }
    if (/not supported|NotSupportedError|MediaRecorder|captureStream|VideoEncoder|AudioEncoder|WebCodecs|codec/i.test(rawMsg)) {
      return t('exportWebViewFallbackToast');
    }
    if (err instanceof Error && rawMsg && !RAW_TECHNICAL_ERR_REGEX.test(rawMsg)) {
      return rawMsg;
    }
    return t('exportFailed');
  };

  const resolveLocalizedShareError = (err: unknown): string => {
    if (isChunkLoadError(err)) {
      return t('errChunkOfflineDesc');
    }
    const status =
      err && typeof err === 'object' && 'status' in err
        ? Number((err as { status?: unknown }).status)
        : 0;
    const rawMsg = err instanceof Error ? err.message : String(err ?? '');

    if (status === 429 || /\b429\b|rate.?limit|too many/i.test(rawMsg)) {
      return t('shareErrRateLimited');
    }
    if (status === 413 || /\b413\b|payload too large|entity too large|512\s*kb/i.test(rawMsg)) {
      return t('intakeErrFileTooLarge');
    }
    if (
      (typeof navigator !== 'undefined' && navigator.onLine === false) ||
      /failed to fetch|networkerror|load failed|offline|network/i.test(rawMsg)
    ) {
      return t('cloudErrNetworkOffline');
    }
    return t('shareErrInvalidLink');
  };

  const runExport = async (
    task: (
      freshProject: StudioProject,
      signal: AbortSignal,
      shouldAbort: () => boolean
    ) => Promise<string | { filename: string; blob?: Blob; mimeType?: string }>,
    opts?: { requiresFrames?: 'all' | 'active' }
  ) => {
    if (busy) return;
    const ctrl = new AbortController();
    exportAbortRef.current = ctrl;
    const shouldAbort = () => ctrl.signal.aborted;

    setBusy(true);
    setProgressPct(5);
    setProgressLabel(t('exportPreparing'));
    try {
      await flushActiveCanvasNow({ timeoutMs: 1_500 });
      if (ctrl.signal.aborted) {
        throw new ExportCancelledError(t('exportCancelledToast'));
      }
      const fresh = getFreshProject();
      if (opts?.requiresFrames) {
        const useAll = opts.requiresFrames === 'all' && allScenes;
        const targetFrames =
          useAll && fresh.scenes && fresh.scenes.length > 0
            ? fresh.scenes.flatMap((s) => (Array.isArray(s?.frames) ? s.frames : []))
            : Array.isArray(fresh.frames)
              ? fresh.frames
              : [];
        if (targetFrames.length === 0 || !projectHasDrawableContent(fresh, useAll)) {
          throw new Error(t('exportErrEmptyFrames'));
        }
      }
      const res = await task(fresh, ctrl.signal, shouldAbort);
      if (ctrl.signal.aborted) {
        throw new ExportCancelledError(t('exportCancelledToast'));
      }
      const name = typeof res === 'string' ? res : res.filename;
      if (typeof res !== 'string' && res.blob) {
        revokePartialArtifactUrl();
        setLastExported({
          filename: res.filename,
          blob: res.blob,
          mimeType: res.mimeType ?? (res.blob.type || 'application/octet-stream'),
        });
      }
      notify(`${t('exportDownloadedPrefix')} ${name}`);
    } catch (err) {
      if (isExportCancelledError(err) || ctrl.signal.aborted) {
        // Silently recover on user cancellation: clear partial artifacts/progress and unlock modal cleanly!
        revokePartialArtifactUrl();
        setProgressPct(0);
        setProgressLabel('');
        notify(t('exportCancelledToast'), 'info');
      } else {
        setProgressPct(0);
        setProgressLabel('');
        notify(resolveLocalizedExportError(err), 'error');
      }
    } finally {
      if (exportAbortRef.current === ctrl) {
        exportAbortRef.current = null;
      }
      setBusy(false);
    }
  };

  const copyUrlSafely = async (url: string) => {
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error('clipboard_unavailable');
      }
      await navigator.clipboard.writeText(url);
      setShareCopiedOk(true);
      notify(t('shareCopied'));
      setTimeout(() => setShareCopiedOk(false), 2000);
    } catch {
      setShareCopiedOk(false);
      notify(t('shareManualCopyToast'), 'info');
    }
  };

  const handleCreateShareLink = async () => {
    if (shareBusy || busy) return;
    setShareBusy(true);
    try {
      await flushActiveCanvasNow({ timeoutMs: 1_500 });
      const fresh = getFreshProject();
      if (!fresh.frames || fresh.frames.length === 0 || !projectHasDrawableContent(fresh, false)) {
        notify(t('exportErrEmptyFrames'), 'error');
        return;
      }
      const link = await createProjectShareLink(fresh);
      setShareUrl(link);
      await copyUrlSafely(link);
    } catch (err) {
      notify(resolveLocalizedShareError(err), 'error');
    } finally {
      setShareBusy(false);
    }
  };

  const handleNativeUrlShare = async () => {
    if (!shareUrl || !canWebShareUrl) return;
    try {
      await navigator.share({
        title: localizeProjectName(project.name, locale),
        url: shareUrl,
      });
    } catch {
      // User dismissed OS share sheet
    }
  };

  const handleMobileFileShare = async () => {
    if (!lastExported) return;
    const ok = await shareFileOnMobileIfSupported(
      lastExported.blob,
      lastExported.filename,
      lastExported.mimeType
    );
    if (!ok) {
      notify(t('shareManualCopyToast'), 'info');
    }
  };

  const onProgress = (label: string, pct: number) => {
    if (exportAbortRef.current?.signal.aborted) return;
    setProgressLabel(label);
    setProgressPct(pct);
  };

  return (
    <div
      onClick={() => {
        if (!busy && !shareBusy) setExportOpen(false);
      }}
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="export-console-title"
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-3xl max-h-[calc(100dvh-1.5rem)] overflow-y-auto rounded-3xl bg-desk-surface border border-desk-border shadow-2xl"
      >
        {/* Header */}
        <div className="px-6 py-4 border-b border-desk-border flex items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 id="export-console-title" className="text-lg font-extrabold text-desk-text">
              {t('exportTitle')}
            </h2>
            <p className="font-mono text-[11px] text-desk-muted">
              {localizeProjectName(project.name, locale)} · {activeFramesList.length}{' '}
              {t('framesWord')} ({totalExposures} {t('exportExposureWord')} · {durationSec}s) ·{' '}
              {project.fps} FPS · {outW}×{outH}
              {sceneCount > 1
                ? ` · ${allScenes ? `${sceneCount} ${t('scenesWord')}` : t('exportActiveOnly')}`
                : ''}
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {busy && (
              <KeycapButton
                variant="vermilion"
                size="sm"
                onClick={cancelActiveExport}
                aria-label={t('exportCancelBtn')}
              >
                <X className="w-3.5 h-3.5" />
                <span>{t('filmExportCancel')}</span>
              </KeycapButton>
            )}
            <button
              type="button"
              disabled={shareBusy}
              onClick={handleCloseOrCancel}
              className="min-w-[44px] min-h-[44px] p-2 rounded-xl inline-flex items-center justify-center console-well border border-desk-border text-desk-muted hover:text-desk-text"
              aria-label={busy ? t('exportCancelBtn') : t('exportCloseAria')}
              title={busy ? t('exportCancelBtn') : t('exportCloseAria')}
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Dedicated 1-Click Project Share Link & Mobile Send Strip */}
        <div className="px-6 py-3.5 bg-desk-panel/55 border-b border-desk-border space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="flex items-center gap-2 text-sm font-bold text-desk-text">
                <Link2 className="w-4 h-4 text-ink-brass shrink-0" />
                <span>{t('exportShareSectionTitle')}</span>
              </div>
              <p className="text-xs text-desk-muted mt-0.5">{t('exportShareSectionDesc')}</p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {lastExported && (
                <button
                  type="button"
                  onClick={() => void handleMobileFileShare()}
                  className="min-h-[44px] px-3 rounded-xl console-well border border-ink-emerald/60 hover:border-ink-emerald text-xs font-bold text-desk-text inline-flex items-center gap-1.5 transition-colors"
                >
                  <Smartphone className="w-3.5 h-3.5 text-ink-emerald" />
                  <span>{t('exportShareMobileFileBtn')}</span>
                </button>
              )}

              <KeycapButton
                variant="brass"
                size="sm"
                disabled={shareBusy || busy || !hasDrawableShareContent}
                onClick={() => void handleCreateShareLink()}
                className="min-h-[44px]"
              >
                <Share2 className="w-3.5 h-3.5" />
                <span>{shareBusy ? t('exportShareCreating') : t('exportShareCreateBtn')}</span>
              </KeycapButton>
            </div>
          </div>

          {shareUrl && (
            <div className="flex flex-wrap items-center gap-2 pt-0.5">
              <input
                type="text"
                readOnly
                value={shareUrl}
                onFocus={(e) => e.currentTarget.select()}
                aria-label={t('exportShareSectionTitle')}
                className="flex-1 min-w-[200px] min-h-[40px] px-3 rounded-xl console-well border border-desk-border font-mono text-[11px] text-desk-text focus:outline-none focus:border-ink-brass"
              />
              <button
                type="button"
                onClick={() => void copyUrlSafely(shareUrl)}
                className="min-h-[44px] px-3 rounded-xl bg-desk-surface border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text inline-flex items-center gap-1.5"
              >
                {shareCopiedOk ? (
                  <Check className="w-3.5 h-3.5 text-ink-emerald" />
                ) : (
                  <Copy className="w-3.5 h-3.5 text-ink-brass" />
                )}
                <span>{t('exportShareCopyBtn')}</span>
              </button>
              {canWebShareUrl && (
                <button
                  type="button"
                  onClick={() => void handleNativeUrlShare()}
                  className="min-h-[44px] px-3 rounded-xl bg-ink-vermilion text-white text-xs font-bold inline-flex items-center gap-1.5"
                >
                  <Share2 className="w-3.5 h-3.5" />
                  <span>{t('exportShareNativeBtn')}</span>
                </button>
              )}
            </div>
          )}
        </div>

        {/* Common Hardware Lever Switches + Aspect & Scale Selectors */}
        <div className="px-6 py-3 bg-desk-well/60 border-b border-desk-border flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4">
            <ToggleLeverSwitch
              checked={hideRoughBlue}
              onChange={setHideRoughBlue}
              label={t('exportHideBlue')}
            />
            <ToggleLeverSwitch
              checked={transparentPng}
              onChange={setTransparentPng}
              label={t('exportTransparentPng')}
            />
            <ToggleLeverSwitch
              checked={includeSeal}
              onChange={setIncludeSeal}
              label={t('exportRedSeal')}
            />
            {sceneCount > 1 && (
              <ToggleLeverSwitch
                checked={allScenes}
                onChange={setAllScenes}
                label={`${t('exportAllScenes')} (${sceneCount})`}
              />
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1">
              <span className="font-mono text-[11px] text-desk-muted">
                {t('exportAspectLabel')}
              </span>
              {(
                [
                  { id: 'native', label: t('exportAspectNative') },
                  { id: '9:16', label: t('exportAspect916') },
                  { id: '1:1', label: t('exportAspect1x1') },
                ] as const
              ).map((ap) => (
                <button
                  key={ap.id}
                  type="button"
                  onClick={() => setAspectPreset(ap.id)}
                  className={`px-2 py-1 rounded font-mono text-[11px] border ${
                    aspectPreset === ap.id
                      ? 'border-ink-vermilion text-ink-vermilion font-bold'
                      : 'border-desk-border text-desk-muted hover:text-desk-text'
                  }`}
                >
                  {ap.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1">
              <span className="font-mono text-[11px] text-desk-muted">{t('exportScale')}</span>
              {([1, 0.75, 0.5] as const).map((sc) => (
                <button
                  key={sc}
                  type="button"
                  onClick={() => setVideoScale(sc)}
                  className={`px-2 py-1 rounded font-mono text-[11px] border ${
                    videoScale === sc
                      ? 'border-ink-brass text-ink-brass font-bold'
                      : 'border-desk-border text-desk-muted'
                  }`}
                >
                  {Math.round(sc * 100)}%
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* 8 Real Export Cards */}
        {!hasDrawableContent && (
          <div className="mx-6 mt-4 px-3.5 py-2.5 rounded-xl bg-amber-500/15 border border-amber-400/40 text-xs font-semibold text-amber-200">
            {t('exportErrEmptyFrames')}
          </div>
        )}
        <div className="p-6 grid grid-cols-1 md:grid-cols-2 gap-3.5">
          {/* 1. Video MP4 / WebM with Audio + 2D Camera */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-ink-vermilion font-bold text-sm">
                <Film className="w-4 h-4" />
                {t('exportVideoTitle')}
              </div>
              <p className="text-xs text-desk-muted mt-1">
                {project.audio
                  ? `${t('exportVideoDescAudio')} (${outW}×${outH}, ${durationSec}s)`
                  : `${t('exportVideoDescSilent')} (${outW}×${outH})`}
              </p>
            </div>
            <KeycapButton
              variant="vermilion"
              size="md"
              sheenPulse
              disabled={busy || !hasDrawableContent}
              onClick={() =>
                void runExport(
                  (fresh, signal, shouldAbort) =>
                    exportVideoWithAudio(fresh, {
                      hideRoughBlue,
                      scale: videoScale,
                      aspectPreset,
                      allScenes,
                      includeSeal,
                      locale,
                      signal,
                      shouldAbort,
                      onProgress,
                    }),
                  { requiresFrames: 'all' }
                )
              }
              className="w-full"
            >
              <TrayExportIcon className="w-4 h-4" />
              {t('exportVideoBtn')}
            </KeycapButton>
          </div>

          {/* 2. Printable A4 Flipbook Card with Live 3D Pocket Flipbook Preview */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2 text-ink-brass font-bold text-sm">
                  <BookOpen className="w-4 h-4" />
                  {t('exportFlipbookTitle')}
                </div>
                <p className="text-xs text-desk-muted mt-1">
                  {a4Pages} {t('exportFlipbookDescPages')}
                </p>
              </div>

              <div
                className="w-16 h-24 shrink-0 rounded bg-[#FAF8F2] border border-black/20 p-1 grid grid-cols-2 gap-0.5 shadow"
                title={t('exportFlipbookIframeTitle')}
                aria-hidden="true"
              >
                {activeFramesList.slice(0, 8).map((f) => (
                  <div
                    key={f.id}
                    className="h-4 rounded-[1px] border border-dashed border-neutral-400 flex overflow-hidden bg-white"
                  >
                    <span className="w-2 bg-neutral-200 border-r border-neutral-300" />
                    <div className="flex-1 overflow-hidden">
                      {f.thumbKey && (
                        <BlobImage blobKey={f.thumbKey} className="w-full h-full object-contain" />
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {show3DFlipbook && (
              <ModalErrorBoundary
                moduleKey="PocketFlipbook3DPreview"
                locale={locale}
                title={t('exportFlipbookTitle')}
                onClose={() => setShow3DFlipbook(false)}
              >
                <PocketFlipbook3DPreview
                  frames={activeFramesList}
                  paperColor={project.paperColor}
                  fps={project.fps}
                />
              </ModalErrorBoundary>
            )}

            <div className="flex items-center gap-2">
              <KeycapButton
                variant="graphite"
                size="md"
                disabled={!hasDrawableContent}
                onClick={() => setShow3DFlipbook((v) => !v)}
                className="shrink-0"
              >
                {show3DFlipbook ? t('exportClose3D') : t('exportPreview3D')}
              </KeycapButton>
              <KeycapButton
                variant="brass"
                size="md"
                disabled={busy || !hasDrawableContent}
                onClick={() =>
                  void runExport(
                    (fresh, signal, shouldAbort) =>
                      exportPrintableFlipbookPdf(fresh, {
                        hideRoughBlue,
                        allScenes,
                        locale,
                        signal,
                        shouldAbort,
                        onProgress,
                      }),
                    { requiresFrames: 'all' }
                  )
                }
                className="flex-1"
              >
                <TrayExportIcon className="w-4 h-4" />
                {t('exportFlipbookBtn')}
              </KeycapButton>
            </div>
          </div>

          {/* 3. Shareable Animated GIF */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-desk-text font-bold text-sm">
                <ImageIcon className="w-4 h-4 text-ink-blue" />
                {t('exportGifTitle')}
              </div>
              <p className="text-xs text-desk-muted mt-1">{t('exportGifDesc')}</p>
            </div>
            <KeycapButton
              variant="ivory"
              size="sm"
              disabled={busy || !hasDrawableContent}
              onClick={() =>
                void runExport(
                  (fresh, signal, shouldAbort) =>
                    exportAnimatedGif(fresh, {
                      hideRoughBlue,
                      aspectPreset,
                      allScenes,
                      locale,
                      signal,
                      shouldAbort,
                      onProgress,
                    }),
                  { requiresFrames: 'all' }
                )
              }
              className="w-full"
            >
              {t('exportGifBtn')}
            </KeycapButton>
          </div>

          {/* 4. Paper-to-Digital / Rough-to-Final Before/After Reels Clip */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-desk-text font-bold text-sm">
                <Sparkles className="w-4 h-4 text-ink-vermilion" />
                {t('exportReelTitle')}
              </div>
              <p className="text-xs text-desk-muted mt-1">{t('exportReelDesc')}</p>
            </div>
            <button
              type="button"
              disabled={busy || !hasDrawableContent}
              onClick={() =>
                void runExport(
                  (fresh, signal, shouldAbort) =>
                    exportBeforeAfterReel(fresh, onProgress, includeSeal, aspectPreset, {
                      locale,
                      signal,
                      shouldAbort,
                    }),
                  { requiresFrames: 'active' }
                )
              }
              className="w-full min-h-[44px] py-2 px-3 rounded-xl bg-desk-surface border border-desk-border hover:border-ink-vermilion disabled:opacity-40 text-xs font-bold text-desk-text transition-colors"
            >
              {t('exportReelBtn')}
            </button>
          </div>

          {/* 5. Drawing Process Timelapse Video */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-desk-text font-bold text-sm">
                <Clock className="w-4 h-4 text-ink-brass" />
                {t('exportTimelapseTitle')} ({timelapseSteps})
              </div>
              <p className="text-xs text-desk-muted mt-1">{t('exportTimelapseDesc')}</p>
            </div>
            <button
              type="button"
              disabled={busy || timelapseSteps < 2}
              onClick={() =>
                void runExport((fresh, signal, shouldAbort) =>
                  timelapseRecorder.exportVideo(fresh.name, onProgress, { signal, shouldAbort })
                )
              }
              className="w-full min-h-[44px] py-2 px-3 rounded-xl bg-desk-surface border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text disabled:opacity-40 transition-colors"
            >
              {timelapseSteps < 2 ? t('exportTimelapseMin') : t('exportTimelapseBtn')}
            </button>
          </div>

          {/* 6. PNG Sequence ZIP */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-desk-text font-bold text-sm">
                <FileArchive className="w-4 h-4 text-ink-emerald" />
                {t('exportPngZipTitle')}
              </div>
              <p className="text-xs text-desk-muted mt-1">{t('exportPngZipDesc')}</p>
            </div>
            <button
              type="button"
              disabled={busy || !hasDrawableContent}
              onClick={() =>
                void runExport(
                  (fresh, signal, shouldAbort) =>
                    exportPngSequenceZip(fresh, {
                      hideRoughBlue,
                      transparentBg: transparentPng,
                      allScenes,
                      locale,
                      signal,
                      shouldAbort,
                      onProgress,
                    }),
                  { requiresFrames: 'all' }
                )
              }
              className="w-full min-h-[44px] py-2 px-3 rounded-xl bg-desk-surface border border-desk-border hover:border-ink-emerald disabled:opacity-40 text-xs font-bold text-desk-text transition-colors"
            >
              {t('exportPngZipBtn')}
            </button>
          </div>

          {/* 7. Game Engine Sprite Sheet ZIP */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-desk-text font-bold text-sm">
                <Grid className="w-4 h-4 text-ink-brass" />
                {t('exportSpriteTitle')}
              </div>
              <p className="text-xs text-desk-muted mt-1">{t('exportSpriteDesc')}</p>
            </div>
            <button
              type="button"
              disabled={busy || !hasDrawableContent}
              onClick={() =>
                void runExport(
                  (fresh, signal, shouldAbort) =>
                    exportSpriteSheetZip(fresh, {
                      hideRoughBlue,
                      transparentBg: transparentPng,
                      allScenes,
                      locale,
                      signal,
                      shouldAbort,
                      onProgress,
                    }),
                  { requiresFrames: 'all' }
                )
              }
              className="w-full min-h-[44px] py-2 px-3 rounded-xl bg-desk-surface border border-desk-border hover:border-ink-brass disabled:opacity-40 text-xs font-bold text-desk-text transition-colors"
            >
              {t('exportSpriteBtn')}
            </button>
          </div>

          {/* 8. Portable Project Backup */}
          <div className="rounded-2xl console-well border border-desk-border p-4 flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-desk-text font-bold text-sm">
                <Archive className="w-4 h-4 text-desk-muted" />
                {t('exportBackupTitle')}
              </div>
              <p className="text-xs text-desk-muted mt-1">{t('exportBackupDesc')}</p>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void runExport((fresh, signal, shouldAbort) =>
                  exportPortableBackupZip(fresh, onProgress, { locale, signal, shouldAbort })
                )
              }
              className="w-full min-h-[44px] py-2 px-3 rounded-xl bg-desk-surface border border-desk-border hover:border-desk-muted text-xs font-bold text-desk-text transition-colors"
            >
              {t('exportBackupBtn')}
            </button>
          </div>
        </div>

        {(busy || progressPct > 0) && (
          <div className="px-6 pb-5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-desk-muted">
              <span>{progressLabel}</span>
              <div className="flex items-center gap-2">
                <span>{progressPct}%</span>
                {busy && (
                  <button
                    type="button"
                    onClick={cancelActiveExport}
                    className="min-h-[32px] px-2.5 py-1 rounded-lg bg-ink-vermilion/15 border border-ink-vermilion/60 hover:border-ink-vermilion text-[11px] font-bold text-ink-vermilion inline-flex items-center gap-1 transition-colors"
                  >
                    <X className="w-3.5 h-3.5" />
                    <span>{t('exportCancelBtn')}</span>
                  </button>
                )}
              </div>
            </div>
            <div className="h-2 rounded-full console-well overflow-hidden border border-desk-border">
              <div
                className="h-full bg-ink-vermilion transition-all duration-150"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

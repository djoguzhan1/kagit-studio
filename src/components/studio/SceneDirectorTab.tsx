import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import {
  AlertCircle,
  Check,
  Clock,
  Copy,
  ExternalLink,
  Eye,
  Film,
  Hand,
  ImageOff,
  Loader2,
  Mic,
  Share2,
  Sparkles,
  Trash2,
  Type,
  Upload,
} from 'lucide-react';
import type { StrataMotionPresetId } from '../../engine-slot/types';
import { getStrataEngineSlot } from '../../engine-slot';
import type { InktropeActor } from '../../types/studio';
import { useStudioStore, type ActorShareResult } from '../../store/useStudioStore';
import {
  audioErrorToTranslationKey,
  isMediaAudioAbortError,
} from '../../platform/mediaAudioGate';
import { resetFileInput } from '../../platform/mediaIntakeGate';
import { StaleScopeEpochError } from '../../platform/scopeEpochGuard';
import {
  safeReleasePointerCapture,
  safeSetPointerCapture,
} from '../../utils/pointerCapture';
import { useT, useTFmt } from '../../i18n/translations';
import { AtelierButton } from '../ui/AtelierButton';
import { PegbarStrip } from '../ui/PegbarStrip';

export interface SceneDirectorTabProps {
  actor: InktropeActor;
  previewUrl: string | null;
  previewMissing: boolean;
  shareResult: ActorShareResult | null;
  onShareResult: (res: ActorShareResult | null) => void;
  onOpenShare: (shareId: string) => void;
  onPreviewError?: () => void;
}

const DURATION_OPTIONS = [4, 8, 12] as const;

function formatTimecode(totalSec: number): string {
  const safe = Math.max(0, Math.round(totalSec));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

/**
 * Studio Tab 3 — Scene & Director (`Gate-3 · %0 AI` Empty Engine Slot).
 * Pro split studio layout: obsidian `.xray-stage-surface` stage viewport,
 * `360px` `.studio-glass` director inspector, and full-width bottom timeline + export dock.
 * Persists every draft selection directly into `InktropeActor.sceneDraft` via `useStudioStore`.
 * Zero fake progress bars and zero fake MP4 downloads when disconnected.
 */
export function SceneDirectorTab({
  actor,
  previewUrl,
  previewMissing,
  shareResult,
  onShareResult,
  onOpenShare,
  onPreviewError,
}: SceneDirectorTabProps) {
  const {
    locale,
    updateActorSceneDraft,
    attachSceneSpeechAudio,
    shareActorShowcase,
    notify,
  } = useStudioStore();
  const t = useT();
  const tf = useTFmt();

  const draft = actor.sceneDraft;
  const draftSignature = JSON.stringify(draft);
  const audioInputRef = useRef<HTMLInputElement | null>(null);
  const gazePadRef = useRef<HTMLDivElement | null>(null);
  const draggingGazeRef = useRef(false);
  const shareUrlInputRef = useRef<HTMLInputElement | null>(null);
  const mountedRef = useRef(true);
  const actorIdRef = useRef(actor.id);
  const latestDraftSigRef = useRef(draftSignature);
  const prevDraftSigRef = useRef(draftSignature);
  actorIdRef.current = actor.id;
  latestDraftSigRef.current = draftSignature;

  const [speechTab, setSpeechTab] = useState<'text' | 'audio'>(() =>
    draft.speech.kind === 'audio' ? 'audio' : 'text'
  );
  const [audioBusy, setAudioBusy] = useState(false);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [exportNotice, setExportNotice] = useState<string | null>(null);
  const [sharing, setSharing] = useState(false);
  const [shareError, setShareError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [copyManualHint, setCopyManualHint] = useState(false);
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setImgFailed(false);
  }, [previewUrl]);

  useEffect(() => {
    if (prevDraftSigRef.current === draftSignature) return;
    prevDraftSigRef.current = draftSignature;
    setCopied(false);
    setCopyManualHint(false);
    if (shareResult !== null) {
      onShareResult(null);
    }
  }, [draftSignature, shareResult, onShareResult]);

  const showPreview = Boolean(previewUrl && !imgFailed);

  const activeDurationSec = draft.clips[0]?.durationSec ?? 8;
  const eyeTarget = draft.eyeTargetNormalized ?? { x: 0.5, y: 0.5 };

  const presets: ReadonlyArray<{ id: StrataMotionPresetId; label: string }> = [
    { id: 'wave', label: t('scenePresetWave') },
    { id: 'walk', label: t('scenePresetWalk') },
    { id: 'turn360', label: t('scenePresetTurn360') },
    { id: 'idle', label: t('scenePresetIdle') },
  ];

  const gazeDirections = [
    { id: 'up', label: t('sceneGazeDirUp'), x: 0.5, y: 0.18 },
    { id: 'left', label: t('sceneGazeDirLeft'), x: 0.18, y: 0.5 },
    { id: 'center', label: t('sceneGazeDirCenter'), x: 0.5, y: 0.5 },
    { id: 'right', label: t('sceneGazeDirRight'), x: 0.82, y: 0.5 },
    { id: 'down', label: t('sceneGazeDirDown'), x: 0.5, y: 0.82 },
  ] as const;

  const handleSelectPreset = (preset: StrataMotionPresetId) => {
    const nextClips = [
      {
        id: draft.clips[0]?.id ?? 'clip_main',
        preset,
        startSec: 0,
        durationSec: activeDurationSec,
      },
    ];
    updateActorSceneDraft(actor.id, { activePreset: preset, clips: nextClips });
  };

  const handleSelectDuration = (durationSec: number) => {
    updateActorSceneDraft(actor.id, {
      clips: [
        {
          id: draft.clips[0]?.id ?? 'clip_main',
          preset: draft.activePreset,
          startSec: 0,
          durationSec,
        },
      ],
    });
  };

  const handleSpeechTextChange = (nextText: string) => {
    updateActorSceneDraft(actor.id, {
      speech: nextText.length > 0 ? { kind: 'text', text: nextText, locale } : { kind: 'none' },
    });
  };

  const handleAudioFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    resetFileInput(e.target);
    if (!file || audioBusy) return;
    const requestedActorId = actor.id;
    setAudioError(null);
    setAudioBusy(true);
    try {
      await attachSceneSpeechAudio(requestedActorId, file);
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      setSpeechTab('audio');
      notify(t('sceneSpeechAudioSavedToast'), 'ok');
    } catch (err) {
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      if (err instanceof StaleScopeEpochError || isMediaAudioAbortError(err)) {
        return;
      }
      setAudioError(t(audioErrorToTranslationKey(err)));
    } finally {
      if (mountedRef.current && actorIdRef.current === requestedActorId) {
        setAudioBusy(false);
      }
    }
  };

  const handleRemoveAudio = () => {
    setAudioError(null);
    updateActorSceneDraft(actor.id, { speech: { kind: 'none' } });
  };

  const updateGazeFromPointer = (clientX: number, clientY: number) => {
    if (!draft.eyeFollowEnabled || !gazePadRef.current) return;
    const rect = gazePadRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(1, Number(((clientX - rect.left) / rect.width).toFixed(3))));
    const y = Math.max(0, Math.min(1, Number(((clientY - rect.top) / rect.height).toFixed(3))));
    updateActorSceneDraft(actor.id, { eyeTargetNormalized: { x, y } });
  };

  const handleGazePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!draft.eyeFollowEnabled) return;
    draggingGazeRef.current = true;
    safeSetPointerCapture(e.currentTarget, e.pointerId);
    updateGazeFromPointer(e.clientX, e.clientY);
  };

  const handleGazePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingGazeRef.current || !draft.eyeFollowEnabled) return;
    updateGazeFromPointer(e.clientX, e.clientY);
  };

  const handleGazePointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingGazeRef.current = false;
    safeReleasePointerCapture(e.currentTarget, e.pointerId);
  };

  const handleExportVideo = (format: 'mp4' | 'transparent-video') => {
    const caps = getStrataEngineSlot().getCapabilities();
    if (caps.connectionState !== 'ready' || !caps.supportedExports.includes(format)) {
      const msg = t('sceneExportEnginePendingNotice');
      setExportNotice(msg);
      notify(msg, 'info');
      return;
    }
    setExportNotice(t('sceneExportEngineReadyHint'));
  };

  const handleShareLink = async () => {
    if (sharing) return;
    const requestedActorId = actor.id;
    const requestedDraftSig = latestDraftSigRef.current;
    setShareError(null);
    setCopied(false);
    setCopyManualHint(false);
    setSharing(true);
    try {
      const res = await shareActorShowcase(requestedActorId);
      if (
        !mountedRef.current ||
        actorIdRef.current !== requestedActorId ||
        latestDraftSigRef.current !== requestedDraftSig
      ) {
        return;
      }
      onShareResult(res);
    } catch (err) {
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      if (err instanceof StaleScopeEpochError || (err instanceof Error && err.name === 'AbortError')) {
        return;
      }
      setShareError(t('sheetShareErr'));
    } finally {
      if (mountedRef.current && actorIdRef.current === requestedActorId) {
        setSharing(false);
      }
    }
  };

  const handleCopyLink = async () => {
    if (!shareResult?.url) return;
    const requestedActorId = actor.id;
    const requestedUrl = shareResult.url;
    if (typeof navigator === 'undefined' || !navigator.clipboard?.writeText) {
      setCopied(false);
      setCopyManualHint(true);
      shareUrlInputRef.current?.select();
      notify(t('shareCopyManualHint'), 'info');
      return;
    }
    try {
      await navigator.clipboard.writeText(requestedUrl);
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      setCopyManualHint(false);
      setCopied(true);
      notify(t('sheetShareCopiedBtn'), 'ok');
    } catch {
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      setCopied(false);
      setCopyManualHint(true);
      shareUrlInputRef.current?.select();
      notify(t('shareCopyManualHint'), 'info');
    }
  };

  const activePresetLabel =
    presets.find((p) => p.id === draft.activePreset)?.label ?? t('scenePresetIdle');

  return (
    <div className="space-y-5">
      {/* Top Split Workspace: Obsidian Stage Viewport + Glass Director Panel */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_360px] lg:items-stretch">
        {/* Left/Center Obsidian Stage Viewport */}
        <section className="xray-stage-surface crop-marks flex flex-col overflow-hidden rounded-3xl border border-accent-sketch/35">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 bg-[#05050A]/85 px-4 py-2.5">
            <span className="inline-flex items-center gap-1.5 rounded-md border border-[#4ADE80]/50 bg-[#0E1D17] px-2.5 py-1 font-mono text-xs font-medium leading-none text-[#4ADE80]">
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#4ADE80]" aria-hidden="true" />
              {t('showcaseStampZeroAi')}
            </span>

            <span className="rounded-md border border-white/15 bg-[#161824] px-2.5 py-1 font-mono text-xs font-medium text-[#F4F4F8]">
              {activePresetLabel}
            </span>
          </div>

          <div className="flex min-h-[300px] flex-1 items-center justify-center p-5 sm:p-8 lg:min-h-[460px]">
            <div
              className={`flex aspect-[4/3] max-h-[440px] w-full max-w-xl flex-col items-center justify-center overflow-hidden rounded-2xl border p-4 sm:p-5 ${
                showPreview
                  ? 'ink-lightbox-plate border-[#3B4059]'
                  : 'border-dashed border-[#A855F7]/45 bg-[#0E0F16]/85'
              }`}
            >
              {showPreview ? (
                <>
                  <PegbarStrip className="mb-2 shrink-0 !text-[#0B0D14]" />
                  <img
                    src={previewUrl!}
                    alt={actor.name}
                    onError={() => {
                      setImgFailed(true);
                      onPreviewError?.();
                    }}
                    className="min-h-0 w-full flex-1 object-contain"
                  />
                </>
              ) : (
                <div className="flex h-full w-full flex-col items-center justify-center gap-2 px-4 text-center">
                  <ImageOff className="h-6 w-6 text-[#A3A8BD]" aria-hidden="true" />
                  <span className="text-xs font-medium text-[#A3A8BD]">
                    {previewMissing || imgFailed ? t('castNoPreview') : t('dropzoneValidating')}
                  </span>
                </div>
              )}
            </div>
          </div>

          <p className="border-t border-white/10 bg-[#05050A]/85 px-4 py-2.5 text-center text-xs leading-relaxed text-[#A3A8BD]">
            {t('sceneSpeechDraftNote')}
          </p>
        </section>

        {/* Right Glass Director Panel */}
        <aside className="studio-glass flex flex-col gap-5 rounded-3xl p-5 lg:w-[360px]">
          {/* Motion Presets */}
          <div className="space-y-2.5">
            <h2 className="flex items-center gap-2 text-sm font-extrabold tracking-tight text-ink-primary sm:text-base">
              <Hand className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
              <span>{t('sceneMotionHeading')}</span>
            </h2>
            <div className="grid grid-cols-2 gap-2">
              {presets.map((preset) => {
                const selected = draft.activePreset === preset.id;
                return (
                  <AtelierButton
                    key={preset.id}
                    variant={selected ? 'primary' : 'secondary'}
                    size="sm"
                    aria-pressed={selected}
                    onClick={() => handleSelectPreset(preset.id)}
                  >
                    <span>{preset.label}</span>
                  </AtelierButton>
                );
              })}
            </div>
          </div>

          {/* Speech / Text Lip-Sync Draft */}
          <div className="space-y-2.5 border-t border-line pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-2 text-sm font-extrabold tracking-tight text-ink-primary">
                <Mic className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
                <span>{t('sceneSpeechHeading')}</span>
              </h3>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <AtelierButton
                variant={speechTab === 'text' ? 'sketch' : 'ghost'}
                size="sm"
                aria-pressed={speechTab === 'text'}
                onClick={() => setSpeechTab('text')}
              >
                <Type className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{t('sceneSpeechModeText')}</span>
              </AtelierButton>
              <AtelierButton
                variant={speechTab === 'audio' ? 'sketch' : 'ghost'}
                size="sm"
                aria-pressed={speechTab === 'audio'}
                onClick={() => setSpeechTab('audio')}
              >
                <Mic className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{t('sceneSpeechModeAudio')}</span>
              </AtelierButton>
            </div>

            {speechTab === 'text' ? (
              <div className="space-y-1.5">
                <label
                  htmlFor="scene-speech-text"
                  className="block text-xs font-semibold text-ink-primary"
                >
                  {t('sceneSpeechTextLabel')}
                </label>
                <textarea
                  id="scene-speech-text"
                  rows={2}
                  maxLength={500}
                  value={draft.speech.kind === 'text' ? draft.speech.text : ''}
                  onChange={(e) => handleSpeechTextChange(e.target.value)}
                  placeholder={t('sceneSpeechTextPlaceholder')}
                  className="w-full resize-none rounded-2xl border border-line bg-canvas px-3.5 py-2.5 text-sm leading-relaxed text-ink-primary placeholder:text-ink-muted focus:border-accent-sketch focus:outline-none"
                />
              </div>
            ) : (
              <div className="space-y-2.5">
                <input
                  ref={audioInputRef}
                  type="file"
                  accept="audio/*"
                  onChange={(e) => void handleAudioFileChange(e)}
                  className="sr-only"
                  aria-hidden="true"
                  tabIndex={-1}
                />
                <AtelierButton
                  variant="secondary"
                  size="md"
                  fullWidth
                  disabled={audioBusy}
                  onClick={() => audioInputRef.current?.click()}
                >
                  {audioBusy ? (
                    <Loader2 className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
                  ) : (
                    <Upload className="h-4 w-4 shrink-0" aria-hidden="true" />
                  )}
                  <span>{t('sceneSpeechUploadAudioBtn')}</span>
                </AtelierButton>

                {draft.speech.kind === 'audio' && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-status-ok/50 bg-status-ok/10 px-3 py-1.5">
                    <span className="text-xs font-semibold text-ink-primary">
                      {draft.speech.durationSec > 0
                        ? tf('sceneSpeechAudioDurationFmt', {
                            duration: formatTimecode(draft.speech.durationSec),
                          })
                        : t('sceneSpeechAudioAttached')}
                    </span>
                    <AtelierButton variant="ghost" size="sm" onClick={handleRemoveAudio}>
                      <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>{t('sceneSpeechRemoveAudioBtn')}</span>
                    </AtelierButton>
                  </div>
                )}

                {audioError && (
                  <div
                    role="alert"
                    className="flex items-start gap-2 rounded-xl border border-accent-vermilion/60 bg-accent-vermilion/10 px-3.5 py-2.5 text-xs font-semibold text-ink-primary"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{audioError}</span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Auto-Blink & Eye Tracking Controls */}
          <div className="space-y-2.5 border-t border-line pt-4">
            <h3 className="flex items-center gap-2 text-sm font-extrabold tracking-tight text-ink-primary">
              <Eye className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
              <span>{t('sceneEyeHeading')}</span>
            </h3>

            <button
              type="button"
              role="switch"
              aria-checked={draft.autoBlink}
              onClick={() =>
                updateActorSceneDraft(actor.id, { autoBlink: !draft.autoBlink })
              }
              className="flex min-h-[44px] w-full items-center justify-between gap-3 rounded-xl border border-line bg-canvas px-3.5 py-2 text-xs font-bold text-ink-primary transition-colors hover:bg-subtle"
            >
              <span>{t('sceneAutoBlinkLabel')}</span>
              <span
                aria-hidden="true"
                className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                  draft.autoBlink
                    ? 'border-status-ok bg-status-ok'
                    : 'border-ink-muted bg-subtle'
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 rounded-full transition-transform ${
                    draft.autoBlink ? 'translate-x-4 bg-paper' : 'translate-x-0.5 bg-ink-muted'
                  }`}
                />
              </span>
            </button>

            <button
              type="button"
              role="switch"
              aria-checked={draft.eyeFollowEnabled}
              onClick={() =>
                updateActorSceneDraft(actor.id, {
                  eyeFollowEnabled: !draft.eyeFollowEnabled,
                })
              }
              className="flex min-h-[44px] w-full items-center justify-between gap-3 rounded-xl border border-line bg-canvas px-3.5 py-2 text-xs font-bold text-ink-primary transition-colors hover:bg-subtle"
            >
              <span>{t('sceneEyeFollowLabel')}</span>
              <span
                aria-hidden="true"
                className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                  draft.eyeFollowEnabled
                    ? 'border-accent-sketch bg-accent-sketch'
                    : 'border-ink-muted bg-subtle'
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 rounded-full transition-transform ${
                    draft.eyeFollowEnabled
                      ? 'translate-x-4 bg-paper'
                      : 'translate-x-0.5 bg-ink-muted'
                  }`}
                />
              </span>
            </button>

            <div
              ref={gazePadRef}
              role="group"
              aria-label={t('sceneGazePadAria')}
              onPointerDown={handleGazePointerDown}
              onPointerMove={handleGazePointerMove}
              onPointerUp={handleGazePointerUp}
              onPointerCancel={handleGazePointerUp}
              className={`sketch-guide-frame relative h-28 w-full touch-none select-none overflow-hidden rounded-2xl ${
                draft.eyeFollowEnabled ? 'cursor-crosshair' : 'opacity-55'
              }`}
            >
              <span
                aria-hidden="true"
                className="pointer-events-none absolute left-1/2 top-0 h-full w-px -translate-x-1/2 bg-accent-sketch/25"
              />
              <span
                aria-hidden="true"
                className="pointer-events-none absolute left-0 top-1/2 h-px w-full -translate-y-1/2 bg-accent-sketch/25"
              />
              <span
                aria-hidden="true"
                style={{
                  left: `${Math.round(eyeTarget.x * 100)}%`,
                  top: `${Math.round(eyeTarget.y * 100)}%`,
                }}
                className="pointer-events-none absolute h-5 w-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-accent-sketch bg-paper"
              />
            </div>

            <p className="text-xs leading-relaxed text-ink-muted">
              {draft.eyeFollowEnabled ? t('sceneGazePadHint') : t('sceneGazeOffHint')}
            </p>

            <div className="flex flex-wrap gap-1.5">
              {gazeDirections.map((dir) => {
                const isSelected =
                  Math.abs(eyeTarget.x - dir.x) < 0.08 &&
                  Math.abs(eyeTarget.y - dir.y) < 0.08;
                return (
                  <AtelierButton
                    key={dir.id}
                    variant={isSelected && draft.eyeFollowEnabled ? 'sketch' : 'secondary'}
                    size="sm"
                    disabled={!draft.eyeFollowEnabled}
                    aria-pressed={isSelected && draft.eyeFollowEnabled}
                    onClick={() =>
                      updateActorSceneDraft(actor.id, {
                        eyeTargetNormalized: { x: dir.x, y: dir.y },
                      })
                    }
                  >
                    <span>{dir.label}</span>
                  </AtelierButton>
                );
              })}
            </div>
          </div>
        </aside>
      </div>

      {/* Bottom Full-Width Studio Glass Timeline & 3 Honest Export Actions Dock */}
      <section className="studio-glass space-y-4 rounded-3xl p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <h3 className="flex items-center gap-2 text-sm font-extrabold tracking-tight text-ink-primary sm:text-base">
              <Clock className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
              <span>{t('sceneTimelineHeading')}</span>
            </h3>
            <span className="rounded-md border border-line bg-subtle px-2.5 py-1 font-mono text-xs font-medium text-ink-primary">
              00:00 / {formatTimecode(activeDurationSec)}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-xs font-semibold text-ink-muted">
              {t('sceneDurationLabel')}
            </span>
            {DURATION_OPTIONS.map((sec) => (
              <AtelierButton
                key={sec}
                variant={activeDurationSec === sec ? 'sketch' : 'secondary'}
                size="sm"
                aria-pressed={activeDurationSec === sec}
                onClick={() => handleSelectDuration(sec)}
              >
                <span>{tf('sceneDurationSecFmt', { sec })}</span>
              </AtelierButton>
            ))}
          </div>
        </div>

        {/* Clean visual clip track (zero progress / progressbar elements) */}
        <div className="sketch-guide-frame flex min-h-[56px] items-center justify-between gap-3 rounded-2xl px-4 py-3">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-status-ok" aria-hidden="true" />
            <span className="truncate text-xs font-bold text-ink-primary sm:text-sm">
              {activePresetLabel}
            </span>
          </div>
          <span className="shrink-0 font-mono text-xs font-medium text-ink-muted">
            {tf('sceneDurationSecFmt', { sec: activeDurationSec })}
          </span>
        </div>

        {/* 3 Clear Honest Export Buttons */}
        <div className="space-y-3 border-t border-line pt-4">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
            <h4 className="text-xs font-extrabold tracking-tight text-ink-primary sm:text-sm">
              {t('sceneExportHeading')}
            </h4>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            <AtelierButton
              variant="secondary"
              size="lg"
              fullWidth
              onClick={() => handleExportVideo('mp4')}
            >
              <Film className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{t('sceneExportMp4Btn')}</span>
            </AtelierButton>

            <AtelierButton
              variant="secondary"
              size="lg"
              fullWidth
              onClick={() => handleExportVideo('transparent-video')}
            >
              <Film className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{t('sceneExportTransparentBtn')}</span>
            </AtelierButton>

            <AtelierButton
              variant="primary"
              size="lg"
              fullWidth
              disabled={sharing}
              onClick={() => void handleShareLink()}
            >
              {sharing ? (
                <Loader2 className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
              ) : (
                <Share2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              )}
              <span>{t('sceneExportLinkBtn')}</span>
            </AtelierButton>
          </div>

          {exportNotice && (
            <p
              role="status"
              aria-live="polite"
              className="atelier-pop-in rounded-xl border border-accent-sketch/50 bg-accent-sketch/10 px-4 py-3 text-xs font-semibold text-ink-primary"
            >
              {exportNotice}
            </p>
          )}

          {shareError && (
            <p
              role="alert"
              className="rounded-xl border border-accent-vermilion/60 bg-accent-vermilion/10 px-4 py-3 text-xs font-semibold text-ink-primary"
            >
              {shareError}
            </p>
          )}

          {shareResult && (
            <div className="atelier-pop-in space-y-2.5 rounded-2xl border border-status-ok/50 bg-status-ok/10 p-3.5">
              <p className="text-xs font-bold text-ink-primary">
                {t('sheetShareReadyLabel')}
              </p>
              {shareResult.offlineFallback && (
                <p className="text-xs leading-relaxed text-ink-muted">
                  {t('sheetShareOfflineNote')}
                </p>
              )}
              <input
                ref={shareUrlInputRef}
                type="text"
                readOnly
                value={shareResult.url}
                aria-label={t('sheetShareReadyLabel')}
                onFocus={(e) => e.currentTarget.select()}
                className="min-h-[44px] w-full rounded-xl border border-line bg-paper px-3 font-mono text-xs text-ink-primary focus:border-accent-sketch focus:outline-none"
              />
              {copyManualHint && (
                <p role="status" className="text-xs leading-relaxed text-ink-muted">
                  {t('shareCopyManualHint')}
                </p>
              )}
              <div className="flex flex-wrap items-center gap-2">
                <AtelierButton variant="secondary" size="sm" onClick={() => void handleCopyLink()}>
                  {copied ? (
                    <Check className="h-4 w-4 shrink-0 text-status-ok" aria-hidden="true" />
                  ) : (
                    <Copy className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
                  )}
                  <span>{copied ? t('sheetShareCopiedBtn') : t('sheetShareCopyBtn')}</span>
                </AtelierButton>
                <AtelierButton
                  variant="sketch"
                  size="sm"
                  onClick={() => {
                    if (shareResult.shareId) {
                      onOpenShare(shareResult.shareId);
                    } else if (typeof window !== 'undefined') {
                      window.location.href = shareResult.url;
                    }
                  }}
                >
                  <ExternalLink className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
                  <span>{t('sheetShareOpenBtn')}</span>
                </AtelierButton>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}

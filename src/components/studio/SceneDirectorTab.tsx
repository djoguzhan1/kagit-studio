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
import { AtelierStamp } from '../ui/AtelierStamp';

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
 * Persists every draft selection directly into `InktropeActor.sceneDraft` via `useStudioStore`
 * (motion preset, voice/text lip-sync draft, blink/eye-tracking target, simple duration strip).
 * Shows zero fake render progress bars and zero fake MP4 downloads when disconnected.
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
    <div className="space-y-6">
      {/* Header stamp + Preview + Motion preset selector */}
      <section className="atelier-card space-y-5 rounded-3xl p-5 sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <AtelierStamp tone="ok">{t('showcaseStampZeroAi')}</AtelierStamp>
          <span className="text-xs font-medium text-ink-muted">
            {t('sceneSpeechDraftNote')}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <div
              className={`flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-2xl border border-line p-4 ${
                showPreview ? 'ink-lightbox-plate' : 'bg-canvas'
              }`}
            >
              {showPreview ? (
                <img
                  src={previewUrl!}
                  alt={actor.name}
                  onError={() => {
                    setImgFailed(true);
                    onPreviewError?.();
                  }}
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="sketch-guide-frame flex h-full w-full flex-col items-center justify-center gap-2 rounded-xl px-4 text-center">
                  <ImageOff className="h-6 w-6 text-ink-muted" aria-hidden="true" />
                  <span className="text-xs font-medium text-ink-muted">
                    {previewMissing || imgFailed ? t('castNoPreview') : t('dropzoneValidating')}
                  </span>
                </div>
              )}
            </div>
          </div>

          <div className="space-y-5 lg:col-span-7">
            {/* Motion presets */}
            <div className="space-y-3">
              <h2 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-ink-primary">
                <Hand className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
                <span>{t('sceneMotionHeading')}</span>
              </h2>
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                {presets.map((preset) => {
                  const selected = draft.activePreset === preset.id;
                  return (
                    <AtelierButton
                      key={preset.id}
                      variant={selected ? 'primary' : 'secondary'}
                      size="md"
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
            <div className="space-y-3 border-t border-line pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-ink-primary">
                  <Mic className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
                  <span>{t('sceneSpeechHeading')}</span>
                </h3>
                <div className="flex items-center gap-1.5">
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
                    rows={3}
                    maxLength={500}
                    value={draft.speech.kind === 'text' ? draft.speech.text : ''}
                    onChange={(e) => handleSpeechTextChange(e.target.value)}
                    placeholder={t('sceneSpeechTextPlaceholder')}
                    className="w-full resize-none rounded-2xl border border-line bg-canvas px-4 py-3 text-sm leading-relaxed text-ink-primary placeholder:text-ink-muted focus:border-accent-sketch focus:outline-none"
                  />
                </div>
              ) : (
                <div className="space-y-3">
                  <input
                    ref={audioInputRef}
                    type="file"
                    accept="audio/*"
                    onChange={(e) => void handleAudioFileChange(e)}
                    className="sr-only"
                    aria-hidden="true"
                    tabIndex={-1}
                  />
                  <div className="flex flex-wrap items-center gap-2.5">
                    <AtelierButton
                      variant="secondary"
                      size="md"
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
                      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-status-ok/50 bg-status-ok/10 px-3 py-1.5">
                        <span className="text-xs font-semibold text-ink-primary">
                          {draft.speech.durationSec > 0
                            ? tf('sceneSpeechAudioDurationFmt', {
                                duration: formatTimecode(draft.speech.durationSec),
                              })
                            : t('sceneSpeechAudioAttached')}
                        </span>
                        <AtelierButton
                          variant="ghost"
                          size="sm"
                          onClick={handleRemoveAudio}
                        >
                          <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                          <span>{t('sceneSpeechRemoveAudioBtn')}</span>
                        </AtelierButton>
                      </div>
                    )}
                  </div>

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
          </div>
        </div>
      </section>

      {/* Auto-Blink & Eye Tracking Target */}
      <section className="atelier-card grid grid-cols-1 gap-6 rounded-3xl p-5 sm:p-6 md:grid-cols-2">
        <div className="space-y-4">
          <h3 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-ink-primary">
            <Eye className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
            <span>{t('sceneEyeHeading')}</span>
          </h3>

          <div className="space-y-2.5">
            <button
              type="button"
              role="switch"
              aria-checked={draft.autoBlink}
              onClick={() =>
                updateActorSceneDraft(actor.id, { autoBlink: !draft.autoBlink })
              }
              className="flex min-h-[44px] w-full items-center justify-between gap-3 rounded-2xl border border-line bg-canvas px-4 py-2.5 text-xs font-bold text-ink-primary transition-colors hover:bg-subtle"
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
              className="flex min-h-[44px] w-full items-center justify-between gap-3 rounded-2xl border border-line bg-canvas px-4 py-2.5 text-xs font-bold text-ink-primary transition-colors hover:bg-subtle"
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
          </div>

          <p className="text-xs leading-relaxed text-ink-muted">
            {draft.eyeFollowEnabled ? t('sceneGazePadHint') : t('sceneGazeOffHint')}
          </p>

          <div className="flex flex-wrap gap-2">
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

        <div className="flex items-center justify-center">
          <div
            ref={gazePadRef}
            role="group"
            aria-label={t('sceneGazePadAria')}
            onPointerDown={handleGazePointerDown}
            onPointerMove={handleGazePointerMove}
            onPointerUp={handleGazePointerUp}
            onPointerCancel={handleGazePointerUp}
            className={`sketch-guide-frame relative aspect-[4/3] w-full max-w-sm touch-none select-none overflow-hidden rounded-2xl ${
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
        </div>
      </section>

      {/* Simple Timeline Strip */}
      <section className="atelier-card space-y-4 rounded-3xl p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-ink-primary">
            <Clock className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
            <span>{t('sceneTimelineHeading')}</span>
          </h3>
          <span className="rounded-md border border-line bg-subtle px-2.5 py-1 font-mono text-xs font-medium text-ink-primary">
            00:00 / {formatTimecode(activeDurationSec)}
          </span>
        </div>

        <div className="sketch-guide-frame flex min-h-[56px] items-center justify-between gap-3 rounded-2xl px-4 py-3">
          <span className="text-xs font-bold text-ink-primary">{activePresetLabel}</span>
          <span className="font-mono text-xs font-medium text-ink-muted">
            {tf('sceneDurationSecFmt', { sec: activeDurationSec })}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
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
      </section>

      {/* 3 Clear Export Actions */}
      <section className="atelier-card space-y-4 rounded-3xl p-5 sm:p-6">
        <h3 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-ink-primary">
          <Sparkles className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
          <span>{t('sceneExportHeading')}</span>
        </h3>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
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
      </section>
    </div>
  );
}

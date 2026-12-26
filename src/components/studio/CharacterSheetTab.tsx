import { useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  ExternalLink,
  Eye,
  ImageOff,
  Loader2,
  MessageCircle,
  Share2,
  Smile,
  User,
} from 'lucide-react';
import type { InktropeActor } from '../../types/studio';
import { useStudioStore, type ActorShareResult } from '../../store/useStudioStore';
import { StaleScopeEpochError } from '../../platform/scopeEpochGuard';
import { useT } from '../../i18n/translations';
import { AtelierButton } from '../ui/AtelierButton';
import { AtelierStamp } from '../ui/AtelierStamp';
import { PegbarStrip } from '../ui/PegbarStrip';

export interface CharacterSheetTabProps {
  actor: InktropeActor;
  previewUrl: string | null;
  previewMissing: boolean;
  shareResult: ActorShareResult | null;
  onShareResult: (res: ActorShareResult | null) => void;
  onOpenShare: (shareId: string) => void;
  onPreviewError?: () => void;
}

/**
 * Studio Tab 1 — Character Sheet (`Gate-0` & `Gate-1` Empty Engine Slot).
 * Pro split studio layout: obsidian `.xray-stage-surface` viewport with untouched artist artwork
 * on `.ink-lightbox-plate`, glass inspector with share action + 4 expression slots,
 * and full-width 5-angle blueprint strip underneath.
 */
export function CharacterSheetTab({
  actor,
  previewUrl,
  previewMissing,
  shareResult,
  onShareResult,
  onOpenShare,
  onPreviewError,
}: CharacterSheetTabProps) {
  const { shareActorShowcase, notify } = useStudioStore();
  const t = useT();

  const mountedRef = useRef(true);
  const actorIdRef = useRef(actor.id);
  const shareUrlInputRef = useRef<HTMLInputElement | null>(null);
  actorIdRef.current = actor.id;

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

  const showPreview = Boolean(previewUrl && !imgFailed);
  const handleImgError = () => {
    setImgFailed(true);
    onPreviewError?.();
  };

  const angles = [
    { id: 'front', label: t('sheetAngleFront'), isOriginal: true },
    { id: 'threeQuarterLeft', label: t('sheetAngleThreeQuarterLeft'), isOriginal: false },
    { id: 'threeQuarterRight', label: t('sheetAngleThreeQuarterRight'), isOriginal: false },
    { id: 'profile90', label: t('sheetAngleProfile90'), isOriginal: false },
    { id: 'back180', label: t('sheetAngleBack180'), isOriginal: false },
  ] as const;

  const expressions = [
    { id: 'blink', label: t('sheetExprBlink'), Icon: Eye },
    { id: 'talk', label: t('sheetExprTalk'), Icon: MessageCircle },
    { id: 'mouthO', label: t('sheetExprMouthO'), Icon: Smile },
    { id: 'mouthClosed', label: t('sheetExprMouthClosed'), Icon: User },
  ] as const;

  const handleShare = async () => {
    if (sharing) return;
    const requestedActorId = actor.id;
    setShareError(null);
    setCopied(false);
    setCopyManualHint(false);
    setSharing(true);
    try {
      const result = await shareActorShowcase(requestedActorId);
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      onShareResult(result);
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

  const handleOpenLink = () => {
    if (!shareResult) return;
    if (shareResult.shareId) {
      onOpenShare(shareResult.shareId);
      return;
    }
    if (typeof window !== 'undefined') {
      window.location.href = shareResult.url;
    }
  };

  return (
    <div className="space-y-5">
      {/* Top Split Workspace: Obsidian Viewport + Glass Inspector */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_360px] lg:items-stretch">
        {/* Left/Center Obsidian Viewport */}
        <section className="xray-stage-surface crop-marks flex flex-col overflow-hidden rounded-3xl border border-accent-sketch/35">
          <div className="flex items-center justify-between gap-2 border-b border-white/10 bg-[#05050A]/85 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <span className="hidden items-center gap-1.5 sm:inline-flex" aria-hidden="true">
                <span className="h-2.5 w-2.5 rounded-full bg-[#FF6B4A]/80" />
                <span className="h-2.5 w-2.5 rounded-full bg-[#FBBF24]/80" />
                <span className="h-2.5 w-2.5 rounded-full bg-[#4ADE80]/80" />
              </span>
              <span className="rounded-md border border-[#C084FC]/45 bg-[#161824] px-2.5 py-1 font-mono text-xs font-medium text-[#C084FC]">
                {t('showcaseStampOriginal')}
              </span>
            </div>

            <span className="font-mono text-xs font-medium text-[#A3A8BD]">
              {actor.width} × {actor.height}
            </span>
          </div>

          <div className="flex flex-1 items-center justify-center p-5 sm:p-8">
            <div
              className={`flex aspect-[4/3] max-h-[460px] w-full max-w-2xl flex-col items-center justify-center overflow-hidden rounded-2xl border p-4 sm:p-5 ${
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
                    onError={handleImgError}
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

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 bg-[#05050A]/85 px-4 py-2.5 text-xs">
            <span className="font-semibold text-[#F4F4F8]">{t('sheetOriginalTitle')}</span>
            <span className="text-[#A3A8BD]">{t('sheetOriginalSub')}</span>
          </div>
        </section>

        {/* Right Glass Inspector: Original Info, Share Action & 4 Expressions */}
        <aside className="studio-glass flex flex-col justify-between gap-5 rounded-3xl p-5 lg:w-[360px]">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <AtelierStamp tone="sketch">{t('showcaseStampOriginal')}</AtelierStamp>
              <span className="rounded-md border border-line bg-subtle px-2 py-1 font-mono text-xs font-medium text-ink-primary">
                {actor.width}×{actor.height}
              </span>
            </div>

            <div className="space-y-1.5">
              <h2 className="text-lg font-extrabold tracking-tight text-ink-primary sm:text-xl">
                {t('sheetOriginalTitle')}
              </h2>
              <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
                {t('sheetOriginalSub')}
              </p>
            </div>

            <AtelierButton
              variant="primary"
              size="lg"
              fullWidth
              disabled={sharing}
              onClick={() => void handleShare()}
            >
              {sharing ? (
                <Loader2 className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
              ) : (
                <Share2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              )}
              <span>{sharing ? t('sheetShareCreating') : t('sheetShareBtn')}</span>
            </AtelierButton>

            {shareError && (
              <p
                role="alert"
                className="rounded-xl border border-accent-vermilion/60 bg-accent-vermilion/10 px-3.5 py-2.5 text-xs font-semibold text-ink-primary"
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
                  <AtelierButton variant="sketch" size="sm" onClick={handleOpenLink}>
                    <ExternalLink className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
                    <span>{t('sheetShareOpenBtn')}</span>
                  </AtelierButton>
                </div>
              </div>
            )}
          </div>

          {/* 4 Expression Blueprint Slots */}
          <div className="space-y-3 border-t border-line pt-4">
            <h3 className="text-sm font-extrabold tracking-tight text-ink-primary">
              {t('sheetExpressionsHeading')}
            </h3>
            <div className="grid grid-cols-2 gap-2.5">
              {expressions.map(({ id, label, Icon }) => (
                <div
                  key={id}
                  data-expression-slot={id}
                  className="sketch-guide-frame flex flex-col items-center gap-2 rounded-2xl px-2.5 py-4 text-center"
                >
                  <span className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-line bg-paper text-accent-sketch">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <span className="text-xs font-bold text-ink-primary">{label}</span>
                </div>
              ))}
            </div>
          </div>
        </aside>
      </div>

      {/* Bottom Full-Width 5-Angle Blueprint Strip */}
      <section className="studio-glass space-y-4 rounded-3xl p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-extrabold tracking-tight text-ink-primary sm:text-lg">
            {t('sheetAnglesHeading')}
          </h3>
          <AtelierStamp tone="ink">{t('studioReadySlotHint')}</AtelierStamp>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          {angles.map((angle, idx) => (
            <div
              key={angle.id}
              data-angle-slot={angle.id}
              className={`flex flex-col gap-2.5 rounded-2xl p-3 ${
                angle.isOriginal
                  ? 'border border-accent-sketch/50 bg-canvas'
                  : 'sketch-guide-frame'
              }`}
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="text-xs font-bold text-ink-primary">{angle.label}</span>
                <span className="font-mono text-xs font-medium text-ink-muted">
                  {String(idx + 1).padStart(2, '0')}
                </span>
              </div>

              <div
                className={`flex aspect-[3/4] w-full items-center justify-center overflow-hidden rounded-xl border p-2 text-center ${
                  angle.isOriginal && showPreview
                    ? 'ink-lightbox-plate border-[#3B4059]'
                    : angle.isOriginal
                      ? 'border-line bg-paper'
                      : 'border-dashed border-accent-sketch/35 bg-canvas/70'
                }`}
              >
                {angle.isOriginal && showPreview ? (
                  <img
                    src={previewUrl!}
                    alt={`${actor.name} — ${angle.label}`}
                    onError={handleImgError}
                    className="h-full w-full object-contain"
                  />
                ) : angle.isOriginal ? (
                  <p className="px-1 text-xs leading-snug text-ink-muted">
                    {previewMissing || imgFailed ? t('castNoPreview') : t('dropzoneValidating')}
                  </p>
                ) : (
                  <div className="flex flex-col items-center gap-1.5">
                    <span
                      aria-hidden="true"
                      className="h-2 w-2 rounded-full border border-accent-sketch/70"
                    />
                    <span className="font-mono text-xs font-medium text-ink-muted">
                      {angle.label}
                    </span>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

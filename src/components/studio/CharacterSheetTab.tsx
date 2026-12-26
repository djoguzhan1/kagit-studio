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
 * Displays the artist's untouched original drawing with the "Birebir Senin Çizgin" stamp,
 * honest empty guide slots for the 4 remaining angles & 4 expressions, and a live
 * one-click "Karakter Sayfasını Paylaş" flow backed by `POST /api/share`.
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
    <div className="space-y-6">
      {/* Main Frame: Untouched Original Drawing */}
      <section className="atelier-card rounded-3xl p-5 sm:p-7">
        <div className="grid grid-cols-1 items-center gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <div
              className={`flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-2xl border border-line p-4 ${
                showPreview ? 'ink-lightbox-plate' : 'bg-canvas'
              }`}
            >
              {showPreview ? (
                <img
                  src={previewUrl!}
                  alt={actor.name}
                  onError={handleImgError}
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

          <div className="flex flex-col gap-4 lg:col-span-5">
            <div className="flex flex-wrap items-center gap-2">
              <AtelierStamp tone="sketch">{t('showcaseStampOriginal')}</AtelierStamp>
            </div>

            <div className="space-y-1.5">
              <h2 className="text-xl font-extrabold tracking-tight text-ink-primary sm:text-2xl">
                {t('sheetOriginalTitle')}
              </h2>
              <p className="text-sm leading-relaxed text-ink-muted">
                {t('sheetOriginalSub')}
              </p>
            </div>

            <p className="font-mono text-xs font-medium text-ink-muted">
              {actor.width}×{actor.height}
            </p>

            <div className="pt-1">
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
            </div>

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
        </div>
      </section>

      {/* 5-Angle Turnaround Grid */}
      <section className="atelier-card space-y-4 rounded-3xl p-5 sm:p-6">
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
                  ? 'border border-line bg-canvas'
                  : 'sketch-guide-frame'
              }`}
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="text-xs font-bold text-ink-primary">{angle.label}</span>
                {angle.isOriginal && (
                  <span
                    className="h-2 w-2 shrink-0 rounded-full bg-accent-sketch"
                    aria-hidden="true"
                  />
                )}
              </div>

              <div
                className={`flex aspect-[3/4] w-full items-center justify-center overflow-hidden rounded-xl border p-2 text-center ${
                  angle.isOriginal && showPreview
                    ? 'ink-lightbox-plate border-line/70'
                    : angle.isOriginal
                      ? 'border-line/70 bg-paper'
                      : 'border-dashed border-accent-sketch/30 bg-paper/60'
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
                  <span
                    aria-hidden="true"
                    className="font-mono text-xs font-medium tracking-wide text-ink-muted/75"
                  >
                    {String(idx + 1).padStart(2, '0')}
                  </span>
                )}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 4-Expression Strip */}
      <section className="atelier-card space-y-4 rounded-3xl p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-extrabold tracking-tight text-ink-primary sm:text-lg">
            {t('sheetExpressionsHeading')}
          </h3>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {expressions.map(({ id, label, Icon }) => (
            <div
              key={id}
              data-expression-slot={id}
              className="sketch-guide-frame flex flex-col items-center gap-2.5 rounded-2xl px-3 py-5 text-center"
            >
              <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-paper text-accent-sketch">
                <Icon className="h-5 w-5" aria-hidden="true" />
              </span>
              <span className="text-xs font-bold text-ink-primary">{label}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

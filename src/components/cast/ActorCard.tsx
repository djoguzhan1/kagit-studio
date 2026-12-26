import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  ArrowRight,
  Check,
  Copy,
  ExternalLink,
  ImageOff,
  Loader2,
  Pencil,
  Share2,
  Trash2,
  X,
} from 'lucide-react';
import type { InktropeActor, VaultScope } from '../../types/studio';
import type { ActorShareResult } from '../../store/useStudioStore';
import { loadBlobForScope } from '../../platform/db';
import { StaleScopeEpochError } from '../../platform/scopeEpochGuard';
import { useT } from '../../i18n/translations';
import { AtelierButton } from '../ui/AtelierButton';
import { AtelierStamp } from '../ui/AtelierStamp';
import { PegbarStrip } from '../ui/PegbarStrip';

export interface ActorCardProps {
  actor: InktropeActor;
  scope: VaultScope;
  isActive: boolean;
  onOpenStudio: (actorId: string) => void;
  onRename: (actorId: string, nextName: string) => void;
  onDelete: (actorId: string) => void | Promise<void>;
  onShare?: (actorId: string) => Promise<ActorShareResult>;
  onOpenShare?: (shareId: string) => void;
  onNotify?: (message: string, tone?: 'info' | 'ok' | 'error') => void;
}

/**
 * Cinematic Studio Actor Card (`ActorCard.tsx`).
 * Displays the artist's genuine stored image blob on a bright `.ink-lightbox-plate`
 * with subtle electric-purple hover border glow, inline rename (`Enter`/`Escape`),
 * honest STRATA 2.5D status stamp, and two-step inline delete confirmation.
 */
export function ActorCard({
  actor,
  scope,
  isActive,
  onOpenStudio,
  onRename,
  onDelete,
  onShare,
  onOpenShare,
  onNotify,
}: ActorCardProps) {
  const t = useT();

  const mountedRef = useRef(true);
  const actorIdRef = useRef(actor.id);
  const shareUrlInputRef = useRef<HTMLInputElement | null>(null);
  actorIdRef.current = actor.id;

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewMissing, setPreviewMissing] = useState(false);

  const [editing, setEditing] = useState(false);
  const [draftName, setDraftName] = useState(actor.name);

  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const [sharing, setSharing] = useState(false);
  const [shareResult, setShareResult] = useState<ActorShareResult | null>(null);
  const [shareError, setShareError] = useState<string | null>(null);
  const [copiedShare, setCopiedShare] = useState(false);
  const [copyManualHint, setCopyManualHint] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setDraftName(actor.name);
  }, [actor.name]);

  useEffect(() => {
    let active = true;
    let objectUrl: string | null = null;

    setPreviewUrl(null);
    if (!actor.sourceBlobKey) {
      setPreviewMissing(true);
      return undefined;
    }

    setPreviewMissing(false);
    void loadBlobForScope(scope, actor.sourceBlobKey)
      .then((blob) => {
        if (!active) return;
        if (!blob || blob.size <= 0) {
          setPreviewUrl(null);
          setPreviewMissing(true);
          return;
        }
        objectUrl = URL.createObjectURL(blob);
        setPreviewUrl(objectUrl);
      })
      .catch(() => {
        if (!active) return;
        setPreviewUrl(null);
        setPreviewMissing(true);
      });

    return () => {
      active = false;
      if (objectUrl) {
        try {
          URL.revokeObjectURL(objectUrl);
        } catch {
          // ignore
        }
      }
    };
  }, [scope, actor.sourceBlobKey]);

  const sourceLabel =
    actor.sourceKind === 'sample'
      ? t('castSourceSample')
      : actor.sourceKind === 'paper-photo'
        ? t('castSourcePaper')
        : t('castSourceDigital');

  const commitRename = () => {
    const clean = draftName.trim();
    if (!clean) return;
    onRename(actor.id, clean);
    setEditing(false);
  };

  const cancelRename = () => {
    setDraftName(actor.name);
    setEditing(false);
  };

  const handleRenameKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      commitRename();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      cancelRename();
    }
  };

  const handleDeleteKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Escape' && confirmingDelete && !deleting) {
      e.preventDefault();
      setConfirmingDelete(false);
    }
  };

  const handleConfirmDelete = async () => {
    if (deleting) return;
    const requestedActorId = actor.id;
    setDeleting(true);
    try {
      await onDelete(requestedActorId);
    } finally {
      if (mountedRef.current && actorIdRef.current === requestedActorId) {
        setDeleting(false);
        setConfirmingDelete(false);
      }
    }
  };

  const handleShareClick = async () => {
    if (!onShare || sharing) return;
    const requestedActorId = actor.id;
    setShareError(null);
    setCopiedShare(false);
    setCopyManualHint(false);
    setSharing(true);
    try {
      const res = await onShare(requestedActorId);
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      setShareResult(res);
    } catch (err) {
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      if (err instanceof StaleScopeEpochError || (err instanceof Error && err.name === 'AbortError')) {
        return;
      }
      setShareError(t('castShareErr'));
    } finally {
      if (mountedRef.current && actorIdRef.current === requestedActorId) {
        setSharing(false);
      }
    }
  };

  const handleCopyShare = async () => {
    if (!shareResult?.url) return;
    const requestedActorId = actor.id;
    const requestedUrl = shareResult.url;
    if (typeof navigator === 'undefined' || !navigator.clipboard?.writeText) {
      setCopiedShare(false);
      setCopyManualHint(true);
      shareUrlInputRef.current?.select();
      onNotify?.(t('shareCopyManualHint'), 'info');
      return;
    }
    try {
      await navigator.clipboard.writeText(requestedUrl);
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      setCopyManualHint(false);
      setCopiedShare(true);
      onNotify?.(t('sheetShareCopiedBtn'), 'ok');
    } catch {
      if (!mountedRef.current || actorIdRef.current !== requestedActorId) return;
      setCopiedShare(false);
      setCopyManualHint(true);
      shareUrlInputRef.current?.select();
      onNotify?.(t('shareCopyManualHint'), 'info');
    }
  };

  const handleOpenSharedShowcase = () => {
    if (!shareResult) return;
    if (shareResult.shareId && onOpenShare) {
      onOpenShare(shareResult.shareId);
      return;
    }
    if (typeof window !== 'undefined') {
      window.location.href = shareResult.url;
    }
  };

  return (
    <article
      onKeyDown={handleDeleteKeyDown}
      data-actor-id={actor.id}
      className={`atelier-card group flex flex-col overflow-hidden rounded-3xl transition-all duration-200 hover:border-accent-sketch/65 hover:shadow-xl hover:shadow-[#6D28D9]/15 ${
        isActive ? 'border-accent-sketch/75 shadow-lg shadow-[#6D28D9]/20' : ''
      }`}
    >
      <div className="shrink-0 pt-3">
        <PegbarStrip />
      </div>

      {/* High-contrast cel lightbox plate for transparent black ink art */}
      <div className="px-4 pt-3">
        <div
          className={`relative flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-2xl border p-3 ${
            previewUrl ? 'ink-lightbox-plate' : 'border-line bg-canvas'
          }`}
        >
          {previewUrl ? (
            <img
              src={previewUrl}
              alt={actor.name}
              onError={() => {
                setPreviewUrl(null);
                setPreviewMissing(true);
              }}
              className="h-full w-full object-contain transition-transform duration-300 group-hover:scale-[1.03]"
            />
          ) : (
            <div className="sketch-guide-frame flex h-full w-full flex-col items-center justify-center gap-2 rounded-xl px-4 text-center">
              <ImageOff className="h-6 w-6 text-ink-muted" aria-hidden="true" />
              <span className="text-xs font-medium text-ink-muted">
                {previewMissing ? t('castNoPreview') : t('dropzoneValidating')}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Metadata & Inline Rename */}
      <div className="flex flex-1 flex-col gap-3 p-4">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-xs font-medium text-ink-muted">{sourceLabel}</span>
          <span className="font-mono text-xs font-medium text-ink-muted">
            {actor.width}×{actor.height}
          </span>
        </div>

        {editing ? (
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              autoFocus
              value={draftName}
              maxLength={120}
              onChange={(e) => setDraftName(e.target.value)}
              onKeyDown={handleRenameKeyDown}
              placeholder={t('castRenamePlaceholder')}
              aria-label={t('castRenameInputAria')}
              className="min-h-[44px] min-w-0 flex-1 rounded-xl border border-line bg-canvas px-3 text-sm font-semibold text-ink-primary placeholder:text-ink-muted focus:border-accent-sketch focus:outline-none"
            />
            <AtelierButton
              variant="primary"
              size="sm"
              iconOnly
              disabled={draftName.trim().length === 0}
              onClick={commitRename}
              aria-label={t('castRenameSaveAria')}
            >
              <Check className="h-4 w-4" aria-hidden="true" />
            </AtelierButton>
            <AtelierButton
              variant="secondary"
              size="sm"
              iconOnly
              onClick={cancelRename}
              aria-label={t('castRenameCancelAria')}
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </AtelierButton>
          </div>
        ) : (
          <div className="flex items-center justify-between gap-2">
            <h2 className="min-w-0 flex-1 truncate text-base font-extrabold text-ink-primary">
              {actor.name}
            </h2>
            <button
              type="button"
              onClick={() => setEditing(true)}
              aria-label={t('castRenameAria')}
              className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-xl border border-transparent text-ink-muted transition-colors hover:border-line hover:bg-subtle hover:text-ink-primary"
            >
              <Pencil className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}

        <div>
          <AtelierStamp tone="sketch" className="max-w-full whitespace-normal text-left leading-snug">
            {t('castActorReadyStamp')}
          </AtelierStamp>
        </div>

        {/* Actions */}
        <div className="mt-auto flex flex-col gap-2 pt-2">
          <AtelierButton
            variant="primary"
            size="md"
            fullWidth
            onClick={() => onOpenStudio(actor.id)}
          >
            <span>{t('castOpenStudioBtn')}</span>
            <ArrowRight className="h-4 w-4 shrink-0" aria-hidden="true" />
          </AtelierButton>

          {onShare && (
            <AtelierButton
              variant="secondary"
              size="sm"
              fullWidth
              disabled={sharing}
              onClick={() => void handleShareClick()}
            >
              {sharing ? (
                <Loader2 className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
              ) : (
                <Share2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              )}
              <span>{sharing ? t('castShareBusy') : t('castShareBtn')}</span>
            </AtelierButton>
          )}

          {shareError && (
            <p
              role="alert"
              className="rounded-xl border border-accent-vermilion/60 bg-accent-vermilion/10 px-3 py-2 text-xs font-semibold text-ink-primary"
            >
              {shareError}
            </p>
          )}

          {shareResult && (
            <div className="space-y-2 rounded-2xl border border-status-ok/50 bg-status-ok/10 p-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold text-ink-primary">
                  {t('sheetShareReadyLabel')}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setShareResult(null);
                    setCopiedShare(false);
                    setCopyManualHint(false);
                  }}
                  aria-label={t('toastDismissAria')}
                  className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl text-ink-primary hover:bg-paper/70"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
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
                className="min-h-[44px] w-full rounded-xl border border-line bg-paper px-2.5 font-mono text-xs text-ink-primary focus:border-accent-sketch focus:outline-none"
              />
              {copyManualHint && (
                <p role="status" className="text-xs leading-relaxed text-ink-muted">
                  {t('shareCopyManualHint')}
                </p>
              )}
              <div className="flex items-center gap-1.5">
                <AtelierButton
                  variant="secondary"
                  size="sm"
                  fullWidth
                  onClick={() => void handleCopyShare()}
                >
                  {copiedShare ? (
                    <Check className="h-3.5 w-3.5 shrink-0 text-status-ok" aria-hidden="true" />
                  ) : (
                    <Copy className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span>{copiedShare ? t('sheetShareCopiedBtn') : t('sheetShareCopyBtn')}</span>
                </AtelierButton>
                <AtelierButton
                  variant="sketch"
                  size="sm"
                  fullWidth
                  onClick={handleOpenSharedShowcase}
                >
                  <ExternalLink className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{t('sheetShareOpenBtn')}</span>
                </AtelierButton>
              </div>
            </div>
          )}

          {confirmingDelete ? (
            <div className="rounded-2xl border border-accent-vermilion/60 bg-accent-vermilion/10 p-2.5">
              <p className="mb-2 text-center text-xs font-semibold text-ink-primary">
                {t('castDeleteConfirmPrompt')}
              </p>
              <div className="flex items-center gap-2">
                <AtelierButton
                  variant="danger"
                  size="sm"
                  fullWidth
                  disabled={deleting}
                  onClick={() => void handleConfirmDelete()}
                >
                  <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{t('castDeleteConfirmBtn')}</span>
                </AtelierButton>
                <AtelierButton
                  variant="secondary"
                  size="sm"
                  fullWidth
                  disabled={deleting}
                  onClick={() => setConfirmingDelete(false)}
                >
                  <span>{t('castDeleteCancelBtn')}</span>
                </AtelierButton>
              </div>
            </div>
          ) : (
            <AtelierButton
              variant="ghost"
              size="sm"
              fullWidth
              onClick={() => setConfirmingDelete(true)}
            >
              <Trash2 className="h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
              <span>{t('castDeleteBtn')}</span>
            </AtelierButton>
          )}
        </div>
      </div>
    </article>
  );
}

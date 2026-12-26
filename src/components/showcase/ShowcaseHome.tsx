import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';
import {
  ArrowRight,
  Clock,
  Sparkles,
  Upload,
  Users,
  XCircle,
} from 'lucide-react';
import { useStudioStore } from '../../store/useStudioStore';
import { useT, useTFmt } from '../../i18n/translations';
import {
  isMediaIntakeAbortError,
  MediaIntakeError,
} from '../../platform/mediaIntakeGate';
import { StaleScopeEpochError } from '../../platform/scopeEpochGuard';
import { AtelierButton } from '../ui/AtelierButton';
import { AtelierStamp } from '../ui/AtelierStamp';
import { DrawingDropzone } from './DrawingDropzone';
import { HeroXRayStage } from './HeroXRayStage';

/**
 * Surface 1 — App-First Obsidian X-Ray Showcase (`/`).
 * Split hero keeps the interactive Horned Baron X-Ray scan curtain, headline,
 * dual honesty badges, and DrawingDropzone launcher inside the first viewport (`1440×900` & `1280×720`).
 * Full-stage drag-and-drop overlay accepts image drops anywhere on the screen.
 */
export function ShowcaseHome() {
  const {
    actors,
    engineCapabilities,
    engineHealth,
    intakeDrawingFile,
    notify,
    setSurface,
  } = useStudioStore();
  const t = useT();
  const tf = useTFmt();

  const stageDragDepthRef = useRef(0);
  const mountedRef = useRef(true);
  const [stageDragActive, setStageDragActive] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.location.search) return;
    try {
      const sp = new URLSearchParams(window.location.search);
      if (sp.get('action') === 'upload') {
        const el = document.getElementById('drawing-dropzone');
        el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    } catch {
      // ignore restricted environments
    }
  }, []);

  const hasDraggedFiles = (e: DragEvent<HTMLElement>): boolean =>
    Boolean(e.dataTransfer?.types && Array.from(e.dataTransfer.types).includes('Files'));

  const handleStageDragEnter = useCallback((e: DragEvent<HTMLElement>) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    stageDragDepthRef.current += 1;
    setStageDragActive(true);
  }, []);

  const handleStageDragOver = useCallback((e: DragEvent<HTMLElement>) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    if (e.dataTransfer) {
      e.dataTransfer.dropEffect = 'copy';
    }
  }, []);

  const handleStageDragLeave = useCallback((e: DragEvent<HTMLElement>) => {
    if (stageDragDepthRef.current === 0) return;
    e.preventDefault();
    stageDragDepthRef.current = Math.max(0, stageDragDepthRef.current - 1);
    if (stageDragDepthRef.current === 0) {
      setStageDragActive(false);
    }
  }, []);

  const handleStageDrop = useCallback(
    async (e: DragEvent<HTMLElement>) => {
      if (!hasDraggedFiles(e)) return;
      e.preventDefault();
      stageDragDepthRef.current = 0;
      setStageDragActive(false);
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      try {
        const actor = await intakeDrawingFile(file, 'digital-file');
        if (!mountedRef.current) return;
        notify(tf('dropzoneAddedToast', { name: actor.name }), 'ok');
        setSurface('cast');
      } catch (err) {
        if (!mountedRef.current) return;
        if (err instanceof StaleScopeEpochError || isMediaIntakeAbortError(err)) return;
        if (err instanceof MediaIntakeError) {
          notify(t(err.translationKey), 'error');
        } else {
          notify(t('dropzoneErrSaveFailed'), 'error');
        }
      }
    },
    [intakeDrawingFile, notify, setSurface, t, tf]
  );

  const engineState = engineHealth?.connectionState ?? engineCapabilities.connectionState;
  const engineStampLabel =
    engineState === 'ready'
      ? t('showcaseEngineReadyBadge')
      : engineState === 'degraded'
        ? t('showcaseEngineDegradedBadge')
        : t('shellStatusBadge');
  const engineStampTone =
    engineState === 'ready' ? 'ok' : engineState === 'degraded' ? 'warn' : 'ink';

  const castBtnLabel =
    actors.length === 1
      ? tf('showcaseGoToCastOne', { count: actors.length })
      : tf('showcaseGoToCastMany', { count: actors.length });

  return (
    <main
      onDragEnter={handleStageDragEnter}
      onDragOver={handleStageDragOver}
      onDragLeave={handleStageDragLeave}
      onDrop={(e) => void handleStageDrop(e)}
      className="relative mx-auto flex w-full max-w-[1360px] flex-1 flex-col gap-10 px-4 py-4 sm:px-6 sm:py-5 lg:gap-12 lg:py-6"
    >
      {/* Full-stage drag-and-drop overlay */}
      {stageDragActive && (
        <div
          aria-live="polite"
          className="studio-glass pointer-events-none fixed inset-4 z-40 flex flex-col items-center justify-center gap-3 rounded-3xl border-2 border-dashed border-accent-sketch bg-canvas/90 text-center shadow-2xl shadow-[#6D28D9]/30"
        >
          <span className="flex h-14 w-14 items-center justify-center rounded-2xl border border-accent-sketch/60 bg-accent-sketch/15 text-ink-primary">
            <Upload className="h-7 w-7 text-accent-sketch" aria-hidden="true" />
          </span>
          <p className="text-lg font-extrabold text-ink-primary">
            {t('heroXRayDropOverlay')}
          </p>
        </div>
      )}

      {/* Full-viewport Split Hero (mobile order: Title -> HeroXRayStage -> Dropzone; desktop: 5 / 7 split) */}
      <section className="flex flex-col gap-5 lg:grid lg:grid-cols-12 lg:items-center lg:gap-x-8 lg:gap-y-5">
        {/* Left Top: Dual micro badges + Hero headline + short lead */}
        <div className="order-1 flex flex-col items-start gap-3.5 lg:col-span-5 lg:col-start-1 lg:row-start-1 lg:self-end">
          <div className="flex flex-wrap items-center gap-2">
            <AtelierStamp tone="ok">{t('showcaseStampZeroAi')}</AtelierStamp>
            <AtelierStamp tone="sketch">{t('showcaseStampOriginal')}</AtelierStamp>
          </div>

          <div className="space-y-2.5">
            <h1 className="text-[clamp(2rem,3.6vw,3.25rem)] font-extrabold leading-[1.06] tracking-[-0.035em] text-ink-primary [text-wrap:balance]">
              {t('brandTagline')}
            </h1>
            <p className="max-w-lg text-sm leading-relaxed text-ink-muted sm:text-base">
              {t('showcaseHeroLead')}
            </p>
          </div>
        </div>

        {/* Right Full Span: Interactive Horned Baron X-Ray Stage */}
        <div className="order-2 lg:col-span-7 lg:col-start-6 lg:row-span-2 lg:row-start-1">
          <HeroXRayStage />
        </div>

        {/* Left Bottom: Compact app-first launcher + calm status line */}
        <div className="order-3 flex flex-col gap-3 lg:col-span-5 lg:col-start-1 lg:row-start-2 lg:self-start">
          <DrawingDropzone
            id="drawing-dropzone"
            variant="hero"
            onActorCreated={() => setSurface('cast')}
          />

          <div className="flex flex-wrap items-center justify-between gap-2.5 pt-0.5">
            <AtelierStamp tone={engineStampTone}>{engineStampLabel}</AtelierStamp>

            {actors.length > 0 && (
              <AtelierButton variant="secondary" size="sm" onClick={() => setSurface('cast')}>
                <Users className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
                <span>{castBtnLabel}</span>
                <ArrowRight className="h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
              </AtelierButton>
            )}
          </div>
        </div>
      </section>

      {/* Below the fold: single compact 3-column cinematic comparison strip */}
      <section
        aria-label={t('showcaseCompareTitle')}
        className="flex flex-col gap-3 pb-4 pt-1"
      >
        <h2 className="text-base font-extrabold tracking-tight text-ink-primary [text-wrap:balance]">
          {t('showcaseCompareTitle')}
        </h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <article className="atelier-card flex flex-col gap-2 rounded-2xl p-5">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-xl border border-line bg-subtle text-accent-vermilion">
                <XCircle className="h-4 w-4" aria-hidden="true" />
              </span>
              <h3 className="text-sm font-extrabold text-ink-primary">
                {t('showcaseCompareAiTitle')}
              </h3>
            </div>
            <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
              {t('showcaseCompareAiDesc')}
            </p>
          </article>

          <article className="atelier-card flex flex-col gap-2 rounded-2xl p-5">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-xl border border-line bg-subtle text-status-warn">
                <Clock className="h-4 w-4" aria-hidden="true" />
              </span>
              <h3 className="text-sm font-extrabold text-ink-primary">
                {t('showcaseCompareClassicTitle')}
              </h3>
            </div>
            <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
              {t('showcaseCompareClassicDesc')}
            </p>
          </article>

          <article className="studio-glass flex flex-col gap-2 rounded-2xl border-accent-sketch/55 p-5 shadow-lg shadow-[#6D28D9]/15">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-xl border border-accent-sketch/50 bg-accent-sketch/15 text-ink-primary">
                <Sparkles className="h-4 w-4 text-accent-sketch" aria-hidden="true" />
              </span>
              <h3 className="text-sm font-extrabold text-ink-primary">
                {t('showcaseCompareInktropeTitle')}
              </h3>
            </div>
            <p className="text-xs leading-relaxed text-ink-primary/90 sm:text-sm">
              {t('showcaseCompareInktropeDesc')}
            </p>
          </article>
        </div>
      </section>
    </main>
  );
}

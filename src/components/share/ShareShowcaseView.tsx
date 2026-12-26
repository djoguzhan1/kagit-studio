import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from 'react';
import {
  AlertCircle,
  Clapperboard,
  Home,
  ImageOff,
  LayoutGrid,
  Loader2,
  MoveHorizontal,
  RefreshCw,
  ScanLine,
} from 'lucide-react';
import {
  decodeActorShowcaseToken,
  fetchShareShowcaseResult,
  type ActorShowcaseSnapshot,
  type ShareEnvelopeKind,
} from '../../platform/shareCodec';
import {
  safeReleasePointerCapture,
  safeSetPointerCapture,
} from '../../utils/pointerCapture';
import { useStudioStore } from '../../store/useStudioStore';
import { useT } from '../../i18n/translations';
import { AtelierButton } from '../ui/AtelierButton';
import { AtelierStamp } from '../ui/AtelierStamp';
import { PegbarStrip } from '../ui/PegbarStrip';

export type ShareViewStatus = 'loading' | 'ok' | 'not-found' | 'invalid' | 'error';
export type ShareCompareView = 'sheet' | 'xray' | 'scene';

export interface ShareShowcaseViewProps {
  shareId?: string | null;
  initialSnapshot?: ActorShowcaseSnapshot | null;
  initialStatus?: ShareViewStatus;
  initialSourceKind?: ShareEnvelopeKind;
  initialCompareView?: ShareCompareView;
  onStartOwn?: () => void;
}

const COMPARE_TAB_ORDER: readonly ShareCompareView[] = ['sheet', 'xray', 'scene'];

/**
 * Surface 4 — Viral Share Showcase (`/s/:id`).
 * Loads real shared packages via `GET /api/share/:id` (with backward compatibility for
 * `'project'` / `'stage-image'` envelopes and `#inktrope=` offline links).
 * Features a touch-friendly Original Drawing ↔ Character Sheet / X-Ray / Live Stage comparison
 * slider powered by `pointerCapture.ts`, ending with a single primary CTA:
 * "Kendi çizimini canlandır →".
 */
export default function ShareShowcaseView({
  shareId = null,
  initialSnapshot = null,
  initialStatus,
  initialSourceKind = 'actor-showcase',
  initialCompareView = 'sheet',
  onStartOwn,
}: ShareShowcaseViewProps) {
  const { setSurface } = useStudioStore();
  const t = useT();

  const resolvedInitialStatus: ShareViewStatus =
    initialStatus ?? (initialSnapshot ? 'ok' : shareId ? 'loading' : 'invalid');

  const [status, setStatus] = useState<ShareViewStatus>(resolvedInitialStatus);
  const [snapshot, setSnapshot] = useState<ActorShowcaseSnapshot | null>(initialSnapshot);
  const [sourceKind, setSourceKind] = useState<ShareEnvelopeKind>(initialSourceKind);
  const [compareView, setCompareView] = useState<ShareCompareView>(initialCompareView);
  const [splitPercent, setSplitPercent] = useState(50);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [imgFailed, setImgFailed] = useState(false);

  const compareRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const tabRefs = useRef<Partial<Record<ShareCompareView, HTMLButtonElement | null>>>({});

  useEffect(() => {
    setImgFailed(false);
  }, [snapshot?.sourceImageDataUrl]);

  const goHome = useCallback(() => {
    if (onStartOwn) {
      onStartOwn();
    } else {
      setSurface('showcase');
    }
  }, [onStartOwn, setSurface]);

  useEffect(() => {
    if (initialSnapshot || initialStatus) return undefined;

    const ctrl = new AbortController();
    let active = true;

    if (!shareId) {
      if (typeof window !== 'undefined' && window.location.hash) {
        const decoded = decodeActorShowcaseToken(window.location.hash);
        if (decoded) {
          setSnapshot(decoded);
          setSourceKind('actor-showcase');
          setStatus('ok');
          return undefined;
        }
      }
      setSnapshot(null);
      setStatus('invalid');
      return undefined;
    }

    setStatus('loading');
    setSnapshot(null);

    void fetchShareShowcaseResult(shareId, { signal: ctrl.signal })
      .then((res) => {
        if (!active || ctrl.signal.aborted) return;
        if (res.status === 'ok') {
          setSnapshot(res.snapshot);
          setSourceKind(res.sourceKind);
          setStatus('ok');
        } else {
          setSnapshot(null);
          setStatus(res.status);
        }
      })
      .catch(() => {
        if (!active || ctrl.signal.aborted) return;
        setSnapshot(null);
        setStatus('error');
      });

    return () => {
      active = false;
      ctrl.abort();
    };
  }, [initialSnapshot, initialStatus, reloadNonce, shareId]);

  const updateSplitFromClientX = (clientX: number) => {
    const el = compareRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.round(Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100)));
    setSplitPercent(pct);
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    safeSetPointerCapture(e.currentTarget, e.pointerId);
    updateSplitFromClientX(e.clientX);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateSplitFromClientX(e.clientX);
  };

  const handlePointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    safeReleasePointerCapture(e.currentTarget, e.pointerId);
  };

  const handleSliderKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setSplitPercent((p) => Math.max(0, p - 5));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setSplitPercent((p) => Math.min(100, p + 5));
    } else if (e.key === 'Home') {
      e.preventDefault();
      setSplitPercent(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setSplitPercent(100);
    }
  };

  const handleCompareTabKeyDown = (
    e: KeyboardEvent<HTMLButtonElement>,
    currentId: ShareCompareView
  ) => {
    const idx = COMPARE_TAB_ORDER.indexOf(currentId);
    let nextId: ShareCompareView | null = null;
    if (e.key === 'ArrowRight') {
      nextId = COMPARE_TAB_ORDER[(idx + 1) % COMPARE_TAB_ORDER.length];
    } else if (e.key === 'ArrowLeft') {
      nextId =
        COMPARE_TAB_ORDER[(idx - 1 + COMPARE_TAB_ORDER.length) % COMPARE_TAB_ORDER.length];
    } else if (e.key === 'Home') {
      nextId = COMPARE_TAB_ORDER[0];
    } else if (e.key === 'End') {
      nextId = COMPARE_TAB_ORDER[COMPARE_TAB_ORDER.length - 1];
    }
    if (!nextId) return;
    e.preventDefault();
    setCompareView(nextId);
    tabRefs.current[nextId]?.focus();
  };

  if (status === 'loading') {
    return (
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col items-center justify-center px-5 py-12 text-center">
        <div className="atelier-card w-full space-y-4 rounded-3xl px-6 py-12 sm:px-10">
          <PegbarStrip />
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-line bg-canvas text-accent-sketch">
            <Loader2 className="h-6 w-6 animate-spin" aria-hidden="true" />
          </div>
          <h1 className="text-xl font-extrabold tracking-tight text-ink-primary">
            {t('shareLoadingTitle')}
          </h1>
          <p className="text-sm text-ink-muted">{t('shareLoadingDesc')}</p>
        </div>
      </main>
    );
  }

  if (status !== 'ok' || !snapshot) {
    const title =
      status === 'not-found'
        ? t('shareNotFoundTitle')
        : status === 'invalid'
          ? t('shareInvalidTitle')
          : t('shareErrorTitle');
    const desc =
      status === 'not-found'
        ? t('shareNotFoundDesc')
        : status === 'invalid'
          ? t('shareInvalidDesc')
          : t('shareErrorDesc');

    return (
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col items-center justify-center px-5 py-12 text-center">
        <div className="atelier-card w-full space-y-5 rounded-3xl px-6 py-10 sm:px-10">
          <PegbarStrip />
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-accent-vermilion/45 bg-accent-vermilion/10 text-ink-primary">
            <AlertCircle className="h-6 w-6" aria-hidden="true" />
          </div>
          <h1 className="text-xl font-extrabold tracking-tight text-ink-primary sm:text-2xl">
            {title}
          </h1>
          <p className="mx-auto max-w-md text-sm leading-relaxed text-ink-muted">{desc}</p>
          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
            {status === 'error' && shareId && (
              <AtelierButton
                variant="secondary"
                size="md"
                onClick={() => setReloadNonce((n) => n + 1)}
              >
                <RefreshCw className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{t('shareRetryBtn')}</span>
              </AtelierButton>
            )}
            <AtelierButton variant="primary" size="md" onClick={goHome}>
              <Home className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{t('shareBackHomeBtn')}</span>
            </AtelierButton>
          </div>
        </div>
      </main>
    );
  }

  const sourceLabel =
    snapshot.sourceKind === 'sample'
      ? t('castSourceSample')
      : snapshot.sourceKind === 'paper-photo'
        ? t('castSourcePaper')
        : t('castSourceDigital');

  const presetLabel =
    snapshot.scenePreset === 'wave'
      ? t('scenePresetWave')
      : snapshot.scenePreset === 'walk'
        ? t('scenePresetWalk')
        : snapshot.scenePreset === 'turn360'
          ? t('scenePresetTurn360')
          : t('scenePresetIdle');

  const viewTabs = [
    { id: 'sheet' as const, label: t('shareCompareSheetTab'), Icon: LayoutGrid },
    { id: 'xray' as const, label: t('shareCompareXRayTab'), Icon: ScanLine },
    { id: 'scene' as const, label: t('shareCompareSceneTab'), Icon: Clapperboard },
  ];

  const activeRightLabel =
    viewTabs.find((v) => v.id === compareView)?.label ?? t('shareCompareSheetTab');

  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-6 px-4 py-8 sm:px-6 sm:py-12">
      <section className="atelier-card space-y-6 rounded-3xl p-5 sm:p-8">
        <PegbarStrip />

        <div className="flex flex-col items-center gap-3 text-center">
          <div className="flex flex-wrap items-center justify-center gap-2">
            <AtelierStamp tone="sketch">{t('showcaseStampOriginal')}</AtelierStamp>
            <AtelierStamp tone="ok">{t('showcaseStampZeroAi')}</AtelierStamp>
          </div>

          <h1 className="text-2xl font-extrabold tracking-tight text-ink-primary sm:text-4xl">
            {snapshot.actorName}
          </h1>

          <p className="font-mono text-xs font-medium text-ink-muted">
            {sourceLabel} · {snapshot.width}×{snapshot.height}
          </p>

          {sourceKind !== 'actor-showcase' && (
            <p className="rounded-xl border border-line bg-subtle px-3.5 py-2 text-xs font-medium text-ink-muted">
              {t('shareLegacyNotice')}
            </p>
          )}
        </div>

        {/* Comparison view switcher */}
        <div
          role="tablist"
          aria-label={t('shareCompareTabsAria')}
          className="mx-auto grid w-full max-w-2xl grid-cols-1 gap-2 rounded-2xl border border-line bg-subtle p-1.5 sm:grid-cols-3"
        >
          {viewTabs.map(({ id, label, Icon }) => {
            const selected = compareView === id;
            return (
              <button
                key={id}
                ref={(el) => {
                  tabRefs.current[id] = el;
                }}
                id={`share-compare-tab-${id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`share-compare-panel-${id}`}
                tabIndex={selected ? 0 : -1}
                onClick={() => setCompareView(id)}
                onKeyDown={(e) => handleCompareTabKeyDown(e, id)}
                className={`inline-flex min-h-[44px] items-center justify-center gap-2 rounded-xl border px-3 py-2 text-xs font-bold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-subtle ${
                  selected
                    ? 'border-line bg-paper text-ink-primary shadow-sm'
                    : 'border-transparent bg-transparent text-ink-muted hover:text-ink-primary'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {/* Touch-friendly side-by-side comparison surface with draggable divider */}
        <div
          id={`share-compare-panel-${compareView}`}
          role="tabpanel"
          aria-labelledby={`share-compare-tab-${compareView}`}
          className="space-y-2.5"
        >
          <div className="mx-auto flex w-full max-w-4xl items-center justify-between gap-2 px-0.5">
            <span className="truncate rounded-md border border-line bg-paper px-2 py-1 text-xs font-bold text-ink-primary">
              {t('shareCompareOriginalLabel')}
            </span>
            <AtelierStamp
              tone={compareView === 'scene' ? 'ok' : 'sketch'}
              className="shrink-0 whitespace-nowrap"
            >
              {activeRightLabel}
            </AtelierStamp>
          </div>

          <div
            ref={compareRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className="relative mx-auto flex min-h-[380px] w-full max-w-4xl touch-none select-none overflow-hidden rounded-3xl border border-line bg-canvas sm:aspect-[16/10] sm:min-h-[420px]"
          >
            {/* Left pane: Untouched Original Drawing (outer clip has zero padding/border so 0% closes cleanly) */}
            <div
              data-share-pane="left"
              style={{ width: `${splitPercent}%` }}
              className="min-w-0 shrink-0 overflow-hidden bg-paper"
            >
              <div className="flex h-full w-full flex-col items-center justify-center p-2.5 pr-6 sm:p-5 sm:pr-8">
                {snapshot.sourceImageDataUrl && !imgFailed ? (
                  <div className="ink-lightbox-plate flex h-full max-h-[360px] w-full items-center justify-center rounded-2xl border border-line/70 p-2.5 sm:p-4">
                    <img
                      src={snapshot.sourceImageDataUrl}
                      alt={snapshot.actorName}
                      draggable={false}
                      onError={() => setImgFailed(true)}
                      className="pointer-events-none h-full max-h-[320px] w-full object-contain"
                    />
                  </div>
                ) : (
                  <div className="flex flex-col items-center gap-2 text-center">
                    <ImageOff className="h-6 w-6 text-ink-muted" aria-hidden="true" />
                    <span className="text-xs font-medium text-ink-muted">
                      {t('castNoPreview')}
                    </span>
                  </div>
                )}
              </div>
            </div>

            {/* Right pane: Honest Character Sheet / X-Ray / Live Stage slot (outer clip has zero padding/border so 100% closes cleanly) */}
            <div
              data-share-pane="right"
              style={{ width: `${100 - splitPercent}%` }}
              className="min-w-0 shrink-0 overflow-hidden"
            >
              <div className="sketch-guide-frame flex h-full w-full flex-col items-center justify-center gap-3 border-y-0 border-r-0 p-2.5 pl-6 text-center sm:p-5 sm:pl-8">
                {compareView === 'sheet' && (
                  <div className="flex w-full max-w-md flex-col gap-3">
                    <div className="space-y-1.5">
                      <p className="text-xs font-extrabold tracking-tight text-ink-primary">
                        {t('sheetAnglesHeading')}
                      </p>
                      <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 sm:gap-2">
                        {[
                          t('sheetAngleFront'),
                          t('sheetAngleThreeQuarterLeft'),
                          t('sheetAngleThreeQuarterRight'),
                          t('sheetAngleProfile90'),
                          t('sheetAngleBack180'),
                        ].map((item, idx) => (
                          <div
                            key={item}
                            className={`rounded-xl border border-line bg-paper px-2 py-1.5 text-xs font-semibold text-ink-primary sm:py-2 ${
                              idx === 4 ? 'sm:col-span-2' : ''
                            }`}
                          >
                            {item}
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1.5 border-t border-line/70 pt-2.5">
                      <p className="text-xs font-extrabold tracking-tight text-ink-primary">
                        {t('sheetExpressionsHeading')}
                      </p>
                      <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 sm:gap-2">
                        {[
                          t('sheetExprBlink'),
                          t('sheetExprTalk'),
                          t('sheetExprMouthO'),
                          t('sheetExprMouthClosed'),
                        ].map((item) => (
                          <div
                            key={item}
                            className="rounded-xl border border-line bg-paper px-2 py-1.5 text-xs font-semibold text-ink-primary sm:py-2"
                          >
                            {item}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {compareView === 'xray' && (
                  <div className="grid w-full max-w-lg grid-cols-1 gap-1.5 sm:grid-cols-2 sm:gap-2">
                    {[
                      t('xrayLayerBackHair'),
                      t('xrayLayerLeftLeg'),
                      t('xrayLayerRightLeg'),
                      t('xrayLayerTorso'),
                      t('xrayLayerLeftArm'),
                      t('xrayLayerRightArm'),
                      t('xrayLayerHead'),
                      t('xrayLayerHeldProp'),
                    ].map((layer) => (
                      <div
                        key={layer}
                        className="rounded-xl border border-accent-sketch/40 bg-paper px-2 py-1.5 text-xs font-semibold text-ink-primary"
                      >
                        {layer}
                      </div>
                    ))}
                  </div>
                )}

                {compareView === 'scene' && (
                  <div className="w-full max-w-md space-y-3 rounded-2xl border border-line bg-paper p-3.5 sm:p-4">
                    <div className="space-y-0.5">
                      <p className="text-xs font-medium text-ink-muted">
                        {t('shareScenePresetLabel')}
                      </p>
                      <p className="text-sm font-extrabold text-ink-primary sm:text-base">
                        {presetLabel}
                      </p>
                    </div>
                    {snapshot.speechText && (
                      <div className="border-t border-line pt-2.5">
                        <p className="text-xs font-medium text-ink-muted">
                          {t('shareSpeechDraftLabel')}
                        </p>
                        <p className="text-xs font-semibold text-ink-primary sm:text-sm">
                          {snapshot.speechText}
                        </p>
                      </div>
                    )}
                  </div>
                )}

                <p className="text-xs font-medium leading-snug text-ink-muted">
                  {t('studioReadySlotHint')}
                </p>
              </div>
            </div>

            {/* Draggable divider handle */}
            <div
              role="slider"
              tabIndex={0}
              aria-label={t('shareCompareSliderAria')}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={splitPercent}
              onKeyDown={handleSliderKeyDown}
              style={{ left: `${splitPercent}%` }}
              className="absolute inset-y-0 w-0.5 -translate-x-1/2 cursor-ew-resize bg-accent-sketch focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-paper"
            >
              <span className="absolute left-1/2 top-1/2 inline-flex h-11 w-11 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-accent-sketch bg-paper text-ink-primary shadow-sm">
                <MoveHorizontal className="h-4 w-4" aria-hidden="true" />
              </span>
            </div>
          </div>

          <p className="text-center text-xs font-medium text-ink-muted">
            {t('shareCompareDragHint')}
          </p>
        </div>

        {/* Single primary CTA */}
        <div className="flex justify-center pt-2">
          <AtelierButton variant="primary" size="lg" onClick={goHome}>
            <span>{t('sharePrimaryCta')}</span>
          </AtelierButton>
        </div>
      </section>
    </main>
  );
}

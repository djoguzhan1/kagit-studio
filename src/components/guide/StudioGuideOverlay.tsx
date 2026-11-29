import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, X } from 'lucide-react';
import { useStudioStore } from '../../store/useStudioStore';
import { useT } from '../../i18n/translations';
import { TOUR_STEPS_BY_MODE } from '../../engine/tourConfig';
import { soundEngine } from '../../engine/soundEngine';
import { GuideMascotSvg } from './GuideMascotSvg';
import { useModalA11y } from '../../hooks/useModalA11y';

interface TargetRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const CARD_W = 328;
const DEFAULT_CARD_H = 216;
const PAD = 8;

export default function StudioGuideOverlay() {
  const t = useT();
  const { activeTourMode, mode, stopTour, completeTour, notify } = useStudioStore();

  const [stepIdx, setStepIdx] = useState(0);
  const [celebrating, setCelebrating] = useState(false);
  const [rawTargetRect, setRawTargetRect] = useState<TargetRect | null>(null);
  const [measuredCardH, setMeasuredCardH] = useState(DEFAULT_CARD_H);
  const [viewport, setViewport] = useState(() => ({
    w: typeof window !== 'undefined' ? window.innerWidth : 1280,
    h: typeof window !== 'undefined' ? window.innerHeight : 800,
  }));

  const advanceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const holeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const cardRef = useModalA11y<HTMLDivElement>({
    open: Boolean(activeTourMode),
    onClose: stopTour,
    modal: false,
  });
  const scrolledStepRef = useRef<string | null>(null);
  const holePointerDownRef = useRef(false);

  const clearPendingStepTimers = useCallback(() => {
    if (holeTimerRef.current !== null) {
      clearTimeout(holeTimerRef.current);
      holeTimerRef.current = null;
    }
    if (advanceTimerRef.current !== null) {
      clearTimeout(advanceTimerRef.current);
      advanceTimerRef.current = null;
    }
  }, []);

  const steps = useMemo(
    () => (activeTourMode ? TOUR_STEPS_BY_MODE[activeTourMode] : []),
    [activeTourMode]
  );
  const currentStep = steps[stepIdx] ?? null;

  useEffect(() => {
    setStepIdx(0);
    setCelebrating(false);
    holePointerDownRef.current = false;
    clearPendingStepTimers();
  }, [activeTourMode, clearPendingStepTimers]);

  useEffect(() => {
    if (activeTourMode && activeTourMode !== mode) {
      clearPendingStepTimers();
      stopTour();
    }
  }, [activeTourMode, clearPendingStepTimers, mode, stopTour]);

  // Measure real rendered card height via ResizeObserver (eliminates hardcoded CARD_H = 196 overlap!)
  useLayoutEffect(() => {
    const el = cardRef.current;
    if (!el || !activeTourMode) return undefined;
    const updateH = () => {
      const h = Math.ceil(el.getBoundingClientRect().height);
      if (h > 40) setMeasuredCardH((prev) => (Math.abs(prev - h) > 1 ? h : prev));
    };
    updateH();
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(updateH);
      ro.observe(el);
      return () => ro.disconnect();
    }
    return undefined;
  }, [activeTourMode, stepIdx, cardRef]);

  // Continuously locate & measure the real target DOM node via `data-tour="..."`
  useEffect(() => {
    if (!activeTourMode || !currentStep) {
      setRawTargetRect(null);
      return undefined;
    }

    let observedTargetEl: HTMLElement | null = null;
    let targetResizeObserver: ResizeObserver | null = null;

    const measure = () => {
      const vwNow = window.innerWidth;
      const vhNow = window.innerHeight;
      setViewport({ w: vwNow, h: vhNow });

      const candidates = Array.from(
        document.querySelectorAll<HTMLElement>(currentStep.selector)
      ).filter((node) => {
        const r = node.getBoundingClientRect();
        const st = window.getComputedStyle(node);
        return st.display !== 'none' && st.visibility !== 'hidden' && r.width >= 4 && r.height >= 4;
      });
      const el =
        candidates[0] ??
        (currentStep.fallbackSelector
          ? (document.querySelector(currentStep.fallbackSelector) as HTMLElement | null)
          : null);

      if (el !== observedTargetEl) {
        if (targetResizeObserver && observedTargetEl) {
          targetResizeObserver.unobserve(observedTargetEl);
        }
        observedTargetEl = el;
        if (el && typeof ResizeObserver !== 'undefined') {
          if (!targetResizeObserver) {
            targetResizeObserver = new ResizeObserver(() => measure());
          }
          targetResizeObserver.observe(el);
        }
      }

      if (!el) {
        setRawTargetRect(null);
        return;
      }

      let r = el.getBoundingClientRect();
      if (r.width < 4 || r.height < 4) {
        setRawTargetRect(null);
        return;
      }

      const stepKey = `${activeTourMode}:${currentStep.id}`;
      if (
        scrolledStepRef.current !== stepKey &&
        (r.top < 12 || r.bottom > vhNow - 12 || r.left < 0 || r.right > vwNow)
      ) {
        scrolledStepRef.current = stepKey;
        try {
          el.scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' });
          r = el.getBoundingClientRect();
        } catch {
          // ignore
        }
      }

      const x = Math.max(4, Math.min(vwNow - 12, r.left - PAD));
      const y = Math.max(4, Math.min(vhNow - 12, r.top - PAD));
      setRawTargetRect({
        x,
        y,
        w: Math.max(24, Math.min(vwNow - x - 4, r.width + PAD * 2)),
        h: Math.max(24, Math.min(vhNow - y - 4, r.height + PAD * 2)),
      });
    };

    measure();
    const pollId = setInterval(measure, 140);
    const observer = new MutationObserver(() => measure());
    observer.observe(document.body, { childList: true, subtree: true });
    window.addEventListener('resize', measure);
    window.addEventListener('scroll', measure, true);

    return () => {
      clearInterval(pollId);
      observer.disconnect();
      if (targetResizeObserver) {
        targetResizeObserver.disconnect();
        targetResizeObserver = null;
      }
      observedTargetEl = null;
      window.removeEventListener('resize', measure);
      window.removeEventListener('scroll', measure, true);
    };
  }, [activeTourMode, currentStep]);

  const finishOrAdvance = useCallback(() => {
    if (!activeTourMode) return;
    clearPendingStepTimers();

    if (stepIdx + 1 < steps.length) {
      setCelebrating(true);
      soundEngine.click(1.22);
      advanceTimerRef.current = setTimeout(() => {
        advanceTimerRef.current = null;
        setCelebrating(false);
        setStepIdx((s) => s + 1);
      }, 420);
    } else {
      setCelebrating(true);
      soundEngine.clapperSnap();
      advanceTimerRef.current = setTimeout(() => {
        advanceTimerRef.current = null;
        setCelebrating(false);
        completeTour(activeTourMode);
        notify(t('guideCelebration'));
      }, 560);
    }
  }, [activeTourMode, clearPendingStepTimers, completeTour, notify, stepIdx, steps.length, t]);

  const handleStepBack = useCallback(() => {
    clearPendingStepTimers();
    setCelebrating(false);
    holePointerDownRef.current = false;
    setStepIdx((s) => Math.max(0, s - 1));
  }, [clearPendingStepTimers]);

  const handleStopTour = useCallback(() => {
    clearPendingStepTimers();
    holePointerDownRef.current = false;
    stopTour();
  }, [clearPendingStepTimers, stopTour]);

  // Compute strictly non-overlapping card & spotlight coordinates across ALL 5 viewports!
  const vw = viewport.w;
  const vh = viewport.h;
  const margin = vw < 480 ? 10 : 16;
  const gap = vw < 480 ? 12 : 18;
  const cardW = Math.min(CARD_W, Math.max(240, vw - margin * 2));
  const cardH = Math.min(measuredCardH, Math.max(150, vh - margin * 2));

  let targetRect: TargetRect | null = rawTargetRect ? { ...rawTargetRect } : null;
  let cardX = Math.round((vw - cardW) / 2);
  let cardY = Math.round(vh - cardH - margin);

  if (targetRect) {
    const pref = currentStep?.preferredSide ?? 'bottom';
    const tryOrder: ('top' | 'bottom' | 'left' | 'right')[] =
      vw < 640 ? ['bottom', 'top', 'left', 'right'] : [pref, 'bottom', 'top', 'left', 'right'];

    let placed = false;
    for (const side of tryOrder) {
      if (side === 'top' && targetRect.y - gap - cardH >= margin) {
        cardX = targetRect.x + targetRect.w / 2 - cardW / 2;
        cardY = targetRect.y - gap - cardH;
        placed = true;
        break;
      }
      if (side === 'bottom' && targetRect.y + targetRect.h + gap + cardH <= vh - margin) {
        cardX = targetRect.x + targetRect.w / 2 - cardW / 2;
        cardY = targetRect.y + targetRect.h + gap;
        placed = true;
        break;
      }
      if (side === 'left' && targetRect.x - gap - cardW >= margin) {
        cardX = targetRect.x - gap - cardW;
        cardY = targetRect.y + targetRect.h / 2 - cardH / 2;
        placed = true;
        break;
      }
      if (side === 'right' && targetRect.x + targetRect.w + gap + cardW <= vw - margin) {
        cardX = targetRect.x + targetRect.w + gap;
        cardY = targetRect.y + targetRect.h / 2 - cardH / 2;
        placed = true;
        break;
      }
    }

    if (!placed) {
      // Large container target (e.g. paper-stage or mobile full-height rail):
      // Dock card at bottom (or top if target sits near bottom) AND trim spotlight rect so overlap === 0.0 px²!
      const targetCenterY = targetRect.y + targetRect.h / 2;
      if (targetCenterY <= vh * 0.58) {
        cardY = vh - cardH - margin;
        cardX = (vw - cardW) / 2;
        const maxBottom = cardY - gap;
        if (targetRect.y + targetRect.h > maxBottom) {
          targetRect.h = Math.max(40, maxBottom - targetRect.y);
        }
      } else {
        cardY = Math.max(margin, 62);
        cardX = (vw - cardW) / 2;
        const minTop = cardY + cardH + gap;
        if (targetRect.y < minTop) {
          const bottomEdge = targetRect.y + targetRect.h;
          targetRect.y = minTop;
          targetRect.h = Math.max(40, bottomEdge - minTop);
        }
      }
    }
  }

  cardX = Math.max(margin, Math.min(vw - cardW - margin, Math.round(cardX)));
  cardY = Math.max(margin, Math.min(vh - cardH - margin, Math.round(cardY)));

  // "Learn by Doing" — advance ONLY on pointerup (after stroke/click completes, never cutting off a drawing mid-stroke!)
  useEffect(() => {
    if (!activeTourMode || !targetRect || celebrating) return undefined;
    const rectSnapshot = targetRect;

    const onCaptureDown = (e: PointerEvent) => {
      if (cardRef.current && cardRef.current.contains(e.target as Node)) {
        holePointerDownRef.current = false;
        return;
      }
      holePointerDownRef.current =
        e.clientX >= rectSnapshot.x &&
        e.clientX <= rectSnapshot.x + rectSnapshot.w &&
        e.clientY >= rectSnapshot.y &&
        e.clientY <= rectSnapshot.y + rectSnapshot.h;
    };

    const onCaptureUp = (e: PointerEvent) => {
      if (!holePointerDownRef.current) return;
      holePointerDownRef.current = false;
      if (cardRef.current && cardRef.current.contains(e.target as Node)) return;
      if (holeTimerRef.current !== null) {
        clearTimeout(holeTimerRef.current);
      }
      holeTimerRef.current = setTimeout(() => {
        holeTimerRef.current = null;
        finishOrAdvance();
      }, 220);
    };

    window.addEventListener('pointerdown', onCaptureDown, true);
    window.addEventListener('pointerup', onCaptureUp, true);
    return () => {
      holePointerDownRef.current = false;
      if (holeTimerRef.current !== null) {
        clearTimeout(holeTimerRef.current);
        holeTimerRef.current = null;
      }
      window.removeEventListener('pointerdown', onCaptureDown, true);
      window.removeEventListener('pointerup', onCaptureUp, true);
    };
  }, [activeTourMode, stepIdx, targetRect, celebrating, finishOrAdvance, cardRef]);

  // Capture-phase ArrowLeft / ArrowRight isolation so background DrawingStage / PuppetStudio never flip frames!
  useEffect(() => {
    if (!activeTourMode) return undefined;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
        finishOrAdvance();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
        if (stepIdx > 0) handleStepBack();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [activeTourMode, finishOrAdvance, handleStepBack, stepIdx]);

  useEffect(() => {
    return () => {
      clearPendingStepTimers();
    };
  }, [clearPendingStepTimers]);

  if (!activeTourMode || !currentStep) return null;

  let lookX = 0;
  let lookY = 0;
  let arrowPath = '';
  let arrowTip: { x: number; y: number; angle: number } | null = null;

  if (targetRect) {
    const tx = targetRect.x + targetRect.w / 2;
    const ty = targetRect.y + targetRect.h / 2;
    const cx = cardX + cardW / 2;
    const cy = cardY + cardH / 2;
    const dx = tx - cx;
    const dy = ty - cy;
    const dist = Math.hypot(dx, dy) || 1;
    lookX = dx / dist;
    lookY = dy / dist;

    const startX =
      Math.abs(dx) > Math.abs(dy)
        ? dx > 0
          ? cardX + cardW
          : cardX
        : Math.max(cardX + 24, Math.min(cardX + cardW - 24, tx));
    const startY =
      Math.abs(dx) > Math.abs(dy)
        ? Math.max(cardY + 24, Math.min(cardY + cardH - 24, ty))
        : dy > 0
          ? cardY + cardH
          : cardY;

    const endX =
      Math.abs(dx) > Math.abs(dy)
        ? dx > 0
          ? targetRect.x - 4
          : targetRect.x + targetRect.w + 4
        : tx;
    const endY =
      Math.abs(dx) > Math.abs(dy)
        ? ty
        : dy > 0
          ? targetRect.y - 4
          : targetRect.y + targetRect.h + 4;

    if (Math.hypot(endX - startX, endY - startY) > 18) {
      const midX = (startX + endX) / 2 - (endY - startY) * 0.14;
      const midY = (startY + endY) / 2 + (endX - startX) * 0.14;
      arrowPath = `M ${startX.toFixed(1)} ${startY.toFixed(1)} Q ${midX.toFixed(1)} ${midY.toFixed(1)} ${endX.toFixed(1)} ${endY.toFixed(1)}`;
      arrowTip = {
        x: endX,
        y: endY,
        angle: (Math.atan2(endY - midY, endX - midX) * 180) / Math.PI,
      };
    }
  }

  return (
    <div
      className="fixed inset-0 z-[90] pointer-events-none select-none"
      role="dialog"
      aria-modal="false"
      aria-label={t('guideMenuTitle')}
    >
      {/* 4-Panel True Clickable-Hole Spotlight Backdrop */}
      {targetRect ? (
        <>
          <div
            className="fixed left-0 top-0 right-0 bg-black/55 backdrop-blur-[1px] pointer-events-auto transition-all duration-200"
            style={{ height: Math.max(0, targetRect.y) }}
            onClick={handleStopTour}
          />
          <div
            className="fixed left-0 right-0 bottom-0 bg-black/55 backdrop-blur-[1px] pointer-events-auto transition-all duration-200"
            style={{ top: Math.min(vh, targetRect.y + targetRect.h) }}
            onClick={handleStopTour}
          />
          <div
            className="fixed left-0 bg-black/55 backdrop-blur-[1px] pointer-events-auto transition-all duration-200"
            style={{
              top: targetRect.y,
              height: targetRect.h,
              width: Math.max(0, targetRect.x),
            }}
            onClick={handleStopTour}
          />
          <div
            className="fixed right-0 bg-black/55 backdrop-blur-[1px] pointer-events-auto transition-all duration-200"
            style={{
              top: targetRect.y,
              height: targetRect.h,
              left: Math.min(vw, targetRect.x + targetRect.w),
            }}
            onClick={handleStopTour}
          />
        </>
      ) : (
        <div
          className="fixed inset-0 bg-black/55 backdrop-blur-[1px] pointer-events-auto"
          onClick={handleStopTour}
        />
      )}

      {/* Hand-Drawn Ink Ring & Curved Arrow SVG Layer */}
      <svg className="fixed inset-0 w-full h-full pointer-events-none overflow-visible">
        {targetRect && (
          <g key={`${activeTourMode}-${stepIdx}`}>
            <rect
              x={targetRect.x}
              y={targetRect.y}
              width={targetRect.w}
              height={targetRect.h}
              rx={16}
              fill="none"
              stroke={celebrating ? '#16A34A' : '#D99B26'}
              strokeWidth={3.2}
              strokeLinecap="round"
              className="tour-ink-ring"
            />
            <rect
              x={targetRect.x - 3}
              y={targetRect.y - 3}
              width={targetRect.w + 6}
              height={targetRect.h + 6}
              rx={18}
              fill="none"
              stroke={celebrating ? '#16A34A' : '#E54D2E'}
              strokeWidth={1.6}
              strokeDasharray="9 7"
              opacity={0.85}
            />
          </g>
        )}

        {arrowPath && arrowTip && (
          <g key={`arr-${activeTourMode}-${stepIdx}`}>
            <path
              d={arrowPath}
              fill="none"
              stroke="#D99B26"
              strokeWidth={2.8}
              strokeLinecap="round"
              strokeDasharray="6 4"
            />
            <polygon
              points="0,-5 10,0 0,5"
              fill="#D99B26"
              transform={`translate(${arrowTip.x.toFixed(1)}, ${arrowTip.y.toFixed(1)}) rotate(${arrowTip.angle.toFixed(1)})`}
            />
          </g>
        )}
      </svg>

      {/* Living Mascot Guide Card */}
      <div
        ref={cardRef}
        data-tour-card="true"
        style={{ left: cardX, top: cardY, width: cardW }}
        className="fixed pointer-events-auto rounded-3xl bg-desk-surface/98 backdrop-blur-md border-2 border-ink-brass shadow-2xl p-3.5 sm:p-4 transition-all duration-200"
      >
        <div className="flex items-start gap-2.5 sm:gap-3">
          <GuideMascotSvg
            celebrating={celebrating}
            lookX={lookX}
            lookY={lookY}
            className="w-12 h-12 sm:w-14 sm:h-14 -mt-1 shrink-0"
          />
          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-ink-brass">
                {t('guideStepOf')} {stepIdx + 1} / {steps.length}
              </span>
              <button
                type="button"
                onClick={handleStopTour}
                className="min-w-[36px] min-h-[36px] -my-1 -mr-1 p-1.5 rounded-xl text-desk-muted hover:text-desk-text hover:bg-desk-panel inline-flex items-center justify-center"
                title={t('guideSkip')}
                aria-label={t('guideSkip')}
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <h3 className="text-sm font-extrabold text-desk-text leading-snug">
              {t(currentStep.titleKey)}
            </h3>
            <p className="text-xs text-desk-muted leading-relaxed">{t(currentStep.bodyKey)}</p>
            <p className="font-mono text-[11px] text-ink-brass/90 pt-0.5 hidden sm:block">
              {t('guideActionTip')}
            </p>
          </div>
        </div>

        {/* Step Dots + Navigation */}
        <div className="mt-2.5 pt-2 border-t border-desk-border flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {steps.map((s, i) => (
              <span
                key={s.id}
                className={`h-1.5 rounded-full transition-all ${
                  i === stepIdx
                    ? 'w-5 bg-ink-vermilion'
                    : i < stepIdx
                      ? 'w-2 bg-ink-emerald'
                      : 'w-2 bg-desk-border'
                }`}
              />
            ))}
          </div>

          <div className="flex items-center gap-1.5">
            {stepIdx > 0 && (
              <button
                type="button"
                onClick={() => {
                  soundEngine.click(0.95);
                  handleStepBack();
                }}
                className="min-h-[38px] px-3 py-1.5 rounded-xl console-well border border-desk-border text-[11px] font-bold text-desk-muted hover:text-desk-text inline-flex items-center gap-1"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                {t('guidePrev')}
              </button>
            )}
            <button
              type="button"
              onClick={finishOrAdvance}
              className="min-h-[38px] px-3.5 py-1.5 rounded-xl bg-ink-vermilion hover:brightness-110 text-white text-xs font-extrabold inline-flex items-center gap-1.5 shadow"
            >
              {stepIdx + 1 >= steps.length ? (
                <>
                  <Check className="w-3.5 h-3.5" />
                  {t('guideFinish')}
                </>
              ) : (
                <>
                  {t('guideNext')}
                  <ArrowRight className="w-3.5 h-3.5" />
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  Film,
  Layers,
  Link2,
  MoveHorizontal,
  Pause,
  Play,
  ScanLine,
  Square,
} from 'lucide-react';
import { getSampleHeroAssetUrl } from '../../platform/sampleHeroAsset';
import { useT } from '../../i18n/translations';
import { useStudioStore } from '../../store/useStudioStore';
import {
  safeReleasePointerCapture,
  safeSetPointerCapture,
} from '../../utils/pointerCapture';
import { PegbarStrip } from '../ui/PegbarStrip';

export type HeroXRayMode = 'drawing' | 'sheet' | 'xray' | 'stage';

export interface HeroXRayStageProps {
  initialMode?: HeroXRayMode;
  initialSplitPercent?: number;
}

interface VolumeCageSpec {
  id: string;
  points: string;
  guides: ReadonlyArray<readonly [number, number, number, number]>;
}

const VOLUME_CAGES: readonly VolumeCageSpec[] = [
  {
    id: 'cage-horn-l',
    points: '236,38 266,6 284,12 282,62 248,62',
    guides: [
      [241, 40, 281, 38],
      [255, 21, 282, 23],
    ],
  },
  {
    id: 'cage-horn-r',
    points: '320,58 338,8 358,10 375,40 352,62',
    guides: [
      [326, 36, 371, 39],
      [335, 22, 362, 23],
    ],
  },
  {
    id: 'cage-head',
    points: '210,72 262,16 355,18 398,74 378,142 358,205 256,204 226,142',
    guides: [
      [226, 142, 378, 142],
      [218, 110, 388, 110],
    ],
  },
  {
    id: 'cage-torso',
    points: '97,148 494,136 418,320 390,422 210,422 182,320',
    guides: [
      [142, 256, 452, 256],
      [188, 340, 410, 340],
      [296, 142, 299, 422],
    ],
  },
  {
    id: 'cage-pelvis',
    points: '210,422 390,422 396,486 218,486',
    guides: [[306.5, 422, 306.5, 486]],
  },
  {
    id: 'cage-arm-l',
    points: '98,154 176,178 148,284 196,356 126,374 72,284',
    guides: [[76, 284, 148, 284]],
  },
  {
    id: 'cage-arm-r',
    points: '418,162 490,144 490,266 492,368 420,368 424,264',
    guides: [[424, 264, 488, 262]],
  },
  {
    id: 'cage-cane',
    points: '460,395 486,395 510,646 484,646',
    guides: [[472, 405, 496, 642]],
  },
];

// 17 clean flexible surface triangles (10 torso + 4 legs + 3 head/hat)
const TORSO_TRIANGLES: readonly string[] = [
  '100,154 295,178 182,320',
  '485,142 295,178 418,320',
  '182,320 295,178 296,256',
  '418,320 295,178 296,256',
  '182,320 296,256 298,336',
  '418,320 296,256 298,336',
  '182,320 298,336 210,422',
  '418,320 298,336 390,422',
  '210,422 298,336 299,412',
  '390,422 298,336 299,412',
];

const LEG_TRIANGLES: readonly string[] = [
  '222,486 301,486 263,555',
  '228,555 298,555 261,608',
  '314,486 392,486 368,555',
  '329,555 407,555 385,608',
];

const HEAD_TRIANGLES: readonly string[] = [
  '210,72 309,46 285.5,110',
  '398,74 309,46 322,110',
  '256,204 309,161 358,205',
];

const MOTION_SEGMENTS: ReadonlyArray<readonly [number, number, number, number]> = [
  // 4-part spine
  [302, 468, 299, 412],
  [299, 412, 296, 336],
  [296, 336, 295, 256],
  [295, 256, 296, 206],
  // Head & hat crown
  [296, 206, 305, 134],
  [305, 134, 309, 46],
  // Clavicles
  [295, 206, 228, 176],
  [228, 176, 150, 178],
  [295, 206, 364, 174],
  [364, 174, 442, 170],
  // Left arm (hand on hip)
  [150, 178, 112, 282],
  [112, 282, 156, 355],
  [156, 355, 163, 391],
  [163, 391, 142, 416],
  // Right arm (hand on cane)
  [442, 170, 454, 260],
  [454, 260, 462, 348],
  [462, 348, 466, 379],
  [466, 379, 502, 368],
  [466, 379, 516, 382],
  // Cane axis
  [472, 405, 482, 450],
  [482, 450, 490, 550],
  [490, 550, 496, 642],
  // Left leg & foot
  [302, 468, 260, 476],
  [260, 476, 263, 555],
  [263, 555, 261, 608],
  [261, 608, 278, 636],
  [278, 636, 174, 642],
  // Right leg & foot
  [302, 468, 348, 476],
  [348, 476, 368, 555],
  [368, 555, 385, 608],
  [385, 608, 362, 636],
  [362, 636, 472, 642],
];

const LEFT_HAND_FINGERS: ReadonlyArray<readonly [number, number, number, number]> = [
  [142, 416, 109, 384],
  [142, 416, 119, 386],
  [142, 416, 125, 390],
];

const HORN_CHAINS: ReadonlyArray<readonly [number, number, number, number]> = [
  [272, 62, 258, 38],
  [258, 38, 272, 10],
  [340, 62, 356, 38],
  [356, 38, 348, 10],
];

const JOINT_PINS: ReadonlyArray<readonly [number, number, number]> = [
  [302, 468, 4.4], // pelvis
  [299, 412, 3.8], // waist
  [296, 336, 4.0], // chest
  [295, 256, 4.2], // sternum
  [296, 206, 4.0], // neck
  [305, 134, 3.5], // head_root
  [309, 46, 3.8],  // hat_crown
  [228, 176, 3.2], // clavicle_l
  [364, 174, 3.2], // clavicle_r
  [150, 178, 4.2], // shoulder_l
  [442, 170, 4.2], // shoulder_r
  [112, 282, 4.0], // elbow_l
  [156, 355, 3.8], // wrist_l
  [163, 391, 3.2], // hand_l
  [142, 416, 3.4], // palm_l
  [454, 260, 4.0], // elbow_r
  [462, 348, 3.8], // wrist_r
  [466, 379, 3.6], // hand_r
  [472, 405, 3.8], // cane_knob
  [496, 642, 4.0], // cane_tip
  [260, 476, 3.8], // hip_l
  [263, 555, 3.9], // knee_l
  [261, 608, 3.6], // ankle_l
  [278, 636, 3.0], // heel_l
  [174, 642, 3.5], // toe_l
  [348, 476, 3.8], // hip_r
  [368, 555, 3.9], // knee_r
  [385, 608, 3.6], // ankle_r
  [362, 636, 3.0], // heel_r
  [472, 642, 3.5], // toe_r
];

const HORN_PINS: ReadonlyArray<readonly [number, number]> = [
  [272, 62],
  [258, 38],
  [272, 10],
  [340, 62],
  [356, 38],
  [348, 10],
];

const MODE_ORDER: readonly HeroXRayMode[] = ['drawing', 'sheet', 'xray', 'stage'];

const EYE_LEFT = { x: 285.5, y: 110 };
const EYE_RIGHT = { x: 322, y: 110 };
const EYE_CENTER = { x: 304, y: 110 };

function parseCageVertices(points: string): Array<[number, number]> {
  return points
    .trim()
    .split(/\s+/)
    .map((pair) => {
      const [x, y] = pair.split(',').map(Number);
      return [x, y] as [number, number];
    })
    .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * Interactive Showcase-ONLY X-Ray Stage (`HeroXRayStage.tsx`).
 * Displays exclusively the bundled sample hero (`getSampleHeroAssetUrl()` — Horned Baron)
 * stamped permanently with `Örnek Vitrin · STRATA 2.5D Önizleme`.
 * NEVER imported into `ActorStudioView.tsx` or `LiveActorXRayTab.tsx`.
 */
export function HeroXRayStage({
  initialMode = 'xray',
  initialSplitPercent = 46,
}: HeroXRayStageProps) {
  const t = useT();
  const locale = useStudioStore((s) => s.locale);
  const heroUrl = getSampleHeroAssetUrl();
  const sampleActorName = locale === 'en' ? 'Horned Baron' : 'Şapkalı Baron';

  const [mode, setMode] = useState<HeroXRayMode>(initialMode);
  const [splitPercent, setSplitPercent] = useState<number>(clamp(initialSplitPercent, 0, 100));
  const [stagePlaying, setStagePlaying] = useState<boolean>(false);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const stageSvgRef = useRef<SVGSVGElement | null>(null);
  const draggingSplitRef = useRef<boolean>(false);
  const tabRefs = useRef<Record<HeroXRayMode, HTMLButtonElement | null>>({
    drawing: null,
    sheet: null,
    xray: null,
    stage: null,
  });

  // Eye-tracking direct DOM refs (zero React re-renders during cursor movement)
  const pupilLeftRef = useRef<SVGCircleElement | null>(null);
  const pupilRightRef = useRef<SVGCircleElement | null>(null);
  const stagePupilLeftRef = useRef<SVGCircleElement | null>(null);
  const stagePupilRightRef = useRef<SVGCircleElement | null>(null);
  const stagePupilLeftRingRef = useRef<SVGCircleElement | null>(null);
  const stagePupilRightRingRef = useRef<SVGCircleElement | null>(null);
  const reticleGroupRef = useRef<SVGGElement | null>(null);
  const gazeLineRef = useRef<SVGLineElement | null>(null);
  const eyeRafRef = useRef<number | null>(null);
  const eyeTargetRef = useRef<{ dx: number; dy: number }>({ dx: 0, dy: 0 });
  const stageCardRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return undefined;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const sync = () => setReducedMotion(mq.matches);
    sync();
    if (typeof mq.addEventListener === 'function') {
      mq.addEventListener('change', sync);
      return () => mq.removeEventListener('change', sync);
    }
    return undefined;
  }, []);

  // Reset eye reticle cleanly when leaving X-Ray/Stage or when reduced motion is active
  const applyEyeOffset = useCallback((dx: number, dy: number) => {
    const px = clamp(dx * 5, -5, 5);
    const py = clamp(dy * 3.5, -3.5, 3.5);
    const rx = clamp(dx * 38, -38, 38);
    const ry = clamp(dy * 38, -38, 38);

    const lx = (EYE_LEFT.x + px).toFixed(2);
    const ly = (EYE_LEFT.y + py).toFixed(2);
    const rxEye = (EYE_RIGHT.x + px).toFixed(2);
    const ryEye = (EYE_RIGHT.y + py).toFixed(2);

    if (pupilLeftRef.current) {
      pupilLeftRef.current.setAttribute('cx', lx);
      pupilLeftRef.current.setAttribute('cy', ly);
    }
    if (pupilRightRef.current) {
      pupilRightRef.current.setAttribute('cx', rxEye);
      pupilRightRef.current.setAttribute('cy', ryEye);
    }
    if (stagePupilLeftRef.current) {
      stagePupilLeftRef.current.setAttribute('cx', lx);
      stagePupilLeftRef.current.setAttribute('cy', ly);
    }
    if (stagePupilRightRef.current) {
      stagePupilRightRef.current.setAttribute('cx', rxEye);
      stagePupilRightRef.current.setAttribute('cy', ryEye);
    }
    if (stagePupilLeftRingRef.current) {
      stagePupilLeftRingRef.current.setAttribute('cx', lx);
      stagePupilLeftRingRef.current.setAttribute('cy', ly);
    }
    if (stagePupilRightRingRef.current) {
      stagePupilRightRingRef.current.setAttribute('cx', rxEye);
      stagePupilRightRingRef.current.setAttribute('cy', ryEye);
    }
    if (reticleGroupRef.current) {
      reticleGroupRef.current.setAttribute(
        'transform',
        `translate(${(EYE_CENTER.x + rx).toFixed(2)} ${(EYE_CENTER.y + ry).toFixed(2)})`
      );
    }
    if (gazeLineRef.current) {
      gazeLineRef.current.setAttribute('x2', (EYE_CENTER.x + rx).toFixed(2));
      gazeLineRef.current.setAttribute('y2', (EYE_CENTER.y + ry).toFixed(2));
    }
  }, []);

  useEffect(() => {
    applyEyeOffset(0, 0);
    return () => {
      if (eyeRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(eyeRafRef.current);
        eyeRafRef.current = null;
      }
    };
  }, [applyEyeOffset, mode, reducedMotion]);

  // Subtle idle/wave preview animation for `04 %0 AI` mode (disabled when reduced motion is on)
  useEffect(() => {
    if (mode !== 'stage' || !stagePlaying || reducedMotion) {
      if (stageCardRef.current) {
        stageCardRef.current.style.transform = 'translate3d(0, 0, 0) rotate(0deg)';
      }
      return undefined;
    }
    let rafId = 0;
    const start = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const tick = (now: number) => {
      const elapsed = (now - start) / 1000;
      const sway = Math.sin(elapsed * 2.8) * 3.2;
      const bob = Math.sin(elapsed * 5.6) * 4.5;
      if (stageCardRef.current) {
        stageCardRef.current.style.transform = `translate3d(0, ${bob.toFixed(2)}px, 0) rotate(${sway.toFixed(2)}deg)`;
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
      if (stageCardRef.current) {
        stageCardRef.current.style.transform = 'translate3d(0, 0, 0) rotate(0deg)';
      }
    };
  }, [mode, reducedMotion, stagePlaying]);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPercent(clamp(pct, 0, 100));
  }, []);

  const handleStagePointerMove = useCallback(
    (e: ReactPointerEvent<HTMLDivElement>) => {
      if (draggingSplitRef.current) {
        updateSplitFromClientX(e.clientX);
      }
      if (reducedMotion) return;
      const activeSvg =
        mode === 'xray' ? svgRef.current : mode === 'stage' ? stageSvgRef.current : null;
      if (!activeSvg) return;
      const rect = activeSvg.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const relX = ((e.clientX - rect.left) / rect.width) * 566;
      const relY = ((e.clientY - rect.top) / rect.height) * 680;
      const dx = (relX - EYE_CENTER.x) / 190;
      const dy = (relY - EYE_CENTER.y) / 190;
      const mag = Math.hypot(dx, dy);
      const normScale = mag > 1 ? 1 / mag : 1;
      eyeTargetRef.current = { dx: dx * normScale, dy: dy * normScale };
      if (eyeRafRef.current === null && typeof requestAnimationFrame === 'function') {
        eyeRafRef.current = requestAnimationFrame(() => {
          eyeRafRef.current = null;
          applyEyeOffset(eyeTargetRef.current.dx, eyeTargetRef.current.dy);
        });
      }
    },
    [applyEyeOffset, mode, reducedMotion, updateSplitFromClientX]
  );

  const handleStagePointerLeave = useCallback(() => {
    if (draggingSplitRef.current || reducedMotion) return;
    eyeTargetRef.current = { dx: 0, dy: 0 };
    if (eyeRafRef.current === null && typeof requestAnimationFrame === 'function') {
      eyeRafRef.current = requestAnimationFrame(() => {
        eyeRafRef.current = null;
        applyEyeOffset(0, 0);
      });
    }
  }, [applyEyeOffset, reducedMotion]);

  const handleSliderPointerDown = useCallback(
    (e: ReactPointerEvent<HTMLButtonElement>) => {
      e.preventDefault();
      e.stopPropagation();
      draggingSplitRef.current = true;
      safeSetPointerCapture(e.currentTarget, e.pointerId);
      updateSplitFromClientX(e.clientX);
    },
    [updateSplitFromClientX]
  );

  const handleSliderPointerMove = useCallback(
    (e: ReactPointerEvent<HTMLButtonElement>) => {
      if (!draggingSplitRef.current) return;
      updateSplitFromClientX(e.clientX);
    },
    [updateSplitFromClientX]
  );

  const handleSliderPointerUp = useCallback((e: ReactPointerEvent<HTMLButtonElement>) => {
    draggingSplitRef.current = false;
    safeReleasePointerCapture(e.currentTarget, e.pointerId);
  }, []);

  const handleSliderKeyDown = useCallback((e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setSplitPercent((prev) => clamp(prev - 5, 0, 100));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setSplitPercent((prev) => clamp(prev + 5, 0, 100));
    } else if (e.key === 'Home') {
      e.preventDefault();
      setSplitPercent(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setSplitPercent(100);
    }
  }, []);

  const handleTabKeyDown = useCallback(
    (e: KeyboardEvent<HTMLButtonElement>, current: HeroXRayMode) => {
      const idx = MODE_ORDER.indexOf(current);
      let nextIdx = -1;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % MODE_ORDER.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + MODE_ORDER.length) % MODE_ORDER.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = MODE_ORDER.length - 1;
      if (nextIdx === -1) return;
      e.preventDefault();
      const nextMode = MODE_ORDER[nextIdx];
      setMode(nextMode);
      tabRefs.current[nextMode]?.focus();
    },
    []
  );

  const modeMeta: ReadonlyArray<{ id: HeroXRayMode; label: string }> = [
    { id: 'drawing', label: t('heroXRayModeDrawing') },
    { id: 'sheet', label: t('heroXRayModeSheet') },
    { id: 'xray', label: t('heroXRayModeXRay') },
    { id: 'stage', label: t('heroXRayModeStage') },
  ];

  const roundedSplit = Math.round(splitPercent);

  const angleSlots = [
    t('sheetAngleThreeQuarterLeft'),
    t('sheetAngleThreeQuarterRight'),
    t('sheetAngleProfile90'),
    t('sheetAngleBack180'),
  ];
  const exprSlots = [
    t('sheetExprBlink'),
    t('sheetExprTalk'),
    t('sheetExprMouthO'),
    t('sheetExprMouthClosed'),
  ];

  return (
    <div
      data-hero-xray-stage="true"
      className="crop-marks studio-glass flex w-full flex-col overflow-hidden rounded-3xl shadow-2xl shadow-black/40"
    >
      {/* Monitor top status bar (VP-D5a: dots & dimensions hidden on <sm so stamp fits single-line at 390px) */}
      <div className="flex h-11 shrink-0 items-center justify-center gap-2 border-b border-[var(--glass-border)] bg-paper/90 px-3 sm:justify-between sm:px-4">
        <span className="hidden items-center gap-1.5 sm:inline-flex" aria-hidden="true">
          <span className="h-2.5 w-2.5 rounded-full bg-accent-vermilion/80" />
          <span className="h-2.5 w-2.5 rounded-full bg-status-warn/80" />
          <span className="h-2.5 w-2.5 rounded-full bg-status-ok/80" />
        </span>

        <span
          data-hero-honesty-stamp="true"
          className="inline-flex max-w-full items-center gap-1.5 whitespace-nowrap rounded-md border border-accent-sketch/55 bg-accent-sketch/15 px-2.5 py-1 font-mono text-xs font-medium leading-none tracking-tight text-ink-primary"
        >
          <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent-sketch" aria-hidden="true" />
          {t('heroXRaySampleStamp')}
        </span>

        <span className="hidden font-mono text-xs font-medium text-ink-muted sm:inline-flex">
          566 × 680
        </span>
      </div>

      {/* Main stage viewport */}
      <div
        id="hero-xray-panel"
        role="tabpanel"
        aria-labelledby={`hero-xray-tab-${mode}`}
        className="relative h-[390px] w-full overflow-hidden sm:h-[clamp(380px,58dvh,540px)]"
      >
        {mode === 'xray' && (
          <div
            ref={stageRef}
            onPointerMove={handleStagePointerMove}
            onPointerLeave={handleStagePointerLeave}
            onPointerUp={() => {
              draggingSplitRef.current = false;
            }}
            className="relative h-full w-full select-none overflow-hidden"
          >
            {/* LEFT PANE — Full-width warm cel table grid + original ink drawing (zero filter) */}
            <div
              data-hero-pane="left"
              style={{
                clipPath: `inset(0 ${100 - splitPercent}% 0 0)`,
                backgroundColor: '#ECEEF5',
                backgroundImage:
                  'linear-gradient(rgb(203 208 225 / 0.65) 1px, transparent 1px), linear-gradient(90deg, rgb(203 208 225 / 0.65) 1px, transparent 1px)',
                backgroundSize: '24px 24px',
              }}
              className="pointer-events-none absolute inset-0 m-0 flex items-center justify-center border-0 p-0"
            >
              <PegbarStrip align="start" className="absolute left-3 top-2.5 !text-[#0B0D14]" />
              <div className="relative flex h-full max-h-full aspect-[566/680] items-center justify-center pt-7 pb-3">
                <img
                  src={heroUrl}
                  alt={sampleActorName}
                  draggable={false}
                  className="h-full w-full object-contain"
                />
              </div>
              {splitPercent >= 26 && (
                <span className="absolute bottom-3 left-3 hidden items-center gap-1.5 whitespace-nowrap rounded-md border border-[#CBD0E1] bg-white/95 px-2.5 py-1 font-mono text-xs font-medium text-[#0B0D14] sm:inline-flex">
                  <span className="h-1.5 w-1.5 rounded-full bg-[#6D28D9]" aria-hidden="true" />
                  {t('showcaseStampOriginal')}
                </span>
              )}
            </div>

            {/* RIGHT PANE — Full-width obsidian X-Ray film + inline feColorMatrix + cages + motion chain + eye tracking */}
            <div
              data-hero-pane="right"
              style={{ clipPath: `inset(0 0 0 ${splitPercent}%)` }}
              className="xray-stage-surface pointer-events-none absolute inset-0 m-0 flex items-center justify-center border-0 p-0"
            >
              <div className="relative flex h-full max-h-full aspect-[566/680] items-center justify-center pt-7 pb-3">
                <svg
                  ref={svgRef}
                  viewBox="0 0 566 680"
                  preserveAspectRatio="xMidYMid meet"
                  role="img"
                  aria-label={t('heroXRaySampleStamp')}
                  className="h-full w-full overflow-visible"
                >
                  <defs>
                    <filter
                      id="baron-xray-filter"
                      x="-8%"
                      y="-8%"
                      width="116%"
                      height="116%"
                      colorInterpolationFilters="sRGB"
                    >
                      <feColorMatrix
                        in="SourceGraphic"
                        type="matrix"
                        result="film"
                        values="
                          0.210  0.706  0.071  -0.108  0
                          0.236  0.793  0.080  -0.144  0
                          0.234  0.787  0.079  -0.057  0
                          0      0      0       0.920  0"
                      />
                      <feMorphology in="SourceAlpha" operator="dilate" radius="1.4" result="dilated" />
                      <feFlood floodColor="#C084FC" floodOpacity="0.72" result="rimColor" />
                      <feComposite in="rimColor" in2="dilated" operator="in" result="rimBand" />
                      <feGaussianBlur in="SourceAlpha" stdDeviation="7" result="haloBlur" />
                      <feFlood floodColor="#A855F7" floodOpacity="0.48" result="haloColor" />
                      <feComposite in="haloColor" in2="haloBlur" operator="in" result="halo" />
                      <feMerge>
                        <feMergeNode in="halo" />
                        <feMergeNode in="rimBand" />
                        <feMergeNode in="film" />
                      </feMerge>
                    </filter>

                    <filter id="baron-chain-glow" x="-30%" y="-30%" width="160%" height="160%">
                      <feGaussianBlur stdDeviation="2.6" result="blur" />
                      <feFlood floodColor="#22C55E" floodOpacity="0.85" result="glowColor" />
                      <feComposite in="glowColor" in2="blur" operator="in" result="glow" />
                      <feMerge>
                        <feMergeNode in="glow" />
                        <feMergeNode in="SourceGraphic" />
                      </feMerge>
                    </filter>
                  </defs>

                  {/* 1. True dark-film X-Ray character silhouette */}
                  <image
                    href={heroUrl}
                    x="0"
                    y="0"
                    width="566"
                    height="680"
                    filter="url(#baron-xray-filter)"
                  />

                  {/* 2. 17 Flexible Surface Triangles */}
                  <g data-layer="surface-grid" fill="none" stroke="rgba(192,132,252,0.22)" strokeWidth="0.85">
                    {TORSO_TRIANGLES.map((pts, i) => (
                      <polygon key={`st-${i}`} points={pts} />
                    ))}
                    <g opacity="0.75">
                      {LEG_TRIANGLES.map((pts, i) => (
                        <polygon key={`sl-${i}`} points={pts} />
                      ))}
                    </g>
                    {HEAD_TRIANGLES.map((pts, i) => (
                      <polygon key={`sh-${i}`} points={pts} />
                    ))}
                  </g>

                  {/* 3. 8 Electric Purple Volume Cages */}
                  <g data-layer="volume-cages">
                    {VOLUME_CAGES.map((cage) => (
                      <g key={cage.id} id={cage.id}>
                        <polygon
                          points={cage.points}
                          fill="rgba(168,85,247,0.08)"
                          stroke="#A855F7"
                          strokeWidth="1.6"
                          strokeDasharray="5 3"
                          strokeLinejoin="round"
                        />
                        {cage.guides.map(([x1, y1, x2, y2], gi) => (
                          <line
                            key={`${cage.id}-g-${gi}`}
                            x1={x1}
                            y1={y1}
                            x2={x2}
                            y2={y2}
                            stroke="rgba(192,132,252,0.52)"
                            strokeWidth="1.1"
                            strokeDasharray="3 3"
                          />
                        ))}
                        {parseCageVertices(cage.points).map(([cx, cy], vi) => (
                          <circle
                            key={`${cage.id}-v-${vi}`}
                            cx={cx}
                            cy={cy}
                            r="2.4"
                            fill="#C084FC"
                          />
                        ))}
                      </g>
                    ))}
                  </g>

                  {/* 4. Neon Emerald-Green Motion Chain & Joint Pins */}
                  <g data-layer="motion-chain" filter="url(#baron-chain-glow)">
                    {MOTION_SEGMENTS.map(([x1, y1, x2, y2], i) => (
                      <line
                        key={`ms-${i}`}
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke="#4ADE80"
                        strokeWidth="2.3"
                        strokeLinecap="round"
                      />
                    ))}

                    {/* Horn dashed spring chains */}
                    {HORN_CHAINS.map(([x1, y1, x2, y2], i) => (
                      <line
                        key={`hc-${i}`}
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke="#4ADE80"
                        strokeWidth="1.8"
                        strokeDasharray="3 2"
                        strokeLinecap="round"
                      />
                    ))}

                    {/* Left hand 3 fully opaque fingers from palm base (142,416) */}
                    {LEFT_HAND_FINGERS.map(([x1, y1, x2, y2], i) => (
                      <g key={`lf-${i}`} opacity="1">
                        <line
                          x1={x1}
                          y1={y1}
                          x2={x2}
                          y2={y2}
                          stroke="#4ADE80"
                          strokeWidth="2.1"
                          strokeLinecap="round"
                          opacity="1"
                        />
                        <circle
                          cx={x2}
                          cy={y2}
                          r="2.6"
                          fill="#07070B"
                          stroke="#4ADE80"
                          strokeWidth="1.6"
                          opacity="1"
                        />
                      </g>
                    ))}

                    {/* Horn pins */}
                    {HORN_PINS.map(([cx, cy], i) => (
                      <circle
                        key={`hp-${i}`}
                        cx={cx}
                        cy={cy}
                        r="3.2"
                        fill="#07070B"
                        stroke="#4ADE80"
                        strokeWidth="1.8"
                      />
                    ))}

                    {/* Primary joint pins */}
                    {JOINT_PINS.map(([cx, cy, r], i) => (
                      <g key={`jp-${i}`}>
                        <circle
                          cx={cx}
                          cy={cy}
                          r={r}
                          fill="#07070B"
                          stroke="#4ADE80"
                          strokeWidth="2.1"
                        />
                        <circle cx={cx} cy={cy} r={Math.max(1.2, r * 0.36)} fill="#4ADE80" />
                      </g>
                    ))}
                  </g>

                  {/* 5. Cursor-reactive Eye Tracking Target Box & Reticle */}
                  <g data-layer="eye-track">
                    <rect
                      x="262"
                      y="90"
                      width="80"
                      height="38"
                      rx="8"
                      fill="rgba(74,222,128,0.06)"
                      stroke="#4ADE80"
                      strokeWidth="1.35"
                      strokeOpacity="0.92"
                    />
                    <path
                      d="M262 100V90h10M332 90h10v10M262 118v10h10M332 128h10v-10"
                      fill="none"
                      stroke="#4ADE80"
                      strokeWidth="2"
                      strokeLinecap="round"
                    />
                    <circle
                      ref={pupilLeftRef}
                      cx={EYE_LEFT.x}
                      cy={EYE_LEFT.y}
                      r="3.6"
                      fill="#4ADE80"
                      fillOpacity="0.95"
                    />
                    <circle
                      ref={pupilRightRef}
                      cx={EYE_RIGHT.x}
                      cy={EYE_RIGHT.y}
                      r="3.6"
                      fill="#4ADE80"
                      fillOpacity="0.95"
                    />
                    <line
                      ref={gazeLineRef}
                      x1={EYE_CENTER.x}
                      y1={EYE_CENTER.y}
                      x2={EYE_CENTER.x}
                      y2={EYE_CENTER.y}
                      stroke="#4ADE80"
                      strokeWidth="1.2"
                      strokeDasharray="3 2"
                      strokeOpacity="0.72"
                    />
                    <g
                      ref={reticleGroupRef}
                      transform={`translate(${EYE_CENTER.x} ${EYE_CENTER.y})`}
                    >
                      <circle
                        r="10.5"
                        fill="none"
                        stroke="#4ADE80"
                        strokeWidth="1.35"
                        strokeDasharray="4 3"
                        strokeOpacity="0.9"
                      />
                      <circle r="1.8" fill="#4ADE80" />
                    </g>
                  </g>
                </svg>
              </div>
            </div>

            {/* Full-height glowing purple/green scan curtain divider & slider handle */}
            <div
              style={{ left: `${splitPercent}%` }}
              className="pointer-events-none absolute inset-y-0 z-10 w-[2px] -translate-x-1/2 bg-gradient-to-b from-[#C084FC] via-[#4ADE80] to-[#A855F7] shadow-[0_0_16px_rgba(192,132,252,0.75)]"
            />
            <button
              type="button"
              role="slider"
              tabIndex={0}
              aria-label={t('heroXRaySliderAria')}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={roundedSplit}
              onKeyDown={handleSliderKeyDown}
              onPointerDown={handleSliderPointerDown}
              onPointerMove={handleSliderPointerMove}
              onPointerUp={handleSliderPointerUp}
              onPointerCancel={handleSliderPointerUp}
              style={{ left: `${splitPercent}%` }}
              className="absolute top-1/2 z-20 inline-flex h-11 w-11 -translate-x-1/2 -translate-y-1/2 cursor-ew-resize touch-none items-center justify-center rounded-full border border-[#C084FC]/75 bg-[#0E0F16]/90 text-[#F4F4F8] shadow-xl shadow-black/60 transition-transform hover:scale-105 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#4ADE80] focus-visible:ring-offset-2 focus-visible:ring-offset-xray-stage"
            >
              <MoveHorizontal className="h-4 w-4 shrink-0" aria-hidden="true" />
            </button>
          </div>
        )}

        {mode === 'drawing' && (
          <div
            style={{
              backgroundColor: '#ECEEF5',
              backgroundImage:
                'linear-gradient(rgb(203 208 225 / 0.65) 1px, transparent 1px), linear-gradient(90deg, rgb(203 208 225 / 0.65) 1px, transparent 1px)',
              backgroundSize: '24px 24px',
            }}
            className="relative flex h-full w-full items-center justify-center p-0"
          >
            <PegbarStrip className="absolute top-2.5 left-1/2 -translate-x-1/2 !text-[#0B0D14]" />
            <div className="relative flex h-full max-h-full aspect-[566/680] items-center justify-center pt-7 pb-3">
              <img
                src={heroUrl}
                alt={sampleActorName}
                draggable={false}
                className="h-full w-full object-contain"
              />
            </div>
            <span className="absolute bottom-3 left-3 inline-flex items-center gap-1.5 rounded-md border border-[#CBD0E1] bg-white/95 px-2.5 py-1 font-mono text-xs font-medium text-[#0B0D14]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#6D28D9]" aria-hidden="true" />
              {t('showcaseStampOriginal')}
            </span>
          </div>
        )}

        {mode === 'sheet' && (
          <div className="xray-stage-surface flex h-full w-full flex-col gap-3 p-3.5 sm:p-5">
            <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 sm:grid-cols-12">
              {/* Real front view plate */}
              <div className="ink-lightbox-plate relative flex min-h-0 items-center justify-center rounded-2xl border p-3 sm:col-span-5">
                <PegbarStrip className="absolute top-2.5 left-1/2 -translate-x-1/2 !text-[#0B0D14]" />
                <img
                  src={heroUrl}
                  alt={sampleActorName}
                  draggable={false}
                  className="max-h-full w-auto max-w-full object-contain pt-3"
                />
                <span className="absolute bottom-2.5 left-2.5 inline-flex items-center gap-1.5 rounded-md border border-[#CBD0E1] bg-white/95 px-2 py-1 font-mono text-xs font-medium text-[#0B0D14]">
                  {t('sheetAngleFront')}
                </span>
              </div>

              {/* Honest blueprint slots — zero fake generated images */}
              <div className="flex min-h-0 flex-col gap-2.5 sm:col-span-7">
                <div className="grid flex-1 grid-cols-2 gap-2">
                  {angleSlots.map((label) => (
                    <div
                      key={label}
                      className="flex flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed border-[#C084FC]/45 bg-[#0E0F16]/80 p-2 text-center"
                    >
                      <Layers className="h-4 w-4 text-xray-purple-hi" aria-hidden="true" />
                      <span className="font-mono text-xs font-medium text-[#F4F4F8]">{label}</span>
                    </div>
                  ))}
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {exprSlots.map((label) => (
                    <div
                      key={label}
                      className="flex flex-col items-center justify-center gap-1 rounded-xl border border-dashed border-[#4ADE80]/40 bg-[#0E0F16]/80 px-2 py-2.5 text-center"
                    >
                      <ScanLine className="h-3.5 w-3.5 text-xray-green-hi" aria-hidden="true" />
                      <span className="text-xs font-semibold text-[#F4F4F8]">{label}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
            <p className="shrink-0 rounded-xl border border-[#262A3C] bg-[#0E0F16]/90 px-3 py-2 text-center text-xs font-medium text-[#A3A8BD]">
              {t('heroXRaySheetPlaceholderNote')}
            </p>
          </div>
        )}

        {mode === 'stage' && (
          <div
            onPointerMove={handleStagePointerMove}
            onPointerLeave={handleStagePointerLeave}
            className="xray-stage-surface relative flex h-full w-full flex-col justify-between overflow-hidden p-3.5 sm:p-5"
          >
            {/* Spotlight stage plate (keeps black ink legible on dark stage — P6-D7) */}
            <div className="relative flex min-h-0 flex-1 flex-col items-center justify-center">
              <div
                ref={stageCardRef}
                className="ink-lightbox-plate relative z-10 flex h-[86%] max-h-[340px] aspect-[566/680] items-center justify-center rounded-3xl border p-3 shadow-[0_20px_50px_rgba(168,85,247,0.28)] transition-transform duration-200"
              >
                <div className="relative aspect-[566/680] w-full max-h-full">
                  <img
                    src={heroUrl}
                    alt={sampleActorName}
                    draggable={false}
                    className="h-full w-full object-contain"
                  />
                  <svg
                    ref={stageSvgRef}
                    viewBox="0 0 566 680"
                    preserveAspectRatio="xMidYMid meet"
                    data-stage-eye-dots="true"
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 h-full w-full"
                  >
                    <circle
                      ref={stagePupilLeftRingRef}
                      cx={EYE_LEFT.x}
                      cy={EYE_LEFT.y}
                      r="8"
                      fill="none"
                      stroke="#16A34A"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                      strokeOpacity="0.9"
                    />
                    <circle
                      ref={stagePupilRightRingRef}
                      cx={EYE_RIGHT.x}
                      cy={EYE_RIGHT.y}
                      r="8"
                      fill="none"
                      stroke="#16A34A"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                      strokeOpacity="0.9"
                    />
                    <circle
                      ref={stagePupilLeftRef}
                      data-eye-dot="left"
                      cx={EYE_LEFT.x}
                      cy={EYE_LEFT.y}
                      r="3.8"
                      fill="#4ADE80"
                      stroke="#07070B"
                      strokeWidth="1.5"
                    />
                    <circle
                      ref={stagePupilRightRef}
                      data-eye-dot="right"
                      cx={EYE_RIGHT.x}
                      cy={EYE_RIGHT.y}
                      r="3.8"
                      fill="#4ADE80"
                      stroke="#07070B"
                      strokeWidth="1.5"
                    />
                  </svg>
                </div>
              </div>
              <div
                aria-hidden="true"
                className="mt-2 h-3.5 w-44 rounded-full bg-gradient-to-r from-[#A855F7]/10 via-[#4ADE80]/35 to-[#A855F7]/10 blur-[2px]"
              />
            </div>

            {/* Bottom cinematic preview dock */}
            <div className="flex shrink-0 flex-col gap-2 rounded-2xl border border-[#C084FC]/30 bg-[#0E0F16]/90 p-2.5 backdrop-blur-md">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => setStagePlaying((prev) => !prev)}
                    className="inline-flex min-h-[44px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-xl border border-[#4ADE80]/55 bg-[#4ADE80]/10 px-3.5 text-xs font-bold text-xray-green-hi transition-colors hover:bg-[#4ADE80]/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#4ADE80]"
                  >
                    {stagePlaying ? (
                      <Pause className="h-4 w-4 shrink-0" aria-hidden="true" />
                    ) : (
                      <Play className="h-4 w-4 shrink-0" aria-hidden="true" />
                    )}
                    <span>
                      {stagePlaying ? t('heroXRayStageIdleBtn') : t('heroXRayStagePlayBtn')}
                    </span>
                  </button>
                  <span className="shrink-0 whitespace-nowrap font-mono text-xs font-medium text-[#A3A8BD]">
                    00:00 / 00:08
                  </span>
                </div>

                <span
                  data-stage-strata-badge="true"
                  title={t('sceneExportEnginePendingNotice')}
                  className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-xray-purple bg-xray-stage px-2.5 py-1 font-mono text-xs font-medium text-xray-purple-hi sm:whitespace-nowrap"
                >
                  <span
                    className="h-1.5 w-1.5 shrink-0 rounded-full bg-xray-green-hi"
                    aria-hidden="true"
                  />
                  {t('studioReadySlotHint')}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 border-t border-[#262A3C]/80 pt-2">
                <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-lg border border-dashed border-[#3B4059] bg-[#161824] px-2.5 py-1.5 text-xs font-semibold text-[#F4F4F8]">
                  <Film className="h-3.5 w-3.5 shrink-0 text-xray-purple-hi" aria-hidden="true" />
                  {t('sceneExportMp4Btn')}
                </span>
                <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-lg border border-dashed border-[#3B4059] bg-[#161824] px-2.5 py-1.5 text-xs font-semibold text-[#F4F4F8]">
                  <Square className="h-3.5 w-3.5 shrink-0 text-xray-green-hi" aria-hidden="true" />
                  {t('sceneExportTransparentBtn')}
                </span>
                <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-lg border border-dashed border-[#3B4059] bg-[#161824] px-2.5 py-1.5 text-xs font-semibold text-[#F4F4F8]">
                  <Link2 className="h-3.5 w-3.5 shrink-0 text-xray-purple-hi" aria-hidden="true" />
                  {t('sceneExportLinkBtn')}
                </span>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Unclipped X-Ray layer legend bar (never sliced by scan curtain) */}
      {mode === 'xray' && (
        <div className="hidden shrink-0 items-center justify-center gap-x-4 gap-y-1 border-t border-[var(--glass-border)] bg-xray-stage px-3 py-1.5 sm:flex sm:flex-wrap">
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap font-mono text-xs font-medium text-[#F4F4F8]">
            <span
              className="h-2.5 w-2.5 rounded-[2px] border border-dashed border-[#C084FC] bg-[#A855F7]/25"
              aria-hidden="true"
            />
            {t('heroXRayLegendCage')}
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap font-mono text-xs font-medium text-[#F4F4F8]">
            <span className="h-2 w-2 rounded-full bg-xray-green-hi" aria-hidden="true" />
            {t('heroXRayLegendSkeleton')}
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap font-mono text-xs font-medium text-[#F4F4F8]">
            <span className="h-[2px] w-3 bg-[#C084FC]/70" aria-hidden="true" />
            {t('heroXRayLegendGrid')}
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap font-mono text-xs font-medium text-[#F4F4F8]">
            <span
              className="h-2.5 w-2.5 rounded-full border border-dashed border-[#4ADE80]"
              aria-hidden="true"
            />
            {t('heroXRayLegendEye')}
          </span>
        </div>
      )}

      {/* 4 Interactive Showcase Mode Tabs (sm:grid-cols-4 = 60px single row on desktop; 2x2 on mobile) */}
      <div
        role="tablist"
        aria-label={t('heroXRayModesAria')}
        className="grid shrink-0 grid-cols-2 gap-1.5 border-t border-[var(--glass-border)] bg-paper/90 p-2 sm:grid-cols-4"
      >
        {modeMeta.map(({ id, label }) => {
          const active = mode === id;
          return (
            <button
              key={id}
              ref={(node) => {
                tabRefs.current[id] = node;
              }}
              id={`hero-xray-tab-${id}`}
              type="button"
              role="tab"
              aria-selected={active}
              aria-controls="hero-xray-panel"
              tabIndex={active ? 0 : -1}
              onClick={() => setMode(id)}
              onKeyDown={(e) => handleTabKeyDown(e, id)}
              className={`inline-flex min-h-[44px] items-center justify-center whitespace-nowrap rounded-xl border px-3 text-xs font-bold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-paper ${
                active
                  ? 'border-accent-sketch/65 bg-accent-sketch/15 text-ink-primary shadow-sm'
                  : 'border-transparent bg-subtle/60 text-ink-muted hover:border-line hover:bg-subtle hover:text-ink-primary'
              }`}
            >
              {label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

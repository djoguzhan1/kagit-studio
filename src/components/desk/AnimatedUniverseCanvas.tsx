import { useEffect, useRef } from 'react';
import type { StudioTheme } from '../../types/studio';
import { getLiveDeviceProfile, subscribeDeviceTierChanges } from '../../engine/deviceTierEngine';
import { useStudioStore } from '../../store/useStudioStore';

export type UniverseHoverTarget = 'draw' | 'paper' | 'puppet' | 'film' | null;

interface AnimatedUniverseCanvasProps {
  theme: StudioTheme;
  hoveredTarget: UniverseHoverTarget;
  active?: boolean;
}

interface OrigamiFlyer {
  x: number;
  y: number;
  vx: number;
  vy: number;
  scale: number;
  phase: number;
  freq: number;
  amp: number;
  hue: 'ivory' | 'vermilion' | 'brass';
}

interface DirtyRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

function rectsIntersect(a: DirtyRect, b: DirtyRect | null): boolean {
  if (!b) return false;
  return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
}

function seeded(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function createDraftingNodes() {
  return Array.from({ length: 24 }, (_, i) => ({
    nx: seeded(i * 3 + 1) * 0.94 + 0.03,
    ny: seeded(i * 3 + 2) * 0.88 + 0.06,
    size: 1.2 + seeded(i * 3 + 3) * 1.8,
    kind: i % 5 === 0 ? ('cross' as const) : ('dot' as const),
    salt: i + 1,
  }));
}

function spawnOrigami(w: number, h: number, seed: number, burst = false): OrigamiFlyer {
  const r1 = seeded(seed * 7 + 1);
  const r2 = seeded(seed * 7 + 2);
  const r3 = seeded(seed * 7 + 3);
  const hues: OrigamiFlyer['hue'][] = ['ivory', 'ivory', 'brass', 'vermilion'];
  return {
    x: burst ? w * 0.68 : -60 - r1 * 180,
    y: h * (0.16 + r2 * 0.66),
    vx: (burst ? 4.4 : 2.1) + r3 * 1.6,
    vy: (r1 - 0.5) * 0.55,
    scale: 0.68 + r2 * 0.44,
    phase: r3 * Math.PI * 2,
    freq: 0.035 + r1 * 0.025,
    amp: 0.9 + r2 * 1.2,
    hue: burst ? 'vermilion' : hues[Math.floor(r3 * hues.length)],
  };
}

const HOVER_SPOT_ANCHORS: Record<Exclude<UniverseHoverTarget, null>, { nx: number; ny: number }> = {
  draw: { nx: 0.78, ny: 0.28 },
  paper: { nx: 0.71, ny: 0.54 },
  puppet: { nx: 0.86, ny: 0.54 },
  film: { nx: 0.78, ny: 0.78 },
};

function createGlowSprite(): HTMLCanvasElement {
  const s = 96;
  const c = document.createElement('canvas');
  c.width = s;
  c.height = s;
  const gctx = c.getContext('2d', { willReadFrequently: true });
  if (gctx) {
    const half = s / 2;
    const g = gctx.createRadialGradient(half, half, 3, half, half, half);
    g.addColorStop(0, 'rgba(247, 224, 174, 1)');
    g.addColorStop(0.5, 'rgba(235, 192, 112, 0.36)');
    g.addColorStop(1, 'rgba(247, 224, 174, 0)');
    gctx.fillStyle = g;
    gctx.fillRect(0, 0, s, s);
  }
  return c;
}

function createOrigamiSprites(dayMode: boolean): Record<OrigamiFlyer['hue'], HTMLCanvasElement> {
  const hues: OrigamiFlyer['hue'][] = ['ivory', 'vermilion', 'brass'];
  const out = {} as Record<OrigamiFlyer['hue'], HTMLCanvasElement>;
  for (const hue of hues) {
    const c = document.createElement('canvas');
    c.width = 72;
    c.height = 48;
    const octx = c.getContext('2d', { willReadFrequently: true });
    if (octx) {
      octx.save();
      octx.translate(36, 24);
      octx.scale(2, 2);
      octx.fillStyle =
        hue === 'vermilion'
          ? '#E54D2E'
          : hue === 'brass'
            ? '#D99B26'
            : dayMode
              ? '#FAF6EC'
              : '#EDE5D4';
      octx.strokeStyle = dayMode ? 'rgba(30, 27, 24, 0.48)' : 'rgba(18, 16, 14, 0.62)';
      octx.lineWidth = 1.2;
      octx.lineJoin = 'round';
      octx.beginPath();
      octx.moveTo(15, 0);
      octx.lineTo(-11, -7);
      octx.lineTo(-6, 0);
      octx.lineTo(-11, 7);
      octx.closePath();
      octx.fill();
      octx.stroke();
      octx.restore();
    }
    out[hue] = c;
  }
  return out;
}

/**
 * Architectural Backlit Studio Universe Canvas
 * - Smooth 650ms Night <-> Day `dayBlend` interpolation (never tears down canvas on theme toggle!).
 * - 100% CPU-aligned Skia surfaces (`willReadFrequently: true` across main, backdrop, glow & flyer sprites) + dirty-rect restoration (< 1ms @ dpr=2).
 * - Zero idle 60Hz RAF wakeups: runs on a quiet 12 FPS timer and halts completely (`0 RAF/s`) when modals/drawers open or tab hides.
 */
export function AnimatedUniverseCanvas({
  theme,
  hoveredTarget,
  active = true,
}: AnimatedUniverseCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const themeRef = useRef<StudioTheme>(theme);
  const hoverRef = useRef<UniverseHoverTarget>(hoveredTarget);
  const prevHoverRef = useRef<UniverseHoverTarget>(null);
  const pointerRef = useRef({ x: 0.5, y: 0.5, tx: 0.5, ty: 0.5, hasMoved: false });
  const wakeRef = useRef<(recheckLamp?: boolean) => void>(() => {});
  const performancePref = useStudioStore((s) => s.performancePref);

  useEffect(() => {
    themeRef.current = theme;
    wakeRef.current(true);
  }, [theme]);

  useEffect(() => {
    hoverRef.current = hoveredTarget;
    wakeRef.current(false);
  }, [hoveredTarget]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    const initialProfile = getLiveDeviceProfile(performancePref);
    const reducedMotion = initialProfile.reducedMotion || !initialProfile.universeAnimated;
    const nodes = createDraftingNodes();
    const glowSprite = createGlowSprite();
    const nightSprites = createOrigamiSprites(false);
    const daySprites = createOrigamiSprites(true);

    const bgCanvas = document.createElement('canvas');
    const bgCtx = bgCanvas.getContext('2d', { willReadFrequently: true });
    let bgCacheKey = '';
    let prevSpotRect: DirtyRect | null = null;
    let prevFlyerRects: DirtyRect[] = [];

    let flyers: OrigamiFlyer[] = [];
    let w = Math.max(1, window.innerWidth);
    let h = Math.max(1, window.innerHeight);
    const computeMaxDpr = () =>
      performancePref === 'high' ? 2 : getLiveDeviceProfile(performancePref).tier === 0 ? 1 : 1.75;
    let maxDpr = computeMaxDpr();
    let dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    let dayBlend = themeRef.current === 'day' ? 1 : 0;
    let frameTick = 0;
    let timerId: number | null = null;
    let rafId: number | null = null;
    let flyerSeed = 10;
    let stopLoopForEco = reducedMotion;
    let lastStepMs = performance.now();
    let lampAnchor = { x: w * 0.88, y: 36 };

    const measureLampAnchor = () => {
      const el = document.querySelector('[data-desk-lamp="true"]');
      if (el) {
        const r = el.getBoundingClientRect();
        if (r.width > 0) {
          lampAnchor = { x: r.left + 20, y: r.top + 26 };
          return;
        }
      }
      lampAnchor = { x: w * 0.88, y: 36 };
    };

    const ensureStaticBackdrop = (dayVal: number): boolean => {
      const bgW = Math.max(1, Math.round(w));
      const bgH = Math.max(1, Math.round(h));
      const dayStep = Math.round(dayVal * 40);
      const lxKey = Math.round(lampAnchor.x);
      const lyKey = Math.round(lampAnchor.y);
      const nextKey = `${bgW}x${bgH}:${dayStep}:${lxKey},${lyKey}`;
      if (nextKey === bgCacheKey && bgCanvas.width === bgW && bgCanvas.height === bgH) {
        return false;
      }

      bgCacheKey = nextKey;
      if (bgCanvas.width !== bgW) bgCanvas.width = bgW;
      if (bgCanvas.height !== bgH) bgCanvas.height = bgH;
      if (!bgCtx) return true;

      const nightAlpha = 1 - dayVal;
      const dayAlpha = dayVal;
      bgCtx.clearRect(0, 0, bgW, bgH);

      // 1. Anchored Warm Tungsten Lamp Cone (Night) <-> Soft Architectural Skylight Wash (Day)
      if (nightAlpha > 0.01) {
        const lx = lampAnchor.x;
        const ly = lampAnchor.y;
        const coneGrad = bgCtx.createRadialGradient(
          lx,
          ly,
          12,
          lx - bgW * 0.24,
          bgH * 0.44,
          Math.max(bgW, bgH) * 0.8
        );
        coneGrad.addColorStop(0, `rgba(255, 222, 148, ${(0.17 * nightAlpha).toFixed(3)})`);
        coneGrad.addColorStop(0.34, `rgba(226, 162, 68, ${(0.07 * nightAlpha).toFixed(3)})`);
        coneGrad.addColorStop(0.75, `rgba(59, 130, 246, ${(0.018 * nightAlpha).toFixed(3)})`);
        coneGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        bgCtx.fillStyle = coneGrad;
        bgCtx.fillRect(0, 0, bgW, bgH);
      }

      if (dayAlpha > 0.01) {
        const skyWash = bgCtx.createRadialGradient(
          bgW * 0.78,
          bgH * 0.08,
          24,
          bgW * 0.52,
          bgH * 0.48,
          Math.max(bgW, bgH) * 0.85
        );
        skyWash.addColorStop(0, `rgba(255, 252, 242, ${(0.52 * dayAlpha).toFixed(3)})`);
        skyWash.addColorStop(0.45, `rgba(246, 238, 220, ${(0.22 * dayAlpha).toFixed(3)})`);
        skyWash.addColorStop(1, 'rgba(229, 223, 210, 0)');
        bgCtx.fillStyle = skyWash;
        bgCtx.fillRect(0, 0, bgW, bgH);
      }

      // 2. Refined Animator's Non-Photo Blue Drafting Compass Arcs & Golden-Ratio Marks
      bgCtx.save();
      const orbitCx = bgW * 0.36;
      const orbitCy = bgH * 0.52;
      const baseR = Math.min(bgW, bgH) * 0.44;
      bgCtx.strokeStyle =
        dayVal > 0.5
          ? `rgba(37, 99, 235, ${(0.065 + 0.03 * dayAlpha).toFixed(3)})`
          : `rgba(96, 165, 250, ${(0.075 * nightAlpha + 0.03).toFixed(3)})`;
      bgCtx.lineWidth = 1;
      bgCtx.setLineDash([5, 9]);
      bgCtx.beginPath();
      bgCtx.arc(orbitCx, orbitCy, baseR, -0.55, 0.85);
      bgCtx.stroke();
      bgCtx.beginPath();
      bgCtx.arc(orbitCx, orbitCy, baseR * 1.28, -0.35, 0.62);
      bgCtx.stroke();
      bgCtx.setLineDash([]);

      for (const nd of nodes) {
        const nx = nd.nx * bgW;
        const ny = nd.ny * bgH;
        if (nd.kind === 'cross') {
          bgCtx.strokeStyle =
            dayVal > 0.5
              ? `rgba(110, 70, 6, ${(0.14 * dayAlpha).toFixed(3)})`
              : `rgba(217, 155, 38, ${(0.18 * nightAlpha).toFixed(3)})`;
          bgCtx.lineWidth = 0.9;
          bgCtx.beginPath();
          bgCtx.moveTo(nx - 3.5, ny);
          bgCtx.lineTo(nx + 3.5, ny);
          bgCtx.moveTo(nx, ny - 3.5);
          bgCtx.lineTo(nx, ny + 3.5);
          bgCtx.stroke();
        } else {
          bgCtx.fillStyle =
            dayVal > 0.5
              ? `rgba(80, 72, 62, ${(0.16 * dayAlpha).toFixed(3)})`
              : `rgba(243, 238, 229, ${(0.22 * nightAlpha).toFixed(3)})`;
          bgCtx.beginPath();
          bgCtx.arc(nx, ny, nd.size * 0.65, 0, Math.PI * 2);
          bgCtx.fill();
        }
      }
      bgCtx.restore();
      return true;
    };

    const resize = () => {
      w = Math.max(1, window.innerWidth);
      h = Math.max(1, window.innerHeight);
      maxDpr = computeMaxDpr();
      dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      bgCacheKey = '';
      prevSpotRect = null;
      prevFlyerRects = [];
      measureLampAnchor();
      if (flyers.length === 0) {
        flyers = Array.from({ length: 4 }, (_, i) => {
          const f = spawnOrigami(w, h, i + 1, false);
          f.x = seeded(i * 53 + 2) * w;
          return f;
        });
      }
    };

    resize();

    const clampDirtyRect = (rx: number, ry: number, rw: number, rh: number): DirtyRect | null => {
      const x0 = Math.max(0, Math.floor(rx));
      const y0 = Math.max(0, Math.floor(ry));
      const x1 = Math.min(bgCanvas.width, Math.ceil(rx + rw));
      const y1 = Math.min(bgCanvas.height, Math.ceil(ry + rh));
      return x1 > x0 && y1 > y0 ? { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } : null;
    };

    const restoreRectFromBg = (r: DirtyRect) => {
      ctx.clearRect(r.x, r.y, r.w, r.h);
      ctx.drawImage(bgCanvas, r.x, r.y, r.w, r.h, r.x, r.y, r.w, r.h);
    };

    const renderFrame = (dtSec: number, stepMotion: boolean) => {
      const targetDay = themeRef.current === 'day' ? 1 : 0;
      if (reducedMotion || !stepMotion) {
        dayBlend = targetDay;
      } else {
        const blendAlpha = 1 - Math.pow(1 - 0.14, dtSec * 60);
        dayBlend += (targetDay - dayBlend) * blendAlpha;
        if (Math.abs(targetDay - dayBlend) < 0.008) dayBlend = targetDay;
      }
      const nightAlpha = 1 - dayBlend;

      const ptr = pointerRef.current;
      const ptrAlpha = stepMotion ? 1 - Math.pow(1 - 0.22, dtSec * 60) : 1;
      ptr.x += (ptr.tx - ptr.x) * ptrAlpha;
      ptr.y += (ptr.ty - ptr.y) * ptrAlpha;
      const pxShift = (ptr.x - 0.5) * -18;
      const pyShift = (ptr.y - 0.5) * -12;

      const hovered = hoverRef.current;
      if (stepMotion && hovered === 'draw' && prevHoverRef.current !== 'draw' && flyers.length < 6) {
        flyerSeed += 1;
        flyers.push(spawnOrigami(w, h, flyerSeed, true));
      }
      prevHoverRef.current = hovered;

      const fullRepaint = ensureStaticBackdrop(dayBlend);
      const activeSprites = dayBlend > 0.5 ? daySprites : nightSprites;

      let spotSx = 0;
      let spotSy = 0;
      let spotAlpha = 0;
      const spotR = 64;
      if (hovered !== null) {
        const anchor = HOVER_SPOT_ANCHORS[hovered];
        spotSx = anchor.nx * w - spotR;
        spotSy = anchor.ny * h - spotR;
        spotAlpha = dayBlend > 0.5 ? 0.14 : 0.11;
      } else if (ptr.hasMoved && nightAlpha > 0.01) {
        spotSx = ptr.x * w - spotR;
        spotSy = ptr.y * h - spotR;
        spotAlpha = 0.055 * nightAlpha;
      }
      const nextSpotRect =
        spotAlpha > 0 ? clampDirtyRect(spotSx - 2, spotSy - 2, spotR * 2 + 4, spotR * 2 + 4) : null;

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Fast stationary hover-update path (!fullRepaint && !stepMotion):
      // Only restore previous 132x132 hover spot, paint new 132x132 hover spot, and re-draw any overlapping flyer.
      if (!fullRepaint && !stepMotion) {
        if (prevSpotRect) {
          restoreRectFromBg(prevSpotRect);
        }
        if (nextSpotRect) {
          ctx.globalAlpha = spotAlpha;
          ctx.drawImage(glowSprite, spotSx, spotSy, spotR * 2, spotR * 2);
          ctx.globalAlpha = 1;
        }
        for (let i = 0; i < flyers.length; i++) {
          const cur = flyers[i];
          const fx = cur.x + pxShift * 0.4;
          const fy = cur.y + pyShift * 0.3;
          const pad = Math.ceil(22 * cur.scale) + 4;
          const fRect = clampDirtyRect(fx - pad, fy - pad, pad * 2, pad * 2);
          if (fRect && (rectsIntersect(fRect, prevSpotRect) || rectsIntersect(fRect, nextSpotRect))) {
            const bank = Math.atan2(cur.vy + Math.sin(cur.phase) * 0.4, cur.vx) * 0.65;
            const spr = activeSprites[cur.hue];
            ctx.save();
            ctx.translate(fx, fy);
            ctx.rotate(bank);
            ctx.scale(cur.scale * 0.5, cur.scale * 0.5);
            ctx.globalAlpha = 0.52;
            ctx.drawImage(spr, -36, -24);
            ctx.restore();
          }
        }
        ctx.restore();
        prevSpotRect = nextSpotRect;
        return;
      }

      if (fullRepaint) {
        ctx.clearRect(0, 0, w, h);
        ctx.drawImage(bgCanvas, 0, 0, bgCanvas.width, bgCanvas.height, 0, 0, w, h);
      } else {
        if (prevSpotRect) {
          restoreRectFromBg(prevSpotRect);
        }
        for (let i = 0; i < prevFlyerRects.length; i++) {
          restoreRectFromBg(prevFlyerRects[i]);
        }
      }

      if (nextSpotRect) {
        ctx.globalAlpha = spotAlpha;
        ctx.drawImage(glowSprite, spotSx, spotSy, spotR * 2, spotR * 2);
        ctx.globalAlpha = 1;
      }

      // 3. Delicate Hand-Folded Origami Paper Planes Gliding on 12 FPS Rhythm
      const stepScale = Math.min(2.2, Math.max(0.4, dtSec * 12));
      const nextFlyerRects: DirtyRect[] = [];
      for (let i = 0; i < flyers.length; i++) {
        const f = flyers[i];
        if (stepMotion) {
          f.phase += f.freq * stepScale * 5;
          f.x += f.vx * stepScale * 2.2;
          f.y += (f.vy + Math.sin(f.phase) * f.amp * 0.35) * stepScale * 2.2;
          if (f.x > w + 90) {
            flyers[i] = spawnOrigami(w, h, flyerSeed + i + frameTick, false);
          }
        }
        const cur = flyers[i];
        const fx = cur.x + pxShift * 0.4;
        const fy = cur.y + pyShift * 0.3;
        const pad = Math.ceil(22 * cur.scale) + 4;
        const fRect = clampDirtyRect(fx - pad, fy - pad, pad * 2, pad * 2);
        if (fRect) {
          const bank = Math.atan2(cur.vy + Math.sin(cur.phase) * 0.4, cur.vx) * 0.65;
          const spr = activeSprites[cur.hue];
          ctx.save();
          ctx.translate(fx, fy);
          ctx.rotate(bank);
          ctx.scale(cur.scale * 0.5, cur.scale * 0.5);
          ctx.globalAlpha = 0.52;
          ctx.drawImage(spr, -36, -24);
          ctx.restore();
          nextFlyerRects.push(fRect);
        }
      }

      ctx.restore();
      prevSpotRect = nextSpotRect;
      prevFlyerRects = nextFlyerRects;
    };

    renderFrame(1 / 12, false);

    if (!active || stopLoopForEco) {
      wakeRef.current = (recheckLamp = false) => {
        if (recheckLamp) measureLampAnchor();
        renderFrame(1 / 12, false);
      };
      const onResizeStatic = () => {
        resize();
        renderFrame(1 / 12, false);
      };
      window.addEventListener('resize', onResizeStatic);
      return () => {
        wakeRef.current = () => {};
        window.removeEventListener('resize', onResizeStatic);
      };
    }

    const onPointerMove = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return;
      pointerRef.current.tx = e.clientX / Math.max(1, w);
      pointerRef.current.ty = e.clientY / Math.max(1, h);
      pointerRef.current.hasMoved = true;
    };

    const unsubTier = subscribeDeviceTierChanges(() => {
      if (!getLiveDeviceProfile(performancePref).universeAnimated) {
        stopLoopForEco = true;
        if (timerId !== null) {
          window.clearTimeout(timerId);
          timerId = null;
        }
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      }
    });

    const scheduleNext = () => {
      if (stopLoopForEco || document.hidden || !active) return;
      const targetDay = themeRef.current === 'day' ? 1 : 0;
      const isTransitioning = Math.abs(targetDay - dayBlend) > 0.008;
      if (isTransitioning) {
        if (timerId !== null) {
          window.clearTimeout(timerId);
          timerId = null;
        }
        if (rafId === null) {
          rafId = requestAnimationFrame((now) => {
            rafId = null;
            const dt = Math.min(0.08, Math.max(0.008, (now - lastStepMs) / 1000));
            lastStepMs = now;
            frameTick += 1;
            renderFrame(dt, true);
            scheduleNext();
          });
        }
      } else {
        if (timerId !== null) {
          window.clearTimeout(timerId);
          timerId = null;
        }
        timerId = window.setTimeout(() => {
          timerId = null;
          if (stopLoopForEco || document.hidden || !active) return;
          const now = performance.now();
          const dt = Math.min(0.15, Math.max(0.04, (now - lastStepMs) / 1000));
          lastStepMs = now;
          frameTick += 1;
          renderFrame(dt, true);
          scheduleNext();
        }, 84);
      }
    };

    const onVisibility = () => {
      if (document.hidden) {
        if (timerId !== null) {
          window.clearTimeout(timerId);
          timerId = null;
        }
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      } else {
        lastStepMs = performance.now();
        scheduleNext();
      }
    };

    const onResizeActive = () => {
      resize();
      renderFrame(1 / 12, false);
    };

    wakeRef.current = (recheckLamp = false) => {
      if (recheckLamp) measureLampAnchor();
      if (stopLoopForEco) {
        renderFrame(1 / 12, false);
        return;
      }
      renderFrame(1 / 12, false);
      if (timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
      if (rafId === null && !document.hidden) {
        lastStepMs = performance.now();
        scheduleNext();
      }
    };

    window.addEventListener('resize', onResizeActive);
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    document.addEventListener('visibilitychange', onVisibility);
    scheduleNext();

    return () => {
      wakeRef.current = () => {};
      unsubTier();
      if (timerId !== null) window.clearTimeout(timerId);
      if (rafId !== null) cancelAnimationFrame(rafId);
      window.removeEventListener('resize', onResizeActive);
      window.removeEventListener('pointermove', onPointerMove);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [active, performancePref]);

  return (
    <>
      <canvas
        ref={canvasRef}
        aria-hidden="true"
        className="fixed inset-0 z-0 pointer-events-none select-none"
      />
      {/* Overlay drafting hairline so <header> stays at exact y = 0px! */}
      <div
        className="desk-ruler-top fixed top-0 inset-x-0 z-50 h-1 w-full opacity-35 pointer-events-none select-none"
        aria-hidden="true"
      />
    </>
  );
}

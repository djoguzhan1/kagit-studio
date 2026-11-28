import { useEffect, useRef } from 'react';

export interface ManagedRafTick {
  now: number;
  dtSec: number;
  elapsedSec: number;
}

export interface ManagedRafOptions {
  /** Whether the rAF loop should actively schedule frames. Halts to 0 rAF/s when false. */
  enabled: boolean;
  /** Optional FPS cap (e.g. 60 default, 30 for battery/eco tiers). >= 58 runs unthrottled VSync. */
  targetFps?: number;
  /** Upper clamp on frame delta in seconds after stalls or tab switches (default 0.05s). */
  maxDtSec?: number;
  /** Lower clamp on frame delta in seconds (default 0.004s). */
  minDtSec?: number;
  /** Render a single immediate frame synchronously when enabled becomes true (default false). */
  renderInitialFrame?: boolean;
}

/**
 * Unified VSync-aligned requestAnimationFrame lifecycle hook:
 * - Automatically cancels pending rAF (`0 rAF/s`) whenever `enabled` is false or `document.hidden` is true.
 * - Cleanly resumes via `visibilitychange` when the tab becomes visible again without `dtSec` spikes.
 * - Supports optional frame-rate pacing (`targetFps`) with VSync jitter tolerance (`-1.2ms`).
 */
export function useManagedRafLoop(
  onFrame: (tick: ManagedRafTick) => void,
  options: ManagedRafOptions
): void {
  const {
    enabled,
    targetFps = 60,
    maxDtSec = 0.05,
    minDtSec = 0.004,
    renderInitialFrame = false,
  } = options;

  const callbackRef = useRef(onFrame);
  callbackRef.current = onFrame;

  useEffect(() => {
    if (!enabled) return;

    let rafId: number | null = null;
    let cancelled = false;
    const startMs = performance.now();
    let prevMs = startMs;
    let lastRenderMs = 0;
    const minIntervalMs =
      targetFps > 0 && targetFps < 58 ? Math.max(0, 1000 / targetFps - 1.2) : 0;

    const cancelScheduled = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    };

    const step = (now: number) => {
      rafId = null;
      if (cancelled || document.hidden) return;

      if (minIntervalMs > 0 && lastRenderMs > 0 && now - lastRenderMs < minIntervalMs) {
        rafId = requestAnimationFrame(step);
        return;
      }

      const rawDt = (now - prevMs) / 1000;
      prevMs = now;
      lastRenderMs = now;
      const dtSec = Math.min(maxDtSec, Math.max(minDtSec, rawDt));
      const elapsedSec = Math.max(0, (now - startMs) / 1000);

      callbackRef.current({ now, dtSec, elapsedSec });

      if (!cancelled && !document.hidden) {
        rafId = requestAnimationFrame(step);
      }
    };

    if (renderInitialFrame && !document.hidden) {
      const now = performance.now();
      prevMs = now;
      lastRenderMs = now;
      callbackRef.current({ now, dtSec: 1 / 60, elapsedSec: 0 });
    }

    const onVisibilityChange = () => {
      if (document.hidden) {
        cancelScheduled();
      } else if (!cancelled && rafId === null) {
        prevMs = performance.now();
        lastRenderMs = 0;
        rafId = requestAnimationFrame(step);
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    if (!document.hidden) {
      rafId = requestAnimationFrame(step);
    }

    return () => {
      cancelled = true;
      cancelScheduled();
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [enabled, targetFps, maxDtSec, minDtSec, renderInitialFrame]);
}

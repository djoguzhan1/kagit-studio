import type { CameraKeyframe, CelFrame, SceneAtmosphereId } from '../types/studio';

export interface CameraSample {
  zoom: number;
  panX: number; // normalized -0.5..0.5
  panY: number; // normalized -0.5..0.5
  tiltDeg: number;
  shakeX: number; // pixels
  shakeY: number; // pixels
}

function easeInOutQuad(t: number): number {
  return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
}

const sortedKeyframesCache = new WeakMap<readonly CameraKeyframe[], CameraKeyframe[]>();
const atmosphereGradientCache = new WeakMap<
  CanvasRenderingContext2D,
  Map<string, CanvasGradient>
>();

function getSortedKeyframesZeroGc(keyframes: readonly CameraKeyframe[]): readonly CameraKeyframe[] {
  let monotonic = true;
  for (let i = 1; i < keyframes.length; i++) {
    if (keyframes[i].frame < keyframes[i - 1].frame) {
      monotonic = false;
      break;
    }
  }
  if (monotonic) return keyframes;

  const cached = sortedKeyframesCache.get(keyframes);
  if (cached && cached.length === keyframes.length) {
    let stillSorted = true;
    for (let i = 1; i < cached.length; i++) {
      if (cached[i].frame < cached[i - 1].frame) {
        stillSorted = false;
        break;
      }
    }
    if (stillSorted) return cached;
  }

  const copy = [...keyframes].sort((a, b) => a.frame - b.frame);
  sortedKeyframesCache.set(keyframes, copy);
  return copy;
}

function getOrCreateAtmosphereGradient(
  ctx: CanvasRenderingContext2D,
  key: string,
  factory: () => CanvasGradient
): CanvasGradient {
  let map = atmosphereGradientCache.get(ctx);
  if (!map) {
    map = new Map();
    atmosphereGradientCache.set(ctx, map);
  }
  const existing = map.get(key);
  if (existing) return existing;
  if (map.size >= 16) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
  }
  const created = factory();
  map.set(key, created);
  return created;
}

/**
 * Pure 2D Cinematic Camera Interpolator + Deterministic Phase-Based 4-Frame Decaying Impact Shake.
 * Used identically during live Ring-Buffer playback AND MP4/WebM/GIF export!
 */
export function evaluateCameraAtFrame(
  keyframes: CameraKeyframe[] | undefined,
  frames: CelFrame[],
  frameIndex: number,
  canvasW: number,
  canvasH: number
): CameraSample {
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let tiltDeg = 0;

  if (keyframes && keyframes.length > 0) {
    const sorted = getSortedKeyframesZeroGc(keyframes);
    if (frameIndex <= sorted[0].frame) {
      ({ zoom, panX, panY, tiltDeg } = sorted[0]);
    } else if (frameIndex >= sorted[sorted.length - 1].frame) {
      ({ zoom, panX, panY, tiltDeg } = sorted[sorted.length - 1]);
    } else {
      for (let i = 0; i < sorted.length - 1; i++) {
        const a = sorted[i];
        const b = sorted[i + 1];
        if (frameIndex >= a.frame && frameIndex <= b.frame) {
          const span = Math.max(1, b.frame - a.frame);
          const t = easeInOutQuad((frameIndex - a.frame) / span);
          zoom = a.zoom + (b.zoom - a.zoom) * t;
          panX = a.panX + (b.panX - a.panX) * t;
          panY = a.panY + (b.panY - a.panY) * t;
          tiltDeg = a.tiltDeg + (b.tiltDeg - a.tiltDeg) * t;
          break;
        }
      }
    }
  }

  // Deterministic phase-based 4-frame decaying harmonic camera shake impulse!
  let shakeX = 0;
  let shakeY = 0;
  const resScale = Math.min(canvasW, canvasH) / 720;
  for (let d = 0; d < 4; d++) {
    const srcIdx = frameIndex - d;
    if (srcIdx < 0 || srcIdx >= frames.length) continue;
    const strength = frames[srcIdx]?.cameraShake ?? 0;
    if (strength > 0) {
      const decay = Math.pow(0.58, d);
      const amp = strength * 12 * decay * resScale;
      const seedFrac = (((srcIdx + 1) * 0.6180339887) % 1 + 1) % 1;
      const baseTheta = (seedFrac - 0.5) * 0.6;
      const phaseX = baseTheta + d * 2.82;
      const phaseY = baseTheta + 0.95 + d * 2.35;
      shakeX += Math.cos(phaseX) * amp;
      shakeY += Math.sin(phaseY) * amp * 0.72;
    }
  }

  return { zoom, panX, panY, tiltDeg, shakeX, shakeY };
}

/** Applies subtle, painterly Canvas2D scene lighting atmosphere (zero per-frame gradient allocation) */
export function applySceneAtmosphere(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  atmosphere: SceneAtmosphereId | undefined
): void {
  if (!atmosphere || atmosphere === 'none') return;
  ctx.save();
  if (atmosphere === 'sunset') {
    const g = getOrCreateAtmosphereGradient(ctx, `sunset:${height}`, () => {
      const grad = ctx.createLinearGradient(0, 0, 0, height);
      grad.addColorStop(0, 'rgba(229, 98, 46, 0.16)');
      grad.addColorStop(0.6, 'rgba(245, 180, 54, 0.1)');
      grad.addColorStop(1, 'rgba(84, 38, 62, 0.18)');
      return grad;
    });
    ctx.globalCompositeOperation = 'multiply';
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, width, height);
  } else if (atmosphere === 'night-lamp') {
    const r = getOrCreateAtmosphereGradient(ctx, `night-lamp:${width}x${height}`, () => {
      const grad = ctx.createRadialGradient(
        width * 0.5,
        height * 0.42,
        Math.min(width, height) * 0.14,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.72
      );
      grad.addColorStop(0, 'rgba(255, 232, 178, 0.04)');
      grad.addColorStop(1, 'rgba(14, 22, 46, 0.44)');
      return grad;
    });
    ctx.fillStyle = r;
    ctx.fillRect(0, 0, width, height);
  } else if (atmosphere === 'vintage-1970') {
    ctx.globalCompositeOperation = 'multiply';
    ctx.fillStyle = 'rgba(232, 214, 176, 0.22)';
    ctx.fillRect(0, 0, width, height);
    ctx.globalCompositeOperation = 'source-over';
    const vig = getOrCreateAtmosphereGradient(ctx, `vintage-1970:${width}x${height}`, () => {
      const grad = ctx.createRadialGradient(
        width / 2,
        height / 2,
        Math.min(width, height) * 0.32,
        width / 2,
        height / 2,
        Math.max(width, height) * 0.68
      );
      grad.addColorStop(0, 'rgba(0,0,0,0)');
      grad.addColorStop(1, 'rgba(34, 24, 14, 0.28)');
      return grad;
    });
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, width, height);
  }
  ctx.restore();
}

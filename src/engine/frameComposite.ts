import type { CelFrame, StudioProject, StudioScene } from '../types/studio';
import { getBlobBitmap } from './db';
import { renderPaperSurface } from './brushTextures';
import { applySceneAtmosphere, evaluateCameraAtFrame } from './cameraEngine';
import { getCanvasRevision } from './renderParitySpec';

interface CachedMultiplyKeyEntry {
  rev: number;
  w: number;
  h: number;
  canvas: HTMLCanvasElement;
}

const multiplyTransparentCache = new WeakMap<object, CachedMultiplyKeyEntry>();

/**
 * Converts an opaque `multiply`-mode scanned paper layer into clean transparent-paper ink RGBA
 * (`alpha = originalAlpha * clamp01((paperWhite - lum) / range)`) so both Onion-Skin silhouettes
 * AND `transparentBg: true` PNG/Sprite exports never leave a solid white/opaque paper box!
 * Cached via `WeakMap` + `getCanvasRevision` for zero repeated readback/GC churn across frames.
 */
export function convertMultiplySourceToTransparentCanvas(
  source: CanvasImageSource,
  w: number,
  h: number
): HTMLCanvasElement {
  const cacheObj = typeof source === 'object' && source !== null ? (source as object) : null;
  const rev = getCanvasRevision(source);
  if (cacheObj) {
    const hit = multiplyTransparentCache.get(cacheObj);
    if (hit && hit.rev === rev && hit.w === w && hit.h === h) {
      return hit.canvas;
    }
  }

  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(source, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;

  // Quick check: if corners are already transparent, preserve as-is!
  const cornerAlpha =
    d[3] +
    d[(w - 1) * 4 + 3] +
    d[(h - 1) * w * 4 + 3] +
    d[((h - 1) * w + (w - 1)) * 4 + 3];
  if (cornerAlpha < 64) {
    if (cacheObj) {
      multiplyTransparentCache.set(cacheObj, { rev, w, h, canvas: c });
    }
    return c;
  }

  for (let i = 0; i < d.length; i += 4) {
    const a = d[i + 3];
    if (a === 0) continue;
    const r = d[i];
    const g = d[i + 1];
    const b = d[i + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    const sat = Math.max(r, g, b) - Math.min(r, g, b);
    // Pure ivory/white paper (~236..255, low chroma) maps cleanly to alpha = 0!
    const inkDensity = Math.max((242 - lum) / 210, sat > 28 ? (sat - 20) / 160 : 0);
    if (inkDensity <= 0.02) {
      d[i + 3] = 0;
    } else {
      const outA = Math.min(1, inkDensity * 1.18);
      d[i + 3] = Math.round(a * outA);
    }
  }
  ctx.putImageData(img, 0, 0);
  if (cacheObj) {
    multiplyTransparentCache.set(cacheObj, { rev, w, h, canvas: c });
  }
  return c;
}

/**
 * Pure single-frame compositor supporting:
 * - Physical Paper Surface (Bristol / Grid / Lined / Kraft / ACME 12-Field)
 * - Fixed Scene Background Plane + Parallax depth
 * - 2D Cinematic Camera Transform (Zoom / Pan / Tilt) + 4-Frame Impact Shake
 * - Scene Atmosphere Lighting
 * - Clean `multiply -> alpha` keying when `transparentBg: true`!
 * - Optional target canvas framing (`9:16` Reels / `1:1` Square letterbox-pillarbox on paper surface!)
 */
export async function renderFrameComposite(
  project: StudioProject,
  frame: CelFrame,
  options?: {
    width?: number;
    height?: number;
    hideRoughBlue?: boolean;
    transparentBg?: boolean;
    scene?: StudioScene;
    frameIndexInScene?: number;
    skipAtmosphere?: boolean;
    gpuActive?: boolean;
  }
): Promise<HTMLCanvasElement> {
  const outW = options?.width ?? project.width;
  const outH = options?.height ?? project.height;
  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d')!;

  const sc = options?.scene;
  const camKeyframes = sc?.cameraKeyframes ?? project.cameraKeyframes;
  const framesList = sc?.frames ?? project.frames;
  const fIdx =
    options?.frameIndexInScene ?? Math.max(0, framesList.findIndex((f) => f.id === frame.id));
  const bgKey = sc?.backgroundBlobKey ?? project.backgroundBlobKey ?? null;
  const parallax = sc?.backgroundParallax ?? project.backgroundParallax ?? 0.35;
  const atmosphere = sc?.atmosphere ?? project.atmosphere ?? 'none';

  if (!options?.transparentBg) {
    renderPaperSurface(
      ctx,
      outW,
      outH,
      project.paperColor || '#F7F3E9',
      project.paperStyle ?? 'bristol',
      1
    );
  }

  // Aspect-preserving inner stage box (so 16:9 exported into 9:16 Reels or 1:1 Square never stretches!)
  const projAspect = project.width / Math.max(1, project.height);
  const outAspect = outW / Math.max(1, outH);
  let w = outW;
  let h = outH;
  let offX = 0;
  let offY = 0;
  if (Math.abs(projAspect - outAspect) > 0.02) {
    const fit = Math.min(outW / project.width, outH / project.height);
    w = Math.round(project.width * fit);
    h = Math.round(project.height * fit);
    offX = Math.round((outW - w) / 2);
    offY = Math.round((outH - h) / 2);
  }

  const cam = evaluateCameraAtFrame(camKeyframes, framesList, fIdx, w, h);

  ctx.save();
  if (offX !== 0 || offY !== 0) {
    ctx.beginPath();
    ctx.rect(offX, offY, w, h);
    ctx.clip();
    ctx.translate(offX, offY);
  }

  if (!options?.transparentBg && bgKey) {
    const bgBmp = await getBlobBitmap(bgKey);
    if (bgBmp) {
      ctx.save();
      ctx.translate(w / 2 + cam.shakeX * parallax, h / 2 + cam.shakeY * parallax);
      const bgZoom = 1 + (cam.zoom - 1) * parallax;
      ctx.scale(bgZoom, bgZoom);
      ctx.rotate(((cam.tiltDeg * parallax) * Math.PI) / 180);
      ctx.translate(-w / 2 - cam.panX * w * parallax, -h / 2 - cam.panY * h * parallax);
      ctx.drawImage(bgBmp, 0, 0, w, h);
      ctx.restore();
    }
  }

  ctx.save();
  ctx.translate(w / 2 + cam.shakeX, h / 2 + cam.shakeY);
  ctx.scale(cam.zoom, cam.zoom);
  ctx.rotate((cam.tiltDeg * Math.PI) / 180);
  ctx.translate(-w / 2 - cam.panX * w, -h / 2 - cam.panY * h);

  for (const layer of frame.layers) {
    if (!layer.visible || !layer.blobKey) continue;
    if (options?.hideRoughBlue && layer.role === 'rough') continue;
    const bmp = await getBlobBitmap(layer.blobKey);
    if (!bmp) continue;
    ctx.save();
    ctx.globalAlpha = layer.opacity;
    if (options?.transparentBg && layer.blendMode === 'multiply') {
      const keyed = convertMultiplySourceToTransparentCanvas(bmp, w, h);
      ctx.globalCompositeOperation = 'source-over';
      ctx.drawImage(keyed, 0, 0, w, h);
    } else {
      ctx.globalCompositeOperation =
        layer.blendMode === 'multiply' ? 'multiply' : 'source-over';
      ctx.drawImage(bmp, 0, 0, w, h);
    }
    ctx.restore();
  }
  ctx.restore();
  ctx.restore();

  if (!options?.transparentBg && !options?.skipAtmosphere && !options?.gpuActive) {
    applySceneAtmosphere(ctx, outW, outH, atmosphere);
  }

  return canvas;
}

// ============================================================================
// PMA COMPOSITING HELPERS (0.5x Puddle Reflection, Cast Shadow, halSprite)
// ============================================================================

let _pmaReflectionScratch: HTMLCanvasElement | null = null;

function getPmaReflectionScratch(w: number, h: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  const reqW = Math.max(16, Math.ceil(w));
  const reqH = Math.max(16, Math.ceil(h));
  if (
    _pmaReflectionScratch &&
    _pmaReflectionScratch.width >= reqW &&
    _pmaReflectionScratch.height >= reqH
  ) {
    return _pmaReflectionScratch;
  }
  const c = _pmaReflectionScratch ?? document.createElement('canvas');
  c.width = reqW;
  c.height = reqH;
  _pmaReflectionScratch = c;
  return c;
}

/**
 * Composites a Premultiplied-Alpha (PMA) WebGL2 3D actor canvas onto Canvas2D cleanly
 * with `source-over` and zero alpha fringe/halos.
 */
export function compositePremultipliedActor(
  ctx: CanvasRenderingContext2D,
  actorCanvas: CanvasImageSource,
  dx = 0,
  dy = 0,
  dw?: number,
  dh?: number
): void {
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.imageSmoothingEnabled = true;
  if (dw !== undefined && dh !== undefined && dw > 0 && dh > 0) {
    ctx.drawImage(actorCanvas, dx, dy, dw, dh);
  } else {
    ctx.drawImage(actorCanvas, dx, dy);
  }
  ctx.restore();
}

export interface PmaPuddleReflectionOptions {
  footX: number;
  footY: number;
  actorHeightPx: number;
  stageWidth: number;
  stageHeight: number;
  timeSec: number;
  opacity?: number;
  verticalScale?: number;
  scratchCanvas?: HTMLCanvasElement | null;
}

/**
 * Renders a `0.5x` sole-locked puddle reflection directly from a PMA 3D actor canvas
 * using horizontal wave refraction strips and a `destination-in` vertical fade mask
 * (zero `getImageData`, zero alpha halos).
 */
export function compositePremultipliedPuddleReflection(
  ctx: CanvasRenderingContext2D,
  actorCanvas: CanvasImageSource,
  opts: PmaPuddleReflectionOptions
): void {
  const W = Math.max(16, Math.round(opts.stageWidth));
  const H = Math.max(16, Math.round(opts.stageHeight));
  const reflScaleY =
    typeof opts.verticalScale === 'number' && Number.isFinite(opts.verticalScale)
      ? Math.max(0.1, Math.min(1.0, opts.verticalScale))
      : 0.5;
  const opacity =
    typeof opts.opacity === 'number' && Number.isFinite(opts.opacity)
      ? Math.max(0, Math.min(1, opts.opacity))
      : 0.24;
  if (opacity <= 0.005) return;

  const footY = Number.isFinite(opts.footY) ? opts.footY : H * 0.8;
  const actorH = Math.max(24, Number.isFinite(opts.actorHeightPx) ? opts.actorHeightPx : H * 0.44);
  const srcBottom = Math.max(4, Math.min(H, footY));
  const spanPx = Math.min(srcBottom, Math.round(actorH * 1.15));
  const dstSpanPx = Math.max(8, Math.round(spanPx * reflScaleY));
  if (spanPx < 4 || footY >= H) return;

  const scratch = opts.scratchCanvas ?? getPmaReflectionScratch(W, dstSpanPx + 16);
  const rctx = scratch?.getContext('2d');
  if (!scratch || !rctx) return;

  rctx.save();
  rctx.setTransform(1, 0, 0, 1, 0, 0);
  rctx.clearRect(0, 0, W, dstSpanPx + 16);
  rctx.imageSmoothingEnabled = true;

  const strips = 12;
  const srcStripH = spanPx / strips;
  for (let s = 0; s < strips; s++) {
    const sy1 = srcBottom - s * srcStripH;
    const sy0 = Math.max(0, sy1 - srcStripH - 0.6);
    const sh = sy1 - sy0;
    if (sh <= 0.5) break;

    const dstY = s * srcStripH * reflScaleY;
    const dstH = sh * reflScaleY;
    const rippleDx =
      Math.sin(opts.timeSec * 5.6 + s * 0.62) * (0.7 + s * 0.24) +
      Math.cos(opts.timeSec * 3.4 - s * 0.45) * (0.35 + s * 0.12);

    rctx.save();
    rctx.translate(rippleDx, dstY + dstH);
    rctx.scale(1, -dstH / sh);
    rctx.drawImage(actorCanvas, 0, sy0, W, sh, 0, 0, W, sh);
    rctx.restore();
  }

  rctx.globalCompositeOperation = 'destination-in';
  const fade = rctx.createLinearGradient(0, 0, 0, dstSpanPx);
  fade.addColorStop(0, 'rgba(0, 0, 0, 0.92)');
  fade.addColorStop(0.38, 'rgba(0, 0, 0, 0.48)');
  fade.addColorStop(0.82, 'rgba(0, 0, 0, 0.10)');
  fade.addColorStop(1, 'rgba(0, 0, 0, 0)');
  rctx.fillStyle = fade;
  rctx.fillRect(0, 0, W, dstSpanPx + 16);
  rctx.restore();

  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha *= opacity;
  ctx.drawImage(scratch, 0, 0, W, dstSpanPx, 0, footY, W, dstSpanPx);
  ctx.restore();
}

export interface PmaCastShadowOptions {
  footX: number;
  footY: number;
  actorHeightPx: number;
  lightAngleDeg: number;
  verticalLiftNorm?: number;
  alpha?: number;
}

/**
 * Renders a soft grounded contact shadow and directional cast ground shadow
 * aligned to the actor's sole position and key light direction (zero alpha halos).
 */
export function compositePremultipliedCastShadow(
  ctx: CanvasRenderingContext2D,
  opts: PmaCastShadowOptions
): void {
  const actorH = Math.max(24, Number.isFinite(opts.actorHeightPx) ? opts.actorHeightPx : 220);
  const actorW = actorH * 0.56;
  const lift = Number.isFinite(opts.verticalLiftNorm) ? Math.max(0, opts.verticalLiftNorm as number) : 0;
  const shrink = Math.max(0.45, 1 - lift * 1.4);
  const baseAlpha =
    typeof opts.alpha === 'number' && Number.isFinite(opts.alpha)
      ? Math.max(0, Math.min(1, opts.alpha))
      : Math.max(0.14, 0.38 - lift * 0.45);
  const lightRad = ((Number.isFinite(opts.lightAngleDeg) ? opts.lightAngleDeg : 22) * Math.PI) / 180;
  const lx = Math.cos(lightRad);
  const castSkew = -lx * actorW * 0.24;

  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  // Soft directional cast shadow
  ctx.fillStyle = `rgba(10, 8, 14, ${(baseAlpha * 0.46).toFixed(3)})`;
  ctx.beginPath();
  ctx.ellipse(
    opts.footX + castSkew,
    opts.footY + 2,
    actorW * 0.38 * shrink,
    actorH * 0.05 * shrink,
    0,
    0,
    Math.PI * 2
  );
  ctx.fill();

  // Tight ambient contact occlusion shadow under soles
  ctx.fillStyle = `rgba(6, 5, 10, ${(baseAlpha * 0.72).toFixed(3)})`;
  ctx.beginPath();
  ctx.ellipse(
    opts.footX,
    opts.footY + 1,
    actorW * 0.24 * shrink,
    actorH * 0.028 * shrink,
    0,
    0,
    Math.PI * 2
  );
  ctx.fill();
  ctx.restore();
}

/**
 * Composites a pre-baked radial `halSprite` using `'lighter'` additive blending
 * for zero-`getImageData` optical highlight halation.
 */
export function compositeAdditiveHalSprite(
  ctx: CanvasRenderingContext2D,
  halSprite: CanvasImageSource,
  cx: number,
  cy: number,
  radius: number,
  alpha = 0.28
): void {
  const r = Math.max(4, Number.isFinite(radius) ? radius : 32);
  const safeAlpha = Math.max(0, Math.min(1, Number.isFinite(alpha) ? alpha : 0.28));
  if (safeAlpha <= 0.002) return;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.globalAlpha *= safeAlpha;
  ctx.drawImage(halSprite, Math.round(cx - r), Math.round(cy - r), Math.round(r * 2), Math.round(r * 2));
  ctx.restore();
}

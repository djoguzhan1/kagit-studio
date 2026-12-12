import type { PaperStyleId } from '../types/studio';

export const GRAIN_TILE_SIZE = 128;

let graphiteMaskCache: HTMLCanvasElement | null = null;
const graphiteR8Cache = new Map<number, Uint8Array>();
const paperToothR8Cache = new Map<number, Uint8Array>();
const tamHatchR8Cache = new Map<string, Uint8Array>();
const screentoneTileCache: Map<string, HTMLCanvasElement> = new Map();
let screentonePatternByCtx = new WeakMap<
  CanvasRenderingContext2D,
  Map<string, CanvasPattern | null>
>();
const MAX_SCREENTONE_TILES = 32;

const paperSurfaceCache: Map<string, HTMLCanvasElement> = new Map();
const MAX_PAPER_SURFACE_CACHE = 6;

function hash2d(ix: number, iy: number, period: number): number {
  const wx = ((ix % period) + period) % period;
  const wy = ((iy % period) + period) % period;
  let h = (wx * 374761393 + wy * 668265263) ^ 0x5bf03635;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function seamlessValueNoise(x: number, y: number, cellSize: number, tileSize: number): number {
  const period = Math.max(2, Math.round(tileSize / cellSize));
  const gx = (x / tileSize) * period;
  const gy = (y / tileSize) * period;
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const fx = gx - x0;
  const fy = gy - y0;
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);

  const n00 = hash2d(x0, y0, period);
  const n10 = hash2d(x0 + 1, y0, period);
  const n01 = hash2d(x0, y0 + 1, period);
  const n11 = hash2d(x0 + 1, y0 + 1, period);
  const nx0 = n00 + (n10 - n00) * u;
  const nx1 = n01 + (n11 - n01) * u;
  return nx0 + (nx1 - nx0) * v;
}

/**
 * Zero-DOM pure TypedArray `R8` (`128x128 = 16384` bytes default) graphite grain builder
 * for WebGL2 `UNIT 6 u_brushTex` (`VC-01`, `B03 §4.2` Layer C) and Node headless tests.
 */
export function getGraphiteGrainR8Bytes(tileSize = GRAIN_TILE_SIZE): Uint8Array {
  const size = Math.max(8, Math.min(512, tileSize | 0));
  const cached = graphiteR8Cache.get(size);
  if (cached) return cached;

  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const coarse = seamlessValueNoise(x, y, 6, size);
      const medium = seamlessValueNoise(x + 37, y + 19, 3, size);
      const fine = hash2d(x + 11, y + 73, size);
      const tooth = coarse * 0.44 + medium * 0.34 + fine * 0.22;
      const alpha = tooth > 0.35 ? Math.round(Math.min(255, (tooth - 0.32) * 380)) : 0;
      out[row + x] = alpha;
    }
  }
  graphiteR8Cache.set(size, out);
  return out;
}

/**
 * Zero-DOM pure TypedArray `R8` (`128x128 = 16384` bytes default) seamless cold-press cotton
 * paper tooth builder for WebGL2 `UNIT 5 u_paperToothTex` (`StyleDNA` Mode A, `VC-01`, `VC-04`).
 */
export function getPaperToothR8Bytes(tileSize = GRAIN_TILE_SIZE): Uint8Array {
  const size = Math.max(8, Math.min(512, tileSize | 0));
  const cached = paperToothR8Cache.get(size);
  if (cached) return cached;

  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const coarse = seamlessValueNoise(x + 5, y + 13, 8, size);
      const medium = seamlessValueNoise(x + 41, y + 29, 4, size);
      const fine = hash2d(x + 97, y + 53, size);
      const tooth = coarse * 0.48 + medium * 0.32 + fine * 0.2;
      out[row + x] = Math.max(0, Math.min(255, Math.round(tooth * 255)));
    }
  }
  paperToothR8Cache.set(size, out);
  return out;
}

/**
 * Zero-DOM pure TypedArray `R8` (`128x128 = 16384` bytes default) toroidal Tonal Art Map (TAM)
 * hatching density builder (`level = 0..3`) for Level 2 shading (`B46:104`).
 */
export function getTamHatchingR8Bytes(level = 0, tileSize = GRAIN_TILE_SIZE): Uint8Array {
  const size = Math.max(8, Math.min(512, tileSize | 0));
  const clampedLevel = Math.max(0, Math.min(3, level | 0));
  const key = `${clampedLevel}:${size}`;
  const cached = tamHatchR8Cache.get(key);
  if (cached) return cached;

  const out = new Uint8Array(size * size);
  // Toroidal integer frequencies ensure zero seam discontinuities across tile boundaries
  const primaryCycles = 8 + clampedLevel * 4; // 8, 12, 16, 20 diagonal cycles per tile
  const secondaryCycles = 6 + clampedLevel * 4;
  const twoPi = Math.PI * 2;
  const threshold = 0.62 - clampedLevel * 0.14;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const jitter = (seamlessValueNoise(x, y, 8, size) - 0.5) * 0.22;
      const diagA = 0.5 + 0.5 * Math.cos(twoPi * (u * primaryCycles + v * primaryCycles) + jitter);
      const diagB =
        clampedLevel >= 2
          ? 0.5 + 0.5 * Math.cos(twoPi * (u * secondaryCycles - v * secondaryCycles) - jitter)
          : 0;
      const stroke = clampedLevel >= 2 ? Math.max(diagA, diagB * 0.92) : diagA;
      const density =
        stroke > threshold
          ? Math.min(1, (stroke - threshold) / Math.max(0.05, 1 - threshold))
          : 0;
      const fiber = 0.85 + 0.15 * hash2d(x + clampedLevel * 17, y + 31, size);
      out[row + x] = Math.max(0, Math.min(255, Math.round(density * fiber * 255)));
    }
  }
  tamHatchR8Cache.set(key, out);
  return out;
}

/**
 * Seamless toroidal 128x128 multi-scale cold-press cotton paper tooth mask
 * so 2B Graphite & Non-Photo Blue pencils catch authentic paper fibers without visible tiling or clipping!
 */
export function getGraphiteGrainCanvas(): HTMLCanvasElement {
  if (graphiteMaskCache) return graphiteMaskCache;
  const size = GRAIN_TILE_SIZE;
  const r8 = getGraphiteGrainR8Bytes(size);
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let i = 0; i < size * size; i++) {
    const p = i * 4;
    d[p] = 255;
    d[p + 1] = 255;
    d[p + 2] = 255;
    d[p + 3] = r8[i];
  }
  ctx.putImageData(img, 0, 0);
  graphiteMaskCache = c;
  return c;
}

function getScreentoneTile(key: string, color: string): HTMLCanvasElement {
  const existing = screentoneTileCache.get(key);
  if (existing) {
    screentoneTileCache.delete(key);
    screentoneTileCache.set(key, existing);
    return existing;
  }

  const tile = document.createElement('canvas');
  tile.width = 10;
  tile.height = 10;
  const tctx = tile.getContext('2d')!;
  tctx.fillStyle = color;
  tctx.beginPath();
  tctx.arc(2.5, 2.5, 1.75, 0, Math.PI * 2);
  tctx.arc(7.5, 7.5, 1.75, 0, Math.PI * 2);
  tctx.fill();

  while (screentoneTileCache.size >= MAX_SCREENTONE_TILES) {
    const oldestKey = screentoneTileCache.keys().next().value;
    if (oldestKey === undefined) break;
    const evicted = screentoneTileCache.get(oldestKey);
    screentoneTileCache.delete(oldestKey);
    if (evicted) {
      evicted.width = 0;
      evicted.height = 0;
    }
  }
  screentoneTileCache.set(key, tile);
  return tile;
}

/** Screen-locked Manga Halftone Screentone pattern in the active ink color (zero-GC LRU + WeakMap cache) */
export function getScreentonePattern(
  ctx: CanvasRenderingContext2D,
  color: string
): CanvasPattern | null {
  const key = color.toLowerCase();
  let ctxPatterns = screentonePatternByCtx.get(ctx);
  if (ctxPatterns && ctxPatterns.has(key)) {
    return ctxPatterns.get(key) ?? null;
  }

  const tile = getScreentoneTile(key, color);
  const pattern = ctx.createPattern(tile, 'repeat');
  if (!ctxPatterns) {
    ctxPatterns = new Map();
    screentonePatternByCtx.set(ctx, ctxPatterns);
  } else if (ctxPatterns.size >= MAX_SCREENTONE_TILES) {
    const oldest = ctxPatterns.keys().next().value;
    if (oldest !== undefined) ctxPatterns.delete(oldest);
  }
  ctxPatterns.set(key, pattern);
  return pattern;
}

function drawPaperSurfaceImmediate(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  baseColor: string,
  paperStyle: PaperStyleId
): void {
  ctx.fillStyle = baseColor;
  ctx.fillRect(0, 0, width, height);

  if (paperStyle === 'grid') {
    ctx.save();
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.14)';
    ctx.lineWidth = 1;
    const step = 32;
    ctx.beginPath();
    for (let x = step; x < width; x += step) {
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
    }
    for (let y = step; y < height; y += step) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(width, y + 0.5);
    }
    ctx.stroke();
    ctx.restore();
  } else if (paperStyle === 'lined') {
    ctx.save();
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.16)';
    ctx.lineWidth = 1;
    const step = 38;
    ctx.beginPath();
    for (let y = step * 2; y < height; y += step) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(width, y + 0.5);
    }
    ctx.stroke();
    ctx.strokeStyle = 'rgba(229, 77, 46, 0.28)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(width * 0.1 + 0.5, 0);
    ctx.lineTo(width * 0.1 + 0.5, height);
    ctx.stroke();
    ctx.restore();
  } else if (paperStyle === 'acme12') {
    ctx.save();
    const cx = width / 2;
    const cy = height / 2;
    ctx.strokeStyle = 'rgba(37, 99, 235, 0.17)';
    ctx.lineWidth = 1;
    const cols = 12;
    const rows = 12;
    const stepX = width / cols;
    const stepY = height / rows;
    ctx.beginPath();
    for (let c = 1; c < cols; c++) {
      ctx.moveTo(c * stepX, 0);
      ctx.lineTo(c * stepX, height);
    }
    for (let r = 1; r < rows; r++) {
      ctx.moveTo(0, r * stepY);
      ctx.lineTo(width, r * stepY);
    }
    ctx.stroke();
    ctx.strokeStyle = 'rgba(229, 77, 46, 0.24)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, height);
    ctx.moveTo(0, cy);
    ctx.lineTo(width, cy);
    ctx.stroke();
    ctx.strokeRect(stepX, stepY, width - stepX * 2, height - stepY * 2);
    ctx.restore();
  } else if (paperStyle === 'kraft') {
    ctx.save();
    ctx.fillStyle = 'rgba(84, 58, 34, 0.08)';
    for (let i = 0; i < 60; i++) {
      const x = (i * 197) % width;
      const y = (i * 313) % height;
      ctx.fillRect(x, y, 4, 1.5);
    }
    ctx.restore();
  }
}

function getCachedPaperSurfaceCanvas(
  width: number,
  height: number,
  baseColor: string,
  paperStyle: PaperStyleId
): HTMLCanvasElement | null {
  if (typeof document === 'undefined' || width <= 0 || height <= 0 || width > 4096 || height > 4096) {
    return null;
  }
  const key = `${width}x${height}:${paperStyle}:${baseColor.toLowerCase()}`;
  const cached = paperSurfaceCache.get(key);
  if (cached) {
    paperSurfaceCache.delete(key);
    paperSurfaceCache.set(key, cached);
    return cached;
  }

  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const pctx = c.getContext('2d', { alpha: false });
  if (!pctx) return null;
  drawPaperSurfaceImmediate(pctx, width, height, baseColor, paperStyle);

  while (paperSurfaceCache.size >= MAX_PAPER_SURFACE_CACHE) {
    const oldestKey = paperSurfaceCache.keys().next().value;
    if (oldestKey === undefined) break;
    const evicted = paperSurfaceCache.get(oldestKey);
    paperSurfaceCache.delete(oldestKey);
    if (evicted) {
      evicted.width = 0;
      evicted.height = 0;
    }
  }
  paperSurfaceCache.set(key, c);
  return c;
}

/**
 * Draws authentic physical animation paper surfaces (Bristol, Grid, Lined, Kraft, ACME 12-Field)
 * directly onto the canvas background before cel layers, caching ruled/textured surfaces zero-GC.
 */
export function renderPaperSurface(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  paperColor: string,
  paperStyle: PaperStyleId = 'bristol',
  lightboxDim = 1
): void {
  const baseColor = paperStyle === 'kraft' ? '#D9C29C' : paperColor;

  if (paperStyle === 'bristol') {
    ctx.fillStyle = baseColor;
    ctx.fillRect(0, 0, width, height);
  } else {
    const cached = getCachedPaperSurfaceCanvas(width, height, baseColor, paperStyle);
    if (cached && typeof ctx.drawImage === 'function') {
      ctx.drawImage(cached, 0, 0);
    } else {
      drawPaperSurfaceImmediate(ctx, width, height, baseColor, paperStyle);
    }
  }

  if (lightboxDim < 0.99) {
    ctx.fillStyle = `rgba(24, 20, 16, ${(1 - lightboxDim) * 0.42})`;
    ctx.fillRect(0, 0, width, height);
  }
}

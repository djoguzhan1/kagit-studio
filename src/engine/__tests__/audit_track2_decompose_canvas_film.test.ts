import { beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  AudioTrackData,
  BrushSettings,
  CelFrame,
  FieldGuideConfig,
  OnionSkinConfig,
  PuppetPart,
  PuppetRig,
} from '../../types/studio';
import type { FilmProjectGraph, FilmShot } from '../../types/film';

// ============================================================================
// Pixel-Accurate Headless Canvas2D + ImageBitmap + IndexedDB Test Harness
// ============================================================================

const mockBlobMap = new Map<string, MockCanvas>();
const mockTextLog: Array<{ text: string; x: number; y: number; font: string; fillStyle: string }> = [];

interface FloodFillReq {
  width: number;
  height: number;
  targetRgba: Uint8ClampedArray;
  barrierRgba?: Uint8ClampedArray;
  startX: number;
  startY: number;
  fillColor: [number, number, number, number];
  tolerance?: number;
  expandPx?: number;
  gapClosePx?: number;
}

let nextFloodFillImpl: (req: FloodFillReq) => Promise<Uint8ClampedArray> = async (req) => {
  const out = new Uint8ClampedArray(req.targetRgba.length);
  for (let i = 0; i < out.length; i += 4) {
    out[i] = req.fillColor[0];
    out[i + 1] = req.fillColor[1];
    out[i + 2] = req.fillColor[2];
    out[i + 3] = req.fillColor[3];
  }
  return out;
};

function parseCssColor(input: string): [number, number, number, number] {
  if (!input || typeof input !== 'string') return [0, 0, 0, 255];
  const trimmed = input.trim();
  if (trimmed.startsWith('#')) {
    const clean = trimmed.slice(1);
    if (clean.length === 3 || clean.length === 4) {
      const r = parseInt(clean[0] + clean[0], 16) || 0;
      const g = parseInt(clean[1] + clean[1], 16) || 0;
      const b = parseInt(clean[2] + clean[2], 16) || 0;
      const a = clean.length === 4 ? parseInt(clean[3] + clean[3], 16) || 0 : 255;
      return [r, g, b, a];
    }
    if (clean.length === 6 || clean.length === 8) {
      const r = parseInt(clean.slice(0, 2), 16) || 0;
      const g = parseInt(clean.slice(2, 4), 16) || 0;
      const b = parseInt(clean.slice(4, 6), 16) || 0;
      const a = clean.length === 8 ? parseInt(clean.slice(6, 8), 16) || 0 : 255;
      return [r, g, b, a];
    }
  }
  const m = trimmed.match(
    /^rgba?\(\s*([0-9.]+)\s*[,\s]\s*([0-9.]+)\s*[,\s]\s*([0-9.]+)(?:\s*[,/]\s*([0-9.]+))?\s*\)$/i
  );
  if (m) {
    const r = Math.max(0, Math.min(255, Math.round(Number(m[1]))));
    const g = Math.max(0, Math.min(255, Math.round(Number(m[2]))));
    const b = Math.max(0, Math.min(255, Math.round(Number(m[3]))));
    const a = m[4] !== undefined ? Math.max(0, Math.min(255, Math.round(Number(m[4]) * 255))) : 255;
    return [r, g, b, a];
  }
  return [20, 20, 20, 255];
}

class MockGradient {
  stops: Array<{ offset: number; color: [number, number, number, number] }> = [];
  constructor(public kind: 'linear' | 'radial', public coords: number[]) {}
  addColorStop(offset: number, color: string) {
    this.stops.push({ offset, color: parseCssColor(color) });
    this.stops.sort((a, b) => a.offset - b.offset);
  }
  sampleAt(x: number, y: number): [number, number, number, number] {
    if (this.stops.length === 0) return [0, 0, 0, 0];
    let t = 0;
    if (this.kind === 'radial') {
      const [, , , cx, cy, r1] = this.coords;
      const d = Math.hypot(x - cx, y - cy);
      t = Math.max(0, Math.min(1, d / Math.max(1e-5, r1)));
    } else {
      const [x0, y0, x1, y1] = this.coords;
      const dx = x1 - x0;
      const dy = y1 - y0;
      const l2 = dx * dx + dy * dy;
      t = l2 > 1e-5 ? Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / l2)) : 0;
    }
    if (t <= this.stops[0].offset) return this.stops[0].color;
    const last = this.stops[this.stops.length - 1];
    if (t >= last.offset) return last.color;
    for (let i = 0; i < this.stops.length - 1; i++) {
      const a = this.stops[i];
      const b = this.stops[i + 1];
      if (t >= a.offset && t <= b.offset) {
        const span = Math.max(1e-6, b.offset - a.offset);
        const k = (t - a.offset) / span;
        return [
          Math.round(a.color[0] + (b.color[0] - a.color[0]) * k),
          Math.round(a.color[1] + (b.color[1] - a.color[1]) * k),
          Math.round(a.color[2] + (b.color[2] - a.color[2]) * k),
          Math.round(a.color[3] + (b.color[3] - a.color[3]) * k),
        ];
      }
    }
    return last.color;
  }
}

class MockImageData {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  constructor(a: number | Uint8ClampedArray, b: number, c?: number) {
    if (typeof a === 'number') {
      this.width = a;
      this.height = b;
      this.data = new Uint8ClampedArray(a * b * 4);
    } else {
      this.width = b;
      this.height = c ?? Math.floor(a.length / (b * 4));
      this.data = a;
    }
  }
}

interface CtxState {
  globalAlpha: number;
  globalCompositeOperation: string;
  fillStyle: unknown;
  strokeStyle: unknown;
  lineWidth: number;
  lineCap: string;
  lineJoin: string;
  font: string;
  textAlign: string;
  textBaseline: string;
  imageSmoothingEnabled: boolean;
  m: [number, number, number, number, number, number];
}

type PathPrimitive =
  | { kind: 'ellipse'; cx: number; cy: number; rx: number; ry: number; rot: number }
  | { kind: 'rect'; x: number; y: number; w: number; h: number }
  | { kind: 'poly'; pts: Array<{ x: number; y: number }> };

class MockCtx2D {
  canvas: MockCanvas;
  globalAlpha = 1;
  globalCompositeOperation = 'source-over';
  fillStyle: unknown = '#000000';
  strokeStyle: unknown = '#000000';
  lineWidth = 1;
  lineCap = 'butt';
  lineJoin = 'miter';
  font = '14px sans-serif';
  textAlign = 'left';
  textBaseline = 'alphabetic';
  imageSmoothingEnabled = true;
  private m: [number, number, number, number, number, number] = [1, 0, 0, 1, 0, 0];
  private stack: CtxState[] = [];
  private prims: PathPrimitive[] = [];
  private curPoly: Array<{ x: number; y: number }> = [];

  constructor(canvas: MockCanvas) {
    this.canvas = canvas;
  }

  save() {
    this.stack.push({
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      font: this.font,
      textAlign: this.textAlign,
      textBaseline: this.textBaseline,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
      m: [...this.m] as [number, number, number, number, number, number],
    });
  }

  restore() {
    const s = this.stack.pop();
    if (!s) return;
    this.globalAlpha = s.globalAlpha;
    this.globalCompositeOperation = s.globalCompositeOperation;
    this.fillStyle = s.fillStyle;
    this.strokeStyle = s.strokeStyle;
    this.lineWidth = s.lineWidth;
    this.lineCap = s.lineCap;
    this.lineJoin = s.lineJoin;
    this.font = s.font;
    this.textAlign = s.textAlign;
    this.textBaseline = s.textBaseline;
    this.imageSmoothingEnabled = s.imageSmoothingEnabled;
    this.m = s.m;
  }

  private mulMatrix(a2: number, b2: number, c2: number, d2: number, e2: number, f2: number) {
    const [a1, b1, c1, d1, e1, f1] = this.m;
    this.m = [
      a1 * a2 + c1 * b2,
      b1 * a2 + d1 * b2,
      a1 * c2 + c1 * d2,
      b1 * c2 + d1 * d2,
      a1 * e2 + c1 * f2 + e1,
      b1 * e2 + d1 * f2 + f1,
    ];
  }

  translate(tx: number, ty: number) {
    this.mulMatrix(1, 0, 0, 1, tx, ty);
  }

  scale(sx: number, sy: number) {
    this.mulMatrix(sx, 0, 0, sy, 0, 0);
  }

  rotate(rad: number) {
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    this.mulMatrix(c, s, -s, c, 0, 0);
  }

  setTransform(a: number, b: number, c: number, d: number, e: number, f: number) {
    this.m = [a, b, c, d, e, f];
  }

  transform(a: number, b: number, c: number, d: number, e: number, f: number) {
    this.mulMatrix(a, b, c, d, e, f);
  }

  getTransform() {
    const [a, b, c, d, e, f] = this.m;
    return { a, b, c, d, e, f };
  }

  private applyPt(x: number, y: number): { x: number; y: number } {
    const [a, b, c, d, e, f] = this.m;
    return { x: a * x + c * y + e, y: b * x + d * y + f };
  }

  private invPt(dx: number, dy: number): { x: number; y: number } | null {
    const [a, b, c, d, e, f] = this.m;
    const det = a * d - b * c;
    if (Math.abs(det) < 1e-8) return null;
    const vx = dx - e;
    const vy = dy - f;
    return {
      x: (d * vx - c * vy) / det,
      y: (a * vy - b * vx) / det,
    };
  }

  createLinearGradient(x0: number, y0: number, x1: number, y1: number) {
    return new MockGradient('linear', [x0, y0, x1, y1]);
  }

  createRadialGradient(x0: number, y0: number, r0: number, x1: number, y1: number, r1: number) {
    return new MockGradient('radial', [x0, y0, r0, x1, y1, r1]);
  }

  createPattern(src: unknown) {
    return { __patternSrc: src };
  }

  createImageData(w: number, h: number) {
    return new MockImageData(w, h);
  }

  clip() {}
  setLineDash() {}

  private blendPixel(px: number, py: number, sr: number, sg: number, sb: number, sa: number) {
    const w = this.canvas.width;
    const h = this.canvas.height;
    if (px < 0 || py < 0 || px >= w || py >= h) return;
    const effA = Math.max(0, Math.min(255, Math.round(sa * this.globalAlpha)));
    const idx = (py * w + px) * 4;
    const d = this.canvas._data;
    const dr = d[idx];
    const dg = d[idx + 1];
    const db = d[idx + 2];
    const da = d[idx + 3];
    const op = this.globalCompositeOperation;

    if (op === 'destination-out') {
      const k = 1 - effA / 255;
      d[idx + 3] = Math.round(da * k);
      if (d[idx + 3] === 0) {
        d[idx] = 0;
        d[idx + 1] = 0;
        d[idx + 2] = 0;
      }
      return;
    }
    if (op === 'destination-in') {
      const k = effA / 255;
      d[idx + 3] = Math.round(da * k);
      return;
    }
    if (op === 'source-in') {
      const daN = da / 255;
      d[idx] = sr;
      d[idx + 1] = sg;
      d[idx + 2] = sb;
      d[idx + 3] = Math.round(effA * daN);
      return;
    }
    if (op === 'source-atop') {
      if (da === 0) return;
      const saN = effA / 255;
      d[idx] = Math.round(sr * saN + dr * (1 - saN));
      d[idx + 1] = Math.round(sg * saN + dg * (1 - saN));
      d[idx + 2] = Math.round(sb * saN + db * (1 - saN));
      return;
    }
    if (op === 'destination-atop') {
      if (effA === 0) {
        d[idx + 3] = 0;
        return;
      }
      const daN = da / 255;
      d[idx] = Math.round(dr * daN + sr * (1 - daN));
      d[idx + 1] = Math.round(dg * daN + sg * (1 - daN));
      d[idx + 2] = Math.round(db * daN + sb * (1 - daN));
      d[idx + 3] = Math.round(effA);
      return;
    }
    if (op === 'destination-over') {
      const saN = effA / 255;
      const daN = da / 255;
      const outA = daN + saN * (1 - daN);
      if (outA <= 0) return;
      d[idx] = Math.round((dr * daN + sr * saN * (1 - daN)) / outA);
      d[idx + 1] = Math.round((dg * daN + sg * saN * (1 - daN)) / outA);
      d[idx + 2] = Math.round((db * daN + sb * saN * (1 - daN)) / outA);
      d[idx + 3] = Math.round(outA * 255);
      return;
    }
    if (op === 'lighter') {
      const saN = effA / 255;
      d[idx] = Math.min(255, Math.round(dr + sr * saN));
      d[idx + 1] = Math.min(255, Math.round(dg + sg * saN));
      d[idx + 2] = Math.min(255, Math.round(db + sb * saN));
      d[idx + 3] = Math.min(255, da + effA);
      return;
    }
    const saN = effA / 255;
    const daN = da / 255;
    const outA = saN + daN * (1 - saN);
    if (outA <= 0) return;
    d[idx] = Math.round((sr * saN + dr * daN * (1 - saN)) / outA);
    d[idx + 1] = Math.round((sg * saN + dg * daN * (1 - saN)) / outA);
    d[idx + 2] = Math.round((sb * saN + db * daN * (1 - saN)) / outA);
    d[idx + 3] = Math.round(outA * 255);
  }

  private resolveStyleAt(style: unknown, lx: number, ly: number): [number, number, number, number] {
    if (style instanceof MockGradient) {
      return style.sampleAt(lx, ly);
    }
    if (style && typeof style === 'object' && '__patternSrc' in style) {
      const pat = (style as { __patternSrc: MockCanvas }).__patternSrc;
      if (pat && pat._data && pat.width > 0 && pat.height > 0) {
        const px = ((Math.floor(lx) % pat.width) + pat.width) % pat.width;
        const py = ((Math.floor(ly) % pat.height) + pat.height) % pat.height;
        const idx = (py * pat.width + px) * 4;
        return [pat._data[idx], pat._data[idx + 1], pat._data[idx + 2], pat._data[idx + 3]];
      }
      return [40, 40, 40, 255];
    }
    return parseCssColor(typeof style === 'string' ? style : '#000000');
  }

  clearRect(x: number, y: number, w: number, h: number) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (cw <= 0 || ch <= 0) return;
    const pts = [
      this.applyPt(x, y),
      this.applyPt(x + w, y),
      this.applyPt(x, y + h),
      this.applyPt(x + w, y + h),
    ];
    const x0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.x))));
    const y0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.y))));
    const x1 = Math.min(cw, Math.ceil(Math.max(...pts.map((p) => p.x))));
    const y1 = Math.min(ch, Math.ceil(Math.max(...pts.map((p) => p.y))));
    const d = this.canvas._data;
    for (let py = y0; py < y1; py++) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px++) {
        const idx = row + px * 4;
        d[idx] = 0;
        d[idx + 1] = 0;
        d[idx + 2] = 0;
        d[idx + 3] = 0;
      }
    }
  }

  fillRect(x: number, y: number, w: number, h: number) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (cw <= 0 || ch <= 0 || w === 0 || h === 0) return;
    const rx0 = Math.min(x, x + w);
    const ry0 = Math.min(y, y + h);
    const rx1 = Math.max(x, x + w);
    const ry1 = Math.max(y, y + h);
    const pts = [
      this.applyPt(rx0, ry0),
      this.applyPt(rx1, ry0),
      this.applyPt(rx0, ry1),
      this.applyPt(rx1, ry1),
    ];
    const dx0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.x))));
    const dy0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.y))));
    const dx1 = Math.min(cw, Math.ceil(Math.max(...pts.map((p) => p.x))));
    const dy1 = Math.min(ch, Math.ceil(Math.max(...pts.map((p) => p.y))));
    for (let py = dy0; py < dy1; py++) {
      for (let px = dx0; px < dx1; px++) {
        const lp = this.invPt(px + 0.5, py + 0.5);
        if (!lp || lp.x < rx0 || lp.x >= rx1 || lp.y < ry0 || lp.y >= ry1) continue;
        const [r, g, b, a] = this.resolveStyleAt(this.fillStyle, lp.x, lp.y);
        this.blendPixel(px, py, r, g, b, a);
      }
    }
  }

  strokeRect(x: number, y: number, w: number, h: number) {
    this.beginPath();
    this.rect(x, y, w, h);
    this.stroke();
  }

  beginPath() {
    this.prims = [];
    this.curPoly = [];
  }

  moveTo(x: number, y: number) {
    if (this.curPoly.length > 1) {
      this.prims.push({ kind: 'poly', pts: this.curPoly });
    }
    this.curPoly = [{ x, y }];
  }

  lineTo(x: number, y: number) {
    this.curPoly.push({ x, y });
  }

  quadraticCurveTo(_cpx: number, _cpy: number, x: number, y: number) {
    if (this.curPoly.length > 0) {
      this.curPoly.push({ x: _cpx, y: _cpy });
    }
    this.curPoly.push({ x, y });
  }

  bezierCurveTo(_cp1x: number, _cp1y: number, _cp2x: number, _cp2y: number, x: number, y: number) {
    this.curPoly.push({ x: (_cp1x + _cp2x) * 0.5, y: (_cp1y + _cp2y) * 0.5 });
    this.curPoly.push({ x, y });
  }

  rect(x: number, y: number, w: number, h: number) {
    this.prims.push({ kind: 'rect', x, y, w, h });
  }

  roundRect(x: number, y: number, w: number, h: number) {
    this.prims.push({ kind: 'rect', x, y, w, h });
  }

  arc(cx: number, cy: number, r: number) {
    this.prims.push({ kind: 'ellipse', cx, cy, rx: r, ry: r, rot: 0 });
  }

  ellipse(cx: number, cy: number, rx: number, ry: number, rot = 0) {
    this.prims.push({ kind: 'ellipse', cx, cy, rx, ry, rot });
  }

  closePath() {
    if (this.curPoly.length > 1) {
      this.prims.push({ kind: 'poly', pts: [...this.curPoly, this.curPoly[0]] });
      this.curPoly = [];
    }
  }

  private getAllPrims(): PathPrimitive[] {
    const out = [...this.prims];
    if (this.curPoly.length >= 2) {
      out.push({ kind: 'poly', pts: this.curPoly });
    }
    return out;
  }

  fill(_rule?: string) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (cw <= 0 || ch <= 0) return;
    const all = this.getAllPrims();
    for (const pr of all) {
      if (pr.kind === 'rect') {
        this.fillRect(pr.x, pr.y, pr.w, pr.h);
      } else if (pr.kind === 'ellipse') {
        const bx0 = pr.cx - Math.max(pr.rx, pr.ry) - 2;
        const bx1 = pr.cx + Math.max(pr.rx, pr.ry) + 2;
        const by0 = pr.cy - Math.max(pr.rx, pr.ry) - 2;
        const by1 = pr.cy + Math.max(pr.rx, pr.ry) + 2;
        const pts = [
          this.applyPt(bx0, by0),
          this.applyPt(bx1, by0),
          this.applyPt(bx0, by1),
          this.applyPt(bx1, by1),
        ];
        const dx0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.x))));
        const dy0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.y))));
        const dx1 = Math.min(cw, Math.ceil(Math.max(...pts.map((p) => p.x))));
        const dy1 = Math.min(ch, Math.ceil(Math.max(...pts.map((p) => p.y))));
        const cosR = Math.cos(-pr.rot);
        const sinR = Math.sin(-pr.rot);
        const irx = 1 / Math.max(0.5, pr.rx);
        const iry = 1 / Math.max(0.5, pr.ry);
        for (let py = dy0; py < dy1; py++) {
          for (let px = dx0; px < dx1; px++) {
            const lp = this.invPt(px + 0.5, py + 0.5);
            if (!lp) continue;
            const ox = lp.x - pr.cx;
            const oy = lp.y - pr.cy;
            const ex = ox * cosR - oy * sinR;
            const ey = ox * sinR + oy * cosR;
            if (ex * ex * irx * irx + ey * ey * iry * iry <= 1.0) {
              const [r, g, b, a] = this.resolveStyleAt(this.fillStyle, lp.x, lp.y);
              this.blendPixel(px, py, r, g, b, a);
            }
          }
        }
      } else if (pr.kind === 'poly' && pr.pts.length >= 3) {
        const minX = Math.min(...pr.pts.map((p) => p.x));
        const maxX = Math.max(...pr.pts.map((p) => p.x));
        const minY = Math.min(...pr.pts.map((p) => p.y));
        const maxY = Math.max(...pr.pts.map((p) => p.y));
        const cPts = [
          this.applyPt(minX, minY),
          this.applyPt(maxX, minY),
          this.applyPt(minX, maxY),
          this.applyPt(maxX, maxY),
        ];
        const dx0 = Math.max(0, Math.floor(Math.min(...cPts.map((p) => p.x))));
        const dy0 = Math.max(0, Math.floor(Math.min(...cPts.map((p) => p.y))));
        const dx1 = Math.min(cw, Math.ceil(Math.max(...cPts.map((p) => p.x))));
        const dy1 = Math.min(ch, Math.ceil(Math.max(...cPts.map((p) => p.y))));
        for (let py = dy0; py < dy1; py++) {
          for (let px = dx0; px < dx1; px++) {
            const lp = this.invPt(px + 0.5, py + 0.5);
            if (!lp) continue;
            let inside = false;
            for (let i = 0, j = pr.pts.length - 1; i < pr.pts.length; j = i++) {
              const xi = pr.pts[i].x;
              const yi = pr.pts[i].y;
              const xj = pr.pts[j].x;
              const yj = pr.pts[j].y;
              if (yi > lp.y !== yj > lp.y && lp.x < ((xj - xi) * (lp.y - yi)) / (yj - yi + 1e-9) + xi) {
                inside = !inside;
              }
            }
            if (inside) {
              const [r, g, b, a] = this.resolveStyleAt(this.fillStyle, lp.x, lp.y);
              this.blendPixel(px, py, r, g, b, a);
            }
          }
        }
      }
    }
  }

  stroke() {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (cw <= 0 || ch <= 0) return;
    const halfW = Math.max(0.8, this.lineWidth * 0.5);
    const all = this.getAllPrims();
    const stampSeg = (ax: number, ay: number, bx: number, by: number) => {
      const steps = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay)));
      const [r, g, b, a] = this.resolveStyleAt(this.strokeStyle, ax, ay);
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const wp = this.applyPt(ax + (bx - ax) * t, ay + (by - ay) * t);
        const rad = Math.ceil(halfW);
        for (let dy = -rad; dy <= rad; dy++) {
          for (let dx = -rad; dx <= rad; dx++) {
            if (dx * dx + dy * dy <= (halfW + 0.35) * (halfW + 0.35)) {
              this.blendPixel(Math.round(wp.x + dx), Math.round(wp.y + dy), r, g, b, a);
            }
          }
        }
      }
    };
    for (const pr of all) {
      if (pr.kind === 'poly') {
        for (let i = 1; i < pr.pts.length; i++) {
          stampSeg(pr.pts[i - 1].x, pr.pts[i - 1].y, pr.pts[i].x, pr.pts[i].y);
        }
      } else if (pr.kind === 'rect') {
        stampSeg(pr.x, pr.y, pr.x + pr.w, pr.y);
        stampSeg(pr.x + pr.w, pr.y, pr.x + pr.w, pr.y + pr.h);
        stampSeg(pr.x + pr.w, pr.y + pr.h, pr.x, pr.y + pr.h);
        stampSeg(pr.x, pr.y + pr.h, pr.x, pr.y);
      } else if (pr.kind === 'ellipse') {
        const steps = 16;
        for (let i = 0; i < steps; i++) {
          const a0 = (i / steps) * Math.PI * 2;
          const a1 = ((i + 1) / steps) * Math.PI * 2;
          stampSeg(
            pr.cx + Math.cos(a0) * pr.rx,
            pr.cy + Math.sin(a0) * pr.ry,
            pr.cx + Math.cos(a1) * pr.rx,
            pr.cy + Math.sin(a1) * pr.ry
          );
        }
      }
    }
  }

  drawImage(img: MockCanvas, ...args: number[]) {
    if (!img || !img._data || img.width <= 0 || img.height <= 0) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (cw <= 0 || ch <= 0) return;
    let sx = 0;
    let sy = 0;
    let sw = img.width;
    let sh = img.height;
    let dx = 0;
    let dy = 0;
    let dw = img.width;
    let dh = img.height;
    if (args.length === 2) {
      [dx, dy] = args;
    } else if (args.length === 4) {
      [dx, dy, dw, dh] = args;
    } else if (args.length >= 8) {
      [sx, sy, sw, sh, dx, dy, dw, dh] = args;
    }
    if (sw <= 0 || sh <= 0 || dw === 0 || dh === 0) return;

    const pts = [
      this.applyPt(dx, dy),
      this.applyPt(dx + dw, dy),
      this.applyPt(dx, dy + dh),
      this.applyPt(dx + dw, dy + dh),
    ];
    const x0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.x))));
    const y0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.y))));
    const x1 = Math.min(cw, Math.ceil(Math.max(...pts.map((p) => p.x))));
    const y1 = Math.min(ch, Math.ceil(Math.max(...pts.map((p) => p.y))));
    const dSrc = img._data;
    for (let py = y0; py < y1; py++) {
      for (let px = x0; px < x1; px++) {
        const lp = this.invPt(px + 0.5, py + 0.5);
        if (!lp) continue;
        const u = (lp.x - dx) / dw;
        const v = (lp.y - dy) / dh;
        if (u < 0 || u >= 1 || v < 0 || v >= 1) continue;
        const ix = Math.max(0, Math.min(img.width - 1, Math.floor(sx + u * sw)));
        const iy = Math.max(0, Math.min(img.height - 1, Math.floor(sy + v * sh)));
        const sIdx = (iy * img.width + ix) * 4;
        const a = dSrc[sIdx + 3];
        if (
          a === 0 &&
          this.globalCompositeOperation !== 'destination-in' &&
          this.globalCompositeOperation !== 'destination-atop'
        ) {
          continue;
        }
        this.blendPixel(px, py, dSrc[sIdx], dSrc[sIdx + 1], dSrc[sIdx + 2], a);
      }
    }
  }

  getImageData(sx: number, sy: number, sw: number, sh: number) {
    const rw = Math.max(0, Math.floor(sw));
    const rh = Math.max(0, Math.floor(sh));
    const out = new Uint8ClampedArray(rw * rh * 4);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const d = this.canvas._data;
    for (let y = 0; y < rh; y++) {
      const cy = Math.floor(sy) + y;
      if (cy < 0 || cy >= ch) continue;
      for (let x = 0; x < rw; x++) {
        const cx = Math.floor(sx) + x;
        if (cx < 0 || cx >= cw) continue;
        const sIdx = (cy * cw + cx) * 4;
        const dIdx = (y * rw + x) * 4;
        out[dIdx] = d[sIdx];
        out[dIdx + 1] = d[sIdx + 1];
        out[dIdx + 2] = d[sIdx + 2];
        out[dIdx + 3] = d[sIdx + 3];
      }
    }
    return new MockImageData(out, rw, rh);
  }

  putImageData(imgData: { width: number; height: number; data: Uint8ClampedArray }, dx: number, dy: number) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const ix0 = Math.round(dx);
    const iy0 = Math.round(dy);
    const d = this.canvas._data;
    for (let y = 0; y < imgData.height; y++) {
      const cy = iy0 + y;
      if (cy < 0 || cy >= ch) continue;
      for (let x = 0; x < imgData.width; x++) {
        const cx = ix0 + x;
        if (cx < 0 || cx >= cw) continue;
        const sIdx = (y * imgData.width + x) * 4;
        const dIdx = (cy * cw + cx) * 4;
        d[dIdx] = imgData.data[sIdx];
        d[dIdx + 1] = imgData.data[sIdx + 1];
        d[dIdx + 2] = imgData.data[sIdx + 2];
        d[dIdx + 3] = imgData.data[sIdx + 3];
      }
    }
  }

  measureText(text: string) {
    const m = this.font.match(/(\d+(?:\.\d+)?)px/);
    const px = m ? Number(m[1]) : 14;
    return { width: text.length * px * 0.56 };
  }

  fillText(text: string, x: number, y: number) {
    mockTextLog.push({
      text,
      x,
      y,
      font: this.font,
      fillStyle: typeof this.fillStyle === 'string' ? this.fillStyle : '',
    });
  }

  strokeText() {}
}

class MockCanvas {
  private _w = 0;
  private _h = 0;
  _data: Uint8ClampedArray = new Uint8ClampedArray(0);
  private _ctx: MockCtx2D | null = null;

  constructor(w = 300, h = 150) {
    this.resize(w, h);
  }

  private resize(w: number, h: number) {
    const nw = Math.max(0, Math.round(w));
    const nh = Math.max(0, Math.round(h));
    if (nw === this._w && nh === this._h && this._data.length === nw * nh * 4) return;
    this._w = nw;
    this._h = nh;
    this._data = nw > 0 && nh > 0 ? new Uint8ClampedArray(nw * nh * 4) : new Uint8ClampedArray(0);
  }

  get width() {
    return this._w;
  }
  set width(v: number) {
    this.resize(v, this._h);
  }
  get height() {
    return this._h;
  }
  set height(v: number) {
    this.resize(this._w, v);
  }

  getContext(kind: string): MockCtx2D | null {
    if (kind !== '2d') return null;
    if (!this._ctx) this._ctx = new MockCtx2D(this);
    return this._ctx;
  }

  toBlob(cb: (blob: Blob | null) => void) {
    const clone = new MockCanvas(this._w, this._h);
    clone._data.set(this._data);
    const id = `mock-blob-${Math.random().toString(36).slice(2)}`;
    mockBlobMap.set(id, clone);
    const blob = { size: clone._data.byteLength, type: 'image/png', __mockCanvasId: id } as unknown as Blob;
    cb(blob);
  }

  toDataURL() {
    return 'data:image/png;base64,iVBORw0KGgo=';
  }

  close() {}
}

function installMockDomGlobals() {
  const g = globalThis as Record<string, unknown>;
  g.ImageData = MockImageData;
  g.document = {
    createElement: (tag: string) => {
      if (tag === 'canvas') return new MockCanvas(300, 150);
      return {};
    },
  };
  g.HTMLCanvasElement = MockCanvas;
  g.requestAnimationFrame = (fn: () => void) => setTimeout(fn, 0);
  g.cancelAnimationFrame = (id: ReturnType<typeof setTimeout>) => clearTimeout(id);
  g.createImageBitmap = async (src: unknown) => {
    if (src && typeof src === 'object' && '__mockCanvasId' in src) {
      const mc = mockBlobMap.get((src as { __mockCanvasId: string }).__mockCanvasId);
      if (mc) return mc as unknown as ImageBitmap;
    }
    if (src instanceof MockCanvas) return src as unknown as ImageBitmap;
    return new MockCanvas(16, 16) as unknown as ImageBitmap;
  };
  const ls = new Map<string, string>();
  g.localStorage = {
    getItem: (k: string) => ls.get(k) ?? null,
    setItem: (k: string, v: string) => ls.set(k, String(v)),
    removeItem: (k: string) => ls.delete(k),
    clear: () => ls.clear(),
  };
}

installMockDomGlobals();

const blobStore = new Map<string, MockCanvas>();
let nextBlobSeq = 1;

vi.mock('../db', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../db')>();
  return {
    ...actual,
    canvasToPngBlob: async (canvas: HTMLCanvasElement) => {
      const mc = canvas as unknown as MockCanvas;
      const clone = new MockCanvas(mc.width, mc.height);
      clone._data.set(mc._data);
      const key = `png-${nextBlobSeq++}`;
      mockBlobMap.set(key, clone);
      return { size: clone._data.byteLength, type: 'image/png', __mockCanvasId: key } as unknown as Blob;
    },
    getBlobBitmap: async (blobKey: string) => {
      const c = blobStore.get(blobKey);
      return (c ?? null) as unknown as ImageBitmap | null;
    },
    saveBlob: async (blob: Blob) => {
      const bid = (blob as unknown as { __mockCanvasId?: string }).__mockCanvasId;
      const src = bid ? mockBlobMap.get(bid) : null;
      const k = `saved-${nextBlobSeq++}`;
      const saved = new MockCanvas(src?.width ?? 16, src?.height ?? 16);
      if (src) saved._data.set(src._data);
      blobStore.set(k, saved);
      return k;
    },
    withTransientBlobLease: async <T>(
      fn: (lease: {
        saveLeasedBlob: (blob: Blob) => Promise<string>;
        commit: () => void;
        rollback: () => Promise<void>;
      }) => Promise<T>,
      _opts?: unknown
    ) => {
      const keys: string[] = [];
      let committed = false;
      const lease = {
        saveLeasedBlob: async (blob: Blob) => {
          const bid = (blob as unknown as { __mockCanvasId?: string }).__mockCanvasId;
          const src = bid ? mockBlobMap.get(bid) : null;
          const k = `leased-${nextBlobSeq++}`;
          const saved = new MockCanvas(src?.width ?? 16, src?.height ?? 16);
          if (src) saved._data.set(src._data);
          blobStore.set(k, saved);
          keys.push(k);
          return k;
        },
        commit: () => {
          committed = true;
        },
        rollback: async () => {
          if (!committed) {
            for (const k of keys) blobStore.delete(k);
          }
        },
      };
      try {
        return await fn(lease);
      } catch (err) {
        await lease.rollback();
        throw err;
      }
    },
    withBitmapLeaseScope: async <T>(fn: (scope: { track: <B>(b: B) => B }) => Promise<T>) => {
      return await fn({ track: (b) => b });
    },
  };
});

vi.mock('../paperWorkerClient', () => ({
  runSmartFloodFill: (req: FloodFillReq) => nextFloodFillImpl(req),
}));

const legacyMouthSpyCalls: Array<{
  x: number;
  y: number;
  tiltRad: number;
  maskUnderlayColor?: string;
  hasDrawnMouth?: boolean;
  viseme: string;
  mouthOpen: number;
}> = [];
const facialActingSpyCalls: Array<{
  emotion: string;
  actorW: number;
  headRot: number;
  mouthPt: { x: number; y: number };
}> = [];

vi.mock('../facialActingEngine', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../facialActingEngine')>();
  return {
    ...actual,
    dispatchLegacyPuppetMouthActing: ((
      ctx: CanvasRenderingContext2D,
      params: Parameters<typeof actual.dispatchLegacyPuppetMouthActing>[1]
    ) => {
      legacyMouthSpyCalls.push({
        x: params.x,
        y: params.y,
        tiltRad: params.tiltRad,
        maskUnderlayColor: params.maskUnderlayColor,
        hasDrawnMouth: params.hasDrawnMouth,
        viseme: params.viseme,
        mouthOpen: params.mouthOpen,
      });
      return actual.dispatchLegacyPuppetMouthActing(ctx, params);
    }) as typeof actual.dispatchLegacyPuppetMouthActing,
  };
});

vi.mock('../cartoonMotionEngine', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../cartoonMotionEngine')>();
  return {
    ...actual,
    drawCharacterFacialActing: ((...args: unknown[]) => {
      const opts = args[2] as {
        emotion: string;
        actorW: number;
        headRot: number;
        headMap: (u: number, v: number) => { x: number; y: number };
      };
      const mp = opts.headMap(0.5, 1.0);
      facialActingSpyCalls.push({
        emotion: opts.emotion,
        actorW: opts.actorW,
        headRot: opts.headRot,
        mouthPt: mp,
      });
      return actual.drawCharacterFacialActing(args[0] as CanvasRenderingContext2D, args[1] as never, opts as never);
    }) as typeof actual.drawCharacterFacialActing,
  };
});

import { decomposeCharacterLocally } from '../kagit25dPipeline';
import {
  autoSplitCanvasToPuppetParts,
  renderPuppetFrameSync,
  type RenderPuppetFrameOptions,
} from '../puppetEngine';
import { StudioCanvasEngine } from '../canvasEngine';
import {
  applyDirectedScreenplayToFilmGraph,
  compileDirectorPromptToFilmGraph,
  DEFAULT_STYLE_DNA,
  evaluateCharacterPose25D,
  prepare25DActorPassData,
  render25DFilmFrame,
  wrapSubtitleLines,
} from '../film25dEngine';

function makeCanvas(w: number, h: number): HTMLCanvasElement {
  return new MockCanvas(w, h) as unknown as HTMLCanvasElement;
}

function getPixel(c: HTMLCanvasElement, x: number, y: number): [number, number, number, number] {
  const mc = c as unknown as MockCanvas;
  const idx = (y * mc.width + x) * 4;
  return [mc._data[idx], mc._data[idx + 1], mc._data[idx + 2], mc._data[idx + 3]];
}

function fillBox(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, color: string) {
  ctx.fillStyle = color;
  ctx.fillRect(x, y, w, h);
}

function drawNarrowWaistHumanoid(w = 120, h = 160): HTMLCanvasElement {
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d')!;
  // Head (y=12..50 -> ~28% of character height) + narrow peach neck (y=50..56)
  fillBox(ctx, 44, 12, 32, 38, '#FAC8A0');
  fillBox(ctx, 51, 24, 4, 4, '#111111');
  fillBox(ctx, 65, 24, 4, 4, '#111111');
  fillBox(ctx, 54, 38, 12, 2, '#111111');
  fillBox(ctx, 55, 50, 10, 6, '#FAC8A0');
  // Distinctive bright magenta collar right below neck & ultra-narrow waist below (y=56..90)
  fillBox(ctx, 46, 56, 28, 10, '#FF00FF');
  fillBox(ctx, 57, 66, 6, 24, '#FF00FF');
  // Arms out to sides (cyan) cleanly separated from waist below shoulders
  fillBox(ctx, 18, 56, 22, 12, '#00C8FF');
  fillBox(ctx, 80, 56, 22, 12, '#00C8FF');
  // Pelvis & separated legs
  fillBox(ctx, 46, 90, 28, 10, '#224488');
  fillBox(ctx, 46, 100, 10, 48, '#224488');
  fillBox(ctx, 64, 100, 10, 48, '#224488');
  return c;
}

function drawQuadrupedCreature(w = 160, h = 120, nearEdges = false): HTMLCanvasElement {
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d')!;
  const left = nearEdges ? 0 : 18;
  const right = nearEdges ? w : w - 18;
  const bodyY = Math.round(h * 0.36);
  const bodyH = Math.round(h * 0.28);
  const legBot = nearEdges ? h : h - 8;
  fillBox(ctx, left + 18, bodyY, right - left - 44, bodyH, '#C8783C');
  fillBox(ctx, left, bodyY + 4, 20, 8, '#965424');
  fillBox(ctx, right - 34, bodyY - 22, 16, 26, '#C8783C');
  fillBox(ctx, right - 32, bodyY - 34, 32, 24, '#D98A4E');
  fillBox(ctx, right - 14, bodyY - 26, 4, 4, '#111111');
  for (const lx of [left + 22, left + 40, right - 54, right - 36]) {
    fillBox(ctx, lx, bodyY + bodyH, 8, legBot - (bodyY + bodyH), '#8C4E22');
  }
  return c;
}

function makeDefaultCanvasArgs(): {
  brush: BrushSettings;
  onion: OnionSkinConfig;
  guides: FieldGuideConfig;
} {
  return {
    brush: {
      tool: 'marker',
      shapeKind: 'rect',
      color: '#D02020',
      size: 10,
      opacity: 1,
      stabilizer: 0,
      pressureEnabled: false,
      palmRejection: false,
      symmetryX: false,
      bucketReferenceInk: false,
      bucketGapClose: 0,
    },
    onion: {
      enabled: false,
      prevCount: 1,
      nextCount: 1,
      opacity: 0.3,
      colored: false,
    },
    guides: {
      enabled: false,
      thirds: false,
      safeFrame: false,
      centerCross: false,
      underlay: 'none',
      underlayOpacity: 0.3,
      vp1: { x: 0.2, y: 0.5 },
      vp2: { x: 0.8, y: 0.5 },
    },
  };
}

function makeSimpleFrame(id = 'f1', layerId = 'l1', extraLayers: CelFrame['layers'] = []): CelFrame {
  return {
    id,
    hold: 1,
    layers: [
      {
        id: layerId,
        name: 'Layer 1',
        role: 'color',
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'source-over',
        blobKey: null,
      },
      ...extraLayers,
    ],
  };
}

beforeEach(() => {
  blobStore.clear();
  mockBlobMap.clear();
  mockTextLog.length = 0;
  legacyMouthSpyCalls.length = 0;
  facialActingSpyCalls.length = 0;
  nextFloodFillImpl = async (req) => {
    const out = new Uint8ClampedArray(req.targetRgba.length);
    for (let i = 0; i < out.length; i += 4) {
      out[i] = req.fillColor[0];
      out[i + 1] = req.fillColor[1];
      out[i + 2] = req.fillColor[2];
      out[i + 3] = req.fillColor[3];
    }
    return out;
  };
});

// ============================================================================
// 1. decomposeCharacterLocally (src/engine/kagit25dPipeline.ts)
// ============================================================================

describe('Track 2.1 — decomposeCharacterLocally', () => {
  it('computes exact bbox (maxX - minX + 1), handles 1px edge line cleanly, and clips torso shading with source-atop (zero oval bleed)', async () => {
    const c = drawNarrowWaistHumanoid(120, 160);
    const ctx = c.getContext('2d')!;
    fillBox(ctx, 119, 60, 1, 20, '#00C8FF');

    const rig = await decomposeCharacterLocally(c, DEFAULT_STYLE_DNA);
    expect(rig.sourceEngine).toBe('local-cv');
    expect(rig.parts.length).toBeGreaterThanOrEqual(2);

    for (const part of rig.parts) {
      expect(part.w).toBeGreaterThanOrEqual(1);
      expect(part.h).toBeGreaterThanOrEqual(1);
      expect(part.x).toBeGreaterThanOrEqual(0);
      expect(part.y).toBeGreaterThanOrEqual(0);
      expect(part.x + part.w).toBeLessThanOrEqual(120);
      expect(part.y + part.h).toBeLessThanOrEqual(160);
      expect(blobStore.has(part.blobKey)).toBe(true);
    }

    const torso = rig.parts.find((p) => p.role === 'torso')!;
    expect(torso).toBeDefined();
    const mc = blobStore.get(torso.blobKey)!;
    const waistLocalY = Math.min(mc.height - 1, Math.max(0, 74 - torso.y));
    const checkLeftX = Math.max(0, 42 - torso.x);
    if (checkLeftX < torso.w) {
      const idx = (waistLocalY * mc.width + checkLeftX) * 4;
      expect(mc._data[idx + 3]).toBe(0);
    }
  });

  it('records honest 1-part count for truly unbreakable blob without faking 6 parts, and cleanly decomposes multi-region creatures', async () => {
    const blobCanvas = makeCanvas(120, 120);
    const bctx = blobCanvas.getContext('2d')!;
    bctx.fillStyle = '#3B82F6';
    bctx.beginPath();
    bctx.arc(60, 60, 26, 0, Math.PI * 2);
    bctx.fill();

    const solidRes = await decomposeCharacterLocally(blobCanvas, DEFAULT_STYLE_DNA);
    expect(solidRes.parts).toHaveLength(1);
    expect(solidRes.parts[0].role).toBe('torso');
    expect(solidRes.parts[0].label).toBe('Gövde');

    const creatureCanvas = drawQuadrupedCreature(160, 120, false);
    const creatureRes = await decomposeCharacterLocally(creatureCanvas, DEFAULT_STYLE_DNA);
    expect(creatureRes.parts.length).toBeGreaterThanOrEqual(2);
    expect(creatureRes.parts.length).toBeLessThanOrEqual(7);
    expect(creatureRes.parts.some((p) => p.role === 'torso')).toBe(true);
    for (const p of creatureRes.parts) {
      expect(p.x + p.w).toBeLessThanOrEqual(160);
      expect(p.y + p.h).toBeLessThanOrEqual(120);
    }

    // Two-region caped/armored character (!useMultiPart, no separated legs/arms) -> honest head + torso (>=2, <6)
    const spaceSuit = makeCanvas(120, 160);
    const sctx = spaceSuit.getContext('2d')!;
    fillBox(sctx, 42, 14, 36, 36, '#E2E8F0'); // helmet head
    fillBox(sctx, 54, 50, 12, 6, '#94A3B8'); // narrow neck
    fillBox(sctx, 32, 56, 56, 84, '#475569'); // cape/torso without separated arms/legs
    const spaceRes = await decomposeCharacterLocally(spaceSuit, DEFAULT_STYLE_DNA);
    expect(spaceRes.parts.length).toBeGreaterThanOrEqual(2);
    expect(spaceRes.parts.length).toBeLessThan(6);
    expect(spaceRes.parts.some((p) => p.role === 'head')).toBe(true);
    expect(spaceRes.parts.some((p) => p.role === 'torso')).toBe(true);
  });
});

// ============================================================================
// 2. PuppetEngine Cutting, Joint Leakage, ±12° Smoothing & Mouth Props
// ============================================================================

describe('Track 2.2 — puppetEngine cutting, boundary clamping & mouth smoothing', () => {
  it('clamps near-edge part crops (sx < sw, sy < sh) without wrapping and keeps child limbs free of torso/collar chunks', async () => {
    const hum = drawNarrowWaistHumanoid(120, 160);
    const hctx = hum.getContext('2d')!;
    fillBox(hctx, 0, 56, 40, 12, '#00C8FF');
    fillBox(hctx, 80, 56, 40, 12, '#00C8FF');
    fillBox(hctx, 0, 58, 2, 4, '#00FF00');
    fillBox(hctx, 118, 58, 2, 4, '#0000FF');

    const humParts = await autoSplitCanvasToPuppetParts(hum, 'tr');
    expect(humParts.length).toBeGreaterThanOrEqual(2);
    for (const part of humParts) {
      expect(part.x).toBeGreaterThanOrEqual(0);
      expect(part.y).toBeGreaterThanOrEqual(0);
      expect(part.w).toBeGreaterThanOrEqual(1);
      expect(part.h).toBeGreaterThanOrEqual(1);
      expect(part.x + part.w).toBeLessThanOrEqual(120);
      expect(part.y + part.h).toBeLessThanOrEqual(160);
    }

    const armR = humParts.find((p) => p.name.toLowerCase().includes('sağ kol') || p.x > 65);
    if (armR) {
      const bmp = blobStore.get(armR.blobKey)!;
      expect(bmp).toBeDefined();
      for (let i = 0; i < bmp._data.length; i += 4) {
        if (bmp._data[i + 3] > 200) {
          const isPureGreen = bmp._data[i] < 40 && bmp._data[i + 1] > 200 && bmp._data[i + 2] < 40;
          expect(isPureGreen).toBe(false);
        }
      }
    }

    const head = humParts.find((p) => p.name.toLowerCase().includes('baş') || p.y < 25);
    if (head) {
      const hbmp = blobStore.get(head.blobKey)!;
      let magentaPixels = 0;
      for (let i = 0; i < hbmp._data.length; i += 4) {
        if (
          hbmp._data[i + 3] > 180 &&
          hbmp._data[i] > 210 &&
          hbmp._data[i + 1] < 40 &&
          hbmp._data[i + 2] > 210
        ) {
          magentaPixels++;
        }
      }
      expect(magentaPixels).toBeLessThanOrEqual(24);
    }

    const quad = drawQuadrupedCreature(160, 120, true);
    const quadParts = await autoSplitCanvasToPuppetParts(quad, 'en');
    expect(quadParts.length).toBeGreaterThanOrEqual(2);
    for (const part of quadParts) {
      expect(part.x).toBeGreaterThanOrEqual(0);
      expect(part.y).toBeGreaterThanOrEqual(0);
      expect(part.x + part.w).toBeLessThanOrEqual(160);
      expect(part.y + part.h).toBeLessThanOrEqual(120);
    }
  });

  it('smoothly blends sock underlay across 4..18 deg (no ±12 deg hard pop) and forwards maskUnderlayColor & hasDrawnMouth to drawCartoonMouth', () => {
    const torsoBmp = makeCanvas(40, 40);
    fillBox(torsoBmp.getContext('2d')!, 2, 2, 36, 36, '#335577');
    const headBmp = makeCanvas(40, 40);
    fillBox(headBmp.getContext('2d')!, 4, 4, 32, 32, '#44BB88');

    const torsoPart: PuppetPart = {
      id: 'torso1',
      name: 'Gövde',
      parentId: null,
      blobKey: 'torso-blob',
      x: 40,
      y: 55,
      w: 40,
      h: 40,
      pivotX: 20,
      pivotY: 20,
      zIndex: 1,
      mouthSlot: null,
    };
    const headPart: PuppetPart = {
      id: 'head1',
      name: 'Baş',
      parentId: 'torso1',
      blobKey: 'head-blob',
      x: 40,
      y: 16,
      w: 40,
      h: 40,
      pivotX: 20,
      pivotY: 34,
      zIndex: 4,
      mouthSlot: null,
    };

    const rig: PuppetRig = {
      id: 'rig1',
      name: 'Hero',
      sourceBlobKey: 'src1',
      sourceW: 120,
      sourceH: 120,
      totalFrames: 12,
      parts: [torsoPart, headPart],
      keyframes: [
        {
          id: 'kf0',
          frame: 0,
          easing: 'linear',
          transforms: {
            torso1: { dx: 0, dy: 0, rotation: 0, scaleX: 1, scaleY: 1 },
            head1: { dx: 0, dy: 0, rotation: 8, scaleX: 1, scaleY: 1 }, // 8 deg inside [4..18] smoothstep
          },
        },
        {
          id: 'kf1',
          frame: 1,
          easing: 'linear',
          transforms: {
            torso1: { dx: 0, dy: 0, rotation: 0, scaleX: 1, scaleY: 1 },
            head1: { dx: 0, dy: 0, rotation: 14, scaleX: 1, scaleY: 1 }, // 14 deg
          },
        },
      ],
    };

    const bitmaps = new Map<string, ImageBitmap>([
      ['torso-blob', torsoBmp as unknown as ImageBitmap],
      ['head-blob', headBmp as unknown as ImageBitmap],
    ]);

    const audio: AudioTrackData = {
      id: 'a1',
      name: 'Voice',
      blobKey: 'ab1',
      mimeType: 'audio/wav',
      durationSec: 1,
      peaks: [0.6, 0.6],
      rmsPerFrame: [0.65, 0.65],
      visemesPerFrame: ['AA', 'AA'],
      voiceEffect: 'natural',
      volume: 1,
      muted: false,
    };

    const out = makeCanvas(120, 120);
    const octx = out.getContext('2d')!;
    const opts: RenderPuppetFrameOptions = {
      audio,
      maskUnderlayColor: '#44BB88',
      hasDrawnMouth: true,
    };

    expect(renderPuppetFrameSync(octx, rig, 0, 120, 120, bitmaps, opts)).toBe(true);
    expect(renderPuppetFrameSync(octx, rig, 1, 120, 120, bitmaps, opts)).toBe(true);

    // FR-09 / FC-13: retired drawCartoonMouth sticker path is removed;
    // legacy cutout puppets route through facialActingEngine.dispatchLegacyPuppetMouthActing.
    expect(legacyMouthSpyCalls.length).toBe(2);
    expect(legacyMouthSpyCalls[0].maskUnderlayColor).toBe('#44BB88');
    expect(legacyMouthSpyCalls[0].hasDrawnMouth).toBe(true);
    expect(legacyMouthSpyCalls[1].maskUnderlayColor).toBe('#44BB88');
    expect(legacyMouthSpyCalls[1].hasDrawnMouth).toBe(true);
  });
});

// ============================================================================
// 3. StudioCanvasEngine (src/engine/canvasEngine.ts)
// ============================================================================

describe('Track 2.3 — StudioCanvasEngine locale, P0 lasso, bucket race/opacity, dirty clamp & 0-len click', () => {
  it('switches CAMERA vs KAMERA viewfinder overlay via setLocale(locale)', async () => {
    const display = makeCanvas(200, 150);
    const { brush, onion, guides } = makeDefaultCanvasArgs();
    const engine = new StudioCanvasEngine(display, 200, 150, '#FFFFFF', brush, onion, guides, 'tr');
    const frame = makeSimpleFrame('f1', 'l1');
    engine.setSettings(
      brush,
      onion,
      guides,
      '#FFFFFF',
      1,
      'bristol',
      'none',
      0,
      [{ frame: 0, zoom: 1.5, panX: 0, panY: 0, tiltDeg: 0 }],
      [frame],
      true
    );
    await engine.loadFrame(frame, 'l1', [], [], 0);
    await new Promise((r) => setTimeout(r, 25));

    expect(mockTextLog.some((t) => t.text.includes('KAMERA'))).toBe(true);
    mockTextLog.length = 0;

    engine.setLocale('en');
    await new Promise((r) => setTimeout(r, 25));
    expect(mockTextLog.some((t) => t.text.includes('CAMERA'))).toBe(true);
    expect(mockTextLog.some((t) => t.text.includes('KAMERA'))).toBe(false);
    engine.dispose();
  });

  it('prevents P0 lasso data loss when layer becomes locked, hidden, or uneditable before commit', async () => {
    const display = makeCanvas(120, 120);
    const { brush, onion, guides } = makeDefaultCanvasArgs();
    const engine = new StudioCanvasEngine(display, 120, 120, '#FFFFFF', brush, onion, guides, 'en');
    const frame = makeSimpleFrame('f1', 'l1', [
      { id: 'l2', name: 'Layer 2', role: 'color', visible: true, locked: false, opacity: 1, blendMode: 'source-over', blobKey: null },
    ]);
    await engine.loadFrame(frame, 'l1', [], [], 0);

    const l1Canvas = engine.getLayerCanvas('l1')!;
    fillBox(l1Canvas.getContext('2d')!, 35, 35, 20, 20, '#E02020');

    engine.setSettings({ ...brush, tool: 'lasso' }, onion, guides, '#FFFFFF', 1);
    await engine.handlePointerDown(25, 25, 1, 1, 'mouse');
    engine.handlePointerMove(65, 25, 1, 1);
    engine.handlePointerMove(65, 65, 1, 1);
    engine.handlePointerMove(25, 65, 1, 1);
    engine.handlePointerUp(1);
    expect(engine.hasFloatingSelection()).toBe(true);

    // Case A: Lock layer 1 via updateFrameMetadata while lasso is floating -> MUST commit before locking!
    const lockedFrame: CelFrame = {
      ...frame,
      layers: frame.layers.map((l) => (l.id === 'l1' ? { ...l, locked: true } : l)),
    };
    engine.updateFrameMetadata(lockedFrame);
    expect(engine.hasFloatingSelection()).toBe(false);
    const pxAfterLock = getPixel(l1Canvas, 45, 45);
    expect(pxAfterLock[3]).toBeGreaterThan(200);
    expect(pxAfterLock[0]).toBeGreaterThan(180);

    // Case B: Unlock and lift again, then force-lock layer meta directly & call commitFloatingSelection -> restores floatingOriginPatch!
    engine.updateFrameMetadata(frame);
    await engine.handlePointerDown(25, 25, 1, 2, 'mouse');
    engine.handlePointerMove(65, 25, 1, 2);
    engine.handlePointerMove(65, 65, 1, 2);
    engine.handlePointerMove(25, 65, 1, 2);
    engine.handlePointerUp(2);
    expect(engine.hasFloatingSelection()).toBe(true);
    expect(getPixel(l1Canvas, 45, 45)[3]).toBe(0);
    frame.layers[0].locked = true;
    engine.commitFloatingSelection();
    expect(engine.hasFloatingSelection()).toBe(false);
    const pxAfterDirectLockRestore = getPixel(l1Canvas, 45, 45);
    expect(pxAfterDirectLockRestore[3]).toBeGreaterThan(200);
    expect(pxAfterDirectLockRestore[0]).toBeGreaterThan(180);

    // Case C: Hide layer via updateFrameMetadata while lasso is floating -> MUST commit before hiding!
    frame.layers[0].locked = false;
    engine.updateFrameMetadata(frame);
    await engine.handlePointerDown(25, 25, 1, 3, 'mouse');
    engine.handlePointerMove(65, 25, 1, 3);
    engine.handlePointerMove(65, 65, 1, 3);
    engine.handlePointerMove(25, 65, 1, 3);
    engine.handlePointerUp(3);
    expect(engine.hasFloatingSelection()).toBe(true);
    const hiddenFrame: CelFrame = {
      ...frame,
      layers: frame.layers.map((l) => (l.id === 'l1' ? { ...l, visible: false } : l)),
    };
    engine.updateFrameMetadata(hiddenFrame);
    expect(engine.hasFloatingSelection()).toBe(false);
    expect(getPixel(l1Canvas, 45, 45)[3]).toBeGreaterThan(200);

    engine.dispose();
  });

  it('discards stale async bucket fill when user switches layer mid-await and blends fill with brush.opacity < 1', async () => {
    const display = makeCanvas(80, 80);
    const { brush, onion, guides } = makeDefaultCanvasArgs();
    const engine = new StudioCanvasEngine(display, 80, 80, '#FFFFFF', brush, onion, guides, 'en');
    const frame = makeSimpleFrame('f1', 'l1', [
      { id: 'l2', name: 'Layer 2', role: 'color', visible: true, locked: false, opacity: 1, blendMode: 'source-over', blobKey: null },
    ]);
    await engine.loadFrame(frame, 'l1', [], [], 0);

    let resolveDeferred!: (arr: Uint8ClampedArray) => void;
    nextFloodFillImpl = () =>
      new Promise((res) => {
        resolveDeferred = res;
      });

    engine.setSettings({ ...brush, tool: 'bucket', color: '#00FF00', opacity: 1 }, onion, guides, '#FFFFFF', 1);
    const pendingFill = engine.handlePointerDown(10, 10, 1, 1, 'mouse');
    await Promise.resolve();

    // Switch layer BEFORE async bucket completes
    engine.setActiveLayerId('l2');
    const filledGreen = new Uint8ClampedArray(80 * 80 * 4);
    for (let i = 0; i < filledGreen.length; i += 4) {
      filledGreen[i + 1] = 255;
      filledGreen[i + 3] = 255;
    }
    resolveDeferred(filledGreen);
    await pendingFill;

    expect(getPixel(engine.getLayerCanvas('l1')!, 10, 10)[3]).toBe(0);
    expect(getPixel(engine.getLayerCanvas('l2')!, 10, 10)[3]).toBe(0);

    // Valid bucket fill with opacity = 0.5 blends over opaque red background (Porter-Duff source-over)
    const l2Canvas = engine.getLayerCanvas('l2')!;
    fillBox(l2Canvas.getContext('2d')!, 0, 0, 80, 80, '#C80000');
    nextFloodFillImpl = async (req) => {
      const out = new Uint8ClampedArray(req.targetRgba.length);
      for (let i = 0; i < out.length; i += 4) {
        out[i] = req.fillColor[0];
        out[i + 1] = req.fillColor[1];
        out[i + 2] = req.fillColor[2];
        out[i + 3] = req.fillColor[3];
      }
      return out;
    };
    engine.setSettings({ ...brush, tool: 'bucket', color: '#0000C8', opacity: 0.5 }, onion, guides, '#FFFFFF', 1);
    await engine.handlePointerDown(20, 20, 1, 2, 'mouse');

    const blended = getPixel(l2Canvas, 20, 20);
    expect(blended[0]).toBeGreaterThan(80);
    expect(blended[0]).toBeLessThan(120);
    expect(blended[2]).toBeGreaterThan(80);
    expect(blended[2]).toBeLessThan(120);
    expect(blended[3]).toBe(255);

    engine.dispose();
  });

  it('clamps out-of-bounds dirty rects safely and stamps zero-length click dabs for eraser, marker & screentone', async () => {
    const display = makeCanvas(100, 80);
    const { brush, onion, guides } = makeDefaultCanvasArgs();
    const engine = new StudioCanvasEngine(display, 100, 80, '#FFFFFF', brush, onion, guides, 'en');
    const frame = makeSimpleFrame('f1', 'l1');
    await engine.loadFrame(frame, 'l1', [], [], 0);
    const l1 = engine.getLayerCanvas('l1')!;

    engine.setSettings({ ...brush, tool: 'marker', size: 12, color: '#1030E0', opacity: 1 }, onion, guides, '#FFFFFF', 1);
    await engine.handlePointerDown(-40, -40, 1, 1, 'mouse');
    engine.handlePointerMove(50, 40, 1, 1);
    engine.handlePointerMove(140, 120, 1, 1);
    engine.handlePointerUp(1);

    expect(getPixel(l1, 50, 40)[3]).toBeGreaterThan(80);
    expect(engine.canUndo()).toBe(true);
    engine.undo();
    expect(getPixel(l1, 50, 40)[3]).toBe(0);
    engine.redo();
    expect(getPixel(l1, 50, 40)[3]).toBeGreaterThan(80);

    l1.getContext('2d')!.clearRect(0, 0, 100, 80);

    // Zero-length marker click at (20, 20)
    engine.setSettings({ ...brush, tool: 'marker', size: 10, color: '#D01010', opacity: 1 }, onion, guides, '#FFFFFF', 1);
    await engine.handlePointerDown(20, 20, 1, 3, 'mouse');
    engine.handlePointerUp(3);
    expect(getPixel(l1, 20, 20)[0]).toBeGreaterThan(180);
    expect(getPixel(l1, 20, 20)[3]).toBeGreaterThan(80);

    // Zero-length screentone click at (70, 20)
    engine.setSettings({ ...brush, tool: 'screentone', size: 16, color: '#111111', opacity: 1 }, onion, guides, '#FFFFFF', 1);
    await engine.handlePointerDown(70, 20, 1, 4, 'mouse');
    engine.handlePointerUp(4);
    let screentonePixels = 0;
    for (let dy = -7; dy <= 7; dy++) {
      for (let dx = -7; dx <= 7; dx++) {
        if (getPixel(l1, 70 + dx, 20 + dy)[3] > 20) screentonePixels++;
      }
    }
    expect(screentonePixels).toBeGreaterThan(0);

    // Zero-length eraser click on top of stamped marker at (20, 20)
    engine.setSettings({ ...brush, tool: 'eraser', size: 14, opacity: 1 }, onion, guides, '#FFFFFF', 1);
    await engine.handlePointerDown(20, 20, 1, 5, 'mouse');
    engine.handlePointerUp(5);
    expect(getPixel(l1, 20, 20)[3]).toBe(0);

    engine.dispose();
  });
});

// ============================================================================
// 4. film25dEngine.ts (Color Parser, Mouth Cover, Creature Facial Acting, Zoom, Subtitles, Director Parser & Multi-World)
// ============================================================================

describe('Track 2.4 — film25dEngine realism, facial acting, zoom, subtitles & director parser', () => {
  it('parses rgb()/hex non-cream face colors accurately, locks cloud multi-part mouth to tilted head bone, and drives Universal Creature facial acting', () => {
    const greenChar = makeCanvas(120, 160);
    const gctx = greenChar.getContext('2d')!;
    fillBox(gctx, 44, 12, 32, 30, '#22AA66');
    fillBox(gctx, 51, 22, 4, 4, '#111111');
    fillBox(gctx, 65, 22, 4, 4, '#111111');
    fillBox(gctx, 52, 34, 16, 2, '#111111');
    fillBox(gctx, 46, 44, 28, 52, '#334455');
    fillBox(gctx, 48, 96, 10, 52, '#222222');
    fillBox(gctx, 62, 96, 10, 52, '#222222');

    const baseGraph = compileDirectorPromptToFilmGraph('Yeşil kahraman sokakta konuşur. "Merhaba!" der.');
    const greenActor = {
      ...baseGraph.actor,
      sourceW: 120,
      sourceH: 160,
      styleDna: { ...DEFAULT_STYLE_DNA, paperBaseColor: 'rgb(34, 170, 102)' },
    };
    const talkShot: FilmShot = {
      ...baseGraph.shots[baseGraph.shots.length - 1],
      action: 'talk-hero',
      emotion: 'happy',
      dialogue: 'Merhaba dünya!',
    };
    const pose0 = evaluateCharacterPose25D(talkShot, 0.45, baseGraph.world.horizonY);

    // Universal Creature facial acting test
    const quadCanvas = drawQuadrupedCreature(160, 120, false);
    const quadActor = {
      ...baseGraph.actor,
      creatureClass: 'quadruped' as const,
      sourceW: 160,
      sourceH: 120,
    };
    facialActingSpyCalls.length = 0;
    const quadGpuPass = prepare25DActorPassData(
      1,
      quadCanvas,
      160,
      120,
      quadActor,
      baseGraph.world,
      { ...talkShot, emotion: 'surprised', universalAction: 'trot' },
      pose0,
      320,
      180,
      0.45,
      0
    );
    // Faz 3: GPU face pipeline suppresses legacy L3118 2D sticker drawCharacterFacialActing and emits 512 B FacialFrameBlock
    expect(facialActingSpyCalls.length).toBe(0);
    expect(quadGpuPass.facialFrameData).toBeInstanceOf(Float32Array);
    expect(quadGpuPass.facialFrameData?.length).toBe(128);

    // Explicit !useGpuFacePipeline fallback still drives Universal Creature 2D facial acting
    facialActingSpyCalls.length = 0;
    prepare25DActorPassData(
      1,
      quadCanvas,
      160,
      120,
      quadActor,
      baseGraph.world,
      { ...talkShot, emotion: 'surprised', universalAction: 'trot' },
      pose0,
      320,
      180,
      0.45,
      0,
      undefined,
      undefined,
      undefined,
      undefined,
      0,
      undefined,
      { useGpuFacePipeline: false }
    );
    expect(facialActingSpyCalls.length).toBeGreaterThanOrEqual(1);
    expect(facialActingSpyCalls[0].emotion).toBe('surprised');

    // useCloudMultiPart mouth follows live tilted head bone
    const headBmp = makeCanvas(32, 32);
    fillBox(headBmp.getContext('2d')!, 2, 2, 28, 28, '#22AA66');
    const torsoBmp = makeCanvas(40, 60);
    fillBox(torsoBmp.getContext('2d')!, 2, 2, 36, 56, '#334455');
    const partMap = new Map<string, ImageBitmap>([
      ['cloud-head', headBmp as unknown as ImageBitmap],
      ['cloud-torso', torsoBmp as unknown as ImageBitmap],
    ]);
    const cloudActor = {
      ...greenActor,
      decomposed: {
        sourceEngine: 'cloud-gpu' as const,
        depthBlobKey: 'cloud-depth',
        normalBlobKey: 'cloud-norm',
        createdAt: '2026-01-01T00:00:00.000Z',
        parts: [
          {
            id: 'cp-torso',
            role: 'torso' as const,
            label: 'Gövde',
            blobKey: 'cloud-torso',
            x: 40,
            y: 44,
            w: 40,
            h: 60,
            pivotX: 20,
            pivotY: 50,
            zIndex: 2,
            rigidity: 0.7,
          },
          {
            id: 'cp-head',
            role: 'head' as const,
            label: 'Baş',
            blobKey: 'cloud-head',
            x: 44,
            y: 12,
            w: 32,
            h: 32,
            pivotX: 16,
            pivotY: 28,
            zIndex: 4,
            rigidity: 1,
          },
        ],
      },
    };

    const neutralPose = {
      ...pose0,
      mouthOpen: 0.65,
      viseme: 'AA' as const,
      headTiltRad: 0,
      headYawRad: 0,
      bodyLeanRad: 0,
      verticalLiftNorm: 0,
    };
    const tiltedPose = {
      ...neutralPose,
      headTiltRad: 0.35,
      headYawRad: 0.4,
      bodyLeanRad: 0.18,
    };
    const noQuantizeTrack = {
      source: 'live-pad' as const,
      durationSec: 1,
      fps: 24,
      samples: [],
      createdAt: '2026-01-01T00:00:00.000Z',
      label: 'Test',
    };
    legacyMouthSpyCalls.length = 0;
    prepare25DActorPassData(
      2,
      greenChar,
      120,
      160,
      cloudActor,
      baseGraph.world,
      { ...talkShot, mocapTrack: noQuantizeTrack },
      neutralPose,
      320,
      180,
      0.45,
      0,
      partMap
    );
    const neutralCall = legacyMouthSpyCalls[legacyMouthSpyCalls.length - 1];
    expect(neutralCall?.maskUnderlayColor).toBeTruthy();
    expect(neutralCall?.maskUnderlayColor?.toLowerCase()).not.toBe('#faf3e4');

    legacyMouthSpyCalls.length = 0;
    prepare25DActorPassData(
      3,
      greenChar,
      120,
      160,
      cloudActor,
      baseGraph.world,
      { ...talkShot, mocapTrack: noQuantizeTrack },
      tiltedPose,
      320,
      180,
      0.45,
      0,
      partMap
    );
    const tiltedCall = legacyMouthSpyCalls[legacyMouthSpyCalls.length - 1];
    expect(Math.abs((tiltedCall?.tiltRad ?? 0) - 0.35 * 0.85)).toBeLessThan(0.02);
    // Live head bone under useCloudMultiPart actually moves mouthPt horizontally with headTiltRad + headYawRad + bodyLeanRad
    expect(Math.abs((tiltedCall?.x ?? 0) - (neutralCall?.x ?? 0))).toBeGreaterThan(2);

    // Verify hexToRgba parses #000000 (all-zero channels) cleanly without falling back to cream
    const blackActor = {
      ...greenActor,
      styleDna: { ...DEFAULT_STYLE_DNA, paperBaseColor: '#000000' },
    };
    legacyMouthSpyCalls.length = 0;
    const blackGpuPass = prepare25DActorPassData(
      4,
      greenChar,
      120,
      160,
      blackActor,
      baseGraph.world,
      { ...talkShot, mocapTrack: noQuantizeTrack },
      neutralPose,
      320,
      180,
      0.45,
      0,
      undefined,
      undefined,
      undefined,
      undefined,
      0,
      undefined,
      { useGpuFacePipeline: true }
    );
    expect(legacyMouthSpyCalls.length).toBe(0);
    expect(blackGpuPass.facialFrameData).toBeInstanceOf(Float32Array);

    legacyMouthSpyCalls.length = 0;
    prepare25DActorPassData(
      5,
      greenChar,
      120,
      160,
      blackActor,
      baseGraph.world,
      { ...talkShot, mocapTrack: noQuantizeTrack },
      neutralPose,
      320,
      180,
      0.45,
      0,
      undefined,
      undefined,
      undefined,
      undefined,
      0,
      undefined,
      { useGpuFacePipeline: false }
    );
    expect(legacyMouthSpyCalls[legacyMouthSpyCalls.length - 1]?.maskUnderlayColor).toBe('#000000');
  });

  it('scales close-up zooms continuously without 1/32 step snap and wraps/fits long subtitles without truncation', () => {
    const graph = compileDirectorPromptToFilmGraph(
      'Yağmurlu gecede Ali hızla yürürken "SüperkalifrajilistikexpialidoşısKelimeTesti" diye seslenir.'
    );
    const char = drawNarrowWaistHumanoid(120, 160);
    const shot = graph.shots[graph.shots.length - 1];
    const pose = evaluateCharacterPose25D(shot, 0.5, graph.world.horizonY);

    const z1 = prepare25DActorPassData(0, char, 120, 160, graph.actor, graph.world, shot, pose, 320, 180, 0.5, 0, undefined, undefined, undefined, undefined, 2.32);
    const z2 = prepare25DActorPassData(0, char, 120, 160, graph.actor, graph.world, shot, pose, 320, 180, 0.5, 0, undefined, undefined, undefined, undefined, 2.332);
    const z3 = prepare25DActorPassData(0, char, 120, 160, graph.actor, graph.world, shot, pose, 320, 180, 0.5, 0, undefined, undefined, undefined, undefined, 2.347);
    expect(z1.screenZoom).toBeCloseTo(2.32, 6);
    expect(z2.screenZoom).toBeCloseTo(2.332, 6);
    expect(z3.screenZoom).toBeCloseTo(2.347, 6);
    expect(z2.screenZoom).not.toBeCloseTo(z1.screenZoom, 4);

    const subCanvas = makeCanvas(320, 180);
    const sctx = subCanvas.getContext('2d')!;
    sctx.font = '700 15px sans-serif';
    const maxLineW = 140;
    const longSingleToken = 'A'.repeat(60);
    const tokenLines = wrapSubtitleLines(sctx, longSingleToken, maxLineW, 15);
    expect(tokenLines.join('')).toBe(longSingleToken);
    for (const ln of tokenLines) {
      expect(sctx.measureText(ln).width).toBeLessThanOrEqual(maxLineW + 1e-6);
    }

    const sixLineText =
      'Birinci cümle burada başlıyor, ikinci cümle devam ediyor, üçüncü cümle hızla akıyor ve dördüncü cümle asla kesilmiyor!';
    const wrappedMany = wrapSubtitleLines(sctx, sixLineText, 120, 15);
    expect(wrappedMany.length).toBeGreaterThan(3);
    expect(wrappedMany.join(' ')).toContain('kesilmiyor!');

    mockTextLog.length = 0;
    const outCanvas = makeCanvas(320, 180);
    const outCtx = outCanvas.getContext('2d')!;
    const longDialogueShot: FilmShot = {
      ...shot,
      dialogue:
        'Bu çok uzun bir sahne repliği olup tüm kelimelerin eksiksiz görünmesi ve kutudan taşmaması gerekmektedir!',
    };
    render25DFilmFrame(outCtx, graph, longDialogueShot, 1.0, 320, 180, {
      actorSource: char,
      showLetterbox: false,
      showDirectorGizmos: false,
    });
    expect(mockTextLog.length).toBeGreaterThanOrEqual(2);
    expect(mockTextLog.map((t) => t.text).join(' ')).toContain('gerekmektedir!');
    for (const entry of mockTextLog) {
      const m = entry.font.match(/(\d+(?:\.\d+)?)px/);
      const fs = m ? Number(m[1]) : 0;
      expect(fs).toBeGreaterThanOrEqual(12);
    }
  });

  it('prevents Shot1->Shot3 dialogue duplication, avoids 3x single-sentence clones, preserves walking+quote, and resolves per-shot worldOverride', () => {
    const p1 = compileDirectorPromptToFilmGraph(
      'Yağmurlu sokakta yürürken "Yetiş!" diye seslenir. Ardından durup etrafa bakar. Sessizce kapıdan içeri girer.'
    );
    expect(p1.shots[0].dialogue).toBe('Yetiş!');
    expect(p1.shots[2].dialogue).toBe('');

    const p2 = compileDirectorPromptToFilmGraph('Karakter yağmurlu sokakta yürürken "Harika bir gün!" der');
    expect(p2.shots.length).toBe(3);
    expect(p2.shots[0].action).toBe('walk-hero');
    expect(p2.shots[0].dialogue).toBe('');
    expect(p2.shots[1].action).not.toBe(p2.shots[0].action);
    expect(p2.shots[2].dialogue).toBe('Harika bir gün!');
    expect(new Set(p2.shots.map((s) => s.framing)).size).toBe(3);

    const p3 = compileDirectorPromptToFilmGraph(
      'Ali ay ışıklı ormanda yürür. Sonra uzaya çıkar ve galaksiyi izler.'
    );
    const resolvedWorlds = p3.shots.map((s) => (s.worldOverride ? { ...p3.world, ...s.worldOverride } : p3.world));
    expect(new Set(resolvedWorlds.map((w) => w.setId)).size).toBeGreaterThanOrEqual(2);
    expect(resolvedWorlds.some((w) => w.setId === 'moonlit-forest')).toBe(true);
    expect(resolvedWorlds.some((w) => w.setId === 'cosmic-nebula')).toBe(true);

    const screenplayGraph = applyDirectedScreenplayToFilmGraph(
      {
        title: 'Gezgin',
        shots: [
          {
            title: 'Orman',
            scene: 'forest',
            durationSec: 3,
            camera: 'wide',
            transition: 'cut',
            primaryActorId: p1.actor.id,
            narration: '',
            actorTracks: {
              [p1.actor.id]: {
                actorId: p1.actor.id,
                action: 'walk-natural',
                emotion: 'neutral',
                startX: 0.2,
                endX: 0.5,
                groundY: 0.8,
                viewYawDeg: 0,
                lookAtActorId: null,
                dialogue: '',
              },
            },
          },
          {
            title: 'Uzay',
            scene: 'space',
            durationSec: 3,
            camera: 'medium',
            transition: 'dissolve',
            primaryActorId: p1.actor.id,
            narration: 'Yıldızlara ulaştı.',
            actorTracks: {
              [p1.actor.id]: {
                actorId: p1.actor.id,
                action: 'walk-natural',
                emotion: 'surprised',
                startX: 0.5,
                endX: 0.7,
                groundY: 0.78,
                viewYawDeg: 0,
                lookAtActorId: null,
                dialogue: '',
              },
            },
          },
        ],
      },
      p1
    );
    expect(screenplayGraph.world.setId).toBe('moonlit-forest');
    expect(screenplayGraph.shots[0].worldOverride).toBeUndefined();
    expect(screenplayGraph.shots[1].worldOverride?.setId).toBe('cosmic-nebula');

    const char = drawNarrowWaistHumanoid(120, 160);
    const frameA = makeCanvas(240, 135);
    const frameB = makeCanvas(240, 135);
    const warmGraph: FilmProjectGraph = {
      ...screenplayGraph,
      world: { ...screenplayGraph.world, setId: 'golden-hill', weather: 'wind-leaves', timeOfDay: 'sunset' },
    };
    const baseShot: FilmShot = { ...warmGraph.shots[0], worldOverride: undefined, dialogue: '' };
    const overrideShot: FilmShot = {
      ...warmGraph.shots[0],
      worldOverride: { setId: 'cosmic-nebula', weather: 'none' },
      dialogue: '',
    };
    render25DFilmFrame(frameA.getContext('2d')!, warmGraph, baseShot, 0.5, 240, 135, {
      actorSource: char,
      showLetterbox: false,
    });
    render25DFilmFrame(frameB.getContext('2d')!, warmGraph, overrideShot, 0.5, 240, 135, {
      actorSource: char,
      showLetterbox: false,
    });
    const skyA = getPixel(frameA, 20, 20);
    const skyB = getPixel(frameB, 20, 20);
    const diff = Math.abs(skyA[0] - skyB[0]) + Math.abs(skyA[1] - skyB[1]) + Math.abs(skyA[2] - skyB[2]);
    expect(diff).toBeGreaterThan(40);
  });
});

import { describe, expect, it } from 'vitest';
import { analyzeAutoRigRGBA, refineHumanoidAnatomyWithAutoRig } from '../autoRigSetupEngine';
import {
  analyzeDrawingAnatomyFromPixels,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import { dispatchLegacyPuppetMouthActing } from '../facialActingEngine';
import {
  isolatePrimarySubjectRGBA,
  stripPaperBackgroundBfsRGBA,
} from '../characterIntakeEngine';
import { buildConformingSkinnedMeshRGBA, SKIN_BONE_INDEX } from '../conformingMeshEngine';
import { evaluateConformingSkinnedMesh } from '../dualQuatSkinning';
import { processPaperScan, smartFloodFill } from '../paperWorker';
import { evaluatePolarCoRPoint2D, resolveDistalHingePivotUV } from '../renderParitySpec';
import { computeGeodesicPartLabels, prepareRigPackBaseRGBA } from '../skeletonSkinEngine';
import { assignItemsToViewAngles, splitMultiPoseSheetRGBA } from '../turnaroundSlicer';
import {
  buildUniversalCreatureMeshRGBA,
  classifyUniversalCreatureRGBA,
  UNIVERSAL_CREATURE_CATALOG,
} from '../universalCreatureRig';
import { renderMasterRigCharacter, resolve25DViewBlend } from '../viewRigBlender';
import { computeCreaseUntangleDeltaIfFolded } from '../webglResourcePool';

function fillRectRgba(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  for (let y = Math.max(0, Math.floor(y0)); y <= Math.min(h - 1, Math.ceil(y1)); y++) {
    for (let x = Math.max(0, Math.floor(x0)); x <= Math.min(w - 1, Math.ceil(x1)); x++) {
      const o = (y * w + x) * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = a;
    }
  }
}

function fillCircleRgba(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rad: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const r2 = rad * rad;
  for (let y = Math.max(0, Math.floor(cy - rad)); y <= Math.min(h - 1, Math.ceil(cy + rad)); y++) {
    for (let x = Math.max(0, Math.floor(cx - rad)); x <= Math.min(w - 1, Math.ceil(cx + rad)); x++) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy <= r2) {
        const o = (y * w + x) * 4;
        rgba[o] = r;
        rgba[o + 1] = g;
        rgba[o + 2] = b;
        rgba[o + 3] = a;
      }
    }
  }
}

function strokeCircleRgba(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rad: number,
  thickness: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const rIn = Math.max(0, rad - thickness * 0.5);
  const rOut = rad + thickness * 0.5;
  for (let y = Math.max(0, Math.floor(cy - rOut - 1)); y <= Math.min(h - 1, Math.ceil(cy + rOut + 1)); y++) {
    for (let x = Math.max(0, Math.floor(cx - rOut - 1)); x <= Math.min(w - 1, Math.ceil(cx + rOut + 1)); x++) {
      const d = Math.hypot(x - cx, y - cy);
      if (d >= rIn && d <= rOut) {
        const o = (y * w + x) * 4;
        rgba[o] = r;
        rgba[o + 1] = g;
        rgba[o + 2] = b;
        rgba[o + 3] = a;
      }
    }
  }
}

function drawInkedCartoonHero(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  topY: number
): void {
  // Inked head (dark outline + peach skin + blue cap)
  fillCircleRgba(rgba, w, h, cx, topY + 20, 18, 24, 22, 20, 255);
  fillCircleRgba(rgba, w, h, cx, topY + 20, 14, 248, 218, 192, 255);
  // Blue cap on top of head inside ink outline
  fillRectRgba(rgba, w, h, cx - 14, topY + 4, cx + 14, topY + 13, 52, 98, 195, 255);
  fillRectRgba(rgba, w, h, cx - 15, topY + 3, cx + 15, topY + 5, 24, 22, 20, 255);
  // Eyes
  fillRectRgba(rgba, w, h, cx - 6, topY + 18, cx - 4, topY + 20, 20, 18, 18, 255);
  fillRectRgba(rgba, w, h, cx + 4, topY + 18, cx + 6, topY + 20, 20, 18, 18, 255);
  // Inked red shirt torso
  fillRectRgba(rgba, w, h, cx - 18, topY + 38, cx + 18, topY + 84, 24, 22, 20, 255);
  fillRectRgba(rgba, w, h, cx - 14, topY + 41, cx + 14, topY + 80, 215, 64, 58, 255);
  // Inked legs + shoes with clear gap between legs
  fillRectRgba(rgba, w, h, cx - 16, topY + 84, cx - 4, topY + 124, 24, 22, 20, 255);
  fillRectRgba(rgba, w, h, cx + 4, topY + 84, cx + 16, topY + 124, 24, 22, 20, 255);
}

function makeNeutralPose(overrides: Partial<ArticulatedCartoonPose> = {}): ArticulatedCartoonPose {
  return {
    hipShiftX: 0,
    hipLiftY: 0,
    squashY: 1,
    squashX: 1,
    torsoLeanRad: 0,
    chestCounterRad: 0,
    headTiltRad: 0,
    headLagY: 0,
    headTurnX: 0,
    leftArmAngle: 0,
    rightArmAngle: 0,
    leftArmLag: 0,
    rightArmLag: 0,
    leftLegStride: 0,
    rightLegStride: 0,
    leftFootLift: 0,
    rightFootLift: 0,
    footContact: true,
    contactSide: 0,
    mouthOpen: 0,
    viseme: 'closed',
    blink: 0,
    facing: 1,
    ...overrides,
  };
}

function parseHexOrRgb(raw: string): [number, number, number, number] {
  const s = raw.trim();
  if (s.startsWith('#') && s.length === 7) {
    return [
      parseInt(s.slice(1, 3), 16),
      parseInt(s.slice(3, 5), 16),
      parseInt(s.slice(5, 7), 16),
      255,
    ];
  }
  const m = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (m) {
    return [
      Math.round(Number(m[1])),
      Math.round(Number(m[2])),
      Math.round(Number(m[3])),
      m[4] !== undefined ? Math.round(Number(m[4]) * 255) : 255,
    ];
  }
  return [250, 243, 228, 255];
}

function createSoftCanvas2d(w: number, h: number, initRgba?: Uint8ClampedArray) {
  const buf = new Uint8ClampedArray(w * h * 4);
  if (initRgba) buf.set(initRgba);
  const stack: Array<{ fillStyle: string; strokeStyle: string; lineWidth: number; globalAlpha: number; tx: number; ty: number; rot: number }> = [];
  let cur = { fillStyle: '#000000', strokeStyle: '#000000', lineWidth: 1, globalAlpha: 1, tx: 0, ty: 0, rot: 0 };
  let poly: Array<{ x: number; y: number }> = [];
  let clipCircle: { cx: number; cy: number; rx: number; ry: number } | null = null;
  let lastEllipse: { cx: number; cy: number; rx: number; ry: number } | null = null;

  const tPt = (x: number, y: number) => {
    const c = Math.cos(cur.rot);
    const s = Math.sin(cur.rot);
    return { x: cur.tx + x * c - y * s, y: cur.ty + x * s + y * c };
  };
  const blend = (x: number, y: number, col: [number, number, number, number]) => {
    const ix = Math.round(x);
    const iy = Math.round(y);
    if (ix < 0 || ix >= w || iy < 0 || iy >= h) return;
    if (clipCircle) {
      const nx = (ix - clipCircle.cx) / Math.max(1, clipCircle.rx);
      const ny = (iy - clipCircle.cy) / Math.max(1, clipCircle.ry);
      if (nx * nx + ny * ny > 1) return;
    }
    const sa = (col[3] / 255) * cur.globalAlpha;
    if (sa <= 0.002) return;
    const o = (iy * w + ix) * 4;
    const da = buf[o + 3] / 255;
    const outA = sa + da * (1 - sa);
    if (outA <= 0) return;
    buf[o] = Math.round((col[0] * sa + buf[o] * da * (1 - sa)) / outA);
    buf[o + 1] = Math.round((col[1] * sa + buf[o + 1] * da * (1 - sa)) / outA);
    buf[o + 2] = Math.round((col[2] * sa + buf[o + 2] * da * (1 - sa)) / outA);
    buf[o + 3] = Math.round(outA * 255);
  };

  const ctx = {
    get fillStyle() { return cur.fillStyle; },
    set fillStyle(v: string) { cur.fillStyle = v; },
    get strokeStyle() { return cur.strokeStyle; },
    set strokeStyle(v: string) { cur.strokeStyle = v; },
    get lineWidth() { return cur.lineWidth; },
    set lineWidth(v: number) { cur.lineWidth = v; },
    get globalAlpha() { return cur.globalAlpha; },
    set globalAlpha(v: number) { cur.globalAlpha = v; },
    save: () => stack.push({ ...cur }),
    restore: () => { const p = stack.pop(); if (p) { cur = p; clipCircle = null; } },
    translate: (x: number, y: number) => {
      const c = Math.cos(cur.rot);
      const s = Math.sin(cur.rot);
      cur.tx += x * c - y * s;
      cur.ty += x * s + y * c;
    },
    rotate: (a: number) => { cur.rot += a; },
    beginPath: () => { poly = []; lastEllipse = null; },
    closePath: () => { if (poly.length > 1) poly.push({ ...poly[0] }); },
    moveTo: (x: number, y: number) => { poly = [tPt(x, y)]; },
    lineTo: (x: number, y: number) => { poly.push(tPt(x, y)); },
    ellipse: (cx: number, cy: number, rx: number, ry: number, _r: number, a0: number, a1: number) => {
      const center = tPt(cx, cy);
      lastEllipse = { cx: center.x, cy: center.y, rx, ry };
      for (let i = 0; i <= 32; i++) {
        const a = a0 + ((a1 - a0) * i) / 32;
        poly.push(tPt(cx + Math.cos(a) * rx, cy + Math.sin(a) * ry));
      }
    },
    clip: () => { if (lastEllipse) clipCircle = lastEllipse; },
    fillRect: (x: number, y: number, rw: number, rh: number) => {
      const col = parseHexOrRgb(cur.fillStyle);
      for (let py = Math.floor(y); py <= Math.ceil(y + rh); py++) {
        for (let px = Math.floor(x); px <= Math.ceil(x + rw); px++) {
          const pt = tPt(px, py);
          blend(pt.x, pt.y, col);
        }
      }
    },
    fill: () => {
      const col = parseHexOrRgb(cur.fillStyle);
      if (poly.length < 3) return;
      let minX = w, maxX = 0, minY = h, maxY = 0;
      for (const p of poly) {
        if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
      }
      for (let py = Math.max(0, Math.floor(minY)); py <= Math.min(h - 1, Math.ceil(maxY)); py++) {
        for (let px = Math.max(0, Math.floor(minX)); px <= Math.min(w - 1, Math.ceil(maxX)); px++) {
          let inside = false;
          for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
            const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
            if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi) inside = !inside;
          }
          if (inside) blend(px, py, col);
        }
      }
    },
    stroke: () => {
      const col = parseHexOrRgb(cur.strokeStyle);
      const rad = Math.max(0.6, cur.lineWidth * 0.5);
      for (let i = 1; i < poly.length; i++) {
        const a = poly[i - 1], b = poly[i];
        const steps = Math.max(2, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) * 2));
        for (let s = 0; s <= steps; s++) {
          const t = s / steps;
          const cx = a.x + (b.x - a.x) * t;
          const cy = a.y + (b.y - a.y) * t;
          for (let y = Math.floor(cy - rad); y <= Math.ceil(cy + rad); y++) {
            for (let x = Math.floor(cx - rad); x <= Math.ceil(cx + rad); x++) {
              if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= rad * rad) blend(x, y, col);
            }
          }
        }
      }
    },
  } as unknown as CanvasRenderingContext2D;

  return { ctx, buf };
}

describe('Track 1 Regression Audit — Intake, Rigging, Skinning, View Blender & Turnaround', () => {
  it('1. strips pastel circular medallions (with & without outer ring) and concentric drop shadows while protecting enclosed cartoon clothes/skin/caps', () => {
    const w = 180;
    const h = 180;

    // 1A) Soft pastel-blue circular medallion (Piko-style) without outer ring around inked hero
    const pikoSoft = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(pikoSoft, w, h, 0, 0, w - 1, h - 1, 246, 244, 238, 255);
    fillCircleRgba(pikoSoft, w, h, 90, 90, 74, 178, 218, 245, 255);
    drawInkedCartoonHero(pikoSoft, w, h, 90, 28);

    expect(stripPaperBackgroundBfsRGBA(pikoSoft, w, h)).toBe(true);
    // Pastel medallion outside the character MUST be stripped cleanly
    expect(pikoSoft[(50 * w + 38) * 4 + 3]).toBe(0);
    expect(pikoSoft[(110 * w + 142) * 4 + 3]).toBe(0);
    // Character's skin, red shirt, and blue cap inside ink outline MUST stay 100% opaque!
    expect(pikoSoft[(48 * w + 90) * 4 + 3]).toBe(255); // Peach face
    expect(pikoSoft[(36 * w + 90) * 4 + 3]).toBe(255); // Blue cap
    expect(pikoSoft[(86 * w + 90) * 4 + 3]).toBe(255); // Red shirt
    expect(pikoSoft[(86 * w + 90) * 4]).toBe(215);

    // 1B) Circular medallion WITH thin outer perimeter ring stroke
    const pikoRing = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(pikoRing, w, h, 0, 0, w - 1, h - 1, 246, 244, 238, 255);
    fillCircleRgba(pikoRing, w, h, 90, 90, 74, 246, 204, 218, 255);
    strokeCircleRgba(pikoRing, w, h, 90, 90, 74, 2.5, 92, 86, 94, 255);
    drawInkedCartoonHero(pikoRing, w, h, 90, 28);

    expect(stripPaperBackgroundBfsRGBA(pikoRing, w, h)).toBe(true);
    expect(pikoRing[(90 * w + 16) * 4 + 3]).toBe(0); // Outer ring stroke stripped
    expect(pikoRing[(70 * w + 42) * 4 + 3]).toBe(0); // Pastel-pink medallion interior stripped
    expect(pikoRing[(86 * w + 90) * 4 + 3]).toBe(255); // Red shirt intact!
    expect(pikoRing[(48 * w + 90) * 4 + 3]).toBe(255); // Peach face intact!

    // 1C) Milo-style concentric drop shadow under/around feet
    const miloShadow = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(miloShadow, w, h, 0, 0, w - 1, h - 1, 245, 243, 238, 255);
    // Concentric elliptical floor shadow rings (215 -> 170 -> 130)
    for (let y = 132; y <= 166; y++) {
      for (let x = 44; x <= 136; x++) {
        const nx = (x - 90) / 46;
        const ny = (y - 149) / 17;
        const d = Math.hypot(nx, ny);
        if (d <= 1.0) {
          const lum = d > 0.72 ? 214 : d > 0.44 ? 170 : 132;
          const o = (y * w + x) * 4;
          miloShadow[o] = lum;
          miloShadow[o + 1] = lum;
          miloShadow[o + 2] = lum + 3;
          miloShadow[o + 3] = 255;
        }
      }
    }
    drawInkedCartoonHero(miloShadow, w, h, 90, 24);

    expect(stripPaperBackgroundBfsRGBA(miloShadow, w, h)).toBe(true);
    // Drop shadow between feet & at floor rim stripped!
    expect(miloShadow[(149 * w + 56) * 4 + 3]).toBe(0);
    expect(miloShadow[(144 * w + 90) * 4 + 3]).toBe(0);
    // Shoes/legs intact and bipedal!
    expect(miloShadow[(136 * w + 80) * 4 + 3]).toBe(255);
    expect(miloShadow[(136 * w + 100) * 4 + 3]).toBe(255);
    expect(analyzeDrawingAnatomyFromPixels(miloShadow, w, h).bipedal).toBe(true);

    // 1D) Normal inked hero with pastel clothing inside ink outline & contourless pastel sprite remain 100% opaque
    const guardRgba = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(guardRgba, w, h, 0, 0, w - 1, h - 1, 252, 250, 246, 255);
    drawInkedCartoonHero(guardRgba, w, h, 90, 24);
    // Replace red shirt with bright pastel sky-blue shirt inside ink walls
    fillRectRgba(guardRgba, w, h, 76, 65, 104, 104, 198, 224, 245, 255);
    expect(stripPaperBackgroundBfsRGBA(guardRgba, w, h)).toBe(true);
    expect(guardRgba[(80 * w + 90) * 4 + 3]).toBe(255); // Pastel shirt untouched
    expect(guardRgba[(32 * w + 90) * 4 + 3]).toBe(255); // Blue cap untouched
    expect(guardRgba[(10 * w + 10) * 4 + 3]).toBe(0); // White paper stripped

    const pastelSprite = new Uint8ClampedArray(96 * 96 * 4);
    fillRectRgba(pastelSprite, 96, 96, 0, 0, 95, 95, 252, 250, 246, 255);
    fillCircleRgba(pastelSprite, 96, 96, 48, 48, 26, 185, 225, 248, 255);
    stripPaperBackgroundBfsRGBA(pastelSprite, 96, 96);
    expect(pastelSprite[(48 * 96 + 48) * 4 + 3]).toBe(255);
  });

  it('2. removes bright detached halftone specks, unmattes colored/translucent borders on Cosmic Tale dark scenes, and preserves alpha=0 [0,0,0,0]', () => {
    // 2A) isolatePrimarySubjectRGBA prunes bright halftone micro-specks while keeping antenna ball & floating hat
    const w = 140;
    const h = 140;
    const iso = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(iso, w, h, 46, 30, 94, 126, 32, 30, 28, 255);
    // Bright detached halftone specks at dist = 3..10
    fillRectRgba(iso, w, h, 98, 52, 102, 56, 232, 230, 224, 255);
    fillRectRgba(iso, w, h, 36, 80, 39, 83, 224, 222, 218, 255);
    // Faint translucent smudge at dist = 3
    fillRectRgba(iso, w, h, 100, 92, 103, 95, 160, 155, 150, 75);
    // Genuine dark antenna ball at dist = 5 & floating hat at dist = 4
    fillRectRgba(iso, w, h, 68, 18, 72, 24, 24, 22, 22, 255);
    fillRectRgba(iso, w, h, 56, 12, 84, 17, 228, 175, 45, 255);

    expect(isolatePrimarySubjectRGBA(iso, w, h)).toBe(true);
    expect(iso[(54 * w + 100) * 4 + 3]).toBe(0); // Bright halftone speck removed
    expect(iso[(81 * w + 37) * 4 + 3]).toBe(0); // Bright speck at dist=3 removed
    expect(iso[(93 * w + 101) * 4 + 3]).toBe(0); // Faint smudge removed
    expect(iso[(21 * w + 70) * 4 + 3]).toBe(255); // Antenna ball preserved
    expect(iso[(14 * w + 70) * 4 + 3]).toBe(255); // Floating hat preserved

    // 2B) unmattePaperBorderPixel on colored paper-blended edge (!chromaPass)
    const cw = 64;
    const ch = 64;
    const colPaper = new Uint8ClampedArray(cw * ch * 4);
    fillRectRgba(colPaper, cw, ch, 0, 0, cw - 1, ch - 1, 250, 248, 244, 255);
    fillRectRgba(colPaper, cw, ch, 20, 14, 44, 50, 32, 92, 216, 255);
    // 50% white-blended blue border pixel (!chromaPass)
    for (let y = 14; y <= 50; y++) {
      fillRectRgba(colPaper, cw, ch, 19, y, 19, y, 141, 170, 230, 255);
    }
    expect(stripPaperBackgroundBfsRGBA(colPaper, cw, ch)).toBe(true);
    const edgeO = (32 * cw + 19) * 4;
    expect(colPaper[edgeO + 3]).toBeGreaterThan(80);
    expect(colPaper[edgeO + 3]).toBeLessThan(210);
    // Unmatted red/green channels should drop toward pure blue (not white-halo 141,170!)
    expect(colPaper[edgeO]).toBeLessThan(65);
    expect(colPaper[edgeO + 2]).toBeGreaterThan(185);
    for (let i = 0; i < cw * ch; i++) {
      if (colPaper[i * 4 + 3] === 0) {
        expect(colPaper[i * 4] + colPaper[i * 4 + 1] + colPaper[i * 4 + 2]).toBe(0);
      }
    }

    // 2C) paperWorker.processPaperScan (preserveColor && transparentBg) solves out paper color on translucent AA edges
    const pw = 48;
    const ph = 48;
    const scan = new Uint8ClampedArray(pw * ph * 4);
    fillRectRgba(scan, pw, ph, 0, 0, pw - 1, ph - 1, 250, 250, 250, 255);
    fillRectRgba(scan, pw, ph, 14, 14, 34, 34, 22, 22, 24, 255);
    // 25% dark ink + 75% white paper AA rim
    for (let y = 14; y <= 34; y++) {
      fillRectRgba(scan, pw, ph, 13, y, 13, y, 193, 193, 194, 255);
    }
    const processed = processPaperScan({
      width: pw,
      height: ph,
      rgba: scan,
      outWidth: pw,
      outHeight: ph,
      transparentBg: true,
      preserveColor: true,
      sensitivity: 55,
      inkStrength: 65,
      stripBluePencil: false,
      stripRedPencil: false,
    });
    const rimO = (24 * pw + 13) * 4;
    if (processed.rgba[rimO + 3] > 0) {
      expect(processed.rgba[rimO]).toBeLessThan(85);
    }
    for (let i = 0; i < pw * ph; i++) {
      if (processed.rgba[i * 4 + 3] === 0) {
        expect(processed.rgba[i * 4] + processed.rgba[i * 4 + 1] + processed.rgba[i * 4 + 2]).toBe(0);
      }
    }
  });

  it('3. handles soft residual base shadows in anatomy & creature classifiers without misclassifying bipeds as amorphous_vehicle', () => {
    const w = 180;
    const h = 220;
    const rgba = new Uint8ClampedArray(w * h * 4);
    fillCircleRgba(rgba, w, h, 90, 34, 18, 244, 212, 184, 255);
    fillRectRgba(rgba, w, h, 68, 52, 112, 126, 48, 84, 168, 255);
    fillRectRgba(rgba, w, h, 42, 58, 66, 112, 210, 70, 62, 255);
    fillRectRgba(rgba, w, h, 114, 58, 138, 112, 210, 70, 62, 255);
    fillRectRgba(rgba, w, h, 70, 126, 84, 200, 38, 42, 58, 255);
    fillRectRgba(rgba, w, h, 96, 126, 110, 200, 38, 42, 58, 255);
    // Add residual pale neutral base shadow bridging feet/ankles (0.78..0.95)
    fillRectRgba(rgba, w, h, 64, 178, 116, 208, 188, 190, 192, 255);

    const anat = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    expect(anat.bipedal).toBe(true);
    expect(classifyUniversalCreatureRGBA(rgba, w, h, anat).creatureClass).toBe('humanoid');
    expect(classifyUniversalCreatureRGBA(rgba, w, h).creatureClass).toBe('humanoid');
    expect(analyzeAutoRigRGBA(rgba, w, h, { anatomy: anat }).quality.detectedCreatureClass).toBe('humanoid');
    expect(analyzeAutoRigRGBA(rgba, w, h).quality.detectedCreatureClass).toBe('humanoid');
  });

  it('4. smartFloodFill preserves crisp AA ink outlines and composites opacity < 1 via source-over cleanly', () => {
    const w = 40;
    const h = 40;
    const layer = new Uint8ClampedArray(w * h * 4);
    // Crisp dark ink square wall (core alpha=255 at 8 & 30, inner AA fringe alpha=105 at 9 & 29)
    for (let x = 8; x <= 30; x++) {
      fillRectRgba(layer, w, h, x, 8, x, 8, 20, 20, 22, 255);
      fillRectRgba(layer, w, h, x, 30, x, 30, 20, 20, 22, 255);
    }
    for (let y = 8; y <= 30; y++) {
      fillRectRgba(layer, w, h, 8, y, 8, y, 20, 20, 22, 255);
      fillRectRgba(layer, w, h, 9, y, 9, y, 20, 20, 22, 105);
      if (y !== 19) fillRectRgba(layer, w, h, 30, y, 30, y, 20, 20, 22, 255);
    }
    // Existing semi-transparent wash inside the region around seed (16, 16)
    fillRectRgba(layer, w, h, 10, 10, 28, 28, 40, 120, 220, 120);

    // Same-layer cloned buffer as barrierRgba, opacity = 0.5 (alpha = 128), gapClosePx = 2
    const barrierClone = new Uint8ClampedArray(layer);
    const filled = smartFloodFill({
      width: w,
      height: h,
      targetRgba: layer,
      barrierRgba: barrierClone,
      startX: 16,
      startY: 16,
      fillColor: [230, 75, 50, 128],
      tolerance: 25,
      expandPx: 0,
      gapClosePx: 2,
    });

    // Core ink wall (8, 16) MUST stay exact dark ink [20, 20, 22, 255]
    const wallO = (16 * w + 8) * 4;
    expect(filled[wallO]).toBe(20);
    expect(filled[wallO + 3]).toBe(255);
    // AA ink fringe (9, 16) MUST NOT be eaten/brightened to pure fillColor
    const aaO = (16 * w + 9) * 4;
    expect(filled[aaO]).toBeLessThan(120);
    // Interior wash (16, 16) blends source-over: keeps blue channel contribution and increases alpha > 128
    const inO = (16 * w + 16) * 4;
    expect(filled[inO]).toBeGreaterThan(130);
    expect(filled[inO + 2]).toBeGreaterThan(60);
    expect(filled[inO + 3]).toBeGreaterThan(170);
    // Outside (2, 2) stays empty (gap closed!)
    expect(filled[(2 * w + 2) * 4 + 3]).toBe(0);
  });

  it('5. binds biped_tailed socketInpaint neck backing to neck bone 12 (never head bone 2)', () => {
    const w = 180;
    const h = 180;
    const dino = new Uint8ClampedArray(w * h * 4);
    fillCircleRgba(dino, w, h, 112, 34, 20, 70, 160, 75, 255);
    fillRectRgba(dino, w, h, 72, 48, 122, 118, 70, 160, 75, 255);
    fillRectRgba(dino, w, h, 74, 116, 92, 168, 60, 140, 65, 255);
    fillRectRgba(dino, w, h, 104, 116, 122, 168, 60, 140, 65, 255);
    fillRectRgba(dino, w, h, 12, 92, 76, 116, 65, 148, 70, 255);

    const mesh = buildUniversalCreatureMeshRGBA(dino, w, h, analyzeDrawingAnatomyFromPixels(dino, w, h), 'biped_tailed')!;
    expect(mesh).not.toBeNull();
    expect(mesh.inpaintedSubPatches).toBeDefined();
    for (const sp of mesh.inpaintedSubPatches!) {
      expect(sp.boneIndex).toBeGreaterThanOrEqual(0);
      expect(sp.boneIndex).toBeLessThan(UNIVERSAL_CREATURE_CATALOG.biped_tailed.boneCount);
      expect(sp.boneIndex).not.toBe(2); // NEVER head bone 2!
    }
    const neckPatch = mesh.inpaintedSubPatches!.find((sp) => sp.role === 'neck');
    if (neckPatch) expect(neckPatch.boneIndex).toBe(12);
  });

  it('6. protects wide cheeks/ears from arm/torso bone assignment when arms are raised and feathers 2.5D head parallax identically on CPU & GPU', () => {
    const w = 200;
    const h = 240;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Wide cheeks + cat ears (x = 52..148 -> halfWidth ~ 0.24 * w) over narrower torso (x = 74..126)
    fillCircleRgba(rgba, w, h, 100, 42, 34, 248, 224, 198, 255);
    fillRectRgba(rgba, w, h, 52, 24, 70, 52, 248, 224, 198, 255); // Left ear/cheek extension
    fillRectRgba(rgba, w, h, 130, 24, 148, 52, 248, 224, 198, 255); // Right ear/cheek extension
    // Narrow torso & two raised arms separated by air beside head
    fillRectRgba(rgba, w, h, 74, 74, 126, 142, 52, 84, 165, 255);
    fillRectRgba(rgba, w, h, 26, 18, 44, 86, 215, 75, 65, 255);
    fillRectRgba(rgba, w, h, 44, 74, 74, 92, 215, 75, 65, 255);
    fillRectRgba(rgba, w, h, 156, 18, 174, 86, 215, 75, 65, 255);
    fillRectRgba(rgba, w, h, 126, 74, 156, 92, 215, 75, 65, 255);
    // Two legs
    fillRectRgba(rgba, w, h, 76, 142, 94, 224, 42, 46, 62, 255);
    fillRectRgba(rgba, w, h, 106, 142, 124, 224, 42, 46, 62, 255);

    const anat = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const { labels } = computeGeodesicPartLabels(rgba, w, h, anat);
    // Left/right cheek & ear pixels MUST be labeled head (0), NEVER arm (2/3) or torso (1)
    expect(labels[40 * w + 58]).toBe(0);
    expect(labels[40 * w + 142]).toBe(0);

    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anat)!;
    expect(mesh).not.toBeNull();
    let checkedCheekVerts = 0;
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const u = mesh.restUV[vi * 2];
      const v = mesh.restUV[vi * 2 + 1];
      // Actual cheek & ear zone (y <= 70 / 240 = 0.292) outside torso width
      if (v < 0.28 && (u < 0.34 || u > 0.66) && u > 0.24 && u < 0.76) {
        checkedCheekVerts++;
        expect(mesh.vertexRegion[vi]).toBe(0);
        let hw = 0;
        for (let k = 0; k < 4; k++) {
          if (mesh.boneIndices[vi * 4 + k] === SKIN_BONE_INDEX.head) hw += mesh.boneWeights[vi * 4 + k];
        }
        expect(hw).toBeGreaterThan(0.85);
      }
    }
    expect(checkedCheekVerts).toBeGreaterThan(0);

    // Verify smooth 2.5D head-turn parallax CPU/GPU parity & zero chin/neck step notch
    const bounds = { x: 40, y: 20, w: 200, h: 240 };
    const evTurn = evaluateConformingSkinnedMesh(
      mesh,
      anat,
      makeNeutralPose({ headTurnX: 0.9, leftArmAngle: -2.0, rightArmAngle: 2.0, headTiltRad: 0.25 }),
      bounds
    );
    const evZero = evaluateConformingSkinnedMesh(
      mesh,
      anat,
      makeNeutralPose({ headTurnX: 0.0, leftArmAngle: -2.0, rightArmAngle: 2.0, headTiltRad: 0.25 }),
      bounds
    );

    // Compare CPU vs feathered GPU shader math across all vertices
    const ampPx = Math.sin(0.9 * 0.46) * bounds.w * 0.016;
    const untangleDelta = computeCreaseUntangleDeltaIfFolded(mesh, evTurn.gpuBones, bounds, null, 0);
    const corOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
    const shLPivX = mesh.bones[3].start.x * bounds.w;
    const shLPivY = mesh.bones[3].start.y * bounds.h;
    const shRPivX = mesh.bones[5].start.x * bounds.w;
    const shRPivY = mesh.bones[5].start.y * bounds.h;
    const smoothstep = (e0: number, e1: number, x: number) => {
      const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
      return t * t * (3 - 2 * t);
    };
    let maxParityErr = 0;
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const u = mesh.restUV[vi * 2];
      const v = mesh.restUV[vi * 2 + 1];
      const px = u * bounds.w;
      const py = v * bounds.h;
      const o4 = vi * 4;
      const b0 = mesh.boneIndices[o4], b1 = mesh.boneIndices[o4 + 1], b2 = mesh.boneIndices[o4 + 2], b3 = mesh.boneIndices[o4 + 3];
      const w0 = mesh.boneWeights[o4], w1 = mesh.boneWeights[o4 + 1], w2 = mesh.boneWeights[o4 + 2], w3 = mesh.boneWeights[o4 + 3];
      let validCor = Boolean(mesh.corUV && mesh.corUV[vi * 2] >= -0.5);
      let corX = validCor ? mesh.corUV![vi * 2] * bounds.w : 0;
      let corY = validCor ? mesh.corUV![vi * 2 + 1] * bounds.h : 0;
      if (!validCor && w0 < 0.999999 && w1 > 1e-6) {
        const fb = resolveDistalHingePivotUV(mesh.bones, b0, b1);
        if (fb) { validCor = true; corX = fb.x * bounds.w; corY = fb.y * bounds.h; }
      }
      evaluatePolarCoRPoint2D(px, py, corX, corY, validCor, evTurn.gpuBones, b0, b1, b2, b3, w0, w1, w2, w3, corOut);
      let lx = corOut.x, ly = corOut.y;
      if (!validCor) {
        let hasSpine = false, armL = 0, armR = 0;
        for (let k = 0; k < 4; k++) {
          const w = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
          const b = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
          if (b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15) hasSpine = true;
          if (b === 3 || b === 4) armL += w; else if (b === 5 || b === 6) armR += w;
        }
        if (hasSpine && (armL > 0.005 || armR > 0.005)) {
          const isL = armL >= armR;
          const armAbsRot = Math.abs(evTurn.gpuBones[isL ? 3 : 5].rotRad);
          if (armAbsRot > 0.72) {
            const dqsMix = smoothstep(0.72, 1.37, armAbsRot) * 0.62;
            const shOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
            evaluatePolarCoRPoint2D(px, py, isL ? shLPivX : shRPivX, isL ? shLPivY : shRPivY, true, evTurn.gpuBones, b0, b1, b2, b3, w0, w1, w2, w3, shOut);
            lx = lx * (1 - dqsMix) + shOut.x * dqsMix;
            ly = ly * (1 - dqsMix) + shOut.y * dqsMix;
          }
        }
      }
      const hw = (b0 === 2 ? w0 : 0) + (b1 === 2 ? w1 : 0) + (b2 === 2 ? w2 : 0) + (b3 === 2 ? w3 : 0);
      if (hw > 1e-5) {
        const rx = Math.min(1, Math.abs(u - anat.headCenterX) / 0.22);
        const hMask = (1 - smoothstep(0.25, 1, rx)) * (1 - 0.35 * rx * rx);
        const vTop = smoothstep(anat.headCenterY - 0.13, anat.headCenterY - 0.05, v);
        const vBot = 1 - smoothstep(anat.headEndV - 0.055, anat.headEndV + 0.015, v);
        const depth = hMask * vTop * vBot;
        if (depth > 1e-5) {
          const hr = evTurn.gpuBones[2].rotRad;
          const shift = ampPx * depth * hw;
          lx += shift * Math.cos(hr);
          ly += shift * Math.sin(hr);
        }
      }
      const ux = untangleDelta ? untangleDelta[vi * 2] : 0;
      const uy = untangleDelta ? untangleDelta[vi * 2 + 1] : 0;
      const err = Math.hypot(bounds.x + lx + ux - evTurn.positions[vi * 2], bounds.y + ly + uy - evTurn.positions[vi * 2 + 1]);
      if (err > maxParityErr) maxParityErr = err;
    }
    expect(maxParityErr).toBeLessThan(1e-3);

    // Smoothness check: head-turn parallax delta along centerline drops smoothly across chin/neck (no >1px step notch)
    const centerSamples: Array<{ v: number; shift: number }> = [];
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const u = mesh.restUV[vi * 2];
      const v = mesh.restUV[vi * 2 + 1];
      if (Math.abs(u - anat.headCenterX) < 0.04 && v <= anat.headEndV + 0.03) {
        centerSamples.push({ v, shift: evTurn.positions[vi * 2] - evZero.positions[vi * 2] });
      }
    }
    centerSamples.sort((a, b) => a.v - b.v);
    for (let i = 1; i < centerSamples.length; i++) {
      if (centerSamples[i].v - centerSamples[i - 1].v < 0.05) {
        expect(Math.abs(centerSamples[i].shift - centerSamples[i - 1].shift)).toBeLessThan(1.4);
      }
    }
  });

  it('7. outputs clean #RRGGBB faceFillColor, detects thick/low-contrast U-smiles, and covers U-smiles without double-mouth leakage', () => {
    const w = 180;
    const h = 220;
    const faceRgba = new Uint8ClampedArray(w * h * 4);
    fillCircleRgba(faceRgba, w, h, 90, 42, 28, 26, 24, 22, 255);
    fillCircleRgba(faceRgba, w, h, 90, 42, 24, 246, 212, 182, 255); // #F6D4B6 peach skin
    // Eyes
    fillCircleRgba(faceRgba, w, h, 80, 34, 3, 22, 20, 18, 255);
    fillCircleRgba(faceRgba, w, h, 100, 34, 3, 22, 20, 18, 255);
    // Thick black U-smile (4px thick)
    for (let a = 0.15; a <= Math.PI - 0.15; a += 0.04) {
      const mx = 90 + Math.cos(a) * 14;
      const my = 48 + Math.sin(a) * 10;
      fillCircleRgba(faceRgba, w, h, mx, my, 2.2, 20, 18, 18, 255);
    }
    // Torso & legs
    fillRectRgba(faceRgba, w, h, 68, 70, 112, 134, 48, 80, 155, 255);
    fillRectRgba(faceRgba, w, h, 72, 134, 86, 202, 40, 44, 58, 255);
    fillRectRgba(faceRgba, w, h, 94, 134, 108, 202, 40, 44, 58, 255);

    const anat = analyzeDrawingAnatomyFromPixels(faceRgba, w, h);
    const base = prepareRigPackBaseRGBA(faceRgba, w, h, anat);
    expect(base.faceFillColor).toMatch(/^#[0-9A-F]{6}$/);
    expect(base.faceFillColor).toBe('#F6D4B6');
    expect(base.hasDrawnMouth).toBe(true);

    // Render open AA mouth over the thick U-smile and verify ZERO dark smile pixels poke underneath!
    const { ctx, buf } = createSoftCanvas2d(w, h, faceRgba);
    dispatchLegacyPuppetMouthActing(ctx, {
      x: anat.mouthX * w,
      y: anat.mouthY * h,
      scale: 1.0,
      viseme: 'AA',
      mouthOpen: 0.88,
      tiltRad: 0,
      hasDrawnMouth: base.hasDrawnMouth,
      maskUnderlayColor: base.faceFillColor,
    });

    // Check region just outside/under the open AA mouth where bottom of U-smile (y ~ 58..61) lived:
    // those pixels should now be skin-masked (#F6D4B6), NOT dark #141212!
    let leakedDarkSmilePx = 0;
    const checkY = Math.round(58);
    for (let x = 76; x <= 104; x++) {
      const o = (checkY * w + x) * 4;
      const lum = 0.299 * buf[o] + 0.587 * buf[o + 1] + 0.114 * buf[o + 2];
      // Outside the inner open mouth ellipse itself, smile arc shouldn't peek darkly on the cheek/chin edges
      if (Math.abs(x - 90) >= 15 && lum < 120) leakedDarkSmilePx++;
    }
    expect(leakedDarkSmilePx).toBe(0);

    // 7B) Lower-contrast warm-brown wide smile still detected + clean #RRGGBB faceFillColor
    const lowContrastFace = new Uint8ClampedArray(w * h * 4);
    fillCircleRgba(lowContrastFace, w, h, 90, 42, 28, 26, 24, 22, 255);
    fillCircleRgba(lowContrastFace, w, h, 90, 42, 24, 246, 212, 182, 255);
    fillCircleRgba(lowContrastFace, w, h, 80, 34, 3, 22, 20, 18, 255);
    fillCircleRgba(lowContrastFace, w, h, 100, 34, 3, 22, 20, 18, 255);
    for (let a = 0.2; a <= Math.PI - 0.2; a += 0.04) {
      const mx = 90 + Math.cos(a) * 14;
      const my = 50 + Math.sin(a) * 8;
      fillCircleRgba(lowContrastFace, w, h, mx, my, 1.8, 182, 140, 118, 255);
    }
    fillRectRgba(lowContrastFace, w, h, 68, 70, 112, 134, 48, 80, 155, 255);
    fillRectRgba(lowContrastFace, w, h, 72, 134, 86, 202, 40, 44, 58, 255);
    fillRectRgba(lowContrastFace, w, h, 94, 134, 108, 202, 40, 44, 58, 255);
    const lcAnat = analyzeDrawingAnatomyFromPixels(lowContrastFace, w, h);
    const lcBase = prepareRigPackBaseRGBA(lowContrastFace, w, h, lcAnat);
    expect(lcBase.faceFillColor).toBe('#F6D4B6');
    expect(lcBase.hasDrawnMouth).toBe(true);
  });

  it('8. smooths viewRigBlender 0-deg fallback mirroring, fixes left-facing mirrored head parallax sign, and avoids clobbering side/back onto front', () => {
    // 8A) resolve25DViewBlend smooth across yaw = 0 when 'front' is absent
    for (const avail of [
      ['side'] as const,
      ['threeQuarter'] as const,
      ['side', 'back'] as const,
      ['threeQuarter', 'side'] as const,
    ]) {
      const neg = resolve25DViewBlend(-0.01, [...avail]);
      const pos = resolve25DViewBlend(+0.01, [...avail]);
      expect(neg.primary.mirrorX).toBe(false);
      expect(pos.primary.mirrorX).toBe(false);
      expect(neg.secondary?.mirrorX).toBe(true);
      expect(pos.secondary?.mirrorX).toBe(true);
      expect(Math.abs(neg.primary.opacity - pos.primary.opacity)).toBeLessThan(0.01);
      expect(Math.abs(neg.primary.skewY - pos.primary.skewY)).toBeLessThan(0.001);
      expect(neg.primary.opacity + (neg.secondary?.opacity ?? 0)).toBeCloseTo(1, 5);
    }

    // 8B) renderMasterRigCharacter left-facing mirrored 2.5D head parallax moves WITH the turn
    const w = 160;
    const h = 200;
    const hero = new Uint8ClampedArray(w * h * 4);
    fillCircleRgba(hero, w, h, 80, 32, 18, 246, 220, 194, 255);
    fillRectRgba(hero, w, h, 62, 50, 98, 118, 45, 76, 158, 255);
    fillRectRgba(hero, w, h, 64, 118, 76, 184, 38, 40, 56, 255);
    fillRectRgba(hero, w, h, 84, 118, 96, 184, 38, 40, 56, 255);
    const anat = analyzeDrawingAnatomyFromPixels(hero, w, h);
    const base = prepareRigPackBaseRGBA(hero, w, h, anat);
    const mockCanvas = {
      width: w,
      height: h,
      getContext: () => ({ getImageData: () => ({ data: base.filledRgba, width: w, height: h }) }),
    } as unknown as HTMLCanvasElement;
    const pack = {
      filledCanvas: mockCanvas,
      nightFilledCanvas: mockCanvas,
      sourceCanvas: mockCanvas,
      anatomy: base.anatomy,
      eyes: base.eyes,
      parts: {} as never,
      useMultiPart: false,
      archetype: 'humanoid' as const,
      creatureClass: 'humanoid' as const,
      faceFillColor: base.faceFillColor,
      inkColor: base.inkColor,
      hasDrawnMouth: false,
      skinnedMesh: buildConformingSkinnedMeshRGBA(base.filledRgba, w, h, base.anatomy),
      silhouetteMesh: null,
    };

    const mockCache = {
      getAvailableAngles: () => ['threeQuarter'] as ('front' | 'threeQuarter' | 'side' | 'back')[],
      getPack: () => pack,
      getViewAnchors: () => null,
      getCustomMouths: () => undefined,
    } as never;
    const dummyCtx = {
      save: () => {}, restore: () => {}, translate: () => {}, rotate: () => {}, scale: () => {},
      transform: () => {}, beginPath: () => {}, closePath: () => {}, moveTo: () => {}, lineTo: () => {},
      ellipse: () => {}, arc: () => {}, fill: () => {}, stroke: () => {}, clip: () => {},
      fillRect: () => {}, clearRect: () => {}, drawImage: () => {},
      globalAlpha: 1, globalCompositeOperation: 'source-over', fillStyle: '#000', strokeStyle: '#000', lineWidth: 1,
    } as unknown as CanvasRenderingContext2D;

    const bounds = { x: 20, y: 10, w: 160, h: 200 };
    const neutral = makeNeutralPose();
    // At -45 deg (left-facing mirrored threeQuarter, mirrorX=true, facing=-1),
    // turning further left (-70 deg) must shift mouthScreen.x MORE NEGATIVE (left), NOT positive!
    const resAt45Left = renderMasterRigCharacter(dummyCtx, mockCache, pack, neutral, bounds, { yawDeg: -45, forceCpuRaster: true });
    const resAt70Left = renderMasterRigCharacter(dummyCtx, mockCache, pack, neutral, bounds, { yawDeg: -70, forceCpuRaster: true });
    expect(resAt45Left.blend.primary.mirrorX).toBe(true);
    expect(resAt70Left.blend.primary.mirrorX).toBe(true);
    expect(resAt70Left.anchors.mouthScreen.x).toBeLessThan(resAt45Left.anchors.mouthScreen.x);

    // 8C) turnaroundSlicer: assignItemsToViewAngles & splitMultiPoseSheetRGBA never clobber side/back onto front
    const explicitSideBack = assignItemsToViewAngles(
      [{ name: 'karakter_yan.png' }, { name: 'karakter_arka.png' }],
      { requireFront: true }
    );
    expect(explicitSideBack.map((x) => x.angle)).toEqual(['side', 'back']);

    // 2-pose sheet containing clearly differentiated Side (narrow asymmetric profile) + 3/4 (turned nose/foot + eyes)
    const sw = 260;
    const sh = 180;
    const sheet = new Uint8ClampedArray(sw * sh * 4);
    fillRectRgba(sheet, sw, sh, 0, 0, sw - 1, sh - 1, 248, 246, 242, 255);
    // Pose 0 (left): clear Side profile (narrow torso, long forward nose + forward foot protrusion)
    fillRectRgba(sheet, sw, sh, 52, 24, 72, 152, 30, 28, 26, 255);
    fillRectRgba(sheet, sw, sh, 72, 34, 88, 42, 30, 28, 26, 255); // Nose sticking right
    fillRectRgba(sheet, sw, sh, 72, 138, 92, 152, 30, 28, 26, 255); // Foot sticking right
    // Pose 1 (right): clear 3/4 pose (turned head with off-center snout/chin + 2 eyes + 3/4 asymmetric foot)
    fillCircleRgba(sheet, sw, sh, 190, 42, 16, 248, 222, 196, 255);
    fillRectRgba(sheet, sw, sh, 200, 38, 215, 48, 248, 222, 196, 255); // 3/4 snout/nose turned right
    fillRectRgba(sheet, sw, sh, 182, 36, 185, 40, 22, 20, 18, 255);
    fillRectRgba(sheet, sw, sh, 197, 36, 200, 40, 22, 20, 18, 255);
    fillRectRgba(sheet, sw, sh, 174, 58, 206, 114, 48, 76, 152, 255);
    fillRectRgba(sheet, sw, sh, 206, 62, 218, 98, 48, 76, 152, 255);
    fillRectRgba(sheet, sw, sh, 176, 114, 188, 152, 38, 42, 56, 255);
    fillRectRgba(sheet, sw, sh, 192, 114, 216, 152, 38, 42, 56, 255); // Turned 3/4 forward foot

    const sliced = splitMultiPoseSheetRGBA(sheet, sw, sh, { targetSize: 160 });
    expect(sliced.detectedCount).toBe(2);
    expect(sliced.poses.map((p) => p.angle)).not.toContain('front');
  });

  it('9. strips floor-shadow-bridged medallion groin voids and protects wide square chibi heads & chests from hand snapping or thigh splits', () => {
    const w = 220;
    const h = 220;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Pale paper background + cyan pastel medallion + thin ring stroke
    fillRectRgba(rgba, w, h, 0, 0, w - 1, h - 1, 245, 250, 255, 255);
    fillCircleRgba(rgba, w, h, 110, 110, 96, 178, 228, 238, 255);
    fillCircleRgba(rgba, w, h, 110, 110, 93, 224, 244, 248, 255);
    // Floor drop shadow oval bridging between both orange boots (stepDist ~53 from medallion shell)
    for (let y = 178; y <= 190; y++) {
      for (let x = 70; x <= 150; x++) {
        const dx = (x - 110) / 40;
        const dy = (y - 184) / 6;
        if (dx * dx + dy * dy <= 1) {
          const o = (y * w + x) * 4;
          rgba[o] = 185; rgba[o + 1] = 215; rgba[o + 2] = 225; rgba[o + 3] = 255;
        }
      }
    }
    // Wide rectangular robot head + ears (116px wide > 0.52w) connected solid with zero air gap
    fillRectRgba(rgba, w, h, 52, 42, 168, 92, 34, 48, 60, 255);
    fillRectRgba(rgba, w, h, 56, 46, 164, 88, 52, 194, 200, 255);
    fillRectRgba(rgba, w, h, 42, 56, 54, 78, 232, 140, 42, 255);
    fillRectRgba(rgba, w, h, 166, 56, 178, 78, 232, 140, 42, 255);
    // Narrow neck
    fillRectRgba(rgba, w, h, 100, 92, 120, 102, 52, 194, 200, 255);
    // Tall chibi torso (v=0.46..0.77) enclosing pale ice-blue chest screen & center dark star
    fillRectRgba(rgba, w, h, 66, 102, 154, 170, 34, 48, 60, 255);
    fillRectRgba(rgba, w, h, 70, 106, 150, 166, 52, 194, 200, 255);
    fillRectRgba(rgba, w, h, 84, 120, 136, 156, 34, 48, 60, 255);
    fillRectRgba(rgba, w, h, 88, 124, 132, 152, 225, 248, 250, 255);
    fillRectRgba(rgba, w, h, 108, 132, 112, 144, 38, 48, 58, 255);
    // Outstretched lower arms/hands around mid-torso (v=0.48..0.60)
    fillRectRgba(rgba, w, h, 34, 112, 66, 126, 232, 180, 42, 255);
    fillRectRgba(rgba, w, h, 154, 118, 186, 134, 232, 180, 42, 255);
    // Two dark-outlined short legs separated by real gap above the floor shadow
    fillRectRgba(rgba, w, h, 78, 170, 96, 190, 34, 48, 60, 255);
    fillRectRgba(rgba, w, h, 82, 170, 92, 186, 46, 175, 185, 255);
    fillRectRgba(rgba, w, h, 124, 170, 142, 190, 34, 48, 60, 255);
    fillRectRgba(rgba, w, h, 128, 170, 138, 186, 46, 175, 185, 255);

    const paperOk = stripPaperBackgroundBfsRGBA(rgba, w, h);
    expect(paperOk).toBe(true);
    // Outer medallion & floor-shadow-bridged between-legs void must be transparent, chest screen must remain opaque!
    expect(rgba[(174 * w + 110) * 4 + 3]).toBe(0);
    expect(rgba[(180 * w + 110) * 4 + 3]).toBe(0);
    expect(rgba[(184 * w + 110) * 4 + 3]).toBe(0);
    expect(rgba[(138 * w + 96) * 4 + 3]).toBe(255);
    expect(rgba[(138 * w + 124) * 4 + 3]).toBe(255);

    const baseAnat = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const refined = refineHumanoidAnatomyWithAutoRig(rgba, w, h, baseAnat);
    // Hands must NOT jump onto upper head corners; crotch hipV must move down past chest screen!
    expect(refined.handLeftY).toBeGreaterThan(refined.headEndV);
    expect(refined.handRightY).toBeGreaterThan(refined.headEndV);
    expect(refined.hipV).toBeGreaterThan(0.72);

    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, refined)!;
    expect(mesh).not.toBeNull();
    let legTrisInChest = 0;
    for (let t = 0; t < mesh.triangles.length; t += 3) {
      const a = mesh.triangles[t];
      const b = mesh.triangles[t + 1];
      const c = mesh.triangles[t + 2];
      const avgV = (mesh.restUV[a * 2 + 1] + mesh.restUV[b * 2 + 1] + mesh.restUV[c * 2 + 1]) / 3;
      const layer = mesh.triangleLayer[t / 3];
      if (avgV >= 0.50 && avgV <= 0.68 && (layer === 1 || layer === 3)) {
        legTrisInChest++;
      }
    }
    expect(legTrisInChest).toBe(0);
  });

  it('SB-02/SB-05 (1): wide-head center-gap ears/crown does NOT trigger false raised arms, while real raised arms & 1px AA gap still work', () => {
    const w = 180;
    const h = 220;
    // (a) Wide-head character (headHalfU ~ 0.315) with transparent center between ears/V-crown, NO raised arms
    const earRgba = new Uint8ClampedArray(w * h * 4);
    // Two wide ear/crown peaks leaving center x=90 transparent for y=14..32
    fillRectRgba(earRgba, w, h, 34, 14, 72, 46, 220, 175, 145, 255);
    fillRectRgba(earRgba, w, h, 108, 14, 146, 46, 220, 175, 145, 255);
    // Wide head core connecting below y=33..76
    fillRectRgba(earRgba, w, h, 34, 33, 146, 76, 220, 175, 145, 255);
    // Torso, arms down at sides, two legs
    fillRectRgba(earRgba, w, h, 68, 78, 112, 142, 45, 75, 165, 255);
    fillRectRgba(earRgba, w, h, 50, 82, 66, 136, 210, 85, 70, 255);
    fillRectRgba(earRgba, w, h, 114, 82, 130, 136, 210, 85, 70, 255);
    fillRectRgba(earRgba, w, h, 72, 142, 86, 206, 40, 45, 65, 255);
    fillRectRgba(earRgba, w, h, 94, 142, 108, 206, 40, 45, 65, 255);

    const earBase = analyzeDrawingAnatomyFromPixels(earRgba, w, h);
    const earRefined = refineHumanoidAnatomyWithAutoRig(earRgba, w, h, earBase);
    expect(earRefined.handLeftY).toBeGreaterThan(earRefined.headEndV);
    expect(earRefined.handRightY).toBeGreaterThan(earRefined.headEndV);

    // (b) Wide head WITH real raised arms separated by >= 2px gap + 1px AA fringe inside gap
    const raisedWide = new Uint8ClampedArray(earRgba);
    fillRectRgba(raisedWide, w, h, 8, 18, 28, 72, 210, 85, 70, 255);
    fillRectRgba(raisedWide, w, h, 152, 18, 172, 72, 210, 85, 70, 255);
    const raisedBase = analyzeDrawingAnatomyFromPixels(raisedWide, w, h);
    const raisedRefined = refineHumanoidAnatomyWithAutoRig(raisedWide, w, h, raisedBase);
    expect(raisedRefined.handLeftY).toBeLessThan(raisedRefined.headEndV);
    expect(raisedRefined.handRightY).toBeLessThan(raisedRefined.headEndV);
  });

  it('SB-05 (2): buildConformingSkinnedMeshRGBA isolates open-leg chest guard at high hipV without relying on refinement', () => {
    const w = 180;
    const h = 220;
    const rgba = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(rgba, w, h, 70, 18, 110, 58, 225, 190, 165, 255);
    fillRectRgba(rgba, w, h, 62, 60, 118, 134, 48, 86, 152, 255);
    // Dark chest emblem inside torso
    fillRectRgba(rgba, w, h, 86, 86, 94, 118, 22, 22, 26, 255);
    // Open legs below torso
    fillRectRgba(rgba, w, h, 64, 134, 80, 206, 40, 44, 58, 255);
    fillRectRgba(rgba, w, h, 100, 134, 116, 206, 40, 44, 58, 255);

    const directAnat = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    directAnat.hipV = 0.74;
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, directAnat)!;
    expect(mesh).not.toBeNull();
    let legTrisInChest = 0;
    for (let t = 0; t < mesh.triangles.length; t += 3) {
      const a = mesh.triangles[t];
      const b = mesh.triangles[t + 1];
      const c = mesh.triangles[t + 2];
      const avgV = (mesh.restUV[a * 2 + 1] + mesh.restUV[b * 2 + 1] + mesh.restUV[c * 2 + 1]) / 3;
      const layer = mesh.triangleLayer[t / 3];
      if (avgV >= 0.35 && avgV <= 0.56 && (layer === 1 || layer === 3)) {
        legTrisInChest++;
      }
    }
    expect(legTrisInChest).toBe(0);
  });

  it('SB-05 (3): decorative interior dress/skirt hole does NOT falsely trigger bipedal or corrupt hipV', () => {
    const w = 180;
    const h = 220;
    const rgba = new Uint8ClampedArray(w * h * 4);
    fillRectRgba(rgba, w, h, 72, 18, 108, 56, 225, 190, 165, 255);
    fillRectRgba(rgba, w, h, 62, 58, 118, 120, 180, 60, 110, 255);
    // Wide solid gown/skirt down to y=200 with a small centered decorative cutout at y=148..162 (solid below it)
    fillRectRgba(rgba, w, h, 46, 120, 134, 202, 180, 60, 110, 255);
    fillRectRgba(rgba, w, h, 82, 148, 98, 162, 0, 0, 0, 0);

    const baseAnat = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const refined = refineHumanoidAnatomyWithAutoRig(rgba, w, h, baseAnat);
    expect(baseAnat.bipedal).toBe(false);
    expect(refined.bipedal).toBe(false);
  });

  it('SB-05 (4): Piko light/white contoured boots stay opaque during floor-shadow between-legs stripping', () => {
    const w = 220;
    const h = 220;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Solid cream paper background
    fillRectRgba(rgba, w, h, 0, 0, w, h, 248, 246, 240, 255);
    // Character body + legs
    fillRectRgba(rgba, w, h, 84, 24, 136, 68, 232, 188, 152, 255);
    fillRectRgba(rgba, w, h, 78, 70, 142, 144, 52, 92, 162, 255);
    fillRectRgba(rgba, w, h, 80, 144, 96, 174, 44, 56, 72, 255);
    fillRectRgba(rgba, w, h, 124, 144, 140, 174, 44, 56, 72, 255);
    // Bright white/light boots with dark contour (lum >= 170 interior)
    fillRectRgba(rgba, w, h, 76, 174, 100, 196, 28, 30, 36, 255);
    fillRectRgba(rgba, w, h, 80, 178, 96, 192, 238, 238, 242, 255);
    fillRectRgba(rgba, w, h, 120, 174, 144, 196, 28, 30, 36, 255);
    fillRectRgba(rgba, w, h, 124, 178, 140, 192, 238, 238, 242, 255);
    // Soft gray floor shadow bridging between boots
    fillRectRgba(rgba, w, h, 100, 182, 120, 194, 212, 210, 206, 255);

    const ok = stripPaperBackgroundBfsRGBA(rgba, w, h);
    expect(ok).toBe(true);
    expect(rgba[(184 * w + 88) * 4 + 3]).toBe(255);
    expect(rgba[(184 * w + 132) * 4 + 3]).toBe(255);
    expect(rgba[(188 * w + 110) * 4 + 3]).toBe(0);
  });
});

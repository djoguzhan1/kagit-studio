import { describe, expect, it, vi } from 'vitest';
import {
  analyzeDrawingAnatomyFromPixels,
  deformArticulatedVertex,
  drawCharacterFacialActing,
  evaluateCartoonDancePose,
  evaluateCartoonRainWalkPose,
  renderMultiLayerRiggedCharacter,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import { buildConformingSkinnedMeshRGBA } from '../conformingMeshEngine';
import { rasterizeSkinnedMeshToRgba } from '../cpuRasterizer';
import { evaluateConformingSkinnedMesh } from '../dualQuatSkinning';
import { buildFaceBlendshapeBank } from '../faceBlendshapeEngine';
import {
  createFacialActingState,
  evaluateFaceRuntimeStateZeroGC,
  FACIAL_FRAME_BLOCK_FLOATS,
} from '../facialActingEngine';
import {
  detectFaceEyesFromPixels,
  prepareRigPackBaseRGBA,
  type RiggedCharacterPack,
} from '../skeletonSkinEngine';
import { buildUniversalCreatureMeshRGBA } from '../universalCreatureRig';
import { defaultXpbdMeshPool, resetXpbdRibbonSlot, stepXpbdRibbonSlot } from '../xpbdClothEngine';
import { buildArchetypeFixture } from './helpers/archetypeFixtures';
import type { FilmEmotionId } from '../../types/film';

function drawCircleStroke(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rad: number,
  thickness: number,
  r = 22,
  g = 20,
  b = 18
) {
  const rMin = Math.max(0, rad - thickness * 0.5);
  const rMax = rad + thickness * 0.5;
  for (let y = Math.max(0, Math.floor(cy - rMax - 1)); y <= Math.min(h - 1, Math.ceil(cy + rMax + 1)); y++) {
    for (let x = Math.max(0, Math.floor(cx - rMax - 1)); x <= Math.min(w - 1, Math.ceil(cx + rMax + 1)); x++) {
      const d = Math.hypot(x - cx, y - cy);
      if (d >= rMin && d <= rMax) {
        const o = (y * w + x) * 4;
        rgba[o] = r;
        rgba[o + 1] = g;
        rgba[o + 2] = b;
        rgba[o + 3] = 255;
      }
    }
  }
}

function drawFilledCircle(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rad: number,
  r = 22,
  g = 20,
  b = 18
) {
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
        rgba[o + 3] = 255;
      }
    }
  }
}

function drawLineStroke(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  thickness: number,
  r = 22,
  g = 20,
  b = 18
) {
  const steps = Math.max(4, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 2));
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    drawFilledCircle(rgba, w, h, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, thickness * 0.5, r, g, b);
  }
}

/**
 * Builds a realistic hand-drawn stick character on a 100% transparent canvas (`alpha === 0` interior):
 * - Open or closed ink head outline
 * - Two dark ink eye dots (or hollow eye circles)
 * - Small neutral ink mouth
 * - Stick torso, two arms, two straight legs
 */
function makeTransparentStickCharacter(opts?: {
  w?: number;
  h?: number;
  openHead?: boolean;
  hollowEyes?: boolean;
  withMouth?: boolean;
}): { rgba: Uint8ClampedArray; w: number; h: number } {
  const w = opts?.w ?? 200;
  const h = opts?.h ?? 240;
  const rgba = new Uint8ClampedArray(w * h * 4);

  // Head circle around (100, 46), radius 28 (leaves open chin gap if openHead=true)
  const headCx = w * 0.5;
  const headCy = h * 0.19;
  const headR = w * 0.14;
  if (opts?.openHead) {
    // Open top/bottom gap so fillClosedContoursRGBA leaves interior transparent
    const steps = 120;
    for (let i = 0; i < steps; i++) {
      const ang = (i / steps) * Math.PI * 2;
      // Leave a 5px chin gap at bottom (PI/2)
      if (Math.abs(ang - Math.PI * 0.5) < 0.22) continue;
      drawFilledCircle(
        rgba,
        w,
        h,
        headCx + Math.cos(ang) * headR,
        headCy + Math.sin(ang) * headR,
        1.5
      );
    }
  } else {
    drawCircleStroke(rgba, w, h, headCx, headCy, headR, 3);
  }

  // Eyes inside transparent interior
  const eyeLx = headCx - w * 0.055;
  const eyeRx = headCx + w * 0.055;
  const eyeY = headCy - h * 0.015;
  if (opts?.hollowEyes) {
    drawCircleStroke(rgba, w, h, eyeLx, eyeY, 4.5, 2);
    drawCircleStroke(rgba, w, h, eyeRx, eyeY, 4.5, 2);
  } else {
    drawFilledCircle(rgba, w, h, eyeLx, eyeY, 3.5);
    drawFilledCircle(rgba, w, h, eyeRx, eyeY, 3.5);
  }

  if (opts?.withMouth !== false) {
    drawLineStroke(rgba, w, h, headCx - 8, headCy + 13, headCx + 8, headCy + 13, 2.5);
  }

  // Neck & torso
  drawLineStroke(rgba, w, h, headCx, headCy + headR, headCx, h * 0.62, 3.5);
  // Left & Right Arms
  drawLineStroke(rgba, w, h, headCx, h * 0.36, w * 0.26, h * 0.52, 3.2);
  drawLineStroke(rgba, w, h, headCx, h * 0.36, w * 0.74, h * 0.52, 3.2);
  // Left & Right Straight Legs
  drawLineStroke(rgba, w, h, headCx, h * 0.62, w * 0.38, h * 0.92, 3.5);
  drawLineStroke(rgba, w, h, headCx, h * 0.62, w * 0.62, h * 0.92, 3.5);

  return { rgba, w, h };
}

function parseColor(raw: string): [number, number, number, number] {
  const s = raw.trim();
  if (s.startsWith('#')) {
    const hex = s.slice(1);
    if (hex.length === 6) {
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16),
        255,
      ];
    }
  }
  const rgbaMatch = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (rgbaMatch) {
    return [
      Math.round(Number(rgbaMatch[1])),
      Math.round(Number(rgbaMatch[2])),
      Math.round(Number(rgbaMatch[3])),
      rgbaMatch[4] !== undefined ? Math.round(Number(rgbaMatch[4]) * 255) : 255,
    ];
  }
  return [28, 25, 23, 255];
}

/**
 * Software-rasterizing Canvas2D context that paints lines, curves, arcs, ellipses, and fills
 * onto a real RGBA pixel buffer so tests measure genuine rendered pixel diffs.
 */
function createRasterizingCanvas2d(w: number, h: number, baseRgba?: Uint8ClampedArray) {
  const buf = new Uint8ClampedArray(w * h * 4);
  if (baseRgba) buf.set(baseRgba);

  interface State {
    fillStyle: string;
    strokeStyle: string;
    lineWidth: number;
    globalAlpha: number;
    tx: number;
    ty: number;
    rot: number;
    sx: number;
    sy: number;
    clipBox: { cx: number; cy: number; r: number } | null;
  }

  const stack: State[] = [];
  let cur: State = {
    fillStyle: '#000000',
    strokeStyle: '#000000',
    lineWidth: 1,
    globalAlpha: 1,
    tx: 0,
    ty: 0,
    rot: 0,
    sx: 1,
    sy: 1,
    clipBox: null,
  };

  let subPaths: Array<Array<{ x: number; y: number }>> = [];
  let activePath: Array<{ x: number; y: number }> = [];
  let lastArcCircle: { cx: number; cy: number; r: number } | null = null;

  const transformPt = (x: number, y: number) => {
    const sx = x * cur.sx;
    const sy = y * cur.sy;
    const c = Math.cos(cur.rot);
    const s = Math.sin(cur.rot);
    return {
      x: cur.tx + sx * c - sy * s,
      y: cur.ty + sx * s + sy * c,
    };
  };

  const blendPixel = (x: number, y: number, col: [number, number, number, number]) => {
    const ix = Math.round(x);
    const iy = Math.round(y);
    if (ix < 0 || ix >= w || iy < 0 || iy >= h) return;
    if (cur.clipBox) {
      if (Math.hypot(ix - cur.clipBox.cx, iy - cur.clipBox.cy) > cur.clipBox.r) return;
    }
    const sa = (col[3] / 255) * cur.globalAlpha;
    if (sa <= 0.004) return;
    const o = (iy * w + ix) * 4;
    const da = buf[o + 3] / 255;
    const outA = sa + da * (1 - sa);
    if (outA <= 0) return;
    buf[o] = Math.round((col[0] * sa + buf[o] * da * (1 - sa)) / outA);
    buf[o + 1] = Math.round((col[1] * sa + buf[o + 1] * da * (1 - sa)) / outA);
    buf[o + 2] = Math.round((col[2] * sa + buf[o + 2] * da * (1 - sa)) / outA);
    buf[o + 3] = Math.round(outA * 255);
  };

  const paintDisk = (cx: number, cy: number, rad: number, col: [number, number, number, number]) => {
    const r2 = rad * rad;
    for (let y = Math.floor(cy - rad); y <= Math.ceil(cy + rad); y++) {
      for (let x = Math.floor(cx - rad); x <= Math.ceil(cx + rad); x++) {
        if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r2) {
          blendPixel(x, y, col);
        }
      }
    }
  };

  const ctx = {
    get fillStyle() {
      return cur.fillStyle;
    },
    set fillStyle(v: string) {
      cur.fillStyle = v;
    },
    get strokeStyle() {
      return cur.strokeStyle;
    },
    set strokeStyle(v: string) {
      cur.strokeStyle = v;
    },
    get lineWidth() {
      return cur.lineWidth;
    },
    set lineWidth(v: number) {
      cur.lineWidth = v;
    },
    get globalAlpha() {
      return cur.globalAlpha;
    },
    set globalAlpha(v: number) {
      cur.globalAlpha = v;
    },
    lineCap: 'round',
    save: () => {
      stack.push({ ...cur, clipBox: cur.clipBox ? { ...cur.clipBox } : null });
    },
    restore: () => {
      const prev = stack.pop();
      if (prev) cur = prev;
    },
    translate: (x: number, y: number) => {
      const c = Math.cos(cur.rot);
      const s = Math.sin(cur.rot);
      cur.tx += x * cur.sx * c - y * cur.sy * s;
      cur.ty += x * cur.sx * s + y * cur.sy * c;
    },
    rotate: (a: number) => {
      cur.rot += a;
    },
    scale: (x: number, y: number) => {
      cur.sx *= x;
      cur.sy *= y;
    },
    beginPath: () => {
      subPaths = [];
      activePath = [];
      lastArcCircle = null;
    },
    closePath: () => {
      if (activePath.length > 1) {
        activePath.push({ ...activePath[0] });
      }
    },
    moveTo: (x: number, y: number) => {
      if (activePath.length > 0) subPaths.push(activePath);
      activePath = [transformPt(x, y)];
    },
    lineTo: (x: number, y: number) => {
      activePath.push(transformPt(x, y));
    },
    quadraticCurveTo: (cpx: number, cpy: number, x: number, y: number) => {
      const p0 = activePath[activePath.length - 1] ?? transformPt(0, 0);
      const p1 = transformPt(cpx, cpy);
      const p2 = transformPt(x, y);
      for (let i = 1; i <= 16; i++) {
        const t = i / 16;
        const mt = 1 - t;
        activePath.push({
          x: mt * mt * p0.x + 2 * mt * t * p1.x + t * t * p2.x,
          y: mt * mt * p0.y + 2 * mt * t * p1.y + t * t * p2.y,
        });
      }
    },
    arc: (cx: number, cy: number, r: number, a0: number, a1: number, ccw = false) => {
      const center = transformPt(cx, cy);
      lastArcCircle = { cx: center.x, cy: center.y, r: r * Math.max(Math.abs(cur.sx), Math.abs(cur.sy)) };
      let end = a1;
      if (!ccw && end < a0) end += Math.PI * 2;
      if (ccw && end > a0) end -= Math.PI * 2;
      const steps = 24;
      for (let i = 0; i <= steps; i++) {
        const a = a0 + ((end - a0) * i) / steps;
        const pt = transformPt(cx + Math.cos(a) * r, cy + Math.sin(a) * r);
        activePath.push(pt);
      }
    },
    ellipse: (cx: number, cy: number, rx: number, ry: number, _rot: number, a0: number, a1: number) => {
      const steps = 24;
      for (let i = 0; i <= steps; i++) {
        const a = a0 + ((a1 - a0) * i) / steps;
        const pt = transformPt(cx + Math.cos(a) * rx, cy + Math.sin(a) * ry);
        activePath.push(pt);
      }
    },
    clip: () => {
      if (lastArcCircle) {
        cur.clipBox = lastArcCircle;
      }
    },
    fill: () => {
      const paths = activePath.length > 0 ? [...subPaths, activePath] : subPaths;
      const col = parseColor(cur.fillStyle);
      for (const poly of paths) {
        if (poly.length < 3) continue;
        let minX = w;
        let maxX = 0;
        let minY = h;
        let maxY = 0;
        for (const p of poly) {
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y;
          if (p.y > maxY) maxY = p.y;
        }
        const ix0 = Math.max(0, Math.floor(minX));
        const ix1 = Math.min(w - 1, Math.ceil(maxX));
        const iy0 = Math.max(0, Math.floor(minY));
        const iy1 = Math.min(h - 1, Math.ceil(maxY));
        for (let py = iy0; py <= iy1; py++) {
          for (let px = ix0; px <= ix1; px++) {
            let inside = false;
            for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
              const xi = poly[i].x;
              const yi = poly[i].y;
              const xj = poly[j].x;
              const yj = poly[j].y;
              if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi) {
                inside = !inside;
              }
            }
            if (inside) blendPixel(px, py, col);
          }
        }
      }
    },
    stroke: () => {
      const paths = activePath.length > 0 ? [...subPaths, activePath] : subPaths;
      const col = parseColor(cur.strokeStyle);
      const rad = Math.max(0.6, cur.lineWidth * 0.5);
      for (const poly of paths) {
        for (let i = 1; i < poly.length; i++) {
          const p0 = poly[i - 1];
          const p1 = poly[i];
          const steps = Math.max(2, Math.ceil(Math.hypot(p1.x - p0.x, p1.y - p0.y) * 2));
          for (let s = 0; s <= steps; s++) {
            const t = s / steps;
            paintDisk(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t, rad, col);
          }
        }
      }
    },
    drawImage: () => {},
    fillRect: () => {},
    clearRect: () => {},
    transform: () => {},
  } as unknown as CanvasRenderingContext2D;

  return { ctx, buf };
}

function countDiffPixels(a: Uint8ClampedArray, b: Uint8ClampedArray, threshold = 18): number {
  let diff = 0;
  for (let i = 0; i < a.length; i += 4) {
    const delta =
      Math.abs(a[i] - b[i]) +
      Math.abs(a[i + 1] - b[i + 1]) +
      Math.abs(a[i + 2] - b[i + 2]) +
      Math.abs(a[i + 3] - b[i + 3]);
    if (delta > threshold) diff++;
  }
  return diff;
}

function makeStickPack(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  overrides?: { eyesFound?: boolean; hasDrawnMouth?: boolean }
): RiggedCharacterPack {
  const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
  const base = prepareRigPackBaseRGBA(rgba, w, h, anatomy);
  const mockCanvas = {
    width: w,
    height: h,
    getContext: () => ({
      getImageData: () => ({ data: base.filledRgba, width: w, height: h }),
    }),
  } as unknown as HTMLCanvasElement;

  const eyes =
    overrides?.eyesFound === false
      ? {
          found: false,
          left: { x: base.anatomy.headCenterX - 0.06, y: base.anatomy.headCenterY - 0.015 },
          right: { x: base.anatomy.headCenterX + 0.06, y: base.anatomy.headCenterY - 0.015 },
          radius: 0.025,
        }
      : base.eyes;

  return {
    filledCanvas: mockCanvas,
    nightFilledCanvas: mockCanvas,
    sourceCanvas: mockCanvas,
    anatomy: base.anatomy,
    eyes,
    parts: {} as RiggedCharacterPack['parts'],
    useMultiPart: false,
    archetype: base.archetype,
    creatureClass: 'humanoid',
    faceFillColor: base.faceFillColor,
    inkColor: base.inkColor,
    hasDrawnMouth: overrides?.hasDrawnMouth ?? base.hasDrawnMouth,
    skinnedMesh: null,
    silhouetteMesh: null,
    autoRigReport: base.autoRigReport,
  };
}

describe('Defect 3 & M3: Transparent-Canvas Eye Detection, 6-Emotion Facial Acting, Piecewise-Linear Leg Fallback & Night-Halo Cleanup', () => {
  it('1. detectFaceEyesFromPixels and prepareRigPackBaseRGBA reliably find eyes on transparent-canvas stick characters and zero RGB on alpha=0 patches', () => {
    // (a) Stick figure with filled dark eye dots on transparent canvas (open head so interior stays a===0)
    const openStick = makeTransparentStickCharacter({ openHead: true, hollowEyes: false });
    const openAnat = analyzeDrawingAnatomyFromPixels(openStick.rgba, openStick.w, openStick.h);
    const openEyes = detectFaceEyesFromPixels(openStick.rgba, openStick.w, openStick.h, openAnat);
    expect(openEyes.found).toBe(true);
    expect(openEyes.left.x).toBeLessThan(openAnat.headCenterX);
    expect(openEyes.right.x).toBeGreaterThan(openAnat.headCenterX);
    expect(Math.abs(openEyes.left.y - openEyes.right.y)).toBeLessThan(0.03);

    // (b) Stick figure with hollow circle eyes on transparent canvas
    const hollowStick = makeTransparentStickCharacter({ openHead: true, hollowEyes: true });
    const hollowAnat = analyzeDrawingAnatomyFromPixels(hollowStick.rgba, hollowStick.w, hollowStick.h);
    const hollowEyes = detectFaceEyesFromPixels(hollowStick.rgba, hollowStick.w, hollowStick.h, hollowAnat);
    expect(hollowEyes.found).toBe(true);
    expect(hollowEyes.right.x - hollowEyes.left.x).toBeGreaterThan(0.06);

    // (c) Closed-head stick figure through prepareRigPackBaseRGBA: eyes.found === true and zero RGB when alpha === 0
    const closedStick = makeTransparentStickCharacter({ openHead: false, hollowEyes: false });
    // Inject stray non-zero RGB on an alpha=0 pixel to verify prepareRigPackBaseRGBA cleans it
    closedStick.rgba[0] = 250;
    closedStick.rgba[1] = 244;
    closedStick.rgba[2] = 232;
    closedStick.rgba[3] = 0;

    const closedAnat = analyzeDrawingAnatomyFromPixels(closedStick.rgba, closedStick.w, closedStick.h);
    const base = prepareRigPackBaseRGBA(closedStick.rgba, closedStick.w, closedStick.h, closedAnat);
    expect(base.eyes.found).toBe(true);
    expect(base.filledRgba[0]).toBe(0);
    expect(base.filledRgba[1]).toBe(0);
    expect(base.filledRgba[2]).toBe(0);
    expect(base.filledRgba[3]).toBe(0);

    let dirtyRgbCount = 0;
    let totalOpaquePixels = 0;
    for (const part of Object.values(base.partsRgba)) {
      const { rgba, darkRgba } = part;
      for (let i = 0; i < rgba.length; i += 4) {
        if (rgba[i + 3] === 0) {
          if (rgba[i] !== 0 || rgba[i + 1] !== 0 || rgba[i + 2] !== 0) dirtyRgbCount++;
        } else {
          totalOpaquePixels++;
        }
        if (darkRgba[i + 3] === 0) {
          if (darkRgba[i] !== 0 || darkRgba[i + 1] !== 0 || darkRgba[i + 2] !== 0) dirtyRgbCount++;
        }
      }
    }
    expect(dirtyRgbCount).toBe(0);
    expect(totalOpaquePixels).toBeGreaterThan(0);
  }, 15_000);

  it('2a. openHead / dot_ink line-art stick figure renders distinct emotion diffs via cpuRasterizer/facialActingEngine with 0 Canvas2D stickers and 0 opaque #FAF3E4 interior fill', () => {
    const stick = makeTransparentStickCharacter({ openHead: true, hollowEyes: false, withMouth: true });
    const anatomy = analyzeDrawingAnatomyFromPixels(stick.rgba, stick.w, stick.h);
    const mesh = buildConformingSkinnedMeshRGBA(stick.rgba, stick.w, stick.h, anatomy);
    expect(mesh).not.toBeNull();
    if (!mesh) return;

    expect(mesh.facialProfile).toBeDefined();
    expect(mesh.facialProfile!.capability.eyeCapability).toBe('dot_ink');
    expect(mesh.facialProfile!.isTransparentLineart).toBe(true);

    const bank = buildFaceBlendshapeBank(mesh, {
      facialProfile: mesh.facialProfile!,
      drawW: stick.w,
      drawH: stick.h,
    });
    expect(bank.headVertexCount).toBeGreaterThan(0);

    const emotions: FilmEmotionId[] = ['tired', 'angry', 'determined', 'happy', 'surprised'];
    const basePose: ArticulatedCartoonPose = {
      ...evaluateCartoonRainWalkPose(0, anatomy, 24, 'natural', 0),
      hipShiftX: 0,
      hipLiftY: 0,
      squashX: 1,
      squashY: 1,
      torsoLeanRad: 0,
      chestCounterRad: 0,
      headTiltRad: 0,
      headLagY: 0,
      headTurnX: 0,
      leftArmAngle: 0,
      rightArmAngle: 0,
      leftLegStride: 0,
      rightLegStride: 0,
      leftFootLift: 0,
      rightFootLift: 0,
      mouthOpen: 0,
      viseme: 'closed',
      blink: 0,
      facing: 1,
    };
    const bounds = { x: 0, y: 0, w: stick.w, h: stick.h };
    const evBase = evaluateConformingSkinnedMesh(mesh, anatomy, basePose, bounds);

    // Verify FC-13: drawCharacterFacialActing emits 0 Canvas2D stickers when facialProfile is active
    const stickerOps: string[] = [];
    const spyCtx = {
      save: vi.fn(),
      restore: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      scale: vi.fn(),
      beginPath: vi.fn(),
      closePath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      quadraticCurveTo: vi.fn(),
      arc: vi.fn(() => stickerOps.push('arc')),
      ellipse: vi.fn(() => stickerOps.push('ellipse')),
      fill: vi.fn(),
      stroke: vi.fn(),
      clip: vi.fn(),
    } as unknown as CanvasRenderingContext2D;
    const stickPackWithMesh: RiggedCharacterPack = {
      ...makeStickPack(stick.rgba, stick.w, stick.h, { eyesFound: true, hasDrawnMouth: true }),
      useMultiPart: true,
      skinnedMesh: mesh,
      useGpuFacePipeline: true,
    };
    drawCharacterFacialActing(spyCtx, stickPackWithMesh, {
      blink: 0.6,
      emotion: 'happy',
      eyeLeadX: 0.25,
      headMap: (u, v) => ({ x: u * stick.w, y: v * stick.h }),
      actorW: stick.w,
      headRot: 0,
      mouthOpen: 0,
    });
    expect(stickerOps).toHaveLength(0);

    const renderEmotionCpu = (emotion: FilmEmotionId): Uint8ClampedArray => {
      const state = createFacialActingState();
      const f32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
      const u32 = new Uint32Array(f32.buffer);
      evaluateFaceRuntimeStateZeroGC(
        state,
        {
          profile: mesh.facialProfile!,
          auxAtlas: mesh.faceAuxAtlas ?? null,
          timeSec: 0.1,
          emotion,
          viseme: 'closed',
          mouthOpen: 0,
          headYawRad: 0,
          lookAtX: 0,
          actorSquashY: 1,
          collarU: anatomy.neckX,
          collarV: bank.collarV,
          headCenterV: anatomy.headCenterY,
          headRadiusV: Math.max(0.08, Math.abs(anatomy.headEndV - anatomy.headCenterY)),
          rowsPerChannel: bank.rowsPerChannel,
        },
        f32,
        u32
      );
      // u_backHeadFillColor strictly zeroed on transparent_lineart
      expect(f32[96]).toBe(0);
      expect(f32[97]).toBe(0);
      expect(f32[98]).toBe(0);
      expect(f32[99]).toBe(0);

      const outRgba = new Uint8ClampedArray(stick.w * stick.h * 4);
      rasterizeSkinnedMeshToRgba(
        stick.rgba,
        stick.w,
        stick.h,
        mesh,
        evBase.positions,
        outRgba,
        stick.w,
        stick.h,
        0,
        0,
        {
          bounds,
          gpuBones: evBase.gpuBones,
          faceRuntime: {
            morphWeights: f32.subarray(0, 32),
            faceMorphBank: bank,
            cpuBasisTable: bank.cpuBasisTable,
            faceAuxAtlas: mesh.faceAuxAtlas ?? null,
            facialFrameBlockF32: f32,
            facialFrameBlockU32: u32,
            isTransparentLineart: true,
            useCallerPositions: false,
          },
        }
      );

      // Verify 0 opaque #FAF3E4 interior fill pixels and 0 dirty RGB on alpha=0 pixels inside transparent head
      let opaqueBeigeCount = 0;
      let dirtyRgbCount = 0;
      const headCx = stick.w * 0.5;
      const headCy = stick.h * 0.19;
      for (let y = 0; y < stick.h; y++) {
        for (let x = 0; x < stick.w; x++) {
          const o = (y * stick.w + x) * 4;
          const r = outRgba[o];
          const g = outRgba[o + 1];
          const b = outRgba[o + 2];
          const a = outRgba[o + 3];
          if (a === 0) {
            if (r !== 0 || g !== 0 || b !== 0) dirtyRgbCount++;
          } else if (Math.hypot(x - headCx, y - headCy) < stick.w * 0.12) {
            if (r > 230 && g > 220 && b > 200 && a > 20) {
              opaqueBeigeCount++;
            }
          }
        }
      }
      expect(opaqueBeigeCount).toBe(0);
      expect(dirtyRgbCount).toBe(0);
      return outRgba;
    };

    const neutralBuf = renderEmotionCpu('neutral');
    const renderedByEmotion = new Map<FilmEmotionId, Uint8ClampedArray>();

    for (const emotion of emotions) {
      const buf = renderEmotionCpu(emotion);
      renderedByEmotion.set(emotion, buf);
      const diffVsNeutral = countDiffPixels(buf, neutralBuf);
      expect(diffVsNeutral, `openHead ${emotion} should visibly differ from neutral via M=32 morphs`).toBeGreaterThan(25);
    }

    for (let i = 0; i < emotions.length; i++) {
      for (let j = i + 1; j < emotions.length; j++) {
        const eA = emotions[i];
        const eB = emotions[j];
        const pairDiff = countDiffPixels(renderedByEmotion.get(eA)!, renderedByEmotion.get(eB)!);
        expect(pairDiff, `openHead ${eA} vs ${eB} must be distinct`).toBeGreaterThan(20);
      }
    }
  });

  it('2b. truly faceless character (eyeCapability: none & C_none_or_occluded) emits 0 synthetic eye/brow/mouth sticker pixels while expressing via cranial tilt, squash-stretch & XPBD', () => {
    const faceless = buildArchetypeFixture('A10_watercolor_faceless');
    const anatomy = analyzeDrawingAnatomyFromPixels(faceless.rgba, faceless.width, faceless.height);
    const mesh = buildUniversalCreatureMeshRGBA(
      faceless.rgba,
      faceless.width,
      faceless.height,
      anatomy,
      'amorphous_vehicle'
    );
    expect(mesh).not.toBeNull();
    if (!mesh) return;

    const profile = mesh.facialProfile!;
    expect(profile).toBeDefined();
    expect(profile.capability.eyeCapability).toBe('none');
    expect(profile.capability.hasExplicitFace).toBe(false);
    expect(profile.mouthRealityMode).toBe('C_none_or_occluded');

    const state = createFacialActingState();
    const f32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
    const u32 = new Uint32Array(f32.buffer);
    evaluateFaceRuntimeStateZeroGC(
      state,
      {
        profile,
        auxAtlas: mesh.faceAuxAtlas ?? null,
        timeSec: 0.4,
        emotion: 'happy',
        viseme: 'AA',
        mouthOpen: 0.85,
        vocalEnergy: 0.85,
        actorSquashY: 0.82,
      },
      f32,
      u32
    );

    // Zero hallucinated facial morphs or eye/mouth stickers
    let morphSum = 0;
    for (let m = 0; m < 32; m++) morphSum += Math.abs(f32[m]);
    expect(morphSum).toBe(0);
    expect(u32[113]).toBe(0); // eyeCount === 0
    expect(u32[114]).toBe(2); // C_none_or_occluded

    // Cranial squash-stretch preserves volume (sx * sy * sz === 1) without synthetic face stickers
    expect(state.syHead).toBeLessThan(1.0);
    expect(state.sxHead).toBeGreaterThan(1.0);
    expect(state.sxHead * state.syHead * state.szHead).toBeCloseTo(1.0, 4);
    expect(state.syllabicImpulse).toBeGreaterThan(0.8);

    // Render across emotions & speech via renderMultiLayerRiggedCharacter and verify 0 Canvas2D sticker draws
    const mockCanvas = {
      width: faceless.width,
      height: faceless.height,
      getContext: () => ({
        getImageData: () => ({ data: faceless.rgba, width: faceless.width, height: faceless.height }),
      }),
    } as unknown as HTMLCanvasElement;
    const facelessPack: RiggedCharacterPack = {
      filledCanvas: mockCanvas,
      nightFilledCanvas: mockCanvas,
      sourceCanvas: mockCanvas,
      anatomy,
      eyes: { found: false, left: { x: 0.45, y: 0.3 }, right: { x: 0.55, y: 0.3 }, radius: 0.02 },
      parts: {} as RiggedCharacterPack['parts'],
      useMultiPart: false,
      archetype: 'floater',
      creatureClass: 'amorphous_vehicle',
      faceFillColor: '#4874A8',
      inkColor: '#1C1917',
      hasDrawnMouth: false,
      skinnedMesh: mesh,
      silhouetteMesh: null,
      useGpuFacePipeline: true,
    };

    const stickerOps: string[] = [];
    const { ctx } = createRasterizingCanvas2d(faceless.width, faceless.height);
    const wrappedCtx = new Proxy(ctx, {
      get(target, prop) {
        if (prop === 'ellipse' || prop === 'arc') {
          return (...args: unknown[]) => {
            stickerOps.push(String(prop));
            return (target[prop as keyof CanvasRenderingContext2D] as (...a: unknown[]) => unknown)(...args);
          };
        }
        const v = Reflect.get(target, prop, target);
        return typeof v === 'function' ? v.bind(target) : v;
      },
    }) as CanvasRenderingContext2D;

    const danceHappy = evaluateCartoonDancePose(0.4, null, 24, 'joy');
    danceHappy.mouthOpen = 0.85;
    danceHappy.viseme = 'AA';
    const danceNeutral = evaluateCartoonDancePose(0.0, null, 24, 'cool');
    renderMultiLayerRiggedCharacter(
      wrappedCtx,
      facelessPack,
      danceHappy,
      { x: 0, y: 0, w: faceless.width, h: faceless.height },
      { forceCpuRaster: true, emotion: 'happy', timeSec: 0.4 }
    );
    expect(stickerOps).toHaveLength(0);

    // Direct CPU rasterizer check: 0 synthetic beige/red/white sticker pixels in face interior
    const bounds = { x: 0, y: 0, w: faceless.width, h: faceless.height };
    const outHappy = new Uint8ClampedArray(faceless.width * faceless.height * 4);
    const posIdent = new Float32Array(mesh.vertexCount * 2);
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      posIdent[vi * 2] = mesh.restUV[vi * 2] * faceless.width;
      posIdent[vi * 2 + 1] = mesh.restUV[vi * 2 + 1] * faceless.height;
    }
    rasterizeSkinnedMeshToRgba(
      faceless.rgba,
      faceless.width,
      faceless.height,
      mesh,
      posIdent,
      outHappy,
      faceless.width,
      faceless.height,
      0,
      0,
      {
        bounds,
        faceRuntime: {
          facialFrameBlockF32: f32,
          facialFrameBlockU32: u32,
          faceAuxAtlas: mesh.faceAuxAtlas ?? null,
          useCallerPositions: true,
        },
      }
    );
    let syntheticStickerPixels = 0;
    for (let i = 0; i < outHappy.length; i += 4) {
      if (outHappy[i + 3] < 20) continue;
      const r = outHappy[i];
      const g = outHappy[i + 1];
      const b = outHappy[i + 2];
      // Faceless watercolor is blue-teal; any beige #FAF3E4, red mouth #7E1D15/#E54D2E, or white #FFFFFF sticker would stand out
      const isBeigeSticker = r > 225 && g > 210 && b > 185;
      const isRedMouthSticker = r > 110 && g < 60 && b < 60;
      const isWhiteCatchlight = r > 240 && g > 240 && b > 235;
      if (isBeigeSticker || isRedMouthSticker || isWhiteCatchlight) {
        syntheticStickerPixels++;
      }
    }
    expect(syntheticStickerPixels).toBe(0);

    // Emotion & speech express cleanly through cranial tilt/squash & secondary XPBD impulse
    expect(Math.abs(danceHappy.headTiltRad - danceNeutral.headTiltRad)).toBeGreaterThan(0.01);
    const slotQuiet = defaultXpbdMeshPool.getOrCreate('faceless_quiet_test', 6, 5, 0, 4);
    const slotSpeak = defaultXpbdMeshPool.getOrCreate('faceless_speak_test', 6, 5, 0, 4);
    resetXpbdRibbonSlot(slotQuiet, 110, 70, 12, 220);
    resetXpbdRibbonSlot(slotSpeak, 110, 70, 12, 220);
    let quietPts = stepXpbdRibbonSlot(slotQuiet, {
      anchorX: 110,
      anchorY: 70,
      windX: 0,
      timeSec: 1 / 60,
      floorY: 260,
      segmentLength: 12,
      charScalePx: 220,
      syllabicImpulse: 0,
    });
    let speakPts = stepXpbdRibbonSlot(slotSpeak, {
      anchorX: 110 + Math.sin(danceHappy.headTiltRad) * 8,
      anchorY: 70,
      windX: 0,
      timeSec: 1 / 60,
      floorY: 260,
      segmentLength: 12,
      charScalePx: 220,
      syllabicImpulse: state.syllabicImpulse,
    });
    for (let f = 2; f <= 8; f++) {
      quietPts = stepXpbdRibbonSlot(slotQuiet, {
        anchorX: 110,
        anchorY: 70,
        windX: 0,
        timeSec: f / 60,
        floorY: 260,
        segmentLength: 12,
        charScalePx: 220,
        syllabicImpulse: 0,
      });
      speakPts = stepXpbdRibbonSlot(slotSpeak, {
        anchorX: 110 + Math.sin(danceHappy.headTiltRad) * 8,
        anchorY: 70,
        windX: 0,
        timeSec: f / 60,
        floorY: 260,
        segmentLength: 12,
        charScalePx: 220,
        syllabicImpulse: state.syllabicImpulse,
      });
    }
    const tipDiff = Math.hypot(speakPts[5].x - quietPts[5].x, speakPts[5].y - quietPts[5].y);
    expect(tipDiff).toBeGreaterThan(0.5);
  });

  it('3. deformArticulatedVertex non-useMultiPart leg articulation stays piecewise linear around kneeV (no cubic S-wave mid-shaft bowing)', () => {
    const stick = makeTransparentStickCharacter({ openHead: false });
    const anatomy = analyzeDrawingAnatomyFromPixels(stick.rgba, stick.w, stick.h);
    const pose: ArticulatedCartoonPose = {
      ...evaluateCartoonRainWalkPose(0.28, anatomy, 24, 'natural', 0),
      hipShiftX: 0,
      hipLiftY: 0,
      squashX: 1,
      squashY: 1,
      torsoLeanRad: 0,
      chestCounterRad: 0,
      headTiltRad: 0,
      headLagY: 0,
      headTurnX: 0,
      leftLegStride: 0.85,
      leftFootLift: 0,
      rightLegStride: -0.75,
      rightFootLift: 0.65,
    };

    const hipV = anatomy.hipV;
    const gV = anatomy.groundV;
    const kneeV = (hipV + gV) * 0.5;

    // Check both left (planted) and right (swinging) legs along thigh and shin separately
    for (const uLeg of [anatomy.centerX - 0.1, anatomy.centerX + 0.1]) {
      const pHip = deformArticulatedVertex(uLeg, hipV + 0.0001, anatomy, pose, 0, 0);
      const pThighMid = deformArticulatedVertex(uLeg, (hipV + kneeV) * 0.5, anatomy, pose, 0, 0);
      const pKnee = deformArticulatedVertex(uLeg, kneeV, anatomy, pose, 0, 0);
      const pShinMid = deformArticulatedVertex(uLeg, (kneeV + gV) * 0.5, anatomy, pose, 0, 0);
      const pAnkle = deformArticulatedVertex(uLeg, gV, anatomy, pose, 0, 0);

      // Midpoint of thigh must sit strictly on the segment Hip -> Knee (zero S-curve bowing!)
      const expectedThighMidX = (pHip.x + pKnee.x) * 0.5;
      const expectedThighMidY = (pHip.y + pKnee.y) * 0.5;
      expect(Math.hypot(pThighMid.x - expectedThighMidX, pThighMid.y - expectedThighMidY)).toBeLessThan(5e-4);

      // Midpoint of shin must sit strictly on the segment Knee -> Ankle (zero S-curve bowing!)
      const expectedShinMidX = (pKnee.x + pAnkle.x) * 0.5;
      const expectedShinMidY = (pKnee.y + pAnkle.y) * 0.5;
      expect(Math.hypot(pShinMid.x - expectedShinMidX, pShinMid.y - expectedShinMidY)).toBeLessThan(5e-4);
    }
  });

  it('4. renderMultiLayerRiggedCharacter eliminates the bright pale 8-offset sticker halo on night scenes', () => {
    const stick = makeTransparentStickCharacter({ openHead: false });
    const anatomy = analyzeDrawingAnatomyFromPixels(stick.rgba, stick.w, stick.h);
    const base = prepareRigPackBaseRGBA(stick.rgba, stick.w, stick.h, anatomy);
    const darkBg = new Uint8ClampedArray(260 * 260 * 4);
    for (let i = 0; i < 260 * 260; i++) {
      darkBg[i * 4] = 10;
      darkBg[i * 4 + 1] = 12;
      darkBg[i * 4 + 2] = 20;
      darkBg[i * 4 + 3] = 255;
    }

    const parts = {} as RiggedCharacterPack['parts'];
    for (const key of ['head', 'torso', 'arm_l', 'arm_r', 'leg_l', 'leg_r'] as const) {
      const p = base.partsRgba[key];
      parts[key] = {
        id: key,
        canvas: {} as HTMLCanvasElement,
        darkCanvas: {} as HTMLCanvasElement,
        croppedPatch: {
          cropX: p.cropX,
          cropY: p.cropY,
          cropW: p.cropW,
          cropH: p.cropH,
          cropU0: p.cropU0,
          cropV0: p.cropV0,
          cropU1: p.cropU1,
          cropV1: p.cropV1,
          rgba: p.rgba,
          darkRgba: p.darkRgba,
        },
        u0: p.u0,
        v0: p.v0,
        u1: p.u1,
        v1: p.v1,
        root: p.root,
        mid: p.mid,
        end: p.end,
        pixelCount: p.pixelCount,
      };
    }

    const mockCanvas = { width: stick.w, height: stick.h } as HTMLCanvasElement;
    const multiLayerPack: RiggedCharacterPack = {
      filledCanvas: mockCanvas,
      nightFilledCanvas: mockCanvas,
      sourceCanvas: mockCanvas,
      anatomy: base.anatomy,
      eyes: base.eyes,
      parts,
      useMultiPart: true,
      archetype: 'humanoid',
      creatureClass: 'humanoid',
      faceFillColor: base.faceFillColor,
      inkColor: base.inkColor,
      hasDrawnMouth: base.hasDrawnMouth,
      skinnedMesh: null,
      silhouetteMesh: null,
    };

    const compositeOpsSeen: string[] = [];
    const fillStylesSeen: string[] = [];
    const { ctx } = createRasterizingCanvas2d(260, 260, darkBg);
    const origFillStyleDesc = Object.getOwnPropertyDescriptor(ctx, 'fillStyle')!;
    Object.defineProperty(ctx, 'fillStyle', {
      get: () => origFillStyleDesc.get!.call(ctx),
      set: (v: string) => {
        fillStylesSeen.push(v);
        origFillStyleDesc.set!.call(ctx, v);
      },
    });
    let curGco = 'source-over';
    Object.defineProperty(ctx, 'globalCompositeOperation', {
      get: () => curGco,
      set: (v: string) => {
        curGco = v;
        compositeOpsSeen.push(v);
      },
    });

    const origDoc = (globalThis as { document?: unknown }).document;
    (globalThis as { document?: unknown }).document = {
      createElement: (tag: string) => {
        if (tag !== 'canvas') return {};
        const c: { width: number; height: number; getContext: () => unknown } = {
          width: 1,
          height: 1,
          getContext: () => ({
            createImageData: (cw: number, ch: number) => ({
              width: cw,
              height: ch,
              data: new Uint8ClampedArray(cw * ch * 4),
            }),
            putImageData: () => {},
          }),
        };
        return c;
      },
    };

    try {
      const pose = evaluateCartoonRainWalkPose(0.2, anatomy, 24, 'natural', 0);
      renderMultiLayerRiggedCharacter(
        ctx,
        multiLayerPack,
        pose,
        { x: 30, y: 30, w: 200, h: 200 },
        { nightHalo: true, emotion: 'neutral', forceCpuRaster: true }
      );
    } finally {
      if (origDoc === undefined) {
        delete (globalThis as { document?: unknown }).document;
      } else {
        (globalThis as { document?: unknown }).document = origDoc;
      }
    }

    // The pale 8-offset sticker halo ('rgba(250, 244, 228, 0.45)' / 'rgba(245, 208, 138, 0.36)') must never be drawn
    expect(fillStylesSeen.some((s) => s.includes('250, 244, 228'))).toBe(false);
    expect(fillStylesSeen.some((s) => s.includes('245, 208, 138'))).toBe(false);
    expect(compositeOpsSeen.includes('source-in')).toBe(false);
  });
});

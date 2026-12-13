import { describe, expect, it } from 'vitest';
import {
  analyzeAutoRigRGBA,
  SECONDARY_CHAIN_MATERIAL_PRESETS,
} from '../autoRigSetupEngine';
import { analyzeDrawingAnatomyFromPixels } from '../cartoonMotionEngine';
import {
  compileDirectorPromptToFilmGraph,
  DIRECTOR_PRESETS,
  evaluateAndRenderFilmSecondaryChains,
  evaluateCharacterPose25D,
  prepare25DActorPassData,
} from '../film25dEngine';
import type { RiggedCharacterPack } from '../skeletonSkinEngine';

function paintRect(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number
): void {
  const ix0 = Math.max(0, Math.floor(x0));
  const ix1 = Math.min(w - 1, Math.ceil(x1));
  const iy0 = Math.max(0, Math.floor(y0));
  const iy1 = Math.min(h - 1, Math.ceil(y1));
  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      const o = (y * w + x) * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = 255;
    }
  }
}

function paintCircle(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rad: number,
  r: number,
  g: number,
  b: number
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
        rgba[o + 3] = 255;
      }
    }
  }
}

function paintThickLine(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  rad: number,
  r: number,
  g: number,
  b: number
): void {
  const steps = Math.max(2, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 1.5));
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    paintCircle(rgba, w, h, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, rad, r, g, b);
  }
}

function withMockCanvasEnv<T>(
  fn: (helpers: {
    makeCanvasFromRgba: (rgba: Uint8ClampedArray, w: number, h: number) => HTMLCanvasElement;
    createTrackingCtx: () => {
      ctx: CanvasRenderingContext2D;
      ops: string[];
      fillColors: string[];
    };
  }) => T
): T {
  const prevDoc = (globalThis as Record<string, unknown>).document;
  const prevImgData = (globalThis as Record<string, unknown>).ImageData;

  class MockImageData {
    data: Uint8ClampedArray;
    width: number;
    height: number;
    constructor(dataOrW: Uint8ClampedArray | number, wOrH: number, hOpt?: number) {
      if (typeof dataOrW === 'number') {
        this.width = dataOrW;
        this.height = wOrH;
        this.data = new Uint8ClampedArray(this.width * this.height * 4);
      } else {
        this.data = dataOrW;
        this.width = wOrH;
        this.height = hOpt ?? Math.floor(dataOrW.length / (4 * Math.max(1, wOrH)));
      }
    }
  }

  function makeCanvas(w = 180, h = 180) {
    const ops: string[] = [];
    const fillColors: string[] = [];
    const state = {
      width: w,
      height: h,
      _buf: new Uint8ClampedArray(w * h * 4),
      _ops: ops,
      _fillColors: fillColors,
      _ctx: null as CanvasRenderingContext2D | null,
      ensureBuf() {
        const need = Math.max(1, state.width) * Math.max(1, state.height) * 4;
        if (state._buf.length !== need) {
          state._buf = new Uint8ClampedArray(need);
        }
      },
      getContext(kind?: string): CanvasRenderingContext2D | null {
        if (kind && kind !== '2d') return null;
        state.ensureBuf();
        if (state._ctx) return state._ctx;
        const gradStub = { addColorStop() {} };
        const ctx: Record<string, unknown> = {
          canvas: state,
          fillStyle: '#000',
          strokeStyle: '#000',
          lineWidth: 1,
          lineCap: 'round',
          lineJoin: 'round',
          font: '12px sans-serif',
          textAlign: 'left',
          globalAlpha: 1,
          globalCompositeOperation: 'source-over',
          imageSmoothingEnabled: true,
          save() { ops.push('save'); },
          restore() { ops.push('restore'); },
          translate() { ops.push('translate'); },
          rotate() { ops.push('rotate'); },
          scale() { ops.push('scale'); },
          transform() { ops.push('transform'); },
          setTransform() { ops.push('setTransform'); },
          beginPath() { ops.push('beginPath'); },
          closePath() { ops.push('closePath'); },
          moveTo() { ops.push('moveTo'); },
          lineTo() { ops.push('lineTo'); },
          quadraticCurveTo() { ops.push('quadraticCurveTo'); },
          bezierCurveTo() { ops.push('bezierCurveTo'); },
          arc() { ops.push('arc'); },
          ellipse() { ops.push('ellipse'); },
          roundRect() { ops.push('roundRect'); },
          rect() { ops.push('rect'); },
          clip() { ops.push('clip'); },
          fill() {
            ops.push('fill');
            fillColors.push(String(ctx.fillStyle));
          },
          stroke() { ops.push('stroke'); },
          setLineDash() {},
          measureText(t: string) { return { width: t.length * 7 }; },
          fillText() { ops.push('fillText'); },
          createLinearGradient() { return gradStub; },
          createRadialGradient() { return gradStub; },
          fillRect() {
            ops.push('fillRect');
            fillColors.push(String(ctx.fillStyle));
          },
          clearRect() {
            state.ensureBuf();
            state._buf.fill(0);
            ops.push('clearRect');
          },
          createImageData(iw: number, ih: number) {
            return new MockImageData(iw, ih);
          },
          getImageData(sx = 0, sy = 0, sw = state.width, sh = state.height) {
            state.ensureBuf();
            const out = new Uint8ClampedArray(sw * sh * 4);
            for (let y = 0; y < sh; y++) {
              const yy = sy + y;
              if (yy < 0 || yy >= state.height) continue;
              for (let x = 0; x < sw; x++) {
                const xx = sx + x;
                if (xx < 0 || xx >= state.width) continue;
                const so = (yy * state.width + xx) * 4;
                const doff = (y * sw + x) * 4;
                out[doff] = state._buf[so];
                out[doff + 1] = state._buf[so + 1];
                out[doff + 2] = state._buf[so + 2];
                out[doff + 3] = state._buf[so + 3];
              }
            }
            return new MockImageData(out, sw, sh);
          },
          putImageData(img: MockImageData, dx = 0, dy = 0) {
            state.ensureBuf();
            ops.push('putImageData');
            for (let y = 0; y < img.height; y++) {
              const ty = dy + y;
              if (ty < 0 || ty >= state.height) continue;
              for (let x = 0; x < img.width; x++) {
                const tx = dx + x;
                if (tx < 0 || tx >= state.width) continue;
                const so = (y * img.width + x) * 4;
                const doff = (ty * state.width + tx) * 4;
                state._buf[doff] = img.data[so];
                state._buf[doff + 1] = img.data[so + 1];
                state._buf[doff + 2] = img.data[so + 2];
                state._buf[doff + 3] = img.data[so + 3];
              }
            }
          },
          drawImage(src: { _buf?: Uint8ClampedArray; width?: number; height?: number }, ...args: number[]) {
            state.ensureBuf();
            ops.push('drawImage');
            if (!src || !src._buf) return;
            const sw = src.width || state.width;
            const sh = src.height || state.height;
            let dx = 0;
            let dy = 0;
            let dw = state.width;
            let dh = state.height;
            if (args.length === 2) {
              dx = Math.round(args[0]);
              dy = Math.round(args[1]);
              dw = sw;
              dh = sh;
            } else if (args.length >= 4 && args.length < 8) {
              dx = Math.round(args[0]);
              dy = Math.round(args[1]);
              dw = Math.max(1, Math.round(args[2]));
              dh = Math.max(1, Math.round(args[3]));
            } else if (args.length >= 8) {
              dx = Math.round(args[4]);
              dy = Math.round(args[5]);
              dw = Math.max(1, Math.round(args[6]));
              dh = Math.max(1, Math.round(args[7]));
            }
            for (let y = 0; y < dh; y++) {
              const ty = dy + y;
              if (ty < 0 || ty >= state.height) continue;
              const sy = Math.min(sh - 1, Math.floor((y * sh) / dh));
              for (let x = 0; x < dw; x++) {
                const tx = dx + x;
                if (tx < 0 || tx >= state.width) continue;
                const sx = Math.min(sw - 1, Math.floor((x * sw) / dw));
                const so = (sy * sw + sx) * 4;
                if (src._buf[so + 3] === 0) continue;
                const doff = (ty * state.width + tx) * 4;
                state._buf[doff] = src._buf[so];
                state._buf[doff + 1] = src._buf[so + 1];
                state._buf[doff + 2] = src._buf[so + 2];
                state._buf[doff + 3] = src._buf[so + 3];
              }
            }
          },
        };
        state._ctx = ctx as unknown as CanvasRenderingContext2D;
        return state._ctx;
      },
    };
    return state as unknown as HTMLCanvasElement & { _buf: Uint8ClampedArray; _ops: string[]; _fillColors: string[] };
  }

  (globalThis as Record<string, unknown>).ImageData = MockImageData;
  (globalThis as Record<string, unknown>).document = {
    createElement(tag: string) {
      if (tag === 'canvas') return makeCanvas(180, 180);
      return {};
    },
  };

  try {
    return fn({
      makeCanvasFromRgba(rgba, w, h) {
        const c = makeCanvas(w, h);
        c._buf.set(rgba);
        return c;
      },
      createTrackingCtx() {
        const c = makeCanvas(320, 400);
        const ctx = c.getContext('2d')!;
        return { ctx, ops: c._ops, fillColors: c._fillColors };
      },
    });
  } finally {
    (globalThis as Record<string, unknown>).document = prevDoc;
    (globalThis as Record<string, unknown>).ImageData = prevImgData;
  }
}

describe('Defect 1 & Rig Classification M1: Eliminate Ghost Flaps & Dinozor Misdetection', () => {
  it('1. classifies standing bipedal humanoids with outstretched arms at hip level as humanoid (NOT biped_tailed)', () => {
    const w = 180;
    const h = 200;

    // (a) Symmetric standing humanoid with arms outstretched down/out at hip level
    const symRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(symRgba, w, h, 90, 32, 16, 28, 25, 23); // Head
    paintRect(symRgba, w, h, 74, 48, 106, 120, 45, 70, 150); // Torso
    paintThickLine(symRgba, w, h, 74, 58, 22, 114, 7, 210, 80, 70); // Left arm out at hip level
    paintThickLine(symRgba, w, h, 106, 58, 158, 114, 7, 210, 80, 70); // Right arm out at hip level
    paintRect(symRgba, w, h, 74, 120, 86, 186, 40, 45, 60); // Left leg
    paintRect(symRgba, w, h, 94, 120, 106, 186, 40, 45, 60); // Right leg

    const symAnat = analyzeDrawingAnatomyFromPixels(symRgba, w, h);
    expect(symAnat.bipedal).toBe(true);
    const symWithAnat = analyzeAutoRigRGBA(symRgba, w, h, { anatomy: symAnat });
    expect(symWithAnat.quality.detectedCreatureClass).toBe('humanoid');
    const symNoAnat = analyzeAutoRigRGBA(symRgba, w, h);
    expect(symNoAnat.quality.detectedCreatureClass).toBe('humanoid');

    // (b) Slightly asymmetric hand-drawn humanoid with arms out at hip level
    const asymRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(asymRgba, w, h, 90, 34, 16, 28, 25, 23);
    paintRect(asymRgba, w, h, 74, 50, 106, 120, 45, 70, 150);
    paintThickLine(asymRgba, w, h, 74, 60, 26, 118, 7, 210, 80, 70);
    paintThickLine(asymRgba, w, h, 106, 60, 146, 112, 7, 210, 80, 70);
    paintRect(asymRgba, w, h, 74, 120, 86, 186, 40, 45, 60);
    paintRect(asymRgba, w, h, 94, 120, 106, 186, 40, 45, 60);

    const asymAnat = analyzeDrawingAnatomyFromPixels(asymRgba, w, h);
    expect(asymAnat.bipedal).toBe(true);
    expect(analyzeAutoRigRGBA(asymRgba, w, h, { anatomy: asymAnat }).quality.detectedCreatureClass).toBe(
      'humanoid'
    );

    // (c) True biped_tailed dinosaurs (tail on left AND tail on right) still classify as biped_tailed
    const dinoLeft = new Uint8ClampedArray(180 * 180 * 4);
    paintCircle(dinoLeft, 180, 180, 112, 34, 20, 70, 160, 75);
    paintRect(dinoLeft, 180, 180, 72, 48, 122, 118, 70, 160, 75);
    paintRect(dinoLeft, 180, 180, 74, 116, 92, 168, 60, 140, 65);
    paintRect(dinoLeft, 180, 180, 104, 116, 122, 168, 60, 140, 65);
    paintRect(dinoLeft, 180, 180, 12, 92, 76, 116, 65, 148, 70);
    const dinoLeftAnat = analyzeDrawingAnatomyFromPixels(dinoLeft, 180, 180);
    expect(analyzeAutoRigRGBA(dinoLeft, 180, 180, { anatomy: dinoLeftAnat }).quality.detectedCreatureClass).toBe(
      'biped_tailed'
    );

    const dinoRight = new Uint8ClampedArray(180 * 180 * 4);
    paintCircle(dinoRight, 180, 180, 68, 34, 20, 70, 160, 75);
    paintRect(dinoRight, 180, 180, 58, 48, 108, 118, 70, 160, 75);
    paintRect(dinoRight, 180, 180, 58, 116, 76, 168, 60, 140, 65);
    paintRect(dinoRight, 180, 180, 88, 116, 106, 168, 60, 140, 65);
    paintRect(dinoRight, 180, 180, 104, 92, 168, 116, 65, 148, 70);
    const dinoRightAnat = analyzeDrawingAnatomyFromPixels(dinoRight, 180, 180);
    expect(analyzeAutoRigRGBA(dinoRight, 180, 180, { anatomy: dinoRightAnat }).quality.detectedCreatureClass).toBe(
      'biped_tailed'
    );
  });

  it('2. suppresses false-positive secondaryChains on hatted/arm-extended/cane humanoids while keeping genuine hair/cape', () => {
    const w = 180;
    const h = 220;

    // (a) Hatted humanoid with symmetric wide brim, coat hem, outstretched arms & cane -> 0 false chains, never tail
    const hatted = new Uint8ClampedArray(w * h * 4);
    paintCircle(hatted, w, h, 90, 42, 18, 240, 210, 185); // Head
    paintRect(hatted, w, h, 64, 22, 116, 31, 217, 155, 38); // Wide hat brim
    paintRect(hatted, w, h, 88, 10, 94, 22, 120, 90, 40); // Hat crown/stem
    paintRect(hatted, w, h, 66, 60, 114, 138, 40, 38, 35); // Coat
    paintThickLine(hatted, w, h, 66, 68, 36, 112, 6, 42, 40, 38); // Left arm
    paintThickLine(hatted, w, h, 114, 68, 146, 112, 6, 42, 40, 38); // Right arm
    paintRect(hatted, w, h, 143, 112, 149, 206, 28, 24, 22); // Cane
    paintRect(hatted, w, h, 72, 138, 86, 206, 44, 46, 58); // Left leg
    paintRect(hatted, w, h, 94, 138, 108, 206, 44, 46, 58); // Right leg

    const hattedAnat = analyzeDrawingAnatomyFromPixels(hatted, w, h);
    const hattedReport = analyzeAutoRigRGBA(hatted, w, h, {
      anatomy: hattedAnat,
      creatureClass: 'humanoid',
    });
    expect(hattedReport.secondaryChains.some((c) => c.material === 'tail')).toBe(false);
    expect(hattedReport.secondaryChains).toHaveLength(0);

    // (b) Genuine side ponytail still detected
    const hairRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(hairRgba, w, h, 90, 36, 18, 240, 210, 185);
    paintRect(hairRgba, w, h, 40, 28, 74, 46, 90, 50, 30);
    paintRect(hairRgba, w, h, 30, 44, 52, 82, 90, 50, 30);
    paintRect(hairRgba, w, h, 72, 54, 108, 124, 50, 85, 160);
    paintRect(hairRgba, w, h, 50, 60, 70, 114, 200, 70, 70);
    paintRect(hairRgba, w, h, 110, 60, 130, 114, 200, 70, 70);
    paintRect(hairRgba, w, h, 74, 124, 88, 200, 40, 45, 65);
    paintRect(hairRgba, w, h, 92, 124, 106, 200, 40, 45, 65);
    const hairReport = analyzeAutoRigRGBA(hairRgba, w, h, {
      anatomy: analyzeDrawingAnatomyFromPixels(hairRgba, w, h),
      creatureClass: 'humanoid',
    });
    const hairChain = hairReport.secondaryChains.find((c) => c.material === 'hair');
    expect(hairChain).toBeDefined();
    expect(hairChain!.stiffness).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair.stiffness);

    // (c) Genuine asymmetric wide trailing cape still detected
    const capeRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(capeRgba, w, h, 100, 34, 18, 240, 210, 185);
    paintRect(capeRgba, w, h, 80, 52, 120, 126, 45, 75, 155);
    paintRect(capeRgba, w, h, 24, 56, 82, 168, 165, 35, 45);
    paintRect(capeRgba, w, h, 122, 58, 138, 114, 210, 75, 75);
    paintRect(capeRgba, w, h, 82, 126, 98, 200, 40, 45, 65);
    paintRect(capeRgba, w, h, 102, 126, 118, 200, 40, 45, 65);
    const capeReport = analyzeAutoRigRGBA(capeRgba, w, h, {
      anatomy: analyzeDrawingAnatomyFromPixels(capeRgba, w, h),
      creatureClass: 'humanoid',
    });
    const capeChain = capeReport.secondaryChains.find((c) => c.material === 'cape');
    expect(capeChain).toBeDefined();
    expect(capeChain!.stiffness).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.cape.stiffness);
  });

  it('3. evaluateAndRenderFilmSecondaryChains suppresses painting humanoid flaps when includeStageScarf=false while preserving includeStageScarf=true & ctx=null contracts', () => {
    withMockCanvasEnv(({ createTrackingCtx, makeCanvasFromRgba }) => {
      const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const shot = graph.shots[0];
      const pose = evaluateCharacterPose25D(shot, 0.55, graph.world.horizonY);

      const mockHumanoidPack = {
        creatureClass: 'humanoid',
        faceFillColor: '#FAF3E4',
        inkColor: '#1C1917',
        autoRigReport: {
          quality: { detectedCreatureClass: 'humanoid' },
          bodyCapsulesNorm: [
            { boneIndex: 1, aUV: { x: 0.5, y: 0.38 }, bUV: { x: 0.5, y: 0.62 }, radiusNorm: 0.12 },
          ],
          secondaryChains: [
            {
              id: 'phantom_hair_test',
              material: 'hair',
              anchorUV: { x: 0.42, y: 0.2 },
              tipUV: { x: 0.24, y: 0.32 },
              parentBoneIndex: 2,
              nodeCount: 6,
              segmentLengthNorm: 0.04,
              stiffness: 0.58,
              damping: 0.1,
              gravityScale: 0.85,
              mass: 0.7,
              halfWidthNorm: [0.035, 0.015],
            },
            {
              id: 'phantom_cape_test',
              material: 'cape',
              anchorUV: { x: 0.46, y: 0.36 },
              tipUV: { x: 0.3, y: 0.7 },
              parentBoneIndex: 1,
              nodeCount: 7,
              segmentLengthNorm: 0.05,
              stiffness: 0.42,
              damping: 0.07,
              gravityScale: 1.0,
              mass: 1.25,
              halfWidthNorm: [0.06, 0.03],
            },
          ],
        },
      } as unknown as RiggedCharacterPack;

      // (a) ctx !== null && includeStageScarf === false -> ZERO polygons painted, ZERO faceFillColor blobs!
      const off = createTrackingCtx();
      const resOff = evaluateAndRenderFilmSecondaryChains(
        off.ctx,
        mockHumanoidPack,
        40,
        40,
        200,
        300,
        140,
        330,
        { x: 140, y: 148 },
        pose,
        shot,
        graph.world,
        1280,
        720,
        0.55,
        graph.actor.styleDna,
        false
      );
      expect(resOff).toHaveLength(2);
      expect(off.ops.filter((op) => op === 'fill' || op === 'stroke')).toHaveLength(0);
      expect(off.fillColors).not.toContain('#FAF3E4');

      // (b) ctx !== null && includeStageScarf === true -> paints scarf & secondary chains
      const on = createTrackingCtx();
      const resOn = evaluateAndRenderFilmSecondaryChains(
        on.ctx,
        mockHumanoidPack,
        40,
        40,
        200,
        300,
        140,
        330,
        { x: 140, y: 148 },
        pose,
        shot,
        graph.world,
        1280,
        720,
        0.55,
        graph.actor.styleDna,
        true
      );
      expect(resOn.length).toBeGreaterThanOrEqual(3);
      expect(on.ops.filter((op) => op === 'fill').length).toBeGreaterThanOrEqual(3);

      // (c) ctx === null && includeStageScarf === true -> physics return contract preserved
      const nullRes = evaluateAndRenderFilmSecondaryChains(
        null,
        mockHumanoidPack,
        40,
        40,
        200,
        300,
        140,
        330,
        { x: 140, y: 148 },
        pose,
        shot,
        graph.world,
        1280,
        720,
        0.55,
        graph.actor.styleDna,
        true
      );
      expect(nullRes.length).toBeGreaterThanOrEqual(3);

      // (d) Şapkalı Baron pixel silhouette & hand-drawn humanoid in prepare25DActorPassData with secondaryPhysics = false
      const bw = 320;
      const bh = 380;
      const cx = bw / 2;
      const baronRgba = new Uint8ClampedArray(bw * bh * 4);
      // Boots + trousers
      paintRect(baronRgba, bw, bh, cx - 28, 255, cx - 10, 322, 51, 44, 39);
      paintRect(baronRgba, bw, bh, cx + 10, 255, cx + 28, 322, 51, 44, 39);
      paintRect(baronRgba, bw, bh, cx - 41, 318, cx - 7, 333, 217, 155, 38);
      paintRect(baronRgba, bw, bh, cx + 7, 318, cx + 41, 333, 217, 155, 38);
      // Coat sleeves + mittens
      paintThickLine(baronRgba, bw, bh, cx - 40, 175, cx - 86, 170, 9, 43, 38, 34);
      paintThickLine(baronRgba, bw, bh, cx + 40, 175, cx + 86, 170, 9, 43, 38, 34);
      paintCircle(baronRgba, bw, bh, cx - 86, 169, 11, 243, 231, 211);
      paintCircle(baronRgba, bw, bh, cx + 86, 169, 11, 243, 231, 211);
      // Artist coat
      paintRect(baronRgba, bw, bh, cx - 46, 163, cx + 46, 268, 38, 34, 31);
      // Head + hair + beret + stem
      paintCircle(baronRgba, bw, bh, cx, 104, 44, 250, 243, 228);
      paintRect(baronRgba, bw, bh, cx - 54, 52, cx + 46, 74, 217, 155, 38);
      paintThickLine(baronRgba, bw, bh, cx - 6, 47, cx + 7, 36, 3, 28, 25, 23);

      const baronCanvas = makeCanvasFromRgba(baronRgba, bw, bh);
      const baronReport = analyzeAutoRigRGBA(baronRgba, bw, bh, {
        anatomy: analyzeDrawingAnatomyFromPixels(baronRgba, bw, bh),
      });
      expect(baronReport.quality.detectedCreatureClass).toBe('humanoid');
      expect(baronReport.secondaryChains).toHaveLength(0);

      const pass = prepare25DActorPassData(
        0,
        baronCanvas,
        bw,
        bh,
        { ...graph.actor, secondaryPhysics: false },
        graph.world,
        shot,
        pose,
        1280,
        720,
        0.55,
        0
      );
      expect(pass.charBuf).toBeDefined();

      // Hand-drawn stick/cartoon humanoid with arms out at hip level
      const hw = 180;
      const hh = 200;
      const handRgba = new Uint8ClampedArray(hw * hh * 4);
      paintCircle(handRgba, hw, hh, 90, 32, 16, 28, 25, 23);
      paintRect(handRgba, hw, hh, 74, 48, 106, 120, 45, 70, 150);
      paintThickLine(handRgba, hw, hh, 74, 58, 26, 114, 7, 210, 80, 70);
      paintThickLine(handRgba, hw, hh, 106, 58, 154, 114, 7, 210, 80, 70);
      paintRect(handRgba, hw, hh, 74, 120, 86, 186, 40, 45, 60);
      paintRect(handRgba, hw, hh, 94, 120, 106, 186, 40, 45, 60);
      const handCanvas = makeCanvasFromRgba(handRgba, hw, hh);
      const handPass = prepare25DActorPassData(
        1,
        handCanvas,
        hw,
        hh,
        { ...graph.actor, id: 'hand_actor', secondaryPhysics: false },
        graph.world,
        shot,
        pose,
        1280,
        720,
        0.55,
        0
      );
      expect(handPass.charBuf).toBeDefined();
    });
  });

  it('4. compileDirectorPromptToFilmGraph preserves 3-sentence action screenplays (3 shots) while stripping pure noun-phrase setting openers', () => {
    const actionPrompt =
      'Küçük kaşif gece feneriyle sokağa çıkar. Yağmur altında parlayan bir anahtar bulur ve sevinir. Sonunda gizli kapıyı açıp içeri girer.';
    const actionGraph = compileDirectorPromptToFilmGraph(actionPrompt);
    expect(actionGraph.shots).toHaveLength(3);
    expect(actionGraph.shots[0].framing).toBe('wide');
    expect(actionGraph.shots[1].framing).toBe('medium');
    expect(actionGraph.shots[2].framing).toBe('closeup');

    const settingOpenerPrompt =
      'Yağmurlu akşam sokağı. Karakter yürür. Durur. Konuşur.';
    const settingGraph = compileDirectorPromptToFilmGraph(settingOpenerPrompt);
    expect(settingGraph.shots).toHaveLength(3);
    expect(settingGraph.shots[0].action).toBe('walk-hero');
  });

  it('5. invalidates _steppedActorSlotCache when sourceImg swaps from transparent placeholder (rev=0) to drawn ink canvas (rev=0) at t=0', () => {
    withMockCanvasEnv(({ makeCanvasFromRgba }) => {
      const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const shot = graph.shots[0];
      const pose = evaluateCharacterPose25D(shot, 0, graph.world.horizonY);
      const actor = { ...graph.actor, id: 'swap_actor_test', secondaryPhysics: false };

      const w = 180;
      const h = 200;
      const emptyRgba = new Uint8ClampedArray(w * h * 4);
      const emptyPlaceholder = makeCanvasFromRgba(emptyRgba, w, h);

      const countOpaque = (canvas: HTMLCanvasElement): number => {
        const buf = (canvas as unknown as { _buf?: Uint8ClampedArray })._buf;
        if (!buf) return 0;
        let cnt = 0;
        for (let i = 3; i < buf.length; i += 4) {
          if (buf[i] > 20) cnt++;
        }
        return cnt;
      };

      // Frame 0 with empty transparent placeholder (rev = 0)
      const passEmpty = prepare25DActorPassData(
        9,
        emptyPlaceholder,
        w,
        h,
        actor,
        graph.world,
        shot,
        pose,
        1280,
        720,
        0,
        0
      );
      expect(countOpaque(passEmpty.charBuf)).toBe(0);

      // Frame 0 with newly loaded drawn ink character (rev = 0, same actor.id & slotIdx)
      const drawnRgba = new Uint8ClampedArray(w * h * 4);
      paintCircle(drawnRgba, w, h, 90, 32, 16, 28, 25, 23);
      paintRect(drawnRgba, w, h, 74, 48, 106, 120, 45, 70, 150);
      paintThickLine(drawnRgba, w, h, 74, 58, 36, 110, 7, 210, 80, 70);
      paintThickLine(drawnRgba, w, h, 106, 58, 144, 110, 7, 210, 80, 70);
      paintRect(drawnRgba, w, h, 74, 120, 86, 186, 40, 45, 60);
      paintRect(drawnRgba, w, h, 94, 120, 106, 186, 40, 45, 60);
      const drawnCanvas = makeCanvasFromRgba(drawnRgba, w, h);

      const passDrawn = prepare25DActorPassData(
        9,
        drawnCanvas,
        w,
        h,
        actor,
        graph.world,
        shot,
        pose,
        1280,
        720,
        0,
        0
      );
      expect(countOpaque(passDrawn.charBuf)).toBeGreaterThan(200);
    });
  });

  it('4. evaluateAndRenderFilmSecondaryChains suppresses painting synthetic #FAF3E4 tail flaps on non-humanoid (avian_winged) packs when includeStageScarf=false', () => {
    withMockCanvasEnv(({ createTrackingCtx }) => {
      const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const shot = graph.shots[0];
      const pose = evaluateCharacterPose25D(shot, 0.55, graph.world.horizonY);

      const mockAvianPack = {
        creatureClass: 'avian_winged',
        faceFillColor: '#FAF3E4',
        inkColor: '#1C1917',
        autoRigReport: {
          quality: { detectedCreatureClass: 'avian_winged' },
          bodyCapsulesNorm: [
            { boneIndex: 1, aUV: { x: 0.5, y: 0.35 }, bUV: { x: 0.5, y: 0.58 }, radiusNorm: 0.08 },
          ],
          secondaryChains: [
            {
              id: 'avian_tail_crotch_artifact',
              material: 'tail',
              anchorUV: { x: 0.5, y: 0.58 },
              tipUV: { x: 0.54, y: 0.72 },
              parentBoneIndex: 0,
              nodeCount: 6,
              segmentLengthNorm: 0.04,
              stiffness: 0.65,
              damping: 0.1,
              gravityScale: 0.85,
              mass: 0.7,
              halfWidthNorm: [0.035, 0.015],
            },
          ],
        },
      } as unknown as RiggedCharacterPack;

      const off = createTrackingCtx();
      const resOff = evaluateAndRenderFilmSecondaryChains(
        off.ctx,
        mockAvianPack,
        40,
        40,
        200,
        300,
        140,
        330,
        { x: 140, y: 148 },
        pose,
        shot,
        graph.world,
        1280,
        720,
        0.55,
        graph.actor.styleDna,
        false
      );
      expect(resOff).toHaveLength(1);
      expect(off.ops.filter((op) => op === 'fill' || op === 'stroke')).toHaveLength(0);
      expect(off.fillColors).not.toContain('#FAF3E4');
    });
  });

  it('5. analyzeAutoRigRGBA suppresses phantom chain_tail_0 on avian_winged stick figures with empty crotch gap, and CPU fallback suppresses legacy mouth on C_none_or_occluded actors', () => {
    withMockCanvasEnv(({ makeCanvasFromRgba }) => {
      const w = 180;
      const h = 200;
      const stickRgba = new Uint8ClampedArray(w * h * 4);
      // Hollow open-loop spiral head (like custom line-art stick figure) + vertical torso + wide outstretched arms + 2 splayed legs
      for (let a = 0; a < 50; a++) {
        const t = (a / 64) * Math.PI * 2;
        const hx = 90 + Math.cos(t) * 28;
        const hy = 38 + Math.sin(t) * 16;
        paintCircle(stickRgba, w, h, hx, hy, 2.5, 32, 32, 32);
      }
      paintThickLine(stickRgba, w, h, 90, 54, 90, 122, 3, 32, 32, 32);
      paintThickLine(stickRgba, w, h, 90, 74, 24, 98, 2.5, 32, 32, 32);
      paintThickLine(stickRgba, w, h, 90, 74, 156, 98, 2.5, 32, 32, 32);
      paintThickLine(stickRgba, w, h, 90, 122, 54, 178, 3, 32, 32, 32);
      paintThickLine(stickRgba, w, h, 90, 122, 126, 178, 3, 32, 32, 32);

      const avianReport = analyzeAutoRigRGBA(stickRgba, w, h, {
        anatomy: analyzeDrawingAnatomyFromPixels(stickRgba, w, h),
        creatureClass: 'avian_winged',
      });
      expect(avianReport.secondaryChains.some((c) => c.id === 'chain_tail_0')).toBe(false);

      // Also verify CPU fallback (useGpuFacePipeline=false, forceCpuRaster=true) on a faceless talking actor
      // does NOT invoke dispatchLegacyPuppetMouthActing or paint any synthetic mouth/flap shapes on charBuf
      const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const talkShot = {
        ...graph.shots[2],
        emotion: 'happy' as const,
        prop: 'none' as const,
      };
      const talkPose = evaluateCharacterPose25D(talkShot, 0.45, graph.world.horizonY);
      const stickCanvas = makeCanvasFromRgba(stickRgba, w, h);

      const passCpuNoScarf = prepare25DActorPassData(
        4,
        stickCanvas,
        w,
        h,
        { ...graph.actor, id: 'faceless_stick_cpu_noscarf', secondaryPhysics: false },
        graph.world,
        talkShot,
        talkPose,
        1280,
        720,
        0.45,
        0,
        undefined,
        undefined,
        undefined,
        undefined,
        0,
        undefined,
        { forceCpuRaster: true, useGpuFacePipeline: false }
      );
      const charStateNoScarf = passCpuNoScarf.charBuf as unknown as {
        _ops?: string[];
        _fillColors?: string[];
      };
      const drawnOps = charStateNoScarf._ops ?? [];
      expect(drawnOps.some((op) => op === 'putImageData' || op === 'drawImage')).toBe(true);
      expect(drawnOps.filter((op) => op === 'ellipse' || op === 'arc' || op === 'quadraticCurveTo')).toHaveLength(0);

      // Even with secondaryPhysics=true, no #FAF3E4 tail flap is painted
      const passCpuScarf = prepare25DActorPassData(
        5,
        stickCanvas,
        w,
        h,
        { ...graph.actor, id: 'faceless_stick_cpu_scarf', secondaryPhysics: true },
        graph.world,
        talkShot,
        talkPose,
        1280,
        720,
        0.45,
        0,
        undefined,
        undefined,
        undefined,
        undefined,
        0,
        undefined,
        { forceCpuRaster: true, useGpuFacePipeline: false }
      );
      const charStateScarf = passCpuScarf.charBuf as unknown as { _fillColors?: string[] };
      expect(charStateScarf._fillColors ?? []).not.toContain('#FAF3E4');
    });
  });
});

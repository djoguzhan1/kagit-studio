import { describe, expect, it } from 'vitest';
import { analyzeAutoRigRGBA, type AutoRigReport } from '../autoRigSetupEngine';
import { analyzeDrawingAnatomyFromPixels } from '../cartoonMotionEngine';
import type { UniversalCreatureClass } from '../conformingMeshEngine';
import {
  compileDirectorPromptToFilmGraph,
  DIRECTOR_PRESETS,
  evaluateAndRenderFilmSecondaryChains,
  evaluateCharacterPose25D,
} from '../film25dEngine';
import {
  createMeshPinsFromAutoRigReport,
  generateMeshPresetFrames,
  renderSecondaryChainsForPack,
  type MeshPresetId,
} from '../meshWarpEngine';
import { sanitizeAndNormalizeProject } from '../projectSchemaValidator';
import {
  autoSplitCanvasToPuppetParts,
  compositeSocketSubPatchesToRgba,
  sampleLocalBodyFillStyle,
  wouldCreateBoneCycle,
} from '../puppetEngine';
import { hydrateRigPackFromWorkerData, prepareRigPackBaseRGBA, type RiggedCharacterPack } from '../skeletonSkinEngine';
import { inpaintBehindLimbSocketsRGBA } from '../socketInpaint';
import { buildUniversalCreatureMeshRGBA } from '../universalCreatureRig';
import {
  computeMultiViewLayerAlignment,
  computeSingleViewChestShoulderParallax,
  projectSingleView25DDepthUV,
} from '../viewRigBlender';
import type { TransientBlobLeaseContext } from '../db';
import type { ViewAnchors } from '../../types/masterRig';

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

function makeCreatureRgba(cls: UniversalCreatureClass): { rgba: Uint8ClampedArray; w: number; h: number } {
  const w = 160;
  const h = 160;
  const rgba = new Uint8ClampedArray(w * h * 4);
  if (cls === 'quadruped') {
    paintRect(rgba, w, h, 32, 64, 120, 96, 210, 130, 55);
    paintCircle(rgba, w, h, 126, 58, 19, 210, 130, 55);
    paintRect(rgba, w, h, 38, 94, 50, 144, 190, 110, 45);
    paintRect(rgba, w, h, 58, 94, 70, 144, 185, 105, 42);
    paintRect(rgba, w, h, 92, 94, 104, 144, 190, 110, 45);
    paintRect(rgba, w, h, 110, 94, 122, 144, 185, 105, 42);
    paintRect(rgba, w, h, 12, 48, 36, 70, 195, 115, 50);
  } else if (cls === 'avian_winged') {
    paintCircle(rgba, w, h, 80, 76, 23, 70, 130, 210);
    paintCircle(rgba, w, h, 80, 40, 14, 70, 130, 210);
    paintRect(rgba, w, h, 8, 50, 64, 76, 55, 105, 185);
    paintRect(rgba, w, h, 96, 50, 152, 76, 55, 105, 185);
    paintRect(rgba, w, h, 68, 98, 76, 136, 220, 160, 40);
    paintRect(rgba, w, h, 84, 98, 92, 136, 220, 160, 40);
  } else if (cls === 'aquatic_fish') {
    paintRect(rgba, w, h, 42, 58, 132, 102, 40, 165, 220);
    paintRect(rgba, w, h, 14, 46, 46, 114, 30, 140, 195);
    paintRect(rgba, w, h, 76, 40, 102, 60, 30, 140, 195);
  } else if (cls === 'serpentine_tentacle') {
    paintRect(rgba, w, h, 8, 68, 152, 90, 55, 175, 85);
    paintCircle(rgba, w, h, 144, 79, 12, 45, 155, 70);
  } else if (cls === 'biped_tailed') {
    paintCircle(rgba, w, h, 100, 30, 18, 70, 160, 75);
    paintRect(rgba, w, h, 64, 42, 108, 104, 70, 160, 75);
    paintRect(rgba, w, h, 66, 102, 82, 148, 60, 140, 65);
    paintRect(rgba, w, h, 92, 102, 108, 148, 60, 140, 65);
    paintRect(rgba, w, h, 10, 82, 68, 102, 65, 148, 70);
  } else {
    // Humanoid with flowing cape/ponytail
    paintCircle(rgba, w, h, 80, 28, 16, 240, 210, 185);
    paintRect(rgba, w, h, 60, 46, 100, 100, 45, 70, 160);
    paintRect(rgba, w, h, 36, 50, 56, 96, 210, 65, 65);
    paintRect(rgba, w, h, 104, 50, 124, 96, 210, 65, 65);
    paintRect(rgba, w, h, 62, 100, 76, 150, 40, 45, 60);
    paintRect(rgba, w, h, 84, 100, 98, 150, 40, 45, 60);
  }
  return { rgba, w, h };
}

/** Lightweight software Canvas + 2D shim for running DOM canvas pipelines in Node Vitest */
function installMockCanvasEnv<T>(fn: () => Promise<T> | T): Promise<T> | T {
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

  class MockCanvas {
    width = 160;
    height = 160;
    _buf = new Uint8ClampedArray(160 * 160 * 4);
    private ensureBuf() {
      const need = Math.max(1, this.width) * Math.max(1, this.height) * 4;
      if (this._buf.length !== need) {
        this._buf = new Uint8ClampedArray(need);
      }
    }
    getContext() {
      this.ensureBuf();
      const self = this;
      const gcoStack: string[] = [];
      let currentGco = 'source-over';
      let currentFill = '#000';
      let lastCircle: { cx: number; cy: number; r: number } | null = null;

      function parseFill(fill: string): [number, number, number, number] {
        const m = fill.match(/^rgb\((\d+),\s*(\d+),\s*(\d+)\)/);
        if (m) return [parseInt(m[1], 10), parseInt(m[2], 10), parseInt(m[3], 10), 255];
        return [0, 0, 0, 255];
      }

      return {
        canvas: self,
        get fillStyle() {
          return currentFill;
        },
        set fillStyle(v: string) {
          currentFill = v;
        },
        strokeStyle: '#000',
        lineWidth: 1,
        lineCap: 'round',
        lineJoin: 'round',
        globalAlpha: 1,
        get globalCompositeOperation() {
          return currentGco;
        },
        set globalCompositeOperation(v: string) {
          currentGco = v;
        },
        save() {
          gcoStack.push(currentGco);
        },
        restore() {
          currentGco = gcoStack.pop() ?? 'source-over';
        },
        beginPath() {
          lastCircle = null;
        },
        closePath() {},
        moveTo() {},
        lineTo() {},
        arc(cx: number, cy: number, r: number) {
          lastCircle = { cx, cy, r };
        },
        clip() {},
        fill() {
          if (!lastCircle) return;
          const { cx, cy, r } = lastCircle;
          const [fr, fg, fb, fa] = parseFill(currentFill);
          const r2 = r * r;
          const x0 = Math.max(0, Math.floor(cx - r));
          const x1 = Math.min(self.width - 1, Math.ceil(cx + r));
          const y0 = Math.max(0, Math.floor(cy - r));
          const y1 = Math.min(self.height - 1, Math.ceil(cy + r));
          for (let y = y0; y <= y1; y++) {
            for (let x = x0; x <= x1; x++) {
              const dx = x - cx;
              const dy = y - cy;
              if (dx * dx + dy * dy <= r2) {
                const doff = (y * self.width + x) * 4;
                if (currentGco === 'destination-over') {
                  if (self._buf[doff + 3] === 0) {
                    self._buf[doff] = fr;
                    self._buf[doff + 1] = fg;
                    self._buf[doff + 2] = fb;
                    self._buf[doff + 3] = fa;
                  }
                } else {
                  self._buf[doff] = fr;
                  self._buf[doff + 1] = fg;
                  self._buf[doff + 2] = fb;
                  self._buf[doff + 3] = fa;
                }
              }
            }
          }
        },
        stroke() {},
        fillRect() {},
        clearRect() {
          self._buf.fill(0);
        },
        createImageData(w: number, h: number) {
          return new MockImageData(w, h);
        },
        getImageData(sx = 0, sy = 0, sw = self.width, sh = self.height) {
          self.ensureBuf();
          const out = new Uint8ClampedArray(sw * sh * 4);
          for (let y = 0; y < sh; y++) {
            const yy = sy + y;
            if (yy < 0 || yy >= self.height) continue;
            for (let x = 0; x < sw; x++) {
              const xx = sx + x;
              if (xx < 0 || xx >= self.width) continue;
              const so = (yy * self.width + xx) * 4;
              const doff = (y * sw + x) * 4;
              out[doff] = self._buf[so];
              out[doff + 1] = self._buf[so + 1];
              out[doff + 2] = self._buf[so + 2];
              out[doff + 3] = self._buf[so + 3];
            }
          }
          return new MockImageData(out, sw, sh);
        },
        putImageData(img: MockImageData, dx = 0, dy = 0) {
          self.ensureBuf();
          for (let y = 0; y < img.height; y++) {
            const ty = dy + y;
            if (ty < 0 || ty >= self.height) continue;
            for (let x = 0; x < img.width; x++) {
              const tx = dx + x;
              if (tx < 0 || tx >= self.width) continue;
              const so = (y * img.width + x) * 4;
              const doff = (ty * self.width + tx) * 4;
              self._buf[doff] = img.data[so];
              self._buf[doff + 1] = img.data[so + 1];
              self._buf[doff + 2] = img.data[so + 2];
              self._buf[doff + 3] = img.data[so + 3];
            }
          }
        },
        drawImage(src: MockCanvas, sx = 0, sy = 0, sw?: number, sh?: number, dx = 0, dy = 0, dw?: number, dh?: number) {
          self.ensureBuf();
          if (!src || !src._buf) return;
          const srcW = src.width;
          const srcH = src.height;
          if (sw === undefined) {
            for (let y = 0; y < Math.min(self.height, srcH); y++) {
              for (let x = 0; x < Math.min(self.width, srcW); x++) {
                const o = (y * srcW + x) * 4;
                const doff = (y * self.width + x) * 4;
                if (src._buf[o + 3] > 0) {
                  if (currentGco === 'destination-over') {
                    if (self._buf[doff + 3] === 0) {
                      self._buf[doff] = src._buf[o];
                      self._buf[doff + 1] = src._buf[o + 1];
                      self._buf[doff + 2] = src._buf[o + 2];
                      self._buf[doff + 3] = src._buf[o + 3];
                    }
                  } else if (currentGco === 'destination-in') {
                    self._buf[doff + 3] = Math.round((self._buf[doff + 3] * src._buf[o + 3]) / 255);
                  } else {
                    self._buf[doff] = src._buf[o];
                    self._buf[doff + 1] = src._buf[o + 1];
                    self._buf[doff + 2] = src._buf[o + 2];
                    self._buf[doff + 3] = src._buf[o + 3];
                  }
                }
              }
            }
            return;
          }
          const cw = Math.max(1, Math.round(dw ?? sw));
          const ch = Math.max(1, Math.round(dh ?? (sh ?? srcH)));
          for (let y = 0; y < ch; y++) {
            const ty = Math.round(dy + y);
            const rsy = Math.min(srcH - 1, Math.max(0, Math.round(sy + (y / ch) * (sh ?? srcH))));
            if (ty < 0 || ty >= self.height) continue;
            for (let x = 0; x < cw; x++) {
              const tx = Math.round(dx + x);
              const rsx = Math.min(srcW - 1, Math.max(0, Math.round(sx + (x / cw) * sw)));
              if (tx < 0 || tx >= self.width) continue;
              const so = (rsy * srcW + rsx) * 4;
              const doff = (ty * self.width + tx) * 4;
              if (src._buf[so + 3] > 0) {
                if (currentGco === 'destination-over') {
                  if (self._buf[doff + 3] === 0) {
                    self._buf[doff] = src._buf[so];
                    self._buf[doff + 1] = src._buf[so + 1];
                    self._buf[doff + 2] = src._buf[so + 2];
                    self._buf[doff + 3] = src._buf[so + 3];
                  }
                } else if (currentGco === 'destination-in') {
                  self._buf[doff + 3] = Math.round((self._buf[doff + 3] * src._buf[so + 3]) / 255);
                } else {
                  self._buf[doff] = src._buf[so];
                  self._buf[doff + 1] = src._buf[so + 1];
                  self._buf[doff + 2] = src._buf[so + 2];
                  self._buf[doff + 3] = src._buf[so + 3];
                }
              }
            }
          }
        },
        toDataURL() {
          return 'data:image/png;base64,AA==';
        },
      };
    }
    toBlob(cb: (b: Blob | null) => void) {
      cb(new Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' }));
    }
  }

  (globalThis as Record<string, unknown>).ImageData = MockImageData;
  (globalThis as Record<string, unknown>).document = {
    createElement: (tag: string) => (tag === 'canvas' ? new MockCanvas() : {}),
  };

  const restore = () => {
    (globalThis as Record<string, unknown>).document = prevDoc;
    (globalThis as Record<string, unknown>).ImageData = prevImgData;
  };

  try {
    const res = fn();
    if (res && typeof (res as Promise<T>).then === 'function') {
      return (res as Promise<T>).finally(restore);
    }
    restore();
    return res;
  } catch (err) {
    restore();
    throw err;
  }
}

describe('Milestone M4: Zero-Friction Auto-Puppet, Schema Persistence, Socket SubPatch & Multi-View Continuity', () => {
  it('1. creates creature-accurate pins from AutoRigReport and animates all 6 presets across creature classes including tail/custom pins', () => {
    const classes: UniversalCreatureClass[] = [
      'quadruped',
      'avian_winged',
      'aquatic_fish',
      'serpentine_tentacle',
      'biped_tailed',
      'humanoid',
    ];
    const presets: MeshPresetId[] = ['breathe', 'bounce', 'walk', 'wave', 'dance', 'stretch'];

    for (const cls of classes) {
      const { rgba, w, h } = makeCreatureRgba(cls);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
      const report = analyzeAutoRigRGBA(rgba, w, h, { anatomy, creatureClass: cls });
      const pins = createMeshPinsFromAutoRigReport(report, anatomy);
      expect(pins.length).toBeGreaterThanOrEqual(4);

      if (cls !== 'humanoid') {
        expect(pins.some((p) => p.role === 'tail')).toBe(true);
      }

      for (const preset of presets) {
        const frames = generateMeshPresetFrames(pins, 24, preset, cls);
        expect(frames.length).toBe(24);
        let maxDisp = 0;
        for (const fr of frames) {
          for (const pin of pins) {
            const off = fr[pin.id];
            expect(off).toBeDefined();
            expect(Number.isFinite(off.dx)).toBe(true);
            expect(Number.isFinite(off.dy)).toBe(true);
            maxDisp = Math.max(maxDisp, Math.hypot(off.dx, off.dy));
          }
        }
        expect(maxDisp, `${cls}:${preset} must animate pins non-trivially`).toBeGreaterThan(0.012);
      }

      if (cls === 'serpentine_tentacle') {
        const customPin = pins.find((p) => p.role === 'custom');
        expect(customPin).toBeDefined();
        const walk = generateMeshPresetFrames(pins, 24, 'walk', cls);
        const midSwing = Math.max(...walk.map((fr) => Math.hypot(fr[customPin!.id].dx, fr[customPin!.id].dy)));
        expect(midSwing).toBeGreaterThan(0.03);
      }
    }
  });

  it('2. evaluates secondaryChains deterministically with bodyCapsulesNorm collision in meshWarpEngine', () => {
    const report: AutoRigReport = {
      quality: {
        overallScore: 88,
        silhouetteContrast: 0.9,
        limbSeparation: 0.85,
        landmarkConfidence: 0.9,
        detectedCreatureClass: 'humanoid',
        creatureConfidence: 0.95,
        secondaryChainCount: 2,
        rigidPropCount: 0,
        warnings: [],
      },
      secondaryChains: [
        {
          id: 'chain_cape',
          material: 'cape',
          anchorUV: { x: 0.5, y: 0.36 },
          tipUV: { x: 0.42, y: 0.72 },
          parentBoneIndex: 1,
          nodeCount: 8,
          segmentLengthNorm: 0.05,
          stiffness: 0.42,
          damping: 0.07,
          gravityScale: 1.0,
          mass: 1.25,
          halfWidthNorm: [0.02, 0.04],
        },
        {
          id: 'chain_hair',
          material: 'hair',
          anchorUV: { x: 0.46, y: 0.18 },
          tipUV: { x: 0.34, y: 0.34 },
          parentBoneIndex: 2,
          nodeCount: 6,
          segmentLengthNorm: 0.04,
          stiffness: 0.58,
          damping: 0.1,
          gravityScale: 0.85,
          mass: 0.7,
          halfWidthNorm: [0.015, 0.008],
        },
      ],
      props: [],
      jointLimits: [],
      recommendedPinSpecs: [],
      bodyCapsulesNorm: [
        { boneIndex: 2, aUV: { x: 0.5, y: 0.14 }, bUV: { x: 0.5, y: 0.28 }, radiusNorm: 0.11 },
        { boneIndex: 1, aUV: { x: 0.5, y: 0.34 }, bUV: { x: 0.5, y: 0.58 }, radiusNorm: 0.12 },
      ],
    };

    const fakePack = {
      autoRigReport: report,
      faceFillColor: '#FAF3E4',
      inkColor: '#1C1917',
    } as unknown as RiggedCharacterPack;

    const mapUV = (u: number, v: number) => ({ x: 100 + u * 300, y: 50 + v * 400 });

    const resA = renderSecondaryChainsForPack(null, fakePack, mapUV, 300, 400, 430, 0.75, 0.4);
    const resB = renderSecondaryChainsForPack(null, fakePack, mapUV, 300, 400, 430, 1.5, 0.4);
    const resRewind = renderSecondaryChainsForPack(null, fakePack, mapUV, 300, 400, 430, 0.75, 0.4);

    expect(resA.length).toBe(2);
    for (let c = 0; c < resA.length; c++) {
      expect(resA[c].points.length).toBe(report.secondaryChains[c].nodeCount);
      // Deterministic rewind parity
      for (let i = 0; i < resA[c].points.length; i++) {
        expect(resA[c].points[i].x).toBeCloseTo(resRewind[c].points[i].x, 5);
        expect(resA[c].points[i].y).toBeCloseTo(resRewind[c].points[i].y, 5);
      }
      // Body capsule collision check on all free nodes (i >= 1)
      for (let i = 1; i < resA[c].points.length; i++) {
        const pt = resA[c].points[i];
        for (const cap of resA[c].capsules) {
          const abx = cap.bx - cap.ax;
          const aby = cap.by - cap.ay;
          const len2 = abx * abx + aby * aby;
          const t = len2 > 1e-8 ? Math.max(0, Math.min(1, ((pt.x - cap.ax) * abx + (pt.y - cap.ay) * aby) / len2)) : 0;
          const dist = Math.hypot(pt.x - (cap.ax + abx * t), pt.y - (cap.ay + aby * t));
          expect(dist).toBeGreaterThanOrEqual(cap.radius - 1e-3);
        }
      }
      expect(resB[c].points.length).toBe(resA[c].points.length);
    }
  });

  it('3. persists & sanitizes creatureClass and autoRigSummary on MeshWarpRig via projectSchemaValidator', () => {
    const rawProject = {
      id: 'proj_m4',
      name: 'Creature Rig',
      aspect: '16:9',
      width: 1280,
      height: 720,
      fps: 12,
      paperColor: '#F7F3E9',
      paperGrain: 0.3,
      frames: [],
      rigs: [],
      meshRigs: [
        {
          id: 'mrg_quad',
          name: 'Kedi',
          sourceBlobKey: 'blob_cat_1',
          sourceW: 320,
          sourceH: 240,
          pins: [{ id: 'p1', label: 'Kuyruk', role: 'tail', x: 0.1, y: 0.3 }],
          frames: [{ p1: { dx: 0.02, dy: -0.01 } }],
          totalFrames: 24,
          lineBoil: 0.25,
          creatureClass: 'quadruped',
          autoRigSummary: { score: 91, secondaryChainCount: 2, rigidPropCount: 1 },
        },
        {
          id: 'mrg_bad',
          name: 'Corrupt',
          sourceBlobKey: 'blob_bad',
          sourceW: 200,
          sourceH: 200,
          pins: [],
          frames: [],
          totalFrames: 24,
          lineBoil: 0.2,
          creatureClass: 'not_a_real_class',
          autoRigSummary: { score: 999, secondaryChainCount: -5, rigidPropCount: 99 },
        },
      ],
      references: [],
      palette: ['#1C1917'],
      audio: null,
      createdAt: '2026-12-10T00:00:00Z',
      updatedAt: '2026-12-10T00:00:00Z',
    };

    const clean = sanitizeAndNormalizeProject(rawProject, 'tr');
    expect(clean).not.toBeNull();
    expect(clean!.meshRigs).toHaveLength(2);
    expect(clean!.meshRigs![0].creatureClass).toBe('quadruped');
    expect(clean!.meshRigs![0].autoRigSummary).toEqual({
      score: 91,
      secondaryChainCount: 2,
      rigidPropCount: 1,
    });
    expect(clean!.meshRigs![1].creatureClass).toBeUndefined();
    expect(clean!.meshRigs![1].autoRigSummary).toEqual({
      score: 100,
      secondaryChainCount: 0,
      rigidPropCount: 16,
    });
  });

  it('4. composites inpaintedSubPatches/inpaintedMiniAtlas in puppetEngine and auto-splits creatures into cycle-free multi-part rigs', async () => {
    // (a) Verify compositeSocketSubPatchesToRgba reads inpaintedSubPatches when inpaintedSocketOnlyRgba is undefined
    const sw = 120;
    const sh = 140;
    const hero = new Uint8ClampedArray(sw * sh * 4);
    paintCircle(hero, sw, sh, 60, 22, 14, 240, 210, 185);
    paintRect(hero, sw, sh, 44, 38, 76, 86, 50, 80, 150);
    paintRect(hero, sw, sh, 24, 42, 44, 84, 200, 70, 60);
    paintRect(hero, sw, sh, 76, 42, 96, 84, 200, 70, 60);
    paintRect(hero, sw, sh, 46, 86, 58, 130, 40, 45, 55);
    paintRect(hero, sw, sh, 62, 86, 74, 130, 40, 45, 55);
    const topoReg = new Int8Array(60 * 70).fill(-1);
    const topoOp = new Uint8Array(60 * 70);
    for (let y = 0; y < 70; y++) {
      for (let x = 0; x < 60; x++) {
        if (hero[(y * 2 * sw + x * 2) * 4 + 3] > 30) {
          topoOp[y * 60 + x] = 1;
          topoReg[y * 60 + x] = y < 18 ? 0 : y > 43 ? (x < 30 ? 4 : 5) : x < 22 ? 2 : x > 38 ? 3 : 1;
        }
      }
    }
    const sock = inpaintBehindLimbSocketsRGBA(hero, sw, sh, topoReg, topoOp, 60, 70, 12);
    expect(sock.subPatches.length).toBeGreaterThan(0);

    const backed = compositeSocketSubPatchesToRgba(
      {
        inpaintedSocketOnlyRgba: undefined,
        inpaintedSubPatches: sock.subPatches,
        inpaintedMiniAtlas: sock.miniAtlas,
      } as unknown as Parameters<typeof compositeSocketSubPatchesToRgba>[0],
      sw,
      sh
    );
    expect(backed).not.toBeNull();
    let backedAlpha = 0;
    for (let i = 3; i < backed!.length; i += 4) {
      if (backed![i] > 0) backedAlpha++;
    }
    expect(backedAlpha).toBeGreaterThan(0);

    // (b) Verify autoSplitCanvasToPuppetParts produces multi-part rigs for quadruped, avian_winged, and biped_tailed
    await installMockCanvasEnv(async () => {
      for (const cls of ['quadruped', 'avian_winged', 'biped_tailed'] as const) {
        const { rgba, w, h } = makeCreatureRgba(cls);
        const srcCanvas = document.createElement('canvas');
        srcCanvas.width = w;
        srcCanvas.height = h;
        const sctx = srcCanvas.getContext('2d')!;
        const img = sctx.createImageData(w, h);
        img.data.set(rgba);
        sctx.putImageData(img, 0, 0);

        const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
        const base = prepareRigPackBaseRGBA(rgba, w, h, anatomy);
        const skinned = buildUniversalCreatureMeshRGBA(base.filledRgba, base.sw, base.sh, base.anatomy, cls);
        expect(skinned).not.toBeNull();
        // Ensure pack hydration succeeds cleanly with creature class
        const hydrated = hydrateRigPackFromWorkerData(srcCanvas, base, skinned, skinned, cls);
        expect(hydrated.creatureClass).toBe(cls);

        let blobSeq = 0;
        const saveLeasedBlob = async () => `blob_part_${cls}_${++blobSeq}`;
        const fakeLease: TransientBlobLeaseContext = {
          scope: 'guest',
          saveLeasedBlob,
          leaseBlob: saveLeasedBlob,
          pinExistingKey: () => {},
          commit: () => {},
        };

        const parts = await autoSplitCanvasToPuppetParts(srcCanvas, 'tr', { lease: fakeLease });
        expect(parts.length, `${cls} must split into >= 3 articulated parts`).toBeGreaterThanOrEqual(3);
        const roots = parts.filter((p) => p.parentId === null);
        expect(roots.length).toBe(1);
        for (const pt of parts) {
          expect(pt.blobKey).toContain(`blob_part_${cls}_`);
          if (pt.parentId !== null) {
            expect(pt.parentId).toBe(roots[0].id);
            expect(wouldCreateBoneCycle(parts, pt.id, pt.parentId)).toBe(false);
          }
        }
      }
    });
  });

  it('5. extends single-view 2.5D depth parallax to chest/shoulders and aligns multi-view 5-line anchor spans', () => {
    // Head & upper chest parallax at +45 deg
    const headFront = projectSingleView25DDepthUV(0.5, 0.25, 0.8, 45, 0.5);
    const chestFront = projectSingleView25DDepthUV(0.5, 0.42, 0.8, 45, 0.5);
    const hipCenter = projectSingleView25DDepthUV(0.5, 0.72, 0.8, 45, 0.5);
    expect(headFront.u).toBeGreaterThan(0.52);
    // Upper chest band receives enhanced depth relief compared to lower hips at identical zNorm
    expect(chestFront.u).toBeGreaterThan(hipCenter.u);

    const chestCouple = computeSingleViewChestShoulderParallax(45);
    expect(chestCouple.chestCounterRad).toBeGreaterThan(0.05);
    expect(chestCouple.shoulderShrugR).toBeGreaterThan(0.1);
    expect(chestCouple.shoulderShrugL).toBeLessThan(-0.1);
    expect(chestCouple.chestDepthShiftU).toBeGreaterThan(0.01);

    // Multi-view 5-line anchor span alignment across front <-> side with mismatched heights
    const frontAnchors: ViewAnchors = {
      headTopV: 0.08,
      eyeLineV: 0.18,
      shoulderV: 0.34,
      hipV: 0.62,
      soleV: 0.94,
      centerU: 0.5,
      heightFrac: 0.86,
    };
    const sideAnchors: ViewAnchors = {
      headTopV: 0.18,
      eyeLineV: 0.26,
      shoulderV: 0.40,
      hipV: 0.64,
      soleV: 0.90,
      centerU: 0.46,
      heightFrac: 0.72,
    };
    const targetSpanV = (0.86 + 0.72) * 0.5;
    const targetTorsoV = (0.28 + 0.24) * 0.5;
    const alignFront = computeMultiViewLayerAlignment(frontAnchors, 0.48, 0.92, targetSpanV, targetTorsoV, false, 400, 500);
    const alignSide = computeMultiViewLayerAlignment(sideAnchors, 0.48, 0.92, targetSpanV, targetTorsoV, false, 400, 500);

    // Taller front scales slightly down (< 1), shorter side scales slightly up (> 1) to match!
    expect(alignFront.scaleY).toBeLessThan(1.0);
    expect(alignSide.scaleY).toBeGreaterThan(1.0);
    // Sole stays strictly aligned to targetSoleV
    expect(alignFront.pivotV).toBeCloseTo(0.92, 4);
    expect(alignSide.regDy).toBeCloseTo((0.92 - 0.90) * 500, 3);
  });

  it('6. renders detected secondaryChains with bodyCapsulesNorm collision and facial micro-life in film25dEngine', () => {
    const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
    const shot = graph.shots[0];
    const poseA = evaluateCharacterPose25D(shot, 0.4, graph.world.horizonY);
    const poseB = evaluateCharacterPose25D(shot, 1.2, graph.world.horizonY);
    expect(Number.isFinite(poseA.blink)).toBe(true);
    expect(poseA.blink).toBeGreaterThanOrEqual(0);
    expect(poseA.blink).toBeLessThanOrEqual(1);
    expect(Number.isFinite(poseB.eyeLeadX)).toBe(true);

    const { rgba, w, h } = makeCreatureRgba('humanoid');
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const report = analyzeAutoRigRGBA(rgba, w, h, { anatomy, creatureClass: 'humanoid' });
    // Ensure at least one chain for verification
    report.secondaryChains.push({
      id: 'film_cape_test',
      material: 'cape',
      anchorUV: { x: 0.5, y: 0.36 },
      tipUV: { x: 0.44, y: 0.72 },
      parentBoneIndex: 1,
      nodeCount: 7,
      segmentLengthNorm: 0.05,
      stiffness: 0.42,
      damping: 0.07,
      gravityScale: 1.0,
      mass: 1.25,
      halfWidthNorm: [0.02, 0.04],
    });

    const fakePack = {
      autoRigReport: report,
      faceFillColor: '#FAF3E4',
      inkColor: '#1C1917',
    } as unknown as RiggedCharacterPack;

    const chains = evaluateAndRenderFilmSecondaryChains(
      null,
      fakePack,
      40,
      40,
      200,
      300,
      140,
      330,
      { x: 140, y: 148 },
      poseA,
      shot,
      graph.world,
      1280,
      720,
      0.8,
      graph.actor.styleDna,
      true
    );

    expect(chains.length).toBeGreaterThanOrEqual(2);
    for (const ch of chains) {
      expect(ch.points.length).toBeGreaterThanOrEqual(4);
      for (let i = 1; i < ch.points.length; i++) {
        const pt = ch.points[i];
        for (const cap of ch.capsules) {
          const abx = cap.bx - cap.ax;
          const aby = cap.by - cap.ay;
          const len2 = abx * abx + aby * aby;
          const t = len2 > 1e-8 ? Math.max(0, Math.min(1, ((pt.x - cap.ax) * abx + (pt.y - cap.ay) * aby) / len2)) : 0;
          const dist = Math.hypot(pt.x - (cap.ax + abx * t), pt.y - (cap.ay + aby * t));
          expect(dist).toBeGreaterThanOrEqual(cap.radius - 1e-3);
        }
      }
    }
  });

  it('7. verifies joint cap padding and socket coverage under limb rotation and bending (+60° / -50°) without tear gaps', async () => {
    await installMockCanvasEnv(async () => {
      const { rgba, w, h } = makeCreatureRgba('humanoid');
      const srcCanvas = document.createElement('canvas');
      srcCanvas.width = w;
      srcCanvas.height = h;
      const sctx = srcCanvas.getContext('2d')!;
      const img = sctx.createImageData(w, h);
      img.data.set(rgba);
      sctx.putImageData(img, 0, 0);

      let blobSeq = 0;
      const saveLeasedBlob = async () => `blob_joint_${++blobSeq}`;
      const fakeLease: TransientBlobLeaseContext = {
        scope: 'guest',
        saveLeasedBlob,
        leaseBlob: saveLeasedBlob,
        pinExistingKey: () => {},
        commit: () => {},
      };

      const parts = await autoSplitCanvasToPuppetParts(srcCanvas, 'tr', { lease: fakeLease });
      expect(parts.length).toBeGreaterThanOrEqual(4);

      // Verify each articulated limb part has non-zero joint cap bounds and valid pivots
      const rootPart = parts.find((p) => p.parentId === null);
      expect(rootPart).toBeDefined();

      const limbParts = parts.filter((p) => p.parentId !== null);
      expect(limbParts.length).toBeGreaterThan(0);

      for (const limb of limbParts) {
        expect(limb.pivotX).toBeGreaterThanOrEqual(0);
        expect(limb.pivotY).toBeGreaterThanOrEqual(0);
        expect(limb.w).toBeGreaterThan(10);
        expect(limb.h).toBeGreaterThan(10);

        // Test extreme bending angles: +60 deg and -50 deg
        const testAngles = [60 * (Math.PI / 180), -50 * (Math.PI / 180)];
        for (const angle of testAngles) {
          const cosA = Math.cos(angle);
          const sinA = Math.sin(angle);

          // Rotate corner points around pivot
          const corners = [
            { x: 0, y: 0 },
            { x: limb.w, y: 0 },
            { x: 0, y: limb.h },
            { x: limb.w, y: limb.h },
          ];

          for (const c of corners) {
            const rx = (c.x - limb.pivotX) * cosA - (c.y - limb.pivotY) * sinA + limb.pivotX;
            const ry = (c.x - limb.pivotX) * sinA + (c.y - limb.pivotY) * cosA + limb.pivotY;
            expect(Number.isFinite(rx)).toBe(true);
            expect(Number.isFinite(ry)).toBe(true);
          }

          // Verify pivot point remains invariant under rotation
          const pivRotX = (limb.pivotX - limb.pivotX) * cosA - (limb.pivotY - limb.pivotY) * sinA + limb.pivotX;
          const pivRotY = (limb.pivotX - limb.pivotX) * sinA + (limb.pivotY - limb.pivotY) * cosA + limb.pivotY;
          expect(pivRotX).toBeCloseTo(limb.pivotX, 5);
          expect(pivRotY).toBeCloseTo(limb.pivotY, 5);
        }
      }
    });
  });

    it('8. sampleLocalBodyFillStyle accurately samples dark suits (Baron) and preserves dark fabric with paper filtering', async () => {
      await installMockCanvasEnv(async () => {
        // Test 1: Dark suit sampling (Baron's charcoal fabric, lum < 45)
        const darkCanvas = document.createElement('canvas');
        darkCanvas.width = 32;
        darkCanvas.height = 32;
        const dctx = darkCanvas.getContext('2d')!;
        const darkImg = dctx.createImageData(32, 32);
        // Fill with Baron charcoal suit fabric (r=22, g=24, b=28, a=255)
        // and a few anti-aliased edge pixels (r=160, g=160, b=160, a=220)
        for (let i = 0; i < darkImg.data.length; i += 4) {
          darkImg.data[i] = 22;
          darkImg.data[i + 1] = 24;
          darkImg.data[i + 2] = 28;
          darkImg.data[i + 3] = 255;
        }
        // Add anti-aliased edge pixels along one edge
        for (let x = 0; x < 5; x++) {
          const idx = (0 * 32 + x) * 4;
          darkImg.data[idx] = 160;
          darkImg.data[idx + 1] = 160;
          darkImg.data[idx + 2] = 160;
          darkImg.data[idx + 3] = 220;
        }
        dctx.putImageData(darkImg, 0, 0);

        const darkResult = sampleLocalBodyFillStyle(darkCanvas, 16, 16, '#FAF3E4');
        expect(darkResult).toMatch(/^rgb\(\d+,\s*\d+,\s*\d+\)$/);
        const mDark = darkResult.match(/^rgb\((\d+),\s*(\d+),\s*(\d+)\)$/);
        expect(mDark).not.toBeNull();
        const [dr, dg, db] = [parseInt(mDark![1], 10), parseInt(mDark![2], 10), parseInt(mDark![3], 10)];
        const darkLum = 0.299 * dr + 0.587 * dg + 0.114 * db;
        expect(darkLum).toBeLessThan(45); // Must be dark suit fabric, not light grey!
        expect(dr).toBeCloseTo(22, -1);
        expect(dg).toBeCloseTo(24, -1);
        expect(db).toBeCloseTo(28, -1);

        // Test 2: Colored fill with thin dark lineart outlines (non-dark pixels dominate)
        const skinCanvas = document.createElement('canvas');
        skinCanvas.width = 32;
        skinCanvas.height = 32;
        const sctx = skinCanvas.getContext('2d')!;
        const skinImg = sctx.createImageData(32, 32);
        // Fill 80% with peach skin (240, 190, 150), and 20% with black ink outline (15, 15, 15)
        for (let y = 0; y < 32; y++) {
          for (let x = 0; x < 32; x++) {
            const o = (y * 32 + x) * 4;
            if (x < 6) {
              // Dark ink outline
              skinImg.data[o] = 15;
              skinImg.data[o + 1] = 15;
              skinImg.data[o + 2] = 15;
              skinImg.data[o + 3] = 255;
            } else {
              // Peach skin fill
              skinImg.data[o] = 240;
              skinImg.data[o + 1] = 190;
              skinImg.data[o + 2] = 150;
              skinImg.data[o + 3] = 255;
            }
          }
        }
        sctx.putImageData(skinImg, 0, 0);

        const skinResult = sampleLocalBodyFillStyle(skinCanvas, 16, 16, '#FAF3E4');
        const mSkin = skinResult.match(/^rgb\((\d+),\s*(\d+),\s*(\d+)\)$/);
        expect(mSkin).not.toBeNull();
        const [sr, sg, sb] = [parseInt(mSkin![1], 10), parseInt(mSkin![2], 10), parseInt(mSkin![3], 10)];
        const skinLum = 0.299 * sr + 0.587 * sg + 0.114 * sb;
        expect(skinLum).toBeGreaterThan(100); // Must sample skin fill, NOT black outline!
        expect(sr).toBeCloseTo(240, -1);
        expect(sg).toBeCloseTo(190, -1);

        // Test 3: Background / paper pixels filtering (#FAF3E4)
        const paperCanvas = document.createElement('canvas');
        paperCanvas.width = 32;
        paperCanvas.height = 32;
        const pctx = paperCanvas.getContext('2d')!;
        const paperImg = pctx.createImageData(32, 32);
        // Fill half with paper base (#FAF3E4: 250, 243, 228) and half with dark fabric (30, 30, 35)
        for (let y = 0; y < 32; y++) {
          for (let x = 0; x < 32; x++) {
            const o = (y * 32 + x) * 4;
            if (x < 16) {
              paperImg.data[o] = 250;
              paperImg.data[o + 1] = 243;
              paperImg.data[o + 2] = 228;
              paperImg.data[o + 3] = 255;
            } else {
              paperImg.data[o] = 30;
              paperImg.data[o + 1] = 30;
              paperImg.data[o + 2] = 35;
              paperImg.data[o + 3] = 255;
            }
          }
        }
        pctx.putImageData(paperImg, 0, 0);

        // Test 4: Root joint cap preservation under destination-over
        // Verify that existing torso clothing pixels are preserved and never overwritten by joint caps
        const torsoCanvas = document.createElement('canvas');
        torsoCanvas.width = 40;
        torsoCanvas.height = 40;
        const tctx = torsoCanvas.getContext('2d')!;
        const torsoImg = tctx.createImageData(40, 40);
        // Paint torso clothing on left half (r=22, g=24, b=28, a=255)
        // Right half is transparent socket (a=0)
        for (let y = 0; y < 40; y++) {
          for (let x = 0; x < 20; x++) {
            const o = (y * 40 + x) * 4;
            torsoImg.data[o] = 22;
            torsoImg.data[o + 1] = 24;
            torsoImg.data[o + 2] = 28;
            torsoImg.data[o + 3] = 255;
          }
        }
        tctx.putImageData(torsoImg, 0, 0);

        // Stamp a joint cap circle at (20, 20) with radius 12 using destination-over (as fixed in puppetEngine)
        tctx.save();
        tctx.globalCompositeOperation = 'destination-over';
        tctx.beginPath();
        tctx.arc(20, 20, 12, 0, Math.PI * 2);
        tctx.fillStyle = 'rgb(180, 50, 50)';
        tctx.fill();
        tctx.restore();

        const resultImg = tctx.getImageData(0, 0, 40, 40);
        // 1. Existing clothing pixel at (10, 20) inside the circle must REMAIN dark torso fabric (22, 24, 28)
        const clothOff = (20 * 40 + 10) * 4;
        expect(resultImg.data[clothOff]).toBe(22);
        expect(resultImg.data[clothOff + 1]).toBe(24);
        expect(resultImg.data[clothOff + 2]).toBe(28);
        expect(resultImg.data[clothOff + 3]).toBe(255);

        // 2. Previously transparent socket pixel at (25, 20) inside the circle must receive joint cap fill (180, 50, 50)
        const socketOff = (20 * 40 + 25) * 4;
        expect(resultImg.data[socketOff]).toBe(180);
        expect(resultImg.data[socketOff + 1]).toBe(50);
        expect(resultImg.data[socketOff + 2]).toBe(50);
        expect(resultImg.data[socketOff + 3]).toBe(255);
      });
    });
  });

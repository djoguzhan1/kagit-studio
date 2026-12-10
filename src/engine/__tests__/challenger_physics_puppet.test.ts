import { describe, expect, it } from 'vitest';
import {
  blendArticulatedPosesWithArc,
  evaluateCartoonDancePose,
  evaluateFacialMicroLife,
} from '../cartoonMotionEngine';
import type { UniversalCreatureClass } from '../conformingMeshEngine';
import type { TransientBlobLeaseContext } from '../db';
import {
  compileDirectorPromptToFilmGraph,
  DIRECTOR_PRESETS,
  evaluateAndRenderFilmSecondaryChains,
  evaluateCharacterPose25D,
} from '../film25dEngine';
import { sampleVoiceLipSync } from '../filmMocapLipSync';
import { generateMeshPresetFrames, type MeshPresetId } from '../meshWarpEngine';
import { computeDepthAndNormalRGBA } from '../normalMapEngine';
import { sanitizeAndNormalizeProject } from '../projectSchemaValidator';
import { autoSplitCanvasToPuppetParts } from '../puppetEngine';
import type { RiggedCharacterPack } from '../skeletonSkinEngine';
import { computeMultiViewLayerAlignment } from '../viewRigBlender';
import {
  evaluateDeterministicVerletRibbon,
  VerletClothChain,
  type VerletCapsule,
} from '../verletPhysics';
import type { VoiceLipSyncTrack } from '../../types/film';
import type { ViewAnchors } from '../../types/masterRig';
import type { MeshPin } from '../../types/studio';

function pointToSegDist(px: number, py: number, cap: VerletCapsule): number {
  const abx = cap.bx - cap.ax;
  const aby = cap.by - cap.ay;
  const lenSq = abx * abx + aby * aby;
  const t =
    lenSq > 1e-8
      ? Math.max(0, Math.min(1, ((px - cap.ax) * abx + (py - cap.ay) * aby) / lenSq))
      : 0;
  return Math.hypot(px - (cap.ax + abx * t), py - (cap.ay + aby * t));
}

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

function makeCreatureSilhouette(
  cls: UniversalCreatureClass,
  withHumanoidCape = false
): { rgba: Uint8ClampedArray; w: number; h: number } {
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
  } else if (cls === 'amorphous_vehicle') {
    paintCircle(rgba, w, h, 80, 76, 46, 180, 195, 225);
    paintRect(rgba, w, h, 34, 76, 126, 126, 180, 195, 225);
  } else {
    paintCircle(rgba, w, h, 80, 28, 16, 240, 210, 185);
    paintRect(rgba, w, h, 60, 46, 100, 100, 45, 70, 160);
    paintRect(rgba, w, h, 36, 50, 56, 96, 210, 65, 65);
    paintRect(rgba, w, h, 104, 50, 124, 96, 210, 65, 65);
    paintRect(rgba, w, h, 62, 100, 76, 150, 40, 45, 60);
    paintRect(rgba, w, h, 84, 100, 98, 150, 40, 45, 60);
    if (withHumanoidCape) {
      paintRect(rgba, w, h, 14, 48, 62, 124, 195, 45, 45);
    }
  }
  return { rgba, w, h };
}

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
      return {
        canvas: self,
        fillStyle: '#000',
        strokeStyle: '#000',
        lineWidth: 1,
        lineCap: 'round',
        lineJoin: 'round',
        globalAlpha: 1,
        globalCompositeOperation: 'source-over',
        save() {},
        restore() {},
        beginPath() {},
        closePath() {},
        moveTo() {},
        lineTo() {},
        arc() {},
        clip() {},
        fill() {},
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
                  self._buf[doff] = src._buf[o];
                  self._buf[doff + 1] = src._buf[o + 1];
                  self._buf[doff + 2] = src._buf[o + 2];
                  self._buf[doff + 3] = src._buf[o + 3];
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
                self._buf[doff] = src._buf[so];
                self._buf[doff + 1] = src._buf[so + 1];
                self._buf[doff + 2] = src._buf[so + 2];
                self._buf[doff + 3] = src._buf[so + 3];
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

describe('Challenger Shard 2: Verlet Physics, Micro-Life, Lip-Sync, Normals, Auto-Puppet, ViewBlend & Schema Fuzz', () => {
  // =========================================================================
  // 1. verletPhysics.ts
  // =========================================================================
  describe('verletPhysics boundary, multi-capsule, whip & rewind probes', () => {
    it('handles single-node (nodeCount === 1) and zero-length capsule safely', () => {
      const zeroLenCap: VerletCapsule = { ax: 100, ay: 100, bx: 100, by: 100, radius: 20 };
      const chain = new VerletClothChain({ nodeCount: 1, segmentLength: 10 });
      const nodes = chain.step({
        anchorX: 100,
        anchorY: 100,
        windX: 2,
        timeSec: 0.5,
        floorY: 300,
        capsules: [zeroLenCap],
      });
      expect(nodes).toHaveLength(1);
      expect(Number.isFinite(nodes[0].x)).toBe(true);
      expect(Number.isFinite(nodes[0].y)).toBe(true);

      // Single-node evaluateDeterministicVerletRibbon with node exactly at zero-length capsule center
      const ribSingle = evaluateDeterministicVerletRibbon({
        anchorX: 100,
        anchorY: 100,
        windX: 1,
        timeSec: 0.5,
        floorY: 300,
        segmentLength: 10,
        nodeCount: 1,
        capsules: [zeroLenCap],
      });
      expect(ribSingle).toHaveLength(1);
      expect(pointToSegDist(ribSingle[0].x, ribSingle[0].y, zeroLenCap)).toBeGreaterThanOrEqual(
        zeroLenCap.radius - 1e-4
      );
    });

    it('handles degenerate segmentLength = 0 without collapsing or NaN', () => {
      const chain = new VerletClothChain({ nodeCount: 6, segmentLength: 0 });
      expect(chain.config.segmentLength).toBeGreaterThanOrEqual(1);
      const stepped = chain.step({
        anchorX: 100,
        anchorY: 100,
        windX: 0.5,
        timeSec: 0.1,
        floorY: 300,
        segmentLength: 0,
      });
      for (const n of stepped) {
        expect(Number.isFinite(n.x)).toBe(true);
        expect(Number.isFinite(n.y)).toBe(true);
      }

      const rib = evaluateDeterministicVerletRibbon({
        anchorX: 100,
        anchorY: 100,
        windX: 0.5,
        timeSec: 0.5,
        floorY: 300,
        segmentLength: 0,
        nodeCount: 6,
      });
      for (const p of rib) {
        expect(Number.isFinite(p.x)).toBe(true);
        expect(Number.isFinite(p.y)).toBe(true);
      }
      const tipDist = Math.hypot(rib[5].x - rib[0].x, rib[5].y - rib[0].y);
      expect(tipDist).toBeGreaterThan(1);
    });

    it('resolves >= 2 overlapping capsules simultaneously without leaving nodes inside earlier capsule', () => {
      // Overlapping capsules centered at x=100 and x=130, radius=25 (overlap band [105..125]).
      // Anchor at (115, 130) with gentle positive wind puts node 2 inside overlap x~116, y~150:
      // single-pass capA pushes right -> (125,150), then capB pushes left -> (105,150), leaving node 20px inside capA!
      const capsules: VerletCapsule[] = [
        { ax: 100, ay: 150, bx: 100, by: 150, radius: 25 },
        { ax: 130, ay: 150, bx: 130, by: 150, radius: 25 },
      ];
      const chain = new VerletClothChain({ nodeCount: 4, segmentLength: 10, gravity: 0.5, stiffness: 0.1 });
      chain.reset(115, 130, 10, 0.2);
      const nodes = chain.step({
        anchorX: 115,
        anchorY: 130,
        windX: 0.05,
        timeSec: 0.016,
        floorY: 400,
        capsules,
      });
      for (let i = 1; i < nodes.length; i++) {
        for (const cap of capsules) {
          const d = pointToSegDist(nodes[i].x, nodes[i].y, cap);
          expect(d, `node ${i} penetrated capsule (${cap.ax},${cap.ay})`).toBeGreaterThanOrEqual(
            cap.radius - 1e-3
          );
        }
      }
    });

    it('survives 1000 px/s anchor whip with bounded segments & finite positions', () => {
      const chain = new VerletClothChain({ nodeCount: 8, segmentLength: 12 });
      const segLen = 12;
      const dt = 1 / 60;
      for (let f = 0; f < 60; f++) {
        const t = f * dt;
        const ax = 100 + t * 1000;
        const nodes = chain.step({
          anchorX: ax,
          anchorY: 120 + Math.sin(t * 20) * 15,
          windX: 0.4,
          timeSec: t,
          floorY: 500,
          segmentLength: segLen,
          dtSec: dt,
        });
        for (let i = 0; i < nodes.length; i++) {
          expect(Number.isFinite(nodes[i].x)).toBe(true);
          expect(Number.isFinite(nodes[i].y)).toBe(true);
          if (i > 0) {
            const d = Math.hypot(nodes[i].x - nodes[i - 1].x, nodes[i].y - nodes[i - 1].y);
            expect(d).toBeLessThanOrEqual(segLen * 1.05 + 1e-3);
          }
        }
      }
    });

    it('guarantees rewind determinism across t = 0.001..1000s', () => {
      const timestamps = [0.001, 0.25, 1.5, 42.125, 250.75, 1000];
      const evalAt = (t: number) =>
        evaluateDeterministicVerletRibbon({
          anchorX: 120 + Math.sin(t * 2.5) * 18,
          anchorY: 90,
          windX: 1.2,
          timeSec: t,
          floorY: 400,
          segmentLength: 10,
          nodeCount: 8,
          material: 'hair',
          anchorTrajectory: (tau) => ({ x: 120 + Math.sin(tau * 2.5) * 18, y: 90 }),
        }).map((p) => ({ x: p.x, y: p.y }));

      const forward = timestamps.map((t) => evalAt(t));
      const reversed = [...timestamps].reverse().map((t) => evalAt(t)).reverse();
      expect(reversed).toEqual(forward);
    });
  });

  // =========================================================================
  // 2. cartoonMotionEngine.ts + filmMocapLipSync.ts + normalMapEngine.ts
  // =========================================================================
  describe('facial micro-life, pose arc blend, lip-sync & normal map edge cases', () => {
    it('evaluateFacialMicroLife handles negative, huge (10000s) and NaN timeSec safely', () => {
      for (const t of [-5, -0.001, 0, 10000, NaN, Infinity]) {
        const res = evaluateFacialMicroLife(t, 17, 0.5);
        expect(Number.isFinite(res.blink)).toBe(true);
        expect(res.blink).toBeGreaterThanOrEqual(0);
        expect(res.blink).toBeLessThanOrEqual(1);
        expect(Number.isFinite(res.eyeDartX)).toBe(true);
        expect(Math.abs(res.eyeDartX)).toBeLessThanOrEqual(0.08 + 1e-6);
        expect(Number.isFinite(res.eyeDartY)).toBe(true);
        expect(Math.abs(res.eyeDartY)).toBeLessThanOrEqual(0.04 + 1e-6);
        expect(Number.isFinite(res.jawDip)).toBe(true);
        expect(Number.isFinite(res.cheekSquash)).toBe(true);
      }
    });

    it('blendArticulatedPosesWithArc preserves sx*sy===1 and endpoint continuity at t=0 and t=1', () => {
      const fromPose = evaluateCartoonDancePose(0.25, null, 24, 'cool');
      const toPose = evaluateCartoonDancePose(0.75, null, 24, 'sprint');

      const p0 = blendArticulatedPosesWithArc(fromPose, toPose, 0);
      const pEps0 = blendArticulatedPosesWithArc(fromPose, toPose, 1e-5);
      const pEps1 = blendArticulatedPosesWithArc(fromPose, toPose, 1 - 1e-5);
      const p1 = blendArticulatedPosesWithArc(fromPose, toPose, 1);

      expect(Math.abs(pEps0.hipShiftX - p0.hipShiftX)).toBeLessThan(1e-3);
      expect(Math.abs(pEps0.torsoLeanRad - p0.torsoLeanRad)).toBeLessThan(1e-3);
      expect(Math.abs(pEps0.leftArmAngle - p0.leftArmAngle)).toBeLessThan(1e-3);
      expect(Math.abs(pEps1.hipShiftX - p1.hipShiftX)).toBeLessThan(1e-3);
      expect(Math.abs(pEps1.torsoLeanRad - p1.torsoLeanRad)).toBeLessThan(1e-3);
      expect(Math.abs(pEps1.leftArmAngle - p1.leftArmAngle)).toBeLessThan(1e-3);

      for (const t of [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) {
        const blended = blendArticulatedPosesWithArc(fromPose, toPose, t);
        expect(blended.squashX * blended.squashY).toBeCloseTo(1, 6);
      }
    });

    it('sampleVoiceLipSync handles empty timeline, t<0, t>duration, NaN energy, and rapid alternating M/B/P + vowels', () => {
      const emptyTrack: VoiceLipSyncTrack = {
        audioBlobKey: 'empty',
        durationSec: 0,
        sampleRateHz: 24,
        frames: [],
        waveform: [],
        source: 'mic',
        label: 'Empty',
      };
      expect(sampleVoiceLipSync(emptyTrack, 0)).toEqual({
        mouthOpen: 0,
        viseme: 'closed',
        mouthOpenWeight: 0,
        jawSquash: 0,
      });

      const fps = 24;
      const pattern: Array<{ viseme: VoiceLipSyncTrack['frames'][0]['viseme']; energy: number }> = [
        { viseme: 'closed', energy: 0 },
        { viseme: 'AA', energy: 0.9 },
        { viseme: 'closed', energy: 0 },
        { viseme: 'EE', energy: 0.85 },
        { viseme: 'closed', energy: 0 },
        { viseme: 'OH', energy: 0.88 },
        { viseme: 'closed', energy: 0 },
        { viseme: 'OO', energy: 0.75 },
        { viseme: 'closed', energy: 0 },
        { viseme: 'FV', energy: 0.6 },
      ];
      const track: VoiceLipSyncTrack = {
        audioBlobKey: 'rapid',
        durationSec: pattern.length / fps,
        sampleRateHz: fps,
        frames: pattern.map((item, idx) => ({
          t: Number((idx / fps).toFixed(3)),
          viseme: item.viseme,
          energy: item.energy,
        })),
        waveform: new Array(48).fill(0.5),
        source: 'mic',
        label: 'Rapid',
      };

      expect(sampleVoiceLipSync(track, -0.5).viseme).toBe('closed');
      expect(sampleVoiceLipSync(track, -0.5).mouthOpen).toBe(0);
      expect(sampleVoiceLipSync(track, track.durationSec + 0.5).viseme).toBe('closed');
      expect(sampleVoiceLipSync(track, Number.NaN).viseme).toBe('closed');

      for (let i = 0; i < pattern.length; i++) {
        const s = sampleVoiceLipSync(track, (i + 0.5) / fps);
        expect(s.viseme).toBe(pattern[i].viseme);
        expect(Number.isFinite(s.mouthOpen)).toBe(true);
        expect(Number.isFinite(s.mouthOpenWeight)).toBe(true);
        if (pattern[i].viseme === 'closed') {
          expect(s.mouthOpen).toBe(0);
        } else {
          expect(s.mouthOpen).toBeGreaterThan(0);
        }
      }

      // NaN energy inside a corrupt saved frame should not poison envelope
      const nanTrack: VoiceLipSyncTrack = {
        ...track,
        frames: [{ t: 0, viseme: 'AA', energy: Number.NaN }],
        durationSec: 0.2,
      };
      const nanSample = sampleVoiceLipSync(nanTrack, 0.02);
      expect(Number.isFinite(nanSample.mouthOpen)).toBe(true);
      expect(Number.isFinite(nanSample.mouthOpenWeight)).toBe(true);
    });

    it('computeDepthAndNormalRGBA preserves alpha=255 and unit normals on 1x1 opaque, 1px line, and multi-limb silhouettes', () => {
      // 1x1 opaque pixel
      const oneByOne = new Uint8ClampedArray([200, 150, 100, 255]);
      const res1x1 = computeDepthAndNormalRGBA(oneByOne, 1, 1);
      expect(res1x1.normalRgba[3]).toBe(255);
      expect(res1x1.depthRgba[3]).toBe(255);

      // 32x32 thin 1px horizontal line
      const wLine = 32;
      const hLine = 32;
      const lineRgba = new Uint8ClampedArray(wLine * hLine * 4);
      for (let x = 4; x <= 28; x++) {
        const o = (16 * wLine + x) * 4;
        lineRgba[o] = 30;
        lineRgba[o + 1] = 30;
        lineRgba[o + 2] = 30;
        lineRgba[o + 3] = 255;
      }
      const resLine = computeDepthAndNormalRGBA(lineRgba, wLine, hLine);
      for (let i = 0; i < wLine * hLine; i++) {
        const o = i * 4;
        if (lineRgba[o + 3] > 28) {
          expect(resLine.normalRgba[o + 3]).toBe(255);
          const nx = (resLine.normalRgba[o] / 255) * 2 - 1;
          const ny = (resLine.normalRgba[o + 1] / 255) * 2 - 1;
          const nz = (resLine.normalRgba[o + 2] / 255) * 2 - 1;
          const mag = Math.hypot(nx, ny, nz);
          expect(mag).toBeGreaterThan(0.95);
          expect(mag).toBeLessThan(1.05);
        } else {
          expect(resLine.normalRgba[o + 3]).toBe(0);
        }
      }

      // Multi-limb humanoid silhouette
      const { rgba, w, h } = makeCreatureSilhouette('humanoid');
      const resMulti = computeDepthAndNormalRGBA(rgba, w, h);
      for (let i = 0; i < w * h; i++) {
        const o = i * 4;
        if (rgba[o + 3] > 28) {
          expect(resMulti.normalRgba[o + 3]).toBe(255);
          const nx = (resMulti.normalRgba[o] / 255) * 2 - 1;
          const ny = (resMulti.normalRgba[o + 1] / 255) * 2 - 1;
          const nz = (resMulti.normalRgba[o + 2] / 255) * 2 - 1;
          const mag = Math.hypot(nx, ny, nz);
          expect(mag).toBeGreaterThan(0.95);
          expect(mag).toBeLessThan(1.05);
        } else {
          expect(resMulti.normalRgba[o + 3]).toBe(0);
        }
      }
    });
  });

  // =========================================================================
  // 3. meshWarpEngine + puppetEngine + film25dEngine + projectSchemaValidator + viewRigBlender
  // =========================================================================
  describe('mesh presets (7x6), autoSplit creature/cape, film25d, schema fuzz & viewRigBlender degeneracy', () => {
    it('generateMeshPresetFrames animates all 7 UniversalCreatureClass x 6 presets including custom & tail pins', () => {
      const classes: UniversalCreatureClass[] = [
        'humanoid',
        'quadruped',
        'avian_winged',
        'aquatic_fish',
        'serpentine_tentacle',
        'biped_tailed',
        'amorphous_vehicle',
      ];
      const presets: MeshPresetId[] = ['breathe', 'bounce', 'walk', 'wave', 'dance', 'stretch'];
      const pins: MeshPin[] = [
        { id: 'pin_root', label: 'Gövde', role: 'root', x: 0.5, y: 0.5 },
        { id: 'pin_head', label: 'Baş', role: 'head', x: 0.5, y: 0.2 },
        { id: 'pin_hl', label: 'Sol', role: 'hand-l', x: 0.2, y: 0.45 },
        { id: 'pin_hr', label: 'Sağ', role: 'hand-r', x: 0.8, y: 0.45 },
        { id: 'pin_fl', label: 'Sol Ayak', role: 'foot-l', x: 0.4, y: 0.88 },
        { id: 'pin_fr', label: 'Sağ Ayak', role: 'foot-r', x: 0.6, y: 0.88 },
        { id: 'pin_tail', label: 'Kuyruk', role: 'tail', x: 0.15, y: 0.65 },
        { id: 'pin_custom_1', label: 'Pelerin', role: 'custom', x: 0.35, y: 0.6 },
      ];

      for (const cls of classes) {
        for (const preset of presets) {
          const frames = generateMeshPresetFrames(pins, 24, preset, cls);
          expect(frames).toHaveLength(24);
          let customMax = 0;
          for (const fr of frames) {
            for (const pin of pins) {
              const off = fr[pin.id];
              expect(off).toBeDefined();
              expect(Number.isFinite(off.dx)).toBe(true);
              expect(Number.isFinite(off.dy)).toBe(true);
              if (pin.role === 'custom') {
                customMax = Math.max(customMax, Math.hypot(off.dx, off.dy));
              }
            }
          }
          expect(customMax, `${cls}:${preset} custom pin should animate non-trivially`).toBeGreaterThan(
            1e-3
          );
        }
      }
    });

    it('autoSplitCanvasToPuppetParts handles all 7 creature classes and humanoid with cape without out-of-bounds crop', async () => {
      await installMockCanvasEnv(async () => {
        const classes: UniversalCreatureClass[] = [
          'humanoid',
          'quadruped',
          'avian_winged',
          'aquatic_fish',
          'serpentine_tentacle',
          'biped_tailed',
          'amorphous_vehicle',
        ];
        for (const cls of classes) {
          const { rgba, w, h } = makeCreatureSilhouette(cls, cls === 'humanoid');
          const srcCanvas = document.createElement('canvas');
          srcCanvas.width = w;
          srcCanvas.height = h;
          const ctx = srcCanvas.getContext('2d')!;
          const img = ctx.createImageData(w, h);
          img.data.set(rgba);
          ctx.putImageData(img, 0, 0);

          let seq = 0;
          const saveLeasedBlob = async () => `blob_${cls}_${++seq}`;
          const fakeLease: TransientBlobLeaseContext = {
            scope: 'guest',
            saveLeasedBlob,
            leaseBlob: saveLeasedBlob,
            pinExistingKey: () => {},
            commit: () => {},
          };

          const parts = await autoSplitCanvasToPuppetParts(srcCanvas, 'tr', { lease: fakeLease });
          expect(parts.length, `${cls} should produce >= 2 cutout parts`).toBeGreaterThanOrEqual(2);
          for (const p of parts) {
            expect(p.x).toBeGreaterThanOrEqual(0);
            expect(p.y).toBeGreaterThanOrEqual(0);
            expect(p.x + p.w).toBeLessThanOrEqual(w);
            expect(p.y + p.h).toBeLessThanOrEqual(h);
          }
        }
      });
    });

    it('film25dEngine evaluateAndRenderFilmSecondaryChains handles degenerate chains safely', () => {
      const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const shot = graph.shots[0];
      const pose = evaluateCharacterPose25D(shot, 0.5, graph.world.horizonY);
      const fakePack = {
        autoRigReport: {
          quality: {
            overallScore: 80,
            silhouetteContrast: 0.9,
            limbSeparation: 0.8,
            landmarkConfidence: 0.8,
            detectedCreatureClass: 'humanoid',
            creatureConfidence: 0.9,
            secondaryChainCount: 1,
            rigidPropCount: 0,
            warnings: [],
          },
          secondaryChains: [
            {
              id: 'deg_chain',
              material: 'scarf',
              anchorUV: { x: 0.5, y: 0.35 },
              tipUV: { x: 0.5, y: 0.35 },
              parentBoneIndex: 1,
              nodeCount: 1,
              segmentLengthNorm: 0,
              stiffness: 0.5,
              damping: 0.1,
              gravityScale: 0.8,
              mass: 0.8,
              halfWidthNorm: [0.02, 0.01],
            },
          ],
          props: [],
          jointLimits: [],
          recommendedPinSpecs: [],
          bodyCapsulesNorm: [
            { boneIndex: 1, aUV: { x: 0.5, y: 0.35 }, bUV: { x: 0.5, y: 0.35 }, radiusNorm: 0.1 },
          ],
        },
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
        pose,
        shot,
        graph.world,
        1280,
        720,
        0.5,
        graph.actor.styleDna,
        true
      );
      expect(chains.length).toBeGreaterThanOrEqual(1);
      for (const ch of chains) {
        for (const pt of ch.points) {
          expect(Number.isFinite(pt.x)).toBe(true);
          expect(Number.isFinite(pt.y)).toBe(true);
        }
      }
    });

    it('sanitizeMeshRig fuzzed with NaN, Infinity, -500, 99999, __proto__ creatureClass & prototype pollution keys', () => {
      const evilPayload = JSON.parse(`{
        "id": "proj_fuzz",
        "name": "Fuzz",
        "aspect": "16:9",
        "width": 1280,
        "height": 720,
        "fps": 12,
        "frames": [],
        "rigs": [],
        "palette": ["#1C1917"],
        "meshRigs": [{
          "id": "mr_fuzz",
          "name": "FuzzRig",
          "sourceBlobKey": "blob_ok",
          "sourceW": 99999,
          "sourceH": -500,
          "totalFrames": 99999,
          "lineBoil": 99999,
          "creatureClass": "__proto__",
          "__proto__": { "polluted": true },
          "constructor": { "polluted": true },
          "pins": [
            { "id": "p1", "label": "A", "role": "root", "x": 99999, "y": -500 },
            { "id": "p2", "label": "B", "role": "head", "x": null, "y": null }
          ],
          "frames": [
            {
              "__proto__": { "dx": 1, "dy": 1 },
              "constructor": { "dx": 1, "dy": 1 },
              "prototype": { "dx": 1, "dy": 1 },
              "p1": { "dx": 99999, "dy": -500 },
              "p2": { "dx": 1e309, "dy": -1e309 }
            }
          ],
          "mouthPos": { "x": 99999, "y": -500, "scale": 99999 },
          "autoRigSummary": { "score": 99999, "secondaryChainCount": -500, "rigidPropCount": 99999 }
        }]
      }`);

      const clean = sanitizeAndNormalizeProject(evilPayload, 'tr');
      expect(clean).not.toBeNull();
      expect(({} as Record<string, unknown>).polluted).toBeUndefined();

      const mr = clean!.meshRigs![0];
      expect(mr.creatureClass).toBeUndefined();
      expect(mr.sourceW).toBeLessThanOrEqual(4096);
      expect(mr.sourceH).toBeGreaterThanOrEqual(1);
      expect(mr.totalFrames).toBeLessThanOrEqual(600);
      expect(mr.lineBoil).toBeLessThanOrEqual(1);

      expect(Object.prototype.hasOwnProperty.call(mr.frames[0], '__proto__')).toBe(false);
      expect(Object.prototype.hasOwnProperty.call(mr.frames[0], 'constructor')).toBe(false);
      expect(Object.prototype.hasOwnProperty.call(mr.frames[0], 'prototype')).toBe(false);

      for (const fr of mr.frames) {
        for (const off of Object.values(fr)) {
          expect(Number.isFinite(off.dx)).toBe(true);
          expect(Number.isFinite(off.dy)).toBe(true);
          expect(Math.abs(off.dx)).toBeLessThanOrEqual(5);
          expect(Math.abs(off.dy)).toBeLessThanOrEqual(5);
        }
      }
    });

    it('computeMultiViewLayerAlignment stays finite on zero-span, inverted, and NaN/Infinity ViewAnchors', () => {
      const zeroSpan: ViewAnchors = {
        headTopV: 0.5,
        eyeLineV: 0.5,
        shoulderV: 0.5,
        hipV: 0.5,
        soleV: 0.5,
        centerU: 0.5,
        heightFrac: 0,
      };
      const invertedSpan: ViewAnchors = {
        headTopV: 0.9,
        eyeLineV: 0.8,
        shoulderV: 0.7,
        hipV: 0.3,
        soleV: 0.1,
        centerU: 0.5,
        heightFrac: 0,
      };

      const aZero = computeMultiViewLayerAlignment(zeroSpan, 0.5, 0.9, 0.8, 0.3, false, 400, 500);
      expect(Number.isFinite(aZero.scaleX)).toBe(true);
      expect(Number.isFinite(aZero.scaleY)).toBe(true);
      expect(Number.isFinite(aZero.regDx)).toBe(true);
      expect(Number.isFinite(aZero.regDy)).toBe(true);

      const aInv = computeMultiViewLayerAlignment(invertedSpan, 0.5, 0.9, 0.8, 0.3, true, 400, 500);
      expect(Number.isFinite(aInv.scaleX)).toBe(true);
      expect(Number.isFinite(aInv.scaleY)).toBe(true);

      const nanAnch: ViewAnchors = {
        headTopV: Number.NaN,
        eyeLineV: Number.NaN,
        shoulderV: Number.NaN,
        hipV: Number.NaN,
        soleV: Number.NaN,
        centerU: Number.NaN,
        heightFrac: Number.NaN,
      };
      const aNan = computeMultiViewLayerAlignment(nanAnch, 0.5, 0.9, Number.NaN, Number.NaN, false, 400, 500);
      expect(Number.isFinite(aNan.scaleX)).toBe(true);
      expect(Number.isFinite(aNan.scaleY)).toBe(true);
      expect(Number.isFinite(aNan.regDx)).toBe(true);
      expect(Number.isFinite(aNan.regDy)).toBe(true);
    });
  });
});

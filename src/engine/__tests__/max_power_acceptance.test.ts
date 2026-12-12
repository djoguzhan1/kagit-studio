import { describe, expect, it } from 'vitest';
import {
  analyzeAutoRigRGBA,
  SECONDARY_CHAIN_MATERIAL_PRESETS,
} from '../autoRigSetupEngine';
import { solveGeodesicArapMesh } from '../arapSolver';
import {
  analyzeDrawingAnatomyFromPixels,
  evaluateCartoonRainWalkPose,
  evaluateFacialMicroLife,
  renderMultiLayerRiggedCharacter,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import {
  buildConformingSkinnedMeshRGBA,
  SKIN_BONE_INDEX,
  type ConformingSkinnedMesh,
  type UniversalCreatureClass,
} from '../conformingMeshEngine';
import { saveBlob, type TransientBlobLeaseContext } from '../db';
import {
  computeSoftIKReach,
  evaluateConformingSkinnedMesh,
} from '../dualQuatSkinning';
import {
  compileDirectorPromptToFilmGraph,
  DIRECTOR_PRESETS,
  evaluateAndRenderFilmSecondaryChains,
  evaluateCharacterPose25D,
} from '../film25dEngine';
import { createFacialActingState } from '../facialActingEngine';
import { analyzePCMToLipSyncTrack, sampleVoiceLipSync } from '../filmMocapLipSync';
import {
  createMeshPinsFromAutoRigReport,
  generateMeshPresetFrames,
  renderMeshWarpFrame,
  type MeshPresetId,
} from '../meshWarpEngine';
import { computeDepthAndNormalRGBA } from '../normalMapEngine';
import { sanitizeAndNormalizeProject } from '../projectSchemaValidator';
import {
  autoSplitCanvasToPuppetParts,
  wouldCreateBoneCycle,
} from '../puppetEngine';
import {
  evaluateCreaseVolumeBulge2D,
  evaluatePolarCoRPoint2D,
  resolveDistalHingePivotUV,
  type GpuBoneTransform2D,
} from '../renderParitySpec';
import {
  buildRiggedCharacterPack,
  prepareRigPackBaseRGBA,
} from '../skeletonSkinEngine';
import {
  evaluateUniversalCreatureMesh,
  UNIVERSAL_CREATURE_CATALOG,
} from '../universalCreatureRig';
import {
  evaluateDeterministicVerletRibbon,
  getVerletMaterialPreset,
  VerletClothChain,
  type VerletCapsule,
} from '../verletPhysics';
import { computeCreaseUntangleDeltaIfFolded } from '../webglResourcePool';
import type { VoiceLipSyncTrack } from '../../types/film';
import type { MeshWarpRig } from '../../types/studio';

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

function makeHumanoidWithCapePonytailAndProp(
  w = 200,
  h = 240,
  options: { withPonytail?: boolean; withCape?: boolean; withRightCane?: boolean } = {}
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = Math.round(w * 0.5);
  // Head
  paintCircle(rgba, w, h, cx, 36, 18, 244, 214, 188);
  if (options.withPonytail) {
    paintRect(rgba, w, h, cx - 50, 26, cx - 16, 44, 92, 52, 32);
    paintRect(rgba, w, h, cx - 60, 42, cx - 40, 84, 92, 52, 32);
  }
  // Torso
  paintRect(rgba, w, h, cx - 24, 56, cx + 24, 130, 48, 76, 158);
  if (options.withCape) {
    paintRect(rgba, w, h, cx - 72, 60, cx - 22, 174, 168, 38, 48);
  }
  // Arms with shoulder bridge
  paintRect(rgba, w, h, cx - 52, 60, cx - 24, 76, 48, 76, 158);
  paintRect(rgba, w, h, cx - 54, 76, cx - 34, 134, 212, 82, 66);
  paintRect(rgba, w, h, cx + 24, 60, cx + 52, 76, 48, 76, 158);
  paintRect(rgba, w, h, cx + 34, 76, cx + 56, 134, 212, 82, 66);
  if (options.withRightCane) {
    paintRect(rgba, w, h, cx + 34, 128, cx + 62, 144, 244, 224, 206);
    paintRect(rgba, w, h, cx + 46, 144, cx + 52, 228, 28, 24, 22);
  }
  // Legs + shoes
  paintRect(rgba, w, h, cx - 22, 130, cx - 4, 210, 42, 46, 62);
  paintRect(rgba, w, h, cx + 4, 130, cx + 22, 210, 42, 46, 62);
  paintRect(rgba, w, h, cx - 26, 210, cx - 2, 226, 166, 98, 44);
  paintRect(rgba, w, h, cx + 2, 210, cx + 28, 226, 166, 98, 44);
  return rgba;
}

function makeNonHumanoidSilhouette(cls: UniversalCreatureClass): {
  rgba: Uint8ClampedArray;
  w: number;
  h: number;
} {
  const w = 180;
  const h = 180;
  const rgba = new Uint8ClampedArray(w * h * 4);
  if (cls === 'quadruped') {
    paintRect(rgba, w, h, 36, 72, 134, 108, 220, 140, 60);
    paintCircle(rgba, w, h, 142, 66, 22, 220, 140, 60);
    paintRect(rgba, w, h, 42, 106, 56, 162, 200, 120, 50);
    paintRect(rgba, w, h, 64, 106, 78, 162, 190, 110, 45);
    paintRect(rgba, w, h, 104, 106, 118, 162, 200, 120, 50);
    paintRect(rgba, w, h, 124, 106, 138, 162, 190, 110, 45);
    paintRect(rgba, w, h, 14, 54, 40, 78, 200, 120, 50);
  } else if (cls === 'avian_winged') {
    paintCircle(rgba, w, h, 90, 86, 26, 70, 130, 210);
    paintCircle(rgba, w, h, 90, 46, 16, 70, 130, 210);
    paintRect(rgba, w, h, 10, 56, 72, 86, 50, 105, 190);
    paintRect(rgba, w, h, 108, 56, 170, 86, 50, 105, 190);
    paintRect(rgba, w, h, 78, 110, 86, 152, 220, 160, 40);
    paintRect(rgba, w, h, 94, 110, 102, 152, 220, 160, 40);
  } else if (cls === 'serpentine_tentacle') {
    paintRect(rgba, w, h, 10, 78, 170, 102, 55, 175, 85);
    paintCircle(rgba, w, h, 162, 90, 14, 45, 155, 70);
  } else if (cls === 'biped_tailed') {
    paintCircle(rgba, w, h, 112, 34, 20, 70, 160, 75);
    paintRect(rgba, w, h, 72, 48, 122, 118, 70, 160, 75);
    paintRect(rgba, w, h, 74, 116, 92, 168, 60, 140, 65);
    paintRect(rgba, w, h, 104, 116, 122, 168, 60, 140, 65);
    paintRect(rgba, w, h, 12, 92, 76, 116, 65, 148, 70);
  } else {
    paintCircle(rgba, w, h, 90, 32, 18, 240, 210, 185);
    paintRect(rgba, w, h, 68, 52, 112, 112, 45, 70, 160);
    paintRect(rgba, w, h, 42, 56, 64, 108, 210, 65, 65);
    paintRect(rgba, w, h, 116, 56, 138, 108, 210, 65, 65);
    paintRect(rgba, w, h, 70, 112, 86, 168, 40, 45, 60);
    paintRect(rgba, w, h, 94, 112, 110, 168, 40, 45, 60);
  }
  return { rgba, w, h };
}

function withMockDomCanvasEnv<T>(
  fn: (helpers: {
    makeCanvasFromRgba: (rgba: Uint8ClampedArray, w: number, h: number) => HTMLCanvasElement;
    makeBlobFromRgba: (rgba: Uint8ClampedArray, w: number, h: number) => Blob;
    getOps: (canvas: HTMLCanvasElement) => string[];
    countOpaquePixels: (canvas: HTMLCanvasElement) => number;
  }) => Promise<T> | T
): Promise<T> | T {
  const prevDoc = (globalThis as Record<string, unknown>).document;
  const prevImgData = (globalThis as Record<string, unknown>).ImageData;
  const prevCreateBitmap = (globalThis as Record<string, unknown>).createImageBitmap;
  const blobPixels = new WeakMap<Blob, { rgba: Uint8ClampedArray; w: number; h: number }>();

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
    width = 180;
    height = 180;
    _buf = new Uint8ClampedArray(180 * 180 * 4);
    _ops: string[] = [];
    _ctx: CanvasRenderingContext2D | null = null;

    private ensureBuf() {
      const need = Math.max(1, this.width) * Math.max(1, this.height) * 4;
      if (this._buf.length !== need) {
        this._buf = new Uint8ClampedArray(need);
      }
    }

    getContext(kind?: string): CanvasRenderingContext2D | null {
      if (kind && kind !== '2d') return null;
      this.ensureBuf();
      if (this._ctx) return this._ctx;
      const self = this;
      const gradStub = { addColorStop() {} };
      this._ctx = {
        canvas: self,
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
        save() { self._ops.push('save'); },
        restore() { self._ops.push('restore'); },
        translate() { self._ops.push('translate'); },
        rotate() { self._ops.push('rotate'); },
        scale() { self._ops.push('scale'); },
        transform() { self._ops.push('transform'); },
        setTransform() { self._ops.push('setTransform'); },
        beginPath() { self._ops.push('beginPath'); },
        closePath() { self._ops.push('closePath'); },
        moveTo() { self._ops.push('moveTo'); },
        lineTo() { self._ops.push('lineTo'); },
        quadraticCurveTo() { self._ops.push('quadraticCurveTo'); },
        bezierCurveTo() { self._ops.push('bezierCurveTo'); },
        arc() { self._ops.push('arc'); },
        ellipse() { self._ops.push('ellipse'); },
        roundRect() { self._ops.push('roundRect'); },
        rect() { self._ops.push('rect'); },
        clip() { self._ops.push('clip'); },
        fill() { self._ops.push('fill'); },
        stroke() { self._ops.push('stroke'); },
        setLineDash() {},
        measureText(t: string) { return { width: t.length * 7 }; },
        fillText() { self._ops.push('fillText'); },
        createLinearGradient() { return gradStub; },
        createRadialGradient() { return gradStub; },
        fillRect(x = 0, y = 0, w = self.width, h = self.height) {
          self.ensureBuf();
          self._ops.push('fillRect');
          const ix0 = Math.max(0, Math.floor(x));
          const iy0 = Math.max(0, Math.floor(y));
          const ix1 = Math.min(self.width, Math.ceil(x + w));
          const iy1 = Math.min(self.height, Math.ceil(y + h));
          for (let py = iy0; py < iy1; py++) {
            for (let px = ix0; px < ix1; px++) {
              const o = (py * self.width + px) * 4;
              self._buf[o] = 240;
              self._buf[o + 1] = 235;
              self._buf[o + 2] = 225;
              self._buf[o + 3] = 255;
            }
          }
        },
        clearRect() {
          self.ensureBuf();
          self._buf.fill(0);
          self._ops.push('clearRect');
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
          self._ops.push('putImageData');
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
        drawImage(
          src: MockCanvas,
          sx = 0,
          sy = 0,
          sw?: number,
          sh?: number,
          dx = 0,
          dy = 0,
          dw?: number,
          dh?: number
        ) {
          self.ensureBuf();
          self._ops.push('drawImage');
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
          if (dx === undefined || dy === undefined) {
            // 5-arg form drawImage(img, dx, dy, dw, dh)
            const dstX = sx;
            const dstY = sy;
            const dstW = Math.max(1, Math.round(sw));
            const dstH = Math.max(1, Math.round(sh ?? srcH));
            for (let y = 0; y < dstH; y++) {
              const ty = Math.round(dstY + y);
              const rsy = Math.min(srcH - 1, Math.max(0, Math.round((y / dstH) * srcH)));
              if (ty < 0 || ty >= self.height) continue;
              for (let x = 0; x < dstW; x++) {
                const tx = Math.round(dstX + x);
                const rsx = Math.min(srcW - 1, Math.max(0, Math.round((x / dstW) * srcW)));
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
      } as unknown as CanvasRenderingContext2D;
      return this._ctx;
    }

    toBlob(cb: (b: Blob | null) => void) {
      const b = new Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' });
      blobPixels.set(b, { rgba: new Uint8ClampedArray(this._buf), w: this.width, h: this.height });
      cb(b);
    }
  }

  (globalThis as Record<string, unknown>).ImageData = MockImageData;
  (globalThis as Record<string, unknown>).document = {
    documentElement: { lang: 'tr' },
    createElement: (tag: string) => (tag === 'canvas' ? new MockCanvas() : {}),
  };
  (globalThis as Record<string, unknown>).createImageBitmap = async (src: unknown) => {
    if (src instanceof Blob) {
      const rec = blobPixels.get(src);
      if (rec) {
        const mc = new MockCanvas();
        mc.width = rec.w;
        mc.height = rec.h;
        mc._buf = new Uint8ClampedArray(rec.rgba);
        return Object.assign(mc, { close() {} });
      }
    }
    const fallback = new MockCanvas();
    return Object.assign(fallback, { close() {} });
  };

  const makeCanvasFromRgba = (rgba: Uint8ClampedArray, w: number, h: number): HTMLCanvasElement => {
    const c = new MockCanvas();
    c.width = w;
    c.height = h;
    c._buf = new Uint8ClampedArray(rgba);
    return c as unknown as HTMLCanvasElement;
  };

  const makeBlobFromRgba = (rgba: Uint8ClampedArray, w: number, h: number): Blob => {
    const b = new Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' });
    blobPixels.set(b, { rgba: new Uint8ClampedArray(rgba), w, h });
    return b;
  };

  const getOps = (canvas: HTMLCanvasElement): string[] =>
    ((canvas as unknown as MockCanvas)._ops ?? []).slice();

  const countOpaquePixels = (canvas: HTMLCanvasElement): number => {
    const buf = (canvas as unknown as MockCanvas)._buf;
    if (!buf) return 0;
    let cnt = 0;
    for (let i = 3; i < buf.length; i += 4) {
      if (buf[i] > 16) cnt++;
    }
    return cnt;
  };

  const restore = () => {
    (globalThis as Record<string, unknown>).document = prevDoc;
    (globalThis as Record<string, unknown>).ImageData = prevImgData;
    (globalThis as Record<string, unknown>).createImageBitmap = prevCreateBitmap;
  };

  try {
    const res = fn({ makeCanvasFromRgba, makeBlobFromRgba, getOps, countOpaquePixels });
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

function simulateGpuVertexPositions(
  mesh: ConformingSkinnedMesh,
  gpuBones: readonly GpuBoneTransform2D[],
  bounds: { x: number; y: number; w: number; h: number }
): Float32Array {
  const untangleDelta = computeCreaseUntangleDeltaIfFolded(mesh, gpuBones, bounds, null, 0);
  const out = new Float32Array(mesh.vertexCount * 2);
  const corOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
  const shOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
  const shLPivX = (mesh.bones[3]?.start.x ?? 0.35) * bounds.w;
  const shLPivY = (mesh.bones[3]?.start.y ?? 0.35) * bounds.h;
  const shRPivX = (mesh.bones[5]?.start.x ?? 0.65) * bounds.w;
  const shRPivY = (mesh.bones[5]?.start.y ?? 0.35) * bounds.h;
  const isSpine = (b: number) => b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15;

  for (let vi = 0; vi < mesh.vertexCount; vi++) {
    const px = mesh.restUV[vi * 2] * bounds.w;
    const py = mesh.restUV[vi * 2 + 1] * bounds.h;
    const o4 = vi * 4;
    const b0 = mesh.boneIndices[o4];
    const b1 = mesh.boneIndices[o4 + 1];
    const b2 = mesh.boneIndices[o4 + 2];
    const b3 = mesh.boneIndices[o4 + 3];
    const w0 = mesh.boneWeights[o4];
    const w1 = mesh.boneWeights[o4 + 1];
    const w2 = mesh.boneWeights[o4 + 2];
    const w3 = mesh.boneWeights[o4 + 3];

    let validCor = Boolean(mesh.corUV && mesh.corUV[vi * 2] >= -0.5);
    let corX = validCor ? mesh.corUV![vi * 2] * bounds.w : 0;
    let corY = validCor ? mesh.corUV![vi * 2 + 1] * bounds.h : 0;
    if (!validCor && w0 < 0.999999 && w1 > 1e-6) {
      const fb = resolveDistalHingePivotUV(mesh.bones, b0, b1);
      if (fb) {
        validCor = true;
        corX = fb.x * bounds.w;
        corY = fb.y * bounds.h;
      }
    }

    evaluatePolarCoRPoint2D(
      px,
      py,
      corX,
      corY,
      validCor,
      gpuBones,
      b0,
      b1,
      b2,
      b3,
      w0,
      w1,
      w2,
      w3,
      corOut
    );
    let lx = corOut.x;
    let ly = corOut.y;

    if (!validCor && gpuBones.length > 5) {
      let hasSpine = false;
      let armL = 0;
      let armR = 0;
      for (let k = 0; k < 4; k++) {
        const w = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
        if (w <= 1e-6) continue;
        const b = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
        if (isSpine(b)) hasSpine = true;
        if (b === 3 || b === 4) armL += w;
        else if (b === 5 || b === 6) armR += w;
      }
      if (hasSpine && (armL > 0.005 || armR > 0.005)) {
        const isLeft = armL >= armR;
        const armAbsRot = Math.abs(gpuBones[isLeft ? 3 : 5]?.rotRad ?? 0);
        if (armAbsRot > 0.72) {
          const tHigh = Math.min(1, (armAbsRot - 0.72) / 0.65);
          const dqsMix = tHigh * tHigh * (3 - 2 * tHigh) * 0.62;
          evaluatePolarCoRPoint2D(
            px,
            py,
            isLeft ? shLPivX : shRPivX,
            isLeft ? shLPivY : shRPivY,
            true,
            gpuBones,
            b0,
            b1,
            b2,
            b3,
            w0,
            w1,
            w2,
            w3,
            shOut
          );
          lx = lx * (1 - dqsMix) + shOut.x * dqsMix;
          ly = ly * (1 - dqsMix) + shOut.y * dqsMix;
        }
      }
    }

    const ux = untangleDelta ? untangleDelta[vi * 2] : 0;
    const uy = untangleDelta ? untangleDelta[vi * 2 + 1] : 0;
    out[vi * 2] = bounds.x + lx + ux;
    out[vi * 2 + 1] = bounds.y + ly + uy;
  }
  return out;
}

function pointToCapsuleDist(px: number, py: number, cap: VerletCapsule): number {
  const abx = cap.bx - cap.ax;
  const aby = cap.by - cap.ay;
  const lenSq = abx * abx + aby * aby;
  const t = lenSq > 1e-8 ? Math.max(0, Math.min(1, ((px - cap.ax) * abx + (py - cap.ay) * aby) / lenSq)) : 0;
  return Math.hypot(px - (cap.ax + abx * t), py - (cap.ay + aby * t));
}

describe('Max-Power Animation & Auto-Rigging Acceptance Suite (Stage 2 Gate)', () => {
  it('1. Zero-click auto-rigging (prepareRigPackBaseRGBA / buildRiggedCharacterPack + analyzeAutoRigRGBA) handles humanoid with cape/ponytail/prop and all non-humanoid classes', () => {
    withMockDomCanvasEnv(({ makeCanvasFromRgba }) => {
      // (a) Humanoid with ponytail + rigid cane prop
      const hw = 200;
      const hh = 240;
      const ponytailHero = makeHumanoidWithCapePonytailAndProp(hw, hh, {
        withPonytail: true,
        withRightCane: true,
      });
      const hAnat = analyzeDrawingAnatomyFromPixels(ponytailHero, hw, hh);
      const hBase = prepareRigPackBaseRGBA(ponytailHero, hw, hh, hAnat);
      expect(hBase.autoRigReport).toBeDefined();
      expect(hBase.autoRigReport!.quality.overallScore).toBeGreaterThanOrEqual(45);
      expect(hBase.autoRigReport!.quality.overallScore).toBeLessThanOrEqual(100);
      expect(hBase.autoRigReport!.bodyCapsulesNorm.length).toBeGreaterThanOrEqual(3);
      for (const cap of hBase.autoRigReport!.bodyCapsulesNorm) {
        expect(cap.boneIndex).toBeGreaterThanOrEqual(0);
        expect(cap.boneIndex).toBeLessThan(21);
        expect(cap.radiusNorm).toBeGreaterThan(0.01);
      }

      const hairChain = hBase.autoRigReport!.secondaryChains.find((c) => c.material === 'hair');
      expect(hairChain).toBeDefined();
      expect(hairChain!.stiffness).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair.stiffness);
      expect(hBase.autoRigReport!.props.some((p) => p.side === 'right')).toBe(true);

      // (b) Humanoid with asymmetric cape
      const capeHero = makeHumanoidWithCapePonytailAndProp(hw, hh, { withCape: true });
      const capeAnat = analyzeDrawingAnatomyFromPixels(capeHero, hw, hh);
      const capePack = buildRiggedCharacterPack(makeCanvasFromRgba(capeHero, hw, hh), capeAnat, {
        creatureClass: 'humanoid',
      });
      expect(capePack.autoRigReport).toBeDefined();
      expect(capePack.autoRigReport!.quality.overallScore).toBeGreaterThanOrEqual(45);
      const capeChain = capePack.autoRigReport!.secondaryChains.find((c) => c.material === 'cape');
      expect(capeChain).toBeDefined();
      expect(capeChain!.stiffness).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.cape.stiffness);

      // (c) Non-humanoids: quadruped, avian_winged, serpentine_tentacle, biped_tailed
      const nonHumanoids: UniversalCreatureClass[] = [
        'quadruped',
        'avian_winged',
        'serpentine_tentacle',
        'biped_tailed',
      ];
      for (const cls of nonHumanoids) {
        const { rgba, w, h } = makeNonHumanoidSilhouette(cls);
        const anat = analyzeDrawingAnatomyFromPixels(rgba, w, h);
        const directReport = analyzeAutoRigRGBA(rgba, w, h, { anatomy: anat });
        expect(directReport.quality.detectedCreatureClass).toBe(cls);
        expect(directReport.quality.overallScore).toBeGreaterThanOrEqual(45);
        expect(directReport.quality.overallScore).toBeLessThanOrEqual(100);

        const pack = buildRiggedCharacterPack(makeCanvasFromRgba(rgba, w, h), anat);
        expect(pack.creatureClass).toBe(cls);
        expect(pack.autoRigReport).toBeDefined();
        expect(pack.eyeAnchors).toBeDefined();
        expect(Number.isFinite(pack.eyeAnchors!.left.x)).toBe(true);
        expect(Number.isFinite(pack.eyeAnchors!.right.y)).toBe(true);

        const boneCount = UNIVERSAL_CREATURE_CATALOG[cls].boneCount;
        for (const cap of pack.autoRigReport!.bodyCapsulesNorm) {
          expect(cap.boneIndex).toBeGreaterThanOrEqual(0);
          expect(cap.boneIndex).toBeLessThan(boneCount);
        }

        if (cls === 'quadruped' || cls === 'biped_tailed') {
          expect(pack.autoRigReport!.secondaryChains.some((c) => c.material === 'tail')).toBe(true);
        }

        expect(pack.skinnedMesh).not.toBeNull();
        expect(pack.skinnedMesh!.bones.length).toBe(boneCount);
        if (cls === 'quadruped' || cls === 'avian_winged' || cls === 'biped_tailed') {
          expect(pack.skinnedMesh!.inpaintedSubPatches).toBeDefined();
          expect(pack.skinnedMesh!.inpaintedSubPatches!.length).toBeGreaterThan(0);
          for (const sp of pack.skinnedMesh!.inpaintedSubPatches!) {
            expect(sp.boneIndex).toBeGreaterThanOrEqual(0);
            expect(sp.boneIndex).toBeLessThan(boneCount);
            if (cls === 'quadruped' || cls === 'avian_winged') {
              expect(sp.boneIndex).not.toBe(12);
            }
          }
        }

        const evalCreature = evaluateUniversalCreatureMesh(
          pack.skinnedMesh!,
          { x: 20, y: 20, w: 220, h: 220 },
          { timeSec: 0.35, action: cls === 'serpentine_tentacle' ? 'slither' : 'walk-natural' }
        );
        expect(evalCreature.invertedTriangles).toBe(0);
        expect(evalCreature.eyeAnchors).toBeDefined();
        expect(Number.isFinite(evalCreature.eyeAnchors!.left.x)).toBe(true);
      }
    });
  });

  it('2. End-to-end skinning, GPU<->CPU crease-bulge parity, Soft-IK C1 continuity, CoM stance balance & ARAP stiffness differentiation', () => {
    const w = 200;
    const h = 240;
    const plainHero = makeHumanoidWithCapePonytailAndProp(w, h, { withRightCane: false });
    const plainAnat = analyzeDrawingAnatomyFromPixels(plainHero, w, h);
    const plainMesh = buildConformingSkinnedMeshRGBA(plainHero, w, h, plainAnat)!;
    expect(plainMesh).not.toBeNull();
    expect(plainMesh.airWebbingTriangles).toBe(0);
    expect(plainMesh.creaseJointData).toBeDefined();
    expect(plainMesh.vertexStiffness).toBeDefined();

    const bounds = { x: 30, y: 18, w: 240, h: 288 };
    const highFlexPose = makeNeutralPose({
      leftArmAngle: 1.35,
      leftArmLag: 0.45,
      rightArmAngle: -0.9,
      rightArmLag: -0.35,
      leftFootLift: 0.9,
      leftLegStride: 0.2,
      torsoLeanRad: 0.12,
    });

    const cpuEval = evaluateConformingSkinnedMesh(plainMesh, plainAnat, highFlexPose, bounds, {
      handLeft: {
        x: bounds.x + plainMesh.bones[3].start.x * bounds.w - 16,
        y: bounds.y + plainMesh.bones[3].start.y * bounds.h - 22,
      },
    });

    // GPU<->CPU parity including evaluateCreaseVolumeBulge2D via computeCreaseUntangleDeltaIfFolded
    const gpuPositions = simulateGpuVertexPositions(plainMesh, cpuEval.gpuBones, bounds);
    let maxParityErr = 0;
    for (let vi = 0; vi < plainMesh.vertexCount; vi++) {
      const d = Math.hypot(
        gpuPositions[vi * 2] - cpuEval.positions[vi * 2],
        gpuPositions[vi * 2 + 1] - cpuEval.positions[vi * 2 + 1]
      );
      if (d > maxParityErr) maxParityErr = d;
    }
    expect(maxParityErr).toBeLessThan(1e-3);

    // Direct evaluateCreaseVolumeBulge2D verification under >110 deg bend
    const restScaled = new Float32Array(plainMesh.vertexCount * 2);
    for (let vi = 0; vi < plainMesh.vertexCount; vi++) {
      restScaled[vi * 2] = plainMesh.restUV[vi * 2] * bounds.w;
      restScaled[vi * 2 + 1] = plainMesh.restUV[vi * 2 + 1] * bounds.h;
    }
    const foldedBones = cpuEval.gpuBones.map((b) => ({ ...b }));
    foldedBones[SKIN_BONE_INDEX.arm_l_lower].rotRad =
      foldedBones[SKIN_BONE_INDEX.arm_l_upper].rotRad + 2.1;
    foldedBones[SKIN_BONE_INDEX.arm_l_lower].unwrappedRotRad =
      foldedBones[SKIN_BONE_INDEX.arm_l_lower].rotRad;
    const bulgeApplied = evaluateCreaseVolumeBulge2D(
      plainMesh.creaseJointData,
      foldedBones,
      restScaled,
      plainMesh.vertexCount,
      bounds.w,
      bounds.h,
      plainMesh.boneIndices,
      plainMesh.restUV
    );
    expect(bulgeApplied).toBeGreaterThan(0.05);
    expect(bulgeApplied).toBeLessThanOrEqual(0.018 * bounds.w + 1e-5);

    // Soft-IK C1 continuity
    const l1 = 78;
    const l2 = 66;
    const dSoft = 0.9 * (l1 + l2);
    const dMax = 0.996 * (l1 + l2);
    const eps = 1e-4;
    const slopeL = (computeSoftIKReach(dSoft, l1, l2) - computeSoftIKReach(dSoft - eps, l1, l2)) / eps;
    const slopeR = (computeSoftIKReach(dSoft + eps, l1, l2) - computeSoftIKReach(dSoft, l1, l2)) / eps;
    expect(Math.abs(slopeL - slopeR)).toBeLessThan(1e-3);
    expect(computeSoftIKReach((l1 + l2) * 2.5, l1, l2)).toBeLessThanOrEqual(dMax);

    // CoM stance balance & rigid prop counterweight
    const caneHero = makeHumanoidWithCapePonytailAndProp(w, h, { withRightCane: true });
    const caneAnat = analyzeDrawingAnatomyFromPixels(caneHero, w, h);
    const caneMesh = buildConformingSkinnedMeshRGBA(caneHero, w, h, caneAnat)!;
    expect(caneMesh.rightHasRigidProp).toBe(true);

    const evNeutral = evaluateConformingSkinnedMesh(plainMesh, plainAnat, makeNeutralPose(), bounds);
    const evLeftLift = evaluateConformingSkinnedMesh(
      plainMesh,
      plainAnat,
      makeNeutralPose({ leftFootLift: 0.55, rightFootLift: 0 }),
      bounds
    );
    const evRightLift = evaluateConformingSkinnedMesh(
      plainMesh,
      plainAnat,
      makeNeutralPose({ leftFootLift: 0, rightFootLift: 0.55 }),
      bounds
    );
    expect(evLeftLift.pelvisX).toBeGreaterThan(evNeutral.pelvisX + 1.0);
    expect(evRightLift.pelvisX).toBeLessThan(evNeutral.pelvisX - 1.0);

    const evCane = evaluateConformingSkinnedMesh(caneMesh, caneAnat, makeNeutralPose(), bounds);
    expect(evCane.liveBones[SKIN_BONE_INDEX.chest].deltaAngle).toBeLessThan(
      evNeutral.liveBones[SKIN_BONE_INDEX.chest].deltaAngle - 0.02
    );

    // ARAP stiffness differentiation: rigid skull/prop distortion <= uniform stiffness=1.0
    const pins = createMeshPinsFromAutoRigReport(analyzeAutoRigRGBA(caneHero, w, h, { anatomy: caneAnat }), caneAnat);
    const offsets: Record<string, { dx: number; dy: number }> = {};
    for (const p of pins) {
      if (p.role === 'hand-r') offsets[p.id] = { dx: 0.14, dy: -0.08 };
      else if (p.role === 'head') offsets[p.id] = { dx: 0.04, dy: 0 };
    }
    const layout = { drawX: 0, drawY: 0, drawW: w, drawH: h, sourceW: w, sourceH: h };
    const arapStiff = solveGeodesicArapMesh(caneMesh, pins, offsets, layout, { iterations: 3 });
    const uniformMesh: ConformingSkinnedMesh = {
      ...caneMesh,
      vertexStiffness: new Float32Array(caneMesh.vertexCount).fill(1.0),
    };
    const arapUniform = solveGeodesicArapMesh(uniformMesh, pins, offsets, layout, { iterations: 3 });

    const skullEdgeErr = (pos: Float32Array) => {
      let sum = 0;
      let n = 0;
      for (let t = 0; t < caneMesh.triangles.length; t += 3) {
        const a = caneMesh.triangles[t];
        const b = caneMesh.triangles[t + 1];
        if (caneMesh.vertexRegion[a] !== 0 || caneMesh.vertexRegion[b] !== 0) continue;
        if (caneMesh.restUV[a * 2 + 1] > caneAnat.headEndV - 0.05) continue;
        const rLen = Math.hypot(
          (caneMesh.restUV[b * 2] - caneMesh.restUV[a * 2]) * w,
          (caneMesh.restUV[b * 2 + 1] - caneMesh.restUV[a * 2 + 1]) * h
        );
        const dLen = Math.hypot(pos[b * 2] - pos[a * 2], pos[b * 2 + 1] - pos[a * 2 + 1]);
        sum += Math.abs(dLen - rLen);
        n++;
      }
      return n > 0 ? sum / n : 0;
    };
    expect(skullEdgeErr(arapStiff.positions)).toBeLessThanOrEqual(skullEdgeErr(arapUniform.positions) + 1e-4);
  });

  it('3. End-to-end capsule-collided Verlet, facial micro-life + creature facial acting, co-articulated lip-sync & unit normal maps', () => {
    // (a) Capsule-collided Verlet using auto-extracted bodyCapsulesNorm
    const w = 200;
    const h = 240;
    const hero = makeHumanoidWithCapePonytailAndProp(w, h, { withPonytail: true, withCape: true });
    const report = analyzeAutoRigRGBA(hero, w, h);
    const stageCapsules: VerletCapsule[] = report.bodyCapsulesNorm.map((c) => ({
      ax: c.aUV.x * 300,
      ay: c.aUV.y * 360,
      bx: c.bUV.x * 300,
      by: c.bUV.y * 360,
      radius: c.radiusNorm * 300,
    }));
    expect(stageCapsules.length).toBeGreaterThanOrEqual(3);

    expect(getVerletMaterialPreset('hair')).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair);
    expect(getVerletMaterialPreset('cape')).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.cape);

    const ribbonA = evaluateDeterministicVerletRibbon({
      anchorX: 138,
      anchorY: 110,
      windX: 2.6,
      timeSec: 1.25,
      floorY: 360,
      segmentLength: 12,
      nodeCount: 8,
      capsules: stageCapsules,
      material: 'cape',
    });
    const ribbonForward = evaluateDeterministicVerletRibbon({
      anchorX: 138,
      anchorY: 110,
      windX: 2.6,
      timeSec: 3.75,
      floorY: 360,
      segmentLength: 12,
      nodeCount: 8,
      capsules: stageCapsules,
      material: 'cape',
    });
    const ribbonRewind = evaluateDeterministicVerletRibbon({
      anchorX: 138,
      anchorY: 110,
      windX: 2.6,
      timeSec: 1.25,
      floorY: 360,
      segmentLength: 12,
      nodeCount: 8,
      capsules: stageCapsules,
      material: 'cape',
    });
    expect(ribbonForward.length).toBe(8);
    expect(ribbonRewind).toEqual(ribbonA);
    for (let i = 1; i < ribbonA.length; i++) {
      for (const cap of stageCapsules) {
        expect(pointToCapsuleDist(ribbonA[i].x, ribbonA[i].y, cap)).toBeGreaterThanOrEqual(cap.radius - 1e-4);
      }
    }

    // 2-hop bend stiffness preservation
    const stiff = new VerletClothChain({ nodeCount: 6, segmentLength: 14, gravity: 0.4, damping: 0.9, stiffness: 0.9 });
    stiff.reset(100, 100, 14, 0);
    for (let i = 0; i < 6; i++) {
      stiff.nodes[i].x = 100 + i * 2;
      stiff.nodes[i].y = i % 2 === 0 ? 100 : 102;
    }
    for (let s = 1; s <= 10; s++) {
      stiff.step({ anchorX: 100, anchorY: 100, windX: 0.1, timeSec: s / 60, floorY: 300 });
    }
    expect(Math.hypot(stiff.nodes[2].x - stiff.nodes[0].x, stiff.nodes[2].y - stiff.nodes[0].y)).toBeGreaterThan(18);

    // (b) Facial micro-life & creature facial acting
    const microA = evaluateFacialMicroLife(14.2, 7, 0.65);
    const microB = evaluateFacialMicroLife(14.2, 7, 0.65);
    expect(microA).toEqual(microB);
    expect(Math.abs(microA.eyeDartX)).toBeLessThanOrEqual(0.08 + 1e-6);
    expect(microA.jawDip).toBeGreaterThan(0.05);

    withMockDomCanvasEnv(({ makeCanvasFromRgba, getOps, countOpaquePixels }) => {
      const q = makeNonHumanoidSilhouette('quadruped');
      const qAnat = analyzeDrawingAnatomyFromPixels(q.rgba, q.w, q.h);
      const qPack = buildRiggedCharacterPack(makeCanvasFromRgba(q.rgba, q.w, q.h), qAnat);
      const outCanvas = makeCanvasFromRgba(new Uint8ClampedArray(260 * 260 * 4), 260, 260);
      const ctx = outCanvas.getContext('2d')!;
      const pose = evaluateCartoonRainWalkPose(0.3, qAnat, 24, 'natural', 0);
      pose.blink = 0.85;
      const actingState = createFacialActingState();
      const anchors = renderMultiLayerRiggedCharacter(
        ctx,
        qPack,
        pose,
        { x: 30, y: 30, w: 200, h: 200 },
        {
          forceCpuRaster: true,
          emotion: 'happy',
          eyeLeadX: 0.3,
          timeSec: 0.3,
          facialActingState: actingState,
        }
      );
      const ops = getOps(outCanvas);
      // FC-13: conforming creature meshes w/ facialProfile retire Canvas2D ellipse/arc sticker draws
      // and execute CPU scanline facial acting (`putImageData` + FacialFrameBlock telemetry).
      expect(ops).toContain('putImageData');
      expect(ops.filter((op) => op === 'ellipse' || op === 'arc')).toHaveLength(0);
      expect(countOpaquePixels(outCanvas)).toBeGreaterThan(0);
      expect(Number.isFinite(anchors.headTopScreen.x)).toBe(true);
      expect(actingState.quantizedFaceMorphHash).not.toBe(0);
      expect(actingState.emoW3).toBeGreaterThan(0.5);
    });

    // (c) Lip-sync co-articulation envelope & bilabial M/B/P closure preservation
    const fps = 24;
    const frames: VoiceLipSyncTrack['frames'] = [];
    for (let f = 0; f < 24; f++) {
      const t = Number((f / fps).toFixed(3));
      if (f >= 6 && f <= 10) frames.push({ t, energy: 0.9, viseme: 'AA' });
      else if (f >= 13 && f <= 17) frames.push({ t, energy: 0.8, viseme: 'OH' });
      else frames.push({ t, energy: 0, viseme: 'closed' });
    }
    const track: VoiceLipSyncTrack = {
      audioBlobKey: 'accept_lip',
      durationSec: 1.0,
      sampleRateHz: fps,
      frames,
      waveform: new Array(48).fill(0.5),
      source: 'mic',
      label: 'Acceptance',
    };
    const bilabial = sampleVoiceLipSync(track, 11.4 / fps);
    expect(bilabial.viseme).toBe('closed');
    expect(bilabial.mouthOpen).toBe(0);

    const onsetEarly = sampleVoiceLipSync(track, 6 / fps + 0.004);
    const onsetFull = sampleVoiceLipSync(track, 8 / fps);
    expect(onsetEarly.viseme).toBe('AA');
    expect(onsetFull.mouthOpenWeight).toBeGreaterThan(onsetEarly.mouthOpenWeight + 0.2);

    const sr = 16000;
    const pcm = new Float32Array(sr);
    for (let i = 0; i < sr; i++) {
      const t = i / sr;
      if ((t >= 0.15 && t <= 0.35) || (t >= 0.43 && t <= 0.7)) {
        pcm[i] = Math.sin(2 * Math.PI * 950 * t) * 0.7 + Math.sin(2 * Math.PI * 1900 * t) * 0.25;
      }
    }
    const analyzed = analyzePCMToLipSyncTrack(pcm, sr, {
      audioBlobKey: 'accept_pcm',
      label: 'PCM',
      source: 'mic',
    });
    expect(sampleVoiceLipSync(analyzed, 0.39).viseme).toBe('closed');

    // (d) normalMapEngine unit normals + alpha mask
    const nw = 96;
    const nh = 96;
    const normSrc = new Uint8ClampedArray(nw * nh * 4);
    paintRect(normSrc, nw, nh, 16, 28, 80, 68, 224, 188, 152);
    for (let y = 34; y <= 62; y++) {
      const o = (y * nw + 48) * 4;
      normSrc[o] = 22;
      normSrc[o + 1] = 20;
      normSrc[o + 2] = 18;
    }
    const { depthRgba, normalRgba } = computeDepthAndNormalRGBA(normSrc, nw, nh);
    let checkedOpaque = 0;
    for (let i = 0; i < nw * nh; i++) {
      const o = i * 4;
      if (normSrc[o + 3] > 28) {
        expect(normalRgba[o + 3]).toBe(255);
        expect(depthRgba[o + 3]).toBe(255);
        const nx = (normalRgba[o] / 255) * 2 - 1;
        const ny = (normalRgba[o + 1] / 255) * 2 - 1;
        const nz = (normalRgba[o + 2] / 255) * 2 - 1;
        const mag = Math.hypot(nx, ny, nz);
        expect(mag).toBeGreaterThan(0.95);
        expect(mag).toBeLessThan(1.05);
        expect(nz).toBeGreaterThan(0);
        checkedOpaque++;
      } else {
        expect(normalRgba[o + 3]).toBe(0);
      }
    }
    expect(checkedOpaque).toBeGreaterThan(1800);
  });

  it('4a. End-to-end auto-puppet Live Warp: createMeshPinsFromAutoRigReport -> generateMeshPresetFrames -> renderMeshWarpFrame non-empty output', async () => {
    await withMockDomCanvasEnv(async ({ makeCanvasFromRgba, makeBlobFromRgba, getOps, countOpaquePixels }) => {
      const classesToTest: UniversalCreatureClass[] = [
        'humanoid',
        'quadruped',
        'avian_winged',
        'serpentine_tentacle',
        'biped_tailed',
      ];
      const presets: MeshPresetId[] = ['breathe', 'walk', 'wave'];

      for (const cls of classesToTest) {
        const { rgba, w, h } =
          cls === 'humanoid'
            ? {
                rgba: makeHumanoidWithCapePonytailAndProp(180, 200, { withPonytail: true, withCape: true }),
                w: 180,
                h: 200,
              }
            : makeNonHumanoidSilhouette(cls);

        const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
        const report = analyzeAutoRigRGBA(rgba, w, h, { anatomy, creatureClass: cls });
        const pins = createMeshPinsFromAutoRigReport(report, anatomy);
        expect(pins.length).toBeGreaterThanOrEqual(4);

        const frames = generateMeshPresetFrames(pins, 16, presets[0], cls);
        expect(frames.length).toBe(16);

        const blobKey = await saveBlob(makeBlobFromRgba(rgba, w, h), `accept_blob_${cls}`);
        const rig: MeshWarpRig = {
          id: `rig_${cls}`,
          name: `Accept ${cls}`,
          sourceBlobKey: blobKey,
          sourceW: w,
          sourceH: h,
          pins,
          frames,
          totalFrames: 16,
          lineBoil: 0.25,
          creatureClass: cls,
          autoRigSummary: {
            score: report.quality.overallScore,
            secondaryChainCount: report.secondaryChains.length,
            rigidPropCount: report.props.length,
          },
        };

        const stageCanvas = makeCanvasFromRgba(new Uint8ClampedArray(640 * 360 * 4), 640, 360);
        const stageCtx = stageCanvas.getContext('2d')!;
        const outPins = new Map<string, { x: number; y: number }>();

        await renderMeshWarpFrame(stageCtx, rig, 4, 640, 360, {
          backdrop: 'transparent',
          showPins: true,
          outPinPositions: outPins,
        });

        const ops = getOps(stageCanvas);
        const opaquePx = countOpaquePixels(stageCanvas);
        expect(ops.length).toBeGreaterThan(10);
        expect(opaquePx).toBeGreaterThan(100);
        expect(outPins.size).toBe(pins.length);
        for (const p of pins) {
          const solved = outPins.get(p.id)!;
          expect(Number.isFinite(solved.x)).toBe(true);
          expect(Number.isFinite(solved.y)).toBe(true);
        }
      }
    });
  }, 15000);

  it('4b. End-to-end Cutout autoSplitCanvasToPuppetParts on non-humanoid creatures produces cycle-free multi-part rigs', async () => {
    await withMockDomCanvasEnv(async ({ makeCanvasFromRgba }) => {
      for (const cls of ['quadruped', 'avian_winged', 'serpentine_tentacle', 'biped_tailed'] as const) {
        const { rgba, w, h } = makeNonHumanoidSilhouette(cls);
        const srcCanvas = makeCanvasFromRgba(rgba, w, h);
        let seq = 0;
        const saveLeasedBlob = async () => `accept_part_${cls}_${++seq}`;
        const lease: TransientBlobLeaseContext = {
          scope: 'guest',
          saveLeasedBlob,
          leaseBlob: saveLeasedBlob,
          pinExistingKey: () => {},
          commit: () => {},
        };
        const parts = await autoSplitCanvasToPuppetParts(srcCanvas, 'tr', { lease });
        expect(parts.length).toBeGreaterThanOrEqual(3);
        if (cls === 'quadruped' || cls === 'biped_tailed') {
          expect(parts.some((pt) => pt.name === 'Kuyruk')).toBe(true);
        }
        const roots = parts.filter((pt) => pt.parentId === null);
        expect(roots.length).toBe(1);
        for (const pt of parts) {
          if (pt.parentId !== null) {
            expect(wouldCreateBoneCycle(parts, pt.id, pt.parentId)).toBe(false);
          }
        }
      }
    });
  }, 15000);

  it('4c. projectSchemaValidator round-trips MeshWarpRig creatureClass & autoRigSummary and film25dEngine renders capsule-collided secondary chains', async () => {
    await withMockDomCanvasEnv(async ({ makeCanvasFromRgba }) => {
      const sampleClasses: UniversalCreatureClass[] = ['humanoid', 'quadruped', 'avian_winged'];
      const builtRigs: MeshWarpRig[] = sampleClasses.map((cls) => ({
        id: `rig_${cls}`,
        name: `Accept ${cls}`,
        sourceBlobKey: `accept_blob_${cls}`,
        sourceW: 180,
        sourceH: 180,
        pins: [{ id: 'p_root', label: 'Kök', role: 'root', x: 0.5, y: 0.55 }],
        frames: [{ p_root: { dx: 0.01, dy: -0.02 } }],
        totalFrames: 16,
        lineBoil: 0.25,
        creatureClass: cls,
        autoRigSummary: { score: 88, secondaryChainCount: 1, rigidPropCount: 0 },
      }));

      const roundTripRaw = {
        id: 'accept_proj',
        name: 'Max Power Acceptance',
        aspect: '16:9',
        width: 1280,
        height: 720,
        fps: 12,
        paperColor: '#F7F3E9',
        paperGrain: 0.3,
        frames: [],
        rigs: [],
        meshRigs: [
          ...builtRigs,
          {
            ...builtRigs[1],
            id: 'rig_invalid_sentinel',
            creatureClass: 'invalid_creature',
            autoRigSummary: { score: 250, secondaryChainCount: -3, rigidPropCount: 40 },
          },
        ],
        references: [],
        palette: ['#1C1917'],
        audio: null,
        createdAt: '2026-12-10T00:00:00Z',
        updatedAt: '2026-12-10T00:00:00Z',
      };

      const sanitized = sanitizeAndNormalizeProject(roundTripRaw, 'tr');
      expect(sanitized).not.toBeNull();
      expect(sanitized!.meshRigs).toHaveLength(builtRigs.length + 1);
      for (let i = 0; i < builtRigs.length; i++) {
        expect(sanitized!.meshRigs![i].creatureClass).toBe(builtRigs[i].creatureClass);
        expect(sanitized!.meshRigs![i].autoRigSummary).toEqual(builtRigs[i].autoRigSummary);
      }
      const badSan = sanitized!.meshRigs![builtRigs.length];
      expect(badSan.creatureClass).toBeUndefined();
      expect(badSan.autoRigSummary).toEqual({
        score: 100,
        secondaryChainCount: 0,
        rigidPropCount: 16,
      });

      const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const shot = graph.shots[0];
      const pose25d = evaluateCharacterPose25D(shot, 0.45, graph.world.horizonY);
      const hw = 180;
      const hh = 220;
      const hero = makeHumanoidWithCapePonytailAndProp(hw, hh, { withPonytail: true, withCape: true });
      const heroAnat = analyzeDrawingAnatomyFromPixels(hero, hw, hh);
      const heroPack = buildRiggedCharacterPack(makeCanvasFromRgba(hero, hw, hh), heroAnat, {
        creatureClass: 'humanoid',
      });
      expect(heroPack.autoRigReport).toBeDefined();
      expect(heroPack.autoRigReport!.secondaryChains.length).toBeGreaterThanOrEqual(1);

      const filmChains = evaluateAndRenderFilmSecondaryChains(
        null,
        heroPack,
        40,
        40,
        200,
        300,
        140,
        330,
        { x: 140, y: 148 },
        pose25d,
        shot,
        graph.world,
        1280,
        720,
        0.65,
        graph.actor.styleDna,
        true
      );
      expect(filmChains.length).toBeGreaterThanOrEqual(1);
      for (const ch of filmChains) {
        expect(ch.points.length).toBeGreaterThanOrEqual(4);
        for (let i = 1; i < ch.points.length; i++) {
          for (const cap of ch.capsules) {
            expect(pointToCapsuleDist(ch.points[i].x, ch.points[i].y, cap)).toBeGreaterThanOrEqual(cap.radius - 1e-3);
          }
        }
      }
    });
  });
});

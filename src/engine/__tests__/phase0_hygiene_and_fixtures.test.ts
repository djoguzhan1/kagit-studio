import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  ALL_ARCHETYPE_CODES,
  STARTER_PACK_ARCHETYPE_SPECS,
  build180x220StressVariant,
  buildAll10ArchetypeFixtures,
  loadSampleHeroRgba,
  sha256Hex,
} from './helpers/archetypeFixtures';
import {
  isAppleGpuRendererString,
  isMobileOrTouchTabletNav,
  probeWebGL2Capabilities,
  resetAdaptiveTierForTests,
  resolveDeviceRuntimeProfile,
  resolveDeviceTierResourceCaps,
} from '../deviceTierEngine';
import {
  IDENTITY_TRANSFORM,
  autoSplitCanvasToPuppetParts,
  generateMotionPresetKeyframes,
  resolveRigAnatomicalParts,
  sortPuppetPartsForDraw,
  type Mat2D,
} from '../puppetEngine';
import { analyzeDrawingAnatomyFromPixels, type ArticulatedCartoonPose } from '../cartoonMotionEngine';
import { buildConformingSkinnedMeshRGBA, type ConformingSkinnedMesh } from '../conformingMeshEngine';
import { evaluateConformingSkinnedMesh } from '../dualQuatSkinning';
import { prepareRigPackBaseRGBA } from '../skeletonSkinEngine';
import type { TransientBlobLeaseContext } from '../db';
import type { PuppetPart, PuppetRig } from '../../types/studio';

function parseCssColorRgba(color: string): [number, number, number, number] {
  const trimmed = color.trim();
  if (trimmed.startsWith('#')) {
    const hex = trimmed.slice(1);
    if (hex.length === 3) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      return [r, g, b, 255];
    }
    if (hex.length === 6 || hex.length === 8) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) : 255;
      return [r, g, b, a];
    }
  }
  const m = trimmed.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (m) {
    const a = m[4] !== undefined ? Math.round(Math.max(0, Math.min(1, Number(m[4]))) * 255) : 255;
    return [Number(m[1]), Number(m[2]), Number(m[3]), a];
  }
  return [0, 0, 0, 255];
}

function createSoftwareCanvasEnv() {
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

  interface ClipCircle {
    cx: number;
    cy: number;
    r: number;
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
      const stateStack: Array<{
        fillStyle: string;
        globalAlpha: number;
        globalCompositeOperation: string;
        clipCircle: ClipCircle | null;
      }> = [];
      let pendingArc: ClipCircle | null = null;
      let activeClip: ClipCircle | null = null;

      const ctx = {
        canvas: self,
        fillStyle: '#000000',
        strokeStyle: '#000000',
        lineWidth: 1,
        lineCap: 'round',
        lineJoin: 'round',
        globalAlpha: 1,
        globalCompositeOperation: 'source-over',
        save() {
          stateStack.push({
            fillStyle: ctx.fillStyle,
            globalAlpha: ctx.globalAlpha,
            globalCompositeOperation: ctx.globalCompositeOperation,
            clipCircle: activeClip ? { ...activeClip } : null,
          });
        },
        restore() {
          const prev = stateStack.pop();
          if (prev) {
            ctx.fillStyle = prev.fillStyle;
            ctx.globalAlpha = prev.globalAlpha;
            ctx.globalCompositeOperation = prev.globalCompositeOperation;
            activeClip = prev.clipCircle;
          }
        },
        beginPath() {
          pendingArc = null;
        },
        closePath() {},
        moveTo() {},
        lineTo() {},
        arc(cx: number, cy: number, r: number) {
          pendingArc = { cx, cy, r };
        },
        clip() {
          if (pendingArc) {
            activeClip = { ...pendingArc };
          }
        },
        fill() {},
        stroke() {},
        fillRect(rx = 0, ry = 0, rw = self.width, rh = self.height) {
          self.ensureBuf();
          const [r, g, b, baseA] = parseCssColorRgba(ctx.fillStyle);
          const a = Math.round(baseA * Math.max(0, Math.min(1, ctx.globalAlpha)));
          if (a <= 0) return;
          const x0 = Math.max(0, Math.floor(rx));
          const x1 = Math.min(self.width - 1, Math.ceil(rx + rw) - 1);
          const y0 = Math.max(0, Math.floor(ry));
          const y1 = Math.min(self.height - 1, Math.ceil(ry + rh) - 1);
          for (let y = y0; y <= y1; y++) {
            for (let x = x0; x <= x1; x++) {
              if (activeClip) {
                const dx = x - activeClip.cx;
                const dy = y - activeClip.cy;
                if (dx * dx + dy * dy > activeClip.r * activeClip.r) continue;
              }
              const o = (y * self.width + x) * 4;
              const sa = a / 255;
              const da = self._buf[o + 3] / 255;
              const oa = sa + da * (1 - sa);
              if (oa > 1e-6) {
                self._buf[o] = Math.round((r * sa + self._buf[o] * da * (1 - sa)) / oa);
                self._buf[o + 1] = Math.round((g * sa + self._buf[o + 1] * da * (1 - sa)) / oa);
                self._buf[o + 2] = Math.round((b * sa + self._buf[o + 2] * da * (1 - sa)) / oa);
                self._buf[o + 3] = Math.round(oa * 255);
              }
            }
          }
        },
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
          if (!src || !src._buf) return;
          const srcW = src.width;
          const srcH = src.height;
          const op = ctx.globalCompositeOperation;
          const useSx = sw === undefined ? 0 : sx;
          const useSy = sw === undefined ? 0 : sy;
          const useSw = sw === undefined ? srcW : sw;
          const useSh = sw === undefined ? srcH : (sh ?? srcH);
          const useDx = sw === undefined ? sx : dx;
          const useDy = sw === undefined ? sy : dy;
          const cw = Math.max(1, Math.round(dw ?? useSw));
          const ch = Math.max(1, Math.round(dh ?? useSh));

          for (let y = 0; y < ch; y++) {
            const ty = Math.round(useDy + y);
            const rsy = Math.min(
              srcH - 1,
              Math.max(0, Math.floor(useSy + (y / ch) * useSh))
            );
            if (ty < 0 || ty >= self.height) continue;
            for (let x = 0; x < cw; x++) {
              const tx = Math.round(useDx + x);
              const rsx = Math.min(
                srcW - 1,
                Math.max(0, Math.floor(useSx + (x / cw) * useSw))
              );
              if (tx < 0 || tx >= self.width) continue;
              if (activeClip) {
                const cdx = tx - activeClip.cx;
                const cdy = ty - activeClip.cy;
                if (cdx * cdx + cdy * cdy > activeClip.r * activeClip.r) continue;
              }
              const so = (rsy * srcW + rsx) * 4;
              const doff = (ty * self.width + tx) * 4;
              const srcA = src._buf[so + 3];
              if (op === 'destination-in') {
                self._buf[doff + 3] = Math.round((self._buf[doff + 3] * srcA) / 255);
                if (self._buf[doff + 3] === 0) {
                  self._buf[doff] = 0;
                  self._buf[doff + 1] = 0;
                  self._buf[doff + 2] = 0;
                }
              } else if (srcA > 0) {
                const sa = srcA / 255;
                const da = self._buf[doff + 3] / 255;
                const oa = sa + da * (1 - sa);
                if (oa > 1e-6) {
                  self._buf[doff] = Math.round(
                    (src._buf[so] * sa + self._buf[doff] * da * (1 - sa)) / oa
                  );
                  self._buf[doff + 1] = Math.round(
                    (src._buf[so + 1] * sa + self._buf[doff + 1] * da * (1 - sa)) / oa
                  );
                  self._buf[doff + 2] = Math.round(
                    (src._buf[so + 2] * sa + self._buf[doff + 2] * da * (1 - sa)) / oa
                  );
                  self._buf[doff + 3] = Math.round(oa * 255);
                }
              }
            }
          }
        },
        toDataURL() {
          return 'data:image/png;base64,AA==';
        },
      };
      return ctx;
    }
    toBlob(cb: (b: Blob | null) => void) {
      this.ensureBuf();
      const payload = new Uint8Array(8 + this._buf.length);
      const dv = new DataView(payload.buffer);
      dv.setUint32(0, this.width, true);
      dv.setUint32(4, this.height, true);
      payload.set(this._buf, 8);
      cb(new Blob([payload], { type: 'image/png' }));
    }
  }

  return { MockImageData, MockCanvas };
}

function makeBasePose(overrides: Partial<ArticulatedCartoonPose> = {}): ArticulatedCartoonPose {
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

describe('Phase 0 Hygiene & Fixtures (A008 — A1-A10 Fixtures, DeviceTier, PuppetEngine & DualQuatSkinning)', () => {
  const origDocument = (globalThis as Record<string, unknown>).document;
  const origImageData = (globalThis as Record<string, unknown>).ImageData;
  const origWebGL2 = (globalThis as Record<string, unknown>).WebGL2RenderingContext;
  const origNavigator = (globalThis as Record<string, unknown>).navigator;

  beforeEach(() => {
    resetAdaptiveTierForTests();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    resetAdaptiveTierForTests();
    Object.defineProperty(globalThis, 'document', {
      value: origDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'ImageData', {
      value: origImageData,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'WebGL2RenderingContext', {
      value: origWebGL2,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'navigator', {
      value: origNavigator,
      configurable: true,
      writable: true,
    });
  });

  it('1. decodes real sample-hero.png (A1 Baron) & all 10 deterministic archetype fixtures (A1–A10) with Starter Pack parity', () => {
    const baronA = loadSampleHeroRgba();
    const baronB = loadSampleHeroRgba();
    expect(baronA.width).toBeGreaterThan(400);
    expect(baronA.height).toBeGreaterThan(400);
    expect(baronA.rgba.length).toBe(baronA.width * baronA.height * 4);

    let opaquePx = 0;
    let transparentPx = 0;
    let nanCount = 0;
    for (let i = 0; i < baronA.rgba.length; i += 4) {
      const a = baronA.rgba[i + 3];
      if (Number.isNaN(baronA.rgba[i]) || Number.isNaN(a)) {
        nanCount++;
      }
      if (a >= 200) opaquePx++;
      else if (a === 0) transparentPx++;
    }
    expect(nanCount).toBe(0);
    expect(opaquePx).toBeGreaterThan(5000);
    expect(transparentPx).toBeGreaterThan(5000);

    // Mutating returned clone must not poison memoized PNG cache
    baronA.rgba[0] = (baronA.rgba[0] + 77) & 0xff;
    const baronFresh = loadSampleHeroRgba();
    expect(baronFresh.rgba[0]).toBe(baronB.rgba[0]);

    // 10/10 canonical archetype fixtures determinism & Starter Pack slug parity
    const run1 = buildAll10ArchetypeFixtures();
    const run2 = buildAll10ArchetypeFixtures();
    expect(run1).toHaveLength(10);
    expect(run1.map((f) => f.archetypeCode)).toEqual([...ALL_ARCHETYPE_CODES]);

    const slugs = new Set<string>();
    for (let i = 0; i < run1.length; i++) {
      const f1 = run1[i];
      const f2 = run2[i];
      const spec = STARTER_PACK_ARCHETYPE_SPECS[i];
      expect(f1.archetypeCode).toBe(spec.archetypeCode);
      expect(f1.starterPackSlug).toBe(spec.starterPackSlug);
      expect(f1.expectedCreatureClass).toBe(spec.expectedCreatureClass);
      expect(f1.rgba.length).toBe(f1.width * f1.height * 4);
      const hash1 = sha256Hex(new Uint8Array(f1.rgba.buffer, f1.rgba.byteOffset, f1.rgba.byteLength));
      const hash2 = sha256Hex(new Uint8Array(f2.rgba.buffer, f2.rgba.byteOffset, f2.rgba.byteLength));
      expect(hash1).toBe(hash2);
      slugs.add(f1.starterPackSlug);
    }
    expect(slugs.size).toBe(10);

    const stress = build180x220StressVariant('A6_stick_open_head');
    expect(stress.width).toBe(180);
    expect(stress.height).toBe(220);
    expect(stress.rgba.length).toBe(180 * 220 * 4);
    let stressOpaque = 0;
    for (let i = 3; i < stress.rgba.length; i += 4) {
      if (stress.rgba[i] > 128) stressOpaque++;
    }
    expect(stressOpaque).toBeGreaterThan(40);
  });

  it('2. enforces iPadOS Touch-Mac detection, Apple GPU Tier <= 1 pinning, WebGL2 capability probe & FR-13 VFX/World caps (A006)', () => {
    const iPadMacUa =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15';
    expect(isMobileOrTouchTabletNav({ userAgent: iPadMacUa, maxTouchPoints: 5 })).toBe(true);
    expect(isMobileOrTouchTabletNav({ userAgent: iPadMacUa, maxTouchPoints: 0 })).toBe(false);
    expect(
      isMobileOrTouchTabletNav({
        userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)',
        maxTouchPoints: 5,
      })
    ).toBe(true);
    expect(isAppleGpuRendererString('Apple GPU')).toBe(true);
    expect(isAppleGpuRendererString('Apple M2 Max')).toBe(true);
    expect(isAppleGpuRendererString('NVIDIA GeForce RTX 4070')).toBe(false);

    // Apple mobile / iPadOS without deviceMemory -> pinned to Tier 0 even with pref='high'
    const appleNoMem = resolveDeviceRuntimeProfile({
      reducedMotion: false,
      softwareRenderer: false,
      mobileUa: true,
      isAppleGpu: true,
      memoryGb: undefined,
      cores: 6,
      pref: 'high',
    });
    expect(appleNoMem.tier).toBe(0);
    expect(appleNoMem.reason).toBe('low-hardware');
    expect(appleNoMem.isAppleGpu).toBe(true);

    // iPadOS Touch-Mac with 8 GB RAM + Apple GPU -> capped at Tier <= 1 (never Tier 2), even with pref='high'
    const ipadHighRam = resolveDeviceRuntimeProfile({
      reducedMotion: false,
      softwareRenderer: false,
      userAgent: iPadMacUa,
      maxTouchPoints: 5,
      isAppleGpu: true,
      memoryGb: 8,
      cores: 8,
      pref: 'high',
    });
    expect(ipadHighRam.tier).toBeLessThanOrEqual(1);
    expect(ipadHighRam.tier).not.toBe(2);

    // Mock WebGL2RenderingContext & document to verify probeWebGL2Capabilities() extensions & Apple GPU detection
    const UNMASKED_RENDERER = 0x9246;
    const mockGl = {
      RENDERER: 0x1f01,
      MAX_SAMPLES: 0x8d57,
      MAX_TEXTURE_SIZE: 0x0d33,
      MAX_RENDERBUFFER_SIZE: 0x84e8,
      MAX_UNIFORM_BLOCK_SIZE: 0x8a30,
      MAX_VERTEX_UNIFORM_VECTORS: 0x8dfb,
      isContextLost: () => false,
      getExtension: (name: string) => {
        if (name === 'WEBGL_debug_renderer_info') {
          return { UNMASKED_RENDERER_WEBGL: UNMASKED_RENDERER };
        }
        if (name === 'EXT_color_buffer_float') return {};
        if (name === 'EXT_color_buffer_half_float') return {};
        if (name === 'OES_texture_float_linear') return {};
        if (name === 'WEBGL_lose_context') return { loseContext: () => {} };
        return null;
      },
      getParameter: (pname: number) => {
        if (pname === UNMASKED_RENDERER || pname === 0x1f01) return 'Apple GPU';
        if (pname === 0x8d57) return 4;
        if (pname === 0x0d33) return 4096;
        if (pname === 0x84e8) return 4096;
        if (pname === 0x8a30) return 65536;
        if (pname === 0x8dfb) return 1024;
        return 0;
      },
    };
    class FakeWebGL2RenderingContext {}
    Object.defineProperty(globalThis, 'WebGL2RenderingContext', {
      value: FakeWebGL2RenderingContext,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'document', {
      value: {
        visibilityState: 'visible',
        addEventListener() {},
        createElement: (tag: string) => {
          expect(tag).toBe('canvas');
          return {
            width: 1,
            height: 1,
            getContext: (kind: string) => (kind === 'webgl2' ? mockGl : null),
          };
        },
      },
      configurable: true,
      writable: true,
    });

    const snap = probeWebGL2Capabilities();
    expect(snap.supported).toBe(true);
    expect(snap.isAppleGpu).toBe(true);
    expect(snap.hasFloatFbo).toBe(true);
    expect(snap.hasHalfFloatFbo).toBe(true);
    expect(snap.hasFloatLinear).toBe(true);
    expect(snap.maxRenderbufferSize).toBe(4096);
    expect(snap.maxUniformBlockSize).toBe(65536);
    expect(snap.maxVertexUniformVectors).toBe(1024);
    expect(snap.maxSamples).toBe(4);

    // FR-13 Tier 0/1/2 resource caps
    const caps0 = resolveDeviceTierResourceCaps(0, snap);
    const caps1 = resolveDeviceTierResourceCaps(1, snap);
    const caps2 = resolveDeviceTierResourceCaps(2, snap);
    expect(caps0.vfxLocalPracticalLimit).toBe(0);
    expect(caps0.worldVramBytes).toBe(16 * 1024 * 1024);
    expect(caps1.worldVramBytes).toBe(36 * 1024 * 1024);
    expect(caps2.worldVramBytes).toBe(96 * 1024 * 1024);
    expect(caps0.vfxMaxActiveParticles).toBe(180);
    expect(caps1.vfxMaxActiveParticles).toBe(300);
    expect(caps2.vfxMaxActiveParticles).toBe(700);
    expect(caps2.fboColorFormat).toBe('rgba16f');
    expect(caps0.fboColorFormat).toBe('rgba8');
  });

  it('3. eliminates puppetEngine torso socket bleed (0 px resting outline contamination on L1508 removal) (A001)', async () => {
    const { MockCanvas, MockImageData } = createSoftwareCanvasEnv();
    Object.defineProperty(globalThis, 'ImageData', {
      value: MockImageData,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'document', {
      value: {
        createElement: (tag: string) => (tag === 'canvas' ? new MockCanvas() : {}),
      },
      configurable: true,
      writable: true,
    });

    // Build a deterministic 160x180 humanoid: cream/white torso + dark-outlined arms at shoulder sockets
    const sw = 160;
    const sh = 180;
    const rgba = new Uint8ClampedArray(sw * sh * 4);
    const paintBox = (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      r: number,
      g: number,
      b: number
    ) => {
      for (let y = Math.max(0, y0); y <= Math.min(sh - 1, y1); y++) {
        for (let x = Math.max(0, x0); x <= Math.min(sw - 1, x1); x++) {
          const o = (y * sw + x) * 4;
          rgba[o] = r;
          rgba[o + 1] = g;
          rgba[o + 2] = b;
          rgba[o + 3] = 255;
        }
      }
    };
    const paintOutlineBox = (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      fill: [number, number, number],
      borderPx = 2
    ) => {
      paintBox(x0, y0, x1, y1, 18, 16, 16);
      paintBox(x0 + borderPx, y0 + borderPx, x1 - borderPx, y1 - borderPx, fill[0], fill[1], fill[2]);
    };

    // Head (centered, bright cream)
    paintOutlineBox(62, 14, 98, 52, [246, 232, 214], 2);
    // Torso (cream/light body, x=54..106)
    paintBox(54, 52, 106, 114, 244, 236, 224);
    // Thin horizontal arms (y=58..76) with 2px dark ink borders on top, bottom & outer fist
    // (x=24..53 and x=107..136). With L1508 removed, torso's shoulder socket disc (rJoint*0.92)
    // extends cleanly into x<=46 / x>=114 with cream fill only (0 dark arm-outline pixels!).
    paintBox(24, 58, 53, 76, 225, 110, 90);
    paintBox(24, 58, 50, 59, 18, 16, 16);
    paintBox(24, 74, 50, 75, 18, 16, 16);
    paintBox(24, 58, 25, 76, 18, 16, 16);

    paintBox(107, 58, 136, 76, 225, 110, 90);
    paintBox(110, 58, 136, 59, 18, 16, 16);
    paintBox(110, 74, 136, 75, 18, 16, 16);
    paintBox(135, 58, 136, 76, 18, 16, 16);
    // Legs
    paintOutlineBox(58, 114, 76, 170, [75, 95, 155], 2);
    paintOutlineBox(84, 114, 102, 170, [75, 95, 155], 2);

    const srcCanvas = document.createElement('canvas') as unknown as HTMLCanvasElement;
    srcCanvas.width = sw;
    srcCanvas.height = sh;
    const sctx = srcCanvas.getContext('2d')!;
    const im = sctx.createImageData(sw, sh);
    im.data.set(rgba);
    sctx.putImageData(im, 0, 0);

    const capturedBlobs = new Map<string, { w: number; h: number; rgba: Uint8ClampedArray }>();
    let blobSeq = 0;
    const saveLeasedBlob = async (blob: Blob) => {
      const key = `part_${++blobSeq}`;
      const buf = new Uint8Array(await blob.arrayBuffer());
      const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
      const w = dv.getUint32(0, true);
      const h = dv.getUint32(4, true);
      capturedBlobs.set(key, { w, h, rgba: new Uint8ClampedArray(buf.slice(8)) });
      return key;
    };
    const fakeLease: TransientBlobLeaseContext = {
      scope: 'guest',
      saveLeasedBlob,
      leaseBlob: saveLeasedBlob,
      pinExistingKey: () => {},
      commit: () => {},
    };

    const parts = await autoSplitCanvasToPuppetParts(srcCanvas, 'tr', { lease: fakeLease });
    const torsoPart = parts.find((p) => p.parentId === null);
    expect(torsoPart).toBeDefined();
    const armLPart = parts.find((p) => /sol\s*kol/i.test(p.name));
    const armRPart = parts.find((p) => /sağ\s*kol/i.test(p.name));
    expect(armLPart).toBeDefined();
    expect(armRPart).toBeDefined();

    const torsoPixels = capturedBlobs.get(torsoPart!.blobKey)!;
    expect(torsoPixels).toBeDefined();

    // Inspect the arm-side shoulder socket disc across full arm height (y=58..75, covering dark ink
    // borders y=58..59 / y=74..75 and salmon fill y=60..73) inside the clipped rJoint*0.92 disc
    let darkSocketBleedCount = 0;
    let salmonSocketBleedCount = 0;
    let torsoCreamMatchCount = 0;
    let borderBandInspected = 0;
    let inspectedSocketPixels = 0;
    for (const [arm, isLeftArm] of [
      [armLPart!, true],
      [armRPart!, false],
    ] as const) {
      const pivGlobalX = arm.x + arm.pivotX;
      const pivGlobalY = arm.y + arm.pivotY;
      const localCx = pivGlobalX - torsoPart!.x;
      const checkRad = 9;
      for (let y = Math.max(0, 58 - torsoPart!.y); y <= Math.min(torsoPixels.h - 1, 75 - torsoPart!.y); y++) {
        const gy = torsoPart!.y + y;
        for (let x = Math.max(0, Math.floor(localCx - checkRad)); x <= Math.min(torsoPixels.w - 1, Math.ceil(localCx + checkRad)); x++) {
          const gx = torsoPart!.x + x;
          // Inspect strictly inside the arm-side half of the shoulder socket disc (<= pivX - 4 / >= pivX + 4)
          if (isLeftArm ? gx > pivGlobalX - 4 : gx < pivGlobalX + 4) continue;
          if ((gx - pivGlobalX) * (gx - pivGlobalX) + (gy - pivGlobalY) * (gy - pivGlobalY) > 9.0 * 9.0) continue;
          const o = (y * torsoPixels.w + x) * 4;
          const a = torsoPixels.rgba[o + 3];
          if (a < 64) continue;
          inspectedSocketPixels++;
          if (gy <= 59 || gy >= 74) borderBandInspected++;
          const r = torsoPixels.rgba[o];
          const g = torsoPixels.rgba[o + 1];
          const b = torsoPixels.rgba[o + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          if (lum < 60) {
            darkSocketBleedCount++;
          }
          if (r - b > 80) {
            salmonSocketBleedCount++;
          }
          if (r >= 220 && g >= 180 && b >= 165 && r - b <= 65) {
            torsoCreamMatchCount++;
          }
        }
      }
    }

    expect(inspectedSocketPixels).toBeGreaterThan(20);
    expect(borderBandInspected).toBeGreaterThan(0);
    expect(darkSocketBleedCount).toBe(0);
    expect(salmonSocketBleedCount).toBe(0);
    expect(torsoCreamMatchCount).toBe(inspectedSocketPixels);
  });

  it('4. resolves armR independently from armL (no |kol regex collision) & matches creature part names (A001)', () => {
    const makePart = (id: string, name: string, parentId: string | null, zIndex: number): PuppetPart => ({
      id,
      name,
      parentId,
      blobKey: `blob_${id}`,
      x: 0,
      y: 0,
      w: 40,
      h: 40,
      pivotX: 20,
      pivotY: 20,
      zIndex,
      mouthSlot: null,
    });

    // Critical ordering: "Sol Kol" precedes "Sağ Kol" — old `/...|kol/i` regex falsely returned "Sol Kol" as armR
    const humanoidRig: PuppetRig = {
      id: 'rig_human',
      name: 'Humanoid',
      sourceBlobKey: 'src_1',
      sourceW: 200,
      sourceH: 300,
      totalFrames: 24,
      parts: [
        makePart('p_torso', 'Gövde', null, 3),
        makePart('p_leg_l', 'Sol Bacak', 'p_torso', 1),
        makePart('p_leg_r', 'Sağ Bacak', 'p_torso', 2),
        makePart('p_arm_l', 'Sol Kol', 'p_torso', 4),
        makePart('p_head', 'Baş', 'p_torso', 5),
        makePart('p_arm_r', 'Sağ Kol', 'p_torso', 6),
      ],
      keyframes: [{ id: 'kf0', frame: 0, easing: 'linear', transforms: {} }],
    };

    const matched = resolveRigAnatomicalParts(humanoidRig);
    expect(matched.root?.id).toBe('p_torso');
    expect(matched.head?.id).toBe('p_head');
    expect(matched.armR?.id).toBe('p_arm_r');
    expect(matched.armL?.id).toBe('p_arm_l');
    expect(matched.armR?.id).not.toBe(matched.armL?.id);
    expect(matched.legL?.id).toBe('p_leg_l');
    expect(matched.legR?.id).toBe('p_leg_r');

    const waveKeyframes = generateMotionPresetKeyframes(humanoidRig, 'wave');
    const armRRotations = waveKeyframes.map((kf) => kf.transforms['p_arm_r']?.rotation ?? 0);
    const armLRotations = waveKeyframes.map((kf) => kf.transforms['p_arm_l']?.rotation ?? 0);
    const armRAmplitude = Math.max(...armRRotations) - Math.min(...armRRotations);
    const armLMaxAbs = Math.max(...armLRotations.map((r) => Math.abs(r)));
    expect(armRAmplitude).toBeGreaterThanOrEqual(45);
    expect(armLMaxAbs).toBeLessThan(20);

    // Creature rig part name resolution (quadruped/avian/tailed)
    const creatureRig: PuppetRig = {
      ...humanoidRig,
      id: 'rig_quad',
      parts: [
        makePart('q_body', 'Gövde', null, 3),
        makePart('q_bl', 'Arka Sol', 'q_body', 1),
        makePart('q_br', 'Arka Sağ', 'q_body', 2),
        makePart('q_fl', 'Ön Sol', 'q_body', 4),
        makePart('q_fr', 'Ön Sağ', 'q_body', 5),
        makePart('q_tail', 'Kuyruk', 'q_body', 0),
      ],
    };
    const qMatched = resolveRigAnatomicalParts(creatureRig);
    expect(qMatched.root?.id).toBe('q_body');
    expect(qMatched.armL?.id).toBe('q_fl');
    expect(qMatched.armR?.id).toBe('q_fr');
    expect(qMatched.legL?.id).toBe('q_bl');
    expect(qMatched.legR?.id).toBe('q_br');
    expect(qMatched.tail?.id).toBe('q_tail');

    const bounceKfs = generateMotionPresetKeyframes(creatureRig, 'bounce');
    const tailAmp =
      Math.max(...bounceKfs.map((kf) => kf.transforms['q_tail']?.rotation ?? 0)) -
      Math.min(...bounceKfs.map((kf) => kf.transforms['q_tail']?.rotation ?? 0));
    expect(tailAmp).toBeGreaterThanOrEqual(10);
  });

  it('5. reverses bilateral limb draw order under scaleX < 0 mirror flip (A05-29) (A001)', () => {
    const mk = (id: string, name: string, parentId: string | null, zIndex: number): PuppetPart => ({
      id,
      name,
      parentId,
      blobKey: `b_${id}`,
      x: 0,
      y: 0,
      w: 32,
      h: 32,
      pivotX: 16,
      pivotY: 16,
      zIndex,
      mouthSlot: null,
    });

    const parts: PuppetPart[] = [
      mk('torso', 'Gövde', null, 3),
      mk('leg_l', 'Sol Bacak', 'torso', 1),
      mk('leg_r', 'Sağ Bacak', 'torso', 2),
      mk('arm_l', 'Sol Kol', 'torso', 4),
      mk('head', 'Baş', 'torso', 5),
      mk('arm_r', 'Sağ Kol', 'torso', 6),
    ];

    const identityMat: Mat2D = [1, 0, 0, 1, 0, 0];
    const unmirroredMats = new Map<string, Mat2D>(parts.map((p) => [p.id, identityMat]));
    const unmirroredOrder = sortPuppetPartsForDraw(parts, unmirroredMats, identityMat).map((p) => p.id);
    expect(unmirroredOrder).toEqual(['leg_l', 'leg_r', 'torso', 'arm_l', 'head', 'arm_r']);

    // Mirror root horizontally (scaleX = -1 -> det < 0)
    const mirroredMat: Mat2D = [-1, 0, 0, 1, 100, 0];
    const mirroredMats = new Map<string, Mat2D>(parts.map((p) => [p.id, mirroredMat]));
    const mirroredOrder = sortPuppetPartsForDraw(parts, mirroredMats, identityMat).map((p) => p.id);

    // Bilateral limbs swap depth polarity: leg_r before leg_l, arm_l after arm_r
    expect(mirroredOrder.indexOf('leg_r')).toBeLessThan(mirroredOrder.indexOf('leg_l'));
    expect(mirroredOrder.indexOf('arm_r')).toBeLessThan(mirroredOrder.indexOf('arm_l'));
    // Legs < torso < arms & head structural ordering remains intact
    expect(mirroredOrder.indexOf('leg_l')).toBeLessThan(mirroredOrder.indexOf('torso'));
    expect(mirroredOrder.indexOf('torso')).toBeLessThan(mirroredOrder.indexOf('arm_r'));
    expect(mirroredOrder.indexOf('torso')).toBeLessThan(mirroredOrder.indexOf('head'));
    // Ensure input array was not mutated
    expect(parts.map((p) => p.id)).toEqual(['torso', 'leg_l', 'leg_r', 'arm_l', 'head', 'arm_r']);
    expect(IDENTITY_TRANSFORM.scaleX).toBe(1);
  });

  it('6. eliminates dualQuatSkinning L867-869 overhead elbow bendDir polarity flip on Baron reach (|Δθ| <= 2.0°) (A002)', () => {
    // (a) Verify real Baron (sample-hero.png) builds cleanly and evaluates smoothly across targetY = liveShY + 0.04*H
    const baron = loadSampleHeroRgba();
    const baronAnatomy = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
    const baronBase = prepareRigPackBaseRGBA(baron.rgba, baron.width, baron.height, baronAnatomy);
    const baronMesh = buildConformingSkinnedMeshRGBA(
      baronBase.filledRgba,
      baronBase.sw,
      baronBase.sh,
      baronBase.anatomy
    );
    expect(baronMesh).not.toBeNull();
    if (!baronMesh) throw new Error('Expected Baron mesh to build');

    // (b) Construct a bent-arm Baron/test mesh whose left arm has restCross < -restChordLen * 1.15
    // so rest bendDir = +1 (opposite to `isLeft ? -1 : 1 === -1`), and restUpperAng sits near horizontal
    // so `|dUp| <= 0.92` across targetY = liveShY + 0.042*H -> liveShY + 0.038*H (isolating L867-869!)
    const testMesh: ConformingSkinnedMesh = {
      ...baronMesh,
      leftHasRigidProp: false,
      bones: baronMesh.bones.map((b, idx) => {
        if (idx === 3) {
          // Left upper arm: shoulder (0.34, 0.36) -> elbow (0.24, 0.28)
          return { ...b, start: { x: 0.34, y: 0.36 }, end: { x: 0.24, y: 0.28 } };
        }
        if (idx === 4) {
          // Left forearm: elbow (0.24, 0.28) -> wrist (0.14, 0.38)
          // chord = (-0.20, +0.02), (el - sh) = (-0.10, -0.08)
          // restCross = (-0.10)*(0.02) - (-0.08)*(-0.20) = -0.018 < 0 (large negative cross!)
          return { ...b, start: { x: 0.24, y: 0.28 }, end: { x: 0.14, y: 0.38 } };
        }
        if (idx === 14) {
          return { ...b, start: { x: 0.14, y: 0.38 }, end: { x: 0.12, y: 0.39 } };
        }
        return b;
      }),
    };

    const bounds = { x: 0, y: 0, w: 300, h: 400 };
    const bUp = testMesh.bones[3];
    const bLo = testMesh.bones[4];
    const shPxX = bUp.start.x * bounds.w;
    const shPxY = bUp.start.y * bounds.h;
    const elPxX = bUp.end.x * bounds.w;
    const elPxY = bUp.end.y * bounds.h;
    const wrPxX = bLo.end.x * bounds.w;
    const wrPxY = bLo.end.y * bounds.h;
    const chordX = wrPxX - shPxX;
    const chordY = wrPxY - shPxY;
    const restChordLen = Math.hypot(chordX, chordY);
    const restCross = (elPxX - shPxX) * chordY - (elPxY - shPxY) * chordX;
    // Confirm test fixture triggers the exact restCross branch opposite to `isLeft ? -1 : 1`
    expect(Math.abs(restCross)).toBeGreaterThan(restChordLen * 1.15);
    expect(restCross).toBeLessThan(0);

    const pose = makeBasePose();
    const baselineEval = evaluateConformingSkinnedMesh(testMesh, baronBase.anatomy, pose, bounds);
    const liveShX = baselineEval.liveBones[3].start.x;
    const liveShY = baselineEval.liveBones[3].start.y;

    const evalAbove = evaluateConformingSkinnedMesh(testMesh, baronBase.anatomy, pose, bounds, {
      handLeft: { x: liveShX - 58, y: liveShY + 0.042 * bounds.h },
    });
    const evalBelow = evaluateConformingSkinnedMesh(testMesh, baronBase.anatomy, pose, bounds, {
      handLeft: { x: liveShX - 58, y: liveShY + 0.038 * bounds.h },
    });

    const angleDeg = (ev: ReturnType<typeof evaluateConformingSkinnedMesh>) => {
      const bone = ev.liveBones[3];
      return (Math.atan2(bone.end.y - bone.start.y, bone.end.x - bone.start.x) * 180) / Math.PI;
    };
    const thetaAbove = angleDeg(evalAbove);
    const thetaBelow = angleDeg(evalBelow);
    let deltaDeg = Math.abs(thetaAbove - thetaBelow);
    if (deltaDeg > 180) deltaDeg = 360 - deltaDeg;

    expect(deltaDeg).toBeLessThanOrEqual(2.0);
    // Also verify elbow stays bent upward (above shoulder-wrist chord, i.e., smaller y) on both sides
    expect(evalAbove.liveBones[3].end.y).toBeLessThan(liveShY);
    expect(evalBelow.liveBones[3].end.y).toBeLessThan(liveShY);
  });
});

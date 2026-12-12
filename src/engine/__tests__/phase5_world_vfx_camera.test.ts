import { describe, expect, it, vi } from 'vitest';
import type {
  FilmProjectGraph,
  FilmShot,
  FilmStyleTag,
  FilmTransitionKind,
  ShotGrammarId,
  StyleDNA,
  WeatherKind,
  WorldSetId,
  WorldTimeOfDay,
} from '../../types/film';
import type { CameraKeyframe, CelFrame } from '../../types/studio';
import type { DeviceTier } from '../deviceTierEngine';
import {
  DEFAULT_WORLD_SET_25D_ID,
  WORLD_SET_25D_SPECS,
  buildWorldSetVramManifest,
  computeWorldSetPlaneTransform,
  getWorldSet25DSpec,
  listWorldSet25DSpecs,
  renderWorldSet25DLayerCanvas2D,
  resolveStyleDnaWorldProfile,
  resolveWorldModeFromConfig,
  resolveWorldSet25DId,
  type WorldPlane25DId,
} from '../worldSet25dEngine';
import {
  WORLD_DEFAULT_RESOLUTION_SCALE,
  WORLD_VRAM_BUDGET_BYTES,
  WorldVramGovernor,
  createWorldVramGovernor,
  getDefaultWorldResolutionScale,
  getWorldVramBudgetBytes,
} from '../worldVramGovernor';
import {
  MAX_RAIN_DEFLECTION_PASS_THROUGH,
  PARTICLE_KIND_DUST_MOTE,
  PARTICLE_KIND_FIREFLY,
  PARTICLE_KIND_RAIN,
  PARTICLE_KIND_SNOW,
  PARTICLE_KIND_SPLASH_RING,
  PARTICLE_KIND_WIND_LEAF,
  ParticlePoolSoA,
  VFX_GPU_STRIDE_FLOATS,
  VFX_PARTICLE_CAP_TIER_0,
  VFX_PARTICLE_CAP_TIER_1,
  VFX_PARTICLE_CAP_TIER_2,
  evaluateAtmosphericVfxAtTime,
  getParticleCapForTier,
  packParticlePoolForGpu,
  renderAtmosphericVfxCanvas2D,
  type AtmosphericVfxFrameSummary,
  type RainDeflectionCapsule,
} from '../atmosphericVfxEngine';
import {
  CINEMA_CAMERA_MODES,
  CINEMA_CAMERA_MODE_IDS,
  CINEMA_TRANSITION_KINDS,
  MAX_CAMERA_PAN,
  MAX_CAMERA_TILT_DEG,
  MAX_CAMERA_ZOOM,
  MIN_CAMERA_PAN,
  MIN_CAMERA_TILT_DEG,
  MIN_CAMERA_ZOOM,
  TRANSITION_UNIFORM_FLOATS,
  createCinemaCameraState,
  evaluateCameraTransition,
  evaluateCinemaCameraDeterministic,
  getCinemaCameraModeSpec,
  mapFramingToShotGrammar,
  packTransitionUniforms,
  renderCameraTransitionCanvas2D,
  stepCinemaCameraPhysics,
} from '../cinemaCameraPhysics';
import {
  evaluateCameraAtFrame,
  evaluateCinematicCameraSample,
} from '../cameraEngine';
import {
  DEFAULT_STYLE_DNA,
  DIRECTOR_PRESETS,
  compileDirectorPromptToFilmGraph,
  getActiveFilmTransitionUniforms,
  render25DFilmFrame,
  render25DFilmFrameAtGlobalTime,
} from '../film25dEngine';

const MIB = 1024 * 1024;

// ---------------------------------------------------------------------------
// Headless Mock Canvas2D Environment Helpers
// ---------------------------------------------------------------------------

interface MockOpCounts {
  save: number;
  restore: number;
  fillRect: number;
  strokeRect: number;
  fill: number;
  stroke: number;
  arc: number;
  ellipse: number;
  clip: number;
  drawImage: number;
  linearGrad: number;
  radialGrad: number;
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
      this.data = a;
      this.width = b;
      this.height = c ?? Math.floor(a.length / (b * 4));
    }
  }
}

class MockCanvas2DContext {
  fillStyle: string | object = '#000000';
  strokeStyle: string | object = '#000000';
  lineWidth = 1;
  lineCap = 'butt';
  lineJoin = 'miter';
  font = '12px sans-serif';
  textAlign = 'left';
  textBaseline = 'alphabetic';
  globalAlpha = 1;
  globalCompositeOperation = 'source-over';
  imageSmoothingEnabled = true;
  shadowBlur = 0;
  shadowColor = 'transparent';
  shadowOffsetX = 0;
  shadowOffsetY = 0;
  filter = 'none';

  readonly counts: MockOpCounts = {
    save: 0,
    restore: 0,
    fillRect: 0,
    strokeRect: 0,
    fill: 0,
    stroke: 0,
    arc: 0,
    ellipse: 0,
    clip: 0,
    drawImage: 0,
    linearGrad: 0,
    radialGrad: 0,
  };

  private alphaStack: number[] = [];

  constructor(public readonly canvas: MockCanvasElement) {}

  save() {
    this.counts.save += 1;
    this.alphaStack.push(this.globalAlpha);
  }
  restore() {
    this.counts.restore += 1;
    const prev = this.alphaStack.pop();
    if (prev !== undefined) this.globalAlpha = prev;
  }
  translate() {}
  rotate() {}
  scale() {}
  transform() {}
  setTransform() {}
  resetTransform() {}
  getTransform() {
    return { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };
  }
  beginPath() {}
  closePath() {}
  moveTo() {}
  lineTo() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  arc() {
    this.counts.arc += 1;
  }
  ellipse() {
    this.counts.ellipse += 1;
  }
  rect() {}
  roundRect() {}
  clip() {
    this.counts.clip += 1;
  }
  fill() {
    this.counts.fill += 1;
  }
  stroke() {
    this.counts.stroke += 1;
  }
  clearRect() {}
  fillRect() {
    this.counts.fillRect += 1;
  }
  strokeRect() {
    this.counts.strokeRect += 1;
  }
  setLineDash() {}
  fillText() {}
  strokeText() {}
  measureText(text: string) {
    return { width: text.length * 7 };
  }
  drawImage() {
    this.counts.drawImage += 1;
  }
  createLinearGradient() {
    this.counts.linearGrad += 1;
    return { addColorStop: () => {} };
  }
  createRadialGradient() {
    this.counts.radialGrad += 1;
    return { addColorStop: () => {} };
  }
  createPattern() {
    return {};
  }
  createImageData(w: number, h: number) {
    return new MockImageData(w, h);
  }
  getImageData(sx: number, sy: number, sw: number, sh: number) {
    const out = new Uint8ClampedArray(sw * sh * 4);
    const srcW = this.canvas.width;
    const srcH = this.canvas.height;
    const pixels = this.canvas.pixels;
    for (let y = 0; y < sh; y++) {
      const py = sy + y;
      if (py < 0 || py >= srcH) continue;
      for (let x = 0; x < sw; x++) {
        const px = sx + x;
        if (px < 0 || px >= srcW) continue;
        const so = (py * srcW + px) * 4;
        const doff = (y * sw + x) * 4;
        out[doff] = pixels[so];
        out[doff + 1] = pixels[so + 1];
        out[doff + 2] = pixels[so + 2];
        out[doff + 3] = pixels[so + 3];
      }
    }
    return new MockImageData(out, sw, sh);
  }
  putImageData(imgData: MockImageData, dx = 0, dy = 0) {
    const dstW = this.canvas.width;
    const dstH = this.canvas.height;
    for (let y = 0; y < imgData.height; y++) {
      const py = dy + y;
      if (py < 0 || py >= dstH) continue;
      for (let x = 0; x < imgData.width; x++) {
        const px = dx + x;
        if (px < 0 || px >= dstW) continue;
        const so = (y * imgData.width + x) * 4;
        const doff = (py * dstW + px) * 4;
        this.canvas.pixels[doff] = imgData.data[so];
        this.canvas.pixels[doff + 1] = imgData.data[so + 1];
        this.canvas.pixels[doff + 2] = imgData.data[so + 2];
        this.canvas.pixels[doff + 3] = imgData.data[so + 3];
      }
    }
  }
}

class MockCanvasElement {
  private _width: number;
  private _height: number;
  pixels: Uint8ClampedArray;
  readonly ctx2d: MockCanvas2DContext;

  constructor(w = 128, h = 128, initPixels?: Uint8ClampedArray) {
    this._width = w;
    this._height = h;
    this.pixels = initPixels ? new Uint8ClampedArray(initPixels) : new Uint8ClampedArray(w * h * 4);
    this.ctx2d = new MockCanvas2DContext(this);
  }

  get width() {
    return this._width;
  }
  set width(v: number) {
    const nv = Math.max(0, Math.floor(v));
    if (nv !== this._width) {
      this._width = nv;
      this.pixels = new Uint8ClampedArray(this._width * this._height * 4);
    }
  }
  get height() {
    return this._height;
  }
  set height(v: number) {
    const nv = Math.max(0, Math.floor(v));
    if (nv !== this._height) {
      this._height = nv;
      this.pixels = new Uint8ClampedArray(this._width * this._height * 4);
    }
  }
  getContext(kind: string) {
    return kind === '2d' ? this.ctx2d : null;
  }
}

function makeHeroPixels(w = 120, h = 160): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const fill = (x0: number, y0: number, x1: number, y1: number, r: number, g: number, b: number) => {
    for (let y = Math.max(0, y0); y <= Math.min(h - 1, y1); y++) {
      for (let x = Math.max(0, x0); x <= Math.min(w - 1, x1); x++) {
        const o = (y * w + x) * 4;
        rgba[o] = r;
        rgba[o + 1] = g;
        rgba[o + 2] = b;
        rgba[o + 3] = 255;
      }
    }
  };
  // Head, torso, arms, legs
  fill(46, 10, 74, 42, 245, 220, 198);
  fill(40, 42, 80, 96, 68, 114, 184);
  fill(22, 46, 40, 88, 68, 114, 184);
  fill(80, 46, 98, 88, 68, 114, 184);
  fill(44, 96, 56, 150, 42, 52, 74);
  fill(64, 96, 76, 150, 42, 52, 74);
  return rgba;
}

function installMockDomCanvasEnv(): {
  createCanvas: (w?: number, h?: number, initPixels?: Uint8ClampedArray) => MockCanvasElement;
  restore: () => void;
} {
  const prevDocDesc = Object.getOwnPropertyDescriptor(globalThis, 'document');
  const prevImgDesc = Object.getOwnPropertyDescriptor(globalThis, 'ImageData');

  Object.defineProperty(globalThis, 'ImageData', {
    value: MockImageData,
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, 'document', {
    value: {
      createElement: (tag: string) => (tag === 'canvas' ? new MockCanvasElement(128, 128) : {}),
    },
    configurable: true,
    writable: true,
  });

  return {
    createCanvas: (w = 640, h = 360, initPixels?: Uint8ClampedArray) =>
      new MockCanvasElement(w, h, initPixels),
    restore: () => {
      if (prevDocDesc) {
        Object.defineProperty(globalThis, 'document', prevDocDesc);
      } else {
        delete (globalThis as Record<string, unknown>).document;
      }
      if (prevImgDesc) {
        Object.defineProperty(globalThis, 'ImageData', prevImgDesc);
      } else {
        delete (globalThis as Record<string, unknown>).ImageData;
      }
    },
  };
}

function isValidHexColor(hex: string): boolean {
  return /^#[0-9a-fA-F]{6}$/.test(hex);
}

// ===========================================================================
// 1. worldSet25dEngine (8+ Gumball 2.5D Sets & StyleDNA Mode A/B)
// ===========================================================================

describe('Phase 5 Gate G5 — 1. worldSet25dEngine (Gumball 2.5D Sets & StyleDNA Mode A/B)', () => {
  const CANONICAL_NON_ALIAS_SETS: readonly WorldSetId[] = [
    'rainy-alley',
    'golden-hill',
    'moonlit-forest',
    'cosmic-nebula',
    'concert-stage',
    'canyon-chase',
    'cozy-living-room',
    'school-hallway',
  ];

  const EXTENDED_GUMBALL_SETS = ['suburban-street', 'paper-classroom'] as const;

  const EXPECTED_PLANE_IDS: readonly WorldPlane25DId[] = [
    'Z0_sky',
    'Z1_far',
    'Z2_mid',
    'Z3_ground',
    'Z4_stage',
    'Z5_foreground',
  ];

  const TIMES_OF_DAY: readonly WorldTimeOfDay[] = ['day', 'sunset', 'night'];

  it('lists >= 8 distinct 2.5D sets covering all 8 canonical WorldSetIds + extended Gumball sets, forest alias, and custom fallback', () => {
    const specs = listWorldSet25DSpecs();
    expect(specs.length).toBeGreaterThanOrEqual(8);
    expect(specs.length).toBe(10);

    const ids = new Set(specs.map((s) => s.id));
    expect(ids.size).toBe(specs.length);

    for (const canonicalId of CANONICAL_NON_ALIAS_SETS) {
      expect(ids.has(canonicalId as keyof typeof WORLD_SET_25D_SPECS)).toBe(true);
      const spec = getWorldSet25DSpec(canonicalId);
      expect(spec.id).toBe(canonicalId);
      expect(spec.canonicalSetId).toBe(canonicalId);
    }

    for (const extId of EXTENDED_GUMBALL_SETS) {
      expect(ids.has(extId)).toBe(true);
      const spec = getWorldSet25DSpec(extId);
      expect(spec.id).toBe(extId);
      expect(spec.title.length).toBeGreaterThan(0);
    }

    // Alias 'forest' -> 'moonlit-forest'
    expect(resolveWorldSet25DId('forest')).toBe('moonlit-forest');
    expect(getWorldSet25DSpec('forest').id).toBe('moonlit-forest');

    // 'custom' and unknown fallback -> DEFAULT_WORLD_SET_25D_ID ('golden-hill')
    expect(resolveWorldSet25DId('custom')).toBe(DEFAULT_WORLD_SET_25D_ID);
    expect(getWorldSet25DSpec('custom').id).toBe(DEFAULT_WORLD_SET_25D_ID);
    expect(resolveWorldSet25DId('nonexistent-set')).toBe(DEFAULT_WORLD_SET_25D_ID);
    expect(resolveWorldSet25DId(null)).toBe(DEFAULT_WORLD_SET_25D_ID);
  });

  it('gives every set 6 ordered depth planes (Z0_sky..Z5_foreground) with Z5_foreground parallaxX >= 1.32, occludesActor=true, and valid day/sunset/night lighting rigs', () => {
    const specs = listWorldSet25DSpecs();
    for (const spec of specs) {
      expect(spec.planes).toHaveLength(6);
      expect(spec.planes.map((p) => p.id)).toEqual(EXPECTED_PLANE_IDS);

      for (let i = 0; i < spec.planes.length; i++) {
        const plane = spec.planes[i];
        expect(Number.isFinite(plane.parallaxX)).toBe(true);
        expect(Number.isFinite(plane.parallaxY)).toBe(true);
        expect(plane.zDepth).toBeGreaterThanOrEqual(0);
        expect(plane.zDepth).toBeLessThanOrEqual(1);
        expect(plane.baseWidth).toBeGreaterThan(0);
        expect(plane.baseHeight).toBeGreaterThan(0);
        if (i > 0) {
          expect(plane.zDepth).toBeGreaterThan(spec.planes[i - 1].zDepth);
          expect(plane.parallaxX).toBeGreaterThan(spec.planes[i - 1].parallaxX);
        }
      }

      const fg = spec.planes[5];
      expect(fg.id).toBe('Z5_foreground');
      expect(fg.parallaxX).toBeGreaterThanOrEqual(1.32);
      expect(fg.occludesActor).toBe(true);

      // Non-foreground planes do not occlude actor
      for (let i = 0; i < 5; i++) {
        expect(spec.planes[i].occludesActor).toBe(false);
      }

      // Valid day / sunset / night lighting rigs
      for (const tod of TIMES_OF_DAY) {
        const rig = spec.lighting[tod];
        expect(rig).toBeDefined();
        expect(isValidHexColor(rig.skyTop)).toBe(true);
        expect(isValidHexColor(rig.skyBottom)).toBe(true);
        expect(isValidHexColor(rig.horizonGlow)).toBe(true);
        expect(isValidHexColor(rig.groundBase)).toBe(true);
        expect(isValidHexColor(rig.groundAccent)).toBe(true);
        expect(isValidHexColor(rig.keyLightHex)).toBe(true);
        expect(isValidHexColor(rig.rimLightHex)).toBe(true);
        expect(isValidHexColor(rig.ambientHex)).toBe(true);
        expect(Number.isFinite(rig.lightAngleDeg)).toBe(true);
        expect(rig.shadowAlpha).toBeGreaterThan(0);
        expect(rig.shadowAlpha).toBeLessThanOrEqual(1);
        expect(rig.fogDensity).toBeGreaterThanOrEqual(0);
        expect(rig.fogDensity).toBeLessThanOrEqual(1);
        expect(rig.practicalLightCount).toBeGreaterThanOrEqual(0);
      }
    }
  });

  it('distinguishes StyleDNA Mode A (harmonized) vs Mode B (Gumball mixed-media contrast) across style tags', () => {
    expect(resolveWorldModeFromConfig({ harmonizeToStyleDna: true })).toBe('mode-a-harmonized');
    expect(resolveWorldModeFromConfig({ harmonizeToStyleDna: false })).toBe(
      'mode-b-gumball-contrast'
    );
    expect(resolveWorldModeFromConfig(undefined)).toBe('mode-a-harmonized');

    const styleTags: FilmStyleTag[] = ['ink-watercolor', 'storybook', 'sketch', 'anime-cel'];
    for (const styleTag of styleTags) {
      const dna: StyleDNA = {
        ...DEFAULT_STYLE_DNA,
        palette: ['#D9483B', '#F4C95D', '#2D3A4B'],
        inkColor: '#1E1A18',
        accentColor: '#FF6B35',
        warmTemp: 0.65,
        contrast: 0.7,
        lineWeightPx: 3.2,
        styleTag,
      };

      const modeA = resolveStyleDnaWorldProfile(dna, 'rainy-alley', 'mode-a-harmonized', 'night');
      const modeB = resolveStyleDnaWorldProfile(
        dna,
        'rainy-alley',
        'mode-b-gumball-contrast',
        'night'
      );
      const baseRig = getWorldSet25DSpec('rainy-alley').lighting.night;

      // Mode A harmonizes paper tooth, ink line weight, and world palette with StyleDNA
      expect(modeA.mode).toBe('mode-a-harmonized');
      expect(modeA.inkLineWeightPx).toBeGreaterThan(0);
      expect(modeA.paperToothAlpha).toBeGreaterThan(modeB.paperToothAlpha);
      expect(modeA.paletteBlendRatio).toBeGreaterThan(modeB.paletteBlendRatio);
      expect(modeA.lighting.skyTop).not.toBe(baseRig.skyTop);

      // Mode B preserves richer backdrop depth contrast, stronger rim/contact shadow, and bounded ambientBridgeMix <= 0.25
      expect(modeB.mode).toBe('mode-b-gumball-contrast');
      expect(modeB.inkLineWeightPx).toBe(0);
      expect(modeB.backdropDepthContrast).toBeGreaterThan(modeA.backdropDepthContrast);
      expect(modeB.worldSaturation).toBeGreaterThan(modeA.worldSaturation);
      expect(modeB.characterRimBoost).toBeGreaterThan(modeA.characterRimBoost);
      expect(modeB.contactShadowBoost).toBeGreaterThan(modeA.contactShadowBoost);
      expect(modeB.ambientBridgeMix).toBeLessThanOrEqual(0.25);
      expect(modeB.ambientBridgeMix).toBeGreaterThan(0);
      expect(modeB.lighting.skyTop).toBe(baseRig.skyTop);
    }
  });

  it('computes depth-responsive plane transforms, tiered VRAM manifests (0/1/2), and renders headless-safe Canvas2D layers', () => {
    const spec = getWorldSet25DSpec('suburban-street');
    const skyTf = computeWorldSetPlaneTransform(spec.planes[0], 0.25, -0.1, 1.5, 1280, 720);
    const midTf = computeWorldSetPlaneTransform(spec.planes[2], 0.25, -0.1, 1.5, 1280, 720);
    const fgTf = computeWorldSetPlaneTransform(spec.planes[5], 0.25, -0.1, 1.5, 1280, 720);

    expect(Math.abs(fgTf.offsetX)).toBeGreaterThan(Math.abs(midTf.offsetX));
    expect(Math.abs(midTf.offsetX)).toBeGreaterThan(Math.abs(skyTf.offsetX));
    expect(fgTf.scale).toBeGreaterThan(midTf.scale);
    expect(midTf.scale).toBeGreaterThan(skyTf.scale);

    // NaN resilience
    const safeTf = computeWorldSetPlaneTransform(spec.planes[3], Number.NaN, Infinity, -5, 0, -10);
    expect(Number.isFinite(safeTf.offsetX)).toBe(true);
    expect(Number.isFinite(safeTf.offsetY)).toBe(true);
    expect(Number.isFinite(safeTf.scale)).toBe(true);

    // Tiered VRAM manifests across tiers 0, 1, 2
    const totals: number[] = [];
    for (const tier of [0, 1, 2] as const) {
      const manifest = buildWorldSetVramManifest('rainy-alley', tier);
      expect(manifest).toHaveLength(6);
      let totalBytes = 0;
      for (const entry of manifest) {
        expect(entry.tier).toBe(tier);
        expect(entry.bytesPerPixel).toBe(4);
        expect(entry.width % 2).toBe(0);
        expect(entry.height % 2).toBe(0);
        expect(entry.estimatedBytes).toBe(entry.width * entry.height * 4);
        totalBytes += entry.estimatedBytes;
      }
      expect(totalBytes).toBeLessThanOrEqual(getWorldVramBudgetBytes(tier));
      totals.push(totalBytes);
    }
    expect(totals[0]).toBeLessThan(totals[1]);
    expect(totals[1]).toBeLessThan(totals[2]);

    // Headless-safe Canvas2D rendering for both 'backdrop' and 'foreground'
    const canvas = new MockCanvasElement(640, 360);
    const ctx = canvas.ctx2d as unknown as CanvasRenderingContext2D;
    const profileA = resolveStyleDnaWorldProfile(
      DEFAULT_STYLE_DNA,
      'rainy-alley',
      'mode-a-harmonized',
      'night'
    );
    const profileB = resolveStyleDnaWorldProfile(
      DEFAULT_STYLE_DNA,
      'paper-classroom',
      'mode-b-gumball-contrast',
      'day'
    );

    expect(() => {
      renderWorldSet25DLayerCanvas2D(ctx, getWorldSet25DSpec('rainy-alley'), profileA, 'backdrop', 640, 360, 0.15, -0.05, 1.2);
      renderWorldSet25DLayerCanvas2D(ctx, getWorldSet25DSpec('rainy-alley'), profileA, 'foreground', 640, 360, 0.15, -0.05, 1.2);
      renderWorldSet25DLayerCanvas2D(ctx, getWorldSet25DSpec('paper-classroom'), profileB, 'backdrop', 640, 360, -0.1, 0.04, 2.4);
      renderWorldSet25DLayerCanvas2D(ctx, getWorldSet25DSpec('paper-classroom'), profileB, 'foreground', 640, 360, -0.1, 0.04, 2.4);
    }).not.toThrow();

    expect(canvas.ctx2d.counts.fillRect).toBeGreaterThan(0);
    expect(canvas.ctx2d.counts.save).toBe(canvas.ctx2d.counts.restore);

    // Minimal degraded mock context (only fillRect) must not throw
    const minimalCtx = {
      fillStyle: '#000',
      fillRect: vi.fn(),
    } as unknown as CanvasRenderingContext2D;
    expect(() => {
      renderWorldSet25DLayerCanvas2D(minimalCtx, spec, profileA, 'backdrop', 320, 180, 0, 0, 0);
      renderWorldSet25DLayerCanvas2D(minimalCtx, spec, profileA, 'foreground', 320, 180, 0, 0, 0);
    }).not.toThrow();
    expect(minimalCtx.fillRect).toHaveBeenCalled();
  });
});

// ===========================================================================
// 2. worldVramGovernor (Tier 0/1/2 Budgets, LRU, Pinning, Pressure & Epoch)
// ===========================================================================

describe('Phase 5 Gate G5 — 2. worldVramGovernor (Budgets, LRU Eviction, Pinning, Pressure & Epoch)', () => {
  it('enforces exact Tier 0 (32 MiB), Tier 1 (64 MiB), and Tier 2 (128 MiB) budgets and default resolution scales', () => {
    expect(WORLD_VRAM_BUDGET_BYTES[0]).toBe(32 * MIB);
    expect(WORLD_VRAM_BUDGET_BYTES[1]).toBe(64 * MIB);
    expect(WORLD_VRAM_BUDGET_BYTES[2]).toBe(128 * MIB);

    expect(getWorldVramBudgetBytes(0)).toBe(32 * MIB);
    expect(getWorldVramBudgetBytes(1)).toBe(64 * MIB);
    expect(getWorldVramBudgetBytes(2)).toBe(128 * MIB);

    expect(WORLD_DEFAULT_RESOLUTION_SCALE[0]).toBe(0.5);
    expect(WORLD_DEFAULT_RESOLUTION_SCALE[1]).toBe(0.75);
    expect(WORLD_DEFAULT_RESOLUTION_SCALE[2]).toBe(1.0);
    expect(getDefaultWorldResolutionScale(0)).toBe(0.5);
    expect(getDefaultWorldResolutionScale(1)).toBe(0.75);
    expect(getDefaultWorldResolutionScale(2)).toBe(1.0);

    const gov = createWorldVramGovernor(0);
    expect(gov.getSnapshot().budgetBytes).toBe(32 * MIB);
    gov.setTier(1);
    expect(gov.getSnapshot().budgetBytes).toBe(64 * MIB);
    gov.setTier(2);
    expect(gov.getSnapshot().budgetBytes).toBe(128 * MIB);
  });

  it('evicts oldest unpinned entries via LRU, invokes onDispose, never evicts pinned set entries, and maintains 0 <= usedBytes <= budgetBytes', () => {
    const gov = new WorldVramGovernor(0); // 32 MiB budget
    const disposed: string[] = [];

    gov.pinSet('pinned-set');

    // Allocate 12 MiB pinned
    const rPin = gov.allocateOrTouch({
      key: 'pinned-set:Z0',
      setId: 'pinned-set',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 12 * MIB,
      pinned: false, // pinned via pinSet('pinned-set')
      onDispose: () => disposed.push('pinned-set:Z0'),
    });
    expect(rPin.accepted).toBe(true);

    // Allocate two 10 MiB unpinned textures (total = 32 MiB)
    const rA = gov.allocateOrTouch({
      key: 'set-a:Z0',
      setId: 'set-a',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 10 * MIB,
      pinned: false,
      onDispose: () => disposed.push('set-a:Z0'),
    });
    const rB = gov.allocateOrTouch({
      key: 'set-b:Z0',
      setId: 'set-b',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 10 * MIB,
      pinned: false,
      onDispose: () => {
        disposed.push('set-b:Z0');
        throw new Error('simulated disposer error must be isolated');
      },
    });
    expect(rA.accepted).toBe(true);
    expect(rB.accepted).toBe(true);
    expect(gov.getSnapshot().usedBytes).toBe(32 * MIB);

    // Touch set-a so set-b becomes the oldest unpinned entry
    gov.allocateOrTouch({
      key: 'set-a:Z0',
      setId: 'set-a',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 10 * MIB,
      pinned: false,
      onDispose: () => disposed.push('set-a:Z0'),
    });

    // Allocating 10 MiB for set-c must evict set-b:Z0 (not set-a:Z0 and not pinned-set:Z0)
    const rC = gov.allocateOrTouch({
      key: 'set-c:Z0',
      setId: 'set-c',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 10 * MIB,
      pinned: false,
      onDispose: () => disposed.push('set-c:Z0'),
    });
    expect(rC.accepted).toBe(true);
    expect(rC.evictedKeys).toEqual(['set-b:Z0']);
    expect(disposed).toContain('set-b:Z0');
    expect(disposed).not.toContain('pinned-set:Z0');
    expect(disposed).not.toContain('set-a:Z0');

    // Attempt to allocate 25 MiB (exceeds 32 - 12 pinned = 20 MiB available):
    // must be a non-destructive rejection (no evictions, existing unpinned entries untouched)
    const rOversize = gov.allocateOrTouch({
      key: 'huge:Z0',
      setId: 'huge',
      planeId: 'Z0_sky',
      width: 2048,
      height: 2048,
      bytesPerPixel: 4,
      bytes: 25 * MIB,
      pinned: false,
    });
    expect(rOversize.accepted).toBe(false);
    expect(rOversize.evictedKeys).toEqual([]);
    expect(disposed).not.toContain('pinned-set:Z0');
    expect(disposed).not.toContain('set-a:Z0');
    expect(disposed).not.toContain('set-c:Z0');

    const snap = gov.getSnapshot();
    expect(snap.usedBytes).toBeGreaterThanOrEqual(0);
    expect(snap.usedBytes).toBeLessThanOrEqual(snap.budgetBytes);
    expect(snap.usedBytes).toBe(32 * MIB);

    // Unpinning 'pinned-set' makes its entry evictable by subsequent allocations
    gov.unpinSet('pinned-set');
    const rAfterUnpin = gov.allocateOrTouch({
      key: 'set-d:Z0',
      setId: 'set-d',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 12 * MIB,
      pinned: false,
    });
    expect(rAfterUnpin.accepted).toBe(true);
    expect(rAfterUnpin.evictedKeys).toContain('pinned-set:Z0');
    expect(disposed).toContain('pinned-set:Z0');
    expect(gov.getSnapshot().usedBytes).toBeGreaterThanOrEqual(0);
    expect(gov.getSnapshot().usedBytes).toBeLessThanOrEqual(gov.getSnapshot().budgetBytes);
  });

  it('handles moderate and critical memory pressure by stepping down resolutionScale and freeing unpinned memory', () => {
    const gov = createWorldVramGovernor(2); // 128 MiB, default scale 1.0
    gov.pinSet('active-set');

    gov.allocateOrTouch({
      key: 'active-set:Z0',
      setId: 'active-set',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 30 * MIB,
      pinned: false,
    });
    for (let i = 0; i < 4; i++) {
      gov.allocateOrTouch({
        key: `bg-${i}:Z0`,
        setId: `bg-${i}`,
        planeId: 'Z0_sky',
        width: 1024,
        height: 1024,
        bytesPerPixel: 4,
        bytes: 20 * MIB,
        pinned: false,
      });
    }
    expect(gov.getSnapshot().usedBytes).toBe(110 * MIB);

    // Moderate pressure: trims to <= 70% of 128 MiB (89.6 MiB) and steps down scale from 1.0 -> 0.75
    const mod = gov.onMemoryPressure('moderate');
    expect(mod.freedBytes).toBeGreaterThan(0);
    expect(mod.evictedKeys.length).toBeGreaterThan(0);
    expect(mod.resolutionScale).toBe(0.75);
    expect(gov.getSnapshot().usedBytes).toBeLessThanOrEqual(Math.floor(128 * MIB * 0.7));

    // Critical pressure: frees ALL remaining unpinned entries, preserves pinned set, sets scale to 0.5
    const crit = gov.onMemoryPressure('critical');
    expect(crit.freedBytes).toBeGreaterThan(0);
    expect(crit.resolutionScale).toBe(0.5);
    expect(gov.getSnapshot().usedBytes).toBe(30 * MIB);
    expect(gov.getSnapshot().activeEntryCount).toBe(1);

    // Step down further to 0.35 via moderate pressure, then verify critical pressure NEVER raises it back to 0.5
    const modFloor = gov.onMemoryPressure('moderate');
    expect(modFloor.resolutionScale).toBe(0.35);
    const critAtFloor = gov.onMemoryPressure('critical');
    expect(critAtFloor.resolutionScale).toBe(0.35);
    expect(gov.getSnapshot().resolutionScale).toBe(0.35);

    // setTier(sameTier) must preserve the lowered resolutionScale
    gov.setTier(2);
    expect(gov.getSnapshot().resolutionScale).toBe(0.35);
  });

  it('syncs context epoch by disposing stale entries and resetting usedBytes to 0, and computes safe resolution scales', () => {
    const gov = createWorldVramGovernor(1); // 64 MiB
    const onDispose = vi.fn();

    gov.allocateOrTouch({
      key: 's1:Z0',
      setId: 's1',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 16 * MIB,
      pinned: true,
      onDispose,
    });
    gov.allocateOrTouch({
      key: 's2:Z0',
      setId: 's2',
      planeId: 'Z0_sky',
      width: 1024,
      height: 1024,
      bytesPerPixel: 4,
      bytes: 16 * MIB,
      pinned: false,
      onDispose,
    });

    // Same epoch is a no-op
    expect(gov.syncContextEpoch(0)).toBe(0);
    expect(gov.getSnapshot().usedBytes).toBe(32 * MIB);

    // New context epoch disposes all stale entries (including pinned) and resets usedBytes === 0
    const disposedCount = gov.syncContextEpoch(1);
    expect(disposedCount).toBe(2);
    expect(onDispose).toHaveBeenCalledTimes(2);
    expect(gov.getSnapshot().usedBytes).toBe(0);
    expect(gov.getSnapshot().activeEntryCount).toBe(0);
    expect(gov.getSnapshot().epoch).toBe(1);

    // computeSafeResolutionScale ladder: 1.0, 0.75, 0.5, 0.35
    // Remaining budget is 64 MiB:
    expect(gov.computeSafeResolutionScale(40 * MIB)).toBe(1.0); // 40 <= 64
    expect(gov.computeSafeResolutionScale(100 * MIB)).toBe(0.75); // 100 * 0.5625 = 56.25 <= 64
    expect(gov.computeSafeResolutionScale(200 * MIB)).toBe(0.5); // 200 * 0.25 = 50 <= 64
    expect(gov.computeSafeResolutionScale(500 * MIB)).toBe(0.35); // fallback 0.35
  });
});

// ===========================================================================
// 3. atmosphericVfxEngine & ParticlePoolSoA (Caps, Determinism & Deflection)
// ===========================================================================

describe('Phase 5 Gate G5 — 3. atmosphericVfxEngine & ParticlePoolSoA (<= 180/300/700 Caps & Rain Deflection)', () => {
  it('enforces Tier 0 (180), Tier 1 (300), and Tier 2 (700) caps including resizeForTier and zero-GC typed array backing', () => {
    expect(VFX_PARTICLE_CAP_TIER_0).toBe(180);
    expect(VFX_PARTICLE_CAP_TIER_1).toBe(300);
    expect(VFX_PARTICLE_CAP_TIER_2).toBe(700);
    expect(getParticleCapForTier(0)).toBe(180);
    expect(getParticleCapForTier(1)).toBe(300);
    expect(getParticleCapForTier(2)).toBe(700);

    const tiers: readonly [DeviceTier, number][] = [
      [0, 180],
      [1, 300],
      [2, 700],
    ];

    for (const [tier, expectedCap] of tiers) {
      const pool = new ParticlePoolSoA(tier);
      expect(pool.capacity).toBe(expectedCap);
      expect(pool.x).toBeInstanceOf(Float32Array);
      expect(pool.y).toBeInstanceOf(Float32Array);
      expect(pool.z).toBeInstanceOf(Float32Array);
      expect(pool.vx).toBeInstanceOf(Float32Array);
      expect(pool.vy).toBeInstanceOf(Float32Array);
      expect(pool.size).toBeInstanceOf(Float32Array);
      expect(pool.alpha).toBeInstanceOf(Float32Array);
      expect(pool.kind).toBeInstanceOf(Uint8Array);
      expect(pool.active).toBeInstanceOf(Uint8Array);

      const xRef = pool.x;
      const activeRef = pool.active;
      const summary = evaluateAtmosphericVfxAtTime(pool, {
        timeSec: 1.75,
        weather: 'rain',
        intensity: 1.0,
        tier,
      });

      expect(summary.capacity).toBeLessThanOrEqual(expectedCap);
      expect(summary.activeCount).toBeLessThanOrEqual(expectedCap);
      expect(pool.activeCount).toBeLessThanOrEqual(expectedCap);
      // Zero-GC: backing typed arrays are mutated in place, never reallocated
      expect(pool.x).toBe(xRef);
      expect(pool.active).toBe(activeRef);
    }

    // resizeForTier shrinks & grows cleanly
    const dynamicPool = new ParticlePoolSoA(2);
    expect(dynamicPool.capacity).toBe(700);
    dynamicPool.resizeForTier(0);
    expect(dynamicPool.capacity).toBe(180);
    const s0 = dynamicPool.evaluateAtTime({ timeSec: 2.0, weather: 'snow', intensity: 1.0 });
    expect(s0.activeCount).toBeLessThanOrEqual(180);
    dynamicPool.resizeForTier(1);
    expect(dynamicPool.capacity).toBe(300);
    const s1 = dynamicPool.evaluateAtTime({ timeSec: 2.0, weather: 'snow', intensity: 1.0 });
    expect(s1.activeCount).toBeLessThanOrEqual(300);
  });

  it('maintains 100% deterministic cold-scrub parity and supports all 5 WeatherKind modes', () => {
    const weathers: readonly WeatherKind[] = ['none', 'rain', 'wind-leaves', 'fireflies', 'snow'];
    const expectedKinds: Record<WeatherKind, number> = {
      none: PARTICLE_KIND_DUST_MOTE,
      rain: PARTICLE_KIND_RAIN,
      'wind-leaves': PARTICLE_KIND_WIND_LEAF,
      fireflies: PARTICLE_KIND_FIREFLY,
      snow: PARTICLE_KIND_SNOW,
    };

    for (const weather of weathers) {
      const poolA = new ParticlePoolSoA(1);
      const poolB = new ParticlePoolSoA(1);

      // Scrub poolB through unrelated timestamps first to verify zero state leakage
      poolB.evaluateAtTime({ timeSec: 9.4, weather: 'rain', intensity: 0.9, seed: 999 });
      poolB.step(0.05, 0.8);

      const params = {
        timeSec: 3.125,
        weather,
        intensity: 0.85,
        windX: 0.35,
        horizonY: 0.56,
        seed: 4242,
        timeOfDay: 'night' as const,
        lightningAtSec: 3.1,
      };

      const sumA = evaluateAtmosphericVfxAtTime(poolA, params);
      const sumB = evaluateAtmosphericVfxAtTime(poolB, params);

      expect(sumA).toEqual(sumB);
      expect(Array.from(poolA.x)).toEqual(Array.from(poolB.x));
      expect(Array.from(poolA.y)).toEqual(Array.from(poolB.y));
      expect(Array.from(poolA.z)).toEqual(Array.from(poolB.z));
      expect(Array.from(poolA.vx)).toEqual(Array.from(poolB.vx));
      expect(Array.from(poolA.vy)).toEqual(Array.from(poolB.vy));
      expect(Array.from(poolA.alpha)).toEqual(Array.from(poolB.alpha));
      expect(Array.from(poolA.active)).toEqual(Array.from(poolB.active));

      // Verify primary particle kind is present
      expect(sumA.activeCount).toBeGreaterThan(0);
      let foundExpectedKind = false;
      for (let i = 0; i < poolA.capacity; i++) {
        if (poolA.active[i] !== 0 && poolA.kind[i] === expectedKinds[weather]) {
          foundExpectedKind = true;
          break;
        }
      }
      expect(foundExpectedKind).toBe(true);
      expect(sumA.lightningFlash).toBeGreaterThan(0);
    }
  });

  it('deflects/suppresses rain inside umbrella RainDeflectionCapsule with shadow-zone density <= 0.15x', () => {
    const capsule: RainDeflectionCapsule = {
      cx: 0.5,
      cy: 0.35,
      rx: 0.22,
      ry: 0.08,
      // Intentionally request > 0.15 to verify hard clamp to MAX_RAIN_DEFLECTION_PASS_THROUGH (0.15)
      passThroughRatio: 0.5,
    };
    expect(MAX_RAIN_DEFLECTION_PASS_THROUGH).toBe(0.15);

    const countInShadowZone = (pool: ParticlePoolSoA): number => {
      let count = 0;
      for (let i = 0; i < pool.capacity; i++) {
        if (pool.active[i] === 0) continue;
        if (pool.kind[i] !== PARTICLE_KIND_RAIN && pool.kind[i] !== PARTICLE_KIND_SPLASH_RING) {
          continue;
        }
        const x = pool.x[i];
        const y = pool.y[i];
        if (y > capsule.cy + capsule.ry && Math.abs(x - capsule.cx) <= capsule.rx) {
          count++;
        }
      }
      return count;
    };

    const unshielded = new ParticlePoolSoA(2);
    const shielded = new ParticlePoolSoA(2);

    let totalUnshieldedShadow = 0;
    let totalShieldedShadow = 0;
    let totalDeflected = 0;

    // Sample across 10 timestamps for robust density ratio measurement
    for (let step = 0; step < 10; step++) {
      const t = step * 0.37;
      evaluateAtmosphericVfxAtTime(unshielded, {
        timeSec: t,
        weather: 'rain',
        intensity: 1.0,
        windX: 0,
        seed: 1337,
      });
      const sumShielded = evaluateAtmosphericVfxAtTime(shielded, {
        timeSec: t,
        weather: 'rain',
        intensity: 1.0,
        windX: 0,
        seed: 1337,
        deflectionCapsules: [capsule],
      });
      totalUnshieldedShadow += countInShadowZone(unshielded);
      totalShieldedShadow += countInShadowZone(shielded);
      totalDeflected += sumShielded.deflectedCount;
    }

    expect(totalDeflected).toBeGreaterThan(0);
    expect(totalUnshieldedShadow).toBeGreaterThan(50);
    const shadowDensityRatio = totalShieldedShadow / totalUnshieldedShadow;
    expect(shadowDensityRatio).toBeLessThanOrEqual(0.15);
  });

  it('packs finite 8-float GPU instancing entries (0 NaN/Inf) and renders safely on mock Canvas2D', () => {
    const pool = new ParticlePoolSoA(1);
    const summary: AtmosphericVfxFrameSummary = {
      activeCount: 0,
      capacity: 300,
      deflectedCount: 0,
      godRayIntensity: 0,
      mistOpacity: 0,
      lightningFlash: 0,
      weatherKind: 'none',
    };

    evaluateAtmosphericVfxAtTime(
      pool,
      {
        timeSec: 1.5,
        weather: 'rain',
        intensity: 0.9,
        windX: -0.25,
        timeOfDay: 'sunset',
        lightningAtSec: 1.48,
      },
      summary
    );

    // Corrupt one slot with NaN/Infinity to verify sanitizer guarantees 0 NaN/Inf
    if (pool.activeCount > 0) {
      pool.x[0] = Number.NaN;
      pool.vy[0] = Number.POSITIVE_INFINITY;
    }

    const packed = packParticlePoolForGpu(pool);
    expect(VFX_GPU_STRIDE_FLOATS).toBe(8);
    expect(packed.length).toBe(pool.activeCount * 8);
    for (let i = 0; i < packed.length; i++) {
      expect(Number.isFinite(packed[i])).toBe(true);
    }

    // Re-evaluate clean state and render across all 5 weather modes on mock Canvas2D
    const canvas = new MockCanvasElement(640, 360);
    const ctx = canvas.ctx2d as unknown as CanvasRenderingContext2D;
    for (const weather of ['none', 'rain', 'wind-leaves', 'fireflies', 'snow'] as const) {
      const sum = evaluateAtmosphericVfxAtTime(pool, {
        timeSec: 2.2,
        weather,
        intensity: 0.8,
        timeOfDay: 'sunset',
        lightningAtSec: 2.18,
      });
      expect(() => {
        renderAtmosphericVfxCanvas2D(ctx, pool, sum, 640, 360, 'sunset');
      }).not.toThrow();
    }
    expect(canvas.ctx2d.counts.save).toBe(canvas.ctx2d.counts.restore);
    expect(canvas.ctx2d.counts.fill + canvas.ctx2d.counts.stroke + canvas.ctx2d.counts.fillRect).toBeGreaterThan(0);
  });
});

// ===========================================================================
// 4. cinemaCameraPhysics & cameraEngine (12 Modes & 8 prevTransitionTex Transitions)
// ===========================================================================

describe('Phase 5 Gate G5 — 4. cinemaCameraPhysics & cameraEngine (12 Modes & 8 Transitions)', () => {
  const EXPECTED_TRANSITIONS: readonly FilmTransitionKind[] = [
    'cut',
    'dissolve',
    'whip_pan',
    'iris_wipe',
    'slide_wipe',
    'flash_impact',
    'match_cut',
    'dip_to_black',
  ];

  it('defines all 12 ShotGrammarId modes with distinct framing/focal/DoF specs and finite critically-damped physics even under NaN/extreme dtSec', () => {
    expect(CINEMA_CAMERA_MODE_IDS).toHaveLength(12);
    expect(new Set(CINEMA_CAMERA_MODE_IDS).size).toBe(12);

    // Verify framing helper mappings
    expect(mapFramingToShotGrammar('wide')).toBe('ws');
    expect(mapFramingToShotGrammar('medium')).toBe('ms');
    expect(mapFramingToShotGrammar('closeup')).toBe('cu');
    expect(mapFramingToShotGrammar('low-angle')).toBe('low-angle');

    const fingerprints = new Set<string>();
    for (const modeId of CINEMA_CAMERA_MODE_IDS) {
      const spec = getCinemaCameraModeSpec(modeId);
      expect(spec.id).toBe(modeId);
      expect(CINEMA_CAMERA_MODES[modeId]).toBe(spec);
      expect(spec.baseZoom).toBeGreaterThanOrEqual(MIN_CAMERA_ZOOM);
      expect(spec.baseZoom).toBeLessThanOrEqual(MAX_CAMERA_ZOOM);
      expect(spec.focalLengthMm).toBeGreaterThanOrEqual(18);
      expect(spec.apertureFStop).toBeGreaterThan(1.0);
      expect(spec.dofStrength).toBeGreaterThan(0);
      expect(spec.dofStrength).toBeLessThanOrEqual(1);

      fingerprints.add(
        `${spec.baseZoom}|${spec.focalLengthMm}|${spec.dofStrength}|${spec.targetOffsetX}|${spec.targetOffsetY}|${spec.dutchTiltDeg}`
      );

      // Step physics + deterministic evaluation
      let state = createCinemaCameraState({ mode: modeId, trauma: 0.6 });
      state = stepCinemaCameraPhysics(state, 1 / 60, {
        mode: modeId,
        targets: [
          { x: 0.18, y: -0.04, vx: 0.25, vy: 0, depth: 3.2 },
          { x: -0.25, y: 0.02, vx: -0.1, vy: 0, depth: 3.8 },
        ],
        traumaImpulse: 0.2,
      });

      // Adversarial NaN / extreme dtSec resilience
      const extremeDts = [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -10, 1000];
      for (const badDt of extremeDts) {
        const next = stepCinemaCameraPhysics(state, badDt, {
          mode: modeId,
          targetX: Number.NaN,
          targetZoom: Number.POSITIVE_INFINITY,
          targetTiltDeg: Number.NaN,
        });
        expect(Number.isFinite(next.x)).toBe(true);
        expect(Number.isFinite(next.y)).toBe(true);
        expect(Number.isFinite(next.zoom)).toBe(true);
        expect(Number.isFinite(next.tiltDeg)).toBe(true);
        expect(Number.isFinite(next.focusDist)).toBe(true);
        expect(Number.isFinite(next.renderX)).toBe(true);
        expect(Number.isFinite(next.renderY)).toBe(true);
        expect(Number.isFinite(next.renderZoom)).toBe(true);
        expect(Number.isFinite(next.renderTiltDeg)).toBe(true);
        expect(Number.isFinite(next.dofBlurPx)).toBe(true);
        expect(next.renderZoom).toBeGreaterThanOrEqual(MIN_CAMERA_ZOOM);
        expect(next.renderZoom).toBeLessThanOrEqual(MAX_CAMERA_ZOOM);
        expect(next.renderTiltDeg).toBeGreaterThanOrEqual(MIN_CAMERA_TILT_DEG);
        expect(next.renderTiltDeg).toBeLessThanOrEqual(MAX_CAMERA_TILT_DEG);
        expect(next.renderX).toBeGreaterThanOrEqual(MIN_CAMERA_PAN);
        expect(next.renderX).toBeLessThanOrEqual(MAX_CAMERA_PAN);
      }

      // Deterministic cold-scrub parity
      const detA = evaluateCinemaCameraDeterministic(2.4, { mode: modeId, targetX: 0.2, seed: 7 });
      const detB = evaluateCinemaCameraDeterministic(2.4, { mode: modeId, targetX: 0.2, seed: 7 });
      expect(detA).toEqual(detB);
    }

    // All 12 modes must have distinct optical/framing signatures
    expect(fingerprints.size).toBe(12);
    expect(CINEMA_CAMERA_MODES['dutch-tilt'].dutchTiltDeg).not.toBe(0);
    expect(CINEMA_CAMERA_MODES.ecu.baseZoom).toBeGreaterThan(CINEMA_CAMERA_MODES.ews.baseZoom);
    expect(CINEMA_CAMERA_MODES.ecu.dofStrength).toBeGreaterThan(CINEMA_CAMERA_MODES.ews.dofStrength);
  });

  it('evaluates evaluateCinematicCameraSample with optical metadata and preserves legacy evaluateCameraAtFrame', () => {
    for (const modeId of CINEMA_CAMERA_MODE_IDS) {
      const sample = evaluateCinematicCameraSample(modeId as ShotGrammarId, 1.25, 1280, 720, {
        targetX: 0.12,
        targetY: -0.05,
        trauma: 0.4,
        handheld: true,
      });
      expect(Number.isFinite(sample.zoom)).toBe(true);
      expect(sample.panX).toBeGreaterThanOrEqual(-0.5);
      expect(sample.panX).toBeLessThanOrEqual(0.5);
      expect(sample.panY).toBeGreaterThanOrEqual(-0.5);
      expect(sample.panY).toBeLessThanOrEqual(0.5);
      expect(Number.isFinite(sample.tiltDeg)).toBe(true);
      expect(Number.isFinite(sample.shakeX)).toBe(true);
      expect(Number.isFinite(sample.shakeY)).toBe(true);
      expect(sample.dofBlurPx).toBeGreaterThanOrEqual(0);
      expect(sample.focalLengthMm).toBe(CINEMA_CAMERA_MODES[modeId].focalLengthMm);
      expect(sample.parallaxGain).toBe(CINEMA_CAMERA_MODES[modeId].parallaxGain);
    }

    // Legacy evaluateCameraAtFrame keyframe interpolation + 4-frame decaying shake
    const keyframes: CameraKeyframe[] = [
      { frame: 0, zoom: 1.0, panX: -0.2, panY: 0, tiltDeg: 0 },
      { frame: 10, zoom: 2.0, panX: 0.2, panY: 0.1, tiltDeg: 6 },
    ];
    const frames: CelFrame[] = Array.from({ length: 12 }, (_, idx) => ({
      id: `f-${idx}`,
      hold: 1,
      layers: [],
      cameraShake: idx === 5 ? 1.0 : 0,
    }));

    const atStart = evaluateCameraAtFrame(keyframes, frames, 0, 1280, 720);
    expect(atStart.zoom).toBeCloseTo(1.0, 5);
    expect(atStart.panX).toBeCloseTo(-0.2, 5);
    expect(atStart.shakeX).toBe(0);

    const atMid = evaluateCameraAtFrame(keyframes, frames, 5, 1280, 720);
    expect(atMid.zoom).toBeCloseTo(1.5, 5);
    expect(atMid.panX).toBeCloseTo(0, 5);
    expect(atMid.tiltDeg).toBeCloseTo(3, 5);
    expect(Math.hypot(atMid.shakeX, atMid.shakeY)).toBeGreaterThan(0);

    const afterDecay = evaluateCameraAtFrame(keyframes, frames, 10, 1280, 720);
    expect(afterDecay.zoom).toBeCloseTo(2.0, 5);
    expect(afterDecay.shakeX).toBe(0);
    expect(afterDecay.shakeY).toBe(0);
  });

  it('supports all 8 prevTransitionTex transitions with 16-float uniform packing (0 NaN/Inf) and Canvas2D rendering', () => {
    expect(CINEMA_TRANSITION_KINDS).toHaveLength(8);
    expect(CINEMA_TRANSITION_KINDS).toEqual(EXPECTED_TRANSITIONS);
    expect(TRANSITION_UNIFORM_FLOATS).toBe(16);

    const prevCanvas = new MockCanvasElement(320, 180) as unknown as HTMLCanvasElement;
    const currCanvas = new MockCanvasElement(320, 180) as unknown as HTMLCanvasElement;
    const outCanvas = new MockCanvasElement(320, 180);
    const outCtx = outCanvas.ctx2d as unknown as CanvasRenderingContext2D;
    const reusableBuf = new Float32Array(16);

    for (let kindIdx = 0; kindIdx < CINEMA_TRANSITION_KINDS.length; kindIdx++) {
      const kind = CINEMA_TRANSITION_KINDS[kindIdx];
      for (const progress of [0, 0.25, 0.5, 0.75, 1.0]) {
        const state = evaluateCameraTransition(kind, progress, {
          direction: 'left',
          irisCenterX: 0.5,
          irisCenterY: 0.45,
        });
        expect(state.kind).toBe(kind);
        expect(state.progress).toBeCloseTo(progress, 5);

        const packed = packTransitionUniforms(state, reusableBuf);
        expect(packed).toBe(reusableBuf);
        expect(packed.length).toBe(16);
        expect(packed[0]).toBe(kindIdx);
        for (let i = 0; i < packed.length; i++) {
          expect(Number.isFinite(packed[i])).toBe(true);
        }

        expect(() => {
          renderCameraTransitionCanvas2D(outCtx, prevCanvas, currCanvas, 320, 180, state);
        }).not.toThrow();
      }
    }

    // Key transition-specific invariants at mid-transition
    expect(evaluateCameraTransition('whip_pan', 0.5).whipBlurPx).toBeGreaterThan(10);
    expect(evaluateCameraTransition('iris_wipe', 0.5).irisRadiusNorm).toBeCloseTo(0, 5);
    expect(evaluateCameraTransition('flash_impact', 0.5).flashWhiteAlpha).toBeCloseTo(1, 5);
    expect(evaluateCameraTransition('dip_to_black', 0.5).dipBlackAlpha).toBeCloseTo(1, 5);
    expect(evaluateCameraTransition('match_cut', 0.5).matchZoomScale).toBeGreaterThan(1.0);
    expect(evaluateCameraTransition('slide_wipe', 0.5).slideEdgeNorm).toBeCloseTo(0.5, 5);

    // Unknown transition kind safely falls back (never undefined or NaN)
    const fallbackState = evaluateCameraTransition(
      'unknown_kind' as unknown as FilmTransitionKind,
      0.5
    );
    expect(fallbackState).toBeDefined();
    expect(Number.isFinite(fallbackState.progress)).toBe(true);
    expect(Number.isFinite(fallbackState.easedProgress)).toBe(true);
    const fallbackUniforms = packTransitionUniforms(fallbackState);
    expect(fallbackUniforms.length).toBe(16);
    for (let i = 0; i < fallbackUniforms.length; i++) {
      expect(Number.isFinite(fallbackUniforms[i])).toBe(true);
    }
    expect(() => {
      renderCameraTransitionCanvas2D(outCtx, prevCanvas, currCanvas, 320, 180, fallbackState);
    }).not.toThrow();

    expect(outCanvas.ctx2d.counts.drawImage).toBeGreaterThan(0);
    expect(outCanvas.ctx2d.counts.save).toBe(outCanvas.ctx2d.counts.restore);
  });
});

// ===========================================================================
// 5. End-to-End film25dEngine Integration
// ===========================================================================

describe('Phase 5 Gate G5 — 5. End-to-End film25dEngine Integration', () => {
  it('populates styleDnaWorldMode, worldVramUsedBytes <= worldVramBudgetBytes, vfxActiveParticles <= vfxParticleCap, and valid 16-float transition uniforms', () => {
    const env = installMockDomCanvasEnv();
    try {
      const heroCanvas = env.createCanvas(120, 160, makeHeroPixels(120, 160));
      const mainCanvas = env.createCanvas(640, 360);
      const mainCtx = mainCanvas.ctx2d as unknown as CanvasRenderingContext2D;

      const graph: FilmProjectGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const shot: FilmShot = graph.shots[0];
      const vramGovernor = createWorldVramGovernor(2);

      // Mode A (harmonized)
      const telA = render25DFilmFrame(mainCtx, graph, shot, 0.6, 640, 360, {
        actorSource: heroCanvas as unknown as HTMLCanvasElement,
        forceCpuRaster: true,
        styleDnaWorldMode: 'mode-a-harmonized',
        vramGovernor,
      });

      expect(telA.styleDnaWorldMode).toBe('mode-a-harmonized');
      expect(telA.worldVramUsedBytes).toBeDefined();
      expect(telA.worldVramBudgetBytes).toBeDefined();
      expect(telA.worldVramUsedBytes!).toBeGreaterThan(0);
      expect(telA.worldVramUsedBytes!).toBeLessThanOrEqual(telA.worldVramBudgetBytes!);
      expect(telA.vfxActiveParticles).toBeDefined();
      expect(telA.vfxParticleCap).toBeDefined();
      expect(telA.vfxActiveParticles!).toBeGreaterThanOrEqual(0);
      expect(telA.vfxActiveParticles!).toBeLessThanOrEqual(telA.vfxParticleCap!);
      expect(telA.sceneOptics).toBeDefined();

      // Mode B (Gumball mixed-media contrast)
      const telB = render25DFilmFrame(mainCtx, graph, shot, 1.1, 640, 360, {
        actorSource: heroCanvas as unknown as HTMLCanvasElement,
        forceCpuRaster: true,
        styleDnaWorldMode: 'mode-b-gumball-contrast',
        vramGovernor,
      });
      expect(telB.styleDnaWorldMode).toBe('mode-b-gumball-contrast');
      expect(telB.worldVramBudgetBytes).toBe(128 * MIB);
      expect(telB.worldVramUsedBytes!).toBeLessThanOrEqual(telB.worldVramBudgetBytes!);
      expect(telB.vfxActiveParticles!).toBeLessThanOrEqual(telB.vfxParticleCap!);

      // Switching across multiple world.setId values must not leak permanent pins and must respect caller Tier-2 budget
      const worldSetsToCycle: readonly WorldSetId[] = [
        'rainy-alley',
        'golden-hill',
        'moonlit-forest',
        'cosmic-nebula',
      ];
      for (const setId of worldSetsToCycle) {
        const setGraph: FilmProjectGraph = {
          ...graph,
          world: { ...graph.world, setId },
        };
        const setTel = render25DFilmFrame(mainCtx, setGraph, shot, 0.5, 640, 360, {
          actorSource: heroCanvas as unknown as HTMLCanvasElement,
          forceCpuRaster: true,
          vramGovernor,
        });
        const snap = vramGovernor.getSnapshot();
        expect(snap.pinnedSetIds.length).toBeLessThanOrEqual(1);
        expect(snap.budgetBytes).toBe(128 * MIB);
        expect(setTel.worldVramBudgetBytes).toBe(128 * MIB);
        expect(setTel.worldVramUsedBytes!).toBeLessThanOrEqual(setTel.worldVramBudgetBytes!);
      }

      // getActiveFilmTransitionUniforms returns valid 16-float buffers for all 8 transitions
      for (let idx = 0; idx < CINEMA_TRANSITION_KINDS.length; idx++) {
        const kind = CINEMA_TRANSITION_KINDS[idx];
        const buf = getActiveFilmTransitionUniforms(kind, 0.35);
        expect(buf).toBeInstanceOf(Float32Array);
        expect(buf.length).toBe(16);
        expect(buf[0]).toBe(idx);
        for (let i = 0; i < buf.length; i++) {
          expect(Number.isFinite(buf[i])).toBe(true);
        }
      }
    } finally {
      env.restore();
    }
  }, 15_000);

  it('executes multi-shot transitions cleanly in render25DFilmFrameAtGlobalTime across all 8 FilmTransitionKinds and handles globalSec = NaN safely', () => {
    const env = installMockDomCanvasEnv();
    try {
      const heroCanvas = env.createCanvas(120, 160, makeHeroPixels(120, 160));
      const mainCanvas = env.createCanvas(640, 360);
      const mainCtx = mainCanvas.ctx2d as unknown as CanvasRenderingContext2D;
      const vramGovernor = createWorldVramGovernor(2);

      const baseGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[1].prompt);
      const allEightTransitions: readonly FilmTransitionKind[] = [
        'cut',
        'dissolve',
        'whip_pan',
        'iris_wipe',
        'slide_wipe',
        'flash_impact',
        'match_cut',
        'dip_to_black',
      ];

      // Build a 9-shot timeline: shot 0 is anchor, shots 1..8 exercise all 8 FilmTransitionKinds
      const templateShot0 = baseGraph.shots[0];
      const templateShot1 = baseGraph.shots[1] ?? templateShot0;
      const templateShot2 = baseGraph.shots[2] ?? templateShot1;
      const templates = [templateShot0, templateShot1, templateShot2];

      const shots: FilmShot[] = [
        { ...templateShot0, id: 'p5-shot-0', durationSec: 2.0, transition: 'cut' },
        ...allEightTransitions.map((transition, idx) => ({
          ...templates[(idx + 1) % templates.length],
          id: `p5-shot-${idx + 1}-${transition}`,
          durationSec: 2.0,
          transition,
        })),
      ];

      const multiShotGraph: FilmProjectGraph = {
        ...baseGraph,
        shots,
      };

      // Sample inside the 0.45s transition window (localSec = 0.2s) for shots 1..8
      for (let shotIdx = 1; shotIdx <= allEightTransitions.length; shotIdx++) {
        const globalSec = shotIdx * 2.0 + 0.2;
        const drawsBefore = mainCanvas.ctx2d.counts.drawImage;

        const res = render25DFilmFrameAtGlobalTime(
          mainCtx,
          multiShotGraph,
          globalSec,
          640,
          360,
          {
            actorSource: heroCanvas as unknown as HTMLCanvasElement,
            forceCpuRaster: true,
            vramGovernor,
          }
        );

        expect(res.shotIndex).toBe(shotIdx);
        expect(res.localSec).toBeCloseTo(0.2, 3);
        expect(res.totalDuration).toBeCloseTo(18.0, 3);
        expect(res.worldVramUsedBytes!).toBeLessThanOrEqual(res.worldVramBudgetBytes!);
        expect(res.vfxActiveParticles!).toBeLessThanOrEqual(res.vfxParticleCap!);
        expect(mainCanvas.ctx2d.counts.drawImage).toBeGreaterThan(drawsBefore);
      }

      // globalSec = NaN must not throw or emit NaN telemetry
      let nanRes: ReturnType<typeof render25DFilmFrameAtGlobalTime> | undefined;
      expect(() => {
        nanRes = render25DFilmFrameAtGlobalTime(
          mainCtx,
          multiShotGraph,
          Number.NaN,
          640,
          360,
          {
            actorSource: heroCanvas as unknown as HTMLCanvasElement,
            forceCpuRaster: true,
            vramGovernor,
          }
        );
      }).not.toThrow();

      expect(nanRes).toBeDefined();
      expect(Number.isFinite(nanRes!.shotIndex)).toBe(true);
      expect(Number.isFinite(nanRes!.localSec)).toBe(true);
      expect(Number.isFinite(nanRes!.totalDuration)).toBe(true);
      expect(Number.isFinite(nanRes!.lightningFlash)).toBe(true);
      expect(Number.isFinite(nanRes!.worldVramUsedBytes!)).toBe(true);
      expect(Number.isFinite(nanRes!.worldVramBudgetBytes!)).toBe(true);
      expect(Number.isFinite(nanRes!.vfxActiveParticles!)).toBe(true);
      expect(Number.isFinite(nanRes!.vfxParticleCap!)).toBe(true);
      expect(Number.isFinite(nanRes!.pose.groundX)).toBe(true);
      expect(Number.isFinite(nanRes!.pose.groundY)).toBe(true);
      expect(Number.isFinite(nanRes!.pose.depthScale)).toBe(true);
    } finally {
      env.restore();
    }
  }, 15_000);
});

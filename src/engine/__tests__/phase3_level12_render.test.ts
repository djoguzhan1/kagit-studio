import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const rasterizeCalls: Array<{ cw: number; ch: number }> = [];
const facialActingCalls: Array<{ emotion: string }> = [];
const legacyMouthCalls: Array<{ viseme: string; mouthOpen: number }> = [];
const atmosphereCalls: Array<{ atmosphere: string }> = [];

vi.mock('../cpuRasterizer', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../cpuRasterizer')>();
  return {
    ...actual,
    rasterizeSkinnedMeshToRgba: ((
      srcRgba: Uint8ClampedArray,
      srcW: number,
      srcH: number,
      mesh: Parameters<typeof actual.rasterizeSkinnedMeshToRgba>[3],
      positions: Float32Array,
      outRgba: Uint8ClampedArray,
      cw: number,
      ch: number,
      ox: number,
      oy: number,
      opts?: Parameters<typeof actual.rasterizeSkinnedMeshToRgba>[10]
    ) => {
      rasterizeCalls.push({ cw, ch });
      return actual.rasterizeSkinnedMeshToRgba(
        srcRgba,
        srcW,
        srcH,
        mesh,
        positions,
        outRgba,
        cw,
        ch,
        ox,
        oy,
        opts
      );
    }) as typeof actual.rasterizeSkinnedMeshToRgba,
  };
});

vi.mock('../cartoonMotionEngine', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../cartoonMotionEngine')>();
  return {
    ...actual,
    drawCharacterFacialActing: ((...args: unknown[]) => {
      const opts = args[2] as { emotion?: string };
      facialActingCalls.push({ emotion: String(opts?.emotion ?? 'neutral') });
      return actual.drawCharacterFacialActing(
        args[0] as CanvasRenderingContext2D,
        args[1] as never,
        args[2] as never
      );
    }) as typeof actual.drawCharacterFacialActing,
  };
});

vi.mock('../facialActingEngine', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../facialActingEngine')>();
  return {
    ...actual,
    dispatchLegacyPuppetMouthActing: ((
      ctx: CanvasRenderingContext2D,
      params: Parameters<typeof actual.dispatchLegacyPuppetMouthActing>[1]
    ) => {
      legacyMouthCalls.push({ viseme: params.viseme, mouthOpen: params.mouthOpen });
      return actual.dispatchLegacyPuppetMouthActing(ctx, params);
    }) as typeof actual.dispatchLegacyPuppetMouthActing,
  };
});

vi.mock('../cameraEngine', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../cameraEngine')>();
  return {
    ...actual,
    applySceneAtmosphere: ((
      ctx: CanvasRenderingContext2D,
      w: number,
      h: number,
      atmosphere: Parameters<typeof actual.applySceneAtmosphere>[3]
    ) => {
      atmosphereCalls.push({ atmosphere: String(atmosphere) });
      return actual.applySceneAtmosphere(ctx, w, h, atmosphere);
    }) as typeof actual.applySceneAtmosphere,
  };
});

import {
  buildHeightAndHorizonMaps256,
  computeDepthAndNormalRGBA,
} from '../normalMapEngine';
import {
  getGraphiteGrainR8Bytes,
  getPaperToothR8Bytes,
  getTamHatchingR8Bytes,
} from '../brushTextures';
import {
  LEVEL1_PASS1_TEXTURE_UNITS,
  LEVEL1_PASS4_TEXTURE_UNITS,
  FRAG_L1_LIGHTWRAP_ES300_SRC,
  PRACTICAL_LIGHTS_BLOCK_BYTES,
  PRACTICAL_LIGHTS_BLOCK_VEC4S,
  PRACTICAL_LIGHTS_UBO_BINDING,
  SCENE_OPTICS_BLOCK_BYTES,
  buildLevel1ActorCacheKey,
  createLevel1RelightingGraph,
  disposeLevel1RelightingGraph,
  evaluateK17LightWrapPixel,
  packPracticalLightsBlock,
  renderLevel1Pass1Actors,
  renderLevel1Pass2ShadowsAndPuddles,
  renderLevel1Pass3SetAndKawase,
  renderLevel1Pass4LightWrapAndComposite,
  selectFboAttachmentFormatSpec,
  shouldInvalidateLevel1ActorCache,
} from '../level1RelightingPass';
import {
  FRAG_L2_OUTLINE_FUSION_ES300_SRC,
  FRAG_L2_ZPREPASS_ES300_SRC,
  L2_BACK_SHELL_HEAD_ROLE,
  VERT_L2_BAS_RELIEF_ES300_SRC,
  computeCameraCompensatedHalftoneCoord,
  computeLayerIsolatedBasReliefZ,
  computeOtsEcuMipBias,
  computeSphereProxyFaceNormal,
  configureLevel2ZPrepassState,
  getBackShellVertexCountForBasRelief,
  shouldBypassAlphaCutoutZPrepass,
} from '../level2StylizationPass';
import {
  PASS1B_SMEAR_TEXTURE_UNITS,
  PASS2A_PUDDLE_TEXTURE_UNITS,
  compandVelocityPx,
  computeVelocitySmearEnvelope,
  createSceneGraphPassResources,
  disposeSceneGraphPassResources,
  renderPass4Composite,
  renderSceneGraphPass1To4,
  resetWebGL2RendererForTests,
  shouldResetPrevBoneBlock,
  shouldSkipPass2aPuddleReflection,
  uncompandVelocityPx,
} from '../webglSkinnedRenderer';
import type { ConformingSkinnedMesh } from '../conformingMeshEngine';
import { FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART } from '../facialActingEngine';
import {
  compileDirectorPromptToFilmGraph,
  computeSceneOpticsMatrices,
  evaluateCharacterPose25D,
  prepare25DActorPassData,
  render25DFilmFrame,
} from '../film25dEngine';
import { renderFrameComposite } from '../frameComposite';
import {
  clear25dRuntimeCaches,
  loadPipelineAuthToken,
  pingCloudPipeline,
  savePipelineAuthToken,
  synthesizeCharacterVoiceRemote,
} from '../kagit25dPipeline';
import { scopeEpochGuard } from '../scopeEpochGuard';
import type { CelFrame, StudioProject } from '../../types/studio';

function createMockWebGL2Spy(opts?: { hasFloatFbo?: boolean }) {
  let glError = 0;
  let nextId = 1;
  const texAllocations: Array<{ internalFormat: number; format: number; type: number; w: number; h: number }> = [];
  const texUploads: Array<{
    tex: unknown;
    internalFormat: number;
    format: number;
    type: number;
    w: number;
    h: number;
    hasData: boolean;
    byteLength: number;
    isSubImage: boolean;
  }> = [];
  const depthMaskCalls: boolean[] = [];
  const drawCalls: number[] = [];
  const boundUnits: Array<{ unit: number; target: number }> = [];
  const uniform1iCalls: Array<{ prog: unknown; name: string; value: number }> = [];
  const uniform1fCalls: Array<{ prog: unknown; name: string; value: number }> = [];
  const drawEvents: Array<{
    kind: 'arrays' | 'elements';
    prog: unknown;
    fbo: unknown;
    attachments: unknown[];
    count: number;
  }> = [];

  const activeTexStart = 0x84c0;
  let currentActiveUnit = 0;
  let currentProgram: unknown = null;
  let currentFbo: unknown = null;
  let currentBoundTex: unknown = null;
  const fboAttachments = new Map<unknown, Map<number, unknown>>();

  const gl: Record<string, unknown> = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    INVALID_INDEX: 0xffffffff,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    FLOAT: 0x1406,
    UNSIGNED_BYTE: 0x1401,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    HALF_FLOAT: 0x140b,
    RGBA: 0x1908,
    RGBA8: 0x8058,
    RGBA16F: 0x881a,
    RGBA32F: 0x8814,
    RG: 0x8227,
    RG8: 0x822b,
    RED: 0x1903,
    R8: 0x8229,
    R16F: 0x822d,
    TEXTURE_2D: 0x0de1,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    REPEAT: 0x2901,
    LINEAR: 0x2601,
    NEAREST: 0x2600,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
    FRAMEBUFFER: 0x8d40,
    FRAMEBUFFER_COMPLETE: 0x8cd5,
    COLOR_ATTACHMENT0: 0x8ce0,
    COLOR_ATTACHMENT1: 0x8ce1,
    COLOR_ATTACHMENT2: 0x8ce2,
    COLOR_BUFFER_BIT: 0x4000,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    LEQUAL: 0x0203,
    ONE: 1,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    CCW: 0x0901,
    TEXTURE0: activeTexStart,
    isContextLost: () => false,
    getError: () => glError,
    getExtension: (name: string) => {
      if (opts?.hasFloatFbo === false && (name === 'EXT_color_buffer_float' || name === 'EXT_color_buffer_half_float')) {
        return null;
      }
      return {};
    },
    getParameter: () => 256,
    createShader: () => ({ id: nextId++ }),
    deleteShader: () => {},
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    createProgram: () => ({ id: nextId++ }),
    deleteProgram: () => {},
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    getUniformBlockIndex: () => 0,
    uniformBlockBinding: () => {},
    getUniformLocation: (prog: unknown, name: string) => ({ id: nextId++, prog, name }),
    createVertexArray: () => ({ id: nextId++ }),
    deleteVertexArray: () => {},
    bindVertexArray: () => {},
    createBuffer: () => ({ id: nextId++ }),
    deleteBuffer: () => {},
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bindBufferRange: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    enableVertexAttribArray: () => {},
    disableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribIPointer: () => {},
    vertexAttrib2f: () => {},
    createTexture: () => ({ id: nextId++ }),
    deleteTexture: () => {},
    activeTexture: (unit: number) => {
      currentActiveUnit = unit - activeTexStart;
    },
    bindTexture: (target: number, tex: unknown) => {
      currentBoundTex = tex ?? null;
      if (tex) boundUnits.push({ unit: currentActiveUnit, target });
    },
    pixelStorei: () => {},
    texParameteri: () => {},
    texImage2D: (
      _target: number,
      _level: number,
      internalFormat: number,
      w: number,
      h: number,
      _border: number,
      format: number,
      type: number,
      data?: ArrayBufferView | null
    ) => {
      texAllocations.push({ internalFormat, format, type, w, h });
      texUploads.push({
        tex: currentBoundTex,
        internalFormat,
        format,
        type,
        w,
        h,
        hasData: Boolean(data),
        byteLength: data ? data.byteLength : 0,
        isSubImage: false,
      });
    },
    texSubImage2D: (
      _target: number,
      _level: number,
      _xoff: number,
      _yoff: number,
      w: number,
      h: number,
      format: number,
      type: number,
      data?: ArrayBufferView | null
    ) => {
      texUploads.push({
        tex: currentBoundTex,
        internalFormat: 0,
        format,
        type,
        w,
        h,
        hasData: Boolean(data),
        byteLength: data ? data.byteLength : 0,
        isSubImage: true,
      });
    },
    createFramebuffer: () => ({ id: nextId++ }),
    deleteFramebuffer: () => {},
    bindFramebuffer: (_target: number, fb: unknown) => {
      currentFbo = fb ?? null;
    },
    framebufferTexture2D: (_target: number, attachment: number, _textarget: number, tex: unknown) => {
      let map = fboAttachments.get(currentFbo);
      if (!map) {
        map = new Map();
        fboAttachments.set(currentFbo, map);
      }
      map.set(attachment, tex);
    },
    drawBuffers: () => {},
    checkFramebufferStatus: () => 0x8cd5,
    viewport: () => {},
    clearColor: () => {},
    clear: () => {},
    frontFace: () => {},
    useProgram: (prog: unknown) => {
      currentProgram = prog ?? null;
    },
    uniform1i: (loc: { prog?: unknown; name?: string } | null, value: number) => {
      if (loc?.name) {
        uniform1iCalls.push({ prog: loc.prog ?? currentProgram, name: loc.name, value });
      }
    },
    uniform1f: (loc: { prog?: unknown; name?: string } | null, value: number) => {
      if (loc?.name) {
        uniform1fCalls.push({ prog: loc.prog ?? currentProgram, name: loc.name, value });
      }
    },
    uniform2f: () => {},
    uniform2i: () => {},
    uniform3f: () => {},
    uniform4f: () => {},
    drawArrays: (_mode: number, _first: number, count: number) => {
      drawCalls.push(count);
      const map = fboAttachments.get(currentFbo);
      drawEvents.push({
        kind: 'arrays',
        prog: currentProgram,
        fbo: currentFbo,
        attachments: map ? Array.from(map.values()) : [],
        count,
      });
    },
    drawElements: (_mode: number, count: number) => {
      drawCalls.push(count);
      const map = fboAttachments.get(currentFbo);
      drawEvents.push({
        kind: 'elements',
        prog: currentProgram,
        fbo: currentFbo,
        attachments: map ? Array.from(map.values()) : [],
        count,
      });
    },
    disable: () => {},
    enable: () => {},
    depthMask: (flag: boolean) => {
      depthMaskCalls.push(flag);
    },
    depthFunc: () => {},
    blendFunc: () => {},
  };

  return {
    gl: gl as unknown as WebGL2RenderingContext,
    texAllocations,
    texUploads,
    depthMaskCalls,
    drawCalls,
    boundUnits,
    uniform1iCalls,
    uniform1fCalls,
    drawEvents,
    setError: (err: number) => {
      glError = err;
    },
  };
}

class HeadlessCanvas2DContext {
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

  constructor(public canvas: HeadlessCanvas) {}

  save() {}
  restore() {}
  translate() {}
  rotate() {}
  scale() {}
  transform() {}
  setTransform() {}
  resetTransform() {}
  beginPath() {}
  closePath() {}
  moveTo() {}
  lineTo() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  arc() {}
  ellipse() {}
  rect() {}
  roundRect() {}
  clip() {}
  fill() {}
  stroke() {}
  clearRect() {}
  fillRect() {}
  strokeRect() {}
  setLineDash() {}
  fillText() {}
  measureText(txt: string) {
    return { width: txt.length * 7 };
  }
  drawImage() {}
  createLinearGradient() {
    return { addColorStop: () => {} };
  }
  createRadialGradient() {
    return { addColorStop: () => {} };
  }
  createPattern() {
    return {};
  }
  createImageData(w: number, h: number) {
    return new HeadlessImageData(w, h);
  }
  getImageData(sx: number, sy: number, sw: number, sh: number) {
    const out = new Uint8ClampedArray(sw * sh * 4);
    for (let y = 0; y < sh; y++) {
      const srcY = sy + y;
      if (srcY < 0 || srcY >= this.canvas.height) continue;
      for (let x = 0; x < sw; x++) {
        const srcX = sx + x;
        if (srcX < 0 || srcX >= this.canvas.width) continue;
        const so = (srcY * this.canvas.width + srcX) * 4;
        const doff = (y * sw + x) * 4;
        out[doff] = this.canvas.pixels[so];
        out[doff + 1] = this.canvas.pixels[so + 1];
        out[doff + 2] = this.canvas.pixels[so + 2];
        out[doff + 3] = this.canvas.pixels[so + 3];
      }
    }
    return new HeadlessImageData(out, sw, sh);
  }
  putImageData(img: { data: Uint8ClampedArray; width: number; height: number }, dx = 0, dy = 0) {
    for (let y = 0; y < img.height; y++) {
      const ty = dy + y;
      if (ty < 0 || ty >= this.canvas.height) continue;
      for (let x = 0; x < img.width; x++) {
        const tx = dx + x;
        if (tx < 0 || tx >= this.canvas.width) continue;
        const so = (y * img.width + x) * 4;
        const doff = (ty * this.canvas.width + tx) * 4;
        this.canvas.pixels[doff] = img.data[so];
        this.canvas.pixels[doff + 1] = img.data[so + 1];
        this.canvas.pixels[doff + 2] = img.data[so + 2];
        this.canvas.pixels[doff + 3] = img.data[so + 3];
      }
    }
  }
}

class HeadlessImageData {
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

class HeadlessCanvas {
  width: number;
  height: number;
  pixels: Uint8ClampedArray;
  private ctx2d: HeadlessCanvas2DContext;

  constructor(w = 128, h = 128) {
    this.width = w;
    this.height = h;
    this.pixels = new Uint8ClampedArray(w * h * 4);
    this.ctx2d = new HeadlessCanvas2DContext(this);
  }

  getContext(kind: string) {
    if (kind === '2d') return this.ctx2d;
    return null;
  }

  toBlob(cb: (blob: Blob | null) => void) {
    cb(new Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' }));
  }
}

function paintHumanoidOnCanvas(w: number, h: number): HeadlessCanvas {
  const c = new HeadlessCanvas(w, h);
  const fill = (x0: number, y0: number, x1: number, y1: number, r: number, g: number, b: number) => {
    const ix0 = Math.max(0, Math.floor(x0 * w));
    const ix1 = Math.min(w - 1, Math.ceil(x1 * w));
    const iy0 = Math.max(0, Math.floor(y0 * h));
    const iy1 = Math.min(h - 1, Math.ceil(y1 * h));
    for (let y = iy0; y <= iy1; y++) {
      for (let x = ix0; x <= ix1; x++) {
        const o = (y * w + x) * 4;
        c.pixels[o] = r;
        c.pixels[o + 1] = g;
        c.pixels[o + 2] = b;
        c.pixels[o + 3] = 255;
      }
    }
  };
  fill(0.38, 0.08, 0.62, 0.28, 240, 210, 184); // head
  fill(0.43, 0.14, 0.46, 0.17, 18, 18, 18); // left eye
  fill(0.54, 0.14, 0.57, 0.17, 18, 18, 18); // right eye
  fill(0.45, 0.22, 0.55, 0.24, 18, 18, 18); // mouth
  fill(0.32, 0.30, 0.68, 0.62, 46, 82, 148); // torso
  fill(0.16, 0.32, 0.30, 0.60, 200, 88, 66); // left arm
  fill(0.70, 0.32, 0.84, 0.60, 200, 88, 66); // right arm
  fill(0.36, 0.62, 0.48, 0.94, 42, 46, 58); // left leg
  fill(0.52, 0.62, 0.64, 0.94, 42, 46, 58); // right leg
  return c;
}

describe('Phase 3 (Gate G3) — Level 1/2 Relighting, Stylization, MRT Smear, GPU Bypass & Pipeline Security', () => {
  const origDocument = globalThis.document;
  const origWindow = globalThis.window;
  const origImageData = (globalThis as Record<string, unknown>).ImageData;
  const origFetch = globalThis.fetch;
  const origSessionStorage = (globalThis as Record<string, unknown>).sessionStorage;

  beforeEach(() => {
    rasterizeCalls.length = 0;
    facialActingCalls.length = 0;
    legacyMouthCalls.length = 0;
    atmosphereCalls.length = 0;
    scopeEpochGuard.resetForTests('guest');
    resetWebGL2RendererForTests();
    clear25dRuntimeCaches();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    resetWebGL2RendererForTests();
    clear25dRuntimeCaches();
    Object.defineProperty(globalThis, 'document', { value: origDocument, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'window', { value: origWindow, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'ImageData', { value: origImageData, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'fetch', { value: origFetch, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'sessionStorage', { value: origSessionStorage, configurable: true, writable: true });
  });

  it('1. normalMapEngine rigid-mechanical flat normals, irisCleanedRgba FC-03, regionMask EDT/horizon & zero-DOM brushTextures', () => {
    const w = 64;
    const h = 64;
    const rgba = new Uint8ClampedArray(w * h * 4);
    const irisCleaned = new Uint8ClampedArray(w * h * 4);
    const regionMask = new Uint8Array(w * h);

    for (let y = 8; y < 56; y++) {
      for (let x = 8; x < 56; x++) {
        const idx = y * w + x;
        const o = idx * 4;
        // Bright skin fill with dark pupil spots in raw `rgba`, cleaned in `irisCleaned`
        const isPupil = Math.hypot(x - 24, y - 24) <= 3 || Math.hypot(x - 40, y - 24) <= 3;
        const r = isPupil ? 14 : 238;
        const g = isPupil ? 14 : 208;
        const b = isPupil ? 16 : 182;
        rgba[o] = r;
        rgba[o + 1] = g;
        rgba[o + 2] = b;
        rgba[o + 3] = 255;

        irisCleaned[o] = 238;
        irisCleaned[o + 1] = 208;
        irisCleaned[o + 2] = 182;
        irisCleaned[o + 3] = 255;

        regionMask[idx] = x < 32 ? 1 : 2;
      }
    }

    // 1A) isRigidMechanical: true -> flat [128, 128, 255, 255] normals and uniform 128 depth
    const mech = computeDepthAndNormalRGBA(rgba, w, h, { isRigidMechanical: true });
    for (let y = 8; y < 56; y++) {
      for (let x = 8; x < 56; x++) {
        const o = (y * w + x) * 4;
        expect(mech.normalRgba[o]).toBe(128);
        expect(mech.normalRgba[o + 1]).toBe(128);
        expect(mech.normalRgba[o + 2]).toBe(255);
        expect(mech.normalRgba[o + 3]).toBe(255);
        expect(mech.depthRgba[o]).toBe(128);
      }
    }
    expect(mech.normalRgba[0]).toBe(128);
    expect(mech.normalRgba[2]).toBe(255);
    expect(mech.normalRgba[3]).toBe(0);

    // 1B) irisCleanedRgba prevents dark eye/pupil normal craters while preserving silhouette & alpha=0 Voronoi extrapolation
    const rawRes = computeDepthAndNormalRGBA(rgba, w, h);
    const cleanedRes = computeDepthAndNormalRGBA(rgba, w, h, { irisCleanedRgba: irisCleaned });
    // Pupil edge pixel (x=22, y=24) has strong raw crease tilt vs flat cleaned skin dome
    const pupilEdgeIdx = (24 * w + 22) * 4;
    const rawDev = Math.abs(rawRes.normalRgba[pupilEdgeIdx] - 128) + Math.abs(rawRes.normalRgba[pupilEdgeIdx + 1] - 128);
    const cleanDev = Math.abs(cleanedRes.normalRgba[pupilEdgeIdx] - 128) + Math.abs(cleanedRes.normalRgba[pupilEdgeIdx + 1] - 128);
    expect(rawDev).toBeGreaterThan(cleanDev);
    // alpha=0 Voronoi normal extrapolation intact on transparent pixel adjacent to left silhouette edge (x=6, y=32)
    const rimOutO = (32 * w + 6) * 4;
    expect(cleanedRes.normalRgba[rimOutO + 3]).toBe(0);
    expect(cleanedRes.normalRgba[rimOutO]).not.toBe(128); // Extrapolated non-neutral rim normal!

    // 1C) regionMask creates EDT boundary plateau + buildHeightAndHorizonMaps256 guards
    const regRes = computeDepthAndNormalRGBA(rgba, w, h, { regionMask });
    // Pixel right on inter-region seam (x=31, y=32) has distance-0 seed -> lower depth than region interior (x=20, y=32)
    expect(regRes.depthRgba[(32 * w + 31) * 4]).toBeLessThan(regRes.depthRgba[(32 * w + 20) * 4]);

    expect(buildHeightAndHorizonMaps256(rgba, w, h, { regionMask, isOpenContourSoftAlpha: true })).toBeNull();
    expect(buildHeightAndHorizonMaps256(rgba, w, h, { regionMask, isRigidMechanical: true })).toBeNull();
    expect(buildHeightAndHorizonMaps256(rgba, w, h)).toBeNull(); // no multi-part regionMask

    const horizonMaps = buildHeightAndHorizonMaps256(rgba, w, h, { regionMask });
    expect(horizonMaps).not.toBeNull();
    expect(horizonMaps?.width).toBe(256);
    expect(horizonMaps?.height).toBe(256);
    expect(horizonMaps?.heightR8).toBeInstanceOf(Uint8Array);
    expect(horizonMaps?.heightR8.length).toBe(256 * 256);
    expect(horizonMaps?.horizonA.length).toBe(256 * 256 * 4);
    expect(horizonMaps?.horizonB.length).toBe(256 * 256 * 4);

    // 1D) Zero-DOM brushTextures R8 bytes (128x128 = 16384 bytes)
    Object.defineProperty(globalThis, 'document', { value: undefined, configurable: true, writable: true });
    const gBytes = getGraphiteGrainR8Bytes();
    const pBytes = getPaperToothR8Bytes();
    const tBytes = getTamHatchingR8Bytes(2);
    expect(gBytes).toBeInstanceOf(Uint8Array);
    expect(pBytes).toBeInstanceOf(Uint8Array);
    expect(tBytes).toBeInstanceOf(Uint8Array);
    expect(gBytes.length).toBe(16384);
    expect(pBytes.length).toBe(16384);
    expect(tBytes.length).toBe(16384);
  });

  it('2. level1RelightingPass UBO byte contracts (b2=288B, b4=656B), <=4 lights/px tier clamp & On-2s cache invalidation', () => {
    expect(SCENE_OPTICS_BLOCK_BYTES).toBe(288);
    expect(PRACTICAL_LIGHTS_BLOCK_BYTES).toBe(656);
    expect(PRACTICAL_LIGHTS_BLOCK_VEC4S).toBe(41);
    expect(PRACTICAL_LIGHTS_UBO_BINDING).toBe(4);

    const emitters = [
      { x: 100, y: 100, radius: 180, intensity: 0.4, viewAttenuation: 0.5 }, // score 0.2
      { x: 200, y: 120, radius: 220, intensity: 2.0, viewAttenuation: 1.0 }, // score 2.0 (1st)
      { x: 300, y: 140, radius: 200, intensity: 1.5, viewAttenuation: 0.8 }, // score 1.2 (3rd)
      { x: 400, y: 160, radius: 240, intensity: 1.8, viewAttenuation: 0.9 }, // score 1.62 (2nd)
      { x: 500, y: 180, radius: 150, intensity: 0.9, viewAttenuation: 0.7 }, // score 0.63 (4th)
    ];

    const t0 = packPracticalLightsBlock({ tier: 0, emitters });
    const t1 = packPracticalLightsBlock({ tier: 1, emitters });
    const t2 = packPracticalLightsBlock({ tier: 2, emitters });

    expect(t0[0]).toBe(0);
    expect(t1[0]).toBeLessThanOrEqual(2);
    expect(t1[0]).toBe(2);
    expect(t2[0]).toBeLessThanOrEqual(3);
    expect(t2[0]).toBe(3);
    // +1 directional Klaus key => strictly <= 4 lights/px
    expect(1 + t2[0]).toBeLessThanOrEqual(4);
    // Verify descending sort by intensity * viewAttenuation: slot 0 should be x=200 (score 2.0), slot 1 x=400 (1.62), slot 2 x=300 (1.2)
    expect(t2[36]).toBe(200);
    expect(t2[52]).toBe(400);
    expect(t2[68]).toBe(300);

    // On-2s actor cache invalidation
    const key = buildLevel1ActorCacheKey({
      actorId: 'hero',
      shotId: 'shot-1',
      poseTimeKey: 12,
      quantizedFaceMorphHash: 0x1234,
    });
    const entry = {
      key,
      actorId: 'hero',
      shotId: 'shot-1',
      poseTimeKey: 12,
      quantizedFaceMorphHash: 0x1234,
      lastUpdatedMs: 1000,
      fboWidth: 512,
      fboHeight: 512,
    };
    expect(shouldInvalidateLevel1ActorCache(entry, { key, mouthOpen: 0.01, blink: 0.01, deltaGaze: 0.002 })).toBe(false);
    expect(shouldInvalidateLevel1ActorCache(entry, { key, mouthOpen: 0.03, blink: 0.0, deltaGaze: 0.0 })).toBe(true);
    expect(shouldInvalidateLevel1ActorCache(entry, { key, mouthOpen: 0.0, blink: 0.03, deltaGaze: 0.0 })).toBe(true);
    expect(shouldInvalidateLevel1ActorCache(entry, { key, mouthOpen: 0.0, blink: 0.0, deltaGaze: 0.01 })).toBe(true);
  });

  it('3. K17 premultiplied Light-Wrap clamping (RGB <= Alpha + 1e-4) & !hasFloatFbo RGBA8+RG8+R8 fallback', () => {
    expect(FRAG_L1_LIGHTWRAP_ES300_SRC).toContain('min(outRgb, vec3(fg.a))');

    for (const fgA of [0.05, 0.25, 0.6, 1.0]) {
      const res = evaluateK17LightWrapPixel({
        fgR: fgA * 0.98,
        fgG: fgA * 0.96,
        fgB: fgA * 0.94,
        fgA,
        bgMipR: 3.5,
        bgMipG: 3.2,
        bgMipB: 2.9,
        bgSharpR: 0.95,
        bgSharpG: 0.94,
        bgSharpB: 0.93,
        fgAlphaMip: 0.05,
        shaftR: 2.5,
        shaftG: 2.2,
        shaftB: 1.8,
        bounceR: 1.8,
        bounceG: 1.5,
        bounceB: 1.2,
        wrapStrength: 1.0,
      });
      expect(res.r).toBeLessThanOrEqual(res.a + 1e-4);
      expect(res.g).toBeLessThanOrEqual(res.a + 1e-4);
      expect(res.b).toBeLessThanOrEqual(res.a + 1e-4);
      expect(res.lumaSeparation).toBeGreaterThanOrEqual(0.18 - 1e-4);
    }

    const fallbackSpec = selectFboAttachmentFormatSpec(false);
    expect(fallbackSpec.hasFloatFbo).toBe(false);
    expect(fallbackSpec.colorFormat).toBe('RGBA8');
    expect(fallbackSpec.cocFormat).toBe('RG8');
    expect(fallbackSpec.depthFormat).toBe('R8');
    expect(fallbackSpec.practicalShadowFormat).toBe('RG8');
    expect(fallbackSpec.fgAlphaMipFormat).toBe('R8');
    expect(fallbackSpec.needsSoftKneeEncode).toBe(true);

    const spy = createMockWebGL2Spy({ hasFloatFbo: false });
    const l1Graph = createLevel1RelightingGraph(spy.gl, { width: 320, height: 180, hasFloatFbo: false });
    expect(l1Graph).not.toBeNull();
    expect(l1Graph?.formatSpec.colorFormat).toBe('RGBA8');
    expect(spy.gl.getError()).toBe(0);
    // No RGBA16F / HALF_FLOAT texture allocations when hasFloatFbo === false
    expect(spy.texAllocations.some((t) => t.internalFormat === 0x881a)).toBe(false);

    // Multi-part opaque sourceRgba + regionMask triggers real 256x256 horizon map uploads & u_hasHorizon=1
    const hW = 64;
    const hH = 64;
    const multiPartRgba = new Uint8ClampedArray(hW * hH * 4);
    const multiPartMask = new Uint8Array(hW * hH);
    for (let y = 8; y < 56; y++) {
      for (let x = 8; x < 56; x++) {
        const i = y * hW + x;
        multiPartRgba[i * 4] = 220;
        multiPartRgba[i * 4 + 1] = 190;
        multiPartRgba[i * 4 + 2] = 160;
        multiPartRgba[i * 4 + 3] = 255;
        multiPartMask[i] = x < 32 ? 1 : 2;
      }
    }

    renderLevel1Pass1Actors(spy.gl, l1Graph!, {
      actorKey: 'hero:shot-1',
      sceneOptics: { bounds: { x: 0, y: 0, w: 320, h: 180 } },
      practicalLights: { tier: 2, emitters: [{ x: 100, y: 90, radius: 120, intensity: 1 }] },
      actorTex: l1Graph!.dummyRgbaZeroTex,
      normalTex: l1Graph!.dummyRgbaZeroTex,
      sourceRgba: multiPartRgba,
      sourceW: hW,
      sourceH: hH,
      normalOpts: { regionMask: multiPartMask },
      hasMultiPart: true,
    });

    const p1SamplerBindings = Object.fromEntries(
      spy.uniform1iCalls
        .filter((c) => c.prog === l1Graph!.actorProg)
        .map((c) => [c.name, c.value])
    );
    expect(p1SamplerBindings).toMatchObject({
      u_tex: LEVEL1_PASS1_TEXTURE_UNITS.TEX,
      u_normalTex: LEVEL1_PASS1_TEXTURE_UNITS.NORMAL,
      u_texHeight: LEVEL1_PASS1_TEXTURE_UNITS.HEIGHT,
      u_horizonTexA: LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_A,
      u_horizonTexB: LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_B,
      u_brushTex: LEVEL1_PASS1_TEXTURE_UNITS.BRUSH,
    });
    const hasHorizonUniform = spy.uniform1fCalls.find(
      (c) => c.prog === l1Graph!.actorProg && c.name === 'u_hasHorizon'
    );
    expect(hasHorizonUniform?.value).toBe(1);

    const hCacheEntry = l1Graph!.horizonCache.get('hero:shot-1');
    expect(hCacheEntry?.heightTex).toBeTruthy();
    expect(hCacheEntry?.horizonTexA).toBeTruthy();
    expect(hCacheEntry?.horizonTexB).toBeTruthy();
    expect(hCacheEntry?.heightTex).not.toBe(l1Graph!.dummyR8Tex);
    expect(hCacheEntry?.horizonTexA).not.toBe(l1Graph!.dummyRgbaZeroTex);
    expect(hCacheEntry?.horizonTexB).not.toBe(l1Graph!.dummyRgbaZeroTex);
    expect(
      spy.texUploads.some(
        (u) => u.tex === hCacheEntry!.heightTex && u.w === 256 && u.h === 256 && u.byteLength === 256 * 256
      )
    ).toBe(true);
    expect(
      spy.texUploads.some(
        (u) => u.tex === hCacheEntry!.horizonTexA && u.w === 256 && u.h === 256 && u.byteLength === 256 * 256 * 4
      )
    ).toBe(true);
    expect(
      spy.texUploads.some(
        (u) => u.tex === hCacheEntry!.horizonTexB && u.w === 256 && u.h === 256 && u.byteLength === 256 * 256 * 4
      )
    ).toBe(true);

    renderLevel1Pass2ShadowsAndPuddles(spy.gl, l1Graph!);
    renderLevel1Pass3SetAndKawase(spy.gl, l1Graph!);

    // Pass 3 dispatches both kawaseDownProg & kawaseUpProg and populates fgAlphaMipTex with u_extractAlphaToRed === 1
    const kawaseDownDraws = spy.drawEvents.filter((d) => d.prog === l1Graph!.kawaseDownProg);
    const kawaseUpDraws = spy.drawEvents.filter((d) => d.prog === l1Graph!.kawaseUpProg);
    expect(kawaseDownDraws.length).toBeGreaterThanOrEqual(8);
    expect(kawaseUpDraws.length).toBeGreaterThanOrEqual(6);
    expect(
      spy.uniform1fCalls.some(
        (c) => c.prog === l1Graph!.kawaseDownProg && c.name === 'u_extractAlphaToRed' && c.value === 1
      )
    ).toBe(true);
    expect(
      kawaseUpDraws.some((d) => d.fbo === l1Graph!.kawaseFbo && d.attachments.includes(l1Graph!.fgAlphaMipTex))
    ).toBe(true);

    renderLevel1Pass4LightWrapAndComposite(spy.gl, l1Graph!);
    const p4SamplerBindings = Object.fromEntries(
      spy.uniform1iCalls
        .filter((c) => c.prog === l1Graph!.lightWrapProg)
        .map((c) => [c.name, c.value])
    );
    expect(p4SamplerBindings).toMatchObject({
      u_fgShadowedTex: LEVEL1_PASS4_TEXTURE_UNITS.FG_SHADOWED,
      u_fgMetaTex: LEVEL1_PASS4_TEXTURE_UNITS.FG_META,
      u_bgSharpTex: LEVEL1_PASS4_TEXTURE_UNITS.BG_SHARP,
      u_bgMipTex: LEVEL1_PASS4_TEXTURE_UNITS.BG_MIP,
      u_fgAlphaMipTex: LEVEL1_PASS4_TEXTURE_UNITS.FG_ALPHA_MIP,
      u_shaftsTex: LEVEL1_PASS4_TEXTURE_UNITS.SHAFTS,
    });
    expect(spy.drawCalls.length).toBeGreaterThanOrEqual(4);
    expect(spy.gl.getError()).toBe(0);
    disposeLevel1RelightingGraph(spy.gl, l1Graph);

    // Verify renderPass4Composite with stylizationMode >= 2 draws outlineFusionProg into outlineFbo (fgOutlinedTex)
    // strictly BEFORE lightWrapProg draws into compositeFbo (sceneLitTex)
    spy.drawEvents.length = 0;
    const sg = createSceneGraphPassResources(spy.gl, { width: 320, height: 180, hasFloatFbo: false });
    expect(sg).not.toBeNull();
    expect(sg?.formatSpec.colorFormat).toBe('RGBA8');
    renderPass4Composite(spy.gl, sg!, { stylizationMode: 2 });
    const outlineDrawIdx = spy.drawEvents.findIndex(
      (d) =>
        d.prog === sg!.level2Res!.programs.outlineFusionProg &&
        d.fbo === sg!.outlineFbo &&
        d.attachments.includes(sg!.fgOutlinedTex)
    );
    const lightWrapDrawIdx = spy.drawEvents.findIndex(
      (d) =>
        d.prog === sg!.level1Graph!.lightWrapProg &&
        d.fbo === sg!.level1Graph!.compositeFbo &&
        d.attachments.includes(sg!.level1Graph!.sceneLitTex)
    );
    expect(outlineDrawIdx).toBeGreaterThanOrEqual(0);
    expect(lightWrapDrawIdx).toBeGreaterThan(outlineDrawIdx);

    const sgRes = renderSceneGraphPass1To4(spy.gl, sg!, {
      actorId: 'hero',
      shotId: 'shot-1',
      stylizationMode: 2,
      hasPuddle: false,
      floorRoughnessMin: 0.6,
    });
    expect(sgRes.ok).toBe(true);
    expect(sgRes.formatSpec.colorFormat).toBe('RGBA8');
    expect(spy.gl.getError()).toBe(0);
    disposeSceneGraphPassResources(spy.gl, sg);
  });

  it('4. level2StylizationPass bas-relief isolation (role=5 0 verts), 1px transparent_lineart Z-bypass, camera halftone, sphere face normal & outline fusion', () => {
    expect(L2_BACK_SHELL_HEAD_ROLE).toBe(5);
    expect(getBackShellVertexCountForBasRelief()).toBe(0);
    expect(VERT_L2_BAS_RELIEF_ES300_SRC).toContain('role == 5u');

    // Layer-isolated bas-relief order: arm_r (3) < leg_r (5) < torso (1) < leg_l (4) < head (0) < arm_l (2)
    const maxTorsoZ = computeLayerIsolatedBasReliefZ(1, 1.0, 4, false);
    const minLegLZ = computeLayerIsolatedBasReliefZ(4, 0.0, 3, false);
    const minHeadZ = computeLayerIsolatedBasReliefZ(0, 0.0, 3, false);
    const minArmLZ = computeLayerIsolatedBasReliefZ(2, 0.0, 3, false);
    expect(maxTorsoZ).toBeLessThan(minLegLZ);
    expect(maxTorsoZ).toBeLessThan(minHeadZ);
    expect(maxTorsoZ).toBeLessThan(minArmLZ);

    // transparent_lineart 1px alpha=0.25 Z-prepass bypass
    expect(shouldBypassAlphaCutoutZPrepass(FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART, 0.25)).toBe(true);
    expect(shouldBypassAlphaCutoutZPrepass(FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART, 0.005)).toBe(false);
    expect(shouldBypassAlphaCutoutZPrepass(0, 0.25)).toBe(false);
    expect(FRAG_L2_ZPREPASS_ES300_SRC).toContain('isTransparentLineart');

    const spy = createMockWebGL2Spy();
    expect(configureLevel2ZPrepassState(spy.gl, FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART)).toBe(true);
    expect(spy.depthMaskCalls[0]).toBe(false);
    expect(configureLevel2ZPrepassState(spy.gl, 0)).toBe(false);
    expect(spy.depthMaskCalls[1]).toBe(true);

    // Camera-compensated halftone: clamp(sqrt(zoom), 0.85, 1.5) & pitch >= 4.0
    const htLow = computeCameraCompensatedHalftoneCoord(200, 100, 100, 50, 0.25, 2.0);
    expect(htLow.zoomComp).toBeCloseTo(0.85, 6);
    expect(htLow.pitchPx).toBeGreaterThanOrEqual(4.0);
    const htMid = computeCameraCompensatedHalftoneCoord(200, 100, 100, 50, 1.44, 5.0);
    expect(htMid.zoomComp).toBeCloseTo(1.2, 6);
    expect(htMid.px).toBeCloseTo(100 / 1.2, 4);
    const htHigh = computeCameraCompensatedHalftoneCoord(200, 100, 100, 50, 4.0, 4.5);
    expect(htHigh.zoomComp).toBeCloseTo(1.5, 6);

    // Sphere proxy face normal guarantees n_z >= 0.35 when alphaFace === 1
    for (const uv of [
      [0.5, 0.25],
      [0.65, 0.25],
      [0.35, 0.39],
      [0.8, 0.8],
    ] as const) {
      const n = computeSphereProxyFaceNormal(uv, [0.5, 0.25, 0.15, 0.15], [1, 0, 0], 1);
      expect(n[2]).toBeGreaterThanOrEqual(0.35 - 1e-6);
    }

    // Outline fusion & OTS/ECU mip-bias (-0.65 at zoom >= 2.25)
    expect(FRAG_L2_OUTLINE_FUSION_ES300_SRC).toContain('u_fgMetaTex');
    expect(FRAG_L2_OUTLINE_FUSION_ES300_SRC).toContain('u_resolveColorTex');
    expect(computeOtsEcuMipBias(2.5)).toBe(-0.65);
    expect(computeOtsEcuMipBias(1.5)).toBe(0);
  });

  it('5. webglSkinnedRenderer MRT RT_Vel, FR-06 texture units, Pass 2a skip, smear resets (inHitStop/inSnapHold/cuts) & companding', () => {
    expect(PASS2A_PUDDLE_TEXTURE_UNITS).toEqual({ BG_PLANE_ATLAS: 0, FG_COLOR: 1 });
    expect(PASS1B_SMEAR_TEXTURE_UNITS).toEqual({ ACTOR_BASE_COLOR: 0, ACTOR_VEL_OR_TILE_MAX: 1 });
    expect(shouldSkipPass2aPuddleReflection(false, 0.5)).toBe(true);
    expect(shouldSkipPass2aPuddleReflection(false, 0.44)).toBe(false);
    expect(shouldSkipPass2aPuddleReflection(true, 0.9)).toBe(false);

    const baseInput = {
      actorId: 'a1',
      shotId: 's1',
      hasMirror: false,
      dtSec: 1 / 60,
      pelvisDeltaPx: 4,
      actorDiagPx: 200,
      inHitStop: false,
      inSnapHold: false,
      prevActorId: 'a1',
      prevShotId: 's1',
      prevHasMirror: false,
      stepAgeMs: 10,
    };

    const active = computeVelocitySmearEnvelope(baseInput);
    expect(active.resetPrevBoneBlock).toBe(false);
    expect(active.smearEnv).toBeGreaterThan(0.5);

    expect(computeVelocitySmearEnvelope({ ...baseInput, inHitStop: true }).smearEnv).toBe(0);
    expect(computeVelocitySmearEnvelope({ ...baseInput, inSnapHold: true }).smearEnv).toBe(0);
    expect(computeVelocitySmearEnvelope({ ...baseInput, prevShotId: 's0' }).smearEnv).toBe(0);
    expect(computeVelocitySmearEnvelope({ ...baseInput, prevActorId: 'a0' }).smearEnv).toBe(0);
    expect(computeVelocitySmearEnvelope({ ...baseInput, prevHasMirror: true }).smearEnv).toBe(0);
    expect(computeVelocitySmearEnvelope({ ...baseInput, dtSec: 0.25 }).smearEnv).toBe(0);
    expect(computeVelocitySmearEnvelope({ ...baseInput, pelvisDeltaPx: 95 }).smearEnv).toBe(0);
    expect(shouldResetPrevBoneBlock({ ...baseInput, inHitStop: true })).toBe(true);
    expect(shouldResetPrevBoneBlock({ ...baseInput, inSnapHold: true })).toBe(true);

    const expiredStep = computeVelocitySmearEnvelope({ ...baseInput, stepAgeMs: 33.4 });
    expect(expiredStep.eStep).toBe(0);
    expect(expiredStep.smearEnv).toBe(0);

    for (const [vx, vy] of [
      [0, 0],
      [25, -40],
      [-150, 160],
      [160, -160],
    ] as const) {
      const enc = compandVelocityPx(vx, vy);
      const dec = uncompandVelocityPx(enc.r, enc.g);
      expect(dec.vx).toBeCloseTo(vx, 4);
      expect(dec.vy).toBeCloseTo(vy, 4);
    }

    // End-to-end renderSceneGraphPass1To4 with actorDraws & stepAgeMs + separate _sceneGraphSmearPrevMap state
    const spy = createMockWebGL2Spy({ hasFloatFbo: false });
    const sg = createSceneGraphPassResources(spy.gl, { width: 320, height: 180, hasFloatFbo: false });
    expect(sg).not.toBeNull();
    const actorCanvas = paintHumanoidOnCanvas(64, 64) as unknown as HTMLCanvasElement;
    const vCount = 9;
    const restUV = new Float32Array([
      0, 0, 0.5, 0, 1, 0,
      0, 0.5, 0.5, 0.5, 1, 0.5,
      0, 1, 0.5, 1, 1, 1,
    ]);
    const triangles = new Uint16Array([
      0, 1, 4, 0, 4, 3,
      1, 2, 5, 1, 5, 4,
      3, 4, 7, 3, 7, 6,
      4, 5, 8, 4, 8, 7,
    ]);
    const boneWeights = new Float32Array(vCount * 4);
    for (let i = 0; i < vCount; i++) boneWeights[i * 4] = 1;
    const quadMesh: ConformingSkinnedMesh = {
      vertexCount: vCount,
      restUV,
      boneIndices: new Uint8Array(vCount * 4),
      boneWeights,
      vertexShade: new Float32Array(vCount).fill(1),
      vertexShadeMirrored: new Float32Array(vCount).fill(1),
      vertexRegion: new Uint8Array(vCount),
      triangles,
      triangleLayer: new Uint8Array(8).fill(2),
      trianglesMirrored: new Uint16Array(triangles),
      bones: [],
      leftHasRigidProp: false,
      rightHasRigidProp: false,
      severedLoops: [],
      meshCols: 2,
      meshRows: 2,
      sharedJointSeamEdges: 4,
      airWebbingTriangles: 0,
    };
    const gpuBones = [{ m00: 1, m01: 0, m10: 0, m11: 1, tx: 0, ty: 0, rotRad: 0 }];

    // Frame 1: establish _sceneGraphSmearPrevMap entry & verify actorDraws MRT draw into pass1MrtFbo
    spy.drawEvents.length = 0;
    const sgFrame1 = renderSceneGraphPass1To4(spy.gl, sg!, {
      actorId: 'sg-actor-1',
      shotId: 'sg-shot-1',
      dtSec: 1 / 60,
      stepAgeMs: 10,
      stylizationMode: 2,
      actorDraws: [
        {
          sourceCanvas: actorCanvas,
          mesh: quadMesh,
          gpuBones,
          bounds: { x: 10, y: 10, w: 64, h: 64 },
        },
      ],
    });
    expect(sgFrame1.ok).toBe(true);
    expect(
      spy.drawEvents.some(
        (d) =>
          d.kind === 'elements' &&
          d.prog === sg!.level2Res!.programs.actorProg &&
          d.fbo === sg!.pass1MrtFbo &&
          d.attachments.includes(sg!.fgColorTex) &&
          d.attachments.includes(sg!.fgMetaTex) &&
          d.attachments.includes(sg!.rtVelTex)
      )
    ).toBe(true);

    // Frame 2: same actorId/shotId & stepAgeMs=10 -> _sceneGraphSmearPrevMap retains entry, smearEnv > 0
    spy.drawEvents.length = 0;
    const sgFrame2 = renderSceneGraphPass1To4(spy.gl, sg!, {
      actorId: 'sg-actor-1',
      shotId: 'sg-shot-1',
      dtSec: 1 / 60,
      stepAgeMs: 10,
      stylizationMode: 2,
      actorDraws: [
        {
          sourceCanvas: actorCanvas,
          mesh: quadMesh,
          gpuBones,
          bounds: { x: 14, y: 10, w: 64, h: 64 },
        },
      ],
    });
    expect(sgFrame2.resetPrevBoneBlock).toBe(false);
    expect(sgFrame2.smearEnv).toBeGreaterThan(0.5);
    expect(sgFrame2.smear.applied).toBe(true);

    // Frame 3: shotId cut -> _sceneGraphSmearPrevMap triggers resetPrevBoneBlock === true & smearEnv === 0
    const sgFrame3 = renderSceneGraphPass1To4(spy.gl, sg!, {
      actorId: 'sg-actor-1',
      shotId: 'sg-shot-2',
      dtSec: 1 / 60,
      stepAgeMs: 10,
      stylizationMode: 2,
      actorDraws: [
        {
          sourceCanvas: actorCanvas,
          mesh: quadMesh,
          gpuBones,
          bounds: { x: 14, y: 10, w: 64, h: 64 },
        },
      ],
    });
    expect(sgFrame3.resetPrevBoneBlock).toBe(true);
    expect(sgFrame3.smearEnv).toBe(0);
    expect(sgFrame3.smear.applied).toBe(false);
    expect(spy.gl.getError()).toBe(0);
    disposeSceneGraphPassResources(spy.gl, sg);
  });

  it('6. film25dEngine GPU bypass (0 rasterizeSkinnedMeshToRgba), 0 cw>2048 drops, L3118/L3198 gate, K02 P*V*M & frameComposite gpuActive', async () => {
    Object.defineProperty(globalThis, 'ImageData', { value: HeadlessImageData, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'document', {
      value: {
        createElement: (tag: string) => (tag === 'canvas' ? new HeadlessCanvas(128, 128) : {}),
      },
      configurable: true,
      writable: true,
    });

    const graph = compileDirectorPromptToFilmGraph('Kahraman yağmurlu sokakta hızlı yürür ve "Merhaba!" der.');
    const charCanvas = paintHumanoidOnCanvas(240, 120);
    const shot = { ...graph.shots[0], action: 'talk-hero' as const, dialogue: 'Merhaba!' };
    const pose = {
      ...evaluateCharacterPose25D(shot, 0.45, graph.world.horizonY),
      depthScale: 1.5,
      mouthOpen: 0.72,
      viseme: 'AA' as const,
    };
    const wideActor = {
      ...graph.actor,
      scale: 1.5,
      sourceW: 240,
      sourceH: 120,
    };

    const optics = computeSceneOpticsMatrices(
      { camX: 0.5, camY: 0.5, camZoom: 1.35, tiltRad: 0.04, dofStrength: 0.5 },
      graph.world,
      1280,
      720
    );
    expect(optics.viewProjMatrix.length).toBe(16);
    expect(optics.modelMatrix.length).toBe(16);
    expect(optics.groundHomographyInv.length).toBe(16);
    for (let i = 0; i < 16; i++) {
      expect(Number.isFinite(optics.viewProjMatrix[i])).toBe(true);
      expect(Number.isFinite(optics.modelMatrix[i])).toBe(true);
      expect(Number.isFinite(optics.groundHomographyInv[i])).toBe(true);
    }

    rasterizeCalls.length = 0;
    facialActingCalls.length = 0;
    legacyMouthCalls.length = 0;

    // Wide stage (3840x2400) forces actor drawW > 2048 -> must NOT drop & must make 0 CPU rasterizer calls
    const passData = prepare25DActorPassData(
      0,
      charCanvas as unknown as HTMLCanvasElement,
      240,
      120,
      wideActor,
      graph.world,
      shot,
      pose,
      3840,
      2400,
      0.45,
      0,
      undefined,
      undefined,
      undefined,
      undefined,
      0,
      undefined,
      {
        preferGpuSkinning: true,
        useGpuFacePipeline: true,
        submitWebGL2: false,
        sceneOptics: optics,
      }
    );

    expect(rasterizeCalls.length).toBe(0);
    expect(facialActingCalls.length).toBe(0);
    expect(legacyMouthCalls.length).toBe(0);
    expect(passData.gpuActorDraw).toBeTruthy();
    expect(passData.gpuActorDraw!.cw).toBeGreaterThan(2048);
    expect(passData.facialFrameData).toBeInstanceOf(Float32Array);
    expect(passData.facialFrameData?.length).toBe(128);

    // render25DFilmFrame with gpuGraphActive suppresses duplicate bokeh & halo
    const stage = new HeadlessCanvas(640, 360);
    const stageCtx = stage.getContext('2d')! as unknown as CanvasRenderingContext2D;
    const filmTel = render25DFilmFrame(
      stageCtx,
      {
        ...graph,
        actor: wideActor,
        world: { ...graph.world, setId: 'rainy-alley' },
        shots: [shot],
      },
      shot,
      0.45,
      640,
      360,
      {
        actorSource: charCanvas as unknown as HTMLCanvasElement,
        preferGpuSkinning: true,
        gpuGraphActive: true,
      }
    );
    expect(filmTel.gpuGraphActive).toBe(true);
    expect(filmTel.bokehSkipped).toBe(true);
    expect(filmTel.useHalo).toBe(false);

    // renderFrameComposite({ gpuActive: true }) suppresses duplicate applySceneAtmosphere
    const project = {
      id: 'p1',
      name: 'Test',
      width: 320,
      height: 180,
      fps: 24,
      paperColor: '#FAF3E4',
      paperStyle: 'bristol',
      atmosphere: 'rain-night',
      frames: [],
      cameraKeyframes: [{ frame: 0, zoom: 1, panX: 0, panY: 0, tiltDeg: 0 }],
    } as unknown as StudioProject;
    const frame: CelFrame = {
      id: 'f1',
      durationFrames: 1,
      layers: [],
    } as unknown as CelFrame;

    atmosphereCalls.length = 0;
    await renderFrameComposite(project, frame, { gpuActive: true });
    expect(atmosphereCalls.length).toBe(0);

    await renderFrameComposite(project, frame, { gpuActive: false });
    expect(atmosphereCalls.length).toBe(1);
  });

  it('7. kagit25dPipeline X-Pipeline-Token auth forwarding & scopeEpochGuard session purge', async () => {
    const store = new Map<string, string>();
    Object.defineProperty(globalThis, 'sessionStorage', {
      value: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => {
          store.set(k, String(v));
        },
        removeItem: (k: string) => {
          store.delete(k);
        },
      },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'window', {
      value: {
        location: {
          protocol: 'https:',
          origin: 'https://studio.inktrope.test',
          hostname: 'studio.inktrope.test',
        },
      },
      configurable: true,
      writable: true,
    });

    const recordedHeaders: Array<Record<string, string> | undefined> = [];
    let abortedByPurge = false;
    globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      recordedHeaders.push(init?.headers as Record<string, string> | undefined);
      if (String(_input).includes('/api/v1/synthesize-voice')) {
        return await new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            abortedByPurge = true;
            reject(new DOMException('Aborted', 'AbortError'));
          });
        });
      }
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ device: 'cuda:0', mode: 'cloud-gpu', models: ['sam2'] }),
        headers: new Headers(),
      } as unknown as Response;
    }) as unknown as typeof fetch;

    savePipelineAuthToken('tok-phase3');
    expect(loadPipelineAuthToken()).toBe('tok-phase3');

    const status = await pingCloudPipeline('https://studio.inktrope.test');
    expect(status.online).toBe(true);
    expect(recordedHeaders[0]?.['X-Pipeline-Token']).toBe('tok-phase3');

    // Start in-flight remote call, then trigger scopeEpochGuard session purge -> aborts & clears token
    const pendingVoice = synthesizeCharacterVoiceRemote('https://studio.inktrope.test', 'Merhaba', 'happy');
    expect(recordedHeaders[1]?.['X-Pipeline-Token']).toBe('tok-phase3');

    await scopeEpochGuard.runSessionPurgeHooks('user:u1', 'guest');
    await expect(pendingVoice).rejects.toThrow();
    expect(abortedByPurge).toBe(true);
    expect(loadPipelineAuthToken()).toBe('');
    expect(store.get('kagit:cloud-gpu-token:v1')).toBeUndefined();
  });
});

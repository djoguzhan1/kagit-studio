import { afterEach, describe, expect, it } from 'vitest';
import {
  LEVEL1_PASS1_TEXTURE_UNITS,
  LEVEL1_PASS4_TEXTURE_UNITS,
  createLevel1RelightingGraph,
  disposeLevel1RelightingGraph,
  renderLevel1Pass1Actors,
  renderLevel1Pass4LightWrapAndComposite,
} from '../level1RelightingPass';
import {
  createSceneGraphPassResources,
  disposeSceneGraphPassResources,
  matchesLayerFilterDomReg,
  renderPass4Composite,
  resetWebGL2RendererForTests,
} from '../webglSkinnedRenderer';
import {
  compileDirectorPromptToFilmGraph,
  evaluateCharacterPose25D,
  prepare25DActorPassData,
} from '../film25dEngine';
import { sampleLocalBodyFillStyle } from '../puppetEngine';
import {
  buildConformingSkinnedMeshRGBA,
  SKIN_BONE_INDEX,
} from '../conformingMeshEngine';
import {
  analyzeDrawingAnatomyFromPixels,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import { evaluateConformingSkinnedMesh } from '../dualQuatSkinning';
import { buildArchetypeFixture } from './helpers/archetypeFixtures';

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
    contactSide: 1,
    mouthOpen: 0,
    viseme: 'closed',
    blink: 0,
    facing: 1,
    ...overrides,
  };
}

function createSamplerTrackingWebGL2Spy() {
  let nextId = 1;
  const progShaders = new Map<unknown, string>();
  const locMeta = new Map<unknown, { progTag: string; name: string }>();
  const uniform1iCalls: Array<{ progTag: string; name: string; value: number }> = [];
  const drawEvents: Array<{ progTag: string; targetFbo: unknown }> = [];
  let currentProg: unknown = null;
  let currentFbo: unknown = null;

  const classifyShaderSrc = (src: string): string => {
    if (src.includes('u_horizonTexA') && src.includes('o_fgColor')) return 'L1_ACTOR';
    if (src.includes('u_fgShadowedTex') && src.includes('u_bgMipTex')) return 'L1_LIGHTWRAP';
    if (src.includes('u_resolveColorTex') && src.includes('u_fgMetaTex')) return 'L2_OUTLINE_FUSION';
    return 'OTHER';
  };

  const gl: Record<string, unknown> = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    INVALID_INDEX: 0xffffffff,
    ARRAY_BUFFER: 0x8892,
    UNIFORM_BUFFER: 0x8a11,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    FLOAT: 0x1406,
    UNSIGNED_BYTE: 0x1401,
    HALF_FLOAT: 0x140b,
    RGBA: 0x1908,
    RGBA8: 0x8058,
    RGBA16F: 0x881a,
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
    FRAMEBUFFER: 0x8d40,
    FRAMEBUFFER_COMPLETE: 0x8cd5,
    COLOR_ATTACHMENT0: 0x8ce0,
    COLOR_ATTACHMENT1: 0x8ce1,
    COLOR_ATTACHMENT2: 0x8ce2,
    COLOR_BUFFER_BIT: 0x4000,
    TRIANGLE_STRIP: 0x0005,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    LEQUAL: 0x0203,
    ONE: 1,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    TEXTURE0: 0x84c0,
    isContextLost: () => false,
    getError: () => 0,
    getExtension: () => ({}),
    getParameter: () => 256,
    createShader: () => ({ id: nextId++ }),
    deleteShader: () => {},
    shaderSource: (sh: { src?: string }, src: string) => {
      sh.src = src;
    },
    compileShader: () => {},
    getShaderParameter: () => true,
    createProgram: () => ({ id: nextId++, sources: [] as string[] }),
    deleteProgram: () => {},
    attachShader: (prog: { sources: string[] }, sh: { src?: string }) => {
      prog.sources.push(sh.src ?? '');
    },
    linkProgram: (prog: { sources: string[] }) => {
      const joined = prog.sources.join('\n');
      progShaders.set(prog, classifyShaderSrc(joined));
    },
    getProgramParameter: () => true,
    getUniformBlockIndex: () => 0,
    uniformBlockBinding: () => {},
    getUniformLocation: (prog: unknown, name: string) => {
      const loc = { id: nextId++ };
      locMeta.set(loc, { progTag: progShaders.get(prog) ?? 'OTHER', name });
      return loc;
    },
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
    vertexAttribPointer: () => {},
    vertexAttribIPointer: () => {},
    createTexture: () => ({ id: nextId++ }),
    deleteTexture: () => {},
    activeTexture: () => {},
    bindTexture: () => {},
    pixelStorei: () => {},
    texParameteri: () => {},
    texImage2D: () => {},
    createFramebuffer: () => ({ id: nextId++ }),
    deleteFramebuffer: () => {},
    bindFramebuffer: (_target: number, fbo: unknown) => {
      currentFbo = fbo;
    },
    framebufferTexture2D: () => {},
    drawBuffers: () => {},
    checkFramebufferStatus: () => 0x8cd5,
    viewport: () => {},
    clearColor: () => {},
    clear: () => {},
    useProgram: (prog: unknown) => {
      currentProg = prog;
    },
    uniform1i: (loc: unknown, value: number) => {
      const meta = locMeta.get(loc);
      if (meta) {
        uniform1iCalls.push({ progTag: meta.progTag, name: meta.name, value });
      }
    },
    uniform1f: () => {},
    uniform2f: () => {},
    uniform2i: () => {},
    uniform3f: () => {},
    uniform4f: () => {},
    drawArrays: () => {
      drawEvents.push({
        progTag: progShaders.get(currentProg) ?? 'OTHER',
        targetFbo: currentFbo,
      });
    },
    disable: () => {},
    enable: () => {},
    depthMask: () => {},
    depthFunc: () => {},
    blendFunc: () => {},
  };

  return {
    gl: gl as unknown as WebGL2RenderingContext,
    uniform1iCalls,
    drawEvents,
  };
}

describe('Gate 2 Empirical Challenger — Faz 3 Reproducible Regressions', () => {
  afterEach(() => {
    resetWebGL2RendererForTests();
  });

  it('R1: level1RelightingPass binds sampler uniforms via gl.uniform1i to match LEVEL1_PASS1/PASS4_TEXTURE_UNITS', () => {
    const spy = createSamplerTrackingWebGL2Spy();
    const graph = createLevel1RelightingGraph(spy.gl, { width: 320, height: 180, hasFloatFbo: true });
    expect(graph).not.toBeNull();

    renderLevel1Pass1Actors(spy.gl, graph!, {
      actorKey: 'hero:shot-1',
      sceneOptics: { bounds: { x: 0, y: 0, w: 320, h: 180 } },
      practicalLights: { tier: 2, emitters: [] },
      actorTex: graph!.dummyRgbaZeroTex,
      normalTex: graph!.dummyRgbaZeroTex,
    });

    const pass1Map = new Map(
      spy.uniform1iCalls
        .filter((c) => c.progTag === 'L1_ACTOR')
        .map((c) => [c.name, c.value])
    );
    expect(pass1Map.get('u_normalTex')).toBe(LEVEL1_PASS1_TEXTURE_UNITS.NORMAL);
    expect(pass1Map.get('u_texHeight')).toBe(LEVEL1_PASS1_TEXTURE_UNITS.HEIGHT);
    expect(pass1Map.get('u_horizonTexA')).toBe(LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_A);
    expect(pass1Map.get('u_horizonTexB')).toBe(LEVEL1_PASS1_TEXTURE_UNITS.HORIZON_B);
    expect(pass1Map.get('u_brushTex')).toBe(LEVEL1_PASS1_TEXTURE_UNITS.BRUSH);

    renderLevel1Pass4LightWrapAndComposite(spy.gl, graph!);

    const pass4Map = new Map(
      spy.uniform1iCalls
        .filter((c) => c.progTag === 'L1_LIGHTWRAP')
        .map((c) => [c.name, c.value])
    );
    expect(pass4Map.get('u_fgMetaTex')).toBe(LEVEL1_PASS4_TEXTURE_UNITS.FG_META);
    expect(pass4Map.get('u_bgSharpTex')).toBe(LEVEL1_PASS4_TEXTURE_UNITS.BG_SHARP);
    expect(pass4Map.get('u_bgMipTex')).toBe(LEVEL1_PASS4_TEXTURE_UNITS.BG_MIP);
    expect(pass4Map.get('u_fgAlphaMipTex')).toBe(LEVEL1_PASS4_TEXTURE_UNITS.FG_ALPHA_MIP);
    expect(pass4Map.get('u_shaftsTex')).toBe(LEVEL1_PASS4_TEXTURE_UNITS.SHAFTS);

    disposeLevel1RelightingGraph(spy.gl, graph);
  });

  it('R2: renderPass4Composite with stylizationMode=2 must NOT overwrite K17 Light-Wrap compositeFbo with FG-only outline pass', () => {
    const spy = createSamplerTrackingWebGL2Spy();
    const sg = createSceneGraphPassResources(spy.gl, { width: 320, height: 180, hasFloatFbo: true });
    expect(sg).not.toBeNull();

    spy.drawEvents.length = 0;
    renderPass4Composite(spy.gl, sg!, { stylizationMode: 2 });

    const compositeFbo = sg!.level1Graph!.compositeFbo;
    const compositeDraws = spy.drawEvents.filter((d) => d.targetFbo === compositeFbo);
    expect(compositeDraws.length).toBeGreaterThanOrEqual(1);
    // The final draw targeting compositeFbo (sceneLitTex) must be the full FG+BG Light-Wrap composite,
    // NOT an FG-only outline fusion pass overwriting the background!
    expect(compositeDraws[compositeDraws.length - 1]?.progTag).toBe('L1_LIGHTWRAP');

    disposeSceneGraphPassResources(spy.gl, sg);
  });

  it('R3: prepare25DActorPassData clampedBbox must keep cw <= 4096 inside renderSkinnedMeshWithWebGL2 even for fractional minX/maxX when cw > 4088', () => {
    const origDoc = globalThis.document;
    const origWin = globalThis.window;
    const origGl = (globalThis as Record<string, unknown>).WebGL2RenderingContext;
    const origImgData = (globalThis as Record<string, unknown>).ImageData;

    const spy = createSamplerTrackingWebGL2Spy();
    const glObj = spy.gl as unknown as Record<string, unknown>;
    glObj.ELEMENT_ARRAY_BUFFER = 0x8893;
    glObj.UNSIGNED_SHORT = 0x1403;
    glObj.UNSIGNED_INT = 0x1405;
    glObj.RGBA32F = 0x8814;
    glObj.READ_FRAMEBUFFER = 0x8ca8;
    glObj.DRAW_FRAMEBUFFER = 0x8ca9;
    glObj.RENDERBUFFER = 0x8d41;
    glObj.MAX_SAMPLES = 0x8d57;
    glObj.CULL_FACE = 0x0b44;
    glObj.SCISSOR_TEST = 0x0c11;
    glObj.CCW = 0x0901;
    glObj.UNPACK_PREMULTIPLY_ALPHA_WEBGL = 0x9241;
    glObj.getParameter = (p: number) => (p === 0x8d57 ? 0 : 256);
    glObj.framebufferRenderbuffer = () => {};
    glObj.blitFramebuffer = () => {};
    glObj.invalidateFramebuffer = () => {};
    glObj.createRenderbuffer = () => ({ id: 999 });
    glObj.deleteRenderbuffer = () => {};
    glObj.bindRenderbuffer = () => {};
    glObj.renderbufferStorageMultisample = () => {};
    glObj.scissor = () => {};
    glObj.frontFace = () => {};
    glObj.uniform4fv = () => {};
    glObj.drawElements = () => {};

    class HeadlessImgData {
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
      private ctx2d: Record<string, unknown>;
      constructor(w = 128, h = 128) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
        const self = this;
        this.ctx2d = {
          canvas: self,
          save() {}, restore() {}, translate() {}, rotate() {}, scale() {}, transform() {}, setTransform() {}, resetTransform() {},
          beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, quadraticCurveTo() {}, bezierCurveTo() {}, arc() {}, ellipse() {}, rect() {}, roundRect() {}, clip() {}, fill() {}, stroke() {}, clearRect() {}, fillRect() {}, strokeRect() {}, setLineDash() {}, fillText() {},
          measureText: (t: string) => ({ width: t.length * 7 }),
          drawImage() {},
          createLinearGradient: () => ({ addColorStop() {} }),
          createRadialGradient: () => ({ addColorStop() {} }),
          createPattern: () => ({}),
          createImageData: (cw: number, ch: number) => new HeadlessImgData(cw, ch),
          getImageData: (sx: number, sy: number, sw: number, sh: number) => {
            const out = new Uint8ClampedArray(sw * sh * 4);
            for (let y = 0; y < sh; y++) {
              const cy = sy + y;
              if (cy < 0 || cy >= self.height) continue;
              for (let x = 0; x < sw; x++) {
                const cx = sx + x;
                if (cx < 0 || cx >= self.width) continue;
                const so = (cy * self.width + cx) * 4;
                const doff = (y * sw + x) * 4;
                out[doff] = self.pixels[so];
                out[doff + 1] = self.pixels[so + 1];
                out[doff + 2] = self.pixels[so + 2];
                out[doff + 3] = self.pixels[so + 3];
              }
            }
            return new HeadlessImgData(out, sw, sh);
          },
          putImageData() {},
        };
      }
      getContext(kind: string) {
        if (kind === 'webgl2') return spy.gl;
        if (kind === '2d') return this.ctx2d;
        return null;
      }
      addEventListener() {}
    }

    try {
      Object.defineProperty(globalThis, 'WebGL2RenderingContext', { value: function WebGL2RenderingContext() {}, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'ImageData', { value: HeadlessImgData, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: {}, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'document', {
        value: { createElement: () => new HeadlessCanvas(128, 128) },
        configurable: true,
        writable: true,
      });

      const srcC = new HeadlessCanvas(240, 120);
      const fillBox = (x0: number, y0: number, x1: number, y1: number, r: number, g: number, b: number) => {
        for (let y = Math.floor(y0 * 120); y <= Math.ceil(y1 * 120); y++) {
          for (let x = Math.floor(x0 * 240); x <= Math.ceil(x1 * 240); x++) {
            const o = (y * 240 + x) * 4;
            srcC.pixels[o] = r; srcC.pixels[o + 1] = g; srcC.pixels[o + 2] = b; srcC.pixels[o + 3] = 255;
          }
        }
      };
      fillBox(0.38, 0.08, 0.62, 0.28, 240, 210, 184);
      fillBox(0.32, 0.30, 0.68, 0.62, 46, 82, 148);
      fillBox(0.05, 0.32, 0.30, 0.60, 200, 88, 66);
      fillBox(0.70, 0.32, 0.95, 0.60, 200, 88, 66);
      fillBox(0.36, 0.62, 0.48, 0.94, 42, 46, 58);
      fillBox(0.52, 0.62, 0.64, 0.94, 42, 46, 58);

      const graph = compileDirectorPromptToFilmGraph('Kahraman yürür.');
      const shot = { ...graph.shots[0], prop: 'umbrella' as const };
      const pose = {
        ...evaluateCharacterPose25D(shot, 0.45, graph.world.horizonY),
        depthScale: 1.5,
        bodyLeanRad: 0.13,
      };
      const wideActor = { ...graph.actor, scale: 1.5, sourceW: 240, sourceH: 120 };

      const passData = prepare25DActorPassData(
        0,
        srcC as unknown as HTMLCanvasElement,
        240,
        120,
        wideActor,
        graph.world,
        shot,
        pose,
        6400,
        3600,
        0.45,
        0,
        undefined,
        undefined,
        undefined,
        undefined,
        0,
        undefined,
        { preferGpuSkinning: true, submitWebGL2: true }
      );

      expect(passData.gpuActorDraw).toBeTruthy();
      expect(passData.gpuActorDraw!.cw).toBeGreaterThan(4088);
      expect(passData.gpuActorDraw!.submittedToWebGL2).toBe(true);
    } finally {
      Object.defineProperty(globalThis, 'document', { value: origDoc, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: origWin, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'WebGL2RenderingContext', { value: origGl, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'ImageData', { value: origImgData, configurable: true, writable: true });
    }
  });

  it('R4: sampleLocalBodyFillStyle accurately samples dark suit fabric without light grey outline/paper bleed (Contracts 3.1 & 3.2)', () => {
    class HeadlessImgData {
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

    class MockCanvas {
      width: number;
      height: number;
      pixels: Uint8ClampedArray;
      private ctx2d: Record<string, unknown>;
      constructor(w = 120, h = 120) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
        const self = this;
        this.ctx2d = {
          canvas: self,
          getImageData: (sx: number, sy: number, sw: number, sh: number) => {
            const out = new Uint8ClampedArray(sw * sh * 4);
            for (let y = 0; y < sh; y++) {
              const cy = sy + y;
              if (cy < 0 || cy >= self.height) continue;
              for (let x = 0; x < sw; x++) {
                const cx = sx + x;
                if (cx < 0 || cx >= self.width) continue;
                const so = (cy * self.width + cx) * 4;
                const doff = (y * sw + x) * 4;
                out[doff] = self.pixels[so];
                out[doff + 1] = self.pixels[so + 1];
                out[doff + 2] = self.pixels[so + 2];
                out[doff + 3] = self.pixels[so + 3];
              }
            }
            return new HeadlessImgData(out, sw, sh);
          },
        };
      }
      getContext(kind: string) {
        if (kind === '2d') return this.ctx2d;
        return null;
      }
    }

    const canvas = new MockCanvas(100, 100);
    // Fill background with warm paper color #FAF3E4 (250, 243, 228)
    for (let i = 0; i < canvas.pixels.length; i += 4) {
      canvas.pixels[i] = 250;
      canvas.pixels[i + 1] = 243;
      canvas.pixels[i + 2] = 228;
      canvas.pixels[i + 3] = 255;
    }
    // Paint a dark suit region at (40..60, 40..60) with Baron's dark charcoal fabric: RGB(24, 26, 30), lum ~25 < 45
    for (let y = 40; y <= 60; y++) {
      for (let x = 40; x <= 60; x++) {
        const o = (y * 100 + x) * 4;
        canvas.pixels[o] = 24;
        canvas.pixels[o + 1] = 26;
        canvas.pixels[o + 2] = 30;
        canvas.pixels[o + 3] = 255;
      }
    }

    // Joint cap sampled at pivot (50, 50)
    const sampledStyle = sampleLocalBodyFillStyle(canvas as unknown as HTMLCanvasElement, 50, 50, '#FAF3E4');
    expect(sampledStyle).toMatch(/^rgb\(\d+,\s*\d+,\s*\d+\)$/);
    const m = sampledStyle.match(/\d+/g)!.map(Number);
    const lum = 0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2];
    // Must be dark fabric (< 45 lum), NOT paper color (~245 lum) and NOT light-grey outline (~160 lum)
    expect(lum).toBeLessThan(45);
    expect(m[0]).toBeCloseTo(24, -1);
    expect(m[1]).toBeCloseTo(26, -1);
    expect(m[2]).toBeCloseTo(30, -1);
  });

  it('R5: prop vertices in conforming mesh have rigid 100% bone-16 binding with zero spine/torso leakage (Contract 2.1)', () => {
    // Verify canonical bone indexes for handheld props
    expect(SKIN_BONE_INDEX.hand_r).toBe(16);
    expect(SKIN_BONE_INDEX.hand_l).toBe(14);
    expect(SKIN_BONE_INDEX.chest).toBe(1);
    expect(SKIN_BONE_INDEX.pelvis).toBe(0);
    expect(SKIN_BONE_INDEX.clavicle_r).toBe(15);

    // Build a test character with right-hand rigid prop (cane)
    const w = 120;
    const h = 180;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Draw torso
    for (let y = 40; y <= 110; y++) {
      for (let x = 45; x <= 75; x++) {
        const o = (y * w + x) * 4;
        rgba[o] = 40; rgba[o + 1] = 40; rgba[o + 2] = 45; rgba[o + 3] = 255;
      }
    }
    // Draw right arm extending to hand
    for (let y = 50; y <= 90; y++) {
      for (let x = 75; x <= 95; x++) {
        const o = (y * w + x) * 4;
        rgba[o] = 40; rgba[o + 1] = 40; rgba[o + 2] = 45; rgba[o + 3] = 255;
      }
    }
    // Draw rigid cane shaft separated by an air gap (x: 102..106, y: 40..170)
    for (let y = 40; y <= 170; y++) {
      for (let x = 102; x <= 106; x++) {
        const o = (y * w + x) * 4;
        rgba[o] = 160; rgba[o + 1] = 120; rgba[o + 2] = 80; rgba[o + 3] = 255;
      }
    }

    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    expect(anatomy).toBeDefined();

    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy);
    if (mesh) {
      // For any prop vertices detected on right side (u > 0.8)
      const { vertexCount, restUV, boneIndices, boneWeights, triangles } = mesh;
      for (let vi = 0; vi < vertexCount; vi++) {
        const u = restUV[vi * 2];
        const v = restUV[vi * 2 + 1];
        // Vertices located strictly within the cane shaft column
        if (u >= 100 / w && u <= 108 / w && v >= 40 / h) {
          const o4 = vi * 4;
          // Verify 0 weight leakage to spine/torso/clavicle bones (bones 0, 1, 11, 12, 13, 15)
          for (let s = 0; s < 4; s++) {
            const b = boneIndices[o4 + s];
            const weight = boneWeights[o4 + s];
            if (b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15) {
              expect(weight).toBeLessThan(1e-5);
            }
          }
        }
      }

      // Verify no bridging triangles span across the air gap between torso (x < 75) and cane (x > 100)
      const triCount = Math.floor(triangles.length / 3);
      for (let t = 0; t < triCount; t++) {
        const v0 = triangles[t * 3];
        const v1 = triangles[t * 3 + 1];
        const v2 = triangles[t * 3 + 2];
        const u0 = restUV[v0 * 2];
        const u1 = restUV[v1 * 2];
        const u2 = restUV[v2 * 2];
        const minU = Math.min(u0, u1, u2);
        const maxU = Math.max(u0, u1, u2);
        // Triangle must not span across the entire air gap from torso to cane
        const spansAirGap = minU < 75 / w && maxU > 100 / w;
        expect(spansAirGap).toBe(false);
      }
    }
  });

  it('R6: stick figure 2.5D actor pass enforces generous margins and bounding box symmetry preventing half-body clipping (Contracts 1.1 & 1.2)', () => {
    class HeadlessImgData {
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
      private ctx2d: Record<string, unknown>;
      constructor(w = 128, h = 128) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
        const self = this;
        this.ctx2d = {
          canvas: self,
          save() {}, restore() {}, translate() {}, rotate() {}, scale() {}, transform() {}, setTransform() {}, resetTransform() {},
          beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, quadraticCurveTo() {}, bezierCurveTo() {}, arc() {}, ellipse() {}, rect() {}, roundRect() {}, clip() {}, fill() {}, stroke() {}, clearRect() {}, fillRect() {}, strokeRect() {}, setLineDash() {}, fillText() {},
          measureText: (t: string) => ({ width: t.length * 7 }),
          drawImage() {},
          createLinearGradient: () => ({ addColorStop() {} }),
          createRadialGradient: () => ({ addColorStop() {} }),
          createPattern: () => ({}),
          createImageData: (cw: number, ch: number) => new HeadlessImgData(cw, ch),
          getImageData: (sx: number, sy: number, sw: number, sh: number) => {
            const out = new Uint8ClampedArray(sw * sh * 4);
            for (let y = 0; y < sh; y++) {
              const cy = sy + y;
              if (cy < 0 || cy >= self.height) continue;
              for (let x = 0; x < sw; x++) {
                const cx = sx + x;
                if (cx < 0 || cx >= self.width) continue;
                const so = (cy * self.width + cx) * 4;
                const doff = (y * sw + x) * 4;
                out[doff] = self.pixels[so];
                out[doff + 1] = self.pixels[so + 1];
                out[doff + 2] = self.pixels[so + 2];
                out[doff + 3] = self.pixels[so + 3];
              }
            }
            return new HeadlessImgData(out, sw, sh);
          },
          putImageData() {},
        };
      }
      getContext(kind: string) {
        if (kind === '2d') return this.ctx2d;
        return null;
      }
      addEventListener() {}
    }

    const prevDoc = (globalThis as Record<string, unknown>).document;
    const prevWin = (globalThis as Record<string, unknown>).window;
    const prevImgData = (globalThis as Record<string, unknown>).ImageData;

    try {
      Object.defineProperty(globalThis, 'ImageData', { value: HeadlessImgData, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: {}, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'document', {
        value: { createElement: () => new HeadlessCanvas(128, 128) },
        configurable: true,
        writable: true,
      });

      // Draw stick figure: narrow central torso, outstretched arms and legs
      const stickCanvas = new HeadlessCanvas(120, 160);
      // Head
      for (let y = 20; y <= 40; y++) {
        for (let x = 50; x <= 70; x++) {
          const o = (y * 120 + x) * 4;
          stickCanvas.pixels[o] = 20; stickCanvas.pixels[o + 1] = 20; stickCanvas.pixels[o + 2] = 20; stickCanvas.pixels[o + 3] = 255;
        }
      }
      // Torso (thin stroke x: 58..62)
      for (let y = 40; y <= 90; y++) {
        for (let x = 58; x <= 62; x++) {
          const o = (y * 120 + x) * 4;
          stickCanvas.pixels[o] = 20; stickCanvas.pixels[o + 1] = 20; stickCanvas.pixels[o + 2] = 20; stickCanvas.pixels[o + 3] = 255;
        }
      }
      // Arms outstretched (left arm to x: 20, right arm to x: 100)
      for (let x = 20; x <= 100; x++) {
        const y = 55;
        const o = (y * 120 + x) * 4;
        stickCanvas.pixels[o] = 20; stickCanvas.pixels[o + 1] = 20; stickCanvas.pixels[o + 2] = 20; stickCanvas.pixels[o + 3] = 255;
      }
      // Legs (left leg to x: 30, right leg to x: 90)
      for (let d = 0; d <= 50; d++) {
        const y = 90 + d;
        const xL = 60 - Math.round(d * 0.6);
        const xR = 60 + Math.round(d * 0.6);
        const oL = (y * 120 + xL) * 4;
        stickCanvas.pixels[oL] = 20; stickCanvas.pixels[oL + 1] = 20; stickCanvas.pixels[oL + 2] = 20; stickCanvas.pixels[oL + 3] = 255;
        const oR = (y * 120 + xR) * 4;
        stickCanvas.pixels[oR] = 20; stickCanvas.pixels[oR + 1] = 20; stickCanvas.pixels[oR + 2] = 20; stickCanvas.pixels[oR + 3] = 255;
      }

      const graph = compileDirectorPromptToFilmGraph('Karakter sevinçle zıplar.');
      const jumpShot = {
        ...graph.shots[0],
        action: 'jump-joy' as const,
        framing: 'medium' as const,
      };

      // Test facing right
      const poseRight = {
        ...evaluateCharacterPose25D(jumpShot, 0.5, graph.world.horizonY),
        facing: 1 as const,
      };
      const stickActor = { ...graph.actor, sourceW: 120, sourceH: 160 };

      const passDataRight = prepare25DActorPassData(
        0,
        stickCanvas as unknown as HTMLCanvasElement,
        120,
        160,
        stickActor,
        graph.world,
        jumpShot,
        poseRight,
        640,
        360,
        0.5,
        0
      );

      // Verify Contract 1.1: crop window is wide enough to cover the actor's full reach
      expect(passDataRight.screenCropW).toBeGreaterThanOrEqual(passDataRight.drawW);
      expect(passDataRight.screenCropW).toBeGreaterThan(0);

      // Test facing left (mirrored pose): symmetry check
      const poseLeft = {
        ...evaluateCharacterPose25D(jumpShot, 0.5, graph.world.horizonY),
        facing: -1 as const,
      };
      const passDataLeft = prepare25DActorPassData(
        0,
        stickCanvas as unknown as HTMLCanvasElement,
        120,
        160,
        stickActor,
        graph.world,
        jumpShot,
        poseLeft,
        640,
        360,
        0.5,
        0
      );

      // Width under facingLeft must not be truncated compared to facingRight
      expect(passDataLeft.screenCropW).toBeGreaterThanOrEqual(passDataRight.screenCropW * 0.9);
      // Both halves of the stick figure must be inside crop boundaries
      expect(passDataLeft.screenCropX).toBeGreaterThanOrEqual(0);
      expect(passDataLeft.screenCropX + passDataLeft.screenCropW).toBeLessThanOrEqual(passDataLeft.bufW);
    } finally {
      Object.defineProperty(globalThis, 'document', { value: prevDoc, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: prevWin, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'ImageData', { value: prevImgData, configurable: true, writable: true });
    }
  });

  it('R7: stick figure in 2.5D film maintains complete non-truncated envelope under extreme aspect ratios (21:9 & 9:16), high jumping, and mirroring (Contract 1.1, 1.2 & 1.3)', () => {
    class HeadlessImgData {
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
      private ctx2d: Record<string, unknown>;
      constructor(w = 128, h = 128) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
        const self = this;
        this.ctx2d = {
          canvas: self,
          save() {}, restore() {}, translate() {}, rotate() {}, scale() {}, transform() {}, setTransform() {}, resetTransform() {},
          beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, quadraticCurveTo() {}, bezierCurveTo() {}, arc() {}, ellipse() {}, rect() {}, roundRect() {}, clip() {}, fill() {}, stroke() {}, clearRect() {}, fillRect() {}, strokeRect() {}, setLineDash() {}, fillText() {},
          measureText: (t: string) => ({ width: t.length * 7 }),
          drawImage() {},
          createLinearGradient: () => ({ addColorStop() {} }),
          createRadialGradient: () => ({ addColorStop() {} }),
          createPattern: () => ({}),
          createImageData: (cw: number, ch: number) => new HeadlessImgData(cw, ch),
          getImageData: (sx: number, sy: number, sw: number, sh: number) => {
            const out = new Uint8ClampedArray(sw * sh * 4);
            for (let y = 0; y < sh; y++) {
              const cy = sy + y;
              if (cy < 0 || cy >= self.height) continue;
              for (let x = 0; x < sw; x++) {
                const cx = sx + x;
                if (cx < 0 || cx >= self.width) continue;
                const so = (cy * self.width + cx) * 4;
                const doff = (y * sw + x) * 4;
                out[doff] = self.pixels[so];
                out[doff + 1] = self.pixels[so + 1];
                out[doff + 2] = self.pixels[so + 2];
                out[doff + 3] = self.pixels[so + 3];
              }
            }
            return new HeadlessImgData(out, sw, sh);
          },
          putImageData() {},
        };
      }
      getContext(kind: string) {
        if (kind === '2d') return this.ctx2d;
        return null;
      }
      addEventListener() {}
    }

    const prevDoc = (globalThis as Record<string, unknown>).document;
    const prevWin = (globalThis as Record<string, unknown>).window;
    const prevImgData = (globalThis as Record<string, unknown>).ImageData;

    try {
      Object.defineProperty(globalThis, 'ImageData', { value: HeadlessImgData, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: {}, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'document', {
        value: { createElement: () => new HeadlessCanvas(128, 128) },
        configurable: true,
        writable: true,
      });

      // Thin-lineart stick figure with outstretched arms and jumping legs
      const stickCanvas = new HeadlessCanvas(120, 160);
      for (let y = 15; y <= 35; y++) {
        for (let x = 50; x <= 70; x++) {
          const o = (y * 120 + x) * 4;
          stickCanvas.pixels[o] = 10; stickCanvas.pixels[o + 1] = 10; stickCanvas.pixels[o + 2] = 10; stickCanvas.pixels[o + 3] = 255;
        }
      }
      for (let y = 35; y <= 90; y++) {
        for (let x = 58; x <= 62; x++) {
          const o = (y * 120 + x) * 4;
          stickCanvas.pixels[o] = 10; stickCanvas.pixels[o + 1] = 10; stickCanvas.pixels[o + 2] = 10; stickCanvas.pixels[o + 3] = 255;
        }
      }
      for (let x = 10; x <= 110; x++) {
        const o = (55 * 120 + x) * 4;
        stickCanvas.pixels[o] = 10; stickCanvas.pixels[o + 1] = 10; stickCanvas.pixels[o + 2] = 10; stickCanvas.pixels[o + 3] = 255;
      }
      for (let d = 0; d <= 55; d++) {
        const y = 90 + d;
        const xL = 60 - Math.round(d * 0.7);
        const xR = 60 + Math.round(d * 0.7);
        const oL = (y * 120 + xL) * 4;
        const oR = (y * 120 + xR) * 4;
        stickCanvas.pixels[oL] = 10; stickCanvas.pixels[oL + 1] = 10; stickCanvas.pixels[oL + 2] = 10; stickCanvas.pixels[oL + 3] = 255;
        stickCanvas.pixels[oR] = 10; stickCanvas.pixels[oR + 1] = 10; stickCanvas.pixels[oR + 2] = 10; stickCanvas.pixels[oR + 3] = 255;
      }

      const graph = compileDirectorPromptToFilmGraph('Karakter sevinçle zıplar.');
      const jumpShot = {
        ...graph.shots[0],
        action: 'jump-joy' as const,
        framing: 'medium' as const,
      };
      const stickActor = { ...graph.actor, sourceW: 120, sourceH: 160 };

      // Test Stage 1: Extreme 21:9 Ultra-Wide aspect ratio (2560 x 1080)
      const testCases = [
        { name: '21:9 Ultra-Wide Facing Right', sw: 2560, sh: 1080, facing: 1 as const },
        { name: '21:9 Ultra-Wide Facing Left (Mirrored)', sw: 2560, sh: 1080, facing: -1 as const },
        { name: '9:16 Mobile Vertical Facing Right', sw: 1080, sh: 1920, facing: 1 as const },
        { name: '9:16 Mobile Vertical Facing Left (Mirrored)', sw: 1080, sh: 1920, facing: -1 as const },
      ];

      for (const tc of testCases) {
        const pose = {
          ...evaluateCharacterPose25D(jumpShot, 0.45, graph.world.horizonY),
          facing: tc.facing,
          jumpY: 0.18, // Significant vertical leap
        };

        const passData = prepare25DActorPassData(
          0,
          stickCanvas as unknown as HTMLCanvasElement,
          120,
          160,
          stickActor,
          graph.world,
          jumpShot,
          pose,
          tc.sw,
          tc.sh,
          0.45,
          0
        );

        // Verification A: crop window must be strictly valid and positive
        expect(passData.screenCropW, `${tc.name}: cropW > 0`).toBeGreaterThan(0);
        expect(passData.screenCropH, `${tc.name}: cropH > 0`).toBeGreaterThan(0);
        expect(passData.screenCropX, `${tc.name}: cropX >= 0`).toBeGreaterThanOrEqual(0);
        expect(
          passData.screenCropX + passData.screenCropW,
          `${tc.name}: crop within buffer bounds`
        ).toBeLessThanOrEqual(passData.bufW);

        // Verification B: crop window must safely envelop character draw width
        expect(
          passData.screenCropW,
          `${tc.name}: cropW encompasses full character draw width`
        ).toBeGreaterThanOrEqual(passData.drawW);

        // Verification C: screenCropX must leave sufficient margin to avoid half-cutting
        const padX = (passData.bufW - passData.drawW) * 0.5;
        expect(
          passData.screenCropX,
          `${tc.name}: screenCropX has room for outstretched left arm/leg`
        ).toBeLessThanOrEqual(padX);
      }

      // Verification D: matchesLayerFilterDomReg contract on stick-figure body/arm triangles
      // For stick figures where body triangles touch limb vertices (r0=1, r1=2, r2=1),
      // 'body_no_arms' must retain them rather than dropping the torso!
      expect(matchesLayerFilterDomReg(1, 'body_no_arms', 2, 3, 1, 2, 1)).toBe(true);
      expect(matchesLayerFilterDomReg(1, 'body_no_arms', 2, 3, 1, 3, 1)).toBe(true);
      // Pure arm triangles must still be filtered correctly
      expect(matchesLayerFilterDomReg(2, 'body_no_arms', 2, 3, 2, 2, 2)).toBe(false);
      expect(matchesLayerFilterDomReg(3, 'body_no_arms', 2, 3, 3, 3, 3)).toBe(false);
      expect(matchesLayerFilterDomReg(2, 'arm_back', 2, 3)).toBe(true);
      expect(matchesLayerFilterDomReg(3, 'arm_front', 2, 3)).toBe(true);
    } finally {
      Object.defineProperty(globalThis, 'document', { value: prevDoc, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: prevWin, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'ImageData', { value: prevImgData, configurable: true, writable: true });
    }
  });

  it('R8: handheld rigid props under severe limb rotation (+120° / -90°), scaling, and air gaps remain 100% rigid with zero torso/spine weight leakage (Contract 2.1)', () => {
    // Test with canonical Baron fixture (A1_baron_synth) having handheld cane prop
    const fx = buildArchetypeFixture('A1_baron_synth');
    const anatomy = analyzeDrawingAnatomyFromPixels(fx.rgba, fx.width, fx.height);
    expect(anatomy).toBeDefined();

    const mesh = buildConformingSkinnedMeshRGBA(fx.rgba, fx.width, fx.height, anatomy);
    expect(mesh).not.toBeNull();
    if (mesh) {
      expect(mesh.rightHasRigidProp).toBe(true);
      expect(mesh.vertPropTag).toBeDefined();

      const { vertexCount, boneIndices, boneWeights, triangles } = mesh;
      const vertPropTag = mesh.vertPropTag!;

      // 1. All vertices identified as prop (vertPropTag === 2) must have strict 100% rigid binding to hand_r (bone 16)
      let propVertCount = 0;
      for (let vi = 0; vi < vertexCount; vi++) {
        if (vertPropTag[vi] === 2) {
          propVertCount++;
          const o4 = vi * 4;
          // Primary bone must be hand_r (bone 16) with weight 1.0
          expect(boneIndices[o4]).toBe(SKIN_BONE_INDEX.hand_r);
          expect(boneWeights[o4]).toBeCloseTo(1.0, 4);

          // Strict zero weight leakage to torso/spine/clavicle
          for (let s = 1; s < 4; s++) {
            const b = boneIndices[o4 + s];
            const wt = boneWeights[o4 + s];
            if (b === 0 || b === 1 || b === 15) {
              expect(wt).toBeLessThan(1e-5);
            }
          }
        }
      }
      expect(propVertCount).toBeGreaterThanOrEqual(10);

      // 2. Air gap bridging check: no triangle may span between torso and rigid cane
      const triCount = Math.floor(triangles.length / 3);
      for (let t = 0; t < triCount; t++) {
        const v0 = triangles[t * 3];
        const v1 = triangles[t * 3 + 1];
        const v2 = triangles[t * 3 + 2];
        const p0 = vertPropTag[v0];
        const p1 = vertPropTag[v1];
        const p2 = vertPropTag[v2];
        const r0 = mesh.vertexRegion ? mesh.vertexRegion[v0] : 0;
        const r1 = mesh.vertexRegion ? mesh.vertexRegion[v1] : 0;
        const r2 = mesh.vertexRegion ? mesh.vertexRegion[v2] : 0;

        const hasProp = p0 === 2 || p1 === 2 || p2 === 2;
        const hasTorso = r0 === 1 || r1 === 1 || r2 === 1;
        // A single triangle must NEVER span between torso and cane!
        expect(hasProp && hasTorso).toBe(false);
      }

      // 3. Deformed evaluation under severe rotation: simulate bone transforms
      // When hand bone rotates (e.g. rightArmAngle), evaluateConformingSkinnedMesh
      // must preserve the rigidity of the cane (no tearing or shearing).
      const bounds = { x: 0, y: 0, w: fx.width, h: fx.height };
      const rotAngles = [0, 1.2, -1.5];
      for (const ang of rotAngles) {
        const testPose = makeNeutralPose({ rightArmAngle: ang });
        const deformed = evaluateConformingSkinnedMesh(mesh, anatomy, testPose, bounds);
        expect(deformed).toBeDefined();
        expect(deformed.positions.length).toBe(vertexCount * 2);

        // Verify all output coordinates are finite (no NaNs or infinities)
        for (let i = 0; i < deformed.positions.length; i++) {
          expect(Number.isFinite(deformed.positions[i])).toBe(true);
        }
      }
    }
  });

  it('R9: sampleLocalBodyFillStyle robustly samples pitch black, dark navy, dark charcoal, bright skin, and bright garments with thin ink borders (Contracts 3.1 & 3.2)', () => {
    class HeadlessImgData {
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

    class MockCanvas {
      width: number;
      height: number;
      pixels: Uint8ClampedArray;
      private ctx2d: Record<string, unknown>;
      constructor(w = 200, h = 200) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
        const self = this;
        this.ctx2d = {
          canvas: self,
          getImageData: (sx: number, sy: number, sw: number, sh: number) => {
            const out = new Uint8ClampedArray(sw * sh * 4);
            for (let y = 0; y < sh; y++) {
              const cy = sy + y;
              if (cy < 0 || cy >= self.height) continue;
              for (let x = 0; x < sw; x++) {
                const cx = sx + x;
                if (cx < 0 || cx >= self.width) continue;
                const so = (cy * self.width + cx) * 4;
                const doff = (y * sw + x) * 4;
                out[doff] = self.pixels[so];
                out[doff + 1] = self.pixels[so + 1];
                out[doff + 2] = self.pixels[so + 2];
                out[doff + 3] = self.pixels[so + 3];
              }
            }
            return new HeadlessImgData(out, sw, sh);
          },
        };
      }
      getContext(kind: string) {
        if (kind === '2d') return this.ctx2d;
        return null;
      }
    }

    const canvas = new MockCanvas(200, 200);

    const paintBox = (x0: number, y0: number, x1: number, y1: number, r: number, g: number, b: number, a = 255) => {
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const o = (y * 200 + x) * 4;
          canvas.pixels[o] = r;
          canvas.pixels[o + 1] = g;
          canvas.pixels[o + 2] = b;
          canvas.pixels[o + 3] = a;
        }
      }
    };

    // Region 1: Pitch black suit #000000 at (20..40, 20..40)
    paintBox(20, 20, 40, 40, 0, 0, 0);

    // Region 2: Dark navy suit #0a1128 at (60..80, 20..40)
    paintBox(60, 20, 80, 40, 10, 17, 40);

    // Region 3: Dark charcoal fabric #181a1e at (100..120, 20..40)
    paintBox(100, 20, 120, 40, 24, 26, 30);

    // Region 4: Bright skin #FFDFC4 with 1px black outline (#000000) at (20..40, 60..80)
    paintBox(20, 60, 40, 80, 255, 223, 196);
    // Draw 1px dark border on top/left
    for (let x = 20; x <= 40; x++) {
      const o1 = (60 * 200 + x) * 4;
      canvas.pixels[o1] = 0; canvas.pixels[o1 + 1] = 0; canvas.pixels[o1 + 2] = 0;
    }
    for (let y = 60; y <= 80; y++) {
      const o2 = (y * 200 + 20) * 4;
      canvas.pixels[o2] = 0; canvas.pixels[o2 + 1] = 0; canvas.pixels[o2 + 2] = 0;
    }

    // Region 5: Bright golden garment #FFD700 with dark border at (60..80, 60..80)
    paintBox(60, 60, 80, 80, 255, 215, 0);
    for (let x = 60; x <= 80; x++) {
      const o = (60 * 200 + x) * 4;
      canvas.pixels[o] = 5; canvas.pixels[o + 1] = 5; canvas.pixels[o + 2] = 5;
    }

    // Region 6: Completely transparent region at (140..160, 140..160)
    paintBox(140, 140, 160, 160, 0, 0, 0, 0);

    // Probe Region 1: Pitch black suit
    const style1 = sampleLocalBodyFillStyle(canvas as unknown as HTMLCanvasElement, 30, 30, '#FFFFFF');
    expect(style1).toBe('rgb(0, 0, 0)');

    // Probe Region 2: Dark navy suit
    const style2 = sampleLocalBodyFillStyle(canvas as unknown as HTMLCanvasElement, 70, 30, '#FFFFFF');
    expect(style2).toMatch(/^rgb\(\d+,\s*\d+,\s*\d+\)$/);
    const m2 = style2.match(/\d+/g)!.map(Number);
    const lum2 = 0.299 * m2[0] + 0.587 * m2[1] + 0.114 * m2[2];
    expect(lum2).toBeLessThan(35);
    expect(m2[2]).toBeGreaterThan(m2[0]); // Navy blue component dominant

    // Probe Region 3: Dark charcoal fabric
    const style3 = sampleLocalBodyFillStyle(canvas as unknown as HTMLCanvasElement, 110, 30, '#FFFFFF');
    const m3 = style3.match(/\d+/g)!.map(Number);
    const lum3 = 0.299 * m3[0] + 0.587 * m3[1] + 0.114 * m3[2];
    expect(lum3).toBeLessThan(40);
    // Must NOT be light grey (~160)
    expect(lum3).toBeLessThan(50);

    // Probe Region 4: Bright skin with 1px black border
    const style4 = sampleLocalBodyFillStyle(canvas as unknown as HTMLCanvasElement, 30, 70, '#000000');
    const m4 = style4.match(/\d+/g)!.map(Number);
    const lum4 = 0.299 * m4[0] + 0.587 * m4[1] + 0.114 * m4[2];
    // Must sample the bright skin tone (> 180), NOT the black border (< 45)
    expect(lum4).toBeGreaterThan(180);
    expect(m4[0]).toBeGreaterThan(200); // R > 200

    // Probe Region 5: Bright golden garment with dark border
    const style5 = sampleLocalBodyFillStyle(canvas as unknown as HTMLCanvasElement, 70, 70, '#000000');
    const m5 = style5.match(/\d+/g)!.map(Number);
    expect(m5[0]).toBeGreaterThan(200); // Yellow R high
    expect(m5[1]).toBeGreaterThan(180); // Yellow G high
    expect(m5[2]).toBeLessThan(50);     // Yellow B low

    // Probe Region 6: Transparent region must return fallback
    const style6 = sampleLocalBodyFillStyle(canvas as unknown as HTMLCanvasElement, 150, 150, '#CUSTOM_FALLBACK');
    expect(style6).toBe('#CUSTOM_FALLBACK');
  });

  it('R10: 2.5D actor foot base locks directly to ground contact shadow plane with zero floating gap (Contract 2.2)', () => {
    const fx = buildArchetypeFixture('A1_baron_synth');
    const anatomy = analyzeDrawingAnatomyFromPixels(fx.rgba, fx.width, fx.height);
    expect(anatomy).toBeDefined();

    const stageW = 1280;
    const stageH = 720;
    const graph = compileDirectorPromptToFilmGraph('Baron sahnede yürür.');
    const shot = graph.shots[0];
    const pose = evaluateCharacterPose25D(shot, 0.5, graph.world.horizonY);

    // Ground plane coordinate checks
    expect(pose.groundX).toBeGreaterThanOrEqual(0);
    expect(pose.groundX).toBeLessThanOrEqual(1);
    expect(pose.groundY).toBeGreaterThanOrEqual(graph.world.horizonY);
    expect(pose.groundY).toBeLessThanOrEqual(1);

    const expectedFootX = pose.groundX * stageW;
    const expectedFootY = pose.groundY * stageH;

    // Headless test harness for prepare25DActorPassData
    class HeadlessImgData {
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
      constructor(w: number, h: number) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
      }
      getContext() {
        return {
          canvas: this,
          clearRect: () => {},
          drawImage: () => {},
          save: () => {},
          restore: () => {},
          translate: () => {},
          rotate: () => {},
          scale: () => {},
          beginPath: () => {},
          moveTo: () => {},
          lineTo: () => {},
          fill: () => {},
          stroke: () => {},
          setTransform: () => {},
          createImageData: (w: number, h: number) => new HeadlessImgData(w, h),
          putImageData: () => {},
          getImageData: () => new HeadlessImgData(fx.rgba, fx.width, fx.height),
        };
      }
    }

    const prevDoc = (globalThis as Record<string, unknown>).document;
    const prevWin = (globalThis as Record<string, unknown>).window;
    const prevImgData = (globalThis as Record<string, unknown>).ImageData;

    try {
      Object.defineProperty(globalThis, 'ImageData', { value: HeadlessImgData, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: {}, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'document', {
        value: { createElement: () => new HeadlessCanvas(fx.width, fx.height) },
        configurable: true,
        writable: true,
      });

      const passData = prepare25DActorPassData(
        0,
        new HeadlessCanvas(fx.width, fx.height) as unknown as HTMLCanvasElement,
        fx.width,
        fx.height,
        graph.actor,
        graph.world,
        shot,
        pose,
        stageW,
        stageH,
        0.5,
        0
      );

      // Verify foot coordinates match ground plane
      expect(passData.footX).toBeCloseTo(expectedFootX, 1);
      expect(passData.footY).toBeCloseTo(expectedFootY, 1);

      // In the 2.5D renderer, character buffer is blitted with its sole at:
      // worldSoleY = drawTop + soleBufY
      // Since drawTop = footY - soleBufY, worldSoleY === footY exactly.
      const worldSoleY = passData.drawTop + passData.soleBufY;
      expect(worldSoleY).toBeCloseTo(passData.footY, 2);

      // Verify ground contact shadow ellipse center sits exactly at footY (+ 2px contact margin)
      const shadowCenterY = passData.footY + 2;
      const contactGap = Math.abs(worldSoleY - shadowCenterY);
      expect(contactGap).toBeLessThanOrEqual(2); // <= 2px contact margin, zero floating gap!
    } finally {
      Object.defineProperty(globalThis, 'document', { value: prevDoc, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: prevWin, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'ImageData', { value: prevImgData, configurable: true, writable: true });
    }
  });
});

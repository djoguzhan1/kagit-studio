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
  renderPass4Composite,
  resetWebGL2RendererForTests,
} from '../webglSkinnedRenderer';
import {
  compileDirectorPromptToFilmGraph,
  evaluateCharacterPose25D,
  prepare25DActorPassData,
} from '../film25dEngine';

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
});

import { afterEach, describe, expect, it } from 'vitest';
import {
  compileDirectorPromptToFilmGraph,
  computeSceneOpticsMatrices,
  evaluateCharacterPose25D,
  prepare25DActorPassData,
} from '../film25dEngine';
import {
  resetWebGL2RendererForTests,
} from '../webglSkinnedRenderer';
import {
  packSceneOpticsBlock,
  SCENE_OPTICS_BLOCK_FLOATS,
} from '../level1RelightingPass';

function createSceneOpticsTrackingWebGL2Spy() {
  let nextId = 1;
  const capturedSceneOpticsUploads: Float32Array[] = [];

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
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    UNSIGNED_BYTE: 0x1401,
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
    TEXTURE_MAG_FILTER: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    REPEAT: 0x2901,
    LINEAR: 0x2601,
    NEAREST: 0x2600,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
    FRAMEBUFFER: 0x8d40,
    READ_FRAMEBUFFER: 0x8ca8,
    DRAW_FRAMEBUFFER: 0x8ca9,
    RENDERBUFFER: 0x8d41,
    FRAMEBUFFER_COMPLETE: 0x8cd5,
    COLOR_ATTACHMENT0: 0x8ce0,
    COLOR_ATTACHMENT1: 0x8ce1,
    COLOR_ATTACHMENT2: 0x8ce2,
    COLOR_BUFFER_BIT: 0x4000,
    MAX_SAMPLES: 0x8d57,
    TRIANGLE_STRIP: 0x0005,
    TRIANGLES: 0x0004,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    SCISSOR_TEST: 0x0c11,
    CCW: 0x0901,
    LEQUAL: 0x0203,
    ONE: 1,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    TEXTURE0: 0x84c0,
    isContextLost: () => false,
    getError: () => 0,
    getExtension: () => ({}),
    getParameter: (p: number) => (p === 0x8d57 ? 0 : 256),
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
    getProgramInfoLog: () => '',
    getShaderInfoLog: () => '',
    useProgram: () => {},
    getUniformLocation: () => ({ id: nextId++ }),
    getUniformBlockIndex: () => 0,
    uniformBlockBinding: () => {},
    uniform1i: () => {},
    uniform1f: () => {},
    uniform2f: () => {},
    uniform2i: () => {},
    uniform3f: () => {},
    uniform4f: () => {},
    uniform4fv: () => {},
    createBuffer: () => ({ id: nextId++ }),
    deleteBuffer: () => {},
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    bufferSubData: (_target: number, _offset: number, data: ArrayBufferView) => {
      if (data instanceof Float32Array && data.length === SCENE_OPTICS_BLOCK_FLOATS) {
        capturedSceneOpticsUploads.push(new Float32Array(data));
      }
    },
    bindBufferRange: () => {},
    createVertexArray: () => ({ id: nextId++ }),
    deleteVertexArray: () => {},
    bindVertexArray: () => {},
    enableVertexAttribArray: () => {},
    disableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribIPointer: () => {},
    vertexAttrib4f: () => {},
    vertexAttribI4ui: () => {},
    createTexture: () => ({ id: nextId++ }),
    deleteTexture: () => {},
    activeTexture: () => {},
    bindTexture: () => {},
    texParameteri: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    pixelStorei: () => {},
    createFramebuffer: () => ({ id: nextId++ }),
    deleteFramebuffer: () => {},
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    checkFramebufferStatus: () => 0x8cd5,
    createRenderbuffer: () => ({ id: nextId++ }),
    deleteRenderbuffer: () => {},
    bindRenderbuffer: () => {},
    renderbufferStorageMultisample: () => {},
    blitFramebuffer: () => {},
    invalidateFramebuffer: () => {},
    drawBuffers: () => {},
    viewport: () => {},
    scissor: () => {},
    frontFace: () => {},
    enable: () => {},
    disable: () => {},
    depthMask: () => {},
    depthFunc: () => {},
    blendFunc: () => {},
    blendFuncSeparate: () => {},
    clearColor: () => {},
    clear: () => {},
    drawArrays: () => {},
    drawElements: () => {},
    readPixels: () => {},
  };

  return {
    gl: gl as unknown as WebGL2RenderingContext,
    capturedSceneOpticsUploads,
  };
}

describe('Mini Film 2.5D offscreen charBuf FBO-local projection', () => {
  afterEach(() => {
    resetWebGL2RendererForTests();
  });

  it('prepare25DActorPassData uses FBO-local projection (u_cameraParams.w === 0 and identity viewProj/model) even when full-scene sceneOptics is provided', () => {
    const origDoc = globalThis.document;
    const origWin = globalThis.window;
    const origGl = (globalThis as Record<string, unknown>).WebGL2RenderingContext;
    const origImgData = (globalThis as Record<string, unknown>).ImageData;

    const spy = createSceneOpticsTrackingWebGL2Spy();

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
          save() {},
          restore() {},
          translate() {},
          rotate() {},
          scale() {},
          transform() {},
          setTransform() {},
          resetTransform() {},
          beginPath() {},
          closePath() {},
          moveTo() {},
          lineTo() {},
          quadraticCurveTo() {},
          bezierCurveTo() {},
          arc() {},
          ellipse() {},
          rect() {},
          roundRect() {},
          clip() {},
          fill() {},
          stroke() {},
          clearRect() {},
          fillRect() {},
          strokeRect() {},
          setLineDash() {},
          fillText() {},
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
      Object.defineProperty(globalThis, 'WebGL2RenderingContext', {
        value: function WebGL2RenderingContext() {},
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, 'ImageData', {
        value: HeadlessImgData,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, 'window', {
        value: {},
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, 'document', {
        value: { createElement: () => new HeadlessCanvas(128, 128) },
        configurable: true,
        writable: true,
      });

      const srcC = new HeadlessCanvas(240, 240);
      const fillBox = (x0: number, y0: number, x1: number, y1: number, r: number, g: number, b: number) => {
        for (let y = Math.floor(y0 * 240); y <= Math.ceil(y1 * 240); y++) {
          for (let x = Math.floor(x0 * 240); x <= Math.ceil(x1 * 240); x++) {
            const o = (y * 240 + x) * 4;
            srcC.pixels[o] = r;
            srcC.pixels[o + 1] = g;
            srcC.pixels[o + 2] = b;
            srcC.pixels[o + 3] = 255;
          }
        }
      };
      fillBox(0.38, 0.08, 0.62, 0.28, 240, 210, 184);
      fillBox(0.32, 0.30, 0.68, 0.62, 46, 82, 148);
      fillBox(0.05, 0.32, 0.30, 0.60, 200, 88, 66);
      fillBox(0.70, 0.32, 0.95, 0.60, 200, 88, 66);
      fillBox(0.36, 0.62, 0.48, 0.94, 42, 46, 58);
      fillBox(0.52, 0.62, 0.64, 0.94, 42, 46, 58);

      const graph = compileDirectorPromptToFilmGraph('Kahraman koşar.');
      const shot = graph.shots[0];
      const pose = evaluateCharacterPose25D(shot, 0.45, graph.world.horizonY);

      const sceneOptics = computeSceneOpticsMatrices(
        { camX: 0.5, camY: 0.5, camZoom: 1.25, tiltRad: 0, dofStrength: 0 },
        graph.world,
        1280,
        720
      );
      // Verify full-scene sceneOptics indeed has cameraParams.w === 1 and non-identity viewProj
      expect(sceneOptics.cameraParams[3]).toBe(1);
      expect(sceneOptics.viewProjMatrix[0]).not.toBe(1);

      // Verify packSceneOpticsBlock for renderSceneGraphPass1To4 still preserves cameraParams.w === 1
      const fullSceneUbo = new Float32Array(SCENE_OPTICS_BLOCK_FLOATS);
      packSceneOpticsBlock(
        {
          viewProjMatrix: sceneOptics.viewProjMatrix,
          modelMatrix: sceneOptics.modelMatrix,
          groundHomographyInv: sceneOptics.groundHomographyInv,
          cameraParams: sceneOptics.cameraParams,
          dofParams: sceneOptics.dofParams,
          lightDir: [0.3, -0.5, 0.6, sceneOptics.groundY],
          groundY: sceneOptics.groundY,
          bounds: { x: 0, y: 0, w: 1280, h: 720 },
          stylizationMode: 1,
        },
        fullSceneUbo
      );
      expect(fullSceneUbo[51]).toBe(1);

      const passData = prepare25DActorPassData(
        0,
        srcC as unknown as HTMLCanvasElement,
        240,
        240,
        graph.actor,
        graph.world,
        shot,
        pose,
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
        {
          preferGpuSkinning: true,
          submitWebGL2: true,
          sceneOptics,
          viewProjMatrix: sceneOptics.viewProjMatrix,
          modelMatrix: sceneOptics.modelMatrix,
          groundHomographyInv: sceneOptics.groundHomographyInv,
        }
      );

      expect(passData.gpuActorDraw).toBeTruthy();
      expect(passData.gpuActorDraw!.submittedToWebGL2).toBe(true);
      expect(spy.capturedSceneOpticsUploads.length).toBeGreaterThan(0);

      for (const ubo of spy.capturedSceneOpticsUploads) {
        // u_cameraParams.w (index 51) MUST be 0 so VERT_ES300_SRC uses FBO-local projection
        expect(ubo[51]).toBe(0);
        // u_viewProj (indices 0..15) and u_model (indices 16..31) MUST be identity
        expect(ubo[0]).toBe(1);
        expect(ubo[5]).toBe(1);
        expect(ubo[10]).toBe(1);
        expect(ubo[15]).toBe(1);
        expect(ubo[12]).toBe(0);
        expect(ubo[13]).toBe(0);
        expect(ubo[16]).toBe(1);
        expect(ubo[21]).toBe(1);
      }
    } finally {
      Object.defineProperty(globalThis, 'document', { value: origDoc, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: origWin, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'WebGL2RenderingContext', { value: origGl, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'ImageData', { value: origImgData, configurable: true, writable: true });
    }
  });
});

import { describe, expect, it, vi } from 'vitest';
import {
  bindStaticGpuSkinVaoAttributes,
  GPU_SKIN_ATTR,
  STATIC_GPU_VERTEX_STRIDE_L1_BYTES,
} from '../webglResourcePool';

interface MockGlCalls {
  enabledAttribs: number[];
  disabledAttribs: number[];
  vertexAttribPointers: Array<{
    index: number;
    size: number;
    type: number;
    normalized: boolean;
    stride: number;
    offset: number;
  }>;
  vertexAttribIPointers: Array<{
    index: number;
    size: number;
    type: number;
    stride: number;
    offset: number;
  }>;
  vertexAttribI4uiCalls: Array<{
    index: number;
    x: number;
    y: number;
    z: number;
    w: number;
  }>;
  vertexAttrib2fCalls: Array<{
    index: number;
    x: number;
    y: number;
  }>;
  vertexAttrib4fCalls: Array<{
    index: number;
    x: number;
    y: number;
    z: number;
    w: number;
  }>;
  boundBuffers: Array<{ target: number; buffer: unknown }>;
  boundVaos: unknown[];
}

function createMockWebGL2Context(): { gl: WebGL2RenderingContext; calls: MockGlCalls } {
  const calls: MockGlCalls = {
    enabledAttribs: [],
    disabledAttribs: [],
    vertexAttribPointers: [],
    vertexAttribIPointers: [],
    vertexAttribI4uiCalls: [],
    vertexAttrib2fCalls: [],
    vertexAttrib4fCalls: [],
    boundBuffers: [],
    boundVaos: [],
  };

  const gl = {
    FLOAT: 0x1406,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_BYTE: 0x1401,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,

    bindVertexArray: vi.fn((vao: unknown) => {
      calls.boundVaos.push(vao);
    }),
    bindBuffer: vi.fn((target: number, buffer: unknown) => {
      calls.boundBuffers.push({ target, buffer });
    }),
    enableVertexAttribArray: vi.fn((index: number) => {
      calls.enabledAttribs.push(index);
    }),
    disableVertexAttribArray: vi.fn((index: number) => {
      calls.disabledAttribs.push(index);
    }),
    vertexAttribPointer: vi.fn(
      (
        index: number,
        size: number,
        type: number,
        normalized: boolean,
        stride: number,
        offset: number
      ) => {
        calls.vertexAttribPointers.push({ index, size, type, normalized, stride, offset });
      }
    ),
    vertexAttribIPointer: vi.fn(
      (index: number, size: number, type: number, stride: number, offset: number) => {
        calls.vertexAttribIPointers.push({ index, size, type, stride, offset });
      }
    ),
    vertexAttribI4ui: vi.fn((index: number, x: number, y: number, z: number, w: number) => {
      calls.vertexAttribI4uiCalls.push({ index, x, y, z, w });
    }),
    vertexAttrib2f: vi.fn((index: number, x: number, y: number) => {
      calls.vertexAttrib2fCalls.push({ index, x, y });
    }),
    vertexAttrib4f: vi.fn((index: number, x: number, y: number, z: number, w: number) => {
      calls.vertexAttrib4fCalls.push({ index, x, y, z, w });
    }),
  } as unknown as WebGL2RenderingContext;

  return { gl, calls };
}

describe('Milestone 1: WebGL2 Attribute Location 10 (a_joints2) Generic Integer Conformance', () => {
  const mockVao = { kind: 'vao' } as unknown as WebGLVertexArrayObject;
  const mockVboStatic = { kind: 'vbo_static' } as unknown as WebGLBuffer;
  const mockVboUntangle = { kind: 'vbo_untangle' } as unknown as WebGLBuffer;
  const mockIbo = { kind: 'ibo' } as unknown as WebGLBuffer;

  it('1. correctly identifies constant integer attribute location for JOINTS2 as 10 and WEIGHTS2 as 9', () => {
    expect(GPU_SKIN_ATTR.JOINTS2).toBe(10);
    expect(GPU_SKIN_ATTR.WEIGHTS2).toBe(9);
    expect(GPU_SKIN_ATTR.UNTANGLE_DELTA).toBe(11);
  });

  it('2. when useK8 === false (K=4 humanoid/creature), explicitly disables WEIGHTS2 and JOINTS2 and invokes gl.vertexAttribI4ui(JOINTS2, 0, 0, 0, 0) to prevent GL_INVALID_OPERATION 1282', () => {
    const { gl, calls } = createMockWebGL2Context();

    bindStaticGpuSkinVaoAttributes(
      gl,
      mockVao,
      mockVboStatic,
      mockVboUntangle,
      mockIbo,
      false, // isLevel2
      false, // useK8 === false
      false  // untangleActive
    );

    // WEIGHTS2 (loc 9) and JOINTS2 (loc 10) must be disabled
    expect(calls.disabledAttribs).toContain(GPU_SKIN_ATTR.WEIGHTS2);
    expect(calls.disabledAttribs).toContain(GPU_SKIN_ATTR.JOINTS2);
    expect(calls.enabledAttribs).not.toContain(GPU_SKIN_ATTR.JOINTS2);
    expect(calls.enabledAttribs).not.toContain(GPU_SKIN_ATTR.WEIGHTS2);

    // Critical WebGL2 ES 3.0 (§2.9.6) conformance:
    // Disabled integer attribute `uvec4 a_joints2` MUST have integer generic data format.
    // gl.vertexAttribI4ui(10, 0, 0, 0, 0) must be called so GPU driver does not trigger GL_INVALID_OPERATION!
    // Both WEIGHTS2 (float) and JOINTS2 (int) generic values initialized to zero
    expect(gl.vertexAttrib4f).toHaveBeenCalledWith(GPU_SKIN_ATTR.WEIGHTS2, 0, 0, 0, 0);
    expect(gl.vertexAttribI4ui).toHaveBeenCalledWith(GPU_SKIN_ATTR.JOINTS2, 0, 0, 0, 0);
    const i4uiCall = calls.vertexAttribI4uiCalls.find(
      (c) => c.index === GPU_SKIN_ATTR.JOINTS2
    );
    expect(i4uiCall).toBeDefined();
    expect(i4uiCall).toEqual({ index: 10, x: 0, y: 0, z: 0, w: 0 });
  });

  it('3. when useK8 === false and isLevel2 === true, also maintains gl.vertexAttribI4ui(JOINTS2, 0, 0, 0, 0) integer safety', () => {
    const { gl, calls } = createMockWebGL2Context();

    bindStaticGpuSkinVaoAttributes(
      gl,
      mockVao,
      mockVboStatic,
      mockVboUntangle,
      mockIbo,
      true,  // isLevel2
      false, // useK8 === false
      false
    );

    expect(calls.disabledAttribs).toContain(GPU_SKIN_ATTR.WEIGHTS2);
    expect(calls.disabledAttribs).toContain(GPU_SKIN_ATTR.JOINTS2);
    expect(calls.enabledAttribs).not.toContain(GPU_SKIN_ATTR.JOINTS2);

    // L2 attributes enabled
    expect(calls.enabledAttribs).toContain(GPU_SKIN_ATTR.SMOOTH_NORMAL);
    expect(calls.enabledAttribs).toContain(GPU_SKIN_ATTR.RELIEF_META);

    // Location 10 integer generic value strictly initialized
    // Both WEIGHTS2 (float) and JOINTS2 (int) generic values initialized to zero
    expect(gl.vertexAttrib4f).toHaveBeenCalledWith(GPU_SKIN_ATTR.WEIGHTS2, 0, 0, 0, 0);
    expect(gl.vertexAttribI4ui).toHaveBeenCalledWith(GPU_SKIN_ATTR.JOINTS2, 0, 0, 0, 0);
  });

  it('4. when useK8 === true (K=8 avatar/dense rig), enables both WEIGHTS2 and JOINTS2 without calling vertexAttribI4ui', () => {
    const { gl, calls } = createMockWebGL2Context();

    bindStaticGpuSkinVaoAttributes(
      gl,
      mockVao,
      mockVboStatic,
      mockVboUntangle,
      mockIbo,
      false, // isLevel2
      true,  // useK8 === true
      false
    );

    // Enabled attributes must include WEIGHTS2 (9) and JOINTS2 (10)
    expect(calls.enabledAttribs).toContain(GPU_SKIN_ATTR.WEIGHTS2);
    expect(calls.enabledAttribs).toContain(GPU_SKIN_ATTR.JOINTS2);
    expect(calls.disabledAttribs).not.toContain(GPU_SKIN_ATTR.JOINTS2);
    expect(calls.disabledAttribs).not.toContain(GPU_SKIN_ATTR.WEIGHTS2);

    // JOINTS2 must be bound via integer pointer vertexAttribIPointer
    const joints2Pointer = calls.vertexAttribIPointers.find(
      (p) => p.index === GPU_SKIN_ATTR.JOINTS2
    );
    expect(joints2Pointer).toBeDefined();
    expect(joints2Pointer?.size).toBe(4);
    expect(joints2Pointer?.type).toBe(gl.UNSIGNED_SHORT);
    expect(joints2Pointer?.offset).toBe(STATIC_GPU_VERTEX_STRIDE_L1_BYTES + 16);

    // WEIGHTS2 must be bound via float pointer vertexAttribPointer
    const weights2Pointer = calls.vertexAttribPointers.find(
      (p) => p.index === GPU_SKIN_ATTR.WEIGHTS2
    );
    expect(weights2Pointer).toBeDefined();
    expect(weights2Pointer?.size).toBe(4);
    expect(weights2Pointer?.type).toBe(gl.FLOAT);
    expect(weights2Pointer?.offset).toBe(STATIC_GPU_VERTEX_STRIDE_L1_BYTES);
  });

  it('5. binds and unbinds the target VAO cleanly during configuration', () => {
    const { gl, calls } = createMockWebGL2Context();

    bindStaticGpuSkinVaoAttributes(
      gl,
      mockVao,
      mockVboStatic,
      mockVboUntangle,
      mockIbo,
      false,
      false,
      false
    );

    expect(calls.boundVaos[0]).toBe(mockVao);
    expect(calls.boundVaos[calls.boundVaos.length - 1]).toBeNull();
  });
});

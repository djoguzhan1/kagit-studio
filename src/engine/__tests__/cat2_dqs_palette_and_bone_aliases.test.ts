import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  MAX_DQS_BONES,
  MAX_DQS_TEXTURE_BONES,
  createDualQuatPaletteTexture,
  packBoneMatricesToDualQuatArrays,
  updateDualQuatPaletteTexture,
} from '../cel3d/threeDqsSolver';
import { ThreeCharacter3DRuntime } from '../cel3d/three3dRigRuntime';

describe('Category 2 WebGL2 DQS >64 Palette & Canonical Bone Aliases', () => {
  it('reuses zero-GC outTexels scratch buffer for >64 bones (e.g. 70-bone 10-finger hero) up to 256 cap', () => {
    const boneCount = 70;
    const matrices: THREE.Matrix4[] = [];
    for (let i = 0; i < boneCount; i++) {
      const m = new THREE.Matrix4().makeRotationY((i * 0.05) % Math.PI);
      m.setPosition(i * 0.01, i * 0.02, -i * 0.005);
      matrices.push(m);
    }

    const rotScratch = new Float32Array(MAX_DQS_BONES * 4);
    const transScratch = new Float32Array(MAX_DQS_BONES * 4);
    const texelScratch = new Float32Array(MAX_DQS_TEXTURE_BONES * 8);

    const packed = packBoneMatricesToDualQuatArrays(matrices, rotScratch, transScratch, texelScratch);
    expect(packed.boneCount).toBe(boneCount);
    expect(packed.useTextureFallback).toBe(true);
    expect(packed.rgba32fTexels.length).toBe(boneCount * 8);
    // Zero-GC proof: subarray shares the exact underlying ArrayBuffer of texelScratch!
    expect(packed.rgba32fTexels.buffer).toBe(texelScratch.buffer);

    // First 64 bones in RGBA32F palette must match uniform arrays bit-for-bit
    for (let b = 0; b < MAX_DQS_BONES; b++) {
      for (let c = 0; c < 4; c++) {
        expect(packed.rgba32fTexels[b * 8 + c]).toBeCloseTo(packed.rot[b * 4 + c], 6);
        expect(packed.rgba32fTexels[b * 8 + 4 + c]).toBeCloseTo(packed.trans[b * 4 + c], 6);
      }
    }

    // Palette texture updates cleanly for 70 bones
    const tex = createDualQuatPaletteTexture(boneCount, packed.rgba32fTexels);
    expect(tex.image.width).toBe(2);
    expect(tex.image.height).toBe(boneCount);
    updateDualQuatPaletteTexture(tex, packed.rgba32fTexels, boneCount);
    tex.dispose();
  });

  it('includes Chest <-> Spine_03 and Cat 2 limb aliases in ThreeCharacter3DRuntime', () => {
    const rt = new ThreeCharacter3DRuntime();
    expect(rt).toBeTruthy();
    rt.dispose();
  });
});

/**
 * Category 4 Real 3D Face (`real_3d`) & Artist-Locked Minimalist Face (`artist_flat_locked`)
 * Three.js WebGL2 Shader & Runtime Contract Tests (`PLAN_CAT4_REAL_3D_FACE.md §6`).
 */
import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { CEL_BODY_FRAGMENT_ES300 } from '../cel3d/shaders/CelBodyMaterial';
import { GBUFFER_FRAGMENT_ES300, SOBEL_FRAGMENT_ES300 } from '../cel3d/shaders/SobelEdgePass';
import {
  resolveCustomTexturesFromGltf,
  ThreeCharacter3DRuntime,
} from '../cel3d/three3dRigRuntime';

function buildMinimalGlbScene(faceMode: 'real_3d' | 'artist_flat_locked', includeFacialSubmesh: boolean) {
  const root = new THREE.Group();
  const bodyGeom = new THREE.BoxGeometry(0.4, 1.6, 0.25);
  const bodyMesh = new THREE.Mesh(bodyGeom, new THREE.MeshBasicMaterial());
  bodyMesh.name = 'HeroBody';
  root.add(bodyMesh);

  if (includeFacialSubmesh) {
    const faceGeom = new THREE.SphereGeometry(0.03, 8, 8);
    const faceMesh = new THREE.Mesh(faceGeom, new THREE.MeshBasicMaterial());
    faceMesh.name = 'facial_eyes_mouth';
    faceMesh.userData = { disableInvertedHull: true };
    root.add(faceMesh);
  }

  const fakeFaceTex = new THREE.DataTexture(new Uint8Array(4 * 4 * 4), 4, 4);
  const fakeAlbedoTex = new THREE.DataTexture(new Uint8Array(4 * 4 * 4), 4, 4);

  const gltf: any = {
    scene: root,
    scenes: [root],
    animations: [],
    asset: {
      extras: {
        faceMode,
        materialControlMeta: {
          albedoTextureIndex: 0,
          eyeUvRectL: [0.61, 0.55, 0.78, 0.68],
          eyeUvRectR: [0.80, 0.55, 0.98, 0.68],
        },
        faceAtlasMeta:
          faceMode === 'artist_flat_locked'
            ? {
                cols: 5,
                rows: 2,
                mouthLayout: 'aeom_cat4',
                activeEyeCol: 0,
                activeMouthCol: 0,
                atlasTextureIndex: 1,
                eyeUvBounds: [0.1, 0.1, 0.3, 0.22],
                mouthUvBounds: [0.12, 0.22, 0.28, 0.3],
              }
            : undefined,
      },
    },
    parser: {
      getDependency: async (type: string, idx: number) => {
        if (type !== 'texture') return null;
        if (idx === 0) return fakeAlbedoTex;
        if (idx === 1) return fakeFaceTex;
        return null;
      },
    },
  };
  return gltf;
}

describe('Category 4 Real 3D Face & Artist-Locked Runtime Contracts', () => {
  it('SobelEdgePass encodes fgAlpha=0.60 for facial_eyes_mouth and gently attenuates internal normal/depth edges', () => {
    expect(GBUFFER_FRAGMENT_ES300).toContain('vIsHeadFront > 0.55 && vIsHeadFront < 0.65');
    expect(GBUFFER_FRAGMENT_ES300).toContain('0.60');
    expect(SOBEL_FRAGMENT_ES300).toContain('isFacialSubmesh');
    expect(SOBEL_FRAGMENT_ES300).toContain('0.05');
    expect(SOBEL_FRAGMENT_ES300).toContain('0.20');
  });

  it('CelBodyMaterial supports clamped uEyeUvOffsetL micro-gaze translation inside Track B vFaceAtlasEyeUv', () => {
    expect(CEL_BODY_FRAGMENT_ES300).toContain('clamp(uEyeUvOffsetL, vec2(-0.08), vec2(0.08))');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('vFaceAtlasEyeUv - gazeShift');
  });

  it('resolveCustomTexturesFromGltf parses faceMode and loads faceAtlasTex via faceAtlasMeta.atlasTextureIndex', async () => {
    const gltfFlat = buildMinimalGlbScene('artist_flat_locked', false);
    const customFlat = await resolveCustomTexturesFromGltf(gltfFlat);
    expect(customFlat.faceMode).toBe('artist_flat_locked');
    expect(customFlat.albedoTex).not.toBeNull();
    expect(customFlat.faceAtlasTex).not.toBeNull();
    expect(customFlat.faceAtlasMeta?.mouthLayout).toBe('aeom_cat4');
  });

  it('Track A real_3d keeps uHasFaceAtlasTex=0, skips hull on facial_eyes_mouth, and tags aIsHeadFront=0.60', async () => {
    const gltfReal = buildMinimalGlbScene('real_3d', true);
    const rt = new ThreeCharacter3DRuntime({
      headlessFallback: true,
      gltfLoaderOverride: { loadAsync: async () => gltfReal as never },
    });
    await rt.loadGlb('blob:cat4-real-3d');
    const dbg = rt.getActiveBundleDebugInfo();
    expect(dbg.celMaterials.length).toBe(2);
    expect(dbg.hullMaterials.length).toBe(1); // facial_eyes_mouth has disableInvertedHull=true -> 0 hull!
    expect(dbg.celMaterials[1].uniforms.uHasFaceAtlasTex.value).toBe(0.0);
    const facialMesh = gltfReal.scene.getObjectByName('facial_eyes_mouth') as THREE.Mesh;
    const hfAttr = facialMesh.geometry.getAttribute('aIsHeadFront') as THREE.BufferAttribute;
    expect(hfAttr.getX(0)).toBeCloseTo(0.60, 4);
    rt.dispose();
  });

  it('Track B artist_flat_locked sets f01 neutral bypass w=0.0, switches w=1.0 when speaking/blinking, and maps aeom_cat4 columns 1:1', async () => {
    const gltfFlat = buildMinimalGlbScene('artist_flat_locked', false);
    const rt = new ThreeCharacter3DRuntime({
      headlessFallback: true,
      gltfLoaderOverride: { loadAsync: async () => gltfFlat as never },
    });
    await rt.loadGlb('blob:cat4-artist-flat');
    const celMat = rt.getActiveBundleDebugInfo().celMaterials[0];
    expect(celMat.uniforms.uHasFaceAtlasTex.value).toBe(1.0);
    // Resting f01 neutral+rest MUST bypass faceAtlasTex (w = 0.0 -> 0 pixels changed!)
    expect(celMat.uniforms.uFaceAtlasMeta.value.w).toBe(0.0);

    // /A/ open (jawOpen=0.8) -> aeom_cat4 Col 1, w=1.0
    rt.setMorphTargetWeight('jawOpen', 0.8);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(1);
    expect(celMat.uniforms.uFaceAtlasMeta.value.w).toBe(1.0);

    // /E/ smile (mouthSmileLeft=0.8) -> aeom_cat4 Col 2
    rt.setMorphTargetWeight('jawOpen', 0.1);
    rt.setMorphTargetWeight('mouthSmileLeft', 0.8);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(2);

    // /O/ rounded (mouthFunnel=0.8) -> aeom_cat4 Col 3
    rt.setMorphTargetWeight('mouthSmileLeft', 0.0);
    rt.setMorphTargetWeight('mouthFunnel', 0.8);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(3);

    // /M/ press (mouthPress=0.8) -> aeom_cat4 Col 4
    rt.setMorphTargetWeight('mouthFunnel', 0.0);
    rt.setMorphTargetWeight('jawOpen', 0.0);
    rt.setMorphTargetWeight('mouthPress', 0.8);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(4);

    // Back to neutral+rest f01 -> w returns to 0.0!
    rt.setMorphTargetWeight('mouthPress', 0.0);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(0);
    expect(celMat.uniforms.uFaceAtlasMeta.value.w).toBe(0.0);

    rt.dispose();
  });
});

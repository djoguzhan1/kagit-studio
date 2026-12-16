import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  CEL_BODY_FRAGMENT_ES300,
  CEL_BODY_VERTEX_ES300,
  applyCelUniformsPatch,
  createCelBodyMaterial,
} from '../cel3d/shaders/CelBodyMaterial';
import {
  INVERTED_HULL_DEFAULTS,
  INVERTED_HULL_FRAGMENT_ES300,
  INVERTED_HULL_VERTEX_ES300,
  createInvertedHullMaterial,
  ensureInkWeightAttribute,
  evaluateInvertedHullCalibratedStrokePx,
  parseInkHexToRgba,
} from '../cel3d/shaders/InvertedHullMaterial';
import { ThreeCharacter3DRuntime } from '../cel3d/three3dRigRuntime';

describe('CelBodyMaterial v3 & InvertedHullMaterial v3 contracts', () => {
  it('CelBodyMaterial v3 exposes pure unlit PBR=0.0 and v3 3-texture uniforms', () => {
    const mat = createCelBodyMaterial({
      artistCelStrength: 0.85,
      terminatorBias: 0.08,
      outputSrgb: true,
      groundPivot: [0, 0.01, 0],
      postSquashScale: [1.05, 0.92, 1.05],
    });

    expect(mat.userData.pbrEnabled).toBe(false);
    expect(mat.userData.pbrWeight).toBe(0.0);
    expect(mat.toneMapped).toBe(false);
    expect(mat.premultipliedAlpha).toBe(true);
    expect(mat.uniforms.uArtistCelStrength.value).toBeCloseTo(0.85, 5);
    expect(mat.uniforms.uTerminatorBias.value).toBeCloseTo(0.08, 5);
    expect(mat.uniforms.uOutputSrgb.value).toBe(1.0);
    expect(mat.uniforms.uHasMaterialCtrlTex.value).toBe(0.0);
    expect(mat.uniforms.uHasInkAoTex.value).toBe(0.0);

    const ctrlTex = new THREE.DataTexture(new Uint8Array([220, 110, 128, 76]), 1, 1);
    const inkAoTex = new THREE.DataTexture(new Uint8Array([0, 255, 255, 255]), 1, 1);
    applyCelUniformsPatch(mat, {
      materialCtrlTex: ctrlTex,
      inkAoTex,
      uEyeUvOffsetL: [0.15, -0.05],
      uPupilScale: 0.25,
    });

    expect(mat.uniforms.uMaterialCtrlTex.value).toBe(ctrlTex);
    expect(mat.uniforms.uHasMaterialCtrlTex.value).toBe(1.0);
    expect(mat.uniforms.uInkAoTex.value).toBe(inkAoTex);
    expect(mat.uniforms.uHasInkAoTex.value).toBe(1.0);
    expect(mat.uniforms.uEyeUvOffsetL.value.x).toBeCloseTo(0.15, 5);
    expect(mat.uniforms.uPupilScale.value).toBeCloseTo(0.25, 5);

    mat.dispose();
    ctrlTex.dispose();
    inkAoTex.dispose();
  });

  it('CelBodyMaterial v3 shaders contain face-plane guard, hoisted teeth sulcus, eye rig & Iro-Tore ink', () => {
    expect(CEL_BODY_VERTEX_ES300).toContain('uGroundPivot');
    expect(CEL_BODY_VERTEX_ES300).toContain('uPostSquashScale');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('deriveFallbackMaterialCtrl');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('computeIroToreLinear');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('applyTeethSulcus');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('applyEyeRig');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('fwidth(vUv)');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('1e-8');
  });

  it('InvertedHullMaterial v3 calibrates deltaWorld extrusion against minFeatureRadiusWorld', () => {
    const normalEval = evaluateInvertedHullCalibratedStrokePx({
      zEye: 2.5,
      viewportHeight: 1080,
      focalLength: 50,
      referenceDistance: 2.5,
      inkWeight: INVERTED_HULL_DEFAULTS.DEFAULT_INK_WEIGHT,
      minFeatureRadiusWorld: 0.05,
    });
    expect(normalEval.clipped).toBe(false);
    expect(normalEval.featureClamped).toBe(false);
    expect(normalEval.deltaWorld).toBeGreaterThan(0);
    expect(normalEval.strokePx).toBeGreaterThanOrEqual(INVERTED_HULL_DEFAULTS.MIN_STROKE_PX - 1e-4);

    // Tiny feature (e.g., thin ear/finger) must clamp deltaWorld <= 0.85 * minFeatureRadiusWorld
    const tinyFeatureEval = evaluateInvertedHullCalibratedStrokePx({
      zEye: 8.0,
      viewportHeight: 360,
      focalLength: 35,
      referenceDistance: 2.0,
      inkWeight: INVERTED_HULL_DEFAULTS.DEFAULT_INK_WEIGHT,
      minFeatureRadiusWorld: 0.002,
    });
    expect(tinyFeatureEval.featureClamped).toBe(true);
    expect(tinyFeatureEval.deltaWorld).toBeLessThanOrEqual(0.002 * 0.85 + 1e-7);

    // Zero inkWeight suppresses outline completely
    const zeroWeight = evaluateInvertedHullCalibratedStrokePx({
      zEye: 2.5,
      inkWeight: 0,
    });
    expect(zeroWeight.strokePx).toBe(0);
    expect(zeroWeight.deltaWorld).toBe(0);
  });

  it('InvertedHullMaterial v3 GLSL3 uses projectionMatrix diagonal extrusion & srgbToLinearExact', () => {
    expect(INVERTED_HULL_VERTEX_ES300).toContain('projectionMatrix[0][0]');
    expect(INVERTED_HULL_VERTEX_ES300).toContain('projectionMatrix[1][1]');
    expect(INVERTED_HULL_VERTEX_ES300).toContain('deltaWorld');
    expect(INVERTED_HULL_VERTEX_ES300).toContain('uMinFeatureRadiusWorld');
    expect(INVERTED_HULL_FRAGMENT_ES300).toContain('srgbToLinearExact');
    expect(INVERTED_HULL_FRAGMENT_ES300).toContain('uOutputSrgb');

    const rgba = parseInkHexToRgba('#111116');
    expect(rgba[0]).toBeCloseTo(17 / 255, 5);
    expect(rgba[3]).toBe(1.0);

    const geom = new THREE.BoxGeometry(1, 1, 1);
    const attr = ensureInkWeightAttribute(geom, 0.55);
    expect(attr).toBeDefined();
    expect(attr!.count).toBe(geom.attributes.position.count);

    const hullMat = createInvertedHullMaterial({ minFeatureRadiusWorld: 0.008 });
    expect(hullMat.side).toBe(THREE.BackSide);
    expect(hullMat.uniforms.uMinFeatureRadiusWorld.value).toBeCloseTo(0.008, 6);
    hullMat.dispose();
    geom.dispose();
  });

  it('InvertedHullMaterial v3 eliminates vh/1000.0, culls aInkWeight <= 0.001, and applies fold attenuation', () => {
    expect(INVERTED_HULL_VERTEX_ES300).not.toMatch(/vh\s*\/\s*1000\.0/);
    expect(INVERTED_HULL_VERTEX_ES300).not.toMatch(/vh\s*\/\s*1000/);
    expect(INVERTED_HULL_VERTEX_ES300).toContain('aInkWeight > 1e-3');
    expect(INVERTED_HULL_VERTEX_ES300).toContain('dot(normalize(objectNormal), normalize(smoothNormal))');
    expect(INVERTED_HULL_VERTEX_ES300).toContain('uReferenceDistance > 0.0 ? uReferenceDistance : 3.0');

    // Values <= 0.001 must cull outline completely; values > 0.001 must extrude
    const culledEval = evaluateInvertedHullCalibratedStrokePx({
      zEye: 3.0,
      inkWeight: 0.001,
    });
    expect(culledEval.strokePx).toBe(0);
    expect(culledEval.deltaWorld).toBe(0);

    const activeEval = evaluateInvertedHullCalibratedStrokePx({
      zEye: 3.0,
      inkWeight: 0.002,
      minPx: 0.8,
    });
    expect(activeEval.deltaWorld).toBeGreaterThan(0);

    // referenceDistance <= 0 falls back to 3.0m perspective reference cleanly
    const refZeroEval = evaluateInvertedHullCalibratedStrokePx({
      zEye: 3.0,
      referenceDistance: 0,
      viewportHeight: 1080,
      focalLength: 50,
    });
    const refThreeEval = evaluateInvertedHullCalibratedStrokePx({
      zEye: 3.0,
      referenceDistance: 3.0,
      viewportHeight: 1080,
      focalLength: 50,
    });
    expect(refZeroEval.strokePx).toBeCloseTo(refThreeEval.strokePx, 5);
  });

  it('syncDqsToActiveBundle updates all bundle.skeletons[0..N] and maps each pair to its own skeleton', async () => {
    const scene = new THREE.Scene();

    // Skeleton 0 (2 bones) + Mesh 0
    const boneA0 = new THREE.Bone();
    boneA0.name = 'RootA';
    const boneA1 = new THREE.Bone();
    boneA1.name = 'ChildA';
    boneA0.add(boneA1);
    scene.add(boneA0);

    const geom0 = new THREE.BoxGeometry(0.4, 0.4, 0.4);
    const vCount0 = geom0.attributes.position.count;
    geom0.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(vCount0 * 4), 4));
    const w0 = new Float32Array(vCount0 * 4);
    for (let i = 0; i < vCount0; i++) w0[i * 4] = 1;
    geom0.setAttribute('skinWeight', new THREE.Float32BufferAttribute(w0, 4));
    const mesh0 = new THREE.SkinnedMesh(geom0, new THREE.MeshBasicMaterial());
    mesh0.name = 'MeshSkel0';
    scene.add(mesh0);

    // Skeleton 1 (3 bones, including secondary chain) + Mesh 1
    const boneB0 = new THREE.Bone();
    boneB0.name = 'Hair_0';
    boneB0.position.set(0, 1.5, 0);
    const boneB1 = new THREE.Bone();
    boneB1.name = 'Hair_1';
    boneB1.position.set(0, -0.2, 0);
    const boneB2 = new THREE.Bone();
    boneB2.name = 'Hair_2';
    boneB2.position.set(0, -0.2, 0);
    boneB0.add(boneB1);
    boneB1.add(boneB2);
    scene.add(boneB0);

    const geom1 = new THREE.BoxGeometry(0.3, 0.3, 0.3);
    const vCount1 = geom1.attributes.position.count;
    geom1.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(vCount1 * 4), 4));
    const w1 = new Float32Array(vCount1 * 4);
    for (let i = 0; i < vCount1; i++) w1[i * 4] = 1;
    geom1.setAttribute('skinWeight', new THREE.Float32BufferAttribute(w1, 4));
    const mesh1 = new THREE.SkinnedMesh(geom1, new THREE.MeshBasicMaterial());
    mesh1.name = 'MeshSkel1';
    scene.add(mesh1);

    scene.updateMatrixWorld(true);
    const skel0 = new THREE.Skeleton([boneA0, boneA1]);
    const skel1 = new THREE.Skeleton([boneB0, boneB1, boneB2]);
    mesh0.bind(skel0, mesh0.matrixWorld.clone());
    mesh1.bind(skel1, mesh1.matrixWorld.clone());

    const rt = new ThreeCharacter3DRuntime({
      headlessFallback: true,
      gltfLoaderOverride: {
        loadAsync: async () => ({ scene, scenes: [scene], animations: [], asset: {} }) as never,
      },
    });

    const res = await rt.loadGlb('blob:multi-skeleton');
    expect(res.success).toBe(true);

    const debugBefore = rt.getActiveBundleDebugInfo();
    expect(debugBefore.celMaterials).toHaveLength(2);
    expect(debugBefore.celMaterials[0].uniforms.uDqsBoneCount.value).toBe(2);
    expect(debugBefore.celMaterials[1].uniforms.uDqsBoneCount.value).toBe(3);
    expect(debugBefore.xpbdChainCount).toBeGreaterThanOrEqual(1);
    expect(debugBefore.celMaterials[0].uniforms.uSmearVelTex.value).not.toBe(
      debugBefore.celMaterials[1].uniforms.uSmearVelTex.value
    );

    const initialTransB = debugBefore.celMaterials[1].uniforms.u_dualQuatTrans.value[0];

    // Move skeleton[1] root bone only; skeleton[0] remains stationary
    boneB0.position.set(1.4, 2.5, -0.6);
    rt.renderFrame(0);

    const transA0 = debugBefore.celMaterials[0].uniforms.u_dualQuatTrans.value;
    const transB0 = debugBefore.celMaterials[1].uniforms.u_dualQuatTrans.value;
    // Skeleton 0 bone 0 stayed at origin (0,0,0), Skeleton 1 bone 0 moved by +1.4 along X (dq_trans.x = 0.5 * 1.4 = 0.7)
    expect(transA0[0]).toBeCloseTo(0, 4);
    expect(transB0[0]).not.toBeCloseTo(initialTransB, 3);
    expect(transB0[0]).toBeCloseTo(0.7, 3);

    rt.dispose();
  });

  it('5x2 face atlas supports independent Row 0 (eyes) & Row 1 (mouth) tile updates from morph weights', async () => {
    expect(CEL_BODY_VERTEX_ES300).toContain('uFaceAtlasEyeBounds');
    expect(CEL_BODY_VERTEX_ES300).toContain('uFaceAtlasMouthBounds');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('uFaceAtlasEyeCol');
    expect(CEL_BODY_FRAGMENT_ES300).toContain('uFaceAtlasMouthCol');

    const atlasMat = createCelBodyMaterial({
      faceAtlasMeta: [5, 2, 0, 1],
      faceAtlasEyeBounds: [0.1, 0.2, 0.5, 0.45],
      faceAtlasMouthBounds: [0.2, 0.55, 0.8, 0.85],
      faceAtlasEyeCol: 2,
      faceAtlasMouthCol: 3,
    });
    expect(atlasMat.uniforms.uFaceAtlasEyeBounds.value.toArray()).toEqual([0.1, 0.2, 0.5, 0.45]);
    expect(atlasMat.uniforms.uFaceAtlasMouthBounds.value.toArray()).toEqual([0.2, 0.55, 0.8, 0.85]);
    expect(atlasMat.uniforms.uFaceAtlasEyeCol.value).toBe(2);
    expect(atlasMat.uniforms.uFaceAtlasMouthCol.value).toBe(3);
    applyCelUniformsPatch(atlasMat, { uFaceAtlasEyeCol: 4, uFaceAtlasMouthCol: 1 });
    expect(atlasMat.uniforms.uFaceAtlasEyeCol.value).toBe(4);
    expect(atlasMat.uniforms.uFaceAtlasMouthCol.value).toBe(1);
    atlasMat.dispose();

    const scene = new THREE.Scene();
    const geom = new THREE.BoxGeometry(0.5, 0.5, 0.5);
    const mesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial());
    scene.add(mesh);

    const rt = new ThreeCharacter3DRuntime({
      headlessFallback: true,
      gltfLoaderOverride: {
        loadAsync: async () =>
          ({
            scene,
            scenes: [scene],
            animations: [],
            asset: {
              extras: {
                faceAtlasMeta: {
                  cols: 5,
                  rows: 2,
                  tileSizePx: 128,
                  eyeUvBounds: [0.15, 0.2, 0.85, 0.45],
                  mouthUvBounds: [0.25, 0.55, 0.75, 0.8],
                },
              },
            },
          }) as never,
      },
    });

    await rt.loadGlb('blob:face-atlas-5x2');
    const celMat = rt.getActiveBundleDebugInfo().celMaterials[0];
    expect(celMat.uniforms.uFaceAtlasEyeBounds.value.toArray()).toEqual([0.15, 0.2, 0.85, 0.45]);
    expect(celMat.uniforms.uFaceAtlasMouthBounds.value.toArray()).toEqual([0.25, 0.55, 0.75, 0.8]);
    expect(celMat.uniforms.uFaceAtlasEyeCol.value).toBe(0);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(0);

    // Blink both eyes -> Row 0 eye col updates independently while Row 1 mouth col stays 0
    rt.setMorphTargetWeight('eyeBlinkLeft', 0.9);
    rt.setMorphTargetWeight('eyeBlinkRight', 0.9);
    expect(celMat.uniforms.uFaceAtlasEyeCol.value).toBe(2);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(0);

    // Open jaw -> Row 1 mouth col updates independently while Row 0 eye col stays 2
    rt.setMorphTargetWeight('jawOpen', 0.85);
    expect(celMat.uniforms.uFaceAtlasEyeCol.value).toBe(2);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(3);

    // Wink (asymmetric blink) & mouthO -> both update independently
    rt.setMorphTargetWeight('eyeBlinkRight', 0.0);
    rt.setMorphTargetWeight('mouthO', 0.8);
    expect(celMat.uniforms.uFaceAtlasEyeCol.value).toBe(3);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(4);

    // Smile & neutral eyes
    rt.setMorphTargetWeight('eyeBlinkLeft', 0.0);
    rt.setMorphTargetWeight('mouthO', 0.0);
    rt.setMorphTargetWeight('jawOpen', 0.0);
    rt.setMorphTargetWeight('mouthSmileLeft', 0.7);
    expect(celMat.uniforms.uFaceAtlasEyeCol.value).toBe(0);
    expect(celMat.uniforms.uFaceAtlasMouthCol.value).toBe(1);

    rt.dispose();
  });
});

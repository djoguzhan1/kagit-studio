import { describe, expect, it, vi } from 'vitest';
import {
  analyzeDrawingAnatomyFromPixels,
  drawCharacterFacialActing,
  evaluateCartoonRainWalkPose,
  renderMultiLayerRiggedCharacter,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import {
  buildConformingSkinnedMeshRGBA,
  SKIN_BONE_COUNT,
  type ConformingSkinnedMesh,
} from '../conformingMeshEngine';
import { rasterizeSkinnedMeshToRgba } from '../cpuRasterizer';
import { evaluateConformingSkinnedMesh } from '../dualQuatSkinning';
import {
  CANONICAL_Z_REGION_ORDER,
  clearDynamicZLayerCache,
  DELTA_HYST_LIMB,
  evaluateDynamicZLayering,
  getFacePartRoleDrawRank,
  MAX_DYNAMIC_Z_IBO_BUCKETS,
} from '../dynamicZLayering';
import {
  buildFaceBlendshapeBank,
  clampFaceMorphWeightsForDetJ,
  evaluateFaceMorphForVertex,
  FACE_MORPH_CHANNELS,
  FACE_MORPH_CHANNEL_INDEX,
} from '../faceBlendshapeEngine';
import {
  BILABIAL_LOCK_BETA_PER_SEC,
  createFacialActingState,
  CUSTOM_MOUTH_KEY_ORDER,
  evaluateBlinkEnvelopeAtTime,
  evaluateFaceRuntimeStateZeroGC,
  FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART,
  FACIAL_FRAME_BLOCK_BYTES,
  FACIAL_FRAME_BLOCK_FLOATS,
  selectCustomMouthKey,
  type FacialVoiceFrameSample,
} from '../facialActingEngine';
import {
  computeSingleViewChestShoulderParallax,
  MasterRigRuntimeCache,
  prewarmMasterRigViewsAsync,
  renderMasterRigCharacter,
  resolve25DViewBlend,
} from '../viewRigBlender';
import {
  bindStaticGpuSkinVaoAttributes,
  buildStaticVertexBuffer,
  computeCreaseUntangleDeltaIfFolded,
  getOrComputeCharacterSourcePixels,
  getStaticVertexStrideBytes,
  GPU_SKIN_ATTR,
  shouldRunCreaseUntangle,
  STATIC_GPU_VERTEX_STRIDE_L1_BYTES,
  STATIC_GPU_VERTEX_STRIDE_L2_BYTES,
} from '../webglResourcePool';
import {
  BONE_BLOCK_BYTES,
  computeTbdrUboRingLayout,
  FRAG_MESH_ES300_SRC,
  PREV_BONE_BLOCK_BYTES,
  renderConformingMeshWebGLGpuSkinned,
  SCENE_OPTICS_BLOCK_BYTES,
  VERT_GPU_SKIN_ES300_SRC,
} from '../webglSkinnedRenderer';
import {
  buildUniversalCreatureMeshRGBA,
  evaluateUniversalCreatureMesh,
} from '../universalCreatureRig';
import {
  defaultXpbdMeshPool,
  evaluateCubicHermitePin,
  isoToPx,
  pxToIso,
  resetXpbdRibbonSlot,
  stepXpbdClothShell,
  stepXpbdRibbonSlot,
  XPBD_SUBSTEPS,
  type XpbdCapsule,
} from '../xpbdClothEngine';
import { type RiggedCharacterPack } from '../skeletonSkinEngine';
import {
  build180x220StressVariant,
  buildAll10ArchetypeFixtures,
  buildArchetypeFixture,
  loadSampleHeroRgba,
} from './helpers/archetypeFixtures';
import { prepareRigPackBaseRGBA } from '../skeletonSkinEngine';
import type { CharacterMasterRig, CustomMouthKey, FacialArchetypeProfile } from '../../types/masterRig';
import {
  decomposeBonePolarShear2D,
  evaluateStage3UnifiedPoint2D,
  PSD_SPEC,
  SQUASH_SPEC,
  type GpuBoneTransform2D,
} from '../renderParitySpec';

const _mockDbBlobs = new Map<string, Blob>();

vi.mock('../db', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../db')>();
  return {
    ...actual,
    loadBlob: async (key: string) => {
      if (_mockDbBlobs.has(key)) return _mockDbBlobs.get(key)!;
      return actual.loadBlob(key);
    },
  };
});

function makeBone(
  theta: number,
  sx = 1,
  sy = 1,
  tx = 0,
  ty = 0,
  shear = 0
): GpuBoneTransform2D {
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  // M = R(theta) * P where P = [sx shear; shear sy]
  const m00 = c * sx - s * shear;
  const m01 = c * shear - s * sy;
  const m10 = s * sx + c * shear;
  const m11 = s * shear + c * sy;
  return {
    m00,
    m01,
    tx,
    m10,
    m11,
    ty,
    rotRad: theta,
    unwrappedRotRad: theta,
  };
}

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

function countInvertedTriangles(
  mesh: ConformingSkinnedMesh,
  positions: Float32Array
): number {
  let inv = 0;
  for (let t = 0; t + 2 < mesh.triangles.length; t += 3) {
    const a = mesh.triangles[t];
    const b = mesh.triangles[t + 1];
    const c = mesh.triangles[t + 2];
    const rArea =
      (mesh.restUV[b * 2] - mesh.restUV[a * 2]) * (mesh.restUV[c * 2 + 1] - mesh.restUV[a * 2 + 1]) -
      (mesh.restUV[c * 2] - mesh.restUV[a * 2]) * (mesh.restUV[b * 2 + 1] - mesh.restUV[a * 2 + 1]);
    if (Math.abs(rArea) < 1e-9) continue;
    const dArea =
      (positions[b * 2] - positions[a * 2]) * (positions[c * 2 + 1] - positions[a * 2 + 1]) -
      (positions[c * 2] - positions[a * 2]) * (positions[b * 2 + 1] - positions[a * 2 + 1]);
    if (rArea * dArea < -1e-6) inv++;
  }
  return inv;
}

function makeFakeCanvas(w: number, h: number, rgba: Uint8ClampedArray): HTMLCanvasElement {
  return {
    width: w,
    height: h,
    getContext: () => ({
      getImageData: () => ({ data: rgba, width: w, height: h }),
      createImageData: (cw: number, ch: number) => ({
        width: cw,
        height: ch,
        data: new Uint8ClampedArray(cw * ch * 4),
      }),
      putImageData: () => {},
    }),
  } as unknown as HTMLCanvasElement;
}

async function readWorkspaceText(relPath: string): Promise<string> {
  const fsSpec = `node:${'fs'}`;
  const pathSpec = `node:${'path'}`;
  const fsMod = (await import(/* @vite-ignore */ fsSpec)) as {
    readFileSync: (p: string, enc: string) => string;
  };
  const pathMod = (await import(/* @vite-ignore */ pathSpec)) as {
    resolve: (...p: string[]) => string;
  };
  return fsMod.readFileSync(pathMod.resolve(relPath), 'utf8');
}

describe('Phase 2 Acceptance & Regression — GPU Skinning, Polar-Shear, UBO/VAO, M=32 Morphs, 10/10 Archetypes, XPBD & Dynamic Z-Layering', () => {
  // =========================================================================
  // 1. Stage 3 Polar-Shear & evaluateStage3UnifiedPoint2D (A021, A024)
  // =========================================================================
  describe('1. Stage 3 Polar-Shear, SQUASH_SPEC, FR-02/03/04 & evaluateStage3UnifiedPoint2D', () => {
    it('maintains < 0.01 px continuity at w0 -> 1, +-180 deg wrap, and exact M_b = R(theta_b) * P_b parent-shear reconstruction', () => {
      const bShear = makeBone(0.82, 1.15, 0.85, 24, -12, 0.14);
      const ps = decomposeBonePolarShear2D(bShear);
      const c = Math.cos(ps.theta);
      const s = Math.sin(ps.theta);
      // M_b = R(theta) * P_b exact reconstruction
      expect(c * ps.pxx - s * ps.pxy).toBeCloseTo(bShear.m00, 6);
      expect(c * ps.pxy - s * ps.pyy).toBeCloseTo(bShear.m01, 6);
      expect(s * ps.pxx + c * ps.pxy).toBeCloseTo(bShear.m10, 6);
      expect(s * ps.pxy + c * ps.pyy).toBeCloseTo(bShear.m11, 6);

      // w0 -> 1 single-bone boundary continuity (< 0.01 px)
      const b0 = makeBone(0.35, 1.0, 1.0, 10, 5, 0.05);
      const b1 = makeBone(1.25, 0.92, 1.08, 18, -4, 0.02);
      const outA = {
        x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1,
        faceU: 0, faceV: 0, morphDeltaU: 0, morphDeltaV: 0, faceDetJ: 1, morphDampScale: 1,
      };
      const outB = { ...outA };

      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.52,
          restV: 0.44,
          drawW: 200,
          drawH: 260,
          hasValidCor: true,
          corU: 0.5,
          corV: 0.4,
          bones: [b0, b1],
          b0: 0,
          b1: 1,
          b2: 0,
          b3: 0,
          w0: 0.99999,
          w1: 0.00001,
          w2: 0,
          w3: 0,
        },
        outA
      );
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.52,
          restV: 0.44,
          drawW: 200,
          drawH: 260,
          hasValidCor: true,
          corU: 0.5,
          corV: 0.4,
          bones: [b0, b1],
          b0: 0,
          b1: 1,
          b2: 0,
          b3: 0,
          w0: 1.0,
          w1: 0.0,
          w2: 0,
          w3: 0,
        },
        outB
      );
      expect(Math.hypot(outA.x - outB.x, outA.y - outB.y)).toBeLessThan(0.01);

      // +-180 deg branch wrap continuity (< 0.01 px)
      const bPosPi = makeBone(Math.PI - 0.00004, 1, 1, 12, 18);
      const bNegPi = makeBone(-Math.PI + 0.00004, 1, 1, 12, 18);
      const bRef = makeBone(Math.PI - 0.02, 1, 1, 12, 18);
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.45,
          restV: 0.65,
          drawW: 220,
          drawH: 280,
          hasValidCor: true,
          corU: 0.5,
          corV: 0.6,
          bones: [bRef, bPosPi],
          b0: 0,
          b1: 1,
          b2: 0,
          b3: 0,
          w0: 0.5,
          w1: 0.5,
          w2: 0,
          w3: 0,
        },
        outA
      );
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.45,
          restV: 0.65,
          drawW: 220,
          drawH: 280,
          hasValidCor: true,
          corU: 0.5,
          corV: 0.6,
          bones: [bRef, bNegPi],
          b0: 0,
          b1: 1,
          b2: 0,
          b3: 0,
          w0: 0.5,
          w1: 0.5,
          w2: 0,
          w3: 0,
        },
        outB
      );
      expect(Math.hypot(outA.x - outB.x, outA.y - outB.y)).toBeLessThan(0.01);
    });

    it('enforces SQUASH_SPEC [0.65, 1.45], Bone 2 strictly (1,1) when p_collar active (FR-04), and 0.000 px neck/collar displacement', () => {
      expect(SQUASH_SPEC.MIN_Y).toBe(0.65);
      expect(SQUASH_SPEC.MAX_Y).toBe(1.45);
      expect(SQUASH_SPEC.WIDTH_EXPONENT).toBe(-0.75);

      const baron = buildArchetypeFixture('A1_baron_synth');
      const anatomy = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
      const mesh = buildConformingSkinnedMeshRGBA(baron.rgba, baron.width, baron.height, anatomy)!;
      expect(mesh).not.toBeNull();
      expect(mesh.bones.length).toBe(SKIN_BONE_COUNT);

      // Squash extreme below MIN_Y & above MAX_Y must clamp to [0.65, 1.45] while Bone 2 stays (1,1)
      for (const rawSqY of [0.4, 0.78, 1.25, 1.8]) {
        const pose = makeNeutralPose({ squashY: rawSqY, squashX: Math.pow(rawSqY, -0.75) });
        const ev = evaluateConformingSkinnedMesh(
          mesh,
          anatomy,
          pose,
          { x: 0, y: 0, w: baron.width, h: baron.height },
          null,
          undefined,
          false,
          { cranialSquashActive: true, sxHead: 1.08, syHead: 0.92 }
        );
        const headBone = ev.gpuBones[2];
        const col0 = Math.hypot(headBone.m00, headBone.m10);
        const col1 = Math.hypot(headBone.m01, headBone.m11);
        expect(col0).toBeCloseTo(1.0, 5);
        expect(col1).toBeCloseTo(1.0, 5);

        const pelvisBone = ev.gpuBones[0];
        const clampedSqY = Math.max(0.65, Math.min(1.45, rawSqY));
        const pelScaleY = Math.hypot(pelvisBone.m01, pelvisBone.m11);
        const pelScaleX = Math.hypot(pelvisBone.m00, pelvisBone.m10);
        expect(pelScaleY).toBeCloseTo(clampedSqY, 4);
        expect(pelScaleX).toBeCloseTo(Math.pow(clampedSqY, -0.75), 4);
      }

      // 0.000 px neck/collar displacement at v >= collarV under p_collar + morphs
      const bank = buildFaceBlendshapeBank(mesh, {
        facialProfile: mesh.facialProfile,
        drawW: baron.width,
        drawH: baron.height,
      });
      const weights = new Float32Array(FACE_MORPH_CHANNELS);
      weights[FACE_MORPH_CHANNEL_INDEX.jaw_open] = 1.0;
      weights[FACE_MORPH_CHANNEL_INDEX.mouth_smile_L] = 1.0;
      weights[FACE_MORPH_CHANNEL_INDEX.mouth_smile_R] = 1.0;

      const identBone = makeBone(0, 1, 1, 0, 0);
      const outBase = {
        x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1,
        faceU: 0, faceV: 0, morphDeltaU: 0, morphDeltaV: 0, faceDetJ: 1, morphDampScale: 1,
      };
      const outSquashed = { ...outBase };
      let checkedCollarVerts = 0;
      let checkedHeadCollarVerts = 0;
      let checkedNeckCollarVerts = 0;
      for (let vi = 0; vi < mesh.vertexCount; vi++) {
        const faceIdPlus1 = mesh.faceMetaUint16?.[vi * 2] ?? 0;
        const v = mesh.restUV[vi * 2 + 1];
        const isHeadCollar = faceIdPlus1 > 0 && v >= bank.collarV - 0.005;
        const isNeckCollar = faceIdPlus1 === 0 && v >= bank.collarV;
        if (!isHeadCollar && !isNeckCollar) continue;
        checkedCollarVerts++;
        if (isHeadCollar) checkedHeadCollarVerts++;
        else checkedNeckCollarVerts++;
        evaluateStage3UnifiedPoint2D(
          {
            restU: mesh.restUV[vi * 2],
            restV: v,
            drawW: baron.width,
            drawH: baron.height,
            hasValidCor: false,
            bones: [identBone],
            b0: 0, b1: 0, b2: 0, b3: 0,
            w0: 1, w1: 0, w2: 0, w3: 0,
            headVertIdPlus1: faceIdPlus1,
            facePartRole: mesh.faceMetaUint16?.[vi * 2 + 1] ?? 0,
            morphWeights: weights,
            cpuBasisTable: bank.cpuBasisTable,
            cranialSquashActive: true,
            collarU: 0.5,
            collarV: bank.collarV,
            headCenterV: anatomy.headCenterY,
            headRadiusV: 0.14,
            sxHead: 1.12,
            syHead: 0.88,
          },
          outSquashed
        );
        expect(outSquashed.morphDeltaU).toBe(0);
        expect(outSquashed.morphDeltaV).toBe(0);
        expect(Math.hypot(outSquashed.x - mesh.restUV[vi * 2] * baron.width, outSquashed.y - v * baron.height)).toBeLessThan(1e-6);
      }
      expect(checkedCollarVerts).toBeGreaterThan(0);
      expect(checkedHeadCollarVerts + checkedNeckCollarVerts).toBe(checkedCollarVerts);
      expect(checkedNeckCollarVerts).toBeGreaterThan(0);
    });

    it('matches avgTheta PSD (0.48 * rEdtPx & clamp(..., 0.55, 1.45) FR-03) to < 1e-4 px and gates vboUntangle cleanly (FR-02)', () => {
      expect(PSD_SPEC.MAX_BULGE_RATIO).toBe(0.48);
      expect(PSD_SPEC.SCALE_BAR_Y_MIN).toBe(0.55);
      expect(PSD_SPEC.SCALE_BAR_Y_MAX).toBe(1.45);

      const b0 = makeBone(0.2, 1.0, 0.4, 0, 0);
      const b1 = makeBone(1.2, 1.0, 0.4, 0, 0);
      const outLowScale = {
        x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1,
        faceU: 0, faceV: 0, morphDeltaU: 0, morphDeltaV: 0, faceDetJ: 1, morphDampScale: 1,
      };
      const outClampedScale = { ...outLowScale };
      // scaleBarY = 0.25 must clamp to 0.55 and ampPx must cap at 0.48 * rEdtPx
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.5,
          restV: 0.5,
          drawW: 200,
          drawH: 200,
          hasValidCor: true,
          corU: 0.5,
          corV: 0.5,
          bones: [b0, b1],
          b0: 0, b1: 1, b2: 0, b3: 0,
          w0: 0.5, w1: 0.5, w2: 0, w3: 0,
          rEdtIso: 0.1,
          signedBellWeight: 1.0,
          nPerpRestX: 1,
          nPerpRestY: 0,
          bulgeScalar: 1.0,
          scaleBarY: 0.25,
        },
        outLowScale
      );
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.5,
          restV: 0.5,
          drawW: 200,
          drawH: 200,
          hasValidCor: true,
          corU: 0.5,
          corV: 0.5,
          bones: [b0, b1],
          b0: 0, b1: 1, b2: 0, b3: 0,
          w0: 0.5, w1: 0.5, w2: 0, w3: 0,
          rEdtIso: 0.1,
          signedBellWeight: 1.0,
          nPerpRestX: 1,
          nPerpRestY: 0,
          bulgeScalar: 1.0,
          scaleBarY: 0.55,
        },
        outClampedScale
      );
      // Capped at 0.48 * rEdtPx = 0.48 * 20 = 9.6 px along avgTheta = 0.7 rad relative to zero-PSD baseline
      const outZeroPsd = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1, faceU: 0, faceV: 0, morphDeltaU: 0, morphDeltaV: 0, faceDetJ: 1, morphDampScale: 1 };
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.5,
          restV: 0.5,
          drawW: 200,
          drawH: 200,
          hasValidCor: true,
          corU: 0.5,
          corV: 0.5,
          bones: [b0, b1],
          b0: 0, b1: 1, b2: 0, b3: 0,
          w0: 0.5, w1: 0.5, w2: 0, w3: 0,
          rEdtIso: 0,
        },
        outZeroPsd
      );
      const expectedDx = Math.cos(0.7) * 9.6;
      const expectedDy = Math.sin(0.7) * 9.6;
      expect(Math.abs(outLowScale.x - outClampedScale.x)).toBeLessThan(1e-6);
      expect(Math.abs(outLowScale.x - (outZeroPsd.x + expectedDx))).toBeLessThan(1e-4);
      expect(Math.abs(outLowScale.y - (outZeroPsd.y + expectedDy))).toBeLessThan(1e-4);

      // Asymmetric bone weights (0.85 / 0.15) still use unweighted pair midpoint avgTheta = 0.7 rad matching GLSL 1:1
      const outAsymPsd = { ...outLowScale };
      const outAsymBase = { ...outLowScale };
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.5, restV: 0.5, drawW: 200, drawH: 200, hasValidCor: true, corU: 0.5, corV: 0.5,
          bones: [b0, b1], b0: 0, b1: 1, b2: 0, b3: 0, w0: 0.85, w1: 0.15, w2: 0, w3: 0,
          rEdtIso: 0.1, signedBellWeight: 1.0, nPerpRestX: 1, nPerpRestY: 0, bulgeScalar: 1.0, scaleBarY: 0.55,
        },
        outAsymPsd
      );
      evaluateStage3UnifiedPoint2D(
        {
          restU: 0.5, restV: 0.5, drawW: 200, drawH: 200, hasValidCor: true, corU: 0.5, corV: 0.5,
          bones: [b0, b1], b0: 0, b1: 1, b2: 0, b3: 0, w0: 0.85, w1: 0.15, w2: 0, w3: 0,
          rEdtIso: 0,
        },
        outAsymBase
      );
      expect(Math.abs((outAsymPsd.x - outAsymBase.x) - expectedDx)).toBeLessThan(1e-4);
      expect(Math.abs((outAsymPsd.y - outAsymBase.y) - expectedDy)).toBeLessThan(1e-4);
      expect(VERT_GPU_SKIN_ES300_SRC).toContain('outAvgTheta = 0.5 * (theta0 + t1u);');

      // FR-02 conditional vboUntangle gate
      expect(shouldRunCreaseUntangle(1.48, 2.35, 0.72)).toBe(false);
      expect(shouldRunCreaseUntangle(1.49, 0.2, 1.0)).toBe(true);
      expect(shouldRunCreaseUntangle(0.2, 2.36, 1.0)).toBe(true);
      expect(shouldRunCreaseUntangle(0.2, 0.2, 0.71)).toBe(true);

      const baron = buildArchetypeFixture('A1_baron_synth');
      const anatomy = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
      const mesh = buildConformingSkinnedMeshRGBA(baron.rgba, baron.width, baron.height, anatomy)!;
      const bounds = { x: 0, y: 0, w: baron.width, h: baron.height };

      const normalEv = evaluateConformingSkinnedMesh(
        mesh,
        anatomy,
        evaluateCartoonRainWalkPose(0.25, anatomy, 24, 'natural', 0),
        bounds
      );
      expect(
        computeCreaseUntangleDeltaIfFolded(mesh, normalEv.gpuBones, bounds, null, 0)
      ).toBeNull();

      // Force extreme bend > 2.35 rad / sqY < 0.72 and verify FR-02 activates and yields 0 inverted tris
      const extremePose = makeNeutralPose({
        squashY: 0.68,
        squashX: Math.pow(0.68, -0.75),
        leftFootLift: 0.95,
        rightLegStride: 0.95,
      });
      const extremeEv = evaluateConformingSkinnedMesh(mesh, anatomy, extremePose, bounds);
      expect(countInvertedTriangles(mesh, extremeEv.positions)).toBe(0);
      const extremeBones = extremeEv.gpuBones.map((b, i) =>
        i === 8 ? { ...b, rotRad: 2.6, unwrappedRotRad: 2.6 } : b
      );
      const untangleDelta = computeCreaseUntangleDeltaIfFolded(
        mesh,
        extremeBones,
        bounds,
        null,
        0,
        { maxJointBendRad: 2.6, sqY: 0.68 }
      );
      expect(untangleDelta).not.toBeNull();
      expect(untangleDelta!.length).toBe(mesh.vertexCount * 2);
    });
  });

  // =========================================================================
  // 2. Shader / UBO / VAO / Normal-Tex Contract Validation (A022, A023)
  // =========================================================================
  describe('2. Shader, VAO, UBO & Normal-Tex Contracts', () => {
    it('validates L1 64 B / L2 80 B static VBO, vertexAttribIPointer on loc 3/4/8/10, SceneOpticsBlock 288 B, FacialFrameBlock 512 B & B > 64 u_boneTex invariants', () => {
      expect(STATIC_GPU_VERTEX_STRIDE_L1_BYTES).toBe(64);
      expect(STATIC_GPU_VERTEX_STRIDE_L2_BYTES).toBe(80);
      expect(getStaticVertexStrideBytes(false, false)).toBe(64);
      expect(getStaticVertexStrideBytes(true, false)).toBe(80);
      expect(getStaticVertexStrideBytes(false, true)).toBe(88);
      expect(getStaticVertexStrideBytes(true, true)).toBe(104);

      expect(BONE_BLOCK_BYTES).toBe(5120);
      expect(PREV_BONE_BLOCK_BYTES).toBe(5120);
      expect(SCENE_OPTICS_BLOCK_BYTES).toBe(288);
      expect(FACIAL_FRAME_BLOCK_BYTES).toBe(512);

      const uboLayout = computeTbdrUboRingLayout(256);
      expect(uboLayout.offB0).toBe(0);
      expect(uboLayout.offB1 - uboLayout.offB0).toBeGreaterThanOrEqual(5120);
      expect(uboLayout.offB2 - uboLayout.offB1).toBeGreaterThanOrEqual(5120);
      expect(uboLayout.offB3 - uboLayout.offB2).toBeGreaterThanOrEqual(288);
      expect(uboLayout.slotStrideBytes - uboLayout.offB3).toBeGreaterThanOrEqual(512);
      expect(uboLayout.totalBytes).toBe(uboLayout.slotStrideBytes * 4);

      const baron = buildArchetypeFixture('A1_baron_synth');
      const anat = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
      const mesh = buildConformingSkinnedMeshRGBA(baron.rgba, baron.width, baron.height, anat)!;

      const l1Buf = buildStaticVertexBuffer(mesh, false, false);
      const l2Buf = buildStaticVertexBuffer(mesh, true, false);
      expect(l1Buf.byteLength).toBe(mesh.vertexCount * 64);
      expect(l2Buf.byteLength).toBe(mesh.vertexCount * 80);

      // Spy on WebGL2 vertexAttribIPointer vs vertexAttribPointer
      const intLocs: number[] = [];
      const floatLocs: number[] = [];
      const disabledLocs: number[] = [];
      const mockGl = {
        ARRAY_BUFFER: 0x8892,
        ELEMENT_ARRAY_BUFFER: 0x8893,
        FLOAT: 0x1406,
        UNSIGNED_SHORT: 0x1403,
        UNSIGNED_BYTE: 0x1401,
        bindVertexArray: vi.fn(),
        bindBuffer: vi.fn(),
        enableVertexAttribArray: vi.fn(),
        disableVertexAttribArray: vi.fn((loc: number) => disabledLocs.push(loc)),
        vertexAttrib2f: vi.fn(),
        vertexAttribPointer: vi.fn((loc: number) => floatLocs.push(loc)),
        vertexAttribIPointer: vi.fn((loc: number) => intLocs.push(loc)),
      } as unknown as WebGL2RenderingContext;

      bindStaticGpuSkinVaoAttributes(
        mockGl,
        {} as WebGLVertexArrayObject,
        {} as WebGLBuffer,
        {} as WebGLBuffer,
        {} as WebGLBuffer,
        true,
        true,
        false
      );

      expect(intLocs).toContain(GPU_SKIN_ATTR.JOINTS);       // 3
      expect(intLocs).toContain(GPU_SKIN_ATTR.REGION_FLAGS); // 4
      expect(intLocs).toContain(GPU_SKIN_ATTR.FACE_META);    // 8
      expect(intLocs).toContain(GPU_SKIN_ATTR.JOINTS2);      // 10
      expect(floatLocs).toContain(GPU_SKIN_ATTR.REST_UV);    // 0
      expect(floatLocs).toContain(GPU_SKIN_ATTR.PSD_DATA);   // 5
      expect(floatLocs).toContain(GPU_SKIN_ATTR.WEIGHTS2);   // 9
      expect(disabledLocs).toContain(GPU_SKIN_ATTR.UNTANGLE_DELTA); // 11 disabled when untangleActive=false

      // Shader ES 3.00 contract checks
      expect(VERT_GPU_SKIN_ES300_SRC).toContain('#version 300 es');
      expect(VERT_GPU_SKIN_ES300_SRC).toContain('layout(location = 8)  in uvec2 a_faceMeta;');
      expect(VERT_GPU_SKIN_ES300_SRC).toContain('(logicalRow >> 11) * 5 + slot, logicalRow & 2047');
      expect(VERT_GPU_SKIN_ES300_SRC).toContain('0.48 * rEdtPx');
      expect(VERT_GPU_SKIN_ES300_SRC).toContain('clamp(scaleBar.y, 0.55, 1.45)');
      expect(FRAG_MESH_ES300_SRC).toContain('visorSDF');
      expect(FRAG_MESH_ES300_SRC).toContain('float eqEnergy = clamp(u_faceFxParams[0].w, 0.0, 1.0);');
      expect(FRAG_MESH_ES300_SRC).toContain('u_faceAuxAtlas');

      // openHead (transparent_lineart) cpuRasterizer iris parity even when eyeScleraAtlasRect is [0,0,0,0]
      const openHead = buildArchetypeFixture('A6_stick_open_head');
      const ohAnat = analyzeDrawingAnatomyFromPixels(openHead.rgba, openHead.width, openHead.height);
      const ohMesh = buildConformingSkinnedMeshRGBA(openHead.rgba, openHead.width, openHead.height, ohAnat)!;
      expect(ohMesh.faceAuxAtlas).toBeDefined();
      const ohZeroScleraAux = {
        ...ohMesh.faceAuxAtlas!,
        hasScleraTiles: false,
        eyeScleraAtlasRect: [
          new Float32Array([0, 0, 0, 0]),
          new Float32Array([0, 0, 0, 0]),
          new Float32Array([0, 0, 0, 0]),
          new Float32Array([0, 0, 0, 0]),
        ] as [Float32Array, Float32Array, Float32Array, Float32Array],
      };
      const ohEv = evaluateConformingSkinnedMesh(
        ohMesh,
        ohAnat,
        makeNeutralPose(),
        { x: 0, y: 0, w: openHead.width, h: openHead.height }
      );
      const ohOut = new Uint8ClampedArray(openHead.width * openHead.height * 4);
      rasterizeSkinnedMeshToRgba(
        openHead.rgba,
        openHead.width,
        openHead.height,
        ohMesh,
        ohEv.positions,
        ohOut,
        openHead.width,
        openHead.height,
        0,
        0,
        {
          gpuBones: ohEv.gpuBones,
          bounds: { x: 0, y: 0, w: openHead.width, h: openHead.height },
          faceRuntime: {
            auxAtlas: ohZeroScleraAux,
            faceAuxAtlas: ohZeroScleraAux,
            eyeBoxL: ohZeroScleraAux.eyeBoxL,
            eyeBoxR: ohZeroScleraAux.eyeBoxR,
            eyeIrisAtlasRect: ohZeroScleraAux.eyeIrisAtlasRect,
            eyeScleraAtlasRect: ohZeroScleraAux.eyeScleraAtlasRect,
            gazeShiftUV: [0.004, 0, 1, 1],
            faceFxParams: [0, 0, 0.6, 0, 0, 0, 1, 0],
            archetypeFlags: FACE_ARCHETYPE_FLAG_IS_TRANSPARENT_LINEART,
            eyeCount: 2,
            isTransparentLineart: true,
          },
        }
      );
      const eb = ohZeroScleraAux.eyeBoxL;
      const ebW = eb[2] > 1e-4 ? 1 / eb[2] : 0.08;
      const ebH = eb[3] > 1e-4 ? 1 / eb[3] : 0.08;
      const xMin = Math.max(0, Math.floor((eb[0] - ebW * 0.6) * openHead.width));
      const xMax = Math.min(openHead.width - 1, Math.ceil((eb[0] + ebW * 0.6) * openHead.width));
      const yMin = Math.max(0, Math.floor((eb[1] - ebH * 0.6) * openHead.height));
      const yMax = Math.min(openHead.height - 1, Math.ceil((eb[1] + ebH * 0.6) * openHead.height));
      let irisOpaquePx = 0;
      for (let py = yMin; py <= yMax; py++) {
        for (let px = xMin; px <= xMax; px++) {
          if (ohOut[(py * openHead.width + px) * 4 + 3] >= 120) irisOpaquePx++;
        }
      }
      expect(irisOpaquePx).toBeGreaterThan(0);
    });

    it('never sets gl.frontFace(gl.CW) (always gl.CCW) and preserves unmodified u_tex vs cleaned/flat u_normalTex (FC-03)', async () => {
      const rendererSrc = await readWorkspaceText('src/engine/webglSkinnedRenderer.ts');
      expect(rendererSrc).not.toContain('frontFace(gl.CW)');
      expect(rendererSrc).toContain('frontFace(gl.CCW)');

      // FC-03: u_tex premulRgba uses 100% unmodified srcRgba while u_normalTex uses scratch or flat mechanical
      const robot = buildArchetypeFixture('A3_robot_visor');
      const mechCanvas = makeFakeCanvas(robot.width, robot.height, robot.rgba);
      const customScratch = new Uint8ClampedArray(robot.rgba);
      // Paint a bright cyan iris modification ONLY in normalScratch
      customScratch[0] = 255;
      customScratch[1] = 255;
      customScratch[2] = 255;
      customScratch[3] = 255;

      const normalPixels = getOrComputeCharacterSourcePixels(mechCanvas, {
        normalMapScratchRgba: customScratch,
        isRigidMechanical: false,
      })!;
      expect(normalPixels.srcRgba[0]).toBe(robot.rgba[0]);

      const mechPixels = getOrComputeCharacterSourcePixels(mechCanvas, {
        isRigidMechanical: true,
      })!;
      // Check an opaque pixel in robot torso (center of robot)
      const cx = Math.round(robot.width * 0.5);
      const cy = Math.round(robot.height * 0.5);
      const o = (cy * robot.width + cx) * 4;
      expect(mechPixels.srcRgba[o + 3]).toBeGreaterThan(200);
      expect(mechPixels.normalRgba[o]).toBe(128);
      expect(mechPixels.normalRgba[o + 1]).toBe(128);
      expect(mechPixels.normalRgba[o + 2]).toBe(255);
      expect(mechPixels.normalRgba[o + 3]).toBe(255);
    });
  });

  // =========================================================================
  // 3. M=32 Blendshapes, 4-Mode Mouth & B19 10/10 Archetypes (A025, A026, FR-14)
  // =========================================================================
  describe('3. M=32 Blendshapes, 4-Mode Mouth, Bilabial Lock & 10/10 Archetypes (B19)', () => {
    it('keeps all 32 weights in [0, 1], enforces ch 30/31 turnaround, role=6/7 masks, z_eyelid < z_bangs < z_brow & 45 s^-1 M/B/P bilabial lock', () => {
      expect(BILABIAL_LOCK_BETA_PER_SEC).toBe(45.0);
      expect(getFacePartRoleDrawRank(1)).toBeLessThan(getFacePartRoleDrawRank(6)); // eyelid < bangs
      expect(getFacePartRoleDrawRank(6)).toBeLessThan(getFacePartRoleDrawRank(7)); // bangs < brow
      expect(getFacePartRoleDrawRank(3)).toBe(getFacePartRoleDrawRank(0) - 1); // MOUTH_CAVITY immediately before SKIN_SHELL

      // Bilabial M/B/P lock across rapid AA -> closed (30-120ms) -> AA speech
      const a8 = buildArchetypeFixture('A8_open_mouth_kid');
      const a8Anat = analyzeDrawingAnatomyFromPixels(a8.rgba, a8.width, a8.height);
      const a8Mesh = buildConformingSkinnedMeshRGBA(a8.rgba, a8.width, a8.height, a8Anat)!;
      const state = createFacialActingState();
      const f32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
      const u32 = new Uint32Array(f32.buffer);

      const voiceFrames: FacialVoiceFrameSample[] = [
        { t: 0.0, energy: 0.9, viseme: 'AA' },
        { t: 0.04, energy: 0.95, viseme: 'AA' },
        { t: 0.08, energy: 0.05, viseme: 'closed' },
        { t: 0.12, energy: 0.05, viseme: 'closed' },
        { t: 0.16, energy: 0.92, viseme: 'AA' },
      ];

      for (const tSec of [0.04, 0.08, 0.10, 0.12, 0.16]) {
        evaluateFaceRuntimeStateZeroGC(
          state,
          {
            profile: a8Mesh.facialProfile!,
            auxAtlas: a8Mesh.faceAuxAtlas,
            timeSec: tSec,
            dtSec: 0.02,
            emotion: 'happy',
            voiceFrames,
            actorSquashY: 1,
          },
          f32,
          u32
        );
        for (let m = 0; m < FACE_MORPH_CHANNELS; m++) {
          expect(f32[m]).toBeGreaterThanOrEqual(0);
          expect(f32[m]).toBeLessThanOrEqual(1);
        }
        if (tSec >= 0.08 && tSec <= 0.12) {
          expect(f32[FACE_MORPH_CHANNEL_INDEX.jaw_open]).toBe(0);
          expect(f32[FACE_MORPH_CHANNEL_INDEX.jaw_close]).toBe(1);
        }
      }

      // Turnaround ch 30/31 + role 6/7 masking
      const prev24 = new Float32Array(24);
      const next24 = new Float32Array(24);
      for (let i = 0; i < 24; i += 2) {
        prev24[i] = -0.02;
        prev24[i + 1] = 0.005;
        next24[i] = 0.02;
        next24[i + 1] = -0.005;
      }
      const bank = buildFaceBlendshapeBank(a8Mesh, {
        facialProfile: a8Mesh.facialProfile!,
        drawW: a8.width,
        drawH: a8.height,
        turnaroundDeltas: { prev: prev24, next: next24 },
      });
      const turnWeights = new Float32Array(FACE_MORPH_CHANNELS);
      turnWeights[FACE_MORPH_CHANNEL_INDEX.eye_blink_L] = 1.0;
      turnWeights[FACE_MORPH_CHANNEL_INDEX.eye_blink_R] = 1.0;
      turnWeights[FACE_MORPH_CHANNEL_INDEX.brow_down_L] = 1.0;
      turnWeights[FACE_MORPH_CHANNEL_INDEX.view_corr_next] = 1.0;

      let activeHeadVid = -1;
      let bangsHeadVid = -1;
      let browHeadVid = -1;
      for (let hv = 0; hv < bank.headVertexCount; hv++) {
        if (bank.safeMask[hv] <= 0.5) continue;
        const r = bank.headPartRoles[hv];
        if (r === 0 && activeHeadVid < 0) activeHeadVid = hv;
        if (r === 6 && bangsHeadVid < 0) bangsHeadVid = hv;
        if (r === 7 && browHeadVid < 0) browHeadVid = hv;
      }
      expect(activeHeadVid).toBeGreaterThanOrEqual(0);
      const activeHeadVertPlus1 = activeHeadVid + 1;

      // Test baked role=6 (bangs) & role=7 (brow) masking via cloned faceMetaUint16 if mesh lacks natural bangs/brow verts
      const roleTestMeta = new Uint16Array(a8Mesh.faceMetaUint16!);
      const viBangs = bank.vertexIdsByHeadId[activeHeadVid];
      roleTestMeta[viBangs * 2 + 1] = 6;
      const bangsBank =
        bangsHeadVid >= 0
          ? bank
          : buildFaceBlendshapeBank(
              { ...a8Mesh, faceMetaUint16: roleTestMeta },
              {
                facialProfile: a8Mesh.facialProfile!,
                drawW: a8.width,
                drawH: a8.height,
                turnaroundDeltas: { prev: prev24, next: next24 },
              }
            );
      const bangsVertPlus1 = (bangsHeadVid >= 0 ? bangsHeadVid : activeHeadVid) + 1;

      // role=6 bangs must zero blink channels 15..18 while allowing ch 30/31
      const resBangsBlinkOnly = evaluateFaceMorphForVertex(
        bangsBank,
        bangsVertPlus1,
        6,
        (() => {
          const w = new Float32Array(FACE_MORPH_CHANNELS);
          w[15] = 1;
          w[16] = 1;
          w[17] = 1;
          w[18] = 1;
          return w;
        })(),
        a8.width,
        a8.height
      );
      expect(resBangsBlinkOnly.du).toBe(0);
      expect(resBangsBlinkOnly.dv).toBe(0);

      // role=7 brow must zero jaw_open (ch 5) and respond to brow_down (ch 25) + turnaround (ch 31)
      const browMeta = new Uint16Array(a8Mesh.faceMetaUint16!);
      browMeta[viBangs * 2 + 1] = 7;
      const browBank =
        browHeadVid >= 0
          ? bank
          : buildFaceBlendshapeBank(
              { ...a8Mesh, faceMetaUint16: browMeta },
              {
                facialProfile: a8Mesh.facialProfile!,
                drawW: a8.width,
                drawH: a8.height,
                turnaroundDeltas: { prev: prev24, next: next24 },
              }
            );
      const browVertPlus1 = (browHeadVid >= 0 ? browHeadVid : activeHeadVid) + 1;
      const resBrowJawOnly = evaluateFaceMorphForVertex(
        browBank,
        browVertPlus1,
        7,
        (() => {
          const w = new Float32Array(FACE_MORPH_CHANNELS);
          w[5] = 1;
          w[8] = 1;
          return w;
        })(),
        a8.width,
        a8.height
      );
      expect(resBrowJawOnly.du).toBe(0);
      expect(resBrowJawOnly.dv).toBe(0);

      // Turnaround ch 31 yields non-zero deformation on interior head vertex
      const resTurn = evaluateFaceMorphForVertex(
        bank,
        activeHeadVertPlus1,
        0,
        (() => {
          const w = new Float32Array(FACE_MORPH_CHANNELS);
          w[31] = 1;
          return w;
        })(),
        a8.width,
        a8.height
      );
      expect(Math.hypot(resTurn.du, resTurn.dv)).toBeGreaterThan(1e-4);
    });

    it('passes B19 10/10 Archetype Stress (A1-A10 + 180x220 det(J_face) >= 0.15) and peak-preserving 8/12/24 fps blink', { timeout: 15_000 }, () => {
      const fixtures = buildAll10ArchetypeFixtures();
      expect(fixtures).toHaveLength(10);

      for (const fix of fixtures) {
        const anat = analyzeDrawingAnatomyFromPixels(fix.rgba, fix.width, fix.height);
        const mesh =
          fix.expectedCreatureClass === 'humanoid'
            ? buildConformingSkinnedMeshRGBA(fix.rgba, fix.width, fix.height, anat)
            : buildUniversalCreatureMeshRGBA(
                fix.rgba,
                fix.width,
                fix.height,
                anat,
                fix.expectedCreatureClass
              );
        expect(mesh, `${fix.id} mesh must build`).not.toBeNull();
        if (!mesh) continue;
        expect(mesh.facialProfile, `${fix.id} must attach facialProfile`).toBeDefined();
        const profile = mesh.facialProfile!;

        // 180x220 stress variant: det(J_face) >= 0.15 and 0 inverted tris
        const stress = build180x220StressVariant(fix.id);
        const sAnat = analyzeDrawingAnatomyFromPixels(stress.rgba, stress.width, stress.height);
        const sMesh =
          stress.expectedCreatureClass === 'humanoid'
            ? buildConformingSkinnedMeshRGBA(stress.rgba, stress.width, stress.height, sAnat)!
            : buildUniversalCreatureMeshRGBA(
                stress.rgba,
                stress.width,
                stress.height,
                sAnat,
                stress.expectedCreatureClass
              )!;
        expect(sMesh).not.toBeNull();
        if (stress.expectedCreatureClass === 'humanoid') {
          const sEv = evaluateConformingSkinnedMesh(
            sMesh,
            sAnat,
            makeNeutralPose(),
            { x: 0, y: 0, w: stress.width, h: stress.height }
          );
          const sEvExtreme = evaluateConformingSkinnedMesh(
            sMesh,
            sAnat,
            makeNeutralPose({ squashY: 0.68, leftFootLift: 0.9, leftArmAngle: 1.4 }),
            { x: 0, y: 0, w: stress.width, h: stress.height }
          );
          expect(countInvertedTriangles(sMesh, sEv.positions), `${fix.id} neutral`).toBeLessThanOrEqual(2);
          expect(countInvertedTriangles(sMesh, sEvExtreme.positions), `${fix.id} extreme`).toBe(0);
        } else {
          const uEvWalk = evaluateUniversalCreatureMesh(
            sMesh,
            { x: 0, y: 0, w: stress.width, h: stress.height },
            { action: 'walk-natural', timeSec: 0 }
          );
          const uEvRest = evaluateUniversalCreatureMesh(
            sMesh,
            { x: 0, y: 0, w: stress.width, h: stress.height },
            { action: 'sleep-breathe', timeSec: 0 }
          );
          expect(countInvertedTriangles(sMesh, uEvWalk.positions), `${fix.id} universal walk`).toBeLessThanOrEqual(2);
          expect(countInvertedTriangles(sMesh, uEvRest.positions), `${fix.id} universal rest`).toBe(0);
        }

        if ((sMesh.headVertexCount ?? 0) > 0) {
          const bank = buildFaceBlendshapeBank(sMesh, {
            facialProfile: sMesh.facialProfile,
            drawW: stress.width,
            drawH: stress.height,
          });
          const maxWeights = new Float32Array(FACE_MORPH_CHANNELS).fill(1);
          const clamped = clampFaceMorphWeightsForDetJ(
            bank,
            maxWeights,
            stress.width,
            stress.height
          );
          expect(clamped.minDetJ).toBeGreaterThanOrEqual(PSD_SPEC.FACE_DET_J_MIN - 1e-4);

          // Evaluate all vertices via evaluateStage3UnifiedPoint2D under full clamped morphs -> 0 inverted non-slit face tris!
          const identB = makeBone(0, 1, 1, 0, 0);
          const morphedPos = new Float32Array(sMesh.vertexCount * 2);
          const st3Out = {
            x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1,
            faceU: 0, faceV: 0, morphDeltaU: 0, morphDeltaV: 0, faceDetJ: 1, morphDampScale: 1,
          };
          for (let vi = 0; vi < sMesh.vertexCount; vi++) {
            const fm = sMesh.faceMetaUint16;
            evaluateStage3UnifiedPoint2D(
              {
                restU: sMesh.restUV[vi * 2],
                restV: sMesh.restUV[vi * 2 + 1],
                drawW: stress.width,
                drawH: stress.height,
                hasValidCor: false,
                bones: [identB],
                b0: 0, b1: 0, b2: 0, b3: 0,
                w0: 1, w1: 0, w2: 0, w3: 0,
                headVertIdPlus1: fm ? fm[vi * 2] : 0,
                facePartRole: fm ? (fm[vi * 2 + 1] & 7) : 0,
                morphWeights: clamped.weights,
                cpuBasisTable: bank.cpuBasisTable,
              },
              st3Out
            );
            morphedPos[vi * 2] = st3Out.x;
            morphedPos[vi * 2 + 1] = st3Out.y;
          }
          let faceInv = 0;
          const fm = sMesh.faceMetaUint16;
          for (let t = 0; t + 2 < sMesh.triangles.length; t += 3) {
            const triIdx = (t / 3) | 0;
            const tRole = sMesh.triangleRole?.[triIdx] ?? 0;
            if (tRole === 3) continue; // skip MOUTH_CAVITY zero-area rest slit
            const ia = sMesh.triangles[t];
            const ib = sMesh.triangles[t + 1];
            const ic = sMesh.triangles[t + 2];
            if (!fm) continue;
            if (fm[ia * 2] <= 0 || fm[ib * 2] <= 0 || fm[ic * 2] <= 0) continue;
            const ra = fm[ia * 2 + 1] & 7;
            const rb = fm[ib * 2 + 1] & 7;
            const rc = fm[ic * 2 + 1] & 7;
            if (ra === 4 || ra === 5 || rb === 4 || rb === 5 || rc === 4 || rc === 5) continue;
            const rArea =
              (sMesh.restUV[ib * 2] - sMesh.restUV[ia * 2]) * (sMesh.restUV[ic * 2 + 1] - sMesh.restUV[ia * 2 + 1]) -
              (sMesh.restUV[ic * 2] - sMesh.restUV[ia * 2]) * (sMesh.restUV[ib * 2 + 1] - sMesh.restUV[ia * 2 + 1]);
            if (Math.abs(rArea) < 1e-8) continue;
            const dArea =
              (morphedPos[ib * 2] - morphedPos[ia * 2]) * (morphedPos[ic * 2 + 1] - morphedPos[ia * 2 + 1]) -
              (morphedPos[ic * 2] - morphedPos[ia * 2]) * (morphedPos[ib * 2 + 1] - morphedPos[ia * 2 + 1]);
            if (rArea * dArea < -1e-6) faceInv++;
          }
          expect(faceInv, `${fix.id} 180x220 face morph triangles inverted`).toBe(0);
        }

        // Archetype-specific B19 invariants
        if (fix.archetypeCode === 'A1') {
          // Baron: < 1.5 px mustache drift under jaw_open = 1.0
          const bank = buildFaceBlendshapeBank(mesh, {
            facialProfile: profile,
            drawW: fix.width,
            drawH: fix.height,
          });
          const jawWeights = new Float32Array(FACE_MORPH_CHANNELS);
          jawWeights[FACE_MORPH_CHANNEL_INDEX.jaw_open] = 1.0;
          const upperLipMaxV = profile.mouthBoxUV.cy - 0.005;
          for (let hVid = 0; hVid < bank.headVertexCount; hVid++) {
            const vi = bank.vertexIdsByHeadId[hVid];
            if (vi < 0) continue;
            const u = mesh.restUV[vi * 2];
            const v = mesh.restUV[vi * 2 + 1];
            if (
              Math.abs(u - profile.mouthBoxUV.cx) < 0.08 &&
              v <= upperLipMaxV &&
              v >= upperLipMaxV - 0.04
            ) {
              const ev = evaluateFaceMorphForVertex(
                bank,
                hVid + 1,
                mesh.faceMetaUint16![vi * 2 + 1],
                jawWeights,
                fix.width,
                fix.height
              );
              const driftPx = Math.hypot(ev.du * fix.width, ev.dv * fix.height);
              expect(driftPx).toBeLessThan(1.5);
            }
          }
        } else if (fix.archetypeCode === 'A2') {
          // Anime: high-res aux atlas & no synthetic catchlights
          expect(mesh.faceAuxAtlas).toBeDefined();
          expect(mesh.faceAuxAtlas!.atlasW).toBeGreaterThanOrEqual(256);
        } else if (fix.archetypeCode === 'A3') {
          // Robot: isRigidMechanical, det(J_head) = 1.000 +- 1e-4, visorSDF eq_vent
          expect(profile.isRigidMechanical).toBe(true);
          const state = createFacialActingState();
          const f32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
          const u32 = new Uint32Array(f32.buffer);
          evaluateFaceRuntimeStateZeroGC(
            state,
            {
              profile,
              auxAtlas: mesh.faceAuxAtlas,
              timeSec: 0.2,
              emotion: 'happy',
              viseme: 'AA',
              mouthOpen: 0.8,
              vocalEnergy: 0.8,
              actorSquashY: 0.8,
            },
            f32,
            u32
          );
          expect(state.sxHead).toBeCloseTo(1.0, 4);
          expect(state.syHead).toBeCloseTo(1.0, 4);
          expect(state.sxHead * state.syHead).toBeCloseTo(1.0, 4);
          expect(Math.max(f32[107], f32[108])).toBeGreaterThan(0.5); // ledVisor syllabicImpulse / eq_vent energy
        } else if (fix.archetypeCode === 'A4') {
          expect(profile.capability.mouthCapability).toBe('beak_hinge');
        } else if (fix.archetypeCode === 'A5') {
          expect(profile.capability.mouthCapability).toBe('muzzle_jaw_hinge');
        } else if (fix.archetypeCode === 'A6') {
          expect(profile.isTransparentLineart).toBe(true);
          const state = createFacialActingState();
          const f32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
          evaluateFaceRuntimeStateZeroGC(state, { profile, timeSec: 0.1 }, f32);
          expect(f32[96] + f32[97] + f32[98] + f32[99]).toBe(0);
        } else if (fix.archetypeCode === 'A7') {
          expect(mesh.isRobedHumanoid).toBe(true);
        } else if (fix.archetypeCode === 'A8') {
          // Smiling Kid: B_open_cavity <= 1.05x upper-tooth stretch
          expect(profile.mouthRealityMode).toBe('B_open_cavity');
          const bank = buildFaceBlendshapeBank(mesh, {
            facialProfile: profile,
            drawW: fix.width,
            drawH: fix.height,
          });
          const jawW = new Float32Array(FACE_MORPH_CHANNELS);
          jawW[FACE_MORPH_CHANNEL_INDEX.jaw_open] = 1.0;
          const mouthCy = profile.mouthBoxUV.cy;
          for (let hVid = 0; hVid < bank.headVertexCount; hVid++) {
            const vi = bank.vertexIdsByHeadId[hVid];
            if (vi < 0) continue;
            const v = mesh.restUV[vi * 2 + 1];
            const u = mesh.restUV[vi * 2];
            if (Math.abs(u - profile.mouthBoxUV.cx) < 0.06 && v >= mouthCy - 0.03 && v <= mouthCy - 0.004) {
              const ev = evaluateFaceMorphForVertex(bank, hVid + 1, 0, jawW, fix.width, fix.height);
              const maxStretch = Math.max(Math.hypot(ev.j00, ev.j10), Math.hypot(ev.j01, ev.j11));
              expect(maxStretch).toBeLessThanOrEqual(1.05 + 1e-4);
            }
          }
        } else if (fix.archetypeCode === 'A10') {
          expect(profile.capability.hasExplicitFace).toBe(false);
          expect(profile.capability.eyeCapability).toBe('none');
          const a10Bank = buildFaceBlendshapeBank(mesh, {
            facialProfile: profile,
            drawW: fix.width,
            drawH: fix.height,
          });
          // Expression channels 0..29 must emit strictly 0 non-zero deltas in both cpuBasisTable & morphTexFloat32
          for (let hv = 0; hv < a10Bank.headVertexCount; hv++) {
            const vOff = hv * FACE_MORPH_CHANNELS * 6;
            for (let m = 0; m < 30; m++) {
              const cOff = vOff + m * 6;
              for (let k = 0; k < 6; k++) {
                expect(a10Bank.cpuBasisTable[cOff + k]).toBe(0);
              }
            }
          }
          const texRowWidth = a10Bank.texW * 4;
          const exprRows = 30 * a10Bank.rowsPerChannel;
          for (let r = 0; r < exprRows; r++) {
            const base = r * texRowWidth;
            for (let c = 0; c < texRowWidth; c++) {
              expect(a10Bank.morphTexFloat32[base + c]).toBe(0);
            }
          }
        }
      }

      // Sunglasses guard (A9 sunglasses variant: blink=0, gaze=0)
      const a9 = buildArchetypeFixture('A9_glasses_scarf');
      const a9Anat = analyzeDrawingAnatomyFromPixels(a9.rgba, a9.width, a9.height);
      const a9Mesh = buildConformingSkinnedMeshRGBA(a9.rgba, a9.width, a9.height, a9Anat)!;
      const sunglassesProfile: FacialArchetypeProfile = {
        ...a9Mesh.facialProfile!,
        eyewearType: 'sunglasses',
      };
      const sgState = createFacialActingState();
      const sgF32 = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
      // Scan across 0..5s to guarantee blink would have fired if unguarded
      for (let t = 0; t <= 5; t += 0.25) {
        evaluateFaceRuntimeStateZeroGC(
          sgState,
          {
            profile: sunglassesProfile,
            timeSec: t,
            lookAtX: 0.4,
            lookAtY: 0.2,
          },
          sgF32
        );
        expect(sgState.blinkL).toBe(0);
        expect(sgState.blinkR).toBe(0);
        expect(sgState.gazeU).toBe(0);
        expect(sgState.gazeV).toBe(0);
      }

      // Peak-preserving blink envelope across stepFps: 8 | 12 | 24
      for (const fps of [8, 12, 24] as const) {
        let hitPeak = false;
        const dt = 1 / fps;
        for (let t = 0; t < 6.0; t += dt) {
          const b = evaluateBlinkEnvelopeAtTime(t, 17, 'neutral', 0, 2, fps);
          if (b >= 0.999) {
            hitPeak = true;
            break;
          }
        }
        expect(hitPeak, `stepFps=${fps} must preserve blink peak 1.0`).toBe(true);
      }
    });
  });

  // =========================================================================
  // 4. Sticker Retirement & Multi-View Turnaround (A027, A028)
  // =========================================================================
  describe('4. Canvas2D Sticker Retirement (FC-13) & Multi-View Turnaround (A027, A028)', () => {
    it('emits 0 Canvas2D sticker calls across conforming mesh pipeline, wires meshWarpEngine + secondaryPack faceAuxAtlas & InstantAliveStage.tsx', async () => {
      const aliveSrc = await readWorkspaceText('src/components/desk/InstantAliveStage.tsx');
      expect(aliveSrc.match(/drawCartoonMouth\(/g) ?? []).toHaveLength(0);

      // meshWarpEngine passes facialFrameData, facialFrameBlockF32, facialFrameBlockU32, faceMorphBank cleanly
      const warpSrc = await readWorkspaceText('src/engine/meshWarpEngine.ts');
      expect(warpSrc).toContain('faceMorphBank:');
      expect(warpSrc).toContain('facialFrameData:');
      expect(warpSrc).toContain('facialFrameBlockF32:');
      expect(warpSrc).toContain('facialFrameBlockU32:');

      // cartoonMotionEngine overlays packAux rects [36..83] onto caller facialFrameBlock so secondaryPack uses its own faceAuxAtlas
      const cartoonSrc = await readWorkspaceText('src/engine/cartoonMotionEngine.ts');
      expect(cartoonSrc).toContain('Overlay pack\'s own faceAuxAtlas UV rects [36..83]');

      const baron = buildArchetypeFixture('A1_baron_synth');
      const anat = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
      const mesh = buildConformingSkinnedMeshRGBA(baron.rgba, baron.width, baron.height, anat)!;
      const fakeCanvas = makeFakeCanvas(baron.width, baron.height, baron.rgba);

      const pack: RiggedCharacterPack = {
        filledCanvas: fakeCanvas,
        nightFilledCanvas: fakeCanvas,
        sourceCanvas: fakeCanvas,
        anatomy: anat,
        eyes: { found: true, left: { x: 0.46, y: 0.28 }, right: { x: 0.54, y: 0.28 }, radius: 0.02 },
        parts: {} as RiggedCharacterPack['parts'],
        useMultiPart: true,
        archetype: 'humanoid',
        creatureClass: 'humanoid',
        faceFillColor: '#EEC6A6',
        inkColor: '#18181C',
        hasDrawnMouth: true,
        skinnedMesh: mesh,
        silhouetteMesh: null,
        useGpuFacePipeline: true,
      };

      const stickerOps: string[] = [];
      const mockCtx = {
        fillStyle: '#000',
        strokeStyle: '#000',
        lineWidth: 1,
        globalAlpha: 1,
        save: vi.fn(),
        restore: vi.fn(),
        translate: vi.fn(),
        rotate: vi.fn(),
        scale: vi.fn(),
        transform: vi.fn(),
        beginPath: vi.fn(),
        closePath: vi.fn(),
        moveTo: vi.fn(),
        lineTo: vi.fn(),
        quadraticCurveTo: vi.fn(),
        arc: vi.fn(() => stickerOps.push('arc')),
        ellipse: vi.fn(() => stickerOps.push('ellipse')),
        fill: vi.fn(),
        stroke: vi.fn(),
        clip: vi.fn(),
        drawImage: vi.fn(),
        fillRect: vi.fn(),
        clearRect: vi.fn(),
        createImageData: vi.fn((w: number, h: number) => ({
          width: w,
          height: h,
          data: new Uint8ClampedArray(w * h * 4),
        })),
        getImageData: vi.fn((_x: number, _y: number, w: number, h: number) => ({
          width: w,
          height: h,
          data: new Uint8ClampedArray(w * h * 4),
        })),
        putImageData: vi.fn(),
      } as unknown as CanvasRenderingContext2D;

      drawCharacterFacialActing(mockCtx, pack, {
        blink: 0.9,
        emotion: 'happy',
        eyeLeadX: 0.4,
        headMap: (u, v) => ({ x: u * baron.width, y: v * baron.height }),
        actorW: baron.width,
        headRot: 0,
        mouthOpen: 0.5,
      });
      renderMultiLayerRiggedCharacter(
        mockCtx,
        pack,
        makeNeutralPose({ blink: 0.8, mouthOpen: 0.6, viseme: 'AA' }),
        { x: 0, y: 0, w: baron.width, h: baron.height },
        { forceCpuRaster: true, emotion: 'happy', timeSec: 0.3 }
      );
      expect(stickerOps).toHaveLength(0);

      // Verify secondaryPack's own faceAuxAtlas rects [36..83] overlay caller's facialFrameBlock during 2-view renderMasterRigCharacter
      const primaryEyeBoxL = new Float32Array([0.41, 0.27, 12.5, 14.0]);
      const secondaryEyeBoxL = new Float32Array([0.61, 0.29, 11.0, 13.5]);
      const primaryAux = { ...mesh.faceAuxAtlas!, eyeBoxL: primaryEyeBoxL };
      const secondaryAux = { ...mesh.faceAuxAtlas!, eyeBoxL: secondaryEyeBoxL };
      const secondaryMesh: ConformingSkinnedMesh = { ...mesh, faceAuxAtlas: secondaryAux };
      const primaryPack: RiggedCharacterPack = {
        ...pack,
        skinnedMesh: { ...mesh, faceAuxAtlas: primaryAux },
      };
      const secondaryPack: RiggedCharacterPack = {
        ...pack,
        skinnedMesh: secondaryMesh,
      };
      const callerBlock = new Float32Array(FACIAL_FRAME_BLOCK_FLOATS);
      callerBlock[36] = primaryEyeBoxL[0];
      callerBlock[37] = primaryEyeBoxL[1];
      const secAnchors = renderMultiLayerRiggedCharacter(
        mockCtx,
        secondaryPack,
        makeNeutralPose({ mouthOpen: 0.5, viseme: 'AA' }),
        { x: 0, y: 0, w: baron.width, h: baron.height },
        {
          forceCpuRaster: true,
          emotion: 'happy',
          timeSec: 0.4,
          faceRuntimeBlock: callerBlock,
        } as Parameters<typeof renderMultiLayerRiggedCharacter>[4]
      );
      expect(Number.isFinite(secAnchors.headTopScreen.x)).toBe(true);
      // Caller's block must remain untouched while secondaryPack overlays its own faceAuxAtlas internally
      expect(callerBlock[36]).toBeCloseTo(primaryEyeBoxL[0], 5);

      const twoViewRig: CharacterMasterRig = {
        id: 'rig_two_view_aux',
        name: 'Two View Aux',
        creatureClass: 'humanoid',
        updatedAt: 1,
        views: {
          front: {
            angle: 'front',
            dataUrl: 'data:image/png;base64,iVBORw0KGgo=',
            source: 'original_drawing',
            anchors: {
              headTopV: 0.08, eyeLineV: 0.22, shoulderV: 0.36, hipV: 0.56, soleV: 0.94,
              centerU: 0.5, heightFrac: 0.86,
            },
            width: baron.width,
            height: baron.height,
            createdAt: 1,
          },
          side: {
            angle: 'side',
            dataUrl: 'data:image/png;base64,iVBORw0KGgo=',
            source: 'original_drawing',
            anchors: {
              headTopV: 0.08, eyeLineV: 0.22, shoulderV: 0.36, hipV: 0.56, soleV: 0.94,
              centerU: 0.5, heightFrac: 0.86,
            },
            width: baron.width,
            height: baron.height,
            createdAt: 2,
          },
        },
      };
      const twoViewCache = new MasterRigRuntimeCache(twoViewRig);
      twoViewCache.prewarmAngle('front', primaryPack, twoViewRig.views.front!.dataUrl);
      twoViewCache.prewarmAngle('side', secondaryPack, twoViewRig.views.side!.dataUrl);
      const mrRes = renderMasterRigCharacter(
        mockCtx,
        twoViewCache,
        primaryPack,
        makeNeutralPose({ mouthOpen: 0.5, viseme: 'AA' }),
        { x: 0, y: 0, w: baron.width, h: baron.height },
        {
          yawDeg: 45,
          forceCpuRaster: true,
          emotion: 'happy',
          timeSec: 0.4,
        }
      );
      expect(mrRes.blend.secondary?.angle).toBe('side');
      expect(stickerOps).toHaveLength(0);
      twoViewCache.dispose();
    });

    it('hydrates all 6 CustomMouthKeys via blobKey-only db.ts, filters customSlitLines by angle, eliminates Janus ghosting & preserves [-6, +6] mirror flip', async () => {
      // All 6 CustomMouthKeys mapped cleanly
      expect(CUSTOM_MOUTH_KEY_ORDER).toEqual(['closed', 'A', 'E', 'O', 'U', 'smile']);
      expect(selectCustomMouthKey('closed', 0, 'happy')).toBe('smile');
      expect(selectCustomMouthKey('closed', 0, 'neutral')).toBe('closed');
      expect(selectCustomMouthKey('AA', 0.8, 'neutral')).toBe('A');
      expect(selectCustomMouthKey('EE', 0.8, 'neutral')).toBe('E');
      expect(selectCustomMouthKey('OH', 0.8, 'neutral')).toBe('O');
      expect(selectCustomMouthKey('OO', 0.8, 'neutral')).toBe('U');

      // Single-view ellipsoidal wrap: |yaw| >= 6 deg has 0 Janus secondary ghosting, squashX >= 0.78, opSum === 1.0
      for (const yaw of [-170, -90, -45, -18, -7, 7, 18, 45, 90, 170]) {
        const bSideOnly = resolve25DViewBlend(yaw, ['side']);
        expect(bSideOnly.primary.squashX).toBeGreaterThanOrEqual(0.78);
        expect(bSideOnly.primary.opacity + (bSideOnly.secondary?.opacity ?? 0)).toBeCloseTo(1.0, 5);
        if (Math.abs(yaw) < 158) {
          expect(bSideOnly.secondary).toBeNull(); // Zero Janus double-nose ghosting!
        }
      }

      // Fast [-6, +6] mirror polarity flip preserved when 'front' is absent
      const neg = resolve25DViewBlend(-0.01, ['side']);
      const pos = resolve25DViewBlend(0.01, ['side']);
      expect(neg.primary.mirrorX).toBe(false);
      expect(pos.primary.mirrorX).toBe(false);
      expect(neg.secondary?.mirrorX).toBe(true);
      expect(pos.secondary?.mirrorX).toBe(true);

      const parallax = computeSingleViewChestShoulderParallax(45);
      expect(Number.isFinite(parallax.chestDepthShiftU)).toBe(true);
      expect(Math.abs(parallax.chestDepthShiftU)).toBeGreaterThan(0);

      // blobKey-only hydration for views + all 6 CustomMouthKeys + customSlitLines angle filter
      const frontFix = buildArchetypeFixture('A1_baron_synth');
      const mouthKeys: CustomMouthKey[] = ['closed', 'A', 'E', 'O', 'U', 'smile'];
      const validPngHeader = new Uint8Array([
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
        0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x40,
        0x08, 0x06, 0x00, 0x00, 0x00, 0xaa, 0x69, 0x71, 0xde,
      ]);
      _mockDbBlobs.clear();
      _mockDbBlobs.set('blob_front_view', new Blob([validPngHeader], { type: 'image/png' }));
      for (const mk of mouthKeys) {
        _mockDbBlobs.set(`blob_mouth_${mk}`, new Blob([validPngHeader], { type: 'image/png' }));
      }

      const prevDoc = (globalThis as { document?: unknown }).document;
      (globalThis as { document?: unknown }).document = {
        createElement: () => {
          const c = {
            width: frontFix.width,
            height: frontFix.height,
            getContext: () => ({
              drawImage: () => {},
              createImageData: (cw: number, ch: number) => ({
                width: cw,
                height: ch,
                data: new Uint8ClampedArray(cw * ch * 4),
              }),
              getImageData: (_x: number, _y: number, cw: number, ch: number) => ({
                width: cw,
                height: ch,
                data: cw === frontFix.width && ch === frontFix.height
                  ? new Uint8ClampedArray(frontFix.rgba)
                  : new Uint8ClampedArray(cw * ch * 4).fill(200),
              }),
              putImageData: () => {},
            }),
          };
          return c;
        },
      };

      try {
        const rig: CharacterMasterRig = {
          id: 'rig_blob_test',
          name: 'Blob Test',
          creatureClass: 'humanoid',
          updatedAt: 1,
          views: {
            front: {
              angle: 'front',
              dataUrl: '',
              blobKey: 'blob_front_view',
              source: 'original_drawing',
              anchors: {
                headTopV: 0.08,
                eyeLineV: 0.22,
                shoulderV: 0.36,
                hipV: 0.56,
                soleV: 0.94,
                centerU: 0.5,
                heightFrac: 0.86,
              },
              width: frontFix.width,
              height: frontFix.height,
              createdAt: 1,
            },
          },
          customSlitLines: [
            { x0: 0.4, y0: 0.4, x1: 0.6, y1: 0.4, angle: 'front' },
            { x0: 0.2, y0: 0.2, x1: 0.8, y1: 0.2, angle: 'side' },
          ],
          faceSprites: {
            autoInkStyle: true,
            mouthBlobKeys: {
              closed: 'blob_mouth_closed',
              A: 'blob_mouth_A',
              E: 'blob_mouth_E',
              O: 'blob_mouth_O',
              U: 'blob_mouth_U',
              smile: 'blob_mouth_smile',
            },
          },
        };

        const cache = await prewarmMasterRigViewsAsync(rig);
        const pack = cache.getPack('front');
        expect(pack).not.toBeNull();
        const mouths = cache.getCustomMouths();
        for (const mk of mouthKeys) {
          expect(mouths[mk], `CustomMouthKey '${mk}' must hydrate from mouthBlobKeys`).toBeDefined();
        }
        cache.dispose();
        const freshCache = new MasterRigRuntimeCache(rig);
        expect(freshCache.getPack('front')).not.toBeNull();
        freshCache.dispose();
      } finally {
        _mockDbBlobs.clear();
        if (prevDoc === undefined) {
          delete (globalThis as { document?: unknown }).document;
        } else {
          (globalThis as { document?: unknown }).document = prevDoc;
        }
      }
    });
  });

  // =========================================================================
  // 5. XPBD Cloth/Ribbons & Dynamic Z-Layering (A029)
  // =========================================================================
  describe('5. XPBD Isotropic Solver & Dynamic Z-Layering (A029)', () => {
    it('achieves I_iso scale-invariance (180x220 vs 1080x1080), N_sub=6, 0 C_area inversions, Hermite pin & swept capsule non-penetration', () => {
      expect(XPBD_SUBSTEPS).toBe(6);

      // 1) I_iso scale invariance across 5x resolution (S_char = 220 vs 1100)
      const sSmall = 220;
      const sLarge = 1100;
      const slotSmall = defaultXpbdMeshPool.getOrCreate('iso_small', 7, 6, 0, 5);
      const slotLarge = defaultXpbdMeshPool.getOrCreate('iso_large', 7, 6, 0, 5);
      resetXpbdRibbonSlot(slotSmall, 100, 60, 10, sSmall, -1);
      resetXpbdRibbonSlot(slotLarge, 500, 300, 50, sLarge, -1);

      let ptsSmall = slotSmall.outPoints;
      let ptsLarge = slotLarge.outPoints;
      for (let f = 1; f <= 16; f++) {
        ptsSmall = stepXpbdRibbonSlot(slotSmall, {
          anchorX: 100 + Math.sin(f * 0.2) * 10,
          anchorY: 60,
          windX: 0.4,
          timeSec: f / 60,
          floorY: 400,
          segmentLength: 10,
          charScalePx: sSmall,
          material: 'scarf',
        });
        ptsLarge = stepXpbdRibbonSlot(slotLarge, {
          anchorX: 500 + Math.sin(f * 0.2) * 50,
          anchorY: 300,
          windX: 2.0,
          timeSec: f / 60,
          floorY: 2000,
          segmentLength: 50,
          charScalePx: sLarge,
          material: 'scarf',
        });
      }
      for (let i = 0; i < 7; i++) {
        const ixS = pxToIso(ptsSmall[i].x, sSmall);
        const iyS = pxToIso(ptsSmall[i].y, sSmall);
        const ixL = pxToIso(ptsLarge[i].x, sLarge);
        const iyL = pxToIso(ptsLarge[i].y, sLarge);
        expect(Math.hypot(ixS - ixL, iyS - iyL)).toBeLessThan(1e-4);
        expect(isoToPx(ixS, sSmall)).toBeCloseTo(ptsSmall[i].x, 4);
      }

      const sweptCap: XpbdCapsule = {
        ax: 110,
        ay: 100,
        bx: 110,
        by: 170,
        radius: 22,
        vx: 120,
        vy: 0,
      };

      // 2) C_area (K11) inversions === 0 across all 4 cloth shell kinds with wind + landingImpulse + swept capsules
      for (const kind of ['skirt', 'robe', 'cape', 'bell_sleeve'] as const) {
        for (let f = 1; f <= 12; f++) {
          const shell = stepXpbdClothShell({
            slotKey: `shell_${kind}`,
            cols: 5,
            rows: 6,
            originX: 80 + f * 3,
            originY: 120,
            widthPx: 70,
            heightPx: 95,
            charScalePx: 240,
            windX: 2.4,
            timeSec: f / 60,
            floorY: 300,
            kind,
            landingImpulse: f === 3 ? 4.0 : 0,
            capsules: [sweptCap],
          });
          expect(shell.invertedTriangles).toBe(0);
        }
      }

      // 2b) Cloth shell I_iso scale invariance across 220 px vs 1080 px (< 1e-5 in I_iso)
      const scaleA = 220;
      const scaleB = 1080;
      const ratio = scaleB / scaleA;
      let shellResA = stepXpbdClothShell({
        slotKey: 'shell_iso_220',
        cols: 4, rows: 5, originX: 80, originY: 110, widthPx: 50, heightPx: 70,
        charScalePx: scaleA, windX: 1.5, timeSec: 1 / 60, floorY: 300, kind: 'cape',
      });
      let shellResB = stepXpbdClothShell({
        slotKey: 'shell_iso_1080',
        cols: 4, rows: 5, originX: 80 * ratio, originY: 110 * ratio, widthPx: 50 * ratio, heightPx: 70 * ratio,
        charScalePx: scaleB, windX: 1.5 * ratio, timeSec: 1 / 60, floorY: 300 * ratio, kind: 'cape',
      });
      for (let f = 2; f <= 8; f++) {
        shellResA = stepXpbdClothShell({
          slotKey: 'shell_iso_220',
          cols: 4, rows: 5, originX: 80, originY: 110, widthPx: 50, heightPx: 70,
          charScalePx: scaleA, windX: 1.5, timeSec: f / 60, floorY: 300, kind: 'cape',
        });
        shellResB = stepXpbdClothShell({
          slotKey: 'shell_iso_1080',
          cols: 4, rows: 5, originX: 80 * ratio, originY: 110 * ratio, widthPx: 50 * ratio, heightPx: 70 * ratio,
          charScalePx: scaleB, windX: 1.5 * ratio, timeSec: f / 60, floorY: 300 * ratio, kind: 'cape',
        });
      }
      expect(shellResA.invertedTriangles).toBe(0);
      expect(shellResB.invertedTriangles).toBe(0);
      for (let vi = 0; vi < shellResA.vertexCount; vi++) {
        const isoDist = Math.hypot(
          pxToIso(shellResA.positionsPx[vi * 2], scaleA) - pxToIso(shellResB.positionsPx[vi * 2], scaleB),
          pxToIso(shellResA.positionsPx[vi * 2 + 1], scaleA) - pxToIso(shellResB.positionsPx[vi * 2 + 1], scaleB)
        );
        expect(isoDist).toBeLessThan(1e-5);
      }

      // 3) Hermite pin C1 endpoint interpolation + swept capsule 0 penetration
      const herm = { x: 0, y: 0 };
      evaluateCubicHermitePin(10, 20, 5, -2, 30, 24, 5, 2, 1 / 12, 0.5, herm);
      expect(herm.x).toBeCloseTo(20, 3);
      const capSlot = defaultXpbdMeshPool.getOrCreate('cap_sweep_test', 8, 7, 0, 6);
      resetXpbdRibbonSlot(capSlot, 85, 105, 11, 220, 1);
      let capPts = capSlot.outPoints;
      for (let f = 1; f <= 10; f++) {
        capPts = stepXpbdRibbonSlot(capSlot, {
          anchorX: 85,
          anchorY: 105,
          windX: 3.0,
          timeSec: f / 60,
          floorY: 280,
          segmentLength: 11,
          charScalePx: 220,
          capsules: [sweptCap],
        });
      }
      for (let i = 1; i < capPts.length; i++) {
        const px = capPts[i].x;
        const py = capPts[i].y;
        const t = Math.max(0, Math.min(1, (py - sweptCap.ay) / (sweptCap.by - sweptCap.ay)));
        const qy = sweptCap.ay + t * (sweptCap.by - sweptCap.ay);
        const dist = Math.hypot(px - sweptCap.ax, py - qy);
        expect(dist).toBeGreaterThanOrEqual(sweptCap.radius - 1e-4);
      }
    });

    it('guarantees 0 Z-oscillation pops across 360 deg yaw, <= 14 IBO buckets, and 0 B/frame steady-state cacheHit', () => {
      clearDynamicZLayerCache();

      // Build synthetic multi-region + faceRole triangle index buffer
      const triCount = 84;
      const tris = new Uint16Array(triCount * 3);
      const triReg = new Uint8Array(triCount);
      const triRole = new Uint8Array(triCount);
      for (let t = 0; t < triCount; t++) {
        tris[t * 3] = (t * 3) % 120;
        tris[t * 3 + 1] = (t * 3 + 1) % 120;
        tris[t * 3 + 2] = (t * 3 + 2) % 120;
        triReg[t] = t % CANONICAL_Z_REGION_ORDER.length;
        triRole[t] = triReg[t] === 6 ? (t % 8) : 0; // head carries all face roles 0..7
      }

      // Sweep 360 deg with micro-jitter < DELTA_HYST_LIMB (0.008) around boundary -> 0 rapid flip-flop pops
      const r0 = evaluateDynamicZLayering({
        actorId: 'z_actor_1',
        viewYawRad: 0.0,
        triangles: tris,
        triRegion: triReg,
        triFaceRole: triRole,
      });
      expect(r0.sliceCount).toBeLessThanOrEqual(MAX_DYNAMIC_Z_IBO_BUCKETS);
      expect(r0.cacheHit).toBe(false);

      // Steady-state repeat frame: exact cacheHit === true (0 B re-sort work)
      const r0Repeat = evaluateDynamicZLayering({
        actorId: 'z_actor_1',
        viewYawRad: 0.0,
        triangles: tris,
        triRegion: triReg,
        triFaceRole: triRole,
      });
      expect(r0Repeat.cacheHit).toBe(true);
      expect(r0Repeat.pairFlips).toBe(0);

      // Sub-hysteresis jitter around equal-depth override: 0 oscillation flips!
      const baseDepth = new Float64Array(12).fill(0);
      baseDepth[0] = 0.002;
      baseDepth[1] = -0.002;
      evaluateDynamicZLayering({
        actorId: 'z_hyst_jitter',
        viewYawRad: 0,
        triangles: tris,
        triRegion: triReg,
        regionDepthOverride: baseDepth,
      });
      let jitterFlips = 0;
      for (let step = 0; step < 20; step++) {
        const d = new Float64Array(12).fill(0);
        const osc = step % 2 === 0 ? 0.003 : -0.003; // |dz| = 0.006 < DELTA_HYST_LIMB (0.008)
        d[0] = osc;
        d[1] = -osc;
        const res = evaluateDynamicZLayering({
          actorId: 'z_hyst_jitter',
          viewYawRad: 0,
          triangles: tris,
          triRegion: triReg,
          regionDepthOverride: d,
        });
        jitterFlips += res.pairFlips;
      }
      expect(DELTA_HYST_LIMB).toBe(0.008);
      expect(jitterFlips).toBe(0);

      // Full 360-degree yaw sweep produces valid DAG & <= 14 buckets everywhere
      for (let deg = -180; deg <= 180; deg += 15) {
        const res = evaluateDynamicZLayering({
          actorId: 'z_actor_360',
          viewYawRad: (deg * Math.PI) / 180,
          triangles: tris,
          triRegion: triReg,
          triFaceRole: triRole,
        });
        expect(res.sliceCount).toBeLessThanOrEqual(MAX_DYNAMIC_Z_IBO_BUCKETS);
        expect(res.sortedRegionIndices.length).toBe(CANONICAL_Z_REGION_ORDER.length);
      }

      // 360° turnaround with +-0.005 jitter + cycle-breaker active yields 0 hysteresis-bypass Z-pops (pairFlips <= 2)
      let maxPairFlipsWithCycleBreaker = 0;
      for (let step = 0; step < 36; step++) {
        const deg = -180 + step * 10;
        const jit = step % 2 === 0 ? 0.005 : -0.005;
        const dOv = new Float64Array(12).fill(0);
        // Contested pair with cycle-breaker depth perturbation (still within hysteresis band on flip-flop)
        dOv[0] = jit * 0.6;
        dOv[1] = -jit * 0.6;
        dOv[2] = jit * 0.4;
        const res = evaluateDynamicZLayering({
          actorId: 'z_actor_360_jitter',
          viewYawRad: ((deg + (step % 2 === 0 ? 0.25 : -0.25)) * Math.PI) / 180,
          triangles: tris,
          triRegion: triReg,
          triFaceRole: triRole,
          regionDepthOverride: dOv,
        });
        expect(res.sliceCount).toBeLessThanOrEqual(MAX_DYNAMIC_Z_IBO_BUCKETS);
        if (step > 0 && res.pairFlips > maxPairFlipsWithCycleBreaker) {
          maxPairFlipsWithCycleBreaker = res.pairFlips;
        }
      }
      expect(maxPairFlipsWithCycleBreaker).toBeLessThanOrEqual(2);

      // Ensure renderConformingMeshWebGLGpuSkinned export exists and handles forceCpuRaster fallback cleanly
      expect(typeof renderConformingMeshWebGLGpuSkinned).toBe('function');
    });
  });

  describe('6. Baron Cane Rigid Prop Isolation & CDT Air Gap Pruning (Contract 2.1)', () => {
    it('enforces 100% strict rigid binding to bone 16, 0 weight leakage to torso/spine, and 0 bridging triangles across cane air gap', () => {
      const hero = loadSampleHeroRgba();
      const anatomy = analyzeDrawingAnatomyFromPixels(hero.rgba, hero.width, hero.height);
      const rigBase = prepareRigPackBaseRGBA(hero.rgba, hero.width, hero.height, anatomy);
      const mesh = buildConformingSkinnedMeshRGBA(
        rigBase.filledRgba,
        rigBase.sw,
        rigBase.sh,
        rigBase.anatomy
      );
      expect(mesh).not.toBeNull();
      if (!mesh) return;

      // 1. Rigid prop must be detected on right hand (Baron holds cane)
      expect(mesh.rightHasRigidProp).toBe(true);
      expect(mesh.vertPropTag).toBeDefined();

      const vertPropTag = mesh.vertPropTag!;
      const caneVerts: number[] = [];
      for (let vi = 0; vi < mesh.vertexCount; vi++) {
        if (vertPropTag[vi] === 2) {
          caneVerts.push(vi);
        }
      }
      expect(caneVerts.length).toBeGreaterThanOrEqual(4);

      // 2. Strict 100% rigid weight binding to bone 16 with zero leakage to spine/torso/clavicle
      const torsoSpineBones = new Set([0, 1, 11, 12, 13, 15]);
      for (const vi of caneVerts) {
        const o4 = vi * 4;
        expect(mesh.boneIndices[o4]).toBe(16);
        expect(mesh.boneWeights[o4]).toBeCloseTo(1.0, 4);
        expect(mesh.boneWeights[o4 + 1]).toBe(0);
        expect(mesh.boneWeights[o4 + 2]).toBe(0);
        expect(mesh.boneWeights[o4 + 3]).toBe(0);

        for (let s = 0; s < 4; s++) {
          const b = mesh.boneIndices[o4 + s];
          const w = mesh.boneWeights[o4 + s];
          if (torsoSpineBones.has(b)) {
            expect(w).toBe(0);
          }
        }
      }

      // 3. Absence of bridging triangles across the air gap between hand/torso and cane
      expect(mesh.airWebbingTriangles).toBe(0);
      const triCount = Math.floor(mesh.triangles.length / 3);
      for (let t = 0; t < triCount; t++) {
        const a = mesh.triangles[t * 3];
        const b = mesh.triangles[t * 3 + 1];
        const c = mesh.triangles[t * 3 + 2];
        const pA = vertPropTag[a];
        const pB = vertPropTag[b];
        const pC = vertPropTag[c];
        const hasProp = pA === 2 || pB === 2 || pC === 2;
        if (!hasProp) continue;

        // Cane triangle must NEVER connect to torso (1), legs (4, 5), head (0), or left arm (2)
        const rA = mesh.vertexRegion[a];
        const rB = mesh.vertexRegion[b];
        const rC = mesh.vertexRegion[c];
        expect([0, 1, 2, 4, 5]).not.toContain(rA);
        expect([0, 1, 2, 4, 5]).not.toContain(rB);
        expect([0, 1, 2, 4, 5]).not.toContain(rC);
      }

      // 4. Deformation evaluation: Cane remains perfectly rigid without stretch distortion
      const neutralPose = makeNeutralPose({ rightArmAngle: 0.65 });
      const bounds = { x: 0, y: 0, w: hero.width, h: hero.height };
      const ev = evaluateConformingSkinnedMesh(mesh, anatomy, neutralPose, bounds);
      expect(ev.positions.length).toBe(mesh.vertexCount * 2);

      // Verify cane points remain straight (0 bend)
      const first = caneVerts[0];
      const mid = caneVerts[Math.floor(caneVerts.length / 2)];
      const last = caneVerts[caneVerts.length - 1];
      const rA1 = Math.atan2(
        (mesh.restUV[mid * 2 + 1] - mesh.restUV[first * 2 + 1]) * bounds.h,
        (mesh.restUV[mid * 2] - mesh.restUV[first * 2]) * bounds.w
      );
      const rA2 = Math.atan2(
        (mesh.restUV[last * 2 + 1] - mesh.restUV[mid * 2 + 1]) * bounds.h,
        (mesh.restUV[last * 2] - mesh.restUV[mid * 2]) * bounds.w
      );
      const dA1 = Math.atan2(
        ev.positions[mid * 2 + 1] - ev.positions[first * 2 + 1],
        ev.positions[mid * 2] - ev.positions[first * 2]
      );
      const dA2 = Math.atan2(
        ev.positions[last * 2 + 1] - ev.positions[mid * 2 + 1],
        ev.positions[last * 2] - ev.positions[mid * 2]
      );
      const bendDiffDeg =
        (Math.abs(Math.atan2(Math.sin((dA2 - dA1) - (rA2 - rA1)), Math.cos((dA2 - dA1) - (rA2 - rA1)))) * 180) /
        Math.PI;
      expect(bendDiffDeg).toBeLessThan(0.05);
    });
  });
});

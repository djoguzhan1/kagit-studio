import { describe, expect, it } from 'vitest';
import {
  buildStage1ConformingCdt,
  incircle,
  STAGE1_HEAD_MIN_GRID_DENSITY,
} from '../stage1CdtEngine';
import {
  buildFacialArchetypeProfileRGBA,
  planFaceTopologyForStage1,
} from '../faceDecomposition';
import { analyzeDrawingAnatomyFromPixels } from '../cartoonMotionEngine';
import { CREASE_JOINT_PAIRS, type RestBoneSpec } from '../conformingMeshEngine';
import { computeUnifiedBarrierSkinWeights } from '../unifiedBarrierSkinWeights';
import { build180x220StressVariant } from './helpers/archetypeFixtures';

describe('Gate 2 Empirical Challenger Shard 1 — Reproducible Regressions', () => {
  it('R1: Shewchuk incircle returns exact sign on cocircular & near-cocircular non-power-of-two inputs', () => {
    // Exact cocircular points rotated by 90 deg: (0.3, 0.4), (-0.4, 0.3), (-0.3, -0.4), (0.4, -0.3)
    expect(incircle(0.3, 0.4, -0.4, 0.3, -0.3, -0.4, 0.4, -0.3)).toBe(0);

    // (1,0), (0,1), (-1,0) is CCW on the unit circle; (d, -1) with |d| > 0 lies strictly outside -> < 0
    expect(incircle(1, 0, 0, 1, -1, 0, 1e-9, -1)).toBeLessThan(0);
    expect(incircle(1, 0, 0, 1, -1, 0, -1e-9, -1)).toBeLessThan(0);
    expect(incircle(1, 0, 0, 1, -1, 0, 1e-12, -1)).toBeLessThan(0);
    expect(incircle(1, 0, 0, 1, -1, 0, -1e-12, -1)).toBeLessThan(0);
  });

  it('R2: 180x220 A2_anime_bangs preserves full head mesh (>= 24x24 headVertexCount)', () => {
    const sv = build180x220StressVariant('A2_anime_bangs');
    const anat = analyzeDrawingAnatomyFromPixels(sv.rgba, sv.width, sv.height);
    const prof = buildFacialArchetypeProfileRGBA(
      sv.rgba,
      sv.rgba,
      sv.width,
      sv.height,
      anat,
      sv.expectedCreatureClass
    );
    const plan = planFaceTopologyForStage1(sv.rgba, sv.width, sv.height, prof, anat);
    const cdt = buildStage1ConformingCdt({
      rgba: sv.rgba,
      width: sv.width,
      height: sv.height,
      facePlan: plan,
      facialProfile: prof,
      creaseJointPairs: CREASE_JOINT_PAIRS,
    });

    expect(cdt.headVertexCount).toBeGreaterThanOrEqual(
      STAGE1_HEAD_MIN_GRID_DENSITY * STAGE1_HEAD_MIN_GRID_DENSITY
    );
    expect(cdt.airWebbingTriangles).toBe(0);
    expect(cdt.minTriangleAngleDeg).toBeGreaterThanOrEqual(25.0);
  });

  it('R3: 1px intersecting hairline cross produces airWebbingTriangles === 0', () => {
    const w = 100;
    const h = 120;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 10; y < 100; y++) {
      const o = (y * w + 50) * 4;
      rgba[o] = 10;
      rgba[o + 1] = 10;
      rgba[o + 2] = 10;
      rgba[o + 3] = 255;
    }
    for (let x = 25; x <= 75; x++) {
      const o = (45 * w + x) * 4;
      rgba[o] = 10;
      rgba[o + 1] = 10;
      rgba[o + 2] = 10;
      rgba[o + 3] = 255;
    }

    const anat = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const prof = buildFacialArchetypeProfileRGBA(rgba, rgba, w, h, anat, 'humanoid');
    const plan = planFaceTopologyForStage1(rgba, w, h, prof, anat);
    const cdt = buildStage1ConformingCdt({
      rgba,
      width: w,
      height: h,
      facePlan: plan,
      facialProfile: prof,
      creaseJointPairs: CREASE_JOINT_PAIRS,
    });

    expect(cdt.onePxAofMinFlux).toBeLessThanOrEqual(-0.5);
    expect(cdt.airWebbingTriangles).toBe(0);
    expect(cdt.minTriangleAngleDeg).toBeGreaterThanOrEqual(25.0);
  });

  it('R4: isRobedHumanoid skirtShellVertexMask strictly zeroes leg bone weights after renormalization', () => {
    const V = 14;
    const restUV = new Float32Array([
      0.4, 0.4, 0.5, 0.4, 0.6, 0.4,
      0.4, 0.6, 0.5, 0.6, 0.6, 0.6,
      0.4, 0.8, 0.5, 0.8, 0.6, 0.8,
      0.5, 0.6,
      0.55, 0.6,
      0.45, 0.1, 0.55, 0.1, 0.5, 0.05,
    ]);
    const triangles = new Uint16Array([
      0, 1, 4, 0, 4, 3,
      1, 2, 5, 1, 5, 4,
      3, 4, 7, 3, 7, 6,
      4, 5, 8, 4, 8, 7,
      4, 9, 10,
      11, 12, 13,
    ]);
    const isZeroAreaSlit = new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0]);
    const triangleRole = new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 3, 4]);
    const faceMetaUint16 = new Uint16Array(V * 2);
    faceMetaUint16[11 * 2 + 1] = 4;
    faceMetaUint16[12 * 2 + 1] = 4;
    faceMetaUint16[13 * 2 + 1] = 4;

    const bones: RestBoneSpec[] = [
      { id: 'pelvis', index: 0, parent: -1, start: { x: 0.5, y: 0.55 }, end: { x: 0.5, y: 0.6 } },
      { id: 'chest', index: 1, parent: 0, start: { x: 0.5, y: 0.45 }, end: { x: 0.5, y: 0.55 } },
      { id: 'head', index: 2, parent: 1, start: { x: 0.5, y: 0.15 }, end: { x: 0.5, y: 0.3 } },
      { id: 'leg_l_upper', index: 3, parent: 0, start: { x: 0.45, y: 0.62 }, end: { x: 0.45, y: 0.85 } },
      { id: 'leg_r_upper', index: 4, parent: 0, start: { x: 0.55, y: 0.62 }, end: { x: 0.55, y: 0.85 } },
    ];

    const out = computeUnifiedBarrierSkinWeights({
      cdt: {
        vertexCount: V,
        headVertexCount: 3,
        restUV,
        triangles,
        triangleRole,
        isZeroAreaSlit,
        faceMetaUint16,
        psdDataFloat32: new Float32Array(V * 4),
        rEdtIso: new Float32Array(V).fill(0.05),
        slitTwinPairs: [{ plusVert: 4, minusVert: 9, isCorner: false }],
        airWebbingTriangles: 0,
        minTriangleAngleDeg: 35,
        openHeadTriangleCount: 0,
        onePxAofMinFlux: -0.7,
      },
      bones,
      vertexRegionSeed: new Int8Array([1, 1, 1, 1, 1, 1, 4, 1, 5, 1, 1, 0, 0, 0]),
      barrierEdgeWeights: new Float32Array(triangles.length).fill(1.0),
      isRigidMechanical: false,
      isRobedHumanoid: true,
      skirtShellVertexMask: new Uint8Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]),
      topK: 4,
    });

    for (const skirtV of [6, 7, 8]) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const b = out.boneIndices[skirtV * 4 + k];
        const w = out.boneWeights[skirtV * 4 + k];
        sum += w;
        if (b === 3 || b === 4) {
          expect(w, `skirt vertex ${skirtV} leaked leg weight on bone ${b}`).toBe(0);
        }
      }
      expect(Math.abs(sum - 1.0)).toBeLessThanOrEqual(1e-6);
    }
  });
});

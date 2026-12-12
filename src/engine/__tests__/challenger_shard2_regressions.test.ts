import { describe, expect, it } from 'vitest';
import { buildArchetypeFixture } from './helpers/archetypeFixtures';
import { analyzeDrawingAnatomyFromPixels } from '../cartoonMotionEngine';
import { buildConformingSkinnedMeshRGBA } from '../conformingMeshEngine';
import { evaluateStage5RigQualityGate } from '../rigQualityGate';
import { buildUniversalCreatureMeshRGBA } from '../universalCreatureRig';

describe('Gate 2 Empirical Challenger Shard 2 — Reproducible Stage 5 & Reheat Regressions', () => {
  it('R1: autoReheat in evaluateStage5RigQualityGate preserves coincident/K23 seam equality (maxSeamGapPx <= 0.5)', () => {
    const a4 = buildArchetypeFixture('A4_bird_beak');
    const a4Anat = analyzeDrawingAnatomyFromPixels(a4.rgba, a4.width, a4.height);
    const a4Mesh = buildUniversalCreatureMeshRGBA(a4.rgba, a4.width, a4.height, a4Anat, 'avian_winged')!;
    expect(a4Mesh).not.toBeNull();

    const report = evaluateStage5RigQualityGate(a4Mesh, {
      width: a4.width,
      height: a4.height,
      autoReheat: true,
    });
    expect(report.maxSeamGapPx).toBeLessThanOrEqual(0.5);
    expect(report.passed).toBe(true);
  });

  it('R2: untangleFoldedCreaseTriangles (autoReheat: false) keeps coincident same-bone vertices welded (maxSeamGapPx <= 0.5)', () => {
    const a5 = buildArchetypeFixture('A5_quadruped_snout');
    const a5Anat = analyzeDrawingAnatomyFromPixels(a5.rgba, a5.width, a5.height);
    const a5Mesh = buildUniversalCreatureMeshRGBA(a5.rgba, a5.width, a5.height, a5Anat, 'quadruped')!;
    expect(a5Mesh).not.toBeNull();

    const report = evaluateStage5RigQualityGate(a5Mesh, {
      width: a5.width,
      height: a5.height,
      autoReheat: false,
    });
    expect(report.maxSeamGapPx).toBeLessThanOrEqual(0.5);
  });

  it('R3: single-call evaluateStage5RigQualityGate(..., { autoReheat: true }) passes on fresh A1_baron_synth & canonical humanoid archetypes (matching rigWorker)', () => {
    const targets = [
      'A1_baron_synth',
      'A1_baron_real',
      'A2_anime_bangs',
      'A3_robot_visor',
      'A7_flowing_dress',
      'A8_open_mouth_kid',
      'A9_glasses_scarf',
    ] as const;

    for (const id of targets) {
      const fx = buildArchetypeFixture(id);
      const anat = analyzeDrawingAnatomyFromPixels(fx.rgba, fx.width, fx.height);
      const mesh = buildConformingSkinnedMeshRGBA(fx.rgba, fx.width, fx.height, anat)!;
      expect(mesh, `${id} mesh`).not.toBeNull();

      const report = evaluateStage5RigQualityGate(mesh, {
        width: fx.width,
        height: fx.height,
        autoReheat: true,
      });
      expect(report.invertedTriangles, `${id} invertedTriangles`).toBe(0);
      expect(report.jMin, `${id} jMin`).toBeGreaterThan(0.25);
      expect(report.kappaMax, `${id} kappaMax`).toBeLessThanOrEqual(4.5);
      expect(report.detJFaceMin, `${id} detJFaceMin`).toBeGreaterThanOrEqual(0.15);
      expect(report.passed, `${id} passed`).toBe(true);
    }
  }, 20_000);
});

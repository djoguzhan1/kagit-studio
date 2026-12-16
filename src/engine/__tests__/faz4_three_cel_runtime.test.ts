/**
 * faz4_three_cel_runtime.test.ts
 *
 * Phase 4 (Client Three.js WebGL2 Runtime — `src/engine/cel3d/`)
 * Comprehensive black-box acceptance & regression test suite.
 *
 * Milestone 2 + Strangler Fig Baseline Guard:
 * - Strangler Fig default `USE_3D_RIG === false` invariant
 * - DQS GLSL `#version 300 es` source & uniform/texture-fallback contracts
 * - DQS antipodal sign protection, 180-deg axial twist volume preservation (< 2% radial loss)
 * - Orthonormal `mat4ToDualQuat` & `> 64`-bone `RGBA32F` palette packing (`~84`-bone hero rigs)
 * - Analytic 3D Two-Bone IK (reachability, pole vector, 98% reach clamp, target == root singularity)
 * - Ground Foot-Locking (`y >= 0.000` & stance XZ anchor lock)
 * - Volume-Preserving Squash & Stretch (`sx * sy * sz === 1.0`)
 * - 120 Hz Verlet Ribbon 3D (segment stability, frame-rate independence, tab-background clamp, floor constraint)
 */

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as THREE from 'three';
import {
  DEFAULT_FEATURE_FLAGS,
  FEATURE_FLAGS,
  is3dRigEnabled,
  resetFeatureFlags,
  setFeatureFlagOverride,
} from '../../config/featureFlags';
import type { ModelMeta3D } from '../../types/rig3d';
import {
  validateDqsDualQuat,
  type Character3DRuntimePort,
} from '../cel3d/rig3dContracts';
import {
  RUNTIME_MAX_DRAW_CALLS,
  RUNTIME_MAX_VRAM_MB,
  ThreeCharacter3DRuntime,
} from '../cel3d/three3dRigRuntime';
import { loadCharacter3DRuntime } from '../studioModuleLoaders';
import {
  CEL_RAMP_LEVELS,
  CEL_RAMP_THRESHOLDS,
  CEL_BODY_FRAGMENT_ES300,
  CEL_BODY_VERTEX_ES300,
  applyCelUniformsPatch,
  createCelBodyMaterial,
  evaluateCelStepRamp,
} from '../cel3d/shaders/CelBodyMaterial';
import {
  INVERTED_HULL_DEFAULTS,
  INVERTED_HULL_FRAGMENT_ES300,
  INVERTED_HULL_VERTEX_ES300,
  applyInvertedHullUniformsPatch,
  createInvertedHullMaterial,
  evaluateInvertedHullStrokePx,
  parseInkHexToRgba,
} from '../cel3d/shaders/InvertedHullMaterial';
import {
  GBUFFER_FRAGMENT_ES300,
  GBUFFER_VERTEX_ES300,
  SOBEL_DEFAULT_MAX_VRAM_BYTES,
  SOBEL_FRAGMENT_ES300,
  SOBEL_GX,
  SOBEL_GY,
  SOBEL_MAX_DPR,
  SOBEL_VERTEX_ES300,
  SobelEdgePassController,
  createSobelCompositeMaterial,
  createSobelGbufferMaterial,
  evaluateSobelEdge3x3Cpu,
} from '../cel3d/shaders/SobelEdgePass';
import {
  MAX_DQS_BONES,
  TWO_BONE_IK_MAX_REACH_RATIO,
  VERLET_FIXED_DT,
  VERLET_FIXED_SUBSTEP_HZ,
  VERLET_MAX_ACCUM_DT,
  VERLET_MAX_SUBSTEPS_PER_CALL,
  DQS_GLSL_ES300_UNIFORMS,
  DQS_GLSL_ES300_TRANSFORM_FN,
  DQS_VERTEX_SHADER_ES300,
  stripGlslVersionHeader,
  mat4ToDualQuat,
  packBoneMatricesToDualQuatArrays,
  createDualQuatPaletteTexture,
  updateDualQuatPaletteTexture,
  blendDualQuatsAntipodal,
  transformPointByDualQuat,
  transformNormalByDualQuat,
  skinVertexDqsCpu,
  solveTwoBoneIk3D,
  applyGroundFootLock,
  computeVolumePreservingSquashScale,
  VerletRibbon3D,
  type DualQuaternionPair,
  type Vec3Tuple,
} from '../cel3d/threeDqsSolver';

function vec3Dist(a: Vec3Tuple, b: Vec3Tuple): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function makeAxisAngleDualQuat(
  axis: Vec3Tuple,
  angleRad: number,
  translation: Vec3Tuple = [0, 0, 0]
): DualQuaternionPair {
  const mat = new THREE.Matrix4().makeRotationAxis(
    new THREE.Vector3(axis[0], axis[1], axis[2]).normalize(),
    angleRad
  );
  mat.setPosition(translation[0], translation[1], translation[2]);
  return mat4ToDualQuat(mat);
}

describe('Faz 4: Three.js WebGL2 Cel Runtime & Kinematics Suite', () => {
  beforeEach(() => {
    resetFeatureFlags();
  });

  afterEach(() => {
    resetFeatureFlags();
  });

  // ==========================================================================
  // 1. STRANGLER FIG BASELINE GUARD
  // ==========================================================================
  describe('1. Phase 6 Default Flag Guard', () => {
    it('should enable USE_3D_RIG === true by default in Phase 6 production', () => {
      expect(DEFAULT_FEATURE_FLAGS.USE_3D_RIG).toBe(true);
      expect(FEATURE_FLAGS.USE_3D_RIG).toBe(true);
      expect(is3dRigEnabled()).toBe(true);
    });
  });

  // ==========================================================================
  // 2. DUAL-QUATERNION SKINNING (M2: threeDqsSolver.ts)
  // ==========================================================================
  describe('2. Dual-Quaternion Skinning (DQS) Contracts & Math', () => {
    describe('GLSL #version 300 es Shader & Uniform Declarations', () => {
      it('should declare ES 3.00 DQS uniforms, >64-bone texture fallback, squash scale, and antipodal flip', () => {
        expect(DQS_VERTEX_SHADER_ES300).toMatch(/^\s*#version\s+300\s+es/);

        expect(DQS_GLSL_ES300_UNIFORMS).toContain('in vec4 skinIndex;');
        expect(DQS_GLSL_ES300_UNIFORMS).not.toContain('uvec4 skinIndex');
        expect(DQS_GLSL_ES300_UNIFORMS).toContain('uniform vec4 u_dualQuatRot[64];');
        expect(DQS_GLSL_ES300_UNIFORMS).toContain('uniform vec4 u_dualQuatTrans[64];');
        expect(DQS_GLSL_ES300_UNIFORMS).toContain('uniform sampler2D uDualQuatTex;');
        expect(DQS_GLSL_ES300_UNIFORMS).toContain('uniform vec3 uSquashScale;');

        expect(DQS_GLSL_ES300_TRANSFORM_FN).toContain('texelFetch(uDualQuatTex');
        expect(DQS_GLSL_ES300_TRANSFORM_FN).toContain('dot(q0r, q_0) < 0.0');
        expect(DQS_GLSL_ES300_TRANSFORM_FN).toContain('dot(q1r, q_0) < 0.0');
        expect(DQS_GLSL_ES300_TRANSFORM_FN).toContain('qd -= q0 * dot(q0, qd);');

        expect(DQS_VERTEX_SHADER_ES300).toContain('#include <morphtarget_pars_vertex>');
        expect(DQS_VERTEX_SHADER_ES300).toContain('#include <morphtarget_vertex>');
      });

      it('should strip leading #version 300 es header cleanly for Three.js ShaderMaterial GLSL3', () => {
        const stripped = stripGlslVersionHeader(DQS_VERTEX_SHADER_ES300);
        expect(stripped).not.toMatch(/^\s*#version\s+300\s+es/);
        expect(stripped).toContain('u_dualQuatRot[64]');
      });
    });

    describe('Antipodal Sign Protection & 180-deg Volume Preservation', () => {
      it('should prevent antipodal cancellation when blending q1 and -q2', () => {
        const q1 = makeAxisAngleDualQuat([0, 1, 0], 0, [0, 0, 0]);
        // Exact same identity rotation & translation, negated into the opposite hemisphere (-q, -qd)
        const q2Negated: DualQuaternionPair = {
          real: [-q1.real[0], -q1.real[1], -q1.real[2], -q1.real[3]],
          dual: [-q1.dual[0], -q1.dual[1], -q1.dual[2], -q1.dual[3]],
        };

        // Without antipodal protection, 0.5 * q1 + 0.5 * (-q1) cancels to 0
        const unsafe = blendDualQuatsAntipodal([q1, q2Negated], [0.5, 0.5], false);
        expect(unsafe.norm).toBeLessThan(1e-6);

        // With antipodal protection, dot(q2Negated, q1) < 0 flips -q2 back to +q1
        const safe = blendDualQuatsAntipodal([q1, q2Negated], [0.5, 0.5], true);
        expect(safe.antipodalFlipped).toBe(true);
        expect(safe.norm).toBeCloseTo(1.0, 5);
        expect(validateDqsDualQuat(safe.blended.real, safe.blended.dual).valid).toBe(true);
      });

      it('should preserve radial cross-section (< 2% deviation) under a 180-deg axial twist', () => {
        const bone0 = makeAxisAngleDualQuat([1, 0, 0], 0);
        const bone1Twisted = makeAxisAngleDualQuat([1, 0, 0], Math.PI);
        // Flip bone1 to opposite hemisphere to stress antipodal protection during twist
        const bone1Antipodal: DualQuaternionPair = {
          real: [
            -bone1Twisted.real[0],
            -bone1Twisted.real[1],
            -bone1Twisted.real[2],
            -bone1Twisted.real[3],
          ],
          dual: [
            -bone1Twisted.dual[0],
            -bone1Twisted.dual[1],
            -bone1Twisted.dual[2],
            -bone1Twisted.dual[3],
          ],
        };

        const r0 = 0.5;
        const testPoints: Vec3Tuple[] = [
          [1.0, r0, 0.0],
          [1.0, 0.0, r0],
          [1.0, -r0, 0.0],
          [1.0, r0 * Math.SQRT1_2, r0 * Math.SQRT1_2],
        ];
        const weightSamples = [0.25, 0.5, 0.75];

        for (const pt of testPoints) {
          for (const w of weightSamples) {
            const skinned = skinVertexDqsCpu(
              pt,
              [0, 1, 0],
              [0, 1, 0, 0],
              [1 - w, w, 0, 0],
              [bone0, bone1Antipodal]
            );
            const r = Math.hypot(skinned.position[1], skinned.position[2]);
            expect(Math.abs(r - r0) / r0).toBeLessThan(0.02);
            expect(skinned.position[0]).toBeCloseTo(pt[0], 5);
          }
        }
      });

      it('should match transformed point and unit normal against rigid rotation + translation', () => {
        const dq = makeAxisAngleDualQuat([0, 0, 1], Math.PI / 2, [2, 3, -1]);
        const pOut = transformPointByDualQuat([1, 0, 0], dq);
        expect(pOut[0]).toBeCloseTo(2, 5);
        expect(pOut[1]).toBeCloseTo(4, 5);
        expect(pOut[2]).toBeCloseTo(-1, 5);

        const nOut = transformNormalByDualQuat([1, 0, 0], dq);
        expect(nOut[0]).toBeCloseTo(0, 5);
        expect(nOut[1]).toBeCloseTo(1, 5);
        expect(nOut[2]).toBeCloseTo(0, 5);
        expect(Math.hypot(nOut[0], nOut[1], nOut[2])).toBeCloseTo(1, 5);
      });
    });

    describe('Orthonormal Matrix Conversion & >64-Bone Hero Rig Packing', () => {
      it('should orthonormalize scaled/sheared matrices so validateDqsDualQuat passes', () => {
        const mat = new THREE.Matrix4().compose(
          new THREE.Vector3(1.25, -2.5, 3.75),
          new THREE.Quaternion().setFromEuler(new THREE.Euler(0.6, -1.1, 0.4)),
          new THREE.Vector3(2.4, 0.5, 3.1)
        );
        // Inject slight shear on X/Y
        mat.elements[4] += 0.35;

        const dq = mat4ToDualQuat(mat);
        const validation = validateDqsDualQuat(dq.real, dq.dual);
        expect(validation.valid).toBe(true);

        // Translation must remain intact despite 3x3 scale/shear stripping
        const originTransformed = transformPointByDualQuat([0, 0, 0], dq);
        expect(originTransformed[0]).toBeCloseTo(1.25, 4);
        expect(originTransformed[1]).toBeCloseTo(-2.5, 4);
        expect(originTransformed[2]).toBeCloseTo(3.75, 4);
      });

      it('should fall back to identity dual quaternion on malformed or non-finite matrices', () => {
        const badShort = mat4ToDualQuat([1, 0, 0]);
        expect(validateDqsDualQuat(badShort.real, badShort.dual).valid).toBe(true);
        expect(badShort.real).toEqual([0, 0, 0, 1]);

        const badNan = new Float32Array(16);
        badNan[0] = Number.NaN;
        const dqNan = mat4ToDualQuat(badNan);
        expect(validateDqsDualQuat(dqNan.real, dqNan.dual).valid).toBe(true);
        expect(dqNan.real).toEqual([0, 0, 0, 1]);
      });

      it('should pack <=64 bones into uniforms without texture fallback, and ~84-bone hero rigs into RGBA32F palette', () => {
        const smallMatrices = Array.from({ length: 32 }, (_, i) =>
          new THREE.Matrix4().makeTranslation(i * 0.1, 0, 0)
        );
        const smallPacked = packBoneMatricesToDualQuatArrays(smallMatrices);
        expect(smallPacked.boneCount).toBe(32);
        expect(smallPacked.useTextureFallback).toBe(false);
        expect(smallPacked.rot.length).toBe(MAX_DQS_BONES * 4);
        expect(smallPacked.trans.length).toBe(MAX_DQS_BONES * 4);

        const heroBoneCount = 84;
        const heroMatrices = Array.from({ length: heroBoneCount }, (_, i) =>
          new THREE.Matrix4()
            .makeRotationY((i / heroBoneCount) * Math.PI)
            .setPosition(i * 0.25, -i * 0.05, 0.5)
        );
        const heroPacked = packBoneMatricesToDualQuatArrays(heroMatrices);
        expect(heroPacked.boneCount).toBe(heroBoneCount);
        expect(heroPacked.useTextureFallback).toBe(true);
        expect(heroPacked.rot.length).toBe(MAX_DQS_BONES * 4);
        expect(heroPacked.trans.length).toBe(MAX_DQS_BONES * 4);
        expect(heroPacked.rgba32fTexels.length).toBe(heroBoneCount * 8);

        // Validate bone 83 in RGBA32F palette is intact and passes DQS invariants
        const b83Off = 83 * 8;
        const b83Real = Array.from(heroPacked.rgba32fTexels.subarray(b83Off, b83Off + 4));
        const b83Dual = Array.from(heroPacked.rgba32fTexels.subarray(b83Off + 4, b83Off + 8));
        expect(validateDqsDualQuat(b83Real, b83Dual).valid).toBe(true);

        const tex = createDualQuatPaletteTexture(heroBoneCount, heroPacked.rgba32fTexels);
        expect(tex.image.width).toBe(2);
        expect(tex.image.height).toBe(heroBoneCount);
        expect(tex.format).toBe(THREE.RGBAFormat);
        expect(tex.type).toBe(THREE.FloatType);
        expect(tex.minFilter).toBe(THREE.NearestFilter);
        expect(tex.magFilter).toBe(THREE.NearestFilter);
        expect(tex.generateMipmaps).toBe(false);

        // Verify in-place texture update and reallocation when bone count grows
        const updatedTexels = new Float32Array(heroBoneCount * 8);
        updatedTexels[3] = 1;
        updateDualQuatPaletteTexture(tex, updatedTexels, heroBoneCount);
        expect((tex.image as unknown as { data: Float32Array }).data[0]).toBe(0);

        const largerTexels = new Float32Array(96 * 8);
        largerTexels[3] = 1;
        updateDualQuatPaletteTexture(tex, largerTexels, 96);
        expect(tex.image.height).toBe(96);
        tex.dispose();
      });
    });
  });

  // ==========================================================================
  // 3. 3D ANALYTIC KINEMATICS & VERLET PHYSICS (M2: threeDqsSolver.ts)
  // ==========================================================================
  describe('3. Analytic 3D Two-Bone IK, Foot-Lock, Squash & Stretch, and 120 Hz Verlet', () => {
    describe('Analytic 3D Two-Bone IK (solveTwoBoneIk3D)', () => {
      it('should reach a reachable target with exact bone segment lengths and pole alignment', () => {
        const rootPos: Vec3Tuple = [0, 1.0, 0];
        const targetPos: Vec3Tuple = [0.6, 0.4, 0.2];
        const polePos: Vec3Tuple = [0, 1.0, 2.0]; // Bend knee/elbow toward +Z
        const L1 = 0.6;
        const L2 = 0.5;

        const res = solveTwoBoneIk3D({
          rootPos,
          targetPos,
          polePos,
          upperLength: L1,
          lowerLength: L2,
        });

        expect(res.clamped).toBe(false);
        expect(vec3Dist(res.endPos, targetPos)).toBeLessThan(1e-5);
        expect(vec3Dist(rootPos, res.midPos)).toBeCloseTo(L1, 5);
        expect(vec3Dist(res.midPos, res.endPos)).toBeCloseTo(L2, 5);
        // Pole vector points toward +Z, so midPos.z should exceed the root-target chord midpoint z
        expect(res.midPos[2]).toBeGreaterThan((rootPos[2] + targetPos[2]) * 0.5);
      });

      it('should clamp over-extended targets to 98% maxReachRatio without NaN', () => {
        const rootPos: Vec3Tuple = [0, 0, 0];
        const L1 = 1.0;
        const L2 = 1.0;
        const res = solveTwoBoneIk3D({
          rootPos,
          targetPos: [10, 0, 0],
          polePos: [0, 1, 0],
          upperLength: L1,
          lowerLength: L2,
        });

        expect(res.clamped).toBe(true);
        expect(res.reachRatio).toBeCloseTo(TWO_BONE_IK_MAX_REACH_RATIO, 5);
        expect(vec3Dist(rootPos, res.endPos)).toBeCloseTo((L1 + L2) * 0.98, 5);
        expect(res.midPos.every(Number.isFinite)).toBe(true);
        expect(res.endPos.every(Number.isFinite)).toBe(true);
        expect(Number.isFinite(res.upperAngleRad)).toBe(true);
        expect(Number.isFinite(res.lowerAngleRad)).toBe(true);
      });

      it('should handle target == root and collinear pole vector singularities cleanly', () => {
        const res = solveTwoBoneIk3D({
          rootPos: [1, 2, 3],
          targetPos: [1, 2, 3],
          polePos: [1, 2, 3],
          upperLength: 0.5,
          lowerLength: 0.5,
        });

        expect(res.clamped).toBe(true);
        expect(res.midPos.every(Number.isFinite)).toBe(true);
        expect(res.endPos.every(Number.isFinite)).toBe(true);
        expect(vec3Dist([1, 2, 3], res.midPos)).toBeCloseTo(0.5, 4);
        expect(vec3Dist(res.midPos, res.endPos)).toBeCloseTo(0.5, 4);
      });
    });

    describe('Ground Foot-Locking (applyGroundFootLock)', () => {
      it('should clamp y >= 0.000 even for negative targets and lock XZ during stance', () => {
        const locked = applyGroundFootLock([1.4, -0.5, -0.8], [1.0, -0.2], 1.0);
        expect(locked[0]).toBeCloseTo(1.0, 6);
        expect(locked[1]).toBe(0.0);
        expect(locked[2]).toBeCloseTo(-0.2, 6);

        const halfStance = applyGroundFootLock([2.0, 0.25, 4.0], [1.0, 2.0], 0.5);
        expect(halfStance[0]).toBeCloseTo(1.5, 6);
        expect(halfStance[1]).toBeCloseTo(0.25, 6);
        expect(halfStance[2]).toBeCloseTo(3.0, 6);

        const swing = applyGroundFootLock([2.0, -0.02, 4.0], [1.0, 2.0], 0.0, 0.05);
        expect(swing[0]).toBeCloseTo(2.0, 6);
        expect(swing[1]).toBeCloseTo(0.05, 6);
        expect(swing[2]).toBeCloseTo(4.0, 6);
      });
    });

    describe('Volume-Preserving Squash & Stretch (computeVolumePreservingSquashScale)', () => {
      it.each([0.6, 0.75, 1.0, 1.25, 1.6])(
        'should satisfy Sx = Sz = 1/sqrt(Sy) and Sx * Sy * Sz === 1.0 for sy=%s',
        (sy) => {
          const [sx, syOut, sz] = computeVolumePreservingSquashScale(sy);
          expect(syOut).toBeCloseTo(sy, 6);
          expect(sx).toBeCloseTo(sz, 6);
          expect(sx).toBeCloseTo(1 / Math.sqrt(syOut), 6);
          expect(sx * syOut * sz).toBeCloseTo(1.0, 6);
        }
      );

      it('should clamp extreme or non-finite sy safely while keeping volume constant', () => {
        const [sxLow, syLow, szLow] = computeVolumePreservingSquashScale(0.05);
        expect(syLow).toBe(0.5);
        expect(sxLow * syLow * szLow).toBeCloseTo(1.0, 6);

        const [sxNan, syNan, szNan] = computeVolumePreservingSquashScale(Number.NaN);
        expect(syNan).toBe(1.0);
        expect(sxNan * syNan * szNan).toBeCloseTo(1.0, 6);
      });
    });

    describe('120 Hz Verlet Ribbon 3D (VerletRibbon3D)', () => {
      it('should maintain segment length stability under gravity and wind', () => {
        const segLen = 0.2;
        const ribbon = new VerletRibbon3D(
          { nodeCount: 6, segmentLength: segLen, stiffness: 1.0, substepsPerStep: 8, floorY: 0 },
          [0, 2.0, 0]
        );

        for (let i = 0; i < 60; i++) {
          ribbon.step(1 / 60, [0, 2.0, 0], [3.5, 0, 1.0]);
        }

        const positions = ribbon.getPositions();
        expect(positions).toHaveLength(6);
        expect(positions[0]).toEqual([0, 2.0, 0]);

        for (let i = 0; i < positions.length - 1; i++) {
          const d = vec3Dist(positions[i], positions[i + 1]);
          expect(d).toBeCloseTo(segLen, 2);
        }
      });

      it('should produce consistent results across 24 Hz, 60 Hz, and 120 Hz step sizes', () => {
        expect(VERLET_FIXED_SUBSTEP_HZ).toBe(120);
        expect(VERLET_FIXED_DT).toBeCloseTo(1 / 120, 8);

        const cfg = { nodeCount: 5, segmentLength: 0.15, floorY: 0, damping: 0.98, stiffness: 0.98 };
        const r24 = new VerletRibbon3D(cfg, [0, 1.5, 0]);
        const r60 = new VerletRibbon3D(cfg, [0, 1.5, 0]);
        const r120 = new VerletRibbon3D(cfg, [0, 1.5, 0]);

        for (let i = 0; i < 12; i++) r24.step(1 / 24, [0, 1.5, 0], [2.0, 0, 0]);
        for (let i = 0; i < 30; i++) r60.step(1 / 60, [0, 1.5, 0], [2.0, 0, 0]);
        for (let i = 0; i < 60; i++) r120.step(1 / 120, [0, 1.5, 0], [2.0, 0, 0]);

        expect(r24.getTotalSubstepsExecuted()).toBe(60);
        expect(r60.getTotalSubstepsExecuted()).toBe(60);
        expect(r120.getTotalSubstepsExecuted()).toBe(60);

        const tip24 = r24.getPositions()[4];
        const tip60 = r60.getPositions()[4];
        const tip120 = r120.getPositions()[4];
        expect(vec3Dist(tip24, tip120)).toBeLessThan(1e-5);
        expect(vec3Dist(tip60, tip120)).toBeLessThan(1e-5);
      });

      it('should clamp large dtSec tab-background spikes and enforce floorY >= 0', () => {
        const ribbon = new VerletRibbon3D(
          { nodeCount: 6, segmentLength: 0.25, floorY: 0.0 },
          [0, 0.3, 0]
        );

        const substeps = ribbon.step(10.0); // Exceeds VERLET_MAX_ACCUM_DT (0.25s -> 30 substeps)
        expect(substeps).toBeLessThanOrEqual(VERLET_MAX_SUBSTEPS_PER_CALL);
        expect(substeps).toBe(Math.floor(VERLET_MAX_ACCUM_DT / VERLET_FIXED_DT));

        for (const pos of ribbon.getPositions()) {
          expect(pos[1]).toBeGreaterThanOrEqual(0.0);
        }
      });
    });
  });

  // ==========================================================================
  // 4. CEL BODY MATERIAL (M3: CelBodyMaterial.ts)
  // ==========================================================================
  describe('4. CelBodyMaterial (1D Quantized Cel Ramp, PBR = 0.0)', () => {
    it('should evaluate exact 0.85 / 0.65 / 0.20 thresholds -> 1.00 / 0.65 / 0.35 / 0.15 and clamp inputs', () => {
      expect(CEL_RAMP_THRESHOLDS).toEqual({
        HIGHLIGHT: 0.85,
        MIDTONE: 0.65,
        CORE_SHADOW: 0.20,
      });
      expect(CEL_RAMP_LEVELS).toEqual({
        HIGHLIGHT: 1.0,
        MIDTONE: 0.65,
        SOFT_SHADOW: 0.35,
        CORE_SHADOW: 0.15,
      });

      expect(evaluateCelStepRamp(1.0)).toEqual({
        clampedNDotL: 1.0,
        band: 'highlight',
        level: 1.0,
      });
      expect(evaluateCelStepRamp(0.85)).toEqual({
        clampedNDotL: 0.85,
        band: 'highlight',
        level: 1.0,
      });
      expect(evaluateCelStepRamp(0.8499)).toEqual({
        clampedNDotL: 0.8499,
        band: 'midtone',
        level: 0.65,
      });
      expect(evaluateCelStepRamp(0.65)).toEqual({
        clampedNDotL: 0.65,
        band: 'midtone',
        level: 0.65,
      });
      expect(evaluateCelStepRamp(0.6499)).toEqual({
        clampedNDotL: 0.6499,
        band: 'soft_shadow',
        level: 0.35,
      });
      expect(evaluateCelStepRamp(0.20)).toEqual({
        clampedNDotL: 0.20,
        band: 'soft_shadow',
        level: 0.35,
      });
      expect(evaluateCelStepRamp(0.1999)).toEqual({
        clampedNDotL: 0.1999,
        band: 'core_shadow',
        level: 0.15,
      });

      // Clamping < 0, > 1, and non-finite inputs
      expect(evaluateCelStepRamp(-0.75)).toEqual({
        clampedNDotL: 0,
        band: 'core_shadow',
        level: 0.15,
      });
      expect(evaluateCelStepRamp(1.75)).toEqual({
        clampedNDotL: 1,
        band: 'highlight',
        level: 1.0,
      });
      expect(evaluateCelStepRamp(Number.NaN)).toEqual({
        clampedNDotL: 0,
        band: 'core_shadow',
        level: 0.15,
      });
    });

    it('should provide GLSL #version 300 es source with uKeyLightDir, uPaletteTex, uCelSteps, and DQS hooks', () => {
      expect(CEL_BODY_VERTEX_ES300).toMatch(/^\s*#version\s+300\s+es/);
      expect(CEL_BODY_FRAGMENT_ES300).toMatch(/^\s*#version\s+300\s+es/);

      expect(CEL_BODY_VERTEX_ES300).toContain('#include <morphtarget_pars_vertex>');
      expect(CEL_BODY_VERTEX_ES300).toContain('#include <morphtarget_vertex>');
      expect(CEL_BODY_VERTEX_ES300).toContain('u_dualQuatRot[64]');
      expect(CEL_BODY_VERTEX_ES300).toContain('uDualQuatTex');

      expect(CEL_BODY_FRAGMENT_ES300).toContain('uniform vec3 uKeyLightDir;');
      expect(CEL_BODY_FRAGMENT_ES300).toContain('uniform sampler2D uPaletteTex;');
      expect(CEL_BODY_FRAGMENT_ES300).toContain('uniform float uHasPaletteTex;');
      expect(CEL_BODY_FRAGMENT_ES300).toContain('uniform float uCelSteps;');
      expect(CEL_BODY_FRAGMENT_ES300).toContain('texture(uPaletteTex, vUv)');
      expect(CEL_BODY_FRAGMENT_ES300).toContain('mix(albedo * uShadowColor.rgb, albedo, I_cel)');
    });

    it('should instantiate unlit GLSL3 ShaderMaterial (PBR = 0.0) and patch CelBodyUniforms + uPaletteTex', () => {
      const mat = createCelBodyMaterial();
      expect(mat.glslVersion).toBe(THREE.GLSL3);
      expect(mat.toneMapped).toBe(false);
      expect(mat.lights).toBe(false);
      expect(mat.side).toBe(THREE.FrontSide);
      expect(mat.userData.pbrEnabled).toBe(false);
      expect(mat.userData.pbrWeight).toBe(0.0);
      expect(mat.vertexShader).not.toMatch(/^\s*#version\s+300\s+es/);
      expect(mat.fragmentShader).not.toMatch(/^\s*#version\s+300\s+es/);

      expect(mat.uniforms.uCelSteps.value).toBe(3);
      expect(mat.uniforms.uHasPaletteTex.value).toBe(0.0);
      expect(mat.uniforms.uPaletteTex.value).toBeNull();
      expect(mat.uniforms.uStepHighlight.value).toBe(0.85);
      expect(mat.uniforms.uStepMidtone.value).toBe(0.65);
      expect(mat.uniforms.uStepCoreShadow.value).toBe(0.20);
      expect(mat.uniforms.uLevelHighlight.value).toBe(1.0);
      expect(mat.uniforms.uLevelMidtone.value).toBe(0.65);
      expect(mat.uniforms.uLevelSoftShadow.value).toBe(0.35);
      expect(mat.uniforms.uLevelCoreShadow.value).toBe(0.15);

      const paletteTex = new THREE.DataTexture(
        new Uint8Array([255, 200, 150, 255]),
        1,
        1,
        THREE.RGBAFormat
      );
      applyCelUniformsPatch(mat, {
        uLightDirection: [3, 4, 0],
        uBaseColor: [0.9, 0.8, 0.7, 1.0],
        uShadowColor: [0.2, 0.15, 0.3, 1.0],
        uCelSteps: 4,
        paletteTex,
      });

      expect(mat.uniforms.uKeyLightDir.value.x).toBeCloseTo(0.6, 5);
      expect(mat.uniforms.uKeyLightDir.value.y).toBeCloseTo(0.8, 5);
      expect(mat.uniforms.uKeyLightDir.value.z).toBeCloseTo(0, 5);
      expect(mat.uniforms.uBaseColor.value.toArray()).toEqual([0.9, 0.8, 0.7, 1.0]);
      expect(mat.uniforms.uShadowColor.value.toArray()).toEqual([0.2, 0.15, 0.3, 1.0]);
      expect(mat.uniforms.uCelSteps.value).toBe(4);
      expect(mat.uniforms.uPaletteTex.value).toBe(paletteTex);
      expect(mat.uniforms.uHasPaletteTex.value).toBe(1.0);

      applyCelUniformsPatch(mat, { paletteTex: null });
      expect(mat.uniforms.uPaletteTex.value).toBeNull();
      expect(mat.uniforms.uHasPaletteTex.value).toBe(0.0);

      paletteTex.dispose();
      mat.dispose();
    });
  });

  // ==========================================================================
  // 5. INVERTED HULL MATERIAL (M3: InvertedHullMaterial.ts)
  // ==========================================================================
  describe('5. InvertedHullMaterial (BackSide, Clamp [0.8, 2.4] px, z_eye -> 0 Guard)', () => {
    it('should enforce k_base = 1.8 px, clamp [0.8, 2.4] px, z_eye -> 0 clamp, and z_eye <= 0 clip', () => {
      expect(INVERTED_HULL_DEFAULTS.BASE_STROKE_PX).toBe(1.8);
      expect(INVERTED_HULL_DEFAULTS.MIN_STROKE_PX).toBe(0.8);
      expect(INVERTED_HULL_DEFAULTS.MAX_STROKE_PX).toBe(2.4);
      expect(INVERTED_HULL_DEFAULTS.INK_COLOR_HEX).toBe('#111116');

      // z_eye <= 0 or non-finite -> clipped, strokePx === 0
      expect(evaluateInvertedHullStrokePx(0)).toEqual({
        strokePx: 0,
        clipped: true,
        nearClamped: false,
        worldExtrude: 0,
      });
      expect(evaluateInvertedHullStrokePx(-2.5).strokePx).toBe(0);
      expect(evaluateInvertedHullStrokePx(Number.NaN).clipped).toBe(true);

      // z_eye -> 0 singularity guard (0 < z_eye < zNear = 0.1) -> clamped to MIN_STROKE_PX = 0.8
      const nearSingularity = evaluateInvertedHullStrokePx(0.0001);
      expect(nearSingularity.clipped).toBe(false);
      expect(nearSingularity.nearClamped).toBe(true);
      expect(nearSingularity.strokePx).toBe(0.8);

      // Mid-range depth (focal = 50, vh = 900 -> denom = 45; at zEye = 45 -> raw = 1.8)
      const nominal = evaluateInvertedHullStrokePx(45, 50, 900, 0.1);
      expect(nominal.nearClamped).toBe(false);
      expect(nominal.strokePx).toBeCloseTo(1.8, 5);

      // Close & far clamped to [0.8, 2.4]
      expect(evaluateInvertedHullStrokePx(2, 50, 900, 0.1).strokePx).toBe(0.8);
      expect(evaluateInvertedHullStrokePx(500, 50, 900, 0.1).strokePx).toBe(2.4);

      // cameraDistanceClamped = false allows unclamped growth
      const unclamped = evaluateInvertedHullStrokePx(500, 50, 900, 0.1, 1.8, 0.8, 2.4, false);
      expect(unclamped.strokePx).toBeGreaterThan(2.4);

      // Inverted min/max bounds clamp safely so minPx <= maxPx (safeMin = min(a,b), safeMax = max(safeMin,b))
      const invertedBounds = evaluateInvertedHullStrokePx(45, 50, 900, 0.1, 1.8, 3.0, 1.0, true);
      expect(invertedBounds.strokePx).toBe(1.0);
      const invertedFar = evaluateInvertedHullStrokePx(500, 50, 900, 0.1, 1.8, 3.0, 1.0, true);
      expect(invertedFar.strokePx).toBe(1.0);
    });

    it('should declare ES 3.00 shader with aSmoothNormal, uViewportSize aspect offset, and zero-length NaN guard', () => {
      expect(INVERTED_HULL_VERTEX_ES300).toMatch(/^\s*#version\s+300\s+es/);
      expect(INVERTED_HULL_FRAGMENT_ES300).toMatch(/^\s*#version\s+300\s+es/);

      expect(INVERTED_HULL_VERTEX_ES300).toContain('in vec3 aSmoothNormal;');
      expect(INVERTED_HULL_VERTEX_ES300).toContain('applyDqsSquashAndSkinWithSmoothNormal');
      expect(INVERTED_HULL_VERTEX_ES300).toContain('uniform vec2 uViewportSize;');
      expect(INVERTED_HULL_VERTEX_ES300).toContain('float nLen = length(clipNormalXY);');
      expect(INVERTED_HULL_VERTEX_ES300).toContain(
        'vec2 dir = nLen > 1e-5 ? clipNormalXY / nLen : vec2(0.0);'
      );
      expect(INVERTED_HULL_VERTEX_ES300).toContain('2.0 * extrudePx / vw');
      expect(INVERTED_HULL_VERTEX_ES300).toContain('2.0 * extrudePx / vh');
    });

    it('should create THREE.BackSide material with #111116 ink color and patch uniforms cleanly', () => {
      const expectedInk = parseInkHexToRgba('#111116');
      expect(expectedInk[0]).toBeCloseTo(17 / 255, 6);
      expect(expectedInk[1]).toBeCloseTo(17 / 255, 6);
      expect(expectedInk[2]).toBeCloseTo(22 / 255, 6);
      expect(expectedInk[3]).toBe(1);

      const mat = createInvertedHullMaterial();
      expect(mat.side).toBe(THREE.BackSide);
      expect(mat.glslVersion).toBe(THREE.GLSL3);
      expect(mat.toneMapped).toBe(false);
      expect(mat.lights).toBe(false);
      expect(mat.vertexShader).not.toMatch(/^\s*#version\s+300\s+es/);
      expect(mat.fragmentShader).not.toMatch(/^\s*#version\s+300\s+es/);

      expect(mat.uniforms.uStrokeWidthBasePx.value).toBe(1.8);
      expect(mat.uniforms.uMinStrokePx.value).toBe(0.8);
      expect(mat.uniforms.uMaxStrokePx.value).toBe(2.4);
      expect(mat.uniforms.uCameraDistanceClamped.value).toBe(1.0);
      expect(mat.uniforms.uViewportSize.value.x).toBe(1600);
      expect(mat.uniforms.uViewportSize.value.y).toBe(900);
      expect(mat.uniforms.uInkColor.value.x).toBeCloseTo(17 / 255, 5);
      expect(mat.uniforms.uInkColor.value.y).toBeCloseTo(17 / 255, 5);
      expect(mat.uniforms.uInkColor.value.z).toBeCloseTo(22 / 255, 5);

      // Inverted bounds [3.2, 1.0] must enforce uMinStrokePx <= uMaxStrokePx
      applyInvertedHullUniformsPatch(mat, { uOutlineClampPx: [3.2, 1.0] });
      expect(mat.uniforms.uMinStrokePx.value).toBeLessThanOrEqual(mat.uniforms.uMaxStrokePx.value);
      expect(mat.uniforms.uMinStrokePx.value).toBe(1.0);
      expect(mat.uniforms.uMaxStrokePx.value).toBe(1.0);

      applyInvertedHullUniformsPatch(mat, {
        uOutlineWidthPx: 2.1,
        uOutlineClampPx: [1.0, 3.2],
        outlineColorHex: '#223344',
        cameraDistanceClamped: false,
        viewportWidth: 1920,
        viewportHeight: 1080,
      });

      expect(mat.uniforms.uStrokeWidthBasePx.value).toBe(2.1);
      expect(mat.uniforms.uMinStrokePx.value).toBe(1.0);
      expect(mat.uniforms.uMaxStrokePx.value).toBe(3.2);
      expect(mat.uniforms.uCameraDistanceClamped.value).toBe(0.0);
      expect(mat.uniforms.uViewportSize.value.x).toBe(1920);
      expect(mat.uniforms.uViewportSize.value.y).toBe(1080);
      expect(mat.uniforms.uViewportHeight.value).toBe(1080);
      expect(mat.uniforms.uInkColor.value.x).toBeCloseTo(0x22 / 255, 5);
      expect(mat.uniforms.uInkColor.value.y).toBeCloseTo(0x33 / 255, 5);
      expect(mat.uniforms.uInkColor.value.z).toBeCloseTo(0x44 / 255, 5);

      mat.dispose();
    });
  });

  // ==========================================================================
  // 6. SOBEL G-BUFFER EDGE PASS (M3: SobelEdgePass.ts)
  // ==========================================================================
  describe('6. SobelEdgePass (3x3 Kernel, 24-bit DepthTexture, <= 16 MB G-Buffer)', () => {
    it('should evaluate 3x3 Sobel gradients for flat surface, depth step, and normal crease', () => {
      expect(SOBEL_GX).toEqual([-1, 0, 1, -2, 0, 2, -1, 0, 1]);
      expect(SOBEL_GY).toEqual([-1, -2, -1, 0, 0, 0, 1, 2, 1]);

      // 1) Flat surface: zero depth gradient & zero normal gradient
      const flatDepth = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
      const flatNorms = Array.from({ length: 9 }, () => [0, 0, 1] as Vec3Tuple);
      const flatRes = evaluateSobelEdge3x3Cpu(flatDepth, flatNorms);
      expect(flatRes.gradDepth).toBe(0);
      expect(flatRes.gradNormal).toBe(0);
      expect(flatRes.edgeStrength).toBe(0);
      expect(flatRes.isEdge).toBe(false);

      // 2) Lip closure / depth discontinuity
      const stepDepth = [
        0.2, 0.2, 0.8,
        0.2, 0.2, 0.8,
        0.2, 0.2, 0.8,
      ];
      const depthEdge = evaluateSobelEdge3x3Cpu(stepDepth, flatNorms, 0.04, 0.45);
      expect(depthEdge.gradDepth).toBeCloseTo(2.4, 5); // 4 * (0.8 - 0.2)
      expect(depthEdge.gradNormal).toBe(0);
      expect(depthEdge.edgeStrength).toBe(1);
      expect(depthEdge.isEdge).toBe(true);

      // 3) Palm / ear fold normal crease (flat depth, sharp normal change)
      const creaseNorms: Vec3Tuple[] = [
        [0, 1, 0], [0, 1, 0], [0, 1, 0],
        [0, 1, 0], [0, 1, 0], [0, 1, 0],
        [0, -1, 0], [0, -1, 0], [0, -1, 0],
      ];
      const normalEdge = evaluateSobelEdge3x3Cpu(flatDepth, creaseNorms, 0.04, 0.45);
      expect(normalEdge.gradDepth).toBe(0);
      expect(normalEdge.gradNormal).toBeCloseTo(8.0, 5); // 4 * |(-1) - (+1)|
      expect(normalEdge.edgeStrength).toBe(1);
      expect(normalEdge.isEdge).toBe(true);
    });

    it('should provide ES 3.00 G-Buffer & Sobel shaders and construct GLSL3 materials', () => {
      expect(GBUFFER_VERTEX_ES300).toMatch(/^\s*#version\s+300\s+es/);
      expect(GBUFFER_FRAGMENT_ES300).toMatch(/^\s*#version\s+300\s+es/);
      expect(SOBEL_VERTEX_ES300).toMatch(/^\s*#version\s+300\s+es/);
      expect(SOBEL_FRAGMENT_ES300).toMatch(/^\s*#version\s+300\s+es/);

      expect(SOBEL_FRAGMENT_ES300).toContain('uniform sampler2D uDepthTex;');
      expect(SOBEL_FRAGMENT_ES300).toContain('uniform sampler2D uNormalTex;');
      expect(SOBEL_FRAGMENT_ES300).toContain('uniform sampler2D uColorTex;');
      expect(SOBEL_FRAGMENT_ES300).toContain('linearizeDepth');

      const gbufMat = createSobelGbufferMaterial();
      const compMat = createSobelCompositeMaterial();
      expect(gbufMat.glslVersion).toBe(THREE.GLSL3);
      expect(compMat.glslVersion).toBe(THREE.GLSL3);
      expect(compMat.uniforms.uInkColor.value.x).toBeCloseTo(17 / 255, 5);

      gbufMat.dispose();
      compMat.dispose();
    });

    it('should attach 24-bit DepthTexture, cap DPR <= 2, and enforce <= 16 MB G-Buffer VRAM budget', () => {
      const controller = new SobelEdgePassController({
        width: 1600,
        height: 900,
        dpr: 4, // must clamp to SOBEL_MAX_DPR (2)
      });

      expect(SOBEL_MAX_DPR).toBe(2);
      expect(controller.getEffectiveDpr()).toBe(2);
      expect(controller.getColorTargetDimensions()).toEqual({ width: 3200, height: 1800 });

      const gDims = controller.getGbufferDimensions();
      expect(gDims.width).toBeLessThanOrEqual(1600);
      expect(gDims.height).toBeLessThanOrEqual(900);

      // 24-bit DepthTexture attachment verification
      const depthTex = controller.gbufferTarget.depthTexture;
      expect(depthTex).toBeInstanceOf(THREE.DepthTexture);
      expect(depthTex?.format).toBe(THREE.DepthFormat);
      expect(depthTex?.type).toBe(THREE.UnsignedIntType);

      // VRAM budget checks
      const gbufVram = controller.estimateSobelVramBytes();
      expect(gbufVram).toBeLessThanOrEqual(SOBEL_DEFAULT_MAX_VRAM_BYTES);
      expect(controller.getTotalRenderTargetVramBytes()).toBeGreaterThan(gbufVram);

      // Stress resize (8K viewport with high DPR) must auto-downscale G-Buffer to stay <= 16 MB
      controller.resize(7680, 4320, 3);
      expect(controller.getEffectiveDpr()).toBe(2);
      expect(controller.estimateSobelVramBytes()).toBeLessThanOrEqual(SOBEL_DEFAULT_MAX_VRAM_BYTES);

      controller.dispose();
    });
  });

  // ==========================================================================
  // 7. THREE.JS CHARACTER 3D RUNTIME, GLB HOT-SWAP & STRANGLER SEAM (M4/M5)
  // ==========================================================================
  describe('7. ThreeCharacter3DRuntime, Real GLB Parsing, Hot-Swap & Lazy Seam', () => {
    function createValidMeta(boneCount: number, tier: 'fast_draft' | 'hero_3d'): ModelMeta3D {
      return {
        formatVersion: '1.0.0',
        jobId: `job_${tier}_01`,
        createdAt: '2026-12-13T16:45:00Z',
        qualityTier: tier === 'hero_3d' ? 'hero_90_99' : 'camouflaged_75_85',
        zeroTemplate: true,
        meshStats: {
          totalQuads: tier === 'hero_3d' ? 18000 : 8000,
          totalTris: 0,
          totalVertices: tier === 'hero_3d' ? 18200 : 8100,
          deformZoneQuadPercent: 100.0,
          cleftSeparationMm: 4.0,
          isWatertight: true,
          hasBuccalPocket: true,
        },
        skeleton: {
          boneCount,
          has10Fingers: true,
          fingerBoneCount: 39,
          hasTmjJaw: true,
          rootBoneName: 'bone_0',
          bones: [],
        },
        skinning: {
          method: 'DualQuaternionSkinning',
          maxInfluencesPerVertex: 4,
          weightsNormalized: true,
          hasPsdMorphs: true,
        },
        blendshapes: {
          totalCount: 2,
          names: ['jawOpen', 'smileLeft'],
          hasFacs64: false,
        },
        shaderRequirements: {
          celRampSteps: 3,
          invertedHullWidthPx: 1.8,
          outlineClampPx: [0.8, 2.4],
          outlineColorHex: '#111116',
          requiresSmoothNormalsTexCoord1: true,
        },
      };
    }

    /**
     * Constructs a valid glTF 2.0 binary (.glb) data URL matching `GlbAttributeContract`
     * (`POSITION`, `NORMAL`, `TEXCOORD_0`, optional `TEXCOORD_1` VEC3/VEC2, `JOINTS_0`,
     * `WEIGHTS_0`, morph targets, skeleton, animation clip, and `KHR_materials_unlit`).
     */
    function buildMinimalGlbDataUrl(opts: {
      boneCount?: number;
      texCoord1Type?: 'VEC3' | 'VEC2' | 'NONE';
      includeMorphTargets?: boolean;
      includeAnimation?: boolean;
      embeddedMeta?: ModelMeta3D;
      smoothNormalsOverride?: [number, number, number][];
    } = {}): string {
      const boneCount = opts.boneCount ?? 2;
      const texCoord1Type = opts.texCoord1Type ?? 'VEC3';
      const includeMorphTargets = opts.includeMorphTargets ?? true;
      const includeAnimation = opts.includeAnimation ?? true;

      // Single triangle (3 vertices)
      const positions = new Float32Array([
        0, 0, 0,
        1, 0, 0,
        0, 1, 0,
      ]);
      const normals = new Float32Array([
        0, 0, 1,
        0, 0, 1,
        0, 0, 1,
      ]);
      const uv0 = new Float32Array([
        0, 0,
        1, 0,
        0, 1,
      ]);
      const smoothVecs = opts.smoothNormalsOverride ?? [
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
      ];
      const texCoord1Data =
        texCoord1Type === 'VEC3'
          ? new Float32Array(smoothVecs.flat())
          : texCoord1Type === 'VEC2'
            ? new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
            : null;

      const lastJoint = Math.max(0, boneCount - 1);
      const joints0 = new Uint16Array([
        0, lastJoint, 0, 0,
        0, lastJoint, 0, 0,
        0, lastJoint, 0, 0,
      ]);
      const weights0 = new Float32Array([
        0.5, 0.5, 0, 0,
        0.75, 0.25, 0, 0,
        1.0, 0.0, 0, 0,
      ]);
      const indices = new Uint16Array([0, 1, 2]);

      const morph0 = new Float32Array([
        0, -0.1, 0,
        0, -0.1, 0,
        0, 0.2, 0,
      ]);
      const morph1 = new Float32Array([
        0.05, 0, 0,
        0.05, 0, 0,
        0, 0.05, 0,
      ]);

      // Inverse bind matrices (identity per bone)
      const ibm = new Float32Array(boneCount * 16);
      for (let b = 0; b < boneCount; b++) {
        ibm[b * 16 + 0] = 1;
        ibm[b * 16 + 5] = 1;
        ibm[b * 16 + 10] = 1;
        ibm[b * 16 + 15] = 1;
      }

      // Animation times (2 keyframes) & translations
      const animTimes = new Float32Array([0, 1]);
      const animTrans = new Float32Array([
        0, 0, 0,
        0, 0.25, 0,
      ]);

      const binParts: Uint8Array[] = [];
      const bufferViews: Array<{
        buffer: number;
        byteOffset: number;
        byteLength: number;
        target?: number;
      }> = [];
      const accessors: Array<Record<string, unknown>> = [];
      let byteOffset = 0;

      const pushChunk = (
        arr: ArrayBufferView,
        componentType: number,
        type: string,
        count: number,
        extras?: { min?: number[]; max?: number[]; target?: number }
      ): number => {
        const pad = (4 - (byteOffset % 4)) % 4;
        if (pad > 0) {
          binParts.push(new Uint8Array(pad));
          byteOffset += pad;
        }
        const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
        const bvIdx = bufferViews.length;
        bufferViews.push({
          buffer: 0,
          byteOffset,
          byteLength: bytes.byteLength,
          ...(extras?.target ? { target: extras.target } : {}),
        });
        binParts.push(bytes);
        byteOffset += bytes.byteLength;

        const accIdx = accessors.length;
        accessors.push({
          bufferView: bvIdx,
          componentType,
          count,
          type,
          ...(extras?.min ? { min: extras.min } : {}),
          ...(extras?.max ? { max: extras.max } : {}),
        });
        return accIdx;
      };

      const posAcc = pushChunk(positions, 5126, 'VEC3', 3, {
        min: [0, 0, 0],
        max: [1, 1, 0],
        target: 34962,
      });
      const normAcc = pushChunk(normals, 5126, 'VEC3', 3, { target: 34962 });
      const uv0Acc = pushChunk(uv0, 5126, 'VEC2', 3, { target: 34962 });
      const tc1Acc =
        texCoord1Data !== null
          ? pushChunk(texCoord1Data, 5126, texCoord1Type, 3, { target: 34962 })
          : null;
      const jointsAcc = pushChunk(joints0, 5123, 'VEC4', 3, { target: 34962 });
      const weightsAcc = pushChunk(weights0, 5126, 'VEC4', 3, { target: 34962 });
      const idxAcc = pushChunk(indices, 5123, 'SCALAR', 3, { target: 34963 });

      let morph0Acc: number | null = null;
      let morph1Acc: number | null = null;
      if (includeMorphTargets) {
        morph0Acc = pushChunk(morph0, 5126, 'VEC3', 3, {
          min: [0, -0.1, 0],
          max: [0, 0.2, 0],
        });
        morph1Acc = pushChunk(morph1, 5126, 'VEC3', 3, {
          min: [0, 0, 0],
          max: [0.05, 0.05, 0],
        });
      }

      const ibmAcc = pushChunk(ibm, 5126, 'MAT4', boneCount);
      const animTimeAcc = includeAnimation
        ? pushChunk(animTimes, 5126, 'SCALAR', 2, { min: [0], max: [1] })
        : null;
      const animTransAcc = includeAnimation ? pushChunk(animTrans, 5126, 'VEC3', 2) : null;

      // Pad BIN chunk to 4-byte boundary
      const binPad = (4 - (byteOffset % 4)) % 4;
      if (binPad > 0) {
        binParts.push(new Uint8Array(binPad));
        byteOffset += binPad;
      }

      const binBuffer = new Uint8Array(byteOffset);
      let cursor = 0;
      for (const part of binParts) {
        binBuffer.set(part, cursor);
        cursor += part.byteLength;
      }

      const attributes: Record<string, number> = {
        POSITION: posAcc,
        NORMAL: normAcc,
        TEXCOORD_0: uv0Acc,
        JOINTS_0: jointsAcc,
        WEIGHTS_0: weightsAcc,
      };
      if (tc1Acc !== null) {
        attributes.TEXCOORD_1 = tc1Acc;
      }

      const primitive: Record<string, unknown> = {
        attributes,
        indices: idxAcc,
        material: 0,
      };
      if (includeMorphTargets && morph0Acc !== null && morph1Acc !== null) {
        primitive.targets = [{ POSITION: morph0Acc }, { POSITION: morph1Acc }];
      }

      // Nodes: [0] mesh node with skin, [1..boneCount] bones
      const boneNodeIndices = Array.from({ length: boneCount }, (_, i) => i + 1);
      const nodes: Array<Record<string, unknown>> = [
        {
          name: 'CharacterMesh',
          mesh: 0,
          skin: 0,
        },
        ...boneNodeIndices.map((_nodeIdx, i) => ({
          name: `bone_${i}`,
          ...(i === 0 && boneCount > 1 ? { children: boneNodeIndices.slice(1) } : {}),
        })),
      ];

      const gltfJson: Record<string, unknown> = {
        asset: {
          version: '2.0',
          generator: 'kagit-studio-test-glb',
          ...(opts.embeddedMeta ? { extras: opts.embeddedMeta } : {}),
        },
        extensionsUsed: ['KHR_materials_unlit'],
        scene: 0,
        scenes: [{ nodes: [0, 1] }],
        nodes,
        meshes: [
          {
            name: 'HeroMesh',
            primitives: [primitive],
            ...(includeMorphTargets ? { extras: { targetNames: ['jawOpen', 'smileLeft'] } } : {}),
          },
        ],
        skins: [
          {
            name: 'Armature',
            inverseBindMatrices: ibmAcc,
            joints: boneNodeIndices,
            skeleton: 1,
          },
        ],
        materials: [
          {
            name: 'CelUnlitMat',
            pbrMetallicRoughness: {
              baseColorFactor: [0.95, 0.85, 0.78, 1.0],
              metallicFactor: 0.0,
              roughnessFactor: 1.0,
            },
            extensions: {
              KHR_materials_unlit: {},
            },
          },
        ],
        buffers: [{ byteLength: binBuffer.byteLength }],
        bufferViews,
        accessors,
      };

      if (includeAnimation && animTimeAcc !== null && animTransAcc !== null) {
        gltfJson.animations = [
          {
            name: 'Walk',
            samplers: [{ input: animTimeAcc, output: animTransAcc, interpolation: 'LINEAR' }],
            channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
          },
        ];
      }

      const jsonRaw = new TextEncoder().encode(JSON.stringify(gltfJson));
      const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
      const jsonChunkLen = jsonRaw.byteLength + jsonPad;
      const totalLength = 12 + 8 + jsonChunkLen + 8 + binBuffer.byteLength;

      const glb = new Uint8Array(totalLength);
      const dv = new DataView(glb.buffer);
      // GLB header
      dv.setUint32(0, 0x46546c67, true); // 'glTF'
      dv.setUint32(4, 2, true); // version 2
      dv.setUint32(8, totalLength, true);
      // JSON chunk
      dv.setUint32(12, jsonChunkLen, true);
      dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
      glb.set(jsonRaw, 20);
      for (let i = 0; i < jsonPad; i++) {
        glb[20 + jsonRaw.byteLength + i] = 0x20;
      }
      // BIN chunk
      const binHeaderOff = 20 + jsonChunkLen;
      dv.setUint32(binHeaderOff, binBuffer.byteLength, true);
      dv.setUint32(binHeaderOff + 4, 0x004e4942, true); // 'BIN\0'
      glb.set(binBuffer, binHeaderOff + 8);

      let binStr = '';
      for (let i = 0; i < glb.byteLength; i++) {
        binStr += String.fromCharCode(glb[i]);
      }
      const base64 = btoa(binStr);
      return `data:model/gltf-binary;base64,${base64}`;
    }

    function createMockDomContainer(w = 1280, h = 720): HTMLElement {
      const children: unknown[] = [];
      return {
        clientWidth: w,
        clientHeight: h,
        appendChild(node: unknown) {
          children.push(node);
          return node;
        },
        removeChild(node: unknown) {
          const idx = children.indexOf(node);
          if (idx >= 0) children.splice(idx, 1);
          return node;
        },
      } as unknown as HTMLElement;
    }

    it('should implement full Character3DRuntimePort lifecycle, real GLB parsing, morph sync, and post-dispose no-ops', async () => {
      const runtime: ThreeCharacter3DRuntime = new ThreeCharacter3DRuntime({
        headlessFallback: true,
        viewportWidth: 1280,
        viewportHeight: 720,
      });
      const portCheck: Character3DRuntimePort = runtime;
      expect(portCheck).toBeDefined();

      const c1 = createMockDomContainer(1280, 720);
      const c2 = createMockDomContainer(1920, 1080);

      // Idempotent mount + re-mount + unmount
      await runtime.mount(c1);
      await runtime.mount(c1);
      await runtime.mount(c2);
      runtime.unmount();
      await runtime.mount(c1);

      const glbUrl = buildMinimalGlbDataUrl({
        boneCount: 4,
        texCoord1Type: 'VEC3',
        includeMorphTargets: true,
        includeAnimation: true,
        smoothNormalsOverride: [
          [0, 1, 0],
          [0, 0.6, 0.8],
          [0.6, 0.8, 0],
        ],
      });

      const loadRes = await runtime.loadGlb(glbUrl, createValidMeta(4, 'fast_draft'));
      expect(loadRes).toEqual({ success: true });

      const debug = runtime.getActiveBundleDebugInfo();
      expect(debug.primitiveCount).toBe(1);
      expect(debug.sharedGeometryCount).toBe(1); // Cel + Hull share single BufferGeometry
      expect(debug.activeMeshes).toHaveLength(2);
      expect(debug.gbufferMaterial).not.toBeNull();

      // Verify TEXCOORD_1 (VEC3 N_smooth) bound cleanly into aSmoothNormal
      const sharedGeom = debug.activeMeshes[0].geometry;
      const smoothAttr = sharedGeom.getAttribute('aSmoothNormal');
      expect(smoothAttr).toBeDefined();
      expect(smoothAttr.itemSize).toBe(3);
      expect(smoothAttr.getY(0)).toBeCloseTo(1.0, 4);
      expect(smoothAttr.getZ(1)).toBeCloseTo(0.8, 4);

      // Verify morph targets synced across ALL active pass meshes
      runtime.setMorphTargetWeight('jawOpen', 0.75);
      runtime.setMorphTargetWeight('smileLeft', 1.4); // clamped to 1
      for (const mesh of debug.activeMeshes) {
        const idxJaw = mesh.morphTargetDictionary?.jawOpen ?? -1;
        const idxSmile = mesh.morphTargetDictionary?.smileLeft ?? -1;
        expect(idxJaw).toBeGreaterThanOrEqual(0);
        expect(idxSmile).toBeGreaterThanOrEqual(0);
        expect(mesh.morphTargetInfluences?.[idxJaw]).toBeCloseTo(0.75, 5);
        expect(mesh.morphTargetInfluences?.[idxSmile]).toBe(1.0);
      }

      // Uniforms, animation, orbit, resize, kinematics & renderFrame
      runtime.setCelShadingUniforms({ uCelSteps: 4, uLightDirection: [0, 1, 0] });
      expect(debug.celMaterials[0].uniforms.uCelSteps.value).toBe(4);

      runtime.setInvertedHullUniforms({ uOutlineWidthPx: 2.1, outlineColorHex: '#111116' });
      expect(debug.hullMaterials[0].uniforms.uStrokeWidthBasePx.value).toBe(2.1);

      runtime.setCameraOrbit(30, 15, 3.5);
      runtime.resize(1600, 900);
      expect(debug.hullMaterials[0].uniforms.uViewportSize.value.x).toBe(1600);
      expect(debug.hullMaterials[0].uniforms.uViewportSize.value.y).toBe(900);

      runtime.setAnimation('Walk', true);
      runtime.stepKinematics(1 / 60, {
        squashSy: 1.25,
        footPos: [0.2, -0.3, 0.1],
        lockedAnchorXZ: [0.2, 0.1],
        stanceWeight01: 1.0,
      });
      const kinState = runtime.getLastKinematicState();
      expect(kinState.footLockedPos?.[1]).toBeGreaterThanOrEqual(0.0);
      expect(
        kinState.squashScale[0] * kinState.squashScale[1] * kinState.squashScale[2]
      ).toBeCloseTo(1.0, 5);

      runtime.renderFrame(0.016);

      // Budget assertions
      const telemetry = runtime.getTelemetry();
      expect(telemetry.drawCalls).toBeLessThanOrEqual(RUNTIME_MAX_DRAW_CALLS);
      expect(telemetry.vramMb).toBeLessThanOrEqual(RUNTIME_MAX_VRAM_MB);
      expect(telemetry.withinBudget).toBe(true);
      expect(runtime.getVramEstimateMb()).toBe(telemetry.vramMb);

      // Dispose & post-dispose safety
      runtime.dispose();
      expect(runtime.getVramEstimateMb()).toBe(0);
      runtime.renderFrame(0.016);
      runtime.resize(800, 600);
      runtime.setAnimation('Idle', false);
      runtime.setMorphTargetWeight('jawOpen', 0.1);
      runtime.setCameraOrbit(0, 0, 2);
      runtime.stepKinematics(0.016, { squashSy: 0.8 });

      const postDisposeLoad = await runtime.loadGlb(glbUrl);
      expect(postDisposeLoad).toEqual({ success: false, error: 'Runtime disposed' });

      const postDisposeSwap = await runtime.hotSwapGlb(glbUrl, 'hero_3d');
      expect(postDisposeSwap.success).toBe(false);
      expect(postDisposeSwap.error).toBe('Runtime disposed');
    });

    it('should guard against VEC2 uv1 misinterpretation and compute area-weighted aSmoothNormal fallback', async () => {
      const runtime = new ThreeCharacter3DRuntime({ headlessFallback: true });
      const vec2GlbUrl = buildMinimalGlbDataUrl({
        boneCount: 2,
        texCoord1Type: 'VEC2',
        includeMorphTargets: false,
        includeAnimation: false,
      });

      const res = await runtime.loadGlb(vec2GlbUrl);
      expect(res.success).toBe(true);

      const debug = runtime.getActiveBundleDebugInfo();
      const geom = debug.activeMeshes[0].geometry;
      const uv1 = geom.getAttribute('uv1');
      if (uv1) {
        expect(uv1.itemSize).toBe(2);
      }

      const aSmooth = geom.getAttribute('aSmoothNormal');
      expect(aSmooth).toBeDefined();
      expect(aSmooth.itemSize).toBe(3);
      for (let i = 0; i < aSmooth.count; i++) {
        const len = Math.hypot(aSmooth.getX(i), aSmooth.getY(i), aSmooth.getZ(i));
        expect(len).toBeCloseTo(1.0, 4);
      }

      runtime.dispose();
    });

    it('should activate RGBA32F DataTexture fallback for >64-bone hero rigs and reject invalid ModelMeta3D', async () => {
      const runtime = new ThreeCharacter3DRuntime({ headlessFallback: true });

      const invalidMeta = createValidMeta(84, 'hero_3d');
      invalidMeta.zeroTemplate = false;
      const badGlb = buildMinimalGlbDataUrl({
        boneCount: 84,
        embeddedMeta: invalidMeta,
      });
      const rejected = await runtime.loadGlb(badGlb);
      expect(rejected.success).toBe(false);
      expect(rejected.error).toContain('Zero-template violation');

      const validHeroGlb = buildMinimalGlbDataUrl({
        boneCount: 84,
        embeddedMeta: createValidMeta(84, 'hero_3d'),
      });
      const accepted = await runtime.loadGlb(validHeroGlb);
      expect(accepted.success).toBe(true);

      const debug = runtime.getActiveBundleDebugInfo();
      expect(debug.dualQuatPaletteTex).toBeInstanceOf(THREE.DataTexture);
      expect(debug.dualQuatPaletteTex?.image.height).toBe(84);
      expect(debug.celMaterials[0].uniforms.uUseDqsTex.value).toBe(1.0);
      expect(debug.celMaterials[0].uniforms.uDqsBoneCount.value).toBe(84);
      expect(debug.hullMaterials[0].uniforms.uUseDqsTex.value).toBe(1.0);
      expect(debug.gbufferMaterial?.uniforms.uUseDqsTex.value).toBe(1.0);

      const telemetry = runtime.getTelemetry();
      expect(telemetry.boneCount).toBe(84);
      expect(telemetry.withinBudget).toBe(true);

      runtime.dispose();
    });

    it('should perform atomic fast_draft -> hero_3d hotSwapGlb, preserving state and rolling back cleanly on failure', async () => {
      const runtime = new ThreeCharacter3DRuntime({ headlessFallback: true });

      const draftUrl = buildMinimalGlbDataUrl({
        boneCount: 4,
        embeddedMeta: createValidMeta(4, 'fast_draft'),
      });
      const draftRes = await runtime.hotSwapGlb(draftUrl, 'fast_draft');
      expect(draftRes.success).toBe(true);
      expect(draftRes.activeTier).toBe('fast_draft');
      expect(draftRes.disposedPrevAssets).toBe(false);

      // Apply user runtime state onto fast_draft
      runtime.setCameraOrbit(45, 22, 4.2);
      runtime.setAnimation('Walk', true);
      runtime.setMorphTargetWeight('jawOpen', 0.65);
      runtime.setCelShadingUniforms({ uCelSteps: 4 });
      runtime.setInvertedHullUniforms({ uOutlineWidthPx: 2.25 });

      const draftDebug = runtime.getActiveBundleDebugInfo();
      const draftGeom = draftDebug.activeMeshes[0].geometry;
      const draftCelMat = draftDebug.celMaterials[0];
      const draftGeomDisposeSpy = vi.spyOn(draftGeom, 'dispose');
      const draftMatDisposeSpy = vi.spyOn(draftCelMat, 'dispose');

      // Failed incoming hero_3d swap must preserve fast_draft intact
      const invalidHeroMeta = createValidMeta(84, 'hero_3d');
      invalidHeroMeta.meshStats.isWatertight = false;
      const invalidHeroUrl = buildMinimalGlbDataUrl({
        boneCount: 84,
        embeddedMeta: invalidHeroMeta,
      });
      const failedSwap = await runtime.hotSwapGlb(invalidHeroUrl, 'hero_3d');
      expect(failedSwap.success).toBe(false);
      expect(failedSwap.activeTier).toBe('fast_draft');
      expect(failedSwap.disposedPrevAssets).toBe(false);
      expect(draftGeomDisposeSpy).not.toHaveBeenCalled();
      expect(draftMatDisposeSpy).not.toHaveBeenCalled();
      expect(runtime.getTelemetry().activeTier).toBe('fast_draft');

      // Successful fast_draft -> hero_3d swap must dispose draft assets and preserve state
      const validHeroUrl = buildMinimalGlbDataUrl({
        boneCount: 84,
        embeddedMeta: createValidMeta(84, 'hero_3d'),
      });
      const okSwap = await runtime.hotSwapGlb(validHeroUrl, 'hero_3d');
      expect(okSwap).toEqual({
        success: true,
        activeTier: 'hero_3d',
        disposedPrevAssets: true,
      });
      expect(draftGeomDisposeSpy).toHaveBeenCalledTimes(1);
      expect(draftMatDisposeSpy).toHaveBeenCalledTimes(1);

      const heroDebug = runtime.getActiveBundleDebugInfo();
      expect(heroDebug.celMaterials[0].uniforms.uCelSteps.value).toBe(4);
      expect(heroDebug.hullMaterials[0].uniforms.uStrokeWidthBasePx.value).toBe(2.25);
      for (const mesh of heroDebug.activeMeshes) {
        const idxJaw = mesh.morphTargetDictionary?.jawOpen ?? -1;
        expect(mesh.morphTargetInfluences?.[idxJaw]).toBeCloseTo(0.65, 5);
      }

      const heroTelemetry = runtime.getTelemetry();
      expect(heroTelemetry.activeTier).toBe('hero_3d');
      expect(heroTelemetry.boneCount).toBe(84);
      expect(heroTelemetry.drawCalls).toBeLessThanOrEqual(15);
      expect(heroTelemetry.vramMb).toBeLessThanOrEqual(84);
      expect(heroTelemetry.withinBudget).toBe(true);

      runtime.dispose();
    });

    it('should instantiate loadCharacter3DRuntime() by default in Phase 6 and respect emergency kill-switch', async () => {
      expect(FEATURE_FLAGS.USE_3D_RIG).toBe(true);
      expect(is3dRigEnabled()).toBe(true);

      const enabledRuntime = await loadCharacter3DRuntime({ headlessFallback: true });
      expect(enabledRuntime).toBeInstanceOf(ThreeCharacter3DRuntime);
      enabledRuntime?.dispose();

      setFeatureFlagOverride({ USE_3D_RIG: false });
      const disabledRuntime = await loadCharacter3DRuntime({ headlessFallback: true });
      expect(disabledRuntime).toBeNull();
    });
  });
});

import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  DQS_GLSL_ES300_UNIFORMS,
  VerletRibbon3D,
  applyGroundFootLock,
  createDualQuatPaletteTexture,
  mat4ToDualQuat,
  packBoneMatricesToDualQuatArrays,
  skinVertexDqsCpu,
  solveTwoBoneIk3D,
} from '../cel3d/threeDqsSolver';
import { validateDqsDualQuat } from '../cel3d/rig3dContracts';
import { evaluateInvertedHullStrokePx } from '../cel3d/shaders/InvertedHullMaterial';
import { SobelEdgePassController } from '../cel3d/shaders/SobelEdgePass';
import { ThreeCharacter3DRuntime } from '../cel3d/three3dRigRuntime';

describe('Challenger Phase 4 Empirical Regression & Boundary Suite', () => {
  describe('DQS Edge Cases & >64 Bone RGBA32F Palette', () => {
    it('orthonormalizes negative scale, non-uniform squash, shear, and 180-deg axis rotations to valid DQS pairs', () => {
      const matrices: THREE.Matrix4[] = [
        new THREE.Matrix4().makeScale(-1, 1, 1),
        new THREE.Matrix4().makeScale(1, -1, 1),
        new THREE.Matrix4().makeScale(1, 1, -1),
        new THREE.Matrix4().makeScale(-2, -3, -0.5),
        new THREE.Matrix4().makeScale(0.2, 5.0, 0.3),
        new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(1, 0, 0), Math.PI),
        new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(0, 1, 0), Math.PI),
        new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(0, 0, 1), Math.PI),
        new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(1, 1, 1).normalize(), Math.PI),
        new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(-0.3, 0.7, 0.64).normalize(), Math.PI),
        new THREE.Matrix4().makeScale(0, 1, 1),
      ];

      for (const m of matrices) {
        const dq = mat4ToDualQuat(m);
        const validation = validateDqsDualQuat(dq.real, dq.dual);
        expect(validation.valid).toBe(true);
      }
    });

    it('preserves cylinder radius within 2% under 180-deg twist and packs 128-bone RGBA32F palette', () => {
      const dq0 = mat4ToDualQuat(new THREE.Matrix4().identity());
      const dq1 = mat4ToDualQuat(new THREE.Matrix4().makeRotationY(Math.PI));
      const r0 = 0.5;
      for (let i = 0; i <= 20; i++) {
        const w1 = i / 20;
        const res = skinVertexDqsCpu([r0, 1, 0], [1, 0, 0], [0, 1, 0, 0], [1 - w1, w1, 0, 0], [dq0, dq1]);
        const r = Math.hypot(res.position[0], res.position[2]);
        expect(Math.abs(r - r0) / r0).toBeLessThan(0.02);
      }

      const mats = Array.from({ length: 128 }, (_, i) =>
        new THREE.Matrix4().makeTranslation(i * 0.05, 0, 0).multiply(new THREE.Matrix4().makeRotationZ(i * 0.04))
      );
      const packed = packBoneMatricesToDualQuatArrays(mats);
      expect(packed.useTextureFallback).toBe(true);
      expect(packed.boneCount).toBe(128);

      const tex = createDualQuatPaletteTexture(packed.boneCount, packed.rgba32fTexels);
      expect(tex.image.width).toBe(2);
      expect(tex.image.height).toBe(128);
      const data = tex.image.data as Float32Array;
      const lastReal = [data[127 * 8], data[127 * 8 + 1], data[127 * 8 + 2], data[127 * 8 + 3]];
      const lastDual = [data[127 * 8 + 4], data[127 * 8 + 5], data[127 * 8 + 6], data[127 * 8 + 7]];
      expect(validateDqsDualQuat(lastReal, lastDual).valid).toBe(true);
      tex.dispose();
    });

    it('[BUG REPRO] guards skinIndex/skinWeight with #ifndef USE_SKINNING so Three.js SkinnedMesh shaders do not fail GLSL ES 3.00 redefinition', () => {
      // Three.js WebGLProgram.js injects `attribute vec4 skinIndex; attribute vec4 skinWeight;`
      // (#define attribute in) whenever object.isSkinnedMesh === true (USE_SKINNING).
      // Unconditional `in vec4 skinIndex;` in DQS_GLSL_ES300_UNIFORMS causes WebGL2 compile error:
      // `ERROR: 'skinIndex' : redefinition` / `ERROR: 'skinWeight' : redefinition`.
      expect(DQS_GLSL_ES300_UNIFORMS).toMatch(/#ifndef\s+USE_SKINNING[\s\S]*in\s+vec4\s+skinIndex;[\s\S]*in\s+vec4\s+skinWeight;[\s\S]*#endif/);
    });
  });

  describe('InvertedHull, IK, FootLock, Verlet & Sobel Boundaries', () => {
    it('clamps InvertedHull z_eye -> 0, minPx > maxPx, focalLength <= 0, and viewportHeight <= 0 safely', () => {
      expect(evaluateInvertedHullStrokePx(0)).toMatchObject({ clipped: true, strokePx: 0 });
      expect(evaluateInvertedHullStrokePx(-0.5)).toMatchObject({ clipped: true, strokePx: 0 });
      expect(evaluateInvertedHullStrokePx(1e-9)).toMatchObject({ clipped: false, nearClamped: true, strokePx: 0.8 });
      expect(evaluateInvertedHullStrokePx(5, 50, 900, 0.1, 1.8, 3.0, 1.0, true).strokePx).toBe(1.0);
      expect(Number.isFinite(evaluateInvertedHullStrokePx(5, 0, 0).strokePx)).toBe(true);
    });

    it('handles Two-Bone IK zero lengths, target == root, collinear pole, and 10x over-extension', () => {
      const cases = [
        solveTwoBoneIk3D({ rootPos: [0, 0, 0], targetPos: [0, 1, 0], polePos: [0, 0, 1], upperLength: 0, lowerLength: 1 }),
        solveTwoBoneIk3D({ rootPos: [0, 0, 0], targetPos: [0, 0, 0], polePos: [0, 0, 1], upperLength: 0, lowerLength: 0 }),
        solveTwoBoneIk3D({ rootPos: [1, 2, 3], targetPos: [1, 2, 3], polePos: [1, 2, 4], upperLength: 0.5, lowerLength: 0.5 }),
        solveTwoBoneIk3D({ rootPos: [0, 0, 0], targetPos: [0, 1, 0], polePos: [0, 2, 0], upperLength: 0.8, lowerLength: 0.8 }),
        solveTwoBoneIk3D({ rootPos: [0, 0, 0], targetPos: [0, 20, 0], polePos: [0, 0, 1], upperLength: 1, lowerLength: 1 }),
      ];
      for (const r of cases) {
        expect([...r.midPos, ...r.endPos, r.reachRatio, r.upperAngleRad, r.lowerAngleRad].every(Number.isFinite)).toBe(true);
      }
      expect(cases[4].clamped).toBe(true);
      expect(cases[4].reachRatio).toBeCloseTo(0.98, 6);
    });

    it('[BUG REPRO] guards solveTwoBoneIk3D against NaN targetPos/rootPos inputs', () => {
      const r = solveTwoBoneIk3D({
        rootPos: [0, 0, 0],
        targetPos: [Number.NaN, 1, 0],
        polePos: [0, 0, 1],
        upperLength: 1,
        lowerLength: 1,
      });
      expect([...r.midPos, ...r.endPos, r.reachRatio, r.upperAngleRad, r.lowerAngleRad].every(Number.isFinite)).toBe(true);
    });

    it('[BUG REPRO] guards applyGroundFootLock against NaN footPos/anchor horizontal coordinates', () => {
      const locked = applyGroundFootLock([Number.NaN, -0.5, Number.NaN], [5, 6], 1.0, 0.0);
      expect(locked.every(Number.isFinite)).toBe(true);
      expect(locked).toEqual([5, 0, 6]);

      const badAnchor = applyGroundFootLock([1, 0.5, 2], [Number.NaN, 6], 0.5, 0.0);
      expect(badAnchor.every(Number.isFinite)).toBe(true);
    });

    it('caps VerletRibbon3D substeps on 10s tab backgrounding and enforces floorY', () => {
      const ribbon = new VerletRibbon3D({ nodeCount: 6, segmentLength: 0.2, floorY: 0.5 }, [0, 1.0, 0]);
      const substeps = ribbon.step(10.0);
      expect(substeps).toBeGreaterThan(0);
      expect(substeps).toBeLessThanOrEqual(32);
      expect(ribbon.step(0)).toBe(0);
      expect(ribbon.step(-1)).toBe(0);
      expect(ribbon.step(Number.NaN)).toBe(0);
      for (const p of ribbon.getPositions()) {
        expect(p.every(Number.isFinite)).toBe(true);
        expect(p[1]).toBeGreaterThanOrEqual(0.5);
      }
    });

    it('enforces SobelEdgePass <= 16MB G-Buffer at 8K dpr=3 and ignores post-dispose calls', () => {
      const sobel = new SobelEdgePassController({ width: 7680, height: 4320, dpr: 3 });
      expect(sobel.getEffectiveDpr()).toBe(2);
      expect(sobel.estimateSobelVramBytes()).toBeLessThanOrEqual(16 * 1024 * 1024);
      sobel.dispose();
      expect(() => {
        sobel.resize(1280, 720, 1);
        sobel.render(null as unknown as THREE.WebGLRenderer, null as unknown as THREE.Scene, null as unknown as THREE.Camera);
      }).not.toThrow();
    });
  });

  describe('ThreeCharacter3DRuntime Lifecycle, Concurrency, Transforms & Draw-Call Telemetry', () => {
    it('[BUG REPRO] prevents async loadGlb/hotSwapGlb from resurrecting activeBundle after dispose()', async () => {
      let resolveLoader!: (g: unknown) => void;
      const rt = new ThreeCharacter3DRuntime({
        headlessFallback: true,
        gltfLoaderOverride: {
          loadAsync: () =>
            new Promise((resolve) => {
              resolveLoader = resolve;
            }) as never,
        },
      });

      const pending = rt.loadGlb('blob:pending');
      rt.dispose();

      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial()));
      resolveLoader({ scene, scenes: [scene], animations: [], asset: {} });

      const res = await pending;
      expect(res.success).toBe(false);
      expect(rt.getTelemetry().vertexCount).toBe(0);
    });

    it('[BUG REPRO] reports accurate drawCalls across Cel + Hull + GBuffer + Composite passes (5 primitives exceed 15 budget)', async () => {
      const multiScene = new THREE.Scene();
      for (let i = 0; i < 5; i++) {
        multiScene.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial()));
      }
      const rt = new ThreeCharacter3DRuntime({
        headlessFallback: true,
        gltfLoaderOverride: {
          loadAsync: async () => ({ scene: multiScene, scenes: [multiScene], animations: [], asset: {} }) as never,
        },
      });

      await rt.loadGlb('blob:5prims');
      const tel = rt.getTelemetry();
      // Even when hullMesh is hidden during G-Buffer pass, 5 primitives require:
      // 5 (Cel) + 5 (Hull) + 5 (G-Buffer) + 1 (Sobel composite) = 16 draw calls (> 15 cap).
      expect(tel.drawCalls).toBeGreaterThanOrEqual(16);
      expect(tel.withinBudget).toBe(false);
      rt.dispose();
    });

    it('[BUG REPRO] preserves Armature parent transform on loaded meshes and skeletons', async () => {
      const armScene = new THREE.Scene();
      const armature = new THREE.Group();
      armature.name = 'Armature';
      armature.scale.set(0.01, 0.01, 0.01);
      armature.position.set(10, 20, 30);

      const bone0 = new THREE.Bone();
      armature.add(bone0);

      const geom = new THREE.BoxGeometry(100, 100, 100);
      const vCount = geom.attributes.position.count;
      geom.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(vCount * 4), 4));
      const weights = new Float32Array(vCount * 4);
      for (let i = 0; i < vCount; i++) weights[i * 4] = 1;
      geom.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weights, 4));

      const skMesh = new THREE.SkinnedMesh(geom, new THREE.MeshBasicMaterial());
      armature.add(skMesh);
      armScene.add(armature);
      armScene.updateMatrixWorld(true);
      skMesh.bind(new THREE.Skeleton([bone0]), skMesh.matrixWorld.clone());

      const rt = new ThreeCharacter3DRuntime({
        headlessFallback: true,
        gltfLoaderOverride: {
          loadAsync: async () => ({ scene: armScene, scenes: [armScene], animations: [], asset: {} }) as never,
        },
      });
      await rt.loadGlb('blob:armature');

      const debug = rt.getActiveBundleDebugInfo();
      const meshWorldPos = new THREE.Vector3();
      debug.activeMeshes[0].updateMatrixWorld(true);
      debug.activeMeshes[0].getWorldPosition(meshWorldPos);

      expect(meshWorldPos.x).toBeCloseTo(10, 4);
      expect(meshWorldPos.y).toBeCloseTo(20, 4);
      expect(meshWorldPos.z).toBeCloseTo(30, 4);
      rt.dispose();
    });
  });
});

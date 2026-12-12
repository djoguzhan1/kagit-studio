import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  build180x220StressVariant,
  buildAll10ArchetypeFixtures,
  buildArchetypeFixture,
} from './helpers/archetypeFixtures';
import {
  classifyUnifiedCreatureRGBA,
  refineHumanoidAnatomyWithAutoRig,
} from '../autoRigSetupEngine';
import { analyzeDrawingAnatomyFromPixels, defaultDrawingAnatomy } from '../cartoonMotionEngine';
import {
  CREASE_JOINT_PAIRS,
  buildConformingSkinnedMeshRGBA,
} from '../conformingMeshEngine';
import {
  EYE_INPAINT_SCRATCH_BUDGET_BYTES,
  buildEyeInpaintAndFaceAuxAtlas,
} from '../eyeLayerInpaint';
import {
  buildFacialArchetypeProfileRGBA,
  planFaceTopologyForStage1,
} from '../faceDecomposition';
import {
  INKTROPE_RIG_PACK_WIRE_MAGIC,
  INKTROPE_RIG_PACK_WIRE_VERSION,
  buildRigPackManifestV1,
  evaluateStage5RigQualityGate,
  reheatMeshRegionSPD,
} from '../rigQualityGate';
import { collectMeshTransferables } from '../rigWorker';
import {
  analyzeAutoRigAsync,
  buildCreatureMeshAsync,
  buildFullRigPackInWorkerAsync,
  buildHumanoidMeshAsync,
  buildSilhouetteMeshAsync,
  computeDepthAndNormalAsync,
  terminateRigWorkerNow,
} from '../rigWorkerClient';
import { buildRiggedCharacterPackAsync, prepareRigPackBaseRGBA } from '../skeletonSkinEngine';
import {
  SOCKET_INK_GRAD_L_THRESHOLD,
  SOCKET_INTERIOR_INSET_PX,
  inpaintBehindLimbSocketsRGBA,
} from '../socketInpaint';
import {
  STAGE1_AOF_TAU_FLUX,
  STAGE1_HEAD_MIN_GRID_DENSITY,
  STAGE1_MIN_TRIANGLE_ANGLE_DEG,
  STAGE1_SAT_SCALE,
  buildStage1ConformingCdt,
  type Stage1CdtMeshOutput,
} from '../stage1CdtEngine';
import {
  applyStyleLockFilterRGBA,
  extractViewAnchorsRGBA,
  splitMultiPoseSheetRGBA,
} from '../turnaroundSlicer';
import { computeUnifiedBarrierSkinWeights } from '../unifiedBarrierSkinWeights';
import {
  buildUniversalCreatureMeshRGBA,
  classifyUniversalCreatureRGBA,
  evaluateUniversalCreatureMesh,
} from '../universalCreatureRig';

function buildRectGridCdt(cols: number, rows: number): Stage1CdtMeshOutput {
  const vertexCount = cols * rows;
  const restUV = new Float32Array(vertexCount * 2);
  const faceMetaUint16 = new Uint16Array(vertexCount * 2);
  const psdDataFloat32 = new Float32Array(vertexCount * 4);
  const rEdtIso = new Float32Array(vertexCount);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      restUV[idx * 2] = 0.1 + (c / Math.max(1, cols - 1)) * 0.8;
      restUV[idx * 2 + 1] = 0.1 + (r / Math.max(1, rows - 1)) * 0.8;
      rEdtIso[idx] = 0.04;
      psdDataFloat32[idx * 4] = 0.04;
    }
  }

  const triCount = (cols - 1) * (rows - 1) * 2;
  const triangles = new Uint16Array(triCount * 3);
  const triangleRole = new Uint8Array(triCount);
  const isZeroAreaSlit = new Uint8Array(triCount);
  let t = 0;
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c;
      const b = a + 1;
      const d = a + cols;
      const e = d + 1;
      triangles[t * 3] = a;
      triangles[t * 3 + 1] = b;
      triangles[t * 3 + 2] = e;
      t++;
      triangles[t * 3] = a;
      triangles[t * 3 + 1] = e;
      triangles[t * 3 + 2] = d;
      t++;
    }
  }

  return {
    vertexCount,
    headVertexCount: Math.floor(vertexCount * 0.2),
    restUV,
    triangles,
    triangleRole,
    isZeroAreaSlit,
    faceMetaUint16,
    psdDataFloat32,
    rEdtIso,
    slitTwinPairs: [],
    airWebbingTriangles: 0,
    minTriangleAngleDeg: 45,
    openHeadTriangleCount: 0,
    onePxAofMinFlux: -0.8,
  };
}

function makeStickLimbRgba(w = 120, h = 160): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const set = (x: number, y: number) => {
    const ix = Math.round(x);
    const iy = Math.round(y);
    if (ix < 0 || ix >= w || iy < 0 || iy >= h) return;
    const o = (iy * w + ix) * 4;
    rgba[o] = 20;
    rgba[o + 1] = 20;
    rgba[o + 2] = 24;
    rgba[o + 3] = 255;
  };
  // 1px head circle + 1px torso spine + 1px limbs
  for (let deg = 0; deg < 360; deg += 2) {
    const rad = (deg * Math.PI) / 180;
    set(60 + Math.cos(rad) * 14, 28 + Math.sin(rad) * 14);
  }
  for (let y = 42; y <= 98; y++) set(60, y);
  for (let i = 0; i <= 26; i++) {
    set(60 - i, 52 + Math.round(i * 0.5));
    set(60 + i, 52 + Math.round(i * 0.5));
    set(60 - Math.round(i * 0.45), 98 + i);
    set(60 + Math.round(i * 0.45), 98 + i);
  }
  return rgba;
}

describe('Faz 1 Gate G1 — Stage 1-5 Conforming CDT, Face Decomposition, Eye Inpaint, BBW, Socket, Creatures, Stage 5 P=11 & Worker Guard', () => {
  const origWindow = globalThis.window;
  const origWorker = globalThis.Worker;

  beforeEach(() => {
    terminateRigWorkerNow();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    terminateRigWorkerNow();
    Object.defineProperty(globalThis, 'window', {
      value: origWindow,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'Worker', {
      value: origWorker,
      configurable: true,
      writable: true,
    });
  });

  it('1. Stage 1 CDT across A1–A10: airWebbingTriangles === 0, minTriangleAngleDeg >= 25°, homogeneous triangleRole, 1px AOF <= -0.50, 180x220 head >= 24x24 & openHead > 0', () => {
    expect(STAGE1_AOF_TAU_FLUX).toBe(0.28);
    expect(STAGE1_SAT_SCALE).toBe(1.32);
    expect(STAGE1_MIN_TRIANGLE_ANGLE_DEG).toBe(25.0);
    expect(STAGE1_HEAD_MIN_GRID_DENSITY).toBe(24);

    const fixtures = buildAll10ArchetypeFixtures();
    for (const fx of fixtures) {
      const anatomy = analyzeDrawingAnatomyFromPixels(fx.rgba, fx.width, fx.height);
      const profile = buildFacialArchetypeProfileRGBA(
        fx.rgba,
        fx.rgba,
        fx.width,
        fx.height,
        anatomy,
        fx.expectedCreatureClass,
        { isRobedHumanoid: fx.expectedIsRobedHumanoid }
      );
      const facePlan = planFaceTopologyForStage1(fx.rgba, fx.width, fx.height, profile, anatomy);
      const cdt = buildStage1ConformingCdt({
        rgba: fx.rgba,
        width: fx.width,
        height: fx.height,
        facePlan,
        facialProfile: profile,
        creaseJointPairs: CREASE_JOINT_PAIRS,
      });

      expect(cdt.airWebbingTriangles, `${fx.id} airWebbingTriangles`).toBe(0);
      expect(cdt.minTriangleAngleDeg, `${fx.id} minTriangleAngleDeg`).toBeGreaterThanOrEqual(25.0);

      // Triangle facePartRole homogeneity: every triangle vertices have homogeneous facePartRole
      // or valid non-mixed role assignment matching triangleRole
      const triCount = Math.floor(cdt.triangles.length / 3);
      expect(triCount).toBeGreaterThan(20);
      let mixedRoleTris = 0;
      for (let t = 0; t < triCount; t++) {
        if (cdt.isZeroAreaSlit[t] === 1) continue;
        const a = cdt.triangles[t * 3];
        const b = cdt.triangles[t * 3 + 1];
        const c = cdt.triangles[t * 3 + 2];
        const rA = cdt.faceMetaUint16[a * 2 + 1];
        const rB = cdt.faceMetaUint16[b * 2 + 1];
        const rC = cdt.faceMetaUint16[c * 2 + 1];
        const tRole = cdt.triangleRole[t];
        if (rA !== tRole && rB !== tRole && rC !== tRole) {
          mixedRoleTris++;
        }
      }
      expect(mixedRoleTris, `${fx.id} homogeneous triangleRole`).toBe(0);

      if (fx.archetypeCode === 'A6') {
        expect(profile.isTransparentLineart).toBe(true);
        expect(cdt.openHeadTriangleCount).toBeGreaterThan(0);
        // 0 #FAF3E4 / #FCF6E8 synthetic paper fill inside A6 head
        const base = prepareRigPackBaseRGBA(fx.rgba, fx.width, fx.height, anatomy);
        let creamLeakCount = 0;
        for (let i = 0; i + 3 < base.filledRgba.length; i += 4) {
          if (base.filledRgba[i + 3] > 200) {
            const r = base.filledRgba[i];
            const g = base.filledRgba[i + 1];
            const b = base.filledRgba[i + 2];
            if ((r === 250 && g === 243 && b === 228) || (r === 252 && g === 246 && b === 232)) {
              creamLeakCount++;
            }
          }
        }
        expect(creamLeakCount).toBe(0);
      }
    }

    // 1px stick limb AOF flux <= -0.50
    const stick1px = makeStickLimbRgba(120, 160);
    const stickAnat = analyzeDrawingAnatomyFromPixels(stick1px, 120, 160);
    const stickProf = buildFacialArchetypeProfileRGBA(
      stick1px,
      stick1px,
      120,
      160,
      stickAnat,
      'humanoid'
    );
    const stickPlan = planFaceTopologyForStage1(stick1px, 120, 160, stickProf, stickAnat);
    const stickCdt = buildStage1ConformingCdt({
      rgba: stick1px,
      width: 120,
      height: 160,
      facePlan: stickPlan,
      facialProfile: stickProf,
      creaseJointPairs: CREASE_JOINT_PAIRS,
    });
    expect(stickCdt.onePxAofMinFlux).toBeLessThanOrEqual(-0.5);

    // 180x220 stress head CDT density >= 24x24
    const stressBaron = build180x220StressVariant('A1_baron_synth');
    const sAnat = analyzeDrawingAnatomyFromPixels(stressBaron.rgba, stressBaron.width, stressBaron.height);
    const sProf = buildFacialArchetypeProfileRGBA(
      stressBaron.rgba,
      stressBaron.rgba,
      stressBaron.width,
      stressBaron.height,
      sAnat,
      'humanoid'
    );
    const sPlan = planFaceTopologyForStage1(
      stressBaron.rgba,
      stressBaron.width,
      stressBaron.height,
      sProf,
      sAnat
    );
    const sCdt = buildStage1ConformingCdt({
      rgba: stressBaron.rgba,
      width: stressBaron.width,
      height: stressBaron.height,
      facePlan: sPlan,
      facialProfile: sProf,
      creaseJointPairs: CREASE_JOINT_PAIRS,
    });
    expect(sCdt.headVertexCount).toBeGreaterThanOrEqual(24 * 24);
    expect(sCdt.minTriangleAngleDeg).toBeGreaterThanOrEqual(25.0);
  }, 20_000);

  it('2. Eye Inpaint & Face Aux Atlas: <= 15.0 ms, < 480 KB scratch, 0 B u_tex mutation', () => {
    const fx = buildArchetypeFixture('A2_anime_bangs');
    const srcCopy = new Uint8ClampedArray(fx.rgba);
    const anatomy = analyzeDrawingAnatomyFromPixels(fx.rgba, fx.width, fx.height);
    const profile = buildFacialArchetypeProfileRGBA(
      fx.rgba,
      fx.rgba,
      fx.width,
      fx.height,
      anatomy,
      'humanoid'
    );

    // Warm JIT
    let res = buildEyeInpaintAndFaceAuxAtlas(fx.rgba, fx.rgba, fx.width, fx.height, profile);
    const eyeTimes: number[] = [];
    for (let i = 0; i < 5; i++) {
      res = buildEyeInpaintAndFaceAuxAtlas(fx.rgba, fx.rgba, fx.width, fx.height, profile);
      eyeTimes.push(res.elapsedMs);
    }
    eyeTimes.sort((a, b) => a - b);

    expect(eyeTimes[Math.floor(eyeTimes.length / 2)]).toBeLessThanOrEqual(15.0);
    expect(res.peakScratchBytes).toBeLessThan(EYE_INPAINT_SCRATCH_BUDGET_BYTES);
    expect(res.peakScratchBytes).toBeLessThan(480 * 1024);
    // 0 B u_tex mutation
    expect(fx.rgba).toEqual(srcCopy);
    expect(res.auxAtlas.atlasPremulRgba.length).toBe(res.auxAtlas.atlasW * res.auxAtlas.atlasH * 4);
  });

  it('3. Stage 2 BBW: |sum(w) - 1| <= 1e-6, V=4000 <= 180 ms, K23 slit 0 NaNs & identical twins, A3 rigid w in {0,1} & 0 disconnected islands', () => {
    // Benchmark V = 4000 (50 x 80 grid)
    const cdt4k = buildRectGridCdt(50, 80);
    expect(cdt4k.vertexCount).toBe(4000);
    const baronFx = buildArchetypeFixture('A1_baron_synth');
    const baronAnat = analyzeDrawingAnatomyFromPixels(baronFx.rgba, baronFx.width, baronFx.height);
    const baronMesh = buildConformingSkinnedMeshRGBA(baronFx.rgba, baronFx.width, baronFx.height, baronAnat)!;
    const bones21 = baronMesh.bones;
    const seed4k = new Int8Array(4000).fill(1);
    const barrier4k = new Float32Array(cdt4k.triangles.length).fill(1.0);

    // Warm up
    computeUnifiedBarrierSkinWeights({
      cdt: cdt4k,
      bones: bones21,
      vertexRegionSeed: seed4k,
      barrierEdgeWeights: barrier4k,
      isRigidMechanical: false,
      isRobedHumanoid: false,
    });
    const bbw4k = computeUnifiedBarrierSkinWeights({
      cdt: cdt4k,
      bones: bones21,
      vertexRegionSeed: seed4k,
      barrierEdgeWeights: barrier4k,
      isRigidMechanical: false,
      isRobedHumanoid: false,
    });
    expect(bbw4k.elapsedMs).toBeLessThanOrEqual(180);
    expect(bbw4k.disconnectedUnattachedIslands).toBe(0);

    let maxErr = 0;
    for (let v = 0; v < cdt4k.vertexCount; v++) {
      const o4 = v * 4;
      const sum =
        bbw4k.boneWeights[o4] +
        bbw4k.boneWeights[o4 + 1] +
        bbw4k.boneWeights[o4 + 2] +
        bbw4k.boneWeights[o4 + 3];
      expect(Number.isFinite(sum)).toBe(true);
      const err = Math.abs(sum - 1.0);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThanOrEqual(1e-6);

    // K23 zero-area lip-slit check on A1_baron_synth Stage 1 CDT
    const bProf = buildFacialArchetypeProfileRGBA(
      baronFx.rgba,
      baronFx.rgba,
      baronFx.width,
      baronFx.height,
      baronAnat,
      'humanoid'
    );
    const bPlan = planFaceTopologyForStage1(baronFx.rgba, baronFx.width, baronFx.height, bProf, baronAnat);
    const bCdt = buildStage1ConformingCdt({
      rgba: baronFx.rgba,
      width: baronFx.width,
      height: baronFx.height,
      facePlan: bPlan,
      facialProfile: bProf,
      creaseJointPairs: CREASE_JOINT_PAIRS,
    });
    const bSeed = new Int8Array(bCdt.vertexCount).fill(1);
    const bBar = new Float32Array(bCdt.triangles.length).fill(1.0);
    const k23Out = computeUnifiedBarrierSkinWeights({
      cdt: bCdt,
      bones: bones21,
      vertexRegionSeed: bSeed,
      barrierEdgeWeights: bBar,
      isRigidMechanical: false,
      isRobedHumanoid: false,
    });
    for (let i = 0; i < k23Out.boneWeights.length; i++) {
      expect(Number.isNaN(k23Out.boneWeights[i])).toBe(false);
    }
    expect(bCdt.slitTwinPairs.length).toBeGreaterThan(0);
    for (const pair of bCdt.slitTwinPairs) {
      const p4 = pair.plusVert * 4;
      const m4 = pair.minusVert * 4;
      for (let k = 0; k < 4; k++) {
        expect(k23Out.boneIndices[p4 + k]).toBe(k23Out.boneIndices[m4 + k]);
        expect(k23Out.boneWeights[p4 + k]).toBeCloseTo(k23Out.boneWeights[m4 + k], 5);
      }
    }

    // A3 Robot: isRigidMechanical => w in {0, 1} & disconnectedUnattachedIslands === 0
    const robotFx = buildArchetypeFixture('A3_robot_visor');
    const robotAnat = analyzeDrawingAnatomyFromPixels(robotFx.rgba, robotFx.width, robotFx.height);
    const robotMesh = buildConformingSkinnedMeshRGBA(robotFx.rgba, robotFx.width, robotFx.height, robotAnat)!;
    expect(robotMesh).not.toBeNull();
    expect(robotMesh.isRigidMechanical).toBe(true);
    expect(robotMesh.disconnectedUnattachedIslands).toBe(0);
    for (let v = 0; v < robotMesh.vertexCount; v++) {
      const o4 = v * 4;
      for (let k = 0; k < 4; k++) {
        const w = robotMesh.boneWeights[o4 + k];
        expect(w === 0 || Math.abs(w - 1) <= 1e-6).toBe(true);
      }
    }
  }, 15_000);

  it('4. Socket Inpaint (0 px dark-coat bleed), Baron headEndV & cane bridge === 0, Diagonal Prop 0 chest holes', () => {
    expect(SOCKET_INK_GRAD_L_THRESHOLD).toBe(26);
    expect(SOCKET_INTERIOR_INSET_PX).toBe(2.0);

    // Dark-coat synthetic test: dark coat outline bordering light torso interior
    const w = 120;
    const h = 160;
    const rgba = new Uint8ClampedArray(w * h * 4);
    const topoW = 60;
    const topoH = 80;
    const topoReg = new Int8Array(topoW * topoH).fill(-1);
    const topoOp = new Uint8Array(topoW * topoH);
    for (let y = 30; y < 120; y++) {
      for (let x = 20; x < 100; x++) {
        const isTorso = x >= 38 && x <= 82;
        const isDarkBorder = isTorso && (x < 40 || x > 80 || y < 32 || y > 118);
        const o = (y * w + x) * 4;
        if (isDarkBorder) {
          rgba[o] = 16;
          rgba[o + 1] = 16;
          rgba[o + 2] = 20;
        } else if (isTorso) {
          rgba[o] = 210;
          rgba[o + 1] = 200;
          rgba[o + 2] = 185;
        } else {
          rgba[o] = 120;
          rgba[o + 1] = 150;
          rgba[o + 2] = 190;
        }
        rgba[o + 3] = 255;

        const tx = Math.min(topoW - 1, Math.floor((x * topoW) / w));
        const ty = Math.min(topoH - 1, Math.floor((y * topoH) / h));
        topoOp[ty * topoW + tx] = 1;
        topoReg[ty * topoW + tx] = isTorso ? 1 : x < 38 ? 2 : 3;
      }
    }
    const sockRes = inpaintBehindLimbSocketsRGBA(rgba, w, h, topoReg, topoOp, topoW, topoH, 14);
    let darkBleedPx = 0;
    for (const sp of sockRes.subPatches) {
      for (let i = 0; i + 3 < sp.rgba.length; i += 4) {
        if (sp.rgba[i + 3] > 200) {
          const lum = 0.299 * sp.rgba[i] + 0.587 * sp.rgba[i + 1] + 0.114 * sp.rgba[i + 2];
          if (lum < 45) darkBleedPx++;
        }
      }
    }
    expect(darkBleedPx).toBe(0);

    // Baron A1_baron_real: headEndV in [0.195, 0.245] and arm_r <-> leg_r cane bridge === 0
    const baron = buildArchetypeFixture('A1_baron_real');
    const rawAnat = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
    const refined = refineHumanoidAnatomyWithAutoRig(
      baron.rgba,
      baron.width,
      baron.height,
      rawAnat
    );
    expect(refined.headEndV).toBeGreaterThanOrEqual(0.195);
    expect(refined.headEndV).toBeLessThanOrEqual(0.245);

    const baronMesh = buildConformingSkinnedMeshRGBA(baron.rgba, baron.width, baron.height, refined)!;
    expect(baronMesh).not.toBeNull();
    let armRLegRBridges = 0;
    for (let t = 0; t < baronMesh.triangles.length; t += 3) {
      const regs = [
        baronMesh.vertexRegion[baronMesh.triangles[t]],
        baronMesh.vertexRegion[baronMesh.triangles[t + 1]],
        baronMesh.vertexRegion[baronMesh.triangles[t + 2]],
      ];
      if (regs.includes(3) && regs.includes(5)) {
        armRLegRBridges++;
      }
    }
    expect(armRLegRBridges).toBe(0);

    // Diagonal in-front-of-torso prop: 0 chest holes
    const pw = 200;
    const ph = 260;
    const pRgba = new Uint8ClampedArray(pw * ph * 4);
    const paintDisk = (cx: number, cy: number, rx: number, ry: number, r: number, g: number, b: number) => {
      for (let y = Math.max(0, Math.floor(cy - ry)); y <= Math.min(ph - 1, Math.ceil(cy + ry)); y++) {
        for (let x = Math.max(0, Math.floor(cx - rx)); x <= Math.min(pw - 1, Math.ceil(cx + rx)); x++) {
          const dx = (x - cx) / rx;
          const dy = (y - cy) / ry;
          if (dx * dx + dy * dy <= 1) {
            const o = (y * pw + x) * 4;
            pRgba[o] = r;
            pRgba[o + 1] = g;
            pRgba[o + 2] = b;
            pRgba[o + 3] = 255;
          }
        }
      }
    };
    paintDisk(100, 48, 22, 24, 240, 200, 172); // head
    paintDisk(100, 118, 28, 44, 200, 80, 72); // torso
    paintDisk(58, 118, 12, 34, 200, 80, 72); // arm L
    paintDisk(142, 118, 12, 34, 200, 80, 72); // arm R
    paintDisk(84, 198, 12, 42, 60, 80, 140); // leg L
    paintDisk(116, 198, 12, 42, 60, 80, 140); // leg R
    // Diagonal sword shaft across chest from right hand
    for (let s = 0; s <= 110; s++) {
      const px = 148 - s * 0.72;
      const py = 146 - s * 0.65;
      paintDisk(px, py, 3, 3, 34, 38, 46);
    }
    const propAnat = analyzeDrawingAnatomyFromPixels(pRgba, pw, ph);
    const propMesh = buildConformingSkinnedMeshRGBA(pRgba, pw, ph, propAnat)!;
    expect(propMesh).not.toBeNull();
    expect(propMesh.airWebbingTriangles).toBe(0);
    expect(propMesh.disconnectedLimbIslands).toBe(0);
    expect(propMesh.rightHasRigidProp || propMesh.leftHasRigidProp).toBe(true);
    let torsoLayerCount = 0;
    let propOverlayLayerCount = 0;
    for (let t = 0; t < propMesh.triangleLayer.length; t++) {
      if (propMesh.triangleLayer[t] === 2) torsoLayerCount++;
      else if (propMesh.triangleLayer[t] === 5) propOverlayLayerCount++;
    }
    expect(torsoLayerCount).toBeGreaterThan(20);
    expect(propOverlayLayerCount).toBeGreaterThan(0);
  });

  it('5. Robed Humanoid (A7), Folded-Wing Bird (A4), amorphous_vehicle headBoneIdx === 1 & squashX law', () => {
    // A7 Robed Humanoid -> humanoid (isRobedHumanoid === true)
    const a7 = buildArchetypeFixture('A7_flowing_dress');
    const a7Anat = analyzeDrawingAnatomyFromPixels(a7.rgba, a7.width, a7.height);
    expect(a7Anat.isRobedHumanoid).toBe(true);
    const a7Unified = classifyUnifiedCreatureRGBA(a7.rgba, a7.width, a7.height, a7Anat);
    const a7Class = classifyUniversalCreatureRGBA(a7.rgba, a7.width, a7.height, a7Anat);
    expect(a7Unified.creatureClass).toBe('humanoid');
    expect(a7Class.creatureClass).toBe('humanoid');

    // A4 Bird (wide-wing fixture + compact folded-wing silhouette aspect <= 1.18) -> avian_winged
    const a4 = buildArchetypeFixture('A4_bird_beak');
    const a4Anat = analyzeDrawingAnatomyFromPixels(a4.rgba, a4.width, a4.height);
    const a4Class = classifyUniversalCreatureRGBA(a4.rgba, a4.width, a4.height, a4Anat);
    expect(a4Class.creatureClass).toBe('avian_winged');

    // Compact folded-wing bird (aspect <= 1.18, anterior beak + folded wing + narrow legs)
    const bw = 200;
    const bh = 200;
    const birdRgba = new Uint8ClampedArray(bw * bh * 4);
    const paintBirdDisk = (cx: number, cy: number, rx: number, ry: number, r: number, g: number, b: number) => {
      for (let y = Math.max(0, Math.floor(cy - ry)); y <= Math.min(bh - 1, Math.ceil(cy + ry)); y++) {
        for (let x = Math.max(0, Math.floor(cx - rx)); x <= Math.min(bw - 1, Math.ceil(cx + rx)); x++) {
          const dx = (x - cx) / rx;
          const dy = (y - cy) / ry;
          if (dx * dx + dy * dy <= 1) {
            const o = (y * bw + x) * 4;
            birdRgba[o] = r;
            birdRgba[o + 1] = g;
            birdRgba[o + 2] = b;
            birdRgba[o + 3] = 255;
          }
        }
      }
    };
    // Narrow bird legs (spans < 0.35 of silhouette width)
    paintBirdDisk(84, 152, 4, 24, 235, 132, 32);
    paintBirdDisk(100, 152, 4, 24, 235, 132, 32);
    // Plump oval torso + folded side wings (compact bounding aspect <= 1.18)
    paintBirdDisk(92, 108, 38, 32, 238, 206, 72);
    paintBirdDisk(72, 108, 20, 22, 212, 174, 48); // folded wing tucked against body
    // Head + anterior protruding beak
    paintBirdDisk(108, 66, 22, 22, 238, 206, 72);
    for (let x = 124; x <= 162; x++) {
      const halfH = Math.max(1, 9 * (1 - (x - 124) / 38));
      for (let y = Math.round(68 - halfH); y <= Math.round(68 + halfH); y++) {
        const o = (y * bw + x) * 4;
        birdRgba[o] = 244;
        birdRgba[o + 1] = 128;
        birdRgba[o + 2] = 32;
        birdRgba[o + 3] = 255;
      }
    }
    let minBX = bw, maxBX = 0, minBY = bh, maxBY = 0;
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        if (birdRgba[(y * bw + x) * 4 + 3] > 10) {
          if (x < minBX) minBX = x;
          if (x > maxBX) maxBX = x;
          if (y < minBY) minBY = y;
          if (y > maxBY) maxBY = y;
        }
      }
    }
    const birdAspect = (maxBX - minBX + 1) / Math.max(1, maxBY - minBY + 1);
    expect(birdAspect).toBeLessThanOrEqual(1.18);
    const foldedBirdAnat = analyzeDrawingAnatomyFromPixels(birdRgba, bw, bh);
    const foldedBirdClass = classifyUniversalCreatureRGBA(birdRgba, bw, bh, foldedBirdAnat);
    expect(foldedBirdClass.creatureClass).toBe('avian_winged');

    // A10 amorphous_vehicle: headBoneIdx === 1 and sqX = sqY^-0.75 ([0.65, 1.45])
    const a10 = buildArchetypeFixture('A10_watercolor_faceless');
    const a10Anat = analyzeDrawingAnatomyFromPixels(a10.rgba, a10.width, a10.height);
    const a10Mesh = buildUniversalCreatureMeshRGBA(
      a10.rgba,
      a10.width,
      a10.height,
      a10Anat,
      'amorphous_vehicle'
    )!;
    expect(a10Mesh).not.toBeNull();
    expect(a10Mesh.headBoneIdx).toBe(1);

    const evalRes = evaluateUniversalCreatureMesh(
      a10Mesh,
      { x: 0, y: 0, w: a10.width, h: a10.height },
      { timeSec: 0.25, action: 'walk-natural' }
    );
    const b1 = evalRes.gpuBones[1];
    const sy = b1.sy ?? Math.hypot(b1.m01, b1.m11);
    const sx = b1.sx ?? Math.hypot(b1.m00, b1.m10);
    const clampedY = Math.max(0.65, Math.min(1.45, sy));
    expect(sx).toBeCloseTo(Math.pow(clampedY, -0.75), 2);
  });

  it('6. Turnaround centerU drift <= 0.03, 2x2 grid 0 merges, and 0.0 hash noise in applyStyleLockFilterRGBA', () => {
    const baron = buildArchetypeFixture('A1_baron_synth');
    const anchors = extractViewAnchorsRGBA(baron.rgba, baron.width, baron.height);
    expect(Math.abs(anchors.centerU - 0.5)).toBeLessThanOrEqual(0.03);

    // 2x2 multi-pose sheet with 4 copies of character in clear quadrants -> 0 merges
    const sw = 240;
    const sh = 300;
    const sheetW = sw * 2 + 40;
    const sheetH = sh * 2 + 40;
    const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);
    for (let i = 0; i < sheet.length; i += 4) {
      sheet[i] = 250;
      sheet[i + 1] = 248;
      sheet[i + 2] = 244;
      sheet[i + 3] = 255;
    }
    const offsets: Array<[number, number]> = [
      [10, 10],
      [sw + 30, 10],
      [10, sh + 30],
      [sw + 30, sh + 30],
    ];
    for (const [ox, oy] of offsets) {
      for (let y = 0; y < sh; y++) {
        for (let x = 0; x < sw; x++) {
          const sOff = (y * sw + x) * 4;
          if (baron.rgba[sOff + 3] > 20) {
            const dOff = ((oy + y) * sheetW + (ox + x)) * 4;
            sheet[dOff] = baron.rgba[sOff];
            sheet[dOff + 1] = baron.rgba[sOff + 1];
            sheet[dOff + 2] = baron.rgba[sOff + 2];
            sheet[dOff + 3] = baron.rgba[sOff + 3];
          }
        }
      }
    }
    const split = splitMultiPoseSheetRGBA(sheet, sheetW, sheetH);
    expect(split.layout).toBe('grid2x2');
    expect(split.detectedCount).toBe(4);
    expect(split.poses).toHaveLength(4);

    // 0.0 hash noise in applyStyleLockFilterRGBA: uniform flat input stays spatially uniform (0 variance)
    const flatAi = new Uint8ClampedArray(64 * 64 * 4);
    for (let i = 0; i < flatAi.length; i += 4) {
      flatAi[i] = 140;
      flatAi[i + 1] = 110;
      flatAi[i + 2] = 90;
      flatAi[i + 3] = 255;
    }
    const locked = applyStyleLockFilterRGBA(flatAi, 64, 64, baron.rgba, baron.width, baron.height, 0.8);
    const r0 = locked[0];
    const g0 = locked[1];
    const b0 = locked[2];
    let maxSpatialDiff = 0;
    for (let i = 4; i < locked.length; i += 4) {
      maxSpatialDiff = Math.max(
        maxSpatialDiff,
        Math.abs(locked[i] - r0),
        Math.abs(locked[i + 1] - g0),
        Math.abs(locked[i + 2] - b0)
      );
    }
    expect(maxSpatialDiff).toBe(0);
  });

  it('7. Stage 5 P=11 quality gate & reheatMeshRegionSPD (p95 <= 3.5 ms, corUV recomputed, Stage 5 p95 <= 12.0 ms) + RigPackBinaryManifestV1 wire layout', () => {
    const baron = buildArchetypeFixture('A1_baron_synth');
    const anatomy = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
    const mesh = buildConformingSkinnedMeshRGBA(baron.rgba, baron.width, baron.height, anatomy)!;
    expect(mesh).not.toBeNull();

    // Warm up JIT
    evaluateStage5RigQualityGate(mesh, { width: baron.width, height: baron.height, autoReheat: true });
    evaluateStage5RigQualityGate(mesh, { width: baron.width, height: baron.height, autoReheat: true });

    const gateTimes: number[] = [];
    let report = evaluateStage5RigQualityGate(mesh, {
      width: baron.width,
      height: baron.height,
      autoReheat: true,
    });
    for (let i = 0; i < 20; i++) {
      const t0 = performance.now();
      report = evaluateStage5RigQualityGate(mesh, {
        width: baron.width,
        height: baron.height,
        autoReheat: true,
      });
      gateTimes.push(performance.now() - t0);
    }
    gateTimes.sort((a, b) => a - b);
    expect(report.poseCount).toBe(11);
    expect(report.jMin).toBeGreaterThan(0.25);
    expect(report.kappaMax).toBeLessThanOrEqual(4.5);
    expect(report.detJFaceMin).toBeGreaterThanOrEqual(0.15);
    expect(report.invertedTriangles).toBe(0);
    expect(report.maxSeamGapPx).toBeLessThanOrEqual(0.5);
    expect(report.airWebbingTriangles).toBe(0);
    expect(report.disconnectedUnattachedIslands).toBe(0);
    expect(report.minTriangleAngleDeg).toBeGreaterThanOrEqual(25.0);
    expect(report.maxWeightSumError).toBeLessThanOrEqual(1e-6);
    expect(report.passed).toBe(true);
    const gateP95 = gateTimes[Math.max(0, Math.ceil(gateTimes.length * 0.95) - 1)];
    expect(gateP95).toBeLessThanOrEqual(12.0);

    // reheatMeshRegionSPD updates weights + recomputes corUV in <= 3.5 ms p95
    // Find a joint vertex near hip/shoulder and corrupt its weights slightly so reheat updates it & corUV
    let testVert = 0;
    for (let v = 0; v < mesh.vertexCount; v++) {
      if (mesh.boneWeights[v * 4] < 0.98) {
        testVert = v;
        break;
      }
    }
    if (mesh.corUV) {
      mesh.corUV[testVert * 2] = -1;
      mesh.corUV[testVert * 2 + 1] = -1;
    }
    const reheatTimes: number[] = [];
    let totalUpdated = 0;
    for (let i = 0; i < 20; i++) {
      const r = reheatMeshRegionSPD(mesh, new Uint32Array([testVert]));
      reheatTimes.push(r.elapsedMs);
      totalUpdated += r.updatedCount;
    }
    reheatTimes.sort((a, b) => a - b);
    const reheatP95 = reheatTimes[Math.max(0, Math.ceil(reheatTimes.length * 0.95) - 1)];
    expect(reheatP95).toBeLessThanOrEqual(3.5);
    expect(totalUpdated).toBeGreaterThan(0);
    if (mesh.corUV && mesh.boneWeights[testVert * 4] < 0.998) {
      expect(mesh.corUV[testVert * 2]).toBeGreaterThanOrEqual(0);
      expect(mesh.corUV[testVert * 2 + 1]).toBeGreaterThanOrEqual(0);
    }

    // Wire manifest V1 & transferables check
    const { manifest, binaryPayload } = buildRigPackManifestV1(mesh, {
      sha256Source: 'abc123',
      qualityGate: report,
      includeBinaryPayload: true,
    });
    expect(manifest.magic).toBe(INKTROPE_RIG_PACK_WIRE_MAGIC);
    expect(manifest.version).toBe(INKTROPE_RIG_PACK_WIRE_VERSION);
    expect(manifest.slices.isZeroAreaSlit.byteLength).toBeGreaterThan(0);
    expect(manifest.slices.faceMetaUint16.byteLength).toBe(mesh.vertexCount * 4);
    expect(manifest.slices.psdDataFloat32.byteLength).toBe(mesh.vertexCount * 16);
    expect(binaryPayload).toBeInstanceOf(ArrayBuffer);

    const xfer = new Set<Transferable>();
    collectMeshTransferables(mesh, xfer);
    if (mesh.faceMetaUint16) expect(xfer.has(mesh.faceMetaUint16.buffer)).toBe(true);
    if (mesh.psdDataFloat32) expect(xfer.has(mesh.psdDataFloat32.buffer)).toBe(true);
    if (mesh.faceAuxAtlas?.atlasPremulRgba) {
      expect(xfer.has(mesh.faceAuxAtlas.atlasPremulRgba.buffer)).toBe(true);
    }
    if (mesh.normalMapScratchRgba) {
      expect(xfer.has(mesh.normalMapScratchRgba.buffer)).toBe(true);
    }
  });

  it('8. rigWorkerClient 8192 px / Worker errorCode guard (NEVER main-thread fallback) & buildRiggedCharacterPackAsync throw', async () => {
    const smallRgba = new Uint8ClampedArray(16 * 16 * 4).fill(200);
    const anat = defaultDrawingAnatomy();

    // > 8192 px must immediately return null / empty buffers without spawning or falling back
    await expect(buildFullRigPackInWorkerAsync(smallRgba, 8193, 16, anat)).resolves.toBeNull();
    await expect(buildHumanoidMeshAsync(smallRgba, 8193, 16, anat)).resolves.toBeNull();
    await expect(buildCreatureMeshAsync(smallRgba, 8193, 16, anat, 'quadruped')).resolves.toBeNull();
    await expect(buildSilhouetteMeshAsync(smallRgba, 8193, 16)).resolves.toBeNull();
    await expect(analyzeAutoRigAsync(smallRgba, 8193, 16)).resolves.toBeNull();
    const emptyNormals = await computeDepthAndNormalAsync(smallRgba, 8193, 16);
    expect(emptyNormals.depthRgba.length).toBe(0);
    expect(emptyNormals.normalRgba.length).toBe(0);

    // !worker && > 4096 px must NEVER fall back to main thread
    await expect(buildHumanoidMeshAsync(smallRgba, 4097, 16, anat)).resolves.toBeNull();
    await expect(buildFullRigPackInWorkerAsync(smallRgba, 4097, 16, anat)).resolves.toBeNull();

    // Mock Worker returning { ok: false, errorCode: 'INVALID_DIMENSIONS' } -> NEVER fall back!
    class ErrorWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;
      postMessage(data: { id: number }) {
        queueMicrotask(() => {
          this.onmessage?.({
            data: {
              id: data.id,
              ok: false,
              errorCode: 'INVALID_DIMENSIONS',
              error: 'Rejected by worker',
              elapsedMs: 0.1,
            },
          } as MessageEvent);
        });
      }
      terminate() {}
    }

    Object.defineProperty(globalThis, 'window', {
      value: globalThis,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'Worker', {
      value: ErrorWorkerMock,
      configurable: true,
      writable: true,
    });

    await expect(buildFullRigPackInWorkerAsync(smallRgba, 16, 16, anat)).resolves.toBeNull();
    await expect(buildHumanoidMeshAsync(smallRgba, 16, 16, anat)).resolves.toBeNull();
    await expect(buildCreatureMeshAsync(smallRgba, 16, 16, anat, 'quadruped')).resolves.toBeNull();
    await expect(buildSilhouetteMeshAsync(smallRgba, 16, 16)).resolves.toBeNull();
    await expect(analyzeAutoRigAsync(smallRgba, 16, 16)).resolves.toBeNull();
    const rejectedNormals = await computeDepthAndNormalAsync(smallRgba, 16, 16);
    expect(rejectedNormals.depthRgba.length).toBe(0);
    expect(rejectedNormals.normalRgba.length).toBe(0);

    // buildRiggedCharacterPackAsync throws when > 8192 px OR worker rejects
    const fakeCanvasOversize = {
      width: 8193,
      height: 16,
      getContext: () => ({ getImageData: () => ({ data: smallRgba }) }),
    } as unknown as HTMLCanvasElement;
    await expect(buildRiggedCharacterPackAsync(fakeCanvasOversize, anat)).rejects.toThrow(/exceed/i);

    const fakeCanvasValid = {
      width: 16,
      height: 16,
      getContext: () => ({ getImageData: () => ({ data: smallRgba }) }),
    } as unknown as HTMLCanvasElement;
    await expect(buildRiggedCharacterPackAsync(fakeCanvasValid, anat)).rejects.toThrow(/rejected/i);

    // Bounded _latestChannelReqId eviction: firing > 64 unique channelKeys stays healthy
    terminateRigWorkerNow();
    const channelReqs = Array.from({ length: 76 }, (_, idx) =>
      buildHumanoidMeshAsync(smallRgba, 16, 16, anat, undefined, {
        channelKey: `pruning_channel_${idx}`,
      })
    );
    const channelResults = await Promise.all(channelReqs);
    expect(channelResults).toHaveLength(76);
    expect(channelResults.every((r) => r === null)).toBe(true);
  });
});

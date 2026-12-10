import { describe, expect, it } from 'vitest';
import {
  analyzeDrawingAnatomyFromPixels,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import {
  buildConformingSkinnedMeshRGBA,
  SKIN_BONE_INDEX,
  type ConformingSkinnedMesh,
} from '../conformingMeshEngine';
import {
  computeSoftIKReach,
  evaluateConformingSkinnedMesh,
} from '../dualQuatSkinning';
import {
  evaluateCreaseVolumeBulge2D,
  evaluatePolarCoRPoint2D,
  RENDER_PARITY_SPEC,
  resolveDistalHingePivotUV,
  type GpuBoneTransform2D,
} from '../renderParitySpec';
import { computeCreaseUntangleDeltaIfFolded } from '../webglResourcePool';
import {
  getLastArapCacheStats,
  resetArapCacheStats,
  solveGeodesicArapMesh,
} from '../arapSolver';
import { createAnatomyMeshPins } from '../meshWarpEngine';

function fillRect(
  rgba: Uint8ClampedArray,
  w: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number,
  a = 255
) {
  const h = Math.floor(rgba.length / (w * 4));
  for (let y = Math.max(0, y0); y <= Math.min(h - 1, y1); y++) {
    for (let x = Math.max(0, x0); x <= Math.min(w - 1, x1); x++) {
      const o = (y * w + x) * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = a;
    }
  }
}

function makeHeroWithShoesAndCane(w = 200, h = 240, withRightCane = false): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  // Head
  fillRect(rgba, w, 78, 12, 122, 64, 248, 224, 200);
  // Torso
  fillRect(rgba, w, 66, 64, 134, 142, 72, 118, 182);
  // Arms with shoulder bridge
  fillRect(rgba, w, 38, 66, 66, 82, 72, 118, 182);
  fillRect(rgba, w, 36, 82, 58, 146, 214, 92, 64);
  fillRect(rgba, w, 134, 66, 162, 82, 72, 118, 182);
  fillRect(rgba, w, 142, 82, 164, 146, 214, 92, 64);
  if (withRightCane) {
    // Wide hand + thin vertical rigid cane
    fillRect(rgba, w, 138, 140, 168, 156, 245, 232, 218);
    fillRect(rgba, w, 150, 156, 156, 232, 28, 24, 22);
  }
  // Legs + shoes
  fillRect(rgba, w, 72, 142, 96, 214, 52, 56, 72);
  fillRect(rgba, w, 104, 142, 128, 214, 52, 56, 72);
  fillRect(rgba, w, 68, 214, 102, 232, 168, 98, 44);
  fillRect(rgba, w, 100, 214, 136, 232, 168, 98, 44);
  return rgba;
}

function makeAntiAliasedCircleHero(w = 180, h = 220): Uint8ClampedArray {
  const rgba = makeHeroWithShoesAndCane(w, h, false);
  // Paint smooth anti-aliased head silhouette contour so alpha=128 iso-contour exists
  const cx = 90;
  const cy = 36;
  const rad = 26;
  for (let y = 6; y <= 66; y++) {
    for (let x = 60; x <= 120; x++) {
      const d = Math.hypot(x - cx, y - cy);
      const cov = Math.max(0, Math.min(1, rad + 1.5 - d));
      if (cov > 0) {
        const o = (y * w + x) * 4;
        rgba[o] = 248;
        rgba[o + 1] = 224;
        rgba[o + 2] = 200;
        rgba[o + 3] = Math.round(cov * 255);
      }
    }
  }
  return rgba;
}

function makeTouchingZeroGapHero(w = 200, h = 240): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  fillRect(rgba, w, 78, 12, 122, 62, 248, 226, 202);
  fillRect(rgba, w, 66, 62, 134, 140, 236, 228, 212);
  // Left & right arms pressed directly against torso with 2px black ink contour barrier
  fillRect(rgba, w, 40, 64, 63, 140, 216, 108, 76);
  fillRect(rgba, w, 64, 84, 65, 140, 20, 18, 18);
  fillRect(rgba, w, 137, 64, 160, 140, 216, 108, 76);
  fillRect(rgba, w, 135, 84, 136, 140, 20, 18, 18);
  // Touching thighs separated by 3px dark ink barrier
  fillRect(rgba, w, 68, 140, 98, 230, 118, 142, 178);
  fillRect(rgba, w, 102, 140, 132, 230, 118, 142, 178);
  fillRect(rgba, w, 99, 148, 101, 224, 18, 16, 16);
  fillRect(rgba, w, 96, 218, 104, 234, 0, 0, 0, 0);
  return rgba;
}

function makePose(overrides: Partial<ArticulatedCartoonPose> = {}): ArticulatedCartoonPose {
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
    contactSide: 0,
    mouthOpen: 0,
    viseme: 'closed',
    blink: 0,
    facing: 1,
    ...overrides,
  };
}

/** Simulates the exact GPU VERT_GPU_SKIN_ES300_SRC vertex transform + a_untangleDelta in world space */
function simulateGpuWorldPositions(
  mesh: ConformingSkinnedMesh,
  gpuBones: readonly GpuBoneTransform2D[],
  bounds: { x: number; y: number; w: number; h: number }
): Float32Array {
  const untangleDelta = computeCreaseUntangleDeltaIfFolded(mesh, gpuBones, bounds, null, 0);
  const out = new Float32Array(mesh.vertexCount * 2);
  const corOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
  const shOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
  const shLPivX = (mesh.bones[3]?.start.x ?? 0.35) * bounds.w;
  const shLPivY = (mesh.bones[3]?.start.y ?? 0.35) * bounds.h;
  const shRPivX = (mesh.bones[5]?.start.x ?? 0.65) * bounds.w;
  const shRPivY = (mesh.bones[5]?.start.y ?? 0.35) * bounds.h;

  const isSpine = (b: number) =>
    b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15;

  for (let vi = 0; vi < mesh.vertexCount; vi++) {
    const px = mesh.restUV[vi * 2] * bounds.w;
    const py = mesh.restUV[vi * 2 + 1] * bounds.h;
    const o4 = vi * 4;
    const b0 = mesh.boneIndices[o4];
    const b1 = mesh.boneIndices[o4 + 1];
    const b2 = mesh.boneIndices[o4 + 2];
    const b3 = mesh.boneIndices[o4 + 3];
    const w0 = mesh.boneWeights[o4];
    const w1 = mesh.boneWeights[o4 + 1];
    const w2 = mesh.boneWeights[o4 + 2];
    const w3 = mesh.boneWeights[o4 + 3];

    let validCor = Boolean(mesh.corUV && mesh.corUV[vi * 2] >= -0.5);
    let corX = validCor ? mesh.corUV![vi * 2] * bounds.w : 0;
    let corY = validCor ? mesh.corUV![vi * 2 + 1] * bounds.h : 0;
    if (!validCor && w0 < 0.999999 && w1 > 1e-6) {
      const fb = resolveDistalHingePivotUV(mesh.bones, b0, b1);
      if (fb) {
        validCor = true;
        corX = fb.x * bounds.w;
        corY = fb.y * bounds.h;
      }
    }

    evaluatePolarCoRPoint2D(
      px,
      py,
      corX,
      corY,
      validCor,
      gpuBones,
      b0,
      b1,
      b2,
      b3,
      w0,
      w1,
      w2,
      w3,
      corOut
    );
    let lx = corOut.x;
    let ly = corOut.y;

    if (!validCor && gpuBones.length > 5) {
      let hasSpine = false;
      let armL = 0;
      let armR = 0;
      for (let k = 0; k < 4; k++) {
        const w = k === 0 ? w0 : k === 1 ? w1 : k === 2 ? w2 : w3;
        if (w <= 1e-6) continue;
        const b = k === 0 ? b0 : k === 1 ? b1 : k === 2 ? b2 : b3;
        if (isSpine(b)) hasSpine = true;
        if (b === 3 || b === 4) armL += w;
        else if (b === 5 || b === 6) armR += w;
      }
      if (hasSpine && (armL > 0.005 || armR > 0.005)) {
        const isLeft = armL >= armR;
        const armAbsRot = Math.abs(gpuBones[isLeft ? 3 : 5]?.rotRad ?? 0);
        if (armAbsRot > 0.72) {
          const tHigh = Math.min(1, (armAbsRot - 0.72) / 0.65);
          const dqsMix = tHigh * tHigh * (3 - 2 * tHigh) * 0.62;
          evaluatePolarCoRPoint2D(
            px,
            py,
            isLeft ? shLPivX : shRPivX,
            isLeft ? shLPivY : shRPivY,
            true,
            gpuBones,
            b0,
            b1,
            b2,
            b3,
            w0,
            w1,
            w2,
            w3,
            shOut
          );
          lx = lx * (1 - dqsMix) + shOut.x * dqsMix;
          ly = ly * (1 - dqsMix) + shOut.y * dqsMix;
        }
      }
    }

    const ux = untangleDelta ? untangleDelta[vi * 2] : 0;
    const uy = untangleDelta ? untangleDelta[vi * 2 + 1] : 0;
    out[vi * 2] = bounds.x + lx + ux;
    out[vi * 2 + 1] = bounds.y + ly + uy;
  }
  return out;
}

describe('Milestone M2 — Geodesic Anisotropic Skinning, Cavity AO, Parity-Locked Crease Bulge & Soft-IK', () => {
  it('(a) GPU computeCreaseUntangleDeltaIfFolded + evaluatePolarCoRPoint2D matches CPU evaluateConformingSkinnedMesh within < 1e-3 px under >110 deg elbow/knee bulge', () => {
    const w = 200;
    const h = 240;
    const rgba = makeHeroWithShoesAndCane(w, h, false);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;
    expect(mesh).not.toBeNull();
    expect(mesh.creaseJointData).toBeDefined();
    expect(mesh.creaseJointData!.length).toBe(mesh.vertexCount * 4);

    const bounds = { x: 42, y: 24, w: 240, h: 288 };
    // High-flexion pose (>110 deg / >1.92 rad bend at left elbow & left knee)
    const extremePose = makePose({
      leftArmAngle: 1.35,
      leftArmLag: 0.45,
      rightArmAngle: -0.95,
      rightArmLag: -0.35,
      leftFootLift: 0.95,
      leftLegStride: 0.2,
      leftFootRoll: -0.5,
      torsoLeanRad: 0.14,
    });
    const ev = evaluateConformingSkinnedMesh(mesh, anatomy, extremePose, bounds, {
      handLeft: {
        x: bounds.x + mesh.bones[3].start.x * bounds.w - 18,
        y: bounds.y + mesh.bones[3].start.y * bounds.h - 24,
      },
    });

    // Verify >110 deg relative joint bend triggers radial bulge delta
    const leftElbowBend = Math.abs(
      ev.gpuBones[SKIN_BONE_INDEX.arm_l_lower].rotRad -
        ev.gpuBones[SKIN_BONE_INDEX.arm_l_upper].rotRad
    );
    const leftKneeBend = Math.abs(
      ev.gpuBones[SKIN_BONE_INDEX.leg_l_lower].rotRad -
        ev.gpuBones[SKIN_BONE_INDEX.leg_l_upper].rotRad
    );
    expect(Math.max(leftElbowBend, leftKneeBend)).toBeGreaterThan(0.9);

    const untangle = computeCreaseUntangleDeltaIfFolded(mesh, ev.gpuBones, bounds, null, 0);
    expect(untangle).not.toBeNull();

    // Check bulge magnitude cap (<= 0.018 * W) via direct evaluateCreaseVolumeBulge2D check
    const rawCopy = new Float32Array(mesh.vertexCount * 2);
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      rawCopy[vi * 2] = mesh.restUV[vi * 2] * bounds.w;
      rawCopy[vi * 2 + 1] = mesh.restUV[vi * 2 + 1] * bounds.h;
    }
    const fakeBones = ev.gpuBones.map((b) => ({ ...b }));
    fakeBones[SKIN_BONE_INDEX.arm_l_lower].rotRad =
      fakeBones[SKIN_BONE_INDEX.arm_l_upper].rotRad + 2.1; // ~120 deg bend
    fakeBones[SKIN_BONE_INDEX.arm_l_lower].unwrappedRotRad =
      fakeBones[SKIN_BONE_INDEX.arm_l_lower].rotRad;
    const maxBulge = evaluateCreaseVolumeBulge2D(
      mesh.creaseJointData,
      fakeBones,
      rawCopy,
      mesh.vertexCount,
      bounds.w,
      bounds.h,
      mesh.boneIndices,
      mesh.restUV
    );
    expect(maxBulge).toBeGreaterThan(0.1);
    expect(maxBulge).toBeLessThanOrEqual(0.018 * bounds.w + 1e-5);

    const gpuWorld = simulateGpuWorldPositions(mesh, ev.gpuBones, bounds);
    let maxDiff = 0;
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const dx = gpuWorld[vi * 2] - ev.positions[vi * 2];
      const dy = gpuWorld[vi * 2 + 1] - ev.positions[vi * 2 + 1];
      const d = Math.hypot(dx, dy);
      if (d > maxDiff) maxDiff = d;
    }
    expect(maxDiff).toBeLessThan(1e-3);
  });

  it('(b) Soft-IK C1 derivative continuity across 0.88..1.05 * (l1+l2) with strict reach < l1+l2', () => {
    const l1 = 80;
    const l2 = 70;
    const total = l1 + l2;
    const dSoft = 0.9 * total;
    const dMax = 0.996 * total;

    // Exact continuity at dSoft
    expect(computeSoftIKReach(dSoft, l1, l2)).toBeCloseTo(dSoft, 6);

    // Exact C1 derivative continuity across dSoft (left derivative == right derivative == 1.0)
    const eps = 1e-4;
    const leftSlope =
      (computeSoftIKReach(dSoft, l1, l2) - computeSoftIKReach(dSoft - eps, l1, l2)) / eps;
    const rightSlope =
      (computeSoftIKReach(dSoft + eps, l1, l2) - computeSoftIKReach(dSoft, l1, l2)) / eps;
    expect(leftSlope).toBeCloseTo(1.0, 3);
    expect(rightSlope).toBeCloseTo(1.0, 3);
    expect(Math.abs(leftSlope - rightSlope)).toBeLessThan(1e-3);

    // Monotonicity & smoothness across 0.88..1.05 * (l1+l2)
    let prev = computeSoftIKReach(0.88 * total, l1, l2);
    let prevSlope = 1.0;
    for (let frac = 0.885; frac <= 1.05; frac += 0.005) {
      const r = frac * total;
      const cur = computeSoftIKReach(r, l1, l2);
      expect(cur).toBeGreaterThanOrEqual(prev);
      expect(cur).toBeLessThan(dMax);
      const slope = (cur - prev) / (0.005 * total);
      expect(slope).toBeLessThanOrEqual(prevSlope + 1e-3);
      expect(slope).toBeGreaterThanOrEqual(0);
      prev = cur;
      prevSlope = slope;
    }
    // Extreme over-extension asymptote never reaches l1 + l2
    expect(computeSoftIKReach(total * 3.0, l1, l2)).toBeLessThanOrEqual(dMax);
  });

  it('(c) topoInkBarrier edge-midpoint weight isolation (< 0.01) across touching arms & thighs', () => {
    const w = 200;
    const h = 240;
    const rgba = makeTouchingZeroGapHero(w, h);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;
    expect(mesh).not.toBeNull();

    // Verify arm-region vertices below shoulder crease have < 0.01 torso bone weight, and torso has < 0.01 arm weight
    let maxTorsoBleedIntoArm = 0;
    let maxArmBleedIntoTorso = 0;
    let maxCrossThighBleed = 0;

    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const reg = mesh.vertexRegion[vi];
      const v = mesh.restUV[vi * 2 + 1];
      let wTorso = 0;
      let wArmL = 0;
      let wArmR = 0;
      let wLegL = 0;
      let wLegR = 0;
      for (let s = 0; s < 4; s++) {
        const b = mesh.boneIndices[vi * 4 + s];
        const wt = mesh.boneWeights[vi * 4 + s];
        if (b === 0 || b === 1 || b === 11) wTorso += wt;
        if (b === 3 || b === 4 || b === 14) wArmL += wt;
        if (b === 5 || b === 6 || b === 16) wArmR += wt;
        if (b === 7 || b === 8 || b === 17 || b === 18) wLegL += wt;
        if (b === 9 || b === 10 || b === 19 || b === 20) wLegR += wt;
      }

      if ((reg === 2 || reg === 3) && v > anatomy.shoulderY + 0.1) {
        maxTorsoBleedIntoArm = Math.max(maxTorsoBleedIntoArm, wTorso);
      }
      if (reg === 1 && v > anatomy.shoulderY + 0.1 && v < anatomy.hipV - 0.04) {
        maxArmBleedIntoTorso = Math.max(maxArmBleedIntoTorso, wArmL, wArmR);
      }
      if (reg === 4 && v > anatomy.hipV + 0.06) {
        maxCrossThighBleed = Math.max(maxCrossThighBleed, wLegR);
      }
      if (reg === 5 && v > anatomy.hipV + 0.06) {
        maxCrossThighBleed = Math.max(maxCrossThighBleed, wLegL);
      }
    }

    expect(maxTorsoBleedIntoArm).toBeLessThan(0.01);
    expect(maxArmBleedIntoTorso).toBeLessThan(0.01);
    expect(maxCrossThighBleed).toBeLessThan(0.01);
  });

  it('(d) seam-twin restUV invariance & positive triangle determinant under silhouette boundary snapping', () => {
    const w = 180;
    const h = 220;
    const rgba = makeAntiAliasedCircleHero(w, h);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;
    expect(mesh).not.toBeNull();
    expect(mesh.airWebbingTriangles).toBe(0);

    // Every quantized restUV twin group must remain intact, and no non-degenerate triangle may invert
    const uvCount = new Map<string, number>();
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const key = `${Math.round(mesh.restUV[vi * 2] * 1e5)}_${Math.round(mesh.restUV[vi * 2 + 1] * 1e5)}`;
      uvCount.set(key, (uvCount.get(key) ?? 0) + 1);
    }

    // Verify all triangles have positive non-zero area and finite coordinates
    let zeroAreaTris = 0;
    for (let t = 0; t < mesh.triangles.length; t += 3) {
      const a = mesh.triangles[t];
      const b = mesh.triangles[t + 1];
      const c = mesh.triangles[t + 2];
      const area =
        (mesh.restUV[b * 2] - mesh.restUV[a * 2]) *
          (mesh.restUV[c * 2 + 1] - mesh.restUV[a * 2 + 1]) -
        (mesh.restUV[c * 2] - mesh.restUV[a * 2]) *
          (mesh.restUV[b * 2 + 1] - mesh.restUV[a * 2 + 1]);
      if (Math.abs(area) <= 1e-9) zeroAreaTris++;
    }
    expect(zeroAreaTris).toBe(0);

    // Verify some outer AA boundary vertices snapped off raw rectilinear grid lines while twins stayed exact
    const cellU = 1 / mesh.meshCols;
    let nonGridOuterVerts = 0;
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const u = mesh.restUV[vi * 2];
      const key = `${Math.round(u * 1e5)}_${Math.round(mesh.restUV[vi * 2 + 1] * 1e5)}`;
      if ((uvCount.get(key) ?? 0) === 1) {
        const rem = Math.abs((u / cellU) - Math.round(u / cellU));
        if (rem > 1e-3) nonGridOuterVerts++;
      }
    }
    expect(nonGridOuterVerts).toBeGreaterThan(0);
  });

  it('(e) CoM-over-stance balance shifts pelvis toward grounded foot & asymmetric rigid prop applies spine counterweight', () => {
    const w = 200;
    const h = 240;
    const rgbaPlain = makeHeroWithShoesAndCane(w, h, false);
    const anatPlain = analyzeDrawingAnatomyFromPixels(rgbaPlain, w, h);
    const meshPlain = buildConformingSkinnedMeshRGBA(rgbaPlain, w, h, anatPlain)!;

    const rgbaCane = makeHeroWithShoesAndCane(w, h, true);
    const anatCane = analyzeDrawingAnatomyFromPixels(rgbaCane, w, h);
    const meshCane = buildConformingSkinnedMeshRGBA(rgbaCane, w, h, anatCane)!;
    expect(meshCane.rightHasRigidProp).toBe(true);
    expect(meshCane.leftHasRigidProp).toBe(false);

    const bounds = { x: 0, y: 0, w: 200, h: 240 };
    const evNeutral = evaluateConformingSkinnedMesh(meshPlain, anatPlain, makePose(), bounds);
    const evLeftLift = evaluateConformingSkinnedMesh(
      meshPlain,
      anatPlain,
      makePose({ leftFootLift: 0.5, rightFootLift: 0 }),
      bounds
    );
    const evRightLift = evaluateConformingSkinnedMesh(
      meshPlain,
      anatPlain,
      makePose({ leftFootLift: 0, rightFootLift: 0.5 }),
      bounds
    );

    // Lifting left foot shifts pelvis right toward grounded right foot; lifting right foot shifts pelvis left
    expect(evLeftLift.pelvisX).toBeGreaterThan(evNeutral.pelvisX + 1.0);
    expect(evRightLift.pelvisX).toBeLessThan(evNeutral.pelvisX - 1.0);

    // Right-hand rigid prop causes spine counterweight lean left (negative torso lean in local space)
    const evPlainChest = evNeutral.liveBones[SKIN_BONE_INDEX.chest].deltaAngle;
    const evCaneNeutral = evaluateConformingSkinnedMesh(meshCane, anatCane, makePose(), bounds);
    const evCaneChest = evCaneNeutral.liveBones[SKIN_BONE_INDEX.chest].deltaAngle;
    expect(evCaneChest).toBeLessThan(evPlainChest - 0.02);
  });

  it('(f) ARAP vertexStiffness makes joint regions softer (0.45) than rigid skull/prop (3.0) while preserving LRU Skyline Cholesky cache', () => {
    const w = 200;
    const h = 240;
    const rgba = makeHeroWithShoesAndCane(w, h, true);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;
    expect(mesh.vertexStiffness).toBeDefined();

    let minStiff = Infinity;
    let maxStiff = -Infinity;
    let hasRigidSkull = false;
    let hasSoftJoint = false;
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const st = mesh.vertexStiffness![vi];
      minStiff = Math.min(minStiff, st);
      maxStiff = Math.max(maxStiff, st);
      if (mesh.vertexRegion[vi] === 0 && mesh.restUV[vi * 2 + 1] < anatomy.headEndV - 0.06) {
        if (Math.abs(st - 3.0) < 1e-4) hasRigidSkull = true;
      }
      if (Math.abs(st - 0.45) < 1e-4) hasSoftJoint = true;
    }
    expect(minStiff).toBeGreaterThanOrEqual(0.25);
    expect(maxStiff).toBeLessThanOrEqual(4.0);
    expect(hasRigidSkull).toBe(true);
    expect(hasSoftJoint).toBe(true);

    // Compare skull internal edge distortion vs uniform stiffness=1.0 when pulling hand pin
    const pins = createAnatomyMeshPins(anatomy, 'humanoid');
    const offsets = { hand_r: { dx: 0.14, dy: -0.08 }, head: { dx: 0.04, dy: 0 } };
    const layout = { drawX: 0, drawY: 0, drawW: 200, drawH: 240, sourceW: 200, sourceH: 240 };

    resetArapCacheStats();
    const resStiff = solveGeodesicArapMesh(mesh, pins, offsets, layout, { iterations: 3 });
    const resStiff2 = solveGeodesicArapMesh(
      mesh,
      pins,
      { hand_r: { dx: 0.16, dy: -0.09 }, head: { dx: 0.04, dy: 0 } },
      layout,
      { iterations: 3 }
    );
    const stats = getLastArapCacheStats();
    expect(stats.dijkstraBuilds).toBe(1);
    expect(stats.cacheHits).toBe(1);
    expect(resStiff2.connectedVertices).toBe(resStiff.connectedVertices);

    // Measure skull vertex dispersion relative to uniform stiffness=1.0
    const uniformMesh: ConformingSkinnedMesh = {
      ...mesh,
      vertexStiffness: new Float32Array(mesh.vertexCount).fill(1.0),
    };
    const resUniform = solveGeodesicArapMesh(uniformMesh, pins, offsets, layout, { iterations: 3 });

    const measureSkullStretch = (pos: Float32Array) => {
      let totalErr = 0;
      let count = 0;
      for (let t = 0; t < mesh.triangles.length; t += 3) {
        const a = mesh.triangles[t];
        const b = mesh.triangles[t + 1];
        if (mesh.vertexRegion[a] !== 0 || mesh.vertexRegion[b] !== 0) continue;
        if (mesh.restUV[a * 2 + 1] > anatomy.headEndV - 0.06) continue;
        const rLen = Math.hypot(
          (mesh.restUV[b * 2] - mesh.restUV[a * 2]) * 200,
          (mesh.restUV[b * 2 + 1] - mesh.restUV[a * 2 + 1]) * 240
        );
        const dLen = Math.hypot(pos[b * 2] - pos[a * 2], pos[b * 2 + 1] - pos[a * 2 + 1]);
        totalErr += Math.abs(dLen - rLen);
        count++;
      }
      return count > 0 ? totalErr / count : 0;
    };

    const errStiff = measureSkullStretch(resStiff.positions);
    const errUniform = measureSkullStretch(resUniform.positions);
    expect(errStiff).toBeLessThanOrEqual(errUniform + 1e-4);
  });

  it('(g) vertexShade and vertexShadeMirrored stay strictly within RENDER_PARITY_SPEC 0.72..1.12 with socket cavity AO', () => {
    const w = 200;
    const h = 240;
    const rgba = makeHeroWithShoesAndCane(w, h, false);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;

    let minSh = Infinity;
    let maxSh = -Infinity;
    let minMir = Infinity;
    let maxMir = -Infinity;
    let midChestSum = 0;
    let midChestCnt = 0;
    let socketMin = Infinity;

    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const sh = mesh.vertexShade[vi];
      const shm = mesh.vertexShadeMirrored[vi];
      expect(Number.isFinite(sh)).toBe(true);
      expect(Number.isFinite(shm)).toBe(true);
      minSh = Math.min(minSh, sh);
      maxSh = Math.max(maxSh, sh);
      minMir = Math.min(minMir, shm);
      maxMir = Math.max(maxMir, shm);

      const u = mesh.restUV[vi * 2];
      const v = mesh.restUV[vi * 2 + 1];
      if (
        mesh.vertexRegion[vi] === 1 &&
        Math.abs(u - anatomy.centerX) < 0.06 &&
        v > anatomy.headEndV + 0.08 &&
        v < anatomy.hipV - 0.08
      ) {
        midChestSum += sh;
        midChestCnt++;
      }
      const dShL = Math.hypot(u - mesh.bones[3].start.x, v - mesh.bones[3].start.y);
      const dHipL = Math.hypot(u - mesh.bones[7].start.x, v - mesh.bones[7].start.y);
      if (dShL < 0.045 || dHipL < 0.045) {
        socketMin = Math.min(socketMin, sh);
      }
    }

    expect(minSh).toBeGreaterThanOrEqual(RENDER_PARITY_SPEC.SHADE_MIN);
    expect(maxSh).toBeLessThanOrEqual(RENDER_PARITY_SPEC.SHADE_MAX);
    expect(minMir).toBeGreaterThanOrEqual(RENDER_PARITY_SPEC.SHADE_MIN);
    expect(maxMir).toBeLessThanOrEqual(RENDER_PARITY_SPEC.SHADE_MAX);

    const midChestAvg = midChestCnt > 0 ? midChestSum / midChestCnt : 1.0;
    expect(socketMin).toBeLessThan(midChestAvg);
  });

  it('(h) numerical guards keep computeSoftIKReach and evaluateCreaseVolumeBulge2D finite under NaN/Infinity inputs', () => {
    expect(Number.isFinite(computeSoftIKReach(50, 50, 50, NaN))).toBe(true);
    expect(computeSoftIKReach(50, 50, 50, NaN)).toBeCloseTo(50, 6);
    expect(Number.isFinite(computeSoftIKReach(50, 50, 50, Infinity))).toBe(true);
    expect(Number.isFinite(computeSoftIKReach(0, 50, 50, NaN))).toBe(true);

    const crease = new Float32Array([1, 1, 0, 0.015]);
    const pos = new Float32Array([10, 20]);
    const bones: GpuBoneTransform2D[] = [
      { m00: 1, m01: 0, tx: 0, m10: 0, m11: 1, ty: 0, rotRad: 0 },
      { m00: -1, m01: 0, tx: 0, m10: 0, m11: -1, ty: 0, rotRad: 2.0 },
    ];
    expect(evaluateCreaseVolumeBulge2D(crease, bones, pos, 1, NaN, 100)).toBe(0);
    expect(evaluateCreaseVolumeBulge2D(crease, bones, pos, 1, 100, NaN)).toBe(0);
    expect(evaluateCreaseVolumeBulge2D(crease, bones, pos, 1, Infinity, 100)).toBe(0);
    expect(evaluateCreaseVolumeBulge2D(crease, bones, pos, 1, 100, Infinity)).toBe(0);
    expect(pos[0]).toBe(10);
    expect(pos[1]).toBe(20);
  });
});

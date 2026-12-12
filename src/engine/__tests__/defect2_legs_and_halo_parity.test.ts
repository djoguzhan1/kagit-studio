import { describe, expect, it } from 'vitest';
import {
  analyzeDrawingAnatomyFromPixels,
  evaluateCartoonDancePose,
  evaluateCartoonRainWalkPose,
  evaluateCartoonTalkPose,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import {
  cleanClosedBodyPaperPocketsRGBA,
  erasePaperPocketAtPointRGBA,
  isolatePrimarySubjectRGBA,
  stripPaperBackgroundBfsRGBA,
} from '../characterIntakeEngine';
import { buildConformingSkinnedMeshRGBA, SKIN_BONE_INDEX } from '../conformingMeshEngine';
import { rasterizeSkinnedMeshToRgba } from '../cpuRasterizer';
import { evaluateConformingSkinnedMesh } from '../dualQuatSkinning';
import {
  div255Exact,
  evaluateCreaseVolumeBulge2D,
  premultiplyRgbaBytes,
} from '../renderParitySpec';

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

function makeStraightVerticalLegHero(w = 180, h = 240, shortLegs = false): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const hipY = shortLegs ? 182 : 136;
  const footY = 228;
  // Head
  fillRect(rgba, w, 72, 14, 108, 58, 246, 224, 200, 255);
  // Torso
  fillRect(rgba, w, 62, 58, 118, hipY, 44, 72, 128, 255);
  // Arms
  fillRect(rgba, w, 30, 62, 62, 76, 44, 72, 128, 255);
  fillRect(rgba, w, 28, 76, 44, 134, 246, 224, 200, 255);
  fillRect(rgba, w, 118, 62, 150, 76, 44, 72, 128, 255);
  fillRect(rgba, w, 136, 76, 152, 134, 246, 224, 200, 255);
  // Two straight vertical legs with crisp gap between them
  fillRect(rgba, w, 68, hipY, 82, footY, 24, 24, 28, 255);
  fillRect(rgba, w, 98, hipY, 112, footY, 24, 24, 28, 255);
  return rgba;
}

function pointToLineDist(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): number {
  const dx = bx - ax;
  const dy = by - ay;
  const len = Math.hypot(dx, dy);
  if (len < 1e-5) return Math.hypot(px - ax, py - ay);
  return Math.abs((px - ax) * dy - (py - ay) * dx) / len;
}

function maxLegSegmentAndChordDeviation(
  mesh: NonNullable<ReturnType<typeof buildConformingSkinnedMeshRGBA>>,
  ev: ReturnType<typeof evaluateConformingSkinnedMesh>,
  bounds: { x: number; y: number; w: number; h: number }
): {
  maxThighShinDevRatio: number;
  maxKneeChordDevRatio: number;
} {
  let maxThighShinDevRatio = 0;
  let maxKneeChordDevRatio = 0;

  for (const side of ['L', 'R'] as const) {
    const upBoneIdx = side === 'L' ? SKIN_BONE_INDEX.leg_l_upper : SKIN_BONE_INDEX.leg_r_upper;
    const loBoneIdx = side === 'L' ? SKIN_BONE_INDEX.leg_l_lower : SKIN_BONE_INDEX.leg_r_lower;
    const regId = side === 'L' ? 4 : 5;

    const restHip = mesh.bones[upBoneIdx].start;
    const restKnee = mesh.bones[upBoneIdx].end;
    const restAnkle = mesh.bones[loBoneIdx].end;
    const legLenUV = Math.max(0.08, restAnkle.y - restHip.y);

    const liveHip = ev.liveBones[upBoneIdx].start;
    const liveKnee = ev.liveBones[upBoneIdx].end;
    const liveAnkle = ev.liveBones[loBoneIdx].end;
    const liveLegPx = Math.max(
      16,
      Math.hypot(liveKnee.x - liveHip.x, liveKnee.y - liveHip.y) +
        Math.hypot(liveAnkle.x - liveKnee.x, liveAnkle.y - liveKnee.y)
    );

    const kneeChordDev =
      pointToLineDist(liveKnee.x, liveKnee.y, liveHip.x, liveHip.y, liveAnkle.x, liveAnkle.y) /
      liveLegPx;
    if (kneeChordDev > maxKneeChordDevRatio) maxKneeChordDevRatio = kneeChordDev;

    // Check thigh and shin shaft vertices away from the localized knee/ankle hinge bands
    const kneeBand = Math.max(0.018, Math.min(0.042, legLenUV * 0.12));
    const ankleBand = Math.max(0.012, Math.min(0.028, legLenUV * 0.08));
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      if (mesh.vertexRegion[vi] !== regId) continue;
      const u = mesh.restUV[vi * 2];
      const v = mesh.restUV[vi * 2 + 1];
      if (v < restHip.y + legLenUV * 0.14 || v > restAnkle.y - ankleBand) continue;
      if (Math.abs(v - restKnee.y) <= kneeBand) continue;

      const isThigh = v < restKnee.y;
      const restSeg = isThigh ? { a: restHip, b: restKnee } : { a: restKnee, b: restAnkle };
      const liveSeg = isThigh ? { a: liveHip, b: liveKnee } : { a: liveKnee, b: liveAnkle };

      const restOff = pointToLineDist(
        u * bounds.w,
        v * bounds.h,
        restSeg.a.x * bounds.w,
        restSeg.a.y * bounds.h,
        restSeg.b.x * bounds.w,
        restSeg.b.y * bounds.h
      );
      const liveOff = pointToLineDist(
        ev.positions[vi * 2],
        ev.positions[vi * 2 + 1],
        liveSeg.a.x,
        liveSeg.a.y,
        liveSeg.b.x,
        liveSeg.b.y
      );
      const devRatio = Math.abs(liveOff - restOff) / liveLegPx;
      if (devRatio > maxThighShinDevRatio) maxThighShinDevRatio = devRatio;
    }
  }

  return { maxThighShinDevRatio, maxKneeChordDevRatio };
}

/** Exact WebGL2 GL_LINEAR premultiplied RGBA8 sampler + FRAG_MESH_ES300_SRC un-premultiply check */
function sampleWebglParityRgbAtUV(
  premulRgba: Uint8Array,
  sw: number,
  sh: number,
  u: number,
  v: number
): { r: number; g: number; b: number; a: number } {
  const fx = Math.max(0, Math.min(1, u)) * sw - 0.5;
  const fy = Math.max(0, Math.min(1, v)) * sh - 0.5;
  const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
  const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
  const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
  const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
  const tx = fx - x0;
  const ty = fy - y0;
  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  const idx = (x: number, y: number) => (y * sw + x) * 4;
  const i00 = idx(x0, y0);
  const i10 = idx(x1, y0);
  const i01 = idx(x0, y1);
  const i11 = idx(x1, y1);

  const ca =
    (premulRgba[i00 + 3] * w00 +
      premulRgba[i10 + 3] * w10 +
      premulRgba[i01 + 3] * w01 +
      premulRgba[i11 + 3] * w11) /
    255;
  if (ca < 3.5 / 255) return { r: 0, g: 0, b: 0, a: 0 };
  const cr =
    (premulRgba[i00] * w00 +
      premulRgba[i10] * w10 +
      premulRgba[i01] * w01 +
      premulRgba[i11] * w11) /
    255;
  const cg =
    (premulRgba[i00 + 1] * w00 +
      premulRgba[i10 + 1] * w10 +
      premulRgba[i01 + 1] * w01 +
      premulRgba[i11 + 1] * w11) /
    255;
  const cb =
    (premulRgba[i00 + 2] * w00 +
      premulRgba[i10 + 2] * w10 +
      premulRgba[i01 + 2] * w01 +
      premulRgba[i11 + 2] * w11) /
    255;
  return {
    r: Math.min(255, Math.round((cr / ca) * 255)),
    g: Math.min(255, Math.round((cg / ca) * 255)),
    b: Math.min(255, Math.round((cb / ca) * 255)),
    a: Math.round(ca * 255),
  };
}

describe('Defect 2 Parity — Crisp Articulated Legs & Clean Zero-Halo Alpha Pipeline', () => {
  it('1. keeps straight vertical drawn legs straight/crisp-hinged (< 6% lateral deviation) across standing, talk, dance & walk while preserving arm_l elbow bulge', () => {
    const w = 180;
    const h = 240;
    const rgba = makeStraightVerticalLegHero(w, h, false);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;
    expect(mesh).not.toBeNull();
    expect(mesh.creaseJointData).toBeDefined();

    // A) extractLegBones keeps straight leg knee.x aligned near hip-to-ankle line
    const hipL = mesh.bones[SKIN_BONE_INDEX.leg_l_upper].start;
    const kneeL = mesh.bones[SKIN_BONE_INDEX.leg_l_upper].end;
    const ankleL = mesh.bones[SKIN_BONE_INDEX.leg_l_lower].end;
    expect(Math.abs(kneeL.x - (hipL.x + ankleL.x) * 0.5)).toBeLessThan(0.015);

    // B) Legs have zero perpendicular creaseJointData bowing bulge, while arm_l elbow bulge stays > 0.1 and <= 0.018 * W
    let maxLegCreaseBulge = 0;
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      if (mesh.vertexRegion[vi] === 4 || mesh.vertexRegion[vi] === 5) {
        maxLegCreaseBulge = Math.max(maxLegCreaseBulge, mesh.creaseJointData![vi * 4 + 3]);
      }
    }
    expect(maxLegCreaseBulge).toBe(0);

    const bounds = { x: 20, y: 10, w: 180, h: 240 };
    const neutralPose: ArticulatedCartoonPose = {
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
    };

    const evNeutral = evaluateConformingSkinnedMesh(mesh, anatomy, neutralPose, bounds);
    const restScaled = new Float32Array(mesh.vertexCount * 2);
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      restScaled[vi * 2] = mesh.restUV[vi * 2] * bounds.w;
      restScaled[vi * 2 + 1] = mesh.restUV[vi * 2 + 1] * bounds.h;
    }
    const armFoldBones = evNeutral.gpuBones.map((b) => ({ ...b }));
    armFoldBones[SKIN_BONE_INDEX.arm_l_lower].rotRad =
      armFoldBones[SKIN_BONE_INDEX.arm_l_upper].rotRad + 2.1;
    armFoldBones[SKIN_BONE_INDEX.arm_l_lower].unwrappedRotRad =
      armFoldBones[SKIN_BONE_INDEX.arm_l_lower].rotRad;
    const armBulge = evaluateCreaseVolumeBulge2D(
      mesh.creaseJointData,
      armFoldBones,
      restScaled,
      mesh.vertexCount,
      bounds.w,
      bounds.h,
      mesh.boneIndices,
      mesh.restUV
    );
    expect(armBulge).toBeGreaterThan(0.1);
    expect(armBulge).toBeLessThanOrEqual(0.018 * bounds.w + 1e-5);

    // C) Standing, Talk, Dance groove, and Natural Walk mid-stance: thigh & shin shafts stay straight (< 6% lateral deviation)
    const neutralDev = maxLegSegmentAndChordDeviation(mesh, evNeutral, bounds);
    expect(neutralDev.maxThighShinDevRatio).toBeLessThan(0.06);
    expect(neutralDev.maxKneeChordDevRatio).toBeLessThan(0.06);

    for (const t of [0.15, 0.45, 0.85]) {
      const talkPose = evaluateCartoonTalkPose(t, 0.5, 0.2, 24);
      const evTalk = evaluateConformingSkinnedMesh(mesh, anatomy, talkPose, bounds);
      const talkDev = maxLegSegmentAndChordDeviation(mesh, evTalk, bounds);
      expect(talkDev.maxThighShinDevRatio).toBeLessThan(0.06);
      expect(talkDev.maxKneeChordDevRatio).toBeLessThan(0.06);
    }

    for (const t of [0.0, 0.28, 0.55, 1.1]) {
      const dancePose = evaluateCartoonDancePose(t, null, 12, 'joy');
      const evDance = evaluateConformingSkinnedMesh(mesh, anatomy, dancePose, bounds);
      const danceDev = maxLegSegmentAndChordDeviation(mesh, evDance, bounds);
      expect(
        danceDev.maxThighShinDevRatio,
        `t=${t} liftL=${dancePose.leftFootLift.toFixed(3)} liftR=${dancePose.rightFootLift.toFixed(3)} strideL=${dancePose.leftLegStride.toFixed(3)} strideR=${dancePose.rightLegStride.toFixed(3)} sqY=${dancePose.squashY.toFixed(3)}`
      ).toBeLessThan(0.06);
      expect(
        danceDev.maxKneeChordDevRatio,
        `t=${t} liftL=${dancePose.leftFootLift.toFixed(3)} liftR=${dancePose.rightFootLift.toFixed(3)} strideL=${dancePose.leftLegStride.toFixed(3)} strideR=${dancePose.rightLegStride.toFixed(3)} flexL=${evDance.biomechanics.leftKneeFlexDeg.toFixed(1)} flexR=${evDance.biomechanics.rightKneeFlexDeg.toFixed(1)}`
      ).toBeLessThan(0.06);
    }

    for (let s = 0; s < 8; s++) {
      const walkPose = evaluateCartoonRainWalkPose(s * 0.125, anatomy, 24, 'natural', 0);
      const evWalk = evaluateConformingSkinnedMesh(mesh, anatomy, walkPose, bounds);
      const walkDev = maxLegSegmentAndChordDeviation(mesh, evWalk, bounds);
      expect(walkDev.maxThighShinDevRatio).toBeLessThan(0.06);
    }

    // D) Short-leg character also builds clean localized knee hinge without rubber bowing
    const shortRgba = makeStraightVerticalLegHero(180, 240, true);
    const shortAnat = analyzeDrawingAnatomyFromPixels(shortRgba, 180, 240);
    const shortMesh = buildConformingSkinnedMeshRGBA(shortRgba, 180, 240, shortAnat)!;
    expect(shortMesh).not.toBeNull();
    const shortDance = evaluateConformingSkinnedMesh(
      shortMesh,
      shortAnat,
      evaluateCartoonDancePose(0.28, null, 12, 'joy'),
      bounds
    );
    const shortDev = maxLegSegmentAndChordDeviation(shortMesh, shortDance, bounds);
    expect(shortDev.maxThighShinDevRatio).toBeLessThan(0.06);
    expect(shortDev.maxKneeChordDevRatio).toBeLessThan(0.06);

    // E) High-lift passing pose still preserves articulated knee flexion (> 45 deg)
    const passPose: ArticulatedCartoonPose = {
      ...neutralPose,
      leftLegStride: 0.05,
      leftFootLift: 0.92,
      leftFootRoll: -0.55,
    };
    const evPass = evaluateConformingSkinnedMesh(mesh, anatomy, passPose, bounds);
    expect(evPass.biomechanics.leftKneeFlexDeg).toBeGreaterThan(45);

    // F) Asymmetric left vs right leg lengths (`legL.hip.y !== legR.hip.y`, shorter `legR`) use `legR` geometry for kneeBandR/ankleBandR
    const asymMesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy, {
      jointOverrides: {
        hip_l: { x: hipL.x, y: 0.56 },
        hip_r: { x: mesh.bones[SKIN_BONE_INDEX.leg_r_upper].start.x, y: 0.72 },
        ankle_r: { x: mesh.bones[SKIN_BONE_INDEX.leg_r_lower].end.x, y: 0.90 },
      },
    })!;
    expect(asymMesh).not.toBeNull();
    const rHip = asymMesh.bones[SKIN_BONE_INDEX.leg_r_upper].start;
    const rKnee = asymMesh.bones[SKIN_BONE_INDEX.leg_r_upper].end;
    const rAnkle = asymMesh.bones[SKIN_BONE_INDEX.leg_r_lower].end;
    const legRLen = Math.max(0.08, asymMesh.footRight!.soleY - rHip.y);
    const expectedKneeBandR = Math.max(0.018, Math.min(0.042, legRLen * 0.12));
    const expectedAnkleBandR = Math.max(0.012, Math.min(0.028, legRLen * 0.08));
    expect(rHip.y).toBeGreaterThan(asymMesh.bones[SKIN_BONE_INDEX.leg_l_upper].start.y + 0.1);
    let rigidRightShaftVerts = 0;
    for (let vi = 0; vi < asymMesh.vertexCount; vi++) {
      if (asymMesh.vertexRegion[vi] !== 5) continue;
      const v = asymMesh.restUV[vi * 2 + 1];
      const inMidThigh = v > rHip.y + Math.max(0.018, Math.min(0.042, legRLen * 0.16)) + 0.005 && v < rKnee.y - expectedKneeBandR - 0.005;
      const inMidShin = v > rKnee.y + expectedKneeBandR + 0.005 && v < rAnkle.y - expectedAnkleBandR - 0.005;
      if (inMidThigh || inMidShin) {
        expect(asymMesh.boneWeights[vi * 4]).toBeGreaterThanOrEqual(0.98);
        rigidRightShaftVerts++;
      }
    }
    expect(rigidRightShaftVerts).toBeGreaterThan(0);
    const asymEv = evaluateConformingSkinnedMesh(
      asymMesh,
      anatomy,
      evaluateCartoonDancePose(0.28, null, 12, 'joy'),
      bounds
    );
    const asymDev = maxLegSegmentAndChordDeviation(asymMesh, asymEv, bounds);
    expect(asymDev.maxThighShinDevRatio).toBeLessThan(0.06);
    expect(asymDev.maxKneeChordDevRatio).toBeLessThan(0.06);
  });

  it('2. zeroes RGB at alpha=0, de-fringes semi-transparent paper edges, and eliminates pale gray/white spikes under CPU/GPU bilinear sampling', () => {
    const w = 80;
    const h = 96;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Warm white paper (250, 248, 242)
    fillRect(rgba, w, 0, 0, w - 1, h - 1, 250, 248, 242, 255);
    // Solid dark ink character block (22, 20, 20)
    fillRect(rgba, w, 24, 18, 56, 78, 22, 20, 20, 255);
    // Anti-aliased 2px paper-blended fringe around the dark ink character
    // Ring A: ~50% ink + 50% paper = (136, 134, 131)
    for (let y = 17; y <= 79; y++) {
      fillRect(rgba, w, 23, y, 23, y, 136, 134, 131, 255);
      fillRect(rgba, w, 57, y, 57, y, 136, 134, 131, 255);
    }
    // Ring B: ~10% ink + 90% paper = (227, 225, 220) -> pale paper-only fringe (relLum > 0.84)
    for (let y = 17; y <= 79; y++) {
      fillRect(rgba, w, 22, y, 22, y, 227, 225, 220, 255);
      fillRect(rgba, w, 58, y, 58, y, 227, 225, 220, 255);
    }
    // Enclosed armpit paper pocket inside character
    fillRect(rgba, w, 29, 46, 36, 62, 244, 242, 238, 255);
    // Distant corner ink speck for isolatePrimarySubjectRGBA
    fillRect(rgba, w, 3, 4, 6, 7, 30, 30, 30, 255);

    expect(stripPaperBackgroundBfsRGBA(rgba, w, h)).toBe(true);
    expect(isolatePrimarySubjectRGBA(rgba, w, h)).toBe(true);
    expect(cleanClosedBodyPaperPocketsRGBA(rgba, w, h, null)).toBe(1);

    // 1) Every transparent pixel (alpha === 0) MUST have exact [0, 0, 0, 0]
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      if (rgba[o + 3] === 0) {
        expect(rgba[o]).toBe(0);
        expect(rgba[o + 1]).toBe(0);
        expect(rgba[o + 2]).toBe(0);
      }
    }

    // 2) Pale paper-only fringe (Ring B at x=22, x=58) MUST be snapped to [0, 0, 0, 0]
    expect(rgba[(40 * w + 22) * 4 + 3]).toBe(0);
    expect(rgba[(40 * w + 58) * 4 + 3]).toBe(0);

    // 3) Semi-transparent ink edge pixels (Ring A at x=23, x=57) MUST be un-matted toward dark ink (no pale gray/white!)
    const leftEdgeO = (40 * w + 23) * 4;
    if (rgba[leftEdgeO + 3] > 0) {
      expect(rgba[leftEdgeO]).toBeLessThanOrEqual(55);
      expect(rgba[leftEdgeO + 1]).toBeLessThanOrEqual(55);
      expect(rgba[leftEdgeO + 2]).toBeLessThanOrEqual(55);
    }

    // 4) erasePaperPocketAtPointRGBA also zeroes RGB when alpha=0
    const pocketBuf = new Uint8ClampedArray(32 * 32 * 4);
    fillRect(pocketBuf, 32, 0, 0, 31, 31, 20, 20, 20, 255);
    fillRect(pocketBuf, 32, 8, 8, 22, 22, 245, 245, 242, 255);
    expect(erasePaperPocketAtPointRGBA(pocketBuf, 32, 32, 14, 14)).toBeGreaterThan(50);
    for (let i = 0; i < 32 * 32; i++) {
      const o = i * 4;
      if (pocketBuf[o + 3] === 0) {
        expect(pocketBuf[o] + pocketBuf[o + 1] + pocketBuf[o + 2]).toBe(0);
      }
    }

    // 5) Premultiplied bilinear sampling (WebGL2 FRAG_MESH_ES300_SRC & CPU Scanline parity) on dark ink edges
    const premul = premultiplyRgbaBytes(rgba);
    for (let s = 0; s <= 20; s++) {
      const u = (21 + s * 0.2) / w;
      const sample = sampleWebglParityRgbAtUV(premul, w, h, u, 40 / h);
      if (sample.a > 0) {
        expect(Math.max(sample.r, sample.g, sample.b)).toBeLessThanOrEqual(60);
      }
    }

    // Build a clean dark-ink hero cutout and rasterize via CPU Scanline onto a dark night canvas
    const heroW = 140;
    const heroH = 180;
    const heroPaper = new Uint8ClampedArray(heroW * heroH * 4);
    fillRect(heroPaper, heroW, 0, 0, heroW - 1, heroH - 1, 250, 248, 242, 255);
    // Dark ink humanoid
    fillRect(heroPaper, heroW, 54, 14, 86, 46, 22, 20, 20, 255);
    fillRect(heroPaper, heroW, 46, 46, 94, 110, 22, 20, 20, 255);
    fillRect(heroPaper, heroW, 24, 52, 46, 62, 22, 20, 20, 255);
    fillRect(heroPaper, heroW, 94, 52, 116, 62, 22, 20, 20, 255);
    fillRect(heroPaper, heroW, 52, 110, 64, 168, 22, 20, 20, 255);
    fillRect(heroPaper, heroW, 76, 110, 88, 168, 22, 20, 20, 255);
    // Add paper-blended AA border along exterior torso edges (avoiding interior arm overlap y=52..62)
    for (let y = 46; y <= 110; y++) {
      if (y >= 52 && y <= 62) continue;
      fillRect(heroPaper, heroW, 45, y, 45, y, 145, 143, 140, 255);
      fillRect(heroPaper, heroW, 95, y, 95, y, 145, 143, 140, 255);
    }
    expect(stripPaperBackgroundBfsRGBA(heroPaper, heroW, heroH)).toBe(true);
    const heroPremul = premultiplyRgbaBytes(heroPaper);
    const anat = analyzeDrawingAnatomyFromPixels(heroPaper, heroW, heroH);
    const heroMesh = buildConformingSkinnedMeshRGBA(heroPaper, heroW, heroH, anat)!;
    expect(heroMesh).not.toBeNull();

    const ev = evaluateConformingSkinnedMesh(
      heroMesh,
      anat,
      evaluateCartoonRainWalkPose(0.2, anat, 24, 'natural', 0),
      { x: 20, y: 10, w: heroW, h: heroH }
    );
    const cw = 180;
    const ch = 200;
    const outPlain = new Uint8ClampedArray(cw * ch * 4);
    rasterizeSkinnedMeshToRgba(heroPaper, heroW, heroH, heroMesh, ev.positions, outPlain, cw, ch, 0, 0, {
      premulRgba: heroPremul,
      bilinear: true,
      nightHalo: false,
    });

    // Composite over dark night background (12, 14, 22) and verify ZERO pale gray/white spikes!
    let opaqueDarkCount = 0;
    let maxSpikeChannel = 0;
    let maxSpikeInfo = '';
    for (let i = 0; i < cw * ch; i++) {
      const o = i * 4;
      const sa = outPlain[o + 3];
      if (sa === 0) continue;
      opaqueDarkCount++;
      const compR = div255Exact(outPlain[o] * sa + 12 * (255 - sa));
      const compG = div255Exact(outPlain[o + 1] * sa + 14 * (255 - sa));
      const compB = div255Exact(outPlain[o + 2] * sa + 22 * (255 - sa));
      const mx = Math.max(compR, compG, compB);
      if (mx > maxSpikeChannel) {
        maxSpikeChannel = mx;
        const px = i % cw;
        const py = (i - px) / cw;
        maxSpikeInfo = `px=(${px},${py}) out=(${outPlain[o]},${outPlain[o + 1]},${outPlain[o + 2]},${sa})`;
      }
    }
    expect(opaqueDarkCount).toBeGreaterThan(1500);
    expect(maxSpikeChannel, maxSpikeInfo).toBeLessThanOrEqual(65);
  });
});

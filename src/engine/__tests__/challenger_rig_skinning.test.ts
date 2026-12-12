import { describe, expect, it } from 'vitest';
import {
  analyzeAutoRigRGBA,
  computeAlphaEdtAndSkeleton,
} from '../autoRigSetupEngine';
import {
  analyzeDrawingAnatomyFromPixels,
  defaultDrawingAnatomy,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import {
  buildConformingSkinnedMeshRGBA,
  type ConformingSkinnedMesh,
  type UniversalCreatureClass,
} from '../conformingMeshEngine';
import {
  computeSoftIKReach,
  evaluateConformingSkinnedMesh,
} from '../dualQuatSkinning';
import {
  evaluateCreaseVolumeBulge2D,
  evaluatePolarCoRPoint2D,
  resolveDistalHingePivotUV,
  type GpuBoneTransform2D,
} from '../renderParitySpec';
import { solveGeodesicArapMesh } from '../arapSolver';
import { createAnatomyMeshPins } from '../meshWarpEngine';
import { buildRiggedCharacterPack, prepareRigPackBaseRGBA, resolveCreatureClassFromBaseRGBA } from '../skeletonSkinEngine';
import {
  buildUniversalCreatureMeshRGBA,
  evaluateUniversalCreatureMesh,
  UNIVERSAL_CREATURE_CATALOG,
} from '../universalCreatureRig';
import { computeCreaseUntangleDeltaIfFolded } from '../webglResourcePool';

function paintRect(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const ix0 = Math.max(0, Math.floor(x0));
  const ix1 = Math.min(w - 1, Math.ceil(x1));
  const iy0 = Math.max(0, Math.floor(y0));
  const iy1 = Math.min(h - 1, Math.ceil(y1));
  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      const o = (y * w + x) * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = a;
    }
  }
}

function paintCircle(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rad: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const r2 = rad * rad;
  for (let y = Math.max(0, Math.floor(cy - rad)); y <= Math.min(h - 1, Math.ceil(cy + rad)); y++) {
    for (let x = Math.max(0, Math.floor(cx - rad)); x <= Math.min(w - 1, Math.ceil(cx + rad)); x++) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy <= r2) {
        const o = (y * w + x) * 4;
        rgba[o] = r;
        rgba[o + 1] = g;
        rgba[o + 2] = b;
        rgba[o + 3] = a;
      }
    }
  }
}

function flipRgbaHoriz(src: Uint8ClampedArray, w: number, h: number): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(src.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const so = (y * w + x) * 4;
      const doff = (y * w + (w - 1 - x)) * 4;
      dst[doff] = src[so];
      dst[doff + 1] = src[so + 1];
      dst[doff + 2] = src[so + 2];
      dst[doff + 3] = src[so + 3];
    }
  }
  return dst;
}

function makeCreatureRgba(
  cls: UniversalCreatureClass,
  w = 180,
  h = 180,
  facingLeft = false
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const s = Math.min(w, h) / 180;
  const ox = (w - 180 * s) * 0.5;
  const oy = (h - 180 * s) * 0.5;
  const rx = (v: number) => ox + v * s;
  const ry = (v: number) => oy + v * s;
  const rr = (v: number) => v * s;

  if (cls === 'quadruped') {
    paintRect(rgba, w, h, rx(36), ry(72), rx(134), ry(108), 220, 140, 60);
    paintCircle(rgba, w, h, rx(142), ry(66), rr(22), 220, 140, 60);
    paintRect(rgba, w, h, rx(42), ry(106), rx(56), ry(162), 200, 120, 50);
    paintRect(rgba, w, h, rx(64), ry(106), rx(78), ry(162), 190, 110, 45);
    paintRect(rgba, w, h, rx(104), ry(106), rx(118), ry(162), 200, 120, 50);
    paintRect(rgba, w, h, rx(124), ry(106), rx(138), ry(162), 190, 110, 45);
    paintRect(rgba, w, h, rx(14), ry(54), rx(40), ry(78), 200, 120, 50);
  } else if (cls === 'avian_winged') {
    paintCircle(rgba, w, h, rx(90), ry(86), rr(26), 70, 130, 210);
    paintCircle(rgba, w, h, rx(90), ry(46), rr(16), 70, 130, 210);
    paintRect(rgba, w, h, rx(10), ry(56), rx(72), ry(86), 50, 105, 190);
    paintRect(rgba, w, h, rx(108), ry(56), rx(170), ry(86), 50, 105, 190);
    paintRect(rgba, w, h, rx(78), ry(110), rx(86), ry(152), 220, 160, 40);
    paintRect(rgba, w, h, rx(94), ry(110), rx(102), ry(152), 220, 160, 40);
  } else if (cls === 'aquatic_fish') {
    paintRect(rgba, w, h, rx(48), ry(66), rx(148), ry(114), 40, 165, 220);
    paintRect(rgba, w, h, rx(16), ry(52), rx(52), ry(128), 30, 140, 195);
    paintRect(rgba, w, h, rx(86), ry(46), rx(114), ry(68), 30, 140, 195);
  } else if (cls === 'serpentine_tentacle') {
    paintRect(rgba, w, h, rx(10), ry(78), rx(170), ry(102), 55, 175, 85);
    paintCircle(rgba, w, h, rx(162), ry(90), rr(14), 45, 155, 70);
  } else if (cls === 'biped_tailed') {
    paintCircle(rgba, w, h, rx(112), ry(34), rr(20), 70, 160, 75);
    paintRect(rgba, w, h, rx(72), ry(48), rx(122), ry(118), 70, 160, 75);
    paintRect(rgba, w, h, rx(74), ry(116), rx(92), ry(168), 60, 140, 65);
    paintRect(rgba, w, h, rx(104), ry(116), rx(122), ry(168), 60, 140, 65);
    paintRect(rgba, w, h, rx(12), ry(92), rx(76), ry(116), 65, 148, 70);
  } else if (cls === 'amorphous_vehicle') {
    paintCircle(rgba, w, h, rx(90), ry(86), rr(52), 180, 195, 225);
    paintRect(rgba, w, h, rx(38), ry(86), rx(142), ry(142), 180, 195, 225);
  } else {
    paintCircle(rgba, w, h, rx(90), ry(32), rr(18), 240, 210, 185);
    paintRect(rgba, w, h, rx(68), ry(52), rx(112), ry(112), 45, 70, 160);
    paintRect(rgba, w, h, rx(42), ry(56), rx(64), ry(108), 210, 65, 65);
    paintRect(rgba, w, h, rx(116), ry(56), rx(138), ry(108), 210, 65, 65);
    paintRect(rgba, w, h, rx(70), ry(112), rx(86), ry(168), 40, 45, 60);
    paintRect(rgba, w, h, rx(94), ry(112), rx(110), ry(168), 40, 45, 60);
  }
  return facingLeft ? flipRgbaHoriz(rgba, w, h) : rgba;
}

function makeFakeCanvas(rgba: Uint8ClampedArray, w: number, h: number): HTMLCanvasElement {
  return {
    width: w,
    height: h,
    getContext: () => ({
      createImageData: (cw: number, ch: number) => ({
        data: new Uint8ClampedArray(cw * ch * 4),
        width: cw,
        height: ch,
      }),
      putImageData: () => {},
      getImageData: () => ({ data: rgba, width: w, height: h }),
      drawImage: () => {},
    }),
  } as unknown as HTMLCanvasElement;
}

function makeHumanoidRgba(w = 200, h = 240, alpha = 255): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  paintRect(rgba, w, h, 78, 12, 122, 64, 248, 224, 200, alpha);
  paintRect(rgba, w, h, 66, 64, 134, 142, 72, 118, 182, alpha);
  paintRect(rgba, w, h, 38, 66, 66, 82, 72, 118, 182, alpha);
  paintRect(rgba, w, h, 36, 82, 58, 146, 214, 92, 64, alpha);
  paintRect(rgba, w, h, 134, 66, 162, 82, 72, 118, 182, alpha);
  paintRect(rgba, w, h, 142, 82, 164, 146, 214, 92, 64, alpha);
  paintRect(rgba, w, h, 72, 142, 96, 224, 52, 56, 72, alpha);
  paintRect(rgba, w, h, 104, 142, 128, 224, 52, 56, 72, alpha);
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

function simulateGpuWorldPositions(
  mesh: ConformingSkinnedMesh,
  gpuBones: readonly GpuBoneTransform2D[],
  bounds: { x: number; y: number; w: number; h: number },
  headParallax: { ampPx: number; headCenterX: number; headCenterY: number; headEndV: number } | null,
  hatFollowPx: number
): Float32Array {
  const untangleDelta = computeCreaseUntangleDeltaIfFolded(
    mesh,
    gpuBones,
    bounds,
    headParallax,
    hatFollowPx
  );
  const out = new Float32Array(mesh.vertexCount * 2);
  const corOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
  const shOut = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
  const shLPivX = (mesh.bones[3]?.start.x ?? 0.35) * bounds.w;
  const shLPivY = (mesh.bones[3]?.start.y ?? 0.35) * bounds.h;
  const shRPivX = (mesh.bones[5]?.start.x ?? 0.65) * bounds.w;
  const shRPivY = (mesh.bones[5]?.start.y ?? 0.35) * bounds.h;
  const headRot = gpuBones[2]?.rotRad ?? 0;
  const ch = Math.cos(headRot);
  const sh = Math.sin(headRot);
  const faceAmp = headParallax?.ampPx ?? 0;
  const hcX = headParallax?.headCenterX ?? 0.5;
  const hcY = headParallax?.headCenterY ?? 0.2;
  const hEndV = headParallax?.headEndV ?? 0.36;
  const isSpine = (b: number) => b === 0 || b === 1 || b === 11 || b === 12 || b === 13 || b === 15;

  for (let vi = 0; vi < mesh.vertexCount; vi++) {
    const u = mesh.restUV[vi * 2];
    const v = mesh.restUV[vi * 2 + 1];
    const px = u * bounds.w;
    const py = v * bounds.h;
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

    evaluatePolarCoRPoint2D(px, py, corX, corY, validCor, gpuBones, b0, b1, b2, b3, w0, w1, w2, w3, corOut);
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

    const headWt = (b0 === 2 ? w0 : 0) + (b1 === 2 ? w1 : 0) + (b2 === 2 ? w2 : 0) + (b3 === 2 ? w3 : 0);
    if (headWt > 1e-5) {
      if (Math.abs(faceAmp) > 1e-5) {
        const smooth = (e0: number, e1: number, val: number) => {
          const s = Math.max(0, Math.min(1, (val - e0) / (e1 - e0)));
          return s * s * (3 - 2 * s);
        };
        const rx = Math.min(1, Math.abs(u - hcX) / 0.22);
        const hMask = (1 - smooth(0.25, 1.0, rx)) * (1 - 0.35 * rx * rx);
        const vTop = smooth(hcY - 0.13, hcY - 0.05, v);
        const vBot = 1 - smooth(hEndV - 0.055, hEndV + 0.015, v);
        const depth = hMask * vTop * vBot;
        if (depth > 1e-5) {
          const shift = faceAmp * depth * headWt;
          lx += shift * ch;
          ly += shift * sh;
        }
      }
      if (Math.abs(hatFollowPx) > 0.15 && v < hcY - 0.05) {
        const crownT = Math.min(1, (hcY - 0.05 - v) / 0.14);
        const hShift = hatFollowPx * crownT * headWt;
        lx -= hShift * sh;
        ly += hShift * ch;
      }
    }

    const ux = untangleDelta ? untangleDelta[vi * 2] : 0;
    const uy = untangleDelta ? untangleDelta[vi * 2 + 1] : 0;
    out[vi * 2] = bounds.x + lx + ux;
    out[vi * 2 + 1] = bounds.y + ly + uy;
  }
  return out;
}

describe('Empirical Challenger Shard 1 — Rigging, Auto-Setup, Skinning, Boundary & GPU/CPU Parity', () => {
  it('1. autoRigSetupEngine EDT boundary accuracy on x=0, x=width-1, y=0, y=height-1', () => {
    const w = 64;
    const h = 64;
    const full = new Uint8ClampedArray(w * h * 4);
    paintRect(full, w, h, 0, 0, w - 1, h - 1, 200, 180, 160, 255);
    const field = computeAlphaEdtAndSkeleton(full, w, h, 160);

    expect(field.gw).toBe(64);
    expect(field.gh).toBe(64);

    // Every opaque pixel touching any of the 4 borders must have exact EDT distance === 1
    expect(field.dist[32 * field.gw + 0]).toBeCloseTo(1, 5);
    expect(field.dist[0 * field.gw + 32]).toBeCloseTo(1, 5);
    expect(field.dist[(field.gh - 1) * field.gw + 32]).toBeCloseTo(1, 5);
    expect(field.dist[32 * field.gw + (field.gw - 1)]).toBeCloseTo(1, 5);
    expect(field.dist[32 * field.gw + (field.gw - 2)]).toBeCloseTo(2, 5);

    // Symmetric left-edge vs right-edge strips must produce identical maxDist
    const leftStrip = new Uint8ClampedArray(w * h * 4);
    paintRect(leftStrip, w, h, 0, 16, 19, 47, 100, 150, 200);
    const rightStrip = new Uint8ClampedArray(w * h * 4);
    paintRect(rightStrip, w, h, 44, 16, 63, 47, 100, 150, 200);
    const fL = computeAlphaEdtAndSkeleton(leftStrip, w, h, 160);
    const fR = computeAlphaEdtAndSkeleton(rightStrip, w, h, 160);
    expect(fR.maxDist).toBeCloseTo(fL.maxDist, 4);
  });

  it('2. autoRigSetupEngine left-facing vs right-facing orientation for quadruped & biped_tailed', () => {
    // Left-facing quadruped (head on left, tail on right)
    const quadLeft = makeCreatureRgba('quadruped', 180, 180, true);
    const qRep = analyzeAutoRigRGBA(quadLeft, 180, 180, { creatureClass: 'quadruped' });
    const qHeadPin = qRep.recommendedPinSpecs.find((p) => p.role === 'head')!;
    const qTailPin = qRep.recommendedPinSpecs.find((p) => p.role === 'tail')!;
    const qRootPin = qRep.recommendedPinSpecs.find((p) => p.role === 'root')!;
    expect(qHeadPin.x).toBeLessThan(qRootPin.x);
    expect(qTailPin.x).toBeGreaterThan(qRootPin.x);

    const qHeadCap = qRep.bodyCapsulesNorm.find((c) => c.boneIndex === 4)!;
    const qPelvisCap = qRep.bodyCapsulesNorm.find((c) => c.boneIndex === 0)!;
    expect(qHeadCap.aUV.x).toBeLessThan(qPelvisCap.aUV.x);

    const qTailChain = qRep.secondaryChains.find((c) => c.material === 'tail')!;
    expect(qTailChain).toBeDefined();
    expect(qTailChain.tipUV.x).toBeGreaterThan(qTailChain.anchorUV.x);

    // Left-facing biped_tailed (head on left, tail on right)
    const dinoLeft = makeCreatureRgba('biped_tailed', 180, 180, true);
    const dRep = analyzeAutoRigRGBA(dinoLeft, 180, 180, { creatureClass: 'biped_tailed' });
    const dHeadPin = dRep.recommendedPinSpecs.find((p) => p.role === 'head')!;
    const dTailPin = dRep.recommendedPinSpecs.find((p) => p.role === 'tail')!;
    expect(dHeadPin.x).toBeLessThan(dTailPin.x);

    const dTailChain = dRep.secondaryChains.find((c) => c.material === 'tail')!;
    expect(dTailChain).toBeDefined();
    expect(dTailChain.tipUV.x).toBeGreaterThan(dTailChain.anchorUV.x);
  });

  it('3. degenerate inputs: empty, 1x1, 3px hairline, extreme 320x24 / 24x320, watercolor alpha 40..120', () => {
    const assertReportFinite = (rep: ReturnType<typeof analyzeAutoRigRGBA>) => {
      expect(Number.isFinite(rep.quality.overallScore)).toBe(true);
      expect(Number.isFinite(rep.quality.silhouetteContrast)).toBe(true);
      expect(Number.isFinite(rep.quality.limbSeparation)).toBe(true);
      expect(Number.isFinite(rep.quality.landmarkConfidence)).toBe(true);
      for (const p of rep.recommendedPinSpecs) {
        expect(Number.isFinite(p.x) && Number.isFinite(p.y)).toBe(true);
      }
      for (const c of rep.bodyCapsulesNorm) {
        expect(
          Number.isFinite(c.aUV.x) &&
            Number.isFinite(c.aUV.y) &&
            Number.isFinite(c.bUV.x) &&
            Number.isFinite(c.bUV.y) &&
            Number.isFinite(c.radiusNorm)
        ).toBe(true);
      }
    };

    // Empty / transparent 120x120
    const empty = new Uint8ClampedArray(120 * 120 * 4);
    const emptyRep = analyzeAutoRigRGBA(empty, 120, 120);
    assertReportFinite(emptyRep);
    expect(emptyRep.quality.warnings).toContain('tiny_silhouette');

    // 1x1
    const oneByOne = new Uint8ClampedArray([255, 0, 0, 255]);
    assertReportFinite(analyzeAutoRigRGBA(oneByOne, 1, 1));

    // 3px hairline on 180x180 & 3x180 canvas
    const hairlineCanvas = new Uint8ClampedArray(180 * 180 * 4);
    paintRect(hairlineCanvas, 180, 180, 20, 89, 160, 91, 30, 30, 30, 255);
    assertReportFinite(analyzeAutoRigRGBA(hairlineCanvas, 180, 180));
    const thinStrip = new Uint8ClampedArray(3 * 180 * 4).fill(255);
    assertReportFinite(analyzeAutoRigRGBA(thinStrip, 3, 180));

    // Extreme aspect ratio 320x24 & 24x320
    const wide = new Uint8ClampedArray(320 * 24 * 4);
    paintRect(wide, 320, 24, 16, 4, 304, 19, 60, 160, 80, 255);
    const wideRep = analyzeAutoRigRGBA(wide, 320, 24);
    assertReportFinite(wideRep);
    const wideMesh = buildUniversalCreatureMeshRGBA(wide, 320, 24, defaultDrawingAnatomy(), 'serpentine_tentacle');
    expect(wideMesh).not.toBeNull();

    const tall = new Uint8ClampedArray(24 * 320 * 4);
    paintRect(tall, 24, 320, 4, 16, 19, 304, 60, 160, 80, 255);
    const tallRep = analyzeAutoRigRGBA(tall, 24, 320);
    assertReportFinite(tallRep);
    const tallMesh = buildUniversalCreatureMeshRGBA(tall, 24, 320, defaultDrawingAnatomy(), 'serpentine_tentacle');
    expect(tallMesh).not.toBeNull();

    // Semi-transparent watercolor alpha = 40..120
    const wc = makeHumanoidRgba(200, 240, 80);
    const wcField = computeAlphaEdtAndSkeleton(wc, 200, 240, 160);
    expect(wcField.opaqueCount).toBeGreaterThan(100);
    const wcRep = analyzeAutoRigRGBA(wc, 200, 240);
    assertReportFinite(wcRep);
    expect(wcRep.quality.warnings).toContain('low_contrast');
    const wcAnat = analyzeDrawingAnatomyFromPixels(wc, 200, 240);
    const wcMesh = buildConformingSkinnedMeshRGBA(wc, 200, 240, wcAnat);
    expect(wcMesh).not.toBeNull();
    expect(wcMesh!.airWebbingTriangles).toBe(0);
  });

  it('4. zero-click buildRiggedCharacterPack classification on square (180x180) and portrait (160x220) canvases', () => {
    const classes: UniversalCreatureClass[] = [
      'quadruped',
      'avian_winged',
      'aquatic_fish',
      'serpentine_tentacle',
      'biped_tailed',
      'amorphous_vehicle',
    ];
    const dims: Array<[number, number]> = [
      [180, 180],
      [160, 220],
    ];

    const origDoc = (globalThis as { document?: unknown }).document;
    (globalThis as { document?: unknown }).document = {
      createElement: () => makeFakeCanvas(new Uint8ClampedArray(4), 1, 1),
    };
    try {
      const mismatches: string[] = [];
      for (const [w, h] of dims) {
        for (const cls of classes) {
          const rgba = makeCreatureRgba(cls, w, h, false);
          const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
          const base = prepareRigPackBaseRGBA(rgba, w, h, anatomy);
          const resolved = resolveCreatureClassFromBaseRGBA(base);
          const canvas = makeFakeCanvas(rgba, w, h);
          const pack = buildRiggedCharacterPack(canvas, anatomy);
          if (pack.creatureClass !== cls || resolved !== cls) {
            mismatches.push(
              `${w}x${h} ${cls}: autoRig=${base.autoRigReport?.quality.detectedCreatureClass}, archetype=${base.archetype}, resolved=${resolved}, pack=${pack.creatureClass}`
            );
          }
        }
      }
      expect(mismatches).toEqual([]);
    } finally {
      if (origDoc === undefined) {
        delete (globalThis as { document?: unknown }).document;
      } else {
        (globalThis as { document?: unknown }).document = origDoc;
      }
    }
  });

  it('5. creature socketInpaint bone indices valid across all 7 classes (left & right facing)', () => {
    const classes: UniversalCreatureClass[] = [
      'humanoid',
      'quadruped',
      'avian_winged',
      'aquatic_fish',
      'serpentine_tentacle',
      'biped_tailed',
      'amorphous_vehicle',
    ];

    for (const cls of classes) {
      for (const facingLeft of [false, true]) {
        const w = 180;
        const h = cls === 'humanoid' ? 220 : 180;
        const rgba = makeCreatureRgba(cls, w, h, facingLeft);
        const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
        const mesh =
          cls === 'humanoid'
            ? buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)
            : buildUniversalCreatureMeshRGBA(rgba, w, h, anatomy, cls);
        expect(mesh).not.toBeNull();
        const boneCount = UNIVERSAL_CREATURE_CATALOG[cls].boneCount;
        expect(mesh!.bones.length).toBe(boneCount);

        if (mesh!.inpaintedSubPatches) {
          for (const sp of mesh!.inpaintedSubPatches) {
            expect(sp.boneIndex).toBeGreaterThanOrEqual(0);
            expect(sp.boneIndex).toBeLessThan(boneCount);
            expect(sp.w).toBeGreaterThan(0);
            expect(sp.h).toBeGreaterThan(0);
            expect(sp.pixelCount).toBeGreaterThan(0);
          }
        }
        if (cls !== 'humanoid') {
          const ev = evaluateUniversalCreatureMesh(
            mesh!,
            { x: 12, y: 18, w: 180, h: 180 },
            { timeSec: 0.35, action: UNIVERSAL_CREATURE_CATALOG[cls].defaultAction }
          );
          expect(ev.invertedTriangles).toBe(0);
        }
      }
    }
  });

  it('6a. computeSoftIKReach NaN/Inf & zero-length protection', () => {
    expect(Number.isFinite(computeSoftIKReach(100, 0, 0))).toBe(true);
    expect(Number.isFinite(computeSoftIKReach(NaN, 50, 50))).toBe(true);
    expect(Number.isFinite(computeSoftIKReach(Infinity, 50, 50))).toBe(true);
    expect(Number.isFinite(computeSoftIKReach(50, NaN, Infinity))).toBe(true);
    expect(Number.isFinite(computeSoftIKReach(50, 50, 50, NaN))).toBe(true);
  });

  it('6b. evaluateCreaseVolumeBulge2D NaN/Inf protection & ±165° / zero-length bone resilience', () => {
    // evaluateCreaseVolumeBulge2D NaN/Inf W/H protection
    const cData = new Float32Array([1, 1, 0, 0.018, 1, 0, 1, 0.018]);
    const posNaNTest = new Float32Array([10, 20, 30, 40]);
    const fakeBones: GpuBoneTransform2D[] = [
      { m00: 1, m01: 0, tx: 0, m10: 0, m11: 1, ty: 0, rotRad: 0 },
      { m00: -1, m01: 0, tx: 0, m10: 0, m11: -1, ty: 0, rotRad: 2.88 },
    ];
    const retNanW = evaluateCreaseVolumeBulge2D(cData, fakeBones, posNaNTest, 2, NaN, 200);
    expect(retNanW).toBe(0);
    for (let i = 0; i < posNaNTest.length; i++) {
      expect(Number.isFinite(posNaNTest[i])).toBe(true);
    }

    const posInfTest = new Float32Array([10, 20, 30, 40]);
    evaluateCreaseVolumeBulge2D(cData, fakeBones, posInfTest, 2, Infinity, 200);
    for (let i = 0; i < posInfTest.length; i++) {
      expect(Number.isFinite(posInfTest[i])).toBe(true);
    }

    // Extreme ±165° pose + zero-length bone protection in evaluateConformingSkinnedMesh
    const rgba = makeHumanoidRgba(200, 240);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, 200, 240);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, 200, 240, anatomy)!;
    const deg165 = (165 * Math.PI) / 180;

    for (const sign of [1, -1]) {
      const ev = evaluateConformingSkinnedMesh(
        mesh,
        anatomy,
        makePose({
          leftArmAngle: sign * deg165,
          rightArmAngle: -sign * deg165,
          leftArmLag: sign * 1.2,
          rightArmLag: -sign * 1.2,
          leftLegStride: sign * 1.0,
          rightLegStride: -sign * 1.0,
          leftFootLift: 0.98,
          squashY: 0.88,
        }),
        { x: 25, y: 15, w: 200, h: 240 }
      );
      for (let i = 0; i < ev.positions.length; i++) {
        expect(Number.isFinite(ev.positions[i])).toBe(true);
      }
      expect(Number.isFinite(ev.screenBbox.minX) && Number.isFinite(ev.screenBbox.maxY)).toBe(true);
    }

    // Zero-length bone mesh check
    const zeroLenMesh: ConformingSkinnedMesh = {
      ...mesh,
      bones: mesh.bones.map((b, idx) =>
        idx === 3 || idx === 7 ? { ...b, end: { ...b.start } } : b
      ),
    };
    const evZero = evaluateConformingSkinnedMesh(
      zeroLenMesh,
      anatomy,
      makePose({ leftArmAngle: 1.2, leftFootLift: 0.7 }),
      { x: 0, y: 0, w: 200, h: 240 }
    );
    for (let i = 0; i < evZero.positions.length; i++) {
      expect(Number.isFinite(evZero.positions[i])).toBe(true);
    }
  });

  it('7. seam-twin restUV drift === 0 after boundary snapping, radial crease bulge & untangler', () => {
    const w = 200;
    const h = 240;
    const rgba = makeHumanoidRgba(w, h);
    // Add anti-aliased fringe along head & torso
    for (let y = 12; y <= 64; y++) {
      const oL = (y * w + 77) * 4;
      const oR = (y * w + 123) * 4;
      rgba[oL] = 248; rgba[oL + 1] = 224; rgba[oL + 2] = 200; rgba[oL + 3] = 110;
      rgba[oR] = 248; rgba[oR + 1] = 224; rgba[oR + 2] = 200; rgba[oR + 3] = 110;
    }
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;

    // Group quantized restUV twins
    const twinMap = new Map<string, number[]>();
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const k = `${Math.round(mesh.restUV[vi * 2] * 1e5)}_${Math.round(mesh.restUV[vi * 2 + 1] * 1e5)}`;
      const list = twinMap.get(k);
      if (list) list.push(vi);
      else twinMap.set(k, [vi]);
    }
    const twins = Array.from(twinMap.values()).filter((g) => g.length > 1);

    const bounds = { x: 64, y: 36, w: 200, h: 240 };
    const ev = evaluateConformingSkinnedMesh(
      mesh,
      anatomy,
      makePose({
        leftArmAngle: 2.2,
        leftArmLag: 0.7,
        leftFootLift: 0.95,
        torsoLeanRad: 0.22,
      }),
      bounds,
      {
        handLeft: {
          x: bounds.x + mesh.bones[3].start.x * bounds.w - 10,
          y: bounds.y + mesh.bones[3].start.y * bounds.h - 20,
        },
      }
    );

    let maxTwinDrift = 0;
    for (const grp of twins) {
      const v0 = grp[0];
      const x0 = ev.positions[v0 * 2];
      const y0 = ev.positions[v0 * 2 + 1];
      for (let k = 1; k < grp.length; k++) {
        const vk = grp[k];
        const d = Math.hypot(ev.positions[vk * 2] - x0, ev.positions[vk * 2 + 1] - y0);
        if (d < 2.5 && d > maxTwinDrift) {
          maxTwinDrift = d;
        }
      }
    }
    expect(maxTwinDrift).toBe(0);
  });

  it('8. GPU computeCreaseUntangleDeltaIfFolded vs CPU evaluateConformingSkinnedMesh parity under extreme pose + bulge + non-zero bounds.xy + headParallax', () => {
    const w = 200;
    const h = 240;
    const rgba = makeHumanoidRgba(w, h);
    const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
    const mesh = buildConformingSkinnedMeshRGBA(rgba, w, h, anatomy)!;

    const bounds = { x: 137, y: 89, w: 210, h: 252 };
    const pose = makePose({
      leftArmAngle: 2.5,
      rightArmAngle: -2.3,
      leftArmLag: 0.6,
      rightArmLag: -0.5,
      leftFootLift: 0.96,
      rightLegStride: -0.45,
      torsoLeanRad: 0.2,
      headTiltRad: 0.25,
      headTurnX: 0.85,
      headLagY: 0.65,
      squashY: 0.9,
      facing: 1,
    });
    const ik = {
      handLeft: {
        x: bounds.x + mesh.bones[3].start.x * bounds.w - 14,
        y: bounds.y + mesh.bones[3].start.y * bounds.h - 22,
      },
      footLeft: {
        x: bounds.x + mesh.bones[7].start.x * bounds.w - 12,
        y: bounds.y + mesh.bones[7].start.y * bounds.h + 24,
      },
    };

    const ev = evaluateConformingSkinnedMesh(mesh, anatomy, pose, bounds, ik);

    const headTurnLocal = Math.max(-1, Math.min(1, pose.facing < 0 ? -pose.headTurnX : pose.headTurnX));
    const ampPx = Math.abs(headTurnLocal) > 0.04 ? Math.sin(headTurnLocal * 0.46) * bounds.w * 0.016 : 0;
    const hatPx = Math.max(-3.2, Math.min(3.2, pose.headLagY * bounds.h * 0.35));
    const hp =
      Math.abs(ampPx) > 1e-5
        ? {
            ampPx,
            headCenterX: anatomy.headCenterX,
            headCenterY: anatomy.headCenterY,
            headEndV: anatomy.headEndV,
          }
        : null;

    const gpuWorld = simulateGpuWorldPositions(mesh, ev.gpuBones, bounds, hp, hatPx);
    let maxDiff = 0;
    for (let vi = 0; vi < mesh.vertexCount; vi++) {
      const d = Math.hypot(
        gpuWorld[vi * 2] - ev.positions[vi * 2],
        gpuWorld[vi * 2 + 1] - ev.positions[vi * 2 + 1]
      );
      if (d > maxDiff) maxDiff = d;
    }
    expect(maxDiff).toBeLessThan(1e-3);

    // Also verify ARAP with NaN vertexStiffness resilience
    const pins = createAnatomyMeshPins(anatomy, 'humanoid');
    const nanStiffMesh: ConformingSkinnedMesh = {
      ...mesh,
      vertexStiffness: new Float32Array(mesh.vertexCount).fill(NaN),
    };
    const arapRes = solveGeodesicArapMesh(
      nanStiffMesh,
      pins,
      { hand_r: { dx: 0.12, dy: -0.1 } },
      { drawX: bounds.x, drawY: bounds.y, drawW: bounds.w, drawH: bounds.h, sourceW: w, sourceH: h },
      { iterations: 3 }
    );
    for (let i = 0; i < arapRes.positions.length; i++) {
      expect(Number.isFinite(arapRes.positions[i])).toBe(true);
    }
  });
});

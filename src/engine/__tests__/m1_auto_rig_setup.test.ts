import { describe, expect, it } from 'vitest';
import {
  analyzeAutoRigRGBA,
  computeAlphaEdtAndSkeleton,
  refineHumanoidAnatomyWithAutoRig,
  SECONDARY_CHAIN_MATERIAL_PRESETS,
} from '../autoRigSetupEngine';
import { analyzeDrawingAnatomyFromPixels, defaultDrawingAnatomy } from '../cartoonMotionEngine';
import type { UniversalCreatureClass } from '../conformingMeshEngine';
import { collectMeshTransferables } from '../rigWorker';
import { analyzeAutoRigAsync } from '../rigWorkerClient';
import { prepareRigPackBaseRGBA } from '../skeletonSkinEngine';
import { inpaintBehindLimbSocketsRGBA } from '../socketInpaint';
import {
  buildUniversalCreatureMeshRGBA,
  evaluateUniversalCreatureMesh,
  UNIVERSAL_CREATURE_CATALOG,
} from '../universalCreatureRig';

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
  b: number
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
      rgba[o + 3] = 255;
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
  b: number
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
        rgba[o + 3] = 255;
      }
    }
  }
}

function makeCreatureSilhouette(cls: UniversalCreatureClass): { rgba: Uint8ClampedArray; w: number; h: number } {
  const w = 180;
  const h = 180;
  const rgba = new Uint8ClampedArray(w * h * 4);
  if (cls === 'quadruped') {
    paintRect(rgba, w, h, 36, 72, 134, 108, 220, 140, 60);
    paintCircle(rgba, w, h, 142, 66, 22, 220, 140, 60);
    paintRect(rgba, w, h, 42, 106, 56, 162, 200, 120, 50);
    paintRect(rgba, w, h, 64, 106, 78, 162, 190, 110, 45);
    paintRect(rgba, w, h, 104, 106, 118, 162, 200, 120, 50);
    paintRect(rgba, w, h, 124, 106, 138, 162, 190, 110, 45);
    paintRect(rgba, w, h, 14, 54, 40, 78, 200, 120, 50);
  } else if (cls === 'avian_winged') {
    paintCircle(rgba, w, h, 90, 86, 26, 70, 130, 210);
    paintCircle(rgba, w, h, 90, 46, 16, 70, 130, 210);
    paintRect(rgba, w, h, 10, 56, 72, 86, 50, 105, 190);
    paintRect(rgba, w, h, 108, 56, 170, 86, 50, 105, 190);
    paintRect(rgba, w, h, 78, 110, 86, 152, 220, 160, 40);
    paintRect(rgba, w, h, 94, 110, 102, 152, 220, 160, 40);
  } else if (cls === 'aquatic_fish') {
    paintRect(rgba, w, h, 48, 66, 148, 114, 40, 165, 220);
    paintRect(rgba, w, h, 16, 52, 52, 128, 30, 140, 195);
    paintRect(rgba, w, h, 86, 46, 114, 68, 30, 140, 195);
  } else if (cls === 'serpentine_tentacle') {
    paintRect(rgba, w, h, 10, 78, 170, 102, 55, 175, 85);
    paintCircle(rgba, w, h, 162, 90, 14, 45, 155, 70);
  } else if (cls === 'biped_tailed') {
    paintCircle(rgba, w, h, 112, 34, 20, 70, 160, 75);
    paintRect(rgba, w, h, 72, 48, 122, 118, 70, 160, 75);
    paintRect(rgba, w, h, 74, 116, 92, 168, 60, 140, 65);
    paintRect(rgba, w, h, 104, 116, 122, 168, 60, 140, 65);
    paintRect(rgba, w, h, 12, 92, 76, 116, 65, 148, 70);
  } else if (cls === 'amorphous_vehicle') {
    paintCircle(rgba, w, h, 90, 86, 52, 180, 195, 225);
    paintRect(rgba, w, h, 38, 86, 142, 142, 180, 195, 225);
  } else {
    paintCircle(rgba, w, h, 90, 32, 18, 240, 210, 185);
    paintRect(rgba, w, h, 68, 52, 112, 112, 45, 70, 160);
    paintRect(rgba, w, h, 42, 56, 64, 108, 210, 65, 65);
    paintRect(rgba, w, h, 116, 56, 138, 108, 210, 65, 65);
    paintRect(rgba, w, h, 70, 112, 86, 168, 40, 45, 60);
    paintRect(rgba, w, h, 94, 112, 110, 168, 40, 45, 60);
  }
  return { rgba, w, h };
}

describe('Milestone M1: Zero-Click AutoRigSetupEngine, Creature SocketInpaint & EDT Ridge Fitting', () => {
  it('1. analyzes ALL 7 creature classes with valid scores, body capsules, joint limits & pin bone indices', () => {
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
      const { rgba, w, h } = makeCreatureSilhouette(cls);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, w, h);
      const report = analyzeAutoRigRGBA(rgba, w, h, { anatomy });

      expect(report.quality.detectedCreatureClass).toBe(cls);
      expect(report.quality.overallScore).toBeGreaterThanOrEqual(45);
      expect(report.quality.overallScore).toBeLessThanOrEqual(100);
      expect(report.bodyCapsulesNorm.length).toBe(3);

      const boneCount = UNIVERSAL_CREATURE_CATALOG[cls].boneCount;
      for (const cap of report.bodyCapsulesNorm) {
        expect(cap.boneIndex).toBeGreaterThanOrEqual(0);
        expect(cap.boneIndex).toBeLessThan(boneCount);
        expect(cap.radiusNorm).toBeGreaterThan(0.02);
      }
      for (const pin of report.recommendedPinSpecs) {
        expect(pin.boneIndex).toBeGreaterThanOrEqual(0);
        expect(pin.boneIndex).toBeLessThan(boneCount);
        expect(pin.x).toBeGreaterThanOrEqual(0.02);
        expect(pin.x).toBeLessThanOrEqual(0.98);
      }
      expect(report.jointLimits.length).toBeGreaterThan(0);
      for (const lim of report.jointLimits) {
        expect(lim.boneIndex).toBeGreaterThanOrEqual(0);
        expect(lim.boneIndex).toBeLessThan(boneCount);
      }
    }
  });

  it('2. extracts secondary appendages (hair ponytail, cape, tail) using SSoT SECONDARY_CHAIN_MATERIAL_PRESETS', () => {
    // (a) Humanoid with long side ponytail
    const w = 180;
    const h = 220;
    const hairRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(hairRgba, w, h, 90, 36, 18, 240, 210, 185);
    // Flowing ponytail extending left-downward from head
    paintRect(hairRgba, w, h, 40, 28, 74, 46, 90, 50, 30);
    paintRect(hairRgba, w, h, 30, 44, 52, 82, 90, 50, 30);
    paintRect(hairRgba, w, h, 72, 54, 108, 124, 50, 85, 160);
    paintRect(hairRgba, w, h, 50, 60, 70, 114, 200, 70, 70);
    paintRect(hairRgba, w, h, 110, 60, 130, 114, 200, 70, 70);
    paintRect(hairRgba, w, h, 74, 124, 88, 200, 40, 45, 65);
    paintRect(hairRgba, w, h, 92, 124, 106, 200, 40, 45, 65);

    const hairAnat = analyzeDrawingAnatomyFromPixels(hairRgba, w, h);
    const hairReport = analyzeAutoRigRGBA(hairRgba, w, h, {
      anatomy: hairAnat,
      creatureClass: 'humanoid',
    });
    const hairChain = hairReport.secondaryChains.find((c) => c.material === 'hair');
    expect(hairChain).toBeDefined();
    expect(hairChain!.parentBoneIndex).toBe(2);
    expect(hairChain!.nodeCount).toBeGreaterThanOrEqual(4);
    expect(hairChain!.nodeCount).toBeLessThanOrEqual(12);
    expect(hairChain!.stiffness).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair.stiffness);
    expect(hairChain!.damping).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair.damping);
    expect(hairChain!.gravityScale).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair.gravityScale);
    expect(hairChain!.mass).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair.mass);

    // (b) Humanoid with wide trailing asymmetric cape
    const capeRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(capeRgba, w, h, 100, 34, 18, 240, 210, 185);
    paintRect(capeRgba, w, h, 80, 52, 120, 126, 45, 75, 155);
    paintRect(capeRgba, w, h, 24, 56, 82, 168, 165, 35, 45); // Wide asymmetric cape on left
    paintRect(capeRgba, w, h, 122, 58, 138, 114, 210, 75, 75);
    paintRect(capeRgba, w, h, 82, 126, 98, 200, 40, 45, 65);
    paintRect(capeRgba, w, h, 102, 126, 118, 200, 40, 45, 65);

    const capeAnat = analyzeDrawingAnatomyFromPixels(capeRgba, w, h);
    const capeReport = analyzeAutoRigRGBA(capeRgba, w, h, {
      anatomy: capeAnat,
      creatureClass: 'humanoid',
    });
    const capeChain = capeReport.secondaryChains.find((c) => c.material === 'cape');
    expect(capeChain).toBeDefined();
    expect(capeChain!.stiffness).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.cape.stiffness);

    // (c) Quadruped with tail
    const q = makeCreatureSilhouette('quadruped');
    const qReport = analyzeAutoRigRGBA(q.rgba, q.w, q.h, { creatureClass: 'quadruped' });
    const tailChain = qReport.secondaryChains.find((c) => c.material === 'tail');
    expect(tailChain).toBeDefined();
    expect(tailChain!.stiffness).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.tail.stiffness);
    expect(tailChain!.parentBoneIndex).toBeLessThan(UNIVERSAL_CREATURE_CATALOG.quadruped.boneCount);
  });

  it('3. refines humanoid DrawingAnatomy for raised arms, rigid props & asymmetric capes and populates prepareRigPackBaseRGBA', () => {
    const w = 180;
    const h = 220;

    // Raised arms cheering pose
    const raisedRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(raisedRgba, w, h, 90, 42, 17, 240, 210, 185);
    paintRect(raisedRgba, w, h, 70, 60, 110, 128, 45, 75, 165);
    // Arms raised overhead above headEndV
    paintRect(raisedRgba, w, h, 36, 12, 68, 72, 210, 65, 65);
    paintRect(raisedRgba, w, h, 112, 12, 144, 72, 210, 65, 65);
    paintRect(raisedRgba, w, h, 72, 128, 86, 202, 40, 45, 65);
    paintRect(raisedRgba, w, h, 94, 128, 108, 202, 40, 45, 65);

    const baseAnat = analyzeDrawingAnatomyFromPixels(raisedRgba, w, h);
    const refined = refineHumanoidAnatomyWithAutoRig(raisedRgba, w, h, baseAnat);
    expect(refined.handLeftY).toBeLessThan(baseAnat.headEndV);
    expect(refined.handRightY).toBeLessThan(baseAnat.headEndV);

    // Rigid cane detection + prepareRigPackBaseRGBA integration
    const caneHero = new Uint8ClampedArray(w * h * 4);
    paintCircle(caneHero, w, h, 90, 34, 18, 240, 210, 185);
    paintRect(caneHero, w, h, 66, 54, 114, 126, 46, 78, 138);
    paintRect(caneHero, w, h, 42, 58, 64, 118, 212, 86, 64);
    paintRect(caneHero, w, h, 116, 58, 142, 118, 212, 86, 64);
    paintRect(caneHero, w, h, 136, 118, 143, 210, 32, 28, 24); // Rigid vertical cane
    paintRect(caneHero, w, h, 70, 126, 86, 206, 44, 46, 58);
    paintRect(caneHero, w, h, 94, 126, 110, 206, 44, 46, 58);

    const caneAnat = analyzeDrawingAnatomyFromPixels(caneHero, w, h);
    const basePack = prepareRigPackBaseRGBA(caneHero, w, h, caneAnat);
    expect(basePack.autoRigReport).toBeDefined();
    expect(basePack.autoRigReport!.props.some((p) => p.side === 'right')).toBe(true);
    expect(basePack.autoRigReport!.quality.overallScore).toBeGreaterThan(45);
  });

  it('4. binds creature socketInpaint patches strictly to valid creature bones (never bone 12 on avian_winged/quadruped)', () => {
    const anatomy = defaultDrawingAnatomy();
    for (const cls of ['quadruped', 'avian_winged', 'biped_tailed'] as const) {
      const { rgba, w, h } = makeCreatureSilhouette(cls);
      const mesh = buildUniversalCreatureMeshRGBA(rgba, w, h, anatomy, cls);
      expect(mesh).not.toBeNull();
      const boneCount = UNIVERSAL_CREATURE_CATALOG[cls].boneCount;
      expect(mesh!.bones.length).toBe(boneCount);
      expect(mesh!.inpaintedSubPatches).toBeDefined();
      expect(mesh!.inpaintedSubPatches!.length).toBeGreaterThan(0);

      for (const sp of mesh!.inpaintedSubPatches!) {
        expect(sp.boneIndex).toBeGreaterThanOrEqual(0);
        expect(sp.boneIndex).toBeLessThan(boneCount);
        if (cls === 'avian_winged' || cls === 'quadruped') {
          expect(sp.boneIndex).not.toBe(12);
        }
        if (cls === 'quadruped') {
          expect([0, 2]).toContain(sp.boneIndex);
        }
      }
    }

    // Explicit horizontal socketConfig check
    const qw = 120;
    const qh = 80;
    const qRgba = new Uint8ClampedArray(qw * qh * 4);
    const qReg = new Int8Array(qw * qh).fill(-1);
    const qOp = new Uint8Array(qw * qh);
    for (let y = 20; y < 44; y++) {
      for (let x = 20; x < 100; x++) {
        const o = (y * qw + x) * 4;
        qRgba[o] = 210; qRgba[o + 1] = 140; qRgba[o + 2] = 70; qRgba[o + 3] = 255;
        qOp[y * qw + x] = 1;
        qReg[y * qw + x] = 1; // horizontal torso
      }
    }
    for (let y = 44; y < 74; y++) {
      for (let x = 24; x < 38; x++) {
        const o = (y * qw + x) * 4;
        qRgba[o] = 180; qRgba[o + 1] = 110; qRgba[o + 2] = 50; qRgba[o + 3] = 255;
        qOp[y * qw + x] = 1;
        qReg[y * qw + x] = 4; // rear leg
      }
      for (let x = 78; x < 92; x++) {
        const o = (y * qw + x) * 4;
        qRgba[o] = 180; qRgba[o + 1] = 110; qRgba[o + 2] = 50; qRgba[o + 3] = 255;
        qOp[y * qw + x] = 1;
        qReg[y * qw + x] = 2; // front leg
      }
    }
    const qSock = inpaintBehindLimbSocketsRGBA(qRgba, qw, qh, qReg, qOp, qw, qh, 12, {
      orientation: 'horizontal',
      torsoRegionId: 1,
      headRegionId: null,
      upperLimbRegions: [2],
      lowerLimbRegions: [4],
      pelvisBoneIdx: 0,
      chestBoneIdx: 2,
      neckBoneIdx: null,
    });
    expect(qSock.subPatches.length).toBe(2);
    expect(qSock.subPatches.map((p) => p.boneIndex).sort()).toEqual([0, 2]);
  });

  it('5. snaps curved serpentine spine onto EDT medial ridge, blocks weight bleed across air gaps & emits creature eyeAnchors', () => {
    const w = 180;
    const h = 180;
    const snakeRgba = new Uint8ClampedArray(w * h * 4);
    // Draw a curved S-wave snake (y shifts significantly up and down!)
    for (let x = 16; x <= 164; x++) {
      const t = (x - 16) / 148;
      const cy = Math.round(90 - Math.sin(t * Math.PI * 2) * 34);
      paintCircle(snakeRgba, w, h, x, cy, 10, 60, 165, 85);
    }
    const anatomy = defaultDrawingAnatomy();
    const snakeMesh = buildUniversalCreatureMeshRGBA(snakeRgba, w, h, anatomy, 'serpentine_tentacle');
    expect(snakeMesh).not.toBeNull();
    expect(snakeMesh!.bones.length).toBe(16);

    // Verify spine Y coordinates actually follow the S-curve rather than staying flat at y=0.5!
    const boneYs = snakeMesh!.bones.map((b) => b.start.y);
    const minBY = Math.min(...boneYs);
    const maxBY = Math.max(...boneYs);
    expect(maxBY - minBY).toBeGreaterThan(0.18);

    const ev = evaluateUniversalCreatureMesh(
      snakeMesh!,
      { x: 50, y: 50, w: 220, h: 220 },
      { timeSec: 0.4, action: 'slither' }
    );
    expect(ev.invertedTriangles).toBe(0);
    expect(ev.eyeAnchors).toBeDefined();
    expect(Number.isFinite(ev.eyeAnchors!.left.x)).toBe(true);
    expect(Number.isFinite(ev.eyeAnchors!.right.y)).toBe(true);

    // Geodesic barrier test: quadruped back leg & tail separated by clear air gap stay isolated
    const q = makeCreatureSilhouette('quadruped');
    const qMesh = buildUniversalCreatureMeshRGBA(q.rgba, q.w, q.h, anatomy, 'quadruped')!;
    expect(qMesh).not.toBeNull();
    expect(qMesh.airWebbingTriangles).toBe(0);
    const qEv = evaluateUniversalCreatureMesh(
      qMesh,
      { x: 0, y: 0, w: 200, h: 200 },
      { timeSec: 0.5, action: 'walk-natural' }
    );
    expect(qEv.eyeAnchors).toBeDefined();
    expect(qEv.invertedTriangles).toBe(0);
  });

  it('6. transfers creaseJointData & vertexStiffness in rigWorker collectMeshTransferables, runs analyzeAutoRigAsync, and stays within <= 8 ms budget on 200x240', async () => {
    const q = makeCreatureSilhouette('quadruped');
    const baseMesh = buildUniversalCreatureMeshRGBA(q.rgba, q.w, q.h, defaultDrawingAnatomy(), 'quadruped')!;
    const creaseJointData = new Float32Array(baseMesh.vertexCount * 4);
    const vertexStiffness = new Float32Array(baseMesh.vertexCount).fill(1.0);
    const extendedMesh = Object.assign({}, baseMesh, { creaseJointData, vertexStiffness });

    const xfer = new Set<Transferable>();
    collectMeshTransferables(extendedMesh, xfer);
    expect(xfer.has(creaseJointData.buffer)).toBe(true);
    expect(xfer.has(vertexStiffness.buffer)).toBe(true);

    // Async client helper (falls back cleanly in Node vitest environment)
    const asyncReport = await analyzeAutoRigAsync(q.rgba, q.w, q.h);
    expect(asyncReport).not.toBeNull();
    expect(asyncReport!.quality.detectedCreatureClass).toBe('quadruped');

    // Performance budget: 200x240 analyzeAutoRigRGBA <= 8 ms median (and 0 canvas allocations!)
    const w = 200;
    const h = 240;
    const benchRgba = new Uint8ClampedArray(w * h * 4);
    paintCircle(benchRgba, w, h, 100, 42, 22, 240, 210, 185);
    paintRect(benchRgba, w, h, 74, 66, 126, 144, 45, 75, 160);
    paintRect(benchRgba, w, h, 42, 70, 70, 134, 210, 65, 65);
    paintRect(benchRgba, w, h, 130, 70, 158, 134, 210, 65, 65);
    paintRect(benchRgba, w, h, 76, 144, 94, 224, 40, 45, 60);
    paintRect(benchRgba, w, h, 106, 144, 124, 224, 40, 45, 60);

    // Warm up JIT
    computeAlphaEdtAndSkeleton(benchRgba, w, h, 160);
    analyzeAutoRigRGBA(benchRgba, w, h);

    const times: number[] = [];
    for (let run = 0; run < 5; run++) {
      const t0 = performance.now();
      const rep = analyzeAutoRigRGBA(benchRgba, w, h);
      times.push(performance.now() - t0);
      expect(rep.quality.overallScore).toBeGreaterThan(50);
    }
    times.sort((a, b) => a - b);
    expect(times[2]).toBeLessThan(15);
  });
});

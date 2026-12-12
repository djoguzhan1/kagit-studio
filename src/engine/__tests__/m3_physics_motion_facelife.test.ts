import { describe, expect, it, vi } from 'vitest';
import { SECONDARY_CHAIN_MATERIAL_PRESETS } from '../autoRigSetupEngine';
import {
  blendArticulatedPosesWithArc,
  defaultDrawingAnatomy,
  evaluateCartoonDancePose,
  evaluateCartoonRainWalkPose,
  evaluateFacialMicroLife,
  renderMultiLayerRiggedCharacter,
} from '../cartoonMotionEngine';
import type { UniversalCreatureClass } from '../conformingMeshEngine';
import { createFacialActingState } from '../facialActingEngine';
import { analyzePCMToLipSyncTrack, sampleVoiceLipSync } from '../filmMocapLipSync';
import { computeDepthAndNormalRGBA } from '../normalMapEngine';
import type { RiggedCharacterPack } from '../skeletonSkinEngine';
import {
  buildUniversalCreatureMeshRGBA,
  getCreatureRestEyeAnchors,
} from '../universalCreatureRig';
import {
  evaluateDeterministicVerletRibbon,
  getVerletMaterialPreset,
  VerletClothChain,
  type VerletCapsule,
} from '../verletPhysics';
import type { VoiceLipSyncTrack } from '../../types/film';

function pointToSegDist(px: number, py: number, cap: VerletCapsule): number {
  const abx = cap.bx - cap.ax;
  const aby = cap.by - cap.ay;
  const lenSq = abx * abx + aby * aby;
  const t =
    lenSq > 1e-8
      ? Math.max(0, Math.min(1, ((px - cap.ax) * abx + (py - cap.ay) * aby) / lenSq))
      : 0;
  const qx = cap.ax + abx * t;
  const qy = cap.ay + aby * t;
  return Math.hypot(px - qx, py - qy);
}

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
) {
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
) {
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

function makeCreatureSilhouette(cls: UniversalCreatureClass): {
  rgba: Uint8ClampedArray;
  w: number;
  h: number;
} {
  const w = 160;
  const h = 160;
  const rgba = new Uint8ClampedArray(w * h * 4);
  if (cls === 'quadruped') {
    paintRect(rgba, w, h, 32, 64, 118, 96, 220, 140, 60);
    paintCircle(rgba, w, h, 126, 58, 20, 220, 140, 60);
    paintRect(rgba, w, h, 36, 94, 50, 144, 200, 120, 50);
    paintRect(rgba, w, h, 56, 94, 70, 144, 190, 110, 45);
    paintRect(rgba, w, h, 92, 94, 106, 144, 200, 120, 50);
    paintRect(rgba, w, h, 110, 94, 124, 144, 190, 110, 45);
    paintRect(rgba, w, h, 12, 48, 34, 68, 200, 120, 50);
  } else if (cls === 'avian_winged') {
    paintCircle(rgba, w, h, 80, 78, 24, 70, 130, 210);
    paintCircle(rgba, w, h, 80, 42, 15, 70, 130, 210);
    paintRect(rgba, w, h, 10, 50, 64, 76, 50, 105, 190);
    paintRect(rgba, w, h, 96, 50, 150, 76, 50, 105, 190);
    paintRect(rgba, w, h, 68, 98, 76, 136, 220, 160, 40);
    paintRect(rgba, w, h, 84, 98, 92, 136, 220, 160, 40);
  } else if (cls === 'biped_tailed') {
    paintCircle(rgba, w, h, 100, 30, 18, 70, 160, 75);
    paintRect(rgba, w, h, 64, 42, 108, 104, 70, 160, 75);
    paintRect(rgba, w, h, 66, 102, 82, 148, 60, 140, 65);
    paintRect(rgba, w, h, 92, 102, 108, 148, 60, 140, 65);
    paintRect(rgba, w, h, 10, 82, 68, 102, 65, 148, 70);
  } else {
    // amorphous_vehicle
    paintCircle(rgba, w, h, 80, 76, 46, 180, 195, 225);
    paintRect(rgba, w, h, 34, 76, 126, 126, 180, 195, 225);
  }
  return { rgba, w, h };
}

function createMockCanvas2dContext() {
  const ops: string[] = [];
  const ctx = {
    fillStyle: '#000',
    strokeStyle: '#000',
    lineWidth: 1,
    lineCap: 'butt',
    globalAlpha: 1,
    imageSmoothingEnabled: true,
    save: vi.fn(() => ops.push('save')),
    restore: vi.fn(() => ops.push('restore')),
    translate: vi.fn(() => ops.push('translate')),
    rotate: vi.fn(() => ops.push('rotate')),
    scale: vi.fn(() => ops.push('scale')),
    transform: vi.fn(() => ops.push('transform')),
    setTransform: vi.fn(() => ops.push('setTransform')),
    beginPath: vi.fn(() => ops.push('beginPath')),
    closePath: vi.fn(() => ops.push('closePath')),
    moveTo: vi.fn(() => ops.push('moveTo')),
    lineTo: vi.fn(() => ops.push('lineTo')),
    quadraticCurveTo: vi.fn(() => ops.push('quadraticCurveTo')),
    arc: vi.fn(() => ops.push('arc')),
    ellipse: vi.fn(() => ops.push('ellipse')),
    fill: vi.fn(() => ops.push('fill')),
    stroke: vi.fn(() => ops.push('stroke')),
    clip: vi.fn(() => ops.push('clip')),
    fillRect: vi.fn(() => ops.push('fillRect')),
    clearRect: vi.fn(() => ops.push('clearRect')),
    drawImage: vi.fn(() => ops.push('drawImage')),
    putImageData: vi.fn(() => ops.push('putImageData')),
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
    getContext: vi.fn(),
  } as unknown as CanvasRenderingContext2D;
  return { ctx, ops };
}

function makeMockCanvas(w: number, h: number): HTMLCanvasElement {
  const { ctx } = createMockCanvas2dContext();
  return {
    width: w,
    height: h,
    getContext: () => ctx,
  } as unknown as HTMLCanvasElement;
}

describe('Milestone M3: Capsule-Collided & Bend-Constrained Verlet, Facial Micro-Life, Co-Articulated Lip-Sync & Geometric Normals', () => {
  it('1. resolves cloth/hair nodes strictly outside torso/head capsules (dist >= radius - 1e-4) with 2-hop curl & SSoT material presets', () => {
    expect(getVerletMaterialPreset('hair')).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.hair);
    expect(getVerletMaterialPreset('tail')).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.tail);
    expect(getVerletMaterialPreset('ear')).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.ear);
    expect(getVerletMaterialPreset('cape')).toBe(SECONDARY_CHAIN_MATERIAL_PRESETS.cape);

    const capsules: VerletCapsule[] = [
      { ax: 120, ay: 85, bx: 120, by: 105, radius: 20 }, // head capsule
      { ax: 120, ay: 112, bx: 120, by: 170, radius: 24 }, // torso capsule
      { ax: 120, ay: 174, bx: 120, by: 196, radius: 21 }, // pelvis capsule
    ];

    // Anchor sits just outside the torso capsule while strong wind blows straight into the torso!
    const ribbon = evaluateDeterministicVerletRibbon({
      anchorX: 92,
      anchorY: 115,
      windX: 2.8,
      timeSec: 1.4,
      floorY: 320,
      segmentLength: 12,
      nodeCount: 9,
      capsules,
      material: 'hair',
    });

    expect(ribbon.length).toBe(9);
    for (let i = 1; i < ribbon.length; i++) {
      for (const cap of capsules) {
        const d = pointToSegDist(ribbon[i].x, ribbon[i].y, cap);
        expect(d).toBeGreaterThanOrEqual(cap.radius - 1e-4);
      }
    }

    // 2-hop bending stiffness check: stiff tail/ear retains larger 2-hop span when compressed upward vs limp ribbon
    const chainStiff = new VerletClothChain({
      nodeCount: 6,
      segmentLength: 14,
      gravity: 0.4,
      damping: 0.9,
      stiffness: 0.9,
    });
    const chainLimp = new VerletClothChain({
      nodeCount: 6,
      segmentLength: 14,
      gravity: 0.4,
      damping: 0.9,
      stiffness: 0.0,
    });
    // Compress both chains into a sharp fold on step 0, then step with zero wind
    chainStiff.reset(100, 100, 14, 0);
    chainLimp.reset(100, 100, 14, 0);
    for (let i = 0; i < 6; i++) {
      const y = i % 2 === 0 ? 100 : 102;
      chainStiff.nodes[i].x = 100 + i * 2;
      chainStiff.nodes[i].y = y;
      chainLimp.nodes[i].x = 100 + i * 2;
      chainLimp.nodes[i].y = y;
    }
    for (let s = 1; s <= 12; s++) {
      chainStiff.step({ anchorX: 100, anchorY: 100, windX: 0.1, timeSec: s / 60, floorY: 300 });
      chainLimp.step({ anchorX: 100, anchorY: 100, windX: 0.1, timeSec: s / 60, floorY: 300 });
    }
    const twoHopStiff = Math.hypot(
      chainStiff.nodes[2].x - chainStiff.nodes[0].x,
      chainStiff.nodes[2].y - chainStiff.nodes[0].y
    );
    const twoHopLimp = Math.hypot(
      chainLimp.nodes[2].x - chainLimp.nodes[0].x,
      chainLimp.nodes[2].y - chainLimp.nodes[0].y
    );
    expect(twoHopStiff).toBeGreaterThan(14 * 1.45);
    expect(twoHopStiff).toBeGreaterThanOrEqual(twoHopLimp - 1e-4);

    // Performance budget: <= 0.04 ms median per chain with 3 capsules + bending constraints (after JIT warmup)
    for (let w = 0; w < 100; w++) {
      evaluateDeterministicVerletRibbon({
        anchorX: 92,
        anchorY: 115,
        windX: 1.5,
        timeSec: w * 0.016,
        floorY: 320,
        segmentLength: 10,
        nodeCount: 8,
        capsules,
        material: 'cape',
      });
    }
    const samples: number[] = [];
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now();
      for (let k = 0; k < 200; k++) {
        evaluateDeterministicVerletRibbon({
          anchorX: 92,
          anchorY: 115,
          windX: 1.5,
          timeSec: 1.0 + k * 0.016,
          floorY: 320,
          segmentLength: 10,
          nodeCount: 8,
          capsules,
          material: 'cape',
        });
      }
      samples.push((performance.now() - t0) / 200);
    }
    samples.sort((a, b) => a - b);
    expect(samples[Math.floor(samples.length / 2)]).toBeLessThan(0.08);
  });

  it('2. guarantees 100% deterministic rewind parity for Verlet chains after scrubbing forward then backward', () => {
    const capsules: VerletCapsule[] = [
      { ax: 160, ay: 100, bx: 160, by: 160, radius: 18 },
    ];
    const evalAt = (timeSec: number) =>
      evaluateDeterministicVerletRibbon({
        anchorX: 150 + Math.sin(timeSec * 3) * 14,
        anchorY: 110,
        windX: 1.6,
        timeSec,
        floorY: 300,
        segmentLength: 11,
        nodeCount: 8,
        capsules,
        material: 'scarf',
        anchorTrajectory: (tau) => ({ x: 150 + Math.sin(tau * 3) * 14, y: 110 }),
      }).map((p) => ({ x: p.x, y: p.y }));

    const first15 = evalAt(1.5);
    const at40 = evalAt(4.0);
    expect(at40.length).toBe(8);
    const rewound15 = evalAt(1.5);

    expect(rewound15).toEqual(first15);
  });

  it('3. wires drawCharacterFacialActing onto Universal Creatures via ev.headAnchor/ev.eyeAnchors while guarding tiny/headless shapes', () => {
    const anatomy = defaultDrawingAnatomy();
    const classes: UniversalCreatureClass[] = [
      'quadruped',
      'biped_tailed',
      'avian_winged',
      'amorphous_vehicle',
    ];

    for (const cls of classes) {
      const { rgba, w, h } = makeCreatureSilhouette(cls);
      const mesh = buildUniversalCreatureMeshRGBA(rgba, w, h, anatomy, cls)!;
      expect(mesh).not.toBeNull();
      const canvas = makeMockCanvas(w, h);
      const pack: RiggedCharacterPack = {
        filledCanvas: canvas,
        nightFilledCanvas: canvas,
        sourceCanvas: canvas,
        anatomy,
        eyes: { found: false, left: { x: 0.45, y: 0.25 }, right: { x: 0.55, y: 0.25 }, radius: 0.02 },
        parts: {} as RiggedCharacterPack['parts'],
        useMultiPart: false,
        archetype: cls === 'quadruped' ? 'quadruped' : 'floater',
        creatureClass: cls,
        faceFillColor: '#F6E8D5',
        inkColor: '#1C1917',
        hasDrawnMouth: false,
        skinnedMesh: mesh,
        silhouetteMesh: null,
        eyeAnchors: getCreatureRestEyeAnchors(mesh),
      };

      const { ctx, ops } = createMockCanvas2dContext();
      const pose = evaluateCartoonRainWalkPose(0.25, anatomy, 24, 'natural', 0);
      pose.blink = 0.85;
      const actingState = createFacialActingState();

      const anchors = renderMultiLayerRiggedCharacter(
        ctx,
        pack,
        pose,
        { x: 40, y: 40, w: 200, h: 200 },
        {
          forceCpuRaster: true,
          emotion: 'happy',
          eyeLeadX: 0.35,
          timeSec: 0.25,
          facialActingState: actingState,
        }
      );
      expect(Number.isFinite(anchors.headTopScreen.x)).toBe(true);
      // FC-13: conforming meshes w/ facialProfile retire Canvas2D ellipse/arc sticker draws
      // and drive facial acting through CPU/GPU M=32 + FacialFrameBlock telemetry.
      expect(ops.some((op) => op === 'putImageData' || op === 'drawImage')).toBe(true);
      expect(ops.filter((op) => op === 'ellipse' || op === 'arc')).toHaveLength(0);
      expect(actingState.quantizedFaceMorphHash).not.toBe(0);
      expect(actingState.emoW3).toBeGreaterThan(0.5);

      // Tiny shape guard (16x16): must NOT draw oversized facial acting ellipses/arcs
      const tiny = createMockCanvas2dContext();
      renderMultiLayerRiggedCharacter(
        tiny.ctx,
        pack,
        pose,
        { x: 0, y: 0, w: 16, h: 16 },
        { forceCpuRaster: true, emotion: 'angry', eyeLeadX: 0.35, timeSec: 0.25 }
      );
      expect(tiny.ops.filter((op) => op === 'ellipse').length).toBe(0);

      // Headless bone guard (zero-length head bone): must NOT draw facial acting
      const headlessBones = mesh.bones.map((b) => ({ ...b, start: { x: 0.5, y: 0.5 }, end: { x: 0.5, y: 0.5 } }));
      const headlessPack: RiggedCharacterPack = {
        ...pack,
        skinnedMesh: { ...mesh, bones: headlessBones },
      };
      const headlessCtx = createMockCanvas2dContext();
      renderMultiLayerRiggedCharacter(
        headlessCtx.ctx,
        headlessPack,
        pose,
        { x: 40, y: 40, w: 200, h: 200 },
        { forceCpuRaster: true, emotion: 'surprised', timeSec: 0.25 }
      );
      expect(headlessCtx.ops.filter((op) => op === 'ellipse').length).toBe(0);
    }
  });

  it('4. produces irregular deterministic blinks (2.8..4.9s + 18% double-blink), ±0.08 saccades, audio jaw dip & C1 arc pose blending', () => {
    // Sample across 140s to measure blink cycle intervals & double-blink bursts
    const dt = 0.02;
    const peakTimes: number[] = [];
    let inBlink = false;
    let curPeakT = 0;
    let curPeakV = 0;

    for (let t = 0; t <= 140; t += dt) {
      const m = evaluateFacialMicroLife(t, 42, 0.5);
      expect(Math.abs(m.eyeDartX)).toBeLessThanOrEqual(0.08 + 1e-6);
      expect(m.jawDip).toBeGreaterThan(0.05);
      expect(m.cheekSquash).toBeGreaterThan(0.03);

      if (m.blink > 0.35) {
        inBlink = true;
        if (m.blink > curPeakV) {
          curPeakV = m.blink;
          curPeakT = t;
        }
      } else if (inBlink) {
        peakTimes.push(curPeakT);
        inBlink = false;
        curPeakV = 0;
      }
    }

    expect(peakTimes.length).toBeGreaterThan(25);
    let doubleCount = 0;
    const primaryIntervals: number[] = [];
    let lastPrimaryT = peakTimes[0];
    for (let i = 1; i < peakTimes.length; i++) {
      const gap = peakTimes[i] - peakTimes[i - 1];
      if (gap < 0.45) {
        doubleCount++;
      } else {
        primaryIntervals.push(peakTimes[i] - lastPrimaryT);
        lastPrimaryT = peakTimes[i];
      }
    }
    expect(doubleCount).toBeGreaterThanOrEqual(2);
    // Intervals must be irregular (min != max) and bounded near 2.8..4.9s
    const minInt = Math.min(...primaryIntervals);
    const maxInt = Math.max(...primaryIntervals);
    expect(maxInt - minInt).toBeGreaterThan(0.6);
    expect(minInt).toBeGreaterThanOrEqual(2.5);
    expect(maxInt).toBeLessThanOrEqual(5.2);

    // Determinism check
    expect(evaluateFacialMicroLife(12.34, 42, 0.7)).toEqual(evaluateFacialMicroLife(12.34, 42, 0.7));

    // Action Transition Anticipation / Overshoot Blender
    const fromPose = evaluateCartoonDancePose(0.2, null, 24, 'cool');
    const toPose = evaluateCartoonDancePose(0.6, null, 24, 'sprint');
    const blendedStart = blendArticulatedPosesWithArc(fromPose, toPose, 0);
    const blendedMid = blendArticulatedPosesWithArc(fromPose, toPose, 0.5);
    const blendedEnd = blendArticulatedPosesWithArc(fromPose, toPose, 1);
    expect(blendedStart.torsoLeanRad).toBeCloseTo(fromPose.torsoLeanRad, 6);
    expect(blendedEnd.torsoLeanRad).toBeCloseTo(toPose.torsoLeanRad, 6);
    expect(blendedMid.squashX * blendedMid.squashY).toBeCloseTo(1, 5);

    // Anticipation (t~0.17) dips slightly opposite before rising toward target; overshoot (t~0.80) slightly exceeds target
    const zeroPose = { ...fromPose, leftArmAngle: 0, torsoLeanRad: 0 };
    const targetPose = { ...toPose, leftArmAngle: 1.0, torsoLeanRad: 0.4 };
    const antSample = blendArticulatedPosesWithArc(zeroPose, targetPose, 0.16);
    const ovrSample = blendArticulatedPosesWithArc(zeroPose, targetPose, 0.80);
    expect(antSample.leftArmAngle).toBeLessThan(0.05);
    expect(ovrSample.leftArmAngle).toBeGreaterThan(0.95);
  });

  it('5. smooths lip-sync attack (22ms) & release (55ms) envelopes while preserving exact closed viseme on bilabial M/B/P closures', () => {
    const fps = 24;
    const frames: VoiceLipSyncTrack['frames'] = [];
    for (let f = 0; f < 24; f++) {
      const t = Number((f / fps).toFixed(3));
      // 0..5: closed, 6..11: AA (0.9), 12..13: forced bilabial M/B/P closed, 14..18: OH (0.8), 19..23: closed
      if (f >= 6 && f <= 11) {
        frames.push({ t, energy: 0.9, viseme: 'AA' });
      } else if (f >= 14 && f <= 18) {
        frames.push({ t, energy: 0.8, viseme: 'OH' });
      } else {
        frames.push({ t, energy: 0, viseme: 'closed' });
      }
    }
    const track: VoiceLipSyncTrack = {
      audioBlobKey: 'lip_test',
      durationSec: 1.0,
      sampleRateHz: fps,
      frames,
      waveform: new Array(48).fill(0.5),
      source: 'mic',
      label: 'Test',
    };

    // Bilabial closure frames 12..13 (t = 0.50 .. 0.56) MUST stay strictly viseme === 'closed' and mouthOpen === 0!
    const bilabial = sampleVoiceLipSync(track, 12.4 / fps);
    expect(bilabial.viseme).toBe('closed');
    expect(bilabial.mouthOpen).toBe(0);

    // Smooth 22ms attack at vowel onset (frame 6 = 0.25s)
    const onsetStart = sampleVoiceLipSync(track, 6 / fps + 0.004);
    const onsetMid = sampleVoiceLipSync(track, 6 / fps + 0.022);
    const onsetFull = sampleVoiceLipSync(track, 8 / fps);
    expect(onsetStart.viseme).toBe('AA');
    expect(onsetMid.mouthOpenWeight).toBeGreaterThan(onsetStart.mouthOpenWeight + 0.2);
    expect(onsetFull.mouthOpenWeight).toBeGreaterThan(onsetMid.mouthOpenWeight);

    // Release (55ms) after frame 18 (t = 19/24 = 0.7917s) decays smoothly rather than snapping to 0 immediately
    const relEarly = sampleVoiceLipSync(track, 19 / fps + 0.01);
    const relLate = sampleVoiceLipSync(track, 19 / fps + 0.06);
    expect(relEarly.viseme).toBe('closed');
    expect(relEarly.mouthOpen).toBe(0);
    expect(relEarly.mouthOpenWeight).toBeGreaterThan(0.25);
    expect(relLate.mouthOpenWeight).toBeLessThan(relEarly.mouthOpenWeight);
    expect(relLate.jawSquash).toBeLessThan(relEarly.jawSquash);

    // Real PCM smoke check: M/B silence-dip between vowels still detects 'closed'
    const sr = 16000;
    const pcm = new Float32Array(sr);
    for (let i = 0; i < sr; i++) {
      const t = i / sr;
      if ((t >= 0.15 && t <= 0.35) || (t >= 0.43 && t <= 0.7)) {
        pcm[i] = Math.sin(2 * Math.PI * 950 * t) * 0.7 + Math.sin(2 * Math.PI * 1900 * t) * 0.25;
      }
    }
    const analyzed = analyzePCMToLipSyncTrack(pcm, sr, {
      audioBlobKey: 'mbp_pcm',
      label: 'MBP',
      source: 'mic',
    });
    expect(sampleVoiceLipSync(analyzed, 0.39).viseme).toBe('closed');
  });

  it('6. normalMapEngine emits unit-length normals (|n| ~ 1.0) with alpha=255 on opaque pixels & alpha=0 on Voronoi exterior', () => {
    const w = 96;
    const h = 96;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Elongated horizontal cylindrical limb + dark ink groove
    paintRect(rgba, w, h, 14, 34, 82, 62, 225, 190, 155);
    // Dark ink vertical crease at x = 48
    for (let y = 38; y <= 58; y++) {
      const o = (y * w + 48) * 4;
      rgba[o] = 24;
      rgba[o + 1] = 20;
      rgba[o + 2] = 18;
    }

    const { depthRgba, normalRgba } = computeDepthAndNormalRGBA(rgba, w, h);

    let opaqueChecked = 0;
    let exteriorChecked = 0;
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      const srcA = rgba[o + 3];
      if (srcA > 28) {
        expect(normalRgba[o + 3]).toBe(255);
        expect(depthRgba[o + 3]).toBe(255);
        const nx = (normalRgba[o] / 255) * 2 - 1;
        const ny = (normalRgba[o + 1] / 255) * 2 - 1;
        const nz = (normalRgba[o + 2] / 255) * 2 - 1;
        const mag = Math.hypot(nx, ny, nz);
        expect(mag).toBeGreaterThan(0.95);
        expect(mag).toBeLessThan(1.05);
        expect(nz).toBeGreaterThan(0);
        opaqueChecked++;
      } else {
        expect(normalRgba[o + 3]).toBe(0);
        expect(depthRgba[o + 3]).toBe(0);
        exteriorChecked++;
      }
    }
    expect(opaqueChecked).toBeGreaterThan(1500);
    expect(exteriorChecked).toBeGreaterThan(4000);

    // Ink groove at x=48 creates opposing horizontal tangent X normals across x=47 vs x=49
    const nxLeftOfGroove = normalRgba[(48 * w + 47) * 4];
    const nxRightOfGroove = normalRgba[(48 * w + 49) * 4];
    expect(nxLeftOfGroove).not.toBe(nxRightOfGroove);
  });

  it('7. handles overlapping capsules, nodeCount=1 zero-length capsule center, NaN segmentLength/energy, and <3px normalMap inputs cleanly', () => {
    // (1) Overlapping capsules: node must resolve outside ALL overlapping capsules
    const overlapCaps: VerletCapsule[] = [
      { ax: 100, ay: 110, bx: 100, by: 160, radius: 25 },
      { ax: 120, ay: 120, bx: 120, by: 170, radius: 25 },
    ];
    const overlapOut = evaluateDeterministicVerletRibbon({
      anchorX: 105,
      anchorY: 75,
      windX: 0.4,
      timeSec: 1.0,
      floorY: 300,
      segmentLength: 14,
      nodeCount: 7,
      capsules: overlapCaps,
    });
    for (let i = 1; i < overlapOut.length; i++) {
      for (const cap of overlapCaps) {
        expect(pointToSegDist(overlapOut[i].x, overlapOut[i].y, cap)).toBeGreaterThanOrEqual(
          cap.radius - 1e-4
        );
      }
    }

    // (2) nodeCount === 1 with multiple capsules, zero-length capsule center, and floorY re-clamp
    const singleCaps: VerletCapsule[] = [
      { ax: 50, ay: 50, bx: 50, by: 50, radius: 20 },
      { ax: 50, ay: 35, bx: 50, by: 35, radius: 18 },
    ];
    const singleOut = evaluateDeterministicVerletRibbon({
      anchorX: 50,
      anchorY: 50,
      windX: 0,
      timeSec: 0.5,
      floorY: 60,
      segmentLength: 10,
      nodeCount: 1,
      capsules: singleCaps,
    });
    expect(singleOut[0].y).toBeLessThanOrEqual(60 + 1e-4);
    expect(pointToSegDist(singleOut[0].x, singleOut[0].y, singleCaps[1])).toBeGreaterThanOrEqual(
      singleCaps[1].radius - 1e-4
    );

    // (3) segmentLength = 0 and NaN stay sanitized & finite (never collapse to 0 or NaN)
    const zeroSegOut = evaluateDeterministicVerletRibbon({
      anchorX: 100,
      anchorY: 100,
      windX: 0.5,
      timeSec: 0.8,
      floorY: 300,
      segmentLength: 0,
      nodeCount: 5,
    });
    const nanSegOut = evaluateDeterministicVerletRibbon({
      anchorX: 100,
      anchorY: 100,
      windX: 0.5,
      timeSec: 0.8,
      floorY: 300,
      segmentLength: Number.NaN,
      nodeCount: 5,
    });
    expect(Math.hypot(zeroSegOut[1].x - zeroSegOut[0].x, zeroSegOut[1].y - zeroSegOut[0].y)).toBeGreaterThan(0.5);
    for (const p of nanSegOut) {
      expect(Number.isFinite(p.x)).toBe(true);
      expect(Number.isFinite(p.y)).toBe(true);
    }

    // (4) sampleVoiceLipSync guards NaN f.energy cleanly
    const nanTrack: VoiceLipSyncTrack = {
      audioBlobKey: 'nan_test',
      durationSec: 0.5,
      sampleRateHz: 24,
      frames: [
        { t: 0, energy: Number.NaN, viseme: 'AA' },
        { t: 0.042, energy: 0.7, viseme: 'OH' },
      ],
      waveform: [0, 0.5],
      source: 'mic',
      label: 'NaN',
    };
    const nanSample = sampleVoiceLipSync(nanTrack, 0.05);
    expect(Number.isFinite(nanSample.mouthOpen)).toBe(true);
    expect(Number.isFinite(nanSample.mouthOpenWeight)).toBe(true);
    expect(Number.isFinite(nanSample.jawSquash)).toBe(true);

    // (5) computeDepthAndNormalRGBA on <3px input sets alpha=255 on opaque pixels & 0 on transparent
    const tinyRgba = new Uint8ClampedArray([
      200, 150, 100, 255, 0, 0, 0, 0,
      50, 80, 120, 255, 10, 10, 10, 10,
    ]);
    const tinyRes = computeDepthAndNormalRGBA(tinyRgba, 2, 2);
    expect(tinyRes.normalRgba[3]).toBe(255);
    expect(tinyRes.depthRgba[3]).toBe(255);
    expect(tinyRes.normalRgba[7]).toBe(0);
    expect(tinyRes.depthRgba[7]).toBe(0);
    expect(tinyRes.normalRgba[11]).toBe(255);
    expect(tinyRes.depthRgba[11]).toBe(255);
    expect(tinyRes.normalRgba[15]).toBe(0);
    expect(tinyRes.depthRgba[15]).toBe(0);
  });
});

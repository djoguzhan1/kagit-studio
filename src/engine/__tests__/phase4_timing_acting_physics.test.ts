import { describe, expect, it } from 'vitest';
import type {
  BeatEvent,
  FilmActor,
  FilmProjectGraph,
  FilmShot,
  FilmWorldConfig,
  SceneColliderSpec,
  TimingCurveId,
} from '../../types/film';
import {
  analyzeDrawingAnatomyFromPixels,
  type ArticulatedCartoonPose,
} from '../cartoonMotionEngine';
import { buildConformingSkinnedMeshRGBA } from '../conformingMeshEngine';
import {
  evaluateConformingSkinnedMesh,
  type EvaluatedSkinnedPose,
} from '../dualQuatSkinning';
import { SQUASH_SPEC } from '../renderParitySpec';
import {
  applyTimingCurveSpacing,
  blendCrossShotContinuityInPlace,
  computeSteppedPoseCacheKey,
  evaluateFivePhaseTimingEnvelope,
  evaluateOverlapChainScrubDeterministic,
  evaluateQuadrupedBeatCycle,
  resolveShotCadenceAndTime,
} from '../timingRhythmEngine';
import {
  CREATURE_SOCKET_BONE_MAP,
  NON_HUMANOID_GESTURE_MAP,
  NON_HUMANOID_STANCE_MAP,
  evaluateNonHumanoidActingDeltas,
} from '../nonHumanoidActingMap';
import {
  evaluateActingChoreography,
  evaluateFacialCueEvent,
  evaluatePolarShoulderArcTarget,
  extractDialogueGestureCues,
} from '../actingChoreographyEngine';
import {
  BUILTIN_PROP_CATALOG,
  evaluatePropWorldState,
  evaluateUmbrellaXpbdWindRig,
  getPropDefinition,
  isSocketReserved,
  registerExtractedProp,
} from '../propInteractionEngine';
import {
  DELTA_ACTOR_HYST,
  DELTA_LIMB_HYST,
  buildGlobalDepthBuckets,
  computeHeightAwareEyeLine,
  solveMultiActorCapsulesAndContacts,
  sortDepthBucketsGlobal,
  type ActorCapsuleState,
} from '../multiActorInteractionEngine';
import {
  FOOT_DECAL_KIND_DUST_PUFF,
  FOOT_DECAL_KIND_PUDDLE_RIPPLE,
  FOOT_DECAL_KIND_SKID_STREAK,
  FOOT_DECAL_MAX_SLOTS,
  FOOT_DECAL_STRIDE_FLOATS,
  buildTerrainField25D,
  computeBilateralGroundCompensation,
  createFootDecalRingBuffer,
  evaluateSceneColliderInteraction,
  groundHeightAt,
  isPointInPuddleMask,
  reconstructActiveDecalsAtTime,
  resolveGroundSurfaceAt,
  sampleWindGustField,
} from '../environmentPhysicsEngine';
import {
  computeVelocitySmearEnvelope,
  shouldResetPrevBoneBlock,
} from '../webglSkinnedRenderer';
import {
  compileDirectorPromptToFilmGraph,
  DIRECTOR_PRESETS,
  evaluateCharacterPose25D,
  extractSceneBoundaryState,
  prepare25DActorPassData,
  render25DFilmFrame,
  sampleMotionPath,
} from '../film25dEngine';

function fillRectRgba(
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
): void {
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

function makeConformingHeroRgba(w = 200, h = 240): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  // Head
  fillRectRgba(rgba, w, 78, 12, 122, 64, 248, 224, 200);
  // Torso
  fillRectRgba(rgba, w, 66, 64, 134, 142, 72, 118, 182);
  // Arms with shoulder bridge
  fillRectRgba(rgba, w, 38, 66, 66, 82, 72, 118, 182);
  fillRectRgba(rgba, w, 36, 82, 58, 146, 214, 92, 64);
  fillRectRgba(rgba, w, 134, 66, 162, 82, 72, 118, 182);
  fillRectRgba(rgba, w, 142, 82, 164, 146, 214, 92, 64);
  // Legs + shoes
  fillRectRgba(rgba, w, 72, 142, 96, 214, 52, 56, 72);
  fillRectRgba(rgba, w, 104, 142, 128, 214, 52, 56, 72);
  fillRectRgba(rgba, w, 68, 214, 102, 232, 168, 98, 44);
  fillRectRgba(rgba, w, 100, 214, 136, 232, 168, 98, 44);
  return rgba;
}

function makeArtPose(
  overrides: Partial<ArticulatedCartoonPose> = {}
): ArticulatedCartoonPose {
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

function makeTestShot(overrides: Partial<FilmShot> = {}): FilmShot {
  const baseGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
  return {
    ...baseGraph.shots[0],
    id: 'shot-faz4-test',
    durationSec: 2.0,
    timingMode: 'on2s-12fps',
    action: 'idle-breathe',
    emotion: 'neutral',
    prop: 'none',
    headAngleX: 0,
    lookAt: null,
    dialogue: '',
    motionPath: [
      { x: 0.35, y: 0.8 },
      { x: 0.35, y: 0.8 },
    ],
    ...overrides,
  };
}

function makeTestWorld(overrides: Partial<FilmWorldConfig> = {}): FilmWorldConfig {
  return {
    setId: 'golden-hill',
    timeOfDay: 'day',
    customBgBlobKey: null,
    horizonY: 0.58,
    weather: 'none',
    weatherIntensity: 0,
    windStrength: 0.25,
    klausLighting: true,
    cinemaGrade: false,
    lightAngleDeg: 35,
    harmonizeToStyleDna: false,
    ...overrides,
  };
}

describe('Faz 4 — Timing, Acting Choreography, Dual-Quat Limits, Physics & Upgrade 2', () => {
  describe('FA-01 — Timing Kernel, Cache Key & K22 Zero-Skate', () => {
    it('enforces monotonic Phase 2 H_imp (0.000 backward dip) and monotonic C^1 spacing curves', () => {
      const curves: TimingCurveId[] = [
        'linear',
        'ease-in-out',
        'snap-out',
        'overshoot-settle',
        'linear-impact',
        'slow-in-slow-out',
      ];
      for (const curve of curves) {
        expect(applyTimingCurveSpacing(0, curve)).toBe(0);
        expect(applyTimingCurveSpacing(1, curve)).toBe(1);
        let prev = -Infinity;
        for (let i = 0; i <= 100; i++) {
          const val = applyTimingCurveSpacing(i / 100, curve);
          expect(val).toBeGreaterThanOrEqual(prev - 1e-12);
          prev = val;
        }
      }

      // Shock take with T_imp = 0.26, T_ov = 0.04167, r_ov = 0.55, entrySlopeM0 = 0.35
      const tAnt = 2 / 24;
      const tImp = 0.26;
      let prevU = -Infinity;
      let minDeltaU = Infinity;
      for (let dt = tAnt; dt <= tAnt + tImp + 1e-9; dt += 0.001) {
        const sample = evaluateFivePhaseTimingEnvelope({
          localSec: dt,
          startSec: 0,
          endSec: 1.5,
          action: 'shock_take',
          curve: 'snap-out',
          anticipationSec: tAnt,
          impulseSec: tImp,
          overshootSec: 0.04167,
          overshootRatio: 0.55,
          entrySlopeM0: 0.35,
        });
        if (prevU > -Infinity) {
          const d = sample.u - prevU;
          if (d < minDeltaU) minDeltaU = d;
        }
        prevU = sample.u;
      }
      expect(minDeltaU).toBeGreaterThanOrEqual(0);
    });

    it('enforces overdamped zeta = 1.6 slow-pole <= 1.2% residual at p4 = 0.85 and u(T4) === 1.000', () => {
      const tAnt = 0.05;
      const tImp = 0.15;
      const tOv = 0.10;
      const tSettle = 0.30;
      const rOv = 0.4;
      // Verify tOv is already >= minTOv = (2*0.4*0.15)/(2.85*1.12) = 0.0376s
      const t3 = tAnt + tImp + tOv;
      const sampleAt85 = evaluateFivePhaseTimingEnvelope({
        localSec: t3 + 0.85 * tSettle,
        startSec: 0,
        endSec: 1.5,
        action: 'impulse',
        curve: 'ease-in-out',
        anticipationSec: tAnt,
        impulseSec: tImp,
        overshootSec: tOv,
        settleSec: tSettle,
        overshootRatio: rOv,
        dampingZeta: 1.6,
      });
      const residualAbs = Math.abs(sampleAt85.u - 1);
      expect(residualAbs).toBeLessThanOrEqual(0.012);

      const sampleAtT4 = evaluateFivePhaseTimingEnvelope({
        localSec: t3 + tSettle,
        startSec: 0,
        endSec: 1.5,
        action: 'impulse',
        curve: 'ease-in-out',
        anticipationSec: tAnt,
        impulseSec: tImp,
        overshootSec: tOv,
        settleSec: tSettle,
        overshootRatio: rOv,
        dampingZeta: 1.6,
      });
      expect(sampleAtT4.u).toBe(1);
      expect(sampleAtT4.phase).toBe(5);
    });

    it('produces zero cache-key collisions via computeSteppedPoseCacheKey', () => {
      expect(computeSteppedPoseCacheKey(4, 0.1667)).not.toBe(
        computeSteppedPoseCacheKey(4, 0.191)
      );

      const keys = new Set<number>();
      for (let idx = 0; idx < 48; idx++) {
        const t12 = idx / 12;
        const k1 = computeSteppedPoseCacheKey(idx, t12);
        const k2 = computeSteppedPoseCacheKey(idx, t12 + 0.005);
        expect(k1).not.toBe(k2);
        expect(keys.has(k1)).toBe(false);
        keys.add(k1);
      }
    });

    it('freezes sine/saccade drift under deadpan dead-freeze (stillnessMask=0) and emits non-zero 24Hz moving-hold tremor', () => {
      const deadShot = makeTestShot({
        snapHoldMode: 'dead-freeze',
        action: 'idle-breathe',
        headAngleX: 0,
        lookAt: null,
        beatEvents: [
          {
            id: 'dead-beat',
            actorId: 'hero',
            startSec: 0,
            endSec: 1.2,
            timingSpec: {
              action: 'stop',
              curve: 'linear',
              steppedFps: 12,
              snapHoldMode: 'dead-freeze',
              stillnessMask: 0,
            },
            faceCue: { gazeLockMode: 'target-locked' },
          },
        ],
      });

      for (let k = 0; k <= 19; k++) {
        const pose = evaluateCharacterPose25D(deadShot, k / 24, 0.58);
        expect(pose.stillnessMask).toBe(0);
        expect(pose.headTiltRad).toBe(0);
        expect(pose.squashY - 1).toBe(0);
        expect(pose.eyeLeadX).toBe(0);
      }

      // Moving-hold across 6 consecutive 24 Hz frames on shock_take
      const t3 = 2 / 24 + 1 / 24 + 1 / 24;
      const tremors: number[] = [];
      for (let k = 0; k < 6; k++) {
        const localSec = t3 + k / 24 + 0.0005;
        const env = evaluateFivePhaseTimingEnvelope({
          localSec,
          startSec: 0,
          endSec: 1.2,
          action: 'shock_take',
          curve: 'snap-out',
          snapHoldMode: 'moving-hold',
        });
        expect(env.inSnapHold).toBe(true);
        expect(Math.abs(env.movingHoldTremorPx)).toBeGreaterThan(0.1);
        tremors.push(env.movingHoldTremorPx);
      }
      expect(tremors).toHaveLength(6);
      expect(tremors.some((v) => v > 0)).toBe(true);
      expect(tremors.some((v) => v < 0)).toBe(true);
    });

    it('keeps sampleMotionPath velocity 0 at t=0 and t=1 under easeInOut and avoids happy walk bounce', () => {
      const path = [
        { x: 0.2, y: 0.8 },
        { x: 0.8, y: 0.78 },
      ];
      const s0 = sampleMotionPath(path, 0, 'easeInOut');
      const s1 = sampleMotionPath(path, 1, 'easeInOut');
      const sMid = sampleMotionPath(path, 0.5, 'easeInOut');
      expect(Math.abs(s0.vx)).toBe(0);
      expect(Math.abs(s0.vy)).toBe(0);
      expect(Math.abs(s1.vx)).toBe(0);
      expect(Math.abs(s1.vy)).toBe(0);
      expect(sMid.vx).toBeGreaterThan(0);

      // Happy emotion preserves ground contact (no extra verticalLiftNorm hop on idle-breathe or walk-hero)
      const idleHappy = makeTestShot({ action: 'idle-breathe', emotion: 'happy' });
      const idleNeutral = makeTestShot({ action: 'idle-breathe', emotion: 'neutral' });
      for (let t = 0; t <= 1.2; t += 0.1) {
        const pH = evaluateCharacterPose25D(idleHappy, t, 0.58);
        const pN = evaluateCharacterPose25D(idleNeutral, t, 0.58);
        expect(pH.verticalLiftNorm).toBe(0);
        expect(pH.headTiltRad).toBeLessThan(pN.headTiltRad);
      }

      const walkHappy = makeTestShot({
        action: 'walk-hero',
        emotion: 'happy',
        motionPath: [
          { x: 0.2, y: 0.8 },
          { x: 0.7, y: 0.8 },
        ],
      });
      // Confirm happy walk has grounded contact when one foot is in stance
      const pWalk = evaluateCharacterPose25D(walkHappy, 0.5, 0.58);
      expect(Math.min(pWalk.leftFootLift, pWalk.rightFootLift)).toBe(0);
    });

    it('enforces K22 0.00 px/hold foot-skate under walk-hero on on2s-12fps and on3s-8fps', () => {
      const rgba = makeConformingHeroRgba(200, 240);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, 200, 240);
      const mesh = buildConformingSkinnedMeshRGBA(rgba, 200, 240, anatomy)!;
      expect(mesh).not.toBeNull();

      for (const timingMode of ['on2s-12fps', 'on3s-8fps'] as const) {
        const fps = timingMode === 'on2s-12fps' ? 12 : 8;
        const shot = makeTestShot({
          timingMode,
          action: 'walk-hero',
          durationSec: 2.0,
          motionPath: [
            { x: 0.15, y: 0.8 },
            { x: 0.65, y: 0.8 },
          ],
          motionPathProfile: 'linear',
        });

        for (let interval = 1; interval < 6; interval++) {
          const tBase = interval / fps;
          const samplesInHold = [tBase + 0.001, tBase + 0.02, tBase + 1 / fps - 0.002];
          let prevGroundXPx: number | null = null;
          let prevSoleXPx: number | null = null;

          for (const tSec of samplesInHold) {
            const pose = evaluateCharacterPose25D(shot, tSec, 0.58);
            const groundXPx = pose.groundX * 1280;
            const bounds = { x: groundXPx - 100, y: pose.groundY * 720 - 240, w: 200, h: 240 };
            const ev = evaluateConformingSkinnedMesh(
              mesh,
              anatomy,
              makeArtPose({
                squashY: pose.squashY,
                squashX: pose.squashX,
                torsoLeanRad: pose.bodyLeanRad,
                leftLegStride: pose.leftLegPhase,
                rightLegStride: pose.rightLegPhase,
                leftFootLift: pose.leftFootLift,
                rightFootLift: pose.rightFootLift,
                facing: pose.facing,
              }),
              bounds
            );
            const plantedX =
              pose.leftFootLift <= pose.rightFootLift
                ? ev.anchors.footLeftScreen.x
                : ev.anchors.footRightScreen.x;

            if (prevGroundXPx !== null && prevSoleXPx !== null) {
              expect(Math.abs(groundXPx - prevGroundXPx)).toBe(0);
              expect(Math.abs(plantedX - prevSoleXPx)).toBe(0);
            }
            prevGroundXPx = groundXPx;
            prevSoleXPx = plantedX;
          }
        }
      }
    });
  });

  describe('FA-02 & FA-03 — dualQuatSkinning Limits, FR-04, OverlapChainSolver & PrevBoneBlock', () => {
    it('enforces SQUASH_SPEC [0.65, 1.45], volume preservation det=1, and FR-04 Bone 2 scale (1,1)', () => {
      const rgba = makeConformingHeroRgba(200, 240);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, 200, 240);
      const mesh = buildConformingSkinnedMeshRGBA(rgba, 200, 240, anatomy)!;
      // Ensure conforming facial mesh flags trigger FR-04 Bone 2 protection
      const facialMesh = { ...mesh, headVertexCount: 32 };
      const bounds = { x: 100, y: 100, w: 200, h: 240 };

      for (const targetSqY of [0.5, 0.65, 1.45, 1.8]) {
        const ev = evaluateConformingSkinnedMesh(
          facialMesh,
          anatomy,
          makeArtPose({ squashY: targetSqY, squashX: 1 / targetSqY }),
          bounds,
          null,
          undefined,
          false,
          undefined,
          { squashLimits: [SQUASH_SPEC.MIN_Y, SQUASH_SPEC.MAX_Y], squashVolumeExp: 1.0 }
        );

        // Spine Bone 0 determinant === 1 when squashVolumeExp === 1.0
        const b0 = ev.gpuBones[0];
        const det0 = b0.m00 * b0.m11 - b0.m01 * b0.m10;
        expect(det0).toBeCloseTo(1.0, 4);

        // Bone 2 (head) strictly preserves (1, 1) scale on conforming facial meshes (FR-04)
        const b2 = ev.gpuBones[2];
        const sx2 = Math.hypot(b2.m00, b2.m10);
        const sy2 = Math.hypot(b2.m01, b2.m11);
        expect(sx2).toBeCloseTo(1.0, 6);
        expect(sy2).toBeCloseTo(1.0, 6);
      }

      // evaluateCharacterPose25D preserves studio.test.ts:602 squashX * squashY === 1 invariant
      const shot = makeTestShot({ action: 'jump-joy', durationSec: 2.0 });
      const p = evaluateCharacterPose25D(shot, 1.0, 0.58);
      expect(p.squashY).toBeGreaterThanOrEqual(SQUASH_SPEC.MIN_Y);
      expect(p.squashY).toBeLessThanOrEqual(SQUASH_SPEC.MAX_Y);
      expect(p.squashX * p.squashY).toBeCloseTo(1, 5);
    });

    it('resets PrevBoneBlock and zeroes u_smearEnv on inHitStop || inSnapHold and decays eStep across 33.4ms', () => {
      const baseInput = {
        actorId: 'hero',
        shotId: 'shot-1',
        hasMirror: false,
        dtSec: 1 / 60,
        pelvisDeltaPx: 4,
        actorDiagPx: 300,
        inHitStop: false,
        inSnapHold: false,
        prevActorId: 'hero',
        prevShotId: 'shot-1',
        prevHasMirror: false,
      };

      expect(shouldResetPrevBoneBlock({ ...baseInput, inHitStop: true })).toBe(true);
      expect(shouldResetPrevBoneBlock({ ...baseInput, inSnapHold: true })).toBe(true);

      const hitEnv = computeVelocitySmearEnvelope({
        ...baseInput,
        inHitStop: true,
        stepAgeMs: 0,
        dashEnv: 1.0,
      });
      expect(hitEnv.resetPrevBoneBlock).toBe(true);
      expect(hitEnv.smearEnv).toBe(0);

      const holdEnv = computeVelocitySmearEnvelope({
        ...baseInput,
        inSnapHold: true,
        stepAgeMs: 8,
        dashEnv: 0.9,
      });
      expect(holdEnv.resetPrevBoneBlock).toBe(true);
      expect(holdEnv.smearEnv).toBe(0);

      // 60 Hz frames across an 83.33ms (12 Hz) hold interval:
      // frames 0, 1 (<33.4ms) decay linearly; frames 2..5 (>=33.4ms) are strictly 0
      const f0 = computeVelocitySmearEnvelope({ ...baseInput, stepAgeMs: 0 });
      const f1 = computeVelocitySmearEnvelope({ ...baseInput, stepAgeMs: 16.7 });
      const f3 = computeVelocitySmearEnvelope({ ...baseInput, stepAgeMs: 50.0 });
      const f4 = computeVelocitySmearEnvelope({ ...baseInput, stepAgeMs: 66.7 });
      const f5 = computeVelocitySmearEnvelope({ ...baseInput, stepAgeMs: 83.3 });
      expect(f0.eStep).toBeCloseTo(1.0, 3);
      expect(f1.eStep).toBeCloseTo(0.5, 2);
      expect(f3.eStep).toBe(0);
      expect(f4.eStep).toBe(0);
      expect(f5.eStep).toBe(0);
    });

    it('OverlapChainSolver cold evaluation at t = 2.50s is bit-deterministic (< 1e-6)', () => {
      const samplePoseAt = (t: number) => ({
        bodyLeanRad: 0.22 * Math.sin(t * 4.5),
        verticalLiftNorm: 0.08 * Math.abs(Math.sin(t * 6.2)),
        leftArmSwing: 0.65 * Math.cos(t * 5.1),
        rightArmSwing: -0.65 * Math.cos(t * 5.1),
        velocity: 0.32,
        stillnessMask: 1,
      });

      const cold = evaluateOverlapChainScrubDeterministic(samplePoseAt, 2.5);
      // Pollute internal typed-array pool with unrelated timestamps
      evaluateOverlapChainScrubDeterministic(samplePoseAt, 0.35);
      evaluateOverlapChainScrubDeterministic(samplePoseAt, 5.85);
      const reEval = evaluateOverlapChainScrubDeterministic(samplePoseAt, 2.5);

      expect(Math.abs(cold.chestCounterRad - reEval.chestCounterRad)).toBeLessThan(1e-6);
      expect(Math.abs(cold.headTiltRad - reEval.headTiltRad)).toBeLessThan(1e-6);
      expect(Math.abs(cold.headLagY - reEval.headLagY)).toBeLessThan(1e-6);
      expect(Math.abs(cold.shoulderShrugL - reEval.shoulderShrugL)).toBeLessThan(1e-6);
      expect(Math.abs(cold.leftArmLag - reEval.leftArmLag)).toBeLessThan(1e-6);
      expect(Math.abs(cold.rightWristLag - reEval.rightWristLag)).toBeLessThan(1e-6);
      expect(Math.abs(cold.chestCounterRad)).toBeGreaterThan(1e-4);
    });

    it('blendCrossShotContinuityInPlace eliminates frame-0 T-pose snap and unwraps ±pi angles', () => {
      const prevPose = {
        groundX: 0.4,
        groundY: 0.8,
        facing: 1 as const,
        hipLiftY: 0.12,
        squashY: 1.15,
        squashX: 1 / 1.15,
        torsoLeanRad: 0.32,
        chestCounterRad: -0.08,
        headTiltRad: 0.18,
        headTurnX: 0.4,
        leftArmAngle: 1.1,
        rightArmAngle: -0.7,
        leftLegStride: 0.3,
        rightLegStride: -0.3,
        leftFootLift: 0.2,
        rightFootLift: 0,
        viewYawRad: Math.PI - 0.1,
      };

      const poseAt0 = makeArtPose({
        torsoLeanRad: -0.1,
        leftArmAngle: -0.4,
        viewYawRad: -Math.PI + 0.1,
      }) as ArticulatedCartoonPose & { viewYawRad?: number };

      blendCrossShotContinuityInPlace(poseAt0, prevPose, 0, 0.18);
      expect(poseAt0.torsoLeanRad).toBeCloseTo(prevPose.torsoLeanRad, 6);
      expect(poseAt0.leftArmAngle).toBeCloseTo(prevPose.leftArmAngle, 6);
      expect(poseAt0.squashY).toBeCloseTo(prevPose.squashY, 6);

      const poseAtMid = makeArtPose({
        torsoLeanRad: -0.1,
        leftArmAngle: -0.4,
        viewYawRad: -Math.PI + 0.1,
      }) as ArticulatedCartoonPose & { viewYawRad?: number };
      blendCrossShotContinuityInPlace(poseAtMid, prevPose, 0.09, 0.18);
      expect(poseAtMid.torsoLeanRad).toBeCloseTo(0.11, 4);
      // Shortest angular path across +pi/-pi wrap passes through +-pi, NOT 0!
      expect(Math.abs(poseAtMid.viewYawRad!)).toBeGreaterThan(2.9);
    });
  });

  describe('FA-04 — B27 6/6 Gumball Acting & Physics Scenarios', () => {
    it('Scenario 1 (Sudden Shock Take): 2f squash -> 1f stretch -> 6f moving-hold tremor -> settle via single TimingEnvelopeSample', () => {
      const shockShot = makeTestShot({
        timingMode: 'rhythm-auto',
        snapHoldMode: 'moving-hold',
        beatEvents: [
          {
            id: 'shock-1',
            actorId: 'hero',
            startSec: 0,
            endSec: 0.9,
            gesture: 'startled-recoil',
            stance: 'stand-alert',
            timingSpec: {
              action: 'shock_take',
              curve: 'snap-out',
              steppedFps: 24,
              snapHoldMode: 'moving-hold',
            },
          },
        ],
      });

      // Phase 1: 2f anticipation squash (0..2/24s)
      const fAnt = resolveShotCadenceAndTime(shockShot, 1 / 24, 'hero');
      expect(fAnt.envelope.phase).toBe(1);
      expect(fAnt.envelope.squashDelta).toBeLessThan(0);

      // Phase 2: 1f stretch impulse (2/24..3/24s)
      const fImp = resolveShotCadenceAndTime(shockShot, 2.5 / 24, 'hero');
      expect(fImp.steppedFps).toBe(24);
      expect(fImp.envelope.phase).toBe(2);

      // Phase 3 apex: 6f moving-hold tremor (4/24 .. 10/24s)
      const tHoldStart = 4 / 24;
      for (let k = 0; k < 6; k++) {
        const res = resolveShotCadenceAndTime(shockShot, tHoldStart + k / 24 + 0.001, 'hero');
        expect(res.inSnapHold).toBe(true);
        expect(Math.abs(res.movingHoldTremorPx)).toBeGreaterThan(0);

        const actOut = evaluateActingChoreography({
          actorId: 'hero',
          shotId: shockShot.id,
          stance: 'stand-alert',
          gesture: 'startled-recoil',
          env: res.envelope,
          tSec: res.tPoseSec,
          facing: 1,
          boundsW: 200,
          boundsH: 300,
          shoulderLeftPos: { x: 70, y: 90 },
          shoulderRightPos: { x: 130, y: 90 },
          chestCenterPos: { x: 100, y: 120 },
          torsoRadiusPx: 28,
          activeBeat: res.activeBeat,
        });
        expect(actOut.poseDelta.squashY!).toBeLessThanOrEqual(SQUASH_SPEC.MAX_Y);
        expect(actOut.poseDelta.squashY!).toBeGreaterThanOrEqual(SQUASH_SPEC.MIN_Y);
        expect(Math.abs(actOut.poseDelta.hipShiftX!)).toBeGreaterThan(0);
      }

      // Phase 4 -> 5 settle
      const fSettle = resolveShotCadenceAndTime(shockShot, 0.85, 'hero');
      expect(fSettle.envelope.phase).toBe(5);
      expect(fSettle.envelope.u).toBe(1);
    });

    it('Scenario 2 (Slow Deadpan Turn -40°->+40° + Double-Blink + Sigh): 0 drift, [110,80,95]ms blink, 3-stage sigh, ±1.6° limb hyst & cos(yaw) iris clamp', () => {
      const deadBeat: BeatEvent = {
        id: 'dead-turn',
        actorId: 'hero',
        startSec: 0,
        endSec: 1.5,
        timingSpec: {
          action: 'turn',
          curve: 'linear',
          steppedFps: 12,
          snapHoldMode: 'dead-freeze',
          stillnessMask: 0,
        },
        faceCue: {
          blinkMode: 'double',
          gazeLockMode: 'target-locked',
          sigh: true,
        },
      };

      // [110ms close, 80ms open, 95ms close] double-blink
      const b1Mid = evaluateFacialCueEvent(deadBeat, 0.055, 0);
      const bGap = evaluateFacialCueEvent(deadBeat, 0.15, 0);
      const b2Mid = evaluateFacialCueEvent(deadBeat, 0.2375, 0);
      const bAfter = evaluateFacialCueEvent(deadBeat, 0.31, 0);
      expect(b1Mid.blinkOverride).toBeGreaterThan(0.9);
      expect(bGap.blinkOverride).toBe(0);
      expect(b2Mid.blinkOverride).toBeGreaterThan(0.9);
      expect(bAfter.blinkOverride).toBe(0);
      expect(b1Mid.gazeLockMode).toBe('target-locked');

      // 3-stage sigh: 0..0.28s lift, 0.28..0.36s hold, 0.36..0.81s slump
      const sighLift = evaluateFacialCueEvent(deadBeat, 0.14, 0);
      const sighHold = evaluateFacialCueEvent(deadBeat, 0.32, 0);
      const sighSlump = evaluateFacialCueEvent(deadBeat, 0.72, 0);
      expect(sighLift.sighShoulderDelta).toBeGreaterThan(0);
      expect(sighHold.sighShoulderDelta).toBeCloseTo(0.08, 4);
      expect(sighSlump.sighShoulderDelta).toBeLessThan(0);
      expect(sighSlump.sighMouthOpen).toBeGreaterThan(0.05);
      expect(sighSlump.sighEyeSquint).toBeGreaterThan(0.15);

      // Zero sine/saccade drift under deadpan target-locked
      const deadShot = makeTestShot({
        snapHoldMode: 'dead-freeze',
        headAngleX: 0,
        lookAt: null,
        beatEvents: [deadBeat],
      });
      const deadPose = evaluateCharacterPose25D(deadShot, 0.45, 0.58);
      expect(deadPose.headTiltRad).toBe(0);
      expect(deadPose.eyeLeadX).toBe(0);

      // Limb Z-crossing hysteresis at ±1.6° (DELTA_LIMB_HYST = 0.008)
      expect(DELTA_LIMB_HYST).toBe(0.008);
      const makeTurnActor = (yawDeg: number): ActorCapsuleState => ({
        actorId: 'hero',
        groundX: 0.5,
        groundY: 0.78,
        vx: 0,
        vy: 0,
        scale: 1,
        facing: 1,
        viewYawRad: (yawDeg * Math.PI) / 180,
        headWorldPos: { x: 0.5, y: 0.4 },
        activeGesture: 'point-at-target',
      });
      const neg2 = sortDepthBucketsGlobal(
        buildGlobalDepthBuckets([makeTurnActor(-2.0)], [], [])
      );
      // Small +0.5° perturbation stays locked to previous order via DELTA_LIMB_HYST
      const pos05 = sortDepthBucketsGlobal(
        buildGlobalDepthBuckets([makeTurnActor(0.5)], [], []),
        neg2.map((b) => b.bucketKey)
      );
      expect(pos05.map((b) => b.bucketKey)).toEqual(neg2.map((b) => b.bucketKey));

      // Crossing past +1.6° (+3.0°) breaks hysteresis cleanly
      const pos3 = sortDepthBucketsGlobal(
        buildGlobalDepthBuckets([makeTurnActor(3.0)], [], []),
        neg2.map((b) => b.bucketKey)
      );
      expect(pos3.map((b) => b.bucketKey)).not.toEqual(neg2.map((b) => b.bucketKey));

      // cos(headYawRad) iris-rim clamp
      const yawRad = (40 * Math.PI) / 180;
      const eyeRes = computeHeightAwareEyeLine(
        { x: 0.2, y: 0.4 },
        { x: 0.9, y: 0.4 },
        yawRad,
        false
      );
      expect(Math.abs(eyeRes.eyeLeadX)).toBeLessThanOrEqual(
        Math.max(0.25, Math.abs(Math.cos(yawRad))) + 1e-6
      );
    });

    it('Scenario 3 (Walk + Ballistic Prop Catch): isSocketReserved, 0.14s smoothstep catch ramp, worldFootPin lunge & Y>=r_prop', () => {
      const world = makeTestWorld({ setId: 'golden-hill' });
      const terrain = buildTerrainField25D(world);
      const events: BeatEvent[] = [
        {
          id: 'throw-ball',
          actorId: 'thrower',
          startSec: 0.1,
          endSec: 0.2,
          propSpec: {
            propId: 'ball',
            op: 'throw',
            socket: 'hand_r',
            throwVelocityNorm: { x: 0.35, y: 0.65 },
          },
        },
        {
          id: 'catch-ball',
          actorId: 'catcher',
          startSec: 0.6,
          endSec: 1.0,
          propSpec: {
            propId: 'ball',
            op: 'catch',
            socket: 'hand_r',
          },
        },
      ];

      // isSocketReserved prevents arm-mirror flip across [grab_reach .. catch_cushion]
      expect(isSocketReserved('catcher', 'hand_r', 0.65, events)).toBe(true);
      expect(isSocketReserved('catcher', 'hand_l', 0.65, events)).toBe(false);

      const actingCatch = evaluateActingChoreography({
        actorId: 'catcher',
        shotId: 's3',
        stance: 'walk-casual',
        gesture: 'wave-greet',
        env: {
          u: 1,
          uLag: 1,
          squashDelta: 0,
          arcLift: 0,
          phase: 5,
          inHitStop: false,
          inSnapHold: false,
          stillnessMask: 1,
          movingHoldTremorPx: 0,
        },
        tSec: 0.65,
        facing: 1,
        boundsW: 200,
        boundsH: 300,
        shoulderLeftPos: { x: 70, y: 90 },
        shoulderRightPos: { x: 130, y: 90 },
        chestCenterPos: { x: 100, y: 120 },
        torsoRadiusPx: 28,
        reservedSockets: {
          left: isSocketReserved('catcher', 'hand_l', 0.65, events),
          right: isSocketReserved('catcher', 'hand_r', 0.65, events),
        },
      });
      expect(actingCatch.ikOverrides.handRight).toBeUndefined();
      expect(actingCatch.poseDelta.rightArmAngle).toBe(0);

      // Ballistics floor non-penetration: worldY >= groundHeightAt + r_prop at every 60Hz tick
      const rBall = BUILTIN_PROP_CATALOG.ball.radiusNorm;
      const dropEvents: BeatEvent[] = [
        {
          id: 'drop-ball',
          actorId: 'thrower',
          startSec: 0,
          endSec: 0.1,
          propSpec: {
            propId: 'ball',
            op: 'throw',
            socket: 'hand_r',
            throwVelocityNorm: { x: 0.2, y: 0.4 },
          },
        },
      ];
      for (let step = 0; step <= 120; step++) {
        const res = evaluatePropWorldState({
          propId: 'ball',
          events: dropEvents,
          tSec: step / 60,
          terrain,
          world,
        });
        const floorH = groundHeightAt(terrain, res.worldX, res.worldZ);
        expect(res.worldY).toBeGreaterThanOrEqual(floorH + rBall - 1e-6);
      }

      // 0.14s smoothstep catch ramp
      const c0 = evaluatePropWorldState({ propId: 'ball', events, tSec: 0.6, terrain, world });
      const cMid = evaluatePropWorldState({ propId: 'ball', events, tSec: 0.67, terrain, world });
      const cEnd = evaluatePropWorldState({ propId: 'ball', events, tSec: 0.74, terrain, world });
      expect(c0.attachAlpha).toBeCloseTo(0, 5);
      expect(cMid.attachAlpha).toBeCloseTo(0.5, 2);
      expect(cEnd.attachAlpha).toBeCloseTo(1, 5);

      // worldFootPin decoupled from pelvisX (0 stance slide on lunge!)
      const rgba = makeConformingHeroRgba(200, 240);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, 200, 240);
      const mesh = buildConformingSkinnedMeshRGBA(rgba, 200, 240, anatomy)!;
      const bounds = { x: 100, y: 100, w: 200, h: 240 };
      const pinL = { x: 185, y: 100 + anatomy.groundV * 240 };
      const pinR = { x: 215, y: 100 + anatomy.groundV * 240 };

      const lungeA = evaluateConformingSkinnedMesh(
        mesh,
        anatomy,
        makeArtPose({ hipShiftX: 0.0 }),
        bounds,
        null,
        undefined,
        false,
        undefined,
        { worldFootPinL: pinL, worldFootPinR: pinR }
      );
      const lungeB = evaluateConformingSkinnedMesh(
        mesh,
        anatomy,
        makeArtPose({ hipShiftX: 0.18, torsoLeanRad: 0.25 }),
        bounds,
        null,
        undefined,
        false,
        undefined,
        { worldFootPinL: pinL, worldFootPinR: pinR }
      );
      expect(Math.abs(lungeB.liveBones[8].end.x - lungeA.liveBones[8].end.x)).toBeLessThan(0.5);
      expect(Math.abs(lungeB.liveBones[10].end.x - lungeA.liveBones[10].end.x)).toBeLessThan(0.5);
    });

    it('Scenario 4 (3-Char Argument tall 1.35x / med 1.0x / short 0.65x): polar arc clearance, depth buckets, DELTA_ACTOR_HYST, eyeLine & RIGID_ACCESSORY', () => {
      // Polar shoulder-arc keeps dist(hand, chestCenter) >= minClearanceRadius across 0 <= u <= 1
      const shoulder = { x: 130, y: 90 };
      const chestCenter = { x: 100, y: 110 };
      const minClearance = 34;
      for (let i = 0; i <= 20; i++) {
        const pt = evaluatePolarShoulderArcTarget(
          { x: 55, y: 115 },
          { x: 145, y: 105 },
          shoulder,
          chestCenter,
          minClearance,
          i / 20
        );
        expect(Math.hypot(pt.x - chestCenter.x, pt.y - chestCenter.y)).toBeGreaterThanOrEqual(
          minClearance - 1e-3
        );
      }

      // 3-character argument with point-at-target emitting arm_back/body_no_arms/arm_front
      const cast: ActorCapsuleState[] = [
        {
          actorId: 'tall',
          groundX: 0.3,
          groundY: 0.78,
          vx: 0,
          vy: 0,
          scale: 1.35,
          facing: 1,
          viewYawRad: 0.35,
          headWorldPos: { x: 0.3, y: 0.26 },
          activeGesture: 'point-at-target',
        },
        {
          actorId: 'med',
          groundX: 0.48,
          groundY: 0.785,
          vx: 0,
          vy: 0,
          scale: 1.0,
          facing: -1,
          viewYawRad: -0.3,
          headWorldPos: { x: 0.48, y: 0.4 },
        },
        {
          actorId: 'short',
          groundX: 0.66,
          groundY: 0.79,
          vx: 0,
          vy: 0,
          scale: 0.65,
          facing: -1,
          viewYawRad: -0.35,
          headWorldPos: { x: 0.66, y: 0.54 },
        },
      ];
      const buckets = buildGlobalDepthBuckets(cast, [], []);
      expect(buckets.some((b) => b.entityId === 'tall' && b.role === 'arm_back')).toBe(true);
      expect(buckets.some((b) => b.entityId === 'tall' && b.role === 'body_no_arms')).toBe(true);
      expect(buckets.some((b) => b.entityId === 'tall' && b.role === 'arm_front')).toBe(true);

      // DELTA_ACTOR_HYST = 0.012 prevents Z-pop at |Δy| = 0.002
      expect(DELTA_ACTOR_HYST).toBe(0.012);
      const b1 = sortDepthBucketsGlobal([
        { bucketKey: 'a:full', entityId: 'a', role: 'full_actor', zEff: 0.78 },
        { bucketKey: 'b:full', entityId: 'b', role: 'full_actor', zEff: 0.782 },
      ]);
      const b2 = sortDepthBucketsGlobal(
        [
          { bucketKey: 'a:full', entityId: 'a', role: 'full_actor', zEff: 0.782 },
          { bucketKey: 'b:full', entityId: 'b', role: 'full_actor', zEff: 0.78 },
        ],
        b1.map((x) => x.bucketKey)
      );
      expect(b2.map((x) => x.bucketKey)).toEqual(b1.map((x) => x.bucketKey));

      // Height-aware eye-line: short looks up at tall (negative dy -> eyeLeadY < 0), tall looks down at short (eyeLeadY > 0)
      const shortToTall = computeHeightAwareEyeLine(
        cast[2].headWorldPos,
        cast[0].headWorldPos,
        -0.35,
        true
      );
      const tallToShort = computeHeightAwareEyeLine(
        cast[0].headWorldPos,
        cast[2].headWorldPos,
        0.35,
        false
      );
      expect(shortToTall.eyeLeadY).toBeLessThan(-0.3);
      expect(tallToShort.eyeLeadY).toBeGreaterThan(0.3);
      expect(Math.sign(shortToTall.eyeLeadX)).not.toBe(
        Math.sign(
          computeHeightAwareEyeLine(cast[2].headWorldPos, cast[0].headWorldPos, -0.35, false).eyeLeadX
        )
      );

      // RIGID_ACCESSORY glasses/hat clearance on facepalm
      const envUnit = {
        u: 1,
        uLag: 1,
        squashDelta: 0,
        arcLift: 0,
        phase: 5 as const,
        inHitStop: false,
        inSnapHold: false,
        stillnessMask: 1,
        movingHoldTremorPx: 0,
      };
      const bareFacepalm = evaluateActingChoreography({
        actorId: 'med',
        shotId: 's4',
        stance: 'stand-neutral',
        gesture: 'facepalm',
        env: envUnit,
        tSec: 0.5,
        facing: 1,
        boundsW: 200,
        boundsH: 300,
        shoulderLeftPos: { x: 70, y: 90 },
        shoulderRightPos: { x: 130, y: 90 },
        chestCenterPos: { x: 100, y: 120 },
        torsoRadiusPx: 25,
      });
      const accFacepalm = evaluateActingChoreography({
        actorId: 'med',
        shotId: 's4',
        stance: 'stand-neutral',
        gesture: 'facepalm',
        env: envUnit,
        tSec: 0.5,
        facing: 1,
        boundsW: 200,
        boundsH: 300,
        shoulderLeftPos: { x: 70, y: 90 },
        shoulderRightPos: { x: 130, y: 90 },
        chestCenterPos: { x: 100, y: 120 },
        torsoRadiusPx: 25,
        accessoryClearance: {
          hasGlasses: true,
          hasHat: true,
          crownHeightNorm: 0.08,
          visorForwardOffsetNorm: 0.06,
        },
      });
      expect(accFacepalm.ikOverrides.handRight!.x).toBeGreaterThan(
        bareFacepalm.ikOverrides.handRight!.x
      );
      expect(accFacepalm.ikOverrides.handRight!.y).toBeLessThan(
        bareFacepalm.ikOverrides.handRight!.y
      );
    });

    it('Scenario 5 (Bench Sit + Talk + Umbrella in Wind): 0.00 px ankle penetration & shin detachment, 3 bench Z-slices & 0.15x RainDeflectionCapsule', () => {
      const bench: SceneColliderSpec = {
        id: 'bench-1',
        kind: 'seat',
        groundX: 0.5,
        groundY: 0.8,
        widthNorm: 0.28,
        heightNorm: 0.24,
        seatTopY: 0.71,
        armrestY: 0.67,
        seatFrontX: 0.53,
      };
      const colOut = evaluateSceneColliderInteraction(bench, 'hero', {
        groundX: 0.5,
        groundY: 0.8,
        facing: 1,
        stance: 'sit-on-prop',
        stageW: 1280,
        stageH: 720,
        actorW: 200,
        actorH: 240,
      });
      expect(colOut.limits?.minSafeLegDistRatio).toBe(0.36);
      expect(colOut.limits?.maxLegUpRad).toBe(1.65);
      expect(colOut.limits?.maxWorldKneeRad).toBe(1.85);
      expect(colOut.depthSlices).toHaveLength(3);

      // 3 bench slices interleave cleanly with actor body/thighs
      const buckets = sortDepthBucketsGlobal(
        buildGlobalDepthBuckets(
          [
            {
              actorId: 'hero',
              groundX: 0.5,
              groundY: 0.8,
              vx: 0,
              vy: 0,
              scale: 1,
              facing: 1,
              viewYawRad: 0.2,
              headWorldPos: { x: 0.5, y: 0.45 },
            },
          ],
          [],
          colOut.depthSlices
        )
      );
      const keys = buckets.map((b) => b.bucketKey);
      expect(keys.indexOf('collider:bench-1:seatBack')).toBeLessThan(
        keys.indexOf('hero:full_actor')
      );
      expect(keys.indexOf('hero:full_actor')).toBeLessThan(
        keys.indexOf('collider:bench-1:seatBase')
      );
      expect(keys.indexOf('collider:bench-1:seatBase')).toBeLessThan(
        keys.indexOf('collider:bench-1:nearArmrest')
      );

      // Evaluate dualQuatSkinning seated pose with post-floor-clamp 2-bone IK re-solve
      const rgba = makeConformingHeroRgba(200, 240);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, 200, 240);
      const mesh = buildConformingSkinnedMeshRGBA(rgba, 200, 240, anatomy)!;
      const bounds = { x: 540, y: 336, w: 200, h: 240 };
      const groundSoleY = bounds.y + anatomy.groundV * bounds.h;

      const sitAct = evaluateActingChoreography({
        actorId: 'hero',
        shotId: 's5',
        stance: 'sit-on-prop',
        gesture: 'wave-greet',
        env: {
          u: 0.5,
          uLag: 0.4,
          squashDelta: 0,
          arcLift: 0,
          phase: 5,
          inHitStop: false,
          inSnapHold: false,
          stillnessMask: 1,
          movingHoldTremorPx: 0,
        },
        tSec: 0.4,
        facing: 1,
        boundsW: 200,
        boundsH: 240,
        shoulderLeftPos: { x: 610, y: 400 },
        shoulderRightPos: { x: 670, y: 400 },
        chestCenterPos: { x: 640, y: 430 },
        torsoRadiusPx: 25,
      });

      const sitPose = evaluateConformingSkinnedMesh(
        mesh,
        anatomy,
        makeArtPose({
          hipLiftY: sitAct.poseDelta.hipLiftY ?? -0.26,
          squashY: sitAct.poseDelta.squashY ?? 0.96,
          squashX: sitAct.poseDelta.squashX ?? 1 / 0.96,
          leftLegStride: sitAct.poseDelta.leftLegStride ?? 0.35,
          rightLegStride: sitAct.poseDelta.rightLegStride ?? 0.32,
          leftFootLift: 0,
          rightFootLift: 0,
        }),
        bounds,
        null,
        undefined,
        false,
        undefined,
        {
          minSafeLegDistRatio: colOut.limits?.minSafeLegDistRatio,
          maxLegUpRad: colOut.limits?.maxLegUpRad,
          maxWorldKneeRad: colOut.limits?.maxWorldKneeRad,
          pelvisDropOffsetPx: colOut.pelvisDropOffsetPx,
        }
      );

      // 0.00 px ankle/ball floor penetration
      expect(sitPose.anchors.footLeftScreen.y).toBeLessThanOrEqual(groundSoleY + 0.05);
      expect(sitPose.anchors.footRightScreen.y).toBeLessThanOrEqual(groundSoleY + 0.05);

      // 0.00 px shin detachment: knee end (bone 7/9) === shin start (bone 8/10)
      expect(
        Math.hypot(
          sitPose.liveBones[8].start.x - sitPose.liveBones[7].end.x,
          sitPose.liveBones[8].start.y - sitPose.liveBones[7].end.y
        )
      ).toBeLessThan(1e-4);
      expect(
        Math.hypot(
          sitPose.liveBones[10].start.x - sitPose.liveBones[9].end.x,
          sitPose.liveBones[10].start.y - sitPose.liveBones[9].end.y
        )
      ).toBeLessThan(1e-4);

      // Umbrella 2-bone XPBD wind-bend + 0.15x RainDeflectionCapsule attenuation (AC-08)
      const windyWorld = makeTestWorld({
        setId: 'rainy-alley',
        weather: 'rain',
        windStrength: 0.85,
      });
      const uRig = evaluateUmbrellaXpbdWindRig({
        gripX: 0.5,
        gripY: 0.35,
        handRotRad: 0,
        tSec: 0.8,
        world: windyWorld,
      });
      expect(uRig.umbrellaBones).toHaveLength(2);
      expect(uRig.umbrellaBones[1].x1).toBeGreaterThan(uRig.umbrellaBones[0].x0);
      expect(uRig.rainDeflectionCapsule.windAttenuation).toBe(0.15);

      const tipX = uRig.umbrellaBones[1].x1;
      const tipY = 0.78 - uRig.umbrellaBones[1].y1;
      const cone = { tipX, tipY, radius: 0.14 };
      const rawWind = sampleWindGustField(tipX, tipY + 0.05, 0.8, windyWorld, null);
      const shieldedWind = sampleWindGustField(tipX, tipY + 0.05, 0.8, windyWorld, cone);
      expect(Math.abs(shieldedWind.vx)).toBeCloseTo(Math.abs(rawWind.vx) * 0.15, 5);
    });

    it('Scenario 6 (Slapstick Collision & Knockback): parabolic lift + ±pi torso + 1.0s d_min exit ramp + floor-skid trigger', () => {
      const actors: ActorCapsuleState[] = [
        {
          actorId: 'slapper',
          groundX: 0.45,
          groundY: 0.8,
          vx: 0.1,
          vy: 0,
          scale: 1,
          facing: 1,
          viewYawRad: 0.3,
          headWorldPos: { x: 0.45, y: 0.42 },
        },
        {
          actorId: 'victim',
          groundX: 0.49,
          groundY: 0.8,
          vx: 0,
          vy: 0,
          scale: 1,
          facing: -1,
          viewYawRad: -0.3,
          headWorldPos: { x: 0.49, y: 0.42 },
        },
      ];
      const kbBeats: BeatEvent[] = [
        {
          id: 'kb-1',
          actorId: 'slapper',
          startSec: 0.2,
          endSec: 0.7,
          interactionSpec: {
            primitive: 'push_knockback',
            sourceActorId: 'slapper',
            targetActorId: 'victim',
            knockbackHeightNorm: 0.24,
          },
        },
      ];

      // Mid-knockback: parabolic verticalLiftNorm, ±pi torso, allowSingleFootLift
      const midSolve = solveMultiActorCapsulesAndContacts(actors, kbBeats, 0.45);
      const victimMid = midSolve.correctionsByActor.victim;
      expect(victimMid.verticalLiftNorm).toBeCloseTo(0.24, 3);
      expect(victimMid.limits?.maxTorsoRad).toBe(Math.PI);
      expect(victimMid.limits?.allowSingleFootLift).toBe(true);
      expect(Math.abs(victimMid.torsoLeanDeltaRad)).toBeGreaterThan(0.85);

      // Verify dualQuatSkinning honors maxTorsoRad = Math.PI & allowSingleFootLift = true
      const rgba = makeConformingHeroRgba(200, 240);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, 200, 240);
      const mesh = buildConformingSkinnedMeshRGBA(rgba, 200, 240, anatomy)!;
      const kbSkin = evaluateConformingSkinnedMesh(
        mesh,
        anatomy,
        makeArtPose({
          torsoLeanRad: 2.35,
          hipLiftY: 0.24,
          leftFootLift: 0.45,
          rightFootLift: 0,
        }),
        { x: 100, y: 100, w: 200, h: 240 },
        null,
        undefined,
        false,
        undefined,
        { maxTorsoRad: Math.PI, allowSingleFootLift: true }
      );
      expect(Math.abs(kbSkin.gpuBones[1].rotRad)).toBeGreaterThan(1.5);

      // 1.0s smooth d_min exit ramp at endSec = 0.70 -> 0.701 (0 teleport!) -> 1.70 (1.0)
      const hugActors: ActorCapsuleState[] = [
        { ...actors[0], groundX: 0.48 },
        { ...actors[1], groundX: 0.52 },
      ];
      const hugBeats: BeatEvent[] = [
        {
          id: 'hug-1',
          actorId: 'slapper',
          startSec: 0.2,
          endSec: 0.7,
          interactionSpec: {
            primitive: 'hug',
            sourceActorId: 'slapper',
            targetActorId: 'victim',
          },
        },
      ];
      const beforeEnd = solveMultiActorCapsulesAndContacts(hugActors, hugBeats, 0.7);
      const justAfterEnd = solveMultiActorCapsulesAndContacts(hugActors, hugBeats, 0.701);
      const atRampMid = solveMultiActorCapsulesAndContacts(hugActors, hugBeats, 1.2);
      const afterRamp = solveMultiActorCapsulesAndContacts(hugActors, hugBeats, 1.72);
      expect(
        Math.abs(
          justAfterEnd.correctionsByActor.victim.groundX -
            beforeEnd.correctionsByActor.victim.groundX
        )
      ).toBeLessThan(0.002);
      expect(atRampMid.correctionsByActor.victim.effectiveDMinFactor).toBeGreaterThan(0.42);
      expect(atRampMid.correctionsByActor.victim.effectiveDMinFactor).toBeLessThan(1.0);
      expect(afterRamp.correctionsByActor.victim.effectiveDMinFactor).toBe(1.0);

      // Floor-skid trigger at |vx| > 0.25, verticalLiftNorm < 0.02 (near landing u -> 1)
      const skidSolve = solveMultiActorCapsulesAndContacts(actors, kbBeats, 0.695);
      expect(skidSolve.correctionsByActor.victim.floorSkidTriggered).toBe(true);
      expect(skidSolve.skidEvents.length).toBeGreaterThan(0);

      const ring = createFootDecalRingBuffer();
      const decalCount = reconstructActiveDecalsAtTime(
        ring,
        skidSolve.skidEvents,
        0.7,
        makeTestWorld({ setId: 'canyon-chase' })
      );
      expect(decalCount).toBe(2);
      expect(ring[7]).toBe(FOOT_DECAL_KIND_SKID_STREAK);
      expect(ring[FOOT_DECAL_STRIDE_FLOATS + 7]).toBe(FOOT_DECAL_KIND_DUST_PUFF);
    });
  });

  describe('Non-Humanoid Acting (LM-05), Terrain/Surface (LM-10) & Upgrade 2 Determinism', () => {
    it('maps avian_winged (16), quadruped (19 + 4-beat L_cycle), amorphous_vehicle (9) and enforces isRigidMechanical <= 0.04 rad', () => {
      const env = {
        u: 0.9,
        uLag: 0.8,
        squashDelta: 0.22,
        arcLift: 0.08,
        phase: 3 as const,
        inHitStop: false,
        inSnapHold: false,
        stillnessMask: 1,
        movingHoldTremorPx: 0,
      };

      const avian = evaluateNonHumanoidActingDeltas({
        creatureClass: 'avian_winged',
        stance: 'fly-hover',
        gesture: 'wing-flap',
        env,
        timeSec: 0.4,
      });
      for (const k of Object.keys(avian.boneRotDeltas)) {
        const idx = Number(k);
        expect(idx).toBeGreaterThanOrEqual(0);
        expect(idx).toBeLessThan(16);
      }

      const qPhases = evaluateQuadrupedBeatCycle('walk', 0.25, 0.5);
      expect(qPhases.fl).toBeCloseTo(0.125, 5);
      expect(qPhases.br).toBeCloseTo(0.875, 5);
      expect(qPhases.fr).toBeCloseTo(0.625, 5);
      expect(qPhases.bl).toBeCloseTo(0.375, 5);

      const quad = evaluateNonHumanoidActingDeltas({
        creatureClass: 'quadruped',
        stance: 'quad-trot',
        gesture: 'bow',
        env,
        timeSec: 0.4,
        quadrupedPhases: qPhases,
      });
      for (const k of Object.keys(quad.boneRotDeltas)) {
        const idx = Number(k);
        expect(idx).toBeGreaterThanOrEqual(0);
        expect(idx).toBeLessThan(19);
      }

      const vehicle = evaluateNonHumanoidActingDeltas({
        creatureClass: 'amorphous_vehicle',
        stance: 'walk-casual',
        gesture: 'point-at-target',
        env,
        timeSec: 0.4,
      });
      for (const k of Object.keys(vehicle.boneRotDeltas)) {
        const idx = Number(k);
        expect(idx).toBeGreaterThanOrEqual(0);
        expect(idx).toBeLessThan(9);
      }

      // isRigidMechanical (LM-05): lumbar/chest organic bend <= 0.04 rad, psdDisabled = true, antennaOscRad != 0
      const mechEarly = evaluateNonHumanoidActingDeltas({
        creatureClass: 'amorphous_vehicle',
        isRigidMechanical: true,
        stance: 'walk-confident',
        gesture: 'bow',
        env: { ...env, u: 0.12 },
        arousal: 0.8,
        timeSec: 0.35,
      });
      const mechLate = evaluateNonHumanoidActingDeltas({
        creatureClass: 'amorphous_vehicle',
        isRigidMechanical: true,
        stance: 'walk-confident',
        gesture: 'bow',
        env,
        arousal: 0.8,
        timeSec: 0.35,
      });
      expect(mechEarly.psdDisabled).toBe(true);
      expect(mechEarly.squashDelta).toBe(0);
      expect(Math.abs(mechEarly.antennaOscRad)).toBeGreaterThan(1e-2);
      expect(Math.abs(mechLate.antennaOscRad)).toBeLessThan(Math.abs(mechEarly.antennaOscRad));
      for (let i = 1; i <= 6; i++) {
        if (mechLate.boneRotDeltas[i] !== undefined) {
          expect(Math.abs(mechLate.boneRotDeltas[i])).toBeLessThanOrEqual(0.04 + 1e-9);
        }
      }

      // Verify socket & stance/gesture catalog coverage
      expect(CREATURE_SOCKET_BONE_MAP.avian_winged.propSocket).toBe('beak_socket');
      expect(CREATURE_SOCKET_BONE_MAP.quadruped.propSocket).toBe('muzzle_socket');
      expect(NON_HUMANOID_STANCE_MAP.quadruped).toContain('quad-gallop');
      expect(NON_HUMANOID_GESTURE_MAP.avian_winged).toContain('wing-flap');
    });

    it('tracks TerrainField25D sole <= 0.5 px, masks puddles on concert-stage/cobble-dry & scrubs FootDecalRingBuffer zero-GC', () => {
      const hillWorld = makeTestWorld({ setId: 'golden-hill', horizonY: 0.58 });
      const field = buildTerrainField25D(hillWorld);
      const stageH = 720;
      const comp = computeBilateralGroundCompensation(field, 0.25, 0.35, 0.8, stageH);

      const hL = groundHeightAt(field, 0.25, 0.8);
      const hR = groundHeightAt(field, 0.35, 0.8);
      const ySoleL = 0.8 * stageH + comp.footTargetOffsetLPx;
      const ySoleR = 0.8 * stageH + comp.footTargetOffsetRPx;
      const expectedYL = (0.8 - hL) * stageH;
      const expectedYR = (0.8 - hR) * stageH;
      expect(Math.abs(ySoleL - expectedYL)).toBeLessThanOrEqual(0.5);
      expect(Math.abs(ySoleR - expectedYR)).toBeLessThanOrEqual(0.5);

      // Quadruped 4-leg terrain pitch
      const quadComp = computeBilateralGroundCompensation(field, 0.25, 0.35, 0.8, stageH, {
        flX: 0.38,
        frX: 0.38,
        blX: 0.22,
        brX: 0.22,
        zFront: 0.8,
        zBack: 0.78,
      });
      expect(Math.abs(quadComp.spineSlopePitchRad)).toBeGreaterThan(1e-4);

      // Surface masking: concert-stage and dry cobble-dry emit 0 puddle ripples
      const stageWorld = { setId: 'concert-stage' as const, weather: 'rain' as const };
      expect(isPointInPuddleMask(0.5, 0.78, stageWorld)).toBe(false);
      expect(resolveGroundSurfaceAt(0.5, 0.78, stageWorld)).toBe('wood-stage');

      const alleyWorld = { setId: 'rainy-alley' as const, weather: 'rain' as const };
      expect(isPointInPuddleMask(0.5, 0.62, alleyWorld)).toBe(false);
      expect(resolveGroundSurfaceAt(0.5, 0.62, alleyWorld)).toBe('cobble-dry');
      expect(isPointInPuddleMask(0.54, 0.7144, alleyWorld)).toBe(true);
      expect(resolveGroundSurfaceAt(0.54, 0.7144, alleyWorld)).toBe('puddle');

      // FootDecalRingBuffer (96 slots, 768 floats) deterministic binary-search scrub
      const ring = createFootDecalRingBuffer();
      expect(ring.length).toBe(FOOT_DECAL_MAX_SLOTS * FOOT_DECAL_STRIDE_FLOATS);
      const events = [
        { tSec: 0.2, x: 0.54, y: 0.7144, z: 0.7144, vx: 0.1, verticalLiftNorm: 0, kind: 'footstep' as const },
        { tSec: 0.6, x: 0.5, y: 0.62, z: 0.62, vx: 0.1, verticalLiftNorm: 0, kind: 'footstep' as const },
        { tSec: 1.1, x: 0.54, y: 0.7144, z: 0.7144, vx: 0.1, verticalLiftNorm: 0, kind: 'landing' as const },
      ];
      const cStage = reconstructActiveDecalsAtTime(ring, events, 1.2, stageWorld);
      expect(cStage).toBe(4);
      for (let i = 0; i < cStage; i++) {
        expect(ring[i * FOOT_DECAL_STRIDE_FLOATS + 7]).not.toBe(FOOT_DECAL_KIND_PUDDLE_RIPPLE);
      }

      const ringSeq = createFootDecalRingBuffer();
      const ringCold = createFootDecalRingBuffer();
      reconstructActiveDecalsAtTime(ringSeq, events, 0.7, alleyWorld);
      const seqCount = reconstructActiveDecalsAtTime(ringSeq, events, 1.15, alleyWorld);
      const coldCount = reconstructActiveDecalsAtTime(ringCold, events, 1.15, alleyWorld);
      expect(coldCount).toBe(seqCount);
      expect(Array.from(ringCold)).toEqual(Array.from(ringSeq));
    });

    it('Upgrade 2 Recipe-JSON Scene-Split Determinism: < 2.0 MiB payload & cold Scene 1 matches sequential (|Δ| < 1e-5)', () => {
      const baseGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const actor2: FilmActor = {
        ...baseGraph.actor,
        id: 'actor-2',
        name: 'Partner',
        scale: 0.9,
      };

      const scene0: FilmShot = {
        ...baseGraph.shots[0],
        id: 'scene-0',
        durationSec: 1.5,
        timingMode: 'on2s-12fps',
        action: 'walk-hero',
        prop: 'none',
        motionPath: [
          { x: 0.28, y: 0.79 },
          { x: 0.45, y: 0.8 },
        ],
        actorTracks: {
          [baseGraph.actor.id]: {
            actorId: baseGraph.actor.id,
            action: 'walk-hero',
            emotion: 'happy',
            motionPath: [
              { x: 0.28, y: 0.79 },
              { x: 0.45, y: 0.8 },
            ],
            stance: 'walk-confident',
            gesture: 'point-at-target',
            propId: 'ball',
            propSocket: 'hand_r',
          },
          [actor2.id]: {
            actorId: actor2.id,
            action: 'idle-breathe',
            emotion: 'neutral',
            motionPath: [
              { x: 0.65, y: 0.8 },
              { x: 0.65, y: 0.8 },
            ],
            stance: 'stand-alert',
          },
        },
        beatEvents: [
          {
            id: 's0-hold',
            actorId: baseGraph.actor.id,
            startSec: 0,
            endSec: 1.5,
            gesture: 'point-at-target',
            propSpec: { propId: 'ball', op: 'hold', socket: 'hand_r' },
          },
        ],
      };

      const scene1: FilmShot = {
        ...baseGraph.shots[0],
        id: 'scene-1',
        durationSec: 1.5,
        timingMode: 'on2s-12fps',
        action: 'walk-hero',
        prop: 'none',
        motionPath: [
          { x: 0.45, y: 0.8 },
          { x: 0.6, y: 0.8 },
        ],
        actorTracks: {
          [baseGraph.actor.id]: {
            actorId: baseGraph.actor.id,
            action: 'walk-hero',
            emotion: 'determined',
            motionPath: [
              { x: 0.45, y: 0.8 },
              { x: 0.6, y: 0.8 },
            ],
            gesture: 'point-at-target',
            propId: 'ball',
            propSocket: 'hand_r',
          },
          [actor2.id]: {
            actorId: actor2.id,
            action: 'idle-breathe',
            emotion: 'surprised',
            motionPath: [
              { x: 0.65, y: 0.805 },
              { x: 0.65, y: 0.805 },
            ],
          },
        },
        beatEvents: [
          {
            id: 's1-throw',
            actorId: baseGraph.actor.id,
            startSec: 0.05,
            endSec: 0.2,
            propSpec: {
              propId: 'ball',
              op: 'throw',
              socket: 'hand_r',
              throwVelocityNorm: { x: 0.3, y: 0.4 },
            },
          },
          {
            id: 's1-catch',
            actorId: actor2.id,
            startSec: 0.45,
            endSec: 0.9,
            propSpec: { propId: 'ball', op: 'catch', socket: 'hand_l' },
          },
        ],
      };

      const graph: FilmProjectGraph = {
        ...baseGraph,
        actors: [baseGraph.actor, actor2],
        world: makeTestWorld({ setId: 'golden-hill' }),
        shots: [scene0, scene1],
      };

      const serializedGraphJson = JSON.stringify(graph);
      expect(new TextEncoder().encode(serializedGraphJson).byteLength).toBeLessThan(
        2 * 1024 * 1024
      );
      const parsedGraph: FilmProjectGraph = JSON.parse(serializedGraphJson);

      const boundary = extractSceneBoundaryState(
        graph,
        scene0,
        scene0.durationSec,
        graph.world.horizonY,
        0
      );
      const serializedBoundary: typeof boundary = JSON.parse(JSON.stringify(boundary));

      const rgba = makeConformingHeroRgba(200, 240);
      const anatomy = analyzeDrawingAnatomyFromPixels(rgba, 200, 240);
      const mesh = buildConformingSkinnedMeshRGBA(rgba, 200, 240, anatomy)!;
      const terrainSeq = buildTerrainField25D(graph.world);
      const terrainCold = buildTerrainField25D(parsedGraph.world);

      const evalScene1At = (
        g: FilmProjectGraph,
        bnd: typeof boundary,
        terr: typeof terrainSeq,
        tLocal: number
      ) => {
        const s1 = g.shots[1];
        const leadId = g.actor.id;
        const p25 = evaluateCharacterPose25D(s1, tLocal, g.world.horizonY);
        const art = makeArtPose({
          hipLiftY: p25.verticalLiftNorm,
          squashY: p25.squashY,
          squashX: p25.squashX,
          torsoLeanRad: p25.bodyLeanRad,
          headTiltRad: p25.headTiltRad,
          leftArmAngle: p25.leftArmSwing,
          rightArmAngle: p25.rightArmSwing,
          leftLegStride: p25.leftLegPhase,
          rightLegStride: p25.rightLegPhase,
          leftFootLift: p25.leftFootLift,
          rightFootLift: p25.rightFootLift,
          facing: p25.facing,
        });
        blendCrossShotContinuityInPlace(
          art,
          bnd.prevShotEndPoseByActor[leadId],
          p25.tPoseSec ?? tLocal,
          0.18
        );
        const propRes = evaluatePropWorldState({
          propId: 'ball',
          events: s1.beatEvents ?? [],
          tSec: tLocal,
          terrain: terr,
          boundarySnapshot: bnd.propContinuity.ball ?? null,
          world: g.world,
        });
        const buckets = sortDepthBucketsGlobal(
          buildGlobalDepthBuckets(
            [
              {
                actorId: leadId,
                groundX: p25.groundX,
                groundY: p25.groundY,
                vx: 0,
                vy: 0,
                scale: 1,
                facing: p25.facing,
                viewYawRad: 0.25,
                headWorldPos: { x: p25.groundX, y: 0.42 },
                activeGesture: 'point-at-target',
              },
              {
                actorId: actor2.id,
                groundX: 0.65,
                groundY: 0.805,
                vx: 0,
                vy: 0,
                scale: 0.9,
                facing: -1,
                viewYawRad: -0.25,
                headWorldPos: { x: 0.65, y: 0.46 },
              },
            ],
            [propRes.drawPrimitive],
            []
          ),
          bnd.depthOrderTieBreak
        );
        const skinned: EvaluatedSkinnedPose = evaluateConformingSkinnedMesh(
          mesh,
          anatomy,
          art,
          { x: 100, y: 100, w: 200, h: 240 },
          null,
          undefined,
          false,
          undefined,
          null,
          propRes.propArmState
        );
        return {
          p25,
          art,
          propRes,
          bucketOrder: buckets.map((b) => b.bucketKey),
          positions: Array.from(skinned.positions),
        };
      };

      for (const tLocal of [0.08, 0.55]) {
        const seq = evalScene1At(graph, boundary, terrainSeq, tLocal);
        const cold = evalScene1At(parsedGraph, serializedBoundary, terrainCold, tLocal);

        expect(Math.abs(cold.p25.groundX - seq.p25.groundX)).toBeLessThan(1e-5);
        expect(Math.abs(cold.art.torsoLeanRad - seq.art.torsoLeanRad)).toBeLessThan(1e-5);
        expect(Math.abs(cold.art.leftArmAngle - seq.art.leftArmAngle)).toBeLessThan(1e-5);
        expect(Math.abs(cold.propRes.worldX - seq.propRes.worldX)).toBeLessThan(1e-5);
        expect(Math.abs(cold.propRes.worldY - seq.propRes.worldY)).toBeLessThan(1e-5);
        expect(Math.abs(cold.propRes.attachAlpha - seq.propRes.attachAlpha)).toBeLessThan(1e-5);
        expect(cold.bucketOrder).toEqual(seq.bucketOrder);
        for (let i = 0; i < seq.positions.length; i++) {
          expect(Math.abs(cold.positions[i] - seq.positions[i])).toBeLessThan(1e-5);
        }
      }

      // Bonus check: dialogue cue extraction + custom prop registration
      const cues = extractDialogueGestureCues(
        [
          { t: 0.1, energy: 0.82, viseme: 'AA' },
          { t: 0.5, energy: 0.55, viseme: 'OH' },
        ],
        'Gerçekten mi?! Dur...',
        'hero',
        0
      );
      expect(cues.length).toBeGreaterThanOrEqual(2);
      const customId = registerExtractedProp('wand', {
        gripUV: { x: 0.5, y: 0.85 },
        tipUV: { x: 0.5, y: 0.05 },
        bboxNorm: { w: 0.04, h: 0.22 },
      });
      expect(getPropDefinition(customId).id).toBe('custom:wand');
    });
  });

  describe('Gate 2 Permanent Regressions (Passing-Lane Exit Ramp, High-Overshoot Settle & Stepped/Continuity Cache)', () => {
    it('1. Passing-Lane exit-ramp continuity: 2 opposite-X actors after hug contact exhibit < 0.005 frame-to-frame groundX/groundY delta across t = 1.0 -> 2.0', () => {
      const actors: ActorCapsuleState[] = [
        {
          actorId: 'a1',
          groundX: 0.48,
          groundY: 0.8,
          vx: 0.15,
          vy: 0,
          scale: 1,
          facing: 1,
          viewYawRad: 0.25,
          headWorldPos: { x: 0.48, y: 0.42 },
        },
        {
          actorId: 'a2',
          groundX: 0.52,
          groundY: 0.8,
          vx: -0.15,
          vy: 0,
          scale: 1,
          facing: -1,
          viewYawRad: -0.25,
          headWorldPos: { x: 0.52, y: 0.42 },
        },
      ];
      const hugBeats: BeatEvent[] = [
        {
          id: 'hug-exit-test',
          actorId: 'a1',
          startSec: 0.2,
          endSec: 1.0,
          interactionSpec: {
            primitive: 'hug',
            sourceActorId: 'a1',
            targetActorId: 'a2',
          },
        },
      ];

      let prev = solveMultiActorCapsulesAndContacts(actors, hugBeats, 1.0);
      let maxJump = 0;
      for (let step = 1; step <= 60; step++) {
        const t = 1.0 + step / 60;
        const curr = solveMultiActorCapsulesAndContacts(actors, hugBeats, t);
        for (const id of ['a1', 'a2'] as const) {
          const dx = Math.abs(curr.correctionsByActor[id].groundX - prev.correctionsByActor[id].groundX);
          const dy = Math.abs(curr.correctionsByActor[id].groundY - prev.correctionsByActor[id].groundY);
          if (dx > maxJump) maxJump = dx;
          if (dy > maxJump) maxJump = dy;
          expect(dx).toBeLessThan(0.005);
          expect(dy).toBeLessThan(0.005);
        }
        prev = curr;
      }
      expect(maxJump).toBeLessThan(0.005);
    });

    it('2. Overdamped zeta > 1 high-overshoot settle: |u(p4=0.85) - 1| <= 0.012 and u(T4) === 1.000 across (1.6, 0.55), (1.6, 1.2) & (3.5, 0.55)', () => {
      const cases = [
        { zeta: 1.6, rOv: 0.55 },
        { zeta: 1.6, rOv: 1.2 },
        { zeta: 3.5, rOv: 0.55 },
      ] as const;

      const tAnt = 0.05;
      const tImp = 0.15;
      const tOv = 0.25;
      const tSettle = 0.3;
      const t3 = tAnt + tImp + tOv;

      for (const { zeta, rOv } of cases) {
        const s85 = evaluateFivePhaseTimingEnvelope({
          localSec: t3 + 0.85 * tSettle,
          startSec: 0,
          endSec: 1.5,
          action: 'impulse',
          curve: 'ease-in-out',
          anticipationSec: tAnt,
          impulseSec: tImp,
          overshootSec: tOv,
          settleSec: tSettle,
          overshootRatio: rOv,
          dampingZeta: zeta,
        });
        expect(Math.abs(s85.u - 1)).toBeLessThanOrEqual(0.012);

        const sEnd = evaluateFivePhaseTimingEnvelope({
          localSec: t3 + tSettle,
          startSec: 0,
          endSec: 1.5,
          action: 'impulse',
          curve: 'ease-in-out',
          anticipationSec: tAnt,
          impulseSec: tImp,
          overshootSec: tOv,
          settleSec: tSettle,
          overshootRatio: rOv,
          dampingZeta: zeta,
        });
        expect(sEnd.u).toBe(1);
        expect(sEnd.phase).toBe(5);
      }
    });

    it('3. prepare25DActorPassData preserves stepped subframe multi-actor pose deltas and bypasses cache when prevShotEndPose is active (< 0.18s)', () => {
      class LocalImageData {
        data: Uint8ClampedArray;
        width: number;
        height: number;
        constructor(a: number | Uint8ClampedArray, b: number, c?: number) {
          if (typeof a === 'number') {
            this.width = a;
            this.height = b;
            this.data = new Uint8ClampedArray(a * b * 4);
          } else {
            this.data = a;
            this.width = b;
            this.height = c ?? Math.floor(a.length / (b * 4));
          }
        }
      }
      class LocalCtx2D {
        fillStyle: string | object = '#000';
        strokeStyle: string | object = '#000';
        lineWidth = 1;
        lineCap = 'butt';
        lineJoin = 'miter';
        font = '12px sans-serif';
        textAlign = 'left';
        textBaseline = 'alphabetic';
        globalAlpha = 1;
        globalCompositeOperation = 'source-over';
        imageSmoothingEnabled = true;
        constructor(public canvas: LocalCanvas) {}
        save() {}
        restore() {}
        translate() {}
        rotate() {}
        scale() {}
        transform() {}
        setTransform() {}
        resetTransform() {}
        beginPath() {}
        closePath() {}
        moveTo() {}
        lineTo() {}
        quadraticCurveTo() {}
        bezierCurveTo() {}
        arc() {}
        ellipse() {}
        rect() {}
        roundRect() {}
        clip() {}
        fill() {}
        stroke() {}
        clearRect() {}
        fillRect() {}
        strokeRect() {}
        setLineDash() {}
        fillText() {}
        measureText(txt: string) {
          return { width: txt.length * 7 };
        }
        drawImage() {}
        createLinearGradient() {
          return { addColorStop: () => {} };
        }
        createRadialGradient() {
          return { addColorStop: () => {} };
        }
        createPattern() {
          return {};
        }
        createImageData(w: number, h: number) {
          return new LocalImageData(w, h);
        }
        getImageData(sx: number, sy: number, sw: number, sh: number) {
          const out = new Uint8ClampedArray(sw * sh * 4);
          for (let y = 0; y < sh; y++) {
            const srcY = sy + y;
            if (srcY < 0 || srcY >= this.canvas.height) continue;
            for (let x = 0; x < sw; x++) {
              const srcX = sx + x;
              if (srcX < 0 || srcX >= this.canvas.width) continue;
              const so = (srcY * this.canvas.width + srcX) * 4;
              const doff = (y * sw + x) * 4;
              out[doff] = this.canvas.pixels[so];
              out[doff + 1] = this.canvas.pixels[so + 1];
              out[doff + 2] = this.canvas.pixels[so + 2];
              out[doff + 3] = this.canvas.pixels[so + 3];
            }
          }
          return new LocalImageData(out, sw, sh);
        }
        putImageData() {}
      }
      class LocalCanvas {
        width: number;
        height: number;
        pixels: Uint8ClampedArray;
        private ctx2d: LocalCtx2D;
        constructor(w = 200, h = 240, initPixels?: Uint8ClampedArray) {
          this.width = w;
          this.height = h;
          this.pixels = initPixels ? new Uint8ClampedArray(initPixels) : new Uint8ClampedArray(w * h * 4);
          this.ctx2d = new LocalCtx2D(this);
        }
        getContext(kind: string) {
          return kind === '2d' ? this.ctx2d : null;
        }
      }

      const prevDocDesc = Object.getOwnPropertyDescriptor(globalThis, 'document');
      const prevImgDesc = Object.getOwnPropertyDescriptor(globalThis, 'ImageData');

      try {
        Object.defineProperty(globalThis, 'ImageData', {
          value: LocalImageData,
          configurable: true,
          writable: true,
        });
        Object.defineProperty(globalThis, 'document', {
          value: {
            createElement: (tag: string) => (tag === 'canvas' ? new LocalCanvas(128, 128) : {}),
          },
          configurable: true,
          writable: true,
        });

        const baseGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
        const heroRgba = makeConformingHeroRgba(200, 240);
        const charCanvas = new LocalCanvas(200, 240, heroRgba) as unknown as HTMLCanvasElement;
        const actor: FilmActor = {
          ...baseGraph.actor,
          id: 'actor-gate2-reg',
          sourceW: 200,
          sourceH: 240,
        };
        const world = makeTestWorld({ setId: 'golden-hill' });
        const shot = makeTestShot({
          id: 'shot-gate2-reg',
          timingMode: 'on2s-12fps',
          action: 'walk-hero',
          durationSec: 2.0,
          motionPath: [
            { x: 0.2, y: 0.8 },
            { x: 0.7, y: 0.8 },
          ],
        });

        // 3a: Off-grid timeSec = 0.28 -> poseTimeSec = 0.25 (|0.25 - 0.28| = 0.03 > 1e-3)
        const offGridSec = 0.28;
        const basePose = evaluateCharacterPose25D(shot, offGridSec, world.horizonY);
        expect(basePose.tPoseSec).toBeCloseTo(0.25, 6);
        const multiPose = {
          ...basePose,
          eyeLeadY: -0.42,
          groundX: basePose.groundX + 0.035,
          verticalLiftNorm: basePose.verticalLiftNorm + 0.075,
        };
        const preparedStepped = prepare25DActorPassData(
          0,
          charCanvas,
          200,
          240,
          actor,
          world,
          shot,
          multiPose,
          1280,
          720,
          offGridSec,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { preferGpuSkinning: true, submitWebGL2: false }
        );
        expect(preparedStepped.pose.tPoseSec).toBeCloseTo(0.25, 6);
        expect(preparedStepped.pose.eyeLeadY).toBe(-0.42);
        expect(preparedStepped.pose.groundX).toBe(multiPose.groundX);
        expect(preparedStepped.pose.verticalLiftNorm).toBe(multiPose.verticalLiftNorm);

        // 3b: Same (actor.id, shot.id) slot at poseTimeSec = 0 (< 0.18s) without then with prevShotEndPose
        const tEntry = 0.05; // on 12fps -> tPoseSec = 0.0
        const entryPose = evaluateCharacterPose25D(shot, tEntry, world.horizonY);
        const withoutPrev = prepare25DActorPassData(
          0,
          charCanvas,
          200,
          240,
          actor,
          world,
          shot,
          entryPose,
          1280,
          720,
          tEntry,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { preferGpuSkinning: true, submitWebGL2: false }
        );
        const withPrev = prepare25DActorPassData(
          0,
          charCanvas,
          200,
          240,
          actor,
          world,
          shot,
          entryPose,
          1280,
          720,
          tEntry,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          {
            preferGpuSkinning: true,
            submitWebGL2: false,
            prevShotEndPose: {
              groundX: entryPose.groundX,
              groundY: entryPose.groundY,
              facing: 1,
              hipLiftY: 0.15,
              squashY: 1.32,
              squashX: 1 / 1.32,
              torsoLeanRad: 0.52,
              chestCounterRad: -0.1,
              headTiltRad: 0.25,
              headTurnX: 0.2,
              leftArmAngle: 1.15,
              rightArmAngle: -0.85,
              leftLegStride: 0.4,
              rightLegStride: -0.4,
              leftFootLift: 0.2,
              rightFootLift: 0,
            },
          }
        );

        const bonesA = withoutPrev.gpuActorDraw?.gpuBones ?? [];
        const bonesB = withPrev.gpuActorDraw?.gpuBones ?? [];
        expect(bonesA.length).toBeGreaterThan(3);
        expect(bonesB.length).toBe(bonesA.length);
        const maxRotDiff = Math.max(
          Math.abs(bonesB[1].rotRad - bonesA[1].rotRad),
          Math.abs(bonesB[3].rotRad - bonesA[3].rotRad)
        );
        expect(maxRotDiff).toBeGreaterThan(0.15);
      } finally {
        if (prevDocDesc) Object.defineProperty(globalThis, 'document', prevDocDesc);
        else delete (globalThis as Record<string, unknown>).document;
        if (prevImgDesc) Object.defineProperty(globalThis, 'ImageData', prevImgDesc);
        else delete (globalThis as Record<string, unknown>).ImageData;
      }
    });
  });

  describe('Madde 9 Permanent Regressions (Multi-Actor Z-Interleaving, prevEyeLeadX Cache Bust & Puddle/Roughness Reflection Gating)', () => {
    function createInstrumentedCanvasEnv() {
      let nextCanvasId = 1;
      const allCanvases: TrackedCanvas[] = [];

      class TrackedImageData {
        data: Uint8ClampedArray;
        width: number;
        height: number;
        constructor(a: number | Uint8ClampedArray, b: number, c?: number) {
          if (typeof a === 'number') {
            this.width = a;
            this.height = b;
            this.data = new Uint8ClampedArray(a * b * 4);
          } else {
            this.data = a;
            this.width = b;
            this.height = c ?? Math.floor(a.length / (b * 4));
          }
        }
      }

      interface DrawImageRecord {
        src: TrackedCanvas;
        globalAlpha: number;
        dx: number;
        dy: number;
        dw: number;
        dh: number;
      }

      class TrackedCtx2D {
        fillStyle: string | object = '#000';
        strokeStyle: string | object = '#000';
        lineWidth = 1;
        lineCap = 'butt';
        lineJoin = 'miter';
        font = '12px sans-serif';
        textAlign = 'left';
        textBaseline = 'alphabetic';
        globalAlpha = 1;
        globalCompositeOperation = 'source-over';
        imageSmoothingEnabled = true;
        private alphaStack: number[] = [];

        constructor(public canvas: TrackedCanvas) {}
        save() {
          this.alphaStack.push(this.globalAlpha);
        }
        restore() {
          const prev = this.alphaStack.pop();
          if (prev !== undefined) this.globalAlpha = prev;
        }
        translate() {}
        rotate() {}
        scale(_sx: number, sy: number) {
          if (sy < 0) this.canvas.negativeScaleYCount += 1;
        }
        transform() {}
        setTransform() {}
        resetTransform() {}
        beginPath() {}
        closePath() {}
        moveTo() {}
        lineTo() {}
        quadraticCurveTo() {}
        bezierCurveTo() {}
        arc() {
          this.canvas.opLog.push({ kind: 'arc', fillStyle: String(this.fillStyle), strokeStyle: String(this.strokeStyle) });
        }
        ellipse() {}
        rect() {}
        roundRect() {}
        clip() {}
        fill() {
          this.canvas.opLog.push({ kind: 'fill', fillStyle: String(this.fillStyle) });
        }
        stroke() {
          this.canvas.opLog.push({ kind: 'stroke', strokeStyle: String(this.strokeStyle) });
        }
        clearRect(x = 0, y = 0, w = this.canvas.width, h = this.canvas.height) {
          if (x <= 0 && y <= 0 && w >= this.canvas.width && h >= this.canvas.height) {
            this.canvas.pixels.fill(0);
          }
        }
        fillRect() {
          this.canvas.opLog.push({ kind: 'fillRect', fillStyle: String(this.fillStyle) });
        }
        strokeRect() {
          this.canvas.opLog.push({ kind: 'strokeRect', strokeStyle: String(this.strokeStyle) });
        }
        setLineDash() {}
        fillText() {}
        measureText(txt: string) {
          return { width: txt.length * 7 };
        }
        drawImage(src: TrackedCanvas, ...rest: number[]) {
          if (!src || typeof src !== 'object') return;
          if (src.putImageDataCount > 0 || src.lineageSource) {
            this.canvas.lineageSource = src.putImageDataCount > 0 ? src : src.lineageSource;
          }
          const sx = rest.length >= 8 ? rest[0] : 0;
          const sy = rest.length >= 8 ? rest[1] : 0;
          const sw = rest.length >= 8 ? rest[2] : src.width;
          const sh = rest.length >= 8 ? rest[3] : src.height;
          const dx = rest.length >= 8 ? rest[4] : (rest[0] ?? 0);
          const dy = rest.length >= 8 ? rest[5] : (rest[1] ?? 0);
          const dw = rest.length >= 8 ? rest[6] : (rest[2] ?? src.width);
          const dh = rest.length >= 8 ? rest[7] : (rest[3] ?? src.height);
          if (src.pixels && dw > 0 && dh > 0 && sw > 0 && sh > 0) {
            const idw = Math.round(dw);
            const idh = Math.round(dh);
            const idx0 = Math.round(dx);
            const idy0 = Math.round(dy);
            for (let y = 0; y < idh; y++) {
              const dstY = idy0 + y;
              if (dstY < 0 || dstY >= this.canvas.height) continue;
              const srcY = Math.min(src.height - 1, Math.max(0, Math.floor(sy + (y / idh) * sh)));
              for (let x = 0; x < idw; x++) {
                const dstX = idx0 + x;
                if (dstX < 0 || dstX >= this.canvas.width) continue;
                const srcX = Math.min(src.width - 1, Math.max(0, Math.floor(sx + (x / idw) * sw)));
                const so = (srcY * src.width + srcX) * 4;
                const a = src.pixels[so + 3];
                if (a > 0) {
                  const doff = (dstY * this.canvas.width + dstX) * 4;
                  this.canvas.pixels[doff] = src.pixels[so];
                  this.canvas.pixels[doff + 1] = src.pixels[so + 1];
                  this.canvas.pixels[doff + 2] = src.pixels[so + 2];
                  this.canvas.pixels[doff + 3] = a;
                }
              }
            }
          }
          const rec: DrawImageRecord = {
            src,
            globalAlpha: this.globalAlpha,
            dx,
            dy,
            dw,
            dh,
          };
          this.canvas.drawImages.push(rec);
          this.canvas.opLog.push({ kind: 'drawImage', drawImage: rec });
        }
        createLinearGradient() {
          return { addColorStop: () => {} };
        }
        createRadialGradient() {
          return { addColorStop: () => {} };
        }
        createPattern() {
          return {};
        }
        createImageData(w: number, h: number) {
          return new TrackedImageData(w, h);
        }
        getImageData(sx: number, sy: number, sw: number, sh: number) {
          const out = new Uint8ClampedArray(sw * sh * 4);
          for (let y = 0; y < sh; y++) {
            const srcY = sy + y;
            if (srcY < 0 || srcY >= this.canvas.height) continue;
            for (let x = 0; x < sw; x++) {
              const srcX = sx + x;
              if (srcX < 0 || srcX >= this.canvas.width) continue;
              const so = (srcY * this.canvas.width + srcX) * 4;
              const doff = (y * sw + x) * 4;
              out[doff] = this.canvas.pixels[so];
              out[doff + 1] = this.canvas.pixels[so + 1];
              out[doff + 2] = this.canvas.pixels[so + 2];
              out[doff + 3] = this.canvas.pixels[so + 3];
            }
          }
          return new TrackedImageData(out, sw, sh);
        }
        putImageData(imgData: TrackedImageData, dx = 0, dy = 0) {
          this.canvas.putImageDataCount += 1;
          for (let y = 0; y < imgData.height; y++) {
            const dstY = dy + y;
            if (dstY < 0 || dstY >= this.canvas.height) continue;
            for (let x = 0; x < imgData.width; x++) {
              const dstX = dx + x;
              if (dstX < 0 || dstX >= this.canvas.width) continue;
              const so = (y * imgData.width + x) * 4;
              const doff = (dstY * this.canvas.width + dstX) * 4;
              this.canvas.pixels[doff] = imgData.data[so];
              this.canvas.pixels[doff + 1] = imgData.data[so + 1];
              this.canvas.pixels[doff + 2] = imgData.data[so + 2];
              this.canvas.pixels[doff + 3] = imgData.data[so + 3];
            }
          }
        }
      }

      type OpEntry =
        | { kind: 'fill'; fillStyle: string }
        | { kind: 'stroke'; strokeStyle: string }
        | { kind: 'arc'; fillStyle: string; strokeStyle: string }
        | { kind: 'fillRect'; fillStyle: string }
        | { kind: 'strokeRect'; strokeStyle: string }
        | { kind: 'drawImage'; drawImage: DrawImageRecord };

      class TrackedCanvas {
        readonly canvasId: number;
        private _width: number;
        private _height: number;
        pixels: Uint8ClampedArray;
        drawImages: DrawImageRecord[] = [];
        opLog: OpEntry[] = [];
        putImageDataCount = 0;
        negativeScaleYCount = 0;
        lineageSource: TrackedCanvas | null = null;
        private ctx2d: TrackedCtx2D;

        constructor(w = 200, h = 240, initPixels?: Uint8ClampedArray) {
          this.canvasId = nextCanvasId++;
          this._width = w;
          this._height = h;
          this.pixels = initPixels ? new Uint8ClampedArray(initPixels) : new Uint8ClampedArray(w * h * 4);
          this.ctx2d = new TrackedCtx2D(this);
          allCanvases.push(this);
        }
        get width() {
          return this._width;
        }
        set width(v: number) {
          const nv = Math.max(0, Math.floor(v));
          if (nv !== this._width) {
            this._width = nv;
            this.pixels = new Uint8ClampedArray(this._width * this._height * 4);
          }
        }
        get height() {
          return this._height;
        }
        set height(v: number) {
          const nv = Math.max(0, Math.floor(v));
          if (nv !== this._height) {
            this._height = nv;
            this.pixels = new Uint8ClampedArray(this._width * this._height * 4);
          }
        }
        getContext(kind: string) {
          return kind === '2d' ? this.ctx2d : null;
        }
      }

      const prevDocDesc = Object.getOwnPropertyDescriptor(globalThis, 'document');
      const prevImgDesc = Object.getOwnPropertyDescriptor(globalThis, 'ImageData');

      Object.defineProperty(globalThis, 'ImageData', {
        value: TrackedImageData,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, 'document', {
        value: {
          createElement: (tag: string) => (tag === 'canvas' ? new TrackedCanvas(128, 128) : {}),
        },
        configurable: true,
        writable: true,
      });

      const restore = () => {
        if (prevDocDesc) Object.defineProperty(globalThis, 'document', prevDocDesc);
        else delete (globalThis as Record<string, unknown>).document;
        if (prevImgDesc) Object.defineProperty(globalThis, 'ImageData', prevImgDesc);
        else delete (globalThis as Record<string, unknown>).ImageData;
      };

      return { TrackedCanvas, allCanvases, restore };
    }

    function countOpaquePixels(pixels: Uint8ClampedArray): { count: number; checksum: number } {
      let count = 0;
      let checksum = 0;
      for (let i = 3; i < pixels.length; i += 4) {
        if (pixels[i] > 16) {
          count += 1;
          checksum = (checksum + pixels[i - 3] * 3 + pixels[i - 2] * 5 + pixels[i - 1] * 7 + (i & 255)) >>> 0;
        }
      }
      return { count, checksum };
    }

    it('1. Multi-actor hug Z-interleaving (arm_back / body_no_arms / arm_front + prop_quad + collider_slice) & layerFilter scratch isolation', () => {
      const env = createInstrumentedCanvasEnv();
      try {
        const baseGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
        const heroRgbaA = makeConformingHeroRgba(200, 240);
        const heroRgbaB = makeConformingHeroRgba(200, 240);
        // Tint actor B slightly differently so pixel buffers are also distinguishable if needed
        for (let i = 0; i < heroRgbaB.length; i += 4) {
          if (heroRgbaB[i + 3] > 0) {
            heroRgbaB[i] = Math.min(255, heroRgbaB[i] + 20);
          }
        }

        const charCanvasA = new env.TrackedCanvas(200, 240, heroRgbaA);
        const charCanvasB = new env.TrackedCanvas(200, 240, heroRgbaB);

        const actorA: FilmActor = {
          ...baseGraph.actor,
          id: 'hug-actor-a',
          sourceW: 200,
          sourceH: 240,
          scale: 1.0,
        };
        const actorB: FilmActor = {
          ...baseGraph.actor,
          id: 'hug-actor-b',
          sourceW: 200,
          sourceH: 240,
          scale: 0.85,
        };

        const world = makeTestWorld({ setId: 'golden-hill' });
        const singleShot = makeTestShot({
          id: 'shot-layer-filter-isolation',
          action: 'idle-breathe',
          viewYawDeg: 35,
          timingMode: 'smooth-24fps',
        });
        const singlePose = evaluateCharacterPose25D(singleShot, 0.25, world.horizonY);

        // 1a: prepare25DActorPassData with layerFilter isolates distinct pixel subsets without scratch collisions
        const armBack = prepare25DActorPassData(
          0,
          charCanvasA as unknown as HTMLCanvasElement,
          200,
          240,
          actorA,
          world,
          singleShot,
          singlePose,
          1280,
          720,
          0.25,
          0,
          undefined,
          undefined,
          35,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'arm_back' }
        );
        const bodyNoArms = prepare25DActorPassData(
          0,
          charCanvasA as unknown as HTMLCanvasElement,
          200,
          240,
          actorA,
          world,
          singleShot,
          singlePose,
          1280,
          720,
          0.25,
          0,
          undefined,
          undefined,
          35,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'body_no_arms' }
        );
        const armFront = prepare25DActorPassData(
          0,
          charCanvasA as unknown as HTMLCanvasElement,
          200,
          240,
          actorA,
          world,
          singleShot,
          singlePose,
          1280,
          720,
          0.25,
          0,
          undefined,
          undefined,
          35,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'arm_front' }
        );

        expect(armBack.charBuf).not.toBe(bodyNoArms.charBuf);
        expect(bodyNoArms.charBuf).not.toBe(armFront.charBuf);
        expect(armBack.charBuf).not.toBe(armFront.charBuf);

        const statsBack = countOpaquePixels((armBack.charBuf as unknown as InstanceType<typeof env.TrackedCanvas>).pixels);
        const statsBody = countOpaquePixels((bodyNoArms.charBuf as unknown as InstanceType<typeof env.TrackedCanvas>).pixels);
        const statsFront = countOpaquePixels((armFront.charBuf as unknown as InstanceType<typeof env.TrackedCanvas>).pixels);

        expect(statsBack.count).toBeGreaterThan(0);
        expect(statsBody.count).toBeGreaterThan(statsBack.count);
        expect(statsBody.count).toBeGreaterThan(statsFront.count);
        expect(statsFront.count).toBeGreaterThan(0);
        expect(statsBack.checksum).not.toBe(statsBody.checksum);
        expect(statsFront.checksum).not.toBe(statsBody.checksum);
        expect(statsBack.checksum).not.toBe(statsFront.checksum);

        // 1b: render25DFilmFrame with 2 actors performing hug + prop_quad + collider_slice
        const benchCollider: SceneColliderSpec = {
          id: 'bench-hug-z',
          kind: 'seat',
          groundX: 0.5,
          groundY: 0.805,
          widthNorm: 0.34,
          heightNorm: 0.14,
          seatTopY: 0.74,
          backrestX: 0.38,
        };
        const hugShot = makeTestShot({
          id: 'shot-hug-z-interleave',
          timingMode: 'smooth-24fps',
          action: 'idle-breathe',
          durationSec: 2.0,
          motionPath: [
            { x: 0.48, y: 0.80 },
            { x: 0.48, y: 0.80 },
          ],
          actorTracks: {
            [actorA.id]: {
              actorId: actorA.id,
              action: 'idle-breathe',
              emotion: 'neutral',
              motionPath: [
                { x: 0.48, y: 0.80 },
                { x: 0.48, y: 0.80 },
              ],
              viewYawDeg: 35,
            },
            [actorB.id]: {
              actorId: actorB.id,
              action: 'idle-breathe',
              emotion: 'neutral',
              motionPath: [
                { x: 0.53, y: 0.81 },
                { x: 0.53, y: 0.81 },
              ],
              viewYawDeg: -35,
            },
          },
          beatEvents: [
            {
              id: 'beat-hug-z',
              actorId: actorA.id,
              startSec: 0.1,
              endSec: 1.5,
              interactionSpec: {
                primitive: 'hug',
                sourceActorId: actorA.id,
                targetActorId: actorB.id,
              },
              propSpec: {
                propId: 'glowing-letter',
                op: 'hold',
                socket: 'hand_r',
                targetActorId: actorA.id,
              },
            },
          ],
          sceneColliders: [benchCollider],
        });

        const hugGraph: FilmProjectGraph = {
          ...baseGraph,
          actor: actorA,
          actors: [actorA, actorB],
          world,
          shots: [hugShot],
        };

        const mainCanvas = new env.TrackedCanvas(1280, 720);
        const mainCtx = mainCanvas.getContext('2d')! as unknown as CanvasRenderingContext2D;

        render25DFilmFrame(mainCtx, hugGraph, hugShot, 0.5, 1280, 720, {
          actorSource: charCanvasA as unknown as HTMLCanvasElement,
          extraActorSources: new Map([[actorB.id, charCanvasB as unknown as HTMLCanvasElement]]),
          forceCpuRaster: true,
        });

        // Collect Pass 3 actor drawImage calls (sources that came from CPU rasterizer putImageData),
        // collider fillRect calls (bench slices), and prop draw ops
        const actorDrawsInOrder: Array<{
          actorTag: 'A' | 'B';
          pixelCount: number;
          opIndex: number;
        }> = [];
        const colliderRectOps: number[] = [];
        const propLetterFillOps: number[] = [];
        const propWaxSealArcOps: number[] = [];

        for (let i = 0; i < mainCanvas.opLog.length; i++) {
          const op = mainCanvas.opLog[i];
          if (op.kind === 'fill' && op.fillStyle === '#FFFDF5') {
            // drawPropPrimitivesCanvas2D glowing-letter paper fill
            propLetterFillOps.push(i);
          } else if (op.kind === 'arc' && propLetterFillOps.length > 0 && actorDrawsInOrder.length > 0) {
            // glowing-letter wax seal arc emitted right after the #FFFDF5 letter fill in Pass 3
            propWaxSealArcOps.push(i);
          } else if (op.kind === 'fillRect') {
            // Bench collider slices use dna.accentColor or '#8C6239' / '#5C4033' after ground shadows
            if (actorDrawsInOrder.length > 0 || colliderRectOps.length > 0) {
              colliderRectOps.push(i);
            }
          } else if (op.kind === 'drawImage') {
            const src = op.drawImage.src;
            const origin = src.putImageDataCount > 0 ? src : src.lineageSource;
            if (!origin) continue;
            const pCount = countOpaquePixels(origin.pixels).count;
            if (pCount === 0) continue;
            // actorA has scale 1.0 (larger buffer height ~420px), actorB has scale 0.85 (smaller buffer height ~360px)
            const actorTag: 'A' | 'B' = origin.height >= 400 ? 'A' : 'B';
            actorDrawsInOrder.push({ actorTag, pixelCount: pCount, opIndex: i });
          }
        }

        // In hug, each actor splits into arm_back + body_no_arms + arm_front (3 slices each = 6 actor draws)
        expect(actorDrawsInOrder.length).toBeGreaterThanOrEqual(4);
        const aIndices = actorDrawsInOrder
          .map((d, idx) => (d.actorTag === 'A' ? idx : -1))
          .filter((idx) => idx >= 0);
        const bIndices = actorDrawsInOrder
          .map((d, idx) => (d.actorTag === 'B' ? idx : -1))
          .filter((idx) => idx >= 0);
        expect(aIndices.length).toBeGreaterThanOrEqual(2);
        expect(bIndices.length).toBeGreaterThanOrEqual(2);

        // Verify true Z-interleaving (NOT all A before all B, and NOT all B before all A)
        const maxA = Math.max(...aIndices);
        const minA = Math.min(...aIndices);
        const maxB = Math.max(...bIndices);
        const minB = Math.min(...bIndices);
        const isInterleaved = minA < maxB && minB < maxA;
        expect(isInterleaved).toBe(true);

        // Verify collider slices were drawn in Pass 3
        expect(colliderRectOps.length).toBeGreaterThanOrEqual(1);

        // Verify glowing-letter prop_quad was actually drawn during Pass 3
        expect(propLetterFillOps.length).toBeGreaterThanOrEqual(1);
        expect(propWaxSealArcOps.length).toBeGreaterThanOrEqual(1);
      } finally {
        env.restore();
      }
    }, 20_000);

    it('2. prevEyeLeadX stepped cache bust: unchanged cadenceIntervalIndex re-renders when eyeLeadX shifts > 0.005', () => {
      const env = createInstrumentedCanvasEnv();
      try {
        const baseGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
        const heroRgba = makeConformingHeroRgba(200, 240);
        const charCanvas = new env.TrackedCanvas(200, 240, heroRgba);
        const actor: FilmActor = {
          ...baseGraph.actor,
          id: 'actor-eye-bust-test',
          sourceW: 200,
          sourceH: 240,
        };
        const world = makeTestWorld({ setId: 'golden-hill' });
        const shot = makeTestShot({
          id: 'shot-eye-bust-test',
          timingMode: 'on2s-12fps',
          action: 'idle-breathe',
          durationSec: 2.0,
          motionPath: [
            { x: 0.4, y: 0.8 },
            { x: 0.4, y: 0.8 },
          ],
        });

        // 2a: Direct prepare25DActorPassData cache hit vs > 0.005 eyeLeadX bust within same cadenceIntervalIndex
        const t1 = 0.25; // 12fps frame 3
        const t2 = 0.28; // same 12fps frame 3 (tPoseSec = 0.25)
        const basePose = evaluateCharacterPose25D(shot, t1, world.horizonY);
        const poseNeutralEye = { ...basePose, eyeLeadX: 0.0, mouthOpen: 0, blink: 0 };

        const pass1 = prepare25DActorPassData(
          5,
          charCanvas as unknown as HTMLCanvasElement,
          200,
          240,
          actor,
          world,
          shot,
          poseNeutralEye,
          1280,
          720,
          t1,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'all' }
        );
        const trackedBuf = pass1.charBuf as unknown as InstanceType<typeof env.TrackedCanvas>;
        expect(trackedBuf.putImageDataCount).toBe(1);

        // Same cadenceIntervalIndex + eyeLeadX delta 0.002 <= 0.005 -> should hit stepped cache (0 new putImageData)
        const poseTinyEye = { ...basePose, eyeLeadX: 0.002, mouthOpen: 0, blink: 0 };
        prepare25DActorPassData(
          5,
          charCanvas as unknown as HTMLCanvasElement,
          200,
          240,
          actor,
          world,
          shot,
          poseTinyEye,
          1280,
          720,
          t2,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'all' }
        );
        expect(trackedBuf.putImageDataCount).toBe(1);

        // Same cadenceIntervalIndex + eyeLeadX shifted to 0.45 (> 0.005) -> MUST bust cache & re-render
        const poseShiftedEye = { ...basePose, eyeLeadX: 0.45, mouthOpen: 0, blink: 0 };
        const pass3 = prepare25DActorPassData(
          5,
          charCanvas as unknown as HTMLCanvasElement,
          200,
          240,
          actor,
          world,
          shot,
          poseShiftedEye,
          1280,
          720,
          t2,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'all' }
        );
        expect(trackedBuf.putImageDataCount).toBe(2);
        expect(pass3.pose.eyeLeadX).toBe(0.45);

        // When prevEyeLeadX differs from eyeLeadX by > 0.005, canCacheSteppedActorBuf is suppressed:
        // repeated calls with the SAME eyeLeadX (0.45) while prevEyeLeadX stays at 0.0 must re-render every time.
        prepare25DActorPassData(
          5,
          charCanvas as unknown as HTMLCanvasElement,
          200,
          240,
          actor,
          world,
          shot,
          poseShiftedEye,
          1280,
          720,
          t2,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'all', prevEyeLeadX: 0.0 }
        );
        expect(trackedBuf.putImageDataCount).toBe(3);

        prepare25DActorPassData(
          5,
          charCanvas as unknown as HTMLCanvasElement,
          200,
          240,
          actor,
          world,
          shot,
          poseShiftedEye,
          1280,
          720,
          t2,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'all', prevEyeLeadX: 0.0 }
        );
        expect(trackedBuf.putImageDataCount).toBe(4);

        // Once prevEyeLeadX catches up to the new eyeLeadX (0.45), caching resumes:
        // first call populates the stepped cache, second call with the same values hits the cache.
        prepare25DActorPassData(
          5,
          charCanvas as unknown as HTMLCanvasElement,
          200,
          240,
          actor,
          world,
          shot,
          poseShiftedEye,
          1280,
          720,
          t2,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'all', prevEyeLeadX: 0.45 }
        );
        expect(trackedBuf.putImageDataCount).toBe(5);

        prepare25DActorPassData(
          5,
          charCanvas as unknown as HTMLCanvasElement,
          200,
          240,
          actor,
          world,
          shot,
          poseShiftedEye,
          1280,
          720,
          t2,
          0,
          undefined,
          undefined,
          undefined,
          undefined,
          0,
          undefined,
          { forceCpuRaster: true, layerFilter: 'all', prevEyeLeadX: 0.45 }
        );
        expect(trackedBuf.putImageDataCount).toBe(5);

        // 2b: End-to-end render25DFilmFrame populates _filmPrevEyeLeadXMap and busts on liveOverride gaze shift
        const leadActorE2E: FilmActor = { ...actor, id: 'actor-eye-bust-e2e-lead' };
        const e2eShot = makeTestShot({
          id: 'shot-eye-bust-e2e',
          timingMode: 'on2s-12fps',
          action: 'idle-breathe',
          durationSec: 2.0,
          actorTracks: {
            [leadActorE2E.id]: {
              actorId: leadActorE2E.id,
              action: 'idle-breathe',
              emotion: 'neutral',
              motionPath: [
                { x: 0.35, y: 0.8 },
                { x: 0.35, y: 0.8 },
              ],
            },
            'actor-eye-bust-e2e-2': {
              actorId: 'actor-eye-bust-e2e-2',
              action: 'idle-breathe',
              emotion: 'neutral',
              motionPath: [
                { x: 0.65, y: 0.82 },
                { x: 0.65, y: 0.82 },
              ],
            },
          },
        });
        const actor2E2E: FilmActor = { ...actor, id: 'actor-eye-bust-e2e-2' };
        const e2eGraph: FilmProjectGraph = {
          ...baseGraph,
          actor: leadActorE2E,
          actors: [leadActorE2E, actor2E2E],
          world,
          shots: [e2eShot],
        };
        const mainCanvas = new env.TrackedCanvas(1280, 720);
        const mainCtx = mainCanvas.getContext('2d')! as unknown as CanvasRenderingContext2D;

        render25DFilmFrame(mainCtx, e2eGraph, e2eShot, t1, 1280, 720, {
          actorSource: charCanvas as unknown as HTMLCanvasElement,
          extraActorSources: new Map([[actor2E2E.id, charCanvas as unknown as HTMLCanvasElement]]),
          forceCpuRaster: true,
        });
        const screenDrawsBefore = env.allCanvases.reduce(
          (s, c) => s + (c !== mainCanvas ? c.drawImages.length : 0),
          0
        );
        expect(screenDrawsBefore).toBeGreaterThanOrEqual(2);

        // Same t2 (same cadenceIntervalIndex), liveOverride shifts headYawRad -> eyeLeadX shifts > 0.005
        render25DFilmFrame(mainCtx, e2eGraph, e2eShot, t2, 1280, 720, {
          actorSource: charCanvas as unknown as HTMLCanvasElement,
          extraActorSources: new Map([[actor2E2E.id, charCanvas as unknown as HTMLCanvasElement]]),
          forceCpuRaster: true,
          liveOverride: { headYawRad: 0.45 },
        });
        const screenDrawsAfter = env.allCanvases.reduce(
          (s, c) => s + (c !== mainCanvas ? c.drawImages.length : 0),
          0
        );
        expect(screenDrawsAfter).toBeGreaterThan(screenDrawsBefore);
      } finally {
        env.restore();
      }
    });

    it('3. isPointInPuddleMask / surface roughness reflection gating (LM-10) on rainy-alley, concert-stage & custom sets', () => {
      const env = createInstrumentedCanvasEnv();
      try {
        const baseGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
        const heroRgba = makeConformingHeroRgba(200, 240);
        const charCanvas = new env.TrackedCanvas(200, 240, heroRgba);
        const actor: FilmActor = {
          ...baseGraph.actor,
          id: 'actor-refl-gating',
          sourceW: 200,
          sourceH: 240,
        };

        const runReflectionProbe = (
          setId: FilmWorldConfig['setId'],
          gx: number,
          gz: number
        ) => {
          const world = makeTestWorld({ setId, weather: setId === 'rainy-alley' ? 'rain' : 'none' });
          const shot = makeTestShot({
            id: `shot-refl-${setId}-${gx}-${gz}`,
            timingMode: 'smooth-24fps',
            action: 'idle-breathe',
            motionPath: [
              { x: gx, y: gz },
              { x: gx, y: gz },
            ],
          });
          const graph: FilmProjectGraph = {
            ...baseGraph,
            actor,
            actors: [actor],
            world,
            shots: [shot],
          };
          const mainCanvas = new env.TrackedCanvas(1280, 720);
          const mainCtx = mainCanvas.getContext('2d')! as unknown as CanvasRenderingContext2D;

          render25DFilmFrame(mainCtx, graph, shot, 0.25, 1280, 720, {
            actorSource: charCanvas as unknown as HTMLCanvasElement,
            forceCpuRaster: true,
          });

          const reflDraws = mainCanvas.drawImages.filter(
            (d) => d.src.negativeScaleYCount >= 10
          );
          return {
            reflCount: reflDraws.length,
            alphas: reflDraws.map((d) => d.globalAlpha),
          };
        };

        // rainy-alley: inside puddle basin (0.54, 0.7144) vs dry cobble (0.10, 0.75)
        expect(isPointInPuddleMask(0.54, 0.7144, { setId: 'rainy-alley', weather: 'rain' })).toBe(true);
        expect(isPointInPuddleMask(0.10, 0.75, { setId: 'rainy-alley', weather: 'rain' })).toBe(false);

        const rainyWet = runReflectionProbe('rainy-alley', 0.54, 0.7144);
        const rainyDry = runReflectionProbe('rainy-alley', 0.10, 0.75);
        expect(rainyWet.reflCount).toBe(1);
        expect(rainyWet.alphas[0]).toBeCloseTo(0.24, 2);
        expect(rainyDry.reflCount).toBe(0);

        // concert-stage: inside spotlight (0.50, 0.78 -> roughness 0.35 < 0.45) vs outside (0.12, 0.78 -> 0.62)
        const stageSpot = runReflectionProbe('concert-stage', 0.5, 0.78);
        const stageDark = runReflectionProbe('concert-stage', 0.12, 0.78);
        expect(stageSpot.reflCount).toBe(1);
        expect(stageSpot.alphas[0]).toBeCloseTo(0.08, 2);
        expect(stageDark.reflCount).toBe(0);

        // custom -> resolves to rainy-alley
        const customWet = runReflectionProbe('custom', 0.54, 0.7144);
        const customDry = runReflectionProbe('custom', 0.1, 0.75);
        expect(customWet.reflCount).toBe(1);
        expect(customDry.reflCount).toBe(0);


      } finally {
        env.restore();
      }
    });
  });
});

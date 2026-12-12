import type {
  BeatEvent,
  ContactPrimitiveId,
  GestureOverlayId,
} from '../types/film';
import type {
  ArticulatedPoseLimits,
  EvaluatedSkinnedPose,
} from './dualQuatSkinning';
import type { SceneColliderDepthSlice } from './environmentPhysicsEngine';
import type { PropDrawPrimitive } from './propInteractionEngine';
import { unwrapAngleNear } from './renderParitySpec';

/**
 * KÂĞIT 2.5D Multi-Actor Blocking, Contacts & Global Z-Interleaving Engine (Faz 4D — Rank-1.5)
 * -----------------------------------------------------------------------------------------------
 * Zero-DOM, scrub-deterministic multi-actor spatial solver:
 *  1. `N <= 6` anisotropic XZ ellipse capsules (`rxNorm = 0.065 * scale`, `rzNorm = 0.024 * scale`).
 *  2. `Passing-Lane` Z-offset: smooth `0.45s` `sin^2` bell Z-lane (`±0.014` on `groundY`) when actors pass.
 *  3. `1.0s` smooth `d_min` exit ramp (`B27` Bug `6.1`) preventing `40–70 px` post-contact teleports.
 *  4. All `8` contact primitives with shared `worldSpaceIk: true` targets, parabolic `push_knockback`,
 *     floor-skid triggers, XPBD `v_max_pin` root-impulse velocity clamp & neighbor `VerletCapsule`s.
 *  5. Unified global N-entity depth-bucket builder & dual Schmitt hysteresis topological sort
 *     (`DELTA_ACTOR_HYST = 0.012`, `DELTA_LIMB_HYST = 0.008`, `Upgrade 2` seeded).
 *  6. Height-aware `headWorldPos` eye-line (`60%` head tilt, `40%` `eyeLeadY`) with `B20:68` mirror
 *     sign conversion and `Math.max(0.25, Math.abs(Math.cos(headYawRad)))` iris-rim clamp.
 */

// ============================================================================
// 1. CONSTANTS & EXPORTED TYPES
// ============================================================================

export const DELTA_ACTOR_HYST = 0.012;
export const DELTA_LIMB_HYST = 0.008;
export const MAX_CAST_CAPSULES = 6;

export const CAPSULE_RX_BASE = 0.065;
export const CAPSULE_RZ_BASE = 0.024;
export const PASSING_LANE_MAX_Z = 0.014;
export const PASSING_LANE_DURATION_SEC = 0.45;
export const CONTACT_EXIT_RAMP_SEC = 1.0;
export const XPBD_V_MAX_PIN = 1.6;

export type DepthBucketRole =
  | 'arm_back'
  | 'body_no_arms'
  | 'arm_front'
  | 'full_actor'
  | 'prop_quad'
  | 'collider_slice';

export interface DepthBucketEntry {
  bucketKey: string;
  entityId: string;
  role: DepthBucketRole;
  zEff: number;
  clipPortalId?: string | null;
}

export interface ActorCapsuleState {
  actorId: string;
  groundX: number;
  groundY: number;
  vx: number;
  vy: number;
  scale: number;
  facing: 1 | -1;
  viewYawRad: number;
  headWorldPos: { x: number; y: number };
  activeGesture?: GestureOverlayId | ContactPrimitiveId;
  activeContact?: ContactPrimitiveId | null;
  skinnedPose?: EvaluatedSkinnedPose | null;
}

export interface NeighborBodyCapsule {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  radius: number;
  vx?: number;
  vy?: number;
  actorId?: string;
}

export interface MultiActorActorCorrection {
  actorId: string;
  groundX: number;
  groundY: number;
  dx: number;
  dy: number;
  passingLaneDeltaY: number;
  effectiveDMinFactor: number;
  effectiveVx: number;
  effectiveVy: number;
  clampedRootImpulseMag: number;
  worldSpaceIk: boolean;
  handLeftTarget: { x: number; y: number } | null;
  handRightTarget: { x: number; y: number } | null;
  verticalLiftNorm: number;
  torsoLeanDeltaRad: number;
  limits: ArticulatedPoseLimits | null;
  floorSkidTriggered: boolean;
  activePrimitive: ContactPrimitiveId | null;
  partnerActorId: string | null;
  contactProgressU: number;
  neighborCapsules: NeighborBodyCapsule[];
}

export interface ActiveContactState {
  eventId: string;
  primitive: ContactPrimitiveId;
  sourceActorId: string;
  targetActorId: string;
  dMinFactor: number;
  inExitRamp: boolean;
  progressU: number;
  sharedContactPoint: { x: number; y: number };
}

export interface SkidTriggerEvent {
  actorId: string;
  tSec: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  verticalLiftNorm: number;
  kind: 'skid';
}

export interface SolvedActorCapsule extends ActorCapsuleState {
  rxNorm: number;
  rzNorm: number;
}

export interface MultiActorSolveResult {
  capsules: SolvedActorCapsule[];
  correctionsByActor: Record<string, MultiActorActorCorrection>;
  neighborCapsulesByActor: Record<string, NeighborBodyCapsule[]>;
  allNeighborCapsules: NeighborBodyCapsule[];
  activeContacts: ActiveContactState[];
  skidEvents: SkidTriggerEvent[];
}

export interface HeightAwareEyeLineResult {
  eyeLeadX: number;
  eyeLeadY: number;
  headTiltPitchDeltaRad: number;
}

// ============================================================================
// 2. INTERNAL MATH HELPERS
// ============================================================================

const SPLIT_ARM_TRIGGERS: ReadonlySet<string> = new Set<string>([
  'hug',
  'handshake',
  'shoulder_pat',
  'point-at-target',
  'crossed-arms',
]);

// `0.026 * tanh(11.6 * sin(yaw))` crosses `DELTA_LIMB_HYST = 0.008` smoothly at `±1.6°`
// while bounding max intra-actor arm offset within `±0.026` capsule thickness.
const ARM_DEPTH_SATURATION = 0.026;
const ARM_DEPTH_SLOPE = 11.6;

function finiteOr(v: number | undefined | null, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return clamp(v, 0, 1);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (Math.abs(span) < 1e-6) return x >= edge1 ? 1 : 0;
  const u = clamp01((x - edge0) / span);
  return u * u * (3 - 2 * u);
}

function getContactBaseDMin(
  primitive: ContactPrimitiveId,
  explicitMinSep?: number
): number {
  if (
    typeof explicitMinSep === 'number' &&
    Number.isFinite(explicitMinSep) &&
    explicitMinSep > 0
  ) {
    return clamp(explicitMinSep, 0.25, 1.0);
  }
  return primitive === 'hug' ? 0.42 : 0.62;
}

function estimateActorAnchorHeights(actor: {
  groundY: number;
  scale: number;
  headWorldPos: { x: number; y: number };
}): {
  headY: number;
  shoulderY: number;
  chestY: number;
  waistY: number;
  charH: number;
} {
  const rawHeadY = finiteOr(actor.headWorldPos?.y, actor.groundY - 0.34 * actor.scale);
  const headDelta = actor.groundY - rawHeadY;
  const charH =
    headDelta > 0.05 && headDelta < 0.85
      ? headDelta / 0.88
      : 0.38 * actor.scale;
  const headY = actor.groundY - charH * 0.88;
  const shoulderY = actor.groundY - charH * 0.68;
  const chestY = actor.groundY - charH * 0.60;
  const waistY = actor.groundY - charH * 0.44;
  return { headY, shoulderY, chestY, waistY, charH };
}

function mergeArticulatedLimits(
  existing: ArticulatedPoseLimits | null,
  next: ArticulatedPoseLimits
): ArticulatedPoseLimits {
  if (!existing) return { ...next };
  return {
    ...existing,
    ...next,
    maxTorsoRad:
      existing.maxTorsoRad !== undefined && next.maxTorsoRad !== undefined
        ? Math.max(existing.maxTorsoRad, next.maxTorsoRad)
        : next.maxTorsoRad ?? existing.maxTorsoRad,
    allowSingleFootLift: Boolean(
      existing.allowSingleFootLift || next.allowSingleFootLift
    ),
    worldSpaceIk: Boolean(existing.worldSpaceIk || next.worldSpaceIk),
  };
}

// ============================================================================
// 3. MULTI-ACTOR CAPSULES, PASSING-LANE, 1.0s RAMP & 8 CONTACT PRIMITIVES
// ============================================================================

export function solveMultiActorCapsulesAndContacts(
  actors: readonly ActorCapsuleState[],
  beatEvents: readonly BeatEvent[],
  tSec: number
): MultiActorSolveResult {
  const safeT = Number.isFinite(tSec) ? tSec : 0;
  const count = Math.min(MAX_CAST_CAPSULES, actors.length);

  if (count === 0) {
    return {
      capsules: [],
      correctionsByActor: {},
      neighborCapsulesByActor: {},
      allNeighborCapsules: [],
      activeContacts: [],
      skidEvents: [],
    };
  }

  // Normalize input cast (N <= 6)
  const cast: SolvedActorCapsule[] = new Array(count);
  const posX = new Float64Array(count);
  const posY = new Float64Array(count);
  const origX = new Float64Array(count);
  const origY = new Float64Array(count);
  const rxArr = new Float64Array(count);
  const rzArr = new Float64Array(count);
  const passingDeltaY = new Float64Array(count);
  const actorMinDMin = new Float64Array(count);
  const actorIndexById = new Map<string, number>();

  for (let i = 0; i < count; i++) {
    const a = actors[i];
    const scale = clamp(finiteOr(a.scale, 1.0), 0.35, 2.5);
    const gx = finiteOr(a.groundX, 0.5);
    const gy = finiteOr(a.groundY, 0.78);
    const vx = finiteOr(a.vx, 0);
    const vy = finiteOr(a.vy, 0);
    const facing: 1 | -1 = a.facing < 0 ? -1 : 1;
    const viewYawRad = finiteOr(a.viewYawRad, facing < 0 ? -0.35 : 0.35);
    const headWorldPos = {
      x: finiteOr(a.headWorldPos?.x, gx),
      y: finiteOr(a.headWorldPos?.y, gy - 0.34 * scale),
    };
    const rxNorm = CAPSULE_RX_BASE * scale;
    const rzNorm = CAPSULE_RZ_BASE * scale;

    cast[i] = {
      ...a,
      groundX: gx,
      groundY: gy,
      vx,
      vy,
      scale,
      facing,
      viewYawRad,
      headWorldPos,
      rxNorm,
      rzNorm,
    };
    posX[i] = gx;
    posY[i] = gy;
    origX[i] = gx;
    origY[i] = gy;
    rxArr[i] = rxNorm;
    rzArr[i] = rzNorm;
    actorMinDMin[i] = 1.0;
    actorIndexById.set(a.actorId, i);
  }

  // Track pairwise d_min(t) with 1.0s smooth exit ramp (`B27` Bug `6.1`)
  const pairDMin = new Float64Array(count * count);
  pairDMin.fill(1.0);
  const pairPassingScale = new Float64Array(count * count).fill(1);

  const activeContacts: ActiveContactState[] = [];
  const safeBeats = beatEvents ?? [];

  for (let b = 0; b < safeBeats.length; b++) {
    const ev = safeBeats[b];
    const spec = ev?.interactionSpec;
    if (!spec) continue;

    const srcIdx = actorIndexById.get(spec.sourceActorId);
    const tgtIdx = actorIndexById.get(spec.targetActorId);
    if (srcIdx === undefined || tgtIdx === undefined || srcIdx === tgtIdx) {
      continue;
    }

    const startSec = finiteOr(ev.startSec, 0);
    const endSec = Math.max(startSec, finiteOr(ev.endSec, startSec));
    if (safeT < startSec - 1e-6) continue;

    const dMinContact = getContactBaseDMin(spec.primitive, spec.minSeparationNorm);
    let dMinT = 1.0;
    let inExitRamp = false;

    if (safeT <= endSec + 1e-6) {
      dMinT = dMinContact;
    } else if (safeT < endSec + CONTACT_EXIT_RAMP_SEC) {
      const ramp = smoothstep01(endSec, endSec + CONTACT_EXIT_RAMP_SEC, safeT);
      dMinT = lerp(dMinContact, 1.0, ramp);
      inExitRamp = true;
    } else {
      continue;
    }

    const ij = srcIdx * count + tgtIdx;
    const ji = tgtIdx * count + srcIdx;
    if (dMinT < pairDMin[ij]) {
      pairDMin[ij] = dMinT;
      pairDMin[ji] = dMinT;
    }
    if (!inExitRamp) {
      pairPassingScale[ij] = 0;
      pairPassingScale[ji] = 0;
    } else {
      const exitRampScale = smoothstep01(endSec, endSec + CONTACT_EXIT_RAMP_SEC, safeT);
      pairPassingScale[ij] = Math.min(pairPassingScale[ij], exitRampScale);
      pairPassingScale[ji] = Math.min(pairPassingScale[ji], exitRampScale);
    }
    if (dMinT < actorMinDMin[srcIdx]) actorMinDMin[srcIdx] = dMinT;
    if (dMinT < actorMinDMin[tgtIdx]) actorMinDMin[tgtIdx] = dMinT;
  }

  // Step 1: Passing-Lane Z-Offset (`0.45s` `sin^2` bell `±0.014` on `groundY`)
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      const passingScale = pairPassingScale[i * count + j];
      if (passingScale <= 1e-4) continue;

      const vxi = cast[i].vx;
      const vxj = cast[j].vx;
      // Opposite X velocity directions
      if (Math.abs(vxi) <= 0.01 || Math.abs(vxj) <= 0.01 || vxi * vxj >= 0) {
        continue;
      }

      const dx = posX[i] - posX[j];
      const rxSum = rxArr[i] + rxArr[j];
      if (Math.abs(dx) >= rxSum) continue;

      const dzAbs = Math.abs(posY[i] - posY[j]);
      const rzSum = rzArr[i] + rzArr[j];
      const zGate =
        dzAbs <= rzSum + 0.015
          ? 1.0
          : 1.0 - smoothstep01(rzSum + 0.015, rzSum + 0.045, dzAbs);
      if (zGate <= 1e-4) continue;

      // Temporal/spatial 0.45s sin^2 bell:
      // u = 0.5 * (1 + dx / rxSum) -> sin^2(pi * u) = cos^2(pi * dx / (2 * rxSum))
      const uBell = clamp01(0.5 * (1 + dx / Math.max(1e-5, rxSum)));
      const s = Math.sin(Math.PI * uBell);
      const bell = s * s * zGate;
      if (bell <= 1e-6) continue;

      // Preserve existing front/back side with `0.008` guard; deterministic tie-break by velocity sign
      const rawDy = origY[i] - origY[j];
      let signI: number;
      if (Math.abs(rawDy) >= 1e-5) {
        signI = rawDy < 0 ? -1 : 1;
      } else {
        signI = vxi > 0 ? -1 : 1;
      }

      const offset = PASSING_LANE_MAX_Z * bell * signI * passingScale;
      passingDeltaY[i] += offset;
      passingDeltaY[j] -= offset;
    }
  }

  for (let i = 0; i < count; i++) {
    passingDeltaY[i] = clamp(
      passingDeltaY[i],
      -PASSING_LANE_MAX_Z * 1.35,
      PASSING_LANE_MAX_Z * 1.35
    );
    posY[i] += passingDeltaY[i];
  }

  // Step 2: Anisotropic XZ Ellipse Separation Solver (2 Jacobi-style relaxation passes)
  for (let iter = 0; iter < 2; iter++) {
    for (let i = 0; i < count; i++) {
      for (let j = i + 1; j < count; j++) {
        const dMin = pairDMin[i * count + j];
        const effRx = Math.max(1e-4, (rxArr[i] + rxArr[j]) * dMin);
        const effRz = Math.max(1e-4, (rzArr[i] + rzArr[j]) * dMin);

        const dx = posX[j] - posX[i];
        const dz = posY[j] - posY[i];
        const nx = dx / effRx;
        const nz = dz / effRz;
        const ellDist = Math.hypot(nx, nz);

        if (ellDist < 1.0) {
          let ux: number;
          let uz: number;
          if (ellDist > 1e-6) {
            ux = nx / ellDist;
            uz = nz / ellDist;
          } else {
            ux = cast[i].actorId <= cast[j].actorId ? 1 : -1;
            uz = 0;
          }
          const pen = 1.0 - ellDist;
          const pushX = ux * effRx * pen * 0.5;
          const pushZ = uz * effRz * pen * 0.5;

          posX[i] -= pushX;
          posY[i] -= pushZ;
          posX[j] += pushX;
          posY[j] += pushZ;
        }
      }
    }
  }

  // Prepare per-actor correction records
  const correctionsByActor: Record<string, MultiActorActorCorrection> = {};
  const deltaVx = new Float64Array(count);
  const deltaVy = new Float64Array(count);

  for (let i = 0; i < count; i++) {
    const c = cast[i];
    const corrDx = posX[i] - origX[i];
    const corrDy = posY[i] - origY[i];
    // Separation velocity delta estimate (over 1/24s frame step, clamped later by XPBD_V_MAX_PIN)
    deltaVx[i] += corrDx * 12.0;
    deltaVy[i] += corrDy * 12.0;

    correctionsByActor[c.actorId] = {
      actorId: c.actorId,
      groundX: posX[i],
      groundY: posY[i],
      dx: corrDx,
      dy: corrDy,
      passingLaneDeltaY: passingDeltaY[i],
      effectiveDMinFactor: actorMinDMin[i],
      effectiveVx: c.vx,
      effectiveVy: c.vy,
      clampedRootImpulseMag: 0,
      worldSpaceIk: false,
      handLeftTarget: null,
      handRightTarget: null,
      verticalLiftNorm: 0,
      torsoLeanDeltaRad: 0,
      limits: null,
      floorSkidTriggered: false,
      activePrimitive: null,
      partnerActorId: null,
      contactProgressU: 0,
      neighborCapsules: [],
    };
  }

  // Step 3: Evaluate all 8 Contact Primitives (worldSpaceIk targets, parabolic knockback, limits)
  for (let b = 0; b < safeBeats.length; b++) {
    const ev = safeBeats[b];
    const spec = ev?.interactionSpec;
    if (!spec) continue;

    const srcIdx = actorIndexById.get(spec.sourceActorId);
    const tgtIdx = actorIndexById.get(spec.targetActorId);
    if (srcIdx === undefined || tgtIdx === undefined || srcIdx === tgtIdx) {
      continue;
    }

    const startSec = finiteOr(ev.startSec, 0);
    const endSec = Math.max(startSec, finiteOr(ev.endSec, startSec));
    if (safeT < startSec - 1e-6) continue;

    const dMinFactor = pairDMin[srcIdx * count + tgtIdx];
    const inExitRamp = safeT > endSec + 1e-6;
    if (inExitRamp && safeT >= endSec + CONTACT_EXIT_RAMP_SEC) continue;

    const dur = Math.max(1e-3, endSec - startSec);
    const u = clamp01((safeT - startSec) / dur);

    const src = cast[srcIdx];
    const tgt = cast[tgtIdx];
    const srcCorr = correctionsByActor[src.actorId];
    const tgtCorr = correctionsByActor[tgt.actorId];

    const srcX = posX[srcIdx];
    const srcY = posY[srcIdx];
    const tgtX = posX[tgtIdx];
    const tgtY = posY[tgtIdx];

    const srcAnchors = estimateActorAnchorHeights({
      groundY: srcY,
      scale: src.scale,
      headWorldPos: src.headWorldPos,
    });
    const tgtAnchors = estimateActorAnchorHeights({
      groundY: tgtY,
      scale: tgt.scale,
      headWorldPos: tgt.headWorldPos,
    });

    const avgScale = 0.5 * (src.scale + tgt.scale);
    const dirToTgt: 1 | -1 = tgtX >= srcX ? 1 : -1;
    let sharedContactPoint = {
      x: 0.5 * (srcX + tgtX),
      y: 0.5 * (srcAnchors.chestY + tgtAnchors.chestY),
    };

    if (!inExitRamp) {
      srcCorr.activePrimitive = spec.primitive;
      srcCorr.partnerActorId = tgt.actorId;
      srcCorr.contactProgressU = u;

      tgtCorr.activePrimitive = spec.primitive;
      tgtCorr.partnerActorId = src.actorId;
      tgtCorr.contactProgressU = u;

      switch (spec.primitive) {
        case 'handshake': {
          const pumpY = 0.012 * Math.sin(u * Math.PI * 4.0);
          const handY =
            0.5 * (srcAnchors.waistY + tgtAnchors.waistY) -
            0.02 * avgScale +
            pumpY;
          sharedContactPoint = { x: 0.5 * (srcX + tgtX), y: handY };
          srcCorr.worldSpaceIk = true;
          tgtCorr.worldSpaceIk = true;
          srcCorr.handRightTarget = { ...sharedContactPoint };
          tgtCorr.handRightTarget = { ...sharedContactPoint };
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, {
            worldSpaceIk: true,
          });
          tgtCorr.limits = mergeArticulatedLimits(tgtCorr.limits, {
            worldSpaceIk: true,
          });
          break;
        }
        case 'high_five': {
          const highY =
            Math.min(srcAnchors.shoulderY, tgtAnchors.shoulderY) -
            0.08 * avgScale;
          sharedContactPoint = { x: 0.5 * (srcX + tgtX), y: highY };
          srcCorr.worldSpaceIk = true;
          tgtCorr.worldSpaceIk = true;
          srcCorr.handRightTarget = { ...sharedContactPoint };
          tgtCorr.handLeftTarget = { ...sharedContactPoint };
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, {
            worldSpaceIk: true,
          });
          tgtCorr.limits = mergeArticulatedLimits(tgtCorr.limits, {
            worldSpaceIk: true,
          });
          break;
        }
        case 'hug': {
          const srcReach = {
            x: tgtX + dirToTgt * 0.012 * tgt.scale,
            y: tgtAnchors.chestY,
          };
          const tgtReach = {
            x: srcX - dirToTgt * 0.012 * src.scale,
            y: srcAnchors.chestY,
          };
          sharedContactPoint = {
            x: 0.5 * (srcX + tgtX),
            y: 0.5 * (srcAnchors.chestY + tgtAnchors.chestY),
          };
          srcCorr.worldSpaceIk = true;
          tgtCorr.worldSpaceIk = true;
          srcCorr.handLeftTarget = { ...srcReach };
          srcCorr.handRightTarget = { ...srcReach };
          tgtCorr.handLeftTarget = { ...tgtReach };
          tgtCorr.handRightTarget = { ...tgtReach };
          srcCorr.torsoLeanDeltaRad += dirToTgt * 0.14 * Math.sin(Math.PI * u);
          tgtCorr.torsoLeanDeltaRad -= dirToTgt * 0.14 * Math.sin(Math.PI * u);
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, {
            worldSpaceIk: true,
          });
          tgtCorr.limits = mergeArticulatedLimits(tgtCorr.limits, {
            worldSpaceIk: true,
          });
          break;
        }
        case 'shoulder_pat': {
          const patOffset = -0.012 * Math.abs(Math.sin(u * Math.PI * 3.0));
          sharedContactPoint = {
            x: tgtX - dirToTgt * 0.018 * tgt.scale,
            y: tgtAnchors.shoulderY + patOffset,
          };
          srcCorr.worldSpaceIk = true;
          if (dirToTgt >= 0) {
            srcCorr.handRightTarget = { ...sharedContactPoint };
          } else {
            srcCorr.handLeftTarget = { ...sharedContactPoint };
          }
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, {
            worldSpaceIk: true,
          });
          tgtCorr.torsoLeanDeltaRad += dirToTgt * 0.05 * Math.abs(Math.sin(u * Math.PI * 3.0));
          break;
        }
        case 'tug_of_war': {
          const tugWave = 0.018 * Math.sin(u * Math.PI * 3.0);
          sharedContactPoint = {
            x: 0.5 * (srcX + tgtX) + tugWave,
            y: 0.5 * (srcAnchors.waistY + tgtAnchors.waistY),
          };
          srcCorr.worldSpaceIk = true;
          tgtCorr.worldSpaceIk = true;
          srcCorr.handLeftTarget = { ...sharedContactPoint };
          srcCorr.handRightTarget = { ...sharedContactPoint };
          tgtCorr.handLeftTarget = { ...sharedContactPoint };
          tgtCorr.handRightTarget = { ...sharedContactPoint };
          srcCorr.torsoLeanDeltaRad -= dirToTgt * 0.24;
          tgtCorr.torsoLeanDeltaRad += dirToTgt * 0.24;
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, {
            worldSpaceIk: true,
          });
          tgtCorr.limits = mergeArticulatedLimits(tgtCorr.limits, {
            worldSpaceIk: true,
          });
          break;
        }
        case 'handover_prop': {
          const handoffT = smoothstep01(0.15, 0.85, u);
          sharedContactPoint = {
            x: lerp(srcX + dirToTgt * 0.025, tgtX - dirToTgt * 0.025, handoffT),
            y: 0.5 * (srcAnchors.chestY + tgtAnchors.chestY) + 0.025 * avgScale,
          };
          srcCorr.worldSpaceIk = true;
          tgtCorr.worldSpaceIk = true;
          srcCorr.handRightTarget = { ...sharedContactPoint };
          tgtCorr.handLeftTarget = { ...sharedContactPoint };
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, {
            worldSpaceIk: true,
          });
          tgtCorr.limits = mergeArticulatedLimits(tgtCorr.limits, {
            worldSpaceIk: true,
          });
          break;
        }
        case 'push_knockback': {
          const hKb = clamp(finiteOr(spec.knockbackHeightNorm, 0.18), 0.02, 0.45);
          const lift = 4.0 * u * (1.0 - u) * hKb;
          const kbPushDist = 0.16 * smoothstep01(0.05, 0.92, u);
          const kbVelX = dirToTgt * Math.max(0.38, 0.35 + hKb * 1.4) * (1.0 - 0.25 * u);

          sharedContactPoint = {
            x: lerp(srcX, tgtX, 0.55),
            y: tgtAnchors.chestY,
          };

          srcCorr.worldSpaceIk = true;
          srcCorr.handLeftTarget = { ...sharedContactPoint };
          srcCorr.handRightTarget = { ...sharedContactPoint };
          srcCorr.torsoLeanDeltaRad += dirToTgt * 0.28 * Math.sin(Math.PI * Math.min(1, u * 1.5));
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, {
            worldSpaceIk: true,
          });

          // Knockback target: parabolic arc + ±π torso tumble + single-foot lift + skid velocity
          tgtCorr.dx += dirToTgt * kbPushDist;
          tgtCorr.groundX += dirToTgt * kbPushDist;
          posX[tgtIdx] = tgtCorr.groundX;
          tgtCorr.verticalLiftNorm = Math.max(tgtCorr.verticalLiftNorm, lift);
          tgtCorr.torsoLeanDeltaRad += dirToTgt * Math.min(Math.PI, 1.45 * Math.sin(u * Math.PI) + u * 0.95);
          tgtCorr.worldSpaceIk = true;
          tgtCorr.limits = mergeArticulatedLimits(tgtCorr.limits, {
            maxTorsoRad: Math.PI,
            allowSingleFootLift: true,
            worldSpaceIk: true,
          });
          deltaVx[tgtIdx] += kbVelX;
          break;
        }
        case 'bump_recoil': {
          const hRecoil = clamp(finiteOr(spec.knockbackHeightNorm, 0.07), 0.01, 0.28);
          const lift = 4.0 * u * (1.0 - u) * hRecoil;
          const recoilShift = 0.055 * smoothstep01(0.05, 0.85, u);
          const recoilVel = Math.max(0.30, 0.28 + hRecoil * 1.2) * (1.0 - 0.25 * u);

          sharedContactPoint = {
            x: 0.5 * (srcX + tgtX),
            y: 0.5 * (srcAnchors.chestY + tgtAnchors.chestY),
          };

          srcCorr.worldSpaceIk = true;
          tgtCorr.worldSpaceIk = true;
          srcCorr.dx -= dirToTgt * recoilShift;
          srcCorr.groundX -= dirToTgt * recoilShift;
          posX[srcIdx] = srcCorr.groundX;
          tgtCorr.dx += dirToTgt * recoilShift;
          tgtCorr.groundX += dirToTgt * recoilShift;
          posX[tgtIdx] = tgtCorr.groundX;

          srcCorr.verticalLiftNorm = Math.max(srcCorr.verticalLiftNorm, lift * 0.75);
          tgtCorr.verticalLiftNorm = Math.max(tgtCorr.verticalLiftNorm, lift);
          srcCorr.torsoLeanDeltaRad -= dirToTgt * 0.48 * Math.sin(Math.PI * u);
          tgtCorr.torsoLeanDeltaRad += dirToTgt * 0.62 * Math.sin(Math.PI * u);

          const recoilLimits: ArticulatedPoseLimits = {
            maxTorsoRad: Math.PI,
            allowSingleFootLift: true,
            worldSpaceIk: true,
          };
          srcCorr.limits = mergeArticulatedLimits(srcCorr.limits, recoilLimits);
          tgtCorr.limits = mergeArticulatedLimits(tgtCorr.limits, recoilLimits);

          deltaVx[srcIdx] -= dirToTgt * recoilVel * 0.7;
          deltaVx[tgtIdx] += dirToTgt * recoilVel;
          break;
        }
      }
    }

    activeContacts.push({
      eventId: ev.id,
      primitive: spec.primitive,
      sourceActorId: src.actorId,
      targetActorId: tgt.actorId,
      dMinFactor,
      inExitRamp,
      progressU: u,
      sharedContactPoint,
    });
  }

  // Step 4: XPBD root-impulse clamp `v_max_pin`, floor-skid trigger & neighbor capsules
  const skidEvents: SkidTriggerEvent[] = [];
  const allNeighborCapsules: NeighborBodyCapsule[] = new Array(count);

  for (let i = 0; i < count; i++) {
    const c = cast[i];
    const corr = correctionsByActor[c.actorId];
    const dvx = deltaVx[i];
    const dvy = deltaVy[i];
    const dvMag = Math.hypot(dvx, dvy);
    let clampedDvx = dvx;
    let clampedDvy = dvy;
    let clampedMag = dvMag;

    if (dvMag > XPBD_V_MAX_PIN && dvMag > 1e-6) {
      const s = XPBD_V_MAX_PIN / dvMag;
      clampedDvx = dvx * s;
      clampedDvy = dvy * s;
      clampedMag = XPBD_V_MAX_PIN;
    }

    const effVx = c.vx + clampedDvx;
    const effVy = c.vy + clampedDvy;
    corr.effectiveVx = effVx;
    corr.effectiveVy = effVy;
    corr.clampedRootImpulseMag = clampedMag;

    // Floor-skid trigger flag (`|vx| > 0.25 && verticalLiftNorm < 0.02`)
    if (Math.abs(effVx) > 0.25 && corr.verticalLiftNorm < 0.02) {
      corr.floorSkidTriggered = true;
      skidEvents.push({
        actorId: c.actorId,
        tSec: safeT,
        x: corr.groundX,
        y: corr.groundY,
        z: corr.groundY,
        vx: effVx,
        verticalLiftNorm: corr.verticalLiftNorm,
        kind: 'skid',
      });
    }

    // Build VerletCapsule-compatible body capsule at corrected position
    const anchors = estimateActorAnchorHeights({
      groundY: corr.groundY,
      scale: c.scale,
      headWorldPos: c.headWorldPos,
    });
    allNeighborCapsules[i] = {
      ax: corr.groundX,
      ay: anchors.headY,
      bx: corr.groundX,
      by: corr.groundY - 0.04 * c.scale,
      radius: c.rxNorm * 0.85,
      vx: effVx,
      vy: effVy,
      actorId: c.actorId,
    };

    // Keep solved capsule state synchronized
    c.groundX = corr.groundX;
    c.groundY = corr.groundY;
  }

  const neighborCapsulesByActor: Record<string, NeighborBodyCapsule[]> = {};
  for (let i = 0; i < count; i++) {
    const selfId = cast[i].actorId;
    const neighbors: NeighborBodyCapsule[] = [];
    for (let j = 0; j < count; j++) {
      if (i === j) continue;
      neighbors.push(allNeighborCapsules[j]);
    }
    neighborCapsulesByActor[selfId] = neighbors;
    correctionsByActor[selfId].neighborCapsules = neighbors;
  }

  return {
    capsules: cast,
    correctionsByActor,
    neighborCapsulesByActor,
    allNeighborCapsules,
    activeContacts,
    skidEvents,
  };
}

// ============================================================================
// 4. GLOBAL N-ENTITY DEPTH BUCKETS & DUAL SCHMITT HYSTERESIS SORT
// ============================================================================

/**
 * Builds one unified N-entity depth bucket array across actors (`arm_back/body_no_arms/arm_front`
 * when `hug | handshake | shoulder_pat | point-at-target | crossed-arms` is active, else `full_actor`),
 * props (`prop_quad`), and scene colliders (`collider_slice`).
 */
export function buildGlobalDepthBuckets(
  actors: readonly ActorCapsuleState[],
  props: readonly PropDrawPrimitive[],
  colliderSlices: readonly SceneColliderDepthSlice[]
): DepthBucketEntry[] {
  const buckets: DepthBucketEntry[] = [];
  const castLimit = Math.min(MAX_CAST_CAPSULES, actors.length);

  for (let i = 0; i < castLimit; i++) {
    const a = actors[i];
    const groundY = finiteOr(a.groundY, 0.78);
    const shouldSplit =
      (a.activeGesture !== undefined && SPLIT_ARM_TRIGGERS.has(a.activeGesture)) ||
      (a.activeContact !== undefined && a.activeContact !== null && SPLIT_ARM_TRIGGERS.has(a.activeContact));

    if (!shouldSplit) {
      buckets.push({
        bucketKey: `${a.actorId}:full_actor`,
        entityId: a.actorId,
        role: 'full_actor',
        zEff: groundY,
        clipPortalId: null,
      });
      continue;
    }

    const yaw = finiteOr(a.viewYawRad, a.facing < 0 ? -0.35 : 0.35);
    const sinYaw = Math.sin(yaw);
    const armOffset = ARM_DEPTH_SATURATION * Math.tanh(ARM_DEPTH_SLOPE * sinYaw);

    // Derive dynamic arm_back vs arm_front directly from live Math.sin(viewYawRad)
    const leftIsFront =
      Math.abs(sinYaw) > 1e-6 ? sinYaw > 0 : a.facing >= 0;

    const zLeft = groundY + armOffset;
    const zRight = groundY - armOffset;

    if (leftIsFront) {
      buckets.push({
        bucketKey: `${a.actorId}:arm_r`,
        entityId: a.actorId,
        role: 'arm_back',
        zEff: zRight,
        clipPortalId: null,
      });
      buckets.push({
        bucketKey: `${a.actorId}:body_no_arms`,
        entityId: a.actorId,
        role: 'body_no_arms',
        zEff: groundY,
        clipPortalId: null,
      });
      buckets.push({
        bucketKey: `${a.actorId}:arm_l`,
        entityId: a.actorId,
        role: 'arm_front',
        zEff: zLeft,
        clipPortalId: null,
      });
    } else {
      buckets.push({
        bucketKey: `${a.actorId}:arm_l`,
        entityId: a.actorId,
        role: 'arm_back',
        zEff: zLeft,
        clipPortalId: null,
      });
      buckets.push({
        bucketKey: `${a.actorId}:body_no_arms`,
        entityId: a.actorId,
        role: 'body_no_arms',
        zEff: groundY,
        clipPortalId: null,
      });
      buckets.push({
        bucketKey: `${a.actorId}:arm_r`,
        entityId: a.actorId,
        role: 'arm_front',
        zEff: zRight,
        clipPortalId: null,
      });
    }
  }

  const propCounts = new Map<string, number>();
  for (let i = 0; i < props.length; i++) {
    const p = props[i];
    const seen = propCounts.get(p.propId) ?? 0;
    propCounts.set(p.propId, seen + 1);
    const bucketKey = seen === 0 ? `prop:${p.propId}` : `prop:${p.propId}#${seen + 1}`;
    buckets.push({
      bucketKey,
      entityId: bucketKey,
      role: 'prop_quad',
      zEff: finiteOr(p.zEff, 0.78),
      clipPortalId: null,
    });
  }

  for (let i = 0; i < colliderSlices.length; i++) {
    const s = colliderSlices[i];
    buckets.push({
      bucketKey: s.bucketKey,
      entityId: `collider:${s.colliderId}`,
      role: 'collider_slice',
      zEff: finiteOr(s.zEff, 0.78),
      clipPortalId: s.clipPortalId ?? null,
    });
  }

  return buckets;
}

/**
 * Sorts global depth buckets back-to-front using dual Schmitt hysteresis:
 *  - `DELTA_ACTOR_HYST = 0.012` across distinct actors / props / colliders
 *  - `DELTA_LIMB_HYST = 0.008` within the same actor's limbs (`±1.6°` yaw crossover)
 * Seeded deterministically from `prevOrderSeed` (`SceneBoundaryState.depthOrderTieBreak`)
 * and resolved via cycle-free Kahn topological sort (`0` Z-popping, `Upgrade 2` identical).
 */
export function sortDepthBucketsGlobal(
  buckets: readonly DepthBucketEntry[],
  prevOrderSeed?: readonly string[] | null
): DepthBucketEntry[] {
  const n = buckets.length;
  if (n <= 1) return n === 0 ? [] : [{ ...buckets[0] }];

  const prevRank = new Map<string, number>();
  if (prevOrderSeed && prevOrderSeed.length > 0) {
    for (let i = 0; i < prevOrderSeed.length; i++) {
      if (!prevRank.has(prevOrderSeed[i])) {
        prevRank.set(prevOrderSeed[i], i);
      }
    }
  }

  // Adjacency matrix `edge[u * n + v] = 1` means `u` must render BEFORE (behind) `v`
  const edges = new Uint8Array(n * n);
  const inDeg = new Int32Array(n);
  const emitted = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const a = buckets[i];
    const zA = finiteOr(a.zEff, 0);
    const rA = prevRank.get(a.bucketKey);

    for (let j = i + 1; j < n; j++) {
      const b = buckets[j];
      const zB = finiteOr(b.zEff, 0);
      const dz = zA - zB;
      const hyst =
        a.entityId === b.entityId ? DELTA_LIMB_HYST : DELTA_ACTOR_HYST;
      const rB = prevRank.get(b.bucketKey);

      let aBeforeB: boolean;
      if (rA !== undefined && rB !== undefined) {
        if (rA < rB) {
          // Previously `a` was behind `b`: flip only if `zA - zB > hyst`
          aBeforeB = dz <= hyst;
        } else {
          // Previously `b` was behind `a`: flip only if `zB - zA > hyst` (i.e. `dz < -hyst`)
          aBeforeB = dz < -hyst;
        }
      } else {
        if (Math.abs(dz) > 1e-9) {
          aBeforeB = dz < 0;
        } else {
          aBeforeB = a.bucketKey <= b.bucketKey;
        }
      }

      if (aBeforeB) {
        edges[i * n + j] = 1;
        inDeg[j]++;
      } else {
        edges[j * n + i] = 1;
        inDeg[i]++;
      }
    }
  }

  const sorted: DepthBucketEntry[] = new Array(n);

  for (let pos = 0; pos < n; pos++) {
    let pick = -1;

    // 1. Prefer nodes with inDeg === 0, ordered by (zEff, prevRank, bucketKey)
    for (let i = 0; i < n; i++) {
      if (emitted[i] || inDeg[i] !== 0) continue;
      if (pick === -1) {
        pick = i;
        continue;
      }
      const zi = finiteOr(buckets[i].zEff, 0);
      const zp = finiteOr(buckets[pick].zEff, 0);
      if (zi < zp - 1e-12) {
        pick = i;
      } else if (Math.abs(zi - zp) <= 1e-12) {
        const ri = prevRank.get(buckets[i].bucketKey);
        const rp = prevRank.get(buckets[pick].bucketKey);
        if (ri !== undefined && rp !== undefined && ri !== rp) {
          if (ri < rp) pick = i;
        } else if (buckets[i].bucketKey < buckets[pick].bucketKey) {
          pick = i;
        }
      }
    }

    // 2. Break any 3-way hysteresis preference cycle deterministically
    if (pick === -1) {
      for (let i = 0; i < n; i++) {
        if (emitted[i]) continue;
        if (pick === -1) {
          pick = i;
          continue;
        }
        const ri = prevRank.get(buckets[i].bucketKey);
        const rp = prevRank.get(buckets[pick].bucketKey);
        if (ri !== undefined && rp !== undefined) {
          if (ri < rp) pick = i;
        } else {
          const zi = finiteOr(buckets[i].zEff, 0);
          const zp = finiteOr(buckets[pick].zEff, 0);
          if (
            zi < zp - 1e-12 ||
            (Math.abs(zi - zp) <= 1e-12 &&
              buckets[i].bucketKey < buckets[pick].bucketKey)
          ) {
            pick = i;
          }
        }
      }
    }

    emitted[pick] = 1;
    sorted[pos] = buckets[pick];

    const rowOffset = pick * n;
    for (let j = 0; j < n; j++) {
      if (!emitted[j] && edges[rowOffset + j]) {
        inDeg[j]--;
      }
    }
  }

  return sorted;
}

// ============================================================================
// 5. HEIGHT-AWARE `headWorldPos` EYE-LINE -> `u_gazeShiftUV` (`AC-07`, `B20:68`)
// ============================================================================

const MAX_HEAD_TILT_PITCH_RAD = 0.38;
const EYE_PITCH_NORM_RAD = 0.4189;

/**
 * Computes height-aware eye-line from live `headWorldPos` coordinates (`AC-07`):
 *  - Decomposes `thetaPitch = atan2(dy_eye, max(1e-4, |dx|))` into `60%` `headTiltPitchDeltaRad`
 *    and `40%` `eyeLeadY in [-1, 1]`.
 *  - Applies `hasMirror` sign inversion (`B20:68`) and `Math.max(0.25, Math.abs(Math.cos(sourceHeadYawRad)))`
 *    iris-rim clamp on `eyeLeadX`.
 */
export function computeHeightAwareEyeLine(
  sourceHeadWorld: { x: number; y: number },
  targetHeadWorld: { x: number; y: number },
  sourceHeadYawRad: number,
  hasMirror: boolean
): HeightAwareEyeLineResult {
  const sx = finiteOr(sourceHeadWorld?.x, 0);
  const sy = finiteOr(sourceHeadWorld?.y, 0);
  const tx = finiteOr(targetHeadWorld?.x, sx);
  const ty = finiteOr(targetHeadWorld?.y, sy);
  const safeYaw = unwrapAngleNear(finiteOr(sourceHeadYawRad, 0), 0);

  const dx = tx - sx;
  const dyEye = ty - sy;

  const thetaPitch = Math.atan2(dyEye, Math.max(1e-4, Math.abs(dx)));
  const headTiltPitchDeltaRad = clamp(
    0.60 * thetaPitch,
    -MAX_HEAD_TILT_PITCH_RAD,
    MAX_HEAD_TILT_PITCH_RAD
  );
  const eyeLeadY = clamp((0.40 * thetaPitch) / EYE_PITCH_NORM_RAD, -1, 1);

  const rawScreenGazeX = clamp(dx * 3.5, -1, 1);
  const mirrorSign = hasMirror ? -1 : 1;
  const irisRimScale = Math.max(0.25, Math.abs(Math.cos(safeYaw)));
  const eyeLeadX = clamp(
    rawScreenGazeX * mirrorSign * irisRimScale,
    -irisRimScale,
    irisRimScale
  );

  return {
    eyeLeadX,
    eyeLeadY,
    headTiltPitchDeltaRad,
  };
}

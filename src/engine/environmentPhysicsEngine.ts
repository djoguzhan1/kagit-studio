import type {
  FilmWorldConfig,
  SceneColliderKind,
  SceneColliderSpec,
  StanceGaitId,
  WorldSetId,
} from '../types/film';
import type { RiggedIKOverrides } from './cartoonMotionEngine';

/**
 * KÂĞIT 2.5D Environment Physics Engine (Faz 4D — Rank-0 Leaf Engine)
 * -------------------------------------------------------------------
 * Zero-DOM, zero-GC, scrub-deterministic environment physics:
 *  1. `TerrainField25D` (`cols = 32`) — biped & quadruped bilateral grounding + tangent-plane Blinn shadows.
 *  2. `4 SceneCollider`s (`seat`, `lean-surface`, `peek-occluder`, `doorway-portal`) — ordered depth slices & IK limits.
 *  3. `sampleWindGustField` — single-source multi-octave spatial+temporal gust wave with `0.15x` umbrella cone attenuation.
 *  4. `FootDecalRingBuffer` (`96 x 8` Float32Array = `768` floats) — 8 `GroundSurfaceKind`s, puddle masking, binary-search scrub reconstruction & floor-skid emitter.
 */

// ============================================================================
// 1. TERRAIN FIELD 2.5D (Biped & Quadruped Bilateral Grounding + Tangents)
// ============================================================================

export const TERRAIN_FIELD_COLS = 32;

export interface TerrainField25D {
  setId: WorldSetId;
  cols: number;
  samples: Float32Array;
  horizonY: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampRange(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (Math.abs(span) < 1e-6) return x >= edge1 ? 1 : 0;
  const u = clamp01((x - edge0) / span);
  return u * u * (3 - 2 * u);
}

/**
 * Builds a deterministic `32`-column 2.5D terrain height field for the active world set
 * or resamples `customSlopeSamples` (normalized vertical elevation offsets, positive = uphill).
 */
export function buildTerrainField25D(
  world: Pick<FilmWorldConfig, 'setId' | 'horizonY'>,
  customSlopeSamples?: ArrayLike<number> | null
): TerrainField25D {
  const cols = TERRAIN_FIELD_COLS;
  const samples = new Float32Array(cols);
  const horizonY = Number.isFinite(world.horizonY) ? clampRange(world.horizonY, 0.2, 0.88) : 0.58;

  if (customSlopeSamples && customSlopeSamples.length > 0) {
    const srcLen = customSlopeSamples.length;
    for (let i = 0; i < cols; i++) {
      if (srcLen === 1) {
        const raw = Number(customSlopeSamples[0]);
        samples[i] = Number.isFinite(raw) ? clampRange(raw, -0.25, 0.25) : 0;
      } else {
        const pos = (i / (cols - 1)) * (srcLen - 1);
        const i0 = Math.floor(pos);
        const i1 = Math.min(srcLen - 1, i0 + 1);
        const frac = pos - i0;
        const v0 = Number(customSlopeSamples[i0]);
        const v1 = Number(customSlopeSamples[i1]);
        const safe0 = Number.isFinite(v0) ? v0 : 0;
        const safe1 = Number.isFinite(v1) ? v1 : 0;
        samples[i] = clampRange(safe0 + (safe1 - safe0) * frac, -0.25, 0.25);
      }
    }
    return { setId: world.setId, cols, samples, horizonY };
  }

  for (let i = 0; i < cols; i++) {
    const u = i / (cols - 1);
    let h = 0;
    switch (world.setId) {
      case 'golden-hill':
        // Synchronized sinusoidal hill ridge matching Z3 meadow crest near x = 0.26..0.34
        h = 0.032 * Math.sin(u * Math.PI * 1.85 + 0.35) + 0.012 * Math.cos(u * Math.PI * 3.1);
        break;
      case 'canyon-chase': {
        // Sandstone trail slope with C^1 smoothstep beveled ledges
        const bevel1 = smoothstep01(0.18, 0.28, u) * 0.018;
        const bevel2 = smoothstep01(0.62, 0.74, u) * 0.022;
        h = bevel1 + bevel2 - 0.014 + 0.006 * Math.sin(u * Math.PI * 4.0);
        break;
      }
      case 'moonlit-forest':
      case 'forest':
        h = 0.016 * Math.sin(u * Math.PI * 2.2) + 0.005 * Math.cos(u * Math.PI * 4.5);
        break;
      case 'rainy-alley': {
        // Flat wet cobblestone roadway in [0.16, 0.84], C^1 beveled sidewalk CurbLedge on edges
        const leftCurb = (1 - smoothstep01(0.08, 0.16, u)) * 0.022;
        const rightCurb = smoothstep01(0.84, 0.92, u) * 0.022;
        h = leftCurb + rightCurb;
        break;
      }
      case 'cosmic-nebula':
        h = 0.014 * Math.cos(u * Math.PI * 2.6);
        break;
      case 'concert-stage':
      case 'cozy-living-room':
      case 'school-hallway':
      case 'custom':
      default:
        h = 0;
        break;
    }
    samples[i] = h;
  }

  return { setId: world.setId, cols, samples, horizonY };
}

/**
 * Evaluates normalized terrain elevation at `(xNorm, zNorm)` (`0` = flat baseline, positive = uphill).
 */
export function groundHeightAt(field: TerrainField25D, xNorm: number, zNorm: number): number {
  const len = field.samples.length;
  if (len === 0) return 0;
  const u = clamp01(Number.isFinite(xNorm) ? xNorm : 0.5);
  const maxIdx = len - 1;
  const fIdx = u * maxIdx;
  const i0 = Math.floor(fIdx);
  const i1 = i0 < maxIdx ? i0 + 1 : maxIdx;
  const frac = fIdx - i0;
  const baseH = field.samples[i0] + (field.samples[i1] - field.samples[i0]) * frac;
  const z = clamp01(Number.isFinite(zNorm) ? zNorm : 0.78);
  const persp = 0.45 + 0.55 * z;
  return baseH * persp;
}

/**
 * Computes the unit screen-space surface tangent `(tx, ty)` at `(xNorm, zNorm)` for
 * slope-hugging tangent-plane Blinn ground shadows (`ty < 0` on upward-right slopes).
 */
export function groundTangentAt(
  field: TerrainField25D,
  xNorm: number,
  zNorm: number
): { tx: number; ty: number } {
  const eps = 1 / Math.max(32, field.cols * 2);
  const x = clamp01(Number.isFinite(xNorm) ? xNorm : 0.5);
  const x0 = Math.max(0, x - eps);
  const x1 = Math.min(1, x + eps);
  const dx = Math.max(1e-4, x1 - x0);
  const h0 = groundHeightAt(field, x0, zNorm);
  const h1 = groundHeightAt(field, x1, zNorm);
  const dyDxScreen = -(h1 - h0) / dx;
  const invLen = 1 / Math.hypot(1, dyDxScreen);
  return {
    tx: invLen,
    ty: dyDxScreen * invLen,
  };
}

/**
 * Computes bilateral ground compensation (`pelvisDropOffsetPx` + per-foot vertical offsets +
 * quadruped/biped spine slope pitch) so the lower-slope foot reaches cleanly with
 * `legStretch === 1.000` and `|y_sole - groundHeightAt| <= 0.5 px`.
 */
export function computeBilateralGroundCompensation(
  field: TerrainField25D,
  footLX: number,
  footRX: number,
  groundY: number,
  stageH: number,
  quadrupedPaws?: {
    flX: number;
    frX: number;
    blX: number;
    brX: number;
    zFront: number;
    zBack: number;
  } | null
): {
  pelvisDropOffsetPx: number;
  spineSlopePitchRad: number;
  footTargetOffsetLPx: number;
  footTargetOffsetRPx: number;
} {
  const safeH = Number.isFinite(stageH) && stageH > 0 ? stageH : 1;
  const safeGroundY = Number.isFinite(groundY) ? clamp01(groundY) : 0.78;

  if (quadrupedPaws) {
    const hFL = groundHeightAt(field, quadrupedPaws.flX, quadrupedPaws.zFront);
    const hFR = groundHeightAt(field, quadrupedPaws.frX, quadrupedPaws.zFront);
    const hBL = groundHeightAt(field, quadrupedPaws.blX, quadrupedPaws.zBack);
    const hBR = groundHeightAt(field, quadrupedPaws.brX, quadrupedPaws.zBack);
    const minH = Math.min(hFL, hFR, hBL, hBR);

    const hFront = 0.5 * (hFL + hFR);
    const hBack = 0.5 * (hBL + hBR);
    const xFront = 0.5 * (quadrupedPaws.flX + quadrupedPaws.frX);
    const xBack = 0.5 * (quadrupedPaws.blX + quadrupedPaws.brX);
    const dxSpan = xFront - xBack;
    const effDx = Math.abs(dxSpan) > 1e-4 ? dxSpan : 0.18;
    const rawPitch = Math.atan2(-(hFront - hBack), effDx);
    const spineSlopePitchRad = clampRange(rawPitch, -0.65, 0.65);

    const hL = groundHeightAt(field, footLX, quadrupedPaws.zFront);
    const hR = groundHeightAt(field, footRX, quadrupedPaws.zFront);

    return {
      pelvisDropOffsetPx: -minH * safeH,
      spineSlopePitchRad,
      footTargetOffsetLPx: -hL * safeH,
      footTargetOffsetRPx: -hR * safeH,
    };
  }

  const hL = groundHeightAt(field, footLX, safeGroundY);
  const hR = groundHeightAt(field, footRX, safeGroundY);
  const minH = Math.min(hL, hR);
  const dxFeet = footRX - footLX;
  const rawBipedPitch =
    Math.abs(dxFeet) > 1e-4 ? Math.atan2(-(hR - hL), dxFeet) * 0.25 : 0;

  return {
    pelvisDropOffsetPx: -minH * safeH,
    spineSlopePitchRad: clampRange(rawBipedPitch, -0.22, 0.22),
    footTargetOffsetLPx: -hL * safeH,
    footTargetOffsetRPx: -hR * safeH,
  };
}

// ============================================================================
// 2. FOUR SCENE COLLIDERS (`seat`, `lean-surface`, `peek-occluder`, `doorway-portal`)
// ============================================================================

export interface SceneColliderDepthSlice {
  bucketKey: string;
  colliderId: string;
  kind: SceneColliderKind;
  zEff: number;
  clipPortalId?: string | null;
}

export interface EvaluatedSceneColliderOutput {
  ikOverrides: RiggedIKOverrides;
  pelvisDropOffsetPx: number;
  torsoLeanOverrideRad?: number;
  limits?: Partial<{
    minSafeLegDistRatio: number;
    maxLegUpRad: number;
    maxWorldKneeRad: number;
  }>;
  shadowPlaneYNorm?: number;
  depthSlices: SceneColliderDepthSlice[];
  clipPortalId: string | null;
}

/**
 * Evaluates depth-sliced geometry, IK overrides, joint limits, and shadow plane projection
 * for all 4 `SceneColliderKind`s (`seat`, `lean-surface`, `peek-occluder`, `doorway-portal`).
 */
export function evaluateSceneColliderInteraction(
  collider: SceneColliderSpec,
  actorId: string,
  actorPose: {
    groundX: number;
    groundY: number;
    facing: 1 | -1;
    stance?: StanceGaitId;
    stageW: number;
    stageH: number;
    actorW: number;
    actorH: number;
  }
): EvaluatedSceneColliderOutput {
  void actorId;
  const stageW = actorPose.stageW > 0 ? actorPose.stageW : 1;
  const stageH = actorPose.stageH > 0 ? actorPose.stageH : 1;
  const actorW = actorPose.actorW > 0 ? actorPose.actorW : stageW * 0.22;
  const actorH = actorPose.actorH > 0 ? actorPose.actorH : stageH * 0.44;
  const actorXpx = actorPose.groundX * stageW;
  const facing = actorPose.facing >= 0 ? 1 : -1;

  if (collider.kind === 'seat') {
    const seatTopY =
      collider.seatTopY !== undefined && Number.isFinite(collider.seatTopY)
        ? collider.seatTopY
        : collider.groundY - collider.heightNorm * 0.45;
    const armrestY =
      collider.armrestY !== undefined && Number.isFinite(collider.armrestY)
        ? collider.armrestY
        : seatTopY - collider.heightNorm * 0.16;
    const seatFrontX =
      collider.seatFrontX !== undefined && Number.isFinite(collider.seatFrontX)
        ? collider.seatFrontX
        : collider.groundX + facing * collider.widthNorm * 0.42;

    // Anchor around actorPose.groundY so strict interleaving holds:
    // seatBack < actor.torso < seatBase < actor.thighs < nearArmrest
    const nearSeat =
      Math.abs(actorPose.groundX - collider.groundX) <= Math.max(0.25, collider.widthNorm * 1.1);
    const baseZ = nearSeat ? actorPose.groundY : collider.groundY;

    const depthSlices: SceneColliderDepthSlice[] = [
      {
        bucketKey: `collider:${collider.id}:seatBack`,
        colliderId: collider.id,
        kind: 'seat',
        zEff: baseZ - 0.006,
        clipPortalId: null,
      },
      {
        bucketKey: `collider:${collider.id}:seatBase`,
        colliderId: collider.id,
        kind: 'seat',
        zEff: baseZ + 0.001,
        clipPortalId: null,
      },
      {
        bucketKey: `collider:${collider.id}:nearArmrest`,
        colliderId: collider.id,
        kind: 'seat',
        zEff: baseZ + 0.009,
        clipPortalId: null,
      },
    ];

    // Floor Y_w = 0 -> 0.00 px floor sink
    const floorYPx = collider.groundY * stageH;
    const seatFrontDist = Math.abs(seatFrontX - actorPose.groundX);
    const footAnchorX =
      seatFrontDist <= collider.widthNorm * 0.75
        ? seatFrontX * stageW + facing * actorW * 0.05
        : actorXpx + facing * actorW * 0.12;
    const armrestYPx = armrestY * stageH;

    // Pelvis drop from standing hip (~groundY - 0.29*actorH) to seatTopY
    const standingHipY = actorPose.groundY * stageH - actorH * 0.29;
    const rawDropPx = seatTopY * stageH - standingHipY;
    const pelvisDropOffsetPx = clampRange(rawDropPx, -0.12 * actorH, 0.34 * actorH);

    const torsoLeanOverrideRad =
      actorPose.stance === 'sit-slouched' ? facing * 0.16 : -facing * 0.08;

    return {
      ikOverrides: {
        footLeft: { x: footAnchorX - actorW * 0.04, y: floorYPx },
        footRight: { x: footAnchorX + actorW * 0.04, y: floorYPx },
        handLeft: { x: actorXpx + facing * actorW * 0.07, y: armrestYPx },
        handRight: { x: actorXpx + facing * actorW * 0.13, y: armrestYPx },
      },
      pelvisDropOffsetPx,
      torsoLeanOverrideRad,
      limits: {
        minSafeLegDistRatio: 0.36,
        maxLegUpRad: 1.65,
        maxWorldKneeRad: 1.85,
      },
      shadowPlaneYNorm: seatTopY,
      depthSlices,
      clipPortalId: null,
    };
  }

  if (collider.kind === 'lean-surface') {
    const normalX: 1 | -1 =
      collider.wallNormalX !== undefined && Number.isFinite(collider.wallNormalX)
        ? collider.wallNormalX >= 0
          ? 1
          : -1
        : actorPose.groundX >= collider.groundX
          ? 1
          : -1;
    const wallEdgeX = (collider.groundX + normalX * collider.widthNorm * 0.5) * stageW;
    const shoulderBraceY = (collider.groundY - collider.heightNorm * 0.52) * stageH;
    const floorYPx = actorPose.groundY * stageH;

    const ikOverrides: RiggedIKOverrides = {
      footLeft: { x: actorXpx + normalX * actorW * 0.07, y: floorYPx },
      footRight: { x: actorXpx + normalX * actorW * 0.15, y: floorYPx },
      handLeft: normalX > 0 ? { x: wallEdgeX, y: shoulderBraceY } : null,
      handRight: normalX < 0 ? { x: wallEdgeX, y: shoulderBraceY } : null,
    };

    return {
      ikOverrides,
      pelvisDropOffsetPx: 0,
      torsoLeanOverrideRad: -normalX * 0.14,
      shadowPlaneYNorm: collider.groundY,
      depthSlices: [
        {
          bucketKey: `collider:${collider.id}:leanSurface`,
          colliderId: collider.id,
          kind: 'lean-surface',
          zEff: Math.min(collider.groundY, actorPose.groundY) - 0.004,
          clipPortalId: null,
        },
      ],
      clipPortalId: null,
    };
  }

  if (collider.kind === 'peek-occluder') {
    const peekSide: 1 | -1 = actorPose.groundX >= collider.groundX ? 1 : -1;
    const pillarEdgeX = (collider.groundX + peekSide * collider.widthNorm * 0.5) * stageW;
    const peekHandY = (collider.groundY - collider.heightNorm * 0.55) * stageH;

    const ikOverrides: RiggedIKOverrides = {
      handLeft: peekSide > 0 ? { x: pillarEdgeX, y: peekHandY } : null,
      handRight: peekSide < 0 ? { x: pillarEdgeX, y: peekHandY } : null,
      headOffset: { x: peekSide * actorW * 0.14, y: 0 },
    };

    // Occluder sits between actor torso (`groundY`) and peeking front hand (`groundY + 0.008`)
    const zEff = Math.max(collider.groundY, actorPose.groundY) + 0.004;

    return {
      ikOverrides,
      pelvisDropOffsetPx: 0,
      torsoLeanOverrideRad: peekSide * 0.18,
      shadowPlaneYNorm: collider.groundY,
      depthSlices: [
        {
          bucketKey: `collider:${collider.id}:peekOccluder`,
          colliderId: collider.id,
          kind: 'peek-occluder',
          zEff,
          clipPortalId: null,
        },
      ],
      clipPortalId: null,
    };
  }

  // 'doorway-portal': Z2_interior < Z4_inside (clipped) < Z2_facade + doorLeaf < Z4_outside
  const doorOpenRatio = clamp01(collider.doorOpenRatio ?? 0.85);
  const isInsidePortal = actorPose.groundY < collider.groundY;
  const clipPortalId = isInsidePortal ? collider.id : null;
  const handleY = (collider.groundY - collider.heightNorm * 0.44) * stageH;
  const handleX = (collider.groundX + collider.widthNorm * 0.25) * stageW;

  const depthSlices: SceneColliderDepthSlice[] = [
    {
      bucketKey: `collider:${collider.id}:portalInterior`,
      colliderId: collider.id,
      kind: 'doorway-portal',
      zEff: collider.groundY - 0.016,
      clipPortalId: null,
    },
    {
      bucketKey: `collider:${collider.id}:portalFacade`,
      colliderId: collider.id,
      kind: 'doorway-portal',
      zEff: collider.groundY - 0.001,
      clipPortalId: collider.id,
    },
    {
      bucketKey: `collider:${collider.id}:portalDoorLeaf`,
      colliderId: collider.id,
      kind: 'doorway-portal',
      zEff: collider.groundY + (doorOpenRatio > 0.5 ? 0.002 : 0.0005),
      clipPortalId: collider.id,
    },
  ];

  return {
    ikOverrides:
      doorOpenRatio < 0.7
        ? {
            handRight: facing >= 0 ? { x: handleX, y: handleY } : null,
            handLeft: facing < 0 ? { x: handleX, y: handleY } : null,
          }
        : {},
    pelvisDropOffsetPx: 0,
    shadowPlaneYNorm: collider.groundY,
    depthSlices,
    clipPortalId,
  };
}

// ============================================================================
// 3. SINGLE-SOURCE WIND GUST FIELD (`sampleWindGustField`)
// ============================================================================

/**
 * Closed-form multi-octave spatial + temporal wind gust field (`0` randomness, `0` global state).
 * Attenuates wind velocity and gust factor by `0.15x` inside an active `umbrellaCone`.
 */
export function sampleWindGustField(
  xNorm: number,
  yNorm: number,
  globalTimeSec: number,
  world: Pick<FilmWorldConfig, 'setId' | 'weather' | 'windStrength'>,
  umbrellaCone?: { tipX: number; tipY: number; radius: number } | null
): { vx: number; vy: number; gustFactor: number } {
  const x = Number.isFinite(xNorm) ? xNorm : 0.5;
  const y = Number.isFinite(yNorm) ? yNorm : 0.5;
  const t = Number.isFinite(globalTimeSec) ? globalTimeSec : 0;
  const baseWind = Number.isFinite(world.windStrength) ? world.windStrength : 0;

  const isIndoor =
    world.setId === 'concert-stage' ||
    world.setId === 'cozy-living-room' ||
    world.setId === 'school-hallway';
  const indoorScale = isIndoor ? 0.25 : 1.0;
  const weatherDraft =
    world.weather === 'rain'
      ? 0.14
      : world.weather === 'wind-leaves'
        ? 0.18
        : world.weather === 'snow'
          ? 0.08
          : 0;
  const effWind =
    baseWind * indoorScale + (Math.abs(baseWind) < 1e-4 ? weatherDraft * indoorScale : 0);

  const dirSign = effWind >= 0 ? 1 : -1;
  const advectX = x - dirSign * t * 0.42;

  const oct1 = Math.sin(advectX * 4.2 + y * 1.7 + t * 1.9);
  const oct2 = 0.5 * Math.sin(advectX * 9.3 - y * 3.1 + t * 3.7 + 1.1);
  const oct3 = 0.25 * Math.cos(advectX * 17.6 + y * 5.4 - t * 6.3 + 2.4);
  const wave = (oct1 + oct2 + oct3) / 1.75;
  const rawGustFactor = 1.0 + 0.55 * wave;

  let atten = 1.0;
  if (umbrellaCone && Number.isFinite(umbrellaCone.radius) && umbrellaCone.radius > 0) {
    const r = umbrellaCone.radius;
    const dx = Math.abs(x - umbrellaCone.tipX);
    const dy = y - umbrellaCone.tipY;
    if (dy >= -r * 0.35 && dy <= r * 3.5) {
      if (dy < 0) {
        const nx = dx / r;
        const ny = dy / (r * 0.35);
        if (nx * nx + ny * ny <= 1.0) {
          atten = 0.15;
        }
      } else {
        const coneR = r * Math.min(1.25, 1.0 + (dy / r) * 0.12);
        if (dx <= coneR) {
          atten = 0.15;
        }
      }
    }
  }

  const vx = effWind * rawGustFactor * atten;
  const vy =
    (0.14 * effWind * (oct2 - oct3) +
      0.04 * Math.abs(effWind) * Math.sin(t * 2.9 + x * 6.0)) *
    atten;

  return {
    vx,
    vy,
    gustFactor: rawGustFactor * atten,
  };
}

// ============================================================================
// 4. ZERO-GC 96-SLOT FOOT DECAL RING BUFFER & 8 GROUND SURFACE KINDS
// ============================================================================

export type GroundSurfaceKind =
  | 'puddle'
  | 'cobble-dry'
  | 'snow'
  | 'dirt'
  | 'wood-stage'
  | 'grass'
  | 'sandstone'
  | 'hallway-tile';

export const FOOT_DECAL_MAX_SLOTS = 96;
export const FOOT_DECAL_STRIDE_FLOATS = 8;

export const FOOT_DECAL_KIND_FOOTPRINT = 0;
export const FOOT_DECAL_KIND_PUDDLE_RIPPLE = 1;
export const FOOT_DECAL_KIND_DUST_PUFF = 2;
export const FOOT_DECAL_KIND_SKID_STREAK = 3;

export const GROUND_SURFACE_KIND_ORDER: readonly GroundSurfaceKind[] = [
  'puddle',
  'cobble-dry',
  'snow',
  'dirt',
  'wood-stage',
  'grass',
  'sandstone',
  'hallway-tile',
] as const;

function groundSurfaceToCode(surface: GroundSurfaceKind): number {
  switch (surface) {
    case 'puddle':
      return 0;
    case 'cobble-dry':
      return 1;
    case 'snow':
      return 2;
    case 'dirt':
      return 3;
    case 'wood-stage':
      return 4;
    case 'grass':
      return 5;
    case 'sandstone':
      return 6;
    case 'hallway-tile':
      return 7;
  }
}

/**
 * Allocates a zero-GC `96`-slot (`768`-float) flat ring buffer:
 * `[x, y, z, radius, spawnSec, lifeSec, surfaceCode, kindCode]`.
 */
export function createFootDecalRingBuffer(): Float32Array {
  return new Float32Array(FOOT_DECAL_MAX_SLOTS * FOOT_DECAL_STRIDE_FLOATS);
}

/**
 * Returns `true` strictly when `(xNorm, zNorm)` falls inside an actual liquid puddle basin.
 * Strictly `false` on `'concert-stage'`, indoor sets, `'snow'`, and dry `'cobble-dry'` zones.
 */
export function isPointInPuddleMask(
  xNorm: number,
  zNorm: number,
  world: Pick<FilmWorldConfig, 'setId' | 'weather'>
): boolean {
  if (
    world.setId === 'concert-stage' ||
    world.setId === 'cozy-living-room' ||
    world.setId === 'school-hallway' ||
    world.setId === 'cosmic-nebula'
  ) {
    return false;
  }
  if (world.weather === 'snow') {
    return false;
  }

  const x = clamp01(Number.isFinite(xNorm) ? xNorm : 0.5);
  const z = clamp01(Number.isFinite(zNorm) ? zNorm : 0.78);

  if (world.setId === 'rainy-alley') {
    // Matches the 3 wet puddle basins drawn in Z3 cobblestone floor (horizonY ~ 0.58)
    const d1x = (x - 0.54) / 0.15;
    const d1z = (z - 0.7144) / 0.048;
    if (d1x * d1x + d1z * d1z <= 1.0) return true;

    const d2x = (x - 0.24) / 0.12;
    const d2z = (z - 0.8152) / 0.038;
    if (d2x * d2x + d2z * d2z <= 1.0) return true;

    const d3x = (x - 0.76) / 0.13;
    const d3z = (z - 0.8656) / 0.042;
    if (d3x * d3x + d3z * d3z <= 1.0) return true;

    return false;
  }

  if (world.weather === 'rain') {
    const dx = (x - 0.35) / 0.08;
    const dz = (z - 0.8) / 0.035;
    return dx * dx + dz * dz <= 1.0;
  }

  return false;
}

/**
 * Resolves the ground material surface kind at `(xNorm, zNorm)` across all 8 `GroundSurfaceKind`s.
 */
export function resolveGroundSurfaceAt(
  xNorm: number,
  zNorm: number,
  world: Pick<FilmWorldConfig, 'setId' | 'weather'>
): GroundSurfaceKind {
  if (isPointInPuddleMask(xNorm, zNorm, world)) {
    return 'puddle';
  }

  const isIndoor =
    world.setId === 'concert-stage' ||
    world.setId === 'cozy-living-room' ||
    world.setId === 'school-hallway' ||
    world.setId === 'cosmic-nebula';
  if (world.weather === 'snow' && !isIndoor) {
    return 'snow';
  }

  const x = clamp01(Number.isFinite(xNorm) ? xNorm : 0.5);
  const z = clamp01(Number.isFinite(zNorm) ? zNorm : 0.78);

  switch (world.setId) {
    case 'rainy-alley':
      return 'cobble-dry';
    case 'concert-stage':
    case 'cozy-living-room':
      return 'wood-stage';
    case 'school-hallway':
      return 'hallway-tile';
    case 'canyon-chase':
    case 'cosmic-nebula':
      return 'sandstone';
    case 'golden-hill':
      return Math.abs(x - 0.5) < 0.24 && z > 0.7 && z < 0.86 ? 'dirt' : 'grass';
    case 'moonlit-forest':
    case 'forest':
      return Math.abs(x - 0.5) < 0.18 && z > 0.72 && z < 0.84 ? 'dirt' : 'grass';
    case 'custom':
    default:
      return 'dirt';
  }
}

function writeDecalSlot(
  ring: Float32Array,
  slot: number,
  x: number,
  y: number,
  z: number,
  radius: number,
  spawnSec: number,
  lifeSec: number,
  surfaceCode: number,
  kindCode: number
): void {
  const off = slot * FOOT_DECAL_STRIDE_FLOATS;
  ring[off] = x;
  ring[off + 1] = y;
  ring[off + 2] = z;
  ring[off + 3] = radius;
  ring[off + 4] = spawnSec;
  ring[off + 5] = lifeSec;
  ring[off + 6] = surfaceCode;
  ring[off + 7] = kindCode;
}

/**
 * Scrub-deterministic binary-search reconstruction of active footstep, ripple, dust, and
 * floor-skid decals in `[tSec - maxLifeSec, tSec]`. Strictly `0 B` heap allocation per call.
 */
export function reconstructActiveDecalsAtTime(
  ring: Float32Array,
  events: ReadonlyArray<{
    tSec: number;
    x: number;
    y: number;
    z: number;
    vx: number;
    verticalLiftNorm: number;
    kind: 'footstep' | 'skid' | 'landing';
  }>,
  tSec: number,
  world: Pick<FilmWorldConfig, 'setId' | 'weather'>,
  maxLifeSec = 1.4
): number {
  const maxSlots = Math.min(
    FOOT_DECAL_MAX_SLOTS,
    Math.floor(ring.length / FOOT_DECAL_STRIDE_FLOATS)
  );
  if (maxSlots <= 0) return 0;

  const n = events.length;
  if (n === 0 || !Number.isFinite(tSec)) {
    ring.fill(0, 0, maxSlots * FOOT_DECAL_STRIDE_FLOATS);
    return 0;
  }

  const life = Number.isFinite(maxLifeSec) && maxLifeSec > 0 ? maxLifeSec : 1.4;
  const tMin = tSec - life;

  // Binary search lower bound: first event with tSec >= tMin
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (events[mid].tSec < tMin) lo = mid + 1;
    else hi = mid;
  }
  const startIdx = lo;

  // Binary search upper bound: first event with tSec > tSec
  lo = startIdx;
  hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (events[mid].tSec <= tSec) lo = mid + 1;
    else hi = mid;
  }
  const endIdx = lo;

  if (endIdx <= startIdx) {
    ring.fill(0, 0, maxSlots * FOOT_DECAL_STRIDE_FLOATS);
    return 0;
  }

  const scanStart = Math.max(startIdx, endIdx - maxSlots);
  let totalWritten = 0;

  for (let i = scanStart; i < endIdx; i++) {
    const ev = events[i];
    const surface = resolveGroundSurfaceAt(ev.x, ev.z, world);
    const surfaceCode = groundSurfaceToCode(surface);
    const absVx = Math.abs(ev.vx);
    const isSkid = ev.kind === 'skid' || (absVx > 0.25 && ev.verticalLiftNorm < 0.02);

    if (isSkid) {
      const skidRadius = Math.min(0.08, 0.018 + absVx * 0.025);
      writeDecalSlot(
        ring,
        totalWritten % maxSlots,
        ev.x,
        ev.y,
        ev.z,
        skidRadius,
        ev.tSec,
        life * 0.85,
        surfaceCode,
        FOOT_DECAL_KIND_SKID_STREAK
      );
      totalWritten++;

      const dustRadius = Math.min(0.06, 0.015 + absVx * 0.02);
      const secondaryKind =
        surface === 'puddle' ? FOOT_DECAL_KIND_PUDDLE_RIPPLE : FOOT_DECAL_KIND_DUST_PUFF;
      writeDecalSlot(
        ring,
        totalWritten % maxSlots,
        ev.x,
        ev.y,
        ev.z,
        dustRadius,
        ev.tSec,
        life * 0.55,
        surfaceCode,
        secondaryKind
      );
      totalWritten++;
    } else if (surface === 'puddle') {
      const rippleRadius = ev.kind === 'landing' ? 0.048 : 0.032;
      writeDecalSlot(
        ring,
        totalWritten % maxSlots,
        ev.x,
        ev.y,
        ev.z,
        rippleRadius,
        ev.tSec,
        life,
        surfaceCode,
        FOOT_DECAL_KIND_PUDDLE_RIPPLE
      );
      totalWritten++;
    } else {
      const printRadius = ev.kind === 'landing' ? 0.028 : 0.018;
      writeDecalSlot(
        ring,
        totalWritten % maxSlots,
        ev.x,
        ev.y,
        ev.z,
        printRadius,
        ev.tSec,
        life,
        surfaceCode,
        FOOT_DECAL_KIND_FOOTPRINT
      );
      totalWritten++;

      if (
        ev.kind === 'landing' ||
        surface === 'dirt' ||
        surface === 'sandstone' ||
        surface === 'snow'
      ) {
        const dustRadius = ev.kind === 'landing' ? 0.042 : 0.022;
        writeDecalSlot(
          ring,
          totalWritten % maxSlots,
          ev.x,
          ev.y,
          ev.z,
          dustRadius,
          ev.tSec,
          life * 0.55,
          surfaceCode,
          FOOT_DECAL_KIND_DUST_PUFF
        );
        totalWritten++;
      }
    }
  }

  const activeCount = totalWritten < maxSlots ? totalWritten : maxSlots;
  if (activeCount < maxSlots) {
    ring.fill(0, activeCount * FOOT_DECAL_STRIDE_FLOATS, maxSlots * FOOT_DECAL_STRIDE_FLOATS);
  }
  return activeCount;
}

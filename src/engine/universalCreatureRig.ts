import type { DrawingAnatomy, RiggedIKOverrides } from './cartoonMotionEngine';
import {
  classifyCreatureFromMedialField,
  classifyUnifiedCreatureRGBA,
  computeAlphaEdtAndSkeleton,
  type AlphaMedialAxisField,
} from './autoRigSetupEngine';
import {
  buildConformingSkinnedMeshRGBA,
  normalizeCanonicalJointOverrides,
  type ConformingMeshBuildOptions,
  type ConformingSkinnedMesh,
  type RestBoneSpec,
  type SkinBoneId,
  type UniversalCreatureClass,
} from './conformingMeshEngine';
import { buildEyeInpaintAndFaceAuxAtlas } from './eyeLayerInpaint';
import { buildFacialArchetypeProfileRGBA, planFaceTopologyForStage1 } from './faceDecomposition';
import {
  evaluatePolarCoRPoint2D,
  RENDER_PARITY_SPEC,
  unwrapAngleNear,
  type GpuBoneTransform2D,
} from './renderParitySpec';
import type { Vec2 } from './skeletonSkinEngine';
import {
  inpaintBehindLimbSocketsRGBA,
  type SocketMiniAtlas,
  type SocketSubPatch,
  type SocketTopologyConfig,
} from './socketInpaint';
import { buildStage1ConformingCdt, type Stage1CdtMeshOutput } from './stage1CdtEngine';
import { computeUnifiedBarrierSkinWeights } from './unifiedBarrierSkinWeights';
import type { FacePartRole, FacialArchetypeProfile } from '../types/masterRig';

/**
 * INKTROPE V4 Universal 7-Class Creature Rig & Biomechanics Engine
 * ----------------------------------------------------------------
 * 100% isolated from the battle-tested 21-bone humanoid core so humanoid rigs NEVER regress!
 * Supports ALL 7 biological & mechanical creature classes using the EXACT same
 * `ConformingSkinnedMesh` + 24-bone unwrapped `so(2)` + Positive Polar `evaluatePolarCoRPoint2D` contract:
 *   1. humanoid            (21 bones — delegates to canonical humanoid V3 core)
 *   2. quadruped           (19 bones — cat, dog, horse, lion, fox, 4-legged dragon)
 *   3. avian_winged        (16 bones — bird, owl, eagle, bat, butterfly, fairy, flying dragon)
 *   4. aquatic_fish        (11 bones — fish, shark, whale, dolphin, seahorse)
 *   5. serpentine_tentacle (16 bones — snake, caterpillar, worm, octopus, squid)
 *   6. biped_tailed        (24 bones — T-Rex, dinosaur, kangaroo, giant monster/mech)
 *   7. amorphous_vehicle   ( 9 bones — ghost, slime, cloud, mushroom, car, train, spaceship)
 */

export type UniversalActionId =
  | 'walk-natural'
  | 'trot'
  | 'gallop'
  | 'sprint'
  | 'sneak-tiptoe'
  | 'fly-flap'
  | 'soar-glide'
  | 'dive'
  | 'swim-cruise'
  | 'slither'
  | 'roll-drive'
  | 'sit-rest'
  | 'pounce-leap'
  | 'startle-jump'
  | 'roar-angry'
  | 'laugh-joy'
  | 'cry-sad'
  | 'talk-expressive'
  | 'listen-nod'
  | 'wave-greet'
  | 'turn-around-360'
  | 'pickup-prop'
  | 'hand-over-prop'
  | 'high-five-hug'
  | 'fall-comedic'
  | 'sleep-breathe';

export interface CreatureClassMeta {
  id: UniversalCreatureClass;
  labelTr: string;
  labelEn: string;
  boneCount: number;
  defaultAction: UniversalActionId;
  recommendedActions: UniversalActionId[];
}

export const UNIVERSAL_CREATURE_CATALOG: Record<UniversalCreatureClass, CreatureClassMeta> = {
  humanoid: {
    id: 'humanoid',
    labelTr: 'İnsan',
    labelEn: 'Humanoid',
    boneCount: 21,
    defaultAction: 'walk-natural',
    recommendedActions: [
      'walk-natural',
      'sprint',
      'sneak-tiptoe',
      'sit-rest',
      'wave-greet',
      'talk-expressive',
      'hand-over-prop',
      'pickup-prop',
      'laugh-joy',
      'startle-jump',
      'turn-around-360',
      'high-five-hug',
    ],
  },
  quadruped: {
    id: 'quadruped',
    labelTr: '4 Ayaklı',
    labelEn: 'Quadruped',
    boneCount: 19,
    defaultAction: 'walk-natural',
    recommendedActions: [
      'walk-natural',
      'trot',
      'gallop',
      'sneak-tiptoe',
      'sit-rest',
      'pounce-leap',
      'startle-jump',
      'roar-angry',
      'laugh-joy',
      'sleep-breathe',
      'talk-expressive',
      'turn-around-360',
    ],
  },
  avian_winged: {
    id: 'avian_winged',
    labelTr: 'Kanatlı',
    labelEn: 'Winged',
    boneCount: 16,
    defaultAction: 'fly-flap',
    recommendedActions: [
      'fly-flap',
      'soar-glide',
      'dive',
      'walk-natural',
      'sit-rest',
      'startle-jump',
      'talk-expressive',
      'laugh-joy',
      'wave-greet',
      'sleep-breathe',
      'turn-around-360',
    ],
  },
  aquatic_fish: {
    id: 'aquatic_fish',
    labelTr: 'Balık',
    labelEn: 'Aquatic',
    boneCount: 11,
    defaultAction: 'swim-cruise',
    recommendedActions: [
      'swim-cruise',
      'sprint',
      'dive',
      'startle-jump',
      'laugh-joy',
      'talk-expressive',
      'sleep-breathe',
      'turn-around-360',
    ],
  },
  serpentine_tentacle: {
    id: 'serpentine_tentacle',
    labelTr: 'Yılan / Ahtapot',
    labelEn: 'Serpentine',
    boneCount: 16,
    defaultAction: 'slither',
    recommendedActions: [
      'slither',
      'swim-cruise',
      'pounce-leap',
      'roar-angry',
      'talk-expressive',
      'laugh-joy',
      'sleep-breathe',
      'wave-greet',
    ],
  },
  biped_tailed: {
    id: 'biped_tailed',
    labelTr: 'Dinozor',
    labelEn: 'Tailed Biped',
    boneCount: 24,
    defaultAction: 'walk-natural',
    recommendedActions: [
      'walk-natural',
      'sprint',
      'roar-angry',
      'pounce-leap',
      'hand-over-prop',
      'laugh-joy',
      'talk-expressive',
      'sit-rest',
      'wave-greet',
      'startle-jump',
      'turn-around-360',
    ],
  },
  amorphous_vehicle: {
    id: 'amorphous_vehicle',
    labelTr: 'Serbest / Araç',
    labelEn: 'Free / Vehicle',
    boneCount: 9,
    defaultAction: 'roll-drive',
    recommendedActions: [
      'roll-drive',
      'walk-natural',
      'sprint',
      'startle-jump',
      'laugh-joy',
      'talk-expressive',
      'sleep-breathe',
      'fall-comedic',
      'turn-around-360',
    ],
  },
};

export interface UniversalCreaturePoseInput {
  timeSec: number;
  action: UniversalActionId;
  intensity?: number; // 0..1.4, default 1.0
  facingLeft?: boolean;
  headTiltRad?: number;
  mouthOpen?: number;
  /** Optional 2.5D yaw angle in degrees (-180..+180) */
  yawDeg?: number;
  /** Optional normalized horizontal hip shift (-1..+1 of bounds.w) */
  hipShiftX?: number;
  /** Optional normalized vertical hip lift (-1..+1 of bounds.h) */
  hipLiftY?: number;
  /** Optional explicit world-space mirror axis X (overrides default pelvis mirror axis) */
  mirrorAxisX?: number | null;
  /** Optional interactive IK overrides for live bounding-box & extremity reach */
  ikOverrides?: RiggedIKOverrides | null;
}

export interface EvaluatedUniversalCreatureResult {
  positions: Float32Array;
  gpuBones: GpuBoneTransform2D[];
  bbox: { minX: number; minY: number; maxX: number; maxY: number };
  /** Alias matching humanoid EvaluatedSkinnedPose contract */
  screenBbox: { minX: number; minY: number; maxX: number; maxY: number };
  headAnchor: Vec2;
  /** World-space eye anchors transformed by head bone (enables creature facial acting!) */
  eyeAnchors?: { left: Vec2; right: Vec2 };
  /** Diagnostics proving 0 inversions & finite geometry */
  invertedTriangles: number;
  maxBoneAngleDeg: number;
}

const _creatureEyeRestAnchors = new WeakMap<
  ConformingSkinnedMesh,
  { left: Vec2; right: Vec2 }
>();

export function getCreatureRestEyeAnchors(
  mesh: ConformingSkinnedMesh | null | undefined
): { left: Vec2; right: Vec2 } | undefined {
  return mesh ? _creatureEyeRestAnchors.get(mesh) : undefined;
}

// ============================================================================
// 1. ZERO-COST GEOMETRIC CREATURE CLASSIFIER (0 ms, $0, deterministic!)
// ============================================================================

const CREATURE_SQUASH_MIN = 0.65;
const CREATURE_SQUASH_MAX = 1.45;

export function getCreatureHeadBoneIdx(creatureClass: UniversalCreatureClass): number {
  switch (creatureClass) {
    case 'humanoid':
      return 2;
    case 'quadruped':
      return 4;
    case 'avian_winged':
      return 3;
    case 'aquatic_fish':
      return 0;
    case 'serpentine_tentacle':
      return 0;
    case 'biped_tailed':
      return 2;
    case 'amorphous_vehicle':
      return 1;
  }
}

function defaultCreatureFallbackAnatomy(): DrawingAnatomy {
  return {
    centerX: 0.5,
    headEndV: 0.36,
    headCenterX: 0.5,
    headCenterY: 0.22,
    mouthX: 0.5,
    mouthY: 0.29,
    mouthScale: 1,
    neckX: 0.5,
    neckY: 0.38,
    hipV: 0.62,
    shoulderLeftX: 0.36,
    shoulderRightX: 0.64,
    shoulderY: 0.41,
    handLeftX: 0.25,
    handLeftY: 0.58,
    handRightX: 0.75,
    handRightY: 0.58,
    footLeftX: 0.42,
    footRightX: 0.58,
    groundV: 0.92,
    bipedal: false,
    isRobedHumanoid: false,
  };
}

function measureFieldBandMetrics(
  field: AlphaMedialAxisField,
  v0: number,
  v1: number
): { avgRuns: number; avgSpan: number; maxSpan: number } {
  const { gw, mask, minX, maxX, minY, maxY } = field;
  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const y0 = minY + Math.floor(v0 * bh);
  const y1 = Math.min(maxY, minY + Math.ceil(v1 * bh));
  let runsSum = 0;
  let rows = 0;
  let widthSum = 0;
  let maxSpan = 0;
  for (let y = y0; y <= y1; y++) {
    let inRun = false;
    let runs = 0;
    let rMin = maxX;
    let rMax = minX;
    const row = y * gw;
    for (let x = minX; x <= maxX; x++) {
      if (mask[row + x]) {
        if (!inRun) {
          runs++;
          inRun = true;
        }
        if (x < rMin) rMin = x;
        if (x > rMax) rMax = x;
      } else {
        inRun = false;
      }
    }
    if (runs > 0) {
      const span = (rMax - rMin + 1) / bw;
      runsSum += runs;
      widthSum += span;
      if (span > maxSpan) maxSpan = span;
      rows++;
    }
  }
  return {
    avgRuns: rows > 0 ? runsSum / rows : 1,
    avgSpan: rows > 0 ? widthSum / rows : 0.5,
    maxSpan,
  };
}

function detectFoldedWingBeakRGBA(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  field: AlphaMedialAxisField
): boolean {
  const { gw, gh, mask, minX, maxX, minY, maxY } = field;
  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  if (bw < 10 || bh < 14) return false;

  const headBandEnd = Math.min(maxY, minY + Math.floor(bh * 0.36));
  const headBandH = Math.max(1, headBandEnd - minY + 1);
  const colHeights = new Int32Array(gw);
  let maxColH = 0;
  let headMinX = maxX + 1;
  let headMaxX = minX - 1;
  for (let x = minX; x <= maxX; x++) {
    let ch = 0;
    for (let y = minY; y <= headBandEnd; y++) {
      if (mask[y * gw + x]) ch++;
    }
    colHeights[x] = ch;
    if (ch > 0) {
      if (x < headMinX) headMinX = x;
      if (x > headMaxX) headMaxX = x;
      if (ch > maxColH) maxColH = ch;
    }
  }
  if (maxColH < 4 || headMaxX <= headMinX + 4) return false;

  let cxSum = 0;
  let cxCnt = 0;
  for (let x = headMinX; x <= headMaxX; x++) {
    if (colHeights[x] >= maxColH * 0.84) {
      cxSum += x;
      cxCnt++;
    }
  }
  const craniumCx = cxCnt > 0 ? cxSum / cxCnt : (headMinX + headMaxX) * 0.5;
  const leftSpan = craniumCx - headMinX;
  const rightSpan = headMaxX - craniumCx;
  const craniumHalfW = Math.min(leftSpan, rightSpan, Math.max(2, headBandH * 0.62));
  const protrusionPx = Math.max(0, Math.max(leftSpan, rightSpan) - craniumHalfW);
  const beakProtrusionRatio = protrusionPx / Math.max(4, craniumHalfW * 2);
  if (beakProtrusionRatio <= 0.22) return false;

  const rightSide = rightSpan >= leftSpan;
  const tipX0 = rightSide
    ? Math.max(headMinX, Math.round(headMaxX - protrusionPx * 0.55))
    : headMinX;
  const tipX1 = rightSide
    ? headMaxX
    : Math.min(headMaxX, Math.round(headMinX + protrusionPx * 0.55));
  let tipMaxH = 0;
  for (let x = tipX0; x <= tipX1; x++) {
    if (colHeights[x] > tipMaxH) tipMaxH = colHeights[x];
  }
  if (tipMaxH === 0 || tipMaxH > maxColH * 0.68) return false;

  // Verify protruding tip either cleanly tapers or carries high-chroma beak pixels in full RGBA
  const px0 = Math.max(0, Math.floor((tipX0 / Math.max(1, gw - 1)) * (srcW - 1)));
  const px1 = Math.min(srcW - 1, Math.ceil((tipX1 / Math.max(1, gw - 1)) * (srcW - 1)));
  const py0 = Math.max(0, Math.floor((minY / Math.max(1, gh - 1)) * (srcH - 1)));
  const py1 = Math.min(srcH - 1, Math.ceil((headBandEnd / Math.max(1, gh - 1)) * (srcH - 1)));
  let tipOp = 0;
  let highChroma = 0;
  for (let y = py0; y <= py1; y++) {
    const row = y * srcW;
    for (let x = px0; x <= px1; x++) {
      const o = (row + x) * 4;
      if (rgba[o + 3] < 48) continue;
      tipOp++;
      const r = rgba[o];
      const g = rgba[o + 1];
      const b = rgba[o + 2];
      const mx = r > g ? (r > b ? r : b) : g > b ? g : b;
      const mn = r < g ? (r < b ? r : b) : g < b ? g : b;
      if (mx - mn > 48) highChroma++;
    }
  }
  return tipMaxH <= maxColH * 0.62 || (tipOp >= 4 && highChroma / tipOp >= 0.35);
}

function detectCreatureRigidMechanicalRGBA(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  creatureClass: UniversalCreatureClass,
  anatomy: DrawingAnatomy,
  isRobedHumanoid: boolean,
  precomputedProfile?: FacialArchetypeProfile
): boolean {
  if (isRobedHumanoid) return false;
  if (srcW < 16 || srcH < 16 || rgba.length < srcW * srcH * 4) return false;

  const profile =
    precomputedProfile ??
    buildFacialArchetypeProfileRGBA(rgba, rgba, srcW, srcH, anatomy, creatureClass, {
      isRobedHumanoid,
      headBoneIdx: getCreatureHeadBoneIdx(creatureClass),
    });

  const hasMechanicalTraits =
    Boolean(profile.visorBoxUV) ||
    profile.capability.eyeCapability === 'led_visor' ||
    profile.capability.mouthCapability === 'mech_jaw_plate' ||
    profile.capability.mouthCapability === 'visor_eq_vent';

  if (hasMechanicalTraits) return true;

  if (profile.isRigidMechanical && creatureClass === 'humanoid') {
    const backFill = profile.stylePalette.backHeadFillRgba;
    const backLum = 0.299 * backFill[0] + 0.587 * backFill[1] + 0.114 * backFill[2];
    const isWarmBackFill =
      backFill[3] >= 128 &&
      ((backFill[0] > backFill[2] + 12 && backFill[0] >= backFill[1]) || backLum > 218);
    if (!isWarmBackFill) {
      const hb = profile.mouthBoxUV;
      void hb;
      // Check head/upper region color neutrality/metallic coolness
      const hx0 = Math.max(0, Math.floor(srcW * 0.25));
      const hx1 = Math.min(srcW - 1, Math.ceil(srcW * 0.75));
      const hy0 = Math.max(0, Math.floor(srcH * 0.08));
      const hy1 = Math.min(srcH - 1, Math.ceil(Math.max(0.2, anatomy.headEndV) * srcH));
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let cnt = 0;
      for (let y = hy0; y <= hy1; y += 2) {
        for (let x = hx0; x <= hx1; x += 2) {
          const o = (y * srcW + x) * 4;
          if (rgba[o + 3] >= 128) {
            const pLum = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
            if (pLum >= 75) {
              rSum += rgba[o];
              gSum += rgba[o + 1];
              bSum += rgba[o + 2];
              cnt++;
            }
          }
        }
      }
      if (cnt > 0) {
        const mr = rSum / cnt;
        const mg = gSum / cnt;
        const mb = bSum / cnt;
        const lum = 0.299 * mr + 0.587 * mg + 0.114 * mb;
        const chroma = Math.max(mr, mg, mb) - Math.min(mr, mg, mb);
        const isWarmOrSkin = (mr > mb + 12 && mr >= mg) || lum > 218;
        if (!isWarmOrSkin && (chroma <= 24 || mb > mr + 6) && lum >= 80 && lum <= 218) {
          return true;
        }
      }
    }
  }

  if (creatureClass === 'amorphous_vehicle') {
    // Check boxy rectangular chassis contour (distinguishes mechanical cars/trains from rounded clouds/ghosts)
    let minX = srcW;
    let maxX = -1;
    let minY = srcH;
    let maxY = -1;
    for (let y = 0; y < srcH; y++) {
      const row = y * srcW;
      for (let x = 0; x < srcW; x++) {
        if (rgba[(row + x) * 4 + 3] >= 64) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    if (bw >= 20 && bh >= 20) {
      // Measure top/left/right flatness against bbox edges (curved domes/blobs taper away from corners!)
      let topTouch = 0;
      let topCols = 0;
      for (let x = minX + Math.floor(bw * 0.12); x <= maxX - Math.floor(bw * 0.12); x++) {
        topCols++;
        let firstY = -1;
        for (let y = minY; y <= Math.min(maxY, minY + Math.floor(bh * 0.35)); y++) {
          if (rgba[(y * srcW + x) * 4 + 3] >= 64) {
            firstY = y;
            break;
          }
        }
        if (firstY >= 0 && firstY - minY <= Math.max(2, Math.round(bh * 0.04))) {
          topTouch++;
        }
      }
      let sideTouch = 0;
      let sideRows = 0;
      for (let y = minY + Math.floor(bh * 0.12); y <= maxY - Math.floor(bh * 0.12); y++) {
        sideRows += 2;
        let lx = -1;
        let rx = -1;
        for (let x = minX; x <= maxX; x++) {
          if (rgba[(y * srcW + x) * 4 + 3] >= 64) {
            if (lx < 0) lx = x;
            rx = x;
          }
        }
        const tolX = Math.max(2, Math.round(bw * 0.04));
        if (lx >= 0 && lx - minX <= tolX) sideTouch++;
        if (rx >= 0 && maxX - rx <= tolX) sideTouch++;
      }
      const topFlat = topCols > 0 ? topTouch / topCols : 0;
      const sideFlat = sideRows > 0 ? sideTouch / sideRows : 0;
      if (topFlat >= 0.78 && sideFlat >= 0.72) {
        return true;
      }
    }
  }

  return false;
}

export function classifyUniversalCreatureRGBA(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  anatomy?: DrawingAnatomy
): {
  creatureClass: UniversalCreatureClass;
  confidence: number;
  isRigidMechanical: boolean;
  isRobedHumanoid: boolean;
} {
  if (srcW < 12 || srcH < 12 || rgba.length < srcW * srcH * 4) {
    return {
      creatureClass: 'humanoid',
      confidence: 0.5,
      isRigidMechanical: false,
      isRobedHumanoid: Boolean(anatomy?.isRobedHumanoid),
    };
  }

  const field = computeAlphaEdtAndSkeleton(rgba, srcW, srcH, 160);
  if (field.opaqueCount < 24) {
    return {
      creatureClass: 'amorphous_vehicle',
      confidence: 0.5,
      isRigidMechanical: false,
      isRobedHumanoid: false,
    };
  }

  const bw = Math.max(1, field.maxX - field.minX + 1);
  const bh = Math.max(1, field.maxY - field.minY + 1);
  const aspect = bw / bh;
  const upBand = measureFieldBandMetrics(field, 0.14, 0.34);
  const neckBand = measureFieldBandMetrics(field, 0.24, 0.42);
  const midBand = measureFieldBandMetrics(field, 0.42, 0.64);
  const hipBand = measureFieldBandMetrics(field, 0.48, 0.74);
  const botBand = measureFieldBandMetrics(field, 0.76, 0.94);

  const hasNeckPinch =
    neckBand.avgSpan < Math.max(upBand.avgSpan, hipBand.avgSpan) * 0.75;
  const isRobedByRatio =
    hasNeckPinch &&
    aspect < 1.05 &&
    hipBand.avgSpan / Math.max(0.05, neckBand.avgSpan) > 1.45 &&
    botBand.avgSpan > midBand.avgSpan * 1.25;
  const isRobedHumanoid = Boolean(anatomy?.isRobedHumanoid) || isRobedByRatio;

  const safeAnatomy = anatomy ?? defaultCreatureFallbackAnatomy();

  if (isRobedHumanoid) {
    return {
      creatureClass: 'humanoid',
      confidence: 0.86,
      isRigidMechanical: false,
      isRobedHumanoid: true,
    };
  }

  // Share the unified classifier kernel with autoRigSetupEngine.ts
  let base = classifyCreatureFromMedialField(field, anatomy);
  if (base.creatureClass === 'humanoid' && !anatomy?.bipedal && !isRobedHumanoid) {
    // Ensure consistent unified RGBA check when anatomy was omitted
    const unified = classifyUnifiedCreatureRGBA(rgba, srcW, srcH, anatomy);
    if (unified.creatureClass !== base.creatureClass) {
      base = unified;
    }
  }

  // Folded-wing avian_winged guard: anterior tapered / high-chroma beak + narrow ankle span even with tucked wings
  if (
    base.creatureClass !== 'avian_winged' &&
    botBand.avgSpan < 0.45 &&
    detectFoldedWingBeakRGBA(rgba, srcW, srcH, field)
  ) {
    base = { creatureClass: 'avian_winged', confidence: 0.88 };
  }

  const isRigidMechanical = detectCreatureRigidMechanicalRGBA(
    rgba,
    srcW,
    srcH,
    base.creatureClass,
    safeAnatomy,
    isRobedHumanoid
  );

  return {
    creatureClass: base.creatureClass,
    confidence: base.confidence,
    isRigidMechanical,
    isRobedHumanoid,
  };
}

// ============================================================================
// 2. BONE TEMPLATE GENERATORS FOR ALL 6 NON-HUMANOID CREATURE CLASSES
// ============================================================================

function makeBone(index: number, parent: number, sx: number, sy: number, ex: number, ey: number): RestBoneSpec {
  return {
    id: ('pelvis' as SkinBoneId),
    index,
    parent,
    start: { x: Math.max(0.02, Math.min(0.98, sx)), y: Math.max(0.02, Math.min(0.98, sy)) },
    end: { x: Math.max(0.02, Math.min(0.98, ex)), y: Math.max(0.02, Math.min(0.98, ey)) },
  };
}

interface CreatureBoundsNorm {
  minU: number;
  maxU: number;
  minV: number;
  maxV: number;
  cx: number;
  cy: number;
  headOnRight: boolean;
}

function measureCreatureNormBounds(op: Uint8Array, aw: number, ah: number): CreatureBoundsNorm {
  let minX = aw;
  let maxX = 0;
  let minY = ah;
  let maxY = 0;
  let leftUpperMass = 0;
  let rightUpperMass = 0;
  const midX = aw * 0.5;
  const midY = ah * 0.45;
  for (let y = 0; y < ah; y++) {
    const r = y * aw;
    for (let x = 0; x < aw; x++) {
      if (!op[r + x]) continue;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (y < midY) {
        if (x < midX) leftUpperMass++;
        else rightUpperMass++;
      }
    }
  }
  const minU = minX / Math.max(1, aw - 1);
  const maxU = maxX / Math.max(1, aw - 1);
  const minV = minY / Math.max(1, ah - 1);
  const maxV = maxY / Math.max(1, ah - 1);
  return {
    minU,
    maxU,
    minV,
    maxV,
    cx: (minU + maxU) * 0.5,
    cy: (minV + maxV) * 0.5,
    headOnRight: rightUpperMass >= leftUpperMass,
  };
}

function buildCreatureSkeletonBones(
  creatureClass: Exclude<UniversalCreatureClass, 'humanoid'>,
  b: CreatureBoundsNorm,
  overrides?: Partial<Record<string, Vec2>>,
  field?: AlphaMedialAxisField
): { bones: RestBoneSpec[]; headBoneIdx: number; tailBoneIndices: number[] } {
  const uSpan = Math.max(0.15, b.maxU - b.minU);
  const vSpan = Math.max(0.15, b.maxV - b.minV);
  const dir = b.headOnRight ? 1 : -1;
  const uAt = (t: number) => (dir > 0 ? b.minU + t * uSpan : b.maxU - t * uSpan);
  const vAt = (t: number) => b.minV + t * vSpan;
  const ov = normalizeCanonicalJointOverrides(overrides);
  const canSnapRidge = Boolean(
    field && field.opaqueCount >= 48 && b.maxU - b.minU >= 0.14 && b.maxV - b.minV >= 0.14
  );

  const snapRidge = (
    fx: number,
    fy: number,
    radNorm = 0.08,
    blend = 0.65,
    scanFullSliceAxis?: 'x' | 'y'
  ): Vec2 => {
    const cx = Math.max(0.02, Math.min(0.98, fx));
    const cy = Math.max(0.02, Math.min(0.98, fy));
    if (!canSnapRidge || !field) return { x: cx, y: cy };

    const { gw, gh, mask, dist, ridge, minX, maxX, minY, maxY } = field;
    const gx0 = Math.max(0, Math.min(gw - 1, Math.round(cx * (gw - 1))));
    const gy0 = Math.max(0, Math.min(gh - 1, Math.round(cy * (gh - 1))));
    const origD = mask[gy0 * gw + gx0] ? dist[gy0 * gw + gx0] : 0;

    if (scanFullSliceAxis === 'y') {
      let bestY = gy0;
      let bestScore = -Infinity;
      for (let y = minY; y <= maxY; y++) {
        const idx = y * gw + gx0;
        if (!mask[idx]) continue;
        const d = dist[idx];
        const sc = d * (ridge[idx] ? 1.3 : 1.0) - 0.12 * Math.abs(y - gy0);
        if (sc > bestScore) {
          bestScore = sc;
          bestY = y;
        }
      }
      if (bestScore > -Infinity && (origD < 1.0 || Math.abs(bestY - gy0) >= 3)) {
        const ry = bestY / Math.max(1, gh - 1);
        return { x: cx, y: Math.max(0.02, Math.min(0.98, cy * (1 - blend) + ry * blend)) };
      }
      return { x: cx, y: cy };
    } else if (scanFullSliceAxis === 'x') {
      let bestX = gx0;
      let bestScore = -Infinity;
      for (let x = minX; x <= maxX; x++) {
        const idx = gy0 * gw + x;
        if (!mask[idx]) continue;
        const d = dist[idx];
        const sc = d * (ridge[idx] ? 1.3 : 1.0) - 0.12 * Math.abs(x - gx0);
        if (sc > bestScore) {
          bestScore = sc;
          bestX = x;
        }
      }
      if (bestScore > -Infinity && (origD < 1.0 || Math.abs(bestX - gx0) >= 3)) {
        const rx = bestX / Math.max(1, gw - 1);
        return { x: Math.max(0.02, Math.min(0.98, cx * (1 - blend) + rx * blend)), y: cy };
      }
      return { x: cx, y: cy };
    }

    // If template point is already comfortably inside a solid region, only snap to an actual medial ridge
    // pixel of comparable width (never climb uphill toward the center of a solid uniform box!).
    const rad = Math.max(3, Math.round(radNorm * Math.max(gw, gh)));
    const xStart = Math.max(minX, gx0 - rad);
    const xEnd = Math.min(maxX, gx0 + rad);
    const yStart = Math.max(minY, gy0 - rad);
    const yEnd = Math.min(maxY, gy0 + rad);
    let bestX = gx0;
    let bestY = gy0;
    let bestD = origD;
    let bestIsRidge = false;
    let bestScore = -Infinity;

    for (let y = yStart; y <= yEnd; y++) {
      const row = y * gw;
      for (let x = xStart; x <= xEnd; x++) {
        const idx = row + x;
        if (!mask[idx]) continue;
        const d = dist[idx];
        if (d < 0.8) continue;
        const isR = ridge[idx] === 1;
        if (origD >= 1.5 && !isR) continue;
        const sc = d * (isR ? 1.35 : 1.0) - 0.55 * Math.hypot(x - gx0, y - gy0);
        if (sc > bestScore) {
          bestScore = sc;
          bestD = d;
          bestX = x;
          bestY = y;
          bestIsRidge = isR;
        }
      }
    }

    if (
      bestScore > -Infinity &&
      (origD < 0.85 || (bestIsRidge && bestD > origD * 1.12 && bestD <= origD * 1.85))
    ) {
      const rx = bestX / Math.max(1, gw - 1);
      const ry = bestY / Math.max(1, gh - 1);
      return {
        x: Math.max(0.02, Math.min(0.98, cx * (1 - blend) + rx * blend)),
        y: Math.max(0.02, Math.min(0.98, cy * (1 - blend) + ry * blend)),
      };
    }
    return { x: cx, y: cy };
  };

  const pt = (key: string, fx: number, fy: number, snapRad = 0.075, snapBlend = 0.6): Vec2 => {
    const p = ov[key];
    if (p) {
      return { x: Math.max(0.02, Math.min(0.98, p.x)), y: Math.max(0.02, Math.min(0.98, p.y)) };
    }
    return snapRidge(fx, fy, snapRad, snapBlend);
  };

  if (creatureClass === 'quadruped') {
    const pelvis = pt('pelvis', uAt(0.28), vAt(0.46), 0.08, 0.55);
    const spineMid = pt('spine', uAt(0.49), vAt(0.44), 0.08, 0.55);
    const chest = pt('chest', uAt(0.70), vAt(0.43), 0.08, 0.55);
    const neckEnd = pt('neck', uAt(0.81), vAt(0.30), 0.09, 0.55);
    const headEnd = pt('head', uAt(0.93), vAt(0.24), 0.09, 0.55);

    const flHip = pt('fl_hip', uAt(0.66), vAt(0.54), 0.06, 0.45);
    const flKnee = pt('fl_knee', uAt(0.67), vAt(0.75), 0.06, 0.45);
    const flAnkle = pt('fl_ankle', uAt(0.68), vAt(0.92), 0.06, 0.45);
    const flPaw = pt('fl_paw', uAt(0.73), vAt(0.96), 0.05, 0.35);

    const frHip = pt('fr_hip', uAt(0.76), vAt(0.54), 0.06, 0.45);
    const frKnee = pt('fr_knee', uAt(0.77), vAt(0.75), 0.06, 0.45);
    const frAnkle = pt('fr_ankle', uAt(0.78), vAt(0.92), 0.06, 0.45);
    const frPaw = pt('fr_paw', uAt(0.83), vAt(0.96), 0.05, 0.35);

    const blHip = pt('bl_hip', uAt(0.24), vAt(0.55), 0.06, 0.45);
    const blKnee = pt('bl_knee', uAt(0.22), vAt(0.75), 0.06, 0.45);
    const blAnkle = pt('bl_ankle', uAt(0.24), vAt(0.92), 0.06, 0.45);
    const blPaw = pt('bl_paw', uAt(0.29), vAt(0.96), 0.05, 0.35);

    const brHip = pt('br_hip', uAt(0.34), vAt(0.55), 0.06, 0.45);
    const brKnee = pt('br_knee', uAt(0.32), vAt(0.75), 0.06, 0.45);
    const brAnkle = pt('br_ankle', uAt(0.34), vAt(0.92), 0.06, 0.45);
    const brPaw = pt('br_paw', uAt(0.39), vAt(0.96), 0.05, 0.35);

    const tailMid = pt('tail_mid', uAt(0.14), vAt(0.38), 0.11, 0.65);
    const tailTip = pt('tail_tip', uAt(0.05), vAt(0.28), 0.12, 0.65);

    return {
      headBoneIdx: 4,
      tailBoneIndices: [17, 18],
      bones: [
        makeBone(0, -1, pelvis.x, pelvis.y, spineMid.x, spineMid.y),
        makeBone(1, 0, spineMid.x, spineMid.y, chest.x, chest.y),
        makeBone(2, 1, chest.x, chest.y, neckEnd.x, neckEnd.y),
        makeBone(3, 2, neckEnd.x, neckEnd.y, (neckEnd.x + headEnd.x) * 0.5, (neckEnd.y + headEnd.y) * 0.5),
        makeBone(4, 3, (neckEnd.x + headEnd.x) * 0.5, (neckEnd.y + headEnd.y) * 0.5, headEnd.x, headEnd.y),
        makeBone(5, 2, flHip.x, flHip.y, flKnee.x, flKnee.y),
        makeBone(6, 5, flKnee.x, flKnee.y, flAnkle.x, flAnkle.y),
        makeBone(7, 6, flAnkle.x, flAnkle.y, flPaw.x, flPaw.y),
        makeBone(8, 2, frHip.x, frHip.y, frKnee.x, frKnee.y),
        makeBone(9, 8, frKnee.x, frKnee.y, frAnkle.x, frAnkle.y),
        makeBone(10, 9, frAnkle.x, frAnkle.y, frPaw.x, frPaw.y),
        makeBone(11, 0, blHip.x, blHip.y, blKnee.x, blKnee.y),
        makeBone(12, 11, blKnee.x, blKnee.y, blAnkle.x, blAnkle.y),
        makeBone(13, 12, blAnkle.x, blAnkle.y, blPaw.x, blPaw.y),
        makeBone(14, 0, brHip.x, brHip.y, brKnee.x, brKnee.y),
        makeBone(15, 14, brKnee.x, brKnee.y, brAnkle.x, brAnkle.y),
        makeBone(16, 15, brAnkle.x, brAnkle.y, brPaw.x, brPaw.y),
        makeBone(17, 0, pelvis.x, pelvis.y, tailMid.x, tailMid.y),
        makeBone(18, 17, tailMid.x, tailMid.y, tailTip.x, tailTip.y),
      ],
    };
  }

function traceSerpentineGeodesicCenterline(
  field: AlphaMedialAxisField | undefined,
  b: CreatureBoundsNorm,
  segs: number
): Vec2[] | null {
  if (!field || field.opaqueCount < 24) return null;
  const { gw, gh, mask, dist, coreIdx } = field;
  const N = gw * gh;

  let seed = mask[coreIdx] ? coreIdx : -1;
  if (seed < 0) {
    for (let i = 0; i < N; i++) {
      if (mask[i]) {
        seed = i;
        break;
      }
    }
  }
  if (seed < 0) return null;

  const dijkstraMedial = (
    startIdx: number
  ): { gDist: Float32Array; parent: Int32Array; farthestIdx: number } => {
    const gDist = new Float32Array(N).fill(1e12);
    const parent = new Int32Array(N).fill(-1);
    const vis = new Uint8Array(N);
    const heapIdx: number[] = [];
    const heapVal: number[] = [];

    const push = (idx: number, cost: number) => {
      let i = heapIdx.length;
      heapIdx.push(idx);
      heapVal.push(cost);
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heapVal[p] <= cost) break;
        heapIdx[i] = heapIdx[p];
        heapVal[i] = heapVal[p];
        i = p;
      }
      heapIdx[i] = idx;
      heapVal[i] = cost;
    };

    const pop = (): number => {
      const top = heapIdx[0];
      const lastI = heapIdx.pop()!;
      const lastV = heapVal.pop()!;
      const len = heapIdx.length;
      if (len > 0) {
        let i = 0;
        const half = len >> 1;
        while (i < half) {
          const l = (i << 1) + 1;
          const r = l + 1;
          let sm = l;
          if (r < len && heapVal[r] < heapVal[l]) sm = r;
          if (lastV <= heapVal[sm]) break;
          heapIdx[i] = heapIdx[sm];
          heapVal[i] = heapVal[sm];
          i = sm;
        }
        heapIdx[i] = lastI;
        heapVal[i] = lastV;
      }
      return top;
    };

    gDist[startIdx] = 0;
    push(startIdx, 0);
    let farthestIdx = startIdx;
    let maxD = -1;

    while (heapIdx.length > 0) {
      const cur = pop();
      if (vis[cur]) continue;
      vis[cur] = 1;
      const d = gDist[cur];
      if (d > maxD) {
        maxD = d;
        farthestIdx = cur;
      }
      const cx = cur % gw;
      const cy = (cur - cx) / gw;

      const relax = (nx: number, ny: number, baseLen: number) => {
        if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) return;
        const ni = ny * gw + nx;
        if (!mask[ni] || vis[ni]) return;
        if (baseLen > 1.1) {
          const c1 = mask[cy * gw + nx];
          const c2 = mask[ny * gw + cx];
          if (!(c1 && c2) && !(dist[cur] < 1.2 && dist[ni] < 1.2 && (c1 || c2))) return;
        }
        const stepCost = baseLen * (1.0 + 4.5 / (dist[ni] + 0.35));
        const nd = d + stepCost;
        if (nd < gDist[ni]) {
          gDist[ni] = nd;
          parent[ni] = cur;
          push(ni, nd);
        }
      };

      relax(cx + 1, cy, 1.0);
      relax(cx - 1, cy, 1.0);
      relax(cx, cy + 1, 1.0);
      relax(cx, cy - 1, 1.0);
      relax(cx + 1, cy + 1, 1.414);
      relax(cx - 1, cy + 1, 1.414);
      relax(cx + 1, cy - 1, 1.414);
      relax(cx - 1, cy - 1, 1.414);
    }

    return { gDist, parent, farthestIdx };
  };

  const p1 = dijkstraMedial(seed);
  const endA = p1.farthestIdx;
  const p2 = dijkstraMedial(endA);
  const endB = p2.farthestIdx;

  const rawPath: number[] = [];
  let cur = endB;
  let guard = 0;
  while (cur >= 0 && guard++ < N) {
    rawPath.push(cur);
    if (cur === endA) break;
    cur = p2.parent[cur];
  }
  if (rawPath.length < 4) return null;

  // Measure local radius around both tips to identify thicker head end vs thinner tail tip
  const tipRad = Math.max(3, Math.round(Math.max(gw, gh) * 0.06));
  const localMaxThickness = (idx: number): number => {
    const px = idx % gw;
    const py = (idx - px) / gw;
    let mx = dist[idx];
    for (let dy = -tipRad; dy <= tipRad; dy++) {
      const yy = py + dy;
      if (yy < 0 || yy >= gh) continue;
      for (let dx = -tipRad; dx <= tipRad; dx++) {
        const xx = px + dx;
        if (xx < 0 || xx >= gw) continue;
        const val = dist[yy * gw + xx];
        if (val > mx) mx = val;
      }
    }
    return mx;
  };

  const thickA = localMaxThickness(endA);
  const thickB = localMaxThickness(endB);
  const ax = endA % gw;
  const ay = (endA - ax) / gw;
  const bx = endB % gw;
  const by = (endB - bx) / gw;

  let headIsA: boolean;
  if (Math.abs(thickA - thickB) > 0.45) {
    headIsA = thickA >= thickB;
  } else if (Math.abs(ax - bx) >= Math.abs(ay - by)) {
    headIsA = b.headOnRight ? ax >= bx : ax <= bx;
  } else {
    headIsA = ay <= by;
  }

  // rawPath currently runs endB -> endA; reverse if head is endA so path runs head -> tail
  const ordered = headIsA ? rawPath.reverse() : rawPath;
  const invW = 1 / Math.max(1, gw - 1);
  const invH = 1 / Math.max(1, gh - 1);
  let pts: Vec2[] = ordered.map((idx) => {
    const px = idx % gw;
    const py = (idx - px) / gw;
    return {
      x: Math.max(0.02, Math.min(0.98, px * invW)),
      y: Math.max(0.02, Math.min(0.98, py * invH)),
    };
  });

  // 2 passes of interior Laplacian smoothing to remove grid discretization staircase
  for (let pass = 0; pass < 2; pass++) {
    const nextPts: Vec2[] = [pts[0]];
    for (let i = 1; i < pts.length - 1; i++) {
      nextPts.push({
        x: 0.25 * pts[i - 1].x + 0.5 * pts[i].x + 0.25 * pts[i + 1].x,
        y: 0.25 * pts[i - 1].y + 0.5 * pts[i].y + 0.25 * pts[i + 1].y,
      });
    }
    nextPts.push(pts[pts.length - 1]);
    pts = nextPts;
  }

  // Resample into `segs` uniform arc-length intervals (`segs + 1` nodes)
  const cumLen = new Float64Array(pts.length);
  for (let i = 1; i < pts.length; i++) {
    cumLen[i] = cumLen[i - 1] + Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  }
  const totalLen = cumLen[pts.length - 1];
  if (totalLen < 1e-4) return null;

  const nodes: Vec2[] = [];
  let cursor = 0;
  for (let k = 0; k <= segs; k++) {
    const targetS = (k / segs) * totalLen;
    while (cursor < pts.length - 2 && cumLen[cursor + 1] < targetS) {
      cursor++;
    }
    const segLen = Math.max(1e-8, cumLen[cursor + 1] - cumLen[cursor]);
    const frac = Math.max(0, Math.min(1, (targetS - cumLen[cursor]) / segLen));
    nodes.push({
      x: Math.max(0.02, Math.min(0.98, pts[cursor].x + (pts[cursor + 1].x - pts[cursor].x) * frac)),
      y: Math.max(0.02, Math.min(0.98, pts[cursor].y + (pts[cursor + 1].y - pts[cursor].y) * frac)),
    });
  }
  return nodes;
}

  if (creatureClass === 'avian_winged') {
    const body = pt('pelvis', b.cx, vAt(0.56), 0.08, 0.5);
    const chest = pt('chest', b.cx, vAt(0.40), 0.08, 0.5);
    const neck = pt('neck', b.cx, vAt(0.28), 0.08, 0.5);
    const head = pt('head', b.cx, vAt(0.14), 0.08, 0.5);

    const wlRoot = pt('wing_l_root', b.cx - uSpan * 0.12, vAt(0.40), 0.08, 0.55);
    const wlMid = pt('wing_l_mid', b.cx - uSpan * 0.30, vAt(0.32), 0.12, 0.65);
    const wlTip = pt('wing_l_tip', b.cx - uSpan * 0.47, vAt(0.26), 0.14, 0.65);

    const wrRoot = pt('wing_r_root', b.cx + uSpan * 0.12, vAt(0.40), 0.08, 0.55);
    const wrMid = pt('wing_r_mid', b.cx + uSpan * 0.30, vAt(0.32), 0.12, 0.65);
    const wrTip = pt('wing_r_tip', b.cx + uSpan * 0.47, vAt(0.26), 0.14, 0.65);

    const legLTop = pt('leg_l_top', b.cx - uSpan * 0.10, vAt(0.66), 0.08, 0.55);
    const legLMid = pt('leg_l_mid', b.cx - uSpan * 0.11, vAt(0.80), 0.08, 0.55);
    const legLBot = pt('leg_l_bot', b.cx - uSpan * 0.12, vAt(0.94), 0.08, 0.55);

    const legRTop = pt('leg_r_top', b.cx + uSpan * 0.10, vAt(0.66), 0.08, 0.55);
    const legRMid = pt('leg_r_mid', b.cx + uSpan * 0.11, vAt(0.80), 0.08, 0.55);
    const legRBot = pt('leg_r_bot', b.cx + uSpan * 0.12, vAt(0.94), 0.08, 0.55);

    const tailRoot = pt('tail_root', b.cx, vAt(0.64), 0.08, 0.55);
    const tailMid = pt('tail_mid', b.cx, vAt(0.78), 0.08, 0.55);
    const tailTip = pt('tail_tip', b.cx, vAt(0.92), 0.08, 0.55);

    return {
      headBoneIdx: getCreatureHeadBoneIdx('avian_winged'),
      tailBoneIndices: [14, 15],
      bones: [
        makeBone(0, -1, body.x, body.y, chest.x, chest.y),
        makeBone(1, 0, chest.x, chest.y, neck.x, neck.y),
        makeBone(2, 1, neck.x, neck.y, (neck.x + head.x) * 0.5, (neck.y + head.y) * 0.5),
        makeBone(3, 2, (neck.x + head.x) * 0.5, (neck.y + head.y) * 0.5, head.x, head.y),
        makeBone(4, 1, wlRoot.x, wlRoot.y, wlMid.x, wlMid.y),
        makeBone(5, 4, wlMid.x, wlMid.y, (wlMid.x + wlTip.x) * 0.5, (wlMid.y + wlTip.y) * 0.5),
        makeBone(6, 5, (wlMid.x + wlTip.x) * 0.5, (wlMid.y + wlTip.y) * 0.5, wlTip.x, wlTip.y),
        makeBone(7, 1, wrRoot.x, wrRoot.y, wrMid.x, wrMid.y),
        makeBone(8, 7, wrMid.x, wrMid.y, (wrMid.x + wrTip.x) * 0.5, (wrMid.y + wrTip.y) * 0.5),
        makeBone(9, 8, (wrMid.x + wrTip.x) * 0.5, (wrMid.y + wrTip.y) * 0.5, wrTip.x, wrTip.y),
        makeBone(10, 0, legLTop.x, legLTop.y, legLMid.x, legLMid.y),
        makeBone(11, 10, legLMid.x, legLMid.y, legLBot.x, legLBot.y),
        makeBone(12, 0, legRTop.x, legRTop.y, legRMid.x, legRMid.y),
        makeBone(13, 12, legRMid.x, legRMid.y, legRBot.x, legRBot.y),
        makeBone(14, 0, tailRoot.x, tailRoot.y, tailMid.x, tailMid.y),
        makeBone(15, 14, tailMid.x, tailMid.y, tailTip.x, tailTip.y),
      ],
    };
  }

  if (creatureClass === 'aquatic_fish') {
    const cy = b.cy;
    const pHead = snapRidge(uAt(0.92), cy, 0.08, 0.55);
    const pNeck = snapRidge(uAt(0.74), cy, 0.08, 0.55);
    const pMid1 = snapRidge(uAt(0.58), cy, 0.08, 0.55);
    const pMid2 = snapRidge(uAt(0.42), cy, 0.08, 0.55);
    const pTail1 = snapRidge(uAt(0.26), cy, 0.08, 0.55);
    const pTail2 = snapRidge(uAt(0.14), cy, 0.08, 0.55);
    const pTailTip = snapRidge(uAt(0.04), cy, 0.08, 0.55);
    const fin6Root = snapRidge(uAt(0.64), vAt(0.60), 0.08, 0.55);
    const fin6Tip = snapRidge(uAt(0.56), vAt(0.80), 0.09, 0.55);
    const fin7Root = snapRidge(uAt(0.64), vAt(0.42), 0.08, 0.55);
    const fin7Tip = snapRidge(uAt(0.56), vAt(0.24), 0.09, 0.55);
    const fin8Root = snapRidge(uAt(0.50), vAt(0.32), 0.08, 0.55);
    const fin8Tip = snapRidge(uAt(0.40), vAt(0.14), 0.09, 0.55);
    const fin9Root = snapRidge(uAt(0.36), vAt(0.68), 0.08, 0.55);
    const fin9Tip = snapRidge(uAt(0.28), vAt(0.86), 0.09, 0.55);
    const jawRoot = snapRidge(uAt(0.82), vAt(0.56), 0.08, 0.55);
    const jawTip = snapRidge(uAt(0.92), vAt(0.64), 0.08, 0.55);
    return {
      headBoneIdx: getCreatureHeadBoneIdx('aquatic_fish'),
      tailBoneIndices: [3, 4, 5],
      bones: [
        makeBone(0, -1, pNeck.x, pNeck.y, pHead.x, pHead.y),
        makeBone(1, 0, pNeck.x, pNeck.y, pMid1.x, pMid1.y),
        makeBone(2, 1, pMid1.x, pMid1.y, pMid2.x, pMid2.y),
        makeBone(3, 2, pMid2.x, pMid2.y, pTail1.x, pTail1.y),
        makeBone(4, 3, pTail1.x, pTail1.y, pTail2.x, pTail2.y),
        makeBone(5, 4, pTail2.x, pTail2.y, pTailTip.x, pTailTip.y),
        makeBone(6, 1, fin6Root.x, fin6Root.y, fin6Tip.x, fin6Tip.y),
        makeBone(7, 1, fin7Root.x, fin7Root.y, fin7Tip.x, fin7Tip.y),
        makeBone(8, 2, fin8Root.x, fin8Root.y, fin8Tip.x, fin8Tip.y),
        makeBone(9, 3, fin9Root.x, fin9Root.y, fin9Tip.x, fin9Tip.y),
        makeBone(10, 0, jawRoot.x, jawRoot.y, jawTip.x, jawTip.y),
      ],
    };
  }

  if (creatureClass === 'serpentine_tentacle') {
    const bones: RestBoneSpec[] = [];
    const segs = 16;
    const tracedNodes = traceSerpentineGeodesicCenterline(field, b, segs);
    let nodes: Vec2[];
    if (tracedNodes && tracedNodes.length === segs + 1) {
      nodes = tracedNodes;
    } else {
      nodes = [];
      const isHorizontal = uSpan >= vSpan;
      for (let i = 0; i <= segs; i++) {
        const t = i / segs;
        if (isHorizontal) {
          nodes.push(snapRidge(uAt(1 - t), b.cy, 0.14, 0.78));
        } else {
          nodes.push(snapRidge(b.cx, vAt(t), 0.14, 0.78));
        }
      }
    }
    for (let i = 0; i < segs; i++) {
      bones.push(makeBone(i, i === 0 ? -1 : i - 1, nodes[i].x, nodes[i].y, nodes[i + 1].x, nodes[i + 1].y));
    }
    return {
      headBoneIdx: getCreatureHeadBoneIdx('serpentine_tentacle'),
      tailBoneIndices: [10, 11, 12, 13, 14, 15],
      bones,
    };
  }

  if (creatureClass === 'biped_tailed') {
    const hipY = vAt(0.58);
    const chestY = vAt(0.34);
    const neckY = vAt(0.22);
    const headEnd = pt('head', uAt(0.70), vAt(0.10), 0.09, 0.6);

    // Locate true left/right legs in lower silhouette so long tails never pull legs onto one side
    let detectedLegLX = uAt(0.52) - uSpan * 0.08;
    let detectedLegRX = uAt(0.52) + uSpan * 0.08;
    let detectedHipX = uAt(0.52);
    if (field && field.opaqueCount >= 32) {
      const fbw = Math.max(1, field.maxX - field.minX + 1);
      const fbh = Math.max(1, field.maxY - field.minY + 1);
      const y0 = Math.max(field.minY, field.minY + Math.floor(0.68 * fbh));
      const y1 = Math.min(field.maxY, field.minY + Math.ceil(0.92 * fbh));
      const leftMids: number[] = [];
      const rightMids: number[] = [];
      let botMinX = field.maxX;
      let botMaxX = field.minX;
      for (let y = y0; y <= y1; y++) {
        const row = y * field.gw;
        const runs: Array<{ s: number; e: number }> = [];
        let inR = false;
        let rs = 0;
        for (let x = field.minX; x <= field.maxX; x++) {
          if (field.mask[row + x]) {
            if (!inR) {
              inR = true;
              rs = x;
            }
            if (x < botMinX) botMinX = x;
            if (x > botMaxX) botMaxX = x;
          } else if (inR) {
            inR = false;
            runs.push({ s: rs, e: x - 1 });
          }
        }
        if (inR) runs.push({ s: rs, e: field.maxX });
        if (runs.length >= 2) {
          leftMids.push((runs[0].s + runs[0].e) * 0.5);
          const last = runs[runs.length - 1];
          rightMids.push((last.s + last.e) * 0.5);
        }
      }
      const invGw = 1 / Math.max(1, field.gw - 1);
      if (leftMids.length >= 2 && rightMids.length >= 2) {
        leftMids.sort((a, b) => a - b);
        rightMids.sort((a, b) => a - b);
        detectedLegLX = leftMids[leftMids.length >> 1] * invGw;
        detectedLegRX = rightMids[rightMids.length >> 1] * invGw;
        detectedHipX = (detectedLegLX + detectedLegRX) * 0.5;
      } else if (botMaxX > botMinX + 4) {
        const bSpan = (botMaxX - botMinX + 1) * invGw;
        const bMinU = botMinX * invGw;
        detectedLegLX = bMinU + bSpan * 0.28;
        detectedLegRX = bMinU + bSpan * 0.72;
        detectedHipX = bMinU + bSpan * 0.5;
      } else {
        void fbw;
      }
    }

    const cxPt = snapRidge(detectedHipX, hipY, 0.06, 0.4);
    const cx = detectedHipX;
    const lumbarPt = snapRidge(cx, vAt(0.49), 0.07, 0.45);
    const spinePt = snapRidge(cx, vAt(0.42), 0.07, 0.45);
    const chestPt = snapRidge(uAt(0.56), chestY, 0.07, 0.45);
    const neckPt = snapRidge(uAt(0.60), neckY, 0.08, 0.5);

    const armLSh = pt('shoulder_l', uAt(0.60), vAt(0.38), 0.07, 0.5);
    const armLElb = pt('elbow_l', uAt(0.70), vAt(0.44), 0.08, 0.55);
    const armLWri = pt('wrist_l', uAt(0.76), vAt(0.48), 0.08, 0.55);
    const armLHnd = snapRidge(uAt(0.80), vAt(0.50), 0.08, 0.55);

    const armRSh = pt('shoulder_r', uAt(0.54), vAt(0.38), 0.07, 0.5);
    const armRElb = pt('elbow_r', uAt(0.64), vAt(0.46), 0.08, 0.55);
    const armRWri = pt('wrist_r', uAt(0.70), vAt(0.50), 0.08, 0.55);
    const armRHnd = snapRidge(uAt(0.74), vAt(0.52), 0.08, 0.55);

    const legLHip = pt('hip_l', detectedLegLX, hipY, 0.04, 0.45);
    const legLKnee = pt('knee_l', detectedLegLX, vAt(0.76), 0.04, 0.45);
    const legLAnk = pt('ankle_l', detectedLegLX, vAt(0.92), 0.04, 0.45);
    const legLBall = snapRidge(legLAnk.x + dir * uSpan * 0.025, vAt(0.96), 0.025, 0.35);
    const legLToe = snapRidge(legLAnk.x + dir * uSpan * 0.05, vAt(0.96), 0.025, 0.35);

    const legRHip = pt('hip_r', detectedLegRX, hipY, 0.04, 0.45);
    const legRKnee = pt('knee_r', detectedLegRX, vAt(0.76), 0.04, 0.45);
    const legRAnk = pt('ankle_r', detectedLegRX, vAt(0.92), 0.04, 0.45);
    const legRBall = snapRidge(legRAnk.x + dir * uSpan * 0.025, vAt(0.96), 0.025, 0.35);
    const legRToe = snapRidge(legRAnk.x + dir * uSpan * 0.05, vAt(0.96), 0.025, 0.35);

    const tail1 = pt('tail_1', uAt(0.34), vAt(0.62), 0.10, 0.65);
    const tail2 = pt('tail_2', uAt(0.18), vAt(0.60), 0.12, 0.65);
    const tail3 = pt('tail_3', uAt(0.05), vAt(0.56), 0.12, 0.65);
    return {
      headBoneIdx: getCreatureHeadBoneIdx('biped_tailed'),
      tailBoneIndices: [21, 22, 23],
      bones: [
        makeBone(0, -1, cx, cxPt.y, lumbarPt.x, lumbarPt.y),
        makeBone(1, 11, spinePt.x, spinePt.y, chestPt.x, chestPt.y),
        makeBone(2, 12, neckPt.x, neckPt.y, headEnd.x, headEnd.y),
        makeBone(3, 13, armLSh.x, armLSh.y, armLElb.x, armLElb.y),
        makeBone(4, 3, armLElb.x, armLElb.y, armLWri.x, armLWri.y),
        makeBone(5, 15, armRSh.x, armRSh.y, armRElb.x, armRElb.y),
        makeBone(6, 5, armRElb.x, armRElb.y, armRWri.x, armRWri.y),
        makeBone(7, 0, legLHip.x, legLHip.y, legLKnee.x, legLKnee.y),
        makeBone(8, 7, legLKnee.x, legLKnee.y, legLAnk.x, legLAnk.y),
        makeBone(9, 0, legRHip.x, legRHip.y, legRKnee.x, legRKnee.y),
        makeBone(10, 9, legRKnee.x, legRKnee.y, legRAnk.x, legRAnk.y),
        makeBone(11, 0, lumbarPt.x, lumbarPt.y, spinePt.x, spinePt.y),
        makeBone(12, 1, chestPt.x, chestPt.y, neckPt.x, neckPt.y),
        makeBone(13, 1, chestPt.x, chestPt.y, armLSh.x, armLSh.y),
        makeBone(14, 4, armLWri.x, armLWri.y, armLHnd.x, armLHnd.y),
        makeBone(15, 1, chestPt.x, chestPt.y, armRSh.x, armRSh.y),
        makeBone(16, 6, armRWri.x, armRWri.y, armRHnd.x, armRHnd.y),
        makeBone(17, 8, legLAnk.x, legLAnk.y, legLBall.x, legLBall.y),
        makeBone(18, 17, legLBall.x, legLBall.y, legLToe.x, legLToe.y),
        makeBone(19, 10, legRAnk.x, legRAnk.y, legRBall.x, legRBall.y),
        makeBone(20, 19, legRBall.x, legRBall.y, legRToe.x, legRToe.y),
        makeBone(21, 0, cx, cxPt.y, tail1.x, tail1.y),
        makeBone(22, 21, tail1.x, tail1.y, tail2.x, tail2.y),
        makeBone(23, 22, tail2.x, tail2.y, tail3.x, tail3.y),
      ],
    };
  }

  const coreBot = pt('pelvis', b.cx, vAt(0.58), 0.07, 0.45);
  const coreMid = pt('chest', b.cx, vAt(0.40), 0.07, 0.45);
  const crown = pt('head', b.cx, vAt(0.14), 0.07, 0.45);
  return {
    headBoneIdx: getCreatureHeadBoneIdx('amorphous_vehicle'),
    tailBoneIndices: [2, 3, 4],
    bones: [
      makeBone(0, -1, coreBot.x, coreBot.y, coreMid.x, coreMid.y),
      makeBone(1, 0, coreMid.x, coreMid.y, crown.x, crown.y),
      makeBone(2, 0, b.cx - uSpan * 0.28, vAt(0.66), b.cx - uSpan * 0.34, vAt(0.90)),
      makeBone(3, 0, b.cx, vAt(0.68), b.cx, vAt(0.92)),
      makeBone(4, 0, b.cx + uSpan * 0.28, vAt(0.66), b.cx + uSpan * 0.34, vAt(0.90)),
      makeBone(5, 0, b.cx - uSpan * 0.16, vAt(0.48), b.cx - uSpan * 0.42, vAt(0.52)),
      makeBone(6, 0, b.cx + uSpan * 0.16, vAt(0.48), b.cx + uSpan * 0.42, vAt(0.52)),
      makeBone(7, 0, b.cx - uSpan * 0.28, vAt(0.84), b.cx - uSpan * 0.28, vAt(0.95)),
      makeBone(8, 0, b.cx + uSpan * 0.28, vAt(0.84), b.cx + uSpan * 0.28, vAt(0.95)),
    ],
  };
}

// ============================================================================
// 3. ZERO-TEAR, ZERO-AIR-WEBBING UNIVERSAL CREATURE MESH BUILDER
// ============================================================================

function pointToSegDistSq(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const vx = bx - ax;
  const vy = by - ay;
  const l2 = vx * vx + vy * vy;
  if (l2 < 1e-8) return (px - ax) * (px - ax) + (py - ay) * (py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / l2));
  const dx = px - (ax + t * vx);
  const dy = py - (ay + t * vy);
  return dx * dx + dy * dy;
}

function resolveSharedCreatureJointPivot(bones: RestBoneSpec[], ba: number, bb: number): Vec2 {
  const boneA = bones[ba];
  const boneB = bones[bb];
  if (!boneA || !boneB) return { x: 0.5, y: 0.5 };
  if (boneA.parent === bb) return boneA.start;
  if (boneB.parent === ba) return boneB.start;
  const pA = boneA.parent;
  const pB = boneB.parent;
  if (pA >= 0 && pA === pB) {
    return {
      x: (boneA.start.x + boneB.start.x) * 0.5,
      y: (boneA.start.y + boneB.start.y) * 0.5,
    };
  }
  if (pA >= 0 && bones[pA]?.parent === bb) return boneA.start;
  if (pB >= 0 && bones[pB]?.parent === ba) return boneB.start;
  return {
    x: (boneA.start.x + boneB.start.x) * 0.5,
    y: (boneA.start.y + boneB.start.y) * 0.5,
  };
}

function projectSimplexDuchiLocal(
  vec: Float32Array | Float64Array,
  offset: number,
  len: number
): void {
  if (len <= 0) return;
  if (len === 1) {
    vec[offset] = 1;
    return;
  }
  const vals = new Float64Array(len);
  for (let i = 0; i < len; i++) {
    const v = vec[offset + i];
    vals[i] = Number.isFinite(v) ? v : 0;
  }
  const sorted = Float64Array.from(vals).sort((a, b) => b - a);
  let cssv = 0;
  let theta = 0;
  let found = false;
  for (let j = 0; j < len; j++) {
    cssv += sorted[j];
    const t = (cssv - 1.0) / (j + 1);
    if (sorted[j] - t > 0) {
      theta = t;
      found = true;
    }
  }
  if (!found) theta = (cssv - 1.0) / len;

  let sum = 0;
  let maxIdx = 0;
  let maxVal = -1;
  for (let i = 0; i < len; i++) {
    const w = vals[i] > theta ? vals[i] - theta : 0;
    vec[offset + i] = w;
    const stored = vec[offset + i];
    sum += stored;
    if (stored > maxVal) {
      maxVal = stored;
      maxIdx = i;
    }
  }
  if (!(sum > 0) || !Number.isFinite(sum)) {
    for (let i = 0; i < len; i++) vec[offset + i] = 0;
    vec[offset] = 1;
    return;
  }
  if (Math.abs(sum - 1.0) > 1e-7) {
    const inv = 1.0 / sum;
    let newSum = 0;
    for (let i = 0; i < len; i++) {
      vec[offset + i] = vec[offset + i] * inv;
      newSum += vec[offset + i];
    }
    const residual = 1.0 - newSum;
    if (Math.abs(residual) > 1e-7 && vec[offset + maxIdx] + residual >= 0) {
      vec[offset + maxIdx] += residual;
    }
  }
}

export function buildUniversalCreatureMeshRGBA(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  anatomy: DrawingAnatomy,
  creatureClass: UniversalCreatureClass,
  options?: ConformingMeshBuildOptions
): ConformingSkinnedMesh | null {
  if (creatureClass === 'humanoid') {
    return buildConformingSkinnedMeshRGBA(rgba, srcW, srcH, anatomy, options);
  }
  if (srcW < 16 || srcH < 16 || rgba.length < srcW * srcH * 4) return null;

  const topoScale = Math.min(1, 160 / Math.max(srcW, srcH));
  const aw = Math.max(24, Math.round(srcW * topoScale));
  const ah = Math.max(24, Math.round(srcH * topoScale));
  const N = aw * ah;
  const op = new Uint8Array(N);
  let totalOpaque = 0;

  for (let gy = 0; gy < ah; gy++) {
    const y0 = Math.floor((gy * srcH) / ah);
    const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * srcH) / ah));
    for (let gx = 0; gx < aw; gx++) {
      const x0 = Math.floor((gx * srcW) / aw);
      const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * srcW) / aw));
      let cnt = 0;
      const total = (x1 - x0) * (y1 - y0);
      for (let y = y0; y < y1; y++) {
        const row = y * srcW;
        for (let x = x0; x < x1; x++) {
          if (rgba[(row + x) * 4 + 3] > 32) cnt++;
        }
      }
      if (cnt > 0 && (cnt / total >= 0.25 || rgba[(((y0 + y1) >> 1) * srcW + ((x0 + x1) >> 1)) * 4 + 3] > 40)) {
        op[gy * aw + gx] = 1;
        totalOpaque++;
      }
    }
  }
  if (totalOpaque < 24) return null;

  const slitRight = new Uint8Array(N);
  const slitDown = new Uint8Array(N);
  const slitTouch = new Uint8Array(N);
  const boundsNorm = measureCreatureNormBounds(op, aw, ah);
  let seedIdx = -1;
  const scx = Math.round(boundsNorm.cx * (aw - 1));
  const scy = Math.round(boundsNorm.cy * (ah - 1));
  for (let r = 0; r < Math.max(aw, ah) && seedIdx < 0; r++) {
    for (let dy = -r; dy <= r && seedIdx < 0; dy++) {
      const y = scy + dy;
      if (y < 0 || y >= ah) continue;
      for (let dx = -r; dx <= r; dx++) {
        const x = scx + dx;
        if (x >= 0 && x < aw && op[y * aw + x]) {
          seedIdx = y * aw + x;
          break;
        }
      }
    }
  }

  const canStep = (x0: number, y0: number, x1: number, y1: number) => {
    if (x1 < 0 || x1 >= aw || y1 < 0 || y1 >= ah) return false;
    const i0 = y0 * aw + x0;
    const i1 = y1 * aw + x1;
    if (!op[i0] || !op[i1]) return false;
    if (x1 === x0 + 1 && slitRight[i0]) return false;
    if (x1 === x0 - 1 && slitRight[i1]) return false;
    if (y1 === y0 + 1 && slitDown[i0]) return false;
    if (y1 === y0 - 1 && slitDown[i1]) return false;
    return true;
  };
  const vis = new Uint8Array(N);
  const bfsQ = new Int32Array(N);
  const countReachable = () => {
    if (seedIdx < 0) return totalOpaque;
    vis.fill(0);
    let h = 0;
    let t = 0;
    vis[seedIdx] = 1;
    bfsQ[t++] = seedIdx;
    while (h < t) {
      const c = bfsQ[h++];
      const cx = c % aw;
      const cy = (c - cx) / aw;
      if (cx + 1 < aw && !vis[c + 1] && canStep(cx, cy, cx + 1, cy)) { vis[c + 1] = 1; bfsQ[t++] = c + 1; }
      if (cx > 0 && !vis[c - 1] && canStep(cx, cy, cx - 1, cy)) { vis[c - 1] = 1; bfsQ[t++] = c - 1; }
      if (cy + 1 < ah && !vis[c + aw] && canStep(cx, cy, cx, cy + 1)) { vis[c + aw] = 1; bfsQ[t++] = c + aw; }
      if (cy > 0 && !vis[c - aw] && canStep(cx, cy, cx, cy - 1)) { vis[c - aw] = 1; bfsQ[t++] = c - aw; }
    }
    return t;
  };
  const baseReach = countReachable();
  let inkWatershedCuts = 0;

  if (options?.customSlitLines && options.customSlitLines.length > 0) {
    for (const line of options.customSlitLines) {
      const gx0 = Math.max(1, Math.min(aw - 2, Math.round(line.x0 * (aw - 1))));
      const gy0 = Math.max(1, Math.min(ah - 2, Math.round(line.y0 * (ah - 1))));
      const gx1 = Math.max(1, Math.min(aw - 2, Math.round(line.x1 * (aw - 1))));
      const gy1 = Math.max(1, Math.min(ah - 2, Math.round(line.y1 * (ah - 1))));
      const steps = Math.max(1, Math.ceil(Math.hypot(gx1 - gx0, gy1 - gy0) * 2));
      const addedR: number[] = [];
      const addedD: number[] = [];
      const addedT: number[] = [];
      const vert = Math.abs(gy1 - gy0) >= Math.abs(gx1 - gx0);
      for (let s = 0; s <= steps; s++) {
        const f = s / steps;
        const cx = Math.max(1, Math.min(aw - 2, Math.round(gx0 + (gx1 - gx0) * f)));
        const cy = Math.max(1, Math.min(ah - 2, Math.round(gy0 + (gy1 - gy0) * f)));
        const idx = cy * aw + cx;
        if (!op[idx]) continue;
        if (vert) { if (!slitRight[idx]) { slitRight[idx] = 1; addedR.push(idx); } }
        else { if (!slitDown[idx]) { slitDown[idx] = 1; addedD.push(idx); } }
        if (!slitTouch[idx]) { slitTouch[idx] = 1; addedT.push(idx); }
      }
      if (addedR.length + addedD.length > 0) {
        if (baseReach - countReachable() > Math.max(4, Math.floor(baseReach * 0.03))) {
          for (const i of addedR) slitRight[i] = 0;
          for (const i of addedD) slitDown[i] = 0;
          for (const i of addedT) slitTouch[i] = 0;
        } else {
          inkWatershedCuts += addedR.length + addedD.length;
        }
      }
    }
  }

  const field = computeAlphaEdtAndSkeleton(rgba, srcW, srcH, 160);
  const { bones, headBoneIdx } = buildCreatureSkeletonBones(
    creatureClass,
    boundsNorm,
    options?.jointOverrides,
    field
  );
  const boneCount = bones.length;
  const aspect = srcW / Math.max(1, srcH);
  const meshCols = Math.max(18, Math.min(30, Math.round(24 * Math.sqrt(Math.max(0.5, Math.min(2.2, aspect))))));
  const meshRows = Math.max(18, Math.min(30, Math.round(24 / Math.sqrt(Math.max(0.5, Math.min(2.2, aspect))))));

  // Stage 1 Face Decomposition, Eye/Mouth Aux Atlas, & Conforming CDT
  const facialProfile = buildFacialArchetypeProfileRGBA(
    rgba,
    rgba,
    srcW,
    srcH,
    anatomy,
    creatureClass,
    {
      isRobedHumanoid: false,
      headBoneIdx,
    }
  );
  const facePlan = planFaceTopologyForStage1(rgba, srcW, srcH, facialProfile, anatomy);
  const eyeInpaintRes = buildEyeInpaintAndFaceAuxAtlas(rgba, rgba, srcW, srcH, facialProfile);
  const isRigidMechanical = detectCreatureRigidMechanicalRGBA(
    rgba,
    srcW,
    srcH,
    creatureClass,
    anatomy,
    false,
    facialProfile
  );
  const creatureCreaseJointPairs = bones
    .map((bn, idx) => [bn.parent, idx] as readonly [number, number])
    .filter(([p]) => p >= 0);
  const cdt: Stage1CdtMeshOutput = buildStage1ConformingCdt({
    rgba,
    width: srcW,
    height: srcH,
    facePlan,
    facialProfile,
    creaseJointPairs: creatureCreaseJointPairs,
  });

  // Geodesic-aware barrier diffusion across opaque pixels (never jumps air gaps or slits!)
  const MAX_GEO_COST = 900;
  const GEO_INF = 65535;
  const geoDist = new Uint16Array(boneCount * N).fill(GEO_INF);
  const bucketHead = new Int32Array(MAX_GEO_COST);
  const nodeNext = new Int32Array(N);
  const nodePrev = new Int32Array(N);
  const nodeBucket = new Int32Array(N);

  const insertDial = (idx: number, cost: number) => {
    const oldB = nodeBucket[idx];
    if (oldB >= 0) {
      const p = nodePrev[idx];
      const n = nodeNext[idx];
      if (p >= 0) nodeNext[p] = n;
      else bucketHead[oldB] = n;
      if (n >= 0) nodePrev[n] = p;
    }
    const oldHead = bucketHead[cost];
    nodePrev[idx] = -1;
    nodeNext[idx] = oldHead;
    if (oldHead >= 0) nodePrev[oldHead] = idx;
    bucketHead[cost] = idx;
    nodeBucket[idx] = cost;
  };

  for (let bi = 0; bi < boneCount; bi++) {
    const bn = bones[bi];
    const gBase = bi * N;
    bucketHead.fill(-1);
    nodeNext.fill(-1);
    nodePrev.fill(-1);
    nodeBucket.fill(-1);

    const sx = bn.start.x * (aw - 1);
    const sy = bn.start.y * (ah - 1);
    const ex = bn.end.x * (aw - 1);
    const ey = bn.end.y * (ah - 1);
    const segSteps = Math.max(4, Math.ceil(Math.hypot(ex - sx, ey - sy) * 1.5));
    let seeded = 0;

    for (let s = 0; s <= segSteps; s++) {
      const f = s / segSteps;
      const gx = Math.max(0, Math.min(aw - 1, Math.round(sx + (ex - sx) * f)));
      const gy = Math.max(0, Math.min(ah - 1, Math.round(sy + (ey - sy) * f)));
      let seedPt = -1;
      const direct = gy * aw + gx;
      if (op[direct]) {
        seedPt = direct;
      } else {
        let bestD2 = Infinity;
        for (let dy = -3; dy <= 3; dy++) {
          const yy = gy + dy;
          if (yy < 0 || yy >= ah) continue;
          for (let dx = -3; dx <= 3; dx++) {
            const xx = gx + dx;
            if (xx < 0 || xx >= aw) continue;
            const p = yy * aw + xx;
            if (!op[p]) continue;
            const d2 = dx * dx + dy * dy;
            if (d2 < bestD2) {
              bestD2 = d2;
              seedPt = p;
            }
          }
        }
      }
      if (seedPt >= 0 && geoDist[gBase + seedPt] > 0) {
        geoDist[gBase + seedPt] = 0;
        insertDial(seedPt, 0);
        seeded++;
      }
    }

    if (seeded === 0) {
      const mx = (sx + ex) * 0.5;
      const my = (sy + ey) * 0.5;
      let bestP = -1;
      let bestD2 = Infinity;
      for (let i = 0; i < N; i++) {
        if (!op[i]) continue;
        const px = i % aw;
        const py = (i - px) / aw;
        const d2 = (px - mx) * (px - mx) + (py - my) * (py - my);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestP = i;
        }
      }
      if (bestP >= 0) {
        geoDist[gBase + bestP] = 0;
        insertDial(bestP, 0);
      }
    }

    for (let c = 0; c < MAX_GEO_COST; c++) {
      while (bucketHead[c] !== -1) {
        const cur = bucketHead[c];
        const nxt = nodeNext[cur];
        bucketHead[c] = nxt;
        if (nxt >= 0) nodePrev[nxt] = -1;
        nodePrev[cur] = -1;
        nodeNext[cur] = -1;
        nodeBucket[cur] = -1;
        if (geoDist[gBase + cur] < c) continue;

        const cx = cur % aw;
        const cy = (cur - cx) / aw;

        const tryStep = (nx: number, ny: number, stepCost: number) => {
          const ni = ny * aw + nx;
          const nd = c + stepCost;
          if (nd < MAX_GEO_COST && nd < geoDist[gBase + ni]) {
            geoDist[gBase + ni] = nd;
            insertDial(ni, nd);
          }
        };

        const rOk = cx + 1 < aw && canStep(cx, cy, cx + 1, cy);
        const lOk = cx > 0 && canStep(cx, cy, cx - 1, cy);
        const dOk = cy + 1 < ah && canStep(cx, cy, cx, cy + 1);
        const uOk = cy > 0 && canStep(cx, cy, cx, cy - 1);

        if (rOk) tryStep(cx + 1, cy, 2);
        if (lOk) tryStep(cx - 1, cy, 2);
        if (dOk) tryStep(cx, cy + 1, 2);
        if (uOk) tryStep(cx, cy - 1, 2);

        if (rOk && dOk && canStep(cx + 1, cy, cx + 1, cy + 1) && canStep(cx, cy + 1, cx + 1, cy + 1)) {
          tryStep(cx + 1, cy + 1, 3);
        }
        if (lOk && dOk && canStep(cx - 1, cy, cx - 1, cy + 1) && canStep(cx, cy + 1, cx - 1, cy + 1)) {
          tryStep(cx - 1, cy + 1, 3);
        }
        if (rOk && uOk && canStep(cx + 1, cy, cx + 1, cy - 1) && canStep(cx, cy - 1, cx + 1, cy - 1)) {
          tryStep(cx + 1, cy - 1, 3);
        }
        if (lOk && uOk && canStep(cx - 1, cy, cx - 1, cy - 1) && canStep(cx, cy - 1, cx - 1, cy - 1)) {
          tryStep(cx - 1, cy - 1, 3);
        }
      }
    }
  }

  // Compute grid-level `bestBoneGrid` and `topoRegion` (shared by Stage 2 BBW seeds & socket inpainting)
  const bestBoneGrid = new Int16Array(N).fill(-1);
  const topoRegion = new Int8Array(N).fill(-1);
  for (let i = 0; i < N; i++) {
    if (!op[i]) continue;
    let bestBi = 0;
    let bestG = GEO_INF;
    for (let bi = 0; bi < boneCount; bi++) {
      const g = geoDist[bi * N + i];
      if (g < bestG) {
        bestG = g;
        bestBi = bi;
      }
    }
    if (bestG >= GEO_INF) {
      const px = i % aw;
      const py = (i - px) / aw;
      const pu = px / Math.max(1, aw - 1);
      const pv = py / Math.max(1, ah - 1);
      let bestD2 = Infinity;
      for (let bi = 0; bi < boneCount; bi++) {
        const d2 = pointToSegDistSq(pu, pv, bones[bi].start.x, bones[bi].start.y, bones[bi].end.x, bones[bi].end.y);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestBi = bi;
        }
      }
    }
    bestBoneGrid[i] = bestBi;

    if (creatureClass === 'quadruped') {
      if (bestBi <= 4) topoRegion[i] = 1; // spine / chest / head-neck (no neck socket)
      else if (bestBi <= 10) topoRegion[i] = 2; // front legs
      else topoRegion[i] = 4; // back legs & tail
    } else if (creatureClass === 'avian_winged') {
      if (bestBi <= 1) topoRegion[i] = 1; // torso
      else if (bestBi <= 3) topoRegion[i] = 0; // head/neck
      else if (bestBi <= 6) topoRegion[i] = 2; // left wing
      else if (bestBi <= 9) topoRegion[i] = 3; // right wing
      else topoRegion[i] = 4; // legs & tail
    } else if (creatureClass === 'biped_tailed') {
      if (bestBi === 0 || bestBi === 1 || bestBi === 11 || bestBi === 12) topoRegion[i] = 1; // torso
      else if (bestBi === 2) topoRegion[i] = 0; // head
      else if (bestBi === 3 || bestBi === 4 || bestBi === 13 || bestBi === 14) topoRegion[i] = 2; // arm_l
      else if (bestBi === 5 || bestBi === 6 || bestBi === 15 || bestBi === 16) topoRegion[i] = 3; // arm_r
      else topoRegion[i] = 4; // legs & tail
    } else {
      topoRegion[i] = bestBi === headBoneIdx ? 0 : bestBi === 0 ? 1 : Math.min(5, (bestBi % 5) + 1);
    }
  }

  // Helper: Creature-aware socket inpainting for quadruped, avian_winged, and biped_tailed
  const runCreatureSocketInpaint = (): {
    inpaintedSubPatches: SocketSubPatch[] | undefined;
    inpaintedMiniAtlas: SocketMiniAtlas | undefined;
    inpaintedDims: { w: number; h: number } | undefined;
    inpaintedPixels: number;
  } => {
    let inpaintedSubPatches: SocketSubPatch[] | undefined;
    let inpaintedMiniAtlas: SocketMiniAtlas | undefined;
    let inpaintedDims: { w: number; h: number } | undefined;
    let inpaintedPixels = 0;
    if (
      creatureClass === 'quadruped' ||
      creatureClass === 'avian_winged' ||
      creatureClass === 'biped_tailed'
    ) {
      const socketConfig: SocketTopologyConfig =
        creatureClass === 'quadruped'
          ? {
              orientation: 'horizontal',
              torsoRegionId: 1,
              headRegionId: null,
              upperLimbRegions: [2],
              lowerLimbRegions: [4],
              pelvisBoneIdx: 0,
              chestBoneIdx: 2,
              neckBoneIdx: null,
            }
          : {
              orientation: 'vertical',
              torsoRegionId: 1,
              headRegionId: 0,
              upperLimbRegions: [2, 3],
              lowerLimbRegions: [4],
              pelvisBoneIdx: 0,
              chestBoneIdx: 1,
              // avian_winged uses bone 2 as neck (12 is leg), whereas biped_tailed uses bone 12 as neck (2 is head!)
              neckBoneIdx: creatureClass === 'biped_tailed' ? 12 : 2,
            };

      const inpainted = inpaintBehindLimbSocketsRGBA(
        rgba,
        srcW,
        srcH,
        topoRegion,
        op,
        aw,
        ah,
        12,
        socketConfig
      );
      if (inpainted.subPatches.length > 0) {
        inpaintedSubPatches = inpainted.subPatches;
      }
      inpaintedMiniAtlas = inpainted.miniAtlas;
      if (inpainted.inpaintedPixels > 0) {
        inpaintedDims = { w: srcW, h: srcH };
        inpaintedPixels = inpainted.inpaintedPixels;
      }
    }
    return { inpaintedSubPatches, inpaintedMiniAtlas, inpaintedDims, inpaintedPixels };
  };

  // Helper: Rest-space eye anchors around headBoneIdx for creature facial acting
  const extractCreatureRestEyes = (): { left: Vec2; right: Vec2 } => {
    const hBone = bones[headBoneIdx] ?? bones[0];
    const hx = hBone ? hBone.start.x * 0.45 + hBone.end.x * 0.55 : boundsNorm.cx;
    const hy = hBone ? hBone.start.y * 0.45 + hBone.end.y * 0.55 : boundsNorm.minV + 0.16;
    const hDx = hBone ? hBone.end.x - hBone.start.x : 0;
    const hDy = hBone ? hBone.end.y - hBone.start.y : -0.14;
    const hLen = Math.max(0.05, Math.hypot(hDx, hDy));
    const isHorizHead = Math.abs(hDx) >= Math.abs(hDy);
    const eyeSep = Math.max(0.025, Math.min(0.055, hLen * 0.38));
    const restEyes: { left: Vec2; right: Vec2 } = isHorizHead
      ? {
          left: { x: Math.max(0.02, Math.min(0.98, hx - eyeSep * 0.55)), y: Math.max(0.02, Math.min(0.98, hy - eyeSep * 0.45)) },
          right: { x: Math.max(0.02, Math.min(0.98, hx + eyeSep * 0.55)), y: Math.max(0.02, Math.min(0.98, hy - eyeSep * 0.45)) },
        }
      : {
          left: { x: Math.max(0.02, Math.min(0.98, hx - eyeSep)), y: Math.max(0.02, Math.min(0.98, hy - 0.01)) },
          right: { x: Math.max(0.02, Math.min(0.98, hx + eyeSep)), y: Math.max(0.02, Math.min(0.98, hy - 0.01)) },
        };

    const scanRadU = Math.max(0.05, Math.min(0.11, hLen * 0.85));
    const x0 = Math.max(1, Math.floor((hx - scanRadU) * srcW));
    const x1 = Math.min(srcW - 2, Math.ceil((hx + scanRadU) * srcW));
    const y0 = Math.max(1, Math.floor((hy - scanRadU) * srcH));
    const y1 = Math.min(srcH - 2, Math.ceil((hy + scanRadU) * srcH));
    const cxPx = hx * srcW;
    let lSx = 0, lSy = 0, lCnt = 0;
    let rSx = 0, rSy = 0, rCnt = 0;
    for (let y = y0; y <= y1; y++) {
      const row = y * srcW;
      for (let x = x0; x <= x1; x++) {
        const o = (row + x) * 4;
        if (rgba[o + 3] < 160) continue;
        const lum = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
        if (lum < 75) {
          if (x < cxPx - 1) { lSx += x; lSy += y; lCnt++; }
          else if (x > cxPx + 1) { rSx += x; rSy += y; rCnt++; }
        }
      }
    }
    const maxEyePx = Math.max(4, (x1 - x0) * (y1 - y0) * 0.22);
    if (lCnt >= 2 && rCnt >= 2 && lCnt < maxEyePx && rCnt < maxEyePx) {
      const lx = lSx / lCnt / srcW;
      const ly = lSy / lCnt / srcH;
      const rx = rSx / rCnt / srcW;
      const ry = rSy / rCnt / srcH;
      if (rx - lx >= 0.02 && Math.abs(ly - ry) < 0.05) {
        const avgY = (ly + ry) * 0.5;
        restEyes.left = { x: lx, y: avgY };
        restEyes.right = { x: rx, y: avgY };
      }
    }
    return restEyes;
  };

  const jawBoneIdx = facialProfile.jawBoneIdx;

  // =========================================================================
  // 3A. STAGE 1 CDT + STAGE 2 UNIFIED BARRIER SKIN WEIGHTS (CANONICAL PATH)
  // =========================================================================
  if (cdt.vertexCount >= 4 && cdt.triangles.length >= 6) {
    const vertexCount = cdt.vertexCount;
    const cdtTriCount = Math.floor(cdt.triangles.length / 3);
    const restUV = cdt.restUV;

    const vertexRegionSeed = new Int8Array(vertexCount).fill(-1);
    const vertBestBone = new Int16Array(vertexCount).fill(0);
    const headBoneSeg = bones[headBoneIdx] ?? bones[0];
    const headBoneParent = headBoneSeg ? headBoneSeg.parent : -1;
    const headSegLen = headBoneSeg
      ? Math.hypot(headBoneSeg.end.x - headBoneSeg.start.x, headBoneSeg.end.y - headBoneSeg.start.y)
      : 0.12;
    const headMetaMaxDistSq = Math.max(0.0225, headSegLen * headSegLen * 3.0);

    for (let vi = 0; vi < vertexCount; vi++) {
      const u = restUV[vi * 2];
      const v = restUV[vi * 2 + 1];
      const gx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
      const gy = Math.max(0, Math.min(ah - 1, Math.round(v * (ah - 1))));
      let pxIdx = gy * aw + gx;

      if (!op[pxIdx]) {
        let bestI = -1;
        let bestD2 = Infinity;
        for (let rad = 1; rad <= 6 && bestI < 0; rad++) {
          for (let dy = -rad; dy <= rad; dy++) {
            const ny = gy + dy;
            if (ny < 0 || ny >= ah) continue;
            for (let dx = -rad; dx <= rad; dx++) {
              const nx = gx + dx;
              if (nx < 0 || nx >= aw) continue;
              const ni = ny * aw + nx;
              if (op[ni]) {
                const d2 = dx * dx + dy * dy;
                if (d2 < bestD2) {
                  bestD2 = d2;
                  bestI = ni;
                }
              }
            }
          }
        }
        if (bestI >= 0) pxIdx = bestI;
      }

      const bBest = bestBoneGrid[pxIdx] >= 0 ? bestBoneGrid[pxIdx] : 0;
      vertBestBone[vi] = bBest;

      const fRole = cdt.faceMetaUint16[vi * 2 + 1] as FacePartRole;
      const rawHeadMeta =
        cdt.faceMetaUint16[vi * 2] > 0 ||
        fRole === 1 ||
        fRole === 2 ||
        fRole === 3 ||
        fRole === 4 ||
        fRole === 6 ||
        fRole === 7;
      const nearHeadBone =
        bBest === headBoneIdx ||
        bBest === headBoneParent ||
        (headBoneSeg
          ? pointToSegDistSq(u, v, headBoneSeg.start.x, headBoneSeg.start.y, headBoneSeg.end.x, headBoneSeg.end.y) <=
            headMetaMaxDistSq
          : false);
      const isHeadMeta = rawHeadMeta && nearHeadBone;
      if (isHeadMeta || bBest === headBoneIdx) {
        vertexRegionSeed[vi] = 0;
      } else if (creatureClass === 'biped_tailed') {
        if (bBest === 0 || bBest === 1 || bBest === 11 || bBest === 12) vertexRegionSeed[vi] = 1;
        else if (bBest === 3 || bBest === 4 || bBest === 13 || bBest === 14) vertexRegionSeed[vi] = 2;
        else if (bBest === 5 || bBest === 6 || bBest === 15 || bBest === 16) vertexRegionSeed[vi] = 3;
        else if (bBest === 7 || bBest === 8 || bBest === 17 || bBest === 18) vertexRegionSeed[vi] = 4;
        else if (bBest === 9 || bBest === 10 || bBest === 19 || bBest === 20) vertexRegionSeed[vi] = 5;
        else vertexRegionSeed[vi] = 6; // tail (21..23)
      } else if (op[pxIdx] && topoRegion[pxIdx] >= 0) {
        vertexRegionSeed[vi] = topoRegion[pxIdx];
      } else {
        vertexRegionSeed[vi] = bBest === 0 ? 1 : Math.min(5, (bBest % 5) + 1);
      }
    }

    const bboxAreaPx = Math.max(
      1,
      (boundsNorm.maxU - boundsNorm.minU) * aw * ((boundsNorm.maxV - boundsNorm.minV) * ah)
    );
    const solidBlobRatio = totalOpaque / bboxAreaPx;
    const isSolidUnsegmentedBlob = solidBlobRatio > 0.85 && inkWatershedCuts === 0;

    const BARRIER_ATTEN = Math.exp(-16.25);
    const barrierEdgeWeights = new Float32Array(cdtTriCount * 3);
    const allowedCrossRegion = (rA: number, rB: number, bA: number, bB: number): boolean => {
      if (creatureClass === 'serpentine_tentacle') {
        return Math.abs(bA - bB) <= 2;
      }
      if (rA === rB) return true;
      if (creatureClass === 'aquatic_fish' || isSolidUnsegmentedBlob) {
        return true;
      }
      const lo = Math.min(rA, rB);
      const hi = Math.max(rA, rB);
      if (creatureClass === 'quadruped') {
        return lo === 0 || (lo === 1 && (hi === 2 || hi === 4));
      }
      if (creatureClass === 'avian_winged') {
        return (lo === 0 && hi === 1) || (lo === 1 && (hi === 2 || hi === 3 || hi === 4));
      }
      if (creatureClass === 'biped_tailed') {
        return (lo === 0 && hi === 1) || (lo === 1 && hi >= 2 && hi <= 6);
      }
      return bA === bB || bones[bA]?.parent === bB || bones[bB]?.parent === bA || bones[bA]?.parent === bones[bB]?.parent;
    };

    const edgeHitsBarrier = (va: number, vb: number): boolean => {
      const rA = vertexRegionSeed[va];
      const rB = vertexRegionSeed[vb];
      if (!allowedCrossRegion(rA, rB, vertBestBone[va], vertBestBone[vb])) {
        return true;
      }
      if (inkWatershedCuts > 0) {
        const u0 = restUV[va * 2];
        const v0 = restUV[va * 2 + 1];
        const u1 = restUV[vb * 2];
        const v1 = restUV[vb * 2 + 1];
        const steps = Math.max(3, Math.ceil(Math.hypot((u1 - u0) * aw, (v1 - v0) * ah) * 2));
        for (let st = 1; st < steps; st++) {
          const t = st / steps;
          const gx = Math.max(0, Math.min(aw - 1, Math.round((u0 + (u1 - u0) * t) * (aw - 1))));
          const gy = Math.max(0, Math.min(ah - 1, Math.round((v0 + (v1 - v0) * t) * (ah - 1))));
          if (slitTouch[gy * aw + gx] > 0) return true;
        }
      }
      return false;
    };

    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      const a = cdt.triangles[base];
      const b = cdt.triangles[base + 1];
      const c = cdt.triangles[base + 2];
      barrierEdgeWeights[base + 0] = edgeHitsBarrier(a, b) ? BARRIER_ATTEN : 1.0;
      barrierEdgeWeights[base + 1] = edgeHitsBarrier(b, c) ? BARRIER_ATTEN : 1.0;
      barrierEdgeWeights[base + 2] = edgeHitsBarrier(c, a) ? BARRIER_ATTEN : 1.0;
    }

    const bbw = computeUnifiedBarrierSkinWeights({
      cdt,
      bones,
      vertexRegionSeed,
      barrierEdgeWeights,
      isRigidMechanical: isRigidMechanical && !isSolidUnsegmentedBlob,
      isRobedHumanoid: false,
      topK: 4,
      headBoneIdx,
      aspectRatio: aspect,
    });

    const boneIndices = bbw.boneIndices;
    const boneWeights = bbw.boneWeights;

    // Apply optional user weightStrokes + Duchi simplex projection
    if (options?.weightStrokes && options.weightStrokes.length > 0) {
      const fullW = new Float32Array(boneCount);
      for (const stroke of options.weightStrokes) {
        const rad = Math.max(0.008, Math.min(0.6, stroke.radius));
        const str = Math.max(0, Math.min(1, stroke.strength));
        if (str <= 1e-4) continue;
        const targetBi = Math.max(0, Math.min(boneCount - 1, Math.round(stroke.region)));
        for (let v = 0; v < vertexCount; v++) {
          const d = Math.hypot(restUV[v * 2] - stroke.x, restUV[v * 2 + 1] - stroke.y);
          if (d >= rad) continue;
          const t = 1 - d / rad;
          const alpha = str * t * t * (3 - 2 * t);
          if (alpha <= 1e-4) continue;

          fullW.fill(0);
          const o4 = v * 4;
          for (let s = 0; s < 4; s++) {
            const w = boneWeights[o4 + s];
            if (w > 0) fullW[Math.min(boneCount - 1, boneIndices[o4 + s])] += w * (1 - alpha);
          }
          fullW[targetBi] += alpha;

          const topI = [0, 0, 0, 0];
          const topW = [-1, -1, -1, -1];
          for (let bi = 0; bi < boneCount; bi++) {
            const val = fullW[bi];
            if (val <= 1e-6) continue;
            for (let k = 0; k < 4; k++) {
              if (val > topW[k]) {
                for (let sh = 3; sh > k; sh--) {
                  topW[sh] = topW[sh - 1];
                  topI[sh] = topI[sh - 1];
                }
                topW[k] = val;
                topI[k] = bi;
                break;
              }
            }
          }
          let activeSlots = 0;
          for (let s = 0; s < 4; s++) {
            const tw = topW[s] > 1e-9 ? topW[s] : 0;
            boneIndices[o4 + s] = tw > 0 ? topI[s] : 0;
            boneWeights[o4 + s] = tw;
            if (tw > 0) activeSlots = s + 1;
          }
          projectSimplexDuchiLocal(boneWeights, o4, Math.max(1, activeSlots));
        }
      }
    }

    // Enforce descending slot order, |sum(w) - 1| <= 1e-6 via Duchi simplex (active slots only), & K23 slit twin locking
    for (let v = 0; v < vertexCount; v++) {
      const o4 = v * 4;
      for (let i = 0; i < 3; i++) {
        for (let j = i + 1; j < 4; j++) {
          if (boneWeights[o4 + j] > boneWeights[o4 + i]) {
            const tw = boneWeights[o4 + i];
            boneWeights[o4 + i] = boneWeights[o4 + j];
            boneWeights[o4 + j] = tw;
            const ti = boneIndices[o4 + i];
            boneIndices[o4 + i] = boneIndices[o4 + j];
            boneIndices[o4 + j] = ti;
          }
        }
      }
      let activeSlots = 4;
      while (activeSlots > 1 && boneWeights[o4 + activeSlots - 1] <= 1e-9) {
        boneWeights[o4 + activeSlots - 1] = 0;
        activeSlots--;
      }
      projectSimplexDuchiLocal(boneWeights, o4, activeSlots);
    }
    for (let i = 0; i < cdt.slitTwinPairs.length; i++) {
      const pair = cdt.slitTwinPairs[i];
      if (pair.plusVert < vertexCount && pair.minusVert < vertexCount) {
        const p4 = pair.plusVert * 4;
        const m4 = pair.minusVert * 4;
        for (let s = 0; s < 4; s++) {
          boneIndices[m4 + s] = boneIndices[p4 + s];
          boneWeights[m4 + s] = boneWeights[p4 + s];
        }
      }
    }

    // Compute shared-joint corUV (SIGGRAPH CoR pivots) & FC-09 weight-sum vertexRegion
    const corUV = new Float32Array(vertexCount * 2).fill(-1);
    const vertexRegion = new Uint8Array(vertexCount);
    for (let v = 0; v < vertexCount; v++) {
      const o4 = v * 4;
      if (boneWeights[o4] < 0.998) {
        let cxSum = 0;
        let cySum = 0;
        let wPairSum = 0;
        for (let a = 0; a < 4; a++) {
          const wa = boneWeights[o4 + a];
          if (wa <= 0.0005) break;
          const ba = boneIndices[o4 + a];
          for (let b = a + 1; b < 4; b++) {
            const wb = boneWeights[o4 + b];
            if (wb <= 0.0005) break;
            const bb = boneIndices[o4 + b];
            const isConnected =
              bones[ba]?.parent === bb ||
              bones[bb]?.parent === ba ||
              (bones[ba]?.parent >= 0 && bones[ba]?.parent === bones[bb]?.parent) ||
              (bones[ba]?.parent >= 0 && bones[bones[ba].parent]?.parent === bb) ||
              (bones[bb]?.parent >= 0 && bones[bones[bb].parent]?.parent === ba);
            if (!isConnected) continue;
            const jp = resolveSharedCreatureJointPivot(bones, ba, bb);
            const pw = wa * wb;
            cxSum += jp.x * pw;
            cySum += jp.y * pw;
            wPairSum += pw;
          }
        }
        if (wPairSum > 1e-6) {
          corUV[v * 2] = Math.max(0, Math.min(1, cxSum / wPairSum));
          corUV[v * 2 + 1] = Math.max(0, Math.min(1, cySum / wPairSum));
        }
      }

      let wHead = 0;
      let wJaw = 0;
      for (let s = 0; s < 4; s++) {
        const bi = boneIndices[o4 + s];
        const bwVal = boneWeights[o4 + s];
        if (bi === headBoneIdx) wHead += bwVal;
        if (jawBoneIdx >= 0 && bi === jawBoneIdx) wJaw += bwVal;
      }
      const topI0 = boneIndices[o4];
      vertexRegion[v] = (wHead + wJaw) > 0.35 ? 0 : topI0 === 0 ? 1 : Math.min(5, (topI0 % 5) + 1);
    }

    // Build adjacency, sharedJointSeamEdges & smooth depth shade
    const adjSets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
    const jointEdgeSet = new Set<number>();
    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      const a = cdt.triangles[base];
      const b = cdt.triangles[base + 1];
      const c = cdt.triangles[base + 2];
      adjSets[a].add(b);
      adjSets[a].add(c);
      adjSets[b].add(a);
      adjSets[b].add(c);
      adjSets[c].add(a);
      adjSets[c].add(b);
      if (cdt.isZeroAreaSlit[t] === 1) continue;
      const edges: [number, number][] = [[a, b], [b, c], [c, a]];
      for (const [eu, ev] of edges) {
        if (vertexRegion[eu] !== vertexRegion[ev] || boneIndices[eu * 4] !== boneIndices[ev * 4]) {
          const lo = eu < ev ? eu : ev;
          const hi = eu < ev ? ev : eu;
          jointEdgeSet.add(lo * vertexCount + hi);
        }
      }
    }
    const sharedJointSeamEdges = Math.max(1, jointEdgeSet.size);
    const adjLists: number[][] = adjSets.map((s) => Array.from(s));

    const buildCreatureShade = (mirrored: boolean): Float32Array => {
      let sh = new Float32Array(vertexCount);
      let shNext = new Float32Array(vertexCount);
      for (let v = 0; v < vertexCount; v++) {
        const u = restUV[v * 2];
        const reg = vertexRegion[v];
        const baseSh = 0.94 + 0.08 * (1 - Math.abs(u - boundsNorm.cx) * 1.4);
        const depthBias = !mirrored
          ? reg === 3 ? 0.92 : reg === 2 ? 1.03 : 1.0
          : reg === 2 ? 0.92 : reg === 3 ? 1.03 : 1.0;
        sh[v] = baseSh * depthBias;
      }
      for (let iter = 0; iter < 4; iter++) {
        for (let v = 0; v < vertexCount; v++) {
          const nbs = adjLists[v];
          if (nbs.length === 0) {
            shNext[v] = sh[v];
            continue;
          }
          let s = sh[v] * 0.5;
          const wNb = 0.5 / nbs.length;
          for (let k = 0; k < nbs.length; k++) s += sh[nbs[k]] * wNb;
          shNext[v] = s;
        }
        const tmp = sh;
        sh = shNext;
        shNext = tmp;
      }
      for (let v = 0; v < vertexCount; v++) {
        sh[v] = Math.max(RENDER_PARITY_SPEC.SHADE_MIN, Math.min(RENDER_PARITY_SPEC.SHADE_MAX, sh[v]));
      }
      return sh;
    };
    const vertexShade = buildCreatureShade(false);
    const vertexShadeMirrored = buildCreatureShade(true);

    // Z-sorted triangles / trianglesMirrored / triangleLayer
    const regionToLayer = [4, 2, 5, 0, 3, 1];
    const regionToLayerMirrored = [4, 2, 0, 5, 1, 3];
    interface CreatureTriSortItem {
      a: number;
      b: number;
      c: number;
      layer: number;
      layerMirrored: number;
      role: number;
      isSlit: number;
    }
    const triItems: CreatureTriSortItem[] = new Array(cdtTriCount);
    for (let t = 0; t < cdtTriCount; t++) {
      const base = t * 3;
      const a = cdt.triangles[base];
      const b = cdt.triangles[base + 1];
      const c = cdt.triangles[base + 2];
      const rA = vertexRegion[a];
      const rB = vertexRegion[b];
      const rC = vertexRegion[c];
      const domReg = rA === rB || rA === rC ? rA : rB === rC ? rB : rA;
      const fRole = cdt.triangleRole[t];
      let layer = fRole === 5 ? 0 : regionToLayer[domReg] ?? 2;
      let layerMirrored = fRole === 5 ? 0 : regionToLayerMirrored[domReg] ?? 2;
      if (fRole === 4 || fRole === 6 || fRole === 7) {
        layer = Math.max(layer, 4);
        layerMirrored = Math.max(layerMirrored, 4);
      }
      triItems[t] = {
        a,
        b,
        c,
        layer,
        layerMirrored,
        role: fRole,
        isSlit: cdt.isZeroAreaSlit[t],
      };
    }

    const sortedNormal = [...triItems].sort((t1, t2) => t1.layer - t2.layer);
    const sortedMirrored = [...triItems].sort((t1, t2) => t1.layerMirrored - t2.layerMirrored);
    const triangles = new Uint16Array(cdtTriCount * 3);
    const triangleLayer = new Uint8Array(cdtTriCount);
    const trianglesMirrored = new Uint16Array(cdtTriCount * 3);
    const triangleRole = new Uint8Array(cdtTriCount);
    const isZeroAreaSlit = new Uint8Array(cdtTriCount);
    for (let i = 0; i < cdtTriCount; i++) {
      triangles[i * 3] = sortedNormal[i].a;
      triangles[i * 3 + 1] = sortedNormal[i].b;
      triangles[i * 3 + 2] = sortedNormal[i].c;
      triangleLayer[i] = sortedNormal[i].layer;
      triangleRole[i] = sortedNormal[i].role;
      isZeroAreaSlit[i] = sortedNormal[i].isSlit;
      trianglesMirrored[i * 3] = sortedMirrored[i].a;
      trianglesMirrored[i * 3 + 1] = sortedMirrored[i].b;
      trianglesMirrored[i * 3 + 2] = sortedMirrored[i].c;
    }

    const { inpaintedSubPatches, inpaintedMiniAtlas, inpaintedDims, inpaintedPixels } =
      runCreatureSocketInpaint();
    const restEyes = extractCreatureRestEyes();

    const builtMesh: ConformingSkinnedMesh = {
      vertexCount,
      headVertexCount: cdt.headVertexCount,
      restUV,
      boneIndices,
      boneWeights,
      boneIndices2: bbw.boneIndices2,
      boneWeights2: bbw.boneWeights2,
      corUV,
      vertexShade,
      vertexShadeMirrored,
      vertexRegion,
      triangles,
      triangleLayer,
      trianglesMirrored,
      triangleRole,
      isZeroAreaSlit,
      faceMetaUint16: cdt.faceMetaUint16,
      psdDataFloat32: cdt.psdDataFloat32,
      bones,
      leftHasRigidProp: false,
      rightHasRigidProp: false,
      severedLoops: [],
      inkWatershedCuts,
      topologyResolution: { w: aw, h: ah },
      creatureClass,
      headBoneIdx,
      facialProfile,
      faceAuxAtlas: eyeInpaintRes.auxAtlas,
      normalMapScratchRgba: eyeInpaintRes.normalMapScratchRgba,
      isRobedHumanoid: false,
      isRigidMechanical,
      rigidAccessories: bbw.rigidAccessories,
      inpaintedSocketOnlyRgba: undefined,
      inpaintedSubPatches,
      inpaintedMiniAtlas,
      inpaintedDims,
      inpaintedPixels,
      disconnectedLimbIslands: 0,
      disconnectedUnattachedIslands: bbw.disconnectedUnattachedIslands,
      meshCols,
      meshRows,
      sharedJointSeamEdges,
      airWebbingTriangles: cdt.airWebbingTriangles,
    };
    _creatureEyeRestAnchors.set(builtMesh, restEyes);
    return builtMesh;
  }

  // =========================================================================
  // 3B. CLEAN GRID FALLBACK (when Stage 1 CDT returns < 4 vertices)
  // =========================================================================
  const totalCells = meshCols * meshRows;
  const cellActive = new Uint8Array(totalCells);
  const cellPrimaryBone = new Int16Array(totalCells).fill(0);
  const cellOpaqueIdx = new Int32Array(totalCells).fill(-1);

  for (let cy = 0; cy < meshRows; cy++) {
    const v0 = cy / meshRows;
    const v1 = (cy + 1) / meshRows;
    const ty0 = Math.floor(v0 * ah);
    const ty1 = Math.max(ty0 + 1, Math.ceil(v1 * ah));
    for (let cx = 0; cx < meshCols; cx++) {
      const u0 = cx / meshCols;
      const u1 = (cx + 1) / meshCols;
      const tx0 = Math.floor(u0 * aw);
      const tx1 = Math.max(tx0 + 1, Math.ceil(u1 * aw));
      const midTx = (tx0 + tx1) * 0.5;
      const midTy = (ty0 + ty1) * 0.5;
      let bestOpIdx = -1;
      let bestOpD2 = Infinity;
      for (let ty = ty0; ty < ty1; ty++) {
        const clampedTy = Math.min(ah - 1, ty);
        const tRow = clampedTy * aw;
        for (let tx = tx0; tx < tx1; tx++) {
          const clampedTx = Math.min(aw - 1, tx);
          const pIdx = tRow + clampedTx;
          if (op[pIdx]) {
            const d2 = (clampedTx - midTx) * (clampedTx - midTx) + (clampedTy - midTy) * (clampedTy - midTy);
            if (d2 < bestOpD2) {
              bestOpD2 = d2;
              bestOpIdx = pIdx;
            }
          }
        }
      }
      if (bestOpIdx < 0) continue;
      const cIdx = cy * meshCols + cx;
      cellActive[cIdx] = 1;
      cellOpaqueIdx[cIdx] = bestOpIdx;
      const cu = (u0 + u1) * 0.5;
      const cv = (v0 + v1) * 0.5;
      let bestB = 0;
      let bestD = Infinity;
      for (let bi = 0; bi < boneCount; bi++) {
        const bn = bones[bi];
        const d2 = pointToSegDistSq(cu, cv, bn.start.x, bn.start.y, bn.end.x, bn.end.y);
        if (d2 < bestD) {
          bestD = d2;
          bestB = bi;
        }
      }
      cellPrimaryBone[cIdx] = bestB;
    }
  }

  const ufParent = new Int32Array(totalCells * 4);
  for (let i = 0; i < ufParent.length; i++) ufParent[i] = i;
  const ufFind = (a: number): number => {
    let r = a;
    while (ufParent[r] !== r) r = ufParent[r];
    let c = a;
    while (c !== r) {
      const n = ufParent[c];
      ufParent[c] = r;
      c = n;
    }
    return r;
  };
  const ufUnion = (a: number, b: number) => {
    const ra = ufFind(a);
    const rb = ufFind(b);
    if (ra !== rb) ufParent[rb] = ra;
  };

  const canConnectCells = (cx1: number, cy1: number, cx2: number, cy2: number): boolean => {
    const c1 = cy1 * meshCols + cx1;
    const c2 = cy2 * meshCols + cx2;
    if (!cellActive[c1] || !cellActive[c2]) return false;
    if (cx2 === cx1 + 1 && cy2 === cy1) {
      const bx = Math.max(1, Math.min(aw - 1, Math.round(((cx1 + 1) / meshCols) * aw)));
      const ty0 = Math.max(0, Math.floor((cy1 / meshRows) * ah));
      const ty1 = Math.min(ah - 1, Math.ceil(((cy1 + 1) / meshRows) * ah));
      for (let ty = ty0; ty <= ty1; ty++) {
        if (canStep(bx - 1, ty, bx, ty)) return true;
      }
      return false;
    }
    if (cy2 === cy1 + 1 && cx2 === cx1) {
      const by = Math.max(1, Math.min(ah - 1, Math.round(((cy1 + 1) / meshRows) * ah)));
      const tx0 = Math.max(0, Math.floor((cx1 / meshCols) * aw));
      const tx1 = Math.min(aw - 1, Math.ceil(((cx1 + 1) / meshCols) * aw));
      for (let tx = tx0; tx <= tx1; tx++) {
        if (canStep(tx, by - 1, tx, by)) return true;
      }
      return false;
    }
    return false;
  };

  let sharedJointSeamEdges = 0;
  for (let cy = 0; cy < meshRows; cy++) {
    for (let cx = 0; cx < meshCols; cx++) {
      const c1 = cy * meshCols + cx;
      if (!cellActive[c1]) continue;
      if (cx + 1 < meshCols && canConnectCells(cx, cy, cx + 1, cy)) {
        const c2 = cy * meshCols + (cx + 1);
        ufUnion(c1 * 4 + 1, c2 * 4 + 0);
        ufUnion(c1 * 4 + 3, c2 * 4 + 2);
        if (cellPrimaryBone[c1] !== cellPrimaryBone[c2]) sharedJointSeamEdges++;
      }
      if (cy + 1 < meshRows && canConnectCells(cx, cy, cx, cy + 1)) {
        const c2 = (cy + 1) * meshCols + cx;
        ufUnion(c1 * 4 + 2, c2 * 4 + 0);
        ufUnion(c1 * 4 + 3, c2 * 4 + 1);
        if (cellPrimaryBone[c1] !== cellPrimaryBone[c2]) sharedJointSeamEdges++;
      }
    }
  }

  const rootToVert = new Int32Array(totalCells * 4).fill(-1);
  const restUVList: number[] = [];
  const vertSeedCellList: number[] = [];
  const triList: number[] = [];
  let vertexCount = 0;

  const getOrAddVert = (cornerIdx: number, u: number, v: number, cellIdx: number): number => {
    const r = ufFind(cornerIdx);
    let vid = rootToVert[r];
    if (vid < 0) {
      vid = vertexCount++;
      rootToVert[r] = vid;
      restUVList.push(u, v);
      vertSeedCellList.push(cellIdx);
    }
    return vid;
  };

  for (let cy = 0; cy < meshRows; cy++) {
    const v0 = cy / meshRows;
    const v1 = (cy + 1) / meshRows;
    for (let cx = 0; cx < meshCols; cx++) {
      const c = cy * meshCols + cx;
      if (!cellActive[c]) continue;
      const u0 = cx / meshCols;
      const u1 = (cx + 1) / meshCols;
      const vTL = getOrAddVert(c * 4 + 0, u0, v0, c);
      const vTR = getOrAddVert(c * 4 + 1, u1, v0, c);
      const vBL = getOrAddVert(c * 4 + 2, u0, v1, c);
      const vBR = getOrAddVert(c * 4 + 3, u1, v1, c);
      if (((cx + cy) & 1) === 0) {
        triList.push(vTL, vTR, vBR, vTL, vBR, vBL);
      } else {
        triList.push(vTL, vTR, vBL, vTR, vBR, vBL);
      }
    }
  }
  if (vertexCount < 3 || triList.length < 3) return null;

  const restUV = new Float32Array(restUVList);
  const triangles = new Uint16Array(triList);

  const adj: number[][] = Array.from({ length: vertexCount }, () => []);
  const addEdge = (a: number, b: number) => {
    if (a === b) return;
    if (!adj[a].includes(b)) adj[a].push(b);
    if (!adj[b].includes(a)) adj[b].push(a);
  };
  for (let i = 0; i < triangles.length; i += 3) {
    addEdge(triangles[i], triangles[i + 1]);
    addEdge(triangles[i + 1], triangles[i + 2]);
    addEdge(triangles[i + 2], triangles[i]);
  }

  let fullW = new Float32Array(vertexCount * boneCount);
  let nextW = new Float32Array(vertexCount * boneCount);
  const sigma2 = 0.0115;
  const maxGridDim = Math.max(aw, ah);

  for (let v = 0; v < vertexCount; v++) {
    const u = restUV[v * 2];
    const vv = restUV[v * 2 + 1];
    const seedCell = vertSeedCellList[v];
    const fallbackPxIdx = seedCell >= 0 ? cellOpaqueIdx[seedCell] : -1;
    const vgx = Math.max(0, Math.min(aw - 1, Math.round(u * (aw - 1))));
    const vgy = Math.max(0, Math.min(ah - 1, Math.round(vv * (ah - 1))));
    const directIdx = vgy * aw + vgx;
    let pxIdx = fallbackPxIdx;
    if (op[directIdx]) {
      if (fallbackPxIdx < 0) {
        pxIdx = directIdx;
      } else {
        const fReach0 = geoDist[fallbackPxIdx] < GEO_INF;
        const dReach0 = geoDist[directIdx] < GEO_INF;
        if (fReach0 === dReach0) pxIdx = directIdx;
      }
    }

    let hasReachableBone = false;
    if (pxIdx >= 0) {
      for (let bi = 0; bi < boneCount; bi++) {
        if (geoDist[bi * N + pxIdx] < GEO_INF) {
          hasReachableBone = true;
          break;
        }
      }
    }

    let sum = 0;
    const base = v * boneCount;
    for (let bi = 0; bi < boneCount; bi++) {
      const bn = bones[bi];
      const eucD2 = pointToSegDistSq(u, vv, bn.start.x, bn.start.y, bn.end.x, bn.end.y);
      let d2 = eucD2;
      if (hasReachableBone && pxIdx >= 0) {
        const gCost = geoDist[bi * N + pxIdx];
        if (gCost >= GEO_INF) {
          fullW[base + bi] = 0;
          continue;
        }
        const gNorm = (gCost * 0.5) / maxGridDim;
        const eucD = Math.sqrt(eucD2);
        if (gNorm > eucD * 1.2 + 1.5 / maxGridDim) {
          d2 = gNorm * gNorm;
        }
      }
      const w = Math.exp(-d2 / sigma2) + 1e-6 / (d2 + 1e-4);
      fullW[base + bi] = w;
      sum += w;
    }
    const inv = 1 / Math.max(1e-8, sum);
    for (let bi = 0; bi < boneCount; bi++) fullW[base + bi] *= inv;
  }

  for (let iter = 0; iter < 48; iter++) {
    for (let v = 0; v < vertexCount; v++) {
      const nbs = adj[v];
      const base = v * boneCount;
      if (nbs.length === 0) {
        for (let bi = 0; bi < boneCount; bi++) nextW[base + bi] = fullW[base + bi];
        continue;
      }
      const vx = restUV[v * 2];
      const vy = restUV[v * 2 + 1];
      let wSum = 0;
      for (let bi = 0; bi < boneCount; bi++) nextW[base + bi] = 0;
      for (let k = 0; k < nbs.length; k++) {
        const nb = nbs[k];
        const dist = Math.max(0.012, Math.hypot(restUV[nb * 2] - vx, restUV[nb * 2 + 1] - vy));
        const ew = 1 / dist;
        wSum += ew;
        const nbBase = nb * boneCount;
        for (let bi = 0; bi < boneCount; bi++) {
          nextW[base + bi] += fullW[nbBase + bi] * ew;
        }
      }
      const invW = 1 / Math.max(1e-8, wSum);
      const blend = 0.55;
      let normSum = 0;
      for (let bi = 0; bi < boneCount; bi++) {
        const val = fullW[base + bi] * (1 - blend) + nextW[base + bi] * invW * blend;
        nextW[base + bi] = val;
        normSum += val;
      }
      const invN = 1 / Math.max(1e-8, normSum);
      for (let bi = 0; bi < boneCount; bi++) nextW[base + bi] *= invN;
    }
    const tmp = fullW;
    fullW = nextW;
    nextW = tmp;
  }

  if (options?.weightStrokes && options.weightStrokes.length > 0) {
    for (const stroke of options.weightStrokes) {
      const rad = Math.max(0.008, Math.min(0.6, stroke.radius));
      const str = Math.max(0, Math.min(1, stroke.strength));
      if (str <= 1e-4) continue;
      const targetBi = Math.max(0, Math.min(boneCount - 1, Math.round(stroke.region)));
      for (let v = 0; v < vertexCount; v++) {
        const d = Math.hypot(restUV[v * 2] - stroke.x, restUV[v * 2 + 1] - stroke.y);
        if (d >= rad) continue;
        const t = 1 - d / rad;
        const alpha = str * t * t * (3 - 2 * t);
        const base = v * boneCount;
        let s = 0;
        for (let bi = 0; bi < boneCount; bi++) s += fullW[base + bi];
        const inv = s > 1e-8 ? (1 - alpha) / s : 0;
        for (let bi = 0; bi < boneCount; bi++) fullW[base + bi] *= inv;
        fullW[base + targetBi] += alpha;
      }
    }
  }

  const boneIndices = new Uint8Array(vertexCount * 4);
  const boneWeights = new Float32Array(vertexCount * 4);
  const corUV = new Float32Array(vertexCount * 2).fill(-1);
  const vertexShade = new Float32Array(vertexCount);
  const vertexShadeMirrored = new Float32Array(vertexCount);
  const vertexRegion = new Uint8Array(vertexCount);

  for (let v = 0; v < vertexCount; v++) {
    const base = v * boneCount;
    const topI = [0, 0, 0, 0];
    const topW = [0, 0, 0, 0];
    for (let bi = 0; bi < boneCount; bi++) {
      const w = fullW[base + bi];
      for (let k = 0; k < 4; k++) {
        if (w > topW[k]) {
          for (let s = 3; s > k; s--) {
            topW[s] = topW[s - 1];
            topI[s] = topI[s - 1];
          }
          topW[k] = w;
          topI[k] = bi;
          break;
        }
      }
    }
    const o4 = v * 4;
    const wSum = topW[0] + topW[1] + topW[2] + topW[3];
    let activeSlots = 0;
    for (let k = 0; k < 4; k++) {
      const wk = k === 0 && wSum <= 1e-8 ? 1 : topW[k] > 1e-9 ? topW[k] : 0;
      boneIndices[o4 + k] = wk > 0 ? topI[k] : 0;
      boneWeights[o4 + k] = wk;
      if (wk > 0) activeSlots = k + 1;
    }
    projectSimplexDuchiLocal(boneWeights, o4, Math.max(1, activeSlots));

    if (boneWeights[o4] < 0.999999) {
      let cxSum = 0;
      let cySum = 0;
      let wPairSum = 0;
      for (let a = 0; a < 4; a++) {
        const wa = boneWeights[o4 + a];
        if (wa <= 0.0005) break;
        const ba = boneIndices[o4 + a];
        for (let b = a + 1; b < 4; b++) {
          const wb = boneWeights[o4 + b];
          if (wb <= 0.0005) break;
          const bb = boneIndices[o4 + b];
          const jp = resolveSharedCreatureJointPivot(bones, ba, bb);
          const pw = wa * wb;
          cxSum += jp.x * pw;
          cySum += jp.y * pw;
          wPairSum += pw;
        }
      }
      if (wPairSum > 1e-6) {
        corUV[v * 2] = cxSum / wPairSum;
        corUV[v * 2 + 1] = cySum / wPairSum;
      }
    }

    const u = restUV[v * 2];
    vertexShade[v] = 0.94 + 0.08 * (1 - Math.abs(u - boundsNorm.cx) * 1.4);
    vertexShadeMirrored[v] = vertexShade[v];

    let wHead = 0;
    let wJaw = 0;
    for (let s = 0; s < 4; s++) {
      const bi = boneIndices[o4 + s];
      const bwVal = boneWeights[o4 + s];
      if (bi === headBoneIdx) wHead += bwVal;
      if (jawBoneIdx >= 0 && bi === jawBoneIdx) wJaw += bwVal;
    }
    vertexRegion[v] = (wHead + wJaw) > 0.35 ? 0 : topI[0] === 0 ? 1 : Math.min(5, (topI[0] % 5) + 1);
  }

  const { inpaintedSubPatches, inpaintedMiniAtlas, inpaintedDims, inpaintedPixels } =
    runCreatureSocketInpaint();
  const restEyes = extractCreatureRestEyes();

  const builtMesh: ConformingSkinnedMesh = {
    vertexCount,
    headVertexCount: 0,
    restUV,
    boneIndices,
    boneWeights,
    corUV,
    vertexShade,
    vertexShadeMirrored,
    vertexRegion,
    triangles,
    triangleLayer: new Uint8Array(triangles.length / 3).fill(2),
    trianglesMirrored: triangles,
    triangleRole: new Uint8Array(triangles.length / 3),
    isZeroAreaSlit: new Uint8Array(triangles.length / 3),
    faceMetaUint16: new Uint16Array(vertexCount * 2),
    psdDataFloat32: new Float32Array(vertexCount * 4),
    bones,
    leftHasRigidProp: false,
    rightHasRigidProp: false,
    severedLoops: [],
    inkWatershedCuts,
    topologyResolution: { w: aw, h: ah },
    creatureClass,
    headBoneIdx,
    facialProfile,
    faceAuxAtlas: eyeInpaintRes.auxAtlas,
    normalMapScratchRgba: eyeInpaintRes.normalMapScratchRgba,
    isRobedHumanoid: false,
    isRigidMechanical,
    rigidAccessories: [],
    inpaintedSocketOnlyRgba: undefined,
    inpaintedSubPatches,
    inpaintedMiniAtlas,
    inpaintedDims,
    inpaintedPixels,
    disconnectedLimbIslands: 0,
    disconnectedUnattachedIslands: 0,
    meshCols,
    meshRows,
    sharedJointSeamEdges: Math.max(1, sharedJointSeamEdges),
    airWebbingTriangles: 0,
  };
  _creatureEyeRestAnchors.set(builtMesh, restEyes);
  return builtMesh;
}

// ============================================================================
// 4. ZERO-GC RING POOL & UNIVERSAL 7-CREATURE POLAR CoR EVALUATOR
// ============================================================================

const CREATURE_MAX_BONES = 24;
const CREATURE_POOL_SIZE = 16;
let _creaturePoolCursor = 0;

const _localRotScratch = new Float32Array(32);
const _worldPivotXScratch = new Float32Array(32);
const _worldPivotYScratch = new Float32Array(32);
const _worldRotScratch = new Float32Array(32);
const _creatureCorScratch = { x: 0, y: 0, j00: 1, j01: 0, j10: 0, j11: 1 };
const _evalResolvedScratch = new Uint8Array(32);

let _ucMask = new Uint8Array(2048);
let _ucTmpX = new Float32Array(2048);
let _ucTmpY = new Float32Array(2048);
const _ucNbrCache = new WeakMap<object, { offsets: Uint32Array; indices: Uint32Array }>();

function untangleCreatureInvertedTrianglesZeroGC(
  meshKey: object,
  vCount: number,
  restUV: Float32Array,
  boneWeights: Float32Array,
  tris: Uint16Array | Uint32Array,
  positions: Float32Array,
  W: number,
  H: number,
  isZeroAreaSlit?: Uint8Array
): void {
  if (vCount < 3 || tris.length < 3) return;
  if (_ucMask.length < vCount) {
    const cap = Math.max(vCount, _ucMask.length * 2);
    _ucMask = new Uint8Array(cap);
    _ucTmpX = new Float32Array(cap);
    _ucTmpY = new Float32Array(cap);
  }
  _ucMask.fill(0, 0, vCount);
  let hasInv = false;
  for (let i = 0; i + 2 < tris.length; i += 3) {
    if (isZeroAreaSlit && isZeroAreaSlit[i / 3] === 1) continue;
    const a = tris[i], b = tris[i + 1], c = tris[i + 2];
    const rArea =
      (restUV[b * 2] - restUV[a * 2]) * (restUV[c * 2 + 1] - restUV[a * 2 + 1]) -
      (restUV[b * 2 + 1] - restUV[a * 2 + 1]) * (restUV[c * 2] - restUV[a * 2]);
    if (Math.abs(rArea) < 1e-9) continue;
    const dArea =
      (positions[b * 2] - positions[a * 2]) * (positions[c * 2 + 1] - positions[a * 2 + 1]) -
      (positions[b * 2 + 1] - positions[a * 2 + 1]) * (positions[c * 2] - positions[a * 2]);
    if (rArea * dArea < -1e-7) {
      hasInv = true;
      _ucMask[a] = 1;
      _ucMask[b] = 1;
      _ucMask[c] = 1;
    }
  }
  if (!hasInv) return;

  let topo = _ucNbrCache.get(meshKey);
  if (!topo) {
    const sets: Array<Set<number>> = Array.from({ length: vCount }, () => new Set<number>());
    for (let i = 0; i + 2 < tris.length; i += 3) {
      if (isZeroAreaSlit && isZeroAreaSlit[i / 3] === 1) continue;
      const a = tris[i], b = tris[i + 1], c = tris[i + 2];
      if (a < vCount && b < vCount && c < vCount) {
        if (a !== b) { sets[a].add(b); sets[b].add(a); }
        if (b !== c) { sets[b].add(c); sets[c].add(b); }
        if (c !== a) { sets[c].add(a); sets[a].add(c); }
      }
    }
    const offsets = new Uint32Array(vCount + 1);
    let tot = 0;
    for (let v = 0; v < vCount; v++) { offsets[v] = tot; tot += sets[v].size; }
    offsets[vCount] = tot;
    const indices = new Uint32Array(tot);
    let cur = 0;
    for (let v = 0; v < vCount; v++) { for (const nb of sets[v]) indices[cur++] = nb; }
    topo = { offsets, indices };
    _ucNbrCache.set(meshKey, topo);
  }

  for (let lap = 0; lap < 2; lap++) {
    for (let v = 0; v < vCount; v++) {
      _ucTmpX[v] = positions[v * 2];
      _ucTmpY[v] = positions[v * 2 + 1];
    }
    for (let v = 0; v < vCount; v++) {
      if (!_ucMask[v]) continue;
      const s = topo.offsets[v], e = topo.offsets[v + 1];
      const deg = e - s;
      if (deg < 2) continue;
      const alpha = boneWeights[v * 4] < 0.995 ? 0.30 : 0.14;
      let sx = 0, sy = 0;
      for (let k = s; k < e; k++) {
        const nb = topo.indices[k];
        sx += _ucTmpX[nb];
        sy += _ucTmpY[nb];
      }
      positions[v * 2] = _ucTmpX[v] * (1 - alpha) + (sx / deg) * alpha;
      positions[v * 2 + 1] = _ucTmpY[v] * (1 - alpha) + (sy / deg) * alpha;
    }
  }

  const areaScale = Math.max(1, W * H);
  for (let iter = 0; iter < 64; iter++) {
    let fixed = 0;
    for (let i = 0; i + 2 < tris.length; i += 3) {
      if (isZeroAreaSlit && isZeroAreaSlit[i / 3] === 1) continue;
      const i0 = tris[i], i1 = tris[i + 1], i2 = tris[i + 2];
      const rArea =
        (restUV[i1 * 2] - restUV[i0 * 2]) * (restUV[i2 * 2 + 1] - restUV[i0 * 2 + 1]) -
        (restUV[i1 * 2 + 1] - restUV[i0 * 2 + 1]) * (restUV[i2 * 2] - restUV[i0 * 2]);
      if (Math.abs(rArea) < 1e-9) continue;
      const sgn = rArea > 0 ? 1 : -1;
      const x0 = positions[i0 * 2], y0 = positions[i0 * 2 + 1];
      const x1 = positions[i1 * 2], y1 = positions[i1 * 2 + 1];
      const x2 = positions[i2 * 2], y2 = positions[i2 * 2 + 1];
      const dArea = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      const epsArea = Math.max(0.015, Math.abs(rArea) * areaScale * 0.025);
      if (sgn * dArea >= epsArea * 0.25) continue;
      fixed++;
      const l01 = Math.hypot(x1 - x0, y1 - y0);
      const l12 = Math.hypot(x2 - x1, y2 - y1);
      const l20 = Math.hypot(x0 - x2, y0 - y2);
      let a = i0, b = i1, c = i2, L = l01;
      if (l12 >= l01 && l12 >= l20) { a = i1; b = i2; c = i0; L = l12; }
      else if (l20 >= l01 && l20 >= l12) { a = i2; b = i0; c = i1; L = l20; }
      if (L < 1e-4) continue;
      const ex = positions[b * 2] - positions[a * 2];
      const ey = positions[b * 2 + 1] - positions[a * 2 + 1];
      const nx = (sgn * -ey) / L;
      const ny = (sgn * ex) / L;
      const deltaH = ((epsArea - sgn * dArea) / L) * 1.06;
      positions[a * 2] -= (deltaH / 3) * nx;
      positions[a * 2 + 1] -= (deltaH / 3) * ny;
      positions[b * 2] -= (deltaH / 3) * nx;
      positions[b * 2 + 1] -= (deltaH / 3) * ny;
      positions[c * 2] += ((2 * deltaH) / 3) * nx;
      positions[c * 2 + 1] += ((2 * deltaH) / 3) * ny;
    }
    if (fixed === 0) break;
  }
}
const _emptyCreaturePos = new Float32Array(0);

interface CreaturePoolSlot {
  gpuBonesFull: GpuBoneTransform2D[];
  gpuBonesSlices: Map<number, GpuBoneTransform2D[]>;
  positionsBuf: Float32Array;
  positionsViews: Map<number, Float32Array>;
  bbox: { minX: number; minY: number; maxX: number; maxY: number };
  headAnchor: Vec2;
  eyeAnchors: { left: Vec2; right: Vec2 };
  result: EvaluatedUniversalCreatureResult;
}

function createCreaturePoolSlot(): CreaturePoolSlot {
  const gpuBonesFull: GpuBoneTransform2D[] = new Array(CREATURE_MAX_BONES);
  for (let i = 0; i < CREATURE_MAX_BONES; i++) {
    gpuBonesFull[i] = {
      m00: 1,
      m01: 0,
      tx: 0,
      m10: 0,
      m11: 1,
      ty: 0,
      rotRad: 0,
      unwrappedRotRad: 0,
      sx: 1,
      sy: 1,
    };
  }
  const bbox = { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  const headAnchor = { x: 0, y: 0 };
  const eyeAnchors = { left: { x: 0, y: 0 }, right: { x: 0, y: 0 } };
  const slot: CreaturePoolSlot = {
    gpuBonesFull,
    gpuBonesSlices: new Map<number, GpuBoneTransform2D[]>([[CREATURE_MAX_BONES, gpuBonesFull]]),
    positionsBuf: new Float32Array(2048),
    positionsViews: new Map(),
    bbox,
    headAnchor,
    eyeAnchors,
    result: {
      positions: _emptyCreaturePos,
      gpuBones: gpuBonesFull,
      bbox,
      screenBbox: bbox,
      headAnchor,
      eyeAnchors,
      invertedTriangles: 0,
      maxBoneAngleDeg: 0,
    },
  };
  return slot;
}

const _creaturePool: CreaturePoolSlot[] = Array.from({ length: CREATURE_POOL_SIZE }, () =>
  createCreaturePoolSlot()
);

function solveCreatureGroundLegIKScratch(
  bones: RestBoneSpec[],
  boneCount: number,
  bx: number,
  by: number,
  bw: number,
  bh: number,
  restCenterX: number,
  restGroundY: number,
  scaleX: number,
  scaleY: number,
  yawSquashX: number,
  rootDx: number,
  rootDy: number,
  amp: number,
  uIdx: number,
  lIdx: number,
  pawIdx: number,
  parentRotEst: number,
  phase: number,
  strideFrac: number,
  liftFrac: number,
  bendSign: 1 | -1
): void {
  const bU = bones[uIdx];
  const bL = bones[lIdx];
  if (!bU || !bL) return;
  const ux0 = (bU.end.x - bU.start.x) * bw * scaleX * yawSquashX;
  const uy0 = (bU.end.y - bU.start.y) * bh * scaleY;
  const lx0 = (bL.end.x - bL.start.x) * bw * scaleX * yawSquashX;
  const ly0 = (bL.end.y - bL.start.y) * bh * scaleY;
  const L1 = Math.max(4, Math.hypot(ux0, uy0));
  const L2 = Math.max(4, Math.hypot(lx0, ly0));
  const restAng1 = Math.hypot(ux0, uy0) > 1e-5 ? Math.atan2(uy0, ux0) : Math.PI * 0.5;
  const restAng2 = Math.hypot(lx0, ly0) > 1e-5 ? Math.atan2(ly0, lx0) : restAng1;

  const hipRestWx = bx + bU.start.x * bw;
  const hipRestWy = by + bU.start.y * bh;
  const liveHipX = restCenterX + (hipRestWx - restCenterX) * scaleX * yawSquashX + rootDx;
  const liveHipY = restGroundY + (hipRestWy - restGroundY) * scaleY + rootDy;

  const ankRestWx = bx + bL.end.x * bw;
  const ankRestWy = by + bL.end.y * bh;
  const groundAnkleY = restGroundY + (ankRestWy - restGroundY) * scaleY;
  const baseAnkleX = restCenterX + (ankRestWx - restCenterX) * scaleX * yawSquashX + rootDx;

  const cyc = (((phase / (Math.PI * 2)) % 1) + 1) % 1;
  let stride = 0;
  let lift = 0;
  if (cyc < 0.52) {
    const uSt = cyc / 0.52;
    stride = 1 - 2 * uSt;
    lift = 0;
  } else {
    const uSw = (cyc - 0.52) / 0.48;
    stride = -1 + 2 * (uSw * uSw * (3 - 2 * uSw));
    lift = Math.sin(uSw * Math.PI);
  }

  const totalLen = L1 + L2;
  const targetX = baseAnkleX + stride * totalLen * strideFrac * amp;
  const targetY = groundAnkleY - lift * totalLen * liftFrac * amp;

  const dx = targetX - liveHipX;
  const dy = targetY - liveHipY;
  const rawD = Math.hypot(dx, dy);
  const maxD = totalLen * 0.992;
  const minD = Math.min(maxD, Math.max(Math.abs(L1 - L2) + 2, totalLen * 0.68));
  const d = rawD > 1e-5 ? Math.max(minD, Math.min(maxD, rawD)) : minD;

  const baseAng = rawD > 1e-5 ? Math.atan2(dy, dx) : restAng1;
  const cosA = Math.max(-1, Math.min(1, (L1 * L1 + d * d - L2 * L2) / Math.max(1e-6, 2 * L1 * d)));
  const upAng = baseAng + bendSign * Math.acos(cosA);
  const midX = liveHipX + Math.cos(upAng) * L1;
  const midY = liveHipY + Math.sin(upAng) * L1;
  const endX = liveHipX + Math.cos(baseAng) * d;
  const endY = liveHipY + Math.sin(baseAng) * d;
  const loAng = Math.hypot(endX - midX, endY - midY) > 1e-6 ? Math.atan2(endY - midY, endX - midX) : upAng;

  const rawD1 = unwrapAngleNear(upAng - restAng1, parentRotEst) - parentRotEst;
  const d1 = Math.max(-0.36, Math.min(0.36, rawD1));
  const rawD2 = unwrapAngleNear(loAng - restAng2, parentRotEst + d1) - (parentRotEst + d1);
  const d2 = Math.max(-0.40, Math.min(0.40, rawD2));
  _localRotScratch[uIdx] = d1;
  _localRotScratch[lIdx] = d2;
  if (pawIdx >= 0 && pawIdx < boneCount) {
    if (lift < 0.05) {
      _localRotScratch[pawIdx] = Math.max(-0.32, Math.min(0.32, -(parentRotEst + d1 + d2) * 0.85));
    } else {
      _localRotScratch[pawIdx] = (bendSign > 0 ? -0.18 : 0.18) * lift * amp;
    }
  }
}

export function evaluateUniversalCreatureMesh(
  mesh: ConformingSkinnedMesh,
  bounds: { x: number; y: number; w: number; h: number },
  pose: UniversalCreaturePoseInput,
  skipCpuVertices = false,
  reusablePositions?: Float32Array
): EvaluatedUniversalCreatureResult {
  const slot = _creaturePool[_creaturePoolCursor];
  _creaturePoolCursor = (_creaturePoolCursor + 1) & (CREATURE_POOL_SIZE - 1);

  const bones = mesh.bones;
  const boneCount = Math.min(CREATURE_MAX_BONES, bones.length);
  const cls: UniversalCreatureClass = mesh.creatureClass ?? 'quadruped';
  const t = Number.isFinite(pose.timeSec) ? pose.timeSec : 0;
  const amp = Math.max(0.25, Math.min(1.35, pose.intensity ?? 1.0));
  const action = pose.action;
  const bx = Number.isFinite(bounds.x) ? bounds.x : 0;
  const by = Number.isFinite(bounds.y) ? bounds.y : 0;
  const bw = Number.isFinite(bounds.w) && bounds.w > 0 ? bounds.w : 1;
  const bh = Number.isFinite(bounds.h) && bounds.h > 0 ? bounds.h : 1;

  _localRotScratch.fill(0, 0, Math.max(24, boneCount));
  let rootDx = (Number.isFinite(pose.hipShiftX) ? pose.hipShiftX! : 0) * bw;
  let rootDy = -(Number.isFinite(pose.hipLiftY) ? pose.hipLiftY! : 0) * bh;
  let scaleX = 1;
  let scaleY = 1;

  const breathe = Math.sin(t * 2.4) * 0.018 * amp;
  if (action === 'sleep-breathe') {
    scaleX = 1 + Math.sin(t * 1.4) * 0.025;
    scaleY = 1 - Math.sin(t * 1.4) * 0.025;
    rootDy += bh * 0.05;
  } else if (action === 'startle-jump') {
    const hop = Math.abs(Math.sin(t * 5.2));
    rootDy += -bh * 0.14 * hop * amp;
    scaleY = 1 + 0.06 * hop;
    scaleX = 1 - 0.04 * hop;
  } else if (action === 'laugh-joy') {
    const bounce = Math.abs(Math.sin(t * 7.5));
    rootDy += -bh * 0.045 * bounce * amp;
    scaleY = 1 + 0.03 * bounce;
    scaleX = 1 - 0.02 * bounce;
  } else if (action === 'roar-angry') {
    const pulse = 0.5 + 0.5 * Math.sin(t * 6.0);
    scaleX = 1 + 0.04 * pulse;
    scaleY = 1 + 0.03 * pulse;
    rootDy += -bh * 0.02 * pulse;
  } else if (action === 'fall-comedic') {
    _localRotScratch[0] = Math.sin(t * 3.5) * 0.28 * amp;
    rootDy += bh * 0.04 * Math.abs(Math.sin(t * 3.5));
  } else {
    scaleX = 1 - breathe;
    scaleY = 1 + breathe;
  }

  const restCenterX = bx + bw * 0.5;
  const restGroundY = by + bh;
  const yawRad = ((pose.yawDeg ?? 0) * Math.PI) / 180;
  const yawSquashX = 0.74 + 0.26 * Math.abs(Math.cos(yawRad));

  if (cls === 'quadruped' && boneCount >= 19) {
    const speed =
      action === 'gallop' || action === 'sprint'
        ? 9.6
        : action === 'trot'
          ? 7.2
          : action === 'sneak-tiptoe'
            ? 3.6
            : action === 'walk-natural'
              ? 5.2
              : 2.2;
    const p = t * speed;
    const isMoving =
      action === 'walk-natural' || action === 'trot' || action === 'gallop' || action === 'sprint' || action === 'sneak-tiptoe';

    if (action === 'sit-rest') {
      _localRotScratch[0] = -0.18 * amp;
      _localRotScratch[1] = 0.14 * amp;
      _localRotScratch[2] = 0.12 * amp;
      _localRotScratch[4] = -0.10 * amp + Math.sin(t * 2.2) * 0.05;
      _localRotScratch[11] = 0.36 * amp;
      _localRotScratch[12] = -0.42 * amp;
      _localRotScratch[14] = 0.32 * amp;
      _localRotScratch[15] = -0.38 * amp;
      _localRotScratch[17] = Math.sin(t * 3.2) * 0.18 * amp;
      _localRotScratch[18] = Math.sin(t * 3.2 - 0.8) * 0.22 * amp;
      rootDy += bh * 0.06;
    } else if (action === 'pounce-leap') {
      const cyc = (t * 2.2) % (Math.PI * 2);
      const leap = Math.max(0, Math.sin(cyc));
      const crouch = Math.max(0, -Math.sin(cyc));
      rootDy += (-bh * 0.14 * leap + bh * 0.06 * crouch) * amp;
      _localRotScratch[0] = (-0.22 * leap + 0.14 * crouch) * amp;
      _localRotScratch[5] = (-0.34 * leap + 0.18 * crouch) * amp;
      _localRotScratch[8] = (-0.30 * leap + 0.16 * crouch) * amp;
      _localRotScratch[11] = (0.34 * leap - 0.22 * crouch) * amp;
      _localRotScratch[14] = (0.30 * leap - 0.20 * crouch) * amp;
      _localRotScratch[17] = Math.sin(t * 6.0) * 0.22 * amp;
      _localRotScratch[18] = Math.sin(t * 6.0 - 0.65) * 0.25 * amp;
    } else if (isMoving) {
      const isGallop = action === 'gallop' || action === 'sprint';
      const isTrot = action === 'trot';
      const strideFrac = isGallop ? 0.30 : action === 'sneak-tiptoe' ? 0.16 : 0.23;
      const liftFrac = isGallop ? 0.24 : action === 'sneak-tiptoe' ? 0.20 : 0.18;

      rootDy += -Math.abs(Math.sin(p)) * bh * (isGallop ? 0.042 : 0.018) * amp;
      rootDx += Math.cos(p) * bw * 0.012 * amp;
      _localRotScratch[0] = Math.sin(p) * 0.048 * amp;
      _localRotScratch[1] = Math.sin(p - 0.45) * 0.055 * amp;
      _localRotScratch[2] = Math.sin(p - 0.90) * 0.045 * amp;
      _localRotScratch[3] = Math.sin(p - 1.25) * 0.048 * amp;
      _localRotScratch[4] = (pose.headTiltRad ?? 0) * 0.5 + Math.sin(p - 1.55) * 0.04;
      _localRotScratch[17] = Math.sin(p - 0.65) * 0.19 * amp;
      _localRotScratch[18] = Math.sin(p - 1.35) * 0.25 * amp;

      const pelvisRotEst = _localRotScratch[0];
      const chestRotEst = _localRotScratch[0] + _localRotScratch[1] + _localRotScratch[2];
      const pFL = p;
      const pFR = isGallop ? p + 0.45 : p + Math.PI;
      const pBL = isGallop ? p + Math.PI : isTrot ? p + Math.PI : p + Math.PI * 0.5;
      const pBR = isGallop ? p + Math.PI + 0.45 : isTrot ? p : p + Math.PI * 1.5;

      const headRight = bones[4].end.x >= bones[0].start.x;
      const frontBend: 1 | -1 = headRight ? 1 : -1;
      const backBend: 1 | -1 = headRight ? -1 : 1;
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 5, 6, 7, chestRotEst, pFL, strideFrac, liftFrac, frontBend);
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 8, 9, 10, chestRotEst, pFR, strideFrac, liftFrac, frontBend);
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 11, 12, 13, pelvisRotEst, pBL, strideFrac, liftFrac, backBend);
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 14, 15, 16, pelvisRotEst, pBR, strideFrac, liftFrac, backBend);
    } else {
      _localRotScratch[1] = Math.sin(t * 2.4 - 0.4) * 0.03 * amp;
      _localRotScratch[3] = Math.sin(t * 3.0) * 0.06 * amp;
      _localRotScratch[4] = (action === 'roar-angry' ? -0.18 : Math.sin(t * 4.2) * 0.07) * amp;
      _localRotScratch[17] = Math.sin(t * 3.5) * 0.18 * amp;
      _localRotScratch[18] = Math.sin(t * 3.5 - 0.9) * 0.24 * amp;
      if (action === 'wave-greet' || action === 'hand-over-prop') {
        _localRotScratch[5] = -0.36 * amp;
        _localRotScratch[6] = Math.sin(t * 8.0) * 0.22 * amp;
      }
    }
  } else if (cls === 'avian_winged' && boneCount >= 16) {
    const isFlying = action === 'fly-flap' || action === 'soar-glide' || action === 'dive' || action === 'sprint';
    const flapFreq = action === 'dive' ? 2.5 : action === 'soar-glide' ? 1.8 : 7.8;
    const flapAmp = action === 'soar-glide' ? 0.12 : action === 'dive' ? 0.18 : isFlying ? 0.42 : 0.12;
    const ph = t * flapFreq;
    const wingDown = Math.sin(ph);
    const wingFold = Math.cos(ph);

    _localRotScratch[4] = -wingDown * flapAmp * amp;
    _localRotScratch[5] = -wingFold * flapAmp * 0.55 * amp;
    _localRotScratch[6] = -Math.sin(ph - 0.8) * flapAmp * 0.45 * amp;
    _localRotScratch[7] = wingDown * flapAmp * amp;
    _localRotScratch[8] = wingFold * flapAmp * 0.55 * amp;
    _localRotScratch[9] = Math.sin(ph - 0.8) * flapAmp * 0.45 * amp;
    _localRotScratch[14] = Math.sin(ph - 0.5) * 0.10 * amp;
    _localRotScratch[15] = Math.sin(ph - 1.0) * 0.14 * amp;
    _localRotScratch[2] = Math.sin(t * 3.4 - 0.3) * 0.05 * amp;
    _localRotScratch[3] = Math.sin(t * 3.4) * 0.08 * amp + (pose.headTiltRad ?? 0) * 0.4;
    if (isFlying) {
      rootDy += -bh * (0.08 + 0.045 * Math.cos(ph)) * amp;
      if (action === 'dive') _localRotScratch[0] = 0.24 * amp;
      _localRotScratch[10] = 0.18 * amp;
      _localRotScratch[11] = -0.22 * amp;
      _localRotScratch[12] = 0.18 * amp;
      _localRotScratch[13] = -0.22 * amp;
    } else if (action === 'walk-natural' || action === 'sneak-tiptoe') {
      const hp = t * (action === 'sneak-tiptoe' ? 4.2 : 6.2);
      rootDy += -Math.abs(Math.sin(hp)) * bh * 0.028 * amp;
      rootDx += Math.sin(hp) * bw * 0.012 * amp;
      _localRotScratch[0] = Math.sin(hp) * 0.04 * amp;
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 10, 11, -1, _localRotScratch[0], hp, 0.22, 0.22, -1);
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 12, 13, -1, _localRotScratch[0], hp + Math.PI, 0.22, 0.22, 1);
    }
  } else if (cls === 'aquatic_fish' && boneCount >= 11) {
    const freq = action === 'sprint' || action === 'dive' ? 9.5 : 5.4;
    const sAmp = action === 'sleep-breathe' ? 0.05 : 0.16 * amp;
    _localRotScratch[0] = Math.sin(t * freq) * sAmp * 0.35;
    _localRotScratch[1] = Math.sin(t * freq - 0.55) * sAmp * 0.65;
    _localRotScratch[2] = Math.sin(t * freq - 1.15) * sAmp * 0.95;
    _localRotScratch[3] = Math.sin(t * freq - 1.75) * sAmp * 1.25;
    _localRotScratch[4] = Math.sin(t * freq - 2.35) * sAmp * 1.45;
    _localRotScratch[5] = Math.sin(t * freq - 2.95) * sAmp * 1.55;
    _localRotScratch[6] = Math.sin(t * freq + 0.4) * 0.22 * amp;
    _localRotScratch[7] = -Math.sin(t * freq + 0.4) * 0.22 * amp;
    _localRotScratch[10] = (pose.mouthOpen ?? 0) * 0.20;
    rootDy += Math.sin(t * 2.1) * bh * 0.035 * amp;
  } else if (cls === 'serpentine_tentacle' && boneCount >= 8) {
    const freq = action === 'sprint' ? 8.5 : action === 'pounce-leap' ? 6.5 : 4.8;
    const sAmp = action === 'sleep-breathe' ? 0.05 : 0.14 * amp;
    for (let i = 0; i < boneCount; i++) {
      const taper = 0.45 + (i / boneCount) * 0.75;
      _localRotScratch[i] = Math.sin(t * freq - i * 0.52) * sAmp * taper;
    }
    if (action === 'roar-angry' || action === 'pounce-leap') {
      _localRotScratch[0] -= 0.18 * amp;
      _localRotScratch[1] -= 0.14 * amp;
    }
  } else if (cls === 'biped_tailed' && boneCount >= 24) {
    const isMoving = action === 'walk-natural' || action === 'sprint' || action === 'sneak-tiptoe';
    const freq = action === 'sprint' ? 8.4 : action === 'sneak-tiptoe' ? 3.8 : 5.2;
    const p = t * freq;
    if (isMoving) {
      const st = action === 'sprint' ? 0.28 : 0.22;
      const lf = action === 'sprint' ? 0.24 : 0.19;
      rootDy += -Math.abs(Math.sin(p)) * bh * 0.026 * amp;
      rootDx += Math.sin(p) * bw * 0.015 * amp;
      _localRotScratch[0] = Math.sin(p) * 0.045 * amp;
      _localRotScratch[11] = Math.sin(p - 0.35) * 0.04 * amp;
      _localRotScratch[1] = Math.sin(p - 0.70) * 0.045 * amp;
      _localRotScratch[2] = Math.sin(p - 0.95) * 0.055 * amp;
      _localRotScratch[21] = -Math.sin(p - 0.38) * 0.14 * amp;
      _localRotScratch[22] = -Math.sin(p - 0.76) * 0.18 * amp;
      _localRotScratch[23] = -Math.sin(p - 1.14) * 0.22 * amp;

      const headRight = bones[2].end.x >= bones[0].start.x;
      const kneeBend: 1 | -1 = headRight ? -1 : 1;
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 7, 8, 17, _localRotScratch[0], p, st, lf, kneeBend);
      solveCreatureGroundLegIKScratch(bones, boneCount, bx, by, bw, bh, restCenterX, restGroundY, scaleX, scaleY, yawSquashX, rootDx, rootDy, amp, 9, 10, 19, _localRotScratch[0], p + Math.PI, st, lf, kneeBend);
    } else if (action === 'roar-angry') {
      _localRotScratch[1] = -0.14 * amp;
      _localRotScratch[2] = -0.22 * amp + Math.sin(t * 14.0) * 0.04;
      _localRotScratch[21] = 0.16 * amp;
      _localRotScratch[22] = Math.sin(t * 6.0 - 0.38) * 0.18 * amp;
      _localRotScratch[23] = Math.sin(t * 6.0 - 0.76) * 0.20 * amp;
    } else if (action === 'hand-over-prop' || action === 'wave-greet') {
      _localRotScratch[3] = -0.34 * amp;
      _localRotScratch[4] = Math.sin(t * 6.5) * 0.20 * amp;
      _localRotScratch[21] = Math.sin(t * 2.8) * 0.12 * amp;
      _localRotScratch[22] = Math.sin(t * 2.8 - 0.38) * 0.16 * amp;
      _localRotScratch[23] = Math.sin(t * 2.8 - 0.76) * 0.18 * amp;
    } else {
      _localRotScratch[21] = Math.sin(t * 2.6) * 0.12 * amp;
      _localRotScratch[22] = Math.sin(t * 2.6 - 0.38) * 0.15 * amp;
      _localRotScratch[23] = Math.sin(t * 2.6 - 0.76) * 0.18 * amp;
    }
  } else if (cls === 'amorphous_vehicle' && boneCount >= 9) {
    const isRigidMech = Boolean(mesh.isRigidMechanical);
    if (action === 'roll-drive' || action === 'sprint' || action === 'walk-natural') {
      const freq = action === 'sprint' ? 12.0 : 7.5;
      rootDy += Math.sin(t * freq * 2) * bh * 0.018 * amp;
      scaleY = Math.max(
        CREATURE_SQUASH_MIN,
        Math.min(CREATURE_SQUASH_MAX, scaleY * (1 + Math.sin(t * freq * 2) * 0.028 * amp))
      );
      scaleX = isRigidMech ? 1.0 : Math.pow(scaleY, -0.75);
      _localRotScratch[0] = Math.sin(t * 2.6) * 0.045 * amp;
      _localRotScratch[1] = Math.sin(t * 4.2 - 0.4) * 0.055 * amp;
      _localRotScratch[2] = Math.sin(t * 5.2) * 0.14 * amp;
      _localRotScratch[3] = Math.sin(t * 5.2 - 0.6) * 0.12 * amp;
      _localRotScratch[4] = Math.sin(t * 5.2 - 1.2) * 0.14 * amp;
      _localRotScratch[7] = Math.sin(t * freq * 1.4) * 0.24 * amp;
      _localRotScratch[8] = Math.cos(t * freq * 1.4) * 0.24 * amp;
    } else {
      scaleY = Math.max(CREATURE_SQUASH_MIN, Math.min(CREATURE_SQUASH_MAX, scaleY));
      scaleX = isRigidMech ? 1.0 : Math.pow(scaleY, -0.75);
      _localRotScratch[1] = Math.sin(t * 3.0) * 0.07 * amp;
      _localRotScratch[2] = Math.sin(t * 3.8) * 0.16 * amp;
      _localRotScratch[3] = Math.sin(t * 3.8 - 0.6) * 0.14 * amp;
      _localRotScratch[4] = Math.sin(t * 3.8 - 1.2) * 0.16 * amp;
    }
  }

  scaleY = Math.max(CREATURE_SQUASH_MIN, Math.min(CREATURE_SQUASH_MAX, scaleY));
  if (mesh.isRigidMechanical) {
    scaleX = 1.0;
    scaleY = 1.0;
  }

  let gpuBones = slot.gpuBonesSlices.get(boneCount);
  if (!gpuBones) {
    gpuBones = slot.gpuBonesFull.slice(0, boneCount);
    slot.gpuBonesSlices.set(boneCount, gpuBones);
  }

  const polarSx = scaleX * yawSquashX;
  const polarSy = scaleY;
  let maxBoneAngleDeg = 0;

  // Resolve topological parent evaluation even if parent index > child index (e.g. biped_tailed 1->11, 2->12!)
  _evalResolvedScratch.fill(0, 0, boneCount);
  const resolved = _evalResolvedScratch;
  const evalFkBone = (i: number, depth: number): void => {
    if (resolved[i]) return;
    resolved[i] = 1;
    const bn = bones[i];
    const lx = bn.start.x * bw;
    const ly = bn.start.y * bh;
    const rx = bx + lx;
    const ry = by + ly;
    const pIdx = bn.parent;
    const lRot = Math.max(-0.58, Math.min(0.58, _localRotScratch[i]));
    const deg = Math.abs((lRot * 180) / Math.PI);
    if (deg > maxBoneAngleDeg) maxBoneAngleDeg = deg;

    if (pIdx < 0 || pIdx >= boneCount || pIdx === i || depth > boneCount) {
      _worldPivotXScratch[i] = restCenterX + (rx - restCenterX) * polarSx + rootDx;
      _worldPivotYScratch[i] = restGroundY + (ry - restGroundY) * polarSy + rootDy;
      _worldRotScratch[i] = lRot;
    } else {
      if (!resolved[pIdx]) evalFkBone(pIdx, depth + 1);
      const prx = bx + bones[pIdx].start.x * bw;
      const pry = by + bones[pIdx].start.y * bh;
      const dx = (rx - prx) * polarSx;
      const dy = (ry - pry) * polarSy;
      const pRot = _worldRotScratch[pIdx];
      const c = Math.cos(pRot);
      const s = Math.sin(pRot);
      _worldPivotXScratch[i] = _worldPivotXScratch[pIdx] + dx * c - dy * s;
      _worldPivotYScratch[i] = _worldPivotYScratch[pIdx] + dx * s + dy * c;
      _worldRotScratch[i] = pRot + lRot; // Strictly unwrapped cumulative so(2) angle!
    }

    const r = _worldRotScratch[i];
    const cosR = Math.cos(r);
    const sinR = Math.sin(r);
    const m00 = cosR * polarSx;
    const m01 = -sinR * polarSy;
    const m10 = sinR * polarSx;
    const m11 = cosR * polarSy;
    const tx = (_worldPivotXScratch[i] - bx) - (m00 * lx + m01 * ly);
    const ty = (_worldPivotYScratch[i] - by) - (m10 * lx + m11 * ly);
    const gb = gpuBones[i];
    gb.m00 = m00;
    gb.m01 = m01;
    gb.tx = tx;
    gb.m10 = m10;
    gb.m11 = m11;
    gb.ty = ty;
    gb.rotRad = r;
    gb.unwrappedRotRad = r;
    gb.sx = polarSx;
    gb.sy = polarSy;
  };

  for (let i = 0; i < boneCount; i++) {
    evalFkBone(i, 0);
  }

  // Compute exact live bounding box from active bone starts/ends + rest corners + mirror/IK overrides!
  const facingLeft = Boolean(pose.facingLeft);
  const explicitMirrorAxis =
    pose.mirrorAxisX !== undefined && pose.mirrorAxisX !== null ? pose.mirrorAxisX : null;
  const defaultMirrorAxisA = bx + bw * 0.5 + (pose.hipShiftX ?? 0) * bw;
  const defaultMirrorAxisB =
    bx + (bones[0]?.start.x ?? 0.5) * bw + (pose.hipShiftX ?? 0) * bw;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  const includeWorldPtInBbox = (rawX: number, rawY: number) => {
    if (rawY < minY) minY = rawY;
    if (rawY > maxY) maxY = rawY;
    if (!facingLeft) {
      if (rawX < minX) minX = rawX;
      if (rawX > maxX) maxX = rawX;
    } else if (explicitMirrorAxis !== null) {
      const mx = 2 * explicitMirrorAxis - rawX;
      if (mx < minX) minX = mx;
      if (mx > maxX) maxX = mx;
    } else {
      // Encompass both unmirrored and mirrored around center/pelvis so caller's pelvisX mirror NEVER clips!
      const mxA = 2 * defaultMirrorAxisA - rawX;
      const mxB = 2 * defaultMirrorAxisB - rawX;
      const lo = Math.min(rawX, mxA, mxB);
      const hi = Math.max(rawX, mxA, mxB);
      if (lo < minX) minX = lo;
      if (hi > maxX) maxX = hi;
    }
  };

  const templateHeadBoneIdx = getCreatureHeadBoneIdx(cls);
  const headIdx = Math.min(
    Math.max(0, boneCount - 1),
    Math.max(0, mesh.headBoneIdx ?? templateHeadBoneIdx)
  );

  // Evaluate CoR-skinned CPU vertices via SSoT evaluatePolarCoRPoint2D (0.000000 px w0=0.998 & squash/yaw parity!)
  const vCount = mesh.vertexCount;
  let positions: Float32Array;
  if (reusablePositions && reusablePositions.length >= vCount * 2) {
    positions = reusablePositions;
  } else if (skipCpuVertices) {
    positions = _emptyCreaturePos;
  } else {
    const needLen = vCount * 2;
    if (slot.positionsBuf.length < needLen) {
      slot.positionsBuf = new Float32Array(needLen);
      slot.positionsViews.clear();
    }
    let view = slot.positionsViews.get(needLen);
    if (!view) {
      view = slot.positionsBuf.length === needLen ? slot.positionsBuf : slot.positionsBuf.subarray(0, needLen);
      slot.positionsViews.set(needLen, view);
    }
    positions = view;
  }

  let invertedTriangles = 0;
  if (!skipCpuVertices) {
    const restUV = mesh.restUV;
    const bIdx = mesh.boneIndices;
    const bWt = mesh.boneWeights;
    const corUV = mesh.corUV;
    const hasCor = Boolean(corUV && corUV.length >= vCount * 2);

    for (let v = 0; v < vCount; v++) {
      const restPxX = restUV[v * 2] * bw;
      const restPxY = restUV[v * 2 + 1] * bh;
      const o4 = v * 4;
      const validCor = hasCor && corUV![v * 2] >= -0.5;
      const corPxX = validCor ? corUV![v * 2] * bw : 0;
      const corPxY = validCor ? corUV![v * 2 + 1] * bh : 0;

      evaluatePolarCoRPoint2D(
        restPxX,
        restPxY,
        corPxX,
        corPxY,
        validCor,
        gpuBones,
        bIdx[o4],
        bIdx[o4 + 1],
        bIdx[o4 + 2],
        bIdx[o4 + 3],
        bWt[o4],
        bWt[o4 + 1],
        bWt[o4 + 2],
        bWt[o4 + 3],
        _creatureCorScratch
      );

      const px = bx + _creatureCorScratch.x;
      const py = by + _creatureCorScratch.y;
      positions[v * 2] = px;
      positions[v * 2 + 1] = py;
      includeWorldPtInBbox(px, py);
    }

    const tris = mesh.triangles;
    untangleCreatureInvertedTrianglesZeroGC(
      mesh,
      vCount,
      restUV,
      bWt,
      tris,
      positions,
      bw,
      bh,
      mesh.isZeroAreaSlit
    );
    for (let v = 0; v < vCount; v++) {
      includeWorldPtInBbox(positions[v * 2], positions[v * 2 + 1]);
    }
    for (let i = 0; i < tris.length; i += 3) {
      if (mesh.isZeroAreaSlit && mesh.isZeroAreaSlit[i / 3] === 1) continue;
      const a = tris[i];
      const b = tris[i + 1];
      const c = tris[i + 2];
      const rArea =
        (restUV[b * 2] - restUV[a * 2]) * (restUV[c * 2 + 1] - restUV[a * 2 + 1]) -
        (restUV[b * 2 + 1] - restUV[a * 2 + 1]) * (restUV[c * 2] - restUV[a * 2]);
      const dArea =
        (positions[b * 2] - positions[a * 2]) * (positions[c * 2 + 1] - positions[a * 2 + 1]) -
        (positions[b * 2 + 1] - positions[a * 2 + 1]) * (positions[c * 2] - positions[a * 2]);
      if (rArea * dArea < -1e-6) invertedTriangles++;
    }
  } else {
    // Exact GPU-skinned live bounding box from all transformed bones, rest corners & IK overrides (0 px clipping!)
    const transformByBone = (bi: number, lx: number, ly: number) => {
      const gb = gpuBones[bi];
      if (!gb) return;
      includeWorldPtInBbox(bx + gb.m00 * lx + gb.m01 * ly + gb.tx, by + gb.m10 * lx + gb.m11 * ly + gb.ty);
    };

    if (boneCount > 0) {
      transformByBone(0, 0, 0);
      transformByBone(0, bw, 0);
      transformByBone(0, 0, bh);
      transformByBone(0, bw, bh);
      if (headIdx !== 0) {
        transformByBone(headIdx, 0, 0);
        transformByBone(headIdx, bw, 0);
        transformByBone(headIdx, 0, bh);
        transformByBone(headIdx, bw, bh);
      }
    }
    for (let i = 0; i < boneCount; i++) {
      const bn = bones[i];
      transformByBone(i, bn.start.x * bw, bn.start.y * bh);
      transformByBone(i, bn.end.x * bw, bn.end.y * bh);
    }
  }

  // Also encompass any explicit interactive IK pin overrides if supplied
  const ikOv = pose.ikOverrides;
  if (ikOv) {
    if (ikOv.handLeft) includeWorldPtInBbox(ikOv.handLeft.x, ikOv.handLeft.y);
    if (ikOv.handRight) includeWorldPtInBbox(ikOv.handRight.x, ikOv.handRight.y);
    if (ikOv.footLeft) includeWorldPtInBbox(ikOv.footLeft.x, ikOv.footLeft.y);
    if (ikOv.footRight) includeWorldPtInBbox(ikOv.footRight.x, ikOv.footRight.y);
    if (ikOv.headOffset) {
      includeWorldPtInBbox(
        restCenterX + ikOv.headOffset.x,
        by + bh * 0.25 + ikOv.headOffset.y
      );
    }
  }

  if (skipCpuVertices) {
    const padX = Math.max(20, bw * 0.24);
    const padY = Math.max(20, bh * 0.22);
    minX -= padX;
    maxX += padX;
    minY -= padY;
    maxY += padY;
  }

  const hb = gpuBones[headIdx];
  const headRest = bones[headIdx];
  const hlx = headRest ? headRest.end.x * bw : bw * 0.5;
  const hly = headRest ? headRest.end.y * bh : bh * 0.25;
  slot.headAnchor.x = hb ? bx + (hb.m00 * hlx + hb.m01 * hly + hb.tx) : bx + bw * 0.5;
  slot.headAnchor.y = hb ? by + (hb.m10 * hlx + hb.m11 * hly + hb.ty) : by + bh * 0.25;

  const restEyes = _creatureEyeRestAnchors.get(mesh);
  const elU = restEyes ? restEyes.left.x : headRest ? (headRest.start.x + headRest.end.x) * 0.5 - 0.035 : 0.465;
  const elV = restEyes ? restEyes.left.y : headRest ? (headRest.start.y + headRest.end.y) * 0.5 - 0.01 : 0.24;
  const erU = restEyes ? restEyes.right.x : headRest ? (headRest.start.x + headRest.end.x) * 0.5 + 0.035 : 0.535;
  const erV = restEyes ? restEyes.right.y : headRest ? (headRest.start.y + headRest.end.y) * 0.5 - 0.01 : 0.24;
  const elx = elU * bw;
  const ely = elV * bh;
  const erx = erU * bw;
  const ery = erV * bh;
  slot.eyeAnchors.left.x = hb ? bx + (hb.m00 * elx + hb.m01 * ely + hb.tx) : bx + elx;
  slot.eyeAnchors.left.y = hb ? by + (hb.m10 * elx + hb.m11 * ely + hb.ty) : by + ely;
  slot.eyeAnchors.right.x = hb ? bx + (hb.m00 * erx + hb.m01 * ery + hb.tx) : bx + erx;
  slot.eyeAnchors.right.y = hb ? by + (hb.m10 * erx + hb.m11 * ery + hb.ty) : by + ery;

  slot.bbox.minX = minX;
  slot.bbox.minY = minY;
  slot.bbox.maxX = maxX;
  slot.bbox.maxY = maxY;

  const res = slot.result;
  res.positions = positions;
  res.gpuBones = gpuBones;
  res.eyeAnchors = slot.eyeAnchors;
  res.invertedTriangles = invertedTriangles;
  res.maxBoneAngleDeg = maxBoneAngleDeg;
  return res;
}

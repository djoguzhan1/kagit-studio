import type { CustomSlitLine, UniversalCreatureClass } from '../engine/conformingMeshEngine';
import type {
  GestureOverlayId,
  ListenerReactionId,
  PersonalityTrait,
  StanceGaitId,
} from './film';

/**
 * INKTROPE V4 — Multi-View 360° 2.5D Character Master Rig Types.
 * Preserves 100% of the artist's original hand-drawn pixels across Front, 3/4, Side, and Back views,
 * calibrated to 0.0 px height alignment via 5 anatomical horizontal anchor lines.
 */

export type CharacterViewAngle = 'front' | 'threeQuarter' | 'side' | 'back';

export type ViewSourceKind =
  | 'original_drawing'
  | 'traced_drawing'
  | 'multi_pose_sheet'
  | 'ai_style_locked';

export interface ViewAnchors {
  /** 0..1 top of head / crown pixel */
  headTopV: number;
  /** 0..1 eye / upper-face calibration line */
  eyeLineV: number;
  /** 0..1 shoulder / upper-back calibration line */
  shoulderV: number;
  /** 0..1 waist / pelvis calibration line */
  hipV: number;
  /** 0..1 bottom sole / ground contact line */
  soleV: number;
  /** 0..1 horizontal center of mass */
  centerU: number;
  /** Normalized body span (soleV - headTopV) */
  heightFrac: number;
}

export interface RigViewSlot {
  angle: CharacterViewAngle;
  /** Transparent-background PNG data URL aligned to the Front view's 5-line anchors */
  dataUrl: string;
  /** Optional IndexedDB binary PNG Blob key for zero-JSON-bloat persistence */
  blobKey?: string | null;
  source: ViewSourceKind;
  anchors: ViewAnchors;
  width: number;
  height: number;
  createdAt: number;
  /** Optional turnaround reference scale ratio relative to canonical Front view */
  refScaleRatio?: number;
  /** Optional detected character facing sign (-1 left, 0 front/unknown, +1 right) */
  facingSign?: -1 | 0 | 1;
  /** Optional 2D facial landmark coordinates in normalized UV [u0, v0, ...] */
  faceLandmarks?: Float32Array;
}

export type FacePartRole =
  | 0 // SKIN_SHELL (incl. B_open_cavity upper_teeth above Gamma_split)
  | 1 // EYE_SOCKET_L (and eyes 0, 2 for N >= 3)
  | 2 // EYE_SOCKET_R (and eyes 1, 3 for N >= 3)
  | 3 // MOUTH_CAVITY (z < SKIN_SHELL; zero-area at rest for Mod A)
  | 4 // RIGID_ACCESSORY (hats, crowns, horns, glasses frames: headVertIdPlus1 = 0, cranialSquash = 1)
  | 5 // BACK_SHELL_HEAD (Level 2 V^- duplicate)
  | 6 // OVERLAY_BANGS (hair bangs crossing eyes/brows; blink = 0)
  | 7; // BROW_OVERLAY (isolated brow strokes above bangs; brow_* deltas only)

export type HeadRigidityMode = 'elastic' | 'semi_rigid' | 'rigid_plate';

export type EyeCapability =
  | 'standard_pair'
  | 'anime_multitone'
  | 'dot_ink'
  | 'led_visor'
  | 'glasses_clear'
  | 'cyclops'
  | 'multi_eye'
  | 'none';

export type MouthRealityMode =
  | 'A_closed_line'
  | 'B_open_cavity'
  | 'C_none_or_occluded'
  | 'D_custom_sheet';

export type MouthCapability =
  | MouthRealityMode
  | 'beak_hinge'
  | 'muzzle_jaw_hinge'
  | 'mech_jaw_plate'
  | 'visor_eq_vent'
  | 'delicate_cel_slit';

export interface FacialCapability {
  eyeCapability: EyeCapability;
  mouthCapability: MouthCapability;
  hasExplicitFace: boolean;
  eyeCount: number;
  allowSyntheticEyes: false;
  allowSyntheticMouth: false;
}

export interface EyeLandmarkSpec {
  id: number;
  centerUV: { x: number; y: number };
  radiusIso: number;
  ring8UV: Float32Array;
  blinkAxisRad: number;
  placement: 'frontal' | 'lateral_left' | 'lateral_right' | 'central';
  visualKind: 'organic_sclera' | 'dot_ink' | 'led_visor' | 'anime_multitone';
  maxGazeShiftUV: { du: number; dv: number };
  hasExistingBrow: boolean;
  hasExistingLidCrease: boolean;
}

export interface FacialArchetypeProfile {
  archetypeTag:
    | 'humanoid_cel'
    | 'anime_stylized'
    | 'robot_visor'
    | 'avian_beaked'
    | 'quadruped_snout'
    | 'transparent_lineart'
    | 'cyclops_single'
    | 'multi_eye'
    | 'faceless_organic'
    | 'faceless_vehicle';
  rigidityMode: HeadRigidityMode;
  cranialRigidity: number;
  isRigidMechanical: boolean;
  isTransparentLineart: boolean;
  isRobedHumanoid: boolean;
  capability: FacialCapability;
  eyes: EyeLandmarkSpec[];
  browLeftUV: Float32Array;
  browRightUV: Float32Array;
  mouthRealityMode: MouthRealityMode;
  mouthCenterUV: { x: number; y: number };
  mouthBoxUV: { cx: number; cy: number; invW: number; invH: number };
  visorBoxUV?: { cx: number; cy: number; halfW: number; halfH: number; cornerR: number } | null;
  eyewearType: 'none' | 'clear_glasses' | 'sunglasses';
  occluderKind: 'none' | 'beard' | 'scarf' | 'mask' | 'mustache';
  headBoneIdx: number;
  jawBoneIdx: number;
  headOpaqueRatio: number;
  grainSigma: number;
  stylePalette: {
    inkRgba: [number, number, number, number];
    cavityRgba: [number, number, number, number];
    tongueRgba: [number, number, number, number];
    teethRgba: [number, number, number, number];
    backHeadFillRgba: [number, number, number, number];
    inkWidthPx: number;
  };
}

export type CustomMouthKey = 'closed' | 'A' | 'E' | 'O' | 'U' | 'smile';
export type CustomEyeKey = 'neutral' | 'happy' | 'surprised' | 'angry';

export interface CustomFaceSprites {
  /** Default true = zero-effort Style-DNA automatic ink mouth & eyes */
  autoInkStyle: boolean;
  mouths?: Partial<Record<CustomMouthKey, string>>;
  eyes?: Partial<Record<CustomEyeKey, string>>;
  mouthBlobKeys?: Partial<Record<CustomMouthKey, string>>;
  eyeBlobKeys?: Partial<Record<CustomEyeKey, string>>;
}

export interface WeightStroke {
  /** Anatomical region id (0:head, 1:torso, 2:arm_l, 3:arm_r, 4:leg_l, 5:leg_r) */
  region: number;
  /** Normalized 0..1 UV stroke center */
  x: number;
  y: number;
  /** Normalized 0..1 brush radius */
  radius: number;
  /** Brush blend strength 0..1 */
  strength: number;
}

export interface RigidAccessoryClearance {
  hasGlasses: boolean;
  hasHat: boolean;
  crownHeightNorm: number;
  visorForwardOffsetNorm: number;
}

export interface CharacterPersonalityConfig {
  trait: PersonalityTrait;
  energyScale?: number;
  postureBiasRad?: number;
  blinkRateMul?: number;
}

export interface ActingTrackSpec {
  stance: StanceGaitId;
  gesture: GestureOverlayId;
  personality: PersonalityTrait;
  listenerReaction: ListenerReactionId;
  accessoryClearance?: RigidAccessoryClearance;
  gazeLockMode?: 'auto' | 'target-locked';
  allowDoubleBlink?: boolean;
}

export interface CharacterMasterRig {
  id: string;
  name: string;
  creatureClass: UniversalCreatureClass;
  /** Multi-angle 2.5D view bank (front is always canonical 0° anchor) */
  views: Partial<Record<CharacterViewAngle, RigViewSlot>>;
  /** Optional 5-second manual scissor slit lines to separate touching limbs */
  customSlitLines?: CustomSlitLine[];
  /** Optional 5-second dragged joint pin overrides in normalized UV (0..1) */
  jointOverrides?: Record<string, { x: number; y: number }>;
  /** Optional interactive weight/region paint strokes preserving Σw = 1 */
  weightStrokes?: Array<{ region: number; x: number; y: number; radius: number; strength: number }>;
  /** Optional artist-drawn mouth/eye sprite replacements */
  faceSprites?: CustomFaceSprites;
  /** Optional Faz 4B acting defaults and rigid accessory clearance */
  actingProfile?: {
    defaultPersonality?: PersonalityTrait;
    accessoryClearance?: RigidAccessoryClearance;
  };
  updatedAt: number;
}

export const VIEW_ANGLE_ORDER: CharacterViewAngle[] = ['front', 'side', 'back', 'threeQuarter'];

export function defaultViewAnchors(): ViewAnchors {
  return {
    headTopV: 0.08,
    eyeLineV: 0.19,
    shoulderV: 0.34,
    hipV: 0.62,
    soleV: 0.94,
    centerU: 0.5,
    heightFrac: 0.86,
  };
}

export function createMasterRigFromFront(
  frontDataUrl: string,
  creatureClass: UniversalCreatureClass = 'humanoid',
  name = 'Karakter',
  anchors: ViewAnchors = defaultViewAnchors(),
  width = 512,
  height = 512
): CharacterMasterRig {
  const now = Date.now();
  return {
    id: `rig-${now.toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
    name,
    creatureClass,
    views: {
      front: {
        angle: 'front',
        dataUrl: frontDataUrl,
        source: 'original_drawing',
        anchors,
        width,
        height,
        createdAt: now,
      },
    },
    faceSprites: { autoInkStyle: true },
    updatedAt: now,
  };
}

export function getAvailableRigAngles(rig?: CharacterMasterRig | null): CharacterViewAngle[] {
  if (!rig?.views) return ['front'];
  const list: CharacterViewAngle[] = [];
  for (const ang of VIEW_ANGLE_ORDER) {
    if (rig.views[ang]?.dataUrl || rig.views[ang]?.blobKey) list.push(ang);
  }
  return list.length > 0 ? list : ['front'];
}

export function countRigViews(rig?: CharacterMasterRig | null): number {
  if (!rig?.views) return 1;
  let n = 0;
  for (const ang of VIEW_ANGLE_ORDER) {
    if (rig.views[ang]?.dataUrl || rig.views[ang]?.blobKey) n++;
  }
  return Math.max(1, n);
}

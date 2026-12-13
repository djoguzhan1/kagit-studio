/**
 * 3D Rig & Cel Shader Pipeline Types & Contracts for Kagit Studio.
 *
 * Part of Phase 1 (Strangler Fig 3D Rig Migration).
 * Standardized against Disney / @hat_rigs parity requirements:
 * Zero-Template, 100% Quad deformation, DQS, 64 FACS, Buccal Pocket, Cel Ramp, Inverted Hull.
 */

export type SynthesisTier = 'fast_draft' | 'hero_3d';

export type ModelQualityTier = 'hero_90_99' | 'camouflaged_75_85' | 'proxy_fallback';

export interface RigDrawingInput {
  r2RawKey?: string;
  dataUrl?: string;
  width: number;
  height: number;
  hasAlpha: boolean;
  styleHint?: 'disney-cel' | 'editorial' | 'custom';
}

export interface RigPipelineConfig {
  tier: SynthesisTier;
  zeroTemplate: true;
  enforceQuadDeform: true;
  minCleftSeparationMm: number; // default: 3.0 mm
  maxBoneInfluencesPerVertex: number; // default: 4
  targetPolyCount: number; // draft: ~8000, hero: ~18000
  enableSkeletalThinStrokeProtection: boolean; // default: true
  enableBoundaryStitchedMouth: boolean; // default: true
}

export interface RigSubmitRequest {
  jobId: string;
  userId?: string;
  characterId?: string;
  clientTimestamp?: string;
  drawing?: RigDrawingInput;
  sourceImageUrl?: string;
  synthesisTier?: SynthesisTier;
  zeroTemplate?: boolean;
  enforceQuadDeform?: boolean;
  minCleftSeparationMm?: number;
  maxBoneInfluencesPerVertex?: number;
  targetPolyCount?: number;
  pipelineConfig?: RigPipelineConfig;
}

export interface RigSubmitResponse {
  jobId: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  tier: SynthesisTier;
  estimatedDurationSec: number;
  message?: string;
}

export interface MeshStats3D {
  totalQuads: number;
  totalTris: number;
  totalVertices: number;
  deformZoneQuadPercent: number; // >= 99.0, target 100.0
  cleftSeparationMm: number; // >= 3.0 mm
  isWatertight: boolean; // true
  hasBuccalPocket: boolean; // true
  buccalPocketDepthMm?: number; // 25.0 - 35.0 mm
}

export interface SkeletonBone3D {
  id: string;
  name: string;
  parentId: string | null;
  head: [number, number, number];
  tail: [number, number, number];
}

export type Bone3D = SkeletonBone3D;

export interface Skeleton3D {
  boneCount: number; // hero: ~84 bones
  has10Fingers: boolean; // true
  fingerBoneCount: number; // 39 bones
  hasTmjJaw: boolean; // true
  rootBoneName: string;
  bones: SkeletonBone3D[];
}

export interface SkinningConfig3D {
  method: 'DualQuaternionSkinning';
  maxInfluencesPerVertex: number; // <= 4
  weightsNormalized: boolean; // sum == 1.0 +/- 1e-6
  hasPsdMorphs: boolean;
}

export type Skinning3D = SkinningConfig3D;

export interface BlendshapeTarget3D {
  index: number;
  name: string;
  vertexCount?: number;
}

export interface Blendshapes3D {
  totalCount: number; // 64
  names: string[];
  hasFacs64: boolean;
  targets?: BlendshapeTarget3D[];
}

export interface ShaderRequirements3D {
  celRampSteps: number; // 3 (highlight, mid, shadow)
  invertedHullWidthPx: number; // 1.8 px
  outlineClampPx: [number, number]; // [0.8, 2.4] px
  outlineColorHex: string; // '#111116'
  requiresSmoothNormalsTexCoord1: boolean; // true (N_smooth)
}

export interface ModelMeta3D {
  formatVersion: '1.0.0';
  jobId: string;
  createdAt: string;
  qualityTier: ModelQualityTier;
  meshStats: MeshStats3D;
  skeleton: Skeleton3D;
  skinning: SkinningConfig3D;
  blendshapes: Blendshapes3D;
  shaderRequirements: ShaderRequirements3D;
  version?: string;
  modelId?: string;
  zeroTemplate?: boolean;
  exportTimestamp?: string;
}

export interface CelBodyUniforms {
  uCelSteps: number; // default: 3
  uLightDirection: [number, number, number];
  uBaseColor: [number, number, number, number];
  uShadowColor: [number, number, number, number];
}

export interface InvertedHullUniforms {
  uOutlineWidthPx: number; // default: 1.8 px
  uOutlineClampPx: [number, number]; // default: [0.8, 2.4] px
  uOutlineColor: [number, number, number, number]; // default: [17/255, 17/255, 22/255, 1.0] (#111116)
  strokeWidthPx?: number; // alias for convenient consumer usage
  strokeClampPx?: [number, number];
  outlineColorHex?: string;
  cameraDistanceClamped?: boolean;
}

export interface GlbAttributeContract {
  POSITION: string;   // 'vec3' Float32Array
  NORMAL: string;     // 'vec3' Float32Array
  TANGENT?: string;   // 'vec4' Float32Array
  TEXCOORD_0: string; // 'vec2' Float32Array (Diffuse UV)
  TEXCOORD_1: string; // 'vec3' Float32Array (N_smooth Laplacian smoothed normals)
  JOINTS_0: string;   // 'vec4' Uint16Array (max 4 bone indices)
  WEIGHTS_0: string;  // 'vec4' Float32Array (sum = 1.0 +/- 1e-6)
}

export interface GpuBudgetStatus {
  pureComputeCostTl: number; // ~0.082 TL
  loadedServerlessCostTl: number; // ~0.28 - 0.35 TL
  monthSpentTl: number;
  monthlyCapTl: number; // 920 TL
  monthCapTl?: number; // alias
  warningThresholdTl: number; // 736 TL
  warnThresholdTl?: number; // alias
  totalMonthlyCapTl?: number; // 3000 TL
  circuitBreakerTripped: boolean;
  warningTripped?: boolean;
  activeMonth: string; // "YYYY-MM"
}

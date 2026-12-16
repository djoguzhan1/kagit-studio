/**
 * 3D Rig Pipeline Contracts & Types for Kagit Studio.
 * Milestone 1 / Faz 2: Cloudflare Edge Worker & Budget Circuit Breaker.
 */

export * from './rig3d';

export type RigJobStatus = 'queued' | 'processing' | 'completed' | 'failed';

export interface GpuBudgetStatus {
  spentTry: number;
  spentUsd: number;
  warningLimitTry: number;
  hardCapLimitTry: number;
  warningLimitUsd: number;
  hardCapLimitUsd: number;
  conversionRate: number;
  warning: boolean;
  hardCapped: boolean;
}

export interface RigStatusArtifacts {
  draftGlbUrl?: string | null;
  heroGlbUrl?: string | null;
  metadataUrl?: string | null;
  glbR2Key?: string | null;
}

export interface RigQualityVerification {
  zeroTemplateVerified: boolean;
  interdigitalCleftMm: number;
  deformZoneQuadPercentage: number;
  buccalPocketWatertight: boolean;
  dqsVolumeRetentionPercentage?: number;
  clientPeakVramMb?: number;
}

export interface RigStatusResponse {
  jobId: string;
  status: RigJobStatus;
  tier: import('./rig3d').SynthesisTier;
  progress: number;
  progressPercent: number;
  elapsedSeconds?: number;
  modelMeta: import('./rig3d').ModelMeta3D | null;
  glbR2Key: string | null;
  artifacts?: RigStatusArtifacts;
  qualityVerification?: RigQualityVerification | null;
  budgetStatus: GpuBudgetStatus;
  error?: string;
  code?: string;
  // v2 pipeline telemetry
  route?: import('./rig3d').RigRoute;
  assistMode?: import('./rig3d').RigAssistMode;
  uploadMode?: import('./rig3d').RigUploadMode;
  pendingAssets?: string[];
  gateReport?: import('./rig3d').RigGateReport3D;
  actualGpuCostUsd?: number;
  actualCpuCostUsd?: number;
}

export interface RigWebhookPayload {
  jobId: string;
  status: RigJobStatus;
  tier?: import('./rig3d').SynthesisTier;
  progress?: number;
  progressPercent?: number;
  elapsedSeconds?: number;
  modelMeta?: import('./rig3d').ModelMeta3D;
  glbR2Key?: string;
  artifacts?: RigStatusArtifacts;
  qualityVerification?: RigQualityVerification;
  gpuCostUsd?: number;
  gpuCostTry?: number;
  actualGpuCostUsd?: number;
  actualCpuCostUsd?: number;
  route?: import('./rig3d').RigRoute;
  gateReport?: import('./rig3d').RigGateReport3D;
  error?: string;
}

// =========================================================================
// src/engine-slot/types.ts — Pure TypeScript data/contract types only (0 runtime code!)
// =========================================================================

// === Durum Makinesi ===
export type StrataConnectionState = 'disconnected' | 'ready' | 'degraded';

export type StrataGateState =
  | 'disconnected'
  | 'idle'
  | 'queued'
  | 'running'
  | 'ready'
  | 'error';

export type StrataGateId = 'gate0' | 'gate1' | 'gate2' | 'gate3';

// === Hata Kodu & İlerleme Tipleri ===
export type StrataErrorCode =
  | 'ENGINE_NOT_CONNECTED'
  | 'INVALID_INPUT'
  | 'GATE_PREREQUISITE_MISSING'
  | 'GATE_FAILED'
  | 'ABORTED'
  | 'NETWORK_ERROR';

export interface StrataProgressEvent {
  readonly gate: StrataGateId;
  readonly percent: number; // 0..100
  readonly stageKey: string; // i18n key, never raw engineering log
}

export interface StrataRunOptions {
  signal?: AbortSignal;
  onProgress?: (event: StrataProgressEvent) => void;
}

// === Gate-0: Tek Tık Yükleme, Akıllı Temizlik & Karakter Kimliği ===
export type DrawingSourceKind = 'digital-file' | 'paper-photo' | 'sample';

export interface StrataHeldProp {
  readonly id: string;
  readonly label: string;
  readonly hand: 'left' | 'right' | 'both' | 'floating';
}

export interface StrataCharacterIdentity {
  readonly colorStyle: 'monochrome-ink' | 'colored';
  readonly hairLength: 'none' | 'short' | 'medium' | 'long';
  readonly earStyle: 'human' | 'pointed' | 'animal-top' | 'hidden';
  readonly isFullBodyFront: boolean;
  readonly heldProps: readonly StrataHeldProp[];
}

export interface StrataGate0Input {
  readonly actorId: string;
  readonly sourceBlobKey: string;
  readonly sourceBlob: Blob;
  readonly sourceKind: DrawingSourceKind;
  readonly width: number;
  readonly height: number;
}

export interface StrataGate0Output {
  readonly gate: 'gate0';
  readonly actorId: string;
  readonly cleanedFrontBlobKey: string;
  readonly width: number;
  readonly height: number;
  readonly identity: StrataCharacterIdentity;
  readonly completedAt: string;
}

// === Gate-1: Stüdyo Karakter Sayfası (5 Açı + 4 Yüz İfadesi) ===
export type StrataTurnaroundAngle =
  | 'front'
  | 'threeQuarterLeft'
  | 'threeQuarterRight'
  | 'profile90'
  | 'back180';

export type StrataExpressionId = 'blink' | 'talk' | 'mouthO' | 'mouthClosed';

export interface StrataGate1Input {
  readonly actorId: string;
  readonly gate0: StrataGate0Output;
  /** Locked rule: front-view torso preserves 100% of the artist's original pixels */
  readonly preserveOriginalFrontPixels: true;
  /** Locked rule: line weight and paper/brush texture are preserved across views and expressions */
  readonly preserveLineWeightAndTexture: true;
}

export interface StrataGate1Output {
  readonly gate: 'gate1';
  readonly actorId: string;
  readonly frontViewAiTouchPercent: 0;
  readonly lineWeightAndTexturePreserved: boolean;
  readonly views: Readonly<Record<StrataTurnaroundAngle, string>>;
  readonly expressions: Readonly<Record<StrataExpressionId, string>>;
  readonly completedAt: string;
}

// === Gate-2: Hazır Stüdyo İskeleti (7 Zorunlu + Opsiyonel heldProp) & İsteğe Bağlı X-Ray ===
export type StrataRequiredLayerKind =
  | 'backHair'
  | 'leftLeg'
  | 'rightLeg'
  | 'torso'
  | 'leftArm'
  | 'rightArm'
  | 'head';

export type StrataOptionalLayerKind = 'heldProp';

export type StrataLayerId = StrataRequiredLayerKind | StrataOptionalLayerKind;

export interface StrataRigLayerRef {
  readonly id: StrataLayerId;
  readonly required: boolean;
  readonly zOrder: number;
  readonly pngBlobKey: string;
  /** Only for `torso` layer: occluded arm/shoulder backing is filled */
  readonly occludedBackFilled?: boolean;
}

/** Internal X-Ray FFD cage metadata — never displayed as raw engineering jargon in UI */
export type StrataVolumeCageRole = 'joint-bend-purple' | 'muscle-mass-green';

export interface StrataXRayVolumeCageDescriptor {
  readonly id: string;
  readonly boneId: string;
  readonly role: StrataVolumeCageRole;
}

export interface StrataXRayOverlayDescriptor {
  readonly requiredLayerCount: 7;
  readonly hasHeldPropLayer: boolean;
  readonly layerCount: 7 | 8;
  readonly triangleCount: number; // >= 2000
  readonly boneCount: number; // 45..48
  readonly hasSpringPhysics: boolean;
  readonly weightModel: 'biharmonic';
  readonly hasVolumeCages: boolean;
  readonly volumeCageRoles: readonly StrataXRayVolumeCageDescriptor[];
  readonly hasEyeAimBox: boolean;
}

export interface StrataGate2Input {
  readonly actorId: string;
  readonly gate1: StrataGate1Output;
}

export interface StrataGate2Output {
  readonly gate: 'gate2';
  readonly actorId: string;
  readonly rigPackageUri: string;
  readonly layers: readonly StrataRigLayerRef[];
  readonly torsoBackFilled: true;
  readonly xraySummary: StrataXRayOverlayDescriptor;
  readonly completedAt: string;
}

// === Gate-3: 0% AI Live Stage & Deterministic Export ===
export type StrataMotionPresetId = 'wave' | 'walk' | 'turn360' | 'idle';

export type StrataExportFormat = 'mp4' | 'transparent-video' | 'interactive-link';

export type StrataSpeechDraft =
  | { readonly kind: 'none' }
  | { readonly kind: 'text'; readonly text: string; readonly locale: 'tr' | 'en' }
  | { readonly kind: 'audio'; readonly audioBlobKey: string; readonly durationSec: number };

export interface StrataTimelineClip {
  readonly id: string;
  readonly preset: StrataMotionPresetId;
  readonly startSec: number;
  readonly durationSec: number;
}

export interface StrataSceneDraft {
  readonly activePreset: StrataMotionPresetId;
  readonly speech: StrataSpeechDraft;
  readonly autoBlink: boolean;
  readonly eyeFollowEnabled: boolean;
  readonly eyeTargetNormalized: { readonly x: number; readonly y: number } | null;
  readonly clips: readonly StrataTimelineClip[];
}

export interface StrataGate3ExportRequest {
  readonly actorId: string;
  readonly gate2: StrataGate2Output;
  readonly scene: StrataSceneDraft;
  readonly format: StrataExportFormat;
  readonly aiUsagePercent: 0;
  readonly renderBackend: 'deterministic-cpu';
}

export interface StrataGate3ExportOutput {
  readonly gate: 'gate3';
  readonly actorId: string;
  readonly format: StrataExportFormat;
  readonly aiUsagePercent: 0;
  readonly outputUrlOrBlobKey: string;
  readonly durationSec: number;
  readonly completedAt: string;
}

export interface StrataLivePlayerOptions {
  readonly initialXRay?: boolean;
  readonly initialScene?: StrataSceneDraft;
}

export interface StrataLivePlayerHandle {
  setXRayEnabled(enabled: boolean): void;
  setSceneDraft(scene: StrataSceneDraft): void;
  setEyeTarget(normalized: { x: number; y: number } | null): void;
  play(): void;
  pause(): void;
  seek(timeSec: number): void;
  dispose(): void;
}

export interface StrataEngineCapabilities {
  readonly connectionState: StrataConnectionState;
  readonly supportsGate0: boolean;
  readonly supportsGate1: boolean;
  readonly supportsGate2: boolean;
  readonly supportsGate3: boolean;
  readonly supportsXRayView: boolean;
  readonly supportedExports: readonly StrataExportFormat[];
}

export interface StrataEngineHealth {
  readonly engineId: string;
  readonly version: string;
  readonly connectionState: StrataConnectionState;
  readonly checkedAt: string;
}

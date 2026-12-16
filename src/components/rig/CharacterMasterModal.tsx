import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Check,
  Eraser,
  FileSpreadsheet,
  KeyRound,
  Move,
  Paintbrush,
  Pencil,
  RotateCcw,
  Scissors,
  ShieldCheck,
  Smile,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  X,
} from 'lucide-react';
import type {
  CharacterMasterRig,
  CharacterViewAngle,
  CustomMouthKey,
  RigViewSlot,
  ViewAnchors,
  WeightStroke,
} from '../../types/masterRig';
import { VIEW_ANGLE_ORDER, countRigViews, defaultViewAnchors } from '../../types/masterRig';
import type { CustomSlitLine, UniversalCreatureClass } from '../../engine/conformingMeshEngine';
import { UNIVERSAL_CREATURE_CATALOG } from '../../engine/universalCreatureRig';
import {
  alignViewCanvasToReference,
  applyStyleLockToCanvas,
  assignItemsToViewAngles,
  extractViewAnchorsFromCanvas,
  splitMultiPoseSheetBlob,
} from '../../engine/turnaroundSlicer';
import {
  disposeMasterRigRuntimeCache,
  MasterRigRuntimeCache,
  renderMasterRigCharacter,
} from '../../engine/viewRigBlender';
import { analyzeAutoRigAsync, cancelRigChannel } from '../../engine/rigWorkerClient';
import type { AutoRigReport } from '../../engine/autoRigSetupEngine';
import {
  analyzeDrawingAnatomyFromPixels,
  defaultDrawingAnatomy,
  evaluateCartoonDancePose,
  type DrawingAnatomy,
  type PrestonBlairViseme,
} from '../../engine/cartoonMotionEngine';
import { buildRiggedCharacterPackAsync, type RiggedCharacterPack } from '../../engine/skeletonSkinEngine';
import { prepareCharacterCanvas } from '../../engine/characterIntakeEngine';
import {
  DEFAULT_MAX_INTAKE_IMAGE_BYTES,
  DEFAULT_MAX_INTAKE_IMAGE_DIMENSION,
  DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
  MediaIntakeError,
  decodeValidatedImageToCanvas,
  encodeCanvasToCloudSafeBlob,
  isMediaIntakeAbortError,
  mediaErrorToTranslationKey,
  releaseCanvasMemory,
  resetFileInput,
  type DecodedValidatedImage,
} from '../../engine/mediaIntakeGate';
import {
  StorageQuotaError,
  deleteBlobInExactScope,
  getActiveStorageScope,
  markProjectDirtyInTab,
  saveAllProjectsForScope,
  withTransientBlobLease,
} from '../../engine/db';
import { StaleScopeEpochError, scopeEpochGuard, type VaultScope } from '../../engine/scopeEpochGuard';
import {
  collectMasterRigBlobKeys,
  sanitizeMasterRigDataUrls,
} from '../../engine/projectSchemaValidator';
import {
  getSavedByokGeminiKey,
  requestAiSideProfileGuide,
  setSavedByokGeminiKey,
} from '../../engine/aiStudioClient';
import { soundEngine } from '../../engine/soundEngine';
import type {
  RuntimeBudgetTelemetry,
  ThreeCharacter3DRuntime,
} from '../../engine/cel3d/three3dRigRuntime';
import type { ModelMeta3D } from '../../types/rig3d';
import { TRANSLATIONS, localizePinOrPartLabel, useT, useTFmt, type TranslationKey } from '../../i18n/translations';
import { useStudioStore } from '../../store/useStudioStore';
import { safeSetPointerCapture } from '../../utils/pointerCapture';
import { useModalA11y } from '../../hooks/useModalA11y';

interface CharacterMasterModalProps {
  open: boolean;
  initialRig: CharacterMasterRig;
  onClose: () => void;
  onSave: (rig: CharacterMasterRig) => void | Promise<void>;
  bindToProjectHero?: boolean;
}

const SAFE_IMAGE_ACCEPT = 'image/png,image/jpeg,image/webp';
const MODAL_VIEW_MAX_DECODE_DIM = 1024;
const MODAL_MOUTH_MAX_DECODE_DIM = 512;

const CREATURE_OPTIONS: Array<{ id: UniversalCreatureClass; icon: string; key: TranslationKey }> = [
  { id: 'humanoid', icon: '🧍', key: 'v4CreatureHumanoid' },
  { id: 'quadruped', icon: '🐾', key: 'v4CreatureQuadruped' },
  { id: 'avian_winged', icon: '🦅', key: 'v4CreatureAvian' },
  { id: 'aquatic_fish', icon: '🐟', key: 'v4CreatureAquatic' },
  { id: 'serpentine_tentacle', icon: '🐍', key: 'v4CreatureSerpentine' },
  { id: 'biped_tailed', icon: '🦖', key: 'v4CreatureBipedTailed' },
  { id: 'amorphous_vehicle', icon: '✨', key: 'v4CreatureAmorphous' },
];

const ANGLE_CARDS: Array<{ angle: CharacterViewAngle; labelKey: TranslationKey; yawSnap: number }> = [
  { angle: 'front', labelKey: 'v4SlotFront', yawSnap: 0 },
  { angle: 'side', labelKey: 'v4SlotSide', yawSnap: 90 },
  { angle: 'back', labelKey: 'v4SlotBack', yawSnap: 180 },
  { angle: 'threeQuarter', labelKey: 'v4SlotThreeQuarter', yawSnap: 45 },
];

interface CanonicalJointSpec {
  id: string;
  legacyId?: string;
  labelTr: string;
  primary?: boolean;
}

const CANONICAL_JOINT_PINS: CanonicalJointSpec[] = [
  { id: 'head', labelTr: 'Baş', primary: true },
  { id: 'neck', labelTr: 'Boyun' },
  { id: 'shoulder_l', legacyId: 'shoulderL', labelTr: 'Omuz Sol' },
  { id: 'elbow_l', legacyId: 'elbowL', labelTr: 'Dirsek Sol' },
  { id: 'wrist_l', legacyId: 'handL', labelTr: 'El Sol', primary: true },
  { id: 'shoulder_r', legacyId: 'shoulderR', labelTr: 'Omuz Sağ' },
  { id: 'elbow_r', legacyId: 'elbowR', labelTr: 'Dirsek Sağ' },
  { id: 'wrist_r', legacyId: 'handR', labelTr: 'El Sağ', primary: true },
  { id: 'hip_l', legacyId: 'hipL', labelTr: 'Kalça Sol' },
  { id: 'knee_l', legacyId: 'kneeL', labelTr: 'Diz Sol' },
  { id: 'ankle_l', legacyId: 'footL', labelTr: 'Ayak Sol', primary: true },
  { id: 'hip_r', legacyId: 'hipR', labelTr: 'Kalça Sağ' },
  { id: 'knee_r', legacyId: 'kneeR', labelTr: 'Diz Sağ' },
  { id: 'ankle_r', legacyId: 'footR', labelTr: 'Ayak Sağ', primary: true },
];

const SKELETON_BONE_LINKS: Array<[string, string]> = [
  ['head', 'neck'],
  ['neck', 'shoulder_l'],
  ['shoulder_l', 'elbow_l'],
  ['elbow_l', 'wrist_l'],
  ['neck', 'shoulder_r'],
  ['shoulder_r', 'elbow_r'],
  ['elbow_r', 'wrist_r'],
  ['neck', 'hip_l'],
  ['neck', 'hip_r'],
  ['hip_l', 'hip_r'],
  ['hip_l', 'knee_l'],
  ['knee_l', 'ankle_l'],
  ['hip_r', 'knee_r'],
  ['knee_r', 'ankle_r'],
];

const PAINT_REGIONS: Array<{ region: number; labelTr: string; color: string }> = [
  { region: 1, labelTr: 'Gövde', color: '#D99B26' },
  { region: 0, labelTr: 'Baş', color: '#8B5CF6' },
  { region: 2, labelTr: 'Sol Kol', color: '#2563EB' },
  { region: 3, labelTr: 'Sağ Kol', color: '#0EA5E9' },
  { region: 4, labelTr: 'Sol Bacak', color: '#10B981' },
  { region: 5, labelTr: 'Sağ Bacak', color: '#F97316' },
];

const MOUTH_KEYS: Array<{ id: CustomMouthKey; labelKey?: TranslationKey; literal?: string }> = [
  { id: 'closed', labelKey: 'rigMouthClosed' },
  { id: 'A', literal: 'A' },
  { id: 'E', literal: 'E' },
  { id: 'O', literal: 'O' },
];

function computeAnatomyJointDefaults(
  anatomy: DrawingAnatomy,
  pack?: RiggedCharacterPack | null
): Record<string, { x: number; y: number }> {
  const bones =
    pack?.creatureClass === 'humanoid' && pack.skinnedMesh && pack.skinnedMesh.bones.length >= 11
      ? pack.skinnedMesh.bones
      : null;

  const shL = bones ? bones[3].start : { x: anatomy.shoulderLeftX, y: anatomy.shoulderY };
  const elL = bones
    ? bones[3].end
    : {
        x: (anatomy.shoulderLeftX + anatomy.handLeftX) * 0.5,
        y: (anatomy.shoulderY + anatomy.handLeftY) * 0.5 + 0.02,
      };
  const wrL = bones ? bones[4].end : { x: anatomy.handLeftX, y: anatomy.handLeftY };

  const shR = bones ? bones[5].start : { x: anatomy.shoulderRightX, y: anatomy.shoulderY };
  const elR = bones
    ? bones[5].end
    : {
        x: (anatomy.shoulderRightX + anatomy.handRightX) * 0.5,
        y: (anatomy.shoulderY + anatomy.handRightY) * 0.5 + 0.02,
      };
  const wrR = bones ? bones[6].end : { x: anatomy.handRightX, y: anatomy.handRightY };

  const hipL = bones
    ? bones[7].start
    : {
        x: Math.max(0.18, Math.min(anatomy.centerX - 0.05, anatomy.footLeftX * 0.7 + anatomy.centerX * 0.3)),
        y: anatomy.hipV,
      };
  const knL = bones
    ? bones[7].end
    : { x: (hipL.x + anatomy.footLeftX) * 0.5, y: (anatomy.hipV + anatomy.groundV) * 0.5 };
  const anL = bones ? bones[8].end : { x: anatomy.footLeftX, y: Math.max(0.7, anatomy.groundV - 0.02) };

  const hipR = bones
    ? bones[9].start
    : {
        x: Math.min(0.82, Math.max(anatomy.centerX + 0.05, anatomy.footRightX * 0.7 + anatomy.centerX * 0.3)),
        y: anatomy.hipV,
      };
  const knR = bones
    ? bones[9].end
    : { x: (hipR.x + anatomy.footRightX) * 0.5, y: (anatomy.hipV + anatomy.groundV) * 0.5 };
  const anR = bones ? bones[10].end : { x: anatomy.footRightX, y: Math.max(0.7, anatomy.groundV - 0.02) };

  return {
    head: { x: anatomy.headCenterX, y: anatomy.headCenterY },
    neck: { x: anatomy.neckX, y: anatomy.headEndV },
    shoulder_l: { x: shL.x, y: shL.y },
    elbow_l: { x: elL.x, y: elL.y },
    wrist_l: { x: wrL.x, y: wrL.y },
    shoulder_r: { x: shR.x, y: shR.y },
    elbow_r: { x: elR.x, y: elR.y },
    wrist_r: { x: wrR.x, y: wrR.y },
    hip_l: { x: hipL.x, y: hipL.y },
    knee_l: { x: knL.x, y: knL.y },
    ankle_l: { x: anL.x, y: anL.y },
    hip_r: { x: hipR.x, y: hipR.y },
    knee_r: { x: knR.x, y: knR.y },
    ankle_r: { x: anR.x, y: anR.y },
  };
}

/**
 * Strict magic-byte & bounded-dimension image validator/decoder (`mediaIntakeGate.ts`).
 * Rejects `0 B`, `> 25 MB`, `.svg` / `.png`-disguised `<svg>`/`<html>` XSS, `HEIC`/`AVIF`,
 * corrupt bitstreams, and `> 8192 px` / `> 25 MP` (`400 MB` RGBA) bombs BEFORE browser decode!
 */
async function validateAndNormalizeImageFile(
  fileOrBlob: Blob,
  maxDimension = MODAL_VIEW_MAX_DECODE_DIM,
  signal?: AbortSignal
): Promise<DecodedValidatedImage> {
  return decodeValidatedImageToCanvas(fileOrBlob, {
    maxDimension,
    maxBytes: DEFAULT_MAX_INTAKE_IMAGE_BYTES,
    maxPixels: DEFAULT_MAX_INTAKE_IMAGE_PIXELS,
    preserveAlpha: true,
    signal,
  });
}

function parseRasterDataUrlToBlob(dataUrl: string): Blob {
  if (!dataUrl || !dataUrl.startsWith('data:image/')) {
    throw new MediaIntakeError(
      'UNSUPPORTED_FORMAT',
      'intakeErrUnsupportedFormat',
      'Only raster data:image/* sources are permitted.'
    );
  }
  const comma = dataUrl.indexOf(',');
  if (comma < 0) {
    throw new MediaIntakeError('CORRUPT_DECODE', 'intakeErrCorruptDecode', 'Malformed data URL.');
  }
  const meta = dataUrl.slice(0, comma).toLowerCase();
  if (meta.includes('svg') || meta.includes('html') || meta.includes('xml') || !meta.includes(';base64')) {
    throw new MediaIntakeError(
      'UNSAFE_MARKUP',
      'intakeErrUnsafeMarkup',
      'Vector or script data URLs are forbidden.'
    );
  }
  const mimeMatch = /^data:(image\/(?:png|jpeg|jpg|webp));base64$/i.exec(meta);
  if (!mimeMatch) {
    throw new MediaIntakeError(
      'UNSUPPORTED_FORMAT',
      'intakeErrUnsupportedFormat',
      'Unsupported data URL raster MIME.'
    );
  }
  const b64 = dataUrl.slice(comma + 1).trim();
  if (!b64 || b64.length > Math.ceil(DEFAULT_MAX_INTAKE_IMAGE_BYTES * 1.4)) {
    throw new MediaIntakeError(
      b64 ? 'FILE_TOO_LARGE' : 'EMPTY_FILE',
      b64 ? 'intakeErrFileTooLarge' : 'intakeErrEmptyFile',
      'Data URL payload out of bounds.'
    );
  }
  let bin = '';
  try {
    bin = atob(b64);
  } catch {
    throw new MediaIntakeError('CORRUPT_DECODE', 'intakeErrCorruptDecode', 'Invalid base64 payload.');
  }
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  const normMime = mimeMatch[1] === 'image/jpg' ? 'image/jpeg' : mimeMatch[1];
  return new Blob([bytes as unknown as BlobPart], { type: normMime });
}

/**
 * Bounded URL-to-Canvas loader (never uses `FileReader.readAsDataURL` and never allocates `> 1024px`
 * or `10000x10000` `400 MB` RGBA canvases).
 */
async function decodeSafeRasterUrlToCanvas(
  url: string,
  maxDimension = MODAL_VIEW_MAX_DECODE_DIM,
  signal?: AbortSignal
): Promise<HTMLCanvasElement> {
  if (url.startsWith('data:')) {
    const blob = parseRasterDataUrlToBlob(url);
    const decoded = await validateAndNormalizeImageFile(blob, maxDimension, signal);
    return decoded.canvas;
  }
  if (!url.startsWith('blob:')) {
    throw new MediaIntakeError(
      'UNSUPPORTED_FORMAT',
      'intakeErrUnsupportedFormat',
      'External or unsafe image URL blocked.'
    );
  }
  if (typeof Image === 'undefined' || typeof document === 'undefined') {
    throw new MediaIntakeError('CORRUPT_DECODE', 'intakeErrCorruptDecode', 'Image decoder unavailable.');
  }
  return new Promise<HTMLCanvasElement>((resolve, reject) => {
    const img = new Image();
    const onAbort = () => {
      img.onload = null;
      img.onerror = null;
      reject(new DOMException('Aborted', 'AbortError'));
    };
    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener('abort', onAbort, { once: true });
    }
    img.onload = () => {
      signal?.removeEventListener('abort', onAbort);
      const nw = img.naturalWidth || img.width || 0;
      const nh = img.naturalHeight || img.height || 0;
      if (nw <= 0 || nh <= 0) {
        reject(new MediaIntakeError('CORRUPT_DECODE', 'intakeErrCorruptDecode', 'Empty image dimensions.'));
        return;
      }
      if (
        nw > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
        nh > DEFAULT_MAX_INTAKE_IMAGE_DIMENSION ||
        nw * nh > DEFAULT_MAX_INTAKE_IMAGE_PIXELS
      ) {
        reject(
          new MediaIntakeError(
            'DIMENSIONS_EXCEEDED',
            'intakeErrDimensionsExceeded',
            `Image dimensions (${nw}x${nh}) exceed safe limit.`
          )
        );
        return;
      }
      const scale = Math.min(1, maxDimension / Math.max(1, nw, nh));
      const dw = Math.max(1, Math.round(nw * scale));
      const dh = Math.max(1, Math.round(nh * scale));
      const c = document.createElement('canvas');
      c.width = dw;
      c.height = dh;
      const ctx = c.getContext('2d');
      if (!ctx) {
        releaseCanvasMemory(c);
        reject(new MediaIntakeError('CORRUPT_DECODE', 'intakeErrCorruptDecode', 'Canvas 2D unavailable.'));
        return;
      }
      ctx.drawImage(img, 0, 0, dw, dh);
      resolve(c);
    };
    img.onerror = () => {
      signal?.removeEventListener('abort', onAbort);
      reject(new MediaIntakeError('CORRUPT_DECODE', 'intakeErrCorruptDecode', 'Blob image decode failed.'));
    };
    img.src = url;
  });
}

function zeroMaterializedModalCanvasProp(obj: object | null | undefined, prop: string): void {
  if (!obj) return;
  const desc = Object.getOwnPropertyDescriptor(obj, prop);
  if (!desc || !('value' in desc)) return;
  const val = desc.value as HTMLCanvasElement | null | undefined;
  if (val && typeof val.width === 'number') {
    val.width = 0;
    val.height = 0;
  }
}

function releaseFrontPackCanvases(pack: RiggedCharacterPack | null | undefined): void {
  if (!pack) return;
  (pack as { disposeLazyCanvases?: () => void }).disposeLazyCanvases?.();
  zeroMaterializedModalCanvasProp(pack, 'filledCanvas');
  zeroMaterializedModalCanvasProp(pack, 'nightFilledCanvas');
  const partsDesc = Object.getOwnPropertyDescriptor(pack, 'parts');
  const partsObj =
    partsDesc && 'value' in partsDesc ? (partsDesc.value as Record<string, object> | undefined) : undefined;
  if (partsObj) {
    for (const key of Object.keys(partsObj)) {
      const pDesc = Object.getOwnPropertyDescriptor(partsObj, key);
      const part = pDesc && 'value' in pDesc ? pDesc.value : null;
      if (!part) continue;
      (part as { disposeLazyCanvases?: () => void }).disposeLazyCanvases?.();
      zeroMaterializedModalCanvasProp(part, 'canvas');
      zeroMaterializedModalCanvasProp(part, 'darkCanvas');
      zeroMaterializedModalCanvasProp(part, 'nightCanvas');
      zeroMaterializedModalCanvasProp(part, 'nightFarCanvas');
    }
  }
}

/**
 * Exhaustively collects every blob key referenced on a `CharacterMasterRig`
 * (`views.*`, `faceSprites.mouthBlobKeys.*`, `faceSprites.eyeBlobKeys.*`, plus any legacy/part keys).
 */
function collectRigBlobKeys(rig: CharacterMasterRig | null | undefined): Set<string> {
  const keys = collectMasterRigBlobKeys(rig);
  if (!rig || typeof rig !== 'object') return keys;
  const raw = rig as unknown as Record<string, unknown>;
  if (typeof raw.frontBlobKey === 'string' && raw.frontBlobKey) {
    keys.add(raw.frontBlobKey);
  }
  const collectRecord = (rec: unknown) => {
    if (!rec || typeof rec !== 'object' || Array.isArray(rec)) return;
    for (const val of Object.values(rec as Record<string, unknown>)) {
      if (typeof val === 'string' && val.startsWith('blob_')) {
        keys.add(val);
      } else if (val && typeof val === 'object') {
        const bk = (val as Record<string, unknown>).blobKey;
        if (typeof bk === 'string' && bk) keys.add(bk);
      }
    }
  };
  collectRecord(raw.angles);
  collectRecord(raw.customMouths);
  collectRecord(raw.parts);
  return keys;
}

/**
 * Persists a single validated raster `Blob` in the active vault scope using `withTransientBlobLease`
 * + `lease.saveLeasedBlob(blob)` (never overwriting `existingKey` in place so rollback & cancel stay atomic).
 */
async function persistSingleLeasedRigBlob(
  blob: Blob,
  existingKey: string | null | undefined,
  signal: AbortSignal | undefined,
  isModalOpenRef: { readonly current: boolean },
  stagedDraftBlobKeys: Set<string>
): Promise<string> {
  const ticket = scopeEpochGuard.captureTicket('scope');
  return withTransientBlobLease(
    async (lease) => {
      if (!ticket.isCurrentScope() || signal?.aborted || !isModalOpenRef.current) {
        throw new DOMException('Aborted', 'AbortError');
      }
      if (existingKey) {
        lease.pinExistingKey(existingKey);
      }
      const key = await lease.saveLeasedBlob(blob);
      if (!ticket.isCurrentScope() || signal?.aborted || !isModalOpenRef.current) {
        throw new DOMException('Aborted', 'AbortError');
      }
      stagedDraftBlobKeys.add(key);
      lease.commit();
      return key;
    },
    { scope: ticket.activeScope, rollbackOnError: true }
  );
}

/**
 * Ensures every view slot (`front`, `side`, `back`, `threeQuarter`) and custom mouth sprite on
 * `rig` has a durable `blobKey` committed atomically via `withTransientBlobLease` + `lease.saveLeasedBlob`.
 */
async function ensureAllMasterRigBlobsPersisted(
  rig: CharacterMasterRig,
  pendingBlobs: ReadonlyMap<string, Blob>,
  signal: AbortSignal | undefined,
  isModalOpenRef: { readonly current: boolean },
  stagedDraftBlobKeys: Set<string>
): Promise<{ rig: CharacterMasterRig; scope: VaultScope; authEpoch: number }> {
  const ticket = scopeEpochGuard.captureTicket('scope');
  const persisted = await withTransientBlobLease(
    async (lease) => {
      const createdKeys: string[] = [];
      const nextViews: Partial<Record<CharacterViewAngle, RigViewSlot>> = {};

      for (const angle of VIEW_ANGLE_ORDER) {
        const slot = rig.views[angle];
        if (!slot) continue;
        if (!ticket.isCurrentScope() || signal?.aborted || !isModalOpenRef.current) {
          throw new DOMException('Aborted', 'AbortError');
        }
        if (slot.blobKey) {
          lease.pinExistingKey(slot.blobKey);
        }
        let blobToSave: Blob | null = !slot.blobKey
          ? (pendingBlobs.get(`view:${angle}`) ?? null)
          : null;
        if (!blobToSave && !slot.blobKey && slot.dataUrl) {
          try {
            blobToSave = parseRasterDataUrlToBlob(slot.dataUrl);
          } catch {
            blobToSave = null;
          }
        }
        if (blobToSave) {
          const savedKey = await lease.saveLeasedBlob(blobToSave);
          if (!ticket.isCurrentScope() || signal?.aborted || !isModalOpenRef.current) {
            throw new DOMException('Aborted', 'AbortError');
          }
          createdKeys.push(savedKey);
          nextViews[angle] = { ...slot, blobKey: savedKey };
        } else {
          nextViews[angle] = { ...slot };
        }
      }

      let nextFaceSprites = rig.faceSprites ? { ...rig.faceSprites } : undefined;
      if (rig.faceSprites?.mouths) {
        const nextMouths = { ...rig.faceSprites.mouths };
        const nextMouthBlobKeys = { ...(rig.faceSprites.mouthBlobKeys ?? {}) };
        for (const mSpec of MOUTH_KEYS) {
          const mKey = mSpec.id;
          const mUrl = nextMouths[mKey];
          if (!mUrl) {
            delete nextMouthBlobKeys[mKey];
            continue;
          }
          if (!ticket.isCurrentScope() || signal?.aborted || !isModalOpenRef.current) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const existingBlobKey = nextMouthBlobKeys[mKey];
          if (existingBlobKey) {
            lease.pinExistingKey(existingBlobKey);
          }
          let blobToSave: Blob | null = !existingBlobKey
            ? (pendingBlobs.get(`mouth:${mKey}`) ?? null)
            : null;
          if (!blobToSave && !existingBlobKey) {
            try {
              blobToSave = parseRasterDataUrlToBlob(mUrl);
            } catch {
              blobToSave = null;
            }
          }
          if (blobToSave) {
            const savedMouthKey = await lease.saveLeasedBlob(blobToSave);
            if (!ticket.isCurrentScope() || signal?.aborted || !isModalOpenRef.current) {
              throw new DOMException('Aborted', 'AbortError');
            }
            createdKeys.push(savedMouthKey);
            nextMouthBlobKeys[mKey] = savedMouthKey;
          }
        }
        nextFaceSprites = {
          ...rig.faceSprites,
          autoInkStyle: rig.faceSprites.autoInkStyle ?? true,
          mouths: nextMouths,
          mouthBlobKeys: nextMouthBlobKeys,
        };
      }

      if (!ticket.isCurrentScope() || signal?.aborted || !isModalOpenRef.current) {
        throw new DOMException('Aborted', 'AbortError');
      }

      const candidate: CharacterMasterRig = {
        ...rig,
        views: nextViews,
        ...(nextFaceSprites ? { faceSprites: nextFaceSprites } : {}),
        updatedAt: Date.now(),
      };
      const sanitized = sanitizeMasterRigDataUrls(candidate) ?? candidate;
      for (const k of createdKeys) {
        stagedDraftBlobKeys.add(k);
      }
      lease.commit();
      return sanitized;
    },
    { scope: ticket.activeScope, rollbackOnError: true }
  );

  return { rig: persisted, scope: ticket.activeScope, authEpoch: ticket.authEpoch };
}

/**
 * Binds `MasterRig` into BOTH Zustand RAM (`setActiveMasterRig`) AND active `StudioProject.masterRig`
 * schema persistence (`upsertProjectMasterRig` if available, else direct scoped project update).
 */
function bindMasterRigToStoreAndProject(
  rig: CharacterMasterRig,
  expectedScope: VaultScope,
  expectedAuthEpoch: number
): void {
  const snap = scopeEpochGuard.getSnapshot();
  if (snap.activeScope !== expectedScope || snap.authEpoch !== expectedAuthEpoch) {
    return;
  }

  const store = useStudioStore.getState() as ReturnType<typeof useStudioStore.getState> & {
    upsertProjectMasterRig?: (masterRig: CharacterMasterRig) => void;
  };

  store.setActiveMasterRig(rig);

  if (typeof store.upsertProjectMasterRig === 'function') {
    store.upsertProjectMasterRig(rig);
    return;
  }

  const targetId = store.activeProjectId ?? store.projects[0]?.id ?? null;
  if (!targetId) return;

  let updated = false;
  const nowIso = new Date().toISOString();
  const nextProjects = store.projects.map((p) => {
    if (p.id !== targetId) return p;
    updated = true;
    return {
      ...p,
      isUntouchedStarterDemo: false,
      masterRig: rig,
      updatedAt: nowIso,
    };
  });

  if (!updated) return;
  markProjectDirtyInTab(targetId, expectedScope);
  useStudioStore.setState({
    projects: nextProjects,
    activeMasterRig: rig,
  });
  void saveAllProjectsForScope(expectedScope, nextProjects, {
    vaultGeneration: snap.vaultGeneration,
  }).catch(() => {});
}

export default function CharacterMasterModal({
  open,
  initialRig,
  onClose,
  onSave,
  bindToProjectHero = true,
}: CharacterMasterModalProps) {
  const t = useT();
  const tf = useTFmt();
  const locale = useStudioStore((st) => st.locale);
  const [draft, setDraft] = useState<CharacterMasterRig>(initialRig);
  const [activeTab, setActiveTab] = useState<'angles' | 'joints' | 'face' | 'audit3d'>('angles');
  const [previewAngleDeg, setPreviewAngleDeg] = useState<number>(0);
  const [audit3dRunNonce, setAudit3dRunNonce] = useState(0);
  const [audit3dState, setAudit3dState] = useState<{
    loading: boolean;
    valid: boolean;
    reason?: string;
    telemetry: RuntimeBudgetTelemetry | null;
    meta: ModelMeta3D | null;
  }>({
    loading: false,
    valid: false,
    telemetry: null,
    meta: null,
  });
  const [notice, setNotice] = useState<{ text: string; tone: 'ok' | 'amber' | 'info' } | null>(null);
  const [savingRig, setSavingRig] = useState(false);
  const [autoRigReport, setAutoRigReport] = useState<AutoRigReport | null>(null);

  // Managed Preview ObjectURLs & Session Draft Blob Tracking (DBT-QA3-02: 0 orphan blobs on Escape/cancel)
  const [slotPreviewUrls, setSlotPreviewUrls] = useState<Record<string, string>>({});
  const slotPreviewUrlsRef = useRef<Map<string, string>>(new Map());
  const pendingSlotBlobsRef = useRef<Map<string, Blob>>(new Map());
  const modalIntakeAbortRef = useRef<AbortController | null>(null);
  const initialBlobKeysRef = useRef<Set<string>>(collectRigBlobKeys(initialRig));
  const modalScopeRef = useRef<VaultScope>(getActiveStorageScope());
  const stagedDraftBlobKeysRef = useRef<Set<string>>(new Set());
  const savedCommittedRef = useRef<boolean>(false);
  const wasOpenRef = useRef<boolean>(false);
  const lastSessionRigIdRef = useRef<string>('');

  // Light-Table Tracing Canvas state
  const [tracingAngle, setTracingAngle] = useState<Exclude<CharacterViewAngle, 'front'> | null>(null);
  const [traceUnderlayUrl, setTraceUnderlayUrl] = useState<string | null>(null);
  const [traceTool, setTraceTool] = useState<'pen' | 'eraser'>('pen');
  const [traceNibBold, setTraceNibBold] = useState(false);
  const traceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const traceDrawingRef = useRef(false);
  const traceHistoryRef = useRef<ImageData[]>([]);
  const traceLastPtRef = useRef<{ x: number; y: number } | null>(null);

  // Optional AI Side-Guide Drawer state
  const [aiDrawerAngle, setAiDrawerAngle] = useState<Exclude<CharacterViewAngle, 'front'> | null>(null);
  const [aiBusy, setAiBusy] = useState(false);
  const [approvingAi, setApprovingAi] = useState(false);
  const approvingAiRef = useRef(false);
  const aiRequestSeqRef = useRef(0);
  const userOverrodeCreatureRef = useRef(false);
  const [pendingAiApproval, setPendingAiApproval] = useState<{
    angle: Exclude<CharacterViewAngle, 'front'>;
    rawUrl: string;
    styledUrl: string;
    styledBlob: Blob | null;
    styledSlot: RigViewSlot;
    cached?: boolean;
  } | null>(null);
  const [showByokInput, setShowByokInput] = useState(false);
  const [byokKey, setByokKey] = useState(() => getSavedByokGeminiKey());

  // Tab 2: Sub-Millisecond Joint Pin, Scissors & Region Paint Brush Calibrator state
  const [jointTool, setJointTool] = useState<'pin' | 'scissors' | 'paint'>('pin');
  const [draggingPinId, setDraggingPinId] = useState<string | null>(null);
  const [hoveredPinId, setHoveredPinId] = useState<string | null>(null);
  const [selectedPinId, setSelectedPinId] = useState<string>('head');
  const [livePinOverride, setLivePinOverride] = useState<{ id: string; x: number; y: number } | null>(null);
  const livePinOverrideRef = useRef<{ id: string; x: number; y: number } | null>(null);

  const [pendingSlitStart, setPendingSlitStart] = useState<{ x: number; y: number } | null>(null);
  const [pendingSlitCur, setPendingSlitCur] = useState<{ x: number; y: number } | null>(null);

  // Interactive Region / Weight Brush state
  const [activePaintRegion, setActivePaintRegion] = useState<number>(1);
  const [paintBrushRadius, setPaintBrushRadius] = useState<number>(0.07);
  const [livePaintStrokes, setLivePaintStrokes] = useState<WeightStroke[]>([]);
  const livePaintStrokesRef = useRef<WeightStroke[]>([]);
  const isPaintingRef = useRef<boolean>(false);

  // Detected real anatomy joint positions & exact image dimensions for unclipped 1:1 framing
  const [detectedJoints, setDetectedJoints] = useState<Record<string, { x: number; y: number }>>(() =>
    computeAnatomyJointDefaults(defaultDrawingAnatomy(), null)
  );
  const [frontDims, setFrontDims] = useState<{ w: number; h: number }>({
    w: initialRig.views.front?.width || 400,
    h: initialRig.views.front?.height || 500,
  });
  const jointSurfaceRef = useRef<HTMLDivElement | null>(null);

  // Live 360° Preview Refs
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audit3dStageRef = useRef<HTMLDivElement | null>(null);
  const audit3dRuntimeRef = useRef<ThreeCharacter3DRuntime | null>(null);
  const frontPackRef = useRef<RiggedCharacterPack | null>(null);
  const rigCacheRef = useRef<MasterRigRuntimeCache | null>(null);
  const activeRigIdRef = useRef<string>(initialRig.id);
  activeRigIdRef.current = draft.id;
  const isModalOpenRef = useRef<boolean>(open);
  isModalOpenRef.current = open;
  const traceInitTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const activeTabRef = useRef(activeTab);
  activeTabRef.current = activeTab;

  // Hidden file inputs (4 dedicated intake slots)
  const singleSlotInputRef = useRef<HTMLInputElement | null>(null);
  const singleSlotTargetRef = useRef<CharacterViewAngle>('side');
  const batchPhotosInputRef = useRef<HTMLInputElement | null>(null);
  const multiSheetInputRef = useRef<HTMLInputElement | null>(null);
  const mouthInputRef = useRef<HTMLInputElement | null>(null);
  const mouthTargetRef = useRef<CustomMouthKey>('A');

  const getActiveIntakeSignal = useCallback((): AbortSignal => {
    if (!modalIntakeAbortRef.current || modalIntakeAbortRef.current.signal.aborted) {
      modalIntakeAbortRef.current = new AbortController();
    }
    return modalIntakeAbortRef.current.signal;
  }, []);

  const updateSlotPreviewUrl = useCallback((slotKey: string, blob: Blob | null) => {
    const prevUrl = slotPreviewUrlsRef.current.get(slotKey);
    if (prevUrl) {
      try {
        URL.revokeObjectURL(prevUrl);
      } catch {
        // ignore mock revoke failure
      }
      slotPreviewUrlsRef.current.delete(slotKey);
    }
    if (blob) {
      pendingSlotBlobsRef.current.set(slotKey, blob);
      const nextUrl = URL.createObjectURL(blob);
      slotPreviewUrlsRef.current.set(slotKey, nextUrl);
      if (isModalOpenRef.current) {
        setSlotPreviewUrls((prev) => ({ ...prev, [slotKey]: nextUrl }));
      }
    } else {
      pendingSlotBlobsRef.current.delete(slotKey);
      if (isModalOpenRef.current) {
        setSlotPreviewUrls((prev) => {
          if (!(slotKey in prev)) return prev;
          const copy = { ...prev };
          delete copy[slotKey];
          return copy;
        });
      }
    }
  }, []);

  const revokeAllSlotPreviewUrls = useCallback(() => {
    for (const url of slotPreviewUrlsRef.current.values()) {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // ignore
      }
    }
    slotPreviewUrlsRef.current.clear();
    pendingSlotBlobsRef.current.clear();
  }, []);

  const purgeUncommittedDraftBlobs = useCallback(() => {
    if (savedCommittedRef.current) return;
    const scope = modalScopeRef.current;
    const keepKeys = initialBlobKeysRef.current;
    const staged = Array.from(stagedDraftBlobKeysRef.current);
    stagedDraftBlobKeysRef.current.clear();
    for (const key of staged) {
      if (!keepKeys.has(key)) {
        void deleteBlobInExactScope(scope, key).catch(() => {});
      }
    }
  }, []);

  const handleRequestClose = useCallback(() => {
    isModalOpenRef.current = false;
    modalIntakeAbortRef.current?.abort();
    purgeUncommittedDraftBlobs();
    onClose();
  }, [onClose, purgeUncommittedDraftBlobs]);

  const modalDialogRef = useModalA11y<HTMLDivElement>({
    open,
    onClose: handleRequestClose,
    modal: true,
  });

  useEffect(() => {
    if (open && (!wasOpenRef.current || lastSessionRigIdRef.current !== initialRig.id)) {
      if (wasOpenRef.current && !savedCommittedRef.current) {
        purgeUncommittedDraftBlobs();
      }
      wasOpenRef.current = true;
      lastSessionRigIdRef.current = initialRig.id;
      isModalOpenRef.current = true;
      savedCommittedRef.current = false;
      modalScopeRef.current = getActiveStorageScope();
      initialBlobKeysRef.current = collectRigBlobKeys(initialRig);
      stagedDraftBlobKeysRef.current = new Set();
      modalIntakeAbortRef.current?.abort();
      modalIntakeAbortRef.current = new AbortController();
      revokeAllSlotPreviewUrls();
      setSlotPreviewUrls({});
      setDraft(initialRig);
      setSavingRig(false);
      setActiveTab('angles');
      setTracingAngle(null);
      setTraceUnderlayUrl(null);
      setAiDrawerAngle(null);
      setAiBusy(false);
      setApprovingAi(false);
      approvingAiRef.current = false;
      userOverrodeCreatureRef.current = false;
      setPendingAiApproval(null);
      setNotice(null);
      setAutoRigReport(null);
      setPreviewAngleDeg(0);
      setLivePinOverride(null);
      livePinOverrideRef.current = null;
      setLivePaintStrokes([]);
      livePaintStrokesRef.current = [];
      if (initialRig.views.front?.width && initialRig.views.front?.height) {
        setFrontDims({ w: initialRig.views.front.width, h: initialRig.views.front.height });
      }
    } else if (!open && wasOpenRef.current) {
      wasOpenRef.current = false;
      isModalOpenRef.current = false;
      purgeUncommittedDraftBlobs();
    }
  }, [open, initialRig, purgeUncommittedDraftBlobs, revokeAllSlotPreviewUrls]);

  const latestDraftRef = useRef<CharacterMasterRig>(draft);
  latestDraftRef.current = draft;

  // Lightweight runtime cache sync
  useEffect(() => {
    if (!open) return;
    if (!rigCacheRef.current) {
      rigCacheRef.current = new MasterRigRuntimeCache(draft);
    } else {
      rigCacheRef.current.syncRig(draft);
    }
  }, [open, draft]);

  // Structural signature for front-view rig build ONLY
  const frontRigBuildSig = useMemo(() => {
    const frontUrl = draft.views.front?.dataUrl ?? '';
    if (!frontUrl) return '';
    const slitsSig = draft.customSlitLines
      ? draft.customSlitLines.map((s) => `${s.x0},${s.y0},${s.x1},${s.y1}`).join(';')
      : '';
    const jointsSig = draft.jointOverrides
      ? Object.entries(draft.jointOverrides)
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([k, v]) => `${k}:${v.x},${v.y}`)
          .join(';')
      : '';
    const weightsSig = draft.weightStrokes
      ? draft.weightStrokes.map((w) => `${w.region}:${w.x},${w.y},${w.radius},${w.strength}`).join(';')
      : '';
    return `${draft.id}|${draft.creatureClass}|${frontUrl}|s:${slitsSig}|j:${jointsSig}|w:${weightsSig}`;
  }, [
    draft.id,
    draft.creatureClass,
    draft.views.front?.dataUrl,
    draft.customSlitLines,
    draft.jointOverrides,
    draft.weightStrokes,
  ]);

  // Non-blocking off-main-thread Worker rig build keyed strictly to `frontRigBuildSig`
  useEffect(() => {
    if (!open || !frontRigBuildSig) return;
    const snapDraft = latestDraftRef.current;
    const frontUrl = snapDraft.views.front?.dataUrl;
    if (!frontUrl) return;
    let cancelled = false;
    const abortCtrl = new AbortController();

    void decodeSafeRasterUrlToCanvas(frontUrl, MODAL_VIEW_MAX_DECODE_DIM, abortCtrl.signal)
      .then(async (canvas) => {
        if (cancelled || !isModalOpenRef.current) {
          releaseCanvasMemory(canvas);
          return;
        }
        setFrontDims({ w: Math.max(16, canvas.width), h: Math.max(16, canvas.height) });
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          releaseCanvasMemory(canvas);
          return;
        }
        const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        const anatomy = analyzeDrawingAnatomyFromPixels(rgba, canvas.width, canvas.height);

        if (!frontPackRef.current) {
          setDetectedJoints(computeAnatomyJointDefaults(anatomy, null));
        }

        // Fast non-blocking worker AutoRigReport preview
        void analyzeAutoRigAsync(rgba, canvas.width, canvas.height, {
          anatomy,
          creatureClass: userOverrodeCreatureRef.current ? snapDraft.creatureClass : undefined,
          channelKey: 'master-modal-auto-rig',
          signal: abortCtrl.signal,
        })
          .then((rep) => {
            if (!cancelled && isModalOpenRef.current && rep) {
              const detected = rep.quality.detectedCreatureClass;
              if (!userOverrodeCreatureRef.current) {
                setDraft((prev) =>
                  prev.creatureClass === detected ? prev : { ...prev, creatureClass: detected }
                );
                setAutoRigReport(rep);
              } else {
                setAutoRigReport({
                  ...rep,
                  quality: { ...rep.quality, detectedCreatureClass: snapDraft.creatureClass },
                });
              }
            }
          })
          .catch(() => {});

        const pack = await buildRiggedCharacterPackAsync(canvas, anatomy, {
          creatureClass: snapDraft.creatureClass,
          meshOptions: {
            customSlitLines: snapDraft.customSlitLines,
            jointOverrides: snapDraft.jointOverrides,
            weightStrokes: snapDraft.weightStrokes,
          },
          channelKey: 'master-modal-front',
          signal: abortCtrl.signal,
        });
        releaseCanvasMemory(canvas);
        if (cancelled || !isModalOpenRef.current) {
          releaseFrontPackCanvases(pack);
          return;
        }
        frontPackRef.current = pack;
        if (pack.autoRigReport) {
          const detected = pack.autoRigReport.quality.detectedCreatureClass;
          if (!userOverrodeCreatureRef.current) {
            setDraft((prev) =>
              prev.creatureClass === detected ? prev : { ...prev, creatureClass: detected }
            );
            setAutoRigReport(pack.autoRigReport);
          } else {
            setAutoRigReport({
              ...pack.autoRigReport,
              quality: {
                ...pack.autoRigReport.quality,
                detectedCreatureClass: snapDraft.creatureClass,
              },
            });
          }
        }
        rigCacheRef.current?.prewarmAngle('front', pack, frontUrl);
        setDetectedJoints(computeAnatomyJointDefaults(pack.anatomy, pack));
      })
      .catch(() => {
        // Ignore superseded/aborted worker builds
      });

    return () => {
      cancelled = true;
      abortCtrl.abort();
      cancelRigChannel('master-modal-front');
      cancelRigChannel('master-modal-auto-rig');
    };
  }, [open, frontRigBuildSig]);

  // Dispose preview cache, ObjectURLs, uncommitted draft blobs, history buffers & worker channels on close/unmount
  const cleanupModalRuntimeResources = useCallback(
    (rigIdToClean: string) => {
      modalIntakeAbortRef.current?.abort();
      modalIntakeAbortRef.current = null;
      purgeUncommittedDraftBlobs();
      if (traceInitTimerRef.current !== null) {
        clearTimeout(traceInitTimerRef.current);
        traceInitTimerRef.current = null;
      }
      traceHistoryRef.current = [];
      revokeAllSlotPreviewUrls();
      cancelRigChannel('master-modal-front');
      cancelRigChannel('master-modal-auto-rig');
      for (const ang of VIEW_ANGLE_ORDER) {
        cancelRigChannel(`master-cache:${rigIdToClean}:${ang}`);
        cancelRigChannel(`master-prewarm:${rigIdToClean}:${ang}`);
      }
      if (rigCacheRef.current) {
        rigCacheRef.current.dispose();
        rigCacheRef.current = null;
      }
      if (audit3dRuntimeRef.current) {
        audit3dRuntimeRef.current.dispose();
        audit3dRuntimeRef.current = null;
      }
      disposeMasterRigRuntimeCache(rigIdToClean);
      frontPackRef.current = null;
    },
    [purgeUncommittedDraftBlobs, revokeAllSlotPreviewUrls]
  );

  useEffect(() => {
    if (!open) {
      cleanupModalRuntimeResources(activeRigIdRef.current);
      setSlotPreviewUrls({});
    }
  }, [open, cleanupModalRuntimeResources]);

  useEffect(() => {
    return () => {
      isModalOpenRef.current = false;
      cleanupModalRuntimeResources(activeRigIdRef.current);
    };
  }, [cleanupModalRuntimeResources]);

  // Lazy-load 3D WebGL2 Audit Runtime ONLY when `'audit3d'` tab is active and modal is open
  useEffect(() => {
    if (!open || activeTab !== 'audit3d') {
      if (audit3dRuntimeRef.current) {
        audit3dRuntimeRef.current.dispose();
        audit3dRuntimeRef.current = null;
      }
      return;
    }

    let cancelled = false;
    setAudit3dState((prev) => ({ ...prev, loading: true }));

    void (async () => {
      try {
        const [
          { ThreeCharacter3DRuntime: RuntimeCtor },
          { validateZeroTemplateMeta },
        ] = await Promise.all([
          import('../../engine/cel3d/three3dRigRuntime'),
          import('../../engine/cel3d/rig3dContracts'),
        ]);
        if (cancelled || !isModalOpenRef.current || activeTabRef.current !== 'audit3d') return;

        if (audit3dRuntimeRef.current) {
          audit3dRuntimeRef.current.dispose();
          audit3dRuntimeRef.current = null;
        }

        const rt = new RuntimeCtor({
          viewportWidth: 320,
          viewportHeight: 240,
        });
        if (cancelled || !isModalOpenRef.current || activeTabRef.current !== 'audit3d') {
          rt.dispose();
          return;
        }
        audit3dRuntimeRef.current = rt;

        if (audit3dStageRef.current) {
          await rt.mount(audit3dStageRef.current);
          if (cancelled || !isModalOpenRef.current || activeTabRef.current !== 'audit3d') {
            rt.dispose();
            if (audit3dRuntimeRef.current === rt) audit3dRuntimeRef.current = null;
            return;
          }
        }

        const st = useStudioStore.getState();
        const activeProj = st.projects.find((p) => p.id === st.activeProjectId);
        const storedModel = activeProj?.character3dModels?.[0];
        let resolvedMeta: ModelMeta3D | undefined = storedModel?.meta;
        let loadRes = storedModel?.glbUrl
          ? await rt.loadGlb(storedModel.glbUrl, storedModel.meta)
          : { success: false };

        if (
          !loadRes.success &&
          !cancelled &&
          isModalOpenRef.current &&
          activeTabRef.current === 'audit3d'
        ) {
          const { buildProceduralCharacterGlbDataUrl } = await import(
            '../../engine/cel3d/proceduralTestGlb'
          );
          if (cancelled || !isModalOpenRef.current || activeTabRef.current !== 'audit3d') {
            rt.dispose();
            if (audit3dRuntimeRef.current === rt) audit3dRuntimeRef.current = null;
            return;
          }
          const proc = buildProceduralCharacterGlbDataUrl({ tier: 'fast_draft' });
          resolvedMeta = proc.meta;
          loadRes = await rt.loadGlb(proc.glbUrl, proc.meta);
        }

        if (cancelled || !isModalOpenRef.current || activeTabRef.current !== 'audit3d') {
          rt.dispose();
          if (audit3dRuntimeRef.current === rt) audit3dRuntimeRef.current = null;
          return;
        }

        rt.setCameraOrbit(0, 10, 3.0);
        rt.renderFrame(0);
        const validation = resolvedMeta
          ? validateZeroTemplateMeta(resolvedMeta)
          : { valid: loadRes.success, reason: loadRes.error };

        setAudit3dState({
          loading: false,
          valid: loadRes.success && validation.valid,
          reason: validation.reason ?? loadRes.error,
          telemetry: rt.getTelemetry(),
          meta: resolvedMeta ?? null,
        });
      } catch (err) {
        if (!cancelled && isModalOpenRef.current) {
          setAudit3dState({
            loading: false,
            valid: false,
            reason: err instanceof Error ? err.message : String(err),
            telemetry: null,
            meta: null,
          });
        }
      }
    })();

    return () => {
      cancelled = true;
      if (audit3dRuntimeRef.current) {
        audit3dRuntimeRef.current.dispose();
        audit3dRuntimeRef.current = null;
      }
    };
  }, [open, activeTab, audit3dRunNonce]);

  // Live 360° animated preview loop
  const hasCustomMouthSprites = Boolean(
    draft.faceSprites?.mouths && Object.values(draft.faceSprites.mouths).some((v) => Boolean(v))
  );
  const hasCustomMouthRef = useRef(hasCustomMouthSprites);
  hasCustomMouthRef.current = hasCustomMouthSprites;

  useEffect(() => {
    if (!open) return;
    let rafId = 0;
    const startMs = performance.now();
    const demoVisemes: PrestonBlairViseme[] = ['closed', 'AA', 'EE', 'OH'];

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      const canvas = previewCanvasRef.current;
      const pack = frontPackRef.current;
      if (!canvas || !pack) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const tSec = (now - startMs) * 0.001;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      ctx.save();
      ctx.fillStyle = 'rgba(28, 25, 23, 0.10)';
      ctx.beginPath();
      ctx.ellipse(canvas.width * 0.5, canvas.height * 0.88, canvas.width * 0.28, 8, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      const pose = evaluateCartoonDancePose(tSec, null, 24, 'natural');
      if (activeTabRef.current === 'face' || hasCustomMouthRef.current) {
        const slot = Math.floor(tSec * 2.2) % demoVisemes.length;
        const vis = demoVisemes[slot];
        pose.viseme = vis;
        pose.mouthOpen = vis === 'closed' ? 0 : 0.65;
      }

      const pad = 12;
      const bounds = {
        x: pad,
        y: pad,
        w: canvas.width - pad * 2,
        h: canvas.height - pad * 2 - 4,
      };
      const defaultAction = UNIVERSAL_CREATURE_CATALOG[draft.creatureClass].defaultAction;

      renderMasterRigCharacter(ctx, rigCacheRef.current, pack, pose, bounds, {
        boilTick: Math.floor(tSec * 6),
        timeSec: tSec,
        yawDeg: previewAngleDeg,
        universalAction: defaultAction,
      });
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [open, previewAngleDeg, draft.creatureClass]);

  const refAnchors: ViewAnchors = draft.views.front?.anchors ?? defaultViewAnchors();
  const viewCount = countRigViews(draft);

  const effectiveJointPositions = useMemo(() => {
    const out: Record<string, { x: number; y: number }> = {};
    const ov = draft.jointOverrides ?? {};
    for (const spec of CANONICAL_JOINT_PINS) {
      if (livePinOverride && livePinOverride.id === spec.id) {
        out[spec.id] = { x: livePinOverride.x, y: livePinOverride.y };
      } else if (ov[spec.id]) {
        out[spec.id] = ov[spec.id];
      } else if (spec.legacyId && ov[spec.legacyId]) {
        out[spec.id] = ov[spec.legacyId];
      } else {
        out[spec.id] = detectedJoints[spec.id] ?? { x: 0.5, y: 0.5 };
      }
    }
    return out;
  }, [draft.jointOverrides, detectedJoints, livePinOverride]);

  const displayedWeightStrokes = useMemo(
    () => [...(draft.weightStrokes ?? []), ...livePaintStrokes],
    [draft.weightStrokes, livePaintStrokes]
  );

  // Slot 1: Validated Single View Upload (0 FileReader, 0 400 MB Canvas, Leased Blob Persistence)
  const handleUploadSlotFile = useCallback(
    async (file: File, angle: CharacterViewAngle) => {
      const signal = getActiveIntakeSignal();
      let rawCanvas: HTMLCanvasElement | null = null;
      let cleanCanvas: HTMLCanvasElement | null = null;
      try {
        const decoded = await validateAndNormalizeImageFile(file, MODAL_VIEW_MAX_DECODE_DIM, signal);
        rawCanvas = decoded.canvas;
        if (!isModalOpenRef.current || signal.aborted) return;

        const prepared = prepareCharacterCanvas(rawCanvas, { maxDim: 768 });
        cleanCanvas = prepared.canvas;
        if (prepared.empty) {
          setNotice({ text: t('intakeErrEmptyFile'), tone: 'amber' });
          return;
        }

        let builtSlot: RigViewSlot;
        let encodedBlob: Blob;

        if (angle === 'front') {
          const anchors = extractViewAnchorsFromCanvas(cleanCanvas);
          const encoded = await encodeCanvasToCloudSafeBlob(cleanCanvas, {
            hasAlpha: true,
            signal,
          });
          encodedBlob = encoded.blob;
          const blobKey = await persistSingleLeasedRigBlob(
            encodedBlob,
            latestDraftRef.current.views.front?.blobKey,
            signal,
            isModalOpenRef,
            stagedDraftBlobKeysRef.current
          );
          if (!isModalOpenRef.current || signal.aborted) return;
          builtSlot = {
            angle: 'front',
            dataUrl: cleanCanvas.toDataURL('image/png'),
            blobKey,
            source: 'original_drawing',
            anchors,
            width: cleanCanvas.width,
            height: cleanCanvas.height,
            createdAt: Date.now(),
          };
        } else {
          const aligned = alignViewCanvasToReference(
            cleanCanvas,
            refAnchors,
            angle,
            'original_drawing',
            512
          );
          encodedBlob = parseRasterDataUrlToBlob(aligned.dataUrl);
          const blobKey = await persistSingleLeasedRigBlob(
            encodedBlob,
            latestDraftRef.current.views[angle]?.blobKey,
            signal,
            isModalOpenRef,
            stagedDraftBlobKeysRef.current
          );
          if (!isModalOpenRef.current || signal.aborted) return;
          builtSlot = { ...aligned, blobKey };
        }

        updateSlotPreviewUrl(`view:${angle}`, encodedBlob);
        if (angle === 'front') {
          userOverrodeCreatureRef.current = false;
        }
        setDraft((prev) => ({
          ...prev,
          views: { ...prev.views, [angle]: builtSlot },
          updatedAt: Date.now(),
        }));
        if (angle !== 'front') {
          setPreviewAngleDeg(angle === 'side' ? 90 : angle === 'back' ? 180 : 45);
        }
        soundEngine.click(1.18);
        setNotice(null);
      } catch (err) {
        if (isMediaIntakeAbortError(err) || err instanceof StaleScopeEpochError) return;
        if (isModalOpenRef.current) {
          const key: TranslationKey =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : err instanceof MediaIntakeError
                ? mediaErrorToTranslationKey(err)
                : 'rigErrReadSingle';
          setNotice({ text: t(key), tone: 'amber' });
        }
      } finally {
        if (cleanCanvas && cleanCanvas !== rawCanvas) releaseCanvasMemory(cleanCanvas);
        releaseCanvasMemory(rawCanvas);
      }
    },
    [getActiveIntakeSignal, refAnchors, t, updateSlotPreviewUrl]
  );

  // Slot 2 + Drag-Drop / Clipboard: Validated Batch Photos with Partial Recovery & Zero Fake Success Toast
  const handleUploadBatchPhotos = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      const signal = getActiveIntakeSignal();
      const candidates = files.slice(0, 4);
      const validatedItems: Array<{ name: string; canvas: HTMLCanvasElement }> = [];
      let rejectedCount = 0;
      let firstRejectKey: TranslationKey | null = null;

      try {
        for (const candidate of candidates) {
          if (!isModalOpenRef.current || signal.aborted) return;
          let decodedCanvas: HTMLCanvasElement | null = null;
          let cleanCanvas: HTMLCanvasElement | null = null;
          try {
            const decoded = await validateAndNormalizeImageFile(
              candidate,
              MODAL_VIEW_MAX_DECODE_DIM,
              signal
            );
            decodedCanvas = decoded.canvas;
            const prepared = prepareCharacterCanvas(decodedCanvas, { maxDim: 768 });
            cleanCanvas = prepared.canvas;
            if (cleanCanvas !== decodedCanvas) {
              releaseCanvasMemory(decodedCanvas);
              decodedCanvas = null;
            }
            if (prepared.empty) {
              releaseCanvasMemory(cleanCanvas);
              cleanCanvas = null;
              rejectedCount++;
              firstRejectKey ??= 'intakeErrEmptyFile';
              continue;
            }
            validatedItems.push({ name: candidate.name, canvas: cleanCanvas });
            cleanCanvas = null;
          } catch (err) {
            if (cleanCanvas && cleanCanvas !== decodedCanvas) releaseCanvasMemory(cleanCanvas);
            releaseCanvasMemory(decodedCanvas);
            if (isMediaIntakeAbortError(err) || err instanceof StaleScopeEpochError) return;
            rejectedCount++;
            firstRejectKey ??= mediaErrorToTranslationKey(err);
          }
        }

        if (validatedItems.length === 0) {
          if (isModalOpenRef.current) {
            setNotice({
              text: t(firstRejectKey ?? 'intakeErrCorruptDecode'),
              tone: 'amber',
            });
          }
          return;
        }

        const hasExistingFront = Boolean(draft.views.front?.dataUrl);
        const emptyAngles = VIEW_ANGLE_ORDER.filter((a) => !draft.views[a]);
        const mapped = assignItemsToViewAngles(validatedItems, {
          requireFront: !hasExistingFront,
          preferEmptyAngles: emptyAngles.length >= validatedItems.length ? emptyAngles : undefined,
        });

        const ticket = scopeEpochGuard.captureTicket('scope');
        let activeRef = refAnchors;
        const nextUpdates: Partial<Record<CharacterViewAngle, RigViewSlot>> = {};
        const nextBlobs = new Map<CharacterViewAngle, Blob>();

        await withTransientBlobLease(
          async (lease) => {
            const createdKeys: string[] = [];
            for (const entry of mapped) {
              if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
                throw new DOMException('Aborted', 'AbortError');
              }
              const prevKey = latestDraftRef.current.views[entry.angle]?.blobKey;
              if (prevKey) {
                lease.pinExistingKey(prevKey);
              }
              const srcCanvas = entry.item.canvas;
              if (entry.angle === 'front') {
                const anchors = extractViewAnchorsFromCanvas(srcCanvas);
                activeRef = anchors;
                const encoded = await encodeCanvasToCloudSafeBlob(srcCanvas, {
                  hasAlpha: true,
                  signal,
                });
                if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
                  throw new DOMException('Aborted', 'AbortError');
                }
                const blobKey = await lease.saveLeasedBlob(encoded.blob);
                if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
                  throw new DOMException('Aborted', 'AbortError');
                }
                createdKeys.push(blobKey);
                nextBlobs.set('front', encoded.blob);
                nextUpdates.front = {
                  angle: 'front',
                  dataUrl: srcCanvas.toDataURL('image/png'),
                  blobKey,
                  source: 'original_drawing',
                  anchors,
                  width: srcCanvas.width,
                  height: srcCanvas.height,
                  createdAt: Date.now(),
                };
              } else {
                const aligned = alignViewCanvasToReference(
                  srcCanvas,
                  activeRef,
                  entry.angle,
                  'original_drawing',
                  512
                );
                const alignedBlob = parseRasterDataUrlToBlob(aligned.dataUrl);
                const blobKey = await lease.saveLeasedBlob(alignedBlob);
                if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
                  throw new DOMException('Aborted', 'AbortError');
                }
                createdKeys.push(blobKey);
                nextBlobs.set(entry.angle, alignedBlob);
                nextUpdates[entry.angle] = { ...aligned, blobKey };
              }
            }
            if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
              throw new DOMException('Aborted', 'AbortError');
            }
            for (const k of createdKeys) {
              stagedDraftBlobKeysRef.current.add(k);
            }
            lease.commit();
          },
          { scope: ticket.activeScope, rollbackOnError: true }
        );

        if (!isModalOpenRef.current || signal.aborted) return;

        for (const [ang, b] of nextBlobs.entries()) {
          updateSlotPreviewUrl(`view:${ang}`, b);
        }

        const addedCount = Object.keys(nextUpdates).length;
        if (nextUpdates.front) {
          userOverrodeCreatureRef.current = false;
        }
        setDraft((prev) => ({
          ...prev,
          views: { ...prev.views, ...nextUpdates },
          updatedAt: Date.now(),
        }));
        setPreviewAngleDeg(nextUpdates.side ? 90 : nextUpdates.back ? 180 : 45);
        soundEngine.click(1.22);
        if (rejectedCount > 0 && firstRejectKey) {
          setNotice({
            text: `✓ ${addedCount} ${t('v4MultiPhotosSuccess')} · ${t(firstRejectKey)}`,
            tone: 'amber',
          });
        } else {
          setNotice({ text: `✓ ${addedCount} ${t('v4MultiPhotosSuccess')}`, tone: 'ok' });
        }
      } catch (err) {
        if (isMediaIntakeAbortError(err) || err instanceof StaleScopeEpochError) return;
        if (isModalOpenRef.current) {
          const key: TranslationKey =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : err instanceof MediaIntakeError
                ? mediaErrorToTranslationKey(err)
                : 'rigErrReadMulti';
          setNotice({ text: t(key), tone: 'amber' });
        }
      } finally {
        for (const item of validatedItems) {
          releaseCanvasMemory(item.canvas);
        }
      }
    },
    [draft.views, getActiveIntakeSignal, refAnchors, t, updateSlotPreviewUrl]
  );

  // Slot 3: Validated A4 Multi-Pose Turnaround Sheet Slicer
  const handleUploadMultiPoseA4 = useCallback(
    async (file: File) => {
      const signal = getActiveIntakeSignal();
      try {
        const { slots } = await splitMultiPoseSheetBlob(file, 512, {
          maxDimension: 2048,
          maxBytes: DEFAULT_MAX_INTAKE_IMAGE_BYTES,
          signal,
        });
        if (!isModalOpenRef.current || signal.aborted) return;
        if (slots.length < 2) {
          setNotice({ text: t('v4MultiPoseSingleWarn'), tone: 'amber' });
          return;
        }

        const ticket = scopeEpochGuard.captureTicket('scope');
        const persistedSlots: RigViewSlot[] = [];
        const slotBlobs = new Map<CharacterViewAngle, Blob>();

        await withTransientBlobLease(
          async (lease) => {
            const createdKeys: string[] = [];
            for (const s of slots) {
              if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
                throw new DOMException('Aborted', 'AbortError');
              }
              const prevKey = latestDraftRef.current.views[s.angle]?.blobKey;
              if (prevKey) {
                lease.pinExistingKey(prevKey);
              }
              const sBlob = parseRasterDataUrlToBlob(s.dataUrl);
              const blobKey = await lease.saveLeasedBlob(sBlob);
              if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
                throw new DOMException('Aborted', 'AbortError');
              }
              createdKeys.push(blobKey);
              slotBlobs.set(s.angle, sBlob);
              persistedSlots.push({ ...s, blobKey });
            }
            if (!ticket.isCurrentScope() || signal.aborted || !isModalOpenRef.current) {
              throw new DOMException('Aborted', 'AbortError');
            }
            for (const k of createdKeys) {
              stagedDraftBlobKeysRef.current.add(k);
            }
            lease.commit();
          },
          { scope: ticket.activeScope, rollbackOnError: true }
        );

        if (!isModalOpenRef.current || signal.aborted) return;

        for (const [ang, b] of slotBlobs.entries()) {
          updateSlotPreviewUrl(`view:${ang}`, b);
        }

        if (persistedSlots.some((s) => s.angle === 'front')) {
          userOverrodeCreatureRef.current = false;
        }
        setDraft((prev) => {
          const nextViews = { ...prev.views };
          for (const s of persistedSlots) {
            nextViews[s.angle] = s;
          }
          return {
            ...prev,
            views: nextViews,
            updatedAt: Date.now(),
          };
        });
        setPreviewAngleDeg(45);
        soundEngine.click(1.24);
        setNotice({ text: `✓ ${persistedSlots.length} ${t('v4MultiPoseSuccess')}`, tone: 'ok' });
      } catch (err) {
        if (isMediaIntakeAbortError(err) || err instanceof StaleScopeEpochError) return;
        if (isModalOpenRef.current) {
          const key =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : err instanceof MediaIntakeError
                ? mediaErrorToTranslationKey(err)
                : 'v4MultiPoseSingleWarn';
          setNotice({ text: t(key), tone: 'amber' });
        }
      }
    },
    [getActiveIntakeSignal, t, updateSlotPreviewUrl]
  );

  // Light-Table Tracing Canvas handlers
  const openTracePad = useCallback(
    (angle: Exclude<CharacterViewAngle, 'front'>, underlayUrl: string | null = null) => {
      setTracingAngle(angle);
      setTraceUnderlayUrl(underlayUrl ?? draft.views.front?.dataUrl ?? null);
      setTraceTool('pen');
      traceHistoryRef.current = [];
      if (traceInitTimerRef.current !== null) {
        clearTimeout(traceInitTimerRef.current);
      }
      traceInitTimerRef.current = setTimeout(() => {
        traceInitTimerRef.current = null;
        if (!isModalOpenRef.current) return;
        const c = traceCanvasRef.current;
        if (!c) return;
        const ctx = c.getContext('2d');
        if (!ctx) return;
        ctx.clearRect(0, 0, c.width, c.height);
        const existingUrl = !underlayUrl ? draft.views[angle]?.dataUrl : null;
        if (existingUrl) {
          void decodeSafeRasterUrlToCanvas(existingUrl, 512, getActiveIntakeSignal())
            .then((imgCanvas) => {
              if (isModalOpenRef.current && traceCanvasRef.current === c) {
                ctx.drawImage(imgCanvas, 0, 0, c.width, c.height);
              }
              releaseCanvasMemory(imgCanvas);
            })
            .catch(() => {});
        }
      }, 30);
    },
    [draft.views, getActiveIntakeSignal]
  );

  const getTraceCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = traceCanvasRef.current;
    if (!c) return { x: 0, y: 0 };
    const rect = c.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / Math.max(1, rect.width)) * c.width,
      y: ((e.clientY - rect.top) / Math.max(1, rect.height)) * c.height,
    };
  };

  const onTraceDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = traceCanvasRef.current;
    const ctx = c?.getContext('2d', { willReadFrequently: true });
    if (!c || !ctx) return;
    safeSetPointerCapture(c, e.pointerId);
    traceHistoryRef.current.push(ctx.getImageData(0, 0, c.width, c.height));
    if (traceHistoryRef.current.length > 20) traceHistoryRef.current.shift();
    traceDrawingRef.current = true;
    const pt = getTraceCoords(e);
    traceLastPtRef.current = pt;
    ctx.save();
    ctx.globalCompositeOperation = traceTool === 'eraser' ? 'destination-out' : 'source-over';
    ctx.fillStyle = '#1C1917';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, traceTool === 'eraser' ? 14 : traceNibBold ? 5.5 : 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  const onTraceMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!traceDrawingRef.current) return;
    const c = traceCanvasRef.current;
    const ctx = c?.getContext('2d');
    const prev = traceLastPtRef.current;
    if (!c || !ctx || !prev) return;
    const pt = getTraceCoords(e);
    ctx.save();
    ctx.globalCompositeOperation = traceTool === 'eraser' ? 'destination-out' : 'source-over';
    ctx.strokeStyle = '#1C1917';
    ctx.lineWidth = traceTool === 'eraser' ? 28 : traceNibBold ? 11 : 6.4;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    ctx.restore();
    traceLastPtRef.current = pt;
  };

  const onTraceUp = () => {
    traceDrawingRef.current = false;
    traceLastPtRef.current = null;
  };

  const handleSaveTracedAngle = async () => {
    const c = traceCanvasRef.current;
    if (!c || !tracingAngle) return;
    const targetAngle = tracingAngle;
    const signal = getActiveIntakeSignal();
    try {
      const aligned = alignViewCanvasToReference(c, refAnchors, targetAngle, 'traced_drawing', 512);
      const tracedBlob = parseRasterDataUrlToBlob(aligned.dataUrl);
      const blobKey = await persistSingleLeasedRigBlob(
        tracedBlob,
        latestDraftRef.current.views[targetAngle]?.blobKey,
        signal,
        isModalOpenRef,
        stagedDraftBlobKeysRef.current
      );
      if (!isModalOpenRef.current || signal.aborted) return;
      updateSlotPreviewUrl(`view:${targetAngle}`, tracedBlob);
      setDraft((prev) => ({
        ...prev,
        views: { ...prev.views, [targetAngle]: { ...aligned, blobKey } },
        updatedAt: Date.now(),
      }));
      setPreviewAngleDeg(targetAngle === 'side' ? 90 : targetAngle === 'back' ? 180 : 45);
      setTracingAngle(null);
      setTraceUnderlayUrl(null);
      soundEngine.click(1.2);
    } catch (err) {
      if (isMediaIntakeAbortError(err) || err instanceof StaleScopeEpochError) return;
      if (isModalOpenRef.current) {
        setNotice({ text: t(mediaErrorToTranslationKey(err)), tone: 'amber' });
      }
    }
  };

  const handleCancelAiDraft = useCallback(() => {
    aiRequestSeqRef.current++;
    modalIntakeAbortRef.current?.abort();
    modalIntakeAbortRef.current = new AbortController();
    setAiBusy(false);
  }, []);

  // Optional AI Side-Profile Guide handler
  const handleRunAiDraft = async (mode: 'trace' | 'style_lock') => {
    const frontUrl = draft.views.front?.dataUrl;
    if (!frontUrl || !aiDrawerAngle) return;
    const reqSeq = ++aiRequestSeqRef.current;
    const signal = getActiveIntakeSignal();
    setAiBusy(true);
    setNotice(null);
    let aiCanvas: HTMLCanvasElement | null = null;
    let frontCanvas: HTMLCanvasElement | null = null;
    let cleanAi: HTMLCanvasElement | null = null;
    let styledAi: HTMLCanvasElement | null = null;
    try {
      const res = await requestAiSideProfileGuide({
        frontDataUrl: frontUrl,
        creatureClass: draft.creatureClass,
        targetAngle: aiDrawerAngle,
        byokGeminiKey: byokKey.trim() || undefined,
        locale,
        signal,
      });
      if (!isModalOpenRef.current || signal.aborted || aiRequestSeqRef.current !== reqSeq) return;
      if (!res.ok || !res.imageDataUrl) {
        setShowByokInput(true);
        const dict = TRANSLATIONS[locale] as unknown as Record<string, string>;
        if (
          (res.code === 'missing_key' ||
            res.code === 'no_api_key' ||
            res.code === 'unauthorized' ||
            res.code === 'ai_unavailable' ||
            res.code === 'http_503') &&
          dict?.['v4AiMissingKeyNotice']
        ) {
          setNotice({ text: dict['v4AiMissingKeyNotice'], tone: 'amber' });
          return;
        }
        const noticeKey: TranslationKey =
          res.code === 'daily_limit' ||
          res.code === 'budget_capped' ||
          res.code === 'monthly_budget_capped' ||
          res.code === 'daily_quota_exceeded'
            ? 'v4AiLimitNotice'
            : res.code === 'network_error'
              ? 'cloudErrNetworkOffline'
              : res.code === 'auth_expired'
                ? 'cloudErrAuthExpired'
                : res.code === 'session_user_mismatch'
                  ? 'cloudErrSessionMismatch'
                  : res.code === 'invalid_image'
                    ? 'intakeErrCorruptDecode'
                    : 'cloudErrServerGeneric';
        setNotice({
          text:
            noticeKey === 'v4AiLimitNotice'
              ? t('v4AiLimitNotice')
              : `${t(noticeKey)} · ${t('rigShowApiKey')}`,
          tone: 'amber',
        });
        return;
      }

      // Validate AI dataUrl through strict raster gate before any decode/DOM insertion
      aiCanvas = await decodeSafeRasterUrlToCanvas(res.imageDataUrl, MODAL_VIEW_MAX_DECODE_DIM, signal);
      if (!isModalOpenRef.current || signal.aborted) return;

      if (mode === 'trace') {
        const safeGuideUrl = aiCanvas.toDataURL('image/png');
        const target = aiDrawerAngle;
        setAiDrawerAngle(null);
        openTracePad(target, safeGuideUrl);
        return;
      }

      frontCanvas = await decodeSafeRasterUrlToCanvas(frontUrl, MODAL_VIEW_MAX_DECODE_DIM, signal);
      if (!isModalOpenRef.current || signal.aborted) return;

      cleanAi = prepareCharacterCanvas(aiCanvas, { maxDim: 768 }).canvas;
      styledAi = applyStyleLockToCanvas(cleanAi, frontCanvas, 0.78);
      const alignedSlot = alignViewCanvasToReference(styledAi, refAnchors, aiDrawerAngle, 'ai_style_locked', 512);
      const styledBlob = parseRasterDataUrlToBlob(alignedSlot.dataUrl);
      updateSlotPreviewUrl('ai:pending', styledBlob);

      setPendingAiApproval({
        angle: aiDrawerAngle,
        rawUrl: res.imageDataUrl,
        styledUrl: slotPreviewUrlsRef.current.get('ai:pending') ?? alignedSlot.dataUrl,
        styledBlob,
        styledSlot: alignedSlot,
        cached: res.cached,
      });
    } catch (err) {
      if (!isMediaIntakeAbortError(err) && isModalOpenRef.current) {
        setNotice({ text: t(mediaErrorToTranslationKey(err)), tone: 'amber' });
      }
    } finally {
      if (styledAi && styledAi !== cleanAi) releaseCanvasMemory(styledAi);
      if (cleanAi && cleanAi !== aiCanvas) releaseCanvasMemory(cleanAi);
      releaseCanvasMemory(aiCanvas);
      releaseCanvasMemory(frontCanvas);
      if (isModalOpenRef.current && aiRequestSeqRef.current === reqSeq) setAiBusy(false);
    }
  };

  // Tab 2: < 1 ms Joint Pin Dragging, Scissors Slit, & Region/Weight Brush
  const getJointUV = (e: React.PointerEvent<HTMLElement>) => {
    const box = jointSurfaceRef.current?.getBoundingClientRect();
    if (!box) return { x: 0.5, y: 0.5 };
    return {
      x: Math.max(0.02, Math.min(0.98, (e.clientX - box.left) / Math.max(1, box.width))),
      y: Math.max(0.02, Math.min(0.98, (e.clientY - box.top) / Math.max(1, box.height))),
    };
  };

  const handleJointPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const uv = getJointUV(e);
    if (jointTool === 'scissors') {
      safeSetPointerCapture(e.currentTarget, e.pointerId);
      setPendingSlitStart(uv);
      setPendingSlitCur(uv);
    } else if (jointTool === 'paint') {
      safeSetPointerCapture(e.currentTarget, e.pointerId);
      isPaintingRef.current = true;
      const stroke: WeightStroke = {
        region: activePaintRegion,
        x: Number(uv.x.toFixed(4)),
        y: Number(uv.y.toFixed(4)),
        radius: paintBrushRadius,
        strength: 0.9,
      };
      livePaintStrokesRef.current = [stroke];
      setLivePaintStrokes([stroke]);
    }
  };

  const handleJointPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const uv = getJointUV(e);
    if (draggingPinId) {
      const next = {
        id: draggingPinId,
        x: Number(uv.x.toFixed(4)),
        y: Number(uv.y.toFixed(4)),
      };
      livePinOverrideRef.current = next;
      setLivePinOverride(next);
    } else if (pendingSlitStart) {
      setPendingSlitCur(uv);
    } else if (isPaintingRef.current && jointTool === 'paint') {
      const curList = livePaintStrokesRef.current;
      const last = curList[curList.length - 1];
      if (!last || Math.hypot(uv.x - last.x, uv.y - last.y) >= Math.max(0.014, paintBrushRadius * 0.25)) {
        const nextStroke: WeightStroke = {
          region: activePaintRegion,
          x: Number(uv.x.toFixed(4)),
          y: Number(uv.y.toFixed(4)),
          radius: paintBrushRadius,
          strength: 0.9,
        };
        const updated = [...curList, nextStroke];
        livePaintStrokesRef.current = updated;
        setLivePaintStrokes(updated);
      }
    }
  };

  const handleJointPointerUp = () => {
    if (draggingPinId) {
      const committed = livePinOverrideRef.current;
      setDraggingPinId(null);
      setLivePinOverride(null);
      livePinOverrideRef.current = null;
      if (committed) {
        const spec = CANONICAL_JOINT_PINS.find((p) => p.id === committed.id);
        setDraft((prev) => {
          const cleaned = { ...(prev.jointOverrides ?? {}) };
          if (spec?.legacyId) delete cleaned[spec.legacyId];
          cleaned[committed.id] = { x: committed.x, y: committed.y };
          return {
            ...prev,
            jointOverrides: cleaned,
            updatedAt: Date.now(),
          };
        });
        soundEngine.click(1.08);
      }
    }

    if (pendingSlitStart && pendingSlitCur) {
      const dist = Math.hypot(pendingSlitCur.x - pendingSlitStart.x, pendingSlitCur.y - pendingSlitStart.y);
      if (dist > 0.04) {
        const nextLine: CustomSlitLine = {
          x0: pendingSlitStart.x,
          y0: pendingSlitStart.y,
          x1: pendingSlitCur.x,
          y1: pendingSlitCur.y,
        };
        setDraft((prev) => ({
          ...prev,
          customSlitLines: [...(prev.customSlitLines ?? []).slice(-7), nextLine],
          updatedAt: Date.now(),
        }));
        soundEngine.click(1.16);
      }
      setPendingSlitStart(null);
      setPendingSlitCur(null);
    }

    if (isPaintingRef.current) {
      isPaintingRef.current = false;
      const added = livePaintStrokesRef.current;
      livePaintStrokesRef.current = [];
      setLivePaintStrokes([]);
      if (added.length > 0) {
        setDraft((prev) => ({
          ...prev,
          weightStrokes: [...(prev.weightStrokes ?? []), ...added].slice(-240),
          updatedAt: Date.now(),
        }));
        soundEngine.click(1.12);
      }
    }
  };

  // Slot 4: Validated Custom Mouth Sprite Upload (`mediaIntakeGate.ts` + `withTransientBlobLease`)
  const handleUploadCustomMouth = useCallback(
    async (file: File, mouthKey: CustomMouthKey) => {
      const signal = getActiveIntakeSignal();
      let rawCanvas: HTMLCanvasElement | null = null;
      let clean: HTMLCanvasElement | null = null;
      try {
        const decoded = await validateAndNormalizeImageFile(file, MODAL_MOUTH_MAX_DECODE_DIM, signal);
        rawCanvas = decoded.canvas;
        if (!isModalOpenRef.current || signal.aborted) return;

        const prepared = prepareCharacterCanvas(rawCanvas, { maxDim: 256 });
        clean = prepared.canvas;
        if (prepared.empty) {
          setNotice({ text: t('intakeErrEmptyFile'), tone: 'amber' });
          return;
        }

        const encoded = await encodeCanvasToCloudSafeBlob(clean, {
          hasAlpha: true,
          signal,
        });
        const blobKey = await persistSingleLeasedRigBlob(
          encoded.blob,
          latestDraftRef.current.faceSprites?.mouthBlobKeys?.[mouthKey],
          signal,
          isModalOpenRef,
          stagedDraftBlobKeysRef.current
        );
        if (!isModalOpenRef.current || signal.aborted) return;

        const url = clean.toDataURL('image/png');
        updateSlotPreviewUrl(`mouth:${mouthKey}`, encoded.blob);
        setDraft((prev) => ({
          ...prev,
          faceSprites: {
            autoInkStyle: true,
            ...(prev.faceSprites ?? {}),
            mouths: {
              ...(prev.faceSprites?.mouths ?? {}),
              [mouthKey]: url,
            },
            mouthBlobKeys: {
              ...(prev.faceSprites?.mouthBlobKeys ?? {}),
              [mouthKey]: blobKey,
            },
          },
          updatedAt: Date.now(),
        }));
        setNotice(null);
        soundEngine.click(1.14);
      } catch (err) {
        if (isMediaIntakeAbortError(err) || err instanceof StaleScopeEpochError) return;
        if (isModalOpenRef.current) {
          const key =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : mediaErrorToTranslationKey(err);
          setNotice({ text: t(key), tone: 'amber' });
        }
      } finally {
        if (clean && clean !== rawCanvas) releaseCanvasMemory(clean);
        releaseCanvasMemory(rawCanvas);
      }
    },
    [getActiveIntakeSignal, t, updateSlotPreviewUrl]
  );

  // Clipboard Paste Intake (routes pasted files through `validateAndNormalizeImageFile`)
  const handleModalPaste = useCallback(
    (e: React.ClipboardEvent<HTMLDivElement>) => {
      const targetEl = e.target as HTMLElement | null;
      if (targetEl && (targetEl.tagName === 'INPUT' || targetEl.tagName === 'TEXTAREA')) return;
      const files = Array.from(e.clipboardData?.files ?? []);
      if (files.length === 0) return;
      e.preventDefault();
      if (activeTabRef.current === 'face') {
        void handleUploadCustomMouth(files[0], mouthTargetRef.current);
      } else if (files.length === 1 && !draft.views[singleSlotTargetRef.current]) {
        void handleUploadSlotFile(files[0], singleSlotTargetRef.current);
      } else {
        void handleUploadBatchPhotos(files);
      }
    },
    [draft.views, handleUploadBatchPhotos, handleUploadCustomMouth, handleUploadSlotFile]
  );

  const handleCommitMasterRigSave = useCallback(async () => {
    if (savingRig) return;
    setSavingRig(true);
    const signal = getActiveIntakeSignal();
    try {
      soundEngine.click(1.2);
      const { rig: finalRig, scope, authEpoch } = await ensureAllMasterRigBlobsPersisted(
        latestDraftRef.current,
        pendingSlotBlobsRef.current,
        signal,
        isModalOpenRef,
        stagedDraftBlobKeysRef.current
      );
      if (!isModalOpenRef.current || signal.aborted) return;
      savedCommittedRef.current = true;
      const finalKeys = collectRigBlobKeys(finalRig);
      const initialKeys = initialBlobKeysRef.current;
      const targetScope = modalScopeRef.current;
      const stagedSnapshot = Array.from(stagedDraftBlobKeysRef.current);
      stagedDraftBlobKeysRef.current.clear();
      for (const key of stagedSnapshot) {
        if (!finalKeys.has(key) && !initialKeys.has(key)) {
          void deleteBlobInExactScope(targetScope, key).catch(() => {});
        }
      }
      initialBlobKeysRef.current = new Set([...initialKeys, ...finalKeys]);
      if (bindToProjectHero) {
        bindMasterRigToStoreAndProject(finalRig, scope, authEpoch);
      }
      await Promise.resolve(onSave(finalRig));
    } catch (err) {
      if (isMediaIntakeAbortError(err) || err instanceof StaleScopeEpochError) return;
      if (isModalOpenRef.current) {
        const key =
          err instanceof StorageQuotaError
            ? 'storageQuotaExceededDesc'
            : mediaErrorToTranslationKey(err);
        setNotice({ text: t(key), tone: 'amber' });
      }
    } finally {
      if (isModalOpenRef.current) {
        setSavingRig(false);
      }
    }
  }, [bindToProjectHero, getActiveIntakeSignal, onSave, savingRig, t]);

  if (!open) return null;

  const maxCalibH = 388;
  const maxCalibW = 332;
  const aspect = Math.max(0.45, Math.min(1.6, frontDims.w / Math.max(1, frontDims.h)));
  const fitW = Math.round(Math.min(maxCalibW, maxCalibH * aspect));
  const fitH = Math.round(fitW / aspect);

  const activeBadgePinId = draggingPinId ?? hoveredPinId ?? selectedPinId;
  const frontDisplaySrc = slotPreviewUrls['view:front'] ?? draft.views.front?.dataUrl;

  const modalNode = (
    <div
      onClick={handleRequestClose}
      className="fixed inset-0 z-[9999] flex items-center justify-center p-2 sm:p-3 bg-black/75 backdrop-blur-sm"
    >
      <div
        ref={modalDialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="char-master-modal-title"
        onPaste={handleModalPaste}
        onClick={(e) => e.stopPropagation()}
        className="relative w-full max-w-3xl max-h-[calc(100dvh-1rem)] flex flex-col rounded-2xl bg-desk-panel/95 border border-ink-brass/40 shadow-2xl overflow-hidden text-desk-text"
      >
        {/* 4 Validated Hidden File Inputs */}
        <input
          ref={singleSlotInputRef}
          type="file"
          accept={SAFE_IMAGE_ACCEPT}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            resetFileInput(e.currentTarget);
            if (f) void handleUploadSlotFile(f, singleSlotTargetRef.current);
          }}
        />
        <input
          ref={batchPhotosInputRef}
          type="file"
          accept={SAFE_IMAGE_ACCEPT}
          multiple
          className="hidden"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            resetFileInput(e.currentTarget);
            if (files.length > 0) void handleUploadBatchPhotos(files);
          }}
        />
        <input
          ref={multiSheetInputRef}
          type="file"
          accept={SAFE_IMAGE_ACCEPT}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            resetFileInput(e.currentTarget);
            if (f) void handleUploadMultiPoseA4(f);
          }}
        />
        <input
          ref={mouthInputRef}
          type="file"
          accept={SAFE_IMAGE_ACCEPT}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            resetFileInput(e.currentTarget);
            if (f) void handleUploadCustomMouth(f, mouthTargetRef.current);
          }}
        />

        {/* HEADER + LIVE 360° PREVIEW */}
        <div className="px-4 py-2.5 border-b border-desk-border/80 bg-desk-surface/60 shrink-0">
          <div className="flex items-center justify-between gap-2 mb-2">
            <div className="flex items-center gap-2 min-w-0">
              <Sparkles className="w-4 h-4 text-ink-brass shrink-0" />
              <h2 id="char-master-modal-title" className="text-sm sm:text-base font-bold tracking-tight truncate">
                {t('v4ModalTitle')}
              </h2>
              <span
                className={`px-2 py-0.5 rounded-full text-[11px] font-bold shrink-0 ${
                  viewCount >= 3
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/40'
                    : 'bg-ink-brass/15 text-ink-brass border border-ink-brass/35'
                }`}
              >
                {viewCount >= 3 ? `${t('v4Ready360')} (${viewCount}/4)` : `${viewCount}/4`}
              </span>
              {autoRigReport ? (
                <span className="px-2.5 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/40 text-xs font-bold text-emerald-200 shrink-0">
                  {tf('rigAutoSetupReadyBadge', { score: autoRigReport.quality.overallScore })}
                </span>
              ) : (
                <span className="px-2.5 py-0.5 rounded-full bg-white/5 border border-desk-border text-xs font-semibold text-desk-muted shrink-0">
                  {t('rigAutoSetupPreparing')}
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={handleRequestClose}
              className="min-w-[40px] min-h-[40px] p-1.5 rounded-lg inline-flex items-center justify-center text-desk-muted hover:text-desk-text hover:bg-white/5 transition-colors"
              aria-label={t('exportCloseAria')}
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="flex flex-col sm:flex-row items-center gap-3">
            {/* Compact Backlit Live 360° Preview */}
            <div className="relative w-24 h-24 sm:w-28 sm:h-28 shrink-0 rounded-xl bg-[#F8F4EC] border border-ink-brass/40 shadow-inner overflow-hidden flex items-center justify-center">
              <canvas ref={previewCanvasRef} width={160} height={160} className="w-full h-full block" />
              <span className="absolute bottom-1 right-1.5 px-1.5 py-0.5 rounded bg-neutral-950/75 text-[11px] font-mono text-ink-brass">
                {previewAngleDeg > 0 ? `+${previewAngleDeg}°` : `${previewAngleDeg}°`}
              </span>
            </div>

            <div className="flex-1 w-full min-w-0 space-y-1.5">
              <div>
                <div className="flex items-center justify-between text-[11px] font-semibold mb-1">
                  <span className="text-desk-muted">{t('v4TurnPreviewLabel')}</span>
                  <div className="flex items-center gap-1">
                    {[
                      { label: '0°', val: 0 },
                      { label: '45°', val: 45 },
                      { label: '90°', val: 90 },
                      { label: '180°', val: 180 },
                      { label: '-90°', val: -90 },
                    ].map((s) => (
                      <button
                        key={s.label}
                        type="button"
                        onClick={() => setPreviewAngleDeg(s.val)}
                        className={`px-1.5 py-0.5 rounded text-[11px] font-bold transition-colors ${
                          Math.abs(previewAngleDeg - s.val) <= 8
                            ? 'bg-ink-brass text-neutral-950'
                            : 'bg-white/5 text-desk-muted hover:text-desk-text'
                        }`}
                      >
                        {s.label}
                      </button>
                    ))}
                  </div>
                </div>
                <input
                  type="range"
                  min={-180}
                  max={180}
                  step={3}
                  value={previewAngleDeg}
                  onChange={(e) => setPreviewAngleDeg(Number(e.target.value))}
                  className="w-full accent-ink-brass h-1.5 rounded-lg cursor-pointer"
                />
              </div>

              <div>
                <div className="text-[11px] font-semibold text-desk-muted mb-1">
                  {t('v4CreatureTypeLabel')}
                </div>
                <div className="flex flex-wrap gap-1">
                  {CREATURE_OPTIONS.map((c) => {
                    const active = draft.creatureClass === c.id;
                    return (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => {
                          soundEngine.click(1.1);
                          userOverrodeCreatureRef.current = true;
                          setDraft((prev) => ({
                            ...prev,
                            creatureClass: c.id,
                            updatedAt: Date.now(),
                          }));
                        }}
                        className={`px-2 py-0.5 rounded-full text-[11px] font-bold inline-flex items-center gap-1 transition-all ${
                          active
                            ? 'bg-ink-brass text-neutral-950 shadow'
                            : 'bg-white/5 border border-desk-border text-desk-muted hover:text-desk-text hover:border-ink-brass/40'
                        }`}
                      >
                        <span>{c.icon}</span>
                        <span>{t(c.key)}</span>
                      </button>
                    );
                  })}
                </div>
                {autoRigReport && (
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-xs text-desk-muted">
                    <span>
                      {tf('rigAutoSetupDetails', {
                        creature: t(
                          CREATURE_OPTIONS.find((o) => o.id === draft.creatureClass)?.key ??
                            CREATURE_OPTIONS.find((o) => o.id === autoRigReport.quality.detectedCreatureClass)?.key ??
                            'v4CreatureHumanoid'
                        ),
                        chains: autoRigReport.quality.secondaryChainCount,
                        props: autoRigReport.quality.rigidPropCount,
                      })}
                    </span>
                    {autoRigReport.quality.warnings.length > 0 && (
                      <span className="px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-400/35 text-xs font-semibold text-amber-200">
                        {t(
                          autoRigReport.quality.warnings[0] === 'low_contrast'
                            ? 'rigAutoWarnContrast'
                            : autoRigReport.quality.warnings[0] === 'merged_limbs'
                              ? 'rigAutoWarnMerged'
                              : autoRigReport.quality.warnings[0] === 'clipped_extremity'
                                ? 'rigAutoWarnClipped'
                                : 'rigAutoWarnTiny'
                        )}
                      </span>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* 4 CLEAN TABS */}
        <div className="px-3 sm:px-4 pt-1.5 border-b border-desk-border flex items-center gap-0.5 sm:gap-1 bg-desk-panel overflow-x-auto shrink-0">
          {(
            [
              { id: 'angles', label: t('v4TabAngles') },
              { id: 'joints', label: t('v4TabJoints') },
              { id: 'face', label: t('v4TabFace') },
              { id: 'audit3d', label: t('rig3dAuditTabLabel') },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              data-testid={tab.id === 'audit3d' ? 'rig3d-audit-tab' : undefined}
              onClick={() => {
                soundEngine.click(1.06);
                setActiveTab(tab.id);
              }}
              className={`px-2.5 sm:px-3 py-1.5 text-[11px] sm:text-xs font-bold border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                activeTab === tab.id
                  ? 'border-ink-brass text-ink-brass'
                  : 'border-transparent text-desk-muted hover:text-desk-text'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* BODY CONTENT */}
        <div className="flex-1 overflow-y-auto p-3 sm:p-4 space-y-3">
          {notice && (
            <div
              className={`px-3 py-2 rounded-xl text-xs font-semibold flex items-center justify-between gap-2 border ${
                notice.tone === 'ok'
                  ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200'
                  : notice.tone === 'amber'
                    ? 'bg-amber-500/15 border-amber-400/40 text-amber-200'
                    : 'bg-white/5 border-desk-border text-desk-text'
              }`}
            >
              <span>{notice.text}</span>
              <button type="button" onClick={() => setNotice(null)} className="opacity-70 hover:opacity-100">
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* ================= TAB 1: 2.5D ANGLES ================= */}
          {activeTab === 'angles' && !tracingAngle && (
            <div
              className="space-y-3"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const files = Array.from(e.dataTransfer.files ?? []);
                if (files.length > 0) void handleUploadBatchPhotos(files);
              }}
            >
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {ANGLE_CARDS.map(({ angle, labelKey, yawSnap }) => {
                  const slot = draft.views[angle];
                  const slotDisplayUrl = slotPreviewUrls[`view:${angle}`] ?? slot?.dataUrl;
                  const isFront = angle === 'front';
                  return (
                    <div
                      key={angle}
                      onDragOver={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        const dropped = Array.from(e.dataTransfer.files ?? []);
                        if (dropped.length === 1) {
                          void handleUploadSlotFile(dropped[0], angle);
                        } else if (dropped.length > 1) {
                          void handleUploadBatchPhotos(dropped);
                        }
                      }}
                      className={`rounded-xl border p-2 flex flex-col gap-2 transition-all ${
                        slot
                          ? 'bg-desk-surface/75 border-ink-brass/45'
                          : 'bg-desk-surface/35 border-desk-border/80'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-[11px] font-bold">{t(labelKey)}</span>
                        {slot ? (
                          <span
                            className={`px-1.5 py-0.5 rounded-full text-[11px] font-bold ${
                              isFront
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : 'bg-ink-brass/20 text-ink-brass'
                            }`}
                          >
                            {isFront
                              ? `✓ ${t('v4BadgeOriginal')}`
                              : slot.source === 'traced_drawing'
                                ? `✓ ${t('v4BadgeTraced')}`
                                : '✓'}
                          </span>
                        ) : (
                          <span className="text-[11px] text-desk-muted">{t('v4BadgeOptional')}</span>
                        )}
                      </div>

                      <button
                        type="button"
                        onClick={() => {
                          if (slot) {
                            setPreviewAngleDeg(yawSnap);
                          } else if (!isFront) {
                            singleSlotTargetRef.current = angle;
                            singleSlotInputRef.current?.click();
                          }
                        }}
                        className="relative aspect-square w-full rounded-lg bg-[#F8F4EC] border border-black/10 overflow-hidden flex items-center justify-center group"
                      >
                        {slot && slotDisplayUrl ? (
                          <img
                            src={slotDisplayUrl}
                            alt={t(labelKey)}
                            className="w-full h-full object-contain p-1.5"
                          />
                        ) : (
                          <div className="flex flex-col items-center gap-1 text-neutral-500 group-hover:text-neutral-800">
                            <Upload className="w-5 h-5" />
                            <span className="text-[11px] font-bold">+</span>
                          </div>
                        )}
                      </button>

                      {isFront ? (
                        <button
                          type="button"
                          onClick={() => {
                            singleSlotTargetRef.current = 'front';
                            singleSlotInputRef.current?.click();
                          }}
                          className="w-full py-1 rounded-lg bg-white/5 hover:bg-white/10 border border-desk-border text-[11px] font-bold inline-flex items-center justify-center gap-1"
                        >
                          <Upload className="w-3 h-3 text-ink-brass" />
                          {t('v4BtnUpload')}
                        </button>
                      ) : (
                        <div className="space-y-1">
                          <div className="grid grid-cols-2 gap-1">
                            <button
                              type="button"
                              onClick={() => {
                                singleSlotTargetRef.current = angle;
                                singleSlotInputRef.current?.click();
                              }}
                              className="py-1 rounded-lg bg-white/5 hover:bg-white/10 border border-desk-border text-[11px] font-bold inline-flex items-center justify-center gap-1"
                            >
                              <Upload className="w-3 h-3 text-ink-brass" />
                              {t('v4BtnUpload')}
                            </button>
                            <button
                              type="button"
                              onClick={() => openTracePad(angle)}
                              className="py-1 rounded-lg bg-white/5 hover:bg-white/10 border border-desk-border text-[11px] font-bold inline-flex items-center justify-center gap-1"
                            >
                              <Pencil className="w-3 h-3 text-ink-brass" />
                              {t('v4BtnDrawOnDesk')}
                            </button>
                          </div>

                          <div className="flex items-center gap-1">
                            {(angle === 'side' || angle === 'back') && (
                              <button
                                type="button"
                                onClick={() => {
                                  soundEngine.click(1.1);
                                  updateSlotPreviewUrl('ai:pending', null);
                                  setAiDrawerAngle((cur) => (cur === angle ? null : angle));
                                  setPendingAiApproval(null);
                                }}
                                className={`flex-1 py-1 rounded-lg text-[11px] font-bold inline-flex items-center justify-center gap-1 border transition-colors ${
                                  aiDrawerAngle === angle
                                    ? 'bg-amber-500/25 border-amber-400/60 text-amber-200'
                                    : 'bg-ink-brass/10 hover:bg-ink-brass/20 border-ink-brass/30 text-ink-brass'
                                }`}
                              >
                                <Sparkles className="w-3 h-3" />
                                {t('v4BtnAiDraft')}
                              </button>
                            )}
                            {slot && (
                              <button
                                type="button"
                                onClick={() => {
                                  updateSlotPreviewUrl(`view:${angle}`, null);
                                  cancelRigChannel(`master-cache:${draft.id}:${angle}`);
                                  cancelRigChannel(`master-prewarm:${draft.id}:${angle}`);
                                  setDraft((prev) => {
                                    const next = { ...prev.views };
                                    delete next[angle];
                                    return { ...prev, views: next, updatedAt: Date.now() };
                                  });
                                }}
                                className="p-1 rounded-lg bg-white/5 hover:bg-red-500/20 text-desk-muted hover:text-red-300 border border-desk-border"
                                title={t('v4BtnRemove')}
                                aria-label={t('v4BtnRemove')}
                              >
                                <Trash2 className="w-3 h-3" />
                              </button>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => batchPhotosInputRef.current?.click()}
                  className="py-2 px-3 rounded-xl bg-ink-brass/15 hover:bg-ink-brass/25 border border-ink-brass/45 text-ink-brass text-xs font-bold inline-flex items-center justify-center gap-2 transition-colors"
                >
                  <Upload className="w-4 h-4 shrink-0" />
                  <span>{t('v4BtnMultiPhotos')}</span>
                </button>
                <button
                  type="button"
                  onClick={() => multiSheetInputRef.current?.click()}
                  className="py-2 px-3 rounded-xl bg-white/5 hover:bg-white/10 border border-desk-border hover:border-ink-brass/45 text-desk-text text-xs font-bold inline-flex items-center justify-center gap-2 transition-colors"
                >
                  <FileSpreadsheet className="w-4 h-4 text-ink-brass shrink-0" />
                  <span>{t('v4BtnMultiPoseShort')}</span>
                </button>
              </div>

              {aiDrawerAngle && (
                <div className="rounded-xl border border-amber-400/40 bg-amber-950/25 p-3 space-y-2.5">
                  <div className="flex items-start gap-2 text-xs text-amber-200">
                    <ShieldCheck className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
                    <span className="font-semibold">{t('v4AiShieldNotice')}</span>
                  </div>

                  {!pendingAiApproval ? (
                    <div className="space-y-2">
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        <button
                          type="button"
                          disabled={aiBusy}
                          onClick={() => void handleRunAiDraft('trace')}
                          className="py-2 px-3 rounded-xl bg-emerald-600/85 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-bold inline-flex items-center justify-center gap-1.5 shadow transition-colors"
                        >
                          <Pencil className="w-3.5 h-3.5 shrink-0" />
                          <span>{aiBusy ? t('v4AiGenerating') : t('v4AiTraceModeBtn')}</span>
                        </button>
                        <button
                          type="button"
                          disabled={aiBusy}
                          onClick={() => void handleRunAiDraft('style_lock')}
                          className="py-2 px-3 rounded-xl bg-white/10 hover:bg-white/15 disabled:opacity-50 border border-white/20 text-desk-text text-xs font-bold inline-flex items-center justify-center gap-1.5 transition-colors"
                        >
                          <Sparkles className="w-3.5 h-3.5 text-ink-brass shrink-0" />
                          <span>{aiBusy ? t('v4AiGenerating') : t('v4AiStyleLockBtn')}</span>
                        </button>
                      </div>

                      {aiBusy && (
                        <div className="flex items-center justify-end">
                          <button
                            type="button"
                            onClick={handleCancelAiDraft}
                            className="px-3 py-1 rounded-lg bg-white/10 hover:bg-white/15 border border-white/20 text-xs font-bold text-desk-text inline-flex items-center gap-1 transition-colors"
                          >
                            <X className="w-3.5 h-3.5" />
                            <span>{t('v4AiRejectBtn')}</span>
                          </button>
                        </div>
                      )}

                      <div className="pt-1">
                        <button
                          type="button"
                          onClick={() => setShowByokInput((v) => !v)}
                          className="text-[11px] text-desk-muted hover:text-ink-brass inline-flex items-center gap-1"
                        >
                          <KeyRound className="w-3 h-3" />
                          <span>{showByokInput ? t('rigHideApiKey') : t('rigShowApiKey')}</span>
                        </button>
                        {showByokInput && (
                          <input
                            type="password"
                            value={byokKey}
                            onChange={(e) => {
                              setByokKey(e.target.value);
                              setSavedByokGeminiKey(e.target.value);
                            }}
                            placeholder={t('rigApiKeyPlaceholder')}
                            className="mt-1.5 w-full px-2.5 py-1.5 rounded-lg bg-black/30 border border-desk-border text-xs text-desk-text"
                          />
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      <div className="text-xs font-bold text-ink-brass">{t('v4AiApproveTitle')}</div>
                      <div className="grid grid-cols-2 gap-2.5">
                        <div className="rounded-lg bg-[#F8F4EC] p-2 text-center">
                          <div className="text-[11px] font-bold text-neutral-700 mb-1">{t('v4BadgeOriginal')}</div>
                          <img
                            src={frontDisplaySrc}
                            alt="Front"
                            className="w-full h-36 object-contain"
                          />
                        </div>
                        <div className="rounded-lg bg-[#F8F4EC] p-2 text-center">
                          <div className="text-[11px] font-bold text-neutral-700 mb-1">
                            {pendingAiApproval.angle === 'back' ? t('v4SlotBack') : t('v4SlotSide')}
                          </div>
                          <img
                            src={pendingAiApproval.styledUrl}
                            alt="Draft"
                            className="w-full h-36 object-contain"
                          />
                        </div>
                      </div>
                      <div className="flex items-center justify-end gap-2">
                        <button
                          type="button"
                          disabled={approvingAi}
                          onClick={() => {
                            updateSlotPreviewUrl('ai:pending', null);
                            setPendingAiApproval(null);
                          }}
                          className="px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 disabled:opacity-50 text-xs font-bold"
                        >
                          {t('v4AiRejectBtn')}
                        </button>
                        <button
                          type="button"
                          disabled={approvingAi}
                          onClick={() => {
                            if (approvingAiRef.current || !pendingAiApproval) return;
                            approvingAiRef.current = true;
                            setApprovingAi(true);
                            const { angle, styledSlot, styledBlob } = pendingAiApproval;
                            updateSlotPreviewUrl('ai:pending', null);
                            void (async () => {
                              try {
                                let finalSlot = styledSlot;
                                if (styledBlob) {
                                  const blobKey = await persistSingleLeasedRigBlob(
                                    styledBlob,
                                    latestDraftRef.current.views[angle]?.blobKey,
                                    getActiveIntakeSignal(),
                                    isModalOpenRef,
                                    stagedDraftBlobKeysRef.current
                                  );
                                  if (!isModalOpenRef.current) return;
                                  finalSlot = { ...styledSlot, blobKey };
                                  updateSlotPreviewUrl(`view:${angle}`, styledBlob);
                                }
                                setDraft((prev) => ({
                                  ...prev,
                                  views: { ...prev.views, [angle]: finalSlot },
                                  updatedAt: Date.now(),
                                }));
                                setPreviewAngleDeg(angle === 'back' ? 180 : 90);
                                setPendingAiApproval(null);
                                setAiDrawerAngle(null);
                                soundEngine.click(1.22);
                              } catch (err) {
                                if (!isMediaIntakeAbortError(err) && isModalOpenRef.current) {
                                  setNotice({ text: t(mediaErrorToTranslationKey(err)), tone: 'amber' });
                                }
                              } finally {
                                approvingAiRef.current = false;
                                if (isModalOpenRef.current) setApprovingAi(false);
                              }
                            })();
                          }}
                          className="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-bold inline-flex items-center gap-1"
                        >
                          <Check className="w-3.5 h-3.5" />
                          {t('v4AiApproveBtn')}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* ================= LIGHT-TABLE TRACING CANVAS ================= */}
          {activeTab === 'angles' && tracingAngle && (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold text-ink-brass">{t('v4TraceTitle')}</span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => setTraceTool('pen')}
                    className={`px-2 py-1 rounded-lg text-[11px] font-bold inline-flex items-center gap-1 ${
                      traceTool === 'pen' ? 'bg-ink-brass text-neutral-950' : 'bg-white/5 text-desk-muted'
                    }`}
                  >
                    <Pencil className="w-3 h-3" /> {t('toolGpen')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setTraceTool('eraser')}
                    className={`px-2 py-1 rounded-lg text-[11px] font-bold inline-flex items-center gap-1 ${
                      traceTool === 'eraser' ? 'bg-ink-brass text-neutral-950' : 'bg-white/5 text-desk-muted'
                    }`}
                  >
                    <Eraser className="w-3 h-3" /> {t('toolEraser')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setTraceNibBold((v) => !v)}
                    className="px-2 py-1 rounded-lg bg-white/5 text-[11px] font-bold text-desk-muted hover:text-desk-text"
                  >
                    {traceNibBold ? t('thickNib') : t('thinNib')}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const prevImg = traceHistoryRef.current.pop();
                      const ctx = traceCanvasRef.current?.getContext('2d');
                      if (prevImg && ctx) ctx.putImageData(prevImg, 0, 0);
                    }}
                    className="p-1.5 rounded-lg bg-white/5 text-desk-muted hover:text-desk-text"
                    title={t('undoShort')}
                  >
                    <Undo2 className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const c = traceCanvasRef.current;
                      const ctx = c?.getContext('2d');
                      if (c && ctx) ctx.clearRect(0, 0, c.width, c.height);
                    }}
                    className="px-2 py-1 rounded-lg bg-white/5 text-[11px] font-bold text-desk-muted hover:text-red-300"
                  >
                    {t('v4TraceClear')}
                  </button>
                </div>
              </div>

              <div className="relative mx-auto w-full max-w-[336px] max-h-[min(50vh,380px)] aspect-square rounded-xl bg-[#FAF6ED] border-2 border-ink-brass/50 overflow-hidden shadow-inner">
                {traceUnderlayUrl && (
                  <img
                    src={traceUnderlayUrl}
                    alt="Reference Guide"
                    className="absolute inset-0 w-full h-full object-contain pointer-events-none opacity-25"
                    style={{ filter: 'sepia(1) hue-rotate(175deg) saturate(2.2)' }}
                  />
                )}
                {[
                  { v: refAnchors.headTopV, lbl: t('rigLandmarkHead') },
                  { v: refAnchors.eyeLineV, lbl: t('rigLandmarkEye') },
                  { v: refAnchors.shoulderV, lbl: t('rigLandmarkShoulder') },
                  { v: refAnchors.hipV, lbl: t('rigLandmarkHip') },
                  { v: refAnchors.soleV, lbl: t('rigLandmarkSole') },
                ].map((line) => (
                  <div
                    key={line.lbl}
                    className="absolute left-0 right-0 border-t border-dashed border-sky-500/60 pointer-events-none flex justify-end pr-1.5"
                    style={{ top: `${Math.round(line.v * 100)}%` }}
                  >
                    <span className="text-[11px] font-bold text-sky-600/80 -mt-3 bg-[#FAF6ED]/80 px-1 rounded">
                      {line.lbl}
                    </span>
                  </div>
                ))}
                <canvas
                  ref={traceCanvasRef}
                  width={512}
                  height={512}
                  onPointerDown={onTraceDown}
                  onPointerMove={onTraceMove}
                  onPointerUp={onTraceUp}
                  onPointerCancel={onTraceUp}
                  className="relative z-10 w-full h-full block touch-none cursor-crosshair"
                />
              </div>

              <div className="flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => {
                    traceHistoryRef.current = [];
                    setTracingAngle(null);
                    setTraceUnderlayUrl(null);
                  }}
                  className="px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-xs font-bold"
                >
                  {t('v4TraceCancel')}
                </button>
                <button
                  type="button"
                  onClick={() => void handleSaveTracedAngle()}
                  className="px-4 py-1.5 rounded-lg bg-ink-brass text-neutral-950 text-xs font-bold inline-flex items-center gap-1 shadow"
                >
                  <Check className="w-3.5 h-3.5" />
                  {t('v4TraceApply')}
                </button>
              </div>
            </div>
          )}

          {/* ================= TAB 2: 2-COLUMN UNCLIPPED CALIBRATOR ================= */}
          {activeTab === 'joints' && (
            <div className="grid grid-cols-1 md:grid-cols-[minmax(0,344px)_1fr] gap-3 items-start">
              <div className="flex flex-col items-center justify-center rounded-xl bg-desk-surface/45 border border-desk-border p-2">
                <div
                  ref={jointSurfaceRef}
                  onPointerDown={handleJointPointerDown}
                  onPointerMove={handleJointPointerMove}
                  onPointerUp={handleJointPointerUp}
                  onPointerCancel={handleJointPointerUp}
                  style={{ width: `${fitW}px`, height: `${fitH}px` }}
                  className={`relative max-w-full max-h-[min(52vh,400px)] rounded-xl bg-[#FAF6ED] border border-ink-brass/50 overflow-hidden select-none touch-none shadow-inner ${
                    jointTool === 'scissors' || jointTool === 'paint' ? 'cursor-crosshair' : 'cursor-default'
                  }`}
                >
                  {frontDisplaySrc && (
                    <img
                      src={frontDisplaySrc}
                      alt="Calibration"
                      className="w-full h-full block pointer-events-none"
                    />
                  )}

                  <svg
                    viewBox="0 0 100 100"
                    className="absolute inset-0 w-full h-full pointer-events-none"
                    preserveAspectRatio="none"
                  >
                    {displayedWeightStrokes.map((st, idx) => {
                      const regSpec = PAINT_REGIONS.find((r) => r.region === st.region) ?? PAINT_REGIONS[0];
                      return (
                        <circle
                          key={`ws-${idx}`}
                          cx={st.x * 100}
                          cy={st.y * 100}
                          r={st.radius * 100}
                          fill={regSpec.color}
                          fillOpacity={jointTool === 'paint' ? 0.34 : 0.16}
                        />
                      );
                    })}

                    {jointTool === 'pin' &&
                      SKELETON_BONE_LINKS.map(([aId, bId]) => {
                        const a = effectiveJointPositions[aId];
                        const b = effectiveJointPositions[bId];
                        if (!a || !b) return null;
                        return (
                          <line
                            key={`${aId}-${bId}`}
                            x1={a.x * 100}
                            y1={a.y * 100}
                            x2={b.x * 100}
                            y2={b.y * 100}
                            stroke="#1C1917"
                            strokeOpacity="0.42"
                            strokeWidth="0.95"
                            strokeLinecap="round"
                          />
                        );
                      })}

                    {(draft.customSlitLines ?? []).map((ln, i) => (
                      <line
                        key={`slit-${i}`}
                        x1={ln.x0 * 100}
                        y1={ln.y0 * 100}
                        x2={ln.x1 * 100}
                        y2={ln.y1 * 100}
                        stroke="#E11D48"
                        strokeWidth="1.4"
                        strokeDasharray="2.5 2"
                      />
                    ))}
                    {pendingSlitStart && pendingSlitCur && (
                      <line
                        x1={pendingSlitStart.x * 100}
                        y1={pendingSlitStart.y * 100}
                        x2={pendingSlitCur.x * 100}
                        y2={pendingSlitCur.y * 100}
                        stroke="#FB7185"
                        strokeWidth="1.6"
                        strokeDasharray="2 1.5"
                      />
                    )}
                  </svg>

                  {jointTool === 'pin' &&
                    CANONICAL_JOINT_PINS.map((pin) => {
                      const pos = effectiveJointPositions[pin.id] ?? { x: 0.5, y: 0.5 };
                      const isActive = activeBadgePinId === pin.id;
                      const labelText = localizePinOrPartLabel(pin.labelTr, locale);
                      return (
                        <div
                          key={pin.id}
                          style={{
                            left: `${pos.x * 100}%`,
                            top: `${pos.y * 100}%`,
                          }}
                          className={`absolute -translate-x-1/2 -translate-y-1/2 ${
                            isActive ? 'z-30' : pin.primary ? 'z-20' : 'z-10'
                          }`}
                        >
                          <button
                            type="button"
                            onPointerEnter={() => setHoveredPinId(pin.id)}
                            onPointerLeave={() => setHoveredPinId((cur) => (cur === pin.id ? null : cur))}
                            onFocus={() => setSelectedPinId(pin.id)}
                            onPointerDown={(e) => {
                              e.stopPropagation();
                              if (jointSurfaceRef.current) {
                                safeSetPointerCapture(jointSurfaceRef.current, e.pointerId);
                              }
                              setSelectedPinId(pin.id);
                              setDraggingPinId(pin.id);
                              livePinOverrideRef.current = { id: pin.id, x: pos.x, y: pos.y };
                            }}
                            aria-label={labelText}
                            className={`rounded-full border-2 shadow-md transition-transform cursor-grab active:cursor-grabbing ${
                              isActive
                                ? 'w-5 h-5 bg-rose-500 border-white scale-110'
                                : pin.primary
                                  ? 'w-4 h-4 bg-ink-brass border-neutral-950 hover:scale-125'
                                  : 'w-3.5 h-3.5 bg-amber-300/95 border-neutral-900 hover:scale-125'
                            }`}
                          />
                          {isActive && (
                            <span
                              className={`pointer-events-none absolute left-1/2 -translate-x-1/2 px-2 py-0.5 rounded-md bg-neutral-950/90 text-[#FAF6ED] text-[11px] font-bold whitespace-nowrap shadow ${
                                pos.y < 0.14 ? 'top-5' : '-top-6'
                              }`}
                            >
                              {labelText}
                            </span>
                          )}
                        </div>
                      );
                    })}
                </div>
              </div>

              <div className="space-y-3 min-w-0">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setJointTool('pin')}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-bold inline-flex items-center gap-1.5 transition-colors ${
                      jointTool === 'pin'
                        ? 'bg-ink-brass text-neutral-950 shadow'
                        : 'bg-white/5 text-desk-muted hover:text-desk-text'
                    }`}
                  >
                    <Move className="w-3.5 h-3.5" />
                    {t('v4JointToolPin')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setJointTool('scissors')}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-bold inline-flex items-center gap-1.5 transition-colors ${
                      jointTool === 'scissors'
                        ? 'bg-rose-500 text-white shadow'
                        : 'bg-white/5 text-desk-muted hover:text-desk-text'
                    }`}
                  >
                    <Scissors className="w-3.5 h-3.5" />
                    {t('v4JointToolScissors')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setJointTool('paint')}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-bold inline-flex items-center gap-1.5 transition-colors ${
                      jointTool === 'paint'
                        ? 'bg-emerald-500 text-neutral-950 shadow'
                        : 'bg-white/5 text-desk-muted hover:text-desk-text'
                    }`}
                  >
                    <Paintbrush className="w-3.5 h-3.5" />
                    {t('v4JointToolPaint' as TranslationKey)}
                  </button>
                </div>

                <p className="text-xs text-desk-muted leading-relaxed">
                  {jointTool === 'pin'
                    ? t('v4JointHintPin')
                    : jointTool === 'scissors'
                      ? t('v4JointHintScissors')
                      : t('v4JointHintPaint' as TranslationKey)}
                </p>

                {jointTool === 'pin' && (
                  <div className="rounded-xl bg-desk-surface/55 border border-desk-border p-2.5 space-y-2">
                    <div className="grid grid-cols-2 gap-1">
                      {CANONICAL_JOINT_PINS.map((pin) => {
                        const isSel = selectedPinId === pin.id;
                        return (
                          <button
                            key={pin.id}
                            type="button"
                            onClick={() => setSelectedPinId(pin.id)}
                            className={`px-2 py-1 rounded-lg text-[11px] font-bold text-left truncate border transition-colors ${
                              isSel
                                ? 'bg-ink-brass/20 border-ink-brass text-ink-brass'
                                : 'bg-white/5 border-transparent text-desk-muted hover:text-desk-text'
                            }`}
                          >
                            {localizePinOrPartLabel(pin.labelTr, locale)}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {jointTool === 'paint' && (
                  <div className="rounded-xl bg-desk-surface/55 border border-desk-border p-3 space-y-2.5">
                    <div className="grid grid-cols-2 gap-1.5">
                      {PAINT_REGIONS.map((reg) => {
                        const active = activePaintRegion === reg.region;
                        return (
                          <button
                            key={reg.region}
                            type="button"
                            onClick={() => setActivePaintRegion(reg.region)}
                            className={`px-2.5 py-1.5 rounded-lg text-[11px] font-bold inline-flex items-center gap-2 border transition-colors ${
                              active
                                ? 'bg-white/15 border-ink-brass text-desk-text shadow-sm'
                                : 'bg-white/5 border-desk-border text-desk-muted hover:text-desk-text'
                            }`}
                          >
                            <span
                              className="w-2.5 h-2.5 rounded-full shrink-0"
                              style={{ backgroundColor: reg.color }}
                            />
                            <span className="truncate">{localizePinOrPartLabel(reg.labelTr, locale)}</span>
                          </button>
                        );
                      })}
                    </div>

                    <div>
                      <div className="flex items-center justify-between text-[11px] font-semibold text-desk-muted mb-1">
                        <span>{t('v4PaintBrushSize' as TranslationKey)}</span>
                        <span className="font-mono text-desk-text">{Math.round(paintBrushRadius * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min={0.03}
                        max={0.16}
                        step={0.01}
                        value={paintBrushRadius}
                        onChange={(e) => setPaintBrushRadius(Number(e.target.value))}
                        className="w-full accent-emerald-400 h-1.5 cursor-pointer"
                      />
                    </div>

                    <button
                      type="button"
                      disabled={(draft.weightStrokes?.length ?? 0) === 0}
                      onClick={() => {
                        soundEngine.click(0.96);
                        setDraft((prev) => ({
                          ...prev,
                          weightStrokes: undefined,
                          updatedAt: Date.now(),
                        }));
                      }}
                      className="w-full py-1.5 px-2.5 rounded-lg bg-white/5 hover:bg-white/10 disabled:opacity-40 border border-desk-border text-[11px] font-bold inline-flex items-center justify-center gap-1.5 text-desk-muted hover:text-desk-text"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      {t('v4PaintClear' as TranslationKey)}
                    </button>
                  </div>
                )}

                <button
                  type="button"
                  onClick={() => {
                    soundEngine.click(1.0);
                    setLivePinOverride(null);
                    livePinOverrideRef.current = null;
                    setLivePaintStrokes([]);
                    livePaintStrokesRef.current = [];
                    setDraft((prev) => ({
                      ...prev,
                      jointOverrides: undefined,
                      customSlitLines: undefined,
                      weightStrokes: undefined,
                      updatedAt: Date.now(),
                    }));
                  }}
                  className="w-full py-2 px-3 rounded-xl bg-white/5 hover:bg-white/10 border border-desk-border text-xs font-bold inline-flex items-center justify-center gap-1.5 text-desk-muted hover:text-desk-text"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  {t('v4JointReset')}
                </button>
              </div>
            </div>
          )}

          {/* ================= TAB 3: FACE & MOUTH ================= */}
          {activeTab === 'face' && (
            <div className="space-y-3">
              <label className="flex items-start gap-3 p-3 rounded-xl bg-desk-surface/65 border border-ink-brass/35 cursor-pointer">
                <input
                  type="checkbox"
                  checked={draft.faceSprites?.autoInkStyle ?? true}
                  onChange={(e) =>
                    setDraft((prev) => ({
                      ...prev,
                      faceSprites: {
                        ...(prev.faceSprites ?? { autoInkStyle: true }),
                        autoInkStyle: e.target.checked,
                      },
                      updatedAt: Date.now(),
                    }))
                  }
                  className="mt-1 accent-ink-brass"
                />
                <div>
                  <div className="text-xs font-bold flex items-center gap-1.5">
                    <Smile className="w-4 h-4 text-ink-brass" />
                    {t('v4FaceAutoLabel')}
                  </div>
                  <p className="text-[11px] text-desk-muted mt-0.5">{t('v4FaceAutoDesc')}</p>
                </div>
              </label>

              <div className="space-y-2">
                <p className="text-xs text-desk-muted">{t('v4FaceCustomDesc')}</p>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                  {MOUTH_KEYS.map((m) => {
                    const customUrl = draft.faceSprites?.mouths?.[m.id];
                    const mouthDisplayUrl = slotPreviewUrls[`mouth:${m.id}`] ?? customUrl;
                    return (
                      <div
                        key={m.id}
                        onDragOver={(e) => e.preventDefault()}
                        onDrop={(e) => {
                          e.preventDefault();
                          const f = e.dataTransfer.files?.[0];
                          if (f) void handleUploadCustomMouth(f, m.id);
                        }}
                        className="rounded-xl border border-desk-border bg-desk-surface/40 p-2 flex flex-col items-center gap-1.5"
                      >
                        <span className="text-[11px] font-bold">{m.labelKey ? t(m.labelKey) : m.literal}</span>
                        <div className="w-16 h-12 rounded-lg bg-[#FAF6ED] border border-black/10 flex items-center justify-center overflow-hidden">
                          {customUrl && mouthDisplayUrl ? (
                            <img
                              src={mouthDisplayUrl}
                              alt={m.labelKey ? t(m.labelKey) : m.literal}
                              className="w-full h-full object-contain p-1"
                            />
                          ) : (
                            <span className="text-[11px] text-neutral-500">{t('rigAutoBadge')}</span>
                          )}
                        </div>
                        <div className="flex items-center gap-1 w-full">
                          <button
                            type="button"
                            onClick={() => {
                              mouthTargetRef.current = m.id;
                              mouthInputRef.current?.click();
                            }}
                            className="flex-1 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-[11px] font-bold"
                          >
                            {t('v4BtnUpload')}
                          </button>
                          {customUrl && (
                            <button
                              type="button"
                              onClick={() => {
                                updateSlotPreviewUrl(`mouth:${m.id}`, null);
                                setDraft((prev) => {
                                  const nextMouths = { ...(prev.faceSprites?.mouths ?? {}) };
                                  const nextMouthKeys = { ...(prev.faceSprites?.mouthBlobKeys ?? {}) };
                                  delete nextMouths[m.id];
                                  delete nextMouthKeys[m.id];
                                  return {
                                    ...prev,
                                    faceSprites: {
                                      ...(prev.faceSprites ?? {}),
                                      autoInkStyle: prev.faceSprites?.autoInkStyle ?? true,
                                      mouths: nextMouths,
                                      mouthBlobKeys: nextMouthKeys,
                                    },
                                    updatedAt: Date.now(),
                                  };
                                });
                              }}
                              className="p-1 rounded-lg bg-white/5 hover:bg-red-500/20 text-desk-muted hover:text-red-300"
                              aria-label={t('v4BtnRemove')}
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
          {/* ================= TAB 4: 3D RIG AUDIT ================= */}
          {activeTab === 'audit3d' && (
            <div className="space-y-3" data-testid="rig3d-audit-panel">
              <div className="rounded-xl bg-desk-surface/65 border border-ink-brass/35 p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-500/15 border border-emerald-400/40 text-emerald-300 text-[11px] font-bold">
                    <ShieldCheck className="w-3.5 h-3.5" />
                    {t('rig3dZeroTemplateBadge')}
                  </span>
                  <button
                    type="button"
                    data-testid="rig3d-audit-run-btn"
                    disabled={audit3dState.loading}
                    onClick={() => {
                      soundEngine.click(1.1);
                      setAudit3dRunNonce((n) => n + 1);
                    }}
                    className="px-3 py-1.5 rounded-lg bg-ink-brass text-neutral-950 text-xs font-extrabold inline-flex items-center gap-1.5 hover:brightness-110 disabled:opacity-60"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    {t('rig3dAuditRunBtn')}
                  </button>
                </div>
                <p className="text-xs text-desk-muted leading-relaxed">{t('rig3dAuditSummary')}</p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-[240px_1fr] gap-3 items-start">
                <div
                  ref={audit3dStageRef}
                  data-testid="rig3d-audit-stage"
                  className="w-full aspect-[4/3] rounded-xl bg-neutral-950 border border-ink-brass/40 overflow-hidden flex items-center justify-center relative"
                />

                <div className="rounded-xl bg-desk-surface/55 border border-desk-border p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-desk-muted font-semibold">{t('rig3dHudVram')}</span>
                    <span className="font-mono font-bold text-desk-text">
                      {audit3dState.telemetry
                        ? `${audit3dState.telemetry.vramMb.toFixed(2)} / ${audit3dState.telemetry.maxVramMb} MB`
                        : '—'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-desk-muted font-semibold">{t('rig3dHudDrawCalls')}</span>
                    <span className="font-mono font-bold text-desk-text">
                      {audit3dState.telemetry
                        ? `${audit3dState.telemetry.drawCalls} / ${audit3dState.telemetry.maxDrawCalls}`
                        : '—'}
                    </span>
                  </div>
                  <div className="pt-1 border-t border-desk-border flex flex-wrap items-center gap-2">
                    <span
                      className={`px-2.5 py-1 rounded-full text-[11px] font-bold ${
                        audit3dState.valid && (audit3dState.telemetry?.withinBudget ?? true)
                          ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/40'
                          : 'bg-amber-500/20 text-amber-200 border border-amber-400/40'
                      }`}
                    >
                      {audit3dState.valid && (audit3dState.telemetry?.withinBudget ?? true)
                        ? t('rig3dHudBudgetOk')
                        : t('rig3dHudBudgetOver')}
                    </span>
                    {audit3dState.meta && (
                      <span className="font-mono text-[11px] text-desk-muted">
                        {audit3dState.meta.meshStats.deformZoneQuadPercent}% Quad ·{' '}
                        {audit3dState.meta.meshStats.cleftSeparationMm.toFixed(1)} mm
                      </span>
                    )}
                  </div>
                  {audit3dState.reason && (
                    <p className="text-[11px] text-amber-200">{audit3dState.reason}</p>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* FOOTER */}
        <div className="px-4 py-2.5 border-t border-desk-border bg-desk-surface/60 flex items-center justify-end gap-2 shrink-0">
          <button
            type="button"
            onClick={handleRequestClose}
            className="px-3.5 py-2 rounded-xl bg-white/5 hover:bg-white/10 text-xs font-bold transition-colors"
          >
            {t('v4Cancel')}
          </button>
          <button
            type="button"
            disabled={savingRig}
            onClick={() => void handleCommitMasterRigSave()}
            className="px-4 py-2 rounded-xl bg-ink-brass hover:brightness-110 disabled:opacity-60 text-neutral-950 text-xs font-extrabold inline-flex items-center gap-1.5 shadow transition-all active:scale-95"
          >
            <Check className="w-4 h-4" />
            {t('v4SaveApply')}
          </button>
        </div>
      </div>
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(modalNode, document.body) : modalNode;
}

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioLines,
  Clapperboard,
  Download,
  Film,
  Grid,
  Image as ImageIcon,
  Layers,
  Mic,
  Plus,
  Radio,
  Redo2,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Undo2,
  Upload,
  Volume2,
  VolumeX,
  Wand2,
  X,
} from 'lucide-react';
import {
  hasNonStarterUserFrames,
  hasUserArtworkForStudio,
  isSampleHeroMeshRig,
  pickPreferredMeshRig,
  useStudioStore,
} from '../../store/useStudioStore';
import {
  localizeActorName,
  translate,
  useT,
  useTFmt,
  type TranslationKey,
} from '../../i18n/translations';
import { safeSetPointerCapture } from '../../utils/pointerCapture';
import { useModalA11y } from '../../hooks/useModalA11y';
import type { MeshFrameOffsets, MeshPin, MeshWarpRig } from '../../types/studio';
import type { FilmEmotionId } from '../../types/film';
import {
  applyPinEditToFrames,
  archetypeToPinTemplate,
  createAnatomyMeshPins,
  createMeshPinsFromAutoRigReport,
  createPinTemplate,
  generateMeshPresetFrames,
  getMeshStageLayout,
  renderMeshWarpFrame,
  smoothRecordedMeshFrames,
  type MeshPresetId,
  type PinTemplateId,
  type PuppetBackdropId,
} from '../../engine/meshWarpEngine';
import type { VoiceEffectId } from '../../engine/liveAudioStudio';
import {
  ensureCachedRigPackAsync,
  erasePaperPocketAtPointRGBA,
  getOrBuildCachedRigPack,
  prepareCharacterCanvas,
} from '../../engine/characterIntakeEngine';
import { renderFrameComposite } from '../../engine/frameComposite';
import {
  canvasToPngBlob,
  getActiveStorageScope,
  KeyedBitmapLeaseBag,
  loadBlob,
  makeId,
  markProjectDirtyInTab,
  saveAllProjectsForScope,
  StorageQuotaError,
  withTransientBlobLease,
} from '../../engine/db';
import {
  decodeValidatedImageToCanvas,
  encodeCanvasToCloudSafeBlob,
  isMediaIntakeAbortError,
  MediaIntakeError,
  mediaErrorToTranslationKey,
  releaseCanvasMemory,
  resetFileInput,
  sniffAndValidateImageHeader,
} from '../../engine/mediaIntakeGate';
import {
  audioVideoErrorToTranslationKey,
  isMediaAudioVideoAbortError,
  MediaAudioVideoError,
  sniffAndValidateAudioBlob,
} from '../../engine/mediaAudioVideoGate';
import {
  acquireManagedUserMedia,
  classifyMediaCaptureError,
  mediaFailureToTranslationKey,
  pickSupportedMediaRecorderMime,
  stopMediaStreamSafely,
  type ManagedMediaLease,
} from '../../engine/mediaCaptureGuard';
import {
  analyzeAndStoreAudio,
  decodeAudioBlobToMonoPCM,
  isAudioBufferSilent,
  renderAudioTrackOffline,
  StudioAudioPlayer,
} from '../../engine/audioEngine';
import { synthesizeCartoonDialogueWav } from '../../engine/filmMocapLipSync';
import { createSampleMeshWarpRig } from '../../engine/starterPresets';
import { drawKagitSealStamp, triggerDownload } from '../../engine/exportEngine';
import {
  encodeFramesToMp4WebCodecs,
  ExportCancelledError,
  isExportCancelledError,
  pickBestMediaRecorderFormat,
} from '../../engine/videoExportEngine';
import { runGifEncode } from '../../engine/paperWorkerClient';
import { soundEngine } from '../../engine/soundEngine';
import { KeycapButton } from '../ui/KeycapButton';
import { MotionPlayIcon } from '../ui/AnimatedStudioIcons';
import { ToggleLeverSwitch } from '../ui/Studio3DControls';
import {
  countRigViews,
  createMasterRigFromFront,
  VIEW_ANGLE_ORDER,
  type CharacterMasterRig,
  type CustomEyeKey,
  type CustomMouthKey,
  type RigViewSlot,
} from '../../types/masterRig';
import { extractViewAnchorsFromCanvas } from '../../engine/turnaroundSlicer';
import {
  disposeMasterRigRuntimeCache,
  MasterRigRuntimeCache,
  renderMasterRigCharacter,
} from '../../engine/viewRigBlender';
import {
  analyzeDrawingAnatomyFromPixels,
  evaluateCartoonDancePose,
} from '../../engine/cartoonMotionEngine';
import {
  buildRiggedCharacterPackAsync,
  type RiggedCharacterPack,
} from '../../engine/skeletonSkinEngine';
import { analyzeAutoRigAsync, cancelRigChannel } from '../../engine/rigWorkerClient';
import type { UniversalCreatureClass } from '../../engine/conformingMeshEngine';
import type { AutoRigReport } from '../../engine/autoRigSetupEngine';
import { UNIVERSAL_CREATURE_CATALOG } from '../../engine/universalCreatureRig';
import { lazyWithRetry } from '../../engine/lazyWithRetry';
import { ModalErrorBoundary } from '../ui/ModalErrorBoundary';

const CharacterMasterModal = lazyWithRetry(
  'CharacterMasterModal',
  () => import('../rig/CharacterMasterModal')
);

const MAX_UNDO = 25;

const CREATURE_LABEL_KEYS: Record<UniversalCreatureClass, TranslationKey> = {
  humanoid: 'v4CreatureHumanoid',
  quadruped: 'v4CreatureQuadruped',
  avian_winged: 'v4CreatureAvian',
  aquatic_fish: 'v4CreatureAquatic',
  serpentine_tentacle: 'v4CreatureSerpentine',
  biped_tailed: 'v4CreatureBipedTailed',
  amorphous_vehicle: 'v4CreatureAmorphous',
};

const _asyncRigPackMap = new WeakMap<HTMLCanvasElement, RiggedCharacterPack>();
const _asyncRigPackInFlight = new WeakMap<HTMLCanvasElement, Promise<RiggedCharacterPack | null>>();

async function blobToDataUrl(blob: Blob): Promise<string> {
  if (typeof FileReader !== 'undefined') {
    return new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result ?? ''));
      reader.onerror = () => reject(reader.error ?? new Error('Failed to read blob as data URL'));
      reader.readAsDataURL(blob);
    });
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  const mime = blob.type || 'image/png';
  return `data:${mime};base64,${btoa(bin)}`;
}

async function dataUrlToValidatedBlob(dataUrl: string, signal?: AbortSignal): Promise<Blob | null> {
  const m = /^data:(image\/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=\s]+)$/i.exec(dataUrl.trim());
  if (!m) return null;
  const mime = m[1].toLowerCase();
  const cleanB64 = m[2].replace(/\s+/g, '');
  let binary: string;
  try {
    binary = atob(cleanB64);
  } catch {
    return null;
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i) & 0xff;
  }
  const blob = new Blob([bytes], { type: mime });
  await sniffAndValidateImageHeader(blob, { signal });
  return blob;
}

async function hydrateMasterRigFromBlobs(
  rig: CharacterMasterRig,
  signal?: AbortSignal
): Promise<CharacterMasterRig> {
  let mutated = false;
  const nextViews: CharacterMasterRig['views'] = { ...rig.views };

  for (const angle of VIEW_ANGLE_ORDER) {
    if (signal?.aborted) return rig;
    const slot = rig.views[angle];
    if (!slot) continue;
    if (!slot.dataUrl && slot.blobKey) {
      const blob = await loadBlob(slot.blobKey);
      if (blob) {
        const dataUrl = await blobToDataUrl(blob);
        if (dataUrl) {
          nextViews[angle] = { ...slot, dataUrl };
          mutated = true;
        }
      }
    }
  }

  let nextFace = rig.faceSprites;
  if (rig.faceSprites) {
    const fs = rig.faceSprites;
    const mouths: Partial<Record<CustomMouthKey, string>> = { ...(fs.mouths ?? {}) };
    const eyes: Partial<Record<CustomEyeKey, string>> = { ...(fs.eyes ?? {}) };
    let faceMutated = false;

    if (fs.mouthBlobKeys) {
      for (const [mk, bKey] of Object.entries(fs.mouthBlobKeys) as Array<[CustomMouthKey, string | undefined]>) {
        if (signal?.aborted) return rig;
        if (bKey && !mouths[mk]) {
          const blob = await loadBlob(bKey);
          if (blob) {
            mouths[mk] = await blobToDataUrl(blob);
            faceMutated = true;
          }
        }
      }
    }

    if (fs.eyeBlobKeys) {
      for (const [ek, bKey] of Object.entries(fs.eyeBlobKeys) as Array<[CustomEyeKey, string | undefined]>) {
        if (signal?.aborted) return rig;
        if (bKey && !eyes[ek]) {
          const blob = await loadBlob(bKey);
          if (blob) {
            eyes[ek] = await blobToDataUrl(blob);
            faceMutated = true;
          }
        }
      }
    }

    if (faceMutated) {
      mutated = true;
      nextFace = {
        ...fs,
        ...(Object.keys(mouths).length > 0 ? { mouths } : {}),
        ...(Object.keys(eyes).length > 0 ? { eyes } : {}),
      };
    }
  }

  return mutated
    ? {
        ...rig,
        views: nextViews,
        ...(nextFace ? { faceSprites: nextFace } : {}),
      }
    : rig;
}

function prewarmSourceRigPackAsync(
  srcCanvas: HTMLCanvasElement
): Promise<RiggedCharacterPack | null> {
  const ready = _asyncRigPackMap.get(srcCanvas);
  if (ready) return Promise.resolve(ready);
  const inflight = _asyncRigPackInFlight.get(srcCanvas);
  if (inflight) return inflight;
  const sctx = srcCanvas.getContext('2d', { willReadFrequently: true });
  if (!sctx) {
    const syncPack = getOrBuildCachedRigPack(srcCanvas);
    _asyncRigPackMap.set(srcCanvas, syncPack);
    return Promise.resolve(syncPack);
  }
  const rgba = sctx.getImageData(0, 0, srcCanvas.width, srcCanvas.height).data;
  const anatomy = analyzeDrawingAnatomyFromPixels(rgba, srcCanvas.width, srcCanvas.height);
  const job: Promise<RiggedCharacterPack | null> = buildRiggedCharacterPackAsync(
    srcCanvas,
    anatomy,
    {
      channelKey: 'mesh-warp-stage-front',
    }
  )
    .then((pack) => {
      _asyncRigPackMap.set(srcCanvas, pack);
      return pack;
    })
    .catch(() => {
      _asyncRigPackInFlight.delete(srcCanvas);
      return null;
    })
    .finally(() => {
      _asyncRigPackInFlight.delete(srcCanvas);
    });
  _asyncRigPackInFlight.set(srcCanvas, job);
  return job;
}

export default function MeshWarpStage() {
  const t = useT();
  const tf = useTFmt();
  const {
    projects,
    activeProjectId,
    activeFrameIndex,
    locale,
    soundEnabled,
    puppetExportOpen,
    setPuppetExportOpen,
    upsertMeshRig,
    deleteMeshRig,
    bakeRenderedShotToFrames,
    setAudioTrack,
    updateAudioTrack,
    updateFilmGraph,
    setMode,
    notify,
    activeMasterRig,
    setActiveMasterRig,
  } = useStudioStore();

  const project = projects.find((p) => p.id === activeProjectId);
  const meshRigs = project?.meshRigs ?? [];
  const [activeRigId, setActiveRigId] = useState<string | null>(
    () => pickPreferredMeshRig(meshRigs)?.id ?? null
  );
  const activeRig =
    meshRigs.find((r) => r.id === activeRigId) ?? pickPreferredMeshRig(meshRigs);
  const prevRigProjectIdRef = useRef<string | null>(project?.id ?? null);
  const prevNonSampleRigIdsRef = useRef<Set<string>>(
    new Set(meshRigs.filter((r) => !isSampleHeroMeshRig(r)).map((r) => r.id))
  );

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);
  const audioPlayerRef = useRef<StudioAudioPlayer | null>(null);
  const countdownTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Ref-counted `KeyedBitmapLeaseBag` + scoped persistent source canvases (`VETO-S1-10`)
  const bitmapLeaseBagRef = useRef<KeyedBitmapLeaseBag | null>(null);
  const persistentCanvasByKeyRef = useRef<Map<string, HTMLCanvasElement>>(new Map());
  const prevSourceBlobKeyRef = useRef<string | null>(null);
  const pendingAutoRigIdRef = useRef<string | null>(null);
  const pendingAutoRigAbortRef = useRef<AbortController | null>(null);

  // Managed microphone recording state (`acquireManagedUserMedia` + `pickSupportedMediaRecorderMime`)
  const micLeaseRef = useRef<ManagedMediaLease | null>(null);
  const micRecorderRef = useRef<MediaRecorder | null>(null);
  const micAudioCtxRef = useRef<AudioContext | null>(null);
  const micAbortRef = useRef<AbortController | null>(null);
  const micStoppingIntentionallyRef = useRef(false);

  const [rightTab, setRightTab] = useState<'motion' | 'voice' | 'pins'>('motion');
  const [rigFrame, setRigFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [playSpeed, setPlaySpeed] = useState<0.5 | 1 | 1.5>(1);
  const [activePreset, setActivePreset] = useState<MeshPresetId | null>('bounce');
  const [backdrop, setBackdrop] = useState<PuppetBackdropId>('paper');
  const [selectedPinId, setSelectedPinId] = useState<string | null>(null);
  const [toolMode, setToolMode] = useState<'drag' | 'add-pin' | 'mouth' | 'erase-pocket'>('drag');
  const [editScope, setEditScope] = useState<'all' | 'single'>('all');
  const [showMeshGrid, setShowMeshGrid] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [dragOverStage, setDragOverStage] = useState(false);

  // Voice & $0 Type-to-Speak State
  const [micRecording, setMicRecording] = useState(false);
  const [speechText, setSpeechText] = useState('');
  const [voiceTone, setVoiceTone] = useState('Puck');
  const [synthesizing, setSynthesizing] = useState(false);

  // Live Puppeteering REC State (Cancellable + Leak-Free)
  const [liveRecCountdown, setLiveRecCountdown] = useState<number | null>(null);
  const [liveRecording, setLiveRecording] = useState(false);
  const liveRecFramesRef = useRef<MeshFrameOffsets[]>([]);

  // V4 2.5D 360° Multi-Angle Modal & Conditional Yaw Slider + `project.masterRig` Hydration
  const [masterModalOpen, setMasterModalOpen] = useState(false);
  const [modalInitialRig, setModalInitialRig] = useState<CharacterMasterRig | null>(null);
  const [puppetAngleDeg, setPuppetAngleDeg] = useState(0);
  const [autoSetupPending, setAutoSetupPending] = useState(false);
  const [liveAutoRigReport, setLiveAutoRigReport] = useState<AutoRigReport | null>(null);
  const puppetMasterCacheRef = useRef<MasterRigRuntimeCache | null>(null);
  const hydratedMasterSigRef = useRef<string>('');
  const prevProjectIdRef = useRef<string | null>(null);
  const customMouthImagesRef = useRef<Partial<Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>>>({});
  const isMultiAngleMaster = Boolean(activeMasterRig && countRigViews(activeMasterRig) >= 2);

  const getBitmapBag = useCallback((): KeyedBitmapLeaseBag => {
    if (!bitmapLeaseBagRef.current || bitmapLeaseBagRef.current.isDisposed) {
      bitmapLeaseBagRef.current = new KeyedBitmapLeaseBag();
    }
    return bitmapLeaseBagRef.current;
  }, []);

  const getOrCreateScopedSourceCanvas = useCallback(
    (blobKey: string, bmp: ImageBitmap): HTMLCanvasElement => {
      const w = Math.max(1, bmp.width || 1);
      const h = Math.max(1, bmp.height || 1);
      const existing = persistentCanvasByKeyRef.current.get(blobKey);
      if (existing && existing.width === w && existing.height === h) {
        return existing;
      }
      if (existing) {
        const oldPack = _asyncRigPackMap.get(existing);
        if (oldPack) {
          (oldPack as { disposeLazyCanvases?: () => void }).disposeLazyCanvases?.();
          _asyncRigPackMap.delete(existing);
        }
        releaseCanvasMemory(existing);
      }
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      c.getContext('2d', { willReadFrequently: true })?.drawImage(bmp, 0, 0);
      persistentCanvasByKeyRef.current.set(blobKey, c);
      return c;
    },
    []
  );

  const cleanupActiveMicSession = useCallback(() => {
    if (micAbortRef.current) {
      const ctrl = micAbortRef.current;
      micAbortRef.current = null;
      ctrl.abort();
    }
    if (micRecorderRef.current) {
      const rec = micRecorderRef.current;
      micRecorderRef.current = null;
      try {
        rec.ondataavailable = null;
        rec.onstop = null;
        rec.onerror = null;
        if (rec.state !== 'inactive') {
          rec.stop();
        }
      } catch {
        // ignore inactive transition
      }
    }
    if (micAudioCtxRef.current) {
      const actx = micAudioCtxRef.current;
      micAudioCtxRef.current = null;
      void actx.close().catch(() => undefined);
    }
    if (micLeaseRef.current) {
      const lease = micLeaseRef.current;
      micLeaseRef.current = null;
      stopMediaStreamSafely(lease.stream);
      lease.release();
    }
    setMicRecording(false);
  }, []);

  // Retain only active rig's `ImageBitmap` lease, cancel stale worker build & release evicted source canvases
  useEffect(() => {
    const bag = getBitmapBag();
    const key = activeRig?.sourceBlobKey ?? null;
    bag.retainOnlyKeys(key ? [key] : []);

    if (prevSourceBlobKeyRef.current && prevSourceBlobKeyRef.current !== key) {
      if (pendingAutoRigIdRef.current !== activeRigRef.current?.id) {
        pendingAutoRigAbortRef.current?.abort();
        pendingAutoRigAbortRef.current = null;
        pendingAutoRigIdRef.current = null;
        cancelRigChannel('mesh-warp-stage-front');
        cancelRigChannel('mesh-warp-stage-auto-rig');
      }
    }
    prevSourceBlobKeyRef.current = key;

    for (const [k, oldCanvas] of Array.from(persistentCanvasByKeyRef.current.entries())) {
      if (k !== key) {
        const oldPack = _asyncRigPackMap.get(oldCanvas);
        if (oldPack) {
          (oldPack as { disposeLazyCanvases?: () => void }).disposeLazyCanvases?.();
          _asyncRigPackMap.delete(oldCanvas);
        }
        releaseCanvasMemory(oldCanvas);
        persistentCanvasByKeyRef.current.delete(k);
      }
    }
  }, [activeRig?.sourceBlobKey, getBitmapBag]);

  // Hydrate `activeMasterRig` from `project.masterRig` on load/project switch and isolate across projects
  useEffect(() => {
    if (!project) return;
    let cancelled = false;
    const ctrl = new AbortController();

    if (prevProjectIdRef.current !== project.id) {
      const prevMasterId = activeMasterRig?.id;
      prevProjectIdRef.current = project.id;
      if (!project.masterRig) {
        hydratedMasterSigRef.current = `${project.id}:none:0`;
        puppetMasterCacheRef.current?.dispose();
        puppetMasterCacheRef.current = null;
        if (prevMasterId) {
          disposeMasterRigRuntimeCache(prevMasterId);
        }
        setActiveMasterRig(null);
        return () => {
          cancelled = true;
          ctrl.abort();
        };
      }
    }

    if (!project.masterRig) {
      return () => {
        cancelled = true;
        ctrl.abort();
      };
    }

    const sig = `${project.id}:${project.masterRig.id}:${project.masterRig.updatedAt}`;
    if (hydratedMasterSigRef.current === sig) {
      return () => {
        cancelled = true;
        ctrl.abort();
      };
    }
    hydratedMasterSigRef.current = sig;

    void hydrateMasterRigFromBlobs(project.masterRig, ctrl.signal)
      .then((hydrated) => {
        if (cancelled || ctrl.signal.aborted) return;
        setActiveMasterRig(hydrated);
      })
      .catch(() => {
        // Ignore transient hydration error; fallback to front mesh rig
      });

    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [project?.id, project?.masterRig, activeMasterRig?.id, setActiveMasterRig]);

  // Persist `CharacterMasterRig` into IndexedDB blobs (`withTransientBlobLease`) + `project.masterRig` + `activeMasterRig`
  const persistMasterRigToProject = useCallback(
    async (saved: CharacterMasterRig): Promise<CharacterMasterRig> => {
      const persisted = await withTransientBlobLease(
        async (lease) => {
          const nextViews: CharacterMasterRig['views'] = {};
          for (const angle of VIEW_ANGLE_ORDER) {
            const slot = saved.views[angle];
            if (!slot) continue;
            let blobKey = slot.blobKey ?? null;
            if (slot.dataUrl) {
              const blob = await dataUrlToValidatedBlob(slot.dataUrl);
              if (blob) {
                blobKey = await lease.saveLeasedBlob(blob, slot.blobKey ?? undefined);
              }
            }
            nextViews[angle] = {
              ...slot,
              ...(blobKey ? { blobKey } : {}),
            } as RigViewSlot;
          }

          let nextFace = saved.faceSprites;
          if (saved.faceSprites) {
            const fs = saved.faceSprites;
            const mouthBlobKeys: Partial<Record<CustomMouthKey, string>> = {
              ...(fs.mouthBlobKeys ?? {}),
            };
            const eyeBlobKeys: Partial<Record<CustomEyeKey, string>> = {
              ...(fs.eyeBlobKeys ?? {}),
            };

            if (fs.mouths) {
              for (const [mk, dUrl] of Object.entries(fs.mouths) as Array<[CustomMouthKey, string | undefined]>) {
                if (!dUrl) continue;
                const blob = await dataUrlToValidatedBlob(dUrl);
                if (blob) {
                  mouthBlobKeys[mk] = await lease.saveLeasedBlob(blob, mouthBlobKeys[mk]);
                }
              }
            }

            if (fs.eyes) {
              for (const [ek, dUrl] of Object.entries(fs.eyes) as Array<[CustomEyeKey, string | undefined]>) {
                if (!dUrl) continue;
                const blob = await dataUrlToValidatedBlob(dUrl);
                if (blob) {
                  eyeBlobKeys[ek] = await lease.saveLeasedBlob(blob, eyeBlobKeys[ek]);
                }
              }
            }

            nextFace = {
              ...fs,
              ...(Object.keys(mouthBlobKeys).length > 0 ? { mouthBlobKeys } : {}),
              ...(Object.keys(eyeBlobKeys).length > 0 ? { eyeBlobKeys } : {}),
            };
          }

          const out: CharacterMasterRig = {
            ...saved,
            views: nextViews,
            ...(nextFace ? { faceSprites: nextFace } : {}),
            updatedAt: Date.now(),
          };
          lease.commit();
          return out;
        },
        { rollbackOnError: true }
      );

      const st = useStudioStore.getState();
      const pid = st.activeProjectId;
      if (pid) {
        hydratedMasterSigRef.current = `${pid}:${persisted.id}:${persisted.updatedAt}`;
        const scope = getActiveStorageScope();
        markProjectDirtyInTab(pid, scope);
        const nowIso = new Date().toISOString();
        const nextProjects = st.projects.map((proj) =>
          proj.id === pid
            ? {
                ...proj,
                isUntouchedStarterDemo: false,
                masterRig: persisted,
                updatedAt: nowIso,
              }
            : proj
        );
        useStudioStore.setState({
          activeMasterRig: persisted,
          projects: nextProjects,
        });
        void saveAllProjectsForScope(scope, nextProjects).catch((err) => {
          if (err instanceof StorageQuotaError) {
            st.notify(translate(st.locale, 'storageQuotaExceededDesc'), 'error');
          }
        });
      } else {
        setActiveMasterRig(persisted);
      }

      return persisted;
    },
    [setActiveMasterRig]
  );

  useEffect(() => {
    if (!isMultiAngleMaster && Math.abs(puppetAngleDeg) > 35) {
      setPuppetAngleDeg((deg) => Math.max(-35, Math.min(35, deg)));
    }
  }, [isMultiAngleMaster, puppetAngleDeg]);

  useEffect(() => {
    const mouths = activeMasterRig?.faceSprites?.mouths;
    if (!mouths) {
      customMouthImagesRef.current = {};
      return;
    }
    let cancelled = false;
    const nextMap: Partial<Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>> = {};
    const keys: Array<'closed' | 'A' | 'E' | 'O'> = ['closed', 'A', 'E', 'O'];
    let pending = 0;
    for (const k of keys) {
      const url = mouths[k];
      if (!url) continue;
      pending++;
      const img = new Image();
      img.onload = () => {
        if (cancelled) return;
        nextMap[k] = img;
        customMouthImagesRef.current = { ...nextMap };
        pending--;
        if (pending <= 0 && !playing && !liveRecording) {
          void redrawStage(rigFrameRef.current);
        }
      };
      img.onerror = () => {
        pending--;
      };
      img.src = url;
    }
    if (pending === 0) {
      customMouthImagesRef.current = {};
    }
    return () => {
      cancelled = true;
    };
  }, [activeMasterRig?.faceSprites?.mouths, activeMasterRig?.updatedAt]);

  const activeDragOffsetRef = useRef<{ pinId: string; dx: number; dy: number } | null>(null);
  const lastPinPositionsRef = useRef<Map<string, { x: number; y: number }>>(new Map());

  // Undo / Redo History Stacks for Active Mesh Rig
  const pastRef = useRef<MeshWarpRig[]>([]);
  const futureRef = useRef<MeshWarpRig[]>([]);
  const [histCounts, setHistCounts] = useState({ past: 0, future: 0 });

  useEffect(() => {
    pastRef.current = [];
    futureRef.current = [];
    setHistCounts({ past: 0, future: 0 });
  }, [project?.id, activeRig?.id]);

  // Unified Export State (`VETO-S3-08`)
  const [exportingKind, setExportingKind] = useState<null | 'video' | 'gif' | 'draw'>(null);
  const activeTourMode = useStudioStore((st) => st.activeTourMode);
  useEffect(() => {
    if (activeTourMode === 'puppet' && rightTab !== 'motion') {
      setRightTab('motion');
    }
  }, [activeTourMode, rightTab]);
  const exportDialogRef = useModalA11y<HTMLDivElement>({
    open: Boolean(puppetExportOpen && activeRig),
    onClose: () => setPuppetExportOpen(false),
    closeDisabled: Boolean(exportingKind),
    modal: true,
  });
  const [exportPct, setExportPct] = useState(0);
  const [exportLabel, setExportLabel] = useState('');
  const mountedRef = useRef(true);
  const exportAbortRef = useRef(false);
  const exportAbortControllerRef = useRef<AbortController | null>(null);
  const intakeAbortRef = useRef<AbortController | null>(null);
  const audioIntakeAbortRef = useRef<AbortController | null>(null);

  const dragRef = useRef<{
    pinId: string;
    startX: number;
    startY: number;
    origDx: number;
    origDy: number;
    drawW: number;
    drawH: number;
  } | null>(null);

  const activeRigRef = useRef(activeRig);
  activeRigRef.current = activeRig;
  const rigFrameRef = useRef(rigFrame);
  rigFrameRef.current = rigFrame;
  const playSpeedRef = useRef(playSpeed);
  playSpeedRef.current = playSpeed;

  const hasDrawnCel = useMemo(
    () => hasUserArtworkForStudio(project),
    [project]
  );

  const motionPresets = useMemo<{ id: MeshPresetId; label: string }[]>(
    () => [
      { id: 'breathe', label: t('puppetMoveBreathe') },
      { id: 'bounce', label: t('puppetMoveBounce') },
      { id: 'walk', label: t('puppetMoveWalk') },
      { id: 'wave', label: t('puppetMoveWave') },
      { id: 'dance', label: t('puppetMoveDance') },
      { id: 'stretch', label: t('puppetMoveStretch') },
    ],
    [t]
  );

  const voiceTones = useMemo(
    () => [
      { id: 'Puck', label: t('filmVoiceYoungHero') },
      { id: 'Aoede', label: t('filmVoiceWarmNarrator') },
      { id: 'Kore', label: t('filmVoiceSoftGentle') },
      { id: 'Charon', label: t('filmVoiceDeepDrama') },
    ],
    [t]
  );

  const emotionOptions = useMemo<{ id: FilmEmotionId; label: string }[]>(
    () => [
      { id: 'neutral', label: t('filmMoodNeutral') },
      { id: 'happy', label: t('filmMoodHappy') },
      { id: 'angry', label: t('filmMoodAngry') },
      { id: 'tired', label: t('filmMoodTired') },
      { id: 'determined', label: t('filmMoodDetermined') },
      { id: 'surprised', label: t('filmMoodSurprised') },
    ],
    [t]
  );

  const voiceFxOptions = useMemo<{ id: VoiceEffectId; label: string }[]>(
    () => [
      { id: 'natural', label: t('puppetVoiceFxNatural') },
      { id: 'chipmunk', label: t('puppetVoiceFxChipmunk') },
      { id: 'giant', label: t('puppetVoiceFxGiant') },
      { id: 'robot', label: t('puppetVoiceFxRobot') },
    ],
    [t]
  );

  // Sync activeRigId when rigs are added/removed or project changes (prioritizing user rigs over sample Baron)
  useEffect(() => {
    const curPid = project?.id ?? null;
    const projectChanged = prevRigProjectIdRef.current !== curPid;
    prevRigProjectIdRef.current = curPid;

    const nonSampleRigs = meshRigs.filter((r) => !isSampleHeroMeshRig(r));
    const newlyAddedNonSample = nonSampleRigs.find(
      (r) => !prevNonSampleRigIdsRef.current.has(r.id)
    );
    prevNonSampleRigIdsRef.current = new Set(nonSampleRigs.map((r) => r.id));

    if (projectChanged) {
      setActiveRigId(pickPreferredMeshRig(meshRigs)?.id ?? null);
      return;
    }

    const currentActive = meshRigs.find((r) => r.id === activeRigId) ?? null;
    if (newlyAddedNonSample && (!currentActive || isSampleHeroMeshRig(currentActive))) {
      setActiveRigId(newlyAddedNonSample.id);
      return;
    }

    if (activeRigId && !currentActive) {
      setActiveRigId(pickPreferredMeshRig(meshRigs)?.id ?? null);
    } else if (!activeRigId && meshRigs.length > 0) {
      setActiveRigId(pickPreferredMeshRig(meshRigs)?.id ?? null);
    }
  }, [project?.id, activeRigId, meshRigs]);

  const commitRig = useCallback(
    (next: MeshWarpRig, recordHistory = true) => {
      if (recordHistory && activeRigRef.current) {
        pastRef.current = [...pastRef.current.slice(-(MAX_UNDO - 1)), activeRigRef.current];
        futureRef.current = [];
        setHistCounts({ past: pastRef.current.length, future: 0 });
      }
      upsertMeshRig(next);
    },
    [upsertMeshRig]
  );

  const handleUndo = useCallback(() => {
    const past = pastRef.current;
    if (past.length === 0 || !activeRigRef.current) return;
    const prev = past[past.length - 1];
    pastRef.current = past.slice(0, -1);
    futureRef.current = [activeRigRef.current, ...futureRef.current.slice(0, MAX_UNDO - 1)];
    setHistCounts({ past: pastRef.current.length, future: futureRef.current.length });
    upsertMeshRig(prev);
    soundEngine.click(0.92);
  }, [upsertMeshRig]);

  const handleRedo = useCallback(() => {
    const future = futureRef.current;
    if (future.length === 0 || !activeRigRef.current) return;
    const next = future[0];
    futureRef.current = future.slice(1);
    pastRef.current = [...pastRef.current, activeRigRef.current];
    setHistCounts({ past: pastRef.current.length, future: futureRef.current.length });
    upsertMeshRig(next);
    soundEngine.click(1.08);
  }, [upsertMeshRig]);

  const redrawStage = useCallback(
    async (fIdx: number, rigOverride?: MeshWarpRig) => {
      const rig = rigOverride ?? activeRigRef.current;
      const canvas = canvasRef.current;
      if (!canvas || !rig || !project) return;
      canvas.width = project.width;
      canvas.height = project.height;
      const ctx = canvas.getContext('2d')!;
      // V4 360° 2.5D multi-view rendering when artist turned the conditional angle slider!
      if (activeMasterRig && countRigViews(activeMasterRig) >= 2 && Math.abs(puppetAngleDeg) > 4) {
        if (!puppetMasterCacheRef.current) {
          puppetMasterCacheRef.current = new MasterRigRuntimeCache(activeMasterRig);
        } else {
          puppetMasterCacheRef.current.syncRig(activeMasterRig);
        }
        const bmp = await getBitmapBag().acquireKey(rig.sourceBlobKey);
        if (bmp) {
          const srcC = getOrCreateScopedSourceCanvas(rig.sourceBlobKey, bmp);
          const pack = _asyncRigPackMap.get(srcC) ?? getOrBuildCachedRigPack(srcC);
          ctx.clearRect(0, 0, project.width, project.height);
          if (backdrop !== 'transparent') {
            ctx.fillStyle = backdrop === 'night' ? '#141316' : project.paperColor || '#F7F3E9';
            ctx.fillRect(0, 0, project.width, project.height);
          }
          const tSec = fIdx / Math.max(8, project.fps || 12);
          const pose = evaluateCartoonDancePose(tSec, null, 24, 'natural');
          const layout = getMeshStageLayout(rig.sourceW, rig.sourceH, project.width, project.height);
          renderMasterRigCharacter(
            ctx,
            puppetMasterCacheRef.current,
            pack,
            pose,
            { x: layout.drawX, y: layout.drawY, w: layout.drawW, h: layout.drawH },
            {
              boilTick: fIdx,
              yawDeg: puppetAngleDeg,
              universalAction: UNIVERSAL_CREATURE_CATALOG[activeMasterRig.creatureClass].defaultAction,
              customMouths: customMouthImagesRef.current,
            }
          );
          return;
        }
      }
      await renderMeshWarpFrame(ctx, rig, fIdx, project.width, project.height, {
        paperColor: project.paperColor,
        backdrop,
        audio: project.audio,
        selectedPinId,
        showPins: !playing || liveRecording,
        showMeshGrid,
        showMouthMarker: toolMode === 'mouth',
        isRecording: liveRecording,
        liveDragOverride: liveRecording ? null : activeDragOffsetRef.current,
        yawDeg: puppetAngleDeg,
        fps: project.fps,
        customMouths: customMouthImagesRef.current,
        outPinPositions: lastPinPositionsRef.current,
      });
    },
    [
      project,
      backdrop,
      selectedPinId,
      playing,
      showMeshGrid,
      toolMode,
      liveRecording,
      activeMasterRig,
      puppetAngleDeg,
      getBitmapBag,
      getOrCreateScopedSourceCanvas,
    ]
  );

  const redrawStageRef = useRef(redrawStage);
  redrawStageRef.current = redrawStage;
  const projectRef = useRef(project);
  projectRef.current = project;
  const commitRigRef = useRef(commitRig);
  commitRigRef.current = commitRig;
  const tRef = useRef(t);
  tRef.current = t;
  const notifyRef = useRef(notify);
  notifyRef.current = notify;
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const liveRecordingRef = useRef(liveRecording);
  liveRecordingRef.current = liveRecording;

  const handleOpenPuppetMasterModal = useCallback(async () => {
    if (!activeRig) return;
    soundEngine.click(1.12);
    if (activeMasterRig && activeMasterRig.views.front?.dataUrl) {
      setModalInitialRig(activeMasterRig);
      setMasterModalOpen(true);
      return;
    }
    const bmp = await getBitmapBag().acquireKey(activeRig.sourceBlobKey);
    if (!bmp) return;
    const c = getOrCreateScopedSourceCanvas(activeRig.sourceBlobKey, bmp);
    const cachedPack = _asyncRigPackMap.get(c) ?? null;
    let resolvedClass = activeRig.creatureClass ?? cachedPack?.creatureClass;
    if (!resolvedClass) {
      const pack = (await prewarmSourceRigPackAsync(c)) ?? getOrBuildCachedRigPack(c);
      if (!mountedRef.current) return;
      resolvedClass = pack.creatureClass;
    } else if (!cachedPack) {
      void prewarmSourceRigPackAsync(c);
    }
    const anchors = extractViewAnchorsFromCanvas(c);
    setModalInitialRig(
      createMasterRigFromFront(
        c.toDataURL('image/png'),
        resolvedClass,
        activeRig.name,
        anchors,
        c.width,
        c.height
      )
    );
    setMasterModalOpen(true);
  }, [activeRig, activeMasterRig, getBitmapBag, getOrCreateScopedSourceCanvas]);

  useEffect(() => {
    const rigId = activeRig?.id ?? null;
    const blobKey = activeRig?.sourceBlobKey ?? null;
    if (!rigId || !blobKey) {
      setLiveAutoRigReport(null);
      setAutoSetupPending(false);
      return;
    }
    let cancelled = false;
    const isAutoRigInFlightForThisRig = pendingAutoRigIdRef.current === rigId;
    if (!isAutoRigInFlightForThisRig) {
      setAutoSetupPending(!activeRigRef.current?.autoRigSummary);
    }
    void (async () => {
      const bmp = await getBitmapBag().acquireKey(blobKey);
      if (!bmp || cancelled) {
        if (!cancelled && activeRigRef.current?.id === rigId && pendingAutoRigIdRef.current !== rigId) {
          setAutoSetupPending(false);
        }
        return;
      }
      // Warm base pack WITHOUT forcing creatureClass so `_rigPackCache` hits cleanly on renderMeshWarpFrame
      const warmedPack = await ensureCachedRigPackAsync(bmp, {
        channelKey: 'mesh-warp-stage-front',
      }).catch(() => null);
      if (cancelled || !mountedRef.current || activeRigRef.current?.id !== rigId) return;
      if (pendingAutoRigIdRef.current !== rigId) {
        setAutoSetupPending(false);
      }
      const report = warmedPack?.autoRigReport ?? null;
      if (report) {
        setLiveAutoRigReport(report);
        const st = useStudioStore.getState();
        const proj = st.projects.find((p) => p.id === st.activeProjectId);
        const curRig = proj?.meshRigs?.find((r) => r.id === rigId) ?? activeRigRef.current;
        if (curRig && curRig.id === rigId && (!curRig.autoRigSummary || !curRig.creatureClass)) {
          upsertMeshRig({
            ...curRig,
            creatureClass: curRig.creatureClass ?? warmedPack?.creatureClass ?? report.quality.detectedCreatureClass,
            autoRigSummary: curRig.autoRigSummary ?? {
              score: report.quality.overallScore,
              secondaryChainCount: report.quality.secondaryChainCount,
              rigidPropCount: report.quality.rigidPropCount,
            },
          });
        }
      }
      if (warmedPack && !playingRef.current && !liveRecordingRef.current) {
        void redrawStageRef.current(rigFrameRef.current);
      }
    })();
    return () => {
      cancelled = true;
      if (pendingAutoRigIdRef.current !== activeRigRef.current?.id) {
        cancelRigChannel('mesh-warp-stage-front');
      }
    };
  }, [
    activeRig?.id,
    activeRig?.sourceBlobKey,
    getBitmapBag,
    upsertMeshRig,
  ]);

  useEffect(() => {
    const rigId = activeRig?.id ?? null;
    const blobKey = activeRig?.sourceBlobKey ?? null;
    const hasSummary = Boolean(activeRig?.autoRigSummary);
    if (!rigId || !blobKey || hasSummary) return;
    if (pendingAutoRigIdRef.current === rigId) return;

    let cancelled = false;
    const ctrl = new AbortController();

    void (async () => {
      try {
        const bmp = await getBitmapBag().acquireKey(blobKey);
        if (
          !bmp ||
          cancelled ||
          ctrl.signal.aborted ||
          !mountedRef.current ||
          activeRigRef.current?.id !== rigId
        ) {
          return;
        }
        const srcC = getOrCreateScopedSourceCanvas(blobKey, bmp);
        const sctx = srcC.getContext('2d', { willReadFrequently: true });
        if (!sctx) return;
        const sw = srcC.width;
        const sh = srcC.height;
        const rgba = sctx.getImageData(0, 0, sw, sh).data;
        const anatomy = analyzeDrawingAnatomyFromPixels(rgba, sw, sh);
        const report = await analyzeAutoRigAsync(rgba, sw, sh, {
          anatomy,
          creatureClass: activeRigRef.current?.creatureClass,
          channelKey: 'mesh-warp-stage-auto-rig',
          signal: ctrl.signal,
        }).catch(() => null);
        if (
          !report ||
          cancelled ||
          ctrl.signal.aborted ||
          !mountedRef.current ||
          activeRigRef.current?.id !== rigId
        ) {
          return;
        }
        setLiveAutoRigReport(report);
        setAutoSetupPending(false);

        const st = useStudioStore.getState();
        const proj = st.projects.find((p) => p.id === st.activeProjectId);
        const latestRig = proj?.meshRigs?.find((r) => r.id === rigId);
        if (!latestRig || latestRig.autoRigSummary) return;

        upsertMeshRig({
          ...latestRig,
          creatureClass: latestRig.creatureClass ?? report.quality.detectedCreatureClass,
          autoRigSummary: {
            score: report.quality.overallScore,
            secondaryChainCount: report.quality.secondaryChainCount,
            rigidPropCount: report.quality.rigidPropCount,
          },
        });
      } catch {
        // Non-fatal: rig stays interactive even if background auto-rig analysis fails
      }
    })();

    return () => {
      cancelled = true;
      ctrl.abort();
      if (pendingAutoRigIdRef.current !== rigId) {
        cancelRigChannel('mesh-warp-stage-auto-rig');
      }
    };
  }, [
    activeRig?.id,
    activeRig?.sourceBlobKey,
    activeRig?.autoRigSummary,
    getBitmapBag,
    getOrCreateScopedSourceCanvas,
    upsertMeshRig,
  ]);

  useEffect(() => {
    const rigId = activeRig?.id ?? null;
    const blobKey = activeRig?.sourceBlobKey ?? null;
    if (!isMultiAngleMaster || !rigId || !blobKey) return;
    let cancelled = false;
    void (async () => {
      const bmp = await getBitmapBag().acquireKey(blobKey);
      if (!bmp || cancelled || !mountedRef.current || activeRigRef.current?.id !== rigId) return;
      const srcC = getOrCreateScopedSourceCanvas(blobKey, bmp);
      await prewarmSourceRigPackAsync(srcC);
      if (!cancelled && mountedRef.current && !playingRef.current && !liveRecordingRef.current) {
        void redrawStageRef.current(rigFrameRef.current);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeRig?.id, activeRig?.sourceBlobKey, isMultiAngleMaster, getBitmapBag, getOrCreateScopedSourceCanvas]);

  useEffect(() => {
    if (!playing && !liveRecording) {
      void redrawStage(rigFrame);
    }
  }, [rigFrame, activeRig, playing, liveRecording, redrawStage]);

  // Immediate non-resetting stage refresh when angle slider or backdrop changes mid-playback
  useEffect(() => {
    if (playingRef.current && !liveRecordingRef.current) {
      void redrawStageRef.current(rigFrameRef.current);
    }
  }, [puppetAngleDeg, backdrop]);

  // Smooth Playback & Live Puppeteering Clock (Stable refs, zero playhead reset on edits!)
  useEffect(() => {
    const initProject = projectRef.current;
    if ((!playing && !liveRecording) || !activeRigRef.current || !initProject) {
      audioPlayerRef.current?.stop();
      return;
    }
    if (!audioPlayerRef.current) audioPlayerRef.current = new StudioAudioPlayer();
    const player = audioPlayerRef.current;
    let cancelled = false;
    let raf = 0;
    let redrawInFlight = false;
    let pendingDraw: { f: number; rigOverride?: MeshWarpRig } | null = null;

    const schedulePlaybackRedraw = (f: number, rigOverride?: MeshWarpRig) => {
      if (redrawInFlight) {
        pendingDraw = { f, rigOverride };
        return;
      }
      redrawInFlight = true;
      void redrawStageRef.current(f, rigOverride).finally(() => {
        redrawInFlight = false;
        if (!cancelled && pendingDraw) {
          const next = pendingDraw;
          pendingDraw = null;
          schedulePlaybackRedraw(next.f, next.rigOverride);
        }
      });
    };

    if (liveRecording && activeRigRef.current) {
      const curRig = activeRigRef.current;
      liveRecFramesRef.current = Array.from({ length: curRig.totalFrames }, (_, i) => ({
        ...(curRig.frames[i] ?? {}),
      }));
    }

    const run = async () => {
      const curAudio = projectRef.current?.audio;
      const canAudio = Boolean(curAudio && !curAudio.muted && soundEnabled);
      if (canAudio && curAudio) {
        await player.ensureLoaded(curAudio);
        if (!cancelled) {
          player.startAt(0, curAudio.volume, false, curAudio.voiceEffect ?? 'natural');
        }
      }
      const start = performance.now();
      let lastF = -1;

      const tick = () => {
        if (cancelled) return;
        const curRig = activeRigRef.current;
        const curProj = projectRef.current;
        if (!curRig || !curProj) return;
        const elapsed = (performance.now() - start) / 1000;
        const effectiveFps = curProj.fps * (liveRecording ? 1 : playSpeedRef.current);
        const rawF = Math.floor(elapsed * effectiveFps);

        if (liveRecording && rawF >= curRig.totalFrames) {
          const smoothed = smoothRecordedMeshFrames(liveRecFramesRef.current, curRig.pins);
          commitRigRef.current({ ...curRig, frames: smoothed });
          setActivePreset(null);
          setLiveRecording(false);
          setPlaying(true);
          soundEngine.clapperSnap();
          notifyRef.current(tRef.current('puppetPerfSavedToast'));
          return;
        }

        const f = rawF % Math.max(1, curRig.totalFrames);
        if (f !== lastF) {
          const loopAudio = curProj.audio;
          if (f < lastF && soundEnabled && loopAudio && !loopAudio.muted) {
            player.startAt(0, loopAudio.volume, false, loopAudio.voiceEffect ?? 'natural');
          }
          lastF = f;
          rigFrameRef.current = f;
          setRigFrame(f);

          if (liveRecording) {
            const drag = activeDragOffsetRef.current;
            if (drag) {
              liveRecFramesRef.current[f] = {
                ...(liveRecFramesRef.current[f] ?? {}),
                [drag.pinId]: { dx: drag.dx, dy: drag.dy },
              };
            }
            schedulePlaybackRedraw(f, { ...curRig, frames: liveRecFramesRef.current });
          } else {
            schedulePlaybackRedraw(f);
          }
        }
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    };

    void run();
    return () => {
      cancelled = true;
      pendingDraw = null;
      cancelAnimationFrame(raf);
      player.stop();
    };
  }, [playing, liveRecording, soundEnabled]);

  // Clean up worker channel, MasterRig cache, bitmaps, persistent canvases, mic, audio & timers on unmount!
  useEffect(() => {
    mountedRef.current = true;
    const persistentMapRef = persistentCanvasByKeyRef;
    return () => {
      mountedRef.current = false;
      if (countdownTimerRef.current) clearInterval(countdownTimerRef.current);
      pendingAutoRigAbortRef.current?.abort();
      pendingAutoRigAbortRef.current = null;
      pendingAutoRigIdRef.current = null;
      cancelRigChannel('mesh-warp-stage-front');
      cancelRigChannel('mesh-warp-stage-auto-rig');
      intakeAbortRef.current?.abort();
      audioIntakeAbortRef.current?.abort();
      exportAbortRef.current = true;
      exportAbortControllerRef.current?.abort();
      cleanupActiveMicSession();
      puppetMasterCacheRef.current?.dispose();
      puppetMasterCacheRef.current = null;
      for (const oldCanvas of persistentMapRef.current.values()) {
        const oldPack = _asyncRigPackMap.get(oldCanvas);
        if (oldPack) {
          (oldPack as { disposeLazyCanvases?: () => void }).disposeLazyCanvases?.();
          _asyncRigPackMap.delete(oldCanvas);
        }
        releaseCanvasMemory(oldCanvas);
      }
      persistentMapRef.current.clear();
      bitmapLeaseBagRef.current?.dispose();
      bitmapLeaseBagRef.current = null;
      audioPlayerRef.current?.dispose();
      audioPlayerRef.current = null;
    };
  }, [cleanupActiveMicSession]);

  // =========================================================================
  // CHARACTER LOADING (10-MIME SHIELD + GRADIENT BFS + PENCIL BOOST + LEASE!)
  // =========================================================================
  const createRigFromCanvas = useCallback(
    async (
      canvas: HTMLCanvasElement,
      name: string,
      opts?: {
        stripPaper?: boolean;
        boostedPencil?: boolean;
        isolatedPrimary?: boolean;
        cleanedPockets?: number;
        preppedArchetype?: 'humanoid' | 'quadruped' | 'floater';
        signal?: AbortSignal;
      }
    ) => {
      let preparedCanvas: HTMLCanvasElement | null = null;
      try {
        const prepared = prepareCharacterCanvas(canvas, {
          maxDim: 768,
          stripPaper: opts?.stripPaper ?? false,
        });
        preparedCanvas = prepared.canvas;
        if (prepared.empty) {
          notify(t('puppetEmptyUploadError'), 'error');
          return;
        }
        const archetype = opts?.preppedArchetype ?? prepared.archetype;
        const tpl = archetypeToPinTemplate(archetype);
        const encoded = await encodeCanvasToCloudSafeBlob(prepared.canvas, {
          hasAlpha: true,
          signal: opts?.signal,
        });
        const pins = createAnatomyMeshPins(prepared.anatomy, tpl);
        const totalFrames = 24;

        const newRig = await withTransientBlobLease(
          async (lease) => {
            const sourceBlobKey = await lease.saveLeasedBlob(encoded.blob);
            const rig: MeshWarpRig = {
              id: makeId('mrg'),
              name,
              sourceBlobKey,
              sourceW: prepared.width,
              sourceH: prepared.height,
              pins,
              frames: generateMeshPresetFrames(pins, totalFrames, 'breathe'),
              totalFrames,
              lineBoil: 0.25,
              mouthPos: {
                x: Number(prepared.anatomy.mouthX.toFixed(3)),
                y: Number(prepared.anatomy.mouthY.toFixed(3)),
                scale: Number(prepared.anatomy.mouthScale.toFixed(2)),
              },
              autoBlink: true,
              emotion: 'neutral',
            };
            lease.commit();
            return rig;
          },
          { rollbackOnError: true }
        );

        if (opts?.signal?.aborted) return;

        const newRigId = newRig.id;
        const pCtx = prepared.canvas.getContext('2d', { willReadFrequently: true });
        const snapRgba = pCtx
          ? new Uint8ClampedArray(pCtx.getImageData(0, 0, prepared.width, prepared.height).data)
          : null;
        const snapW = prepared.width;
        const snapH = prepared.height;
        const snapAnatomy = prepared.anatomy;

        // Cancel any previous rig's auto-rig worker work BEFORE registering this rig's epoch
        pendingAutoRigAbortRef.current?.abort();
        const autoCtrl = new AbortController();
        if (opts?.signal) {
          if (opts.signal.aborted) {
            autoCtrl.abort();
          } else {
            opts.signal.addEventListener('abort', () => autoCtrl.abort(), { once: true });
          }
        }
        pendingAutoRigAbortRef.current = autoCtrl;
        pendingAutoRigIdRef.current = newRigId;
        cancelRigChannel('mesh-warp-stage-front');
        cancelRigChannel('mesh-warp-stage-auto-rig');

        upsertMeshRig(newRig);
        setActiveRigId(newRig.id);
        setSelectedPinId(pins[1]?.id ?? pins[0]?.id ?? null);
        setActivePreset('breathe');
        setRigFrame(0);
        setPlaying(true);
        setLiveAutoRigReport(null);
        setAutoSetupPending(true);
        soundEngine.clapperSnap();

        // Non-blocking worker prewarm + AutoRigReport enrichment (0 main-thread stall on upload!)
        void (async () => {
          try {
            const bmp = await getBitmapBag().acquireKey(newRig.sourceBlobKey);
            if (!mountedRef.current || autoCtrl.signal.aborted) return;
            let pack: RiggedCharacterPack | null = null;
            if (bmp) {
              pack = await ensureCachedRigPackAsync(bmp, {
                channelKey: 'mesh-warp-stage-front',
                signal: autoCtrl.signal,
              }).catch(() => null);
            }
            if (!mountedRef.current || autoCtrl.signal.aborted) return;

            const report =
              pack?.autoRigReport ??
              (snapRgba
                ? await analyzeAutoRigAsync(snapRgba, snapW, snapH, {
                    anatomy: snapAnatomy,
                    channelKey: 'mesh-warp-stage-auto-rig',
                    signal: autoCtrl.signal,
                  }).catch(() => null)
                : null);

            if (!mountedRef.current || autoCtrl.signal.aborted) return;
            if (pendingAutoRigIdRef.current === newRigId) {
              pendingAutoRigIdRef.current = null;
            }
            const isStillActiveRig = activeRigRef.current?.id === newRigId;
            if (isStillActiveRig) {
              setAutoSetupPending(false);
            }
            if (!report && !pack) return;
            if (report && isStillActiveRig) {
              setLiveAutoRigReport(report);
            }

            const st = useStudioStore.getState();
            const proj = st.projects.find((p) => p.id === st.activeProjectId);
            const currentRig = proj?.meshRigs?.find((r) => r.id === newRigId);
            if (!currentRig) return;

            const detectedClass: UniversalCreatureClass =
              report?.quality.detectedCreatureClass ?? pack?.creatureClass ?? 'humanoid';
            const nextPins = report
              ? createMeshPinsFromAutoRigReport(report, pack?.anatomy ?? snapAnatomy)
              : currentRig.pins;
            const nextFrames = generateMeshPresetFrames(
              nextPins,
              currentRig.totalFrames,
              'breathe',
              detectedClass
            );
            upsertMeshRig({
              ...currentRig,
              creatureClass: detectedClass,
              pins: nextPins,
              frames: nextFrames,
              autoRigSummary: report
                ? {
                    score: report.quality.overallScore,
                    secondaryChainCount: report.quality.secondaryChainCount,
                    rigidPropCount: report.quality.rigidPropCount,
                  }
                : currentRig.autoRigSummary,
            });
            if (activeRigRef.current?.id === newRigId) {
              setSelectedPinId(nextPins[1]?.id ?? nextPins[0]?.id ?? null);
            }
          } catch {
            if (pendingAutoRigIdRef.current === newRigId) {
              pendingAutoRigIdRef.current = null;
            }
            if (mountedRef.current && activeRigRef.current?.id === newRigId) {
              setAutoSetupPending(false);
            }
          }
        })();
        const cleanedNotes: string[] = [];
        if (opts?.isolatedPrimary || prepared.isolatedPrimary) {
          cleanedNotes.push(t('puppetCleanCorners'));
        }
        if ((opts?.cleanedPockets ?? prepared.cleanedPockets) > 0) {
          cleanedNotes.push(t('puppetCleanGaps'));
        }
        if (opts?.boostedPencil || prepared.boostedPencil) {
          cleanedNotes.push(t('puppetCleanSharp'));
        }
        const extraNote = cleanedNotes.length > 0 ? ` (${cleanedNotes.join(', ')})` : '';
        notify(
          tf('puppetRiggedSummaryToast', {
            name: localizeActorName(name, locale),
            count: pins.length,
            extra: extraNote,
          })
        );
      } finally {
        if (preparedCanvas && preparedCanvas !== canvas) {
          releaseCanvasMemory(preparedCanvas);
        }
      }
    },
    [getBitmapBag, locale, notify, t, tf, upsertMeshRig]
  );

  const importImageFile = useCallback(
    async (file: File) => {
      intakeAbortRef.current?.abort();
      const ctrl = new AbortController();
      intakeAbortRef.current = ctrl;
      let decodedCanvas: HTMLCanvasElement | null = null;
      let preparedCanvas: HTMLCanvasElement | null = null;
      try {
        const decoded = await decodeValidatedImageToCanvas(file, {
          maxDimension: 2048,
          preserveAlpha: true,
          signal: ctrl.signal,
        });
        decodedCanvas = decoded.canvas;
        // Gradient-tolerant BFS paper removal (preserves white eyes/teeth!) + faint pencil boost + tight ground-locked crop!
        const prepared = prepareCharacterCanvas(decoded.canvas, { maxDim: 768, stripPaper: true });
        preparedCanvas = prepared.canvas;
        if (prepared.empty) {
          notify(t('puppetEmptyUploadError'), 'error');
          return;
        }
        await createRigFromCanvas(
          prepared.canvas,
          file.name.replace(/\.[^.]+$/, '').slice(0, 26) || localizeActorName('Kukla', locale),
          {
            stripPaper: false,
            boostedPencil: prepared.boostedPencil,
            isolatedPrimary: prepared.isolatedPrimary,
            cleanedPockets: prepared.cleanedPockets,
            preppedArchetype: prepared.archetype,
            signal: ctrl.signal,
          }
        );
      } catch (err) {
        if (!isMediaIntakeAbortError(err)) {
          const key: TranslationKey =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : err instanceof MediaIntakeError
                ? mediaErrorToTranslationKey(err)
                : !file.type.startsWith('image/')
                  ? 'puppetErrPickImage'
                  : 'puppetErrReadImage';
          notify(t(key), 'error');
        }
      } finally {
        releaseCanvasMemory(decodedCanvas);
        releaseCanvasMemory(preparedCanvas);
        resetFileInput(fileInputRef.current);
      }
    },
    [createRigFromCanvas, locale, notify, t]
  );

  const handleLoadFromActiveFrame = async () => {
    if (!project) return;
    let targetProject = project;
    const hasUserFramesBeforeHydrate = hasNonStarterUserFrames(targetProject);
    const hasFilmActorBeforeHydrate = Boolean(targetProject.filmGraph?.actor?.sourceBlobKey);
    if (
      targetProject.starterPendingHydration &&
      !hasUserFramesBeforeHydrate &&
      !hasFilmActorBeforeHydrate
    ) {
      notify(t('puppetBlankFrameInfo'), 'info');
      return;
    }

    const hasUserFrames = hasNonStarterUserFrames(targetProject);
    const activeFrame = targetProject.frames[activeFrameIndex] ?? targetProject.frames[0];
    const userFrame = hasUserFrames
      ? activeFrame?.layers.some((l) => Boolean(l.blobKey))
        ? activeFrame
        : targetProject.frames.find((f) => f.layers.some((l) => Boolean(l.blobKey))) ?? null
      : null;

    const actorFallbackBlobKey = targetProject.filmGraph?.actor?.sourceBlobKey ?? null;
    const preferredUserRig = pickPreferredMeshRig(targetProject.meshRigs);
    const rigFallbackBlobKey =
      preferredUserRig && !isSampleHeroMeshRig(preferredUserRig)
        ? preferredUserRig.sourceBlobKey
        : null;

    if (!userFrame && !actorFallbackBlobKey && !rigFallbackBlobKey) {
      notify(t('puppetBlankFrameInfo'), 'info');
      return;
    }

    intakeAbortRef.current?.abort();
    const ctrl = new AbortController();
    intakeAbortRef.current = ctrl;
    let c: HTMLCanvasElement | null = null;
    try {
      if (userFrame) {
        c = await renderFrameComposite(targetProject, userFrame, {
          transparentBg: true,
          hideRoughBlue: true,
        });
        if (ctrl.signal.aborted) return;
        await createRigFromCanvas(
          c,
          tf('puppetMyDrawingName', { num: activeFrameIndex + 1 }),
          { stripPaper: false, signal: ctrl.signal }
        );
        return;
      }

      const sourceKey = actorFallbackBlobKey ?? rigFallbackBlobKey;
      if (!sourceKey) {
        notify(t('puppetBlankFrameInfo'), 'info');
        return;
      }
      const bmp = await getBitmapBag().acquireKey(sourceKey);
      if (ctrl.signal.aborted) return;
      if (!bmp) {
        notify(t('puppetBlankFrameInfo'), 'info');
        return;
      }
      c = document.createElement('canvas');
      c.width = Math.max(32, bmp.width || 512);
      c.height = Math.max(32, bmp.height || 512);
      c.getContext('2d', { willReadFrequently: true })?.drawImage(bmp, 0, 0, c.width, c.height);
      const actorName =
        targetProject.filmGraph?.actor?.name ||
        preferredUserRig?.name ||
        tf('puppetMyDrawingName', { num: 1 });
      await createRigFromCanvas(c, localizeActorName(actorName, locale), {
        stripPaper: false,
        signal: ctrl.signal,
      });
    } catch (err) {
      if (!isMediaIntakeAbortError(err)) {
        const key: TranslationKey =
          err instanceof StorageQuotaError
            ? 'storageQuotaExceededDesc'
            : 'puppetErrReadImage';
        notify(t(key), 'error');
      }
    } finally {
      releaseCanvasMemory(c);
    }
  };

  const handleUploadDrawing = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) {
      resetFileInput(fileInputRef.current);
      return;
    }
    await importImageFile(file);
  };

  // Validated Audio File Intake (`sniffAndValidateAudioBlob` BEFORE `analyzeAndStoreAudio`, zero orphan blobs!)
  const handleAudioFileUpload = useCallback(
    async (file: File) => {
      if (!project) {
        resetFileInput(audioInputRef.current);
        return;
      }
      audioIntakeAbortRef.current?.abort();
      const ctrl = new AbortController();
      audioIntakeAbortRef.current = ctrl;
      try {
        await sniffAndValidateAudioBlob(file, { signal: ctrl.signal });
        const track = await analyzeAndStoreAudio(file, file.name, project.fps, {
          signal: ctrl.signal,
        });
        if (ctrl.signal.aborted) return;
        setAudioTrack(track);
        setPlaying(true);
        notify(t('puppetAudioLoaded'));
      } catch (err) {
        if (!isMediaAudioVideoAbortError(err)) {
          const key: TranslationKey =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : audioVideoErrorToTranslationKey(err);
          notify(t(key), 'error');
        }
      } finally {
        resetFileInput(audioInputRef.current);
      }
    },
    [notify, project, setAudioTrack, t]
  );

  // Support Ctrl+V file paste straight onto the Canlı Kukla stage (routed through 10-MIME shield)!
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        return;
      }
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of Array.from(items)) {
        if (item.kind === 'file') {
          const f = item.getAsFile();
          if (f) {
            e.preventDefault();
            void importImageFile(f);
            return;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [importImageFile]);

  const handleLoadSampleCharacter = async () => {
    try {
      const sample = await createSampleMeshWarpRig();
      upsertMeshRig(sample);
      setActiveRigId(sample.id);
      setSelectedPinId(sample.pins[1]?.id ?? null);
      setActivePreset('bounce');
      setRigFrame(0);
      setPlaying(true);
      soundEngine.clapperSnap();
      notify(t('puppetSampleReadyToast'));
    } catch (err) {
      const key: TranslationKey =
        err instanceof StorageQuotaError
          ? 'storageQuotaExceededDesc'
          : 'puppetErrReadImage';
      notify(t(key), 'error');
    }
  };

  const applyTemplate = async (tpl: PinTemplateId) => {
    if (!activeRig) return;
    const bmp = await getBitmapBag().acquireKey(activeRig.sourceBlobKey);
    const pins = bmp
      ? createAnatomyMeshPins(getOrBuildCachedRigPack(bmp).anatomy, tpl)
      : createPinTemplate(tpl);
    const presetToKeep = activePreset ?? 'breathe';
    const frames = generateMeshPresetFrames(pins, activeRig.totalFrames, presetToKeep, activeRig.creatureClass);
    commitRig({ ...activeRig, pins, frames });
    setSelectedPinId(pins[0]?.id ?? null);
    soundEngine.click(1.06);
  };

  const applyPreset = (preset: MeshPresetId) => {
    if (!activeRig) return;
    const frames = generateMeshPresetFrames(activeRig.pins, activeRig.totalFrames, preset, activeRig.creatureClass);
    commitRig({ ...activeRig, frames });
    setActivePreset(preset);
    setPlaying(true);
    soundEngine.click(1.1);
  };

  const handleDeleteSelectedPin = useCallback(() => {
    const rig = activeRigRef.current;
    if (!rig || !selectedPinId) return;
    if (rig.pins.length <= 2) {
      notify(t('puppetMinTwoPinsInfo'), 'info');
      return;
    }
    const nextPins = rig.pins.filter((p) => p.id !== selectedPinId);
    const nextFrames = rig.frames.map((fr) => {
      const copy = { ...fr };
      delete copy[selectedPinId];
      return copy;
    });
    commitRig({ ...rig, pins: nextPins, frames: nextFrames });
    setSelectedPinId(nextPins[0]?.id ?? null);
    soundEngine.click(0.95);
  }, [selectedPinId, commitRig, notify, t]);

  const handleChangeLoopLength = (newTotal: number) => {
    if (!activeRig || newTotal === activeRig.totalFrames) return;
    const nextFrames = activePreset
      ? generateMeshPresetFrames(activeRig.pins, newTotal, activePreset, activeRig.creatureClass)
      : Array.from({ length: newTotal }, (_, i) => {
          const srcIdx = Math.min(
            activeRig.frames.length - 1,
            Math.floor((i / newTotal) * activeRig.frames.length)
          );
          return { ...(activeRig.frames[srcIdx] ?? {}) };
        });
    commitRig({ ...activeRig, totalFrames: newTotal, frames: nextFrames });
    setRigFrame((f) => Math.min(newTotal - 1, f));
    soundEngine.click(1.04);
  };

  // =========================================================================
  // CANCELLABLE, LEAK-FREE LIVE RECORDING (3-2-1 + EARLY STOP)
  // =========================================================================
  const cancelLiveCountdown = useCallback(() => {
    if (countdownTimerRef.current) {
      clearInterval(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
    setLiveRecCountdown(null);
  }, []);

  const handleToggleLiveRec = () => {
    if (!activeRig) return;
    if (liveRecCountdown !== null) {
      cancelLiveCountdown();
      return;
    }
    if (liveRecording) {
      // Finish early and smooth recorded frames!
      const smoothed = smoothRecordedMeshFrames(liveRecFramesRef.current, activeRig.pins);
      commitRig({ ...activeRig, frames: smoothed });
      setActivePreset(null);
      setLiveRecording(false);
      setPlaying(true);
      soundEngine.clapperSnap();
      notify(t('puppetLiveTakeSaved'));
      return;
    }

    setPlaying(false);
    setToolMode('drag');
    setLiveRecCountdown(3);
    let rem = 3;
    soundEngine.click(1.25);
    countdownTimerRef.current = setInterval(() => {
      rem--;
      if (rem <= 0) {
        if (countdownTimerRef.current) clearInterval(countdownTimerRef.current);
        countdownTimerRef.current = null;
        setLiveRecCountdown(null);
        setRigFrame(0);
        setLiveRecording(true);
        soundEngine.clapperSnap();
      } else {
        setLiveRecCountdown(rem);
        soundEngine.click(1.25);
      }
    }, 650);
  };

  // =========================================================================
  // SMOOTH 60 FPS PIN DRAGGING (COMMITS ONCE ON POINTERUP!)
  // =========================================================================
  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!activeRig || !project) return;
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / Math.max(1, rect.width)) * project.width;
    const cy = ((e.clientY - rect.top) / Math.max(1, rect.height)) * project.height;
    const layout = getMeshStageLayout(activeRig.sourceW, activeRig.sourceH, project.width, project.height);
    const nx = (cx - layout.drawX) / layout.drawW;
    const ny = (cy - layout.drawY) / layout.drawH;

    if (toolMode === 'add-pin') {
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
      const newPin: MeshPin = {
        id: makeId('pin'),
        label: `${t('puppetPinPrefix')} ${activeRig.pins.length + 1}`,
        role: 'custom',
        x: Number(nx.toFixed(3)),
        y: Number(ny.toFixed(3)),
      };
      commitRig({ ...activeRig, pins: [...activeRig.pins, newPin] });
      setSelectedPinId(newPin.id);
      setToolMode('drag');
      soundEngine.click(1.15);
      return;
    }

    if (toolMode === 'mouth') {
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
      commitRig({
        ...activeRig,
        mouthPos: {
          x: Number(nx.toFixed(3)),
          y: Number(ny.toFixed(3)),
          scale: activeRig.mouthPos?.scale ?? 1,
        },
      });
      setToolMode('drag');
      soundEngine.click(1.2);
      notify(t('puppetMouthUpdated'));
      return;
    }

    if (toolMode === 'erase-pocket') {
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
      const targetRig = activeRig;
      void (async () => {
        let work: HTMLCanvasElement | null = null;
        try {
          const bmp = await getBitmapBag().acquireKey(targetRig.sourceBlobKey);
          if (!bmp) return;
          work = document.createElement('canvas');
          work.width = bmp.width;
          work.height = bmp.height;
          const wctx = work.getContext('2d', { willReadFrequently: true })!;
          wctx.drawImage(bmp, 0, 0);
          const im = wctx.getImageData(0, 0, work.width, work.height);
          const cleared = erasePaperPocketAtPointRGBA(
            im.data,
            work.width,
            work.height,
            nx * (work.width - 1),
            ny * (work.height - 1)
          );
          if (cleared < 8) {
            notify(t('puppetClickGapInfo'));
            return;
          }
          wctx.putImageData(im, 0, 0);
          const encoded = await encodeCanvasToCloudSafeBlob(work, { hasAlpha: true });
          const newKey = await withTransientBlobLease(
            async (lease) => {
              const savedKey = await lease.saveLeasedBlob(encoded.blob);
              lease.commit();
              return savedKey;
            },
            { rollbackOnError: true }
          );
          commitRig({ ...targetRig, sourceBlobKey: newKey });
          soundEngine.click(1.22);
          notify(t('puppetGapClearedInfo'));
        } catch (err) {
          const key: TranslationKey =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : 'puppetErrReadImage';
          notify(t(key), 'error');
        } finally {
          releaseCanvasMemory(work);
        }
      })();
      return;
    }

    const curOffsets = activeRig.frames[rigFrame] ?? {};
    let bestPin: MeshPin | null = null;
    let bestDist = 38;
    for (const pin of activeRig.pins) {
      const off = curOffsets[pin.id] ?? { dx: 0, dy: 0 };
      const solved = lastPinPositionsRef.current.get(pin.id);
      const px = solved ? solved.x : layout.drawX + (pin.x + off.dx) * layout.drawW;
      const py = solved ? solved.y : layout.drawY + (pin.y + off.dy) * layout.drawH;
      const d = Math.hypot(cx - px, cy - py);
      if (d < bestDist) {
        bestDist = d;
        bestPin = pin;
      }
    }

    if (bestPin) {
      setSelectedPinId(bestPin.id);
      safeSetPointerCapture(e.currentTarget, e.pointerId);
      const off = curOffsets[bestPin.id] ?? { dx: 0, dy: 0 };
      dragRef.current = {
        pinId: bestPin.id,
        startX: cx,
        startY: cy,
        origDx: off.dx,
        origDy: off.dy,
        drawW: layout.drawW,
        drawH: layout.drawH,
      };
      activeDragOffsetRef.current = { pinId: bestPin.id, dx: off.dx, dy: off.dy };
    }
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current;
    if (!drag || !activeRig || !project) return;
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / Math.max(1, rect.width)) * project.width;
    const cy = ((e.clientY - rect.top) / Math.max(1, rect.height)) * project.height;
    const dx = drag.origDx + (cx - drag.startX) / drag.drawW;
    const dy = drag.origDy + (cy - drag.startY) / drag.drawH;

    activeDragOffsetRef.current = { pinId: drag.pinId, dx, dy };
    if (!liveRecording) {
      void redrawStage(rigFrameRef.current);
    }
  };

  const handleCanvasPointerUp = () => {
    const drag = dragRef.current;
    const finalOff = activeDragOffsetRef.current;
    dragRef.current = null;
    activeDragOffsetRef.current = null;

    if (drag && finalOff && activeRig && !liveRecording) {
      const nextFrames = applyPinEditToFrames(
        activeRig.frames,
        activeRig.totalFrames,
        rigFrameRef.current,
        drag.pinId,
        finalOff.dx,
        finalOff.dy,
        editScope
      );
      commitRig({ ...activeRig, frames: nextFrames });
    }
  };

  // =========================================================================
  // VOICE: $0 TYPE & SPEAK + MANAGED MICROPHONE + FILE UPLOAD + MUTE / CLEAR
  // =========================================================================
  const handleTypeAndSpeak = async () => {
    if (!project || synthesizing) return;
    const text = speechText.trim() || t('puppetDefaultHello');
    setSynthesizing(true);
    try {
      const synth = synthesizeCartoonDialogueWav(text, 'happy', voiceTone);
      const label = voiceTones.find((v) => v.id === voiceTone)?.label ?? 'Ses';
      const track = await analyzeAndStoreAudio(synth.blob, `${label}: ${text.slice(0, 18)}`, project.fps);
      setAudioTrack(track);
      setPlaying(true);
      soundEngine.clapperSnap();
      notify(tf('puppetVoiceReadySec', { sec: track.durationSec.toFixed(1) }));
    } catch (err) {
      const key: TranslationKey =
        err instanceof StorageQuotaError
          ? 'storageQuotaExceededDesc'
          : 'puppetErrVoiceSynth';
      notify(t(key), 'error');
    } finally {
      setSynthesizing(false);
    }
  };

  const toggleMicRecord = async () => {
    if (!project) return;
    if (micRecording && micRecorderRef.current) {
      micStoppingIntentionallyRef.current = true;
      const rec = micRecorderRef.current;
      const lease = micLeaseRef.current;
      const actx = micAudioCtxRef.current;
      micRecorderRef.current = null;
      micLeaseRef.current = null;
      micAudioCtxRef.current = null;
      micAbortRef.current = null;
      setMicRecording(false);

      try {
        const blob = await new Promise<Blob>((resolve, reject) => {
          let settled = false;
          const chunks: Blob[] =
            (rec as unknown as { __kagitChunks?: Blob[] }).__kagitChunks ?? [];
          const resolvedMime = rec.mimeType || pickSupportedMediaRecorderMime('audio') || 'audio/webm';
          const finish = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            resolve(new Blob(chunks, { type: resolvedMime }));
          };
          const timer = setTimeout(finish, 3000);
          rec.onstop = finish;
          rec.onerror = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            reject(new Error('Recorder error'));
          };
          try {
            if (rec.state !== 'inactive') rec.stop();
            else finish();
          } catch {
            finish();
          }
        });

        if (actx) {
          await actx.close().catch(() => undefined);
        }
        if (lease) {
          stopMediaStreamSafely(lease.stream);
          lease.release();
        }

        await sniffAndValidateAudioBlob(blob);
        const { pcm } = await decodeAudioBlobToMonoPCM(blob);
        let peak = 0;
        let sumSq = 0;
        for (let i = 0; i < pcm.length; i++) {
          const v = Math.abs(pcm[i]);
          if (v > peak) peak = v;
          sumSq += pcm[i] * pcm[i];
        }
        const rms = pcm.length > 0 ? Math.sqrt(sumSq / pcm.length) : 0;
        if (pcm.length === 0 || peak < 0.015 || rms < 0.003 || isAudioBufferSilent(pcm)) {
          notify(t('micSilentWarning' as TranslationKey), 'error');
          return;
        }
        const track = await analyzeAndStoreAudio(
          blob,
          t('puppetLiveVoiceLabel'),
          project.fps
        );
        setAudioTrack(track);
        setPlaying(true);
        notify(t('puppetVoiceRecordedToast'));
      } catch (err) {
        if (actx) void actx.close().catch(() => undefined);
        if (lease) {
          stopMediaStreamSafely(lease.stream);
          lease.release();
        }
        if (!isMediaAudioVideoAbortError(err)) {
          const key: TranslationKey =
            err instanceof StorageQuotaError
              ? 'storageQuotaExceededDesc'
              : err instanceof MediaAudioVideoError
                ? audioVideoErrorToTranslationKey(err)
                : 'puppetMicDeniedErr';
          notify(t(key), 'error');
        }
      }
      return;
    }

    cleanupActiveMicSession();
    const ctrl = new AbortController();
    micAbortRef.current = ctrl;
    micStoppingIntentionallyRef.current = false;

    try {
      const lease = await acquireManagedUserMedia(
        { audio: true },
        {
          signal: ctrl.signal,
          bindNavEpoch: true,
          onHardwareTrackEnded: () => {
            if (micStoppingIntentionallyRef.current) return;
            cleanupActiveMicSession();
            notify(t('micErrBusy'), 'error');
          },
        }
      );

      if (ctrl.signal.aborted || lease.isReleased) {
        stopMediaStreamSafely(lease.stream);
        lease.release();
        return;
      }

      micLeaseRef.current = lease;

      const AudioCtxCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (AudioCtxCtor) {
        try {
          const actx = new AudioCtxCtor();
          const src = actx.createMediaStreamSource(lease.stream);
          const analyser = actx.createAnalyser();
          analyser.fftSize = 256;
          src.connect(analyser);
          micAudioCtxRef.current = actx;
        } catch {
          // Optional metering context; ignore if unavailable
        }
      }

      const preferredMime = pickSupportedMediaRecorderMime('audio');
      let rec: MediaRecorder;
      if (preferredMime) {
        try {
          rec = new MediaRecorder(lease.stream, { mimeType: preferredMime });
        } catch {
          rec = new MediaRecorder(lease.stream);
        }
      } else {
        rec = new MediaRecorder(lease.stream);
      }

      const chunks: Blob[] = [];
      (rec as unknown as { __kagitChunks?: Blob[] }).__kagitChunks = chunks;
      rec.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      rec.onerror = () => {
        if (micStoppingIntentionallyRef.current) return;
        cleanupActiveMicSession();
        notify(t('micErrBusy'), 'error');
      };

      rec.start(120);
      micRecorderRef.current = rec;
      setMicRecording(true);
      notify(t('puppetSpeakNowInfo'), 'info');
    } catch (err) {
      cleanupActiveMicSession();
      const kind = classifyMediaCaptureError(err);
      if (kind !== 'aborted') {
        const key: TranslationKey =
          kind === 'unknown' ? 'puppetMicDeniedErr' : mediaFailureToTranslationKey(kind, 'mic');
        notify(t(key), 'error');
      }
    }
  };

  // =========================================================================
  // UNIFIED DIRECT PUPPET EXPORTS (VIDEO + GIF + PNG + FAST SEND TO DRAW!)
  // =========================================================================
  const handleCancelPuppetExport = useCallback(() => {
    exportAbortRef.current = true;
    exportAbortControllerRef.current?.abort();
  }, []);

  const resolvePuppetExportError = useCallback(
    (err: unknown, fallbackKey: TranslationKey): string => {
      const msg = (err as Error)?.message ?? '';
      if (msg.includes('exportErrEmptyFrames')) return t('exportErrEmptyFrames');
      if (msg.includes('exportErrOutputTooSmall')) return t('exportErrOutputTooSmall');
      if (msg.includes('exportWebViewFallbackToast')) return t('exportWebViewFallbackToast');
      if (err instanceof StorageQuotaError) return t('storageQuotaExceededDesc');
      return t(fallbackKey);
    },
    [t]
  );

  const handleExportPuppetVideo = async () => {
    if (!activeRig || !project || exportingKind) return;
    setPlaying(false);
    exportAbortRef.current = false;
    exportAbortControllerRef.current?.abort();
    const ctrl = new AbortController();
    exportAbortControllerRef.current = ctrl;
    setExportingKind('video');
    setExportPct(5);
    setExportLabel(t('filmExportPreparing'));

    const exportPlayer = new StudioAudioPlayer();
    let capturedVideoStream: MediaStream | null = null;
    const capturedTracks: MediaStreamTrack[] = [];
    let off: HTMLCanvasElement | null = null;
    let recorder: MediaRecorder | null = null;
    try {
      const W = 1280;
      const H = 720;
      const fps = project.fps;

      const loops = project.audio
        ? Math.max(2, Math.min(4, Math.ceil((project.audio.durationSec * fps) / activeRig.totalFrames)))
        : 2;
      const totalSteps = activeRig.totalFrames * loops;
      const exportFps = Math.max(8, Math.round(fps * playSpeed));
      let offlineAudio: AudioBuffer | null = null;
      if (project.audio && !project.audio.muted && project.audio.volume > 0.001) {
        await exportPlayer.ensureLoaded(project.audio);
        const rawBuf = exportPlayer.getDecodedBuffer();
        if (rawBuf) {
          offlineAudio = await renderAudioTrackOffline({
            sourceBuffer: rawBuf,
            durationSec: totalSteps / exportFps,
            volume: project.audio.volume,
            voiceEffect: project.audio.voiceEffect ?? 'natural',
            loop: true,
          }).catch(() => rawBuf);
        }
      }

      if (exportAbortRef.current || ctrl.signal.aborted) {
        throw new ExportCancelledError();
      }

      // PATH 1: WebCodecs H.264 MP4 (`VETO-S3-08`: throws ExportCancelledError on cancel -> NEVER fall back to MediaRecorder!)
      const mp4Blob = await encodeFramesToMp4WebCodecs({
        width: W,
        height: H,
        fps: exportFps,
        totalFrames: totalSteps,
        audioBuffer: offlineAudio,
        audioVolume: 1,
        signal: ctrl.signal,
        shouldAbort: () => exportAbortRef.current || ctrl.signal.aborted,
        onProgress: (done, total) => {
          setExportPct(Math.min(96, Math.round((done / Math.max(1, total)) * 90) + 5));
          setExportLabel(`${done}/${total}`);
        },
        drawFrame: async (wctx, i) => {
          const f = i % activeRig.totalFrames;
          await renderMeshWarpFrame(wctx, activeRig, f, W, H, {
            paperColor: project.paperColor,
            backdrop: backdrop === 'transparent' ? 'paper' : backdrop,
            audio: project.audio,
            showPins: false,
            showMeshGrid: false,
            yawDeg: puppetAngleDeg,
            fps: exportFps,
            customMouths: customMouthImagesRef.current,
          });
          if (i >= totalSteps - Math.round(exportFps * 0.5)) {
            drawKagitSealStamp(wctx, W, H, 0.85);
          }
        },
      });
      if (mp4Blob) {
        const safeName = activeRig.name.replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_').slice(0, 32) || 'kukla';
        triggerDownload(mp4Blob, `${safeName}.mp4`);
        soundEngine.clapperSnap();
        notify(t('puppetMp4Downloaded'));
        setPuppetExportOpen(false);
        return;
      }

      if (exportAbortRef.current || ctrl.signal.aborted) {
        throw new ExportCancelledError();
      }

      // PATH 2: MediaRecorder fallback ONLY when WebCodecs returned `null` (unavailable)
      off = document.createElement('canvas');
      off.width = W;
      off.height = H;
      const ctx = off.getContext('2d', { alpha: false })!;

      const chosen = pickBestMediaRecorderFormat(Boolean(project.audio && !project.audio.muted));
      if (!chosen || typeof off.captureStream !== 'function') {
        notify(t('exportWebViewFallbackToast'), 'info');
        return;
      }
      const mime = chosen.mime;

      const videoStream = off.captureStream(exportFps);
      capturedVideoStream = videoStream;
      const tracks: MediaStreamTrack[] = [...videoStream.getVideoTracks()];
      capturedTracks.push(...tracks);
      let startSilentAudio: (() => void) | null = null;
      if (project.audio && !project.audio.muted) {
        await exportPlayer.ensureLoaded(project.audio);
        const attached = exportPlayer.attachSilentExportStream(
          project.audio.volume,
          project.audio.voiceEffect ?? 'natural'
        );
        if (attached) {
          const audioTracks = attached.stream.getAudioTracks();
          tracks.push(...audioTracks);
          capturedTracks.push(...audioTracks);
          startSilentAudio = attached.start;
        }
      }

      recorder = new MediaRecorder(new MediaStream(tracks), {
        mimeType: mime,
        videoBitsPerSecond: 5_500_000,
      });
      const chunks: Blob[] = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      const stopped = new Promise<void>((res) => {
        recorder!.onstop = () => res();
      });
      const onAbortStop = () => {
        try {
          if (recorder && recorder.state !== 'inactive') recorder.stop();
        } catch {
          // ignore
        }
      };
      ctrl.signal.addEventListener('abort', onAbortStop, { once: true });

      const stepMs = Math.round(1000 / Math.max(8, fps * playSpeed));

      recorder.start();
      startSilentAudio?.();

      for (let i = 0; i < totalSteps; i++) {
        if (exportAbortRef.current || ctrl.signal.aborted) break;
        const f = i % activeRig.totalFrames;
        await renderMeshWarpFrame(ctx, activeRig, f, W, H, {
          paperColor: project.paperColor,
          backdrop: backdrop === 'transparent' ? 'paper' : backdrop,
          audio: project.audio,
          showPins: false,
          showMeshGrid: false,
          yawDeg: puppetAngleDeg,
          fps: exportFps,
          customMouths: customMouthImagesRef.current,
        });
        if (i >= totalSteps - Math.round(exportFps * 0.5)) {
          drawKagitSealStamp(ctx, W, H, 0.85);
        }
        setExportPct(Math.min(95, Math.round(((i + 1) / totalSteps) * 90) + 5));
        setExportLabel(`${i + 1}/${totalSteps}`);
        await new Promise((r) => setTimeout(r, stepMs));
      }

      ctrl.signal.removeEventListener('abort', onAbortStop);
      exportPlayer.stop();
      if (recorder.state !== 'inactive') recorder.stop();
      await stopped;

      if (exportAbortRef.current || ctrl.signal.aborted) {
        if (mountedRef.current) notify(t('filmExportCancelled'), 'info');
        return;
      }

      const outBlob = new Blob(chunks, { type: mime });
      if (outBlob.size < 256) {
        throw new Error('exportErrOutputTooSmall');
      }
      const ext = mime.includes('mp4') ? 'mp4' : 'webm';
      const safe = activeRig.name.replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_').slice(0, 32) || 'kukla';
      triggerDownload(outBlob, `${safe}.${ext}`);
      soundEngine.clapperSnap();
      if (mountedRef.current) {
        notify(t('puppetVideoDownloaded'));
        setPuppetExportOpen(false);
      }
    } catch (err) {
      if (
        isExportCancelledError(err) ||
        isMediaIntakeAbortError(err) ||
        (err instanceof Error && err.name === 'AbortError') ||
        exportAbortRef.current ||
        ctrl.signal.aborted
      ) {
        if (mountedRef.current) notify(t('exportCancelledToast'), 'info');
      } else if (mountedRef.current) {
        notify(resolvePuppetExportError(err, 'puppetErrVideoExport'), 'error');
      }
    } finally {
      if (recorder && recorder.state !== 'inactive') {
        try {
          recorder.stop();
        } catch {
          // ignore
        }
      }
      for (const tr of capturedTracks) {
        try {
          tr.stop();
        } catch {
          // ignore
        }
      }
      capturedVideoStream?.getTracks().forEach((tr) => {
        try {
          tr.stop();
        } catch {
          // ignore
        }
      });
      releaseCanvasMemory(off);
      exportPlayer.dispose();
      if (exportAbortControllerRef.current === ctrl) {
        exportAbortControllerRef.current = null;
      }
      if (mountedRef.current) {
        setExportingKind(null);
        setExportPct(0);
      }
    }
  };

  const handleExportPuppetGif = async () => {
    if (!activeRig || !project || exportingKind) return;
    setPlaying(false);
    exportAbortRef.current = false;
    exportAbortControllerRef.current?.abort();
    const ctrl = new AbortController();
    exportAbortControllerRef.current = ctrl;
    setExportingKind('gif');
    setExportPct(5);

    let off: HTMLCanvasElement | null = null;
    try {
      const W = 540;
      const H = 304;
      off = document.createElement('canvas');
      off.width = W;
      off.height = H;
      const ctx = off.getContext('2d', { willReadFrequently: true })!;
      const frames: { rgba: Uint8ClampedArray; hold: number }[] = [];

      for (let f = 0; f < activeRig.totalFrames; f++) {
        if (exportAbortRef.current || ctrl.signal.aborted) {
          throw new ExportCancelledError();
        }
        await renderMeshWarpFrame(ctx, activeRig, f, W, H, {
          paperColor: project.paperColor,
          backdrop: backdrop === 'transparent' ? 'paper' : backdrop,
          audio: project.audio,
          showPins: false,
          showMeshGrid: false,
          yawDeg: puppetAngleDeg,
          fps: project.fps,
          customMouths: customMouthImagesRef.current,
        });
        frames.push({ rgba: new Uint8ClampedArray(ctx.getImageData(0, 0, W, H).data), hold: 1 });
        setExportPct(5 + Math.round(((f + 1) / activeRig.totalFrames) * 68));
        setExportLabel(`GIF ${f + 1}/${activeRig.totalFrames}`);
        await new Promise<void>((r) => setTimeout(r, 0));
      }

      if (exportAbortRef.current || ctrl.signal.aborted) {
        throw new ExportCancelledError();
      }
      setExportPct(80);
      const effectiveFps = Math.max(6, Math.round(project.fps * playSpeed));
      const gifBlob = await runGifEncode(
        {
          width: W,
          height: H,
          delayCs: Math.max(3, Math.round(100 / effectiveFps)),
          frames,
        },
        { signal: ctrl.signal }
      );
      if (exportAbortRef.current || ctrl.signal.aborted) {
        throw new ExportCancelledError();
      }
      const safe = activeRig.name.replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_').slice(0, 32) || 'kukla';
      triggerDownload(gifBlob, `${safe}.gif`);
      soundEngine.clapperSnap();
      if (mountedRef.current) {
        notify(t('puppetGifDownloaded'));
        setPuppetExportOpen(false);
      }
    } catch (err) {
      if (
        isExportCancelledError(err) ||
        isMediaIntakeAbortError(err) ||
        (err instanceof Error && err.name === 'AbortError') ||
        exportAbortRef.current ||
        ctrl.signal.aborted
      ) {
        if (mountedRef.current) notify(t('exportCancelledToast'), 'info');
      } else if (mountedRef.current) {
        notify(resolvePuppetExportError(err, 'puppetErrGifExport'), 'error');
      }
    } finally {
      releaseCanvasMemory(off);
      if (exportAbortControllerRef.current === ctrl) {
        exportAbortControllerRef.current = null;
      }
      if (mountedRef.current) {
        setExportingKind(null);
        setExportPct(0);
      }
    }
  };

  const handleDownloadPuppetPng = async () => {
    if (!activeRig || !project) return;
    const c = document.createElement('canvas');
    c.width = project.width;
    c.height = project.height;
    try {
      const ctx = c.getContext('2d')!;
      await renderMeshWarpFrame(ctx, activeRig, rigFrame, project.width, project.height, {
        paperColor: backdrop === 'transparent' ? undefined : project.paperColor,
        backdrop,
        audio: project.audio,
        showPins: false,
        showMeshGrid: false,
        yawDeg: puppetAngleDeg,
        fps: project.fps,
        customMouths: customMouthImagesRef.current,
      });
      const blob = await canvasToPngBlob(c);
      const safe = activeRig.name.replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_').slice(0, 32) || 'kukla';
      triggerDownload(blob, `${safe}_kare${rigFrame + 1}.png`);
      soundEngine.shutter();
      notify(t('puppetPngDownloaded'));
    } finally {
      releaseCanvasMemory(c);
    }
  };

  // FAST, NON-BLOCKING SEND TO DRAW (< 2.5s via reusable canvas + WebP + cancellable `signal`!)
  const handleSendToDraw = async () => {
    if (!activeRig || !project || exportingKind) return;
    setPlaying(false);
    exportAbortRef.current = false;
    exportAbortControllerRef.current?.abort();
    const ctrl = new AbortController();
    exportAbortControllerRef.current = ctrl;
    setExportingKind('draw');
    setExportPct(5);
    const preRendered: ImageBitmap[] = [];
    let work: HTMLCanvasElement | null = null;
    try {
      // Pre-render cleanly frame-by-frame into reusable canvas via async helper
      const framesToBake = activeRig.totalFrames;
      work = document.createElement('canvas');
      work.width = project.width;
      work.height = project.height;
      const wctx = work.getContext('2d')!;
      for (let f = 0; f < framesToBake; f++) {
        if (exportAbortRef.current || ctrl.signal.aborted) {
          throw new ExportCancelledError();
        }
        await renderMeshWarpFrame(wctx, activeRig, f, project.width, project.height, {
          backdrop: 'transparent',
          audio: project.audio,
          showPins: false,
          showMeshGrid: false,
          yawDeg: puppetAngleDeg,
          fps: project.fps,
          customMouths: customMouthImagesRef.current,
        });
        preRendered.push(await createImageBitmap(work));
        setExportPct(Math.round(((f + 1) / framesToBake) * 45));
      }

      const added = await bakeRenderedShotToFrames(
        preRendered.length,
        (ctx, idx, w, h) => {
          ctx.drawImage(preRendered[idx], 0, 0, w, h);
        },
        {
          replace: false,
          notePrefix: t('puppetNotePrefix'),
          layerName: t('puppetLayerSceneName'),
          topLayerName: t('filmLayerTopEffects'),
          signal: ctrl.signal,
          onProgress: (done, total) => {
            setExportPct(45 + Math.round((done / total) * 55));
            setExportLabel(`${t('puppetSendingToDraw')}… ${done}/${total}`);
          },
        }
      );
      if (added > 0) {
        setPuppetExportOpen(false);
        soundEngine.clapperSnap();
        notify(tf('puppetFramesSentDraw', { count: added }));
      } else {
        notify(t('exportErrEmptyFrames'), 'error');
      }
    } catch (err) {
      if (
        isExportCancelledError(err) ||
        isMediaIntakeAbortError(err) ||
        (err instanceof Error && err.name === 'AbortError') ||
        exportAbortRef.current ||
        ctrl.signal.aborted
      ) {
        if (mountedRef.current) notify(t('exportCancelledToast'), 'info');
      } else if (mountedRef.current) {
        notify(resolvePuppetExportError(err, 'puppetErrVideoExport'), 'error');
      }
    } finally {
      releaseCanvasMemory(work);
      for (const b of preRendered) {
        try {
          b.close();
        } catch {
          // ignore
        }
      }
      if (exportAbortControllerRef.current === ctrl) {
        exportAbortControllerRef.current = null;
      }
      if (mountedRef.current) {
        setExportingKind(null);
        setExportPct(0);
      }
    }
  };

  // Bridge to Mini Film WITH real StyleDNA + anatomy extraction (no unwanted scarf on custom art!)
  const handleSendToFilm = async () => {
    if (!activeRig || !project) return;
    soundEngine.projectorClick();
    const { compileDirectorPromptToFilmGraph, DIRECTOR_PRESETS, extractStyleDNAFromCanvas } =
      await import('../../engine/film25dEngine');
    const bmp = await getBitmapBag().acquireKey(activeRig.sourceBlobKey);
    const dna = bmp ? extractStyleDNAFromCanvas(bmp) : undefined;
    const pack = bmp ? getOrBuildCachedRigPack(bmp) : null;
    const baseGraph =
      project.filmGraph ?? compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
    updateFilmGraph({
      ...baseGraph,
      actor: {
        ...baseGraph.actor,
        name: activeRig.name,
        sourceBlobKey: activeRig.sourceBlobKey,
        sourceW: activeRig.sourceW,
        sourceH: activeRig.sourceH,
        rigidHeadEndY: pack?.anatomy.headEndV ?? baseGraph.actor.rigidHeadEndY,
        secondaryPhysics: false,
        styleDna: dna ?? baseGraph.actor.styleDna,
        decomposed: null,
        ...(activeMasterRig ? { masterRig: activeMasterRig } : {}),
      },
    });
    setMode('film');
    notify(tf('puppetStarringInFilm', { name: localizeActorName(activeRig.name, locale) }));
  };

  // Keyboard Shortcuts (Space, Left/Right, Ctrl+Z/Y, Delete, Escape)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (typeof document !== 'undefined' && document.querySelector('[role="dialog"][aria-modal="true"]')) {
        return;
      }
      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);

      if (e.key === 'Escape') {
        if (puppetExportOpen && !exportingKind) {
          setPuppetExportOpen(false);
          return;
        }
        if (liveRecCountdown !== null) {
          cancelLiveCountdown();
          return;
        }
        if (toolMode !== 'drag') {
          setToolMode('drag');
          return;
        }
      }
      if (inInput) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
        return;
      }
      if (e.code === 'Space' && activeRigRef.current) {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === 'ArrowLeft' && activeRigRef.current) {
        e.preventDefault();
        setPlaying(false);
        const total = activeRigRef.current.totalFrames;
        setRigFrame((f) => (f - 1 + total) % total);
      } else if (e.key === 'ArrowRight' && activeRigRef.current) {
        e.preventDefault();
        setPlaying(false);
        const total = activeRigRef.current.totalFrames;
        setRigFrame((f) => (f + 1) % total);
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedPinId && !playing) {
        e.preventDefault();
        handleDeleteSelectedPin();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    cancelLiveCountdown,
    exportingKind,
    handleDeleteSelectedPin,
    handleRedo,
    handleUndo,
    liveRecCountdown,
    playing,
    puppetExportOpen,
    selectedPinId,
    setPuppetExportOpen,
    toolMode,
  ]);

  if (!project) return null;

  return (
    <div
      className="flex-1 flex flex-col lg:flex-row min-h-0 overflow-hidden select-none relative"
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes('Files')) {
          e.preventDefault();
          if (!dragOverStage) setDragOverStage(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragOverStage(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragOverStage(false);
        const file = e.dataTransfer.files?.[0];
        if (file) void importImageFile(file);
      }}
    >
      {dragOverStage && (
        <div className="pointer-events-none absolute inset-3 z-40 rounded-3xl border-2 border-dashed border-ink-brass bg-black/65 backdrop-blur-sm flex flex-col items-center justify-center gap-2">
          <Upload className="w-10 h-10 text-ink-brass animate-bounce" />
          <span className="font-mono text-sm font-bold text-ink-brass">{t('puppetDropHint')}</span>
        </div>
      )}
      {/* MAIN INTERACTIVE FLEX PUPPET STAGE — Guaranteed visible height on mobile/tablet! */}
      <div className="shrink-0 min-h-[272px] sm:min-h-[344px] md:min-h-[420px] lg:shrink lg:min-h-0 lg:flex-1 flex flex-col p-2.5 sm:p-3 gap-2 overflow-hidden">
        {!activeRig ? (
          <div className="flex-1 rounded-3xl console-well border border-dashed border-desk-border flex flex-col items-center justify-center p-8 text-center gap-4">
            <Sparkles className="w-10 h-10 text-ink-brass" />
            <div className="max-w-md space-y-1.5">
              <h3 className="text-lg font-extrabold text-desk-text">{t('puppetEmptyFlexTitle')}</h3>
              <p className="text-xs text-desk-muted leading-relaxed">{t('puppetEmptyFlexDesc')}</p>
            </div>
            <div className="flex flex-wrap justify-center gap-2.5">
              <KeycapButton variant="vermilion" size="md" onClick={() => void handleLoadSampleCharacter()}>
                <Sparkles className="w-4 h-4" />
                {t('puppetTrySample')}
              </KeycapButton>
              <KeycapButton variant="ivory" size="md" onClick={() => void handleLoadFromActiveFrame()}>
                <Layers className="w-4 h-4" />
                {t('puppetFromMyArt')}
              </KeycapButton>
              <KeycapButton variant="brass" size="md" onClick={() => fileInputRef.current?.click()}>
                <Upload className="w-4 h-4" />
                {t('puppetUploadArt')}
              </KeycapButton>
            </div>
          </div>
        ) : (
          <>
            {/* Compact Top Stage Utility Bar (Rig Switcher + Undo/Redo + Speed) */}
            <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
              <div className="flex items-center gap-2 min-w-0">
                <span className="hardware-led" data-on={playing ? 'emerald' : 'amber'} />
                {meshRigs.length > 1 ? (
                  <select
                    value={activeRig.id}
                    onChange={(e) => {
                      setActiveRigId(e.target.value);
                      setRigFrame(0);
                      setConfirmDelete(false);
                    }}
                    className="px-2.5 py-1 rounded-lg console-well border border-desk-border text-xs font-bold text-desk-text max-w-[220px]"
                  >
                    {meshRigs.map((r) => (
                      <option key={r.id} value={r.id}>
                        {localizeActorName(r.name, locale)}
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="font-mono text-xs font-bold text-desk-text truncate max-w-[220px]">
                    {localizeActorName(activeRig.name, locale)}
                  </span>
                )}
                {toolMode === 'mouth' && (
                  <span className="px-2 py-0.5 rounded-full bg-ink-brass/20 border border-ink-brass font-mono text-[11px] font-bold text-ink-brass">
                    {t('puppetMouthPosHint')}
                  </span>
                )}
                {toolMode === 'erase-pocket' && (
                  <span className="px-2 py-0.5 rounded-full bg-ink-emerald/20 border border-ink-emerald font-mono text-xs font-bold text-ink-emerald">
                    {t('puppetErasePocketHint')}
                  </span>
                )}
                {autoSetupPending && !activeRig.autoRigSummary && (
                  <span className="px-2.5 py-0.5 rounded-full console-well border border-ink-brass/40 text-xs font-semibold text-ink-brass">
                    {t('rigAutoSetupPreparing')}
                  </span>
                )}
                {activeRig.autoRigSummary && (
                  <span
                    title={tf('rigAutoSetupDetails', {
                      creature: t(CREATURE_LABEL_KEYS[activeRig.creatureClass ?? 'humanoid']),
                      chains: activeRig.autoRigSummary.secondaryChainCount,
                      props: activeRig.autoRigSummary.rigidPropCount,
                    })}
                    className="px-2.5 py-0.5 rounded-full bg-emerald-950/75 border border-emerald-400/45 text-xs font-bold text-emerald-200 inline-flex items-center gap-1.5"
                  >
                    <span>{tf('rigAutoSetupReadyBadge', { score: activeRig.autoRigSummary.score })}</span>
                    <span className="text-emerald-300/90">
                      · {t(CREATURE_LABEL_KEYS[activeRig.creatureClass ?? 'humanoid'])}
                    </span>
                  </span>
                )}
                {liveAutoRigReport && liveAutoRigReport.quality.warnings.length > 0 && (
                  <span className="px-2 py-0.5 rounded-full bg-amber-950/75 border border-amber-400/45 text-xs font-semibold text-amber-200">
                    {t(
                      liveAutoRigReport.quality.warnings[0] === 'low_contrast'
                        ? 'rigAutoWarnContrast'
                        : liveAutoRigReport.quality.warnings[0] === 'merged_limbs'
                          ? 'rigAutoWarnMerged'
                          : liveAutoRigReport.quality.warnings[0] === 'clipped_extremity'
                            ? 'rigAutoWarnClipped'
                            : 'rigAutoWarnTiny'
                    )}
                  </span>
                )}
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void handleOpenPuppetMasterModal()}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-bold inline-flex items-center gap-1 border transition-colors ${
                    countRigViews(activeMasterRig) >= 3
                      ? 'bg-emerald-950/75 border-emerald-400/50 text-emerald-200 hover:border-emerald-300'
                      : 'console-well border-ink-brass/45 text-ink-brass hover:border-ink-brass'
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5 shrink-0" />
                  <span>
                    {countRigViews(activeMasterRig) >= 3
                      ? `${t('v4Ready360')} (${countRigViews(activeMasterRig)}/4)`
                      : t('v4AnglesPill')}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={histCounts.past === 0}
                  onClick={handleUndo}
                  title={t('puppetUndoTitle')}
                  className="p-1.5 rounded-lg console-well border border-desk-border text-desk-muted hover:text-desk-text disabled:opacity-35"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={histCounts.future === 0}
                  onClick={handleRedo}
                  title={t('puppetRedoTitle')}
                  className="p-1.5 rounded-lg console-well border border-desk-border text-desk-muted hover:text-desk-text disabled:opacity-35"
                >
                  <Redo2 className="w-3.5 h-3.5" />
                </button>

                <div className="flex items-center gap-0.5 p-0.5 rounded-lg console-well border border-desk-border font-mono text-[11px]">
                  {([0.5, 1, 1.5] as const).map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      onClick={() => setPlaySpeed(sp)}
                      className={`px-1.5 py-0.5 rounded-md font-bold transition-colors ${
                        playSpeed === sp
                          ? 'bg-desk-panel text-ink-brass'
                          : 'text-desk-muted hover:text-desk-text'
                      }`}
                    >
                      {sp}×
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Live 16:9 Stage Canvas */}
            <div className="flex-1 min-h-[164px] flex items-center justify-center relative">
              <div
                className={`relative w-full max-w-[760px] max-h-full min-h-[164px] aspect-video rounded-2xl overflow-hidden border border-black/30 shadow-2xl ${
                  backdrop === 'transparent' ? 'bg-neutral-900/40' : ''
                }`}
              >
                <canvas
                  ref={canvasRef}
                  onPointerDown={handleCanvasPointerDown}
                  onPointerMove={handleCanvasPointerMove}
                  onPointerUp={handleCanvasPointerUp}
                  onPointerCancel={handleCanvasPointerUp}
                  className={`w-full h-full block touch-none ${
                    toolMode === 'drag' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
                  }`}
                />

                {/* Cancellable 3-2-1 Live Performance Countdown */}
                {liveRecCountdown !== null && (
                  <div className="absolute inset-0 bg-black/55 flex flex-col items-center justify-center gap-2 pointer-events-none">
                    <span className="font-mono text-7xl font-extrabold text-ink-vermilion drop-shadow-lg">
                      {liveRecCountdown}
                    </span>
                    <span className="font-mono text-xs text-white/95">{t('puppetLiveRecReady')}</span>
                  </div>
                )}

                {liveRecording && (
                  <div className="absolute top-3 left-3 px-3 py-1 rounded-full bg-red-600 text-white font-mono text-xs font-bold flex items-center gap-2 shadow-lg animate-pulse">
                    <span className="w-2 h-2 rounded-full bg-white" />
                    {t('puppetLiveRecBadge')} · {rigFrame + 1}/{activeRig.totalFrames}
                  </div>
                )}
              </div>
            </div>

            {/* 2.5D Perspective & 360° Turn Slider (-35°..+35° on single view, -180°..+180° when 2+ views exist) */}
            <div className="shrink-0 px-3 py-1.5 rounded-xl console-well border border-ink-brass/35 flex items-center gap-2.5 text-[11px]">
              <span className="font-bold text-ink-brass shrink-0">
                {isMultiAngleMaster
                  ? t('v4TurnPreviewLabel')
                  : t('puppetViewYawLabel' as TranslationKey)}
              </span>
              <input
                type="range"
                aria-label={t('puppetViewYawLabel' as TranslationKey)}
                min={isMultiAngleMaster ? -180 : -35}
                max={isMultiAngleMaster ? 180 : 35}
                step={isMultiAngleMaster ? 5 : 1}
                value={puppetAngleDeg}
                onChange={(e) => setPuppetAngleDeg(Number(e.target.value))}
                className="flex-1 accent-ink-brass h-1.5 cursor-pointer"
              />
              <span className="font-mono text-desk-muted w-10 text-right shrink-0 tabular-nums">
                {puppetAngleDeg > 0 ? `+${puppetAngleDeg}°` : `${puppetAngleDeg}°`}
              </span>
              {puppetAngleDeg !== 0 && (
                <button
                  type="button"
                  onClick={() => setPuppetAngleDeg(0)}
                  className="text-[11px] font-bold text-desk-muted hover:text-ink-brass"
                >
                  0°
                </button>
              )}
            </div>

            {/* Bottom Transport & Direct Export Bar */}
            <div className="rounded-2xl bg-desk-surface border border-desk-border px-3 py-2 flex flex-wrap items-center gap-2 shrink-0">
              <KeycapButton
                size="sm"
                variant="vermilion"
                pressed={playing}
                led={playing ? 'emerald' : 'off'}
                ledPulse={playing}
                onClick={() => setPlaying((v) => !v)}
              >
                <MotionPlayIcon playing={playing} className="w-3.5 h-3.5" />
                {playing ? t('puppetStop') : t('puppetPlay')}
              </KeycapButton>

              <KeycapButton
                size="sm"
                variant={liveRecording || liveRecCountdown !== null ? 'vermilion' : 'brass'}
                pressed={liveRecording}
                led={liveRecording ? 'vermilion' : 'amber'}
                ledPulse={liveRecording}
                onClick={handleToggleLiveRec}
              >
                <Radio className="w-3.5 h-3.5" />
                {liveRecCountdown !== null
                  ? `${t('puppetLiveRecCancel')} (${liveRecCountdown})`
                  : liveRecording
                    ? t('puppetLiveRecStop')
                    : t('puppetLiveRec')}
              </KeycapButton>

              <input
                type="range"
                min={0}
                max={Math.max(0, activeRig.totalFrames - 1)}
                value={rigFrame}
                onChange={(e) => {
                  setPlaying(false);
                  setRigFrame(Number(e.target.value));
                }}
                className="studio-fader flex-1 min-w-[100px]"
              />
              <span className="font-mono text-xs text-desk-muted w-12 text-right tabular-nums">
                {rigFrame + 1}/{activeRig.totalFrames}
              </span>

              <button
                type="button"
                disabled={Boolean(exportingKind)}
                onClick={() => void handleSendToDraw()}
                className="px-2.5 py-1.5 rounded-xl console-well border border-desk-border hover:border-ink-brass text-[11px] font-bold text-desk-text inline-flex items-center gap-1.5 disabled:opacity-50"
              >
                <Film className="w-3.5 h-3.5 text-ink-brass" />
                {exportingKind === 'draw' ? exportLabel || `${t('puppetSendingToDraw')}…` : t('puppetSendToDraw')}
              </button>

              <KeycapButton
                data-tour="puppet-export"
                size="sm"
                variant="brass"
                disabled={Boolean(exportingKind)}
                onClick={() => setPuppetExportOpen(true)}
              >
                <Download className="w-3.5 h-3.5" />
                {t('puppetDownloadBtn')}
              </KeycapButton>
            </div>
          </>
        )}
      </div>

      {/* RIGHT CLEAN 3-TAB CONTROL DECK (ZERO VERTICAL OVERFLOW AT 1280x800!) */}
      <aside className="w-full flex-1 min-h-0 overflow-y-auto lg:w-[316px] lg:flex-none lg:shrink-0 border-t lg:border-t-0 lg:border-l border-desk-border bg-desk-surface flex flex-col lg:overflow-hidden">
        <div className="p-2 border-b border-desk-border flex items-center gap-1 shrink-0">
          {(
            [
              { id: 'motion', label: t('puppetRightTabMotion') },
              { id: 'voice', label: t('puppetRightTabVoice') },
              { id: 'pins', label: t('puppetRightTabPins') },
            ] as const
          ).map((tabItem) => (
            <button
              key={tabItem.id}
              type="button"
              data-tour={tabItem.id === 'voice' ? 'puppet-voice-tab' : undefined}
              onClick={() => {
                soundEngine.click(1.04);
                setRightTab(tabItem.id);
              }}
              className={`flex-1 py-1.5 px-1.5 rounded-lg text-[11px] font-bold border transition-colors flex items-center justify-center gap-1 whitespace-nowrap ${
                rightTab === tabItem.id
                  ? 'bg-desk-panel border-ink-brass text-desk-text shadow-sm'
                  : 'border-transparent text-desk-muted hover:text-desk-text'
              }`}
            >
              {tabItem.id === 'voice' && project.audio && !project.audio.muted && (
                <span className="hardware-led" data-on="emerald" />
              )}
              {tabItem.label}
            </button>
          ))}
        </div>

        <div className="p-3 lg:flex-1 lg:overflow-y-auto space-y-3">
          {/* TAB 1: MOTION & CHARACTER */}
          {rightTab === 'motion' && (
            <>
              <div className="rounded-2xl console-well border border-desk-border p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-desk-muted">
                    {t('puppetSourceTitle')}
                  </span>
                  {activeRig && !confirmDelete && (
                    <button
                      type="button"
                      onClick={() => setConfirmDelete(true)}
                      className="text-desk-muted hover:text-ink-vermilion"
                      title={t('puppetDeleteTitle')}
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                  {activeRig && confirmDelete && (
                    <div className="flex items-center gap-1 font-mono text-[11px]">
                      <span className="text-ink-vermilion">{t('puppetDeleteConfirm')}</span>
                      <button
                        type="button"
                        onClick={() => {
                          deleteMeshRig(activeRig.id);
                          setConfirmDelete(false);
                          setPlaying(false);
                        }}
                        className="px-1.5 py-0.5 rounded bg-ink-vermilion text-white font-bold"
                      >
                        {t('puppetDeleteYes')}
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDelete(false)}
                        className="px-1.5 py-0.5 rounded bg-desk-panel text-desk-muted"
                      >
                        {t('puppetDeleteNo')}
                      </button>
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-3 gap-1.5">
                  <button
                    type="button"
                    onClick={() => void handleLoadSampleCharacter()}
                    className="py-1.5 px-2 rounded-lg bg-desk-surface border border-desk-border hover:border-ink-brass text-[11px] font-bold text-desk-text"
                  >
                    {t('puppetBtnSample')}
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleLoadFromActiveFrame()}
                    className={`py-1.5 px-2 rounded-lg border text-[11px] font-bold ${
                      hasDrawnCel
                        ? 'bg-ink-brass/15 border-ink-brass text-desk-text'
                        : 'bg-desk-surface border-desk-border hover:border-desk-muted text-desk-text'
                    }`}
                  >
                    {t('puppetBtnMyArt')}
                  </button>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="py-1.5 px-2 rounded-lg bg-desk-surface border border-desk-border hover:border-desk-muted text-[11px] font-bold text-desk-text"
                  >
                    {t('puppetBtnUpload')}
                  </button>
                </div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="hidden"
                  onChange={handleUploadDrawing}
                />
              </div>

              {activeRig && (
                <>
                  {/* 6 1-Tap Motion Presets WITH Clear Active Highlight */}
                  <div
                    data-tour="puppet-moves"
                    className="rounded-2xl console-well border border-desk-border p-3 space-y-2"
                  >
                    <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-ink-brass flex items-center gap-1.5">
                      <Wand2 className="w-3.5 h-3.5" />
                      {t('puppetMovesTitle')}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {motionPresets.map((pr) => {
                        const isActive = activePreset === pr.id;
                        return (
                          <button
                            key={pr.id}
                            type="button"
                            onClick={() => applyPreset(pr.id)}
                            className={`py-2 px-2 rounded-xl border text-[11px] font-bold transition-all flex items-center justify-center gap-1.5 ${
                              isActive
                                ? 'bg-desk-panel border-ink-vermilion text-desk-text shadow-sm'
                                : 'bg-desk-surface border-desk-border hover:border-ink-brass text-desk-muted hover:text-desk-text'
                            }`}
                          >
                            {isActive && <span className="hardware-led" data-on="vermilion" />}
                            {pr.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* 6 Expressive Cartoon Facial Emotions (Works on BOTH 2-Bone IK & Elastic Creatures!) */}
                  <div className="rounded-2xl console-well border border-desk-border p-3 space-y-2">
                    <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-desk-muted block">
                      {t('puppetEmotionTitle')}
                    </span>
                    <div className="grid grid-cols-3 gap-1">
                      {emotionOptions.map((em) => {
                        const active = (activeRig.emotion ?? 'neutral') === em.id;
                        return (
                          <button
                            key={em.id}
                            type="button"
                            onClick={() => {
                              commitRig({ ...activeRig, emotion: em.id });
                              soundEngine.click(1.06);
                            }}
                            className={`py-1.5 px-1 rounded-lg border text-[11px] font-bold transition-colors ${
                              active
                                ? 'bg-desk-panel border-ink-brass text-desk-text shadow-sm'
                                : 'bg-desk-surface border-desk-border text-desk-muted hover:text-desk-text'
                            }`}
                          >
                            {em.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Stage Backdrop Selector */}
                  <div className="rounded-2xl console-well border border-desk-border p-3 space-y-2">
                    <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-desk-muted block">
                      {t('puppetBackdropTitle')}
                    </span>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                      {(
                        [
                          { id: 'paper', label: t('puppetBgPaper') },
                          { id: 'night', label: t('puppetBgNight') },
                          { id: 'sunset', label: t('puppetBgSunset') },
                          { id: 'transparent', label: t('puppetBgClear') },
                        ] as const
                      ).map((bg) => (
                        <button
                          key={bg.id}
                          type="button"
                          onClick={() => setBackdrop(bg.id)}
                          className={`py-1.5 px-1 rounded-lg border text-[11px] font-bold transition-colors ${
                            backdrop === bg.id
                              ? 'bg-desk-panel border-ink-brass text-desk-text'
                              : 'bg-desk-surface border-desk-border text-desk-muted hover:text-desk-text'
                          }`}
                        >
                          {bg.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Clean Bridge to Short Film Studio (Zero "2.5D" jargon, extracts real StyleDNA!) */}
                  <div className="rounded-2xl console-well border border-ink-brass/35 p-3 space-y-2">
                    <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-ink-brass flex items-center gap-1.5">
                      <Clapperboard className="w-3.5 h-3.5" />
                      {t('puppetFilmBridgeTitle')}
                    </div>
                    <KeycapButton
                      size="sm"
                      variant="brass"
                      onClick={() => void handleSendToFilm()}
                      className="w-full"
                    >
                      <Clapperboard className="w-3.5 h-3.5" />
                      {t('puppetFilmBridgeBtn')}
                    </KeycapButton>
                  </div>
                </>
              )}
            </>
          )}

          {/* TAB 2: VOICE & TALKING STUDIO ($0 TYPE-TO-SPEAK + MIC + WAVEFORM + BLINK) */}
          {rightTab === 'voice' && activeRig && (
            <>
              {/* 100% $0 Offline Type & Speak */}
              <div className="rounded-2xl console-well border border-desk-border p-3 space-y-2">
                <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-ink-brass flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5" />
                  {t('puppetVoiceTitle')}
                </span>
                <input
                  type="text"
                  value={speechText}
                  onChange={(e) => setSpeechText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void handleTypeAndSpeak();
                  }}
                  placeholder={t('puppetVoicePlaceholder')}
                  className="w-full rounded-lg bg-desk-surface border border-desk-border px-2.5 py-1.5 text-xs text-desk-text select-text focus:outline-none focus:border-ink-brass"
                />
                <div className="flex gap-1.5">
                  <select
                    value={voiceTone}
                    onChange={(e) => setVoiceTone(e.target.value)}
                    className="flex-1 min-w-0 rounded-lg bg-desk-surface border border-desk-border px-2 py-1.5 text-[11px] font-bold text-desk-text"
                  >
                    {voiceTones.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.label}
                      </option>
                    ))}
                  </select>
                  <KeycapButton
                    size="sm"
                    variant="brass"
                    disabled={synthesizing}
                    onClick={() => void handleTypeAndSpeak()}
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    {t('puppetVoiceSpeakBtn')}
                  </KeycapButton>
                </div>

                {/* Microphone & Validated Audio File Upload */}
                <div className="flex gap-1.5 pt-1 border-t border-desk-border">
                  <KeycapButton
                    size="sm"
                    variant={micRecording ? 'vermilion' : 'graphite'}
                    led={micRecording ? 'vermilion' : project.audio ? 'emerald' : 'off'}
                    ledPulse={micRecording}
                    onClick={() => void toggleMicRecord()}
                    className="flex-1"
                  >
                    {micRecording ? <Square className="w-3 h-3 fill-current" /> : <Mic className="w-3.5 h-3.5" />}
                    {micRecording ? t('puppetVoiceMicStop') : t('puppetVoiceMicBtn')}
                  </KeycapButton>
                  <button
                    type="button"
                    onClick={() => audioInputRef.current?.click()}
                    className="px-2.5 py-1.5 rounded-lg bg-desk-surface border border-desk-border text-desk-muted hover:text-desk-text"
                    title={t('puppetVoiceUploadTitle')}
                  >
                    <Upload className="w-3.5 h-3.5" />
                  </button>
                  <input
                    ref={audioInputRef}
                    type="file"
                    accept="audio/wav,audio/mpeg,audio/ogg,audio/webm,audio/mp4,audio/flac,audio/aac,audio/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (!f) {
                        resetFileInput(audioInputRef.current);
                        return;
                      }
                      void handleAudioFileUpload(f);
                    }}
                  />
                </div>

                {/* Active Audio Waveform + Mute + Remove */}
                {project.audio && (
                  <div className="p-2 rounded-xl bg-desk-surface/80 border border-ink-emerald/40 space-y-1.5">
                    <div className="flex items-center justify-between gap-1 font-mono text-[11px]">
                      <span className="text-ink-emerald font-bold truncate flex items-center gap-1">
                        <AudioLines className="w-3 h-3 shrink-0" />
                        {project.audio.name} ({project.audio.durationSec.toFixed(1)}s)
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => updateAudioTrack({ muted: !project.audio!.muted })}
                          className="p-1 rounded hover:bg-desk-panel text-desk-muted hover:text-desk-text"
                          title={project.audio.muted ? t('puppetVoiceUnmute') : t('puppetVoiceMute')}
                        >
                          {project.audio.muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5 text-ink-emerald" />}
                        </button>
                        <button
                          type="button"
                          onClick={() => setAudioTrack(null)}
                          className="p-1 rounded hover:bg-desk-panel text-desk-muted hover:text-ink-vermilion"
                          title={t('puppetVoiceClear')}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="h-6 flex items-end gap-[2px] px-0.5">
                      {project.audio.peaks.filter((_, idx) => idx % 4 === 0).map((pk, idx) => (
                        <span
                          key={idx}
                          className={`flex-1 rounded-t ${project.audio?.muted ? 'bg-desk-muted/40' : 'bg-ink-emerald/80'}`}
                          style={{ height: `${Math.max(12, Math.round(pk * 100))}%` }}
                        />
                      ))}
                    </div>

                    {/* Real Web Audio Cartoon Voice FX (Live Playback + MP4 Export!) */}
                    <div className="pt-1.5 border-t border-desk-border/70 space-y-1">
                      <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-desk-muted block">
                        {t('puppetVoiceFxTitle')}
                      </span>
                      <div className="grid grid-cols-4 gap-1">
                        {voiceFxOptions.map((fx) => {
                          const active = (project.audio?.voiceEffect ?? 'natural') === fx.id;
                          return (
                            <button
                              key={fx.id}
                              type="button"
                              onClick={() => {
                                updateAudioTrack({ voiceEffect: fx.id });
                                soundEngine.click(1.08);
                              }}
                              className={`py-1 px-1 rounded-md border text-[11px] font-bold transition-colors ${
                                active
                                  ? 'bg-desk-panel border-ink-brass text-ink-brass'
                                  : 'bg-desk-surface border-desk-border text-desk-muted hover:text-desk-text'
                              }`}
                            >
                              {fx.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Mouth Position + Mouth Size + Live Auto-Blink */}
              <div className="rounded-2xl console-well border border-desk-border p-3 space-y-2.5">
                <button
                  type="button"
                  onClick={() => setToolMode((m) => (m === 'mouth' ? 'drag' : 'mouth'))}
                  className={`w-full py-2 px-3 rounded-xl text-xs font-bold border transition-colors ${
                    toolMode === 'mouth'
                      ? 'bg-ink-brass text-neutral-950 border-ink-brass shadow'
                      : 'bg-desk-surface border-desk-border hover:border-ink-brass text-desk-text'
                  }`}
                >
                  {t('puppetMouthPosBtn')}
                </button>

                {activeRig.mouthPos && (
                  <div>
                    <div className="flex justify-between font-mono text-[11px] text-desk-muted mb-0.5">
                      <span>{t('puppetMouthSize')}</span>
                      <span className="text-desk-text font-bold">
                        {Math.round(activeRig.mouthPos.scale * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.6}
                      max={1.6}
                      step={0.05}
                      value={activeRig.mouthPos.scale}
                      onChange={(e) =>
                        commitRig(
                          {
                            ...activeRig,
                            mouthPos: { ...activeRig.mouthPos!, scale: Number(e.target.value) },
                          },
                          false
                        )
                      }
                      className="studio-fader w-full"
                    />
                  </div>
                )}

                <div className="pt-1.5 border-t border-desk-border flex items-center justify-between">
                  <span className="font-mono text-[11px] font-bold text-desk-text">
                    {t('puppetAutoBlink')}
                  </span>
                  <ToggleLeverSwitch
                    checked={Boolean(activeRig.autoBlink)}
                    onChange={(val) => commitRig({ ...activeRig, autoBlink: val })}
                  />
                </div>
              </div>
            </>
          )}

          {/* TAB 3: PINS, POSE SCOPE & TEXTURE */}
          {rightTab === 'pins' && activeRig && (
            <>
              <div className="rounded-2xl console-well border border-desk-border p-3 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-desk-muted">
                    {t('puppetPinsTitle')} ({activeRig.pins.length})
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      commitRig({
                        ...activeRig,
                        frames: Array.from({ length: activeRig.totalFrames }, () => ({})),
                      });
                      setActivePreset(null);
                    }}
                    className="font-mono text-[11px] text-desk-muted hover:text-desk-text inline-flex items-center gap-1"
                  >
                    <RotateCcw className="w-3 h-3" />
                    {t('puppetResetPose')}
                  </button>
                </div>

                <div className="grid grid-cols-3 gap-1">
                  {(
                    [
                      { id: 'humanoid', label: t('puppetTplHuman') },
                      { id: 'creature', label: t('puppetTplAnimal') },
                      { id: 'simple', label: t('puppetTplSimple') },
                    ] as const
                  ).map((tpl) => (
                    <button
                      key={tpl.id}
                      type="button"
                      onClick={() => void applyTemplate(tpl.id)}
                      className="py-1.5 rounded-lg border border-desk-border bg-desk-surface text-[11px] font-mono text-desk-muted hover:text-desk-text"
                    >
                      {tpl.label}
                    </button>
                  ))}
                </div>

                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={() => setToolMode((m) => (m === 'add-pin' ? 'drag' : 'add-pin'))}
                    className={`py-1.5 px-2 rounded-lg text-[11px] font-bold border flex items-center justify-center gap-1 ${
                      toolMode === 'add-pin'
                        ? 'bg-ink-vermilion text-white border-ink-vermilion'
                        : 'bg-desk-surface border-desk-border text-desk-text'
                    }`}
                  >
                    <Plus className="w-3.5 h-3.5" />
                    {t('puppetAddPin')}
                  </button>
                  <button
                    type="button"
                    disabled={!selectedPinId || activeRig.pins.length <= 2}
                    onClick={handleDeleteSelectedPin}
                    className="py-1.5 px-2 rounded-lg text-[11px] font-bold border border-desk-border bg-desk-surface text-ink-vermilion hover:border-ink-vermilion disabled:opacity-40 flex items-center justify-center gap-1"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    {t('puppetDeletePin')}
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setToolMode((m) => (m === 'erase-pocket' ? 'drag' : 'erase-pocket'));
                  }}
                  className={`w-full py-1.5 px-2.5 rounded-lg text-[11px] font-bold border flex items-center justify-center gap-1.5 transition-colors ${
                    toolMode === 'erase-pocket'
                      ? 'bg-ink-emerald text-white border-ink-emerald'
                      : 'bg-desk-surface border-desk-border text-desk-text hover:border-ink-emerald'
                  }`}
                >
                  <Wand2 className="w-3.5 h-3.5" />
                  {t('puppetErasePocket')}
                </button>

                {/* Drag Scope: Full Loop vs Single Frame */}
                <div className="pt-2 border-t border-desk-border space-y-1">
                  <span className="font-mono text-[11px] text-desk-muted block">
                    {t('puppetEditScope')}
                  </span>
                  <div className="grid grid-cols-2 gap-1">
                    <button
                      type="button"
                      onClick={() => setEditScope('all')}
                      className={`py-1 rounded-lg text-[11px] font-bold border ${
                        editScope === 'all'
                          ? 'bg-desk-panel border-ink-brass text-desk-text'
                          : 'bg-desk-surface border-desk-border text-desk-muted'
                      }`}
                    >
                      {t('puppetScopeAll')}
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditScope('single')}
                      className={`py-1 rounded-lg text-[11px] font-bold border ${
                        editScope === 'single'
                          ? 'bg-desk-panel border-ink-brass text-desk-text'
                          : 'bg-desk-surface border-desk-border text-desk-muted'
                      }`}
                    >
                      {t('puppetScopeSingle')}
                    </button>
                  </div>
                </div>
              </div>

              {/* Hand-Drawn Wobble + Mesh Lines + Loop Length */}
              <div className="rounded-2xl console-well border border-desk-border p-3 space-y-2.5">
                <div>
                  <div className="flex justify-between font-mono text-[11px] text-desk-muted mb-0.5">
                    <span>{t('puppetWobbleLabel')}</span>
                    <span className="text-desk-text font-bold">
                      {Math.round(activeRig.lineBoil * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={activeRig.lineBoil}
                    onChange={(e) =>
                      commitRig({ ...activeRig, lineBoil: Number(e.target.value) }, false)
                    }
                    className="studio-fader w-full"
                  />
                </div>

                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] text-desk-muted flex items-center gap-1.5">
                    <Grid className="w-3.5 h-3.5" />
                    {t('puppetGridToggle')}
                  </span>
                  <ToggleLeverSwitch checked={showMeshGrid} onChange={setShowMeshGrid} />
                </div>

                <div className="pt-1.5 border-t border-desk-border space-y-1">
                  <span className="font-mono text-[11px] text-desk-muted block">
                    {t('puppetLoopFrames')}
                  </span>
                  <div className="grid grid-cols-3 gap-1">
                    {[12, 24, 36].map((cnt) => (
                      <button
                        key={cnt}
                        type="button"
                        onClick={() => handleChangeLoopLength(cnt)}
                        className={`py-1 rounded-lg font-mono text-[11px] font-bold border ${
                          activeRig.totalFrames === cnt
                            ? 'bg-desk-panel border-ink-brass text-desk-text'
                            : 'bg-desk-surface border-desk-border text-desk-muted'
                        }`}
                      >
                        {cnt}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </aside>

      {/* UNIFIED PUPPET EXPORT MODAL (Opened by BOTH TopConsoleBar 'İndir' AND Bottom 'Kuklayı İndir'!) */}
      {puppetExportOpen && activeRig && (
        <div
          onClick={() => !exportingKind && setPuppetExportOpen(false)}
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div
            ref={exportDialogRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby="mesh-puppet-export-title"
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-2xl max-h-[calc(100dvh-1.5rem)] flex flex-col overflow-y-auto rounded-3xl bg-desk-surface border border-desk-border shadow-2xl"
          >
            <div className="px-5 py-4 border-b border-desk-border flex items-center justify-between shrink-0">
              <div>
                <h2 id="mesh-puppet-export-title" className="text-base font-extrabold text-desk-text">{t('puppetExportTitle')}</h2>
                <p className="font-mono text-[11px] text-desk-muted mt-0.5">
                  {localizeActorName(activeRig.name, locale)} · {activeRig.pins.length} · {activeRig.totalFrames} · {t('puppetExportSub')}
                </p>
              </div>
              <button
                type="button"
                aria-label={t('exportCloseAria')}
                disabled={Boolean(exportingKind)}
                onClick={() => setPuppetExportOpen(false)}
                className="min-w-[44px] min-h-[44px] p-2 rounded-xl inline-flex items-center justify-center console-well border border-desk-border text-desk-muted hover:text-desk-text disabled:opacity-40"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {exportingKind && (
              <div className="px-5 py-3 bg-desk-well/80 border-b border-desk-border space-y-2">
                <div className="flex items-center justify-between font-mono text-xs">
                  <span className="text-desk-text font-bold">{exportLabel || t('filmExportPreparing')}</span>
                  <span className="text-ink-brass font-bold">{exportPct}%</span>
                </div>
                <div className="h-2 rounded-full bg-black/40 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-ink-vermilion to-ink-brass transition-all duration-150"
                    style={{ width: `${exportPct}%` }}
                  />
                </div>
                <div className="flex justify-end">
                  <button
                    type="button"
                    onClick={handleCancelPuppetExport}
                    className="px-3 py-1 rounded-lg bg-desk-panel border border-desk-border hover:border-ink-vermilion font-mono text-[11px] font-bold text-ink-vermilion"
                  >
                    {t('filmExportCancel')}
                  </button>
                </div>
              </div>
            )}

            <div className="p-5 grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="p-4 rounded-2xl console-well border border-ink-vermilion/40 flex flex-col justify-between gap-3">
                <div className="space-y-1">
                  <div className="font-bold text-sm text-desk-text flex items-center gap-2">
                    <Film className="w-4 h-4 text-ink-vermilion" />
                    {t('puppetExportVideoTitle')}
                  </div>
                  <p className="text-[11px] text-desk-muted leading-snug">{t('puppetExportVideoDesc')}</p>
                </div>
                <KeycapButton
                  size="sm"
                  variant="vermilion"
                  className="w-full"
                  disabled={Boolean(exportingKind)}
                  onClick={() => void handleExportPuppetVideo()}
                >
                  <Download className="w-3.5 h-3.5" />
                  {t('puppetExportVideoBtn')}
                </KeycapButton>
              </div>

              <div className="p-4 rounded-2xl console-well border border-ink-brass/40 flex flex-col justify-between gap-3">
                <div className="space-y-1">
                  <div className="font-bold text-sm text-desk-text flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-ink-brass" />
                    {t('puppetExportGifTitle')}
                  </div>
                  <p className="text-[11px] text-desk-muted leading-snug">{t('puppetExportGifDesc')}</p>
                </div>
                <KeycapButton
                  size="sm"
                  variant="brass"
                  className="w-full"
                  disabled={Boolean(exportingKind)}
                  onClick={() => void handleExportPuppetGif()}
                >
                  <Download className="w-3.5 h-3.5" />
                  {t('puppetExportGifBtn')}
                </KeycapButton>
              </div>

              <div className="p-4 rounded-2xl console-well border border-desk-border flex flex-col justify-between gap-3">
                <div className="space-y-1">
                  <div className="font-bold text-sm text-desk-text flex items-center gap-2">
                    <ImageIcon className="w-4 h-4 text-ink-emerald" />
                    {t('puppetExportPngTitle')}
                  </div>
                  <p className="text-[11px] text-desk-muted leading-snug">{t('puppetExportPngDesc')}</p>
                </div>
                <button
                  type="button"
                  disabled={Boolean(exportingKind)}
                  onClick={() => void handleDownloadPuppetPng()}
                  className="w-full py-2 px-3 rounded-xl bg-desk-panel border border-desk-border hover:border-ink-emerald text-xs font-bold text-desk-text inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
                >
                  <Download className="w-3.5 h-3.5" />
                  {t('puppetExportPngBtn')}
                </button>
              </div>

              <div className="p-4 rounded-2xl console-well border border-desk-border flex flex-col justify-between gap-3">
                <div className="space-y-1">
                  <div className="font-bold text-sm text-desk-text flex items-center gap-2">
                    <Layers className="w-4 h-4 text-ink-brass" />
                    {t('puppetExportDrawTitle')}
                  </div>
                  <p className="text-[11px] text-desk-muted leading-snug">{t('puppetExportDrawDesc')}</p>
                </div>
                <button
                  type="button"
                  disabled={Boolean(exportingKind)}
                  onClick={() => void handleSendToDraw()}
                  className="w-full py-2 px-3 rounded-xl bg-desk-panel border border-desk-border hover:border-ink-brass text-xs font-bold text-desk-text inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
                >
                  <Layers className="w-3.5 h-3.5" />
                  {t('puppetExportDrawBtn')}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {modalInitialRig && masterModalOpen && (
        <ModalErrorBoundary
          moduleKey="CharacterMasterModal"
          locale={locale}
          onClose={() => setMasterModalOpen(false)}
        >
          <Suspense fallback={null}>
            <CharacterMasterModal
              open={masterModalOpen}
              initialRig={modalInitialRig}
              onClose={() => setMasterModalOpen(false)}
              onSave={(saved) =>
                persistMasterRigToProject(saved)
                  .then((persisted) => {
                    setModalInitialRig(persisted);
                    setMasterModalOpen(false);
                    if (puppetMasterCacheRef.current) {
                      puppetMasterCacheRef.current.syncRig(persisted);
                    }
                    const vc = countRigViews(persisted);
                    notify(
                      tf('puppetAnglesSavedToast', {
                        name: localizeActorName(persisted.name, locale),
                        count: vc,
                      }),
                      'ok'
                    );
                  })
                  .catch((err) => {
                    const key: TranslationKey =
                      err instanceof StorageQuotaError
                        ? 'storageQuotaExceededDesc'
                        : 'puppetErrReadImage';
                    notify(t(key), 'error');
                  })
              }
            />
          </Suspense>
        </ModalErrorBoundary>
      )}
    </div>
  );
}

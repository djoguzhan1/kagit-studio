import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Box,
  ChevronDown,
  ChevronUp,
  Cpu,
  Eye,
  Layers,
  Moon,
  Palette,
  Pin,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Sun,
  Trash2,
  Upload,
} from 'lucide-react';
import { useStudioStore } from '../../store/useStudioStore';
import { useT } from '../../i18n/translations';
import { safeReleasePointerCapture, safeSetPointerCapture } from '../../utils/pointerCapture';
import { KeycapButton } from '../ui/KeycapButton';
import { soundEngine } from '../../engine/soundEngine';
import {
  GPU_BUDGET_CAP_TL,
  GPU_BUDGET_WARN_TL,
  getRigBudgetStatus,
  pollRigJobUntilReady,
  submitRigJob,
} from '../../engine/cel3d/rig3dApiClient';
import type {
  RenderPassToggles,
  RuntimeBudgetTelemetry,
  ThreeCharacter3DRuntime,
} from '../../engine/cel3d/three3dRigRuntime';
import type {
  ModelMeta3D,
  RigDrawingInput,
  RigEyeMouthHint,
  RigGuidedAssistHintsV2,
  RigGuidedViewHint,
  RigLayerOrderPair,
  RigMaterialShadowOverride,
  RigPartPinHint,
  SynthesisTier,
} from '../../types/rig3d';
import {
  buildFacialSpeechTimelineFromText,
  CANONICAL_ALL_MORPH_NAMES,
  CARTOON_EMOTION_IDS,
  evaluateFacialActing3DFrame,
  type CanonicalAllMorphName,
  type CartoonEmotionId,
} from '../../engine/cel3d/facialActing3dEngine';
import type { GpuBudgetStatus, RigStatusResponse } from '../../types/rig-pipeline';

export interface Character3DStudioProps {}

export type StageTheme = 'paper' | 'carbon';

const YAW_SNAP_PRESETS = [0, 45, 90, 180, 270, 360] as const;
const GUIDED_VIEW_ANGLES = [90, 180, 270] as const;

const PART_PIN_LABEL_OPTIONS = [
  { id: 'head', key: 'rig3dAssistPartHead' },
  { id: 'hat_or_horns', key: 'rig3dAssistPartHat' },
  { id: 'torso_core', key: 'rig3dAssistPartTorso' },
  { id: 'coat_tail_L', key: 'rig3dAssistPartCoatL' },
  { id: 'coat_tail_R', key: 'rig3dAssistPartCoatR' },
  { id: 'cape_back', key: 'rig3dAssistPartCape' },
  { id: 'hand_L', key: 'rig3dAssistPartHandL' },
  { id: 'hand_R', key: 'rig3dAssistPartHandR' },
  { id: 'held_prop_1', key: 'rig3dAssistPartProp' },
  { id: 'leg_L', key: 'rig3dAssistPartLegL' },
  { id: 'leg_R', key: 'rig3dAssistPartLegR' },
  { id: 'hair_lock_1', key: 'rig3dAssistPartHair' },
] as const;

const MATERIAL_PRESET_OPTIONS = [
  { id: '', key: 'rig3dAssistMatPresetDefault' },
  { id: 'warm_skin', key: 'rig3dAssistMatPresetWarmSkin' },
  { id: 'cool_white', key: 'rig3dAssistMatPresetCoolWhite' },
  { id: 'dark_cloth', key: 'rig3dAssistMatPresetDarkCloth' },
  { id: 'matte_paper', key: 'rig3dAssistMatPresetMattePaper' },
  { id: 'gloss_trim', key: 'rig3dAssistMatPresetGlossTrim' },
] as const;

function readImageFileAsDrawingInput(file: File): Promise<RigDrawingInput | null> {
  return new Promise((resolve) => {
    if (typeof FileReader === 'undefined') {
      resolve(null);
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => resolve(null);
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : '';
      if (!dataUrl.startsWith('data:image/')) {
        resolve(null);
        return;
      }
      if (typeof Image !== 'undefined') {
        const img = new Image();
        img.onload = () => {
          resolve({
            dataUrl,
            width: img.naturalWidth || 512,
            height: img.naturalHeight || 512,
            hasAlpha: true,
            styleHint: 'disney-cel',
          });
        };
        img.onerror = () => {
          resolve({
            dataUrl,
            width: 512,
            height: 512,
            hasAlpha: true,
            styleHint: 'disney-cel',
          });
        };
        img.src = dataUrl;
      } else {
        resolve({
          dataUrl,
          width: 512,
          height: 512,
          hasAlpha: true,
          styleHint: 'disney-cel',
        });
      }
    };
    reader.readAsDataURL(file);
  });
}

const FACS_MORPH_OPTIONS = CANONICAL_ALL_MORPH_NAMES;
type FacsMorphName = CanonicalAllMorphName;

const EMOTION_LABEL_KEYS: Record<
  CartoonEmotionId,
  | 'rig3dEmotionNeutral'
  | 'rig3dEmotionHappy'
  | 'rig3dEmotionAngry'
  | 'rig3dEmotionSurprised'
  | 'rig3dEmotionSad'
  | 'rig3dEmotionSkeptical'
  | 'rig3dEmotionSneaky'
  | 'rig3dEmotionPanicked'
> = {
  neutral: 'rig3dEmotionNeutral',
  happy: 'rig3dEmotionHappy',
  angry: 'rig3dEmotionAngry',
  surprised: 'rig3dEmotionSurprised',
  sad: 'rig3dEmotionSad',
  skeptical: 'rig3dEmotionSkeptical',
  sneaky: 'rig3dEmotionSneaky',
  panicked: 'rig3dEmotionPanicked',
};

function createZeroAllMorphWeights(): Record<FacsMorphName, number> {
  const out = {} as Record<FacsMorphName, number>;
  for (const name of FACS_MORPH_OPTIONS) {
    out[name] = 0;
  }
  return out;
}

const DEFAULT_TELEMETRY: RuntimeBudgetTelemetry = {
  drawCalls: 0,
  maxDrawCalls: 15,
  vramMb: 0,
  maxVramMb: 84,
  withinBudget: true,
  activeTier: 'fast_draft',
  vertexCount: 0,
  boneCount: 0,
  morphTargetCount: 18,
  isHeadless: false,
};

// 1x1 transparent PNG fallback when running in headless/JSDOM without 2D canvas
const FALLBACK_DRAWING_PNG_DATA_URL =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

function buildClientDrawingPayload(): RigDrawingInput {
  if (typeof document !== 'undefined') {
    try {
      const canvas = document.createElement('canvas');
      canvas.width = 512;
      canvas.height = 512;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, 512, 512);
        ctx.fillStyle = '#f2efe9';
        ctx.strokeStyle = '#111116';
        ctx.lineWidth = 6;
        // Minimal clean A-pose silhouette for zero-template pipeline dispatch
        ctx.beginPath();
        ctx.arc(256, 118, 44, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.beginPath();
        ctx.roundRect(216, 170, 80, 130, 22);
        ctx.fill();
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(216, 190);
        ctx.lineTo(138, 260);
        ctx.moveTo(296, 190);
        ctx.lineTo(374, 260);
        ctx.moveTo(234, 300);
        ctx.lineTo(222, 430);
        ctx.moveTo(278, 300);
        ctx.lineTo(290, 430);
        ctx.stroke();

        const dataUrl = canvas.toDataURL('image/png');
        canvas.width = 0;
        canvas.height = 0;
        if (dataUrl.startsWith('data:image/')) {
          return {
            dataUrl,
            width: 512,
            height: 512,
            hasAlpha: true,
            styleHint: 'disney-cel',
          };
        }
      }
      canvas.width = 0;
      canvas.height = 0;
    } catch {
      // Fallback for non-canvas test environments
    }
  }
  return {
    dataUrl: FALLBACK_DRAWING_PNG_DATA_URL,
    width: 512,
    height: 512,
    hasAlpha: true,
    styleHint: 'disney-cel',
  };
}

export default function Character3DStudio(_props: Character3DStudioProps = {}) {
  const t = useT();
  const notify = useStudioStore((st) => st.notify);

  const stageContainerRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const runtimeRef = useRef<ThreeCharacter3DRuntime | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const lastFrameTsRef = useRef<number | null>(null);
  const fpsAccRef = useRef<{ frames: number; elapsedMs: number }>({ frames: 0, elapsedMs: 0 });
  const activeObjectUrlRef = useRef<string | null>(null);
  const jobAbortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);

  const dragOrbitRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    startYaw: number;
    startPitch: number;
  } | null>(null);

  const [stageTheme, setStageTheme] = useState<StageTheme>('paper');
  const [selectedTier, setSelectedTier] = useState<SynthesisTier>('fast_draft');
  const [yawDeg, setYawDeg] = useState(0);
  const [pitchDeg, setPitchDeg] = useState(10);
  const [distance, setDistance] = useState(3.0);
  const orbitRef = useRef({ yawDeg: 0, pitchDeg: 10, distance: 3.0 });
  orbitRef.current = { yawDeg, pitchDeg, distance };

  // Optional 10-15 s RigGuidedAssistHintsV2 drawer state (1-click zero-touch remains default)
  const [assistDrawerOpen, setAssistDrawerOpen] = useState(false);
  const [assistEnabled, setAssistEnabled] = useState(false);
  const [customDrawing, setCustomDrawing] = useState<RigDrawingInput | null>(null);
  const [partPins, setPartPins] = useState<RigPartPinHint[]>([]);
  const [pinLabelDraft, setPinLabelDraft] = useState<string>('head');
  const [pinXDraft, setPinXDraft] = useState<number>(0.5);
  const [pinYDraft, setPinYDraft] = useState<number>(0.25);
  const [layerOrderPairs, setLayerOrderPairs] = useState<RigLayerOrderPair[]>([]);
  const [layerFrontDraft, setLayerFrontDraft] = useState<string>('held_prop_1');
  const [layerBackDraft, setLayerBackDraft] = useState<string>('torso_core');
  const [backMode, setBackMode] = useState<'mirror_front' | 'palette' | 'view_180'>('mirror_front');
  const [backPrimaryHex, setBackPrimaryHex] = useState<string>('#2A2A2B');
  const [backAccentHex, setBackAccentHex] = useState<string>('#C6A46A');
  const [backStyleNote, setBackStyleNote] = useState<string>('');
  const [matPreset, setMatPreset] = useState<string>('');
  const [matWarmth, setMatWarmth] = useState<number>(0.75);
  const [matDepth, setMatDepth] = useState<number>(0.45);
  const [matTerminator, setMatTerminator] = useState<number>(0.04);
  const [guidedViews, setGuidedViews] = useState<Partial<Record<90 | 180 | 270, RigGuidedViewHint>>>({});
  const [eyeMouthHint, setEyeMouthHint] = useState<RigEyeMouthHint>({
    facePresent: true,
    hasFangs: false,
    buccalPocketDesired: true,
    pupilAspectRatio: 1.0,
  });

  const [passToggles, setPassToggles] = useState<RenderPassToggles>({
    cel: true,
    invertedHull: true,
    sobel: true,
  });
  const [strokeWidthPx, setStrokeWidthPx] = useState(1.8);

  const [jawOpen, setJawOpen] = useState(0);
  const [selectedFacs, setSelectedFacs] = useState<FacsMorphName>('psd_elbow_l_flex');
  const [morphWeights, setMorphWeights] = useState<Record<FacsMorphName, number>>(() =>
    createZeroAllMorphWeights()
  );
  const [activeEmotion, setActiveEmotion] = useState<CartoonEmotionId>('neutral');
  const [speechText, setSpeechText] = useState<string>(() => t('rig3dSpeechDefaultLine'));
  const [speechPlaying, setSpeechPlaying] = useState(false);
  const speechRafRef = useRef<number | null>(null);
  const [ikArmReach, setIkArmReach] = useState(0);
  const [squashSy, setSquashSy] = useState(1.0);

  const [telemetry, setTelemetry] = useState<RuntimeBudgetTelemetry>(DEFAULT_TELEMETRY);
  const [fps, setFps] = useState(60);
  const [activeMeta, setActiveMeta] = useState<ModelMeta3D | null>(null);

  const [jobPhase, setJobPhase] = useState<
    'idle' | 'submitting' | 'polling' | 'completed' | 'fallback'
  >('idle');
  const [jobProgress, setJobProgress] = useState(0);
  const [budgetInfo, setBudgetInfo] = useState<Partial<GpuBudgetStatus>>({
    spentTry: 0,
    warningLimitTry: GPU_BUDGET_WARN_TL,
    hardCapLimitTry: GPU_BUDGET_CAP_TL,
    warning: false,
    hardCapped: false,
  });
  const [budgetWarningActive, setBudgetWarningActive] = useState(false);
  const [budgetFallbackActive, setBudgetFallbackActive] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);

  const revokeActiveObjectUrl = useCallback(() => {
    if (activeObjectUrlRef.current) {
      try {
        URL.revokeObjectURL(activeObjectUrlRef.current);
      } catch {
        // Ignore revoke errors
      }
      activeObjectUrlRef.current = null;
    }
  }, []);

  const syncTelemetrySnapshot = useCallback((runtime: ThreeCharacter3DRuntime | null) => {
    if (!runtime || !mountedRef.current) return;
    setTelemetry(runtime.getTelemetry());
  }, []);

  const persistCharacter3dModel = useCallback(
    (
      glbUrl: string,
      tier: SynthesisTier,
      meta?: ModelMeta3D | null,
      metaUrl?: string
    ) => {
      const st = useStudioStore.getState();
      const activeProj = st.projects.find((p) => p.id === st.activeProjectId);
      const existing = activeProj?.character3dModels?.[0];
      const now = new Date().toISOString();
      st.upsertCharacter3dModel({
        id: existing?.id ?? 'rig3d-primary',
        name: existing?.name ?? 'Character 3D',
        glbUrl,
        ...(metaUrl ? { metaUrl } : existing?.metaUrl ? { metaUrl: existing.metaUrl } : {}),
        ...(meta ? { meta } : {}),
        activeTier: tier,
        createdAt: existing?.createdAt ?? now,
        updatedAt: now,
      });
    },
    []
  );

  const applyRuntimeControls = useCallback(
    (
      runtime: ThreeCharacter3DRuntime,
      opts: {
        yaw?: number;
        pitch?: number;
        dist?: number;
        toggles?: RenderPassToggles;
        stroke?: number;
      } = {}
    ) => {
      runtime.setCameraOrbit(opts.yaw ?? yawDeg, opts.pitch ?? pitchDeg, opts.dist ?? distance);
      runtime.setRenderPassToggles(opts.toggles ?? passToggles);
      runtime.setInvertedHullUniforms({
        uOutlineWidthPx: opts.stroke ?? strokeWidthPx,
        strokeWidthPx: opts.stroke ?? strokeWidthPx,
      });
    },
    [distance, passToggles, pitchDeg, strokeWidthPx, yawDeg]
  );

  const loadProceduralFallbackModel = useCallback(
    async (tier: SynthesisTier, runtimeOverride?: ThreeCharacter3DRuntime | null) => {
      const runtime = runtimeOverride ?? runtimeRef.current;
      if (!runtime || !mountedRef.current) return false;
      const { buildProceduralCharacterGlbDataUrl } = await import(
        '../../engine/cel3d/proceduralTestGlb'
      );
      if (!mountedRef.current) return false;
      revokeActiveObjectUrl();
      const { glbUrl, meta } = buildProceduralCharacterGlbDataUrl({ tier });
      const res = await runtime.hotSwapGlb(glbUrl, tier, meta);
      if (!mountedRef.current) return false;
      if (res.success) {
        setActiveMeta(meta);
        setModelError(null);
        runtime.setAnimation('Idle', true);
        runtime.renderFrame(0);
        syncTelemetrySnapshot(runtime);
        return true;
      }
      setModelError(res.error ?? null);
      return false;
    },
    [revokeActiveObjectUrl, syncTelemetrySnapshot]
  );

  // Lazy-load ThreeCharacter3DRuntime + procedural sample on mount; dispose everything on unmount
  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    let resizeObserver: ResizeObserver | null = null;
    const budgetAbort = new AbortController();

    const bootRuntime = async () => {
      const container = stageContainerRef.current;
      if (!container) return;

      const { ThreeCharacter3DRuntime: RuntimeCtor } = await import(
        '../../engine/cel3d/three3dRigRuntime'
      );
      if (cancelled || !mountedRef.current) return;

      const rect = container.getBoundingClientRect();
      const initW = rect.width >= 64 ? Math.round(rect.width) : 720;
      const initH = rect.height >= 64 ? Math.round(rect.height) : 480;

      const runtime = new RuntimeCtor({
        viewportWidth: initW,
        viewportHeight: initH,
      });

      if (cancelled || !mountedRef.current) {
        runtime.dispose();
        return;
      }

      await runtime.mount(container);
      if (cancelled || !mountedRef.current) {
        runtime.dispose();
        return;
      }

      runtimeRef.current = runtime;
      applyRuntimeControls(runtime, {
        yaw: 0,
        pitch: 10,
        dist: 3.0,
        toggles: { cel: true, invertedHull: true, sobel: true },
        stroke: 1.8,
      });

      const st = useStudioStore.getState();
      const activeProj = st.projects.find((p) => p.id === st.activeProjectId);
      const storedModel = activeProj?.character3dModels?.[0];
      let loadedStoredModel = false;
      if (storedModel?.glbUrl) {
        const swapRes = await runtime.hotSwapGlb(
          storedModel.glbUrl,
          storedModel.activeTier ?? 'fast_draft',
          storedModel.meta
        );
        if (cancelled || !mountedRef.current) return;
        if (swapRes.success) {
          loadedStoredModel = true;
          setSelectedTier(storedModel.activeTier ?? 'fast_draft');
          setActiveMeta(storedModel.meta ?? null);
          setModelError(null);
          runtime.setAnimation('Idle', true);
          runtime.renderFrame(0);
          syncTelemetrySnapshot(runtime);
        }
      }
      if (!loadedStoredModel) {
        await loadProceduralFallbackModel('fast_draft', runtime);
      }
      if (cancelled || !mountedRef.current) return;

      if (typeof ResizeObserver !== 'undefined') {
        resizeObserver = new ResizeObserver((entries) => {
          const entry = entries[0];
          const rt = runtimeRef.current;
          if (!entry || !rt) return;
          const nextW = Math.max(64, Math.round(entry.contentRect.width));
          const nextH = Math.max(64, Math.round(entry.contentRect.height));
          rt.resize(nextW, nextH);
        });
        resizeObserver.observe(container);
      }

      const tick = (now: number) => {
        if (cancelled || !mountedRef.current) return;
        const rt = runtimeRef.current;
        if (rt) {
          const prev = lastFrameTsRef.current ?? now;
          const elapsedMs = Math.max(0, now - prev);
          lastFrameTsRef.current = now;
          const dtSec = Math.min(0.1, Math.max(0.001, elapsedMs / 1000));
          rt.renderFrame(dtSec);

          fpsAccRef.current.frames += 1;
          fpsAccRef.current.elapsedMs += elapsedMs;
          if (fpsAccRef.current.elapsedMs >= 450) {
            const avgFps = Math.max(
              1,
              Math.min(
                144,
                Math.round((fpsAccRef.current.frames * 1000) / fpsAccRef.current.elapsedMs)
              )
            );
            setFps(avgFps);
            setTelemetry(rt.getTelemetry());
            fpsAccRef.current.frames = 0;
            fpsAccRef.current.elapsedMs = 0;
          }
        }
        rafIdRef.current = requestAnimationFrame(tick);
      };

      if (typeof requestAnimationFrame === 'function') {
        rafIdRef.current = requestAnimationFrame(tick);
      }
    };

    const loadInitialBudget = async () => {
      const res = await getRigBudgetStatus({ signal: budgetAbort.signal });
      if (cancelled || !mountedRef.current) return;
      if (res.ok) {
        setBudgetInfo(res.budget);
        if (res.warning) setBudgetWarningActive(true);
        if (res.fallbackRequired || !res.canDispatch) {
          setBudgetFallbackActive(true);
        }
      }
    };

    void bootRuntime();
    void loadInitialBudget();

    return () => {
      cancelled = true;
      mountedRef.current = false;
      budgetAbort.abort();
      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
      if (resizeObserver) {
        resizeObserver.disconnect();
        resizeObserver = null;
      }
      if (jobAbortRef.current) {
        jobAbortRef.current.abort();
        jobAbortRef.current = null;
      }
      revokeActiveObjectUrl();
      if (runtimeRef.current) {
        runtimeRef.current.dispose();
        runtimeRef.current = null;
      }
    };
    // Run once on mount; runtime controls update imperatively via handlers
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const container = stageContainerRef.current;
    if (!container) return;
    const onStageWheel = (e: WheelEvent) => {
      e.preventDefault();
      const { yawDeg: curYaw, pitchDeg: curPitch, distance: curDist } = orbitRef.current;
      const nextDist = Math.max(
        1.6,
        Math.min(5.5, Number((curDist + (e.deltaY > 0 ? 0.2 : -0.2)).toFixed(2)))
      );
      orbitRef.current.distance = nextDist;
      setDistance(nextDist);
      const rt = runtimeRef.current;
      if (rt) {
        rt.setCameraOrbit(curYaw, curPitch, nextDist);
        rt.renderFrame(0);
      }
    };
    container.addEventListener('wheel', onStageWheel, { passive: false });
    return () => {
      container.removeEventListener('wheel', onStageWheel);
    };
  }, []);

  const handleLoadSample = async () => {
    jobAbortRef.current?.abort();
    jobAbortRef.current = null;
    soundEngine.click(1.05);
    setBudgetFallbackActive(false);
    setJobPhase('idle');
    setJobProgress(0);
    await loadProceduralFallbackModel(selectedTier);
  };

  const handleGlbUpload = async (file: File | null | undefined) => {
    if (!file) return;
    jobAbortRef.current?.abort();
    jobAbortRef.current = null;
    setJobPhase('idle');
    setJobProgress(0);
    const runtime = runtimeRef.current;
    if (!runtime) return;

    revokeActiveObjectUrl();
    const objectUrl = URL.createObjectURL(file);
    activeObjectUrlRef.current = objectUrl;

    const swapRes = await runtime.hotSwapGlb(objectUrl, selectedTier);
    if (!mountedRef.current) {
      revokeActiveObjectUrl();
      return;
    }

    if (swapRes.success) {
      setModelError(null);
      setActiveMeta(null);
      setJobPhase('completed');
      setJobProgress(100);
      runtime.setAnimation('Idle', true);
      runtime.renderFrame(0);
      syncTelemetrySnapshot(runtime);
      notify(t('rig3dJobCompleted'), 'ok');
    } else {
      revokeActiveObjectUrl();
      setModelError(swapRes.error ?? 'GLB load failed');
      await loadProceduralFallbackModel(selectedTier, runtime);
    }
  };

  const buildAssistHintsPayload = useCallback((): RigGuidedAssistHintsV2 | undefined => {
    const viewList = GUIDED_VIEW_ANGLES.map((ang) => guidedViews[ang]).filter(
      (v): v is RigGuidedViewHint => Boolean(v)
    );
    const hasBackOverride =
      backMode !== 'mirror_front' || backStyleNote.trim().length > 0;
    const hasMatOverride = matPreset.trim().length > 0;
    const hasAnyHint =
      assistEnabled ||
      partPins.length > 0 ||
      layerOrderPairs.length > 0 ||
      hasBackOverride ||
      hasMatOverride ||
      viewList.length > 0;

    if (!hasAnyHint) {
      return undefined;
    }

    const materialShadowOverride: RigMaterialShadowOverride | undefined = hasMatOverride
      ? {
          preset: matPreset,
          shadowWarmthShift: matWarmth,
          shadowDepth: matDepth,
          terminatorBias: matTerminator,
        }
      : undefined;

    return {
      assistMode: 'guided_15s',
      ...(partPins.length > 0 ? { partPins: partPins.slice(0, 32) } : {}),
      ...(layerOrderPairs.length > 0 ? { layerOrderPairs } : {}),
      ...(hasBackOverride
        ? {
            backPaletteOrView: {
              mode: backMode,
              primaryHex: backPrimaryHex,
              accentHex: backAccentHex,
              ...(backStyleNote.trim() ? { styleNote: backStyleNote.trim() } : {}),
              ...(guidedViews[180]?.dataUrl ? { dataUrl: guidedViews[180].dataUrl } : {}),
            },
          }
        : {}),
      ...(materialShadowOverride ? { materialShadowOverride } : {}),
      ...(viewList.length > 0 ? { guidedViews: viewList } : {}),
      eyeMouthHint,
    };
  }, [
    assistEnabled,
    backAccentHex,
    backMode,
    backPrimaryHex,
    backStyleNote,
    eyeMouthHint,
    guidedViews,
    layerOrderPairs,
    matDepth,
    matPreset,
    matTerminator,
    matWarmth,
    partPins,
  ]);

  const handleResetAssistHints = () => {
    setAssistEnabled(false);
    setCustomDrawing(null);
    setPartPins([]);
    setLayerOrderPairs([]);
    setBackMode('mirror_front');
    setBackPrimaryHex('#2A2A2B');
    setBackAccentHex('#C6A46A');
    setBackStyleNote('');
    setMatPreset('');
    setMatWarmth(0.75);
    setMatDepth(0.45);
    setMatTerminator(0.04);
    setGuidedViews({});
    setEyeMouthHint({
      facePresent: true,
      hasFangs: false,
      buccalPocketDesired: true,
      pupilAspectRatio: 1.0,
    });
  };

  const handleAddPartPin = () => {
    if (partPins.length >= 32) return;
    setAssistEnabled(true);
    setPartPins((prev) => [
      ...prev.slice(0, 31),
      {
        id: `pin_${prev.length + 1}_${Date.now().toString(36)}`,
        label: pinLabelDraft,
        xNorm: Math.max(0, Math.min(1, Number(pinXDraft.toFixed(2)))),
        yNorm: Math.max(0, Math.min(1, Number(pinYDraft.toFixed(2)))),
      },
    ]);
  };

  const handleAddLayerOrderPair = () => {
    if (!layerFrontDraft || !layerBackDraft || layerFrontDraft === layerBackDraft) return;
    setAssistEnabled(true);
    setLayerOrderPairs((prev) => [...prev, { front: layerFrontDraft, back: layerBackDraft }]);
  };

  const handleGuidedViewFile = async (angleDeg: 90 | 180 | 270, file: File | null | undefined) => {
    if (!file) return;
    const parsed = await readImageFileAsDrawingInput(file);
    if (!parsed || !mountedRef.current) return;
    setAssistEnabled(true);
    setGuidedViews((prev) => ({
      ...prev,
      [angleDeg]: {
        angleDeg,
        dataUrl: parsed.dataUrl,
        width: parsed.width,
        height: parsed.height,
      },
    }));
  };

  const handleCustomDrawingFile = async (file: File | null | undefined) => {
    if (!file) return;
    const parsed = await readImageFileAsDrawingInput(file);
    if (!parsed || !mountedRef.current) return;
    setCustomDrawing(parsed);
  };

  const handleSubmitJob = async () => {
    soundEngine.click(1.1);
    const runtime = runtimeRef.current;

    if (jobAbortRef.current) {
      jobAbortRef.current.abort();
    }
    const controller = new AbortController();
    jobAbortRef.current = controller;

    setModelError(null);
    setBudgetFallbackActive(false);
    setJobPhase('submitting');
    setJobProgress(12);

    const drawing = customDrawing ?? buildClientDrawingPayload();
    const assistHints = buildAssistHintsPayload();
    const submitRes = await submitRigJob({
      synthesisTier: selectedTier,
      zeroTemplate: true,
      enforceQuadDeform: true,
      minCleftSeparationMm: 3.2,
      drawing,
      ...(assistHints
        ? {
            assistMode: 'guided_15s',
            assistHints,
            ...(assistHints.partPins ? { partPins: assistHints.partPins } : {}),
            ...(assistHints.layerOrderPairs ? { layerOrderPairs: assistHints.layerOrderPairs } : {}),
            ...(assistHints.backPaletteOrView !== undefined
              ? { backPaletteOrView: assistHints.backPaletteOrView }
              : {}),
            ...(assistHints.materialShadowOverride
              ? { materialShadowOverride: assistHints.materialShadowOverride }
              : {}),
            ...(assistHints.guidedViews ? { guidedViews: assistHints.guidedViews } : {}),
            ...(assistHints.eyeMouthHint ? { eyeMouthHint: assistHints.eyeMouthHint } : {}),
          }
        : { assistMode: 'zero_touch' }),
      signal: controller.signal,
    });

    if (!mountedRef.current || controller.signal.aborted) return;

    if (submitRes.budgetStatus) {
      setBudgetInfo((prev) => ({ ...prev, ...submitRes.budgetStatus }));
    }
    if (submitRes.budgetWarning) {
      setBudgetWarningActive(true);
      notify(t('rig3dBudgetWarnToast'), 'info');
    }

    if (!submitRes.ok) {
      if (submitRes.fallbackRequired) {
        setBudgetFallbackActive(true);
        setJobPhase('fallback');
        setJobProgress(100);
        notify(t('rig3dBudgetFallbackNotice'), 'info');
        await loadProceduralFallbackModel(selectedTier, runtime);
      } else {
        setJobPhase('idle');
        setJobProgress(0);
        setModelError(submitRes.message);
      }
      return;
    }

    setJobPhase('polling');
    setJobProgress(28);

    const applyJobStatusBudget = (status: RigStatusResponse) => {
      if (!mountedRef.current) return;
      if (status.budgetStatus) {
        setBudgetInfo(status.budgetStatus);
        if (
          status.budgetStatus.warning ||
          (typeof status.budgetStatus.spentTry === 'number' &&
            status.budgetStatus.spentTry >= GPU_BUDGET_WARN_TL)
        ) {
          setBudgetWarningActive(true);
        }
      }
      const pct = Math.max(15, Math.min(96, Math.round(status.progressPercent ?? status.progress ?? 35)));
      setJobProgress(pct);
    };

    const pollRes = await pollRigJobUntilReady(submitRes.jobId, {
      signal: controller.signal,
      intervalMs: 1000,
      timeoutMs: 150_000,
      onProgress: applyJobStatusBudget,
      onTierUpgrade: async (status) => {
        if (!mountedRef.current || !runtime) return;
        const progressiveUrl = status.artifacts?.heroGlbUrl || status.artifacts?.draftGlbUrl;
        if (progressiveUrl) {
          const res = await runtime.hotSwapGlb(
            progressiveUrl,
            status.tier,
            status.modelMeta ?? undefined
          );
          if (res.success && mountedRef.current) {
            setActiveMeta(status.modelMeta ?? null);
            syncTelemetrySnapshot(runtime);
            persistCharacter3dModel(
              progressiveUrl,
              status.tier,
              status.modelMeta
            );
          }
        }
      },
    });

    if (!mountedRef.current || controller.signal.aborted) return;

    if (pollRes.budgetWarning) {
      setBudgetWarningActive(true);
    }

    if (!pollRes.ok) {
      if (pollRes.code === 'ABORTED') return;
      setBudgetFallbackActive(true);
      setJobPhase('fallback');
      setJobProgress(100);
      notify(t('rig3dBudgetFallbackNotice'), 'info');
      await loadProceduralFallbackModel(selectedTier, runtime);
      return;
    }

    const finalJob = pollRes.job;
    if (finalJob.budgetStatus) {
      setBudgetInfo(finalJob.budgetStatus);
    }
    const finalGlbUrl = finalJob.artifacts?.heroGlbUrl || finalJob.artifacts?.draftGlbUrl;
    let swapFailureReason: string | null = null;
    if (finalGlbUrl && runtime) {
      const swapRes = await runtime.hotSwapGlb(
        finalGlbUrl,
        finalJob.tier,
        finalJob.modelMeta ?? undefined
      );
      if (swapRes.success && mountedRef.current) {
        revokeActiveObjectUrl();
        setActiveMeta(finalJob.modelMeta ?? null);
        setJobPhase('completed');
        setJobProgress(100);
        runtime.renderFrame(0);
        syncTelemetrySnapshot(runtime);
        persistCharacter3dModel(
          finalGlbUrl,
          finalJob.tier,
          finalJob.modelMeta
        );
        notify(t('rig3dJobCompleted'), 'ok');
        return;
      }
      swapFailureReason = swapRes.error ?? null;
    }

    if (mountedRef.current) {
      const errorMsg = !finalGlbUrl
        ? 'Completed rig job did not return a GLB artifact URL. Loaded procedural fallback.'
        : swapFailureReason
          ? `Failed to load generated GLB (${swapFailureReason}). Loaded procedural fallback.`
          : 'Failed to load generated GLB. Loaded procedural fallback.';
      setModelError(errorMsg);
      setBudgetFallbackActive(true);
      setJobPhase('fallback');
      notify(t('rig3dBudgetFallbackNotice'), 'info');
    }
    await loadProceduralFallbackModel(finalJob.tier ?? selectedTier, runtime);
  };

  const updateYaw = useCallback(
    (nextYaw: number) => {
      const clamped = Math.max(0, Math.min(360, Math.round(nextYaw)));
      setYawDeg(clamped);
      const rt = runtimeRef.current;
      if (rt) {
        rt.setCameraOrbit(clamped, pitchDeg, distance);
        rt.renderFrame(0);
      }
    },
    [distance, pitchDeg]
  );

  const updatePitch = useCallback(
    (nextPitch: number) => {
      const clamped = Math.max(-60, Math.min(60, Math.round(nextPitch)));
      setPitchDeg(clamped);
      const rt = runtimeRef.current;
      if (rt) {
        rt.setCameraOrbit(yawDeg, clamped, distance);
        rt.renderFrame(0);
      }
    },
    [distance, yawDeg]
  );

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    safeSetPointerCapture(e.currentTarget, e.pointerId);
    dragOrbitRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startYaw: yawDeg,
      startPitch: pitchDeg,
    };
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragOrbitRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;
    const rawYaw = drag.startYaw + dx * 0.65;
    const wrappedYaw = ((rawYaw % 360) + 360) % 360;
    const nextPitch = Math.max(-60, Math.min(60, Math.round(drag.startPitch + dy * 0.35)));
    const nextYawInt = Math.round(wrappedYaw);
    setYawDeg(nextYawInt);
    setPitchDeg(nextPitch);
    const rt = runtimeRef.current;
    if (rt) {
      rt.setCameraOrbit(nextYawInt, nextPitch, distance);
      rt.renderFrame(0);
    }
  };

  const handleStagePointerUpOrCancel = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragOrbitRef.current?.pointerId === e.pointerId) {
      dragOrbitRef.current = null;
    }
    safeReleasePointerCapture(e.currentTarget, e.pointerId);
  };

  const handleTogglePass = (key: keyof RenderPassToggles) => {
    soundEngine.toggle(!passToggles[key]);
    const next: RenderPassToggles = {
      ...passToggles,
      [key]: !passToggles[key],
    };
    setPassToggles(next);
    const rt = runtimeRef.current;
    if (rt) {
      rt.setRenderPassToggles({ [key]: next[key] });
      rt.renderFrame(0);
      syncTelemetrySnapshot(rt);
    }
  };

  const handleStrokeWidthChange = (nextWidth: number) => {
    const clamped = Math.max(0.8, Math.min(2.4, Number(nextWidth.toFixed(2))));
    setStrokeWidthPx(clamped);
    const rt = runtimeRef.current;
    if (rt) {
      rt.setInvertedHullUniforms({
        uOutlineWidthPx: clamped,
        strokeWidthPx: clamped,
      });
      rt.renderFrame(0);
    }
  };

  const handleJawChange = (nextWeight: number) => {
    const clamped = Math.max(0, Math.min(1, Number(nextWeight.toFixed(2))));
    setJawOpen(clamped);
    setMorphWeights((prev) => ({ ...prev, jawOpen: clamped }));
    const rt = runtimeRef.current;
    if (rt) {
      rt.setMorphTargetWeight('jawOpen', clamped);
      rt.renderFrame(0);
    }
  };

  const handleFlexionMorphChange = (nextWeight: number) => {
    const clamped = Math.max(0, Math.min(1, Number(nextWeight.toFixed(2))));
    setMorphWeights((prev) => ({ ...prev, [selectedFacs]: clamped }));
    if (selectedFacs === 'jawOpen') {
      setJawOpen(clamped);
    }
    const rt = runtimeRef.current;
    if (rt) {
      rt.setMorphTargetWeight(selectedFacs, clamped);
      rt.renderFrame(0);
    }
  };

  const handleIkReachChange = (nextReach: number) => {
    const clamped = Math.max(0, Math.min(1, Number(nextReach.toFixed(2))));
    setIkArmReach(clamped);
    const rt = runtimeRef.current;
    if (rt) {
      rt.setIkArmReach(clamped > 0.001 ? clamped : null);
      rt.renderFrame(0);
    }
  };

  const handleSquashChange = (nextSy: number) => {
    const clamped = Math.max(0.65, Math.min(1.45, Number(nextSy.toFixed(2))));
    setSquashSy(clamped);
    const rt = runtimeRef.current;
    if (rt) {
      rt.stepKinematics(1 / 60, { squashSy: clamped });
      rt.renderFrame(0);
    }
  };

  const stopSpeechPreview = useCallback(() => {
    if (speechRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(speechRafRef.current);
    }
    speechRafRef.current = null;
    setSpeechPlaying(false);
  }, []);

  useEffect(() => {
    return () => {
      if (speechRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(speechRafRef.current);
      }
      speechRafRef.current = null;
    };
  }, []);

  const handleSelectEmotion = (emotion: CartoonEmotionId) => {
    soundEngine.click(0.95);
    stopSpeechPreview();
    setActiveEmotion(emotion);
    const frame = evaluateFacialActing3DFrame({
      timeSec: 0,
      emotion,
      emotionIntensity: 1.0,
      disableMicroLife: true,
    });
    setJawOpen(Number(frame.morphWeights.jawOpen.toFixed(2)));
    setMorphWeights((prev) => ({
      ...prev,
      ...frame.morphWeights,
    }));
    const rt = runtimeRef.current;
    if (rt) {
      rt.applyFacialActingFrame(frame);
      rt.renderFrame(0);
    }
  };

  const handleToggleSpeechPreview = () => {
    if (speechPlaying) {
      stopSpeechPreview();
      handleSelectEmotion(activeEmotion);
      return;
    }
    const line = (speechText || '').trim() || t('rig3dSpeechDefaultLine');
    const timeline = buildFacialSpeechTimelineFromText(line);
    if (timeline.durationSec <= 0) return;

    soundEngine.click(1.0);
    setSpeechPlaying(true);
    const startMs =
      typeof performance !== 'undefined' && typeof performance.now === 'function'
        ? performance.now()
        : Date.now();

    const step = () => {
      if (!mountedRef.current) return;
      const nowMs =
        typeof performance !== 'undefined' && typeof performance.now === 'function'
          ? performance.now()
          : Date.now();
      const elapsedSec = (nowMs - startMs) / 1000;
      const rt = runtimeRef.current;
      if (elapsedSec >= timeline.durationSec) {
        stopSpeechPreview();
        const restFrame = evaluateFacialActing3DFrame({
          timeSec: timeline.durationSec,
          emotion: activeEmotion,
          disableMicroLife: true,
        });
        if (rt) {
          rt.applyFacialActingFrame(restFrame);
          rt.renderFrame(0);
        }
        setJawOpen(Number(restFrame.morphWeights.jawOpen.toFixed(2)));
        setMorphWeights((prev) => ({ ...prev, ...restFrame.morphWeights }));
        return;
      }

      const frame = evaluateFacialActing3DFrame({
        timeSec: elapsedSec,
        emotion: activeEmotion,
        speech: timeline,
      });
      if (rt) {
        rt.applyFacialActingFrame(frame);
        rt.renderFrame(0);
      }
      if (typeof requestAnimationFrame === 'function') {
        speechRafRef.current = requestAnimationFrame(step);
      } else {
        stopSpeechPreview();
      }
    };

    if (typeof requestAnimationFrame === 'function') {
      speechRafRef.current = requestAnimationFrame(step);
    } else {
      const sampleFrame = evaluateFacialActing3DFrame({
        timeSec: Math.min(0.25, timeline.durationSec * 0.5),
        emotion: activeEmotion,
        speech: timeline,
      });
      if (runtimeRef.current) {
        runtimeRef.current.applyFacialActingFrame(sampleFrame);
        runtimeRef.current.renderFrame(0);
      }
      setSpeechPlaying(false);
    }
  };

  const handleResetPose = () => {
    soundEngine.click(0.95);
    stopSpeechPreview();
    setActiveEmotion('neutral');
    setJawOpen(0);
    setMorphWeights(createZeroAllMorphWeights());
    setIkArmReach(0);
    setSquashSy(1.0);
    setYawDeg(0);
    setPitchDeg(10);
    setDistance(3.0);

    const rt = runtimeRef.current;
    if (rt) {
      rt.applyFacialActingFrame(
        evaluateFacialActing3DFrame({
          timeSec: 0,
          emotion: 'neutral',
          disableMicroLife: true,
        })
      );
      for (const name of FACS_MORPH_OPTIONS) {
        rt.setMorphTargetWeight(name, 0);
      }
      rt.setIkArmReach(null);
      rt.stepKinematics(1 / 60, { squashSy: 1.0 });
      rt.setCameraOrbit(0, 10, 3.0);
      rt.renderFrame(0);
      syncTelemetrySnapshot(rt);
    }
  };

  const spentTry = typeof budgetInfo.spentTry === 'number' ? budgetInfo.spentTry : 0;
  const hardCapTry = typeof budgetInfo.hardCapLimitTry === 'number' ? budgetInfo.hardCapLimitTry : GPU_BUDGET_CAP_TL;
  const budgetPct = Math.min(100, Math.max(0, Math.round((spentTry / Math.max(1, hardCapTry)) * 100)));
  const activeFacsValue = morphWeights[selectedFacs] ?? 0;

  return (
    <div className="min-h-full w-full bg-desk-bg text-desk-text p-3 sm:p-5 flex flex-col gap-4">
      {/* Header Console Bar */}
      <header className="rounded-2xl bg-desk-surface border border-desk-border px-4 py-3 flex flex-wrap items-center justify-between gap-3 shadow-sm">
        <div className="min-w-0 flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-desk-well border border-desk-border flex items-center justify-center text-ink-brass shrink-0">
            <Box className="w-5 h-5" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-base sm:text-lg font-extrabold tracking-tight text-desk-text truncate">
                {t('rig3dStudioTitle')}
              </h1>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-ink-brass/15 border border-ink-brass/40 text-ink-brass font-mono text-xs font-bold">
                <Sparkles className="w-3.5 h-3.5" />
                {t('rig3dBetaBadge')}
              </span>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 font-mono text-xs font-semibold">
                <ShieldCheck className="w-3.5 h-3.5" />
                {t('rig3dZeroTemplateBadge')}
              </span>
            </div>
            <p className="text-xs text-desk-muted mt-0.5 truncate">{t('rig3dStudioSub')}</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="rig3d-stage-theme-toggle"
            aria-pressed={stageTheme === 'paper'}
            onClick={() => setStageTheme((prev) => (prev === 'paper' ? 'carbon' : 'paper'))}
            className="min-h-[36px] px-3 rounded-xl border border-desk-border bg-desk-well text-desk-text text-xs font-semibold inline-flex items-center gap-1.5 hover:border-ink-brass transition-colors"
            title={t('rig3dStageThemeToggle')}
          >
            {stageTheme === 'paper' ? (
              <Sun className="w-3.5 h-3.5 text-ink-brass" />
            ) : (
              <Moon className="w-3.5 h-3.5 text-ink-brass" />
            )}
            <span>
              {stageTheme === 'paper' ? t('rig3dStageThemePaper') : t('rig3dStageThemeCarbon')}
            </span>
          </button>
        </div>
      </header>

      {/* Budget Warning / Fallback Notices */}
      {budgetWarningActive && (
        <div
          data-testid="rig3d-budget-warning"
          role="status"
          className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 flex items-center gap-2.5 text-xs text-amber-300 font-medium"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
          <span>{t('rig3dBudgetWarnToast')}</span>
        </div>
      )}

      {budgetFallbackActive && (
        <div
          data-testid="rig3d-budget-fallback"
          role="status"
          className="rounded-xl border border-desk-border bg-desk-panel px-4 py-2.5 flex items-center gap-2.5 text-xs text-desk-text font-medium"
        >
          <Cpu className="w-4 h-4 shrink-0 text-ink-brass" />
          <span>{t('rig3dBudgetFallbackNotice')}</span>
        </div>
      )}

      {modelError && (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-300 font-medium"
        >
          {modelError}
        </div>
      )}

      {/* Main Studio Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left/Center Viewport + Actions + HUD */}
        <section className="lg:col-span-7 xl:col-span-8 flex flex-col gap-3">
          {/* Model & Pipeline Toolbar */}
          <div className="rounded-2xl bg-desk-surface border border-desk-border p-3 flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <KeycapButton
                variant="ivory"
                size="sm"
                data-testid="rig3d-load-sample-btn"
                onClick={handleLoadSample}
              >
                <Box className="w-4 h-4 mr-1.5" />
                {t('rig3dLoadSampleBtn')}
              </KeycapButton>

              <KeycapButton
                variant="graphite"
                size="sm"
                data-testid="rig3d-upload-glb-btn"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload className="w-4 h-4 mr-1.5" />
                {t('rig3dUploadGlbBtn')}
              </KeycapButton>
              <input
                ref={fileInputRef}
                type="file"
                accept=".glb,.gltf,model/gltf-binary,model/gltf+json"
                className="hidden"
                data-testid="rig3d-upload-glb-input"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  void handleGlbUpload(f);
                  e.currentTarget.value = '';
                }}
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-xl bg-desk-well border border-desk-border p-1 gap-1">
                <button
                  type="button"
                  data-testid="rig3d-tier-draft"
                  onClick={() => setSelectedTier('fast_draft')}
                  className={`min-h-[36px] px-3 rounded-lg text-xs font-semibold transition-colors ${
                    selectedTier === 'fast_draft'
                      ? 'bg-ink-brassBright text-[#1c1405] shadow-sm'
                      : 'text-desk-muted hover:text-desk-text'
                  }`}
                >
                  {t('rig3dTierDraft')}
                </button>
                <button
                  type="button"
                  data-testid="rig3d-tier-hero"
                  onClick={() => setSelectedTier('hero_3d')}
                  className={`min-h-[36px] px-3 rounded-lg text-xs font-semibold transition-colors ${
                    selectedTier === 'hero_3d'
                      ? 'bg-ink-brassBright text-[#1c1405] shadow-sm'
                      : 'text-desk-muted hover:text-desk-text'
                  }`}
                >
                  {t('rig3dTierHero')}
                </button>
              </div>

              <KeycapButton
                variant="brass"
                size="sm"
                data-testid="rig3d-submit-job-btn"
                disabled={jobPhase === 'submitting' || jobPhase === 'polling'}
                onClick={() => void handleSubmitJob()}
              >
                <Sparkles className="w-4 h-4 mr-1.5" />
                {jobPhase === 'submitting'
                  ? t('rig3dJobSubmitting')
                  : jobPhase === 'polling'
                    ? t('rig3dJobPolling')
                    : t('rig3dSubmitJobBtn')}
              </KeycapButton>
            </div>
          </div>

          {/* Job Polling Progress Bar */}
          {(jobPhase === 'submitting' || jobPhase === 'polling') && (
            <div className="rounded-xl bg-desk-surface border border-desk-border px-4 py-2.5 flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-semibold text-desk-text">
                <span>{jobPhase === 'submitting' ? t('rig3dJobSubmitting') : t('rig3dJobPolling')}</span>
                <span className="font-mono text-ink-brass">{jobProgress}%</span>
              </div>
              <div className="w-full h-2 rounded-full bg-desk-well overflow-hidden border border-desk-border">
                <div
                  className="h-full bg-ink-brassBright transition-all duration-300"
                  style={{ width: `${jobProgress}%` }}
                />
              </div>
            </div>
          )}

          {/* Optional 10-15s RigGuidedAssistHintsV2 Collapsible Drawer (1-click zero-touch remains default) */}
          <div className="rounded-2xl bg-desk-surface border border-desk-border overflow-hidden">
            <button
              type="button"
              data-testid="rig3d-assist-toggle"
              aria-expanded={assistDrawerOpen}
              onClick={() => setAssistDrawerOpen((prev) => !prev)}
              className="w-full px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-left hover:bg-desk-well/60 transition-colors"
            >
              <div className="flex flex-wrap items-center gap-2">
                <Pin className="w-4 h-4 text-ink-brass shrink-0" />
                <span className="text-xs font-bold text-desk-text">{t('rig3dAssistTitle')}</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-xs font-mono font-semibold border ${
                    assistEnabled || partPins.length > 0 || layerOrderPairs.length > 0
                      ? 'bg-ink-brass/15 border-ink-brass/40 text-ink-brass'
                      : 'bg-desk-well border-desk-border text-desk-muted'
                  }`}
                >
                  {assistEnabled || partPins.length > 0 || layerOrderPairs.length > 0
                    ? t('rig3dAssistGuidedBadge')
                    : t('rig3dAssistZeroTouchBadge')}
                </span>
              </div>
              {assistDrawerOpen ? (
                <ChevronUp className="w-4 h-4 text-desk-muted shrink-0" />
              ) : (
                <ChevronDown className="w-4 h-4 text-desk-muted shrink-0" />
              )}
            </button>

            {assistDrawerOpen && (
              <div
                data-testid="rig3d-assist-drawer"
                className="border-t border-desk-border p-4 flex flex-col gap-4 bg-desk-well/30"
              >
                {/* Custom Source Drawing Picker + Clear Hints */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl border border-desk-border bg-desk-surface text-xs font-semibold text-desk-text cursor-pointer hover:border-ink-brass">
                    <Upload className="w-3.5 h-3.5 text-ink-brass" />
                    <span>{t('rig3dAssistCustomDrawingBtn')}</span>
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      data-testid="rig3d-assist-drawing-input"
                      className="hidden"
                      onChange={(e) => {
                        void handleCustomDrawingFile(e.target.files?.[0]);
                        e.currentTarget.value = '';
                      }}
                    />
                  </label>
                  {customDrawing && (
                    <span className="text-xs font-mono text-emerald-400">
                      {t('rig3dAssistCustomDrawingActive')}
                    </span>
                  )}
                  <button
                    type="button"
                    data-testid="rig3d-assist-reset-btn"
                    onClick={handleResetAssistHints}
                    className="px-2.5 py-1 rounded-lg border border-desk-border bg-desk-surface text-xs font-semibold text-desk-muted hover:text-desk-text"
                  >
                    {t('rig3dAssistResetBtn')}
                  </button>
                </div>

                {/* 1. Part Pins (<= 32) & 2. Layer Order Pairs */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="rounded-xl border border-desk-border bg-desk-surface p-3 flex flex-col gap-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-desk-text flex items-center gap-1.5">
                        <Pin className="w-3.5 h-3.5 text-ink-brass" />
                        {t('rig3dAssistPinsTitle')}
                      </span>
                      <span className="text-xs font-mono text-desk-muted">{partPins.length} / 32</span>
                    </div>
                    <div className="grid grid-cols-3 gap-1.5">
                      <select
                        value={pinLabelDraft}
                        aria-label={t('rig3dAssistPinLabel')}
                        data-testid="rig3d-assist-pin-label"
                        onChange={(e) => setPinLabelDraft(e.target.value)}
                        className="col-span-3 sm:col-span-1 rounded-lg bg-desk-well border border-desk-border px-2 py-1.5 text-xs text-desk-text"
                      >
                        {PART_PIN_LABEL_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {t(opt.key)}
                          </option>
                        ))}
                      </select>
                      <input
                        type="number"
                        min={0}
                        max={1}
                        step={0.05}
                        value={pinXDraft}
                        onChange={(e) => setPinXDraft(Number(e.target.value))}
                        aria-label="X"
                        className="rounded-lg bg-desk-well border border-desk-border px-2 py-1.5 text-xs font-mono text-desk-text"
                      />
                      <input
                        type="number"
                        min={0}
                        max={1}
                        step={0.05}
                        value={pinYDraft}
                        onChange={(e) => setPinYDraft(Number(e.target.value))}
                        aria-label="Y"
                        className="rounded-lg bg-desk-well border border-desk-border px-2 py-1.5 text-xs font-mono text-desk-text"
                      />
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        data-testid="rig3d-assist-add-pin"
                        disabled={partPins.length >= 32}
                        onClick={handleAddPartPin}
                        className="px-2.5 py-1 rounded-lg bg-ink-brassBright text-[#1c1405] text-xs font-bold disabled:opacity-40"
                      >
                        {t('rig3dAssistPinAddBtn')}
                      </button>
                      {partPins.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setPartPins([])}
                          className="px-2 py-1 rounded-lg border border-desk-border text-xs text-desk-muted hover:text-desk-text"
                        >
                          {t('rig3dAssistPinClearBtn')}
                        </button>
                      )}
                    </div>
                    {partPins.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {partPins.map((pin) => (
                          <span
                            key={pin.id}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-desk-well border border-desk-border text-xs font-mono text-desk-text"
                          >
                            {pin.label} ({pin.xNorm.toFixed(2)},{pin.yNorm.toFixed(2)})
                            <button
                              type="button"
                              onClick={() =>
                                setPartPins((prev) => prev.filter((p) => p.id !== pin.id))
                              }
                              className="text-desk-muted hover:text-rose-400"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Layer Order Pairs */}
                  <div className="rounded-xl border border-desk-border bg-desk-surface p-3 flex flex-col gap-2">
                    <span className="text-xs font-bold text-desk-text flex items-center gap-1.5">
                      <Layers className="w-3.5 h-3.5 text-ink-brass" />
                      {t('rig3dAssistLayersTitle')}
                    </span>
                    <div className="grid grid-cols-2 gap-1.5">
                      <select
                        value={layerFrontDraft}
                        data-testid="rig3d-assist-layer-front"
                        onChange={(e) => setLayerFrontDraft(e.target.value)}
                        className="rounded-lg bg-desk-well border border-desk-border px-2 py-1.5 text-xs text-desk-text"
                      >
                        {PART_PIN_LABEL_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {t(opt.key)}
                          </option>
                        ))}
                      </select>
                      <select
                        value={layerBackDraft}
                        data-testid="rig3d-assist-layer-back"
                        onChange={(e) => setLayerBackDraft(e.target.value)}
                        className="rounded-lg bg-desk-well border border-desk-border px-2 py-1.5 text-xs text-desk-text"
                      >
                        {PART_PIN_LABEL_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {t(opt.key)}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <button
                        type="button"
                        data-testid="rig3d-assist-add-layer"
                        onClick={handleAddLayerOrderPair}
                        className="px-2.5 py-1 rounded-lg bg-ink-brassBright text-[#1c1405] text-xs font-bold"
                      >
                        {t('rig3dAssistLayerAddBtn')}
                      </button>
                    </div>
                    {layerOrderPairs.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {layerOrderPairs.map((pair, idx) => (
                          <span
                            key={`${pair.front}-${pair.back}-${idx}`}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-desk-well border border-desk-border text-xs font-mono text-desk-text"
                          >
                            {pair.front} &gt; {pair.back}
                            <button
                              type="button"
                              onClick={() =>
                                setLayerOrderPairs((prev) => prev.filter((_, i) => i !== idx))
                              }
                              className="text-desk-muted hover:text-rose-400"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                {/* 3. Back Palette/View & 4. Material Shadow Override */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="rounded-xl border border-desk-border bg-desk-surface p-3 flex flex-col gap-2">
                    <span className="text-xs font-bold text-desk-text flex items-center gap-1.5">
                      <Palette className="w-3.5 h-3.5 text-ink-brass" />
                      {t('rig3dAssistBackTitle')}
                    </span>
                    <div className="grid grid-cols-3 gap-1">
                      {(['mirror_front', 'palette', 'view_180'] as const).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          data-testid={`rig3d-assist-back-${mode}`}
                          onClick={() => {
                            setBackMode(mode);
                            if (mode !== 'mirror_front') setAssistEnabled(true);
                          }}
                          className={`px-2 py-1 rounded-lg text-xs font-semibold border ${
                            backMode === mode
                              ? 'bg-ink-brass/20 border-ink-brass text-desk-text'
                              : 'bg-desk-well border-desk-border text-desk-muted'
                          }`}
                        >
                          {mode === 'mirror_front'
                            ? t('rig3dAssistBackMirror')
                            : mode === 'palette'
                              ? t('rig3dAssistBackPalette')
                              : t('rig3dAssistBackView180')}
                        </button>
                      ))}
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <label className="inline-flex items-center gap-1 text-xs text-desk-muted">
                        <span>{t('rig3dAssistBackPrimary')}</span>
                        <input
                          type="color"
                          value={backPrimaryHex}
                          onChange={(e) => {
                            setBackPrimaryHex(e.target.value);
                            setAssistEnabled(true);
                          }}
                          className="w-6 h-6 rounded border border-desk-border bg-transparent cursor-pointer"
                        />
                      </label>
                      <label className="inline-flex items-center gap-1 text-xs text-desk-muted">
                        <span>{t('rig3dAssistBackAccent')}</span>
                        <input
                          type="color"
                          value={backAccentHex}
                          onChange={(e) => {
                            setBackAccentHex(e.target.value);
                            setAssistEnabled(true);
                          }}
                          className="w-6 h-6 rounded border border-desk-border bg-transparent cursor-pointer"
                        />
                      </label>
                    </div>
                    <input
                      type="text"
                      value={backStyleNote}
                      onChange={(e) => {
                        setBackStyleNote(e.target.value);
                        if (e.target.value.trim()) setAssistEnabled(true);
                      }}
                      placeholder={t('rig3dAssistBackNotePlaceholder')}
                      className="rounded-lg bg-desk-well border border-desk-border px-2.5 py-1.5 text-xs text-desk-text"
                    />
                  </div>

                  {/* Material Shadow Override */}
                  <div className="rounded-xl border border-desk-border bg-desk-surface p-3 flex flex-col gap-2">
                    <span className="text-xs font-bold text-desk-text flex items-center gap-1.5">
                      <Sliders className="w-3.5 h-3.5 text-ink-brass" />
                      {t('rig3dAssistMatTitle')}
                    </span>
                    <select
                      value={matPreset}
                      data-testid="rig3d-assist-mat-preset"
                      onChange={(e) => {
                        setMatPreset(e.target.value);
                        if (e.target.value) setAssistEnabled(true);
                      }}
                      className="rounded-lg bg-desk-well border border-desk-border px-2.5 py-1.5 text-xs text-desk-text"
                    >
                      {MATERIAL_PRESET_OPTIONS.map((opt) => (
                        <option key={opt.id || 'default'} value={opt.id}>
                          {t(opt.key)}
                        </option>
                      ))}
                    </select>
                    <label className="flex flex-col gap-1 text-xs text-desk-muted">
                      <div className="flex justify-between">
                        <span>{t('rig3dAssistMatWarmth')}</span>
                        <span className="font-mono text-desk-text">{matWarmth.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={matWarmth}
                        onChange={(e) => {
                          setMatWarmth(Number(e.target.value));
                          setAssistEnabled(true);
                        }}
                        className="w-full accent-ink-brassBright"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs text-desk-muted">
                      <div className="flex justify-between">
                        <span>{t('rig3dAssistMatDepth')}</span>
                        <span className="font-mono text-desk-text">{matDepth.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={matDepth}
                        onChange={(e) => {
                          setMatDepth(Number(e.target.value));
                          setAssistEnabled(true);
                        }}
                        className="w-full accent-ink-brassBright"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs text-desk-muted">
                      <div className="flex justify-between">
                        <span>{t('rig3dAssistMatTerminator')}</span>
                        <span className="font-mono text-desk-text">{matTerminator.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={-0.25}
                        max={0.25}
                        step={0.01}
                        value={matTerminator}
                        onChange={(e) => {
                          setMatTerminator(Number(e.target.value));
                          setAssistEnabled(true);
                        }}
                        className="w-full accent-ink-brassBright"
                      />
                    </label>
                  </div>
                </div>

                {/* 5. Guided Angle Views (90 / 180 / 270) & 6. Eye/Mouth Hint */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="rounded-xl border border-desk-border bg-desk-surface p-3 flex flex-col gap-2">
                    <span className="text-xs font-bold text-desk-text flex items-center gap-1.5">
                      <Eye className="w-3.5 h-3.5 text-ink-brass" />
                      {t('rig3dAssistViewsTitle')}
                    </span>
                    <div className="grid grid-cols-3 gap-2">
                      {GUIDED_VIEW_ANGLES.map((ang) => {
                        const existing = guidedViews[ang];
                        return (
                          <div
                            key={ang}
                            className="rounded-lg border border-desk-border bg-desk-well p-2 flex flex-col gap-1 items-center"
                          >
                            <span className="text-xs font-mono font-bold text-desk-text">
                              {ang}°
                            </span>
                            <label className="text-xs font-semibold text-ink-brass cursor-pointer hover:underline text-center">
                              {existing ? t('rig3dAssistViewReady') : t('rig3dAssistViewPick')}
                              <input
                                type="file"
                                accept="image/png,image/jpeg,image/webp"
                                data-testid={`rig3d-guided-view-${ang}`}
                                className="hidden"
                                onChange={(e) => {
                                  void handleGuidedViewFile(ang, e.target.files?.[0]);
                                  e.currentTarget.value = '';
                                }}
                              />
                            </label>
                            {existing && (
                              <button
                                type="button"
                                onClick={() =>
                                  setGuidedViews((prev) => {
                                    const next = { ...prev };
                                    delete next[ang];
                                    return next;
                                  })
                                }
                                className="text-xs text-rose-400 hover:underline"
                              >
                                {t('rig3dAssistViewClear')}
                              </button>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Eye & Mouth Hint */}
                  <div className="rounded-xl border border-desk-border bg-desk-surface p-3 flex flex-col gap-2">
                    <span className="text-xs font-bold text-desk-text">
                      {t('rig3dAssistEyeMouthTitle')}
                    </span>
                    <label className="inline-flex items-center gap-2 text-xs text-desk-text cursor-pointer">
                      <input
                        type="checkbox"
                        checked={eyeMouthHint.facePresent ?? true}
                        onChange={(e) => {
                          setEyeMouthHint((prev) => ({ ...prev, facePresent: e.target.checked }));
                          setAssistEnabled(true);
                        }}
                        className="accent-ink-brassBright"
                      />
                      <span>{t('rig3dAssistFacePresent')}</span>
                    </label>
                    <label className="inline-flex items-center gap-2 text-xs text-desk-text cursor-pointer">
                      <input
                        type="checkbox"
                        checked={eyeMouthHint.hasFangs ?? false}
                        onChange={(e) => {
                          setEyeMouthHint((prev) => ({ ...prev, hasFangs: e.target.checked }));
                          setAssistEnabled(true);
                        }}
                        className="accent-ink-brassBright"
                      />
                      <span>{t('rig3dAssistHasFangs')}</span>
                    </label>
                    <label className="inline-flex items-center gap-2 text-xs text-desk-text cursor-pointer">
                      <input
                        type="checkbox"
                        checked={eyeMouthHint.buccalPocketDesired ?? true}
                        onChange={(e) => {
                          setEyeMouthHint((prev) => ({
                            ...prev,
                            buccalPocketDesired: e.target.checked,
                          }));
                          setAssistEnabled(true);
                        }}
                        className="accent-ink-brassBright"
                      />
                      <span>{t('rig3dAssistBuccalPocket')}</span>
                    </label>
                    <label className="flex flex-col gap-1 text-xs text-desk-muted">
                      <div className="flex justify-between">
                        <span>{t('rig3dAssistPupilRatio')}</span>
                        <span className="font-mono text-desk-text">
                          {(eyeMouthHint.pupilAspectRatio ?? 1.0).toFixed(1)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1.0}
                        max={4.5}
                        step={0.1}
                        value={eyeMouthHint.pupilAspectRatio ?? 1.0}
                        onChange={(e) => {
                          setEyeMouthHint((prev) => ({
                            ...prev,
                            pupilAspectRatio: Number(e.target.value),
                          }));
                          setAssistEnabled(true);
                        }}
                        className="w-full accent-ink-brassBright"
                      />
                    </label>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Real WebGL2 Viewport Stage (Defaults to Paper #FAF6EC, Toggleable to Carbon #09090B) */}
          <div
            data-stage-theme={stageTheme}
            className={`relative rounded-2xl border overflow-hidden shadow-inner transition-colors ${
              stageTheme === 'paper'
                ? 'bg-[#FAF6EC] border-[#C6A46A]/40'
                : 'bg-[#09090B] border-desk-border'
            }`}
          >
            <div
              ref={stageContainerRef}
              data-testid="character3d-canvas-stage"
              data-stage-theme={stageTheme}
              onPointerDown={handleStagePointerDown}
              onPointerMove={handleStagePointerMove}
              onPointerUp={handleStagePointerUpOrCancel}
              onPointerCancel={handleStagePointerUpOrCancel}
              style={{ backgroundColor: stageTheme === 'paper' ? '#FAF6EC' : '#09090B' }}
              className={`w-full min-h-[360px] sm:min-h-[460px] h-[460px] relative select-none touch-none cursor-grab active:cursor-grabbing [&>canvas]:block [&>canvas]:w-full [&>canvas]:h-full ${
                stageTheme === 'paper'
                  ? 'bg-[#FAF6EC]'
                  : 'bg-[radial-gradient(circle_at_50%_35%,#2b2722_0%,#09090B_78%)]'
              }`}
            />

            {/* Floating Angle Readout Pill (High-contrast on both Paper #FAF6EC and Carbon #09090B) */}
            <div className="pointer-events-none absolute top-3 left-3 flex flex-wrap items-center gap-2">
              <span className="px-2.5 py-1 rounded-lg bg-[#09090B]/80 border border-[#C6A46A]/40 font-mono text-xs text-[#FAF6EC]">
                {yawDeg}° · {pitchDeg}°
              </span>
              {activeMeta && (
                <span className="px-2.5 py-1 rounded-lg bg-[#09090B]/80 border border-[#C6A46A]/40 font-mono text-xs text-emerald-300">
                  {Math.round(activeMeta.meshStats.deformZoneQuadPercent)}% Quad · {activeMeta.skeleton.boneCount} Bones
                </span>
              )}
            </div>
          </div>

          {/* Live Budget HUD */}
          <div
            data-testid="rig3d-hud"
            className="rounded-2xl bg-desk-surface border border-desk-border p-3.5 grid grid-cols-2 sm:grid-cols-5 gap-3 items-center"
          >
            <div className="flex flex-col gap-0.5">
              <span className="text-xs font-mono uppercase tracking-wider text-desk-muted">
                {t('rig3dHudVram')}
              </span>
              <span className="text-sm font-mono font-bold text-desk-text">
                {telemetry.vramMb.toFixed(1)} / {telemetry.maxVramMb} MB
              </span>
            </div>

            <div className="flex flex-col gap-0.5">
              <span className="text-xs font-mono uppercase tracking-wider text-desk-muted">
                {t('rig3dHudDrawCalls')}
              </span>
              <span className="text-sm font-mono font-bold text-desk-text">
                {telemetry.drawCalls} / {telemetry.maxDrawCalls}
              </span>
            </div>

            <div className="flex flex-col gap-0.5">
              <span className="text-xs font-mono uppercase tracking-wider text-desk-muted">
                {t('rig3dHudFps')}
              </span>
              <span className="text-sm font-mono font-bold text-desk-text">
                {fps} FPS
              </span>
            </div>

            <div className="flex flex-col gap-0.5">
              <span className="text-xs font-mono uppercase tracking-wider text-desk-muted">
                {t('rig3dBudgetLabel')}
              </span>
              <span className="text-sm font-mono font-bold text-ink-brass">
                {spentTry.toFixed(0)} / {hardCapTry} TL ({budgetPct}%)
              </span>
            </div>

            <div className="col-span-2 sm:col-span-1 flex items-center justify-start sm:justify-end">
              <span
                data-testid="rig3d-hud-status"
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-semibold border ${
                  telemetry.withinBudget
                    ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-300'
                    : 'bg-rose-500/10 border-rose-500/35 text-rose-300'
                }`}
              >
                <Activity className="w-3.5 h-3.5 shrink-0" />
                {telemetry.withinBudget ? t('rig3dHudBudgetOk') : t('rig3dHudBudgetOver')}
              </span>
            </div>
          </div>
        </section>

        {/* Right Control Deck: 360 Orbit, Shader Passes, Kinematics & FACS */}
        <aside className="lg:col-span-5 xl:col-span-4 flex flex-col gap-3">
          {/* Orbit & Shader Pass Card */}
          <div className="rounded-2xl bg-desk-surface border border-desk-border p-4 flex flex-col gap-3.5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-bold text-desk-text flex items-center gap-2">
                <Eye className="w-4 h-4 text-ink-brass" />
                {t('rig3dOrbitTitle')}
              </h2>
            </div>

            {/* 0 -> 360 Yaw Slider */}
            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-medium text-desk-text">
                <span>{t('rig3dYawLabel')}</span>
                <span className="font-mono text-ink-brass">{yawDeg}°</span>
              </div>
              <input
                type="range"
                min={0}
                max={360}
                step={1}
                value={yawDeg}
                data-testid="rig3d-yaw-slider"
                onChange={(e) => updateYaw(Number(e.target.value))}
                className="w-full accent-ink-brassBright cursor-pointer"
              />
            </label>

            {/* Quick-Snap Yaw Pills */}
            <div className="grid grid-cols-6 gap-1.5">
              {YAW_SNAP_PRESETS.map((deg) => (
                <button
                  key={deg}
                  type="button"
                  data-testid={`rig3d-yaw-snap-${deg}`}
                  onClick={() => updateYaw(deg)}
                  className={`min-h-[36px] rounded-lg font-mono text-xs font-bold border transition-colors ${
                    yawDeg === deg
                      ? 'bg-ink-brassBright text-[#1c1405] border-[#fae098]'
                      : 'bg-desk-well text-desk-text border-desk-border hover:border-ink-brass'
                  }`}
                >
                  {deg}°
                </button>
              ))}
            </div>

            {/* Pitch Slider */}
            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-medium text-desk-text">
                <span>{t('rig3dPitchLabel')}</span>
                <span className="font-mono text-desk-muted">{pitchDeg}°</span>
              </div>
              <input
                type="range"
                min={-60}
                max={60}
                step={1}
                value={pitchDeg}
                data-testid="rig3d-pitch-slider"
                onChange={(e) => updatePitch(Number(e.target.value))}
                className="w-full accent-ink-brassBright cursor-pointer"
              />
            </label>

            {/* 3 Render Pass Toggles */}
            <div className="grid grid-cols-3 gap-2 pt-1">
              <button
                type="button"
                role="switch"
                aria-checked={passToggles.cel}
                data-testid="rig3d-toggle-cel"
                onClick={() => handleTogglePass('cel')}
                className={`min-h-[44px] px-2.5 py-2 rounded-xl border text-xs font-semibold flex flex-col items-center justify-center gap-1 transition-colors ${
                  passToggles.cel
                    ? 'bg-ink-brass/20 border-ink-brass text-desk-text'
                    : 'bg-desk-well border-desk-border text-desk-muted'
                }`}
              >
                <Layers className="w-4 h-4" />
                <span className="text-center leading-tight">{t('rig3dPassCel')}</span>
              </button>

              <button
                type="button"
                role="switch"
                aria-checked={passToggles.invertedHull}
                data-testid="rig3d-toggle-hull"
                onClick={() => handleTogglePass('invertedHull')}
                className={`min-h-[44px] px-2.5 py-2 rounded-xl border text-xs font-semibold flex flex-col items-center justify-center gap-1 transition-colors ${
                  passToggles.invertedHull
                    ? 'bg-ink-brass/20 border-ink-brass text-desk-text'
                    : 'bg-desk-well border-desk-border text-desk-muted'
                }`}
              >
                <Box className="w-4 h-4" />
                <span className="text-center leading-tight">{t('rig3dPassHull')}</span>
              </button>

              <button
                type="button"
                role="switch"
                aria-checked={passToggles.sobel}
                data-testid="rig3d-toggle-sobel"
                onClick={() => handleTogglePass('sobel')}
                className={`min-h-[44px] px-2.5 py-2 rounded-xl border text-xs font-semibold flex flex-col items-center justify-center gap-1 transition-colors ${
                  passToggles.sobel
                    ? 'bg-ink-brass/20 border-ink-brass text-desk-text'
                    : 'bg-desk-well border-desk-border text-desk-muted'
                }`}
              >
                <Sliders className="w-4 h-4" />
                <span className="text-center leading-tight">{t('rig3dPassSobel')}</span>
              </button>
            </div>

            {/* Inverted Hull Stroke Width Slider */}
            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-medium text-desk-text">
                <span>{t('rig3dStrokeWidthLabel')}</span>
                <span className="font-mono text-ink-brass">{strokeWidthPx.toFixed(1)} px</span>
              </div>
              <input
                type="range"
                min={0.8}
                max={2.4}
                step={0.1}
                value={strokeWidthPx}
                data-testid="rig3d-slider-stroke"
                onChange={(e) => handleStrokeWidthChange(Number(e.target.value))}
                className="w-full accent-ink-brassBright cursor-pointer"
              />
            </label>
          </div>

          {/* Kinematics & 64 FACS / PSD Card */}
          <div className="rounded-2xl bg-desk-surface border border-desk-border p-4 flex flex-col gap-3.5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-bold text-desk-text flex items-center gap-2">
                <Sliders className="w-4 h-4 text-ink-brass" />
                {t('rig3dKinematicsTitle')}
              </h2>
              <KeycapButton
                variant="graphite"
                size="sm"
                data-testid="rig3d-reset-pose-btn"
                onClick={handleResetPose}
              >
                <RotateCcw className="w-3.5 h-3.5 mr-1" />
                {t('rig3dResetPoseBtn')}
              </KeycapButton>
            </div>

            {/* Phase 7A: Facial Acting Emotions & Co-Articulated 3D Lip-Sync Preview */}
            <div className="flex flex-col gap-2 pt-1 border-t border-desk-border">
              <span className="text-xs font-semibold text-desk-text">
                {t('rig3dActingTitle')}
              </span>
              <div className="grid grid-cols-4 gap-1.5" data-testid="rig3d-emotion-grid">
                {CARTOON_EMOTION_IDS.map((emo) => {
                  const isActive = activeEmotion === emo;
                  return (
                    <button
                      key={emo}
                      type="button"
                      data-testid={`rig3d-emotion-${emo}`}
                      onClick={() => handleSelectEmotion(emo)}
                      className={`min-h-[30px] rounded-lg px-2 py-1 text-xs font-medium border transition-colors ${
                        isActive
                          ? 'bg-ink-brass text-desk-bg border-ink-brass font-bold'
                          : 'bg-desk-well text-desk-text border-desk-border hover:border-ink-brass'
                      }`}
                    >
                      {t(EMOTION_LABEL_KEYS[emo])}
                    </button>
                  );
                })}
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  data-testid="rig3d-speech-input"
                  value={speechText}
                  onChange={(e) => setSpeechText(e.target.value)}
                  placeholder={t('rig3dSpeechPlaceholder')}
                  className="flex-1 min-w-0 min-h-[34px] rounded-xl bg-desk-well border border-desk-border px-2.5 py-1 text-xs text-desk-text focus:outline-none focus:border-ink-brass"
                />
                <KeycapButton
                  variant={speechPlaying ? 'brass' : 'graphite'}
                  size="sm"
                  data-testid="rig3d-speech-toggle-btn"
                  onClick={handleToggleSpeechPreview}
                >
                  {speechPlaying ? t('rig3dSpeechStopBtn') : t('rig3dSpeechPlayBtn')}
                </KeycapButton>
              </div>
            </div>

            {/* TMJ Jaw Slider */}
            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-medium text-desk-text">
                <span>{t('rig3dJawLabel')}</span>
                <span className="font-mono text-ink-brass">{jawOpen.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={jawOpen}
                data-testid="rig3d-slider-jaw"
                onChange={(e) => handleJawChange(Number(e.target.value))}
                className="w-full accent-ink-brassBright cursor-pointer"
              />
            </label>

            {/* 64 FACS / PSD Selector + Slider */}
            <div className="flex flex-col gap-2">
              <label className="flex flex-col gap-1">
                <span className="text-xs font-medium text-desk-text">
                  {t('rig3dFacsSelectLabel')}
                </span>
                <select
                  data-testid="rig3d-facs-select"
                  value={selectedFacs}
                  onChange={(e) => setSelectedFacs(e.target.value as FacsMorphName)}
                  className="min-h-[38px] rounded-xl bg-desk-well border border-desk-border px-3 py-1.5 text-xs font-mono text-desk-text focus:outline-none focus:border-ink-brass"
                >
                  {FACS_MORPH_OPTIONS.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs font-medium text-desk-text">
                  <span>{t('rig3dFlexionLabel')}</span>
                  <span className="font-mono text-ink-brass">{activeFacsValue.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={activeFacsValue}
                  data-testid="rig3d-slider-flexion"
                  onChange={(e) => handleFlexionMorphChange(Number(e.target.value))}
                  className="w-full accent-ink-brassBright cursor-pointer"
                />
              </label>
            </div>

            {/* Two-Bone Arm IK Reach */}
            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-medium text-desk-text">
                <span>{t('rig3dIkReachLabel')}</span>
                <span className="font-mono text-ink-brass">{ikArmReach.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={ikArmReach}
                data-testid="rig3d-slider-ik"
                onChange={(e) => handleIkReachChange(Number(e.target.value))}
                className="w-full accent-ink-brassBright cursor-pointer"
              />
            </label>

            {/* Volume-Preserving Squash & Stretch */}
            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-medium text-desk-text">
                <span>{t('rig3dSquashLabel')}</span>
                <span className="font-mono text-ink-brass">{squashSy.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={0.65}
                max={1.45}
                step={0.01}
                value={squashSy}
                data-testid="rig3d-slider-squash"
                onChange={(e) => handleSquashChange(Number(e.target.value))}
                className="w-full accent-ink-brassBright cursor-pointer"
              />
            </label>
          </div>
        </aside>
      </div>
    </div>
  );
}

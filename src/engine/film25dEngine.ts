import type {
  ArticulatedPoseSnapshot,
  CatalogPropId,
  CinemaLookId,
  ExtendedPropContinuitySnapshot,
  FilmActionId,
  FilmActor,
  FilmEmotionId,
  FilmGestureMode,
  FilmProjectGraph,
  FilmPropId,
  FilmShot,
  FilmStyleTag,
  FilmTransitionKind,
  FilmWorldConfig,
  GestureOverlayId,
  LivePerformanceOverride,
  MotionPathProfile,
  PropSocketId,
  SceneBoundaryState,
  SceneColliderSpec,
  ShotActorTrack,
  ShotFraming,
  StanceGaitId,
  StyleDNA,
  TimingEnvelopeSample,
  VisemeId,
  WeatherKind,
  WorldSetId,
} from '../types/film';
import type {
  CustomMouthKey,
  FacialArchetypeProfile,
} from '../types/masterRig';
import { evaluateUniversalCreatureMesh, UNIVERSAL_CREATURE_CATALOG, type UniversalActionId } from './universalCreatureRig';
import { MasterRigRuntimeCache, renderMasterRigCharacter } from './viewRigBlender';
import type { DirectedShotPlan } from './aiStudioClient';
import { makeId } from './db';
import {
  sampleMotionCaptureTrack,
  sampleVoiceLipSync,
  textDialogueToViseme,
} from './filmMocapLipSync';
import { evaluateDeterministicVerletRibbon, type VerletCapsule } from './verletPhysics';
import type { AutoSecondaryChainSpec } from './autoRigSetupEngine';
import {
  drawCharacterFacialActing,
  easeOutCubic,
  evalNaturalFootRoll,
  evaluateFacialMicroLife,
  evalWilliamsHipBounce,
  evalWilliamsLeg,
  organicBreathCurve,
  renderMultiLayerRiggedCharacter,
  type ArticulatedCartoonPose,
  type RiggedIKOverrides,
} from './cartoonMotionEngine';
import {
  rasterizeSkinnedMeshToRgba,
  type FaceRuntimeCpuParams,
  type KlausLightConfig,
} from './cpuRasterizer';
import {
  evaluateArchetypeSilhouetteMesh,
  evaluateConformingSkinnedMesh,
  type ArticulatedPoseLimits,
  type DynamicPropArmState,
  type ExtendedRiggedIKOverrides,
} from './dualQuatSkinning';
import { getOrComputeCharacterSourcePixels } from './webglResourcePool';
import { getOrBuildCachedRigPack } from './characterIntakeEngine';
import {
  getCanvasRevision,
  SQUASH_SPEC,
  type GpuBoneTransform2D,
} from './renderParitySpec';
import { getLiveDeviceProfile } from './deviceTierEngine';
import {
  FACIAL_FRAME_BLOCK_FLOATS,
  createFacialActingState,
  dispatchLegacyPuppetMouthActing,
  evaluateFaceRuntimeStateZeroGC,
  type FacialActingState,
  type FacialStepFps,
} from './facialActingEngine';
import { buildFaceBlendshapeBank, type FaceBlendshapeBank } from './faceBlendshapeEngine';
import type { ConformingSkinnedMesh } from './conformingMeshEngine';
import type { FaceAuxAtlasData } from './eyeLayerInpaint';
import {
  SCENE_OPTICS_BLOCK_FLOATS,
  packSceneOpticsBlock,
  type PracticalLightEmitter,
} from './level1RelightingPass';
import { L2_MAX_PRACTICAL_LIGHTS_PER_PIXEL } from './level2StylizationPass';
import {
  getWebGL2MasterRenderTargets,
  renderSceneGraphPass1To4,
  renderSkinnedMeshWithWebGL2,
  type SceneGraphActorDrawDescriptor,
  type SceneGraphPassResources,
} from './webglSkinnedRenderer';
import type { RiggedCharacterPack } from './skeletonSkinEngine';
import {
  getCachedSampleHeroCanvas,
  preloadSampleHeroCanvas,
  SAMPLE_HERO_NAME_TR,
} from './sampleHeroAsset';
import {
  blendCrossShotContinuityInPlace,
  computeSteppedPoseCacheKey,
  evaluateOverlapChainScrubDeterministic,
  resolveShotCadenceAndTime,
  type OverlapCascadeOutput,
} from './timingRhythmEngine';
import {
  evaluateActingChoreography,
  evaluateFacialCueEvent,
} from './actingChoreographyEngine';
import type { CreatureBoneDeltaMap } from './nonHumanoidActingMap';
import {
  drawPropPrimitivesCanvas2D,
  evaluatePropWorldState,
  isSocketReserved,
  type PropDrawPrimitive,
  type PropWorldEvaluationResult,
  type RainDeflectionCapsule,
} from './propInteractionEngine';
import {
  buildGlobalDepthBuckets,
  computeHeightAwareEyeLine,
  solveMultiActorCapsulesAndContacts,
  sortDepthBucketsGlobal,
  type ActorCapsuleState,
  type DepthBucketEntry,
  type MultiActorActorCorrection,
  type NeighborBodyCapsule,
} from './multiActorInteractionEngine';
import {
  buildTerrainField25D,
  computeBilateralGroundCompensation,
  createFootDecalRingBuffer,
  evaluateSceneColliderInteraction,
  isPointInPuddleMask,
  reconstructActiveDecalsAtTime,
  resolveGroundSurfaceAt,
  sampleWindGustField,
  type EvaluatedSceneColliderOutput,
  type SceneColliderDepthSlice,
} from './environmentPhysicsEngine';

import {
  buildWorldSetVramManifest,
  getWorldSet25DSpec,
  renderWorldSet25DLayerCanvas2D,
  resolveStyleDnaWorldProfile,
  resolveWorldModeFromConfig,
  type StyleDnaWorldMode,
} from './worldSet25dEngine';
import {
  getSharedWorldVramGovernor,
  type WorldVramGovernor,
} from './worldVramGovernor';
import {
  ParticlePoolSoA,
  evaluateAtmosphericVfxAtTime,
  renderAtmosphericVfxCanvas2D,
  type AtmosphericVfxFrameSummary,
  type RainDeflectionCapsule as VfxRainDeflectionCapsule,
} from './atmosphericVfxEngine';
import {
  evaluateCameraTransition,
  packTransitionUniforms,
  renderCameraTransitionCanvas2D,
} from './cinemaCameraPhysics';
import {
  compositeAdditiveHalSprite,
  compositePremultipliedActor,
  compositePremultipliedCastShadow,
  compositePremultipliedPuddleReflection,
} from './frameComposite';

export { blendCrossShotContinuityInPlace } from './timingRhythmEngine';

const _lastPinnedWorldSetByGovernor = new WeakMap<WorldVramGovernor, string>();
const _filmAtmosphericVfxPool = new ParticlePoolSoA(2);
const _filmAtmosphericVfxSummary: AtmosphericVfxFrameSummary = {
  activeCount: 0,
  capacity: 700,
  deflectedCount: 0,
  godRayIntensity: 0,
  mistOpacity: 0,
  lightningFlash: 0,
  weatherKind: 'none',
};

// ============================================================================
// 1. AUTOMATIC STYLE-DNA EXTRACTOR (Adapts world, lighting & shading to ANY art!)
// ============================================================================

function rgbToHex(r: number, g: number, b: number): string {
  return (
    '#' +
    [r, g, b]
      .map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0'))
      .join('')
      .toUpperCase()
  );
}

export const DEFAULT_STYLE_DNA: StyleDNA = {
  palette: ['#2B2622', '#E54D2E', '#D99B26', '#FAF3E4', '#4A5568'],
  inkColor: '#1C1917',
  accentColor: '#E54D2E',
  paperBaseColor: '#FAF3E4',
  warmTemp: 0.35,
  contrast: 0.78,
  lineWeightPx: 3.4,
  styleTag: 'ink-watercolor',
};

/** Pure pixel analyzer: extracts StyleDNA from any RGBA drawing buffer (testable in Node & Browser!) */
export function extractStyleDNAFromPixels(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): StyleDNA {
  const total = width * height;
  if (total === 0) return DEFAULT_STYLE_DNA;

  const buckets = new Map<string, { count: number; r: number; g: number; b: number; sat: number }>();
  let opaqueCount = 0;
  let darkInkCount = 0;
  let edgeCount = 0;
  let sumWarmth = 0;
  let sumLum = 0;
  let sumLumSq = 0;
  let highSatCount = 0;
  let lightFillR = 0;
  let lightFillG = 0;
  let lightFillB = 0;
  let lightFillCount = 0;

  const stride = Math.max(1, Math.floor(Math.sqrt(total / 4096)));

  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const idx = (y * width + x) * 4;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      const a = rgba[idx + 3];
      if (a < 140) continue;

      if (r > 175 && g > 160 && b > 140) {
        lightFillR += r;
        lightFillG += g;
        lightFillB += b;
        lightFillCount++;
      }

      // Ignore pure paper background pixels for palette clustering
      if (r > 240 && g > 236 && b > 224) continue;

      opaqueCount++;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumLum += lum;
      sumLumSq += lum * lum;
      sumWarmth += (r - b) / 255;

      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      if (sat > 0.45) highSatCount++;
      if (lum < 68) darkInkCount++;

      // Simple local gradient edge check for line-weight estimation
      if (x + stride < width) {
        const nIdx = (y * width + x + stride) * 4;
        const nLum = 0.299 * rgba[nIdx] + 0.587 * rgba[nIdx + 1] + 0.114 * rgba[nIdx + 2];
        if (Math.abs(lum - nLum) > 55) edgeCount++;
      }

      const qr = Math.round(r / 32) * 32;
      const qg = Math.round(g / 32) * 32;
      const qb = Math.round(b / 32) * 32;
      const key = `${qr},${qg},${qb}`;
      const prev = buckets.get(key);
      if (prev) {
        prev.count++;
      } else {
        buckets.set(key, { count: 1, r: qr, g: qg, b: qb, sat });
      }
    }
  }

  if (opaqueCount < 8) return DEFAULT_STYLE_DNA;

  const meanLum = sumLum / opaqueCount;
  const variance = Math.max(0, sumLumSq / opaqueCount - meanLum * meanLum);
  const contrast = Math.min(1, Math.sqrt(variance) / 88);
  const warmTemp = Math.max(-1, Math.min(1, (sumWarmth / opaqueCount) * 2.2));
  const inkRatio = darkInkCount / opaqueCount;
  const satRatio = highSatCount / opaqueCount;
  const edgeRatio = edgeCount / opaqueCount;

  const sorted = [...buckets.values()].sort((a, b) => b.count - a.count);
  const palette = sorted.slice(0, 5).map((b) => rgbToHex(b.r, b.g, b.b));
  const darkest = [...sorted].sort((a, b) => a.r + a.g + a.b - (b.r + b.g + b.b))[0];
  const mostVibrant = [...sorted].sort((a, b) => b.sat * Math.sqrt(b.count) - a.sat * Math.sqrt(a.count))[0];

  let styleTag: FilmStyleTag = 'ink-watercolor';
  if (satRatio < 0.08 && inkRatio > 0.25) styleTag = 'sketch';
  else if (satRatio > 0.34 && contrast > 0.55) styleTag = 'anime-cel';
  else if (warmTemp > 0.18 && contrast < 0.65) styleTag = 'storybook';

  const lineWeightPx = Math.max(1.8, Math.min(5.8, 2.2 + edgeRatio * 9 + inkRatio * 2.2));
  const paperBaseColor =
    lightFillCount > 0
      ? rgbToHex(
          lightFillR / lightFillCount,
          lightFillG / lightFillCount,
          lightFillB / lightFillCount
        )
      : '#FAF3E4';

  return {
    palette: palette.length >= 3 ? palette : DEFAULT_STYLE_DNA.palette,
    inkColor: darkest && darkest.r + darkest.g + darkest.b < 240 ? rgbToHex(darkest.r, darkest.g, darkest.b) : '#1C1917',
    accentColor: mostVibrant && mostVibrant.sat > 0.2 ? rgbToHex(mostVibrant.r, mostVibrant.g, mostVibrant.b) : '#E54D2E',
    paperBaseColor,
    warmTemp: Number(warmTemp.toFixed(2)),
    contrast: Number(contrast.toFixed(2)),
    lineWeightPx: Number(lineWeightPx.toFixed(1)),
    styleTag,
  };
}

export function extractStyleDNAFromCanvas(source: HTMLCanvasElement | ImageBitmap): StyleDNA {
  const c = document.createElement('canvas');
  c.width = 96;
  c.height = 96;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(source, 0, 0, 96, 96);
  const data = ctx.getImageData(0, 0, 96, 96).data;
  return extractStyleDNAFromPixels(data, 96, 96);
}

// ============================================================================
// 2. NATURAL-LANGUAGE FILM DIRECTOR COMPILER (Turkish & English -> FilmGraph IR)
// ============================================================================

export interface DirectorPreset {
  id: string;
  labelTr: string;
  labelEn: string;
  prompt: string;
}

export const DIRECTOR_PRESETS: DirectorPreset[] = [
  {
    id: 'rainy-letter',
    labelTr: 'Yağmurlu Sokak & Parlayan Mektup (3 Plan)',
    labelEn: 'Rainy Alley & Glowing Letter (3 Shots)',
    prompt:
      "Yağmurlu akşam sokağı. Karakter soldan yorgun adımlarla girer, sokak lambasının altında durur. Yerdeki parlayan mektubu görünce şaşırır, eğilip alır. Kamera yüzüne yaklaşır, şimşek çakar, gülümseyip 'Sonunda buldum!' der.",
  },
  {
    id: 'golden-hill',
    labelTr: 'Gün Batımı Tepesi & Rüzgâr (3 Plan)',
    labelEn: 'Golden Sunset Hill & Wind (3 Shots)',
    prompt:
      "Gün batımı rüzgarlı tepe. Karakter tepeden koşarak gelir, rüzgarda durup ufka bakar. Sevinçle zıplar ve kameraya el sallar. Yakın çekimde mutlu gülümseyerek 'İşte başlıyoruz!' der.",
  },
  {
    id: 'moonlit-forest',
    labelTr: 'Ay Işıklı Orman & Fener (3 Plan)',
    labelEn: 'Moonlit Forest & Lantern (3 Shots)',
    prompt:
      "Ay ışıklı büyülü orman. Karakter elinde fenerle yavaşça yürür. Karanlıkta bir ses duyup şaşırır. Kamera yüzüne yaklaşır, kararlı bakışla 'Korkmuyorum, devam!' der.",
  },
  {
    id: 'snowy-lantern',
    labelTr: 'Karlı Gece Sokağı & Sıcak Fener (3 Plan)',
    labelEn: 'Snowy Night Street & Warm Lantern (3 Shots)',
    prompt:
      "Karlı akşam sokağı. Karakter elinde fenerle yavaşça yürür. Gökyüzüne bakıp sevinçle zıplar. Yakın çekimde gülümseyerek 'Kar yağıyor!' der.",
  },
];

const SNOW_RE = /(^|[\s.,!?])kar(lı|la| yağ| tanesi|[\s.,!?]|$)|snow/;

function detectWorldFromText(low: string): { setId: WorldSetId; weather: WeatherKind } {
  const hasRain = /yağmur|rain|fırtına|storm/.test(low);
  const hasSnow = SNOW_RE.test(low);
  if (/uzay|gezegen|galaksi|nebula|astronot|\bspace\b|cosmic/.test(low)) {
    return { setId: 'cosmic-nebula', weather: hasSnow ? 'snow' : 'none' };
  }
  if (/konser|spot\s*ışık|sahne\s*ışık|\bconcert\b/.test(low)) {
    return { setId: 'concert-stage', weather: 'none' };
  }
  if (/kanyon|kovalama|\bcanyon\b|\bchase\b/.test(low)) {
    return { setId: 'canyon-chase', weather: 'wind-leaves' };
  }
  if (/orman|forest|ağaç|ay ışık|ay ışığ|moon|ateşböce|firefl|gece orman/.test(low)) {
    return { setId: 'moonlit-forest', weather: hasRain ? 'rain' : hasSnow ? 'snow' : 'fireflies' };
  }
  if (/gün batım|sunset|tepe|hill|rüzgar|rüzgâr|wind|çayır|yaprak|güneş|golden/.test(low)) {
    return { setId: 'golden-hill', weather: hasSnow ? 'snow' : hasRain ? 'rain' : 'wind-leaves' };
  }
  if (hasSnow && !hasRain) {
    return { setId: 'rainy-alley', weather: 'snow' };
  }
  return {
    setId: 'rainy-alley',
    weather: 'rain',
  };
}

function stripQuotedText(low: string): string {
  return low.replace(/['"“”«][^'"“”»]*['"“”»]/g, ' ');
}

function detectActionFromClause(low: string, fallback: FilmActionId): FilmActionId {
  const body = stripQuotedText(low);
  const hasQuote = /['"“”«][^'"“”»]{2,}['"“”»]/.test(low);
  const hasWalkVerb =
    /yürü|girer|gelir|ilerle|\bwalk\b|\bwalks\b|\bwalking\b|\benter\b|\benters\b|\bstroll\b|\bmarch\b/.test(
      body
    );

  if (/koş|\brun\b|\bruns\b|\brunning\b|\bsprint/.test(body)) return 'run';
  if (/zıpla|jump|sıçra/.test(body) || (/sevinçle/.test(body) && !hasWalkVerb)) return 'jump-joy';
  if (/eğil|diz çök|yerden|pick\s*up|kneel/.test(body)) return 'kneel-pickup';
  if (/el salla|\bwave\b|\bwaves\b|selam/.test(body)) return 'wave';
  if (/şaşır|irkil|surpris|gözleri büyü|şok/.test(body)) return 'surprise';
  if (hasWalkVerb) {
    return /yorgun|yavaş|tired|slow/.test(body) ? 'walk-tired' : 'walk-hero';
  }
  if (/(^|\s)der([\s.,!?]|$)|söyler|konuş|speak|say|bağır|fısılda/.test(body) || hasQuote) {
    return 'talk-hero';
  }
  if (/yorgun|yavaş|tired|slow/.test(body)) return 'walk-tired';
  return fallback;
}

function detectEmotionFromClause(low: string, fallback: FilmEmotionId): FilmEmotionId {
  const body = stripQuotedText(low);
  if (/şaşır|şok|surpris|gözleri büyü/.test(body)) return 'surprised';
  if (/gülümse|mutlu|sevinç|happy|smile|joy/.test(body)) return 'happy';
  if (/kız|öfke|angry|sinir/.test(body)) return 'angry';
  if (/kararlı|cesur|korkmuy|determin|brave/.test(body)) return 'determined';
  if (/yorgun|üzgün|tired|sad/.test(body)) return 'tired';
  return fallback;
}

function detectPropFromText(low: string): FilmPropId {
  const body = stripQuotedText(low);
  if (/mektu[pb]|zarf|letter|envelope/.test(body)) return 'glowing-letter';
  if (/fener|lantern|ışık tut/.test(body)) return 'lantern';
  if (/şemsiye|umbrella/.test(body)) return 'umbrella';
  return 'none';
}

function splitSingleSentenceClausesOutsideQuotes(
  sentence: string,
  actionRe: RegExp
): string[] {
  const parts: string[] = [];
  let cur = '';
  let quoteChar: string | null = null;
  const closeMap: Record<string, string> = { '"': '"', "'": "'", '“': '”', '«': '»' };

  for (let i = 0; i < sentence.length; i++) {
    const ch = sentence[i];
    if (quoteChar) {
      cur += ch;
      if (ch === closeMap[quoteChar]) quoteChar = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '“' || ch === '«') {
      quoteChar = ch;
      cur += ch;
      continue;
    }
    if (ch === ',') {
      if (cur.trim().length > 4) parts.push(cur.trim());
      cur = '';
      continue;
    }
    const rest = sentence.slice(i);
    const conj = rest.match(/^\s+(?:ve|sonra|ardından|and|then)\s+/i);
    if (conj) {
      if (cur.trim().length > 4) parts.push(cur.trim());
      cur = '';
      i += conj[0].length - 1;
      continue;
    }
    cur += ch;
  }
  if (cur.trim().length > 4) parts.push(cur.trim());

  const meaningful = parts.filter(
    (p) => actionRe.test(p.toLowerCase()) || /['"“”«][^'"“”»]{2,}['"“”»]/.test(p)
  );
  return meaningful.length >= 2 ? meaningful : [];
}

function detectExplicitWorldOverride(
  low: string,
  baseWorld: FilmWorldConfig
): Partial<FilmWorldConfig> | undefined {
  if (baseWorld.setId === 'custom') return undefined;
  const body = stripQuotedText(low);
  const hasRain = /yağmur|rain|fırtına|storm/.test(body);
  const hasSnow = SNOW_RE.test(body);
  const hasWind = /rüzgar|rüzgâr|wind|yaprak/.test(body);
  const hasFireflies = /ateşböce|firefl/.test(body);

  let nextSet: WorldSetId | null = null;
  if (/uzay|gezegen|galaksi|nebula|astronot|\bspace\b|cosmic/.test(body)) nextSet = 'cosmic-nebula';
  else if (/konser|spot\s*ışık|sahne\s*ışık|\bconcert\b/.test(body)) nextSet = 'concert-stage';
  else if (/kanyon|kovalama|\bcanyon\b|\bchase\b/.test(body)) nextSet = 'canyon-chase';
  else if (/orman|forest|ağaç|ay ışık|ay ışığ|moon|gece orman/.test(body) || hasFireflies) {
    nextSet = 'moonlit-forest';
  } else if (/gün batım|sunset|tepe|hill|çayır|golden/.test(body)) {
    nextSet = 'golden-hill';
  } else if (/sokak|alley|şehir|city/.test(body) || (hasRain && baseWorld.setId !== 'cosmic-nebula')) {
    nextSet = 'rainy-alley';
  }

  let nextTod: FilmWorldConfig['timeOfDay'] | undefined;
  if (/gün batım|sunset|akşam/.test(body)) nextTod = 'sunset';
  else if (/gece|night|ay ışık|moonlit|karanlık/.test(body)) nextTod = 'night';
  else if (/gündüz|sabah|daylight|sunny/.test(body)) nextTod = 'day';

  let nextWeather: WeatherKind | null = null;
  if (hasSnow && !hasRain) nextWeather = 'snow';
  else if (hasRain) nextWeather = 'rain';
  else if (hasFireflies) nextWeather = 'fireflies';
  else if (hasWind) nextWeather = 'wind-leaves';
  else if (nextSet && nextSet !== baseWorld.setId) {
    nextWeather =
      nextSet === 'moonlit-forest'
        ? 'fireflies'
        : nextSet === 'golden-hill' || nextSet === 'canyon-chase'
          ? 'wind-leaves'
          : nextSet === 'rainy-alley'
            ? 'rain'
            : 'none';
  }

  const override: Partial<FilmWorldConfig> = {};
  if (nextSet && nextSet !== baseWorld.setId) {
    override.setId = nextSet;
    override.horizonY =
      nextSet === 'golden-hill'
        ? 0.56
        : nextSet === 'cosmic-nebula'
          ? 0.62
          : nextSet === 'concert-stage' || nextSet === 'canyon-chase'
            ? 0.6
            : 0.58;
    override.lightAngleDeg = nextSet === 'golden-hill' || nextSet === 'canyon-chase' ? -35 : 22;
    override.windStrength =
      nextSet === 'golden-hill'
        ? 0.55
        : nextSet === 'canyon-chase'
          ? -0.72
          : nextSet === 'cosmic-nebula'
            ? -0.18
            : -0.32;
  }
  if (nextWeather && nextWeather !== baseWorld.weather) {
    override.weather = nextWeather;
    override.weatherIntensity = nextWeather === 'none' ? 0 : 0.68;
  }
  if (nextTod && nextTod !== baseWorld.timeOfDay) {
    override.timeOfDay = nextTod;
  }
  return Object.keys(override).length > 0 ? override : undefined;
}

function extractDialogue(text: string): string {
  const m = text.match(/['"“”«]([^'"“”»]{2,90})['"“”»]/);
  return m ? m[1].trim() : '';
}

function makeCameraForFraming(framing: ShotFraming, startX: number, endX: number): FilmShot['camera'] {
  if (framing === 'closeup') {
    // True chest-shoulder-head close-up lens (feet pushed cleanly below bottom frame y > H!)
    return {
      fromX: (endX - 0.5) * 0.45,
      fromY: 0.14,
      fromZoom: 2.32,
      toX: (endX - 0.5) * 0.45,
      toY: 0.17,
      toZoom: 2.62,
      tiltDeg: -1.5,
      dofStrength: 0.78,
      handheld: 0.3,
    };
  }
  if (framing === 'medium') {
    return {
      fromX: (startX - 0.5) * 0.35,
      fromY: 0.04,
      fromZoom: 1.32,
      toX: (endX - 0.5) * 0.35,
      toY: 0.06,
      toZoom: 1.54,
      tiltDeg: 0,
      dofStrength: 0.45,
      handheld: 0.25,
    };
  }
  if (framing === 'low-angle') {
    return {
      fromX: (startX - 0.5) * 0.25,
      fromY: 0.04,
      fromZoom: 1.15,
      toX: (endX - 0.5) * 0.25,
      toY: -0.02,
      toZoom: 1.38,
      tiltDeg: -4.5,
      dofStrength: 0.5,
      handheld: 0.35,
    };
  }
  return {
    fromX: -0.08,
    fromY: 0,
    fromZoom: 1.0,
    toX: 0.06,
    toY: -0.02,
    toZoom: 1.12,
    tiltDeg: 0,
    dofStrength: 0.22,
    handheld: 0.2,
  };
}

/**
 * Compiles a natural-language Turkish or English movie description into a deterministic,
 * editable multi-shot FilmProjectGraph (Wide -> Medium -> Close-Up cinema grammar!).
 */
export function compileDirectorPromptToFilmGraph(
  prompt: string,
  baseActor?: FilmActor,
  baseWorld?: Partial<FilmWorldConfig>
): FilmProjectGraph {
  const clean = prompt.trim() || DIRECTOR_PRESETS[0].prompt;
  const lowAll = clean.toLowerCase();
  const { setId, weather } = detectWorldFromText(lowAll);
  const globalProp = detectPropFromText(lowAll);

  const rawSentences = clean
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 4);

  const ACTION_BEAT_RE =
    /(girer|yürür|koşar|zıplar|şaşır|eğil|alır|der|gülümse|bakar|çıkar|gider|gelir|bulur|açar|oynar|döner|uçar|düşer|görür|tırman|tutar|yakar|bekler|ilerler|durur|kalkar|oturur|atar|atlar|sallar|uzanır|sevinir|ağlar|söyler|dinler|walk|run|jump|smile|say|step|steps|open|opens|find|finds|climb|climbs|leave|leaves|enter|enters|wait|waits|turn|turns|fly|flies|fall|falls|look|looks|pick|picks|hold|holds|wave|waves|dance|dances)/;
  const beats: string[] = [];
  for (const s of rawSentences) {
    const low = s.toLowerCase();
    const isPureSetting =
      beats.length === 0 &&
      rawSentences.length >= 4 &&
      s.length < 44 &&
      !ACTION_BEAT_RE.test(low);
    if (isPureSetting) continue;
    beats.push(s);
  }

  const keepCustom = baseWorld?.setId === 'custom' && Boolean(baseWorld?.customBgBlobKey);
  const world: FilmWorldConfig = {
    setId: keepCustom ? 'custom' : setId,
    customBgBlobKey: baseWorld?.customBgBlobKey ?? null,
    decomposedBg: baseWorld?.decomposedBg ?? null,
    horizonY:
      setId === 'golden-hill'
        ? 0.56
        : setId === 'cosmic-nebula'
          ? 0.62
          : setId === 'concert-stage' || setId === 'canyon-chase'
            ? 0.6
            : 0.58,
    weather,
    weatherIntensity: weather === 'none' ? 0 : 0.68,
    windStrength:
      setId === 'golden-hill'
        ? 0.55
        : setId === 'canyon-chase'
          ? -0.72
          : setId === 'cosmic-nebula'
            ? -0.18
            : -0.32,
    klausLighting: baseWorld?.klausLighting ?? true,
    cinemaGrade: baseWorld?.cinemaGrade ?? true,
    cinemaLook: baseWorld?.cinemaLook ?? 'natural',
    letterbox: baseWorld?.letterbox ?? true,
    grainStrength: baseWorld?.grainStrength ?? 0.35,
    lightAngleDeg: setId === 'golden-hill' || setId === 'canyon-chase' ? -35 : 22,
    harmonizeToStyleDna: baseWorld?.harmonizeToStyleDna ?? true,
  };

  interface CompiledBeatInput {
    text: string;
    forcedFraming?: ShotFraming;
    forcedAction?: FilmActionId;
    forcedDialogue?: string;
    forcedEmotion?: FilmEmotionId;
  }

  let beatInputs: CompiledBeatInput[];
  if (beats.length >= 2) {
    beatInputs = beats.slice(0, 4).map((text) => ({ text }));
  } else {
    const single = beats[0] ?? clean;
    const subClauses = splitSingleSentenceClausesOutsideQuotes(single, ACTION_BEAT_RE);
    if (subClauses.length >= 2) {
      beatInputs = subClauses.slice(0, 4).map((text) => ({ text }));
    } else {
      const lowSingle = single.toLowerCase();
      const singleAction = detectActionFromClause(lowSingle, 'walk-hero');
      const singleEmotion = detectEmotionFromClause(lowSingle, 'neutral');
      const singleDialogue = extractDialogue(single);
      const isLocomotion =
        singleAction === 'walk-hero' || singleAction === 'walk-tired' || singleAction === 'run';
      beatInputs = [
        {
          text: single,
          forcedFraming: 'wide',
          forcedAction: isLocomotion ? singleAction : singleAction === 'talk-hero' ? 'walk-hero' : singleAction,
          forcedDialogue: '',
          forcedEmotion: singleEmotion,
        },
        {
          text: `${stripQuotedText(single).trim() || single}`,
          forcedFraming: 'medium',
          forcedAction:
            singleAction === 'run'
              ? 'walk-hero'
              : singleAction === 'jump-joy'
                ? 'wave'
                : 'idle-breathe',
          forcedDialogue: '',
          forcedEmotion: singleEmotion === 'neutral' ? 'determined' : singleEmotion,
        },
        {
          text: single,
          forcedFraming: 'closeup',
          forcedAction: singleDialogue
            ? isLocomotion
              ? singleAction
              : 'talk-hero'
            : singleAction === 'run' || singleAction === 'walk-hero' || singleAction === 'walk-tired'
              ? 'idle-breathe'
              : singleAction,
          forcedDialogue: singleDialogue,
          forcedEmotion: singleDialogue && singleEmotion === 'neutral' ? 'happy' : singleEmotion,
        },
      ];
    }
  }

  const shots: FilmShot[] = beatInputs.map((beat, idx) => {
    const text = beat.text;
    const low = text.toLowerCase();
    const isFirst = idx === 0;
    const isLast = idx === beatInputs.length - 1;
    const dialogue =
      beat.forcedDialogue !== undefined ? beat.forcedDialogue : extractDialogue(text);
    const hasLightning = /şimşek|gök gürl|lightning|thunder/.test(stripQuotedText(low));
    const shotProp =
      detectPropFromText(low) !== 'none'
        ? detectPropFromText(low)
        : idx >= 1
          ? globalProp
          : globalProp === 'lantern' || globalProp === 'umbrella'
            ? globalProp
            : 'none';

    let framing: ShotFraming = beat.forcedFraming ?? (isFirst ? 'wide' : isLast ? 'closeup' : 'medium');
    if (!beat.forcedFraming) {
      if (/yakın|close\s*up|yüzüne/.test(low)) framing = 'closeup';
      else if (/geniş|wide|uzak/.test(low)) framing = 'wide';
      else if (/alttan|alt açı|low\s*angle|kahraman/.test(low)) framing = 'low-angle';
    }

    const action =
      beat.forcedAction ??
      detectActionFromClause(
        low,
        isFirst ? 'walk-tired' : isLast && dialogue ? 'talk-hero' : 'surprise'
      );
    const emotion =
      beat.forcedEmotion ??
      detectEmotionFromClause(
        low,
        action === 'walk-tired'
          ? 'tired'
          : action === 'surprise' || action === 'kneel-pickup'
            ? 'surprised'
            : action === 'jump-joy' || dialogue
              ? 'happy'
              : 'neutral'
      );

    const startX = isFirst ? 0.16 : idx === 1 ? 0.48 : 0.52;
    const endX = isFirst ? 0.48 : idx === 1 ? 0.52 : 0.52;
    const startY = isFirst ? 0.79 : 0.8;
    const endY = isFirst ? 0.8 : 0.81;

    const motionPath =
      action === 'walk-tired' || action === 'walk-hero' || action === 'run'
        ? [
            { x: startX, y: startY },
            { x: (startX + endX) / 2, y: (startY + endY) / 2 - 0.01 },
            { x: endX, y: endY },
          ]
        : [{ x: endX, y: endY }];

    const headAngleX =
      framing === 'closeup'
        ? dialogue
          ? 16
          : -14
        : action === 'surprise'
          ? 24
          : isFirst
            ? 14
            : -10;

    const timingMode =
      action === 'run' || action === 'jump-joy'
        ? 'hybrid-12-24'
        : framing === 'closeup'
          ? 'hybrid-12-24'
          : 'on2s-12fps';

    const titlePrefix = `Plan ${idx + 1}`;
    const framingTag =
      framing === 'wide'
        ? 'Geniş'
        : framing === 'closeup'
          ? 'Yakın'
          : framing === 'low-angle'
            ? 'Alt Açı'
            : 'Orta';
    const worldOverride =
      beatInputs.length >= 2 ? detectExplicitWorldOverride(low, world) : undefined;

    return {
      id: makeId('sht'),
      title: `${titlePrefix} · ${framingTag}`,
      durationSec: dialogue ? 3.2 : isFirst ? 2.8 : 2.5,
      framing,
      timingMode,
      action,
      emotion,
      prop: shotProp,
      headAngleX,
      motionPath,
      lookAt:
        action === 'kneel-pickup'
          ? { x: endX + 0.12, y: 0.86 }
          : framing === 'closeup'
            ? { x: 0.5, y: 0.44 }
            : { x: Math.min(0.86, endX + 0.22), y: 0.54 },
      dialogue,
      lightningAtSec: hasLightning ? 0.75 : null,
      ...(worldOverride ? { worldOverride } : {}),
      camera: makeCameraForFraming(framing, startX, endX),
      transition: idx === 0 ? 'cut' : isLast ? 'dissolve' : 'cut',
    };
  });

  const actor: FilmActor = baseActor ?? {
    id: makeId('act'),
    name: SAMPLE_HERO_NAME_TR,
    sourceBlobKey: null,
    sourceW: 542,
    sourceH: 640,
    styleDna: DEFAULT_STYLE_DNA,
    rigidHeadEndY: 0.31,
    secondaryPhysics: false,
    scale: 1,
  };

  return {
    version: '2.5d-v1',
    prompt: clean,
    actor,
    world,
    shots,
    foleyEnabled: true,
    musicBedEnabled: true,
  };
}

/** 1-Sentence Surgical Shot Revision: patches ONLY the active shot without touching other shots! */
export function patchShotFromRevisionPrompt(shot: FilmShot, instruction: string): FilmShot {
  const low = instruction.toLowerCase();
  const next: FilmShot = {
    ...shot,
    camera: { ...shot.camera },
    motionPath: shot.motionPath.map((p) => ({ ...p })),
  };

  if (/yavaş|slow|dramatik|uzat/.test(low)) {
    next.durationSec = Math.min(6.5, Number((shot.durationSec + 1.1).toFixed(1)));
  }
  if (/hızlı|fast|kısalt|tempolu/.test(low)) {
    next.durationSec = Math.max(1.4, Number((shot.durationSec - 0.8).toFixed(1)));
    next.timingMode = 'smooth-24fps';
  }
  const updateTitleFraming = (fr: ShotFraming) => {
    const label = fr === 'wide' ? 'Geniş' : fr === 'closeup' ? 'Yakın' : fr === 'low-angle' ? 'Alt Açı' : 'Orta';
    const prefix = next.title.split('·')[0]?.trim() || 'Plan';
    next.title = `${prefix} · ${label}`;
  };

  if (/yakın|close\s*up|yüz/.test(low)) {
    next.framing = 'closeup';
    updateTitleFraming('closeup');
    const end = next.motionPath[next.motionPath.length - 1] ?? { x: 0.5, y: 0.8 };
    next.camera = makeCameraForFraming('closeup', end.x, end.x);
  } else if (/geniş|wide/.test(low)) {
    next.framing = 'wide';
    updateTitleFraming('wide');
    next.camera = makeCameraForFraming('wide', 0.2, 0.5);
  } else if (/alttan|alt açı|low\s*angle/.test(low)) {
    next.framing = 'low-angle';
    updateTitleFraming('low-angle');
    next.camera = makeCameraForFraming('low-angle', 0.45, 0.5);
  }

  if (/şimşek|lightning|gök/.test(low)) next.lightningAtSec = 0.65;
  if (/şimşek.*kapat|no lightning/.test(low)) next.lightningAtSec = null;

  const newAct = detectActionFromClause(low, next.action);
  next.action = newAct;
  next.emotion = detectEmotionFromClause(low, next.emotion);

  const prop = detectPropFromText(low);
  if (prop !== 'none') next.prop = prop;
  const dlg = extractDialogue(instruction);
  if (dlg) next.dialogue = dlg;

  if (/sola bak|look left/.test(low)) next.headAngleX = -26;
  if (/sağa bak|look right/.test(low)) next.headAngleX = 26;

  return next;
}

// ============================================================================
// 3. BUILT-IN HIGH-CRAFT STUDIO HERO ACTOR CANVAS (Instant 0ms boot)
// ============================================================================

let cachedHeroActorCanvas: HTMLCanvasElement | null = null;

export function getDefaultHeroActorCanvas(): HTMLCanvasElement {
  const realMascot = getCachedSampleHeroCanvas();
  if (realMascot) return realMascot;
  void preloadSampleHeroCanvas();
  if (cachedHeroActorCanvas) return cachedHeroActorCanvas;
  const W = 640;
  const H = 760;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d')!;
  const cx = W / 2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Boots + Trousers
  ctx.fillStyle = '#332C27';
  ctx.strokeStyle = '#1C1917';
  ctx.lineWidth = 7;
  for (const s of [-1, 1]) {
    ctx.beginPath();
    ctx.moveTo(cx + s * 46, 510);
    ctx.lineTo(cx + s * 56, 636);
    ctx.lineTo(cx + s * 28, 638);
    ctx.lineTo(cx + s * 20, 514);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#D99B26';
    ctx.beginPath();
    ctx.ellipse(cx + s * 48, 650, 34, 17, s * 0.08, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#332C27';
  }

  // Coat sleeves + mittens
  ctx.strokeStyle = '#1C1917';
  ctx.lineWidth = 22;
  ctx.beginPath();
  ctx.moveTo(cx - 80, 350);
  ctx.quadraticCurveTo(cx - 140, 380, cx - 170, 340);
  ctx.moveTo(cx + 80, 350);
  ctx.quadraticCurveTo(cx + 140, 380, cx + 170, 340);
  ctx.stroke();

  ctx.strokeStyle = '#2B2622';
  ctx.lineWidth = 14;
  ctx.beginPath();
  ctx.moveTo(cx - 80, 350);
  ctx.quadraticCurveTo(cx - 140, 380, cx - 170, 340);
  ctx.moveTo(cx + 80, 350);
  ctx.quadraticCurveTo(cx + 140, 380, cx + 170, 340);
  ctx.stroke();

  ctx.fillStyle = '#F3E7D3';
  ctx.strokeStyle = '#1C1917';
  ctx.lineWidth = 6.5;
  for (const hx of [cx - 172, cx + 172]) {
    ctx.beginPath();
    ctx.arc(hx, 338, 21, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Artist coat
  ctx.fillStyle = '#26221F';
  ctx.beginPath();
  ctx.moveTo(cx - 78, 326);
  ctx.quadraticCurveTo(cx - 114, 444, cx - 96, 536);
  ctx.quadraticCurveTo(cx, 558, cx + 96, 536);
  ctx.quadraticCurveTo(cx + 114, 444, cx + 78, 326);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#D99B26';
  for (const by of [394, 434, 474]) {
    ctx.beginPath();
    ctx.arc(cx, by, 6, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = '#B8331B';
  ctx.beginPath();
  ctx.moveTo(cx + 36, 330);
  ctx.quadraticCurveTo(cx + 98, 396, cx + 72, 466);
  ctx.lineTo(cx + 38, 456);
  ctx.quadraticCurveTo(cx + 56, 392, cx + 18, 334);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#E54D2E';
  ctx.beginPath();
  ctx.roundRect(cx - 86, 296, 172, 42, 19);
  ctx.fill();
  ctx.stroke();

  // Head + Hair + Beret
  ctx.fillStyle = '#FAF3E4';
  ctx.lineWidth = 7.5;
  ctx.beginPath();
  ctx.ellipse(cx, 208, 90, 84, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#1E1B18';
  ctx.beginPath();
  ctx.arc(cx, 192, 91, Math.PI * 1.06, Math.PI * 1.94);
  ctx.quadraticCurveTo(cx + 28, 162, cx - 6, 174);
  ctx.quadraticCurveTo(cx - 52, 166, cx - 88, 182);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = '#D99B26';
  ctx.beginPath();
  ctx.ellipse(cx - 8, 126, 102, 34, -0.15, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = 'rgba(255, 248, 220, 0.32)';
  ctx.beginPath();
  ctx.ellipse(cx - 22, 118, 56, 11, -0.15, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(cx - 12, 94);
  ctx.quadraticCurveTo(cx - 6, 68, cx + 14, 72);
  ctx.stroke();

  for (const ex of [cx - 34, cx + 34]) {
    ctx.fillStyle = '#1C1917';
    ctx.beginPath();
    ctx.ellipse(ex, 204, 11, 15, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#FFFDF8';
    ctx.beginPath();
    ctx.arc(ex - 3.5, 197, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.strokeStyle = '#1C1917';
  ctx.lineWidth = 4.5;
  ctx.beginPath();
  ctx.arc(cx, 226, 15, 0.18, Math.PI - 0.18);
  ctx.stroke();

  cachedHeroActorCanvas = c;
  return c;
}

// ============================================================================
// 4. FORM-PRESERVING 2.5D ARAP + RIGIDITY + 2.5D HEAD-TURN DEFORMER
// ============================================================================

export interface CharacterPose25D {
  /** Normalized position on 3D Ground Plane */
  groundX: number;
  groundY: number;
  /** Depth perspective scale derived from groundY relative to horizon */
  depthScale: number;
  /** Rigid head rotation in radians (zero skull distortion!) */
  headTiltRad: number;
  /** True 2.5D head yaw in radians (-0.61..+0.61 => -35°..+35°) */
  headYawRad: number;
  /** Eye-lead horizontal offset normalized (-1..1), leads head turn by ~3 frames! */
  eyeLeadX: number;
  /** Eye-lead vertical offset normalized (-1..1) */
  eyeLeadY?: number;
  /** Whole-body lean / squash & stretch (volume-preserving: sx = 1/sy) */
  bodyLeanRad: number;
  chestCounterRad?: number;
  headLagY?: number;
  squashX: number;
  squashY: number;
  verticalLiftNorm: number; // jump height in normalized actor heights
  /** Articulated limb phases */
  leftArmSwing: number;
  rightArmSwing: number;
  leftArmLag?: number;
  rightArmLag?: number;
  shoulderShrugL?: number;
  shoulderShrugR?: number;
  leftLegPhase: number;
  rightLegPhase: number;
  /** Richard Williams Passing-Pose foot lift (0 = planted on ground, 0..1 = raised arc!) */
  leftFootLift: number;
  rightFootLift: number;
  /** Horizontal travel facing direction (+1 right, -1 left — eliminates backwards moonwalk!) */
  facing: 1 | -1;
  /** Speed magnitude for Smear Lines + Verlet cloth wind wake */
  velocity: number;
  /** True on exact heel-strike frame for synchronized Foot-Contact Foley & ground splashes! */
  footContact: boolean;
  /** Which foot struck the ground (-1 left, 0 both, +1 right) */
  contactSide: -1 | 0 | 1;
  /** Viseme openness 0..1 when speaking dialogue or voice audio */
  mouthOpen: number;
  /** Preston Blair 6-viseme mouth shape (closed / AA / EE / OH / OO / FV) */
  viseme: VisemeId;
  /** Natural periodic eye blink 0..1 */
  blink: number;
  /** V3 Reverse-Foot ankle roll (-1 push-off .. 0 flat .. +1 heel-strike) */
  leftFootRoll?: number;
  rightFootRoll?: number;
  /** V3 Relaxed wrist follow-through in radians */
  leftWristLag?: number;
  rightWristLag?: number;
  /** Upper-body gesture mode ('none' | 'wave' | 'handsUp' | 'surprise') */
  gestureMode?: FilmGestureMode;
  /** Exact distance-locked walk/run stride cycle [0..1) for 0.00ms ripple/dust phase lock */
  strideCycle?: number;
  /** Faz 4 stepped cadence & timing telemetry */
  tPoseSec?: number;
  cadenceIntervalIndex?: number;
  poseCacheKey?: number;
  steppedFps?: 8 | 12 | 24;
  inHitStop?: boolean;
  inSnapHold?: boolean;
  stillnessMask?: number;
  movingHoldTremorPx?: number;
  stepAgeMs?: number;
  timingEnvelope?: TimingEnvelopeSample;
}

function easeInOutCubic(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}

export function sampleMotionPath(
  path: { x: number; y: number }[],
  t: number,
  profile: MotionPathProfile = 'easeInOut',
  prevVelocity?: { vx: number; vy: number }
): { x: number; y: number; vx: number; vy: number } {
  if (path.length === 0) return { x: 0.5, y: 0.8, vx: 0, vy: 0 };
  if (path.length === 1) return { x: path[0].x, y: path[0].y, vx: 0, vy: 0 };

  const c = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const segCount = path.length - 1;
  let eased: number;
  let dsdt: number;

  switch (profile) {
    case 'linear':
      eased = c;
      dsdt = 1;
      break;
    case 'easeInOnly':
      eased = c * c * c;
      dsdt = 3 * c * c;
      break;
    case 'easeOutOnly': {
      const inv = 1 - c;
      eased = 1 - inv * inv * inv;
      dsdt = 3 * inv * inv;
      break;
    }
    case 'matchMomentum': {
      const dxTotal = path[segCount].x - path[0].x;
      const dyTotal = path[segCount].y - path[0].y;
      const lenSq = dxTotal * dxTotal + dyTotal * dyTotal;
      let m0 = 0;
      if (prevVelocity && lenSq > 1e-8) {
        const proj = (prevVelocity.vx * dxTotal + prevVelocity.vy * dyTotal) / lenSq;
        m0 = Math.max(0, Math.min(2.5, Number.isFinite(proj) ? proj : 0));
      }
      const c2 = c * c;
      const c3 = c2 * c;
      eased = Math.max(0, Math.min(1, -2 * c3 + 3 * c2 + m0 * (c3 - 2 * c2 + c)));
      dsdt = -6 * c2 + 6 * c + m0 * (3 * c2 - 4 * c + 1);
      break;
    }
    case 'easeInOut':
    default:
      eased = c * c * (3 - 2 * c);
      dsdt = 6 * c * (1 - c);
      break;
  }

  const scaled = Math.max(0, Math.min(1, eased)) * segCount;
  const seg = Math.min(segCount - 1, Math.floor(scaled));
  const localT = scaled - seg;
  const a = path[seg];
  const b = path[seg + 1];
  return {
    x: a.x + (b.x - a.x) * localT,
    y: a.y + (b.y - a.y) * localT,
    vx: (b.x - a.x) * segCount * dsdt,
    vy: (b.y - a.y) * segCount * dsdt,
  };
}

const _motionPathArcLutCache = new WeakMap<
  object,
  {
    steps: number;
    len: number;
    profile: MotionPathProfile;
    x0: number;
    y0: number;
    xN: number;
    yN: number;
    cum: Float32Array;
    totalDist: number;
  }
>();

/** Integrates cumulative path travel distance from t=0..targetT via cached O(1) LUT so walking stride locks 0.00px to ground! */
export function computeMotionPathArcDistance(
  pts: { x: number; y: number }[],
  targetT: number,
  steps = 28,
  profile: MotionPathProfile = 'easeInOut'
): { cumDist: number; totalDist: number } {
  if (pts.length < 2) return { cumDist: 0, totalDist: 0 };
  const clamped = Math.max(0, Math.min(1, targetT));
  const nSteps = Math.max(4, steps | 0);
  const first = pts[0];
  const last = pts[pts.length - 1];
  let cached = _motionPathArcLutCache.get(pts);
  if (
    !cached ||
    cached.steps !== nSteps ||
    cached.len !== pts.length ||
    cached.profile !== profile ||
    cached.x0 !== first.x ||
    cached.y0 !== first.y ||
    cached.xN !== last.x ||
    cached.yN !== last.y
  ) {
    const cum = new Float32Array(nSteps + 1);
    let total = 0;
    let prev = sampleMotionPath(pts, 0, profile);
    for (let i = 1; i <= nSteps; i++) {
      const cur = sampleMotionPath(pts, i / nSteps, profile);
      total += Math.hypot(cur.x - prev.x, (cur.y - prev.y) * 0.56);
      cum[i] = total;
      prev = cur;
    }
    cached = {
      steps: nSteps,
      len: pts.length,
      profile,
      x0: first.x,
      y0: first.y,
      xN: last.x,
      yN: last.y,
      cum,
      totalDist: total,
    };
    _motionPathArcLutCache.set(pts, cached);
  }
  const fIdx = clamped * nSteps;
  const idx0 = Math.min(nSteps, Math.floor(fIdx));
  const idx1 = Math.min(nSteps, idx0 + 1);
  const frac = fIdx - idx0;
  const cumDist = cached.cum[idx0] + (cached.cum[idx1] - cached.cum[idx0]) * frac;
  return { cumDist, totalDist: cached.totalDist };
}

/**
 * Evaluates a cinematic Disney-12-Principles 2.5D character pose at local shot time.
 * Separates continuous 60 Hz ground/camera trajectory (`contT`) from stepped 8/12/24 FPS hand-drawn pose (`t`),
 * enforcing `K22` `tPoseSec` lock during stepped `On 2s / On 3s / Snap-Hold` (`0.00 px/hold` foot-skate!).
 */
export function evaluateCharacterPose25D(
  shot: FilmShot,
  localSec: number,
  horizonY: number,
  liveOverride?: LivePerformanceOverride | null
): CharacterPose25D {
  const dur = Math.max(0.5, shot.durationSec);
  const timingRes = resolveShotCadenceAndTime(shot, localSec);
  const stepFps = timingRes.steppedFps;
  const contSec = timingRes.tCamSec;
  const contT = Math.max(0, Math.min(1, contSec / dur));
  const qSec = shot.mocapTrack ? contSec : timingRes.tPoseSec;
  const t = Math.max(0, Math.min(1, qSec / dur));
  const stillnessMask = timingRes.stillnessMask;
  const activeBeat = timingRes.activeBeat;
  const pathProfile: MotionPathProfile = shot.motionPathProfile ?? 'easeInOut';

  // Continuous 60 Hz trajectory on ground plane vs stepped 8/12/24 FPS `mpPose` (`K22` tPoseSec lock)
  const mp = sampleMotionPath(shot.motionPath, contT, pathProfile);
  const mpPose = contT === t ? mp : sampleMotionPath(shot.motionPath, t, pathProfile);
  const useSteppedGround =
    !shot.mocapTrack &&
    (stepFps < 24 || timingRes.inHitStop || timingRes.inSnapHold);
  const outGroundX = useSteppedGround ? mpPose.x : mp.x;
  const outGroundY = useSteppedGround ? mpPose.y : mp.y;

  const pathVelocity = Math.hypot(mp.vx, mp.vy);
  const depthFactor = Math.max(0.25, (outGroundY - horizonY) / Math.max(0.18, 0.9 - horizonY));
  const depthScale = 0.58 + depthFactor * 0.54;
  const poseDepthFactor = Math.max(0.25, (mpPose.y - horizonY) / Math.max(0.18, 0.9 - horizonY));
  const poseDepthScale = 0.58 + poseDepthFactor * 0.54;

  let targetYawDeg = shot.headAngleX;
  if (shot.lookAt) {
    const dx = shot.lookAt.x - mpPose.x;
    targetYawDeg = Math.max(-35, Math.min(35, dx * 65 + shot.headAngleX * 0.35));
  }
  const headLeadT = Math.min(1, (qSec + 0.16) / dur);
  const headEase = easeInOutCubic(Math.min(1, t * 1.45));
  const eyeEase = easeInOutCubic(Math.min(1, headLeadT * 1.65));
  let headYawRad = ((targetYawDeg * headEase) * Math.PI) / 180;
  let eyeLeadX = Math.max(-1, Math.min(1, (targetYawDeg / 35) * eyeEase));

  let headTiltRad = Math.sin(qSec * 2.1) * 0.035 * stillnessMask;
  let bodyLeanRad = mpPose.vx * 0.18;
  let squashY = 1 + Math.sin(qSec * 2.6) * 0.018 * stillnessMask;
  let verticalLiftNorm = 0;
  let leftArmSwing = 0;
  let rightArmSwing = 0;
  let leftLegPhase = 0;
  let rightLegPhase = 0;
  let leftFootLift = 0;
  let rightFootLift = 0;
  let footContact = false;
  let contactSide: -1 | 0 | 1 = 0;
  let strideCycle: number | undefined;
  let gestureMode: FilmGestureMode = 'none';

  let facing: 1 | -1 = 1;
  if (Math.abs(mpPose.vx) > 0.015) {
    facing = mpPose.vx >= 0 ? 1 : -1;
  } else if (shot.motionPath.length >= 2) {
    const netDx = shot.motionPath[shot.motionPath.length - 1].x - shot.motionPath[0].x;
    if (Math.abs(netDx) > 0.02) {
      facing = netDx >= 0 ? 1 : -1;
    } else if (shot.lookAt && Math.abs(shot.lookAt.x - mp.x) > 0.08) {
      facing = shot.lookAt.x >= mp.x ? 1 : -1;
    }
  } else if (shot.lookAt && Math.abs(shot.lookAt.x - mp.x) > 0.08) {
    facing = shot.lookAt.x >= mp.x ? 1 : -1;
  }

  const emoTempoMul =
    shot.emotion === 'tired'
      ? 0.78
      : shot.emotion === 'happy'
        ? 1.12
        : shot.emotion === 'angry'
          ? 1.16
          : shot.emotion === 'determined'
            ? 1.06
            : 1.0;

  const act = shot.action;
  let leftFootRoll = 0;
  let rightFootRoll = 0;
  let leftWristLag = 0;
  let rightWristLag = 0;

  if (act === 'walk-tired' || act === 'walk-hero' || act === 'run') {
    const baseStrideHz = act === 'run' ? 1.85 : act === 'walk-hero' ? 1.02 : 0.78;
    const strideHz = baseStrideHz * emoTempoMul;
    const { cumDist, totalDist } = computeMotionPathArcDistance(shot.motionPath, t, 28, pathProfile);
    const { cumDist: prevCumDist } = computeMotionPathArcDistance(
      shot.motionPath,
      Math.max(0, (qSec - 1 / stepFps) / dur),
      28,
      pathProfile
    );
    const fullStrideNorm = Math.max(0.08, (act === 'run' ? 0.24 : 0.165) * poseDepthScale);
    const useDistanceLock = totalDist > 0.035;
    const cycle = useDistanceLock
      ? ((cumDist / fullStrideNorm) % 1 + 1) % 1
      : (qSec * strideHz) % 1;
    const prevCycle = useDistanceLock
      ? ((prevCumDist / fullStrideNorm) % 1 + 1) % 1
      : (Math.max(0, qSec - 1 / stepFps) * strideHz) % 1;

    strideCycle = cycle;
    const leftPlant = prevCycle > 0.85 && cycle < 0.2;
    const rightPlant = prevCycle < 0.5 && cycle >= 0.5;
    footContact = (leftPlant || rightPlant) && t > 0.04 && t < 0.94;
    if (leftPlant) contactSide = -1;
    else if (rightPlant) contactSide = 1;

    const amp = act === 'run' ? 1.05 : act === 'walk-hero' ? 0.92 : 0.62;
    const activeMove = t < 0.9 ? 1 : easeOutCubic(Math.max(0, (1 - t) / 0.1));
    const leftLeg = evalWilliamsLeg(cycle);
    const rightLeg = evalWilliamsLeg((cycle + 0.5) % 1);
    const { hipY, downSquash } = evalWilliamsHipBounce(cycle);
    const { hipY: delayedHipY } = evalWilliamsHipBounce((cycle - 0.16 + 1) % 1);

    const armPhase = Math.cos(((cycle - 0.12 + 1) % 1) * Math.PI * 2);
    const wristPhase = Math.sin(((cycle - 0.12 + 1) % 1) * Math.PI * 2);

    leftLegPhase = leftLeg.stride * amp * activeMove;
    rightLegPhase = rightLeg.stride * amp * activeMove;
    leftFootLift = leftLeg.lift * (act === 'run' ? 1.12 : 0.92) * activeMove;
    rightFootLift = rightLeg.lift * (act === 'run' ? 1.12 : 0.92) * activeMove;
    leftFootRoll = evalNaturalFootRoll(cycle) * activeMove;
    rightFootRoll = evalNaturalFootRoll((cycle + 0.5) % 1) * activeMove;
    const armEmoMul = shot.emotion === 'angry' ? 1.18 : shot.emotion === 'tired' ? 0.62 : 0.86;
    leftArmSwing = -armPhase * amp * 0.68 * armEmoMul * activeMove;
    rightArmSwing = armPhase * amp * 0.68 * armEmoMul * activeMove;
    leftWristLag = -wristPhase * 0.18 * activeMove;
    rightWristLag = wristPhase * 0.18 * activeMove;
    const bounceEmoMul = shot.emotion === 'happy' ? 1.25 : shot.emotion === 'tired' ? 0.6 : 0.88;
    verticalLiftNorm =
      Math.max(0, (hipY + 0.35) * (act === 'run' ? 0.064 : 0.025)) * bounceEmoMul * activeMove;
    bodyLeanRad =
      (act === 'walk-tired' ? 0.095 : act === 'run' ? 0.19 : 0.052) * facing +
      hipY * 0.014 * stillnessMask;
    headTiltRad =
      (act === 'walk-tired' ? 0.085 : 0.015) * facing +
      delayedHipY * (act === 'run' ? 0.05 : 0.028) * stillnessMask;
    squashY =
      1 -
      downSquash * (act === 'run' ? 0.072 : 0.036) * activeMove +
      Math.max(0, hipY) * 0.02 * activeMove;
  } else if (act === 'jump-joy') {
    if (t < 0.22) {
      const a = easeOutCubic(t / 0.22);
      squashY = 1 - a * 0.18;
      leftArmSwing = -0.58 * a;
      rightArmSwing = -0.58 * a;
      headTiltRad = 0.06 * a;
    } else if (t < 0.75) {
      const j = (t - 0.22) / 0.53;
      const arc = 4 * j * (1 - j);
      verticalLiftNorm = arc * 0.34;
      leftFootLift = arc * 0.85;
      rightFootLift = arc * 0.72;
      leftLegPhase = arc * 0.28;
      rightLegPhase = -arc * 0.22;
      const speedStretch = Math.abs(j - 0.5) * 2;
      squashY = 1.02 + speedStretch * 0.14;
      leftArmSwing = -0.58 + easeOutCubic(Math.min(1, j * 2.2)) * 1.56 - Math.max(0, j - 0.72) * 1.4;
      rightArmSwing = leftArmSwing;
      headTiltRad = -0.09 * arc;
      if (leftArmSwing > 0.65) gestureMode = 'handsUp';
    } else {
      const l = (t - 0.75) / 0.25;
      footContact = l < 0.16;
      contactSide = 0;
      const damp = Math.exp(-l * 4.2) * Math.sin(l * Math.PI * 2.0);
      squashY = 1 - damp * 0.18;
      leftArmSwing = 0.58 * (1 - easeOutCubic(l)) - Math.max(0, damp) * 0.35;
      rightArmSwing = leftArmSwing;
      headTiltRad = Math.sin(Math.min(1, l * 1.4) * Math.PI) * 0.09;
    }
  } else if (act === 'kneel-pickup') {
    let dip = 0;
    if (t < 0.18) {
      const a = t / 0.18;
      dip = -Math.sin(a * Math.PI) * 0.14;
    } else if (t < 0.68) {
      const c = (t - 0.18) / 0.5;
      dip = c < 0.45 ? easeOutCubic(c / 0.45) : 1.0 + Math.sin((c - 0.45) * Math.PI * 2) * 0.04;
    } else {
      const s = (t - 0.68) / 0.32;
      dip = 1 - easeInOutCubic(s);
    }
    squashY = 1 - dip * 0.18;
    bodyLeanRad = dip * 0.22 * facing;
    rightArmSwing = -dip * 0.92;
    leftArmSwing = dip * 0.24;
    headTiltRad = dip * 0.18 * facing;
  } else if (act === 'surprise') {
    gestureMode = 'surprise';
    if (t < 0.12) {
      const a = easeOutCubic(t / 0.12);
      squashY = 1 - a * 0.12;
      leftArmSwing = -0.25 * a;
      rightArmSwing = -0.25 * a;
    } else {
      const u = (t - 0.12) / 0.88;
      const pop = u < 0.18 ? easeOutCubic(u / 0.18) : Math.exp(-(u - 0.18) * 3.8) * Math.cos((u - 0.18) * 5.2);
      verticalLiftNorm = Math.max(0, pop) * 0.11;
      leftFootLift = Math.max(0, pop) * 0.35;
      rightFootLift = Math.max(0, pop) * 0.35;
      squashY = 1 + pop * 0.14;
      leftArmSwing = pop * 0.9;
      rightArmSwing = pop * 0.9;
      headTiltRad = -pop * 0.12;
    }
  } else if (act === 'wave') {
    gestureMode = 'wave';
    const w = Math.sin(qSec * 9.5 + Math.sin(qSec * 3.2) * 0.4) * stillnessMask;
    rightArmSwing = 0.9 + w * 0.3;
    leftArmSwing = -0.14 + Math.sin(qSec * 2.2) * 0.06 * stillnessMask;
    headTiltRad = Math.sin(qSec * 4.75 - 0.4) * 0.075 * stillnessMask;
    squashY = 1 + (organicBreathCurve(qSec * 0.34) - 0.5) * 0.04 * stillnessMask;
  } else if (act === 'talk-hero') {
    const breath = (organicBreathCurve(qSec * 0.32 * emoTempoMul) - 0.5) * stillnessMask;
    const cadence = Math.sin(qSec * 6.8 + Math.sin(qSec * 2.3) * 0.7) * stillnessMask;
    headTiltRad = cadence * 0.065;
    rightArmSwing = 0.32 + Math.max(0, cadence) * 0.36;
    leftArmSwing = 0.12 + Math.max(0, -cadence) * 0.2;
    squashY = 1 + breath * 0.045 + Math.max(0, cadence) * 0.02;
  } else {
    const breath = (organicBreathCurve(qSec * 0.28 * emoTempoMul) - 0.5) * stillnessMask;
    const breathLag = (organicBreathCurve((qSec * 0.28 * emoTempoMul - 0.15 + 1) % 1) - 0.5) * stillnessMask;
    squashY = 1 + breath * 0.042;
    headTiltRad = Math.sin(qSec * 1.4) * 0.032 * stillnessMask + breathLag * 0.02;
    leftArmSwing = breathLag * 0.08;
    rightArmSwing = breathLag * 0.08;
  }

  // Apply expressive whole-body posture & silhouette attitude for ALL 6 Emotions!
  if (shot.emotion === 'tired') {
    bodyLeanRad += 0.075 * facing;
    headTiltRad += 0.085 * facing;
    squashY -= 0.035;
    leftArmSwing -= 0.12;
    rightArmSwing -= 0.12;
  } else if (shot.emotion === 'happy') {
    headTiltRad -= 0.045 * facing;
    squashY += 0.025;
    const isFootLockedAction =
      act === 'walk-hero' ||
      act === 'walk-tired' ||
      act === 'run' ||
      act === 'idle-breathe';
    if (!isFootLockedAction) {
      verticalLiftNorm += Math.abs(Math.sin(qSec * 5.2)) * 0.018 * stillnessMask;
    }
    leftArmSwing += 0.12;
    rightArmSwing += 0.12;
  } else if (shot.emotion === 'angry') {
    bodyLeanRad += 0.095 * facing;
    headTiltRad += 0.05 * facing;
    squashY -= 0.022;
    leftArmSwing -= 0.18;
    rightArmSwing += 0.18;
  } else if (shot.emotion === 'determined') {
    bodyLeanRad += 0.035 * facing;
    headTiltRad *= 0.55;
    squashY += 0.015;
  } else if (shot.emotion === 'surprised') {
    headTiltRad -= 0.065 * facing;
    squashY += 0.038;
    leftArmSwing += 0.24;
    rightArmSwing += 0.24;
  }

  const hasMocapTrack = Boolean(shot.mocapTrack && shot.mocapTrack.samples.length > 0);
  const hasLiveBodyOverride = Boolean(
    liveOverride &&
      (liveOverride.headYawRad !== undefined ||
        liveOverride.headTiltRad !== undefined ||
        liveOverride.bodyLeanRad !== undefined ||
        liveOverride.leftArmSwing !== undefined ||
        liveOverride.rightArmSwing !== undefined ||
        liveOverride.verticalLiftNorm !== undefined ||
        liveOverride.squashY !== undefined ||
        liveOverride.gestureMode !== undefined)
  );

  let mocapMouthOpen: number | undefined;
  let mocapViseme: VisemeId | undefined;
  if (hasMocapTrack && shot.mocapTrack) {
    const mc = sampleMotionCaptureTrack(shot.mocapTrack, qSec);
    headYawRad = Math.max(-0.61, Math.min(0.61, mc.headYawRad));
    eyeLeadX = Math.max(-1, Math.min(1, headYawRad / 0.61));
    headTiltRad = Math.max(-0.36, Math.min(0.36, mc.headTiltRad));
    bodyLeanRad = Math.max(-0.3, Math.min(0.3, mc.bodyLeanRad));
    leftArmSwing = Math.max(-0.75, Math.min(1.15, mc.leftArmSwing));
    rightArmSwing = Math.max(-0.75, Math.min(1.15, mc.rightArmSwing));
    verticalLiftNorm = Math.max(0, Math.min(0.34, mc.verticalLiftNorm));
    squashY = mc.squashY;
    mocapMouthOpen = mc.mouthOpen;
    mocapViseme = mc.viseme;
    if (mc.gestureMode) gestureMode = mc.gestureMode;
  }

  if (liveOverride) {
    if (liveOverride.headYawRad !== undefined) {
      headYawRad = Math.max(-0.61, Math.min(0.61, liveOverride.headYawRad));
      eyeLeadX = Math.max(-1, Math.min(1, headYawRad / 0.61));
    }
    if (liveOverride.headTiltRad !== undefined) {
      headTiltRad = Math.max(-0.36, Math.min(0.36, liveOverride.headTiltRad));
    }
    if (liveOverride.bodyLeanRad !== undefined) {
      bodyLeanRad = Math.max(-0.3, Math.min(0.3, liveOverride.bodyLeanRad));
    }
    if (liveOverride.leftArmSwing !== undefined) {
      leftArmSwing = Math.max(-0.75, Math.min(1.15, liveOverride.leftArmSwing));
    }
    if (liveOverride.rightArmSwing !== undefined) {
      rightArmSwing = Math.max(-0.75, Math.min(1.15, liveOverride.rightArmSwing));
    }
    if (liveOverride.verticalLiftNorm !== undefined) {
      verticalLiftNorm = Math.max(0, Math.min(0.34, liveOverride.verticalLiftNorm));
    }
    if (liveOverride.squashY !== undefined) {
      squashY = liveOverride.squashY;
    }
    if (liveOverride.gestureMode !== undefined) {
      gestureMode = liveOverride.gestureMode;
    }
  }

  // Phase 5 Fix: Zero underlying walk/run leg phases when mocap or Live Puppet Pad is active and character is stationary!
  // Prevents mid-air black "X" leg scissor knot during Live Pad jumps (`ZIPLAMA 13%`)!
  if ((hasMocapTrack || hasLiveBodyOverride) && pathVelocity < 0.02) {
    leftLegPhase = 0;
    rightLegPhase = 0;
    leftFootRoll = 0;
    rightFootRoll = 0;
    strideCycle = undefined;
    footContact = false;
    contactSide = 0;
    if (verticalLiftNorm > 0.015) {
      const symTuck = Math.min(0.42, verticalLiftNorm * 1.05);
      leftFootLift = symTuck;
      rightFootLift = symTuck;
    } else {
      leftFootLift = 0;
      rightFootLift = 0;
    }
  }

  // Infer expressive gestureMode from live/mocap arm elevations when not explicitly tagged
  if ((hasMocapTrack || hasLiveBodyOverride) && !liveOverride?.gestureMode) {
    if (leftArmSwing > 0.72 && rightArmSwing > 0.72) {
      gestureMode = 'handsUp';
    } else if (leftArmSwing > 0.68 || rightArmSwing > 0.68) {
      gestureMode = 'wave';
    }
  }

  squashY = Math.max(SQUASH_SPEC.MIN_Y, Math.min(SQUASH_SPEC.MAX_Y, squashY));

  let mouthOpen = 0;
  let viseme: VisemeId = 'closed';
  if (liveOverride && (liveOverride.viseme !== undefined || liveOverride.mouthOpen !== undefined)) {
    viseme = liveOverride.viseme ?? (liveOverride.mouthOpen && liveOverride.mouthOpen > 0.14 ? 'AA' : 'closed');
    mouthOpen = liveOverride.mouthOpen ?? (viseme === 'closed' ? 0 : 0.72);
  } else if (shot.voiceTrack && shot.voiceTrack.frames.length > 0) {
    const v = sampleVoiceLipSync(shot.voiceTrack, localSec);
    mouthOpen = v.mouthOpen;
    viseme = v.viseme;
  } else if (mocapViseme !== undefined || mocapMouthOpen !== undefined) {
    viseme = mocapViseme ?? 'closed';
    mouthOpen = mocapMouthOpen ?? 0;
  } else if (shot.dialogue.trim().length > 0) {
    const v = textDialogueToViseme(shot.dialogue, t);
    mouthOpen = v.mouthOpen;
    viseme = v.viseme;
  }

  const faceCueOut = evaluateFacialCueEvent(activeBeat, contSec, stillnessMask);
  const micro = evaluateFacialMicroLife(qSec, 17, mouthOpen);
  const blink =
    faceCueOut.blinkOverride !== null
      ? faceCueOut.blinkOverride
      : stillnessMask > 0
        ? micro.blink
        : 0;
  const eyeDartX =
    faceCueOut.gazeLockMode === 'target-locked' ? 0 : micro.eyeDartX * stillnessMask;
  eyeLeadX = Math.max(-1, Math.min(1, eyeLeadX + eyeDartX));
  mouthOpen = Math.max(mouthOpen, faceCueOut.sighMouthOpen);
  squashY = Math.max(
    SQUASH_SPEC.MIN_Y,
    Math.min(
      SQUASH_SPEC.MAX_Y,
      squashY - micro.jawDip * 0.08 * stillnessMask + faceCueOut.sighSquashDelta
    )
  );
  const effSquashX = 1 / squashY;

  return {
    groundX: outGroundX,
    groundY: outGroundY,
    depthScale,
    headTiltRad,
    headYawRad,
    eyeLeadX,
    eyeLeadY: 0,
    bodyLeanRad,
    chestCounterRad: -bodyLeanRad * 0.25,
    headLagY: 0,
    squashX: effSquashX,
    squashY,
    verticalLiftNorm,
    leftArmSwing,
    rightArmSwing,
    leftArmLag: 0,
    rightArmLag: 0,
    shoulderShrugL: faceCueOut.sighShoulderDelta,
    shoulderShrugR: faceCueOut.sighShoulderDelta,
    leftLegPhase,
    rightLegPhase,
    leftFootLift,
    rightFootLift,
    leftFootRoll,
    rightFootRoll,
    leftWristLag,
    rightWristLag,
    facing,
    velocity: pathVelocity,
    footContact,
    contactSide,
    mouthOpen,
    viseme,
    blink,
    gestureMode,
    strideCycle,
    tPoseSec: qSec,
    cadenceIntervalIndex: timingRes.cadenceIntervalIndex,
    poseCacheKey: timingRes.cacheKey,
    steppedFps: timingRes.steppedFps,
    inHitStop: timingRes.inHitStop,
    inSnapHold: timingRes.inSnapHold,
    stillnessMask,
    movingHoldTremorPx: timingRes.movingHoldTremorPx,
    stepAgeMs: timingRes.stepAgeMs,
    timingEnvelope: timingRes.envelope,
  };
}

/**
 * Pure ARAP + Rigidity-Protected 2.5D Vertex Deformer!
 */
export function deform25DRigidVertex(
  u: number,
  v: number,
  pose: CharacterPose25D,
  rigidHeadEndY = 0.37
): { x: number; y: number } {
  const cx = 0.5;
  const headBlend =
    v <= rigidHeadEndY
      ? 1
      : v >= rigidHeadEndY + 0.08
        ? 0
        : 1 - (v - rigidHeadEndY) / 0.08;

  const hx = u - cx;
  const hy = v - rigidHeadEndY * 0.62;
  const cosH = Math.cos(pose.headTiltRad);
  const sinH = Math.sin(pose.headTiltRad);
  let rxHead = cx + hx * cosH - hy * sinH;
  const ryHead = rigidHeadEndY * 0.62 + hx * sinH + hy * cosH;

  const radialDist = Math.min(1, Math.abs(hx) / 0.24);
  const faceDepth = Math.sqrt(Math.max(0, 1 - radialDist * radialDist));
  const yawShift = Math.sin(pose.headYawRad) * faceDepth * 0.085;
  const foreshorten = 1 - Math.abs(Math.sin(pose.headYawRad)) * 0.14;
  rxHead = cx + (rxHead - cx) * foreshorten + yawShift;

  let bx = cx + (u - cx) * pose.squashX;
  let by = 1 - (1 - v) * pose.squashY;

  const leanFactor = Math.max(0, (0.78 - v) / 0.78);
  bx += Math.sin(pose.bodyLeanRad) * leanFactor * 0.16;

  if (v > 0.34 && v < 0.67) {
    const armMask = Math.sin(((v - 0.34) / 0.33) * Math.PI);
    if (u < 0.36) {
      const reach = (0.36 - u) / 0.36;
      const angle = pose.leftArmSwing * reach * armMask * 0.62;
      const rx = bx - 0.36;
      const ry = by - 0.42;
      const ca = Math.cos(angle);
      const sa = Math.sin(angle);
      bx = 0.36 + rx * ca - ry * sa;
      by = 0.42 + rx * sa + ry * ca;
    } else if (u > 0.64) {
      const reach = (u - 0.64) / 0.36;
      const angle = -pose.rightArmSwing * reach * armMask * 0.62;
      const rx = bx - 0.64;
      const ry = by - 0.42;
      const ca = Math.cos(angle);
      const sa = Math.sin(angle);
      bx = 0.64 + rx * ca - ry * sa;
      by = 0.42 + rx * sa + ry * ca;
    }
  }

  if (v > 0.64) {
    const legT = (v - 0.64) / 0.36;
    const smoothLeg = legT * legT * (3 - 2 * legT);
    const strideX = u < 0.5 ? pose.leftLegPhase : pose.rightLegPhase;
    bx += strideX * smoothLeg * 0.125;
    const passingClearance =
      Math.max(0, 1 - Math.abs(strideX)) *
      (Math.abs(pose.leftLegPhase) + Math.abs(pose.rightLegPhase) > 0.15 ? 1 : 0);
    by -= passingClearance * smoothLeg * 0.048;
  }

  const neckSquashOffset = (1 - rigidHeadEndY) * (1 - pose.squashY);
  const x = bx * (1 - headBlend) + (rxHead + Math.sin(pose.bodyLeanRad) * 0.115) * headBlend;
  const y = by * (1 - headBlend) + (ryHead + neckSquashOffset) * headBlend;

  return {
    x: Math.max(-0.22, Math.min(1.22, x)),
    y: Math.max(-0.22, Math.min(1.22, y)),
  };
}

// Monotonically growing slot-isolated scratch canvas pool (0 intra-frame slot collisions, 0 per-frame reallocations!)
const _scratchCanvasPool = new Map<string, HTMLCanvasElement>();

function getFastOffscreen2D(c: HTMLCanvasElement): CanvasRenderingContext2D | null {
  return c.getContext('2d', { willReadFrequently: true }) ?? c.getContext('2d');
}

function getScratchCanvas(slot: string, w: number, h: number): HTMLCanvasElement {
  const reqW = Math.max(16, Math.ceil(w));
  const reqH = Math.max(16, Math.ceil(h));
  const existing = _scratchCanvasPool.get(slot);
  if (existing && existing.width >= reqW && existing.height >= reqH) {
    return existing;
  }
  const nextW = Math.min(2560, Math.max(existing?.width ?? 0, Math.ceil(reqW / 64) * 64));
  const nextH = Math.min(2560, Math.max(existing?.height ?? 0, Math.ceil(reqH / 64) * 64));
  const c = existing ?? document.createElement('canvas');
  c.width = Math.max(reqW, nextW);
  c.height = Math.max(reqH, nextH);
  getFastOffscreen2D(c);
  _scratchCanvasPool.set(slot, c);
  return c;
}

interface SteppedActorSlotCacheEntry {
  sig: string;
  useGpuPrimary: boolean;
  canvas: HTMLCanvasElement;
  screenCanvas: HTMLCanvasElement | null;
  screenZoom: number;
  screenBakeZoom: number;
  screenBufW: number;
  screenBufH: number;
  screenCropX: number;
  screenCropY: number;
  screenCropW: number;
  screenCropH: number;
  soleBufY: number;
  handRightPt: { x: number; y: number };
  footLeftLocalPt: { x: number; y: number };
  footRightLocalPt: { x: number; y: number };
  gpuActorDraw: PreparedGpuActorDraw | null;
  facialFrameData: Float32Array | null;
  depthBlobKey: string | null;
  normalBlobKey: string | null;
  decomposedSourceEngine: 'local-cv' | 'cloud-gpu' | null;
}
const _steppedActorSlotCache = new Map<string, SteppedActorSlotCacheEntry>();
const _steppedCanvasOwnerBySlot = new Map<number, string>();
const _footDecalRingBuffer = createFootDecalRingBuffer();
const _footDecalEventScratch: Array<{
  tSec: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  verticalLiftNorm: number;
  kind: 'footstep' | 'skid' | 'landing';
}> = [{ tSec: 0, x: 0.5, y: 0.8, z: 0.8, vx: 0, verticalLiftNorm: 0, kind: 'footstep' }];

const _sourceImageIdentityMap = new WeakMap<object, number>();
let _nextSourceImageIdentityId = 1;

function getSourceImageIdentityId(sourceImg: object): number {
  let id = _sourceImageIdentityMap.get(sourceImg);
  if (id === undefined) {
    id = _nextSourceImageIdentityId++;
    _sourceImageIdentityMap.set(sourceImg, id);
  }
  return id;
}

const _filmFaceBankCache = new WeakMap<ConformingSkinnedMesh, FaceBlendshapeBank>();
const _filmFacialActingStateCache = new WeakMap<object, FacialActingState>();
const _filmFacialFrameF32Pool = Array.from(
  { length: 8 },
  () => new Float32Array(FACIAL_FRAME_BLOCK_FLOATS)
);
const _filmFacialFrameU32Pool = _filmFacialFrameF32Pool.map(
  (f32) => new Uint32Array(f32.buffer, f32.byteOffset, FACIAL_FRAME_BLOCK_FLOATS)
);
let _filmFacialFrameCursor = 0;
const _filmPrevBonesMap = new Map<
  string,
  { shotId: string; hasMirror: boolean; timeSec: number; bones: GpuBoneTransform2D[] }
>();
const _filmPrevEyeLeadXMap = new Map<string, number>();

function setFilmPrevEyeLeadX(key: string, value: number): void {
  if (_filmPrevEyeLeadXMap.has(key)) {
    _filmPrevEyeLeadXMap.delete(key);
  } else if (_filmPrevEyeLeadXMap.size >= 64) {
    const oldest = _filmPrevEyeLeadXMap.keys().next().value;
    if (oldest !== undefined) _filmPrevEyeLeadXMap.delete(oldest);
  }
  _filmPrevEyeLeadXMap.set(key, value);
}

function buildFallbackFilmFacialProfile(
  pack: RiggedCharacterPack,
  actor: FilmActor
): FacialArchetypeProfile {
  const { anatomy } = pack;
  const mouthX = anatomy.mouthX ?? 0.5;
  const mouthY = anatomy.mouthY ?? 0.24;
  return {
    archetypeTag: 'humanoid_cel',
    rigidityMode: 'elastic',
    cranialRigidity: 0.25,
    isRigidMechanical: false,
    isTransparentLineart: false,
    isRobedHumanoid: Boolean(anatomy.isRobedHumanoid),
    capability: {
      eyeCapability: pack.eyes.found ? 'standard_pair' : 'none',
      mouthCapability: pack.hasDrawnMouth ? 'B_open_cavity' : 'A_closed_line',
      hasExplicitFace: Boolean(pack.eyes.found || pack.hasDrawnMouth),
      eyeCount: pack.eyes.found ? 2 : 0,
      allowSyntheticEyes: false,
      allowSyntheticMouth: false,
    },
    eyes: [],
    browLeftUV: new Float32Array(8),
    browRightUV: new Float32Array(8),
    mouthRealityMode: pack.hasDrawnMouth ? 'B_open_cavity' : 'A_closed_line',
    mouthCenterUV: { x: mouthX, y: mouthY },
    mouthBoxUV: { cx: mouthX, cy: mouthY, invW: 12, invH: 18 },
    visorBoxUV: null,
    eyewearType: 'none',
    occluderKind: 'none',
    headBoneIdx: 2,
    jawBoneIdx: 2,
    headOpaqueRatio: 0.8,
    grainSigma: 0.02,
    stylePalette: {
      inkRgba: [28, 25, 23, 255],
      cavityRgba: [42, 18, 20, 255],
      tongueRgba: [229, 77, 46, 255],
      teethRgba: [255, 253, 247, 255],
      backHeadFillRgba: [250, 243, 228, 255],
      inkWidthPx: Math.max(1.5, actor.styleDna?.lineWeightPx ?? 2.4),
    },
  };
}

let _filmSkinnedPosBuf = new Float32Array(2048);
let _filmScaledPosBuf = new Float32Array(2048);
let _filmRasterImgData: ImageData | null = null;
let _filmRasterImgW = 0;
let _filmRasterImgH = 0;

// Revision-tracked WeakMap actor rig cache -> guarantees 0 getImageData calls after warmup frame!
const _filmActorRigCache = new WeakMap<
  object,
  { w: number; h: number; rev: number; pack: RiggedCharacterPack }
>();

function getCachedFilmActorRigPack(sourceImg: HTMLCanvasElement | ImageBitmap): RiggedCharacterPack {
  const sw = Math.max(16, sourceImg.width || 16);
  const sh = Math.max(16, sourceImg.height || 16);
  const rev = getCanvasRevision(sourceImg);
  const hit = _filmActorRigCache.get(sourceImg);
  if (hit && hit.w === sw && hit.h === sh && hit.rev === rev) {
    return hit.pack;
  }
  const pack = getOrBuildCachedRigPack(sourceImg);
  if (pack.filledCanvas) {
    getOrComputeCharacterSourcePixels(pack.filledCanvas);
  }
  _filmActorRigCache.set(sourceImg, { w: sw, h: sh, rev, pack });
  return pack;
}

// Once-generated 64x64 soft radial bokeh/glow sprite cache -> replaces per-frame createRadialGradient loops!
const _softRadialSpriteCache = new Map<string, HTMLCanvasElement>();

function getSoftRadialSpriteCanvas(
  innerColor: string,
  midColor?: string,
  midStop = 0.45
): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  const key = `${innerColor}|${midColor ?? ''}|${midStop.toFixed(2)}`;
  const hit = _softRadialSpriteCache.get(key);
  if (hit) return hit;

  const S = 64;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = getFastOffscreen2D(c);
  if (!ctx) return null;
  const half = S * 0.5;
  const g = ctx.createRadialGradient(half, half, 1.5, half, half, half);
  g.addColorStop(0, innerColor);
  if (midColor) g.addColorStop(midStop, midColor);
  g.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, S, S);

  if (_softRadialSpriteCache.size >= 48) {
    const oldest = _softRadialSpriteCache.keys().next().value;
    if (oldest !== undefined) _softRadialSpriteCache.delete(oldest);
  }
  _softRadialSpriteCache.set(key, c);
  return c;
}

function resolveLocalMouthFaceColor(pack: RiggedCharacterPack, actor: FilmActor): string {
  const sampled = pack.faceFillColor;
  const dnaBase = actor.styleDna.paperBaseColor;
  if (sampled && sampled.toUpperCase() !== '#FAF3E4') {
    return sampled;
  }
  return dnaBase || sampled || '#FAF3E4';
}

// Lightweight runtime cache for custom faceSprites.mouths data URLs
const customMouthImgCache = new Map<string, HTMLImageElement>();

function resolveCustomMouthMap(
  actor: FilmActor
): Partial<Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>> | undefined {
  const mouths = actor.masterRig?.faceSprites?.mouths;
  if (!mouths || typeof Image === 'undefined') return undefined;

  const out: Partial<Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>> = {};
  const keys: Array<['closed' | 'A' | 'E' | 'O', CustomMouthKey[]]> = [
    ['closed', ['closed', 'smile']],
    ['A', ['A']],
    ['E', ['E']],
    ['O', ['O', 'U']],
  ];
  let anyLoaded = false;

  for (const [slot, candidates] of keys) {
    for (const ck of candidates) {
      const url = mouths[ck];
      if (!url) continue;
      let img = customMouthImgCache.get(url);
      if (!img) {
        img = new Image();
        img.src = url;
        customMouthImgCache.set(url, img);
      }
      if (img.complete && img.naturalWidth > 0) {
        out[slot] = img;
        anyLoaded = true;
        break;
      }
    }
  }
  return anyLoaded ? out : undefined;
}

function parseColorCssToRgb01(color: string): [number, number, number] {
  const s = (color || '').trim();
  const rgbMatch = s.match(
    /^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/i
  );
  if (rgbMatch) {
    return [
      Math.max(0, Math.min(1, Number(rgbMatch[1]) / 255)),
      Math.max(0, Math.min(1, Number(rgbMatch[2]) / 255)),
      Math.max(0, Math.min(1, Number(rgbMatch[3]) / 255)),
    ];
  }
  const clean = s.startsWith('#') ? s.slice(1) : s;
  const full =
    clean.length === 3 || clean.length === 4
      ? clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2]
      : clean.length === 6 || clean.length === 8
        ? clean.slice(0, 6)
        : '';
  if (full.length === 6 && /^[0-9a-fA-F]{6}$/.test(full)) {
    return [
      parseInt(full.slice(0, 2), 16) / 255,
      parseInt(full.slice(2, 4), 16) / 255,
      parseInt(full.slice(4, 6), 16) / 255,
    ];
  }
  return [1, 0.92, 0.78];
}

function hexToRgba(color: string, alpha: number): string {
  const a = Math.max(0, Math.min(1, Number.isFinite(alpha) ? alpha : 1));
  const s = (color || '').trim();
  const rgbMatch = s.match(
    /^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/i
  );
  if (rgbMatch) {
    const r = Math.max(0, Math.min(255, Math.round(Number(rgbMatch[1]))));
    const g = Math.max(0, Math.min(255, Math.round(Number(rgbMatch[2]))));
    const b = Math.max(0, Math.min(255, Math.round(Number(rgbMatch[3]))));
    return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
  }
  const clean = s.startsWith('#') ? s.slice(1) : s;
  const full =
    clean.length === 3 || clean.length === 4
      ? clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2]
      : clean.length === 6 || clean.length === 8
        ? clean.slice(0, 6)
        : '';
  if (full.length === 6 && /^[0-9a-fA-F]{6}$/.test(full)) {
    const r = parseInt(full.slice(0, 2), 16);
    const g = parseInt(full.slice(2, 4), 16);
    const b = parseInt(full.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
  }
  return `rgba(250, 243, 228, ${a.toFixed(3)})`;
}

/**
 * Draws the trajectory-integrated Verlet scarf/cape behind the character (`Z-behind`) as a
 * tapered conical polygon fabric ribbon with longitudinal fold shadow & fringe tassels!
 */
function drawConicalVerletFabricBehind(
  ctx: CanvasRenderingContext2D,
  pts: { x: number; y: number }[],
  drawW: number,
  styleDna: StyleDNA,
  facing: 1 | -1
) {
  if (pts.length < 3) return;
  const n = pts.length;
  const leftEdge: { x: number; y: number }[] = [];
  const rightEdge: { x: number; y: number }[] = [];
  const foldMid: { x: number; y: number }[] = [];

  const rootHalfW = Math.max(2.4, drawW * 0.015);
  const tipHalfW = Math.max(6.5, drawW * 0.038);

  for (let i = 0; i < n; i++) {
    const prev = pts[Math.max(0, i - 1)];
    const next = pts[Math.min(n - 1, i + 1)];
    let tx = next.x - prev.x;
    let ty = next.y - prev.y;
    const len = Math.hypot(tx, ty) || 1;
    tx /= len;
    ty /= len;
    const nx = -ty;
    const ny = tx;

    const u = i / (n - 1);
    // Smooth conical flare from snug neck root to wide fluttering tail
    const halfW = rootHalfW + (tipHalfW - rootHalfW) * Math.pow(u, 0.82);
    leftEdge.push({ x: pts[i].x + nx * halfW, y: pts[i].y + ny * halfW });
    rightEdge.push({ x: pts[i].x - nx * halfW, y: pts[i].y - ny * halfW });
    foldMid.push({
      x: pts[i].x - nx * halfW * 0.22 * facing,
      y: pts[i].y - ny * halfW * 0.22 * facing,
    });
  }

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  // 1. Conical polygon fabric body + crisp ink outline
  ctx.beginPath();
  ctx.moveTo(leftEdge[0].x, leftEdge[0].y);
  for (let i = 1; i < n; i++) {
    ctx.lineTo(leftEdge[i].x, leftEdge[i].y);
  }
  for (let i = n - 1; i >= 0; i--) {
    ctx.lineTo(rightEdge[i].x, rightEdge[i].y);
  }
  ctx.closePath();
  ctx.fillStyle = styleDna.accentColor || '#E54D2E';
  ctx.fill();
  ctx.strokeStyle = styleDna.inkColor || '#1C1917';
  ctx.lineWidth = Math.max(1.8, styleDna.lineWeightPx * 0.65);
  ctx.stroke();

  // 2. Interior longitudinal fabric fold shadow crease
  ctx.beginPath();
  ctx.moveTo(foldMid[1].x, foldMid[1].y);
  for (let i = 2; i < n; i++) {
    ctx.lineTo(foldMid[i].x, foldMid[i].y);
  }
  for (let i = n - 1; i >= 1; i--) {
    ctx.lineTo(rightEdge[i].x, rightEdge[i].y);
  }
  ctx.closePath();
  ctx.fillStyle = 'rgba(20, 12, 16, 0.24)';
  ctx.fill();

  // 3. Woven fringe tassels fanning from tail edge
  const tailPrev = pts[n - 2];
  const tailEnd = pts[n - 1];
  let tx = tailEnd.x - tailPrev.x;
  let ty = tailEnd.y - tailPrev.y;
  const tLen = Math.hypot(tx, ty) || 1;
  tx /= tLen;
  ty /= tLen;
  const tasselLen = Math.max(4, drawW * 0.024);

  ctx.strokeStyle = styleDna.inkColor || '#1C1917';
  ctx.lineWidth = Math.max(1.4, styleDna.lineWeightPx * 0.48);
  for (const frac of [0.2, 0.5, 0.8]) {
    const sx = leftEdge[n - 1].x * (1 - frac) + rightEdge[n - 1].x * frac;
    const sy = leftEdge[n - 1].y * (1 - frac) + rightEdge[n - 1].y * frac;
    const fan = (frac - 0.5) * 0.38;
    const fx = tx * Math.cos(fan) - ty * Math.sin(fan);
    const fy = tx * Math.sin(fan) + ty * Math.cos(fan);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx + fx * tasselLen, sy + fy * tasselLen);
    ctx.stroke();
  }

  ctx.restore();
}

/** Draws a subtle, snug collar ring right at the neck base (never covering chest/tie!) */
function drawSlimNeckCollarRing(
  ctx: CanvasRenderingContext2D,
  neckX: number,
  neckY: number,
  drawW: number,
  drawH: number,
  leanRad: number,
  styleDna: StyleDNA
) {
  ctx.save();
  ctx.translate(neckX, neckY + drawH * 0.008);
  ctx.rotate(leanRad * 0.45);
  const rx = Math.max(6, drawW * 0.046);
  const ry = Math.max(2.5, drawH * 0.011);
  ctx.fillStyle = styleDna.accentColor || '#E54D2E';
  ctx.strokeStyle = styleDna.inkColor || '#1C1917';
  ctx.lineWidth = Math.max(1.5, styleDna.lineWeightPx * 0.52);
  ctx.beginPath();
  ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

/**
 * Evaluates and renders both stage scarf physics (`includeStageScarf`) and detected
 * `pack.autoRigReport.secondaryChains` inside the Film actor buffer with `bodyCapsulesNorm` collision.
 */
export function evaluateAndRenderFilmSecondaryChains(
  ctx: CanvasRenderingContext2D | null,
  pack: RiggedCharacterPack,
  padX: number,
  padY: number,
  drawW: number,
  drawH: number,
  soleBufX: number,
  soleBufY: number,
  neckPt: { x: number; y: number },
  pose: CharacterPose25D,
  shot: FilmShot,
  world: FilmWorldConfig,
  stageW: number,
  stageH: number,
  timeSec: number,
  styleDna: StyleDNA,
  includeStageScarf: boolean,
  extraOpts?: {
    rainDeflectionCapsule?: RainDeflectionCapsule | null;
    neighborCapsules?: NeighborBodyCapsule[] | null;
  }
): Array<{ id: string; points: { x: number; y: number }[]; capsules: VerletCapsule[] }> {
  const rCap = extraOpts?.rainDeflectionCapsule ?? null;
  const umbrellaCone = rCap
    ? {
        tipX: (rCap.ax + rCap.bx) * 0.5,
        tipY: (rCap.ay + rCap.by) * 0.5,
        radius: Math.max(
          0.08,
          Math.hypot(rCap.bx - rCap.ax, rCap.by - rCap.ay) * 0.5 + rCap.radius
        ),
      }
    : null;
  const gust = sampleWindGustField(pose.groundX, pose.groundY, timeSec, world, umbrellaCone);
  const windForce = gust.vx * 1.45 - pose.velocity * 1.15 * pose.facing;
  const dur = Math.max(0.5, shot.durationSec);
  const liftPx = pose.verticalLiftNorm * drawH;
  const minDim = Math.max(16, Math.min(drawW, drawH));

  const mapActorUV = (u: number, v: number): { x: number; y: number } => {
    const rawX = padX + u * drawW;
    const x = pose.facing < 0 ? 2 * soleBufX - rawX : rawX;
    const y = padY + v * drawH - liftPx;
    return { x, y };
  };

  const capsules: VerletCapsule[] = [];
  const rawCaps = pack.autoRigReport?.bodyCapsulesNorm;
  if (rawCaps && rawCaps.length > 0) {
    for (let i = 0; i < rawCaps.length; i++) {
      const cap = rawCaps[i];
      const a = mapActorUV(cap.aUV.x, cap.aUV.y);
      const b = mapActorUV(cap.bUV.x, cap.bUV.y);
      capsules.push({
        ax: a.x,
        ay: a.y,
        bx: b.x,
        by: b.y,
        radius: Math.max(3, cap.radiusNorm * minDim),
      });
    }
  }
  if (rCap) {
    capsules.push({
      ax: padX + rCap.ax * drawW,
      ay: padY + (1 - rCap.ay) * drawH - liftPx,
      bx: padX + rCap.bx * drawW,
      by: padY + (1 - rCap.by) * drawH - liftPx,
      radius: Math.max(4, rCap.radius * minDim),
    });
  }
  const nCaps = extraOpts?.neighborCapsules;
  if (nCaps && nCaps.length > 0) {
    const drawLeft = pose.groundX * stageW - soleBufX;
    const drawTop = pose.groundY * stageH - soleBufY;
    for (let i = 0; i < nCaps.length; i++) {
      const nc = nCaps[i];
      capsules.push({
        ax: nc.ax * stageW - drawLeft,
        ay: nc.ay * stageH - drawTop,
        bx: nc.bx * stageW - drawLeft,
        by: nc.by * stageH - drawTop,
        radius: Math.max(4, nc.radius * stageW),
        vx: nc.vx,
        vy: nc.vy,
      });
    }
  }

  const out: Array<{ id: string; points: { x: number; y: number }[]; capsules: VerletCapsule[] }> = [];

  if (includeStageScarf) {
    const segLen = Math.max(5, drawW * 0.044);
    const collarX = neckPt.x - pose.facing * drawW * 0.024;
    const collarY = neckPt.y + drawH * 0.016;
    const pts = evaluateDeterministicVerletRibbon({
      anchorX: collarX,
      anchorY: collarY,
      windX: windForce,
      timeSec,
      floorY: soleBufY,
      segmentLength: segLen,
      nodeCount: 9,
      capsules,
      material: 'scarf',
      anchorTrajectory: (tHistSec: number) => {
        const histT = Math.max(0, Math.min(1, tHistSec / dur));
        const mpHist = sampleMotionPath(shot.motionPath, histT, shot.motionPathProfile);
        const dxStage = (mpHist.x - pose.groundX) * stageW;
        const dyStage = (mpHist.y - pose.groundY) * stageH;
        const dLeanX = (mpHist.vx * 0.18 - Math.sin(pose.bodyLeanRad)) * drawW * 0.14;
        return {
          x: collarX + dxStage + dLeanX,
          y: collarY + dyStage,
        };
      },
    });
    out.push({
      id: 'stage_scarf',
      points: pts.map((p) => ({ x: p.x, y: p.y })),
      capsules,
    });
    if (ctx) {
      drawConicalVerletFabricBehind(ctx, pts, drawW, styleDna, pose.facing);
    }
  }

  const chains: AutoSecondaryChainSpec[] = pack.autoRigReport?.secondaryChains ?? [];
  for (let i = 0; i < chains.length; i++) {
    const chain = chains[i];
    const anchor = mapActorUV(chain.anchorUV.x, chain.anchorUV.y);
    const tip = mapActorUV(chain.tipUV.x, chain.tipUV.y);
    const restDist = Math.hypot(tip.x - anchor.x, tip.y - anchor.y);
    const segLen = Math.max(
      4,
      chain.segmentLengthNorm > 0
        ? chain.segmentLengthNorm * drawH
        : restDist / Math.max(2, chain.nodeCount - 1)
    );
    const pts = evaluateDeterministicVerletRibbon({
      anchorX: anchor.x,
      anchorY: anchor.y,
      windX: windForce,
      timeSec,
      floorY: soleBufY,
      segmentLength: segLen,
      nodeCount: chain.nodeCount,
      capsules,
      material: chain.material,
      stiffness: chain.stiffness,
      gravity: 0.44 * chain.gravityScale,
      damping: Math.max(0.55, 1 - chain.damping),
      anchorTrajectory: (tHistSec: number) => {
        const histT = Math.max(0, Math.min(1, tHistSec / dur));
        const mpHist = sampleMotionPath(shot.motionPath, histT, shot.motionPathProfile);
        const dxStage = (mpHist.x - pose.groundX) * stageW;
        const dyStage = (mpHist.y - pose.groundY) * stageH;
        return {
          x: anchor.x + dxStage,
          y: anchor.y + dyStage,
        };
      },
    });

    out.push({
      id: chain.id,
      points: pts.map((p) => ({ x: p.x, y: p.y })),
      capsules,
    });

    if (ctx && pts.length >= 2 && includeStageScarf) {
      const n = pts.length;
      const rootHW = Math.max(2, (chain.halfWidthNorm?.[0] ?? 0.018) * drawW);
      const tipHW = Math.max(1.4, (chain.halfWidthNorm?.[1] ?? 0.01) * drawW);
      const leftEdge: { x: number; y: number }[] = [];
      const rightEdge: { x: number; y: number }[] = [];
      for (let j = 0; j < n; j++) {
        const prev = pts[Math.max(0, j - 1)];
        const next = pts[Math.min(n - 1, j + 1)];
        let tx = next.x - prev.x;
        let ty = next.y - prev.y;
        const len = Math.hypot(tx, ty) || 1;
        tx /= len;
        ty /= len;
        const nx = -ty;
        const ny = tx;
        const hw = rootHW + (tipHW - rootHW) * (j / Math.max(1, n - 1));
        leftEdge.push({ x: pts[j].x + nx * hw, y: pts[j].y + ny * hw });
        rightEdge.push({ x: pts[j].x - nx * hw, y: pts[j].y - ny * hw });
      }
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(leftEdge[0].x, leftEdge[0].y);
      for (let j = 1; j < n; j++) ctx.lineTo(leftEdge[j].x, leftEdge[j].y);
      for (let j = n - 1; j >= 0; j--) ctx.lineTo(rightEdge[j].x, rightEdge[j].y);
      ctx.closePath();
      ctx.fillStyle =
        chain.material === 'cape' || chain.material === 'scarf' || chain.material === 'ribbon'
          ? styleDna.accentColor || '#E54D2E'
          : pack.faceFillColor || styleDna.palette[1] || '#D99B26';
      ctx.fill();
      ctx.strokeStyle = styleDna.inkColor || pack.inkColor || '#1C1917';
      ctx.lineWidth = Math.max(1.5, styleDna.lineWeightPx * 0.55);
      ctx.stroke();
      ctx.restore();
    }
  }

  return out;
}

/**
 * Deterministic ground-plane footstep interaction locked 100% to `evaluateCharacterPose25D`'s
 * distance-integrated stride phase (`pose.strideCycle`, `pose.footContact`, `pose.contactSide`) —
 * zero independent `timeSec * 1.15` clock drift!
 */
function drawDeterministicFootstepEffects(
  ctx: CanvasRenderingContext2D,
  world: FilmWorldConfig,
  shot: FilmShot,
  pose: CharacterPose25D,
  flWorldX: number,
  frWorldX: number,
  footY: number,
  drawW: number,
  drawH: number,
  timeSec: number,
  floorSkidTriggered = false
) {
  const surface = resolveGroundSurfaceAt(pose.groundX, pose.groundY, world);
  const isWet = isPointInPuddleMask(pose.groundX, pose.groundY, world);
  const dur = Math.max(0.5, shot.durationSec);
  const t = Math.max(0, Math.min(1, timeSec / dur));
  const act = shot.action;

  const isSkidActive =
    floorSkidTriggered ||
    (Math.abs(pose.velocity) > 0.25 && pose.verticalLiftNorm < 0.02);
  if (pose.footContact || isSkidActive) {
    const ev = _footDecalEventScratch[0];
    ev.tSec = timeSec;
    ev.x = pose.groundX;
    ev.y = pose.groundY;
    ev.z = pose.groundY;
    ev.vx = isSkidActive ? (pose.velocity || 0.35) * pose.facing : pose.velocity * pose.facing;
    ev.verticalLiftNorm = pose.verticalLiftNorm;
    ev.kind = isSkidActive ? 'skid' : act === 'jump-joy' ? 'landing' : 'footstep';
    reconstructActiveDecalsAtTime(_footDecalRingBuffer, _footDecalEventScratch, timeSec, world);
  }

  const drawBurst = (bx: number, by: number, age01: number, strength = 1) => {
    if (age01 < 0 || age01 > 1) return;
    const alpha = Math.pow(1 - age01, 1.35) * strength;
    if (alpha < 0.03) return;
    ctx.save();
    if (isWet) {
      const rx = (drawW * 0.08 + age01 * drawW * 0.24) * strength;
      const ry = rx * 0.28;
      ctx.strokeStyle = `rgba(186, 224, 255, ${(alpha * 0.62).toFixed(3)})`;
      ctx.lineWidth = Math.max(1.2, 2.2 * (1 - age01));
      ctx.beginPath();
      ctx.ellipse(bx, by + 2, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();

      if (age01 < 0.72) {
        const dAge = age01 / 0.72;
        ctx.fillStyle = `rgba(210, 236, 255, ${((1 - dAge) * 0.72 * strength).toFixed(3)})`;
        for (let k = -1; k <= 1; k += 2) {
          for (let j = 0; j < 2; j++) {
            const spread = (0.55 + j * 0.45) * drawW * 0.14;
            const dx = k * spread * dAge;
            const dy = -Math.sin(dAge * Math.PI) * drawH * (0.055 + j * 0.03) * strength;
            ctx.beginPath();
            ctx.arc(bx + dx, by + dy, Math.max(1.4, drawW * 0.011 * (1 - dAge * 0.4)), 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    } else {
      const trailDir = -pose.facing;
      ctx.fillStyle =
        surface === 'snow'
          ? `rgba(240, 248, 255, ${(alpha * 0.56).toFixed(3)})`
          : surface === 'sandstone'
            ? `rgba(232, 174, 128, ${(alpha * 0.56).toFixed(3)})`
            : surface === 'wood-stage' || surface === 'hallway-tile'
              ? `rgba(220, 212, 198, ${(alpha * 0.34).toFixed(3)})`
              : world.setId === 'moonlit-forest' || world.setId === 'cosmic-nebula'
                ? `rgba(195, 220, 240, ${(alpha * 0.36).toFixed(3)})`
                : `rgba(246, 232, 204, ${(alpha * 0.52).toFixed(3)})`;
      for (let p = 0; p < 3; p++) {
        const px = bx + trailDir * (drawW * (0.04 + p * 0.065) + age01 * drawW * 0.16);
        const py = by - age01 * drawH * (0.045 + p * 0.025) - p * 2;
        const r = Math.max(3, drawW * (0.032 + p * 0.012) * (0.65 + age01 * 0.75) * strength);
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  };

  if (floorSkidTriggered) {
    const trailDir = -pose.facing;
    ctx.save();
    ctx.strokeStyle = isWet
      ? 'rgba(186, 224, 255, 0.52)'
      : 'rgba(64, 52, 42, 0.42)';
    ctx.lineWidth = Math.max(2, drawW * 0.022);
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(flWorldX, footY + 1);
    ctx.lineTo(flWorldX + trailDir * drawW * 0.28, footY + 1);
    ctx.moveTo(frWorldX, footY + 2);
    ctx.lineTo(frWorldX + trailDir * drawW * 0.28, footY + 2);
    ctx.stroke();
    ctx.restore();
    drawBurst((flWorldX + frWorldX) * 0.5, footY, 0.18, 1.15);
  }

  if (
    (act === 'walk-tired' || act === 'walk-hero' || act === 'run') &&
    pose.strideCycle !== undefined &&
    t > 0.04 &&
    t < 0.96
  ) {
    const cycle = pose.strideCycle;
    const str = act === 'run' ? 1.15 : act === 'walk-hero' ? 0.85 : 0.6;
    // Left heel-strike occurs at cycle = 0.00 (pose.contactSide === -1)
    if (cycle < 0.42 || (pose.footContact && pose.contactSide === -1)) {
      const age = cycle < 0.42 ? cycle / 0.42 : 0;
      drawBurst(flWorldX, footY, age, str);
    }
    // Right heel-strike occurs at cycle = 0.50 (pose.contactSide === +1)
    const rightPhase = (cycle - 0.5 + 1) % 1;
    if (rightPhase < 0.42 || (pose.footContact && pose.contactSide === 1)) {
      const age = rightPhase < 0.42 ? rightPhase / 0.42 : 0;
      drawBurst(frWorldX, footY, age, str);
    }
  } else if ((act === 'jump-joy' && t >= 0.75) || (pose.footContact && pose.contactSide === 0)) {
    const landAge = act === 'jump-joy' && t >= 0.75 ? (t - 0.75) / 0.25 : 0.08;
    drawBurst(flWorldX, footY, landAge, 1.25);
    drawBurst(frWorldX, footY, landAge, 1.25);
  }
}

/**
 * Aspect-balanced normalized character height:
 * - 16:9 landscape (`aspect >= 1.15`): standard `0.44 * depthScale * actorScale`
 * - 1:1 square & 9:16 vertical Reels/TikTok (`width < height`): balanced by aspect ratio so actor
 *   fits comfortably inside vertical frames without crowding edges.
 */
export function computeAspectBalancedActorNormH(
  width: number,
  height: number,
  depthScale: number,
  actorScale: number
): number {
  const aspect = width / Math.max(1, height);
  const aspectMul =
    aspect < 0.99
      ? Math.max(0.68, Math.pow(aspect, 0.48))
      : aspect < 1.15
        ? 0.92
        : 1.0;
  return 0.44 * aspectMul * depthScale * actorScale;
}

/**
 * Renders the studio-grade Sole-Locked Water Reflection (`0.0 px` shoe-reflection gap!)
 * with horizontal sine-wave puddle refraction and vertical attenuation mask BEHIND the Z4 actor!
 */
type CanonicalPresetWorldSetId =
  | 'rainy-alley'
  | 'golden-hill'
  | 'moonlit-forest'
  | 'cosmic-nebula'
  | 'concert-stage'
  | 'canyon-chase';

function resolveEffectiveWorldSetId(world: FilmWorldConfig): CanonicalPresetWorldSetId {
  if (world.setId === 'forest') {
    if (world.timeOfDay === 'sunset') return 'golden-hill';
    return 'moonlit-forest';
  }
  if (world.setId === 'cozy-living-room') return 'golden-hill';
  if (world.setId === 'school-hallway') return 'concert-stage';
  if (world.setId === 'custom') return 'rainy-alley';
  return world.setId;
}

function resolveEffectiveShotFraming(shot: FilmShot): ShotFraming {
  if (shot.shotSize === 'close-up' || shot.shotSize === 'closeup') return 'closeup';
  if (shot.shotSize === 'medium' || shot.shotSize === 'wide' || shot.shotSize === 'low-angle') {
    return shot.shotSize;
  }
  return shot.framing;
}

function drawSoleLockedPuddleReflection(
  targetCtx: CanvasRenderingContext2D,
  actorCanvas: HTMLCanvasElement,
  bufW: number,
  bufH: number,
  footX: number,
  footY: number,
  soleBufX: number,
  soleBufY: number,
  liftPx: number,
  drawH: number,
  timeSec: number,
  opacity = 0.24
) {
  if (bufW < 8 || bufH < 8) return;

  const reflBuf = getScratchCanvas('actor-refl', bufW, bufH);
  const rctx = reflBuf.getContext('2d');
  if (!rctx) return;
  rctx.clearRect(0, 0, bufW, bufH);

  const reflectScaleY = 0.58;
  const shoeBufY = Math.max(0, soleBufY - liftPx);
  const maxReflSrcSpan = Math.min(shoeBufY, Math.round(drawH * 1.15));
  const strips = 14;
  const srcStripH = Math.max(2, maxReflSrcSpan / strips);
  const startDstY = liftPx * reflectScaleY;

  for (let s = 0; s < strips; s++) {
    const srcBottom = shoeBufY - s * srcStripH;
    const srcTop = Math.max(0, srcBottom - srcStripH - 0.8);
    const sh = srcBottom - srcTop;
    if (sh <= 0.5) break;

    const dstY = startDstY + s * srcStripH * reflectScaleY;
    const dstH = sh * reflectScaleY;
    const rippleDx =
      Math.sin(timeSec * 5.6 + s * 0.62) * (0.8 + s * 0.26) +
      Math.cos(timeSec * 3.4 - s * 0.45) * (0.4 + s * 0.14);

    rctx.save();
    rctx.translate(rippleDx, dstY + dstH);
    rctx.scale(1, -dstH / sh);
    rctx.drawImage(actorCanvas, 0, srcTop, bufW, sh, 0, 0, bufW, sh);
    rctx.restore();
  }

  const maxDstY = startDstY + maxReflSrcSpan * reflectScaleY;
  rctx.save();
  rctx.globalCompositeOperation = 'destination-in';
  const fade = rctx.createLinearGradient(0, startDstY, 0, Math.max(startDstY + 12, maxDstY));
  fade.addColorStop(0, 'rgba(0, 0, 0, 0.95)');
  fade.addColorStop(0.38, 'rgba(0, 0, 0, 0.52)');
  fade.addColorStop(0.82, 'rgba(0, 0, 0, 0.12)');
  fade.addColorStop(1, 'rgba(0, 0, 0, 0)');
  rctx.fillStyle = fade;
  rctx.fillRect(0, 0, bufW, bufH);
  rctx.restore();

  targetCtx.save();
  targetCtx.globalAlpha = opacity;
  targetCtx.drawImage(reflBuf, 0, 0, bufW, bufH, footX - soleBufX, footY, bufW, bufH);
  targetCtx.restore();
}

function resolveNightAmbientTint(
  world: FilmWorldConfig
): { r: number; g: number; b: number; strength: number } | undefined {
  if (world.timeOfDay === 'day') return undefined;
  const setId = resolveEffectiveWorldSetId(world);
  if (setId === 'rainy-alley') return { r: 28, g: 42, b: 68, strength: 0.18 };
  if (setId === 'moonlit-forest') return { r: 22, g: 52, b: 78, strength: 0.18 };
  if (setId === 'cosmic-nebula') return { r: 44, g: 30, b: 84, strength: 0.18 };
  if (setId === 'concert-stage') return { r: 54, g: 24, b: 70, strength: 0.14 };
  return undefined;
}

export interface PreparedGpuActorDraw {
  actorId: string;
  sourceCanvas: HTMLCanvasElement;
  mesh: ConformingSkinnedMesh;
  gpuBones: readonly GpuBoneTransform2D[];
  prevGpuBones: readonly GpuBoneTransform2D[];
  bounds: { x: number; y: number; w: number; h: number };
  screenBbox: { minX: number; minY: number; maxX: number; maxY: number };
  mirrorAxisX: number | null;
  klausLight: KlausLightConfig | null;
  facialFrameData: Float32Array | null;
  faceMorphBank: FaceBlendshapeBank | null;
  faceAuxAtlas: FaceAuxAtlasData | null;
  isRigidMechanical: boolean;
  isTransparentLineart: boolean;
  stylizationMode: number;
  cw: number;
  ch: number;
  ox: number;
  oy: number;
  quantizedFaceMorphHash: number;
  submittedToWebGL2: boolean;
  layerFilter?: 'all' | 'arm_back' | 'body_no_arms' | 'arm_front';
  backArmRegion?: 2 | 3;
}

export interface Prepare25DActorPassOptions {
  forceCpuRaster?: boolean;
  preferGpuSkinning?: boolean;
  useGpuFacePipeline?: boolean;
  stylizationMode?: number;
  cam?: FilmCameraState;
  sceneOptics?: SceneOpticsMatrices;
  viewProjMatrix?: Float32Array | null;
  modelMatrix?: Float32Array | null;
  groundHomographyInv?: Float32Array | null;
  stepFps?: FacialStepFps;
  dtSec?: number;
  useK8?: boolean;
  isLevel2?: boolean;
  submitWebGL2?: boolean;
  prevShotEndPose?: ArticulatedPoseSnapshot | null;
  sceneBoundaryState?: SceneBoundaryState | null;
  ikOverrides?: RiggedIKOverrides | null;
  poseLimits?: ArticulatedPoseLimits | null;
  propArmState?: DynamicPropArmState | null;
  layerFilter?: 'all' | 'arm_back' | 'body_no_arms' | 'arm_front';
  backArmRegion?: 2 | 3;
  gazeLockMode?: 'auto' | 'target-locked';
  prevEyeLeadX?: number;
  externalWebglPropQuad?: boolean;
  neighborCapsules?: NeighborBodyCapsule[] | null;
  rainDeflectionCapsule?: RainDeflectionCapsule | null;
  propDrawPrimitives?: PropDrawPrimitive[] | null;
  floorSkidTriggered?: boolean;
}

export interface Prepared25DActorPassData {
  actor: FilmActor;
  shot: FilmShot;
  pose: CharacterPose25D;
  charBuf: HTMLCanvasElement;
  screenCharBuf: HTMLCanvasElement | null;
  screenZoom: number;
  screenCropX: number;
  screenCropY: number;
  screenCropW: number;
  screenCropH: number;
  screenBufW: number;
  screenBufH: number;
  bufW: number;
  bufH: number;
  drawW: number;
  drawH: number;
  footX: number;
  footY: number;
  drawLeft: number;
  drawTop: number;
  soleBufX: number;
  soleBufY: number;
  liftPx: number;
  handRightX: number;
  handRightY?: number;
  flWorldX: number;
  frWorldX: number;
  lx: number;
  isNightWorld: boolean;
  layerFilter?: 'all' | 'arm_back' | 'body_no_arms' | 'arm_front';
  gpuActorDraw?: PreparedGpuActorDraw | null;
  facialFrameData?: Float32Array | null;
  depthBlobKey?: string | null;
  normalBlobKey?: string | null;
  decomposedSourceEngine?: 'local-cv' | 'cloud-gpu' | null;
  inHitStop?: boolean;
  inSnapHold?: boolean;
  stepAgeMs?: number;
  propDrawPrimitives?: PropDrawPrimitive[];
  floorSkidTriggered?: boolean;
}

export function prepare25DActorPassData(
  slotIdx: number,
  sourceImg: HTMLCanvasElement | ImageBitmap,
  srcW: number,
  srcH: number,
  actor: FilmActor,
  world: FilmWorldConfig,
  shot: FilmShot,
  pose: CharacterPose25D,
  stageW: number,
  stageH: number,
  timeSec: number,
  lightningFlash: number,
  decomposedPartBitmaps?: Map<string, ImageBitmap>,
  masterCache?: MasterRigRuntimeCache | null,
  overrideYawDeg?: number,
  overrideUniversalAction?: UniversalActionId,
  screenSpaceZoom = 0,
  liveOverride?: LivePerformanceOverride | null,
  opts?: Prepare25DActorPassOptions
): Prepared25DActorPassData {
  const effSetId = resolveEffectiveWorldSetId(world);
  const timingRes = resolveShotCadenceAndTime(shot, timeSec, actor.id);
  const poseStepFps = timingRes.steppedFps;
  const poseTimeSec = shot.mocapTrack ? timeSec : timingRes.tPoseSec;
  const shouldReevalStepped =
    !shot.mocapTrack &&
    Math.abs(poseTimeSec - timeSec) > 1e-6 &&
    !(pose.tPoseSec !== undefined && Math.abs(pose.tPoseSec - poseTimeSec) <= 1e-6);
  const steppedPose = shouldReevalStepped
    ? evaluateCharacterPose25D(shot, poseTimeSec, world.horizonY, liveOverride)
    : pose;

  const actorTrack = shot.actorTracks?.[actor.id];
  const activeBeat = timingRes.activeBeat;
  const effectivePropId: CatalogPropId = (activeBeat?.propSpec?.propId ??
    actorTrack?.propId ??
    actorTrack?.prop ??
    shot.prop ??
    'none') as CatalogPropId;

  const actorScale = Math.max(0.65, Math.min(1.5, actor.scale ?? 1));
  const actorNormH = computeAspectBalancedActorNormH(stageW, stageH, steppedPose.depthScale, actorScale);
  const baseH = stageH * actorNormH;
  const aspect = srcW / Math.max(1, srcH);
  const drawH = Math.max(64, Math.round(baseH / 16) * 16);
  const drawW = Math.max(64, Math.round(drawH * aspect));

  const isHighJump = shot.action === 'jump-joy' || steppedPose.verticalLiftNorm > 0.12;
  const hasUmbrellaProp = effectivePropId === 'umbrella' || shot.prop === 'umbrella';
  const minBufWFromH = Math.round(drawH * (isHighJump ? 1.15 : 0.9));
  const bufW = Math.max(
    Math.round(drawW * (hasUmbrellaProp ? 2.0 : 1.75)),
    drawW + Math.round(drawH * 0.5),
    minBufWFromH
  );
  const bufH = Math.round(drawH * (isHighJump ? 1.85 : 1.44));
  const padX = Math.round((bufW - drawW) / 2);
  const padY = Math.round(drawH * (isHighJump ? 0.66 : 0.28));

  const pack = getCachedFilmActorRigPack(sourceImg);
  const { anatomy } = pack;
  const detectedChains = pack.autoRigReport?.secondaryChains ?? [];

  const layerFilter = opts?.layerFilter ?? 'all';
  const isArmOnly = layerFilter === 'arm_back' || layerFilter === 'arm_front';
  const charBuf = getScratchCanvas(`actor-char-${slotIdx}-${layerFilter}`, bufW, bufH);
  const cctx = getFastOffscreen2D(charBuf)!;

  // Allocate/blit separate bodyBuf only when stage scarf/secondaryPhysics is explicitly enabled!
  const creatureCls =
    pack.creatureClass ??
    actor.creatureClass ??
    pack.autoRigReport?.quality?.detectedCreatureClass ??
    'humanoid';
  const hasVisibleSecondaryChains =
    detectedChains.length > 0 && Boolean(actor.secondaryPhysics);
  const needSeparateBodyBuf =
    !isArmOnly && Boolean(actor.secondaryPhysics || hasVisibleSecondaryChains);
  const bodyBuf = needSeparateBodyBuf ? getScratchCanvas('actor-body', bufW, bufH) : charBuf;
  const bctx = needSeparateBodyBuf ? getFastOffscreen2D(bodyBuf)! : cctx;
  const isNightWorld =
    world.timeOfDay === 'night' ||
    (world.timeOfDay !== 'day' &&
      (effSetId === 'rainy-alley' ||
        effSetId === 'moonlit-forest' ||
        effSetId === 'cosmic-nebula' ||
        effSetId === 'concert-stage'));
  const lightRad = (world.lightAngleDeg * Math.PI) / 180;
  const lx = Math.cos(lightRad);
  const ly = Math.sin(lightRad);

  const soleBufX = padX + anatomy.centerX * drawW;
  let soleBufY = padY + anatomy.groundV * drawH;
  const liftPx = steppedPose.verticalLiftNorm * drawH;

  const liveProfile = getLiveDeviceProfile();
  const useGpuPrimary =
    !opts?.forceCpuRaster &&
    (opts?.preferGpuSkinning ?? liveProfile.renderBackend === 'webgl-gpu-skinning');

  const decomposedParts = actor.decomposed?.parts;
  const decomposedSourceEngine = actor.decomposed?.sourceEngine ?? null;
  const decomposedDepthBlobKey = actor.decomposed?.depthBlobKey ?? null;
  const decomposedNormalBlobKey = actor.decomposed?.normalBlobKey ?? null;
  const useCloudMultiPart =
    (decomposedSourceEngine === 'cloud-gpu' || decomposedSourceEngine === 'local-cv') &&
    decomposedParts &&
    decomposedParts.length > 0 &&
    decomposedPartBitmaps &&
    decomposedParts.some((p) => decomposedPartBitmaps.has(p.blobKey));

  let neckPt = { x: padX + anatomy.neckX * drawW, y: padY + anatomy.headEndV * drawH };
  let mouthPt = { x: padX + anatomy.mouthX * drawW, y: padY + anatomy.mouthY * drawH };
  let headTopPt = {
    x: padX + anatomy.headCenterX * drawW,
    y: padY + Math.max(0.03, anatomy.headCenterY - 0.13) * drawH,
  };
  let handRightPt = { x: padX + anatomy.handRightX * drawW, y: padY + anatomy.handRightY * drawH };
  let footLeftLocalPt = { x: padX + anatomy.footLeftX * drawW, y: padY + anatomy.groundV * drawH };
  let footRightLocalPt = { x: padX + anatomy.footRightX * drawW, y: padY + anatomy.groundV * drawH };

  const rightSocketReserved = isSocketReserved(actor.id, 'hand_r', poseTimeSec, shot.beatEvents);
  const leftSocketReserved = isSocketReserved(actor.id, 'hand_l', poseTimeSec, shot.beatEvents);
  const rightBusy = Boolean(pack.skinnedMesh?.rightHasRigidProp);
  const leftBusy = Boolean(pack.skinnedMesh?.leftHasRigidProp);
  let effLeftArmSwing = steppedPose.leftArmSwing;
  let effRightArmSwing = steppedPose.rightArmSwing;
  if (
    !rightSocketReserved &&
    rightBusy &&
    !leftBusy &&
    (shot.action === 'wave' ||
      steppedPose.gestureMode === 'wave' ||
      (steppedPose.rightArmSwing > 0.55 && steppedPose.leftArmSwing < 0.35))
  ) {
    effLeftArmSwing = Math.max(steppedPose.leftArmSwing, steppedPose.rightArmSwing);
    effRightArmSwing = Math.min(0.22, steppedPose.leftArmSwing);
  }

  const ambientTint = resolveNightAmbientTint(world);
  const customMouths = resolveCustomMouthMap(actor);

  // Terrain, Collider & Prop World Evaluation (Faz 4C/4D)
  const terrainField = buildTerrainField25D(world);
  const footLXNorm =
    steppedPose.groundX +
    (anatomy.footLeftX - anatomy.centerX) * (drawW / Math.max(1, stageW));
  const footRXNorm =
    steppedPose.groundX +
    (anatomy.footRightX - anatomy.centerX) * (drawW / Math.max(1, stageW));
  const groundComp = computeBilateralGroundCompensation(
    terrainField,
    footLXNorm,
    footRXNorm,
    steppedPose.groundY,
    stageH
  );

  const stance: StanceGaitId | undefined = activeBeat?.stance ?? actorTrack?.stance;
  const gesture: GestureOverlayId | undefined = activeBeat?.gesture ?? actorTrack?.gesture;
  const personality =
    actorTrack?.personality ?? actor.masterRig?.actingProfile?.defaultPersonality;
  const listenerReaction = activeBeat?.listenerReaction ?? actorTrack?.listenerReaction;

  let colliderOut: EvaluatedSceneColliderOutput | null = null;
  if (shot.sceneColliders && shot.sceneColliders.length > 0) {
    let bestCol: SceneColliderSpec | null = null;
    let bestDist = Infinity;
    for (let ci = 0; ci < shot.sceneColliders.length; ci++) {
      const col = shot.sceneColliders[ci];
      const dx = Math.abs(col.groundX - steppedPose.groundX);
      const maxReach = Math.max(0.32, col.widthNorm * 1.4);
      if (dx <= maxReach && dx < bestDist) {
        bestDist = dx;
        bestCol = col;
      }
    }
    if (bestCol) {
      colliderOut = evaluateSceneColliderInteraction(bestCol, actor.id, {
        groundX: steppedPose.groundX,
        groundY: steppedPose.groundY,
        facing: steppedPose.facing,
        stance,
        stageW,
        stageH,
        actorW: drawW,
        actorH: drawH,
      });
    }
  }

  let propEvalResult: PropWorldEvaluationResult | null = null;
  const hasActorPropBeat = Boolean(
    shot.beatEvents?.some(
      (ev) =>
        ev.propSpec &&
        (ev.actorId === actor.id || ev.propSpec.targetActorId === actor.id)
    )
  );
  if (effectivePropId !== 'none' || hasActorPropBeat) {
    const propIdToEval: CatalogPropId =
      effectivePropId !== 'none'
        ? effectivePropId
        : shot.beatEvents!.find(
            (ev) =>
              ev.propSpec &&
              (ev.actorId === actor.id || ev.propSpec.targetActorId === actor.id)
          )!.propSpec!.propId;
    const propEvents =
      shot.beatEvents && shot.beatEvents.some((ev) => ev.propSpec?.propId === propIdToEval)
        ? shot.beatEvents
        : [
            {
              id: `implicit-hold-${actor.id}-${shot.id}`,
              actorId: actor.id,
              startSec: 0,
              endSec: Math.max(0.5, shot.durationSec),
              propSpec: {
                propId: propIdToEval,
                op: 'hold' as const,
                socket: (actorTrack?.propSocket ?? 'hand_r') as PropSocketId,
              },
            },
          ];
    propEvalResult = evaluatePropWorldState({
      propId: propIdToEval,
      events: propEvents,
      tSec: poseTimeSec,
      terrain: terrainField,
      boundarySnapshot: opts?.sceneBoundaryState?.propContinuity?.[propIdToEval] ?? null,
      world,
      timingEnvelope: timingRes.envelope,
    });
  }

  const isRigidMechActor = Boolean(
    pack.skinnedMesh?.isRigidMechanical || pack.skinnedMesh?.facialProfile?.isRigidMechanical
  );
  const applyActingOverlay = Boolean(
    stance || gesture || personality || listenerReaction || activeBeat
  );
  const actingOut = applyActingOverlay
    ? evaluateActingChoreography({
        actorId: actor.id,
        shotId: shot.id,
        creatureClass: creatureCls,
        isRigidMechanical: isRigidMechActor,
        stance: stance ?? 'stand-neutral',
        gesture: gesture ?? 'wave-greet',
        personality,
        listenerReaction,
        env: timingRes.envelope,
        tSec: poseTimeSec,
        facing: steppedPose.facing,
        boundsW: drawW,
        boundsH: drawH,
        shoulderLeftPos: {
          x: padX + anatomy.shoulderLeftX * drawW,
          y: padY + anatomy.shoulderY * drawH,
        },
        shoulderRightPos: {
          x: padX + anatomy.shoulderRightX * drawW,
          y: padY + anatomy.shoulderY * drawH,
        },
        chestCenterPos: {
          x: padX + anatomy.centerX * drawW,
          y: padY + ((anatomy.shoulderY + anatomy.hipV) * 0.5) * drawH,
        },
        torsoRadiusPx: drawW * 0.14,
        accessoryClearance: actor.masterRig?.actingProfile?.accessoryClearance ?? null,
        reservedSockets: { left: leftSocketReserved, right: rightSocketReserved },
        activeBeat,
      })
    : null;

  const mergedIkOverrides: RiggedIKOverrides | null = (() => {
    const hasAny =
      Boolean(opts?.ikOverrides) ||
      Boolean(colliderOut?.ikOverrides) ||
      Boolean(actingOut && gesture && (actingOut.ikOverrides.handLeft || actingOut.ikOverrides.handRight)) ||
      Boolean(
        propEvalResult &&
          (Math.abs(propEvalResult.cushionIkOffset.x) > 1e-5 ||
            Math.abs(propEvalResult.cushionIkOffset.y) > 1e-5)
      );
    if (!hasAny) return null;
    const out: RiggedIKOverrides = {
      ...(colliderOut?.ikOverrides ?? {}),
      ...(actingOut && gesture ? actingOut.ikOverrides : {}),
      ...(opts?.ikOverrides ?? {}),
    };
    if (
      propEvalResult &&
      (Math.abs(propEvalResult.cushionIkOffset.x) > 1e-5 ||
        Math.abs(propEvalResult.cushionIkOffset.y) > 1e-5)
    ) {
      const dxPx = propEvalResult.cushionIkOffset.x * drawW;
      const dyPx = -propEvalResult.cushionIkOffset.y * drawH;
      if (propEvalResult.socket === 'hand_l') {
        const base = out.handLeft ?? {
          x: padX + anatomy.handLeftX * drawW,
          y: padY + anatomy.handLeftY * drawH,
        };
        out.handLeft = { x: base.x + dxPx, y: base.y + dyPx };
      } else {
        const base = out.handRight ?? handRightPt;
        out.handRight = { x: base.x + dxPx, y: base.y + dyPx };
      }
    }
    return out;
  })();

  const effectiveYawForKey =
    overrideYawDeg ??
    shot.viewYawDeg ??
    (steppedPose.facing < 0
      ? -Math.min(85, Math.abs(shot.headAngleX) + 35)
      : Math.min(85, Math.abs(shot.headAngleX)));
  const effYawRadForArms = (effectiveYawForKey * Math.PI) / 180;
  const effSinYawForArms = Math.sin(effYawRadForArms);
  const effLeftIsFront =
    Math.abs(effSinYawForArms) > 1e-6 ? effSinYawForArms > 0 : steppedPose.facing >= 0;
  const effBackArmRegion: 2 | 3 = opts?.backArmRegion ?? (effLeftIsFront ? 3 : 2);
  const gazeLockMode =
    opts?.gazeLockMode ??
    actorTrack?.gazeLockMode ??
    timingRes.activeBeat?.faceCue?.gazeLockMode ??
    'auto';
  const faceCueSig = `${steppedPose.viseme}:${Math.round(steppedPose.mouthOpen * 100)}:${Math.round(
    steppedPose.blink * 100
  )}:${Math.round(steppedPose.eyeLeadX * 200)}:${Math.round(
    (steppedPose.eyeLeadY ?? 0) * 200
  )}:${shot.emotion}:${gazeLockMode}`;
  const ikOverridesHash = mergedIkOverrides
    ? `${mergedIkOverrides.handLeft ? `${Math.round(mergedIkOverrides.handLeft.x)}:${Math.round(mergedIkOverrides.handLeft.y)}` : 'n'}|${mergedIkOverrides.handRight ? `${Math.round(mergedIkOverrides.handRight.x)}:${Math.round(mergedIkOverrides.handRight.y)}` : 'n'}|${mergedIkOverrides.footLeft ? `${Math.round(mergedIkOverrides.footLeft.x)}:${Math.round(mergedIkOverrides.footLeft.y)}` : 'n'}|${mergedIkOverrides.footRight ? `${Math.round(mergedIkOverrides.footRight.x)}:${Math.round(mergedIkOverrides.footRight.y)}` : 'n'}|${mergedIkOverrides.headOffset ? `${Math.round(mergedIkOverrides.headOffset.x)}:${Math.round(mergedIkOverrides.headOffset.y)}` : 'n'}`
    : 'none';
  const cacheKey = `${actor.id}:${shot.id}`;
  const effPrevEyeLeadX = opts?.prevEyeLeadX ?? _filmPrevEyeLeadXMap.get(cacheKey);
  const hasActiveSpeechOrBlinkOrGaze =
    steppedPose.mouthOpen > 0.02 ||
    steppedPose.blink > 0.02 ||
    (effPrevEyeLeadX !== undefined &&
      Math.abs((steppedPose.eyeLeadX ?? 0) - effPrevEyeLeadX) > 0.005);

  const prevEndPose =
    opts?.prevShotEndPose ??
    opts?.sceneBoundaryState?.prevShotEndPoseByActor?.[actor.id] ??
    null;

  const canCacheSteppedActorBuf =
    !needSeparateBodyBuf &&
    !useCloudMultiPart &&
    effectivePropId === 'none' &&
    !mergedIkOverrides &&
    !opts?.poseLimits &&
    !applyActingOverlay &&
    !colliderOut &&
    layerFilter === 'all' &&
    !hasActiveSpeechOrBlinkOrGaze &&
    !(Boolean(prevEndPose) && poseTimeSec < 0.18) &&
    !(masterCache && masterCache.getAvailableAngles().length >= 2);
  const boilTickStep = Math.floor(poseTimeSec * 6);
  const steppedCacheKey = computeSteppedPoseCacheKey(
    timingRes.cadenceIntervalIndex,
    poseTimeSec
  );
  const actorPoseSig = canCacheSteppedActorBuf
    ? `${actor.id}|${shot.id}|${getSourceImageIdentityId(sourceImg)}:${getCanvasRevision(sourceImg)}|${bufW}x${bufH}|${effSetId}|${world.timeOfDay ?? ''}|${world.klausLighting ? 1 : 0}|${Math.round(world.lightAngleDeg)}|${Math.round(lightningFlash * 20)}|${shot.emotion}|${overrideUniversalAction ?? shot.universalAction ?? shot.action}|${Math.round(effectiveYawForKey * 2)}|${steppedPose.facing}|${steppedPose.viseme}|${Math.round(steppedPose.mouthOpen * 40)}|${Math.round(steppedPose.blink * 20)}|${Math.round(steppedPose.bodyLeanRad * 240)}|${Math.round(steppedPose.headTiltRad * 240)}|${Math.round(steppedPose.headYawRad * 240)}|${Math.round(effLeftArmSwing * 240)}|${Math.round(effRightArmSwing * 240)}|${Math.round(steppedPose.leftLegPhase * 240)}|${Math.round(steppedPose.rightLegPhase * 240)}|${Math.round(steppedPose.leftFootLift * 240)}|${Math.round(steppedPose.rightFootLift * 240)}|${Math.round(steppedPose.squashX * 240)}|${Math.round(steppedPose.squashY * 240)}|${Math.round(steppedPose.groundX * 4096)}|${Math.round(steppedPose.groundY * 4096)}|${Math.round((steppedPose.leftWristLag ?? 0) * 240)}|${Math.round((steppedPose.rightWristLag ?? 0) * 240)}|${Math.round((steppedPose.leftFootRoll ?? 0) * 240)}|${Math.round((steppedPose.rightFootRoll ?? 0) * 240)}|${Math.round((steppedPose.chestCounterRad ?? 0) * 240)}|${Math.round((steppedPose.headLagY ?? 0) * 240)}|${Math.round((steppedPose.shoulderShrugL ?? 0) * 240)}|${Math.round((steppedPose.shoulderShrugR ?? 0) * 240)}|${Math.round(steppedPose.eyeLeadX * 240)}|${Math.round((steppedPose.eyeLeadY ?? 0) * 240)}|${faceCueSig}|${ikOverridesHash}|${layerFilter}|${actor.styleDna.paperBaseColor ?? ''}|${boilTickStep}|${steppedCacheKey}`
    : '';
  const effScreenZoom = screenSpaceZoom > 0.1 ? screenSpaceZoom : 0;
  const targetBakeZoom =
    effScreenZoom > 0.1 ? Math.min(3.5, Math.ceil(effScreenZoom * 4) / 4) : 0;
  const tightMarginX = Math.max(32, Math.round(drawW * 0.35), Math.round(drawH * 0.25));
  const tightMarginTop = Math.max(32, Math.round(drawH * (isHighJump ? 0.45 : 0.22)));
  const tightMarginBot = Math.max(24, Math.round(drawH * 0.15));
  let cropX = effectivePropId === 'none' ? Math.max(0, padX - tightMarginX) : 0;
  let cropY = effectivePropId === 'none' ? Math.max(0, padY - tightMarginTop) : 0;
  let cropW =
    effectivePropId === 'none'
      ? Math.min(bufW - cropX, drawW + tightMarginX * 2)
      : bufW;
  let cropH =
    effectivePropId === 'none'
      ? Math.min(bufH - cropY, drawH + tightMarginTop + tightMarginBot)
      : bufH;
  if (effectivePropId === 'none' && steppedPose.facing < 0) {
    const rightMargin = bufW - (cropX + cropW);
    const safeMargin = Math.min(cropX, rightMargin);
    cropX = Math.max(0, safeMargin);
    cropW = Math.min(bufW - cropX, bufW - safeMargin * 2);
  }

  const prevSlotCache =
    canCacheSteppedActorBuf && _steppedCanvasOwnerBySlot.get(slotIdx) === cacheKey
      ? _steppedActorSlotCache.get(cacheKey)
      : undefined;
  if (
    prevSlotCache &&
    prevSlotCache.useGpuPrimary === useGpuPrimary &&
    prevSlotCache.canvas === charBuf &&
    prevSlotCache.sig === actorPoseSig
  ) {
    _steppedActorSlotCache.delete(cacheKey);
    _steppedActorSlotCache.set(cacheKey, prevSlotCache);
    let screenCharBuf = prevSlotCache.screenCanvas;
    let curBakeZoom = prevSlotCache.screenBakeZoom;
    let curBufW = prevSlotCache.screenBufW;
    let curBufH = prevSlotCache.screenBufH;
    let curCropX = prevSlotCache.screenCropX;
    let curCropY = prevSlotCache.screenCropY;
    let curCropW = prevSlotCache.screenCropW;
    let curCropH = prevSlotCache.screenCropH;
    const needBakeUpdate =
      effScreenZoom > 0.1 &&
      (!screenCharBuf ||
        effScreenZoom > curBakeZoom + 1e-4 ||
        curBakeZoom - effScreenZoom > 0.3 ||
        curCropW !== cropW ||
        curCropH !== cropH);
    if (needBakeUpdate) {
      curBakeZoom = targetBakeZoom;
      curCropX = cropX;
      curCropY = cropY;
      curCropW = cropW;
      curCropH = cropH;
      curBufW = Math.max(16, Math.round(cropW * curBakeZoom));
      curBufH = Math.max(16, Math.round(cropH * curBakeZoom));
      screenCharBuf = getScratchCanvas(`actor-screen-${slotIdx}-${layerFilter}`, curBufW, curBufH);
      const sctx = getFastOffscreen2D(screenCharBuf)!;
      sctx.clearRect(0, 0, screenCharBuf.width, screenCharBuf.height);
      sctx.imageSmoothingEnabled = true;
      sctx.drawImage(charBuf, cropX, cropY, cropW, cropH, 0, 0, curBufW, curBufH);
      prevSlotCache.screenCanvas = screenCharBuf;
      prevSlotCache.screenZoom = effScreenZoom;
      prevSlotCache.screenBakeZoom = curBakeZoom;
      prevSlotCache.screenBufW = curBufW;
      prevSlotCache.screenBufH = curBufH;
      prevSlotCache.screenCropX = curCropX;
      prevSlotCache.screenCropY = curCropY;
      prevSlotCache.screenCropW = curCropW;
      prevSlotCache.screenCropH = curCropH;
    } else if (effScreenZoom > 0.1) {
      prevSlotCache.screenZoom = effScreenZoom;
    }
    const footX = steppedPose.groundX * stageW;
    const footY = steppedPose.groundY * stageH;
    const cachedSoleY =
      prevSlotCache.soleBufY ??
      Math.max(prevSlotCache.footLeftLocalPt.y, prevSlotCache.footRightLocalPt.y);
    const drawLeft = footX - soleBufX;
    const drawTop = footY - cachedSoleY;
    return {
      actor,
      shot,
      pose: steppedPose,
      charBuf,
      screenCharBuf: effScreenZoom > 0.1 ? screenCharBuf : null,
      screenZoom: effScreenZoom,
      screenCropX: curCropX,
      screenCropY: curCropY,
      screenCropW: curCropW,
      screenCropH: curCropH,
      screenBufW: curBufW,
      screenBufH: curBufH,
      bufW,
      bufH,
      drawW,
      drawH,
      footX,
      footY,
      drawLeft,
      drawTop,
      soleBufX,
      soleBufY: cachedSoleY,
      liftPx,
      handRightX: prevSlotCache.handRightPt.x,
      handRightY: prevSlotCache.handRightPt.y,
      flWorldX: drawLeft + prevSlotCache.footLeftLocalPt.x,
      frWorldX: drawLeft + prevSlotCache.footRightLocalPt.x,
      lx,
      isNightWorld,
      layerFilter,
      gpuActorDraw: prevSlotCache.gpuActorDraw,
      facialFrameData: prevSlotCache.facialFrameData,
      depthBlobKey: decomposedDepthBlobKey,
      normalBlobKey: decomposedNormalBlobKey,
      decomposedSourceEngine,
      inHitStop: timingRes.inHitStop,
      inSnapHold: timingRes.inSnapHold,
      stepAgeMs: timingRes.stepAgeMs,
      floorSkidTriggered: opts?.floorSkidTriggered,
    };
  }

  let gpuActorDraw: PreparedGpuActorDraw | null = null;
  let facialFrameData: Float32Array | null = null;
  let useGpuFacePipeline = false;

  cctx.clearRect(0, 0, charBuf.width, charBuf.height);
  if (needSeparateBodyBuf) {
    bctx.clearRect(0, 0, bodyBuf.width, bodyBuf.height);
  }

  if (useCloudMultiPart && decomposedParts && decomposedPartBitmaps) {
    const sx = drawW / Math.max(1, srcW);
    const sy = drawH / Math.max(1, srcH);
    const sorted = [...decomposedParts].sort((a, b) => a.zIndex - b.zIndex);
    const cloudLiftPx = steppedPose.verticalLiftNorm * drawH;
    const hipX = soleBufX;
    const hipY = soleBufY - cloudLiftPx;
    const bodyTiltRad = (steppedPose.facing < 0 ? -steppedPose.bodyLeanRad : steppedPose.bodyLeanRad) * 0.55;
    const cosBody = Math.cos(bodyTiltRad);
    const sinBody = Math.sin(bodyTiltRad);

    const mapBodyPt = (lx0: number, ly0: number): { x: number; y: number } => {
      const sx0 = (lx0 - hipX) * steppedPose.squashX;
      const sy0 = (ly0 - hipY) * steppedPose.squashY;
      const rx = sx0 * cosBody - sy0 * sinBody + hipX;
      const ry = sx0 * sinBody + sy0 * cosBody + hipY;
      return { x: steppedPose.facing < 0 ? 2 * hipX - rx : rx, y: ry };
    };

    const getPartTransform = (part: (typeof sorted)[number]) => {
      const px = padX + (part.x + part.pivotX) * sx;
      const py = padY + (part.y + part.pivotY) * sy - cloudLiftPx;
      let rot = 0;
      let offX = 0;
      let offY = 0;
      let scaleX = 1;
      if (part.role === 'head') {
        rot = steppedPose.facing < 0 ? -steppedPose.headTiltRad : steppedPose.headTiltRad;
        offX = Math.sin(steppedPose.headYawRad) * drawW * 0.045 * steppedPose.facing;
        scaleX = 1 - Math.abs(Math.sin(steppedPose.headYawRad)) * 0.12;
      } else if (part.role === 'arm_l') {
        rot = effLeftArmSwing * 0.52;
      } else if (part.role === 'arm_r') {
        rot = -effRightArmSwing * 0.52;
      } else if (part.role === 'leg_l') {
        rot = -steppedPose.leftLegPhase * 0.34;
        offY = -steppedPose.leftFootLift * drawH * 0.06;
      } else if (part.role === 'leg_r') {
        rot = -steppedPose.rightLegPhase * 0.34;
        offY = -steppedPose.rightFootLift * drawH * 0.06;
      } else if (part.role === 'torso') {
        rot = (steppedPose.facing < 0 ? -steppedPose.bodyLeanRad : steppedPose.bodyLeanRad) * 0.35;
      }
      return { px, py, rot, offX, offY, scaleX };
    };

    const mapCloudPartPt = (
      part: (typeof sorted)[number] | undefined,
      baseX: number,
      baseY: number
    ): { x: number; y: number } => {
      if (!part) return mapBodyPt(baseX, baseY - cloudLiftPx);
      const tf = getPartTransform(part);
      const ux = baseX - tf.px;
      const uy = baseY - cloudLiftPx - tf.py;
      const c = Math.cos(tf.rot);
      const s = Math.sin(tf.rot);
      const lx0 = tf.px + tf.offX + ux * tf.scaleX * c - uy * s;
      const ly0 = tf.py + tf.offY + ux * tf.scaleX * s + uy * c;
      return mapBodyPt(lx0, ly0);
    };

    bctx.save();
    if (steppedPose.facing < 0) {
      bctx.translate(hipX, 0);
      bctx.scale(-1, 1);
      bctx.translate(-hipX, 0);
    }
    bctx.translate(hipX, hipY);
    bctx.rotate(bodyTiltRad);
    bctx.scale(steppedPose.squashX, steppedPose.squashY);
    bctx.translate(-hipX, -hipY);

    let headPart: (typeof sorted)[number] | undefined;
    let torsoPart: (typeof sorted)[number] | undefined;
    let armLPart: (typeof sorted)[number] | undefined;
    let armRPart: (typeof sorted)[number] | undefined;
    let legLPart: (typeof sorted)[number] | undefined;
    let legRPart: (typeof sorted)[number] | undefined;

    for (const part of sorted) {
      if (part.role === 'head' && !headPart) headPart = part;
      else if (part.role === 'torso' && !torsoPart) torsoPart = part;
      else if (part.role === 'arm_l' && !armLPart) armLPart = part;
      else if (part.role === 'arm_r' && !armRPart) armRPart = part;
      else if (part.role === 'leg_l' && !legLPart) legLPart = part;
      else if (part.role === 'leg_r' && !legRPart) legRPart = part;
    }

    const cloudArms = sorted.filter((p) => p.role === 'arm_l' || p.role === 'arm_r');
    const cloudBackRole =
      cloudArms.length >= 2
        ? cloudArms[0].role
        : (armRPart ?? armLPart)?.role ?? 'arm_r';
    const cloudFrontRole =
      cloudArms.length >= 2
        ? cloudArms[cloudArms.length - 1].role
        : cloudArms.length === 1
          ? cloudArms[0].role === 'arm_r'
            ? 'arm_l'
            : 'arm_r'
          : (armLPart ?? armRPart)?.role ?? 'arm_l';

    for (const part of sorted) {
      const shouldDrawPart =
        layerFilter === 'all' ||
        (layerFilter === 'arm_back' && part.role === cloudBackRole) ||
        (layerFilter === 'arm_front' && part.role === cloudFrontRole) ||
        (layerFilter === 'body_no_arms' && part.role !== 'arm_l' && part.role !== 'arm_r');
      if (!shouldDrawPart) continue;
      const bmp = decomposedPartBitmaps.get(part.blobKey);
      if (!bmp) continue;
      const tf = getPartTransform(part);
      bctx.save();
      bctx.translate(tf.px + tf.offX, tf.py + tf.offY);
      bctx.rotate(tf.rot);
      bctx.scale(tf.scaleX, 1);
      bctx.drawImage(bmp, -part.pivotX * sx, -part.pivotY * sy, part.w * sx, part.h * sy);
      bctx.restore();
    }
    bctx.restore();

    const anchorHead = headPart ?? torsoPart;
    neckPt = mapCloudPartPt(torsoPart ?? anchorHead, neckPt.x, neckPt.y);
    mouthPt = mapCloudPartPt(anchorHead, mouthPt.x, mouthPt.y);
    headTopPt = mapCloudPartPt(anchorHead, headTopPt.x, headTopPt.y);
    const activeHandPart =
      steppedPose.facing >= 0 ? (armRPart ?? torsoPart) : (armLPart ?? armRPart ?? torsoPart);
    handRightPt = mapCloudPartPt(activeHandPart, handRightPt.x, handRightPt.y);
    footLeftLocalPt = mapCloudPartPt(legLPart ?? torsoPart, footLeftLocalPt.x, footLeftLocalPt.y);
    footRightLocalPt = mapCloudPartPt(legRPart ?? torsoPart, footRightLocalPt.x, footRightLocalPt.y);
  } else {
    const effectiveAction =
      overrideUniversalAction ??
      shot.universalAction ??
      (actor.creatureClass && actor.creatureClass !== 'humanoid'
        ? UNIVERSAL_CREATURE_CATALOG[actor.creatureClass].defaultAction
        : undefined);
    const effectiveYawDeg =
      overrideYawDeg ??
      shot.viewYawDeg ??
      (steppedPose.facing < 0
        ? -Math.min(85, Math.abs(shot.headAngleX) + 35)
        : Math.min(85, Math.abs(shot.headAngleX)));

    const overlapCascade: OverlapCascadeOutput = evaluateOverlapChainScrubDeterministic(
      (sampleTSec) => {
        const sp =
          Math.abs(sampleTSec - poseTimeSec) < 1e-5
            ? steppedPose
            : evaluateCharacterPose25D(shot, sampleTSec, world.horizonY, liveOverride);
        return {
          bodyLeanRad: sp.bodyLeanRad,
          verticalLiftNorm: sp.verticalLiftNorm,
          leftArmSwing: sp.leftArmSwing,
          rightArmSwing: sp.rightArmSwing,
          velocity: sp.velocity,
          stillnessMask: sp.stillnessMask ?? timingRes.stillnessMask,
        };
      },
      poseTimeSec
    );

    const actingDelta = actingOut?.poseDelta;
    const nhDeltas: CreatureBoneDeltaMap | null = actingOut?.nonHumanoidDeltas ?? null;
    const nhSquashDelta = nhDeltas && !nhDeltas.psdDisabled ? nhDeltas.squashDelta : 0;
    const baseSqY =
      (actingDelta?.squashY ?? steppedPose.squashY) + nhSquashDelta;
    const clampedSqY = Math.max(SQUASH_SPEC.MIN_Y, Math.min(SQUASH_SPEC.MAX_Y, baseSqY));

    const tremorShiftX =
      !actingDelta &&
      timingRes.inSnapHold &&
      !timingRes.inHitStop &&
      timingRes.stillnessMask > 0 &&
      timingRes.movingHoldTremorPx !== 0
        ? (timingRes.movingHoldTremorPx / Math.max(1, drawW)) * timingRes.stillnessMask
        : 0;

    const rawArtPose: ArticulatedCartoonPose & {
      viewYawRad?: number;
      gestureMode?: FilmGestureMode;
    } = {
      hipShiftX: (actingDelta?.hipShiftX ?? 0) + tremorShiftX,
      hipLiftY:
        (actingDelta?.hipLiftY ?? steppedPose.verticalLiftNorm) +
        (nhDeltas?.pelvisOffsetY ?? 0) -
        (propEvalResult?.pelvisDropNorm ?? 0),
      squashY: clampedSqY,
      squashX: 1 / clampedSqY,
      torsoLeanRad:
        colliderOut?.torsoLeanOverrideRad ??
        (actingDelta?.torsoLeanRad ?? steppedPose.bodyLeanRad) +
          (propEvalResult?.torsoLeanDeltaRad ?? 0),
      chestCounterRad:
        actingDelta?.chestCounterRad ?? overlapCascade.chestCounterRad,
      headTiltRad:
        (actingDelta?.headTiltRad ?? steppedPose.headTiltRad) +
        overlapCascade.headTiltRad * 0.35,
      headLagY: (actingDelta?.headLagY ?? 0) + overlapCascade.headLagY,
      headTurnX: Math.max(
        -1,
        Math.min(1, steppedPose.headYawRad / 0.55 + (actingDelta?.headTurnX ?? 0))
      ),
      leftArmAngle:
        actingDelta && gesture
          ? actingDelta.leftArmAngle ?? effLeftArmSwing
          : effLeftArmSwing,
      rightArmAngle:
        actingDelta && gesture
          ? actingDelta.rightArmAngle ?? effRightArmSwing
          : effRightArmSwing,
      leftArmLag: overlapCascade.leftArmLag,
      rightArmLag: overlapCascade.rightArmLag,
      shoulderShrugL:
        (actingDelta?.shoulderShrugL ?? steppedPose.shoulderShrugL ?? 0) +
        overlapCascade.shoulderShrugL,
      shoulderShrugR:
        (actingDelta?.shoulderShrugR ?? steppedPose.shoulderShrugR ?? 0) +
        overlapCascade.shoulderShrugR,
      leftLegStride: actingDelta?.leftLegStride ?? steppedPose.leftLegPhase,
      rightLegStride: actingDelta?.rightLegStride ?? steppedPose.rightLegPhase,
      leftFootLift: actingDelta?.leftFootLift ?? steppedPose.leftFootLift,
      rightFootLift: actingDelta?.rightFootLift ?? steppedPose.rightFootLift,
      leftFootRoll: steppedPose.leftFootRoll,
      rightFootRoll: steppedPose.rightFootRoll,
      leftWristLag: (steppedPose.leftWristLag ?? 0) + overlapCascade.leftWristLag,
      rightWristLag: (steppedPose.rightWristLag ?? 0) + overlapCascade.rightWristLag,
      footContact: steppedPose.footContact,
      contactSide: steppedPose.contactSide,
      mouthOpen: Math.max(steppedPose.mouthOpen, actingDelta?.mouthOpen ?? 0),
      viseme: steppedPose.viseme,
      blink:
        actingDelta?.blink !== undefined
          ? actingDelta.blink
          : steppedPose.blink,
      facing: steppedPose.facing,
      viewYawRad: (effectiveYawDeg * Math.PI) / 180,
      gestureMode: actingDelta?.gestureMode ?? steppedPose.gestureMode ?? 'none',
    };
    const artPose: ArticulatedCartoonPose & {
      viewYawRad?: number;
      gestureMode?: FilmGestureMode;
    } = blendCrossShotContinuityInPlace(rawArtPose, prevEndPose, poseTimeSec, 0.18);

    const klausLight: KlausLightConfig | null = world.klausLighting
      ? {
          lx,
          ly,
          rimR:
            lightningFlash > 0.1
              ? 0.86
              : effSetId === 'moonlit-forest'
                ? 0.62
                : effSetId === 'cosmic-nebula'
                  ? 0.78
                  : effSetId === 'concert-stage'
                    ? 1.0
                    : 1.0,
          rimG:
            lightningFlash > 0.1
              ? 0.93
              : effSetId === 'moonlit-forest'
                ? 0.86
                : effSetId === 'cosmic-nebula'
                  ? 0.68
                  : effSetId === 'concert-stage'
                    ? 0.76
                    : 0.83,
          rimB:
            lightningFlash > 0.1
              ? 1.0
              : effSetId === 'moonlit-forest' || effSetId === 'cosmic-nebula'
                ? 1.0
                : effSetId === 'concert-stage'
                  ? 0.88
                  : 0.48,
          rimStrength: lightningFlash > 0.1 ? 0.76 + lightningFlash * 0.42 : isNightWorld ? 0.84 : 0.76,
          shadowR: effSetId === 'golden-hill' || effSetId === 'canyon-chase' ? 0.24 : 0.06,
          shadowG: effSetId === 'golden-hill' || effSetId === 'canyon-chase' ? 0.12 : 0.09,
          shadowB: effSetId === 'golden-hill' ? 0.19 : effSetId === 'canyon-chase' ? 0.14 : 0.22,
          shadowStrength: effSetId === 'golden-hill' ? 0.24 : isNightWorld ? 0.38 : 0.30,
        }
      : null;

    type BaseCartoonOpts = NonNullable<Parameters<typeof renderMultiLayerRiggedCharacter>[4]>;
    const sharedRenderOpts: BaseCartoonOpts & {
      nightHalo?: boolean;
      ambientTint?: { r: number; g: number; b: number; strength: number };
      customMouths?: Partial<Record<'closed' | 'A' | 'E' | 'O', CanvasImageSource>>;
      yawDeg: number;
    } = {
      boilTick: Math.floor(poseTimeSec * 6),
      nightLampPos: null,
      nightHalo: false,
      ambientTint,
      customMouths,
      emotion: shot.emotion,
      eyeLeadX: steppedPose.eyeLeadX,
      klausLight,
      forceCpuRaster: opts?.forceCpuRaster,
      universalAction: effectiveAction,
      yawDeg: effectiveYawDeg,
      layerFilter,
      backArmRegion: effBackArmRegion,
    };

    const useMultiViewRig = Boolean(masterCache && masterCache.getAvailableAngles().length >= 2);
    const activeDirectMesh = !useMultiViewRig
      ? pack.useMultiPart && pack.skinnedMesh
        ? pack.skinnedMesh
        : !pack.useMultiPart &&
            pack.skinnedMesh &&
            pack.skinnedMesh.creatureClass &&
            pack.skinnedMesh.creatureClass !== 'humanoid' &&
            pack.skinnedMesh.bones.length >= 6
          ? pack.skinnedMesh
          : !pack.useMultiPart && pack.silhouetteMesh
            ? pack.silhouetteMesh
            : null
      : null;
    const canCpuPutImage =
      typeof ImageData !== 'undefined' && typeof bctx.putImageData === 'function';
    const cachedMeshPixels =
      activeDirectMesh &&
      pack.filledCanvas &&
      (useGpuPrimary || canCpuPutImage)
        ? getOrComputeCharacterSourcePixels(pack.filledCanvas)
        : null;

    const anchors = useMultiViewRig
      ? renderMasterRigCharacter(
          bctx,
          masterCache!,
          pack,
          artPose,
          { x: padX, y: padY, w: drawW, h: drawH },
          sharedRenderOpts
        ).anchors
      : cachedMeshPixels && activeDirectMesh
        ? (() => {
            const mesh = activeDirectMesh;
            const bounds = { x: padX, y: padY, w: drawW, h: drawH };
            const facingLeft = artPose.facing < 0;
            if (!useGpuPrimary && _filmSkinnedPosBuf.length < mesh.vertexCount * 2) {
              _filmSkinnedPosBuf = new Float32Array(mesh.vertexCount * 2);
            }

            const meshWithCompatFlags = mesh as ConformingSkinnedMesh & {
              hasFacialDecomposition?: boolean;
              facePartRoles?: unknown;
            };
            const meshHasFacialDecomp = Boolean(
              mesh.facialProfile ||
                mesh.faceAuxAtlas ||
                mesh.faceMetaUint16 ||
                (mesh.headVertexCount ?? 0) > 0 ||
                meshWithCompatFlags.hasFacialDecomposition ||
                meshWithCompatFlags.facePartRoles
            );
            useGpuFacePipeline =
              opts?.useGpuFacePipeline !== undefined
                ? Boolean(opts.useGpuFacePipeline)
                : Boolean(meshHasFacialDecomp || useGpuPrimary);

            let faceMorphBank: FaceBlendshapeBank | null = null;
            let faceRuntime: FaceRuntimeCpuParams | null = null;
            let quantizedFaceMorphHash = 0;

            if (useGpuFacePipeline) {
              const effProfile =
                mesh.facialProfile ?? buildFallbackFilmFacialProfile(pack, actor);
              if ((mesh.headVertexCount ?? 0) > 0) {
                faceMorphBank = _filmFaceBankCache.get(mesh) ?? null;
                if (!faceMorphBank) {
                  faceMorphBank = buildFaceBlendshapeBank(mesh, {
                    facialProfile: effProfile,
                    drawW,
                    drawH,
                  });
                  _filmFaceBankCache.set(mesh, faceMorphBank);
                }
              }

              let actingState = _filmFacialActingStateCache.get(pack) ?? null;
              if (!actingState) {
                actingState = createFacialActingState();
                _filmFacialActingStateCache.set(pack, actingState);
              }

              const fSlot = _filmFacialFrameCursor;
              _filmFacialFrameCursor = (_filmFacialFrameCursor + 1) & 7;
              const frameF32 = _filmFacialFrameF32Pool[fSlot];
              const frameU32 = _filmFacialFrameU32Pool[fSlot];
              const yawRad = (effectiveYawDeg * Math.PI) / 180;
              const effStepFps: FacialStepFps =
                opts?.stepFps ?? (poseStepFps === 24 ? 24 : 12);

              quantizedFaceMorphHash = evaluateFaceRuntimeStateZeroGC(
                actingState,
                {
                  profile: effProfile,
                  auxAtlas: mesh.faceAuxAtlas ?? null,
                  timeSec: poseTimeSec,
                  dtSec: opts?.dtSec,
                  stepFps: effStepFps,
                  emotion: shot.emotion,
                  viseme: steppedPose.viseme,
                  mouthOpen: steppedPose.mouthOpen,
                  isBilabialClosed:
                    steppedPose.viseme === 'closed' || steppedPose.mouthOpen < 0.06,
                  headYawRad: yawRad,
                  lookAtX: steppedPose.eyeLeadX,
                  lookAtY: steppedPose.eyeLeadY ?? 0,
                  gazeLockMode:
                    gazeLockMode === 'target-locked' ? 'target-locked' : 'free',
                  hasMirror: facingLeft,
                  actorSquashY: steppedPose.squashY,
                  collarU: anatomy.neckX,
                  collarV: faceMorphBank?.collarV ?? anatomy.headEndV,
                  headCenterV: anatomy.headCenterY,
                  headRadiusV: Math.max(0.08, Math.abs(anatomy.headEndV - anatomy.headCenterY)),
                  psiEffRad: yawRad,
                  rowsPerChannel: faceMorphBank?.rowsPerChannel ?? 1,
                  isSideProfile: Math.abs(effectiveYawDeg) >= 65,
                },
                frameF32,
                frameU32
              );
              if (artPose.blink > 0.02) {
                if (artPose.blink > frameF32[15]) frameF32[15] = artPose.blink;
                if (artPose.blink > frameF32[16]) frameF32[16] = artPose.blink;
                if (artPose.blink > frameF32[104]) frameF32[104] = artPose.blink;
                if (artPose.blink > frameF32[105]) frameF32[105] = artPose.blink;
              }
              facialFrameData = frameF32;
              faceRuntime = {
                morphWeights: frameF32.subarray(0, 32),
                faceMorphBank,
                cpuBasisTable: faceMorphBank?.cpuBasisTable ?? null,
                faceAuxAtlas: mesh.faceAuxAtlas ?? null,
                facialFrameBlockF32: frameF32,
                facialFrameBlockU32: frameU32,
                isRigidMechanical: Boolean(
                  mesh.isRigidMechanical || effProfile.isRigidMechanical
                ),
                isTransparentLineart: Boolean(effProfile.isTransparentLineart),
              };
            }

            let positions: Float32Array;
            let gpuBones: ReturnType<typeof evaluateConformingSkinnedMesh>['gpuBones'];
            let mirrorAxisX: number | null = null;
            let outAnchors: ReturnType<typeof renderMultiLayerRiggedCharacter>;
            let evaluatedBbox: { minX: number; minY: number; maxX: number; maxY: number } | null =
              null;
            let headActInfo: {
              pelvisX: number;
              headMapLocal: (u: number, v: number) => { x: number; y: number };
              headTotalRot: number;
              facialPack?: RiggedCharacterPack;
            } | null = null;

            const combinedPoseLimits: ArticulatedPoseLimits | null =
              opts?.poseLimits ||
              actingOut ||
              colliderOut?.limits ||
              Math.abs(groundComp.pelvisDropOffsetPx) > 1e-3 ||
              Math.abs(colliderOut?.pelvisDropOffsetPx ?? 0) > 1e-3
                ? {
                    ...(actingOut
                      ? {
                          maxTorsoRad: actingOut.maxTorsoRad,
                          minSafeLegDistRatio: actingOut.minSafeLegDistRatio,
                          maxLegUpRad: actingOut.maxLegUpRad,
                          maxWorldKneeRad: actingOut.maxWorldKneeRad,
                        }
                      : {}),
                    ...(colliderOut?.limits ?? {}),
                    ...(opts?.poseLimits ?? {}),
                    pelvisDropOffsetPx:
                      (opts?.poseLimits?.pelvisDropOffsetPx ?? 0) +
                      (colliderOut?.pelvisDropOffsetPx ?? 0) +
                      groundComp.pelvisDropOffsetPx,
                  }
                : null;
            const combinedPropArmState: DynamicPropArmState | null =
              opts?.propArmState ?? propEvalResult?.propArmState ?? null;
            const extendedIk: ExtendedRiggedIKOverrides | null =
              mergedIkOverrides || combinedPoseLimits || combinedPropArmState
                ? {
                    ...(mergedIkOverrides ?? {}),
                    limits: combinedPoseLimits,
                    propArmState: combinedPropArmState,
                  }
                : null;

            if (pack.useMultiPart && mesh === pack.skinnedMesh) {
              const ev = evaluateConformingSkinnedMesh(
                mesh,
                anatomy,
                artPose,
                bounds,
                extendedIk,
                useGpuPrimary ? undefined : _filmSkinnedPosBuf,
                useGpuPrimary,
                undefined,
                combinedPoseLimits,
                combinedPropArmState
              );
              positions = ev.positions;
              gpuBones = ev.gpuBones;
              mirrorAxisX = facingLeft ? ev.pelvisX : null;
              outAnchors = ev.anchors;
              evaluatedBbox = ev.screenBbox;
              headActInfo = {
                pelvisX: ev.pelvisX,
                headMapLocal: ev.headMapLocal,
                headTotalRot: ev.headTotalRot,
              };
            } else if (!pack.useMultiPart && mesh === pack.skinnedMesh) {
              const cls = mesh.creatureClass ?? 'quadruped';
              const cAct: UniversalActionId =
                effectiveAction ?? UNIVERSAL_CREATURE_CATALOG[cls].defaultAction;
              const nhDeltas = actingOut?.nonHumanoidDeltas ?? null;
              const isMechClamp = Boolean(
                mesh.isRigidMechanical || mesh.facialProfile?.isRigidMechanical
              );
              const effCreatureHeadTilt = isMechClamp
                ? Math.max(-0.04, Math.min(0.04, artPose.headTiltRad))
                : artPose.headTiltRad;
              const ev = evaluateUniversalCreatureMesh(
                mesh,
                bounds,
                {
                  timeSec: poseTimeSec,
                  action: cAct,
                  facingLeft,
                  headTiltRad: effCreatureHeadTilt,
                  mouthOpen: artPose.mouthOpen,
                  yawDeg: effectiveYawDeg,
                  hipShiftX: artPose.hipShiftX,
                  hipLiftY:
                    (artPose.hipLiftY ?? 0) + (nhDeltas?.pelvisOffsetY ?? 0),
                  ikOverrides: mergedIkOverrides,
                },
                useGpuPrimary,
                useGpuPrimary ? undefined : _filmSkinnedPosBuf
              );
              positions = ev.positions;
              gpuBones = ev.gpuBones;
              evaluatedBbox = ev.bbox;
              const pelvisX = bounds.x + anatomy.centerX * drawW;
              mirrorAxisX = facingLeft ? pelvisX : null;
              const toW = (pt: { x: number; y: number }) =>
                facingLeft ? { x: 2 * pelvisX - pt.x, y: pt.y } : pt;
              const headPt = toW(ev.headAnchor);
              const groundY = bounds.y + anatomy.groundV * drawH;
              outAnchors = {
                mouthScreen: { x: headPt.x, y: headPt.y + drawH * 0.04 },
                neckScreen: { x: headPt.x, y: headPt.y + drawH * 0.09 },
                footLeftScreen: toW({ x: bounds.x + drawW * 0.34, y: groundY }),
                footRightScreen: toW({ x: bounds.x + drawW * 0.66, y: groundY }),
                headTopScreen: { x: headPt.x, y: Math.max(bounds.y, headPt.y - drawH * 0.08) },
                handLeftScreen: toW({ x: bounds.x + drawW * 0.25, y: bounds.y + drawH * 0.52 }),
                handRightScreen: toW({ x: bounds.x + drawW * 0.75, y: bounds.y + drawH * 0.52 }),
                pelvisScreen: { x: pelvisX, y: bounds.y + anatomy.hipV * drawH },
              };
              if (drawW >= 28 && drawH >= 28 && ev.eyeAnchors && ev.headAnchor) {
                const el = ev.eyeAnchors.left;
                const er = ev.eyeAnchors.right;
                const ha = ev.headAnchor;
                if (
                  Number.isFinite(el.x) &&
                  Number.isFinite(el.y) &&
                  Number.isFinite(er.x) &&
                  Number.isFinite(er.y) &&
                  Number.isFinite(ha.x) &&
                  Number.isFinite(ha.y)
                ) {
                  const headIdx = Math.min(
                    Math.max(0, mesh.bones.length - 1),
                    cls === 'quadruped' ? 4 : cls === 'avian_winged' ? 3 : cls === 'biped_tailed' ? 2 : 0
                  );
                  const headBone = mesh.bones[headIdx];
                  const headBoneLen = headBone
                    ? Math.hypot(headBone.end.x - headBone.start.x, headBone.end.y - headBone.start.y)
                    : 0;
                  const eyeSepPx = Math.hypot(er.x - el.x, er.y - el.y);
                  const hasExplicitFace =
                    cls === 'quadruped' ||
                    cls === 'avian_winged' ||
                    cls === 'biped_tailed' ||
                    cls === 'amorphous_vehicle' ||
                    pack.eyes.found;
                  const isTinyWarning =
                    pack.autoRigReport?.quality.warnings.includes('tiny_silhouette') &&
                    (drawW < 40 || drawH < 40);
                  if (hasExplicitFace && !isTinyWarning && headBoneLen >= 0.03 && eyeSepPx >= 4.5) {
                    const headRot = gpuBones[headIdx]?.rotRad ?? artPose.headTiltRad;
                    const eyeMidX = (el.x + er.x) * 0.5;
                    const eyeMidY = (el.y + er.y) * 0.5;
                    const eyeVecX = er.x - el.x;
                    const eyeVecY = er.y - el.y;
                    const downX = (-eyeVecY / eyeSepPx) * eyeSepPx * 0.55;
                    const downY = (eyeVecX / eyeSepPx) * eyeSepPx * 0.55;
                    const mouthTargetX = eyeMidX + downX;
                    const mouthTargetY = eyeMidY + Math.max(Math.abs(downY), eyeSepPx * 0.45);
                    const mappedMouthLocal = {
                      x: eyeMidX + (mouthTargetX - eyeMidX) * 0.65 + (ha.x - eyeMidX) * 0.25,
                      y: eyeMidY + (mouthTargetY - eyeMidY) * 0.65 + (ha.y - eyeMidY) * 0.2,
                    };
                    outAnchors.mouthScreen = toW(mappedMouthLocal);
                    headActInfo = {
                      pelvisX,
                      headTotalRot: headRot,
                      facialPack: {
                        ...pack,
                        eyes: {
                          found: true,
                          left: { x: 0, y: 0 },
                          right: { x: 1, y: 0 },
                          radius: Math.max(0.014, Math.min(0.042, (eyeSepPx * 0.28) / Math.max(1, drawW))),
                        },
                        anatomy: {
                          ...pack.anatomy,
                          mouthX: 0.5,
                          mouthY: 1,
                        },
                      },
                      headMapLocal: (u: number, v: number) => {
                        if (v >= 0.9) return mappedMouthLocal;
                        return {
                          x: el.x + (er.x - el.x) * u,
                          y: el.y + (er.y - el.y) * u,
                        };
                      },
                    };
                  }
                }
              }
            } else {
              if (_filmSkinnedPosBuf.length < mesh.vertexCount * 2) {
                _filmSkinnedPosBuf = new Float32Array(mesh.vertexCount * 2);
              }
              const archKind = pack.archetype === 'quadruped' ? 'quadruped' : 'floater';
              const ev = evaluateArchetypeSilhouetteMesh(
                mesh,
                archKind,
                anatomy,
                artPose,
                bounds,
                poseTimeSec,
                _filmSkinnedPosBuf
              );
              positions = ev.positions;
              gpuBones = ev.gpuBones;
              mirrorAxisX = facingLeft ? ev.pelvisX : null;
              outAnchors = ev.anchors;
              evaluatedBbox = ev.screenBbox;
              headActInfo = {
                pelvisX: ev.pelvisX,
                headMapLocal: ev.headMapLocal,
                headTotalRot: ev.headTotalRot,
              };
            }

            let minX = Infinity;
            let minY = Infinity;
            let maxX = -Infinity;
            let maxY = -Infinity;
            if (useGpuPrimary && evaluatedBbox) {
              minX = evaluatedBbox.minX;
              minY = evaluatedBbox.minY;
              maxX = evaluatedBbox.maxX;
              maxY = evaluatedBbox.maxY;
              if (mirrorAxisX !== null) {
                const mirMinX = 2 * mirrorAxisX - evaluatedBbox.maxX;
                const mirMaxX = 2 * mirrorAxisX - evaluatedBbox.minX;
                minX = Math.min(minX, mirMinX);
                maxX = Math.max(maxX, mirMaxX);
              }
            } else {
              for (let vi = 0; vi < mesh.vertexCount; vi++) {
                const rx = positions[vi * 2];
                const x = mirrorAxisX !== null ? 2 * mirrorAxisX - rx : rx;
                const y = positions[vi * 2 + 1];
                if (x < minX) minX = x;
                if (y < minY) minY = y;
                if (x > maxX) maxX = x;
                if (y > maxY) maxY = y;
              }
            }
            if (!Number.isFinite(minX) || !Number.isFinite(maxX)) {
              minX = bounds.x;
              minY = bounds.y;
              maxX = bounds.x + bounds.w;
              maxY = bounds.y + bounds.h;
            }

            const effKlaus: KlausLightConfig | null = (() => {
              if (!ambientTint || ambientTint.strength <= 0.005) return klausLight;
              const tr = ambientTint.r / 255;
              const tg = ambientTint.g / 255;
              const tb = ambientTint.b / 255;
              const ts = Math.min(0.6, ambientTint.strength);
              if (klausLight) {
                return {
                  ...klausLight,
                  shadowR: klausLight.shadowR * 0.65 + tr * 0.35,
                  shadowG: klausLight.shadowG * 0.65 + tg * 0.35,
                  shadowB: klausLight.shadowB * 0.65 + tb * 0.35,
                  shadowStrength: Math.min(0.58, klausLight.shadowStrength + ts * 0.45),
                };
              }
              return {
                lx: 0.35,
                ly: -0.45,
                rimR: 0.96,
                rimG: 0.82,
                rimB: 0.54,
                rimStrength: 0.18,
                shadowR: tr,
                shadowG: tg,
                shadowB: tb,
                shadowStrength: ts,
              };
            })();

            if (useGpuPrimary) {
              const ox = Math.max(0, Math.floor(minX) - 4);
              const oy = Math.max(0, Math.floor(minY) - 4);
              const ex = Math.max(ox + 2, Math.ceil(maxX) + 4);
              const ey = Math.max(oy + 2, Math.ceil(maxY) + 4);
              const cw = ex - ox;
              const ch = ey - oy;

              const prevKey = `${slotIdx}:${actor.id}`;
              const prevRec = _filmPrevBonesMap.get(prevKey);
              const dt = prevRec ? poseTimeSec - prevRec.timeSec : 0;
              const shouldResetPrev =
                !prevRec ||
                prevRec.shotId !== shot.id ||
                prevRec.hasMirror !== facingLeft ||
                dt <= 0 ||
                dt > 0.15 ||
                timingRes.inHitStop ||
                timingRes.inSnapHold;
              const prevGpuBones = shouldResetPrev ? gpuBones : prevRec.bones;
              if (_filmPrevBonesMap.size >= 32 && !prevRec) {
                const oldest = _filmPrevBonesMap.keys().next().value;
                if (oldest !== undefined) _filmPrevBonesMap.delete(oldest);
              }
              _filmPrevBonesMap.set(prevKey, {
                shotId: shot.id,
                hasMirror: facingLeft,
                timeSec: poseTimeSec,
                bones: gpuBones.map((b) => ({ ...b })),
              });

              const stylizationMode =
                opts?.stylizationMode ?? (actor.styleDna?.styleTag === 'anime-cel' ? 2 : 1);
              const isRigidMechanical = Boolean(
                mesh.isRigidMechanical || mesh.facialProfile?.isRigidMechanical
              );
              const isTransparentLineart = Boolean(mesh.facialProfile?.isTransparentLineart);
              const screenBbox = {
                minX,
                minY,
                maxX,
                maxY,
              };

              let submittedToWebGL2 = false;
              if (
                opts?.submitWebGL2 !== false &&
                gpuBones.length > 0 &&
                typeof WebGL2RenderingContext !== 'undefined'
              ) {
                const clampedMinX = Math.max(minX, ox + 4);
                const clampedMinY = Math.max(minY, oy + 4);
                const clampedBbox =
                  cw > 4088 || ch > 4088
                    ? {
                        minX: cw > 4088 ? clampedMinX : minX,
                        minY: ch > 4088 ? clampedMinY : minY,
                        maxX:
                          cw > 4088
                            ? Math.min(maxX, Math.floor(clampedMinX) + 4088)
                            : maxX,
                        maxY:
                          ch > 4088
                            ? Math.min(maxY, Math.floor(clampedMinY) + 4088)
                            : maxY,
                      }
                    : screenBbox;
                submittedToWebGL2 = renderSkinnedMeshWithWebGL2(
                  bctx,
                  pack.filledCanvas,
                  mesh,
                  gpuBones,
                  bounds,
                  clampedBbox,
                  {
                    mirroredOrder: facingLeft,
                    nightHalo: false,
                    isReflection: false,
                    mirrorAxisX,
                    klausLight: effKlaus,
                    gpuBones,
                    prevGpuBones,
                    bounds,
                    facialFrameData,
                    faceMorphBank,
                    faceAuxAtlas: mesh.faceAuxAtlas ?? null,
                    // Offscreen charBuf FBO renders in local (ox, oy, cw, ch) pixel space;
                    // full-scene viewProjMatrix / cameraParams.w = 1 belong only to renderSceneGraphPass1To4.
                    viewProjMatrix: null,
                    modelMatrix: null,
                    groundHomographyInv: null,
                    cameraParams: undefined,
                    dofParams: undefined,
                    stylizationMode,
                    isLevel2: opts?.isLevel2 ?? stylizationMode >= 2,
                    useK8: opts?.useK8 ?? Boolean(mesh.boneIndices2 && mesh.boneWeights2),
                    actorId: actor.id,
                    shotId: shot.id,
                    dtSec: opts?.dtSec ?? (dt > 0 ? dt : 1 / 60),
                    layerFilter,
                    backArmRegion: effBackArmRegion,
                  }
                );
              }

              gpuActorDraw = {
                actorId: actor.id,
                sourceCanvas: pack.filledCanvas,
                mesh,
                gpuBones,
                prevGpuBones,
                bounds,
                screenBbox,
                mirrorAxisX,
                klausLight: effKlaus,
                facialFrameData,
                faceMorphBank,
                faceAuxAtlas: mesh.faceAuxAtlas ?? null,
                isRigidMechanical,
                isTransparentLineart,
                stylizationMode,
                cw,
                ch,
                ox,
                oy,
                quantizedFaceMorphHash,
                submittedToWebGL2,
                layerFilter,
                backArmRegion: effBackArmRegion,
              };
            } else {
              const ox = Math.max(0, Math.floor(minX) - 4);
              const oy = Math.max(0, Math.floor(minY) - 4);
              const ex = Math.min(bodyBuf.width, Math.ceil(maxX) + 4);
              const ey = Math.min(bodyBuf.height, Math.ceil(maxY) + 4);
              const cw = ex - ox;
              const ch = ey - oy;
              if (cw >= 2 && ch >= 2) {
                const scale = cw > 2048 || ch > 2048 ? Math.min(1, 2048 / Math.max(cw, ch)) : 1;
                const rw = Math.max(2, Math.round(cw * scale));
                const rh = Math.max(2, Math.round(ch * scale));
                if (!_filmRasterImgData || _filmRasterImgW !== rw || _filmRasterImgH !== rh) {
                  _filmRasterImgData = new ImageData(rw, rh);
                  _filmRasterImgW = rw;
                  _filmRasterImgH = rh;
                }
                let rasterPositions = positions;
                let rasterOx = ox;
                let rasterOy = oy;
                let rasterBounds = bounds;
                let rasterBones = gpuBones;
                let rasterMirrorAxisX = mirrorAxisX;
                if (scale < 1) {
                  if (_filmScaledPosBuf.length < mesh.vertexCount * 2) {
                    _filmScaledPosBuf = new Float32Array(mesh.vertexCount * 2);
                  }
                  for (let vi = 0; vi < mesh.vertexCount * 2; vi++) {
                    _filmScaledPosBuf[vi] = positions[vi] * scale;
                  }
                  rasterPositions = _filmScaledPosBuf;
                  rasterOx = Math.round(ox * scale);
                  rasterOy = Math.round(oy * scale);
                  rasterBounds = {
                    x: bounds.x * scale,
                    y: bounds.y * scale,
                    w: bounds.w * scale,
                    h: bounds.h * scale,
                  };
                  rasterBones = gpuBones.map((b) => ({
                    ...b,
                    tx: b.tx * scale,
                    ty: b.ty * scale,
                  }));
                  rasterMirrorAxisX = mirrorAxisX !== null ? mirrorAxisX * scale : null;
                }
                rasterizeSkinnedMeshToRgba(
                  cachedMeshPixels.srcRgba,
                  cachedMeshPixels.w,
                  cachedMeshPixels.h,
                  mesh,
                  rasterPositions,
                  _filmRasterImgData.data,
                  rw,
                  rh,
                  rasterOx,
                  rasterOy,
                  {
                    mirroredOrder: facingLeft,
                    nightHalo: false,
                    isReflection: false,
                    mirrorAxisX: rasterMirrorAxisX,
                    klausLight: effKlaus,
                    gpuBones: rasterBones,
                    bounds: rasterBounds,
                    bilinear: effScreenZoom <= 1.05,
                    premulRgba: cachedMeshPixels.premulRgba,
                    normalRgba: effKlaus ? cachedMeshPixels.normalRgba : null,
                    faceRuntime,
                    layerFilter,
                    backArmRegion: effBackArmRegion,
                  }
                );
                if (scale < 1) {
                  const scaledCanvas = getScratchCanvas('actor-cpu-scaled', rw, rh);
                  const sctx = getFastOffscreen2D(scaledCanvas);
                  if (sctx && typeof sctx.putImageData === 'function') {
                    sctx.putImageData(_filmRasterImgData, 0, 0);
                    bctx.drawImage(scaledCanvas, 0, 0, rw, rh, ox, oy, cw, ch);
                  }
                } else {
                  bctx.putImageData(_filmRasterImgData, ox, oy);
                }
              }
            }
            if (!isArmOnly && headActInfo && !useGpuFacePipeline) {
              bctx.save();
              if (facingLeft) {
                bctx.translate(headActInfo.pelvisX, 0);
                bctx.scale(-1, 1);
                bctx.translate(-headActInfo.pelvisX, 0);
              }
              drawCharacterFacialActing(bctx, headActInfo.facialPack ?? pack, {
                blink: artPose.blink,
                emotion: shot.emotion,
                eyeLeadX: facingLeft ? -steppedPose.eyeLeadX : steppedPose.eyeLeadX,
                headMap: headActInfo.headMapLocal,
                actorW: drawW,
                headRot: headActInfo.headTotalRot,
                mouthOpen: artPose.mouthOpen,
              });
              bctx.restore();
            }
            return outAnchors;
          })()
        : renderMultiLayerRiggedCharacter(
            bctx,
            pack,
            artPose,
            { x: padX, y: padY, w: drawW, h: drawH },
            sharedRenderOpts
          );

    if (ambientTint && ambientTint.strength > 0 && !(cachedMeshPixels && activeDirectMesh)) {
      bctx.save();
      bctx.globalCompositeOperation = 'source-atop';
      bctx.fillStyle = `rgba(${ambientTint.r}, ${ambientTint.g}, ${ambientTint.b}, ${(
        ambientTint.strength * 0.55
      ).toFixed(3)})`;
      bctx.fillRect(cropX, cropY, cropW, cropH);
      bctx.restore();
    }

    neckPt = anchors.neckScreen;
    mouthPt = anchors.mouthScreen;
    headTopPt = anchors.headTopScreen;
    footLeftLocalPt = anchors.footLeftScreen;
    footRightLocalPt = anchors.footRightScreen;
    if (
      anchors.footLeftScreen &&
      anchors.footRightScreen &&
      Number.isFinite(anchors.footLeftScreen.y) &&
      Number.isFinite(anchors.footRightScreen.y)
    ) {
      const liveSoleY = Math.max(anchors.footLeftScreen.y, anchors.footRightScreen.y);
      if (liveSoleY > padY + drawH * 0.3) {
        soleBufY = liveSoleY;
      }
    }
    if (effectivePropId === 'none') {
      const padMargin = Math.max(32, Math.round(drawW * 0.25));
      if (gpuActorDraw) {
        const effMinX = Math.max(0, Math.floor(gpuActorDraw.screenBbox.minX) - padMargin);
        const effMaxX = Math.min(bufW, Math.ceil(gpuActorDraw.screenBbox.maxX) + padMargin);
        cropX = Math.min(cropX, effMinX);
        cropW = Math.min(bufW - cropX, Math.max(cropW, effMaxX - cropX));

        const mAx = gpuActorDraw.mirrorAxisX;
        if (mAx !== null && mAx !== undefined) {
          const mirMinX = Math.max(0, Math.floor(2 * mAx - gpuActorDraw.screenBbox.maxX) - padMargin);
          const mirMaxX = Math.min(bufW, Math.ceil(2 * mAx - gpuActorDraw.screenBbox.minX) + padMargin);
          cropX = Math.min(cropX, mirMinX);
          cropW = Math.min(bufW - cropX, Math.max(cropW, Math.max(effMaxX, mirMaxX) - cropX));
        }
      }
      const allAnchorPts = [
        anchors.footLeftScreen,
        anchors.footRightScreen,
        anchors.headTopScreen,
        anchors.handLeftScreen,
        anchors.handRightScreen,
        anchors.pelvisScreen,
      ];
      for (const pt of allAnchorPts) {
        if (pt && Number.isFinite(pt.x)) {
          const ptMinX = Math.max(0, Math.floor(pt.x) - padMargin);
          const ptMaxX = Math.min(bufW, Math.ceil(pt.x) + padMargin);
          cropX = Math.min(cropX, ptMinX);
          cropW = Math.min(bufW - cropX, Math.max(cropW, ptMaxX - cropX));
        }
      }
    }
    if (rightBusy && !leftBusy) {
      handRightPt = anchors.handLeftScreen;
    } else if (leftBusy && !rightBusy) {
      handRightPt = anchors.handRightScreen;
    } else {
      handRightPt = pose.facing >= 0 ? anchors.handRightScreen : anchors.handLeftScreen;
    }
  }

  // Smooth 60 Hz continuous trajectory Verlet scarf + detected auto-rig secondary chains with capsule collision
  if (needSeparateBodyBuf) {
    evaluateAndRenderFilmSecondaryChains(
      cctx,
      pack,
      padX,
      padY,
      drawW,
      drawH,
      soleBufX,
      soleBufY,
      neckPt,
      pose,
      shot,
      world,
      stageW,
      stageH,
      timeSec,
      actor.styleDna,
      Boolean(actor.secondaryPhysics),
      {
        rainDeflectionCapsule:
          opts?.rainDeflectionCapsule ?? propEvalResult?.rainDeflectionCapsule ?? null,
        neighborCapsules: opts?.neighborCapsules ?? null,
      }
    );
    cctx.drawImage(bodyBuf, 0, 0);
    if (actor.secondaryPhysics) {
      drawSlimNeckCollarRing(
        cctx,
        neckPt.x,
        neckPt.y,
        drawW,
        drawH,
        pose.facing < 0 ? -pose.bodyLeanRad : pose.bodyLeanRad,
        actor.styleDna
      );
    }
  }

  const effectiveFacialProfile = pack.skinnedMesh?.facialProfile;
  const mouthSuppressedByReality =
    effectiveFacialProfile?.mouthRealityMode === 'C_none_or_occluded' ||
    (!pack.eyes.found &&
      !pack.hasDrawnMouth &&
      !customMouths?.A &&
      !customMouths?.E &&
      !customMouths?.O &&
      !customMouths?.closed);
  if (!isArmOnly && !useGpuFacePipeline && !mouthSuppressedByReality && steppedPose.viseme !== 'closed' && steppedPose.mouthOpen > 0.08) {
    const mouthScale = Math.max(0.55, Math.min(1.65, (drawW / 245) * anatomy.mouthScale));
    const faceMaskColor = resolveLocalMouthFaceColor(pack, actor);

    if (pack.hasDrawnMouth) {
      const coverRx = Math.max(18, 25 * mouthScale);
      const coverRy = Math.max(12, 16 * mouthScale);
      const sprite = getSoftRadialSpriteCanvas(
        hexToRgba(faceMaskColor, 1),
        hexToRgba(faceMaskColor, 0.97),
        0.76
      );
      cctx.save();
      cctx.translate(mouthPt.x, mouthPt.y);
      cctx.rotate(steppedPose.headTiltRad * 0.85);
      if (sprite) {
        cctx.drawImage(sprite, -coverRx, -coverRy, coverRx * 2, coverRy * 2);
      } else {
        cctx.fillStyle = faceMaskColor;
        cctx.beginPath();
        cctx.ellipse(0, 0, coverRx, coverRy, 0, 0, Math.PI * 2);
        cctx.fill();
      }
      cctx.restore();
    }

    const mappedSlot: 'A' | 'E' | 'O' =
      steppedPose.viseme === 'AA' ? 'A' : steppedPose.viseme === 'EE' || steppedPose.viseme === 'FV' ? 'E' : 'O';
    const customSprite = customMouths?.[mappedSlot];

    if (customSprite) {
      const sw = Math.max(20, 34 * mouthScale);
      const sh = Math.max(14, (22 + steppedPose.mouthOpen * 12) * mouthScale);
      cctx.save();
      cctx.translate(mouthPt.x, mouthPt.y);
      cctx.rotate(steppedPose.headTiltRad * 0.85);
      cctx.drawImage(customSprite, -sw * 0.5, -sh * 0.5, sw, sh);
      cctx.restore();
    } else {
      dispatchLegacyPuppetMouthActing(cctx, {
        x: mouthPt.x,
        y: mouthPt.y,
        scale: mouthScale,
        viseme: steppedPose.viseme,
        mouthOpen: steppedPose.mouthOpen,
        tiltRad: steppedPose.headTiltRad * 0.85,
        maskUnderlayColor: faceMaskColor,
        hasDrawnMouth: pack.hasDrawnMouth,
        customMouths,
        inkColor: actor.styleDna.inkColor,
        paperColor: actor.styleDna.paperBaseColor,
        emotion: shot.emotion,
        facialProfile: effectiveFacialProfile,
      });
    }
  } else if (!isArmOnly && !useGpuFacePipeline && !mouthSuppressedByReality && customMouths?.closed && !pack.hasDrawnMouth) {
    const mouthScale = Math.max(0.55, Math.min(1.65, (drawW / 245) * anatomy.mouthScale));
    const sw = Math.max(18, 28 * mouthScale);
    const sh = Math.max(10, 14 * mouthScale);
    cctx.save();
    cctx.translate(mouthPt.x, mouthPt.y);
    cctx.rotate(steppedPose.headTiltRad * 0.85);
    cctx.drawImage(customMouths.closed, -sw * 0.5, -sh * 0.5, sw, sh);
    cctx.restore();
  }

  if (!isArmOnly && shot.emotion === 'surprised') {
    cctx.save();
    cctx.strokeStyle = actor.styleDna.accentColor || '#E54D2E';
    cctx.lineWidth = Math.max(2.2, drawW * 0.014);
    cctx.lineCap = 'round';
    for (const ang of [-2.15, -1.57, -0.99]) {
      const r1 = drawH * 0.05;
      const r2 = drawH * 0.11;
      cctx.beginPath();
      cctx.moveTo(headTopPt.x + Math.cos(ang) * r1, headTopPt.y + Math.sin(ang) * r1 - 4);
      cctx.lineTo(headTopPt.x + Math.cos(ang) * r2, headTopPt.y + Math.sin(ang) * r2 - 4);
      cctx.stroke();
    }
    cctx.restore();
  }

  if (world.klausLighting && useCloudMultiPart) {
    const lightBuf = getScratchCanvas('actor-klaus', bufW, bufH);
    const lctx = lightBuf.getContext('2d')!;
    lctx.clearRect(0, 0, bufW, bufH);

    const rimDist = Math.max(4, drawW * 0.028);
    const rimColor =
      lightningFlash > 0.1
        ? `rgba(218, 238, 255, ${(0.55 + lightningFlash * 0.45).toFixed(2)})`
        : effSetId === 'golden-hill'
          ? 'rgba(255, 214, 128, 0.62)'
          : effSetId === 'moonlit-forest'
            ? 'rgba(155, 216, 255, 0.52)'
            : 'rgba(255, 206, 118, 0.56)';

    const shadowColor =
      effSetId === 'golden-hill'
        ? 'rgba(62, 34, 48, 0.24)'
        : effSetId === 'moonlit-forest'
          ? 'rgba(12, 24, 52, 0.34)'
          : 'rgba(16, 22, 42, 0.32)';

    lctx.drawImage(charBuf, 0, 0, bufW, bufH, 0, 0, bufW, bufH);
    lctx.globalCompositeOperation = 'destination-out';
    lctx.drawImage(charBuf, 0, 0, bufW, bufH, -lx * rimDist, -ly * rimDist, bufW, bufH);
    lctx.globalCompositeOperation = 'source-in';
    lctx.fillStyle = rimColor;
    lctx.fillRect(0, 0, bufW, bufH);
    lctx.globalCompositeOperation = 'source-over';

    cctx.save();
    cctx.globalCompositeOperation = 'source-atop';
    const shGrad = cctx.createLinearGradient(
      padX + drawW * (0.5 + lx * 0.6),
      padY + drawH * (0.5 + ly * 0.6),
      padX + drawW * (0.5 - lx * 0.6),
      padY + drawH * (0.5 - ly * 0.6)
    );
    shGrad.addColorStop(0, 'rgba(0,0,0,0)');
    shGrad.addColorStop(0.58, 'rgba(0,0,0,0)');
    shGrad.addColorStop(1, shadowColor);
    cctx.fillStyle = shGrad;
    cctx.fillRect(0, 0, bufW, bufH);

    cctx.globalCompositeOperation = 'lighter';
    cctx.drawImage(lightBuf, 0, 0, bufW, bufH, 0, 0, bufW, bufH);
    cctx.restore();
  }

  const px = handRightPt.x;
  const py = handRightPt.y;
  const activePropPrims: PropDrawPrimitive[] = [];
  if (opts?.propDrawPrimitives && opts.propDrawPrimitives.length > 0) {
    for (let pi = 0; pi < opts.propDrawPrimitives.length; pi++) {
      const sp = opts.propDrawPrimitives[pi];
      if (!sp || sp.propId === 'none') continue;
      activePropPrims.push(sp);
    }
  } else if (propEvalResult && propEvalResult.propId !== 'none') {
    activePropPrims.push(propEvalResult.drawPrimitive);
  } else if (effectivePropId !== 'none') {
    activePropPrims.push({
      propId: effectivePropId,
      zEff: steppedPose.groundY + 0.002,
      worldX: steppedPose.groundX,
      worldY: 0.3,
      rotRad: 0,
      widthNorm: 0.08,
      heightNorm: 0.12,
      palmBehindFingersFront: true,
      emissiveLight: null,
      umbrellaBones: null,
      rainDeflectionCapsule: null,
    });
  }

  if (!isArmOnly && !opts?.externalWebglPropQuad && activePropPrims.length > 0) {
    const localPrims: PropDrawPrimitive[] = activePropPrims.map((pr) => {
      const gripXNorm =
        pr.propId === 'umbrella' && !pack.useMultiPart
          ? (headTopPt.x + pose.facing * drawW * 0.1) / Math.max(1, drawW)
          : (pr.propId === 'umbrella' && pack.useMultiPart
              ? px + pose.facing * drawW * 0.05
              : px) / Math.max(1, drawW);
      const gripYNorm =
        pr.propId === 'umbrella' && !pack.useMultiPart
          ? (headTopPt.y + drawH * 0.14) / Math.max(1, drawH)
          : py / Math.max(1, drawH);

      let localBones = pr.umbrellaBones ?? null;
      if (localBones && localBones.length === 2) {
        const dx = gripXNorm - localBones[0].x0;
        const dy = gripYNorm - localBones[0].y0;
        localBones = [
          {
            ...localBones[0],
            x0: localBones[0].x0 + dx,
            y0: localBones[0].y0 + dy,
            x1: localBones[0].x1 + dx,
            y1: localBones[0].y1 + dy,
          },
          {
            ...localBones[1],
            x0: localBones[1].x0 + dx,
            y0: localBones[1].y0 + dy,
            x1: localBones[1].x1 + dx,
            y1: localBones[1].y1 + dy,
          },
        ] as const;
      }

      return {
        ...pr,
        worldX: gripXNorm,
        worldY: gripYNorm,
        rotRad:
          pr.propId === 'glowing-letter' && !propEvalResult
            ? -0.18 + Math.sin(timeSec * 3) * 0.06
            : pr.rotRad,
        umbrellaBones: localBones,
      };
    });
    drawPropPrimitivesCanvas2D(cctx, localPrims, {
      drawW,
      drawH,
      facing: pose.facing,
      timeSec,
      inkColor: actor.styleDna.inkColor,
      accentColor: actor.styleDna.accentColor,
      isRainy: world.weather === 'rain' || effSetId === 'rainy-alley',
    });
  }

  let screenCharBuf: HTMLCanvasElement | null = null;
  let screenBufW = 0;
  let screenBufH = 0;
  if (effScreenZoom > 0.1) {
    screenBufW = Math.max(16, Math.round(cropW * targetBakeZoom));
    screenBufH = Math.max(16, Math.round(cropH * targetBakeZoom));
    screenCharBuf = getScratchCanvas(`actor-screen-${slotIdx}-${layerFilter}`, screenBufW, screenBufH);
    const sctx = getFastOffscreen2D(screenCharBuf)!;
    sctx.clearRect(0, 0, screenCharBuf.width, screenCharBuf.height);
    sctx.imageSmoothingEnabled = true;
    sctx.drawImage(charBuf, cropX, cropY, cropW, cropH, 0, 0, screenBufW, screenBufH);
  }

  if (canCacheSteppedActorBuf && actorPoseSig) {
    if (_steppedActorSlotCache.has(cacheKey)) {
      _steppedActorSlotCache.delete(cacheKey);
    } else if (_steppedActorSlotCache.size >= 64) {
      const oldestKey = _steppedActorSlotCache.keys().next().value;
      if (oldestKey !== undefined) _steppedActorSlotCache.delete(oldestKey);
    }
    _steppedActorSlotCache.set(cacheKey, {
      sig: actorPoseSig,
      useGpuPrimary,
      canvas: charBuf,
      screenCanvas: screenCharBuf,
      screenZoom: effScreenZoom,
      screenBakeZoom: targetBakeZoom,
      screenBufW,
      screenBufH,
      screenCropX: cropX,
      screenCropY: cropY,
      screenCropW: cropW,
      screenCropH: cropH,
      soleBufY,
      handRightPt,
      footLeftLocalPt,
      footRightLocalPt,
      gpuActorDraw,
      facialFrameData,
      depthBlobKey: decomposedDepthBlobKey,
      normalBlobKey: decomposedNormalBlobKey,
      decomposedSourceEngine,
    });
    _steppedCanvasOwnerBySlot.set(slotIdx, cacheKey);
  } else {
    _steppedCanvasOwnerBySlot.set(slotIdx, '');
  }

  if (opts?.prevEyeLeadX === undefined) {
    setFilmPrevEyeLeadX(cacheKey, steppedPose.eyeLeadX ?? 0);
  }
  const footX = steppedPose.groundX * stageW;
  const footY = steppedPose.groundY * stageH;
  const drawLeft = footX - soleBufX;
  const drawTop = footY - soleBufY;

  return {
    actor,
    shot,
    pose: steppedPose,
    charBuf,
    screenCharBuf,
    screenZoom: effScreenZoom,
    screenCropX: cropX,
    screenCropY: cropY,
    screenCropW: cropW,
    screenCropH: cropH,
    screenBufW,
    screenBufH,
    bufW,
    bufH,
    drawW,
    drawH,
    footX,
    footY,
    drawLeft,
    drawTop,
    soleBufX,
    soleBufY,
    liftPx,
    handRightX: px,
    handRightY: py,
    flWorldX: drawLeft + footLeftLocalPt.x,
    frWorldX: drawLeft + footRightLocalPt.x,
    lx,
    isNightWorld,
    layerFilter,
    gpuActorDraw,
    facialFrameData,
    depthBlobKey: decomposedDepthBlobKey,
    normalBlobKey: decomposedNormalBlobKey,
    decomposedSourceEngine,
    inHitStop: timingRes.inHitStop,
    inSnapHold: timingRes.inSnapHold,
    stepAgeMs: timingRes.stepAgeMs,
    propDrawPrimitives: activePropPrims,
    floorSkidTriggered: opts?.floorSkidTriggered,
  };
}

// Pass 1 of 3: All actors' water reflections (strictly below all ground shadows & actor bodies)
function drawActorPass1Reflection(
  targetCtx: CanvasRenderingContext2D,
  item: Prepared25DActorPassData,
  world: FilmWorldConfig,
  timeSec: number
) {
  const effSetId = resolveEffectiveWorldSetId(world);
  const probeWorld: FilmWorldConfig =
    world.setId === 'custom' ? { ...world, setId: effSetId } : world;
  const gx = item.pose.groundX;
  const gz = item.pose.groundY;
  const inPuddle = isPointInPuddleMask(gx, gz, probeWorld);
  const surface = resolveGroundSurfaceAt(gx, gz, probeWorld);

  if (inPuddle && surface === 'puddle') {
    drawSoleLockedPuddleReflection(
      targetCtx,
      item.charBuf,
      item.bufW,
      item.bufH,
      item.footX,
      item.footY,
      item.soleBufX,
      item.soleBufY,
      item.liftPx,
      item.drawH,
      timeSec,
      effSetId === 'rainy-alley' ? 0.24 : 0.18
    );
  } else if (surface === 'wood-stage' && effSetId === 'concert-stage') {
    const dx = (gx - 0.5) / 0.24;
    const dz = (gz - (world.horizonY + (1 - world.horizonY) * 0.48)) / 0.085;
    const roughness = dx * dx + dz * dz <= 1.0 ? 0.35 : 0.62;
    if (roughness < 0.45) {
      drawSoleLockedPuddleReflection(
        targetCtx,
        item.charBuf,
        item.bufW,
        item.bufH,
        item.footX,
        item.footY,
        item.soleBufX,
        item.soleBufY,
        item.liftPx,
        item.drawH,
        timeSec,
        0.08
      );
    }
  }
}

// Pass 2 of 3: All actors' ground illumination pools, contact/cast shadows & footstep ground bursts
function drawActorPass2GroundShadows(
  targetCtx: CanvasRenderingContext2D,
  item: Prepared25DActorPassData,
  world: FilmWorldConfig,
  timeSec: number,
  screenTransform?: {
    camZoom: number;
    pActor: { ox: number; oy: number };
    width: number;
    height: number;
    baseTransform?: DOMMatrix | null;
  }
) {
  const { pose, shot, drawW, drawH, footX, footY, drawLeft, handRightX, flWorldX, frWorldX, lx } = item;
  targetCtx.save();

  const useScreen = Boolean(screenTransform && screenTransform.camZoom > 0);
  if (useScreen && screenTransform) {
    if (screenTransform.baseTransform) {
      targetCtx.setTransform(
        screenTransform.baseTransform.a ?? 1,
        screenTransform.baseTransform.b ?? 0,
        screenTransform.baseTransform.c ?? 0,
        screenTransform.baseTransform.d ?? 1,
        screenTransform.baseTransform.e ?? 0,
        screenTransform.baseTransform.f ?? 0
      );
    } else {
      targetCtx.setTransform(1, 0, 0, 1, 0, 0);
    }
  }

  const zoom = useScreen ? screenTransform!.camZoom : 1.0;
  const pOx = useScreen ? screenTransform!.pActor.ox : 0;
  const pOy = useScreen ? screenTransform!.pActor.oy : 0;
  const sW = useScreen ? screenTransform!.width : 0;
  const sH = useScreen ? screenTransform!.height : 0;

  const effFootX = useScreen
    ? sW * 0.5 + (footX + pOx - sW * 0.5) * zoom
    : footX;
  const effFootY = useScreen
    ? sH * 0.5 + (footY + pOy - sH * 0.5) * zoom
    : footY;
  const effDrawW = drawW * zoom;
  const effDrawH = drawH * zoom;
  const effFlWorldX = useScreen
    ? effFootX + (flWorldX - footX) * zoom
    : flWorldX;
  const effFrWorldX = useScreen
    ? effFootX + (frWorldX - footX) * zoom
    : frWorldX;

  const shadowShrink = Math.max(0.45, 1 - pose.verticalLiftNorm * 1.4);
  const shadowAlpha = Math.max(0.12, 0.36 - pose.verticalLiftNorm * 0.45);
  const castSkew = -lx * effDrawW * 0.22;

  if (shot.prop === 'lantern') {
    const lanternWorldX = useScreen
      ? effFootX + (drawLeft + handRightX - footX) * zoom
      : drawLeft + handRightX;
    const flick = 0.92 + Math.sin(timeSec * 13.7) * 0.08;
    const rx = effDrawW * 0.85 * flick;
    const ry = effDrawH * 0.14 * flick;
    const poolSprite = getSoftRadialSpriteCanvas('rgba(255, 214, 118, 0.44)', 'rgba(245, 166, 54, 0.18)');
    if (poolSprite) {
      targetCtx.drawImage(poolSprite, lanternWorldX - rx, effFootY + 2 * zoom - ry, rx * 2, ry * 2);
    }
  }

  targetCtx.fillStyle = `rgba(12, 10, 14, ${(shadowAlpha * 0.48).toFixed(2)})`;
  targetCtx.beginPath();
  targetCtx.ellipse(
    effFootX + castSkew,
    effFootY + 2 * zoom,
    effDrawW * 0.36 * shadowShrink,
    effDrawH * 0.048 * shadowShrink,
    0,
    0,
    Math.PI * 2
  );
  targetCtx.fill();

  const flScale = Math.max(0.45, 1 - pose.leftFootLift * 0.55) * shadowShrink;
  const frScale = Math.max(0.45, 1 - pose.rightFootLift * 0.55) * shadowShrink;
  targetCtx.fillStyle = `rgba(8, 7, 10, ${(shadowAlpha * flScale).toFixed(2)})`;
  targetCtx.beginPath();
  targetCtx.ellipse(effFlWorldX, effFootY, effDrawW * 0.14 * flScale, effDrawH * 0.025 * flScale, 0, 0, Math.PI * 2);
  targetCtx.fill();
  targetCtx.fillStyle = `rgba(8, 7, 10, ${(shadowAlpha * frScale).toFixed(2)})`;
  targetCtx.beginPath();
  targetCtx.ellipse(effFrWorldX, effFootY, effDrawW * 0.14 * frScale, effDrawH * 0.025 * frScale, 0, 0, Math.PI * 2);
  targetCtx.fill();

  drawDeterministicFootstepEffects(
    targetCtx,
    world,
    shot,
    pose,
    effFlWorldX,
    effFrWorldX,
    effFootY,
    effDrawW,
    effDrawH,
    timeSec,
    Boolean(item.floorSkidTriggered)
  );

  targetCtx.restore();
}

// Pass 3 of 3: Z-sorted character bodies + directional speed smear lines
function drawActorPass3Body(
  targetCtx: CanvasRenderingContext2D,
  item: Prepared25DActorPassData,
  suppressSmear = false
) {
  const { pose, shot, drawW, drawH, footX, footY, charBuf, bufW, bufH, drawLeft, drawTop, isNightWorld } = item;
  if (!suppressSmear && (pose.velocity > 0.22 || (shot.action === 'run' && pose.velocity > 0.03))) {
    const trail = -pose.facing;
    targetCtx.save();
    targetCtx.strokeStyle = isNightWorld ? 'rgba(255, 242, 206, 0.42)' : 'rgba(28, 25, 23, 0.22)';
    targetCtx.lineWidth = 2.4;
    targetCtx.lineCap = 'round';
    for (let s = 0; s < 3; s++) {
      const sy = footY - drawH * (0.28 + s * 0.22);
      targetCtx.beginPath();
      targetCtx.moveTo(footX + trail * drawW * 0.4, sy);
      targetCtx.lineTo(footX + trail * drawW * (0.68 + s * 0.1), sy + 2);
      targetCtx.stroke();
    }
    targetCtx.restore();
  }
  void bufW;
  void bufH;
  targetCtx.drawImage(charBuf, Math.round(drawLeft), Math.round(drawTop));
}

function drawColliderDepthSliceCanvas2D(
  ctx: CanvasRenderingContext2D,
  slice: SceneColliderDepthSlice,
  collider: SceneColliderSpec,
  width: number,
  height: number,
  dna: StyleDNA
): void {
  const sliceKey = slice.bucketKey.split(':').pop() ?? '';
  const cx = collider.groundX * width;
  const gy = collider.groundY * height;
  const wPx = Math.max(12, collider.widthNorm * width);
  const hPx = Math.max(16, collider.heightNorm * height);
  const ink = dna.inkColor || '#1C1917';
  const accent = dna.accentColor || '#A88256';
  const lineW = Math.max(1.5, Math.min(4, dna.lineWeightPx || 2));

  ctx.save();
  ctx.strokeStyle = ink;
  ctx.lineWidth = lineW;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  if (sliceKey === 'seatBack') {
    const seatTopPx =
      (collider.seatTopY !== undefined && Number.isFinite(collider.seatTopY)
        ? collider.seatTopY
        : collider.groundY - collider.heightNorm * 0.45) * height;
    const backX =
      collider.backrestX !== undefined && Number.isFinite(collider.backrestX)
        ? collider.backrestX * width
        : collider.seatBackX !== undefined && Number.isFinite(collider.seatBackX)
          ? collider.seatBackX * width
          : cx - wPx * 0.42;
    const backW = Math.max(8, wPx * 0.18);
    const topY = gy - hPx;
    const backH = Math.max(10, seatTopPx - topY + 6);
    ctx.fillStyle = accent;
    ctx.fillRect(backX - backW * 0.5, topY, backW, backH);
    ctx.strokeRect(backX - backW * 0.5, topY, backW, backH);
  } else if (sliceKey === 'seatBase') {
    const seatTopPx =
      (collider.seatTopY !== undefined && Number.isFinite(collider.seatTopY)
        ? collider.seatTopY
        : collider.groundY - collider.heightNorm * 0.45) * height;
    const baseLeft = cx - wPx * 0.5;
    const cushionH = Math.max(8, hPx * 0.14);
    ctx.fillStyle = accent;
    ctx.fillRect(baseLeft, seatTopPx, wPx, cushionH);
    ctx.strokeRect(baseLeft, seatTopPx, wPx, cushionH);
    const legW = Math.max(4, wPx * 0.08);
    const legH = Math.max(6, gy - (seatTopPx + cushionH));
    ctx.fillStyle = ink;
    ctx.fillRect(baseLeft + wPx * 0.08, seatTopPx + cushionH, legW, legH);
    ctx.fillRect(baseLeft + wPx * 0.92 - legW, seatTopPx + cushionH, legW, legH);
  } else if (sliceKey === 'nearArmrest') {
    const armY =
      (collider.armrestY !== undefined && Number.isFinite(collider.armrestY)
        ? collider.armrestY
        : collider.groundY - collider.heightNorm * 0.61) * height;
    const armW = Math.max(10, wPx * 0.72);
    const armH = Math.max(6, hPx * 0.09);
    const armLeft = cx - armW * 0.45;
    ctx.fillStyle = accent;
    ctx.fillRect(armLeft, armY, armW, armH);
    ctx.strokeRect(armLeft, armY, armW, armH);
  } else if (sliceKey === 'leanSurface') {
    const wallLeft = cx - wPx * 0.5;
    const wallTop = gy - hPx;
    ctx.fillStyle = 'rgba(138, 126, 114, 0.88)';
    ctx.fillRect(wallLeft, wallTop, wPx, hPx);
    ctx.strokeRect(wallLeft, wallTop, wPx, hPx);
  } else if (sliceKey === 'peekOccluder') {
    const pilLeft = cx - wPx * 0.5;
    const pilTop = gy - hPx;
    ctx.fillStyle = 'rgba(104, 96, 90, 0.92)';
    ctx.fillRect(pilLeft, pilTop, wPx, hPx);
    ctx.strokeRect(pilLeft, pilTop, wPx, hPx);
  } else if (sliceKey === 'portalInterior') {
    const rect = collider.portalClipRect;
    const ix = rect ? rect.x * width : cx - wPx * 0.36;
    const iy = rect ? rect.y * height : gy - hPx * 0.88;
    const iw = rect ? rect.w * width : wPx * 0.72;
    const ih = rect ? rect.h * height : hPx * 0.88;
    ctx.fillStyle = 'rgba(18, 20, 28, 0.78)';
    ctx.fillRect(ix, iy, iw, ih);
  } else if (sliceKey === 'portalFacade') {
    const fx = cx - wPx * 0.5;
    const fy = gy - hPx;
    const jambW = Math.max(6, wPx * 0.14);
    const lintelH = Math.max(8, hPx * 0.12);
    ctx.fillStyle = accent;
    ctx.fillRect(fx, fy, wPx, lintelH);
    ctx.strokeRect(fx, fy, wPx, lintelH);
    ctx.fillRect(fx, fy + lintelH, jambW, Math.max(4, hPx - lintelH));
    ctx.strokeRect(fx, fy + lintelH, jambW, Math.max(4, hPx - lintelH));
    ctx.fillRect(fx + wPx - jambW, fy + lintelH, jambW, Math.max(4, hPx - lintelH));
    ctx.strokeRect(fx + wPx - jambW, fy + lintelH, jambW, Math.max(4, hPx - lintelH));
  } else if (sliceKey === 'portalDoorLeaf') {
    const openRatio = Math.max(0, Math.min(1, collider.doorOpenRatio ?? 0.85));
    const hingeX = cx - wPx * 0.36;
    const doorTop = gy - hPx * 0.88;
    const doorH = Math.max(10, hPx * 0.88);
    const leafW = Math.max(6, wPx * 0.72 * (1 - openRatio * 0.72));
    ctx.fillStyle = accent;
    ctx.fillRect(hingeX, doorTop, leafW, doorH);
    ctx.strokeRect(hingeX, doorTop, leafW, doorH);
  }

  ctx.restore();
}

// ============================================================================
// 5. 6 ARTISTIC 2.5D MULTI-PLANE WORLDS, ROTATION OVERSCAN & LENS COMPOSITOR
// ============================================================================

export function computeParallaxOffset(camX: number, camY: number, depthFactor: number, w: number, h: number) {
  return {
    ox: -camX * w * depthFactor,
    oy: -camY * h * depthFactor * 0.45,
  };
}

/**
 * Analytic Rotation Envelope Overscan Factor:
 *   z_min(theta) = max((W cos|theta| + H sin|theta|) / W, (W sin|theta| + H cos|theta|) / H) * 1.06
 * Guarantees 0 uncovered `#000000` corner triangles at -4.5° and ±10° Dutch camera tilts!
 */
export function computeRotationOverscan(
  width: number,
  height: number,
  tiltRad: number,
  camZoom = 1
): number {
  const theta = Math.abs(tiltRad);
  if (theta < 1e-4 && camZoom >= 1) return 1.0;
  const W = Math.max(1, width);
  const H = Math.max(1, height);
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const zMin = Math.max((W * c + H * s) / W, (W * s + H * c) / H) * 1.06;
  return Math.max(zMin, zMin / Math.max(0.5, camZoom));
}

function drawBitmapWithOverscan(
  ctx: CanvasRenderingContext2D,
  bmp: CanvasImageSource,
  pOff: { ox: number; oy: number },
  width: number,
  height: number,
  overscan: number
) {
  const padX = Math.abs(pOff.ox) + width * Math.max(0.18, (overscan - 1) * 0.65);
  const padY = Math.abs(pOff.oy) + height * Math.max(0.16, (overscan - 1) * 0.65);
  ctx.drawImage(
    bmp,
    pOff.ox - padX,
    pOff.oy - padY,
    width + padX * 2,
    height + padY * 2
  );
}

function drawFractalFoliageTree25D(
  ctx: CanvasRenderingContext2D,
  baseX: number,
  baseY: number,
  treeH: number,
  swayPx: number,
  trunkCol: string,
  leafColors: [string, string, string]
) {
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const topX = baseX + swayPx;
  const topY = baseY - treeH;

  // Root-flared organic trunk
  ctx.fillStyle = trunkCol;
  ctx.beginPath();
  ctx.moveTo(baseX - treeH * 0.09, baseY + 5);
  ctx.quadraticCurveTo(baseX - treeH * 0.036, baseY - treeH * 0.44, topX - treeH * 0.018, topY + treeH * 0.25);
  ctx.lineTo(topX + treeH * 0.018, topY + treeH * 0.25);
  ctx.quadraticCurveTo(baseX + treeH * 0.038, baseY - treeH * 0.44, baseX + treeH * 0.095, baseY + 5);
  ctx.closePath();
  ctx.fill();

  // Fractal primary + secondary forked limbs
  ctx.strokeStyle = trunkCol;
  const limbs = [
    { sy: 0.40, dx: -0.34, dy: -0.70, w: 0.034 },
    { sy: 0.46, dx: 0.36, dy: -0.74, w: 0.032 },
    { sy: 0.64, dx: -0.22, dy: -0.89, w: 0.024 },
    { sy: 0.66, dx: 0.25, dy: -0.92, w: 0.024 },
    { sy: 0.72, dx: 0.02, dy: -0.96, w: 0.020 },
  ];
  for (const lb of limbs) {
    const x0 = baseX + swayPx * lb.sy * 0.5;
    const y0 = baseY - treeH * lb.sy;
    const x1 = baseX + treeH * lb.dx + swayPx;
    const y1 = baseY + treeH * lb.dy;
    ctx.lineWidth = Math.max(2, treeH * lb.w);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo((x0 + x1) * 0.5, y0 - treeH * 0.08, x1, y1);
    ctx.stroke();
  }

  // Multi-tiered organic leaf canopy clusters (deep shade -> mid foliage -> warm sunlit rim)
  const clusters = [
    { ox: -0.33, oy: -0.70, rx: 0.23, ry: 0.15, c: leafColors[0] },
    { ox: 0.34, oy: -0.73, rx: 0.24, ry: 0.15, c: leafColors[0] },
    { ox: 0.0, oy: -0.80, rx: 0.32, ry: 0.19, c: leafColors[0] },
    { ox: -0.22, oy: -0.86, rx: 0.24, ry: 0.16, c: leafColors[1] },
    { ox: 0.23, oy: -0.88, rx: 0.24, ry: 0.16, c: leafColors[1] },
    { ox: -0.02, oy: -0.98, rx: 0.28, ry: 0.17, c: leafColors[1] },
    { ox: 0.12, oy: -1.03, rx: 0.19, ry: 0.12, c: leafColors[2] },
    { ox: -0.14, oy: -0.95, rx: 0.16, ry: 0.11, c: leafColors[2] },
  ];
  for (const cl of clusters) {
    ctx.fillStyle = cl.c;
    ctx.beginPath();
    ctx.ellipse(
      baseX + treeH * cl.ox + swayPx,
      baseY + treeH * cl.oy,
      treeH * cl.rx,
      treeH * cl.ry,
      swayPx * 0.004,
      0,
      Math.PI * 2
    );
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Renders ONLY distant/midground layers `Z0..Z2` (BEFORE Depth-of-Field Bokeh Pass!)
 * Returns key scene light source coordinates in world space for optical halation!
 */
interface CachedWorldBackdropPlanes {
  key: string;
  padX: number;
  padY: number;
  fullW: number;
  fullH: number;
  upperBandH: number;
  z3H: number;
  zBake: number;
  refCamX: number;
  refCamY: number;
  z0Sharp: HTMLCanvasElement;
  z2Sharp: HTMLCanvasElement;
  z0Bokeh: HTMLCanvasElement;
  z2Bokeh: HTMLCanvasElement;
  z3Ground: HTMLCanvasElement;
  z3TopInFull: number;
  baseLights: { x: number; y: number; parallax: number; color: string; radius: number }[];
}

const _worldBackdropPlaneCache = new Map<string, CachedWorldBackdropPlanes>();

function buildSoftPlane1to1(
  srcPlane: HTMLCanvasElement,
  scaleFactor: number,
  opaque = false
): HTMLCanvasElement {
  const fw = srcPlane.width;
  const fh = srcPlane.height;
  const sw = Math.max(32, Math.round(fw * scaleFactor));
  const sh = Math.max(24, Math.round(fh * scaleFactor));
  const midW = Math.max(64, Math.round(fw * Math.min(0.65, scaleFactor * 1.8)));
  const midH = Math.max(48, Math.round(fh * Math.min(0.65, scaleFactor * 1.8)));

  const tmp = getScratchCanvas('bg-bake-mid', midW, midH);
  const tctx = getFastOffscreen2D(tmp)!;
  tctx.clearRect(0, 0, midW, midH);
  tctx.imageSmoothingEnabled = true;
  tctx.drawImage(srcPlane, 0, 0, fw, fh, 0, 0, midW, midH);

  const low = getScratchCanvas('bg-bake-low', sw, sh);
  const lctx = getFastOffscreen2D(low)!;
  lctx.clearRect(0, 0, sw, sh);
  lctx.imageSmoothingEnabled = true;
  lctx.drawImage(tmp, 0, 0, midW, midH, 0, 0, sw, sh);

  const out = document.createElement('canvas');
  out.width = fw;
  out.height = fh;
  const octx = out.getContext('2d', { willReadFrequently: true, alpha: !opaque }) ?? getFastOffscreen2D(out)!;
  octx.imageSmoothingEnabled = true;
  octx.drawImage(low, 0, 0, sw, sh, 0, 0, fw, fh);
  return out;
}

function getOrBuildCachedPresetWorldPlanes(
  world: FilmWorldConfig,
  dna: StyleDNA,
  width: number,
  height: number,
  horizonPx: number,
  zBake: number,
  refCamX: number,
  refCamY: number
): CachedWorldBackdropPlanes | null {
  if (typeof document === 'undefined' || world.setId === 'custom') return null;
  const effSetId = resolveEffectiveWorldSetId(world);
  const tod = world.timeOfDay ?? '';
  const key = `${effSetId}|${tod}|${width}x${height}|${Math.round(horizonPx)}|${zBake.toFixed(3)}|${refCamX.toFixed(3)}|${refCamY.toFixed(3)}|${Math.round(world.lightAngleDeg)}|${world.harmonizeToStyleDna ? dna.accentColor : 'std'}`;
  const hit = _worldBackdropPlaneCache.get(key);
  if (hit) return hit;

  const bakeWorld: FilmWorldConfig =
    world.setId === 'forest' ? { ...world, setId: effSetId } : world;

  const padX = Math.max(224, Math.round(width * 0.20));
  const padY = Math.max(64, Math.round(height * 0.10));
  const fullW = width + padX * 2;
  const fullH = height + padY * 2;

  const z01LightParallax = effSetId === 'cosmic-nebula' || effSetId === 'concert-stage' ? 0.25 : 0.08;
  const pZ01LightRef = computeParallaxOffset(refCamX, refCamY, z01LightParallax, width, height);
  const p2Ref = computeParallaxOffset(refCamX, refCamY, 0.58, width, height);
  const p3Ref = computeParallaxOffset(refCamX, refCamY, 0.96, width, height);

  const horizonScreenInFull = Math.round(
    padY + height * 0.5 + (horizonPx + p3Ref.oy - height * 0.5) * zBake
  );
  const crestMargin = effSetId === 'golden-hill' ? 28 : 14;
  const z3TopInFull = Math.max(
    0,
    Math.min(fullH - 64, horizonScreenInFull - Math.round(crestMargin * zBake))
  );
  const z2ExtraBelow = effSetId === 'rainy-alley' ? Math.round(height * 0.28 * zBake) : Math.round(80 * zBake);
  const upperBandH = Math.min(fullH, Math.max(120, z3TopInFull + z2ExtraBelow));
  const z3H = Math.max(64, fullH - z3TopInFull);

  // 1. Bake Z0 + Z1 Distant Sky & Horizon Plane (0.14x effective parallax) for ANY of the 6 preset worlds!
  const z0Sharp = document.createElement('canvas');
  z0Sharp.width = fullW;
  z0Sharp.height = upperBandH;
  const z0Ctx = (z0Sharp.getContext('2d', { willReadFrequently: true, alpha: false }) ?? getFastOffscreen2D(z0Sharp))!;
  z0Ctx.save();
  z0Ctx.translate(padX + width * 0.5, padY + height * 0.5);
  z0Ctx.scale(zBake, zBake);
  z0Ctx.translate(-width * 0.5, -height * 0.5);
  const lightsZ01 = drawWorldBackgroundLayersZ0ToZ2(
    z0Ctx,
    bakeWorld,
    dna,
    width,
    height,
    horizonPx,
    refCamX,
    refCamY,
    1.45,
    0.35,
    0,
    'z0z1'
  );
  z0Ctx.restore();

  // 2. Bake Z2 Midground Plane (0.58x parallax) for ANY of the 6 preset worlds!
  const z2Sharp = document.createElement('canvas');
  z2Sharp.width = fullW;
  z2Sharp.height = upperBandH;
  const z2Ctx = getFastOffscreen2D(z2Sharp)!;
  z2Ctx.save();
  z2Ctx.translate(padX + width * 0.5, padY + height * 0.5);
  z2Ctx.scale(zBake, zBake);
  z2Ctx.translate(-width * 0.5, -height * 0.5);
  const lightsZ2 = drawWorldBackgroundLayersZ0ToZ2(
    z2Ctx,
    bakeWorld,
    dna,
    width,
    height,
    horizonPx,
    refCamX,
    refCamY,
    1.45,
    0.35,
    0,
    'z2'
  );
  z2Ctx.restore();

  // 3. Pre-bake progressive optical Circle-of-Confusion bokeh variants (0 per-frame blur!)
  const z0Bokeh = buildSoftPlane1to1(z0Sharp, 0.22, true);
  const z2Bokeh = buildSoftPlane1to1(z2Sharp, 0.32, false);

  // 4. Bake Sharp Focal-Plane Walkable Ground Layer Z3 (0.96x parallax, alpha=true preserves curved hill crests!)
  const z3Ground = document.createElement('canvas');
  z3Ground.width = fullW;
  z3Ground.height = z3H;
  const gctx = getFastOffscreen2D(z3Ground)!;
  gctx.save();
  gctx.translate(padX + width * 0.5, padY + height * 0.5 - z3TopInFull);
  gctx.scale(zBake, zBake);
  gctx.translate(-width * 0.5, -height * 0.5);
  drawWorldGroundLayerZ3(
    gctx,
    bakeWorld,
    dna,
    width,
    height,
    horizonPx,
    refCamX,
    refCamY,
    1.45,
    0.35
  );
  gctx.restore();

  const baseLights: { x: number; y: number; parallax: number; color: string; radius: number }[] = [
    ...lightsZ01.map((ls) => ({
      x: ls.x - pZ01LightRef.ox,
      y: ls.y - pZ01LightRef.oy,
      parallax: z01LightParallax,
      color: ls.color,
      radius: ls.radius,
    })),
    ...lightsZ2.map((ls) => ({
      x: ls.x - p2Ref.ox,
      y: ls.y - p2Ref.oy,
      parallax: 0.58,
      color: ls.color,
      radius: ls.radius,
    })),
  ];

  if (_worldBackdropPlaneCache.size >= 6) {
    const oldest = _worldBackdropPlaneCache.keys().next().value;
    if (oldest !== undefined) _worldBackdropPlaneCache.delete(oldest);
  }
  const entry: CachedWorldBackdropPlanes = {
    key,
    padX,
    padY,
    fullW,
    fullH,
    upperBandH,
    z3H,
    zBake,
    refCamX,
    refCamY,
    z0Sharp,
    z2Sharp,
    z0Bokeh,
    z2Bokeh,
    z3Ground,
    z3TopInFull,
    baseLights,
  };
  _worldBackdropPlaneCache.set(key, entry);
  return entry;
}

function drawWorldBackgroundLayersZ0ToZ2(
  ctx: CanvasRenderingContext2D,
  world: FilmWorldConfig,
  dna: StyleDNA,
  width: number,
  height: number,
  horizonPx: number,
  camX: number,
  camY: number,
  overscan: number,
  localSec: number,
  lightningFlash: number,
  layerFilter: 'all' | 'z0z1' | 'z2' = 'all'
): { x: number; y: number; color: string; radius: number }[] {
  const lights: { x: number; y: number; color: string; radius: number }[] = [];
  const extX = Math.max(width * 0.65, width * (overscan - 1) + width * 0.45);
  const extY = Math.max(height * 0.55, height * (overscan - 1) + height * 0.35);

  const p0 = computeParallaxOffset(camX, camY, 0.08, width, height);
  const p1 = computeParallaxOffset(camX, camY, 0.25, width, height);
  const p2 = computeParallaxOffset(camX, camY, 0.58, width, height);

  if (world.setId === 'rainy-alley') {
    if (layerFilter !== 'z2') {
    // Z0: Stormy midnight sky + layered rain clouds + distant clocktower/spire silhouettes
    const sky = ctx.createLinearGradient(0, -extY * 0.4, 0, horizonPx + 80);
    sky.addColorStop(0, lightningFlash > 0.2 ? '#3C5378' : '#0B1120');
    sky.addColorStop(0.55, lightningFlash > 0.2 ? '#59749C' : '#18243A');
    sky.addColorStop(1, '#293246');
    ctx.fillStyle = sky;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    const moonX = width * 0.78 + p0.ox;
    const moonY = height * 0.17 + p0.oy;
    const mGlow = ctx.createRadialGradient(moonX, moonY, 8, moonX, moonY, width * 0.14);
    mGlow.addColorStop(0, `rgba(238, 244, 255, ${(0.55 + lightningFlash * 0.35).toFixed(2)})`);
    mGlow.addColorStop(0.45, 'rgba(168, 194, 232, 0.18)');
    mGlow.addColorStop(1, 'rgba(168, 194, 232, 0)');
    ctx.fillStyle = mGlow;
    ctx.beginPath();
    ctx.arc(moonX, moonY, width * 0.14, 0, Math.PI * 2);
    ctx.fill();
    lights.push({ x: moonX, y: moonY, color: 'rgba(210, 228, 255, 0.26)', radius: width * 0.18 });

    // Layered storm clouds + distant spire silhouettes (Z0)
    ctx.save();
    ctx.translate(p0.ox, p0.oy);
    ctx.fillStyle = lightningFlash > 0.2 ? 'rgba(190, 212, 245, 0.22)' : 'rgba(18, 27, 46, 0.56)';
    for (let cl = -2; cl <= 5; cl++) {
      const cx = cl * (width * 0.24) + ((localSec * 9) % (width * 0.24));
      const cy = height * (0.13 + (Math.abs(cl) % 2) * 0.07);
      ctx.beginPath();
      ctx.ellipse(cx, cy, width * 0.12, height * 0.048, 0, 0, Math.PI * 2);
      ctx.ellipse(cx + width * 0.05, cy - height * 0.015, width * 0.085, height * 0.036, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = '#111829';
    for (let sp = -3; sp <= 8; sp++) {
      const sx = sp * (width * 0.16);
      const sw = width * 0.09;
      const sh = height * (0.24 + (Math.abs(sp * 3) % 4) * 0.05);
      ctx.beginPath();
      ctx.moveTo(sx, horizonPx + 20);
      ctx.lineTo(sx, horizonPx - sh + 26);
      if (Math.abs(sp) % 2 === 0) {
        ctx.lineTo(sx + sw * 0.32, horizonPx - sh + 26);
        ctx.lineTo(sx + sw * 0.5, horizonPx - sh - 34);
        ctx.lineTo(sx + sw * 0.68, horizonPx - sh + 26);
      } else {
        ctx.lineTo(sx + sw * 0.18, horizonPx - sh);
        ctx.lineTo(sx + sw * 0.82, horizonPx - sh);
      }
      ctx.lineTo(sx + sw, horizonPx - sh + 26);
      ctx.lineTo(sx + sw, horizonPx + 20);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();

    // Z1: Chimney / Mansard Rooftop / Water-Tank Horizon + Misty Warm Interior Windows
    ctx.save();
    ctx.translate(p1.ox, p1.oy);
    const roofSpanW = width * 0.15;
    for (let b = -4; b <= 10; b++) {
      const bx = b * roofSpanW;
      const bw = roofSpanW * 0.96;
      const bh = height * (0.25 + (Math.abs(b * 5) % 4) * 0.048);
      const topY = horizonPx - bh;
      ctx.fillStyle = b % 2 === 0 ? '#161F32' : '#1B253A';
      ctx.fillRect(bx, topY + 20, bw, bh + 30);

      // Mansard / Gable roofline + brick chimney
      ctx.fillStyle = '#0F1625';
      ctx.beginPath();
      ctx.moveTo(bx - 4, topY + 22);
      ctx.lineTo(bx + bw * 0.15, topY);
      ctx.lineTo(bx + bw * 0.85, topY);
      ctx.lineTo(bx + bw + 4, topY + 22);
      ctx.closePath();
      ctx.fill();
      ctx.fillRect(bx + bw * 0.72, topY - 14, 10, 18);

      // Rooftop wooden water tank on every 4th building
      if (Math.abs(b) % 4 === 1) {
        const tx = bx + bw * 0.25;
        ctx.strokeStyle = '#0D1320';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(tx + 3, topY);
        ctx.lineTo(tx + 6, topY - 14);
        ctx.moveTo(tx + 21, topY);
        ctx.lineTo(tx + 18, topY - 14);
        ctx.stroke();
        ctx.fillStyle = '#131B2C';
        ctx.fillRect(tx + 2, topY - 30, 20, 16);
        ctx.beginPath();
        ctx.moveTo(tx, topY - 30);
        ctx.lineTo(tx + 12, topY - 38);
        ctx.lineTo(tx + 24, topY - 30);
        ctx.closePath();
        ctx.fill();
      }

      // Steamy warm interior windows with inner perspective muntins
      for (let wr = 0; wr < 2; wr++) {
        for (let wc = 0; wc < 2; wc++) {
          if ((Math.abs(b) + wr + wc) % 3 === 0) continue;
          const wx = bx + bw * (0.18 + wc * 0.42);
          const wy = topY + 34 + wr * 34;
          const ww = Math.max(10, bw * 0.18);
          const wh = 20;
          const wGlow = ctx.createRadialGradient(wx + ww * 0.5, wy + wh * 0.5, 2, wx + ww * 0.5, wy + wh * 0.5, ww * 1.4);
          wGlow.addColorStop(0, 'rgba(255, 208, 118, 0.34)');
          wGlow.addColorStop(1, 'rgba(255, 208, 118, 0)');
          ctx.fillStyle = wGlow;
          ctx.fillRect(wx - ww * 0.6, wy - 8, ww * 2.2, wh + 18);

          const inGrad = ctx.createLinearGradient(wx, wy, wx, wy + wh);
          inGrad.addColorStop(0, 'rgba(255, 224, 150, 0.78)');
          inGrad.addColorStop(1, 'rgba(214, 138, 62, 0.58)');
          ctx.fillStyle = inGrad;
          ctx.fillRect(wx, wy, ww, wh);
          ctx.strokeStyle = '#101726';
          ctx.lineWidth = 1.4;
          ctx.strokeRect(wx, wy, ww, wh);
          ctx.beginPath();
          ctx.moveTo(wx + ww * 0.5, wy);
          ctx.lineTo(wx + ww * 0.5, wy + wh);
          ctx.moveTo(wx, wy + wh * 0.52);
          ctx.lineTo(wx + ww, wy + wh * 0.52);
          ctx.stroke();
        }
      }
    }
    ctx.restore();

    }
    if (layerFilter !== 'z0z1') {
    // Z2: Arched Stone Facades + Wrought-Iron Balconies + Striped Awnings + Cast-Iron Streetlamp Cone
    ctx.save();
    ctx.translate(p2.ox, p2.oy);
    const leftWallX = -extX;
    const leftWallW = extX + width * 0.24;
    const rightWallX = width * 0.78;
    const rightWallW = width * 0.22 + extX;

    // Left stone facade
    const lwGrad = ctx.createLinearGradient(0, 20, 0, horizonPx + 18);
    lwGrad.addColorStop(0, '#1D2538');
    lwGrad.addColorStop(1, '#141A28');
    ctx.fillStyle = lwGrad;
    ctx.fillRect(leftWallX, -extY * 0.3, leftWallW, horizonPx + extY * 0.3 + 22);
    ctx.fillRect(rightWallX, -extY * 0.3, rightWallW, horizonPx + extY * 0.3 + 22);

    // Stone archways & wrought-iron balconies on both facades
    ctx.strokeStyle = 'rgba(165, 188, 224, 0.14)';
    ctx.lineWidth = 1.6;
    for (const archCx of [width * 0.09, width * 0.87]) {
      const archW = width * 0.12;
      const archTopY = horizonPx - height * 0.23;
      const cafeGlow = ctx.createRadialGradient(archCx, horizonPx - height * 0.12, 8, archCx, horizonPx - height * 0.1, archW * 1.3);
      cafeGlow.addColorStop(0, 'rgba(255, 204, 108, 0.52)');
      cafeGlow.addColorStop(1, 'rgba(255, 180, 78, 0)');
      ctx.fillStyle = cafeGlow;
      ctx.fillRect(archCx - archW * 1.3, archTopY - 30, archW * 2.6, height * 0.34);

      const glassGrad = ctx.createLinearGradient(0, archTopY, 0, horizonPx);
      glassGrad.addColorStop(0, '#FFE29E');
      glassGrad.addColorStop(0.65, '#EA9F48');
      glassGrad.addColorStop(1, '#8C4E26');
      ctx.fillStyle = glassGrad;
      ctx.beginPath();
      ctx.moveTo(archCx - archW * 0.45, horizonPx);
      ctx.lineTo(archCx - archW * 0.45, archTopY + archW * 0.45);
      ctx.arc(archCx, archTopY + archW * 0.45, archW * 0.45, Math.PI, 0);
      ctx.lineTo(archCx + archW * 0.45, horizonPx);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = dna.inkColor;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Striped bistro awning over arch
      const stripes = 6;
      const sw = (archW * 1.04) / stripes;
      const awnY = archTopY + archW * 0.32;
      for (let st = 0; st < stripes; st++) {
        const sx = archCx - archW * 0.52 + st * sw;
        ctx.fillStyle = st % 2 === 0 ? '#C4422B' : '#EFE3CD';
        ctx.fillRect(sx, awnY, sw + 0.6, 13);
        ctx.beginPath();
        ctx.arc(sx + sw * 0.5, awnY + 13, sw * 0.5, 0, Math.PI);
        ctx.fill();
      }

      // Upper floor arched French window + wrought-iron balcony
      const balY = archTopY - height * 0.14;
      ctx.fillStyle = 'rgba(246, 198, 108, 0.68)';
      ctx.fillRect(archCx - archW * 0.28, balY, archW * 0.56, height * 0.11);
      ctx.strokeStyle = '#0D121D';
      ctx.lineWidth = 2;
      ctx.strokeRect(archCx - archW * 0.36, balY + height * 0.07, archW * 0.72, height * 0.045);
      for (let r = -3; r <= 3; r++) {
        const rx = archCx + (r / 3.5) * archW * 0.34;
        ctx.beginPath();
        ctx.moveTo(rx, balY + height * 0.07);
        ctx.lineTo(rx, balY + height * 0.115);
        ctx.stroke();
      }
    }

    // Ornate Cast-Iron Streetlamp + Volumetric Amber Light Cone
    const lampX = width * 0.58;
    const lampBaseY = horizonPx + 14;
    const lampTopY = horizonPx - height * 0.36;
    const bulbX = lampX - width * 0.028;
    const bulbY = lampTopY + 12;

    ctx.strokeStyle = '#121620';
    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(6, width * 0.0065);
    ctx.beginPath();
    ctx.moveTo(lampX, lampBaseY);
    ctx.lineTo(lampX, lampTopY);
    ctx.quadraticCurveTo(lampX, lampTopY - 24, bulbX, lampTopY - 4);
    ctx.stroke();
    // Decorative scroll bracket + lantern cage
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(lampX - width * 0.011, lampTopY + 8, 9, 0, Math.PI * 1.6);
    ctx.stroke();

    const cone = ctx.createRadialGradient(bulbX, bulbY, 8, bulbX, horizonPx + height * 0.08, height * 0.46);
    cone.addColorStop(0, 'rgba(255, 232, 152, 0.78)');
    cone.addColorStop(0.32, 'rgba(246, 182, 68, 0.26)');
    cone.addColorStop(1, 'rgba(246, 182, 68, 0)');
    ctx.fillStyle = cone;
    ctx.beginPath();
    ctx.moveTo(bulbX - 16, bulbY);
    ctx.lineTo(bulbX + 16, bulbY);
    ctx.lineTo(bulbX + width * 0.18, horizonPx + height * 0.26);
    ctx.lineTo(bulbX - width * 0.22, horizonPx + height * 0.26);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#FFF8DB';
    ctx.beginPath();
    ctx.arc(bulbX, bulbY, Math.max(7, width * 0.008), 0, Math.PI * 2);
    ctx.fill();
    lights.push({
      x: bulbX + p2.ox,
      y: bulbY + p2.oy,
      color: 'rgba(255, 198, 102, 0.34)',
      radius: width * 0.22,
    });
    ctx.restore();
    }
  } else if (world.setId === 'golden-hill') {
    if (layerFilter !== 'z2') {
    // Z0: Multi-stop Golden-Coral Sunset Sky + Volumetric Sunbeams (God-Rays)
    const sky = ctx.createLinearGradient(0, -extY * 0.4, 0, horizonPx + 70);
    sky.addColorStop(0, '#5A78A8');
    sky.addColorStop(0.28, '#B8A8B8');
    sky.addColorStop(0.58, '#F4CFA2');
    sky.addColorStop(0.84, '#F5A66E');
    sky.addColorStop(1, '#EC7E56');
    ctx.fillStyle = sky;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    const sunX = width * 0.74 + p0.ox;
    const sunY = height * 0.23 + p0.oy;

    // Volumetric diagonal god-rays fanning from sunset sun
    ctx.save();
    for (let r = 0; r < 6; r++) {
      const ang = -0.55 + r * 0.24 + Math.sin(localSec * 0.4 + r) * 0.02;
      ctx.save();
      ctx.translate(sunX, sunY);
      ctx.rotate(ang);
      const rg = ctx.createLinearGradient(0, 0, 0, height * 0.95);
      rg.addColorStop(0, 'rgba(255, 244, 198, 0.20)');
      rg.addColorStop(0.55, 'rgba(255, 198, 128, 0.07)');
      rg.addColorStop(1, 'rgba(255, 178, 108, 0)');
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.moveTo(-width * 0.015, 0);
      ctx.lineTo(width * 0.015, 0);
      ctx.lineTo(width * 0.095, height * 0.95);
      ctx.lineTo(-width * 0.095, height * 0.95);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
    ctx.restore();

    const sunGlow = ctx.createRadialGradient(sunX, sunY, 16, sunX, sunY, width * 0.22);
    sunGlow.addColorStop(0, 'rgba(255, 250, 214, 0.96)');
    sunGlow.addColorStop(0.35, 'rgba(252, 184, 82, 0.44)');
    sunGlow.addColorStop(1, 'rgba(235, 102, 54, 0)');
    ctx.fillStyle = sunGlow;
    ctx.beginPath();
    ctx.arc(sunX, sunY, width * 0.22, 0, Math.PI * 2);
    ctx.fill();
    lights.push({ x: sunX, y: sunY, color: 'rgba(255, 208, 124, 0.36)', radius: width * 0.28 });

    // Painterly coral-rimmed cumulus clouds
    const drift = (localSec * 12) % (width + 260);
    for (const [cx0, cy0, sc] of [
      [0.12 * width, 0.16 * height, 1.05],
      [0.44 * width, 0.12 * height, 0.85],
      [0.78 * width, 0.20 * height, 0.95],
    ]) {
      const x = ((cx0 + drift) % (width + 260)) - 130 + p0.ox;
      const y = cy0 + p0.oy;
      ctx.fillStyle = 'rgba(246, 178, 146, 0.52)';
      ctx.beginPath();
      ctx.arc(x, y + 6, 30 * sc, 0, Math.PI * 2);
      ctx.arc(x + 36 * sc, y - 4 * sc, 38 * sc, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = 'rgba(255, 249, 238, 0.86)';
      ctx.beginPath();
      ctx.arc(x, y, 28 * sc, 0, Math.PI * 2);
      ctx.arc(x + 34 * sc, y - 10 * sc, 36 * sc, 0, Math.PI * 2);
      ctx.arc(x + 68 * sc, y + 2 * sc, 25 * sc, 0, Math.PI * 2);
      ctx.fill();
    }

    // Z1: Atmospheric Purple-Blue Distant Mountain Ridges
    ctx.save();
    ctx.translate(p1.ox, p1.oy);
    ctx.fillStyle = '#7C7098';
    ctx.beginPath();
    ctx.moveTo(-extX, height + extY);
    for (let x = -extX; x <= width + extX; x += 48) {
      const y = horizonPx - height * 0.14 + Math.sin(x * 0.0045 + 0.8) * (height * 0.065) + Math.cos(x * 0.011) * (height * 0.025);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(width + extX, height + extY);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#94788E';
    ctx.beginPath();
    ctx.moveTo(-extX, height + extY);
    for (let x = -extX; x <= width + extX; x += 44) {
      const y = horizonPx - height * 0.06 + Math.sin(x * 0.006 + 2.3) * (height * 0.045);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(width + extX, height + extY);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    }
    if (layerFilter !== 'z0z1') {
    // Z2: Rolling Golden-Olive Midground Hill + Organic Fractal Branching Trees + Rustic Wooden Fence
    ctx.save();
    ctx.translate(p2.ox, p2.oy);
    const midHillGrad = ctx.createLinearGradient(0, horizonPx - 50, 0, height);
    midHillGrad.addColorStop(0, '#B58454');
    midHillGrad.addColorStop(1, '#7D5B3A');
    ctx.fillStyle = midHillGrad;
    ctx.beginPath();
    ctx.moveTo(-extX, horizonPx + 45);
    ctx.quadraticCurveTo(width * 0.28, horizonPx - 62, width * 0.68, horizonPx + 12);
    ctx.quadraticCurveTo(width * 0.96, horizonPx - 28, width + extX, horizonPx + 32);
    ctx.lineTo(width + extX, height + extY);
    ctx.lineTo(-extX, height + extY);
    ctx.closePath();
    ctx.fill();

    const sway = Math.sin(localSec * 2.3) * 8 * world.windStrength;
    drawFractalFoliageTree25D(
      ctx,
      width * 0.81,
      horizonPx + 10,
      height * 0.26,
      sway,
      '#3E2A1E',
      ['#5E3B28', world.harmonizeToStyleDna ? dna.accentColor : '#C85E32', '#F5B858']
    );
    drawFractalFoliageTree25D(
      ctx,
      width * 0.16,
      horizonPx - 14,
      height * 0.18,
      sway * 0.75,
      '#4A3326',
      ['#563A2C', '#B85A34', '#EFA852']
    );

    // Rustic wooden split-rail fence following hill ridge
    ctx.strokeStyle = '#4E3524';
    ctx.lineCap = 'round';
    for (let rail = 0; rail < 2; rail++) {
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (let fx = -extX * 0.5; fx <= width + extX * 0.5; fx += 48) {
        const ridgeY = horizonPx + 18 - Math.sin((fx / Math.max(1, width)) * Math.PI) * 28 - rail * 9;
        if (fx === -extX * 0.5) ctx.moveTo(fx, ridgeY);
        else ctx.lineTo(fx, ridgeY);
      }
      ctx.stroke();
    }
    ctx.fillStyle = '#3F2A1C';
    for (let fx = -extX * 0.4; fx <= width + extX * 0.4; fx += 76) {
      const postBaseY = horizonPx + 24 - Math.sin((fx / Math.max(1, width)) * Math.PI) * 28;
      ctx.fillRect(fx - 2.5, postBaseY - 24, 5, 26);
    }
    ctx.restore();
    }
  } else if (world.setId === 'moonlit-forest') {
    const isDayForest = world.timeOfDay === 'day';
    if (layerFilter !== 'z2') {
    // Z0: Deep Indigo (or Daylight Woodland) Sky + Multi-Ring Moon/Sun Halo + Stardust
    const sky = ctx.createLinearGradient(0, -extY * 0.4, 0, height);
    if (isDayForest) {
      sky.addColorStop(0, '#4E86A6');
      sky.addColorStop(0.55, '#8EC5CE');
      sky.addColorStop(1, '#BCE0C8');
    } else {
      sky.addColorStop(0, '#091224');
      sky.addColorStop(0.55, '#132742');
      sky.addColorStop(1, '#0F1F2E');
    }
    ctx.fillStyle = sky;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    ctx.save();
    ctx.translate(p0.ox, p0.oy);
    for (let s = 0; s < 54; s++) {
      const sx = ((s * 137) % Math.round(width + extX)) - extX * 0.5;
      const sy = ((s * 79) % Math.max(40, Math.round(horizonPx * 0.85)));
      const tw = 0.35 + 0.65 * Math.abs(Math.sin(localSec * 1.9 + s));
      ctx.fillStyle = `rgba(218, 238, 255, ${tw.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(sx, sy, s % 6 === 0 ? 1.9 : 1.1, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    const mx = width * 0.32 + p0.ox;
    const my = height * 0.2 + p0.oy;
    const mGlow = ctx.createRadialGradient(mx, my, 16, mx, my, width * 0.2);
    mGlow.addColorStop(0, 'rgba(235, 248, 255, 0.94)');
    mGlow.addColorStop(0.28, 'rgba(150, 208, 252, 0.34)');
    mGlow.addColorStop(1, 'rgba(110, 175, 230, 0)');
    ctx.fillStyle = mGlow;
    ctx.beginPath();
    ctx.arc(mx, my, width * 0.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#F2FAFF';
    ctx.beginPath();
    ctx.arc(mx, my, Math.max(20, width * 0.026), 0, Math.PI * 2);
    ctx.fill();
    lights.push({ x: mx, y: my, color: 'rgba(162, 218, 255, 0.32)', radius: width * 0.24 });

    // Z1: Misty Layered Woodland Hills
    ctx.save();
    ctx.translate(p1.ox, p1.oy);
    ctx.fillStyle = '#122438';
    ctx.beginPath();
    ctx.moveTo(-extX, horizonPx + 40);
    for (let x = -extX; x <= width + extX; x += 42) {
      const y = horizonPx - height * 0.16 + Math.sin(x * 0.007) * (height * 0.045) - Math.abs(Math.sin(x * 0.035)) * 18;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(width + extX, horizonPx + 40);
    ctx.closePath();
    ctx.fill();

    const farMist = ctx.createLinearGradient(0, horizonPx - 80, 0, horizonPx + 30);
    farMist.addColorStop(0, 'rgba(148, 204, 240, 0)');
    farMist.addColorStop(0.55, 'rgba(148, 204, 240, 0.16)');
    farMist.addColorStop(1, 'rgba(148, 204, 240, 0)');
    ctx.fillStyle = farMist;
    ctx.fillRect(-extX, horizonPx - 80, width + extX * 2, 110);
    ctx.restore();

    }
    if (layerFilter !== 'z0z1') {
    // Z2: Bark-Textured Ancient Organic Tree Trunks with Roots & Branches + Diagonal Moonlight Shafts
    ctx.save();
    ctx.translate(p2.ox, p2.oy);
    for (let sh = 0; sh < 3; sh++) {
      const sx = width * (0.22 + sh * 0.24);
      const beam = ctx.createLinearGradient(sx - 60, -40, sx + 120, horizonPx + 80);
      beam.addColorStop(0, 'rgba(182, 226, 255, 0.16)');
      beam.addColorStop(1, 'rgba(182, 226, 255, 0)');
      ctx.fillStyle = beam;
      ctx.beginPath();
      ctx.moveTo(sx - 40, -extY * 0.3);
      ctx.lineTo(sx + 24, -extY * 0.3);
      ctx.lineTo(sx + 185, horizonPx + 60);
      ctx.lineTo(sx + 55, horizonPx + 60);
      ctx.closePath();
      ctx.fill();
    }

    for (const fracX of [-0.18, 0.09, 0.27, 0.73, 0.91, 1.18]) {
      const tx = width * fracX;
      const tw = Math.max(28, width * 0.042);
      const baseY = horizonPx + 18;
      ctx.fillStyle = '#0D1924';
      ctx.beginPath();
      // Flared organic roots + tapered trunk + upper boughs
      ctx.moveTo(tx - tw * 1.05, baseY + 10);
      ctx.quadraticCurveTo(tx - tw * 0.52, baseY - 28, tx - tw * 0.45, -extY * 0.35);
      ctx.lineTo(tx + tw * 0.45, -extY * 0.35);
      ctx.quadraticCurveTo(tx + tw * 0.52, baseY - 28, tx + tw * 1.1, baseY + 10);
      ctx.closePath();
      ctx.fill();

      // Reaching crooked branches
      ctx.strokeStyle = '#0D1924';
      ctx.lineWidth = tw * 0.32;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(tx, horizonPx - height * 0.26);
      ctx.quadraticCurveTo(tx + tw * 1.6, horizonPx - height * 0.34, tx + tw * 3.1, horizonPx - height * 0.31);
      ctx.moveTo(tx, horizonPx - height * 0.32);
      ctx.quadraticCurveTo(tx - tw * 1.5, horizonPx - height * 0.40, tx - tw * 2.8, horizonPx - height * 0.38);
      ctx.stroke();

      // Moonlight bark ridge highlights on moon-facing edge
      ctx.strokeStyle = 'rgba(158, 212, 248, 0.18)';
      ctx.lineWidth = 1.6;
      for (let b = 0; b < 4; b++) {
        const bx = tx + (fracX > 0.32 ? -tw * 0.32 : tw * 0.32) + (b - 1.5) * 3;
        ctx.beginPath();
        ctx.moveTo(bx, horizonPx - height * (0.05 + b * 0.07));
        ctx.lineTo(bx + 1, horizonPx - height * (0.14 + b * 0.07));
        ctx.stroke();
      }
    }
    ctx.restore();
    }
  } else if (world.setId === 'cosmic-nebula') {
    if (layerFilter !== 'z2') {
    // Z0: Deep Cosmic Twilight + Dual-Tone Magenta/Cyan Nebula + Starfield
    const sky = ctx.createLinearGradient(0, -extY * 0.4, 0, height);
    sky.addColorStop(0, '#09071C');
    sky.addColorStop(0.5, '#1A1344');
    sky.addColorStop(1, '#121B3A');
    ctx.fillStyle = sky;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    ctx.save();
    ctx.translate(p0.ox, p0.oy);
    const neb1 = ctx.createRadialGradient(width * 0.28, height * 0.28, 12, width * 0.28, height * 0.28, width * 0.34);
    neb1.addColorStop(0, 'rgba(232, 92, 188, 0.34)');
    neb1.addColorStop(0.55, 'rgba(112, 96, 248, 0.16)');
    neb1.addColorStop(1, 'rgba(112, 96, 248, 0)');
    ctx.fillStyle = neb1;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    const neb2 = ctx.createRadialGradient(width * 0.72, height * 0.36, 12, width * 0.72, height * 0.36, width * 0.30);
    neb2.addColorStop(0, 'rgba(68, 226, 224, 0.24)');
    neb2.addColorStop(1, 'rgba(68, 226, 224, 0)');
    ctx.fillStyle = neb2;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    for (let s = 0; s < 84; s++) {
      const sx = ((s * 149) % Math.round(width + extX)) - extX * 0.5;
      const sy = ((s * 83) % Math.max(50, Math.round(horizonPx * 0.96)));
      const tw = 0.35 + 0.65 * Math.abs(Math.sin(localSec * (1.6 + (s % 4) * 0.4) + s));
      ctx.fillStyle = s % 4 === 0 ? `rgba(255, 224, 152, ${tw.toFixed(2)})` : `rgba(228, 240, 255, ${tw.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(sx, sy, s % 7 === 0 ? 2.3 : 1.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Z1: Ringed Pastel Planet + Crescent Companion Moon
    ctx.save();
    ctx.translate(p1.ox, p1.oy);
    const px = width * 0.76;
    const py = height * 0.24;
    const pr = Math.max(34, width * 0.046);
    const pGrad = ctx.createRadialGradient(px - pr * 0.3, py - pr * 0.3, 6, px, py, pr);
    pGrad.addColorStop(0, '#FFE7B2');
    pGrad.addColorStop(0.55, '#E48C6E');
    pGrad.addColorStop(1, '#5D2E5E');
    ctx.fillStyle = pGrad;
    ctx.beginPath();
    ctx.arc(px, py, pr, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 232, 184, 0.68)';
    ctx.lineWidth = Math.max(4, pr * 0.12);
    ctx.beginPath();
    ctx.ellipse(px, py, pr * 1.85, pr * 0.42, -0.26, 0, Math.PI * 2);
    ctx.stroke();
    lights.push({ x: px + p1.ox, y: py + p1.oy, color: 'rgba(244, 184, 232, 0.30)', radius: width * 0.22 });
    ctx.restore();

    }
    if (layerFilter !== 'z0z1') {
    // Z2: Crystalline Alien Spires & Nebula Horizon Ridges
    ctx.save();
    ctx.translate(p2.ox, p2.oy);
    ctx.fillStyle = '#1E214A';
    ctx.beginPath();
    ctx.moveTo(-extX, horizonPx + 40);
    for (let x = -extX; x <= width + extX; x += 56) {
      const y = horizonPx - height * 0.08 + Math.sin(x * 0.008) * 28;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(width + extX, horizonPx + 40);
    ctx.closePath();
    ctx.fill();

    for (let cr = -2; cr <= 8; cr++) {
      const cx = cr * (width * 0.15) + 40;
      const ch = height * (0.10 + (Math.abs(cr * 3) % 3) * 0.045);
      const cGrad = ctx.createLinearGradient(cx, horizonPx - ch, cx, horizonPx + 14);
      cGrad.addColorStop(0, 'rgba(122, 224, 255, 0.72)');
      cGrad.addColorStop(1, 'rgba(42, 48, 102, 0.92)');
      ctx.fillStyle = cGrad;
      ctx.beginPath();
      ctx.moveTo(cx - 20, horizonPx + 14);
      ctx.lineTo(cx - 3, horizonPx - ch);
      ctx.lineTo(cx + 15, horizonPx - ch * 0.68);
      ctx.lineTo(cx + 24, horizonPx + 14);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
    }
  } else if (world.setId === 'concert-stage') {
    if (layerFilter !== 'z2') {
    // Z0: Concert Hall Ceiling + Overhead Rigging Truss + Volumetric Spotlights
    const bg = ctx.createLinearGradient(0, -extY * 0.4, 0, height);
    bg.addColorStop(0, '#11071E');
    bg.addColorStop(0.6, '#26103D');
    bg.addColorStop(1, '#12081C');
    ctx.fillStyle = bg;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    // Z1: Warm Backdrop Acoustic Light Wall + Sweeping Beams
    ctx.save();
    ctx.translate(p1.ox, p1.oy);
    const pulse = Math.pow(Math.abs(Math.sin(localSec * Math.PI * 1.8)), 2.4);
    for (let eq = -3; eq < 21; eq++) {
      const ex = eq * (width * 0.055);
      const eh = height * 0.06 + Math.abs(Math.sin(localSec * 4.4 + eq * 0.8)) * (height * (0.12 + pulse * 0.05));
      ctx.fillStyle = eq % 2 === 0 ? 'rgba(255, 198, 92, 0.18)' : 'rgba(255, 88, 168, 0.18)';
      ctx.fillRect(ex, horizonPx - eh, width * 0.036, eh);
    }

    const beams = [
      { ox: width * 0.2, col: 'rgba(255, 92, 178, 0.26)', ang: 0.32 + Math.sin(localSec * 1.6) * 0.18 },
      { ox: width * 0.5, col: 'rgba(255, 218, 112, 0.30)', ang: Math.sin(localSec * 1.2) * 0.14 },
      { ox: width * 0.8, col: 'rgba(78, 224, 255, 0.26)', ang: -0.32 - Math.cos(localSec * 1.5) * 0.18 },
    ];
    for (const bm of beams) {
      ctx.save();
      ctx.translate(bm.ox, height * 0.03);
      ctx.rotate(bm.ang);
      const bGrad = ctx.createLinearGradient(0, 0, 0, height * 0.88);
      bGrad.addColorStop(0, bm.col);
      bGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.fillStyle = bGrad;
      ctx.beginPath();
      ctx.moveTo(-18, 0);
      ctx.lineTo(18, 0);
      ctx.lineTo(width * 0.13, height * 0.88);
      ctx.lineTo(-width * 0.13, height * 0.88);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
    lights.push({ x: width * 0.5 + p1.ox, y: height * 0.06 + p1.oy, color: 'rgba(255, 214, 128, 0.34)', radius: width * 0.26 });
    ctx.restore();

    }
    if (layerFilter !== 'z0z1') {
    // Z2: Draped Crimson Velvet Stage Curtains (extended past outer overscan!) + Speaker Stacks
    ctx.save();
    ctx.translate(p2.ox, p2.oy);
    for (const side of [-1, 1]) {
      const innerX = side < 0 ? width * 0.13 : width * 0.87;
      const outerX = side < 0 ? -extX : width + extX;
      const cGrad = ctx.createLinearGradient(outerX, 0, innerX, 0);
      cGrad.addColorStop(0, '#38091B');
      cGrad.addColorStop(0.65, '#7C1838');
      cGrad.addColorStop(1, '#4C0D22');
      ctx.fillStyle = cGrad;
      ctx.beginPath();
      ctx.moveTo(outerX, -extY * 0.4);
      ctx.lineTo(innerX, -extY * 0.4);
      ctx.quadraticCurveTo(innerX - side * width * 0.035, horizonPx * 0.55, innerX - side * width * 0.01, horizonPx + 14);
      ctx.lineTo(outerX, horizonPx + 14);
      ctx.closePath();
      ctx.fill();

      // Gold curtain tieback cord
      ctx.strokeStyle = '#E8B84B';
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.arc(innerX - side * 14, horizonPx * 0.58, 18, 0, Math.PI);
      ctx.stroke();
    }
    ctx.restore();
    }
  } else {
    // ---- SET 6: CANYON CHASE (`canyon-chase`) ----
    if (layerFilter !== 'z2') {
    // Z0: Blazing Copper-Crimson Canyon Sunset Sky
    const sky = ctx.createLinearGradient(0, -extY * 0.4, 0, horizonPx + 60);
    sky.addColorStop(0, '#311838');
    sky.addColorStop(0.46, '#963A42');
    sky.addColorStop(0.82, '#E87E46');
    sky.addColorStop(1, '#F6B665');
    ctx.fillStyle = sky;
    ctx.fillRect(-extX, -extY, width + extX * 2, height + extY * 2);

    const sunX = width * 0.72 + p0.ox;
    const sunY = height * 0.26 + p0.oy;
    const sGlow = ctx.createRadialGradient(sunX, sunY, 14, sunX, sunY, width * 0.2);
    sGlow.addColorStop(0, 'rgba(255, 244, 198, 0.92)');
    sGlow.addColorStop(0.4, 'rgba(244, 138, 66, 0.38)');
    sGlow.addColorStop(1, 'rgba(214, 72, 48, 0)');
    ctx.fillStyle = sGlow;
    ctx.beginPath();
    ctx.arc(sunX, sunY, width * 0.2, 0, Math.PI * 2);
    ctx.fill();
    lights.push({ x: sunX, y: sunY, color: 'rgba(255, 178, 96, 0.34)', radius: width * 0.24 });

    // Z1: Distant Layered Sandstone Mesas & Monument Buttes
    ctx.save();
    ctx.translate(p1.ox, p1.oy);
    ctx.fillStyle = '#6A2D3E';
    for (let m = -3; m <= 8; m++) {
      const mx = m * (width * 0.18);
      const mh = height * (0.16 + (Math.abs(m * 3) % 3) * 0.05);
      ctx.beginPath();
      ctx.moveTo(mx - 18, horizonPx + 20);
      ctx.lineTo(mx + 22, horizonPx - mh);
      ctx.lineTo(mx + width * 0.11, horizonPx - mh);
      ctx.lineTo(mx + width * 0.15, horizonPx + 20);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();

    }
    if (layerFilter !== 'z0z1') {
    // Z2: Stratified Red-Rock Ridges + Saguaro Cactus Silhouettes
    ctx.save();
    ctx.translate(p2.ox, p2.oy);
    const mesaGrad = ctx.createLinearGradient(0, horizonPx - height * 0.18, 0, horizonPx + 30);
    mesaGrad.addColorStop(0, '#8C3B32');
    mesaGrad.addColorStop(1, '#582224');
    ctx.fillStyle = mesaGrad;
    ctx.beginPath();
    ctx.moveTo(-extX, horizonPx + 30);
    for (let x = -extX; x <= width + extX; x += 64) {
      const y = horizonPx - height * 0.07 + Math.sin(x * 0.0075) * 26;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(width + extX, horizonPx + 30);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = '#3C171C';
    ctx.lineCap = 'round';
    for (const cxFrac of [0.14, 0.38, 0.66, 0.88]) {
      const cx = width * cxFrac;
      const cy = horizonPx + 6;
      const ch = height * 0.09;
      ctx.lineWidth = Math.max(5, width * 0.0055);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx, cy - ch);
      ctx.moveTo(cx - 12, cy - ch * 0.62);
      ctx.quadraticCurveTo(cx - 12, cy - ch * 0.42, cx, cy - ch * 0.42);
      ctx.moveTo(cx - 12, cy - ch * 0.62);
      ctx.lineTo(cx - 12, cy - ch * 0.84);
      ctx.moveTo(cx + 12, cy - ch * 0.52);
      ctx.quadraticCurveTo(cx + 12, cy - ch * 0.34, cx, cy - ch * 0.34);
      ctx.moveTo(cx + 12, cy - ch * 0.52);
      ctx.lineTo(cx + 12, cy - ch * 0.76);
      ctx.stroke();
    }
    ctx.restore();
    }
  }

  return lights;
}

/**
 * Renders Sharp Focal-Plane Walkable Ground Layer `Z3` AFTER `applyBilinearBokehPass`!
 * Guarantees Z3 cobblestones/grass/moss and Z4 character shoes share the exact 100% crisp focal plane!
 */
function drawWorldGroundLayerZ3(
  ctx: CanvasRenderingContext2D,
  world: FilmWorldConfig,
  dna: StyleDNA,
  width: number,
  height: number,
  horizonPx: number,
  camX: number,
  camY: number,
  overscan: number,
  localSec: number
) {
  const extX = Math.max(width * 0.65, width * (overscan - 1) + width * 0.45);
  const extY = Math.max(height * 0.55, height * (overscan - 1) + height * 0.35);
  const p3 = computeParallaxOffset(camX, camY, 0.96, width, height);

  ctx.save();
  ctx.translate(p3.ox, p3.oy);

  if (world.setId === 'rainy-alley') {
    const floorGrad = ctx.createLinearGradient(0, horizonPx, 0, height + extY * 0.3);
    floorGrad.addColorStop(0, '#1D2434');
    floorGrad.addColorStop(0.45, '#151B28');
    floorGrad.addColorStop(1, '#0D111A');
    ctx.fillStyle = floorGrad;
    ctx.fillRect(-extX, horizonPx - 4, width + extX * 2, height - horizonPx + extY + 8);

    // Perspective cobblestone stone courses & radial mortar joints
    const vanishX = width * 0.5;
    ctx.strokeStyle = 'rgba(182, 202, 235, 0.09)';
    ctx.lineWidth = 1.2;
    const rows = 9;
    for (let r = 1; r <= rows; r++) {
      const f = Math.pow(r / rows, 1.45);
      const ry = horizonPx + f * (height - horizonPx + extY * 0.35);
      ctx.beginPath();
      ctx.moveTo(-extX, ry);
      ctx.lineTo(width + extX, ry);
      ctx.stroke();
    }
    for (let c = -10; c <= 10; c++) {
      ctx.beginPath();
      ctx.moveTo(vanishX + c * (width * 0.03), horizonPx);
      ctx.lineTo(vanishX + c * (width * 0.14), height + extY * 0.4);
      ctx.stroke();
    }

    // Natural wet puddle basins reflecting warm amber streetlamp & cool storm sky
    for (const [pxFrac, pyFrac, rxFrac, ryFrac, warm] of [
      [0.54, 0.32, 0.15, 0.048, true],
      [0.24, 0.56, 0.12, 0.038, false],
      [0.76, 0.68, 0.13, 0.042, true],
    ] as const) {
      const px = width * pxFrac;
      const py = horizonPx + (height - horizonPx) * pyFrac;
      const rx = width * rxFrac;
      const ry = height * ryFrac;
      const pud = ctx.createRadialGradient(px, py, 4, px, py, rx);
      if (warm) {
        pud.addColorStop(0, 'rgba(252, 198, 92, 0.30)');
        pud.addColorStop(0.65, 'rgba(118, 152, 204, 0.14)');
      } else {
        pud.addColorStop(0, 'rgba(148, 184, 232, 0.22)');
        pud.addColorStop(0.7, 'rgba(84, 112, 158, 0.10)');
      }
      pud.addColorStop(1, 'rgba(16, 22, 34, 0)');
      ctx.fillStyle = pud;
      ctx.beginPath();
      ctx.ellipse(px, py, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (world.setId === 'golden-hill') {
    const grass = ctx.createLinearGradient(0, horizonPx - 16, 0, height + extY * 0.3);
    grass.addColorStop(0, '#9C7D46');
    grass.addColorStop(0.55, '#725A34');
    grass.addColorStop(1, '#4B3A23');
    ctx.fillStyle = grass;
    ctx.beginPath();
    ctx.moveTo(-extX, horizonPx + 26);
    ctx.quadraticCurveTo(width * 0.32, horizonPx - 20, width * 0.68, horizonPx + 20);
    ctx.quadraticCurveTo(width * 0.92, horizonPx + 36, width + extX, horizonPx + 10);
    ctx.lineTo(width + extX, height + extY);
    ctx.lineTo(-extX, height + extY);
    ctx.closePath();
    ctx.fill();

    // Warm sunlit dirt path ribbon
    ctx.fillStyle = 'rgba(232, 198, 142, 0.34)';
    ctx.beginPath();
    ctx.ellipse(width * 0.5, horizonPx + (height - horizonPx) * 0.54, width * 0.58, height * 0.065, 0, 0, Math.PI * 2);
    ctx.fill();

    // Wind-phase swaying wheat stalks & wildflower meadow
    const windMul = world.windStrength;
    for (let i = -8; i < 34; i++) {
      const gx = (i / 26) * width + ((i * 19) % 17);
      const gy = horizonPx + 22 + ((Math.abs(i) * 37) % Math.max(30, Math.round((height - horizonPx) * 0.82)));
      const sway = Math.sin(localSec * 3.1 + i * 0.55) * 8 * windMul;
      ctx.strokeStyle = i % 2 === 0 ? '#D8A648' : '#7C6838';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(gx, gy + 16);
      ctx.quadraticCurveTo(gx + sway * 0.5, gy + 6, gx + sway, gy);
      ctx.stroke();

      ctx.fillStyle = i % 4 === 0 ? '#FFF2C2' : i % 4 === 1 ? '#F28B66' : '#E8B856';
      ctx.beginPath();
      ctx.ellipse(gx + sway, gy, 3.8, 2.2, 0.35, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (world.setId === 'moonlit-forest') {
    const isDayForest = world.timeOfDay === 'day';
    const floor = ctx.createLinearGradient(0, horizonPx, 0, height + extY * 0.3);
    if (isDayForest) {
      floor.addColorStop(0, '#2F5C48');
      floor.addColorStop(0.6, '#234638');
      floor.addColorStop(1, '#162E24');
    } else {
      floor.addColorStop(0, '#162A34');
      floor.addColorStop(0.6, '#102028');
      floor.addColorStop(1, '#0A141A');
    }
    ctx.fillStyle = floor;
    ctx.fillRect(-extX, horizonPx - 4, width + extX * 2, height - horizonPx + extY + 8);

    // Mossy woodland trail
    ctx.fillStyle = isDayForest ? 'rgba(92, 132, 88, 0.38)' : 'rgba(38, 72, 76, 0.38)';
    ctx.beginPath();
    ctx.ellipse(width * 0.5, horizonPx + (height - horizonPx) * 0.54, width * 0.52, height * 0.07, 0, 0, Math.PI * 2);
    ctx.fill();

    // Woodland fern fronds & glowing bioluminescent mushroom clusters
    for (let f = -3; f <= 11; f++) {
      const fx = f * (width * 0.11) + 28;
      const fy = horizonPx + 24 + ((Math.abs(f) * 43) % Math.max(24, Math.round((height - horizonPx) * 0.65)));
      ctx.strokeStyle = '#234B46';
      ctx.lineWidth = 2.2;
      for (const dir of [-1, 1]) {
        ctx.beginPath();
        ctx.moveTo(fx, fy + 10);
        ctx.quadraticCurveTo(fx + dir * 12, fy - 4, fx + dir * 22, fy + 2);
        ctx.stroke();
      }
      if (Math.abs(f) % 2 === 0) {
        const mx = fx + 10;
        const my = fy + 8;
        const mg = ctx.createRadialGradient(mx, my - 3, 1, mx, my - 3, 16);
        mg.addColorStop(0, 'rgba(126, 244, 232, 0.65)');
        mg.addColorStop(1, 'rgba(126, 244, 232, 0)');
        ctx.fillStyle = mg;
        ctx.beginPath();
        ctx.arc(mx, my - 3, 16, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = '#B8E8E2';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(mx, my + 5);
        ctx.lineTo(mx, my - 2);
        ctx.stroke();
        ctx.fillStyle = '#6CF0DE';
        ctx.beginPath();
        ctx.arc(mx, my - 2, 5.5, Math.PI, 0);
        ctx.fill();
      }
    }
  } else if (world.setId === 'cosmic-nebula') {
    const floor = ctx.createLinearGradient(0, horizonPx - 8, 0, height + extY * 0.3);
    floor.addColorStop(0, '#232856');
    floor.addColorStop(0.55, '#171A3C');
    floor.addColorStop(1, '#0D0F26');
    ctx.fillStyle = floor;
    ctx.fillRect(-extX, horizonPx - 6, width + extX * 2, height - horizonPx + extY + 10);

    // Glowing crater rings & stardust mineral seams
    for (let c = -2; c <= 7; c++) {
      const cx = c * (width * 0.17) + 60;
      const cy = horizonPx + 30 + ((Math.abs(c) * 39) % Math.max(24, Math.round((height - horizonPx) * 0.62)));
      const rx = 24 + (Math.abs(c) % 3) * 12;
      ctx.fillStyle = 'rgba(12, 14, 34, 0.55)';
      ctx.strokeStyle = 'rgba(130, 218, 255, 0.24)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, rx * 0.26, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  } else if (world.setId === 'concert-stage') {
    const stageGrad = ctx.createLinearGradient(0, horizonPx, 0, height + extY * 0.3);
    stageGrad.addColorStop(0, '#3A224A');
    stageGrad.addColorStop(0.5, '#241432');
    stageGrad.addColorStop(1, '#120A1C');
    ctx.fillStyle = stageGrad;
    ctx.fillRect(-extX, horizonPx - 2, width + extX * 2, height - horizonPx + extY + 6);

    // Perspective polished hardwood stage planks
    ctx.strokeStyle = 'rgba(255, 216, 172, 0.10)';
    ctx.lineWidth = 1.3;
    for (let pl = -8; pl <= 8; pl++) {
      ctx.beginPath();
      ctx.moveTo(width * 0.5 + pl * (width * 0.055), horizonPx);
      ctx.lineTo(width * 0.5 + pl * (width * 0.15), height + extY * 0.35);
      ctx.stroke();
    }

    // Warm center-stage spotlight floor pool + brass footlights
    const spot = ctx.createRadialGradient(width * 0.5, horizonPx + (height - horizonPx) * 0.48, 12, width * 0.5, horizonPx + (height - horizonPx) * 0.48, width * 0.24);
    spot.addColorStop(0, 'rgba(255, 224, 142, 0.30)');
    spot.addColorStop(1, 'rgba(255, 224, 142, 0)');
    ctx.fillStyle = spot;
    ctx.beginPath();
    ctx.ellipse(width * 0.5, horizonPx + (height - horizonPx) * 0.48, width * 0.24, height * 0.065, 0, 0, Math.PI * 2);
    ctx.fill();
  } else if (world.setId === 'canyon-chase') {
    const floor = ctx.createLinearGradient(0, horizonPx, 0, height + extY * 0.3);
    floor.addColorStop(0, '#B2623E');
    floor.addColorStop(0.55, '#86422A');
    floor.addColorStop(1, '#4E2419');
    ctx.fillStyle = floor;
    ctx.fillRect(-extX, horizonPx - 4, width + extX * 2, height - horizonPx + extY + 8);

    // Sun-baked dusty canyon trail + scattered sandstone pebbles
    ctx.fillStyle = 'rgba(238, 182, 126, 0.28)';
    ctx.beginPath();
    ctx.ellipse(width * 0.5, horizonPx + (height - horizonPx) * 0.52, width * 0.62, height * 0.075, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#3E1B14';
    for (let p = -4; p <= 14; p++) {
      const px = p * (width * 0.085) + 20;
      const py = horizonPx + 26 + ((Math.abs(p) * 31) % Math.max(24, Math.round((height - horizonPx) * 0.68)));
      ctx.beginPath();
      ctx.ellipse(px, py, 6 + (Math.abs(p) % 3) * 3, 2.8, 0.1, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    // Fallback stroke accent reference keeps dna lint-clean
    void dna;
  }

  ctx.restore();
}

/**
 * Renders Layer `Z5` (`1.38x` Foreground Framing Occluders IN FRONT of Z4 Actors).
 * All edge architectural columns/eaves extend outward to `±width * 0.65` so camera tilt
 * NEVER exposes a detached black wedge inside the viewport!
 */
function drawWorldForegroundLayerZ5(
  ctx: CanvasRenderingContext2D,
  world: FilmWorldConfig,
  width: number,
  height: number,
  localSec: number,
  camZoom = 1,
  p5Ox = 0
) {
  const outerW = width * 0.65;
  const outerH = height * 0.45;
  // Fade foreground edge framing smoothly on tight medium/closeup lenses so nothing blocks the actor!
  const zoomFade = Math.max(0, Math.min(1, 1.48 - camZoom * 0.8));
  if (zoomFade <= 0.02) return;
  ctx.save();
  ctx.globalAlpha *= zoomFade;

  // Keep edge framing anchored outside the active center stage even when camera pans left/right
  const safeLeftX = Math.min(18, -p5Ox + 18);
  const safeRightX = Math.max(width - 18, width - p5Ox - 18);

  if (world.setId === 'rainy-alley') {
    ctx.fillStyle = 'rgba(9, 12, 19, 0.86)';
    // Slim outer-anchored corner trim (never crosses over central actor!)
    ctx.fillRect(safeLeftX - outerW, -outerH, outerW, height + outerH * 2);
    // Top-left overhanging cornice eave
    ctx.beginPath();
    ctx.moveTo(safeLeftX - outerW, -outerH);
    ctx.lineTo(safeLeftX + width * 0.11, -outerH);
    ctx.lineTo(safeLeftX + width * 0.11, 12);
    ctx.quadraticCurveTo(safeLeftX + width * 0.05, 26, safeLeftX, 34);
    ctx.lineTo(safeLeftX - outerW, 34);
    ctx.closePath();
    ctx.fill();

    // Right low stone bollard outside stage right
    ctx.fillRect(safeRightX, height * 0.80, outerW, height * 0.20 + outerH);
  } else if (world.setId === 'golden-hill') {
    // Warm soft-focus foreground swaying wheat ear silhouettes
    const sway = Math.sin(localSec * 2.9) * 14 * world.windStrength;
    ctx.strokeStyle = 'rgba(58, 36, 20, 0.72)';
    ctx.fillStyle = 'rgba(72, 44, 24, 0.72)';
    ctx.lineCap = 'round';
    for (let i = 0; i < 8; i++) {
      const gx = i < 4 ? i * (width * 0.055) + 12 : width - (i - 4) * (width * 0.055) - 18;
      const stalkTopX = gx + sway;
      const stalkTopY = height - height * (0.12 + (i % 3) * 0.035);
      ctx.lineWidth = 4.5;
      ctx.beginPath();
      ctx.moveTo(gx, height + outerH * 0.3);
      ctx.quadraticCurveTo(gx + sway * 0.5, height - height * 0.06, stalkTopX, stalkTopY);
      ctx.stroke();
      ctx.beginPath();
      ctx.ellipse(stalkTopX, stalkTopY - 6, 6, 14, sway * 0.015, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (world.setId === 'moonlit-forest' || world.setId === 'forest') {
    // Outer-extended overhanging forest branch canopy frame + sprite-stamped depth-bokeh fireflies
    ctx.fillStyle = 'rgba(6, 12, 18, 0.90)';
    ctx.beginPath();
    ctx.moveTo(-outerW, -outerH);
    ctx.lineTo(width * 0.26, -outerH);
    ctx.lineTo(width * 0.26, -6);
    ctx.quadraticCurveTo(width * 0.14, height * 0.11, -outerW, height * 0.14);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(width + outerW, height + outerH);
    ctx.lineTo(width * 0.76, height + outerH);
    ctx.quadraticCurveTo(width * 0.84, height * 0.84, width + outerW, height * 0.80);
    ctx.closePath();
    ctx.fill();

    const prevAlpha = ctx.globalAlpha;
    for (let f = 0; f < 5; f++) {
      const fx = width * (0.12 + f * 0.2) + Math.sin(localSec * 1.1 + f * 2) * 26;
      const fy = height * (0.26 + (f % 2) * 0.46) + Math.cos(localSec * 0.9 + f) * 18;
      const pulse = 0.35 + 0.65 * Math.abs(Math.sin(localSec * 2.4 + f * 1.4));
      ctx.globalAlpha = prevAlpha * pulse * 0.24;
      ctx.fillStyle = '#FFD65C';
      ctx.beginPath();
      ctx.arc(fx, fy, 16, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = prevAlpha * pulse * 0.62;
      ctx.fillStyle = '#FFF4A8';
      ctx.beginPath();
      ctx.arc(fx, fy, 6.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = prevAlpha;
  } else if (world.setId === 'cosmic-nebula') {
    // Drifting foreground asteroid shards & glowing stardust motes
    for (let a = 0; a < 5; a++) {
      const ax = width * (0.08 + a * 0.21) + Math.sin(localSec * 0.8 + a * 1.7) * 22;
      const ay = height * (a % 2 === 0 ? 0.14 : 0.86) + Math.cos(localSec * 1.1 + a) * 14;
      ctx.save();
      ctx.translate(ax, ay);
      ctx.rotate(localSec * 0.5 + a);
      ctx.fillStyle = 'rgba(22, 20, 48, 0.84)';
      ctx.strokeStyle = 'rgba(132, 224, 255, 0.38)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(-12, -5);
      ctx.lineTo(4, -11);
      ctx.lineTo(13, 2);
      ctx.lineTo(-3, 10);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  } else if (world.setId === 'concert-stage') {
    // Foreground cheering audience silhouettes at left/right lower corners + drifting confetti
    ctx.fillStyle = 'rgba(8, 4, 14, 0.88)';
    for (let p = 0; p < 8; p++) {
      const sx = p < 4 ? p * (width * 0.05) + 18 : width - (p - 4) * (width * 0.05) - 18;
      const bob = Math.abs(Math.sin(localSec * Math.PI * 2 + p * 0.8)) * 10;
      ctx.beginPath();
      ctx.arc(sx, height - 22 - bob, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(sx, height + 4 - bob * 0.5, 22, 24, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (world.setId === 'canyon-chase') {
    // Outer-extended foreground red-rock canyon wall frame
    ctx.fillStyle = 'rgba(26, 10, 12, 0.88)';
    ctx.beginPath();
    ctx.moveTo(-outerW, -outerH);
    ctx.lineTo(18, -outerH);
    ctx.quadraticCurveTo(32, height * 0.45, 14, height + outerH);
    ctx.lineTo(-outerW, height + outerH);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();
}

function drawWeatherParticles(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  weather: WeatherKind,
  intensity: number,
  wind: number,
  timeSec: number,
  layer: 'mid' | 'front',
  accentColor: string
) {
  if (weather === 'none' || intensity <= 0.02) return;
  const count = Math.round((layer === 'front' ? 28 : 44) * intensity);
  ctx.save();
  if (weather === 'rain') {
    const xf = typeof ctx.getTransform === 'function' ? ctx.getTransform() : null;
    if (xf && Math.abs(xf.b) < 1e-4 && Math.abs(xf.c) < 1e-4 && xf.a > 1.15) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
    ctx.strokeStyle = layer === 'front' ? 'rgba(218, 232, 252, 0.44)' : 'rgba(186, 206, 235, 0.25)';
    ctx.lineWidth = 1;
    const speed = layer === 'front' ? 820 : 560;
    const len = layer === 'front' ? 28 : 18;
    const slant = wind * 14;
    ctx.beginPath();
    for (let i = 0; i < count; i++) {
      const seed = i * 97.3 + (layer === 'front' ? 13 : 0);
      const x = (((seed * 41.7 + timeSec * slant * 22) % (w + 120) + (w + 120)) % (w + 120)) - 60;
      const y = ((seed * 23.9 + timeSec * speed) % (h + 80)) - 40;
      ctx.moveTo(x, y);
      ctx.lineTo(x + slant, y + len);
    }
    ctx.stroke();

    if (layer === 'front') {
      const rippleCount = Math.max(4, Math.round(8 * intensity));
      ctx.strokeStyle = 'rgba(214, 232, 255, 0.22)';
      ctx.beginPath();
      for (let i = 0; i < rippleCount; i++) {
        const phase = (timeSec * 1.65 + i * 0.37) % 1;
        const rx = ((i * 197.3 + Math.floor(timeSec * 1.65 + i * 0.37) * 73.1) % (w * 0.92)) + w * 0.04;
        const ry = h * (0.68 + ((i * 53.7) % 24) / 100);
        const radX = 5 + phase * 20;
        const radY = 1.6 + phase * 4.8;
        ctx.moveTo(rx + radX, ry);
        ctx.ellipse(rx, ry, radX, radY, 0, 0, Math.PI * 2);
      }
      ctx.stroke();
    }
  } else if (weather === 'wind-leaves') {
    for (let i = 0; i < Math.max(6, Math.round(count * 0.45)); i++) {
      const seed = i * 73.1 + (layer === 'front' ? 5 : 0);
      const speedX = (wind >= 0 ? 1 : -1) * (layer === 'front' ? 175 : 105);
      const x = ((seed * 53 + timeSec * speedX) % (w + 100) + (w + 100)) % (w + 100) - 50;
      const y = ((seed * 31 + Math.sin(timeSec * 2.2 + i) * 42 + timeSec * 28) % h);
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(timeSec * 2.4 + i);
      ctx.fillStyle = i % 2 === 0 ? accentColor : '#D99B26';
      ctx.globalAlpha = layer === 'front' ? 0.85 : 0.55;
      ctx.beginPath();
      ctx.ellipse(0, 0, layer === 'front' ? 8 : 5, layer === 'front' ? 3.2 : 2, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  } else if (weather === 'fireflies') {
    const prevAlpha = ctx.globalAlpha;
    const flyCount = Math.max(8, Math.round(count * 0.55));
    for (let i = 0; i < flyCount; i++) {
      const seed = i * 61.7 + (layer === 'front' ? 19 : 0);
      const x = ((seed * 39 + Math.sin(timeSec * 0.9 + i) * 36) % w + w) % w;
      const y = h * 0.25 + ((seed * 27 + Math.cos(timeSec * 1.1 + i) * 28) % (h * 0.65));
      const pulse = 0.35 + 0.65 * Math.abs(Math.sin(timeSec * 2.6 + i * 1.3));
      const baseR = (layer === 'front' ? 7 : 4.5) * pulse;
      ctx.globalAlpha = prevAlpha * pulse * 0.28;
      ctx.fillStyle = '#F5C642';
      ctx.beginPath();
      ctx.arc(x, y, baseR * 2.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = prevAlpha * pulse * 0.92;
      ctx.fillStyle = '#FFF6B8';
      ctx.beginPath();
      ctx.arc(x, y, Math.max(1.6, baseR * 0.62), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = prevAlpha;
  } else if (weather === 'snow') {
    ctx.fillStyle = layer === 'front' ? 'rgba(255, 253, 248, 0.82)' : 'rgba(232, 240, 252, 0.45)';
    for (let i = 0; i < count; i++) {
      const seed = i * 83.7 + (layer === 'front' ? 11 : 0);
      const x = ((seed * 47 + Math.sin(timeSec * 1.4 + i) * 22 + timeSec * wind * 40) % w + w) % w;
      const y = (seed * 29 + timeSec * (layer === 'front' ? 95 : 58)) % h;
      ctx.beginPath();
      ctx.arc(x, y, layer === 'front' ? 3.2 : 1.9, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

export interface PracticalSceneLight3D {
  x: number;
  y: number;
  color: string;
  radius: number;
  intensity: number; // normalized 0..1
  kind: 'lantern' | 'glowing-letter' | 'lightning' | 'world';
  rgb: [number, number, number]; // normalized 0..1
}

export interface RenderActor3DFrameParams {
  width: number;
  height: number;
  cam: FilmCameraState;
  pose: CharacterPose25D;
  shot: FilmShot;
  world: FilmWorldConfig;
  localSec: number;
  lightningFlash: number;
  practicalLights: PracticalSceneLight3D[];
  footScreen: { x: number; y: number };
  actorHeightPx: number;
  advanceRuntime: boolean;
}

export interface Render25DFrameOptions {
  actorSource: HTMLCanvasElement | ImageBitmap;
  extraActorSources?: Map<string, HTMLCanvasElement | ImageBitmap>;
  actorMasterCaches?: Map<string, MasterRigRuntimeCache>;
  decomposedPartBitmaps?: Map<string, ImageBitmap>;
  customBgSource?: ImageBitmap | null;
  bgPlaneBitmaps?: Map<string, ImageBitmap>;
  liveOverride?: LivePerformanceOverride | null;
  showDirectorGizmos?: boolean;
  showLetterbox?: boolean;
  cinemaLookOverride?: CinemaLookId;
  gazeLabel?: string;
  forceCpuRaster?: boolean;
  preferGpuSkinning?: boolean;
  gpuGraphActive?: boolean;
  webglSceneGraph?: SceneGraphPassResources | null;
  gl?: WebGL2RenderingContext | null;
  stylizationMode?: number;
  dtSec?: number;
  prevShotEndPoseByActor?: Record<string, ArticulatedPoseSnapshot> | null;
  sceneBoundaryState?: SceneBoundaryState | null;
  styleDnaWorldMode?: StyleDnaWorldMode;
  vramGovernor?: WorldVramGovernor;
  suppress25dActor?: boolean;
  /** Optional pre-rendered offscreen WebGL2 3D actor canvas (PMA, W x H) */
  actor3dCanvas?: HTMLCanvasElement | null;
  /** Optional dynamic offscreen 3D actor render callback invoked inside Z4 compositing */
  renderActor3dFrame?: (params: RenderActor3DFrameParams) => HTMLCanvasElement | null;
  /** Cached outgoing shot 3D actor frame used during 0.45 s shot transitions (`S3-02`) */
  prevTransitionActorCanvas?: HTMLCanvasElement | null;
  /** Marks the outgoing shot pass of a transition so the live 3D runtime advances strictly once/frame */
  isTransitionPrevPass?: boolean;
}

/** Returns backward-compatible normalized cast list (1..6 actors, lead actor always index 0). */
export function getGraphActors(graph: FilmProjectGraph): FilmActor[] {
  if (graph.actors && graph.actors.length > 0) {
    const rest = graph.actors.filter((a) => a.id !== graph.actor.id).slice(0, 5);
    return [graph.actor, ...rest];
  }
  return [graph.actor];
}

/** Pure back-to-front painter's depth sorter by normalized groundY (distant actors render first!). */
export function sortActorsByGroundDepth<T extends { groundY: number }>(items: T[]): T[] {
  return [...items].sort((a, b) => a.groundY - b.groundY);
}

/**
 * Extracts deterministic shot/scene boundary continuity state at `localSec`
 * (Upgrade 2: cross-shot pose momentum, prop hand/world continuity, and depth tie-breaks).
 */
export function extractSceneBoundaryState(
  graph: FilmProjectGraph,
  shot: FilmShot,
  localSec: number,
  horizonY: number,
  sceneIdx: number
): SceneBoundaryState {
  const rawWorld: FilmWorldConfig = shot.worldOverride
    ? { ...graph.world, ...shot.worldOverride }
    : graph.world;
  const effSetId = resolveEffectiveWorldSetId(rawWorld);
  const world: FilmWorldConfig =
    rawWorld.setId === 'forest' ||
    rawWorld.setId === 'cozy-living-room' ||
    rawWorld.setId === 'school-hallway'
      ? { ...rawWorld, setId: effSetId }
      : rawWorld;
  const cast = getGraphActors(graph);
  const prevShotEndPoseByActor: Record<string, ArticulatedPoseSnapshot> = {};
  const capsuleStates: ActorCapsuleState[] = [];
  const activeProps = new Set<CatalogPropId>();

  if (shot.prop && shot.prop !== 'none') {
    activeProps.add(shot.prop as CatalogPropId);
  }
  for (const ev of shot.beatEvents ?? []) {
    if (ev.propSpec?.propId && ev.propSpec.propId !== 'none') {
      activeProps.add(ev.propSpec.propId);
    }
  }

  for (let idx = 0; idx < cast.length; idx++) {
    const act = cast[idx];
    const isLead = act.id === graph.actor.id;
    const tr = shot.actorTracks?.[act.id];
    const fallbackX = Math.min(0.86, 0.24 + idx * 0.17);
    const fallbackY = Math.min(0.88, 0.77 + (idx % 3) * 0.035);
    const actShot: FilmShot = isLead
      ? shot
      : {
          ...shot,
          action: tr?.action ?? 'idle-breathe',
          universalAction: tr?.universalAction,
          emotion: tr?.emotion ?? 'neutral',
          prop: tr?.prop ?? 'none',
          dialogue: tr?.dialogue ?? '',
          voiceTrack: null,
          mocapTrack: null,
          motionPath:
            tr?.motionPath && tr.motionPath.length > 0
              ? tr.motionPath
              : [
                  { x: fallbackX, y: fallbackY },
                  { x: fallbackX, y: fallbackY },
                ],
          viewYawDeg: tr?.viewYawDeg ?? (idx % 2 === 1 ? -45 : 45),
        };
    if (actShot.prop && actShot.prop !== 'none') {
      activeProps.add(actShot.prop as CatalogPropId);
    }
    if (tr?.propId && tr.propId !== 'none') {
      activeProps.add(tr.propId);
    }
    const pose = evaluateCharacterPose25D(actShot, localSec, horizonY);
    const tNorm = Math.max(0, Math.min(1, localSec / Math.max(0.5, actShot.durationSec)));
    const mpVel = sampleMotionPath(
      actShot.motionPath,
      tNorm,
      actShot.motionPathProfile ?? 'easeInOut'
    );
    const yawRad = ((tr?.viewYawDeg ?? actShot.viewYawDeg ?? 0) * Math.PI) / 180;
    prevShotEndPoseByActor[act.id] = {
      groundX: pose.groundX,
      groundY: pose.groundY,
      facing: pose.facing,
      hipLiftY: pose.verticalLiftNorm,
      squashY: pose.squashY,
      squashX: pose.squashX,
      torsoLeanRad: pose.bodyLeanRad,
      chestCounterRad: pose.chestCounterRad ?? 0,
      headTiltRad: pose.headTiltRad,
      headTurnX: Math.max(-1, Math.min(1, pose.headYawRad / 0.55)),
      leftArmAngle: pose.leftArmSwing,
      rightArmAngle: pose.rightArmSwing,
      leftLegStride: pose.leftLegPhase,
      rightLegStride: pose.rightLegPhase,
      leftFootLift: pose.leftFootLift,
      rightFootLift: pose.rightFootLift,
      viewYawRad: yawRad,
    };
    const actScale = act.scale ?? 1;
    const headY = Math.max(0.05, pose.groundY - 0.38 * pose.depthScale * actScale);
    capsuleStates.push({
      actorId: act.id,
      groundX: pose.groundX,
      groundY: pose.groundY,
      vx: mpVel.vx,
      vy: mpVel.vy,
      scale: actScale,
      facing: pose.facing,
      viewYawRad: yawRad,
      headWorldPos: { x: pose.groundX, y: headY },
    });
  }

  const terrain = buildTerrainField25D(world);
  const propContinuity: Record<string, ExtendedPropContinuitySnapshot> = {};
  const propPrimitives: PropDrawPrimitive[] = [];
  for (const propId of activeProps) {
    const propRes = evaluatePropWorldState({
      propId,
      events: shot.beatEvents ?? [],
      tSec: localSec,
      terrain,
      world,
    });
    if (propRes.boundarySnapshot) {
      propContinuity[propId] = propRes.boundarySnapshot;
    }
    if (propRes.drawPrimitive) {
      propPrimitives.push(propRes.drawPrimitive);
    }
  }

  const colliderSlices = (shot.sceneColliders ?? []).flatMap((col) => {
    const lead = capsuleStates[0];
    if (!lead) return [];
    const colOut = evaluateSceneColliderInteraction(col, lead.actorId, {
      groundX: lead.groundX,
      groundY: lead.groundY,
      facing: lead.facing,
      stance: shot.actorTracks?.[lead.actorId]?.stance,
      stageW: 1280,
      stageH: 720,
      actorW: 320,
      actorH: 480,
    });
    return colOut.depthSlices ?? [];
  });

  const buckets = buildGlobalDepthBuckets(capsuleStates, propPrimitives, colliderSlices);
  const sortedBuckets = sortDepthBucketsGlobal(buckets);
  return {
    sceneIdx,
    sceneSeed: shot.seed ?? sceneIdx,
    prevShotEndPoseByActor,
    propContinuity,
    depthOrderTieBreak: sortedBuckets.map((b) => b.bucketKey),
  };
}

/** Maps any V4 26-action UniversalActionId cleanly to the closest FilmActionId locomotion curve. */
export function mapUniversalActionToLegacyFilmAction(ua: string): FilmActionId {
  switch (ua) {
    case 'sprint':
    case 'gallop':
    case 'roll-drive':
      return 'run';
    case 'pounce-leap':
    case 'startle-jump':
    case 'laugh-joy':
      return 'jump-joy';
    case 'wave-greet':
    case 'hand-over-prop':
      return 'wave';
    case 'sit-rest':
    case 'pickup-prop':
    case 'sleep-breathe':
    case 'fall-comedic':
      return 'kneel-pickup';
    case 'roar-angry':
      return 'surprise';
    case 'talk-expressive':
    case 'listen-nod':
      return 'talk-hero';
    case 'sneak-tiptoe':
    case 'cry-sad':
      return 'walk-tired';
    case 'idle-breathe':
    case 'turn-around-360':
      return 'idle-breathe';
    default:
      return 'walk-hero';
  }
}

function mapScreenplaySceneToWorldSet(sceneRaw: string): {
  setId: WorldSetId;
  weather: WeatherKind;
  horizonY: number;
  lightAngleDeg: number;
  windStrength: number;
} {
  const s = (sceneRaw || 'meadow').toLowerCase();
  const setId: WorldSetId =
    s === 'space' || s === 'cosmic' || s === 'cosmic-nebula'
      ? 'cosmic-nebula'
      : s === 'concert' || s === 'stage' || s === 'concert-stage'
        ? 'concert-stage'
        : s === 'escape' || s === 'chase' || s === 'canyon' || s === 'canyon-chase'
          ? 'canyon-chase'
          : s === 'night-city' || s === 'rainy' || s === 'rainy-alley'
            ? 'rainy-alley'
            : s === 'forest' || s === 'moonlit-forest'
              ? 'moonlit-forest'
              : 'golden-hill';

  const weather: WeatherKind =
    setId === 'rainy-alley'
      ? 'rain'
      : setId === 'moonlit-forest'
        ? 'fireflies'
        : setId === 'golden-hill' || setId === 'canyon-chase'
          ? 'wind-leaves'
          : 'none';

  return {
    setId,
    weather,
    horizonY:
      setId === 'golden-hill'
        ? 0.56
        : setId === 'cosmic-nebula'
          ? 0.62
          : setId === 'concert-stage' || setId === 'canyon-chase'
            ? 0.6
            : 0.58,
    lightAngleDeg: setId === 'golden-hill' || setId === 'canyon-chase' ? -35 : 22,
    windStrength:
      setId === 'golden-hill'
        ? 0.55
        : setId === 'canyon-chase'
          ? -0.72
          : setId === 'cosmic-nebula'
            ? -0.18
            : -0.32,
  };
}

/** Converts a live Cloudflare Llama 3.3 70B / BYOK directed screenplay into a multi-actor FilmProjectGraph! */
export function applyDirectedScreenplayToFilmGraph(
  screenplay: { title: string; shots: DirectedShotPlan[] },
  baseGraph: FilmProjectGraph
): FilmProjectGraph {
  const cast = getGraphActors(baseGraph);
  const lead = cast[0];
  const { setId: mappedSet, weather: mappedWeather } = mapScreenplaySceneToWorldSet(
    screenplay.shots[0]?.scene || 'meadow'
  );

  const shots: FilmShot[] = screenplay.shots.slice(0, 8).map((s, idx) => {
    const leadTrack = s.actorTracks[lead.id] ?? Object.values(s.actorTracks)[0];
    const leadUa = (leadTrack?.action || 'walk-natural') as UniversalActionId;
    const leadAction = mapUniversalActionToLegacyFilmAction(leadUa);
    const emoMap = (e: string | undefined): FilmEmotionId => {
      if (e === 'happy' || e === 'excited') return 'happy';
      if (e === 'surprised') return 'surprised';
      if (e === 'angry') return 'angry';
      if (e === 'sad' || e === 'tired') return 'tired';
      return 'neutral';
    };
    const framing: ShotFraming =
      s.camera === 'closeup' || s.camera === 'medium' || s.camera === 'low-angle' ? s.camera : 'wide';

    const actorTracks: Record<string, ShotActorTrack> = {};
    for (let ai = 0; ai < cast.length; ai++) {
      const act = cast[ai];
      const tr = s.actorTracks[act.id];
      const sx = tr ? tr.startX : Math.min(0.84, 0.24 + ai * 0.16);
      const ex = tr ? tr.endX : Math.min(0.88, sx + (ai % 2 === 0 ? 0.12 : -0.08));
      const gy = tr ? tr.groundY : Math.min(0.88, 0.78 + (ai % 3) * 0.03);
      const ua = (tr?.action || UNIVERSAL_CREATURE_CATALOG[act.creatureClass ?? 'humanoid'].defaultAction) as UniversalActionId;
      actorTracks[act.id] = {
        actorId: act.id,
        action: mapUniversalActionToLegacyFilmAction(ua),
        universalAction: ua,
        emotion: emoMap(tr?.emotion),
        motionPath: [
          { x: sx, y: gy },
          { x: ex, y: gy },
        ],
        viewYawDeg: tr?.viewYawDeg ?? 0,
        lookAtActorId: tr?.lookAtActorId ?? null,
        dialogue: tr?.dialogue || '',
      };
    }

    const leadEntry = actorTracks[lead.id];
    const spoken =
      leadEntry?.dialogue ||
      Object.values(actorTracks).find((tr) => tr.dialogue)?.dialogue ||
      s.narration ||
      '';

    const shotWorld = !baseGraph.world.customBgBlobKey && s.scene
      ? mapScreenplaySceneToWorldSet(s.scene)
      : null;
    const worldOverride: Partial<FilmWorldConfig> | undefined =
      shotWorld && shotWorld.setId !== mappedSet
        ? {
            setId: shotWorld.setId,
            weather: shotWorld.weather,
            weatherIntensity: shotWorld.weather === 'none' ? 0 : 0.68,
            horizonY: shotWorld.horizonY,
            lightAngleDeg: shotWorld.lightAngleDeg,
            windStrength: shotWorld.windStrength,
          }
        : undefined;

    return {
      id: makeId('shot'),
      title: s.title || `Plan ${idx + 1}`,
      durationSec: Math.max(1.8, Math.min(7.5, s.durationSec || 3.2)),
      framing,
      timingMode: 'hybrid-12-24',
      action: leadAction,
      universalAction: leadUa,
      emotion: leadEntry?.emotion ?? 'neutral',
      prop: 'none',
      headAngleX: Math.max(-35, Math.min(35, Math.round((leadEntry?.viewYawDeg ?? 0) * 0.35))),
      viewYawDeg: leadEntry?.viewYawDeg ?? 0,
      motionPath: leadEntry?.motionPath ?? [
        { x: 0.28, y: 0.8 },
        { x: 0.62, y: 0.8 },
      ],
      lookAt: null,
      dialogue: spoken,
      actorTracks,
      lightningAtSec: null,
      ...(worldOverride ? { worldOverride } : {}),
      camera: {
        fromX: framing === 'closeup' ? 0.02 : -0.06,
        fromY: framing === 'closeup' ? 0.14 : 0,
        fromZoom: framing === 'closeup' ? 2.32 : framing === 'medium' ? 1.32 : 1.0,
        toX: framing === 'closeup' ? 0.04 : 0.06,
        toY: framing === 'closeup' ? 0.17 : 0,
        toZoom: framing === 'closeup' ? 2.62 : framing === 'medium' ? 1.48 : 1.08,
        tiltDeg: framing === 'low-angle' ? -4 : 0,
        dofStrength: framing === 'closeup' ? 0.65 : 0.22,
        handheld: 0.22,
      },
      transition: s.transition === 'dissolve' ? 'dissolve' : 'cut',
    };
  });

  return {
    ...baseGraph,
    actor: lead,
    actors: cast,
    world: {
      ...baseGraph.world,
      setId: baseGraph.world.customBgBlobKey ? baseGraph.world.setId : mappedSet,
      weather: baseGraph.world.customBgBlobKey ? baseGraph.world.weather : mappedWeather,
    },
    shots: shots.length > 0 ? shots : baseGraph.shots,
  };
}

export interface Render25DFrameTelemetry {
  pose: CharacterPose25D;
  lightningFlash: number;
  speaking: boolean;
  gpuGraphActive?: boolean;
  useHalo?: boolean;
  bokehSkipped?: boolean;
  gpuActorDraws?: PreparedGpuActorDraw[];
  sceneOptics?: SceneOpticsMatrices;
  styleDnaWorldMode?: StyleDnaWorldMode;
  worldVramUsedBytes?: number;
  worldVramBudgetBytes?: number;
  vfxActiveParticles?: number;
  vfxParticleCap?: number;
}

export interface FilmCameraState {
  camX: number;
  camY: number;
  camZoom: number;
  tiltRad: number;
  dofStrength: number;
  shakeX?: number;
  shakeY?: number;
  shakeNormX?: number;
  shakeNormY?: number;
}

const ACTOR_PARALLAX_FACTOR = 0.96;

/**
 * Cinema Lens Framing & Smart Hero-Tracking Camera Solver:
 * - Aligns `closeup` head center to the upper-thirds line (`desiredHeadScreenY = 0.34`) at 2.32x..2.62x zoom
 *   so feet drop cleanly below bottom frame (`y > H`), while keeping moving runners at 1.72x well inside `(220, 1060)`!
 * - Adapts `actorNormH` & horizontal follow window automatically for `9:16` vertical and `1:1` square frames!
 */
export function computeFilmCameraState(
  graph: FilmProjectGraph,
  shot: FilmShot,
  pose: CharacterPose25D,
  localSec: number,
  width = 1280,
  height = 720
): FilmCameraState {
  const dur = Math.max(0.5, shot.durationSec);
  const t = Math.max(0, Math.min(1, localSec / dur));
  const camT = easeInOutCubic(t);

  const breathX = Math.sin(localSec * 1.7) * 0.004 * shot.camera.handheld;
  const breathY = Math.cos(localSec * 1.3) * 0.004 * shot.camera.handheld;
  let impactShakeX = 0;
  let impactShakeY = 0;
  if (shot.lightningAtSec !== null && Math.abs(localSec - shot.lightningAtSec) < 0.24) {
    const dtShake = localSec - shot.lightningAtSec;
    if (dtShake >= 0) {
      const decay = Math.exp(-dtShake * 16);
      impactShakeX = Math.sin(dtShake * 85) * 0.0065 * decay;
      impactShakeY = Math.cos(dtShake * 97) * 0.0055 * decay;
    }
  }
  const shakeNormX = breathX + impactShakeX;
  const shakeNormY = breathY + impactShakeY;

  const baseCamX = shot.camera.fromX + (shot.camera.toX - shot.camera.fromX) * camT;
  const baseCamY = shot.camera.fromY + (shot.camera.toY - shot.camera.fromY) * camT;
  const effFraming = resolveEffectiveShotFraming(shot);
  const shotSizeForcedCloseup =
    (shot.shotSize === 'close-up' || shot.shotSize === 'closeup') && shot.framing !== 'closeup';
  const interpZoom = shot.camera.fromZoom + (shot.camera.toZoom - shot.camera.fromZoom) * camT;
  const camZoom = Math.max(
    0.85,
    Math.min(3.0, shotSizeForcedCloseup ? Math.max(1.86, interpZoom) : interpZoom)
  );
  const tiltRad = (shot.camera.tiltDeg * Math.PI) / 180;

  const actorScale = Math.max(0.65, Math.min(1.5, graph.actor.scale ?? 1));
  const actorNormH = computeAspectBalancedActorNormH(width, height, pose.depthScale, actorScale);
  const headCenterY = pose.groundY - actorNormH * 0.68 - pose.verticalLiftNorm * 0.24;

  const isCloseup = effFraming === 'closeup' || camZoom >= 1.52;
  const isMedium = effFraming === 'medium' || (camZoom >= 1.2 && !isCloseup);
  const aspect = width / Math.max(1, height);
  const portraitBoost = aspect < 1 ? (1 - aspect) * 0.44 : 0;

  const followWeightX = Math.min(
    0.95,
    (isCloseup ? 0.90 : isMedium ? 0.58 : effFraming === 'low-angle' ? 0.46 : 0.16) + portraitBoost
  );
  const followWeightY = isCloseup ? 0.88 : followWeightX * 0.78;

  // Exact analytic camera offsets placing `pose.groundX` at horizontal center & `headCenterY` at `desiredHeadScreenY`
  const desiredHeadScreenY = isCloseup ? 0.34 : isMedium ? 0.41 : 0.44;
  const actorParallaxY = ACTOR_PARALLAX_FACTOR * 0.45;
  const targetCamX = (pose.groundX - 0.5) / ACTOR_PARALLAX_FACTOR;
  const targetCamY = (headCenterY - 0.5 - (desiredHeadScreenY - 0.5) / camZoom) / actorParallaxY;

  const rawCamX = baseCamX * (1 - followWeightX) + targetCamX * followWeightX + shakeNormX;
  const rawCamY = baseCamY * (1 - followWeightY) + targetCamY * followWeightY + shakeNormY;

  const maxPanX = Math.min(
    0.46,
    Math.max(0.14, (camZoom - 1) / (2 * camZoom) + 0.16 + (aspect < 1 ? 0.06 : 0))
  );
  const maxPanY = Math.min(0.48, Math.max(0.16, (camZoom - 1) / (2 * camZoom) + 0.22));

  return {
    camX: Math.max(-maxPanX, Math.min(maxPanX, rawCamX)),
    camY: Math.max(-maxPanY, Math.min(maxPanY, rawCamY)),
    camZoom,
    tiltRad,
    dofStrength: Math.max(
      0,
      Math.min(1, shotSizeForcedCloseup ? Math.max(0.72, shot.camera.dofStrength ?? 0) : shot.camera.dofStrength ?? 0)
    ),
    shakeX: shakeNormX * width,
    shakeY: shakeNormY * height,
    shakeNormX,
    shakeNormY,
  };
}

/** Projects a normalized actor-ground-plane world point (0..1, 0..1) into exact screen pixels. */
export function projectWorldToScreen(
  wx: number,
  wy: number,
  cam: FilmCameraState,
  width: number,
  height: number
): { x: number; y: number } {
  const pActor = computeParallaxOffset(cam.camX, cam.camY, ACTOR_PARALLAX_FACTOR, width, height);
  const px = wx * width + pActor.ox;
  const py = wy * height + pActor.oy;
  const dx = (px - width / 2) * cam.camZoom;
  const dy = (py - height / 2) * cam.camZoom;
  const cosT = Math.cos(cam.tiltRad);
  const sinT = Math.sin(cam.tiltRad);
  return {
    x: width / 2 + dx * cosT - dy * sinT,
    y: height / 2 + dx * sinT + dy * cosT,
  };
}

/** Exact inverse projection: maps screen pixels (e.g. pointer drag) back to normalized world coords (0..1). */
export function unprojectScreenToWorld(
  sx: number,
  sy: number,
  cam: FilmCameraState,
  width: number,
  height: number
): { x: number; y: number } {
  const pActor = computeParallaxOffset(cam.camX, cam.camY, ACTOR_PARALLAX_FACTOR, width, height);
  const rx = sx - width / 2;
  const ry = sy - height / 2;
  const cosT = Math.cos(-cam.tiltRad);
  const sinT = Math.sin(-cam.tiltRad);
  const invZ = 1 / Math.max(0.05, cam.camZoom);
  const ux = (rx * cosT - ry * sinT) * invZ + width / 2;
  const uy = (rx * sinT + ry * cosT) * invZ + height / 2;
  return {
    x: (ux - pActor.ox) / Math.max(1, width),
    y: (uy - pActor.oy) / Math.max(1, height),
  };
}

export interface SceneOpticsMatrices {
  viewProjMatrix: Float32Array;
  modelMatrix: Float32Array;
  groundHomographyInv: Float32Array;
  cameraParams: [number, number, number, number];
  dofParams: [number, number, number, number];
  groundY: number;
}

const _sceneOpticsUboScratch = new Float32Array(SCENE_OPTICS_BLOCK_FLOATS);

/**
 * Computes exact `P · V · M` and `u_groundHomographyInv` matrices for `SceneOpticsBlock (b2, 288 B)` (`K02`),
 * matching `projectWorldToScreen` / `unprojectScreenToWorld` 1:1 without mutating existing 2D projection paths.
 */
export function computeSceneOpticsMatrices(
  cam: FilmCameraState,
  world: Pick<FilmWorldConfig, 'horizonY'>,
  width: number,
  height: number,
  out?: Partial<SceneOpticsMatrices>
): SceneOpticsMatrices {
  const W = Math.max(1, Number.isFinite(width) ? width : 1280);
  const H = Math.max(1, Number.isFinite(height) ? height : 720);
  const Z = Math.max(0.05, Number.isFinite(cam.camZoom) ? cam.camZoom : 1);
  const tilt = Number.isFinite(cam.tiltRad) ? cam.tiltRad : 0;
  const c = Math.cos(tilt);
  const s = Math.sin(tilt);
  const pActor = computeParallaxOffset(
    Number.isFinite(cam.camX) ? cam.camX : 0,
    Number.isFinite(cam.camY) ? cam.camY : 0,
    ACTOR_PARALLAX_FACTOR,
    W,
    H
  );

  const viewProjMatrix =
    out?.viewProjMatrix && out.viewProjMatrix.length >= 16
      ? out.viewProjMatrix
      : new Float32Array(16);
  const modelMatrix =
    out?.modelMatrix && out.modelMatrix.length >= 16
      ? out.modelMatrix
      : new Float32Array(16);
  const groundHomographyInv =
    out?.groundHomographyInv && out.groundHomographyInv.length >= 16
      ? out.groundHomographyInv
      : new Float32Array(16);

  // Column-major M: actor-plane pixels (x, y, z) -> world stage pixels (x + ox, y + oy, z)
  modelMatrix.fill(0);
  modelMatrix[0] = 1;
  modelMatrix[5] = 1;
  modelMatrix[10] = 1;
  modelMatrix[12] = pActor.ox;
  modelMatrix[13] = pActor.oy;
  modelMatrix[15] = 1;

  // Column-major P * V: maps world stage pixels (px, py, z) -> WebGL NDC [-1, 1]
  viewProjMatrix.fill(0);
  viewProjMatrix[0] = (2 * Z * c) / W;
  viewProjMatrix[1] = (-2 * Z * s) / H;
  viewProjMatrix[4] = (-2 * Z * s) / W;
  viewProjMatrix[5] = (-2 * Z * c) / H;
  viewProjMatrix[10] = -0.5;
  viewProjMatrix[12] = Z * (-c + (s * H) / W);
  viewProjMatrix[13] = Z * ((s * W) / H + c);
  viewProjMatrix[14] = 0.5;
  viewProjMatrix[15] = 1;

  // Column-major H_gnd^-1: maps screen pixels (sx, sy, 0, 1) -> normalized ground coords (wx, wy, 0, 1)
  const invZ = 1 / Z;
  groundHomographyInv.fill(0);
  groundHomographyInv[0] = (c * invZ) / W;
  groundHomographyInv[1] = (-s * invZ) / H;
  groundHomographyInv[4] = (s * invZ) / W;
  groundHomographyInv[5] = (c * invZ) / H;
  groundHomographyInv[10] = 1;
  groundHomographyInv[12] = (W * 0.5 - pActor.ox - invZ * (c * W * 0.5 + s * H * 0.5)) / W;
  groundHomographyInv[13] = (H * 0.5 - pActor.oy - invZ * (-s * W * 0.5 + c * H * 0.5)) / H;
  groundHomographyInv[15] = 1;

  const groundY = Number.isFinite(world.horizonY) ? world.horizonY : 0.62;
  const dofStrength = Number.isFinite(cam.dofStrength) ? cam.dofStrength : 0;

  const cameraParams: [number, number, number, number] = out?.cameraParams
    ? ((out.cameraParams[0] = W / H),
      (out.cameraParams[1] = Z),
      (out.cameraParams[2] = tilt),
      (out.cameraParams[3] = 1),
      out.cameraParams)
    : [W / H, Z, tilt, 1];
  const dofParams: [number, number, number, number] = out?.dofParams
    ? ((out.dofParams[0] = dofStrength),
      (out.dofParams[1] = groundY),
      (out.dofParams[2] = dofStrength * 14),
      (out.dofParams[3] = 0.12),
      out.dofParams)
    : [dofStrength, groundY, dofStrength * 14, 0.12];

  return {
    viewProjMatrix,
    modelMatrix,
    groundHomographyInv,
    cameraParams,
    dofParams,
    groundY,
  };
}

// ============================================================================
// 6. 5 ENHANCED CINEMA LOOKS (Zero-getImageData 1/4-Res Halation, Cached LUT Vignette, CanvasPattern Grain)
// ============================================================================

let cachedPaperTileCanvas: HTMLCanvasElement | null = null;
let cachedBlueNoiseCanvas: HTMLCanvasElement | null = null;
const _grainPatternCache = new WeakMap<CanvasRenderingContext2D, CanvasPattern | null>();
const _paperPatternCache = new WeakMap<CanvasRenderingContext2D, CanvasPattern | null>();
const _cinemaGradeOverlayCache = new Map<string, HTMLCanvasElement>();

function getWatercolorPaperTile(): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  if (cachedPaperTileCanvas) return cachedPaperTileCanvas;
  const S = 128;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = getFastOffscreen2D(c);
  if (!ctx || typeof ctx.createImageData !== 'function') return null;
  const img = ctx.createImageData(S, S);
  const d = img.data;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const u = (x / S) * Math.PI * 2;
      const v = (y / S) * Math.PI * 2;
      const fiber =
        Math.sin(u * 7 + Math.cos(v * 5) * 1.4) * 0.35 +
        Math.cos(v * 9 - Math.sin(u * 6) * 1.2) * 0.35 +
        Math.sin((u + v) * 15) * 0.2 +
        Math.cos((u - v) * 21) * 0.1;
      const base = Math.max(210, Math.min(255, Math.round(240 + fiber * 16)));
      const o = (y * S + x) * 4;
      d[o] = base;
      d[o + 1] = Math.max(205, base - 3);
      d[o + 2] = Math.max(196, base - 9);
      d[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  cachedPaperTileCanvas = c;
  return c;
}

function getBlueNoiseGrainTile(): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  if (cachedBlueNoiseCanvas) return cachedBlueNoiseCanvas;
  const S = 128;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = getFastOffscreen2D(c);
  if (!ctx || typeof ctx.createImageData !== 'function') return null;

  const raw = new Float32Array(S * S);
  const g1 = 0.7548776662;
  const g2 = 0.569840291;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const idx = y * S + x;
      const h = (x * g1 + y * g2 + Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1;
      raw[idx] = h < 0 ? h + 1 : h;
    }
  }
  const img = ctx.createImageData(S, S);
  const d = img.data;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const idx = y * S + x;
      const nbr =
        (raw[((y + S - 1) % S) * S + x] +
          raw[((y + 1) % S) * S + x] +
          raw[y * S + ((x + S - 1) % S)] +
          raw[y * S + ((x + 1) % S)]) *
        0.25;
      const hp = raw[idx] - nbr;
      const bright = hp >= 0;
      const mag = Math.min(255, Math.round(Math.abs(hp) * 420));
      const o = idx * 4;
      d[o] = bright ? 255 : 8;
      d[o + 1] = bright ? 248 : 10;
      d[o + 2] = bright ? 236 : 16;
      d[o + 3] = mag;
    }
  }
  ctx.putImageData(img, 0, 0);
  cachedBlueNoiseCanvas = c;
  return c;
}

function getGrainPatternForCtx(ctx: CanvasRenderingContext2D): CanvasPattern | null {
  if (_grainPatternCache.has(ctx)) return _grainPatternCache.get(ctx) ?? null;
  if (typeof ctx.createPattern !== 'function') return null;
  const tile = getBlueNoiseGrainTile();
  if (!tile) return null;
  const pat = ctx.createPattern(tile, 'repeat');
  _grainPatternCache.set(ctx, pat);
  return pat;
}

function getPaperPatternForCtx(ctx: CanvasRenderingContext2D): CanvasPattern | null {
  if (_paperPatternCache.has(ctx)) return _paperPatternCache.get(ctx) ?? null;
  if (typeof ctx.createPattern !== 'function') return null;
  const tile = getWatercolorPaperTile();
  if (!tile) return null;
  const pat = ctx.createPattern(tile, 'repeat');
  _paperPatternCache.set(ctx, pat);
  return pat;
}

/**
 * Pure GPU/Skia-friendly 1/4-res (`<= 240x135`) Optical Highlight Halation (`0` getImageData / `0` putImageData!):
 * Squares scene luminance via self-multiply (`I^2` suppresses shadows while keeping bright lamps/moon intense),
 * tints with Kodak Vision3 warm amber-red halation, softens into 1/8-res buffer, and screens back onto frame.
 */
function applyOpticalHighlightHalation(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  look: CinemaLookId
) {
  const srcCanvas = ctx.canvas;
  if (!srcCanvas || srcCanvas.width < 16 || srcCanvas.height < 16 || typeof document === 'undefined') return;
  const bw = Math.min(240, Math.max(96, Math.round(width * 0.15)));
  const bh = Math.min(180, Math.max(54, Math.round((height / Math.max(1, width)) * bw)));
  const bw2 = Math.max(40, Math.round(bw * 0.5));
  const bh2 = Math.max(24, Math.round(bh * 0.5));

  const halA = getScratchCanvas('halation-a', bw, bh);
  const halB = getScratchCanvas('halation-b', bw2, bh2);
  const actx = halA.getContext('2d');
  const bctx = halB.getContext('2d');
  if (!actx || !bctx) return;

  actx.save();
  actx.imageSmoothingEnabled = true;
  actx.globalCompositeOperation = 'copy';
  actx.drawImage(srcCanvas, 0, 0, srcCanvas.width, srcCanvas.height, 0, 0, bw, bh);
  // Square brightness (`I * I`) so shadows/midtones drop away while highlights stay hot
  actx.globalCompositeOperation = 'multiply';
  actx.drawImage(halA, 0, 0, bw, bh, 0, 0, bw, bh);
  const is35mm = look === 'cinema-35mm' || look === 'vintage-ink';
  actx.fillStyle = is35mm
    ? 'rgb(255, 118, 56)'
    : look === 'watercolor'
      ? 'rgb(255, 226, 178)'
      : 'rgb(214, 232, 255)';
  actx.fillRect(0, 0, bw, bh);
  actx.restore();

  bctx.save();
  bctx.imageSmoothingEnabled = true;
  bctx.globalCompositeOperation = 'copy';
  bctx.drawImage(halA, 0, 0, bw, bh, 0, 0, bw2, bh2);
  bctx.restore();

  const prevAlpha = ctx.globalAlpha;
  const prevComp = ctx.globalCompositeOperation;
  ctx.globalCompositeOperation = 'screen';
  ctx.globalAlpha =
    look === 'cinema-35mm'
      ? 0.22
      : look === 'vibrant-anime'
        ? 0.20
        : look === 'watercolor'
          ? 0.18
          : 0.14;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(halB, 0, 0, bw2, bh2, 0, 0, width, height);
  ctx.globalAlpha = prevAlpha;
  ctx.globalCompositeOperation = prevComp;
}

function getCachedCinemaLookOverlay(
  look: CinemaLookId,
  cinemaGrade: boolean,
  width: number,
  height: number
): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  const ow = Math.min(320, Math.max(96, Math.round(width * 0.25)));
  const oh = Math.min(320, Math.max(54, Math.round((height / Math.max(1, width)) * ow)));
  const key = `${look}|${cinemaGrade ? 1 : 0}|${ow}x${oh}`;
  const hit = _cinemaGradeOverlayCache.get(key);
  if (hit) return hit;

  const c = document.createElement('canvas');
  c.width = ow;
  c.height = oh;
  const octx = c.getContext('2d');
  if (!octx) return null;

  if (look === 'cinema-35mm') {
    const amber = octx.createRadialGradient(
      ow * 0.54,
      oh * 0.34,
      ow * 0.03,
      ow * 0.54,
      oh * 0.38,
      ow * 0.56
    );
    amber.addColorStop(0, 'rgba(255, 174, 96, 0.14)');
    amber.addColorStop(0.55, 'rgba(232, 92, 52, 0.05)');
    amber.addColorStop(1, 'rgba(18, 38, 52, 0.14)');
    octx.fillStyle = amber;
    octx.fillRect(0, 0, ow, oh);
  } else if (look === 'watercolor') {
    const bloom = octx.createRadialGradient(ow * 0.52, oh * 0.3, ow * 0.04, ow * 0.52, oh * 0.34, ow * 0.65);
    bloom.addColorStop(0, 'rgba(255, 234, 188, 0.18)');
    bloom.addColorStop(1, 'rgba(186, 158, 126, 0.16)');
    octx.fillStyle = bloom;
    octx.fillRect(0, 0, ow, oh);
  } else if (look === 'vibrant-anime') {
    const skyDiff = octx.createLinearGradient(0, 0, 0, oh * 0.68);
    skyDiff.addColorStop(0, 'rgba(122, 204, 255, 0.20)');
    skyDiff.addColorStop(0.55, 'rgba(255, 224, 184, 0.10)');
    skyDiff.addColorStop(1, 'rgba(255, 255, 255, 0)');
    octx.fillStyle = skyDiff;
    octx.fillRect(0, 0, ow, oh);
  }

  if (cinemaGrade || look !== 'natural') {
    const vigAlpha =
      look === 'vintage-ink'
        ? 0.56
        : look === 'cinema-35mm'
          ? 0.46
          : look === 'watercolor'
            ? 0.26
            : 0.34;
    const vig = octx.createRadialGradient(
      ow * 0.5,
      oh * 0.5,
      Math.min(ow, oh) * 0.34,
      ow * 0.5,
      oh * 0.5,
      Math.max(ow, oh) * 0.72
    );
    vig.addColorStop(0, 'rgba(0, 0, 0, 0)');
    vig.addColorStop(1, `rgba(8, 7, 10, ${vigAlpha.toFixed(2)})`);
    octx.fillStyle = vig;
    octx.fillRect(0, 0, ow, oh);
  }

  if (_cinemaGradeOverlayCache.size >= 16) {
    const oldest = _cinemaGradeOverlayCache.keys().next().value;
    if (oldest !== undefined) _cinemaGradeOverlayCache.delete(oldest);
  }
  _cinemaGradeOverlayCache.set(key, c);
  return c;
}

const _cinemaCtxGradCache = new WeakMap<
  CanvasRenderingContext2D,
  Map<string, CanvasGradient>
>();

function getCachedCtxGradient(
  ctx: CanvasRenderingContext2D,
  key: string,
  build: () => CanvasGradient
): CanvasGradient {
  let m = _cinemaCtxGradCache.get(ctx);
  if (!m) {
    m = new Map();
    _cinemaCtxGradCache.set(ctx, m);
  }
  const hit = m.get(key);
  if (hit) return hit;
  if (m.size >= 24) {
    const oldest = m.keys().next().value;
    if (oldest !== undefined) m.delete(oldest);
  }
  const created = build();
  m.set(key, created);
  return created;
}

const _fullResGradeLutCache = new Map<string, HTMLCanvasElement>();

function getCachedFullResGradeCanvas(
  look: CinemaLookId,
  cinemaGrade: boolean,
  width: number,
  height: number
): HTMLCanvasElement | null {
  if (typeof document === 'undefined' || width < 16 || height < 16 || width > 2560 || height > 2560) {
    return null;
  }
  const key = `${look}|${cinemaGrade ? 1 : 0}|${width}x${height}`;
  const hit = _fullResGradeLutCache.get(key);
  if (hit) return hit;

  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const octx = getFastOffscreen2D(c);
  if (!octx) return null;

  if (look === 'cinema-35mm') {
    const hal = octx.createRadialGradient(
      width * 0.44,
      height * 0.30,
      Math.min(width, height) * 0.02,
      width * 0.46,
      height * 0.34,
      Math.max(width, height) * 0.56
    );
    hal.addColorStop(0, 'rgba(255, 146, 76, 0.16)');
    hal.addColorStop(0.45, 'rgba(232, 92, 52, 0.06)');
    hal.addColorStop(1, 'rgba(18, 38, 52, 0.12)');
    octx.fillStyle = hal;
    octx.fillRect(0, 0, width, height);
  } else if (look === 'watercolor') {
    const paperPat = getPaperPatternForCtx(octx);
    if (paperPat) {
      octx.globalAlpha = 0.12;
      octx.fillStyle = paperPat;
      octx.fillRect(0, 0, width, height);
      octx.globalAlpha = 1;
    }
    const bloom = octx.createRadialGradient(
      width * 0.52,
      height * 0.3,
      width * 0.04,
      width * 0.52,
      height * 0.34,
      width * 0.65
    );
    bloom.addColorStop(0, 'rgba(255, 234, 188, 0.16)');
    bloom.addColorStop(1, 'rgba(186, 158, 126, 0.14)');
    octx.fillStyle = bloom;
    octx.fillRect(0, 0, width, height);
  } else if (look === 'vibrant-anime') {
    const skyDiff = octx.createLinearGradient(0, 0, 0, height * 0.68);
    skyDiff.addColorStop(0, 'rgba(122, 204, 255, 0.18)');
    skyDiff.addColorStop(0.55, 'rgba(255, 224, 184, 0.08)');
    skyDiff.addColorStop(1, 'rgba(255, 255, 255, 0)');
    octx.fillStyle = skyDiff;
    octx.fillRect(0, 0, width, height);
  }

  const vigAlpha =
    cinemaGrade || look !== 'natural'
      ? look === 'vintage-ink'
        ? 0.56
        : look === 'cinema-35mm'
          ? 0.46
          : look === 'watercolor'
            ? 0.26
            : 0.34
      : 0;
  if (vigAlpha > 0) {
    const vig = octx.createRadialGradient(
      width * 0.5,
      height * 0.5,
      Math.min(width, height) * 0.34,
      width * 0.5,
      height * 0.5,
      Math.max(width, height) * 0.72
    );
    vig.addColorStop(0, 'rgba(0, 0, 0, 0)');
    vig.addColorStop(1, `rgba(8, 7, 10, ${vigAlpha.toFixed(2)})`);
    octx.fillStyle = vig;
    octx.fillRect(0, 0, width, height);
  }

  if (_fullResGradeLutCache.size >= 8) {
    const oldest = _fullResGradeLutCache.keys().next().value;
    if (oldest !== undefined) {
      const ev = _fullResGradeLutCache.get(oldest);
      _fullResGradeLutCache.delete(oldest);
      if (ev) {
        ev.width = 0;
        ev.height = 0;
      }
    }
  }
  _fullResGradeLutCache.set(key, c);
  return c;
}

const _grainSheetCache = new Map<string, HTMLCanvasElement>();

function getCachedGrainSheetCanvas(
  width: number,
  height: number,
  effGrain: number
): HTMLCanvasElement | null {
  if (typeof document === 'undefined' || width < 32 || height < 32 || width > 1920 || height > 1920) {
    return null;
  }
  const qAlpha = Math.min(20, Math.max(8, Math.round(effGrain * 28)));
  const sw = width + 128;
  const sh = height + 128;
  const key = `${sw}x${sh}|${qAlpha}`;
  const hit = _grainSheetCache.get(key);
  if (hit) return hit;

  const S = 128;
  const tile = document.createElement('canvas');
  tile.width = S;
  tile.height = S;
  const tctx = getFastOffscreen2D(tile);
  if (!tctx || typeof tctx.createImageData !== 'function') return null;
  const img = tctx.createImageData(S, S);
  const d = img.data;
  const g1 = 0.7548776662;
  const g2 = 0.569840291;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const idx = y * S + x;
      const h = (x * g1 + y * g2 + Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1;
      const u = h < 0 ? h + 1 : h;
      // Sparse high-frequency 35mm silver halide grain (~32% active texels -> Skia SIMD skips 68% zero-alpha pixels!)
      const o = idx * 4;
      if (u > 0.84) {
        d[o] = 255;
        d[o + 1] = 248;
        d[o + 2] = 236;
        d[o + 3] = qAlpha;
      } else if (u < 0.16) {
        d[o] = 8;
        d[o + 1] = 10;
        d[o + 2] = 16;
        d[o + 3] = qAlpha;
      }
    }
  }
  tctx.putImageData(img, 0, 0);

  const sheet = document.createElement('canvas');
  sheet.width = sw;
  sheet.height = sh;
  const sctx = getFastOffscreen2D(sheet);
  if (!sctx) return null;
  for (let ty = 0; ty < sh; ty += S) {
    for (let tx = 0; tx < sw; tx += S) {
      sctx.drawImage(tile, tx, ty);
    }
  }
  if (_grainSheetCache.size >= 3) {
    const oldest = _grainSheetCache.keys().next().value;
    if (oldest !== undefined) {
      const ev = _grainSheetCache.get(oldest);
      _grainSheetCache.delete(oldest);
      if (ev) {
        ev.width = 0;
        ev.height = 0;
      }
    }
  }
  _grainSheetCache.set(key, sheet);
  return sheet;
}

export function applyCinemaLookPostProcess(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  look: CinemaLookId,
  grainStrength: number,
  timeSec: number,
  cinemaGrade: boolean,
  lightSources?: { x: number; y: number; color: string; radius: number }[],
  letterboxInsetY = 0
): void {
  ctx.save();

  const hasRichCanvas =
    typeof ctx.drawImage === 'function' &&
    Boolean(ctx.canvas) &&
    typeof document !== 'undefined';
  void applyOpticalHighlightHalation;
  void getCachedCinemaLookOverlay;
  void getCachedCtxGradient;

  // 1. Dynamic scene light halation accent (additive `halSprite` compositing, zero getImageData stall!)
  if (lightSources && lightSources.length > 0 && hasRichCanvas) {
    const is35mm = look === 'cinema-35mm' || look === 'vintage-ink';
    const halSprite = getSoftRadialSpriteCanvas(
      is35mm ? 'rgba(255, 130, 70, 0.34)' : 'rgba(200, 228, 255, 0.26)',
      is35mm ? 'rgba(255, 110, 54, 0.10)' : 'rgba(180, 215, 255, 0.08)'
    );
    const halAlpha = is35mm ? 0.30 : 0.22;
    if (halSprite) {
      for (const ls of lightSources) {
        const r = Math.min(180, Math.max(24, ls.radius * 0.42));
        if (ls.x + r < 0 || ls.x - r > width || ls.y + r < 0 || ls.y - r > height) continue;
        compositeAdditiveHalSprite(ctx, halSprite, ls.x, ls.y, r, halAlpha);
      }
    }
  }

  const effGrain =
    Math.max(0, Math.min(1, grainStrength)) *
    (look === 'vintage-ink' ? 1.32 : look === 'cinema-35mm' ? 1.15 : 0.78);
  const frameTick = Math.floor(timeSec * 24);

  // 2. Static Pre-baked 1:1 Optical Halation + Grade + Vignette LUT (ALWAYS anchored at fixed (0, 0) -> 0.0px vignette jitter!)
  if (hasRichCanvas) {
    if (look === 'vintage-ink') {
      const flicker = 0.96 + Math.sin(timeSec * 24.0) * 0.025 + Math.cos(timeSec * 11.3) * 0.015;
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = `rgba(196, 162, 116, ${(0.16 * flicker).toFixed(2)})`;
      ctx.fillRect(0, 0, width, height);
      ctx.strokeStyle = 'rgba(12, 9, 7, 0.58)';
      ctx.lineWidth = Math.max(4, Math.round(Math.min(width, height) * 0.012));
      ctx.strokeRect(0, 0, width, height);
    }
    if (cinemaGrade || look !== 'natural') {
      const lutCanvas = getCachedFullResGradeCanvas(look, cinemaGrade, width, height);
      if (lutCanvas) {
        ctx.globalCompositeOperation = 'source-over';
        ctx.drawImage(lutCanvas, 0, 0);
      }
    }
  } else {
    ctx.globalCompositeOperation = 'source-over';
    const vigAlpha =
      cinemaGrade || look !== 'natural'
        ? look === 'vintage-ink'
          ? 0.56
          : look === 'cinema-35mm'
            ? 0.46
            : look === 'watercolor'
              ? 0.26
              : 0.34
        : 0;
    const vig = ctx.createRadialGradient(
      width / 2,
      height / 2,
      Math.min(width, height) * 0.34,
      width / 2,
      height / 2,
      Math.max(width, height) * 0.72
    );
    vig.addColorStop(0, 'rgba(0,0,0,0)');
    vig.addColorStop(1, `rgba(8, 7, 10, ${vigAlpha.toFixed(2)})`);
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, width, height);
  }

  // 3. Independent Shifting 128x128 Tiled 35mm Film Grain (decoupled from static (0, 0) vignette!)
  if (effGrain > 0.04) {
    const grainSheet = hasRichCanvas ? getCachedGrainSheetCanvas(width, height, effGrain) : null;
    const grainPat = !grainSheet && hasRichCanvas ? getGrainPatternForCtx(ctx) : null;
    if (grainSheet && hasRichCanvas) {
      const ox = -((frameTick * 37) & 127);
      const oy = -((frameTick * 59) & 127);
      ctx.globalCompositeOperation = 'source-over';
      ctx.drawImage(grainSheet, ox, oy);
    } else if (grainPat && hasRichCanvas) {
      const prevAlpha = ctx.globalAlpha;
      ctx.save();
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = Math.min(0.09, Math.max(0.05, effGrain * 0.16));
      const insetY = Math.max(0, Math.min(Math.floor(height * 0.2), Math.floor(letterboxInsetY)));
      const activeH = Math.max(1, height - insetY * 2);
      const ox = -((frameTick * 37) & 127);
      const oy = -((frameTick * 59) & 127);
      ctx.translate(ox, oy);
      ctx.fillStyle = grainPat;
      ctx.fillRect(-ox, insetY - oy, width, activeH);
      ctx.restore();
      ctx.globalAlpha = prevAlpha;
    } else if (!hasRichCanvas) {
      ctx.globalCompositeOperation = 'source-over';
      const frameSeed = Math.floor(timeSec * 12) * 19.37;
      const specks = Math.round(18 * effGrain);
      for (let i = 0; i < specks; i++) {
        const h1 = Math.sin(frameSeed + i * 127.1) * 43758.5453;
        const h2 = Math.sin(frameSeed + i * 269.5) * 43758.5453;
        const gx = (h1 - Math.floor(h1)) * width;
        const gy = (h2 - Math.floor(h2)) * height;
        ctx.fillStyle = `rgba(18, 14, 12, ${(0.08 * effGrain).toFixed(3)})`;
        ctx.fillRect(gx, gy, 1.5, 1.5);
      }
    }

    if (look === 'vintage-ink' && Math.floor(timeSec * 8) % 5 === 0) {
      const frameSeed = Math.floor(timeSec * 12) * 19.37;
      const sx = ((((Math.sin(frameSeed * 3.1) * 43758.5) % 1) + 1) % 1) * width;
      ctx.globalCompositeOperation = 'source-over';
      ctx.strokeStyle = 'rgba(255, 242, 212, 0.13)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx + 2, height);
      ctx.stroke();
    }
  }

  ctx.restore();
}

/**
 * Multi-Stage Progressive Depth-of-Field Bokeh Pass (`Z0..Z2` ONLY on custom/dynamic backgrounds):
 * Clears intermediate buffers cleanly, preserves DPR / external canvas transform, and uses fast bilinear kernels!
 */
function applyBilinearBokehPass(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  dofStrength: number,
  protectBelowY?: number,
  baseTransform?: DOMMatrix2DInit | null
): void {
  if (dofStrength <= 0.12 || typeof document === 'undefined') return;
  const srcCanvas = ctx.canvas;
  if (!srcCanvas || srcCanvas.width < 16 || srcCanvas.height < 16) return;

  const halfScale = 0.42;
  const quarterScale = Math.max(0.16, Math.min(0.32, 0.34 - dofStrength * 0.16));
  const hw = Math.max(80, Math.round(width * halfScale));
  const hh = Math.max(46, Math.round(height * halfScale));
  const qw = Math.max(40, Math.round(width * quarterScale));
  const qh = Math.max(24, Math.round(height * quarterScale));

  const bokehHalf = getScratchCanvas('bokeh-half', hw, hh);
  const bokehQuarter = getScratchCanvas('bokeh-quarter', qw, qh);
  const hctx = bokehHalf.getContext('2d');
  const qctx = bokehQuarter.getContext('2d');
  if (!hctx || !qctx) return;

  hctx.clearRect(0, 0, hw, hh);
  hctx.imageSmoothingEnabled = true;
  hctx.drawImage(srcCanvas, 0, 0, srcCanvas.width, srcCanvas.height, 0, 0, hw, hh);

  qctx.clearRect(0, 0, qw, qh);
  qctx.imageSmoothingEnabled = true;
  qctx.drawImage(bokehHalf, 0, 0, hw, hh, 0, 0, qw, qh);

  hctx.clearRect(0, 0, hw, hh);
  hctx.drawImage(bokehQuarter, 0, 0, qw, qh, 0, 0, hw, hh);

  if (protectBelowY !== undefined) {
    const normHorizon = Math.max(0.2, Math.min(0.85, protectBelowY / Math.max(1, height)));
    hctx.save();
    hctx.globalCompositeOperation = 'destination-in';
    const mask = hctx.createLinearGradient(
      0,
      hh * Math.max(0, normHorizon - 0.08),
      0,
      hh * Math.min(1, normHorizon + 0.06)
    );
    mask.addColorStop(0, 'rgba(0,0,0,1)');
    mask.addColorStop(1, 'rgba(0,0,0,0)');
    hctx.fillStyle = mask;
    hctx.fillRect(0, 0, hw, hh);
    hctx.restore();
  }

  ctx.save();
  if (baseTransform) {
    ctx.setTransform(
      baseTransform.a ?? 1,
      baseTransform.b ?? 0,
      baseTransform.c ?? 0,
      baseTransform.d ?? 1,
      baseTransform.e ?? 0,
      baseTransform.f ?? 0
    );
  } else {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }
  ctx.imageSmoothingEnabled = true;
  if (protectBelowY === undefined) {
    // Clean residual sharp background lines before replacing with bokeh plane when dof is strong
    const blendAlpha = Math.min(0.96, 0.45 + dofStrength * 0.55);
    ctx.globalAlpha = blendAlpha;
    ctx.drawImage(bokehHalf, 0, 0, hw, hh, 0, 0, width, height);
  } else {
    ctx.globalAlpha = Math.min(0.92, 0.42 + dofStrength * 0.52);
    ctx.drawImage(bokehHalf, 0, 0, hw, hh, 0, 0, width, height);
  }
  ctx.restore();
}

function measureSubtitleWidthSafe(
  ctx: CanvasRenderingContext2D,
  text: string,
  fontSize: number
): number {
  if (typeof ctx.measureText === 'function') {
    return ctx.measureText(text).width;
  }
  return text.length * fontSize * 0.54;
}

function breakLongSubtitleToken(
  ctx: CanvasRenderingContext2D,
  token: string,
  maxLineWidth: number,
  fontSize: number
): string[] {
  if (measureSubtitleWidthSafe(ctx, token, fontSize) <= maxLineWidth) {
    return [token];
  }
  const pieces: string[] = [];
  let cur = '';
  for (let i = 0; i < token.length; i++) {
    const ch = token[i];
    const next = cur + ch;
    if (cur.length > 0 && measureSubtitleWidthSafe(ctx, next, fontSize) > maxLineWidth) {
      pieces.push(cur);
      cur = ch;
    } else {
      cur = next;
    }
  }
  if (cur.length > 0) pieces.push(cur);
  return pieces;
}

function greedyWrapSubtitleTokens(
  ctx: CanvasRenderingContext2D,
  tokens: string[],
  limitW: number,
  fontSize: number
): string[] {
  const lines: string[] = [];
  let cur = tokens[0];
  for (let i = 1; i < tokens.length; i++) {
    const candidate = `${cur} ${tokens[i]}`;
    if (measureSubtitleWidthSafe(ctx, candidate, fontSize) <= limitW) {
      cur = candidate;
    } else {
      lines.push(cur);
      cur = tokens[i];
    }
  }
  lines.push(cur);
  return lines;
}

export function wrapSubtitleLines(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxLineWidth: number,
  fontSize: number
): string[] {
  const safeMaxW = Math.max(24, maxLineWidth);
  const rawWords = text.trim().split(/\s+/).filter(Boolean);
  if (rawWords.length === 0) return [];
  const tokens: string[] = [];
  for (const w of rawWords) {
    const split = breakLongSubtitleToken(ctx, w, safeMaxW, fontSize);
    for (const s of split) tokens.push(s);
  }
  const greedy = greedyWrapSubtitleTokens(ctx, tokens, safeMaxW, fontSize);
  if (greedy.length <= 1) return greedy;

  const targetCount = greedy.length;
  let lo = safeMaxW * 0.45;
  let hi = safeMaxW;
  let best = greedy;
  for (let step = 0; step < 8; step++) {
    const mid = (lo + hi) * 0.5;
    const cand = greedyWrapSubtitleTokens(ctx, tokens, mid, fontSize);
    if (cand.length <= targetCount) {
      best = cand;
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return best;
}

/**
 * Renders one complete 6-Layer Disney Multi-Plane 2.5D Film Frame!
 */
export function render25DFilmFrame(
  ctx: CanvasRenderingContext2D,
  graph: FilmProjectGraph,
  shot: FilmShot,
  localSec: number,
  width: number,
  height: number,
  opts: Render25DFrameOptions
): Render25DFrameTelemetry {
  const dur = Math.max(0.5, shot.durationSec);
  const t = Math.max(0, Math.min(1, localSec / dur));

  let lightningFlash = 0;
  if (shot.lightningAtSec !== null && Math.abs(localSec - shot.lightningAtSec) < 0.28) {
    const dt = localSec - shot.lightningAtSec;
    if (dt >= 0) {
      lightningFlash = Math.exp(-dt * 14) + (dt > 0.09 && dt < 0.16 ? 0.55 : 0);
    }
  }
  lightningFlash = Math.min(1, lightningFlash);

  const rawWorld: FilmWorldConfig = shot.worldOverride
    ? { ...graph.world, ...shot.worldOverride }
    : graph.world;
  const effSetId = resolveEffectiveWorldSetId(rawWorld);
  const world: FilmWorldConfig =
    rawWorld.setId === 'forest' ||
    rawWorld.setId === 'cozy-living-room' ||
    rawWorld.setId === 'school-hallway'
      ? { ...rawWorld, setId: effSetId }
      : rawWorld;
  const dna = graph.actor.styleDna;
  const horizonPx = world.horizonY * height;
  const pose = evaluateCharacterPose25D(shot, localSec, world.horizonY, opts.liveOverride);
  const cam = computeFilmCameraState(graph, shot, pose, localSec, width, height);
  const { camX, camY, camZoom, tiltRad, dofStrength } = cam;
  const overscan = computeRotationOverscan(width, height, tiltRad, camZoom);
  const sceneOptics = computeSceneOpticsMatrices(cam, rawWorld, width, height);
  const liveProfile = getLiveDeviceProfile();
  const worldSpec = getWorldSet25DSpec(rawWorld.setId);
  const resolvedStyleDnaWorldMode: StyleDnaWorldMode =
    opts.styleDnaWorldMode ??
    (rawWorld.harmonizeToStyleDna !== undefined
      ? resolveWorldModeFromConfig(rawWorld)
      : 'mode-b-gumball-contrast');
  const styleWorldProfile = resolveStyleDnaWorldProfile(
    graph.actor.styleDna,
    rawWorld.setId,
    resolvedStyleDnaWorldMode,
    rawWorld.timeOfDay
  );
  const vramGov = opts.vramGovernor ?? getSharedWorldVramGovernor();
  if (!opts.vramGovernor && vramGov.getSnapshot().tier !== liveProfile.tier) {
    vramGov.setTier(liveProfile.tier);
  }
  const activeVramTier = vramGov.getSnapshot().tier;
  const prevPinned = _lastPinnedWorldSetByGovernor.get(vramGov);
  if (prevPinned && prevPinned !== worldSpec.id) {
    vramGov.unpinSet(prevPinned);
  }
  vramGov.pinSet(worldSpec.id);
  _lastPinnedWorldSetByGovernor.set(vramGov, worldSpec.id);
  const vramManifest = buildWorldSetVramManifest(worldSpec.id, activeVramTier);
  for (let i = 0; i < vramManifest.length; i++) {
    const planeEntry = vramManifest[i];
    vramGov.allocateOrTouch({
      key: planeEntry.planeKey,
      setId: planeEntry.setId,
      planeId: planeEntry.planeId,
      width: planeEntry.width,
      height: planeEntry.height,
      bytesPerPixel: planeEntry.bytesPerPixel,
      bytes: planeEntry.estimatedBytes,
      pinned: false,
    });
  }
  const vramSnapshot = vramGov.getSnapshot();
  const gpuGraphActive = Boolean(
    !opts.forceCpuRaster &&
      (opts.gpuGraphActive ||
        opts.webglSceneGraph ||
        opts.preferGpuSkinning ||
        getWebGL2MasterRenderTargets() !== null)
  );
  // Suppress HALO_SPEC whenever WebGL2 6-Pass Graph is active or world is custom mixed-media
  const useHalo = gpuGraphActive || rawWorld.setId === 'custom' || world.setId === 'custom' ? false : false;
  let bokehSkipped = gpuGraphActive;

  // Capture incoming base transform (e.g. Retina DPR scale) so internal passes never clobber it!
  const baseTransform = typeof ctx.getTransform === 'function' ? ctx.getTransform() : null;

  ctx.save();
  ctx.translate(width / 2, height / 2);
  ctx.rotate(tiltRad);
  ctx.scale(camZoom, camZoom);
  ctx.translate(-width / 2, -height / 2);

  // =========================================================================
  // LAYERS Z0..Z2 — DISTANT & MIDGROUND PLANES (CACHED PARALLAX + BOKEH!)
  // =========================================================================
  const hasSlicedCustomBg = Boolean(
    rawWorld.setId === 'custom' &&
      rawWorld.decomposedBg &&
      opts.bgPlaneBitmaps &&
      rawWorld.decomposedBg.planes.some((p) => opts.bgPlaneBitmaps!.has(p.blobKey))
  );
  const isSingleCustomBg = !hasSlicedCustomBg && rawWorld.setId === 'custom' && Boolean(opts.customBgSource);
  let worldLights: { x: number; y: number; color: string; radius: number }[] = [];

  const refSec = Math.min(dur * 0.35, 0.55);
  const refPose = evaluateCharacterPose25D(shot, refSec, world.horizonY);
  const refCam = computeFilmCameraState(graph, shot, refPose, refSec, width, height);
  const isSteadyZoom =
    Math.abs(shot.camera.toZoom - shot.camera.fromZoom) <= 0.22 ||
    ((shot.shotSize === 'close-up' || shot.shotSize === 'closeup') && shot.framing !== 'closeup');
  const zBake = isSteadyZoom
    ? Math.round(refCam.camZoom * 50) / 50
    : Math.min(3.2, Math.max(0.8, Math.round(camZoom * 4) / 4));
  const useShotRefCam = Math.abs(camX - refCam.camX) < 0.42 && Math.abs(camY - refCam.camY) < 0.40;
  const refCamX = useShotRefCam ? Math.round(refCam.camX * 20) / 20 : Math.round(camX * 2) / 2;
  const refCamY = useShotRefCam ? Math.round(refCam.camY * 20) / 20 : Math.round(camY * 2) / 2;

  const isDedicatedWorldSet25D =
    rawWorld.setId === 'cozy-living-room' ||
    rawWorld.setId === 'school-hallway' ||
    (rawWorld.setId as string) === 'suburban-street' ||
    (rawWorld.setId as string) === 'paper-classroom';

  const cachedPresetPlanes =
    !isDedicatedWorldSet25D &&
    Math.abs(tiltRad) < 1e-4 &&
    Math.abs(camZoom - zBake) < 0.26 &&
    !hasSlicedCustomBg &&
    !isSingleCustomBg &&
    lightningFlash <= 0.01
      ? getOrBuildCachedPresetWorldPlanes(
          rawWorld,
          dna,
          width,
          height,
          horizonPx,
          zBake,
          refCamX,
          refCamY
        )
      : null;

  if (cachedPresetPlanes) {
    const p0 = computeParallaxOffset(camX - cachedPresetPlanes.refCamX, camY - cachedPresetPlanes.refCamY, 0.14, width, height);
    const p2 = computeParallaxOffset(camX - cachedPresetPlanes.refCamX, camY - cachedPresetPlanes.refCamY, 0.58, width, height);
    const useBokehPlanes = !gpuGraphActive && dofStrength > 0.12;
    const pl0 = useBokehPlanes ? cachedPresetPlanes.z0Bokeh : cachedPresetPlanes.z0Sharp;
    const pl2 = useBokehPlanes ? cachedPresetPlanes.z2Bokeh : cachedPresetPlanes.z2Sharp;
    const { padX, padY } = cachedPresetPlanes;
    const bakeZ = cachedPresetPlanes.zBake;
    const relZ = camZoom / Math.max(0.1, bakeZ);

    // Blit screen-baked layers continuously in screen space (smooth relZ scale avoids step pops during zoom!)
    ctx.save();
    if (baseTransform) {
      ctx.setTransform(
        baseTransform.a ?? 1,
        baseTransform.b ?? 0,
        baseTransform.c ?? 0,
        baseTransform.d ?? 1,
        baseTransform.e ?? 0,
        baseTransform.f ?? 0
      );
    } else {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
    if (Math.abs(relZ - 1) > 1e-4) {
      ctx.translate(width * 0.5, height * 0.5);
      ctx.scale(relZ, relZ);
      ctx.translate(-width * 0.5, -height * 0.5);
      ctx.drawImage(pl0, -padX + p0.ox * bakeZ, -padY + p0.oy * bakeZ);
      ctx.drawImage(pl2, -padX + p2.ox * bakeZ, -padY + p2.oy * bakeZ);
    } else {
      ctx.drawImage(pl0, Math.round(-padX + p0.ox * camZoom), Math.round(-padY + p0.oy * camZoom));
      ctx.drawImage(pl2, Math.round(-padX + p2.ox * camZoom), Math.round(-padY + p2.oy * camZoom));
    }
    ctx.restore();

    worldLights = cachedPresetPlanes.baseLights.map((bl) => {
      const lp = computeParallaxOffset(camX, camY, bl.parallax, width, height);
      return { x: bl.x + lp.ox, y: bl.y + lp.oy, color: bl.color, radius: bl.radius };
    });
  } else if (hasSlicedCustomBg && rawWorld.decomposedBg && opts.bgPlaneBitmaps) {
    for (const pl of rawWorld.decomposedBg.planes) {
      if (pl.zLayer === 'z3' || pl.zLayer === 'z5') continue;
      const bmp = opts.bgPlaneBitmaps.get(pl.blobKey);
      if (!bmp) continue;
      const pOff = computeParallaxOffset(camX, camY, pl.parallax, width, height);
      drawBitmapWithOverscan(ctx, bmp, pOff, width, height, overscan);
    }
    if (!gpuGraphActive) {
      applyBilinearBokehPass(ctx, width, height, dofStrength, undefined, baseTransform);
    } else {
      bokehSkipped = true;
    }
  } else if (isSingleCustomBg && opts.customBgSource) {
    const bg = opts.customBgSource;
    const pBase = computeParallaxOffset(camX, camY, 0.36, width, height);
    const pGround = computeParallaxOffset(camX, camY, 0.88, width, height);
    drawBitmapWithOverscan(ctx, bg, pBase, width, height, overscan);

    if (typeof document !== 'undefined') {
      const groundPadX = Math.abs(pGround.ox) + width * Math.max(0.18, (overscan - 1) * 0.65);
      const groundPadY = Math.abs(pGround.oy) + height * Math.max(0.16, (overscan - 1) * 0.65);
      const gw = Math.max(16, Math.round(width * 0.5));
      const gh = Math.max(16, Math.round(height * 0.5));
      const gScratch = getScratchCanvas('custom-bg-ground', gw, gh);
      const gctx = gScratch.getContext('2d');
      if (gctx) {
        gctx.clearRect(0, 0, gw, gh);
        gctx.drawImage(bg, 0, 0, gw, gh);
        gctx.globalCompositeOperation = 'destination-in';
        const fade = gctx.createLinearGradient(
          0,
          gh * Math.max(0.15, world.horizonY - 0.12),
          0,
          gh * Math.min(0.92, world.horizonY + 0.12)
        );
        fade.addColorStop(0, 'rgba(0,0,0,0)');
        fade.addColorStop(1, 'rgba(0,0,0,1)');
        gctx.fillStyle = fade;
        gctx.fillRect(0, 0, gw, gh);
        gctx.globalCompositeOperation = 'source-over';
        ctx.drawImage(
          gScratch,
          0,
          0,
          gw,
          gh,
          pGround.ox - groundPadX,
          pGround.oy - groundPadY,
          width + groundPadX * 2,
          height + groundPadY * 2
        );
      }
    }
    if (!gpuGraphActive) {
      applyBilinearBokehPass(ctx, width, height, dofStrength, horizonPx, baseTransform);
    } else {
      bokehSkipped = true;
    }
  } else if (isDedicatedWorldSet25D) {
    renderWorldSet25DLayerCanvas2D(
      ctx,
      worldSpec,
      styleWorldProfile,
      'backdrop',
      width,
      height,
      camX,
      camY,
      localSec
    );
    if (!gpuGraphActive) {
      applyBilinearBokehPass(ctx, width, height, dofStrength, undefined, baseTransform);
    } else {
      bokehSkipped = true;
    }
  } else {
    worldLights = drawWorldBackgroundLayersZ0ToZ2(
      ctx,
      world,
      dna,
      width,
      height,
      horizonPx,
      camX,
      camY,
      overscan,
      localSec,
      lightningFlash
    );
    if (!gpuGraphActive) {
      applyBilinearBokehPass(ctx, width, height, dofStrength, undefined, baseTransform);
    } else {
      bokehSkipped = true;
    }
  }

  // Apply StyleDNA World Mode A (harmonized paper-tooth wash) vs Mode B (Gumball ambient bridge)
  if (!hasSlicedCustomBg && !isSingleCustomBg) {
    if (styleWorldProfile.mode === 'mode-a-harmonized' && styleWorldProfile.paperToothAlpha > 0) {
      ctx.save();
      ctx.globalAlpha = Math.min(0.24, styleWorldProfile.paperToothAlpha * 0.55);
      ctx.fillStyle = styleWorldProfile.ambientBridgeHex;
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
    } else if (styleWorldProfile.mode === 'mode-b-gumball-contrast') {
      ctx.save();
      ctx.globalAlpha = Math.min(0.14, styleWorldProfile.ambientBridgeMix * 0.45);
      ctx.fillStyle = styleWorldProfile.rimLightHex;
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
    }
  }

  // =========================================================================
  // LAYER Z3 — SHARP FOCAL-PLANE WALKABLE GROUND (`100%` CRISP WITH Z4 FEET!)
  // =========================================================================
  if (hasSlicedCustomBg && rawWorld.decomposedBg && opts.bgPlaneBitmaps) {
    const z3Plane = rawWorld.decomposedBg.planes.find((p) => p.zLayer === 'z3');
    const z3Bmp = z3Plane ? opts.bgPlaneBitmaps.get(z3Plane.blobKey) : null;
    if (z3Bmp && z3Plane) {
      const pOff = computeParallaxOffset(camX, camY, z3Plane.parallax, width, height);
      drawBitmapWithOverscan(ctx, z3Bmp, pOff, width, height, overscan);
    }
  } else if (cachedPresetPlanes?.z3Ground) {
    const p3 = computeParallaxOffset(
      camX - cachedPresetPlanes.refCamX,
      camY - cachedPresetPlanes.refCamY,
      0.96,
      width,
      height
    );
    const gPlane = cachedPresetPlanes.z3Ground;
    const bakeZ = cachedPresetPlanes.zBake;
    const relZ = camZoom / Math.max(0.1, bakeZ);
    ctx.save();
    if (baseTransform) {
      ctx.setTransform(
        baseTransform.a ?? 1,
        baseTransform.b ?? 0,
        baseTransform.c ?? 0,
        baseTransform.d ?? 1,
        baseTransform.e ?? 0,
        baseTransform.f ?? 0
      );
    } else {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
    if (Math.abs(relZ - 1) > 1e-4) {
      ctx.translate(width * 0.5, height * 0.5);
      ctx.scale(relZ, relZ);
      ctx.translate(-width * 0.5, -height * 0.5);
      ctx.drawImage(
        gPlane,
        -cachedPresetPlanes.padX + p3.ox * bakeZ,
        -cachedPresetPlanes.padY + cachedPresetPlanes.z3TopInFull + p3.oy * bakeZ
      );
    } else {
      ctx.drawImage(
        gPlane,
        Math.round(-cachedPresetPlanes.padX + p3.ox * camZoom),
        Math.round(-cachedPresetPlanes.padY + cachedPresetPlanes.z3TopInFull + p3.oy * camZoom)
      );
    }
    ctx.restore();
  } else if (!isSingleCustomBg && !isDedicatedWorldSet25D) {
    drawWorldGroundLayerZ3(
      ctx,
      world,
      dna,
      width,
      height,
      horizonPx,
      camX,
      camY,
      overscan,
      localSec
    );
  }

  // Mid-Depth Weather Particles (BEHIND Actor!)
  drawWeatherParticles(
    ctx,
    width,
    height,
    world.weather,
    world.weatherIntensity,
    world.windStrength,
    localSec,
    'mid',
    dna.accentColor
  );

  // =========================================================================
  // LAYER Z4 — STRICT 3-PASS MULTI-ACTOR COMPOSITING:
  //   (1) All Reflections -> (2) All Ground Shadows -> (3) Z-Sorted Actor Bodies!
  // =========================================================================
  const pActor = computeParallaxOffset(camX, camY, ACTOR_PARALLAX_FACTOR, width, height);
  ctx.save();
  ctx.translate(pActor.ox, pActor.oy);

  const castList = getGraphActors(graph);
  const preparedActors: Prepared25DActorPassData[] = [];

  const useSceneGraphMode = Boolean(opts.webglSceneGraph && !opts.forceCpuRaster);
  const actorPassOpts: Prepare25DActorPassOptions = {
    forceCpuRaster: opts.forceCpuRaster,
    preferGpuSkinning: opts.preferGpuSkinning,
    stylizationMode: opts.stylizationMode,
    cam,
    sceneOptics,
    viewProjMatrix: sceneOptics.viewProjMatrix,
    modelMatrix: sceneOptics.modelMatrix,
    groundHomographyInv: sceneOptics.groundHomographyInv,
    dtSec: opts.dtSec,
    submitWebGL2: useSceneGraphMode ? false : undefined,
    sceneBoundaryState: opts.sceneBoundaryState ?? null,
  };

  const activeBeatForLead = (shot.beatEvents ?? []).find(
    (ev) => localSec >= ev.startSec && localSec <= ev.endSec && Boolean(ev.faceCue?.gazeLockMode)
  );
  const leadGazeLockMode =
    activeBeatForLead?.faceCue?.gazeLockMode ??
    shot.actorTracks?.[graph.actor.id]?.gazeLockMode ??
    undefined;

  let multiSortedBuckets: DepthBucketEntry[] | null = null;
  const passByBucketKey = new Map<string, Prepared25DActorPassData>();
  const primaryActorPassById = new Map<string, Prepared25DActorPassData>();
  const propPrimByBucketKey = new Map<string, PropDrawPrimitive>();
  const colliderById = new Map<string, SceneColliderSpec>();
  const colliderSliceByBucketKey = new Map<string, SceneColliderDepthSlice>();

  if (castList.length <= 1) {
    const leadPrevPose =
      opts.prevShotEndPoseByActor?.[graph.actor.id] ??
      opts.sceneBoundaryState?.prevShotEndPoseByActor?.[graph.actor.id] ??
      null;
    const leadEyeKey = `${graph.actor.id}:${shot.id}`;
    const leadPrevEyeLeadX = _filmPrevEyeLeadXMap.get(leadEyeKey);
    const preparedLead = prepare25DActorPassData(
      0,
      opts.actorSource,
      graph.actor.sourceW,
      graph.actor.sourceH,
      graph.actor,
      rawWorld,
      shot,
      pose,
      width,
      height,
      localSec,
      lightningFlash,
      opts.decomposedPartBitmaps,
      opts.actorMasterCaches?.get(graph.actor.id) ?? null,
      shot.viewYawDeg,
      shot.universalAction,
      Math.abs(tiltRad) < 1e-4 ? camZoom : 0,
      opts.liveOverride,
      {
        ...actorPassOpts,
        prevShotEndPose: leadPrevPose,
        gazeLockMode: leadGazeLockMode,
        prevEyeLeadX: leadPrevEyeLeadX,
      }
    );
    setFilmPrevEyeLeadX(leadEyeKey, preparedLead.pose.eyeLeadX ?? 0);
    preparedActors.push(preparedLead);
  } else {
    const prelim = castList.map((act, idx) => {
      const isLead = act.id === graph.actor.id;
      const tr = shot.actorTracks?.[act.id];
      const fallbackX = Math.min(0.86, 0.24 + idx * 0.17);
      const fallbackY = Math.min(0.88, 0.77 + (idx % 3) * 0.035);
      const actShot: FilmShot = isLead
        ? shot
        : {
            ...shot,
            action: tr?.action ?? 'idle-breathe',
            universalAction: tr?.universalAction,
            emotion: tr?.emotion ?? 'neutral',
            prop: tr?.prop ?? 'none',
            dialogue: tr?.dialogue ?? '',
            voiceTrack: null,
            mocapTrack: null,
            motionPath:
              tr?.motionPath && tr.motionPath.length > 0
                ? tr.motionPath
                : [
                    { x: fallbackX, y: fallbackY },
                    { x: fallbackX, y: fallbackY },
                  ],
            viewYawDeg: tr?.viewYawDeg ?? (idx % 2 === 1 ? -45 : 45),
          };
      const actPose = isLead
        ? pose
        : evaluateCharacterPose25D(actShot, localSec, world.horizonY);
      const tNorm = Math.max(0, Math.min(1, localSec / Math.max(0.5, actShot.durationSec)));
      const mpVel = sampleMotionPath(
        actShot.motionPath,
        tNorm,
        actShot.motionPathProfile ?? 'easeInOut'
      );
      const actScale = act.scale ?? 1;
      const headWorldPos = {
        x: actPose.groundX,
        y: Math.max(0.05, actPose.groundY - 0.38 * actPose.depthScale * actScale),
      };
      return {
        act,
        actShot,
        actPose,
        tr,
        groundY: actPose.groundY,
        vx: mpVel.vx,
        vy: mpVel.vy,
        headWorldPos,
        corr: null as MultiActorActorCorrection | null,
      };
    });

    const capsuleStates: ActorCapsuleState[] = prelim.map((entry) => ({
      actorId: entry.act.id,
      groundX: entry.actPose.groundX,
      groundY: entry.actPose.groundY,
      vx: entry.vx,
      vy: entry.vy,
      scale: entry.act.scale ?? 1,
      facing: entry.actPose.facing,
      viewYawRad: ((entry.tr?.viewYawDeg ?? entry.actShot.viewYawDeg ?? 0) * Math.PI) / 180,
      headWorldPos: entry.headWorldPos,
    }));

    const multiSolve = solveMultiActorCapsulesAndContacts(
      capsuleStates,
      shot.beatEvents ?? [],
      localSec
    );

    for (const entry of prelim) {
      const corr = multiSolve.correctionsByActor[entry.act.id] ?? null;
      if (corr) {
        entry.corr = corr;
        const newGroundY = corr.groundY;
        const df = Math.max(
          0.25,
          (newGroundY - world.horizonY) / Math.max(0.18, 0.9 - world.horizonY)
        );
        const newDepthScale = 0.58 + df * 0.54;
        entry.actPose = {
          ...entry.actPose,
          groundX: corr.groundX,
          groundY: newGroundY,
          depthScale: newDepthScale,
          verticalLiftNorm: entry.actPose.verticalLiftNorm + corr.verticalLiftNorm,
          bodyLeanRad: entry.actPose.bodyLeanRad + corr.torsoLeanDeltaRad,
        };
        entry.vx = corr.effectiveVx;
        entry.vy = corr.effectiveVy;
        entry.groundY = newGroundY;
        const actScale = entry.act.scale ?? 1;
        entry.headWorldPos = {
          x: corr.groundX,
          y: Math.max(0.05, newGroundY - 0.38 * newDepthScale * actScale),
        };
      }
    }

    const byId = new Map(prelim.map((e) => [e.act.id, e]));
    for (const entry of prelim) {
      const targetId = entry.tr?.lookAtActorId;
      if (targetId && byId.has(targetId)) {
        const tgt = byId.get(targetId)!;
        const dx = tgt.actPose.groundX - entry.actPose.groundX;
        const yawRad = ((entry.tr?.viewYawDeg ?? entry.actShot.viewYawDeg ?? 0) * Math.PI) / 180;
        const eyeRes = computeHeightAwareEyeLine(
          entry.headWorldPos,
          tgt.headWorldPos,
          yawRad,
          entry.actPose.facing < 0
        );
        entry.actPose = {
          ...entry.actPose,
          facing: dx < -0.02 ? -1 : dx > 0.02 ? 1 : entry.actPose.facing,
          eyeLeadX: eyeRes.eyeLeadX,
          eyeLeadY: eyeRes.eyeLeadY,
          headTiltRad: entry.actPose.headTiltRad + eyeRes.headTiltPitchDeltaRad,
        };
      }
    }

    const updatedCapsules: ActorCapsuleState[] = prelim.map((entry) => {
      const activeBeatGesture = (shot.beatEvents ?? []).find(
        (ev) =>
          localSec >= ev.startSec &&
          localSec <= ev.endSec &&
          (!ev.actorId || ev.actorId === entry.act.id) &&
          Boolean(ev.gesture)
      )?.gesture;
      return {
        actorId: entry.act.id,
        groundX: entry.actPose.groundX,
        groundY: entry.actPose.groundY,
        vx: entry.vx,
        vy: entry.vy,
        scale: entry.act.scale ?? 1,
        facing: entry.actPose.facing,
        viewYawRad: ((entry.tr?.viewYawDeg ?? entry.actShot.viewYawDeg ?? 0) * Math.PI) / 180,
        headWorldPos: entry.headWorldPos,
        activeGesture: activeBeatGesture ?? entry.tr?.gesture,
        activeContact: entry.corr?.activePrimitive ?? null,
      };
    });

    const terrainField = buildTerrainField25D(world);
    const activePropIds = new Set<CatalogPropId>();
    if (shot.prop && shot.prop !== 'none') activePropIds.add(shot.prop as CatalogPropId);
    for (const e of prelim) {
      if (e.actShot.prop && e.actShot.prop !== 'none') {
        activePropIds.add(e.actShot.prop as CatalogPropId);
      }
      if (e.tr?.propId && e.tr.propId !== 'none') {
        activePropIds.add(e.tr.propId);
      }
    }
    for (const ev of shot.beatEvents ?? []) {
      if (ev.propSpec?.propId && ev.propSpec.propId !== 'none') {
        activePropIds.add(ev.propSpec.propId);
      }
    }
    const scenePropPrimitives: PropDrawPrimitive[] = [];
    for (const pid of activePropIds) {
      const pEval = evaluatePropWorldState({
        propId: pid,
        events: shot.beatEvents ?? [],
        tSec: localSec,
        terrain: terrainField,
        boundarySnapshot: opts.sceneBoundaryState?.propContinuity?.[pid] ?? null,
        world,
      });
      if (pEval.drawPrimitive) scenePropPrimitives.push(pEval.drawPrimitive);
    }
    const leadEntry = prelim[0];
    const colliderSlices = (shot.sceneColliders ?? []).flatMap((col) => {
      if (!leadEntry) return [];
      const colOut = evaluateSceneColliderInteraction(col, leadEntry.act.id, {
        groundX: leadEntry.actPose.groundX,
        groundY: leadEntry.actPose.groundY,
        facing: leadEntry.actPose.facing,
        stance: leadEntry.tr?.stance,
        stageW: width,
        stageH: height,
        actorW: Math.max(64, leadEntry.act.sourceW || 320),
        actorH: Math.max(64, leadEntry.act.sourceH || 480),
      });
      return colOut.depthSlices ?? [];
    });

    const depthBuckets = buildGlobalDepthBuckets(
      updatedCapsules,
      scenePropPrimitives,
      colliderSlices
    );
    const sortedBuckets = sortDepthBucketsGlobal(
      depthBuckets,
      opts.sceneBoundaryState?.depthOrderTieBreak ?? null
    );
    multiSortedBuckets = sortedBuckets;

    const propKeyCounts = new Map<string, number>();
    for (let i = 0; i < scenePropPrimitives.length; i++) {
      const p = scenePropPrimitives[i];
      const seen = propKeyCounts.get(p.propId) ?? 0;
      propKeyCounts.set(p.propId, seen + 1);
      const bucketKey = seen === 0 ? `prop:${p.propId}` : `prop:${p.propId}#${seen + 1}`;
      propPrimByBucketKey.set(bucketKey, p);
    }
    for (const c of shot.sceneColliders ?? []) {
      colliderById.set(c.id, c);
    }
    for (const s of colliderSlices) {
      colliderSliceByBucketKey.set(s.bucketKey, s);
    }

    const sortedCast = sortActorsByGroundDepth(prelim);
    const actorSlotById = new Map<string, number>();
    const prevEyeLeadXByActorId = new Map<string, number | undefined>();
    const perActorConfigById = new Map<
      string,
      {
        src: HTMLCanvasElement | ImageBitmap;
        multiIkOverrides?: ExtendedRiggedIKOverrides;
        actorBeatGazeLock?: 'auto' | 'target-locked';
        prevEndPose: ArticulatedPoseSnapshot | null;
      }
    >();

    for (let ci = 0; ci < sortedCast.length; ci++) {
      const entry = sortedCast[ci];
      actorSlotById.set(entry.act.id, ci);
      prevEyeLeadXByActorId.set(
        entry.act.id,
        _filmPrevEyeLeadXMap.get(`${entry.act.id}:${shot.id}`)
      );
      const srcImg =
        entry.act.id === graph.actor.id
          ? opts.actorSource
          : opts.extraActorSources?.get(entry.act.id) ?? opts.actorSource;
      const corr = entry.corr;
      let multiIkOverrides: ExtendedRiggedIKOverrides | undefined;
      if (corr?.worldSpaceIk && (corr.handLeftTarget || corr.handRightTarget)) {
        const bufW = Math.max(64, entry.act.sourceW || 320);
        const bufH = Math.max(64, entry.act.sourceH || 480);
        const drawH = Math.max(24, height * 0.44 * entry.actPose.depthScale * (entry.act.scale ?? 1));
        const pxScale = bufH / drawH;
        multiIkOverrides = {
          worldSpaceIk: true,
          handLeft: corr.handLeftTarget
            ? {
                x: bufW * 0.5 + (corr.handLeftTarget.x - entry.actPose.groundX) * width * pxScale,
                y: bufH * 0.9 + (corr.handLeftTarget.y - entry.actPose.groundY) * height * pxScale,
              }
            : undefined,
          handRight: corr.handRightTarget
            ? {
                x: bufW * 0.5 + (corr.handRightTarget.x - entry.actPose.groundX) * width * pxScale,
                y: bufH * 0.9 + (corr.handRightTarget.y - entry.actPose.groundY) * height * pxScale,
              }
            : undefined,
        };
      }
      const actorBeatGazeLock = (shot.beatEvents ?? []).find(
        (ev) =>
          localSec >= ev.startSec &&
          localSec <= ev.endSec &&
          (!ev.actorId || ev.actorId === entry.act.id) &&
          Boolean(ev.faceCue?.gazeLockMode)
      )?.faceCue?.gazeLockMode;
      const prevEndPose =
        opts.prevShotEndPoseByActor?.[entry.act.id] ??
        opts.sceneBoundaryState?.prevShotEndPoseByActor?.[entry.act.id] ??
        null;

      perActorConfigById.set(entry.act.id, {
        src: srcImg,
        multiIkOverrides,
        actorBeatGazeLock,
        prevEndPose,
      });
    }

    for (let bi = 0; bi < sortedBuckets.length; bi++) {
      const b = sortedBuckets[bi];
      if (b.role === 'prop_quad' || b.role === 'collider_slice') continue;
      const entry = byId.get(b.entityId);
      const cfg = perActorConfigById.get(b.entityId);
      if (!entry || !cfg) continue;

      const slotIdx = actorSlotById.get(entry.act.id) ?? 0;
      const layerFilter: 'all' | 'arm_back' | 'body_no_arms' | 'arm_front' =
        b.role === 'full_actor' ? 'all' : b.role;
      let explicitBackArmRegion: 2 | 3 | undefined;
      if (b.role === 'arm_back') {
        explicitBackArmRegion = b.bucketKey.endsWith(':arm_r') ? 3 : 2;
      } else if (b.role === 'arm_front') {
        explicitBackArmRegion = b.bucketKey.endsWith(':arm_r') ? 2 : 3;
      }

      const prepared = prepare25DActorPassData(
        slotIdx,
        cfg.src,
        entry.act.sourceW,
        entry.act.sourceH,
        entry.act,
        rawWorld,
        entry.actShot,
        entry.actPose,
        width,
        height,
        localSec,
        lightningFlash,
        opts.decomposedPartBitmaps,
        opts.actorMasterCaches?.get(entry.act.id) ?? null,
        entry.tr?.viewYawDeg ?? entry.actShot.viewYawDeg,
        entry.tr?.universalAction ?? entry.actShot.universalAction,
        Math.abs(tiltRad) < 1e-4 ? camZoom : 0,
        entry.act.id === graph.actor.id ? opts.liveOverride : null,
        {
          ...actorPassOpts,
          prevShotEndPose: cfg.prevEndPose,
          ikOverrides: cfg.multiIkOverrides,
          poseLimits: entry.corr?.limits,
          neighborCapsules: entry.corr?.neighborCapsules,
          floorSkidTriggered: Boolean(entry.corr?.floorSkidTriggered),
          gazeLockMode: cfg.actorBeatGazeLock ?? entry.tr?.gazeLockMode ?? undefined,
          layerFilter,
          backArmRegion: explicitBackArmRegion,
          prevEyeLeadX: prevEyeLeadXByActorId.get(entry.act.id),
          externalWebglPropQuad: scenePropPrimitives.length > 0,
        }
      );
      preparedActors.push(prepared);
      passByBucketKey.set(b.bucketKey, prepared);
      if (
        !primaryActorPassById.has(entry.act.id) ||
        b.role === 'full_actor' ||
        b.role === 'body_no_arms'
      ) {
        primaryActorPassById.set(entry.act.id, prepared);
      }
    }

    for (const entry of sortedCast) {
      const primPass = primaryActorPassById.get(entry.act.id);
      if (primPass) {
        setFilmPrevEyeLeadX(`${entry.act.id}:${shot.id}`, primPass.pose.eyeLeadX ?? 0);
      }
    }
  }

  const gpuActorDraws: PreparedGpuActorDraw[] = [];
  const actorDraws: SceneGraphActorDrawDescriptor[] = [];
  for (let i = 0; i < preparedActors.length; i++) {
    const pa = preparedActors[i];
    const gd = pa.gpuActorDraw;
    if (!gd) continue;
    gpuActorDraws.push(gd);
    actorDraws.push({
      sourceCanvas: gd.sourceCanvas,
      mesh: gd.mesh,
      gpuBones: gd.gpuBones,
      prevGpuBones: gd.prevGpuBones,
      bounds: gd.bounds,
      opts: {
        mirroredOrder: pa.pose.facing < 0,
        mirrorAxisX: gd.mirrorAxisX,
        klausLight: gd.klausLight,
        facialFrameData: gd.facialFrameData,
        faceMorphBank: gd.faceMorphBank,
        faceAuxAtlas: gd.faceAuxAtlas,
        viewProjMatrix: sceneOptics.viewProjMatrix,
        modelMatrix: sceneOptics.modelMatrix,
        groundHomographyInv: sceneOptics.groundHomographyInv,
        cameraParams: sceneOptics.cameraParams,
        dofParams: sceneOptics.dofParams,
        stylizationMode: gd.stylizationMode,
        isLevel2: gd.stylizationMode >= 2,
        useK8: Boolean(gd.mesh.boneIndices2 && gd.mesh.boneWeights2),
        actorId: gd.actorId,
        shotId: shot.id,
        dtSec: opts.dtSec ?? 1 / 60,
        layerFilter: gd.layerFilter,
        backArmRegion: gd.backArmRegion,
      },
    });
  }

  let webglSceneGraphRendered = false;
  if (!opts.suppress25dActor && useSceneGraphMode && opts.webglSceneGraph) {
    const glCtx = opts.gl ?? getWebGL2MasterRenderTargets()?.gl ?? null;
    if (glCtx) {
      const leadGpu = gpuActorDraws[0] ?? null;
      const effLightRad = (rawWorld.lightAngleDeg * Math.PI) / 180;
      const leadTiming = resolveShotCadenceAndTime(shot, localSec, graph.actor.id);
      const stepAgeMs = leadTiming.stepAgeMs;
      const dtSec = opts.dtSec ?? 1 / 60;
      const opticsInput = {
        viewProjMatrix: sceneOptics.viewProjMatrix,
        modelMatrix: sceneOptics.modelMatrix,
        groundHomographyInv: sceneOptics.groundHomographyInv,
        cameraParams: sceneOptics.cameraParams,
        dofParams: sceneOptics.dofParams,
        lightDir: [Math.cos(effLightRad), Math.sin(effLightRad), 0.62, sceneOptics.groundY] as const,
        groundY: sceneOptics.groundY,
        bounds: leadGpu?.bounds ?? { x: 0, y: 0, w: width, h: height },
        stylizationMode: leadGpu?.stylizationMode ?? opts.stylizationMode ?? 1,
      };
      const propPracticalLights: PracticalLightEmitter[] = [];
      let propLightIdx = 0;
      for (const pa of preparedActors) {
        for (const prim of pa.propDrawPrimitives ?? []) {
          if (prim.emissiveLight) {
            propPracticalLights.push({
              id: `prop-${prim.propId}-${propLightIdx++}`,
              kind: 'prop_lantern',
              x: prim.worldX,
              y: prim.worldY,
              radius: prim.emissiveLight.radiusNorm,
              colorR: prim.emissiveLight.r,
              colorG: prim.emissiveLight.g,
              colorB: prim.emissiveLight.b,
              intensity: prim.emissiveLight.intensity,
            });
          }
        }
      }
      const worldPracticalLights: PracticalLightEmitter[] = worldLights.map((wl, idx) => ({
        id: `wl-${idx}`,
        kind: 'streetlamp',
        x: wl.x,
        y: wl.y,
        radius: wl.radius,
        intensity: 1,
      }));
      const mergedPracticalLights = [...propPracticalLights, ...worldPracticalLights]
        .sort((a, b) => (b.intensity ?? 1) - (a.intensity ?? 1))
        .slice(0, L2_MAX_PRACTICAL_LIGHTS_PER_PIXEL);

      packSceneOpticsBlock(opticsInput, _sceneOpticsUboScratch);
      renderSceneGraphPass1To4(glCtx, opts.webglSceneGraph, {
        actorId: leadGpu?.actorId ?? graph.actor.id,
        shotId: shot.id,
        hasMirror: Boolean(leadGpu?.mirrorAxisX !== null && leadGpu?.mirrorAxisX !== undefined),
        dtSec,
        stepAgeMs,
        inHitStop: leadTiming.inHitStop,
        inSnapHold: leadTiming.inSnapHold,
        hasPuddle: effSetId === 'rainy-alley' || effSetId === 'concert-stage',
        floorRoughnessMin:
          effSetId === 'rainy-alley' ? 0.2 : effSetId === 'concert-stage' ? 0.35 : 0.85,
        groundY: sceneOptics.groundY,
        stylizationMode: opticsInput.stylizationMode,
        sceneOptics: opticsInput,
        actorDraws,
        practicalLights: {
          tier: liveProfile.tier,
          maxActiveOverride: L2_MAX_PRACTICAL_LIGHTS_PER_PIXEL,
          emitters: mergedPracticalLights,
        },
      });
      webglSceneGraphRendered = true;
    }
  }

  const primaryActorPasses =
    primaryActorPassById.size > 0
      ? Array.from(primaryActorPassById.values()).sort((a, b) => a.pose.groundY - b.pose.groundY)
      : preparedActors;

  if (!webglSceneGraphRendered) {
  if (!opts.suppress25dActor) {
  for (let i = 0; i < primaryActorPasses.length; i++) {
    drawActorPass1Reflection(ctx, primaryActorPasses[i], rawWorld, localSec);
  }
  for (let i = 0; i < primaryActorPasses.length; i++) {
    const it = primaryActorPasses[i];
    if (Math.abs(tiltRad) < 1e-4) {
      const footScreenY = height * 0.5 + (it.footY + pActor.oy - height * 0.5) * camZoom;
      if (footScreenY - it.drawH * 0.18 * camZoom > height) continue;
    }
    const screenTransform =
      it.screenCharBuf && Math.abs(tiltRad) < 1e-4
        ? { camZoom, pActor, width, height, baseTransform }
        : undefined;
    drawActorPass2GroundShadows(ctx, it, rawWorld, localSec, screenTransform);
  }
  }

  const drawPreparedActorPass3 = (item: Prepared25DActorPassData, suppressSmear: boolean) => {
    if (item.screenCharBuf && Math.abs(tiltRad) < 1e-4) {
      if (
        !suppressSmear &&
        (item.pose.velocity > 0.22 || (item.shot.action === 'run' && item.pose.velocity > 0.03))
      ) {
        const trail = -item.pose.facing;
        ctx.save();
        ctx.strokeStyle = item.isNightWorld ? 'rgba(255, 242, 206, 0.42)' : 'rgba(28, 25, 23, 0.22)';
        ctx.lineWidth = 2.4;
        ctx.lineCap = 'round';
        for (let s = 0; s < 3; s++) {
          const syLine = item.footY - item.drawH * (0.28 + s * 0.22);
          ctx.beginPath();
          ctx.moveTo(item.footX + trail * item.drawW * 0.4, syLine);
          ctx.lineTo(item.footX + trail * item.drawW * (0.68 + s * 0.1), syLine + 2);
          ctx.stroke();
        }
        ctx.restore();
      }
      ctx.save();
      if (baseTransform) {
        ctx.setTransform(
          baseTransform.a ?? 1,
          baseTransform.b ?? 0,
          baseTransform.c ?? 0,
          baseTransform.d ?? 1,
          baseTransform.e ?? 0,
          baseTransform.f ?? 0
        );
      } else {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
      }
      const footScreenX = width * 0.5 + (item.footX + pActor.ox - width * 0.5) * camZoom;
      const footScreenY = height * 0.5 + (item.footY + pActor.oy - height * 0.5) * camZoom;
      const drawScale = item.screenZoom;
      const sx = footScreenX - (item.soleBufX - item.screenCropX) * drawScale;
      const sy = footScreenY - (item.soleBufY - item.screenCropY) * drawScale;
      const dw = item.screenCropW * drawScale;
      const dh = item.screenCropH * drawScale;
      if (
        item.screenBufW > 0 &&
        item.screenBufH > 0 &&
        (Math.abs(dw - item.screenBufW) > 0.25 || Math.abs(dh - item.screenBufH) > 0.25)
      ) {
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(
          item.screenCharBuf,
          0,
          0,
          item.screenBufW,
          item.screenBufH,
          sx,
          sy,
          dw,
          dh
        );
      } else {
        ctx.drawImage(item.screenCharBuf, Math.round(sx), Math.round(sy));
      }
      ctx.restore();
    } else {
      drawActorPass3Body(ctx, item, suppressSmear);
    }
  };

  if (multiSortedBuckets && multiSortedBuckets.length > 0) {
    for (let bi = 0; bi < multiSortedBuckets.length; bi++) {
      const b = multiSortedBuckets[bi];
      if (b.role === 'collider_slice') {
        const slice = colliderSliceByBucketKey.get(b.bucketKey);
        const collider = slice ? colliderById.get(slice.colliderId) : undefined;
        if (slice && collider) {
          drawColliderDepthSliceCanvas2D(ctx, slice, collider, width, height, dna);
        }
      } else if (b.role === 'prop_quad') {
        const prim = propPrimByBucketKey.get(b.bucketKey);
        if (prim) {
          drawPropPrimitivesCanvas2D(ctx, [prim], {
            drawW: width,
            drawH: height,
            facing: 1,
            timeSec: localSec,
            inkColor: dna.inkColor,
            accentColor: dna.accentColor,
            isRainy: rawWorld.weather === 'rain' || effSetId === 'rainy-alley',
          });
        }
      } else if (!opts.suppress25dActor) {
        const item = passByBucketKey.get(b.bucketKey);
        if (item) {
          const isArmSlice = b.role === 'arm_back' || b.role === 'arm_front';
          drawPreparedActorPass3(item, isArmSlice);
        }
      }
    }
  } else if (!opts.suppress25dActor) {
    for (let i = 0; i < preparedActors.length; i++) {
      drawPreparedActorPass3(preparedActors[i], false);
    }
  }
  }

  // Unified Offscreen 3D Actor Composite Slot (S3-01, S3-02, S3-03)
  // Renders 0.5x sole-locked puddle reflection + cast ground shadow + PMA 3D actor canvas
  // cleanly inside Z4 so Z5 foreground occluders, weather, LUT, letterbox & subtitles layer on top!
  const has3dCompositeSlot = Boolean(
    opts.actor3dCanvas || opts.renderActor3dFrame || (opts.isTransitionPrevPass && opts.prevTransitionActorCanvas)
  );
  if (has3dCompositeSlot) {
    const footScreen = projectWorldToScreen(pose.groundX, pose.groundY, cam, width, height);
    const actorScale = Math.max(0.65, Math.min(1.5, graph.actor.scale ?? 1));
    const actorNormH = computeAspectBalancedActorNormH(width, height, pose.depthScale, actorScale);
    const actorHeightPx = Math.max(32, height * actorNormH * camZoom);

    const practicalLights: PracticalSceneLight3D[] = [];
    for (let wi = 0; wi < worldLights.length; wi++) {
      const wl = worldLights[wi];
      practicalLights.push({
        x: wl.x / Math.max(1, width),
        y: wl.y / Math.max(1, height),
        color: wl.color,
        radius: wl.radius,
        intensity: 0.65,
        kind: 'world',
        rgb: parseColorCssToRgb01(wl.color),
      });
    }
    if (shot.prop === 'lantern') {
      const flick = 0.85 + Math.sin(localSec * 13.7) * 0.10;
      practicalLights.unshift({
        x: pose.groundX + pose.facing * 0.05,
        y: Math.max(0.1, pose.groundY - actorNormH * 0.45),
        color: '#FFCA66',
        radius: actorHeightPx * 0.9,
        intensity: Math.min(1, Math.max(0, flick)),
        kind: 'lantern',
        rgb: [1.0, 0.79, 0.40],
      });
    } else if (shot.prop === 'glowing-letter') {
      const pulse = 0.68 + Math.sin(localSec * 4.5) * 0.12;
      practicalLights.unshift({
        x: pose.groundX + pose.facing * 0.04,
        y: Math.max(0.1, pose.groundY - actorNormH * 0.42),
        color: '#FFE08A',
        radius: actorHeightPx * 0.65,
        intensity: Math.min(1, Math.max(0, pulse)),
        kind: 'glowing-letter',
        rgb: [1.0, 0.88, 0.54],
      });
    }
    if (lightningFlash > 0.04) {
      practicalLights.unshift({
        x: 0.5,
        y: 0.12,
        color: '#D8ECFF',
        radius: Math.max(width, height),
        intensity: Math.min(1, Math.max(0, lightningFlash)),
        kind: 'lightning',
        rgb: [0.85, 0.93, 1.0],
      });
    }

    let resolvedActor3dCanvas: HTMLCanvasElement | null = null;
    if (opts.isTransitionPrevPass) {
      resolvedActor3dCanvas = opts.prevTransitionActorCanvas ?? null;
    } else if (opts.renderActor3dFrame) {
      resolvedActor3dCanvas = opts.renderActor3dFrame({
        width,
        height,
        cam,
        pose,
        shot,
        world: rawWorld,
        localSec,
        lightningFlash,
        practicalLights,
        footScreen,
        actorHeightPx,
        advanceRuntime: true,
      });
    } else {
      resolvedActor3dCanvas = opts.actor3dCanvas ?? null;
    }

    if (resolvedActor3dCanvas && resolvedActor3dCanvas.width > 0 && resolvedActor3dCanvas.height > 0) {
      ctx.save();
      if (baseTransform) {
        ctx.setTransform(
          baseTransform.a ?? 1,
          baseTransform.b ?? 0,
          baseTransform.c ?? 0,
          baseTransform.d ?? 1,
          baseTransform.e ?? 0,
          baseTransform.f ?? 0
        );
      } else {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
      }

      const probeWorld: FilmWorldConfig =
        rawWorld.setId === 'custom' ? { ...rawWorld, setId: effSetId } : rawWorld;
      const inPuddle = isPointInPuddleMask(pose.groundX, pose.groundY, probeWorld);
      const surface = resolveGroundSurfaceAt(pose.groundX, pose.groundY, probeWorld);
      if (
        (inPuddle && surface === 'puddle') ||
        (surface === 'wood-stage' && effSetId === 'concert-stage')
      ) {
        compositePremultipliedPuddleReflection(ctx, resolvedActor3dCanvas, {
          footX: footScreen.x,
          footY: footScreen.y,
          actorHeightPx,
          stageWidth: width,
          stageHeight: height,
          timeSec: localSec,
          opacity: effSetId === 'rainy-alley' ? 0.24 : 0.14,
          verticalScale: 0.5,
          scratchCanvas:
            typeof document !== 'undefined'
              ? getScratchCanvas('actor3d-refl', width, Math.max(64, Math.round(actorHeightPx * 0.65)))
              : null,
        });
      }

      compositePremultipliedCastShadow(ctx, {
        footX: footScreen.x,
        footY: footScreen.y,
        actorHeightPx,
        lightAngleDeg: rawWorld.lightAngleDeg,
        verticalLiftNorm: pose.verticalLiftNorm,
      });

      compositePremultipliedActor(ctx, resolvedActor3dCanvas, 0, 0, width, height);
      ctx.restore();
    }
  }
  ctx.restore();

  // =========================================================================
  // LAYER Z5 — FOREGROUND OCCLUDERS (1.38x PARALLAX — Actor walks BEHIND!)
  // =========================================================================
  const p5 = computeParallaxOffset(camX, camY, 1.38, width, height);
  ctx.save();
  ctx.translate(p5.ox, p5.oy);
  if (hasSlicedCustomBg && rawWorld.decomposedBg && opts.bgPlaneBitmaps) {
    const z5Plane = rawWorld.decomposedBg.planes.find((p) => p.zLayer === 'z5');
    const z5Bmp = z5Plane ? opts.bgPlaneBitmaps.get(z5Plane.blobKey) : null;
    if (z5Bmp) {
      drawBitmapWithOverscan(ctx, z5Bmp, { ox: 0, oy: 0 }, width, height, overscan);
    }
  } else if (isDedicatedWorldSet25D) {
    renderWorldSet25DLayerCanvas2D(
      ctx,
      worldSpec,
      styleWorldProfile,
      'foreground',
      width,
      height,
      camX,
      camY,
      localSec
    );
  } else if (!isSingleCustomBg) {
    drawWorldForegroundLayerZ5(ctx, rawWorld, width, height, localSec, camZoom, p5.ox);
  }
  ctx.restore();

  // Front-Depth Weather Particles (legacy draw skipped when SoA atmosphericVfxEngine renders active weather)
  if (rawWorld.weather === 'none') {
    drawWeatherParticles(
      ctx,
      width,
      height,
      world.weather,
      world.weatherIntensity,
      world.windStrength,
      localSec,
      'front',
      dna.accentColor
    );
  }

  _filmAtmosphericVfxPool.resizeForTier(liveProfile.tier);
  const vfxDeflectionCapsules: VfxRainDeflectionCapsule[] = [];
  for (let i = 0; i < preparedActors.length; i++) {
    const pa = preparedActors[i];
    const hasUmbrella =
      pa.shot.prop === 'umbrella' ||
      (pa.propDrawPrimitives?.some((p) => p.propId === 'umbrella') ?? false);
    if (hasUmbrella) {
      const cx = width > 0 ? Math.max(0, Math.min(1, pa.footX / width)) : pa.pose.groundX;
      const cy =
        height > 0
          ? Math.max(0.05, Math.min(0.95, (pa.footY - pa.drawH * 0.9) / height))
          : Math.max(0.1, pa.pose.groundY - 0.25);
      const rx = width > 0 ? Math.max(0.06, Math.min(0.22, (pa.drawW * 0.65) / width)) : 0.11;
      const ry = height > 0 ? Math.max(0.03, Math.min(0.12, (pa.drawH * 0.18) / height)) : 0.05;
      vfxDeflectionCapsules.push({ cx, cy, rx, ry });
    }
  }
  const vfxWindX =
    rawWorld.windStrength !== undefined && Number.isFinite(rawWorld.windStrength)
      ? rawWorld.windStrength
      : rawWorld.weather === 'wind-leaves'
        ? 0.45
        : rawWorld.weather === 'rain'
          ? -0.25
          : 0.08;
  const vfxSummary = evaluateAtmosphericVfxAtTime(
    _filmAtmosphericVfxPool,
    {
      weather: rawWorld.weather,
      timeSec: localSec,
      tier: liveProfile.tier,
      intensity: rawWorld.weatherIntensity ?? 1,
      windX: vfxWindX,
      horizonY: rawWorld.horizonY,
      seed: shot.seed ?? 1337,
      timeOfDay: rawWorld.timeOfDay,
      lightningAtSec: null,
      deflectionCapsules: vfxDeflectionCapsules.length > 0 ? vfxDeflectionCapsules : undefined,
    },
    _filmAtmosphericVfxSummary
  );
  if (rawWorld.weather !== 'none') {
    renderAtmosphericVfxCanvas2D(
      ctx,
      _filmAtmosphericVfxPool,
      vfxSummary,
      width,
      height,
      rawWorld.timeOfDay ?? 'day'
    );
  }

  if (lightningFlash > 0.02) {
    const ext = Math.max(width, height) * 0.65;
    ctx.fillStyle = `rgba(220, 238, 255, ${(lightningFlash * 0.34).toFixed(2)})`;
    ctx.fillRect(-ext, -ext, width + ext * 2, height + ext * 2);
  }

  ctx.restore(); // End Camera Zoom/Tilt

  const screenLights = worldLights.map((ls) => {
    const dx = (ls.x - width / 2) * camZoom;
    const dy = (ls.y - height / 2) * camZoom;
    const c = Math.cos(tiltRad);
    const s = Math.sin(tiltRad);
    return {
      x: width / 2 + dx * c - dy * s,
      y: height / 2 + dx * s + dy * c,
      color: ls.color,
      radius: ls.radius * camZoom,
    };
  });

  // =========================================================================
  // LIVE $0 CINEMA LOOK + GRAIN + VIGNETTE + LETTERBOX + SAFE-ZONE SUBTITLES
  // =========================================================================
  const activeLook: CinemaLookId = opts.cinemaLookOverride ?? world.cinemaLook ?? 'natural';
  const activeGrain = world.grainStrength ?? 0.35;
  applyCinemaLookPostProcess(
    ctx,
    width,
    height,
    activeLook,
    activeGrain,
    localSec,
    world.cinemaGrade,
    screenLights
  );

  const isPortrait = width < height;
  const isSquare = Math.abs(width - height) <= 2;
  const showLetterboxBars =
    !isPortrait &&
    !isSquare &&
    opts.showLetterbox !== false &&
    (world.letterbox ?? world.cinemaGrade);
  if (showLetterboxBars) {
    ctx.save();
    const barH = Math.round(height * 0.055);
    ctx.fillStyle = '#09090B';
    ctx.fillRect(0, 0, width, barH);
    ctx.fillRect(0, height - barH, width, barH);
    ctx.restore();
  }

  const hasSubtitle = shot.dialogue.trim().length > 0 && t > 0.1 && t < 0.94;
  const speaking = hasSubtitle || pose.mouthOpen > 0.14;
  if (hasSubtitle) {
    ctx.save();
    const minDim = Math.min(width, height);
    let fontSize = Math.max(
      15,
      Math.round(isPortrait ? minDim * 0.042 : isSquare ? minDim * 0.038 : height * 0.036)
    );
    ctx.font = `700 ${fontSize}px "Plus Jakarta Sans", system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    const maxCapsuleW = width * 0.84;
    let padX = Math.round(fontSize * 0.85);
    let padY = Math.round(fontSize * 0.42);
    let maxLineW = Math.max(80, maxCapsuleW - padX * 2);
    let lines = wrapSubtitleLines(ctx, shot.dialogue, maxLineW, fontSize);

    while (fontSize > 12) {
      let maxW = 0;
      for (const ln of lines) {
        maxW = Math.max(maxW, measureSubtitleWidthSafe(ctx, ln, fontSize));
      }
      if (lines.length <= 3 && maxW <= maxLineW) break;
      fontSize = Math.max(12, fontSize - 2);
      padX = Math.round(fontSize * 0.85);
      padY = Math.round(fontSize * 0.42);
      maxLineW = Math.max(80, maxCapsuleW - padX * 2);
      ctx.font = `700 ${fontSize}px "Plus Jakarta Sans", system-ui, sans-serif`;
      lines = wrapSubtitleLines(ctx, shot.dialogue, maxLineW, fontSize);
    }

    const lineHeight = Math.round(fontSize * 1.32);

    let widestLine = 0;
    for (const ln of lines) {
      widestLine = Math.max(widestLine, measureSubtitleWidthSafe(ctx, ln, fontSize));
    }
    const boxW = Math.min(maxCapsuleW, widestLine + padX * 2);
    const boxH = lines.length * lineHeight + padY * 2;
    const bottomMargin = isPortrait
      ? Math.round(height * 0.14)
      : isSquare
        ? Math.round(height * 0.115)
        : Math.round(height * 0.082);
    const boxTop = height - bottomMargin - boxH;
    const boxLeft = (width - boxW) * 0.5;

    ctx.fillStyle = 'rgba(12, 11, 10, 0.78)';
    ctx.beginPath();
    ctx.roundRect(boxLeft, boxTop, boxW, boxH, Math.round(fontSize * 0.42));
    ctx.fill();

    ctx.fillStyle = '#FAF6EE';
    for (let li = 0; li < lines.length; li++) {
      const ly = boxTop + padY + (li + 0.5) * lineHeight;
      ctx.fillText(lines[li], width / 2, ly);
    }
    ctx.restore();
  }

  if (opts.showDirectorGizmos) {
    ctx.save();
    const hLeft = projectWorldToScreen(0, world.horizonY, cam, width, height);
    const hRight = projectWorldToScreen(1, world.horizonY, cam, width, height);
    ctx.strokeStyle = 'rgba(217, 155, 38, 0.36)';
    ctx.setLineDash([8, 6]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(hLeft.x, hLeft.y);
    ctx.lineTo(hRight.x, hRight.y);
    ctx.stroke();

    if (shot.motionPath.length > 0) {
      const screenPts = shot.motionPath.map((pt) => projectWorldToScreen(pt.x, pt.y, cam, width, height));
      ctx.strokeStyle = '#E54D2E';
      ctx.lineWidth = 3;
      ctx.setLineDash([7, 5]);
      ctx.beginPath();
      screenPts.forEach((sp, idx) => {
        if (idx === 0) ctx.moveTo(sp.x, sp.y);
        else ctx.lineTo(sp.x, sp.y);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      screenPts.forEach((sp, idx) => {
        ctx.fillStyle = idx === 0 ? '#16A34A' : '#E54D2E';
        ctx.strokeStyle = '#FAF6EE';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, 9, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });
    }

    if (shot.lookAt) {
      const lp = projectWorldToScreen(shot.lookAt.x, shot.lookAt.y, cam, width, height);
      ctx.strokeStyle = '#F5B436';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(lp.x, lp.y, 13, 0, Math.PI * 2);
      ctx.moveTo(lp.x - 18, lp.y);
      ctx.lineTo(lp.x + 18, lp.y);
      ctx.moveTo(lp.x, lp.y - 18);
      ctx.lineTo(lp.x, lp.y + 18);
      ctx.stroke();
      ctx.fillStyle = 'rgba(16, 15, 13, 0.85)';
      ctx.beginPath();
      ctx.roundRect(lp.x + 14, lp.y - 22, 46, 16, 5);
      ctx.fill();
      ctx.fillStyle = '#F5B436';
      ctx.font = '700 10px "JetBrains Mono", monospace';
      ctx.fillText(opts.gazeLabel ?? 'BAKIŞ', lp.x + 19, lp.y - 11);
    }
    ctx.restore();
  }

  return {
    pose,
    lightningFlash,
    speaking,
    gpuGraphActive,
    useHalo,
    bokehSkipped,
    gpuActorDraws,
    sceneOptics,
    styleDnaWorldMode: styleWorldProfile.mode,
    worldVramUsedBytes: vramSnapshot.usedBytes,
    worldVramBudgetBytes: vramSnapshot.budgetBytes,
    vfxActiveParticles: vfxSummary.activeCount,
    vfxParticleCap: vfxSummary.capacity,
  };
}

export function getActiveFilmTransitionUniforms(
  kind: FilmTransitionKind,
  progress: number,
  out?: Float32Array
): Float32Array {
  return packTransitionUniforms(evaluateCameraTransition(kind, progress), out);
}

let _prevTransitionActorShotIdx = -1;
let _prevTransitionActorWidth = 0;
let _prevTransitionActorHeight = 0;

function snapshotActor3dForTransition(
  src: HTMLCanvasElement | null,
  shotIndex: number,
  width: number,
  height: number
): void {
  if (!src || src.width <= 0 || src.height <= 0 || typeof document === 'undefined') return;
  const snap = getScratchCanvas('transition-actor3d-prev', width, height);
  const sctx = snap.getContext('2d');
  if (!sctx) return;
  sctx.save();
  sctx.setTransform(1, 0, 0, 1, 0, 0);
  sctx.clearRect(0, 0, width, height);
  sctx.drawImage(src, 0, 0, width, height);
  sctx.restore();
  _prevTransitionActorShotIdx = shotIndex;
  _prevTransitionActorWidth = width;
  _prevTransitionActorHeight = height;
}

export function render25DFilmFrameAtGlobalTime(
  ctx: CanvasRenderingContext2D,
  graph: FilmProjectGraph,
  globalSec: number,
  width: number,
  height: number,
  opts: Render25DFrameOptions
): Render25DFrameTelemetry & { shotIndex: number; localSec: number; totalDuration: number } {
  const tl = resolveFilmTimeline(graph.shots, globalSec);
  const transitionKind: FilmTransitionKind = tl.shot.transition ?? 'cut';
  const transitionDur = 0.45;
  const shouldTransition =
    tl.shotIndex > 0 &&
    transitionKind !== 'cut' &&
    tl.localSec < transitionDur;

  let frameOpts = opts;
  if (
    tl.shotIndex > 0 &&
    tl.localSec < 0.18 &&
    !opts.prevShotEndPoseByActor &&
    !opts.sceneBoundaryState
  ) {
    const prevShot = graph.shots[tl.shotIndex - 1];
    if (prevShot) {
      const boundary = extractSceneBoundaryState(
        graph,
        prevShot,
        Math.max(0, prevShot.durationSec),
        graph.world.horizonY,
        tl.shotIndex - 1
      );
      frameOpts = {
        ...opts,
        prevShotEndPoseByActor: boundary.prevShotEndPoseByActor,
        sceneBoundaryState: boundary,
      };
    }
  }

  if (!shouldTransition) {
    const origRender3d = frameOpts.renderActor3dFrame;
    const wrappedOpts: Render25DFrameOptions = origRender3d
      ? {
          ...frameOpts,
          renderActor3dFrame: (params) => {
            const c = origRender3d(params);
            snapshotActor3dForTransition(c, tl.shotIndex, width, height);
            return c;
          },
        }
      : frameOpts;
    if (!origRender3d && frameOpts.actor3dCanvas) {
      snapshotActor3dForTransition(frameOpts.actor3dCanvas, tl.shotIndex, width, height);
    }
    const tel = render25DFilmFrame(ctx, graph, tl.shot, tl.localSec, width, height, wrappedOpts);
    return { ...tel, ...tl };
  }

  const prevShot = graph.shots[tl.shotIndex - 1];
  const prevEndSec = Math.max(0, prevShot.durationSec - 0.04);
  const progress = Math.max(0, Math.min(1, tl.localSec / transitionDur));
  const trState = evaluateCameraTransition(transitionKind, progress);

  const cachedActor3dPrev =
    opts.prevTransitionActorCanvas ??
    (_prevTransitionActorShotIdx === tl.shotIndex - 1 &&
    _prevTransitionActorWidth === width &&
    _prevTransitionActorHeight === height
      ? getScratchCanvas('transition-actor3d-prev', width, height)
      : null);

  if (typeof document !== 'undefined') {
    const prevCanvas = getScratchCanvas('transition-prev', width, height);
    const currCanvas = getScratchCanvas('transition-curr', width, height);
    const pctx = prevCanvas.getContext('2d');
    const cctx = currCanvas.getContext('2d');
    if (pctx && cctx) {
      pctx.clearRect(0, 0, width, height);
      render25DFilmFrame(pctx, graph, prevShot, prevEndSec, width, height, {
        ...opts,
        showDirectorGizmos: false,
        isTransitionPrevPass: true,
        prevTransitionActorCanvas: cachedActor3dPrev,
      });
      cctx.clearRect(0, 0, width, height);
      const tel = render25DFilmFrame(cctx, graph, tl.shot, tl.localSec, width, height, frameOpts);
      renderCameraTransitionCanvas2D(ctx, prevCanvas, currCanvas, width, height, trState);
      return { ...tel, ...tl };
    }
  }

  const tel = render25DFilmFrame(ctx, graph, tl.shot, tl.localSec, width, height, frameOpts);
  return { ...tel, ...tl };
}

export function resolveFilmTimeline(
  shots: FilmShot[],
  globalSec: number
): { shotIndex: number; shot: FilmShot; localSec: number; totalDuration: number } {
  if (shots.length === 0) {
    throw new Error('No shots in FilmGraph');
  }
  const safeDuration = (s: FilmShot): number =>
    Math.max(0.5, Number.isFinite(s.durationSec) && s.durationSec > 0 ? s.durationSec : 1);
  const totalDuration = shots.reduce((acc, sh) => acc + safeDuration(sh), 0);
  const safeGlobalSec = Number.isFinite(globalSec) ? globalSec : 0;
  const clamped = Math.max(0, Math.min(totalDuration - 0.001, safeGlobalSec));
  let acc = 0;
  for (let i = 0; i < shots.length; i++) {
    const d = safeDuration(shots[i]);
    if (clamped < acc + d || i === shots.length - 1) {
      return { shotIndex: i, shot: shots[i], localSec: clamped - acc, totalDuration };
    }
    acc += d;
  }
  return { shotIndex: 0, shot: shots[0], localSec: 0, totalDuration };
}

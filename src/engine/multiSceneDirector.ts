import type {
  ArticulatedPoseSnapshot,
  CatalogPropId,
  ExtendedPropContinuitySnapshot,
  FilmActionId,
  FilmActor,
  FilmCameraTrack,
  FilmEmotionId,
  FilmPropId,
  FilmShot,
  FilmTransitionKind,
  FilmWorldConfig,
  PropSocketId,
  SceneBoundaryState,
  ShotActorTrack,
  ShotFraming,
  ShotGrammarId,
  ShotTimingMode,
  StyleDNA,
  WeatherKind,
  WorldSetId,
  WorldTimeOfDay,
} from '../types/film';

/** Hard Recipe-JSON size ceiling (2 MiB). */
export const RECIPE_JSON_MAX_BYTES = 2 * 1024 * 1024;

/** Default audio pre-synthesis lead time in milliseconds. */
export const DEFAULT_PRE_SYNTH_LEAD_MS = 750;

export interface MultiSceneSpecInput {
  sceneId?: string;
  title?: string;
  prompt?: string;
  setId?: WorldSetId;
  world?: Partial<FilmWorldConfig>;
  shots?: readonly Partial<FilmShot>[];
  dialogueLines?: readonly string[];
  entryTransition?: FilmTransitionKind;
  exitTransition?: FilmTransitionKind;
  scoreEmotion?: FilmEmotionId;
  durationSec?: number;
}

export interface CompileMultiSceneOptions {
  planId?: string;
  title?: string;
  baseActor?: FilmActor;
  cast?: readonly FilmActor[];
  defaultWorld?: Partial<FilmWorldConfig>;
}

export interface MultiSceneEntry {
  sceneIndex: number;
  sceneId: string;
  title: string;
  world: FilmWorldConfig;
  shots: FilmShot[];
  entryTransition: FilmTransitionKind;
  exitTransition: FilmTransitionKind;
  durationSec: number;
  startGlobalSec: number;
  endGlobalSec: number;
  preSynthLeadMs: 750;
  scoreEmotion: FilmEmotionId;
  voiceCueCount: number;
}

export interface MultiSceneDirectorPlan {
  planId: string;
  title: string;
  scenes: MultiSceneEntry[];
  totalDurationSec: number;
  castCount: number;
  estimatedRecipeBytes: number;
}

export interface MultiSceneTimeResolution {
  sceneIndex: number;
  scene: MultiSceneEntry;
  sceneLocalSec: number;
  upcomingPreSynthSceneIndex: number | null;
}

export interface PreSynthAudioCue {
  cueId: string;
  kind: 'dialogue' | 'score';
  sceneIndex: number;
  sceneId: string;
  shotIndex: number;
  shotId: string | null;
  actorId: string | null;
  text: string;
  emotion: FilmEmotionId;
  cueStartSec: number;
  cueEndSec: number;
  triggerGlobalSec: number;
  lookaheadMs: number;
}

// ---------------------------------------------------------------------------
// Deterministic Hashing & Byte-Size Utilities
// ---------------------------------------------------------------------------

function hashStringFnv1a(input: string, seedOffset = 0): number {
  let hash = (0x811c9dc5 ^ seedOffset) >>> 0;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

function toHexId(prefix: string, seed: number): string {
  return `${prefix}-${(seed >>> 0).toString(16).padStart(8, '0')}`;
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function round3(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.round(value * 1000) / 1000;
}

/** Pure UTF-8 byte counter (no TextEncoder/Buffer dependency). */
function estimateUtf8Bytes(text: string): number {
  let bytes = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code < 0x80) {
      bytes += 1;
    } else if (code < 0x800) {
      bytes += 2;
    } else if (code >= 0xd800 && code <= 0xdbff) {
      // Surrogate pair -> 4 UTF-8 bytes
      bytes += 4;
      i++;
    } else {
      bytes += 3;
    }
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// Default / Fallback Builders
// ---------------------------------------------------------------------------

const DEFAULT_STYLE_DNA: StyleDNA = {
  palette: ['#2b2d42', '#8d99ae', '#edf2f4', '#ef233c'],
  inkColor: '#1a1c24',
  accentColor: '#ef233c',
  paperBaseColor: '#f7f3eb',
  warmTemp: 0.1,
  contrast: 0.72,
  lineWeightPx: 2.2,
  styleTag: 'anime-cel',
};

function createDefaultWorld(overrides?: Partial<FilmWorldConfig>): FilmWorldConfig {
  return {
    setId: overrides?.setId ?? 'golden-hill',
    timeOfDay: overrides?.timeOfDay ?? 'sunset',
    customBgBlobKey: overrides?.customBgBlobKey ?? null,
    decomposedBg: overrides?.decomposedBg ?? null,
    horizonY: clamp(overrides?.horizonY ?? 0.54, 0.35, 0.72),
    weather: overrides?.weather ?? 'none',
    weatherIntensity: clamp(overrides?.weatherIntensity ?? 0.35, 0, 1),
    windStrength: clamp(overrides?.windStrength ?? 0.2, -1, 1),
    klausLighting: overrides?.klausLighting ?? true,
    cinemaGrade: overrides?.cinemaGrade ?? true,
    cinemaLook: overrides?.cinemaLook ?? 'cinema-35mm',
    letterbox: overrides?.letterbox ?? true,
    grainStrength: clamp(overrides?.grainStrength ?? 0.18, 0, 1),
    lightAngleDeg: clamp(overrides?.lightAngleDeg ?? -35, -180, 180),
    harmonizeToStyleDna: overrides?.harmonizeToStyleDna ?? true,
  };
}

function createDefaultCamera(framing: ShotFraming): FilmCameraTrack {
  switch (framing) {
    case 'wide':
      return {
        fromX: -0.04,
        fromY: 0,
        fromZoom: 0.92,
        toX: 0.04,
        toY: 0,
        toZoom: 1.0,
        tiltDeg: 0,
        dofStrength: 0.25,
        handheld: 0.08,
      };
    case 'closeup':
      return {
        fromX: 0,
        fromY: -0.04,
        fromZoom: 1.55,
        toX: 0,
        toY: -0.05,
        toZoom: 1.72,
        tiltDeg: 0,
        dofStrength: 0.7,
        handheld: 0.12,
      };
    case 'low-angle':
      return {
        fromX: -0.02,
        fromY: 0.05,
        fromZoom: 1.15,
        toX: 0.02,
        toY: 0.03,
        toZoom: 1.28,
        tiltDeg: -3,
        dofStrength: 0.45,
        handheld: 0.14,
      };
    case 'medium':
    default:
      return {
        fromX: -0.02,
        fromY: 0,
        fromZoom: 1.12,
        toX: 0.02,
        toY: 0,
        toZoom: 1.2,
        tiltDeg: 0,
        dofStrength: 0.4,
        handheld: 0.1,
      };
  }
}

// ---------------------------------------------------------------------------
// Deterministic Prompt / Text Inference
// ---------------------------------------------------------------------------

function inferWorldSetId(text: string): WorldSetId {
  const lower = text.toLowerCase();
  if (lower.includes('rain') || lower.includes('alley') || lower.includes('neon')) return 'rainy-alley';
  if (lower.includes('moon') || lower.includes('forest') || lower.includes('woods')) return 'moonlit-forest';
  if (lower.includes('space') || lower.includes('nebula') || lower.includes('star') || lower.includes('cosmos')) {
    return 'cosmic-nebula';
  }
  if (lower.includes('concert') || lower.includes('stage') || lower.includes('spotlight')) return 'concert-stage';
  if (lower.includes('canyon') || lower.includes('chase') || lower.includes('desert')) return 'canyon-chase';
  if (lower.includes('living room') || lower.includes('cozy') || lower.includes('home') || lower.includes('couch')) {
    return 'cozy-living-room';
  }
  if (lower.includes('school') || lower.includes('hallway') || lower.includes('locker')) return 'school-hallway';
  return 'golden-hill';
}

function inferTimeOfDay(text: string, setId: WorldSetId): WorldTimeOfDay {
  const lower = text.toLowerCase();
  if (lower.includes('night') || lower.includes('midnight') || lower.includes('moon')) return 'night';
  if (lower.includes('sunset') || lower.includes('dusk') || lower.includes('golden')) return 'sunset';
  if (lower.includes('day') || lower.includes('morning') || lower.includes('noon')) return 'day';
  if (setId === 'rainy-alley' || setId === 'moonlit-forest' || setId === 'cosmic-nebula' || setId === 'concert-stage') {
    return 'night';
  }
  if (setId === 'golden-hill' || setId === 'canyon-chase') return 'sunset';
  return 'day';
}

function inferWeather(text: string, setId: WorldSetId): WeatherKind {
  const lower = text.toLowerCase();
  if (lower.includes('rain') || lower.includes('storm') || setId === 'rainy-alley') return 'rain';
  if (lower.includes('snow') || lower.includes('winter')) return 'snow';
  if (lower.includes('firefl') || setId === 'moonlit-forest') return 'fireflies';
  if (lower.includes('wind') || lower.includes('leaf') || lower.includes('leaves')) return 'wind-leaves';
  return 'none';
}

function inferEmotion(text: string): FilmEmotionId {
  const lower = text.toLowerCase();
  if (lower.includes('angry') || lower.includes('furious') || lower.includes('rage') || lower.includes('shout')) {
    return 'angry';
  }
  if (lower.includes('surprise') || lower.includes('shock') || lower.includes('gasp') || lower.includes('sudden')) {
    return 'surprised';
  }
  if (lower.includes('happy') || lower.includes('joy') || lower.includes('laugh') || lower.includes('smile')) {
    return 'happy';
  }
  if (lower.includes('tired') || lower.includes('exhaust') || lower.includes('sad') || lower.includes('weary')) {
    return 'tired';
  }
  if (lower.includes('determin') || lower.includes('hero') || lower.includes('brave') || lower.includes('resolve')) {
    return 'determined';
  }
  return 'neutral';
}

function inferAction(text: string, emotion: FilmEmotionId): FilmActionId {
  const lower = text.toLowerCase();
  if (lower.includes('run') || lower.includes('sprint') || lower.includes('chase')) return 'run';
  if (lower.includes('jump') || lower.includes('leap')) return 'jump-joy';
  if (lower.includes('wave') || lower.includes('greet')) return 'wave';
  if (lower.includes('kneel') || lower.includes('pick up') || lower.includes('pickup')) return 'kneel-pickup';
  if (lower.includes('walk')) return emotion === 'tired' ? 'walk-tired' : 'walk-hero';
  if (emotion === 'surprised') return 'surprise';
  if (lower.includes('"') || lower.includes(':') || lower.includes('say') || lower.includes('speak')) {
    return 'talk-hero';
  }
  return 'idle-breathe';
}

function inferProp(text: string): FilmPropId {
  const lower = text.toLowerCase();
  if (lower.includes('lantern')) return 'lantern';
  if (lower.includes('umbrella')) return 'umbrella';
  if (lower.includes('letter') || lower.includes('envelope')) return 'glowing-letter';
  return 'none';
}

function inferShotGrammar(text: string, shotIndex: number): { grammar: ShotGrammarId; framing: ShotFraming } {
  const lower = text.toLowerCase();
  if (lower.includes('close-up') || lower.includes('closeup') || lower.includes('face')) {
    return { grammar: 'cu', framing: 'closeup' };
  }
  if (lower.includes('low angle') || lower.includes('low-angle') || lower.includes('heroic')) {
    return { grammar: 'low-angle', framing: 'low-angle' };
  }
  if (lower.includes('wide') || lower.includes('establish') || shotIndex === 0) {
    return { grammar: 'ws', framing: 'wide' };
  }
  return { grammar: 'ms', framing: 'medium' };
}

function inferTransition(text: string, fallback: FilmTransitionKind): FilmTransitionKind {
  const lower = text.toLowerCase();
  if (lower.includes('whip') || lower.includes('chase')) return 'whip_pan';
  if (lower.includes('dissolve') || lower.includes('fade')) return 'dissolve';
  if (lower.includes('black') || lower.includes('end')) return 'dip_to_black';
  if (lower.includes('iris')) return 'iris_wipe';
  if (lower.includes('flash') || lower.includes('impact')) return 'flash_impact';
  if (lower.includes('match')) return 'match_cut';
  return fallback;
}

function splitPromptIntoSceneChunks(prompt: string): string[] {
  const trimmed = prompt.trim();
  if (!trimmed) {
    return ['Scene 1: Opening establishing shot on golden hill.'];
  }

  // Explicit separators: --- or === or [SCENE] or newline-prefixed Scene N / INT. / EXT.
  const explicitBlocks = trimmed
    .split(/\n\s*(?:---|===|\[scene[^\]]*\]|#{1,3}\s*scene\b)/i)
    .map((s) => s.trim())
    .filter(Boolean);

  if (explicitBlocks.length > 1) {
    return explicitBlocks;
  }

  // Try splitting on lines starting with "Scene <n>" or "INT." / "EXT."
  const headingLines = trimmed
    .split(/\n(?=(?:scene\s+\d+|int\.|ext\.)\b)/i)
    .map((s) => s.trim())
    .filter(Boolean);

  if (headingLines.length > 1) {
    return headingLines;
  }

  // Fallback: double-newline paragraphs as scenes
  const paragraphs = trimmed
    .split(/\n{2,}/)
    .map((s) => s.trim())
    .filter(Boolean);

  return paragraphs.length > 0 ? paragraphs : [trimmed];
}

function extractDialogueLines(chunk: string): string[] {
  const lines: string[] = [];
  const rawLines = chunk.split(/\r?\n/);
  for (const raw of rawLines) {
    const line = raw.trim();
    if (!line) continue;
    // Match quoted dialogue or "SPEAKER: line"
    const quoteMatch = line.match(/"([^"]{2,240})"/);
    if (quoteMatch) {
      lines.push(quoteMatch[1].trim());
      continue;
    }
    const colonMatch = line.match(/^[A-Za-z0-9 _-]{2,24}:\s+(.+)$/);
    if (colonMatch && !/^scene\s+\d+$/i.test(line.split(':')[0].trim())) {
      lines.push(colonMatch[1].trim());
    }
  }
  return lines;
}

function buildShot(
  sceneSeed: number,
  sceneIdx: number,
  shotIdx: number,
  partial: Partial<FilmShot>,
  sceneText: string,
  cast: readonly FilmActor[],
): FilmShot {
  const shotSeed = hashStringFnv1a(`${sceneSeed}:shot:${shotIdx}:${partial.title ?? ''}`, sceneIdx + shotIdx);
  const emotion = partial.emotion ?? inferEmotion(sceneText);
  const action = partial.action ?? inferAction(sceneText, emotion);
  const { grammar, framing } = inferShotGrammar(partial.title ?? sceneText, shotIdx);
  const resolvedFraming = partial.framing ?? framing;
  const durationSec = round3(clamp(partial.durationSec ?? (partial.dialogue ? 3.2 : 2.6), 1.2, 10));
  const timingMode: ShotTimingMode = partial.timingMode ?? 'on2s-12fps';

  const defaultMotionPath =
    shotIdx % 2 === 0
      ? [
          { x: 0.35, y: 0.78 },
          { x: 0.55, y: 0.76 },
        ]
      : [
          { x: 0.55, y: 0.76 },
          { x: 0.65, y: 0.78 },
        ];

  let actorTracks = partial.actorTracks;
  if (!actorTracks && cast.length > 1) {
    const builtTracks: Record<string, ShotActorTrack> = {};
    cast.forEach((actor, idx) => {
      const baseX = clamp(0.25 + (idx / Math.max(1, cast.length - 1)) * 0.5, 0.15, 0.85);
      builtTracks[actor.id] = {
        actorId: actor.id,
        action: idx === 0 ? action : 'idle-breathe',
        emotion: idx === 0 ? emotion : 'neutral',
        motionPath: [
          { x: round3(baseX), y: 0.78 },
          { x: round3(clamp(baseX + (idx === 0 ? 0.08 : -0.03), 0.1, 0.9)), y: 0.77 },
        ],
        lookAtActorId: idx === 0 ? cast[1]?.id ?? null : cast[0]?.id ?? null,
        dialogue: idx === 0 ? partial.dialogue ?? '' : '',
      };
    });
    actorTracks = builtTracks;
  }

  return {
    id: partial.id ?? toHexId(`sc${sceneIdx + 1}-sh${shotIdx + 1}`, shotSeed),
    title: partial.title ?? `Shot ${shotIdx + 1}`,
    durationSec,
    framing: resolvedFraming,
    shotSize: partial.shotSize,
    shotGrammar: partial.shotGrammar ?? grammar,
    timingMode,
    snapHoldMode: partial.snapHoldMode,
    motionPathProfile: partial.motionPathProfile ?? 'easeInOut',
    action,
    universalAction: partial.universalAction,
    emotion,
    prop: partial.prop ?? inferProp(sceneText),
    headAngleX: clamp(partial.headAngleX ?? (shotIdx % 2 === 0 ? 12 : -10), -35, 35),
    viewYawDeg: partial.viewYawDeg,
    motionPath: partial.motionPath && partial.motionPath.length > 0 ? partial.motionPath : defaultMotionPath,
    lookAt: partial.lookAt ?? null,
    dialogue: partial.dialogue ?? '',
    voiceTrack: partial.voiceTrack ?? null,
    mocapTrack: partial.mocapTrack ?? null,
    actorTracks,
    lightningAtSec: partial.lightningAtSec ?? null,
    worldOverride: partial.worldOverride,
    camera: partial.camera ?? createDefaultCamera(resolvedFraming),
    transition: partial.transition ?? 'cut',
    beatEvents: partial.beatEvents,
    sceneColliders: partial.sceneColliders,
    seed: partial.seed ?? shotSeed,
  };
}

function countSceneVoiceCues(shots: readonly FilmShot[]): number {
  let count = 0;
  for (const shot of shots) {
    if (shot.dialogue && shot.dialogue.trim().length > 0) {
      count += 1;
    }
    if (shot.actorTracks) {
      for (const track of Object.values(shot.actorTracks)) {
        if (track.dialogue && track.dialogue.trim().length > 0) {
          // Avoid double-counting if track[0] mirrors shot.dialogue identically
          if (track.dialogue.trim() !== shot.dialogue.trim()) {
            count += 1;
          }
        }
      }
    }
  }
  return count;
}

function truncateText(text: string, maxChars: number): string {
  if (maxChars <= 0) return '';
  if (text.length <= maxChars) return text;
  if (maxChars <= 3) return text.slice(0, maxChars);
  return `${text.slice(0, maxChars - 3)}...`;
}

function truncateOptionalTextProps<T extends object>(
  obj: T,
  keys: readonly string[],
  maxChars: number,
): T {
  let updated: Record<string, unknown> | null = null;
  const record = obj as Record<string, unknown>;
  for (const key of keys) {
    const val = record[key];
    if (typeof val === 'string' && val.length > maxChars) {
      if (!updated) {
        updated = { ...record };
      }
      updated[key] = truncateText(val, maxChars);
    }
  }
  return (updated as T | null) ?? obj;
}

function truncateActorTracksDialogue(
  actorTracks: FilmShot['actorTracks'],
  maxChars: number,
): FilmShot['actorTracks'] {
  if (!actorTracks) return actorTracks;
  let changed = false;
  const nextTracks: Record<string, ShotActorTrack> = {};
  for (const [id, track] of Object.entries(actorTracks)) {
    if (typeof track.dialogue === 'string' && track.dialogue.length > maxChars) {
      changed = true;
      nextTracks[id] = { ...track, dialogue: truncateText(track.dialogue, maxChars) };
    } else {
      nextTracks[id] = track;
    }
  }
  return changed ? nextTracks : actorTracks;
}

function finalizePlanWithBytes(plan: MultiSceneDirectorPlan): {
  plan: MultiSceneDirectorPlan;
  bytes: number;
} {
  const initialBytes = estimateUtf8Bytes(JSON.stringify(plan));
  const withBytes: MultiSceneDirectorPlan = { ...plan, estimatedRecipeBytes: initialBytes };
  const actualBytes = estimateUtf8Bytes(JSON.stringify(withBytes));
  if (actualBytes === initialBytes) {
    return { plan: withBytes, bytes: actualBytes };
  }
  return {
    plan: { ...plan, estimatedRecipeBytes: actualBytes },
    bytes: actualBytes,
  };
}

function withKeptShots(scene: MultiSceneEntry, shots: FilmShot[]): MultiSceneEntry {
  const durationSec = round3(shots.reduce((acc, s) => acc + s.durationSec, 0));
  return {
    ...scene,
    shots,
    durationSec,
    endGlobalSec: round3(scene.startGlobalSec + durationSec),
    voiceCueCount: countSceneVoiceCues(shots),
  };
}

function enforceRecipeSizeCeiling(plan: MultiSceneDirectorPlan): MultiSceneDirectorPlan {
  const pass0 = finalizePlanWithBytes(plan);
  if (pass0.bytes <= RECIPE_JSON_MAX_BYTES) {
    return pass0.plan;
  }

  // Deterministic compaction pass 1: strip heavy optional tracks (mocap/voiceTrack frames)
  // and truncate dialogue + actorTracks[id].dialogue to 240 chars.
  const compactedScenes = plan.scenes.map((scene) => ({
    ...scene,
    shots: scene.shots.map((shot) => ({
      ...shot,
      mocapTrack: null,
      voiceTrack: null,
      dialogue: truncateText(shot.dialogue, 240),
      actorTracks: truncateActorTracksDialogue(shot.actorTracks, 240),
    })),
  }));

  const pass1Base: MultiSceneDirectorPlan = {
    ...plan,
    scenes: compactedScenes,
  };
  const pass1 = finalizePlanWithBytes(pass1Base);
  if (pass1.bytes <= RECIPE_JSON_MAX_BYTES) {
    return pass1.plan;
  }

  // Deterministic compaction pass 2: cap scenes from the tail until within 2 MiB ceiling.
  // Use binary search over kept scene count [1..N-1] to avoid O(N) large serializations.
  if (pass1Base.scenes.length > 1) {
    let lo = 1;
    let hi = pass1Base.scenes.length - 1;
    let best: MultiSceneDirectorPlan | null = null;

    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const keptScenes = pass1Base.scenes.slice(0, mid);
      const candidate = finalizePlanWithBytes({
        ...pass1Base,
        scenes: keptScenes,
        totalDurationSec: round3(keptScenes.reduce((acc, s) => acc + s.durationSec, 0)),
      });
      if (candidate.bytes <= RECIPE_JSON_MAX_BYTES) {
        best = candidate.plan;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }

    if (best) {
      return best;
    }
  }

  // Deterministic compaction pass 3: single scene still exceeds 2 MiB.
  // Progressively trim shots from the tail (down to at least 1 shot).
  let singleScene = pass1Base.scenes[0];
  if (!singleScene) {
    return finalizePlanWithBytes({
      ...pass1Base,
      scenes: [],
      totalDurationSec: 0,
    }).plan;
  }

  if (singleScene.shots.length > 1) {
    let lo = 1;
    let hi = singleScene.shots.length - 1;
    let best: MultiSceneDirectorPlan | null = null;

    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const updatedScene = withKeptShots(singleScene, singleScene.shots.slice(0, mid));
      const candidate = finalizePlanWithBytes({
        ...pass1Base,
        scenes: [updatedScene],
        totalDurationSec: updatedScene.durationSec,
      });
      if (candidate.bytes <= RECIPE_JSON_MAX_BYTES) {
        best = candidate.plan;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }

    if (best) {
      return best;
    }

    singleScene = withKeptShots(singleScene, singleScene.shots.slice(0, 1));
  }

  // Further truncate dialogue, title, and optional runtime cameraNotes/prompt fields on the remaining shot/scene
  let currentPlan: MultiSceneDirectorPlan = {
    ...pass1Base,
    scenes: [singleScene],
    totalDurationSec: singleScene.durationSec,
  };

  for (const textLimit of [120, 64, 16, 0]) {
    const compactedSceneBase = truncateOptionalTextProps(
      {
        ...currentPlan.scenes[0],
        title: truncateText(currentPlan.scenes[0].title, Math.max(textLimit, 16)),
        shots: currentPlan.scenes[0].shots.map((shot) =>
          truncateOptionalTextProps(
            {
              ...shot,
              title: truncateText(shot.title, Math.max(textLimit, 16)),
              dialogue: truncateText(shot.dialogue, textLimit),
              actorTracks: truncateActorTracksDialogue(shot.actorTracks, textLimit),
            },
            ['cameraNotes', 'prompt'],
            textLimit,
          ),
        ),
      },
      ['cameraNotes', 'prompt'],
      textLimit,
    );
    const compactedScene = withKeptShots(compactedSceneBase, compactedSceneBase.shots);
    const candidate = finalizePlanWithBytes({
      ...currentPlan,
      title: truncateText(currentPlan.title, Math.max(textLimit, 16)),
      scenes: [compactedScene],
      totalDurationSec: compactedScene.durationSec,
    });
    currentPlan = candidate.plan;
    if (candidate.bytes <= RECIPE_JSON_MAX_BYTES) {
      return currentPlan;
    }
  }

  // Last-resort structural compaction on the single remaining shot/world if still oversized
  const strippedShot: FilmShot = {
    ...currentPlan.scenes[0].shots[0],
    motionPath: currentPlan.scenes[0].shots[0].motionPath.slice(0, 2),
    beatEvents: undefined,
    sceneColliders: undefined,
    worldOverride: undefined,
    actorTracks: undefined,
  };
  const strippedScene = withKeptShots(currentPlan.scenes[0], [strippedShot]);
  const strippedCandidate = finalizePlanWithBytes({
    ...currentPlan,
    scenes: [strippedScene],
    totalDurationSec: strippedScene.durationSec,
  });
  if (strippedCandidate.bytes <= RECIPE_JSON_MAX_BYTES) {
    return strippedCandidate.plan;
  }

  const minimalWorldScene: MultiSceneEntry = {
    ...strippedScene,
    world: {
      ...strippedScene.world,
      customBgBlobKey: null,
      decomposedBg: null,
    },
  };
  return finalizePlanWithBytes({
    ...strippedCandidate.plan,
    scenes: [minimalWorldScene],
    totalDurationSec: minimalWorldScene.durationSec,
  }).plan;
}

// ---------------------------------------------------------------------------
// 1. Multi-Scene Compilation
// ---------------------------------------------------------------------------

export function compileMultiSceneDirectorPlan(
  input: string | readonly MultiSceneSpecInput[],
  options: CompileMultiSceneOptions = {},
): MultiSceneDirectorPlan {
  const rawCast: FilmActor[] = [];
  if (options.baseActor) {
    rawCast.push(options.baseActor);
  }
  if (options.cast) {
    for (const member of options.cast) {
      if (!rawCast.some((existing) => existing.id === member.id)) {
        rawCast.push(member);
      }
    }
  }
  if (rawCast.length === 0) {
    rawCast.push({
      id: 'actor-lead',
      name: 'Lead Actor',
      sourceBlobKey: null,
      sourceW: 512,
      sourceH: 512,
      styleDna: DEFAULT_STYLE_DNA,
      rigidHeadEndY: 0.34,
      secondaryPhysics: true,
    });
  }

  const specs: MultiSceneSpecInput[] =
    typeof input === 'string'
      ? splitPromptIntoSceneChunks(input).map((chunk, idx) => ({
          title: `Scene ${idx + 1}`,
          prompt: chunk,
          dialogueLines: extractDialogueLines(chunk),
        }))
      : input.length > 0
        ? [...input]
        : [{ title: 'Scene 1', prompt: 'Opening establishing scene.' }];

  const signature = JSON.stringify({
    title: options.title ?? '',
    specs: specs.map((s) => ({ id: s.sceneId ?? '', t: s.title ?? '', p: s.prompt ?? '' })),
    castIds: rawCast.map((a) => a.id),
  });
  const planSeed = hashStringFnv1a(signature);
  const planId = options.planId ?? toHexId('plan', planSeed);
  const planTitle =
    options.title?.trim() ||
    (typeof input === 'string' ? input.split(/\r?\n/)[0]?.trim().slice(0, 64) || 'Multi-Scene Film' : 'Multi-Scene Film');

  const scenes: MultiSceneEntry[] = [];
  let cursorSec = 0;

  for (let i = 0; i < specs.length; i++) {
    const spec = specs[i];
    const sceneText = `${spec.title ?? ''} ${spec.prompt ?? ''}`.trim();
    const sceneSeed = hashStringFnv1a(`${planSeed}:scene:${i}:${sceneText}`, i);
    const sceneId = spec.sceneId ?? toHexId(`scene-${i + 1}`, sceneSeed);
    const title = spec.title?.trim() || `Scene ${i + 1}`;

    const inferredSet = spec.setId ?? spec.world?.setId ?? options.defaultWorld?.setId ?? inferWorldSetId(sceneText);
    const inferredTod = spec.world?.timeOfDay ?? options.defaultWorld?.timeOfDay ?? inferTimeOfDay(sceneText, inferredSet);
    const inferredWeather = spec.world?.weather ?? options.defaultWorld?.weather ?? inferWeather(sceneText, inferredSet);

    const world = createDefaultWorld({
      ...options.defaultWorld,
      ...spec.world,
      setId: inferredSet,
      timeOfDay: inferredTod,
      weather: inferredWeather,
    });

    const dialogueLines = spec.dialogueLines ? [...spec.dialogueLines] : extractDialogueLines(sceneText);
    const partialShots: Partial<FilmShot>[] =
      spec.shots && spec.shots.length > 0
        ? [...spec.shots]
        : dialogueLines.length > 0
          ? dialogueLines.map((line, dIdx) => ({
              title: dIdx === 0 ? `${title} — Establishing` : `${title} — Beat ${dIdx + 1}`,
              dialogue: line,
              durationSec: clamp(1.8 + line.split(/\s+/).length * 0.28, 2.0, 6.5),
            }))
          : [
              {
                title: `${title} — Establishing`,
                durationSec: spec.durationSec ? clamp(spec.durationSec * 0.55, 1.5, 6) : 2.8,
              },
              {
                title: `${title} — Action`,
                durationSec: spec.durationSec ? clamp(spec.durationSec * 0.45, 1.5, 6) : 2.4,
              },
            ];

    const shots = partialShots.map((ps, sIdx) => buildShot(sceneSeed, i, sIdx, ps, sceneText, rawCast));
    const durationSec = round3(shots.reduce((acc, s) => acc + s.durationSec, 0));
    const startGlobalSec = round3(cursorSec);
    const endGlobalSec = round3(startGlobalSec + durationSec);
    cursorSec = endGlobalSec;

    const entryTransition: FilmTransitionKind =
      spec.entryTransition ?? (i === 0 ? 'dissolve' : inferTransition(sceneText, 'cut'));
    const exitTransition: FilmTransitionKind =
      spec.exitTransition ?? (i === specs.length - 1 ? 'dip_to_black' : inferTransition(sceneText, 'dissolve'));

    scenes.push({
      sceneIndex: i,
      sceneId,
      title,
      world,
      shots,
      entryTransition,
      exitTransition,
      durationSec,
      startGlobalSec,
      endGlobalSec,
      preSynthLeadMs: DEFAULT_PRE_SYNTH_LEAD_MS,
      scoreEmotion: spec.scoreEmotion ?? inferEmotion(sceneText),
      voiceCueCount: countSceneVoiceCues(shots),
    });
  }

  const basePlan: MultiSceneDirectorPlan = {
    planId,
    title: planTitle,
    scenes,
    totalDurationSec: round3(cursorSec),
    castCount: rawCast.length,
    estimatedRecipeBytes: 0,
  };

  return enforceRecipeSizeCeiling(basePlan);
}

export function compileMultiSceneFromPrompt(
  prompt: string,
  baseActor?: FilmActor,
  cast?: readonly FilmActor[],
): MultiSceneDirectorPlan {
  return compileMultiSceneDirectorPlan(prompt, {
    baseActor,
    cast,
  });
}

// ---------------------------------------------------------------------------
// 2. Cross-Scene Continuity & SceneBoundaryState Handoff
// ---------------------------------------------------------------------------

function createNeutralPose(groundX: number, groundY: number, facing: 1 | -1 = 1): ArticulatedPoseSnapshot {
  return {
    groundX: round3(clamp(groundX, 0.05, 0.95)),
    groundY: round3(clamp(groundY, 0.55, 0.94)),
    facing,
    hipLiftY: 0,
    squashY: 1,
    squashX: 1,
    torsoLeanRad: 0,
    chestCounterRad: 0,
    headTiltRad: 0,
    headTurnX: 0,
    leftArmAngle: 0.1,
    rightArmAngle: -0.1,
    leftLegStride: 0,
    rightLegStride: 0,
    leftFootLift: 0,
    rightFootLift: 0,
    viewYawRad: facing === 1 ? 0 : Math.PI,
  };
}

export function createInitialSceneBoundaryState(cast: readonly FilmActor[]): SceneBoundaryState {
  const prevShotEndPoseByActor: Record<string, ArticulatedPoseSnapshot> = {};
  const depthOrderTieBreak: string[] = [];

  const count = cast.length;
  for (let i = 0; i < count; i++) {
    const actor = cast[i];
    if (!actor || !actor.id) continue;
    if (!depthOrderTieBreak.includes(actor.id)) {
      depthOrderTieBreak.push(actor.id);
    }
    const groundX = count <= 1 ? 0.5 : 0.25 + (i / (count - 1)) * 0.5;
    const facing: 1 | -1 = i % 2 === 0 ? 1 : -1;
    prevShotEndPoseByActor[actor.id] = createNeutralPose(groundX, 0.78, facing);
  }

  const seed = hashStringFnv1a(depthOrderTieBreak.join('|') || 'empty-cast');
  return {
    sceneIdx: 0,
    sceneSeed: seed,
    prevShotEndPoseByActor,
    propContinuity: {},
    depthOrderTieBreak,
  };
}

function poseFromMotionAndAction(
  prevPose: ArticulatedPoseSnapshot | undefined,
  motionPath: readonly { x: number; y: number }[],
  action: FilmActionId,
  emotion: FilmEmotionId,
  viewYawDeg?: number,
): ArticulatedPoseSnapshot {
  const lastPt = motionPath.length > 0 ? motionPath[motionPath.length - 1] : undefined;
  const firstPt = motionPath.length > 1 ? motionPath[motionPath.length - 2] : undefined;

  const groundX = lastPt ? clamp(lastPt.x, 0.05, 0.95) : prevPose?.groundX ?? 0.5;
  const groundY = lastPt ? clamp(lastPt.y, 0.55, 0.94) : prevPose?.groundY ?? 0.78;

  let facing: 1 | -1 = prevPose?.facing ?? 1;
  if (lastPt && firstPt && Math.abs(lastPt.x - firstPt.x) > 0.005) {
    facing = lastPt.x >= firstPt.x ? 1 : -1;
  } else if (typeof viewYawDeg === 'number' && Number.isFinite(viewYawDeg)) {
    facing = Math.abs(viewYawDeg) > 90 ? -1 : 1;
  }

  const torsoLeanRad =
    action === 'run' ? 0.22 * facing : action === 'walk-tired' || emotion === 'tired' ? 0.12 * facing : 0.03 * facing;
  const headTiltRad = emotion === 'surprised' ? -0.1 : emotion === 'tired' ? 0.14 : 0;
  const viewYawRad =
    typeof viewYawDeg === 'number' && Number.isFinite(viewYawDeg)
      ? round3((viewYawDeg * Math.PI) / 180)
      : prevPose?.viewYawRad ?? (facing === 1 ? 0 : Math.PI);

  return {
    groundX: round3(groundX),
    groundY: round3(groundY),
    facing,
    hipLiftY: action === 'jump-joy' ? 0.04 : 0,
    squashY: action === 'jump-joy' ? 1.04 : 1,
    squashX: action === 'jump-joy' ? 0.96 : 1,
    torsoLeanRad: round3(torsoLeanRad),
    chestCounterRad: round3(-torsoLeanRad * 0.4),
    headTiltRad: round3(headTiltRad),
    headTurnX: 0,
    leftArmAngle: action === 'wave' ? -0.7 : 0.12,
    rightArmAngle: action === 'wave' ? 0.85 : -0.12,
    leftLegStride: action === 'run' ? 0.25 : 0.04,
    rightLegStride: action === 'run' ? -0.25 : -0.04,
    leftFootLift: 0,
    rightFootLift: 0,
    viewYawRad,
  };
}

function toCatalogPropId(prop: FilmPropId | CatalogPropId | undefined): CatalogPropId | null {
  if (!prop || prop === 'none') return null;
  return prop;
}

export function advanceSceneBoundaryState(
  prev: SceneBoundaryState,
  completedScene: MultiSceneEntry,
): SceneBoundaryState {
  const nextPoseByActor: Record<string, ArticulatedPoseSnapshot> = { ...prev.prevShotEndPoseByActor };
  const nextProps: Record<string, ExtendedPropContinuitySnapshot> = { ...prev.propContinuity };
  const tieBreakSet = [...prev.depthOrderTieBreak];

  const lastShot =
    completedScene.shots.length > 0 ? completedScene.shots[completedScene.shots.length - 1] : undefined;

  if (lastShot) {
    if (lastShot.actorTracks && Object.keys(lastShot.actorTracks).length > 0) {
      for (const [actorId, track] of Object.entries(lastShot.actorTracks)) {
        if (!tieBreakSet.includes(actorId)) {
          tieBreakSet.push(actorId);
        }
        const endPose = poseFromMotionAndAction(
          nextPoseByActor[actorId],
          track.motionPath,
          track.action,
          track.emotion,
          track.viewYawDeg,
        );
        nextPoseByActor[actorId] = endPose;

        const propId = toCatalogPropId(track.propId ?? track.prop);
        if (propId) {
          const socket: PropSocketId = track.propSocket ?? 'hand_r';
          nextProps[propId] = {
            propId,
            ownerActorId: actorId,
            socket,
            worldX: endPose.groundX,
            worldY: endPose.groundY,
            worldZ: 0,
            vx: 0,
            vy: 0,
            rotRad: 0,
            tCatchSec: null,
            attachAlpha: 1,
          };
        }
      }
    } else {
      const existingActorIds = Object.keys(nextPoseByActor);
      const primaryId = existingActorIds[0] ?? 'actor-lead';
      if (!tieBreakSet.includes(primaryId)) {
        tieBreakSet.push(primaryId);
      }
      const endPose = poseFromMotionAndAction(
        nextPoseByActor[primaryId],
        lastShot.motionPath,
        lastShot.action,
        lastShot.emotion,
        lastShot.viewYawDeg,
      );
      nextPoseByActor[primaryId] = endPose;

      const propId = toCatalogPropId(lastShot.prop);
      if (propId) {
        nextProps[propId] = {
          propId,
          ownerActorId: primaryId,
          socket: 'hand_r',
          worldX: endPose.groundX,
          worldY: endPose.groundY,
          worldZ: 0,
          vx: 0,
          vy: 0,
          rotRad: 0,
          tCatchSec: null,
          attachAlpha: 1,
        };
      }
    }

    // Apply explicit prop beat events from the completed scene in chronological order
    for (const shot of completedScene.shots) {
      if (!shot.beatEvents) continue;
      for (const beat of shot.beatEvents) {
        if (!beat.propSpec) continue;
        const { propId, op, socket, targetActorId } = beat.propSpec;
        if (propId === 'none') continue;
        const owner = op === 'drop' ? null : op === 'handover' && targetActorId ? targetActorId : beat.actorId;
        const ownerPose = owner ? nextPoseByActor[owner] : undefined;
        nextProps[propId] = {
          propId,
          ownerActorId: owner,
          socket,
          worldX: ownerPose?.groundX ?? nextProps[propId]?.worldX ?? 0.5,
          worldY: ownerPose?.groundY ?? nextProps[propId]?.worldY ?? 0.78,
          worldZ: 0,
          vx: beat.propSpec.throwVelocityNorm?.x ?? 0,
          vy: beat.propSpec.throwVelocityNorm?.y ?? 0,
          rotRad: 0,
          tCatchSec: op === 'catch' ? beat.endSec : null,
          attachAlpha: op === 'drop' ? 0 : 1,
        };
      }
    }
  }

  // Deterministic depth-order tie-break: sort by groundY ascending, then previous tie-break index
  const prevIndexMap = new Map<string, number>();
  tieBreakSet.forEach((id, idx) => prevIndexMap.set(id, idx));

  const depthOrderTieBreak = [...tieBreakSet].sort((a, b) => {
    const ya = nextPoseByActor[a]?.groundY ?? 0.78;
    const yb = nextPoseByActor[b]?.groundY ?? 0.78;
    if (Math.abs(ya - yb) > 1e-4) {
      return ya - yb;
    }
    return (prevIndexMap.get(a) ?? 0) - (prevIndexMap.get(b) ?? 0);
  });

  const nextSceneIdx = Math.max(prev.sceneIdx + 1, completedScene.sceneIndex + 1);
  const nextSeed = hashStringFnv1a(`${prev.sceneSeed}:${completedScene.sceneId}:${nextSceneIdx}`, nextSceneIdx);

  return {
    sceneIdx: nextSceneIdx,
    sceneSeed: nextSeed,
    prevShotEndPoseByActor: nextPoseByActor,
    propContinuity: nextProps,
    depthOrderTieBreak,
  };
}

export function resolveMultiSceneAtGlobalTime(
  plan: MultiSceneDirectorPlan,
  globalSec: number,
): MultiSceneTimeResolution {
  if (plan.scenes.length === 0) {
    const fallbackScene: MultiSceneEntry = {
      sceneIndex: 0,
      sceneId: 'scene-fallback',
      title: 'Fallback Scene',
      world: createDefaultWorld(),
      shots: [],
      entryTransition: 'cut',
      exitTransition: 'cut',
      durationSec: 0,
      startGlobalSec: 0,
      endGlobalSec: 0,
      preSynthLeadMs: DEFAULT_PRE_SYNTH_LEAD_MS,
      scoreEmotion: 'neutral',
      voiceCueCount: 0,
    };
    return {
      sceneIndex: 0,
      scene: fallbackScene,
      sceneLocalSec: 0,
      upcomingPreSynthSceneIndex: null,
    };
  }

  const safeTime = !Number.isFinite(globalSec) || globalSec < 0 ? 0 : Math.min(globalSec, plan.totalDurationSec);

  let activeIdx = plan.scenes.length - 1;
  for (let i = 0; i < plan.scenes.length; i++) {
    const s = plan.scenes[i];
    if (safeTime >= s.startGlobalSec && safeTime < s.endGlobalSec) {
      activeIdx = i;
      break;
    }
  }

  const activeScene = plan.scenes[activeIdx];
  const sceneLocalSec = round3(clamp(safeTime - activeScene.startGlobalSec, 0, activeScene.durationSec));

  let upcomingPreSynthSceneIndex: number | null = null;
  const nextScene = plan.scenes[activeIdx + 1];
  if (nextScene) {
    const leadSec = nextScene.preSynthLeadMs / 1000;
    if (safeTime >= nextScene.startGlobalSec - leadSec && safeTime < nextScene.startGlobalSec) {
      upcomingPreSynthSceneIndex = nextScene.sceneIndex;
    }
  }

  return {
    sceneIndex: activeIdx,
    scene: activeScene,
    sceneLocalSec,
    upcomingPreSynthSceneIndex,
  };
}

// ---------------------------------------------------------------------------
// 3. 750 ms Pre-Synth Schedule Builder
// ---------------------------------------------------------------------------

export function buildPreSynthCueSchedule(
  plan: MultiSceneDirectorPlan,
  lookaheadMs: number = DEFAULT_PRE_SYNTH_LEAD_MS,
): PreSynthAudioCue[] {
  const safeLookaheadMs =
    typeof lookaheadMs === 'number' && Number.isFinite(lookaheadMs) ? Math.max(0, lookaheadMs) : DEFAULT_PRE_SYNTH_LEAD_MS;
  const lookaheadSec = safeLookaheadMs / 1000;

  const cues: PreSynthAudioCue[] = [];

  for (const scene of plan.scenes) {
    // Score cue at scene boundary
    cues.push({
      cueId: `${scene.sceneId}:score:0`,
      kind: 'score',
      sceneIndex: scene.sceneIndex,
      sceneId: scene.sceneId,
      shotIndex: 0,
      shotId: scene.shots[0]?.id ?? null,
      actorId: null,
      text: `score:${scene.scoreEmotion}`,
      emotion: scene.scoreEmotion,
      cueStartSec: round3(scene.startGlobalSec),
      cueEndSec: round3(scene.endGlobalSec),
      triggerGlobalSec: round3(Math.max(0, scene.startGlobalSec - lookaheadSec)),
      lookaheadMs: safeLookaheadMs,
    });

    // Dialogue cues across shots
    let shotCursorSec = scene.startGlobalSec;
    for (let sIdx = 0; sIdx < scene.shots.length; sIdx++) {
      const shot = scene.shots[sIdx];
      const shotStart = round3(shotCursorSec);
      const shotEnd = round3(shotCursorSec + shot.durationSec);
      shotCursorSec = shotEnd;

      const mainDialogue = shot.dialogue?.trim() ?? '';
      if (mainDialogue.length > 0) {
        cues.push({
          cueId: `${scene.sceneId}:${shot.id}:dialogue:main`,
          kind: 'dialogue',
          sceneIndex: scene.sceneIndex,
          sceneId: scene.sceneId,
          shotIndex: sIdx,
          shotId: shot.id,
          actorId: shot.actorTracks ? Object.keys(shot.actorTracks)[0] ?? null : null,
          text: mainDialogue,
          emotion: shot.emotion,
          cueStartSec: shotStart,
          cueEndSec: shotEnd,
          triggerGlobalSec: round3(Math.max(0, shotStart - lookaheadSec)),
          lookaheadMs: safeLookaheadMs,
        });
      }

      if (shot.actorTracks) {
        for (const [actorId, track] of Object.entries(shot.actorTracks)) {
          const trackDialogue = track.dialogue?.trim() ?? '';
          if (trackDialogue.length > 0 && trackDialogue !== mainDialogue) {
            cues.push({
              cueId: `${scene.sceneId}:${shot.id}:dialogue:${actorId}`,
              kind: 'dialogue',
              sceneIndex: scene.sceneIndex,
              sceneId: scene.sceneId,
              shotIndex: sIdx,
              shotId: shot.id,
              actorId,
              text: trackDialogue,
              emotion: track.emotion,
              cueStartSec: shotStart,
              cueEndSec: shotEnd,
              triggerGlobalSec: round3(Math.max(0, shotStart - lookaheadSec)),
              lookaheadMs: safeLookaheadMs,
            });
          }
        }
      }
    }
  }

  cues.sort((a, b) => {
    if (a.triggerGlobalSec !== b.triggerGlobalSec) return a.triggerGlobalSec - b.triggerGlobalSec;
    if (a.cueStartSec !== b.cueStartSec) return a.cueStartSec - b.cueStartSec;
    if (a.sceneIndex !== b.sceneIndex) return a.sceneIndex - b.sceneIndex;
    if (a.shotIndex !== b.shotIndex) return a.shotIndex - b.shotIndex;
    return a.kind === b.kind ? a.cueId.localeCompare(b.cueId) : a.kind === 'score' ? -1 : 1;
  });

  return cues;
}

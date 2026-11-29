import type { CelFrame, StudioProject } from '../types/studio';
import { makeId } from './db';

export const STARTER_NOTES_16: readonly string[] = [
  'Hazırlık (Nişan)',
  'Geri Çekme',
  'Fırlatma!',
  '',
  'Yükseliş',
  '',
  'Tepe Kavis',
  'Döngü Girişi',
  '',
  'Ters Süzülüş',
  '',
  'Loop Çıkışı',
  '',
  'Rüzgar Hızı',
  '',
  'Ufka Süzülüş',
];

const STARTER_PROJECT_NAMES = new Set(['Kağıt Uçak & Rüzgar', 'Paper Plane & Wind']);

/**
 * Determines whether a `StudioProject` is still an untouched auto-generated starter demo.
 * Recognizes both explicitly stamped `isUntouchedStarterDemo === true` projects AND legacy
 * unedited 16-frame (or <=12-frame) starter projects, while returning `false` the moment
 * the user draws, renames, edits notes, adds/removes frames or layers, or attaches rigs/audio/film/references.
 */
export function isUntouchedStarterProject(project: StudioProject | null | undefined): boolean {
  if (!project || typeof project !== 'object') return false;
  if (project.isUntouchedStarterDemo === false) return false;
  if (!STARTER_PROJECT_NAMES.has(project.name)) return false;

  if (
    project.filmGraph ||
    project.masterRig ||
    project.audio ||
    project.backgroundBlobKey ||
    (project.rigs && project.rigs.length > 0) ||
    (project.meshRigs && project.meshRigs.length > 0) ||
    (project.references && project.references.length > 0) ||
    (project.scenes && project.scenes.length > 1) ||
    (project.cameraKeyframes && project.cameraKeyframes.length > 0)
  ) {
    return false;
  }

  if (!Array.isArray(project.frames) || project.frames.length === 0 || project.frames.length > 16) {
    return false;
  }

  if (
    project.isUntouchedStarterDemo === undefined &&
    project.frames.length !== 16 &&
    project.frames.length > 12
  ) {
    return false;
  }

  if (
    project.createdAt &&
    project.updatedAt &&
    project.updatedAt !== project.createdAt
  ) {
    return false;
  }

  const isUnhydratedShell = project.starterPendingHydration === true;

  for (let i = 0; i < project.frames.length; i++) {
    const frame = project.frames[i];
    if (!frame || frame.hold !== 1 || frame.paperOriginalBlobKey || (frame.cameraShake ?? 0) > 0) {
      return false;
    }
    if (project.frames.length === 16 && (frame.note ?? '') !== STARTER_NOTES_16[i]) {
      return false;
    }
    if (isUnhydratedShell && frame.thumbKey !== null && frame.thumbKey !== undefined) {
      return false;
    }
    if (!Array.isArray(frame.layers) || frame.layers.length !== 3) {
      return false;
    }
    if (
      frame.layers[0]?.role !== 'rough' ||
      frame.layers[1]?.role !== 'color' ||
      frame.layers[2]?.role !== 'ink'
    ) {
      return false;
    }
    if (isUnhydratedShell && frame.layers.some((lyr) => lyr.blobKey !== null)) {
      return false;
    }
  }

  return true;
}

/**
 * 0ms Synchronous Starter Shell (Zero cold-boot PNG/IDB blocking!).
 * Hydrates full 16-frame cels cleanly in idle background or on-demand when opened in Draw/Export.
 */
export function createStarterFlipbookShellProject(): StudioProject {
  const W = 1280;
  const H = 720;
  const frames: CelFrame[] = STARTER_NOTES_16.map((note) => ({
    id: makeId('frm'),
    hold: 1,
    thumbKey: null,
    note,
    layers: [
      {
        id: makeId('lyr'),
        name: 'Eskiz (Mavi)',
        role: 'rough',
        visible: true,
        locked: false,
        opacity: 0.65,
        blendMode: 'source-over',
        blobKey: null,
      },
      {
        id: makeId('lyr'),
        name: 'Boya',
        role: 'color',
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'source-over',
        blobKey: null,
      },
      {
        id: makeId('lyr'),
        name: 'Mürekkep',
        role: 'ink',
        visible: true,
        locked: false,
        opacity: 1,
        blendMode: 'multiply',
        blobKey: null,
      },
    ],
  }));
  const sceneId = makeId('scn');
  const now = new Date().toISOString();
  return {
    id: makeId('prj'),
    name: 'Kağıt Uçak & Rüzgar',
    aspect: '16:9',
    width: W,
    height: H,
    fps: 12,
    paperColor: '#F7F3E9',
    paperStyle: 'bristol',
    paperGrain: 0.35,
    starterPendingHydration: true,
    isUntouchedStarterDemo: true,
    frames,
    scenes: [
      {
        id: sceneId,
        name: 'Sahne 1 · Tepe',
        frames,
        backgroundBlobKey: null,
        backgroundParallax: 0.35,
        cameraKeyframes: [],
        atmosphere: 'none',
      },
    ],
    activeSceneId: sceneId,
    backgroundBlobKey: null,
    backgroundParallax: 0.35,
    cameraKeyframes: [],
    atmosphere: 'none',
    rigs: [],
    meshRigs: [],
    audio: null,
    references: [],
    palette: ['#1C1917', '#E54D2E', '#2563EB', '#D99B26', '#16A34A', '#8B5E3C', '#EFE6D5'],
    recentColors: ['#1C1917', '#E54D2E', '#2563EB', '#D99B26'],
    createdAt: now,
    updatedAt: now,
  };
}

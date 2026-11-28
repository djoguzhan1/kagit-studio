import type { CelFrame, StudioProject } from '../types/studio';
import { makeId } from './db';

/**
 * 0ms Synchronous Starter Shell (Zero cold-boot PNG/IDB blocking!).
 * Hydrates full 16-frame cels cleanly in idle background or on-demand when opened in Draw/Export.
 */
export function createStarterFlipbookShellProject(): StudioProject {
  const W = 1280;
  const H = 720;
  const notes = [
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
  const frames: CelFrame[] = notes.map((note) => ({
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

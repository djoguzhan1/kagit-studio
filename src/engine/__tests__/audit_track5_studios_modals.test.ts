import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const memIdb = vi.hoisted(() => new Map<string, unknown>());

vi.mock('idb-keyval', () => ({
  get: async (k: string) => memIdb.get(k),
  set: async (k: string, v: unknown) => {
    memIdb.set(k, v);
  },
  del: async (k: string) => {
    memIdb.delete(k);
  },
  clear: async () => {
    memIdb.clear();
  },
  keys: async () => Array.from(memIdb.keys()),
}));

function createMockWebStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
}

Object.defineProperty(globalThis, 'localStorage', {
  value: createMockWebStorage(),
  configurable: true,
  writable: true,
});
Object.defineProperty(globalThis, 'sessionStorage', {
  value: createMockWebStorage(),
  configurable: true,
  writable: true,
});

import CharacterMasterModal from '../../components/rig/CharacterMasterModal';
import ExportModal, {
  framesHaveDrawableContent,
  projectHasDrawableContent,
} from '../../components/export/ExportModal';
import {
  computeShotSeekState,
  detectCreatureClassFromCanvas,
  formatPartsReadyBadge,
  formatUniversalActionLabel,
} from '../../components/film/FilmDirectorStudio';
import { samplePaperCornerColor } from '../../components/paper/PaperCameraStudio';
import {
  localizePinOrPartLabel,
  translate,
  translateFmt,
} from '../../i18n/translations';
import { createMasterRigFromFront } from '../../types/masterRig';
import {
  compileDirectorPromptToFilmGraph,
  computeFilmCameraState,
  evaluateCharacterPose25D,
} from '../film25dEngine';
import type { UniversalActionId } from '../universalCreatureRig';
import type { FilmShot } from '../../types/film';
import type { StudioProject } from '../../types/studio';
import { useStudioStore } from '../../store/useStudioStore';

interface NodeFsLike {
  readFileSync: (p: string, enc: string) => string;
}
interface NodePathLike {
  join: (...parts: string[]) => string;
  resolve: (...parts: string[]) => string;
}

let fsMod!: NodeFsLike;
let pathMod!: NodePathLike;
let SRC_ROOT = 'src';

const TRACK5_OWNED_FILES = [
  'components/rig/CharacterMasterModal.tsx',
  'components/film/FilmDirectorStudio.tsx',
  'components/puppet/PuppetStudio.tsx',
  'components/puppet/MeshWarpStage.tsx',
  'components/paper/PaperCameraStudio.tsx',
  'components/export/ExportModal.tsx',
] as const;

function readOwnedSource(rel: (typeof TRACK5_OWNED_FILES)[number]): string {
  return fsMod.readFileSync(pathMod.join(SRC_ROOT, rel), 'utf8').replace(/\r\n/g, '\n');
}

function makeMockRgbaCanvas(
  w: number,
  h: number,
  painter: (rgba: Uint8ClampedArray, w: number, h: number) => void
): HTMLCanvasElement {
  const rgba = new Uint8ClampedArray(w * h * 4);
  painter(rgba, w, h);
  return {
    width: w,
    height: h,
    getContext: () => ({
      getImageData: () => ({ data: rgba, width: w, height: h }),
    }),
  } as unknown as HTMLCanvasElement;
}

function makeTestProject(id: string, name: string, withDrawnBlob = false): StudioProject {
  const now = new Date().toISOString();
  return {
    id,
    name,
    aspect: '16:9',
    width: 1280,
    height: 720,
    fps: 12,
    paperColor: '#FAF6EE',
    paperGrain: 0.25,
    backgroundBlobKey: null,
    frames: [
      {
        id: `${id}-f0`,
        hold: 1,
        layers: [
          {
            id: `${id}-l0`,
            name: 'Mürekkep',
            role: 'ink',
            visible: true,
            locked: false,
            opacity: 1,
            blendMode: 'source-over',
            blobKey: withDrawnBlob ? `blob-${id}-ink` : null,
          },
        ],
      },
    ],
    rigs: [],
    meshRigs: [],
    audio: null,
    references: [],
    palette: ['#1E1A18'],
    createdAt: now,
    updatedAt: now,
  };
}

beforeAll(async () => {
  const fsSpec = `node:${'fs'}`;
  const pathSpec = `node:${'path'}`;
  fsMod = (await import(/* @vite-ignore */ fsSpec)) as NodeFsLike;
  pathMod = (await import(/* @vite-ignore */ pathSpec)) as NodePathLike;
  SRC_ROOT = pathMod.resolve('src');
});

beforeEach(() => {
  memIdb.clear();
  useStudioStore.setState({
    locale: 'tr',
    exportOpen: false,
  });
});

describe('Track 5 Studios & Modals Regression Gate', () => {
  describe('1. CharacterMasterModal fixes', () => {
    it('replaces all broken desk-ink classes with desk-text in source and rendered SSR output', () => {
      const src = readOwnedSource('components/rig/CharacterMasterModal.tsx');
      expect(src).not.toMatch(/desk-ink/);
      expect(src).toContain('text-desk-text');
      expect(src).toContain('hover:text-desk-text');

      const rig = createMasterRigFromFront('data:image/png;base64,AAAA', 'humanoid', 'TestHero');
      const html = renderToStaticMarkup(
        createElement(CharacterMasterModal, {
          open: true,
          initialRig: rig,
          onClose: () => {},
          onSave: () => {},
        })
      );
      expect(html).not.toContain('desk-ink');
      expect(html).toContain('text-desk-text');
    });

    it('reconciles draft.creatureClass with autoRigReport when not overridden, passes signal/locale to AI draft, opens BYOK on error, locks double-approve, and scopes bindToProjectHero', () => {
      const src = readOwnedSource('components/rig/CharacterMasterModal.tsx');

      // Creature class reconciliation + manual override tracking
      expect(src).toContain('userOverrodeCreatureRef');
      expect(src).toContain('rep.quality.detectedCreatureClass');
      expect(src).toContain('pack.autoRigReport.quality.detectedCreatureClass');
      expect(src).toContain('CREATURE_OPTIONS.find((o) => o.id === draft.creatureClass)');

      // AI Draft: signal + locale + cancel + BYOK auto-open + localized error
      expect(src).toContain('handleCancelAiDraft');
      expect(src).toContain('locale,');
      expect(src).toContain('signal,');
      expect(src).toContain('setShowByokInput(true)');
      expect(src).not.toContain("res.error || t('v4AiLimitNotice')");

      // AI Approve busy lock preventing concurrent double-click IDB writes
      expect(src).toContain('approvingAiRef.current');
      expect(src).toContain('disabled={approvingAi}');

      // Secondary actor scope + async save await
      expect(src).toContain('bindToProjectHero = true');
      expect(src).toContain('if (bindToProjectHero)');
      expect(src).toContain('await Promise.resolve(onSave(finalRig))');
    });
  });

  describe('2. FilmDirectorStudio fixes', () => {
    it('formats dynamic limb split count in TR & EN and localizes decomposed part tooltips', () => {
      const tTr = (k: Parameters<typeof translate>[1]) => translate('tr', k);
      const tEn = (k: Parameters<typeof translate>[1]) => translate('en', k);

      expect(formatPartsReadyBadge(6, tTr, 'tr')).toBe('6 Hareketli Parça Hazır');
      expect(formatPartsReadyBadge(6, tEn, 'en')).toBe('6 Movable Parts Ready');
      expect(formatPartsReadyBadge(1, tEn, 'en')).toBe('1 Movable Part Ready');
      expect(formatPartsReadyBadge(4, tEn, 'en')).toBe('4 Movable Parts Ready');
      expect(formatPartsReadyBadge(4, tTr, 'tr')).toBe('4 Hareketli Parça Hazır');

      expect(localizePinOrPartLabel('Gövde', 'en')).toBe('Torso');
      expect(localizePinOrPartLabel('Sol El', 'en')).toBe('Left Hand');

      const src = readOwnedSource('components/film/FilmDirectorStudio.tsx');
      expect(src).toContain('formatPartsReadyBadge(graph.actor.decomposed.parts.length, t, locale)');
      expect(src).toContain('localizePinOrPartLabel(pt.label, locale)');
    });

    it('localizes all 26 UniversalActionId buttons cleanly across TR & EN (no raw trot in TR) and localizes fallback actor name', () => {
      const actions: UniversalActionId[] = [
        'walk-natural',
        'trot',
        'gallop',
        'sprint',
        'sneak-tiptoe',
        'fly-flap',
        'soar-glide',
        'dive',
        'swim-cruise',
        'slither',
        'roll-drive',
        'sit-rest',
        'pounce-leap',
        'startle-jump',
        'roar-angry',
        'laugh-joy',
        'cry-sad',
        'talk-expressive',
        'listen-nod',
        'wave-greet',
        'turn-around-360',
        'pickup-prop',
        'hand-over-prop',
        'high-five-hug',
        'fall-comedic',
        'sleep-breathe',
      ];
      for (const act of actions) {
        const tr = formatUniversalActionLabel(act, 'tr');
        const en = formatUniversalActionLabel(act, 'en');
        expect(tr.length).toBeGreaterThan(1);
        expect(en.length).toBeGreaterThan(1);
        expect(tr).not.toContain('-');
        expect(en).not.toContain('-');
      }
      expect(formatUniversalActionLabel('trot', 'tr')).not.toMatch(/trot/i);
      expect(formatUniversalActionLabel('pounce-leap', 'tr')).not.toMatch(/pounce/i);

      const src = readOwnedSource('components/film/FilmDirectorStudio.tsx');
      expect(src).toContain("{ tr: 'Oyuncu', en: 'Actor' }[locale]");
      expect(src).not.toMatch(/\|\|\s*['"]Oyuncu['"]/);
    });

    it('classifies wide bird/floater silhouettes via medial-field rather than forcing amorphous_vehicle', () => {
      // Wide winged bird silhouette: wide middle wingspan + narrower body below
      const birdCanvas = makeMockRgbaCanvas(160, 120, (rgba, w) => {
        const paint = (x0: number, y0: number, x1: number, y1: number) => {
          for (let y = y0; y <= y1; y++) {
            for (let x = x0; x <= x1; x++) {
              const o = (y * w + x) * 4;
              rgba[o] = 20;
              rgba[o + 1] = 20;
              rgba[o + 2] = 20;
              rgba[o + 3] = 255;
            }
          }
        };
        paint(68, 12, 92, 42); // head
        paint(10, 42, 150, 62); // wide wings
        paint(66, 42, 94, 96); // torso
      });
      const detected = detectCreatureClassFromCanvas(birdCanvas);
      expect(detected).toBe('avian_winged');

      const src = readOwnedSource('components/film/FilmDirectorStudio.tsx');
      expect(src).toContain('detectCreatureClassFromCanvas');
      expect(src).toContain('customBgBlobKey: null');
      expect(src).toContain('decomposedBg: null');
      expect(src).toContain('bindToProjectHero={(masterModalActorId ?? selectedActor.id) === graph.actor.id}');
    });

    it('computes shot seek state against freshly committed shots array and clamps on delete', () => {
      const base = compileDirectorPromptToFilmGraph('Walk in rain.');
      const s0: FilmShot = { ...base.shots[0], id: 's0', durationSec: 2.0 };
      const s1: FilmShot = { ...base.shots[0], id: 's1', durationSec: 3.0 };
      const s2: FilmShot = { ...base.shots[0], id: 's2', durationSec: 2.5 };

      // Adding s2 as shot index 2 should seek to 5.05s (2.0 + 3.0 + 0.05)
      const addedSeek = computeShotSeekState([s0, s1, s2], 2);
      expect(addedSeek.safeIdx).toBe(2);
      expect(addedSeek.seekSec).toBeCloseTo(5.05, 5);

      // Reordering s2 to index 0 should seek to 0.05s
      const reorderedSeek = computeShotSeekState([s2, s0, s1], 0);
      expect(reorderedSeek.safeIdx).toBe(0);
      expect(reorderedSeek.seekSec).toBeCloseTo(0.05, 5);

      // Deleting last shot from [s0, s1, s2] clamps idx & globalSec into [0, 5.0s]
      const afterDelete = computeShotSeekState([s0, s1], Math.max(0, 2 - 1));
      expect(afterDelete.safeIdx).toBe(1);
      expect(afterDelete.seekSec).toBeCloseTo(2.05, 5);
    });

    it('wires gizmo drag & dialogue edit undo, project switch reset, canvas dims camera context, and throttled export with aspectSuffix & real error surfacing', () => {
      const graph = compileDirectorPromptToFilmGraph('Rainy walk.');
      const shot = graph.shots[0];
      const basePose = evaluateCharacterPose25D(shot, 0.5, graph.world.horizonY);
      const pose = { ...basePose, groundX: 0.25 };
      const camWide = computeFilmCameraState(graph, shot, pose, 0.5, 1280, 720);
      const camPortrait = computeFilmCameraState(graph, shot, pose, 0.5, 1080, 1920);
      expect(Number.isFinite(camWide.camX)).toBe(true);
      expect(Number.isFinite(camPortrait.camX)).toBe(true);
      expect(Math.abs(camPortrait.camX)).toBeGreaterThan(Math.abs(camWide.camX));

      const src = readOwnedSource('components/film/FilmDirectorStudio.tsx');
      expect(src).toContain('computeFilmCameraState(graph, activeShot, pose, localSec, canvas.width, canvas.height)');
      expect(src).toContain('EXPORT_UI_PROGRESS_THROTTLE_MS = 120');
      expect(src).toContain('`${safeName}${aspectSuffix}_film.mp4`');
      expect(src).toContain('`${safeName}${aspectSuffix}_film.${ext}`');
      expect(src).toContain('pushUndoSnapshot(graphRef.current)');
      expect(src).toContain('dialogueUndoSessionRef');
      expect(src).toContain('if (rawBlob.size < 256)');
    });
  });

  describe('3. PuppetStudio & MeshWarpStage fixes', () => {
    it('adds Desk-to-Puppet fallbacks, locale-synced partNameDraft, history reset, modal dialog keydown guard, and added > 0 check', () => {
      expect(localizePinOrPartLabel('Gövde', 'en')).toBe('Torso');
      expect(localizePinOrPartLabel('Torso', 'tr')).toBe('Gövde');

      const puppetSrc = readOwnedSource('components/puppet/PuppetStudio.tsx');
      expect(puppetSrc).toContain('hasNonStarterUserFrames(project)');
      expect(puppetSrc).toContain('project.filmGraph?.actor?.sourceBlobKey');
      expect(puppetSrc).toContain('pickPreferredMeshRig(project.meshRigs)');
      expect(puppetSrc).toContain('setPartNameDraft((cur) => localizePinOrPartLabel(cur, locale))');
      expect(puppetSrc).toContain('[project?.id, activeRig?.id]');
      expect(puppetSrc).toContain("document.querySelector('[role=\"dialog\"][aria-modal=\"true\"]')");
      expect(puppetSrc).toContain('if (added > 0)');

      const meshSrc = readOwnedSource('components/puppet/MeshWarpStage.tsx');
      expect(meshSrc).toContain('off.captureStream(exportFps)');
      expect(meshSrc).toContain('fps: exportFps,');
      expect(meshSrc).toContain('totalSteps - Math.round(exportFps * 0.5)');
      expect(meshSrc).toContain('[project?.id, activeRig?.id]');
      expect(meshSrc).toContain("document.querySelector('[role=\"dialog\"][aria-modal=\"true\"]')");
      expect(meshSrc).toContain('if (added > 0)');
      expect(meshSrc).toContain('onSave={(saved) =>\n                persistMasterRigToProject(saved)');
    });
  });

  describe('4. PaperCameraStudio fixes', () => {
    it('formats live capture toast with {count} parameter cleanly and samples paper corner color accurately', () => {
      const msgEn = translateFmt('en', 'paperFrameCapturedToast', { count: 3 });
      const msgTr = translateFmt('tr', 'paperFrameCapturedToast', { count: 3 });
      expect(msgEn).toContain('+3');
      expect(msgEn).not.toContain('{count}');
      expect(msgTr).toContain('+3');
      expect(msgTr).not.toContain('{count}');

      // Sample 4x4 image with warm paper corners (245, 240, 230, 255)
      const rgba = new Uint8ClampedArray(4 * 4 * 4);
      for (let i = 0; i < 16; i++) {
        rgba[i * 4] = 245;
        rgba[i * 4 + 1] = 240;
        rgba[i * 4 + 2] = 230;
        rgba[i * 4 + 3] = 255;
      }
      expect(samplePaperCornerColor(rgba, 4, 4, '#FFFFFF')).toBe('rgb(245, 240, 230)');

      // Transparent corners fall back cleanly to project paperColor
      const clearRgba = new Uint8ClampedArray(4 * 4 * 4);
      expect(samplePaperCornerColor(clearRgba, 4, 4, '#FAF6EE')).toBe('#FAF6EE');

      const src = readOwnedSource('components/paper/PaperCameraStudio.tsx');
      expect(src).toContain("{ count: captureCount + 1 }");
      expect(src).not.toContain("{ num: captureCount + 1 }");
      expect(src).toContain('Slicing A4 Grid');
      expect(src).toContain('origCtx.drawImage(origTmp, shiftX, shiftY)');
      expect(src).toContain("document.querySelector('[role=\"dialog\"][aria-modal=\"true\"]')");
    });
  });

  describe('5. ExportModal fixes', () => {
    it('detects empty vs drawable frames/backgrounds cleanly across single-scene & multi-scene projects', () => {
      const blank = makeTestProject('p-blank', 'Blank', false);
      expect(framesHaveDrawableContent(blank.frames)).toBe(false);
      expect(projectHasDrawableContent(blank, true)).toBe(false);

      const drawn = makeTestProject('p-drawn', 'Drawn', true);
      expect(framesHaveDrawableContent(drawn.frames)).toBe(true);
      expect(projectHasDrawableContent(drawn, true)).toBe(true);

      const bgOnly: StudioProject = {
        ...blank,
        id: 'p-bg',
        backgroundBlobKey: 'blob-fixed-bg',
      };
      expect(projectHasDrawableContent(bgOnly, false)).toBe(true);

      const multiSceneSecondDrawn: StudioProject = {
        ...blank,
        id: 'p-multi',
        scenes: [
          { id: 'sc1', name: 'Scene 1', frames: blank.frames },
          { id: 'sc2', name: 'Scene 2', frames: drawn.frames },
        ],
      };
      expect(projectHasDrawableContent(multiSceneSecondDrawn, false)).toBe(false);
      expect(projectHasDrawableContent(multiSceneSecondDrawn, true)).toBe(true);
    });

    it('disables empty-canvas export & share triggers and surfaces exportErrEmptyFrames in SSR output, and clears lastExported on close/project switch', () => {
      const initSnapshot = useStudioStore.getInitialState();
      const origInit = {
        locale: initSnapshot.locale,
        projects: initSnapshot.projects,
        activeProjectId: initSnapshot.activeProjectId,
        exportOpen: initSnapshot.exportOpen,
      };
      try {
        const emptyProj = makeTestProject('p-empty', 'Empty Proj', false);
        Object.assign(initSnapshot, {
          locale: 'en',
          projects: [emptyProj],
          activeProjectId: emptyProj.id,
          exportOpen: true,
        });

        const emptyHtml = renderToStaticMarkup(createElement(ExportModal));
        expect(emptyHtml).toContain(translate('en', 'exportErrEmptyFrames'));
        expect((emptyHtml.match(/disabled=""/g) ?? []).length).toBe(9);

        const drawnProj = makeTestProject('p-art', 'Art Proj', true);
        Object.assign(initSnapshot, {
          locale: 'en',
          projects: [drawnProj],
          activeProjectId: drawnProj.id,
          exportOpen: true,
        });
        const drawnHtml = renderToStaticMarkup(createElement(ExportModal));
        expect(drawnHtml).not.toContain(translate('en', 'exportErrEmptyFrames'));
        expect((drawnHtml.match(/disabled=""/g) ?? []).length).toBe(1);
      } finally {
        Object.assign(initSnapshot, origInit);
      }

      const src = readOwnedSource('components/export/ExportModal.tsx');
      expect(src).toContain('setLastExported(null);');
      expect(src).toContain('[project?.id, revokePartialArtifactUrl]');
      expect(src).toContain('!projectHasDrawableContent(fresh, false)');
    });
  });

  describe('6. F1-02 ergonomics & i18n parity check across all Track-5 owned files', () => {
    it('maintains zero locale === "en" / isEn bypasses, >=11px typography floor, and safeSetPointerCapture across all 6 owned files', () => {
      const sub11Re = /text-\[(?:[0-9](?:\.[0-9]+)?|10(?:\.[0-9]+)?)(?:px)?\]/g;
      for (const rel of TRACK5_OWNED_FILES) {
        const src = readOwnedSource(rel);
        expect(src, `${rel} has locale === 'en' or isEn`).not.toMatch(
          /\blocale\s*===\s*['"]en['"]|\bisEn\b/
        );
        expect(src.match(sub11Re), `${rel} has sub-11px font`).toBeNull();
        expect(src, `${rel} has raw .setPointerCapture`).not.toMatch(/\.setPointerCapture\(/);
      }
    });
  });
});

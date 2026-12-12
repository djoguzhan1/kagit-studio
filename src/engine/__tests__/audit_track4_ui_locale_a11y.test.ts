import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import React from 'react';
import {
  TRANSLATIONS,
  formatFilmPartsReadyStatus,
  localizeActorName,
  localizePinOrPartLabel,
  localizeProjectName,
  localizeSceneOrNote,
  localizeUniversalAction,
  registerStudioLocaleHook,
  resolveV4AiNotice,
  translate,
  translateFmt,
} from '../../i18n/translations';
import { UNIVERSAL_CREATURE_CATALOG, type UniversalActionId } from '../universalCreatureRig';
import { computePinchViewTransform } from '../../components/studio/DrawingStage';
import { Clapperboard3DButton, Marionette3DButton } from '../../components/ui/Studio3DControls';

import deskHubRaw from '../../components/desk/StudioDeskHub.tsx?raw';
import topBarRaw from '../../components/studio/TopConsoleBar.tsx?raw';
import aliveStageRaw from '../../components/desk/InstantAliveStage.tsx?raw';
import lightboxStageRaw from '../../components/desk/InteractiveLightboxStage.tsx?raw';
import railRaw from '../../components/studio/LayerReferenceRail.tsx?raw';
import keycapRaw from '../../components/ui/KeycapButton.tsx?raw';
import drawingStageRaw from '../../components/studio/DrawingStage.tsx?raw';
import xsheetRaw from '../../components/studio/XSheetTimeline.tsx?raw';

const SRC_MAP: Record<string, string> = {
  'components/desk/StudioDeskHub.tsx': deskHubRaw,
  'components/studio/TopConsoleBar.tsx': topBarRaw,
  'components/desk/InstantAliveStage.tsx': aliveStageRaw,
  'components/desk/InteractiveLightboxStage.tsx': lightboxStageRaw,
  'components/studio/LayerReferenceRail.tsx': railRaw,
  'components/ui/KeycapButton.tsx': keycapRaw,
  'components/studio/DrawingStage.tsx': drawingStageRaw,
  'components/studio/XSheetTimeline.tsx': xsheetRaw,
};

function readSrc(relPath: string): string {
  return SRC_MAP[relPath];
}

describe('Track 4 Audit — i18n Dictionary, Helpers & UI Localization Parity', () => {
  afterEach(() => {
    registerStudioLocaleHook(() => 'tr');
  });

  it('1. translates all 7 missing canonical joints symmetrically across TR & EN', () => {
    const pairs: ReadonlyArray<[string, string]> = [
      ['Boyun', 'Neck'],
      ['Dirsek Sol', 'Left Elbow'],
      ['Dirsek Sağ', 'Right Elbow'],
      ['Kalça Sol', 'Left Hip'],
      ['Diz Sol', 'Left Knee'],
      ['Kalça Sağ', 'Right Hip'],
      ['Diz Sağ', 'Right Knee'],
    ];

    for (const [tr, en] of pairs) {
      expect(localizePinOrPartLabel(tr, 'en')).toBe(en);
      expect(localizePinOrPartLabel(en, 'tr')).toBe(tr);
      expect(localizePinOrPartLabel(tr, 'tr')).toBe(tr);
      expect(localizePinOrPartLabel(en, 'en')).toBe(en);
    }
  });

  it('2. translates all 12 Bouncing Ball drill frame notes symmetrically across TR & EN', () => {
    const bouncingBallNotes = [
      '1: Temas (Ezilme)',
      '2: Zıplayış',
      '3: Uzama',
      '4: Yükseliş',
      '5: Yavaşlama',
      '6: Tepe (Asılı)',
      '7: Tepe 2',
      '8: Düşüş Başlar',
      '9: Hızlanma',
      '10: Uzama',
      '11: Çarpış Öncesi',
      '12: Temas (Ezilme)',
    ];

    for (const trNote of bouncingBallNotes) {
      const enNote = localizeSceneOrNote(trNote, 'en');
      expect(enNote).not.toBe(trNote);
      expect(localizeSceneOrNote(enNote, 'tr')).toBe(trNote);
    }
  });

  it('3. translates generic actor names Karakter/Character and Kukla/Puppet symmetrically', () => {
    expect(localizeActorName('Karakter', 'en')).toBe('Character');
    expect(localizeActorName('Character', 'tr')).toBe('Karakter');
    expect(localizeActorName('Kukla', 'en')).toBe('Puppet');
    expect(localizeActorName('Puppet', 'tr')).toBe('Kukla');
  });

  it('4. provides filmPartsReadyCount, filmSinglePartNotice, v4AiMissingKeyNotice & refDefaultName in TR & EN', () => {
    expect(TRANSLATIONS.tr.filmPartsReadyCount).toBe('{count} Hareketli Parça Hazır');
    expect(TRANSLATIONS.en.filmPartsReadyCount).toBe('{count} Movable Parts Ready');
    expect(TRANSLATIONS.tr.filmSinglePartNotice).toContain('Tek parça');
    expect(TRANSLATIONS.en.filmSinglePartNotice).toContain('Single body piece');
    expect(TRANSLATIONS.tr.v4AiMissingKeyNotice).toContain('bulut AI anahtarını');
    expect(TRANSLATIONS.en.v4AiMissingKeyNotice).toContain('cloud AI key');
    expect(TRANSLATIONS.tr.refDefaultName).toBe('Referans');
    expect(TRANSLATIONS.en.refDefaultName).toBe('Reference');

    expect(translateFmt('en', 'filmPartsReadyCount', { count: 6 })).toBe('6 Movable Parts Ready');
    expect(formatFilmPartsReadyStatus(6, 'tr')).toBe('6 Hareketli Parça Hazır');
    expect(formatFilmPartsReadyStatus(1, 'en')).toBe(TRANSLATIONS.en.filmSinglePartNotice);
    expect(resolveV4AiNotice('missing_key', 'en')).toBe(TRANSLATIONS.en.v4AiMissingKeyNotice);
    expect(resolveV4AiNotice('daily_limit', 'tr')).toBe(TRANSLATIONS.tr.v4AiLimitNotice);
  });

  it('5. localizes 100% of UniversalActionId enum values and creature aliases via localizeUniversalAction()', () => {
    const allCatalogActions = new Set<UniversalActionId>();
    for (const meta of Object.values(UNIVERSAL_CREATURE_CATALOG)) {
      allCatalogActions.add(meta.defaultAction);
      for (const act of meta.recommendedActions) {
        allCatalogActions.add(act);
      }
    }
    const extraEnumAndAliases = [
      'cry-sad',
      'listen-nod',
      'trot-walk',
      'flap-glide',
      'gallop-run',
      'swim-glide',
      'slither-wave',
      'tail-sway',
    ];
    for (const id of [...allCatalogActions, ...extraEnumAndAliases]) {
      const trLabel = localizeUniversalAction(id, 'tr');
      const enLabel = localizeUniversalAction(id, 'en');
      expect(trLabel.trim().length).toBeGreaterThan(2);
      expect(enLabel.trim().length).toBeGreaterThan(2);
      expect(trLabel).not.toContain('-');
      expect(enLabel).not.toContain('-');
      expect(trLabel).not.toBe(enLabel);
    }
  });

  it('6. localizes Clapperboard3DButton and Marionette3DButton defaults via StudioLocale without Turkish leaks in EN', () => {
    registerStudioLocaleHook(() => 'en');
    const clapperEn = renderToStaticMarkup(
      React.createElement(Clapperboard3DButton, {
        title: 'Draw',
        subtitle: 'Frame by frame',
        active: true,
        onClick: () => {},
      })
    );
    expect(clapperEn).toContain('SCENE 01');
    expect(clapperEn).toContain('SPECS');
    expect(clapperEn).not.toContain('SAHNE 01');
    expect(clapperEn).not.toContain('AYAR');

    const marionetteEn = renderToStaticMarkup(
      React.createElement(Marionette3DButton, {
        title: 'Puppet',
        subtitle: 'Rigged',
        onClick: () => {},
      })
    );
    expect(marionetteEn).toContain('10 SEC LIVE');
    expect(marionetteEn).not.toContain('10 SN CANLANDIR');

    registerStudioLocaleHook(() => 'tr');
    const clapperTr = renderToStaticMarkup(
      React.createElement(Clapperboard3DButton, {
        title: 'Çiz',
        subtitle: 'Kare kare',
        active: true,
        onClick: () => {},
      })
    );
    expect(clapperTr).toContain('SAHNE 01');
    expect(clapperTr).toContain('AYAR');
  });

  it('7. removes hardcoded locale leaks in InteractiveLightboxStage, InstantAliveStage, and LayerReferenceRail', () => {
    const lightboxSrc = readSrc('components/desk/InteractiveLightboxStage.tsx');
    expect(lightboxSrc).not.toContain("label: 'Eskiz'");
    expect(lightboxSrc).toContain("labelKey: 'swatchBlue'");
    expect(lightboxSrc).toContain('localizeProjectName(project.name, locale)');
    expect(localizeProjectName('Kağıt Uçak & Rüzgar', 'en')).toBe('Paper Plane & Wind');

    const aliveSrc = readSrc('components/desk/InstantAliveStage.tsx');
    expect(aliveSrc).toContain("t('rigAutoBadge')");
    expect(aliveSrc).not.toMatch(/>\s*Auto\s*<\/button>/);

    const railSrc = readSrc('components/studio/LayerReferenceRail.tsx');
    expect(railSrc).toContain("t('refDefaultName')");
    expect(railSrc).not.toContain("|| 'Referans'");
    expect(translate('en', 'rigAutoBadge')).toBe('Auto');
  });
});

describe('Track 4 Audit — Stacking Contexts, Dropdown Clipping, Mouth Parity & MasterRig Reset', () => {
  it('8. fixes K-09 (.desk-awaken popover clipping), K-10 (TopConsoleBar z-40), and K-11 (mobile alive dropdowns outside overflow-hidden)', () => {
    const deskHubSrc = readSrc('components/desk/StudioDeskHub.tsx');
    expect(deskHubSrc).toContain("showSpecPopover ? 'z-50' : 'z-10'");
    expect(deskHubSrc).toMatch(/relative z-0 grid/);

    const topBarSrc = readSrc('components/studio/TopConsoleBar.tsx');
    expect(topBarSrc).toMatch(/<header className="[^"]*\bz-40\b/);
    expect(topBarSrc).not.toMatch(/<header className="[^"]*\bz-30\b/);

    const aliveSrc = readSrc('components/desk/InstantAliveStage.tsx');
    const overflowHiddenStart = aliveSrc.indexOf('data-tour="desk-canvas"');
    const grainMarker = aliveSrc.indexOf('paper-grain-overlay', overflowHiddenStart);
    const floatingMenusIdx = aliveSrc.indexOf("openAliveMenu === 'world'");
    const castMenusIdx = aliveSrc.indexOf("openAliveMenu === 'cast'");
    expect(overflowHiddenStart).toBeGreaterThan(-1);
    expect(grainMarker).toBeGreaterThan(overflowHiddenStart);
    // Floating pill menus must appear AFTER the overflow-hidden desk-canvas container closes!
    expect(floatingMenusIdx).toBeGreaterThan(grainMarker);
    expect(castMenusIdx).toBeGreaterThan(grainMarker);
  });

  it('9. wires desk sketch retention handler, all 4 drawCartoonMouth parity options, weightStrokes save, and MasterRig reset on animate', () => {
    const aliveSrc = readSrc('components/desk/InstantAliveStage.tsx');
    expect(aliveSrc).toContain('registerPendingDeskSketchHandler');

    // FC-13: InstantAliveStage retired all drawCartoonMouth sticker calls;
    // conforming meshes use GPU/CPU M=32 pass and legacy non-mesh fallbacks use dispatchLegacyPuppetMouthActing.
    const legacyStickerCalls = aliveSrc.match(/drawCartoonMouth\(/g) ?? [];
    expect(legacyStickerCalls.length).toBe(0);

    const mouthMatches = aliveSrc.match(/dispatchLegacyPuppetMouthActing\([\s\S]*?\);/g) ?? [];
    expect(mouthMatches.length).toBe(4);
    for (const call of mouthMatches) {
      expect(call).toContain('maskUnderlayColor:');
      expect(call).toContain('hasDrawnMouth:');
    }
    // Buddy talk call specifically uses buddyPack
    expect(mouthMatches[2]).toContain('buddyPack.faceFillColor');
    expect(mouthMatches[2]).toContain('buddyPack.hasDrawnMouth');

    // handleSaveMasterRig preserves weightStrokes
    const saveIdx = aliveSrc.indexOf('const handleSaveMasterRig');
    const saveBlock = aliveSrc.slice(saveIdx, saveIdx + 1600);
    expect(saveBlock).toContain('weightStrokes: saved.weightStrokes');

    // handleAnimateNow clears heroMasterRig, activeMasterRig, masterRigCacheRef, and heroYawManual
    const animIdx = aliveSrc.indexOf('const handleAnimateNow');
    const animBlock = aliveSrc.slice(animIdx, animIdx + 1900);
    expect(animBlock).toContain('setHeroMasterRig(null)');
    expect(animBlock).toContain('setActiveMasterRig(null)');
    expect(animBlock).toContain('masterRigCacheRef.current = null');
    expect(animBlock).toContain('setHeroYawManual(null)');

    // StudioDeskHub awaits pendingDeskSketchHandler before opening Door 2/3/4
    const deskHubSrc = readSrc('components/desk/StudioDeskHub.tsx');
    expect(deskHubSrc).toContain('pendingDeskSketchHandlerRef.current');
  });
});

describe('Track 4 Audit — KeycapButton BlobImage Concurrent Race & Timer Cleanup', () => {
  const origURL = globalThis.URL;

  beforeEach(() => {
    vi.resetModules();
  });

  afterEach(() => {
    Object.defineProperty(globalThis, 'URL', {
      configurable: true,
      writable: true,
      value: origURL,
    });
    vi.restoreAllMocks();
    vi.doUnmock('react');
    vi.doUnmock('../../engine/db');
  });

  it('10. prevents Instance A unmount during async load from revoking Instance B concurrent BlobImage URL', async () => {
    let resolveLoad!: (b: Blob) => void;
    const loadPromise = new Promise<Blob>((resolve) => {
      resolveLoad = resolve;
    });
    const loadBlobForScope = vi.fn().mockImplementation(() => loadPromise);
    const createdUrls: string[] = [];
    const revokedUrls: string[] = [];

    Object.defineProperty(globalThis, 'URL', {
      configurable: true,
      value: {
        createObjectURL: vi.fn(() => {
          const u = `blob:mock-${createdUrls.length + 1}`;
          createdUrls.push(u);
          return u;
        }),
        revokeObjectURL: vi.fn((u: string) => {
          revokedUrls.push(u);
        }),
      },
    });

    const instanceStates: Array<{
      url: string | null;
      setUrl: (v: string | null) => void;
      cleanup: (() => void) | null;
    }> = [];
    let currentInstanceIdx = -1;

    vi.doMock('react', async () => {
      const actual = await vi.importActual<typeof import('react')>('react');
      return {
        ...actual,
        useState: (init: unknown) => {
          const idx = currentInstanceIdx;
          const slot = instanceStates[idx];
          if (slot) {
            return [slot.url, slot.setUrl];
          }
          return [init, () => {}];
        },
        useEffect: (fn: () => void | (() => void)) => {
          const idx = currentInstanceIdx;
          const cleanup = fn();
          if (typeof cleanup === 'function' && instanceStates[idx]) {
            instanceStates[idx].cleanup = cleanup;
          }
        },
        useRef: (init: unknown) => ({ current: init }),
      };
    });

    vi.doMock('../../engine/db', () => ({
      getActiveStorageScope: () => 'guest',
      loadBlobForScope,
    }));

    const { BlobImage, revokeAllBlobImageUrls } = await import('../../components/ui/KeycapButton');

    const instA = {
      url: null as string | null,
      setUrl: (v: string | null) => {
        instA.url = v;
      },
      cleanup: null as (() => void) | null,
    };
    const instB = {
      url: null as string | null,
      setUrl: (v: string | null) => {
        instB.url = v;
      },
      cleanup: null as (() => void) | null,
    };
    instanceStates.push(instA, instB);

    // Mount Instance A & Instance B concurrently with identical blobKey
    currentInstanceIdx = 0;
    BlobImage({ blobKey: 'frame-shared-key' });
    currentInstanceIdx = 1;
    BlobImage({ blobKey: 'frame-shared-key' });

    expect(loadBlobForScope).toHaveBeenCalledTimes(1);

    // Instance A unmounts BEFORE blob resolves
    instA.cleanup?.();

    // Now blob resolves
    resolveLoad(new Blob(['ok']));
    await new Promise((r) => setTimeout(r, 10));

    // Instance B MUST receive the live ObjectURL and Instance A MUST NOT revoke it!
    expect(createdUrls).toHaveLength(1);
    expect(revokedUrls).toEqual([]);
    expect(instA.url).toBeNull();
    expect(instB.url).toBe(createdUrls[0]);

    // When Instance B unmounts, URL is immediately revoked cleanly
    instB.cleanup?.();
    expect(revokedUrls).toEqual([createdUrls[0]]);
    expect(revokeAllBlobImageUrls()).toBe(0);
  });

  it('11. clears KeycapButton ripple setTimeout on unmount', () => {
    const keycapSrc = readSrc('components/ui/KeycapButton.tsx');
    expect(keycapSrc).toContain('rippleTimerRef');
    expect(keycapSrc).toContain('window.clearTimeout(rippleTimerRef.current)');
  });
});

describe('Track 4 Audit — useModalA11y Non-Modal Spotlight, DrawingStage Pinch & Guards, XSheetTimeline', () => {
  const origDocDesc = Object.getOwnPropertyDescriptor(globalThis, 'document');
  const origWinDesc = Object.getOwnPropertyDescriptor(globalThis, 'window');

  beforeEach(() => {
    vi.resetModules();
  });

  afterEach(() => {
    if (origDocDesc) {
      Object.defineProperty(globalThis, 'document', origDocDesc);
    } else {
      delete (globalThis as Record<string, unknown>).document;
    }
    if (origWinDesc) {
      Object.defineProperty(globalThis, 'window', origWinDesc);
    } else {
      delete (globalThis as Record<string, unknown>).window;
    }
    vi.restoreAllMocks();
    vi.doUnmock('react');
  });

  it('12. does NOT trap Tab or steal focus from spotlight hole when modal === false in useModalA11y', async () => {
    const keyListeners: Array<(e: KeyboardEvent) => void> = [];
    const pointerListeners: Array<(e: PointerEvent) => void> = [];
    const timeouts: Array<{ id: number; fn: () => void }> = [];
    let nextTimerId = 1;

    const cardButton = {
      hasAttribute: () => false,
      getAttribute: () => null,
      focus: vi.fn(),
    };
    const spotlightInput = {
      focus: vi.fn(),
    };
    const prevButton = {
      focus: vi.fn(),
    };

    const cardEl = {
      contains: (node: unknown) => node === cardEl || node === cardButton,
      querySelectorAll: () => [cardButton],
      hasAttribute: () => true,
      setAttribute: vi.fn(),
      focus: vi.fn(),
    };

    const mockDoc = {
      activeElement: spotlightInput as unknown,
      body: { children: [], contains: () => true },
      getElementById: () => null,
      contains: (node: unknown) => node === prevButton || node === spotlightInput || node === cardEl,
    };

    Object.defineProperty(globalThis, 'document', { configurable: true, value: mockDoc });
    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      value: {
        getComputedStyle: () => ({ display: 'block', visibility: 'visible' }),
        setTimeout: (fn: () => void) => {
          const id = nextTimerId++;
          timeouts.push({ id, fn });
          return id;
        },
        clearTimeout: (id: number) => {
          const idx = timeouts.findIndex((t) => t.id === id);
          if (idx >= 0) timeouts.splice(idx, 1);
        },
        addEventListener: (type: string, fn: (ev: never) => void) => {
          if (type === 'keydown') keyListeners.push(fn as (e: KeyboardEvent) => void);
          if (type === 'pointerdown') pointerListeners.push(fn as (e: PointerEvent) => void);
        },
        removeEventListener: (type: string, fn: (ev: never) => void) => {
          if (type === 'keydown') {
            const idx = keyListeners.indexOf(fn as (e: KeyboardEvent) => void);
            if (idx >= 0) keyListeners.splice(idx, 1);
          }
          if (type === 'pointerdown') {
            const idx = pointerListeners.indexOf(fn as (e: PointerEvent) => void);
            if (idx >= 0) pointerListeners.splice(idx, 1);
          }
        },
      },
    });

    const cleanupHolder: { fn?: () => void } = {};
    vi.doMock('react', async () => {
      const actual = await vi.importActual<typeof import('react')>('react');
      return {
        ...actual,
        useRef: (init: unknown) => ({ current: init === null ? cardEl : init }),
        useEffect: (fn: () => void | (() => void)) => {
          const cleanup = fn();
          cleanupHolder.fn = typeof cleanup === 'function' ? cleanup : undefined;
        },
      };
    });

    const { useModalA11y } = await import('../../hooks/useModalA11y');
    const onClose = vi.fn();
    const invokeModalHook = (modalFlag: boolean): (() => void) | undefined => {
      cleanupHolder.fn = undefined;
      useModalA11y({ open: true, onClose, modal: modalFlag });
      return cleanupHolder.fn;
    };

    mockDoc.activeElement = prevButton;
    const spotlightCleanup = invokeModalHook(false);

    // User clicks spotlight hole input outside cardEl
    for (const pl of pointerListeners) {
      pl({ target: spotlightInput } as unknown as PointerEvent);
    }
    mockDoc.activeElement = spotlightInput;

    // Flush any queued timers
    for (const t of [...timeouts]) t.fn();

    // Focus MUST NOT be stolen onto cardEl or cardButton!
    expect(cardButton.focus).not.toHaveBeenCalled();
    expect(cardEl.focus).not.toHaveBeenCalled();

    // Pressing Tab MUST NOT be prevented/trapped when modal === false!
    const tabEv = {
      key: 'Tab',
      shiftKey: false,
      preventDefault: vi.fn(),
      stopPropagation: vi.fn(),
      stopImmediatePropagation: vi.fn(),
    } as unknown as KeyboardEvent;
    for (const kl of keyListeners) kl(tabEv);
    expect(tabEv.preventDefault).not.toHaveBeenCalled();

    // Pressing Escape STILL closes the spotlight tour
    const escEv = {
      key: 'Escape',
      preventDefault: vi.fn(),
      stopPropagation: vi.fn(),
      stopImmediatePropagation: vi.fn(),
    } as unknown as KeyboardEvent;
    for (const kl of keyListeners) kl(escEv);
    expect(onClose).toHaveBeenCalledTimes(1);

    // Unmounting while focus is in the spotlight hole MUST NOT yank focus back to prevButton
    spotlightCleanup?.();
    expect(prevButton.focus).not.toHaveBeenCalled();

    // Verify modal === true STILL traps Tab and marks background siblings inert
    const rootSibling = {
      contains: () => false,
      hasAttribute: () => false,
      setAttribute: vi.fn(),
      removeAttribute: vi.fn(),
    };
    const rootNode = {
      children: [rootSibling],
      contains: () => true,
      hasAttribute: () => false,
      setAttribute: vi.fn(),
      removeAttribute: vi.fn(),
    };
    mockDoc.getElementById = ((id: string) => (id === 'root' ? rootNode : null)) as unknown as () => null;
    mockDoc.activeElement = cardButton;
    const modalCleanup = invokeModalHook(true);
    expect(rootSibling.setAttribute).toHaveBeenCalledWith('inert', '');
    const modalTabEv = {
      key: 'Tab',
      shiftKey: false,
      preventDefault: vi.fn(),
      stopPropagation: vi.fn(),
      stopImmediatePropagation: vi.fn(),
    } as unknown as KeyboardEvent;
    for (const kl of keyListeners) kl(modalTabEv);
    expect(modalTabEv.preventDefault).toHaveBeenCalledTimes(1);
    modalCleanup?.();
    expect(rootSibling.removeAttribute).toHaveBeenCalledWith('inert');
  });

  it('13. computes midpoint-anchored pinch zoom/pan and smooth 6° deadband rotation without jumping', () => {
    const stageCenter = { x: 500, y: 400 };
    const ps = {
      dist: 100,
      angle: 0,
      cx: 600,
      cy: 400,
      zoom: 1,
      panX: 0,
      panY: 0,
      rot: 0,
    };

    // 2x pinch zoom at off-center midpoint (600, 400) keeps point (+100, 0) anchored at 600px
    const zoomed = computePinchViewTransform(
      ps,
      { dist: 200, angle: 0, cx: 600, cy: 400 },
      stageCenter
    );
    expect(zoomed.zoom).toBe(2);
    expect(zoomed.pan).toEqual({ x: -100, y: 0 });
    expect(zoomed.rotationDeg).toBeNull();

    // Simultaneous 2x pinch zoom + 50px right pan to (650, 400) tracks finger midpoint
    const zoomedPanned = computePinchViewTransform(
      ps,
      { dist: 200, angle: 0, cx: 650, cy: 400 },
      stageCenter
    );
    expect(zoomedPanned.pan).toEqual({ x: -50, y: 0 });

    // Rotation inside 6° deadband does not rotate
    const smallRot = computePinchViewTransform(
      ps,
      { dist: 100, angle: (5 * Math.PI) / 180, cx: 600, cy: 400 },
      stageCenter
    );
    expect(smallRot.rotationDeg).toBeNull();

    // Crossing 6° deadband subtracts 6° smoothly (7° -> +1°, NOT +7° jump!)
    const smoothRot = computePinchViewTransform(
      ps,
      { dist: 100, angle: (7 * Math.PI) / 180, cx: 600, cy: 400 },
      stageCenter
    );
    expect(smoothRot.rotationDeg).toBe(1);

    // Angle wraparound from +178° to -175° (+7° delta) wraps cleanly instead of -353°!
    const wrapRot = computePinchViewTransform(
      { ...ps, angle: (178 * Math.PI) / 180 },
      { dist: 100, angle: (-175 * Math.PI) / 180, cx: 600, cy: 400 },
      stageCenter
    );
    expect(wrapRot.rotationDeg).toBe(1);
  });

  it('14. guards DrawingStage keydown & keyup against editable inputs and open modals, wires setLocale, and scopes XSheetTimeline undo delete by sceneId', () => {
    const drawingSrc = readSrc('components/studio/DrawingStage.tsx');
    expect(drawingSrc).toContain('isEditableTarget(e.target)');
    expect(drawingSrc).toContain('hasOpenModalDialog()');
    const keyUpIdx = drawingSrc.indexOf('const onKeyUp =');
    const keyUpBlock = drawingSrc.slice(keyUpIdx, keyUpIdx + 360);
    expect(keyUpBlock).toContain('isEditableTarget(e.target)');
    expect(keyUpBlock).toContain('hasOpenModalDialog()');
    expect(drawingSrc).toContain('setLocale?.(');

    const xsheetSrc = readSrc('components/studio/XSheetTimeline.tsx');
    expect(xsheetSrc).toContain('lastDeletedFrame?.projectId === project.id');
    expect(xsheetSrc).toContain('lastDeletedFrame?.sceneId ===');
    expect(xsheetSrc.match(/canUndoDeleteInActiveScene/g)?.length).toBeGreaterThanOrEqual(3);
  });
});

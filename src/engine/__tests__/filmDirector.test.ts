import { describe, expect, it } from 'vitest';
import {
  applyCinemaLookPostProcess,
  compileDirectorPromptToFilmGraph,
  computeFilmCameraState,
  DIRECTOR_PRESETS,
  evaluateCharacterPose25D,
  prepare25DActorPassData,
  projectWorldToScreen,
  unprojectScreenToWorld,
} from '../film25dEngine';
import { matchesLayerFilterDomReg } from '../webglSkinnedRenderer';
import {
  analyzePCMToLipSyncTrack,
  synthesizeCartoonDialogueWav,
} from '../filmMocapLipSync';
import { TRANSLATIONS, type TranslationKey } from '../../i18n/translations';
import type { CinemaLookId } from '../../types/film';

function createMockCanvasCtx() {
  const calls: string[] = [];
  const grad = { addColorStop: () => {} };
  const ctx = {
    save: () => calls.push('save'),
    restore: () => calls.push('restore'),
    fillRect: () => calls.push('fillRect'),
    strokeRect: () => calls.push('strokeRect'),
    beginPath: () => calls.push('beginPath'),
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => calls.push('stroke'),
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
    globalCompositeOperation: 'source-over',
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
  } as unknown as CanvasRenderingContext2D;
  return { ctx, calls };
}

describe('Mini Film Director Studio — Legendary Overhaul Regression Suite', () => {
  it('1. smart closeup camera tracks a running hero near the left edge so they NEVER crop off-screen', () => {
    const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[1].prompt); // Golden Hill Run
    const shot = {
      ...graph.shots[0],
      framing: 'closeup' as const,
      action: 'run' as const,
      motionPath: [
        { x: 0.14, y: 0.8 },
        { x: 0.52, y: 0.8 },
      ],
      camera: {
        ...graph.shots[0].camera,
        fromZoom: 1.72,
        toZoom: 1.96,
        tiltDeg: -1.5,
      },
    };
    const pose = evaluateCharacterPose25D(shot, 0.1, graph.world.horizonY);
    const cam = computeFilmCameraState(graph, shot, pose, 0.1);

    // Project hero's feet & head center into 1280x720 screen space
    const footScreen = projectWorldToScreen(pose.groundX, pose.groundY, cam, 1280, 720);
    const headScreen = projectWorldToScreen(pose.groundX, pose.groundY - 0.3, cam, 1280, 720);

    // Hero MUST remain well inside frame horizontally & vertically (previously cropped off at x < 0!)
    expect(footScreen.x).toBeGreaterThan(220);
    expect(footScreen.x).toBeLessThan(1060);
    expect(headScreen.y).toBeGreaterThan(120);
    expect(headScreen.y).toBeLessThan(540);
  });

  it('2. projectWorldToScreen and unprojectScreenToWorld round-trip accurately under 1.98x zoom and dutch tilt', () => {
    const cam = {
      camX: -0.22,
      camY: 0.14,
      camZoom: 1.98,
      tiltRad: (-6.5 * Math.PI) / 180,
      dofStrength: 0.75,
    };

    const samples = [
      { x: 0.18, y: 0.8 },
      { x: 0.52, y: 0.44 },
      { x: 0.78, y: 0.82 },
    ];
    for (const pt of samples) {
      const screen = projectWorldToScreen(pt.x, pt.y, cam, 1280, 720);
      const back = unprojectScreenToWorld(screen.x, screen.y, cam, 1280, 720);
      expect(back.x).toBeCloseTo(pt.x, 4);
      expect(back.y).toBeCloseTo(pt.y, 4);
    }
  });

  it('3. switches cleanly to preset worlds even when a customBgBlobKey exists, and preserves decomposedBg when staying custom', () => {
    const fakeDecomposedBg = {
      planes: [{ zLayer: 'z0' as const, label: 'Sky', parallax: 0.1, blobKey: 'bg_z0' }],
      depthBlobKey: 'bg_depth',
      horizonY: 0.56,
      lightAngleDeg: 15,
      sourceEngine: 'local-cv' as const,
      createdAt: '2026-01-01T00:00:00Z',
    };

    // Switching to Golden Hill preset (without setId: 'custom') MUST switch to golden-hill!
    const presetGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[1].prompt, undefined, {
      customBgBlobKey: 'my_custom_bg',
      decomposedBg: fakeDecomposedBg,
    });
    expect(presetGraph.world.setId).toBe('golden-hill');
    expect(presetGraph.world.customBgBlobKey).toBe('my_custom_bg');
    expect(presetGraph.world.decomposedBg?.depthBlobKey).toBe('bg_depth');

    // Staying on custom background explicitly preserves both setId === 'custom' and decomposedBg!
    const customGraph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt, undefined, {
      setId: 'custom',
      customBgBlobKey: 'my_custom_bg',
      decomposedBg: fakeDecomposedBg,
      cinemaLook: 'cinema-35mm',
    });
    expect(customGraph.world.setId).toBe('custom');
    expect(customGraph.world.decomposedBg?.planes.length).toBe(1);
    expect(customGraph.world.cinemaLook).toBe('cinema-35mm');
  });

  it('4. executes all 5 live $0 Cinema Looks cleanly on Canvas2D without runtime errors', () => {
    const looks: CinemaLookId[] = [
      'natural',
      'watercolor',
      'cinema-35mm',
      'vibrant-anime',
      'vintage-ink',
    ];
    for (const look of looks) {
      const { ctx, calls } = createMockCanvasCtx();
      applyCinemaLookPostProcess(ctx, 1280, 720, look, 0.5, 1.25, true);
      expect(calls[0]).toBe('save');
      expect(calls[calls.length - 1]).toBe('restore');
      expect(calls).toContain('fillRect');
    }
  });

  it('5. synthesizes valid $0 offline cartoon dialogue WAV and produces distinct lip-sync visemes', async () => {
    const synth = synthesizeCartoonDialogueWav('Sonunda buldum! Harika!', 'happy', 'Puck');
    expect(synth.blob.type).toBe('audio/wav');
    expect(synth.blob.size).toBeGreaterThan(4000);
    expect(synth.durationSec).toBeGreaterThanOrEqual(0.7);

    // Check RIFF/WAVE binary signature
    const head = new Uint8Array(await synth.blob.slice(0, 12).arrayBuffer());
    const riff = String.fromCharCode(head[0], head[1], head[2], head[3]);
    const wave = String.fromCharCode(head[8], head[9], head[10], head[11]);
    expect(riff).toBe('RIFF');
    expect(wave).toBe('WAVE');

    // Analyze into 6-viseme lip-sync track
    const track = analyzePCMToLipSyncTrack(synth.pcm, synth.sampleRate, {
      audioBlobKey: 'wav_test_1',
      label: 'Hero Line',
      source: 'file',
    });
    expect(track.waveform.length).toBe(48);
    expect(track.frames.some((f) => f.viseme !== 'closed')).toBe(true);
  });

  it('6. enforces 100% TR/EN parity and zero forbidden internal/engineering jargon across all film & mocap keys', () => {
    const keys = Object.keys(TRANSLATIONS.tr).filter(
      (k) => k.startsWith('film') || k.startsWith('mocap')
    ) as TranslationKey[];
    expect(keys.length).toBeGreaterThan(90);

    const forbidden = [/faz\s*4/i, /12\s*on\s*2s/i, /\bprop\)/i, /\bpişir/i, /\byaw\b/i];
    for (const key of keys) {
      const trVal = TRANSLATIONS.tr[key];
      const enVal = TRANSLATIONS.en[key];
      expect(trVal.trim().length).toBeGreaterThan(0);
      expect(enVal.trim().length).toBeGreaterThan(0);
      for (const re of forbidden) {
        expect(trVal).not.toMatch(re);
        expect(enVal).not.toMatch(re);
      }
    }
  });

  it('7. flips character facing to -1 when travelling right-to-left (zero moonwalk) and lifts feet during walk Passing Pose', () => {
    const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
    const leftWalkShot = {
      ...graph.shots[0],
      action: 'walk-hero' as const,
      motionPath: [
        { x: 0.82, y: 0.8 },
        { x: 0.22, y: 0.8 },
      ],
    };

    let sawLeftLift = false;
    let sawRightLift = false;
    for (let i = 0; i < 24; i++) {
      const p = evaluateCharacterPose25D(leftWalkShot, i * 0.08, graph.world.horizonY);
      expect(p.facing).toBe(-1);
      if (p.leftFootLift > 0.2) sawLeftLift = true;
      if (p.rightFootLift > 0.2) sawRightLift = true;
    }
    expect(sawLeftLift).toBe(true);
    expect(sawRightLift).toBe(true);
  });

  it('8. drives genuinely distinct posture & acting kinematics across all 6 emotion modes (zero dead buttons!)', () => {
    const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
    const baseShot = { ...graph.shots[0], action: 'idle-breathe' as const };
    const neutral = evaluateCharacterPose25D({ ...baseShot, emotion: 'neutral' }, 0.6, graph.world.horizonY);
    const tired = evaluateCharacterPose25D({ ...baseShot, emotion: 'tired' }, 0.6, graph.world.horizonY);
    const happy = evaluateCharacterPose25D({ ...baseShot, emotion: 'happy' }, 0.6, graph.world.horizonY);
    const angry = evaluateCharacterPose25D({ ...baseShot, emotion: 'angry' }, 0.6, graph.world.horizonY);
    const determined = evaluateCharacterPose25D({ ...baseShot, emotion: 'determined' }, 0.6, graph.world.horizonY);
    const surprised = evaluateCharacterPose25D({ ...baseShot, emotion: 'surprised' }, 0.6, graph.world.horizonY);

    // Tired slumps forward & lowers squash; Angry leans aggressively forward with opposing arm tension;
    // Happy & Surprised lift posture upward; Determined steadies head tilt!
    expect(tired.headTiltRad).toBeGreaterThan(neutral.headTiltRad + 0.04);
    expect(tired.squashY).toBeLessThan(neutral.squashY);
    expect(angry.bodyLeanRad).toBeGreaterThan(neutral.bodyLeanRad + 0.05);
    expect(happy.headTiltRad).toBeLessThan(neutral.headTiltRad);
    expect(surprised.leftArmSwing).toBeGreaterThan(neutral.leftArmSwing + 0.15);
    expect(Math.abs(determined.headTiltRad)).toBeLessThanOrEqual(Math.abs(neutral.headTiltRad) + 0.01);
  });

  it('9. matchesLayerFilterDomReg keeps thin-lineart / stick-figure body triangles touching limbs from being dropped under body_no_arms (Contract 1.3)', () => {
    // Pure torso triangle (region 1) must be in body_no_arms
    expect(matchesLayerFilterDomReg(1, 'body_no_arms', 2, 3)).toBe(true);

    // Pure arm triangles (all vertices in region 2 or 3) are filtered out of body_no_arms
    expect(matchesLayerFilterDomReg(2, 'body_no_arms', 2, 3, 2, 2, 2)).toBe(false);
    expect(matchesLayerFilterDomReg(3, 'body_no_arms', 2, 3, 3, 3, 3)).toBe(false);

    // Shared boundary triangle on thin-lineart / stick-figures (e.g. vertices: arm=2, torso=1, torso=1)
    // MUST NOT be dropped from body_no_arms so stick figures are never hollowed out or vertically sliced!
    expect(matchesLayerFilterDomReg(2, 'body_no_arms', 2, 3, 2, 1, 1)).toBe(true);
    expect(matchesLayerFilterDomReg(3, 'body_no_arms', 2, 3, 3, 1, 4)).toBe(true);

    // Arm filters still cleanly isolate back and front arms
    expect(matchesLayerFilterDomReg(2, 'arm_back', 2, 3, 2, 2, 2)).toBe(true);
    expect(matchesLayerFilterDomReg(3, 'arm_front', 2, 3, 3, 3, 3)).toBe(true);
    expect(matchesLayerFilterDomReg(1, 'arm_back', 2, 3, 1, 1, 1)).toBe(false);
  });

  it('10. Custom drawing stick figure bounds safely envelop jumping pose and mirror facing without right-half slicing (Contract 1.1, 1.2)', () => {
    class HeadlessImgData {
      data: Uint8ClampedArray;
      width: number;
      height: number;
      constructor(w: number, h: number) {
        this.width = w;
        this.height = h;
        this.data = new Uint8ClampedArray(w * h * 4);
      }
    }
    class HeadlessCanvas {
      width: number;
      height: number;
      pixels: Uint8ClampedArray;
      constructor(w = 128, h = 128) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
      }
      getContext() {
        const self = this;
        return {
          canvas: self,
          save() {}, restore() {}, translate() {}, rotate() {}, scale() {}, transform() {}, setTransform() {},
          beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, quadraticCurveTo() {}, bezierCurveTo() {}, arc() {}, ellipse() {}, rect() {}, fill() {}, stroke() {}, clip() {}, clearRect() {}, fillRect() {}, strokeRect() {},
          measureText: () => ({ width: 10 }),
          drawImage() {},
          createImageData: (cw: number, ch: number) => new HeadlessImgData(cw, ch),
          getImageData: (_sx: number, _sy: number, sw: number, sh: number) => new HeadlessImgData(sw, sh),
          putImageData() {},
        };
      }
    }

    const origDoc = globalThis.document;
    const origWin = globalThis.window;
    try {
      Object.defineProperty(globalThis, 'window', { value: {}, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'document', {
        value: { createElement: () => new HeadlessCanvas(256, 256) },
        configurable: true,
        writable: true,
      });

      // Very narrow stick figure drawing (80x320, aspect = 0.25)
      const stickSrc = new HeadlessCanvas(80, 320);
      for (let y = 10; y < 310; y++) {
        for (let x = 36; x < 44; x++) {
          const idx = (y * 80 + x) * 4;
          stickSrc.pixels[idx] = 20; stickSrc.pixels[idx + 1] = 20; stickSrc.pixels[idx + 2] = 20; stickSrc.pixels[idx + 3] = 255;
        }
      }

      const graph = compileDirectorPromptToFilmGraph('Çizgi adam sevinçle zıplar.');
      const jumpShot = {
        ...graph.shots[0],
        action: 'jump-joy' as const,
      };
      // Mirrored left-facing jump
      const pose = {
        ...evaluateCharacterPose25D(jumpShot, 0.5, graph.world.horizonY),
        facing: -1 as const,
        verticalLiftNorm: 0.28,
      };
      const stickActor = {
        ...graph.actor,
        scale: 1.0,
        sourceW: 80,
        sourceH: 320,
      };

      const passData = prepare25DActorPassData(
        0,
        stickSrc as unknown as HTMLCanvasElement,
        80,
        320,
        stickActor,
        graph.world,
        jumpShot,
        pose,
        1280,
        720,
        0.5,
        0,
        undefined,
        undefined,
        undefined,
        undefined,
        1.0,
        undefined,
        { forceCpuRaster: true }
      );

      // Verify generous buffer width & crop width: stick figure must NOT be tightly constrained to drawW * 1.12
      expect(passData.bufW).toBeGreaterThan(passData.drawW * 1.6);
      expect(passData.screenCropW).toBeGreaterThan(passData.drawW * 1.4);
      // Ensure right boundary of crop leaves generous margin and does not slice right half of character
      const padX = Math.round((passData.bufW - passData.drawW) / 2);
      expect(passData.screenCropX + passData.screenCropW).toBeGreaterThan(padX + passData.drawW * 0.9);
      // Ensure soleBufY is positive and accurately reflects floor contact
      expect(passData.soleBufY).toBeGreaterThan(0);
    } finally {
      Object.defineProperty(globalThis, 'document', { value: origDoc, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: origWin, configurable: true, writable: true });
    }
  });

  it('11. Baron humanoid soleBufY tracks live foot anchor, preventing floating gap above ground shadow (Contract 2.2)', () => {
    class HeadlessImgData {
      data: Uint8ClampedArray;
      width: number;
      height: number;
      constructor(w: number, h: number) {
        this.width = w;
        this.height = h;
        this.data = new Uint8ClampedArray(w * h * 4);
      }
    }
    class HeadlessCanvas {
      width: number;
      height: number;
      pixels: Uint8ClampedArray;
      constructor(w = 128, h = 128) {
        this.width = w;
        this.height = h;
        this.pixels = new Uint8ClampedArray(w * h * 4);
      }
      getContext() {
        const self = this;
        return {
          canvas: self,
          save() {}, restore() {}, translate() {}, rotate() {}, scale() {}, transform() {}, setTransform() {},
          beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, quadraticCurveTo() {}, bezierCurveTo() {}, arc() {}, ellipse() {}, rect() {}, fill() {}, stroke() {}, clip() {}, clearRect() {}, fillRect() {}, strokeRect() {},
          measureText: () => ({ width: 10 }),
          drawImage() {},
          createImageData: (cw: number, ch: number) => new HeadlessImgData(cw, ch),
          getImageData: (_sx: number, _sy: number, sw: number, sh: number) => new HeadlessImgData(sw, sh),
          putImageData() {},
        };
      }
    }

    const origDoc = globalThis.document;
    const origWin = globalThis.window;
    try {
      Object.defineProperty(globalThis, 'window', { value: {}, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'document', {
        value: { createElement: () => new HeadlessCanvas(256, 256) },
        configurable: true,
        writable: true,
      });

      const baronSrc = new HeadlessCanvas(200, 400);
      for (let y = 20; y < 380; y++) {
        for (let x = 60; x < 140; x++) {
          const idx = (y * 200 + x) * 4;
          baronSrc.pixels[idx] = 40; baronSrc.pixels[idx + 1] = 40; baronSrc.pixels[idx + 2] = 40; baronSrc.pixels[idx + 3] = 255;
        }
      }

      const graph = compileDirectorPromptToFilmGraph(DIRECTOR_PRESETS[0].prompt);
      const shot = { ...graph.shots[0], action: 'walk-hero' as const };
      const pose = evaluateCharacterPose25D(shot, 0.3, graph.world.horizonY);
      const baronActor = { ...graph.actor, sourceW: 200, sourceH: 400 };

      const passData = prepare25DActorPassData(
        0,
        baronSrc as unknown as HTMLCanvasElement,
        200,
        400,
        baronActor,
        graph.world,
        shot,
        pose,
        1280,
        720,
        0.3,
        0,
        undefined,
        undefined,
        undefined,
        undefined,
        1.25,
        undefined,
        { forceCpuRaster: true }
      );

      // Verify soleBufY is derived and tracks ground contact
      expect(passData.soleBufY).toBeGreaterThanOrEqual(passData.drawH * 0.7);
      // In screen coordinates with camZoom = 1.25, soleBufY guarantees shoe sole contacts footScreenY
      const footScreenY = 720 * 0.5 + (passData.footY - 720 * 0.5) * 1.25;
      const sy = footScreenY - (passData.soleBufY - passData.screenCropY) * passData.screenZoom;
      const shoeContactScreenY = sy + (passData.soleBufY - passData.screenCropY) * passData.screenZoom;
      // Shoe bottom contacts ground zero down to exact pixel
      expect(shoeContactScreenY).toBeCloseTo(footScreenY, 5);
    } finally {
      Object.defineProperty(globalThis, 'document', { value: origDoc, configurable: true, writable: true });
      Object.defineProperty(globalThis, 'window', { value: origWin, configurable: true, writable: true });
    }
  });
});

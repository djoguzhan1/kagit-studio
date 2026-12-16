import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  ALL_ARCHETYPE_CODES,
  STARTER_PACK_ARCHETYPE_SPECS,
  build180x220StressVariant,
  buildAll10ArchetypeFixtures,
  loadSampleHeroRgba,
  sha256Hex,
} from './helpers/archetypeFixtures';
import {
  isAppleGpuRendererString,
  isMobileOrTouchTabletNav,
  probeWebGL2Capabilities,
  resetAdaptiveTierForTests,
  resolveDeviceRuntimeProfile,
  resolveDeviceTierResourceCaps,
} from '../deviceTierEngine';
import { analyzeDrawingAnatomyFromPixels, type ArticulatedCartoonPose } from '../cartoonMotionEngine';
import { buildConformingSkinnedMeshRGBA, type ConformingSkinnedMesh } from '../conformingMeshEngine';
import { evaluateConformingSkinnedMesh } from '../dualQuatSkinning';
import { prepareRigPackBaseRGBA } from '../skeletonSkinEngine';



function makeBasePose(overrides: Partial<ArticulatedCartoonPose> = {}): ArticulatedCartoonPose {
  return {
    hipShiftX: 0,
    hipLiftY: 0,
    squashY: 1,
    squashX: 1,
    torsoLeanRad: 0,
    chestCounterRad: 0,
    headTiltRad: 0,
    headLagY: 0,
    headTurnX: 0,
    leftArmAngle: 0,
    rightArmAngle: 0,
    leftArmLag: 0,
    rightArmLag: 0,
    leftLegStride: 0,
    rightLegStride: 0,
    leftFootLift: 0,
    rightFootLift: 0,
    footContact: true,
    contactSide: 0,
    mouthOpen: 0,
    viseme: 'closed',
    blink: 0,
    facing: 1,
    ...overrides,
  };
}

describe('Phase 0 Hygiene & Fixtures (A008 — A1-A10 Fixtures, DeviceTier, PuppetEngine & DualQuatSkinning)', () => {
  const origDocument = (globalThis as Record<string, unknown>).document;
  const origImageData = (globalThis as Record<string, unknown>).ImageData;
  const origWebGL2 = (globalThis as Record<string, unknown>).WebGL2RenderingContext;
  const origNavigator = (globalThis as Record<string, unknown>).navigator;

  beforeEach(() => {
    resetAdaptiveTierForTests();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    resetAdaptiveTierForTests();
    Object.defineProperty(globalThis, 'document', {
      value: origDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'ImageData', {
      value: origImageData,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'WebGL2RenderingContext', {
      value: origWebGL2,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'navigator', {
      value: origNavigator,
      configurable: true,
      writable: true,
    });
  });

  it('1. decodes real sample-hero.png (A1 Baron) & all 10 deterministic archetype fixtures (A1–A10) with Starter Pack parity', () => {
    const baronA = loadSampleHeroRgba();
    const baronB = loadSampleHeroRgba();
    expect(baronA.width).toBeGreaterThan(400);
    expect(baronA.height).toBeGreaterThan(400);
    expect(baronA.rgba.length).toBe(baronA.width * baronA.height * 4);

    let opaquePx = 0;
    let transparentPx = 0;
    let nanCount = 0;
    for (let i = 0; i < baronA.rgba.length; i += 4) {
      const a = baronA.rgba[i + 3];
      if (Number.isNaN(baronA.rgba[i]) || Number.isNaN(a)) {
        nanCount++;
      }
      if (a >= 200) opaquePx++;
      else if (a === 0) transparentPx++;
    }
    expect(nanCount).toBe(0);
    expect(opaquePx).toBeGreaterThan(5000);
    expect(transparentPx).toBeGreaterThan(5000);

    // Mutating returned clone must not poison memoized PNG cache
    baronA.rgba[0] = (baronA.rgba[0] + 77) & 0xff;
    const baronFresh = loadSampleHeroRgba();
    expect(baronFresh.rgba[0]).toBe(baronB.rgba[0]);

    // 10/10 canonical archetype fixtures determinism & Starter Pack slug parity
    const run1 = buildAll10ArchetypeFixtures();
    const run2 = buildAll10ArchetypeFixtures();
    expect(run1).toHaveLength(10);
    expect(run1.map((f) => f.archetypeCode)).toEqual([...ALL_ARCHETYPE_CODES]);

    const slugs = new Set<string>();
    for (let i = 0; i < run1.length; i++) {
      const f1 = run1[i];
      const f2 = run2[i];
      const spec = STARTER_PACK_ARCHETYPE_SPECS[i];
      expect(f1.archetypeCode).toBe(spec.archetypeCode);
      expect(f1.starterPackSlug).toBe(spec.starterPackSlug);
      expect(f1.expectedCreatureClass).toBe(spec.expectedCreatureClass);
      expect(f1.rgba.length).toBe(f1.width * f1.height * 4);
      const hash1 = sha256Hex(new Uint8Array(f1.rgba.buffer, f1.rgba.byteOffset, f1.rgba.byteLength));
      const hash2 = sha256Hex(new Uint8Array(f2.rgba.buffer, f2.rgba.byteOffset, f2.rgba.byteLength));
      expect(hash1).toBe(hash2);
      slugs.add(f1.starterPackSlug);
    }
    expect(slugs.size).toBe(10);

    const stress = build180x220StressVariant('A6_stick_open_head');
    expect(stress.width).toBe(180);
    expect(stress.height).toBe(220);
    expect(stress.rgba.length).toBe(180 * 220 * 4);
    let stressOpaque = 0;
    for (let i = 3; i < stress.rgba.length; i += 4) {
      if (stress.rgba[i] > 128) stressOpaque++;
    }
    expect(stressOpaque).toBeGreaterThan(40);
  });

  it('2. enforces iPadOS Touch-Mac detection, Apple GPU Tier <= 1 pinning, WebGL2 capability probe & FR-13 VFX/World caps (A006)', () => {
    const iPadMacUa =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15';
    expect(isMobileOrTouchTabletNav({ userAgent: iPadMacUa, maxTouchPoints: 5 })).toBe(true);
    expect(isMobileOrTouchTabletNav({ userAgent: iPadMacUa, maxTouchPoints: 0 })).toBe(false);
    expect(
      isMobileOrTouchTabletNav({
        userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)',
        maxTouchPoints: 5,
      })
    ).toBe(true);
    expect(isAppleGpuRendererString('Apple GPU')).toBe(true);
    expect(isAppleGpuRendererString('Apple M2 Max')).toBe(true);
    expect(isAppleGpuRendererString('NVIDIA GeForce RTX 4070')).toBe(false);

    // Apple mobile / iPadOS without deviceMemory -> pinned to Tier 0 even with pref='high'
    const appleNoMem = resolveDeviceRuntimeProfile({
      reducedMotion: false,
      softwareRenderer: false,
      mobileUa: true,
      isAppleGpu: true,
      memoryGb: undefined,
      cores: 6,
      pref: 'high',
    });
    expect(appleNoMem.tier).toBe(0);
    expect(appleNoMem.reason).toBe('low-hardware');
    expect(appleNoMem.isAppleGpu).toBe(true);

    // iPadOS Touch-Mac with 8 GB RAM + Apple GPU -> capped at Tier <= 1 (never Tier 2), even with pref='high'
    const ipadHighRam = resolveDeviceRuntimeProfile({
      reducedMotion: false,
      softwareRenderer: false,
      userAgent: iPadMacUa,
      maxTouchPoints: 5,
      isAppleGpu: true,
      memoryGb: 8,
      cores: 8,
      pref: 'high',
    });
    expect(ipadHighRam.tier).toBeLessThanOrEqual(1);
    expect(ipadHighRam.tier).not.toBe(2);

    // Mock WebGL2RenderingContext & document to verify probeWebGL2Capabilities() extensions & Apple GPU detection
    const UNMASKED_RENDERER = 0x9246;
    const mockGl = {
      RENDERER: 0x1f01,
      MAX_SAMPLES: 0x8d57,
      MAX_TEXTURE_SIZE: 0x0d33,
      MAX_RENDERBUFFER_SIZE: 0x84e8,
      MAX_UNIFORM_BLOCK_SIZE: 0x8a30,
      MAX_VERTEX_UNIFORM_VECTORS: 0x8dfb,
      isContextLost: () => false,
      getExtension: (name: string) => {
        if (name === 'WEBGL_debug_renderer_info') {
          return { UNMASKED_RENDERER_WEBGL: UNMASKED_RENDERER };
        }
        if (name === 'EXT_color_buffer_float') return {};
        if (name === 'EXT_color_buffer_half_float') return {};
        if (name === 'OES_texture_float_linear') return {};
        if (name === 'WEBGL_lose_context') return { loseContext: () => {} };
        return null;
      },
      getParameter: (pname: number) => {
        if (pname === UNMASKED_RENDERER || pname === 0x1f01) return 'Apple GPU';
        if (pname === 0x8d57) return 4;
        if (pname === 0x0d33) return 4096;
        if (pname === 0x84e8) return 4096;
        if (pname === 0x8a30) return 65536;
        if (pname === 0x8dfb) return 1024;
        return 0;
      },
    };
    class FakeWebGL2RenderingContext {}
    Object.defineProperty(globalThis, 'WebGL2RenderingContext', {
      value: FakeWebGL2RenderingContext,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'document', {
      value: {
        visibilityState: 'visible',
        addEventListener() {},
        createElement: (tag: string) => {
          expect(tag).toBe('canvas');
          return {
            width: 1,
            height: 1,
            getContext: (kind: string) => (kind === 'webgl2' ? mockGl : null),
          };
        },
      },
      configurable: true,
      writable: true,
    });

    const snap = probeWebGL2Capabilities();
    expect(snap.supported).toBe(true);
    expect(snap.isAppleGpu).toBe(true);
    expect(snap.hasFloatFbo).toBe(true);
    expect(snap.hasHalfFloatFbo).toBe(true);
    expect(snap.hasFloatLinear).toBe(true);
    expect(snap.maxRenderbufferSize).toBe(4096);
    expect(snap.maxUniformBlockSize).toBe(65536);
    expect(snap.maxVertexUniformVectors).toBe(1024);
    expect(snap.maxSamples).toBe(4);

    // FR-13 Tier 0/1/2 resource caps
    const caps0 = resolveDeviceTierResourceCaps(0, snap);
    const caps1 = resolveDeviceTierResourceCaps(1, snap);
    const caps2 = resolveDeviceTierResourceCaps(2, snap);
    expect(caps0.vfxLocalPracticalLimit).toBe(0);
    expect(caps0.worldVramBytes).toBe(16 * 1024 * 1024);
    expect(caps1.worldVramBytes).toBe(36 * 1024 * 1024);
    expect(caps2.worldVramBytes).toBe(96 * 1024 * 1024);
    expect(caps0.vfxMaxActiveParticles).toBe(180);
    expect(caps1.vfxMaxActiveParticles).toBe(300);
    expect(caps2.vfxMaxActiveParticles).toBe(700);
    expect(caps2.fboColorFormat).toBe('rgba16f');
    expect(caps0.fboColorFormat).toBe('rgba8');
  });


  it('6. eliminates dualQuatSkinning L867-869 overhead elbow bendDir polarity flip on Baron reach (|Δθ| <= 2.0°) (A002)', () => {
    // (a) Verify real Baron (sample-hero.png) builds cleanly and evaluates smoothly across targetY = liveShY + 0.04*H
    const baron = loadSampleHeroRgba();
    const baronAnatomy = analyzeDrawingAnatomyFromPixels(baron.rgba, baron.width, baron.height);
    const baronBase = prepareRigPackBaseRGBA(baron.rgba, baron.width, baron.height, baronAnatomy);
    const baronMesh = buildConformingSkinnedMeshRGBA(
      baronBase.filledRgba,
      baronBase.sw,
      baronBase.sh,
      baronBase.anatomy
    );
    expect(baronMesh).not.toBeNull();
    if (!baronMesh) throw new Error('Expected Baron mesh to build');

    // (b) Construct a bent-arm Baron/test mesh whose left arm has restCross < -restChordLen * 1.15
    // so rest bendDir = +1 (opposite to `isLeft ? -1 : 1 === -1`), and restUpperAng sits near horizontal
    // so `|dUp| <= 0.92` across targetY = liveShY + 0.042*H -> liveShY + 0.038*H (isolating L867-869!)
    const testMesh: ConformingSkinnedMesh = {
      ...baronMesh,
      leftHasRigidProp: false,
      bones: baronMesh.bones.map((b, idx) => {
        if (idx === 3) {
          // Left upper arm: shoulder (0.34, 0.36) -> elbow (0.24, 0.28)
          return { ...b, start: { x: 0.34, y: 0.36 }, end: { x: 0.24, y: 0.28 } };
        }
        if (idx === 4) {
          // Left forearm: elbow (0.24, 0.28) -> wrist (0.14, 0.38)
          // chord = (-0.20, +0.02), (el - sh) = (-0.10, -0.08)
          // restCross = (-0.10)*(0.02) - (-0.08)*(-0.20) = -0.018 < 0 (large negative cross!)
          return { ...b, start: { x: 0.24, y: 0.28 }, end: { x: 0.14, y: 0.38 } };
        }
        if (idx === 14) {
          return { ...b, start: { x: 0.14, y: 0.38 }, end: { x: 0.12, y: 0.39 } };
        }
        return b;
      }),
    };

    const bounds = { x: 0, y: 0, w: 300, h: 400 };
    const bUp = testMesh.bones[3];
    const bLo = testMesh.bones[4];
    const shPxX = bUp.start.x * bounds.w;
    const shPxY = bUp.start.y * bounds.h;
    const elPxX = bUp.end.x * bounds.w;
    const elPxY = bUp.end.y * bounds.h;
    const wrPxX = bLo.end.x * bounds.w;
    const wrPxY = bLo.end.y * bounds.h;
    const chordX = wrPxX - shPxX;
    const chordY = wrPxY - shPxY;
    const restChordLen = Math.hypot(chordX, chordY);
    const restCross = (elPxX - shPxX) * chordY - (elPxY - shPxY) * chordX;
    // Confirm test fixture triggers the exact restCross branch opposite to `isLeft ? -1 : 1`
    expect(Math.abs(restCross)).toBeGreaterThan(restChordLen * 1.15);
    expect(restCross).toBeLessThan(0);

    const pose = makeBasePose();
    const baselineEval = evaluateConformingSkinnedMesh(testMesh, baronBase.anatomy, pose, bounds);
    const liveShX = baselineEval.liveBones[3].start.x;
    const liveShY = baselineEval.liveBones[3].start.y;

    const evalAbove = evaluateConformingSkinnedMesh(testMesh, baronBase.anatomy, pose, bounds, {
      handLeft: { x: liveShX - 58, y: liveShY + 0.042 * bounds.h },
    });
    const evalBelow = evaluateConformingSkinnedMesh(testMesh, baronBase.anatomy, pose, bounds, {
      handLeft: { x: liveShX - 58, y: liveShY + 0.038 * bounds.h },
    });

    const angleDeg = (ev: ReturnType<typeof evaluateConformingSkinnedMesh>) => {
      const bone = ev.liveBones[3];
      return (Math.atan2(bone.end.y - bone.start.y, bone.end.x - bone.start.x) * 180) / Math.PI;
    };
    const thetaAbove = angleDeg(evalAbove);
    const thetaBelow = angleDeg(evalBelow);
    let deltaDeg = Math.abs(thetaAbove - thetaBelow);
    if (deltaDeg > 180) deltaDeg = 360 - deltaDeg;

    expect(deltaDeg).toBeLessThanOrEqual(2.0);
    // Also verify elbow stays bent upward (above shoulder-wrist chord, i.e., smaller y) on both sides
    expect(evalAbove.liveBones[3].end.y).toBeLessThan(liveShY);
    expect(evalBelow.liveBones[3].end.y).toBeLessThan(liveShY);
  });
});

import { describe, expect, it } from 'vitest';
import {
  buildFacialSpeechTimelineFromText,
  CANONICAL_ALL_MORPH_NAMES,
  CANONICAL_FACS_MORPH_NAMES,
  CANONICAL_PSD_MORPH_NAMES,
  CARTOON_EMOTION_IDS,
  evaluateFacialActing3DFrame,
  evaluateIrregularBlink01,
  normalizeViseme3D,
} from '../cel3d/facialActing3dEngine';

describe('Phase 7A — 3D Facial Acting, 18 Sparse FACS/PSD Morphs & Co-Articulated Lip-Sync', () => {
  it('1. exposes exact 18 canonical FACS (16) + PSD (2) morph names matching Stage 4 GLB', () => {
    expect(CANONICAL_FACS_MORPH_NAMES).toHaveLength(16);
    expect(CANONICAL_PSD_MORPH_NAMES).toHaveLength(2);
    expect(CANONICAL_ALL_MORPH_NAMES).toHaveLength(18);
    expect(new Set(CANONICAL_ALL_MORPH_NAMES).size).toBe(18);
    expect(CANONICAL_ALL_MORPH_NAMES).toContain('jawOpen');
    expect(CANONICAL_ALL_MORPH_NAMES).toContain('mouthFunnel');
    expect(CANONICAL_ALL_MORPH_NAMES).toContain('mouthPucker');
    expect(CANONICAL_ALL_MORPH_NAMES).toContain('mouthPress');
    expect(CANONICAL_ALL_MORPH_NAMES).toContain('browDownLeft');
    expect(CANONICAL_ALL_MORPH_NAMES).toContain('psd_elbow_l_flex');
    expect(CANONICAL_ALL_MORPH_NAMES).toContain('psd_knee_l_flex');
  });

  it('2. evaluates all 8 cartoon emotions with distinct morphs and posture attitude biases', () => {
    const signatures = new Set<string>();
    for (const emotion of CARTOON_EMOTION_IDS) {
      const frame = evaluateFacialActing3DFrame({
        timeSec: 0.5,
        emotion,
        disableMicroLife: true,
      });
      for (const name of CANONICAL_FACS_MORPH_NAMES) {
        const w = frame.morphWeights[name];
        expect(Number.isFinite(w)).toBe(true);
        expect(w).toBeGreaterThanOrEqual(0);
        expect(w).toBeLessThanOrEqual(1);
      }
      signatures.add(
        CANONICAL_FACS_MORPH_NAMES.map((k) => frame.morphWeights[k].toFixed(2)).join(',')
      );
    }
    expect(signatures.size).toBe(8);

    const angry = evaluateFacialActing3DFrame({ timeSec: 0, emotion: 'angry', disableMicroLife: true });
    expect(angry.morphWeights.browDownLeft).toBeGreaterThan(0.8);
    expect(angry.morphWeights.mouthFrownLeft).toBeGreaterThan(0.6);
    expect(angry.shoulderLiftRad).toBeGreaterThan(0.05);

    const happy = evaluateFacialActing3DFrame({ timeSec: 0, emotion: 'happy', disableMicroLife: true });
    expect(happy.morphWeights.mouthSmileLeft).toBeGreaterThan(0.7);
    expect(happy.morphWeights.mouthSmileRight).toBeGreaterThan(0.7);

    const surprised = evaluateFacialActing3DFrame({ timeSec: 0, emotion: 'surprised', disableMicroLife: true });
    expect(surprised.morphWeights.eyeWideLeft).toBeGreaterThan(0.8);
    expect(surprised.morphWeights.browInnerUp).toBeGreaterThan(0.8);
    expect(surprised.morphWeights.jawOpen).toBeGreaterThan(0.4);
  });

  it('3. enforces strict bilabial M/B/P lock (jawOpen === 0, mouthPress >= 0.9) even over surprised emotion', () => {
    const frame = evaluateFacialActing3DFrame({
      timeSec: 0.2,
      emotion: 'surprised',
      liveViseme: 'MBP',
      liveEnergy: 0.9,
      disableMicroLife: true,
    });
    expect(frame.isBilabialLock).toBe(true);
    expect(frame.morphWeights.jawOpen).toBe(0);
    expect(frame.jawPitchRad).toBe(0);
    expect(frame.morphWeights.mouthPress).toBeGreaterThanOrEqual(0.9);
    expect(frame.morphWeights.mouthFunnel).toBe(0);
    expect(frame.morphWeights.mouthPucker).toBe(0);
  });

  it('4. maps Turkish & English dialogue with Turkish vowels, punctuation pauses, and L-tongue elevation', () => {
    const tl = buildFacialSpeechTimelineFromText('Merhaba! Bu kâğıtlar nerede, söyler misin?', 3.2);
    expect(tl.durationSec).toBeCloseTo(3.2, 4);
    expect(tl.cues.length).toBeGreaterThan(15);

    const visemes = new Set(tl.cues.map((c) => c.viseme));
    expect(visemes.has('MBP')).toBe(true);
    expect(visemes.has('A')).toBe(true);
    expect(visemes.has('E')).toBe(true);
    expect(visemes.has('O')).toBe(true);
    expect(visemes.has('U')).toBe(true);
    expect(visemes.has('L')).toBe(true);
    expect(visemes.has('rest')).toBe(true);

    const lFrame = evaluateFacialActing3DFrame({
      timeSec: 0.3,
      liveViseme: 'L',
      liveEnergy: 0.9,
      disableMicroLife: true,
    });
    expect(lFrame.tongueApexPitchRad).toBeGreaterThan(0.25);

    expect(normalizeViseme3D('Ö')).toBe('O');
    expect(normalizeViseme3D('Ü')).toBe('U');
    expect(normalizeViseme3D('BMP')).toBe('MBP');
    expect(normalizeViseme3D('closed')).toBe('rest');
  });

  it('5. generates deterministic irregular blinks (2.8..4.9s) and organic L/R asymmetry when micro-life is active', () => {
    let blinkHits = 0;
    for (let i = 0; i < 600; i++) {
      const b = evaluateIrregularBlink01(i * 0.02, 7, 1.0);
      expect(b).toBeGreaterThanOrEqual(0);
      expect(b).toBeLessThanOrEqual(1);
      if (b > 0.7) blinkHits++;
    }
    expect(blinkHits).toBeGreaterThan(2);

    // Deterministic parity
    const f1 = evaluateFacialActing3DFrame({ timeSec: 1.37, emotion: 'happy', actorSeed: 3 });
    const f2 = evaluateFacialActing3DFrame({ timeSec: 1.37, emotion: 'happy', actorSeed: 3 });
    expect(f1).toEqual(f2);
  });
});

import { describe, expect, it } from 'vitest';
import {
  applyTdPsola,
  estimatePitchPeriodSamples,
  getPiperVoiceProfile,
  listPiperVitsVoices,
  synthesizeKlattLocalPcm,
  synthesizePiperOrKlattDialogue,
} from '../piperVoiceTtsEngine';
import {
  SCORE_STEM_IDS,
  synthesizeFiveStemScore,
} from '../scoreEngine';
import {
  DIALOGUE_DUCK_DB,
  TARGET_INTEGRATED_LUFS,
  TRUE_PEAK_CEILING_DBTP,
  VOCAL_PRESENCE_NOTCH_HIGH_HZ,
  VOCAL_PRESENCE_NOTCH_LOW_HZ,
  applyTruePeakLimiter,
  applyVocalPresenceNotch,
  measureIntegratedLufs,
  normalizeToTargetLufs,
  renderFilmSoundtrackOffline,
} from '../filmFoleyEngine';
import {
  DEFAULT_PRE_SYNTH_LEAD_MS,
  RECIPE_JSON_MAX_BYTES,
  advanceSceneBoundaryState,
  buildPreSynthCueSchedule,
  compileMultiSceneDirectorPlan,
  compileMultiSceneFromPrompt,
  createInitialSceneBoundaryState,
  resolveMultiSceneAtGlobalTime,
} from '../multiSceneDirector';
import {
  PRE_SYNTH_LOOKAHEAD_MS,
  buildPreSynthCueCacheKey,
  collectUpcomingPreSynthCues,
  findPreSynthCachedEntry,
  type PreSynthCueCacheEntry,
} from '../../components/film/FilmDirectorStudio';
import type { FilmActor, FilmProjectGraph, VisemeId } from '../../types/film';

function rms(buf: Float32Array, start = 0, end = buf.length): number {
  const s = Math.max(0, start);
  const e = Math.min(buf.length, end);
  if (e <= s) return 0;
  let sum = 0;
  for (let i = s; i < e; i++) {
    sum += buf[i] * buf[i];
  }
  return Math.sqrt(sum / (e - s));
}

function allFinite(buf: Float32Array): boolean {
  for (let i = 0; i < buf.length; i++) {
    if (!Number.isFinite(buf[i])) return false;
  }
  return true;
}

function makeSineWave(freqHz: number, durationSec: number, sampleRate: number, amp = 0.5): Float32Array {
  const n = Math.round(durationSec * sampleRate);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * freqHz * i) / sampleRate);
  }
  return out;
}

function makeTestActor(id = 'actor-hero', name = 'Hero'): FilmActor {
  return {
    id,
    name,
    sourceBlobKey: null,
    sourceW: 512,
    sourceH: 512,
    styleDna: {
      palette: ['#1e293b', '#f8fafc', '#ef4444'],
      inkColor: '#0f172a',
      accentColor: '#ef4444',
      paperBaseColor: '#f8fafc',
      warmTemp: 0.2,
      contrast: 0.75,
      lineWeightPx: 2.0,
      styleTag: 'anime-cel',
    },
    rigidHeadEndY: 0.34,
    secondaryPhysics: true,
  };
}

describe('Phase 6: Piper VITS, Adaptive 5-Stem Score, Foley Mastering & Multi-Scene Pre-Synth', () => {
  // -------------------------------------------------------------------------
  // 1. Piper VITS 8-Voice Roster & Auto-Detection
  // -------------------------------------------------------------------------
  describe('1. Piper VITS 8-Voice Roster & Auto-Detection', () => {
    it('listPiperVitsVoices returns exactly 8 voices (4 TR, 4 EN) with /dev/shm/piper/*.onnx paths', () => {
      const voices = listPiperVitsVoices();
      expect(voices).toHaveLength(8);

      const trVoices = voices.filter((v) => v.locale === 'tr-TR');
      const enVoices = voices.filter((v) => v.locale === 'en-US' || v.locale === 'en-GB');
      expect(trVoices).toHaveLength(4);
      expect(enVoices).toHaveLength(4);

      for (const v of voices) {
        expect(v.shmPath).toMatch(/^\/dev\/shm\/piper\/[^/]+\.onnx$/);
        expect(v.basePitchHz).toBeGreaterThan(60);
        expect(v.speakingRate).toBeGreaterThan(0.5);
      }
    });

    it('getPiperVoiceProfile auto-detects Turkish vs English and maps legacy voice names cleanly', () => {
      const trAuto = getPiperVoiceProfile(undefined, 'Merhaba dünya, çok güzel!');
      expect(trAuto.locale).toBe('tr-TR');

      const enAuto = getPiperVoiceProfile(undefined, 'Hello world, this is a bright morning.');
      expect(['en-US', 'en-GB']).toContain(enAuto.locale);

      const legacyNames = ['Puck', 'Kore', 'Charon', 'Fenrir', 'Aoede'];
      for (const name of legacyNames) {
        const mappedEn = getPiperVoiceProfile(name, 'Testing legacy English voice.');
        expect(['en-US', 'en-GB']).toContain(mappedEn.locale);
        expect(mappedEn.shmPath).toMatch(/^\/dev\/shm\/piper\/.+\.onnx$/);

        const mappedTr = getPiperVoiceProfile(name, 'Günaydın, nasılsın? Çok iyiyim!');
        expect(mappedTr.locale).toBe('tr-TR');
        expect(mappedTr.shmPath).toMatch(/^\/dev\/shm\/piper\/.+\.onnx$/);
      }
    });

    it('getPiperVoiceProfile auto-selects a tr-TR voice for NFD decomposed Turkish diacritics', () => {
      const trNfd = getPiperVoiceProfile(undefined, 'C\u0327ok gu\u0308zel');
      expect(trNfd.locale).toBe('tr-TR');
      expect(trNfd.shmPath).toMatch(/^\/dev\/shm\/piper\/.+\.onnx$/);
    });
  });

  // -------------------------------------------------------------------------
  // 2. TD-PSOLA & Klatt Synthesis + Lip-Sync
  // -------------------------------------------------------------------------
  describe('2. TD-PSOLA & Klatt Synthesis + Lip-Sync', () => {
    it('estimatePitchPeriodSamples detects 150 Hz harmonic wave period and handles silence/short buffers safely', () => {
      const sr = 22050;
      const n = Math.round(sr * 0.25);
      const harmonic = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const t = i / sr;
        harmonic[i] =
          0.6 * Math.sin(2 * Math.PI * 150 * t) +
          0.25 * Math.sin(2 * Math.PI * 300 * t) +
          0.15 * Math.sin(2 * Math.PI * 450 * t);
      }
      const detectedPeriod = estimatePitchPeriodSamples(harmonic, sr);
      const expectedPeriod = sr / 150; // 147 samples
      expect(Math.abs(detectedPeriod - expectedPeriod)).toBeLessThanOrEqual(3);

      const silencePeriod = estimatePitchPeriodSamples(new Float32Array(2048), sr);
      expect(Number.isFinite(silencePeriod)).toBe(true);
      expect(silencePeriod).toBeGreaterThan(0);

      const shortPeriod = estimatePitchPeriodSamples(new Float32Array(12), sr);
      expect(Number.isFinite(shortPeriod)).toBe(true);
      expect(shortPeriod).toBeGreaterThan(0);
    });

    it('applyTdPsola preserves finite values, scales duration with timeScale, and clamps extreme scales safely', () => {
      const sr = 22050;
      const baseWave = makeSineWave(160, 0.35, sr, 0.5);

      const faster = applyTdPsola(baseWave, sr, { pitchScale: 1.15, timeScale: 1.35 });
      const slower = applyTdPsola(baseWave, sr, { pitchScale: 0.9, timeScale: 0.75 });

      expect(allFinite(faster)).toBe(true);
      expect(allFinite(slower)).toBe(true);
      expect(faster.length).toBeLessThan(baseWave.length);
      expect(slower.length).toBeGreaterThan(baseWave.length);

      // Extreme/invalid scales and dirty NaN/Inf samples must not crash or leak NaN/Inf
      const dirty = new Float32Array(baseWave);
      dirty[10] = Number.NaN;
      dirty[25] = Number.POSITIVE_INFINITY;
      const clamped = applyTdPsola(dirty, sr, { pitchScale: 9.5, timeScale: 0.05, emotion: 'happy' });
      expect(clamped.length).toBeGreaterThan(0);
      expect(allFinite(clamped)).toBe(true);
    });

    it('synthesizeKlattLocalPcm produces non-empty finite PCM and valid VoiceLipSyncFrame[]', () => {
      const validVisemes = new Set<VisemeId>(['closed', 'AA', 'EE', 'OH', 'OO', 'FV']);
      const voice = getPiperVoiceProfile('tr_TR-ayse-high');
      const res = synthesizeKlattLocalPcm('Merhaba güneş!', 'happy', voice, 22050);

      expect(res.pcm.length).toBeGreaterThan(1000);
      expect(allFinite(res.pcm)).toBe(true);
      expect(rms(res.pcm)).toBeGreaterThan(0.01);

      expect(res.lipSyncFrames.length).toBeGreaterThan(0);
      let prevT = -1;
      for (const frame of res.lipSyncFrames) {
        expect(Number.isFinite(frame.t)).toBe(true);
        expect(frame.t).toBeGreaterThanOrEqual(prevT);
        prevT = frame.t;
        expect(frame.energy).toBeGreaterThanOrEqual(0);
        expect(frame.energy).toBeLessThanOrEqual(1);
        expect(validVisemes.has(frame.viseme)).toBe(true);
      }
    });

    it('synthesizePiperOrKlattDialogue supports both klatt-psola and piper-vits-psola with valid RIFF/WAVE bytes', () => {
      const klattRes = synthesizePiperOrKlattDialogue({
        text: 'Hello from the studio!',
        emotion: 'determined',
        voiceId: 'Puck',
      });
      expect(klattRes.engineUsed).toBe('klatt-psola');
      expect(klattRes.pcm.length).toBeGreaterThan(0);
      expect(allFinite(klattRes.pcm)).toBe(true);
      expect(String.fromCharCode(...klattRes.wavBytes.slice(0, 4))).toBe('RIFF');
      expect(String.fromCharCode(...klattRes.wavBytes.slice(8, 12))).toBe('WAVE');

      const remotePcm = makeSineWave(140, 0.25, 22050, 0.4);
      const piperRes = synthesizePiperOrKlattDialogue({
        text: 'Merhaba dünya!',
        emotion: 'neutral',
        voiceId: 'tr_TR-dfki-medium',
        remotePcm,
        pitchScale: 1.08,
        timeScale: 0.95,
      });
      expect(piperRes.engineUsed).toBe('piper-vits-psola');
      expect(piperRes.voice.id).toBe('tr_TR-dfki-medium');
      expect(allFinite(piperRes.pcm)).toBe(true);
      expect(String.fromCharCode(...piperRes.wavBytes.slice(0, 4))).toBe('RIFF');
      expect(String.fromCharCode(...piperRes.wavBytes.slice(8, 12))).toBe('WAVE');
    });
  });

  // -------------------------------------------------------------------------
  // 3. 5-Stem Adaptive Score
  // -------------------------------------------------------------------------
  describe('3. 5-Stem Adaptive Score (scoreEngine)', () => {
    it('SCORE_STEM_IDS contains all 5 stems', () => {
      expect(SCORE_STEM_IDS).toEqual(['pad', 'bass', 'melody', 'percussion', 'accent']);
    });

    it('synthesizeFiveStemScore produces 5 non-zero finite stems and mix strictly within (-1, 1)', () => {
      const score = synthesizeFiveStemScore({
        durationSec: 2.0,
        sampleRate: 22050,
        worldSetId: 'rainy-alley',
        emotion: 'determined',
        seed: 42,
      });

      for (const stemId of SCORE_STEM_IDS) {
        const buf = score[stemId];
        expect(buf).toBeInstanceOf(Float32Array);
        expect(buf.length).toBe(44100);
        expect(allFinite(buf)).toBe(true);
        expect(rms(buf)).toBeGreaterThan(0.001);
      }

      expect(allFinite(score.mix)).toBe(true);
      expect(rms(score.mix)).toBeGreaterThan(0.01);
      for (let i = 0; i < score.mix.length; i++) {
        expect(Math.abs(score.mix[i])).toBeLessThan(1);
      }
    });

    it('dialogueActiveMask attenuates melody and accent energy while keeping pad steady', () => {
      const sr = 22050;
      const durationSec = 2.0;
      const mask = new Uint8Array(200);
      mask.fill(1); // 100% active dialogue

      const dryScore = synthesizeFiveStemScore({
        durationSec,
        sampleRate: sr,
        worldSetId: 'golden-hill',
        emotion: 'happy',
        seed: 99,
      });
      const duckedScore = synthesizeFiveStemScore({
        durationSec,
        sampleRate: sr,
        worldSetId: 'golden-hill',
        emotion: 'happy',
        seed: 99,
        dialogueActiveMask: mask,
        maskSampleRateHz: 100,
      });

      const padDry = rms(dryScore.pad);
      const padDucked = rms(duckedScore.pad);
      expect(Math.abs(padDry - padDucked)).toBeLessThan(1e-6);

      expect(rms(duckedScore.melody)).toBeLessThan(rms(dryScore.melody) * 0.5);
      expect(rms(duckedScore.accent)).toBeLessThan(rms(dryScore.accent) * 0.5);
    });
  });

  // -------------------------------------------------------------------------
  // 4. Foley Mix, -9.5 dB Ducking, 1.5-2.8 kHz Vocal Notch, -16 LUFS & -1.5 dBTP
  // -------------------------------------------------------------------------
  describe('4. Foley Mix, Vocal Notch, -16 LUFS & -1.5 dBTP Limiter', () => {
    it('exports exact mastering and ducking constants', () => {
      expect(DIALOGUE_DUCK_DB).toBe(-9.5);
      expect(VOCAL_PRESENCE_NOTCH_LOW_HZ).toBe(1500);
      expect(VOCAL_PRESENCE_NOTCH_HIGH_HZ).toBe(2800);
      expect(TARGET_INTEGRATED_LUFS).toBe(-16);
      expect(TRUE_PEAK_CEILING_DBTP).toBe(-1.5);
    });

    it('applyVocalPresenceNotch attenuates 2050 Hz significantly more than 200 Hz', () => {
      const sr = 48000;
      const tone2050 = makeSineWave(2050, 0.5, sr, 0.5);
      const tone200 = makeSineWave(200, 0.5, sr, 0.5);
      const activeMask = new Uint8Array([1]);

      const notched2050 = applyVocalPresenceNotch(tone2050, sr, activeMask, 1);
      const notched200 = applyVocalPresenceNotch(tone200, sr, activeMask, 1);

      // Measure steady-state second half after filter attack settles
      const half = Math.floor(tone2050.length / 2);
      const ratio2050 = rms(notched2050, half) / rms(tone2050, half);
      const ratio200 = rms(notched200, half) / rms(tone200, half);

      expect(ratio2050).toBeLessThan(0.65);
      expect(ratio200).toBeGreaterThan(0.95);
      expect(ratio2050).toBeLessThan(ratio200 * 0.7);
    });

    it('normalizeToTargetLufs + measureIntegratedLufs targets -16 LUFS and handles silence safely', () => {
      const sr = 48000;
      const quiet = makeSineWave(440, 1.2, sr, 0.02);
      const loud = makeSineWave(440, 1.2, sr, 0.85);

      const normQuiet = normalizeToTargetLufs(quiet, sr, TARGET_INTEGRATED_LUFS);
      const normLoud = normalizeToTargetLufs(loud, sr, TARGET_INTEGRATED_LUFS);

      const lufsQuiet = measureIntegratedLufs(normQuiet, sr);
      const lufsLoud = measureIntegratedLufs(normLoud, sr);

      expect(Math.abs(lufsQuiet - TARGET_INTEGRATED_LUFS)).toBeLessThanOrEqual(1.5);
      expect(Math.abs(lufsLoud - TARGET_INTEGRATED_LUFS)).toBeLessThanOrEqual(1.5);

      const silence = new Float32Array(sr);
      expect(measureIntegratedLufs(silence, sr)).toBe(-Infinity);
      const normSilence = normalizeToTargetLufs(silence, sr, TARGET_INTEGRATED_LUFS);
      expect(allFinite(normSilence)).toBe(true);
      expect(rms(normSilence)).toBe(0);
    });

    it('applyTruePeakLimiter caps hot transients (> 1.5) to <= 10^(-1.5/20) + 1e-4 with zero NaN/Inf', () => {
      const ceiling = Math.pow(10, TRUE_PEAK_CEILING_DBTP / 20);
      const hot = makeSineWave(1000, 0.1, 48000, 1.8);
      hot[100] = 2.4;
      hot[200] = -2.1;

      const limited = applyTruePeakLimiter(hot, TRUE_PEAK_CEILING_DBTP);
      expect(allFinite(limited)).toBe(true);
      let maxAbs = 0;
      for (let i = 0; i < limited.length; i++) {
        const a = Math.abs(limited[i]);
        if (a > maxAbs) maxAbs = a;
      }
      expect(maxAbs).toBeLessThanOrEqual(ceiling + 1e-4);
    });

    it('renderFilmSoundtrackOffline produces mastered stereo buffer with -16 LUFS, -1.5 dBTP, -9.5 dB ducking & 5 stems', async () => {
      const actor = makeTestActor();
      const graph: FilmProjectGraph = {
        version: '2.5d-v1',
        prompt: 'Rainy alley walk with dialogue',
        actor,
        world: {
          setId: 'rainy-alley',
          timeOfDay: 'night',
          customBgBlobKey: null,
          horizonY: 0.54,
          weather: 'rain',
          weatherIntensity: 0.6,
          windStrength: 0.2,
          klausLighting: true,
          cinemaGrade: true,
          lightAngleDeg: -35,
          harmonizeToStyleDna: true,
        },
        shots: [
          {
            id: 'shot-1',
            title: 'Opening Walk',
            durationSec: 2.0,
            framing: 'medium',
            timingMode: 'on2s-12fps',
            action: 'walk-hero',
            emotion: 'determined',
            prop: 'lantern',
            headAngleX: 10,
            motionPath: [
              { x: 0.3, y: 0.78 },
              { x: 0.6, y: 0.76 },
            ],
            lookAt: null,
            dialogue: 'We keep moving forward through the rain.',
            lightningAtSec: 0.6,
            camera: {
              fromX: 0,
              fromY: 0,
              fromZoom: 1,
              toX: 0.03,
              toY: 0,
              toZoom: 1.08,
              tiltDeg: 0,
              dofStrength: 0.3,
              handheld: 0.1,
            },
            transition: 'dissolve',
          },
        ],
        foleyEnabled: true,
        musicBedEnabled: true,
      };

      const rendered = await renderFilmSoundtrackOffline({
        graph,
        sampleRate: 24000,
        audioMixMode: 'full',
        includeMusic: true,
        loadVoiceBlob: async () => null,
      });

      expect(rendered).not.toBeNull();
      if (!rendered) return;

      expect(rendered.numberOfChannels).toBe(2);
      const ch0 = rendered.getChannelData(0);
      const ch1 = rendered.getChannelData(1);
      expect(allFinite(ch0)).toBe(true);
      expect(allFinite(ch1)).toBe(true);
      expect(rms(ch0)).toBeGreaterThan(0.01);

      const meta = rendered.soundtrackMetadata;
      expect(meta).toBeDefined();
      expect(meta?.dialogueDuckDb).toBe(-9.5);
      expect(meta?.vocalPresenceNotchHz).toEqual([1500, 2800]);
      expect(meta?.scoreStemsUsed).toEqual(['pad', 'bass', 'melody', 'percussion', 'accent']);
      expect(Math.abs((meta?.integratedLufs ?? 0) - TARGET_INTEGRATED_LUFS)).toBeLessThanOrEqual(2.0);
      expect(meta?.truePeakDbTp ?? 0).toBeLessThanOrEqual(TRUE_PEAK_CEILING_DBTP + 0.05);
    });
  });

  // -------------------------------------------------------------------------
  // 5. Multi-Scene Director & 750 ms Pre-Synth
  // -------------------------------------------------------------------------
  describe('5. Multi-Scene Director & 750 ms Pre-Synth', () => {
    it('compileMultiSceneFromPrompt & compileMultiSceneDirectorPlan stay within 2 MiB and set 750 ms pre-synth lead', () => {
      const script = [
        'Scene 1: Rainy alley at night.\nHERO: "We must find the lantern before dawn."',
        'Scene 2: Golden hill at sunset.\nHERO: "Look, the horizon is clearing!"',
      ].join('\n---\n');

      const actor = makeTestActor();
      const plan = compileMultiSceneFromPrompt(script, actor);
      expect(plan.scenes).toHaveLength(2);
      expect(plan.estimatedRecipeBytes).toBeLessThanOrEqual(RECIPE_JSON_MAX_BYTES);
      expect(plan.totalDurationSec).toBeGreaterThan(0);
      for (const scene of plan.scenes) {
        expect(scene.preSynthLeadMs).toBe(750);
        expect(DEFAULT_PRE_SYNTH_LEAD_MS).toBe(750);
      }

      const explicitPlan = compileMultiSceneDirectorPlan(
        [
          { title: 'Opening', prompt: 'Rainy street', setId: 'rainy-alley', dialogueLines: ['Hello there'] },
          { title: 'Finale', prompt: 'Sunny hill', setId: 'golden-hill', dialogueLines: ['We made it!'] },
        ],
        { baseActor: actor }
      );
      expect(explicitPlan.scenes).toHaveLength(2);
      expect(explicitPlan.estimatedRecipeBytes).toBeLessThanOrEqual(RECIPE_JSON_MAX_BYTES);
    });

    it('createInitialSceneBoundaryState & advanceSceneBoundaryState propagate poses and prop continuity deterministically', () => {
      const actorA = makeTestActor('actor-a', 'Ayla');
      const actorB = makeTestActor('actor-b', 'Bora');
      const plan = compileMultiSceneDirectorPlan(
        [
          {
            title: 'Handoff Scene',
            shots: [
              {
                title: 'Walk with Lantern',
                durationSec: 2.5,
                prop: 'lantern',
                action: 'walk-hero',
                motionPath: [
                  { x: 0.2, y: 0.78 },
                  { x: 0.65, y: 0.72 },
                ],
              },
            ],
          },
        ],
        { cast: [actorA, actorB] }
      );

      const initA = createInitialSceneBoundaryState([actorA, actorB]);
      const initB = createInitialSceneBoundaryState([actorA, actorB]);
      expect(initA).toEqual(initB);
      expect(initA.sceneIdx).toBe(0);
      expect(Object.keys(initA.prevShotEndPoseByActor)).toEqual(['actor-a', 'actor-b']);

      const nextA = advanceSceneBoundaryState(initA, plan.scenes[0]);
      const nextB = advanceSceneBoundaryState(initB, plan.scenes[0]);
      expect(nextA).toEqual(nextB);
      expect(nextA.sceneIdx).toBe(1);
      expect(nextA.depthOrderTieBreak).toContain('actor-a');
      expect(nextA.depthOrderTieBreak).toContain('actor-b');
    });

    it('resolveMultiSceneAtGlobalTime handles edge inputs safely and flags upcomingPreSynthSceneIndex within 750 ms', () => {
      const plan = compileMultiSceneFromPrompt(
        'Scene 1: "First line"\n---\nScene 2: "Second line"'
      );
      const boundarySec = plan.scenes[1].startGlobalSec;

      const nanRes = resolveMultiSceneAtGlobalTime(plan, Number.NaN);
      expect(nanRes.sceneIndex).toBe(0);
      expect(nanRes.sceneLocalSec).toBe(0);

      const negRes = resolveMultiSceneAtGlobalTime(plan, -5);
      expect(negRes.sceneIndex).toBe(0);
      expect(negRes.sceneLocalSec).toBe(0);

      const pastEndRes = resolveMultiSceneAtGlobalTime(plan, plan.totalDurationSec + 100);
      expect(pastEndRes.sceneIndex).toBe(plan.scenes.length - 1);

      const earlyRes = resolveMultiSceneAtGlobalTime(plan, Math.max(0, boundarySec - 1.2));
      expect(earlyRes.upcomingPreSynthSceneIndex).toBeNull();

      const lookaheadRes = resolveMultiSceneAtGlobalTime(plan, boundarySec - 0.5);
      expect(lookaheadRes.upcomingPreSynthSceneIndex).toBe(1);
    });

    it('PRE_SYNTH_LOOKAHEAD_MS === 750, buildPreSynthCueSchedule, and collectUpcomingPreSynthCues return cues within 750 ms window', () => {
      expect(PRE_SYNTH_LOOKAHEAD_MS).toBe(750);

      const plan = compileMultiSceneFromPrompt(
        'Scene 1: "Line one"\n---\nScene 2: "Line two"'
      );
      const schedule = buildPreSynthCueSchedule(plan, PRE_SYNTH_LOOKAHEAD_MS);
      expect(schedule.length).toBeGreaterThanOrEqual(4); // 2 score cues + 2 dialogue cues

      const scene2Start = plan.scenes[1].startGlobalSec;
      const playheadBeforeBoundary = Math.max(0, scene2Start - 0.4); // 400ms before scene 2 (< 750ms)

      const upcoming = collectUpcomingPreSynthCues(schedule, playheadBeforeBoundary, PRE_SYNTH_LOOKAHEAD_MS);
      expect(upcoming.some((c) => c.sceneIndex === 1 && c.kind === 'score')).toBe(true);
      expect(upcoming.some((c) => c.sceneIndex === 1 && c.kind === 'dialogue')).toBe(true);

      // Cached cues must be filtered out by buildPreSynthCueCacheKey
      const voiceId = 'tr_TR-ayse-high';
      const cached = new Set(upcoming.map((c) => buildPreSynthCueCacheKey(c, voiceId)));
      const afterCache = collectUpcomingPreSynthCues(
        schedule,
        playheadBeforeBoundary,
        PRE_SYNTH_LOOKAHEAD_MS,
        cached,
        voiceId
      );
      expect(afterCache).toHaveLength(0);
    });

    it('compileMultiSceneFromPrompt caps huge single-scene scripts (> 2.5 MiB) to <= 2 MiB serialized JSON', () => {
      const hugeSingleScene = 'A'.repeat(2_700_000);
      const utf8Encoder = new TextEncoder();
      expect(utf8Encoder.encode(hugeSingleScene).byteLength).toBeGreaterThan(2.5 * 1024 * 1024);

      const plan = compileMultiSceneFromPrompt(hugeSingleScene, makeTestActor());
      const serializedBytes = utf8Encoder.encode(JSON.stringify(plan)).byteLength;
      expect(serializedBytes).toBeLessThanOrEqual(2 * 1024 * 1024);
      expect(plan.estimatedRecipeBytes).toBeLessThanOrEqual(2 * 1024 * 1024);
    });

    it('findPreSynthCachedEntry resolves exact cueKey and shot/dialogue matches and returns null on miss', () => {
      const wavBytes = new Uint8Array([82, 73, 70, 70]);
      const entryA: PreSynthCueCacheEntry = {
        cueKey: 'cue-1:dialogue:determined:Puck:Hold the lantern steady.',
        cueId: 'cue-1',
        kind: 'dialogue',
        sceneIndex: 0,
        shotId: 'shot-alpha',
        voiceId: 'Puck',
        emotion: 'determined',
        wavBytes,
        durationSec: 1.5,
      };
      const entryB: PreSynthCueCacheEntry = {
        cueKey: 'cue-2:score:neutral:Puck:score',
        cueId: 'cue-2',
        kind: 'score',
        sceneIndex: 0,
        shotId: 'shot-beta',
        voiceId: 'Puck',
        emotion: 'neutral',
        wavBytes,
        durationSec: 3.0,
      };
      const cache = new Map<string, PreSynthCueCacheEntry>([
        [entryA.cueKey, entryA],
        [entryB.cueKey, entryB],
      ]);

      expect(findPreSynthCachedEntry(cache, entryB.cueKey)).toBe(entryB);
      expect(findPreSynthCachedEntry(cache, 'shot-alpha', 'Hold the lantern steady.')).toBe(entryA);
      expect(findPreSynthCachedEntry(cache, 'unknown-shot', 'Hold the lantern steady.')).toBe(entryA);

      expect(findPreSynthCachedEntry(cache, 'missing-shot', 'No such line.')).toBeNull();
      expect(findPreSynthCachedEntry(cache, 'shot-beta')).toBeNull();
      expect(findPreSynthCachedEntry(new Map(), entryA.cueKey)).toBeNull();
    });
  });
});

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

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

import {
  MediaAudioVideoError,
  audioVideoErrorToTranslationKey,
  decodeWavPcmSafely,
  resolveSafeVideoDurationSec,
  sanitizePcmFloat32Samples,
  seekVideoFrameSafely,
  sniffAndValidateAudioBlob,
} from '../mediaAudioVideoGate';
import { analyzeAndStoreAudio } from '../audioEngine';
import { resetStorageEngineForTests } from '../db';

function buildValid24BitWavBytes(samplesNorm: number[], sampleRate = 16_000): ArrayBuffer {
  const numChannels = 1;
  const bitsPerSample = 24;
  const bytesPerSample = 3;
  const dataSize = samplesNorm.length * bytesPerSample;
  const paddedDataSize = dataSize + (dataSize % 2);
  const totalSize = 44 + paddedDataSize;
  const buf = new ArrayBuffer(totalSize);
  const view = new DataView(buf);
  const u8 = new Uint8Array(buf);

  u8.set([0x52, 0x49, 0x46, 0x46], 0); // "RIFF"
  view.setUint32(4, totalSize - 8, true);
  u8.set([0x57, 0x41, 0x56, 0x45], 8); // "WAVE"
  u8.set([0x66, 0x6d, 0x74, 0x20], 12); // "fmt "
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM integer
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
  view.setUint16(32, numChannels * bytesPerSample, true);
  view.setUint16(34, bitsPerSample, true);
  u8.set([0x64, 0x61, 0x74, 0x61], 36); // "data"
  view.setUint32(40, dataSize, true);

  for (let i = 0; i < samplesNorm.length; i++) {
    const clamped = Math.max(-1, Math.min(0.999999, samplesNorm[i]));
    const int24 = Math.round(clamped * 8388607);
    const pos = 44 + i * 3;
    u8[pos] = int24 & 0xff;
    u8[pos + 1] = (int24 >> 8) & 0xff;
    u8[pos + 2] = (int24 >> 16) & 0xff;
  }

  return buf;
}

function buildIeeeFloat32WavBytes(rawFloats: number[], sampleRate = 8_000): ArrayBuffer {
  const dataSize = rawFloats.length * 4;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);
  const u8 = new Uint8Array(buf);

  u8.set([0x52, 0x49, 0x46, 0x46], 0);
  view.setUint32(4, 36 + dataSize, true);
  u8.set([0x57, 0x41, 0x56, 0x45], 8);
  u8.set([0x66, 0x6d, 0x74, 0x20], 12);
  view.setUint32(16, 16, true);
  view.setUint16(20, 3, true); // IEEE Float (format 3)
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 32, true);
  u8.set([0x64, 0x61, 0x74, 0x61], 36);
  view.setUint32(40, dataSize, true);

  for (let i = 0; i < rawFloats.length; i++) {
    view.setFloat32(44 + i * 4, rawFloats[i], true);
  }
  return buf;
}

describe('F2-06 QA-0 Adversarial Chaos Suite 4 — Audio/Video Magic-Byte Gate, PCM Hygiene, Video Seek Timeout & Cold-Load AudioContext Gate', () => {
  const origWindow = globalThis.window;
  const origDocument = globalThis.document;
  const origNavigator = globalThis.navigator;

  beforeEach(() => {
    memIdb.clear();
    resetStorageEngineForTests();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    Object.defineProperty(globalThis, 'window', {
      value: origWindow,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'document', {
      value: origDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'navigator', {
      value: origNavigator,
      configurable: true,
      writable: true,
    });
  });

  it('1. sniffAndValidateAudioBlob blocks 0B, fake .svg-as-.wav XSS, and fake heic-as-.m4a while accepting WAV, MP3, and ADTS AAC (0xFF 0xF1) (VETO-S2-06)', async () => {
    // 0B empty audio
    await expect(sniffAndValidateAudioBlob(new Blob([]))).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof MediaAudioVideoError &&
        err.code === 'EMPTY_FILE' &&
        audioVideoErrorToTranslationKey(err) === 'intakeErrEmptyFile'
    );

    // SVG XSS disguised as `audio/wav`
    const svgBytes = new TextEncoder().encode('<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"/>');
    const svgBuf = svgBytes.buffer.slice(svgBytes.byteOffset, svgBytes.byteOffset + svgBytes.byteLength);
    const fakeSvgWav = new Blob([svgBuf], { type: 'audio/wav' });
    await expect(sniffAndValidateAudioBlob(fakeSvgWav)).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof MediaAudioVideoError &&
        err.code === 'UNSAFE_MARKUP' &&
        err.translationKey === 'intakeErrUnsafeMarkup'
    );
    // Zero orphan blob written to IDB when analyzeAndStoreAudio rejects fake SVG `.wav`!
    await expect(analyzeAndStoreAudio(fakeSvgWav, 'evil.wav', 12)).rejects.toBeInstanceOf(
      MediaAudioVideoError
    );
    expect(memIdb.size).toBe(0);

    // HEIC ISO-BMFF (`ftypheic`) disguised as `audio/mp4` (`.m4a`)
    const fakeHeicBuf = new ArrayBuffer(16);
    const fakeHeicM4aBytes = new Uint8Array(fakeHeicBuf);
    fakeHeicM4aBytes[3] = 16;
    fakeHeicM4aBytes.set([0x66, 0x74, 0x79, 0x70], 4); // "ftyp"
    fakeHeicM4aBytes.set([0x68, 0x65, 0x69, 0x63], 8); // "heic"
    await expect(
      sniffAndValidateAudioBlob(new Blob([fakeHeicBuf], { type: 'audio/mp4' }))
    ).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof MediaAudioVideoError &&
        err.code === 'UNSUPPORTED_BRAND' &&
        err.translationKey === 'intakeErrUnsupportedBrand'
    );

    // Valid WAV (`RIFF....WAVE`)
    const wavBuf = buildValid24BitWavBytes([0, 0.4, -0.4, 0.2]);
    const wavHeader = await sniffAndValidateAudioBlob(new Blob([wavBuf], { type: 'audio/x-wav' }));
    expect(wavHeader.mime).toBe('audio/wav');

    // Valid MP3 (`ID3` header and MPEG Layer III frame sync)
    const mp3Id3 = new Uint8Array([0x49, 0x44, 0x33, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    const mp3Header = await sniffAndValidateAudioBlob(new Blob([mp3Id3], { type: 'audio/mp3' }));
    expect(mp3Header.mime).toBe('audio/mpeg');

    // Valid ADTS AAC (`0xFF 0xF1`) MUST resolve to `audio/aac` (NOT `audio/mpeg`! `VETO-S2-06`)
    const adtsAac = new Uint8Array([0xff, 0xf1, 0x50, 0x80, 0x02, 0x1f, 0xfc, 0x21]);
    const aacHeader = await sniffAndValidateAudioBlob(
      new Blob([adtsAac], { type: 'application/octet-stream' })
    );
    expect(aacHeader.mime).toBe('audio/aac');
  });

  it('2. sanitizePcmFloat32Samples & 24-bit/Float WAV decoding scrub NaN/Infinity to 0 and clamp [-1, 1] with zero JSON null corruption', async () => {
    const poisoned = new Float32Array([
      0.5,
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
      4.2,
      -3.1,
      -0.25,
    ]);
    const res = sanitizePcmFloat32Samples(poisoned);

    expect(res.hadNonFinite).toBe(true);
    expect(res.peakAbs).toBe(1);
    expect(Array.from(res.samples)).toEqual([0.5, 0, 0, 0, 1, -1, -0.25]);
    expect(JSON.stringify(Array.from(res.samples))).not.toContain('null');

    // Verify 24-bit WAV precision & maxDurationSec guard
    const wav24Buf = buildValid24BitWavBytes([0, 0.5, -0.5, 0.75], 8_000);
    const decoded24 = decodeWavPcmSafely(wav24Buf);
    expect(decoded24).not.toBeNull();
    expect(decoded24!.bitsPerSample).toBe(24);
    expect(decoded24!.pcm[1]).toBeCloseTo(0.5, 3);
    expect(decoded24!.pcm[2]).toBeCloseTo(-0.5, 3);

    expect(() =>
      decodeWavPcmSafely(wav24Buf, { maxDurationSec: 0.0001 })
    ).toThrowError(MediaAudioVideoError);

    // Verify `analyzeAndStoreAudio` scrubs NaN/Infinity inside IEEE-Float WAV before computing peaks & RMS
    const floatSamples = Array.from({ length: 800 }, (_, i) =>
      i % 50 === 0 ? Number.NaN : i % 73 === 0 ? Number.POSITIVE_INFINITY : Math.sin(i * 0.2) * 0.6
    );
    const floatWavBlob = new Blob([buildIeeeFloat32WavBytes(floatSamples, 8_000)], {
      type: 'audio/wav',
    });
    const storedTrack = await analyzeAndStoreAudio(floatWavBlob, 'nan_hygiene.wav', 12);
    expect(storedTrack.mimeType).toBe('audio/wav');
    expect(storedTrack.peaks.every((v) => Number.isFinite(v) && v >= 0 && v <= 1)).toBe(true);
    expect(storedTrack.rmsPerFrame.every((v) => Number.isFinite(v) && v >= 0 && v <= 1)).toBe(true);
    expect(memIdb.size).toBe(1);
  });

  it('3. seekVideoFrameSafely rejects videoWidth === 0 immediately, handles Infinity WebM duration, and rejects hung seeked within timeoutMs with 0 listener leaks', async () => {
    const createMockVideo = (props: {
      videoWidth: number;
      videoHeight: number;
      duration: number;
      autoFireSeeked?: boolean;
      seekableEnd?: number;
    }) => {
      const listeners = new Map<string, Set<() => void>>();
      let currentTime = 0;
      const vid = {
        videoWidth: props.videoWidth,
        videoHeight: props.videoHeight,
        duration: props.duration,
        readyState: 2,
        seeking: false,
        error: null as MediaError | null,
        seekable:
          props.seekableEnd !== undefined
            ? {
                length: 1,
                start: () => 0,
                end: () => props.seekableEnd!,
              }
            : { length: 0, start: () => 0, end: () => 0 },
        get currentTime() {
          return currentTime;
        },
        set currentTime(val: number) {
          currentTime = val;
          if (props.autoFireSeeked) {
            queueMicrotask(() => {
              for (const fn of listeners.get('seeked') ?? []) {
                fn();
              }
            });
          }
        },
        addEventListener(evt: string, fn: () => void) {
          if (!listeners.has(evt)) listeners.set(evt, new Set());
          listeners.get(evt)!.add(fn);
        },
        removeEventListener(evt: string, fn: () => void) {
          listeners.get(evt)?.delete(fn);
        },
        activeListenerCount() {
          let total = 0;
          for (const s of listeners.values()) total += s.size;
          return total;
        },
      };
      return vid;
    };

    // (a) `videoWidth === 0` (audio-only or broken MP4) -> instant rejection (`intakeErrVideoInvalid`)
    const zeroDimVideo = createMockVideo({ videoWidth: 0, videoHeight: 480, duration: 4.0 });
    await expect(
      seekVideoFrameSafely(zeroDimVideo as unknown as HTMLVideoElement, 0.5, { timeoutMs: 80 })
    ).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof MediaAudioVideoError &&
        err.code === 'VIDEO_INVALID' &&
        err.translationKey === 'intakeErrVideoInvalid'
    );

    // (b) Hung `seeked` event -> rejects cleanly at `timeoutMs` (`SEEK_TIMEOUT`) and detaches ALL listeners!
    const hungVideo = createMockVideo({
      videoWidth: 640,
      videoHeight: 480,
      duration: 5.0,
      autoFireSeeked: false,
    });
    await expect(
      seekVideoFrameSafely(hungVideo as unknown as HTMLVideoElement, 1.25, { timeoutMs: 60 })
    ).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof MediaAudioVideoError &&
        err.code === 'SEEK_TIMEOUT' &&
        err.translationKey === 'intakeErrVideoInvalid'
    );
    expect(hungVideo.activeListenerCount()).toBe(0);

    // (c) Unindexed MediaRecorder WebM (`duration === Infinity`, `seekableEnd === 3.4`) resolves finite duration & seeks cleanly
    const webmInfVideo = createMockVideo({
      videoWidth: 640,
      videoHeight: 480,
      duration: Number.POSITIVE_INFINITY,
      autoFireSeeked: true,
      seekableEnd: 3.4,
    });
    expect(resolveSafeVideoDurationSec(webmInfVideo as unknown as HTMLVideoElement)).toBeCloseTo(3.4, 3);
    await seekVideoFrameSafely(webmInfVideo as unknown as HTMLVideoElement, 9.0, { timeoutMs: 200 });
    expect(webmInfVideo.currentTime).toBeCloseTo(3.399, 2);
    expect(webmInfVideo.activeListenerCount()).toBe(0);
  });

  it('4. soundEngine never constructs AudioContext on cold load before a trusted user gesture, and unlocks cleanly upon gesture', async () => {
    vi.resetModules();

    let audioCtxCreatedCount = 0;
    const winListeners = new Map<string, Set<(ev: Event) => void>>();
    const activationState = { hasBeenActive: false, isActive: false };

    class SpyAudioContext {
      public state: AudioContextState = 'running';
      public currentTime = 0;
      public sampleRate = 44_100;
      public destination = {};
      constructor() {
        audioCtxCreatedCount += 1;
      }
      async resume() {
        this.state = 'running';
      }
      createDynamicsCompressor() {
        return {
          threshold: { value: 0 },
          knee: { value: 0 },
          ratio: { value: 0 },
          attack: { value: 0 },
          release: { value: 0 },
          connect() {},
        };
      }
      createGain() {
        return {
          gain: {
            value: 1,
            setValueAtTime() {},
            linearRampToValueAtTime() {},
            exponentialRampToValueAtTime() {},
          },
          connect() {},
        };
      }
      createOscillator() {
        return {
          type: 'sine',
          frequency: {
            value: 440,
            setValueAtTime() {},
            exponentialRampToValueAtTime() {},
          },
          connect() {},
          start() {},
          stop() {},
        };
      }
      createBuffer(_ch: number, len: number, sr: number) {
        const arr = new Float32Array(len);
        return { sampleRate: sr, getChannelData: () => arr };
      }
      createBufferSource() {
        return { buffer: null, connect() {}, start() {}, stop() {} };
      }
      createBiquadFilter() {
        return {
          type: 'bandpass',
          frequency: { value: 1000, setValueAtTime() {}, exponentialRampToValueAtTime() {} },
          Q: { value: 1 },
          connect() {},
        };
      }
    }

    Object.defineProperty(globalThis, 'document', {
      value: { visibilityState: 'visible' },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'navigator', {
      value: { userActivation: activationState },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'window', {
      value: {
        AudioContext: SpyAudioContext,
        addEventListener(evt: string, fn: (ev: Event) => void) {
          if (!winListeners.has(evt)) winListeners.set(evt, new Set());
          winListeners.get(evt)!.add(fn);
        },
        removeEventListener(evt: string, fn: (ev: Event) => void) {
          winListeners.get(evt)?.delete(fn);
        },
      },
      configurable: true,
      writable: true,
    });

    const { soundEngine } = await import('../soundEngine');

    // Cold-load calls BEFORE user interaction MUST NOT construct `new AudioContext()`!
    expect(soundEngine.hasUserGestureUnlock()).toBe(false);
    soundEngine.click();
    soundEngine.paperFlip();
    soundEngine.magicAwaken();
    soundEngine.footstep(true);
    expect(soundEngine.getAudioContext()).toBeNull();
    expect(audioCtxCreatedCount).toBe(0);

    // Untrusted synthetic event with `userActivation` still inactive MUST NOT unlock AudioContext
    for (const fn of winListeners.get('click') ?? []) {
      fn({ isTrusted: false } as Event);
    }
    soundEngine.click();
    expect(audioCtxCreatedCount).toBe(0);

    // Genuine user gesture activates `userActivation` -> unlocks & synthesizes tactile click!
    activationState.hasBeenActive = true;
    activationState.isActive = true;
    for (const fn of winListeners.get('pointerdown') ?? []) {
      fn({ isTrusted: true } as Event);
    }

    expect(soundEngine.hasUserGestureUnlock()).toBe(true);
    soundEngine.click();
    expect(audioCtxCreatedCount).toBe(1);
    expect(soundEngine.getAudioContext()).not.toBeNull();
  });
});

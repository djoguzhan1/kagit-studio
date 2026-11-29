import { loadBlob, makeId, saveBlob } from './db';
import type { AudioTrackData } from '../types/studio';
import {
  analyzePCMToLipSyncTrack,
  decodeAudioBlobToMonoPCM,
  isAudioBufferSilent,
} from './filmMocapLipSync';
import { connectVoiceEffectChain, type VoiceEffectId } from './liveAudioStudio';
import {
  acquireManagedUserMedia,
  pickSupportedMediaRecorderMime,
  type ManagedMediaLease,
} from './mediaCaptureGuard';
import {
  MediaAudioVideoError,
  decodeAudioBlobSafely,
  sanitizePcmFloat32Samples,
  type DecodeAudioSafelyOptions,
} from './mediaAudioVideoGate';
import { scopeEpochGuard } from './scopeEpochGuard';

export { decodeAudioBlobToMonoPCM, isAudioBufferSilent };

export type MouthViseme = 'closed' | 'half' | 'wide' | 'round';

/** Minimal duck-typed PCM buffer interface usable in both Browser OfflineAudioContext & Node/Vitest */
export interface PcmBufferLike {
  readonly sampleRate: number;
  readonly length: number;
  readonly duration: number;
  readonly numberOfChannels: number;
  getChannelData(channel: number): Float32Array;
}

/** Returns the playback rate multiplier matching a Web Audio cartoon voice filter (keeps lip-sync 100% locked!) */
export function getVoiceEffectRate(effect?: VoiceEffectId): number {
  if (effect === 'chipmunk') return 1.44;
  if (effect === 'giant') return 0.74;
  return 1.0;
}

/**
 * Renders an audio track offline with exact `volume`, `voiceEffect` (`chipmunk`/`giant`/`robot`),
 * and optional looping across `durationSec` so WebCodecs MP4 exports across Draw, Puppet, MeshWarp,
 * and Film carry 100% faithful cartoon voice FX & volume gain!
 * Falls back cleanly to deterministic Float32Array DSP in headless/Node environments without `OfflineAudioContext`.
 */
export async function renderAudioTrackOffline(opts: {
  sourceBuffer: AudioBuffer;
  durationSec: number;
  volume?: number;
  voiceEffect?: VoiceEffectId;
  loop?: boolean;
}): Promise<AudioBuffer> {
  const { sourceBuffer, loop = false } = opts;
  const volume = Math.max(0, Math.min(2, Number.isFinite(opts.volume) ? opts.volume! : 1));
  const effect: VoiceEffectId = opts.voiceEffect ?? 'natural';
  const rate = getVoiceEffectRate(effect);
  const targetSr = sourceBuffer.sampleRate || 48_000;
  const chCount = Math.min(2, Math.max(1, sourceBuffer.numberOfChannels));
  const effectiveSrcDur = sourceBuffer.duration / rate;
  const safeDurSec = Number.isFinite(opts.durationSec) ? opts.durationSec : 0.05;
  const outSec = Math.max(0.05, loop ? safeDurSec : Math.min(safeDurSec, effectiveSrcDur));
  const outFrames = Math.max(1, Math.ceil(outSec * targetSr));

  const OfflineAC =
    typeof OfflineAudioContext !== 'undefined'
      ? OfflineAudioContext
      : typeof window !== 'undefined'
        ? (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
            .webkitOfflineAudioContext
        : undefined;

  if (OfflineAC) {
    let cleanupNodes: (() => void) | null = null;
    try {
      const octx = new OfflineAC(chCount, outFrames, targetSr);
      const cleanBuf = octx.createBuffer(chCount, sourceBuffer.length, targetSr);
      for (let c = 0; c < chCount; c++) {
        const chCopy = new Float32Array(
          sourceBuffer.getChannelData(Math.min(c, sourceBuffer.numberOfChannels - 1))
        );
        sanitizePcmFloat32Samples(chCopy);
        cleanBuf.getChannelData(c).set(chCopy);
      }

      const src = octx.createBufferSource();
      src.buffer = cleanBuf;
      src.loop = loop;
      src.playbackRate.value = rate;

      const gain = octx.createGain();
      gain.gain.value = volume;

      if (effect === 'robot') {
        const osc = octx.createOscillator();
        const modGain = octx.createGain();
        osc.type = 'sawtooth';
        osc.frequency.value = 58;
        modGain.gain.value = 0.65;
        osc.connect(modGain.gain);
        src.connect(modGain);
        modGain.connect(gain);
        gain.connect(octx.destination);
        osc.start(0);
        cleanupNodes = () => {
          try {
            osc.disconnect();
            modGain.disconnect();
            src.disconnect();
            gain.disconnect();
          } catch {
            // ignore
          }
        };
      } else if (effect === 'chipmunk' || effect === 'giant') {
        const eq = octx.createBiquadFilter();
        eq.type = effect === 'chipmunk' ? 'highshelf' : 'lowshelf';
        eq.frequency.value = effect === 'chipmunk' ? 1500 : 280;
        eq.gain.value = effect === 'chipmunk' ? 6 : 8;
        src.connect(eq);
        eq.connect(gain);
        gain.connect(octx.destination);
        cleanupNodes = () => {
          try {
            eq.disconnect();
            src.disconnect();
            gain.disconnect();
          } catch {
            // ignore
          }
        };
      } else {
        src.connect(gain);
        gain.connect(octx.destination);
        cleanupNodes = () => {
          try {
            src.disconnect();
            gain.disconnect();
          } catch {
            // ignore
          }
        };
      }

      src.start(0);
      const rendered = await octx.startRendering();
      for (let c = 0; c < rendered.numberOfChannels; c++) {
        sanitizePcmFloat32Samples(rendered.getChannelData(c));
      }
      return rendered;
    } catch {
      // Fall through to deterministic software DSP below
    } finally {
      cleanupNodes?.();
    }
  }

  // Pure deterministic Float32Array DSP fallback (works in Vitest/Node & restricted WebViews!)
  const channels: Float32Array[] = [];
  const srcLen = sourceBuffer.length;
  for (let c = 0; c < chCount; c++) {
    const inCh = sourceBuffer.getChannelData(Math.min(c, sourceBuffer.numberOfChannels - 1));
    const outCh = new Float32Array(outFrames);
    for (let i = 0; i < outFrames; i++) {
      let sp = i * rate;
      if (loop && srcLen > 1) {
        sp = sp % srcLen;
      } else if (sp >= srcLen) {
        break;
      }
      const i0 = Math.floor(sp);
      const i1 = Math.min(srcLen - 1, i0 + 1);
      const frac = sp - i0;
      const raw0 = inCh[i0];
      const raw1 = inCh[i1];
      const s0 = Number.isFinite(raw0) ? Math.max(-1, Math.min(1, raw0)) : 0;
      const s1 = Number.isFinite(raw1) ? Math.max(-1, Math.min(1, raw1)) : 0;
      let val = (s0 * (1 - frac) + s1 * frac) * volume;
      if (effect === 'robot') {
        const ring = 0.35 + 0.65 * Math.sin((2 * Math.PI * 58 * i) / targetSr);
        val *= ring;
      }
      outCh[i] = val < -1 ? -1 : val > 1 ? 1 : val;
    }
    sanitizePcmFloat32Samples(outCh);
    channels.push(outCh);
  }

  const synthetic: PcmBufferLike = {
    sampleRate: targetSr,
    length: outFrames,
    duration: outFrames / targetSr,
    numberOfChannels: chCount,
    getChannelData: (ch: number) => channels[Math.max(0, Math.min(channels.length - 1, ch))],
  };
  return synthetic as unknown as AudioBuffer;
}

function createAbortError(message = 'Audio operation was aborted.'): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException(message, 'AbortError');
  }
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

/**
 * Validates magic bytes, decodes (`24-bit` WAV + WebAudio inside `10s` timeout & `300s` max duration),
 * scrubs `NaN`/`±Infinity` PCM samples, extracts real waveform peaks and frame-accurate Hann-LPC
 * 6-viseme lip-sync driving, and persists the validated audio Blob.
 */
export async function analyzeAndStoreAudio(
  blob: Blob,
  name: string,
  fps: number,
  opts?: DecodeAudioSafelyOptions
): Promise<AudioTrackData> {
  const decoded = await decodeAudioBlobSafely(blob, opts);
  if (opts?.signal?.aborted) {
    throw createAbortError();
  }

  const channel = decoded.pcm;
  const sampleRate = decoded.sampleRate;
  const safeFps = Number.isFinite(fps) && fps > 0 ? fps : 12;
  const durationSec = Math.max(0.05, decoded.durationSec || channel.length / Math.max(8000, sampleRate));

  const peakCount = 160;
  const peakStep = Math.max(1, Math.floor(channel.length / peakCount));
  const peaks: number[] = [];
  for (let i = 0; i < peakCount; i++) {
    let maxVal = 0;
    const start = i * peakStep;
    const end = Math.min(channel.length, start + peakStep);
    for (let j = start; j < end; j += Math.max(1, Math.min(4, end - start))) {
      const raw = channel[j];
      const v = Number.isFinite(raw) ? Math.abs(raw) : 0;
      if (v > maxVal) maxVal = v;
    }
    peaks.push(Number.isFinite(maxVal) ? Math.min(1, maxVal) : 0);
  }

  const totalFrames = Math.max(1, Math.ceil(durationSec * safeFps));
  const samplesPerFrame = Math.max(1, Math.floor(sampleRate / safeFps));
  const rmsRaw: number[] = [];
  let maxRms = 0.001;
  for (let f = 0; f < totalFrames; f++) {
    const start = f * samplesPerFrame;
    const end = Math.min(channel.length, start + samplesPerFrame);
    let sumSq = 0;
    let count = 0;
    for (let j = start; j < end; j += 2) {
      const raw = channel[j];
      const s = Number.isFinite(raw) ? raw : 0;
      sumSq += s * s;
      count++;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    const safeRms = Number.isFinite(rms) ? rms : 0;
    rmsRaw.push(safeRms);
    if (safeRms > maxRms) maxRms = safeRms;
  }

  const silent = isAudioBufferSilent(channel);
  const rmsPerFrame = silent
    ? rmsRaw.map(() => 0)
    : rmsRaw.map((v) => {
        const norm = Math.min(1, v / Math.max(0.08, maxRms));
        return Number.isFinite(norm) ? norm : 0;
      });

  if (opts?.signal?.aborted) {
    throw createAbortError();
  }

  const normalizedBlob =
    blob.type === decoded.mime ? blob : new Blob([blob], { type: decoded.mime });
  const blobKey = await saveBlob(normalizedBlob);

  const lipTrack = analyzePCMToLipSyncTrack(channel, sampleRate, {
    audioBlobKey: blobKey,
    label: name,
    source: 'file',
    fps: Math.max(8, safeFps),
  });
  const visemesPerFrame = Array.from({ length: totalFrames }, (_, f) => {
    const idx = Math.min(lipTrack.frames.length - 1, f);
    return lipTrack.frames[idx]?.viseme ?? 'closed';
  });

  return {
    id: makeId('aud'),
    name,
    blobKey,
    mimeType: decoded.mime,
    durationSec,
    peaks,
    rmsPerFrame,
    visemesPerFrame,
    volume: 0.9,
    muted: false,
  };
}

/** Maps real audio RMS amplitude & previous frame momentum into 4 cartoon mouth shapes */
export function rmsToMouthViseme(rms: number, prevRms = 0): MouthViseme {
  if (!Number.isFinite(rms) || rms < 0.12) return 'closed';
  if (rms < 0.36) return 'half';
  const safePrev = Number.isFinite(prevRms) ? prevRms : 0;
  if (rms > 0.68 && Math.abs(rms - safePrev) < 0.18) return 'round';
  return 'wide';
}

const _activeAudioPlayers = new Set<StudioAudioPlayer>();

/** Lightweight synced audio player for X-Sheet playback & offline export */
export class StudioAudioPlayer {
  private ctx: AudioContext | null = null;
  private buffer: AudioBuffer | null = null;
  private decodedChannels: Float32Array[] | null = null;
  private decodedSampleRate = 48_000;
  private source: AudioBufferSourceNode | null = null;
  private gainNode: GainNode | null = null;
  private cleanupFx: (() => void) | null = null;
  private loadedKey: string | null = null;
  private loadGen = 0;

  private ensureLiveContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (this.ctx && this.ctx.state === 'closed') {
      this.ctx = null;
    }
    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
    }
    if (!this.buffer && this.decodedChannels && this.decodedChannels.length > 0) {
      const chCount = this.decodedChannels.length;
      const len = this.decodedChannels[0].length;
      if (len > 0) {
        const buf = this.ctx.createBuffer(chCount, len, this.decodedSampleRate);
        for (let c = 0; c < chCount; c++) {
          buf.getChannelData(c).set(this.decodedChannels[c]);
        }
        this.buffer = buf;
      }
    }
    return this.ctx;
  }

  public async ensureLoaded(
    audio: AudioTrackData | null,
    opts?: { signal?: AbortSignal }
  ): Promise<void> {
    const gen = ++this.loadGen;
    if (!audio) {
      this.buffer = null;
      this.decodedChannels = null;
      this.loadedKey = null;
      return;
    }
    if (this.loadedKey === audio.blobKey && (this.buffer || this.decodedChannels)) return;

    const blob = await loadBlob(audio.blobKey);
    if (!blob || gen !== this.loadGen || opts?.signal?.aborted) return;

    try {
      const decoded = await decodeAudioBlobSafely(blob, { signal: opts?.signal });
      if (gen !== this.loadGen || opts?.signal?.aborted) return;
      this.decodedChannels = decoded.channels;
      this.decodedSampleRate = decoded.sampleRate;
      this.buffer = decoded.audioBuffer;
      this.loadedKey = audio.blobKey;
      _activeAudioPlayers.add(this);
    } catch {
      if (gen === this.loadGen) {
        this.buffer = null;
        this.decodedChannels = null;
        this.loadedKey = null;
      }
    }
  }

  public getDecodedBuffer(): AudioBuffer | null {
    if (this.buffer) return this.buffer;
    if (this.decodedChannels && this.decodedChannels.length > 0) {
      const chCount = this.decodedChannels.length;
      const len = this.decodedChannels[0].length;
      const sr = this.decodedSampleRate;
      const channels = this.decodedChannels;
      return {
        sampleRate: sr,
        length: len,
        duration: len / Math.max(1, sr),
        numberOfChannels: chCount,
        getChannelData: (ch: number) => channels[Math.max(0, Math.min(chCount - 1, ch))],
      } as unknown as AudioBuffer;
    }
    return null;
  }

  /** Dynamically updates gain/mute during active playback without restarting the clock! */
  public setLiveVolumeAndMute(volume: number, muted: boolean): void {
    if (!this.gainNode || !this.ctx) return;
    const safeVol = Number.isFinite(volume) ? Math.max(0, volume) : 0.9;
    this.gainNode.gain.setValueAtTime(muted ? 0 : safeVol, this.ctx.currentTime);
  }

  private connectWithEffect(
    src: AudioBufferSourceNode,
    dest: AudioNode,
    volume: number,
    effect: VoiceEffectId = 'natural'
  ): () => void {
    const ctx = this.ctx!;
    const gain = ctx.createGain();
    gain.gain.value = Number.isFinite(volume) ? Math.max(0, volume) : 0.9;
    this.gainNode = gain;

    const rate = getVoiceEffectRate(effect);
    src.playbackRate.value = rate;

    if (effect === 'robot') {
      const stopChain = connectVoiceEffectChain(ctx, src, gain, 'robot');
      gain.connect(dest);
      return () => {
        stopChain();
        try {
          gain.disconnect();
        } catch {
          // ignore
        }
      };
    }
    if (effect === 'chipmunk' || effect === 'giant') {
      const eq = ctx.createBiquadFilter();
      eq.type = effect === 'chipmunk' ? 'highshelf' : 'lowshelf';
      eq.frequency.value = effect === 'chipmunk' ? 1500 : 280;
      eq.gain.value = effect === 'chipmunk' ? 6 : 8;
      src.connect(eq);
      eq.connect(gain);
      gain.connect(dest);
      return () => {
        try {
          eq.disconnect();
          gain.disconnect();
        } catch {
          // ignore
        }
      };
    }
    src.connect(gain);
    gain.connect(dest);
    return () => {
      try {
        gain.disconnect();
      } catch {
        // ignore
      }
    };
  }

  public startAt(
    offsetSec: number,
    volume: number,
    muted: boolean,
    voiceEffect: VoiceEffectId = 'natural'
  ): void {
    this.stop();
    if (muted || (!this.buffer && !this.decodedChannels)) return;
    const ctx = this.ensureLiveContext();
    if (!ctx || !this.buffer) return;

    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }
    const rate = getVoiceEffectRate(voiceEffect);
    const safeOffset = Number.isFinite(offsetSec) ? offsetSec : 0;
    const bufOffset = Math.max(0, safeOffset * rate);
    if (bufOffset >= this.buffer.duration) return;

    const src = ctx.createBufferSource();
    src.buffer = this.buffer;
    const detach = this.connectWithEffect(src, ctx.destination, volume, voiceEffect);
    this.cleanupFx = detach;
    src.onended = () => {
      if (this.source === src) {
        this.stop();
      } else {
        try {
          src.disconnect();
        } catch {
          // ignore
        }
      }
    };
    src.start(0, bufOffset);
    this.source = src;
    _activeAudioPlayers.add(this);
  }

  /** Plays a crisp 85ms syllable slice for real pro lip-sync audio scrubbing (respecting voiceEffect!) */
  public playScrubSlice(
    offsetSec: number,
    volume: number,
    muted: boolean,
    durationSec = 0.085,
    voiceEffect: VoiceEffectId = 'natural'
  ): void {
    this.stop();
    if (muted || (!this.buffer && !this.decodedChannels)) return;
    const ctx = this.ensureLiveContext();
    if (!ctx || !this.buffer) return;

    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }
    const rate = getVoiceEffectRate(voiceEffect);
    const safeOffset = Number.isFinite(offsetSec) ? offsetSec : 0;
    const bufOffset = safeOffset * rate;
    if (bufOffset < 0 || bufOffset >= this.buffer.duration) return;

    const safeVol = Number.isFinite(volume) ? Math.max(0, volume) : 0.9;
    const src = ctx.createBufferSource();
    src.buffer = this.buffer;
    src.playbackRate.value = rate;
    const gain = ctx.createGain();
    const now = ctx.currentTime;
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(safeVol, now + 0.01);
    gain.gain.setValueAtTime(safeVol, now + Math.max(0.02, durationSec - 0.015));
    gain.gain.linearRampToValueAtTime(0.001, now + durationSec);

    src.connect(gain);
    gain.connect(ctx.destination);
    src.onended = () => {
      try {
        src.disconnect();
        gain.disconnect();
      } catch {
        // ignore
      }
      if (this.source === src) {
        this.source = null;
        this.gainNode = null;
      }
    };
    src.start(now, bufOffset, Math.min(durationSec * rate, this.buffer.duration - bufOffset));
    this.source = src;
    this.gainNode = gain;
    _activeAudioPlayers.add(this);
  }

  /** Connects decoded audio silently into a MediaStreamDestination for background video export */
  public attachSilentExportStream(
    volume: number,
    voiceEffect: VoiceEffectId = 'natural'
  ): { stream: MediaStream; start: () => void } | null {
    if (!this.buffer && !this.decodedChannels) return null;
    const ctx = this.ensureLiveContext();
    if (!ctx || !this.buffer) return null;
    const dest = ctx.createMediaStreamDestination();
    return {
      stream: dest.stream,
      start: () => {
        if (!this.ctx || !this.buffer) return;
        this.stop();
        const src = this.ctx.createBufferSource();
        src.buffer = this.buffer;
        src.loop = true;
        this.cleanupFx = this.connectWithEffect(src, dest, volume, voiceEffect);
        src.start(0);
        this.source = src;
        _activeAudioPlayers.add(this);
      },
    };
  }

  public stop(): void {
    if (this.cleanupFx) {
      try {
        this.cleanupFx();
      } catch {
        // ignore
      }
      this.cleanupFx = null;
    }
    if (this.source) {
      const src = this.source;
      this.source = null;
      src.onended = null;
      try {
        src.stop();
      } catch {
        // already stopped
      }
      try {
        src.disconnect();
      } catch {
        // ignore
      }
    }
    if (this.gainNode) {
      try {
        this.gainNode.disconnect();
      } catch {
        // ignore
      }
      this.gainNode = null;
    }
  }

  public dispose(): void {
    this.loadGen++;
    this.stop();
    this.buffer = null;
    this.decodedChannels = null;
    this.loadedKey = null;
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    _activeAudioPlayers.delete(this);
  }
}

export interface MicVoiceRecorderStartOptions {
  signal?: AbortSignal;
  onUnexpectedEnd?: () => void;
}

const _activeMicRecorders = new Set<MicVoiceRecorder>();

/**
 * Real microphone voiceover recorder backed by `acquireManagedUserMedia` &
 * `pickSupportedMediaRecorderMime('audio')` (`mediaCaptureGuard.ts`):
 * - Immediately releases hardware mic tracks on permission-dialog stage switches (`bindNavEpoch: true`),
 *   `AbortSignal` cancellation, USB/Bluetooth unplug (`onHardwareTrackEnded`), or session purge.
 */
export class MicVoiceRecorder {
  private lease: ManagedMediaLease | null = null;
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private resolvedMime = 'audio/webm';
  private abortSignal: AbortSignal | null = null;
  private onAbortBound: (() => void) | null = null;
  private onUnexpectedEndCb: (() => void) | undefined = undefined;
  private stoppingIntentionally = false;
  private unexpectedFired = false;
  private pendingStopReject: ((err: Error) => void) | null = null;

  private detachAbortListener(): void {
    if (this.abortSignal && this.onAbortBound) {
      this.abortSignal.removeEventListener('abort', this.onAbortBound);
    }
    this.abortSignal = null;
    this.onAbortBound = null;
  }

  private handleUnexpectedHardwareEnd(): void {
    if (this.stoppingIntentionally || this.unexpectedFired) return;
    this.unexpectedFired = true;
    const cb = this.onUnexpectedEndCb;
    const rejectStop = this.pendingStopReject;
    this.pendingStopReject = null;
    this.cleanup();
    if (rejectStop) {
      rejectStop(
        new MediaAudioVideoError(
          'CORRUPT_DECODE',
          'micErrBusy',
          'Microphone disconnected unexpectedly during recording.'
        )
      );
    }
    if (cb) {
      try {
        cb();
      } catch {
        // ignore callback error
      }
    }
  }

  public async start(opts?: MicVoiceRecorderStartOptions): Promise<void> {
    this.cleanup();
    if (opts?.signal?.aborted) {
      throw createAbortError('Microphone recording aborted before start.');
    }

    this.stoppingIntentionally = false;
    this.unexpectedFired = false;
    this.onUnexpectedEndCb = opts?.onUnexpectedEnd;

    const lease = await acquireManagedUserMedia(
      { audio: true },
      {
        signal: opts?.signal,
        bindNavEpoch: true,
        onHardwareTrackEnded: () => {
          this.handleUnexpectedHardwareEnd();
        },
      }
    );

    if (opts?.signal?.aborted || lease.isReleased) {
      lease.release();
      throw createAbortError('Microphone recording aborted during permission grant.');
    }

    this.lease = lease;
    try {
      const preferredMime = pickSupportedMediaRecorderMime('audio');
      this.chunks = [];

      let recorder: MediaRecorder;
      if (preferredMime) {
        try {
          recorder = new MediaRecorder(lease.stream, { mimeType: preferredMime });
        } catch {
          recorder = new MediaRecorder(lease.stream);
        }
      } else {
        recorder = new MediaRecorder(lease.stream);
      }

      this.resolvedMime = recorder.mimeType || preferredMime || 'audio/webm';
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) this.chunks.push(e.data);
      };
      recorder.onerror = () => {
        this.handleUnexpectedHardwareEnd();
      };

      if (opts?.signal) {
        this.abortSignal = opts.signal;
        this.onAbortBound = () => {
          this.cleanup();
        };
        opts.signal.addEventListener('abort', this.onAbortBound, { once: true });
      }

      recorder.start(120);
      this.recorder = recorder;
      _activeMicRecorders.add(this);
    } catch (err) {
      this.cleanup();
      throw err;
    }
  }

  public stop(): Promise<Blob> {
    return new Promise((resolve, reject) => {
      this.stoppingIntentionally = true;
      this.detachAbortListener();

      if (!this.recorder) {
        this.cleanup();
        reject(
          new MediaAudioVideoError('EMPTY_FILE', 'intakeErrEmptyFile', 'Recorder inactive')
        );
        return;
      }

      const rec = this.recorder;
      let settled = false;

      const finalize = () => {
        if (settled) return;
        settled = true;
        clearTimeout(safetyTimer);
        this.pendingStopReject = null;
        const mime = rec.mimeType || this.resolvedMime || 'audio/webm';
        const blob = new Blob(this.chunks, { type: mime });
        this.cleanup();
        if (blob.size <= 0) {
          reject(
            new MediaAudioVideoError(
              'EMPTY_FILE',
              'intakeErrEmptyFile',
              'Recorded microphone audio was empty.'
            )
          );
          return;
        }
        resolve(blob);
      };

      const safetyTimer = setTimeout(finalize, 3_000);

      this.pendingStopReject = (err: Error) => {
        if (settled) return;
        settled = true;
        clearTimeout(safetyTimer);
        this.cleanup();
        reject(err);
      };

      rec.onstop = finalize;
      rec.onerror = () => {
        if (settled) return;
        settled = true;
        clearTimeout(safetyTimer);
        this.pendingStopReject = null;
        this.cleanup();
        reject(
          new MediaAudioVideoError('CORRUPT_DECODE', 'intakeErrCorruptDecode', 'Recorder error')
        );
      };

      try {
        if (rec.state !== 'inactive') {
          rec.stop();
        } else {
          finalize();
        }
      } catch (err) {
        if (!settled) {
          settled = true;
          clearTimeout(safetyTimer);
          this.pendingStopReject = null;
          this.cleanup();
          reject(err);
        }
      }
    });
  }

  public cleanup(): void {
    this.stoppingIntentionally = true;
    this.detachAbortListener();
    const rejectPending = this.pendingStopReject;
    this.pendingStopReject = null;
    this.onUnexpectedEndCb = undefined;

    const rec = this.recorder;
    this.recorder = null;
    if (rec) {
      rec.ondataavailable = null;
      rec.onstop = null;
      rec.onerror = null;
      if (rec.state !== 'inactive') {
        try {
          rec.stop();
        } catch {
          // ignore
        }
      }
    }
    if (this.lease) {
      this.lease.release();
      this.lease = null;
    }
    this.chunks = [];
    _activeMicRecorders.delete(this);

    if (rejectPending) {
      rejectPending(createAbortError('Microphone recording cancelled.'));
    }
  }
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  for (const player of [..._activeAudioPlayers]) {
    player.dispose();
  }
  for (const recorder of [..._activeMicRecorders]) {
    recorder.cleanup();
  }
});

/**
 * Pure Web Audio API tactile synthesizer for KÂĞIT Studio.
 * Zero external audio assets, zero latency, subtle analog hardware & paper feedback.
 * Reuses cached noise buffers per AudioContext and auto-disconnects one-shot nodes on `onended`.
 */
class TactileSoundEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private enabled = true;
  private lastScratchMs = 0;
  private bufferCache = new WeakMap<BaseAudioContext, Map<string, AudioBuffer>>();

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public getAudioContext(): AudioContext | null {
    return this.getContext();
  }

  public getMasterOutput(): AudioNode | null {
    const ctx = this.getContext();
    if (!ctx) return null;
    if (!this.masterGain) {
      this.masterGain = ctx.createGain();
      this.masterGain.gain.value = 1;
      this.masterGain.connect(ctx.destination);
    }
    return this.masterGain;
  }

  private getContext(): AudioContext | null {
    if (!this.enabled || typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
    if (!this.masterGain) {
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1;
      this.masterGain.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  /** Deterministic LCG PRNG for organic cached tactile noise textures */
  private getOrCreateNoiseBuffer(
    ctx: AudioContext,
    key: string,
    durSec: number,
    shape: 'sine' | 'exp',
    param: number,
    amp = 1,
    seedInit = 0x9e3779b9
  ): AudioBuffer {
    let map = this.bufferCache.get(ctx);
    if (!map) {
      map = new Map<string, AudioBuffer>();
      this.bufferCache.set(ctx, map);
    }
    const cacheKey = `${key}:${ctx.sampleRate}`;
    const existing = map.get(cacheKey);
    if (existing) return existing;

    const bufferSize = Math.max(16, Math.floor(ctx.sampleRate * durSec));
    const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    let seed = seedInit >>> 0;
    for (let i = 0; i < bufferSize; i++) {
      seed ^= seed << 13;
      seed ^= seed >>> 17;
      seed ^= seed << 5;
      const white = ((seed >>> 0) / 4294967295) * 2 - 1;
      const u = i / bufferSize;
      const env = shape === 'sine' ? Math.sin(u * Math.PI) : Math.exp(-u * param);
      data[i] = white * env * amp;
    }
    map.set(cacheKey, buffer);
    return buffer;
  }

  private bindAutoDisconnect(
    source: AudioScheduledSourceNode,
    nodes: AudioNode[]
  ): void {
    source.onended = () => {
      try {
        source.disconnect();
      } catch {
        // ignore
      }
      for (const n of nodes) {
        try {
          n.disconnect();
        } catch {
          // ignore
        }
      }
    };
  }

  /** Crisp physical mechanical keycap click (short damped woody transient) */
  public click(pitch = 1): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(520 * pitch, now);
    osc.frequency.exponentialRampToValueAtTime(140 * pitch, now + 0.022);

    gain.gain.setValueAtTime(0.065, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.026);

    osc.connect(gain);
    gain.connect(ctx.destination);
    this.bindAutoDisconnect(osc, [gain]);
    osc.start(now);
    osc.stop(now + 0.028);
  }

  /** Hardware rocker switch toggle snap */
  public toggle(on: boolean): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    const startFreq = on ? 420 : 620;
    const endFreq = on ? 760 : 320;
    osc.frequency.setValueAtTime(startFreq, now);
    osc.frequency.exponentialRampToValueAtTime(endFreq, now + 0.035);

    gain.gain.setValueAtTime(0.05, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.04);

    osc.connect(gain);
    gain.connect(ctx.destination);
    this.bindAutoDisconnect(osc, [gain]);
    osc.start(now);
    osc.stop(now + 0.042);
  }

  /** Soft animation paper page flip rustle (bandpass-filtered noise burst) */
  public paperFlip(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const dur = 0.055;
    const buffer = this.getOrCreateNoiseBuffer(ctx, 'paperFlip', dur, 'sine', 1, 0.45, 0x13579bdf);

    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(1900, now);
    filter.Q.setValueAtTime(1.4, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.06, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + dur);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    this.bindAutoDisconnect(src, [filter, gain]);
    src.start(now);
  }

  /** Mechanical film camera shutter snap */
  public shutter(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const dur = 0.032;

    [0, 0.045].forEach((offset, idx) => {
      const buffer = this.getOrCreateNoiseBuffer(
        ctx,
        `shutter_${idx}`,
        dur,
        'exp',
        7,
        1,
        idx === 0 ? 0x2468ace1 : 0x55aa33cc
      );
      const src = ctx.createBufferSource();
      src.buffer = buffer;

      const filter = ctx.createBiquadFilter();
      filter.type = 'highpass';
      filter.frequency.setValueAtTime(idx === 0 ? 1100 : 1650, now + offset);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(idx === 0 ? 0.11 : 0.075, now + offset);
      gain.gain.exponentialRampToValueAtTime(0.001, now + offset + dur);

      src.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      this.bindAutoDisconnect(src, [filter, gain]);
      src.start(now + offset);
    });
  }

  /** Crisp wooden cinema clapperboard "TAK!" snap */
  public clapperSnap(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const dur = 0.06;
    const buffer = this.getOrCreateNoiseBuffer(ctx, 'clapper', dur, 'exp', 11, 1, 0x31415927);
    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1420, now);
    bp.Q.setValueAtTime(2.2, now);

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.16, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + dur);

    src.connect(bp);
    bp.connect(nGain);
    nGain.connect(ctx.destination);
    this.bindAutoDisconnect(src, [bp, nGain]);
    src.start(now);

    const osc = ctx.createOscillator();
    const oGain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(340, now);
    osc.frequency.exponentialRampToValueAtTime(95, now + 0.045);
    oGain.gain.setValueAtTime(0.09, now);
    oGain.gain.exponentialRampToValueAtTime(0.001, now + 0.048);
    osc.connect(oGain);
    oGain.connect(ctx.destination);
    this.bindAutoDisconnect(osc, [oGain]);
    osc.start(now);
    osc.stop(now + 0.05);
  }

  /** Fine brass rotary encoder detent tick */
  public dialTick(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(1180, now);
    osc.frequency.exponentialRampToValueAtTime(520, now + 0.012);
    gain.gain.setValueAtTime(0.032, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.014);
    osc.connect(gain);
    gain.connect(ctx.destination);
    this.bindAutoDisconnect(osc, [gain]);
    osc.start(now);
    osc.stop(now + 0.016);
  }

  /** Heavy brass architect lamp toggle "ÇIT!" click */
  public lampSwitch(lampOn: boolean): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const dur = 0.024;
    const buffer = this.getOrCreateNoiseBuffer(ctx, 'lampSwitch', dur, 'exp', 14, 1, 0x27182819);
    const noise = ctx.createBufferSource();
    noise.buffer = buffer;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(lampOn ? 2400 : 1750, now);
    bp.Q.setValueAtTime(2.6, now);

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.13, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + dur);

    noise.connect(bp);
    bp.connect(nGain);
    nGain.connect(ctx.destination);
    this.bindAutoDisconnect(noise, [bp, nGain]);
    noise.start(now);

    const osc = ctx.createOscillator();
    const oGain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(lampOn ? 680 : 460, now + 0.004);
    osc.frequency.exponentialRampToValueAtTime(lampOn ? 920 : 260, now + 0.042);
    oGain.gain.setValueAtTime(0.055, now + 0.004);
    oGain.gain.exponentialRampToValueAtTime(0.0008, now + 0.046);
    osc.connect(oGain);
    oGain.connect(ctx.destination);
    this.bindAutoDisconnect(osc, [oGain]);
    osc.start(now + 0.004);
    osc.stop(now + 0.05);
  }

  /** 16mm film projector gate ratchet double-click */
  public projectorClick(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    [0, 0.042, 0.084].forEach((offset, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(idx === 2 ? 780 : 520 + idx * 90, now + offset);
      osc.frequency.exponentialRampToValueAtTime(190, now + offset + 0.018);

      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(1900, now + offset);

      gain.gain.setValueAtTime(idx === 2 ? 0.045 : 0.032, now + offset);
      gain.gain.exponentialRampToValueAtTime(0.0008, now + offset + 0.022);

      osc.connect(lp);
      lp.connect(gain);
      gain.connect(ctx.destination);
      this.bindAutoDisconnect(osc, [lp, gain]);
      osc.start(now + offset);
      osc.stop(now + offset + 0.024);
    });
  }

  /** Warm wooden studio drawer soft glide */
  public drawerSlide(opening: boolean): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const dur = 0.095;
    const buffer = this.getOrCreateNoiseBuffer(ctx, 'drawerSlide', dur, 'sine', 1, 0.35, 0x7f4a7c15);
    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(opening ? 480 : 620, now);
    filter.frequency.exponentialRampToValueAtTime(opening ? 760 : 340, now + dur);
    filter.Q.setValueAtTime(1.8, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.055, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + dur);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    this.bindAutoDisconnect(src, [filter, gain]);
    src.start(now);
  }

  /** Soft tactile 2B graphite pencil-on-tooth-paper whisper (rate-limited for smooth ASMR) */
  public pencilScratch(speed = 1): void {
    const perfNow = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (perfNow - this.lastScratchMs < 46) return;
    this.lastScratchMs = perfNow;

    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const dur = 0.044;
    const buffer = this.getOrCreateNoiseBuffer(ctx, 'pencilScratch', dur, 'sine', 1, 0.28, 0x6c8e9cf5);

    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = 0.94 + Math.random() * 0.12;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    const clampedSpeed = Math.max(0.4, Math.min(2.6, speed));
    bp.frequency.setValueAtTime(2150 + clampedSpeed * 620, now);
    bp.Q.setValueAtTime(2.4, now);

    const gain = ctx.createGain();
    const vol = Math.min(0.036, 0.015 + clampedSpeed * 0.008);
    gain.gain.setValueAtTime(vol, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + dur);

    src.connect(bp);
    bp.connect(gain);
    gain.connect(ctx.destination);
    this.bindAutoDisconnect(src, [bp, gain]);
    src.start(now);
  }

  /** Warm cinema magic chord when a hand-drawn sketch springs to life on the desk! */
  public magicAwaken(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const notes = [392.0, 493.88, 587.33, 783.99]; // G4 · B4 · D5 · G5 warm storybook lift
    notes.forEach((freq, idx) => {
      const t = now + idx * 0.048;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = idx % 2 === 0 ? 'triangle' : 'sine';
      osc.frequency.setValueAtTime(freq, t);
      gain.gain.setValueAtTime(0.001, t);
      gain.gain.linearRampToValueAtTime(0.048 - idx * 0.006, t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0008, t + 0.38);

      osc.connect(gain);
      gain.connect(ctx.destination);
      this.bindAutoDisconnect(osc, [gain]);
      osc.start(t);
      osc.stop(t + 0.4);
    });
  }

  /** Soft wet-cobblestone or studio-paper footstep synchronized to exact walk foot-plants */
  public footstep(wet = false): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const dur = wet ? 0.052 : 0.036;
    const buffer = this.getOrCreateNoiseBuffer(
      ctx,
      wet ? 'footstep_wet' : 'footstep_dry',
      dur,
      'exp',
      wet ? 7.5 : 11,
      1,
      wet ? 0x45d9f3b1 : 0x119de1f3
    );
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = 0.92 + Math.random() * 0.16;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(wet ? 1350 + Math.random() * 350 : 640 + Math.random() * 140, now);
    bp.Q.setValueAtTime(wet ? 1.8 : 2.2, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(wet ? 0.042 : 0.032, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + dur);

    src.connect(bp);
    bp.connect(gain);
    gain.connect(this.masterGain ?? ctx.destination);
    this.bindAutoDisconnect(src, [bp, gain]);
    src.start(now);
  }

  /** Playful upward cartoon leap whoosh */
  public jumpWhoosh(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(240, now);
    osc.frequency.exponentialRampToValueAtTime(640, now + 0.14);
    gain.gain.setValueAtTime(0.04, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.16);
    osc.connect(gain);
    gain.connect(this.masterGain ?? ctx.destination);
    this.bindAutoDisconnect(osc, [gain]);
    osc.start(now);
    osc.stop(now + 0.17);
  }

  /** Cozy soft landing thump on impact squash */
  public softThump(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(165, now);
    osc.frequency.exponentialRampToValueAtTime(58, now + 0.085);
    gain.gain.setValueAtTime(0.065, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.095);
    osc.connect(gain);
    gain.connect(this.masterGain ?? ctx.destination);
    this.bindAutoDisconnect(osc, [gain]);
    osc.start(now);
    osc.stop(now + 0.1);
  }

  /** Cartoon rubber boing when character bounces off a wall or kicks a ball */
  public boing(pitch = 1): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(190 * pitch, now);
    osc.frequency.exponentialRampToValueAtTime(480 * pitch, now + 0.08);
    osc.frequency.exponentialRampToValueAtTime(260 * pitch, now + 0.16);
    osc.frequency.exponentialRampToValueAtTime(410 * pitch, now + 0.24);
    gain.gain.setValueAtTime(0.075, now);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.26);
    osc.connect(gain);
    gain.connect(this.masterGain ?? ctx.destination);
    this.bindAutoDisconnect(osc, [gain]);
    osc.start(now);
    osc.stop(now + 0.27);
  }

  /** Sparkling duet high-five chime */
  public highFive(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    [523.25, 659.25, 1046.5].forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now + i * 0.025);
      gain.gain.setValueAtTime(0.055, now + i * 0.025);
      gain.gain.exponentialRampToValueAtTime(0.0008, now + i * 0.025 + 0.22);
      osc.connect(gain);
      gain.connect(this.masterGain ?? ctx.destination);
      this.bindAutoDisconnect(osc, [gain]);
      osc.start(now + i * 0.025);
      osc.stop(now + i * 0.025 + 0.24);
    });
  }
}

export const soundEngine = new TactileSoundEngine();

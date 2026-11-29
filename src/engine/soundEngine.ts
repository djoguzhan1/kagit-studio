/**
 * Procedural Web Audio Foley & Tactile Studio Sound Engine (Rank-1 `studio-state-core`, `Tarjan SCC = 0`)
 * Zero external audio files required: synthesizes mechanical keycap clicks,
 * crisp animation paper flips, warm lamp switch snaps, pencil graphite texture,
 * wooden puppet drawer slides, cartoon boings, footsteps, magic sparkles & camera shutters.
 *
 * COLD-LOAD GESTURE GATE:
 * Never constructs `new AudioContext()` or calls `ctx.resume()` until the user has
 * genuinely interacted with the page (`pointerdown`, `mousedown`, `touchstart`, `touchend`,
 * `click`, `keydown` capture listener or `navigator.userActivation.hasBeenActive === true`),
 * eliminating all Chromium `"The AudioContext was not allowed to start"` console warnings
 * during cold-load stage auto-animations.
 */

import { scopeEpochGuard } from './scopeEpochGuard';

const USER_ACTIVATION_EVENTS = [
  'pointerdown',
  'mousedown',
  'touchstart',
  'touchend',
  'click',
  'keydown',
] as const;

let _gestureUnlocked = false;
let _gestureListenersAttached = false;
const _onGestureUnlockCallbacks = new Set<() => void>();

function detachWindowGestureListeners(handler: (ev: Event) => void): void {
  if (typeof window === 'undefined' || typeof window.removeEventListener !== 'function') return;
  for (const evt of USER_ACTIVATION_EVENTS) {
    window.removeEventListener(evt, handler, true);
  }
  _gestureListenersAttached = false;
}

function ensureWindowGestureListeners(): void {
  if (_gestureUnlocked || _gestureListenersAttached) return;
  if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') return;

  const onUserGesture = (ev: Event) => {
    if (typeof navigator !== 'undefined' && 'userActivation' in navigator) {
      const ua = (
        navigator as Navigator & {
          userActivation?: { hasBeenActive?: boolean; isActive?: boolean };
        }
      ).userActivation;
      if (ua && !ua.hasBeenActive && !ua.isActive && ev.isTrusted === false) {
        return;
      }
    }
    _gestureUnlocked = true;
    detachWindowGestureListeners(onUserGesture);
    for (const cb of [..._onGestureUnlockCallbacks]) {
      try {
        cb();
      } catch {
        // ignore listener failure
      }
    }
  };

  _gestureListenersAttached = true;
  for (const evt of USER_ACTIVATION_EVENTS) {
    window.addEventListener(evt, onUserGesture, { capture: true, passive: true });
  }
}

function hasUserGestureUnlockedAudio(): boolean {
  if (_gestureUnlocked) return true;

  if (typeof navigator !== 'undefined' && 'userActivation' in navigator) {
    const ua = (
      navigator as Navigator & {
        userActivation?: { hasBeenActive?: boolean; isActive?: boolean };
      }
    ).userActivation;
    if (ua && (ua.hasBeenActive === true || ua.isActive === true)) {
      _gestureUnlocked = true;
      return true;
    }
    ensureWindowGestureListeners();
    return false;
  }

  // Pure Node / headless unit tests without DOM `document`
  if (typeof document === 'undefined') {
    return true;
  }

  ensureWindowGestureListeners();
  return _gestureUnlocked;
}

function canResumeSuspendedContextNow(): boolean {
  if (typeof navigator !== 'undefined' && 'userActivation' in navigator) {
    const ua = (
      navigator as Navigator & {
        userActivation?: { hasBeenActive?: boolean; isActive?: boolean };
      }
    ).userActivation;
    if (ua) {
      return ua.isActive === true || ua.hasBeenActive === true;
    }
  }
  return _gestureUnlocked || typeof document === 'undefined';
}

class TactileSoundEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private enabled = true;
  private noiseBuf: AudioBuffer | null = null;
  private lastScratchMs = 0;
  private lastFootstepMs = 0;
  private resumeInFlight = false;
  private rearmListenersAttached = false;

  constructor() {
    ensureWindowGestureListeners();
    _onGestureUnlockCallbacks.add(() => {
      if (this.enabled && this.ctx && this.ctx.state === 'suspended') {
        this.tryResumeContext();
      }
    });
    scopeEpochGuard.registerSessionPurgeHook(() => {
      this.noiseBuf = null;
      this.lastScratchMs = 0;
      this.lastFootstepMs = 0;
    });
  }

  setEnabled(on: boolean) {
    this.enabled = on;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  hasUserGestureUnlock(): boolean {
    return hasUserGestureUnlockedAudio();
  }

  private tryResumeContext(): void {
    if (!this.ctx || this.ctx.state !== 'suspended' || this.resumeInFlight) return;
    if (!canResumeSuspendedContextNow()) {
      this.armOneShotResumeOnNextGesture();
      return;
    }
    this.resumeInFlight = true;
    void this.ctx
      .resume()
      .catch(() => {})
      .finally(() => {
        this.resumeInFlight = false;
      });
  }

  private armOneShotResumeOnNextGesture(): void {
    if (this.rearmListenersAttached) return;
    if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') return;
    this.rearmListenersAttached = true;

    const onNextGesture = () => {
      for (const evt of USER_ACTIVATION_EVENTS) {
        window.removeEventListener(evt, onNextGesture, true);
      }
      this.rearmListenersAttached = false;
      _gestureUnlocked = true;
      if (this.enabled && this.ctx && this.ctx.state === 'suspended') {
        this.tryResumeContext();
      }
    };

    for (const evt of USER_ACTIVATION_EVENTS) {
      window.addEventListener(evt, onNextGesture, { capture: true, passive: true });
    }
  }

  private getContext(ignoreEnabledFlag = false): AudioContext | null {
    if ((!this.enabled && !ignoreEnabledFlag) || typeof window === 'undefined') return null;
    if (!hasUserGestureUnlockedAudio()) {
      return null;
    }

    if (this.ctx && this.ctx.state === 'closed') {
      this.ctx = null;
      this.master = null;
      this.noiseBuf = null;
    }

    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AC) return null;
      try {
        this.ctx = new AC();
        const comp = this.ctx.createDynamicsCompressor();
        comp.threshold.value = -10;
        comp.knee.value = 18;
        comp.ratio.value = 6;
        comp.attack.value = 0.003;
        comp.release.value = 0.14;
        comp.connect(this.ctx.destination);

        this.master = this.ctx.createGain();
        this.master.gain.value = 0.62;
        this.master.connect(comp);
      } catch {
        this.ctx = null;
        this.master = null;
        return null;
      }
    }

    if (this.ctx.state === 'suspended') {
      this.tryResumeContext();
      const curState = this.ctx.state as string;
      if (curState !== 'running' && !canResumeSuspendedContextNow()) {
        return null;
      }
    }

    return this.ctx;
  }

  /** Exposes shared WebAudio context + master bus ONLY after user activation unlock */
  getAudioContext(): AudioContext | null {
    return this.getContext(true);
  }

  getMasterOutput(): AudioNode | null {
    const ctx = this.getAudioContext();
    if (!ctx) return null;
    return this.master ?? ctx.destination;
  }

  private getNoiseBuffer(ctx: AudioContext): AudioBuffer {
    if (this.noiseBuf && this.noiseBuf.sampleRate === ctx.sampleRate) {
      return this.noiseBuf;
    }
    const length = Math.floor(ctx.sampleRate * 0.35);
    const buf = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buf.getChannelData(0);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99765 * b0 + white * 0.099046;
      b1 = 0.963 * b1 + white * 0.2965164;
      b2 = 0.57 * b2 + white * 1.0526913;
      data[i] = (b0 + b1 + b2 + white * 0.1848) * 0.22;
    }
    this.noiseBuf = buf;
    return buf;
  }

  /** Tactile PBT mechanical keycap click */
  click(pitch = 1.0) {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(520 * pitch, t);
    osc.frequency.exponentialRampToValueAtTime(135 * pitch, t + 0.026);

    gain.gain.setValueAtTime(0.28, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.028);

    osc.connect(gain);
    gain.connect(this.master);
    osc.start(t);
    osc.stop(t + 0.03);
  }

  /** Soft toggle snap (two-tone tactile switch) */
  toggle(active: boolean) {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    const f0 = active ? 360 : 540;
    const f1 = active ? 620 : 310;
    osc.frequency.setValueAtTime(f0, t);
    osc.frequency.exponentialRampToValueAtTime(f1, t + 0.045);

    gain.gain.setValueAtTime(0.22, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.05);

    osc.connect(gain);
    gain.connect(this.master);
    osc.start(t);
    osc.stop(t + 0.055);
  }

  /** Crisp animation paper sheet flip / page turn */
  paperFlip() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(950, t);
    filter.frequency.exponentialRampToValueAtTime(2400, t + 0.085);
    filter.Q.value = 1.6;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.001, t);
    gain.gain.linearRampToValueAtTime(0.32, t + 0.016);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.095);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(this.master);
    src.start(t);
    src.stop(t + 0.1);
  }

  /** Brass desk lamp pull-chain / toggle click */
  lampSwitch(isNight: boolean) {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc1 = ctx.createOscillator();
    const g1 = ctx.createGain();
    osc1.type = 'square';
    osc1.frequency.setValueAtTime(isNight ? 880 : 1120, t);
    osc1.frequency.exponentialRampToValueAtTime(240, t + 0.018);
    g1.gain.setValueAtTime(0.16, t);
    g1.gain.exponentialRampToValueAtTime(0.001, t + 0.02);
    osc1.connect(g1);
    g1.connect(this.master);
    osc1.start(t);
    osc1.stop(t + 0.022);

    const osc2 = ctx.createOscillator();
    const g2 = ctx.createGain();
    osc2.type = 'triangle';
    osc2.frequency.setValueAtTime(isNight ? 420 : 680, t + 0.032);
    osc2.frequency.exponentialRampToValueAtTime(180, t + 0.065);
    g2.gain.setValueAtTime(0.24, t + 0.032);
    g2.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
    osc2.connect(g2);
    g2.connect(this.master);
    osc2.start(t + 0.032);
    osc2.stop(t + 0.075);
  }

  /** Mechanical camera shutter for Paper Capture */
  shutter() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1800;
    bp.Q.value = 2.2;

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.35, t);
    g.gain.exponentialRampToValueAtTime(0.01, t + 0.025);
    g.gain.setValueAtTime(0.28, t + 0.045);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.085);

    src.connect(bp);
    bp.connect(g);
    g.connect(this.master);
    src.start(t);
    src.stop(t + 0.095);
  }

  /** Wooden flat-file drawer slide */
  drawerSlide(open: boolean) {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const lp = ctx.createBiquadFilter();
    lp.type = 'bandpass';
    lp.frequency.setValueAtTime(open ? 280 : 440, t);
    lp.frequency.exponentialRampToValueAtTime(open ? 520 : 230, t + 0.14);
    lp.Q.value = 2.5;

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, t);
    g.gain.linearRampToValueAtTime(0.22, t + 0.03);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.15);

    src.connect(lp);
    lp.connect(g);
    g.connect(this.master);
    src.start(t);
    src.stop(t + 0.16);
  }

  /** Subtle graphite-on-paper grain whisper during fast brush strokes */
  pencilScratch(velocity = 0.5) {
    const now = performance.now();
    if (now - this.lastScratchMs < 55) return;
    this.lastScratchMs = now;

    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 2600 + Math.min(1, velocity) * 900;
    bp.Q.value = 1.9;

    const g = ctx.createGain();
    const amp = Math.min(0.11, 0.03 + velocity * 0.07);
    g.gain.setValueAtTime(amp, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.045);

    src.connect(bp);
    bp.connect(g);
    g.connect(this.master);
    src.start(t);
    src.stop(t + 0.05);
  }

  /** Cartoon rubber squash-and-stretch BOING! */
  boing(pitch = 1.0) {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    const g = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(165 * pitch, t);
    osc.frequency.exponentialRampToValueAtTime(490 * pitch, t + 0.11);
    osc.frequency.exponentialRampToValueAtTime(280 * pitch, t + 0.28);

    lfo.frequency.value = 26;
    lfoGain.gain.setValueAtTime(42, t);
    lfoGain.gain.exponentialRampToValueAtTime(2, t + 0.28);
    lfo.connect(lfoGain);
    lfoGain.connect(osc.frequency);

    g.gain.setValueAtTime(0.32, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.3);

    osc.connect(g);
    g.connect(this.master);
    osc.start(t);
    lfo.start(t);
    osc.stop(t + 0.31);
    lfo.stop(t + 0.31);
  }

  /** Airy cartoon jump upward whoosh */
  jumpWhoosh() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(190, t);
    osc.frequency.exponentialRampToValueAtTime(680, t + 0.16);
    g.gain.setValueAtTime(0.26, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
    osc.connect(g);
    g.connect(this.master);
    osc.start(t);
    osc.stop(t + 0.19);

    const noise = ctx.createBufferSource();
    noise.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(600, t);
    bp.frequency.exponentialRampToValueAtTime(2800, t + 0.16);
    bp.Q.value = 1.8;
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.18, t);
    ng.gain.exponentialRampToValueAtTime(0.001, t + 0.17);
    noise.connect(bp);
    bp.connect(ng);
    ng.connect(this.master);
    noise.start(t);
    noise.stop(t + 0.18);
  }

  /** Soft landing / cartoon walk footstep (supports wet rain puddle splash!) */
  footstep(wet = false) {
    const now = performance.now();
    if (now - this.lastFootstepMs < 110) return;
    this.lastFootstepMs = now;

    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    const jitter = 0.92 + Math.random() * 0.18;
    osc.frequency.setValueAtTime(135 * jitter, t);
    osc.frequency.exponentialRampToValueAtTime(48, t + 0.055);
    g.gain.setValueAtTime(0.16, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.06);
    osc.connect(g);
    g.connect(this.master);
    osc.start(t);
    osc.stop(t + 0.065);

    if (wet) {
      const src = ctx.createBufferSource();
      src.buffer = this.getNoiseBuffer(ctx);
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(1950 * jitter, t);
      bp.frequency.exponentialRampToValueAtTime(3600, t + 0.075);
      bp.Q.value = 2.1;
      const wg = ctx.createGain();
      wg.gain.setValueAtTime(0.14, t);
      wg.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
      src.connect(bp);
      bp.connect(wg);
      wg.connect(this.master);
      src.start(t);
      src.stop(t + 0.085);
    }
  }

  /** Warm pentatonic harp / marimba sparkle when a paper drawing comes to life! */
  magicAwaken() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;
    const notes = [523.25, 659.25, 783.99, 1046.5, 1318.5];

    notes.forEach((freq, idx) => {
      const start = t + idx * 0.048;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, start);
      g.gain.setValueAtTime(0.001, start);
      g.gain.linearRampToValueAtTime(0.2, start + 0.012);
      g.gain.exponentialRampToValueAtTime(0.001, start + 0.34);
      osc.connect(g);
      g.connect(this.master!);
      osc.start(start);
      osc.stop(start + 0.36);
    });
  }

  /** Crisp celebratory high-five / clap pop */
  highFive() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1550;
    bp.Q.value = 1.4;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.38, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
    src.connect(bp);
    bp.connect(g);
    g.connect(this.master);
    src.start(t);
    src.stop(t + 0.075);

    const ding = ctx.createOscillator();
    const dg = ctx.createGain();
    ding.type = 'sine';
    ding.frequency.setValueAtTime(880, t + 0.02);
    ding.frequency.exponentialRampToValueAtTime(1320, t + 0.14);
    dg.gain.setValueAtTime(0.18, t + 0.02);
    dg.gain.exponentialRampToValueAtTime(0.001, t + 0.22);
    ding.connect(dg);
    dg.connect(this.master);
    ding.start(t + 0.02);
    ding.stop(t + 0.23);
  }

  /** Soft felt / wooden puppet pin placement thump */
  softThump() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(185, t);
    osc.frequency.exponentialRampToValueAtTime(64, t + 0.07);
    g.gain.setValueAtTime(0.24, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.075);
    osc.connect(g);
    g.connect(this.master);
    osc.start(t);
    osc.stop(t + 0.08);
  }

  /** Crisp wooden cinema clapperboard ACTION! snap */
  clapperSnap() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(2150, t);
    bp.Q.value = 1.7;

    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.42, t);
    ng.gain.exponentialRampToValueAtTime(0.001, t + 0.048);
    src.connect(bp);
    bp.connect(ng);
    ng.connect(this.master);
    src.start(t);
    src.stop(t + 0.055);

    const wood = ctx.createOscillator();
    const wg = ctx.createGain();
    wood.type = 'triangle';
    wood.frequency.setValueAtTime(760, t);
    wood.frequency.exponentialRampToValueAtTime(195, t + 0.042);
    wg.gain.setValueAtTime(0.34, t);
    wg.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
    wood.connect(wg);
    wg.connect(this.master);
    wood.start(t);
    wood.stop(t + 0.055);
  }

  /** Precision mechanical rotary dial / jog-wheel detent tick */
  dialTick(pitch = 1.0) {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(980 * pitch, t);
    osc.frequency.exponentialRampToValueAtTime(340 * pitch, t + 0.014);
    g.gain.setValueAtTime(0.14, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.016);
    osc.connect(g);
    g.connect(this.master);
    osc.start(t);
    osc.stop(t + 0.018);
  }

  /** Warm vintage 35mm film projector frame advance click */
  projectorClick() {
    const ctx = this.getContext();
    if (!ctx || !this.master) return;
    const t = ctx.currentTime;

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'square';
    osc.frequency.setValueAtTime(640, t);
    osc.frequency.exponentialRampToValueAtTime(180, t + 0.019);
    g.gain.setValueAtTime(0.12, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.022);
    osc.connect(g);
    g.connect(this.master);
    osc.start(t);
    osc.stop(t + 0.025);
  }
}

export const soundEngine = new TactileSoundEngine();

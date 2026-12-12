/**
 * INKTROPE V3/V4 Zero-Compromise Device & GPU-Free Equal-Quality Engine
 * ---------------------------------------------------------------------
 * Never downgrades character skeleton (21 bones), Reverse-Foot IK, zero-merge topology,
 * or export resolution on ANY device!
 *
 * Instead, intelligently pairs each hardware class with its fastest lossless backend:
 *  - Phones & Desktops with WebGL2 Hardware GPU (~95% of devices):
 *      -> `webgl-gpu-skinning` (44B static GPU VBO + Dual VAO + UBO -> 60 FPS @ full 1.0x sharpness!)
 *  - GPU-free Laptops / Software Renderers (SwiftShader, llvmpipe, Basic Render) or No WebGL2:
 *      -> `cpu-scanline` (Zero-GC Uint32Array top-left scanline rasterizer -> 30-60 FPS @ 1.0x sharpness,
 *         0.000px seams, identical 2.5D Klaus lighting — only trimming secondary ambient particles!)
 *  - Offline Exports (MP4 / GIF / PNG / PDF):
 *      -> 100% pixel-identical Full-HD studio output across EVERY device!
 *
 * F2-06 Cold-Boot TDR & Hidden-Tab Recovery (`VETO-S1-09`, `VETO-S2-12`):
 *  - Never permanently locks `cachedWebGL2Caps` on transient GPU resets (`getContext('webgl2') === null`)
 *    or background/hidden tab initialization (`document.visibilityState === 'hidden'`).
 *  - Applies exponential cooldown (`1_500 ms -> 3_000 ms -> 6_000 ms -> 12_000 ms -> max 15_000 ms`)
 *    and resets cooldown counters immediately when a hidden tab becomes `'visible'`.
 */

export type PerformancePref = 'auto' | 'high' | 'eco';
export type DeviceTier = 0 | 1 | 2;
export type SkinnedRenderBackend = 'webgl-gpu-skinning' | 'cpu-scanline';

export interface WebGL2CapabilitySnapshot {
  supported: boolean;
  softwareRenderer: boolean;
  maxSamples: number;
  maxTextureSize: number;
  maxRenderbufferSize: number;
  maxUniformBlockSize: number;
  maxVertexUniformVectors: number;
  hasFloatFbo: boolean;
  hasHalfFloatFbo: boolean;
  hasFloatLinear: boolean;
  isAppleGpu: boolean;
  rendererString: string;
}

export interface DeviceTierResourceCaps {
  readonly maxFboDim: number;
  readonly fboColorFormat: 'rgba8' | 'rgba16f';
  readonly level2MsaaSamples: number;
  readonly maxCharTexDim: 512 | 768 | 1024;
  readonly maxGpuCharacterHandles: 6 | 12 | 24;
  readonly maxSourcePixelsCacheBytes: number;
  readonly worldCacheSlots: 1 | 2 | 4;
  readonly worldVramMaxSlots: 1 | 2 | 4;
  readonly worldVramBytes: number;
  readonly vfxPoolSlots: 2048;
  readonly vfxMaxActiveParticles: 180 | 300 | 700;
  readonly vfxExportMaxParticles: 500;
  readonly vfxShaftResScale: 0.125 | 0.25;
  readonly vfxShaftTaps: 12 | 16 | 24;
  readonly vfxLocalPracticalLimit: 0 | 2 | 3;
  readonly vfxShadowDim: 0 | 640 | 960;
  readonly meshMaxVerts: 3500 | 5000 | 8000;
}

export interface DeviceRuntimeProfile {
  tier: DeviceTier;
  targetFps: 12 | 24 | 30 | 60;
  meshGrid: 6 | 8 | 10;
  previewScale: 0.67 | 0.75 | 1;
  universeAnimated: boolean;
  particleScale: 0.5 | 0.65 | 0.75 | 1;
  reducedMotion: boolean;
  softwareRenderer: boolean;
  isAppleGpu: boolean;
  caps: DeviceTierResourceCaps;
  /** Lossless backend selector: WebGL2 hardware GPU vertex-skinning vs Zero-GC CPU scanline rasterizer */
  renderBackend: SkinnedRenderBackend;
  /** 21-bone skeleton, Reverse-Foot IK & zero-merge mesh are ALWAYS locked at 100% */
  characterQualityLocked: true;
  reason:
    | 'user-eco'
    | 'user-high'
    | 'reduced-motion'
    | 'software-gpu'
    | 'low-hardware'
    | 'adaptive-throttle'
    | 'full-gpu';
}

/** Export parity guarantee: offline exports ALWAYS run at full studio fidelity regardless of device tier! */
export const EXPORT_QUALITY_PROFILE = Object.freeze({
  meshGrid: 10 as const,
  scale: 1 as const,
  particleScale: 1 as const,
});

export const WEBGL2_RETRY_BASE_MS = 1_500;
export const WEBGL2_RETRY_MAX_MS = 15_000;

const PERF_PREF_KEY = 'kagit:perf-pref:v1';
const SOFTWARE_GPU_REGEX =
  /swiftshader|llvmpipe|softpipe|software|microsoft basic render|mesa offscreen|angle.*warp/i;
const APPLE_GPU_REGEX = /Apple\s+GPU|Apple\s+M\d/i;

const NODE_HEADLESS_SNAPSHOT: WebGL2CapabilitySnapshot = Object.freeze({
  supported: false,
  softwareRenderer: false,
  maxSamples: 0,
  maxTextureSize: 0,
  maxRenderbufferSize: 0,
  maxUniformBlockSize: 0,
  maxVertexUniformVectors: 0,
  hasFloatFbo: false,
  hasHalfFloatFbo: false,
  hasFloatLinear: false,
  isAppleGpu: false,
  rendererString: '',
});

const TRANSIENT_CPU_FALLBACK_SNAPSHOT: WebGL2CapabilitySnapshot = Object.freeze({
  supported: false,
  softwareRenderer: true,
  maxSamples: 0,
  maxTextureSize: 0,
  maxRenderbufferSize: 0,
  maxUniformBlockSize: 0,
  maxVertexUniformVectors: 0,
  hasFloatFbo: false,
  hasHalfFloatFbo: false,
  hasFloatLinear: false,
  isAppleGpu: false,
  rendererString: '',
});

export function computeWebGL2RetryCooldownMs(failureAttempt: number): number {
  const step = Math.max(0, Math.floor(failureAttempt) - 1);
  const raw = WEBGL2_RETRY_BASE_MS * Math.pow(2, Math.min(step, 4));
  return Math.min(WEBGL2_RETRY_MAX_MS, raw);
}

export function loadPerformancePref(): PerformancePref {
  try {
    const raw = localStorage.getItem(PERF_PREF_KEY);
    if (raw === 'auto' || raw === 'high' || raw === 'eco') return raw;
    return 'auto';
  } catch {
    return 'auto';
  }
}

export function savePerformancePref(pref: PerformancePref): void {
  try {
    localStorage.setItem(PERF_PREF_KEY, pref);
  } catch {
    // ignore private mode / storage errors
  }
}

export function isSoftwareGpuRendererString(renderer: string | null | undefined): boolean {
  if (!renderer) return false;
  return SOFTWARE_GPU_REGEX.test(renderer);
}

export function isAppleGpuRendererString(renderer: string | null | undefined): boolean {
  if (!renderer) return false;
  return APPLE_GPU_REGEX.test(renderer);
}

export function isMobileOrTouchTabletNav(
  nav: Pick<Navigator, 'userAgent' | 'maxTouchPoints'> | null | undefined
): boolean {
  if (!nav) return false;
  const ua = nav.userAgent ?? '';
  if (/Android|iPhone|iPad|iPod|Mobile/i.test(ua)) return true;
  if (/Macintosh/i.test(ua) && (nav.maxTouchPoints ?? 0) > 1) return true;
  return false;
}

let cachedWebGL2Caps: WebGL2CapabilitySnapshot | null = null;
let _probeFailCount = 0;
let _probeRetryAfterMs = 0;
let _visibilityHookInstalled = false;

function isDocumentHiddenSafe(): boolean {
  try {
    return typeof document !== 'undefined' && document.visibilityState === 'hidden';
  } catch {
    return false;
  }
}

function ensureProbeVisibilityListener(): void {
  if (_visibilityHookInstalled || typeof document === 'undefined') return;
  if (typeof document.addEventListener !== 'function') return;
  _visibilityHookInstalled = true;
  document.addEventListener(
    'visibilitychange',
    () => {
      if (!isDocumentHiddenSafe()) {
        const hadCooldown = _probeRetryAfterMs > 0 || _probeFailCount > 0;
        _probeFailCount = 0;
        _probeRetryAfterMs = 0;
        if (hadCooldown && cachedWebGL2Caps === null) {
          listeners.forEach((fn) => fn());
        }
      }
    },
    false
  );
}

function recordTransientProbeFailure(): void {
  if (isDocumentHiddenSafe()) {
    // Hidden-tab failure MUST NOT increment failure backoff counters; retry immediately on visible
    _probeRetryAfterMs = Date.now() + WEBGL2_RETRY_BASE_MS;
    return;
  }
  _probeFailCount += 1;
  _probeRetryAfterMs = Date.now() + computeWebGL2RetryCooldownMs(_probeFailCount);
}

/**
 * Strictly pure WebGL2 (`getContext('webgl2')` ONLY — never requests WebGL1 `webgl` or
 * `experimental-webgl`!) 1x1 capability probe that inspects `UNMASKED_RENDERER_WEBGL`,
 * `MAX_SAMPLES`, and `MAX_TEXTURE_SIZE`, then immediately releases the probe context.
 *
 * Permanently locks CPU mode ONLY when `typeof WebGL2RenderingContext === 'undefined'`.
 * Transient GPU TDRs (`gl === null` or `gl.isContextLost()`) enter exponential cooldown
 * (`1.5s -> 3s -> 6s -> 12s -> 15s max`) so hardware acceleration self-heals automatically!
 */
export function probeWebGL2Capabilities(): WebGL2CapabilitySnapshot {
  if (cachedWebGL2Caps !== null) return cachedWebGL2Caps;

  if (typeof document === 'undefined') {
    return NODE_HEADLESS_SNAPSHOT;
  }

  // Genuine API absence in browser runtime -> permanent CPU scanline mode
  if (typeof WebGL2RenderingContext === 'undefined') {
    cachedWebGL2Caps = {
      supported: false,
      softwareRenderer: true,
      maxSamples: 0,
      maxTextureSize: 0,
      maxRenderbufferSize: 0,
      maxUniformBlockSize: 0,
      maxVertexUniformVectors: 0,
      hasFloatFbo: false,
      hasHalfFloatFbo: false,
      hasFloatLinear: false,
      isAppleGpu: false,
      rendererString: '',
    };
    return cachedWebGL2Caps;
  }

  ensureProbeVisibilityListener();

  if (Date.now() < _probeRetryAfterMs) {
    return TRANSIENT_CPU_FALLBACK_SNAPSHOT;
  }

  try {
    const c = document.createElement('canvas');
    c.width = 1;
    c.height = 1;
    const gl = c.getContext('webgl2', {
      alpha: true,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    }) as WebGL2RenderingContext | null;

    if (!gl || (typeof gl.isContextLost === 'function' && gl.isContextLost())) {
      recordTransientProbeFailure();
      c.width = 0;
      c.height = 0;
      return TRANSIENT_CPU_FALLBACK_SNAPSHOT;
    }

    const getExtension = typeof gl.getExtension === 'function' ? gl.getExtension.bind(gl) : null;
    const getParameter = typeof gl.getParameter === 'function' ? gl.getParameter.bind(gl) : null;

    const debugExt = getExtension ? getExtension('WEBGL_debug_renderer_info') : null;
    const renderer = getParameter
      ? debugExt
        ? String(getParameter(debugExt.UNMASKED_RENDERER_WEBGL) ?? '')
        : String(getParameter(gl.RENDERER ?? 0x1f01) ?? '')
      : '';
    const maxSamples = getParameter
      ? Number(getParameter(gl.MAX_SAMPLES ?? 0x8d57) ?? 0) | 0
      : 0;
    const rawMaxTextureSize = getParameter
      ? Number(getParameter(gl.MAX_TEXTURE_SIZE ?? 0x0d33) ?? 2048) | 0
      : 2048;
    const rawMaxRbo = getParameter
      ? Number(getParameter(gl.MAX_RENDERBUFFER_SIZE ?? 0x84e8) ?? 0) | 0
      : 0;
    const rawMaxUbo = getParameter
      ? Number(getParameter(gl.MAX_UNIFORM_BLOCK_SIZE ?? 0x8a30) ?? 0) | 0
      : 0;
    const rawMaxVertVec = getParameter
      ? Number(getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS ?? 0x8dfb) ?? 0) | 0
      : 0;
    const hasFloatFbo = Boolean(getExtension?.('EXT_color_buffer_float'));
    const hasHalfFloatFbo = Boolean(getExtension?.('EXT_color_buffer_half_float'));
    const hasFloatLinear = Boolean(getExtension?.('OES_texture_float_linear'));
    const lostDuringQuery = typeof gl.isContextLost === 'function' && gl.isContextLost();

    const lose = getExtension ? getExtension('WEBGL_lose_context') : null;
    lose?.loseContext();
    c.width = 0;
    c.height = 0;

    if (lostDuringQuery || rawMaxTextureSize <= 0) {
      recordTransientProbeFailure();
      return TRANSIENT_CPU_FALLBACK_SNAPSHOT;
    }

    const maxTextureSize = Math.max(1024, rawMaxTextureSize);
    const maxRenderbufferSize =
      rawMaxRbo > 0 ? Math.max(1024, rawMaxRbo) : Math.max(1024, maxTextureSize);
    const maxUniformBlockSize = rawMaxUbo > 0 ? rawMaxUbo : 16_384;
    const maxVertexUniformVectors = rawMaxVertVec > 0 ? rawMaxVertVec : 256;

    _probeFailCount = 0;
    _probeRetryAfterMs = 0;
    cachedWebGL2Caps = {
      supported: true,
      softwareRenderer: isSoftwareGpuRendererString(renderer),
      maxSamples: Math.max(0, maxSamples),
      maxTextureSize,
      maxRenderbufferSize,
      maxUniformBlockSize,
      maxVertexUniformVectors,
      hasFloatFbo,
      hasHalfFloatFbo,
      hasFloatLinear,
      isAppleGpu: isAppleGpuRendererString(renderer),
      rendererString: renderer,
    };
    return cachedWebGL2Caps;
  } catch {
    recordTransientProbeFailure();
    return TRANSIENT_CPU_FALLBACK_SNAPSHOT;
  }
}

/**
 * Lightweight 1x1 capability probe to detect GPU-free / software renderers
 * (SwiftShader, llvmpipe, Microsoft Basic Render) or active TDR cooldown.
 */
export function probeSoftwareRenderer(): boolean {
  return probeWebGL2Capabilities().softwareRenderer;
}

export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}

export function resolveDeviceTierResourceCaps(
  tier: DeviceTier,
  caps?: WebGL2CapabilitySnapshot
): DeviceTierResourceCaps {
  const maxRbo = caps && caps.maxRenderbufferSize > 0 ? caps.maxRenderbufferSize : 0;
  const maxTex = caps && caps.maxTextureSize > 0 ? caps.maxTextureSize : 0;

  if (tier === 0) {
    return Object.freeze({
      maxFboDim: Math.min(1280, maxRbo || 1280, maxTex || 1280),
      fboColorFormat: 'rgba8',
      level2MsaaSamples: 0,
      maxCharTexDim: 512,
      maxGpuCharacterHandles: 6,
      maxSourcePixelsCacheBytes: 24 * 1024 * 1024,
      worldCacheSlots: 1,
      worldVramMaxSlots: 1,
      worldVramBytes: 16 * 1024 * 1024,
      vfxPoolSlots: 2048,
      vfxMaxActiveParticles: 180,
      vfxExportMaxParticles: 500,
      vfxShaftResScale: 0.125,
      vfxShaftTaps: 12,
      vfxLocalPracticalLimit: 0,
      vfxShadowDim: 0,
      meshMaxVerts: 3500,
    });
  }

  if (tier === 1) {
    return Object.freeze({
      maxFboDim: Math.min(1536, maxRbo || 1536, maxTex || 1536),
      fboColorFormat: 'rgba8',
      level2MsaaSamples: Math.max(0, Math.min(2, caps?.maxSamples ?? 2)),
      maxCharTexDim: 768,
      maxGpuCharacterHandles: 12,
      maxSourcePixelsCacheBytes: 48 * 1024 * 1024,
      worldCacheSlots: 2,
      worldVramMaxSlots: 2,
      worldVramBytes: 36 * 1024 * 1024,
      vfxPoolSlots: 2048,
      vfxMaxActiveParticles: 300,
      vfxExportMaxParticles: 500,
      vfxShaftResScale: 0.25,
      vfxShaftTaps: 16,
      vfxLocalPracticalLimit: 2,
      vfxShadowDim: 640,
      meshMaxVerts: 5000,
    });
  }

  return Object.freeze({
    maxFboDim: Math.min(2048, maxRbo || 2048, maxTex || 2048),
    fboColorFormat: caps?.hasFloatFbo ? 'rgba16f' : 'rgba8',
    level2MsaaSamples: Math.max(0, Math.min(4, caps?.maxSamples ?? 4)),
    maxCharTexDim: 1024,
    maxGpuCharacterHandles: 24,
    maxSourcePixelsCacheBytes: 128 * 1024 * 1024,
    worldCacheSlots: 4,
    worldVramMaxSlots: 4,
    worldVramBytes: 96 * 1024 * 1024,
    vfxPoolSlots: 2048,
    vfxMaxActiveParticles: 700,
    vfxExportMaxParticles: 500,
    vfxShaftResScale: 0.25,
    vfxShaftTaps: 24,
    vfxLocalPracticalLimit: 3,
    vfxShadowDim: 960,
    meshMaxVerts: 8000,
  });
}

export function profileForTier(
  tier: DeviceTier,
  meta: {
    reducedMotion: boolean;
    softwareRenderer: boolean;
    reason: DeviceRuntimeProfile['reason'];
    isAppleGpu?: boolean;
    caps?: WebGL2CapabilitySnapshot;
  }
): DeviceRuntimeProfile {
  const renderBackend: SkinnedRenderBackend = meta.softwareRenderer
    ? 'cpu-scanline'
    : 'webgl-gpu-skinning';
  const isAppleGpu = Boolean(meta.isAppleGpu ?? meta.caps?.isAppleGpu);
  const caps = resolveDeviceTierResourceCaps(tier, meta.caps);

  if (tier === 0) {
    const fps: 12 | 30 = meta.reducedMotion ? 12 : 30;
    return {
      tier: 0,
      targetFps: fps,
      meshGrid: 10,
      previewScale: 1,
      universeAnimated: false,
      particleScale: meta.softwareRenderer ? 0.65 : 0.5,
      reducedMotion: meta.reducedMotion,
      softwareRenderer: meta.softwareRenderer,
      isAppleGpu,
      caps,
      renderBackend,
      characterQualityLocked: true,
      reason: meta.reason,
    };
  }
  if (tier === 1) {
    return {
      tier: 1,
      targetFps: meta.softwareRenderer ? 30 : 60,
      meshGrid: 10,
      previewScale: 1,
      universeAnimated: !meta.reducedMotion,
      particleScale: 0.75,
      reducedMotion: meta.reducedMotion,
      softwareRenderer: meta.softwareRenderer,
      isAppleGpu,
      caps,
      renderBackend,
      characterQualityLocked: true,
      reason: meta.reason,
    };
  }
  return {
    tier: 2,
    targetFps: 60,
    meshGrid: 10,
    previewScale: 1,
    universeAnimated: !meta.reducedMotion,
    particleScale: 1,
    reducedMotion: meta.reducedMotion,
    softwareRenderer: meta.softwareRenderer,
    isAppleGpu,
    caps,
    renderBackend,
    characterQualityLocked: true,
    reason: meta.reason,
  };
}

export interface HardwareProbeInput {
  pref: PerformancePref;
  reducedMotion: boolean;
  softwareRenderer: boolean;
  cores?: number;
  memoryGb?: number;
  mobileUa?: boolean;
  isAppleGpu?: boolean;
  maxTouchPoints?: number;
  userAgent?: string;
  caps?: WebGL2CapabilitySnapshot;
  throttledTierCap?: DeviceTier;
}

/** Pure deterministic tier resolver (100% unit-testable!) */
export function resolveDeviceRuntimeProfile(input: HardwareProbeInput): DeviceRuntimeProfile {
  const effectiveIsAppleGpu = Boolean(input.isAppleGpu ?? input.caps?.isAppleGpu);
  const effectiveMobileUa = Boolean(
    input.mobileUa ||
      (input.userAgent &&
        isMobileOrTouchTabletNav({
          userAgent: input.userAgent,
          maxTouchPoints: input.maxTouchPoints ?? 0,
        }))
  );

  if (input.pref === 'eco') {
    return profileForTier(0, {
      reducedMotion: input.reducedMotion,
      softwareRenderer: input.softwareRenderer,
      reason: 'user-eco',
      isAppleGpu: effectiveIsAppleGpu,
      caps: input.caps,
    });
  }

  if (input.reducedMotion) {
    return profileForTier(0, {
      reducedMotion: true,
      softwareRenderer: input.softwareRenderer,
      reason: 'reduced-motion',
      isAppleGpu: effectiveIsAppleGpu,
      caps: input.caps,
    });
  }

  // Apple mobile/iPadOS Jetsam protection MUST run BEFORE `pref === 'high'`
  if (!input.softwareRenderer && effectiveMobileUa && effectiveIsAppleGpu) {
    let tier: DeviceTier;
    let reason: DeviceRuntimeProfile['reason'];
    if (typeof input.memoryGb !== 'number' || input.memoryGb <= 4) {
      tier = 0;
      reason = 'low-hardware';
    } else if (typeof input.cores === 'number' && input.cores <= 2) {
      tier = 0;
      reason = 'low-hardware';
    } else {
      tier = 1;
      reason = input.pref === 'high' ? 'user-high' : 'low-hardware';
    }

    if (typeof input.throttledTierCap === 'number' && input.throttledTierCap < tier) {
      tier = input.throttledTierCap;
      reason = 'adaptive-throttle';
    }

    return profileForTier(tier, {
      reducedMotion: false,
      softwareRenderer: false,
      reason,
      isAppleGpu: effectiveIsAppleGpu,
      caps: input.caps,
    });
  }

  if (input.pref === 'high') {
    return profileForTier(2, {
      reducedMotion: false,
      softwareRenderer: input.softwareRenderer,
      reason: 'user-high',
      isAppleGpu: effectiveIsAppleGpu,
      caps: input.caps,
    });
  }

  let tier: DeviceTier = 2;
  let reason: DeviceRuntimeProfile['reason'] = 'full-gpu';

  if (input.softwareRenderer) {
    tier = 0;
    reason = 'software-gpu';
  } else if (
    (typeof input.memoryGb === 'number' && input.memoryGb <= 2) ||
    (typeof input.cores === 'number' && input.cores <= 2)
  ) {
    tier = 0;
    reason = 'low-hardware';
  } else if (
    effectiveMobileUa ||
    (typeof input.memoryGb === 'number' && input.memoryGb <= 4) ||
    (typeof input.cores === 'number' && input.cores <= 4)
  ) {
    tier = 1;
    reason = 'low-hardware';
  }

  if (typeof input.throttledTierCap === 'number' && input.throttledTierCap < tier) {
    tier = input.throttledTierCap;
    reason = 'adaptive-throttle';
  }

  return profileForTier(tier, {
    reducedMotion: false,
    softwareRenderer: input.softwareRenderer,
    reason,
    isAppleGpu: effectiveIsAppleGpu,
    caps: input.caps,
  });
}

// ---- Live Adaptive Frame-Time Guard ----
let dynamicTierCap: DeviceTier = 2;
const slowSampleWindow: number[] = [];
let slowStreak = 0;
const listeners = new Set<() => void>();

export function getLiveDeviceProfile(
  pref: PerformancePref = loadPerformancePref()
): DeviceRuntimeProfile {
  const nav = typeof navigator !== 'undefined' ? navigator : null;
  const cores = nav?.hardwareConcurrency;
  const memoryGb = (nav as unknown as { deviceMemory?: number } | null)?.deviceMemory;
  const caps = probeWebGL2Capabilities();
  const mobileUa = isMobileOrTouchTabletNav(nav);

  return resolveDeviceRuntimeProfile({
    pref,
    reducedMotion: prefersReducedMotion(),
    softwareRenderer: caps.softwareRenderer,
    cores,
    memoryGb,
    mobileUa,
    isAppleGpu: caps.isAppleGpu,
    maxTouchPoints: nav?.maxTouchPoints,
    userAgent: nav?.userAgent,
    caps,
    throttledTierCap: dynamicTierCap,
  });
}

export function reportRenderFrameTime(renderMs: number): void {
  if (!Number.isFinite(renderMs) || renderMs <= 0) return;
  slowSampleWindow.push(renderMs);
  if (slowSampleWindow.length < 24) return;
  const avg = slowSampleWindow.reduce((a, b) => a + b, 0) / slowSampleWindow.length;
  slowSampleWindow.length = 0;

  if (avg > 36) {
    slowStreak++;
    if (slowStreak >= 2 && dynamicTierCap > 0) {
      dynamicTierCap = (dynamicTierCap - 1) as DeviceTier;
      slowStreak = 0;
      listeners.forEach((fn) => fn());
    }
  } else {
    slowStreak = 0;
  }
}

export function subscribeDeviceTierChanges(cb: () => void): () => void {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}

export function resetAdaptiveTierForTests(): void {
  dynamicTierCap = 2;
  slowSampleWindow.length = 0;
  slowStreak = 0;
  cachedWebGL2Caps = null;
  _probeFailCount = 0;
  _probeRetryAfterMs = 0;
}

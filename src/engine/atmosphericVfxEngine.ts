import type { WeatherKind, WorldTimeOfDay } from '../types/film';
import type { DeviceTier } from './deviceTierEngine';

/**
 * KÂĞIT 2.5D Atmospheric VFX Engine (Pure Cycle-Free Leaf Module)
 * ----------------------------------------------------------------
 * - Strict device-tier particle caps: Tier 0 = 180, Tier 1 = 300, Tier 2 = 700.
 * - Zero-GC Structure-of-Arrays (`ParticlePoolSoA`) backed strictly by pre-allocated
 *   `Float32Array` & `Uint8Array` typed buffers.
 * - 100% scrub-deterministic evaluation for any `(timeSec, weather, tier, seed)`.
 * - Umbrella / roof rain deflection capsules reducing shadow-zone rain density to `<= 0.15x`.
 * - Compact 8-float GPU instancing packer (`packParticlePoolForGpu`) with zero NaN/Inf.
 * - Browser & headless-mock-safe Canvas2D renderer (`renderAtmosphericVfxCanvas2D`).
 */

// ============================================================================
// 1. STRICT DEVICE-TIER PARTICLE CAPS & KIND CONSTANTS
// ============================================================================

export const VFX_PARTICLE_CAP_TIER_0 = 180;
export const VFX_PARTICLE_CAP_TIER_1 = 300;
export const VFX_PARTICLE_CAP_TIER_2 = 700;

export const PARTICLE_KIND_NONE = 0;
export const PARTICLE_KIND_RAIN = 1;
export const PARTICLE_KIND_WIND_LEAF = 2;
export const PARTICLE_KIND_FIREFLY = 3;
export const PARTICLE_KIND_SNOW = 4;
export const PARTICLE_KIND_DUST_MOTE = 5;
export const PARTICLE_KIND_SPLASH_RING = 6;

export type ParticleKindCode = 0 | 1 | 2 | 3 | 4 | 5 | 6;

/** Compact GPU instancing stride: [x, y, z, vx, vy, size, alpha, kind] */
export const VFX_GPU_STRIDE_FLOATS = 8;

/** Maximum allowed rain pass-through ratio inside a deflection capsule shadow zone. */
export const MAX_RAIN_DEFLECTION_PASS_THROUGH = 0.15;

export function normalizeDeviceTier(tier: DeviceTier): DeviceTier {
  if (tier <= 0) return 0;
  if (tier === 1) return 1;
  return 2;
}

/**
 * Returns the strict active particle cap for the given hardware device tier:
 * Tier 0 -> `180`, Tier 1 -> `300`, Tier 2 -> `700`.
 */
export function getParticleCapForTier(tier: DeviceTier): number {
  const norm = normalizeDeviceTier(tier);
  if (norm === 0) return VFX_PARTICLE_CAP_TIER_0;
  if (norm === 1) return VFX_PARTICLE_CAP_TIER_1;
  return VFX_PARTICLE_CAP_TIER_2;
}

// ============================================================================
// 2. PUBLIC INTERFACES
// ============================================================================

export interface RainDeflectionCapsule {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  /** Optional rain leak ratio clamped strictly to `[0, 0.15]` (default `0`). */
  passThroughRatio?: number;
}

export interface AtmosphericVfxParams {
  timeSec: number;
  weather: WeatherKind;
  /** Weather intensity in `[0, 1]` (default `1`). */
  intensity?: number;
  /** Horizontal wind gust strength, typically `[-1, 1]` (default `0`). */
  windX?: number;
  /** Normalized stage horizon Y in `[0, 1]` (default `0.58`). */
  horizonY?: number;
  /** Deterministic seed integer (default `1337`). */
  seed?: number;
  /** Optional device tier cap override (never exceeds pool capacity). */
  tier?: DeviceTier;
  /** Include subtle ambient dust motes (default `true`). */
  ambientDust?: boolean;
  /** Time of day lighting for volumetric god-rays and mist (default `'day'`). */
  timeOfDay?: WorldTimeOfDay;
  /** Optional dramatic lightning flash timestamp in seconds. */
  lightningAtSec?: number | null;
  /** Optional umbrella/roof rain deflection capsules. */
  deflectionCapsules?: readonly RainDeflectionCapsule[];
}

export interface AtmosphericVfxFrameSummary {
  activeCount: number;
  capacity: number;
  deflectedCount: number;
  godRayIntensity: number;
  mistOpacity: number;
  lightningFlash: number;
  weatherKind: WeatherKind;
}

// ============================================================================
// 3. DETERMINISTIC MATH & HASH HELPERS (ZERO ALLOCATIONS)
// ============================================================================

const TWO_PI = Math.PI * 2;

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampRange(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function finiteOr(v: number | undefined, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function wrap01(v: number): number {
  const r = v - Math.floor(v);
  return r < 0 ? r + 1 : r >= 1 ? 0 : r;
}

/**
 * Pure 32-bit avalanche integer hash returning a deterministic float in `[0, 1)`.
 * Zero state, zero allocations, identical across all JS engines.
 */
function hash01(seed: number, index: number, salt: number): number {
  let h = (seed | 0) ^ Math.imul((index | 0) + 1, 0x9e3779b1) ^ Math.imul((salt | 0) + 1, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

/**
 * Allocation-free deflection probe returning an encoded integer:
 * `0` = no hit, `(capsuleIndex + 1) * 2` = shadow zone, `(capsuleIndex + 1) * 2 + 1` = canopy hit.
 */
function probeRainDeflectionCode(
  x: number,
  y: number,
  vx: number,
  vy: number,
  capsules: readonly RainDeflectionCapsule[] | undefined
): number {
  if (!capsules || capsules.length === 0) return 0;
  const n = capsules.length;
  const safeVy = vy > 0.05 ? vy : 0.8;
  for (let c = 0; c < n; c++) {
    const cap = capsules[c];
    const rx = cap.rx;
    const ry = cap.ry;
    if (!Number.isFinite(rx) || !Number.isFinite(ry) || rx <= 1e-5 || ry <= 1e-5) {
      continue;
    }
    const cx = finiteOr(cap.cx, 0.5);
    const cy = finiteOr(cap.cy, 0.5);
    const dx = x - cx;
    const dy = y - cy;
    const nx = dx / rx;
    const ny = dy / ry;

    if (nx * nx + ny * ny <= 1.0) {
      return ((c + 1) << 1) | 1;
    }

    if (dy > 0) {
      const slantX = (vx / safeVy) * dy;
      const shadowCenterX = cx + slantX;
      if (Math.abs(x - shadowCenterX) <= rx || Math.abs(x - cx) <= rx) {
        return (c + 1) << 1;
      }
    }
  }
  return 0;
}

// ============================================================================
// 4. ZERO-GC STRUCTURE-OF-ARRAYS PARTICLE POOL (`ParticlePoolSoA`)
// ============================================================================

export class ParticlePoolSoA {
  public x!: Float32Array;
  public y!: Float32Array;
  public z!: Float32Array;
  public vx!: Float32Array;
  public vy!: Float32Array;
  public size!: Float32Array;
  public alpha!: Float32Array;
  public life!: Float32Array;
  public maxLife!: Float32Array;
  public phase!: Float32Array;
  public rotRad!: Float32Array;
  public kind!: Uint8Array;
  public active!: Uint8Array;

  public capacity: number = 0;
  public activeCount: number = 0;
  public tier: DeviceTier = 2;
  public deflectedCount: number = 0;

  constructor(tier: DeviceTier = 2, explicitCap?: number) {
    const normTier = normalizeDeviceTier(tier);
    const tierCap = getParticleCapForTier(normTier);
    const requestedCap =
      typeof explicitCap === 'number' && Number.isFinite(explicitCap)
        ? Math.floor(explicitCap)
        : tierCap;
    const finalCap = Math.max(1, Math.min(VFX_PARTICLE_CAP_TIER_2, tierCap, requestedCap));
    this.tier = normTier;
    this._allocateBuffers(finalCap);
  }

  private _allocateBuffers(cap: number): void {
    const safeCap = Math.max(1, Math.min(VFX_PARTICLE_CAP_TIER_2, cap | 0));
    this.capacity = safeCap;
    this.activeCount = 0;
    this.deflectedCount = 0;

    this.x = new Float32Array(safeCap);
    this.y = new Float32Array(safeCap);
    this.z = new Float32Array(safeCap);
    this.vx = new Float32Array(safeCap);
    this.vy = new Float32Array(safeCap);
    this.size = new Float32Array(safeCap);
    this.alpha = new Float32Array(safeCap);
    this.life = new Float32Array(safeCap);
    this.maxLife = new Float32Array(safeCap);
    this.phase = new Float32Array(safeCap);
    this.rotRad = new Float32Array(safeCap);
    this.kind = new Uint8Array(safeCap);
    this.active = new Uint8Array(safeCap);
  }

  /**
   * Resizes the pool cleanly to match the strict device-tier cap (`180` / `300` / `700`).
   * Shrinks or rebuilds backing typed arrays when capacity changes.
   */
  public resizeForTier(tier: DeviceTier): void {
    const normTier = normalizeDeviceTier(tier);
    const newCap = getParticleCapForTier(normTier);
    this.tier = normTier;
    if (newCap !== this.capacity) {
      this._allocateBuffers(newCap);
    } else if (this.activeCount > newCap) {
      this.activeCount = newCap;
    }
  }

  /**
   * Zeroes all particle slots in place with zero heap allocations.
   */
  public clear(): void {
    this.x.fill(0);
    this.y.fill(0);
    this.z.fill(0);
    this.vx.fill(0);
    this.vy.fill(0);
    this.size.fill(0);
    this.alpha.fill(0);
    this.life.fill(0);
    this.maxLife.fill(0);
    this.phase.fill(0);
    this.rotRad.fill(0);
    this.kind.fill(0);
    this.active.fill(0);
    this.activeCount = 0;
    this.deflectedCount = 0;
  }

  /**
   * Deterministically evaluates all SoA particle buffers at `params.timeSec` with zero
   * per-particle or buffer allocations. Pass an optional `outSummary` object to achieve
   * strictly 0 bytes of heap allocation per frame.
   */
  public evaluateAtTime(
    params: AtmosphericVfxParams,
    outSummary?: AtmosphericVfxFrameSummary
  ): AtmosphericVfxFrameSummary {
    const tSec = finiteOr(params.timeSec, 0);
    const weather: WeatherKind = params.weather ?? 'none';
    const intensity = clamp01(finiteOr(params.intensity, 1));
    const windX = clampRange(finiteOr(params.windX, 0), -2, 2);
    const horizonY = clampRange(finiteOr(params.horizonY, 0.58), 0.15, 0.92);
    const seed = finiteOr(params.seed, 1337) | 0;
    const ambientDust = params.ambientDust !== false;
    const timeOfDay: WorldTimeOfDay = params.timeOfDay ?? 'day';
    const capsules = params.deflectionCapsules;

    const effectiveTier = params.tier !== undefined ? normalizeDeviceTier(params.tier) : this.tier;
    const tierCap = getParticleCapForTier(effectiveTier);
    const maxSlots = Math.min(this.capacity, tierCap);

    // Determine target particle counts per weather kind
    let weatherBudget = 0;
    let splashBudget = 0;
    let dustBudget = 0;

    if (intensity > 0.001) {
      switch (weather) {
        case 'rain': {
          const total = Math.min(maxSlots, Math.round(maxSlots * (0.35 + 0.65 * intensity)));
          dustBudget = ambientDust ? Math.floor(total * 0.1) : 0;
          splashBudget = Math.floor(total * 0.16);
          weatherBudget = Math.max(0, total - splashBudget - dustBudget);
          break;
        }
        case 'wind-leaves': {
          const total = Math.min(maxSlots, Math.round(maxSlots * (0.28 + 0.52 * intensity)));
          dustBudget = ambientDust ? Math.floor(total * 0.2) : 0;
          weatherBudget = Math.max(0, total - dustBudget);
          break;
        }
        case 'fireflies': {
          const total = Math.min(maxSlots, Math.round(maxSlots * (0.25 + 0.45 * intensity)));
          dustBudget = ambientDust ? Math.floor(total * 0.22) : 0;
          weatherBudget = Math.max(0, total - dustBudget);
          break;
        }
        case 'snow': {
          const total = Math.min(maxSlots, Math.round(maxSlots * (0.35 + 0.6 * intensity)));
          dustBudget = ambientDust ? Math.floor(total * 0.12) : 0;
          weatherBudget = Math.max(0, total - dustBudget);
          break;
        }
        case 'none':
        default: {
          dustBudget = ambientDust ? Math.min(maxSlots, Math.round(maxSlots * 0.14 * intensity)) : 0;
          weatherBudget = 0;
          break;
        }
      }
    }

    const xArr = this.x;
    const yArr = this.y;
    const zArr = this.z;
    const vxArr = this.vx;
    const vyArr = this.vy;
    const sizeArr = this.size;
    const alphaArr = this.alpha;
    const lifeArr = this.life;
    const maxLifeArr = this.maxLife;
    const phaseArr = this.phase;
    const rotArr = this.rotRad;
    const kindArr = this.kind;
    const activeArr = this.active;

    let writeIdx = 0;
    let deflected = 0;

    // 1. Primary Weather Particles
    if (weather === 'rain') {
      const baseWindVx = windX * 0.42;
      for (let i = 0; i < weatherBudget && writeIdx < maxSlots; i++) {
        const z = hash01(seed, i, 11);
        const depthScale = 0.45 + 0.55 * z;
        const vy = (0.95 + 0.65 * hash01(seed, i, 13)) * depthScale;
        const vx = baseWindVx * depthScale + (hash01(seed, i, 17) - 0.5) * 0.04;
        const maxLife = 0.65 + 0.55 * hash01(seed, i, 19);
        const phase = hash01(seed, i, 23);

        const cycleTime = tSec + phase * maxLife * 3.7;
        const life = wrap01(cycleTime / maxLife) * maxLife;
        const x0 = hash01(seed, i, 29);
        const y0 = hash01(seed, i, 31);

        let px = wrap01(x0 + vx * tSec);
        let py = wrap01(y0 + vy * tSec);
        let pVx = vx;
        let pVy = vy;
        let pAlpha = (0.28 + 0.52 * z) * (0.5 + 0.5 * intensity);
        let pSize = 0.008 + 0.014 * z;
        const pKind: ParticleKindCode = PARTICLE_KIND_RAIN;

        const defCode = probeRainDeflectionCode(px, py, pVx, pVy, capsules);
        if (defCode !== 0 && capsules) {
          const capIdx = (defCode >> 1) - 1;
          const isCanopyHit = (defCode & 1) === 1;
          const cap = capsules[capIdx];
          const maxPass = clampRange(
            finiteOr(cap.passThroughRatio, 0),
            0,
            MAX_RAIN_DEFLECTION_PASS_THROUGH
          );
          const passRoll = hash01(seed, i, 911);

          if (passRoll >= maxPass) {
            deflected++;
            if (isCanopyHit) {
              // Deflect raindrop outward off the canopy rim so it never penetrates
              const cx = finiteOr(cap.cx, 0.5);
              const cy = finiteOr(cap.cy, 0.5);
              const rx = cap.rx;
              const ry = cap.ry;
              const side = px >= cx ? 1 : -1;
              const rimJitter = 0.008 + 0.028 * hash01(seed, i, 919);
              px = cx + side * (rx + rimJitter);
              py = clamp01(cy - ry * 0.15 + 0.35 * ry * hash01(seed, i, 929));
              if (px < 0 || px > 1) {
                continue;
              }
              pVx = side * (0.22 + 0.18 * hash01(seed, i, 937));
              pVy = 0.32 + 0.25 * depthScale;
              pAlpha *= 0.85;
              pSize *= 0.85;
            } else {
              // Sheltered shadow zone beneath umbrella/roof: suppress droplet
              continue;
            }
          }
        }

        xArr[writeIdx] = px;
        yArr[writeIdx] = py;
        zArr[writeIdx] = z;
        vxArr[writeIdx] = pVx;
        vyArr[writeIdx] = pVy;
        sizeArr[writeIdx] = pSize;
        alphaArr[writeIdx] = clamp01(pAlpha);
        lifeArr[writeIdx] = life;
        maxLifeArr[writeIdx] = maxLife;
        phaseArr[writeIdx] = phase;
        rotArr[writeIdx] = Math.atan2(pVy, pVx);
        kindArr[writeIdx] = pKind;
        activeArr[writeIdx] = 1;
        writeIdx++;
      }

      // Ground splash rings for rain (suppressed under deflection capsule shadows)
      for (let i = 0; i < splashBudget && writeIdx < maxSlots; i++) {
        const idxSeed = i + 2000;
        const z = hash01(seed, idxSeed, 41);
        const maxLife = 0.28 + 0.32 * hash01(seed, idxSeed, 43);
        const phase = hash01(seed, idxSeed, 47);
        const cycle = Math.floor((tSec + phase * 4.0) / maxLife);
        const uLife = wrap01((tSec + phase * 4.0) / maxLife);
        const px = hash01(seed, idxSeed + cycle * 31, 53);
        const py = horizonY + (0.98 - horizonY) * (0.08 + 0.92 * hash01(seed, idxSeed + cycle * 37, 59));

        const defCode = probeRainDeflectionCode(px, py, baseWindVx, 1.0, capsules);
        if (defCode !== 0 && capsules) {
          const capIdx = (defCode >> 1) - 1;
          const cap = capsules[capIdx];
          const maxPass = clampRange(
            finiteOr(cap.passThroughRatio, 0),
            0,
            MAX_RAIN_DEFLECTION_PASS_THROUGH
          );
          if (hash01(seed, idxSeed, 941) >= maxPass) {
            deflected++;
            continue;
          }
        }

        xArr[writeIdx] = px;
        yArr[writeIdx] = py;
        zArr[writeIdx] = z;
        vxArr[writeIdx] = 0;
        vyArr[writeIdx] = 0;
        sizeArr[writeIdx] = (0.005 + 0.016 * uLife) * (0.55 + 0.45 * z);
        alphaArr[writeIdx] = clamp01((1 - uLife) * 0.55 * intensity * (0.45 + 0.55 * z));
        lifeArr[writeIdx] = uLife * maxLife;
        maxLifeArr[writeIdx] = maxLife;
        phaseArr[writeIdx] = phase;
        rotArr[writeIdx] = 0;
        kindArr[writeIdx] = PARTICLE_KIND_SPLASH_RING;
        activeArr[writeIdx] = 1;
        writeIdx++;
      }
    } else if (weather === 'wind-leaves') {
      const effWind = Math.abs(windX) < 0.08 ? (windX >= 0 ? 0.35 : -0.35) : windX;
      for (let i = 0; i < weatherBudget && writeIdx < maxSlots; i++) {
        const z = hash01(seed, i, 61);
        const depthScale = 0.5 + 0.5 * z;
        const phase = hash01(seed, i, 67) * TWO_PI;
        const maxLife = 3.2 + 2.8 * hash01(seed, i, 71);
        const life = wrap01((tSec + phase) / maxLife) * maxLife;
        const baseVx = effWind * (0.28 + 0.24 * hash01(seed, i, 73)) * depthScale;
        const baseVy = (0.08 + 0.11 * hash01(seed, i, 79)) * depthScale;
        const flutterFreq = 1.8 + 2.2 * hash01(seed, i, 83);

        const x0 = hash01(seed, i, 89);
        const y0 = hash01(seed, i, 97);
        const swayX = 0.025 * Math.sin(tSec * flutterFreq + phase);
        const swayY = 0.032 * Math.cos(tSec * flutterFreq * 0.85 + phase * 1.3);

        const px = wrap01(x0 + baseVx * tSec + swayX);
        const py = wrap01(y0 + baseVy * tSec + swayY);
        const vx = baseVx + 0.025 * flutterFreq * Math.cos(tSec * flutterFreq + phase);
        const vy = baseVy - 0.032 * flutterFreq * 0.85 * Math.sin(tSec * flutterFreq * 0.85 + phase * 1.3);

        xArr[writeIdx] = px;
        yArr[writeIdx] = py;
        zArr[writeIdx] = z;
        vxArr[writeIdx] = vx;
        vyArr[writeIdx] = vy;
        sizeArr[writeIdx] = (0.008 + 0.01 * hash01(seed, i, 101)) * depthScale;
        alphaArr[writeIdx] = clamp01((0.55 + 0.4 * z) * (0.4 + 0.6 * intensity));
        lifeArr[writeIdx] = life;
        maxLifeArr[writeIdx] = maxLife;
        phaseArr[writeIdx] = phase;
        rotArr[writeIdx] = phase + tSec * (2.2 + 2.5 * hash01(seed, i, 103));
        kindArr[writeIdx] = PARTICLE_KIND_WIND_LEAF;
        activeArr[writeIdx] = 1;
        writeIdx++;
      }
    } else if (weather === 'fireflies') {
      for (let i = 0; i < weatherBudget && writeIdx < maxSlots; i++) {
        const z = hash01(seed, i, 107);
        const phase = hash01(seed, i, 109) * TWO_PI;
        const maxLife = 4.0 + 3.5 * hash01(seed, i, 113);
        const life = wrap01((tSec + phase) / maxLife) * maxLife;
        const freqX = 0.45 + 0.55 * hash01(seed, i, 127);
        const freqY = 0.65 + 0.65 * hash01(seed, i, 131);
        const ampX = 0.04 + 0.06 * hash01(seed, i, 137);
        const ampY = 0.03 + 0.05 * hash01(seed, i, 139);

        const cx = hash01(seed, i, 149);
        const cy = 0.18 + 0.76 * hash01(seed, i, 151);
        const px = wrap01(cx + ampX * Math.sin(tSec * freqX + phase) + windX * 0.03 * tSec);
        const py = clamp01(cy + ampY * Math.sin(tSec * freqY + phase * 1.7));
        const vx = ampX * freqX * Math.cos(tSec * freqX + phase) + windX * 0.03;
        const vy = ampY * freqY * Math.cos(tSec * freqY + phase * 1.7);

        const pulse = 0.25 + 0.75 * (0.5 + 0.5 * Math.sin(tSec * (1.8 + 1.6 * hash01(seed, i, 157)) + phase));

        xArr[writeIdx] = px;
        yArr[writeIdx] = py;
        zArr[writeIdx] = z;
        vxArr[writeIdx] = vx;
        vyArr[writeIdx] = vy;
        sizeArr[writeIdx] = (0.004 + 0.006 * z) * (0.75 + 0.35 * pulse);
        alphaArr[writeIdx] = clamp01(pulse * (0.45 + 0.55 * z) * intensity);
        lifeArr[writeIdx] = life;
        maxLifeArr[writeIdx] = maxLife;
        phaseArr[writeIdx] = phase;
        rotArr[writeIdx] = 0;
        kindArr[writeIdx] = PARTICLE_KIND_FIREFLY;
        activeArr[writeIdx] = 1;
        writeIdx++;
      }
    } else if (weather === 'snow') {
      for (let i = 0; i < weatherBudget && writeIdx < maxSlots; i++) {
        const z = hash01(seed, i, 163);
        const depthScale = 0.4 + 0.6 * z;
        const phase = hash01(seed, i, 167) * TWO_PI;
        const maxLife = 3.5 + 3.0 * hash01(seed, i, 173);
        const life = wrap01((tSec + phase) / maxLife) * maxLife;
        const driftVx = windX * 0.14 * depthScale;
        const fallVy = (0.1 + 0.12 * hash01(seed, i, 179)) * depthScale;
        const swayFreq = 1.1 + 1.4 * hash01(seed, i, 181);
        const swayAmp = 0.022 * depthScale;

        const x0 = hash01(seed, i, 191);
        const y0 = hash01(seed, i, 193);
        const px = wrap01(x0 + driftVx * tSec + swayAmp * Math.sin(tSec * swayFreq + phase));
        const py = wrap01(y0 + fallVy * tSec);
        const vx = driftVx + swayAmp * swayFreq * Math.cos(tSec * swayFreq + phase);

        xArr[writeIdx] = px;
        yArr[writeIdx] = py;
        zArr[writeIdx] = z;
        vxArr[writeIdx] = vx;
        vyArr[writeIdx] = fallVy;
        sizeArr[writeIdx] = (0.003 + 0.0065 * hash01(seed, i, 197)) * depthScale;
        alphaArr[writeIdx] = clamp01((0.45 + 0.5 * z) * (0.45 + 0.55 * intensity));
        lifeArr[writeIdx] = life;
        maxLifeArr[writeIdx] = maxLife;
        phaseArr[writeIdx] = phase;
        rotArr[writeIdx] = phase + tSec * 0.6;
        kindArr[writeIdx] = PARTICLE_KIND_SNOW;
        activeArr[writeIdx] = 1;
        writeIdx++;
      }
    }

    // 2. Ambient Dust Motes
    for (let i = 0; i < dustBudget && writeIdx < maxSlots; i++) {
      const idxSeed = i + 5000;
      const z = hash01(seed, idxSeed, 211);
      const phase = hash01(seed, idxSeed, 223) * TWO_PI;
      const maxLife = 5.0 + 4.0 * hash01(seed, idxSeed, 227);
      const life = wrap01((tSec + phase) / maxLife) * maxLife;

      const x0 = hash01(seed, idxSeed, 229);
      const y0 = hash01(seed, idxSeed, 233);
      const driftVx = windX * 0.035 + (hash01(seed, idxSeed, 239) - 0.5) * 0.018;
      const driftVy = (hash01(seed, idxSeed, 241) - 0.5) * 0.015;

      const px = wrap01(x0 + driftVx * tSec + 0.015 * Math.sin(tSec * 0.7 + phase));
      const py = wrap01(y0 + driftVy * tSec + 0.012 * Math.cos(tSec * 0.55 + phase));
      const shimmer = 0.55 + 0.45 * Math.sin(tSec * 1.1 + phase);

      xArr[writeIdx] = px;
      yArr[writeIdx] = py;
      zArr[writeIdx] = z;
      vxArr[writeIdx] = driftVx;
      vyArr[writeIdx] = driftVy;
      sizeArr[writeIdx] = 0.002 + 0.0035 * z;
      alphaArr[writeIdx] = clamp01(0.24 * shimmer * (0.4 + 0.6 * z) * (0.4 + 0.6 * intensity));
      lifeArr[writeIdx] = life;
      maxLifeArr[writeIdx] = maxLife;
      phaseArr[writeIdx] = phase;
      rotArr[writeIdx] = 0;
      kindArr[writeIdx] = PARTICLE_KIND_DUST_MOTE;
      activeArr[writeIdx] = 1;
      writeIdx++;
    }

    // 3. Clear remaining inactive tail slots deterministically for byte-identical scrubs
    for (let i = writeIdx; i < this.capacity; i++) {
      xArr[i] = 0;
      yArr[i] = 0;
      zArr[i] = 0;
      vxArr[i] = 0;
      vyArr[i] = 0;
      sizeArr[i] = 0;
      alphaArr[i] = 0;
      lifeArr[i] = 0;
      maxLifeArr[i] = 0;
      phaseArr[i] = 0;
      rotArr[i] = 0;
      kindArr[i] = PARTICLE_KIND_NONE;
      activeArr[i] = 0;
    }

    this.activeCount = writeIdx;
    this.deflectedCount = deflected;

    // 4. Compute Volumetric Atmosphere Metadata (God-Rays, Mist, Lightning)
    const breathe = 0.5 + 0.5 * Math.sin(tSec * 0.45 + (seed & 0xff) * 0.07);
    let baseGodRay = timeOfDay === 'sunset' ? 0.68 : timeOfDay === 'night' ? 0.22 : 0.52;
    if (weather === 'rain') baseGodRay *= 0.35;
    else if (weather === 'snow') baseGodRay *= 0.55;
    const godRayIntensity = clamp01(baseGodRay * (0.85 + 0.15 * breathe));

    let baseMist = timeOfDay === 'night' ? 0.26 : timeOfDay === 'sunset' ? 0.18 : 0.12;
    if (weather === 'rain') baseMist += 0.26 * intensity;
    else if (weather === 'snow') baseMist += 0.18 * intensity;
    else if (weather === 'fireflies') baseMist += 0.12 * intensity;
    const mistOpacity = clamp01(baseMist);

    let lightningFlash = 0;
    if (typeof params.lightningAtSec === 'number' && Number.isFinite(params.lightningAtSec)) {
      const dt = tSec - params.lightningAtSec;
      if (dt >= 0 && dt <= 0.48) {
        const primary = Math.exp(-dt * 22);
        const secondary = 0.58 * Math.exp(-Math.abs(dt - 0.17) * 28);
        lightningFlash = clamp01(Math.max(primary, secondary));
      }
    }

    if (outSummary) {
      outSummary.activeCount = writeIdx;
      outSummary.capacity = this.capacity;
      outSummary.deflectedCount = deflected;
      outSummary.godRayIntensity = godRayIntensity;
      outSummary.mistOpacity = mistOpacity;
      outSummary.lightningFlash = lightningFlash;
      outSummary.weatherKind = weather;
      return outSummary;
    }

    return {
      activeCount: writeIdx,
      capacity: this.capacity,
      deflectedCount: deflected,
      godRayIntensity,
      mistOpacity,
      lightningFlash,
      weatherKind: weather,
    };
  }

  /**
   * Advances active particles incrementally by `dtSec` in-place with strictly zero
   * heap allocations. Returns the updated `activeCount`.
   */
  public step(
    dtSec: number,
    windX = 0,
    gravity = 0.45,
    deflectionCapsules?: readonly RainDeflectionCapsule[]
  ): number {
    const dt = Number.isFinite(dtSec) ? clampRange(dtSec, 0, 0.25) : 0;
    if (dt <= 0) return this.activeCount;

    const safeWind = clampRange(finiteOr(windX, 0), -2, 2);
    const safeGravity = clampRange(finiteOr(gravity, 0.45), -2, 4);

    const cap = this.capacity;
    const xArr = this.x;
    const yArr = this.y;
    const zArr = this.z;
    const vxArr = this.vx;
    const vyArr = this.vy;
    const lifeArr = this.life;
    const maxLifeArr = this.maxLife;
    const phaseArr = this.phase;
    const rotArr = this.rotRad;
    const kindArr = this.kind;
    const activeArr = this.active;

    let activeCount = 0;
    let deflected = 0;

    for (let i = 0; i < cap; i++) {
      if (activeArr[i] === 0) continue;

      const k = kindArr[i];
      const depthScale = 0.45 + 0.55 * zArr[i];
      let life = lifeArr[i] + dt;
      const maxLife = maxLifeArr[i] > 0.05 ? maxLifeArr[i] : 1.0;
      if (life >= maxLife) {
        life = life - Math.floor(life / maxLife) * maxLife;
      }
      lifeArr[i] = life;

      if (k === PARTICLE_KIND_SPLASH_RING) {
        activeCount++;
        continue;
      }

      let vx = vxArr[i];
      let vy = vyArr[i];

      if (k === PARTICLE_KIND_RAIN) {
        vx = safeWind * 0.42 * depthScale;
        vy = Math.max(0.45, vy + safeGravity * 0.15 * dt);
      } else if (k === PARTICLE_KIND_WIND_LEAF) {
        rotArr[i] += dt * (2.4 + depthScale);
        vx += (safeWind * 0.25 * depthScale - vx) * Math.min(1, dt * 1.5);
      } else if (k === PARTICLE_KIND_SNOW) {
        rotArr[i] += dt * 0.5;
        vx = safeWind * 0.14 * depthScale + 0.03 * Math.sin(life * 2.2 + phaseArr[i]);
      } else if (k === PARTICLE_KIND_FIREFLY) {
        vx = 0.04 * Math.cos(life * 1.4 + phaseArr[i]);
        vy = 0.03 * Math.sin(life * 1.8 + phaseArr[i]);
      }

      let nx = wrap01(xArr[i] + vx * dt);
      let ny = wrap01(yArr[i] + vy * dt);

      if (k === PARTICLE_KIND_RAIN && deflectionCapsules && deflectionCapsules.length > 0) {
        const defCode = probeRainDeflectionCode(nx, ny, vx, vy, deflectionCapsules);
        if (defCode !== 0) {
          const capIdx = (defCode >> 1) - 1;
          const capObj = deflectionCapsules[capIdx];
          const side = nx >= finiteOr(capObj.cx, 0.5) ? 1 : -1;
          nx = wrap01(finiteOr(capObj.cx, 0.5) + side * (capObj.rx + 0.015));
          vx = side * 0.25;
          deflected++;
        }
      }

      xArr[i] = nx;
      yArr[i] = ny;
      vxArr[i] = vx;
      vyArr[i] = vy;
      activeCount++;
    }

    this.activeCount = activeCount;
    this.deflectedCount = deflected;
    return activeCount;
  }
}

// ============================================================================
// 5. DETERMINISTIC EVALUATION, GPU PACKING & CANVAS2D RENDERER
// ============================================================================

/**
 * Evaluates atmospheric VFX deterministically at `params.timeSec` into `pool`.
 * Identical `(timeSec, weather, tier, seed)` inputs always yield byte-identical SoA buffers.
 */
export function evaluateAtmosphericVfxAtTime(
  pool: ParticlePoolSoA,
  params: AtmosphericVfxParams,
  outSummary?: AtmosphericVfxFrameSummary
): AtmosphericVfxFrameSummary {
  return pool.evaluateAtTime(params, outSummary);
}

/**
 * Packs active particles from `pool` into a compact 8-float stride buffer:
 * `[x, y, z, vx, vy, size, alpha, kind]` for GPU instancing, sanitizing any non-finite
 * values to `0` (strictly zero NaN / Inf).
 */
export function packParticlePoolForGpu(
  pool: ParticlePoolSoA,
  out?: Float32Array
): Float32Array {
  const cap = pool.capacity;
  const activeArr = pool.active;

  let activeTotal = 0;
  for (let i = 0; i < cap; i++) {
    if (activeArr[i] !== 0) activeTotal++;
  }

  const neededFloats = activeTotal * VFX_GPU_STRIDE_FLOATS;
  const target =
    out && out.length >= neededFloats ? out : new Float32Array(neededFloats);

  const xArr = pool.x;
  const yArr = pool.y;
  const zArr = pool.z;
  const vxArr = pool.vx;
  const vyArr = pool.vy;
  const sizeArr = pool.size;
  const alphaArr = pool.alpha;
  const kindArr = pool.kind;

  let offset = 0;
  for (let i = 0; i < cap; i++) {
    if (activeArr[i] === 0) continue;
    const x = xArr[i];
    const y = yArr[i];
    const z = zArr[i];
    const vx = vxArr[i];
    const vy = vyArr[i];
    const sz = sizeArr[i];
    const al = alphaArr[i];
    const kd = kindArr[i];

    target[offset] = Number.isFinite(x) ? x : 0;
    target[offset + 1] = Number.isFinite(y) ? y : 0;
    target[offset + 2] = Number.isFinite(z) ? z : 0;
    target[offset + 3] = Number.isFinite(vx) ? vx : 0;
    target[offset + 4] = Number.isFinite(vy) ? vy : 0;
    target[offset + 5] = Number.isFinite(sz) ? sz : 0;
    target[offset + 6] = Number.isFinite(al) ? al : 0;
    target[offset + 7] = Number.isFinite(kd) ? kd : 0;
    offset += VFX_GPU_STRIDE_FLOATS;
  }

  return target.length === offset ? target : target.subarray(0, offset);
}

/**
 * Renders volumetric god-rays, atmospheric mist, all active SoA particles, and lightning
 * flash onto a Canvas2D context. Safe in both real browser and minimal mock Canvas2D contexts.
 */
export function renderAtmosphericVfxCanvas2D(
  ctx: CanvasRenderingContext2D,
  pool: ParticlePoolSoA,
  summary: AtmosphericVfxFrameSummary,
  width: number,
  height: number,
  timeOfDay: WorldTimeOfDay = 'day'
): void {
  if (!ctx || !Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return;
  }

  const canSave = typeof ctx.save === 'function' && typeof ctx.restore === 'function';
  const canLinearGrad = typeof ctx.createLinearGradient === 'function';
  const canEllipse = typeof ctx.ellipse === 'function';
  const canArc = typeof ctx.arc === 'function';
  const canTranslate = typeof ctx.translate === 'function';
  const canRotate = typeof ctx.rotate === 'function';

  if (canSave) ctx.save();

  // 1. Volumetric God-Rays
  const godRay = clamp01(finiteOr(summary.godRayIntensity, 0));
  if (godRay > 0.015) {
    const rayRgb =
      timeOfDay === 'sunset'
        ? '255, 198, 128'
        : timeOfDay === 'night'
          ? '170, 205, 255'
          : '255, 248, 224';

    for (let r = 0; r < 3; r++) {
      const topX = width * (0.14 + r * 0.31);
      const beamTopW = width * (0.07 + r * 0.015);
      const beamBotW = width * (0.19 + r * 0.025);
      const slant = width * 0.16;
      const alpha = godRay * (0.11 - r * 0.018);

      if (canLinearGrad) {
        const grad = ctx.createLinearGradient(topX, 0, topX + slant, height * 0.85);
        grad.addColorStop(0, `rgba(${rayRgb}, ${alpha.toFixed(3)})`);
        grad.addColorStop(1, `rgba(${rayRgb}, 0)`);
        ctx.fillStyle = grad;
      } else {
        ctx.fillStyle = `rgba(${rayRgb}, ${(alpha * 0.5).toFixed(3)})`;
      }

      ctx.beginPath();
      ctx.moveTo(topX, 0);
      ctx.lineTo(topX + beamTopW, 0);
      ctx.lineTo(topX + beamBotW + slant, height * 0.88);
      ctx.lineTo(topX + slant - beamTopW * 0.35, height * 0.88);
      ctx.closePath();
      ctx.fill();
    }
  }

  // 2. Atmospheric Horizon Mist
  const mist = clamp01(finiteOr(summary.mistOpacity, 0));
  if (mist > 0.01) {
    const mistRgb =
      timeOfDay === 'sunset'
        ? '242, 184, 152'
        : timeOfDay === 'night'
          ? '96, 124, 168'
          : '226, 236, 246';
    const mistTop = height * 0.42;
    const mistHeight = height - mistTop;

    if (canLinearGrad) {
      const grad = ctx.createLinearGradient(0, mistTop, 0, height);
      grad.addColorStop(0, `rgba(${mistRgb}, 0)`);
      grad.addColorStop(0.55, `rgba(${mistRgb}, ${(mist * 0.45).toFixed(3)})`);
      grad.addColorStop(1, `rgba(${mistRgb}, ${(mist * 0.25).toFixed(3)})`);
      ctx.fillStyle = grad;
    } else {
      ctx.fillStyle = `rgba(${mistRgb}, ${(mist * 0.28).toFixed(3)})`;
    }
    ctx.fillRect(0, mistTop, width, mistHeight);
  }

  // 3. Active SoA Particles
  const cap = pool.capacity;
  const minDim = Math.min(width, height);
  const xArr = pool.x;
  const yArr = pool.y;
  const vxArr = pool.vx;
  const vyArr = pool.vy;
  const sizeArr = pool.size;
  const alphaArr = pool.alpha;
  const rotArr = pool.rotRad;
  const kindArr = pool.kind;
  const activeArr = pool.active;

  for (let i = 0; i < cap; i++) {
    if (activeArr[i] === 0) continue;
    const a = alphaArr[i];
    if (!Number.isFinite(a) || a <= 0.002) continue;

    const px = xArr[i] * width;
    const py = yArr[i] * height;
    const r = Math.max(0.8, sizeArr[i] * minDim);
    const k = kindArr[i];

    if (k === PARTICLE_KIND_RAIN) {
      const dx = vxArr[i] * r * 1.45;
      const dy = Math.max(r * 1.8, vyArr[i] * r * 1.85);
      ctx.strokeStyle =
        timeOfDay === 'night'
          ? `rgba(182, 212, 245, ${a.toFixed(3)})`
          : `rgba(216, 232, 248, ${a.toFixed(3)})`;
      ctx.lineWidth = Math.max(0.75, r * 0.14);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + dx, py + dy);
      ctx.stroke();
    } else if (k === PARTICLE_KIND_WIND_LEAF) {
      const warmLeaf = (i & 1) === 0 ? '214, 118, 56' : '188, 78, 48';
      ctx.fillStyle = `rgba(${warmLeaf}, ${a.toFixed(3)})`;
      if (canSave && canTranslate && canRotate) {
        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(rotArr[i]);
        ctx.beginPath();
        if (canEllipse) {
          ctx.ellipse(0, 0, r * 1.1, r * 0.52, 0, 0, TWO_PI);
        } else if (canArc) {
          ctx.arc(0, 0, r * 0.75, 0, TWO_PI);
        }
        ctx.fill();
        ctx.restore();
      } else if (canArc) {
        ctx.beginPath();
        ctx.arc(px, py, r * 0.75, 0, TWO_PI);
        ctx.fill();
      }
    } else if (k === PARTICLE_KIND_FIREFLY) {
      if (canArc) {
        ctx.fillStyle = `rgba(255, 224, 118, ${(a * 0.35).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(px, py, r * 2.2, 0, TWO_PI);
        ctx.fill();

        ctx.fillStyle = `rgba(255, 248, 190, ${a.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(px, py, r * 0.85, 0, TWO_PI);
        ctx.fill();
      }
    } else if (k === PARTICLE_KIND_SNOW) {
      if (canArc) {
        ctx.fillStyle = `rgba(246, 250, 255, ${a.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, TWO_PI);
        ctx.fill();
      }
    } else if (k === PARTICLE_KIND_DUST_MOTE) {
      if (canArc) {
        const dustRgb = timeOfDay === 'sunset' ? '255, 222, 178' : '244, 240, 228';
        ctx.fillStyle = `rgba(${dustRgb}, ${a.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, TWO_PI);
        ctx.fill();
      }
    } else if (k === PARTICLE_KIND_SPLASH_RING) {
      ctx.strokeStyle = `rgba(210, 230, 252, ${a.toFixed(3)})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (canEllipse) {
        ctx.ellipse(px, py, r * 1.4, r * 0.42, 0, 0, TWO_PI);
      } else if (canArc) {
        ctx.arc(px, py, r, 0, TWO_PI);
      }
      ctx.stroke();
    }
  }

  // 4. Dramatic Lightning Flash Overlay
  const flash = clamp01(finiteOr(summary.lightningFlash, 0));
  if (flash > 0.01) {
    ctx.fillStyle = `rgba(232, 242, 255, ${(flash * 0.65).toFixed(3)})`;
    ctx.fillRect(0, 0, width, height);
  }

  if (canSave) ctx.restore();
}

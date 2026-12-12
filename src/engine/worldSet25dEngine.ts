/**
 * KÂĞIT 2.5D World Set Engine (Pure, Cycle-Free Leaf Module)
 * ---------------------------------------------------------------------
 * Defines 10 Gumball / Studio 2.5D multi-plane world sets (all 8 canonical
 * non-alias WorldSetIds + 2 Gumball-inspired extended sets), StyleDNA
 * Mode A (Harmonized) and Mode B (Gumball Mixed-Media Contrast) resolvers,
 * deterministic plane parallax math, tiered VRAM manifests for the VRAM
 * governor, and headless-safe Canvas2D layered backdrop/foreground rendering.
 */

import type {
  FilmStyleTag,
  FilmWorldConfig,
  StyleDNA,
  WeatherKind,
  WorldSetId,
  WorldTimeOfDay,
} from '../types/film';
import type { DeviceTier } from './deviceTierEngine';

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

export type WorldSetCategory = 'urban' | 'nature' | 'interior' | 'fantasy' | 'stage';

export type WorldFloorMaterial =
  | 'cobble-wet'
  | 'grass-meadow'
  | 'forest-moss'
  | 'nebula-glass'
  | 'wood-stage'
  | 'canyon-dust'
  | 'wood-parquet'
  | 'hallway-tile';

export type WorldPlane25DId =
  | 'Z0_sky'
  | 'Z1_far'
  | 'Z2_mid'
  | 'Z3_ground'
  | 'Z4_stage'
  | 'Z5_foreground';

export type ExtraWorldSet25DId = 'suburban-street' | 'paper-classroom';

export type ResolvedWorldSet25DId =
  | Exclude<WorldSetId, 'forest' | 'custom'>
  | ExtraWorldSet25DId;

export type ExtendedWorldSetId = WorldSetId | ExtraWorldSet25DId;

export type StyleDnaWorldMode = 'mode-a-harmonized' | 'mode-b-gumball-contrast';

export interface WorldPlane25DSpec {
  readonly id: WorldPlane25DId;
  readonly label: string;
  readonly parallaxX: number;
  readonly parallaxY: number;
  readonly zDepth: number;
  readonly opacity: number;
  readonly baseWidth: number;
  readonly baseHeight: number;
  readonly occludesActor: boolean;
}

export interface WorldLighting25DSpec {
  readonly skyTop: string;
  readonly skyBottom: string;
  readonly horizonGlow: string;
  readonly groundBase: string;
  readonly groundAccent: string;
  readonly keyLightHex: string;
  readonly rimLightHex: string;
  readonly ambientHex: string;
  readonly lightAngleDeg: number;
  readonly shadowAlpha: number;
  readonly fogDensity: number;
  readonly practicalLightCount: number;
}

export interface WorldSet25DSpec {
  readonly id: ResolvedWorldSet25DId;
  readonly canonicalSetId: WorldSetId;
  readonly title: string;
  readonly category: WorldSetCategory;
  readonly defaultHorizonY: number;
  readonly defaultWeather: WeatherKind;
  readonly defaultTimeOfDay: WorldTimeOfDay;
  readonly planes: readonly WorldPlane25DSpec[];
  readonly lighting: Readonly<Record<WorldTimeOfDay, WorldLighting25DSpec>>;
  readonly floorMaterial: WorldFloorMaterial;
  readonly baseRoughness: number;
  readonly hasPuddles: boolean;
}

export interface StyleDnaWorldProfile {
  readonly mode: StyleDnaWorldMode;
  readonly setId: ResolvedWorldSet25DId;
  readonly timeOfDay: WorldTimeOfDay;
  readonly styleTag: FilmStyleTag;
  readonly lighting: WorldLighting25DSpec;
  readonly inkColor: string;
  readonly inkLineWeightPx: number;
  readonly paperToothAlpha: number;
  readonly warmTempShift: number;
  readonly worldSaturation: number;
  readonly backdropDepthContrast: number;
  readonly characterRimBoost: number;
  readonly contactShadowBoost: number;
  readonly ambientBridgeMix: number;
  readonly paletteBlendRatio: number;
  readonly rimLightHex: string;
  readonly ambientBridgeHex: string;
}

export interface WorldPlane25DTransform {
  readonly offsetX: number;
  readonly offsetY: number;
  readonly scale: number;
  readonly zDepth: number;
}

export interface WorldSetVramPlaneEntry {
  readonly planeKey: string;
  readonly setId: ResolvedWorldSet25DId;
  readonly planeId: WorldPlane25DId;
  readonly tier: DeviceTier;
  readonly width: number;
  readonly height: number;
  readonly bytesPerPixel: 4;
  readonly estimatedBytes: number;
  readonly occludesActor: boolean;
  readonly zDepth: number;
}

// ---------------------------------------------------------------------------
// Internal Color & Math Helpers
// ---------------------------------------------------------------------------

interface Rgb {
  r: number;
  g: number;
  b: number;
}

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return v < min ? min : v > max ? max : v;
}

function parseHex(hex: string | undefined, fallback: Rgb = { r: 128, g: 128, b: 128 }): Rgb {
  if (!hex || typeof hex !== 'string') return fallback;
  const cleaned = hex.trim().replace(/^#/, '');
  if (cleaned.length === 3) {
    const r = parseInt(cleaned[0] + cleaned[0], 16);
    const g = parseInt(cleaned[1] + cleaned[1], 16);
    const b = parseInt(cleaned[2] + cleaned[2], 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return { r, g, b };
    }
  } else if (cleaned.length >= 6) {
    const r = parseInt(cleaned.slice(0, 2), 16);
    const g = parseInt(cleaned.slice(2, 4), 16);
    const b = parseInt(cleaned.slice(4, 6), 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return { r, g, b };
    }
  }
  return fallback;
}

function toHex(rgb: Rgb): string {
  const r = clamp(Math.round(rgb.r), 0, 255).toString(16).padStart(2, '0');
  const g = clamp(Math.round(rgb.g), 0, 255).toString(16).padStart(2, '0');
  const b = clamp(Math.round(rgb.b), 0, 255).toString(16).padStart(2, '0');
  return `#${r}${g}${b}`;
}

function mixHex(aHex: string, bHex: string, ratio: number): string {
  const t = clamp(ratio, 0, 1);
  const a = parseHex(aHex);
  const b = parseHex(bHex);
  return toHex({
    r: a.r + (b.r - a.r) * t,
    g: a.g + (b.g - a.g) * t,
    b: a.b + (b.b - a.b) * t,
  });
}

function shiftTemperatureHex(hex: string, warmDelta: number): string {
  const d = clamp(warmDelta, -1, 1);
  if (Math.abs(d) < 0.01) return hex;
  const target = d > 0 ? '#ffb870' : '#6ea8ff';
  return mixHex(hex, target, Math.abs(d) * 0.24);
}

function hexWithAlpha(hex: string, alpha: number): string {
  const rgb = parseHex(hex);
  const a = clamp(alpha, 0, 1);
  return `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${a.toFixed(3)})`;
}

// ---------------------------------------------------------------------------
// 6-Plane Depth Layout Builder
// ---------------------------------------------------------------------------

function buildSixPlanes(overrides: {
  skyW?: number;
  skyH?: number;
  farParallaxX?: number;
  midParallaxX?: number;
  groundParallaxX?: number;
  stageParallaxX?: number;
  fgParallaxX: number;
  fgOpacity?: number;
  fgLabel: string;
  farLabel: string;
  midLabel: string;
  groundLabel: string;
  stageLabel: string;
}): readonly WorldPlane25DSpec[] {
  const fgParallaxX = Math.max(1.32, overrides.fgParallaxX);
  return Object.freeze([
    Object.freeze({
      id: 'Z0_sky',
      label: 'Sky Dome & Atmosphere',
      parallaxX: 0.08,
      parallaxY: 0.04,
      zDepth: 0.0,
      opacity: 1.0,
      baseWidth: overrides.skyW ?? 1280,
      baseHeight: overrides.skyH ?? 720,
      occludesActor: false,
    }),
    Object.freeze({
      id: 'Z1_far',
      label: overrides.farLabel,
      parallaxX: overrides.farParallaxX ?? 0.24,
      parallaxY: 0.12,
      zDepth: 0.22,
      opacity: 0.96,
      baseWidth: 1280,
      baseHeight: 640,
      occludesActor: false,
    }),
    Object.freeze({
      id: 'Z2_mid',
      label: overrides.midLabel,
      parallaxX: overrides.midParallaxX ?? 0.54,
      parallaxY: 0.28,
      zDepth: 0.48,
      opacity: 1.0,
      baseWidth: 1280,
      baseHeight: 640,
      occludesActor: false,
    }),
    Object.freeze({
      id: 'Z3_ground',
      label: overrides.groundLabel,
      parallaxX: overrides.groundParallaxX ?? 0.86,
      parallaxY: 0.48,
      zDepth: 0.72,
      opacity: 1.0,
      baseWidth: 1280,
      baseHeight: 440,
      occludesActor: false,
    }),
    Object.freeze({
      id: 'Z4_stage',
      label: overrides.stageLabel,
      parallaxX: overrides.stageParallaxX ?? 1.0,
      parallaxY: 0.62,
      zDepth: 0.86,
      opacity: 0.98,
      baseWidth: 1280,
      baseHeight: 520,
      occludesActor: false,
    }),
    Object.freeze({
      id: 'Z5_foreground',
      label: overrides.fgLabel,
      parallaxX: fgParallaxX,
      parallaxY: 0.88,
      zDepth: 1.0,
      opacity: overrides.fgOpacity ?? 0.94,
      baseWidth: 1280,
      baseHeight: 560,
      occludesActor: true,
    }),
  ]);
}

// ---------------------------------------------------------------------------
// 10 Gumball / Studio 2.5D World Set Specifications
// ---------------------------------------------------------------------------

export const DEFAULT_WORLD_SET_25D_ID: ResolvedWorldSet25DId = 'golden-hill';

export const WORLD_SET_25D_SPECS: Readonly<Record<ResolvedWorldSet25DId, WorldSet25DSpec>> =
  Object.freeze({
    'rainy-alley': Object.freeze({
      id: 'rainy-alley',
      canonicalSetId: 'rainy-alley',
      title: 'Rainy Neon Alley',
      category: 'urban',
      defaultHorizonY: 0.56,
      defaultWeather: 'rain',
      defaultTimeOfDay: 'night',
      floorMaterial: 'cobble-wet',
      baseRoughness: 0.22,
      hasPuddles: true,
      planes: buildSixPlanes({
        farLabel: 'Distant City Skyline',
        midLabel: 'Brick Tenements & Neon Signs',
        groundLabel: 'Wet Cobblestone Puddle Street',
        stageLabel: 'Streetlamps & Steam Grates',
        fgLabel: 'Foreground Awning & Drainpipe',
        fgParallaxX: 1.42,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#6c859e',
          skyBottom: '#b7c7d4',
          horizonGlow: '#dce7ef',
          groundBase: '#4d5863',
          groundAccent: '#7b8c9b',
          keyLightHex: '#eef5fb',
          rimLightHex: '#9fd0f5',
          ambientHex: '#7d92a6',
          lightAngleDeg: -32,
          shadowAlpha: 0.32,
          fogDensity: 0.28,
          practicalLightCount: 2,
        }),
        sunset: Object.freeze({
          skyTop: '#3c3159',
          skyBottom: '#d87a61',
          horizonGlow: '#ffba82',
          groundBase: '#373244',
          groundAccent: '#8f5d6b',
          keyLightHex: '#ffae70',
          rimLightHex: '#63d8ff',
          ambientHex: '#5e4c6b',
          lightAngleDeg: -48,
          shadowAlpha: 0.44,
          fogDensity: 0.34,
          practicalLightCount: 4,
        }),
        night: Object.freeze({
          skyTop: '#0b1428',
          skyBottom: '#1d3252',
          horizonGlow: '#356b8c',
          groundBase: '#182130',
          groundAccent: '#365878',
          keyLightHex: '#7cd4ff',
          rimLightHex: '#ff6ba6',
          ambientHex: '#243a58',
          lightAngleDeg: -40,
          shadowAlpha: 0.56,
          fogDensity: 0.42,
          practicalLightCount: 6,
        }),
      }),
    }),

    'golden-hill': Object.freeze({
      id: 'golden-hill',
      canonicalSetId: 'golden-hill',
      title: 'Golden Windmill Hill',
      category: 'nature',
      defaultHorizonY: 0.52,
      defaultWeather: 'wind-leaves',
      defaultTimeOfDay: 'sunset',
      floorMaterial: 'grass-meadow',
      baseRoughness: 0.78,
      hasPuddles: false,
      planes: buildSixPlanes({
        farLabel: 'Distant Mountain Ridges',
        midLabel: 'Rolling Meadow & Lone Tree',
        groundLabel: 'Sunlit Grassy Slope',
        stageLabel: 'Wildflowers & Stone Path',
        fgLabel: 'Foreground Tall Grass & Branch',
        fgParallaxX: 1.38,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#3e8ede',
          skyBottom: '#a9dcff',
          horizonGlow: '#e7f6ff',
          groundBase: '#5b9446',
          groundAccent: '#86ba5b',
          keyLightHex: '#fff9de',
          rimLightHex: '#c8f0ff',
          ambientHex: '#7fb3d5',
          lightAngleDeg: -28,
          shadowAlpha: 0.34,
          fogDensity: 0.16,
          practicalLightCount: 0,
        }),
        sunset: Object.freeze({
          skyTop: '#4a3d73',
          skyBottom: '#f28d52',
          horizonGlow: '#ffe094',
          groundBase: '#6e6a2e',
          groundAccent: '#b88c3b',
          keyLightHex: '#ffd080',
          rimLightHex: '#ff965a',
          ambientHex: '#8d645c',
          lightAngleDeg: -56,
          shadowAlpha: 0.46,
          fogDensity: 0.24,
          practicalLightCount: 1,
        }),
        night: Object.freeze({
          skyTop: '#0d1530',
          skyBottom: '#223863',
          horizonGlow: '#486a99',
          groundBase: '#1d322c',
          groundAccent: '#33574b',
          keyLightHex: '#b9d8ff',
          rimLightHex: '#7bb5ff',
          ambientHex: '#253959',
          lightAngleDeg: 35,
          shadowAlpha: 0.52,
          fogDensity: 0.3,
          practicalLightCount: 2,
        }),
      }),
    }),

    'moonlit-forest': Object.freeze({
      id: 'moonlit-forest',
      canonicalSetId: 'moonlit-forest',
      title: 'Moonlit Whispering Forest',
      category: 'nature',
      defaultHorizonY: 0.54,
      defaultWeather: 'fireflies',
      defaultTimeOfDay: 'night',
      floorMaterial: 'forest-moss',
      baseRoughness: 0.82,
      hasPuddles: false,
      planes: buildSixPlanes({
        farLabel: 'Misty Pine Canopy',
        midLabel: 'Ancient Cedar Trunks',
        groundLabel: 'Mossy Forest Floor & Roots',
        stageLabel: 'Ferns & Glowing Mushrooms',
        fgLabel: 'Foreground Bark & Hanging Foliage',
        fgParallaxX: 1.44,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#538c84',
          skyBottom: '#a7cfc1',
          horizonGlow: '#d7f0df',
          groundBase: '#3d6340',
          groundAccent: '#658f55',
          keyLightHex: '#f5ffd9',
          rimLightHex: '#b8f2cc',
          ambientHex: '#5c8572',
          lightAngleDeg: -22,
          shadowAlpha: 0.4,
          fogDensity: 0.26,
          practicalLightCount: 0,
        }),
        sunset: Object.freeze({
          skyTop: '#312b4f',
          skyBottom: '#ba6d59',
          horizonGlow: '#f2b879',
          groundBase: '#364231',
          groundAccent: '#6b6d3c',
          keyLightHex: '#ffc57d',
          rimLightHex: '#f58c62',
          ambientHex: '#56475c',
          lightAngleDeg: -50,
          shadowAlpha: 0.48,
          fogDensity: 0.34,
          practicalLightCount: 2,
        }),
        night: Object.freeze({
          skyTop: '#081224',
          skyBottom: '#16304a',
          horizonGlow: '#326378',
          groundBase: '#132624',
          groundAccent: '#254a42',
          keyLightHex: '#a8e2ff',
          rimLightHex: '#6df5c8',
          ambientHex: '#1b384c',
          lightAngleDeg: 32,
          shadowAlpha: 0.58,
          fogDensity: 0.44,
          practicalLightCount: 5,
        }),
      }),
    }),

    'cosmic-nebula': Object.freeze({
      id: 'cosmic-nebula',
      canonicalSetId: 'cosmic-nebula',
      title: 'Cosmic Nebula Observatory',
      category: 'fantasy',
      defaultHorizonY: 0.58,
      defaultWeather: 'fireflies',
      defaultTimeOfDay: 'night',
      floorMaterial: 'nebula-glass',
      baseRoughness: 0.14,
      hasPuddles: true,
      planes: buildSixPlanes({
        farLabel: 'Spiral Galaxy & Starfield',
        midLabel: 'Floating Monoliths & Nebula Clouds',
        groundLabel: 'Mirrored Obsidian Star Deck',
        stageLabel: 'Astrolabe Rings & Light Pillars',
        fgLabel: 'Foreground Crystalline Shards',
        fgParallaxX: 1.48,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#2c3d82',
          skyBottom: '#7e6bc4',
          horizonGlow: '#c7b8ff',
          groundBase: '#272a4f',
          groundAccent: '#5862a8',
          keyLightHex: '#e8e4ff',
          rimLightHex: '#7ef2ff',
          ambientHex: '#585c9e',
          lightAngleDeg: -24,
          shadowAlpha: 0.28,
          fogDensity: 0.22,
          practicalLightCount: 4,
        }),
        sunset: Object.freeze({
          skyTop: '#1f1647',
          skyBottom: '#a83e85',
          horizonGlow: '#ff8ec7',
          groundBase: '#20183b',
          groundAccent: '#6b3778',
          keyLightHex: '#ffb0e2',
          rimLightHex: '#6be3ff',
          ambientHex: '#4f2c69',
          lightAngleDeg: -42,
          shadowAlpha: 0.36,
          fogDensity: 0.28,
          practicalLightCount: 5,
        }),
        night: Object.freeze({
          skyTop: '#07061a',
          skyBottom: '#1c184d',
          horizonGlow: '#6138a8',
          groundBase: '#11102b',
          groundAccent: '#3d2f7a',
          keyLightHex: '#b89eff',
          rimLightHex: '#57f2ff',
          ambientHex: '#281f59',
          lightAngleDeg: 26,
          shadowAlpha: 0.42,
          fogDensity: 0.32,
          practicalLightCount: 6,
        }),
      }),
    }),

    'concert-stage': Object.freeze({
      id: 'concert-stage',
      canonicalSetId: 'concert-stage',
      title: 'Grand Concert Stage',
      category: 'stage',
      defaultHorizonY: 0.6,
      defaultWeather: 'none',
      defaultTimeOfDay: 'night',
      floorMaterial: 'wood-stage',
      baseRoughness: 0.36,
      hasPuddles: false,
      planes: buildSixPlanes({
        farLabel: 'Arena Lighting Rig & Backdrop Curtain',
        midLabel: 'Amplifier Stacks & Truss Towers',
        groundLabel: 'Polished Hardwood Stage Deck',
        stageLabel: 'Floor Monitors & Footlights',
        fgLabel: 'Foreground Speaker Wing & Mic Boom',
        fgParallaxX: 1.4,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#333b52',
          skyBottom: '#65708a',
          horizonGlow: '#9aa8c4',
          groundBase: '#5c4230',
          groundAccent: '#8a664c',
          keyLightHex: '#fff5e0',
          rimLightHex: '#9ecbff',
          ambientHex: '#636c82',
          lightAngleDeg: -20,
          shadowAlpha: 0.38,
          fogDensity: 0.18,
          practicalLightCount: 4,
        }),
        sunset: Object.freeze({
          skyTop: '#261a3b',
          skyBottom: '#8c3b5e',
          horizonGlow: '#ff966b',
          groundBase: '#472f25',
          groundAccent: '#855340',
          keyLightHex: '#ffc180',
          rimLightHex: '#ff5eb8',
          ambientHex: '#593352',
          lightAngleDeg: -38,
          shadowAlpha: 0.46,
          fogDensity: 0.28,
          practicalLightCount: 6,
        }),
        night: Object.freeze({
          skyTop: '#090917',
          skyBottom: '#1c1838',
          horizonGlow: '#4d2b78',
          groundBase: '#2c1e1a',
          groundAccent: '#5e3d31',
          keyLightHex: '#ffe39c',
          rimLightHex: '#4be8ff',
          ambientHex: '#2b2047',
          lightAngleDeg: -30,
          shadowAlpha: 0.54,
          fogDensity: 0.34,
          practicalLightCount: 8,
        }),
      }),
    }),

    'canyon-chase': Object.freeze({
      id: 'canyon-chase',
      canonicalSetId: 'canyon-chase',
      title: 'Red Rock Canyon Chase',
      category: 'nature',
      defaultHorizonY: 0.5,
      defaultWeather: 'wind-leaves',
      defaultTimeOfDay: 'sunset',
      floorMaterial: 'canyon-dust',
      baseRoughness: 0.88,
      hasPuddles: false,
      planes: buildSixPlanes({
        farLabel: 'Distant Mesa Plateaus',
        midLabel: 'Striated Sandstone Buttes',
        groundLabel: 'Dusty Red Canyon Trail',
        stageLabel: 'Canyon Boulders & Scrub',
        fgLabel: 'Foreground Overhang & Desert Brush',
        fgParallaxX: 1.46,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#2f7ed8',
          skyBottom: '#9ed2f5',
          horizonGlow: '#f2e8cf',
          groundBase: '#bd6c42',
          groundAccent: '#db8f5c',
          keyLightHex: '#fff5d6',
          rimLightHex: '#ffdca8',
          ambientHex: '#a3897c',
          lightAngleDeg: -26,
          shadowAlpha: 0.42,
          fogDensity: 0.14,
          practicalLightCount: 0,
        }),
        sunset: Object.freeze({
          skyTop: '#4a2954',
          skyBottom: '#e36b3b',
          horizonGlow: '#ffcf73',
          groundBase: '#8f3f27',
          groundAccent: '#cf663c',
          keyLightHex: '#ffba66',
          rimLightHex: '#ff7b47',
          ambientHex: '#7d4447',
          lightAngleDeg: -58,
          shadowAlpha: 0.52,
          fogDensity: 0.22,
          practicalLightCount: 0,
        }),
        night: Object.freeze({
          skyTop: '#0b1026',
          skyBottom: '#23284f',
          horizonGlow: '#4b4573',
          groundBase: '#332229',
          groundAccent: '#543840',
          keyLightHex: '#b4ccff',
          rimLightHex: '#80a8ff',
          ambientHex: '#2a2947',
          lightAngleDeg: 36,
          shadowAlpha: 0.56,
          fogDensity: 0.24,
          practicalLightCount: 1,
        }),
      }),
    }),

    'cozy-living-room': Object.freeze({
      id: 'cozy-living-room',
      canonicalSetId: 'cozy-living-room',
      title: 'Cozy Watterson Living Room',
      category: 'interior',
      defaultHorizonY: 0.62,
      defaultWeather: 'none',
      defaultTimeOfDay: 'sunset',
      floorMaterial: 'wood-parquet',
      baseRoughness: 0.44,
      hasPuddles: false,
      planes: buildSixPlanes({
        farLabel: 'Garden Window & Exterior View',
        midLabel: 'Wallpaper Wall, Bookshelf & Framed Art',
        groundLabel: 'Warm Herringbone Parquet Floor',
        stageLabel: 'Sofa, Floor Lamp & Woven Rug',
        fgLabel: 'Foreground Armchair Edge & Potted Plant',
        fgParallaxX: 1.36,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#8ec7eb',
          skyBottom: '#d8eefc',
          horizonGlow: '#fff7e0',
          groundBase: '#9e7049',
          groundAccent: '#c49364',
          keyLightHex: '#fff8e8',
          rimLightHex: '#d4eeff',
          ambientHex: '#b5a08c',
          lightAngleDeg: -34,
          shadowAlpha: 0.3,
          fogDensity: 0.08,
          practicalLightCount: 2,
        }),
        sunset: Object.freeze({
          skyTop: '#5e446b',
          skyBottom: '#eb9660',
          horizonGlow: '#ffe09e',
          groundBase: '#7d5236',
          groundAccent: '#b07a4f',
          keyLightHex: '#ffd18a',
          rimLightHex: '#ff9e66',
          ambientHex: '#876354',
          lightAngleDeg: -46,
          shadowAlpha: 0.38,
          fogDensity: 0.12,
          practicalLightCount: 3,
        }),
        night: Object.freeze({
          skyTop: '#121933',
          skyBottom: '#263357',
          horizonGlow: '#44527a',
          groundBase: '#453024',
          groundAccent: '#6e4e38',
          keyLightHex: '#ffd494',
          rimLightHex: '#7eb2ff',
          ambientHex: '#3b3240',
          lightAngleDeg: -30,
          shadowAlpha: 0.48,
          fogDensity: 0.14,
          practicalLightCount: 4,
        }),
      }),
    }),

    'school-hallway': Object.freeze({
      id: 'school-hallway',
      canonicalSetId: 'school-hallway',
      title: 'Elmore School Hallway',
      category: 'interior',
      defaultHorizonY: 0.58,
      defaultWeather: 'none',
      defaultTimeOfDay: 'day',
      floorMaterial: 'hallway-tile',
      baseRoughness: 0.28,
      hasPuddles: false,
      planes: buildSixPlanes({
        farLabel: 'Far Exit Doors & Clerestory Light',
        midLabel: 'Locker Banks & Bulletin Boards',
        groundLabel: 'Waxed Checkerboard Hallway Tile',
        stageLabel: 'Trophy Case & Drinking Fountain',
        fgLabel: 'Foreground Open Locker Door & Pillar',
        fgParallaxX: 1.38,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#7eb5e6',
          skyBottom: '#cfe7fa',
          horizonGlow: '#f5fbff',
          groundBase: '#b8b3a6',
          groundAccent: '#8d969e',
          keyLightHex: '#fffdf5',
          rimLightHex: '#c7e8ff',
          ambientHex: '#9baab5',
          lightAngleDeg: -20,
          shadowAlpha: 0.28,
          fogDensity: 0.1,
          practicalLightCount: 4,
        }),
        sunset: Object.freeze({
          skyTop: '#59426b',
          skyBottom: '#e88b5a',
          horizonGlow: '#ffd48f',
          groundBase: '#967c6a',
          groundAccent: '#75666e',
          keyLightHex: '#ffc980',
          rimLightHex: '#ff9666',
          ambientHex: '#7d6870',
          lightAngleDeg: -52,
          shadowAlpha: 0.4,
          fogDensity: 0.16,
          practicalLightCount: 4,
        }),
        night: Object.freeze({
          skyTop: '#10182b',
          skyBottom: '#23324f',
          horizonGlow: '#3c5278',
          groundBase: '#3c4554',
          groundAccent: '#2b3340',
          keyLightHex: '#c2e4ff',
          rimLightHex: '#7ab8ff',
          ambientHex: '#2f3d54',
          lightAngleDeg: 18,
          shadowAlpha: 0.52,
          fogDensity: 0.2,
          practicalLightCount: 3,
        }),
      }),
    }),

    'suburban-street': Object.freeze({
      id: 'suburban-street',
      canonicalSetId: 'golden-hill',
      title: 'Elmore Suburban Street',
      category: 'urban',
      defaultHorizonY: 0.55,
      defaultWeather: 'none',
      defaultTimeOfDay: 'day',
      floorMaterial: 'cobble-wet',
      baseRoughness: 0.52,
      hasPuddles: true,
      planes: buildSixPlanes({
        farLabel: 'Cumulus Clouds & Neighborhood Water Tower',
        midLabel: 'Pastel Clapboard Houses & Picket Fences',
        groundLabel: 'Curbed Asphalt & Sidewalk Curb',
        stageLabel: 'Mailboxes, Hydrant & Shade Trees',
        fgLabel: 'Foreground Hedge & Picket Corner',
        fgParallaxX: 1.4,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#3a90e8',
          skyBottom: '#a6dcff',
          horizonGlow: '#edf8ff',
          groundBase: '#5d656e',
          groundAccent: '#9da5ad',
          keyLightHex: '#fffbe6',
          rimLightHex: '#c9ecff',
          ambientHex: '#84b0d4',
          lightAngleDeg: -30,
          shadowAlpha: 0.34,
          fogDensity: 0.12,
          practicalLightCount: 1,
        }),
        sunset: Object.freeze({
          skyTop: '#4e3c78',
          skyBottom: '#f2875e',
          horizonGlow: '#ffd98a',
          groundBase: '#524959',
          groundAccent: '#997d78',
          keyLightHex: '#ffc87a',
          rimLightHex: '#ff8e66',
          ambientHex: '#826470',
          lightAngleDeg: -54,
          shadowAlpha: 0.44,
          fogDensity: 0.2,
          practicalLightCount: 3,
        }),
        night: Object.freeze({
          skyTop: '#0d1530',
          skyBottom: '#1f3159',
          horizonGlow: '#3c5787',
          groundBase: '#232a38',
          groundAccent: '#3f4c63',
          keyLightHex: '#ffe0a3',
          rimLightHex: '#7cb8ff',
          ambientHex: '#273857',
          lightAngleDeg: 28,
          shadowAlpha: 0.54,
          fogDensity: 0.26,
          practicalLightCount: 5,
        }),
      }),
    }),

    'paper-classroom': Object.freeze({
      id: 'paper-classroom',
      canonicalSetId: 'school-hallway',
      title: 'Paper-Craft Classroom',
      category: 'interior',
      defaultHorizonY: 0.61,
      defaultWeather: 'none',
      defaultTimeOfDay: 'day',
      floorMaterial: 'wood-parquet',
      baseRoughness: 0.58,
      hasPuddles: false,
      planes: buildSixPlanes({
        farLabel: 'Sunlit Classroom Windows & Paper Cutout Sky',
        midLabel: 'Chalkboard, Alphabet Banner & Pinboard',
        groundLabel: 'Warm Maple Classroom Floorboards',
        stageLabel: 'Wooden Student Desks & Globe',
        fgLabel: 'Foreground Desk Corner & Hanging Paper Mobile',
        fgParallaxX: 1.36,
      }),
      lighting: Object.freeze({
        day: Object.freeze({
          skyTop: '#7cc2f2',
          skyBottom: '#d9f0ff',
          horizonGlow: '#fff9e6',
          groundBase: '#b58d5e',
          groundAccent: '#d4b081',
          keyLightHex: '#fffaf0',
          rimLightHex: '#cdeeff',
          ambientHex: '#b8b09c',
          lightAngleDeg: -36,
          shadowAlpha: 0.28,
          fogDensity: 0.08,
          practicalLightCount: 2,
        }),
        sunset: Object.freeze({
          skyTop: '#594270',
          skyBottom: '#eb935c',
          horizonGlow: '#ffe094',
          groundBase: '#916846',
          groundAccent: '#ba8c63',
          keyLightHex: '#ffd182',
          rimLightHex: '#ff9c66',
          ambientHex: '#8a6b60',
          lightAngleDeg: -50,
          shadowAlpha: 0.38,
          fogDensity: 0.14,
          practicalLightCount: 3,
        }),
        night: Object.freeze({
          skyTop: '#121b36',
          skyBottom: '#26365c',
          horizonGlow: '#435882',
          groundBase: '#4f3b2c',
          groundAccent: '#735843',
          keyLightHex: '#ffd89c',
          rimLightHex: '#82bcff',
          ambientHex: '#374059',
          lightAngleDeg: 24,
          shadowAlpha: 0.48,
          fogDensity: 0.18,
          practicalLightCount: 3,
        }),
      }),
    }),
  });

const WORLD_SET_25D_LIST: readonly WorldSet25DSpec[] = Object.freeze(
  Object.values(WORLD_SET_25D_SPECS)
);

// ---------------------------------------------------------------------------
// Set Lookup & Listing Helpers
// ---------------------------------------------------------------------------

export function resolveWorldSet25DId(setId: string | null | undefined): ResolvedWorldSet25DId {
  const normalized = (setId ?? '').trim().toLowerCase();
  if (normalized === 'forest') return 'moonlit-forest';
  if (normalized === 'custom' || normalized === '') return DEFAULT_WORLD_SET_25D_ID;
  if (Object.prototype.hasOwnProperty.call(WORLD_SET_25D_SPECS, normalized)) {
    return normalized as ResolvedWorldSet25DId;
  }
  return DEFAULT_WORLD_SET_25D_ID;
}

export function getWorldSet25DSpec(setId: string): WorldSet25DSpec {
  return WORLD_SET_25D_SPECS[resolveWorldSet25DId(setId)];
}

export function listWorldSet25DSpecs(): readonly WorldSet25DSpec[] {
  return WORLD_SET_25D_LIST;
}

export function resolveWorldModeFromConfig(
  world: Pick<FilmWorldConfig, 'harmonizeToStyleDna'> | null | undefined
): StyleDnaWorldMode {
  return world?.harmonizeToStyleDna === false ? 'mode-b-gumball-contrast' : 'mode-a-harmonized';
}

// ---------------------------------------------------------------------------
// StyleDNA Mode A & Mode B Resolver
// ---------------------------------------------------------------------------

export function resolveStyleDnaWorldProfile(
  styleDna: StyleDNA,
  setId: ExtendedWorldSetId | WorldSetId,
  mode: StyleDnaWorldMode,
  timeOfDay?: WorldTimeOfDay
): StyleDnaWorldProfile {
  const spec = getWorldSet25DSpec(setId);
  const resolvedTime: WorldTimeOfDay = timeOfDay ?? spec.defaultTimeOfDay;
  const baseLight = spec.lighting[resolvedTime];
  const styleTag: FilmStyleTag = styleDna.styleTag ?? 'storybook';
  const warmTemp = clamp(styleDna.warmTemp ?? 0, -1, 1);
  const dnaContrast = clamp(styleDna.contrast ?? 0.5, 0, 1);
  const dnaLineWeight = clamp(styleDna.lineWeightPx ?? 2.2, 0.5, 8);

  const primaryPaletteHex = styleDna.palette?.[0] ?? styleDna.accentColor ?? baseLight.horizonGlow;
  const secondaryPaletteHex = styleDna.palette?.[1] ?? styleDna.paperBaseColor ?? baseLight.groundAccent;
  const accentHex = styleDna.accentColor || primaryPaletteHex;
  const inkColor = styleDna.inkColor || '#1e1b24';

  if (mode === 'mode-b-gumball-contrast') {
    // Mode B: Gumball mixed-media look.
    // Preserves rich photographic/painterly 3D-lit background depth and contrast,
    // while isolating the 2D drawn character via crisp rim-light separation,
    // grounded contact shadow, and subtle ambient color bridge (<= 0.25).
    const ambientBridgeMix = clamp(0.14 + (1 - dnaContrast) * 0.08, 0.08, 0.25);
    const ambientBridgeHex = mixHex(baseLight.ambientHex, primaryPaletteHex, ambientBridgeMix);
    const rimLightHex = mixHex(baseLight.rimLightHex, '#ffffff', 0.22);

    const lighting: WorldLighting25DSpec = Object.freeze({
      ...baseLight,
      ambientHex: ambientBridgeHex,
      rimLightHex,
      shadowAlpha: clamp(baseLight.shadowAlpha * 1.12, 0.22, 0.72),
    });

    return Object.freeze({
      mode,
      setId: spec.id,
      timeOfDay: resolvedTime,
      styleTag,
      lighting,
      inkColor,
      inkLineWeightPx: 0,
      paperToothAlpha: 0.04,
      warmTempShift: warmTemp * 0.15,
      worldSaturation: clamp(1.16 + dnaContrast * 0.12, 1.05, 1.32),
      backdropDepthContrast: clamp(1.18 + dnaContrast * 0.18, 1.1, 1.4),
      characterRimBoost: clamp(0.68 + (1 - dnaContrast) * 0.18, 0.55, 0.92),
      contactShadowBoost: clamp(0.64 + baseLight.shadowAlpha * 0.35, 0.55, 0.95),
      ambientBridgeMix,
      paletteBlendRatio: clamp(ambientBridgeMix * 0.65, 0.05, 0.18),
      rimLightHex,
      ambientBridgeHex,
    });
  }

  // Mode A: Harmonized storybook / watercolor / cel / sketch world cohesion.
  const styleToothBase: Record<FilmStyleTag, number> = {
    'ink-watercolor': 0.26,
    storybook: 0.22,
    sketch: 0.32,
    'anime-cel': 0.08,
  };
  const styleBlendBase: Record<FilmStyleTag, number> = {
    'ink-watercolor': 0.44,
    storybook: 0.38,
    sketch: 0.48,
    'anime-cel': 0.32,
  };

  const paletteBlendRatio = styleBlendBase[styleTag];
  const paperToothAlpha = styleToothBase[styleTag];
  const ambientBridgeMix = clamp(0.45 + paletteBlendRatio * 0.5, 0.45, 0.72);

  const skyTop = shiftTemperatureHex(
    mixHex(baseLight.skyTop, primaryPaletteHex, paletteBlendRatio * 0.55),
    warmTemp
  );
  const skyBottom = shiftTemperatureHex(
    mixHex(baseLight.skyBottom, secondaryPaletteHex, paletteBlendRatio * 0.62),
    warmTemp
  );
  const horizonGlow = shiftTemperatureHex(
    mixHex(baseLight.horizonGlow, accentHex, paletteBlendRatio * 0.48),
    warmTemp
  );
  const groundBase = shiftTemperatureHex(
    mixHex(baseLight.groundBase, primaryPaletteHex, paletteBlendRatio * 0.42),
    warmTemp
  );
  const groundAccent = shiftTemperatureHex(
    mixHex(baseLight.groundAccent, secondaryPaletteHex, paletteBlendRatio * 0.5),
    warmTemp
  );
  const keyLightHex = shiftTemperatureHex(
    mixHex(baseLight.keyLightHex, accentHex, paletteBlendRatio * 0.3),
    warmTemp
  );
  const rimLightHex = shiftTemperatureHex(
    mixHex(baseLight.rimLightHex, accentHex, paletteBlendRatio * 0.35),
    warmTemp
  );
  const ambientBridgeHex = shiftTemperatureHex(
    mixHex(baseLight.ambientHex, primaryPaletteHex, ambientBridgeMix * 0.6),
    warmTemp
  );

  const lighting: WorldLighting25DSpec = Object.freeze({
    ...baseLight,
    skyTop,
    skyBottom,
    horizonGlow,
    groundBase,
    groundAccent,
    keyLightHex,
    rimLightHex,
    ambientHex: ambientBridgeHex,
  });

  return Object.freeze({
    mode,
    setId: spec.id,
    timeOfDay: resolvedTime,
    styleTag,
    lighting,
    inkColor,
    inkLineWeightPx: clamp(dnaLineWeight * (styleTag === 'anime-cel' ? 0.85 : 0.75), 0.75, 4.5),
    paperToothAlpha,
    warmTempShift: warmTemp,
    worldSaturation: clamp(0.88 + dnaContrast * 0.22, 0.78, 1.15),
    backdropDepthContrast: clamp(0.92 + dnaContrast * 0.16, 0.85, 1.12),
    characterRimBoost: clamp(0.28 + dnaContrast * 0.14, 0.2, 0.48),
    contactShadowBoost: clamp(0.36 + baseLight.shadowAlpha * 0.22, 0.3, 0.62),
    ambientBridgeMix,
    paletteBlendRatio,
    rimLightHex,
    ambientBridgeHex,
  });
}

// ---------------------------------------------------------------------------
// Parallax Transform & Tiered VRAM Manifest Helpers
// ---------------------------------------------------------------------------

export function computeWorldSetPlaneTransform(
  plane: WorldPlane25DSpec,
  cameraPanX: number,
  cameraPanY: number,
  cameraZoom: number,
  width: number,
  height: number
): WorldPlane25DTransform {
  const safeW = Number.isFinite(width) && width > 0 ? width : 1280;
  const safeH = Number.isFinite(height) && height > 0 ? height : 720;
  const safePanX = Number.isFinite(cameraPanX) ? cameraPanX : 0;
  const safePanY = Number.isFinite(cameraPanY) ? cameraPanY : 0;
  const safeZoom = clamp(Number.isFinite(cameraZoom) ? cameraZoom : 1, 0.25, 4.0);
  const zDepth = clamp(plane.zDepth, 0, 1);

  // Depth-responsive zoom: sky scales gently while foreground tracks camera zoom strongly.
  const zoomResponse = 0.22 + 0.78 * zDepth;
  const scale = 1 + (safeZoom - 1) * zoomResponse;

  // Panning shifts nearer planes further in screen pixels; scaled slightly with active zoom.
  const offsetX = -safePanX * safeW * 0.32 * plane.parallaxX * (0.7 + 0.3 * safeZoom);
  const offsetY = -safePanY * safeH * 0.24 * plane.parallaxY * (0.7 + 0.3 * safeZoom);

  return {
    offsetX,
    offsetY,
    scale,
    zDepth,
  };
}

const TIER_RESOLUTION_SCALE: Readonly<Record<DeviceTier, number>> = Object.freeze({
  0: 0.5,
  1: 0.75,
  2: 1.0,
});

function scaleEvenDim(baseDim: number, scale: number): number {
  const raw = Math.max(64, Math.round(baseDim * scale));
  return raw % 2 === 0 ? raw : raw + 1;
}

export function buildWorldSetVramManifest(
  setId: string,
  tier: DeviceTier
): WorldSetVramPlaneEntry[] {
  const spec = getWorldSet25DSpec(setId);
  const scale = TIER_RESOLUTION_SCALE[tier] ?? 1.0;

  return spec.planes.map((plane) => {
    const width = scaleEvenDim(plane.baseWidth, scale);
    const height = scaleEvenDim(plane.baseHeight, scale);
    const bytesPerPixel = 4 as const;
    return {
      planeKey: `${spec.id}:${plane.id}:t${tier}`,
      setId: spec.id,
      planeId: plane.id,
      tier,
      width,
      height,
      bytesPerPixel,
      estimatedBytes: width * height * bytesPerPixel,
      occludesActor: plane.occludesActor,
      zDepth: plane.zDepth,
    };
  });
}

// ---------------------------------------------------------------------------
// Headless-Safe Canvas2D World Layer Renderer
// ---------------------------------------------------------------------------

function safeSave(ctx: CanvasRenderingContext2D): void {
  if (typeof ctx.save === 'function') ctx.save();
}

function safeRestore(ctx: CanvasRenderingContext2D): void {
  if (typeof ctx.restore === 'function') ctx.restore();
}

function fillLinearGradientOrSolid(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  stops: readonly [number, string][],
  rectX: number,
  rectY: number,
  rectW: number,
  rectH: number
): void {
  if (typeof ctx.createLinearGradient === 'function') {
    const grad = ctx.createLinearGradient(x0, y0, x1, y1);
    if (grad && typeof grad.addColorStop === 'function') {
      for (const [offset, color] of stops) {
        grad.addColorStop(clamp(offset, 0, 1), color);
      }
      ctx.fillStyle = grad;
    } else {
      ctx.fillStyle = stops[0]?.[1] ?? '#1a2436';
    }
  } else {
    ctx.fillStyle = stops[0]?.[1] ?? '#1a2436';
  }
  if (typeof ctx.fillRect === 'function') {
    ctx.fillRect(rectX, rectY, rectW, rectH);
  }
}

function drawOptionalInkStroke(
  ctx: CanvasRenderingContext2D,
  profile: StyleDnaWorldProfile,
  alpha = 0.45
): void {
  if (profile.inkLineWeightPx <= 0.1 || typeof ctx.stroke !== 'function') return;
  ctx.strokeStyle = hexWithAlpha(profile.inkColor, alpha);
  ctx.lineWidth = profile.inkLineWeightPx;
  ctx.stroke();
}

function renderSkyPlane(
  ctx: CanvasRenderingContext2D,
  spec: WorldSet25DSpec,
  profile: StyleDnaWorldProfile,
  width: number,
  height: number,
  horizonYpx: number,
  offsetX: number,
  offsetY: number,
  timeSec: number
): void {
  const light = profile.lighting;
  fillLinearGradientOrSolid(
    ctx,
    0,
    0,
    0,
    Math.max(1, horizonYpx + height * 0.08),
    [
      [0, light.skyTop],
      [0.72, light.skyBottom],
      [1, light.horizonGlow],
    ],
    0,
    0,
    width,
    Math.max(1, horizonYpx + height * 0.08)
  );

  if (typeof ctx.beginPath !== 'function' || typeof ctx.arc !== 'function') return;

  // Celestial body / atmospheric glow
  const sunX = width * 0.72 + offsetX * 0.6;
  const sunY = horizonYpx * (profile.timeOfDay === 'sunset' ? 0.82 : 0.34) + offsetY * 0.5;
  const radius = Math.min(width, height) * (profile.timeOfDay === 'sunset' ? 0.095 : 0.055);

  ctx.fillStyle = hexWithAlpha(light.horizonGlow, profile.timeOfDay === 'night' ? 0.25 : 0.48);
  ctx.beginPath();
  ctx.arc(sunX, sunY, radius * 2.1, 0, Math.PI * 2);
  if (typeof ctx.fill === 'function') ctx.fill();

  ctx.fillStyle = hexWithAlpha(light.keyLightHex, profile.timeOfDay === 'night' ? 0.82 : 0.92);
  ctx.beginPath();
  ctx.arc(sunX, sunY, radius, 0, Math.PI * 2);
  if (typeof ctx.fill === 'function') ctx.fill();

  // Twinkling stars for night or cosmic sets
  if (profile.timeOfDay === 'night' || spec.id === 'cosmic-nebula') {
    const starCount = spec.id === 'cosmic-nebula' ? 36 : 18;
    for (let i = 0; i < starCount; i++) {
      const seed = (i * 97 + 13) % 100;
      const sx = ((seed / 100) * width + offsetX * 0.3 + width) % width;
      const sy = (((i * 53 + 19) % 100) / 100) * horizonYpx * 0.85;
      const twinkle = 0.4 + 0.6 * Math.abs(Math.sin(timeSec * 1.4 + i * 1.7));
      ctx.fillStyle = hexWithAlpha(light.keyLightHex, twinkle * 0.75);
      if (typeof ctx.fillRect === 'function') {
        ctx.fillRect(sx, sy, 2, 2);
      }
    }
  }
}

function renderFarAndMidPlanes(
  ctx: CanvasRenderingContext2D,
  spec: WorldSet25DSpec,
  profile: StyleDnaWorldProfile,
  width: number,
  height: number,
  horizonYpx: number,
  farOffX: number,
  midOffX: number,
  timeSec: number
): void {
  if (
    typeof ctx.beginPath !== 'function' ||
    typeof ctx.moveTo !== 'function' ||
    typeof ctx.lineTo !== 'function' ||
    typeof ctx.fill !== 'function'
  ) {
    return;
  }

  const light = profile.lighting;
  const farColor = mixHex(light.skyBottom, light.ambientHex, 0.68);
  const midColor = mixHex(light.groundBase, light.ambientHex, 0.52);

  // Z1_far silhouettes tailored by category
  ctx.fillStyle = farColor;
  if (spec.category === 'urban' || spec.id === 'concert-stage') {
    const blockCount = 10;
    const blockW = (width * 1.4) / blockCount;
    for (let i = 0; i < blockCount; i++) {
      const bh = height * (0.14 + ((i * 37) % 19) * 0.011);
      const bx = -width * 0.2 + i * blockW + farOffX;
      if (typeof ctx.fillRect === 'function') {
        ctx.fillRect(bx, horizonYpx - bh, blockW * 0.88, bh + 4);
      }
    }
  } else if (spec.category === 'interior') {
    // Back interior wall + sunlit window bay
    if (typeof ctx.fillRect === 'function') {
      ctx.fillRect(0, 0, width, horizonYpx + 2);
      ctx.fillStyle = hexWithAlpha(light.horizonGlow, 0.55);
      const winW = width * 0.26;
      const winH = horizonYpx * 0.46;
      ctx.fillRect(width * 0.37 + farOffX * 0.5, horizonYpx * 0.22, winW, winH);
    }
  } else {
    // Rolling mountains / canyon mesas / forest horizon
    ctx.beginPath();
    ctx.moveTo(-width * 0.2, horizonYpx + 4);
    const steps = 8;
    for (let i = 0; i <= steps; i++) {
      const px = -width * 0.2 + (i / steps) * width * 1.4 + farOffX;
      const ridgeH =
        spec.id === 'canyon-chase'
          ? height * (i % 2 === 0 ? 0.2 : 0.11)
          : height * (0.11 + Math.sin(i * 1.3 + 0.5) * 0.06);
      ctx.lineTo(px, horizonYpx - ridgeH);
    }
    ctx.lineTo(width * 1.25, horizonYpx + 4);
    if (typeof ctx.closePath === 'function') ctx.closePath();
    ctx.fill();
    drawOptionalInkStroke(ctx, profile, 0.3);
  }

  // Z2_mid architectural / nature elements
  ctx.fillStyle = midColor;
  if (spec.category === 'nature') {
    const treeCount = 7;
    for (let i = 0; i < treeCount; i++) {
      const tx = ((i + 0.4) / treeCount) * width + midOffX;
      const sway = Math.sin(timeSec * 1.2 + i) * 3;
      const trunkH = height * (0.16 + (i % 3) * 0.05);
      if (typeof ctx.fillRect === 'function') {
        ctx.fillRect(tx - 6, horizonYpx - trunkH, 12, trunkH + 4);
      }
      if (typeof ctx.arc === 'function') {
        ctx.beginPath();
        ctx.arc(tx + sway, horizonYpx - trunkH, height * 0.065, 0, Math.PI * 2);
        ctx.fill();
        drawOptionalInkStroke(ctx, profile, 0.42);
      }
    }
  } else {
    const pillarCount = 6;
    for (let i = 0; i < pillarCount; i++) {
      const px = ((i + 0.35) / pillarCount) * width + midOffX;
      const ph = height * (0.24 + (i % 2) * 0.08);
      const pw = width * 0.11;
      if (typeof ctx.fillRect === 'function') {
        ctx.fillRect(px - pw * 0.5, horizonYpx - ph, pw, ph + 4);
      }
    }
  }
}

function renderGroundAndStagePlanes(
  ctx: CanvasRenderingContext2D,
  spec: WorldSet25DSpec,
  profile: StyleDnaWorldProfile,
  width: number,
  height: number,
  horizonYpx: number,
  groundOffX: number,
  stageOffX: number,
  timeSec: number
): void {
  const light = profile.lighting;
  const floorH = Math.max(1, height - horizonYpx);

  fillLinearGradientOrSolid(
    ctx,
    0,
    horizonYpx,
    0,
    height,
    [
      [0, light.groundAccent],
      [0.35, light.groundBase],
      [1, mixHex(light.groundBase, '#0b0c12', 0.28)],
    ],
    0,
    horizonYpx,
    width,
    floorH
  );

  // Perspective floor lines / material texture
  if (
    typeof ctx.beginPath === 'function' &&
    typeof ctx.moveTo === 'function' &&
    typeof ctx.lineTo === 'function' &&
    typeof ctx.stroke === 'function'
  ) {
    ctx.strokeStyle = hexWithAlpha(
      profile.mode === 'mode-a-harmonized' ? profile.inkColor : light.keyLightHex,
      spec.floorMaterial === 'hallway-tile' || spec.floorMaterial === 'wood-parquet' ? 0.22 : 0.14
    );
    ctx.lineWidth = Math.max(1, profile.inkLineWeightPx * 0.5 || 1);
    const vanishX = width * 0.5 + groundOffX * 0.4;
    for (let i = -4; i <= 4; i++) {
      ctx.beginPath();
      ctx.moveTo(vanishX + i * width * 0.06, horizonYpx);
      ctx.lineTo(vanishX + i * width * 0.24, height);
      ctx.stroke();
    }
  }

  // Puddle specular sheen for wet materials
  if (spec.hasPuddles && typeof ctx.beginPath === 'function' && typeof ctx.arc === 'function') {
    const shimmer = 0.22 + 0.08 * Math.sin(timeSec * 2.2);
    ctx.fillStyle = hexWithAlpha(light.rimLightHex, shimmer);
    for (let i = 0; i < 3; i++) {
      const px = width * (0.24 + i * 0.26) + stageOffX * 0.7;
      const py = horizonYpx + floorH * (0.42 + (i % 2) * 0.2);
      ctx.beginPath();
      ctx.arc(px, py, width * 0.055, 0, Math.PI * 2);
      if (typeof ctx.fill === 'function') ctx.fill();
    }
  }

  // Z4_stage atmospheric horizon fog band
  if (light.fogDensity > 0.05) {
    fillLinearGradientOrSolid(
      ctx,
      0,
      horizonYpx - height * 0.08,
      0,
      horizonYpx + height * 0.12,
      [
        [0, hexWithAlpha(light.horizonGlow, 0)],
        [0.5, hexWithAlpha(light.horizonGlow, light.fogDensity * 0.45)],
        [1, hexWithAlpha(light.horizonGlow, 0)],
      ],
      0,
      horizonYpx - height * 0.08,
      width,
      height * 0.2
    );
  }

  // Mode A subtle paper tooth glaze
  if (profile.paperToothAlpha > 0.02 && typeof ctx.fillRect === 'function') {
    ctx.fillStyle = hexWithAlpha(light.keyLightHex, profile.paperToothAlpha * 0.22);
    ctx.fillRect(0, 0, width, height);
  }
}

function renderForegroundPlane(
  ctx: CanvasRenderingContext2D,
  spec: WorldSet25DSpec,
  profile: StyleDnaWorldProfile,
  width: number,
  height: number,
  fgOffX: number,
  fgOffY: number,
  timeSec: number
): void {
  const light = profile.lighting;
  const fgColor = mixHex(light.groundBase, '#090b12', 0.62);
  const sway = spec.category === 'nature' ? Math.sin(timeSec * 1.8) * 6 : 0;

  if (typeof ctx.fillRect === 'function') {
    // Left and right framing occluders with >=1.32x parallax
    const leftW = width * 0.095;
    const rightW = width * 0.085;
    ctx.fillStyle = hexWithAlpha(fgColor, 0.88);
    ctx.fillRect(-leftW * 0.35 + fgOffX + sway, height * 0.08 + fgOffY, leftW, height * 0.96);
    ctx.fillRect(
      width - rightW * 0.65 + fgOffX - sway * 0.7,
      height * 0.18 + fgOffY,
      rightW,
      height * 0.86
    );
  }

  // Subtle rim-light edge catch along foreground silhouettes
  if (typeof ctx.fillRect === 'function' && profile.characterRimBoost > 0.25) {
    ctx.fillStyle = hexWithAlpha(profile.rimLightHex, profile.characterRimBoost * 0.22);
    ctx.fillRect(width * 0.06 + fgOffX + sway, height * 0.08 + fgOffY, 3, height * 0.96);
  }
}

export function renderWorldSet25DLayerCanvas2D(
  ctx: CanvasRenderingContext2D,
  spec: WorldSet25DSpec,
  profile: StyleDnaWorldProfile,
  layerGroup: 'backdrop' | 'foreground',
  width: number,
  height: number,
  cameraPanX: number,
  cameraPanY: number,
  timeSec: number
): void {
  if (!ctx || !spec || !profile) return;
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return;

  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;
  const horizonYpx = clamp(spec.defaultHorizonY, 0.25, 0.8) * height;

  const findPlane = (id: WorldPlane25DId): WorldPlane25DSpec =>
    spec.planes.find((p) => p.id === id) ?? spec.planes[0];

  safeSave(ctx);
  try {
    if (layerGroup === 'backdrop') {
      const skyTf = computeWorldSetPlaneTransform(
        findPlane('Z0_sky'),
        cameraPanX,
        cameraPanY,
        1,
        width,
        height
      );
      const farTf = computeWorldSetPlaneTransform(
        findPlane('Z1_far'),
        cameraPanX,
        cameraPanY,
        1,
        width,
        height
      );
      const midTf = computeWorldSetPlaneTransform(
        findPlane('Z2_mid'),
        cameraPanX,
        cameraPanY,
        1,
        width,
        height
      );
      const groundTf = computeWorldSetPlaneTransform(
        findPlane('Z3_ground'),
        cameraPanX,
        cameraPanY,
        1,
        width,
        height
      );
      const stageTf = computeWorldSetPlaneTransform(
        findPlane('Z4_stage'),
        cameraPanX,
        cameraPanY,
        1,
        width,
        height
      );

      renderSkyPlane(
        ctx,
        spec,
        profile,
        width,
        height,
        horizonYpx,
        skyTf.offsetX,
        skyTf.offsetY,
        safeTime
      );
      renderFarAndMidPlanes(
        ctx,
        spec,
        profile,
        width,
        height,
        horizonYpx,
        farTf.offsetX,
        midTf.offsetX,
        safeTime
      );
      renderGroundAndStagePlanes(
        ctx,
        spec,
        profile,
        width,
        height,
        horizonYpx,
        groundTf.offsetX,
        stageTf.offsetX,
        safeTime
      );
    } else {
      const fgTf = computeWorldSetPlaneTransform(
        findPlane('Z5_foreground'),
        cameraPanX,
        cameraPanY,
        1,
        width,
        height
      );
      renderForegroundPlane(
        ctx,
        spec,
        profile,
        width,
        height,
        fgTf.offsetX,
        fgTf.offsetY,
        safeTime
      );
    }
  } finally {
    safeRestore(ctx);
  }
}

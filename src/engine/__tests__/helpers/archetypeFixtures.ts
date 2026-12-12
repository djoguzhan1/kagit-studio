import type { UniversalCreatureClass } from '../../conformingMeshEngine';

interface NodeFsLike {
  readFileSync: (filePath: string) => Uint8Array;
}

interface NodePathLike {
  resolve: (...segments: string[]) => string;
}

interface NodeZlibLike {
  inflateSync: (buf: Uint8Array) => Uint8Array;
}

interface NodeCryptoHashLike {
  update: (data: Uint8Array) => NodeCryptoHashLike;
  digest: (encoding: 'hex') => string;
}

interface NodeCryptoLike {
  createHash: (algorithm: 'sha256') => NodeCryptoHashLike;
}

const fsSpec = `node:${'fs'}`;
const pathSpec = `node:${'path'}`;
const zlibSpec = `node:${'zlib'}`;
const cryptoSpec = `node:${'crypto'}`;

const fsMod = (await import(/* @vite-ignore */ fsSpec)) as NodeFsLike & { default?: NodeFsLike };
const pathMod = (await import(/* @vite-ignore */ pathSpec)) as NodePathLike & {
  default?: NodePathLike;
};
const zlibMod = (await import(/* @vite-ignore */ zlibSpec)) as NodeZlibLike & {
  default?: NodeZlibLike;
};
const cryptoMod = (await import(/* @vite-ignore */ cryptoSpec)) as NodeCryptoLike & {
  default?: NodeCryptoLike;
};

const nodeFs: NodeFsLike = fsMod.default ?? fsMod;
const nodePath: NodePathLike = pathMod.default ?? pathMod;
const nodeZlib: NodeZlibLike = zlibMod.default ?? zlibMod;
const nodeCrypto: NodeCryptoLike = cryptoMod.default ?? cryptoMod;

// ============================================================================
// 1. ZERO-DEP PURE TYPESCRIPT PNG DECODER (`node:zlib` + PNG Spec)
// ============================================================================

export interface DecodedPngImage {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  bitDepth: number;
  colorType: number;
}

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;
const MAX_DECODED_PIXELS = 16_777_216;
const ADAM7_START_ROW = [0, 0, 4, 0, 2, 0, 1] as const;
const ADAM7_START_COL = [0, 4, 0, 2, 0, 1, 0] as const;
const ADAM7_ROW_STEP = [8, 8, 8, 4, 4, 2, 2] as const;
const ADAM7_COL_STEP = [8, 8, 4, 4, 2, 2, 1] as const;

function readUint32BE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3]) >>>
    0
  );
}

function readUint16BE(bytes: Uint8Array, offset: number): number {
  return ((bytes[offset] << 8) | bytes[offset + 1]) & 0xffff;
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function samplesPerPixelForColorType(colorType: number): number {
  switch (colorType) {
    case 0:
      return 1; // Grayscale
    case 2:
      return 3; // RGB
    case 3:
      return 1; // Indexed palette
    case 4:
      return 2; // Grayscale + Alpha
    case 6:
      return 4; // RGBA
    default:
      throw new Error(`Unsupported PNG colorType: ${colorType}`);
  }
}

function validatePngColorAndDepth(colorType: number, bitDepth: number): void {
  const allowed: Record<number, readonly number[]> = {
    0: [1, 2, 4, 8, 16],
    2: [8, 16],
    3: [1, 2, 4, 8],
    4: [8, 16],
    6: [8, 16],
  };
  const depths = allowed[colorType];
  if (!depths || !depths.includes(bitDepth)) {
    throw new Error(`Invalid PNG colorType=${colorType} / bitDepth=${bitDepth} combination`);
  }
}

function unfilterPngPass(
  raw: Uint8Array,
  rawOffset: number,
  passW: number,
  passH: number,
  bitDepth: number,
  spp: number
): { unfiltered: Uint8Array; nextOffset: number; stride: number } {
  const bitsPerPixel = bitDepth * spp;
  const stride = Math.ceil((passW * bitsPerPixel) / 8);
  const bpp = Math.max(1, Math.ceil(bitsPerPixel / 8));
  const neededBytes = passH * (1 + stride);
  if (rawOffset + neededBytes > raw.length) {
    throw new Error(
      `Truncated PNG scanline stream: need ${rawOffset + neededBytes}, got ${raw.length}`
    );
  }

  const unfiltered = new Uint8Array(passH * stride);
  let pos = rawOffset;
  let prevRowStart = -1;

  for (let y = 0; y < passH; y++) {
    const filterType = raw[pos++];
    const rowStart = y * stride;

    for (let i = 0; i < stride; i++) {
      const xByte = raw[pos + i];
      const left = i >= bpp ? unfiltered[rowStart + i - bpp] : 0;
      const up = prevRowStart >= 0 ? unfiltered[prevRowStart + i] : 0;
      const upLeft = prevRowStart >= 0 && i >= bpp ? unfiltered[prevRowStart + i - bpp] : 0;

      let recon: number;
      switch (filterType) {
        case 0:
          recon = xByte;
          break;
        case 1:
          recon = (xByte + left) & 0xff;
          break;
        case 2:
          recon = (xByte + up) & 0xff;
          break;
        case 3:
          recon = (xByte + ((left + up) >> 1)) & 0xff;
          break;
        case 4:
          recon = (xByte + paethPredictor(left, up, upLeft)) & 0xff;
          break;
        default:
          throw new Error(`Unsupported PNG scanline filter type: ${filterType}`);
      }
      unfiltered[rowStart + i] = recon;
    }

    pos += stride;
    prevRowStart = rowStart;
  }

  return { unfiltered, nextOffset: pos, stride };
}

function readSubByteSample(rowBytes: Uint8Array, rowOffset: number, px: number, bitDepth: number): number {
  if (bitDepth === 8) return rowBytes[rowOffset + px];
  if (bitDepth === 4) {
    const b = rowBytes[rowOffset + (px >> 1)];
    return (px & 1) === 0 ? (b >> 4) & 0x0f : b & 0x0f;
  }
  if (bitDepth === 2) {
    const b = rowBytes[rowOffset + (px >> 2)];
    const shift = 6 - (px & 3) * 2;
    return (b >> shift) & 0x03;
  }
  if (bitDepth === 1) {
    const b = rowBytes[rowOffset + (px >> 3)];
    const shift = 7 - (px & 7);
    return (b >> shift) & 0x01;
  }
  throw new Error(`Unsupported sub-byte bitDepth: ${bitDepth}`);
}

function decodePassRowsToRgba(
  unfiltered: Uint8Array,
  stride: number,
  passW: number,
  passH: number,
  width: number,
  colorType: number,
  bitDepth: number,
  plte: Uint8Array | null,
  trns: Uint8Array | null,
  startCol: number,
  startRow: number,
  colStep: number,
  rowStep: number,
  outRgba: Uint8ClampedArray
): void {
  const maxSubByteVal = bitDepth < 8 ? (1 << bitDepth) - 1 : 255;
  const trnsGray =
    colorType === 0 && trns && trns.length >= 2 ? readUint16BE(trns, 0) : -1;
  const trnsR = colorType === 2 && trns && trns.length >= 6 ? readUint16BE(trns, 0) : -1;
  const trnsG = colorType === 2 && trns && trns.length >= 6 ? readUint16BE(trns, 2) : -1;
  const trnsB = colorType === 2 && trns && trns.length >= 6 ? readUint16BE(trns, 4) : -1;

  for (let py = 0; py < passH; py++) {
    const rowOff = py * stride;
    const dstY = startRow + py * rowStep;
    const dstRowOff = dstY * width;

    for (let px = 0; px < passW; px++) {
      const dstX = startCol + px * colStep;
      const outIdx = (dstRowOff + dstX) * 4;

      if (colorType === 0) {
        let rawVal: number;
        let gray8: number;
        if (bitDepth === 16) {
          rawVal = readUint16BE(unfiltered, rowOff + px * 2);
          gray8 = rawVal >> 8;
        } else {
          rawVal = readSubByteSample(unfiltered, rowOff, px, bitDepth);
          gray8 = bitDepth === 8 ? rawVal : Math.round((rawVal * 255) / maxSubByteVal);
        }
        outRgba[outIdx] = gray8;
        outRgba[outIdx + 1] = gray8;
        outRgba[outIdx + 2] = gray8;
        outRgba[outIdx + 3] = trnsGray >= 0 && rawVal === trnsGray ? 0 : 255;
      } else if (colorType === 2) {
        if (bitDepth === 16) {
          const base = rowOff + px * 6;
          const r16 = readUint16BE(unfiltered, base);
          const g16 = readUint16BE(unfiltered, base + 2);
          const b16 = readUint16BE(unfiltered, base + 4);
          outRgba[outIdx] = r16 >> 8;
          outRgba[outIdx + 1] = g16 >> 8;
          outRgba[outIdx + 2] = b16 >> 8;
          outRgba[outIdx + 3] =
            trnsR >= 0 && r16 === trnsR && g16 === trnsG && b16 === trnsB ? 0 : 255;
        } else {
          const base = rowOff + px * 3;
          const r = unfiltered[base];
          const g = unfiltered[base + 1];
          const b = unfiltered[base + 2];
          outRgba[outIdx] = r;
          outRgba[outIdx + 1] = g;
          outRgba[outIdx + 2] = b;
          outRgba[outIdx + 3] =
            trnsR >= 0 && r === trnsR && g === trnsG && b === trnsB ? 0 : 255;
        }
      } else if (colorType === 3) {
        if (!plte) throw new Error('Indexed PNG missing PLTE chunk');
        const idx = readSubByteSample(unfiltered, rowOff, px, bitDepth);
        const pOff = idx * 3;
        if (pOff + 2 >= plte.length) {
          throw new Error(`PNG palette index ${idx} out of bounds`);
        }
        outRgba[outIdx] = plte[pOff];
        outRgba[outIdx + 1] = plte[pOff + 1];
        outRgba[outIdx + 2] = plte[pOff + 2];
        outRgba[outIdx + 3] = trns && idx < trns.length ? trns[idx] : 255;
      } else if (colorType === 4) {
        if (bitDepth === 16) {
          const base = rowOff + px * 4;
          const gray = unfiltered[base];
          const alpha = unfiltered[base + 2];
          outRgba[outIdx] = gray;
          outRgba[outIdx + 1] = gray;
          outRgba[outIdx + 2] = gray;
          outRgba[outIdx + 3] = alpha;
        } else {
          const base = rowOff + px * 2;
          const gray = unfiltered[base];
          const alpha = unfiltered[base + 1];
          outRgba[outIdx] = gray;
          outRgba[outIdx + 1] = gray;
          outRgba[outIdx + 2] = gray;
          outRgba[outIdx + 3] = alpha;
        }
      } else {
        // Color Type 6 (RGBA)
        if (bitDepth === 16) {
          const base = rowOff + px * 8;
          outRgba[outIdx] = unfiltered[base];
          outRgba[outIdx + 1] = unfiltered[base + 2];
          outRgba[outIdx + 2] = unfiltered[base + 4];
          outRgba[outIdx + 3] = unfiltered[base + 6];
        } else {
          const base = rowOff + px * 4;
          outRgba[outIdx] = unfiltered[base];
          outRgba[outIdx + 1] = unfiltered[base + 1];
          outRgba[outIdx + 2] = unfiltered[base + 2];
          outRgba[outIdx + 3] = unfiltered[base + 3];
        }
      }
    }
  }
}

/**
 * Pure TypeScript PNG decoder using `node:zlib.inflateSync` (0 external npm deps).
 * Supports non-interlaced & Adam7 interlaced PNGs across Color Types 0 (Gray),
 * 2 (RGB), 3 (Indexed PLTE + tRNS), 4 (Gray+Alpha), and 6 (RGBA) with PNG
 * scanline unfiltering (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth).
 */
export function decodePngBufferToRgba(bytes: Uint8Array): DecodedPngImage {
  if (bytes.length < 33) {
    throw new Error(`Invalid PNG buffer: length ${bytes.length} is too short`);
  }
  for (let i = 0; i < PNG_SIGNATURE.length; i++) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      throw new Error('Invalid PNG signature');
    }
  }

  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  let sawIhdr = false;
  let sawIend = false;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idatChunks: Uint8Array[] = [];
  let idatTotalBytes = 0;

  while (offset + 12 <= bytes.length) {
    const chunkLen = readUint32BE(bytes, offset);
    const chunkType = String.fromCharCode(
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7]
    );
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkLen;
    if (dataEnd + 4 > bytes.length) {
      throw new Error(`Truncated PNG chunk ${chunkType}`);
    }

    if (chunkType === 'IHDR') {
      if (chunkLen !== 13) throw new Error(`Invalid IHDR length: ${chunkLen}`);
      width = readUint32BE(bytes, dataStart);
      height = readUint32BE(bytes, dataStart + 4);
      bitDepth = bytes[dataStart + 8];
      colorType = bytes[dataStart + 9];
      const compression = bytes[dataStart + 10];
      const filterMethod = bytes[dataStart + 11];
      interlace = bytes[dataStart + 12];

      if (width <= 0 || height <= 0 || width * height > MAX_DECODED_PIXELS) {
        throw new Error(`Invalid PNG dimensions: ${width}x${height}`);
      }
      if (compression !== 0 || filterMethod !== 0) {
        throw new Error(`Unsupported PNG compression/filter: ${compression}/${filterMethod}`);
      }
      if (interlace !== 0 && interlace !== 1) {
        throw new Error(`Unsupported PNG interlace method: ${interlace}`);
      }
      validatePngColorAndDepth(colorType, bitDepth);
      sawIhdr = true;
    } else if (chunkType === 'PLTE') {
      if (chunkLen % 3 !== 0) throw new Error(`Invalid PLTE length: ${chunkLen}`);
      plte = bytes.subarray(dataStart, dataEnd);
    } else if (chunkType === 'tRNS') {
      trns = bytes.subarray(dataStart, dataEnd);
    } else if (chunkType === 'IDAT') {
      const slice = bytes.subarray(dataStart, dataEnd);
      idatChunks.push(slice);
      idatTotalBytes += slice.length;
    } else if (chunkType === 'IEND') {
      sawIend = true;
      break;
    }

    offset = dataEnd + 4;
  }

  if (!sawIhdr || !sawIend || idatTotalBytes === 0) {
    throw new Error('Malformed PNG: missing IHDR, IDAT, or IEND chunk');
  }

  const compressed = new Uint8Array(idatTotalBytes);
  let cOff = 0;
  for (let i = 0; i < idatChunks.length; i++) {
    compressed.set(idatChunks[i], cOff);
    cOff += idatChunks[i].length;
  }

  const raw = new Uint8Array(nodeZlib.inflateSync(compressed));
  const spp = samplesPerPixelForColorType(colorType);
  const rgba = new Uint8ClampedArray(width * height * 4);

  if (interlace === 0) {
    const { unfiltered, stride } = unfilterPngPass(raw, 0, width, height, bitDepth, spp);
    decodePassRowsToRgba(
      unfiltered,
      stride,
      width,
      height,
      width,
      colorType,
      bitDepth,
      plte,
      trns,
      0,
      0,
      1,
      1,
      rgba
    );
  } else {
    let rawPos = 0;
    for (let pass = 0; pass < 7; pass++) {
      const sCol = ADAM7_START_COL[pass];
      const sRow = ADAM7_START_ROW[pass];
      const cStep = ADAM7_COL_STEP[pass];
      const rStep = ADAM7_ROW_STEP[pass];
      const passW = width > sCol ? Math.floor((width - sCol + cStep - 1) / cStep) : 0;
      const passH = height > sRow ? Math.floor((height - sRow + rStep - 1) / rStep) : 0;
      if (passW === 0 || passH === 0) continue;

      const { unfiltered, nextOffset, stride } = unfilterPngPass(
        raw,
        rawPos,
        passW,
        passH,
        bitDepth,
        spp
      );
      rawPos = nextOffset;
      decodePassRowsToRgba(
        unfiltered,
        stride,
        passW,
        passH,
        width,
        colorType,
        bitDepth,
        plte,
        trns,
        sCol,
        sRow,
        cStep,
        rStep,
        rgba
      );
    }
  }

  return { width, height, rgba, bitDepth, colorType };
}

let cachedSampleHero: DecodedPngImage | null = null;

/**
 * Loads, decodes, and memoizes `public/assets/sample-hero.png` once per process,
 * returning a fresh `Uint8ClampedArray` clone so caller mutations never poison cache.
 */
export function loadSampleHeroRgba(): DecodedPngImage {
  if (!cachedSampleHero) {
    const heroPath = nodePath.resolve('public', 'assets', 'sample-hero.png');
    const fileBytes = nodeFs.readFileSync(heroPath);
    cachedSampleHero = decodePngBufferToRgba(
      new Uint8Array(fileBytes.buffer, fileBytes.byteOffset, fileBytes.byteLength)
    );
  }
  return {
    width: cachedSampleHero.width,
    height: cachedSampleHero.height,
    rgba: new Uint8ClampedArray(cachedSampleHero.rgba),
    bitDepth: cachedSampleHero.bitDepth,
    colorType: cachedSampleHero.colorType,
  };
}

export function sha256Hex(bytes: Uint8Array): string {
  return nodeCrypto.createHash('sha256').update(bytes).digest('hex');
}

// ============================================================================
// 2. CANONICAL A1–A10 ARCHETYPE CONTRACT & STARTER PACK SPECS
// ============================================================================

export type ArchetypeFixtureId =
  | 'A1_baron_real'
  | 'A1_baron_synth'
  | 'A2_anime_bangs'
  | 'A3_robot_visor'
  | 'A4_bird_beak'
  | 'A5_quadruped_snout'
  | 'A6_stick_open_head'
  | 'A7_flowing_dress'
  | 'A8_open_mouth_kid'
  | 'A9_glasses_scarf'
  | 'A10_watercolor_faceless';

export type ArchetypeCode = 'A1' | 'A2' | 'A3' | 'A4' | 'A5' | 'A6' | 'A7' | 'A8' | 'A9' | 'A10';

export type PaperVariantKind = 'white' | 'gray-ruled' | 'blue-ruled' | 'wood-desk';

export interface ArchetypeFixture {
  readonly id: ArchetypeFixtureId;
  readonly archetypeCode: ArchetypeCode;
  readonly label: string;
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8ClampedArray;
  readonly expectedCreatureClass: UniversalCreatureClass;
  readonly expectedIsRigidMechanical: boolean;
  readonly expectedIsRobedHumanoid: boolean;
  readonly expectedTransparentLineart: boolean;
  readonly expectedMouthMode:
    | 'A_closed_line'
    | 'B_open_cavity'
    | 'C_none_or_occluded'
    | 'D_custom_sheet';
  readonly starterPackSlug: string;
  readonly makeOnPaperVariant?: (paperKind: PaperVariantKind) => Uint8ClampedArray;
}

export const ALL_ARCHETYPE_CODES = [
  'A1',
  'A2',
  'A3',
  'A4',
  'A5',
  'A6',
  'A7',
  'A8',
  'A9',
  'A10',
] as const;

export interface StarterPackArchetypeSpec {
  readonly archetypeCode: ArchetypeCode;
  readonly canonicalFixtureId: ArchetypeFixtureId;
  readonly starterPackSlug: string;
  readonly displayNameEn: string;
  readonly displayNameTr: string;
  readonly expectedCreatureClass: UniversalCreatureClass;
}

export const STARTER_PACK_ARCHETYPE_SPECS: readonly StarterPackArchetypeSpec[] = [
  {
    archetypeCode: 'A1',
    canonicalFixtureId: 'A1_baron_real',
    starterPackSlug: 'baron',
    displayNameEn: 'Horned Baron',
    displayNameTr: 'Şapkalı Baron',
    expectedCreatureClass: 'humanoid',
  },
  {
    archetypeCode: 'A2',
    canonicalFixtureId: 'A2_anime_bangs',
    starterPackSlug: 'anime-star',
    displayNameEn: 'Anime Star',
    displayNameTr: 'Anime Yıldız',
    expectedCreatureClass: 'humanoid',
  },
  {
    archetypeCode: 'A3',
    canonicalFixtureId: 'A3_robot_visor',
    starterPackSlug: 'robo-bot',
    displayNameEn: 'Robo Bot',
    displayNameTr: 'Robo Bot',
    expectedCreatureClass: 'humanoid',
  },
  {
    archetypeCode: 'A4',
    canonicalFixtureId: 'A4_bird_beak',
    starterPackSlug: 'pip-duck',
    displayNameEn: 'Pip Duck',
    displayNameTr: 'Pip Ördek',
    expectedCreatureClass: 'avian_winged',
  },
  {
    archetypeCode: 'A5',
    canonicalFixtureId: 'A5_quadruped_snout',
    starterPackSlug: 'barko-pup',
    displayNameEn: 'Barko Pup',
    displayNameTr: 'Barko Köpüş',
    expectedCreatureClass: 'quadruped',
  },
  {
    archetypeCode: 'A6',
    canonicalFixtureId: 'A6_stick_open_head',
    starterPackSlug: 'line-kid',
    displayNameEn: 'Line Kid',
    displayNameTr: 'Çizgi Çocuk',
    expectedCreatureClass: 'humanoid',
  },
  {
    archetypeCode: 'A7',
    canonicalFixtureId: 'A7_flowing_dress',
    starterPackSlug: 'bella-robe',
    displayNameEn: 'Bella Robe',
    displayNameTr: 'Bella Elbise',
    expectedCreatureClass: 'humanoid',
  },
  {
    archetypeCode: 'A8',
    canonicalFixtureId: 'A8_open_mouth_kid',
    starterPackSlug: 'milo-smile',
    displayNameEn: 'Milo Smile',
    displayNameTr: 'Gülen Milo',
    expectedCreatureClass: 'humanoid',
  },
  {
    archetypeCode: 'A9',
    canonicalFixtureId: 'A9_glasses_scarf',
    starterPackSlug: 'prof-scarf',
    displayNameEn: 'Prof Scarf',
    displayNameTr: 'Atkılı Profesör',
    expectedCreatureClass: 'humanoid',
  },
  {
    archetypeCode: 'A10',
    canonicalFixtureId: 'A10_watercolor_faceless',
    starterPackSlug: 'ink-blob',
    displayNameEn: 'Ink Blob',
    displayNameTr: 'Suluboya Leke',
    expectedCreatureClass: 'amorphous_vehicle',
  },
] as const;

// ============================================================================
// 3. DETERMINISTIC PIXEL DRAWING PRIMITIVES (0 Math.random())
// ============================================================================

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function setPx(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x: number,
  y: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const ix = Math.round(x);
  const iy = Math.round(y);
  if (ix < 0 || ix >= w || iy < 0 || iy >= h) return;
  const o = (iy * w + ix) * 4;
  rgba[o] = clampByte(r);
  rgba[o + 1] = clampByte(g);
  rgba[o + 2] = clampByte(b);
  rgba[o + 3] = clampByte(a);
}

function blendPx(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x: number,
  y: number,
  r: number,
  g: number,
  b: number,
  a: number
): void {
  const ix = Math.round(x);
  const iy = Math.round(y);
  if (ix < 0 || ix >= w || iy < 0 || iy >= h || a <= 0) return;
  const o = (iy * w + ix) * 4;
  const srcA = Math.min(255, Math.max(0, a)) / 255;
  const dstA = rgba[o + 3] / 255;
  const outA = srcA + dstA * (1 - srcA);
  if (outA <= 1e-6) return;
  rgba[o] = clampByte((r * srcA + rgba[o] * dstA * (1 - srcA)) / outA);
  rgba[o + 1] = clampByte((g * srcA + rgba[o + 1] * dstA * (1 - srcA)) / outA);
  rgba[o + 2] = clampByte((b * srcA + rgba[o + 2] * dstA * (1 - srcA)) / outA);
  rgba[o + 3] = clampByte(outA * 255);
}

function fillRect(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const ix0 = Math.max(0, Math.floor(Math.min(x0, x1)));
  const ix1 = Math.min(w - 1, Math.ceil(Math.max(x0, x1)));
  const iy0 = Math.max(0, Math.floor(Math.min(y0, y1)));
  const iy1 = Math.min(h - 1, Math.ceil(Math.max(y0, y1)));
  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      setPx(rgba, w, h, x, y, r, g, b, a);
    }
  }
}

function strokeRect(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  thickness: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const t = Math.max(1, Math.round(thickness));
  fillRect(rgba, w, h, x0, y0, x1, y0 + t - 1, r, g, b, a);
  fillRect(rgba, w, h, x0, y1 - t + 1, x1, y1, r, g, b, a);
  fillRect(rgba, w, h, x0, y0, x0 + t - 1, y1, r, g, b, a);
  fillRect(rgba, w, h, x1 - t + 1, y0, x1, y1, r, g, b, a);
}

function fillEllipse(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const irx = Math.max(1, rx);
  const iry = Math.max(1, ry);
  const x0 = Math.max(0, Math.floor(cx - irx));
  const x1 = Math.min(w - 1, Math.ceil(cx + irx));
  const y0 = Math.max(0, Math.floor(cy - iry));
  const y1 = Math.min(h - 1, Math.ceil(cy + iry));
  for (let y = y0; y <= y1; y++) {
    const dy = (y - cy) / iry;
    for (let x = x0; x <= x1; x++) {
      const dx = (x - cx) / irx;
      if (dx * dx + dy * dy <= 1) {
        setPx(rgba, w, h, x, y, r, g, b, a);
      }
    }
  }
}

function strokeEllipse(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  thickness: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const half = Math.max(0.5, thickness * 0.5);
  const x0 = Math.max(0, Math.floor(cx - rx - half - 1));
  const x1 = Math.min(w - 1, Math.ceil(cx + rx + half + 1));
  const y0 = Math.max(0, Math.floor(cy - ry - half - 1));
  const y1 = Math.min(h - 1, Math.ceil(cy + ry + half + 1));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const nx = (x - cx) / Math.max(1, rx);
      const ny = (y - cy) / Math.max(1, ry);
      const dist = Math.hypot(nx, ny);
      const approxPxDist = Math.abs(dist - 1) * Math.min(rx, ry);
      if (approxPxDist <= half) {
        setPx(rgba, w, h, x, y, r, g, b, a);
      }
    }
  }
}

function drawCapsule(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  const rad = Math.max(0.5, radius);
  const minX = Math.max(0, Math.floor(Math.min(x0, x1) - rad - 1));
  const maxX = Math.min(w - 1, Math.ceil(Math.max(x0, x1) + rad + 1));
  const minY = Math.max(0, Math.floor(Math.min(y0, y1) - rad - 1));
  const maxY = Math.min(h - 1, Math.ceil(Math.max(y0, y1) + rad + 1));
  const dx = x1 - x0;
  const dy = y1 - y0;
  const lenSq = dx * dx + dy * dy;
  const rSq = rad * rad;
  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      const t = lenSq > 1e-6 ? Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / lenSq)) : 0;
      const px = x0 + t * dx;
      const py = y0 + t * dy;
      const distSq = (x - px) * (x - px) + (y - py) * (y - py);
      if (distSq <= rSq) {
        setPx(rgba, w, h, x, y, r, g, b, a);
      }
    }
  }
}

function drawCrispLine1px(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  let ix0 = Math.round(x0);
  let iy0 = Math.round(y0);
  const ix1 = Math.round(x1);
  const iy1 = Math.round(y1);
  const dx = Math.abs(ix1 - ix0);
  const sx = ix0 < ix1 ? 1 : -1;
  const dy = -Math.abs(iy1 - iy0);
  const sy = iy0 < iy1 ? 1 : -1;
  let err = dx + dy;
  while (true) {
    setPx(rgba, w, h, ix0, iy0, r, g, b, a);
    if (ix0 === ix1 && iy0 === iy1) break;
    const e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      ix0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      iy0 += sy;
    }
  }
}

function fillPolygon(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  pts: ReadonlyArray<readonly [number, number]>,
  r: number,
  g: number,
  b: number,
  a = 255
): void {
  if (pts.length < 3) return;
  let minX = w;
  let maxX = 0;
  let minY = h;
  let maxY = 0;
  for (const [px, py] of pts) {
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }
  const ix0 = Math.max(0, Math.floor(minX));
  const ix1 = Math.min(w - 1, Math.ceil(maxX));
  const iy0 = Math.max(0, Math.floor(minY));
  const iy1 = Math.min(h - 1, Math.ceil(maxY));
  for (let y = iy0; y <= iy1; y++) {
    const sy = y + 0.5;
    for (let x = ix0; x <= ix1; x++) {
      const sx = x + 0.5;
      let inside = false;
      for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
        const [xi, yi] = pts[i];
        const [xj, yj] = pts[j];
        const intersect =
          yi > sy !== yj > sy && sx < ((xj - xi) * (sy - yi)) / (yj - yi + 1e-9) + xi;
        if (intersect) inside = !inside;
      }
      if (inside) {
        setPx(rgba, w, h, x, y, r, g, b, a);
      }
    }
  }
}

function drawOutlinedEllipse(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  fill: readonly [number, number, number],
  outline: readonly [number, number, number] = [24, 24, 28],
  thickness = 2.4
): void {
  fillEllipse(rgba, w, h, cx, cy, rx, ry, fill[0], fill[1], fill[2], 255);
  strokeEllipse(rgba, w, h, cx, cy, rx, ry, thickness, outline[0], outline[1], outline[2], 255);
}

function drawOutlinedCapsule(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  fill: readonly [number, number, number],
  outline: readonly [number, number, number] = [24, 24, 28],
  border = 2
): void {
  drawCapsule(rgba, w, h, x0, y0, x1, y1, radius + border, outline[0], outline[1], outline[2], 255);
  drawCapsule(rgba, w, h, x0, y0, x1, y1, radius, fill[0], fill[1], fill[2], 255);
}

// ============================================================================
// 4. DETERMINISTIC PAPER / NOTEBOOK / WOOD-DESK COMPOSITOR
// ============================================================================

function deterministicGrain(x: number, y: number): number {
  const h = ((x * 73856093) ^ (y * 19349663)) >>> 0;
  return ((h % 5) - 2);
}

function composeOnPaperVariant(
  fgRgba: Uint8ClampedArray,
  w: number,
  h: number,
  paperKind: PaperVariantKind
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(w * h * 4);
  const marginX = Math.round(w * 0.12);
  const marginY = Math.round(h * 0.12);

  for (let y = 0; y < h; y++) {
    const isRowRule = y >= 18 && y <= h - 18 && y % 22 === 0;
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      const g = deterministicGrain(x, y);
      let bgR = 248 + g;
      let bgG = 247 + g;
      let bgB = 243 + g;

      if (paperKind === 'gray-ruled') {
        if (isRowRule) {
          bgR = 184;
          bgG = 188;
          bgB = 194;
        }
      } else if (paperKind === 'blue-ruled') {
        if (x === marginX && y > 4 && y < h - 4) {
          bgR = 224;
          bgG = 148;
          bgB = 148;
        } else if (isRowRule) {
          bgR = 176;
          bgG = 198;
          bgB = 234;
        }
      } else if (paperKind === 'wood-desk') {
        const onInnerSheet =
          x >= marginX && x < w - marginX && y >= marginY && y < h - marginY;
        if (!onInnerSheet) {
          const woodWave = Math.round(Math.sin(y * 0.28 + Math.sin(x * 0.04) * 2.2) * 10);
          bgR = 166 + woodWave + g;
          bgG = 122 + Math.round(woodWave * 0.75) + g;
          bgB = 82 + Math.round(woodWave * 0.5) + g;
        }
      }

      out[o] = clampByte(bgR);
      out[o + 1] = clampByte(bgG);
      out[o + 2] = clampByte(bgB);
      out[o + 3] = 255;

      const fgA = fgRgba[o + 3] / 255;
      if (fgA > 0) {
        out[o] = clampByte(fgRgba[o] * fgA + out[o] * (1 - fgA));
        out[o + 1] = clampByte(fgRgba[o + 1] * fgA + out[o + 1] * (1 - fgA));
        out[o + 2] = clampByte(fgRgba[o + 2] * fgA + out[o + 2] * (1 - fgA));
      }
    }
  }

  return out;
}

// ============================================================================
// 5. DETERMINISTIC A1–A10 ARCHETYPE BUILDERS
// ============================================================================

function buildA1BaronSynth(w = 240, h = 300): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const ink: readonly [number, number, number] = [24, 24, 28];
  const skin: readonly [number, number, number] = [238, 198, 166];
  const coat: readonly [number, number, number] = [68, 86, 134];
  const pants: readonly [number, number, number] = [56, 60, 74];
  const hat: readonly [number, number, number] = [44, 44, 52];

  // Legs + boots (wide stance so torso/legs are clear)
  drawOutlinedCapsule(rgba, w, h, cx - 22, 185, cx - 26, 258, 10, pants, ink);
  drawOutlinedCapsule(rgba, w, h, cx + 22, 185, cx + 26, 258, 10, pants, ink);
  drawOutlinedEllipse(rgba, w, h, cx - 30, 266, 16, 9, [38, 34, 34], ink);
  drawOutlinedEllipse(rgba, w, h, cx + 30, 266, 16, 9, [38, 34, 34], ink);

  // Arms + handheld cane on right
  drawOutlinedCapsule(rgba, w, h, cx - 34, 128, cx - 64, 178, 9, coat, ink);
  drawOutlinedEllipse(rgba, w, h, cx - 68, 184, 9, 9, skin, ink);
  drawOutlinedCapsule(rgba, w, h, cx + 34, 128, cx + 62, 174, 9, coat, ink);
  drawOutlinedEllipse(rgba, w, h, cx + 66, 180, 9, 9, skin, ink);
  drawCapsule(rgba, w, h, cx + 70, 176, cx + 76, 268, 3, ink[0], ink[1], ink[2], 255);
  drawCapsule(rgba, w, h, cx + 70, 176, cx + 76, 268, 2, 120, 78, 40, 255);

  // Coat torso
  drawOutlinedEllipse(rgba, w, h, cx, 154, 36, 42, coat, ink);
  // Head + mustache + eyes + mouth
  drawOutlinedEllipse(rgba, w, h, cx, 92, 30, 30, skin, ink);
  fillEllipse(rgba, w, h, cx - 10, 86, 4, 5, 24, 24, 28);
  fillEllipse(rgba, w, h, cx + 10, 86, 4, 5, 24, 24, 28);
  // Mustache
  fillEllipse(rgba, w, h, cx - 8, 98, 10, 4, 58, 42, 32);
  fillEllipse(rgba, w, h, cx + 8, 98, 10, 4, 58, 42, 32);
  drawCapsule(rgba, w, h, cx - 9, 106, cx + 9, 106, 2, 24, 24, 28);

  // Horned top hat
  fillPolygon(rgba, w, h, [[cx - 26, 68], [cx - 42, 42], [cx - 18, 56]], 210, 170, 95);
  fillPolygon(rgba, w, h, [[cx + 26, 68], [cx + 42, 42], [cx + 18, 56]], 210, 170, 95);
  fillRect(rgba, w, h, cx - 34, 62, cx + 34, 70, hat[0], hat[1], hat[2]);
  fillRect(rgba, w, h, cx - 22, 34, cx + 22, 64, hat[0], hat[1], hat[2]);
  strokeRect(rgba, w, h, cx - 22, 34, cx + 22, 64, 2, ink[0], ink[1], ink[2]);

  return rgba;
}

function buildA2AnimeBangs(w = 240, h = 320): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const ink: readonly [number, number, number] = [28, 24, 38];
  const skin: readonly [number, number, number] = [252, 224, 206];
  const hair: readonly [number, number, number] = [66, 46, 108];
  const outfit: readonly [number, number, number] = [74, 134, 198];

  // Legs
  drawOutlinedCapsule(rgba, w, h, cx - 18, 206, cx - 22, 286, 8, skin, ink);
  drawOutlinedCapsule(rgba, w, h, cx + 18, 206, cx + 22, 286, 8, skin, ink);
  drawOutlinedEllipse(rgba, w, h, cx - 24, 292, 13, 8, [54, 48, 76], ink);
  drawOutlinedEllipse(rgba, w, h, cx + 24, 292, 13, 8, [54, 48, 76], ink);

  // Arms
  drawOutlinedCapsule(rgba, w, h, cx - 28, 146, cx - 58, 198, 7, skin, ink);
  drawOutlinedCapsule(rgba, w, h, cx + 28, 146, cx + 58, 198, 7, skin, ink);

  // Sailor tunic + skirt
  fillPolygon(
    rgba,
    w,
    h,
    [
      [cx - 26, 136],
      [cx + 26, 136],
      [cx + 34, 214],
      [cx - 34, 214],
    ],
    outfit[0],
    outfit[1],
    outfit[2]
  );
  drawCapsule(rgba, w, h, cx - 26, 136, cx + 26, 136, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx - 34, 214, cx + 34, 214, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx - 26, 136, cx - 34, 214, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx + 26, 136, cx + 34, 214, 2, ink[0], ink[1], ink[2]);

  // Neck + back hair silhouette
  drawOutlinedEllipse(rgba, w, h, cx, 78, 42, 46, hair, ink);
  // Face
  drawOutlinedEllipse(rgba, w, h, cx, 88, 34, 36, skin, ink);

  // Large anime sclera + iris + bright catchlights (r >= 14px)
  for (const side of [-1, 1] as const) {
    const ex = cx + side * 16;
    const ey = 90;
    fillEllipse(rgba, w, h, ex, ey, 11, 15, 252, 252, 255);
    strokeEllipse(rgba, w, h, ex, ey, 11, 15, 2, ink[0], ink[1], ink[2]);
    fillEllipse(rgba, w, h, ex, ey + 1, 8, 11, 68, 112, 214);
    fillEllipse(rgba, w, h, ex, ey + 2, 4, 5, 22, 26, 48);
    // Catchlights (lum > 235)
    fillEllipse(rgba, w, h, ex - 3, ey - 5, 3, 3, 255, 255, 255);
    fillEllipse(rgba, w, h, ex + 3, ey + 4, 2, 2, 250, 250, 255);
  }

  // Front hair bangs overlapping brow & upper eyelid
  fillPolygon(
    rgba,
    w,
    h,
    [
      [cx - 38, 72],
      [cx - 24, 42],
      [cx + 24, 42],
      [cx + 38, 72],
      [cx + 22, 82],
      [cx + 12, 66],
      [cx + 2, 84],
      [cx - 8, 66],
      [cx - 20, 82],
    ],
    hair[0],
    hair[1],
    hair[2]
  );

  // Delicate small mouth slit
  drawCapsule(rgba, w, h, cx - 5, 112, cx + 5, 112, 1.3, 42, 28, 34);
  return rgba;
}

function buildA3RobotVisor(w = 240, h = 300): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const ink: readonly [number, number, number] = [20, 24, 30];
  const metal: readonly [number, number, number] = [174, 184, 196];
  const darkMetal: readonly [number, number, number] = [96, 108, 124];

  // Antenna on top
  fillRect(rgba, w, h, cx - 3, 20, cx + 3, 46, darkMetal[0], darkMetal[1], darkMetal[2]);
  fillEllipse(rgba, w, h, cx, 18, 7, 7, 242, 90, 74);
  strokeEllipse(rgba, w, h, cx, 18, 7, 7, 2, ink[0], ink[1], ink[2]);

  // Blocky legs + treads
  fillRect(rgba, w, h, cx - 34, 194, cx - 12, 260, darkMetal[0], darkMetal[1], darkMetal[2]);
  strokeRect(rgba, w, h, cx - 34, 194, cx - 12, 260, 2, ink[0], ink[1], ink[2]);
  fillRect(rgba, w, h, cx + 12, 194, cx + 34, 260, darkMetal[0], darkMetal[1], darkMetal[2]);
  strokeRect(rgba, w, h, cx + 12, 194, cx + 34, 260, 2, ink[0], ink[1], ink[2]);
  fillRect(rgba, w, h, cx - 42, 260, cx - 8, 276, 62, 68, 78);
  fillRect(rgba, w, h, cx + 8, 260, cx + 42, 276, 62, 68, 78);

  // Blocky mechanical arms
  fillRect(rgba, w, h, cx - 72, 120, cx - 42, 140, metal[0], metal[1], metal[2]);
  fillRect(rgba, w, h, cx - 72, 140, cx - 54, 186, darkMetal[0], darkMetal[1], darkMetal[2]);
  strokeRect(rgba, w, h, cx - 72, 120, cx - 42, 140, 2, ink[0], ink[1], ink[2]);
  strokeRect(rgba, w, h, cx - 72, 140, cx - 54, 186, 2, ink[0], ink[1], ink[2]);

  fillRect(rgba, w, h, cx + 42, 120, cx + 72, 140, metal[0], metal[1], metal[2]);
  fillRect(rgba, w, h, cx + 54, 140, cx + 72, 186, darkMetal[0], darkMetal[1], darkMetal[2]);
  strokeRect(rgba, w, h, cx + 42, 120, cx + 72, 140, 2, ink[0], ink[1], ink[2]);
  strokeRect(rgba, w, h, cx + 54, 140, cx + 72, 186, 2, ink[0], ink[1], ink[2]);

  // Straight-edged rectangular torso chassis
  fillRect(rgba, w, h, cx - 42, 114, cx + 42, 194, metal[0], metal[1], metal[2]);
  strokeRect(rgba, w, h, cx - 42, 114, cx + 42, 194, 3, ink[0], ink[1], ink[2]);
  fillRect(rgba, w, h, cx - 22, 134, cx + 22, 174, 128, 142, 158);
  strokeRect(rgba, w, h, cx - 22, 134, cx + 22, 174, 2, ink[0], ink[1], ink[2]);

  // Neck + boxy head
  fillRect(rgba, w, h, cx - 12, 102, cx + 12, 116, darkMetal[0], darkMetal[1], darkMetal[2]);
  fillRect(rgba, w, h, cx - 36, 46, cx + 36, 104, metal[0], metal[1], metal[2]);
  strokeRect(rgba, w, h, cx - 36, 46, cx + 36, 104, 3, ink[0], ink[1], ink[2]);

  // Dark visor + bright cyan LED eyes
  fillRect(rgba, w, h, cx - 28, 60, cx + 28, 86, 22, 28, 40);
  fillEllipse(rgba, w, h, cx - 13, 73, 6, 6, 48, 240, 255);
  fillEllipse(rgba, w, h, cx + 13, 73, 6, 6, 48, 240, 255);

  return rgba;
}

function buildA4BirdBeak(w = 240, h = 260): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.46;
  const ink: readonly [number, number, number] = [26, 24, 28];
  const feather: readonly [number, number, number] = [242, 212, 74];
  const wingCol: readonly [number, number, number] = [224, 184, 52];
  const beakCol: readonly [number, number, number] = [244, 128, 32];

  // Two slender orange legs in bottom band (narrow span < 0.35 of total width)
  drawOutlinedCapsule(rgba, w, h, cx - 10, 176, cx - 12, 224, 4, beakCol, ink, 1.5);
  drawOutlinedCapsule(rgba, w, h, cx + 10, 176, cx + 12, 224, 4, beakCol, ink, 1.5);
  fillPolygon(rgba, w, h, [[cx - 16, 226], [cx - 2, 226], [cx - 10, 220]], beakCol[0], beakCol[1], beakCol[2]);
  fillPolygon(rgba, w, h, [[cx + 2, 226], [cx + 16, 226], [cx + 10, 220]], beakCol[0], beakCol[1], beakCol[2]);

  // Wide spread wings (spans > 88% of character width in upper-mid band for avian_winged!)
  fillPolygon(
    rgba,
    w,
    h,
    [
      [cx - 24, 108],
      [18, 72],
      [14, 104],
      [42, 128],
      [cx - 20, 140],
    ],
    wingCol[0],
    wingCol[1],
    wingCol[2]
  );
  fillPolygon(
    rgba,
    w,
    h,
    [
      [cx + 24, 108],
      [w - 18, 72],
      [w - 14, 104],
      [w - 42, 128],
      [cx + 20, 140],
    ],
    wingCol[0],
    wingCol[1],
    wingCol[2]
  );
  drawCapsule(rgba, w, h, cx - 24, 108, 18, 72, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, 18, 72, 14, 104, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx + 24, 108, w - 18, 72, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, w - 18, 72, w - 14, 104, 2, ink[0], ink[1], ink[2]);

  // Plump avian body + head
  drawOutlinedEllipse(rgba, w, h, cx, 138, 34, 42, feather, ink);
  drawOutlinedEllipse(rgba, w, h, cx + 4, 82, 26, 24, feather, ink);

  // Anterior protruding beak (orange triangle on right side of head)
  fillPolygon(
    rgba,
    w,
    h,
    [
      [cx + 24, 76],
      [cx + 58, 84],
      [cx + 24, 94],
    ],
    beakCol[0],
    beakCol[1],
    beakCol[2]
  );
  drawCapsule(rgba, w, h, cx + 24, 76, cx + 58, 84, 1.5, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx + 58, 84, cx + 24, 94, 1.5, ink[0], ink[1], ink[2]);

  // Lateral eye
  fillEllipse(rgba, w, h, cx + 14, 78, 6, 6, 255, 255, 255);
  fillEllipse(rgba, w, h, cx + 15, 78, 3, 3, 20, 20, 24);

  return rgba;
}

function buildA5QuadrupedSnout(w = 280, h = 220): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const ink: readonly [number, number, number] = [26, 22, 20];
  const fur: readonly [number, number, number] = [196, 134, 76];
  const darkFur: readonly [number, number, number] = [142, 88, 44];

  // Raised tail on left
  drawOutlinedCapsule(rgba, w, h, 52, 108, 28, 68, 7, fur, ink);

  // 4 well-separated legs in bottom band (guarantees botBand.avgRuns >= 2.5 -> quadruped)
  const legXs = [72, 102, 168, 198];
  for (const lx of legXs) {
    drawOutlinedCapsule(rgba, w, h, lx, 128, lx, 190, 8, fur, ink);
    drawOutlinedEllipse(rgba, w, h, lx + 3, 192, 10, 6, darkFur, ink);
  }

  // Horizontal torso
  drawOutlinedEllipse(rgba, w, h, 132, 114, 68, 32, fur, ink);

  // Head + upright ear + protruding snout on right
  drawOutlinedEllipse(rgba, w, h, 204, 80, 28, 26, fur, ink);
  fillPolygon(rgba, w, h, [[188, 60], [198, 32], [208, 58]], darkFur[0], darkFur[1], darkFur[2]);
  drawOutlinedEllipse(rgba, w, h, 232, 86, 18, 13, [224, 174, 122], ink);
  // Nose tip
  fillEllipse(rgba, w, h, 246, 82, 5, 4, 24, 20, 20);
  // Lateral eye
  fillEllipse(rgba, w, h, 212, 74, 5, 5, 255, 255, 255);
  fillEllipse(rgba, w, h, 213, 74, 3, 3, 20, 20, 24);

  return rgba;
}

function buildA6StickOpenHead(w = 200, h = 280): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const r = 24;
  const g = 24;
  const b = 28;

  // 1-2 px open circular head (alpha === 0 strictly inside!)
  strokeEllipse(rgba, w, h, cx, 64, 28, 28, 1.8, r, g, b, 255);
  // Two 2x2 dot eyes
  fillRect(rgba, w, h, cx - 10, 56, cx - 9, 57, r, g, b, 255);
  fillRect(rgba, w, h, cx + 9, 56, cx + 10, 57, r, g, b, 255);
  // Small smile line
  drawCrispLine1px(rgba, w, h, cx - 8, 72, cx, 75, r, g, b, 255);
  drawCrispLine1px(rgba, w, h, cx, 75, cx + 8, 72, r, g, b, 255);

  // 1 px spine, arms, legs
  drawCrispLine1px(rgba, w, h, cx, 92, cx, 182, r, g, b, 255);
  drawCrispLine1px(rgba, w, h, cx, 114, cx - 44, 152, r, g, b, 255);
  drawCrispLine1px(rgba, w, h, cx, 114, cx + 44, 152, r, g, b, 255);
  drawCrispLine1px(rgba, w, h, cx, 182, cx - 32, 248, r, g, b, 255);
  drawCrispLine1px(rgba, w, h, cx, 182, cx + 32, 248, r, g, b, 255);

  return rgba;
}

function buildA7FlowingDress(w = 240, h = 320): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const ink: readonly [number, number, number] = [26, 26, 30];
  const skin: readonly [number, number, number] = [242, 206, 180];
  const dress: readonly [number, number, number] = [244, 242, 238];
  const hair: readonly [number, number, number] = [108, 66, 44];

  // Two distinct shoes peeking beneath hem so botBand detects bipedal silhouette
  drawOutlinedEllipse(rgba, w, h, cx - 22, 290, 12, 8, [56, 44, 52], ink);
  drawOutlinedEllipse(rgba, w, h, cx + 22, 290, 12, 8, [56, 44, 52], ink);

  // Wide bell sleeves + hands
  fillPolygon(
    rgba,
    w,
    h,
    [
      [cx - 22, 128],
      [cx - 66, 178],
      [cx - 46, 190],
      [cx - 18, 150],
    ],
    dress[0],
    dress[1],
    dress[2]
  );
  fillPolygon(
    rgba,
    w,
    h,
    [
      [cx + 22, 128],
      [cx + 66, 178],
      [cx + 46, 190],
      [cx + 18, 150],
    ],
    dress[0],
    dress[1],
    dress[2]
  );
  drawCapsule(rgba, w, h, cx - 22, 128, cx - 66, 178, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx - 66, 178, cx - 46, 190, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx + 22, 128, cx + 66, 178, 2, ink[0], ink[1], ink[2]);
  drawCapsule(rgba, w, h, cx + 66, 178, cx + 46, 190, 2, ink[0], ink[1], ink[2]);
  drawOutlinedEllipse(rgba, w, h, cx - 62, 190, 8, 8, skin, ink);
  drawOutlinedEllipse(rgba, w, h, cx + 62, 190, 8, 8, skin, ink);

  // Flowing white dress / robe (narrow waist -> wide flared floor skirt)
  const dressPts: ReadonlyArray<readonly [number, number]> = [
    [cx - 22, 124],
    [cx + 22, 124],
    [cx + 24, 166],
    [cx + 68, 282],
    [cx - 68, 282],
    [cx - 24, 166],
  ];
  fillPolygon(rgba, w, h, dressPts, dress[0], dress[1], dress[2]);
  for (let i = 0; i < dressPts.length; i++) {
    const p0 = dressPts[i];
    const p1 = dressPts[(i + 1) % dressPts.length];
    drawCapsule(rgba, w, h, p0[0], p0[1], p1[0], p1[1], 2.2, ink[0], ink[1], ink[2]);
  }

  // Slender neck (pinch for humanoid classification) + head + hair
  fillRect(rgba, w, h, cx - 7, 102, cx + 7, 126, skin[0], skin[1], skin[2]);
  drawOutlinedEllipse(rgba, w, h, cx, 72, 34, 34, hair, ink);
  drawOutlinedEllipse(rgba, w, h, cx, 76, 26, 26, skin, ink);
  fillEllipse(rgba, w, h, cx - 9, 72, 3.5, 4.5, 24, 24, 28);
  fillEllipse(rgba, w, h, cx + 9, 72, 3.5, 4.5, 24, 24, 28);
  drawCapsule(rgba, w, h, cx - 6, 88, cx + 6, 88, 1.5, 36, 24, 28);

  return rgba;
}

function buildA8OpenMouthKid(w = 220, h = 280): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const ink: readonly [number, number, number] = [26, 24, 28];
  const skin: readonly [number, number, number] = [246, 206, 174];
  const shirt: readonly [number, number, number] = [232, 92, 74];
  const shorts: readonly [number, number, number] = [58, 96, 164];

  // Legs + shoes
  drawOutlinedCapsule(rgba, w, h, cx - 18, 196, cx - 22, 250, 8, skin, ink);
  drawOutlinedCapsule(rgba, w, h, cx + 18, 196, cx + 22, 250, 8, skin, ink);
  drawOutlinedEllipse(rgba, w, h, cx - 24, 256, 13, 8, [46, 48, 62], ink);
  drawOutlinedEllipse(rgba, w, h, cx + 24, 256, 13, 8, [46, 48, 62], ink);

  // Arms
  drawOutlinedCapsule(rgba, w, h, cx - 28, 134, cx - 56, 178, 8, skin, ink);
  drawOutlinedCapsule(rgba, w, h, cx + 28, 134, cx + 56, 178, 8, skin, ink);

  // Torso + shorts
  drawOutlinedEllipse(rgba, w, h, cx, 158, 30, 34, shirt, ink);
  fillRect(rgba, w, h, cx - 28, 182, cx + 28, 204, shorts[0], shorts[1], shorts[2]);
  strokeRect(rgba, w, h, cx - 28, 182, cx + 28, 204, 2, ink[0], ink[1], ink[2]);

  // Large kid head
  drawOutlinedEllipse(rgba, w, h, cx, 84, 38, 36, skin, ink);
  fillEllipse(rgba, w, h, cx - 13, 74, 4.5, 5.5, 24, 24, 28);
  fillEllipse(rgba, w, h, cx + 13, 74, 4.5, 5.5, 24, 24, 28);

  // Pre-drawn B_open_cavity smiling mouth: dark cavity + white upper teeth + pink tongue (h >= 6px)
  const mx = cx;
  const my = 98;
  fillEllipse(rgba, w, h, mx, my, 18, 13, 36, 16, 22);
  fillRect(rgba, w, h, mx - 13, my - 10, mx + 13, my - 4, 252, 252, 254);
  fillEllipse(rgba, w, h, mx, my + 6, 11, 6, 236, 118, 146);
  strokeEllipse(rgba, w, h, mx, my, 18, 13, 2, ink[0], ink[1], ink[2]);

  return rgba;
}

function buildA9GlassesScarf(w = 240, h = 300): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const ink: readonly [number, number, number] = [24, 24, 28];
  const skin: readonly [number, number, number] = [238, 200, 172];
  const coat: readonly [number, number, number] = [84, 92, 108];
  const scarf: readonly [number, number, number] = [198, 54, 62];
  const hat: readonly [number, number, number] = [38, 40, 48];

  // Legs + boots
  drawOutlinedCapsule(rgba, w, h, cx - 20, 192, cx - 22, 260, 9, [50, 54, 64], ink);
  drawOutlinedCapsule(rgba, w, h, cx + 20, 192, cx + 22, 260, 9, [50, 54, 64], ink);
  drawOutlinedEllipse(rgba, w, h, cx - 24, 266, 14, 8, [34, 34, 38], ink);
  drawOutlinedEllipse(rgba, w, h, cx + 24, 266, 14, 8, [34, 34, 38], ink);

  // Arms
  drawOutlinedCapsule(rgba, w, h, cx - 32, 134, cx - 60, 186, 8, coat, ink);
  drawOutlinedEllipse(rgba, w, h, cx - 62, 190, 8, 8, skin, ink);
  drawOutlinedCapsule(rgba, w, h, cx + 32, 134, cx + 60, 186, 8, coat, ink);
  drawOutlinedEllipse(rgba, w, h, cx + 62, 190, 8, 8, skin, ink);

  // Torso
  drawOutlinedEllipse(rgba, w, h, cx, 160, 34, 40, coat, ink);

  // Neck scarf wrapped + symmetric tail hanging on chest
  fillRect(rgba, w, h, cx - 14, 122, cx + 14, 172, scarf[0], scarf[1], scarf[2]);
  strokeRect(rgba, w, h, cx - 14, 122, cx + 14, 172, 2, ink[0], ink[1], ink[2]);
  drawOutlinedEllipse(rgba, w, h, cx, 118, 28, 11, scarf, ink);

  // Head + top hat
  drawOutlinedEllipse(rgba, w, h, cx, 86, 28, 28, skin, ink);
  fillRect(rgba, w, h, cx - 34, 58, cx + 34, 64, hat[0], hat[1], hat[2]);
  fillRect(rgba, w, h, cx - 22, 26, cx + 22, 58, hat[0], hat[1], hat[2]);
  strokeRect(rgba, w, h, cx - 22, 26, cx + 22, 58, 2, ink[0], ink[1], ink[2]);

  // Dual rimmed glasses + bridge + eyes
  fillEllipse(rgba, w, h, cx - 12, 82, 9, 8, 226, 242, 252);
  fillEllipse(rgba, w, h, cx + 12, 82, 9, 8, 226, 242, 252);
  strokeEllipse(rgba, w, h, cx - 12, 82, 9, 8, 2.2, 20, 20, 26);
  strokeEllipse(rgba, w, h, cx + 12, 82, 9, 8, 2.2, 20, 20, 26);
  drawCapsule(rgba, w, h, cx - 3, 82, cx + 3, 82, 1.5, 20, 20, 26);
  fillEllipse(rgba, w, h, cx - 12, 82, 3, 3, 24, 24, 28);
  fillEllipse(rgba, w, h, cx + 12, 82, 3, 3, 24, 24, 28);
  drawCapsule(rgba, w, h, cx - 7, 100, cx + 7, 100, 1.5, 42, 28, 30);

  return rgba;
}

function buildA10WatercolorFaceless(w = 220, h = 280): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const cx = w * 0.5;
  const cy = h * 0.52;
  const rx = w * 0.34;
  const ry = h * 0.36;

  // Feathered radial watercolor + charcoal wash (> 35% pixels with 30 < alpha < 245)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (x - cx) / rx;
      const dy = (y - cy) / ry;
      const d = Math.hypot(dx, dy);
      const ripple = 0.06 * Math.sin(x * 0.14) * Math.cos(y * 0.11);
      const dist = d + ripple;
      if (dist > 1.04) continue;

      let alpha: number;
      if (dist < 0.42) {
        alpha = 226;
      } else {
        const t = Math.max(0, Math.min(1, (1.04 - dist) / (1.04 - 0.42)));
        alpha = Math.round(42 + t * 184);
      }

      const pigmentShift = Math.round((dx * 22 + dy * 18));
      const r = clampByte(72 + pigmentShift);
      const g = clampByte(116 + Math.round(dy * 24));
      const b = clampByte(168 - pigmentShift);
      blendPx(rgba, w, h, x, y, r, g, b, alpha);
    }
  }

  return rgba;
}

// ============================================================================
// 6. RESAMPLER FOR 180x220 STRESS VARIANT & PUBLIC FIXTURE BUILDERS
// ============================================================================

function resampleRgbaTo(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  preserveThinStrokes: boolean
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = Math.floor((dy * srcH) / dstH);
    const sy1 = Math.max(sy0 + 1, Math.min(srcH, Math.ceil(((dy + 1) * srcH) / dstH)));
    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = Math.floor((dx * srcW) / dstW);
      const sx1 = Math.max(sx0 + 1, Math.min(srcW, Math.ceil(((dx + 1) * srcW) / dstW)));

      const outOff = (dy * dstW + dx) * 4;
      if (preserveThinStrokes) {
        let bestAlpha = -1;
        let bestLum = 999;
        let bestOff = -1;
        for (let sy = sy0; sy < sy1; sy++) {
          for (let sx = sx0; sx < sx1; sx++) {
            const sOff = (sy * srcW + sx) * 4;
            const a = src[sOff + 3];
            const lum = 0.299 * src[sOff] + 0.587 * src[sOff + 1] + 0.114 * src[sOff + 2];
            if (a > bestAlpha || (a === bestAlpha && lum < bestLum)) {
              bestAlpha = a;
              bestLum = lum;
              bestOff = sOff;
            }
          }
        }
        if (bestOff >= 0) {
          out[outOff] = src[bestOff];
          out[outOff + 1] = src[bestOff + 1];
          out[outOff + 2] = src[bestOff + 2];
          out[outOff + 3] = src[bestOff + 3];
        }
      } else {
        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let aSum = 0;
        let wSum = 0;
        let cnt = 0;
        for (let sy = sy0; sy < sy1; sy++) {
          for (let sx = sx0; sx < sx1; sx++) {
            const sOff = (sy * srcW + sx) * 4;
            const a = src[sOff + 3];
            rSum += src[sOff] * a;
            gSum += src[sOff + 1] * a;
            bSum += src[sOff + 2] * a;
            aSum += a;
            wSum += a;
            cnt++;
          }
        }
        if (wSum > 0) {
          out[outOff] = clampByte(rSum / wSum);
          out[outOff + 1] = clampByte(gSum / wSum);
          out[outOff + 2] = clampByte(bSum / wSum);
          out[outOff + 3] = clampByte(aSum / Math.max(1, cnt));
        }
      }
    }
  }
  return out;
}

export function buildArchetypeFixture(id: ArchetypeFixtureId): ArchetypeFixture {
  let archetypeCode: ArchetypeCode;
  let label: string;
  let width: number;
  let height: number;
  let rgba: Uint8ClampedArray;
  let expectedCreatureClass: UniversalCreatureClass;
  let expectedIsRigidMechanical = false;
  let expectedIsRobedHumanoid = false;
  let expectedTransparentLineart = false;
  let expectedMouthMode: ArchetypeFixture['expectedMouthMode'] = 'A_closed_line';
  let starterPackSlug: string;

  switch (id) {
    case 'A1_baron_real': {
      const hero = loadSampleHeroRgba();
      archetypeCode = 'A1';
      label = 'Şapkalı Baron (Real PNG)';
      width = hero.width;
      height = hero.height;
      rgba = hero.rgba;
      expectedCreatureClass = 'humanoid';
      starterPackSlug = 'baron';
      break;
    }
    case 'A1_baron_synth': {
      archetypeCode = 'A1';
      label = 'Şapkalı Baron (Synthetic)';
      width = 240;
      height = 300;
      rgba = buildA1BaronSynth(width, height);
      expectedCreatureClass = 'humanoid';
      starterPackSlug = 'baron';
      break;
    }
    case 'A2_anime_bangs': {
      archetypeCode = 'A2';
      label = 'High-Detail Anime w/ Bangs';
      width = 240;
      height = 320;
      rgba = buildA2AnimeBangs(width, height);
      expectedCreatureClass = 'humanoid';
      starterPackSlug = 'anime-star';
      break;
    }
    case 'A3_robot_visor': {
      archetypeCode = 'A3';
      label = 'Blocky Geometric Robot w/ Visor';
      width = 240;
      height = 300;
      rgba = buildA3RobotVisor(width, height);
      expectedCreatureClass = 'humanoid';
      expectedIsRigidMechanical = true;
      expectedMouthMode = 'C_none_or_occluded';
      starterPackSlug = 'robo-bot';
      break;
    }
    case 'A4_bird_beak': {
      archetypeCode = 'A4';
      label = 'Avian Winged Bird w/ Beak';
      width = 240;
      height = 260;
      rgba = buildA4BirdBeak(width, height);
      expectedCreatureClass = 'avian_winged';
      expectedMouthMode = 'C_none_or_occluded';
      starterPackSlug = 'pip-duck';
      break;
    }
    case 'A5_quadruped_snout': {
      archetypeCode = 'A5';
      label = 'Quadruped Pet w/ Snout';
      width = 280;
      height = 220;
      rgba = buildA5QuadrupedSnout(width, height);
      expectedCreatureClass = 'quadruped';
      expectedMouthMode = 'C_none_or_occluded';
      starterPackSlug = 'barko-pup';
      break;
    }
    case 'A6_stick_open_head': {
      archetypeCode = 'A6';
      label = 'Minimalist Stick Figure (Open Head)';
      width = 200;
      height = 280;
      rgba = buildA6StickOpenHead(width, height);
      expectedCreatureClass = 'humanoid';
      expectedTransparentLineart = true;
      starterPackSlug = 'line-kid';
      break;
    }
    case 'A7_flowing_dress': {
      archetypeCode = 'A7';
      label = 'Flowing Dress / Robed Humanoid';
      width = 240;
      height = 320;
      rgba = buildA7FlowingDress(width, height);
      expectedCreatureClass = 'humanoid';
      expectedIsRobedHumanoid = true;
      starterPackSlug = 'bella-robe';
      break;
    }
    case 'A8_open_mouth_kid': {
      archetypeCode = 'A8';
      label = 'Already-Smiling Open-Mouth Kid';
      width = 220;
      height = 280;
      rgba = buildA8OpenMouthKid(width, height);
      expectedCreatureClass = 'humanoid';
      expectedMouthMode = 'B_open_cavity';
      starterPackSlug = 'milo-smile';
      break;
    }
    case 'A9_glasses_scarf': {
      archetypeCode = 'A9';
      label = 'Glasses, Top Hat & Neck Scarf';
      width = 240;
      height = 300;
      rgba = buildA9GlassesScarf(width, height);
      expectedCreatureClass = 'humanoid';
      starterPackSlug = 'prof-scarf';
      break;
    }
    case 'A10_watercolor_faceless': {
      archetypeCode = 'A10';
      label = 'Soft-Alpha Watercolor Faceless Blob';
      width = 220;
      height = 280;
      rgba = buildA10WatercolorFaceless(width, height);
      expectedCreatureClass = 'amorphous_vehicle';
      expectedMouthMode = 'C_none_or_occluded';
      starterPackSlug = 'ink-blob';
      break;
    }
  }

  return {
    id,
    archetypeCode,
    label,
    width,
    height,
    rgba,
    expectedCreatureClass,
    expectedIsRigidMechanical,
    expectedIsRobedHumanoid,
    expectedTransparentLineart,
    expectedMouthMode,
    starterPackSlug,
    makeOnPaperVariant: (paperKind: PaperVariantKind) =>
      composeOnPaperVariant(rgba, width, height, paperKind),
  };
}

export function buildAll10ArchetypeFixtures(): ArchetypeFixture[] {
  return STARTER_PACK_ARCHETYPE_SPECS.map((spec) =>
    buildArchetypeFixture(spec.canonicalFixtureId)
  );
}

export function build180x220StressVariant(id: ArchetypeFixtureId): ArchetypeFixture {
  const base = buildArchetypeFixture(id);
  const stressW = 180;
  const stressH = 220;
  const stressRgba = resampleRgbaTo(
    base.rgba,
    base.width,
    base.height,
    stressW,
    stressH,
    base.expectedTransparentLineart
  );
  return {
    ...base,
    label: `${base.label} (180x220 Stress)`,
    width: stressW,
    height: stressH,
    rgba: stressRgba,
    makeOnPaperVariant: (paperKind: PaperVariantKind) =>
      composeOnPaperVariant(stressRgba, stressW, stressH, paperKind),
  };
}

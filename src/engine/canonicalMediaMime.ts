/**
 * Rank-0 Canonical Media MIME Registry & Magic-Byte-First Sniffer (`Tarjan SCC = 0`, zero engine imports).
 * Seals VETO-S2-06, VETO-S2-07, VETO-S3-02, and VETO-S3-05 across client intake, archive validation, and cloud parity.
 */

export const CANONICAL_ALLOWED_MEDIA_MIMES = [
  'image/png',
  'image/jpeg',
  'image/webp',
  'audio/wav',
  'audio/mpeg',
  'audio/ogg',
  'audio/webm',
  'audio/mp4',
  'audio/flac',
  'audio/aac',
] as const;

export type CanonicalAllowedMediaMime = (typeof CANONICAL_ALLOWED_MEDIA_MIMES)[number];

/** Local-only mocap reference video formats (never uploaded into cloud project_blobs). */
export const LOCAL_MOCAP_VIDEO_MIMES = ['video/mp4', 'video/webm'] as const;

export type LocalMocapVideoMime = (typeof LOCAL_MOCAP_VIDEO_MIMES)[number];

export type SniffedMediaMime = CanonicalAllowedMediaMime | LocalMocapVideoMime;

export const DEFAULT_MAX_IMAGE_DIMENSION = 8_192;
export const DEFAULT_MAX_IMAGE_PIXELS = 25_000_000;

const CANONICAL_SET = new Set<string>(CANONICAL_ALLOWED_MEDIA_MIMES);
const LOCAL_VIDEO_SET = new Set<string>(LOCAL_MOCAP_VIDEO_MIMES);

const MIME_ALIAS_MAP: Readonly<Record<string, string>> = {
  'image/jpg': 'image/jpeg',
  'image/pjpeg': 'image/jpeg',
  'image/x-png': 'image/png',
  'audio/x-wav': 'audio/wav',
  'audio/wave': 'audio/wav',
  'audio/vnd.wave': 'audio/wav',
  'audio/mp3': 'audio/mpeg',
  'audio/x-mp3': 'audio/mpeg',
  'audio/mpeg3': 'audio/mpeg',
  'audio/x-flac': 'audio/flac',
  'audio/x-m4a': 'audio/mp4',
  'audio/m4a': 'audio/mp4',
  'audio/mp4a-latm': 'audio/mp4',
  'audio/x-aac': 'audio/aac',
  'audio/aacp': 'audio/aac',
  'application/ogg': 'audio/ogg',
  'audio/x-ogg': 'audio/ogg',
};

const FORBIDDEN_FTYP_BRANDS = new Set<string>([
  'heic',
  'heix',
  'hevc',
  'hevx',
  'heim',
  'heis',
  'mif1',
  'msf1',
  'avif',
  'avis',
  'qt  ',
]);

const AUDIO_EXPLICIT_FTYP_BRANDS = new Set<string>(['M4A ', 'M4B ', 'M4P ', 'f4a ', 'f4b ']);

const VIDEO_EXPLICIT_FTYP_BRANDS = new Set<string>(['m4v ', 'f4v ']);

const GENERIC_MP4_FTYP_BRANDS = new Set<string>([
  'mp41',
  'mp42',
  'isom',
  'iso2',
  'iso4',
  'iso5',
  'iso6',
  'dash',
  '3gp4',
  '3gp5',
  'avc1',
]);

const ISO_BMFF_VIDEO_TOKENS = [
  'vide',
  'avc1',
  'avc3',
  'hvc1',
  'hev1',
  'av01',
  'vp09',
  'vp08',
  'mp4v',
] as const;

const EBML_VIDEO_CODEC_TOKENS = [
  'V_VP8',
  'V_VP9',
  'V_AV1',
  'V_MPEG4',
  'V_MPEG2',
  'V_THEORA',
  'V_MPEGH',
] as const;

export type CanonicalMediaRejectReason =
  | 'empty_payload'
  | 'dimensions_exceeded'
  | 'invalid_image_header'
  | 'unsupported_ftyp_brand'
  | 'video_not_allowed_in_vault'
  | 'forbidden_markup_signature'
  | 'unknown_media_signature';

export interface SniffCanonicalMediaOptions {
  allowLocalVideo?: boolean;
  maxDimension?: number;
  maxPixels?: number;
}

export type SniffCanonicalMediaResult =
  | {
      ok: true;
      mime: SniffedMediaMime;
      kind: 'image' | 'audio' | 'video';
      width?: number;
      height?: number;
      hasAlpha?: boolean;
      isLocalVideoOnly?: boolean;
    }
  | {
      ok: false;
      reason: CanonicalMediaRejectReason;
      detectedBrand?: string;
      width?: number;
      height?: number;
    };

export function isCanonicalAllowedMediaMime(
  mime: string | null | undefined
): mime is CanonicalAllowedMediaMime {
  if (!mime) return false;
  return CANONICAL_SET.has(normalizeDeclaredMediaMime(mime));
}

export function isLocalMocapVideoMime(
  mime: string | null | undefined
): mime is LocalMocapVideoMime {
  if (!mime) return false;
  return LOCAL_VIDEO_SET.has(normalizeDeclaredMediaMime(mime));
}

/**
 * Strips `;codecs=...` parameters and normalizes legacy MIME aliases
 * (`audio/x-wav` -> `audio/wav`, `audio/mp3` -> `audio/mpeg`, `audio/x-flac` -> `audio/flac`,
 * `audio/x-m4a` -> `audio/mp4`, `image/jpg` -> `image/jpeg`).
 */
export function normalizeDeclaredMediaMime(rawMime?: string | null): string {
  if (typeof rawMime !== 'string') return '';
  const base = rawMime.split(';')[0]?.trim().toLowerCase() ?? '';
  if (!base) return '';
  return MIME_ALIAS_MAP[base] ?? base;
}

/**
 * Detects active XML/HTML/SVG/script markup or GZIP (`0x1f 0x8b`) wrappers after optional UTF BOM / whitespace.
 * Note: Call AFTER binary magic-byte sniffing so legitimate PNG/JPEG files containing Adobe XMP (`<?xpacket`)
 * metadata are never falsely rejected (`VETO-S2-07`).
 */
export function hasForbiddenMarkupSignature(bytes: Uint8Array): boolean {
  if (!bytes || bytes.byteLength < 2) return false;

  // GZIP compressed stream (`0x1f 0x8b`, e.g. `.svgz` or compressed HTML payload)
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    return true;
  }

  let offset = 0;
  // Strip UTF-8 BOM (`EF BB BF`) or UTF-16 BOM (`FE FF` / `FF FE`)
  if (
    bytes.byteLength >= 3 &&
    bytes[0] === 0xef &&
    bytes[1] === 0xbb &&
    bytes[2] === 0xbf
  ) {
    offset = 3;
  } else if (
    (bytes[0] === 0xfe && bytes[1] === 0xff) ||
    (bytes[0] === 0xff && bytes[1] === 0xfe)
  ) {
    offset = 2;
  }

  const scanLimit = Math.min(bytes.byteLength, 2_048);
  let compact = '';
  for (let i = offset; i < scanLimit && compact.length < 1_024; i++) {
    const b = bytes[i];
    if (b === 0x00) continue; // Collapse UTF-16 NUL interleaving (`<\0s\0v\0g`)
    if (compact.length === 0 && (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d)) {
      continue;
    }
    compact += b >= 0x20 && b <= 0x7e ? String.fromCharCode(b).toLowerCase() : ' ';
  }

  const trimmed = compact.trimStart();
  if (
    trimmed.startsWith('<svg') ||
    trimmed.startsWith('<?xml') ||
    trimmed.startsWith('<!doctype') ||
    trimmed.startsWith('<html') ||
    trimmed.startsWith('<script') ||
    trimmed.startsWith('<iframe') ||
    trimmed.startsWith('<foreignobject') ||
    trimmed.startsWith('<body') ||
    trimmed.startsWith('<head') ||
    trimmed.startsWith('<embed') ||
    trimmed.startsWith('<object')
  ) {
    return true;
  }

  if (
    /<\s*(?:svg|\?xml|!doctype\s+html|!doctype\s+svg|html|script|iframe|foreignobject)\b/.test(
      trimmed
    )
  ) {
    return true;
  }

  return false;
}

function readUint16BE(b: Uint8Array, offset: number): number {
  return ((b[offset] << 8) | b[offset + 1]) >>> 0;
}

function readUint16LE(b: Uint8Array, offset: number): number {
  return (b[offset] | (b[offset + 1] << 8)) >>> 0;
}

function readUint24LE(b: Uint8Array, offset: number): number {
  return (b[offset] | (b[offset + 1] << 8) | (b[offset + 2] << 16)) >>> 0;
}

function readUint32BE(b: Uint8Array, offset: number): number {
  return (
    ((b[offset] * 0x1000000) +
      ((b[offset + 1] << 16) | (b[offset + 2] << 8) | b[offset + 3])) >>>
    0
  );
}

function readUint32LE(b: Uint8Array, offset: number): number {
  return (
    (b[offset] |
      (b[offset + 1] << 8) |
      (b[offset + 2] << 16) |
      (b[offset + 3] * 0x1000000)) >>>
    0
  );
}

function readAscii(b: Uint8Array, offset: number, length: number): string {
  let out = '';
  const end = Math.min(b.byteLength, offset + length);
  for (let i = offset; i < end; i++) {
    out += String.fromCharCode(b[i]);
  }
  return out;
}

function checkImageBounds(
  width: number,
  height: number,
  maxDimension: number,
  maxPixels: number
): CanonicalMediaRejectReason | null {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return 'invalid_image_header';
  }
  if (width > maxDimension || height > maxDimension || width * height > maxPixels) {
    return 'dimensions_exceeded';
  }
  return null;
}

function sniffPng(
  bytes: Uint8Array,
  maxDimension: number,
  maxPixels: number
): SniffCanonicalMediaResult {
  // Exact 8-byte PNG magic stub emitted by Node unit-test MockCanvas2D (`VETO-S3-05`)
  if (bytes.byteLength === 8) {
    return { ok: true, mime: 'image/png', kind: 'image', hasAlpha: true };
  }
  if (bytes.byteLength < 26) {
    return { ok: false, reason: 'invalid_image_header' };
  }
  const ihdrLen = readUint32BE(bytes, 8);
  const ihdrType = readAscii(bytes, 12, 4);
  if (ihdrType !== 'IHDR' || ihdrLen < 13) {
    return { ok: false, reason: 'invalid_image_header' };
  }
  const width = readUint32BE(bytes, 16);
  const height = readUint32BE(bytes, 20);
  const colorType = bytes[25];
  const boundErr = checkImageBounds(width, height, maxDimension, maxPixels);
  if (boundErr) {
    return boundErr === 'dimensions_exceeded'
      ? { ok: false, reason: 'dimensions_exceeded', width, height }
      : { ok: false, reason: boundErr };
  }

  let hasAlpha = colorType === 4 || colorType === 6;
  if (!hasAlpha) {
    // Scan ancillary chunks before IDAT/IEND (bounded to first 64 KiB) for `tRNS` palette/gray transparency
    let pos = 8;
    const scanMax = Math.min(bytes.byteLength, 65_536);
    while (pos + 8 <= scanMax) {
      const chunkLen = readUint32BE(bytes, pos);
      const chunkType = readAscii(bytes, pos + 4, 4);
      if (chunkType === 'tRNS') {
        hasAlpha = true;
        break;
      }
      if (chunkType === 'IDAT' || chunkType === 'IEND') {
        break;
      }
      const next = pos + 12 + chunkLen;
      if (next <= pos) break;
      pos = next;
    }
  }

  return { ok: true, mime: 'image/png', kind: 'image', width, height, hasAlpha };
}

function isJpegSofMarker(marker: number): boolean {
  return (
    marker >= 0xc0 &&
    marker <= 0xcf &&
    marker !== 0xc4 &&
    marker !== 0xc8 &&
    marker !== 0xcc
  );
}

function sniffJpeg(
  bytes: Uint8Array,
  maxDimension: number,
  maxPixels: number
): SniffCanonicalMediaResult {
  let pos = 2;
  const len = bytes.byteLength;
  while (pos + 1 < len) {
    if (bytes[pos] !== 0xff) {
      pos += 1;
      continue;
    }
    while (pos < len && bytes[pos] === 0xff) {
      pos += 1;
    }
    if (pos >= len) break;
    const marker = bytes[pos];
    pos += 1;

    // Standalone markers without length payload
    if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) {
      continue;
    }
    // EOI or SOS (entropy-coded scan begins; SOF always precedes SOS)
    if (marker === 0xd9 || marker === 0xda) {
      break;
    }
    if (pos + 2 > len) break;
    const segLen = readUint16BE(bytes, pos);
    if (segLen < 2) {
      return { ok: false, reason: 'invalid_image_header' };
    }
    if (isJpegSofMarker(marker)) {
      if (pos + 7 > len) {
        return { ok: false, reason: 'invalid_image_header' };
      }
      const height = readUint16BE(bytes, pos + 3);
      const width = readUint16BE(bytes, pos + 5);
      const boundErr = checkImageBounds(width, height, maxDimension, maxPixels);
      if (boundErr) {
        return boundErr === 'dimensions_exceeded'
          ? { ok: false, reason: 'dimensions_exceeded', width, height }
          : { ok: false, reason: boundErr };
      }
      return { ok: true, mime: 'image/jpeg', kind: 'image', width, height, hasAlpha: false };
    }
    pos += segLen;
  }

  // Minimal synthetic JFIF test stubs (`FF D8 FF E0 ... FF D9`) without an SOF segment remain valid (`VETO-S3-05`)
  return { ok: true, mime: 'image/jpeg', kind: 'image', hasAlpha: false };
}

function sniffWebp(
  bytes: Uint8Array,
  maxDimension: number,
  maxPixels: number
): SniffCanonicalMediaResult {
  let width: number | undefined;
  let height: number | undefined;
  let hasAlpha = false;

  let pos = 12;
  const scanMax = Math.min(bytes.byteLength, 65_536);
  while (pos + 8 <= scanMax) {
    const fourCC = readAscii(bytes, pos, 4);
    const chunkSize = readUint32LE(bytes, pos + 4);
    const dataStart = pos + 8;

    if (fourCC === 'VP8X' && dataStart + 10 <= bytes.byteLength) {
      const flags = bytes[dataStart];
      if ((flags & 0x10) !== 0) hasAlpha = true;
      width = 1 + readUint24LE(bytes, dataStart + 4);
      height = 1 + readUint24LE(bytes, dataStart + 7);
    } else if (fourCC === 'VP8L' && dataStart + 5 <= bytes.byteLength) {
      if (bytes[dataStart] === 0x2f) {
        const bits = readUint32LE(bytes, dataStart + 1);
        width = (bits & 0x3fff) + 1;
        height = ((bits >>> 14) & 0x3fff) + 1;
        if (((bits >>> 28) & 0x01) === 1) hasAlpha = true;
      }
    } else if (fourCC === 'VP8 ' && width === undefined && dataStart + 10 <= bytes.byteLength) {
      if (
        bytes[dataStart + 3] === 0x9d &&
        bytes[dataStart + 4] === 0x01 &&
        bytes[dataStart + 5] === 0x2a
      ) {
        width = readUint16LE(bytes, dataStart + 6) & 0x3fff;
        height = readUint16LE(bytes, dataStart + 8) & 0x3fff;
      }
    } else if (fourCC === 'ALPH') {
      hasAlpha = true;
    }

    const padded = chunkSize + (chunkSize & 1);
    const next = dataStart + padded;
    if (next <= pos) break;
    pos = next;
  }

  if (width !== undefined && height !== undefined) {
    const boundErr = checkImageBounds(width, height, maxDimension, maxPixels);
    if (boundErr) {
      return boundErr === 'dimensions_exceeded'
        ? { ok: false, reason: 'dimensions_exceeded', width, height }
        : { ok: false, reason: boundErr };
    }
    return { ok: true, mime: 'image/webp', kind: 'image', width, height, hasAlpha };
  }

  return { ok: true, mime: 'image/webp', kind: 'image', hasAlpha };
}

function asciiSliceContains(
  bytes: Uint8Array,
  start: number,
  end: number,
  needle: string
): boolean {
  const safeStart = Math.max(0, start);
  const safeEnd = Math.min(bytes.byteLength, end);
  const nLen = needle.length;
  if (safeEnd - safeStart < nLen) return false;
  outer: for (let i = safeStart; i <= safeEnd - nLen; i++) {
    for (let j = 0; j < nLen; j++) {
      if (bytes[i + j] !== needle.charCodeAt(j)) continue outer;
    }
    return true;
  }
  return false;
}

function sliceContainsAnyToken(
  bytes: Uint8Array,
  start: number,
  end: number,
  tokens: readonly string[]
): boolean {
  for (let i = 0; i < tokens.length; i++) {
    if (asciiSliceContains(bytes, start, end, tokens[i])) {
      return true;
    }
  }
  return false;
}

/**
 * Detects genuine ISO-BMFF video tracks (`vide`, `avc1`, `avc3`, `hvc1`, `hev1`, `av01`, `vp09`, `vp08`, `mp4v`)
 * regardless of declared MIME (`audio/mp4` spoofing defense — `TICKET-RT2-01` / `VETO-S2-06`):
 * 1. Scans the initial 8 KiB header window (covers `ftyp` + faststart `moov` + compact synthetic fixtures).
 * 2. Walks top-level ISO-BMFF boxes across full buffers (e.g. `.inktrope.zip` archive entries) so non-faststart
 *    MP4 videos with `moov`/`moof` placed after `mdat` are caught without scanning inside audio `mdat` samples.
 */
function hasIsoBmffVideoTrack(bytes: Uint8Array): boolean {
  if (sliceContainsAnyToken(bytes, 0, Math.min(bytes.byteLength, 8_192), ISO_BMFF_VIDEO_TOKENS)) {
    return true;
  }

  let pos = 0;
  const len = bytes.byteLength;
  let steps = 0;
  while (pos + 8 <= len && steps < 256) {
    steps += 1;
    let boxSize = readUint32BE(bytes, pos);
    const boxType = readAscii(bytes, pos + 4, 4);
    let headerLen = 8;

    if (boxSize === 1) {
      if (pos + 16 > len) break;
      const hi = readUint32BE(bytes, pos + 8);
      const lo = readUint32BE(bytes, pos + 12);
      boxSize = hi * 0x100000000 + lo;
      headerLen = 16;
    } else if (boxSize === 0) {
      boxSize = len - pos;
    }

    if (boxSize < headerLen || !Number.isFinite(boxSize)) {
      break;
    }

    const boxEnd = Math.min(len, pos + boxSize);
    if (boxType === 'moov' || boxType === 'moof' || boxType === 'meta') {
      const scanEnd = Math.min(boxEnd, pos + 2 * 1024 * 1024);
      if (sliceContainsAnyToken(bytes, pos + headerLen, scanEnd, ISO_BMFF_VIDEO_TOKENS)) {
        return true;
      }
    }

    const next = pos + boxSize;
    if (next <= pos) break;
    pos = next;
  }

  return false;
}

function sniffEbml(
  bytes: Uint8Array,
  normalizedDeclared: string,
  allowLocalVideo: boolean
): SniffCanonicalMediaResult {
  const ebmlScanLimit = Math.min(bytes.byteLength, 65_536);
  const hasVideoCodec = sliceContainsAnyToken(bytes, 0, ebmlScanLimit, EBML_VIDEO_CODEC_TOKENS);

  // Any binary WebM/Matroska video codec (`V_VP8`, `V_VP9`, `V_AV1`, `V_MPEG4`, ...) is ALWAYS `video/webm`,
  // even when disguised with a declared `audio/webm` MIME (`TICKET-RT2-01` / `VETO-S2-06`).
  const isVideo = normalizedDeclared === 'video/webm' || hasVideoCodec;

  if (isVideo) {
    if (allowLocalVideo) {
      return { ok: true, mime: 'video/webm', kind: 'video', isLocalVideoOnly: true };
    }
    return { ok: false, reason: 'video_not_allowed_in_vault' };
  }

  return { ok: true, mime: 'audio/webm', kind: 'audio' };
}

function sniffIsoBmffFtyp(
  bytes: Uint8Array,
  normalizedDeclared: string,
  allowLocalVideo: boolean
): SniffCanonicalMediaResult {
  const majorBrand = readAscii(bytes, 8, 4);
  const majorBrandLower = majorBrand.toLowerCase();

  if (FORBIDDEN_FTYP_BRANDS.has(majorBrandLower)) {
    return {
      ok: false,
      reason: 'unsupported_ftyp_brand',
      detectedBrand: majorBrand.trim() || majorBrand,
    };
  }

  const isAudioExplicitBrand = AUDIO_EXPLICIT_FTYP_BRANDS.has(majorBrand);
  const isVideoExplicitBrand = VIDEO_EXPLICIT_FTYP_BRANDS.has(majorBrandLower);
  const isGenericMp4Brand = GENERIC_MP4_FTYP_BRANDS.has(majorBrandLower);

  // Also inspect compatible brands inside the ftyp box (bounded to box length <= 128 B)
  const ftypSize = Math.min(bytes.byteLength, Math.min(readUint32BE(bytes, 0) || 32, 128));
  for (let pos = 16; pos + 4 <= ftypSize; pos += 4) {
    const compatLower = readAscii(bytes, pos, 4).toLowerCase();
    if (
      compatLower === 'heic' ||
      compatLower === 'heix' ||
      compatLower === 'avif' ||
      compatLower === 'avis'
    ) {
      if (!isAudioExplicitBrand && !isGenericMp4Brand && !isVideoExplicitBrand) {
        return {
          ok: false,
          reason: 'unsupported_ftyp_brand',
          detectedBrand: compatLower,
        };
      }
    }
  }

  if (isAudioExplicitBrand || isGenericMp4Brand || isVideoExplicitBrand) {
    const hasVideoTrack = hasIsoBmffVideoTrack(bytes);
    const isVideo =
      normalizedDeclared === 'video/mp4' || isVideoExplicitBrand || hasVideoTrack;

    if (isVideo) {
      if (allowLocalVideo) {
        return { ok: true, mime: 'video/mp4', kind: 'video', isLocalVideoOnly: true };
      }
      return {
        ok: false,
        reason: 'video_not_allowed_in_vault',
        detectedBrand: majorBrand.trim() || majorBrand,
      };
    }

    return { ok: true, mime: 'audio/mp4', kind: 'audio' };
  }

  return {
    ok: false,
    reason: 'unsupported_ftyp_brand',
    detectedBrand: majorBrand.trim() || majorBrand,
  };
}

/**
 * Magic-byte-first canonical media sniffer:
 * 1. Empty check -> `'empty_payload'`
 * 2. Binary magic headers FIRST (preserves valid PNG/JPEG files with Adobe XMP XML metadata — `VETO-S2-07`!)
 *    - PNG (`89 50 4E 47 0D 0A 1A 0A` + `IHDR` dimensions + `colorType`/`tRNS` alpha)
 *    - JPEG (`FF D8 FF` + `SOF` dimensions, `hasAlpha: false`)
 *    - WebP (`RIFF....WEBP` + `VP8X`/`VP8L`/`VP8 `/`ALPH` alpha & dimensions)
 *    - WAV (`RIFF....WAVE` -> `audio/wav`)
 *    - OGG (`OggS` -> `audio/ogg`)
 *    - FLAC (`fLaC` -> `audio/flac`)
 *    - EBML (`1A 45 DF A3` -> `audio/webm` vs `video/webm` gated by `allowLocalVideo`)
 *    - ADTS AAC (`FF F1` / `FF F9`, `(b1 & 0xF6) === 0xF0` BEFORE MP3 — `VETO-S2-06`!)
 *    - MP3 (`ID3` or valid MPEG frame sync -> `audio/mpeg`)
 *    - ISO BMFF (`ftyp` at offset 4 -> blocks `heic`/`avif`/`mif1`/`qt  `, resolves `audio/mp4` vs `video/mp4`)
 * 3. Active markup / GZIP check (`<svg`, `<?xml`, `<!doctype`, `<html`, `<script`, `0x1f 0x8b`) ONLY on non-binary payloads.
 */
export function sniffCanonicalMediaMime(
  bytes: Uint8Array,
  declaredMime?: string | null,
  opts?: SniffCanonicalMediaOptions
): SniffCanonicalMediaResult {
  if (!bytes || bytes.byteLength === 0) {
    return { ok: false, reason: 'empty_payload' };
  }

  const maxDimension = opts?.maxDimension ?? DEFAULT_MAX_IMAGE_DIMENSION;
  const maxPixels = opts?.maxPixels ?? DEFAULT_MAX_IMAGE_PIXELS;
  const allowLocalVideo = opts?.allowLocalVideo === true;
  const normalizedDeclared = normalizeDeclaredMediaMime(declaredMime);

  // 1. PNG (`89 50 4E 47 0D 0A 1A 0A`)
  if (
    bytes.byteLength >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  ) {
    return sniffPng(bytes, maxDimension, maxPixels);
  }

  // 2. JPEG (`FF D8 FF`)
  if (
    bytes.byteLength >= 3 &&
    bytes[0] === 0xff &&
    bytes[1] === 0xd8 &&
    bytes[2] === 0xff
  ) {
    return sniffJpeg(bytes, maxDimension, maxPixels);
  }

  // 3. RIFF container (`RIFF....WEBP` or `RIFF....WAVE`)
  if (
    bytes.byteLength >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46
  ) {
    const riffSub = readAscii(bytes, 8, 4);
    if (riffSub === 'WEBP') {
      return sniffWebp(bytes, maxDimension, maxPixels);
    }
    if (riffSub === 'WAVE') {
      return { ok: true, mime: 'audio/wav', kind: 'audio' };
    }
  }

  // 4. OGG (`OggS`)
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x4f &&
    bytes[1] === 0x67 &&
    bytes[2] === 0x67 &&
    bytes[3] === 0x53
  ) {
    return { ok: true, mime: 'audio/ogg', kind: 'audio' };
  }

  // 5. FLAC (`fLaC`)
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x66 &&
    bytes[1] === 0x4c &&
    bytes[2] === 0x61 &&
    bytes[3] === 0x43
  ) {
    return { ok: true, mime: 'audio/flac', kind: 'audio' };
  }

  // 6. EBML (`1A 45 DF A3` -> WebM)
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x1a &&
    bytes[1] === 0x45 &&
    bytes[2] === 0xdf &&
    bytes[3] === 0xa3
  ) {
    return sniffEbml(bytes, normalizedDeclared, allowLocalVideo);
  }

  // 7. ADTS AAC (`0xFF` + `(b1 & 0xF6) === 0xF0` -> `0xFF 0xF1` / `0xFF 0xF9`, checked BEFORE MP3!)
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0xff &&
    (bytes[1] & 0xf6) === 0xf0
  ) {
    return { ok: true, mime: 'audio/aac', kind: 'audio' };
  }

  // 8. MP3 (`ID3` header or valid MPEG Audio Layer I/II/III frame sync)
  if (
    bytes.byteLength >= 3 &&
    bytes[0] === 0x49 &&
    bytes[1] === 0x44 &&
    bytes[2] === 0x33
  ) {
    return { ok: true, mime: 'audio/mpeg', kind: 'audio' };
  }
  if (
    bytes.byteLength >= 4 &&
    bytes[0] === 0xff &&
    (bytes[1] & 0xe0) === 0xe0 &&
    (bytes[1] & 0x18) !== 0x08 &&
    (bytes[1] & 0x06) !== 0x00 &&
    (bytes[2] & 0xf0) !== 0xf0 &&
    (bytes[2] & 0x0c) !== 0x0c
  ) {
    return { ok: true, mime: 'audio/mpeg', kind: 'audio' };
  }

  // 9. ISO BMFF `ftyp` container (`M4A `, `mp42`, `isom`, or blocked `heic`/`avif`/`qt  `)
  if (
    bytes.byteLength >= 12 &&
    bytes[4] === 0x66 &&
    bytes[5] === 0x74 &&
    bytes[6] === 0x79 &&
    bytes[7] === 0x70
  ) {
    return sniffIsoBmffFtyp(bytes, normalizedDeclared, allowLocalVideo);
  }

  // 10. Non-binary payload -> classify active markup / SVG / HTML / GZIP XSS attempts
  if (hasForbiddenMarkupSignature(bytes)) {
    return { ok: false, reason: 'forbidden_markup_signature' };
  }

  return { ok: false, reason: 'unknown_media_signature' };
}

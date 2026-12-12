import type {
  BackgroundPlane25D,
  DecomposedBackgroundSet25D,
  DecomposedCharacterRig25D,
  DecomposedPart25D,
  DecomposedPartRole,
  FilmActor,
  FilmProjectGraph,
  StyleDNA,
} from '../types/film';
import type { StudioLocale } from '../types/studio';
import {
  isCanonicalAllowedMediaMime,
  normalizeDeclaredMediaMime,
  type CanonicalAllowedMediaMime,
} from './canonicalMediaMime';
import {
  ArchiveValidationError,
  MAX_ARCHIVE_COMPRESSED_BYTES,
  parseSafeJson,
  preflightVerifyZipCentralDir,
  toLocalizedArchiveError,
  validateArchiveEntryBlob,
  validateZipFilePreflight,
} from './archiveValidator';
import { remapMasterRigBlobs, triggerArchiveDownload } from './portableVaultArchive';
import { collectMasterRigBlobKeys, sanitizeBlobKeyOrNull } from './projectSchemaValidator';
import { scopeEpochGuard } from './scopeEpochGuard';
import { canvasToPngBlob, getBlobBitmap, loadBlob, makeId, saveBlob, withTransientBlobLease } from './db';
import { buildZipBlob, extractZipEntries, type ZipEntryInput } from './zipBuilder';
import { analyzeCanvasAnatomy } from './cartoonMotionEngine';
import {
  blitCroppedPartFromFullSourceRect,
  buildRiggedCharacterPackAsync,
  type LimbPartId,
} from './skeletonSkinEngine';
import { computeDepthAndNormalAsync } from './rigWorkerClient';
import { stripPaperBackgroundBfsRGBA } from './characterIntakeEngine';

function sanitizePackageMime(
  mime: string | undefined | null,
  fallback: CanonicalAllowedMediaMime
): CanonicalAllowedMediaMime {
  const normalized = normalizeDeclaredMediaMime(mime);
  return isCanonicalAllowedMediaMime(normalized) ? normalized : fallback;
}

export type CinemaLookId =
  | 'ghibli-watercolor'
  | 'klaus-3d-cel'
  | 'anime-makoto'
  | 'noir-35mm'
  | 'natural'
  | 'watercolor'
  | 'cinema-35mm'
  | 'vibrant-anime'
  | 'vintage-ink';

export type CinemaRefinerEngine = 'gpu-opencv' | 'gemini-neural';

export interface CloudPipelineStatus {
  online: boolean;
  url: string;
  device: string;
  mode: 'gpu-neural' | 'local-cv' | 'offline';
  models: string[];
  cuda?: boolean;
  opencv?: boolean;
  ffmpeg?: boolean;
  gemini?: boolean;
  voices?: Record<string, string>;
}

const CLOUD_URL_KEY = 'kagit:cloud-gpu-url:v1';
const LEGACY_CLOUD_URL_KEY = 'kagit_25d_pipeline_url';
const CLOUD_TOKEN_KEY = 'kagit:cloud-gpu-token:v1';

let cachedSessionCloudUrl: string | null = null;
let cachedSessionPipelineToken: string | null = null;
const pingStatusCache = new Map<string, { status: CloudPipelineStatus; ts: number }>();
const inFlightPipelineControllers = new Set<AbortController>();

function isLoopbackOrLocalHostname(hostname: string): boolean {
  const h = hostname.trim().toLowerCase().replace(/^\[|\]$/g, '');
  if (!h) return true;
  if (
    h === 'localhost' ||
    h === '127.0.0.1' ||
    h === '0.0.0.0' ||
    h === '::1' ||
    h.endsWith('.localhost') ||
    h.endsWith('.local')
  ) {
    return true;
  }
  if (/^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(h)) {
    return true;
  }
  return false;
}

/**
 * Validates a user-configured 2.5D pipeline endpoint under strict production CSP (`VETO-S2-11`):
 * - NEVER defaults to `http://localhost:8090` or `http://127.0.0.1`.
 * - When the page runs on `https:`, strictly refuses ALL `http:` URLs, ALL loopback/localhost
 *   addresses, and any cross-origin endpoint that would violate `connect-src 'self' blob: data:;`!
 */
export function isSafeCloudPipelineEndpoint(
  rawUrl: string | null | undefined,
  currentLoc?: { protocol?: string; origin?: string; hostname?: string }
): string {
  if (typeof rawUrl !== 'string') return '';
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  if (!trimmed) return '';

  let parsed: URL;
  try {
    const baseOrigin =
      currentLoc?.origin ||
      (typeof window !== 'undefined' && window.location?.origin
        ? window.location.origin
        : undefined);
    parsed = baseOrigin ? new URL(trimmed, baseOrigin) : new URL(trimmed);
  } catch {
    return '';
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return '';
  }
  if (parsed.username || parsed.password) {
    return '';
  }

  const pageProtocol =
    currentLoc?.protocol ??
    (typeof window !== 'undefined' && window.location?.protocol
      ? window.location.protocol
      : '');
  const pageOrigin =
    currentLoc?.origin ??
    (typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : '');

  if (pageProtocol === 'https:') {
    // VETO-S2-11: On HTTPS pages, NEVER call `http:` or `localhost` / `127.0.0.1`,
    // and enforce same-origin compliance with `connect-src 'self' blob: data:;`!
    if (parsed.protocol !== 'https:') {
      return '';
    }
    if (isLoopbackOrLocalHostname(parsed.hostname)) {
      return '';
    }
    if (pageOrigin && parsed.origin !== pageOrigin) {
      return '';
    }
  }

  return `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, '');
}

/**
 * Clears in-memory 2.5D pipeline endpoint/status caches and aborts any in-flight remote requests
 * during account sign-out / user switch (`VETO-S2-12`).
 */
export function clear25dRuntimeCaches(): void {
  cachedSessionCloudUrl = null;
  cachedSessionPipelineToken = null;
  pingStatusCache.clear();
  for (const ctrl of Array.from(inFlightPipelineControllers)) {
    try {
      ctrl.abort();
    } catch {
      // ignore abort errors
    }
  }
  inFlightPipelineControllers.clear();

  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.removeItem(CLOUD_URL_KEY);
      sessionStorage.removeItem(LEGACY_CLOUD_URL_KEY);
      sessionStorage.removeItem(CLOUD_TOKEN_KEY);
    }
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(LEGACY_CLOUD_URL_KEY);
      localStorage.removeItem(CLOUD_TOKEN_KEY);
    }
  } catch {
    // ignore storage access errors
  }
}

export function savePipelineAuthToken(token: string): void {
  const clean = typeof token === 'string' ? token.trim().slice(0, 512) : '';
  cachedSessionPipelineToken = clean;
  pingStatusCache.clear();
  try {
    if (typeof sessionStorage !== 'undefined') {
      if (!clean) {
        sessionStorage.removeItem(CLOUD_TOKEN_KEY);
      } else {
        sessionStorage.setItem(CLOUD_TOKEN_KEY, clean);
      }
    }
  } catch {
    // ignore storage restrictions
  }
}

export function loadPipelineAuthToken(): string {
  if (cachedSessionPipelineToken !== null) {
    return cachedSessionPipelineToken;
  }
  try {
    if (typeof sessionStorage !== 'undefined') {
      const raw = (sessionStorage.getItem(CLOUD_TOKEN_KEY) || '').trim().slice(0, 512);
      cachedSessionPipelineToken = raw;
      return raw;
    }
  } catch {
    // ignore storage restrictions
  }
  return '';
}

function buildPipelineAuthHeaders(extra?: Record<string, string>): Record<string, string> | undefined {
  const token = loadPipelineAuthToken();
  if (!token && !extra) return undefined;
  return {
    ...(extra ?? {}),
    ...(token ? { 'X-Pipeline-Token': token } : {}),
  };
}

function normalizePipelineSourceEngine(raw: string | undefined | null): 'cloud-gpu' | 'local-cv' {
  if (raw === 'gpu-neural' || raw === 'cloud-gpu') return 'cloud-gpu';
  return 'local-cv';
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  clear25dRuntimeCaches();
});

function createTrackedController(timeoutMs?: number): {
  ctrl: AbortController;
  release: () => void;
} {
  const ctrl = new AbortController();
  inFlightPipelineControllers.add(ctrl);
  let timer: ReturnType<typeof setTimeout> | null = null;
  if (timeoutMs && timeoutMs > 0) {
    timer = setTimeout(() => ctrl.abort(), timeoutMs);
    if (typeof (timer as unknown as { unref?: () => void })?.unref === 'function') {
      (timer as unknown as { unref: () => void }).unref();
    }
  }
  return {
    ctrl,
    release: () => {
      if (timer) clearTimeout(timer);
      inFlightPipelineControllers.delete(ctrl);
    },
  };
}

/**
 * Returns user-configured remote GPU pipeline URL ONLY if explicitly saved AND CSP-safe.
 * Never falls back to offline `http://localhost:8090` — empty string runs 100% zero-latency local CV!
 */
export function loadSavedCloudUrl(): string {
  if (cachedSessionCloudUrl !== null) {
    return isSafeCloudPipelineEndpoint(cachedSessionCloudUrl);
  }
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = (localStorage.getItem(CLOUD_URL_KEY) || '').trim();
      const safe = isSafeCloudPipelineEndpoint(raw);
      cachedSessionCloudUrl = safe;
      return safe;
    }
  } catch {
    // ignore storage restrictions
  }
  return '';
}

export function saveCloudUrl(url: string): void {
  const trimmed = url.trim();
  const safe = trimmed ? isSafeCloudPipelineEndpoint(trimmed) : '';
  cachedSessionCloudUrl = safe;
  pingStatusCache.clear();
  try {
    if (typeof localStorage !== 'undefined') {
      if (!safe) {
        localStorage.removeItem(CLOUD_URL_KEY);
      } else {
        localStorage.setItem(CLOUD_URL_KEY, safe);
      }
    }
  } catch {
    // ignore storage restrictions
  }
}

function resolveConfiguredCloudUrl(explicitUrl?: string): string {
  const raw = explicitUrl !== undefined ? explicitUrl : loadSavedCloudUrl();
  return isSafeCloudPipelineEndpoint(raw);
}

export async function pingCloudPipeline(baseUrl: string): Promise<CloudPipelineStatus> {
  const clean = isSafeCloudPipelineEndpoint(baseUrl);
  if (!clean) {
    return { online: false, url: '', device: 'browser', mode: 'offline', models: [] };
  }

  const cached = pingStatusCache.get(clean);
  if (cached && Date.now() - cached.ts < 5_000) {
    return cached.status;
  }

  const { ctrl, release } = createTrackedController(2_500);
  try {
    const authHeaders = buildPipelineAuthHeaders();
    const res = await fetch(`${clean}/health`, {
      ...(authHeaders ? { headers: authHeaders } : {}),
      signal: ctrl.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = parseSafeJson<{
      device?: string;
      mode?: 'gpu-neural' | 'cloud-gpu' | 'local-cv';
      models?: string[];
      cuda?: boolean;
      opencv?: boolean;
      ffmpeg?: boolean;
      gemini?: boolean;
      voices?: Record<string, string>;
    }>(await res.text(), { maxBytes: 256 * 1024, maxDepth: 8 });
    const status: CloudPipelineStatus = {
      online: true,
      url: clean,
      device: typeof data.device === 'string' ? data.device : 'cpu',
      mode: data.mode === 'gpu-neural' || data.mode === 'cloud-gpu' ? 'gpu-neural' : 'local-cv',
      models: Array.isArray(data.models) ? data.models.map(String) : [],
      cuda: Boolean(data.cuda),
      opencv: Boolean(data.opencv),
      ffmpeg: Boolean(data.ffmpeg),
      gemini: Boolean(data.gemini),
      voices: data.voices,
    };
    pingStatusCache.set(clean, { status, ts: Date.now() });
    return status;
  } catch {
    const offline: CloudPipelineStatus = {
      online: false,
      url: clean,
      device: 'browser',
      mode: 'offline',
      models: [],
    };
    pingStatusCache.set(clean, { status: offline, ts: Date.now() });
    return offline;
  } finally {
    release();
  }
}

/** Phase 5: Refines a 2.5D film frame on an explicitly configured remote CUDA/OpenCV or Neural backend */
export async function refineCinemaFrameRemote(
  sourceCanvas: HTMLCanvasElement,
  opts: {
    cloudUrl: string;
    look: CinemaLookId;
    engine: CinemaRefinerEngine;
    lightAngleDeg: number;
    styleDna: StyleDNA;
  }
): Promise<{ blob: Blob; objectUrl: string; engine: string; look: string; elapsedMs: number }> {
  const clean = isSafeCloudPipelineEndpoint(opts.cloudUrl);
  if (!clean) {
    throw new Error('Sinema dokusu sunucu adresi tanımlı değil');
  }
  const pngBlob = await canvasToPngBlob(sourceCanvas);
  const form = new FormData();
  form.append('file', pngBlob, 'frame.png');
  form.append('look', opts.look);
  form.append('engine', opts.engine);
  form.append('light_angle_deg', String(opts.lightAngleDeg));
  form.append('style_dna_json', JSON.stringify(opts.styleDna));

  const { ctrl, release } = createTrackedController(30_000);
  try {
    const authHeaders = buildPipelineAuthHeaders();
    const res = await fetch(`${clean}/api/v1/refine-frame`, {
      method: 'POST',
      ...(authHeaders ? { headers: authHeaders } : {}),
      body: form,
      signal: ctrl.signal,
    });
    if (!res.ok) {
      throw new Error('Sinema dokusu uygulanamadı');
    }
    const json = parseSafeJson<{
      refined_png_b64: string;
      engine: string;
      look: string;
      elapsed_ms: number;
    }>(await res.text(), { maxBytes: 24 * 1024 * 1024, maxDepth: 8 });
    const blob = base64PngToBlob(json.refined_png_b64);
    return {
      blob,
      objectUrl: URL.createObjectURL(blob),
      engine: json.engine,
      look: json.look,
      elapsedMs: json.elapsed_ms,
    };
  } finally {
    release();
  }
}

/** Synthesizes character voice on an explicitly configured remote server */
export async function synthesizeCharacterVoiceRemote(
  cloudUrl: string,
  text: string,
  emotion: string,
  voiceName = 'Puck'
): Promise<{ blob: Blob; engine: string }> {
  const clean = isSafeCloudPipelineEndpoint(cloudUrl);
  if (!clean) {
    throw new Error('Ses sunucusu tanımlı değil');
  }
  const { ctrl, release } = createTrackedController(25_000);
  try {
    const res = await fetch(`${clean}/api/v1/synthesize-voice`, {
      method: 'POST',
      headers: buildPipelineAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ text, emotion, voice_name: voiceName }),
      signal: ctrl.signal,
    });
    if (!res.ok) {
      throw new Error('Seslendirme oluşturulamadı');
    }
    const engine = res.headers.get('X-Voice-Engine') || 'studio-voice';
    const blob = await res.blob();
    return { blob, engine };
  } finally {
    release();
  }
}

/** Transcodes recorded video into broadcast-ready MP4 via remote server when configured */
export async function transcodeBroadcastMp4Remote(
  cloudUrl: string,
  rawVideoBlob: Blob,
  inputExt: string,
  cinemaLook: CinemaLookId | 'none' = 'none'
): Promise<Blob> {
  const clean = isSafeCloudPipelineEndpoint(cloudUrl);
  if (!clean) {
    throw new Error('Dönüştürme sunucusu tanımlı değil');
  }
  const form = new FormData();
  form.append('file', rawVideoBlob, `movie.${inputExt}`);
  form.append('cinema_look', cinemaLook);

  const { ctrl, release } = createTrackedController(60_000);
  try {
    const authHeaders = buildPipelineAuthHeaders();
    const res = await fetch(`${clean}/api/v1/transcode-mp4`, {
      method: 'POST',
      ...(authHeaders ? { headers: authHeaders } : {}),
      body: form,
      signal: ctrl.signal,
    });
    if (!res.ok) {
      throw new Error('MP4 dışa aktarma tamamlanamadı');
    }
    return await res.blob();
  } finally {
    release();
  }
}

function base64PngToBlob(b64: string): Blob {
  const clean = b64.includes(',') ? b64.split(',')[1] : b64;
  const bin = atob(clean);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const validated = validateArchiveEntryBlob('blobs/remote_frame.png', bytes, 'image/png', {
    defaultKind: 'image',
  });
  return new Blob([bytes], { type: validated.safeMime });
}

// ============================================================================
// 1. PURE DEPTH + SURFACE NORMAL MAP GENERATOR (Works in Node & Browser!)
// ============================================================================

export { computeDepthAndNormalRGBA } from './normalMapEngine';

function ensureTransparentCharacterCanvas(
  source: HTMLCanvasElement | ImageBitmap
): HTMLCanvasElement {
  const w = source.width;
  const h = source.height;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(source, 0, 0, w, h);

  const img = ctx.getImageData(0, 0, w, h);
  if (stripPaperBackgroundBfsRGBA(img.data, w, h)) {
    ctx.putImageData(img, 0, 0);
  }
  return c;
}

function distSqPointToSegment25D(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  if (lenSq <= 1e-10) {
    const dx = px - ax;
    const dy = py - ay;
    return dx * dx + dy * dy;
  }
  let t = ((px - ax) * abx + (py - ay) * aby) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const qx = ax + abx * t;
  const qy = ay + aby * t;
  const dx = px - qx;
  const dy = py - qy;
  return dx * dx + dy * dy;
}

interface SilhouetteRegionAnalysis {
  totalOpaque: number;
  hasNeckNarrowing: boolean;
  hasLegSplit: boolean;
  hasWidthProtrusions: boolean;
  hasLeftExtension: boolean;
  hasRightExtension: boolean;
  isElongated: boolean;
}

function analyzeDecomposeSilhouette(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  anatomy: ReturnType<typeof analyzeCanvasAnatomy>
): SilhouetteRegionAnalysis {
  let totalOpaque = 0;
  const rowWidths = new Int32Array(h);
  const rowRuns = new Uint8Array(h);
  const rowMinX = new Int32Array(h).fill(w);
  const rowMaxX = new Int32Array(h).fill(-1);
  const gapThresh = Math.max(2, Math.round(w * 0.025));

  for (let y = 0; y < h; y++) {
    const rowBase = y * w;
    let inRun = false;
    let gapLen = 0;
    let runs = 0;
    let minX = w;
    let maxX = -1;
    for (let x = 0; x < w; x++) {
      const a = rgba[(rowBase + x) * 4 + 3];
      if (a > 28) {
        totalOpaque++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (!inRun) {
          if (runs === 0 || gapLen >= gapThresh) {
            runs++;
          }
          inRun = true;
        }
        gapLen = 0;
      } else if (inRun) {
        gapLen++;
        if (gapLen >= gapThresh) {
          inRun = false;
        }
      }
    }
    rowMinX[y] = minX;
    rowMaxX[y] = maxX;
    rowWidths[y] = maxX >= minX ? maxX - minX + 1 : 0;
    rowRuns[y] = runs;
  }

  const neckY = Math.max(1, Math.min(h - 2, Math.round(anatomy.headEndV * (h - 1))));
  const hipY = Math.max(neckY + 1, Math.min(h - 1, Math.round(anatomy.hipV * (h - 1))));

  let headMaxW = 0;
  const headY0 = Math.max(0, Math.round(h * 0.03));
  const headY1 = Math.max(headY0, neckY - 2);
  for (let y = headY0; y <= headY1; y++) {
    if (rowWidths[y] > headMaxW) headMaxW = rowWidths[y];
  }

  let neckMinW = w;
  const neckBand = Math.max(2, Math.round(h * 0.07));
  for (let y = Math.max(0, neckY - neckBand); y <= Math.min(h - 1, neckY + neckBand); y++) {
    if (rowWidths[y] > 0 && rowWidths[y] < neckMinW) neckMinW = rowWidths[y];
  }

  const torsoWidths: number[] = [];
  let torsoMaxW = 0;
  let midMultiRunRows = 0;
  const midY0 = Math.min(h - 1, neckY + Math.max(1, Math.round(h * 0.04)));
  const midY1 = Math.max(midY0, hipY);
  for (let y = midY0; y <= midY1; y++) {
    if (rowWidths[y] > 0) {
      torsoWidths.push(rowWidths[y]);
      if (rowWidths[y] > torsoMaxW) torsoMaxW = rowWidths[y];
    }
    if (rowRuns[y] >= 2) midMultiRunRows++;
  }
  torsoWidths.sort((a, b) => a - b);
  const torsoMedianW =
    torsoWidths.length > 0 ? torsoWidths[Math.floor(torsoWidths.length * 0.45)] : torsoMaxW;

  let widthSpikeRows = 0;
  const centerPx = anatomy.centerX * (w - 1);
  let leftExtRows = 0;
  let rightExtRows = 0;
  const extThreshold = Math.max(4, torsoMedianW * 0.62);
  for (let y = neckY; y <= midY1; y++) {
    if (torsoMedianW > 0 && rowWidths[y] > torsoMedianW * 1.28) widthSpikeRows++;
    if (rowMaxX[y] >= rowMinX[y]) {
      if (centerPx - rowMinX[y] > extThreshold) leftExtRows++;
      if (rowMaxX[y] - centerPx > extThreshold) rightExtRows++;
    }
  }

  let lowerMultiRunRows = 0;
  const botY1 = Math.min(h - 1, Math.round(h * 0.96));
  for (let y = hipY; y <= botY1; y++) {
    if (rowRuns[y] >= 2) lowerMultiRunRows++;
  }

  const hasNeckNarrowing =
    headMaxW > 4 &&
    torsoMaxW > 4 &&
    neckMinW < Math.min(headMaxW, torsoMaxW) * 0.80;
  const hasLegSplit =
    anatomy.bipedal ||
    lowerMultiRunRows >= Math.max(3, Math.round((botY1 - hipY + 1) * 0.18));
  const hasWidthProtrusions =
    midMultiRunRows >= Math.max(2, Math.round((midY1 - midY0 + 1) * 0.14)) ||
    widthSpikeRows >= 2;
  const isElongated = Math.max(w, h) / Math.max(1, Math.min(w, h)) >= 1.38;

  return {
    totalOpaque,
    hasNeckNarrowing,
    hasLegSplit,
    hasWidthProtrusions,
    hasLeftExtension: midMultiRunRows >= 2 || leftExtRows >= 2,
    hasRightExtension: midMultiRunRows >= 2 || rightExtRows >= 2,
    isElongated,
  };
}

interface CreatureDecomposeSpec {
  role: DecomposedPartRole;
  label: string;
  zIndex: number;
  rigidity: number;
  boneIndices: number[];
  pivotBoneIdx: number;
}

function getCreatureDecomposeSpecs(
  creatureClass: string
): CreatureDecomposeSpec[] {
  if (creatureClass === 'quadruped') {
    return [
      { role: 'torso', label: 'Gövde', zIndex: 4, rigidity: 0.65, boneIndices: [0, 1, 2], pivotBoneIdx: 0 },
      { role: 'scarf', label: 'Kuyruk', zIndex: 1, rigidity: 0.35, boneIndices: [17, 18], pivotBoneIdx: 17 },
      { role: 'leg_l', label: 'Arka Sol', zIndex: 2, rigidity: 0.72, boneIndices: [11, 12, 13], pivotBoneIdx: 11 },
      { role: 'leg_r', label: 'Arka Sağ', zIndex: 3, rigidity: 0.72, boneIndices: [14, 15, 16], pivotBoneIdx: 14 },
      { role: 'arm_l', label: 'Ön Sol', zIndex: 2, rigidity: 0.68, boneIndices: [5, 6, 7], pivotBoneIdx: 5 },
      { role: 'arm_r', label: 'Ön Sağ', zIndex: 5, rigidity: 0.68, boneIndices: [8, 9, 10], pivotBoneIdx: 8 },
      { role: 'head', label: 'Baş', zIndex: 6, rigidity: 1.0, boneIndices: [3, 4], pivotBoneIdx: 3 },
    ];
  }
  if (creatureClass === 'avian_winged') {
    return [
      { role: 'torso', label: 'Gövde', zIndex: 4, rigidity: 0.65, boneIndices: [0, 1], pivotBoneIdx: 0 },
      { role: 'scarf', label: 'Kuyruk', zIndex: 1, rigidity: 0.38, boneIndices: [14, 15], pivotBoneIdx: 14 },
      { role: 'leg_l', label: 'Sol Ayak', zIndex: 2, rigidity: 0.72, boneIndices: [10, 11], pivotBoneIdx: 10 },
      { role: 'leg_r', label: 'Sağ Ayak', zIndex: 2, rigidity: 0.72, boneIndices: [12, 13], pivotBoneIdx: 12 },
      { role: 'arm_l', label: 'Sol Kanat', zIndex: 3, rigidity: 0.58, boneIndices: [4, 5, 6], pivotBoneIdx: 4 },
      { role: 'arm_r', label: 'Sağ Kanat', zIndex: 6, rigidity: 0.58, boneIndices: [7, 8, 9], pivotBoneIdx: 7 },
      { role: 'head', label: 'Baş', zIndex: 5, rigidity: 1.0, boneIndices: [2, 3], pivotBoneIdx: 2 },
    ];
  }
  if (creatureClass === 'biped_tailed') {
    return [
      { role: 'torso', label: 'Gövde', zIndex: 4, rigidity: 0.65, boneIndices: [0, 1, 11], pivotBoneIdx: 0 },
      { role: 'scarf', label: 'Kuyruk', zIndex: 1, rigidity: 0.38, boneIndices: [21, 22, 23], pivotBoneIdx: 21 },
      { role: 'leg_l', label: 'Sol Bacak', zIndex: 2, rigidity: 0.72, boneIndices: [7, 8, 17, 18], pivotBoneIdx: 7 },
      { role: 'leg_r', label: 'Sağ Bacak', zIndex: 2, rigidity: 0.72, boneIndices: [9, 10, 19, 20], pivotBoneIdx: 9 },
      { role: 'arm_l', label: 'Sol Kol', zIndex: 3, rigidity: 0.62, boneIndices: [3, 4, 13, 14], pivotBoneIdx: 3 },
      { role: 'arm_r', label: 'Sağ Kol', zIndex: 6, rigidity: 0.62, boneIndices: [5, 6, 15, 16], pivotBoneIdx: 5 },
      { role: 'head', label: 'Baş', zIndex: 5, rigidity: 1.0, boneIndices: [2, 12], pivotBoneIdx: 2 },
    ];
  }
  if (creatureClass === 'aquatic_fish') {
    return [
      { role: 'torso', label: 'Gövde', zIndex: 4, rigidity: 0.65, boneIndices: [1, 2, 6, 7, 8, 9], pivotBoneIdx: 1 },
      { role: 'scarf', label: 'Kuyruk', zIndex: 2, rigidity: 0.35, boneIndices: [3, 4, 5], pivotBoneIdx: 3 },
      { role: 'head', label: 'Baş', zIndex: 5, rigidity: 0.95, boneIndices: [0, 10], pivotBoneIdx: 0 },
    ];
  }
  // serpentine_tentacle
  return [
    { role: 'torso', label: 'Gövde', zIndex: 4, rigidity: 0.55, boneIndices: [4, 5, 6, 7, 8, 9], pivotBoneIdx: 6 },
    { role: 'scarf', label: 'Kuyruk', zIndex: 2, rigidity: 0.32, boneIndices: [10, 11, 12, 13, 14, 15], pivotBoneIdx: 10 },
    { role: 'head', label: 'Baş', zIndex: 5, rigidity: 0.95, boneIndices: [0, 1, 2, 3], pivotBoneIdx: 2 },
  ];
}

function applyTorsoShadingAtop(
  pctx: CanvasRenderingContext2D,
  pw: number,
  ph: number,
  styleDna: StyleDNA
): void {
  pctx.save();
  pctx.globalCompositeOperation = 'source-atop';
  pctx.fillStyle = styleDna.palette[0] || '#26221F';
  pctx.globalAlpha = 0.25;
  pctx.beginPath();
  pctx.ellipse(pw * 0.5, ph * 0.34, pw * 0.32, ph * 0.24, 0, 0, Math.PI * 2);
  pctx.fill();
  pctx.restore();
}

export async function decomposeCharacterLocally(
  source: HTMLCanvasElement | ImageBitmap,
  styleDna: StyleDNA
): Promise<DecomposedCharacterRig25D> {
  const clean = ensureTransparentCharacterCanvas(source);
  const W = clean.width;
  const H = clean.height;
  const ctx = clean.getContext('2d', { willReadFrequently: true })!;
  const imgData = ctx.getImageData(0, 0, W, H);
  const d = imgData.data;

  let minX = W;
  let minY = H;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (d[(y * W + x) * 4 + 3] > 28) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) {
    minX = 0;
    minY = 0;
    maxX = W - 1;
    maxY = H - 1;
  }

  const rawW = maxX - minX + 1;
  const rawH = maxY - minY + 1;
  const bw = Math.min(W, Math.max(16, rawW));
  const bh = Math.min(H, Math.max(16, rawH));
  const cropX = Math.max(0, Math.min(W - bw, minX - Math.floor((bw - rawW) / 2)));
  const cropY = Math.max(0, Math.min(H - bh, minY - Math.floor((bh - rawH) / 2)));

  const cropC = document.createElement('canvas');
  cropC.width = bw;
  cropC.height = bh;
  cropC
    .getContext('2d', { willReadFrequently: true })!
    .drawImage(clean, cropX, cropY, bw, bh, 0, 0, bw, bh);
  const anatomy = analyzeCanvasAnatomy(cropC);
  const pack = await buildRiggedCharacterPackAsync(cropC, anatomy);

  const parts: DecomposedPart25D[] = [];
  const roleMeta: {
    role: DecomposedPartRole;
    label: string;
    zIndex: number;
    rigidity: number;
  }[] = [
    { role: 'leg_l', label: 'Sol Bacak', zIndex: 1, rigidity: 0.72 },
    { role: 'leg_r', label: 'Sağ Bacak', zIndex: 2, rigidity: 0.72 },
    { role: 'arm_l', label: 'Sol Kol', zIndex: 3, rigidity: 0.62 },
    { role: 'torso', label: 'Gövde', zIndex: 4, rigidity: 0.65 },
    { role: 'arm_r', label: 'Sağ Kol', zIndex: 5, rigidity: 0.62 },
    { role: 'head', label: 'Baş', zIndex: 6, rigidity: 1.0 },
  ];

  const emitFromPackRoles = async (enabledRoles: Set<DecomposedPartRole>) => {
    const filledCtx = pack.filledCanvas.getContext('2d', { willReadFrequently: true });
    const filledRgba = filledCtx ? filledCtx.getImageData(0, 0, bw, bh).data : null;
    const claimedByChild = new Uint8Array(bw * bh);

    for (const rm of roleMeta) {
      if (rm.role === 'torso' || !enabledRoles.has(rm.role)) continue;
      const partId = rm.role as LimbPartId;
      const seg = pack.parts[partId];
      if (!seg || seg.pixelCount < 4) continue;
      const patch = seg.croppedPatch;
      if (patch && patch.cropW > 0 && patch.cropH > 0) {
        for (let py = 0; py < patch.cropH; py++) {
          const gy = patch.cropY + py;
          if (gy < 0 || gy >= bh) continue;
          for (let px = 0; px < patch.cropW; px++) {
            const gx = patch.cropX + px;
            if (gx < 0 || gx >= bw) continue;
            if (patch.rgba[(py * patch.cropW + px) * 4 + 3] > 128) {
              claimedByChild[gy * bw + gx] = 1;
            }
          }
        }
      }
    }

    for (const rm of roleMeta) {
      if (!enabledRoles.has(rm.role)) continue;
      const partId = rm.role as LimbPartId;
      const seg = pack.parts[partId];
      if (!seg || seg.pixelCount < 4) continue;

      if (rm.role === 'torso' && filledRgba && enabledRoles.size < 6) {
        // Re-collect torso + any un-emitted region pixels so nothing gets lost when limbs don't exist
        let tMinX = bw;
        let tMinY = bh;
        let tMaxX = -1;
        let tMaxY = -1;
        const torsoPatch = seg.croppedPatch;
        const torsoKeep = new Uint8ClampedArray(bw * bh * 4);
        for (let y = 0; y < bh; y++) {
          for (let x = 0; x < bw; x++) {
            const idx = y * bw + x;
            const o = idx * 4;
            const fa = filledRgba[o + 3];
            if (fa <= 28) continue;
            let keep = !claimedByChild[idx];
            if (!keep && torsoPatch) {
              const lx = x - torsoPatch.cropX;
              const ly = y - torsoPatch.cropY;
              if (lx >= 0 && lx < torsoPatch.cropW && ly >= 0 && ly < torsoPatch.cropH) {
                if (torsoPatch.rgba[(ly * torsoPatch.cropW + lx) * 4 + 3] > 28) keep = true;
              }
            }
            if (keep) {
              torsoKeep[o] = filledRgba[o];
              torsoKeep[o + 1] = filledRgba[o + 1];
              torsoKeep[o + 2] = filledRgba[o + 2];
              torsoKeep[o + 3] = fa;
              if (x < tMinX) tMinX = x;
              if (x > tMaxX) tMaxX = x;
              if (y < tMinY) tMinY = y;
              if (y > tMaxY) tMaxY = y;
            }
          }
        }
        if (tMaxX < tMinX || tMaxY < tMinY) continue;
        const sx1 = Math.min(bw, tMaxX + 3);
        const sy1 = Math.min(bh, tMaxY + 3);
        const sx0 = Math.max(0, Math.min(tMinX - 2, sx1 - 8));
        const sy0 = Math.max(0, Math.min(tMinY - 2, sy1 - 8));
        const pw = Math.max(1, sx1 - sx0);
        const ph = Math.max(1, sy1 - sy0);

        const pc = document.createElement('canvas');
        pc.width = pw;
        pc.height = ph;
        const pctx = pc.getContext('2d', { willReadFrequently: true })!;
        const pImg = pctx.createImageData(pw, ph);
        for (let py = 0; py < ph; py++) {
          const sy = sy0 + py;
          if (sy < 0 || sy >= bh) continue;
          for (let px = 0; px < pw; px++) {
            const sx = sx0 + px;
            if (sx < 0 || sx >= bw) continue;
            const so = (sy * bw + sx) * 4;
            const doff = (py * pw + px) * 4;
            pImg.data[doff] = torsoKeep[so];
            pImg.data[doff + 1] = torsoKeep[so + 1];
            pImg.data[doff + 2] = torsoKeep[so + 2];
            pImg.data[doff + 3] = torsoKeep[so + 3];
          }
        }
        pctx.putImageData(pImg, 0, 0);
        applyTorsoShadingAtop(pctx, pw, ph, styleDna);
        const blobKey = await saveBlob(await canvasToPngBlob(pc));
        pc.width = 0;
        pc.height = 0;
        parts.push({
          id: makeId('p25'),
          role: 'torso',
          label: rm.label,
          blobKey,
          x: cropX + sx0,
          y: cropY + sy0,
          w: pw,
          h: ph,
          pivotX: Math.max(0, Math.min(pw, Math.round(seg.root.x * bw - sx0))),
          pivotY: Math.max(0, Math.min(ph, Math.round(seg.root.y * bh - sy0))),
          zIndex: rm.zIndex,
          rigidity: rm.rigidity,
        });
        continue;
      }

      const sx1 = Math.min(bw, Math.ceil(seg.u1 * bw) + 2);
      const sy1 = Math.min(bh, Math.ceil(seg.v1 * bh) + 2);
      const sx0 = Math.max(0, Math.min(Math.floor(seg.u0 * bw) - 2, sx1 - 8));
      const sy0 = Math.max(0, Math.min(Math.floor(seg.v0 * bh) - 2, sy1 - 8));
      const pw = Math.max(1, sx1 - sx0);
      const ph = Math.max(1, sy1 - sy0);

      const pc = document.createElement('canvas');
      pc.width = pw;
      pc.height = ph;
      const pctx = pc.getContext('2d')!;
      // Blit directly from cropped limb patch (0 lazy full-actor `seg.canvas` materializations!)
      blitCroppedPartFromFullSourceRect(pctx, pack, partId, sx0, sy0, pw, ph, 0, 0, pw, ph);
      if (rm.role === 'torso') {
        applyTorsoShadingAtop(pctx, pw, ph, styleDna);
      }

      const blobKey = await saveBlob(await canvasToPngBlob(pc));
      pc.width = 0;
      pc.height = 0;
      parts.push({
        id: makeId('p25'),
        role: rm.role,
        label: rm.label,
        blobKey,
        x: cropX + sx0,
        y: cropY + sy0,
        w: pw,
        h: ph,
        pivotX: Math.max(0, Math.min(pw, Math.round(seg.root.x * bw - sx0))),
        pivotY: Math.max(0, Math.min(ph, Math.round(seg.root.y * bh - sy0))),
        zIndex: rm.zIndex,
        rigidity: rm.rigidity,
      });
    }
  };

  if (pack.useMultiPart) {
    await emitFromPackRoles(new Set(roleMeta.map((r) => r.role)));
  } else {
    const fctx = pack.filledCanvas.getContext('2d', { willReadFrequently: true });
    const filledRgba = fctx ? fctx.getImageData(0, 0, bw, bh).data : d;
    const sil = analyzeDecomposeSilhouette(filledRgba, bw, bh, anatomy);
    const minPartPx = Math.max(20, Math.round(sil.totalOpaque * 0.03));

    const mesh = pack.skinnedMesh;
    const isArticulatedCreature =
      pack.creatureClass !== 'humanoid' &&
      pack.creatureClass !== 'amorphous_vehicle' &&
      Boolean(mesh && mesh.bones.length >= 6) &&
      (sil.hasLegSplit ||
        sil.hasNeckNarrowing ||
        sil.hasWidthProtrusions ||
        (pack.autoRigReport?.quality.limbSeparation ?? 0) >= 0.25 ||
        ((pack.creatureClass === 'aquatic_fish' || pack.creatureClass === 'serpentine_tentacle') &&
          sil.isElongated));

    if (isArticulatedCreature && mesh) {
      const specs = getCreatureDecomposeSpecs(pack.creatureClass);
      const boneToGroup = new Int8Array(mesh.bones.length).fill(0);
      for (let g = 0; g < specs.length; g++) {
        for (const bi of specs[g].boneIndices) {
          if (bi >= 0 && bi < boneToGroup.length) boneToGroup[bi] = g;
        }
      }

      const pxGroup = new Int8Array(bw * bh).fill(-1);
      const groupCounts = new Int32Array(specs.length);
      for (let y = 0; y < bh; y++) {
        const v = y / Math.max(1, bh - 1);
        const row = y * bw;
        for (let x = 0; x < bw; x++) {
          const idx = row + x;
          if (filledRgba[idx * 4 + 3] <= 28) continue;
          const u = x / Math.max(1, bw - 1);
          let bestBi = 0;
          let bestD2 = Infinity;
          for (let bi = 0; bi < mesh.bones.length; bi++) {
            const bn = mesh.bones[bi];
            const d2 = distSqPointToSegment25D(u, v, bn.start.x, bn.start.y, bn.end.x, bn.end.y);
            if (d2 < bestD2) {
              bestD2 = d2;
              bestBi = bi;
            }
          }
          const grp = boneToGroup[bestBi];
          pxGroup[idx] = grp;
          groupCounts[grp]++;
        }
      }

      // Merge tiny groups back into torso (group 0) so we never emit degenerate fragments
      for (let i = 0; i < pxGroup.length; i++) {
        const grp = pxGroup[i];
        if (grp > 0 && groupCounts[grp] < minPartPx) {
          pxGroup[i] = 0;
          groupCounts[0]++;
        }
      }

      const gMinX = new Int32Array(specs.length).fill(bw);
      const gMaxX = new Int32Array(specs.length).fill(-1);
      const gMinY = new Int32Array(specs.length).fill(bh);
      const gMaxY = new Int32Array(specs.length).fill(-1);
      const activeGroups = new Int32Array(specs.length);
      for (let y = 0; y < bh; y++) {
        const row = y * bw;
        for (let x = 0; x < bw; x++) {
          const grp = pxGroup[row + x];
          if (grp < 0) continue;
          activeGroups[grp]++;
          if (x < gMinX[grp]) gMinX[grp] = x;
          if (x > gMaxX[grp]) gMaxX[grp] = x;
          if (y < gMinY[grp]) gMinY[grp] = y;
          if (y > gMaxY[grp]) gMaxY[grp] = y;
        }
      }

      const nonEmptyCount = specs.filter((_, gi) => activeGroups[gi] >= minPartPx).length;
      if (nonEmptyCount >= 2) {
        for (let gi = 0; gi < specs.length; gi++) {
          if (activeGroups[gi] < minPartPx || gMaxX[gi] < gMinX[gi]) continue;
          const sp = specs[gi];
          const pivBone = mesh.bones[Math.max(0, Math.min(mesh.bones.length - 1, sp.pivotBoneIdx))];
          const pivX = pivBone.start.x * bw;
          const pivY = pivBone.start.y * bh;
          const sx1 = Math.min(bw, gMaxX[gi] + 3);
          const sy1 = Math.min(bh, gMaxY[gi] + 3);
          const sx0 = Math.max(0, Math.min(gMinX[gi] - 2, sx1 - 8));
          const sy0 = Math.max(0, Math.min(gMinY[gi] - 2, sy1 - 8));
          const pw = Math.max(1, sx1 - sx0);
          const ph = Math.max(1, sy1 - sy0);

          const pc = document.createElement('canvas');
          pc.width = pw;
          pc.height = ph;
          const pctx = pc.getContext('2d', { willReadFrequently: true })!;
          const pImg = pctx.createImageData(pw, ph);
          for (let py = 0; py < ph; py++) {
            const sy = sy0 + py;
            if (sy < 0 || sy >= bh) continue;
            for (let px = 0; px < pw; px++) {
              const sx = sx0 + px;
              if (sx < 0 || sx >= bw) continue;
              const sIdx = sy * bw + sx;
              if (pxGroup[sIdx] !== gi) continue;
              const so = sIdx * 4;
              const doff = (py * pw + px) * 4;
              pImg.data[doff] = filledRgba[so];
              pImg.data[doff + 1] = filledRgba[so + 1];
              pImg.data[doff + 2] = filledRgba[so + 2];
              pImg.data[doff + 3] = filledRgba[so + 3];
            }
          }
          pctx.putImageData(pImg, 0, 0);
          if (sp.role === 'torso') applyTorsoShadingAtop(pctx, pw, ph, styleDna);
          const blobKey = await saveBlob(await canvasToPngBlob(pc));
          pc.width = 0;
          pc.height = 0;
          parts.push({
            id: makeId('p25'),
            role: sp.role,
            label: sp.label,
            blobKey,
            x: cropX + sx0,
            y: cropY + sy0,
            w: pw,
            h: ph,
            pivotX: Math.max(0, Math.min(pw, Math.round(pivX - sx0))),
            pivotY: Math.max(0, Math.min(ph, Math.round(pivY - sy0))),
            zIndex: sp.zIndex,
            rigidity: sp.rigidity,
          });
        }
      }
    } else if (
      sil.hasNeckNarrowing ||
      sil.hasLegSplit ||
      sil.hasWidthProtrusions ||
      (pack.autoRigReport?.secondaryChains.length ?? 0) > 0
    ) {
      const enabled = new Set<DecomposedPartRole>(['torso']);
      const headSeg = pack.parts.head;
      if (
        headSeg &&
        headSeg.pixelCount >= minPartPx &&
        (sil.hasNeckNarrowing ||
          sil.hasLegSplit ||
          (sil.hasWidthProtrusions && anatomy.headEndV >= 0.14 && anatomy.headEndV <= 0.45))
      ) {
        enabled.add('head');
      }
      if (
        sil.hasLegSplit &&
        pack.parts.leg_l?.pixelCount >= minPartPx &&
        pack.parts.leg_r?.pixelCount >= minPartPx
      ) {
        enabled.add('leg_l');
        enabled.add('leg_r');
      }
      if (sil.hasWidthProtrusions) {
        if (sil.hasLeftExtension && pack.parts.arm_l?.pixelCount >= minPartPx) {
          enabled.add('arm_l');
        }
        if (sil.hasRightExtension && pack.parts.arm_r?.pixelCount >= minPartPx) {
          enabled.add('arm_r');
        }
      }
      if (enabled.size >= 2) {
        await emitFromPackRoles(enabled);
      }
    }
  }

  if (parts.length === 0) {
    const blobKey = await saveBlob(await canvasToPngBlob(pack.filledCanvas));
    parts.push({
      id: makeId('p25'),
      role: 'torso',
      label: 'Gövde',
      blobKey,
      x: cropX,
      y: cropY,
      w: bw,
      h: bh,
      pivotX: Math.round(anatomy.centerX * bw),
      pivotY: Math.round(anatomy.hipV * bh),
      zIndex: 4,
      rigidity: 0.72,
    });
  }

  const mapW = 256;
  const mapH = Math.max(64, Math.round((H / Math.max(1, W)) * mapW));
  const mc = document.createElement('canvas');
  mc.width = mapW;
  mc.height = mapH;
  const mctx = mc.getContext('2d', { willReadFrequently: true })!;
  mctx.drawImage(clean, 0, 0, mapW, mapH);
  const mRgba = mctx.getImageData(0, 0, mapW, mapH).data;
  const { depthRgba, normalRgba } = await computeDepthAndNormalAsync(mRgba, mapW, mapH);

  const dc = document.createElement('canvas');
  dc.width = mapW;
  dc.height = mapH;
  dc.getContext('2d')!.putImageData(
    new ImageData(new Uint8ClampedArray(depthRgba), mapW, mapH),
    0,
    0
  );

  const nc = document.createElement('canvas');
  nc.width = mapW;
  nc.height = mapH;
  nc.getContext('2d')!.putImageData(
    new ImageData(new Uint8ClampedArray(normalRgba), mapW, mapH),
    0,
    0
  );

  const [depthBlobKey, normalBlobKey] = await Promise.all([
    saveBlob(await canvasToPngBlob(dc)),
    saveBlob(await canvasToPngBlob(nc)),
  ]);

  pack.disposeLazyCanvases?.();
  clean.width = 0;
  clean.height = 0;
  cropC.width = 0;
  cropC.height = 0;
  mc.width = 0;
  mc.height = 0;
  dc.width = 0;
  dc.height = 0;
  nc.width = 0;
  nc.height = 0;

  return {
    parts,
    depthBlobKey,
    normalBlobKey,
    sourceEngine: 'local-cv',
    createdAt: new Date().toISOString(),
  };
}

export interface DecomposedDepthAndNormalTextures {
  depthBitmap: ImageBitmap | null;
  normalBitmap: ImageBitmap | null;
}

/**
 * Loads server-computed or local-CV `depthBlobKey` & `normalBlobKey` textures cleanly
 * for WebGL2 `UNIT 1 u_normalTex` and `UNIT 2 u_texHeight` without main-thread recomputation.
 */
export async function loadDecomposedDepthAndNormalTextures(
  decomposed: Pick<DecomposedCharacterRig25D, 'depthBlobKey' | 'normalBlobKey'> | null | undefined
): Promise<DecomposedDepthAndNormalTextures> {
  if (!decomposed) {
    return { depthBitmap: null, normalBitmap: null };
  }
  const [depthBitmap, normalBitmap] = await Promise.all([
    decomposed.depthBlobKey ? getBlobBitmap(decomposed.depthBlobKey) : Promise.resolve(null),
    decomposed.normalBlobKey ? getBlobBitmap(decomposed.normalBlobKey) : Promise.resolve(null),
  ]);
  return { depthBitmap, normalBitmap };
}

export async function decomposeCharacterPipeline(
  source: HTMLCanvasElement | ImageBitmap,
  styleDna: StyleDNA,
  cloudUrl?: string
): Promise<DecomposedCharacterRig25D> {
  const clean = resolveConfiguredCloudUrl(cloudUrl);
  if (clean) {
    const { ctrl, release } = createTrackedController(25_000);
    try {
      const srcCanvas = ensureTransparentCharacterCanvas(source);
      const pngBlob = await canvasToPngBlob(srcCanvas);
      const form = new FormData();
      form.append('file', pngBlob, 'character.png');
      const authHeaders = buildPipelineAuthHeaders();
      const res = await fetch(`${clean}/api/v1/decompose-character`, {
        method: 'POST',
        ...(authHeaders ? { headers: authHeaders } : {}),
        body: form,
        signal: ctrl.signal,
      });
      if (res.ok) {
        const json = parseSafeJson<{
          source_engine?: 'cloud-gpu' | 'gpu-neural' | 'local-cv';
          depth_png_b64?: string;
          normal_png_b64?: string;
          parts: {
            role: DecomposedPartRole;
            label: string;
            png_b64: string;
            x: number;
            y: number;
            w: number;
            h: number;
            pivot_x: number;
            pivot_y: number;
            z_index: number;
            rigidity: number;
          }[];
        }>(await res.text(), { maxBytes: 24 * 1024 * 1024, maxDepth: 12 });

        return await withTransientBlobLease(
          async (lease) => {
            const parts: DecomposedPart25D[] = [];
            for (const p of json.parts) {
              const blobKey = await lease.saveLeasedBlob(
                base64PngToBlob(p.png_b64),
                makeId('blob')
              );
              parts.push({
                id: makeId('p25'),
                role: p.role,
                label: p.label,
                blobKey,
                x: p.x,
                y: p.y,
                w: p.w,
                h: p.h,
                pivotX: p.pivot_x,
                pivotY: p.pivot_y,
                zIndex: p.z_index,
                rigidity: p.rigidity,
              });
            }
            const depthBlobKey = json.depth_png_b64
              ? await lease.saveLeasedBlob(base64PngToBlob(json.depth_png_b64), makeId('blob'))
              : null;
            const normalBlobKey = json.normal_png_b64
              ? await lease.saveLeasedBlob(base64PngToBlob(json.normal_png_b64), makeId('blob'))
              : null;
            lease.commit();
            return {
              parts,
              depthBlobKey,
              normalBlobKey,
              sourceEngine: normalizePipelineSourceEngine(json.source_engine),
              createdAt: new Date().toISOString(),
            };
          },
          { rollbackOnError: true }
        );
      }
    } catch {
      // Gracefully fall back to local CV engine below
    } finally {
      release();
    }
  }
  return decomposeCharacterLocally(source, styleDna);
}

// ============================================================================
// 2. SMART PIXEL-AWARE 2.5D DEPTH & MULTI-PLANE DECOMPOSER (ZERO BLIND Z5 CUTS!)
// ============================================================================

export interface SmartBackgroundAnalysisResult {
  width: number;
  height: number;
  horizonY: number;
  lightAngleDeg: number;
  /** Continuous pixel-aware normalized depth [0 = far sky .. 1 = close foreground] */
  depthField: Float32Array;
  /** Sky/wall backdrop probability [0..1] */
  skyProb: Float32Array;
  /** Foreground occluder alpha [0..1] (strictly 0 on flat sky/walls; >0 ONLY on bottom-anchored vertical structures crossing horizon!) */
  z5Alpha: Float32Array;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / Math.max(1e-5, e1 - e0));
  return t * t * (3 - 2 * t);
}

/**
 * Pure pixel-level 2.5D scene analyzer:
 *  (a) Detects real horizon `y_h` via horizontal Sobel gradient energy + vertical color step,
 *  (b) Models upper sky/wall RGB distribution (mean + variance + gradient flatness),
 *  (c) Extracts true connected foreground vertical occluders (`y > 0.88H` bottom-anchored AND crossing `y_h` vertically),
 *      guaranteeing `z5Alpha === 0` across sky/flat-wall regions (never blindly slicing left/right 15%!),
 *  (d) Synthesizes a bilateral edge-preserving depth map driven by edges, color affinity, and perspective ground geometry.
 */
export function analyzeSmartBackgroundDepthRGBA(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  hintHorizonY = 0.56
): SmartBackgroundAnalysisResult {
  const W = Math.max(16, width);
  const H = Math.max(16, height);
  const N = W * H;

  const lum = new Float32Array(N);
  let lightSumX = 0;
  let lightSumW = 0;
  const upperLightRows = Math.max(4, Math.floor(H * 0.45));

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const o = i * 4;
      const l = (rgba[o] * 0.299 + rgba[o + 1] * 0.587 + rgba[o + 2] * 0.114) / 255;
      lum[i] = l;
      if (y < upperLightRows) {
        const wgt = l * l * l;
        lightSumX += (x / Math.max(1, W - 1) - 0.5) * 2 * wgt;
        lightSumW += wgt;
      }
    }
  }

  const lightBiasX = lightSumW > 1e-4 ? lightSumX / lightSumW : 0.2;
  const lightAngleDeg = Math.round(Math.max(-75, Math.min(75, lightBiasX * 70)));

  // 1. Sobel X / Y gradients
  const gxArr = new Float32Array(N);
  const gyArr = new Float32Array(N);
  const gradMag = new Float32Array(N);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      const tl = lum[i - W - 1];
      const tc = lum[i - W];
      const tr = lum[i - W + 1];
      const ml = lum[i - 1];
      const mr = lum[i + 1];
      const bl = lum[i + W - 1];
      const bc = lum[i + W];
      const br = lum[i + W + 1];
      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      gxArr[i] = Math.abs(gx) * 0.25;
      gyArr[i] = Math.abs(gy) * 0.25;
      gradMag[i] = Math.min(1, Math.hypot(gxArr[i], gyArr[i]));
    }
  }

  // (a) Real Horizon Detection via Horizontal Sobel Energy + Vertical Color Jump
  const yMinSearch = Math.max(2, Math.floor(H * 0.24));
  const yMaxSearch = Math.min(H - 3, Math.floor(H * 0.78));
  const rowScores = new Float32Array(H);
  let maxHorizEnergy = 0;

  for (let y = yMinSearch; y <= yMaxSearch; y++) {
    let rowEnergy = 0;
    const yAbove = Math.max(0, y - 3);
    const yBelow = Math.min(H - 1, y + 3);
    for (let x = 2; x < W - 2; x++) {
      const i = y * W + x;
      const horizDom = gyArr[i] / (gxArr[i] + 0.035);
      const oA = (yAbove * W + x) * 4;
      const oB = (yBelow * W + x) * 4;
      const colorStep =
        (Math.abs(rgba[oA] - rgba[oB]) +
          Math.abs(rgba[oA + 1] - rgba[oB + 1]) +
          Math.abs(rgba[oA + 2] - rgba[oB + 2])) /
        (3 * 255);
      rowEnergy += gyArr[i] * Math.min(2.2, 0.5 + horizDom * 0.5) + colorStep * 0.45;
    }
    rowScores[y] = rowEnergy / Math.max(1, W - 4);
    if (rowScores[y] > maxHorizEnergy) maxHorizEnergy = rowScores[y];
  }

  let detectedHorizonY = Math.max(0.3, Math.min(0.74, hintHorizonY));
  if (maxHorizEnergy > 0.028) {
    let bestScore = -1;
    let bestRow = Math.round(detectedHorizonY * H);
    for (let y = yMinSearch; y <= yMaxSearch; y++) {
      const sm =
        (rowScores[Math.max(yMinSearch, y - 2)] +
          2 * rowScores[Math.max(yMinSearch, y - 1)] +
          3 * rowScores[y] +
          2 * rowScores[Math.min(yMaxSearch, y + 1)] +
          rowScores[Math.min(yMaxSearch, y + 2)]) /
        9;
      const normY = y / H;
      const prior = 1 - Math.min(0.32, Math.abs(normY - hintHorizonY) * 0.65);
      const total = sm * prior;
      if (total > bestScore) {
        bestScore = total;
        bestRow = y;
      }
    }
    detectedHorizonY = Math.max(0.28, Math.min(0.75, bestRow / H));
  }
  const yhRow = Math.round(detectedHorizonY * H);

  // (b) Upper Sky / Backdrop Wall Color Distribution (top band of scene)
  const skySampleRows = Math.max(4, Math.floor(yhRow * 0.34));
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumR2 = 0;
  let sumG2 = 0;
  let sumB2 = 0;
  let skyCnt = 0;
  for (let y = 0; y < skySampleRows; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (gradMag[i] > 0.25 && skyCnt > 16) continue;
      const o = i * 4;
      const r = rgba[o] / 255;
      const g = rgba[o + 1] / 255;
      const b = rgba[o + 2] / 255;
      sumR += r;
      sumG += g;
      sumB += b;
      sumR2 += r * r;
      sumG2 += g * g;
      sumB2 += b * b;
      skyCnt++;
    }
  }
  if (skyCnt === 0) {
    sumR = rgba[0] / 255;
    sumG = rgba[1] / 255;
    sumB = rgba[2] / 255;
    skyCnt = 1;
  }
  const meanR = sumR / skyCnt;
  const meanG = sumG / skyCnt;
  const meanB = sumB / skyCnt;
  const stdR = Math.max(0.065, Math.sqrt(Math.max(0, sumR2 / skyCnt - meanR * meanR)) * 1.6);
  const stdG = Math.max(0.065, Math.sqrt(Math.max(0, sumG2 / skyCnt - meanG * meanG)) * 1.6);
  const stdB = Math.max(0.065, Math.sqrt(Math.max(0, sumB2 / skyCnt - meanB * meanB)) * 1.6);

  const skyProb = new Float32Array(N);
  const fgCandidate = new Uint8Array(N);

  const rowMeanLum = new Float32Array(H);
  for (let y = 0; y < H; y++) {
    let s = 0;
    for (let x = 0; x < W; x++) s += lum[y * W + x];
    rowMeanLum[y] = s / W;
  }

  for (let y = 0; y < H; y++) {
    const vNorm = y / Math.max(1, H - 1);
    const skyPrior = 1 - smoothstep(detectedHorizonY - 0.08, detectedHorizonY + 0.14, vNorm);
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const o = i * 4;
      const r = rgba[o] / 255;
      const g = rgba[o + 1] / 255;
      const b = rgba[o + 2] / 255;
      const d2 =
        ((r - meanR) * (r - meanR)) / (stdR * stdR) +
        ((g - meanG) * (g - meanG)) / (stdG * stdG) +
        ((b - meanB) * (b - meanB)) / (stdB * stdB);
      const colorAff = Math.exp(-0.22 * d2);
      const flatAff = Math.exp(-2.8 * gradMag[i]);
      const pSky = clamp01(colorAff * flatAff * (0.25 + 0.75 * skyPrior));
      skyProb[i] = pSky;

      const rgbDistFromSky = Math.hypot(r - meanR, g - meanG, b - meanB);
      const rowContrast = Math.abs(lum[i] - rowMeanLum[y]);
      if (
        pSky < 0.28 &&
        rgbDistFromSky > 0.14 &&
        (rowContrast > 0.13 || (lum[i] < 0.22 && meanR + meanG + meanB > 1.05))
      ) {
        fgCandidate[i] = 1;
      }
    }
  }

  // (c) Connected-Component Extraction for True Foreground Occluders (Z5)
  const visited = new Uint8Array(N);
  const z5Raw = new Float32Array(N);
  const queue = new Int32Array(N);
  const compPixels: number[] = [];
  const bottomAnchorRow = Math.floor(H * 0.88);
  const horizonCrossRow = Math.max(2, Math.floor(yhRow - H * 0.08));

  for (let start = 0; start < N; start++) {
    if (!fgCandidate[start] || visited[start]) continue;
    visited[start] = 1;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = start;
    compPixels.length = 0;

    let minX = W;
    let maxX = 0;
    let minY = H;
    let maxY = 0;
    let boundaryGxSum = 0;
    let boundaryCount = 0;

    while (qHead < qTail) {
      const cur = queue[qHead++];
      compPixels.push(cur);
      const cy = Math.floor(cur / W);
      const cx = cur - cy * W;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      let isBorder = false;
      const neighbors = [
        cx > 0 ? cur - 1 : -1,
        cx + 1 < W ? cur + 1 : -1,
        cy > 0 ? cur - W : -1,
        cy + 1 < H ? cur + W : -1,
      ];
      for (const nb of neighbors) {
        if (nb < 0) continue;
        if (!fgCandidate[nb]) {
          isBorder = true;
        } else if (!visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (isBorder) {
        boundaryGxSum += gxArr[cur];
        boundaryCount++;
      }
    }

    const spanW = maxX - minX + 1;
    const spanH = maxY - minY + 1;
    const meanBoundaryGx = boundaryCount > 0 ? boundaryGxSum / boundaryCount : 0;
    const aspectTall = spanH / Math.max(1, spanW);

    const isTrueForegroundPillar =
      compPixels.length >= Math.max(12, Math.floor(N * 0.004)) &&
      compPixels.length <= Math.floor(N * 0.24) &&
      maxY >= bottomAnchorRow &&
      minY <= horizonCrossRow &&
      spanW <= Math.floor(W * 0.28) &&
      aspectTall >= 1.35 &&
      meanBoundaryGx >= 0.045;

    if (isTrueForegroundPillar) {
      for (const idx of compPixels) {
        if (skyProb[idx] < 0.25) {
          z5Raw[idx] = 1;
        }
      }
    }
  }

  // Soft 1px alpha feather on valid Z5 foreground components while keeping sky strictly 0
  const z5Alpha = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (skyProb[i] > 0.35) {
        z5Alpha[i] = 0;
        continue;
      }
      let sum = z5Raw[i] * 4;
      let wSum = 4;
      if (x > 0) {
        sum += z5Raw[i - 1];
        wSum++;
      }
      if (x + 1 < W) {
        sum += z5Raw[i + 1];
        wSum++;
      }
      if (y > 0) {
        sum += z5Raw[i - W];
        wSum++;
      }
      if (y + 1 < H) {
        sum += z5Raw[i + W];
        wSum++;
      }
      const v = sum / wSum;
      z5Alpha[i] = v < 0.08 ? 0 : clamp01(v);
    }
  }

  // (d) Pixel Edge / Color / Position-Driven Continuous Depth Map
  const rawDepth = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const pSky = skyProb[i];
      const edgeTex = Math.min(1, gradMag[i] * 2.4);
      let dVal: number;

      if (y >= yhRow) {
        const gFrac = (y - yhRow) / Math.max(1, H - 1 - yhRow);
        const groundBase = 0.44 + 0.48 * Math.pow(gFrac, 0.85);
        dVal = groundBase * (1 - pSky * 0.55) + 0.08 * pSky + edgeTex * 0.06;
      } else {
        const uFrac = y / Math.max(1, yhRow);
        const skyDepth = 0.04 + 0.09 * uFrac;
        const darkMass = clamp01((0.65 - lum[i]) * 0.55);
        const structDepth = 0.24 + 0.22 * uFrac + 0.14 * edgeTex + 0.08 * darkMass;
        dVal = skyDepth * pSky + structDepth * (1 - pSky);
      }

      if (z5Alpha[i] > 0.01) {
        dVal = Math.max(dVal, 0.92 * z5Alpha[i] + 0.06);
      }
      rawDepth[i] = clamp01(dVal);
    }
  }

  // Edge-preserving 3x3 bilateral pass so silhouettes stay crisp and flat gradients stay silky
  const depthField = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const cIdx = y * W + x;
      const cLum = lum[cIdx];
      let acc = 0;
      let wAcc = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = Math.max(0, Math.min(H - 1, y + dy));
        for (let dx = -1; dx !== 99 && dx <= 1; dx++) {
          const nx = Math.max(0, Math.min(W - 1, x + dx));
          const nIdx = ny * W + nx;
          const spatialW = dx === 0 && dy === 0 ? 2.0 : dx === 0 || dy === 0 ? 1.0 : 0.6;
          const rangeW = Math.exp(-Math.abs(lum[nIdx] - cLum) * 14);
          const w = spatialW * rangeW;
          acc += rawDepth[nIdx] * w;
          wAcc += w;
        }
      }
      depthField[cIdx] = wAcc > 0 ? acc / wAcc : rawDepth[cIdx];
    }
  }

  return {
    width: W,
    height: H,
    horizonY: Number(detectedHorizonY.toFixed(3)),
    lightAngleDeg,
    depthField,
    skyProb,
    z5Alpha,
  };
}

function sampleFieldBilinear(
  field: Float32Array,
  fw: number,
  fh: number,
  u: number,
  v: number
): number {
  const fx = clamp01(u) * (fw - 1);
  const fy = clamp01(v) * (fh - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(fw - 1, x0 + 1);
  const y1 = Math.min(fh - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const v00 = field[y0 * fw + x0];
  const v10 = field[y0 * fw + x1];
  const v01 = field[y1 * fw + x0];
  const v11 = field[y1 * fw + x1];
  return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
}

/**
 * Fills foreground disocclusion holes (`z5Alpha > 0.12`) and border fringes on `AW × AH` via
 * scanline neighbor-pixel extension (`komşu piksel uzatması`) so Z0 never exposes ghost pillars or edge seams!
 */
function buildNeighborExtendedZ0PatchRGBA(
  anaRgba: Uint8ClampedArray,
  aw: number,
  ah: number,
  z5Alpha: Float32Array
): { patched: Uint8ClampedArray; hasMask: boolean } {
  const out = new Uint8ClampedArray(anaRgba);
  let hasMask = false;

  // Dilate mask by 2px on AWxAH so foreground silhouettes leave zero dark halos on Z0
  const mask = new Uint8Array(aw * ah);
  for (let y = 0; y < ah; y++) {
    for (let x = 0; x < aw; x++) {
      if (z5Alpha[y * aw + x] > 0.12) {
        hasMask = true;
        for (let dy = -2; dy <= 2; dy++) {
          const ny = Math.max(0, Math.min(ah - 1, y + dy));
          for (let dx = -2; dx <= 2; dx++) {
            const nx = Math.max(0, Math.min(aw - 1, x + dx));
            mask[ny * aw + nx] = 1;
          }
        }
      }
    }
  }
  if (!hasMask) return { patched: out, hasMask: false };

  // Horizontal scanline neighbor-pixel extension across each occluded span [startX .. endX]
  for (let y = 0; y < ah; y++) {
    let x = 0;
    while (x < aw) {
      if (!mask[y * aw + x]) {
        x++;
        continue;
      }
      const startX = x;
      while (x < aw && mask[y * aw + x]) x++;
      const endX = x - 1;

      const leftIdx = startX > 0 ? y * aw + (startX - 1) : -1;
      const rightIdx = endX + 1 < aw ? y * aw + (endX + 1) : -1;
      const span = Math.max(1, endX - startX + 2);

      for (let sx = startX; sx <= endX; sx++) {
        const dstO = (y * aw + sx) * 4;
        if (leftIdx >= 0 && rightIdx >= 0) {
          const t = (sx - startX + 1) / span;
          const lo = leftIdx * 4;
          const ro = rightIdx * 4;
          out[dstO] = Math.round(out[lo] * (1 - t) + out[ro] * t);
          out[dstO + 1] = Math.round(out[lo + 1] * (1 - t) + out[ro + 1] * t);
          out[dstO + 2] = Math.round(out[lo + 2] * (1 - t) + out[ro + 2] * t);
          out[dstO + 3] = 255;
        } else if (leftIdx >= 0) {
          const lo = leftIdx * 4;
          out[dstO] = out[lo];
          out[dstO + 1] = out[lo + 1];
          out[dstO + 2] = out[lo + 2];
          out[dstO + 3] = 255;
        } else if (rightIdx >= 0) {
          const ro = rightIdx * 4;
          out[dstO] = out[ro];
          out[dstO + 1] = out[ro + 1];
          out[dstO + 2] = out[ro + 2];
          out[dstO + 3] = 255;
        }
      }
    }
  }

  return { patched: out, hasMask: true };
}

export async function decomposeBackgroundLocally(
  bgSource: HTMLCanvasElement | ImageBitmap,
  horizonY = 0.56
): Promise<DecomposedBackgroundSet25D> {
  const W = 1280;
  const H = 720;
  const src = document.createElement('canvas');
  src.width = W;
  src.height = H;
  const sctx = src.getContext('2d')!;
  sctx.drawImage(bgSource, 0, 0, W, H);

  const AW = 320;
  const AH = 180;
  const anaCanvas = document.createElement('canvas');
  anaCanvas.width = AW;
  anaCanvas.height = AH;
  const actx = anaCanvas.getContext('2d', { willReadFrequently: true })!;
  actx.drawImage(src, 0, 0, AW, AH);
  const anaRgba = actx.getImageData(0, 0, AW, AH).data;

  const analysis = analyzeSmartBackgroundDepthRGBA(anaRgba, AW, AH, horizonY);
  const resolvedHorizonY = analysis.horizonY;

  const maskSmall = document.createElement('canvas');
  maskSmall.width = AW;
  maskSmall.height = AH;
  const maskSmallCtx = maskSmall.getContext('2d')!;

  const applyMaskPlane = async (
    zLayer: BackgroundPlane25D['zLayer'],
    label: string,
    parallax: number,
    alphaAtPixel: (i: number, x: number, y: number) => number,
    drawBase?: (ctx: CanvasRenderingContext2D) => void
  ): Promise<BackgroundPlane25D> => {
    const pc = document.createElement('canvas');
    pc.width = W;
    pc.height = H;
    const pctx = pc.getContext('2d')!;

    if (drawBase) {
      drawBase(pctx);
    } else {
      pctx.drawImage(src, 0, 0, W, H);
      const maskData = new Uint8ClampedArray(AW * AH * 4);
      for (let y = 0; y < AH; y++) {
        for (let x = 0; x < AW; x++) {
          const i = y * AW + x;
          const a = Math.round(clamp01(alphaAtPixel(i, x, y)) * 255);
          const o = i * 4;
          maskData[o + 3] = a;
        }
      }
      maskSmallCtx.putImageData(new ImageData(maskData, AW, AH), 0, 0);
      pctx.save();
      pctx.globalCompositeOperation = 'destination-in';
      pctx.imageSmoothingEnabled = true;
      pctx.drawImage(maskSmall, 0, 0, AW, AH, 0, 0, W, H);
      pctx.restore();
    }

    const blobKey = await saveBlob(await canvasToPngBlob(pc));
    return { zLayer, label, parallax, blobKey };
  };

  const z0Patch = buildNeighborExtendedZ0PatchRGBA(anaRgba, AW, AH, analysis.z5Alpha);

  // Z0: Seamless Sky & Far Backdrop Base with clamped neighbor-pixel edge extension & disocclusion fill!
  const z0 = await applyMaskPlane('z0', 'Z0 Gökyüzü', 0.06, () => 1, (ctx) => {
    const pad = 24;
    ctx.drawImage(src, pad, pad, W - pad * 2, H - pad * 2);
    ctx.drawImage(src, 0, 0, W, 2, pad, 0, W - pad * 2, pad + 1);
    ctx.drawImage(src, 0, H - 2, W, 2, pad, H - pad - 1, W - pad * 2, pad + 1);
    ctx.drawImage(src, 0, 0, 2, H, 0, pad, pad + 1, H - pad * 2);
    ctx.drawImage(src, W - 2, 0, 2, H, W - pad - 1, pad, pad + 1, H - pad * 2);
    ctx.drawImage(src, 0, 0, 2, 2, 0, 0, pad + 1, pad + 1);
    ctx.drawImage(src, W - 2, 0, 2, 2, W - pad - 1, 0, pad + 1, pad + 1);
    ctx.drawImage(src, 0, H - 2, 2, 2, 0, H - pad - 1, pad + 1, pad + 1);
    ctx.drawImage(src, W - 2, H - 2, 2, 2, W - pad - 1, H - pad - 1, pad + 1, pad + 1);
    ctx.drawImage(src, 0, 0, W, H);
    if (z0Patch.hasMask) {
      const inpaintSmall = document.createElement('canvas');
      inpaintSmall.width = AW;
      inpaintSmall.height = AH;
      const ictx = inpaintSmall.getContext('2d')!;
      const patchImg = new Uint8ClampedArray(z0Patch.patched);
      for (let i = 0; i < AW * AH; i++) {
        patchImg[i * 4 + 3] = Math.round(clamp01(analysis.z5Alpha[i] * 1.45) * 255);
      }
      ictx.putImageData(new ImageData(patchImg, AW, AH), 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(inpaintSmall, 0, 0, AW, AH, 0, 0, W, H);
    }
  });

  // Z1: Distant Horizon Structures (0.24x parallax, depth ~ 0.14..0.42)
  const z1 = await applyMaskPlane('z1', 'Z1 Uzak Ufuk', 0.24, (i, _x, y) => {
    if (analysis.z5Alpha[i] > 0.25) return 0;
    const d = analysis.depthField[i];
    const vNorm = y / Math.max(1, AH - 1);
    const band =
      smoothstep(0.12, 0.22, d) *
      (1 - smoothstep(0.4, 0.54, d)) *
      (1 - smoothstep(resolvedHorizonY + 0.06, resolvedHorizonY + 0.18, vNorm));
    return band * (1 - analysis.skyProb[i] * 0.75);
  });

  // Z2: Midground Architecture / Trees / Hills (0.58x parallax, depth ~ 0.34..0.66)
  const z2 = await applyMaskPlane('z2', 'Z2 Orta Plan', 0.58, (i) => {
    if (analysis.z5Alpha[i] > 0.35) return 0;
    const d = analysis.depthField[i];
    return smoothstep(0.3, 0.42, d) * (1 - smoothstep(0.6, 0.74, d)) * (1 - analysis.skyProb[i] * 0.9);
  });

  // Z3: Sharp Focal-Plane Walkable Ground (1.0x parallax, below detected horizon)
  const z3 = await applyMaskPlane('z3', 'Z3 Zemin', 1.0, (i, _x, y) => {
    if (analysis.z5Alpha[i] > 0.45) return 0;
    const vNorm = y / Math.max(1, AH - 1);
    const groundRamp = smoothstep(resolvedHorizonY - 0.035, resolvedHorizonY + 0.055, vNorm);
    const dRamp = smoothstep(0.38, 0.5, analysis.depthField[i]);
    return Math.max(groundRamp * (1 - analysis.skyProb[i] * 0.85), dRamp * groundRamp);
  });

  // Z5: Connected True Foreground Occluders ONLY (0 alpha on sky/flat walls!)
  const z5 = await applyMaskPlane('z5', 'Z5 Ön Plan', 1.38, (i) => analysis.z5Alpha[i]);

  const DW = 256;
  const DH = 144;
  const dc = document.createElement('canvas');
  dc.width = DW;
  dc.height = DH;
  const dctx = dc.getContext('2d')!;
  const depthRgba = new Uint8ClampedArray(DW * DH * 4);
  for (let y = 0; y < DH; y++) {
    const v = y / (DH - 1);
    for (let x = 0; x < DW; x++) {
      const u = x / (DW - 1);
      const dVal = sampleFieldBilinear(analysis.depthField, AW, AH, u, v);
      const gray = Math.max(8, Math.min(252, Math.round(dVal * 255)));
      const o = (y * DW + x) * 4;
      depthRgba[o] = gray;
      depthRgba[o + 1] = gray;
      depthRgba[o + 2] = gray;
      depthRgba[o + 3] = 255;
    }
  }
  dctx.putImageData(new ImageData(depthRgba, DW, DH), 0, 0);
  const depthBlobKey = await saveBlob(await canvasToPngBlob(dc));

  return {
    planes: [z0, z1, z2, z3, z5],
    depthBlobKey,
    horizonY: resolvedHorizonY,
    lightAngleDeg: analysis.lightAngleDeg,
    sourceEngine: 'local-cv',
    createdAt: new Date().toISOString(),
  };
}

export async function decomposeBackgroundPipeline(
  bgSource: HTMLCanvasElement | ImageBitmap,
  horizonY: number,
  cloudUrl?: string
): Promise<DecomposedBackgroundSet25D> {
  const clean = resolveConfiguredCloudUrl(cloudUrl);
  if (clean) {
    const { ctrl, release } = createTrackedController(25_000);
    try {
      const c = document.createElement('canvas');
      c.width = 1280;
      c.height = 720;
      c.getContext('2d')!.drawImage(bgSource, 0, 0, 1280, 720);
      const form = new FormData();
      form.append('file', await canvasToPngBlob(c), 'background.png');
      form.append('horizon_y', String(horizonY));
      const authHeaders = buildPipelineAuthHeaders();
      const res = await fetch(`${clean}/api/v1/decompose-background`, {
        method: 'POST',
        ...(authHeaders ? { headers: authHeaders } : {}),
        body: form,
        signal: ctrl.signal,
      });
      if (res.ok) {
        const json = parseSafeJson<{
          source_engine?: 'cloud-gpu' | 'gpu-neural' | 'local-cv';
          horizon_y: number;
          light_angle_deg: number;
          depth_png_b64?: string;
          planes: {
            z_layer: BackgroundPlane25D['zLayer'];
            label: string;
            parallax: number;
            png_b64: string;
          }[];
        }>(await res.text(), { maxBytes: 24 * 1024 * 1024, maxDepth: 12 });

        return await withTransientBlobLease(
          async (lease) => {
            const planes: BackgroundPlane25D[] = [];
            for (const pl of json.planes) {
              planes.push({
                zLayer: pl.z_layer,
                label: pl.label,
                parallax: pl.parallax,
                blobKey: await lease.saveLeasedBlob(
                  base64PngToBlob(pl.png_b64),
                  makeId('blob')
                ),
              });
            }
            const depthBlobKey = json.depth_png_b64
              ? await lease.saveLeasedBlob(base64PngToBlob(json.depth_png_b64), makeId('blob'))
              : null;
            lease.commit();
            return {
              planes,
              depthBlobKey,
              horizonY: json.horizon_y ?? horizonY,
              lightAngleDeg: json.light_angle_deg ?? 20,
              sourceEngine: normalizePipelineSourceEngine(json.source_engine),
              createdAt: new Date().toISOString(),
            };
          },
          { rollbackOnError: true }
        );
      }
    } catch {
      // Gracefully fall back to local smart multi-plane slicer
    } finally {
      release();
    }
  }
  return decomposeBackgroundLocally(bgSource, horizonY);
}

// ============================================================================
// 3. PORTABLE .KAGIT25D BINARY ZIP PACKAGE EXPORT & IMPORT (Multi-Actor + MasterRig Safe!)
// ============================================================================

function getActiveLocale(explicit?: StudioLocale): StudioLocale {
  if (explicit === 'tr' || explicit === 'en') return explicit;
  try {
    if (typeof document !== 'undefined' && document.documentElement?.lang === 'en') {
      return 'en';
    }
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem('kagit:prefs:v1');
      if (raw && raw.includes('"en"')) {
        return 'en';
      }
    }
  } catch {
    // ignore
  }
  return 'tr';
}

export async function exportKagit25dPackage(
  graph: FilmProjectGraph,
  projectName = 'kagit_film'
): Promise<string> {
  const entries: ZipEntryInput[] = [];
  const blobKeys = new Set<string>();
  const imageMimes: Record<string, string> = {};

  const collectActorBlobs = (actor: FilmActor | null | undefined) => {
    if (!actor) return;
    if (actor.sourceBlobKey) {
      const clean = sanitizeBlobKeyOrNull(actor.sourceBlobKey);
      if (clean) blobKeys.add(clean);
    }
    collectMasterRigBlobKeys(actor.masterRig, blobKeys);
    if (actor.decomposed) {
      if (actor.decomposed.depthBlobKey) {
        const clean = sanitizeBlobKeyOrNull(actor.decomposed.depthBlobKey);
        if (clean) blobKeys.add(clean);
      }
      if (actor.decomposed.normalBlobKey) {
        const clean = sanitizeBlobKeyOrNull(actor.decomposed.normalBlobKey);
        if (clean) blobKeys.add(clean);
      }
      for (const p of actor.decomposed.parts) {
        const clean = sanitizeBlobKeyOrNull(p.blobKey);
        if (clean) blobKeys.add(clean);
      }
    }
  };

  collectActorBlobs(graph.actor);
  if (graph.actors) {
    for (const castActor of graph.actors) {
      collectActorBlobs(castActor);
    }
  }

  if (graph.world.customBgBlobKey) {
    const clean = sanitizeBlobKeyOrNull(graph.world.customBgBlobKey);
    if (clean) blobKeys.add(clean);
  }
  if (graph.world.decomposedBg) {
    if (graph.world.decomposedBg.depthBlobKey) {
      const clean = sanitizeBlobKeyOrNull(graph.world.decomposedBg.depthBlobKey);
      if (clean) blobKeys.add(clean);
    }
    for (const pl of graph.world.decomposedBg.planes) {
      const clean = sanitizeBlobKeyOrNull(pl.blobKey);
      if (clean) blobKeys.add(clean);
    }
  }

  for (const key of blobKeys) {
    const blob = await loadBlob(key);
    if (blob) {
      imageMimes[key] = sanitizePackageMime(blob.type || 'image/png', 'image/png');
      entries.push({ name: `blobs/${key}.png`, data: new Uint8Array(await blob.arrayBuffer()) });
    }
  }

  const audioMimes: Record<string, string> = {};
  const audioKeys = new Set<string>();
  for (const sh of graph.shots) {
    const cleanAudio = sanitizeBlobKeyOrNull(sh.voiceTrack?.audioBlobKey);
    if (cleanAudio) audioKeys.add(cleanAudio);
  }
  for (const key of audioKeys) {
    const blob = await loadBlob(key);
    if (blob) {
      audioMimes[key] = sanitizePackageMime(blob.type || 'audio/webm', 'audio/webm');
      entries.push({ name: `audio/${key}.bin`, data: new Uint8Array(await blob.arrayBuffer()) });
    }
  }

  const manifest = {
    format: 'kagit25d',
    version: '1.2',
    exportedAt: new Date().toISOString(),
    imageMimes,
    audioMimes,
    graph,
  };
  entries.unshift({
    name: 'manifest.json',
    data: new TextEncoder().encode(JSON.stringify(manifest, null, 2)),
  });

  const zip = buildZipBlob(entries);
  const safe = (projectName || 'kagit_25d')
    .replace(/[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ_-]/g, '_')
    .slice(0, 50);
  const filename = `${safe}.kagit25d`;
  triggerArchiveDownload(zip, filename);
  return filename;
}

export async function importKagit25dPackage(
  file: File | Blob,
  locale?: StudioLocale
): Promise<FilmProjectGraph> {
  const loc = getActiveLocale(locale);
  try {
    validateZipFilePreflight(file, MAX_ARCHIVE_COMPRESSED_BYTES);
    const bytes = new Uint8Array(await file.arrayBuffer());
    preflightVerifyZipCentralDir(bytes);
    const files = extractZipEntries(bytes);

    const manifestBytes = files.get('manifest.json');
    if (!manifestBytes || manifestBytes.byteLength === 0) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Missing manifest.json in .kagit25d package'
      );
    }

    let manifestText: string;
    try {
      manifestText = new TextDecoder('utf-8', { fatal: true }).decode(manifestBytes);
    } catch {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Invalid UTF-8 in .kagit25d manifest'
      );
    }

    const parsed = parseSafeJson<{
      format?: string;
      imageMimes?: Record<string, string>;
      audioMimes?: Record<string, string>;
      graph?: FilmProjectGraph;
    }>(manifestText, {
      maxBytes: 24 * 1024 * 1024,
      maxDepth: 32,
    });

    if (
      !parsed ||
      typeof parsed !== 'object' ||
      parsed.format !== 'kagit25d' ||
      !parsed.graph ||
      typeof parsed.graph !== 'object' ||
      !parsed.graph.actor ||
      !parsed.graph.world ||
      !Array.isArray(parsed.graph.shots)
    ) {
      throw new ArchiveValidationError(
        'INVALID_FORMAT',
        'archiveErrInvalidFormat',
        'Invalid .kagit25d manifest schema'
      );
    }

    // Pre-validate every binary entry inside `.kagit25d` (`blobs/*` & `audio/*`)
    for (const [entryPath, entryBytes] of files.entries()) {
      if (entryPath === 'manifest.json') continue;
      if (entryPath.startsWith('blobs/')) {
        const stem = entryPath.slice('blobs/'.length).replace(/\.png$/i, '');
        if (!sanitizeBlobKeyOrNull(stem)) {
          throw new ArchiveValidationError(
            'UNSAFE_CONTENT',
            'archiveErrUnsafeContent',
            `Invalid image blob key in .kagit25d: ${entryPath}`
          );
        }
        validateArchiveEntryBlob(entryPath, entryBytes, parsed.imageMimes?.[stem], {
          defaultKind: 'image',
        });
      } else if (entryPath.startsWith('audio/')) {
        const stem = entryPath.slice('audio/'.length).replace(/\.bin$/i, '');
        if (!sanitizeBlobKeyOrNull(stem)) {
          throw new ArchiveValidationError(
            'UNSAFE_CONTENT',
            'archiveErrUnsafeContent',
            `Invalid audio blob key in .kagit25d: ${entryPath}`
          );
        }
        validateArchiveEntryBlob(entryPath, entryBytes, parsed.audioMimes?.[stem], {
          defaultKind: 'audio',
        });
      } else {
        throw new ArchiveValidationError(
          'UNSAFE_CONTENT',
          'archiveErrUnsafeContent',
          `Unexpected file entry in .kagit25d: ${entryPath}`
        );
      }
    }

    return await withTransientBlobLease(
      async (lease) => {
        const keyMap = new Map<string, string>();

        const remapImage = async (oldKey: string | null | undefined): Promise<string | null> => {
          const safeOld = sanitizeBlobKeyOrNull(oldKey);
          if (!safeOld) return null;
          if (keyMap.has(safeOld)) return keyMap.get(safeOld)!;

          const entryName = files.has(`blobs/${safeOld}.png`)
            ? `blobs/${safeOld}.png`
            : `blobs/${safeOld}`;
          const data = files.get(entryName);
          if (!data) return null;

          const validated = validateArchiveEntryBlob(
            entryName,
            data,
            parsed.imageMimes?.[safeOld],
            { defaultKind: 'image' }
          );
          const copy = new Uint8Array(data.byteLength);
          copy.set(data);
          const freshKey = makeId('blob');
          const newKey = await lease.saveLeasedBlob(
            new Blob([copy], { type: validated.safeMime }),
            freshKey
          );
          keyMap.set(safeOld, newKey);
          return newKey;
        };

        const remapAudio = async (oldKey: string | null | undefined): Promise<string | null> => {
          const safeOld = sanitizeBlobKeyOrNull(oldKey);
          if (!safeOld) return null;
          if (keyMap.has(safeOld)) return keyMap.get(safeOld)!;

          const entryName = files.has(`audio/${safeOld}.bin`)
            ? `audio/${safeOld}.bin`
            : `audio/${safeOld}`;
          const data = files.get(entryName);
          if (!data) return null;

          const validated = validateArchiveEntryBlob(
            entryName,
            data,
            parsed.audioMimes?.[safeOld],
            { defaultKind: 'audio' }
          );
          const copy = new Uint8Array(data.byteLength);
          copy.set(data);
          const freshKey = makeId('blob');
          const newKey = await lease.saveLeasedBlob(
            new Blob([copy], { type: validated.safeMime }),
            freshKey
          );
          keyMap.set(safeOld, newKey);
          return newKey;
        };

        const remapAny = (oldKey: string | null | undefined, kind: 'image' | 'audio' = 'image') =>
          kind === 'audio' ? remapAudio(oldKey) : remapImage(oldKey);

        const remapActor = async (actor: FilmActor): Promise<FilmActor> => {
          const remappedMasterRig = await remapMasterRigBlobs(actor.masterRig, remapAny);
          return {
            ...actor,
            ...(remappedMasterRig ? { masterRig: remappedMasterRig } : {}),
            sourceBlobKey: await remapImage(actor.sourceBlobKey),
            decomposed: actor.decomposed
              ? {
                  ...actor.decomposed,
                  depthBlobKey: await remapImage(actor.decomposed.depthBlobKey),
                  normalBlobKey: await remapImage(actor.decomposed.normalBlobKey),
                  parts: await Promise.all(
                    (actor.decomposed.parts ?? []).map(async (pt) => ({
                      ...pt,
                      blobKey: (await remapImage(pt.blobKey)) ?? '',
                    }))
                  ),
                }
              : actor.decomposed ?? null,
          };
        };

        const graph = parsed.graph!;
        const remappedPrimary = await remapActor(graph.actor);
        const remappedActors =
          graph.actors && graph.actors.length > 0
            ? await Promise.all(
                graph.actors.map(async (a, idx) =>
                  idx === 0 && a.id === graph.actor.id ? remappedPrimary : remapActor(a)
                )
              )
            : undefined;

        const restoredGraph: FilmProjectGraph = {
          ...graph,
          actor: remappedPrimary,
          ...(remappedActors ? { actors: remappedActors } : {}),
          world: {
            ...graph.world,
            customBgBlobKey: await remapImage(graph.world.customBgBlobKey),
            decomposedBg: graph.world.decomposedBg
              ? {
                  ...graph.world.decomposedBg,
                  depthBlobKey: await remapImage(graph.world.decomposedBg.depthBlobKey),
                  planes: await Promise.all(
                    (graph.world.decomposedBg.planes ?? []).map(async (pl) => ({
                      ...pl,
                      blobKey: (await remapImage(pl.blobKey)) ?? '',
                    }))
                  ),
                }
              : graph.world.decomposedBg ?? null,
          },
          shots: await Promise.all(
            graph.shots.map(async (sh) => ({
              ...sh,
              voiceTrack: sh.voiceTrack
                ? {
                    ...sh.voiceTrack,
                    audioBlobKey: (await remapAudio(sh.voiceTrack.audioBlobKey)) ?? '',
                  }
                : sh.voiceTrack ?? null,
            }))
          ),
        };

        lease.commit();
        return restoredGraph;
      },
      { rollbackOnError: true }
    );
  } catch (err) {
    throw toLocalizedArchiveError(err, loc);
  }
}

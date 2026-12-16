import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  compileDirectorPromptToFilmGraph,
  render25DFilmFrame,
} from '../src/engine/film25dEngine';
import {
  GlbAssetCache,
  clearGlbAssetCache,
  getGlbAssetCacheStats,
  isCacheableGlbUrl,
} from '../src/engine/cel3d/glbAssetCache';
import { ThreeCharacter3DRuntime } from '../src/engine/cel3d/three3dRigRuntime';
import { buildProceduralCharacterGlbDataUrl } from '../src/engine/cel3d/proceduralTestGlb';
import { createFilm3DAdapter } from '../src/engine/cel3d/film3dAdapter';
import { useStudioStore } from '../src/store/useStudioStore';

function createRecordingCanvas2DContext(drawImageLog: unknown[]) {
  const noop = () => {};
  const grad = { addColorStop: noop };
  const ctx: Record<string, unknown> = {
    canvas: { width: 640, height: 360 },
    fillStyle: '#000',
    strokeStyle: '#000',
    lineWidth: 1,
    lineCap: 'round',
    lineJoin: 'round',
    globalAlpha: 1,
    globalCompositeOperation: 'source-over',
    font: '12px sans-serif',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    shadowColor: 'transparent',
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    filter: 'none',
    imageSmoothingEnabled: true,
    save: noop,
    restore: noop,
    scale: noop,
    rotate: noop,
    translate: noop,
    transform: noop,
    setTransform: noop,
    resetTransform: noop,
    clearRect: noop,
    fillRect: noop,
    strokeRect: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    bezierCurveTo: noop,
    quadraticCurveTo: noop,
    arc: noop,
    arcTo: noop,
    ellipse: noop,
    rect: noop,
    roundRect: noop,
    fill: noop,
    stroke: noop,
    clip: noop,
    fillText: noop,
    strokeText: noop,
    setLineDash: noop,
    getLineDash: () => [],
    measureText: () => ({ width: 20 }),
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
    createPattern: () => null,
    createImageData: (w: number, h: number) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(Math.max(1, w) * Math.max(1, h) * 4),
    }),
    getImageData: (_x: number, _y: number, w: number, h: number) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(Math.max(1, w) * Math.max(1, h) * 4),
    }),
    putImageData: noop,
    getTransform: () => ({ a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 }),
    drawImage: (...args: unknown[]) => {
      drawImageLog.push(args);
    },
  };
  return ctx as unknown as CanvasRenderingContext2D;
}

function createFakeActorSource(width = 128, height = 192) {
  return {
    width,
    height,
    getContext: () => null,
  } as unknown as HTMLCanvasElement;
}

describe('Part A: Film 2.5D/3D Overlap Suppression & Real GLB Frontend Bridge', () => {
  beforeEach(() => {
    clearGlbAssetCache();
    vi.restoreAllMocks();
  });

  it('suppress25dActor skips 2.5D actor draw passes while preserving background, props, and tel.pose', () => {
    const drawLogNormal: unknown[] = [];
    const drawLogSuppressed: unknown[] = [];
    let currentDrawLog = drawLogNormal;

    vi.stubGlobal('document', {
      createElement: () => ({
        width: 128,
        height: 128,
        getContext: () => createRecordingCanvas2DContext(currentDrawLog),
      }),
    });

    const graph = compileDirectorPromptToFilmGraph('Baron walks through the rainy alley');
    const shot = graph.shots[0];
    const actorSource = createFakeActorSource();

    const ctxNormal = createRecordingCanvas2DContext(drawLogNormal);
    const telNormal = render25DFilmFrame(ctxNormal, graph, shot, 0.4, 640, 360, {
      actorSource,
      suppress25dActor: false,
    });

    currentDrawLog = drawLogSuppressed;
    const ctxSuppressed = createRecordingCanvas2DContext(drawLogSuppressed);
    const telSuppressed = render25DFilmFrame(ctxSuppressed, graph, shot, 0.4, 640, 360, {
      actorSource,
      suppress25dActor: true,
    });

    expect(drawLogNormal.length).toBeGreaterThan(drawLogSuppressed.length);

    // Pose telemetry is preserved identically for the 3D bridge syncPose()
    expect(telSuppressed.pose.groundX).toBeCloseTo(telNormal.pose.groundX, 5);
    expect(telSuppressed.pose.groundY).toBeCloseTo(telNormal.pose.groundY, 5);
    expect(telSuppressed.pose.facing).toBe(telNormal.pose.facing);
    expect(telSuppressed.pose.mouthOpen).toBeCloseTo(telNormal.pose.mouthOpen, 5);
    expect(telSuppressed.pose.squashY).toBeCloseTo(telNormal.pose.squashY, 5);
  });

  it('GlbAssetCache enforces URL eligibility and bounded LRU eviction', () => {
    expect(isCacheableGlbUrl('https://cdn.example.com/hero.glb')).toBe(true);
    expect(isCacheableGlbUrl('http://127.0.0.1:8787/api/rig/job/1/hero.glb')).toBe(true);
    expect(isCacheableGlbUrl('/api/rig/job/1/hero.glb')).toBe(true);
    expect(isCacheableGlbUrl('data:model/gltf-binary;base64,AAAA')).toBe(false);
    expect(isCacheableGlbUrl('blob:http://localhost/123')).toBe(false);
    expect(isCacheableGlbUrl('')).toBe(false);

    const cache = new GlbAssetCache(2, 4096);
    const a = new ArrayBuffer(1024);
    const b = new ArrayBuffer(1024);
    const c = new ArrayBuffer(1024);

    cache.set('/api/rig/a.glb', a);
    cache.set('/api/rig/b.glb', b);
    // Touch 'a' so 'b' becomes LRU
    expect(cache.get('/api/rig/a.glb')).toBe(a);
    cache.set('/api/rig/c.glb', c);

    expect(cache.has('/api/rig/a.glb')).toBe(true);
    expect(cache.has('/api/rig/b.glb')).toBe(false);
    expect(cache.has('/api/rig/c.glb')).toBe(true);
    expect(cache.getStats().totalBytes).toBe(2048);
  });

  it('GlbAssetCache does NOT cache failed fetches and allows subsequent retries', async () => {
    const cache = new GlbAssetCache(4, 16 * 1024);
    const url = '/api/rig/jobs/flaky/hero.glb';
    const okPayload = new ArrayBuffer(512);

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response('Not Found', { status: 404, statusText: 'Not Found' })
      )
      .mockResolvedValueOnce(
        new Response(okPayload.slice(0), {
          status: 200,
          headers: { 'Content-Type': 'model/gltf-binary' },
        })
      );
    vi.stubGlobal('fetch', fetchMock);

    await expect(cache.fetchArrayBuffer(url)).rejects.toThrow(/404/);
    expect(cache.has(url)).toBe(false);
    expect(cache.getStats().entryCount).toBe(0);

    const retryBuf = await cache.fetchArrayBuffer(url);
    expect(retryBuf.byteLength).toBe(512);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(cache.has(url)).toBe(true);
    expect(cache.getStats().entryCount).toBe(1);
  });

  it('GlbAssetCache deduplicates concurrent in-flight requests for the same URL', async () => {
    const cache = new GlbAssetCache(4, 16 * 1024);
    const url = '/api/rig/jobs/concurrent/hero.glb';
    const payload = new ArrayBuffer(1024);

    let resolveFetch!: (res: Response) => void;
    const fetchMock = vi.fn(
      () =>
        new Promise<Response>((resolve) => {
          resolveFetch = resolve;
        })
    );
    vi.stubGlobal('fetch', fetchMock);

    const p1 = cache.fetchArrayBuffer(url);
    const p2 = cache.fetchArrayBuffer(url);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    resolveFetch(
      new Response(payload.slice(0), {
        status: 200,
        headers: { 'Content-Type': 'model/gltf-binary' },
      })
    );

    const [r1, r2] = await Promise.all([p1, p2]);
    expect(r1).toBe(r2);
    expect(r1.byteLength).toBe(1024);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(cache.has(url)).toBe(true);
  });

  it('ThreeCharacter3DRuntime routes /api/ GLB URLs through shared LRU glbAssetCache', async () => {
    const { glbUrl, meta } = buildProceduralCharacterGlbDataUrl({ tier: 'fast_draft' });
    const base64 = glbUrl.split(',')[1];
    const bin = Buffer.from(base64, 'base64');
    const arrayBuf = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);

    const fetchMock = vi.fn(async () => {
      return new Response(arrayBuf.slice(0), {
        status: 200,
        headers: { 'Content-Type': 'model/gltf-binary' },
      });
    });
    vi.stubGlobal('fetch', fetchMock);

    const runtime1 = new ThreeCharacter3DRuntime({ headlessFallback: true });
    const res1 = await runtime1.loadGlb('/api/rig/jobs/test-job/hero.glb', meta);
    expect(res1.success).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(getGlbAssetCacheStats().entryCount).toBe(1);

    const runtime2 = new ThreeCharacter3DRuntime({ headlessFallback: true });
    const res2 = await runtime2.loadGlb('/api/rig/jobs/test-job/hero.glb', meta);
    expect(res2.success).toBe(true);
    // Second load hits the shared LRU cache — no duplicate network fetch
    expect(fetchMock).toHaveBeenCalledTimes(1);

    runtime1.dispose();
    runtime2.dispose();
  });

  it('film3dAdapter rejects empty glbUrl instead of silently loading procedural fallback', async () => {
    const adapter = createFilm3DAdapter({ headlessFallback: true });
    const emptyRes = await adapter.loadModel('');
    expect(emptyRes.success).toBe(false);

    const procRes = await adapter.loadModel('procedural');
    expect(procRes.success).toBe(true);
    adapter.dispose();
  });

  it('useStudioStore.upsertCharacter3dModel persists primary 3D GLB ref for cross-studio sync', () => {
    const { meta } = buildProceduralCharacterGlbDataUrl({ tier: 'hero_3d' });
    useStudioStore.setState({
      activeProjectId: 'proj-partA-test',
      projects: [
        {
          id: 'proj-partA-test',
          name: 'Part A Test',
          width: 1280,
          height: 720,
          fps: 24,
          frames: [],
          layers: [],
          audio: null,
          references: [],
          palette: [],
          createdAt: '2026-01-01T00:00:00.000Z',
          updatedAt: '2026-01-01T00:00:00.000Z',
        },
      ],
    });
    const st = useStudioStore.getState();

    st.upsertCharacter3dModel({
      id: 'rig3d-primary',
      name: 'Baron 3D',
      glbUrl: '/api/rig/jobs/job-99/hero.glb',
      meta,
      activeTier: 'hero_3d',
      createdAt: '2026-01-01T00:00:00.000Z',
      updatedAt: '2026-01-01T00:00:01.000Z',
    });

    const after = useStudioStore.getState();
    const activeAfter = after.projects.find((p) => p.id === after.activeProjectId);
    expect(activeAfter?.character3dModels?.[0]?.glbUrl).toBe('/api/rig/jobs/job-99/hero.glb');
    expect(activeAfter?.character3dModels?.[0]?.activeTier).toBe('hero_3d');
  });
});

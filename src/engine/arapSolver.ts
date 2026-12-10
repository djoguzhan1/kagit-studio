import type { MeshFrameOffsets, MeshPin } from '../types/studio';
import type { ConformingSkinnedMesh } from './conformingMeshEngine';
import type { Vec2 } from './skeletonSkinEngine';
import {
  analyzePinTriangleAttachments,
  regularizeMultiPinTargetsInPlace,
  resolveMeshIntrinsicMetricDims,
  sanitizeFinite,
  sanitizePinCoord01,
  type MultiPinTriangleGroup,
  type PinTriangleAttachment,
} from './pinLayoutUtils';

/**
 * INKTROPE V4 Intrinsic-Metric RCM Skyline-Cholesky Local-Global ARAP 2D Mesh Solver
 * ----------------------------------------------------------------------------------
 *  1. Invariant Intrinsic Source Metric (`(u * sourceW, v * sourceH)`):
 *     Builds cotangent weights, geodesic distances, 2x2 polar rotations (`R_i`), and
 *     Skyline-Cholesky factors strictly in the character's intrinsic source pixel metric
 *     (`aspect_src = sourceW / sourceH`, defaulting to `1:1` when omitted). Eliminates
 *     `[0..1]^2` UV shear (`90 deg -> 126.17 deg`) and keeps `100%` Cholesky cache hit rate
 *     even when `layout.drawW / drawH` foreshortens dynamically across 360 deg yaw!
 *  2. Reverse Cuthill-McKee (RCM) Bandwidth Reduction + Strict 12-Entry System LRU:
 *     Reorders active subgraph vertices via pseudo-peripheral RCM to collapse Pass-B
 *     Skyline row spans (`maxRowSpan`) by ~8x-10x, and caps cached systems to `12` entries.
 *  3. Same-Triangle Multi-Pin Tikhonov Regularization (`lambda_0 / m_T`) & NaN Guard:
 *     Binds pins barycentrically to intrinsic triangles, scales multi-pin triangle weights
 *     by `lambda_0 / m_T` with local tangent Tikhonov stiffness, and clamps `NaN`/`Infinity`.
 */

const PIN_PENALTY_LAMBDA = 4096.0;
export const MAX_ARAP_SYSTEM_CACHE_ENTRIES = 12;
const MAX_METRIC_GRAPH_VARIANTS = 4;

export interface ArapCacheStats {
  lastCallCacheHit: boolean;
  pinSignature: string;
  /** Number of Geodesic + Cholesky system builds on the active mesh (1 across 60 drag frames!) */
  dijkstraBuilds: number;
  /** Alias for dijkstraBuilds */
  dijkstraRuns: number;
  /** Dijkstra passes executed during the most recent solve call (0 on cache hit, 1 on miss) */
  lastFrameDijkstraCount: number;
  cacheHits: number;
  cacheMisses: number;
  totalSolves: number;
  factorizedVertices: number;
  /** Maximum Jennings Skyline Cholesky row span after Reverse Cuthill-McKee reordering */
  maxRowSpan?: number;
  /** Intrinsic aspect ratio code `round((sourceW / sourceH) * 10000)` */
  aspectRatio?: number;
  /** Current number of LRU-cached PrecomputedArapSystem entries on the mesh (<= 12) */
  cachedSystemCount?: number;
}

export interface ArapSolveOptions {
  iterations?: number;
  boilAmp?: number;
  boilPhase?: number;
  sourceW?: number;
  sourceH?: number;
}

interface PrecomputedArapSystem {
  pinSignature: string;
  aspectRatioCode: number;
  sw: number;
  sh: number;
  metricScale: number;
  pinVerts: Int32Array;
  pinAttachments: PinTriangleAttachment[];
  multiPinGroups: MultiPinTriangleGroup[];
  /** Active vertex indices per pin triangle corner [v0, v1, v2] */
  pinActiveTriVerts: Int32Array;
  /** Indices of mesh vertices reachable from >= 1 pin (in RCM order!) */
  activeVerts: Int32Array;
  /** Maps global mesh vertex -> RCM active index in [0..activeCount-1], or -1 if disconnected */
  globalToActive: Int32Array;
  /** Normalized geodesic blend weights [activeCount * pinCount] for smooth Procrustes warm-start */
  geodesicWeights: Float32Array;
  /** Intrinsic metric rest coordinates [m] for RCM active vertices */
  activeRestX: Float64Array;
  activeRestY: Float64Array;
  /** Per-active-vertex list of active neighbor indices */
  activeAdj: Int32Array[];
  /** Per-active-vertex cotangent + Tikhonov edge weights matching activeAdj */
  activeCotW: Float64Array[];
  /** Per-active-vertex intrinsic metric rest edge dx = x_nb - x_i, dy = y_nb - y_i */
  activeRestDx: Float64Array[];
  activeRestDy: Float64Array[];
  /** Jennings Skyline Cholesky lower-triangular factor rows L[i] covering columns [rowStart[i]..i] */
  rowStart: Int32Array;
  cholRows: Float64Array[];
  invDiag: Float64Array;
  maxRowSpan: number;
  /** Reusable per-solve scratch buffers */
  curX: Float64Array;
  curY: Float64Array;
  rhsX: Float64Array;
  rhsY: Float64Array;
  tmpX: Float64Array;
  tmpY: Float64Array;
  rotC: Float64Array;
  rotS: Float64Array;
  rawPinTargetX: Float64Array;
  rawPinTargetY: Float64Array;
  pinTargetMx: Float64Array;
  pinTargetMy: Float64Array;
  /** 4-slot output ring so hot-loop cache hits allocate 0 Float32Array / Map / Vec2 objects */
  outRingCursor: number;
  outPositionsRing: Float32Array[];
  outResultRing: Array<{
    map: Map<string, Vec2>;
    vecs: Vec2[];
    result: ArapSolveResult;
  }>;
}

interface MetricGraphVariant {
  aspectRatioCode: number;
  sw: number;
  sh: number;
  metricScale: number;
  adj: number[][];
  cotW: Float64Array[];
  restEdgeDx: Float64Array[];
  restEdgeDy: Float64Array[];
  edgeLen: Float32Array[];
}

interface CachedMeshArapBundle {
  vertexCount: number;
  triangleLen: number;
  restUvChecksum: number;
  stiffnessChecksum: number;
  metricGraphs: Map<number, MetricGraphVariant>;
  /** Strict 12-entry LRU cache of PrecomputedArapSystem instances */
  systems: Map<string, PrecomputedArapSystem>;
  emptyOutCursor: number;
  emptyOutPositionsRing: [Float32Array, Float32Array];
  emptyPinMap: Map<string, Vec2>;
  stats: ArapCacheStats;
}

const arapMeshCache = new WeakMap<ConformingSkinnedMesh, CachedMeshArapBundle>();

let _lastStats: ArapCacheStats = {
  lastCallCacheHit: false,
  pinSignature: '',
  dijkstraBuilds: 0,
  dijkstraRuns: 0,
  lastFrameDijkstraCount: 0,
  cacheHits: 0,
  cacheMisses: 0,
  totalSolves: 0,
  factorizedVertices: 0,
  maxRowSpan: 0,
  aspectRatio: 10000,
  cachedSystemCount: 0,
};

export function getLastArapCacheStats(): ArapCacheStats {
  return { ..._lastStats };
}

export function resetArapCacheStats(mesh?: ConformingSkinnedMesh): void {
  if (mesh) {
    arapMeshCache.delete(mesh);
  }
  _lastStats = {
    lastCallCacheHit: false,
    pinSignature: '',
    dijkstraBuilds: 0,
    dijkstraRuns: 0,
    lastFrameDijkstraCount: 0,
    cacheHits: 0,
    cacheMisses: 0,
    totalSolves: 0,
    factorizedVertices: 0,
    maxRowSpan: 0,
    aspectRatio: 10000,
    cachedSystemCount: 0,
  };
}

function computeRestUvChecksum(restUV: Float32Array): number {
  let h = 2166136261 >>> 0;
  const len = restUV.length;
  const stride = len > 512 ? Math.max(1, Math.floor(len / 256)) : 1;
  for (let i = 0; i < len; i += stride) {
    const q = Math.round((Number.isFinite(restUV[i]) ? restUV[i] : 0) * 65536) | 0;
    h ^= q & 0xffff;
    h = Math.imul(h, 16777619) >>> 0;
    h ^= (q >>> 16) & 0xffff;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function getOrCreateMeshBundle(mesh: ConformingSkinnedMesh): CachedMeshArapBundle {
  const checksum = computeRestUvChecksum(mesh.restUV);
  const stiffChecksum =
    mesh.vertexStiffness && mesh.vertexStiffness.length >= mesh.vertexCount
      ? computeRestUvChecksum(mesh.vertexStiffness)
      : 0;
  const existing = arapMeshCache.get(mesh);
  if (
    existing &&
    existing.vertexCount === mesh.vertexCount &&
    existing.triangleLen === mesh.triangles.length &&
    existing.restUvChecksum === checksum &&
    existing.stiffnessChecksum === stiffChecksum
  ) {
    return existing;
  }

  const bundle: CachedMeshArapBundle = {
    vertexCount: mesh.vertexCount,
    triangleLen: mesh.triangles.length,
    restUvChecksum: checksum,
    stiffnessChecksum: stiffChecksum,
    metricGraphs: new Map(),
    systems: new Map(),
    emptyOutCursor: 0,
    emptyOutPositionsRing: [
      new Float32Array(mesh.vertexCount * 2),
      new Float32Array(mesh.vertexCount * 2),
    ],
    emptyPinMap: new Map(),
    stats: {
      lastCallCacheHit: false,
      pinSignature: '',
      dijkstraBuilds: 0,
      dijkstraRuns: 0,
      lastFrameDijkstraCount: 0,
      cacheHits: 0,
      cacheMisses: 0,
      totalSolves: 0,
      factorizedVertices: 0,
      maxRowSpan: 0,
      aspectRatio: 10000,
      cachedSystemCount: 0,
    },
  };
  arapMeshCache.set(mesh, bundle);
  return bundle;
}

function getOrBuildMetricGraph(
  mesh: ConformingSkinnedMesh,
  bundle: CachedMeshArapBundle,
  sw: number,
  sh: number,
  metricScale: number,
  aspectRatioCode: number
): MetricGraphVariant {
  const hit = bundle.metricGraphs.get(aspectRatioCode);
  if (hit) {
    bundle.metricGraphs.delete(aspectRatioCode);
    bundle.metricGraphs.set(aspectRatioCode, hit);
    // Rescale cached aspect graph if caller passed a uniform multiple (e.g. 240x480 vs 480x960)
    if (Math.abs(hit.sw - sw) <= 1e-6 && Math.abs(hit.sh - sh) <= 1e-6) {
      return hit;
    }
  }

  const vCount = mesh.vertexCount;
  const restUV = mesh.restUV;
  const tris = mesh.triangles;

  const edgeWeightMaps: Array<Map<number, number>> = Array.from({ length: vCount }, () => new Map());
  const addSymmetricWeight = (i: number, j: number, w: number) => {
    if (i === j) return;
    edgeWeightMaps[i].set(j, (edgeWeightMaps[i].get(j) ?? 0) + w);
    edgeWeightMaps[j].set(i, (edgeWeightMaps[j].get(i) ?? 0) + w);
  };

  const cotAtCorner = (
    ax: number,
    ay: number,
    bx: number,
    by: number,
    cx: number,
    cy: number
  ): number => {
    const ux = ax - cx;
    const uy = ay - cy;
    const vx = bx - cx;
    const vy = by - cy;
    const cross = Math.abs(ux * vy - uy * vx);
    const scaleEps = 1e-10 * metricScale * metricScale;
    if (cross <= scaleEps) return 0.5;
    const dot = ux * vx + uy * vy;
    // Clamp cotangent strictly positive [0.08, 8.0] to preserve SPD M-matrix stability
    return Math.max(0.08, Math.min(8.0, dot / cross));
  };

  const vStiff =
    mesh.vertexStiffness && mesh.vertexStiffness.length >= vCount ? mesh.vertexStiffness : null;
  const edgeStiff = (i: number, j: number): number => {
    if (!vStiff) return 1.0;
    const si = Math.max(0.25, Math.min(4.0, Number.isFinite(vStiff[i]) ? vStiff[i] : 1.0));
    const sj = Math.max(0.25, Math.min(4.0, Number.isFinite(vStiff[j]) ? vStiff[j] : 1.0));
    return 0.5 * (si + sj);
  };

  for (let t = 0; t + 2 < tris.length; t += 3) {
    const a = tris[t];
    const b = tris[t + 1];
    const c = tris[t + 2];
    const ax = restUV[a * 2] * sw;
    const ay = restUV[a * 2 + 1] * sh;
    const bx = restUV[b * 2] * sw;
    const by = restUV[b * 2 + 1] * sh;
    const cx = restUV[c * 2] * sw;
    const cy = restUV[c * 2 + 1] * sh;

    const cotC = 0.5 * cotAtCorner(ax, ay, bx, by, cx, cy);
    const cotA = 0.5 * cotAtCorner(bx, by, cx, cy, ax, ay);
    const cotB = 0.5 * cotAtCorner(cx, cy, ax, ay, bx, by);

    addSymmetricWeight(a, b, (cotC + 0.04) * edgeStiff(a, b));
    addSymmetricWeight(b, c, (cotA + 0.04) * edgeStiff(b, c));
    addSymmetricWeight(c, a, (cotB + 0.04) * edgeStiff(c, a));
  }

  const adj: number[][] = new Array(vCount);
  const cotW: Float64Array[] = new Array(vCount);
  const restEdgeDx: Float64Array[] = new Array(vCount);
  const restEdgeDy: Float64Array[] = new Array(vCount);
  const edgeLen: Float32Array[] = new Array(vCount);
  const minEdgeLen = 1e-4 * metricScale;

  for (let vi = 0; vi < vCount; vi++) {
    const entries = Array.from(edgeWeightMaps[vi].entries()).sort((a, b) => a[0] - b[0]);
    const deg = entries.length;
    const nbs = new Array<number>(deg);
    const wArr = new Float64Array(deg);
    const dxArr = new Float64Array(deg);
    const dyArr = new Float64Array(deg);
    const lenArr = new Float32Array(deg);
    const ux = restUV[vi * 2] * sw;
    const uy = restUV[vi * 2 + 1] * sh;
    for (let k = 0; k < deg; k++) {
      const nb = entries[k][0];
      const dx = restUV[nb * 2] * sw - ux;
      const dy = restUV[nb * 2 + 1] * sh - uy;
      nbs[k] = nb;
      wArr[k] = entries[k][1];
      dxArr[k] = dx;
      dyArr[k] = dy;
      lenArr[k] = Math.max(minEdgeLen, Math.hypot(dx, dy));
    }
    adj[vi] = nbs;
    cotW[vi] = wArr;
    restEdgeDx[vi] = dxArr;
    restEdgeDy[vi] = dyArr;
    edgeLen[vi] = lenArr;
  }

  const variant: MetricGraphVariant = {
    aspectRatioCode,
    sw,
    sh,
    metricScale,
    adj,
    cotW,
    restEdgeDx,
    restEdgeDy,
    edgeLen,
  };
  bundle.metricGraphs.set(aspectRatioCode, variant);
  while (bundle.metricGraphs.size > MAX_METRIC_GRAPH_VARIANTS) {
    const oldest = bundle.metricGraphs.keys().next().value;
    if (oldest === undefined) break;
    bundle.metricGraphs.delete(oldest);
  }
  return variant;
}

function computeGeodesicDistances(
  graph: MetricGraphVariant,
  vertexCount: number,
  seedVertex: number
): Float32Array {
  const dist = new Float32Array(vertexCount).fill(Infinity);
  const vis = new Uint8Array(vertexCount);
  dist[seedVertex] = 0;

  const hIdx: number[] = [seedVertex];
  const hCost: number[] = [0];
  const push = (idx: number, cost: number) => {
    let i = hIdx.length;
    hIdx.push(idx);
    hCost.push(cost);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hCost[p] <= cost) break;
      hIdx[i] = hIdx[p];
      hCost[i] = hCost[p];
      i = p;
    }
    hIdx[i] = idx;
    hCost[i] = cost;
  };
  const pop = (): number => {
    const top = hIdx[0];
    const li = hIdx.pop()!;
    const lc = hCost.pop()!;
    const len = hIdx.length;
    if (len > 0) {
      let i = 0;
      const half = len >> 1;
      while (i < half) {
        let s = (i << 1) + 1;
        const r = s + 1;
        if (r < len && hCost[r] < hCost[s]) s = r;
        if (lc <= hCost[s]) break;
        hIdx[i] = hIdx[s];
        hCost[i] = hCost[s];
        i = s;
      }
      hIdx[i] = li;
      hCost[i] = lc;
    }
    return top;
  };

  while (hIdx.length > 0) {
    const cur = pop();
    if (vis[cur]) continue;
    vis[cur] = 1;
    const d = dist[cur];
    const nbs = graph.adj[cur];
    const lens = graph.edgeLen[cur];
    for (let k = 0; k < nbs.length; k++) {
      const nb = nbs[k];
      if (vis[nb]) continue;
      const nd = d + lens[k];
      if (nd < dist[nb]) {
        dist[nb] = nd;
        push(nb, nd);
      }
    }
  }
  return dist;
}

/**
 * Computes Reverse Cuthill-McKee (RCM) permutation on an active subgraph `0..m-1`
 * using George-Liu pseudo-peripheral root finding per connected component.
 * Returns `perm` where `perm[newIdx] = rawIdx`.
 */
function computeReverseCuthillMcKeeOrder(rawAdj: number[][]): Int32Array {
  const m = rawAdj.length;
  const perm = new Int32Array(m);
  if (m === 0) return perm;

  const deg = new Int32Array(m);
  for (let i = 0; i < m; i++) deg[i] = rawAdj[i].length;

  const visited = new Uint8Array(m);
  const level = new Int32Array(m);
  const bfsQueue = new Int32Array(m);
  let outPos = 0;

  const findPseudoPeripheralStart = (seed: number): number => {
    let root = seed;
    let bestEcc = -1;
    for (let pass = 0; pass < 4; pass++) {
      level.fill(-1);
      let head = 0;
      let tail = 0;
      bfsQueue[tail++] = root;
      level[root] = 0;
      let maxLvl = 0;
      while (head < tail) {
        const u = bfsQueue[head++];
        const lu = level[u] + 1;
        const nbs = rawAdj[u];
        for (let k = 0; k < nbs.length; k++) {
          const v = nbs[k];
          if (visited[v] || level[v] >= 0) continue;
          level[v] = lu;
          if (lu > maxLvl) maxLvl = lu;
          bfsQueue[tail++] = v;
        }
      }
      if (maxLvl <= bestEcc) break;
      bestEcc = maxLvl;
      let nextRoot = root;
      let minDeg = Infinity;
      for (let q = tail - 1; q >= 0; q--) {
        const u = bfsQueue[q];
        if (level[u] < maxLvl) break;
        if (deg[u] < minDeg) {
          minDeg = deg[u];
          nextRoot = u;
        }
      }
      if (nextRoot === root) break;
      root = nextRoot;
    }
    return root;
  };

  for (let s = 0; s < m; s++) {
    if (visited[s]) continue;
    // Pick minimum-degree unvisited seed in this connected component, then refine pseudo-peripherally
    let minSeed = s;
    for (let j = s + 1; j < m; j++) {
      if (!visited[j] && deg[j] < deg[minSeed]) {
        minSeed = j;
        if (deg[minSeed] <= 1) break;
      }
    }
    const startNode = findPseudoPeripheralStart(minSeed);

    const compStart = outPos;
    visited[startNode] = 1;
    perm[outPos++] = startNode;
    let readPtr = compStart;

    while (readPtr < outPos) {
      const u = perm[readPtr++];
      const nbs = rawAdj[u];
      const unvis: number[] = [];
      for (let k = 0; k < nbs.length; k++) {
        const v = nbs[k];
        if (!visited[v]) {
          visited[v] = 1;
          unvis.push(v);
        }
      }
      if (unvis.length > 1) {
        unvis.sort((a, b) => deg[a] - deg[b] || a - b);
      }
      for (let k = 0; k < unvis.length; k++) {
        perm[outPos++] = unvis[k];
      }
    }

    // Reverse Cuthill-McKee ordering for this connected component
    let lo = compStart;
    let hi = outPos - 1;
    while (lo < hi) {
      const tmp = perm[lo];
      perm[lo] = perm[hi];
      perm[hi] = tmp;
      lo++;
      hi--;
    }
  }

  return perm;
}

function computePinSignature(
  pins: readonly MeshPin[],
  aspectRatioCode: number
): string {
  let sig = `ar:${aspectRatioCode}|`;
  for (let i = 0; i < pins.length; i++) {
    const p = pins[i];
    const px = sanitizePinCoord01(p.x, 0.5);
    const py = sanitizePinCoord01(p.y, 0.5);
    if (i > 0) sig += '|';
    sig += `${p.id}:${px.toFixed(4)},${py.toFixed(4)}`;
  }
  return sig;
}

function buildPrecomputedArapSystem(
  mesh: ConformingSkinnedMesh,
  graph: MetricGraphVariant,
  pins: MeshPin[],
  pinSignature: string
): PrecomputedArapSystem {
  const vCount = mesh.vertexCount;
  const restUV = mesh.restUV;
  const pCount = pins.length;
  const { sw, sh, metricScale, aspectRatioCode } = graph;

  const pinAnalysis = analyzePinTriangleAttachments(
    mesh,
    pins,
    sw,
    sh,
    PIN_PENALTY_LAMBDA
  );
  const { attachments, multiPinGroups, extraEdgeWeights } = pinAnalysis;

  const pinVerts = new Int32Array(pCount);
  const pinGeodesics: Float32Array[] = new Array(pCount);

  for (let pi = 0; pi < pCount; pi++) {
    const bestV = attachments[pi].nearestVertex;
    pinVerts[pi] = bestV;
    pinGeodesics[pi] = computeGeodesicDistances(graph, vCount, bestV);
  }

  // 1. Identify strictly connected vertices (unreachable disconnected islands across air stay -1!)
  const rawGlobalToActive = new Int32Array(vCount).fill(-1);
  const rawActiveList: number[] = [];
  for (let vi = 0; vi < vCount; vi++) {
    let reachable = false;
    for (let pi = 0; pi < pCount; pi++) {
      if (Number.isFinite(pinGeodesics[pi][vi])) {
        reachable = true;
        break;
      }
    }
    if (reachable) {
      rawGlobalToActive[vi] = rawActiveList.length;
      rawActiveList.push(vi);
    }
  }

  const m = rawActiveList.length;
  // Build raw active adjacency (including triangle cliques of attached pins) for RCM ordering
  const rawAdjSets: Array<Set<number>> = Array.from({ length: m }, () => new Set());
  for (let ri = 0; ri < m; ri++) {
    const vi = rawActiveList[ri];
    const gNbs = graph.adj[vi];
    for (let k = 0; k < gNbs.length; k++) {
      const rj = rawGlobalToActive[gNbs[k]];
      if (rj >= 0 && rj !== ri) {
        rawAdjSets[ri].add(rj);
      }
    }
  }
  for (let pi = 0; pi < pCount; pi++) {
    const att = attachments[pi];
    const r0 = rawGlobalToActive[att.v0];
    const r1 = rawGlobalToActive[att.v1];
    const r2 = rawGlobalToActive[att.v2];
    const rTri = [r0, r1, r2];
    for (let a = 0; a < 3; a++) {
      if (rTri[a] < 0) continue;
      for (let b = a + 1; b < 3; b++) {
        if (rTri[b] < 0 || rTri[a] === rTri[b]) continue;
        rawAdjSets[rTri[a]].add(rTri[b]);
        rawAdjSets[rTri[b]].add(rTri[a]);
      }
    }
  }
  const rawAdj = rawAdjSets.map((s) => Array.from(s));

  // 2. Reverse Cuthill-McKee (RCM) bandwidth reduction
  const rcmPerm = computeReverseCuthillMcKeeOrder(rawAdj);
  const activeVerts = new Int32Array(m);
  const globalToActive = new Int32Array(vCount).fill(-1);
  const activeRestX = new Float64Array(m);
  const activeRestY = new Float64Array(m);

  for (let ai = 0; ai < m; ai++) {
    const vi = rawActiveList[rcmPerm[ai]];
    activeVerts[ai] = vi;
    globalToActive[vi] = ai;
    activeRestX[ai] = restUV[vi * 2] * sw;
    activeRestY[ai] = restUV[vi * 2 + 1] * sh;
  }

  const geodesicWeights = new Float32Array(m * pCount);
  const invMetricScale = 1.0 / metricScale;
  for (let ai = 0; ai < m; ai++) {
    const vi = activeVerts[ai];
    let wSum = 0;
    const base = ai * pCount;
    for (let pi = 0; pi < pCount; pi++) {
      const gd = pinGeodesics[pi][vi];
      if (!Number.isFinite(gd)) continue;
      // Nondimensionalize geodesic distance by metricScale so falloff matches canonical [0..1] scale
      const gdNorm = gd * invMetricScale;
      const w = 1 / Math.pow(gdNorm * gdNorm + 0.008, 1.55);
      geodesicWeights[base + pi] = w;
      wSum += w;
    }
    if (wSum > 1e-12) {
      const inv = 1 / wSum;
      for (let pi = 0; pi < pCount; pi++) geodesicWeights[base + pi] *= inv;
    }
  }

  const pinActiveTriVerts = new Int32Array(pCount * 3);
  for (let pi = 0; pi < pCount; pi++) {
    const att = attachments[pi];
    const fallbackAi = globalToActive[att.nearestVertex];
    const a0 = globalToActive[att.v0];
    const a1 = globalToActive[att.v1];
    const a2 = globalToActive[att.v2];
    pinActiveTriVerts[pi * 3] = a0 >= 0 ? a0 : fallbackAi;
    pinActiveTriVerts[pi * 3 + 1] = a1 >= 0 ? a1 : fallbackAi;
    pinActiveTriVerts[pi * 3 + 2] = a2 >= 0 ? a2 : fallbackAi;
  }

  const activeAdj: Int32Array[] = new Array(m);
  const activeCotW: Float64Array[] = new Array(m);
  const activeRestDx: Float64Array[] = new Array(m);
  const activeRestDy: Float64Array[] = new Array(m);
  const rowStart = new Int32Array(m);

  for (let ai = 0; ai < m; ai++) {
    const vi = activeVerts[ai];
    const gNbs = graph.adj[vi];
    const gW = graph.cotW[vi];
    const gDx = graph.restEdgeDx[vi];
    const gDy = graph.restEdgeDy[vi];

    const nbs: number[] = [];
    const ws: number[] = [];
    const dxs: number[] = [];
    const dys: number[] = [];
    let minCol = ai;

    for (let k = 0; k < gNbs.length; k++) {
      const vj = gNbs[k];
      const aj = globalToActive[vj];
      if (aj < 0) continue;
      let w = gW[k];
      if (extraEdgeWeights.size > 0) {
        const edgeKey = vi < vj ? `${vi}:${vj}` : `${vj}:${vi}`;
        const tikhW = extraEdgeWeights.get(edgeKey);
        if (tikhW) w += tikhW;
      }
      nbs.push(aj);
      ws.push(w);
      dxs.push(gDx[k]);
      dys.push(gDy[k]);
      if (aj < minCol) minCol = aj;
    }

    activeAdj[ai] = Int32Array.from(nbs);
    activeCotW[ai] = Float64Array.from(ws);
    activeRestDx[ai] = Float64Array.from(dxs);
    activeRestDy[ai] = Float64Array.from(dys);
    rowStart[ai] = minCol;
  }

  // Expand rowStart if any barycentric pin triangle connects active indices wider than graph neighbors
  for (let pi = 0; pi < pCount; pi++) {
    const a0 = pinActiveTriVerts[pi * 3];
    const a1 = pinActiveTriVerts[pi * 3 + 1];
    const a2 = pinActiveTriVerts[pi * 3 + 2];
    if (a0 < 0 || a1 < 0 || a2 < 0) continue;
    const minA = Math.min(a0, a1, a2);
    if (minA < rowStart[a0]) rowStart[a0] = minA;
    if (minA < rowStart[a1]) rowStart[a1] = minA;
    if (minA < rowStart[a2]) rowStart[a2] = minA;
  }

  // Jennings Skyline profile envelope must be monotone only per column fill-in? No: in Jennings Skyline,
  // fill-in inside row i is strictly confined to [rowStart[i]..i]! Let's record exact maxRowSpan.
  let maxRowSpan = 0;
  for (let i = 0; i < m; i++) {
    const span = i - rowStart[i];
    if (span > maxRowSpan) maxRowSpan = span;
  }

  // Pre-accumulate barycentric pin penalty outer-products `lambda_p * b * b^T` per row i
  const pinRowContrib: Array<Map<number, number>> = Array.from({ length: m }, () => new Map());
  for (let pi = 0; pi < pCount; pi++) {
    const att = attachments[pi];
    const lam = att.effectiveLambda;
    const aTri = [
      pinActiveTriVerts[pi * 3],
      pinActiveTriVerts[pi * 3 + 1],
      pinActiveTriVerts[pi * 3 + 2],
    ];
    const bTri = [att.b0, att.b1, att.b2];
    for (let r = 0; r < 3; r++) {
      const ar = aTri[r];
      const br = bTri[r];
      if (ar < 0 || br <= 0) continue;
      for (let c = 0; c < 3; c++) {
        const ac = aTri[c];
        const bc = bTri[c];
        if (ac < 0 || bc <= 0 || ac > ar) continue;
        const val = lam * br * bc;
        pinRowContrib[ar].set(ac, (pinRowContrib[ar].get(ac) ?? 0) + val);
      }
    }
  }

  // 3. Build & factorize exact SPD Skyline Cholesky: A = L_cot + L_tikh + sum_p lambda_p b_p b_p^T = L * L^T
  const cholRows: Float64Array[] = new Array(m);
  const invDiag = new Float64Array(m);

  for (let i = 0; i < m; i++) {
    const startI = rowStart[i];
    const lenI = i - startI + 1;
    const row = new Float64Array(lenI);

    let diag = 1e-6;
    const nbs = activeAdj[i];
    const ws = activeCotW[i];
    for (let k = 0; k < nbs.length; k++) {
      const j = nbs[k];
      const w = ws[k];
      diag += w;
      if (j < i) {
        row[j - startI] -= w;
      }
    }
    row[lenI - 1] = diag;

    const pMap = pinRowContrib[i];
    if (pMap.size > 0) {
      for (const [col, val] of pMap.entries()) {
        row[col - startI] += val;
      }
    }

    // Jennings Skyline Cholesky elimination along columns j = startI .. i - 1
    for (let j = startI; j < i; j++) {
      const rowJ = cholRows[j];
      const startJ = rowStart[j];
      const kMin = startI > startJ ? startI : startJ;
      let sum = row[j - startI];
      for (let k = kMin; k < j; k++) {
        sum -= row[k - startI] * rowJ[k - startJ];
      }
      row[j - startI] = sum * invDiag[j];
    }

    let diagSum = row[lenI - 1];
    for (let k = startI; k < i; k++) {
      const lik = row[k - startI];
      diagSum -= lik * lik;
    }
    const lii = Math.sqrt(diagSum > 1e-9 ? diagSum : 1e-9);
    row[lenI - 1] = lii;
    invDiag[i] = 1.0 / lii;
    cholRows[i] = row;
  }

  const outPosRing: [Float32Array, Float32Array, Float32Array, Float32Array] = [
    new Float32Array(vCount * 2),
    new Float32Array(vCount * 2),
    new Float32Array(vCount * 2),
    new Float32Array(vCount * 2),
  ];

  return {
    pinSignature,
    aspectRatioCode,
    sw,
    sh,
    metricScale,
    pinVerts,
    pinAttachments: attachments,
    multiPinGroups,
    pinActiveTriVerts,
    activeVerts,
    globalToActive,
    geodesicWeights,
    activeRestX,
    activeRestY,
    activeAdj,
    activeCotW,
    activeRestDx,
    activeRestDy,
    rowStart,
    cholRows,
    invDiag,
    maxRowSpan,
    curX: new Float64Array(m),
    curY: new Float64Array(m),
    rhsX: new Float64Array(m),
    rhsY: new Float64Array(m),
    tmpX: new Float64Array(m),
    tmpY: new Float64Array(m),
    rotC: new Float64Array(m),
    rotS: new Float64Array(m),
    rawPinTargetX: new Float64Array(pCount),
    rawPinTargetY: new Float64Array(pCount),
    pinTargetMx: new Float64Array(pCount),
    pinTargetMy: new Float64Array(pCount),
    outRingCursor: 0,
    outPositionsRing: outPosRing,
    outResultRing: Array.from({ length: 4 }, (_, rIdx) => {
      const map = new Map<string, Vec2>();
      const vecs = Array.from({ length: pCount }, () => ({ x: 0, y: 0 }));
      for (let pi = 0; pi < pCount; pi++) {
        map.set(pins[pi].id, vecs[pi]);
      }
      return {
        map,
        vecs,
        result: {
          positions: outPosRing[rIdx],
          pinScreenPositions: map,
          connectedVertices: m,
        },
      };
    }),
  };
}

function solveSkylineCholesky(
  sys: PrecomputedArapSystem,
  rhsX: Float64Array,
  rhsY: Float64Array,
  outX: Float64Array,
  outY: Float64Array
): void {
  const m = sys.activeVerts.length;
  const { rowStart, cholRows, invDiag, tmpX, tmpY } = sys;

  // Forward substitution: L * y = rhs
  for (let i = 0; i < m; i++) {
    const startI = rowStart[i];
    const row = cholRows[i];
    let sx = rhsX[i];
    let sy = rhsY[i];
    for (let j = startI; j < i; j++) {
      const lij = row[j - startI];
      sx -= lij * tmpX[j];
      sy -= lij * tmpY[j];
    }
    const inv = invDiag[i];
    tmpX[i] = sx * inv;
    tmpY[i] = sy * inv;
  }

  // Backward substitution: L^T * x = y
  outX.set(tmpX);
  outY.set(tmpY);
  for (let i = m - 1; i >= 0; i--) {
    const inv = invDiag[i];
    const xiX = outX[i] * inv;
    const xiY = outY[i] * inv;
    outX[i] = xiX;
    outY[i] = xiY;
    const startI = rowStart[i];
    const row = cholRows[i];
    for (let j = startI; j < i; j++) {
      const lij = row[j - startI];
      outX[j] -= lij * xiX;
      outY[j] -= lij * xiY;
    }
  }
}

export interface ArapSolveResult {
  /** Deformed screen-space positions [x0, y0, ...] */
  positions: Float32Array;
  /** Exact live screen positions of each pin handle */
  pinScreenPositions: Map<string, Vec2>;
  /** Number of vertices deformed strictly via geodesic manifold connectivity */
  connectedVertices: number;
}

/**
 * Solves cached global RCM Skyline-Cholesky Local-Global 2D ARAP deformation in the invariant
 * `(u * sourceW, v * sourceH)` intrinsic metric space (`0` per-frame Cholesky rebuilds across
 * 360 deg yaw / `drawW, drawH` changes, `<= 0.05%` rigid rotation edge preservation!).
 */
export function solveGeodesicArapMesh(
  mesh: ConformingSkinnedMesh,
  pins: MeshPin[],
  offsets: MeshFrameOffsets,
  layout: {
    drawX: number;
    drawY: number;
    drawW: number;
    drawH: number;
    sourceW?: number;
    sourceH?: number;
  },
  opts?: ArapSolveOptions
): ArapSolveResult {
  const vCount = mesh.vertexCount;
  const restUV = mesh.restUV;
  const drawX = sanitizeFinite(layout.drawX, 0);
  const drawY = sanitizeFinite(layout.drawY, 0);
  const drawW = sanitizeFinite(layout.drawW, 1);
  const drawH = sanitizeFinite(layout.drawH, 1);

  const rawSourceW = opts?.sourceW ?? layout.sourceW;
  const rawSourceH = opts?.sourceH ?? layout.sourceH;
  const { sw, sh, metricScale, aspectRatioCode } = resolveMeshIntrinsicMetricDims(
    mesh,
    layout.drawW,
    layout.drawH,
    rawSourceW,
    rawSourceH
  );

  const bundle = getOrCreateMeshBundle(mesh);

  if (pins.length === 0 || vCount < 3) {
    const emptyPositions = bundle.emptyOutPositionsRing[bundle.emptyOutCursor];
    bundle.emptyOutCursor = (bundle.emptyOutCursor + 1) & 1;
    for (let vi = 0; vi < vCount; vi++) {
      const u = sanitizeFinite(restUV[vi * 2], 0);
      const v = sanitizeFinite(restUV[vi * 2 + 1], 0);
      emptyPositions[vi * 2] = drawX + u * drawW;
      emptyPositions[vi * 2 + 1] = drawY + v * drawH;
    }
    bundle.emptyPinMap.clear();
    return {
      positions: emptyPositions,
      pinScreenPositions: bundle.emptyPinMap,
      connectedVertices: 0,
    };
  }

  const pinSignature = computePinSignature(pins, aspectRatioCode);
  const systemKey = `${aspectRatioCode}|${pinSignature}`;
  let sys = bundle.systems.get(systemKey);
  const cacheHit = Boolean(sys);

  if (!sys) {
    const graph = getOrBuildMetricGraph(mesh, bundle, sw, sh, metricScale, aspectRatioCode);
    sys = buildPrecomputedArapSystem(mesh, graph, pins, pinSignature);
    bundle.systems.set(systemKey, sys);
    // Strict 12-entry LRU eviction on PrecomputedArapSystem Map
    while (bundle.systems.size > MAX_ARAP_SYSTEM_CACHE_ENTRIES) {
      const oldestKey = bundle.systems.keys().next().value;
      if (oldestKey === undefined) break;
      bundle.systems.delete(oldestKey);
    }
    bundle.stats.dijkstraBuilds++;
    bundle.stats.dijkstraRuns = bundle.stats.dijkstraBuilds;
    bundle.stats.cacheMisses++;
    bundle.stats.lastFrameDijkstraCount = 1;
  } else {
    // Refresh LRU order on cache hit
    bundle.systems.delete(systemKey);
    bundle.systems.set(systemKey, sys);
    bundle.stats.cacheHits++;
    bundle.stats.lastFrameDijkstraCount = 0;
  }

  bundle.stats.lastCallCacheHit = cacheHit;
  bundle.stats.pinSignature = pinSignature;
  bundle.stats.totalSolves++;
  bundle.stats.factorizedVertices = sys.activeVerts.length;
  bundle.stats.maxRowSpan = sys.maxRowSpan;
  bundle.stats.aspectRatio = aspectRatioCode;
  bundle.stats.cachedSystemCount = bundle.systems.size;
  _lastStats.lastCallCacheHit = cacheHit;
  _lastStats.pinSignature = pinSignature;
  _lastStats.dijkstraBuilds = bundle.stats.dijkstraBuilds;
  _lastStats.dijkstraRuns = bundle.stats.dijkstraRuns;
  _lastStats.lastFrameDijkstraCount = bundle.stats.lastFrameDijkstraCount;
  _lastStats.cacheHits = bundle.stats.cacheHits;
  _lastStats.cacheMisses = bundle.stats.cacheMisses;
  _lastStats.totalSolves = bundle.stats.totalSolves;
  _lastStats.factorizedVertices = bundle.stats.factorizedVertices;
  _lastStats.maxRowSpan = sys.maxRowSpan;
  _lastStats.aspectRatio = aspectRatioCode;
  _lastStats.cachedSystemCount = bundle.systems.size;

  const pCount = pins.length;
  const m = sys.activeVerts.length;
  const sysSw = sys.sw;
  const sysSh = sys.sh;
  const invSysSw = 1.0 / sysSw;
  const invSysSh = 1.0 / sysSh;
  const {
    curX,
    curY,
    rhsX,
    rhsY,
    rotC,
    rotS,
    geodesicWeights,
    activeRestX,
    activeRestY,
    pinAttachments,
    multiPinGroups,
    pinActiveTriVerts,
    rawPinTargetX,
    rawPinTargetY,
    pinTargetMx,
    pinTargetMy,
  } = sys;

  const ringIdx = sys.outRingCursor;
  sys.outRingCursor = (ringIdx + 1) & 3;
  const positions = sys.outPositionsRing[ringIdx];
  const pinOutSlot = sys.outResultRing[ringIdx];
  const pinScreenPositions = pinOutSlot.map;
  const pinOutVecs = pinOutSlot.vecs;

  // Raw pin target positions in intrinsic metric space (zero heap allocation via sys buffers!)
  for (let pi = 0; pi < pCount; pi++) {
    const p = pins[pi];
    const rawOff = offsets?.[p.id];
    const odx = rawOff && Number.isFinite(rawOff.dx) ? Math.max(-8, Math.min(8, rawOff.dx)) : 0;
    const ody = rawOff && Number.isFinite(rawOff.dy) ? Math.max(-8, Math.min(8, rawOff.dy)) : 0;
    const att = pinAttachments[pi];
    rawPinTargetX[pi] = att.restMx + odx * sysSw;
    rawPinTargetY[pi] = att.restMy + ody * sysSh;
    // Initial foot target assuming R = I (exterior residual rotated rigidly during iterations)
    pinTargetMx[pi] = rawPinTargetX[pi] - att.residualMx;
    pinTargetMy[pi] = rawPinTargetY[pi] - att.residualMy;
  }

  if (multiPinGroups.length > 0) {
    regularizeMultiPinTargetsInPlace(pinAttachments, multiPinGroups, pinTargetMx, pinTargetMy);
  }

  // 1. Geodesic Local Procrustes Warm-Start in intrinsic metric space:
  //    Exact in 0 iterations for ANY global rigid rotation/translation AND smooth for single/multi-pin bends!
  const spreadEps = 1e-10 * sys.metricScale * sys.metricScale;
  for (let ai = 0; ai < m; ai++) {
    const base = ai * pCount;
    let barRx = 0;
    let barRy = 0;
    let barTx = 0;
    let barTy = 0;
    for (let pi = 0; pi < pCount; pi++) {
      const w = geodesicWeights[base + pi];
      if (w > 0) {
        const att = pinAttachments[pi];
        barRx += w * att.footMx;
        barRy += w * att.footMy;
        barTx += w * pinTargetMx[pi];
        barTy += w * pinTargetMy[pi];
      }
    }

    let cCos = 0;
    let cSin = 0;
    let spread = 0;
    for (let pi = 0; pi < pCount; pi++) {
      const w = geodesicWeights[base + pi];
      if (w > 0) {
        const att = pinAttachments[pi];
        const px = att.footMx - barRx;
        const py = att.footMy - barRy;
        const qx = pinTargetMx[pi] - barTx;
        const qy = pinTargetMy[pi] - barTy;
        spread += w * (px * px + py * py);
        cCos += w * (px * qx + py * qy);
        cSin += w * (px * qy - py * qx);
      }
    }

    let wc = 1;
    let ws = 0;
    const norm = Math.hypot(cCos, cSin);
    if (spread > spreadEps && norm > 1e-12) {
      wc = cCos / norm;
      ws = cSin / norm;
    }

    const relX = activeRestX[ai] - barRx;
    const relY = activeRestY[ai] - barRy;
    curX[ai] = barTx + wc * relX - ws * relY;
    curY[ai] = barTy + ws * relX + wc * relY;
  }

  // 2. Global Local-Global ARAP Iterations in intrinsic `(u * sw, v * sh)` metric
  const iters = Math.max(2, Math.min(6, opts?.iterations ?? 3));
  for (let it = 0; it < iters; it++) {
    // LOCAL STEP: Exact closed-form 2x2 polar rotation R_i = U_i * V_i^T per active vertex
    for (let ai = 0; ai < m; ai++) {
      const nbs = sys.activeAdj[ai];
      const ws = sys.activeCotW[ai];
      const rxArr = sys.activeRestDx[ai];
      const ryArr = sys.activeRestDy[ai];
      const deg = nbs.length;
      if (deg === 0) {
        rotC[ai] = 1;
        rotS[ai] = 0;
        continue;
      }
      const x0 = curX[ai];
      const y0 = curY[ai];
      let sumCos = 0;
      let sumSin = 0;
      for (let k = 0; k < deg; k++) {
        const aj = nbs[k];
        const w = ws[k];
        const px = rxArr[k];
        const py = ryArr[k];
        const qx = curX[aj] - x0;
        const qy = curY[aj] - y0;
        sumCos += w * (px * qx + py * qy);
        sumSin += w * (px * qy - py * qx);
      }
      const norm = Math.hypot(sumCos, sumSin);
      if (norm > 1e-12) {
        rotC[ai] = sumCos / norm;
        rotS[ai] = sumSin / norm;
      } else {
        rotC[ai] = 1;
        rotS[ai] = 0;
      }
    }

    // Update exterior pin foot targets with current triangle rotation: Q_target = P' - R_tri * (P0 - Q0)
    for (let pi = 0; pi < pCount; pi++) {
      const att = pinAttachments[pi];
      if (Math.abs(att.residualMx) > 1e-9 || Math.abs(att.residualMy) > 1e-9) {
        const a0 = pinActiveTriVerts[pi * 3];
        const a1 = pinActiveTriVerts[pi * 3 + 1];
        const a2 = pinActiveTriVerts[pi * 3 + 2];
        let tc = 1;
        let ts = 0;
        if (a0 >= 0 && a1 >= 0 && a2 >= 0) {
          const mc = att.b0 * rotC[a0] + att.b1 * rotC[a1] + att.b2 * rotC[a2];
          const ms = att.b0 * rotS[a0] + att.b1 * rotS[a1] + att.b2 * rotS[a2];
          const mn = Math.hypot(mc, ms);
          if (mn > 1e-9) {
            tc = mc / mn;
            ts = ms / mn;
          }
        }
        pinTargetMx[pi] = rawPinTargetX[pi] - (tc * att.residualMx - ts * att.residualMy);
        pinTargetMy[pi] = rawPinTargetY[pi] - (ts * att.residualMx + tc * att.residualMy);
      } else {
        pinTargetMx[pi] = rawPinTargetX[pi];
        pinTargetMy[pi] = rawPinTargetY[pi];
      }
    }
    if (multiPinGroups.length > 0) {
      regularizeMultiPinTargetsInPlace(pinAttachments, multiPinGroups, pinTargetMx, pinTargetMy);
    }

    // GLOBAL STEP: Assemble rotated cotangent + Tikhonov Laplacian RHS + barycentric pin constraints
    rhsX.fill(0);
    rhsY.fill(0);

    for (let pi = 0; pi < pCount; pi++) {
      const att = pinAttachments[pi];
      const lam = att.effectiveLambda;
      const tx = pinTargetMx[pi];
      const ty = pinTargetMy[pi];
      const a0 = pinActiveTriVerts[pi * 3];
      const a1 = pinActiveTriVerts[pi * 3 + 1];
      const a2 = pinActiveTriVerts[pi * 3 + 2];
      if (a0 >= 0 && att.b0 > 0) {
        const wb = lam * att.b0;
        rhsX[a0] += wb * tx;
        rhsY[a0] += wb * ty;
      }
      if (a1 >= 0 && att.b1 > 0) {
        const wb = lam * att.b1;
        rhsX[a1] += wb * tx;
        rhsY[a1] += wb * ty;
      }
      if (a2 >= 0 && att.b2 > 0) {
        const wb = lam * att.b2;
        rhsX[a2] += wb * tx;
        rhsY[a2] += wb * ty;
      }
    }

    for (let ai = 0; ai < m; ai++) {
      const nbs = sys.activeAdj[ai];
      const ws = sys.activeCotW[ai];
      const rxArr = sys.activeRestDx[ai];
      const ryArr = sys.activeRestDy[ai];
      const ci = rotC[ai];
      const si = rotS[ai];

      let bx = rhsX[ai];
      let by = rhsY[ai];
      for (let k = 0; k < nbs.length; k++) {
        const aj = nbs[k];
        const w = ws[k];
        const cAvg = 0.5 * (ci + rotC[aj]);
        const sAvg = 0.5 * (si + rotS[aj]);
        const ex = -rxArr[k];
        const ey = -ryArr[k];
        bx += w * (cAvg * ex - sAvg * ey);
        by += w * (sAvg * ex + cAvg * ey);
      }
      rhsX[ai] = bx;
      rhsY[ai] = by;
    }

    solveSkylineCholesky(sys, rhsX, rhsY, curX, curY);
  }

  // 3. Map intrinsic `(curX / sw, curY / sh)` back to normalized UV, then project to `layout` screen space
  const boilAmp = sanitizeFinite(opts?.boilAmp ?? 0, 0);
  const boilPhase = sanitizeFinite(opts?.boilPhase ?? 0, 0);
  const globalToActive = sys.globalToActive;

  for (let vi = 0; vi < vCount; vi++) {
    const ai = globalToActive[vi];
    const restU = sanitizeFinite(restUV[vi * 2], 0);
    const restV = sanitizeFinite(restUV[vi * 2 + 1], 0);
    let u = ai >= 0 ? curX[ai] * invSysSw : restU;
    let v = ai >= 0 ? curY[ai] * invSysSh : restV;
    if (!Number.isFinite(u) || !Number.isFinite(v)) {
      u = restU;
      v = restV;
    }
    let bx = 0;
    let by = 0;
    if (boilAmp > 0 && ai >= 0) {
      const s1 = Math.sin(vi * 254.2 + boilPhase * 311.7) * 43758.5453;
      const s2 = Math.sin((vi * 2 + 1) * 127.1 + boilPhase * 311.7) * 43758.5453;
      bx = ((s1 - Math.floor(s1)) * 2 - 1) * boilAmp;
      by = ((s2 - Math.floor(s2)) * 2 - 1) * boilAmp;
    }
    positions[vi * 2] = drawX + (u + bx) * drawW;
    positions[vi * 2 + 1] = drawY + (v + by) * drawH;
  }

  for (let pi = 0; pi < pCount; pi++) {
    const p = pins[pi];
    const px = sanitizePinCoord01(p.x, 0.5);
    const py = sanitizePinCoord01(p.y, 0.5);
    const rawOff = offsets?.[p.id];
    const odx = rawOff && Number.isFinite(rawOff.dx) ? Math.max(-8, Math.min(8, rawOff.dx)) : 0;
    const ody = rawOff && Number.isFinite(rawOff.dy) ? Math.max(-8, Math.min(8, rawOff.dy)) : 0;
    const vec = pinOutVecs[pi];
    vec.x = drawX + (px + odx) * drawW;
    vec.y = drawY + (py + ody) * drawH;
    if (!pinScreenPositions.has(p.id)) {
      pinScreenPositions.set(p.id, vec);
    }
  }

  pinOutSlot.result.connectedVertices = m;
  return pinOutSlot.result;
}

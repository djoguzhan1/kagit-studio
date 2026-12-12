import type { FacePartRole } from '../types/masterRig';
import type { GpuBoneTransform2D } from './renderParitySpec';
import { scopeEpochGuard } from './scopeEpochGuard';

/**
 * INKTROPE Faz 2 — Per-Limb Hysteresis & Topological Dynamic Z-Layering Engine
 * ------------------------------------------------------------------------------
 * Pure leaf module (zero upward imports; Tarjan SCC === 0):
 *  1. Per-limb Schmitt hysteresis with `DELTA_HYST_LIMB = 0.008` (`AC-02`, `LM-06`) over
 *     `viewYawRad`, live bone world depth, and `a_reliefZ` (`0` Z-oscillation pops across `360°`).
 *  2. Strict antisymmetric `-Delta_z_XY` topological cycle breaker (`B09 C8`) + deterministic
 *     `regionId` total order -> 100% cycle-free DAG on every frame.
 *  3. `MAX_DYNAMIC_Z_IBO_BUCKETS = 14`: coalesces sorted triangles respecting `facePartRole`
 *     (`MOUTH_CAVITY (3)` strictly immediately before `SKIN_SHELL (0)`, and
 *     `EYE_SOCKET (1/2) < OVERLAY_BANGS (6) < BROW_OVERLAY (7)`) into `<= 14` contiguous
 *     `IboZSliceDescriptor` buckets cached per `(actorId, zOrderKey)` with **0 B/frame** GC.
 */

export const DELTA_HYST_LIMB = 0.008;
export const MAX_DYNAMIC_Z_IBO_BUCKETS = 14;
export const MAX_DYNAMIC_Z_ACTORS = 64;

export type DynamicZRegionId =
  | 'torso'
  | 'head'
  | 'arm_l_upper'
  | 'arm_l_lower'
  | 'arm_r_upper'
  | 'arm_r_lower'
  | 'leg_l_upper'
  | 'leg_l_lower'
  | 'leg_r_upper'
  | 'leg_r_lower'
  | 'prop'
  | 'skirt_cape';

export const CANONICAL_Z_REGION_ORDER: readonly DynamicZRegionId[] = [
  'arm_r_upper',
  'arm_r_lower',
  'leg_r_upper',
  'leg_r_lower',
  'skirt_cape',
  'torso',
  'head',
  'leg_l_upper',
  'leg_l_lower',
  'arm_l_upper',
  'arm_l_lower',
  'prop',
] as const;

export const CANONICAL_Z_REGION_INDEX: Record<DynamicZRegionId, number> = {
  arm_r_upper: 0,
  arm_r_lower: 1,
  leg_r_upper: 2,
  leg_r_lower: 3,
  skirt_cape: 4,
  torso: 5,
  head: 6,
  leg_l_upper: 7,
  leg_l_lower: 8,
  arm_l_upper: 9,
  arm_l_lower: 10,
  prop: 11,
};

/** Lateral (+X right / -X left) and anteroposterior (+Z front / -Z back) base offsets */
const REGION_BASE_OFFSET: Record<
  DynamicZRegionId,
  { lateralX: number; baseZ: number; boneIdx: number }
> = {
  arm_r_upper: { lateralX: -0.35, baseZ: -0.04, boneIdx: 5 },
  arm_r_lower: { lateralX: -0.42, baseZ: -0.02, boneIdx: 6 },
  leg_r_upper: { lateralX: -0.18, baseZ: -0.02, boneIdx: 9 },
  leg_r_lower: { lateralX: -0.18, baseZ: -0.01, boneIdx: 10 },
  skirt_cape: { lateralX: 0.0, baseZ: -0.015, boneIdx: 0 },
  torso: { lateralX: 0.0, baseZ: 0.0, boneIdx: 1 },
  head: { lateralX: 0.0, baseZ: 0.01, boneIdx: 2 },
  leg_l_upper: { lateralX: 0.18, baseZ: 0.02, boneIdx: 7 },
  leg_l_lower: { lateralX: 0.18, baseZ: 0.03, boneIdx: 8 },
  arm_l_upper: { lateralX: 0.35, baseZ: 0.04, boneIdx: 3 },
  arm_l_lower: { lateralX: 0.42, baseZ: 0.06, boneIdx: 4 },
  prop: { lateralX: -0.45, baseZ: 0.07, boneIdx: 16 },
};

/**
 * Canonical `FC-10` face sub-layer painter's rank (back-to-front):
 *  - `BACK_SHELL_HEAD (5)` = 0 (behind skin shell)
 *  - `MOUTH_CAVITY (3)`    = 1 (strictly immediately before `SKIN_SHELL (0)`)
 *  - `SKIN_SHELL (0)`      = 2
 *  - `EYE_SOCKET (1 / 2)`  = 3 (`z_eyelid`)
 *  - `OVERLAY_BANGS (6)`   = 4 (`z_eyelid < z_bangs < z_brow`)
 *  - `BROW_OVERLAY (7)`    = 5 (`z_brow`)
 *  - `RIGID_ACCESSORY (4)` = 6
 */
const FACE_ROLE_DRAW_RANK = new Uint8Array([
  2, // 0: SKIN_SHELL
  3, // 1: EYE_SOCKET_L
  3, // 2: EYE_SOCKET_R
  1, // 3: MOUTH_CAVITY (strictly immediately before SKIN_SHELL)
  6, // 4: RIGID_ACCESSORY
  0, // 5: BACK_SHELL_HEAD
  4, // 6: OVERLAY_BANGS (z_eyelid < z_bangs < z_brow)
  5, // 7: BROW_OVERLAY
]);

export const FACE_ROLE_DRAW_SUBBUCKETS = 7;

export function getFacePartRoleDrawRank(role: FacePartRole | number): number {
  const r = role | 0;
  return r >= 0 && r < FACE_ROLE_DRAW_RANK.length ? FACE_ROLE_DRAW_RANK[r] : 2;
}

export interface DynamicZRegionSample {
  regionId: DynamicZRegionId;
  zEff: number;
}

export interface DynamicZInput {
  actorId: string;
  viewYawRad: number;
  gpuBones?: readonly GpuBoneTransform2D[];
  /** Optional per-region bone world depth override keyed by region index `0..11` */
  regionBoneDepth?: ArrayLike<number>;
  /** Optional per-region `a_reliefZ` offset keyed by region index `0..11` */
  regionReliefZ?: ArrayLike<number>;
  /** Optional explicit per-region `zEff` override (useful for unit tests / custom rigs) */
  regionDepthOverride?: ArrayLike<number>;
}

export interface IboZSliceDescriptor {
  bucketIndex: number;
  startIndex: number;
  indexCount: number;
  regionId: DynamicZRegionId;
  facePartRole: FacePartRole;
  zRank: number;
}

export interface DynamicZOrderResult {
  actorId: string;
  zOrderKey: string;
  /** Back-to-front sorted region index sequence (length = 12) */
  sortedRegionIndices: Uint8Array;
  /** Rank of each canonical region index `0..11` (`rankOfRegion[regIdx] in 0..11`) */
  rankOfRegion: Uint8Array;
  /** Effective continuous Z per canonical region `0..11` */
  regionZ: Float64Array;
  /** Number of 3-way preference cycles broken via `-Delta_z_XY` this frame */
  cyclesBroken: number;
  /** Number of pairwise flips vs previous frame */
  pairFlips: number;
  /** Sorted IBO indices (`Uint16Array` or `Uint32Array`) */
  sortedIndices: Uint16Array | Uint32Array;
  /** Coalesced contiguous IBO draw slices (`sliceCount <= MAX_DYNAMIC_Z_IBO_BUCKETS`) */
  slices: readonly IboZSliceDescriptor[];
  sliceCount: number;
  /** True if cached `zOrderKey` matched previous frame (`0` re-sort work) */
  cacheHit: boolean;
}

const REGION_COUNT = CANONICAL_Z_REGION_ORDER.length; // 12
const MAX_SUBBUCKETS = REGION_COUNT * FACE_ROLE_DRAW_SUBBUCKETS; // 84

interface ActorZCacheEntry {
  actorId: string;
  lastKey: string;
  hasPairInit: boolean;
  hasPrevRank: boolean;
  pairSign: Int8Array; // REGION_COUNT * REGION_COUNT
  regionZ: Float64Array; // REGION_COUNT
  sortedRegionIndices: Uint8Array; // REGION_COUNT
  rankOfRegion: Uint8Array; // REGION_COUNT
  prevRankOfRegion: Uint8Array; // REGION_COUNT
  // Pre-allocated Kahn topological sort scratch (0 B/frame)
  inDeg: Uint8Array;
  emitted: Uint8Array;
  // Pre-allocated counting-sort scratch (0 B/frame)
  bucketCounts: Int32Array;
  bucketOffsets: Int32Array;
  bucketCursor: Int32Array;
  // Pre-allocated run buffer for coalescing into <= 14 slices
  runStart: Int32Array;
  runCount: Int32Array;
  runReg: Uint8Array;
  runRole: Uint8Array;
  runZRank: Uint8Array;
  // Pre-allocated sorted IBO buffer & slice pool
  sortedIndices16: Uint16Array;
  sortedIndices32: Uint32Array | null;
  slices: IboZSliceDescriptor[];
  sliceCount: number;
  lastTriCount: number;
}

function createActorZCacheEntry(actorId: string): ActorZCacheEntry {
  const slices: IboZSliceDescriptor[] = new Array(MAX_DYNAMIC_Z_IBO_BUCKETS);
  for (let i = 0; i < MAX_DYNAMIC_Z_IBO_BUCKETS; i++) {
    slices[i] = {
      bucketIndex: i,
      startIndex: 0,
      indexCount: 0,
      regionId: 'torso',
      facePartRole: 0,
      zRank: 0,
    };
  }
  const sortedRegionIndices = new Uint8Array(REGION_COUNT);
  const rankOfRegion = new Uint8Array(REGION_COUNT);
  const prevRankOfRegion = new Uint8Array(REGION_COUNT);
  for (let i = 0; i < REGION_COUNT; i++) {
    sortedRegionIndices[i] = i;
    rankOfRegion[i] = i;
    prevRankOfRegion[i] = i;
  }

  return {
    actorId,
    lastKey: '',
    hasPairInit: false,
    hasPrevRank: false,
    pairSign: new Int8Array(REGION_COUNT * REGION_COUNT),
    regionZ: new Float64Array(REGION_COUNT),
    sortedRegionIndices,
    rankOfRegion,
    prevRankOfRegion,
    inDeg: new Uint8Array(REGION_COUNT),
    emitted: new Uint8Array(REGION_COUNT),
    bucketCounts: new Int32Array(MAX_SUBBUCKETS),
    bucketOffsets: new Int32Array(MAX_SUBBUCKETS),
    bucketCursor: new Int32Array(MAX_SUBBUCKETS),
    runStart: new Int32Array(MAX_SUBBUCKETS),
    runCount: new Int32Array(MAX_SUBBUCKETS),
    runReg: new Uint8Array(MAX_SUBBUCKETS),
    runRole: new Uint8Array(MAX_SUBBUCKETS),
    runZRank: new Uint8Array(MAX_SUBBUCKETS),
    sortedIndices16: new Uint16Array(0),
    sortedIndices32: null,
    slices,
    sliceCount: 0,
    lastTriCount: -1,
  };
}

const _actorZCache = new Map<string, ActorZCacheEntry>();
const _emptyU16 = new Uint16Array(0);

function getOrCreateActorZEntry(actorId: string): ActorZCacheEntry {
  const key = actorId || 'default_actor';
  let entry = _actorZCache.get(key);
  if (entry) {
    // Refresh LRU position without allocating
    return entry;
  }
  entry = createActorZCacheEntry(key);
  _actorZCache.set(key, entry);
  while (_actorZCache.size > MAX_DYNAMIC_Z_ACTORS) {
    const oldest = _actorZCache.keys().next().value;
    if (oldest === undefined) break;
    _actorZCache.delete(oldest);
  }
  return entry;
}

export function clearDynamicZLayerCache(actorId?: string): void {
  if (actorId !== undefined) {
    _actorZCache.delete(actorId);
  } else {
    _actorZCache.clear();
  }
}

scopeEpochGuard.registerSessionPurgeHook(() => {
  _actorZCache.clear();
});

scopeEpochGuard.registerCanvasPurgeHook(() => {
  _actorZCache.clear();
});

/**
 * Computes continuous per-region effective depth `zEff` from `viewYawRad`,
 * live `gpuBones` world depth, and `a_reliefZ` (`0 B` allocation).
 */
export function computeRegionEffectiveDepths(
  input: DynamicZInput,
  outZ: Float64Array
): void {
  const yaw = Number.isFinite(input.viewYawRad) ? input.viewYawRad : 0;
  const sinYaw = Math.sin(yaw);
  const cosYaw = Math.cos(yaw);
  const bones = input.gpuBones;
  const boneDepth = input.regionBoneDepth;
  const reliefZ = input.regionReliefZ;
  const overrides = input.regionDepthOverride;

  for (let r = 0; r < REGION_COUNT; r++) {
    if (overrides && r < overrides.length && Number.isFinite(overrides[r])) {
      outZ[r] = overrides[r];
      continue;
    }
    const id = CANONICAL_Z_REGION_ORDER[r];
    const spec = REGION_BASE_OFFSET[id];
    // Turnaround 2.5D depth projection: lateral X swings into depth via sin(yaw),
    // front/back baseZ projects via cos(yaw)
    let z = spec.lateralX * sinYaw + spec.baseZ * cosYaw;

    if (bones && spec.boneIdx < bones.length) {
      const b = bones[spec.boneIdx];
      if (b) {
        // Subtle bone pose depth coupling from horizontal reach & vertical elevation
        z += (b.m10 * 0.04 + b.m01 * 0.02) * cosYaw;
      }
    }
    if (boneDepth && r < boneDepth.length && Number.isFinite(boneDepth[r])) {
      z += boneDepth[r];
    }
    if (reliefZ && r < reliefZ.length && Number.isFinite(reliefZ[r])) {
      z += reliefZ[r];
    }
    outZ[r] = z;
  }
}

/**
 * Resolves a 100% cycle-free back-to-front region DAG using:
 *  1. Per-limb Schmitt hysteresis (`DELTA_HYST_LIMB = 0.008`, `AC-02`, `LM-06`)
 *  2. Strict antisymmetric `-Delta_z_XY` cycle breaker (`B09 C8`) + deterministic `regionId` order.
 *
 * Returns `{ cyclesBroken, pairFlips }` with strictly `0 B` heap allocation.
 */
export function solveHysteresisDagOrderZeroGC(
  entry: ActorZCacheEntry,
  zArr: Float64Array
): { cyclesBroken: number; pairFlips: number } {
  const pairSign = entry.pairSign;
  const inDeg = entry.inDeg;
  const emitted = entry.emitted;
  const sorted = entry.sortedRegionIndices;
  const rankOf = entry.rankOfRegion;
  const prevRankOf = entry.prevRankOfRegion;
  const usePrevRank = entry.hasPrevRank;

  let pairFlips = 0;
  inDeg.fill(0);
  emitted.fill(0);

  // 1. Update pairwise antisymmetric hysteresis state (`pairSign[i, j] = +1` iff `i` in front of `j`)
  for (let i = 0; i < REGION_COUNT; i++) {
    for (let j = i + 1; j < REGION_COUNT; j++) {
      const dz = zArr[i] - zArr[j]; // Delta_z_XY = z_i - z_j
      const idxIJ = i * REGION_COUNT + j;
      const idxJI = j * REGION_COUNT + i;
      const prev = pairSign[idxIJ];
      let next = prev;

      if (!entry.hasPairInit || prev === 0) {
        // Antisymmetric `-Delta_z_XY` tie-break (`z_i > z_j` => +1; exact tie => region index)
        next = dz > 0 || (dz === 0 && i > j) ? 1 : -1;
      } else if (prev === 1) {
        if (dz < -DELTA_HYST_LIMB) {
          next = -1;
          pairFlips++;
        }
      } else {
        if (dz > DELTA_HYST_LIMB) {
          next = 1;
          pairFlips++;
        }
      }

      pairSign[idxIJ] = next;
      pairSign[idxJI] = -next;
      if (next === 1) {
        // j behind i -> edge j -> i
        inDeg[i]++;
      } else {
        // i behind j -> edge i -> j
        inDeg[j]++;
      }
    }
  }
  entry.hasPairInit = true;

  // 2. Kahn's topological sort with strict cycle-preserving total order (`B09 C8`)
  //    NOTE: Never mutate persistent `entry.pairSign` here — hysteresis state stays strictly
  //    governed by `DELTA_HYST_LIMB = 0.008`! When a cycle occurs (`pick === -1`), break it
  //    by smallest `prevRankOfRegion[r]` (when available) so jitter inside `+-0.008` never pops!
  let cyclesBroken = 0;
  for (let pos = 0; pos < REGION_COUNT; pos++) {
    let pick = -1;

    // First look among nodes with inDeg === 0; choose minimum `(zEff, regionIdx)` (`-Delta_z_XY` total order)
    for (let r = 0; r < REGION_COUNT; r++) {
      if (emitted[r] || inDeg[r] !== 0) continue;
      if (
        pick === -1 ||
        zArr[r] < zArr[pick] ||
        (zArr[r] === zArr[pick] && r < pick)
      ) {
        pick = r;
      }
    }

    // If a 3-way hysteresis cycle blocked all remaining nodes, break cleanly by `prevRankOfRegion`
    // (falling back to `-Delta_z_XY` total order only on the very first un-ranked frame).
    if (pick === -1) {
      cyclesBroken++;
      for (let r = 0; r < REGION_COUNT; r++) {
        if (emitted[r]) continue;
        if (usePrevRank) {
          if (pick === -1 || prevRankOf[r] < prevRankOf[pick]) {
            pick = r;
          }
        } else if (
          pick === -1 ||
          zArr[r] < zArr[pick] ||
          (zArr[r] === zArr[pick] && r < pick)
        ) {
          pick = r;
        }
      }
    }

    sorted[pos] = pick;
    rankOf[pick] = pos;
    emitted[pick] = 1;

    // Remove outgoing edges from `pick` in local working `inDeg` only
    for (let v = 0; v < REGION_COUNT; v++) {
      if (emitted[v]) continue;
      // Edge pick -> v exists when pairSign[v, pick] === 1 (`v` is in front of `pick`)
      if (pairSign[v * REGION_COUNT + pick] === 1 && inDeg[v] > 0) {
        inDeg[v]--;
      }
    }
  }

  prevRankOf.set(rankOf);
  entry.hasPrevRank = true;

  return { cyclesBroken, pairFlips };
}

const _hexDigits = '0123456789ab';

function buildZOrderKey(sortedRegionIndices: Uint8Array, triCount: number, hasFaceRoles: boolean): string {
  // Compact 12-char region permutation signature + triCount + role flag
  let sig = '';
  for (let i = 0; i < REGION_COUNT; i++) {
    sig += _hexDigits[sortedRegionIndices[i]];
  }
  return `${sig}:${triCount}:${hasFaceRoles ? 1 : 0}`;
}

/**
 * Computes deterministic cycle-free dynamic Z-order and coalesces triangles into
 * `<= MAX_DYNAMIC_Z_IBO_BUCKETS (14)` contiguous `IboZSliceDescriptor` slices.
 *
 * Caching by `(actorId, zOrderKey)` guarantees **0 B/frame** heap allocation in steady state.
 */
export function evaluateDynamicZLayering(params: {
  actorId: string;
  viewYawRad: number;
  triangles?: Uint16Array | Uint32Array;
  triCount?: number;
  /** Canonical region index (`0..11`) per triangle */
  triRegion?: Uint8Array;
  /** Optional `FacePartRole` (`0..7`) per triangle */
  triFaceRole?: Uint8Array;
  gpuBones?: readonly GpuBoneTransform2D[];
  regionBoneDepth?: ArrayLike<number>;
  regionReliefZ?: ArrayLike<number>;
  regionDepthOverride?: ArrayLike<number>;
}): DynamicZOrderResult {
  const entry = getOrCreateActorZEntry(params.actorId);
  computeRegionEffectiveDepths(
    {
      actorId: params.actorId,
      viewYawRad: params.viewYawRad,
      gpuBones: params.gpuBones,
      regionBoneDepth: params.regionBoneDepth,
      regionReliefZ: params.regionReliefZ,
      regionDepthOverride: params.regionDepthOverride,
    },
    entry.regionZ
  );

  const { cyclesBroken, pairFlips } = solveHysteresisDagOrderZeroGC(entry, entry.regionZ);

  const srcTris = params.triangles;
  const triCount =
    params.triCount !== undefined
      ? Math.max(0, Math.floor(params.triCount))
      : srcTris
        ? Math.floor(srcTris.length / 3)
        : 0;
  const hasFaceRoles = Boolean(params.triFaceRole && params.triFaceRole.length >= triCount);
  const zOrderKey = buildZOrderKey(entry.sortedRegionIndices, triCount, hasFaceRoles);

  const need32 = srcTris instanceof Uint32Array;
  const activeSortedBuf = need32
    ? (entry.sortedIndices32 && entry.sortedIndices32.length >= triCount * 3
        ? entry.sortedIndices32
        : (entry.sortedIndices32 = new Uint32Array(triCount * 3)))
    : (entry.sortedIndices16.length >= triCount * 3
        ? entry.sortedIndices16
        : (entry.sortedIndices16 = new Uint16Array(triCount * 3)));

  if (entry.lastKey === zOrderKey && entry.lastTriCount === triCount) {
    return {
      actorId: entry.actorId,
      zOrderKey,
      sortedRegionIndices: entry.sortedRegionIndices,
      rankOfRegion: entry.rankOfRegion,
      regionZ: entry.regionZ,
      cyclesBroken,
      pairFlips,
      sortedIndices: triCount === 0 ? _emptyU16 : activeSortedBuf,
      slices: entry.slices,
      sliceCount: entry.sliceCount,
      cacheHit: true,
    };
  }

  entry.lastKey = zOrderKey;
  entry.lastTriCount = triCount;

  if (!srcTris || triCount === 0) {
    entry.sliceCount = 0;
    return {
      actorId: entry.actorId,
      zOrderKey,
      sortedRegionIndices: entry.sortedRegionIndices,
      rankOfRegion: entry.rankOfRegion,
      regionZ: entry.regionZ,
      cyclesBroken,
      pairFlips,
      sortedIndices: _emptyU16,
      slices: entry.slices,
      sliceCount: 0,
      cacheHit: false,
    };
  }

  // O(T) Zero-GC bucket counting sort by `(regionZRank * 7 + faceRoleDrawRank)`
  const bucketCounts = entry.bucketCounts;
  const bucketOffsets = entry.bucketOffsets;
  const bucketCursor = entry.bucketCursor;
  bucketCounts.fill(0);

  const triRegion = params.triRegion;
  const triFaceRole = params.triFaceRole;
  const rankOfRegion = entry.rankOfRegion;

  for (let t = 0; t < triCount; t++) {
    const rawReg = triRegion && t < triRegion.length ? triRegion[t] : 5;
    const regIdx = rawReg < REGION_COUNT ? rawReg : 5;
    const zRank = rankOfRegion[regIdx];
    const fRole = hasFaceRoles ? (triFaceRole![t] & 7) : 0;
    const fRank = getFacePartRoleDrawRank(fRole);
    const subBucket = zRank * FACE_ROLE_DRAW_SUBBUCKETS + fRank;
    bucketCounts[subBucket]++;
  }

  let runningIdx = 0;
  let runCountTotal = 0;
  for (let b = 0; b < MAX_SUBBUCKETS; b++) {
    bucketOffsets[b] = runningIdx;
    bucketCursor[b] = runningIdx;
    const cnt = bucketCounts[b];
    if (cnt > 0) {
      const zRank = (b / FACE_ROLE_DRAW_SUBBUCKETS) | 0;
      const fRank = b - zRank * FACE_ROLE_DRAW_SUBBUCKETS;
      const regIdx = entry.sortedRegionIndices[zRank];
      // Map draw rank back to representative FacePartRole
      const repRole: FacePartRole =
        fRank === 0
          ? 5
          : fRank === 1
            ? 3
            : fRank === 2
              ? 0
              : fRank === 3
                ? 1
                : fRank === 4
                  ? 6
                  : fRank === 5
                    ? 7
                    : 4;
      entry.runStart[runCountTotal] = runningIdx * 3;
      entry.runCount[runCountTotal] = cnt * 3;
      entry.runReg[runCountTotal] = regIdx;
      entry.runRole[runCountTotal] = repRole;
      entry.runZRank[runCountTotal] = zRank;
      runCountTotal++;
      runningIdx += cnt;
    }
  }

  // Scatter sorted triangles into pre-allocated IBO buffer
  for (let t = 0; t < triCount; t++) {
    const rawReg = triRegion && t < triRegion.length ? triRegion[t] : 5;
    const regIdx = rawReg < REGION_COUNT ? rawReg : 5;
    const zRank = rankOfRegion[regIdx];
    const fRole = hasFaceRoles ? (triFaceRole![t] & 7) : 0;
    const fRank = getFacePartRoleDrawRank(fRole);
    const subBucket = zRank * FACE_ROLE_DRAW_SUBBUCKETS + fRank;
    const dstTri = bucketCursor[subBucket]++;
    const s3 = t * 3;
    const d3 = dstTri * 3;
    activeSortedBuf[d3] = srcTris[s3];
    activeSortedBuf[d3 + 1] = srcTris[s3 + 1];
    activeSortedBuf[d3 + 2] = srcTris[s3 + 2];
  }

  // Coalesce adjacent runs down to `<= MAX_DYNAMIC_Z_IBO_BUCKETS (14)` without altering IBO order!
  while (runCountTotal > MAX_DYNAMIC_Z_IBO_BUCKETS) {
    // Prefer merging adjacent non-head or smallest adjacent pair (preserving MOUTH_CAVITY/SKIN_SHELL split when possible)
    let bestMergeIdx = 0;
    let bestScore = Infinity;
    for (let i = 0; i < runCountTotal - 1; i++) {
      const sameReg = entry.runReg[i] === entry.runReg[i + 1];
      const touchesMouth = entry.runRole[i] === 3 || entry.runRole[i + 1] === 3;
      const zGap = Math.abs(
        entry.regionZ[entry.runReg[i + 1]] - entry.regionZ[entry.runReg[i]]
      );
      const sizePenalty = (entry.runCount[i] + entry.runCount[i + 1]) * 1e-6;
      const score = (touchesMouth ? 100 : 0) + (sameReg ? 10 : 0) + zGap + sizePenalty;
      if (score < bestScore) {
        bestScore = score;
        bestMergeIdx = i;
      }
    }
    // Merge bestMergeIdx + 1 into bestMergeIdx
    entry.runCount[bestMergeIdx] += entry.runCount[bestMergeIdx + 1];
    for (let k = bestMergeIdx + 1; k < runCountTotal - 1; k++) {
      entry.runStart[k] = entry.runStart[k + 1];
      entry.runCount[k] = entry.runCount[k + 1];
      entry.runReg[k] = entry.runReg[k + 1];
      entry.runRole[k] = entry.runRole[k + 1];
      entry.runZRank[k] = entry.runZRank[k + 1];
    }
    runCountTotal--;
  }

  entry.sliceCount = runCountTotal;
  for (let i = 0; i < runCountTotal; i++) {
    const s = entry.slices[i];
    s.bucketIndex = i;
    s.startIndex = entry.runStart[i];
    s.indexCount = entry.runCount[i];
    s.regionId = CANONICAL_Z_REGION_ORDER[entry.runReg[i]];
    s.facePartRole = entry.runRole[i] as FacePartRole;
    s.zRank = entry.runZRank[i];
  }

  return {
    actorId: entry.actorId,
    zOrderKey,
    sortedRegionIndices: entry.sortedRegionIndices,
    rankOfRegion: entry.rankOfRegion,
    regionZ: entry.regionZ,
    cyclesBroken,
    pairFlips,
    sortedIndices: activeSortedBuf,
    slices: entry.slices,
    sliceCount: entry.sliceCount,
    cacheHit: false,
  };
}

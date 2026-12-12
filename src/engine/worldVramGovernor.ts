import type { WorldSetId } from '../types/film';
import type { DeviceTier } from './deviceTierEngine';

/**
 * Pure, cycle-free LEAF engine module for deterministic World VRAM governance.
 * Zero DOM/WebGL globals required so it runs deterministically in Node/Vitest and browsers.
 */

export type WorldResolutionScale = 1.0 | 0.75 | 0.5 | 0.35;
export type WorldMemoryPressureLevel = 'moderate' | 'critical';
export type WorldVramSetId = WorldSetId | (string & {});

const MIB = 1024 * 1024;

export const WORLD_VRAM_BUDGET_BYTES: Readonly<Record<DeviceTier, number>> = Object.freeze({
  0: 32 * MIB,
  1: 64 * MIB,
  2: 128 * MIB,
});

export const WORLD_DEFAULT_RESOLUTION_SCALE: Readonly<Record<DeviceTier, WorldResolutionScale>> =
  Object.freeze({
    0: 0.5,
    1: 0.75,
    2: 1.0,
  });

const RESOLUTION_SCALE_LADDER: readonly WorldResolutionScale[] = Object.freeze([
  1.0, 0.75, 0.5, 0.35,
]);

export function getWorldVramBudgetBytes(tier: DeviceTier): number {
  return WORLD_VRAM_BUDGET_BYTES[tier] ?? WORLD_VRAM_BUDGET_BYTES[1];
}

export function getDefaultWorldResolutionScale(tier: DeviceTier): number {
  return WORLD_DEFAULT_RESOLUTION_SCALE[tier] ?? WORLD_DEFAULT_RESOLUTION_SCALE[1];
}

export interface WorldVramAllocationEntry {
  key: string;
  setId: WorldVramSetId;
  planeId: string;
  width: number;
  height: number;
  bytesPerPixel: number;
  bytes: number;
  pinned: boolean;
  lastUsedTick: number;
  epoch: number;
  onDispose?: () => void;
}

export type WorldVramAllocationInput = Omit<
  WorldVramAllocationEntry,
  'bytes' | 'lastUsedTick' | 'epoch'
> & {
  bytes?: number;
};

export interface WorldVramAllocationResult {
  accepted: boolean;
  evictedKeys: string[];
  usedBytes: number;
  budgetBytes: number;
  resolutionScale: number;
}

export interface WorldMemoryPressureResult {
  evictedKeys: string[];
  freedBytes: number;
  resolutionScale: number;
}

export interface WorldVramGovernorSnapshot {
  tier: DeviceTier;
  budgetBytes: number;
  usedBytes: number;
  utilization: number;
  activeEntryCount: number;
  pinnedSetIds: string[];
  evictionCount: number;
  resolutionScale: number;
  epoch: number;
}

function computeEntryBytes(
  width: number,
  height: number,
  bytesPerPixel: number,
  explicitBytes?: number
): number {
  if (typeof explicitBytes === 'number' && Number.isFinite(explicitBytes)) {
    return Math.max(0, Math.round(explicitBytes));
  }
  const computed = width * height * bytesPerPixel;
  if (!Number.isFinite(computed) || computed <= 0) {
    return 0;
  }
  return Math.max(0, Math.round(computed));
}

function stepDownResolutionScale(current: number): WorldResolutionScale {
  for (let i = 0; i < RESOLUTION_SCALE_LADDER.length; i += 1) {
    if (current > RESOLUTION_SCALE_LADDER[i]) {
      return RESOLUTION_SCALE_LADDER[i];
    }
  }
  return 0.35;
}

function invokeDisposeSafe(onDispose?: () => void): void {
  if (typeof onDispose !== 'function') return;
  try {
    onDispose();
  } catch {
    // Isolate disposer errors so VRAM accounting invariants remain intact.
  }
}

export class WorldVramGovernor {
  private readonly initialTier: DeviceTier;
  private tier: DeviceTier;
  private budgetBytes: number;
  private usedBytes = 0;
  private resolutionScale: WorldResolutionScale;
  private epoch = 0;
  private tick = 0;
  private evictionCount = 0;
  private readonly entries = new Map<string, WorldVramAllocationEntry>();
  private readonly pinnedSetIds = new Set<string>();

  constructor(initialTier: DeviceTier = 2) {
    this.initialTier = initialTier;
    this.tier = initialTier;
    this.budgetBytes = getWorldVramBudgetBytes(initialTier);
    this.resolutionScale =
      WORLD_DEFAULT_RESOLUTION_SCALE[initialTier] ?? WORLD_DEFAULT_RESOLUTION_SCALE[1];
  }

  private isPinned(entry: WorldVramAllocationEntry): boolean {
    return entry.pinned || this.pinnedSetIds.has(entry.setId);
  }

  private evictUnpinnedUntil(
    targetMaxBytes: number,
    excludeKey?: string
  ): { evictedKeys: string[]; freedBytes: number } {
    const evictedKeys: string[] = [];
    let freedBytes = 0;

    if (this.usedBytes <= targetMaxBytes) {
      return { evictedKeys, freedBytes };
    }

    // Map insertion order tracks LRU recency because every touch deletes & re-inserts.
    const candidates: WorldVramAllocationEntry[] = [];
    for (const entry of this.entries.values()) {
      if (excludeKey !== undefined && entry.key === excludeKey) continue;
      if (this.isPinned(entry)) continue;
      candidates.push(entry);
    }
    candidates.sort((a, b) => a.lastUsedTick - b.lastUsedTick);

    for (const candidate of candidates) {
      if (this.usedBytes <= targetMaxBytes) break;
      if (!this.entries.delete(candidate.key)) continue;
      this.usedBytes = Math.max(0, this.usedBytes - candidate.bytes);
      freedBytes += candidate.bytes;
      this.evictionCount += 1;
      evictedKeys.push(candidate.key);
      invokeDisposeSafe(candidate.onDispose);
    }

    return { evictedKeys, freedBytes };
  }

  setTier(tier: DeviceTier): void {
    if (tier === this.tier) {
      return;
    }
    this.tier = tier;
    this.budgetBytes = getWorldVramBudgetBytes(tier);
    this.resolutionScale = WORLD_DEFAULT_RESOLUTION_SCALE[tier] ?? WORLD_DEFAULT_RESOLUTION_SCALE[1];
    if (this.usedBytes > this.budgetBytes) {
      this.evictUnpinnedUntil(this.budgetBytes);
    }
  }

  allocateOrTouch(entry: WorldVramAllocationInput): WorldVramAllocationResult {
    const bytes = computeEntryBytes(entry.width, entry.height, entry.bytesPerPixel, entry.bytes);
    const existing = this.entries.get(entry.key);
    const delta = existing ? bytes - existing.bytes : bytes;

    let evictedKeys: string[] = [];
    const projectedBytes = this.usedBytes + delta;
    if (delta > 0 && projectedBytes > this.budgetBytes) {
      let evictableBytes = 0;
      for (const [k, e] of this.entries) {
        if (k !== entry.key && !e.pinned && !this.pinnedSetIds.has(e.setId)) {
          evictableBytes += e.bytes;
        }
      }
      if (projectedBytes - evictableBytes > this.budgetBytes) {
        return {
          accepted: false,
          evictedKeys: [],
          usedBytes: this.usedBytes,
          budgetBytes: this.budgetBytes,
          resolutionScale: this.resolutionScale,
        };
      }
      const targetMaxBytes = Math.max(0, this.budgetBytes - delta);
      const eviction = this.evictUnpinnedUntil(targetMaxBytes, entry.key);
      evictedKeys = eviction.evictedKeys;
    }

    const fitsBudget = this.usedBytes + delta <= this.budgetBytes;
    const isNonIncreasingTouch = existing !== undefined && delta <= 0;

    if (!fitsBudget && !isNonIncreasingTouch) {
      return {
        accepted: false,
        evictedKeys,
        usedBytes: this.usedBytes,
        budgetBytes: this.budgetBytes,
        resolutionScale: this.resolutionScale,
      };
    }

    this.tick += 1;
    const nextEntry: WorldVramAllocationEntry = {
      key: entry.key,
      setId: entry.setId,
      planeId: entry.planeId,
      width: entry.width,
      height: entry.height,
      bytesPerPixel: entry.bytesPerPixel,
      bytes,
      pinned: Boolean(entry.pinned),
      lastUsedTick: this.tick,
      epoch: this.epoch,
      onDispose: entry.onDispose,
    };

    if (existing) {
      this.entries.delete(entry.key);
      this.usedBytes = Math.max(0, this.usedBytes - existing.bytes + bytes);
    } else {
      this.usedBytes = Math.max(0, this.usedBytes + bytes);
    }
    this.entries.set(entry.key, nextEntry);

    return {
      accepted: true,
      evictedKeys,
      usedBytes: this.usedBytes,
      budgetBytes: this.budgetBytes,
      resolutionScale: this.resolutionScale,
    };
  }

  pinSet(setId: string): void {
    if (!setId) return;
    this.pinnedSetIds.add(setId);
  }

  unpinSet(setId: string): void {
    this.pinnedSetIds.delete(setId);
  }

  release(key: string): boolean {
    const existing = this.entries.get(key);
    if (!existing) return false;
    this.entries.delete(key);
    this.usedBytes = Math.max(0, this.usedBytes - existing.bytes);
    invokeDisposeSafe(existing.onDispose);
    return true;
  }

  releaseSet(setId: string): number {
    const toRelease: WorldVramAllocationEntry[] = [];
    for (const entry of this.entries.values()) {
      if (entry.setId === setId) {
        toRelease.push(entry);
      }
    }
    for (const entry of toRelease) {
      if (!this.entries.delete(entry.key)) continue;
      this.usedBytes = Math.max(0, this.usedBytes - entry.bytes);
      invokeDisposeSafe(entry.onDispose);
    }
    return toRelease.length;
  }

  onMemoryPressure(level: WorldMemoryPressureLevel): WorldMemoryPressureResult {
    if (level === 'critical') {
      const evictedKeys: string[] = [];
      let freedBytes = 0;

      const candidates: WorldVramAllocationEntry[] = [];
      for (const entry of this.entries.values()) {
        if (!this.isPinned(entry)) {
          candidates.push(entry);
        }
      }
      candidates.sort((a, b) => a.lastUsedTick - b.lastUsedTick);

      for (const candidate of candidates) {
        if (!this.entries.delete(candidate.key)) continue;
        this.usedBytes = Math.max(0, this.usedBytes - candidate.bytes);
        freedBytes += candidate.bytes;
        this.evictionCount += 1;
        evictedKeys.push(candidate.key);
        invokeDisposeSafe(candidate.onDispose);
      }

      this.resolutionScale = (
        this.resolutionScale < 0.5 ? this.resolutionScale : 0.5
      ) as WorldResolutionScale;
      return {
        evictedKeys,
        freedBytes,
        resolutionScale: this.resolutionScale,
      };
    }

    // 'moderate': trim to 70% budget and step down resolutionScale
    const targetBytes = Math.floor(this.budgetBytes * 0.7);
    const { evictedKeys, freedBytes } = this.evictUnpinnedUntil(targetBytes);
    this.resolutionScale = stepDownResolutionScale(this.resolutionScale);

    return {
      evictedKeys,
      freedBytes,
      resolutionScale: this.resolutionScale,
    };
  }

  syncContextEpoch(epoch: number): number {
    if (epoch === this.epoch) {
      return 0;
    }

    this.epoch = epoch;
    const stale: WorldVramAllocationEntry[] = [];
    for (const entry of this.entries.values()) {
      if (entry.epoch !== epoch) {
        stale.push(entry);
      }
    }

    for (const entry of stale) {
      this.entries.delete(entry.key);
    }
    this.usedBytes = 0;

    for (const entry of stale) {
      invokeDisposeSafe(entry.onDispose);
    }

    return stale.length;
  }

  computeSafeResolutionScale(requestedBytesAtFullScale: number): WorldResolutionScale {
    if (!Number.isFinite(requestedBytesAtFullScale) || requestedBytesAtFullScale <= 0) {
      return 1.0;
    }
    const remainingBytes = Math.max(0, this.budgetBytes - this.usedBytes);
    for (const scale of RESOLUTION_SCALE_LADDER) {
      if (requestedBytesAtFullScale * scale * scale <= remainingBytes) {
        return scale;
      }
    }
    return 0.35;
  }

  getSnapshot(): WorldVramGovernorSnapshot {
    return {
      tier: this.tier,
      budgetBytes: this.budgetBytes,
      usedBytes: this.usedBytes,
      utilization: this.budgetBytes > 0 ? this.usedBytes / this.budgetBytes : 0,
      activeEntryCount: this.entries.size,
      pinnedSetIds: Array.from(this.pinnedSetIds),
      evictionCount: this.evictionCount,
      resolutionScale: this.resolutionScale,
      epoch: this.epoch,
    };
  }

  resetForTests(): void {
    this.entries.clear();
    this.pinnedSetIds.clear();
    this.tier = this.initialTier;
    this.budgetBytes = getWorldVramBudgetBytes(this.initialTier);
    this.usedBytes = 0;
    this.resolutionScale =
      WORLD_DEFAULT_RESOLUTION_SCALE[this.initialTier] ?? WORLD_DEFAULT_RESOLUTION_SCALE[1];
    this.epoch = 0;
    this.tick = 0;
    this.evictionCount = 0;
  }
}

export function createWorldVramGovernor(initialTier: DeviceTier = 2): WorldVramGovernor {
  return new WorldVramGovernor(initialTier);
}

let sharedGovernor: WorldVramGovernor | null = null;

export function getSharedWorldVramGovernor(): WorldVramGovernor {
  if (!sharedGovernor) {
    sharedGovernor = createWorldVramGovernor(2);
  }
  return sharedGovernor;
}

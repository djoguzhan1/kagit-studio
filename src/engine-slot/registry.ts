// =========================================================================
// src/engine-slot/registry.ts — Single plug-in point for STRATA 2.5D
// Defaults to `UnconnectedStrataEngineSlot` until a real engine connects.
// =========================================================================

import type { StrataEngineAdapter } from './contract';
import { unconnectedStrataEngineSlot } from './unconnectedAdapter';

export type StrataEngineSlotListener = (adapter: StrataEngineAdapter) => void;

let activeAdapter: StrataEngineAdapter = unconnectedStrataEngineSlot;
const slotListeners = new Set<StrataEngineSlotListener>();

function notifyStrataEngineSlotListeners(adapter: StrataEngineAdapter): void {
  for (const listener of Array.from(slotListeners)) {
    try {
      listener(adapter);
    } catch {
      // Subscriber failures must never block slot switching or sibling listeners.
    }
  }
}

export function subscribeStrataEngineSlot(listener: StrataEngineSlotListener): () => void {
  slotListeners.add(listener);
  return () => {
    slotListeners.delete(listener);
  };
}

export function getStrataEngineSlot(): StrataEngineAdapter {
  return activeAdapter;
}

export function registerStrataEngineSlot(adapter: StrataEngineAdapter): StrataEngineAdapter {
  if (
    !adapter ||
    typeof adapter.engineId !== 'string' ||
    !adapter.engineId.trim() ||
    typeof adapter.version !== 'string' ||
    typeof adapter.getCapabilities !== 'function' ||
    typeof adapter.getHealth !== 'function' ||
    typeof adapter.runGate0Intake !== 'function' ||
    typeof adapter.runGate1ModelSheet !== 'function' ||
    typeof adapter.runGate2RigBuild !== 'function' ||
    typeof adapter.mountLivePlayer !== 'function' ||
    typeof adapter.renderGate3Export !== 'function'
  ) {
    throw new TypeError('Invalid STRATA 2.5D engine slot adapter.');
  }
  activeAdapter = adapter;
  notifyStrataEngineSlotListeners(activeAdapter);
  return activeAdapter;
}

export function resetStrataEngineSlot(): StrataEngineAdapter {
  activeAdapter = unconnectedStrataEngineSlot;
  notifyStrataEngineSlotListeners(activeAdapter);
  return activeAdapter;
}

export function isStrataEngineConnected(): boolean {
  return activeAdapter.getCapabilities().connectionState !== 'disconnected';
}

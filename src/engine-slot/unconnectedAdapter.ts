// =========================================================================
// src/engine-slot/unconnectedAdapter.ts — Fail-closed empty STRATA 2.5D slot
// Zero fake output, zero mocks, zero timers, zero silent fallbacks.
// =========================================================================

import { StrataEngineNotConnectedError, type StrataEngineAdapter } from './contract';
import type {
  StrataEngineCapabilities,
  StrataEngineHealth,
  StrataGate0Input,
  StrataGate0Output,
  StrataGate1Input,
  StrataGate1Output,
  StrataGate2Input,
  StrataGate2Output,
  StrataGate3ExportOutput,
  StrataGate3ExportRequest,
  StrataLivePlayerHandle,
  StrataLivePlayerOptions,
  StrataRunOptions,
} from './types';

export const UNCONNECTED_STRATA_ENGINE_ID = 'strata-2.5d-unconnected' as const;
export const UNCONNECTED_STRATA_ENGINE_VERSION = '0.0.0-slot' as const;

const DISCONNECTED_CAPABILITIES: StrataEngineCapabilities = Object.freeze({
  connectionState: 'disconnected',
  supportsGate0: false,
  supportsGate1: false,
  supportsGate2: false,
  supportsGate3: false,
  supportsXRayView: false,
  supportedExports: Object.freeze([]),
});

export class UnconnectedStrataEngineSlot implements StrataEngineAdapter {
  readonly engineId = UNCONNECTED_STRATA_ENGINE_ID;
  readonly version = UNCONNECTED_STRATA_ENGINE_VERSION;
  readonly status = 'disconnected' as const;

  getCapabilities(): StrataEngineCapabilities {
    return DISCONNECTED_CAPABILITIES;
  }

  async getHealth(_signal?: AbortSignal): Promise<StrataEngineHealth> {
    return {
      engineId: this.engineId,
      version: this.version,
      connectionState: 'disconnected',
      checkedAt: new Date().toISOString(),
    };
  }

  async runGate0Intake(
    _input: StrataGate0Input,
    _opts?: StrataRunOptions
  ): Promise<StrataGate0Output> {
    throw new StrataEngineNotConnectedError('gate0');
  }

  async runGate1ModelSheet(
    _input: StrataGate1Input,
    _opts?: StrataRunOptions
  ): Promise<StrataGate1Output> {
    throw new StrataEngineNotConnectedError('gate1');
  }

  async runGate2RigBuild(
    _input: StrataGate2Input,
    _opts?: StrataRunOptions
  ): Promise<StrataGate2Output> {
    throw new StrataEngineNotConnectedError('gate2');
  }

  mountLivePlayer(
    _container: HTMLElement,
    _rig: StrataGate2Output,
    _opts?: StrataLivePlayerOptions
  ): StrataLivePlayerHandle {
    throw new StrataEngineNotConnectedError('gate3');
  }

  async renderGate3Export(
    _request: StrataGate3ExportRequest,
    _opts?: StrataRunOptions
  ): Promise<StrataGate3ExportOutput> {
    throw new StrataEngineNotConnectedError('gate3');
  }
}

export const unconnectedStrataEngineSlot = new UnconnectedStrataEngineSlot();

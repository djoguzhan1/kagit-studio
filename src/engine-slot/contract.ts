// =========================================================================
// src/engine-slot/contract.ts — Canonical STRATA 2.5D error classes & adapter contract
// =========================================================================

import type {
  StrataEngineCapabilities,
  StrataEngineHealth,
  StrataErrorCode,
  StrataGate0Input,
  StrataGate0Output,
  StrataGate1Input,
  StrataGate1Output,
  StrataGate2Input,
  StrataGate2Output,
  StrataGate3ExportOutput,
  StrataGate3ExportRequest,
  StrataGateId,
  StrataLivePlayerHandle,
  StrataLivePlayerOptions,
  StrataRunOptions,
} from './types';

export class StrataEngineError extends Error {
  readonly code: StrataErrorCode;
  readonly gate?: StrataGateId;
  readonly retryable: boolean;

  constructor(
    code: StrataErrorCode,
    message: string,
    options?: { gate?: StrataGateId; retryable?: boolean }
  ) {
    super(message);
    this.name = 'StrataEngineError';
    this.code = code;
    this.gate = options?.gate;
    this.retryable = options?.retryable ?? false;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export class StrataEngineNotConnectedError extends StrataEngineError {
  override readonly code: 'ENGINE_NOT_CONNECTED' = 'ENGINE_NOT_CONNECTED';

  constructor(
    gate?: StrataGateId,
    message = 'STRATA 2.5D engine is not connected yet.'
  ) {
    super('ENGINE_NOT_CONNECTED', message, { gate, retryable: false });
    this.name = 'StrataEngineNotConnectedError';
  }
}

export interface StrataEngineAdapter {
  readonly engineId: string;
  readonly version: string;
  getCapabilities(): StrataEngineCapabilities;
  getHealth(signal?: AbortSignal): Promise<StrataEngineHealth>;
  runGate0Intake(input: StrataGate0Input, opts?: StrataRunOptions): Promise<StrataGate0Output>;
  runGate1ModelSheet(input: StrataGate1Input, opts?: StrataRunOptions): Promise<StrataGate1Output>;
  runGate2RigBuild(input: StrataGate2Input, opts?: StrataRunOptions): Promise<StrataGate2Output>;
  mountLivePlayer(
    container: HTMLElement,
    rig: StrataGate2Output,
    opts?: StrataLivePlayerOptions
  ): StrataLivePlayerHandle;
  renderGate3Export(
    request: StrataGate3ExportRequest,
    opts?: StrataRunOptions
  ): Promise<StrataGate3ExportOutput>;
}

/** Alias retained for callers referencing the slot-adapter naming convention. */
export type StrataEngineSlotAdapter = StrataEngineAdapter;

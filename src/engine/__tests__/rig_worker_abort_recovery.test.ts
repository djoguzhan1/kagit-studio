import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  analyzeAutoRigAsync,
  buildHumanoidMeshAsync,
  cancelRigChannel,
  isAbortOrNavigationalFailure,
  terminateRigWorkerNow,
} from '../rigWorkerClient';
import { defaultDrawingAnatomy, type DrawingAnatomy } from '../cartoonMotionEngine';

function defaultAnatomy(): DrawingAnatomy {
  return defaultDrawingAnatomy();
}

describe('Milestone 2: RigWorker Abort Recovery & Navigational Resilience', () => {
  const origWindow = (globalThis as Record<string, unknown>).window;
  const origWorker = (globalThis as Record<string, unknown>).Worker;
  const origDocument = (globalThis as Record<string, unknown>).document;

  beforeEach(() => {
    terminateRigWorkerNow();
  });

  afterEach(() => {
    terminateRigWorkerNow();
    if (origWindow !== undefined) {
      Object.defineProperty(globalThis, 'window', { value: origWindow, configurable: true, writable: true });
    } else {
      delete (globalThis as Record<string, unknown>).window;
    }
    if (origWorker !== undefined) {
      Object.defineProperty(globalThis, 'Worker', { value: origWorker, configurable: true, writable: true });
    } else {
      delete (globalThis as Record<string, unknown>).Worker;
    }
    if (origDocument !== undefined) {
      Object.defineProperty(globalThis, 'document', { value: origDocument, configurable: true, writable: true });
    } else {
      delete (globalThis as Record<string, unknown>).document;
    }
  });

  it('1. correctly classifies net::ERR_ABORTED, status: 0, navigation, and AbortErrors via isAbortOrNavigationalFailure', () => {
    // Strings
    expect(isAbortOrNavigationalFailure('net::ERR_ABORTED')).toBe(true);
    expect(isAbortOrNavigationalFailure('Failed to load resource: net::ERR_ABORTED')).toBe(true);
    expect(isAbortOrNavigationalFailure('script error status: 0')).toBe(true);
    expect(isAbortOrNavigationalFailure('HTTP status 0 received on chunk')).toBe(true);
    expect(isAbortOrNavigationalFailure('Navigation was interrupted by user')).toBe(true);
    expect(isAbortOrNavigationalFailure('Tab navigating away')).toBe(true);
    expect(isAbortOrNavigationalFailure('RigWorker request superseded or cancelled')).toBe(true);
    expect(isAbortOrNavigationalFailure('Worker terminated')).toBe(true);

    // Objects & Error instances
    const abortErr = new Error('The operation was aborted');
    abortErr.name = 'AbortError';
    expect(isAbortOrNavigationalFailure(abortErr)).toBe(true);

    const status0Obj = { status: 0, message: 'network connection terminated' };
    expect(isAbortOrNavigationalFailure(status0Obj)).toBe(true);

    const status0Err = new Error('Failed to fetch worker');
    (status0Err as unknown as { status: number }).status = 0;
    expect(isAbortOrNavigationalFailure(status0Err)).toBe(true);

    // Normal genuine worker errors must return false
    expect(isAbortOrNavigationalFailure('Uncaught TypeError: Cannot read property x of undefined')).toBe(false);
    expect(isAbortOrNavigationalFailure('RigWorker runtime error')).toBe(false);
    expect(isAbortOrNavigationalFailure(new Error('Out of memory'))).toBe(false);
    expect(isAbortOrNavigationalFailure(null)).toBe(false);
    expect(isAbortOrNavigationalFailure(undefined)).toBe(false);
  });

  it('2. repeated net::ERR_ABORTED / status: 0 errors do NOT trigger _workerUnsupported lockout', async () => {
    let spawnCount = 0;

    class AbortWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;

      constructor() {
        spawnCount++;
      }

      postMessage() {
        // Simulates browser terminating worker script fetch with ERR_ABORTED
        queueMicrotask(() => {
          if (this.onerror) {
            const errEvent = new Event('error') as ErrorEvent;
            Object.defineProperty(errEvent, 'message', { value: 'net::ERR_ABORTED (status: 0)' });
            this.onerror(errEvent);
          }
        });
      }

      terminate() {}
    }

    Object.defineProperty(globalThis, 'window', { value: globalThis, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'Worker', { value: AbortWorkerMock, configurable: true, writable: true });

    const dummyRgba = new Uint8ClampedArray(64 * 64 * 4).fill(255);
    const anat = defaultAnatomy();

    // Fire 5 consecutive aborted worker jobs (> MAX_CONSECUTIVE_FAILURES = 3)
    for (let i = 0; i < 5; i++) {
      const p = buildHumanoidMeshAsync(dummyRgba, 64, 64, anat, undefined);
      // Under ERR_ABORTED, it settles as AbortError and must not increment consecutive failure counter
      await expect(p).rejects.toThrow();
    }

    terminateRigWorkerNow();

    // Now verify that the worker is NOT marked permanently unsupported:
    class SuccessWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;

      constructor() {
        spawnCount++;
      }

      postMessage(data: { id: number }) {
        queueMicrotask(() => {
          this.onmessage?.({
            data: {
              id: data.id,
              ok: true,
              mesh: {
                id: 'mesh_ok',
                creatureClass: 'humanoid',
                vertices: new Float32Array(32),
                indices: new Uint16Array(12),
                bounds: { minX: 0, minY: 0, maxX: 64, maxY: 64 },
                bones: [],
                totalVertices: 4,
                totalTriangles: 2,
              },
              elapsedMs: 1.0,
            },
          } as MessageEvent);
        });
      }

      terminate() {}
    }

    Object.defineProperty(globalThis, 'Worker', { value: SuccessWorkerMock, configurable: true, writable: true });

    // Calling buildHumanoidMeshAsync on worker must successfully spawn and return the mesh
    const result = await buildHumanoidMeshAsync(dummyRgba, 64, 64, anat);
    expect(result).not.toBeNull();
    expect(result?.creatureClass).toBe('humanoid');
  });

  it('3. active requests rejected via AbortSignal / cancelRigChannel do NOT increase failure count and preserve worker availability', async () => {
    let workerCreated = 0;

    class ResponsiveWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;

      constructor() {
        workerCreated++;
      }

      postMessage(data: { id: number }) {
        queueMicrotask(() => {
          this.onmessage?.({
            data: {
              id: data.id,
              ok: true,
              autoRigReport: {
                quality: { overallScore: 95 },
                creatureClass: 'humanoid',
              },
              elapsedMs: 0.5,
            },
          } as MessageEvent);
        });
      }

      terminate() {}
    }

    Object.defineProperty(globalThis, 'window', { value: globalThis, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'Worker', { value: ResponsiveWorkerMock, configurable: true, writable: true });

    const dummyRgba = new Uint8ClampedArray(64 * 64 * 4).fill(255);
    const anat = defaultAnatomy();

    // 4 aborted signals in sequence
    for (let i = 0; i < 4; i++) {
      const ac = new AbortController();
      ac.abort(); // already aborted signal
      const jobPromise = buildHumanoidMeshAsync(dummyRgba, 64, 64, anat, undefined, { signal: ac.signal });
      await expect(jobPromise).rejects.toThrow();
    }

    // 4 channel cancellations in sequence
    for (let i = 0; i < 4; i++) {
      const ch = `test-ch-${i}`;
      const job = buildHumanoidMeshAsync(dummyRgba, 64, 64, anat, undefined, { channelKey: ch });
      cancelRigChannel(ch);
      await expect(job).rejects.toThrow();
    }

    // Worker must still be fully responsive and healthy
    const report = await analyzeAutoRigAsync(dummyRgba, 64, 64);
    expect(report).not.toBeNull();
    expect(report?.quality?.overallScore).toBe(95);
  });

  it('4. tab switching (visibilityState = hidden) during worker crash does not mark worker unsupported', async () => {
    class HiddenCrashWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;

      postMessage() {
        queueMicrotask(() => {
          this.onerror?.(new Event('error') as ErrorEvent);
        });
      }

      terminate() {}
    }

    const mockDoc = {
      visibilityState: 'hidden',
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    };

    Object.defineProperty(globalThis, 'window', { value: globalThis, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'document', { value: mockDoc, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'Worker', { value: HiddenCrashWorkerMock, configurable: true, writable: true });

    const dummyRgba = new Uint8ClampedArray(64 * 64 * 4).fill(255);
    const anat = defaultAnatomy();

    // 4 crashes while tab is hidden (e.g. background throttling)
    for (let i = 0; i < 4; i++) {
      await expect(buildHumanoidMeshAsync(dummyRgba, 64, 64, anat, undefined)).rejects.toThrow();
    }

    // Clean up worker instance so next spawn creates NormalWorkerMock
    terminateRigWorkerNow();

    // Now tab returns to visible
    mockDoc.visibilityState = 'visible';

    class NormalWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;

      postMessage(data: { id: number }) {
        queueMicrotask(() => {
          this.onmessage?.({
            data: {
              id: data.id,
              ok: true,
              autoRigReport: { quality: { overallScore: 90 } },
              elapsedMs: 0.5,
            },
          } as MessageEvent);
        });
      }

      terminate() {}
    }

    Object.defineProperty(globalThis, 'Worker', { value: NormalWorkerMock, configurable: true, writable: true });

    const autoRigRes = await analyzeAutoRigAsync(dummyRgba, 64, 64);
    expect(autoRigRes).not.toBeNull();
    expect(autoRigRes?.quality?.overallScore).toBe(90);
  });

  it('5. terminateRigWorkerNow safely rejects in-flight jobs as AbortError and resets cleanly', async () => {
    class HangingWorkerMock {
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: ErrorEvent) => void) | null = null;
      onmessageerror: (() => void) | null = null;
      postMessage() {}
      terminate() {}
    }

    Object.defineProperty(globalThis, 'window', { value: globalThis, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'Worker', { value: HangingWorkerMock, configurable: true, writable: true });

    const dummyRgba = new Uint8ClampedArray(64 * 64 * 4).fill(255);
    const anat = defaultAnatomy();

    const jobPromise = buildHumanoidMeshAsync(dummyRgba, 64, 64, anat);

    // Force terminate
    terminateRigWorkerNow();

    // Active in-flight job must be rejected with AbortError
    await expect(jobPromise).rejects.toThrow();
  });
});

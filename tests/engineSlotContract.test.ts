import { afterEach, describe, expect, it } from 'vitest';
import {
  getStrataEngineSlot,
  isStrataEngineConnected,
  registerStrataEngineSlot,
  resetStrataEngineSlot,
  subscribeStrataEngineSlot,
  StrataEngineError,
  StrataEngineNotConnectedError,
  unconnectedStrataEngineSlot,
  UnconnectedStrataEngineSlot,
  type StrataEngineAdapter,
  type StrataGate0Input,
  type StrataGate0Output,
  type StrataGate1Input,
  type StrataGate1Output,
  type StrataGate2Input,
  type StrataGate2Output,
  type StrataGate3ExportRequest,
  type StrataRequiredLayerKind,
  type StrataRigLayerRef,
  type StrataXRayVolumeCageDescriptor,
} from '../src/engine-slot';
import { useStudioStore } from '../src/store/useStudioStore';

function makeGate0Input(): StrataGate0Input {
  return {
    actorId: 'act_contract_1',
    sourceBlobKey: 'blob_src_1',
    sourceBlob: new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: 'image/png' }),
    sourceKind: 'digital-file',
    width: 640,
    height: 800,
  };
}

function makeGate0Output(): StrataGate0Output {
  return {
    gate: 'gate0',
    actorId: 'act_contract_1',
    cleanedFrontBlobKey: 'blob_clean_1',
    width: 640,
    height: 800,
    identity: {
      colorStyle: 'monochrome-ink',
      hairLength: 'short',
      earStyle: 'human',
      isFullBodyFront: true,
      heldProps: [{ id: 'prop_cane', label: 'Baston', hand: 'right' }],
    },
    completedAt: '2026-12-26T15:00:00.000Z',
  };
}

function makeGate1Input(gate0: StrataGate0Output): StrataGate1Input {
  return {
    actorId: gate0.actorId,
    gate0,
    preserveOriginalFrontPixels: true,
    preserveLineWeightAndTexture: true,
  };
}

function makeGate1Output(): StrataGate1Output {
  return {
    gate: 'gate1',
    actorId: 'act_contract_1',
    frontViewAiTouchPercent: 0,
    lineWeightAndTexturePreserved: true,
    views: {
      front: 'blob_v_front',
      threeQuarterLeft: 'blob_v_34l',
      threeQuarterRight: 'blob_v_34r',
      profile90: 'blob_v_90',
      back180: 'blob_v_180',
    },
    expressions: {
      blink: 'blob_e_blink',
      talk: 'blob_e_talk',
      mouthO: 'blob_e_o',
      mouthClosed: 'blob_e_closed',
    },
    completedAt: '2026-12-26T15:01:00.000Z',
  };
}

function makeGate2Output(withHeldProp: boolean): StrataGate2Output {
  const requiredKinds: StrataRequiredLayerKind[] = [
    'backHair',
    'leftLeg',
    'rightLeg',
    'torso',
    'leftArm',
    'rightArm',
    'head',
  ];
  const layers: StrataRigLayerRef[] = requiredKinds.map((id, idx) => ({
    id,
    required: true,
    zOrder: idx,
    pngBlobKey: `blob_layer_${id}`,
    ...(id === 'torso' ? { occludedBackFilled: true } : {}),
  }));
  if (withHeldProp) {
    layers.push({
      id: 'heldProp',
      required: false,
      zOrder: 7,
      pngBlobKey: 'blob_layer_heldProp',
    });
  }
  const volumeCageRoles: StrataXRayVolumeCageDescriptor[] = [
    { id: 'cage_elbow_l', boneId: 'elbow_l', role: 'joint-bend-purple' },
    { id: 'cage_bicep_l', boneId: 'upperarm_l', role: 'muscle-mass-green' },
  ];
  return {
    gate: 'gate2',
    actorId: 'act_contract_1',
    rigPackageUri: 'strata://rig/act_contract_1',
    layers,
    torsoBackFilled: true,
    xraySummary: {
      requiredLayerCount: 7,
      hasHeldPropLayer: withHeldProp,
      layerCount: withHeldProp ? 8 : 7,
      triangleCount: 2400,
      boneCount: 46,
      hasSpringPhysics: true,
      weightModel: 'biharmonic',
      hasVolumeCages: true,
      volumeCageRoles,
      hasEyeAimBox: true,
    },
    completedAt: '2026-12-26T15:02:00.000Z',
  };
}

function makeGate3Request(gate2: StrataGate2Output): StrataGate3ExportRequest {
  return {
    actorId: gate2.actorId,
    gate2,
    scene: {
      activePreset: 'wave',
      speech: { kind: 'none' },
      autoBlink: true,
      eyeFollowEnabled: true,
      eyeTargetNormalized: { x: 0.5, y: 0.4 },
      clips: [{ id: 'clip_1', preset: 'wave', startSec: 0, durationSec: 4 }],
    },
    format: 'mp4',
    aiUsagePercent: 0,
    renderBackend: 'deterministic-cpu',
  };
}

afterEach(async () => {
  resetStrataEngineSlot();
  await useStudioStore.getState().refreshEngineStatus();
});

describe('UnconnectedStrataEngineSlot (fail-closed, 0 fake output)', () => {
  it('reports strictly disconnected metadata and zero capabilities', async () => {
    const slot = new UnconnectedStrataEngineSlot();
    expect(slot.engineId).toBe('strata-2.5d-unconnected');
    expect(slot.version).toBe('0.0.0-slot');
    expect(slot.status).toBe('disconnected');

    const caps = slot.getCapabilities();
    expect(caps).toEqual({
      connectionState: 'disconnected',
      supportsGate0: false,
      supportsGate1: false,
      supportsGate2: false,
      supportsGate3: false,
      supportsXRayView: false,
      supportedExports: [],
    });
    expect(Object.isFrozen(caps)).toBe(true);
    expect(Object.isFrozen(caps.supportedExports)).toBe(true);

    const health = await slot.getHealth();
    expect(health.engineId).toBe('strata-2.5d-unconnected');
    expect(health.version).toBe('0.0.0-slot');
    expect(health.connectionState).toBe('disconnected');
    expect(Number.isFinite(Date.parse(health.checkedAt))).toBe(true);
  });

  it('throws deterministic StrataEngineNotConnectedError on every gate and player call', async () => {
    const slot = new UnconnectedStrataEngineSlot();
    const gate0Out = makeGate0Output();
    const gate1Out = makeGate1Output();
    const gate2Out = makeGate2Output(true);

    const gate0Err = await slot.runGate0Intake(makeGate0Input()).catch((e: unknown) => e);
    expect(gate0Err).toBeInstanceOf(Error);
    expect(gate0Err).toBeInstanceOf(StrataEngineError);
    expect(gate0Err).toBeInstanceOf(StrataEngineNotConnectedError);
    expect((gate0Err as StrataEngineNotConnectedError).code).toBe('ENGINE_NOT_CONNECTED');
    expect((gate0Err as StrataEngineNotConnectedError).gate).toBe('gate0');
    expect((gate0Err as StrataEngineNotConnectedError).retryable).toBe(false);

    const gate1Err = await slot
      .runGate1ModelSheet(makeGate1Input(gate0Out))
      .catch((e: unknown) => e);
    expect(gate1Err).toBeInstanceOf(StrataEngineNotConnectedError);
    expect((gate1Err as StrataEngineNotConnectedError).code).toBe('ENGINE_NOT_CONNECTED');
    expect((gate1Err as StrataEngineNotConnectedError).gate).toBe('gate1');

    const gate2Input: StrataGate2Input = { actorId: gate1Out.actorId, gate1: gate1Out };
    const gate2Err = await slot.runGate2RigBuild(gate2Input).catch((e: unknown) => e);
    expect(gate2Err).toBeInstanceOf(StrataEngineNotConnectedError);
    expect((gate2Err as StrataEngineNotConnectedError).code).toBe('ENGINE_NOT_CONNECTED');
    expect((gate2Err as StrataEngineNotConnectedError).gate).toBe('gate2');

    let mountErr: unknown = null;
    try {
      slot.mountLivePlayer({} as HTMLElement, gate2Out);
    } catch (e) {
      mountErr = e;
    }
    expect(mountErr).toBeInstanceOf(StrataEngineNotConnectedError);
    expect((mountErr as StrataEngineNotConnectedError).code).toBe('ENGINE_NOT_CONNECTED');
    expect((mountErr as StrataEngineNotConnectedError).gate).toBe('gate3');

    const exportErr = await slot
      .renderGate3Export(makeGate3Request(gate2Out))
      .catch((e: unknown) => e);
    expect(exportErr).toBeInstanceOf(StrataEngineNotConnectedError);
    expect((exportErr as StrataEngineNotConnectedError).code).toBe('ENGINE_NOT_CONNECTED');
    expect((exportErr as StrataEngineNotConnectedError).gate).toBe('gate3');
  });
});

describe('STRATA 2.5D registry & locked product invariants', () => {
  it('defaults to unconnected slot, rejects invalid adapters, and supports single-point swap/reset', async () => {
    expect(getStrataEngineSlot()).toBe(unconnectedStrataEngineSlot);
    expect(isStrataEngineConnected()).toBe(false);

    expect(() =>
      registerStrataEngineSlot({ engineId: 'bad' } as unknown as StrataEngineAdapter)
    ).toThrow(TypeError);
    expect(getStrataEngineSlot()).toBe(unconnectedStrataEngineSlot);

    const mockAdapter: StrataEngineAdapter = {
      engineId: 'strata-test-harness',
      version: '1.0.0-test',
      getCapabilities: () => ({
        connectionState: 'ready',
        supportsGate0: true,
        supportsGate1: true,
        supportsGate2: true,
        supportsGate3: true,
        supportsXRayView: true,
        supportedExports: ['mp4', 'transparent-video', 'interactive-link'],
      }),
      getHealth: async () => ({
        engineId: 'strata-test-harness',
        version: '1.0.0-test',
        connectionState: 'ready',
        checkedAt: '2026-12-26T15:05:00.000Z',
      }),
      runGate0Intake: async () => makeGate0Output(),
      runGate1ModelSheet: async (input) => {
        expect(input.preserveOriginalFrontPixels).toBe(true);
        expect(input.preserveLineWeightAndTexture).toBe(true);
        return makeGate1Output();
      },
      runGate2RigBuild: async () => makeGate2Output(true),
      mountLivePlayer: () => ({
        setXRayEnabled: () => {},
        setSceneDraft: () => {},
        setEyeTarget: () => {},
        play: () => {},
        pause: () => {},
        seek: () => {},
        dispose: () => {},
      }),
      renderGate3Export: async (request) => {
        expect(request.aiUsagePercent).toBe(0);
        expect(request.renderBackend).toBe('deterministic-cpu');
        return {
          gate: 'gate3',
          actorId: request.actorId,
          format: request.format,
          aiUsagePercent: 0,
          outputUrlOrBlobKey: 'blob_out_test',
          durationSec: 4,
          completedAt: '2026-12-26T15:06:00.000Z',
        };
      },
    };

    registerStrataEngineSlot(mockAdapter);
    expect(getStrataEngineSlot()).toBe(mockAdapter);
    expect(isStrataEngineConnected()).toBe(true);

    const g0 = await getStrataEngineSlot().runGate0Intake(makeGate0Input());
    const g1 = await getStrataEngineSlot().runGate1ModelSheet(makeGate1Input(g0));
    expect(g1.frontViewAiTouchPercent).toBe(0);
    expect(g1.lineWeightAndTexturePreserved).toBe(true);

    const g2 = await getStrataEngineSlot().runGate2RigBuild({ actorId: g1.actorId, gate1: g1 });
    expect(g2.torsoBackFilled).toBe(true);
    expect(g2.layers.filter((l) => l.required)).toHaveLength(7);
    expect(g2.layers.find((l) => l.id === 'torso')?.occludedBackFilled).toBe(true);
    expect(g2.xraySummary.layerCount).toBe(8);
    expect(g2.xraySummary.hasHeldPropLayer).toBe(true);
    expect(g2.xraySummary.triangleCount).toBeGreaterThanOrEqual(2000);
    expect(g2.xraySummary.boneCount).toBeGreaterThanOrEqual(45);
    expect(g2.xraySummary.boneCount).toBeLessThanOrEqual(48);
    expect(g2.xraySummary.weightModel).toBe('biharmonic');
    expect(g2.xraySummary.volumeCageRoles.map((c) => c.role)).toEqual([
      'joint-bend-purple',
      'muscle-mass-green',
    ]);

    const g3 = await getStrataEngineSlot().renderGate3Export(makeGate3Request(g2));
    expect(g3.aiUsagePercent).toBe(0);

    resetStrataEngineSlot();
    expect(getStrataEngineSlot()).toBe(unconnectedStrataEngineSlot);
    expect(isStrataEngineConnected()).toBe(false);
  });

  it('validates 7-layer Gate-2 contract without optional heldProp', () => {
    const g2NoProp = makeGate2Output(false);
    expect(g2NoProp.layers).toHaveLength(7);
    expect(g2NoProp.xraySummary.layerCount).toBe(7);
    expect(g2NoProp.xraySummary.hasHeldPropLayer).toBe(false);
    expect(g2NoProp.torsoBackFilled).toBe(true);
  });
});

describe('useStudioStore engine slot wiring', () => {
  it('exposes read-only engineCapabilities and refreshes disconnected/ready/degraded health honestly', async () => {
    const initial = useStudioStore.getState();
    expect(initial.engineCapabilities.connectionState).toBe('disconnected');
    expect(initial.engineCapabilities.supportsGate0).toBe(false);

    await useStudioStore.getState().refreshEngineStatus();
    expect(useStudioStore.getState().engineHealth?.connectionState).toBe('disconnected');
    expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-2.5d-unconnected');

    registerStrataEngineSlot({
      engineId: 'strata-ready-test',
      version: '2.0.0',
      getCapabilities: () => ({
        connectionState: 'ready',
        supportsGate0: true,
        supportsGate1: true,
        supportsGate2: true,
        supportsGate3: true,
        supportsXRayView: true,
        supportedExports: ['mp4'],
      }),
      getHealth: async () => ({
        engineId: 'strata-ready-test',
        version: '2.0.0',
        connectionState: 'ready',
        checkedAt: '2026-12-26T15:10:00.000Z',
      }),
      runGate0Intake: async () => {
        throw new Error('unused');
      },
      runGate1ModelSheet: async () => {
        throw new Error('unused');
      },
      runGate2RigBuild: async () => {
        throw new Error('unused');
      },
      mountLivePlayer: () => {
        throw new Error('unused');
      },
      renderGate3Export: async () => {
        throw new Error('unused');
      },
    });
    await useStudioStore.getState().refreshEngineStatus();
    expect(useStudioStore.getState().engineCapabilities.connectionState).toBe('ready');
    expect(useStudioStore.getState().engineHealth?.connectionState).toBe('ready');

    registerStrataEngineSlot({
      engineId: 'strata-failing-health',
      version: '2.0.1',
      getCapabilities: () => ({
        connectionState: 'ready',
        supportsGate0: true,
        supportsGate1: true,
        supportsGate2: true,
        supportsGate3: true,
        supportsXRayView: true,
        supportedExports: ['mp4'],
      }),
      getHealth: async () => {
        throw new Error('health endpoint unreachable');
      },
      runGate0Intake: async () => {
        throw new Error('unused');
      },
      runGate1ModelSheet: async () => {
        throw new Error('unused');
      },
      runGate2RigBuild: async () => {
        throw new Error('unused');
      },
      mountLivePlayer: () => {
        throw new Error('unused');
      },
      renderGate3Export: async () => {
        throw new Error('unused');
      },
    });
    await useStudioStore.getState().refreshEngineStatus();
    expect(useStudioStore.getState().engineHealth?.connectionState).toBe('degraded');
    expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-failing-health');
  });

  it('auto-syncs store capabilities synchronously on register/reset without manual refreshEngineStatus', async () => {
    const seenIds: string[] = [];
    const unsub = subscribeStrataEngineSlot((adapter) => {
      seenIds.push(adapter.engineId);
    });
    const throwingUnsub = subscribeStrataEngineSlot(() => {
      throw new Error('subscriber failure must be isolated');
    });

    let resolveHealth!: (value: {
      engineId: string;
      version: string;
      connectionState: 'ready';
      checkedAt: string;
    }) => void;
    const deferredHealth = new Promise<{
      engineId: string;
      version: string;
      connectionState: 'ready';
      checkedAt: string;
    }>((resolve) => {
      resolveHealth = resolve;
    });

    const adapter: StrataEngineAdapter = {
      engineId: 'strata-autosync-adapter',
      version: '3.0.0',
      getCapabilities: () => ({
        connectionState: 'ready',
        supportsGate0: true,
        supportsGate1: true,
        supportsGate2: true,
        supportsGate3: true,
        supportsXRayView: true,
        supportedExports: ['mp4', 'interactive-link'],
      }),
      getHealth: () => deferredHealth,
      runGate0Intake: async () => {
        throw new Error('unused');
      },
      runGate1ModelSheet: async () => {
        throw new Error('unused');
      },
      runGate2RigBuild: async () => {
        throw new Error('unused');
      },
      mountLivePlayer: () => {
        throw new Error('unused');
      },
      renderGate3Export: async () => {
        throw new Error('unused');
      },
    };

    try {
      // Seed prior health so we prove register resets stale health synchronously to null
      await useStudioStore.getState().refreshEngineStatus();
      expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-2.5d-unconnected');

      // NO manual refreshEngineStatus() call!
      registerStrataEngineSlot(adapter);
      expect(useStudioStore.getState().engineCapabilities.connectionState).toBe('ready');
      expect(useStudioStore.getState().engineCapabilities.supportsGate0).toBe(true);
      expect(useStudioStore.getState().engineCapabilities.supportedExports).toEqual([
        'mp4',
        'interactive-link',
      ]);
      expect(useStudioStore.getState().engineHealth).toBeNull();
      expect(seenIds).toEqual(['strata-autosync-adapter']);

      resolveHealth({
        engineId: 'strata-autosync-adapter',
        version: '3.0.0',
        connectionState: 'ready',
        checkedAt: '2026-12-26T16:00:00.000Z',
      });
      await Promise.resolve();
      await Promise.resolve();
      expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-autosync-adapter');
      expect(useStudioStore.getState().engineHealth?.connectionState).toBe('ready');

      // Reset WITHOUT manual refreshEngineStatus()
      resetStrataEngineSlot();
      expect(useStudioStore.getState().engineCapabilities.connectionState).toBe('disconnected');
      expect(useStudioStore.getState().engineCapabilities.supportsGate0).toBe(false);
      expect(useStudioStore.getState().engineHealth).toBeNull();
      expect(seenIds).toEqual(['strata-autosync-adapter', 'strata-2.5d-unconnected']);

      // Unsubscribe stops further notifications
      unsub();
      registerStrataEngineSlot(adapter);
      expect(seenIds).toEqual(['strata-autosync-adapter', 'strata-2.5d-unconnected']);
    } finally {
      unsub();
      throwingUnsub();
    }
  });

  it('guards against stale in-flight getHealth() resolve/reject across slot swaps and overlapping refreshes', async () => {
    function makeDeferred<T>() {
      let resolve!: (v: T) => void;
      let reject!: (e: unknown) => void;
      const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
      });
      return { promise, resolve, reject };
    }

    const slowResolve = makeDeferred<{
      engineId: string;
      version: string;
      connectionState: 'degraded';
      checkedAt: string;
    }>();
    const slowAdapter: StrataEngineAdapter = {
      engineId: 'strata-slow-old',
      version: '1.0.0',
      getCapabilities: () => ({
        connectionState: 'degraded',
        supportsGate0: false,
        supportsGate1: false,
        supportsGate2: false,
        supportsGate3: false,
        supportsXRayView: false,
        supportedExports: [],
      }),
      getHealth: () => slowResolve.promise,
      runGate0Intake: async () => {
        throw new Error('unused');
      },
      runGate1ModelSheet: async () => {
        throw new Error('unused');
      },
      runGate2RigBuild: async () => {
        throw new Error('unused');
      },
      mountLivePlayer: () => {
        throw new Error('unused');
      },
      renderGate3Export: async () => {
        throw new Error('unused');
      },
    };

    const fastAdapter: StrataEngineAdapter = {
      engineId: 'strata-fast-new',
      version: '2.0.0',
      getCapabilities: () => ({
        connectionState: 'ready',
        supportsGate0: true,
        supportsGate1: true,
        supportsGate2: true,
        supportsGate3: true,
        supportsXRayView: true,
        supportedExports: ['mp4'],
      }),
      getHealth: async () => ({
        engineId: 'strata-fast-new',
        version: '2.0.0',
        connectionState: 'ready',
        checkedAt: '2026-12-26T16:05:00.000Z',
      }),
      runGate0Intake: async () => {
        throw new Error('unused');
      },
      runGate1ModelSheet: async () => {
        throw new Error('unused');
      },
      runGate2RigBuild: async () => {
        throw new Error('unused');
      },
      mountLivePlayer: () => {
        throw new Error('unused');
      },
      renderGate3Export: async () => {
        throw new Error('unused');
      },
    };

    // Case 1: slow old adapter resolves AFTER fast new adapter is registered and settled
    registerStrataEngineSlot(slowAdapter);
    const staleCall = useStudioStore.getState().refreshEngineStatus();
    registerStrataEngineSlot(fastAdapter);
    await Promise.resolve();
    await Promise.resolve();
    expect(useStudioStore.getState().engineCapabilities.connectionState).toBe('ready');
    expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-fast-new');

    slowResolve.resolve({
      engineId: 'strata-slow-old',
      version: '1.0.0',
      connectionState: 'degraded',
      checkedAt: '2026-12-26T16:01:00.000Z',
    });
    await staleCall;
    expect(useStudioStore.getState().engineCapabilities.connectionState).toBe('ready');
    expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-fast-new');
    expect(useStudioStore.getState().engineHealth?.connectionState).toBe('ready');

    // Case 2: slow old adapter rejects AFTER resetStrataEngineSlot()
    const slowReject = makeDeferred<{
      engineId: string;
      version: string;
      connectionState: 'ready';
      checkedAt: string;
    }>();
    const rejectingAdapter: StrataEngineAdapter = {
      ...slowAdapter,
      engineId: 'strata-slow-reject',
      getHealth: () => slowReject.promise,
    };
    registerStrataEngineSlot(rejectingAdapter);
    const staleRejectCall = useStudioStore.getState().refreshEngineStatus();
    resetStrataEngineSlot();
    await Promise.resolve();
    await Promise.resolve();
    expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-2.5d-unconnected');

    slowReject.reject(new Error('network exploded late'));
    await staleRejectCall;
    expect(useStudioStore.getState().engineCapabilities.connectionState).toBe('disconnected');
    expect(useStudioStore.getState().engineHealth?.engineId).toBe('strata-2.5d-unconnected');
    expect(useStudioStore.getState().engineHealth?.connectionState).toBe('disconnected');

    // Case 3: overlapping refreshEngineStatus() calls on the SAME adapter keep the newer result
    const first = makeDeferred<{
      engineId: string;
      version: string;
      connectionState: 'degraded';
      checkedAt: string;
    }>();
    const second = makeDeferred<{
      engineId: string;
      version: string;
      connectionState: 'ready';
      checkedAt: string;
    }>();
    let callCount = 0;
    const sameAdapter: StrataEngineAdapter = {
      ...fastAdapter,
      engineId: 'strata-overlap',
      getHealth: () => {
        callCount += 1;
        return callCount <= 2 ? first.promise : second.promise;
      },
    };
    registerStrataEngineSlot(sameAdapter);
    const pFirst = useStudioStore.getState().refreshEngineStatus();
    const pSecond = useStudioStore.getState().refreshEngineStatus();
    second.resolve({
      engineId: 'strata-overlap',
      version: '2.0.0',
      connectionState: 'ready',
      checkedAt: '2026-12-26T16:10:00.000Z',
    });
    await pSecond;
    expect(useStudioStore.getState().engineHealth?.connectionState).toBe('ready');

    first.resolve({
      engineId: 'strata-overlap',
      version: '2.0.0',
      connectionState: 'degraded',
      checkedAt: '2026-12-26T16:09:00.000Z',
    });
    await pFirst;
    expect(useStudioStore.getState().engineHealth?.connectionState).toBe('ready');
    expect(useStudioStore.getState().engineHealth?.checkedAt).toBe('2026-12-26T16:10:00.000Z');
  });
});

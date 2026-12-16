import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  XPBDChainBank,
  XPBD_FIXED_DT,
  XPBD_FIXED_SUBSTEP_HZ,
  XPBD_SUBSTEPS_PER_STEP,
} from '../cel3d/threeDqsSolver';

function buildTestSkeleton(): {
  root: THREE.Bone;
  skeleton: THREE.Skeleton;
  coatRoot: THREE.Bone;
} {
  const root = new THREE.Bone();
  root.name = 'Root';
  root.position.set(0, 1.0, 0);

  const chest = new THREE.Bone();
  chest.name = 'Chest';
  chest.position.set(0, 0.35, 0);
  root.add(chest);

  const thighL = new THREE.Bone();
  thighL.name = 'Thigh_L';
  thighL.position.set(-0.1, -0.05, 0);
  root.add(thighL);

  const shinL = new THREE.Bone();
  shinL.name = 'Shin_L';
  shinL.position.set(0, -0.45, 0);
  thighL.add(shinL);

  const coat1 = new THREE.Bone();
  coat1.name = 'CoatTail_1';
  coat1.position.set(0, -0.25, -0.1);
  chest.add(coat1);

  const coat2 = new THREE.Bone();
  coat2.name = 'CoatTail_2';
  coat2.position.set(0, -0.25, 0);
  coat1.add(coat2);

  const coat3 = new THREE.Bone();
  coat3.name = 'CoatTail_3';
  coat3.position.set(0, -0.25, 0);
  coat2.add(coat3);

  root.updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton([root, chest, thighL, shinL, coat1, coat2, coat3]);
  return { root, skeleton, coatRoot: coat1 };
}

describe('XPBDChainBank 120Hz N_sub=4 Secondary Physics', () => {
  it('binds chains with virtual tip nodes and body/leg collision capsules', () => {
    expect(XPBD_FIXED_SUBSTEP_HZ).toBe(120);
    expect(XPBD_SUBSTEPS_PER_STEP).toBe(4);
    expect(XPBD_FIXED_DT).toBeCloseTo(1 / 120, 8);

    const { skeleton } = buildTestSkeleton();
    const bank = new XPBDChainBank();
    const chainCount = bank.bindFromSkeleton(skeleton);

    expect(chainCount).toBe(1);
    expect(bank.getChainCount()).toBe(1);
    // 3 bones + 1 virtual tip node = 4 nodes, 3 edges
    expect(bank.getNodeCount()).toBe(4);
    expect(bank.getEdgeCount()).toBe(3);
    // Root->Chest + Thigh_L->Shin_L = 2 collision capsules
    expect(bank.getCapsuleRadii().length).toBe(2);
  });

  it('executes 4 substeps per 120Hz tick, inflates capsules on squash, and respects floorY', () => {
    const { root, skeleton } = buildTestSkeleton();
    const bank = new XPBDChainBank();
    bank.bindFromSkeleton(skeleton, [
      {
        chainName: 'CoatTail',
        boneIds: ['CoatTail_1', 'CoatTail_2', 'CoatTail_3'],
        radiiMm: 20,
        stiffness: 0.9,
        damping: 0.96,
        gravityScale: 1.0,
      },
    ]);

    // Step 1/60s = 2 fixed 120Hz ticks = 8 substeps
    const ticks = bank.step(1 / 60, [1.5, 0.7, 1.5], [3.0, 0, 0], 0.5);
    expect(ticks).toBe(2);
    expect(bank.getTotalSubstepsExecuted()).toBe(2);
    expect(bank.getLastLambdaResets()).toBe(8);

    // Capsules inflate by max(|squashScale|) = 1.5
    const radii = bank.getCapsuleRadii();
    expect(radii[0]).toBeCloseTo(0.14 * 1.5, 5);

    // Advance enough steps near floorY to verify no NaN and floor clamping
    root.position.set(0, 0.35, 0);
    root.updateMatrixWorld(true);
    for (let i = 0; i < 20; i++) {
      bank.step(1 / 60, [1, 1, 1], [0, 0, 0], 0.25);
    }

    const positions = bank.getNodePositions(0);
    expect(positions.length).toBe(4);
    for (const [x, y, z] of positions) {
      expect(Number.isFinite(x)).toBe(true);
      expect(Number.isFinite(y)).toBe(true);
      expect(Number.isFinite(z)).toBe(true);
      expect(y).toBeGreaterThanOrEqual(0.25);
    }
  });
});

/**
 * Film 3D Actor Adapter (`film3dAdapter.ts`)
 *
 * Milestone M3 (Faz 5):
 * - Pure WebGL2 3D actor bridge for `FilmDirectorStudio.tsx`.
 * - Dynamically imported ONLY when `is3dRigEnabled()` or the user toggles 3D Actor mode.
 * - Imports `ThreeCharacter3DRuntime` only inside `src/engine/cel3d/` (zero `useStudioStore`,
 *   `exportEngine`, `studioModuleLoaders`, or `src/components/*` imports).
 */

import type { ModelMeta3D } from '../../types/rig3d';
import {
  ThreeCharacter3DRuntime,
  type RuntimeBudgetTelemetry,
  type ThreeCharacter3DRuntimeOptions,
} from './three3dRigRuntime';

export interface Film3DActorPoseInput {
  groundX: number;         // normalized 0..1
  groundY: number;         // normalized 0..1
  facing: 1 | -1;
  viewYawDeg: number;      // -180..180
  squashY: number;         // ~0.75..1.35
  mouthOpen: number;       // 0..1
  viseme?: string;
  leftArmSwing: number;
  rightArmSwing: number;
  headAngleX: number;      // -35..35 deg
  lightAngleDeg: number;   // -180..180 deg
}

export interface Film3DAdapterController {
  mount(container: HTMLElement): Promise<void>;
  loadModel(glbUrl: string, meta?: ModelMeta3D): Promise<{ success: boolean; error?: string }>;
  syncPose(pose: Film3DActorPoseInput): void;
  resize(width: number, height: number): void;
  getTelemetry(): RuntimeBudgetTelemetry;
  dispose(): void;
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function applyOverlayCanvasStyle(container: HTMLElement): void {
  const containerAny = container as unknown as {
    querySelector?: (selector: string) => HTMLCanvasElement | null;
    children?: ArrayLike<unknown>;
  };
  let canvas: HTMLCanvasElement | null = null;
  if (typeof containerAny.querySelector === 'function') {
    canvas = containerAny.querySelector('canvas');
  } else if (containerAny.children && containerAny.children.length > 0) {
    const first = containerAny.children[0] as { style?: Record<string, string> } | undefined;
    if (first && first.style) {
      canvas = first as unknown as HTMLCanvasElement;
    }
  }
  if (!canvas || !canvas.style) return;
  canvas.style.pointerEvents = 'none';
  canvas.style.position = 'absolute';
  canvas.style.inset = '0';
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  canvas.style.background = 'transparent';
}

function positionOverlayCanvasByGroundX(container: HTMLElement | null, groundX: number): void {
  if (!container) return;
  const containerAny = container as unknown as {
    querySelector?: (selector: string) => HTMLCanvasElement | null;
  };
  if (typeof containerAny.querySelector !== 'function') return;
  const canvas = containerAny.querySelector('canvas');
  if (!canvas || !canvas.style) return;
  const safeX = Number.isFinite(groundX) ? clamp(groundX, 0, 1) : 0.5;
  const shiftPct = (safeX - 0.5) * 42;
  canvas.style.transform = `translateX(${shiftPct.toFixed(2)}%)`;
}

export function createFilm3DAdapter(
  options: ThreeCharacter3DRuntimeOptions = {}
): Film3DAdapterController {
  const runtime = new ThreeCharacter3DRuntime({
    viewportWidth: options.viewportWidth ?? 1280,
    viewportHeight: options.viewportHeight ?? 720,
    ...options,
  });

  let disposed = false;
  let mountedContainer: HTMLElement | null = null;
  let lastSyncMs: number | null = null;

  return {
    async mount(container: HTMLElement): Promise<void> {
      if (disposed) return;
      mountedContainer = container;
      await runtime.mount(container);
      if (disposed) {
        runtime.unmount();
        return;
      }
      applyOverlayCanvasStyle(container);
    },

    async loadModel(
      glbUrl: string,
      meta?: ModelMeta3D
    ): Promise<{ success: boolean; error?: string }> {
      if (disposed) {
        return { success: false, error: 'Adapter disposed' };
      }
      const trimmed = typeof glbUrl === 'string' ? glbUrl.trim() : '';
      if (!trimmed || trimmed === 'procedural') {
        const { buildProceduralCharacterGlbDataUrl } = await import('./proceduralTestGlb');
        if (disposed) {
          return { success: false, error: 'Adapter disposed' };
        }
        const proc = buildProceduralCharacterGlbDataUrl({ tier: 'fast_draft' });
        const res = await runtime.loadGlb(proc.glbUrl, proc.meta);
        if (res.success) {
          runtime.setAnimation('Idle', true);
          runtime.renderFrame(0);
        }
        return res;
      }
      const res = await runtime.loadGlb(trimmed, meta);
      if (res.success) {
        runtime.setAnimation('Idle', true);
        runtime.renderFrame(0);
      }
      return res;
    },

    syncPose(pose: Film3DActorPoseInput): void {
      if (disposed) return;
      const now =
        typeof performance !== 'undefined' && typeof performance.now === 'function'
          ? performance.now()
          : Date.now();
      const dtSec =
        lastSyncMs === null ? 1 / 60 : clamp((now - lastSyncMs) / 1000, 1 / 120, 0.1);
      lastSyncMs = now;

      const baseYaw = Number.isFinite(pose.viewYawDeg) ? pose.viewYawDeg : 0;
      const facingYaw = pose.facing === -1 ? 180 : 0;
      const headOffsetYaw = Number.isFinite(pose.headAngleX)
        ? clamp(pose.headAngleX, -35, 35) * 0.25
        : 0;
      const safeGroundY = Number.isFinite(pose.groundY) ? clamp(pose.groundY, 0, 1) : 0.8;
      const orbitDist = clamp(3.35 - (safeGroundY - 0.5) * 0.6, 2.4, 4.2);

      runtime.setCameraOrbit(baseYaw + facingYaw + headOffsetYaw, 10, orbitDist);

      const safeMouth = Number.isFinite(pose.mouthOpen) ? clamp(pose.mouthOpen, 0, 1) : 0;
      runtime.setMorphTargetWeight('jawOpen', safeMouth);
      const smileWeight = pose.viseme === 'EE' ? 0.45 : pose.viseme === 'AA' ? 0.18 : 0;
      runtime.setMorphTargetWeight('mouthSmileLeft', smileWeight);
      runtime.setMorphTargetWeight('mouthSmileRight', smileWeight);

      const armReach = clamp(
        Math.max(
          Math.abs(Number.isFinite(pose.leftArmSwing) ? pose.leftArmSwing : 0),
          Math.abs(Number.isFinite(pose.rightArmSwing) ? pose.rightArmSwing : 0)
        ),
        0,
        1
      );
      runtime.setIkArmReach(armReach > 0.08 ? armReach : null);

      const safeSquashY = Number.isFinite(pose.squashY) ? clamp(pose.squashY, 0.65, 1.45) : 1.0;
      runtime.stepKinematics(dtSec, { squashSy: safeSquashY });

      const lightDeg = Number.isFinite(pose.lightAngleDeg) ? pose.lightAngleDeg : 22;
      const lightRad = (lightDeg * Math.PI) / 180;
      const lx = Math.sin(lightRad);
      const ly = 0.72;
      const lz = Math.cos(lightRad);
      const lLen = Math.hypot(lx, ly, lz) || 1;
      runtime.setCelShadingUniforms({
        uLightDirection: [lx / lLen, ly / lLen, lz / lLen],
      });

      positionOverlayCanvasByGroundX(mountedContainer, pose.groundX);
      runtime.renderFrame(dtSec);
    },

    resize(width: number, height: number): void {
      if (disposed) return;
      runtime.resize(width, height);
    },

    getTelemetry(): RuntimeBudgetTelemetry {
      return runtime.getTelemetry();
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      mountedContainer = null;
      runtime.dispose();
    },
  };
}

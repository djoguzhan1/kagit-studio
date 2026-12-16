/**
 * Film 3D Actor Adapter (`film3dAdapter.ts`)
 *
 * Unified Offscreen WebGL2 3D+2D Compositor Bridge for `FilmDirectorStudio.tsx`.
 * - Supports both `initOffscreen()` (1:1 DPR Canvas2D compositing + exports) and `mount(container)` (backward compat).
 * - Implements exact 2D-to-3D frustum synchronization (`D`, `clearViewOffset`, `setViewOffset`, `rotateZ(+tiltRad)`).
 * - Mirrors character root on `facing === -1` (never 180° camera orbit).
 * - Feeds normalized `[0..1]` practical scene lights (`lantern`, `glowing-letter`, `lightning`) rotated by camera `yawDeg`
 *   to `CelBodyMaterial`.
 * - Integrates `Stepped24FpsClock` (`1s`/`2s`), `2/24 s` eye-dart lead, `1/24 s` asymmetric `80/20` blink-before-turn,
 *   and post-DQS `uGroundPivot` squash.
 * - Imports `ThreeCharacter3DRuntime` and pure engine helpers only (zero `useStudioStore`, `exportEngine`,
 *   `studioModuleLoaders`, or `src/components/*` imports).
 */

import * as THREE from 'three';
import type { ModelMeta3D } from '../../types/rig3d';
import {
  ThreeCharacter3DRuntime,
  type RuntimeBudgetTelemetry,
  type Stepped24FpsClockInput,
  type Stepped24FpsClockState,
  type ThreeCharacter3DRuntimeOptions,
} from './three3dRigRuntime';
import {
  Stepped24FpsClock,
  computeEyeDartLeadTime,
  evaluateBlinkBeforeTurnWeight,
} from '../timingRhythmEngine';

export interface Film3DPracticalLightInput {
  x: number;
  y: number;
  color: string;
  radius: number;
  intensity: number; // normalized 0..1
  kind?: 'lantern' | 'glowing-letter' | 'lightning' | 'world' | string;
  rgb?: [number, number, number]; // normalized 0..1
}

export interface Film3DActorPoseInput {
  groundX: number;         // normalized 0..1
  groundY: number;         // normalized 0..1
  facing: 1 | -1;
  viewYawDeg: number;      // -180..180
  squashY: number;         // ~0.65..1.45
  mouthOpen: number;       // 0..1
  viseme?: string;
  leftArmSwing: number;
  rightArmSwing: number;
  headAngleX: number;      // -35..35 deg
  lightAngleDeg: number;   // -180..180 deg
  /** Optional 2D-to-3D frustum sync fields (S3-03) */
  footScreenX?: number;
  footScreenY?: number;
  actorHeightPx?: number;
  camZoom?: number;
  tiltRad?: number;
  cameraPitchDeg?: number;
  verticalLiftNorm?: number;
  /** Optional Stepped24FpsClock & eye/blink choreography fields */
  tPoseSec?: number;
  localSec?: number;
  steppedFps?: 8 | 12 | 24;
  inHitStop?: boolean;
  inSnapHold?: boolean;
  eyeLeadX?: number;
  eyeLeadY?: number;
  blink?: number;
  headTiltRad?: number;
  /** Optional practical lights (`lantern`, `glowing-letter`, `lightning`, world) */
  practicalLights?: Film3DPracticalLightInput[];
  lightningFlash?: number;
}

export interface Film3DAdapterController {
  mount(container: HTMLElement): Promise<void>;
  initOffscreen(): Promise<boolean>;
  loadModel(glbUrl: string, meta?: ModelMeta3D): Promise<{ success: boolean; error?: string }>;
  syncPose(pose: Film3DActorPoseInput): void;
  renderToCanvas(): HTMLCanvasElement | null;
  getCanvas(): HTMLCanvasElement | null;
  resize(width: number, height: number, dprOverride?: number): void;
  getTelemetry(): RuntimeBudgetTelemetry;
  dispose(): void;
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function parseColorCssToNormalizedRgb(color: string): [number, number, number] {
  const s = (color || '').trim();
  const rgbMatch = s.match(
    /^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/i
  );
  if (rgbMatch) {
    return [
      clamp(Number(rgbMatch[1]) / 255, 0, 1),
      clamp(Number(rgbMatch[2]) / 255, 0, 1),
      clamp(Number(rgbMatch[3]) / 255, 0, 1),
    ];
  }
  const clean = s.startsWith('#') ? s.slice(1) : s;
  const full =
    clean.length === 3 || clean.length === 4
      ? clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2]
      : clean.length === 6 || clean.length === 8
        ? clean.slice(0, 6)
        : '';
  if (full.length === 6 && /^[0-9a-fA-F]{6}$/.test(full)) {
    return [
      parseInt(full.slice(0, 2), 16) / 255,
      parseInt(full.slice(2, 4), 16) / 255,
      parseInt(full.slice(4, 6), 16) / 255,
    ];
  }
  return [1, 0.92, 0.78];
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

interface RuntimeOptionalExtensions {
  initOffscreen?: () => Promise<boolean> | boolean;
  getCanvas?: () => HTMLCanvasElement | null;
  getCamera?: () => THREE.PerspectiveCamera;
  resize?: (width: number, height: number, dprOverride?: number) => void;
  setCharacterMirror?: (mirrored: boolean) => void;
  setGroundPivot?: (pivot: [number, number, number]) => void;
  setCloseRangeSobelMode?: (enabled: boolean) => void;
  setEyeGaze?: (yawNorm: number, pitchNorm: number, pupilScale?: number) => void;
  setSteppedPoseClock?: (input: Stepped24FpsClockInput) => Stepped24FpsClockState;
  camera?: THREE.PerspectiveCamera;
  mountedCanvas?: HTMLCanvasElement | null;
  sobelController?: {
    compositeMaterial?: {
      uniforms?: {
        uDepthThreshold?: { value: number };
        uCameraFar?: { value: number };
      };
    };
  } | null;
}

export function createFilm3DAdapter(
  options: ThreeCharacter3DRuntimeOptions = {}
): Film3DAdapterController {
  let viewportW =
    Number.isFinite(options.viewportWidth) && (options.viewportWidth as number) > 0
      ? Math.round(options.viewportWidth as number)
      : 1280;
  let viewportH =
    Number.isFinite(options.viewportHeight) && (options.viewportHeight as number) > 0
      ? Math.round(options.viewportHeight as number)
      : 720;

  const runtime = new ThreeCharacter3DRuntime({
    viewportWidth: viewportW,
    viewportHeight: viewportH,
    dpr: 1,
    ...options,
  });
  const runtimeExt = runtime as unknown as RuntimeOptionalExtensions;

  let disposed = false;
  let lastSyncMs: number | null = null;
  let characterHeightWorld = 1.8;
  let characterFloorY = 0.0;
  let prevHeadYawDeg = 0;
  let lastTurnImpulseSec: number | null = null;

  const poseClock = new Stepped24FpsClock();
  const soleProjVec = new THREE.Vector3();
  const modelBox = new THREE.Box3();

  const updateCharacterMetrics = () => {
    const debug = runtime.getActiveBundleDebugInfo();
    if (!debug.activeMeshes || debug.activeMeshes.length === 0) return;
    modelBox.makeEmpty();
    for (const m of debug.activeMeshes) {
      if (!m || !m.geometry) continue;
      if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
      if (m.geometry.boundingBox) {
        modelBox.union(m.geometry.boundingBox);
      }
    }
    if (!modelBox.isEmpty()) {
      const h = modelBox.max.y - modelBox.min.y;
      if (Number.isFinite(h) && h > 0.1) {
        characterHeightWorld = h;
      }
      if (Number.isFinite(modelBox.min.y)) {
        characterFloorY = modelBox.min.y;
      }
    }
  };

  const applyCloseRangeSobelPrecision = () => {
    if (typeof runtimeExt.setCloseRangeSobelMode === 'function') {
      runtimeExt.setCloseRangeSobelMode(true);
      return;
    }
    const cam = runtimeExt.getCamera?.() ?? runtimeExt.camera;
    if (cam) {
      cam.far = 25;
      cam.updateProjectionMatrix();
    }
    const sobelUniforms = runtimeExt.sobelController?.compositeMaterial?.uniforms;
    if (sobelUniforms?.uDepthThreshold) {
      sobelUniforms.uDepthThreshold.value = 0.012;
    }
    if (sobelUniforms?.uCameraFar) {
      sobelUniforms.uCameraFar.value = 25;
    }
  };

  const getRuntimeCanvas = (): HTMLCanvasElement | null => {
    if (typeof runtimeExt.getCanvas === 'function') {
      return runtimeExt.getCanvas();
    }
    return runtimeExt.mountedCanvas ?? null;
  };

  const applyPracticalLightsToCel = (
    pose: Film3DActorPoseInput,
    cameraYawDeg: number
  ): void => {
    const lightDeg = Number.isFinite(pose.lightAngleDeg) ? pose.lightAngleDeg : 22;
    const yawRad = (cameraYawDeg * Math.PI) / 180;
    const lightRad = (lightDeg * Math.PI) / 180;

    // Key directional light rotated into camera-relative world frame
    const rawLx = Math.sin(lightRad);
    const rawLy = 0.72;
    const rawLz = Math.cos(lightRad);
    const rotLx = rawLx * Math.cos(yawRad) - rawLz * Math.sin(yawRad);
    const rotLz = rawLx * Math.sin(yawRad) + rawLz * Math.cos(yawRad);
    const kLen = Math.hypot(rotLx, rawLy, rotLz) || 1;
    const keyDir: [number, number, number] = [rotLx / kLen, rawLy / kLen, rotLz / kLen];

    // Normalize practical scene lights (`lantern`, `glowing-letter`, `lightning`, world) to [0..1]
    // and rotate by camera `yawDeg` before feeding CelBodyMaterial!
    const lights = pose.practicalLights ?? [];
    let bestPractical: Film3DPracticalLightInput | null = null;
    let bestScore = 0;

    for (let i = 0; i < lights.length; i++) {
      const l = lights[i];
      if (!l) continue;
      const intensity = clamp(Number.isFinite(l.intensity) ? l.intensity : 0, 0, 1);
      if (intensity <= 0.01) continue;
      const kindBonus =
        l.kind === 'lightning' ? 1.4 : l.kind === 'lantern' || l.kind === 'glowing-letter' ? 1.2 : 0.7;
      const score = intensity * kindBonus;
      if (score > bestScore) {
        bestScore = score;
        bestPractical = l;
      }
    }

    const flash = clamp(Number.isFinite(pose.lightningFlash) ? (pose.lightningFlash as number) : 0, 0, 1);
    let pDir: [number, number, number] = [0, 1, 0];
    let pColor: [number, number, number] = [0, 0, 0];
    let rimColor: [number, number, number] = [1.0, 0.96, 0.90];
    let rimStrength = 0.34;
    let keyColor: [number, number, number] = [1.0, 1.0, 1.0];

    if (bestPractical) {
      const rgb = bestPractical.rgb ?? parseColorCssToNormalizedRgb(bestPractical.color);
      const inten = clamp(bestPractical.intensity, 0, 1);
      const dx = (Number.isFinite(bestPractical.x) ? bestPractical.x : 0.5) - pose.groundX;
      const dy = (pose.groundY - 0.22) - (Number.isFinite(bestPractical.y) ? bestPractical.y : 0.4);
      const dz = 0.55;
      const rdx = dx * Math.cos(yawRad) - dz * Math.sin(yawRad);
      const rdz = dx * Math.sin(yawRad) + dz * Math.cos(yawRad);
      const pLen = Math.hypot(rdx, dy, rdz) || 1;
      pDir = [rdx / pLen, dy / pLen, rdz / pLen];
      pColor = [
        clamp(rgb[0] * inten, 0, 1),
        clamp(rgb[1] * inten, 0, 1),
        clamp(rgb[2] * inten, 0, 1),
      ];
      rimColor = [
        clamp(0.65 + rgb[0] * 0.35, 0, 1),
        clamp(0.62 + rgb[1] * 0.38, 0, 1),
        clamp(0.58 + rgb[2] * 0.42, 0, 1),
      ];
      rimStrength = clamp(0.32 + inten * 0.48, 0.25, 0.92);
    }

    if (flash > 0.05) {
      keyColor = [
        clamp(1 - flash * 0.12, 0, 1),
        clamp(1 - flash * 0.04, 0, 1),
        1.0,
      ];
      rimColor = [0.85, 0.93, 1.0];
      rimStrength = Math.max(rimStrength, clamp(0.4 + flash * 0.55, 0, 0.96));
    }

    runtime.setCelShadingUniforms({
      uLightDirection: keyDir,
    });

    // Feed E6 CelBodyMaterial v3 practical light & rim uniforms cleanly
    const debug = runtime.getActiveBundleDebugInfo();
    for (const mat of debug.celMaterials) {
      const u = mat.uniforms as Record<string, { value: unknown }> | undefined;
      if (!u) continue;
      if (u.uKeyLightColor?.value instanceof THREE.Vector3) {
        u.uKeyLightColor.value.set(keyColor[0], keyColor[1], keyColor[2]);
      }
      if (u.uRimColor?.value instanceof THREE.Vector3) {
        u.uRimColor.value.set(rimColor[0], rimColor[1], rimColor[2]);
      }
      if (u.uRimStrength) {
        u.uRimStrength.value = rimStrength;
      }
      if (u.uPracticalLightDir?.value instanceof THREE.Vector3) {
        u.uPracticalLightDir.value.set(pDir[0], pDir[1], pDir[2]);
      }
      if (u.uPracticalLightColor?.value instanceof THREE.Vector3) {
        u.uPracticalLightColor.value.set(pColor[0], pColor[1], pColor[2]);
      }
    }
  };

  return {
    async mount(container: HTMLElement): Promise<void> {
      if (disposed) return;
      await runtime.mount(container);
      if (disposed) {
        runtime.unmount();
        return;
      }
      applyOverlayCanvasStyle(container);
      applyCloseRangeSobelPrecision();
    },

    async initOffscreen(): Promise<boolean> {
      if (disposed) return false;
      let active = false;
      if (typeof runtimeExt.initOffscreen === 'function') {
        active = Boolean(await runtimeExt.initOffscreen());
      } else if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
        const host = document.createElement('div');
        await runtime.mount(host);
        active = !runtime.getTelemetry().isHeadless;
      }
      if (disposed) return false;
      this.resize(viewportW, viewportH, 1);
      applyCloseRangeSobelPrecision();
      return active;
    },

    async loadModel(
      glbUrl: string,
      meta?: ModelMeta3D
    ): Promise<{ success: boolean; error?: string }> {
      if (disposed) {
        return { success: false, error: 'Adapter disposed' };
      }
      const trimmed = typeof glbUrl === 'string' ? glbUrl.trim() : '';
      if (!trimmed) {
        return { success: false, error: 'No GLB URL provided' };
      }
      poseClock.reset();
      prevHeadYawDeg = 0;
      lastTurnImpulseSec = null;

      if (trimmed === 'procedural') {
        const { buildProceduralCharacterGlbDataUrl } = await import('./proceduralTestGlb');
        if (disposed) {
          return { success: false, error: 'Adapter disposed' };
        }
        const proc = buildProceduralCharacterGlbDataUrl({ tier: 'fast_draft' });
        const res = await runtime.loadGlb(proc.glbUrl, proc.meta);
        if (res.success) {
          updateCharacterMetrics();
          applyCloseRangeSobelPrecision();
          runtime.setAnimation('Idle', true);
          runtime.renderFrame(0);
        }
        return res;
      }
      const res = await runtime.loadGlb(trimmed, meta);
      if (res.success) {
        updateCharacterMetrics();
        applyCloseRangeSobelPrecision();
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

      const W = Math.max(16, viewportW);
      const H = Math.max(16, viewportH);

      // 1. Stepped24FpsClock + 2/24 s eye-dart lead + 1/24 s asymmetric 80/20 blink-before-turn
      const headAngleDeg = Number.isFinite(pose.headAngleX) ? clamp(pose.headAngleX, -35, 35) : 0;
      const localSec = Number.isFinite(pose.localSec)
        ? (pose.localSec as number)
        : Number.isFinite(pose.tPoseSec)
          ? (pose.tPoseSec as number)
          : 0;
      if (Math.abs(headAngleDeg - prevHeadYawDeg) > 18) {
        lastTurnImpulseSec = Math.round(localSec * 24) / 24;
      }
      prevHeadYawDeg = headAngleDeg;

      const eyeX = Number.isFinite(pose.eyeLeadX) ? clamp(pose.eyeLeadX as number, -1, 1) : 0;
      const eyeY = Number.isFinite(pose.eyeLeadY) ? clamp(pose.eyeLeadY as number, -1, 1) : 0;
      const clockSample = poseClock.evaluate({
        localSec,
        viseme: pose.viseme,
        eyeDartX: eyeX,
        eyeDartY: eyeY,
        headYawDeg: headAngleDeg,
        turnImpulseSec: lastTurnImpulseSec,
        inBurstOrEnvelope: pose.steppedFps === 24,
      });

      const effTPoseSec = Number.isFinite(pose.tPoseSec)
        ? (pose.tPoseSec as number)
        : clockSample.tPoseSec;
      const effSteppedFps = pose.steppedFps ?? clockSample.steppedFps;
      const turnBlinkWeight =
        lastTurnImpulseSec !== null
          ? evaluateBlinkBeforeTurnWeight(localSec, lastTurnImpulseSec)
          : clockSample.turnBlinkWeight;
      const eyeLeadSec = computeEyeDartLeadTime(effTPoseSec);
      void eyeLeadSec;

      // 2. Character-root mirror on facing === -1 (NEVER 180° camera orbit!)
      if (typeof runtimeExt.setCharacterMirror === 'function') {
        runtimeExt.setCharacterMirror(pose.facing === -1);
      }

      // 3. Exact 2D-to-3D Frustum Sync (S3-03)
      const baseYaw = Number.isFinite(pose.viewYawDeg) ? pose.viewYawDeg : 0;
      const headOffsetYaw = headAngleDeg * 0.25;
      const orbitYawDeg = baseYaw + headOffsetYaw;
      const pitchDeg = Number.isFinite(pose.cameraPitchDeg) ? (pose.cameraPitchDeg as number) : 10;
      const pitchRad = (pitchDeg * Math.PI) / 180;

      const cam = runtimeExt.getCamera?.() ?? runtimeExt.camera;
      const fovDeg = cam ? cam.fov : 38;
      const fovRad = (fovDeg * Math.PI) / 180;
      const tanHalfFov = Math.max(1e-4, Math.tan(fovRad * 0.5));
      const camZoom = Number.isFinite(pose.camZoom) && (pose.camZoom as number) > 0.05 ? (pose.camZoom as number) : 1;
      const actorHeightPx =
        Number.isFinite(pose.actorHeightPx) && (pose.actorHeightPx as number) > 4
          ? (pose.actorHeightPx as number)
          : H * 0.44 * camZoom;

      // D = (H_3D * cos(pitch) * H) / (2 * H_px * tan(fov/2))
      const rawDist =
        (characterHeightWorld * Math.cos(pitchRad) * H) /
        (2 * actorHeightPx * tanHalfFov);
      const orbitDist = Number.isFinite(rawDist) ? clamp(rawDist, 0.55, 22.0) : 3.2;

      if (cam) {
        cam.clearViewOffset();
      }
      runtime.setCameraOrbit(orbitYawDeg, pitchDeg, orbitDist);

      if (cam) {
        const tiltRadEff = Number.isFinite(pose.tiltRad) ? (pose.tiltRad as number) : 0;
        if (Math.abs(tiltRadEff) > 1e-6) {
          cam.rotateZ(tiltRadEff);
        }
        cam.aspect = W / Math.max(1, H);
        cam.updateMatrixWorld(true);
        cam.updateProjectionMatrix();

        soleProjVec.set(0, characterFloorY, 0).project(cam);
        const curSoleX = (soleProjVec.x * 0.5 + 0.5) * W;
        const curSoleY = (-soleProjVec.y * 0.5 + 0.5) * H;
        const targetSoleX = Number.isFinite(pose.footScreenX)
          ? (pose.footScreenX as number)
          : (Number.isFinite(pose.groundX) ? clamp(pose.groundX, -0.5, 1.5) * W : W * 0.5);
        const targetSoleY = Number.isFinite(pose.footScreenY)
          ? (pose.footScreenY as number)
          : (Number.isFinite(pose.groundY) ? clamp(pose.groundY, -0.5, 1.5) * H : H * 0.8);

        const dxPx = targetSoleX - curSoleX;
        const dyPx = targetSoleY - curSoleY;
        if (Number.isFinite(dxPx) && Number.isFinite(dyPx)) {
          cam.setViewOffset(W, H, -dxPx, -dyPx, W, H);
          cam.updateProjectionMatrix();
        }
      }

      // 4. Facial morphs, viseme, blink-before-turn & complementary eye gaze
      const safeMouth = Number.isFinite(pose.mouthOpen) ? clamp(pose.mouthOpen, 0, 1) : 0;
      runtime.setMorphTargetWeight('jawOpen', safeMouth);
      const smileWeight = pose.viseme === 'EE' ? 0.45 : pose.viseme === 'AA' ? 0.18 : 0;
      runtime.setMorphTargetWeight('mouthSmileLeft', smileWeight);
      runtime.setMorphTargetWeight('mouthSmileRight', smileWeight);

      const blinkWeight = clamp(
        Math.max(Number.isFinite(pose.blink) ? (pose.blink as number) : 0, turnBlinkWeight),
        0,
        1
      );
      runtime.setMorphTargetWeight('eyeBlinkLeft', blinkWeight);
      runtime.setMorphTargetWeight('eyeBlinkRight', blinkWeight);

      if (typeof runtimeExt.setEyeGaze === 'function') {
        runtimeExt.setEyeGaze(eyeX, eyeY);
      }

      const armReach = clamp(
        Math.max(
          Math.abs(Number.isFinite(pose.leftArmSwing) ? pose.leftArmSwing : 0),
          Math.abs(Number.isFinite(pose.rightArmSwing) ? pose.rightArmSwing : 0)
        ),
        0,
        1
      );
      runtime.setIkArmReach(armReach > 0.08 ? armReach : null);

      // 5. Post-DQS ground pivot & volume-preserving squash
      const safeSquashY = Number.isFinite(pose.squashY) ? clamp(pose.squashY, 0.65, 1.45) : 1.0;
      const liftNorm = Number.isFinite(pose.verticalLiftNorm) ? Math.max(0, pose.verticalLiftNorm as number) : 0;
      const groundPivot: [number, number, number] =
        liftNorm > 1e-3
          ? [0, characterFloorY + characterHeightWorld * 0.45, 0]
          : [0, characterFloorY, 0];

      if (typeof runtimeExt.setGroundPivot === 'function') {
        runtimeExt.setGroundPivot(groundPivot);
      }
      runtime.stepKinematics(dtSec, {
        squashSy: safeSquashY,
        groundPivot,
      } as Parameters<ThreeCharacter3DRuntime['stepKinematics']>[1]);

      // 6. Practical Scene Lights -> CelBodyMaterial
      applyPracticalLightsToCel(pose, orbitYawDeg);

      // 7. Advance Stepped24FpsClock after pose/IK updates & render strictly once per syncPose
      if (typeof runtimeExt.setSteppedPoseClock === 'function') {
        runtimeExt.setSteppedPoseClock({
          tCamSec: effTPoseSec,
          envelopePhase: effSteppedFps === 24 || clockSample.isOn1s ? 2 : undefined,
          viseme: pose.viseme,
          eyeDartX: eyeX,
          eyeDartY: eyeY,
          headYawDeg: headAngleDeg,
          inHitStop: Boolean(pose.inHitStop),
          inSnapHold: Boolean(pose.inSnapHold),
        });
      }
      runtime.renderFrame(pose.inHitStop ? 0 : dtSec);
    },

    renderToCanvas(): HTMLCanvasElement | null {
      if (disposed) return null;
      return getRuntimeCanvas();
    },

    getCanvas(): HTMLCanvasElement | null {
      if (disposed) return null;
      return getRuntimeCanvas();
    },

    resize(width: number, height: number, dprOverride?: number): void {
      if (disposed) return;
      const safeW = Number.isFinite(width) && width >= 1 ? Math.round(width) : viewportW;
      const safeH = Number.isFinite(height) && height >= 1 ? Math.round(height) : viewportH;
      viewportW = safeW;
      viewportH = safeH;
      if (typeof runtimeExt.resize === 'function') {
        runtimeExt.resize(safeW, safeH, dprOverride ?? 1);
      } else {
        runtime.resize(safeW, safeH);
      }
    },

    getTelemetry(): RuntimeBudgetTelemetry {
      return runtime.getTelemetry();
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      poseClock.reset();
      runtime.dispose();
    },
  };
}
